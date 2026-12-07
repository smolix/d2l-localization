<!--en:5b1cad36-->
# Sinh mẫu ít bước

<!--en:1c229abd-->
Một mô hình khuếch tán sinh mẫu bằng cách gọi mạng nơ-ron của nó lặp đi lặp lại nhiều lần. Các bộ lấy mẫu ở :numref:`sec_diffusion-samplers` đã kéo một nghìn lần gọi mạng của chuỗi tổ tiên xuống còn khoảng năm mươi lần, và các mô hình tiềm ẩn ở :numref:`sec_diffusion-latent` giúp mỗi lần gọi rẻ hơn nhiều, nhưng năm mươi lần vẫn là năm mươi lần – trong khi bộ sinh của GAN (:numref:`chap_gans`) chỉ cần đúng một lần. Vì sao không bước thẳng một bước thật dài? Cách đó thất bại, và không phải vì mạng chưa đủ tốt: ngay cả khi có trường vận tốc chính xác tuyệt đối, một bước Euler duy nhất của ODE dòng xác suất cũng gom mọi điểm xuất phát về đúng kỳ vọng của dữ liệu (:numref:`sec_diffusion-integration`). Đối với hỗn hợp ba mode Gauss, điểm kỳ vọng đó rơi vào khoảng trống giữa các mode, nơi hoàn toàn không có dữ liệu.

<!--en:850f78ed-->
Trường vận tốc chỉ cho bộ lấy mẫu biết ngay lúc này nên đi theo hướng nào; muốn nhảy một bước là tới đích, mạng cần biết quỹ đạo sẽ kết thúc ở đâu. Vì vậy, ta cho mạng học trực tiếp nghiệm của ODE thay vì vế phải của phương trình – tức học ánh xạ đưa một điểm ở thời điểm hiện tại tới vị trí của quỹ đạo đi qua nó ở một thời điểm sớm hơn. :citet:`Song.Dhariwal.Chen.ea.2023` học bước nhảy thẳng về đầu dữ liệu bằng cách chưng cất một mô hình khuếch tán đã huấn luyện (mạng *thầy*) sang một mạng mới (mạng *trò*), và gọi mạng trò là *mô hình nhất quán* (consistency model). :citet:`Geng.Deng.Bai.ea.2025` học các bước nhảy qua mọi khoảng thời gian bất kỳ trực tiếp từ dữ liệu gốc và gọi phương pháp đó là *MeanFlow*. Quá trình huấn luyện vẫn chỉ là bài toán hồi quy với một mạng duy nhất, và cùng một mẫu nhiễu đầu vào luôn cho ra cùng một mẫu sinh, nhờ vậy có thể đối chiếu trực tiếp từng bức ảnh một giữa trò và thầy. :numref:`sec_gan_beyond` từng huấn luyện bộ sinh một bước thông qua một bộ phê bình đối kháng; ta sẽ quay lại nhánh tiếp cận đó ở cuối mục. Trước hết, ta quan sát xem một hoặc vài bước Euler sai lệch ở đâu, sau đó suy ra một hàm mất mát thống nhất cho cả hai phương pháp và huấn luyện các mạng trò trên ví dụ xuyên suốt cũng như trên Fashion-MNIST.

<!--en:521b2d3b-->
## Các bước Euler dài

<!--en:a9700a6f-->
Ngay trên trường vận tốc chính xác, một bước Euler dài mắc một sai lầm cơ bản: nó đi thẳng theo phương tiếp tuyến trong khi quỹ đạo thực lại uốn cong. Tại $t = 1$, sai số này đạt mức tệ nhất có thể: từ mọi điểm khởi phát, vector vận tốc đều chĩa thẳng vào kỳ vọng chung của dữ liệu, và một bước có độ dài bằng một sẽ đáp xuống đúng điểm kỳ vọng đó (:numref:`sec_diffusion-integration`). Các bước về sau xuất phát từ những điểm đã bắt đầu nghiêng về một mode cụ thể nên nhắm hướng chuẩn hơn, nhưng mỗi bước dài vẫn cắt ngang qua đường cong quỹ đạo.

<!--en:4d26998e-->
### Bước Euler trên trường chính xác

<!--en:54548251-->
:numref:`sec_diffusion-integration` từng minh họa kết quả với một, mười và một trăm bước; vậy hai bước và bốn bước để lại sai số ra sao? Hàm `mix.velocity` tính trường vận tốc chính xác của hỗn hợp, `d2l.make_pred` bọc nó thành bộ dự đoán để `d2l.ode_sample` tích phân, và ta chạy phương pháp Euler với 1, 2, 4 và 10 bước từ chung 20 000 điểm Gauss khởi phát. Hai hàng kết quả ứng với hai bước và bốn bước chính là mốc cơ sở mà các mạng trò trong mục này phải vượt qua.

<!--en:1fe83372-->
Một bước duy nhất đặt mọi mẫu lên điểm kỳ vọng $(-0.5, -0.7)$; hàm `summary` tính toàn bộ số điểm này là điểm lạc và gán chúng cho mode gần nhất (mode nặng nhất), dẫn tới tỷ lệ trọng số 1/0/0. Hai bước đã vươn tới các mode nhưng vẫn bỏ rơi khoảng một phần tư số mẫu nằm lơ lửng giữa các mode, đồng thời làm méo trọng số thành khoảng 0.64/0.22/0.14 thay vì 0.5/0.3/0.2. Nửa bước đầu tiên vẫn nhắm thẳng về điểm kỳ vọng chung vốn nằm gần mode nặng nhất nhất, khiến mode đó gom thêm khối lượng xác suất. Bốn bước vẫn để lại khoảng 6.5% mẫu lạc và mười bước còn khoảng 2%, so với mức khoảng 1% của bản thân dữ liệu gốc. Vì trường vận tốc ở đây là chính xác tuyệt đối, toàn bộ lượng điểm lạc dư ra đó đều là sai số rời rạc hóa của bước nhảy.

<!--en:e53c3e6a-->
### Reflow

<!--en:f9300b8c-->
Nhưng vì sao các quỹ đạo lại bị cong? Mỗi mẫu huấn luyện nối một điểm dữ liệu với một vector nhiễu bốc độc lập bằng một đoạn thẳng, song các đoạn thẳng của những cặp khác nhau lại cắt chéo nhau khắp nơi. Tại giao điểm, trường vận tốc biên lấy trung bình các hướng đi đó, còn các quỹ đạo ODE – vốn không bao giờ được phép cắt nhau – buộc phải uốn cong né tránh nhau (:numref:`sec_mdl-rectified-flow`). Độ cong bắt nguồn từ cách ghép cặp ngẫu nhiên giữa nhiễu và dữ liệu chứ không phải từ hàm mất mát.

<!--en:2dce239f-->
Phương pháp *Reflow* :cite:`Liu.Gong.Liu.2022` thay đổi cách ghép cặp đó. Nó ghép mỗi vector nhiễu với chính điểm mẫu mà một mô hình đã huấn luyện sinh ra từ vector nhiễu ấy, rồi huấn luyện lại mạng trên các cặp mới này. Mỗi đoạn thẳng nối cặp mới chính là dây cung căng qua một quỹ đạo của mô hình cũ, và vì các quỹ đạo cũ không cắt nhau nên các dây cung của chúng cũng rất hiếm khi cắt nhau. :numref:`subsec_mdl-reflow` chứng minh rằng phép Reflow dùng trường chính xác bảo toàn phân phối dữ liệu và không bao giờ làm tăng chi phí vận chuyển; trên dữ liệu hai vầng trăng khuyết, chỉ một bước Euler của mô hình sau Reflow đã đạt chất lượng ngang với nhiều bước của mô hình ban đầu.

<!--en:b6af0b58-->
Tuy nhiên, việc dùng một trường học xấp xỉ làm yếu đi bảo đảm lý thuyết đó. Các cặp ghép mới kết thúc tại mẫu sinh của mô hình cũ chứ không phải tại dữ liệu thật, nên mô hình sau Reflow kế thừa toàn bộ lỗi của mô hình gốc: trên bài toán hai vầng trăng, nó sao chép lại đúng phân phối mẫu của mô hình đầu kèm đủ mọi khuyết tật (:numref:`subsec_mdl-reflow`), và một mô hình ảnh cũng truyền tiếp mọi khiếm khuyết trên mẫu sinh theo đúng cách như vậy. Hơn nữa mỗi vòng Reflow lại tốn trọn một đợt sinh dữ liệu và huấn luyện mới, mà kết quả một bước tốt nhất trong :citet:`Liu.Gong.Liu.2022` cuối cùng vẫn phải nhờ tới một bước chưng cất mô hình sau Reflow. Phần còn lại của mục này chọn hướng thay đổi đại lượng mà mạng xuất ra thay vì thay đổi cách ghép cặp dữ liệu.

<!--en:a37a065d-->
## Ánh xạ dòng

<!--en:40ace210-->
Mô hình vận tốc cho biết quỹ đạo đang hướng đi đâu; ánh xạ dòng cho biết quỹ đạo sẽ đáp xuống đâu.

<!--en:269eef68-->
### Tích phân của trường vận tốc

<!--en:1c48246f-->
Chạy ngược ODE dòng xác suất $d\mathbf{x}_\tau / d\tau =
\mathbf{u}_\tau(\mathbf{x}_\tau)$ từ điểm $\mathbf{x}$ ở thời điểm $t$ lùi về thời điểm sớm hơn $s \leq t$. Điểm đích mà quỹ đạo tới nơi được gọi là *ánh xạ dòng* (flow map) $\Phi_{t \to s}(\mathbf{x})$. Đối với một trường vận tốc liên tục Lipschitz theo $\mathbf{x}$, ánh xạ dòng chính xác là một song ánh (:numref:`sec_mdl-vector-fields-trajectories`), và bộ lấy mẫu một bước mà ta mơ ước chính là $\Phi_{1 \to 0}$.

<!--en:55ce71ad-->
Lấy tích phân phương trình ODE dọc theo quỹ đạo $\mathbf{x}_\tau$ đi qua $\mathbf{x}_t$ giúp biểu diễn ánh xạ dòng dưới dạng độ dời:

<!--en:3c363139-->
trong đó $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ là *vận tốc trung bình* dọc theo quỹ đạo giữa hai thời điểm. Phương pháp Euler thay vận tốc trung bình này bằng vận tốc tức thời ở đầu bước $\mathbf{u}_t(\mathbf{x}_t)$, sinh ra sai số phình lên theo độ dài bước (:numref:`sec_mdl-euler-runge-kutta`). Trên khoảng thời gian có độ dài bằng không thì hai đại lượng trùng nhau, $\bar{\mathbf{u}}(\mathbf{x}, t, t) =
\mathbf{u}_t(\mathbf{x})$, nên mạng dự đoán $\bar{\mathbf{u}}$ thực chất chỉ là một mô hình vận tốc nhận thêm một đầu vào thứ hai là thời điểm đích.

<!--en:332f2d8a-->
Trường hợp nhỏ nhất chỉ rõ điều mà vận tốc trung bình nắm được còn vận tốc tức thời thì không. Xét dữ liệu một chiều phân phối Gauss có kỳ vọng $m$ và độ lệch chuẩn $\varsigma$. Khi đó $x_t$ tuân theo phân phối Gauss có kỳ vọng $(1 - t)\,
m$ và độ lệch chuẩn $k_t = \sqrt{(1 - t)^2 \varsigma^2 + t^2}$. Trong không gian một chiều, các quỹ đạo không thể vượt mặt nhau nên dòng xác suất bảo toàn phân vị của từng điểm, mà đối với phân phối Gauss thì phân vị được ấn định bởi tọa độ chuẩn hóa $(x - (1 - t) m) / k_t$. Do đó, ánh xạ dòng có dạng affine:

<!--en:230810bd-->
Với $m = 2$ và $\varsigma = 0.5$, bước nhảy trọn vẹn $\Phi_{1 \to 0}(x) = 2 +
0.5\, x$ biến nhiễu Gauss chuẩn tắc thành đúng phân phối dữ liệu $\mathcal{N}(2, 0.5^2)$ thông qua vận tốc trung bình $\bar{u}(x, 0, 1) = 0.5\, x - 2$. Trong khi đó, vận tốc tức thời ở đầu bước là $u_1(x) = x - 2$, khiến bước Euler trả về hằng số 2 cho mọi điểm xuất phát $x$. Vận tốc trung bình chỉ khử đi một nửa biên độ nhiễu, bởi nửa độ trải còn lại của nhiễu phải được giữ lại để tạo thành độ trải của dữ liệu.

<!--en:2feb08c7-->
Làm sao mạng nơ-ron học được $\Phi$ khi không ai tính sẵn giá trị đích cho nó? Câu trả lời là thông qua một đồng nhất thức vi phân mà chỉ ánh xạ dòng thực sự mới thỏa mãn, rồi biến đồng nhất thức ấy thành hàm mất mát. Có ba đồng nhất thức tương ứng với ba cách dịch chuyển hai đầu thời gian dọc theo quỹ đạo (:numref:`fig_diffusion-flow-map`). Gọi $\mathbf{x}_\tau$ là quỹ đạo đi qua $\mathbf{x}$ tại thời điểm $t$, và xét $s \leq r \leq t$.

<!--en:30435d4c-->
Đồng nhất thức *hợp thành* phát biểu rằng ghép hai bước nhảy nối tiếp sẽ thành một bước nhảy dài, $\Phi_{r \to s}(\Phi_{t \to r}(\mathbf{x})) = \Phi_{t \to s}(\mathbf{x})$. Hàm mất mát xây dựng trên tính chất này không cần tính đạo hàm mà chỉ cần gọi mô hình tại một mốc trung gian, và độ chính xác của mục tiêu phụ thuộc vào độ chính xác của các bước nhảy ngắn hơn tạo nên nó. Chưng cất lũy tiến :cite:`Salimans.Ho.2022` và mô hình đường tắt :cite:`Frans.Hafner.Levine.ea.2025` dựa trên đồng nhất thức này.

<!--en:c9cf5b9f-->
Đồng nhất thức *Lagrange* giữ cố định điểm xuất phát và cho thời điểm đích chuyển động. Khi đó điểm ảnh qua ánh xạ trôi theo trường vận tốc hệt như một hạt chất lỏng, $\partial_s \Phi_{t \to s}(\mathbf{x}) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}))$. Hàm mất mát dựa trên nó đòi hỏi phải biết vận tốc ngay tại điểm mà cú nhảy đáp xuống. Một mẫu huấn luyện đơn lẻ chỉ cung cấp vận tốc có điều kiện tại chính điểm $\mathbf{x}_t$ của nó, nên bắt buộc phải có mạng thầy cung cấp vận tốc tại điểm đáp, hoặc dùng chính vận tốc của ánh xạ dòng để tự dạy mình (Bài tập :exref:`ex_few-step-lagrangian`).

<!--en:843e9b63-->
Đồng nhất thức *Euler* giữ cố định thời điểm đích và trượt điểm xuất phát dọc theo quỹ đạo: mọi điểm nằm trên cùng một quỹ đạo đều phải ánh xạ về chung một đích đến,

<!--en:f41aab77-->
Hàm mất mát xây trên đồng nhất thức Euler cần một tích Jacobi – vector cùng vận tốc tại điểm xuất phát (nơi mẫu huấn luyện có sẵn vận tốc có điều kiện), và mục tiêu của nó chỉ liên quan tới đúng một cặp thời điểm mà không cần mốc trung gian hay kích thước bước rời rạc nào.

<!--en:e4d43372-->
Trên ví dụ Gauss một chiều, cả ba đồng nhất thức đều kiểm tra tay được dễ dàng: các tỷ số $k_s / k_t$ nhân hợp thành với nhau; điểm $\Phi_{t \to s}(x)$ khi theo dõi theo biến $s$ luôn giữ nguyên tọa độ chuẩn hóa nên chuyển động đúng theo dòng; và tọa độ chuẩn hóa là hằng số bất biến dọc theo từng quỹ đạo.

<!--en:e2ccd38d-->
![Ánh xạ dòng. Trái: các quỹ đạo của ODE dòng xác suất cho hỗn hợp một chiều gồm hai phân phối Gauss, đi từ nhiễu tại $t = 1$ (trên) xuống dữ liệu tại $t = 0$ (dưới); dây cung nối từ $(\mathbf{x}_t, t)$ tới $(\mathbf{x}_s, s)$ biểu diễn một bước nhảy của ánh xạ dòng. Phải, xét trên một quỹ đạo: hai bước nhảy qua mốc $r$ ghép thành một bước (hợp thành); cố định đầu xuất phát tại $t$ và di chuyển đầu đích (Lagrange); cố định đầu đích tại $s$ và trượt đầu xuất phát (Euler).](../img/mdl-diffusion-flow-map.svg)

<!--en:2324de23-->
Kết hợp cùng điều kiện biên tại $s = t$ (nơi ánh xạ là phép đồng nhất và đạo hàm theo $s$ bằng trường vận tốc), mỗi đồng nhất thức trong ba đồng nhất thức trên đều xác định duy nhất ánh xạ dòng. Chúng chỉ khác nhau ở đại lượng mà hàm mất mát cần tính. Dạng hợp thành đơn giản nhất; dạng Euler là dạng duy nhất không cần mốc thời gian trung gian lẫn vận tốc tại điểm đáp, đổi lại cần tính một tích Jacobi – vector. Cả mô hình nhất quán lẫn MeanFlow đều khai thác đồng nhất thức Euler; :citet:`Boffi.Albergo.VandenEijnden.2025` phân loại toàn bộ các phương pháp sinh ít bước theo đồng nhất thức mà chúng áp đặt.

<!--en:b6303e1c-->
### Mô hình nhất quán

<!--en:0dd99107-->
Phương pháp ánh xạ dòng đầu tiên chỉ giữ lại bước nhảy thẳng về đầu dữ liệu. Một *mô hình nhất quán* :cite:`Song.Dhariwal.Chen.ea.2023` là mạng $f(\mathbf{x}, t)$ được huấn luyện để xuất ra $\Phi_{t \to 0}(\mathbf{x})$ tại mọi thời điểm. Điều kiện huấn luyện của nó yêu cầu đầu ra không đổi khi điểm đầu vào trượt dọc theo một quỹ đạo, tức $\frac{d}{dt} f(\mathbf{x}_t, t) = \mathbf{0}$ kèm điều kiện biên $f(\mathbf{x}, 0) = \mathbf{x}$ – chính là đồng nhất thức Euler :eqref:`eq_diffusion-eulerian` xét tại $s = 0$.

<!--en:3eae2600-->
Trong *chưng cất nhất quán* (consistency distillation), Song và cộng sự cho mạng thầy bước một bước ODE giữa hai mốc thời gian kế cận trên lưới, rồi ép đầu ra của mạng trò tại hai điểm đó phải khớp nhau. Đầu ra ở mốc thời gian sớm hơn đóng vai trò mục tiêu cố định và được tính bằng bản sao trung bình trượt trọng số của mạng trò. Khi làm mịn lưới, tỷ số sai phân chia cho độ dài bước hội tụ về đạo hàm toàn phần ở trên – dạng liên tục mà :citet:`Lu.Song.2025` huấn luyện trực tiếp. *Huấn luyện nhất quán* (consistency training) bỏ hẳn mạng thầy: nó thay vận tốc của thầy bằng vận tốc $\boldsymbol\epsilon - \mathbf{x}_0$ trên đoạn thẳng nối của từng mẫu huấn luyện, tức vận tốc có điều kiện quen thuộc của khớp dòng.

<!--en:72593339-->
Chỉ một lần gọi mô hình nhất quán đã cho ra ngay một mẫu sinh. Tuy nhiên, lần gọi thứ hai không thể thực hiện bước nhảy từ $t = 1$ tới $t = 0.5$ vì mô hình chỉ học đích cuối cùng của quỹ đạo. Thay vào đó, nó phải *làm nhiễu lại*: đẩy mẫu vừa sinh quay ngược lên $t = 0.5$ bằng một vector nhiễu mới $\mathbf{x}_{0.5} = 0.5\, \mathbf{x}_0 + 0.5\,
\boldsymbol\epsilon'$, rồi lại ánh xạ về đầu dữ liệu từ vị trí có quỹ đạo ít cong hơn này. Ngược lại, ánh xạ dòng nhận cả hai mốc thời gian không cần làm nhiễu lại: hai lần gọi mạng là hai bước nhảy nối tiếp dọc trên cùng một quỹ đạo, và mẫu đầu ra vẫn là hàm tất định chỉ phụ thuộc vào nhiễu khởi phát ban đầu.

<!--en:5ed1008e-->
### Vận tốc trung bình và đồng nhất thức MeanFlow

<!--en:234bb6b8-->
Biểu diễn ánh xạ dòng thông qua vận tốc trung bình :eqref:`eq_diffusion-flow-map` giúp biến đồng nhất thức Euler thành mục tiêu hồi quy trực tiếp. Nhân vận tốc trung bình với độ dài khoảng thời gian để thu lại tích phân vận tốc, sau đó lấy đạo hàm theo $t$ dọc theo quỹ đạo trong khi giữ cố định $s$:

<!--en:e534d2e7-->
Áp dụng quy tắc đạo hàm của tích ở vế trái cho ta *đồng nhất thức MeanFlow* của :citet:`Geng.Deng.Bai.ea.2025`:

<!--en:6b4c4de3-->
Vận tốc trung bình bằng vận tốc tức thời ở điểm xuất phát trừ đi lượng hiệu chỉnh đo tốc độ thay đổi của chính vận tốc trung bình khi điểm xuất phát trượt dọc theo quỹ đạo. Thay :eqref:`eq_diffusion-flow-map` vào :eqref:`eq_diffusion-eulerian` xác nhận hai đồng nhất thức hoàn toàn tương đương. Đạo hàm toàn phần $\partial_t \bar{\mathbf{u}} + (\nabla_{\mathbf{x}} \bar{\mathbf{u}})\,
\mathbf{u}_t$ chính là tích Jacobi – vector của mạng $(\mathbf{x}, t)
\mapsto \bar{\mathbf{u}}(\mathbf{x}, s, t)$ theo vector tiếp tuyến $(\mathbf{u}_t, 1)$, được vi phân tự động chế độ thuận tính đồng thời cùng đầu ra với chi phí xấp xỉ một lượt lan truyền ngược. Nhờ vậy, mỗi bước huấn luyện chỉ đắt hơn mô hình vận tốc thông thường khoảng một lượt lan truyền ngược, cộng thêm một lần gọi mạng thầy nếu có dùng thầy.

<!--en:1d0eabaf-->
Đồng nhất thức trên trở thành hàm mất mát bằng cách hồi quy mạng về vế phải (được tính từ chính mạng đó nhưng giữ cố định không lấy đạo hàm qua mục tiêu). Trường vận tốc biên $\mathbf{u}_t$ chưa biết trước, nhưng có hai đại lượng thay thế được. Nếu có mạng thầy, thầy cung cấp ước lượng $\hat{\mathbf{u}}$ cho $\mathbf{u}_t(\mathbf{x}_t)$. Nếu không có thầy, vận tốc có điều kiện $\boldsymbol\epsilon - \mathbf{x}_0$ của mẫu huấn luyện đảm nhiệm được vai trò đó nhờ cùng nguyên lý đã làm nên khớp dòng: biểu thức mục tiêu là hàm affine của vận tốc (vừa xuất hiện trực tiếp, vừa đi qua vector tiếp tuyến của tích Jacobi – vector). Do đó, khi lấy trung bình trên mọi cặp dữ liệu sạch và nhiễu có thể tạo ra cùng $\mathbf{x}_t$, kỳ vọng của mục tiêu bằng đúng biểu thức mục tiêu khi thay vận tốc có điều kiện bằng $\mathbf{u}_t(\mathbf{x}_t)$, mà sai số bình phương lại đạt cực tiểu tại chính kỳ vọng có điều kiện ấy. Ký hiệu $\mathbf{u}_{\textrm{ref}}$ là *vận tốc tham chiếu* được chọn sử dụng, hàm mất mát tại một điểm huấn luyện là

<!--en:7879cfa7-->
trong đó $\mathrm{sg}$ là toán tử *ngắt gradient* (stop-gradient), đánh dấu đại lượng được xem như hằng số cố định khi lấy đạo hàm hàm mất mát. Toán tử này bắt buộc phải có để lập luận lấy trung bình vừa nêu còn hiệu lực, bởi lập luận đó chỉ đúng khi tham số mạng đi vào hàm mất mát duy nhất qua số hạng dự đoán. Nếu cho đạo hàm truyền xuyên qua cả mục tiêu, mạng có thể lách luật hạ thấp mất mát bằng cách bóp méo ma trận Jacobi bên trong mục tiêu nhằm thu hẹp phương sai của mục tiêu giữa các mẫu thay vì thỏa mãn đồng nhất thức vi phân (Bài tập :exref:`ex_few-step-stop-gradient`). Trong toàn bộ các bước suy dẫn, đây là chi tiết dễ mắc lỗi nhất khi lập trình lại, bởi mã nguồn đúng và mã nguồn sai chỉ khác nhau đúng một lời gọi ngắt gradient.

<!--en:80bf9430-->
Lời gọi tương ứng là `.detach()`.

<!--en:d31efb89-->
Lời gọi tương ứng là `jax.lax.stop_gradient`.

<!--en:15b4f873-->
Hàm mất mát trên mở ra hai trục lựa chọn: lấy $\mathbf{u}_{\textrm{ref}}$ từ nguồn nào, và để thời điểm đích $s$ tự do hay ghim cố định tại không. Bốn phương pháp chính rơi gọn vào bốn ô tổ hợp dưới đây (dù một số bài báo áp đặt đồng nhất thức bằng kỹ thuật khác đôi chút so với dạng mất mát này, và mỗi phương pháp có thêm các tinh chỉnh riêng được điểm qua ở :numref:`sec_diffusion-further-reading`).

<!--en:ea0749c3-->
| vận tốc tham chiếu $\mathbf{u}_{\textrm{ref}}$ | một thời điểm, $s = 0$ | hai thời điểm, $s \leq t$ |

<!--en:f75485aa-->
| $\hat{\mathbf{u}}$ của mạng thầy | chưng cất nhất quán | chưng cất ánh xạ dòng :cite:`Kim.Lai.Liao.ea.2024` |

<!--en:5773ffa6-->
| $\boldsymbol\epsilon - \mathbf{x}_0$ của mẫu dữ liệu | huấn luyện nhất quán | MeanFlow |

<!--en:438ccfea-->
Tại $s = 0$, :eqref:`eq_diffusion-flow-map` viết thành $f(\mathbf{x}, t) =
\mathbf{x} - t\, \bar{\mathbf{u}}(\mathbf{x}, 0, t)$, nên ô trên bên trái chính là chưng cất nhất quán ở dạng thời gian liên tục của :citet:`Lu.Song.2025`. Hàm `flow_map_error` lập trình :eqref:`eq_diffusion-flow-map-loss` trên từng mẫu cho đường đi tuyến tính dùng chung cho cả bốn ô: mạng `u` tính $\bar{\mathbf{u}}$, đặt `teacher=None` sẽ chọn vận tốc có điều kiện, còn hàm gọi bên ngoài quyết định cách lấy mẫu cặp thời gian và lấy trung bình.

<!--en:e9216092-->
Đạo hàm theo $t$ đi xuyên qua các đặc trưng mã hóa thời gian của mạng, và đó là lý do các mạng ánh xạ dòng dùng dải tần số chậm hơn phần còn lại của chương. Một đặc trưng $\sin(\omega t)$ có đạo hàm $\omega \cos(\omega t)$, nên mỗi đặc trưng đi vào mục tiêu sẽ bị nhân lên với tần số góc của chính nó. Các mạng khác trong chương nhìn biến $t$ ở tần số lên tới 64 (:numref:`sec_diffusion-denoising`); riêng các mạng ánh xạ dòng truyền `time_freqs=slow` gồm các tần số từ $10^{-4}$ đến một (được định nghĩa thành hằng `slow` ngay dưới đây). Tần số lớn cài những hệ số nhân khổng lồ vào đạo hàm (những đoạn mã nhúng trực tiếp $1000\, t$ sẽ nhân đạo hàm lên tới một nghìn lần) – nguồn gốc gây mất ổn định mà :citet:`Lu.Song.2025` đã chỉ ra trên các mô hình nhất quán.

<!--en:e394de6f-->
Một ánh xạ dòng đưa $\mathbf{x}_t$ tới $\mathbf{x}_s$ trong một bước nhảy $\mathbf{x}_s = \mathbf{x}_t - (t - s)\, \bar{\mathbf{u}}(\mathbf{x}_t, s,
t)$, nên bộ lấy mẫu ít bước chỉ việc chia đoạn $[0, 1]$ thành các khoảng đều nhau rồi nhảy qua từng khoảng.

<!--en:4436e780-->
Nếu thay $\bar{\mathbf{u}}$ bằng vận tốc tức thời $\mathbf{u}_t$, chính hàm lấy mẫu đó trở thành phương pháp Euler, nhờ vậy cả thầy lẫn trò đều dùng chung một hàm lấy mẫu. Lưu ý các bước nhảy chỉ đi theo một chiều: mọi hàm mất mát trong mục này đều lấy mẫu $s \leq t$, nên nếu muốn nghịch đảo từ mẫu sinh về nhiễu như cách :numref:`sec_diffusion-samplers` từng tích phân ngược ODE, ta sẽ cần huấn luyện ánh xạ dòng theo cả chiều ngược lại.

<!--en:3bac0a19-->
Đối với thí nghiệm trên ảnh ở cuối mục tiếp theo, mạng trò khởi tạo là bản sao nguyên vẹn từ U-Net của mạng thầy. Độ dài bước nhảy $t - s$ đi qua tầng nhúng thời gian riêng cùng một ánh xạ tuyến tính khởi tạo toàn số không rồi cộng vào vector nhúng của U-Net, sao cho ngay tại thời điểm bắt đầu huấn luyện ta có $\bar{\mathbf{u}}(\mathbf{x}, s, t)
= \hat{\mathbf{u}}(\mathbf{x}, t)$, tức trùng khít với vận tốc của mạng thầy.

<!--en:21765bae-->
## Huấn luyện ánh xạ dòng

<!--en:6dd0082b-->
### Hỗn hợp ba mode

<!--en:a5a2604c-->
Liệu hàm mất mát trên có hoạt động thực sự không, và vận tốc tham chiếu lấy từ đâu có quan trọng không? Hỗn hợp ba mode trả lời được cả hai câu hỏi, bởi trường vận tốc chính xác của nó cho ta biết một bộ lấy mẫu hoàn hảo sẽ in ra kết quả gì. Mạng thầy là một mô hình vận tốc được huấn luyện như ở :numref:`sec_diffusion-gaussian-paths`: một mạng `TimeMLP` đưa tọa độ điểm cùng các đặc trưng sin của $t$ đi qua các tầng có độ rộng 256, ở đây được huấn luyện trong 20 000 bước.

<!--en:f26a1270-->
Ba mạng trò lấp vào ba ô của :numref:`tab_diffusion-flow-map-methods`. Cả ba đều là các mạng `TimeMLP` nhận thời điểm xuất phát $t$ và độ dài khoảng nhảy $t - s$, được huấn luyện giống hệt mạng thầy và lặp lại sáu lần cho mỗi loại (hạt giống từ 2 đến 7) để ta phân biệt được tính chất thực của phương pháp với sự may rủi của một lượt chạy đơn lẻ. Mạng trò nhất quán lấy mẫu $t$ phân phối đều, cố định $s = 0$ và dùng vận tốc của thầy. Mạng trò chưng cất ánh xạ dòng lấy mẫu hai thời điểm phân phối đều, chọn giá trị nhỏ hơn làm $s$ và cũng dùng vận tốc của thầy; mạng trò MeanFlow lấy mẫu hai thời điểm theo cùng cách đó nhưng không dùng mạng thầy. Ô thứ tư – huấn luyện nhất quán – không cần một mạng trò riêng: hai lựa chọn cấu thành nó, tức chỉ học một mốc thời gian và dùng vận tốc của mẫu huấn luyện, đều đã được kiểm chứng riêng rẽ ở các mạng trò kia.

<!--en:b55f9ce4-->
Ta nên kỳ vọng giá trị mất mát bằng bao nhiêu? Mục tiêu của một mạng trò chưng cất là hàm tất định theo tọa độ điểm và hai mốc thời gian, nên mất mát của nó có thể tiến sát về số không. Ngược lại, mục tiêu của MeanFlow chứa vận tốc riêng của từng mẫu huấn luyện tới hai lần – một lần đóng vai trò $\mathbf{u}_{\textrm{ref}}$ và một lần làm hướng của vector tiếp tuyến – nên mất mát của nó không thể hạ xuống thấp hơn mức độ biến thiên của mục tiêu đó giữa các mẫu khác nhau tại cùng một điểm và cùng cặp thời điểm.

<!--en:02d839cd-->
Các mạng trò chưng cất kết thúc huấn luyện sát mức không, khoảng 0.03 đối với mạng trò hai mốc thời gian và từ 0.06 đến 0.08 đối với mạng trò nhất quán. MeanFlow kết thúc ở mức từ 76 đến 85 qua sáu lượt chạy, gấp khoảng một nghìn lần mất mát của mạng trò nhất quán. Phần lớn con số đó có thể chính là sàn phương sai – sự bất đồng cố hữu giữa các mẫu huấn luyện mà không mạng nơ-ron nào triệt tiêu được; ô mã không đo riêng giá trị sàn này nên bản thân con số mất mát nói lên rất ít về chất lượng mạng trò. Các lượt chạy MeanFlow phải được đánh giá qua mẫu sinh chứ không phải qua giá trị mất mát.

<!--en:7e0e784e-->
Tất cả các mô hình bây giờ đều xuất phát từ cùng 20 000 điểm của thí nghiệm Euler trước đó: mạng thầy dùng năm mươi bước Euler, mạng trò nhất quán dùng một bước nhảy hoặc hai bước kèm làm nhiễu lại tại $t = 0.5$, còn hai mạng trò hai mốc thời gian dùng một, hai hoặc bốn bước nhảy. Một tập mẫu mới bốc trực tiếp từ phân phối hỗn hợp cho biết kết quả chuẩn của một bộ lấy mẫu hoàn hảo. Mỗi hàng trong bảng ghi lại sai số lớn nhất trên ba trọng số mode của từng lượt chạy – gồm sáu giá trị ứng với thứ tự hạt giống cho mỗi loại mạng trò, và một giá trị cho dữ liệu thật cũng như cho mạng thầy. Tiếp theo, bảng báo cáo dưới dạng khoảng biến thiên qua các lượt chạy hai đại lượng: tỷ lệ điểm lạc (những mẫu nằm cách tâm mọi mode quá ba lần độ lệch chuẩn) và độ trải (trung bình bình phương khoảng cách từ các mẫu không bị lạc tới tâm mode của chúng, xem :numref:`sec_diffusion-denoising`).

<!--en:14aa570c-->
Chỉ sau một lần gọi mạng, mọi lượt chạy của mọi mạng trò đều đặt mẫu sinh lên đúng ba mode với trọng số sai lệch trong vòng 0.007 so với tỷ lệ 0.5/0.3/0.2. Ngay cả một tập 20 000 điểm lấy mẫu mới từ phân phối gốc cũng lệch từ 0.004 đến 0.005, nghĩa là chỉ một bước nhảy đã tái tạo đúng trọng số mode tới sát ngưỡng nhiễu lấy mẫu tự nhiên, và mạng trò chưng cất hai mốc thời gian giữ vững độ chính xác đó ở cả hai lẫn bốn bước nhảy. Tập mẫu gốc có khoảng 1% điểm lạc – chính là phần đuôi của mỗi phân phối Gauss vượt quá ba độ lệch chuẩn – còn mạng thầy với năm mươi bước có khoảng 1.5%. Cả hai mạng trò chưng cất đều có khoảng 2% điểm lạc sau một lần gọi mạng và giữ đúng độ trải của dữ liệu, đạt từ 0.45 đến 0.46 so với 0.47. Lần gọi mạng thứ hai kéo tỷ lệ điểm lạc của chúng xuống ngang hoặc thấp hơn cả mạng thầy, bất kể là làm nhiễu lại (từ 1.2% đến 1.5%) hay nhảy tiếp bước thứ hai (từ 1.0% đến 1.1%). Trên bài toán hỗn hợp này, việc làm nhiễu lại không gây thiệt hại nào nhìn thấy được qua các con số thống kê; thứ mà bước nhảy thứ hai giữ lại được là sự ghép cặp tất định giữa từng mẫu sinh với vector nhiễu khởi phát của nó. MeanFlow để lọt khoảng 4% điểm lạc sau một bước nhảy, và hình vẽ của nó bộc lộ thêm một khuyết tật thứ hai: các mode bị bó quá chặt, với độ trải chỉ từ 0.31 đến 0.34 sau một bước nhảy và từ 0.35 đến 0.40 sau hai và bốn bước. Đó cũng là lý do khiến mẫu bốn bước nhảy của nó không có nhiều điểm lạc hơn bản thân dữ liệu thật.

<!--en:74d1d19f-->
Sáu lượt chạy lặp lại cũng vạch rõ chỗ mà một lượt chạy đơn lẻ dễ gây ngộ nhận. Trọng số mode của mạng trò chưng cất luôn nằm trong sai số 0.006 ở hai và bốn bước nhảy trên mọi lượt chạy. MeanFlow thì không như vậy: sau bốn bước nhảy, có một hoặc hai trong sáu lượt chạy lệch từ 0.013 đến 0.023 – gấp từ hai đến sáu lần độ lệch tự nhiên của tập mẫu mới – trong khi các lượt còn lại giữ được sai số dưới 0.010. Như vậy, trọng số mode của MeanFlow sau nhiều bước nhảy phụ thuộc vào từng lượt huấn luyện, và một lượt chạy đơn lẻ không thể đại diện cho phương pháp; ngược lại, mạng trò chưng cất hoàn toàn ổn định.

<!--en:46f9bd89-->
Trong nhánh mã này, lượt chạy bị trôi trọng số là lượt dùng hạt giống 6 (cột thứ năm của bảng): lệch 0.023 sau bốn bước nhảy.

<!--en:3d45b42b-->
Trong nhánh mã này, các lượt chạy bị trôi trọng số là lượt dùng hạt giống 3 và 6 (cột thứ hai và thứ năm của bảng): lệch lần lượt 0.020 và 0.013 sau bốn bước nhảy. Riêng lượt chạy với hạt giống 3 đã lệch 0.012 ngay sau hai bước nhảy.

<!--en:5873a2dc-->
Phép đối chiếu trên khoanh vùng chính xác nguồn gốc của khuyết tật. Hai mạng trò hai mốc thời gian dùng chung kiến trúc mạng, chung các cặp thời điểm và số bước cập nhật, chỉ khác nhau duy nhất ở đại lượng vận tốc đặt bên trong mục tiêu. Thế nhưng khoảng độ trải của chúng không hề giao nhau: mọi lượt chạy chưng cất đều cao hơn mọi lượt chạy MeanFlow trên 0.1 sau một bước nhảy và ít nhất 0.06 sau hai cũng như bốn bước nhảy, trong khi sáu lượt chạy của cùng một loại mạng trò chỉ xê dịch tối đa 0.013 (chưng cất) và khoảng 0.04 (MeanFlow). Vậy trong thí nghiệm này, hiện tượng co hẹp mode bắt nguồn trực tiếp từ việc huấn luyện trên vận tốc có điều kiện của từng mẫu. Vì sao một mục tiêu nhiều nhiễu lại dẫn tới ánh xạ bị bó hẹp thay vì bị nhòe nhiễu là điều mà bản thân các lượt chạy chưa giải thích hết. Một mạng trò mới chỉ học được một phần số hạng hiệu chỉnh trong :eqref:`eq_diffusion-meanflow` sẽ hành xử nửa giống một bước Euler, mà các bước sải Euler dài thì làm co hẹp các mode theo đúng kiểu này (:numref:`sec_diffusion-samplers`) – tuy nhiên đó mới là một cách lý giải hợp lý chứ chưa phải định lý đã chứng minh. Ít nhất trên bài toán hỗn hợp, việc có mạng thầy rõ ràng rất đáng giá: huấn luyện trực tiếp từ dữ liệu giúp tiết kiệm lượt huấn luyện thầy nhưng lại đẩy sang cho trò một mục tiêu nhiễu hơn rất nhiều để tự lấy trung bình.

<!--en:e44c6205-->
### Fashion-MNIST

<!--en:5a8b5886-->
Mạng thầy cho dữ liệu ảnh là một mô hình U-Net dự đoán vận tốc không điều kiện, `UNet(ch=64)` với khoảng 1.2 triệu tham số, được huấn luyện trong 10 000 bước cập nhật dùng đặc trưng thời gian tần số chậm để mạng trò có thể khởi tạo trực tiếp bằng bản sao của nó. Hàm `train_regression` trả về bản trung bình trượt của các trọng số bên cạnh mạng vừa huấn luyện, và mạng lấy trung bình trọng số đó được dùng làm mạng thầy.

<!--en:fd0aba3f-->
Ta chấm điểm 1000 mẫu sinh bằng khoảng cách Fréchet (FD) ở :numref:`sec_diffusion-images` đối chiếu với 1000 ảnh kiểm tra: đó là khoảng cách giữa hai phân phối Gauss khớp trên các vector đặc trưng do một bộ phân loại Fashion-MNIST trích xuất từ hai tập ảnh. Giá trị này được đọc trong tương quan với mức sàn tính giữa hai tập con rời nhau gồm 1000 ảnh kiểm tra.

<!--en:caed21cb-->
Mạng trò là `UNetFlowMap` đã định nghĩa ở trên, khởi tạo từ một bản sao của mạng thầy và huấn luyện bằng vận tốc của thầy với cả hai mốc thời gian tự do. Một nửa số cặp thời gian đặt $s = t$, nơi mục tiêu hồi quy chính là vận tốc tức thời của mạng thầy: mạng trò xuất phát từ mạng thầy, và các cặp này giữ cho nó không quên trường vận tốc trong lúc học thực hiện các bước nhảy dài. Nửa còn lại lấy mẫu $s < t$ hệt như trên bài toán hỗn hợp. Xuất phát từ bộ trọng số đã huấn luyện, mạng trò học với tốc độ $2 \cdot 10^{-4}$ trong 5000 bước cập nhật trên các minibatch gồm 128 ảnh – bằng một nửa so với 10 000 bước của thầy. Ta huấn luyện hai mạng trò từ cùng một mạng thầy với hạt giống 2 và 3 để kiểm tra xem kết quả phụ thuộc bao nhiêu vào từng lượt chạy.

<!--en:07c8f955-->
Xuất phát từ cùng 1000 ảnh nhiễu, mạng thầy thực hiện từ 1 đến 50 bước Euler còn mỗi mạng trò thực hiện 1, 2 hoặc 4 bước nhảy, rồi ta vẽ đồ thị FD theo số lần gọi mạng. Bước đi đơn lẻ của mạng thầy chắc chắn sẽ rơi xuống bức ảnh trung bình – phiên bản trên không gian điểm ảnh của thất bại ở bài toán hỗn hợp – nên giá trị FD tại đó sẽ cao vượt hẳn mọi điểm đo khác.

<!--en:f9f09d61-->
FD của mạng thầy giảm từ khoảng 145 đến 170 ở một bước Euler xuống khoảng 80 ở hai bước, khoảng 7 ở mười bước và khoảng 2.6 ở năm mươi bước, so với mức sàn khoảng 0.8. Ở ngân sách ít bước, các mạng trò nằm thấp hơn đường cong này rất xa: một bước nhảy đạt FD từ 11 đến 12 (gấp khoảng bốn đến năm lần FD năm mươi bước của thầy), hai bước nhảy chỉ còn gấp gần hai lần, và bốn bước nhảy còn gấp từ 1.4 đến 1.5 lần – xấp xỉ mức mà mạng thầy phải mất hai mươi bước mới đạt tới. Gióng ngang qua đồ thị, hai bước nhảy của mạng trò nằm giữa mười và hai mươi bước Euler của mạng thầy, còn một bước nhảy nằm giữa bốn và mười bước. Hai mạng trò khớp nhau trong phạm vi một phần mười giá trị FD ở mọi ngân sách bước, nên các nhận xét trên đều đúng cho bất kỳ mạng trò nào trong hai mạng.

<!--en:265c9156-->
Một mạng trò chưng cất tốt nhất cũng chỉ tái tạo lại ODE của mạng thầy, nên đích hướng tới của nó là FD của nghiệm ODE chính xác của thầy – giá trị mà năm mươi bước Euler tiệm cận từ phía trên – chứ không phải mức sàn dữ liệu. Khoảng cách còn lại phụ thuộc bao nhiêu vào thời lượng huấn luyện là điều mà các lượt chạy ở đây chưa tách bạch được. Mỗi mạng trò của ta mới nhìn thấy 640 000 lượt ảnh; các mạng trò công bố trong các tài liệu nghiên cứu được huấn luyện trên lượng dữ liệu lớn hơn nhiều và tiến sát mạng thầy hơn đáng kể chỉ sau một bước :cite:`Song.Dhariwal.Chen.ea.2023,Lu.Song.2025`.

<!--en:448f60f6-->
Các hàng ảnh dưới đây được sinh ra từ cùng tám bức ảnh nhiễu: mạng thầy với năm mươi và hai bước Euler, cùng mạng trò hạt giống 2 với một và hai bước nhảy.

<!--en:cef5a803-->
Các hàng ảnh ăn khớp với nhau theo từng cột một. Hai bước Euler của mạng thầy chỉ vẽ ra những bóng xám mờ lấy trung bình các món đồ – đúng kiểu thất bại của bài toán hỗn hợp khi chiếu sang không gian điểm ảnh – và ở một số cột thậm chí còn chưa ra đúng loại trang phục mà năm mươi bước vẽ nên. Ngược lại, từ cùng nhiễu đầu vào đó, mạng trò đã vẽ ra đúng món trang phục của thầy ở hầu hết các cột ngay sau một lần gọi mạng duy nhất. Thứ mà một bước nhảy đánh mất là chi tiết tinh: họa tiết in và các đường kẻ sọc bị nhòe, đường viền đôi chỗ còn răng cưa và xuất hiện vài đốm loang nhỏ. Tới bước nhảy thứ hai, hầu hết các cột đã tiến rất gần chất lượng năm mươi bước của mạng thầy.

<!--en:b01123f9-->
## Khớp phân phối

<!--en:b53f5081-->
Một ánh xạ dòng luôn bị giới hạn bởi chính họ quỹ đạo mà nó học theo: mạng trò chưng cất bị chặn bởi ODE của mạng thầy, còn mạng trò học trực tiếp từ dữ liệu bị chặn bởi mức độ học đúng trường chính xác – vốn đã bộc lộ sự thiếu hụt độ trải trên bài toán hỗn hợp.

<!--en:744ba2b7-->
Con đường còn lại huấn luyện một bộ sinh một bước $g_{\boldsymbol\theta}(\mathbf{z})$ sao cho khớp phân phối đích thay vì bám theo từng quỹ đạo. Nếu chỉ khớp trực tiếp với các mẫu sinh của thầy bằng sai số bình phương, một bộ sinh như vậy sẽ vẽ ra các ảnh trung bình mờ nhòe: mạng không đủ sức tái tạo chuỗi tính toán dài của thầy trong một lượt truyền xuôi sẽ xem nhiều vector nhiễu khác nhau là tương tự nhau, mà sai số bình phương lại thưởng cho trung bình cộng các ảnh đầu ra của chúng (:numref:`sec_gan_beyond`). Mục đó cũng đã nêu hai cách khắc phục: dùng một bộ phê bình đối chiếu với ảnh thật :cite:`Sauer.Lorenz.Blattmann.ea.2023`, và chưng cất khớp phân phối :cite:`Yin.Gharbi.Zhang.ea.2024` không cần bộ phê bình. Phương pháp thứ hai làm nhiễu mẫu đầu ra của bộ sinh thành $\mathbf{x}_t = (1 - t)\,
g_{\boldsymbol\theta}(\mathbf{z}) + t\, \boldsymbol\epsilon$, rồi kéo giảm phân kỳ Kullback–Leibler giữa phân phối $q_{\boldsymbol\theta, t}$ của mẫu bị nhiễu và phân phối dữ liệu bị nhiễu $p_t$. Gradient của nó là

<!--en:75b29f79-->
Gradient này bằng hàm điểm của mạng trò trừ đi hàm điểm của mạng thầy, nên mỗi bước hạ gradient sẽ dịch chuyển từng mẫu bị nhiễu về vùng mà dữ liệu thật có mật độ lớn hơn mật độ mạng trò đang đặt tại đó. Mạng thầy cung cấp $\nabla \log p_t$ vì trên đường đi tuyến tính, hàm điểm là hàm affine của vận tốc (:numref:`sec_diffusion-gaussian-paths`), còn một mô hình khuếch tán thứ hai được huấn luyện song hành ngay trên các mẫu của mạng trò sẽ cung cấp $\nabla \log q_{\boldsymbol\theta, t}$ (:numref:`fig_diffusion-dmd`). Một mạng trò như vậy chỉ bị giới hạn bởi phân phối của mạng thầy chứ không bị trói vào từng quỹ đạo của thầy; tuy nhiên chỉ khi hàm mất mát có sự tham gia trực tiếp của ảnh thật – thông qua bộ phê bình như trong chưng cất đối kháng hoặc ghép thêm bộ phê bình vào khớp phân phối :cite:`Yin.Gharbi.Park.ea.2024` – mạng trò mới có thể vượt qua mạng thầy (:numref:`sec_gan-further-reading`). Cả hai biến thể đều không huấn luyện dọc theo quỹ đạo ODE, nên mẫu mà bộ sinh tạo ra từ một vector nhiễu cho trước không nhất thiết trùng với mẫu của thầy, kéo theo việc nghịch đảo và chỉnh sửa ảnh qua ODE không còn áp dụng được nữa.

<!--en:7248aa96-->
![Chưng cất khớp phân phối. Mạng trò ánh xạ nhiễu $\mathbf{z}$ thành mẫu sinh trong một bước, rồi mẫu này được làm nhiễu tới thời điểm $t$. Mạng thầy đóng băng cung cấp hàm điểm $\nabla \log p_t$ của dữ liệu bị nhiễu tại $\mathbf{x}_t$. Một mô hình khuếch tán thứ hai huấn luyện song hành trên các mẫu của mạng trò (màu cam) cung cấp hàm điểm $\nabla \log q_{\boldsymbol\theta, t}$ của các mẫu sinh bị nhiễu. Hiệu của hai hàm điểm chính là gradient truyền ngược về mạng trò (màu đỏ).](../img/mdl-diffusion-dmd.svg)

<!--en:8995d7f6-->
Lựa chọn phương pháp nào phụ thuộc trực tiếp vào ngân sách tính toán. Ở mức năm mươi lần gọi mạng, một mạng thầy đi kèm bộ giải tốt không cần thêm đợt huấn luyện thứ hai nào cả. Khi độ trễ là yếu tố sống còn, hãy chưng cất ánh xạ dòng hai mốc thời gian từ mạng thầy: trên Fashion-MNIST, chỉ hai bước nhảy của nó đã đạt chất lượng nằm giữa mười và hai mươi bước Euler của thầy. Khi không có mạng thầy, MeanFlow huấn luyện ánh xạ dòng trực tiếp từ dữ liệu, song trên bài toán hỗn hợp với sai số bình phương thuần túy mà ta sử dụng, nó lại sinh ra các mode bị bó quá chặt; công thức công bố trong bài báo gốc phải đánh lại trọng số cho hàm mất mát (Bài tập :exref:`ex_few-step-stop-gradient`). Khớp phân phối – dù có hay không có bộ phê bình – cũng rút xuống còn đúng một bước, đổi lại phải từ bỏ ánh xạ tất định từ nhiễu sang mẫu vốn cần thiết cho bài toán nghịch đảo và chỉnh sửa ảnh.

<!--en:467d7b29-->
Cả hai hướng tiếp cận trên đều khởi đi từ chung một đối tượng toán học: một đường đi liên tục mà dọc theo đó vận tốc hoặc hàm điểm được xác định. Không khái niệm nào trong hai khái niệm ấy còn tồn tại khi $\mathbf{x}$ là một chuỗi các token rời rạc – chủ đề của :numref:`sec_diffusion-discrete`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:da278d8b-->
Một bước Euler duy nhất của ODE dòng xác suất đi từ $t = 1$ về $t = 0$ làm sụp mọi điểm khởi phát xuống kỳ vọng dữ liệu $\mathbb{E}[\mathbf{x}_0]$ vì nó chỉ đi dọc tiếp tuyến ban đầu của một quỹ đạo cong. Ngược lại, ánh xạ dòng $\Phi_{t \to s}(\mathbf{x}_t) = \mathbf{x}_t - (t - s)\, \bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ dự đoán tổng độ dời tích phân dọc theo quỹ đạo ODE thông qua vận tốc trung bình $\bar{\mathbf{u}}$, và lấy đạo hàm theo $t$ sẽ thu được đồng nhất thức Euler hay đồng nhất thức MeanFlow $\bar{\mathbf{u}} = \mathbf{u}_t - (t - s)\, \frac{d}{dt}\bar{\mathbf{u}}$, cho phép huấn luyện chỉ với một tích Jacobi – vector chế độ thuận duy nhất cùng mục tiêu ngắt gradient. Việc kết hợp lựa chọn vận tốc tham chiếu $\mathbf{u}_{\textrm{ref}}$ (mạng thầy tiền huấn luyện $\hat{\mathbf{u}}$ so với vận tốc có điều kiện $\boldsymbol\epsilon - \mathbf{x}_0$) với miền thời gian ($s = 0$ so với $s \le t$) giúp thống nhất chưng cất nhất quán, huấn luyện nhất quán, chưng cất ánh xạ dòng và MeanFlow trong cùng một khuôn khổ. Trên hỗn hợp ba mode và Fashion-MNIST, chưng cất ánh xạ dòng từ mạng thầy bảo toàn độ trải nội mode và đạt chất lượng ngang 10–20 bước Euler của thầy chỉ sau 2–4 bước nhảy của trò, trong khi MeanFlow không dùng thầy được huấn luyện bằng sai số bình phương thuần túy trên vận tốc nhiễu của từng mẫu lại làm co hẹp các mode của hỗn hợp.

<!--en:2294243a-->
## Bài tập

<!--en:3e4abab7-->
1. **Một và hai bước Euler.**
    1. Một bước duy nhất của bộ lấy mẫu tất định đi từ nhiễu thuần túy về $t = 0$
       luôn trả về $\mathbb{E}[\mathbf{x}_0]$ từ mọi điểm khởi phát, bất kể đường đi
       được chọn (:numref:`sec_diffusion-integration`). Điều đó có còn đúng cho
       một bước Euler theo biến $t$, tức $\mathbf{x} - \mathbf{u}_1(\mathbf{x})$, trên
       đường đi cosin $\alpha_t = \cos\frac{\pi t}{2}$,
       $\sigma_t = \sin\frac{\pi t}{2}$ hay không? Bước đó trả về giá trị gì, và
       vì sao bước Euler theo $t$ lại phụ thuộc vào đường đi trong khi bước theo
       $\bar\sigma$ thì không?
    1. Cho dữ liệu gồm hai điểm $\pm a$ trong không gian một chiều với xác suất bằng nhau
       trên đường đi tuyến tính. Hãy chứng minh rằng
       $\mathbb{E}[x_0 \mid x_t = x] = a \tanh\big(a (1 - t) x / t^2\big)$
       và hai bước Euler có độ dài $\tfrac12$ ánh xạ điểm khởi phát $x$ tới
       $a \tanh(a x)$. :numref:`subsec_mdl-fm-two-point` trình bày dòng chính xác
       của ví dụ này.
    1. Với $a = 2$, có bao nhiêu phần mẫu sinh sau hai bước nằm trong khoảng cách $0.1$
       tính từ một điểm dữ liệu? Ánh xạ dòng chính xác $\Phi_{1 \to 0}$ đưa điểm
       $x$ tới đâu?
   :exlabel:`ex_few-step-one-step-mean`

<!--en:e8965bb6-->
1. [code] **Reflow trên hỗn hợp.** ● Phương pháp Reflow :cite:`Liu.Gong.Liu.2022`
   huấn luyện lại mô hình vận tốc trên các cặp gồm một vector nhiễu và mẫu sinh mà
   mô hình hiện tại tạo ra từ vector nhiễu đó.
    1. Hãy lấy mẫu 20 000 vector nhiễu, tích phân mạng thầy của mục này bằng
       năm mươi bước Euler, rồi huấn luyện một mạng `TimeMLP` mới trên các cặp thu được với
       hàm mất mát vận tốc và cùng cấu hình của mạng thầy.
    1. Hãy báo cáo trọng số mode và tỷ lệ điểm lạc của mô hình mới tại 1, 2, 4 và 10
       bước Euler, cùng khoảng cách trung bình từ các quỹ đạo năm mươi bước của nó
       tới dây cung tương ứng, đặt cạnh các đại lượng tương tự của mạng thầy.
    1. Phép Reflow loại bỏ được lỗi nào của mạng thầy, kế thừa lỗi nào
       và sinh thêm lỗi nào? Một vòng Reflow thứ hai sẽ tác động thế nào lên từng loại lỗi đó?
   :exlabel:`ex_few-step-reflow`

<!--en:c31bae40-->
1. **Hàm mất mát Lagrange.** ● :citet:`Boffi.Albergo.VandenEijnden.2025`
   huấn luyện ánh xạ dòng bằng đồng nhất thức Lagrange.
    1. Hãy thay :eqref:`eq_diffusion-flow-map` vào $\partial_s
       \Phi_{t \to s}(\mathbf{x}) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}))$
       và suy ra đồng nhất thức cho $\bar{\mathbf{u}}$ có chứa
       vận tốc tại điểm đầu ra của bước nhảy.
    1. Vì sao vận tốc có điều kiện $\boldsymbol\epsilon - \mathbf{x}_0$
       không thể dùng trong đồng nhất thức này, khiến ta bắt buộc phải có một mô hình vận tốc? Hãy chứng minh
       rằng chính vận tốc tức thời của ánh xạ dòng $\bar{\mathbf{u}}(\cdot, s, s)$ có thể
       đảm nhận vai trò đó để một mạng duy nhất tự huấn luyện chính nó.
    1. [code] Hãy huấn luyện một mạng trò như vậy trên hỗn hợp và so sánh với
       mạng trò MeanFlow về tỷ lệ điểm lạc cũng như chi phí huấn luyện mỗi bước.
   :exlabel:`ex_few-step-lagrangian`

<!--en:48baa9c3-->
1. [code] **Ngắt gradient và đánh trọng số.** Hai chi tiết trong
   :eqref:`eq_diffusion-flow-map-loss` quyết định nghiệm cực tiểu của hàm mất mát là gì.
    1. Hãy chép `flow_map_error` sang một ô mã mới và bỏ toán tử ngắt gradient trên
       mục tiêu. Hãy huấn luyện mạng trò MeanFlow trên hỗn hợp bằng hàm mất mát này
       rồi báo cáo trọng số mode, tỷ lệ điểm lạc và độ trải ở chế độ một bước. Hãy viết tường minh
       gradient của hàm mất mát khi lấy đạo hàm qua cả mục tiêu và chỉ ra
       số hạng mà toán tử ngắt gradient đã loại bỏ. Mạng có thể thay đổi đại lượng nào
       để hạ thấp mất mát này mà không cần thỏa mãn :eqref:`eq_diffusion-meanflow`?
    1. Song và cộng sự tính mục tiêu bằng trung bình trượt bộ trọng số của
       mạng trò để thay thế. Hãy lập trình biến thể này bằng `d2l.EMA` và so sánh kết quả.
    1. Công thức huấn luyện MeanFlow trên ImageNet :cite:`Geng.Deng.Bai.ea.2025` chia
       sai số bình phương $e$ của mỗi mẫu cho $e + c$ (giữ cố định không lấy đạo hàm) với hằng số nhỏ
       $c$, sao cho gradient trùng với gradient của $\log(e + c)$. Sai số bình phương đạt
       cực tiểu tại kỳ vọng có điều kiện của mục tiêu; vậy hàm mất mát đánh trọng số này đặt
       điểm cực tiểu gần giá trị đặc trưng nào? Khi không có mạng thầy, các
       mục tiêu tại một điểm nhiễu của hỗn hợp trải ra trên cả ba mode:
       hãy dự đoán trọng số mode của các mẫu sinh một bước nhảy, sau đó huấn luyện mạng trò MeanFlow
       với trọng số này cùng $c = 10^{-3}$ để kiểm chứng.
    1. Trên ảnh $28 \times 28$, đại lượng $e$ lấy tổng của 784 sai số bình phương thành phần. Hãy lập luận vì sao
       khi đó đại lượng này biến thiên ít hơn rất nhiều giữa các mẫu tại cùng cặp $(s, t)$ so với
       trong không gian hai chiều, khiến trọng số trên chủ yếu đóng vai trò đánh trọng số
       giữa các mốc thời gian. Thí nghiệm trên hỗn hợp cho bạn biết điều gì về
       công thức huấn luyện trên ảnh, và điều gì nó chưa thể phản ánh?
   :exlabel:`ex_few-step-stop-gradient`

<!--en:57410adb-->
1. [code] **Mạng trò có dẫn hướng.** ● Dẫn hướng không cần bộ phân loại như ở
   :numref:`subsec_diffusion-images-guided` phải gọi mạng hai lần
   trong mỗi bước. :citet:`Meng.Rombach.Gao.ea.2023` chưng cất trường vận tốc đã dẫn hướng
   vào một mạng duy nhất, giúp giảm một nửa chi phí của từng bước ngay cả trước khi giảm số
   bước lấy mẫu. Hãy huấn luyện mạng U-Net có điều kiện theo lớp của
   :numref:`sec_diffusion-images` với `time_freqs=slow` hệt như cách huấn luyện mạng thầy cho ảnh
   của mục này, rồi chưng cất nó sang một mạng trò hai mốc thời gian có vận tốc tham chiếu
   $\mathbf{u}_{\textrm{ref}}$ là vận tốc đã dẫn hướng
   $\tilde{\mathbf{u}}$, tức `d2l.cfg(teacher, c, 2.0)` ứng với các nhãn ngẫu nhiên $c$,
   đồng thời đưa nhãn lớp làm đầu vào cho mạng trò.
    1. Hãy so sánh FD và tỷ lệ khớp giữa lớp dự đoán với lớp
       yêu cầu của mạng thầy dùng năm mươi bước Euler có dẫn hướng và mạng
       trò dùng một, hai và bốn bước nhảy.
    1. Mỗi mẫu sinh tốn bao nhiêu lần gọi mạng trong từng trường hợp?
    1. Meng và cộng sự còn đưa cả cường độ dẫn hướng vào làm đầu vào của mạng trò.
       Bạn sẽ lấy mẫu cường độ này như thế nào trong lúc huấn luyện, và khi đó mạng trò
       mang lại khả năng gì mà một mạng trò chưng cất cố định tại $\gamma = 2$ không có?
   :exlabel:`ex_few-step-guided-student`

<!--en:8b826e5b-->
1. **Khớp các phân phối bị nhiễu.** ● Chưng cất khớp phân phối
   :cite:`Yin.Gharbi.Zhang.ea.2024` huấn luyện bộ sinh một bước
   $\mathbf{x} = g_{\boldsymbol\theta}(\mathbf{z})$ theo gradient
   :eqref:`eq_diffusion-dmd-gradient`, trong đó $q_{\boldsymbol\theta, t}$ là
   phân phối của các mẫu sinh đã làm nhiễu $\mathbf{x}_t$.
    1. Hãy suy ra :eqref:`eq_diffusion-dmd-gradient`. Vì sao số hạng xuất hiện từ
       sự phụ thuộc trực tiếp của bản thân mật độ $q_{\boldsymbol\theta, t}$ vào
       $\boldsymbol\theta$ lại triệt tiêu?
    1. Trong không gian một chiều, xét bộ sinh $m + b z$ với $b > 0$ và
       phân phối dữ liệu $\mathcal{N}(\mu, v)$. Hãy viết biểu thức dạng đóng của
       $D_{\textrm{KL}}(q_t \,\|\, p_t)$ trên đường đi tuyến tính
       và chứng minh rằng $m = \mu$, $b^2 = v$ là điểm cực tiểu duy nhất tại mọi
       $t < 1$.
    1. Cho phân phối dữ liệu là $\tfrac12 \mathcal{N}(-2, 0.25) + \tfrac12 \mathcal{N}(2, 0.25)$.
       Hãy tính $D_{\textrm{KL}}(q_t \,\|\, p_t)$ bằng cầu phương số trên lưới
       $(m, b)$ tại $t \in \{0.1, 0.3, 0.5, 0.9\}$ và xác định điểm cực tiểu
       ứng với từng giá trị $t$. Vì sao giá trị cực tiểu lại nằm gần $\log 2$ khi $t$ nhỏ? Hãy liên hệ
       kết quả này với hiện tượng bỏ sót mode trong GAN (:numref:`subsec_gan_mode_dropping`)
       và sự hòa nhập các mode dưới tác động của nhiễu (Bài tập
       :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging` trong :numref:`sec_mdl-fokker-planck-probability-flow`).
       Việc ưu tiên trọng số cho các mức nhiễu ở $t$ lớn đem lại lợi ích gì cho bộ sinh
       Gauss này, và điều gì không cách đánh trọng số nào khắc phục được cho nó?
   :exlabel:`ex_few-step-matching-noised`

<!--en:5903b8ca-->
[Thảo luận](https://d2l.discourse.group/t/36893)

<!--en:27c0d252-->
Sinh mẫu ít bước: ánh xạ dòng, tính nhất quán và chưng cất<br>**quỹ đạo ODE cong · dòng chỉnh lưu và Reflow · ánh xạ dòng và vận tốc trung bình · đồng nhất thức MeanFlow · mô hình nhất quán · DMD**

<!--en:e9910006-->
::: {.slide title="Vì sao mô hình khuếch tán tiêu chuẩn không thể nhảy một bước?"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:2feb9d48-->
- **Vận tốc $\neq$ độ dời:** Mạng vận tốc $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t)$ chỉ dự đoán tiếp tuyến tức thời $d\mathbf{x}_t/dt$ tại thời điểm $t$, chứ không dự đoán dây cung nối tới $t = 0$.

<!--en:37249119-->
- **Quỹ đạo cong gây vọt lố theo phương tiếp tuyến:** Ngay cả khi có trường chính xác $\mathbf{u}_t$, bước nhảy Euler 1 bước từ $t = 1$ đi theo $\mathbf{u}_1(\mathbf{x}_1) = \mathbf{x}_1 - \mathbb{E}[\mathbf{x}_0]$ sẽ gom sụp mọi mẫu về kỳ vọng toàn cục $\mathbb{E}[\mathbf{x}_0]$.

<!--en:831c010a-->
- **Hai con đường rút xuống 1–4 bước:** Duỗi thẳng hoặc tích phân sẵn quỹ đạo qua **Reflow / ánh xạ dòng**, hoặc khớp trực tiếp phân phối qua **DMD / ADD**.

<!--en:974c824b-->
::: {.slide title="Định lượng sự thất bại của Euler ít bước trên trường chính xác"}

<!--en:9da8fb83-->
[1, 2, 4 và 10 bước Euler trên hỗn hợp 2D]{.kicker}

<!--en:89bd23a5-->
Chạy phương pháp Euler trên trường vận tốc hỗn hợp chính xác `mix.velocity` từ $20{,}000$ điểm Gauss khởi phát thiết lập mốc cơ sở mà các bộ sinh ít bước phải đánh bại:

<!--en:bf5a1771-->
- **1 bước Euler:** Gom sụp $100\%$ điểm khởi phát vào $(-0.5, -0.7)$ nằm giữa thung lũng trống không (`weights` $[1, 0, 0]$, $100\%$ điểm lạc).

<!--en:ebe49c62-->
- **2 bước Euler:** Tách thành ba cụm nhưng vẫn để sót **$\approx 25\%$ điểm lạc** và làm méo nặng trọng số mode thành **$[0.64, 0.22, 0.14]$** (so với $[0.50, 0.30, 0.20]$) do nửa bước đầu kéo mọi điểm về $(-0.5, -0.7)$ nằm gần mode 1 nhất.

<!--en:d60f8ae8-->
- **4 so với 10 bước Euler:** Tỷ lệ điểm lạc vẫn còn $\approx 6.5\%$ ở $4$ bước trước khi hạ xuống $\approx 2\%$ ở $10$ bước ($\approx 1\%$ trên dữ liệu thực).

<!--en:44fb27e0-->
::: {.slide title="Dòng chỉnh lưu và Reflow: duỗi thẳng quỹ đạo"}

<!--en:76f3c8c6-->
[Ghép cặp lại nhiễu và dữ liệu dọc theo dây cung ODE]{.kicker}

<!--en:628e3c59-->
- **Vì sao các dây cung độc lập làm cong ODE:** Các đoạn thẳng lấy mẫu độc lập $(1-t)\mathbf{x}_0 + t\boldsymbol\epsilon$ cắt nhau khắp không gian, buộc các quỹ đạo ODE biên (vốn không được cắt nhau) phải uốn cong vòng qua giao điểm.

<!--en:0efdcd20-->
- **Reflow (Liu, Gong và Liu, 2022):** Ghép nhiễu $\mathbf{z}$ với điểm cuối ODE của thầy $\hat{\mathbf{x}}_0 = \Phi_{1 \to 0}(\mathbf{z})$ để thu được các dây cung gần như không cắt nhau, đổi lại tốn bước sinh trọn tập dữ liệu nhân tạo và kế thừa lỗi của mạng thầy.

<!--en:085dfa47-->
::: {.slide title="Ánh xạ dòng và trường vận tốc trung bình"}

<!--en:46254f66-->
[Học nghiệm của ODE thay vì đạo hàm của nó]{.kicker}

<!--en:dbfea6e7-->
Thay vì duỗi thẳng quỹ đạo bằng cách ghép cặp lại dữ liệu, ta huấn luyện mạng xuất thẳng **ánh xạ dòng** $\Phi_{t \to s}(\mathbf{x}_t)$ – điểm đích chính xác mà quỹ đạo ODE đi qua $(\mathbf{x}_t, t)$ đáp xuống tại thời điểm $s \le t$:

<!--en:ac2a95af-->
- **Vận tốc trung bình $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$:** Trung bình theo thời gian của vận tốc dọc trên quỹ đạo cong qua đoạn $[s, t]$.

<!--en:9f8c486b-->
- **Điều kiện biên khi độ dài bước tiến về không ($s \to t$):** Khi $s \to t$, vận tốc trung bình suy biến về đúng vận tốc tức thời:
  $$\bar{\mathbf{u}}(\mathbf{x}_t, t, t) = \mathbf{u}_t(\mathbf{x}_t)$$

<!--en:c4cd88ab-->
- **Lấy mẫu một bước và nhiều bước:** Chỉ một lần tính $\mathbf{x}_1 - \bar{\mathbf{u}}(\mathbf{x}_1, 0, 1)$ đã nhảy thẳng từ nhiễu về dữ liệu.

<!--en:887b2032-->
::: {.slide title="Ví dụ minh họa: ánh xạ dòng chính xác trên dữ liệu Gauss 1D"}

<!--en:1a2b1e35-->
[Vì sao vận tốc trung bình bảo toàn độ trải trong khi Euler co sụp]{.kicker}

<!--en:dd4c9df7-->
- **Bảo toàn chính xác phân vị:** Với $x_0 \sim \mathcal{N}(2, 0.5^2)$ và $k_t = \sqrt{0.25(1-t)^2 + t^2}$, ODE 1D giữ nguyên điểm chuẩn hóa z-score từ $t=1$ ($k_1 = 1$) về $s=0$ ($k_0 = 0.5$).

<!--en:0d139b3f-->
- **Bước nhảy Euler 1 bước ($u_1(x) = x - 2$):** Đáp xuống $x - (x - 2) = \mathbf{2}$, làm phương sai sụp về không.

<!--en:2ed7c331-->
- **Bước nhảy ánh xạ dòng 1 bước ($\bar{u}(x, 0, 1) = 0.5x - 2$):** Đáp xuống $x - (0.5x - 2) = \mathbf{2 + 0.5x} \sim \mathcal{N}(2, 0.5^2)$.

<!--en:68a9a2e7-->
::: {.slide title="Ba đồng nhất thức vi phân đặc trưng cho ánh xạ dòng"}

<!--en:66b729a6-->
[Công thức hợp thành, Lagrange và Euler]{.kicker}

<!--en:84e2afd4-->
- **1. Hợp thành (nửa nhóm):** $\Phi_{r \to s}(\Phi_{t \to r}(\mathbf{x}_t)) = \Phi_{t \to s}(\mathbf{x}_t)$, gọi mạng trò hai lần qua mốc $r$ và không cần đạo hàm (chưng cất lũy tiến, mô hình đường tắt).

<!--en:89007d56-->
- **2. Lagrange (di chuyển điểm đích $s$):** $\partial_s \Phi_{t \to s}(\mathbf{x}_t) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}_t))$, cần tính vận tốc $\mathbf{u}_s$ tại điểm đáp $\Phi_{t \to s}(\mathbf{x}_t)$.

<!--en:81563c96-->
- **3. Euler (di chuyển điểm xuất phát $t$):** $\partial_t \Phi_{t \to s} + (\nabla_{\mathbf{x}}\Phi_{t \to s})\mathbf{u}_t = \mathbf{0}$, chỉ tính vận tốc $\mathbf{u}_t$ tại điểm xuất phát $\mathbf{x}_t$ qua 1 phép JVP chế độ thuận (mô hình nhất quán, MeanFlow).

<!--en:766b5296-->
::: {.slide title="Mô hình nhất quán: học bước nhảy thẳng về t = 0"}

<!--en:91947990-->
[Áp đặt tính bất biến dọc theo quỹ đạo]{.kicker}

<!--en:65d67025-->
- **Cố định điểm đích $s = 0$ (Song và cộng sự, 2023):** Ép $f_{\boldsymbol\theta}(\mathbf{x}_t, t) = \Phi_{t \to 0}(\mathbf{x}_t)$ không đổi dọc theo mọi quỹ đạo kèm điều kiện biên $f_{\boldsymbol\theta}(\mathbf{x}_0, 0) = \mathbf{x}_0$.

<!--en:ea2fc585-->
- **Vì sao lấy mẫu nhiều bước phải làm nhiễu lại ngẫu nhiên:** Vì $f_{\boldsymbol\theta}$ chỉ biết nhảy về $s = 0$, bước thứ hai buộc phải làm nhiễu lại $\hat{\mathbf{x}}_0$ lên $t = 0.5$ bằng nhiễu mới $\boldsymbol\epsilon'$, đánh mất tính song ánh ODE tất định.

<!--en:58d1ab89-->
::: {.slide title="Suy ra đồng nhất thức MeanFlow hai mốc thời gian"}

<!--en:90b806c5-->
[Mục tiêu hồi quy chính xác cho vận tốc trung bình]{.kicker}

<!--en:e176a08d-->
- **Suy dẫn từ quy tắc đạo hàm tích (Geng và cộng sự, 2025):** Lấy vi phân $(t - s)\,\bar{\mathbf{u}}(\mathbf{x}_t, s, t) = \int_s^t \mathbf{u}_\tau(\mathbf{x}_\tau)\,d\tau$ theo $t$ khi cố định $s$ cho ra mục tiêu điểm bất động tường minh cho $\bar{\mathbf{u}}$.

<!--en:51f93131-->
- **Một phép JVP chế độ thuận duy nhất:** Dọc theo $d\mathbf{x}_t/dt = \mathbf{u}_t$, đạo hàm toàn phần $\frac{d}{dt}\bar{\mathbf{u}} = \partial_t\bar{\mathbf{u}} + (\nabla_{\mathbf{x}}\bar{\mathbf{u}})\mathbf{u}_t$ chính là một phép JVP theo vector tiếp tuyến $(\mathbf{u}_t, 1)$.

<!--en:117e3ad0-->
::: {.slide title="Hàm mất mát ánh xạ dòng hợp nhất và quy tắc ngắt gradient"}

<!--en:a43f5721-->
[Bốn phương pháp sinh ít bước trong một phương trình]{.kicker}

<!--en:d243c163-->
- **Hợp nhất bảng 2×2:** Chọn giữa mạng thầy $\hat{\mathbf{u}}_{\boldsymbol\phi}$ với vận tốc có điều kiện $\boldsymbol\epsilon - \mathbf{x}_0$, kết hợp với $s = 0$ hoặc $s \le t$ sẽ lần lượt thu lại **chưng cất nhất quán**, **chưng cất ánh xạ dòng**, **huấn luyện nhất quán** và **MeanFlow**.

<!--en:c81eeecb-->
- **Bắt buộc ngắt gradient $\mathrm{sg}[\cdot]$:** Đóng băng $\boldsymbol\theta$ bên trong mục tiêu ngăn mạng trò lách luật giảm phương sai bằng cách làm sụp $\nabla_{\mathbf{x}}\bar{\mathbf{u}}_{\boldsymbol\theta}$.

<!--en:266e9593-->
::: {.slide title="Lập trình sai số ánh xạ dòng và nhúng thời gian tần số chậm" layout="tight"}

<!--en:63942fb9-->
[Tránh mất ổn định JVP trong đặc trưng thời gian]{.kicker}

<!--en:ff3ca392-->
Trong mã nguồn, `flow_map_error` tính đồng thời $\bar{\mathbf{u}}_{\boldsymbol\theta}$ và đạo hàm theo hướng $d\bar{\mathbf{u}}_{\boldsymbol\theta}/dt$ chỉ trong một lời gọi `jvp`:

<!--en:94fc7b67-->
::: {.slide title="Lập trình sai số ánh xạ dòng và nhúng thời gian tần số chậm (tiếp)" layout="tight"}

<!--en:63942fb9-2-->
[Tránh mất ổn định JVP trong đặc trưng thời gian]{.kicker}

<!--en:9a939d0b-->
- **Vì sao ánh xạ dòng dùng tần số thời gian hình sin chậm (`slow = (1e-4, 1.0)`):**
  - Lấy vi phân $\sin(\omega t)$ theo $t$ làm nhân đặc trưng với tần số góc của nó: $\frac{d}{dt}\sin(\omega t) = \omega\cos(\omega t)$.
  - Nhúng thời gian khuếch tán tiêu chuẩn dùng $\omega$ lên tới $64$ hoặc $1{,}000$, làm khuếch đại gradient JVP bên trong mục tiêu lên $64\times$ đến $1{,}000\times$ và gây mất ổn định huấn luyện nhất quán (Lu và Song, 2025). Giới hạn $\omega \le 1.0$ giữ đạo hàm theo thời gian ở cỡ $O(1)$.

<!--en:886854c4-->
::: {.slide title="Huấn luyện ba mạng trò ít bước trên hỗn hợp 2D"}

<!--en:90d5136c-->
[So sánh chưng cất và MeanFlow không cần thầy]{.kicker}

<!--en:eb5ae780-->
Từ mạng thầy `TimeMLP` huấn luyện 20 000 bước, ta huấn luyện sáu hạt giống ngẫu nhiên (`seeds 2..7`) cho ba loại mạng trò – `consistency` ($s = 0$, có thầy), `distillation` ($s \le t$, có thầy) và `MeanFlow` ($s \le t$, không thầy):

<!--en:e51530de-->
- **Vì sao mất mát chưng cất tiến về $0$ trong khi MeanFlow đi ngang quanh $\approx 80$:**
  - Các mạng trò chưng cất hồi quy về một hàm tất định theo $(\mathbf{x}_t, s, t)$ do mạng thầy cung cấp, đạt mức $\approx 0.03$–$0.08$.
  - MeanFlow thay vận tốc có điều kiện nhiễu của từng mẫu $\boldsymbol\epsilon - \mathbf{x}_0$ vào cả $\mathbf{u}_{\textrm{ref}}$ lẫn vector tiếp tuyến JVP $(\mathbf{u}_{\textrm{ref}}, 1)$, tạo ra sàn phương sai có điều kiện bất khả quy rất lớn ($\approx 76$–$85$).

<!--en:bd038e9f-->
::: {.slide title="Đánh giá các mạng trò ít bước trên hỗn hợp 2D"}

<!--en:c785151a-->
[1, 2 và 4 lần gọi mạng qua sáu hạt giống huấn luyện]{.kicker}

<!--en:e042bd6e-->
Đánh giá toàn bộ 18 mạng trò đã huấn luyện trên $20{,}000$ điểm khởi phát Gauss đối chiếu với mạng thầy Euler 50 bước và dữ liệu thật:

<!--en:8c984381-->
::: {.slide title="Đánh giá các mạng trò ít bước trên hỗn hợp 2D (kết quả)" layout="tall-output"}

<!--en:c785151a-2-->
[1, 2 và 4 lần gọi mạng qua sáu hạt giống huấn luyện]{.kicker}

<!--en:250b2c66-->
Sai số trọng số mode ứng với từng hạt giống trong sáu hạt giống, tỷ lệ mẫu lạc giữa các mode và độ trải nội mode:

<!--en:08c5edb8-->
::: {.slide title="Phân tích khuyết tật co hẹp mode khi không có thầy"}

<!--en:e3258ce8-->
[Vì sao trường vận tốc của mạng thầy tiền huấn luyện đáng giá]{.kicker}

<!--en:5dc9d79a-->
So sánh sáu hạt giống độc lập của phương pháp hai mốc thời gian `distillation` với `MeanFlow` không dùng thầy giúp tách riêng tác động chính xác của việc thay vận tốc biên của thầy $\hat{\mathbf{u}}_t(\mathbf{x}_t)$ bằng $\boldsymbol\epsilon - \mathbf{x}_0$:

<!--en:e65bc74c-->
| Phương pháp và ngân sách bước | Sai số trọng số mode lớn nhất (6 hạt giống) | Tỷ lệ điểm lạc ($>3s$) | Độ trải nội mode | Kết quả chính |

<!--en:e607fb1d-->
| **Dữ liệu hỗn hợp thực** | $0.005$ (nhiễu lấy mẫu) | $1.1\%$ | **$0.474$** | *(Mục tiêu chân lý gốc)* |

<!--en:f3d8be69-->
| **Mạng thầy (50 bước Euler)** | $0.003$ | $1.5\%$ | **$0.46$** | Bám sát phân phối dữ liệu |

<!--en:764444a3-->
| **Nhất quán ($s=0$), 1 bước nhảy** | $0.002$–$0.006$ | $1.9\%$–$2.1\%$ | **$0.453$–$0.463$** | Trọng số và độ trải 1 bước chính xác |

<!--en:e482c9f9-->
| **Chưng cất ($s \le t$), 1 / 2 / 4 bước nhảy** | $0.001$–$0.006$ (mọi hạt giống) | $2.0\% \to \mathbf{1.0\%}$ | **$0.45$–$0.47$** | Bảo toàn độ trải và ánh xạ tất định |

<!--en:cf5191fe-->
| **MeanFlow (không thầy), 1 / 4 bước nhảy** | $\le 0.007 \to$ lên tới $\mathbf{0.02}$ | $\approx 4\% \to \approx 1\%$ | **$0.31$–$0.34 \to 0.35$–$0.39$** | **Co hẹp độ trải mode $\approx 30\%$ (1 bước nhảy), $15$–$25\%$ (4 bước nhảy)** |

<!--en:36470879-->
**Vì sao tiếp tuyến JVP nhiễu làm co hẹp độ trải:** Khi $\boldsymbol\epsilon - \mathbf{x}_0$ dẫn hướng tiếp tuyến JVP, phương sai lớn trong số hạng hiệu chỉnh $(t - s)\,d\bar{\mathbf{u}}/dt$ khiến mạng trò dưới khớp phần bù độ cong – thoái lui một phần về bước sải Euler thô vốn làm co phương sai của các mode.

<!--en:182acf08-->
::: {.slide title="Chưng cất mạng trò U-Net ít bước trên Fashion-MNIST" layout="tight"}

<!--en:d93768c7-->
[Điều kiện hóa độ dài bước nhảy khởi tạo bằng không]{.kicker}

<!--en:97f31606-->
Để chưng cất mạng U-Net vận tốc Fashion-MNIST gồm $1.2\text{M}$ tham số thành ánh xạ dòng hai mốc thời gian `UNetFlowMap`, ta khởi tạo mạng trò bằng bản sao chính xác của mạng thầy và đưa độ dài bước nhảy $t - s$ vào qua một **tầng tuyến tính khởi tạo bằng không**:

<!--en:b94f7df2-->
::: {.slide title="Chưng cất mạng trò U-Net ít bước trên Fashion-MNIST (tiếp)" layout="tight"}

<!--en:d93768c7-2-->
[Điều kiện hóa độ dài bước nhảy khởi tạo bằng không]{.kicker}

<!--en:52a70e40-->
- **Khởi động nóng tại vận tốc của thầy:** Vì `self.gap` được khởi tạo bằng không, $\bar{\mathbf{u}}_{\boldsymbol\theta}(\mathbf{x}_t, s, t) = \hat{\mathbf{u}}_{\textrm{teacher}}(\mathbf{x}_t, t)$ ngay tại bước $0$.

<!--en:69df9fb3-->
- **Neo đường chéo 50% ($s = t$):** Một nửa mỗi minibatch đặt $s = t$ (nơi mục tiêu đơn thuần là vận tốc tức thời của mạng thầy $\hat{\mathbf{u}}_{\textrm{teacher}}$) để mạng trò không quên trường tiếp tuyến trong quá trình học các bước nhảy dài $s < t$ qua $5{,}000$ bước cập nhật.

<!--en:9e3f80c5-->
::: {.slide title="Bước Euler của thầy so với bước nhảy của trò trên Fashion-MNIST" layout="tight"}

<!--en:b5aa76d0-->
[Quy luật giảm FD từ 1 đến 50 lần gọi mạng]{.kicker}

<!--en:3962846e-->
Đánh giá mạng thầy (từ $1$ đến $50$ bước Euler) và hai mạng trò chưng cất (`seed 2, 3` tại $1, 2, 4$ bước nhảy) trên $1{,}000$ ảnh nhiễu dùng chung cho thấy bước tiến lớn ở chế độ ít bước:

<!--en:64785e68-->
- **1 lần gọi mạng:** Phương pháp Euler trên mạng thầy sụp về bức ảnh trung bình màu xám của tập dữ liệu ($\mathrm{FD} \approx 160$), trong khi 1 bước nhảy của trò đạt **$\mathrm{FD} \approx 11.5$** (thấp hơn $14\times$).

<!--en:e149c5d1-->
- **2 lần gọi mạng:** Euler trên mạng thầy đạt $\mathrm{FD} \approx 80$, trong khi 2 bước nhảy của trò xuống tới **$\mathrm{FD} \approx 4.5$ đến $5$** (vượt qua cả 10 bước của thầy ở mức khoảng $7$).

<!--en:ab9f30bf-->
- **4 lần gọi mạng:** Mạng trò đạt **$\mathrm{FD} \approx 3.7$**, ngang ngửa 20 bước Euler của thầy ($3.5$ đến $4$) và chỉ gấp chưa tới $1.4\times$ so với thầy 50 bước ($2.6$).

<!--en:14e677c8-->
::: {.slide title="Bảo toàn quỹ đạo: bước Euler của thầy so với mạng trò"}

<!--en:3a98bc9d-->
[So sánh thầy 50 bước, thầy 2 bước và trò 1–2 bước nhảy]{.kicker}

<!--en:c15b83d0-->
`UNetFlowMap` bám theo đúng ODE tất định của mạng thầy, nên mỗi cột xuất phát từ cùng nhiễu $\mathbf{z}_i$ đều sinh ra **cùng một món trang phục**:

<!--en:7cc92fc9-->
- **Hàng 1 so với hàng 2 (thầy 50 so với 2 bước Euler):** Hai bước Euler chỉ tạo ra những bóng mờ độ tương phản thấp, thường chưa định hình rõ đúng loại trang phục.

<!--en:959aea82-->
- **Hàng 3 so với hàng 4 (trò 1 so với 2 bước nhảy):** Ngay từ **một bước nhảy** (hàng 3) đã khôi phục đúng phom dáng và sắc độ trang phục của thầy 50 bước ở hầu hết các cột; **hai bước nhảy** (hàng 4) làm sắc nét các biên và kết cấu lên sát chất lượng của thầy.

<!--en:a8767445-->
::: {.slide title="Chưng cất khớp phân phối (DMD) và bộ phê bình"}

<!--en:dca14e55-->
[Khớp mật độ biên thay vì quỹ đạo ODE]{.kicker}

<!--en:bc57c726-->
- **Chưng cất khớp phân phối (DMD; Yin và cộng sự, 2024):** Làm nhiễu lại các mẫu giả sinh sau 1 bước $\mathbf{x}_t = (1-t)g_{\boldsymbol\theta}(\mathbf{z}) + t\boldsymbol\epsilon$ rồi hạ theo hiệu hàm điểm của phân kỳ KL ngược qua các mức nhiễu $t$.

<!--en:77e23247-->
- **Đánh đổi so với ánh xạ dòng:** Bổ sung thêm bộ phê bình đối kháng trên ảnh thật (ADD / DMD2) có thể vượt FD của mạng thầy chỉ trong 1 bước, nhưng từ bỏ song ánh quỹ đạo ODE tất định $\mathbf{z} \leftrightarrow \mathbf{x}_0$.

<!--en:a5c4b78c-->
::: {.slide title="Kiểm tra khái niệm: ánh xạ dòng, MeanFlow và ngắt gradient"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:1a4350d9-->
Kiểm tra mức độ nắm vững các đồng nhất thức ánh xạ dòng và chưng cất ít bước:

<!--en:6177c482-->
1. **Kiểm nghiệm đồng nhất thức MeanFlow trên phân phối Gauss 1D:** Với $x_0 \sim \mathcal{N}(2, 0.5^2)$ tại $s = 0, t = 1$, ta đã tìm được $\bar{u}(x, 0, 1) = 0.5x - 2$ và vận tốc tức thời $u_1(x) = x - 2$. Theo đồng nhất thức MeanFlow $\bar{u} = u_1 - (1 - 0)\frac{d}{dt}\bar{u}$, đạo hàm toàn phần $\frac{d}{dt}\bar{u}(x_t, 0, t)$ phải bằng bao nhiêu tại $t = 1$?

<!--en:d0546e71-->
2. **Vì sao trọng số mode hai bước bị lệch về mode nặng nhất:** Trên hỗn hợp 2D có trọng số $(0.5, 0.3, 0.2)$, vì sao 2 bước Euler trên trường vận tốc chính xác lại gán trọng số $0.64$ cho mode 1 thay vì $0.50$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:ffb1ef36-->
1. Theo đồng nhất thức MeanFlow, $\frac{d}{dt}\bar{u} = u_1(x) - \bar{u}(x, 0, 1) = (x - 2) - (0.5x - 2) = \mathbf{0.5\,x}$. (Tính trực tiếp: dọc theo quỹ đạo $\bar{u}(x_t, 0, t) = (x_t - x_0)/t$, nên $\frac{d}{dt}\bar{u} = (u_t - \bar{u})/t = 0.5x$ tại $t = 1$.)

<!--en:c15c69e6-->
2. Tại $t = 1$, nửa bước đầu tiên hướng mọi điểm về kỳ vọng dữ liệu toàn cục $\mathbb{E}[\mathbf{x}_0] = (-0.5, -0.7)$ vốn nằm gần mode nặng nhất $(-2.5, -1.5)$ nhất trong không gian, đẩy thêm khối lượng xác suất lọt vào miền hút của mode 1 tại $t = 0.5$.

<!--en:951704c8-->
::: {.slide title="Kiểm tra khái niệm: ánh xạ dòng, MeanFlow và ngắt gradient (tiếp)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:96b8286c-->
3. **Bảo toàn ghép cặp nhiễu–ảnh ở 2 NFE:** Giữa mô hình nhất quán ($s = 0$), ánh xạ dòng hai mốc thời gian ($s \le t$) và bộ sinh 1 bước chưng cất đối kháng, mô hình nào tạo ra mẫu sau 2 lần gọi mạng mà vẫn là hàm tất định thuần túy theo nhiễu khởi phát $\mathbf{z}$?

<!--en:23db34b8-->
**Đáp án:**

<!--en:8f6ac6ae-->
3. **Chỉ duy nhất ánh xạ dòng hai mốc thời gian ($\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$):** Mô hình này hợp thành hai bước nhảy tất định $\Phi_{0.5 \to 0}(\Phi_{1 \to 0.5}(\mathbf{z}))$ dọc theo cùng một quỹ đạo ODE, trong khi mô hình nhất quán và bộ sinh 1 bước buộc phải bơm thêm nhiễu ngẫu nhiên mới $\boldsymbol\epsilon'$ tại $t = 0.5$.

<!--en:2bd73df3-->
::: {.slide title="Tóm tắt: các mô thức sinh mẫu ít bước"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:48593f33-->
| Phương pháp | Đầu ra và miền xác định của mạng | Yêu cầu huấn luyện | Cơ chế nhiều bước | Điểm mạnh và hạn chế chính |

<!--en:e0c8e903-->
| **Bộ giải ODE Euler** | Vận tốc tức thời $\mathbf{u}_t(\mathbf{x}_t)$ | Hồi quy CFM thông thường | $K$ bước tiếp tuyến | Sụp về $\mathbb{E}[\mathbf{x}_0]$ tại $K = 1$; cần $20$–$50$ NFE |

<!--en:3864e296-->
| **Reflow (dòng chỉnh lưu)** | Vận tốc tức thời $\mathbf{u}_t(\mathbf{x}_t)$ | Huấn luyện lại trên cặp của thầy $(\hat{\mathbf{x}}_0, \mathbf{z})$ | Các bước Euler đã duỗi thẳng | Làm thẳng dây cung nhưng kế thừa lỗi mẫu sinh của thầy |

<!--en:572a9391-->
| **Chưng cất nhất quán** | Điểm cuối $\Phi_{t \to 0}(\mathbf{x}_t)$ ($s = 0$) | Mạng thầy tiền huấn luyện + 1 JVP | Làm nhiễu lại ngẫu nhiên tại $t'$ | Bước nhảy 1 bước mạnh; bước thứ 2 cần nhiễu mới $\boldsymbol\epsilon'$ |

<!--en:25529e5c-->
| **Chưng cất ánh xạ dòng** | Vận tốc trung bình $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ | Mạng thầy tiền huấn luyện + 1 JVP | Bước nhảy tất định $t \to r \to s$ | Bảo toàn độ trải mode và song ánh nhiễu–mẫu ($2$ bước nhảy $\approx 15$ bước Euler) |

<!--en:bdb0ff6f-->
| **MeanFlow** | Vận tốc trung bình $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ | Không cần thầy ($\boldsymbol\epsilon - \mathbf{x}_0$) + 1 JVP | Bước nhảy tất định $t \to r \to s$ | Không tốn lượt huấn luyện thầy, nhưng tiếp tuyến nhiễu làm co hẹp độ trải |

<!--en:c5c2f7a5-->
| **DMD / đối kháng (ADD)** | Bộ sinh 1 bước $g_{\boldsymbol\theta}(\mathbf{z})$ | Mạng thầy + hàm điểm giả / bộ phê bình | Làm nhiễu lại nếu $>1$ bước | Có thể ngang hoặc vượt FD của thầy trong 1 bước; mất tính khả nghịch ODE |
