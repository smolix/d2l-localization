<!--en:846cfc4f-->
# Độ hợp lý, trọng số và không gian thiết kế

<!--en:1251f191-->
Trong các mục trước, ta đã huấn luyện các mô hình khuếch tán và khớp dòng bằng sai số bình phương không trọng số trên mục tiêu nhiễu hoặc vận tốc, rồi đánh giá chúng qua mẫu sinh ra. Khác với các mô hình đối kháng ở :numref:`chap_gans`, mô hình khuếch tán còn gán mật độ xác suất cho từng điểm dữ liệu: :citet:`sohl2015deep` và :citet:`ho2020denoising` đã chỉ ra rằng chuỗi Markov ngược xác định một mô hình biến tiềm ẩn có cận dưới bằng chứng (ELBO) phân rã thành tổng có trọng số của các bài toán hồi quy dự đoán nhiễu qua các mức nhiễu, trong khi ODE dòng xác suất xác định log-hợp lý chính xác thông qua công thức đổi biến tức thời :cite:`song2021score`.

<!--en:f1341191-->
Hơn nữa, :citet:`Kingma.Salimans.Poole.ea.2021` và :citet:`Kingma.Gao.2023` chứng minh rằng khi biểu diễn theo log tỷ số tín hiệu trên nhiễu $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$, mọi hàm mục tiêu khuếch tán và khớp dòng thông dụng đều rút gọn về cùng một tích phân sai số dự đoán nhiễu được nhân trọng số bởi hàm $w(\lambda)$. Song hành với hàm trọng số mất mát này, :citet:`Karras.Aittala.Aila.ea.2022` (EDM) chỉ ra rằng phép tiền điều kiện đầu vào/đầu ra và phân phối mức nhiễu lúc huấn luyện là các trục thiết kế độc lập nhau. Trong mục này, ta suy ra ELBO rời rạc và liên tục, so sánh độ hợp lý dòng chính xác với cận biến phân trên hỗn hợp ba mode, hợp nhất các hàm mục tiêu đã công bố qua hàm trọng số log-SNR ngầm định $w(\lambda)$, và thực hiện nghiên cứu cắt bỏ từng nhân tố có kiểm soát trên Fashion-MNIST.

<!--en:f4fd67ad-->
## Cận độ hợp lý

<!--en:a0d2ecd0-->
Trước hết, ta hãy viết chuỗi ở :numref:`sec_diffusion-gaussian-paths` dưới dạng một mô hình sinh và chặn độ hợp lý của nó; bài toán hồi quy nhiễu sẽ tự khắc xuất hiện.

<!--en:d5fa52ba-->
### Chuỗi khuếch tán dưới dạng mô hình biến tiềm ẩn

<!--en:ed2f0518-->
Bước $k$ của chuỗi thuận co điểm hiện tại lại rồi cộng thêm nhiễu theo $\mathbf{x}_k = \sqrt{1 - \beta_k}\, \mathbf{x}_{k-1} + \sqrt{\beta_k}\, \boldsymbol\epsilon_k$, và các bước hợp thành một phép lấy mẫu Gauss duy nhất $\mathbf{x}_k = \alpha_k \mathbf{x}_0 + \sigma_k \boldsymbol\epsilon$ với $\alpha_k^2 = \prod_{j \le k}(1 - \beta_j)$ và $\sigma_k^2 = 1 - \alpha_k^2$: đó chính là đường đi VP tại các thời điểm $t_k = k/T$. Ta ký hiệu $q$ cho các phân phối của chuỗi thuận này. Mô hình sinh chạy ngược chuỗi thông qua các bước Gauss học được,

<!--en:6ea44d1c-->
với $p(\mathbf{x}_T) = \mathcal{N}(\mathbf{0}, \mathbf{I})$, kỳ vọng $\boldsymbol\mu_{\boldsymbol\theta}$ do mạng nơ-ron tính và các phương sai cố định $\nu_k$ (còn $\sigma_k$ vẫn ký hiệu thang nhiễu dọc theo đường đi).

<!--en:dfe8309f-->
Mật độ của $\mathbf{x}_0$ là tích phân của phân phối đồng thời này trên toàn bộ các biến tiềm ẩn $\mathbf{x}_{1:T}$ – một tích phân trên $T$ bản sao của không gian dữ liệu mà ta không thể tính trực tiếp. Bất kỳ phân phối $q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)$ nào trên các biến tiềm ẩn cũng biến tích phân đó thành một kỳ vọng $p_{\boldsymbol\theta}(\mathbf{x}_0) = \mathbb{E}_{q}\big[p_{\boldsymbol\theta}(\mathbf{x}_{0:T}) / q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big]$, và vì hàm logarit lõm nên logarit của trung bình luôn lớn hơn hoặc bằng trung bình của các logarit (bất đẳng thức Jensen). Đối với âm log-hợp lý, điều này mang lại một cận trên:

<!--en:c5e598b9-->
Đây chính là *cận dưới bằng chứng* (ELBO) của suy luận biến phân (:numref:`sec_mdl-latent-em-elbo`) sau khi đổi dấu. Trong hầu hết các mô hình biến tiềm ẩn, phân phối $q$ phải được học sao cho xấp xỉ sát phân phối hậu nghiệm thực; còn ở đây chuỗi thuận cung cấp sẵn phân phối đó và không có tham số nào của nó cần phải học. Độ hở của bất đẳng thức bằng $D_{\textrm{KL}}\big(q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) \,\|\, p_{\boldsymbol\theta}(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big)$, nên cận đạt chặt khi chuỗi ngược học được (khi biết $\mathbf{x}_0$) lần ngược đúng quỹ đạo của chuỗi thuận. Khi lấy trung bình trên dữ liệu, cận này lớn hơn hoặc bằng entropy chéo $\mathbb{E}_{p}[-\log p_{\boldsymbol\theta}(\mathbf{x}_0)] = H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$, nên một mô hình bỏ sót một mode sẽ bị phạt nặng tại mọi điểm thuộc mode đó.

<!--en:db15ae47-->
Để so sánh hai chuỗi, ta thay dạng phân tích nhân tử của chúng vào – biểu thức tích ở trên cho $p_{\boldsymbol\theta}$ và $q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) = \prod_k q(\mathbf{x}_k \mid \mathbf{x}_{k-1})$ – qua đó tách cận thành tổng các số hạng theo từng bước:

<!--en:3e30ae1d-->
Số hạng thứ $k$ chưa thể đọc ngay thành một phân kỳ vì bước học được đi từ $\mathbf{x}_k$ về $\mathbf{x}_{k-1}$ còn bước thuận lại đi theo chiều ngược lại. Quy tắc Bayes giúp đảo chiều bước thuận. Nhờ tính chất Markov, bước thuận không đổi khi ta lấy điều kiện thêm trên $\mathbf{x}_0$, và khi đó

<!--en:9e32b743-->
Thay biểu thức này cho mọi $k \ge 2$, tích các tỷ số phân phối biên triệt tiêu lồng nhau theo $\prod_{k=2}^{T} q(\mathbf{x}_{k-1} \mid \mathbf{x}_0) / q(\mathbf{x}_k \mid \mathbf{x}_0) = q(\mathbf{x}_1 \mid \mathbf{x}_0) / q(\mathbf{x}_T \mid \mathbf{x}_0)$, và tử số giản ước vừa khít với bước thuận còn sót lại tại $k = 1$. Khi lấy kỳ vọng, mỗi logarit còn lại đều là một phân kỳ:

<!--en:f21b9390-->
*Số hạng tiên nghiệm* $L_T$ kiểm tra xem chuỗi thuận có kết thúc đúng tại phân phối Gauss mà bộ lấy mẫu dùng làm điểm xuất phát hay không; các *số hạng khử nhiễu* $L_{k-1}$ so sánh từng bước học được với *hậu nghiệm thuận* (tức phép đảo ngược bước $k$ khi đã biết điểm sạch); còn *số hạng tái tạo* $L_0$ chấm điểm bước cuối cùng. Việc lấy điều kiện trên $\mathbf{x}_0$ giúp hậu nghiệm thuận tính được tường minh: vì là tích của hai phân phối Gauss theo biến $\mathbf{x}_{k-1}$ – gồm bước thuận và $q(\mathbf{x}_{k-1} \mid \mathbf{x}_0)$ – nên bản thân nó cũng là phân phối Gauss (Bài tập :exref:`ex_design-space-forward-posterior` thực hiện phép biến đổi phần bù bình phương),

<!--en:8a58f511-->
Kỳ vọng này là trung bình có trọng số giữa vị trí mà điểm sạch và điểm nhiễu đặt $\mathbf{x}_{k-1}$ vào, còn phương sai nhỏ hơn mức $\beta_k$ của bước thuận: việc biết trước cả hai đầu giúp ghim chặt điểm ở giữa hơn.

<!--en:c88c9d42-->
Số hạng tiên nghiệm và các số hạng khử nhiễu đều so sánh hai phân phối Gauss nên có thể tính chung bằng một công thức. Đối với hai phân phối Gauss đẳng hướng trong không gian $d$ chiều,

<!--en:22acdd36-->
một trường hợp riêng của công thức tại :numref:`subsec_gan_fit`. Phần thứ nhất phạt sự sai khác phương sai, còn phần thứ hai phạt sự sai khác kỳ vọng đo theo đơn vị của phương sai thứ hai.

<!--en:583b8091-->
Độ lớn của từng số hạng bằng bao nhiêu? Ta có thể giải tay trường hợp nhỏ nhất. Xét một tọa độ duy nhất, dữ liệu lấy từ $\mathcal{N}(0, 1)$, chuỗi gồm $T = 2$ bước với $\beta_1 = \beta_2 = \tfrac12$ (suy ra $\alpha_1^2 = \tfrac12$ và $\alpha_2^2 = \tfrac14$) cùng các kỳ vọng học được tốt nhất có thể. Số hạng tiên nghiệm so sánh điểm cuối chuỗi $\mathcal{N}(\alpha_2 x_0, \tfrac34)$ với $\mathcal{N}(0, 1)$ và có giá trị bằng $x_0^2/8 + 0.019$, hay trung bình là $0.144$: hai bước lớn vẫn để sót lại khá nhiều thông tin của $x_0$. Hậu nghiệm thuận của bước thứ hai có kỳ vọng $\tfrac{\sqrt 2}{3}(x_0 + x_2)$ và phương sai $\tilde\beta_2 = \tfrac13$; bước học được tối ưu sẽ thay $x_0$ trong kỳ vọng đó bằng ước lượng tốt nhất suy từ $x_2$, vốn vẫn còn độ bất định với phương sai $\tfrac34$. Nếu chọn $\nu_k = \beta_k$ (tức phương sai riêng của bước thuận), giá trị kỳ vọng của cận bằng

<!--en:38306be6-->
đúng bằng âm log-hợp lý thực của $\mathcal{N}(0, 1)$: đối với dữ liệu Gauss và bộ phương sai này, chỉ hai bước đã làm cho cận trở nên chính xác tuyệt đối. Số hạng tái tạo là dễ kiểm tra nhất. Khi biết $x_1$, điểm sạch vẫn còn bất định một lượng phương sai bằng $\tfrac12$ – trùng khít với $\nu_1$ – nên $L_0 = \tfrac12 \log(2\pi \cdot \tfrac12) + \tfrac12 = 1.072$. Ngược lại, nếu chọn $\nu_2 = \tilde\beta_2$ thì $L_1$ tăng lên $0.25$ và toàn bộ cận phình lên $1.466$. Lý do rất đáng ghi nhớ: hậu nghiệm thuận biết trước $x_0$ nên phương sai của nó nhỏ; bước ngược học được xuất phát từ $x_2$ không hề biết giá trị đó, nên phương sai của nó bắt buộc phải gánh thêm cả phần bất định đó. Khi $T = 1000$, số hạng tiên nghiệm gần như triệt tiêu, mỗi bước trở nên rất nhỏ và các số hạng khử nhiễu mang toàn bộ tín hiệu huấn luyện.

<!--en:a64206d7-->
### Từ cận biến phân đến hồi quy có trọng số

<!--en:6fe9c849-->
Mỗi số hạng khử nhiễu so sánh hai phân phối Gauss có phương sai không phụ thuộc vào mạng nơ-ron, nên theo :eqref:`eq_diffusion-gauss-kl` chỉ có khoảng cách giữa hai kỳ vọng là chứa tham số $\boldsymbol\theta$:

<!--en:f9421773-->
trong đó hằng số cộng triệt tiêu khi chọn $\nu_k = \tilde\beta_k$: mỗi bước yêu cầu mạng dự đoán kỳ vọng của hậu nghiệm thuận.

<!--en:87610964-->
Mạng không nhất thiết phải xuất trực tiếp kỳ vọng đó. Thay $\mathbf{x}_0 = (\mathbf{x}_k - \sigma_k \boldsymbol\epsilon)/\alpha_k$ vào :eqref:`eq_diffusion-posterior` và áp dụng $\sigma_k^2 = \beta_k + (1 - \beta_k)\sigma_{k-1}^2$, các hệ số gắn với $\mathbf{x}_k$ gộp lại thành $1/\sqrt{1 - \beta_k}$ và kỳ vọng trở thành

<!--en:09f5e99e-->
Mọi đại lượng ở đây ngoại trừ $\boldsymbol\epsilon$ đều đã biết đối với một mạng nhận đầu vào $\mathbf{x}_k$ và $k$, nên ta cho mạng dự đoán nhiễu rồi dựng kỳ vọng theo cùng công thức:

<!--en:f6c18877-->
khi đó hiệu giữa hai kỳ vọng chỉ là một bội số của sai số dự đoán nhiễu:

<!--en:773c3093-->
Mỗi số hạng của cận chính là bài toán hồi quy nhiễu ở :numref:`sec_diffusion-gaussian-paths` tại một mức nhiễu, đi kèm một trọng số mà khi $\nu_k = \tilde\beta_k$ có giá trị bằng $\beta_k / (2(1 - \beta_k)\sigma_{k-1}^2)$. Qua bước $k$, tỷ số tín hiệu trên nhiễu $\alpha_k^2/\sigma_k^2$ giảm đi theo hệ số $\sigma_k^2 / ((1 - \beta_k)\sigma_{k-1}^2) = 1 + \beta_k/((1 - \beta_k)\sigma_{k-1}^2)$, nên nếu đặt $\lambda_k = \log(\alpha_k^2/\sigma_k^2)$ thì trọng số bằng

<!--en:72a3a39d-->
Như vậy, cận biến phân đánh trọng số mỗi bước theo mức giảm log-SNR mà bước đó gây ra. Ô mã dưới đây in cả hai loại trọng số dọc theo chuỗi VP của ta ($T = 1000$) bên cạnh một nửa bước giảm log-SNR.

<!--en:70dfbb6d-->
Ở những nơi bước chia đủ nhỏ, trọng số ứng với $\nu_k = \tilde\beta_k$ bằng đúng một nửa bước giảm log-SNR, còn trọng số ứng với $\nu_k = \beta_k$ chỉ khác biệt ở vài bước đầu tiên. Cả hai đều đạt giá trị lớn nhất ở những bước sát đầu dữ liệu, nơi log-SNR tụt nhanh nhất: nhân đôi các giá trị nửa bước in ra cho ta $0.78$ tại $k = 2$ và $0.157$ tại $k = 10$. Không một lưới bước thời gian đều nào tránh khỏi hiện tượng này. Ngay cả khi giữ $\beta$ không đổi, log-SNR vẫn giảm ít nhất $\log(k/(k-1))$ ở bước $k$, tức $\log 2 \approx 0.69$ tại $k = 2$ và $\log(10/9) \approx 0.105$ tại $k = 10$; lịch $\beta$ của ta còn tăng dần dọc theo chuỗi nên những bước đầu tiên lại càng giảm mạnh hơn. Sau vài chục bước đầu, cả hai trọng số đều duy trì quanh mức $0.01$ hoặc thấp hơn. Hàm mất mát đơn giản ở :numref:`sec_diffusion-gaussian-paths`,

<!--en:886be93e-->
với $k$ lấy đều trên $\{1, \ldots, T\}$, đặt mọi trọng số bằng một nên xem nhẹ các bước ít nhiễu nhất so với cận biến phân. Tuy nhiên, :citet:`ho2020denoising` phát hiện rằng cách đặt trọng số đều này lại sinh ra mẫu đẹp hơn. Những bước rất ít nhiễu nắm giữ các chi tiết tinh vi nhất của bức ảnh (:numref:`subsec_diffusion-design-space-scales`) – thứ mà độ hợp lý tính điểm đầy đủ nhưng mắt người xem hầu như không nhận ra.

<!--en:e9ed5cb8-->
Khi bước chia nhỏ dần, tổng có trọng số hội tụ về tích phân theo biến log-SNR:

<!--en:e2b46504-->
trong đó $\mathbf{x}_\lambda$ là điểm trên đường đi có mức log-SNR bằng $\lambda$ :cite:`Kingma.Salimans.Poole.ea.2021`, trải từ $\lambda_{\max}$ ở mức nhiễu nhỏ nhất đến $\lambda_{\min}$ ở cuối đường đi. Diễn đạt bằng lời, cận biến phân bằng tích phân sai số nhiễu theo log-SNR với trọng số đơn vị, cộng thêm hai số hạng hai đầu mút. Giới hạn tích phân này đòi hỏi các bước chia phải nhỏ theo biến $\lambda$ – điều mà lưới thời gian của chuỗi rời rạc không đáp ứng được ở đầu dữ liệu: từ bước thứ nhất sang bước thứ hai, log-SNR đã tụt mạnh hơn $\log 2$ bất kể $T$ lớn bao nhiêu. Chính tại vùng đó, cận của chuỗi rời rạc bị lỏng (Bài tập :exref:`ex_design-space-weights-of-the-bound`).

<!--en:12482cc8-->
### Con số cụ thể trên hỗn hợp Gauss

<!--en:63ba440e-->
Có hai con số đo độ hợp lý của một mạng đã huấn luyện. Cận :eqref:`eq_diffusion-elbo-continuous` gắn với quá trình ngược ngẫu nhiên. Còn ODE dòng xác suất trong :numref:`sec_diffusion-integration` là một ánh xạ tất định từ nhiễu sang dữ liệu, nên mật độ của nó được xác định bằng quy tắc đổi biến. Đối với trường vector chính xác, hai con số này trùng nhau; nhưng đối với một mạng học xấp xỉ, chúng không nhất thiết bằng nhau. Ta huấn luyện bộ dự đoán nhiễu trên đường đi VP theo công thức cho hỗn hợp ở :numref:`sec_diffusion-gaussian-paths` trong $20{,}000$ bước.

<!--en:225f161a-->
Dọc theo một quỹ đạo của $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$, log-mật độ biến thiên với tốc độ $-\nabla \cdot \mathbf{u}_t$: tại nơi dòng đẩy các điểm tản ra xa nhau, mật độ sẽ loãng đi. Đây là công thức đổi biến tức thời trong :numref:`sec_mdl-continuous-normalizing-flows`. Lấy tích phân từ điểm dữ liệu ở thời điểm nhỏ $t_{\min}$ tới $t = 1$ (nơi mật độ là phân phối Gauss chuẩn tắc) cho ta

<!--en:d39b2bd2-->
Hàm `pf_nll` tích phân đồng thời tọa độ điểm và độ phân kỳ tích lũy qua 100 bước chia dày dần về phía dữ liệu – nơi trường vector biến thiên nhanh nhất. Hàm sử dụng phương pháp Runge–Kutta bậc bốn kinh điển (:numref:`sec_mdl-euler-runge-kutta`), một họ hàng của phương pháp Heun ở :numref:`sec_diffusion-samplers` với bốn lần tính trường mỗi bước. Vận tốc được suy ra từ dự đoán nhiễu thông qua các công thức chuyển đổi tại :numref:`sec_diffusion-gaussian-paths`. Độ phân kỳ bằng vết của ma trận Jacobi cỡ $2 \times 2$, tốn một đạo hàm chế độ thuận cho mỗi tọa độ; trong không gian $d$ chiều, chi phí đó là $d$ đạo hàm cho mỗi lần gọi mạng, giải thích vì sao dữ liệu ảnh cần một bộ ước lượng rẻ hơn (Bài tập :exref:`ex_design-space-hutchinson`). Ta bắt đầu tích phân từ $t_{\min} = 0.001$, nơi nhiễu chỉ bằng khoảng $1\%$ tín hiệu, và lấy bộ dự đoán nhiễu chính xác của hỗn hợp làm mốc đối chiếu.

<!--en:3835c530-->
Bây giờ ta lấy mẫu 20 000 điểm kiểm tra từ `mix` và chạy `pf_nll` trên 4000 điểm đầu tiên cho cả bộ dự đoán nhiễu chính xác `eps_exact` lẫn mạng đã huấn luyện `ema`, đối chiếu âm log-hợp lý dòng xác suất của chúng với giá trị thực `-mix.log_prob(test)`:

<!--en:735e69e5-->
Dòng xác suất của trường chính xác tái hiện đúng giá trị thực 2.5 nat mỗi điểm tới khoảng bốn chữ số thập phân, qua đó kiểm chứng độ chuẩn xác của bộ tích phân số. Âm log-hợp lý của mạng đã huấn luyện nằm cách giá trị đó chỉ vài phần nghìn nat, với hiệu ghép cặp có sai số chuẩn khoảng một phần nghìn. Mạng thực sự đã học được hàm mật độ chứ không chỉ học cách sinh mẫu.

<!--en:57f2db83-->
Cận biến phân cần cộng đủ hai số hạng đầu mút. Số hạng tiên nghiệm chỉ vào khoảng $\tfrac12 \alpha_1^2 \|\mathbf{x}_0\|^2 \approx 2 \cdot 10^{-4}$ nat. Bước cuối cùng xuất ra một phân phối Gauss quanh $\hat{\mathbf{x}}_0$ có phương sai $e^{-\lambda_{\max}} = \sigma^2/\alpha^2$ ứng với mức nhiễu nhỏ nhất, và vì $\mathbf{x}_0 - \hat{\mathbf{x}}_0 = (\sigma/\alpha)(\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon)$ nên

<!--en:6354cc87-->
Ta có thể nhẩm trước tỷ trọng từng phần trước khi ô mã in kết quả. Trong không gian hai chiều tại mức nhiễu $0.01$, phần thứ nhất bằng khoảng $-7.3$ nat, tức log hằng số chuẩn hóa của một phân phối Gauss rất hẹp. Phần thứ hai bằng khoảng $1$, tức một nửa sai số bình phương kỳ vọng của một mạng không thể phân biệt mức nhiễu nhỏ như vậy với biến thiên nội tại của dữ liệu, nên $L_0 \approx -6.3$. Nếu tổng toàn bộ cận xấp xỉ 2.5 nat thì riêng phần tích phân phải vào khoảng $2.5 + 6.3 \approx 8.8$ nat. Đứng riêng lẻ thì không phần nào là độ hợp lý cả; chỉ tổng của chúng mới tạo thành cận trên của âm log-hợp lý.

<!--en:647d8fe1-->
Hàm `bound` ước lượng tích phân bằng phương pháp Monte Carlo với $\lambda$ lấy mẫu đều phân tầng. Muốn ghim sai số ước lượng của cận xuống mức $0.01$ nat thì cần tới vài triệu lần tính mạng. Tuy nhiên, việc ước lượng hiệu số giữa hai bộ dự đoán cần ít mẫu hơn rất nhiều nếu cả hai cùng được đánh giá trên chung tập điểm, mức nhiễu và vector nhiễu, bởi phần lớn nhiễu Monte Carlo khi đó là phần chung và tự triệt tiêu lẫn nhau (:numref:`subsec_mdl-paired-comparisons`); vì vậy `bound` đánh giá đồng thời một danh sách bộ dự đoán trên các mẫu ngẫu nhiên dùng chung.

<!--en:872fd08e-->
Ô mã xác nhận phép tính nhẩm: phần tích phân đạt khoảng 8.75 nat và các số hạng đầu mút đạt khoảng $-6.3$. Đối với trường chính xác, hiệu ghép cặp từng điểm giữa cận biến phân và âm log-hợp lý thực trên toàn bộ 20 000 điểm kiểm tra bằng không trong phạm vi sai số chuẩn $0.015$, chứng tỏ với bộ dự đoán tối ưu thì cận liên tục hoàn toàn chặt ở độ chính xác này. Cận của mạng huấn luyện chỉ cao hơn trường chính xác khoảng nửa phần trăm nat, một độ lệch ghép cặp được phân giải tới độ chính xác nửa phần nghìn nat. Cả hai thước đo đều thống nhất: trên hỗn hợp ba mode, mạng này tiến sát ước lượng hợp lý cực đại trong phạm vi nửa phần trăm nat.

<!--en:54f9595e-->
### So sánh hàm mất mát đơn giản với cận biến phân

<!--en:2d5f8698-->
Kết quả vừa rồi vẫn chưa trả lời câu hỏi đặt ra ở đầu mục. Khi mạng dư dả năng lực biểu diễn, mọi hàm trọng số phủ kín các mức nhiễu đều có chung một nghiệm cực tiểu duy nhất là dự đoán nhiễu chính xác, nên dùng hàm trọng số nào cũng sẽ hội tụ sát như vậy. Trọng số chỉ phát huy khác biệt khi mạng quá nhỏ để có thể chính xác ở mọi nơi; lúc ấy trọng số quyết định vùng nào phải gánh sai số. Vì vậy, ta huấn luyện các mạng dự đoán nhiễu dưới hai cách đánh trọng số – hàm mất mát đơn giản và chính cận biến phân ($\lambda$ phân phối đều, được `bound_loss` lấy mẫu qua `time_at`) – ở hai cấu hình: bề rộng đầy đủ và bề rộng nhỏ chỉ gồm 32 đơn vị ẩn, mỗi cấu hình chạy hai hạt giống. Mỗi mô hình trong tám mô hình được huấn luyện 10 000 bước (bằng một nửa ngân sách của mô hình ở trên) để giữ thời gian chạy hợp lý. Trước khi xem kết quả, ta có thể dự đoán trước: ở bề rộng đầy đủ, hai cách đánh trọng số sẽ cho kết quả gần như trùng nhau; ở mức 32 đơn vị ẩn, mô hình huấn luyện theo trọng số cận biến phân sẽ đạt cận biến phân thấp hơn vì đó chính là hàm mục tiêu của nó. Ngược lại, hàm mất mát đơn giản phân bổ ít mẫu hơn cho vùng điểm gần sạch và tập trung nhiều mẫu hơn cho các mức nhiều nhiễu – vùng mà mọi mẫu sinh và mọi quỹ đạo dòng đều phải đi qua – nên có khả năng sẽ thắng ở chất lượng mẫu và độ hợp lý dòng.

<!--en:fcf88413-->
Mỗi mô hình được chấm điểm theo ba cách: bằng cận biến phân, bằng độ hợp lý dòng (cả hai đều tính theo hiệu ghép cặp so với trường chính xác trên tập kiểm tra) và bằng chất lượng mẫu sinh ra từ chuỗi tổ tiên trên cùng nguồn nhiễu rồi chấm điểm dưới mật độ thực. Đối với mẫu sinh, ta báo cáo âm log-hợp lý trung bình dưới mật độ thực cùng tỷ lệ điểm lạc (những điểm nằm cách mọi mode quá ba lần độ lệch chuẩn); bản thân dữ liệu thực đạt khoảng 2.47 nat và 1% điểm lạc.

<!--en:928b5178-->
Ở bề rộng đầy đủ, cách chọn trọng số hầu như không tạo khác biệt lớn. Cả bốn mô hình đều nằm cách trường chính xác không quá hai phần trăm nat trên cả hai thước đo độ hợp lý, và mẫu sinh ra không thể phân biệt nổi với tỷ lệ điểm lạc sát mức dữ liệu gốc. Dẫu vậy, mỗi cách đánh trọng số đã sớm nhỉnh hơn một chút ngay trên thước đo ruột của mình: từ một đến năm phần nghìn nat trên cận biến phân và từ nửa phần trăm đến một phần trăm nat trên độ hợp lý dòng. Khi thu hẹp xuống 32 đơn vị ẩn, khoảng cách tách rộng ra và lan tới chất lượng mẫu sinh. Mô hình dùng trọng số cận biến phân đạt giá trị cận thấp hơn từ một đến hai phần trăm nat. Thế nhưng hàm mất mát đơn giản – vốn không phải là cận của độ hợp lý – lại mang về độ hợp lý dòng tốt hơn (âm log-hợp lý thấp hơn một đến hai phần trăm nat) lẫn mẫu sinh tốt hơn hẳn: âm log-hợp lý của mẫu thấp hơn hai đến sáu phần trăm nat và ít điểm lạc hơn, chỉ khoảng 1.5 đến 1.8% so với 2.0 đến 2.3%. Trên hỗn hợp này, việc huấn luyện trực tiếp trên cận độ hợp lý lại không đem lại độ hợp lý thực tốt nhất cho mạng nhỏ. Nguyên nhân nhiều khả năng đúng như ta dự đoán, nằm ở nơi phân bổ mẫu huấn luyện: lấy $\lambda$ đều trên $[-10.05, 9.12]$ dồn khoảng $7/19$ (hơn một phần ba) số mẫu của cận biến phân lên phía trên mức $\lambda = 2$ nơi điểm dữ liệu gần như đã sạch, trong khi lấy $t$ đều trên đường đi VP chỉ đặt khoảng một phần mười số mẫu vào vùng đó.

<!--en:b7e9512b-->
Vậy câu trả lời cho câu hỏi mở đầu là không, kèm theo một điều kiện làm rõ. Hàm mất mát đơn giản không phải là cận độ hợp lý mà là hàm dưới dấu tích phân của cận đó dưới một trọng số khác. Khi mạng dư năng lực biểu diễn, sự thay đổi trọng số chỉ làm xê dịch hai thước đo độ hợp lý tối đa khoảng một phần trăm nat; khi năng lực mạng hạn chế, trọng số chính là cán cân quyết định đánh đổi giữa một bên là cận biến phân thấp hơn và bên kia là độ hợp lý dòng cùng chất lượng mẫu sinh vượt trội hơn.

<!--en:b77ff78d-->
## Các hàm mục tiêu dưới góc nhìn trọng số

<!--en:9e8895f3-->
Cận biến phân đánh trọng số ngang nhau cho mỗi đơn vị log-SNR, hàm mất mát đơn giản đánh trọng số ngang nhau cho mỗi bước chuỗi, còn khớp dòng hồi quy vận tốc trên một đường đi khác. Khi chuyển sang một biến chung, cả ba chỉ là cùng một hàm mục tiêu với ba hàm trọng số khác nhau.

<!--en:16a96aed-->
### Dạng biểu diễn theo log-SNR

<!--en:bb35f8a3-->
Mỗi hàm mất mát của ta đều lấy mẫu thời điểm $t$, tạo $\mathbf{x}_t$ rồi tính sai số bình phương đối với một mục tiêu nào đó. Khi cố định $\mathbf{x}_t$, mọi mục tiêu đều là hàm affine của dự đoán nhiễu với hệ số góc vô hướng chỉ phụ thuộc vào $t$, nên mỗi sai số bình phương đều viết được thành $c(t)\, \|\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon\|^2$ với hệ số $c(t)$ do lựa chọn mục tiêu và đường đi quyết định. Đổi biến từ $t$ sang $\lambda$ cho ta dạng chính tắc của :citet:`Kingma.Gao.2023`:

<!--en:73d84973-->
trong đó $p(t)$ là mật độ lấy mẫu thời điểm huấn luyện. Như vậy, một hàm mất mát được đặc trưng trọn vẹn chỉ bởi một hàm duy nhất: mức độ nó coi trọng sai số dự đoán nhiễu tại từng giá trị log-SNR. Cận :eqref:`eq_diffusion-elbo-continuous` ứng với hàm trọng số hằng $w \equiv 1$.

<!--en:448409c4-->
Kỳ vọng nằm dưới dấu tích phân không phụ thuộc vào đường đi: tại cùng một mức $\lambda$, hai đường đi chứa cùng một điểm nhiễu sai khác hệ số co giãn (:numref:`sec_diffusion-gaussian-paths`), nên mạng đứng trước cùng một bài toán dự đoán. Do đó, lịch nhiễu chỉ đi vào $\mathcal{L}_w$ thông qua hàm trọng số và hai đầu mút $\lambda_{\min}$ và $\lambda_{\max}$; riêng đối với cận biến phân, mọi lịch nhiễu có chung hai đầu mút đều cho ra cùng một hàm mất mát :cite:`Kingma.Salimans.Poole.ea.2021`.

<!--en:ada8b379-->
Xét ví dụ tính tay gọn nhất là hàm mất mát nhiễu với $t$ phân phối đều trên đường đi tuyến tính, tức $c = p = 1$. Khi đó $\sigma_t/\alpha_t = t/(1 - t) = e^{-\lambda/2}$, suy ra $t = 1/(1 + e^{\lambda/2})$ và $|dt/d\lambda| = \tfrac18 \operatorname{sech}^2(\lambda/4)$. Hàm trọng số $w(\lambda) = \tfrac14 \operatorname{sech}^2(\lambda/4)$ là một gò đối xứng đặt tâm tại $\lambda = 0$ – nơi tín hiệu và nhiễu mạnh ngang nhau – rồi suy giảm theo quy luật $e^{-|\lambda|/2}$ về cả hai phía.

<!--en:d1c27fb2-->
### Trọng số của các hàm mục tiêu đã công bố

<!--en:fc11ddbc-->
Các hàm mục tiêu còn lại cần hai phép quy đổi nhỏ. Trên đường đi VP, mục tiêu $\mathbf{v}$ của :citet:`Salimans.Ho.2022` thỏa mãn $\hat{\mathbf{v}} - \mathbf{v} = (\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon)/\alpha_t$, nên $c = 1/\alpha_t^2 = 1 + e^{-\lambda}$. Vận tốc trên đường đi tuyến tính cũng thỏa mãn cùng hệ thức ấy, với $1/\alpha_t = 1 + e^{-\lambda/2}$. Khi lấy $t$ đều, ta thu được bảng hàm trọng số dưới đây, mỗi hàm xác định sai khác một hằng số nhân (Bài tập :exref:`ex_design-space-implied-weighting` chứng minh chi tiết). Hàng EDM tự lấy mẫu mức nhiễu riêng và sử dụng thang độ lớn dữ liệu $\sigma_{\mathrm{data}}$ sẽ được định nghĩa cùng EDM ở mục sau.

<!--en:da256756-->
| hàm mục tiêu | đường đi và phân phối mức nhiễu | $w(\lambda)$ |

<!--en:c3891fb2-->
| cận biến phân (ELBO) | mọi đường đi | $1$ |

<!--en:b4980c9a-->
| nhiễu, DDPM | VP, $\beta$ tuyến tính, $t$ đều | $\lvert dt/d\lambda\rvert$ |

<!--en:578f4130-->
| nhiễu | tuyến tính, $t$ đều | $\operatorname{sech}^2(\lambda/4)$, gò tại $\lambda = 0$ |

<!--en:710fa150-->
| nhiễu | cosin, $t$ đều | $\operatorname{sech}(\lambda/2)$ |

<!--en:6028811a-->
| $\mathbf{v}$ | cosin, $t$ đều | $e^{-\lambda/2}$ |

<!--en:878d5ddc-->
| vận tốc (khớp dòng) | tuyến tính, $t$ đều | $e^{-\lambda/2}$ |

<!--en:8974faf6-->
| EDM | $\log(\sigma_t/\alpha_t) \sim \mathcal{N}(-1.2, 1.2^2)$ | $\mathcal{N}(\lambda; 2.4, 2.4^2)\,(e^{-\lambda} + \sigma_{\mathrm{data}}^2)$ |

<!--en:fec6f9e5-->
Các phép biến đổi đại số kiểu này rất dễ nhầm hệ số, vì vậy ta hãy để máy tính kiểm tra lại hai hàng trong bảng cùng vị trí đỉnh của trọng số DDPM. Hàm `weighting` tính trực tiếp $w(\lambda)$ cho $t$ phân phối đều mà không cần biến đổi tay: hệ số $c(t)$ là bình phương hệ số góc của mục tiêu theo nhiễu dự đoán (lấy từ `x0_eps` và `target` tại một điểm $\mathbf{x}_t$ cố định), còn $d\lambda/dt$ được tính bằng vi phân tự động chế độ thuận giống như trong hàm `rates`.

<!--en:6469e729-->
Trọng số của mục tiêu vận tốc khớp với $e^{-\lambda/2}$ tới từng chữ số in ra, còn trọng số của mục tiêu $\mathbf{v}$ bằng đúng đường cong đó nhân với $0.64$ trên toàn đoạn từ $\lambda = -8$ đến $4$. Hằng số tỷ lệ này ($0.642$ ở đầu nhiều nhiễu) chính là $2 \cdot 1.008/\pi$. Đường đi cosin của ta lấy theo :citet:`Nichol.Dhariwal.2021`, $\alpha_t \propto \cos\big(\tfrac{\pi}{2}(t + 0.008)/1.008\big)$, có cộng độ dịch nhỏ $0.008$ và chuẩn hóa lại để bắt đầu tại một, nên góc của nó tiến chậm hơn đôi chút so với $\cos\frac{\pi t}{2}$. Độ dịch này chỉ gây ảnh hưởng ở vùng điểm gần như sạch, nơi tỷ số hạ xuống $0.62$ tại $\lambda = 6$ và $0.53$ tại $\lambda = 8$. Như vậy, sai khác một hằng số nhân và đoạn mút gần sạch đó, dự đoán $\mathbf{v}$ trên đường đi cosin và khớp dòng trên đường đi tuyến tính thực chất là cùng một hàm mục tiêu :cite:`Gao.Hoogeboom.Heek.ea.2024`. Hàm mất mát nhiễu trên đường đi VP đạt đỉnh tại $\lambda = -0.9$, lệch nhẹ về phía nhiều nhiễu hơn so với điểm cân bằng tín hiệu – nhiễu. Hai mô hình dự đoán vận tốc và dự đoán nhiễu trong :numref:`sec_diffusion-gaussian-paths` chỉ khác nhau ở hàm trọng số chứ không khác ở bản chất đối tượng mà chúng học (:numref:`fig_diffusion-weightings`).

<!--en:dd2a113f-->
![Các hàm mục tiêu khuếch tán biểu diễn thành hàm trọng số của sai số nhiễu theo log tỷ số tín hiệu trên nhiễu $\lambda$. (a) $w(\lambda)$ trên thang logarit: cận biến phân nằm ngang phẳng, mất mát nhiễu trên đường đi VP $\beta$ tuyến tính đạt đỉnh gần $\lambda \approx -1$, dự đoán $\mathbf{v}$ và khớp dòng dùng chung đường $e^{-\lambda/2}$, còn trọng số của EDM (với $\sigma_{\mathrm{data}} = 0.5$ theo bài báo gốc) có dạng gò. (b) Mật độ của $\lambda$ khi lấy $t$ đều trên ba đường đi và khi lấy thời gian theo phân phối logit-chuẩn của :citet:`Esser.Kulal.Blattmann.ea.2024` trên đường đi tuyến tính.](../img/mdl-diffusion-weightings.svg)

<!--en:846b6517-->
Những hàm trọng số nào trong số trên là cận độ hợp lý? Thật bất ngờ, có nhiều hơn một hàm. Một hàm trọng số bằng một ở phía dưới ngưỡng $\mu$ nào đó và bằng không ở phía trên chính là cận :eqref:`eq_diffusion-elbo-continuous` viết cho dữ liệu đã được làm nhiễu sẵn tới mức log-SNR bằng $\mu$: dữ liệu như vậy bắt đầu đường đi từ $\mu$, nên chỉ các mức thấp hơn $\mu$ mới góp mặt trong cận của nó. Mọi hàm trọng số giảm đơn điệu theo $\lambda$ đều biểu diễn được thành tổ hợp lồi dương của những hàm bậc thang như thế. Do đó, hàm mục tiêu $\mathcal{L}_w$ tương ứng chính là cận độ hợp lý cho dữ liệu được tăng cường nhiễu Gauss ở một mức ngẫu nhiên :cite:`Kingma.Gao.2023`. Với $w = e^{-\lambda/2}$, mật độ pha trộn $-w'(\mu) = \tfrac12 e^{-\mu/2}$ tăng dần về phía log-SNR thấp, nghĩa là dự đoán $\mathbf{v}$ và khớp dòng tương đương với huấn luyện độ hợp lý trên dữ liệu đã phủ mức nhiễu ngẫu nhiên (phần lớn là nhiễu mạnh). Chúng tập trung học cấu trúc thô còn tồn tại qua nhiễu mạnh và gán rất ít trọng số cho chi tiết siêu mịn vốn chi phối giá trị độ hợp lý. Ngược lại, mất mát nhiễu của DDPM và hàm trọng số của EDM đều có đỉnh cực đại ở giữa nên hoàn toàn không thuộc lớp cận độ hợp lý này.

<!--en:08a7608c-->
### Phân phối thời gian dưới góc nhìn lấy mẫu quan trọng

<!--en:30949ba4-->
Phân phối thời gian huấn luyện chỉ đi vào :eqref:`eq_diffusion-weighted-loss` thông qua tích $w(\lambda) = 2c\, p\, |dt/d\lambda|$. Về nguyên tắc, mật độ lấy mẫu thời gian huấn luyện và hàm trọng số mục tiêu là hai lựa chọn tách biệt: nếu lấy mẫu $\lambda$ từ bất kỳ mật độ $p(\lambda)$ nào phủ kín miền tích phân thì

<!--en:d596c229-->
theo đúng đồng nhất thức lấy mẫu quan trọng ở :numref:`sec_mdl-bayes-importance`, nên $p(\lambda)$ chỉ làm thay đổi phương sai của bộ ước lượng gradient. Dẫu vậy, lựa chọn này vẫn rất đáng kể. Lấy $t$ đều trên đường đi VP $\beta$ tuyến tính tiêu tốn gần một nửa số mẫu xuống dưới mức $\lambda = -3$ (phần (b) của :numref:`fig_diffusion-weightings`), nơi hàm dưới dấu tích phân của cận rất nhỏ: $\mathbf{x}_t$ ở đó gần như chỉ còn là nhiễu thuần túy và việc đoán lại nhiễu từ nó quá dễ dàng. :citet:`Nichol.Dhariwal.2021` chuyển sang đường đi cosin chính vì lý do này. Khi cần ước lượng trực tiếp giá trị cận biến phân, họ cũng lấy mẫu bước thời gian theo trọng số quan trọng (Bài tập :exref:`ex_design-space-weights-of-the-bound`).

<!--en:f4a1e89d-->
Trong thực hành hầu như không ai chia ngược lại cho $p(\lambda)$, nên việc đổi phân phối thời gian thực chất là một cách thay đổi trọng số mất mát trá hình. Một lựa chọn phổ biến là phân phối *logit-chuẩn* của :citet:`Esser.Kulal.Blattmann.ea.2024`, $t = 1/(1 + e^{-(m + s n)})$ với $n \sim \mathcal{N}(0, 1)$: tâm $m$ dịch chuyển vùng thời gian dọc theo đường đi, độ trải $s$ ấn định mức độ tập trung quanh tâm, và $m = 0$ gom các thời điểm về quanh $t = \tfrac12$. Khi dùng trực tiếp không chia lại mật độ tại $m = 0$, phân phối này nhân thêm một gò hình chuông quanh khoảng giữa đường đi vào hàm trọng số của mất mát.

<!--en:d6330026-->
## Không gian thiết kế

<!--en:a22fd4be-->
Mỗi bài báo khuếch tán thường ấn định một tổ hợp gồm đường đi, biến mục tiêu, hàm trọng số, phân phối mức nhiễu huấn luyện, kiến trúc mạng và bộ lấy mẫu. :citet:`Karras.Aittala.Aila.ea.2022` đã bóc tách các lựa chọn này ra và chỉ rõ rằng phần lớn chúng có thể chọn độc lập với nhau – cơ sở giúp ta so sánh từng yếu tố một.

<!--en:4347bbe1-->
Một trong những lựa chọn trên là biến mục tiêu tưởng chừng đã biến mất ở tiểu mục trước, khi mọi biến mục tiêu đều quy được về một hàm trọng số đặt lên cùng sai số nhiễu. Tuy nhiên, góc nhìn trọng số chỉ cho biết hàm lý tưởng nào làm cực tiểu hóa mất mát. Nó không cho biết hàm đó khó biểu diễn tới mức nào đối với một mạng hữu hạn, hay sai số sẽ bị khuếch đại bao nhiêu khi quy đổi từ đầu ra này sang đầu ra khác. Bởi vậy, hai hàm mất mát có cùng hàm trọng số vẫn có thể huấn luyện ra hai mạng khác nhau (ý cuối của Bài tập :exref:`ex_design-space-implied-weighting` khảo sát sự khác biệt này), và việc yêu cầu mạng xuất ra đại lượng gì vẫn giữ nguyên tầm quan trọng.

<!--en:9e162eeb-->
### Bảng thiết kế của EDM

<!--en:0417e37d-->
Đặt vào các cột phân loại của Karras và cộng sự (nhóm tác giả gọi phương pháp của mình là EDM), ba mô hình trong :numref:`tab_diffusion_models` cùng với chính EDM được tóm tắt như sau:

<!--en:6f21075b-->
| phương pháp | huấn luyện: đường đi, mức nhiễu, trọng số | đầu ra của mạng | bộ lấy mẫu |

<!--en:fae3b5a9-->
| DDPM | VP, $\beta$ tuyến tính, $t$ đều, mất mát đơn giản | nhiễu | chuỗi tổ tiên, 1000 bước |

<!--en:94398cef-->
| NCSN | $\mathbf{x}_0 + \sigma\boldsymbol\epsilon$, thang nhân hình học của $\sigma$, trọng số $\sigma^2$ | hàm điểm | động lực học Langevin tôi luyện |

<!--en:f2a6dd45-->
| khớp dòng | tuyến tính, $t$ đều | vận tốc | Euler hoặc bộ giải ODE thích ứng |

<!--en:f6561eeb-->
| EDM | $\log \bar\sigma \sim \mathcal{N}(-1.2, 1.2^2)$, trọng số $1/c_{\mathrm{out}}^2$ | ảnh sạch tiền điều kiện | Heun trên lưới $\rho = 7$ |

<!--en:b9134297-->
NCSN :cite:`song2019generative` (:numref:`sec_mdl-score-based-generative-modeling`) không bao giờ co nhỏ dữ liệu ($\alpha = 1$), tương ứng với góc nhìn *phương sai bùng nổ*. EDM làm việc trong hệ tọa độ này cho mọi đường đi qua phép đổi biến $\bar{\mathbf{x}} = \mathbf{x}/\alpha$ với mức nhiễu hiệu dụng $\bar\sigma = \sigma/\alpha$, giống như cách hàm `ode_sample` thực hiện.

<!--en:6837bc90-->
Cột đóng góp mới của EDM chính là cách tham số hóa đầu ra: mạng xuất đại lượng gì, đồng thời đầu vào và đầu ra của mạng được co giãn thế nào. Có hai cân nhắc quyết định thiết kế này. Thứ nhất là thang độ lớn. Mạng $F$ dùng chung bộ trọng số trên mọi mức nhiễu, nên nó cần nhận đầu vào và sinh đầu ra đều có phương sai đơn vị ở mọi mức nhiễu. Đối với dữ liệu có kỳ vọng bằng không và độ lệch chuẩn $\sigma_{\mathrm{data}}$, bộ khử nhiễu có dạng

<!--en:18a3f227-->
và được huấn luyện trên $\|D - \mathbf{x}_0\|^2$ kèm trọng số $1/c_{\mathrm{out}}^2$, nhờ đó mục tiêu huấn luyện của $F$ cũng có phương sai đơn vị (Bài tập :exref:`ex_design-space-edm-preconditioning` suy ra cụ thể các hệ số này). Khi nhiễu thấp, bộ khử nhiễu cho đầu vào đi thẳng qua kết nối tắt ($c_{\mathrm{skip}} \to 1$, $c_{\mathrm{out}} \to 0$) và $F$ chỉ tinh chỉnh phần sai lệch; khi nhiễu cao, đầu ra hoàn toàn là dự đoán của $F$ được co giãn theo thang dữ liệu ($c_{\mathrm{skip}} \to 0$, $c_{\mathrm{out}} \to \sigma_{\mathrm{data}}$). Nếu dữ liệu chưa có tâm tại không, toàn bộ phép suy dẫn vẫn giữ nguyên khi thay $\sigma_{\mathrm{data}}$ bằng căn bậc hai trung bình bình phương, vì mọi phương sai trong phép tính khi đó trở thành mômen bậc hai quanh gốc không. Karras và cộng sự dùng $\sigma_{\mathrm{data}} = 0.5$ cho ảnh tự nhiên; bên dưới ta sẽ đo trực tiếp giá trị này trên tập dữ liệu của mình.

<!--en:57e688b3-->
Lập luận về thang độ lớn cũng chỉ rõ nhược điểm của một mạng dự đoán nhiễu thuần túy. Mạng đó suy ra ảnh sạch bằng phép chia cho hệ số tín hiệu $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$, mà trên đường đi VP thì $\alpha_1 \approx 0.007$, nên ở vùng sát nhiễu thuần túy phép chia này phóng đại sai số nhiễu lên khoảng 150 lần. Bản thân hàm mất mát nhiễu ở vùng đó gần như đã thỏa mãn chỉ bằng cách chép nguyên đầu vào sang đầu ra, nên không có động lực nào ép sai số xuống dưới ngưỡng một phần 150 mà phép chia đòi hỏi. EDM không bao giờ chia cho một số nhỏ như vậy.

<!--en:7e510ca4-->
Cân nhắc thứ hai là khả năng biểu diễn của một mạng hữu hạn. Một bức ảnh nằm gần một tập có số chiều thấp hơn rất nhiều so với tổng số điểm ảnh, trong khi nhiễu lấp đầy mọi chiều. Ở mức nhiễu cao – nơi mạng phải dựng nên toàn bộ bức ảnh từ chút ít tín hiệu mờ nhạt – ảnh sạch là đại lượng dễ xuất ra hơn, và tại đó $c_{\mathrm{skip}} \to 0$ để $F$ dự đoán ảnh sạch đã co giãn; còn ở mức nhiễu thấp, $F$ chuyển sang dự đoán một bội số của nhiễu đóng vai trò lượng hiệu chỉnh nhỏ cộng vào đầu vào. :citet:`Li.He.2026` đẩy lập luận này tới giới hạn: các mạng transformer hoạt động trực tiếp trên các mảnh điểm ảnh lớn thất bại khi dự đoán nhiễu hoặc vận tốc nhưng lại thành công khi dự đoán thẳng ảnh sạch.

<!--en:95b3ab72-->
Lớp `EDM` bọc mạng $F(\mathbf{x}, t)$ bằng tầng tiền điều kiện trên trong hệ tọa độ của đường đi ($c_{\mathrm{in}} \bar{\mathbf{x}} = \mathbf{x}/n$ với $n^2 = \sigma^2 + \alpha^2 \sigma_{\mathrm{data}}^2$, luôn hữu hạn ngay cả khi $\alpha = 0$) và xuất ra dự đoán ảnh sạch; hàm `edm_loss` lấy mẫu các mức nhiễu log-chuẩn và nhân trọng số tương ứng. Karras và cộng sự còn đưa mức nhiễu vào mạng dưới dạng $\tfrac14 \log \bar\sigma$. Lớp `EDM` của ta vẫn truyền thời gian $t$ của đường đi giống mọi mô hình khác trong chương để các phép so sánh bên dưới chỉ thay đổi đúng một yếu tố là tham số hóa đầu ra.

<!--en:57930892-->
### Mức nhiễu và thang không gian của ảnh

<!--en:ca5a8afc-->
Một mức nhiễu xóa đi thành phần nào của bức ảnh? Dưới phép biến đổi Fourier hai chiều trực chuẩn, nhiễu trắng có độ lệch chuẩn $\sigma$ mang năng lượng $\sigma^2$ dàn đều ở mọi tần số, trong khi ảnh tự nhiên tập trung năng lượng ở các tần số thấp; một tần số sẽ bị che khuất ngay khi năng lượng nhiễu vượt quá năng lượng ảnh. Ô mã dưới đây vẽ phổ năng lượng của tập ảnh kiểm tra – lấy trung bình trên các vành tròn bán kính $r$ chu kỳ trên mỗi ảnh – đặt cạnh ba mức nhiễu.

<!--en:c802195a-->
Năng lượng ảnh giảm tới ba bậc độ lớn khi đi từ một lên mười bốn chu kỳ trên mỗi ảnh. Nhiễu ở mức $\sigma = 0.1$ nằm thấp hơn phổ ảnh ở mọi nơi; mức $\sigma = 0.3$ che khuất các vành tần số từ khoảng 9 chu kỳ trên ảnh trở ra; còn mức $\sigma = 1$ che khuất từ khoảng 4 chu kỳ trên ảnh. Như vậy, cộng thêm nhiễu đóng vai trò một bộ lọc thông thấp có tần số cắt giảm dần khi $\sigma$ tăng, và quá trình lấy mẫu diễn ra từ thô đến tinh: những bước nhiều nhiễu quyết định phom dáng tổng thể của món trang phục, còn những bước cuối cùng mới điền kết cấu bề mặt :cite:`Dieleman.2024`.

<!--en:6a735f81-->
Góc nhìn phổ tần số cũng lý giải vì sao lịch nhiễu phải phụ thuộc vào độ phân giải ảnh. Ở kích thước $56 \times 56$ với cùng mức nhiễu trên từng điểm ảnh, phép lấy trung bình mỗi khối $2 \times 2$ sẽ khôi phục bức ảnh $28 \times 28$ trong khi bốn giá trị nhiễu độc lập lấy trung bình chỉ còn phương sai $\sigma^2/4$: xét trên cấu trúc thô, tỷ số tín hiệu trên nhiễu đã tăng gấp bốn lần, khiến lịch nhiễu tinh chỉnh ở độ phân giải thấp trở nên quá dễ ở độ phân giải cao hơn. :citet:`Hoogeboom.Heek.Salimans.2023` khắc phục bằng cách dịch $\lambda_t$ xuống một lượng bằng logarit tỷ số tổng số điểm ảnh (Bài tập :exref:`ex_design-space-resolution-schedule`, :numref:`fig_diffusion-schedules`).

<!--en:d362d8b2-->
![Các lịch nhiễu trên đồng hồ log-SNR: đồ thị $\lambda_t$ theo $t$ cho các đường đi VP $\beta$ tuyến tính, cosin, tuyến tính và đường đi cosin đã dịch chuyển cho ảnh có cạnh dài gấp bốn lần ($\lambda_t - \log 16$). Đường đi VP dừng ở $\lambda \approx -10$, trong khi các đường còn lại tiến tới $-\infty$. Dải băng ngang đánh dấu ngưỡng log-SNR mà tại đó nhiễu che khuất các thành phần trên 6 chu kỳ mỗi ảnh của Fashion-MNIST.](../img/mdl-diffusion-schedules.svg)

<!--en:34ace9e9-->
Phép lấy trung bình theo khối cũng khuếch đại bất kỳ lượng tín hiệu nào còn sót lại ở điểm cuối lịch nhiễu. Đường đi VP của ta kết thúc ở $\lambda \approx -10$, nơi trung bình cộng của toàn bộ 784 điểm ảnh chỉ có tỷ số tín hiệu trên nhiễu tối đa là $784\, e^{-10} \approx 0.04$, quá nhỏ để đọc được thông tin gì. Tuy nhiên, lịch nhiễu của Stable Diffusion từng dừng ở mức log-SNR khoảng $-5$ trên biểu diễn tiềm ẩn cỡ $64 \times 64$ mỗi kênh, nơi giá trị trung bình toàn kênh đạt tỷ số lên tới $4096\, e^{-5} \approx 28$. Mô hình học thói quen dựa dẫm vào độ sáng tổng thể còn sót lại đó, và vì lúc sinh mẫu bộ lấy mẫu luôn xuất phát từ nhiễu có trung bình bằng không, mô hình không thể tạo ra những bức ảnh rất sáng hoặc rất tối :cite:`Lin.Liu.Li.ea.2024`.

<!--en:54be2b45-->
### So sánh từng nhân tố một

<!--en:7bc87fae-->
Giờ ta đã có thể kiểm tra từng lựa chọn thiết kế một trên dữ liệu ảnh. Cấu hình cơ sở là công thức ở :numref:`sec_diffusion-images` – dự đoán vận tốc trên đường đi tuyến tính với $t$ phân phối đều – và mỗi hàng tiếp theo chỉ thay đổi đúng một yếu tố:

<!--en:5021597c-->
| cấu hình | điểm thay đổi so với cấu hình cơ sở |

<!--en:3f5d6a23-->
| `t logit-normal` | thời gian theo phân phối logit-chuẩn với $m = 0$, $s = 1$ của :citet:`Esser.Kulal.Blattmann.ea.2024` |

<!--en:b7266e7d-->
| `t logit-normal, m = -0.5` | tương tự nhưng dịch tâm về $t \approx 0.38$, gần phía dữ liệu hơn |

<!--en:84eb6986-->
| `cosine path, v` | dự đoán $\mathbf{v}$ trên đường đi cosin – cùng hàm mục tiêu với cấu hình cơ sở theo bảng trọng số |

<!--en:4d3eb97f-->
| `t at EDM's levels` | các mức nhiễu log-chuẩn của EDM, làm đối chứng cho hàng kế tiếp |

<!--en:2f9bbdbc-->
| `EDM, clean image` | dự đoán ảnh sạch tiền điều kiện của EDM kèm mức nhiễu và trọng số của nó |

<!--en:e48d361a-->
Mỗi mô hình là một mạng `d2l.UNet` 64 kênh không điều kiện, huấn luyện trong 5000 bước cập nhật (bằng một phần ba ngân sách ở :numref:`sec_diffusion-images`) từ hai hạt giống; riêng cấu hình cơ sở, cấu hình đối chứng và EDM – ba hàng cần phân giải kỹ nhất – được chạy bốn hạt giống. Tất cả đều sinh mẫu từ chung 5000 ảnh nhiễu bằng phương pháp Heun và chấm điểm bằng khoảng cách Fréchet (FD) so với 5000 ảnh kiểm tra. Bộ lấy mẫu đặt ra một câu hỏi về tính công bằng. Bài báo gốc của EDM lấy mẫu trên lưới $\rho = 7$, nhưng đối với mô hình huấn luyện bằng thời gian đều thì :numref:`sec_diffusion-samplers` đã thấy lưới đó không tốt hơn lưới tuyến tính ở ngân sách bước này. Dù vậy, lưới đó vẫn có thể hợp hơn với mô hình huấn luyện ở phân phối mức nhiễu của EDM – điều mà hàng đối chứng cho phép kiểm tra tách biệt. Chỉ so sánh trên một lưới duy nhất có thể thiên vị một công thức, nên mọi mô hình đều được lấy mẫu trên cả hai lưới: lưới EDM (49 lần gọi mạng) và lưới tuyến tính (48 lần gọi mạng). Trước tiên, ô mã đo thống kê điểm ảnh để tính $\sigma_{\mathrm{data}}$ của EDM, đồng thời đo mức sàn của :numref:`subsec_diffusion-fd-reference`, tức khoảng cách FD giữa hai tập ảnh thật.

<!--en:ad2a398a-->
Ảnh Fashion-MNIST phần lớn là nền đen: các điểm ảnh có trung bình $-0.43$ và căn bậc hai trung bình bình phương bằng $0.83$, cao hơn hẳn giá trị $0.5$ trong bài báo EDM, và ô mã truyền giá trị đo thực tế này vào `EDM`. Hai tập gồm 5000 ảnh thật có khoảng cách FD với nhau thấp hơn $0.2$ một chút.

<!--en:558a9e89-->
Hàm `logit_normal_loss` chính là `regression_loss` nhưng thay thời gian đều bằng thời gian logit-chuẩn. Trên đường đi tuyến tính, $\bar\sigma = t/(1 - t)$ nên $\log \bar\sigma = m + s n$: khi đặt $m = -1.2$ và $s = 1.2$, mô hình vận tốc được huấn luyện tại đúng phân phối mức nhiễu log-chuẩn của EDM, nhờ đó hàng đối chứng cùng tên chỉ khác hàng EDM ở cách tham số hóa mạng và trọng số mất mát. Bản thân cấu hình đó cũng là một phân phối logit-chuẩn có tâm dịch sâu hơn nữa về phía dữ liệu so với hàng $m = -0.5$, nằm quanh $t \approx 0.23$.

<!--en:000ebe4f-->
Vòng lặp dưới đây huấn luyện từng công thức, lấy mẫu mọi mô hình trên cả hai lưới từ cùng nguồn nhiễu rồi in ra, cho từng hàng và từng lưới, giá trị FD trung bình qua các hạt giống kèm theo FD của từng hạt giống trong ngoặc đơn. Có một kết quả ta có thể tiên đoán trước khi chạy: mất mát dự đoán $\mathbf{v}$ trên đường đi cosin chính là hàm mục tiêu cơ sở viết trong hệ tọa độ khác, nên chất lượng của nó sẽ không kém hơn.

<!--en:ec06881c-->
Tại mốc 5000 lần cập nhật (bằng một phần tư ngân sách 20 000 bước sẽ dùng cho khuếch tán tiềm ẩn ở :numref:`sec_diffusion-latent`), bảng kết quả đo chất lượng mẫu ở giai đoạn đầu huấn luyện qua nhiều hạt giống trên hai lưới lấy mẫu:

<!--en:f77f3b0c-->
1. **Độ nhạy với lưới lấy mẫu:** Mọi mô hình vận tốc huấn luyện trên đường đi tuyến tính (kể cả hàng đối chứng huấn luyện tại các mức nhiễu của EDM) đều đạt FD thấp hơn từ $0.3$ đến $1.3$ trên lưới tuyến tính so với trên lưới EDM, trong khi mô hình EDM có tiền điều kiện hầu như không nhạy với việc chọn lưới. Bản thân việc huấn luyện ở mức nhiễu của EDM không tự động biến lưới EDM thành lưới tốt hơn.

<!--en:3b9a57ca-->
2. **Phân phối mức nhiễu huấn luyện:** Đặt tâm thời gian huấn luyện logit-chuẩn ở $m = 0$ ($t = 0.5$) làm FD xấu đi $1.1$–$1.3$ trên lưới EDM ($0.5$–$0.75$ trên lưới tuyến tính) so với lấy $t$ đều. Dịch tâm logit-chuẩn về phía dữ liệu ($m = -0.5$, $t \approx 0.38$) hoặc dùng các mức nhiễu của EDM ($m = -1.2$, $t \approx 0.23$) xóa bỏ hoàn toàn sự sụt giảm này.

<!--en:d393d409-->
3. **Biến mục tiêu và tiền điều kiện:** Trên lưới tuyến tính, công thức vận tốc cơ sở, dự đoán $\mathbf{v}$ trên đường đi cosin và EDM đạt các khoảng giá trị FD chồng lấp lên nhau qua các hạt giống.

<!--en:720c53b4-->
Dưới đây là mẫu sinh của hạt giống đầu tiên trên lưới EDM, mỗi hàng ứng với một công thức theo đúng thứ tự bảng trên, xuất phát từ cùng mười ảnh nhiễu:

<!--en:3dfb4f58-->
Ở hầu hết các cột, cả sáu công thức đều vẽ ra cùng một món trang phục từ cùng một mẫu nhiễu và chỉ khác nhau ở chi tiết nhỏ; chỉ ở một vài cột món đồ mới đổi sang loại khác. Các công thức học gần như cùng một ánh xạ từ nhiễu sang ảnh, đúng như kỳ vọng khi tất cả đều ước lượng chung một kỳ vọng hậu nghiệm dưới các hàm trọng số khác nhau.

<!--en:380c91a7-->
Mất mát kiểm tra đo tách riêng tại từng mức nhiễu chỉ ra chính xác chỗ hụt hơi của mô hình logit-chuẩn đặt tâm ở giữa. Ô mã dưới đây đánh giá mô hình đó cùng mô hình cơ sở tại các mức nhiễu đơn lẻ trên chung 2000 ảnh kiểm tra và cùng mẫu nhiễu.

<!--en:a380813f-->
Tại $t = \tfrac12$ – vùng tập trung phần lớn thời điểm huấn luyện của mình – mô hình logit-chuẩn nhỉnh hơn nhẹ so với cấu hình cơ sở (mất mát 127 so với 131); nhưng tại $t = 0.01$, nó tệ hơn hẳn (khoảng 670 đến 700 so với 420 đến 440). Phân phối này lấy chưa tới một mẫu trong ba nghìn mẫu rơi xuống dưới $t = 0.03$ (nơi phân phối đều dành ra ba mẫu trong mỗi một trăm mẫu), mà những bước cuối cùng của mọi bộ lấy mẫu lại cần chính vùng nhiễu thấp đó để gọt giũa chi tiết tinh. Esser và cộng sự chọn vị trí tâm này cho không gian tiềm ẩn của những bức ảnh lớn hơn nhiều; theo lập luận thang độ phân giải ở trên, ảnh nhỏ $28 \times 28$ định hình cấu trúc ở mức nhiễu thấp hơn, và hàng dịch tâm đã đưa các mức huấn luyện về đúng vùng đó.

<!--en:87a4e31b-->
### Chọn công thức thiết kế

<!--en:00eb6a2c-->
Khi xây dựng một mô hình mới, ba quy tắc thiết kế đúc kết rõ từ phân tích của ta:

<!--en:4754eb46-->
1. **Chọn biến mục tiêu có điều kiện tốt trên đường đi chạm tới nhiễu thuần túy ($\alpha_1 = 0$):** Dự đoán vận tốc trên đường đi tuyến tính, dự đoán $\mathbf{v}$ trên đường đi cosin và tiền điều kiện EDM đều giữ thang độ lớn cân bằng ở cả hai đầu đoạn $[0, 1]$, trong khi dự đoán nhiễu trần phải chia cho $\alpha_t \to 0$ lúc khôi phục $\hat{\mathbf{x}}_0$ ở vùng nhiễu cao.

<!--en:60be8586-->
2. **Đặt phân phối mức nhiễu huấn luyện vào đúng vùng hình thành cấu trúc không gian:** Đối với ảnh $28 \times 28$, lấy $t$ đều hoặc dùng logit-chuẩn dịch về phía nhiễu thấp ($m < 0$) vượt trội hơn logit-chuẩn đặt tâm ở $t = 0.5$; khi độ phân giải cạnh ảnh tăng lên $r$ lần, hãy dịch lịch log-SNR xuống một lượng $\log r^2$ (:numref:`subsec_diffusion-design-space-scales`).

<!--en:c79081ca-->
3. **Chọn hàm trọng số mất mát hướng tới chất lượng mẫu sinh chứ không hướng tới cận độ hợp lý:** Trọng số phẳng $w(\lambda) \equiv 1$ tối ưu cận độ hợp lý nên dồn quá nhiều công sức cho chi tiết mịn ở vùng nhiễu thấp. Các hàm trọng số chiết khấu miền log-SNR cao như $w(\lambda) = e^{-\lambda/2}$ (khớp dòng và dự đoán $\mathbf{v}$) mới là những lựa chọn tạo ra mẫu ảnh chất lượng tốt trong thực tế :cite:`Kingma.Gao.2023`. Ngay trên hỗn hợp hai chiều của ta, trọng số cận biến phân thậm chí còn không mang lại độ hợp lý dòng tốt nhất cho mạng cỡ nhỏ.

<!--en:4b2b8d49-->
Lựa chọn mặc định của chương này – hồi quy vận tốc trên đường đi tuyến tính với $t$ phân phối đều, tích phân trên lưới thời gian tuyến tính – thỏa mãn trọn vẹn cả ba tiêu chí mà không phát sinh thêm siêu tham số phụ. Sang :numref:`sec_diffusion-latent`, ta sẽ tìm hiểu cách tránh tiêu tốn các lần gọi mạng vào chi tiết điểm ảnh tần số cao bằng cách đưa quá trình khuếch tán vào một không gian tiềm ẩn học được.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:711539b9-->
Đảo ngược chuỗi làm nhiễu thuận xác định một mô hình biến tiềm ẩn có âm log-hợp lý bị chặn trên bởi ELBO – tổng các sai số dự đoán nhiễu nhân trọng số bằng một nửa mức giảm log-SNR ở từng bước $\tfrac12(\lambda_{k-1} - \lambda_k)$, với giới hạn thời gian liên tục là $\frac12 \int \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}\|^2\, d\lambda$. Tổng quát hơn, mọi hàm mục tiêu khuếch tán và khớp dòng tiêu chuẩn đều viết được trong tọa độ log-SNR dưới dạng $\mathcal{L}_w = \frac12 \int w(\lambda)\, \mathbb{E}\|\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \boldsymbol\epsilon\|^2\, d\lambda$, trong đó các hàm trọng số giảm đơn điệu $w(\lambda)$ tương ứng với cận độ hợp lý trên dữ liệu tăng cường nhiễu; cụ thể, khớp dòng trên đường đi tuyến tính và dự đoán $\mathbf{v}$ trên đường đi cosin có chung trọng số $w(\lambda) \propto e^{-\lambda/2}$. Trên hỗn hợp ba mode, mạng đã huấn luyện khớp âm log-hợp lý của trường lý tưởng trong phạm vi $0.005$ nat theo cả ELBO liên tục lẫn công thức đổi biến của ODE dòng xác suất; còn khi năng lực mạng bị giới hạn, $w(\lambda) \equiv 1$ cho ELBO chặt hơn trong khi hồi quy nhiễu không trọng số cho độ hợp lý dòng tốt hơn và ít mẫu lạc hơn. Cuối cùng, phép tiền điều kiện EDM co giãn đầu vào mạng, kết nối tắt và biến mục tiêu về phương sai đơn vị trên mọi mức nhiễu, đồng thời vì nhiễu trắng tác động như bộ lọc thông thấp lên ảnh tự nhiên nên khi tăng độ phân giải cạnh ảnh lên $r$ lần, ta cần dịch lịch log-SNR xuống một lượng $2 \log r$.

<!--en:2294243a-->
## Bài tập

<!--en:ea86337d-->
1. [code] **Trọng số của cận biến phân.** ● Gọi $\omega_k$ là trọng số trong :eqref:`eq_diffusion-lt-eps`.
    1. Hãy tính $\omega_k$ ứng với $\nu_k = \beta_k$ và $\nu_k = \tilde\beta_k$ tại mọi bước $k = 2, \ldots, 1000$ của chuỗi VP rồi vẽ cả hai trên trục logarit. Tỷ phần của $\sum_k \omega_k$ tập trung vào các bước $k \le 20$ bằng bao nhiêu ở mỗi lựa chọn? Hàm mất mát đơn giản phân bổ tỷ phần bao nhiêu vào đoạn đó?
    1. Hãy tính giá trị cận rời rạc của chuỗi :eqref:`eq_diffusion-elbo-terms` trên hỗn hợp Gauss khi dùng bộ dự đoán nhiễu chính xác, $\nu_k = \tilde\beta_k$ và số hạng tái tạo trong bài viết ở mức nhiễu của bước 1. Hãy so sánh kết quả với âm log-hợp lý thực và với cận liên tục trong bài. Dựa vào ví dụ hai bước đã phân tích, bạn dự đoán những bước nào đóng góp phần lớn lượng dư thừa của cận, và vì sao?
    1. Một ước lượng minibatch thông thường của cận rời rạc lấy mẫu $k$ theo phân phối đều. Thay vào đó, :citet:`Nichol.Dhariwal.2021` lấy mẫu $k$ với xác suất $p_k$ tỷ lệ thuận với căn bậc hai trung bình bình phương của giá trị $L_{k-1}$ trên từng mẫu rồi chia số hạng lấy được cho $p_k$. Vì sao cách làm này giảm được phương sai của ước lượng? Trên hỗn hợp ba mode, bộ lấy mẫu như vậy sẽ chọn những bước nào thường xuyên nhất?
   :exlabel:`ex_design-space-weights-of-the-bound`

<!--en:2c7944c6-->
1. **Hàm trọng số ngầm định.** Hãy sử dụng :eqref:`eq_diffusion-weighted-loss`.
    1. Hãy chứng minh rằng hàm mất mát vận tốc trên đường đi tuyến tính với $t$ phân phối đều có $w(\lambda) \propto e^{-\lambda/2}$, và hàm mất mát $\mathbf{v}$ trên đường đi cosin $\alpha_t = \cos\frac{\pi t}{2}$, $\sigma_t = \sin\frac{\pi t}{2}$ cũng có cùng hàm trọng số đó.
    1. Hãy chứng minh rằng hàm mất mát nhiễu trên đường đi cosin với $t$ phân phối đều có $w(\lambda) \propto \operatorname{sech}(\lambda/2)$, đồng thời tính $w$ cho hàm mất mát nhiễu và hàm mất mát $\mathbf{v}$ trên đường đi VP $\beta$ tuyến tính `vp`.
    1. Những hàm trọng số nào trong số trên biến thiên đơn điệu theo $\lambda$? Hàm mất mát nhiễu trên đường đi VP giảm nhẹ trọng số ở những mức nhiễu nào so với hàm mất mát $\mathbf{v}$ trên cùng đường đi, và giảm đi theo hệ số bao nhiêu tại bước cuối cùng?
    1. (Lập trình.) Theo ý đầu, hàm mất mát $\mathbf{v}$ trên đường đi cosin và hàm mất mát vận tốc trên đường đi tuyến tính là cùng một hàm mục tiêu, thế nhưng thí nghiệm so sánh trong bài lại huấn luyện ra hai mạng khác nhau từ chúng. Hãy đánh giá hai mô hình hạt giống đầu tiên của thí nghiệm tại từng mức nhiễu đơn lẻ giống ô mã cuối của phép so sánh, sau khi quy đổi đầu ra của cả hai về dự đoán nhiễu tại cùng mức $\lambda$ bằng `make_pred`. Hai mạng khác nhau ở những mức nhiễu nào? Hai đường đi đưa cùng một điểm dữ liệu vào mạng dưới hai thang độ lớn khác nhau: tại $t = 1/2$, đầu vào trên mỗi đường đi có thang độ lớn bằng bao nhiêu, và sự khác biệt đó giải thích kết quả quan sát được như thế nào?
   :exlabel:`ex_design-space-implied-weighting`

<!--en:4a91eff7-->
1. [code] **Độ hợp lý trong không gian nhiều chiều.** ● Trong không gian $d$ chiều, phép tính độ phân kỳ chính xác trong `pf_nll` cần $d$ đạo hàm chế độ thuận cho mỗi lần tính trường. Hãy thay nó bằng ước lượng vết Hutchinson $\mathbf{r}^\top (\partial \mathbf{u}/\partial \mathbf{x})\, \mathbf{r}$ ở :numref:`sec_mdl-neural-odes-cnf` với một vector Rademacher $\mathbf{r}$ mỗi bước, chỉ tốn đúng một phép tính đạo hàm :cite:`Grathwohl.Chen.Bettencourt.ea.2018`.
    1. Hãy chứng minh rằng ước lượng $\log p$ thu được là không chệch. Phương sai của một lần thăm dò đã được suy ra ở ý đầu của Bài tập :exref:`ex_mdl-odes-solvers-hutchinson-variance` trong :numref:`sec_mdl-neural-odes-cnf`; hãy đo độ lệch chuẩn của ước lượng trên mỗi điểm của hỗn hợp Gauss, rồi đem so với khoảng chênh vài phần nghìn nat giữa mạng đã huấn luyện và trường chính xác. Cần bao nhiêu vector thăm dò mỗi bước, hoặc bao nhiêu điểm kiểm tra, để phân giải được khoảng chênh nhỏ đó?
    1. Hãy áp dụng ước lượng này cho mô hình cơ sở của bảng so sánh (vận tốc trên đường đi tuyến tính) trên 100 ảnh kiểm tra, sau khi cộng thêm nhiễu đều có bề rộng bằng một mức xám là $2/255$ vào từng điểm ảnh. Hãy báo cáo kết quả theo đơn vị bit trên mỗi chiều, $\big(-\log p(\mathbf{x})/d + \log 127.5\big)/\log 2$, tương ứng với số bit trên mỗi điểm ảnh của ảnh 8-bit. Một mật độ phân bố đều trên 256 mức xám có điểm số đúng bằng 8 bit; một mô hình hoạt động tốt đạt mức thấp hơn nhiều (chỉ vài bit hoặc ít hơn), còn giá trị xấp xỉ hay vượt quá 8 thường báo hiệu thiếu số hạng $\log 127.5$ hoặc nhầm dấu. Huấn luyện lên 15 000 bước cập nhật sẽ làm kết quả thay đổi ra sao?
   :exlabel:`ex_design-space-hutchinson`

<!--en:063a1299-->
1. **Độ phân giải và lịch nhiễu.** Đặt $\mathrm{SNR}_t = \alpha_t^2/\sigma_t^2$ cho dữ liệu có phương sai đơn vị trên mỗi điểm ảnh.
    1. Hãy chứng minh rằng việc nhân dữ liệu với hằng số $\kappa$ sẽ nhân tỷ số phương sai tín hiệu trên nhiễu trong $\mathbf{x}_t$ lên $\kappa^2$ lần tại mọi thời điểm $t$.
    1. Hãy phóng to mỗi bức ảnh lên kích thước $28 r \times 28 r$ điểm ảnh bằng cách lặp lại từng điểm ảnh thành một khối $r \times r$, rồi làm nhiễu ảnh lớn bằng cùng lịch nhiễu cũ. Hãy chứng minh rằng phép lấy trung bình ảnh nhiễu trên từng khối sẽ thu lại ảnh gốc ở tỷ số tín hiệu trên nhiễu bằng $r^2\, \mathrm{SNR}_t$.
    1. Với $r = 32$ (ảnh cỡ $896 \times 896$), hãy tính $r^2\, \mathrm{SNR}_1$ cho lịch `vp`, và tìm thời điểm tương ứng trên đường đi của ảnh $28 \times 28$ có cùng tỷ số đó. Kết quả này hàm ý điều gì đối với một mô hình $896 \times 896$ huấn luyện bằng lịch nhiễu trên khi bộ lấy mẫu xuất phát từ nhiễu thuần túy?
    1. Cần dịch $\lambda_t$ đi một lượng bao nhiêu để ảnh lớn sau khi lấy trung bình khối đi qua đúng chuỗi tỷ số như mô hình $28 \times 28$? Hãy đối chiếu kết quả với phép dịch của :citet:`Hoogeboom.Heek.Salimans.2023`.
    1. (Lập trình.) Hãy phóng to Fashion-MNIST lên $56 \times 56$ bằng cách lặp điểm ảnh, rồi huấn luyện công thức cơ sở của bảng so sánh trên đó theo hai cách: giữ nguyên đường đi tuyến tính và dịch $\lambda_t$ đi $-\log 4$, mỗi cách chạy hai hạt giống. Phép dịch lịch có cải thiện chất lượng vượt lên trên biên độ dao động giữa các hạt giống đúng như ý thứ tư dự đoán hay không?
   :exlabel:`ex_design-space-resolution-schedule`

<!--en:23666b3c-->
1. **Hậu nghiệm thuận.** Hãy suy ra :eqref:`eq_diffusion-posterior`.
    1. Hãy viết

       $$q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0) \propto q(\mathbf{x}_k \mid \mathbf{x}_{k-1})\, q(\mathbf{x}_{k-1} \mid \mathbf{x}_0)$$

       thành tích của hai phân phối Gauss theo biến $\mathbf{x}_{k-1}$, cộng hai độ chính xác (nghịch đảo phương sai) của chúng và tổ hợp hai kỳ vọng theo tỷ lệ độ chính xác.
    1. Hãy chứng minh $\tilde\beta_k \le \beta_k$, dấu bằng chỉ xảy ra khi $\sigma_{k-1}^2 = 1$. Ở đoạn nào trên chuỗi thì $\tilde\beta_k$ nhỏ hơn rất nhiều so với $\beta_k$?
    1. Trong ví dụ hai bước của bài viết, giả sử dữ liệu tuân theo $\mathcal{N}(0, a^2)$. Hãy chứng minh rằng phương sai $\nu_2$ làm cực tiểu hóa cận biến phân bằng $\mathrm{Var}(x_1 \mid x_2)$, đồng thời giá trị này tiến tới $\tilde\beta_2$ khi $a \to 0$ và bằng $\beta_2$ tại $a = 1$ – chính là hai lựa chọn phương sai trong :citet:`ho2020denoising`.
   :exlabel:`ex_design-space-forward-posterior`

<!--en:fbc3f79d-->
1. **Tiền điều kiện của EDM.** ● Cho $\mathbf{x}_0$ có kỳ vọng bằng không và phương sai trên mỗi tọa độ bằng $\sigma_{\mathrm{data}}^2$, độc lập với nhiễu.
    1. Hãy chọn $c_{\mathrm{in}}$ sao cho đầu vào $c_{\mathrm{in}}(\mathbf{x}_0 + \bar\sigma\boldsymbol\epsilon)$ của $F$ có phương sai bằng một. Viết mục tiêu huấn luyện của $F$ dưới dạng $(\mathbf{x}_0 - c_{\mathrm{skip}}\, \bar{\mathbf{x}})/c_{\mathrm{out}}$, hãy chọn $c_{\mathrm{skip}}$ để cực tiểu hóa phương sai mục tiêu, rồi chọn $c_{\mathrm{out}}$ để đưa phương sai cực tiểu đó về bằng một. Hãy đối chiếu kết quả với :eqref:`eq_diffusion-edm-precond`. Hãy làm lại với mômen bậc hai thay cho phương sai khi dữ liệu có kỳ vọng khác không, và chứng minh rằng $\sigma_{\mathrm{data}}$ khi đó trở thành căn bậc hai trung bình bình phương.
    1. Hãy chứng minh rằng hàm mất mát $\|D - \mathbf{x}_0\|^2 / c_{\mathrm{out}}^2$ bằng $\|F - \textrm{target}\|^2$, và khi quy về mất mát dự đoán nhiễu thì nó bằng sai số bình phương của nhiễu nhân với $(e^{-\lambda} + \sigma_{\mathrm{data}}^2)/\sigma_{\mathrm{data}}^2$.
    1. Với $\log \bar\sigma \sim \mathcal{N}(-1.2, 1.2^2)$, hãy chứng minh rằng hàm trọng số của EDM có dạng $w(\lambda) \propto \mathcal{N}(\lambda; 2.4, 2.4^2)\, (e^{-\lambda} + \sigma_{\mathrm{data}}^2)$. Đỉnh của nó nằm ở đâu? :citet:`Kingma.Gao.2023` biến hàm trọng số này thành đơn điệu bằng cách giữ nguyên giá trị đỉnh cho mọi $\lambda$ nằm dưới điểm đạt đỉnh. Theo định lý trong bài, thay đổi đó biến hàm mục tiêu của EDM thành đại lượng gì?
   :exlabel:`ex_design-space-edm-preconditioning`

<!--en:c9739d21-->
[Thảo luận](https://d2l.discourse.group/t/36891)

<!--en:0d841739-->
Độ hợp lý, trọng số và không gian thiết kế khuếch tán<br>**cận biến phân (ELBO) · trọng số log-SNR w(λ) · độ hợp lý ODE dòng xác suất · tiền điều kiện EDM · co giãn theo độ phân giải**

<!--en:4281c7c2-->
::: {.slide title="Hồi quy nhiễu liên hệ thế nào với hợp lý cực đại?"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:a61dd408-->
- **1. Cận biến phân (ELBO):** Sohl-Dickstein và cộng sự (2015) cùng Ho và cộng sự (2020) chỉ ra chuỗi ngược là mô hình biến tiềm ẩn có NLL bị chặn trên bởi tổng có trọng số các sai số dự đoán nhiễu.

<!--en:c4e1be51-->
- **2. Độ hợp lý ODE dòng xác suất:** Song và cộng sự (2021) lấy tích phân $-\nabla \cdot \mathbf{u}_t(\mathbf{x}_t)$ dọc theo quỹ đạo ODE tất định để tính log-mật độ chính xác $\log p_{\boldsymbol\theta}(\mathbf{x}_0)$.

<!--en:092fc48b-->
- **3. Trọng số log-SNR $w(\lambda)$:** Kingma và Gao (2023) chứng minh mọi hàm mục tiêu khuếch tán và khớp dòng đều rút gọn về $\frac{1}{2}\int w(\lambda)\,\mathbb{E}\|\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \boldsymbol\epsilon\|^2\,d\lambda$.

<!--en:c410087f-->
::: {.slide title="Chuỗi ngược dưới dạng mô hình biến tiềm ẩn (ELBO)"}

<!--en:37bbea7c-->
[Cận trên biến phân cho âm log-hợp lý]{.kicker}

<!--en:309c4dd4-->
- **Độ hở Jensen chính xác:** Độ hở của cận bằng $D_{\textrm{KL}}\big(q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) \,\|\, p_{\boldsymbol\theta}(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big)$, triệt tiêu khi chuỗi ngược khớp đúng phân phối hậu nghiệm đảo ngược thời gian thực.

<!--en:a95eaeed-->
- **Khoản phạt bỏ sót mode:** Lấy trung bình trên $p(\mathbf{x}_0)$, $\mathbb{E}_p[L(\mathbf{x}_0)] \ge H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$, áp mức phạt nặng nếu mô hình bỏ sót bất kỳ mode nào.

<!--en:7e0bcafe-->
::: {.slide title="Thu gọn lồng nhau ELBO thành các phân kỳ KL theo từng bước"}

<!--en:f7e11043-->
[Số hạng tiên nghiệm, khử nhiễu và tái tạo]{.kicker}

<!--en:2fc0c7b3-->
- **Thu gọn lồng nhau nhờ quy tắc Bayes:** Viết lại $q(\mathbf{x}_k \mid \mathbf{x}_{k-1}, \mathbf{x}_0)$ qua quy tắc Bayes giúp giản ước hết các phân phối biên trung gian qua $k = 2, \ldots, T$.

<!--en:2f71a1eb-->
- **Hậu nghiệm Gauss khả tính:** Lấy điều kiện trên cả hai đầu mút $(\mathbf{x}_0, \mathbf{x}_k)$ biến $q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0) = \mathcal{N}(\tilde{\boldsymbol\mu}_k, \tilde\beta_k\mathbf{I})$ thành phân phối Gauss chính xác với $\tilde\beta_k = \beta_k\sigma_{k-1}^2/\sigma_k^2 < \beta_k$.

<!--en:1a7300f4-->
::: {.slide title="Ví dụ minh họa: ELBO hai bước chính xác trên dữ liệu N(0, 1)"}

<!--en:348c8689-->
[Kiểm chứng từng số hạng bằng tính tay]{.kicker}

<!--en:83f3a18f-->
Xét dữ liệu chuẩn tắc $1\text{D}$ là $x_0 \sim \mathcal{N}(0, 1)$, chuỗi $T = 2$ với $\beta_1 = \beta_2 = \frac{1}{2}$ ($\alpha_1^2 = \frac{1}{2}, \alpha_2^2 = \frac{1}{4}$), bộ dự đoán kỳ vọng hậu nghiệm tối ưu và phương sai ngược $\nu_k = \beta_k$:

<!--en:003b251a-->
- **Chính xác tuyệt đối chỉ sau hai bước:** Ngay cả với bước nhảy lớn $\beta_k = 0.5$, tổng ba số hạng vẫn bằng đúng entropy vi phân $\frac{1}{2}\log(2\pi e) \approx 1.419$ nat của $\mathcal{N}(0, 1)$.

<!--en:1442141e-->
- **Vì sao $\nu_2 = \beta_2 = \frac{1}{2}$ tốt hơn $\nu_2 = \tilde\beta_2 = \frac{1}{3}$ ở đây:** Hậu nghiệm thuận $q(x_1 \mid x_2, x_0)$ biết trước $x_0$ (nên phương sai có điều kiện chỉ là $\tilde\beta_2 = \frac{1}{3}$), trong khi bước ngược $p_{\boldsymbol\theta}(x_1 \mid x_2)$ *không* biết $x_0$ – đặt $\nu_2 = \tilde\beta_2$ sẽ ước lượng thấp phương sai ngược thực tế và làm cận phình lên $1.466$ nat.

<!--en:58db2a50-->
::: {.slide title="Từ phân kỳ KL Gauss tới hồi quy trọng số log-SNR"}

<!--en:30ed93cd-->
[Suy ra tích phân ELBO thời gian liên tục]{.kicker}

<!--en:16fe3620-->
- **Trọng số ELBO bằng một nửa mức giảm log-SNR:** Với $\nu_k = \tilde\beta_k$, trọng số KL Gauss ở mỗi bước rút gọn thành $\frac{1}{2}(e^{\lambda_{k-1} - \lambda_k} - 1) \approx \frac{1}{2}(\lambda_{k-1} - \lambda_k)$.

<!--en:aceb3a82-->
- **Giới hạn thời gian liên tục ($T \to \infty$, Kingma và cộng sự, 2021):** Tổng Riemann theo $\Delta\lambda_k$ hội tụ về tích phân bất biến theo lịch nhiễu với hàm trọng số phẳng $w(\lambda) \equiv 1$.

<!--en:141494df-->
::: {.slide title="Khảo sát trọng số ELBO rời rạc dọc theo chuỗi VP"}

<!--en:40785f49-->
[Vì sao DDPM lược bỏ trọng số biến phân]{.kicker}

<!--en:f730876f-->
Tính trọng số ELBO rời rạc $\omega_k$ cho $\nu_k = \beta_k$ và $\nu_k = \tilde\beta_k$ đặt cạnh $\frac{1}{2}(\lambda_{k-1} - \lambda_k)$ trên chuỗi VP $T = 1{,}000$ cho thấy sự lệch cực mạnh về phía $k \to 0$:

<!--en:03fe670d-->
- **Đỉnh trọng số khổng lồ sát dữ liệu sạch ($k \le 10$):** Vì $\sigma_k^2$ xuất phát sát không, log-SNR tụt $\approx 0.78$ ở $k = 2$ và $\approx 0.16$ ở $k = 10$, so với chỉ khoảng $0.01$–$0.02$ khi $k \ge 100$.

<!--en:a030dcb4-->
- **Vì sao $L_{\textrm{simple}}$ đặt mọi trọng số bằng $1$:** ELBO thực dồn khoảng một phần năm tổng trọng số vào 20 bước đầu tiên trong 1000 bước ($k \le 20$) – gấp khoảng mười lần tỷ phần khi đánh trọng số đều – dù các bước này chỉ là nhiễu điểm ảnh siêu nhỏ khó nhận biết bằng mắt; trọng số đều tập trung năng lực mạng vào các mức nhiễu trung gian nơi hình thành cấu trúc toàn cục của ảnh.

<!--en:6a08f491-->
::: {.slide title="Độ hợp lý dòng chính xác so với ELBO liên tục"}

<!--en:4dcc0c27-->
[Đo mật độ học được so với mốc chuẩn 2.47 nat]{.kicker}

<!--en:11f9d680-->
Dọc theo mọi quỹ đạo của ODE dòng xác suất $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$, log-mật độ tiến hóa theo công thức đổi biến tức thời $d\log p_t(\mathbf{x}_t)/dt = -\nabla \cdot \mathbf{u}_t(\mathbf{x}_t)$:

<!--en:c6e4ee17-->
**Cách hợp lý cực đại trong phạm vi $0.005$ nat:** Tích phân `pf_nll` bằng RK4 với 100 bước và ước lượng ELBO liên tục phân tầng `bound` đều xác nhận mạng MLP đã huấn luyện khớp với trường hỗn hợp giải tích chính xác trong khoảng **$0.002$–$0.005$ nat**.

<!--en:7bfce0e4-->
::: {.slide title="Nút thắt năng lực mạng: trọng số ELBO so với mất mát đơn giản"}

<!--en:5809455f-->
[Khi nào trọng số mất mát tạo ra khác biệt?]{.kicker}

<!--en:7c226828-->
Khi dư năng lực biểu diễn (`width = 256`), mọi trọng số dương đều vươn tới nghiệm lý tưởng. Khi năng lực bị thắt chặt (`width = 32`), hàm trọng số quyết định nơi phải gánh sai số xấp xỉ:

<!--en:eeed3623-->
- **Tại `width = 32`, mỗi trọng số thắng trên chính mục tiêu của nó:** Phân phối đều theo $\lambda$ (`bound`) đạt ELBO thấp hơn $0.01$–$0.02$ nat vì đặt $>35\%$ mẫu huấn luyện ở miền $\lambda > 2$ (dữ liệu gần sạch).

<!--en:f59480e4-->
- **Mất mát đơn giản thắng về độ hợp lý dòng và mẫu sinh:** Phân phối đều theo $t$ (`simple`) đặt $90\%$ mẫu vào miền vận chuyển nhiều nhiễu ($\lambda < 2$), cho độ hợp lý ODE chính xác tốt hơn (`flow - exact`) và ít mẫu lạc hơn ($1.6\%$ so với $2.2\%$).

<!--en:5a8d2c84-->
::: {.slide title="Hợp nhất mọi hàm mục tiêu qua trọng số log-SNR w(λ)"}

<!--en:1ce34103-->
[Dạng tích phân chính tắc (Kingma và Gao, 2023)]{.kicker}

<!--en:8b74b111-->
- **ELBO liên tục ($w(\lambda) = 1$):** Phẳng trên mọi thang đo; huấn luyện trực tiếp cận độ hợp lý trên dữ liệu sạch.

<!--en:153bde80-->
- **Khớp dòng và dự đoán $\mathbf{v}$ lịch cosin ($w(\lambda) = e^{-\lambda/2}$):** Giảm đơn điệu; tương đương một ELBO trên dữ liệu được tăng cường nhiễu.

<!--en:e22abeaf-->
- **DDPM đơn giản, nhiễu đường thẳng và EDM:** Dạng gò hình chuông tập trung vào cấu trúc thị giác ở miền SNR trung bình (không phải cận độ hợp lý).

<!--en:cbff5474-->
::: {.slide title="Kiểm chứng sự đồng nhất giữa khớp dòng và dự đoán v"}

<!--en:ab304e64-->
[Kiểm tra w(λ) bằng vi phân tự động]{.kicker}

<!--en:7aeff404-->
Tính số $w(\lambda) = 2\,c(t)\,|dt/d\lambda|$ bằng vi phân tự động chế độ thuận xác nhận rằng hồi quy vận tốc trên đường đi tuyến tính và dự đoán $\mathbf{v}$ trên đường đi cosin chia sẻ cùng hàm trọng số $e^{-\lambda/2}$:

<!--en:53294845-->
::: {.slide title="Vì sao hàm trọng số đơn điệu là cận độ hợp lý"}

<!--en:207e7df2-->
[Diễn giải dữ liệu tăng cường nhiễu và lấy mẫu thời gian]{.kicker}

<!--en:676be692-->
- **Cơ sở hàm bậc thang:** Trọng số bậc thang $w_\mu(\lambda) = \mathbf{1}\{\lambda \le \mu\}$ là ELBO liên tục chính xác cho dữ liệu đã làm nhiễu trước tới mức log-SNR bằng $\mu$.

<!--en:848fb639-->
- **$w(\lambda)$ giảm đơn điệu = hỗn hợp các cận (Kingma và Gao, 2023):** Mọi hàm có $w'(\lambda) \le 0$ đều phân tích được thành $\int w_\mu(\lambda)\,(-w'(\mu))\,d\mu$ – tức trung bình các ELBO trên dữ liệu tăng cường nhiễu.

<!--en:5db3897b-->
- **Lấy mẫu thời gian $p(t)$ đóng vai trò nhân tử:** Lấy mẫu $\operatorname{logit}(t) \sim \mathcal{N}(m, s^2)$ tương đương nhân $w(\lambda)$ với một đường hình chuông theo $\lambda$ có tâm tại $\lambda = -2m$ (trên đường đi tuyến tính $\lambda = -2\operatorname{logit} t$).

<!--en:363d7217-->
::: {.slide title="Không gian thiết kế EDM và tiền điều kiện mạng"}

<!--en:f0925f8f-->
[Đầu vào, kết nối tắt và mục tiêu có phương sai đơn vị]{.kicker}

<!--en:33213342-->
- **Chuẩn hóa phương sai đơn vị chính xác (Karras và cộng sự, 2022):** Với $n = \sqrt{\bar\sigma^2 + \sigma_{\mathrm{data}}^2}$, đặt $c_{\mathrm{in}} = 1/n$, $c_{\mathrm{skip}} = \sigma_{\mathrm{data}}^2/n^2$ và $c_{\mathrm{out}} = \bar\sigma\sigma_{\mathrm{data}}/n$ giúp chuẩn hóa cả đầu vào mạng lẫn mục tiêu huấn luyện về phương sai đơn vị trên toàn dải $\bar\sigma \in [0.002, 80]$.

<!--en:b8dce2d1-->
- **Nội suy mục tiêu thích ứng:** Chuyển trơn đầu ra của $F_{\boldsymbol\theta}$ từ dự đoán dữ liệu sạch $\mathbf{x}_0/\sigma_{\mathrm{data}}$ khi nhiễu cao sang dự đoán $-\boldsymbol\epsilon$ khi nhiễu thấp.

<!--en:854aede5-->
::: {.slide title="Lập trình tiền điều kiện EDM và hàm mất mát log-chuẩn"}

<!--en:2b9c6183-->
[Bọc mọi đường đi trong hệ tọa độ phương sai đơn vị]{.kicker}

<!--en:457d9dc1-->
Trong tọa độ đường đi $\mathbf{x} = \alpha\mathbf{x}_0 + \sigma\boldsymbol\epsilon$, mẫu số chuẩn hóa $n = \sqrt{\sigma^2 + (\alpha\sigma_{\mathrm{data}})^2}$ luôn dương ngặt ngay cả khi $\alpha_1 = 0$:

<!--en:4914589b-->
::: {.slide title="Lập trình tiền điều kiện EDM và hàm mất mát log-chuẩn (tiếp)"}

<!--en:2b9c6183-2-->
[Bọc mọi đường đi trong hệ tọa độ phương sai đơn vị]{.kicker}

<!--en:c0bc0f44-->
`edm_loss` lấy mẫu các mức nhiễu log-chuẩn $\bar\sigma$ và đánh trọng số mỗi sai số bình phương theo $1/c_{\mathrm{out}}^2$:

<!--en:10fe255f-->
::: {.slide title="Vì sao nhiễu trắng hoạt động như bộ lọc thông thấp không gian" layout="tight"}

<!--en:3d6f8902-->
[Phổ năng lượng Fourier của ảnh tự nhiên]{.kicker}

<!--en:b01a6590-->
Dưới phép biến đổi Fourier 2D trực chuẩn (`fft2`), nhiễu Gauss đẳng hướng $\sigma\boldsymbol\epsilon$ có năng lượng kỳ vọng phẳng $\sigma^2$ ở mọi tần số không gian $k$, trong khi ảnh tự nhiên và ảnh trang phục suy giảm dốc theo luật lũy thừa:

<!--en:c71aef0c-->
- **Suy giảm phổ ba bậc độ lớn:** Từ $k = 1$ đến $14$ chu kỳ trên mỗi ảnh Fashion-MNIST, năng lượng tín hiệu giảm $1{,}000\times$.

<!--en:fb35c2a7-->
- **Ngưỡng cắt SNR phụ thuộc tần số:**
  - Tại $\sigma = 1.0$, nhiễu chôn vùi mọi tần số $k \ge 4$ chu kỳ/ảnh (chỉ còn phom dáng thô toàn cục).
  - Tại $\sigma = 0.3$, các tần số $k \ge 9$ chu kỳ/ảnh bị che khuất.
  - Tại $\sigma = 0.1$, tín hiệu lấn át nhiễu trên toàn bộ $14$ vành tần số.

<!--en:3cfe02bc-->
::: {.slide title="Co giãn theo độ phân giải và rò rỉ tín hiệu cuối lịch nhiễu"}

<!--en:ed51feab-->
[Dịch log-SNR đi 2 log r ở độ phân giải cao hơn]{.kicker}

<!--en:a53030b6-->
Vì các điểm ảnh lân cận tương quan mạnh với nhau, việc tăng độ phân giải ảnh từ $H \times W$ lên $(rH) \times (rW)$ làm thay đổi căn bản mức SNR hiệu dụng của cấu trúc không gian thô:

<!--en:d9fba5dd-->
- **Tăng cường SNR nhờ lấy trung bình khối ($r^2\times$):** Lấy trung bình một khối điểm ảnh $r \times r$ giữ nguyên tín hiệu thô trong khi chia phương sai nhiễu độc lập trên từng điểm ảnh cho $r^2$ – đẩy log-SNR của cấu trúc thô tăng thêm $+2\log r$.

<!--en:ef44c4c5-->
- **Dịch lịch nhiễu theo độ phân giải (Hoogeboom và cộng sự, 2023):** Để cấu trúc thô hình thành tại cùng thời điểm $t$, hãy dịch lịch xuống theo $\lambda_t^{(r)} = \lambda_t^{(1)} - 2\log r$ (ví dụ $-\log 16 \approx -2.77$ khi cạnh ảnh tăng $4\times$).

<!--en:8f952d7a-->
- **Rò rỉ độ sáng ở điểm cuối (Lin và cộng sự, 2024):** Dừng lịch nhiễu ở $\lambda_1 = -5$ trên lưới $64 \times 64$ để lại mức $\mathrm{SNR} = 4096\,e^{-5} \approx 28$ cho trung bình kênh, khiến quá trình lấy mẫu khởi phát từ nhiễu có kỳ vọng bằng 0 mất khả năng sinh ảnh rất tối hoặc rất sáng.

<!--en:9f4ddae2-->
::: {.slide title="Nghiên cứu cắt bỏ từng nhân tố có kiểm soát trên Fashion-MNIST"}

<!--en:f0fca970-->
[Kiểm tra phân phối thời gian, biến mục tiêu và lưới lấy mẫu]{.kicker}

<!--en:cf2c37dc-->
Xuất phát từ công thức cơ sở (vận tốc đường đi tuyến tính, $t \sim U(0, 1)$, U-Net 64 kênh, $5{,}000$ lần cập nhật), ta thay đổi từng trục thiết kế một ở mỗi hàng trên 2–4 hạt giống huấn luyện và đo FD Heun 5000 mẫu trên cả lưới EDM ($\rho = 7$) lẫn lưới tuyến tính:

<!--en:380353a1-->
::: {.slide title="Chẩn đoán sự thiếu hụt mẫu nhiễu thấp của phân phối logit-chuẩn"}

<!--en:eff9785e-->
[Vì sao thời gian logit-chuẩn đặt tâm ở giữa làm hại ảnh trang phục 28×28]{.kicker}

<!--en:63d18fa7-->
Vì sao đặt tâm thời gian huấn luyện logit-chuẩn tại $m = 0$ ($t = 0.5$) làm FD xấu đi từ $+0.5$ đến $+1.3$, trong khi dịch tâm về $m = -0.5$ ($t \approx 0.38$) hoặc mức $m = -1.2$ ($t \approx 0.23$) của EDM lại khôi phục chất lượng hàng đầu?

<!--en:72f1b51a-->
- **Bỏ đói miền chi tiết tinh ($t \le 0.03$):** Phân phối logit-chuẩn chuẩn tắc ($m = 0, s = 1$) chỉ phân bổ $< 1/3000$ số mẫu huấn luyện xuống dưới $t = 0.03$ (so với $3\%$ khi lấy $t$ đều), làm mất mát vận tốc kiểm tra tại $t = 0.01$ vọt từ **$430$ lên $690$**.

<!--en:9bc31ffb-->
- **Sự phụ thuộc vào độ phân giải:** Các mô hình tiềm ẩn ảnh lớn $512^2$ cần $m = 0$ vì độ phân giải cao đã nâng SNR cấu trúc thô lên; ngược lại ảnh nhỏ $28 \times 28$ hình thành cấu trúc ở vùng ít nhiễu hơn ($m < 0$).

<!--en:2d7a029d-->
::: {.slide title="Chọn công thức khuếch tán: ba quy tắc thiết kế"}

<!--en:3feb0d15-->
[Tổng hợp các phát hiện lý thuyết và thực nghiệm]{.kicker}

<!--en:f0b78cbc-->
Khi cấu hình một mô hình khuếch tán hoặc khớp dòng cho miền dữ liệu hay độ phân giải mới, ba quy tắc sau chi phối không gian thiết kế:

<!--en:4a5788e4-->
1. **Chọn biến mục tiêu có điều kiện tốt trên đường đi chạm tới nhiễu thuần túy ($\alpha_1 = 0$):** Dự đoán vận tốc trên đường đi tuyến tính, dự đoán $\mathbf{v}$ trên đường đi cosin và tiền điều kiện EDM đều giữ thang ổn định ở cả hai đầu $[0, 1]$, tránh được cả sự bùng nổ khi chia cho $\alpha_1 \to 0$ lẫn hiện tượng rò rỉ độ sáng ($\lambda_1 > -\infty$).

<!--en:eec46856-->
2. **Đặt mức nhiễu huấn luyện vào nơi hình thành cấu trúc không gian:** Ảnh nhỏ $28 \times 28$ cần $t$ đều hoặc logit-chuẩn dịch về phía nhiễu thấp ($m < 0$); khi độ phân giải cạnh tăng $r$ lần, hãy dịch lịch log-SNR xuống $2\log r$.

<!--en:53295774-->
3. **Chọn hàm trọng số mất mát $w(\lambda)$ vì mẫu sinh chứ không vì cận biến phân:** Hàm phẳng $w(\lambda) \equiv 1$ (`bound`) tối ưu cận độ hợp lý; những hàm trọng số chiết khấu log-SNR cao như $w(\lambda) = e^{-\lambda/2}$ (khớp dòng hoặc dự đoán $\mathbf{v}$) mới mang lại mẫu sinh đẹp trên thực tế (Kingma và Gao, 2023). Trên hỗn hợp hai chiều, trọng số cận biến phân thậm chí không đem lại độ hợp lý dòng tốt nhất cho mạng nhỏ.

<!--en:6cb6e02d-->
::: {.slide title="Kiểm tra khái niệm: tách số hạng ELBO, trọng số và độ phân giải"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:d4ef7bc2-->
Kiểm tra mức độ nắm vững cận độ hợp lý và không gian thiết kế khuếch tán:

<!--en:235bd789-->
1. **Vì sao $L_0$ có thể âm trong không gian liên tục:** Với dữ liệu 2D ($d = 2$) ở tỷ số nhiễu tối thiểu $e^{-\lambda_{\max}} = \sigma_{\min}^2/\alpha_{\min}^2 = 10^{-4}$ có sai số nhiễu bất khả quy $\mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\|^2 \approx 2$, số hạng tái tạo $L_0 = \frac{d}{2}\log(2\pi e^{-\lambda_{\max}}) + \frac{1}{2}\mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\|^2$ bằng bao nhiêu?

<!--en:dae5616d-->
2. **Nhận diện cận độ hợp lý hợp lệ:** Trên đường đi tuyến tính với $t \sim U(0, 1)$, mất mát nhiễu có $w(\lambda) \propto \operatorname{sech}^2(\lambda/4)$ còn mất mát vận tốc có $w(\lambda) \propto e^{-\lambda/2}$. Hàm nào là cận độ hợp lý hợp lệ trên dữ liệu tăng cường nhiễu, và vì sao?

<!--en:557b98b6-->
**Đáp án:**

<!--en:f58a381b-->
1. $L_0 = \log(2\pi \times 10^{-4}) + \frac{1}{2}(2) \approx -7.37 + 1.00 = \mathbf{-6.37\text{ nats}}$ (một số hạng log-mật độ vi phân). Khi cộng với tích phân log-SNR đo được ($\approx +8.75$ nat; tại mức $e^{-\lambda_{\max}} \approx 1.1 \times 10^{-4}$ thực tế của ô mã thì tổng hai đầu mút khoảng $\approx -6.3$ nat), tổng cận thu được bằng $\approx \mathbf{+2.47\text{ nats}}$.

<!--en:cf754d6a-->
2. **Mất mát vận tốc ($w(\lambda) \propto e^{-\lambda/2}$):** Vì $e^{-\lambda/2}$ **giảm đơn điệu** theo $\lambda$, nó là tổ hợp dương của các ELBO bậc thang trên dữ liệu tăng cường nhiễu; ngược lại $\operatorname{sech}^2(\lambda/4)$ có đỉnh tại $\lambda = 0$.

<!--en:bddada72-->
::: {.slide title="Kiểm tra khái niệm: tách số hạng ELBO, trọng số và độ phân giải (tiếp)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:052be68a-->
3. **Dịch lịch nhiễu khi đổi độ phân giải:** Nếu một lịch log-SNR $\lambda_t$ được căn chỉnh cho ảnh $28 \times 28$, ta phải dịch $\lambda_t$ bao nhiêu đơn vị log-SNR khi chuyển sang ảnh $56 \times 56$ và ảnh $112 \times 112$?

<!--en:23db34b8-->
**Đáp án:**

<!--en:d4c14d15-->
3. Dịch xuống một lượng $\log(r^2) = 2\log r$: với ảnh $56 \times 56$ ($r = 2$), dịch đi **$-\log 4 \approx -1.39$**; với ảnh $112 \times 112$ ($r = 4$), dịch đi **$-\log 16 \approx -2.77$**.

<!--en:47e475e6-->
::: {.slide title="Tóm tắt: độ hợp lý, trọng số và không gian thiết kế"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:62f50a9a-->
| Trục thiết kế | Biểu thức toán học | Kết quả lý thuyết / thực nghiệm chính | Quy tắc thiết kế thực hành |

<!--en:b8b5e132-->
| **ELBO rời rạc và liên tục** | $\frac{1}{2}\int_{\lambda_{\min}}^{\lambda_{\max}} \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}\|^2\,d\lambda + L_T + L_0$ | Trọng số mỗi bước là $\frac{1}{2}(\lambda_{k-1} - \lambda_k)$; $w(\lambda) \equiv 1$ | Bám sát NLL chính xác trong khoảng $0.005$ nat trên hỗn hợp 2D |

<!--en:2d53b279-->
| **NLL qua ODE dòng xác suất** | $\log p_1(\mathbf{x}_1) + \int_{t_{\min}}^1 \nabla \cdot \mathbf{u}_t(\mathbf{x}_t)\,dt$ | Log-mật độ chính xác qua vết Jacobi ($\text{RK4}$) | Dùng ước lượng vết Hutchinson $\mathbf{r}^\top(\nabla\mathbf{u}_t)\mathbf{r}$ khi số chiều $d$ cao |

<!--en:51878abe-->
| **Trọng số chính tắc $w(\lambda)$** | $w(\lambda) = 2\,c(t)\,p(t)\,|dt/d\lambda|$ | Khớp dòng và dự đoán $\mathbf{v}$ lịch cosin cùng có $w(\lambda) \propto e^{-\lambda/2}$ | Hàm $w(\lambda)$ giảm đơn điệu ưu tiên chỉ số FD thị giác của mẫu |

<!--en:77c44d3d-->
| **Tiền điều kiện EDM** | $c_{\mathrm{skip}}\bar{\mathbf{x}} + c_{\mathrm{out}}F_{\boldsymbol\theta}(c_{\mathrm{in}}\bar{\mathbf{x}}; \bar\sigma)$ | Chuẩn hóa phương sai đầu vào và mục tiêu về $1$ trên toàn dải $\bar\sigma$ | Đo RMS dữ liệu $\sigma_{\mathrm{data}}$ ($0.83$ trên Fashion-MNIST) |

<!--en:4771741c-->
| **Dịch lịch theo độ phân giải** | $\lambda_t^{(r)} = \lambda_t^{(1)} - 2\log r$ | Gộp trung bình $r \times r$ nâng SNR cấu trúc thô lên $r^2$ lần | Dịch mức nhiễu huấn luyện lên cao hơn khi độ phân giải tăng |
