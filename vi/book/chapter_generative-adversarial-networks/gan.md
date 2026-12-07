<!--en:4c69064d-->
# Mạng đối kháng sinh

<!--en:46798c9f-->
:citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` giới thiệu *mạng đối kháng sinh* (GAN) bằng cách ghép một bộ sinh với một bộ phân loại nhị phân, gọi là *bộ phân biệt* hay *bộ phê bình*, học cách phân biệt dữ liệu thật với các mẫu sinh ra, tương tự bộ phân loại miền dùng để hiệu chỉnh dịch chuyển hiệp biến trong :numref:`subsec_covariate-shift-correction`.

<!--en:7c902b45-->
Hai câu hỏi nền tảng lập tức nảy sinh:

<!--en:fcc1f072-->
1. Nếu bộ sinh đánh lừa được bộ phân biệt, liệu nó có thực sự học được cách khớp phân phối dữ liệu $p$ hay chưa?

<!--en:7f3a4c87-->
2. Khi bộ phân biệt dễ dàng tách biệt mẫu sinh khỏi dữ liệu thật, liệu gradient của nó còn dẫn dắt được bộ sinh tiến về $p$ hay không?

<!--en:e455afc8-->
Vì bộ phân biệt tối ưu ứng với một bộ sinh cố định có thể rút ra ở dạng đóng, ta giải đáp được cả hai câu hỏi bằng giải tích. Sau đó, ta kiểm chứng phân tích này trên bài toán Gauss 2D nơi mật độ chính xác và phân kỳ KL đều tính được ở dạng đóng, rồi cuối cùng huấn luyện một bộ sinh perceptron đa tầng trên ảnh Fashion-MNIST.

<!--en:6d75088a-->
## Từ hàm hợp lý đến so sánh hai mẫu

<!--en:de1afe1e-->
### Bộ sinh ẩn

<!--en:b2409eaa-->
Ước lượng hợp lý cực đại đòi hỏi tính mật độ log $\log p_\theta(x)$ của mô hình tại từng quan sát. Ngược lại, các bộ sinh trong chương này là *bộ sinh ẩn*: chúng lấy mẫu một vector tiềm ẩn $z \sim \mathcal{N}(0, I_{d_z})$ rồi truyền qua một mạng tất định $x' = G(z)$. Khi số chiều tiềm ẩn $d_z$ nhỏ hơn số chiều dữ liệu $d_x$, các mẫu sinh nằm trên một đa tạp chiều thấp và không có hàm mật độ đối với độ đo Lebesgue trên $\mathbb{R}^{d_x}$. Ngay cả khi $d_z = d_x$, việc tính mật độ cảm sinh bằng công thức đổi biến vẫn đòi hỏi $G$ khả nghịch và có định thức ma trận Jacobi dễ tính toán.

<!--en:0b2e14b3-->
Hơn nữa, log hợp lý cao trên tập kiểm tra không bảo đảm mẫu sinh ra trông chân thực :cite:`Theis.Oord.Bethge.2016`. Hãy xét hỗn hợp giữa phân phối dữ liệu thật với nhiễu đều hoặc nhiễu Gauss:

<!--en:f4b7aae5-->
Vì $\tilde p(x) \geq 0.01\, p_{\textrm{data}}(x)$ tại mọi điểm, kỳ vọng log hợp lý của nó chỉ thấp hơn phân phối dữ liệu thật tối đa $\log 100 \approx 4.6$ nat – một chênh lệch không đáng kể đối với dữ liệu ảnh vốn có log hợp lý trải rộng hàng nghìn nat. Thế nhưng 99% số mẫu rút ra từ $\tilde p$ lại là nhiễu thuần túy. Do đó, đánh giá một bộ sinh mẫu đòi hỏi phải kiểm tra trực tiếp các mẫu mà nó tạo ra.

<!--en:26916f90-->
### Phân biệt mẫu thật với mẫu sinh

<!--en:3fda64e0-->
Một *kiểm định hai mẫu* kiểm tra xem hai tập mẫu có cùng xuất phát từ một phân phối hay không, và cách tự nhiên để lập trình kiểm định này là huấn luyện một bộ phân loại nhị phân nhằm tách hai tập đó. GAN dùng chính bộ phân loại này để cung cấp gradient cho bộ sinh. Gọi $y \sim \textrm{Bernoulli}(\tfrac12)$ là nhãn nguồn cân bằng: nếu $y = 1$, ta rút $x \sim p$ từ phân phối dữ liệu; nếu $y = 0$, ta rút $x \sim q$ từ phân phối của bộ sinh. Phân phối biên của $x$ là hỗn hợp cân bằng $m = (p + q)/2$.

<!--en:42b4cb5e-->
*Bộ phê bình* (hay *bộ phân biệt*) là hàm $D: \mathcal{X} \to \mathbb{R}$ xuất ra một *logit độ thật*, sao cho $\sigma(D(x)) = 1/(1 + e^{-D(x)})$ ước lượng xác suất hậu nghiệm $P(y = 1 \mid x)$. Theo :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014`, mã nguồn của ta dùng `net_D` và `update_D` cho mạng phân biệt, đồng thời văn bản cũng dùng thuật ngữ *bộ phê bình* để bao quát cả các mạng chấm điểm phi xác suất ở phần sau của chương. (Lưu ý rằng bộ phê bình trong GAN khác với bộ phê bình hàm giá trị của phương pháp học tăng cường actor-critic trong :numref:`sec_actorcritic`.)

<!--en:ccf16978-->
Như minh họa ở :numref:`fig_gan`, quá trình huấn luyện luân phiên giữa hai mạng: bộ phân biệt được cập nhật để tách các minibatch thật khỏi các minibatch sinh, còn bộ sinh được cập nhật nhờ gradient lan truyền ngược qua bộ phân biệt nhằm khiến mẫu sinh khó bị phân loại là giả hơn.

<!--en:42fe6a92-->
![Huấn luyện đối kháng. Bộ sinh $G$ ánh xạ các mẫu tiềm ẩn $z$ thành mẫu sinh, còn bộ phê bình $D$ chấm điểm cả mẫu sinh lẫn mẫu thật. Bộ phê bình cực đại hóa điểm số trên dữ liệu thật và cực tiểu hóa điểm số trên mẫu sinh, trong khi bộ sinh dùng gradient truyền qua $D$ để làm hai phân phối trở nên không thể phân biệt.](../img/mdl-gan-architecture.svg)

<!--en:625509f0-->
## Hàm mục tiêu mất mát log

<!--en:67148fec-->
Huấn luyện bộ phân biệt bằng entropy chéo nhị phân (mất mát log) trên các mẫu thật và mẫu sinh cân bằng dẫn tới hàm giá trị minimax của :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014`:

<!--en:2afd792c-->
Bộ phân biệt cực đại hóa $V(D)$, trong khi bộ sinh chỉ tác động lên số hạng thứ hai và tìm cách cực tiểu hóa $V(D)$, dẫn đến bài toán minimax $\min_G \max_D V(D)$.

<!--en:dbfd9dad-->
### Bộ phê bình tối ưu

<!--en:313ef184-->
Với phân phối bộ sinh $q$ cố định, bài toán cực đại hóa :eqref:`eq_gan_V` tách độc lập theo từng điểm $x$. Tại mỗi điểm $x$, biểu thức dưới dấu tích phân là $p(x) \log \sigma(D(x)) + q(x) \log \sigma(-D(x))$. Đặt $u = \sigma(D(x)) \in (0, 1)$, cực đại hóa hàm lõm ngặt $p \log u + q \log(1-u)$ thông qua điều kiện bậc nhất $p/u = q/(1-u)$ cho nghiệm tối ưu duy nhất:

<!--en:528a3953-->
Như vậy, bộ phân biệt tối ưu xuất ra xác suất hậu nghiệm Bayes $P(y = 1 \mid x)$, còn logit $D^\star(x)$ của nó bằng *log tỷ số mật độ* $\lambda(x) = \log \rho(x)$, với $\rho(x) = p(x)/q(x)$. Dù $q(x)$ không có biểu thức mật độ dạng đóng, bài toán phân loại nhị phân vẫn ước lượng trực tiếp $\log(p/q)$ từ các mẫu. Hơn nữa, hàm mục tiêu mất mát log cố định duy nhất hằng số cộng của $D^\star$: dịch $D^\star$ đi bất kỳ hằng số khác không $b$ nào cũng làm giảm ngặt $V$ (Bài tập :exref:`ex_gan-log-loss-game-identifies`), nên $D^\star(x) > 0$ tại đúng những nơi $p(x) > q(x)$.

<!--en:92e3c159-->
Chẳng hạn, với hai phân phối Gauss có phương sai đơn vị $p = \mathcal{N}(0, 1)$ và $q = \mathcal{N}(\mu, 1)$, logit tối ưu là hàm affine theo $x$:

<!--en:607579a0-->
hàm này đổi dấu tại trung điểm $\mu/2$. Khi $p$ và $q$ có ma trận hiệp phương sai khác nhau, $\lambda(x)$ là hàm bậc hai theo $x$ nên đòi hỏi bộ phân biệt phi tuyến.

<!--en:96d3c188-->
### Liên hệ với phân kỳ Jensen–Shannon

<!--en:26a94c3f-->
Thay bộ phân biệt tối ưu $\sigma(D^\star) = p/(2m)$ và $\sigma(-D^\star) = q/(2m)$ ngược vào :eqref:`eq_gan_V` cho thấy đại lượng mà bộ sinh thực sự cực tiểu hóa khi đối đầu với bộ phân biệt tối ưu:

<!--en:0513edb9-->
Dùng định nghĩa phân kỳ Jensen–Shannon là $\mathrm{JS}(p, q) = \tfrac12 D_{\textrm{KL}}(p \,\|\, m) + \tfrac12 D_{\textrm{KL}}(q \,\|\, m)$, ta thu được:

<!--en:071e6583-->
Vì $\mathrm{JS}(p, q) \geq 0$ và dấu bằng xảy ra khi và chỉ khi $q = p$, việc cực tiểu hóa $\max_D V(D)$ khôi phục duy nhất phân phối dữ liệu $q = p$ tại cực tiểu toàn cục $-2\log 2$ (nơi $D^\star(x) = 0$ ở khắp mọi điểm và bộ phân biệt chỉ còn đoán ngẫu nhiên).

<!--en:48d04427-->
Khai triển $D_{\textrm{KL}}(p \,\|\, m)$ và $D_{\textrm{KL}}(q \,\|\, m)$ theo entropy vi phân mang lại cách diễn giải theo lý thuyết thông tin:

<!--en:6ddd18a6-->
Nói cách khác, $\mathrm{JS}(p, q)$ đúng bằng thông tin tương hỗ $I(x; y)$ giữa mẫu $x \sim m$ và nhãn nguồn nhị phân $y$ của nó. Vì một nhãn nhị phân mang tối đa $\log 2$ nat thông tin nên $0 \leq \mathrm{JS}(p, q) \leq \log 2$, và đạt ngưỡng trần $\log 2$ bất cứ khi nào $p$ và $q$ có miền giá rời nhau.

<!--en:fde6e151-->
### Miền giá rời nhau và triệt tiêu gradient

<!--en:ba7ee6ef-->
Do $\mathrm{JS}(p, q)$ bão hòa ở $\log 2$, hàm mục tiêu minimax trở thành hằng số mỗi khi miền giá của $p$ và $q$ không giao nhau. Chẳng hạn, nếu $p = \delta_0$ và $q_\theta = \delta_\theta$ là hai khối lượng điểm trên $\mathbb{R}$ thì $\mathrm{JS}(p, q_\theta) = \log 2$ với mọi $\theta \neq 0$, cho gradient theo $\theta$ bằng không bất kể $\theta$ tiến gần $0$ đến đâu. Ngay cả khi hai miền giá chồng lấp ở phần đuôi như với $p = \mathcal{N}(0, 1)$ và $q = \mathcal{N}(\mu, 1)$, $\mathrm{JS}(p, q)$ lần lượt bằng $0.11$, $0.34$ và $0.63$ nat tại $\mu = 1, 2, 4$, và đến $\mu = 8$ thì chỉ còn cách $\log 2 \approx 0.6931$ chưa tới $10^{-4}$. :numref:`fig_gan_js_saturation` vẽ toàn bộ đường cong này: nó trở nên phẳng từ rất lâu trước khi hai phân phối Gauss ngừng chồng lấp theo nghĩa hình thức.

<!--en:c7f727a2-->
![Phân kỳ Jensen–Shannon giữa $p = \mathcal{N}(0, 1)$ và $q = \mathcal{N}(\mu, 1)$ theo độ dịch $\mu$. Phân kỳ chạm trần $\log 2$ chỉ sau vài độ lệch chuẩn. Vượt qua ngưỡng đó đường cong gần như phẳng hoàn toàn, và một đường cong phẳng không cung cấp gradient nào cho bộ sinh.](../img/mdl-gan-js-saturation.svg)

<!--en:5a39a98c-->
Trong không gian nhiều chiều, miền giá rời nhau là quy luật phổ biến chứ không phải ngoại lệ: cả ảnh tự nhiên lẫn đầu ra của bộ sinh $G: \mathbb{R}^{d_z} \to \mathbb{R}^{d_x}$ với $d_z \ll d_x$ đều tập trung trên các đa tạp chiều thấp mà phần giao giữa chúng thường có độ đo bằng không :cite:`Arjovsky.Bottou.2017`. Khi bộ phân biệt tách biệt chúng hoàn hảo, giá trị minimax lập tức bão hòa.

<!--en:b9cd5f81-->
Cách khắc phục trực tiếp nhất là làm cho hai miền giá chồng lấp nhau. Giả sử ta cộng nhiễu Gauss độc lập có thang độ lớn $s$ vào mọi mẫu thật và mọi mẫu sinh trước khi đưa vào bộ phân biệt. Khi đó, bộ phân biệt so sánh hai mật độ đã làm trơn vốn dương ở khắp mọi nơi. Đối với hai khối lượng điểm nêu trên, chúng trở thành $\mathcal{N}(0, s^2)$ và $\mathcal{N}(\theta, s^2)$, và phân kỳ giữa chúng chính là đường cong ở :numref:`fig_gan_js_saturation` đọc tại $\mu = \theta/s$: bộ sinh vẫn nhận được gradient chừng nào $\theta$ còn nằm trong khoảng vài lần $s$. Kỹ thuật này gọi là *nhiễu thực thể* :cite:`Sonderby.Caballero.Theis.ea.2017,Arjovsky.Bottou.2017`. Đáng tiếc là khi đó bộ sinh lại khớp với dữ liệu bị làm mờ chứ không phải dữ liệu gốc, nên ta phải giảm dần $s$ về không trong quá trình huấn luyện. Ý tưởng này sẽ quay trở lại trong :numref:`sec_gan_beyond`, nơi các mẫu được làm nhiễu bởi một mô hình khuếch tán.

<!--en:5bc537ed-->
## Gradient của bộ sinh

<!--en:67d51059-->
Trong thực tế, bộ sinh thực hiện các bước cập nhật theo gradient đối với một bộ phân biệt cố định $D$ thay vì trực tiếp cực tiểu hóa $\max_D V(D)$. Hãy cùng khảo sát gradient của hàm mục tiêu bộ sinh.

<!--en:c9766b3d-->
### Trọng số bão hòa và không bão hòa

<!--en:685cac51-->
Trong công thức cực tiểu–cực đại nguyên bản, bộ sinh cực tiểu hóa $\mathbb{E}_z[\log \sigma(-D(G(z)))]$ theo tham số $\theta$ của nó. Sử dụng $\tfrac{d}{du} \log \sigma(-u) = -\sigma(u)$ và $x' = G(z)$, gradient thu được là:

<!--en:ba9fe15b-->
Mỗi mẫu sinh $x'$ được đẩy lên dọc theo $\nabla_\theta D(G(z))$, có trọng số là $\sigma(D(x'))$, tức xác suất do bộ phân biệt ước lượng rằng $x'$ là mẫu thật. Khi bộ phân biệt bác bỏ một mẫu với độ tự tin cao ($D(x') \ll 0$), trọng số $\sigma(D(x')) \approx e^{D(x')}$ này trở nên nhỏ theo hàm mũ, khiến gradient của bộ sinh *bão hòa* đúng vào lúc bộ sinh cần cải thiện nhất.

<!--en:49cba533-->
Để tránh hiện tượng bão hòa này, :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` đã huấn luyện bộ sinh nhằm cực đại hóa log xác suất để các mẫu của nó được phân loại là thật, tức cực tiểu hóa $-\mathbb{E}_z[\log \sigma(D(G(z)))]$. Vì $\tfrac{d}{du} \log \sigma(u) = \sigma(-u)$, gradient của hàm này là:

<!--en:de8bd813-->
Cả hai hàm mục tiêu đều đẩy mỗi mẫu theo cùng một hướng $\nabla_\theta D(G(z))$ và chỉ khác nhau ở trọng số vô hướng trên từng mẫu:

<!--en:4baa81b8-->
Như minh họa trong :numref:`fig_gan_weights`, trọng số *không bão hòa* $w_{\textrm{ns}}(x')$ tiến tới $1$ đối với các mẫu bị bác bỏ với độ tự tin cao ($D(x') \ll 0$), trong khi $w_{\textrm{sat}}(x')$ suy giảm theo $e^{D(x')}$ (tỷ số $w_{\textrm{ns}}/w_{\textrm{sat}} = e^{-D(x')}$, tức lớn gấp $20\times$ tại $D = -3$ và $148\times$ tại $D = -5$).

<!--en:15f976fd-->
![Trọng số gradient của bộ sinh trên từng mẫu theo hàm của logit bộ phân biệt $D(x')$ trên thang logarit. Đối với các mẫu bị bác bỏ với độ tự tin cao ($D(x') \ll 0$), trọng số bão hòa $\sigma(D)$ suy giảm theo hàm mũ, trong khi trọng số không bão hòa $\sigma(-D)$ vẫn giữ ở gần mức 1.](../img/mdl-gan-weights.svg)

<!--en:ef626eac-->
### Phân kỳ hiệu dụng của mất mát không bão hòa

<!--en:4ab44761-->
Hàm mất mát bộ sinh không bão hòa thực chất hạ theo phân kỳ nào khi bộ phân biệt được giữ tại phản hồi tối ưu $D = \lambda = \log(p/q)$? Sử dụng $\log \sigma(-D) - \log \sigma(D) = -D$, ta có thể phân tách hàm mục tiêu không bão hòa thành:

<!--en:559927d0-->
Khi $D$ được cố định tại $\lambda$, số hạng thứ nhất ở vế phải có cùng gradient theo $q$ với phân kỳ KL ngược $D_{\textrm{KL}}(q \,\|\, p) = \mathbb{E}_q[\log(q/p)]$, còn số hạng thứ hai là âm của mất mát cực tiểu–cực đại, có gradient theo định lý bao bằng gradient của $2\,\mathrm{JS}(p, q) = D_{\textrm{KL}}(p \,\|\, m) + D_{\textrm{KL}}(q \,\|\, m)$ :cite:`Arjovsky.Bottou.2017` (Bài tập :exref:`ex_gan-generator-weight-divergences`). Gộp các tích phân lại bằng $\log(q/p) - \log(q/m) = \log(m/p)$ và $p + q = 2m$ ta được:

<!--en:ea30af27-->
Như vậy, trước một bộ phê bình tối ưu, bộ sinh không bão hòa hạ theo $2\,D_{\textrm{KL}}(m \,\|\, p)$, được gọi là *phân kỳ KL ngược làm mềm* :cite:`Shannon.Poole.Mariooryad.ea.2020`, vốn có cùng điểm cực tiểu toàn cục duy nhất $q = p$.

<!--en:a3b6bde0-->
Khảo sát $2\,D_{\textrm{KL}}(m \,\|\, p)$ cho thấy tính bất đối xứng trong cách phạt các lỗi:

<!--en:97db6d1f-->
- Tại những nơi $q(x) > 0$ nhưng $p(x) = 0$ (các mẫu giả tạo nằm ngoài miền giá của dữ liệu), $m(x) > 0 = p(x)$ và $D_{\textrm{KL}}(m \,\|\, p) = \infty$, phạt rất nặng các mẫu phi thực tế.

<!--en:e6359f52-->
- Tại những nơi $p(x) > 0$ nhưng $q(x) = 0$ (các mode dữ liệu bị bỏ sót), $m(x) = p(x)/2$ và hàm dưới dấu tích phân chỉ đóng góp $p(x) \log \tfrac12$, một mức phạt hữu hạn nhỏ.

<!--en:949b2087-->
### Bỏ sót mode

<!--en:4f425e59-->
Khi bộ sinh chỉ bao phủ một tập con các mode của phân phối đa mode $p$, nó biểu hiện hiện tượng *bỏ sót mode* (hay *sụp đổ mode*). Giả sử $p$ là hỗn hợp đều của hai mode rời nhau và $q$ khớp hoàn hảo một mode trong khi bỏ qua mode còn lại. Trên mode được bao phủ, $p = q/2$, do đó $D_{\textrm{KL}}(q \,\|\, p) = \log 2 \approx 0.69$ nat, $\mathrm{JS}(p, q) \approx 0.22$ nat và $2\,D_{\textrm{KL}}(m \,\|\, p) \approx 0.26$ nat. Việc bỏ sót một nửa phân phối dữ liệu chỉ tốn khoảng một phần tư nat. Ngược lại, hợp lý cực đại cực tiểu hóa phân kỳ KL thuận $D_{\textrm{KL}}(p \,\|\, q)$, vốn bằng vô cùng bất cứ khi nào một phần nào đó của $p$ bị gán mật độ bằng không.

<!--en:4e5f79e7-->
Tệ hơn nữa, tại phản hồi tối ưu của bộ phân biệt $D^\star(x) = \log(p(x)/q(x)) = -\log 2$ trên mode được bao phủ, $D^\star$ là hằng số trên toàn bộ miền giá của $q$, nên $\nabla_\theta D^\star(G(z)) = 0$: gradient cục bộ trên mode được bao phủ triệt tiêu và không cung cấp tín hiệu nào hướng về mode còn thiếu. Ngay cả với một bộ phân biệt chưa hoàn hảo gán chẳng hạn $D = 3$ cho các mẫu sinh trên mode đã bao phủ và $D = 5$ cho các mẫu thật trên mode chưa bao phủ, mỗi mẫu sinh vẫn chỉ được đánh trọng số so với ngưỡng cố định bằng không thông qua $\sigma(-3) \approx 0.05$, và các điểm số cao hơn ở mode thật chưa được bao phủ không bao giờ đi vào bước cập nhật của bộ sinh. :numref:`sec_gan_relativistic` sẽ xem xét liệu việc so sánh trực tiếp điểm số của mẫu sinh với điểm số của mẫu thật có giúp giải quyết vấn đề này hay không.

<!--en:4fcf3ab3-->
## Kiểm chứng lý thuyết trên phân phối Gauss 2D

<!--en:708f0735-->
Để kiểm tra định lượng các dự đoán lý thuyết, trước hết ta huấn luyện một bộ sinh tuyến tính trên dữ liệu phân phối Gauss 2D, nơi $p$, $q$, $\lambda(x) = \log(p(x)/q(x))$ và $D_{\textrm{KL}}(q \,\|\, p)$ đều tính được dưới dạng đóng.

<!--en:757ab12d-->
### Quy tắc cập nhật luân phiên

<!--en:0778f2d6-->
Ta định nghĩa `update_D`, `update_G` cùng vòng lặp huấn luyện luân phiên `train_gan` một lần và lưu vào `d2l` để tái sử dụng xuyên suốt chương này. Trước tiên, `update_D` thực hiện một bước cập nhật bộ phân biệt nhằm cực đại hóa :eqref:`eq_gan_V` (tức cực tiểu hóa entropy chéo nhị phân với nhãn $1$ cho mẫu thật và nhãn $0$ cho mẫu sinh đã tách khỏi đồ thị tính toán). Chia tổng mất mát cho kích thước batch sẽ ước lượng $-V(D)$, đại lượng bằng $2\log 2 \approx 1.386$ khi $D = 0$.

<!--en:b347e687-->
Tiếp theo, `update_G` thực hiện một bước cập nhật bộ sinh nhằm cực tiểu hóa mất mát không bão hòa $-\mathbb{E}[\log \sigma(D(G(z)))]$, được lập trình dưới dạng entropy chéo nhị phân trên điểm số bộ phân biệt tính lại `net_D(net_G(Z))` với nhãn mục tiêu $1$, bằng $\log 2 \approx 0.693$ trên mỗi mẫu khi $D = 0$:

<!--en:5ae9e468-->
`train_gan` luân phiên gọi `update_D` và `step_G` qua các minibatch bằng thuật toán Adam với $\beta_1 = 0.5$ :cite:`Radford.Metz.Chintala.2015` để động lượng thích nghi nhanh với hàm mục tiêu luôn thay đổi. Hàm này cũng hỗ trợ hàm gọi lại tùy chọn theo từng epoch `on_epoch` và trung bình trượt hàm mũ `ema`.

<!--en:78d37663-->
### Bộ sinh tuyến tính với mật độ đã biết

<!--en:a6b25145-->
Ta sinh 1000 điểm huấn luyện từ $x = z A + b$ với $z \sim \mathcal{N}(0, I_2)$, sao cho phân phối dữ liệu thực là phân phối Gauss hình elip nghiêng $p = \mathcal{N}(b, A^\top A)$.

<!--en:14dd4b78-->
Bộ sinh là một tầng tuyến tính đơn $G(z) = z A_q + \mu_q$, tạo ra phân phối Gauss $q = \mathcal{N}(\mu_q, A_q^\top A_q)$. Vì log tỷ số mật độ giữa hai phân phối Gauss có ma trận hiệp phương sai khác nhau là một hàm bậc hai, bộ phân biệt sử dụng mạng MLP 3 tầng với hai tầng ẩn gồm 16 đơn vị ReLU rò rỉ (độ dốc âm $0.2$; Bài tập :exref:`ex_gan-dead-critic` khảo sát điều gì sẽ xảy ra khi dùng hàm kích hoạt bão hòa $\tanh$ để thay thế).

<!--en:fa01cc25-->
Ta huấn luyện trong 20 epoch với kích thước batch bằng 8, đặt `lr_D=0.05` và `lr_G=0.005` để bộ phân biệt bám sát phản hồi tối ưu của nó khi bộ sinh dịch chuyển.

<!--en:de4dea45-->
Bây giờ ta vẽ đồ thị mất mát theo từng epoch của bộ phê bình và bộ sinh trong `history` so với giá trị cân bằng lý thuyết của chúng ($2\log 2$ và $\log 2$), kèm theo biểu đồ phân tán của các mẫu thật (`data`) và mẫu sinh (`fake`):

<!--en:28609d7f-->
Chỉ trong vòng 10 epoch, mất mát của bộ phân biệt tăng lên tới giá trị cân bằng $2\log 2$, mất mát của bộ sinh ổn định quanh $\log 2$, và đám mây điểm sinh ra khớp với hình elip mục tiêu.

<!--en:928e95f5-->
### Định lượng độ khớp theo đơn vị nat

<!--en:246ab2e4-->
Vì $G(z) = z A_q + \mu_q$ xác định phân phối Gauss $q = \mathcal{N}(\mu_q, \Sigma_q)$ với $\Sigma_q = A_q^\top A_q$, ta có thể tính chính xác phân kỳ KL $D_{\textrm{KL}}(q \,\|\, p)$ trong không gian $d_x$ chiều :cite:`Kullback.1959`:

<!--en:8252d890-->
Mà không cần tính mật độ của $q$ lần nào, quá trình huấn luyện đối kháng vẫn giảm $D_{\textrm{KL}}(q \,\|\, p)$ từ $\sim 8$ nat lúc khởi tạo (bị chi phối bởi entropy thấp của các trọng số khởi tạo $\mathcal{N}(0, 0.02^2)$) xuống chỉ còn vài phần trăm nat.

<!--en:0cc2fdf4-->
### Kiểm chứng log tỷ số mật độ học được

<!--en:21d3aa49-->
Để kiểm tra xem bộ phân biệt sau huấn luyện có khôi phục chính xác $\lambda(x) = \log(p(x)/q(x))$ (:eqref:`eq_gan_dstar`) hay không, ta cố định một bộ sinh $q$ với $A_q = [[1, 2], [-0.5, 0.5]]$ và $\mu_q = (1.5, 1.5)$ ($D_{\textrm{KL}}(q \,\|\, p) \approx 3.4$ nat) rồi huấn luyện một bộ phân biệt mới đối với $q$ đóng băng này trong 2000 bước.

<!--en:245493a6-->
Ta tính cả logit của bộ phân biệt $D(x)$ lẫn log tỷ số mật độ chính xác $\lambda(x)$ trên 200 điểm thật và 200 điểm sinh, đồng thời báo cáo hệ số tương quan và phương sai giải thích được $R^2$.

<!--en:7e9cb07c-->
Vẽ đồ thị các logit `D_out` của bộ phê bình theo log tỷ số mật độ chính xác `lam` trên 200 mẫu thật và 200 mẫu sinh giúp trực quan hóa mức độ bám sát của $D(x)$ đối với đường đồng nhất $D = \lambda$:

<!--en:d973174d-->
Các logit học được bám rất sát log tỷ số mật độ thực ($\text{correlation} \approx 0.98$, $R^2 > 0.90$). Độ lệch chỉ xuất hiện tại các giá trị âm rất lớn của $\lambda$ (những mẫu sinh tại nơi $p(x) \approx 0$): mạng ReLU rò rỉ tuyến tính từng khúc ngoại suy tuyến tính thay vì bậc hai vào vùng đuôi phân phối, và vì $\tfrac{d}{dD}[-\log \sigma(-D)] = \sigma(D) \ll 1$ khi $D \ll 0$, hàm mất mát log hầu như không tạo thêm gradient để làm bộ phân biệt dốc hơn nữa một khi nó đã tự tin.

<!--en:80930c98-->
### Mất mát bộ sinh bão hòa và không bão hòa

<!--en:e0e9eefc-->
Để so sánh trọng số bão hòa và không bão hòa (:eqref:`eq_gan_weights`) khi bộ sinh xuất phát ở xa dữ liệu, ta dịch hệ số điều chỉnh khởi tạo của bộ sinh đi $(-6, 6)$ (cách kỳ vọng dữ liệu $\sim 8$ đơn vị, $D_{\textrm{KL}}(q \,\|\, p) \approx 345$ nat) và so sánh `update_G` với `update_G_saturating`, hàm trực tiếp cực tiểu hóa $\mathbb{E}_z[\log \sigma(-D(G(z)))]$.

<!--en:af2089e1-->
Ta chạy ba hạt giống ngẫu nhiên cho mỗi hàm mục tiêu bộ sinh từ cùng các giá trị khởi tạo và minibatch như nhau (`lr_G=0.01`, `lr_D=0.05`).

<!--en:1a31487c-->
Để thấy vì sao phân kỳ KL cuối cùng lại khác biệt rõ rệt đến vậy, ta vẽ đám mây điểm sinh `snaps` tại epoch 5 và 20 cho từng hàm mục tiêu cùng với quỹ đạo mất mát của bộ phê bình:

<!--en:f7516e01-->
Trong hai epoch đầu tiên, cả hai bộ phân biệt đều dễ dàng tách biệt các điểm sinh ở xa khỏi dữ liệu, đẩy mất mát của bộ phân biệt về gần bằng không và $D(x') \ll 0$. Vì $w_{\textrm{sat}}(x') = \sigma(D(x')) \approx 0$, bộ sinh bão hòa bị đình trệ hoàn toàn (vẫn còn cách dữ liệu $335\text{--}340$ nat sau 20 epoch). Ngược lại, trọng số không bão hòa $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$ bảo toàn gradient không gian $\nabla_\theta D(G(z))$ của bộ phân biệt, kéo bộ sinh về trùng với phân phối dữ liệu trong vòng 20 epoch ($D_{\textrm{KL}}(q \,\|\, p)$ chỉ còn vài phần trăm nat). Lưu ý rằng $w_{\textrm{ns}}$ chỉ co giãn lại $\nabla_\theta D$; nó vẫn phụ thuộc vào việc bộ phân biệt ReLU rò rỉ có độ dốc không gian khác không tại $x'$.

<!--en:712bdfff-->
## Huấn luyện GAN dùng MLP trên Fashion-MNIST

<!--en:7979783e-->
Trên dữ liệu ảnh, cả $p(x)$ lẫn $q(x)$ đều không có dạng đóng, nên ta phải theo dõi chất lượng mẫu sinh và các đường cong mất mát huấn luyện. Làm thí nghiệm đầu tiên trên ảnh, ta huấn luyện hai mạng MLP dùng ReLU rò rỉ trên 60 000 ảnh mức xám kích thước $28 \times 28$ của Fashion-MNIST (:numref:`sec_fashion_mnist`), được co giãn về đoạn $[-1, 1]$. Bộ sinh ánh xạ một vector tiềm ẩn 100 chiều qua các tầng ẩn gồm 256 và 512 đơn vị sang 784 điểm ảnh với hàm kích hoạt đầu ra $\tanh$; bộ phân biệt ánh xạ 784 điểm ảnh qua 512 và 256 đơn vị sang một logit duy nhất. Ta lưu hàm trợ giúp `make_mlp` để xây dựng các mạng MLP đơn giản ở những mục sau.

<!--en:e2039d20-->
Sử dụng `make_mlp`, ta co giãn 60 000 ảnh huấn luyện Fashion-MNIST thành các vector kích thước $784$ chiều trong đoạn $[-1, 1]$, tạo bộ nạp minibatch `image_iter`, rồi khởi tạo bộ sinh `net_G_img` (kết thúc bằng `tanh`) và bộ phân biệt `net_D_img`:

<!--en:e8df3c9c-->
Ta huấn luyện cả hai mạng với tốc độ học $2 \times 10^{-4}$ và kích thước batch 64 trong 20 epoch ($\sim 18{,}750$ bước).

<!--en:72ab68e3-->
Sau khi huấn luyện, ta lấy mẫu 30 vector tiềm ẩn từ $\mathcal{N}(0, I_{100})$, truyền chúng qua `net_G_img` và đổi kích thước đầu ra thành các ảnh cỡ $28 \times 28$ để quan sát các trang phục được sinh ra:

<!--en:d45ca2da-->
Ta cũng vẽ đồ thị mất mát theo từng epoch của bộ phê bình và bộ sinh trong `history_img` so với hai mức tham chiếu $2\log 2$ và $\log 2$:

<!--en:0132f524-->
Các ảnh sinh ra nắm bắt được hình dáng trang phục có thể nhận diện (áo sơ mi, quần dài, giày, túi xách), dù vẫn còn nhiễu hạt ở mức điểm ảnh vì mạng MLP thiếu thiên kiến quy nạp không gian của phép tích chập. Hãy để ý rằng ngay cả sau 20 epoch, mất mát của bộ phân biệt ($\sim 1.05$) vẫn nằm dưới giá trị cân bằng $2\log 2 \approx 1.39$ và mất mát của bộ sinh ($\sim 1.4$) vẫn nằm trên $\log 2 \approx 0.69$. Khác với bài toán phân phối Gauss 2D, riêng các đường cong mất mát trên ảnh không thể phân biệt giữa việc sinh mẫu chưa hoàn hảo với hiện tượng quá khớp của bộ phân biệt (Bài tập :exref:`ex_gan-finite-sample-critic`), cũng như không cho biết liệu tất cả các hạng mục trang phục có được bao phủ đồng đều hay không (Bài tập :exref:`ex_gan-class-coverage`).

<!--en:30ac03ff-->
## Tóm tắt

<!--en:89a0adac-->
Mạng đối kháng sinh huấn luyện một bộ sinh ẩn $x' = G(z)$ mà không cần hàm hợp lý tường minh bằng cách ghép cặp nó với một bộ phân biệt (hay bộ phê bình) $D$ làm nhiệm vụ tách biệt dữ liệu thật $x \sim p$ khỏi các mẫu sinh $x' \sim q$. Dưới hàm mất mát log nhị phân, logit tối ưu của bộ phân biệt khôi phục log tỷ số mật độ $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$, và hàm giá trị tối ưu rút gọn thành $\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$, trong đó $\mathrm{JS}(p, q) = I(x; y) \in [0, \log 2]$ là thông tin tương hỗ giữa một mẫu lấy từ $m = (p + q)/2$ và nhãn nguồn của nó. Khi các mẫu sinh bị bác bỏ với độ tự tin cao ($D(x') \ll 0$), trọng số bộ sinh cực tiểu–cực đại nguyên bản $w_{\textrm{sat}}(x') = \sigma(D(x'))$ triệt tiêu theo hàm mũ, trong khi mất mát bộ sinh không bão hòa $-\mathbb{E}[\log \sigma(D(G(z)))]$ duy trì trọng số xấp xỉ đơn vị $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$. Đối với bộ phân biệt tối ưu, mất mát không bão hòa hạ theo $2\,D_{\textrm{KL}}(m \,\|\, p)$, phạt nặng các mẫu nằm ngoài miền giá nhưng chỉ gán mức phạt bị chặn cho các mode bị bỏ sót.

<!--en:2294243a-->
## Bài tập

<!--en:a8f99211-->
1. **Mất mát dư và hằng số cộng.** Đặt $\eta = p / (p + q)$ và gọi $D_{\textrm{b}}(a \,\|\, u)$ là phân kỳ KL giữa hai phân phối Bernoulli có tham số $a$ và $u$.
    1. Hãy chứng minh rằng mọi bộ phê bình đều thỏa mãn $V(D^\star) - V(D) = 2\, \mathbb{E}_{m}\big[D_{\textrm{b}}(\eta \,\|\, \sigma(D))\big]$, từ đó suy ra $D^\star$ là nghiệm cực đại hóa duy nhất của :eqref:`eq_gan_V` sai khác trên các tập có độ đo $m$ bằng không.
    1. Hãy suy ra rằng $V(D^\star + b) < V(D^\star)$ với mọi hằng số $b \neq 0$.
    1. Hãy khai triển đến bậc hai theo $b$ để chứng minh

       $$V(D^\star + b) - V(D^\star) = -\frac{b^2}{2} \int \frac{p q}{p + q}\, dx + O(b^3),$$

       với hệ số thuộc đoạn $[0, \tfrac12]$. Khi $p$ và $q$ gần như rời nhau, mẫu hữu hạn xác định hằng số cộng của $D$ chặt đến mức nào?
   :exlabel:`ex_gan-log-loss-game-identifies`

<!--en:df5e90a9-->
1. **Miền giá có độ đo bằng không.**
    1. Một bộ sinh $G(z) = z v + \mu_q$ với biến tiềm ẩn 1D $z \in \mathbb{R}$ đặt các mẫu của nó trên một đường thẳng trong $\mathbb{R}^2$. Hãy chứng minh rằng $\mathrm{JS}(p, q) = \log 2$ khi so với phân phối dữ liệu Gauss 2D $p = \mathcal{N}(\mu_p, A^\top A)$ với mọi $v$ và $\mu_q$.
    1. Hãy chứng minh rằng $\mathrm{JS}(\hat p, q) = \log 2$ đối với phân phối thực nghiệm $\hat p$ của 1000 điểm huấn luyện và mọi mật độ liên tục $q$ (kể cả $q = p$).
    1. Với bộ phê bình $\kappa$-Lipschitz $D$, hãy sử dụng đối ngẫu Kantorovich–Rubinstein (:numref:`sec_mdl-optimal-transport`) để chứng minh rằng việc thay $p$ bằng $\hat p$ trong :eqref:`eq_gan_V` làm thay đổi $V(D)$ tối đa $\kappa\, W_1(\hat p, p)$. Vì sao việc giới hạn hằng số Lipschitz lại giúp quá trình huấn luyện trên các mẫu thực nghiệm mang thông tin hữu ích?
   :exlabel:`ex_gan-measure-zero-supports`

<!--en:39a88df8-->
1. [code] **Hàm kích hoạt bão hòa của bộ phê bình.** ● Hãy thay các hàm kích hoạt ReLU rò rỉ trong `make_nets` bằng các đơn vị $\tanh$ với độ rộng tầng ẩn lần lượt là 5 và 3.
    1. Hãy chạy lại nhánh không bão hòa trong :numref:`subsec_gan_saturation` với năm hạt giống ngẫu nhiên và ghi lại giá trị $D_{\textrm{KL}}(q \,\|\, p)$ cùng mất mát bộ phê bình cuối cùng.
    1. Với một lần chạy bị đình trệ, hãy kiểm tra các giá trị kích hoạt ẩn và $\|\nabla_x D(x)\|$ tại các mẫu thật và mẫu sinh. Vì sao sự bão hòa ở các đơn vị ẩn của bộ phê bình lại ngăn cản hàm mất mát bộ sinh không bão hòa phục hồi?
    1. Cả bộ sinh đã hội tụ ($q = p$) lẫn bộ phê bình hằng ($D(x) = 0$) đều cho mất mát bộ phê bình bằng $2\log 2$. Phép chẩn đoán nào trong mục này giúp phân biệt hai trường hợp đó?
   :exlabel:`ex_gan-dead-critic`

<!--en:3a3e1670-->
1. [code] **Độ bao phủ lớp của bộ sinh Fashion-MNIST.** ●
    1. Hãy huấn luyện LeNet (:numref:`sec_lenet`) trên Fashion-MNIST, phân loại 1000 mẫu sinh từ `net_G_img` và so sánh biểu đồ tần suất lớp dự đoán với phân phối dữ liệu đều.
    1. Hãy lặp lại thí nghiệm cho các bộ sinh được huấn luyện trong 5 và 40 epoch. Việc huấn luyện lâu hơn có làm phân phối lớp trở nên đều hơn không?
    1. Việc ép phân loại vào 10 lớp làm chệch biểu đồ tần suất như thế nào khi một số ảnh sinh bị mờ hoặc nhập nhằng? Hãy liên hệ kết quả của bạn với hiện tượng bỏ sót mode (:numref:`subsec_gan_mode_dropping`).
   :exlabel:`ex_gan-class-coverage`

<!--en:ebbd189e-->
1. **Trọng số bộ sinh và các phân kỳ tương ứng.** ●● Hàm mất mát bộ sinh $\mathbb{E}_z[g(D(G(z)))]$ với bộ phê bình cố định $D$ có gradient $-\mathbb{E}_z[w(D)\, \nabla_\theta D(G(z))]$ trong đó $w = -g'$. Giả sử $D$ được giữ tại log tỷ số mật độ tối ưu $\lambda = \log(p / q_{\theta_0})$ ứng với bộ sinh hiện tại $q_{\theta_0}$, và đặt $\rho = e^D = p / q_{\theta_0}$.
    1. Sử dụng $\int \nabla_\theta q_\theta = 0$, hãy chứng minh rằng mất mát không trọng số $\mathbb{E}_z[-D(G(z))]$ ($w = 1$) có gradient bằng $\nabla_\theta D_{\textrm{KL}}(q_\theta \,\|\, p)$ tại $\theta = \theta_0$.
    1. Đối với phân kỳ $f$ có dạng $D_f(p \,\|\, q_\theta) = \mathbb{E}_{q_\theta}[f(p/q_\theta)]$ (:numref:`sec_mdl-f-divergences`), hãy chứng minh rằng $\nabla_\theta D_f\big|_{\theta_0} = -\mathbb{E}_z\big[\rho^2 f''(\rho)\, \nabla_\theta D(G(z))\big]$, sao cho hàm trọng số $w$ tương ứng với phân kỳ $f$ thỏa mãn $\rho^2 f''(\rho) = w(\log \rho)$.
    1. Hãy xác định các phân kỳ tương ứng với $w_{\textrm{sat}}$, $w = 1$, $w(t) = e^t$ :cite:`Goodfellow.2016` và $w_{\textrm{ns}}$ (Định lý 2.5 của :citet:`Arjovsky.Bottou.2017`).
    1. Hãy sử dụng :eqref:`eq_gan_ns_divergence` để tính $2\,D_{\textrm{KL}}(m \,\|\, p)$ khi $p$ có $K$ mode rời nhau có trọng số bằng nhau và $q$ chỉ bao phủ đúng một mode trong số đó, rồi so sánh tốc độ tăng theo $K$ của đại lượng này với $D_{\textrm{KL}}(q \,\|\, p) = \log K$.

   *Phỏng theo khóa học [CS236: Deep Generative Models](https://cs236.stanford.edu) của Stefano Ermon và Aditya Grover.*
   :exlabel:`ex_gan-generator-weight-divergences`

<!--en:cf73283c-->
1. [extended] **Mẫu hữu hạn và dung lượng bộ phê bình.** ●● Khi cỡ mẫu vượt quá số lượng tham số của bộ phê bình theo hệ số $\tilde O(1/\epsilon^2)$, giá trị thực nghiệm của bộ phê bình tập trung trong phạm vi $\epsilon$ quanh giá trị quần thể của nó :cite:`Arora.Ge.Liang.ea.2017`. Hãy cố định bộ sinh bằng đúng phân phối dữ liệu thực ($G(z) = z A + \mu_p$, tức $q = p$).
    1. Hãy huấn luyện các bộ phê bình có 2 tầng ẩn với độ rộng 4, 16, 128 và 1024 trên $n \in \{100, 1000, 10000\}$ điểm huấn luyện cố định lấy từ $p$ (dùng Adam với tốc độ học $10^{-3}$, 4000 bước với kích thước batch 256). Hãy vẽ đồ thị khoảng cách khái quát hóa giữa mất mát huấn luyện và mất mát quần thể trên các mẫu mới theo số lượng tham số.
    1. Bộ phê bình Fashion-MNIST trong :numref:`subsec_gan_fashion_mnist` có $\sim 530{,}000$ tham số và được huấn luyện trên 60 000 ảnh. Hãy thiết kế và chạy một phép kiểm tra dùng tập kiểm tra Fashion-MNIST để xác định xem mức mất mát thấp hơn $2\log 2$ của nó phản ánh việc ghi nhớ tập huấn luyện hay sự sai khác thực sự giữa $p$ và $q$.
   :exlabel:`ex_gan-finite-sample-critic`

<!--en:e52af3d9-->
[Thảo luận](https://d2l.discourse.group/t/36808)

<!--en:a05054a7-->
Mạng đối kháng sinh: trò chơi minimax hai người chơi<br>**bộ sinh ẩn · bộ phê bình mất mát log nhị phân · log tỷ số mật độ tối ưu · bão hòa Jensen–Shannon · mất mát không bão hòa và bỏ sót mode**

<!--en:56791630-->
::: {.slide title="Bộ sinh ẩn và vì sao hàm hợp lý gây hiểu nhầm"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:f664bbb6-->
Ước lượng hợp lý cực đại đòi hỏi phải tính $\log q_\theta(x)$ tại mọi quan sát huấn luyện, trong khi một **bộ sinh ẩn** xác định phân phối trực tiếp thông qua chương trình lấy mẫu $x' = G_\theta(z)$ với $z \sim \mathcal{N}(0, I_{d_z})$:

<!--en:84b5fc0e-->
- **Miền giá kỳ dị ($d_z \ll d_x$):** Ánh xạ $d_z = 100$ biến Gauss sang $d_x = 784$ điểm ảnh Fashion-MNIST tập trung $q_\theta$ trên một đa tạp kích thước $100$ chiều không có mật độ trên $\mathbb{R}^{784}$ (và không có định thức ma trận Jacobi khả tính).

<!--en:6a399338-->
- **Hợp lý cao $\neq$ mẫu thực tế (Theis và cộng sự, 2016):** Hỗn hợp $\tilde{p}(x) = 0.01\,p_{\textrm{data}}(x) + 0.99\,p_{\textrm{noise}}(x)$ thỏa mãn $\log \tilde{p}(x) \ge \log p_{\textrm{data}}(x) - \log 100$, chỉ kém phân phối thực tối đa **$4.6$ nat** nhưng lại sinh ra tới **$99\%$ nhiễu**.

<!--en:33c6ce76-->
::: {.slide title="So sánh hai mẫu thông qua bộ phân loại nhị phân"}

<!--en:e6b8ea39-->
[Kiến trúc cực tiểu–cực đại]{.kicker}

<!--en:6b3b477e-->
Cũng giống như bộ phân loại miền giúp phát hiện sự dịch chuyển hiệp biến giữa đầu vào huấn luyện và kiểm tra, GAN huấn luyện một **bộ phân biệt (bộ phê bình)** nhị phân $D: \mathcal{X} \to \mathbb{R}$ để tách biệt dữ liệu thật khỏi các mẫu sinh:

<!--en:f8be1a3c-->
- **Giao thức hỗn hợp cân bằng:** Lấy nhãn nguồn $y \sim \textrm{Bernoulli}(\frac{1}{2})$. Nếu $y = 1$, lấy mẫu $x \sim p$ (dữ liệu thật); nếu $y = 0$, lấy mẫu $x' = G(z) \sim q$ (bộ sinh). Các mẫu gộp chung tuân theo $m(x) = \frac{1}{2}(p(x) + q(x))$.

<!--en:ea56a1c0-->
- **Logit độ chân thực $D(x)$:** Áp dụng hàm sigmoid logistic $\sigma(t) = 1/(1 + e^{-t})$ sẽ ánh xạ điểm số không ràng buộc $D(x)$ của bộ phê bình sang ước lượng xác suất hậu nghiệm $P(y = 1 \mid x)$.

<!--en:ab0ade6a-->
- **Cập nhật luân phiên:** $D$ cập nhật trọng số để phân loại các minibatch thật và giả; $G$ cập nhật trọng số bằng gradient lan truyền ngược qua $D$.

<!--en:63b372d5-->
::: {.slide title="Hàm mục tiêu cực tiểu–cực đại dùng mất mát log nhị phân"}

<!--en:9f50dd3b-->
[Công thức bài toán]{.kicker}

<!--en:38aec3d9-->
- **Bộ phân biệt ($\max_D V(D)$):** Đẩy $D(x) > 0$ trên dữ liệu thật $x \sim p$ và $D(x') < 0$ trên mẫu sinh $x' \sim q$.

<!--en:0a9d0b37-->
- **Bộ sinh ($\min_G \max_D V(D)$):** Dịch chuyển $x' = G(z)$ đi lên theo $D$ để các mẫu sinh trở nên không thể phân biệt với dữ liệu thật.

<!--en:d291b823-->
- **Đường cơ sở đoán ngẫu nhiên ($D = 0$):** Dự đoán $\sigma(0) = \frac{1}{2}$ ở mọi nơi, cho giá trị $V(0) = -2\log 2 \approx -1.386$.

<!--en:1b547b6c-->
::: {.slide title="Thiết lập bộ phê bình tối ưu: log tỷ số mật độ"}

<!--en:aa142bcf-->
[Tính tối ưu theo từng điểm]{.kicker}

<!--en:79a7bbe8-->
- **Tách rời theo từng điểm:** Đặt $u = \sigma(D(x)) \in (0, 1)$, việc cực đại hóa $p(x)\log u + q(x)\log(1 - u)$ dẫn đến $\frac{p(x)}{u} = \frac{q(x)}{1 - u}$.

<!--en:4108d7a4-->
- **Log tỷ số mật độ chính xác:** Nghịch đảo hàm sigmoid logistic khôi phục được $D^\star(x) = \log(p(x)/q(x)) = \lambda(x)$.

<!--en:3b68fbc6-->
- **Ngưỡng 0 được ghim cố định:** $D^\star(x) > 0 \iff p(x) > q(x)$, và $D^\star(x) = 0$ ở mọi nơi khi và chỉ khi $q = p$.

<!--en:f4d569e0-->
::: {.slide title="Ví dụ minh họa: bộ phê bình tối ưu cho hai phân phối Gauss"}

<!--en:310792c1-->
[Trực giác giải tích]{.kicker}

<!--en:5ed205f8-->
- **Dịch chuyển cùng phương sai ($p = \mathcal{N}(0, 1)$, $q = \mathcal{N}(\mu, 1)$):** Các số hạng bậc hai $x^2/2$ triệt tiêu lẫn nhau, để lại một bộ phê bình **affine** đổi dấu tại trung điểm $x = \mu/2$.

<!--en:21d18887-->
- **Hiệp phương sai khác nhau ($\Sigma_p \neq \Sigma_q$):** Log tỷ số mật độ vẫn giữ lại số hạng bậc hai $-\frac{1}{2}x^\top(\Sigma_p^{-1} - \Sigma_q^{-1})x$, đòi hỏi một mạng nơ-ron **phi tuyến** (chẳng hạn MLP dùng ReLU rò rỉ).

<!--en:002f7b06-->
::: {.slide title="Giá trị cực tiểu–cực đại và phân kỳ Jensen–Shannon"}

<!--en:dc61838f-->
[Hàm mục tiêu quần thể]{.kicker}

<!--en:42b3708c-->
- **Thay $\sigma(D^\star) = \frac{p}{2m}$:** Với phân phối hỗn hợp $m = \frac{1}{2}(p + q)$, hàm giá trị tối ưu rút gọn về **phân kỳ Jensen–Shannon** $\mathrm{JS}(p, q)$.

<!--en:d9e766ad-->
- **Điểm cân bằng toàn cục duy nhất ($q = p$):** Vì $\mathrm{JS}(p, q) \ge 0$ và dấu bằng xảy ra khi và chỉ khi $q = p$, việc cực tiểu hóa $\max_D V(D)$ khôi phục duy nhất $q = p$ tại giá trị $-2\log 2$.

<!--en:4a441158-->
::: {.slide title="Góc nhìn lý thuyết thông tin và sự bão hòa của JS"}

<!--en:203f9717-->
[Nguy cơ từ miền giá rời nhau]{.kicker}

<!--en:6151a0e5-->
- **Đồng nhất thức thông tin tương hỗ:** Đại lượng $\mathrm{JS}(p, q)$ bằng đúng thông tin tương hỗ $I(x; y)$ giữa mẫu $x \sim m$ và nhãn nguồn nhị phân $y \in \{0, 1\}$.

<!--en:dde14054-->
- **Vì sao $\mathrm{JS}$ bão hòa trong không gian nhiều chiều:** Khi $p$ và $q$ nằm trên các đa tạp ít chiều rời nhau, mỗi mẫu đều tiết lộ chắc chắn nhãn $y$ của nó, đóng băng $\mathrm{JS}(p, q) = \log 2 \approx 0.6931$ nat với độ dốc bằng không.

<!--en:9d7abb0f-->
::: {.slide title="Gradient bộ sinh bão hòa và không bão hòa"}

<!--en:e20a71f9-->
[Co giãn lại gradient]{.kicker}

<!--en:2a48655e-->
Trong thực tế, bộ sinh thực hiện bước cập nhật gradient đối với bộ phê bình cố định $D$. Cả hai hàm mất mát bộ sinh đều đẩy mỗi mẫu $x' = G_\theta(z)$ theo cùng một hướng không gian $\nabla_\theta D(G_\theta(z))$ và chỉ khác nhau ở trọng số vô hướng:

<!--en:35cfc4ae-->
- **Mất mát cực tiểu–cực đại bão hòa** ($\min_\theta \mathbb{E}_z[\log \sigma(-D(x'))]$):
  $$\nabla_\theta \mathcal{L}_{\textrm{sat}} = -\mathbb{E}_z\Big[\underbrace{\sigma(D(x'))}_{w_{\textrm{sat}}(x')}\,\nabla_\theta D(G_\theta(z))\Big]$$
  Khi $D$ bác bỏ $x'$ ($D(x') \ll 0$), ta có $w_{\textrm{sat}}(x') \approx e^{D(x')} \to 0$.

<!--en:b99296f0-->
- **Mất mát không bão hòa** ($\min_\theta -\mathbb{E}_z[\log \sigma(D(x'))]$):
  $$\nabla_\theta \mathcal{L}_{\textrm{ns}} = -\mathbb{E}_z\Big[\underbrace{\sigma(-D(x'))}_{w_{\textrm{ns}}(x')}\,\nabla_\theta D(G_\theta(z))\Big]$$
  Đối với các mẫu bị bác bỏ, $w_{\textrm{ns}}(x') \to 1$ ($w_{\textrm{ns}}/w_{\textrm{sat}} = e^{-D(x')}$, cho trọng số lớn gấp $20\times$ tại $D = -3$ và $148\times$ tại $D = -5$).

<!--en:daae955c-->
::: {.slide title="Phân kỳ hiệu dụng của mất mát không bão hòa"}

<!--en:e6be057a-->
[KL ngược làm mềm]{.kicker}

<!--en:76ab0b59-->
- **Đồng nhất thức từ định lý bao:** Sử dụng $-\log\sigma(D) = -D - \log\sigma(-D)$ tại $D = \lambda = \log(p/q)$, mất mát bộ sinh không bão hòa hạ theo **phân kỳ KL ngược làm mềm** $2\,D_{\textrm{KL}}(m \,\|\, p)$.

<!--en:552f0a4f-->
- **Mức phạt bất đối xứng:** Các mẫu giả tạo ($q > 0$ tại nơi $p = 0$) chịu chi phí **vô hạn** ($m\log(m/0) = \infty$), trong khi các mode dữ liệu bị bỏ sót ($q = 0$ tại nơi $p > 0$) chỉ đóng góp hàm dưới dấu tích phân hữu hạn $\tfrac{p}{2}\log\tfrac{1}{2}$, nên bỏ sót một trong hai mode chỉ tốn $\approx 0.26$ nat.

<!--en:8af4142d-->
::: {.slide title="Bỏ sót mode: vì sao đánh mất một nửa dữ liệu lại ít tốn kém"}

<!--en:596f0a96-->
[Phân tích chế độ lỗi]{.kicker}

<!--en:9fb666c0-->
- **Bỏ sót 1 trong 2 mode bằng nhau ($q = 2p$ trên mode 1, $q = 0$ trên mode 2):**
  - Hợp lý cực đại $D_{\textrm{KL}}(p \,\|\, q) = \infty$ nghiêm cấm hoàn toàn việc bỏ sót mode.
  - GAN không bão hòa chỉ phạt $2\,D_{\textrm{KL}}(m \,\|\, p) \approx 0.262$ nat (và $\mathrm{JS} \approx 0.216$ nat) khi bỏ mất một nửa tập dữ liệu.

<!--en:597c5f0a-->
- **Gradient phục hồi cục bộ bằng không:** Trên mode được bao phủ, $D^\star(x) = \log(p/2p) = -\log 2$ là hằng số trên khắp $\operatorname{supp}(q)$, nên $\nabla_x D^\star(G(z)) = \mathbf{0}$ không tạo ra lực kéo nào hướng về mode bị thiếu.

<!--en:7144e1dc-->
::: {.slide title="Lập trình các bước cập nhật bộ phê bình và bộ sinh luân phiên" layout="tight"}

<!--en:873e9ee9-->
[Lập trình trên framework]{.kicker}

<!--en:fc334844-->
`update_D` tách các mẫu sinh khỏi đồ thị tính toán để không có gradient nào truyền ngược vào `net_G`, trong khi `update_G` tính lại điểm số của bộ phê bình sau nửa bước cập nhật của `net_D` và cực tiểu hóa entropy chéo không bão hòa với nhãn mục tiêu $1$:

<!--en:5b36c026-->
::: {.slide title="Lập trình các bước cập nhật bộ phê bình và bộ sinh luân phiên (tiếp)" layout="tight"}

<!--en:873e9ee9-2-->
[Lập trình trên framework]{.kicker}

<!--en:2b503990-->
::: {.slide title="Vòng lặp huấn luyện GAN luân phiên" only="pytorch"}

<!--en:d7e2024d-->
[Hạ tầng huấn luyện]{.kicker}

<!--en:f84e15b8-->
`train_gan` luân phiên `update_D` và `step_G` qua các minibatch bằng Adam với động lượng giảm $\beta_1 = 0.5$ (Radford và cộng sự, 2015) để ước lượng mômen bậc nhất thích nghi nhanh với đối thủ luôn thay đổi:

<!--en:3d9ecd5c-->
::: {.slide title="Vòng lặp huấn luyện GAN luân phiên (tiếp)" only="pytorch"}

<!--en:d7e2024d-2-->
[Hạ tầng huấn luyện]{.kicker}

<!--en:c0087243-->
Mỗi minibatch lấy mới các biến tiềm ẩn, thực hiện một bước cập nhật bộ phê bình và một bước cập nhật bộ sinh, rồi cộng dồn mất mát ngay trên thiết bị:

<!--en:6908984b-->
::: {.slide title="Vòng lặp huấn luyện GAN luân phiên" only="jax"}

<!--en:d7e2024d-3-->
[Hạ tầng huấn luyện]{.kicker}

<!--en:f84e15b8-2-->
`train_gan` luân phiên `update_D` và `step_G` qua các minibatch bằng Adam với động lượng giảm $\beta_1 = 0.5$ (Radford và cộng sự, 2015) để ước lượng mômen bậc nhất thích nghi nhanh với đối thủ luôn thay đổi:

<!--en:9a58562a-->
::: {.slide title="Vòng lặp huấn luyện GAN luân phiên (tiếp)" only="jax"}

<!--en:d7e2024d-4-->
[Hạ tầng huấn luyện]{.kicker}

<!--en:c0087243-2-->
Mỗi minibatch lấy mới các biến tiềm ẩn, thực hiện một bước cập nhật bộ phê bình và một bước cập nhật bộ sinh, rồi cộng dồn mất mát ngay trên thiết bị:

<!--en:39216bea-->
::: {.slide title="Thực nghiệm chuẩn 1: bộ sinh tuyến tính trên phân phối Gauss nghiêng 2D"}

<!--en:e3a422f9-->
[Kiểm chứng dạng đóng]{.kicker}

<!--en:1baf7ead-->
Để kiểm chứng định lượng các dự đoán lý thuyết, ta sinh $1{,}000$ điểm từ $x = zA + b$ ($z \sim \mathcal{N}(0, I_2)$) sao cho $p = \mathcal{N}(b, A^\top A)$ và huấn luyện một tầng tuyến tính đơn $G(z) = zA_q + \mu_q$:

<!--en:4ab4f9f3-->
- **Phân phối Gauss dạng đóng chính xác $q$:** Vì $G$ tuyến tính nên $q = \mathcal{N}(\mu_q, A_q^\top A_q)$ có kỳ vọng và ma trận hiệp phương sai chính xác tại mọi bước huấn luyện, dù quá trình huấn luyện không bao giờ tính giá trị $q(x)$.

<!--en:7761c022-->
- **Yêu cầu bộ phê bình phi tuyến:** Vì $\Sigma_p \neq \Sigma_q$, log tỷ số mật độ thực $\lambda(x) = \log(p(x)/q(x))$ là hàm bậc hai theo $x$, đòi hỏi bộ phê bình MLP dùng ReLU rò rỉ 3 tầng ($2 \to 16 \to 16 \to 1$, hệ số dốc $0.2$).

<!--en:0627d10f-->
::: {.slide title="Sự hội tụ về trạng thái cân bằng trên phân phối Gauss 2D"}

<!--en:63718f6d-->
[Kiểm chứng thực nghiệm]{.kicker}

<!--en:0246a421-->
Huấn luyện trong $20$ epoch với kích thước batch bằng $8$ (`lr_D = 0.05`, `lr_G = 0.005` để bộ phê bình bám sát phản hồi tốt nhất của nó) đưa cả hai hàm mất mát về giá trị cân bằng lý thuyết trong vòng $10$ epoch:

<!--en:515b310e-->
- **Mức mất mát cân bằng:** Mất mát bộ phê bình $-V(D)$ tăng lên $2\log 2 \approx 1.386$ (đoán ngẫu nhiên), còn mất mát bộ sinh ổn định ở $\log 2 \approx 0.693$.

<!--en:555f43b4-->
- **Độ khớp chính xác tính bằng nat:** Tính phân kỳ KL dạng đóng giữa hai phân phối Gauss nhiều chiều xác nhận rằng $D_{\textrm{KL}}(q \,\|\, p)$ giảm từ $7.5\text{--}7.9$ nat lúc khởi tạo xuống còn $0.02\text{--}0.06$ nat:

<!--en:e982d74e-->
::: {.slide title="Bộ phê bình đã huấn luyện có khôi phục được log(p/q) không?"}

<!--en:94749d80-->
[Kiểm tra tỷ số mật độ]{.kicker}

<!--en:e9aef6fa-->
Đóng băng một bộ sinh nhiễu loạn $q$ ($D_{\textrm{KL}}(q \,\|\, p) \approx 3.4$ nat) và huấn luyện một bộ phê bình ReLU rò rỉ mới đối với nó trong $2{,}000$ bước giúp kiểm tra xem $D(x)$ có khôi phục được log tỷ số mật độ giải tích $\lambda(x) = \log(p(x)/q(x))$ hay không:

<!--en:cb51a299-->
- **Độ chính xác cao tại vùng các mẫu chồng lấp:** Trên $200$ điểm thật và $200$ điểm sinh, $D(x)$ bám sát $\lambda(x)$ với hệ số tương quan $\approx 0.98$ và phương sai giải thích được $R^2 > 0.90$:

<!--en:a05c970d-->
- **Vì sao vùng đuôi âm cực đoan bị phẳng ($\lambda \ll 0$):** Mạng ReLU rò rỉ tuyến tính từng khúc ngoại suy tuyến tính thay vì bậc hai vào vùng đuôi, và một khi $D(x') \ll 0$ thì gradient mất mát log của bộ phê bình $\sigma(D(x')) \approx e^{D(x')}$ triệt tiêu.

<!--en:4a7f9131-->
::: {.slide title="Mất mát bão hòa và không bão hòa khi khởi đầu ở xa"}

<!--en:337d8cee-->
[Nghiên cứu cắt bỏ có kiểm soát]{.kicker}

<!--en:4cf9c11d-->
Dịch độ lệch khởi tạo của bộ sinh đi $(-6, 6)$ đặt $q$ cách dữ liệu xấp xỉ $8$ đơn vị ($D_{\textrm{KL}}(q \,\|\, p) \approx 345$ nat). Chạy ba hạt giống ngẫu nhiên cho mỗi trường hợp với cùng các minibatch như nhau giúp tách riêng tác động của trọng số bộ sinh:

<!--en:f3f1e1fe-->
- Đến epoch $2$, cả hai bộ phê bình đều dễ dàng tách biệt hai đám mây ở xa ($D(x') \ll 0$, mất mát bộ phê bình $\approx 0$).

<!--en:0bffb05a-->
- **Bộ sinh bão hòa ($w_{\textrm{sat}} = \sigma(D(x')) \approx 0$):** Đình trệ hoàn toàn gần vị trí xuất phát (vẫn còn $335\text{--}340$ nat sau 20 epoch).

<!--en:4649e9b3-->
- **Bộ sinh không bão hòa ($w_{\textrm{ns}} = \sigma(-D(x')) \approx 1$):** Bảo toàn độ dốc không gian $\nabla_x D(x')$ của bộ phê bình ReLU rò rỉ và hội tụ về mức chỉ còn vài phần trăm nat.

<!--en:7891f162-->
::: {.slide title="Mở rộng quy mô: GAN dùng MLP trên ảnh Fashion-MNIST"}

<!--en:70f46527-->
[Tổng hợp dữ liệu nhiều chiều]{.kicker}

<!--en:1ba5b30c-->
Trên $60{,}000$ ảnh Fashion-MNIST ($28 \times 28 = 784$ điểm ảnh được co giãn về $[-1, 1]$), ta huấn luyện các mạng MLP dùng ReLU rò rỉ ($G$: $100 \to 256 \to 512 \to 784$ với $\tanh$; $D$: $784 \to 512 \to 256 \to 1$) trong $20$ epoch (Adam với $\text{lr} = 2 \times 10^{-4}, \beta_1 = 0.5$, kích thước batch bằng $64$):

<!--en:8f3d8f35-->
- **Chất lượng trực quan:** Bộ sinh MLP nắm bắt được hình dáng trang phục có thể nhận diện (quần dài, áo sơ mi, giày, túi xách), dù kết cấu điểm ảnh còn nhiễu hạt vì các tầng kết nối đầy đủ bỏ qua tính cục bộ không gian 2D.

<!--en:9c52226f-->
- **Khoảng cách dai dẳng so với điểm cân bằng:** Sau $20$ epoch, mất mát bộ phê bình ($\sim 1.05$) vẫn thấp hơn $2\log 2 \approx 1.39$ và mất mát bộ sinh ($\sim 1.4$) vẫn cao hơn $\log 2 \approx 0.69$.

<!--en:44c64906-->
- **Sự nhập nhằng khi chẩn đoán:** Khi không có mật độ dạng đóng, riêng các đường cong mất mát không thể phân biệt giữa việc sinh mẫu chưa hoàn hảo với hiện tượng ghi nhớ của bộ phê bình hay việc bỏ sót các lớp trang phục.

<!--en:443611b0-->
::: {.slide title="Kiểm tra khái niệm: bộ phê bình tối ưu và trọng số gradient"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:c0662d79-->
Hãy kiểm tra mức độ hiểu bài của bạn về phân tích GAN cực tiểu–cực đại cổ điển:

<!--en:5b39da61-->
1. **Tỷ số trọng số gradient:** Một mẫu sinh nhận logit bộ phân biệt $D(x') = -5$. Trọng số gradient trên từng mẫu của nó dưới mất mát không bão hòa lớn gấp bao nhiêu lần so với dưới mất mát cực tiểu–cực đại bão hòa?

<!--en:503d8f60-->
2. **Đọc mất mát cân bằng của bộ phê bình:** Khi kết thúc một lần chạy huấn luyện, mất mát của bộ phân biệt có giá trị $2\log 2 \approx 1.386$. Điều này có chứng nhận rằng phân phối bộ sinh $q$ đã khớp với phân phối dữ liệu $p$ hay không?

<!--en:bb3f1034-->
3. **Đơn vị ẩn bão hòa của bộ phê bình:** Nếu bạn thay các hàm kích hoạt ReLU rò rỉ của bộ phê bình bằng các đơn vị $\tanh$ trong bài toán phân phối Gauss khởi đầu ở xa, vì sao ngay cả bộ sinh không bão hòa cũng bị đình trệ?

<!--en:557b98b6-->
**Đáp án:**

<!--en:e9aab23e-->
1. Tỷ số trọng số là $\frac{w_{\textrm{ns}}(x')}{w_{\textrm{sat}}(x')} = \frac{\sigma(-D(x'))}{\sigma(D(x'))}$ $= e^{-D(x')} = e^5 \approx \mathbf{148.4\times}$ (và $e^3 \approx 20.1\times$ tại $D(x') = -3$).

<!--en:aa6408b7-->
2. **Không.** Bất kỳ bộ phê bình hằng bằng không nào $D(x) = 0$ (ví dụ bộ phê bình chưa được huấn luyện đủ, bị chết hoặc bị phạt quá mạnh) đều đạt mất mát $2\log 2$ bất kể $q$ còn cách xa $p$ đến đâu. Bạn phải đánh giá trực tiếp các mẫu sinh hoặc khoảng cách trong không gian đặc trưng.

<!--en:8b4e2c35-->
3. Trọng số không bão hòa $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$ chỉ co giãn lại gradient không gian $\nabla_\theta D(G_\theta(z))$. Nếu các đơn vị ẩn $\tanh$ bên trong bộ phê bình bị bão hòa tại $\pm 1$, thì $\nabla_x D(x') \approx \mathbf{0}$ và $1 \times \mathbf{0} = \mathbf{0}$.

<!--en:bd595cb9-->
::: {.slide title="Tóm tắt: khuôn khổ GAN cực tiểu–cực đại cổ điển"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:b2deb230-->
| Khái niệm / thành phần | Biểu thức toán học | Trạng thái cân bằng / miền giá trị | Vai trò thực tế và cạm bẫy |

<!--en:a5240a60-->
| **Hàm giá trị cực tiểu–cực đại** | $V(D) = \mathbb{E}_p[\log\sigma(D(x))] + \mathbb{E}_q[\log\sigma(-D(x'))]$ | $V(D^\star) = -2\log 2 \approx -1.386$ | Entropy chéo nhị phân trên các mẫu thật/giả cân bằng |

<!--en:c4d5fb5c-->
| **Logit bộ phê bình tối ưu** | $D^\star(x) = \log \frac{p(x)}{q(x)} = \lambda(x)$ | $D^\star(x) = 0 \iff q(x) = p(x)$ | Ước lượng log tỷ số mật độ chỉ từ các mẫu |

<!--en:254f73a9-->
| **Phân kỳ quần thể** | $\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$ | $\mathrm{JS}(p, q) = I(x; y) \in [0, \log 2]$ | Bão hòa tại $\log 2$ bất cứ khi nào hai miền giá rời nhau |

<!--en:90e38f4d-->
| **Trọng số $G$ bão hòa** | $w_{\textrm{sat}}(x') = \sigma(D(x'))$ | $w_{\textrm{sat}} = \frac{1}{2}$ tại $D = 0$ | Suy giảm theo $e^{D(x')} \to 0$ khi $D(x') \ll 0$; đình trệ khi ở xa dữ liệu |

<!--en:28de8998-->
| **Mất mát $G$ không bão hòa** | $-\mathbb{E}_z[\log\sigma(D(G(z)))]$, $\;w_{\textrm{ns}}(x') = \sigma(-D(x'))$ | Hạ theo $2\,D_{\textrm{KL}}(m \,\|\, p)$ tại $D^\star$ | Bảo toàn trọng số đơn vị khi $D(x') \ll 0$; tiêu chuẩn trong thực tế |

<!--en:96f1a3b9-->
| **Bỏ sót mode** | $q$ bao phủ một tập con các mode của $p$ | Chỉ tốn $\approx 0.26$ nat khi bỏ mất một nửa $p$ | $\nabla_x D^\star = \mathbf{0}$ trên các mode đã phủ nên không kéo về các mode bị thiếu |
