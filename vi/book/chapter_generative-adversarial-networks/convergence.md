<!--en:ab23166c-->
# Phạt gradient và sự hội tụ

<!--en:a0dadcc0-->
Trong thí nghiệm Fashion-MNIST ở :numref:`sec_basic_gan`, cả mất mát của bộ phân biệt lẫn mất mát của bộ sinh đều không hội tụ về giá trị cân bằng lý thuyết. Liệu hạ gradient luân phiên chỉ hội tụ chậm, hay nó có thể quay quanh điểm cân bằng mãi mãi mà không bao giờ chạm tới đích? Các phân tích phân kỳ quần thể trong :numref:`sec_basic_gan`–:numref:`sec_gan_relativistic` mô tả mục tiêu minimax dưới giả định bộ phê bình luôn nằm ngay tại nghiệm tối ưu chính xác $D^\star$, nhưng trong thực tế cả hai mạng đều chỉ đi từng bước gradient nhỏ đồng thời hoặc luân phiên, và mỗi bước cập nhật của mạng này lại làm xê dịch hàm mục tiêu của mạng kia.

<!--en:f7e90f73-->
Để phân tích trực tiếp động lực học của quá trình huấn luyện bằng gradient, :citet:`Mescheder.Geiger.Nowozin.2018` đã đưa ra *Dirac-GAN* – bài toán tối giản hai tham số gồm phân phối dữ liệu khối lượng điểm, bộ sinh khối lượng điểm và bộ phê bình tuyến tính. Ngay trên hệ hai tham số đơn giản này, hạ gradient không điều chuẩn đã thất bại trong việc hội tụ, trong khi việc phạt bình phương chuẩn gradient theo đầu vào của bộ phê bình ($R_1$ và $R_2$) lại giúp điểm cân bằng ổn định tiệm cận cục bộ. Kết hợp các thành phần phạt gradient tâm không này với mục tiêu ghép cặp tương đối tính của :numref:`sec_gan_relativistic` tạo nên công thức R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024` được sử dụng xuyên suốt phần còn lại của chương này.

<!--en:e7fdb15b-->
## Mô hình Dirac-GAN

<!--en:2ab44fb6-->
### Hệ minimax hai tham số

<!--en:81aac297-->
Giả sử phân phối dữ liệu là một khối lượng điểm đặt tại gốc tọa độ, $p = \delta_0$, bộ sinh đặt một khối lượng điểm tại $\theta \in \mathbb{R}$, $q_\theta = \delta_\theta$ (sao cho $q_\theta = p$ khi và chỉ khi $\theta = 0$), còn bộ phê bình là hàm tuyến tính không có hệ số điều chỉnh, $D_\psi(x) = \psi x$. Dưới hàm mục tiêu lề đối xứng $V_\ell(D) = \mathbb{E}_{x \sim p}[\ell(D(x))] + \mathbb{E}_{x' \sim q}[\ell(-D(x'))]$ (:numref:`sec_gan_objectives`), cả hai kỳ vọng đều rút gọn thành phép tính tại một điểm duy nhất:

<!--en:46617fa8-->
Ta chọn hàm thưởng logistic $\ell(t) = \log \sigma(t)$, thỏa mãn $\ell'(t) = \sigma(-t) > 0$ và $\ell''(t) = -\sigma(t)\sigma(-t) < 0$, với $\ell'(0) = \tfrac12$ và $\ell''(0) = -\tfrac14$.

<!--en:377554df-->
Với mọi $\theta \neq 0$, giá của $p$ và $q_\theta$ rời nhau: cực đại hóa $V(\theta, \psi)$ theo $\psi$ sẽ đẩy $\psi\theta \to -\infty$, cho giá trị hằng $\sup_\psi V(\theta, \psi) = \ell(0)$ với mọi $\theta \neq 0$ và cung cấp gradient bằng không theo $\theta$.

<!--en:c37801fd-->
### Dao động không tắt dần trong thời gian liên tục

<!--en:38583078-->
Thay vì giải trực tiếp $\sup_\psi V(\theta, \psi)$, quá trình huấn luyện bằng gradient cập nhật $\theta$ và $\psi$ từng chút một từ giá trị hiện tại của chúng. Điểm dừng duy nhất của :eqref:`eq_gan_dirac_value` là điểm cân bằng $(\theta, \psi) = (0, 0)$. Dưới dòng gradient thời gian liên tục đồng thời ($\dot\theta = -\partial_\theta V$, $\dot\psi = +\partial_\psi V$), ta có

<!--en:7e7cf81a-->
Vì vector vận tốc $\mathbf{u}(\theta, \psi) = \ell'(-\psi\theta)\,(\psi, -\theta)$ luôn trực giao với vector trạng thái $(\theta, \psi)$ ở mọi nơi, bình phương khoảng cách tới gốc tọa độ được bảo toàn:

<!--en:c1c55a43-->
Mọi quỹ đạo đều là một đường tròn khép kín có bán kính không đổi quay quanh $(0, 0)$ đối với bất kỳ hàm thưởng đồng biến tăng ngặt $\ell$ nào: tham số bộ sinh $\theta$ cứ dao động qua lại quanh $0$ mà không bao giờ hội tụ.

<!--en:81fa7ba7-->
Tuyến tính hóa :eqref:`eq_gan_dirac_flow` quanh $(\theta, \psi) = (0, 0)$ (:numref:`subsec_mdl-ode-linearization`) cho ta ma trận Jacobi và các trị riêng:

<!--en:92dc98f3-->
Các trị riêng thuần ảo ứng với một *điểm tâm* tuyến tính (bài toán yên ngựa song tuyến tính $\min_\theta \max_\psi \theta\psi$, :citet:`Daskalakis.Ilyas.Syrgkanis.ea.2018`). Lưu ý rằng thừa số vô hướng $\ell'(-\psi\theta) = \sigma(D_\psi(\theta)) = w_{\textrm{sat}}$ nhân đồng thời vào cả hai thành phần nên chỉ làm co giãn vận tốc góc dọc theo đường tròn.

<!--en:35fff7fe-->
### Xoắn ốc hướng ra ngoài và chu trình giới hạn trong thời gian rời rạc

<!--en:7ca86f7c-->
Trong thời gian rời rạc, hạ gradient đồng thời với kích thước bước $h > 0$ cập nhật $(\theta, \psi) \mapsto (\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$. Vì $\mathbf{u}(\theta, \psi) \perp (\theta, \psi)$, định lý Pythagoras cho ta:

<!--en:fa5b8075-->
Do đó, mọi bước rời rạc đồng thời đều làm *tăng* ngặt khoảng cách tới điểm cân bằng với bất kỳ $h > 0$ nào, khiến dãy điểm lặp xoắn ốc văng dần ra ngoài (Bài tập :exref:`ex_convergence-discrete-simultaneous-update-dirac`).

<!--en:a8f0af25-->
Cập nhật gradient luân phiên (cập nhật $\psi$ trước, rồi cập nhật $\theta$ dùng $\psi$ mới) khá hơn đôi chút: ở gần $(0, 0)$, mỗi nửa bước là một phép trượt tuyến tính bảo toàn diện tích nên ma trận Jacobi hợp thành có định thức bằng $1$. Khi $h\,\ell'(0) \leq 2$, cả hai trị riêng đều nằm trên đường tròn đơn vị :cite:`Mescheder.Geiger.Nowozin.2018`, nên các điểm lặp luân phiên quay quanh gốc bên trong một dải bị chặn mà vẫn không hội tụ (Bài tập :exref:`ex_convergence-alternating-updates`). Cả hàm mất mát bộ sinh không bão hòa (có cùng phép tuyến tính hóa $J$ tại gốc) lẫn hàm mất mát ghép cặp tương đối tính ($\ell(D_\psi(0) - D_\psi(\theta)) = \ell(-\psi\theta)$, sinh ra cùng một trường gradient y hệt) đều không làm thay đổi các trị riêng cục bộ này.

<!--en:b69554aa-->
## Phạt gradient tâm không

<!--en:72d3a980-->
Muốn điểm cân bằng $(\theta, \psi) = (0, 0)$ ổn định tiệm cận cục bộ, ta phải dịch các trị riêng của ma trận Jacobi từ trục ảo sang nửa mặt phẳng trái mở $\operatorname{Re}(\nu) < 0$. Bởi bộ phê bình tại trạng thái cân bằng bắt buộc phải phẳng ($\nabla_x D^\star(x) = 0$ khi $q = p$), việc phạt bình phương chuẩn gradient theo đầu vào của bộ phê bình bổ sung lực giảm chấn lên bộ phê bình mà không làm xê dịch điểm cân bằng $q = p$.

<!--en:35f868a2-->
:citet:`Mescheder.Geiger.Nowozin.2018` định nghĩa hai đại lượng *phạt gradient tâm không* là $R_1$ (tính trên dữ liệu thật $x \sim p$) và $R_2$ (tính trên mẫu sinh $x' \sim q$):

<!--en:2892305e-->
với trọng số phạt $\gamma > 0$. Bộ phê bình cực đại hóa $V_\ell(D) - R_1 - R_2$, còn hàm mục tiêu của bộ sinh giữ nguyên không đổi. Đặt $m = (p + q)/2$, tổng của chúng chính là kỳ vọng bình phương chuẩn gradient dưới phân phối hỗn hợp:

<!--en:6ad8898e-->
### Giảm chấn cho Dirac-GAN

<!--en:2d68e6af-->
Với bộ phê bình tuyến tính $D_\psi(x) = \psi x$, ta có $\nabla_x D_\psi(x) = \psi$ ở khắp nơi nên $R_1 = R_2 = \tfrac{\gamma}{2}\psi^2$. Trừ đi $\tfrac{\gamma}{2}\psi^2$ khỏi mục tiêu của bộ phê bình sẽ cộng thêm số hạng giảm chấn tuyến tính $-\gamma\psi$ vào $\dot\psi$ (hoặc $-2\gamma\psi$ nếu dùng đồng thời cả $R_1$ lẫn $R_2$):

<!--en:c488a4cc-->
Ma trận Jacobi tại $(0, 0)$ và các trị riêng của nó trở thành:

<!--en:0dffd9df-->
Với mọi $\gamma > 0$, cả hai trị riêng đều có phần thực âm ngặt ($\operatorname{Re}(\nu_{1,2}) < 0$), nên điểm cân bằng $(0, 0)$ ổn định mũ cục bộ. Đa thức đặc trưng $\nu^2 + \gamma\nu + \ell'(0)^2 = 0$ trùng khít với đa thức đặc trưng của dao động tử điều hòa tắt dần (:numref:`subsec_mdl-ode-linearization`) gồm ba chế độ:

<!--en:af678754-->
1. *Dưới tới hạn* ($\gamma < 2\ell'(0)$): hai trị riêng phức liên hợp có phần thực $-\gamma/2$; quỹ đạo xoắn ốc thu dần vào trong (hội tụ dưới các bước Euler đồng thời khi $h < \gamma / \ell'(0)^2$, Bài tập :exref:`ex_convergence-discrete-simultaneous-update-dirac`).

<!--en:68937d32-->
2. *Tới hạn* ($\gamma = 2\ell'(0)$, tức $\gamma = 1$ đối với mất mát logistic): nghiệm thực kép $\nu = -\ell'(0)$, cho tốc độ suy giảm không dao động nhanh nhất.

<!--en:2cc32bd2-->
3. *Quá tới hạn* ($\gamma > 2\ell'(0)$): hai trị riêng thực âm, trong đó mode chậm $\nu \approx -\ell'(0)^2/\gamma$ tắt dần càng chậm khi $\gamma$ càng tăng.

<!--en:8169131c-->
### Giản đồ pha

<!--en:91ef77a5-->
Ta kiểm chứng bốn chế độ động lực này bằng cách tích phân :eqref:`eq_gan_dirac_flow` từ $(\theta_0, \psi_0) = (1, 1)$ (bán kính ban đầu $\sqrt{2} \approx 1.41$) dùng phương pháp Runge–Kutta bậc bốn (`rk4_step`), Euler thuận đồng thời (`euler_step`) và cập nhật gradient luân phiên (`alt_step`).

<!--en:95e99743-->
Mọi quỹ đạo đều xuất phát tại chấm đỏ $(\theta, \psi) = (1, 1)$, cách điểm cân bằng ở dấu chữ thập đen một khoảng $\sqrt 2 \approx 1.41$. Hình bên trái biểu diễn dòng liên tục. Hình ở giữa biểu diễn 300 bước đồng thời và 2000 bước luân phiên với kích thước bước $h = 0.2$. Hình bên phải biểu diễn 300 bước đồng thời cùng kích thước bước đó khi có thêm thành phần phạt, tại $\gamma = 0.3$ (chế độ dưới tới hạn) và tại mức tới hạn $\gamma = 1$.

<!--en:f405f265-->
Giản đồ pha xác nhận trọn vẹn cả bốn dự đoán: dòng liên tục (`RK4`) quay tròn trên quỹ đạo bán kính $1.41$, các bước Euler đồng thời xoắn ốc bung ra tới bán kính $2.87$ sau 300 bước, các bước luân phiên quay trong vành $[1.34, 1.42]$, còn việc bổ sung phạt tâm không đưa các bước Euler đồng thời hội tụ thẳng về gốc tọa độ ($6.5 \times 10^{-4}$ ở chế độ dưới tới hạn $\gamma = 0.3$, và $7 \times 10^{-12}$ ở chế độ tới hạn $\gamma = 1$).

<!--en:76f9a98c-->
### Hội tụ cục bộ cho mạng tổng quát và so sánh các loại phạt

<!--en:ed725751-->
:citet:`Mescheder.Geiger.Nowozin.2018` đã mở rộng phân tích ổn định cục bộ này từ Dirac-GAN hai tham số sang mạng nơ-ron tổng quát: ở lân cận điểm cân bằng nơi bộ sinh biểu diễn đúng phân phối dữ liệu $p$ và bộ phê bình phẳng trên $\operatorname{supp}(p)$, các bước cập nhật gradient đồng thời và luân phiên có $R_1$ hoặc $R_2$ (với hàm thưởng lõm ngặt thỏa $\ell'(0) \neq 0, \ell''(0) < 0$) hội tụ theo hàm mũ về đa tạp cân bằng, miễn là bộ phê bình có đủ dung lượng cục bộ để phát hiện các nhiễu loạn bậc nhất của bộ sinh (:citet:`Huang.Gokaslan.Kuleshov.ea.2024` chứng minh định lý cục bộ tương tự cho hàm mục tiêu ghép cặp tương đối tính).

<!--en:822c60b1-->
Phân tích trên đồng thời lý giải hai quyết định thiết kế thực tiễn:

<!--en:48cc943c-->
- **Phạt tâm không ($R_1, R_2$) so với phạt tâm một (WGAN-GP):** WGAN-GP phạt $(\|\nabla_x D\| - 1)^2$, buộc bộ phê bình vẫn phải duy trì độ dốc đơn vị ngay cả khi $q = p$. Trên Dirac-GAN với hàm thưởng tuyến tính $\ell(t) = t$, phạt tâm một ngăn cản hệ hội tụ về $\theta = 0$: với $\gamma \geq 2$, nó ghim bộ sinh dừng lệch tại $|\theta| = \gamma$ nơi gradient Wasserstein cân bằng với lực phạt; với $\gamma$ nhỏ hơn, bộ sinh vọt qua điểm đó và cứ thế quay vòng lặp mãi (Bài tập :exref:`ex_convergence-one-centered-dynamics`).

<!--en:83810c83-->
- **Dùng cả $R_1$ và $R_2$ so với chỉ dùng riêng $R_1$:** Ở gần $q = p$, $R_1$ và $R_2$ tương đương nhau. Tuy nhiên khi còn ở xa cân bằng, $R_1$ chỉ phạt độ dốc của bộ phê bình tại các điểm dữ liệu thật $x \sim p$ mà bỏ ngỏ độ dốc tại các điểm sinh $x' \sim q$ không bị ràng buộc (chẳng hạn $D_c(x) = -cx^2$ có độ dốc bằng không tại $p = \delta_0$ nên $R_1 = 0$, cho phép $c \to \infty$ và làm bùng nổ gradient của bộ sinh tại $x' = 1$; Bài tập :exref:`ex_convergence-one-sided-penalty`). Bổ sung thêm $R_2$ chặn trên gradient của bộ phê bình tại cả các mẫu sinh.

<!--en:515a8d1f-->
## Tác động của phạt gradient lên hàm giá trị

<!--en:c04e957e-->
Thành phần phạt tâm không $R_1 + R_2 = \gamma\,\mathbb{E}_m[\|\nabla_x D\|^2]$ làm thay đổi phân kỳ mà bộ sinh cực tiểu hóa ở lân cận cân bằng theo cách nào?

<!--en:a0a8be0a-->
### Xấp xỉ bậc hai cục bộ và dịch chuyển Gauss

<!--en:fcd9d021-->
Ở gần $q = p$, bộ phê bình tối ưu $D$ nhận giá trị nhỏ. Khai triển $\ell(t) \approx \ell(0) + \ell'(0)t - \tfrac12|\ell''(0)|t^2$ đến bậc hai theo $D$ bên trong $V_\ell(D)$ cho ta:

<!--en:9622b18f-->
trong đó $\langle p - q, D \rangle = \mathbb{E}_p[D] - \mathbb{E}_q[D]$. Xét hai phân phối Gauss phương sai đơn vị $p = \mathcal{N}(0, 1)$ và $q = \mathcal{N}(\mu, 1)$ lệch nhau một đoạn nhỏ $\mu$, cùng bộ phê bình tuyến tính $D(x) = cx$. Tới bậc chính theo $\mu$, ta có $\langle p - q, D \rangle = -c\mu$, $\int m\,D^2 \approx c^2$ và thành phần phạt là $\gamma\int m\,\|\nabla_x D\|^2 = \gamma c^2$. Cực đại hóa hàm bậc hai lõm $-\ell'(0)\mu c - (|\ell''(0)| + \gamma)c^2$ theo $c$ cho độ dốc tối ưu $c^\star = -\frac{\ell'(0)\mu}{2(|\ell''(0)| + \gamma)}$ và giá trị tối ưu:

<!--en:5b4ac788-->
Như vậy, thành phần phạt làm co cả độ dốc của bộ phê bình lẫn hàm giá trị cục bộ theo cùng thừa số $1 + 4\gamma$. Tại $\gamma = 0$, ta khôi phục lại $\mu^2/4 \approx 2\,\mathrm{JS}(p, q)$; khi $\gamma$ lớn, hàm giá trị tỷ lệ theo $\mu^2/(16\gamma) = \tfrac{\ell'(0)^2}{4\gamma} W_2(p, q)^2$. Dưới đây, ta kiểm chứng công thức xấp xỉ dạng đóng này đối chiếu với nghiệm tối ưu có phạt chính xác tính bằng phương pháp Newton trên lưới 1D.

<!--en:704835f9-->
Với độ dịch nhỏ ($\mu = 0.2$), công thức bậc hai $\mu^2/(4 + 16\gamma)$ khớp với nghiệm số chính xác trong phạm vi 1% trên mọi giá trị $\gamma$.

<!--en:f850962c-->
### Chuẩn Sobolev đối ngẫu và phép lọc thông thấp

<!--en:5490029c-->
Đối với hai phân phối tổng quát $p$ và $q$ ở gần trạng thái cân bằng, tích phân từng phần cho phép viết lại thành phần phạt gradient thành $\int m\,\|\nabla_x D\|^2 = \langle D, \mathcal{L}_m D \rangle$, trong đó $\mathcal{L}_m D = -\nabla \cdot (m \nabla D)$ là toán tử Laplace có trọng số $m$. Cực đại hóa xấp xỉ bậc hai cục bộ trên toàn bộ không gian hàm $D$ thu được (Bài tập :exref:`ex_convergence-prove-eqref-eq-gan`):

<!--en:ae769464-->
Khi $\gamma \to 0$, biểu thức rút gọn về $\tfrac{\ell'(0)^2}{4|\ell''(0)|} \int (p - q)^2/m \approx 2\,\mathrm{JS}(p, q)$. Khi $\gamma \to \infty$, biểu thức tiệm cận một bội số của bình phương *chuẩn Sobolev đối ngẫu* $\dot H^{-1}(m)$:

<!--en:43a22a09-->
Trên những miền mà $m$ xấp xỉ đều, toán tử $\mathcal{L}_m$ nhân một mode Fourier có số sóng $\omega$ với $m\omega^2$, tức đánh trọng số mode đó bằng $(|\ell''(0)| + \gamma\omega^2)^{-1}$ thay vì $|\ell''(0)|^{-1}$. Do đó, $R_1 + R_2$ đóng vai trò một *bộ lọc thông thấp* trong không gian đặt lên hiệu $p - q$ với thang chiều dài cắt $\sqrt{\gamma / |\ell''(0)|}$ (bằng $2\sqrt{\gamma}$ đối với mất mát logistic). Vì $\nabla_x D$ có thứ nguyên nghịch đảo chiều dài nên $\gamma$ có thứ nguyên bình phương chiều dài và co giãn theo độ phân giải cũng như chuẩn của dữ liệu. Cũng cần lưu ý rằng $R_1 + R_2$ chỉ phạt $\nabla_x D$ trên miền giá của $m = (p+q)/2$; băng qua khoảng không gian trống giữa hai miền giá rời nhau, gradient vẫn dựa vào độ trơn nội tại của mạng nơ-ron phê bình (Bài tập :exref:`ex_convergence-penalized-best-response`).

<!--en:4eb8ea01-->
## Công thức R3GAN

<!--en:67f75286-->
R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024` kết hợp hàm mất mát ghép cặp tương đối tính (`d2l.rpgan_loss_D` và `d2l.rpgan_loss_G` từ :numref:`sec_gan_relativistic`) với cả hai thành phần phạt gradient tâm không $R_1$ và $R_2$.

<!--en:1e671c9a-->
### Lập trình hàm mất mát và hàm phạt

<!--en:ce74f528-->
Để tiện đối sánh, ta cũng lưu `gan_loss_D` và `gan_loss_G` lập trình mất mát phân biệt logistic cổ điển cùng mất mát bộ sinh không bão hòa của :numref:`sec_basic_gan` theo cùng chữ ký hàm `(critic, real, fake)`.

<!--en:afaabf95-->
Hàm phạt trả về bình phương chuẩn gradient đầu vào trên từng mẫu của cả hai batch trước khi nhân thừa số $\gamma/2$. Nó lấy đạo hàm của *tổng* các điểm số phê bình theo batch đầu vào: vì điểm số của mỗi mẫu chỉ phụ thuộc vào đúng hàng dữ liệu của mẫu đó, một lượt lan truyền ngược duy nhất sẽ tính được đồng thời gradient đầu vào cho mọi mẫu (chuẩn hóa batch trộn lẫn các hàng nên sẽ phá vỡ tính chất này). Gradient đầu vào được giữ lại trong đồ thị vi phân tự động để bộ tối ưu tiếp tục lấy đạo hàm của hàm phạt theo các tham số của bộ phê bình, trong khi bản thân các mẫu dữ liệu được giữ cố định như hằng số. Phép lấy đạo hàm lần thứ hai khiến mỗi bước cập nhật bộ phê bình có phạt tốn chi phí xấp xỉ hai lượt lan truyền ngược.

<!--en:8699414f-->
Tham số `create_graph=True` giữ lại đồ thị tính toán của gradient đầu vào cho lần lấy đạo hàm thứ hai, còn `detach` biến các mẫu thành hằng số.

<!--en:a6741bf1-->
Hàm `jax.grad` đặt lên tổng điểm số trả về gradient theo đầu vào; lấy đạo hàm của hàm phạt theo tham số bộ phê bình sẽ lồng thêm một tầng gradient thứ hai ra ngoài, còn `jax.lax.stop_gradient` giữ các mẫu làm hằng số.

<!--en:d053ca34-->
### Các bước cập nhật huấn luyện

<!--en:589072f4-->
Vòng lặp huấn luyện luân phiên thực hiện mỗi người chơi một bước. Hàm `critic_step` đi một bước tối ưu trên mất mát bộ phê bình cộng $\gamma/2$ lần tổng hai hàm phạt (với batch ảnh sinh giữ cố định), rồi trả về giá trị mất mát cùng trung bình batch của bình phương gradient đầu vào tại mẫu thật và mẫu sinh ($R_1$ và $R_2$ trước khi nhân $\gamma/2$) để vòng lặp ghi nhật ký độ dốc của bộ phê bình. Tiếp đó, `generator_step` đi một bước giảm mất mát bộ sinh trước bộ phê bình vừa cập nhật. Đối số nhãn tùy chọn `y` phục vụ bộ phê bình có điều kiện của :numref:`sec_gan_conditional`.

<!--en:240cf81a-->
Các hàm mất mát được khai báo làm đối số tĩnh của những bước biên dịch, nên mỗi cặp hàm mất mát chỉ cần biên dịch một lần, trong khi $\gamma$ là biến theo vết nên có thể đổi giá trị mà không cần biên dịch lại.

<!--en:871700d8-->
### Độ bao phủ mode trên lưới 25 phân phối Gauss

<!--en:bf6d0766-->
Để kiểm nghiệm tác động của $R_1 + R_2$ và xếp hạng cặp lên độ bao phủ mode trong mạng nơ-ron, ta huấn luyện một bộ sinh MLP 3 tầng (tiềm ẩn 64D, hai tầng ẩn gồm 256 đơn vị ReLU) và một bộ phê bình MLP leaky-ReLU 3 tầng trên lưới $5 \times 5$ gồm các phân phối Gauss 2D (khoảng cách lưới $2.0$, độ lệch chuẩn $\sigma = 0.05$). Ta đánh giá 10 000 mẫu sinh bằng bốn thước đo:

<!--en:71d36f1a-->
1. *Số mode được bao phủ*: số lượng mode nhận được ít nhất $1/5$ tỷ phần chia đều ($1/25$) tính trên các mẫu nằm trúng mode.

<!--en:d8335a76-->
2. *Tỷ lệ mẫu trúng mode*: tỷ lệ mẫu nằm trong bán kính $3\sigma = 0.15$ tính từ tâm mode gần nhất ($98.9\%$ đối với phân phối thật).

<!--en:a3a2a7d4-->
3. *Khoảng cách trung bình* tới tâm gần nhất ($\approx 0.06$ đối với phân phối thật).

<!--en:3fa0bf75-->
4. *Độ dốc bộ phê bình* $\mathbb{E}_q[\|\nabla_x D(x')\|^2]$ tính tại các mẫu sinh.

<!--en:5a3e0c32-->
Để chấm điểm đám mây điểm sinh đối chiếu với lưới `centers`, hàm `mode_stats` gán từng mẫu về tâm mode gần nhất rồi trả về số lượng mode được bao phủ, tỷ lệ mẫu nằm trong $3\sigma$ và khoảng cách trung bình tới tâm gần nhất:

<!--en:e66879ba-->
Hàm `train_grid` chạy luân phiên `critic_step` và `generator_step` trong 10 000 bước (kích thước batch 1024) dùng Adam với $\beta_1 = 0$ (theo đúng R3GAN, bởi quán tính mômen bậc nhất dương trong trường vector xoáy có thể thu hẹp miền ổn định) cùng tốc độ học suy giảm theo cosin từ $2 \times 10^{-3}$ xuống $2 \times 10^{-4}$.

<!--en:50f73ea8-->
Ta chạy thí nghiệm kết hợp nhân tố $2 \times 2$ giữa hai hàm mục tiêu (không bão hòa cổ điển `NS` so với ghép cặp `pairing`) và hai mức phạt ($\gamma = 0$ không phạt so với $\gamma = 1$ có $R_1 + R_2$) qua ba hạt giống mỗi nhánh, kèm thêm một nhánh đối chứng giảm chấn quá mức tại $\gamma = 10$.

<!--en:a4879047-->
Bây giờ ta lập bảng `mode_stats` trên 10 000 mẫu sinh của từng lượt chạy đặt cạnh bình phương chuẩn gradient cuối cùng của bộ phê bình $\mathbb{E}_q[\|\nabla_x D(x')\|^2]$:

<!--en:0056605a-->
Vẽ 3000 mẫu sinh từ lượt chạy đầu tiên của mỗi nhánh trong bốn nhánh chính đè lên 25 tâm mode (`grid`) cho thấy trực quan sự khác biệt về độ bao phủ mode:

<!--en:5ab7920e-->
Các kết quả tách bạch rõ vai trò của phạt gradient và mất mát ghép cặp:

<!--en:cd9d7eeb-->
- **Phạt gradient quyết định độ bao phủ mode:** Khi không phạt ($\gamma = 0$), gradient của bộ phê bình giữ độ dốc lớn ($\mathbb{E}_q\|\nabla_x D\|^2 \in [0.7, 17]$) và độ bao phủ mode rất phập phù (rớt xuống còn 12–25 mode tùy hạt giống). Khi bật $R_1 + R_2$ tại $\gamma = 1$, gradient bộ phê bình được giảm chấn đi ba bậc độ lớn ($\sim 10^{-3}$) và mọi lượt chạy đều bao phủ trọn cả 25 mode dưới cả `NS` lẫn `pairing`.

<!--en:93c0b679-->
- **Giảm chấn quá mức khi $\gamma$ lớn:** Tăng $\gamma$ lên $10$ ép bộ phê bình quá phẳng ($\sim 10^{-4}$), làm chậm tốc độ hội tụ đến mức chỉ có 20–30% số mẫu rơi vào bán kính $3\sigma$ quanh các mode sau 10 000 bước.

<!--en:7b9081cb-->
Cuối cùng, kiểm tra đường diễn biến qua các mốc lưu mô hình giải thích vì sao phải hết sức thận trọng khi đọc một đường cong mất mát bộ phê bình êm ả:

<!--en:d6fa9238-->
Trong các lượt chạy có phạt, mất mát của bộ phê bình nằm ngay sát giá trị cân bằng ($2\log 2 \approx 1.39$ cho `NS`, $\log 2 \approx 0.69$ cho `pairing`) ngay từ mốc kiểm tra đầu tiên – lúc mới chỉ có 1–3% mẫu sinh rơi trúng mode – bởi thành phần phạt gradient giữ cho $D(x)$ nhỏ ở khắp mọi nơi. Giá trị mất mát bộ phê bình ở mức cân bằng chỉ cho biết bộ phê bình đang phẳng, chứ hoàn toàn không bảo chứng rằng bộ sinh đã hội tụ.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:f3db6f33-->
Trên mô hình Dirac-GAN hai tham số ($p = \delta_0, q_\theta = \delta_\theta, D_\psi(x) = \psi x$), dòng gradient thời gian liên tục quay tròn với bán kính không đổi, các bước rời rạc đồng thời xoắn ốc bung ra ngoài, còn các bước rời rạc luân phiên bị giam trong một dải bị chặn. Việc trừ đi các thành phần phạt gradient tâm không $R_1 = \frac{\gamma}{2}\mathbb{E}_p[\|\nabla_x D(x)\|^2]$ và $R_2 = \frac{\gamma}{2}\mathbb{E}_q[\|\nabla_{x'} D(x')\|^2]$ đẩy các trị riêng Jacobi sang nửa mặt phẳng trái mở ($\operatorname{Re}(\nu_{1,2}) < 0$) với mọi $\gamma > 0$, giúp điểm cân bằng ổn định mũ cục bộ. Ở lân cận cân bằng, $R_1 + R_2$ hoạt động như một bộ lọc thông thấp không gian trên hiệu $p - q$ với thang chiều dài cắt $2\sqrt{\gamma}$ dưới mất mát logistic, nội suy giữa $2\,\mathrm{JS}(p, q)$ ở các thang lớn và bình phương chuẩn Sobolev đối ngẫu $\|p - q\|_{\dot H^{-1}(m)}^2$ ở các thang mịn. Về mặt thực nghiệm, trên lưới 25 phân phối Gauss, $R_1 + R_2$ tại $\gamma = 1$ giảm chấn độ dốc bộ phê bình đi ba bậc độ lớn và đạt độ bao phủ mode trọn vẹn dưới cả mục tiêu logistic cổ điển lẫn mục tiêu ghép cặp tương đối tính.

<!--en:2294243a-->
## Bài tập

<!--en:6e8d31fd-->
1. [code] **Tính ổn định thời gian rời rạc của Dirac-GAN.** Hạ gradient đồng thời với kích thước bước $h$ ánh xạ $(\theta, \psi) \mapsto (\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$.
    1. Hãy chứng minh rằng tại $\gamma = 0$, ma trận Jacobi của phép cập nhật rời rạc tại $(0, 0)$ có các trị riêng $1 \pm i\,h\,\ell'(0)$ với mô-đun $\sqrt{1 + h^2\ell'(0)^2} > 1$ cho mọi $h > 0$.
    1. Khi $\gamma > 0$, các trị riêng là $1 + h\nu_{1,2}$ với $\nu_{1,2}$ lấy từ :eqref:`eq_gan_dirac_pen`. Hãy chứng minh rằng trong chế độ dưới tới hạn $\gamma < 2\ell'(0)$, phép cập nhật rời rạc ổn định cục bộ ($|1 + h\nu_{1,2}| < 1$) khi và chỉ khi $h < \gamma / \ell'(0)^2$.
    1. Hãy kiểm chứng ngưỡng này tại $\gamma = 0.3$ ($\ell'(0) = \tfrac12$, ngưỡng $h = 1.2$) bằng cách chạy `trajectory(euler_step, (0.1, 0.1), h, 3000, gamma=0.3)` tại $h = 1.1$ và $h = 1.3$.
   :exlabel:`ex_convergence-discrete-simultaneous-update-dirac`

<!--en:1e4201a7-->
1. **Phản hồi tối ưu có phạt trên Dirac-GAN.** Xét $V_\gamma(\theta) = \sup_\psi \{V(\theta, \psi) - \gamma\psi^2\}$ trên Dirac-GAN với $\ell = \log \sigma$.
    1. Hãy chứng minh rằng với $\theta$ nhỏ, độ dốc đạt cực đại là $\psi^\star \approx -\ell'(0)\theta / (2\gamma)$ và $V_\gamma(\theta) = 2\ell(0) + \frac{\ell'(0)^2}{4\gamma}\theta^2 + O(\theta^4)$, khớp với :eqref:`eq_gan_sobolev` khi biết $W_2(\delta_0, \delta_\theta) = |\theta|$.
    1. Bây giờ cho $D$ chạy trên toàn bộ lớp hàm khả vi chịu phạt bởi $\gamma\int m\,\|\nabla_x D\|^2$. Hãy chứng minh rằng với hai khối lượng điểm $p = \delta_0$ và $q_\theta = \delta_\theta$ ($\theta \neq 0$), đại lượng $\sup_D \{V_\ell(D) - R_1 - R_2\} = 2\sup_t \ell(t)$ không phụ thuộc vào $\theta$. Vì sao một bộ phê bình mạng nơ-ron hữu hạn vẫn cung cấp được gradient khác không bắc qua khoảng trống đó?
   :exlabel:`ex_convergence-penalized-best-response`

<!--en:38d187f2-->
1. **Chỉ phạt $R_1$ so với phạt $R_1 + R_2$.** Xét $p = \delta_0$, $q = \delta_1$, $\ell = \log \sigma$ và họ bộ phê bình bậc hai $D_c(x) = -cx^2$ ($c \geq 0$).
    1. Hãy tính $R_1$ và $R_2$ cho $D_c$, rồi chứng minh rằng $V_\ell(D_c) - R_1$ đồng biến tăng ngặt theo $c$ nên không có điểm cực đại hữu hạn.
    1. Hãy chứng minh rằng dưới hàm mất mát bộ sinh không bão hòa $-\log \sigma(D_c(x'))$, độ lớn gradient của bộ sinh tại $x' = 1$ tăng không giới hạn theo $c$, trong khi việc trừ đi cả $R_1 + R_2$ mang lại điểm cực đại hữu hạn $c^\star < 1/(8\gamma)$.
   :exlabel:`ex_convergence-one-sided-penalty`

<!--en:761818a1-->
1. [code] **Cập nhật luân phiên trên Dirac-GAN.** ● Phép cập nhật luân phiên áp dụng $\psi_{k+1} = \psi_k + h\,u_\psi(\theta_k, \psi_k)$ rồi tới $\theta_{k+1} = \theta_k + h\,u_\theta(\theta_k, \psi_{k+1})$.
    1. Hãy tuyến tính hóa phép cập nhật hợp thành tại $(0, 0)$ khi $\gamma = 0$ và chứng minh rằng ma trận Jacobi của nó có định thức bằng $1$, với các trị riêng nằm trên đường tròn đơn vị khi và chỉ khi $h\,\ell'(0) \leq 2$.
    1. Hãy chạy `trajectory(alt_step, (0.1, 0.1), h, 10**5)` tại $\gamma = 0$ cho $h \in \{0.2, 1, 3, 5\}$, ghi lại bán kính nhỏ nhất và lớn nhất trong $10^4$ bước cuối, rồi so sánh với trường hợp $\gamma = 0.3$ tại $h = 0.2$.
   :exlabel:`ex_convergence-alternating-updates`

<!--en:75285a96-->
1. [code] **Giá trị bậc hai cục bộ và phép lọc thông thấp.** ● Đặt $\mathcal{A} = |\ell''(0)|\,m + \gamma\mathcal{L}_m$ với $\mathcal{L}_m D = -\nabla \cdot (m \nabla D)$.
    1. Dùng tích phân từng phần, hãy chứng minh rằng

       $$|\ell''(0)|\int m\,D^2 + \gamma\int m\,\|\nabla_x D\|^2 = \langle D, \mathcal{A}D \rangle$$

       rồi suy ra :eqref:`eq_gan_local_value` bằng cách cực đại hóa dọc theo các tia $t D_0$ và áp dụng bất đẳng thức Cauchy–Schwarz.
    1. Xét $p = \mathcal{N}(0, 1)$ và $q(x) = p(x)(1 + 0.1\sin(\omega x))$. Dùng hàm `penalized_value`, hãy tính tỷ số giữa hàm giá trị có phạt tại $\gamma \in \{0.01, 0.1, 1\}$ và hàm giá trị không phạt tại $\gamma = 0$ ứng với $\omega \in \{0.5, 2, 8\}$, rồi đối chiếu với hệ số suy giảm Fourier khi $m$ đều là $(1 + 4\gamma\omega^2)^{-1}$.
   :exlabel:`ex_convergence-prove-eqref-eq-gan`

<!--en:92f68bc6-->
1. [code] **Động lực học phạt tâm một trên Dirac-GAN.** ● Xét hàm thưởng tuyến tính WGAN $\ell(t) = t$ ($\ell'(0) = 1$) kèm thành phần phạt tâm một $\frac{\gamma}{2}(|\psi| - 1)^2$ trừ khỏi mục tiêu của bộ phê bình.
    1. Hãy chứng minh rằng trường gradient đồng thời không bao giờ triệt tiêu khi $\psi \neq 0$, và tìm các vị trí bộ sinh $\theta$ mà tại đó các giới hạn một phía của trường khi $\psi \to 0^\pm$ bằng không.
    1. Hãy sửa `dirac_field` sang dùng phạt tâm một rồi chạy `trajectory` từ $(1, 1)$ với $h = 0.01$ trong 40 000 bước tại $\gamma = 1$ và $\gamma = 3$, kiểm chứng rằng tại $\gamma = 3$ bộ sinh bị kẹt đứng ở $\theta = 3$.
   :exlabel:`ex_convergence-one-centered-dynamics`

<!--en:7602ff77-->
[Thảo luận](https://d2l.discourse.group/t/36811)

<!--en:dab7527a-->
Động lực học trò chơi minimax và phạt gradient<br>**mô hình Dirac-GAN · trường vector xoáy · xoắn ốc hướng ra và chu trình giới hạn · phạt $R_1$ và $R_2$ tâm không · lọc Sobolev đối ngẫu · R3GAN**

<!--en:8f508d5d-->
::: {.slide title="Sự tồn tại điểm cân bằng so với hội tụ gradient"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:4785a917-->
- **Cực trị tĩnh so với động lực học ghép cặp:** Ở §{num:sec_basic_gan}–§{num:sec_gan_relativistic}, ta giả sử $D$ luôn nằm tại $D^\star$, nhưng trong thực tế cả hai người chơi chỉ đi từng bước gradient nhỏ làm xê dịch mục tiêu của nhau.

<!--en:9ae46741-->
- **Phản ví dụ tối giản (Mescheder và cộng sự, 2018):** Ngay trên trò chơi minimax hai tham số có điểm cân bằng duy nhất tại $(0, 0)$, thực hiện $300$ bước gradient đồng thời ($h = 0.2$) từ $(1, 1)$ lại làm khoảng cách tới $(0, 0)$ **tăng gấp đôi** từ $1.41$ lên $2.87$.

<!--en:60893f85-->
- **Câu hỏi trọng tâm:** Các thành phần phạt tâm không ($R_1, R_2$) làm cho điểm cân bằng ổn định mũ cục bộ bằng cách nào?

<!--en:995a545c-->
::: {.slide title="Dirac-GAN: hệ minimax hai tham số"}

<!--en:501c00ab-->
[Mô hình giải tích tối giản]{.kicker}

<!--en:f42a6077-->
- **Hai tham số vô hướng (Mescheder và cộng sự, 2018):** Dữ liệu thật $p = \delta_0$, bộ sinh $q_\theta = \delta_\theta$ ($q_\theta = p \iff \theta = 0$) và bộ phê bình tuyến tính $D_\psi(x) = \psi x$.

<!--en:f22b439f-->
- **Phản hồi tối ưu gián đoạn:** Với mọi $\theta \neq 0$, cực đại hóa theo $\psi$ đẩy $\psi\theta \to -\infty$, tạo ra hàm giá trị phẳng $\sup_\psi V(\theta, \psi) = \ell(0)$ có độ dốc bằng không.

<!--en:e5cb70a9-->
::: {.slide title="Dòng gradient thời gian liên tục quay trên các đường tròn"}

<!--en:0feff368-->
[Trường vector xoáy]{.kicker}

<!--en:8ca68fe9-->
- **Bảo toàn chính xác bán kính:** Vì vận tốc $\mathbf{u}(\theta, \psi) = \ell'(-\psi\theta)(\psi, -\theta)$ trực giao với $(\theta, \psi)$, ta có $\frac{d}{dt}(\theta^2 + \psi^2) = 0$.

<!--en:045b52f0-->
- **Trị riêng Jacobi thuần ảo:** Tuyến tính hóa tại $(0, 0)$ cho $J = \left(\begin{smallmatrix} 0 & \ell'(0) \\ -\ell'(0) & 0 \end{smallmatrix}\right)$ với các trị riêng $\nu_{1,2} = \pm i\,\ell'(0)$ – một **điểm tâm** tuyến tính có quỹ đạo quay tròn mãi mãi.

<!--en:4484cc5c-->
::: {.slide title="Thời gian rời rạc: xoắn ốc bung ra ngoài so với dải giới hạn"}

<!--en:4b0f8e8a-->
[Hiểm họa khi rời rạc hóa]{.kicker}

<!--en:943ae092-->
- **Các bước Euler đồng thời xoắn ốc ra ngoài với mọi $h > 0$:** Vì $\mathbf{u} \perp (\theta, \psi)$, mọi bước đều làm tăng bán kính (các trị riêng $1 \pm i\,h\,\ell'(0)$ có mô-đun $> 1$).

<!--en:8bbb9d5f-->
- **Các bước luân phiên bảo toàn diện tích:** Hợp thành hai nửa bước $\psi$ và $\theta$ cho ma trận $2 \times 2$ có $\det = 1$, giam giữ các điểm lặp trong một hình vành khăn bị chặn mà không hội tụ.

<!--en:50792677-->
::: {.slide title="Giản đồ pha của dòng không phạt và có phạt"}

<!--en:7c839ab5-->
[Tích phân số]{.kicker}

<!--en:99917632-->
Tích phân Dirac-GAN từ $(\theta_0, \psi_0) = (1, 1)$ (bán kính ban đầu $\sqrt{2} \approx 1.41$) xác nhận cả bốn chế độ động lực:

<!--en:86493375-->
- **Trái (`flow`):** Tích phân RK4 liên tục quay tròn trên đường tròn bán kính $1.41$.

<!--en:92f2c76a-->
- **Giữa (`steps`, $h = 0.2$):** $300$ bước đồng thời xoắn ốc bung ra tới bán kính $2.87$, trong khi $2{,}000$ bước luân phiên quay trong dải $[1.34, 1.42]$.

<!--en:c624dff0-->
- **Phải (`penalized`, $h = 0.2$):** Thêm phạt bộ phê bình tâm không đưa các bước Euler đồng thời hội tụ thẳng về $(0, 0)$ (đạt bán kính $6.5 \times 10^{-4}$ tại $\gamma = 0.3$ và $7 \times 10^{-12}$ tại $\gamma = 1.0$).

<!--en:fee07822-->
::: {.slide title="Phạt gradient tâm không (R₁ và R₂)"}

<!--en:409a615b-->
[Giảm chấn cho bộ phê bình]{.kicker}

<!--en:354c6a88-->
- **Vì sao phạt gradient theo đầu vào?** Tại $q = p$, bộ phê bình tỷ số log tối ưu $D^\star(x) = \log(p/q) = 0$ **hoàn toàn phẳng** ($\nabla_x D^\star = \mathbf{0}$), nên việc phạt $\|\nabla_x D\|^2$ không làm dịch chuyển điểm cân bằng $q = p$.

<!--en:954617e6-->
- **Phạt gộp trên phân phối hỗn hợp:** Cực đại hóa $V_\ell(D) - R_1 - R_2$ trừ đi $R_1 + R_2 = \gamma\,\mathbb{E}_{x \sim m}[\|\nabla_x D(x)\|^2]$.

<!--en:70845e5f-->
::: {.slide title="Trị riêng và ba chế độ tắt dần của dao động tử"}

<!--en:7f8dad08-->
[Dao động tử điều hòa tắt dần]{.kicker}

<!--en:4d678fa7-->
- **Ổn định cục bộ theo hàm mũ với mọi $\gamma > 0$:** $\operatorname{Re}(\nu_{1,2}) < 0$ trên cả ba chế độ dao động tử (dưới tới hạn $0 < \gamma < 2\ell'(0)$, tới hạn $\gamma = 2\ell'(0)$ và quá tới hạn $\gamma > 2\ell'(0)$).

<!--en:8ced3575-->
- **Bẫy giảm chấn quá mức ($\gamma \gg 1$):** Trị riêng chậm $\nu_{\textrm{slow}} \approx -\ell'(0)^2/\gamma \to 0$ làm bộ sinh hội tụ ì ạch khi chọn $\gamma$ quá lớn.

<!--en:8d1e4504-->
::: {.slide title="Hội tụ cục bộ cho mạng nơ-ron và thiết kế hàm phạt"}

<!--en:8ef87564-->
[Tổng quát hóa và quy tắc thiết kế]{.kicker}

<!--en:1d878eae-->
- **Hội tụ mũ cục bộ (Mescheder và cộng sự, 2018):** Ở lân cận $q_{\theta^\star} = p$ nơi $D_{\psi^\star}$ phẳng trên $\operatorname{supp}(p)$, các bước cập nhật đồng thời và luân phiên có $R_1$/$R_2$ đều hội tụ theo hàm mũ.

<!--en:cccd6a7a-->
- **Tâm không ($R_1, R_2$) so với tâm một (WGAN-GP):** WGAN-GP ép độ dốc đơn vị $\|\nabla_x D\| = 1$ ngay cả tại $q = p$. Khi ấy Dirac-GAN không bao giờ tới được gốc tọa độ: nó đỗ lại tại $|\theta| = \gamma$ nếu $\gamma \geq 2$ và quay vòng lặp mãi nếu $\gamma$ nhỏ hơn.

<!--en:8103b8de-->
- **Vì sao $R_1 + R_2$ tốt hơn dùng riêng $R_1$:** Khi ở xa cân bằng ($p = \delta_0, q = \delta_1$), bộ phê bình bậc hai $D_c(x) = -cx^2$ có $R_1 = 0$ tại $x = 0$ và để $c \to \infty$; cộng thêm $R_2$ giúp chặn trên $c^\star < 1/(8\gamma)$.

<!--en:d901e143-->
::: {.slide title="Tác động của hàm phạt lên hàm giá trị cục bộ"}

<!--en:fc6c1469-->
[Khai triển bậc hai và dịch chuyển Gauss]{.kicker}

<!--en:11c219c6-->
Trừ đi $R_1 + R_2 = \gamma\int m\,\|\nabla_x D\|^2$ làm biến đổi phân kỳ mà bộ sinh cực tiểu hóa gần điểm cân bằng như thế nào? Khai triển $\ell(t) \approx \ell(0) + \ell'(0)t - \frac{1}{2}|\ell''(0)|t^2$ đến bậc hai theo $D$ cho ta:

<!--en:29ea9840-->
- **Dịch chuyển Gauss 1D ($p = \mathcal{N}(0, 1)$, $q = \mathcal{N}(\mu, 1)$, bộ phê bình tuyến tính $D(x) = cx$):** Với $\mu$ nhỏ, cực đại hóa $-\ell'(0)\mu c - (|\ell''(0)| + \gamma)c^2$ dưới mất mát logistic ($\ell'(0) = \frac{1}{2}, |\ell''(0)| = \frac{1}{4}$) làm co cả độ dốc tối ưu lẫn giá trị cục bộ đi thừa số $1 + 4\gamma$:
  $$c^\star = -\frac{\mu}{1 + 4\gamma}, \qquad V_\gamma(D^\star) - 2\ell(0) \approx \frac{\mu^2}{4 + 16\gamma}$$

<!--en:3ca8effe-->
::: {.slide title="Tác động của hàm phạt lên hàm giá trị cục bộ (kiểm chứng)" layout="tall-output"}

<!--en:fc6c1469-2-->
[Khai triển bậc hai và dịch chuyển Gauss]{.kicker}

<!--en:b26d963c-->
Giải chính xác trò chơi có phạt trên lưới (tăng Newton theo $D$) rồi đối chiếu với giá trị cục bộ $\mu^2/(4 + 16\gamma)$ và giá trị khi $\gamma$ lớn $\mu^2/(16\gamma)$:

<!--en:51723cc2-->
::: {.slide title="Chuẩn Sobolev đối ngẫu và phép lọc thông thấp không gian"}

<!--en:593d3556-->
[Cách hiểu đa tỷ lệ]{.kicker}

<!--en:97b8be21-->
- **Nội suy giữa JS và chuẩn Sobolev đối ngẫu:** Với $\mathcal{L}_m D = -\nabla \cdot (m\nabla D)$, hàm giá trị cục bộ chuyển tiếp mượt từ $2\,\mathrm{JS}(p, q)$ khi $\gamma \to 0$ sang $\frac{\ell'(0)^2}{4\gamma}\|p - q\|_{\dot{H}^{-1}(m)}^2$ khi $\gamma \to \infty$.

<!--en:882511bf-->
- **Bộ lọc thông thấp không gian:** Làm suy giảm số sóng Fourier $\omega$ theo thừa số $(|\ell''(0)| + \gamma\omega^2)^{-1}$ dưới thang chiều dài cắt $2\sqrt{\gamma}$ ($\gamma$ mang thứ nguyên **bình phương chiều dài**).

<!--en:d7a3e679-->
::: {.slide title="Lập trình hàm phạt R₁ + R₂ khả vi"}

<!--en:ee7e92be-->
[Vi phân tự động bậc cao]{.kicker}

<!--en:068e79da-->
Vì điểm phê bình $D(x_i)$ của mỗi mẫu chỉ phụ thuộc vào hàng $x_i$ (miễn là không dùng chuẩn hóa batch), lấy đạo hàm của tổng $\sum_i D(x_i)$ theo batch đầu vào $x$ sẽ tính được gradient đầu vào $\nabla_{x_i} D(x_i)$ cho mọi mẫu chỉ trong một lượt lan truyền ngược duy nhất:

<!--en:725e9360-->
**Chi phí tính toán:** Giữ gradient đầu vào trong đồ thị vi phân tự động để bộ tối ưu lấy đạo hàm tiếp của $\|\nabla_x D(x)\|^2$ theo tham số bộ phê bình khiến mỗi bước cập nhật bộ phê bình có phạt tốn chi phí xấp xỉ **hai lượt lan truyền ngược**.

<!--en:d2f17ffe-->
::: {.slide title="Hàm bước cập nhật bộ phê bình và bộ sinh của R3GAN" layout="tight"}

<!--en:d05abed0-->
[Công thức huấn luyện trong mã nguồn]{.kicker}

<!--en:192f1bc6-->
R3GAN (Huang và cộng sự, 2024) ghép mất mát ghép cặp tương đối tính (`rpgan_loss_D`, `rpgan_loss_G`) với $R_1 + R_2$. Hàm `critic_step` cập nhật `net_D` trên `loss_D + gamma / 2 * (r1 + r2).mean()` và trả về trung bình batch chưa nhân hệ số của $R_1$ và $R_2$ để ghi nhật ký:

<!--en:1faf0046-->
::: {.slide title="Hàm bước cập nhật bộ phê bình và bộ sinh của R3GAN (tiếp)" layout="tight"}

<!--en:d05abed0-2-->
[Công thức huấn luyện trong mã nguồn]{.kicker}

<!--en:1db90cfe-->
Hàm `generator_step` thực hiện một bước giảm mất mát của bộ sinh trước bộ phê bình hiện tại:

<!--en:043c6037-->
::: {.slide title="Đối chuẩn bao phủ mode: 25 phân phối Gauss trên lưới 5×5"}

<!--en:5e7332f1-->
[Thiết lập thực nghiệm]{.kicker}

<!--en:72c9740d-->
- **Lưới Gauss $5 \times 5$ (khoảng cách $2.0, \sigma = 0.05$):** Bộ sinh MLP ReLU 3 tầng ($64 \to 256 \to 256 \to 2$) và bộ phê bình leaky-ReLU được huấn luyện trong $10{,}000$ bước bằng Adam với **$\beta_1 = 0, \beta_2 = 0.99$**.

<!--en:e5d93ca4-->
- **Thiết kế nhân tố $2 \times 2$ (3 hạt giống mỗi nhánh):** Kết hợp chéo hàm mục tiêu (`NS` so với `pairing`) với mức phạt ($\gamma = 0$ so với $\gamma = 1$), kèm thêm nhánh đối chứng giảm chấn quá mức $\gamma = 10$.

<!--en:5302c065-->
- **Bốn thước đo định lượng:** Số mode được bao phủ (trên tổng $25$), tỷ lệ mẫu trúng mode (trong phạm vi $3\sigma = 0.15$), khoảng cách trung bình tới tâm gần nhất và độ dốc bộ phê bình $\mathbb{E}_q[\|\nabla_x D(x')\|^2]$.

<!--en:14467407-->
::: {.slide title="Kết quả 25 phân phối Gauss: phạt gradient thúc đẩy độ bao phủ" layout="code"}

<!--en:c0b0d553-->
[So sánh định lượng]{.kicker}

<!--en:b3c4d662-->
Đánh giá $10{,}000$ mẫu tại bước $10{,}000$ giúp cô lập vai trò của từng thành phần:

<!--en:e89e817b-->
- **Phạt gradient ($R_1 + R_2$ tại $\gamma = 1$) quyết định độ bao phủ mode:** Khi không phạt ($\gamma = 0$), gradient bộ phê bình giữ độ dốc cao ($\mathbb{E}_q\|\nabla_x D\|^2 \in [0.7, 17]$) và độ bao phủ mode thất thường ($12\text{--}25$ mode). Với $\gamma = 1$, độ dốc bộ phê bình giảm ba bậc độ lớn ($\sim 10^{-3}$) và **mọi lượt chạy đều bao phủ đủ $25$ mode** dưới cả `NS` lẫn `pairing`.

<!--en:9c10ac9f-->
::: {.slide title="Trực quan hóa độ bao phủ mode và hiện tượng quá giảm chấn"}

<!--en:b71a2f41-->
[Phân phối không gian]{.kicker}

<!--en:68eac498-->
- **Có phạt so với không phạt:** Cả hai nhánh $\gamma = 1$ (`NS + R1 + R2` và `pairing + R1 + R2`) đều lấp đầy cả $25$ tâm lưới, trong khi các lượt chạy không phạt làm rớt mode hoặc phân bố mật độ lệch lạc.

<!--en:1293cab6-->
- **Vì sao có các sợi mảnh nối giữa những mode lân cận:** Bộ sinh ReLU liên tục ánh xạ không gian tiềm ẩn Gauss liên thông $\mathcal{N}(0, I_{64})$ thành một mặt liên thông, để lại những cầu nối mỏng giữa các mode.

<!--en:e165e485-->
- **Quá giảm chấn ($\gamma = 10$):** Ép bộ phê bình quá phẳng ($\mathbb{E}_q\|\nabla_x D\|^2 \sim 10^{-4}$) làm chậm quá trình hội tụ, khiến chỉ có $20\text{--}30\%$ mẫu nằm trong bán kính $3\sigma$ quanh mode sau $10{,}000$ bước.

<!--en:7797546c-->
::: {.slide title="Bẫy chẩn đoán: đường mất mát êm ả không bảo chứng điều gì" layout="tall-output"}

<!--en:531426db-->
[Cạm bẫy khi theo dõi huấn luyện]{.kicker}

<!--en:e6a19a5a-->
Đối chiếu tỷ lệ mẫu trúng mode với mất mát bộ phê bình qua cả $8$ mốc kiểm tra (cách đều mỗi $1{,}250$ bước) phơi bày một cạm bẫy giám sát rất dễ mắc:

<!--en:e67e6383-->
**Vì sao mất mát bộ phê bình ở mức cân bằng không chứng nhận sự hội tụ:** Trong mọi lượt chạy có phạt, mất mát bộ phê bình nằm ngay tại giá trị cân bằng lý thuyết ($2\log 2 \approx 1.39$ cho `NS`; $\log 2 \approx 0.69$ cho `pairing`) ngay từ mốc đầu tiên ở bước $1{,}250$ – thời điểm mới chỉ có **$1\text{--}3\%$** mẫu sinh rơi trúng mode. Bởi $R_1 + R_2$ ép $D(x)$ gần như phẳng ở khắp nơi, mất mát cân bằng chỉ xác nhận rằng bộ phê bình đã bị giảm chấn chứ không bao giờ chứng tỏ $q$ đã khớp $p$.

<!--en:2df0d67b-->
::: {.slide title="Kiểm tra khái niệm: động lực học minimax và phạt gradient"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:5cfed2a1-->
Hãy kiểm tra mức độ hiểu bài về động lực học xoáy minimax và phạt gradient tâm không:

<!--en:c1fb0c56-->
1. **Ngưỡng ổn định Euler rời rạc:** Trên Dirac-GAN có phạt với mất mát logistic ($\ell'(0) = \frac{1}{2}$), các trị riêng Jacobi liên tục là $\nu_{1,2} = -\frac{\gamma}{2} \pm i\sqrt{\ell'(0)^2 - \gamma^2/4}$ trong chế độ dưới tới hạn $\gamma < 1$. Kích thước bước tối đa $h$ để các bước Euler rời rạc đồng thời hội tụ ($|1 + h\nu_{1,2}| < 1$) bằng bao nhiêu, và giá trị số cụ thể tại $\gamma = 0.3$ là bao nhiêu?

<!--en:28d5853c-->
2. **Dịch chuyển Gauss có phạt:** Với $p = \mathcal{N}(0, 1)$ và $q = \mathcal{N}(\mu, 1)$ có độ dịch nhỏ $\mu = 0.2$ dưới mất mát logistic, việc đặt $\gamma = 1$ làm co độ dốc bộ phê bình tuyến tính tối ưu $c^\star$ đi bao nhiêu lần so với $\gamma = 0$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:dc114740-->
1. Vì $\nu_1 \nu_2 = |\nu|^2 = \ell'(0)^2$ và $2\operatorname{Re}(\nu) = -\gamma$, ta có $|1 + h\nu|^2 = 1 - h\gamma + h^2\ell'(0)^2 < 1$ ($\iff$) $h < \frac{\gamma}{\ell'(0)^2} = \mathbf{4\gamma}$. Tại $\gamma = 0.3$, các bước Euler đồng thời hội tụ khi **$h < 1.2$**.

<!--en:17ba2658-->
2. Vì $c^\star = -\frac{\mu}{1 + 4\gamma}$, đặt $\gamma = 1$ làm co cả độ dốc bộ phê bình lẫn hàm giá trị bậc hai cục bộ $\frac{\mu^2}{4 + 16\gamma}$ đi một thừa số $1 + 4(1) = \mathbf{5\times}$.

<!--en:3923d6bc-->
::: {.slide title="Kiểm tra khái niệm: động lực học minimax và phạt gradient (tiếp)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:56978812-->
3. **Ghép cặp trên Dirac-GAN:** Thay mất mát logistic đơn mẫu bằng mất mát ghép cặp tương đối tính $\ell(D_\psi(0) - D_\psi(\theta))$ có làm thay đổi trường vector của Dirac-GAN không phạt hay không?

<!--en:23db34b8-->
**Đáp án:**

<!--en:4a9026d1-->
3. **Không.** Vì $D_\psi(0) = 0$, mục tiêu ghép cặp $\ell(D_\psi(0) - D_\psi(\theta)) = \ell(-\psi\theta)$ chỉ sai khác mục tiêu đơn mẫu $\ell(0) + \ell(-\psi\theta)$ đúng hằng số $\ell(0)$, nên tạo ra trường vector xoáy giống hệt nhau.

<!--en:4b595563-->
::: {.slide title="Tóm tắt: động lực học, phạt gradient và R3GAN"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:25042699-->
| Chế độ động lực / cơ chế | Biểu thức toán học | Trị riêng Jacobi / hàm giá trị | Hành vi huấn luyện và vai trò thực tiễn |

<!--en:fb30d42d-->
| **Dòng Dirac-GAN không phạt** | $\dot{\theta} = \psi\ell'(-\psi\theta)$, $\dot{\psi} = -\theta\ell'(-\psi\theta)$ | $\nu_{1,2} = \pm i\,\ell'(0)$ (điểm tâm tuyến tính) | $\frac{d}{dt}(\theta^2 + \psi^2) = 0$; quay trên đường tròn bán kính hằng |

<!--en:d94ca99e-->
| **Bước rời rạc đồng thời** | $(\theta, \psi) \mapsto (\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$ | $1 \pm i\,h\,\ell'(0)$ ($|\lambda| = \sqrt{1 + h^2\ell'(0)^2} > 1$) | Xoắn ốc bung ra ngoài với mọi kích thước bước $h > 0$ |

<!--en:96136fd7-->
| **Bước rời rạc luân phiên** | Nửa bước phê bình $\to$ nửa bước bộ sinh | $\det = 1$; nằm trên đường tròn đơn vị khi $h\ell'(0) \le 2$ | Phép trượt bảo toàn diện tích; quay trong dải bị chặn |

<!--en:3a4d613b-->
| **Phạt tâm không ($R_1, R_2$)** | $R_1 + R_2 = \gamma\,\mathbb{E}_m[\|\nabla_x D(x)\|^2]$ | $\nu_{1,2} = -\frac{\gamma}{2} \pm \sqrt{\frac{\gamma^2}{4} - \ell'(0)^2}$ ($\operatorname{Re} < 0$) | Hội tụ cục bộ theo hàm mũ với mọi $\gamma > 0$ |

<!--en:ca520296-->
| **Giá trị cục bộ có phạt** | $\frac{\ell'(0)^2}{4}\langle p - q, (|\ell''(0)|m + \gamma\mathcal{L}_m)^{-1}(p - q)\rangle$ | Co độ dịch Gauss theo thừa số $1 + 4\gamma$ | Lọc thông thấp $p - q$ dưới thang cắt $2\sqrt{\gamma}$ ($\dot{H}^{-1}(m)$) |

<!--en:d5b411bc-->
| **Công thức R3GAN** | $\operatorname{softplus}(D(x') - D(x)) + \frac{\gamma}{2}(R_1 + R_2)$ | Kết hợp Adam $\beta_1 = 0$ và bỏ BatchNorm | Giảm chấn độ dốc phê bình $1000\times$; phủ đủ cả $25$ mode |
