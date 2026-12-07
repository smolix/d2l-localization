<!--en:b0bebc98-->
# Hàm mục tiêu đối kháng và các phân kỳ

<!--en:f7a226f3-->
Hầu hết các bản lập trình GAN đều cung cấp nhiều hàm mục tiêu huấn luyện có thể hoán đổi cho nhau: mất mát logistic không bão hòa, bình phương tối thiểu (LSGAN), mất mát bản lề (hinge) và mất mát Wasserstein. :numref:`sec_basic_gan` đã phân tích hàm mục tiêu logistic, chỉ ra rằng bộ phân biệt tối ưu của nó khôi phục log tỷ số mật độ $\lambda(x) = \log(p(x)/q(x))$ và giá trị cực tiểu–cực đại của nó là phân kỳ Jensen–Shannon, một đại lượng bị bão hòa ngay khi miền giá của $p$ và $q$ không còn chồng lấp. Những hàm mục tiêu còn lại đo phân kỳ nào? Và khi các mẫu sinh nằm xa dữ liệu, hiện tượng tiêu biến gradient bắt nguồn từ hàm mất mát, kiến trúc bộ phê bình hay từ chính phân kỳ nền tảng?

<!--en:1f477316-->
Mọi hàm mục tiêu trong họ này đều điều chỉnh hoặc các hàm chấm điểm áp lên đầu ra của bộ phê bình, hoặc lớp hàm $\mathcal{T}$ mà trên đó bộ phê bình tối ưu hóa. Các bộ phê bình không ràng buộc đi kèm với mất mát phân loại sẽ tính các phân kỳ $f$, vốn chỉ phụ thuộc vào tỷ số mật độ theo từng điểm $p(x)/q(x)$. Ngược lại, việc ràng buộc bộ phê bình trong một lớp hàm trơn với hàm thưởng tuyến tính sẽ dẫn tới *các độ đo xác suất tích phân* (IPM), chẳng hạn như độ lệch trung bình cực đại (MMD) và khoảng cách Wasserstein-1 ($W_1$), vốn vẫn nhạy với khoảng cách không gian ngay cả khi các miền giá rời nhau. Dưới đây, ta suy dẫn cả hai họ hàm mục tiêu và so sánh hành vi của chúng trên các phân phối Gauss 1D tách rời cũng như một hỗn hợp Gauss 2D.

<!--en:7e9338cb-->
## Khuôn mẫu tổng quát

<!--en:e7777891-->
Trong :numref:`sec_basic_gan`, bộ phê bình nhận $\log \sigma(D(x))$ trên mẫu thật $x \sim p$ và $\log \sigma(-D(x'))$ trên mẫu sinh $x' \sim q$. Thay các số hạng log hợp lý này bằng các hàm thưởng tổng quát $\ell_p$ và $\ell_q$ trên một lớp bộ phê bình $\mathcal{T}$ sẽ cho độ sai khác đối kháng tổng quát:

<!--en:3f48aaea-->
Đặt $\ell_p(t) = \log \sigma(t)$ và $\ell_q(t) = \log \sigma(-t)$ với $\mathcal{T}$ không ràng buộc sẽ khôi phục lại $2\,\mathrm{JS}(p, q) - 2\log 2$. Xuyên suốt mục này, bộ phê bình cực đại hóa tổng kỳ vọng hàm thưởng (tương đương với việc cực tiểu hóa đối dấu của hàm thưởng, mà ta gọi là mất mát bộ phê bình).

<!--en:25de18c5-->
:numref:`tab_gan_objective_families` sắp xếp các hàm mục tiêu của chương theo hai trục: liệu bộ phê bình chấm điểm từng mẫu riêng lẻ hay từng cặp mẫu thật–sinh, và liệu lớp bộ phê bình $\mathcal{T}$ không bị ràng buộc hay được điều chuẩn.

<!--en:8659ed60-->
:Phân loại các hàm mục tiêu đối kháng theo đầu vào của bộ phê bình và ràng buộc lớp hàm.

<!--en:75ec0b3e-->
| | bộ phê bình không ràng buộc | bộ phê bình có ràng buộc hoặc có phạt |

<!--en:e56c1697-->
| **bộ phê bình đơn mẫu** | các mất mát phân loại (logistic, bình phương tối thiểu, bản lề) $\to$ phân kỳ $f$ của $p/q$ | hàm thưởng tuyến tính trên quả cầu RKHS (MMD) hoặc quả cầu Lipschitz ($W_1$); mất mát bản lề kèm chuẩn hóa phổ |

<!--en:5c5dbbe8-->
| **bộ phê bình theo cặp** | mất mát ghép cặp tương đối tính (RpGAN, :numref:`sec_gan_relativistic`) | mất mát ghép cặp kèm lượng phạt gradient tâm không $R_1 + R_2$ (R3GAN, :numref:`sec_gan_convergence`, :numref:`sec_dcgan`) |

<!--en:eced794a-->
Lưu ý rằng với mọi bộ phê bình cố định $T$, kỳ vọng bên trong :eqref:`eq_gan_template` là tuyến tính theo phân phối $q$. Vì cận trên đúng của một họ phiếm hàm tuyến tính là hàm lồi, $d(p, q)$ luôn lồi theo độ đo xác suất $q$ khi cố định $p$. Tuy nhiên, do tập hợp các phân phối $\{q_\theta\}$ được tham số hóa bởi mạng nơ-ron $G_\theta$ không phải là tập lồi, tính lồi trong không gian phân phối không kéo theo tính lồi theo tham số $\theta$ của bộ sinh (Bài tập :exref:`ex_objectives-convexity-parameterization`).

<!--en:88d4aba8-->
## Mất mát phân loại và phân kỳ $f$

<!--en:9947de54-->
### Ví dụ hai kết cục

<!--en:5eed8745-->
Xét một không gian kết cục nhị phân (mặt ngửa và mặt sấp) với phân phối dữ liệu $p = (\tfrac34, \tfrac14)$ và phân phối bộ sinh $q = (\tfrac14, \tfrac34)$, được lấy mẫu với xác suất tiên nghiệm bằng nhau $\tfrac12$. Khi biết một kết cục, xác suất hậu nghiệm Bayes để kết cục đó đến từ $p$ là $\eta = p/(p + q)$, bằng $\tfrac34$ đối với mặt ngửa và $\tfrac14$ đối với mặt sấp. Một dự đoán mù ($D = 0$) luôn dự đoán $\tfrac12$ bất kể kết cục là gì. Mức giảm mất mát kỳ vọng nhờ quan sát được kết cục phụ thuộc vào hàm mất mát phân loại:

<!--en:0ff1989c-->
- *Mất mát log*: dự đoán tối ưu $\eta$ đạt entropy nhị phân $H_b(\tfrac34) = 0.562$ nat so với $\log 2 = 0.693$ nat khi đoán mù, tiết kiệm được $0.131\text{ nats} = \mathrm{JS}(p, q)$.

<!--en:edfdd385-->
- *Sai số bình phương* trên xác suất: dự đoán $\eta$ đạt mất mát kỳ vọng $\tfrac34 \cdot \tfrac14 = \tfrac{3}{16}$ so với $\tfrac14$ khi dự đoán $\tfrac12$, tiết kiệm được $\tfrac{1}{16}$.

<!--en:998eb833-->
- *Mất mát bản lề* trên điểm số $t$: các điểm số tối ưu $t = +1$ (mặt ngửa) và $t = -1$ (mặt sấp) đạt mất mát kỳ vọng $2 \cdot \tfrac14 = \tfrac12$ so với $1$ tại $t = 0$, tiết kiệm được $\tfrac12 = \mathrm{TV}(p, q) = \tfrac12 \sum |p - q|$.

<!--en:c3cf71c3-->
Mỗi hàm mất mát gán một giá trị phân kỳ không âm khác nhau cho cùng một cặp $(p, q)$ dựa trên cùng xác suất hậu nghiệm $\eta$. Bây giờ ta sẽ chứng minh rằng mọi hàm mất mát phân loại dựa trên lề đều xác định một phân kỳ $f$.

<!--en:470f8b73-->
### Độ chênh rủi ro Bayes

<!--en:20c50e8f-->
Các hàm mất mát phân loại đối xứng áp dụng cùng một hàm thưởng lề $\ell$ lên $D(x)$ đối với mẫu thật và lên $-D(x')$ đối với mẫu sinh ($\ell_p(t) = \ell(t)$, $\ell_q(t) = \ell(-t)$):

<!--en:28a91d63-->
Ở đây điểm số có dấu $t$ ($+D(x)$ trên dữ liệu thật và $-D(x')$ trên dữ liệu sinh) chính là *lề* phân loại. Tại mỗi điểm $x$, ta có $p(x)\ell(t) + q(x)\ell(-t) = 2m(x)\big[\eta(x)\ell(t) + (1 - \eta(x))\ell(-t)\big]$, trong đó $m = (p+q)/2$ và $\eta(x) = p(x)/(p(x)+q(x))$. Mất mát kỳ vọng tối thiểu theo từng điểm tại xác suất hậu nghiệm $\eta$ là *rủi ro Bayes có điều kiện*:

<!--en:d1b97b41-->
Là cận dưới đúng của các hàm affine theo $\eta$, hàm $L(\eta)$ lõm trên đoạn $[0, 1]$. Một bộ phê bình hằng ($t = 0$) đạt mức rủi ro $L(\tfrac12)$. Lượng rủi ro giảm được nhờ quan sát $x$ được gọi là *độ chênh rủi ro Bayes*:

<!--en:ebfced29-->
đại lượng quyết định giá trị tối ưu $\sup_D V_\ell(D) = 2\Delta_\ell(p, q) - 2L(\tfrac12)$. Theo bất đẳng thức Jensen và $\mathbb{E}_m[\eta] = \tfrac12$, ta luôn có $\Delta_\ell(p, q) \geq 0$.

<!--en:0e2a300a-->
### Độ chênh rủi ro Bayes dưới dạng phân kỳ $f$

<!--en:6fef01ab-->
Nhắc lại từ :numref:`sec_mdl-f-divergences` rằng một phân kỳ $f$ lấy trung bình một hàm lồi $f$ (với $f(1) = 0$) của tỷ số mật độ $\rho(x) = p(x)/q(x)$ theo phân phối $q$: $D_f(p \,\|\, q) = \mathbb{E}_{x \sim q}[f(\rho(x))]$.

<!--en:8f70fb36-->
**Mệnh đề.** *Nếu rủi ro Bayes có điều kiện $L$ hữu hạn trên $[0, 1]$, thì*

<!--en:23e6a157-->
*trong đó $f$ là hàm lồi trên $[0, \infty)$ với $f(1) = 0$.*

<!--en:d3aa66ae-->
**Chứng minh.** Thay $u = \rho = p/q$ ta được $m = q\,(u+1)/2$ và $\eta = u/(u+1)$, do đó

<!--en:c8ed785d-->
và đưa $L(\tfrac12) = \int q\, L(\tfrac12)$ vào trong dấu tích phân sẽ thu được $\Delta_\ell(p, q) = \mathbb{E}_q[f(\rho)]$. Viết hàm lõm $L(v) = \inf_j \{\alpha_j v + \beta_j\}$ dưới dạng bao dưới của các tiếp tuyến của nó cho thấy $(u+1)L(u/(u+1)) = \inf_j \{\alpha_j u + \beta_j(u+1)\}$ là hàm lõm theo $u$; suy ra $f(u)$ là hàm lồi và $f(1) = L(\tfrac12) - L(\tfrac12) = 0$. $\blacksquare$

<!--en:891a5aec-->
Như vậy, mọi mất mát phân loại đối xứng với bộ phê bình không ràng buộc đều tính một phân kỳ $f$, và bộ phê bình tối ưu $D^\star(x)$ của nó là một *hàm liên kết* đơn điệu theo log tỷ số mật độ $\lambda(x) = \log(p(x)/q(x))$.

<!--en:1c965359-->
### Phân kỳ của các mất mát phân loại thường gặp

<!--en:0fa5b553-->
:numref:`tab_gan_loss_divergences` tóm tắt bốn hàm mất mát phân loại tiêu chuẩn, rủi ro Bayes có điều kiện $L(\eta)$, độ chênh rủi ro Bayes $\Delta_\ell(p, q)$, hàm liên kết bộ phê bình tối ưu $D^\star(\lambda)$ và các hàm mất mát bộ sinh thực tế được dùng kèm với chúng.

<!--en:aa607e3f-->
:Các mất mát phân loại với bộ phê bình không ràng buộc: mất mát lề $-\ell(t)$, rủi ro Bayes $L(\eta)$, độ chênh rủi ro Bayes $\Delta_\ell(p, q)$, hàm liên kết bộ phê bình tối ưu $D^\star(\lambda)$ và mất mát bộ sinh thực tế trên $D = D(x')$.

<!--en:e7af48ed-->
| mất mát | mất mát lề $-\ell(t)$ | rủi ro Bayes $L(\eta)$ | độ chênh $\Delta_\ell(p,q)$ | liên kết bộ phê bình tối ưu | mất mát bộ sinh |

<!--en:62955b4c-->
| logistic | $\log(1 + e^{-t})$ | $H_b(\eta)$ | $\mathrm{JS}(p,q)$ | $\lambda$ | $-\log \sigma(D)$ |

<!--en:6ddefe3f-->
| bình phương tối thiểu (LSGAN) | $\tfrac14 (1 - t)^2$, $t = 2D - 1$ | $\eta(1-\eta)$ | $\tfrac{1}{8}\int \frac{(p-q)^2}{p+q}$ | $\sigma(\lambda)$ | $\tfrac12 (D - 1)^2$ |

<!--en:b68a0e1d-->
| bản lề bình phương | $\max(0, 1 - t)^2$ | $4\eta(1-\eta)$ | $\tfrac{1}{2}\int \frac{(p-q)^2}{p+q}$ | $\tanh(\lambda/2)$ | $-D$ |

<!--en:18a93d8b-->
| bản lề | $\max(0, 1 - t)$ | $2\min(\eta, 1-\eta)$ | $\mathrm{TV}(p,q)$ | $\operatorname{sign} \lambda$ | $-D$ |

<!--en:6388f2dc-->
Trong LSGAN :cite:`Mao.Li.Xie.ea.2017`, bộ phê bình hồi quy về các mục tiêu $1$ (thật) và $0$ (giả); dưới phép đổi biến $t = 2D - 1$, cách này tương ứng với mất mát lề bình phương $\tfrac14(1 - t)^2$ và tính một phần tư phân kỳ Vincze–Le Cam $\chi^2(p \,\|\, m) = \tfrac12 \int (p-q)^2/(p+q)$. Mất mát bản lề :cite:`Lim.Ye.2017` tính độ biến thiên toàn phần $\mathrm{TV}(p, q) = \tfrac12 \int |p - q|$, và bộ phê bình tối ưu của nó xuất ra $\operatorname{sign} \lambda$ (với mọi giá trị trong $[-1, 1]$ đều tối ưu tại $\eta = \tfrac12$). Mất mát bản lề bình phương dùng chung lề bản lề và hàm mục tiêu bộ sinh $-D(x')$, nhưng hàm liên kết trơn $\tanh(\lambda/2)$ của nó giữ lại độ lớn của $\lambda$. Trong thực tế, mỗi mất mát đều đi kèm một hàm mục tiêu bộ sinh không bão hòa (cột cuối cùng) có chung điểm cân bằng $q = p$.

<!--en:cc8ec623-->
### Cận biến phân Fenchel–Young ($f$-GAN)

<!--en:e84895f9-->
Vì :eqref:`eq_gan_margin` áp dụng cùng một hàm thưởng cho $D$ và $-D$, rủi ro Bayes của nó thỏa mãn $L(\eta) = L(1 - \eta)$, nên mọi độ chênh phân loại $\Delta_\ell(p, q)$ đều đối xứng theo $p$ và $q$, đồng thời bị chặn trên bởi $L(\tfrac12)$ (Bài tập :exref:`ex_objectives-divergences-a-loss-can-reach`). Để đạt được các phân kỳ $f$ bất đối xứng hoặc không bị chặn chẳng hạn như phân kỳ KL thuận $D_{\textrm{KL}}(p \,\|\, q)$, ta cần các hàm thưởng bất đối xứng $\ell_p \neq \ell_q$.

<!--en:4a6bb0e7-->
Gọi $f^*(t) = \sup_u \{ut - f(u)\}$ là *liên hợp lồi* của hàm sinh phân kỳ lồi $f$. Theo bất đẳng thức Fenchel–Young, $f(u) \geq ut - f^*(t)$ với mọi $u, t$, và dấu bằng xảy ra khi $t = f'(u)$. Đặt $u = \rho(x) = p(x)/q(x)$ cùng $t = T(x)$ rồi lấy kỳ vọng theo $q$ (sử dụng $\mathbb{E}_q[\rho\, T] = \mathbb{E}_p[T]$) ta thu được cận dưới biến phân của $f$-GAN :cite:`Nowozin.Cseke.Tomioka.2016` (:numref:`sec_mdl-f-gan-dual`):

<!--en:9e3d719f-->
Biểu thức này khớp với khuôn mẫu :eqref:`eq_gan_template` khi đặt $\ell_p(t) = t$ và $\ell_q(t) = -f^*(t)$, đồng thời đạt dấu bằng chặt tại bộ phê bình tối ưu $T^\star(x) = f'(\rho(x))$ (Bài tập :exref:`ex_objectives-variational-bound-eqref-eq`). Đối với phân kỳ KL thuận, $f(u) = u \log u$ có liên hợp lồi $f^*(t) = e^{t-1}$ và bộ phê bình tối ưu $T^\star(x) = 1 + \log \rho(x) = 1 + \lambda(x)$.

<!--en:868e7e2f-->
### Kiểm chứng thực nghiệm các hàm liên kết của bộ phê bình

<!--en:55a85e78-->
Bây giờ ta kiểm chứng rằng các bộ phê bình được huấn luyện dưới hàm mục tiêu logistic, bình phương tối thiểu, bản lề và KL thuận thực sự học được các hàm liên kết lý thuyết tương ứng theo $\lambda(x)$: $\lambda$, $\sigma(\lambda)$, $\operatorname{sign} \lambda$ và $1 + \lambda$. Ta định nghĩa $p$ là hỗn hợp đều của ba phân phối Gauss 2D và xây dựng một hỗn hợp 3 thành phần nhiễu loạn $q$ để $\lambda(x)$ được biết dưới dạng giải tích tại mọi điểm.

<!--en:78b24c83-->
Trên một lưới cố định, phép cầu phương cho giá trị $\mathrm{JS}(p, q)$ với mọi hỗn hợp $q$ có dạng này. Ở đoạn sau của mục này, chính hàm này sẽ chấm điểm bộ sinh đang huấn luyện sau mỗi bước cập nhật.

<!--en:81188469-->
Phân phối $q$ đặt thủ công này chỉ cách dữ liệu vài phần trăm nat, tương đương mức sai lệch mà bộ sinh gặp phải ở giai đoạn cuối quá trình huấn luyện. Bộ phê bình là một mạng ReLU rò rỉ nhỏ có hai tầng ẩn gồm 64 đơn vị.

<!--en:48ec9dd4-->
Mỗi hàm mất mát được lưu thành một cặp gồm mất mát của bộ phê bình và mất mát của bộ sinh trong :numref:`tab_gan_loss_divergences`, cả hai đều được viết trên điểm số `r` của bộ phê bình đối với batch thật và `f` đối với batch sinh.

<!--en:b921cfd1-->
Một hàm liên kết mô tả phản hồi tốt nhất đối với phân phối cố định $q$, nên ta huấn luyện một bộ phê bình mới đối với $q$ đặt thủ công dưới ba hàm mất mát trong bảng, cùng bộ phê bình thứ tư nhằm cực đại hóa cận KL thuận $\mathbb{E}_p[T] - \mathbb{E}_q[e^{T-1}]$.

<!--en:08179a25-->
Ta đánh giá từng bộ phê bình đã huấn luyện tại 300 điểm lấy từ $p$ và 300 điểm lấy từ $q$, rồi vẽ đầu ra của nó theo log tỷ số mật độ thực $\lambda(x)$ bên cạnh hàm liên kết lý thuyết (đường nét đứt).

<!--en:3b107ff7-->
Cả bốn mạng đều bám sát các hàm liên kết lý thuyết dự đoán theo $\lambda(x)$: hàm đồng nhất $\lambda$, hàm sigmoid $\sigma(\lambda)$, hàm bậc thang $\operatorname{sign} \lambda$ và hàm đồng nhất dịch chuyển $1 + \lambda$. Lưu ý độ phân tán rộng hơn của bộ phê bình bản lề quanh vùng $\lambda = 0$, nơi mọi đầu ra trong đoạn $[-1, 1]$ đều đạt rủi ro có điều kiện tối thiểu.

<!--en:6cad5a0b-->
## Độ đo xác suất tích phân

<!--en:ebe34999-->
Trong khi các phân kỳ $f$ kết hợp bộ phê bình không ràng buộc với hàm thưởng phi tuyến, *các độ đo xác suất tích phân* (IPM) sử dụng hàm thưởng tuyến tính $\ell_p(t) = t$ và $\ell_q(t) = -t$ đồng thời giới hạn bộ phê bình trong một lớp hàm đối xứng $\mathcal{F}$ (:numref:`sec_mdl-ipm-mmd`):

<!--en:985bbdcf-->
Nếu không đặt ràng buộc lên $\mathcal{F}$, việc nhân $T$ với một hằng số dương tùy ý sẽ đẩy hiệu hai kỳ vọng tiến tới $+\infty$ bất cứ khi nào $p \neq q$. Khi $\mathcal{F}$ gồm các hàm trơn, $d_{\mathcal{F}}(p, q)$ phụ thuộc vào hình học không gian của $\mathcal{X}$ thay vì chỉ phụ thuộc vào tỷ số theo từng điểm $p(x)/q(x)$.

<!--en:237826fe-->
### Độ lệch trung bình cực đại (MMD)

<!--en:9ee89f9c-->
Cho một hàm hạt nhân xác định dương $k(x, x')$, chẳng hạn hàm hạt nhân RBF Gauss $k(x, x') = \exp(-\|x - x'\|^2/(2s^2))$ với bề rộng băng thông $s$, việc chọn $\mathcal{F}$ là quả cầu đơn vị của không gian Hilbert hạt nhân tái tạo (RKHS) gắn với $k$ sẽ dẫn đến *độ lệch trung bình cực đại* :cite:`Gretton.Borgwardt.Rasch.ea.2012` (:numref:`sec_mdl-ipm-mmd`), mà bình phương của nó có dạng đóng theo các kỳ vọng hạt nhân theo cặp:

<!--en:77f3fd92-->
Hàm kiểm định tối ưu (sai khác một hệ số tỷ lệ) là *hàm chứng nhân* $w(x) = \mathbb{E}_{\tilde x \sim p}[k(x, \tilde x)] - \mathbb{E}_{\tilde x' \sim q}[k(x, \tilde x')]$, đo hiệu số giữa độ tương đồng trung bình của một điểm với $p$ và độ tương đồng trung bình của nó với $q$. Vì :eqref:`eq_gan_mmd2` không cần mạng bộ phê bình, bộ sinh có thể trực tiếp cực tiểu hóa ước lượng mẫu hữu hạn không chệch `mmd2_unbiased` (hàm này cũng được dùng trong :numref:`sec_dcgan` để tính KID).

<!--en:3822fbdf-->
### Khoảng cách Wasserstein-1 ($W_1$)

<!--en:730a3889-->
Chọn $\mathcal{F}$ là lớp các hàm *1-Lipschitz* ($|T(x) - T(y)| \leq \|x - y\|$ với mọi $x, y$) sẽ thu được khoảng cách *Wasserstein-1* (hay khoảng cách *vận chuyển đất*) thông qua đối ngẫu Kantorovich–Rubinstein (:numref:`sec_mdl-optimal-transport`):

<!--en:58e2ba42-->
trong đó $\Pi(p, q)$ là tập hợp các kế hoạch vận chuyển đồng thời có các phân phối biên là $p$ và $q$. Bộ phê bình 1-Lipschitz tối ưu (gọi là *thế vị Kantorovich*) có chuẩn gradient bằng đơn vị dọc theo các tia vận chuyển tối ưu từ $q$ đến $p$. Trong không gian 1D, $W_1(p, q) = \int_{-\infty}^\infty |F_p(t) - F_q(t)|\,dt$, nên tịnh tiến một phân phối đi một đoạn $\mu$ cho $W_1(p, q) = |\mu|$ với độ dốc đơn vị không đổi ở mọi khoảng cách tách biệt.

<!--en:db599f66-->
Trong không gian nhiều chiều hơn, các mạng GAN Wasserstein (WGAN) xấp xỉ ràng buộc 1-Lipschitz trên mạng nơ-ron bộ phê bình $T$ qua ba cơ chế chính:

<!--en:1a69e02c-->
1. *Cắt ngưỡng trọng số* :cite:`Arjovsky.Chintala.Bottou.2017` kẹp các trọng số vào đoạn $[-c, c]$, áp đặt tính $\kappa$-Lipschitz với hằng số $\kappa$ phụ thuộc kiến trúc nhưng phải đánh đổi bằng việc làm hẹp dung lượng biểu diễn.

<!--en:2fc08a11-->
2. *Lượng phạt gradient* (WGAN-GP) :cite:`Gulrajani.Ahmed.Arjovsky.ea.2017` cộng thêm $\gamma\,\mathbb{E}[(\|\nabla_x T(\tilde x)\| - 1)^2]$ tại các điểm nội suy ngẫu nhiên $\tilde x = u x + (1-u)x'$ giữa mẫu thật và mẫu sinh.

<!--en:7f48a98e-->
3. *Chuẩn hóa phổ* :cite:`Miyato.Kataoka.Koyama.ea.2018` chuẩn hóa từng ma trận trọng số theo giá trị kỳ dị lớn nhất $\sigma_{\max}(W)$ của nó, qua đó chặn hằng số Lipschitz của mọi tầng tuyến tính bởi $1$.

<!--en:0191e76e-->
Hãy để ý rằng mất mát bản lề đóng vai trò cầu nối giữa hai họ hàm mục tiêu: khi $|D(x)| \leq 1$, các hàm thưởng của nó là tuyến tính, nên bộ phê bình bản lề không ràng buộc tương ứng với IPM trên lớp các hàm bị chặn bởi $|D(x)| \leq 1$ (tính $2\,\mathrm{TV}(p, q) - 2$). Kết hợp mất mát bản lề với chuẩn hóa phổ (giúp $D$ vừa bị chặn vừa thỏa mãn tính $\kappa$-Lipschitz, như trong SAGAN và BigGAN) tạo ra một bộ phê bình có giá trị tăng tuyến tính theo $\kappa\,W_1$ cho tới khoảng cách tách biệt $2/\kappa$ trước khi bão hòa.

<!--en:2ffc5766-->
### Độ phức tạp mẫu trong không gian nhiều chiều

<!--en:63570ae4-->
MMD dùng hàm hạt nhân cố định và $W_1$ thực nghiệm khác biệt gay gắt về độ phức tạp mẫu: ước lượng không chệch của $\mathrm{MMD}^2$ hội tụ với tốc độ độc lập với số chiều $O(n^{-1/2})$ :cite:`Gretton.Borgwardt.Rasch.ea.2012` (mặc dù bản thân đại lượng cần ước lượng, tức $\mathrm{MMD}^2$ của một độ dịch chuyển cho trước dưới hàm hạt nhân cố định, có thể nhỏ dần khi số chiều tăng lên :cite:`Ramdas.Reddi.Poczos.ea.2015`), trong khi khoảng cách $W_1$ thực nghiệm thay thế trực tiếp trong không gian có số chiều $d_x > 2$ chịu lời nguyền số chiều với tốc độ $O(n^{-1/d_x})$ :cite:`Weed.Bach.2019`. Trong khi đó, các ước lượng phân kỳ $f$ biến phân có thể gặp phương sai rất lớn khi $\rho = p/q$ lớn: chẳng hạn trong cận đối ngẫu KL thuận, phương sai của $e^{T^\star(x') - 1} = \rho(x')$ theo phân phối $q$ bằng $\chi^2(p \,\|\, q)$, đại lượng có thể phân kỳ ngay cả khi $D_{\textrm{KL}}(p \,\|\, q) < \infty$ (Bài tập :exref:`ex_objectives-estimation-and-dimension`).

<!--en:fee94940-->
## Gradient ở xa và ở gần dữ liệu

<!--en:f83e453c-->
### Độ dốc phân kỳ theo khoảng cách tách biệt

<!--en:8cdbd260-->
Để thấy các phân kỳ quần thể ứng xử ra sao khi hai phân phối tách xa nhau, hãy xét $p = \mathcal{N}(0, 1)$ và $q = \mathcal{N}(\mu, 1)$ theo hàm của khoảng cách tách biệt $\mu > 0$. Ở đây $W_1(p, q) = \mu$ có đạo hàm hằng bằng $1$, $\mathrm{JS}(p, q)$ tính được bằng tích phân số, còn $\mathrm{MMD}^2(p, q)$ dưới hàm hạt nhân RBF Gauss có bề rộng băng thông $s$ nhận tích phân Gauss chính xác:

<!--en:26b9c8c2-->
có đạo hàm theo $\mu$ đạt cực đại tại $\mu = \sqrt{s^2 + 2}$ ($\approx 4.2$ khi $s = 4$) trước khi suy giảm theo $e^{-\mu^2/(2(s^2+2))}$.

<!--en:3a678a95-->
Như thể hiện trên đồ thị và trong :numref:`fig_gan_critics_separated`, đạo hàm của $\mathrm{JS}(p, q)$ giảm hơn hai bậc độ lớn ngay tại $\mu = 7$ ($0.0013$ so với $0.20$ tại $\mu = 1$) và xuống tới $1.5 \times 10^{-22}$ tại $\mu = 20$. Ngược lại, $W_1$ duy trì độ dốc đơn vị ở mọi khoảng cách, còn $\mathrm{MMD}^2$ giữ được gradient mạnh cho đến những khoảng cách tách biệt cùng cỡ với bề rộng băng thông hạt nhân $s$.

<!--en:edb4e05b-->
![Các bộ phê bình tối ưu khi $p$ (màu lam) và $q$ (màu cam) có miền giá rời nhau. Trái: bộ phê bình JS tối ưu $\log(p/q)$ nhận giá trị $+\infty$ trên $\operatorname{supp}(p)$ và $-\infty$ trên $\operatorname{supp}(q)$, với độ dốc bằng không trên cả hai miền. Giữa: thế vị Kantorovich của $W_1$ là một đường dốc tuyến tính có hệ số góc bằng đơn vị. Phải: hàm chứng nhân MMD $\mathbb{E}_p[k(x, \cdot)] - \mathbb{E}_q[k(x, \cdot)]$ là hiệu trơn của hai gò hạt nhân có phần đuôi nghiêng dần về phía $p$.](../img/mdl-gan-critics-separated.svg)

<!--en:98df1a64-->
### Bộ phê bình được huấn luyện từ khởi đầu tách biệt

<!--en:77f76371-->
Các đường cong phân kỳ lý thuyết giả định bộ phê bình đạt tối ưu trên toàn bộ không gian hàm đo được. Trong thực tế, bộ phê bình chỉ là một mạng nơ-ron hữu hạn được huấn luyện vài bước cho mỗi lần cập nhật bộ sinh. Để kiểm tra hành vi của các bộ phê bình được huấn luyện từ điểm khởi tạo ở xa, ta khớp một bộ sinh vị trí 1D $q_\theta = \mathcal{N}(\theta, 1)$ ($x' = \theta + z$) xuất phát từ $\theta_0 = 6$ tới $p = \mathcal{N}(0, 1)$, cập nhật $\theta$ bằng hạ gradient ngẫu nhiên thuần túy (để độ lớn bước nhảy phản ánh trực tiếp độ lớn gradient) đối đầu với một bộ phê bình ReLU có 2 tầng ẩn được cập nhật 5 lần cho mỗi bước của bộ sinh.

<!--en:fcc72060-->
Hàm `train_shift` thực hiện năm bước cập nhật Adam cho bộ phê bình ứng với mỗi bước của bộ sinh nhằm giữ bộ phê bình ở gần phản hồi tốt nhất của nó. Bộ sinh thực hiện các bước gradient thuần túy với tốc độ học $0.01$: thuật toán Adam sẽ chuẩn hóa lại mọi bước nhảy về xấp xỉ tốc độ học của nó và làm che khuất độ lớn thực sự của gradient, vốn là đại lượng ta muốn quan sát. Hàm ghi lại $\theta$ cùng gradient của bộ sinh tại mỗi bước. Tham số `gp` dương sẽ cộng thêm lượng phạt gradient vào mất mát bộ phê bình, và `one_sided=True` chỉ phạt các độ dốc lớn hơn một theo $\max(0, |T'| - 1)^2$; khi đặt `critic_loss` bằng `None`, bộ sinh trực tiếp cực tiểu hóa `gen_loss` trên hai batch.

<!--en:7dc1085e-->
Ta so sánh sáu cấu hình qua ba hạt giống ngẫu nhiên cho mỗi cấu hình: logistic bão hòa, logistic không bão hòa, bản lề, WGAN-GP ($\gamma = 10$, lượng phạt hai phía $(|T'| - 1)^2$), WGAN-GP với lượng phạt một phía $\max(0, |T'| - 1)^2$ và MMD dùng băng thông trung vị. Với mỗi lần chạy, ta báo cáo độ lớn gradient trung vị của bộ sinh trong 100 bước đầu tiên, quỹ đạo của $\theta$, bước *chạm đích* (bước đầu tiên mà $|\theta| < 0.5$) và độ lệch *xa nhất* $\max |\theta|$ sau khi chạm đích.

<!--en:17eacacf-->
Kết quả làm sáng tỏ sự khác biệt giữa các bộ phê bình nơ-ron thực tế với các nghiệm tối ưu lý thuyết không ràng buộc:

<!--en:6ddf4f87-->
- **Logistic bão hòa so với không bão hòa:** Giống như trong :numref:`sec_basic_gan`, gradient của bộ sinh bão hòa cực kỳ nhỏ ($\sim 0.01$) và $\theta$ hầu như không nhúc nhích từ $6.0$ xuống $5.76$, trong khi bộ sinh không bão hòa nhận được gradient mạnh ($\sim 3$) và chạm tới đích trước bước 400.

<!--en:a555fb01-->
- **Bộ phê bình bản lề:** Mặc dù bộ phê bình bản lề tối ưu theo lý thuyết $\operatorname{sign} \lambda$ có độ dốc bằng không bên trong cả hai đám mây, một mạng MLP dùng ReLU hữu hạn vẫn nội suy trơn tru qua khoảng trống với độ dốc $1.1\text{--}1.7$, đưa bộ sinh về đích vào khoảng bước $700\text{--}950$.

<!--en:78404f8c-->
- **MMD dùng băng thông trung vị:** Ngoài nhánh bão hòa, đây là cấu hình duy nhất chưa chạm đích tại bước 1500, nơi $\theta \approx 1.3$. Ở đây bộ sinh di chuyển chậm chứ không bị đình trệ. Nhờ quy tắc kinh nghiệm lấy trung vị giữ cho bề rộng băng thông tương đương với khoảng cách tách biệt, gradient không bao giờ triệt tiêu. Tuy nhiên ở mức $\sim 0.2$, nó nhỏ hơn khoảng sáu lần so với độ dốc của các bộ phê bình $W_1$ ở mục kế tiếp, nên các bước cập nhật gradient thuần túy cỡ $0.01$ cần thời gian dài hơn tương ứng.

<!--en:75587f3d-->
- **WGAN-GP hai phía so với một phía:** Cả hai nhánh $W_1$ đều kéo bộ sinh vào trong với độ dốc $\approx 1.26$ (cực tiểu hóa $-ad + 10(a-1)^2$ cho $a = 1 + d/20$) và chạm đích quanh bước 500. Thế nhưng sau khi chạm đích, mọi lần chạy `W1 + GP` hai phía đều vọt lố rất mạnh (`farthest` $> 1$, lên tới $> 7$), trong khi không có lần chạy một phía nào đi lệch ra xa hơn điểm chạm đích (`farthest` $\le 0.5$), và đến bước 1000 mọi lần chạy một phía đều nằm trong phạm vi $0.06$ quanh gốc tọa độ. Vì sao lại như vậy? Một khi $\theta$ đi qua $0$, bộ phê bình phải đảo dấu độ dốc từ âm sang dương. Vì lượng phạt hai phía $(|T'| - 1)^2$ phạt một bộ phê bình phẳng ($T' = 0$) một lượng bằng $\gamma$, nó dựng lên một hàng rào thế năng ngay tại độ dốc bằng không, nhốt bộ phê bình ở dấu độ dốc cũ ($1 - d/20$) hoặc làm chết toàn bộ các đơn vị ReLU, đúng như được xác nhận khi kiểm tra độ dốc bộ phê bình và số lượng đơn vị ReLU còn hoạt động tại bước 1500 dưới đây:

<!--en:3b6d49b8-->
Lượng phạt một phía $\max(0, |T'| - 1)^2$ không áp mức phạt nào khi $|T'| \leq 1$, cho phép bộ phê bình đi qua độ dốc bằng không một cách tự do khi $\theta$ tiến tới dữ liệu. :numref:`sec_gan_convergence` sẽ phân tích các lượng phạt tâm không ($R_1$ và $R_2$) chủ động kéo độ dốc bộ phê bình về không tại trạng thái cân bằng.

<!--en:c51cc6f3-->
### So sánh năm hàm mục tiêu trên hỗn hợp Gauss 2D

<!--en:07949ab4-->
Tiếp theo, ta so sánh năm hàm mục tiêu khi miền giá của bộ sinh và dữ liệu đã chồng lấp: logistic không bão hòa, bình phương tối thiểu, bản lề, bản lề bình phương và MMD đa băng thông ($s \in \{0.5, 1.0, 2.0\}$). Bộ sinh `MixtureGenerator` tham số hóa một hỗn hợp Gauss 3 thành phần được khởi tạo với các kỳ vọng dịch chuyển `mu_0` và tỷ lệ hẹp hơn `A_0 = 0.4 * I` ($\mathrm{JS}(p, q_0) \approx 0.53$ nat).

<!--en:02efdecb-->
Điểm khởi đầu cách dữ liệu khoảng nửa nat. Nhánh MMD cực tiểu hóa ước lượng $\mathrm{MMD}^2$ không chệch trên minibatch dưới tổng của ba hàm hạt nhân RBF có bề rộng băng thông $0.5$, $1$ và $2$, tạo thành một hạt nhân nhạy ở nhiều thang đo khác nhau.

<!--en:2c7d4ef8-->
Hàm `train_toy` nhận hai hàm mất mát làm đối số và luân phiên một bước cập nhật bộ phê bình với một bước cập nhật bộ sinh. Nhánh MMD, được lưu với mất mát bộ phê bình bằng `None`, chỉ thực hiện bước cập nhật bộ sinh trên `mmd2_loss(X, fake)` thay vì dựa vào điểm số của bộ phê bình. Cứ sau mỗi 200 bước, hàm lại ghi nhận giá trị chính xác của $\mathrm{JS}(p, q_t)$.

<!--en:1ac9d9d8-->
Ứng với ba hạt giống ngẫu nhiên cho mỗi hàm mục tiêu, ta báo cáo giá trị trung vị của $\mathrm{JS}(p, q_t)$ trong 2000 bước cuối cùng cũng như bước đầu tiên đạt $\mathrm{JS}(p, q_t) < 0.1$ và $< 0.01$ nat.

<!--en:e0236c73-->
Cả năm hàm mục tiêu đều giảm $\mathrm{JS}(p, q_t)$ từ $0.53$ nat xuống chỉ còn vài phần nghìn nat hoặc thấp hơn. Cực tiểu hóa trực tiếp MMD (không cần bám theo một bộ phê bình đang dịch chuyển) đạt độ khớp cuối cùng chặt nhất ($0.0001$ nat), trong khi mất mát bản lề dừng ở mức cao hơn đôi chút ($0.003\text{--}0.007$ nat) so với các hàm mục tiêu có liên kết trơn (logistic, bình phương tối thiểu và bản lề bình phương đều đạt $\leq 0.0024$ nat; Bài tập :exref:`ex_objectives-plateaus-lag`). Tiếp theo, :numref:`sec_gan_relativistic` sẽ khảo sát các bộ phê bình so sánh mẫu thật và mẫu sinh theo từng cặp thay vì chấm điểm từng mẫu một cách độc lập.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:c3d48236-->
Mọi hàm mục tiêu đối kháng đơn mẫu đều lấy cận trên đúng của các kỳ vọng hàm thưởng trên một lớp bộ phê bình $\mathcal{T}$ (:eqref:`eq_gan_template`), nhờ đó luôn lồi theo phân phối $q$ dù vẫn không lồi theo tham số $\theta$ của bộ sinh. Với bộ phê bình không ràng buộc, các hàm mất mát phân loại lề đối xứng tính phân kỳ $f$ được xác định bởi độ chênh rủi ro Bayes $\Delta_\ell(p, q)$ (:numref:`tab_gan_loss_divergences`), trong đó các bộ phê bình tối ưu xuất ra những hàm liên kết đơn điệu của $\lambda = \log(p/q)$, còn cận biến phân Fenchel–Young (:eqref:`eq_gan_fgan_bound`) mở rộng tính đối ngẫu này sang các phân kỳ $f$ bất đối xứng. Thay các hàm thưởng phi tuyến bằng kỳ vọng tuyến tính trên một lớp hàm có ràng buộc $\mathcal{F}$ sẽ xác định các độ đo xác suất tích phân, tiêu biểu là độ lệch trung bình cực đại trên quả cầu đơn vị RKHS và khoảng cách Wasserstein-1 trên lớp hàm 1-Lipschitz. Khi hai miền giá tách rời nhau, các phân kỳ $f$ bị bão hòa trong khi $W_1$ giữ nguyên độ dốc đơn vị và $\mathrm{MMD}^2$ cung cấp gradient giàu thông tin trong phạm vi bề rộng băng thông hạt nhân; trong thực tế, các bộ phê bình mạng nơ-ron hữu hạn nội suy trơn tru qua khoảng trống bất cứ khi nào được ghép với một hàm mất mát bộ sinh không bão hòa.

<!--en:2294243a-->
## Bài tập

<!--en:f64d284f-->
1. [code] **Tính lồi trong không gian phân phối so với không gian tham số.** Mọi hàm mục tiêu có dạng :eqref:`eq_gan_template` đều lồi theo $q$, nhưng một bộ sinh có tham số lại biến thiên $\theta$ thay vì biến thiên trực tiếp $q$. Hãy sử dụng `normal_pdf`, `js_1d` và `xs`.
    1. Đặt $p = \mathcal{N}(0, 1)$ và $q_0 = \mathcal{N}(8, 1)$. Hãy kiểm chứng bằng sai phân bậc hai rằng $\mathrm{JS}(p, q_t)$ lồi theo $t \in [0, 1]$ dọc theo đường hỗn hợp tuyến tính $q_t = (1 - t)\, q_0 + t\, p$.
    1. Bây giờ đặt $p = 0.7\, \mathcal{N}(-4, 1) + 0.3\, \mathcal{N}(4, 1)$ và $q_\theta = \mathcal{N}(\theta, 1)$. Hãy vẽ đồ thị $\mathrm{JS}(p, q_\theta)$ với $\theta \in [-6, 6]$ và xác định các điểm cực tiểu địa phương cũng như cực đại địa phương của nó.
    1. Vì sao những đặc điểm không lồi theo $\theta$ này không mâu thuẫn với tính lồi theo $q$?
   :exlabel:`ex_objectives-convexity-parameterization`

<!--en:fe1858c5-->
1. **Liên hợp lồi của phân kỳ Jensen–Shannon.** Hai lần phân kỳ Jensen–Shannon tương ứng với hàm sinh phân kỳ $f(u) = u \log u - (u + 1) \log \frac{u + 1}{2}$.
    1. Hãy suy dẫn hàm liên hợp lồi $f^*(t) = -\log(2 - e^t)$ với miền xác định $t < \log 2$.
    1. Hãy chứng minh rằng dưới phép tái tham số hóa $T(x) = \log(2 \sigma(D(x)))$, bộ phê bình tối ưu $T^\star = f'(\rho)$ tương ứng với $D^\star = \lambda$, và cận biến phân :eqref:`eq_gan_fgan_bound` trở thành $2 \log 2 + V(D)$, trong đó $V(D)$ là hàm mục tiêu GAN dùng mất mát log cổ điển của :numref:`sec_basic_gan`.
   :exlabel:`ex_objectives-variational-bound-eqref-eq`

<!--en:d0822db7-->
1. [code] **Trọng số bộ sinh và độ trễ bộ phê bình trên hỗn hợp Gauss.** ● Hãy sử dụng `train_toy` cùng năm hàm mục tiêu trong :numref:`subsec_gan_objectives_testbed`.
    1. Hãy ghép mất mát bộ phê bình logistic với mất mát bộ sinh tuyến tính $-D(x')$ (trọng số $w = 1$) và so sánh nó với mất mát không bão hòa $-\log \sigma(D(x'))$ qua ba hạt giống ngẫu nhiên dựa trên bước đầu tiên mà $\mathrm{JS}(p, q_t) < 0.1$ nat. Hãy giải thích sự khác biệt bằng trọng số trên từng mẫu của chúng.
    1. Hãy kiểm tra xem mức $\mathrm{JS}$ cuối cùng hơi cao hơn của mất mát bản lề xuất phát từ độ trễ của bộ phê bình hay từ nhiễu minibatch bằng cách chạy hai thí nghiệm đối chứng qua ba hạt giống ngẫu nhiên: (i) cập nhật bộ phê bình 5 lần cho mỗi lần cập nhật bộ sinh, và (ii) tăng kích thước batch của bộ phê bình lên gấp $4\times$.
   :exlabel:`ex_objectives-plateaus-lag`

<!--en:84b3b57e-->
1. [code] **Độ phức tạp mẫu và số chiều.** ● Đặt $p = \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_x})$ và $q = \mathcal{N}(\boldsymbol{\mu}, \mathbf{I}_{d_x})$ với $\|\boldsymbol{\mu}\| = 1$, sao cho $W_1(p, q) = 1$ ở mọi số chiều $d_x$.
    1. Hãy ước lượng $W_1$ từ hai mẫu cỡ $n$ thông qua bài toán phân công tuyến tính tối ưu (`scipy.optimize.linear_sum_assignment`) với $d_x \in \{1, 2, 10, 50\}$ và $n \in \{100, 400, 1600\}$, rồi vẽ sai số tương đối theo $n$ trên hệ trục log–log. Hãy so sánh với ước lượng không chệch của $\mathrm{MMD}^2$ dùng hàm hạt nhân RBF có bề rộng băng thông $s = \sqrt{d_x}$.
    1. Hãy đo khoảng cách $W_1$ thực nghiệm giữa hai mẫu độc lập cỡ $n = 256$ được lấy từ *cùng một* phân phối $p$ trong không gian $d_x = 50$ chiều.
    1. Hãy tính cận biến phân KL thuận :eqref:`eq_gan_fgan_bound` cho `critics['forward KL']` bằng phép cầu phương trên `grid_2d`, rồi so sánh với giá trị thực $D_{\textrm{KL}}(p \,\|\, q) \approx 0.16$ nat cũng như với các ước lượng minibatch kích thước 512. Vì sao một minibatch hữu hạn lấy từ $q$ có thể ước lượng quá cao cận này khi $T(x')$ vọt quá $1 + \lambda(x')$ tại những vùng mà $q(x')$ nhỏ?
   :exlabel:`ex_objectives-estimation-and-dimension`

<!--en:c1e425da-->
1. **Phân kỳ $f$ đối xứng từ các hàm mất mát phân loại.** ●● Mọi hàm mất mát phân loại theo lề :eqref:`eq_gan_margin` đều có rủi ro Bayes đối xứng $L(\eta) = L(1 - \eta)$ và do đó đều tính một phân kỳ $f$ đối xứng. Ngược lại (:citet:`Nguyen.Wainwright.Jordan.2009`, Hệ quả 3), giả sử $f$ lồi trên $(0, \infty)$ thỏa mãn $f(1) = 0$, $f(u) = u f(1/u)$ và $f(0) = \lim_{u \to 0} f(u) < \infty$, đồng thời định nghĩa

   $$
   L(\eta) = 2 f(0) - 2 (1 - \eta)\, f\!\left( \frac{\eta}{1 - \eta} \right), \qquad 0 < \eta < 1.
   $$

    1. Hãy chứng minh rằng $L(\eta)$ là hàm lõm, đối xứng qua $\tfrac12$, triệt tiêu khi $\eta \to 0$ hoặc $1$, và có độ chênh rủi ro Bayes $\Delta_\ell(p, q) = D_f(p \,\|\, q)$.
    1. Với $L$ khả vi và $\hat\eta = \sigma(t)$, hãy định nghĩa mất mát trên mẫu thật $-\ell(t) = L(\hat\eta) + (1 - \hat\eta) L'(\hat\eta)$. Hãy chứng minh rằng $-\ell(-t) = L(\hat\eta) - \hat\eta L'(\hat\eta)$, rủi ro có điều kiện đạt cực tiểu tại $\hat\eta = \eta$ với giá trị $L(\eta)$, và $-\ell(t) \geq 0$.
    1. Hãy kiểm chứng rằng áp dụng phép dựng này cho phân kỳ Jensen–Shannon sẽ khôi phục lại hàm mất mát logistic.
   :exlabel:`ex_objectives-divergences-a-loss-can-reach`

<!--en:48fc4d1f-->
[Thảo luận](https://d2l.discourse.group/t/36809)

<!--en:c21b2e3b-->
Hàm mục tiêu đối kháng và các phân kỳ<br>**hàm thưởng phân loại và phân kỳ $f$ · hàm liên kết bộ phê bình tối ưu · đối ngẫu $f$-GAN Fenchel–Young · IPM dùng MMD và Wasserstein-1 · gradient trên các miền giá tách rời**

<!--en:f42e47c8-->
::: {.slide title="Vì sao các thư viện mã GAN cung cấp cả một danh mục hàm mục tiêu"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:6023ceba-->
- **1. Sự bão hòa của phân kỳ quần thể:** Khi hai miền giá tách rời nhau (chẳng hạn $\mathcal{N}(0, 1)$ so với $\mathcal{N}(7, 1)$), $\mathrm{JS}(p, q)$ nằm trong phạm vi $0.1\%$ quanh $\log 2$ với đạo hàm chỉ bằng $0.0013$.

<!--en:550fbd6c-->
- **2. Hình học lớp hàm của bộ phê bình ($\mathcal{T}$):** Bộ phê bình $D \in \mathcal{T}$ nhảy gián đoạn giữa các miền giá, hay duy trì được gradient không gian khác không $\nabla_x D(x')$ bắc qua khoảng trống?

<!--en:6e0d21c7-->
- **3. Đánh trọng số mất mát bộ sinh:** Hàm mất mát bộ sinh truyền nguyên vẹn $\nabla_x D(x')$ (`w_ns ≈ 1`) hay nhân nó với một trọng số tiêu biến theo hàm mũ (`w_sat ≈ e^D → 0`)?

<!--en:16b48a87-->
::: {.slide title="Khuôn mẫu tổng quát cho các độ sai khác đối kháng"}

<!--en:4b1803a3-->
[Công thức thống nhất]{.kicker}

<!--en:2906fe06-->
- **Hàm thưởng phân loại ($\mathcal{T}$ không ràng buộc):** Các hàm mất mát lề phi tuyến $(\ell_p, \ell_q)$ ước lượng các hàm liên kết đơn điệu của $\lambda(x) = \log(p/q)$ và tính **các phân kỳ $f$** (hoặc phân kỳ JS trên không gian tích khi ghép cặp).

<!--en:cf5a4753-->
- **Độ đo xác suất tích phân ($\mathcal{T}$ có ràng buộc):** Các hàm thưởng tuyến tính $\ell_p(t) = t, \ell_q(t) = -t$ trên quả cầu RKHS (**MMD**) hoặc quả cầu 1-Lipschitz (**$W_1$**).

<!--en:7fd92f85-->
- **Tính lồi trong không gian độ đo:** Là cận trên đúng của các kỳ vọng tuyến tính theo $q$, đại lượng $d(p, q)$ luôn lồi theo $q$ (dù không lồi theo trọng số $\theta$ của bộ sinh).

<!--en:e5372b4f-->
::: {.slide title="Từ xác suất hậu nghiệm đến độ chênh rủi ro Bayes"}

<!--en:ae898812-->
[Trực giác hai kết cục]{.kicker}

<!--en:6b488470-->
- **Ví dụ hai trạng thái ($p = (\frac{3}{4}, \frac{1}{4}), q = (\frac{1}{4}, \frac{3}{4})$):** Mọi hàm mất mát phân loại đều chấm điểm cùng một xác suất hậu nghiệm Bayes $\eta(x) = \frac{p(x)}{p(x) + q(x)}$ ($\frac{3}{4}$ cho mặt ngửa, $\frac{1}{4}$ cho mặt sấp) so với đường cơ sở đoán mù $\eta = \frac{1}{2}$.

<!--en:3d73a8f6-->
- **Các phân kỳ sinh ra từ độ chênh rủi ro Bayes $\Delta_\ell = L(\frac{1}{2}) - \mathbb{E}_m[L(\eta)]$:**
  - **Logistic:** $\log 2 - H_b(\frac{3}{4}) \approx 0.131\text{ nats} = \mathrm{JS}(p, q)$.
  - **Bình phương (LSGAN):** $\frac{1}{4} - \frac{3}{16} = \frac{1}{16} = \frac{1}{4}\chi^2(p \,\|\, m)$.
  - **Bản lề:** $1 - \frac{1}{2} = \frac{1}{2} = \mathrm{TV}(p, q)$.

<!--en:2ac2aa22-->
::: {.slide title="Định lý: mọi mất mát phân loại đều là một phân kỳ f"}

<!--en:bd11cf1b-->
[Độ chênh rủi ro Bayes]{.kicker}

<!--en:6329130e-->
- **Rủi ro Bayes có điều kiện lõm:** $L(\eta) = \inf_t \{-\eta\,\ell(t) - (1 - \eta)\,\ell(-t)\}$ lõm trên $[0, 1]$ vì là cận dưới đúng của các hàm affine theo $\eta$.

<!--en:01a22bf8-->
- **Hàm sinh phân kỳ $f$ lồi:** Đổi sang biến tỷ số mật độ $u = p(x)/q(x)$ (với $\eta = u/(u+1)$) biến $f(u)$ thành hàm lồi trên $[0, \infty)$ thỏa mãn $f(1) = 0$.

<!--en:79ffb371-->
- **Hàm liên kết bộ phê bình đơn điệu $D^\star(\lambda)$:** Bộ phê bình tối ưu theo từng điểm là một hàm đơn điệu theo log tỷ số mật độ $\lambda = \log(p/q)$.

<!--en:503e87d4-->
::: {.slide title="Các mất mát phân loại tiêu chuẩn và hàm liên kết bộ phê bình"}

<!--en:077f2737-->
[Phân loại các mất mát lề]{.kicker}

<!--en:5c767302-->
Mỗi hàm mất mát lề tạo ra một độ chênh phân kỳ $\Delta_\ell$ và một bộ phê bình tối ưu $D^\star$, là **hàm liên kết** đơn điệu theo $\lambda = \log(p/q)$:

<!--en:bb2663a3-->
| Hàm mục tiêu | Mất mát lề $-\ell(t)$ | Rủi ro Bayes $L(\eta)$ | Độ chênh $\Delta_\ell(p, q)$ | Liên kết tối ưu $D^\star(\lambda)$ | Mất mát $G$ thực tế |

<!--en:e9743e23-->
| **Logistic** | $\log(1 + e^{-t})$ | $H_b(\eta)$ | $\mathrm{JS}(p, q)$ | $\lambda$ | $-\log \sigma(D)$ |

<!--en:453b95cb-->
| **Bình phương tối thiểu** | $\tfrac{1}{4}(1 - t)^2$ ($t = 2D - 1$) | $\eta(1 - \eta)$ | $\tfrac{1}{8}\int \frac{(p-q)^2}{p+q}$ | $\sigma(\lambda)$ | $\tfrac{1}{2}(D - 1)^2$ |

<!--en:13da453b-->
| **Bản lề bình phương** | $\max(0, 1 - t)^2$ | $4\eta(1 - \eta)$ | $\tfrac{1}{2}\int \frac{(p-q)^2}{p+q}$ | $\tanh(\lambda / 2)$ | $-D$ |

<!--en:3feeb406-->
| **Bản lề** | $\max(0, 1 - t)$ | $2\min(\eta, 1 - \eta)$ | $\mathrm{TV}(p, q)$ | $\operatorname{sign}(\lambda)$ | $-D$ |

<!--en:ea3091a9-->
::: {.slide title="Cận biến phân Fenchel–Young (f-GAN)"}

<!--en:12f3df2b-->
[Phân kỳ bất đối xứng và không bị chặn]{.kicker}

<!--en:0989a0db-->
- **Vì sao cần hàm thưởng bất đối xứng $\ell_p \neq \ell_q$:** Mọi mất mát lề đối xứng đều có độ chênh bị chặn $\Delta_\ell \le L(\frac{1}{2})$ nên không thể biểu diễn các phân kỳ bất đối xứng không bị chặn như KL thuận $D_{\textrm{KL}}(p \,\|\, q)$.

<!--en:f0b922d8-->
- **Liên hợp Fenchel $f^*(t) = \sup_u \{ut - f(u)\}$:** Đạt dấu bằng chặt tại $T^\star(x) = f'(p(x)/q(x))$; với KL thuận ($f(u) = u\log u$), ta có $f^*(t) = e^{t-1}$ và $T^\star(x) = 1 + \lambda(x)$.

<!--en:c6fe870e-->
::: {.slide title="Kiểm chứng thực nghiệm các hàm liên kết của bộ phê bình"}

<!--en:dd69a946-->
[Bài toán kiểm chuẩn hỗn hợp Gauss 2D]{.kicker}

<!--en:2367903b-->
Ta huấn luyện các bộ phê bình MLP dùng ReLU rò rỉ 3 tầng mới ($2 \to 64 \to 64 \to 1$) trong $3{,}000$ bước đối với hỗn hợp Gauss 2D gồm 3 thành phần cố định $q$ ($\mathrm{JS}(p, q) = 0.033$ nat), nơi $\lambda(x) = \log(p(x)/q(x))$ được biết dưới dạng đóng:

<!--en:74aa0cea-->
- **Khôi phục chính xác hàm liên kết:** Khi đánh giá trên $300$ mẫu thật và $300$ mẫu sinh, cả bốn mạng sau huấn luyện đều bám sát hàm liên kết lý thuyết theo $\lambda$:
  - **Logistic:** Hàm đồng nhất $D^\star(\lambda) = \lambda$
  - **Bình phương tối thiểu:** Hàm sigmoid $D^\star(\lambda) = \sigma(\lambda)$
  - **Bản lề:** Hàm bậc thang $D^\star(\lambda) = \operatorname{sign}(\lambda)$ (phân tán rộng hơn quanh $\lambda = 0$, nơi mọi $D \in [-1, 1]$ đều đạt rủi ro tối ưu)
  - **KL thuận:** Đường thẳng dịch chuyển $T^\star(\lambda) = 1 + \lambda$

<!--en:29061718-->
::: {.slide title="Độ đo xác suất tích phân (IPM) và MMD"}

<!--en:a857ad5d-->
[Ràng buộc lớp hàm bộ phê bình]{.kicker}

<!--en:8ca876e0-->
Trong khi các phân kỳ $f$ ghép bộ phê bình không ràng buộc với hàm thưởng phi tuyến, **các độ đo xác suất tích phân (IPM)** sử dụng hàm thưởng tuyến tính $\ell_p(t) = t$ và $\ell_q(t) = -t$ trên một lớp hàm đối xứng có ràng buộc $\mathcal{F}$:

<!--en:4b68dbdf-->
- **Định nghĩa IPM:**
  $$d_{\mathcal{F}}(p, q) = \sup_{T \in \mathcal{F}} \Big\{ \mathbb{E}_{x \sim p}\big[T(x)\big] - \mathbb{E}_{x' \sim q}\big[T(x')\big] \Big\}$$

<!--en:bb9ab86c-->
- **Độ lệch trung bình cực đại (MMD; Gretton và cộng sự, 2012):** Chọn $\mathcal{F}$ là quả cầu đơn vị của không gian RKHS với hàm hạt nhân xác định dương $k(x, x')$ (ví dụ RBF Gauss $e^{-\|x - x'\|^2 / (2s^2)}$) cho bình phương khoảng cách dạng đóng không cần mạng bộ phê bình:
  $$\mathrm{MMD}^2(p, q) = \mathbb{E}_{p,p}[k(x, \tilde{x})] + \mathbb{E}_{q,q}[k(x', \tilde{x}')] - 2\mathbb{E}_{p,q}[k(x, x')]$$

<!--en:02e91377-->
::: {.slide title="Khoảng cách Wasserstein-1 và bộ phê bình Lipschitz"}

<!--en:d8b43afd-->
[Đối ngẫu vận chuyển tối ưu]{.kicker}

<!--en:539fbcd8-->
- **Đối ngẫu Kantorovich–Rubinstein:** Ràng buộc lớp hàm chứng nhân IPM $\mathcal{F}$ vào **các hàm 1-Lipschitz** ($|T(x) - T(y)| \le \|x - y\|$) khôi phục lại khoảng cách vận chuyển đất $W_1(p, q)$.

<!--en:ba61fc73-->
- **Ba cơ chế áp đặt trên mạng nơ-ron:** Cắt ngưỡng trọng số (hạn chế dung lượng), lượng phạt gradient trên tia nối của WGAN-GP (mục tiêu độ dốc đơn vị hai phía tạo hàng rào tại $q = p$) và chuẩn hóa phổ ($W \leftarrow W/\sigma_{\max}(W)$).

<!--en:d27f6b58-->
::: {.slide title="Độ phức tạp mẫu trong không gian nhiều chiều: MMD và W₁"}

<!--en:e192f361-->
[Cạm bẫy thống kê khi tăng chiều]{.kicker}

<!--en:fe432632-->
- **MMD hạt nhân cố định ($O(n^{-1/2})$ ở mọi số chiều):** Ước lượng thống kê U không chệch `mmd2_unbiased` hội tụ với tốc độ tham số $O(n^{-1/2})$ không phụ thuộc vào $d_x$.

<!--en:1005b8a9-->
- **$W_1$ thực nghiệm ($O(n^{-1/d_x})$ với $d_x > 2$):** Bài toán vận chuyển tối ưu thực nghiệm thuần túy chịu lời nguyền số chiều (Weed và Bach, 2019); WGAN hoạt động được trong thực tế là nhờ kiến trúc mạng nơ-ron trơn đóng vai trò hàm chứng nhân có tham số.

<!--en:2e0aa962-->
- **Bùng nổ phương sai trong $f$-GAN biến phân:** Ở bài toán đối ngẫu KL thuận, đại lượng $e^{T^\star(x')-1} = p(x')/q(x')$ có phương sai bằng $\chi^2(p \,\|\, q)$, có thể phân kỳ ngay cả khi $D_{\textrm{KL}}(p \,\|\, q) < \infty$.

<!--en:2bdc7d7b-->
::: {.slide title="Độ dốc phân kỳ quần thể theo khoảng cách tách biệt" layout="tight"}

<!--en:05498b2f-->
[Gradient khi ở xa dữ liệu]{.kicker}

<!--en:a9f4b9f0-->
So sánh hai phân phối Gauss 1D có phương sai đơn vị $p = \mathcal{N}(0, 1)$ và $q = \mathcal{N}(\mu, 1)$ theo khoảng cách tách biệt $\mu > 0$ cho thấy cách từng phân kỳ quần thể phản ứng khi hai phân phối rời xa nhau:

<!--en:79ac491b-->
- **Wasserstein-1 ($W_1(p, q) = \mu$):** Duy trì đạo hàm đơn vị không đổi $\frac{d}{d\mu}W_1 = 1$ tại mọi khoảng cách tách biệt $\mu$.

<!--en:aba3f514-->
- **$\mathrm{MMD}^2$ dùng hạt nhân Gauss (băng thông $s = 4$):**
  $$\mathrm{MMD}^2(\mu) = \frac{2s}{\sqrt{s^2 + 2}}\!\left(1 - \exp\!\left(-\frac{\mu^2}{2(s^2 + 2)}\right)\right)$$
  Độ dốc của nó đạt đỉnh tại $\mu = \sqrt{s^2 + 2} \approx 4.2$ trước khi suy giảm ở vùng đuôi Gauss.

<!--en:d4bd543e-->
- **Phân kỳ Jensen–Shannon $\mathrm{JS}(p, q)$:** Độ dốc giảm mạnh từ $0.20$ tại $\mu = 1$ xuống $0.0013$ tại $\mu = 7$ và $1.5 \times 10^{-22}$ tại $\mu = 20$.

<!--en:3833196c-->
::: {.slide title="Hình học của các bộ phê bình tối ưu trên miền giá rời nhau"}

<!--en:d618fbea-->
[Vì sao bộ phê bình trơn cung cấp gradient]{.kicker}

<!--en:5dc8586a-->
- **Trái (bộ phê bình JS không ràng buộc $\log(p/q)$):** Nhận giá trị $+\infty$ trên $\operatorname{supp}(p)$ và $-\infty$ trên $\operatorname{supp}(q)$, với độ dốc không gian bằng không trên cả hai đám mây.

<!--en:cc11939a-->
- **Giữa (thế vị Kantorovich của $W_1$):** Một đường dốc tuyến tính có hệ số góc đơn vị nối từ $q$ sang $p$, cung cấp gradient phục hồi không đổi bắc qua khoảng trống.

<!--en:46e988a7-->
- **Phải (hàm chứng nhân MMD $w(x) = \mathbb{E}_p[k(x, \cdot)] - \mathbb{E}_q[k(x, \cdot)]$):** Hiệu trơn giữa hai gò hạt nhân có phần đuôi nghiêng về phía $p$ trên những khoảng cách tương đương bề rộng băng thông $s$.

<!--en:424bddb9-->
::: {.slide title="Lập trình lượng phạt gradient MMD và WGAN-GP" layout="tight"}

<!--en:8f069e89-->
[Hàm nguyên thủy trong mã nguồn]{.kicker}

<!--en:a64ac00c-->
`mmd2_loss` lấy tổng các hàm hạt nhân RBF qua nhiều bề rộng băng thông; `mmd2_median` đặt một bề rộng băng thông theo trung vị khoảng cách từng đôi của minibatch gộp chung:

<!--en:2fc319ff-->
::: {.slide title="Lập trình lượng phạt gradient MMD và WGAN-GP (tiếp)" layout="tight"}

<!--en:8f069e89-2-->
[Hàm nguyên thủy trong mã nguồn]{.kicker}

<!--en:11f31c51-->
`gradient_penalty` tính lượng phạt WGAN-GP hai phía $(|D'(x)| - 1)^2$ hoặc lượng phạt Lipschitz một phía $\max(0, |D'(x)| - 1)^2$ tại các điểm nội suy ngẫu nhiên $\tilde{x} = uX + (1 - u)X'$:

<!--en:7fa13243-->
::: {.slide title="Bộ phê bình nơ-ron được huấn luyện từ khởi đầu tách biệt" layout="code"}

<!--en:eac50973-->
[Lý thuyết so với thực hành mạng nơ-ron]{.kicker}

<!--en:2ba39704-->
Ta khớp bộ sinh vị trí 1D $q_\theta = \mathcal{N}(\theta, 1)$ ($x' = \theta + z$) xuất phát tại $\theta_0 = 6.0$ tới $p = \mathcal{N}(0, 1)$ bằng hạ gradient ngẫu nhiên thuần túy trên $\theta$ (để cỡ bước nhảy phản ánh trực tiếp độ lớn gradient) đối đầu với bộ phê bình MLP dùng ReLU 2 tầng được cập nhật $5$ lần sau mỗi bước của bộ sinh:

<!--en:c705792e-->
**Vì sao các bộ phê bình nơ-ron hữu hạn vẫn dịch chuyển được bộ sinh dưới mất mát logistic và bản lề:** Dù bộ phê bình bản lề tối ưu *không ràng buộc* $\operatorname{sign}(\lambda)$ phẳng trên cả hai đám mây, một mạng MLP dùng ReLU hữu hạn lại nội suy tuyến tính qua khoảng trống với độ dốc $1.1\text{--}1.7$. Một bộ sinh ở xa sẽ dịch chuyển bất cứ khi nào bộ phê bình đã huấn luyện có độ dốc khác không tại $x'$ **và** mất mát bộ sinh không bị bão hòa (`logistic, NS` về đích trước bước $400$; `logistic, sat.` đình trệ tại $5.76$).

<!--en:d37035a3-->
::: {.slide title="Vì sao WGAN-GP hai phía vọt lố tại trạng thái cân bằng"}

<!--en:326ec756-->
[Cạm bẫy hàng rào độ dốc đơn vị]{.kicker}

<!--en:09522ae7-->
Cả hai nhánh $W_1$ đều kéo bộ sinh về $|\theta| < 0.5$ quanh bước $500$, nhưng mọi lần chạy `W1 + GP` hai phía sau đó đều vọt lố mạnh ($|\theta| > 1.1$, lên tới $> 7$), trong khi mọi lần chạy một phía `W1 + 1-sided GP` đều ổn định trong phạm vi $0.06$ quanh gốc tọa độ:

<!--en:0cef4424-->
- **Hàng rào tại độ dốc bằng không:** Khi $\theta$ đi qua $0$, bộ phê bình phải đảo dấu độ dốc $D'$ từ âm sang dương. Vì lượng phạt hai phía $\gamma(|D'| - 1)^2$ phạt một mức $\gamma$ tại $D' = 0$, bộ phê bình hoặc bị kẹt lại ở dấu độ dốc cũ (đẩy $\theta$ văng ra ngoài) hoặc làm chết toàn bộ các đơn vị ReLU ẩn (`active = 0`).

<!--en:663fe114-->
- **Cách khắc phục một phía:** Phạt theo $\gamma\max(0, |D'| - 1)^2$ không tính phí khi $|D'| \le 1$, cho phép độ dốc bộ phê bình đi qua điểm không một cách tự do khi $q$ tiến tới $p$.

<!--en:2974f004-->
::: {.slide title="So sánh năm hàm mục tiêu trên hỗn hợp Gauss 2D" layout="tight"}

<!--en:0dddbda8-->
[Bài toán kiểm chuẩn miền giá chồng lấp]{.kicker}

<!--en:f2c956ec-->
Khi bộ sinh khởi tạo đã chồng lấp với dữ liệu ($\mathrm{JS}(p, q_0) = 0.529$ nat trên hỗn hợp Gauss 2D gồm 3 thành phần), ta so sánh năm hàm mục tiêu trong $6{,}000$ bước luân phiên qua ba hạt giống ngẫu nhiên cho mỗi hàm:

<!--en:b58391a0-->
- **Cả năm hàm mục tiêu không bão hòa đều hội tụ:** Mọi nhánh đều giảm $\mathrm{JS}(p, q_t)$ từ $0.529$ nat xuống chỉ còn vài phần nghìn nat hoặc nhỏ hơn.

<!--en:77666b70-->
- **MMD đa băng thông trực tiếp ($s \in \{0.5, 1, 2\}$):** Không cần mạng bộ phê bình và đạt độ khớp cuối cùng chặt nhất ($0.0001$ nat).

<!--en:0ae626cc-->
- **Hàm liên kết trơn so với liên kết bậc thang của bản lề:** Logistic, bình phương tối thiểu và bản lề bình phương đều đạt $\le 0.0024$ nat, trong khi hàm liên kết bản lề gián đoạn ($\operatorname{sign}\lambda$) chững lại ở mức cao hơn đôi chút ($0.003\text{--}0.007$ nat).

<!--en:d14c936c-->
::: {.slide title="So sánh năm hàm mục tiêu trên hỗn hợp Gauss 2D (tiếp)"}

<!--en:0dddbda8-2-->
[Bài toán kiểm chuẩn miền giá chồng lấp]{.kicker}

<!--en:a5830157-->
Với từng hàm mục tiêu và từng hạt giống ngẫu nhiên, dưới đây là trung vị JS trong 2000 bước cuối cùng cùng các bước đầu tiên mà tại đó JS giảm xuống dưới $0.1$ và $0.01$:

<!--en:4e166d4c-->
::: {.slide title="Kiểm tra khái niệm: phân kỳ, hàm liên kết và bộ phê bình"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:8c29a79f-->
Hãy kiểm tra mức độ hiểu bài của bạn về các hàm mục tiêu đối kháng và độ đo xác suất tích phân:

<!--en:491bcea7-->
1. **Mất mát không–một so với KL thuận:** Hàm mất mát phân loại $0\text{--}1$ có rủi ro Bayes có điều kiện $L(\eta) = \min(\eta, 1 - \eta)$. Độ chênh rủi ro Bayes $\Delta_\ell(p, q)$ của nó bằng bao nhiêu, và vì sao không một hàm mất mát phân loại đối xứng không âm nào có thể tính được phân kỳ KL thuận $D_{\textrm{KL}}(p \,\|\, q)$?

<!--en:92b810a9-->
2. **Khoảng cách có gradient MMD đạt đỉnh:** Với hai phân phối Gauss đơn vị 1D $p = \mathcal{N}(0, 1)$ và $q = \mathcal{N}(\mu, 1)$ dưới hàm hạt nhân RBF Gauss có bề rộng băng thông $s = 4$, tại khoảng cách tách biệt $\mu$ nào thì gradient $\frac{d}{d\mu}\mathrm{MMD}^2(p, q)$ đạt giá trị lớn nhất?

<!--en:557b98b6-->
**Đáp án:**

<!--en:88c853ef-->
1. $L(\frac{1}{2}) - \mathbb{E}_m[\min(\eta, 1 - \eta)]$ $= \frac{1}{2}\int |p - q|\,\frac{dx}{2}$ $= \mathbf{\frac{1}{2}\mathrm{TV}(p, q)}$ (bằng một nửa độ chênh của mất mát bản lề). Mọi mất mát không âm đều có $L(\eta) \ge 0$, nên độ chênh của nó bị chặn trên bởi $\Delta_\ell(p, q) \le L(\frac{1}{2}) < \infty$, trong khi $D_{\textrm{KL}}(p \,\|\, q)$ không bị chặn và bất đối xứng.

<!--en:4ea948b9-->
2. Lấy đạo hàm của $1 - \exp(-\mu^2 / (2(s^2 + 2)))$ theo $\mu$ thu được biểu thức tỷ lệ với $\propto \mu\exp(-\mu^2 / (2(s^2 + 2)))$, đạt cực đại tại $\mu = \sqrt{s^2 + 2} = \sqrt{18} \approx \mathbf{4.24}$.

<!--en:1dd86c36-->
::: {.slide title="Kiểm tra khái niệm: phân kỳ, hàm liên kết và bộ phê bình (tiếp)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:8c09a833-->
3. **Vì sao bộ phê bình bản lề vẫn dịch chuyển được bộ sinh tách rời:** Tại nghiệm tối ưu lý thuyết $D^\star(x) = \operatorname{sign}(\lambda(x))$, bộ phê bình bản lề có đạo hàm bằng $0$ ở mọi nơi ngoại trừ trên biên quyết định. Vì sao bộ phê bình bản lề được huấn luyện của ta vẫn kéo được $\theta_0 = 6 \to 0$?

<!--en:23db34b8-->
**Đáp án:**

<!--en:0484d819-->
3. Một mạng ReLU tuyến tính từng khúc hữu hạn được huấn luyện với số bước hữu hạn không nhảy gián đoạn từ $+1$ xuống $-1$; nó nội suy tuyến tính qua khoảng trống giữa hai đám mây với độ dốc $\approx 1.1\text{--}1.7$, và mất mát bộ sinh tuyến tính $-D(x')$ truyền trực tiếp độ dốc đó sang $\theta$.

<!--en:015ad4df-->
::: {.slide title="Tóm tắt: hàm mục tiêu đối kháng và các phân kỳ"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:4872bde4-->
| Họ hàm mục tiêu | Mất mát / ràng buộc bộ phê bình | Độ sai khác quần thể | Bộ phê bình tối ưu $D^\star$ | Hành vi trên các miền giá tách rời |

<!--en:67097a0a-->
| **Logistic (không bão hòa)** | $\operatorname{softplus}(-D(x)) + \operatorname{softplus}(D(x'))$ | $\mathrm{JS}(p, q)$ ($G$ hạ theo $2\,D_{\textrm{KL}}(m \,\|\, p)$) | $\lambda(x) = \log \frac{p(x)}{q(x)}$ | $\mathrm{JS}$ quần thể bão hòa; bộ phê bình nơ-ron + $w_{\textrm{ns}}$ kéo được $G$ |

<!--en:b0b5722e-->
| **Bình phương tối thiểu (LSGAN)** | $\frac{1}{2}(D(x) - 1)^2 + \frac{1}{2}D(x')^2$ | $\frac{1}{8}\int \frac{(p - q)^2}{p + q}$ ($\frac{1}{4}\chi^2(p \,\|\, m)$) | $\sigma(\lambda(x)) = \frac{p(x)}{p(x) + q(x)}$ | Liên kết bị chặn $\sigma(\lambda) \in (0, 1)$ bị phẳng ở xa trong vùng đuôi |

<!--en:879ac9d3-->
| **Bản lề / bản lề bình phương** | $\max(0, 1 - D(x)) + \max(0, 1 + D(x'))$ | $\mathrm{TV}(p, q)$ (hoặc $\chi^2(p \,\|\, m)$ với bản lề bình phương) | $\operatorname{sign}(\lambda(x))$ (hoặc $\tanh \frac{\lambda}{2}$) | Độ dốc tuyến tính ra tới $2/\kappa$ khi đi kèm bộ phê bình $\kappa$-Lipschitz |

<!--en:8a648569-->
::: {.slide title="Tóm tắt: hàm mục tiêu đối kháng và các phân kỳ (tiếp)"}

<!--en:c5a222f8-2-->
[Các ý chính]{.kicker}

<!--en:4872bde4-2-->
| Họ hàm mục tiêu | Mất mát / ràng buộc bộ phê bình | Độ sai khác quần thể | Bộ phê bình tối ưu $D^\star$ | Hành vi trên các miền giá tách rời |

<!--en:5adb6d1a-->
| **Cận đối ngẫu $f$-GAN** | $-\mathbb{E}_p[T(x)] + \mathbb{E}_q[f^*(T(x'))]$ | Mọi phân kỳ $f$ dạng $D_f(p \,\|\, q)$ | $f'(p(x)/q(x))$ | Nhắm được tới KL thuận ($1 + \lambda$), nhưng phương sai ước lượng lớn |

<!--en:f13db22c-->
| **MMD hạt nhân** | Thống kê U dạng đóng (không dùng mạng bộ phê bình) | $\mathrm{MMD}^2(p, q)$ trong quả cầu RKHS | Hàm chứng nhân $\mathbb{E}_p[k(x, \cdot)] - \mathbb{E}_q[k(x, \cdot)]$ | $O(n^{-1/2})$ ở mọi số chiều; độ dốc mạnh trong phạm vi băng thông $s$ |

<!--en:a339ef3e-->
| **Wasserstein-1 ($W_1$)** | $\mathbb{E}_q[T(x')] - \mathbb{E}_p[T(x)]$ + điều chuẩn Lipschitz | $W_1(p, q)$ (khoảng cách vận chuyển đất) | Thế vị Kantorovich ($\|\nabla T^\star\| = 1$) | Độ dốc đơn vị ở mọi khoảng cách; GP hai phía vọt lố tại $q = p$ |
