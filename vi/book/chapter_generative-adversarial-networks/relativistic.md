<!--en:65379d98-->
# Hàm mục tiêu tương đối tính

<!--en:5ea410fa-->
Một bộ phê bình phân loại tiêu chuẩn chấm điểm từng mẫu so với ngưỡng 0 cố định ($D(x') > 0$). Tuy nhiên, trong nhiều bối cảnh, việc so sánh theo cặp tự nhiên hơn nhiều so với điểm số tuyệt đối, rất giống các mô hình thị hiếu Bradley–Terry (:numref:`sec_regularized`) vốn biến hiệu điểm số giữa hai ứng viên thành xác suất thắng. :citet:`Jolicoeur-Martineau.2019` đã giới thiệu các bộ phê bình GAN *tương đối tính* nhận một mẫu thật $x \sim p$ cùng một mẫu sinh $x' \sim q$ và dự đoán mẫu nào là thật dựa trên hiệu điểm số $D(x) - D(x')$.

<!--en:5045403a-->
Vì công thức R3GAN mà ta xây dựng trong :numref:`sec_gan_convergence` và sử dụng ở các mục còn lại của chương dựa trên hàm mục tiêu theo cặp này, ta sẽ phân tích ba câu hỏi tại đây:

<!--en:78595a6f-->
1. Bộ phê bình xếp hạng theo cặp tối ưu có còn khôi phục được log tỷ số mật độ $\lambda(x) = \log(p(x)/q(x))$ hay không?

<!--en:01ace11a-->
2. Hàm mục tiêu theo cặp đo phân kỳ nào tại điểm tối ưu, và nó có quan hệ ra sao với $\mathrm{JS}(p, q)$?

<!--en:7537a329-->
3. Trong những điều kiện nào thì xếp hạng theo cặp loại bỏ được các điểm cực tiểu địa phương gây bỏ sót mode?

<!--en:f37648b9-->
## Chấm điểm theo cặp

<!--en:1d856b33-->
### Bộ phê bình ghép cặp Bradley–Terry

<!--en:40a9ff30-->
Cho một cặp độc lập $(x, x')$ với $x \sim p$ và $x' \sim q$, hàm mục tiêu *ghép cặp tương đối tính* (RpGAN, :citet:`Jolicoeur-Martineau.2019,Jolicoeur-Martineau.2020`) mô hình hóa xác suất để $x$ chân thực hơn $x'$ thông qua hàm hợp lý Bradley–Terry $\sigma(D(x) - D(x'))$ :cite:`Bradley.Terry.1952`:

<!--en:e2056be1-->
Bộ phê bình cực đại hóa $\Phi(D)$ (tức cực tiểu hóa $-\Phi(D)$). Trên một minibatch, `rpgan_loss_D` lấy trung bình $-\log \sigma(D(x_i) - D(x'_i)) = \operatorname{softplus}(D(x'_i) - D(x_i))$ trên các cặp tương ứng $(x_i, x'_i)$, trong khi `rpgan_loss_G` lập trình hàm mất mát bộ sinh không bão hòa bằng cách hoán đổi hai đối số:

<!--en:a71a9a67-->
### Tính bất biến dịch chuyển và bộ phê bình tối ưu

<!--en:25861b39-->
Khác với bộ phân loại đơn mẫu có ngưỡng 0 được cố định bởi hàm mất mát log, hàm mục tiêu xếp hạng theo cặp chỉ phụ thuộc vào hiệu số $D(x) - D(x')$ (:numref:`fig_gan_pairing`). Cộng thêm bất kỳ hằng số $b$ nào vào $D$ đều giữ nguyên $\Phi(D + b) = \Phi(D)$. Do đó, dấu của một điểm số riêng lẻ $D(x')$ là tùy ý; thước đo độ chính xác tự nhiên thay vào đó là độ chính xác xếp hạng theo cặp $P(D(x) > D(x'))$.

<!--en:e53f715e-->
![Phân ngưỡng đơn mẫu (trái) so với chấm điểm hiệu số theo cặp (phải). Dịch chuyển mọi điểm số của bộ phê bình đi một hằng số $b$ làm thay đổi kết quả phân loại đơn mẫu quanh ngưỡng 0, nhưng giữ bất biến các hiệu số theo cặp $D(x) - D(x')$.](../img/mdl-gan-pairing.svg)

<!--en:2231494b-->
Trong hàm mục tiêu mất mát log đơn mẫu, bài toán cực đại hóa $V(D)$ tách rời theo từng điểm $x$. Trong :eqref:`eq_gan_rp`, mọi điểm đều liên kết với nhau qua hiệu số $D(x) - D(x')$, nhưng tính lõm vẫn mang lại một nghiệm tối ưu dạng đóng.

<!--en:2014a401-->
**Mệnh đề.** *$\Phi(D)$ là hàm lõm theo $D$, và khi $p$ cùng $q$ có chung miền giá, nó đạt cực đại tại $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$, duy nhất sai khác một hằng số cộng.*

<!--en:e7405a75-->
**Chứng minh.** Vì ánh xạ $D \mapsto D(x) - D(x')$ là tuyến tính và $\log \sigma$ lõm ngặt, nên $\Phi(D)$ lõm theo $D$ và lõm ngặt theo các hiệu điểm số. Lấy đạo hàm phiếm hàm của $\Phi(D)$ theo $D(t)$ (trong đó $t$ xuất hiện ở cả vai trò mẫu thật $x$ lẫn mẫu sinh $x'$) và sử dụng $\tfrac{d}{du} \log \sigma(u) = \sigma(-u)$ ta được:

<!--en:4714b0f3-->
Tính tại $D = \lambda = \log \rho$ (với $\rho = p/q$) cho $\sigma(\lambda(x') - \lambda(t)) = \rho(x')/(\rho(x') + \rho(t))$. Sử dụng $q\rho = p$, cả hai số hạng trong :eqref:`eq_gan_rp_stationarity` đều bằng $p(t) \int \frac{p(x)}{\rho(x) + \rho(t)}\,dx$, nên $\frac{\delta \Phi}{\delta D(t)} = 0$ ở mọi nơi. Nhờ tính lõm ngặt của $\log \sigma$ theo các hiệu điểm số, $D^\star = \lambda + c$ là nghiệm cực đại hóa duy nhất sai khác hằng số tịnh tiến $c$. $\blacksquare$

<!--en:2239329d-->
## Phân kỳ ghép cặp

<!--en:4c5af20e-->
### Ví dụ hai trạng thái

<!--en:0f51970b-->
Để thấy giá trị tối ưu của $\Phi(D)$ liên hệ thế nào với phân kỳ Jensen–Shannon, hãy xét không gian hai trạng thái $\{0, 1\}$ với $p = (0.8, 0.2)$ và $q = (0.2, 0.8)$. Một cặp có thứ tự $(a_1, a_2)$ được lấy với mẫu thật đứng trước tuân theo phân phối tích $P(a_1, a_2) = p(a_1)q(a_2)$, trong khi cặp có mẫu thật đứng sau tuân theo $Q(a_1, a_2) = q(a_1)p(a_2)$:

<!--en:6a711827-->
| cặp $(a_1, a_2)$ | $(0, 0)$ | $(1, 1)$ | $(0, 1)$ | $(1, 0)$ |

<!--en:88b04e94-->
| $P = p \otimes q$ (mẫu thật đứng trước) | 0.16 | 0.16 | 0.64 | 0.04 |

<!--en:5a42dbbb-->
| $Q = q \otimes p$ (mẫu thật đứng sau) | 0.16 | 0.16 | 0.04 | 0.64 |

<!--en:bbbc711f-->
Các cặp hòa $(0, 0)$ và $(1, 1)$ không mang thông tin nào về việc thành phần nào là mẫu thật, trong khi các cặp hỗn hợp $(0, 1)$ và $(1, 0)$ xác định thành phần thật với xác suất hậu nghiệm $0.64/(0.64 + 0.04) = 16/17 \approx 0.94$ (so với mức $0.80$ khi chỉ quan sát một mẫu đơn lẻ). Tại hiệu điểm số tối ưu $d = D^\star(0) - D^\star(1) = \lambda(0) - \lambda(1) = \log 16$, mức lợi đạt được so với đoán ngẫu nhiên ($\Phi(0) = -\log 2$) là $\sup_D \Phi(D) + \log 2 = 0.68\big(\log 2 - H_b(\tfrac{1}{17})\big) \approx 0.319$ nat, lớn gấp $1.66\times$ so với $\mathrm{JS}(p, q) = \log 2 - H_b(0.8) \approx 0.193$ nat, và bằng đúng $\mathrm{JS}(P, Q)$ giữa hai phân phối cặp $P$ và $Q$:

<!--en:88eff532-->
### Nâng lên độ đo tích

<!--en:aeadd9cd-->
Ta có thể chứng minh sự tương đương này trong trường hợp tổng quát bằng cách xem cặp có thứ tự $(a_1, a_2) \in \mathcal{X} \times \mathcal{X}$ như một quan sát duy nhất được lấy từ $P = p \otimes q$ (mẫu thật đứng trước) hoặc từ $Q = q \otimes p$ (mẫu thật đứng sau), rồi xét hàm mục tiêu mất mát log tiêu chuẩn của :numref:`sec_basic_gan` trên không gian $\mathcal{X} \times \mathcal{X}$ với bộ phê bình cặp $\mathcal{D}(a_1, a_2)$:

<!--en:76b6ed17-->
**Bổ đề (Nâng lên không gian tích).** *Đặt $P = p \otimes q$ và $Q = q \otimes p$. Khi đó:*

<!--en:a0795b87-->
1. *Log tỷ số mật độ trên không gian tích tách cộng tính: $\log \frac{dP}{dQ}(a_1, a_2) = \lambda(a_1) - \lambda(a_2)$.*

<!--en:e04eeeb6-->
2. *Mọi bộ phê bình hiệu phản đối xứng $\mathcal{D}(a_1, a_2) = D(a_1) - D(a_2)$ đều thỏa mãn $V_{P,Q}(\mathcal{D}) = 2\,\Phi(D)$.*

<!--en:35739379-->
3. *Việc giới hạn $\mathcal{D}$ trong lớp các bộ phê bình hiệu $D(a_1) - D(a_2)$ không làm giảm cận trên đúng: $\sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = \sup_{D} V_{P,Q}\big(D(a_1) - D(a_2)\big)$.*

<!--en:5f8c4f23-->
**Chứng minh.** Ý (1) suy ra ngay từ $\frac{dP}{dQ}(a_1, a_2) = \frac{p(a_1)q(a_2)}{q(a_1)p(a_2)} = \frac{\rho(a_1)}{\rho(a_2)}$. Với ý (2), dưới phân phối $Q$ ta có $(a_1, a_2) \sim q \otimes p$ và $-\mathcal{D}(a_1, a_2) = D(a_2) - D(a_1)$, nên cả hai kỳ vọng trong $V_{P,Q}(\mathcal{D})$ đều bằng $\Phi(D)$. Với ý (3), nghiệm cực đại không ràng buộc của $V_{P,Q}(\mathcal{D})$ là $\mathcal{D}^\star(a_1, a_2) = \log \frac{dP}{dQ}(a_1, a_2)$, mà theo ý (1) biểu thức này vốn đã có dạng hiệu $\lambda(a_1) - \lambda(a_2)$. $\blacksquare$

<!--en:97417d08-->
(Lưu ý rằng Tính chất 3 dựa riêng vào hàm liên kết logarit của hàm thưởng logistic; với những hàm thưởng khác như bình phương tối thiểu, bộ phê bình cặp tối ưu là một hàm phi tuyến của $\lambda(a_1) - \lambda(a_2)$ nên không tách cộng tính được; xem Bài tập :exref:`ex_relativistic-separability-choice-loss-replace`.)

<!--en:37effc34-->
**Định lý.** *Phân kỳ ghép cặp đã hiệu chuẩn $d_{\mathrm{Rp}}(p, q) := \sup_D \Phi(D) + \log 2$ thỏa mãn*

<!--en:e32df4d0-->
**Chứng minh.** Kết hợp Ý 2 và 3 của Bổ đề nâng với đồng nhất thức cực tiểu–cực đại Jensen–Shannon $\sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = 2\,\mathrm{JS}(P, Q) - 2\log 2$ (:numref:`sec_basic_gan`) cho ta $2\sup_D \Phi(D) = \sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = 2\,\mathrm{JS}(P, Q) - 2\log 2$, chứng minh được đẳng thức thứ nhất. Áp dụng đồng nhất thức độ chênh entropy $\mathrm{JS}(P, Q) = H(\tfrac{1}{2}(P + Q)) - \tfrac{1}{2}(H(P) + H(Q))$ (:numref:`sec_basic_gan`) cùng tính chất $H(p \otimes q) = H(q \otimes p) = H(p) + H(q)$ ta thu được đẳng thức thứ hai. $\blacksquare$

<!--en:c0e3aa8c-->
Thay trực tiếp $D^\star = \lambda$ vào :eqref:`eq_gan_rp` cũng cho biểu thức kỳ vọng tường minh:

<!--en:2d7c6be6-->
và đồng nhất thức thông tin tương hỗ $\mathrm{JS}(P, Q) = I((a_1, a_2); y)$ (:numref:`sec_basic_gan`) trên không gian cặp cho thấy với một cặp được sắp thứ tự ngẫu nhiên $(a_1, a_2)$ có nhãn thứ tự $y \in \{0, 1\}$,

<!--en:efe739f7-->
### Cận thông tin

<!--en:85a970cb-->
Sử dụng :eqref:`eq_gan_rp_mi`, ta có thể liên hệ trực tiếp $d_{\mathrm{Rp}}(p, q)$ với $\mathrm{JS}(p, q)$. Mỗi thành phần biên $a_k$ của cặp sắp thứ tự ngẫu nhiên có phân phối $m = (p+q)/2$ và mang $I(a_k; y) = \mathrm{JS}(p, q)$ nat thông tin về nhãn thứ tự $y$, đồng thời $a_1$ và $a_2$ độc lập có điều kiện khi biết $y$ ($H(a_2 \mid a_1, y) = H(a_2 \mid y)$). Theo quy tắc dây chuyền của thông tin tương hỗ:

<!--en:df9aaac2-->
Vì $I(a_2; y \mid a_1) \geq 0$, $I(a_1; a_2) \geq 0$ và $d_{\mathrm{Rp}}(p, q) \leq \log 2$, ta thu được các cận kẹp chặt:

<!--en:10136a66-->
Gần trạng thái cân bằng ($q \to p$), $I(a_1; a_2)$ có bậc bốn theo $p - q$ trong khi $\mathrm{JS}(p, q)$ có bậc hai, do đó $d_{\mathrm{Rp}}(p, q) \approx 2\,\mathrm{JS}(p, q)$ (Bài tập :exref:`ex_relativistic-gap-twice-js`). Khi $p$ và $q$ có miền giá rời nhau, cả $\mathrm{JS}(p, q)$ lẫn $d_{\mathrm{Rp}}(p, q)$ đều bão hòa tại $\log 2$.

<!--en:320e9bf1-->
## Xếp hạng và độ bao phủ mode

<!--en:2426c181-->
### Trọng số hạng tương đối tính

<!--en:6917859b-->
Lấy đạo hàm của $\Phi(D)$ theo tham số bộ sinh $\theta$ thông qua $x' = G(z)$ ta được:

<!--en:bbf42228-->
Trong công thức tổng bằng 0 dạng bão hòa (cực tiểu hóa $\Phi$), mỗi mẫu sinh được đẩy dọc theo $\nabla_\theta D(G(z))$ với trọng số $w_{\textrm{Rp}}(x')$, tức xác suất làm mềm để $x'$ xếp hạng cao hơn một mẫu thật lấy ngẫu nhiên $x \sim p$. Trong công thức không bão hòa (`rpgan_loss_G`, cực tiểu hóa $-\mathbb{E}[\log \sigma(D(x') - D(x))]$), trọng số trở thành $1 - w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x) - D(x'))]$. Khác với các trọng số đơn mẫu $\sigma(\pm D(x'))$ vốn chỉ so sánh $D(x')$ với 0, trọng số tương đối tính so sánh $D(x')$ với phân phối điểm số của mẫu thật $D(x)$ và bất biến trước mọi phép dịch chuyển hằng của $D$.

<!--en:64e667b5-->
### Bề mặt mất mát ghép cặp cố định và mọi cặp

<!--en:af38e704-->
Liệu xếp hạng theo cặp có loại bỏ được các điểm cực tiểu địa phương gây bỏ sót mode hay không? :citet:`Sun.Fang.Schwing.2020` đã phân tích bài toán rời rạc gồm $n$ điểm thật phân biệt $x_1, \ldots, x_n$ và $n$ điểm sinh di chuyển tự do $x'_1, \ldots, x'_n$ được đánh giá tại bộ phê bình phản hồi tốt nhất chính xác $D$:

<!--en:c88714c2-->
Ở đây $\mathcal{E}_{\mathrm{GAN}}$ là hàm mục tiêu đơn mẫu cổ điển, $\mathcal{E}_{\mathrm{diag}}$ là hàm mục tiêu *ghép cặp cố định* (trong đó điểm thật $x_i$ được ghép cố định với điểm sinh $x'_i$), còn $\mathcal{E}_{\mathrm{all}}$ lấy trung bình trên toàn bộ $n^2$ cặp thật–sinh. Một cấu hình mà mọi $x'_i$ đều rơi vào các điểm thật nhưng có ít nhất hai điểm trùng nhau (bỏ lại một điểm thật nào đó chưa được bao phủ) được gọi là một *va chạm*. :citet:`Sun.Fang.Schwing.2020` chứng minh rằng mọi va chạm (có tất cả $n^n - n!$ cấu hình như vậy) đều là cực tiểu địa phương ngặt của $\mathcal{E}_{\mathrm{GAN}}$, trong khi $\mathcal{E}_{\mathrm{diag}}$ luôn có một đường thoát không tăng từ mọi va chạm về điểm cực tiểu toàn cục $-\log 2$.

<!--en:cf90bd07-->
Ta có thể kiểm chứng trực tiếp điều này với $n = 2$ và $n = 3$. Với hai phân phối thực nghiệm $\hat p$ và $\hat q$, ta có $\mathcal{E}_{\mathrm{GAN}} = \mathrm{JS}(\hat p, \hat q) - \log 2$ và $\mathcal{E}_{\mathrm{all}} = \mathrm{JS}(\hat p \otimes \hat q, \hat q \otimes \hat p) - \log 2$, trong khi $\mathcal{E}_{\mathrm{diag}}$ bằng $-\log 2$ nhân với tỷ lệ các cung có hướng $i \to \text{gen}[i]$ nằm trên một chu trình (Bài tập :exref:`ex_relativistic-random-repairing`).

<!--en:a052f601-->
Dịch chuyển $x'_2$ từ $0$ sang $0.1$ làm tăng cả mất mát cổ điển lẫn mất mát mọi cặp (xác nhận rằng va chạm `[0, 0]` là cực tiểu địa phương ngặt đối với cả hai), nhưng giữ nguyên mất mát ghép cặp cố định ở mức $-\frac{1}{2}\log 2$. Để kiểm tra có hệ thống toàn bộ $n^n$ cấu hình, hàm `count_bad_minima(n)` thử từng phép gán trước các nhiễu loạn cục bộ sinh từ `small_moves(gen)`:

<!--en:351b1bc5-->
Chạy `count_bad_minima` với $n \in \{2, 3\}$ sẽ so sánh số lượng điểm cực tiểu địa phương ngặt dưới tối ưu của từng hàm mục tiêu với số lượng va chạm lý thuyết $n^n - n!$:

<!--en:108672dd-->
Điều then chốt là phép liệt kê cho thấy trong khi mất mát ghép cặp cố định $\mathcal{E}_{\mathrm{diag}}$ không có điểm cực tiểu va chạm nào, thì mất mát mọi cặp $\mathcal{E}_{\mathrm{all}}$ lại có đủ cả $n^n - n!$ điểm cực tiểu va chạm, giống hệt $\mathcal{E}_{\mathrm{GAN}}$. Vì huấn luyện theo minibatch tiêu chuẩn lấy mẫu lại các minibatch thật và sinh độc lập ở mỗi bước, hàm mục tiêu kỳ vọng của nó qua các phép ghép cặp ngẫu nhiên chính là $\mathcal{E}_{\mathrm{all}}$ chứ không phải $\mathcal{E}_{\mathrm{diag}}$ (Bài tập :exref:`ex_relativistic-random-repairing`). Như vậy, định lý bề mặt mất mát của :citet:`Sun.Fang.Schwing.2020` chỉ áp dụng cho phép ghép cố định một–một, còn bất kỳ lợi ích bao phủ mode nào của RpGAN theo minibatch đều phải được kiểm chứng bằng thực nghiệm (:numref:`sec_gan_convergence`).

<!--en:b7bf1cc2-->
### Ghép cặp bão hòa và không bão hòa trong huấn luyện

<!--en:24b2d63c-->
Cả mất mát bộ sinh bão hòa ($\Phi$) lẫn mất mát bộ sinh không bão hòa (`rpgan_loss_G`) đều có chung cực tiểu toàn cục $q = p$. Khi $p$ và $q$ đã chồng lấp sẵn, như trên bài toán kiểm chuẩn hỗn hợp Gauss 3 mode của :numref:`subsec_gan_objectives_testbed`, cả hai biến thể đều hội tụ về phạm vi vài phần nghìn nat:

<!--en:2288bd7b-->
Cả hai nhánh đều khớp dữ liệu đến mức vài phần nghìn nat hoặc thấp hơn. Các lần chạy không bão hòa vượt ngưỡng 0.01 nat trong khoảng từ bước 2200 đến 2600, giống như hàm mất mát logistic trong :numref:`sec_gan_objectives`, nên việc ghép cặp không làm giảm chất lượng khớp; còn các lần chạy bão hòa, nhờ có trọng số không nhỏ khi ở gần dữ liệu, thậm chí vượt ngưỡng sớm hơn tại bước 1800 trong mọi lần chạy.

<!--en:2b05de8b-->
Tuy nhiên, khi bộ sinh khởi đầu ở xa dữ liệu ($\theta_0 = 6$ trong hàm `d2l.train_shift` từ :numref:`subsec_gan_objectives_separated_start`), mọi mẫu sinh đều bị xếp hạng thấp hơn rất xa so với mọi mẫu thật ($D(x') \ll D(x)$), đẩy trọng số hạng bão hòa $w_{\textrm{Rp}}(x')$ về không:

<!--en:b9dc8c9e-->
Xuất phát từ $\theta_0 = 6$, bộ sinh ghép cặp bão hòa có gradient trung vị thấp hơn $5 \times 10^{-4}$ và vẫn mắc kẹt tại $\theta \approx 6.00$ sau 1500 bước, trong khi bộ sinh ghép cặp không bão hòa (`rpgan_loss_G`) nhận gradient cỡ $\sim 3$ và đạt $|\theta| < 0.5$ quanh bước 330 trên mọi hạt giống ngẫu nhiên. Vì vậy ta sử dụng hàm mất mát ghép cặp không bão hòa xuyên suốt các mục còn lại của chương.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:637dea50-->
Hàm mục tiêu ghép cặp tương đối tính (RpGAN) cực đại hóa log hợp lý Bradley–Terry $\Phi(D) = \mathbb{E}_{x \sim p, x' \sim q}[\log \sigma(D(x) - D(x'))]$ của việc xếp một mẫu thật cao hơn một mẫu sinh, qua đó khôi phục log tỷ số mật độ $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$ sai khác một hằng số cộng. Nâng cặp $(a_1, a_2)$ lên không gian tích $\mathcal{X} \times \mathcal{X}$ cho thấy giá trị tối ưu đã hiệu chuẩn $d_{\mathrm{Rp}}(p, q) = \sup_D \Phi(D) + \log 2$ bằng đúng $\mathrm{JS}(p \otimes q, q \otimes p) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$, thỏa mãn $\mathrm{JS}(p, q) \leq d_{\mathrm{Rp}}(p, q) \leq \min(2\,\mathrm{JS}(p, q), \log 2)$. Mặc dù phép ghép cố định một–một $\mathcal{E}_{\mathrm{diag}}$ loại bỏ được các cực tiểu va chạm gây bỏ sót mode rời rạc tại bộ phê bình phản hồi tốt nhất, việc lấy mẫu lại minibatch độc lập tính trung bình quay về hàm mục tiêu mọi cặp $\mathcal{E}_{\mathrm{all}}$ và vẫn giữ nguyên các cực tiểu đó. Cuối cùng, khi các mẫu sinh nằm xa dữ liệu, trọng số hạng bão hòa $w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x') - D(x))]$ bị triệt tiêu, trong khi trọng số không bão hòa $1 - w_{\textrm{Rp}}(x')$ duy trì gần mức $1$ và bảo toàn gradient cho bộ sinh.

<!--en:2294243a-->
## Bài tập

<!--en:d378be3e-->
1. [code] **Trọng số hạng bão hòa và không bão hòa.** Xét không gian rời rạc 5 trạng thái với phân phối dữ liệu $p = (0.35, 0.25, 0.20, 0.12, 0.08)$ và phân phối bộ sinh $q = (0.02, 0.05, 0.13, 0.30, 0.50)$.
    1. Sử dụng hàm `js` từ ô mã hai trạng thái, hãy tính $\mathrm{JS}(p, q)$ và $d_{\mathrm{Rp}}(p, q)$, đồng thời kiểm chứng rằng $\mathrm{JS}(P, Q)$ trên 25 trạng thái cặp khớp với $\sup_D \Phi(D) + \log 2$ tại $D = \lambda$ ($\approx 0.234$ và $0.377$).
    1. Hãy tính trọng số bão hòa $w_{\mathrm{Rp}}$ (:eqref:`eq_gan_rp_weights`) và trọng số không bão hòa $1 - w_{\mathrm{Rp}}$ tại từng trạng thái dưới $D = \lambda$, rồi so sánh kỳ vọng theo $q$ của chúng.
    1. Tại $D = \lambda$, hãy chứng minh rằng $\mathbb{E}_{x' \sim q}[w_{\mathrm{Rp}}(x')] = \iint \frac{P Q}{P + Q}\, da_1\, da_2 \leq \tfrac12$, dấu bằng xảy ra khi và chỉ khi $q = p$, và đại lượng này tiến về không khi miền giá của $p$ và $q$ tách rời nhau.
    1. Hãy chạy `d2l.train_shift` với bộ phê bình ghép cặp cùng cả hai hàm mất mát bộ sinh từ các độ lệch khởi tạo `theta0` $\in \{1, 2, 3, 4\}$ (ba hạt giống ngẫu nhiên cho mỗi giá trị) để tìm khoảng cách tách biệt mà tại đó bộ sinh bão hòa bị đình trệ.
   :exlabel:`ex_relativistic-zero-sum-weights`

<!--en:d3b008b1-->
1. **Độ chênh giữa $d_{\mathrm{Rp}}$ và $2\,\mathrm{JS}(p, q)$.** ● Xét cặp sắp thứ tự ngẫu nhiên $(a_1, a_2)$ cùng nhãn thứ tự $y$ của nó từ :eqref:`eq_gan_rp_mi`.
    1. Hãy chứng minh rằng $a_1$ và $a_2$ độc lập có điều kiện khi biết $y$, và $I(a_k; y) = \mathrm{JS}(p, q)$ với $k \in \{1, 2\}$.
    1. Khi $p$ và $q$ có miền giá rời nhau, hãy tính trực tiếp $I(a_1; a_2)$ từ phân phối hỗn hợp cặp $\tfrac12(P + Q)$ và kiểm chứng rằng $I(a_1; a_2) = \mathrm{JS}(p, q) = \log 2$.
    1. Với một nhiễu loạn cục bộ $q = p\,(1 + \epsilon v)$ thỏa mãn $\mathbb{E}_p[v] = 0$, hãy chứng minh rằng $\mathrm{JS}(p, q) = \Theta(\epsilon^2)$ trong khi $I(a_1; a_2) = \Theta(\epsilon^4)$, từ đó suy ra $d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q) \to 2$ khi $\epsilon \to 0$.
    1. Hãy kiểm chứng bằng số đẳng thức $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$ trên phân phối 5 trạng thái của Bài tập :exref:`ex_relativistic-zero-sum-weights`.
   :exlabel:`ex_relativistic-gap-twice-js`

<!--en:90c57ade-->
1. **Hai phân phối Gauss.** Đặt $p = \mathcal{N}(0, I_d)$ và $q = \mathcal{N}(\mu, I_d)$ trên $\mathbb{R}^d$.
    1. Hãy chứng minh rằng $\lambda(x)$ là hàm affine theo $x$ và biến $u = \lambda(x') - \lambda(x)$ trong :eqref:`eq_gan_rp_explicit` tuân theo phân phối Gauss; hãy tìm kỳ vọng và phương sai của nó.
    1. Hãy biểu diễn $\mathrm{JS}(p, q)$ dưới cùng dạng thức đó và tìm hằng số co giãn $c$ sao cho $\mathrm{JS}\big(p, \mathcal{N}(c\mu, I_d)\big) = d_{\mathrm{Rp}}(p, q)$ với mọi $\mu$.
    1. Hãy tính $d_{\mathrm{Rp}}(p, q)$ và $\mathrm{JS}(p, q)$ bằng phép cầu phương 1D với $\|\mu\| \in \{0.1, 1, 2, 4\}$, rồi so sánh tỷ số của chúng với các giới hạn cục bộ và giới hạn tách biệt lớn.
   :exlabel:`ex_relativistic-two-gaussians`

<!--en:56c1a17f-->
1. **Tính tách được của bộ phê bình cặp.** ● Thay $\log \sigma$ trong :eqref:`eq_gan_rp` bằng một hàm thưởng lõm tổng quát $\ell$, thu được $\Phi_\ell(D) = \mathbb{E}_{x \sim p, x' \sim q}[\ell(D(x) - D(x'))]$.
    1. Với hàm thưởng bình phương tối thiểu $\ell(t) = -(1 - t)^2$, hãy chứng minh rằng bộ phê bình cặp tối ưu không ràng buộc trên $\mathcal{X} \times \mathcal{X}$ là $2\eta - 1 = \tanh\big(\tfrac{\lambda(a_1) - \lambda(a_2)}{2}\big)$ với $\eta = P/(P + Q)$, vốn không tách cộng tính được dưới dạng $D(a_1) - D(a_2)$.
    1. Trên ví dụ 5 trạng thái của Bài tập :exref:`ex_relativistic-zero-sum-weights`, hãy tính độ chênh giữa giá trị tối ưu cặp không ràng buộc và $\sup_{D \in \mathbb{R}^5} 2\,\Phi_\ell(D)$.
    1. Dưới hàm thưởng logistic với xác suất tiên nghiệm thứ tự mất cân bằng $\alpha \neq \tfrac12$, hãy suy dẫn bộ phê bình cặp tối ưu Bayes và chỉ ra lớp hàm hiệu $D(a_1) - D(a_2)$ cần được bổ sung như thế nào để đạt được nghiệm tối ưu đó.
   :exlabel:`ex_relativistic-separability-choice-loss-replace`

<!--en:bc16e062-->
1. [code] **Ghép cặp cố định so với ghép cặp lại ngẫu nhiên.** ●●
    1. Hãy chứng minh quy tắc chu trình được dùng trong `losses` cho $\mathcal{E}_{\mathrm{diag}}$: trên bất kỳ cung có hướng không thuộc chu trình nào, bộ phê bình đều có thể đẩy $D(x_i) - D(x'_i) \to +\infty$ làm mất mát của cung đó triệt tiêu, trong khi dọc theo một chu trình độ dài $k$ tổng các hiệu số bằng không nên tính lõm của $\log \sigma$ cho giá trị cực đại $-k\log 2$ khi các điểm số bằng nhau.
    1. Hãy mở rộng `count_bad_minima` sang $n = 4$ (256 cấu hình) và kiểm chứng số lượng cực tiểu cho $\mathcal{E}_{\mathrm{GAN}}$, $\mathcal{E}_{\mathrm{all}}$ và $\mathcal{E}_{\mathrm{diag}}$.
    1. Hãy định nghĩa hàm mục tiêu phản hồi tốt nhất lấy trung bình trên mọi hoán vị $\frac{1}{n!} \sum_\pi \sup_D \frac{1}{n} \sum_i \log \sigma(D(x_i) - D(x'_{\pi(i)}))$ và đếm số cực tiểu địa phương ngặt dưới tối ưu của nó với $n = 3$. Hãy so sánh chế độ này với một bộ phê bình thích nghi chậm qua nhiều minibatch ghép cặp ngẫu nhiên (vốn đối mặt với $\mathcal{E}_{\mathrm{all}}$).
   :exlabel:`ex_relativistic-random-repairing`

<!--en:adb62eb1-->
[Thảo luận](https://d2l.discourse.group/t/36810)

<!--en:6b6051e4-->
Hàm mục tiêu tương đối tính và xếp hạng theo cặp<br>**bộ phê bình ghép cặp Bradley–Terry · tính bất biến dịch chuyển · phân kỳ JS trên độ đo tích · các cận thông tin · bề mặt mất mát ghép cặp cố định và ngẫu nhiên**

<!--en:fa64a2ec-->
::: {.slide title="Từ ngưỡng tuyệt đối đến xếp hạng theo cặp"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:1e28327e-->
Một bộ phân biệt đơn mẫu chấm điểm từng quan sát $x$ so với ngưỡng 0 cố định ($D(x) \gtrless 0$), trong khi các mô hình thị hiếu theo cặp, chẳng hạn mô hình phần thưởng Bradley–Terry trong RLHF, dự đoán ứng viên nào tốt hơn trong hai ứng viên dựa trên hiệu điểm số của chúng:

<!--en:5088f224-->
- **Tính mong manh của ngưỡng trước phép dịch chuyển điểm số:** Cộng thêm hằng số $b$ vào mọi điểm số của bộ phê bình sẽ lật ngược các phán quyết phân ngưỡng đơn mẫu quanh $0$, mặc dù thứ tự tương đối giữa mẫu thật và mẫu sinh hoàn toàn không đổi.

<!--en:a1121de6-->
- **Ghép cặp tương đối tính (RpGAN; Jolicoeur-Martineau, 2019):** Ghép một mẫu thật $x \sim p$ với một mẫu sinh $x' \sim q$ và dự đoán thành viên nào là thật từ hiệu số $D(x) - D(x')$.

<!--en:0bfa90d6-->
- **Ba câu hỏi cốt lõi:** (1) Bộ xếp hạng tối ưu có còn ước lượng $\lambda(x) = \log(p(x)/q(x))$ không? (2) Nó đo phân kỳ nào? (3) Khi nào xếp hạng theo cặp ngăn được sụp đổ mode?

<!--en:5720a4f4-->
::: {.slide title="Hàm mục tiêu ghép cặp Bradley–Terry (RpGAN)"}

<!--en:4704b0ac-->
[Công thức và lập trình]{.kicker}

<!--en:c1ec06c7-->
Cho một cặp độc lập $(x, x')$ với $x \sim p$ và $x' \sim q$, hàm mục tiêu ghép cặp tương đối tính mô hình hóa xác suất để $x$ xếp trên $x'$ thông qua **hàm hợp lý Bradley–Terry** $\sigma(D(x) - D(x'))$:

<!--en:e37eeb14-->
- Bộ phê bình cực đại hóa $\Phi(D)$ (tức cực tiểu hóa $-\Phi(D) = \mathbb{E}[\operatorname{softplus}(D(x') - D(x))]$ trên các cặp tương ứng $(x_i, x'_i)$ trong minibatch), còn hàm mất mát bộ sinh không bão hòa thực tế `rpgan_loss_G` hoán đổi vị trí hai đối số:

<!--en:fd363a8e-->
::: {.slide title="Tính bất biến dịch chuyển và bộ phê bình ghép cặp tối ưu"}

<!--en:8fc0c5eb-->
[Định lý tối ưu]{.kicker}

<!--en:e8eaf26e-->
- **Tính bất biến dịch chuyển:** Với mọi hằng số $b \in \mathbb{R}$, ta có $\Phi(D + b) = \Phi(D)$. Dấu của một điểm số riêng lẻ $D(x')$ là tùy ý; hãy theo dõi **độ chính xác xếp hạng theo cặp** $P(D(x) > D(x'))$.

<!--en:c123e5dc-->
- **Bộ xếp hạng tối ưu duy nhất:** Vì $\log \sigma$ lõm ngặt, cho đạo hàm phiếm hàm $\delta \Phi / \delta D(t)$ bằng không sẽ xác định duy nhất $D^\star(x) = \lambda(x) + c$ sai khác một hằng số tịnh tiến $c$.

<!--en:384990e3-->
::: {.slide title="Ví dụ minh họa: xếp hạng theo cặp trên hai trạng thái"}

<!--en:b1fd6283-->
[Tính toán cụ thể]{.kicker}

<!--en:b6177ede-->
Xét không gian hai trạng thái $\{0, 1\}$ với $p = (0.8, 0.2)$ và $q = (0.2, 0.8)$. Hãy so sánh phân phối tích $P = p \otimes q$ (mẫu thật đứng trước) với $Q = q \otimes p$ (mẫu thật đứng sau):

<!--en:5a7ad8de-->
| Cặp có thứ tự $(a_1, a_2)$ | $(0, 0)$ (hòa) | $(1, 1)$ (hòa) | $(0, 1)$ (hỗn hợp) | $(1, 0)$ (hỗn hợp) |

<!--en:8ddcabeb-->
| **$P = p \otimes q$ (mẫu thật đứng trước)** | $0.16$ | $0.16$ | **$0.64$** | $0.04$ |

<!--en:84b72ec3-->
| **$Q = q \otimes p$ (mẫu thật đứng sau)** | $0.16$ | $0.16$ | $0.04$ | **$0.64$** |

<!--en:eb156980-->
- Hai cặp hòa $(0, 0)$ và $(1, 1)$ không mang thông tin thứ tự nào, trong khi cặp hỗn hợp $(0, 1)$ xác định thành phần thật với xác suất hậu nghiệm $\frac{0.64}{0.64 + 0.04} = \frac{16}{17} \approx 94.1\%$ (so với $80\%$ khi quan sát một mẫu đơn).

<!--en:2a3ddb1d-->
- Tại $D^\star(0) - D^\star(1) = \lambda(0) - \lambda(1) = \log 16$, mức lợi $\sup_D \Phi(D) + \log 2 \approx 0.319$ nat bằng đúng $\mathrm{JS}(P, Q)$ (lớn gấp $1.66\times$ so với $\mathrm{JS}(p, q) \approx 0.193$ nat):

<!--en:22143f9d-->
::: {.slide title="Nâng lên không gian tích: vì sao hiệu điểm số là đủ"}

<!--en:38fb7b94-->
[Bổ đề nâng]{.kicker}

<!--en:07bca067-->
- **Trò chơi mất mát log trên không gian tích:** Xem mỗi cặp có thứ tự $(a_1, a_2)$ là một mẫu lấy từ $P = p \otimes q$ (mẫu thật đứng trước) so với $Q = q \otimes p$ (mẫu thật đứng sau).

<!--en:dfad0bd0-->
- **Không có độ hụt khi thu hẹp lớp hàm:** Vì nghiệm cực đại cặp không ràng buộc $\mathcal{D}^\star(a_1, a_2) = \lambda(a_1) - \lambda(a_2)$ vốn đã có dạng hiệu, việc giới hạn bộ phê bình về dạng $\mathcal{D}(a_1, a_2) = D(a_1) - D(a_2)$ vẫn đạt đúng cận trên đúng $V_{P,Q} = 2\,\Phi(D)$.

<!--en:b6f033e4-->
::: {.slide title="Định lý: phân kỳ ghép cặp đã hiệu chuẩn"}

<!--en:fab0cf90-->
[Phân kỳ Jensen–Shannon trên không gian tích]{.kicker}

<!--en:1096a682-->
- **Dạng entropy và kỳ vọng tường minh:** Bằng $H(\frac{1}{2}(p \otimes q + q \otimes p)) - H(p) - H(q) = \log 2 - \mathbb{E}_{p,q}[\log(1 + \frac{q(x)p(x')}{p(x)q(x')})]$.

<!--en:d60f9f9b-->
- **Diễn giải theo thông tin tương hỗ:** Với một cặp sắp thứ tự ngẫu nhiên $(a_1, a_2)$ có nhãn thứ tự $y \in \{0, 1\}$, đại lượng $d_{\mathrm{Rp}}(p, q) = I((a_1, a_2); y)$ chính là lượng thông tin mà cặp đó mang lại về việc thành viên nào là mẫu thật.

<!--en:ac634560-->
::: {.slide title="Cận thông tin: so sánh d_Rp và JS"}

<!--en:63971820-->
[Quy tắc dây chuyền của thông tin tương hỗ]{.kicker}

<!--en:b25b22fe-->
- **Gần trạng thái cân bằng ($q \to p$):** Độ dư thừa $I(a_1; a_2) = \Theta(\|p - q\|^4)$ triệt tiêu nhanh hơn $\mathrm{JS}(p, q) = \Theta(\|p - q\|^2)$, nên $d_{\mathrm{Rp}}(p, q) \approx 2\,\mathrm{JS}(p, q)$.

<!--en:80302fd1-->
- **Cận kẹp tổng quát:** $\mathrm{JS}(p, q) \le d_{\mathrm{Rp}}(p, q) \le \min(2\,\mathrm{JS}(p, q), \log 2)$, vẫn bão hòa tại $\log 2$ trên các miền giá rời nhau.

<!--en:7f9bbdc9-->
::: {.slide title="Trọng số hạng tương đối tính trong cập nhật bộ sinh"}

<!--en:53d1dafc-->
[Đánh trọng số gradient trên từng mẫu]{.kicker}

<!--en:b00f11f1-->
- **Trọng số hạng bão hòa so với không bão hòa:** $w_{\textrm{Rp}}(x')$ là xác suất thắng kỳ vọng của $x'$ trước dữ liệu thật $x \sim p$; `rpgan_loss_G` sử dụng $1 - w_{\textrm{Rp}}(x') = \mathbb{E}_p[\sigma(D(x) - D(x'))] \approx 1$ khi $D(x') \ll D(x)$.

<!--en:39568240-->
- **So sánh bất biến dịch chuyển:** Đối chiếu $D(x')$ trực tiếp với phân phối điểm số hiện hành của các mẫu thật $D(x)$ thay vì một ngưỡng 0 cố định.

<!--en:facbc8de-->
::: {.slide title="Bề mặt bao phủ mode rời rạc: ba hàm mục tiêu"}

<!--en:987570b1-->
[Phân tích của Sun, Fang và Schwing]{.kicker}

<!--en:ef6f19f6-->
- **Ba chế độ ghép cặp:** $\mathcal{E}_{\mathrm{GAN}} = \mathrm{JS}(\hat{p}, \hat{q}) - \log 2$ (đơn mẫu), $\mathcal{E}_{\mathrm{diag}}$ (ghép cố định 1-đối-1 $x_i \leftrightarrow x'_i$) và $\mathcal{E}_{\mathrm{all}} = d_{\mathrm{Rp}}(\hat{p}, \hat{q}) - \log 2$ (tất cả $n^2$ cặp).

<!--en:17c54863-->
- **Va chạm ($n^n - n!$ cấu hình):** Mọi điểm sinh $x'_i$ đều nằm trên tập điểm thật $\{x_1, \ldots, x_n\}$ nhưng có ít nhất hai điểm trùng nhau, bỏ lại ít nhất một mode thật chưa được phủ.

<!--en:a8a71a1b-->
::: {.slide title="Bước ra khỏi va chạm: ghép cặp cố định và mọi cặp"}

<!--en:19d5f5e9-->
[Quy tắc chu trình trên đồ thị có hướng]{.kicker}

<!--en:08e935b0-->
Dưới phép ghép cặp cố định $\mathcal{E}_{\mathrm{diag}}$, hãy vẽ một mũi tên có hướng từ mỗi chỉ số thật $i$ sang vị trí của điểm sinh được ghép cặp với nó là $x'_i$. Dọc theo bất kỳ chu trình có hướng nào, các hiệu điểm số $\sum (D(x_i) - D(x'_i)) = 0$ triệt tiêu nhau, nên tính lõm của $\log\sigma$ buộc các điểm số phải hòa nhau ($-\log 2$ trên mỗi cung thuộc chu trình); trên các mũi tên không thuộc chu trình, $D(x_i) - D(x'_i) \to +\infty$ đạt mức $0$:

<!--en:7f3ea63d-->
- Khi cả hai điểm sinh cùng va chạm trên $x_1$ (`[0, 0]`) rồi $x'_2$ bước tách ra về phía $x_2$ (`[0, 0.1]`), cả $\mathcal{E}_{\mathrm{GAN}}$ lẫn $\mathcal{E}_{\mathrm{all}}$ đều **tăng ngặt** (từ $-0.477$ và $-0.347$ lên $-0.347$ và $-0.173$), giữ chặt $x'_2$ tại điểm va chạm.

<!--en:d7661e01-->
- Dưới phép ghép cặp cố định $\mathcal{E}_{\mathrm{diag}}$, khuyên $1 \to 1$ giữ nguyên trạng thái hòa tại $-\log 2$ trong khi cung không chu trình $2 \to x'_2$ giữ ở mức $0$, nên hàm mất mát **hoàn toàn phẳng** tại $-0.5\log 2 \approx -0.347$ suốt quãng đường tiến tới $x_2$.

<!--en:c7e13e66-->
::: {.slide title="Liệt kê các điểm cực tiểu va chạm dưới tối ưu"}

<!--en:ea5dd031-->
[Ghép cặp cố định so với ghép cặp lại theo minibatch]{.kicker}

<!--en:a97188e2-->
Đếm trên toàn bộ các phép gán thuộc $\{0, \ldots, n-1\}^n$ ($n = 2, 3$) số cấu hình va chạm là cực tiểu địa phương ngặt:

<!--en:d13cacf2-->
::: {.slide title="Vì sao huấn luyện minibatch gặp phải va chạm mọi cặp"}

<!--en:e623fc07-->
[Cạm bẫy thực tế]{.kicker}

<!--en:8a452706-->
- **Điều Sun và cộng sự (2020) đã chứng minh:** Hàm mục tiêu ghép cố định một–một $\mathcal{E}_{\mathrm{diag}}$ có **$0$** cực tiểu địa phương va chạm dưới tối ưu ($0$ so với $n^n - n!$), vì bất kỳ điểm va chạm $x'_i$ nào không nằm trên chu trình có hướng đều có thể di chuyển về phía $x_i$ dọc theo một vùng cao nguyên phẳng.

<!--en:1dc1d638-->
- **Điều xảy ra khi ghép cặp lại theo minibatch:** Lấy mới các minibatch độc lập từ $p$ và $q$ ở mỗi bước sẽ lấy trung bình qua các phép ghép cặp ngẫu nhiên, tức tính **kỳ vọng mọi cặp** $\mathcal{E}_{\mathrm{all}} = d_{\mathrm{Rp}}(\hat{p}, \hat{q}) - \log 2$ (vốn vẫn giữ nguyên toàn bộ $n^n - n!$ cực tiểu va chạm).

<!--en:3bb4f5ae-->
- **Điểm cốt lõi:** Trong §{sec_gan_convergence}, thí nghiệm thiết kế $2 \times 2$ trên 25 phân phối Gauss xác nhận rằng chính lượng phạt gradient $R_1 + R_2$, chứ không phải riêng phép ghép cặp, mới là yếu tố thúc đẩy độ bao phủ mode.

<!--en:bb42fd8a-->
::: {.slide title="Ghép cặp bão hòa và không bão hòa khi ở gần dữ liệu"}

<!--en:b06a0c81-->
[Bài toán kiểm chuẩn hỗn hợp chồng lấp]{.kicker}

<!--en:6a6444c0-->
Khi $p$ và $q$ đã chồng lấp sẵn, như trên bài toán kiểm chuẩn hỗn hợp Gauss 2D gồm 3 thành phần ($\mathrm{JS}(p, q_0) = 0.529$ nat), cả mất mát bộ sinh ghép cặp bão hòa ($\min_G \Phi(D)$, trọng số $w_{\textrm{Rp}}$) lẫn mất mát ghép cặp không bão hòa (`rpgan_loss_G`, trọng số $1 - w_{\textrm{Rp}}$) đều hội tụ về phạm vi vài phần nghìn nat:

<!--en:63532489-->
- Ở gần phân phối dữ liệu, các mẫu sinh thường xuyên xếp trên các mẫu thật ($w_{\textrm{Rp}}(x') \approx \frac{1}{2}$), nên không trọng số nào bị bão hòa, và nhánh bão hòa thậm chí còn vượt ngưỡng $\mathrm{JS} < 0.01$ nat sớm hơn đôi chút (bước $1{,}800$ so với $2{,}200\text{--}2{,}600$).

<!--en:8b6caa9a-->
::: {.slide title="Cách xa sáu đơn vị: ghép cặp bão hòa bị đình trệ"}

<!--en:a50ee01c-->
[Bài toán kiểm chuẩn khởi đầu tách biệt]{.kicker}

<!--en:5e65481b-->
Khi khởi tạo ở xa dữ liệu tại $\theta_0 = 6.0$ trong bài toán tịnh tiến phân phối Gauss 1D ($p = \mathcal{N}(0, 1)$, $q_\theta = \mathcal{N}(\theta, 1)$), mọi mẫu sinh đều xếp thấp hơn rất xa so với mọi mẫu thật ($D(x') \ll D(x)$), đẩy $w_{\textrm{Rp}}(x') = \mathbb{E}_p[\sigma(D(x') - D(x))] \to 0$:

<!--en:3e06eb82-->
**Vì sao ta luôn dùng `rpgan_loss_G`:** Tại $\theta_0 = 6.0$, bộ sinh ghép cặp bão hòa nhận gradient trung vị dưới $5 \times 10^{-4}$ và vẫn mắc kẹt ở $\theta = 6.00$ sau $1{,}500$ bước, trong khi bộ sinh ghép cặp không bão hòa ($1 - w_{\textrm{Rp}} \approx 1$) nhận gradient $\approx 3.1$ và tiến tới $|\theta| < 0.5$ quanh bước $330$.

<!--en:c26da8a5-->
::: {.slide title="Kiểm tra khái niệm: bộ phê bình tương đối tính và ghép cặp"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:b4df2e32-->
Hãy kiểm tra mức độ hiểu bài của bạn về các hàm mục tiêu theo cặp tương đối tính:

<!--en:fcb90de7-->
1. **Hành vi của tỷ số phân kỳ $d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q)$:** Trong ví dụ hai trạng thái của ta, $d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q) = 0.319 / 0.193 \approx 1.66$. Tỷ số này tiến tới giá trị nào khi $q \to p$, và tiến tới giá trị nào khi $p$ cùng $q$ có miền giá rời nhau?

<!--en:64c370cc-->
2. **Đường thoát dưới phép ghép cặp cố định:** Với $n = 2$ có ghép cặp cố định $x_1 \leftrightarrow x'_1$ và $x_2 \leftrightarrow x'_2$, giả sử cả hai điểm sinh cùng va chạm tại $x_1$ ($x'_1 = x'_2 = x_1$). Giá trị mất mát ghép cặp phản hồi tốt nhất $\mathcal{E}_{\mathrm{diag}}$ bằng bao nhiêu, và nó biến thiên thế nào khi $x'_2$ di chuyển liên tục từ $x_1$ sang $x_2$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:b401ae0b-->
1. Từ $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$: khi $q \to p$, ta có $I(a_1; a_2) = \Theta(\|p - q\|^4)$ $\ll$ $\mathrm{JS}(p, q) = \Theta(\|p - q\|^2)$, nên tỷ số tiến tới **$2$**. Trên các miền giá rời nhau, cả $d_{\mathrm{Rp}}$ lẫn $\mathrm{JS}$ đều bão hòa tại $\log 2$, nên tỷ số tiến tới **$1$**.

<!--en:7e2c3354-->
2. Tại $x'_1 = x'_2 = x_1$, cung $1 \to 1$ tạo thành một chu trình độ dài 1 (đóng góp $-\frac{1}{2}\log 2$) còn cung $2 \to 1$ không thuộc chu trình (đóng góp $0$), cho $\mathcal{E}_{\mathrm{diag}} = -\frac{1}{2}\log 2 \approx -0.347$. Khi $x'_2$ di chuyển qua khoảng không trống về phía $x_2$, $\mathcal{E}_{\mathrm{diag}}$ giữ **hoàn toàn phẳng** ở $-\frac{1}{2}\log 2$ rồi giảm xuống $-\log 2$ ngay khi $x'_2$ chạm tới $x_2$ (khép kín chu trình độ dài 1 thứ hai $2 \to 2$).

<!--en:461ab958-->
::: {.slide title="Kiểm tra khái niệm: bộ phê bình tương đối tính và ghép cặp (tiếp)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:aa55925c-->
3. **Diễn giải điểm số riêng lẻ của bộ phê bình:** Sau khi huấn luyện một bộ phê bình RpGAN, bạn tính được $D(x') = +3.5$ trên một bức ảnh sinh. Liệu $D(x') > 0$ có đồng nghĩa rằng bộ phê bình phân loại $x'$ có khả năng là ảnh thật cao hơn ảnh sinh hay không?

<!--en:23db34b8-->
**Đáp án:**

<!--en:f14baebd-->
3. **Không.** Vì $\Phi(D + b) = \Phi(D)$ bất biến trước phép dịch chuyển hằng, mức 0 của $D$ hoàn toàn tùy ý. Chỉ có các hiệu số theo cặp $D(x) - D(x')$ (hoặc độ chính xác xếp hạng $P(D(x) > D(x'))$) mới mang ý nghĩa.

<!--en:d3cb3134-->
::: {.slide title="Tóm tắt: các hàm mục tiêu ghép cặp tương đối tính"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:68e3f327-->
| Khái niệm / tính chất | Biểu thức toán học | Quan hệ với GAN mất mát log cổ điển | Hệ quả thực tế |

<!--en:17f9a47a-->
| **Bộ phê bình Bradley–Terry ($\Phi$)** | $\Phi(D) = \mathbb{E}_{x \sim p,\, x' \sim q}[\log\sigma(D(x) - D(x'))]$ | Thay ngưỡng $D(x) \gtrless 0$ bằng xếp hạng cặp | Bất biến với phép tịnh tiến hằng $D \mapsto D + b$ |

<!--en:de2935c3-->
| **Bộ phê bình xếp hạng tối ưu** | $D^\star(x) = \lambda(x) + c = \log \frac{p(x)}{q(x)} + c$ | Khôi phục cùng log tỷ số mật độ sai khác hằng số $c$ | Theo dõi độ chính xác cặp $P(D(x) > D(x'))$ thay vì dấu |

<!--en:1c4fdadb-->
| **Phân kỳ ghép cặp hiệu chuẩn** | $d_{\mathrm{Rp}}(p, q) = \sup_D \Phi(D) + \log 2$ $= \mathrm{JS}(p \otimes q, q \otimes p)$ | $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$ | $\mathrm{JS} \le d_{\mathrm{Rp}} \le \min(2\,\mathrm{JS}, \log 2)$; bão hòa tại $\log 2$ |

<!--en:1f62d369-->
| **Trọng số hạng tương đối tính** | $w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x') - D(x))]$ | So sánh $D(x')$ với phân phối điểm số thật $D(x)$ | Dùng trọng số không bão hòa $1 - w_{\textrm{Rp}}(x')$ (`rpgan_loss_G`) |

<!--en:d5857cf3-->
| **Bề mặt cố định so với mọi cặp** | $\mathcal{E}_{\mathrm{diag}}$ ($x_i \leftrightarrow x'_i$ cố định) so với $\mathcal{E}_{\mathrm{all}}$ ($n^2$ cặp) | $\mathcal{E}_{\mathrm{diag}}$ có $0$ cực tiểu va chạm; $\mathcal{E}_{\mathrm{all}}$ có $n^n - n!$ | Ghép cặp lại ngẫu nhiên theo minibatch lấy trung bình về $\mathcal{E}_{\mathrm{all}}$ |
