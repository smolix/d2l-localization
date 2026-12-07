<!--en:5e7faec5-->
# Xác suất và thống kê

<!--en:45ce2983-->
Học máy suy cho cùng là lập luận dưới sự bất định: dự đoán khả năng một bệnh nhân lên cơn đau tim, phán đoán liệu số đo cảm biến có bất thường hay không, hoặc phân biệt xem mức chênh lệch độ chính xác từ $0.90$ ($230/256$ ảnh kiểm tra) xuống $0.87$ ở minibatch kế tiếp phản ánh một thay đổi thực sự hay chỉ là dao động lấy mẫu ngẫu nhiên.

<!--en:67be9aaf-->
Thí nghiệm tưởng tượng sáng rõ nhất của lý thuyết xác suất vẫn là trò tung đồng xu: nếu một đồng xu ngửa $56$ lần trong $100$ lần tung, ta có nên nghi ngờ nó bị lệch không? Ngay cả một đồng xu cân đối cũng hiếm khi ngửa đúng $50$ lần, vì vậy ta phải hỏi liệu độ lệch $6$ lần ngửa có lớn hơn mức mà sự ngẫu nhiên thông thường vẫn tạo ra hay không. *Xác suất* suy luận theo chiều thuận từ một mô hình đã biết (đồng xu cân đối) tới khả năng xảy ra các kết quả, còn *thống kê* suy luận theo chiều ngược từ dữ liệu quan sát được ($56$ lần ngửa trong $100$ lần tung) để suy ra các tính chất của quá trình sinh dữ liệu bên dưới.

<!--en:64f8ff51-->
Trong mục này, ta mô phỏng phép tung đồng xu để quan sát các dao động lấy mẫu diễn ra như thế nào, giới thiệu không gian mẫu, biến cố, biến ngẫu nhiên, phân phối đồng thời cùng tính độc lập, rồi suy dẫn *sai số chuẩn* $\sigma/\sqrt{n}$ thông qua kỳ vọng và phương sai để giải quyết trọn vẹn câu hỏi về đồng xu. Sau đó, ta phát triển xác suất có điều kiện và định lý Bayes trên bài toán xét nghiệm chẩn đoán y khoa hai bước.

<!--en:21d45b56-->
## Lấy mẫu

<!--en:116bea33-->
### Mô phỏng tung đồng xu

<!--en:2b66d2b6-->
Đối với một đồng xu *cân đối*, tính đối xứng giữa mặt ngửa và mặt sấp kéo theo $P(\textrm{heads}) = 0.5$. Việc rút các giá trị thể hiện từ một quá trình ngẫu nhiên được gọi là *lấy mẫu*: dưới đây, trước hết ta mô phỏng $100$ lần tung bằng cách kiểm tra xem các mẫu rút đều từ $[0, 1)$ có vượt quá $0.5$ hay không, rồi sau đó dùng bộ lấy mẫu *đa thức* của framework với $n = 100$ và cặp xác suất $(0.5, 0.5)$:

<!--en:633c48bd-->
Trong JAX, ta tách một khóa PRNG tường minh được gieo hạt giống từ `random` để mỗi lần chạy sinh ra số đếm mới.

<!--en:8885d18f-->
### Tần suất và xác suất

<!--en:ecd75a0b-->
Chia số đếm quan sát được cho $n$ sẽ thu được *tần suất* thực nghiệm $\hat{p}$, đóng vai trò là *ước lượng* của xác suất thực $p = P(\textrm{heads}) = 0.5$. Lặp lại đồng thời năm lần thí nghiệm tung 100 lần tạo ra một ma trận tần suất thực nghiệm cỡ $5 \times 2$ dao động thấy rõ quanh $0.5$:

<!--en:433a88e9-->
Tăng cỡ mẫu lên gấp trăm lần tới $n = 10{,}000$ lần tung sẽ làm sai số lấy mẫu điển hình co lại $\sqrt{100} = 10$ lần, kéo tần suất thực nghiệm của mặt ngửa và mặt sấp lại gần $(0.5, 0.5)$ hơn hẳn:

<!--en:6d42a65e-->
Theo dõi tần suất tích lũy sau từng lần tung từ $1$ đến $10{,}000$ thông qua `cumsum` minh họa trực quan *luật số lớn* (:numref:`sec_mdl-statistics`), định luật bảo đảm rằng $\hat{p} \to p$ khi $n \to \infty$:

<!--en:bcf814a9-->
Để biết $\hat{p}$ hội tụ *nhanh đến mức nào*, cũng như liệu kết quả $56/100$ có đáng ngờ hay không, giờ ta sẽ hình thức hóa khái niệm biến ngẫu nhiên và độ phân tán của chúng.

<!--en:60a76152-->
## Biến cố và biến ngẫu nhiên

<!--en:22e6763c-->
### Không gian mẫu và biến cố

<!--en:9ebdac3a-->
Tập hợp tất cả các kết quả có thể xảy ra của một phép thử ngẫu nhiên được gọi là *không gian mẫu* $\mathcal{S}$ của nó (chẳng hạn khi gieo một con xúc xắc, $\mathcal{S} = \{1, 2, 3, 4, 5, 6\}$). Một *biến cố* là bất kỳ tập con nào $\mathcal{A} \subseteq \mathcal{S}$ (ví dụ "gieo được số chẵn", $\mathcal{A} = \{2, 4, 6\}$, hoặc "ít nhất bằng $5$", $\mathcal{B} = \{5, 6\}$). Hàm *xác suất* $P$ gán một số thực cho mỗi biến cố $\mathcal{A} \subseteq \mathcal{S}$ thỏa mãn ba tiên đề Kolmogorov :cite:`Kolmogorov.1933`:

<!--en:e0616503-->
* **Tính không âm:** $P(\mathcal{A}) \geq 0$;

<!--en:f7cdeb8b-->
* **Tính chuẩn hóa:** $P(\mathcal{S}) = 1$;

<!--en:44515ed4-->
* **Tính cộng tính đếm được:** với mọi dãy biến cố xung khắc đôi một $\mathcal{A}_1, \mathcal{A}_2, \ldots$ ($\mathcal{A}_i \cap \mathcal{A}_j = \emptyset$ với mọi $i \neq j$), ta có $P(\bigcup_i \mathcal{A}_i) = \sum_i P(\mathcal{A}_i)$.

<!--en:49a04015-->
Từ các tiên đề này suy ra quy tắc phần bù $P(\mathcal{A}') = 1 - P(\mathcal{A})$, $P(\emptyset) = 0$ và công thức bao hàm–loại trừ (:numref:`fig_prob_venn`):

<!--en:11562f8e-->
![Hai biến cố $\mathcal{A}$ và $\mathcal{B}$ trong không gian mẫu $\mathcal{S}$. Tổng $P(\mathcal{A}) + P(\mathcal{B})$ đếm phần giao $\mathcal{A} \cap \mathcal{B}$ hai lần.](../img/probability-venn.svg)

<!--en:4198d9ae-->
### Biến ngẫu nhiên và phân phối xác suất

<!--en:2aa73bd4-->
Một *biến ngẫu nhiên* $X$ ánh xạ các kết quả trong $\mathcal{S}$ sang các giá trị số (chẳng hạn, số lần ngửa trong $100$ lần tung đồng xu ánh xạ $2^{100}$ chuỗi kết quả vào $\{0, \ldots, 100\}$). Một biến ngẫu nhiên *rời rạc* gán khối lượng xác suất $P(X = v)$ cho từng giá trị $v$ (tạo thành *phân phối* $P(X)$ của nó). Ngược lại, một biến ngẫu nhiên *liên tục* (như chiều cao chính xác của một người) được mô tả bằng hàm *mật độ xác suất* $p(x)$ (:numref:`fig_prob_density`), trong đó xác suất rơi vào đoạn $[a, b]$ bằng diện tích bên dưới đường cong mật độ, $P(a \leq X \leq b) = \int_a^b p(x)\,dx$ (:numref:`sec_mdl-random_variables`).

<!--en:8b29ebbd-->
![Biến ngẫu nhiên rời rạc đặt khối lượng xác suất lên từng giá trị riêng lẻ (trái). Biến ngẫu nhiên liên tục có hàm mật độ và xác suất trên một khoảng là diện tích bên dưới đường mật độ đó (phải).](../img/probability-density.svg)

<!--en:44ed8621-->
### Phân phối đồng thời, phân phối biên và tính độc lập

<!--en:e30c626d-->
*Phân phối đồng thời* $P(X = x, Y = y)$ của hai biến ngẫu nhiên cho biết xác suất để $X = x$ và $Y = y$ cùng xảy ra. Chẳng hạn, xét biến trời mưa ($X$) và việc mang ô ($Y$) vào một ngày ngẫu nhiên:

<!--en:460ae05a-->
| $P(X, Y)$ | mang ô | không mang ô |

<!--en:17ff837f-->
| mưa | 0.25 | 0.05 |

<!--en:a07cf1d6-->
| không mưa | 0.10 | 0.60 |

<!--en:60710b96-->
Lấy tổng loại bỏ một biến sẽ khôi phục *phân phối biên* của biến còn lại (*lấy biên*, :numref:`fig_prob_joint`):

<!--en:7dc9e814-->
do đó $P(\textrm{rain}) = 0.25 + 0.05 = 0.30$ và $P(\textrm{umbrella}) = 0.25 + 0.10 = 0.35$.

<!--en:fcbddb37-->
![Phân phối đồng thời $P(X, Y)$ dưới dạng bảng. Tính tổng một hàng hoặc một cột cho phân phối biên. Chia một hàng cho tổng của chính hàng đó cho phân phối có điều kiện, ở đây là $P(Y \mid X = x_2)$.](../img/probability-joint-grid.svg)

<!--en:66134e2b-->
Hai biến ngẫu nhiên $X$ và $Y$ được gọi là *độc lập* ($X \perp Y$) nếu phân phối đồng thời của chúng phân tích được thành tích hai phân phối biên:

<!--en:cd9362d1-->
Các lần tung đồng xu liên tiếp thì độc lập với nhau, trong khi trời mưa và việc mang ô thì không ($0.25 \neq 0.30 \cdot 0.35 = 0.105$).

<!--en:20d1800c-->
## Kỳ vọng và phương sai

<!--en:42b5db2a-->
### Kỳ vọng

<!--en:9be8230c-->
*Kỳ vọng* (hay *giá trị trung bình*) của một biến ngẫu nhiên rời rạc $X$ là trung bình có trọng số theo xác suất của nó:

<!--en:8087d91f-->
và với mọi hàm $f$, ta có $\mathbb{E}[f(X)] = \sum_x f(x)\,P(X = x)$. Đối với một khoản đầu tư sinh lời $0\times$ với xác suất $0.5$, $2\times$ với xác suất $0.4$ và $10\times$ với xác suất $0.1$, kỳ vọng là $\mathbb{E}[X] = 0.5(0) + 0.4(2) + 0.1(10) = 1.8$. Đối với biến chỉ báo tung đồng xu $X = \mathbf{1}(\textrm{heads}) \in \{0, 1\}$, ta có $\mathbb{E}[X] = 1\cdot p + 0\cdot(1-p) = p$.

<!--en:e4c01879-->
Kỳ vọng luôn có *tính tuyến tính*: $\mathbb{E}[aX + bY] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y]$ luôn đúng bất kể $X$ và $Y$ có độc lập hay không. Hệ quả là tần suất mẫu $\hat{p} = \frac{1}{n}\sum_{i=1}^n X_i$ thỏa mãn $\mathbb{E}[\hat{p}] = \frac{1}{n}\sum_{i=1}^n \mathbb{E}[X_i] = p$, nghĩa là $\hat{p}$ là một ước lượng *không chệch* của $p$.

<!--en:95c6df73-->
### Phương sai và tổng các biến độc lập

<!--en:3045b6ff-->
Để đo mức độ phân tán quanh $\mu = \mathbb{E}[X]$, *phương sai* lấy trung bình của bình phương độ lệch, còn *độ lệch chuẩn* $\sigma = \sqrt{\textrm{Var}(X)}$ khôi phục lại đơn vị đo ban đầu:

<!--en:4e3a9569-->
Với khoản đầu tư ở trên, $\mathbb{E}[X^2] = 0.5(0) + 0.4(4) + 0.1(100) = 11.6$, nên $\textrm{Var}(X) = 11.6 - 1.8^2 = 8.36$ ($\sigma \approx 2.9$). Với một biến chỉ báo tung đồng xu đơn lẻ $X \in \{0, 1\}$, vì $X^2 = X$ nên $\textrm{Var}(X) = p - p^2 = p(1 - p)$, đạt cực đại bằng $1/4$ tại $p = 0.5$. Khi ước lượng phương sai từ $n$ quan sát quanh trung bình mẫu của chúng như trong :numref:`sec_pandas`, việc chia cho $n - 1$ (*hiệu chỉnh Bessel*) giúp bù lại độ chệch âm nhẹ của phép chia cho $n$.

<!--en:d769985f-->
Đối với tổng của hai biến ngẫu nhiên, khai triển $\mathbb{E}[(X - \mu_X + Y - \mu_Y)^2]$ cho ta

<!--en:dcb17034-->
trong đó *hiệp phương sai* $\textrm{Cov}(X, Y)$ và *hệ số tương quan* phi thứ nguyên $\rho = \textrm{Cov}(X, Y)/(\sigma_X\sigma_Y) \in [-1, 1]$ đo mức độ biến thiên tuyến tính cùng nhau (:numref:`fig_prob_covariance`). Tổng quát hơn, với một vector ngẫu nhiên $\mathbf{x} \in \mathbb{R}^d$ có kỳ vọng $\boldsymbol{\mu} = \mathbb{E}[\mathbf{x}]$, việc gom mọi hiệp phương sai từng đôi $\Sigma_{ij} = \textrm{Cov}(x_i, x_j)$ tạo thành *ma trận hiệp phương sai* đối xứng cỡ $d \times d$ là $\boldsymbol{\Sigma} = \mathbb{E}[(\mathbf{x}-\boldsymbol{\mu})(\mathbf{x}-\boldsymbol{\mu})^\top]$, và mọi tổ hợp tuyến tính $\mathbf{v}^\top\mathbf{x}$ đều có phương sai $\textrm{Var}(\mathbf{v}^\top\mathbf{x}) = \mathbf{v}^\top\boldsymbol{\Sigma}\mathbf{v}$.

<!--en:e9f8d942-->
![Các mẫu rút ra từ ba cặp biến ngẫu nhiên có hiệp phương sai dương, xấp xỉ không và âm.](../img/probability-covariance.svg)

<!--en:2d95b396-->
Khi $X$ và $Y$ *độc lập*, kỳ vọng tích phân tích được nên $\textrm{Cov}(X, Y) = \mathbb{E}[X - \mu_X]\mathbb{E}[Y - \mu_Y] = 0$, và **phương sai của tổng các biến độc lập bằng tổng các phương sai**:

<!--en:0ef2ea53-->
Tuy nhiên, hiệp phương sai bằng không không suy ra tính độc lập: nếu $X$ nhận các giá trị $-1, 0, +1$ với xác suất bằng nhau và $Y = X^2$, thì $Y$ hoàn toàn được xác định bởi $X$, thế nhưng do tính đối xứng nên $\mathbb{E}[X] = 0$ và $\mathbb{E}[XY] = \mathbb{E}[X^3] = 0$, dẫn tới $\textrm{Cov}(X, Y) = 0$.

<!--en:7ea660aa-->
## Sai số ước lượng

<!--en:c38a5ba5-->
### Sai số chuẩn của tần suất

<!--en:b9f8257e-->
Vì mỗi lần trong $n$ lần tung đồng xu độc lập đều có phương sai $p(1 - p)$, tổng của chúng có phương sai $np(1 - p)$ và phép chia cho $n$ co giãn phương sai theo hệ số $1/n^2$:

<!--en:1c8b4ca0-->
Lấy căn bậc hai cho ta *sai số chuẩn* của $\hat{p}$ là $\sqrt{p(1-p)/n}$; với đồng xu cân đối ($p = 0.5$), giá trị này bằng $0.5/\sqrt{n}$ ($0.05$ tại $n = 100$; $0.005$ tại $n = 10{,}000$). Do quy luật giảm theo $1/\sqrt{n}$, muốn giảm một nửa sai số ta cần lượng dữ liệu gấp $4\times$. Tổng quát hơn, trung bình của $n$ lần rút mẫu độc lập bất kỳ có phương sai $\sigma^2$ sẽ có sai số chuẩn bằng $\sigma/\sqrt{n}$. Mô phỏng $1000$ lần lặp tại mỗi cỡ mẫu $n \in \{10, 100, 1000, 10000\}$ xác nhận đường thẳng $0.5/\sqrt{n}$ có hệ số góc $-1/2$:

<!--en:566725a3-->
### Kiểm định độ chệch và sự bất định

<!--en:59563b5e-->
Giờ đây ta đã có thể trả lời câu hỏi về đồng xu ở đầu bài. Trong $100$ lần tung, $\hat{p} = 0.56$ chỉ cách $0.5$ một khoảng $0.06 / 0.05 = 1.2$ lần sai số chuẩn; nhưng trong $10{,}000$ lần tung, cùng tần suất $\hat{p} = 0.56$ ($5{,}600$ lần ngửa) lại cách xa tới $0.06 / 0.005 = 12$ lần sai số chuẩn. Mô phỏng $1000$ thí nghiệm với đồng xu cân đối cho thấy tần suất mà một đồng xu cân đối đi chệch ít nhất xa đến mức đó (ước lượng *trị số p*):

<!--en:b72daa07-->
Khoảng một phần tư số lần chạy tung 100 lần với đồng xu cân đối lệch từ $6$ lần ngửa trở lên, nên kết quả $56/100$ hoàn toàn chưa phải bằng chứng cho thấy đồng xu bị lệch; ngược lại, không có lần nào trong $1000$ lần chạy tung 10 000 lần với đồng xu cân đối tiến lại gần mức $5{,}600$. Hai định lý tổng quát định lượng các xác suất đuôi này: *bất đẳng thức Chebyshev* (:numref:`sec_mdl-random_variables`) bảo đảm $P(|X - \mu| \geq k\sigma) \leq 1/k^2$ cho mọi phân phối có phương sai hữu hạn, trong khi *định lý giới hạn trung tâm* (:numref:`sec_mdl-distributions`) chỉ ra rằng trung bình của các mẫu rút độc lập tiến dần về đường cong hình chuông Gauss, rơi vào trong khoảng $2$ lần sai số chuẩn ở xấp xỉ $95\%$ số trường hợp. Cùng phép tính số học ấy chi phối việc đánh giá mô hình: một bộ phân loại có độ chính xác thực $0.9$ mang sai số chuẩn $\sqrt{0.9 \cdot 0.1 / 256} \approx 0.019$ trên một minibatch đơn lẻ gồm $256$ ảnh (nên các dao động $\pm 2\%$ chỉ là nhiễu thông thường), so với mức $0.003$ trên tập kiểm tra gồm $10{,}000$ ảnh.

<!--en:c1f39df0-->
Cuối cùng, hãy lưu ý rằng thu thập thêm dữ liệu làm co lại *bất định nhận thức* (sự bất định về tham số mô hình $p$, suy giảm theo $1/\sqrt{n}$), nhưng không bao giờ làm giảm *bất định ngẫu nhiên nội tại* (tính ngẫu nhiên 50/50 vốn có của chính lần tung đồng xu tiếp theo, hoặc một bức ảnh tự thân đã mơ hồ) :cite:`Der-Kiureghian.Ditlevsen.2009`.

<!--en:86264e99-->
## Xác suất có điều kiện

<!--en:ae4c0a7d-->
### Lấy điều kiện, định lý Bayes và độc lập có điều kiện

<!--en:c52bf91f-->
Thu hẹp sự chú ý vào các kết quả mà tại đó $X = x$ ($P(X = x) > 0$) rồi chuẩn hóa lại sẽ định nghĩa *xác suất có điều kiện* của $Y = y$ khi biết $X = x$:

<!--en:cc8bde37-->
Trong bảng thời tiết của ta, việc lấy điều kiện theo trời mưa sẽ co giãn lại hàng mưa $(0.25, 0.05)$ theo hệ số $0.30$ để cho $P(\textrm{umbrella} \mid \textrm{rain}) = 0.25/0.30 \approx 0.83$ (so với $0.35$ khi không có điều kiện). Viết xác suất đồng thời theo cả hai thứ tự, $P(X, Y) = P(Y \mid X)P(X) = P(X \mid Y)P(Y)$, rồi chia cho $P(Y) = \sum_x P(Y \mid X = x)P(X = x)$ sẽ thu được *định lý Bayes* :cite:`Bayes.1763`:

<!--en:4234dfe3-->
Đối với một giả thuyết $H$ và dữ liệu quan sát được $D$, định lý Bayes cập nhật xác suất *tiên nghiệm* $P(H)$ thông qua *hàm hợp lý* $P(D \mid H)$ và bằng chứng $P(D)$ để tạo ra xác suất *hậu nghiệm* $P(H \mid D) \propto P(D \mid H)P(H)$.

<!--en:1382fa82-->
Hai biến $X$ và $Y$ được gọi là *độc lập có điều kiện* khi biết $Z$ ($X \perp Y \mid Z$) nếu $P(X, Y \mid Z) = P(X \mid Z)P(Y \mid Z)$. Phép lấy điều kiện có thể triệt tiêu hoặc làm nảy sinh sự phụ thuộc (:numref:`fig_prob_explaining_away`): quan sát một *nguyên nhân chung* $Z$ (như độ tuổi của trẻ) sẽ loại bỏ tương quan giữa cỡ giày và trình độ đọc, còn quan sát trạng thái hiện tại $Y$ trong một *chuỗi Markov* $X \to Y \to Z$ làm cho quá khứ $X$ và tương lai $Z$ trở nên độc lập; ngược lại, lấy điều kiện trên một *hệ quả chung* $Z$ (*giải thích loại trừ*) lại ràng buộc hai nguyên nhân vốn độc lập, chẳng hạn khi biết một bệnh nhân nhập viện bị gãy xương sẽ làm giảm xác suất người đó nhập viện vì ung thư phổi.

<!--en:f6a16d94-->
![Phép lấy điều kiện làm thay đổi sự phụ thuộc. Nguyên nhân chung $Z$ khiến $X$ và $Y$ phụ thuộc nhau, và quan sát $Z$ sẽ triệt tiêu sự phụ thuộc đó. Trong một chuỗi, $X$ và $Z$ độc lập khi biết $Y$. Hệ quả chung $Z$ khiến các nguyên nhân độc lập của nó trở nên phụ thuộc ngay khi $Z$ được quan sát.](../img/probability-explaining-away.svg)

<!--en:02da8c89-->
### Ví dụ: xét nghiệm chẩn đoán

<!--en:b1037728-->
Giả sử một bệnh nhân thực hiện xét nghiệm sàng lọc HIV $D_1 \in \{0, 1\}$ với tình trạng nhiễm HIV thực sự là $H \in \{0, 1\}$. Xét nghiệm này có độ nhạy $100\%$ và tỷ lệ dương tính giả $1\%$:

<!--en:f9874071-->
| $P(D_1 \mid H)$ | $H=1$ (nhiễm HIV) | $H=0$ (khỏe mạnh) |

<!--en:97ba14ac-->
| xét nghiệm dương tính, $D_1 = 1$ | 1.00 | 0.01 |

<!--en:a2f58449-->
| xét nghiệm âm tính, $D_1 = 0$ | 0.00 | 0.99 |

<!--en:44608e23-->
Nếu tỷ lệ lưu hành trong quần thể là $P(H = 1) = 0.0015$ ($P(H = 0) = 0.9985$) và bệnh nhân có kết quả dương tính ($D_1 = 1$), phép lấy biên cho $P(D_1 = 1) = 0.01(0.9985) + 1(0.0015) = 0.011485$, và định lý Bayes cho ta

<!--en:d4bea9ed-->
Trong số $10{,}000$ người (:numref:`fig_prob_natural_freq`), cả $15$ người nhiễm bệnh đều có kết quả dương tính, nhưng $1\%$ trong số $9{,}985$ người khỏe mạnh cũng dương tính ($\approx 100$ báo động giả), khiến chỉ khoảng $15 / 115 \approx 13\%$ số ca xét nghiệm dương tính là thực sự nhiễm bệnh.

<!--en:bb6b676b-->
![Xét nghiệm HIV áp dụng trên 10 000 người. Cả 15 người nhiễm bệnh đều dương tính, nhưng khoảng 100 trong số 9985 người khỏe mạnh cũng dương tính, nên chỉ 15 trong khoảng 115 kết quả dương tính là chính xác.](../img/probability-natural-frequencies.svg)

<!--en:d4a11661-->
Bây giờ giả sử xét nghiệm kiểm chứng thứ hai $D_2$ (với $P(D_2 = 1 \mid H = 1) = 0.98$ và tỷ lệ dương tính giả $P(D_2 = 1 \mid H = 0) = 0.03$) cũng cho kết quả dương tính. Giả định $D_1$ và $D_2$ độc lập có điều kiện khi biết $H$, tỷ lệ dương tính giả đồng thời giảm xuống còn $0.01 \cdot 0.03 = 0.0003$ trong khi độ nhạy là $1 \cdot 0.98 = 0.98$. Lấy biên cho $P(D_1 = 1, D_2 = 1) = 0.0003(0.9985) + 0.98(0.0015) = 0.00176955$, và định lý Bayes nâng xác suất hậu nghiệm bị nhiễm bệnh (:numref:`fig_prob_update`) lên mức

<!--en:c1784fa1-->
Mô phỏng hai triệu bệnh nhân ảo thu được tỷ lệ thực nghiệm vào khoảng $0.82\text{--}0.83$, nằm gọn trong phạm vi hai lần sai số chuẩn $\pm 0.006$ ($\sqrt{0.83 \cdot 0.17 / 3500}$) quanh giá trị chính xác $0.8307$ tính trên $\approx 3{,}500$ bệnh nhân dương tính cả hai lần:

<!--en:d7015574-->
![Xác suất bệnh nhân nhiễm HIV: tiên nghiệm, sau một lần xét nghiệm dương tính và sau hai lần xét nghiệm dương tính độc lập có điều kiện.](../img/probability-bayes-update.svg)

<!--en:30ac03ff-->
## Tóm tắt

<!--en:50d0cf2b-->
Xác suất suy luận theo chiều thuận từ mô hình tới khả năng xảy ra các kết quả, còn thống kê suy luận theo chiều ngược từ dữ liệu quan sát được để tìm hiểu các tính chất của quá trình nền bên dưới. Được xây dựng trên ba tiên đề Kolmogorov, phân phối đồng thời $P(X, Y)$ cho phép lấy biên bằng cách tính tổng loại bỏ biến và phân tích thành tích $P(X)P(Y)$ khi các biến độc lập. Kỳ vọng $\mathbb{E}[X]$ luôn tuyến tính, trong khi phương sai $\textrm{Var}(X) = \mathbb{E}[(X-\mu)^2]$ cộng tính trên các biến độc lập, giúp trung bình của $n$ mẫu rút độc lập có sai số chuẩn $\sigma/\sqrt{n}$: việc đo độ lệch theo đơn vị sai số chuẩn giải thích vì sao $56/100$ lần ngửa ($1.2$ lần sai số chuẩn) chỉ là biến động ngẫu nhiên thường gặp còn $5{,}600/10{,}000$ ($12$ lần sai số chuẩn) lại là bằng chứng dứt khoát, đồng thời lý giải vì sao thu thập thêm dữ liệu làm giảm bất định *nhận thức* theo $1/\sqrt{n}$ nhưng giữ nguyên bất định *ngẫu nhiên nội tại*. Cuối cùng, định lý Bayes $P(H \mid D) = P(D \mid H)P(H)/P(D)$ cập nhật niềm tin tiên nghiệm trước bằng chứng mới, giải thích vì sao một kết quả xét nghiệm dương tính đơn lẻ cho một bệnh hiếm gặp (tỷ lệ lưu hành $0.15\%$, dương tính giả $1\%$) chỉ cho xác suất hậu nghiệm $13.1\%$ cho đến khi xét nghiệm độc lập có điều kiện thứ hai nâng con số đó lên $83.1\%$.

<!--en:2294243a-->
## Bài tập

<!--en:1d2fb6a6-->
1. **Lợi suất và rủi ro danh mục đầu tư.** Giả sử bạn quản lý một danh mục gồm $n$ cổ phiếu có lợi suất ngẫu nhiên $\mathbf{s} \in \mathbb{R}^n$ với kỳ vọng $\boldsymbol{\mu} = \mathbb{E}[\mathbf{s}]$ và ma trận hiệp phương sai $\boldsymbol{\Sigma}$. Bạn đầu tư tỷ trọng vốn $\alpha_i \geq 0$ vào cổ phiếu $i$, sao cho $\sum_i \alpha_i = 1$.
    1. Hãy tính lợi suất kỳ vọng và phương sai lợi suất của danh mục $\boldsymbol{\alpha}$.
    1. Giả sử mọi cổ phiếu đều có cùng phương sai $\sigma^2$ và mọi cặp cổ phiếu phân biệt đều có hệ số tương quan $\rho \geq 0$. Hãy tính phương sai của danh mục chia đều trọng số $\alpha_i = 1/n$ cùng giới hạn của nó khi $n \to \infty$. Hãy so sánh trường hợp $\rho = 0$ với :eqref:`eq_prob_var_phat`.
    1. (Tùy chọn.) Hãy phát biểu bài toán tối ưu nhằm cực đại hóa lợi suất kỳ vọng trong khi ràng buộc phương sai không vượt quá một cận trên cho trước. Đây chính là bài toán [danh mục đầu tư Markowitz](https://en.wikipedia.org/wiki/Markowitz_model) :cite:`Markowitz.1952`. Các phương pháp giải những bài toán tối ưu có ràng buộc dạng này được trình bày trong :numref:`sec_mdl-constrained-optimization-duality`.

<!--en:e424b986-->
1. [code] **Bất đẳng thức Chebyshev cho ước lượng tung đồng xu.** :eqref:`eq_prob_var_phat` cho biết phương sai của tần suất mặt ngửa $\hat{p}$ sau $n$ lần tung.
    1. Với đồng xu cân đối và $n = 100$, hãy dùng bất đẳng thức Chebyshev để chặn trên xác suất $P(|\hat{p} - p| \geq 0.1)$.
    1. Hãy ước lượng cùng xác suất đó bằng cách mô phỏng 10 000 lần lặp lại của phép thử 100 lần tung, so sánh kết quả với cận Chebyshev và giải thích độ chênh lệch giữa hai con số.
    1. Hãy xác định xem bất đẳng thức Chebyshev đòi hỏi bao nhiêu lần tung để bảo đảm $P(|\hat{p} - p| \geq 0.01) \leq 0.05$ đối với đồng xu cân đối, và so sánh với giá trị $n$ mà tại đó bản thân sai số chuẩn $\sqrt{p(1-p)/n}$ bằng $0.01$.

<!--en:822f8189-->
1. **So sánh hai bộ phân loại.** ● Hai bộ phân loại cùng được đánh giá trên một tập kiểm tra gồm $n = 10{,}000$ ảnh. Bộ phân loại A gán nhãn đúng 9050 ảnh và bộ phân loại B gán nhãn đúng 9000 ảnh. Hãy xem các ảnh kiểm tra như những mẫu rút độc lập.
    1. Hãy tính sai số chuẩn của từng độ chính xác.
    1. Giả sử hai độ chính xác độc lập với nhau, hãy tính sai số chuẩn của hiệu giữa chúng. Mức chênh lệch $0.005$ có lớn so với nhiễu hay không?
    1. Thực tế hai độ chính xác được đo trên cùng các bức ảnh nên chúng không độc lập. Giả sử hai bộ phân loại bất đồng ý kiến trên 300 ảnh, trong đó A đúng ở 175 ảnh còn B đúng ở 125 ảnh. Với ảnh $i$, đặt $Z_i = 1$ nếu chỉ A đúng, $Z_i = -1$ nếu chỉ B đúng và $Z_i = 0$ trong các trường hợp còn lại, sao cho hiệu hai độ chính xác đúng bằng trung bình của các $Z_i$. Hãy tính sai số chuẩn của trung bình này và so sánh với đáp số ở ý trước.
    1. Hãy dùng công thức $\textrm{Var}(X - Y) = \textrm{Var}(X) + \textrm{Var}(Y) - 2\,\textrm{Cov}(X, Y)$ để giải thích sự khác biệt. Hiệp phương sai giữa tính đúng đắn của hai bộ phân loại trên cùng một bức ảnh mang dấu gì và vì sao?

<!--en:8c8c6158-->
1. **Phân tích nhân tử một chuỗi biến.** Cho ba biến ngẫu nhiên $X$, $Y$ và $Z$ sao cho $Z$ độc lập có điều kiện với $X$ khi biết $Y$, giống như chuỗi trong :numref:`fig_prob_explaining_away`.
    1. Hãy viết xác suất đồng thời $P(X, Y, Z)$ thành tích các nhân tử mà mỗi nhân tử chứa tối đa hai biến.
    1. Hãy tổng quát hóa cho một dãy $X_1, \ldots, X_T$ mà trong đó mỗi biến $X_t$ chỉ phụ thuộc vào các biến đứng trước thông qua $X_{t-1}$. Cần bao nhiêu con số để xác định hoàn toàn phân phối đồng thời nếu mỗi $X_t$ nhận $k$ giá trị, so với một phân phối đồng thời tùy ý của $T$ biến như vậy?

<!--en:3d5abd85-->
1. **Lấy điều kiện trên một hệ quả chung.** Tung hai đồng xu cân đối độc lập và gọi $X, Y \in \{0, 1\}$ là biến chỉ báo mặt ngửa của từng đồng xu. Đặt $Z = \max(X, Y)$ để chỉ sự kiện có ít nhất một đồng xu ngửa. Hãy tính $P(X = 1)$, $P(X = 1 \mid Z = 1)$ và $P(X = 1 \mid Z = 1, Y = 1)$. Hãy dùng các giá trị này để kết luận xem $X$ và $Y$ có độc lập có điều kiện khi biết $Z = 1$ hay không, đồng thời liên hệ sự thay đổi từ giá trị thứ hai sang giá trị thứ ba với :numref:`fig_prob_explaining_away`.

<!--en:1f0dc65d-->
1. **Xét nghiệm thứ hai có tương quan.** ● Hãy xem xét lại :numref:`subsec_probability_hiv_app` với hai xét nghiệm mới có kết quả độc lập có điều kiện trên bệnh nhân nhiễm HIV nhưng không độc lập trên người khỏe mạnh. Xét riêng lẻ, mỗi xét nghiệm có tỷ lệ dương tính giả là 10% và tỷ lệ âm tính giả là 1%:

   $$P(D_i = 1 \mid H = 0) = 0.1, \quad P(D_i = 0 \mid H = 1) = 0.01 \quad \textrm{for } i = 1, 2.$$

   Khi $H = 1$, phân phối đồng thời tách thành tích $P(D_1, D_2 \mid H = 1) = P(D_1 \mid H = 1)\, P(D_2 \mid H = 1)$. Khi $H = 0$, hai kết quả ràng buộc với nhau qua $P(D_1 = D_2 = 1 \mid H = 0) = 0.02$. Xác suất nền ban đầu vẫn là $P(H = 1) = 0.0015$ như trước.
    1. Hãy lập bảng xác suất đồng thời của $D_1$ và $D_2$ khi biết $H = 0$.
    1. Hãy suy dẫn xác suất bệnh nhân nhiễm HIV sau khi xét nghiệm đầu tiên cho kết quả dương tính, trước khi tiến hành xét nghiệm thứ hai.
    1. Hãy suy dẫn xác suất bệnh nhân nhiễm HIV sau khi cả hai xét nghiệm đều cho kết quả dương tính.
    1. Hãy lặp lại phép tính ở ý trên cho trường hợp hai xét nghiệm cũng độc lập có điều kiện khi biết $H = 0$, và giải thích vì sao hai xác suất hậu nghiệm lại khác nhau.

<!--en:153ec9f7-->
1. **Thống kê của luật sư bào chữa.** Một nghi phạm có hồ sơ ghi nhận từng bạo hành người vợ nay đã bị sát hại. Luật sư của ông ta lập luận rằng theo thống kê, chỉ một phần nghìn số người chồng bạo hành vợ đi đến chỗ sát hại vợ mình, cho nên tiền sử bạo hành là bằng chứng rất yếu và bồi thẩm đoàn nên tuyên trắng án. Ký hiệu $M$ là "nghi phạm đã sát hại vợ", $K$ là "người vợ đã bị sát hại" và $B$ là "nghi phạm có tiền sử bạo hành vợ".
    1. Hãy biểu diễn con số một phần nghìn của vị luật sư cũng như xác suất hậu nghiệm nghi phạm có tội theo các biến cố trên, từ đó chỉ ra vị luật sư đã đánh tráo xác suất nào với xác suất nào.
    1. Giả sử trong khoảng thời gian mà thống kê của luật sư đề cập, xác suất một người vợ bị bạo hành lại bị sát hại bởi một người khác không phải chồng mình là $10^{-5}$. Hãy tính xác suất hậu nghiệm nghi phạm có tội và so sánh với con số của luật sư.

    *Phỏng theo MIT 18.05, [problem set 7](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/mit18_05_s22_pset07_sol.pdf), Bài 4.*

<!--en:28f298cb-->
[Thảo luận](https://d2l.discourse.group/t/36)

<!--en:f725f385-->
[Thảo luận](https://d2l.discourse.group/t/37)

<!--en:52633beb-->
[Thảo luận](https://d2l.discourse.group/t/198)

<!--en:11272efa-->
[Thảo luận](https://d2l.discourse.group/t/17971)

<!--en:f5de5028-->
Xác suất và thống kê: lập luận dưới sự bất định trong học máy<br>**bất định ngẫu nhiên nội tại so với bất định nhận thức · phân phối và lấy điều kiện · định lý Bayes · kỳ vọng và hiệp phương sai · thanh sai số $\sigma/\sqrt{n}$**

<!--en:27d2cbe9-->
::: {.slide title="Vì sao xác suất và thống kê là ngôn ngữ của học máy"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:92c3aaaf-->
- **Dự đoán có hiệu chuẩn và hàm mất mát:** Đầu ra softmax $P(Y \mid \mathbf{x})$ định lượng rủi ro dự đoán; entropy chéo và MSE nảy sinh trực tiếp từ hợp lý cực đại $P(\mathcal{D} \mid \mathbf{w})$.

<!--en:25686f2a-->
- **Huấn luyện và đánh giá Monte Carlo:** SGD theo minibatch ước lượng $\nabla \mathbb{E}[\ell]$ từ $B = 256$ mẫu, trong khi sai số chuẩn $\sigma/\sqrt{n}$ phân tách cải thiện thực chất khỏi nhiễu trên tập kiểm tra.

<!--en:6eefb9d8-->
- **Tính đối ngẫu thuận và ngược:** Xác suất dự đoán dữ liệu từ $\boldsymbol{\theta}$ đã biết; thống kê suy luận $\hat{\boldsymbol{\theta}}$ cùng thanh sai số từ dữ liệu $\mathcal{D}$.

<!--en:9e26fdc0-->
::: {.slide title="Hai nguồn bất định: ngẫu nhiên nội tại so với nhận thức"}

<!--en:c5327de9-->
[Phân loại sự bất định]{.kicker}

<!--en:724ae8fe-->
- **Bất định dữ liệu (aleatoric), *không thể triệt tiêu*:** Tính ngẫu nhiên hoặc mơ hồ vốn có ngay trong chính quan sát.
  - Ngay cả khi biết đồng xu cân đối ($p = 0.5$), lần tung kế tiếp vẫn là 50/50.
  - Một ảnh Fashion-MNIST $28 \times 28$ bị mờ khiến con người chia 60/40 giữa *áo len chui đầu* và *áo khoác* sẽ vẫn mơ hồ dù ta thu thập thêm bao nhiêu ảnh huấn luyện đi nữa.

<!--en:f43613bf-->
- **Bất định mô hình (epistemic), *có thể giảm được*:** Sự thiếu hiểu biết về tham số thực ($p$ hoặc trọng số $\mathbf{w}$) do cỡ mẫu $n$ hữu hạn.
  - Co lại theo tốc độ **$1/\sqrt{n}$** khi ta thu thập thêm dữ liệu.

<!--en:262cf78b-->
::: {.slide title="Lấy mẫu và tần suất thực nghiệm"}

<!--en:80dfa118-->
[Từ mô hình đến dữ liệu]{.kicker}

<!--en:c1c41b79-->
Rút các giá trị thể hiện từ một phân phối $P$ được gọi là **lấy mẫu**. Với $n$ lần tung độc lập một đồng xu cân đối có $P = (0.5, 0.5)$, vector số đếm tuân theo **phân phối đa thức**:

<!--en:5c4c0934-->
- Chia số đếm quan sát được cho $n$ cho ta **tần suất** thực nghiệm $\hat{P}_n = \textrm{counts}/n$, một ước lượng của xác suất thực $P = (0.5, 0.5)$.

<!--en:ebc6bbfe-->
- Trong một phép thử $100$ lần tung đơn lẻ, số đếm thường xuyên lệch khỏi $(50, 50)$ vài lần ngửa:

<!--en:b95b7f4e-->
- Qua năm thí nghiệm độc lập gồm $100$ lần tung, $\hat{p}_n$ dao động thấy rõ quanh $0.50$ (trong khi tại $n = 10{,}000$, biên độ dao động thu hẹp mười lần xuống còn $\approx \pm 0.005$):

<!--en:2419d8f6-->
::: {.slide title="Luật số lớn: sự hội tụ của tần suất tích lũy"}

<!--en:6acdd8cf-->
[Tính vững tiệm cận]{.kicker}

<!--en:4853ed3d-->
- Theo dõi tần suất tích lũy $\hat{p}_n = \frac{1}{n}\sum_{i=1}^n X_i$ sau mỗi lần tung $n = 1, 2, \ldots, 10{,}000$ bằng `cumsum` minh họa **luật số lớn (LLN)**:
  $$\hat{p}_n = \frac{1}{n}\sum_{i=1}^n X_i \xrightarrow{n \to \infty} p = 0.5$$

<!--en:879ae180-->
- Các dao động ban đầu khi $n < 100$ khá rộng, nhưng khi $n \to 10{,}000$, đường cong thực nghiệm bám chặt vào $P(\textrm{heads}) = 0.5$.

<!--en:b6b320fb-->
**Mảnh ghép còn thiếu:** Luật số lớn bảo đảm sự hội tụ *về lâu dài* khi $n \to \infty$, nhưng chưa cho biết sai số ước lượng co lại **nhanh đến mức nào** tại $n$ hữu hạn.

<!--en:7cbca09a-->
::: {.slide title="Ước lượng thực nghiệm hội tụ nhanh đến mức nào? Đường bao 1/√n"}

<!--en:f733ea99-->
[Tốc độ hội tụ]{.kicker}

<!--en:d3f26f29-->
- Mô phỏng $1{,}000$ thí nghiệm tại mỗi cỡ mẫu $n \in \{10, 100, 1{,}000, 10{,}000\}$ cho thấy một đường thẳng có **hệ số góc $-1/2$** trên đồ thị log–log:
  $$\textrm{std}(\hat{p}_n) = \frac{0.5}{\sqrt{n}}$$

<!--en:b8a497c7-->
- **Chi phí bậc hai để tăng độ chính xác:**
  - Muốn giảm sai số đi **$2\times$**, cần số mẫu đánh giá nhiều gấp **$4\times$**.
  - Muốn giảm sai số đi **$10\times$**, cần số mẫu nhiều gấp **$100\times$** ($n = 100 \to \pm 5\%$; $n = 10{,}000 \to \pm 0.5\%$).

<!--en:50db443f-->
- Để suy dẫn quy luật $1/\sqrt{n}$ này từ những nguyên lý cơ bản, ta hình thức hóa biến cố, biến ngẫu nhiên, kỳ vọng và phương sai.

<!--en:d5ba0483-->
::: {.slide title="Không gian mẫu, biến cố và hệ tiên đề Kolmogorov"}

<!--en:9fb9ca65-->
[Nền tảng của xác suất]{.kicker}

<!--en:3751a251-->
- Một phép thử ngẫu nhiên có **không gian mẫu** $\mathcal{S}$ gồm mọi kết quả có thể xảy ra; một **biến cố** là tập con bất kỳ $\mathcal{A} \subseteq \mathcal{S}$.

<!--en:4b83eaae-->
- **Ba tiên đề Kolmogorov** (1933):
  1. **Tính không âm:** $P(\mathcal{A}) \ge 0$ với mọi $\mathcal{A} \subseteq \mathcal{S}$.
  2. **Tính chuẩn hóa:** $P(\mathcal{S}) = 1$ (và $P(\emptyset) = 0$).
  3. **Tính cộng tính:** Với các biến cố xung khắc đôi một ($\mathcal{A}_i \cap \mathcal{A}_j = \emptyset$), $P(\bigcup_i \mathcal{A}_i) = \sum_i P(\mathcal{A}_i)$.

<!--en:fc2c3744-->
- **Phần bù ($P(\mathcal{A}^\complement) = 1 - P(\mathcal{A})$) và công thức bao hàm–loại trừ:**
  $$P(\mathcal{A} \cup \mathcal{B}) = P(\mathcal{A}) + P(\mathcal{B}) - P(\mathcal{A} \cap \mathcal{B})$$

<!--en:a7d6022d-->
*Gieo xúc xắc ($\mathcal{S} = \{1,\ldots,6\}$):* Với $\mathcal{A} = \{2, 4, 6\}$ (số chẵn) và $\mathcal{B} = \{5, 6\}$ ($\ge 5$), ta có $\mathcal{A} \cap \mathcal{B} = \{6\}$, do đó $P(\mathcal{A} \cup \mathcal{B}) = \frac{3}{6} + \frac{2}{6} - \frac{1}{6} = \frac{2}{3}$.

<!--en:06c4d216-->
::: {.slide title="Biến ngẫu nhiên rời rạc so với biến ngẫu nhiên liên tục"}

<!--en:300af185-->
[Biến ngẫu nhiên và phân phối]{.kicker}

<!--en:f4780548-->
- Một **biến ngẫu nhiên** $X: \mathcal{S} \to \mathbb{R}$ ánh xạ các kết quả sang số thực (ví dụ ánh xạ $2^{100}$ chuỗi tung đồng xu vào $\{0, \ldots, 100\}$ lần ngửa).

<!--en:9d9819b7-->
- **Rời rạc (hàm khối xác suất):** Gán khối lượng xác suất $P(X = v) \ge 0$ cho từng giá trị riêng lẻ sao cho $\sum_v P(X = v) = 1$ (ví dụ softmax trên các lớp hoặc các token từ vựng).

<!--en:8f3cbe73-->
- **Liên tục (hàm mật độ xác suất):** Được mô tả bởi hàm mật độ $p(x) \ge 0$, trong đó xác suất là **diện tích dưới đường cong**:
  $$P(a \le X \le b) = \int_a^b p(x)\,dx, \quad \int_{-\infty}^{\infty} p(x)\,dx = 1$$
  Lưu ý: $p(x)$ có thể lớn hơn $1$, trong khi $P(X = x) = 0$ tại mọi điểm đơn lẻ.

<!--en:8ffd3b4f-->
::: {.slide title="Xác suất đồng thời, xác suất biên và xác suất có điều kiện"}

<!--en:ab69b515-->
[Quy tắc tổng và quy tắc tích]{.kicker}

<!--en:8b275ef2-->
- **Phân phối đồng thời $P(X = x, Y = y)$:** Xác suất để $X = x$ và $Y = y$ cùng xảy ra (một bảng 2D có tổng các ô bằng $1$).

<!--en:50f56265-->
- **Quy tắc tổng (lấy biên):** Tính tổng loại bỏ các biến nhiễu hoặc biến tiềm ẩn dọc theo một trục (`sum(axis=1)`):
  $$P(X = x) = \sum_y P(X = x, Y = y)$$

<!--en:f8e831c3-->
- **Lấy điều kiện và quy tắc tích (dây chuyền):** Thu hẹp về hàng $X = x$ rồi chuẩn hóa lại theo $P(X = x)$:
  $$P(Y \mid X) = \frac{P(X, Y)}{P(X)} \iff P(X, Y) = P(Y \mid X)\,P(X)$$
  Áp dụng lặp lại quy tắc tích giúp phân tích các mô hình ngôn ngữ tự hồi quy: $P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t})$.

<!--en:1c01486f-->
::: {.slide title="Định lý Bayes: đảo chiều lấy điều kiện"}

<!--en:8877c5c6-->
[Xác suất ngược]{.kicker}

<!--en:0434ccb2-->
- Viết phân phối đồng thời theo cả hai thứ tự, $P(H, D) = P(D \mid H)P(H) = P(H \mid D)P(D)$, rồi chia cho $P(D)$ cho ta **định lý Bayes**:
  $$P(H \mid D) = \frac{P(D \mid H)\,P(H)}{P(D)} = \frac{\textrm{likelihood} \times \textrm{prior}}{\textrm{evidence}}$$
  trong đó $P(D) = \sum_h P(D \mid H = h)\,P(H = h)$ chuẩn hóa phân phối hậu nghiệm trên toàn bộ các giả thuyết.

<!--en:08f5a2e4-->
- **Mô hình thuận $\to$ suy luận ngược:** Các mô hình sinh quy định cách nguyên nhân ẩn hoặc nhãn $H$ tạo ra đặc trưng hay kết quả xét nghiệm quan sát được $D$ ($P(D \mid H)$); định lý Bayes đảo ngược chiều này để suy ra $P(H \mid D)$.

<!--en:8ec28ab9-->
::: {.slide title="Phụ thuộc, độc lập và “giải thích loại trừ”"}

<!--en:0f393ff5-->
[Cấu trúc đồ thị và phép lấy điều kiện]{.kicker}

<!--en:ad9bbd54-->
- **Độc lập biên ($X \perp Y$):** $P(X, Y) = P(X)P(Y)$.

<!--en:1df2d13d-->
- **Độc lập có điều kiện ($X \perp Y \mid Z$):** $P(X, Y \mid Z) = P(X \mid Z)P(Y \mid Z)$. Việc lấy điều kiện có thể *triệt tiêu* hoặc *tạo ra* sự phụ thuộc:
  1. **Nguyên nhân chung ($X \leftarrow Z \to Y$):** Phụ thuộc ở phân phối biên, nhưng trở nên độc lập ngay khi quan sát được nguyên nhân chung $Z$.
  2. **Chuỗi Markov ($X \to Y \to Z$):** Quá khứ $X \perp$ tương lai $Z$ khi đã biết hiện tại $Y$.
  3. **Hệ quả chung ($X \to Z \leftarrow Y$, *giải thích loại trừ*):** Hai nguyên nhân vốn độc lập (Mưa $\perp$ Vòi tưới) trở nên **phụ thuộc âm** một khi quan sát thấy hệ quả chung $Z = 1$ (cỏ ướt).

<!--en:9f73dcd8-->
::: {.slide title="Kỳ vọng: khối tâm và các ước lượng không chệch"}

<!--en:45e66ad7-->
[Mômen bậc nhất]{.kicker}

<!--en:02e2ca85-->
- **Kỳ vọng** (trung bình $\mu = \mathbb{E}[X]$) là khối tâm có trọng số theo xác suất:
  $$\mathbb{E}[X] = \sum_x x\,P(X = x), \qquad \mathbb{E}[f(X)] = \sum_x f(x)\,P(X = x)$$

<!--en:c42211d9-->
- *Ví dụ:* Lợi suất đầu tư $0.5(0) + 0.4(2) + 0.1(10) = 1.8$; biến chỉ báo Bernoulli $X \in \{0, 1\}$ có $\mathbb{E}[X] = p$.

<!--en:b5510b37-->
- **Tính tuyến tính của kỳ vọng (luôn đúng, ngay cả khi $X, Y$ phụ thuộc nhau):**
  $$\mathbb{E}[aX + bY] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y]$$
  Nhờ vậy $\mathbb{E}[\hat{p}_n] = \frac{1}{n}\sum_{i=1}^n \mathbb{E}[X_i] = p$: tần suất mẫu và gradient SGD trên minibatch đều là các ước lượng **không chệch**.

<!--en:c3c77644-->
::: {.slide title="Phương sai và độ lệch chuẩn: đo lường độ phân tán"}

<!--en:8269df49-->
[Mômen trung tâm bậc hai]{.kicker}

<!--en:65d4ecb1-->
- **Phương sai** đo kỳ vọng bình phương độ lệch quanh $\mu = \mathbb{E}[X]$; **độ lệch chuẩn** $\sigma = \sqrt{\mathrm{Var}(X)}$ khôi phục đơn vị gốc của $X$:
  $$\mathrm{Var}(X) = \mathbb{E}\!\left[(X - \mu)^2\right] = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$$

<!--en:f5e046ac-->
- **Tính bất biến khi tịnh tiến và co giãn bậc hai:** $\mathrm{Var}(aX + b) = a^2\,\mathrm{Var}(X)$.

<!--en:cda4da9c-->
- *Lợi suất đầu tư:* $\mathbb{E}[X^2] = 0.5(0) + 0.4(4) + 0.1(100) = 11.6$, nên $\mathrm{Var}(X) = 11.6 - 1.8^2 = 8.36$ ($\sigma \approx 2.9$).

<!--en:aec83d02-->
- *Biến chỉ báo Bernoulli $X \in \{0, 1\}$:* Vì $X^2 = X$, $\mathrm{Var}(X) = p - p^2 = p(1 - p) \le \frac{1}{4}$ (đạt cực đại tại $p = 0.5$).

<!--en:7e8bdda9-->
::: {.slide title="Hiệp phương sai, tương quan và phương sai của trung bình mẫu"}

<!--en:15c0aab1-->
[Biến thiên cùng chiều và quy luật 1/√n]{.kicker}

<!--en:0341ff07-->
- **Hiệp phương sai và hệ số tương quan** ($\rho = \frac{\mathrm{Cov}(X, Y)}{\sigma_X \sigma_Y} \in [-1, 1]$) định lượng mức biến thiên tuyến tính cùng nhau:
  $$\mathrm{Cov}(X, Y) = \mathbb{E}\!\left[(X - \mu_X)(Y - \mu_Y)\right]$$

<!--en:ecb28b4e-->
- **Phương sai của một tổng:** Khai triển $\mathbb{E}[(X - \mu_X + Y - \mu_Y)^2]$ cho ta
  $$\mathrm{Var}(X + Y) = \mathrm{Var}(X) + \mathrm{Var}(Y) + 2\,\mathrm{Cov}(X, Y)$$

<!--en:533580da-->
- **Vì sao lấy trung bình lại chia phương sai cho $n$:** Với $n$ mẫu rút độc lập ($\mathrm{Cov} = 0$), các phương sai cộng lại với nhau ($\mathrm{Var}(\sum_{i=1}^n X_i) = n\sigma^2$), và phép chia cho $n$ nhân phương sai với $1/n^2$:
  $$\mathrm{Var}(\bar{X}_n) = \frac{\sigma^2}{n} \implies \mathrm{SE}(\bar{X}_n) = \frac{\sigma}{\sqrt{n}}$$

<!--en:1865614f-->
::: {.slide title="Bất đẳng thức Chebyshev, định lý giới hạn trung tâm và kiểm định độ chệch"}

<!--en:0812d2b4-->
[Ý nghĩa thống kê]{.kicker}

<!--en:08c4e4c4-->
- Với đồng xu cân đối ($p = 0.5$), $\mathrm{SE}(\hat{p}_n) = \sqrt{p(1-p)/n} = 0.5/\sqrt{n}$. So sánh $\hat{p} = 0.56$ tại hai cỡ mẫu:
  - **$56/100$ lần tung ($\mathrm{SE} = 0.05$):** Độ lệch $0.06$ bằng **$1.2\,\mathrm{SE}$** ($p\text{-value} \approx 0.27$, dao động ngẫu nhiên thông thường).
  - **$5{,}600/10{,}000$ lần tung ($\mathrm{SE} = 0.005$):** Độ lệch $0.06$ bằng **$12\,\mathrm{SE}$** ($p\text{-value} \approx 0$, bằng chứng dứt khoát rằng đồng xu bị lệch).

<!--en:7b048ff4-->
- **Bất đẳng thức Chebyshev (cho mọi phân phối):** $P(|X - \mu| \ge k\sigma) \le 1/k^2$ (tại $k=2$, xác suất đuôi $\le 25\%$).

<!--en:a8c62a3f-->
- **Định lý giới hạn trung tâm (đuôi Gauss cho trung bình mẫu):** $\bar{X}_n$ nằm trong $\pm 1\sigma / \pm 2\sigma / \pm 3\sigma$ với xác suất **$68\% / 95\% / 99.7\%$** (khoảng tin cậy $95\%$: $\hat{p} \pm 1.96\,\mathrm{SE}$).

<!--en:cb8f37b3-->
::: {.slide title="Đánh giá bộ phân loại: nhiễu minibatch so với so sánh bắt cặp"}

<!--en:31e88643-->
[Đánh giá học máy và thanh sai số]{.kicker}

<!--en:958e0905-->
Mỗi dự đoán trên tập kiểm tra là một biến Bernoulli với $\mathrm{SE}(\hat{p}_n) = \sqrt{p(1-p)/n}$:

<!--en:bd98f10b-->
- **Minibatch ($n = 256$) so với tập kiểm tra ($n = 10{,}000$) tại $p = 0.90$:** Trên minibatch, $\mathrm{SE} \approx \mathbf{1.9\%}$ (mức sụt giảm $3\%$ chỉ là nhiễu bình thường), trong khi trên tập kiểm tra $\mathrm{SE} = \mathbf{0.30\%}$.

<!--en:365f0b25-->
- **Vì sao đánh giá bắt cặp trên *cùng* tập kiểm tra vượt trội:** Trên $10{,}000$ ảnh dùng chung, $9{,}700$ mẫu hai mô hình cùng kết quả sẽ triệt tiêu lẫn nhau ($\mathrm{Cov} > 0$), kéo $\mathrm{SE}(\hat{p}_A - \hat{p}_B)$ từ $0.42\%$ xuống còn **$\mathbf{0.17\%}$** (mức cải thiện $+0.5\%$ ứng với $= 2.9\,\mathrm{SE}$).

<!--en:247dd6d0-->
::: {.slide title="Ví dụ chi tiết: bỏ quên tỷ lệ nền trong sàng lọc y khoa và phát hiện bất thường"}

<!--en:c1a9134c-->
[Định lý Bayes trong thực tiễn]{.kicker}

<!--en:c56e8af6-->
- Một xét nghiệm chẩn đoán $D_1 \in \{0, 1\}$ cho tình trạng HIV $H \in \{0, 1\}$ có **độ nhạy $100\%$** ($P(D_1{=}1 \mid H{=}1) = 1.00$) và **độ đặc hiệu $99\%$** ($P(D_1{=}1 \mid H{=}0) = 0.01$), với tỷ lệ lưu hành $P(H{=}1) = 0.0015$.

<!--en:63dd198d-->
- Theo quy tắc tổng, $P(D_1{=}1) = 1.00(0.0015) + 0.01(0.9985)$, tức $= 0.011485$. Định lý Bayes cho ta:
  $$P(H{=}1 \mid D_1{=}1) = \frac{0.0015}{0.011485} = \mathbf{0.1306} \;(13.1\%)$$

<!--en:d89a9fc6-->
- **Vì sao thấp đến vậy?** Trong $10{,}000$ người, cả $15$ ca nhiễm đều dương tính, nhưng $1\%$ của $9{,}985$ người khỏe mạnh tạo ra **$\approx 100$ báo động giả** ($15 / 115 \approx 13.1\%$).

<!--en:9abbc32a-->
::: {.slide title="Cập nhật Bayes tuần tự và bằng chứng có tương quan"}

<!--en:0da9f409-->
[Sàng lọc hai bước và Monte Carlo]{.kicker}

<!--en:8f39ef7a-->
- **Xét nghiệm kiểm chứng $D_2$** (độ nhạy $0.98$, dương tính giả $0.03$): Dưới giả định độc lập có điều kiện $D_1 \perp D_2 \mid H$, tỷ lệ dương tính giả đồng thời giảm xuống $0.01 \times 0.03 = 0.0003$:
  $$P(H{=}1 \mid D_1{=}1, D_2{=}1) = \frac{0.00147}{0.00147 + 0.00030} = \mathbf{0.8307}$$

<!--en:1d50146a-->
- **Sai số có tương quan:** Nếu cơ chế sinh hóa chung làm các ca dương tính giả đi kèm nhau ($P(D_1{=}1, D_2{=}1 \mid H{=}0) > 0.0003$), báo động giả sẽ nhân lên và xác suất hậu nghiệm sụt giảm (chẳng hạn chỉ còn $32.9\%$ nếu tỷ lệ dương tính giả đồng thời tăng gấp mười lần lên $0.003$).

<!--en:84c48cec-->
::: {.slide title="Kiểm tra khái niệm: sai số chuẩn và cập nhật Bayes"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:9268f8b6-->
Hãy thử trực giác của bạn trên ba bài toán thiết kế học máy thực tế:

<!--en:0c168fc2-->
1. **Chọn kích thước tập kiểm tra:** Bộ phân loại của bạn có độ chính xác $p \approx 0.90$. Cần bao nhiêu mẫu kiểm tra $n$ để đạt sai số chuẩn $\mathrm{SE}(\hat{p}_n) = 0.005$ ($0.5\%$)? Và cần bao nhiêu mẫu để đạt $\mathrm{SE} = 0.0025$?

<!--en:015aa304-->
2. **Giải thích loại trừ:** Tung hai đồng xu cân đối độc lập $X, Y \in \{0, 1\}$ và quan sát thấy $Z = \max(X, Y) = 1$ (có ít nhất một đồng xu ngửa). Giá trị $P(X = 1 \mid Z = 1)$ bằng bao nhiêu, và nó thay đổi thế nào nếu sau đó ta biết thêm $Y = 1$?

<!--en:b2c31618-->
3. **Dịch chuyển tiên nghiệm:** Nếu xét nghiệm HIV đầu tiên (độ nhạy $100\%$, dương tính giả $1\%$) được dùng tại một phòng khám nguy cơ cao nơi tỷ lệ lưu hành là $P(H = 1) = 0.01$ ($1\%$) thay vì $0.15\%$, thì $P(H = 1 \mid D_1 = 1)$ bằng bao nhiêu?

<!--en:557b98b6-->
**Đáp án:**

<!--en:dc4b901c-->
1. $\sqrt{0.9 \times 0.1 / n} = 0.005 \implies n = 0.09 / 0.000025 = \mathbf{3{,}600}$ ảnh. Giảm một nửa $\mathrm{SE}$ xuống $0.0025$ đòi hỏi dữ liệu gấp $4\times$: **$\mathbf{14{,}400}$** ảnh.

<!--en:555b5988-->
2. $P(X = 1 \mid Z = 1) = \mathbf{2/3}$ (trong ba kết quả $\{(1,0), (0,1), (1,1)\}$). Quan sát thấy $Y = 1$ đã *giải thích loại trừ* cho $Z = 1$, kéo $P(X = 1 \mid Z = 1, Y = 1)$ trở về **$\mathbf{1/2}$**.

<!--en:0b39d077-->
3. $P(H = 1 \mid D_1 = 1) = \frac{1.00 \times 0.01}{1.00(0.01) + 0.01(0.99)} = \frac{0.01}{0.0199} \approx \mathbf{50.3\%}$ (số ca dương tính thật và dương tính giả lúc này xấp xỉ tỷ lệ $1{:}1$).

<!--en:97369ca1-->
::: {.slide title="Tóm tắt: các công cụ xác suất và vai trò trong học sâu"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:0df08f04-->
| Khái niệm / quy tắc | Biểu thức toán học | Quy luật co giãn / hành vi | Vai trò chính trong học sâu |

<!--en:cbf6a3dc-->
| **Lấy biên (quy tắc tổng)** | $P(X) = \sum_y P(X, Y)$ | Thu gọn một trục (`sum(axis=...)`) | Lấy trung bình qua biến tiềm ẩn và tổ hợp mô hình |

<!--en:2df3342e-->
| **Quy tắc dây chuyền (tích)** | $P(X, Y) = P(Y \mid X)\,P(X)$ | Phân tích chính xác mọi phân phối đồng thời $P(\mathbf{x})$ | Các LLM tự hồi quy $\prod_t P(x_t \mid x_{<t})$ |

<!--en:e5e74da6-->
| **Định lý Bayes** | $P(H \mid D) = \frac{P(D \mid H)P(H)}{P(D)}$ | Hậu nghiệm $\propto$ hợp lý $\times$ tiên nghiệm | Ước lượng MAP, sàng lọc bất thường và y khoa |

<!--en:d42c3d5d-->
| **Tính tuyến tính của kỳ vọng** | $\mathbb{E}[aX + bY] = a\mathbb{E}[X] + b\mathbb{E}[Y]$ | Đúng ngay cả khi $X, Y$ phụ thuộc nhau | Ước lượng gradient SGD không chệch trên minibatch |

<!--en:ccdf4e8f-->
| **Sai số chuẩn của trung bình** | $\mathrm{SE}(\bar{X}_n) = \sigma / \sqrt{n}$ | $4\times$ dữ liệu $\to \frac{1}{2}$ sai số; $100\times$ dữ liệu $\to \frac{1}{10}$ sai số | Chọn cỡ tập kiểm tra và so sánh mô hình bắt cặp |

<!--en:47b5876e-->
| **Bất định nội tại so với nhận thức** | Nhiễu dữ liệu so với thiếu biết tham số | Nội tại: không giảm được; nhận thức: $\propto 1/\sqrt{n}$ | Hiệu chuẩn softmax so với thu thập dữ liệu chủ động |
