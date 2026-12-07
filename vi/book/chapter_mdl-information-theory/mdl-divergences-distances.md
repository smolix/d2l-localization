<!--en:949c2ad4-->
# Phân kỳ f

<!--en:5590f6c1-->
Xuyên suốt cuốn sách này, mỗi khi khớp một mô hình bằng hợp lý cực đại, chúng ta đo mức độ khớp với dữ liệu bằng một con số duy nhất: phân kỳ KL. Tuy nhiên, như đã thấy ở cuối :numref:`sec_mdl-information_theory`, phân kỳ KL có một điểm mù rõ rệt: nó vọt lên vô cùng ngay khoảnh khắc mô hình gán xác suất bằng 0 cho một biến cố thực sự xảy ra. Một bộ phân loại hiếm khi gặp vấn đề này vì tầng softmax không bao giờ xuất ra giá trị 0 tuyệt đối. Ngược lại, một mạng sinh ánh xạ vector nhiễu số chiều thấp vào không gian ảnh lại vấp phải điều đó ngay lập tức, bởi các mẫu của nó nằm trên một mặt mỏng trong không gian ảnh và có thể trượt hoàn toàn khỏi dữ liệu thực. Vậy còn những cách nào khác để so sánh hai phân phối, và phép so sánh nào vẫn phân biệt được một mô hình gần đúng với một mô hình sai lệch rất xa?

<!--en:680cfe59-->
Ví dụ đơn giản nhất có thể đã bộc lộ ngay điều gì có thể trục trặc. Giả sử dữ liệu tập trung tại một điểm duy nhất, $P = \delta_0$, trong khi mô hình đặt toàn bộ khối lượng xác suất tại một điểm duy nhất cách đó một khoảng $d$, tức $Q = \delta_d$. Theo trực giác, mô hình tại $d = 0.01$ là gần đúng còn tại $d = 100$ là sai lệch rất xa, nên một hàm mất mát hữu ích phải phân biệt được hai trường hợp này. :numref:`tab_mdl-point-mass-table` cho thấy kết quả mà năm phép so sánh tiêu chuẩn trả về.

<!--en:bc775f45-->
:Năm phép so sánh giữa hai khối lượng điểm $\delta_0$ và $\delta_d$. Hàng MMD sử dụng hàm hạt nhân RBF có thang độ dài bằng $1$.

<!--en:6e8a594e-->
| phép so sánh | $d = 0.01$ | $d = 1$ | $d = 100$ |

<!--en:aa88dc72-->
| phân kỳ KL $D_{\textrm{KL}}(P\|Q)$ | $\infty$ | $\infty$ | $\infty$ |

<!--en:ba9a6195-->
| phân kỳ Jensen–Shannon | $\log 2$ | $\log 2$ | $\log 2$ |

<!--en:f1c9f3e1-->
| khoảng cách biến thiên toàn phần | $1$ | $1$ | $1$ |

<!--en:0e7c00fd-->
| độ lệch trung bình cực đại $\textrm{MMD}^2$ | $0.0001$ | $0.79$ | $2.00$ |

<!--en:0c7949ed-->
| khoảng cách Wasserstein $W_1$ | $0.01$ | $1$ | $100$ |

<!--en:b20f00b9-->
Hãy quan sát kỹ bảng trên: ba trong năm hàng không hề nhúc nhích khi $d$ thay đổi. Một mô hình được huấn luyện bằng bất kỳ thước đo nào trong ba hàng đó đều nhận cùng một giá trị mất mát tại $d = 0.01$ cũng như tại $d = 100$, và do đó nhận gradient bằng 0 theo $d$. Mạng đối kháng sinh (GAN) nguyên bản trong :numref:`chap_gans` từng rơi đúng vào tình thế bế tắc này, vì hàm mục tiêu của nó rút gọn về hàng Jensen–Shannon sai khác một hằng số.

<!--en:8668418c-->
Ba hàng bị đóng băng đó thuộc về cùng một họ. Phân kỳ KL so sánh $P$ và $Q$ thông qua tỷ số mật độ $p/q$ của chúng. Nếu giữ nguyên tỷ số mật độ ấy và thay đổi hàm lồi tác động lên nó, ta thu được một họ rộng gọi là các *phân kỳ f*. Mọi thành viên trong họ này đều dùng chung một chứng minh tính không âm, một phương pháp ước lượng từ mẫu dữ liệu và một nguyên nhân cấu trúc khiến chúng mù trước khoảng cách $d$. Hai hàng còn lại, vốn thay đổi theo $d$, hoàn toàn tránh dùng tỷ số mật độ; chúng ta sẽ nghiên cứu chúng trong :numref:`sec_mdl-test-functions-transport`.

<!--en:7462d368-->
Một khi đã thiết lập xong họ phân kỳ này, chúng ta sẽ giải quyết ba câu hỏi lặp đi lặp lại trong học sâu. Thứ nhất, việc phân phối nào đứng trước trong phân kỳ KL có quan trọng hay không: dữ liệu đứng trước như trong hợp lý cực đại hay mô hình đứng trước như trong suy luận biến phân (:numref:`sec_mdl-fwd-vs-rev-kl`)? Thứ hai, một giá trị phân kỳ nhỏ thực sự đảm bảo điều gì trước một phép kiểm định cố phân biệt $P$ với $Q$ (:numref:`sec_mdl-tv-pinsker`)? Thứ ba, ta vẫn có thể tính được gì khi cả hai phân phối chỉ được biết thông qua các mẫu dữ liệu (:numref:`sec_mdl-f-gan-dual`)? :numref:`sec_mdl-coding-compression` đã khép lại ở câu hỏi thứ ba, và huấn luyện đối kháng đặt nền tảng trên câu trả lời của nó.

<!--en:eb807b32-->
Xuyên suốt mục này, mọi logarit đều là logarit tự nhiên, nên phân kỳ KL và phân kỳ Jensen–Shannon được đo bằng nat. Ta viết $P$ cho phân phối dữ liệu hoặc phân phối đích và $Q$ cho mô hình, $p$ và $q$ cho hàm khối xác suất hoặc hàm mật độ tương ứng, còn $u = p/q$ cho *tỷ số mật độ* của chúng.

<!--en:d91be9ae-->
Ta có thể kiểm tra trực tiếp từng mục của :numref:`tab_mdl-point-mass-table` bằng mã lệnh. Ô mã tiếp theo biểu diễn $\delta_0$ và $\delta_d$ dưới dạng hai vector xác suất $(1, 0)$ và $(0, 1)$ trên miền giá hai điểm $\{0, d\}$ rồi tính từng phép so sánh ngay từ định nghĩa. Ba định nghĩa đầu sẽ được trình bày trong mục này và hai định nghĩa còn lại ở mục kế tiếp.

<!--en:ff87e4b2-->
## Họ phân kỳ f

<!--en:26ce30b4-->
Trước khi tổng quát hóa phân kỳ KL, hãy xác định những tính chất tối thiểu mà bất kỳ phép so sánh nào giữa hai phân phối cần thỏa mãn. Khi đó họ phân kỳ f sẽ xuất hiện một cách tự nhiên khi ta hỏi chứng minh tính không âm của KL thực sự sử dụng những thành phần nào.

<!--en:82996d4e-->
### Phân kỳ và metric

<!--en:99ce8e45-->
Ở mức tối thiểu, một "khoảng cách giữa các phân phối" phải triệt tiêu khi hai phân phối trùng nhau và dương ngặt khi chúng khác nhau. Một **phân kỳ** là bất kỳ hàm nào của hai phân phối thỏa mãn tính chất này:

<!--en:9ecde5d7-->
Không cần thêm điều kiện nào khác. Một **metric**, giống như khoảng cách Euclid $\|\mathbf{x} - \mathbf{y}\|$ giữa hai vector (:numref:`sec_linear-algebra`), còn phải thỏa mãn thêm tính đối xứng $D(P, Q) = D(Q, P)$ và bất đẳng thức tam giác $D(P, R) \leq D(P, Q) + D(Q, R)$. Phân kỳ KL là một phân kỳ: bất đẳng thức Gibbs (:numref:`sec_mdl-information_theory`) đảm bảo $D_{\textrm{KL}}(P\|Q) \geq 0$ và dấu bằng chỉ xảy ra khi $P = Q$. Tuy nhiên, nó vi phạm cả hai tiên đề của metric, và chỉ một cặp phân phối Gauss một biến cũng đủ cho thấy ngay cả hai vi phạm này. Như đã tính ở mục đó, phân kỳ KL giữa hai phân phối Gauss là

<!--en:f9bd0b20-->
Với $P = \mathcal{N}(0, 1)$ và $Q = \mathcal{N}(0, 4)$, công thức này cho $D_{\textrm{KL}}(P\|Q) \approx 0.318$ nat theo một chiều và $D_{\textrm{KL}}(Q\|P) \approx 0.807$ nat theo chiều ngược lại, nên KL không đối xứng. Bất đẳng thức tam giác bị vi phạm vì một lý do khác. Xét ba phân phối Gauss có phương sai đơn vị đặt tâm tại $0$, $1$ và $2$: công thức trên cho $D_{\textrm{KL}} = \tfrac{1}{2}$ với mỗi cặp liền kề, nhưng lại cho $2$ với cặp ngoài cùng, mà $2 > \tfrac{1}{2} + \tfrac{1}{2}$. Vì KL tăng theo *bình phương* khoảng cách giữa các kỳ vọng, nó cư xử giống bình phương khoảng cách Euclid hơn là một độ dài thực thụ.

<!--en:bc19e042-->
Không vi phạm nào trong hai vi phạm trên cần phải sửa chữa. Cực tiểu hóa một phân kỳ không dùng đến tính đối xứng hay bất đẳng thức tam giác, và tính bất đối xứng của KL hóa ra lại là một lựa chọn mô hình hóa thực chất (:numref:`sec_mdl-fwd-vs-rev-kl`). Tuy vậy, bất cứ khi nào một chứng minh cần nối chuỗi các phép so sánh từ $P$ sang $Q$ rồi từ $Q$ sang $R$, bất đẳng thức tam giác trở nên thiết yếu. May mắn là họ phân kỳ mà chúng ta sắp xây dựng cũng bao gồm cả những metric thực thụ.

<!--en:77fa242b-->
### Khuôn mẫu phân kỳ f

<!--en:649f569c-->
Bất đẳng thức Gibbs là thứ biến KL thành một phân kỳ hợp lệ. Ta hãy xem xét kỹ chứng minh của nó, bởi bất kỳ hàm nào khác có cùng hai tính chất ấy cũng sẽ sinh ra một phân kỳ.

<!--en:f0c1afb4-->
Trước hết, hãy viết lại KL dưới dạng kỳ vọng theo $Q$ của một hàm theo tỷ số mật độ $u(x) = p(x)/q(x)$:

<!--en:721b18fb-->
Nhìn theo cách này, KL đánh trọng số mỗi kết cục theo $Q$ và phạt tỷ số mật độ của nó thông qua hàm $u \log u$. Hãy kiểm tra công thức này trên ví dụ xuyên suốt từ :numref:`sec_mdl-information_theory`, cặp phân phối rời rạc $P = (0.6, 0.3, 0.1)$ và $Q = (0.2, 0.5, 0.3)$. Ở đây các tỷ số lần lượt là $u = 3$, $0.6$ và $\tfrac13$, với trọng số $0.2$, $0.5$ và $0.3$:

<!--en:3220e14c-->
khớp với giá trị phân kỳ KL mà ta đã tìm được trước đó.

<!--en:e72e2b7f-->
Thứ hai, hãy nhìn vào chứng minh tính không âm. Trong :numref:`sec_mdl-information_theory`, chúng ta đã áp dụng bất đẳng thức Jensen một lần cho $-\log(q/p)$ theo $P$. Nếu thực hiện theo $Q$ trên hàm $u \log u$, lập luận một bước tương tự ấy chỉ dùng đúng hai dữ kiện: hàm số là lồi và bằng 0 tại $u = 1$. Không có gì ngăn cản ta thay $u \log u$ bằng bất kỳ hàm nào thỏa mãn hai tính chất đó. Giả sử $f : (0, \infty) \to \mathbb{R}$ là hàm lồi thỏa mãn $f(1) = 0$, và định nghĩa $f(0) = \lim_{u \downarrow 0} f(u)$, giá trị này có thể bằng $+\infty$. Tạm thời giả sử rằng $p(x) = 0$ tại mọi nơi có $q(x) = 0$, ký hiệu là $P \ll Q$, để kỳ vọng lấy theo $Q$ bao quát được toàn bộ $P$. **Phân kỳ f** của $P$ đối với $Q$ là :cite:`Csiszar.1967`

<!--en:fb3f5742-->
Tại từng điểm, tỷ số $u = p/q$ đo mức độ $P$ biểu diễn dư hay thiếu $x$ so với $Q$, còn $f$ ấn định một mức phạt triệt tiêu khi $u = 1$. Ta gọi $f$ là *hàm phân kỳ*. Nhiều tài liệu gọi nó là hàm sinh của phân kỳ, và đoạn mã bên dưới lưu các hàm này trong một từ điển có tên `generators`. Tuy nhiên, trong lời văn, ta dành thuật ngữ *mạng sinh* cho mạng tạo mẫu dữ liệu như trong :numref:`sec_gan_objectives`.

<!--en:4541be03-->
Để xác định chính xác khi nào phân kỳ bằng 0, ta cần làm chặt nhẹ tính lồi: ta gọi $f$ là *lồi ngặt tại $1$* nếu tồn tại một đường thẳng đi qua $(1, 0)$ nằm thấp hơn $f$ một cách ngặt tại mọi điểm khác, nghĩa là $f(u) > c\,(u - 1)$ với mọi $u \neq 1$ và một hệ số góc $c$ nào đó.

<!--en:8e09e209-->
**Mệnh đề (tính không âm).** *Với mọi hàm lồi $f$ thỏa mãn $f(1) = 0$ và $P \ll Q$,*

<!--en:1020c70b-->
*và nếu $f$ lồi ngặt tại $1$, thì $D_f(P\|Q) = 0$ khi và chỉ khi $P = Q$.*

<!--en:cf32a969-->
**Chứng minh.** Bất đẳng thức Jensen (:numref:`subsec_mdl-jensen`) phát biểu rằng $\mathbb{E}[f(U)] \geq f(\mathbb{E}[U])$ với mọi hàm lồi $f$ và biến ngẫu nhiên $U$. Áp dụng nó cho $U = u(x)$ với $x \sim Q$. Toàn bộ chứng minh dựa trên một đồng nhất thức duy nhất: tỷ số mật độ có kỳ vọng bằng 1 dưới $Q$, vì $\mathbb{E}_Q[u] = \sum_x q(x)\, p(x)/q(x) = \sum_x p(x) = 1$. Do đó

<!--en:b1486db0-->
Xét trường hợp dấu bằng xảy ra, lấy đường thẳng tựa $c\,(u - 1)$ nằm thấp hơn $f$ một cách ngặt bên ngoài điểm $1$. Khi đó $D_f(P\|Q) \geq \mathbb{E}_Q[c\,(u - 1)] = 0$, và độ chênh lệch chính là kỳ vọng của $f(u) - c\,(u - 1)$, vốn dương ngặt tại mọi nơi có $u \neq 1$. Vì vậy $D_f(P\|Q) = 0$ buộc $u(x) = 1$ tại mọi $x$ có $q(x) > 0$, nghĩa là $P = Q$. $\blacksquare$

<!--en:1950d86f-->
Đồng nhất thức $\mathbb{E}_Q[u] = 1$ làm động lực cho chứng minh này còn kéo theo một hệ quả tiện lợi thứ hai mà ta sẽ dùng lại nhiều lần: việc cộng thêm bất kỳ bội số $c\,(u - 1)$ nào vào $f$ đều giữ nguyên mọi phân kỳ, vì $\mathbb{E}_Q[c\,(u - 1)] = 0$. Chẳng hạn, hai hàm $u \log u$ và $u \log u - u + 1$ cùng định nghĩa một phân kỳ KL duy nhất.

<!--en:1c818a77-->
Cho đến giờ ta vẫn giả sử $P \ll Q$, thế nhưng ví dụ khối lượng điểm ở đầu bài lại vi phạm điều kiện đó. Một mô hình sinh cũng bắt đầu quá trình huấn luyện trong đúng chế độ ấy, khi mẫu sinh ra và dữ liệu thực nằm ở hai miền rời nhau, nên ta phải mở rộng $D_f$ để xử lý các điểm bằng không trong $q$. Những kết cục có $p(x) = q(x) = 0$ không đóng góp gì. Tại nơi $p(x) = 0 < q(x)$, phần đóng góp đơn giản là $q(x)\, f(0)$ đúng như định nghĩa đã nêu. Tại nơi $q(x) = 0 < p(x)$, tỷ số mật độ bùng nổ ra vô cùng, nên ta định nghĩa phần đóng góp là giới hạn của $q\, f(p/q)$ khi $q \downarrow 0$. Đặt $t = p/q$ sẽ viết lại biểu thức này thành $p\, f(t)/t$, có giới hạn bằng $p(x)\, f'(\infty)$ với $f'(\infty) := \lim_{t \to \infty} f(t)/t$. Đối với hàm lồi $f$, cát tuyến $f(t)/t$ và đạo hàm $f'(t)$ có cùng giới hạn tại vô cùng, điều này giải thích ký hiệu trên. Cả $f(0)$ lẫn $f'(\infty)$ đều có thể nhận giá trị $+\infty$.

<!--en:9704bf33-->
Bây giờ hãy áp dụng quy tắc này cho hai khối lượng điểm $\delta_0$ và $\delta_d$ với $d \neq 0$ bất kỳ. Tại $x = 0$ ta có $q = 0 < p = 1$, còn tại $x = d$ ta có $p = 0 < q = 1$, nên

<!--en:f2fb3d0b-->
Hãy để ý rằng $d$ đã biến mất khỏi vế phải. Kết quả này khẳng định một điều mạnh hơn rất nhiều so với những gì :numref:`tab_mdl-point-mass-table` đơn lẻ cho thấy: *mọi* phân kỳ f đều nhận giá trị hằng trên các miền giá rời nhau. Nó không thể phân biệt một mô hình trượt nhẹ với một mô hình trượt rất xa, nên mô hình được huấn luyện bằng nó nhận gradient bằng 0 theo khoảng cách ngăn cách hai miền giá. Với KL, $f(u) = u \log u$ cho $f(0) = 0$ và $f'(\infty) = \lim_{t \to \infty} \log t = \infty$, tái tạo đúng hàng đầu tiên của :numref:`tab_mdl-point-mass-table`. Hai hàng bị đóng băng còn lại sẽ suy ra ngay khi ta viết tường minh hàm phân kỳ của chúng.

<!--en:8092dc62-->
### Hàm phân kỳ thường gặp

<!--en:f622d520-->
Mỗi hàng của :numref:`tab_mdl-f-div-generators` tương ứng với một cách chọn hàm $f$, và :numref:`fig_mdl-f-div-generators` vẽ sáu đường cong trong số đó đặt cạnh nhau. Cột $f''(1)$ ghi lại độ cong tại $u = 1$ sẽ đóng vai trò trung tâm ở tiểu mục kế tiếp.

<!--en:707a8742-->
:Các hàm phân kỳ thường gặp. Mỗi hàng liệt kê hàm $f$ của một phân kỳ, độ cong của nó tại $u = 1$, phân kỳ có đối xứng hay không và bản thân nó (hoặc căn bậc hai của nó) có phải là metric hay không.

<!--en:8c37f10f-->
| Phân kỳ | $f(u)$ | $f''(1)$ | Đối xứng? | Metric? |

<!--en:efbacb76-->
| Kullback–Leibler (thuận) | $u \log u$ | $1$ | không | không |

<!--en:e6d7146a-->
| KL nghịch | $-\log u$ | $1$ | không | không |

<!--en:e24bc821-->
| Pearson $\chi^2$ | $(u - 1)^2$ | $2$ | không | không |

<!--en:7ec89116-->
| bình phương Hellinger $d_{\mathrm{H}}^2$ | $(\sqrt{u} - 1)^2$ | $\tfrac12$ | có | $d_{\mathrm{H}}$ là metric |

<!--en:359cffef-->
| biến thiên toàn phần | $\tfrac{1}{2}\lvert u - 1 \rvert$ | không có (điểm gãy) | có | có |

<!--en:10b5f4f5-->
| Jensen–Shannon | $\tfrac{u}{2} \log u - \tfrac{u+1}{2} \log \tfrac{u+1}{2}$ | $\tfrac14$ | có | $\sqrt{\textrm{JS}}$ là metric |

<!--en:d71b73d7-->
| phân kỳ $\alpha$ ($\alpha \neq 0, 1$) | $\dfrac{u^\alpha-\alpha u+\alpha-1}{\alpha(\alpha-1)}$ | $1$ | chỉ tại $\alpha = \tfrac{1}{2}$ | căn bậc hai tại $\alpha = \tfrac{1}{2}$ |

<!--en:a5fe3676-->
![Sáu hàm phân kỳ, trong đó các đường cong trơn được tịnh tiến thêm $f'(1)(u-1)$ để mỗi đường đều tiếp xúc với trục không tại $u=1$ mà không làm thay đổi phân kỳ tương ứng. Gần $u=1$, các đường cong trơn là những đường parabol có độ cong $1, 1, 2, \tfrac12, \tfrac14$ như liệt kê trong bảng, trong khi biến thiên toàn phần có một góc nhọn. Xa khỏi $u=1$, chúng phạt sự sai lệch theo những cách rất khác nhau: KL nghịch bùng nổ khi $u \to 0$, KL và $\chi^2$ tăng siêu tuyến tính, còn biến thiên toàn phần tăng tuyến tính.](../img/mdl-it-f-div-generators.svg)

<!--en:46af4513-->
**KL nghịch** dùng $f(u) = -\log u$, vì $\mathbb{E}_Q[-\log(p/q)] = \mathbb{E}_Q[\log(q/p)] = D_{\textrm{KL}}(Q\|P)$. Hoán đổi hai đối số của KL do đó chỉ đơn giản là một lựa chọn khác của hàm $f$, nên cả hai chiều cùng đứng cạnh nhau trong một bảng. Bài tập :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`a đưa ra công thức tổng quát để hoán đổi đối số của bất kỳ phân kỳ f nào.

<!--en:9dedb414-->
**Biến thiên toàn phần** dùng $f(u) = \tfrac{1}{2}|u - 1|$, rút gọn thành $\sum_x q(x)\, \tfrac12 |p(x)/q(x) - 1| = \tfrac{1}{2}\sum_x |p(x) - q(x)|$. Ta ký hiệu nó là $\textrm{TV}(P, Q)$. Đây là một nửa khoảng cách $\ell_1$ giữa hai vector xác suất; trên cặp phân phối xuyên suốt của chúng ta, $\textrm{TV} = \tfrac12(0.4 + 0.2 + 0.2) = 0.4$. Chúng ta sẽ làm rõ con số này có ý nghĩa gì đối với việc phân biệt $P$ với $Q$ trong :numref:`sec_mdl-tv-pinsker`. Trên hai khối lượng điểm, hàm phân kỳ của nó cho $f(0) + f'(\infty) = \tfrac12 + \tfrac12 = 1$, giải thích hàng thứ ba của :numref:`tab_mdl-point-mass-table`.

<!--en:223f7b9d-->
**Phân kỳ $\chi^2$ của Pearson** dùng parabol $f(u) = (u - 1)^2$, cho $\chi^2(P\|Q) = \sum_x q(x)\,\big(p(x)/q(x) - 1\big)^2
= \sum_x (p(x) - q(x))^2 / q(x)$. Trên cặp phân phối ví dụ, nó nhận giá trị $0.16/0.2 + 0.04/0.5 + 0.04/0.3 = 1.0133$. Hãy chú ý mức phạt sai lệch nặng đến mức nào tại những nơi $Q$ nhỏ: riêng kết cục đầu tiên, nơi $q = 0.2$, đã đóng góp tới $0.8$ vào tổng giá trị.

<!--en:1f5b448a-->
**Phân kỳ Jensen–Shannon** :cite:`Lin.1991` đối xứng hóa KL bằng cách so sánh cả hai phân phối với hỗn hợp cân bằng của chúng là $M = \tfrac{1}{2}(P + Q)$ (có hàm khối xác suất $m$):

<!--en:29f6f94c-->
Vì $M$ đặt khối lượng xác suất ở bất kỳ nơi nào $P$ hoặc $Q$ có khối lượng, hai tỷ số $p/m$ và $q/m$ không bao giờ bùng nổ: $p/m = 2p/(p + q) \leq 2$, nên mỗi số hạng KL tối đa bằng $\log 2$. Do đó JS vừa đối xứng vừa bị chặn, $0 \leq \textrm{JS}(P, Q) \leq \log 2$, và chỉ chạm trần $\log 2$ khi $P$ và $Q$ có miền giá rời nhau (khi đó $p/m = 2$ tại mọi nơi có $p > 0$). Đáng chú ý là căn bậc hai của nó là một metric thực thụ :cite:`Endres.Schindelin.2003`. Viết :eqref:`eq_mdl-js-def` theo tỷ số $u$ sẽ thu được hàm phân kỳ nêu trong bảng (Bài tập :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`c), thỏa mãn $f(0) = f'(\infty) = \tfrac12 \log 2$. Tổng của chúng là $\log 2$, đúng bằng hàng thứ hai của :numref:`tab_mdl-point-mass-table`. Đồng nhất thức duy nhất $D_f(\delta_0\|\delta_d) = f(0) + f'(\infty)$ giờ đã giải thích trọn vẹn cả ba hàng bị đóng băng.

<!--en:c956e313-->
**Phân kỳ bình phương Hellinger** là $d_{\mathrm{H}}^2(P, Q) = \sum_x \big(\sqrt{p(x)} - \sqrt{q(x)}\big)^2$. Căn bậc hai của nó là $d_{\mathrm{H}}$ đơn giản chính là khoảng cách Euclid giữa hai vector $\sqrt{p}$ và $\sqrt{q}$, điều này lập tức biến $d_{\mathrm{H}}$ thành một metric (Bài tập :exref:`ex_mdl-divergences-distances-prove-that-total-variation`b).

<!--en:b34e944d-->
Hàng cuối cùng của bảng là một họ liên tục nằm bên trong họ phân kỳ f, tức các **phân kỳ $\alpha$** :cite:`Amari.2016`, ứng với hàm sinh

<!--en:f2e99370-->
Với mọi $\alpha \neq 0, 1$, hàm này lồi với $f_\alpha(1) = 0$ và độ cong $f_\alpha''(1) = 1$. Khi $\alpha \to 1$, nó tiến tới $u\log u - u + 1$, và khi $\alpha \to 0$, nó tiến tới $-\log u + u - 1$. Vì cộng thêm bội số của $u - 1$ không làm thay đổi phân kỳ, hai giới hạn này khôi phục lại KL thuận và KL nghịch. Ở điểm chính giữa $\alpha = \tfrac12$, ta thu được $2(\sqrt{u} - 1)^2$ (hai lần bình phương Hellinger), trong khi $\alpha = 2$ cho một nửa $\chi^2$. Như vậy chỉ một tham số $\alpha$ duy nhất đã nội suy trơn từ KL nghịch qua Hellinger sang KL thuận rồi tiếp tục tới $\chi^2$ (Bài tập :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`d kết nối họ này với phân kỳ Rényi).

<!--en:1a4a0959-->
Hãy tính giá trị của sáu hàng đầu tiên trên cặp phân phối ví dụ theo cả hai thứ tự đối số. KL sẽ in ra $0.396$ và $0.365$ nat, khớp với :numref:`sec_mdl-information_theory`, còn TV và $\chi^2(P\|Q)$ sẽ khớp với các phép tính tay ở trên.

<!--en:c4634e5f-->
Đúng như dự kiến, hàng KL bất đối xứng và hàng KL nghịch đơn giản là hàng KL với hai cột hoán đổi cho nhau. Hàng $\chi^2$ cũng bất đối xứng ($1.0133$ so với $0.8000$). Ngược lại, bình phương Hellinger ($0.1862$), TV ($0.4$) và JS đều đối xứng, trong đó JS ở mức $0.0911$ nat nằm thấp hơn nhiều so với mức trần $\log 2 \approx 0.693$. Sáu phân kỳ cùng quan sát một cặp phân phối nhưng trả về các giá trị trải rộng trên một bậc độ lớn, từ $0.09$ đến $1.01$. Thế nhưng nếu ta nhân KL với $2$, bình phương Hellinger với $4$ và JS với $8$, thì ba giá trị sau khi đổi thang lần lượt là $0.79$, $0.74$ và $0.73$. Vì sao ba hàm rất khác nhau của tỷ số mật độ lại cho kết quả gần trùng nhau như vậy, và các thừa số $2$, $4$, $8$ đến từ đâu?

<!--en:148febe2-->
### Dạng bậc hai cục bộ

<!--en:8e6b00c9-->
Các đường cong trong :numref:`fig_mdl-f-div-generators` cư xử rất khác nhau khi ở xa $u = 1$. Tuy nhiên, ở gần $u = 1$, chúng co lại thành một hàm duy nhất sai khác một thừa số hằng, và đây có lẽ là tính chất đáng ngạc nhiên nhất của toàn bộ họ phân kỳ f. Không có nội dung nào ở các tiểu mục sau của mục này phụ thuộc vào tiểu mục này, nên bạn có thể bỏ qua trong lần đọc đầu tiên.

<!--en:fe3da86a-->
Vì việc cộng thêm một số hạng tuyến tính $c\,(u - 1)$ giữ nguyên mọi phân kỳ, cả giá trị $f(1) = 0$ lẫn hệ số góc $f'(1)$ đều không ảnh hưởng đến $D_f$. Tính chất đầu tiên phân biệt hàm phân kỳ trơn này với hàm phân kỳ trơn khác là độ cong $f''(1)$. Ở gần $u = 1$, mọi hàm trơn $f$ đều trông giống parabol $\tfrac12 f''(1)(u - 1)^2$, và kỳ vọng của $(u - 1)^2$ dưới $Q$ không gì khác chính là phân kỳ $\chi^2$, $\mathbb{E}_Q[(u - 1)^2] = \sum_x (p(x) - q(x))^2/q(x)$. Đặt $r = \max_x |u(x) - 1|$ để đo mức độ tỷ số mật độ lệch ra xa khỏi $1$.

<!--en:ac01e00d-->
**Mệnh đề (dạng bậc hai cục bộ).** *Giả sử $P \ll Q$, $0 < r < 1$, $f$ khả vi ba lần trên $[1 - r, 1 + r]$ với $|f'''| \leq B$ trên đoạn đó, và $|u(x) - 1| \leq r$ với mọi $x$ có $q(x) > 0$. Khi đó*

<!--en:232b9793-->
**Chứng minh.** Vì $f(1) = 0$, định lý Taylor kèm phần dư cho $f(u) = f'(1)(u - 1) + \tfrac12 f''(1)(u - 1)^2 + R(u)$ với $|R(u)| \leq B |u - 1|^3 / 6$. Lấy kỳ vọng $\mathbb{E}_Q$ cho từng số hạng. Số hạng tuyến tính triệt tiêu vì $\mathbb{E}_Q[u - 1] = 0$, qua đó xóa bỏ khác biệt bậc nhất duy nhất giữa các hàm $f$. Số hạng bậc hai trở thành $\tfrac12 f''(1)\, \chi^2(P\|Q)$, còn phần dư thỏa mãn $\mathbb{E}_Q|R| \leq \tfrac{B}{6}\,\mathbb{E}_Q|u - 1|^3 \leq \tfrac{B r}{6}\, \mathbb{E}_Q(u - 1)^2 = \tfrac{B r}{6}\,\chi^2$. $\blacksquare$

<!--en:a96be2ff-->
Nói ngắn gọn, $D_f \approx \tfrac12 f''(1)\, \chi^2$ với sai số tương đối tỷ lệ thuận với $r$: bất cứ khi nào $P$ nằm gần $Q$, mọi phân kỳ f trơn đều chỉ là bội vô hướng của nhau. Các thừa số $2$, $4$ và $8$ mà ta nhân vào KL, bình phương Hellinger và JS đơn giản là $2/f''(1)$, và đích chung mà cả ba tích này xấp xỉ chính là $\chi^2(P\|Q) = 1.013$. Trên cặp phân phối ví dụ, chúng vẫn còn hụt khoảng một phần tư, điều không có gì lạ: tỷ số mật độ lớn nhất là $3$, tức $r = 2$, nằm ngoài giả thiết $r < 1$ của mệnh đề. Để quan sát xấp xỉ bậc hai ngày càng khít lại, ta hãy trượt $P$ về phía $Q$ dọc theo đoạn thẳng $P_t = Q + t\,(P - Q)$. Phép trượt này co mọi $u - 1$ theo thừa số $t$, cho $r = 2t$. Với bốn phân kỳ trơn, ta in ra tỷ số $D_f(P_t\|Q) / \big(\tfrac12 f''(1)\, \chi^2(P_t\|Q)\big)$, đại lượng sẽ hội tụ về $1$ với tốc độ tỷ lệ thuận với $t$.

<!--en:01412936-->
Tại $t = 0.5$, bốn phân kỳ đạt khoảng từ $75\%$ đến $85\%$ giá trị xấp xỉ bậc hai của chúng; tại $t = 0.1$ chúng vượt $91\%$, và tại $t = 0.01$ chúng vượt $99\%$. Giữa hai hàng cuối, $t$ giảm đi mười lần và độ hụt của mỗi phân kỳ cũng giảm gần mười lần, khớp với thừa số tuyến tính $r$ trong mệnh đề. Bản thân cận lý thuyết khá dè dặt: đối với KL tại $t = 0.1$, ta có $r = 0.2$ và $|f'''(u)| = 1/u^2 \leq 1/0.8^2$, cho phép sai số tương đối khoảng $10\%$, trong khi độ lệch thực tế chỉ là $4\%$. Bài học rút ra cho tối ưu hóa rất thiết thực: các phân kỳ f trơn chỉ bất đồng đáng kể trên những phân phối cách xa nhau, tức chế độ ở giai đoạn đầu huấn luyện khi mô hình vẫn còn ở xa dữ liệu.

<!--en:76c088bc-->
Bên trong một họ mô hình tham số, ma trận thông tin Fisher $\mathbf{I}(\boldsymbol{\theta}) = \mathbb{E}\big[\nabla_{\boldsymbol{\theta}}
\log q_{\boldsymbol{\theta}}\, \nabla_{\boldsymbol{\theta}} \log
q_{\boldsymbol{\theta}}^\top\big]$ trong :numref:`sec_mdl-maximum_likelihood` chi phối dạng bậc hai cục bộ chung này. Với một bước dịch tham số nhỏ $\mathbf{h}$, tỷ số mật độ giữa $q_{\boldsymbol{\theta} + \mathbf{h}}$ và $q_{\boldsymbol{\theta}}$ khai triển thành $u \approx 1 + \mathbf{h}^\top \nabla_{\boldsymbol{\theta}} \log q_{\boldsymbol{\theta}}$. Do đó $\chi^2(q_{\boldsymbol{\theta} + \mathbf{h}}\| q_{\boldsymbol{\theta}}) =
\mathbb{E}[(u - 1)^2] \approx \mathbf{h}^\top \mathbf{I}(\boldsymbol{\theta})\,
\mathbf{h}$, nên mọi phân kỳ trơn $D_f$ đều có ma trận Hesse bằng $f''(1)\, \mathbf{I}(\boldsymbol{\theta})$ tại $\mathbf{h} = \mathbf{0}$. Gradient tự nhiên trong :numref:`sec_mdl-adaptive-stochastic-methods`, dù thường được dẫn dắt từ phân kỳ KL, sẽ cho ra cùng một quy tắc cập nhật dưới bất kỳ phân kỳ f trơn nào. Biến thiên toàn phần là ngoại lệ duy nhất trong bảng: hàm phân kỳ của nó có điểm gãy tại $u = 1$ và không có đạo hàm bậc hai tại đó; Bài tập :exref:`ex_mdl-divergences-distances-sharpness-pinsker-coins-biases`b khảo sát điều này làm thay đổi hành vi của nó ra sao khi $P$ tiến gần tới $Q$.

<!--en:6e2603a2-->
## KL thuận và KL nghịch

<!--en:51e4536b-->
Hợp lý cực đại, tiêu chuẩn huấn luyện đứng sau phần lớn mô hình trong cuốn sách này, cực tiểu hóa phân kỳ KL với dữ liệu ở đối số thứ nhất. Suy luận biến phân cực tiểu hóa phân kỳ KL với mô hình ở đối số thứ nhất. Cả hai thứ tự đều xuất hiện thành hai hàng riêng biệt trong :numref:`tab_mdl-f-div-generators`, và khi ta khớp một mô hình $Q_{\boldsymbol{\theta}}$ (có mật độ $q_{\boldsymbol{\theta}}$) vào một phân phối đích $P$ nằm ngoài họ mô hình, chúng kéo mô hình theo hai hướng trái ngược nhau:

<!--en:08c69487-->
* **KL thuận**, $D_{\textrm{KL}}(P \,\|\, Q_{\boldsymbol{\theta}}) = \mathbb{E}_P[\log(p/q_{\boldsymbol{\theta}})]$, lấy kỳ vọng trên *phân phối thực*. Bất cứ khi nào $q_{\boldsymbol{\theta}}(x) \to 0$ tại một điểm có $p(x) > 0$, phân kỳ sẽ vọt lên vô cùng. Do đó KL thuận có tính *tránh giá trị 0*, hay *bao phủ đỉnh*: mô hình buộc phải trải rộng để che phủ mọi đỉnh của dữ liệu, tức mọi vùng mà $p$ tập trung khối lượng xác suất, ngay cả khi điều đó buộc nó phải dàn trải xác suất sang những vùng trống mà $P$ không bao giờ ghé qua.

<!--en:00b76e57-->
* **KL nghịch**, $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \,\|\, P) = \mathbb{E}_{Q_{\boldsymbol{\theta}}}[\log(q_{\boldsymbol{\theta}}/p)]$, lấy kỳ vọng trên *mô hình*. Ở đây mô hình bị phạt rất nặng nếu đặt khối lượng xác suất vào nơi phân phối thực không có gì, trong khi bất kỳ đỉnh nào bị mô hình bỏ qua đều không đóng góp gì vào hàm mục tiêu. Do đó KL nghịch có tính *ép về không*, hay *tìm kiếm đỉnh*: mô hình bám chặt vào phần phân phối đích mà nó có thể giải thích tốt.

<!--en:32b740e5-->
Trong thực tế, chiều phân kỳ được chọn thường tùy thuộc vào đại lượng nào thực sự tính toán được. KL thuận đòi hỏi mẫu từ $P$ và mật độ của mô hình, và cực tiểu hóa nó chính là hợp lý cực đại: :numref:`subsec_mdl-nll-crossentropy` chỉ ra rằng trung bình âm log hợp lý bằng entropy chéo từ phân phối thực nghiệm sang mô hình, chỉ sai khác KL thuận một hằng số độc lập với $\boldsymbol{\theta}$. KL nghịch đòi hỏi mẫu từ mô hình và mật độ của phân phối đích, đồng thời vẫn hoạt động ngay cả khi mật độ đích chỉ biết sai khác một hằng số chuẩn hóa. Suy luận biến phân (:numref:`sec_mdl-latent-em-elbo`) nằm đúng trong bối cảnh này: đích $P$ là phân phối hậu nghiệm có hằng số chuẩn hóa bất khả tính, nên phương pháp này cực tiểu hóa $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}}\|P)$ trên các xấp xỉ khả tính $Q_{\boldsymbol{\theta}}$.

<!--en:386d2ddd-->
Tuy nhiên, khi cả mẫu lẫn mật độ đều sẵn có ở hai phía, chiều của KL trở thành một lựa chọn thiết kế thực sự. Mạng trò được chưng cất từ mạng thầy [(:numref:`sec_lm_distillation`)]{.content-visible when-profile="staging"} sẽ trải rộng để bao quát mọi đầu ra mà mạng thầy có thể phát biểu khi mạng thầy đứng trước, và sẽ tập trung vào những đầu ra có khả năng cao nhất của mạng thầy khi mạng trò đứng trước. Tương tự, số hạng phạt KL trong :numref:`sec_regularized` đặt chính sách đang học lên trước, giữ cho nó tránh xa những hành động mà chính sách tham chiếu không bao giờ thực hiện.

<!--en:96ffbb83-->
Nếu họ mô hình chứa $P$, cả hai chiều đều khôi phục đúng $P$. Chúng tách biệt nhau khi mô hình *đặt sai họ*, và minh họa rõ nét nhất là khớp một phân phối Gauss đơn lẻ vào một hỗn hợp hai đỉnh. Với KL thuận, thậm chí không cần chạy thuật toán tối ưu hóa. Vì KL thuận bằng một hằng số trừ đi $\mathbb{E}_P[\log q(X)]$, điểm cực tiểu của nó chính là phân phối Gauss hợp lý cực đại khi thay phân phối thực nghiệm bằng $P$, mà hợp lý cực đại trong họ mũ làm khớp kỳ vọng của các thống kê đủ (:numref:`subsec_mdl-moment-matching`): $\mu^* = \mathbb{E}_P[X]$ và $(\sigma^*)^2 = \textrm{Var}_P(X)$, miễn là phương sai hữu hạn. KL nghịch không có nghiệm dạng đóng như vậy và có thể xuất hiện cực tiểu cục bộ riêng ở gần mỗi đỉnh.

<!--en:1fdc9c50-->
Đối với hỗn hợp hai đỉnh $P = 0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$, ta có thể dự đoán trước nghiệm khớp thuận. Kỳ vọng của nó là $0.7(-2) + 0.3(2) = -0.8$. Phương sai của nó bằng phương sai nội thành phần cộng với phương sai giữa các thành phần; với trọng số $w_1$, $w_2$ và hai kỳ vọng cách nhau $\Delta$, phần phương sai giữa các thành phần bằng $w_1 w_2 \Delta^2$, cho tổng cộng $0.36 + 0.7 \cdot 0.3 \cdot 4^2 = 3.72$. Đối với phép khớp nghịch, ta chạy bộ tối ưu không dùng đạo hàm trên $\boldsymbol{\theta} = (\mu, \log\sigma)$ từ hai điểm xuất phát, một lần tại gốc tọa độ và một lần gần đỉnh nhỏ hơn, tính mỗi phân kỳ KL bằng cầu phương số trên lưới. Với mỗi nghiệm khớp, ô mã tiếp theo báo cáo kỳ vọng, độ lệch chuẩn và cả hai giá trị phân kỳ.

<!--en:29f0588e-->
Nghiệm khớp thuận trùng khít với tính toán của ta: $\mu = -0.800$ và $\sigma = 1.929 \approx \sqrt{3.72}$. Đó là một đường hình chuông rộng phủ trùm qua cả hai đỉnh, đặt lượng xác suất đáng kể vào vùng thung lũng ở giữa nơi $P$ hầu như bằng không. Nghiệm khớp nghịch đầu tiên hội tụ tại $\mu = -1.998$, $\sigma = 0.603$: nó ôm sát thành phần trội và hầu như không để lại xác suất nào ở thành phần phụ. Giá trị KL nghịch của nó là $0.356$ nat, sát với $\log(1/0.7) \approx 0.357$, tức chi phí của việc xem thành phần chiếm $70\%$ như thể đó là toàn bộ phân phối. Khi khởi tạo gần đỉnh nhỏ hơn, bộ tối ưu lại dừng ở $\mu = +1.995$ với KL nghịch bằng $1.202$ nat, sát với $\log(1/0.3) \approx 1.204$. Như vậy xấp xỉ biến phân bắt được đỉnh nào phụ thuộc vào điểm khởi tạo của nó.

<!--en:25fee1af-->
Vì KL nghịch lấy trung bình dưới phân phối mô hình, bất kỳ đỉnh nào mà mô hình không ghé tới sẽ không bao giờ bị kiểm tra. Hàm mục tiêu chỉ nhận thấy đỉnh được chọn mang trọng số $0.7$ (hoặc $0.3$) thay vì $1$. Đó là lý do các phân phối hậu nghiệm biến phân nổi tiếng là đánh giá thấp độ bất định: ở đây nghiệm khớp nghịch có độ lệch chuẩn $0.60$, trong khi độ lệch chuẩn của phân phối đích là $1.93$.

<!--en:9a119b4c-->
Hai cột cuối làm nổi bật mức độ bất đồng gay gắt giữa hai tiêu chuẩn trên cùng một mô hình. KL thuận, tiêu chuẩn hợp lý cực đại, phạt nghiệm khớp theo đỉnh trội ở mức $5.98$ nat (gấp hơn mười lần mức $0.558$ nat của nghiệm khớp trải rộng) và phạt nghiệm khớp theo đỉnh phụ tới $14.5$ nat. Trong cả hai trường hợp, đỉnh bị bỏ rơi nằm cách kỳ vọng của mô hình hơn sáu lần độ lệch chuẩn của mô hình, nơi $\log q$ âm rất sâu (Bài tập :exref:`ex_mdl-divergences-distances-mode-dropping`c). KL nghịch xếp hạng hai nghiệm đầu theo thứ tự ngược hẳn lại, $0.356$ nat so với $1.27$: điều nó không thể dung thứ là khối lượng xác suất mà nghiệm trải rộng đặt vào thung lũng trống rỗng giữa hai đỉnh.

<!--en:c75a036a-->
Các quy tắc biên cho mật độ triệt tiêu nắm bắt trọn vẹn sự tương phản này ở giới hạn. Với KL thuận, $f(u) = u \log u$ có $f'(\infty) = \infty$, nên đặt khối lượng mô hình bằng 0 tại nơi $P$ có khối lượng dương sẽ chịu chi phí vô cùng, trong khi $f(0) = 0$ nghĩa là đặt khối lượng mô hình vào nơi $P$ bằng 0 không cộng thêm số hạng biên nào. Với KL nghịch, $f(u) = -\log u$, hai giá trị đó hoán đổi vị trí cho nhau.

<!--en:e09bb560-->
## Biến thiên toàn phần, bất đẳng thức Pinsker và xử lý dữ liệu

<!--en:0dfac395-->
Biết một phân kỳ bằng $0.4$ tự nó chưa nói lên nhiều điều cho tới khi ta hiểu con số ấy thực sự đảm bảo điều gì. Đối với biến thiên toàn phần, ý nghĩa vận hành hoàn toàn minh bạch, và bất đẳng thức Pinsker truyền phần lớn ý nghĩa đó sang cho phân kỳ KL.

<!--en:30ace03e-->
### Biến thiên toàn phần

<!--en:5a0b84ce-->
Hàm phân kỳ $\tfrac12|u - 1|$ là mục đơn giản nhất trong :numref:`tab_mdl-f-div-generators`: nó chỉ phạt khoảng cách tuyệt đối từ tỷ số mật độ tới $1$. Phân kỳ tương ứng, bằng một nửa khoảng cách $\ell_1$ giữa $p$ và $q$, còn có dạng biểu diễn tương đương thứ hai giúp con số này diễn giải được ngay lập tức. Biến thiên toàn phần là độ chênh lệch lớn nhất giữa hai xác suất mà $P$ và $Q$ gán cho bất kỳ biến cố $A$ nào:

<!--en:b10f82d3-->
Nếu $\textrm{TV}(P, Q) = 0.03$, không một biến cố nào có thể tách biệt hai phân phối quá ba điểm phần trăm. Cận trên đúng đạt được tại biến cố $A^\star = \{x : p(x) > q(x)\}$ gồm các kết cục mà $P$ ưu ái hơn $Q$. Để kiểm chứng, lấy biến cố $A$ bất kỳ. Khi đó $P(A) - Q(A) = \sum_{x \in A} (p(x) - q(x)) \leq \sum_{x \in A^\star} (p(x) - q(x))$, vì việc chuyển từ $A$ sang $A^\star$ chỉ bổ sung các số hạng không âm và loại bỏ các số hạng không dương. Do $\sum_x (p(x) - q(x)) = 0$, phần dương và phần âm của $p - q$ có tổng độ lớn bằng nhau, nên vế phải bằng $\tfrac12 \sum_x |p(x) - q(x)|$; cận tương tự cũng áp dụng cho $Q(A) - P(A)$.

<!--en:acf01501-->
Trên cặp phân phối ví dụ, $A^\star$ chỉ gồm kết cục đầu tiên, cho $\textrm{TV} = 0.6 - 0.2 = 0.4$ đúng như đã tìm thấy trước đó. :numref:`fig_mdl-tv-area` minh họa cùng cấu trúc hình học này cho hai mật độ liên tục. Biến thiên toàn phần cũng là một metric thực thụ: cả hai dạng biểu diễn đều hiển nhiên đối xứng, còn bất đẳng thức tam giác suy ra trực tiếp từ công thức $\ell_1$ (Bài tập :exref:`ex_mdl-divergences-distances-prove-that-total-variation`a).

<!--en:69f00d14-->
![Hai hàm mật độ có cùng phương sai và các miền nơi chúng bất đồng. Thùy có $p > q$ và thùy có $q > p$ có diện tích bằng nhau, và phần diện tích chung đó chính là khoảng cách biến thiên toàn phần. Biến cố đạt cận trên đúng là $A^\star = \{p > q\}$, ở đây là nửa đường thẳng bên trái giao điểm: đoán $P$ trên miền đó và đoán $Q$ ở phần còn lại là phép kiểm định đơn mẫu tối ưu.](../img/mdl-it-tv-area.svg)

<!--en:1bf64935-->
Dạng cận trên đúng mang lại cho TV một ý nghĩa thống kê cụ thể. Hãy hình dung ta trao cho bộ kiểm định một mẫu duy nhất, được rút với xác suất ngang nhau $\tfrac12$ từ $P$ hoặc từ $Q$, rồi hỏi phân phối nào đã sinh ra mẫu đó. Mọi phép kiểm định tất định đều trả lời "$P$" khi mẫu rơi vào một miền $A$ nào đó và trả lời "$Q$" trong trường hợp ngược lại, thành công với xác suất

<!--en:64ad1ff1-->
với dấu bằng đạt tại $A = A^\star$. Mọi phép kiểm định đều có dạng này ứng với một tập $A$ nào đó (phép kiểm định ngẫu nhiên hóa chỉ lấy trung bình các phép kiểm định tất định nên không thể làm tốt hơn), vì thế ngay cả bộ kiểm định tối ưu cũng chỉ vượt quá trò tung đồng xu cân bằng tối đa $\textrm{TV}/2$. Trên cặp phân phối ví dụ, phép kiểm định tối ưu trả lời "$P$" ở kết cục đầu tiên và đoán đúng $70\%$ số lần. Cả mạng phân biệt của GAN (cố phân biệt dữ liệu thật với mẫu sinh ra) lẫn bộ phát hiện văn bản do máy sinh đều là những bộ kiểm định thuộc loại này, và biến thiên toàn phần đặt ra mức trần cứng cho độ chính xác mà chúng có thể đạt được từ một mẫu đơn lẻ.

<!--en:59b67f66-->
### Bất đẳng thức Pinsker

<!--en:ea79c1e6-->
Biến thiên toàn phần chặn mọi phép kiểm định thống kê, trong khi phân kỳ KL mới là đại lượng ta thường tính toán hoặc kiểm soát được trong thực tế vì mất mát của mạng nơ-ron được xây dựng từ log xác suất. Bất đẳng thức Pinsker bắc cầu giữa hai đại lượng này: một giá trị phân kỳ KL nhỏ chứng nhận rằng không phép kiểm định nào có thể phân biệt đáng tin cậy $P$ với $Q$. Miền tin cậy chính sách trong :numref:`sec_ppo` là một ví dụ kinh điển: đảm bảo cải thiện đơn điệu được chứng minh theo biến thiên toàn phần nhưng lại được cưỡng chế thông qua một cận trên KL.

<!--en:dd4919eb-->
**Mệnh đề (bất đẳng thức Pinsker).** :cite:`Pinsker.1964,Csiszar.1967` *Với hai phân phối $P$ và $Q$ trên tập hữu hạn hoặc đếm được,*

<!--en:660dbf0f-->
**Chứng minh.** *Bước 1: hai kết cục.* Ký hiệu $\textrm{Ber}(a)$ cho đồng xu có xác suất mặt ngửa là $a$. Với $a \in [0, 1]$ và $b \in (0, 1)$, ta có $D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) = a \log\frac{a}{b} + (1-a) \log\frac{1-a}{1-b}$ và $\textrm{TV}(\textrm{Ber}(a), \textrm{Ber}(b)) = |a - b|$. Do đó ta cần chỉ ra rằng $\rho(a) = D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) - 2(a - b)^2$ không âm. Cố định $b$. Hiển nhiên $\rho(b) = 0$, đạo hàm bậc nhất $\rho'(a) = \log\frac{a}{b} - \log\frac{1-a}{1-b} - 4(a - b)$ cũng triệt tiêu tại $a = b$, và với $0 < a < 1$ đạo hàm bậc hai là

<!--en:b1a61d77-->
vì $a(1-a) \leq \tfrac{1}{4}$. Một hàm lồi có cả giá trị lẫn hệ số góc bằng 0 tại $a = b$ sẽ không âm trên toàn khoảng $(0, 1)$, và nhờ tính liên tục (với quy ước $0 \log 0 = 0$) cũng không âm tại hai đầu mút $a = 0$ và $a = 1$. Nếu $b$ bằng $0$ hoặc $1$, phân kỳ KL bằng vô cùng trừ khi $a = b$, nên bất đẳng thức hiển nhiên đúng.

<!--en:c929925d-->
*Bước 2: quy về hai kết cục.* Đặt $A^\star = \{p > q\}$, $a = P(A^\star)$ và $b = Q(A^\star)$, sao cho $\textrm{TV}(P, Q) = a - b$. Làm thô không gian bằng cách gộp mọi kết cục bên trong $A^\star$ vào một nhóm và mọi kết cục bên ngoài $A^\star$ vào nhóm còn lại chỉ có thể *làm giảm* KL. Điều đó suy ra từ bất đẳng thức tổng log: với các số không âm $v_i$ và $w_i$,

<!--en:08b6b7ed-->
vốn chính là một lần áp dụng bất đẳng thức Jensen cho hàm $t \mapsto t\log t$. Áp dụng riêng rẽ cho $A^\star$ và phần bù của nó cho ta

<!--en:a186e1e1-->
biến đổi lại sẽ thu được :eqref:`eq_mdl-pinsker`. $\blacksquare$

<!--en:2e33030b-->
Trên cặp phân phối ví dụ, bất đẳng thức Pinsker viết thành $0.4 \leq \sqrt{0.396/2} = 0.445$, và ta có thể lần theo Bước 2 bằng tay. Gộp kết cục thứ hai và thứ ba sẽ thu gọn cặp phân phối về hai đồng xu $(0.6, 0.4)$ và $(0.2, 0.8)$. Khoảng cách TV của chúng giữ nguyên ở mức $0.4$, phân kỳ KL giảm từ $0.396$ xuống $0.6 \log 3 + 0.4 \log \tfrac12 = 0.382$ nat, và Bước 1 chặn dưới con số đó bởi $2\,(0.4)^2 = 0.32$.

<!--en:9306d0fc-->
Đối với một đồng xu có độ lệch $0.6$ so với đồng xu cân bằng, KL bằng $0.6 \log 1.2 + 0.4 \log 0.8 = 0.0201$ nat, trong khi $2\,(0.1)^2 = 0.02$: với các đồng xu gần giống nhau, bất đẳng thức Pinsker gần như chặt tuyệt đối. Tuy nhiên, điểm mấu chốt là không tồn tại chiều đảo hữu ích nào. Một mô hình gán $q = 0$ cho một kết cục hiếm duy nhất sẽ có KL bằng vô cùng ngay cả khi khoảng cách TV cực nhỏ. Cận này cũng trở nên tầm thường đối với các phân phối tách biệt xa nhau, vì TV không bao giờ vượt quá $1$: hai phân phối Gauss có phương sai đơn vị cách nhau $50$ có $\textrm{TV} \approx 1$, trong khi :eqref:`eq_mdl-dd-gaussian-kl` cho giá trị KL $= 50^2/2 = 1250$ nat.

<!--en:01d859ab-->
Cận Pinsker chặt đến mức nào trên các phân phối thông thường, và liệu hằng số $\tfrac12$ có thể cải thiện được không? Để kiểm tra câu hỏi thứ nhất, ta lấy mẫu ngẫu nhiên đều $10{,}000$ cặp phân phối trên năm kết cục từ đơn hình xác suất. Để kiểm tra câu hỏi thứ hai, ta cho hai đồng xu tiến lại gần nhau tại $a = b = \tfrac12$: Bước 1 không đánh mất gì tới bậc hai tại đó, nên tỷ số $\textrm{TV}/\sqrt{\textrm{KL}/2}$ sẽ leo sát tới $1$.

<!--en:22062bea-->
Mọi điểm trên biểu đồ phân tán đều nằm bên dưới đường cong $\sqrt{\textrm{KL}/2}$. Cặp trung vị nằm gần mức $0.8$ của cận, và cặp chặt nhất trong $10{,}000$ cặp ngẫu nhiên tiến sát tới $1$ trong phạm vi vài phần trăm. Một khi $\textrm{KL} > 2$, đường cong vượt lên trên $1$ và cận trở nên tầm thường. Đối với các đồng xu gần cân bằng, tỷ số leo dần qua $0.9899$, $0.9999$ rồi $0.999999$, xác nhận rằng không thể làm chặt hằng số $\tfrac{1}{2}$ thêm nữa (Bài tập :exref:`ex_mdl-divergences-distances-sharpness-pinsker-coins-biases`c). Chứng minh ban đầu của Pinsker có hằng số yếu hơn; thừa số chặt $\tfrac{1}{2}$ thuộc về :citet:`Csiszar.1967` và, một cách độc lập, thuộc về Kullback cùng Kemperman.

<!--en:092dab87-->
### Xử lý dữ liệu

<!--en:b40cdb54-->
Liệu một bộ trích xuất đặc trưng, một bộ lượng tử hóa hay bất kỳ bước hậu xử lý nào khác có thể giúp hai phân phối dễ phân biệt hơn không? Trong chứng minh bất đẳng thức Pinsker, việc gộp các kết cục chỉ có thể làm giảm KL, và quy tắc dây chuyền trong :numref:`subsec_mdl-kl-chain-rule` cũng cho thấy điều tương tự khi loại bỏ một biến trong một cặp biến. Cùng nguyên lý ấy đúng cho mọi phân kỳ f và mọi hình thức xử lý. Một *kênh* $\kappa(y \mid x)$ là bất kỳ quy tắc tất định hay ngẫu nhiên nào biến đổi đầu vào $x$ thành đầu ra $y$. Đưa $P$ đi qua kênh tạo ra phân phối đầu ra $(P\kappa)(y) = \sum_x \kappa(y \mid x)\, p(x)$, và đưa $Q$ đi qua kênh tạo ra $Q\kappa$ hoàn toàn tương tự.

<!--en:34c174eb-->
**Mệnh đề (xử lý dữ liệu cho phân kỳ f).** *Với mọi kênh $\kappa$, hàm lồi $f$ thỏa mãn $f(1) = 0$ và $P \ll Q$ trên tập hữu hạn hoặc đếm được,*

<!--en:d748665a-->
**Chứng minh.** Vì $\sum_y \kappa(y \mid x) = 1$, ta có thể khai triển $D_f(P\|Q) = \sum_y \sum_x \kappa(y \mid x)\, q(x)\, f\big(p(x)/q(x)\big)$. Cố định một đầu ra $y$ có $(Q\kappa)(y) > 0$. Các trọng số đã chuẩn hóa $\kappa(y \mid x)\, q(x) / (Q\kappa)(y)$ có tổng theo $x$ bằng 1, và trung bình có trọng số của các tỷ số mật độ $p(x)/q(x)$ theo bộ trọng số này bằng $(P\kappa)(y)/(Q\kappa)(y)$. Do đó, áp dụng bất đẳng thức Jensen cho tổng bên trong sẽ chặn dưới nó bởi $(Q\kappa)(y)\, f\big((P\kappa)(y)/(Q\kappa)(y)\big)$, chính là số hạng thứ $y$ của $D_f(P\kappa\|Q\kappa)$. Bất kỳ đầu ra $y$ nào có $(Q\kappa)(y) = 0$ buộc phải có $\kappa(y \mid x) = 0$ tại mọi nơi $q(x) > 0$, kéo theo $(P\kappa)(y) = 0$ và không đóng góp gì vào cả hai vế. Lấy tổng theo $y$ hoàn tất chứng minh. $\blacksquare$

<!--en:05a11642-->
Dù chọn hàm phân kỳ nào, việc xử lý dữ liệu không bao giờ làm hai phân phối dễ phân biệt hơn. Trong học sâu, bất đẳng thức này thường được đọc theo chiều ngược lại: phân kỳ đo trên các đặc trưng học được, đầu ra đã lượng tử hóa hay bất kỳ bản tóm lược dữ liệu nào khác luôn là cận dưới của phân kỳ giữa các đầu vào thô. Phép gộp kết cục trong chứng minh Pinsker đơn giản là kênh tất định $x \mapsto \mathbf{1}(x \in A^\star)$. Trên cặp phân phối ví dụ, kênh này làm giảm KL từ $0.396$ xuống $0.382$ và giảm $\chi^2$ từ $1.013$ xuống $0.16/0.2 + 0.16/0.8 = 1$. Trường hợp riêng KL cũng chính là động cơ đứng sau bất đẳng thức xử lý dữ liệu cho thông tin tương hỗ trong :numref:`subsec_mdl-dpi`.

<!--en:32d6d2da-->
Một phép biến đổi khả nghịch đóng vai trò kênh theo cả hai chiều, ép dấu bằng xảy ra trong :eqref:`eq_mdl-f-div-dpi`: mọi phân kỳ f đều bất biến khi đánh lại nhãn kết cục hoặc co giãn các trục tọa độ. Ngược lại, hai hàng cuối của :numref:`tab_mdl-point-mass-table` thực sự thay đổi khi ta co giãn trục tọa độ. Đổi lấy độ nhạy hình học theo khoảng cách $d$, các khoảng cách đó phải từ bỏ tính bất biến theo thang đo.

<!--en:a8ffb947-->
## Liên hợp Fenchel và cận critic

<!--en:5fc56f42-->
Giả sử ta có một mạng sinh tạo ra các mẫu từ phân phối $Q$, bên cạnh một tập dữ liệu gồm các mẫu từ phân phối thực $P$. Không tập mẫu nào trong hai tập này cho ta quyền truy cập trực tiếp vào tỷ số mật độ $p(x)/q(x)$ mà :eqref:`eq_mdl-f-div-def` đòi hỏi. Liệu ta vẫn có thể ước lượng $D_f$ chỉ từ các mẫu dữ liệu không? Hóa ra ta có thể chặn dưới bất kỳ phân kỳ f nào chỉ bằng các kỳ vọng dưới $P$ và $Q$, và cận dưới ấy biến mọi phân kỳ thành một hàm mục tiêu huấn luyện đối kháng.

<!--en:2be8bfb9-->
### Thiết lập cận

<!--en:a3980efa-->
Công cụ chủ chốt là liên hợp lồi từ :numref:`subsec_mdl-convex-conjugate`. Đối với hàm lồi $f$, hàm liên hợp của nó được định nghĩa là

<!--en:fbcd0ec7-->
sao cho $-f^*(t)$ là tung độ gốc của tiếp tuyến với đồ thị $f$ có hệ số góc $t$ (:numref:`fig_mdl-f-gan-tangent-bound`). Với $f(u) = u \log u$, cận trên đúng đạt được tại nơi $\log u + 1 = t$, cho $f^*(t) = e^{t-1}$. Vì một hàm lồi luôn nằm phía trên mọi tiếp tuyến của nó, ta thu được bất đẳng thức Fenchel–Young:

<!--en:feb71d18-->
với dấu bằng xảy ra bất cứ khi nào $t$ khớp với hệ số góc của $f$ tại $u$, tức $t = f'(u)$.

<!--en:44641f2d-->
![Một hàm phân kỳ lồi, ở đây là $f(u)=u\log u$, là bao trên của họ các tiếp tuyến của nó. Tiếp tuyến có hệ số góc $t$ cắt trục tung tại $-f^*(t)$, ở đây là $-e^{t-1}$. Giữ lại một tiếp tuyến đơn lẻ cho cận dưới Fenchel–Young, còn lấy cận trên đúng theo mọi hệ số góc sẽ khôi phục lại $f(u)$. Áp dụng bất đẳng thức này tại từng điểm cho tỷ số mật độ sẽ dẫn tới cận critic.](../img/mdl-it-f-gan-tangent-bound.svg)

<!--en:12dea593-->
Bây giờ hãy áp dụng :eqref:`eq_mdl-fenchel-young` *tại từng điểm bên trong biểu thức phân kỳ*, cho phép hệ số góc thay đổi theo $x$. Cụ thể, chọn một hàm $T(x)$ bất kỳ gọi là hàm **critic**, rồi thay $u = p(x)/q(x)$ và $t = T(x)$.

<!--en:432775c7-->
**Mệnh đề (cận critic).** *Giả sử $f$ lồi và khả vi với $f(1) = 0$, $P \ll Q$, và $T$ là bất kỳ hàm critic nào thỏa mãn $\mathbb{E}_P|T| < \infty$ cùng $\mathbb{E}_Q|f^*(T)| < \infty$. Khi đó*

<!--en:f2057d1b-->
*Hơn nữa, cận trên đúng của vế phải trên mọi hàm critic đúng bằng $D_f(P\|Q)$, và đạt được tại $T^\star(x) = f'\big(p(x)/q(x)\big)$ ở mọi nơi $T^\star$ hữu hạn* :cite:`Nguyen.Wainwright.Jordan.2010,Nowozin.Cseke.Tomioka.2016`.

<!--en:95e83cc5-->
**Chứng minh.** Nhân hai vế của :eqref:`eq_mdl-fenchel-young` tại $u = p(x)/q(x)$ và $t = T(x)$ với $q(x) \geq 0$:

<!--en:275c6a9f-->
Lấy tổng (hoặc tích phân) theo $x$ sẽ thu được :eqref:`eq_mdl-f-gan-bound`. Vì bất đẳng thức Fenchel–Young đạt dấu bằng tại $t = f'(u)$, việc chọn $T^\star(x) = f'(p(x)/q(x))$ biến bất đẳng thức thành đẳng thức tại mọi $x$, và do đó đạt dấu bằng cả khi lấy kỳ vọng. $\blacksquare$

<!--en:7684a090-->
Cả hai số hạng ở vế phải của :eqref:`eq_mdl-f-gan-bound` đều chỉ là những kỳ vọng đơn giản, của $T$ trên dữ liệu thật và của $f^*(T)$ trên các mẫu sinh ra, hoàn toàn không cần mật độ tường minh. Nhờ vậy ta có thể tham số hóa $T$ bằng một mạng nơ-ron và huấn luyện nó trên các minibatch để cực đại hóa cận dưới này. Với phân kỳ KL, cận có dạng $D_{\textrm{KL}}(P\|Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[e^{T - 1}]$ với mọi critic $T$. Mô hình **f-GAN** của :citet:`Nowozin.Cseke.Tomioka.2016` (cũng là nguồn gốc tên gọi cận f-GAN của :eqref:`eq_mdl-f-gan-bound`) biến dạng biến phân này thành trò chơi hai người: mạng critic cực đại hóa cận để bám sát phân kỳ, trong khi mạng sinh tạo ra $Q$ cực tiểu hóa cận đó. :numref:`sec_gan_objectives` lập trình và huấn luyện những cặp mạng như vậy.

<!--en:0bcb2e8f-->
### Mô hình GAN nguyên bản

<!--en:b0362136-->
Mô hình GAN nguyên bản của :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` xuất hiện trực tiếp từ khuôn khổ này khi ta chọn $f(u) = u\log u - (u+1)\log(u+1)$. Liên hợp lồi của nó là $f^*(t) = -\log(1 - e^t)$ với $t < 0$. Nếu viết critic dưới dạng logarit của một mạng phân biệt $D(x) \in (0, 1)$, tức đặt $T = \log D$, cận critic trở thành trò chơi entropy chéo nhị phân quen thuộc:

<!--en:1812c35f-->
Hàm critic tối ưu $T^\star = f'(p/q) = \log\big(p/(p+q)\big)$ tương ứng với mạng phân biệt tối ưu Bayes $D^\star = p/(p + q)$. So sánh với hàm phân kỳ Jensen–Shannon $f_{\textrm{JS}}$ trong :numref:`tab_mdl-f-div-generators`, ta thấy $f(u) = 2 f_{\textrm{JS}}(u) - (u - 1)\log 2 - \log 4$: gấp đôi hàm Jensen–Shannon cộng thêm một số hạng tuyến tính theo $u - 1$ (không làm thay đổi phân kỳ) và hằng số $f(1) = -\log 4$ (chỉ làm dịch giá trị). Do đó tại $D^\star$, trò chơi cực tiểu–cực đại đạt giá trị $2\,\textrm{JS}(P, Q) - \log 4$, trên cặp phân phối ví dụ của ta bằng $2(0.0911) - 1.386 = -1.204$.

<!--en:a7be20cc-->
### Những giới hạn của cận

<!--en:70bec6aa-->
Trong thực tế, cận critic vấp phải hai hạn chế, và ta có thể đo trực tiếp hạn chế thứ nhất. Vì cận chỉ chặt tại $T^\star$, một critic chưa được huấn luyện đủ sẽ báo cáo giá trị thấp hơn phân kỳ thực. Hãy quan sát cách một critic thu hẹp khoảng cách đó trong quá trình huấn luyện.

<!--en:5211c233-->
Trên cặp phân phối rời rạc ví dụ, các kỳ vọng chỉ là tổng hữu hạn và một critic đơn giản là vector gồm ba con số, mỗi số ứng với một kết cục. Xét phân kỳ $\chi^2$ với $f(u) = (u-1)^2$, hàm liên hợp $f^*(t) = t + t^2/4$ và critic tối ưu $T^\star = 2(p/q - 1)$. (Ở đây liên hợp lấy cận trên đúng trên toàn bộ số thực $u$; Bài tập :exref:`ex_mdl-divergences-distances-derive-convex-conjugate`a thiết lập công thức này và kiểm chứng rằng không có gì bị mất tại $T^\star$.) Xuất phát từ $T = 0$, nơi cận bằng $0$, ta chạy leo đồi gradient với cỡ bước bằng $1$ trên cận dưới, có đạo hàm theo $T(x)$ là $p(x) - q(x)\,\big(1 + T(x)/2\big)$. Theo mệnh đề, quá trình leo đồi phải tăng dần từ bên dưới lên tới $\chi^2(P\|Q) = 1.0133$. Để kiểm tra đối chứng, dòng cuối cùng còn tính giá trị cho một critic quá tự tin $2T^\star$, vốn chỉ đúng hướng nhưng vọt lố gấp đôi.

<!--en:c1300424-->
Sau năm bước, critic chứng nhận được $0.70$ trên $1.01$ (khoảng $70\%$ phân kỳ thực); sau mười bước nó đạt $90\%$, và sau hai mươi bước đạt $99\%$. Không có thời điểm nào cận vượt quá giá trị thực. Ngay cả critic quá tự tin $2T^\star$ cũng chỉ báo cáo giá trị 0, chẳng khá hơn một critic chưa huấn luyện. Với kỳ vọng chính xác, mọi ước lượng phân kỳ đối kháng đều là ước lượng thấp hơn giá trị thực, và bản thân con số báo cáo không bao giờ tiết lộ phần còn thiếu lớn bao nhiêu. Khi thay kỳ vọng bằng trung bình mẫu hữu hạn, đại lượng này chỉ còn là cận dưới hợp lệ (theo kỳ vọng) trên các mẫu mới chưa từng dùng để huấn luyện critic.

<!--en:1edf7ce9-->
Quy tắc cập nhật gradient cũng cho thấy phần phân kỳ bị thiếu ẩn ở đâu. Vì $T(x)$ dịch chuyển với tốc độ tỷ lệ thuận với $q(x)$, critic học chậm nhất tại những nơi mẫu của mô hình hiếm nhất. Trên cặp phân phối ví dụ, đó chính là kết cục đầu tiên, nơi tỷ số mật độ lớn nhất và chứa phần lớn giá trị phân kỳ (Bài tập :exref:`ex_mdl-divergences-distances-derive-convex-conjugate`b).

<!--en:bf99148e-->
Hạn chế thứ hai đưa chúng ta quay lại miền giá rời nhau, lần này nhìn từ góc độ của critic. Nếu mở rộng hình thức $T^\star = f'(p/q)$ ra ngoài giả thiết $P \ll Q$, tỷ số mật độ bằng $\infty$ trên miền giá dữ liệu và bằng $0$ trên miền giá mô hình, nên $T^\star$ nhận giá trị hằng $f'(\infty)$ ở miền thứ nhất và giá trị hằng $f'(0)$ ở miền thứ hai. Vì mạng sinh cập nhật tham số dựa trên gradient của critic tính tại chính các mẫu do nó sinh ra, một critic hằng cục bộ tại đó sẽ cung cấp gradient bằng 0. Mạng sinh không nhận được bất kỳ tín hiệu nào chỉ dẫn hướng cần dịch chuyển.

<!--en:9880b201-->
Cả hai hạn chế đều bắt nguồn từ cùng một gốc rễ: tỷ số mật độ $p/q$. Các mẫu hữu hạn không bao giờ trao trực tiếp $p/q$ cho ta, và bất cứ khi nào hai miền giá tách rời nhau, tỷ số này sụp về $0$ hoặc $\infty$, xóa sạch mọi dấu vết về khoảng cách thực tế giữa hai phân phối. Trong :numref:`sec_mdl-test-functions-transport`, chúng ta chuyển sang các phép so sánh hoàn toàn không dựa vào tỷ số mật độ.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:84115fb8-->
Phân kỳ KL là một thành viên của một họ rộng: phân kỳ f lấy trung bình một hàm lồi của tỷ số mật độ $p/q$ dưới phân phối $Q$. Bất đẳng thức Jensen đảm bảo tính không âm cho mọi thành viên, tất cả các thành viên trơn đều thống nhất với nhau sai khác độ cong $f''(1)$ khi $P$ và $Q$ nằm gần nhau, và không bước hậu xử lý dữ liệu nào có thể làm tăng bất kỳ phân kỳ f nào. Chọn chiều của KL là một quyết định mô hình hóa: KL thuận (hợp lý cực đại) trải rộng để che phủ mọi đỉnh, trong khi KL nghịch (suy luận biến phân) có thể bám chặt vào một đỉnh duy nhất. Về mặt vận hành, phép kiểm định đơn mẫu tốt nhất để phân biệt $P$ với $Q$ thành công với xác suất $\tfrac12(1 + \textrm{TV})$, và bất đẳng thức Pinsker chặn TV bởi $\sqrt{D_{\textrm{KL}}/2}$. Sử dụng liên hợp lồi, bất kỳ hàm critic nào cũng chặn dưới được $D_f$ chỉ thông qua các kỳ vọng trên $P$ và $Q$, và đó là cách huấn luyện đối kháng ước lượng phân kỳ từ mẫu dữ liệu. Dẫu vậy, mọi thành viên trong họ đều mang chung điểm mù của tỷ số mật độ: trên các miền giá rời nhau, $D_f$ đóng băng tại hằng số $f(0) + f'(\infty)$, bất kể hai miền giá nằm gần hay xa nhau đến đâu.

<!--en:2294243a-->
## Bài tập

<!--en:27ef4aef-->
1. **Hàm phân kỳ và thứ tự đối số.** Mỗi hàng của :numref:`tab_mdl-f-div-generators` là một lựa chọn hàm $f$ trong khuôn mẫu :eqref:`eq_mdl-f-div-def`.
    1. Với hàm phân kỳ $f$, đặt $f^\diamond(u) = u\, f(1/u)$. Hãy chỉ ra rằng $f^\diamond$ lồi với $f^\diamond(1) = 0$ và $D_f(Q\|P) = D_{f^\diamond}(P\|Q)$. Hãy tính $f^\diamond$ cho hàm KL $u \log u$ và hàm $\chi^2$ là $(u - 1)^2$, rồi viết phân kỳ do hàm thứ hai định nghĩa dưới dạng tổng theo $x$.
    1. Cộng thêm $c\,(u - 1)$ vào $f$ không làm thay đổi phân kỳ. Hãy chỉ ra rằng $D_f$ đối xứng bất cứ khi nào $f^\diamond(u) = f(u) + c\,(u - 1)$ với hằng số $c$ nào đó. Hãy kiểm tra điều kiện này cho các hàng được đánh dấu đối xứng trong :numref:`tab_mdl-f-div-generators`, đồng thời chứng minh $D_{f_\alpha}(Q\|P) = D_{f_{1-\alpha}}(P\|Q)$ cho hàm :eqref:`eq_mdl-alpha-generator`. Hãy dùng đồng nhất thức này để xác nhận mục tương ứng của hàng phân kỳ $\alpha$ trong cột "Đối xứng?".
    1. Hãy khai triển :eqref:`eq_mdl-js-def` theo tỷ số $u = p/q$ và khôi phục hàm Jensen–Shannon trong :numref:`tab_mdl-f-div-generators`.
    1. *Phân kỳ Rényi.* Với $\alpha > 0$, $\alpha \neq 1$, định nghĩa $D_\alpha(P\|Q) = \frac{1}{\alpha - 1} \log \sum_x p(x)^\alpha\,
       q(x)^{1-\alpha}$ :cite:`Renyi.1961`. Hãy chỉ ra rằng $\sum_x p^\alpha q^{1-\alpha} = 1 + \alpha(\alpha - 1)\,
       D_{f_\alpha}(P\|Q)$ và $D_\alpha$ là hàm đồng biến theo $D_{f_\alpha}$. Từ đó suy ra $D_\alpha \geq 0$ và $D_\alpha$ thỏa mãn bất đẳng thức xử lý dữ liệu :eqref:`eq_mdl-f-div-dpi`. Hãy tìm $\lim_{\alpha \to 0} D_\alpha(P\|Q)$ và giải thích vì sao giới hạn này bằng $0$ bất cứ khi nào $p$ và $q$ cùng dương trên một tập kết cục. Vì sao họ Rényi do đó *không* tiến tới KL nghịch khi $\alpha \to 0$, trong khi $D_{f_\alpha}$ lại tiến tới được?
   :exlabel:`ex_mdl-divergences-distances-recover-kl-reverse-kl`

<!--en:92bd821f-->
1. **Các metric trong họ phân kỳ.** Cột cuối của :numref:`tab_mdl-f-div-generators` ghi lại những phân kỳ nào là metric.
    1. Hãy chứng minh bất đẳng thức tam giác cho TV từ dạng nửa chuẩn $\ell_1$ của nó.
    1. Hãy chỉ ra rằng khoảng cách Hellinger $d_{\mathrm{H}} = \sqrt{d_{\mathrm{H}}^2}$ là khoảng cách Euclid giữa hai vector $\big(\sqrt{p(x)}\big)_x$ và $\big(\sqrt{q(x)}\big)_x$, từ đó suy ra $d_{\mathrm{H}}$ là một metric. Hãy tìm ba phân phối trên hai kết cục sao cho cả $d_{\mathrm{H}}^2$ lẫn JS đều vi phạm bất đẳng thức tam giác.
   :exlabel:`ex_mdl-divergences-distances-prove-that-total-variation`

<!--en:495d33d7-->
1. **Chi phí của việc đánh rơi một đỉnh.** Một mô hình $Q$ bỏ sót một phần phân phối dữ liệu $P$.
    1. Cho $P = (1 - w)\, Q + w R$ với $0 < w < 1$, trong đó $R$ là phân phối trên một tập mà $Q$ gán xác suất bằng 0. Hãy tính $D_{\textrm{KL}}(P\|Q)$, $D_{\textrm{KL}}(Q\|P)$, $\textrm{TV}(P, Q)$ và $d_{\mathrm{H}}^2(P, Q)$ theo hàm của $w$. Chiều nào của KL phạt phần khối lượng xác suất bị bỏ sót? Các phân kỳ hữu hạn cư xử thế nào khi $w \to 0$?
    1. Bây giờ xét $P = w_1 \mathcal{N}(m_1, s^2) + w_2 \mathcal{N}(m_2, s^2)$ với độ tách biệt $\Delta = |m_2 - m_1|$, và mô hình $Q = \mathcal{N}(m_1, s^2)$ chỉ giữ lại thành phần thứ nhất. Hãy chỉ ra rằng $D_{\textrm{KL}}(Q\|P) \leq \log(1/w_1)$ với mọi $\Delta$, dấu bằng đạt được ở giới hạn $\Delta \to \infty$, và liên hệ giới hạn đó với câu (a). Hãy dùng cận này để giải thích hai giá trị KL nghịch $0.356$ và $1.202$ nat mà thí nghiệm khớp phân phối Gauss vào hỗn hợp đã in ra.
    1. Giả sử hai thành phần tách biệt xa nhau, sao cho hầu như mọi $x$ chỉ có mật độ đáng kể dưới tối đa một thành phần. Hãy chỉ ra rằng $D_{\textrm{KL}}(P\|Q) \approx w_2 \Delta^2 / (2 s^2)
       + w_1 \log w_1 + w_2 \log w_2$. Hãy tính giá trị xấp xỉ này cho hỗn hợp trong thí nghiệm đó và kiểm tra lại bằng `kl(log_p(x), log_q(x, [-2.0, np.log(0.6)]), x)`. Thí nghiệm in ra hai giá trị ở cột KL thuận để đối chiếu: $5.981$ nat tại nghiệm khớp KL nghịch có tham số $(-1.998, 0.603)$ chưa thật sự trùng với $(-2, 0.6)$, và $0.558$ nat tại nghiệm khớp KL thuận.
   :exlabel:`ex_mdl-divergences-distances-mode-dropping`

<!--en:32ff2231-->
1. **Chế độ bậc hai cục bộ.** Mệnh đề :eqref:`eq_mdl-f-div-local` chặn độ sai lệch giữa $D_f$ và $\tfrac12 f''(1)\, \chi^2$.
    1. Bài tập :exref:`ex_mdl-information-theory-gaussian-kl`b của :numref:`sec_mdl-information_theory` tìm bậc đầu tiên mà tại đó hai chiều của phân kỳ KL giữa hai phân phối Gauss bắt đầu khác nhau. Tính chất nào của hàm KL thuận và hàm KL nghịch giải thích bậc sai khác đó? Hãy khai triển Taylor trong chứng minh thêm một bậc nữa và chỉ ra rằng tỷ số mà thí nghiệm bậc hai cục bộ in ra có dạng $1 + c\, t\, f'''(1)/f''(1) + O(t^2)$ với $c = \mathbb{E}_Q[(u - 1)^3] / \big(3 \chi^2(P\|Q)\big)$, xấp xỉ $0.49$ trên cặp phân phối ví dụ. Hãy tính $f'''(1)/f''(1)$ cho bốn hàm đó. Vì sao độ hụt của KL nghịch tại $t = 0.01$ gấp đôi độ hụt của KL thuận, và vì sao bình phương Hellinger cùng JS lại in ra cùng một giá trị tại đó?
    1. Hàm biến thiên toàn phần $\tfrac{1}{2}|u - 1|$ không có đạo hàm bậc hai tại $1$. Đặt $P_t = Q + t\,(P - Q)$ với $t \in (0, 1]$. Hai đại lượng $\textrm{TV}(P_t, Q)$ và $\chi^2(P_t\|Q)$ co giãn theo $t$ như thế nào? Từ đó hãy giải thích vì sao bất đẳng thức Pinsker :eqref:`eq_mdl-pinsker` chặn TV bằng căn bậc hai của KL chứ không phải bằng một bội số tuyến tính của KL.
    1. Giả sử $P$ và $Q$ là hai đồng xu có xác suất mặt ngửa lần lượt là $b$ và $b + \delta$. Hãy dùng mệnh đề để chỉ ra rằng $D_{\textrm{KL}}(P\|Q) = \delta^2 / \big(2 b (1 - b)\big) + O(\delta^3)$. Bài tập :exref:`ex_mdl-information-theory-two-part-coin`a của :numref:`sec_mdl-coding-compression` cũng thu được cùng khai triển ấy trực tiếp từ phân kỳ KL Bernoulli. Thừa số $1/\big(b(1-b)\big)$ chính là thông tin Fisher của đồng xu (:numref:`sec_mdl-maximum_likelihood`). Hãy tìm giới hạn của $\textrm{TV}/\sqrt{D_{\textrm{KL}}/2}$ khi $\delta \to 0$ và các giá trị của $b$ để bất đẳng thức Pinsker chặt ở giới hạn này. Thí nghiệm đồng xu ngay sau bất đẳng thức Pinsker lấy $b = \tfrac{1}{2}$ và in ra tỷ số $0.999999$ tại $\delta = 10^{-3}$. Vì sao tỷ số này tiến về $1$ với tốc độ $\delta^2$ chứ không phải $\delta$?
   :exlabel:`ex_mdl-divergences-distances-sharpness-pinsker-coins-biases`

<!--en:16f7f244-->
1. **Các cận Hellinger và kiểm định.** ● Bất đẳng thức Pinsker trở nên tầm thường một khi $D_{\textrm{KL}} > 2$. Đặt $\textrm{BC}(P, Q) = \sum_x \sqrt{p(x) q(x)} = 1 - \tfrac{1}{2} d_{\mathrm{H}}^2(P, Q)$ là hệ số Bhattacharyya.
    1. Hãy chứng minh $\tfrac{1}{2} d_{\mathrm{H}}^2(P, Q) \leq \textrm{TV}(P, Q)$, sử dụng hằng đẳng thức $|p - q| = |\sqrt{p} - \sqrt{q}|\,(\sqrt{p} + \sqrt{q})$.
    1. Hãy chứng minh $\textrm{TV}(P, Q) \leq d_{\mathrm{H}}(P, Q) \sqrt{1 - \tfrac{1}{4} d_{\mathrm{H}}^2(P, Q)}$ bằng bất đẳng thức Cauchy–Schwarz trong :numref:`sec_mdl-geometry-linear-algebraic-ops`, rồi viết lại cận đó thành $\textrm{TV}^2 \leq 1 - \textrm{BC}^2$.
    1. Hãy dùng bất đẳng thức Jensen để chỉ ra rằng $\textrm{BC}(P, Q) \geq e^{-D_{\textrm{KL}}(P\|Q)/2}$, từ đó suy ra bất đẳng thức Bretagnolle–Huber $\textrm{TV}(P, Q) \leq \sqrt{1 - e^{-D_{\textrm{KL}}(P\|Q)}}$ :cite:`Bretagnolle.Huber.1978,Canonne.2022`. Với những giá trị nào của $D_{\textrm{KL}}$ thì cận này chặt hơn :eqref:`eq_mdl-pinsker`?
    1. Một phép kiểm định quan sát $n$ mẫu độc lập, tất cả đều từ $P$ hoặc tất cả đều từ $Q$, mỗi trường hợp có xác suất $\tfrac{1}{2}$. Hãy dùng câu (c) và tính cộng tính của KL trên các mẫu độc lập từ :numref:`subsec_mdl-kl-chain-rule` để chỉ ra rằng mọi phép kiểm định đều mắc sai lầm với xác suất ít nhất $\tfrac{1}{4} e^{-n D_{\textrm{KL}}(P\|Q)}$. Để xác suất sai lầm không vượt quá $\eta$ thì cần tối thiểu bao nhiêu mẫu? Vì sao bất đẳng thức Pinsker không thể cho một cận thuộc dạng này?
   :exlabel:`ex_mdl-divergences-distances-hellinger-bretagnolle-huber`

<!--en:984b47c7-->
1. **Hàm liên hợp và critic.** Cận critic :eqref:`eq_mdl-f-gan-bound` cần hàm liên hợp $f^*$ của hàm phân kỳ.
    1. Hãy thiết lập hàm liên hợp $f^*(t) = t + t^2/4$ của hàm $\chi^2$ là $f(u) = (u - 1)^2$ khi lấy cận trên đúng trên $u \in \mathbb{R}$, cùng critic tối ưu $T^\star = 2(p/q - 1)$. Hãy tính lại trên miền xác định $u \in (0, \infty)$ của hàm phân kỳ và chỉ ra rằng cận trên đúng bằng $t + t^2/4$ khi $t \geq -2$ và bằng $-1$ khi $t \leq -2$.
    1. Sử dụng liên hợp trên $\mathbb{R}$, hãy chỉ ra rằng với mọi critic $T$, khoảng chênh lệch giữa $\chi^2(P\|Q)$ và cận dưới đúng bằng $\tfrac{1}{4} \mathbb{E}_Q\big[(T - T^\star)^2\big]$. Từ đó suy ra một critic bị nhân tỷ lệ $T = c\,T^\star$ sẽ chứng nhận giá trị $\chi^2(P\|Q)\,(2c - c^2)$, giải thích con số mà thí nghiệm in ra cho $2T^\star$. Hãy chỉ ra rằng mỗi bước leo đồi trong thí nghiệm nhân $T(x) - T^\star(x)$ với $1 - q(x)/2$. Kết cục nào trong cặp phân phối ví dụ chiếm phần lớn độ chênh lệch sau mười bước, và vì sao? Quá trình leo đồi hội tụ với những cỡ bước nào?
    1. Hãy tính hàm liên hợp của hàm biến thiên toàn phần $f(u) = \tfrac{1}{2}|u - 1|$ trên miền $u \in (0, \infty)$. Hãy chỉ ra rằng chỉ cần xét các critic nhận giá trị trong $[-\tfrac{1}{2}, \tfrac{1}{2}]$ là đủ để cực đại hóa cận dưới, từ đó kết luận $\textrm{TV}(P, Q) = \sup_g \big(\mathbb{E}_P[g] - \mathbb{E}_Q[g]\big)$ trên mọi hàm $g$ thỏa mãn $|g| \leq \tfrac{1}{2}$, một cận trên đúng thuộc dạng mà :numref:`sec_mdl-ipm-mmd` nghiên cứu. Hàm $g$ nào đạt được cận trên đúng này?
   :exlabel:`ex_mdl-divergences-distances-derive-convex-conjugate`

<!--en:4d617747-->
[Thảo luận](https://d2l.discourse.group/t/36835)

<!--en:6ca3bb72-->
Phân kỳ f và đối ngẫu biến phân<br>**tỷ số mật độ · KL thuận và KL nghịch · biến thiên toàn phần · bất đẳng thức Pinsker · đối ngẫu Fenchel · f-GAN**

<!--en:de78093a-->
::: {.slide title="Vì sao miền giá rời nhau làm tê liệt mất mát tỷ số mật độ"}

<!--en:874e7af4-->
[Động lực: phép chẩn đoán khối lượng điểm]{.kicker}

<!--en:66714233-->
So sánh hai khối lượng điểm $P = \delta_0$ và $Q = \delta_d$ cách nhau khoảng cách $d > 0$:

<!--en:1ff9c940-->
- **Các phân kỳ $f$ bị đóng băng ($u = p/q$):** Với mọi $d > 0$, $D_{\textrm{KL}} = \infty$, $\textrm{JS} = \log 2 \approx 0.693$ và $\textrm{TV} = 1.000$, cung cấp **gradient bằng 0** nên không thể kéo $Q$ về phía $P$.

<!--en:156175fd-->
- **Các metric nhận biết hình học:** RBF $\textrm{MMD}^2 = 2(1 - e^{-d^2/(2\ell^2)})$ cung cấp gradient cục bộ, còn khoảng cách Wasserstein $W_1(\delta_0, \delta_d) = |d|$ cung cấp gradient đơn vị $\pm 1$ ở mọi khoảng cách.

<!--en:1afc5b3a-->
::: {.slide title="Kiểm tra phép chẩn đoán khối lượng điểm bằng mã lệnh"}

<!--en:def310aa-->
[Năm phép so sánh trên các điểm rời nhau]{.kicker}

<!--en:674cc3ca-->
Biểu diễn $\delta_0$ và $\delta_d$ thành các vector xác suất $(1, 0)$ và $(0, 1)$ trên hai điểm $\{0, d\}$ sẽ tái tạo trực tiếp bảng kết quả:

<!--en:11386146-->
- Mục này nghiên cứu họ phân kỳ dựa trên tỷ số mật độ (**phân kỳ $f$**) nhằm trả lời ba câu hỏi: (1) KL thuận và KL nghịch khác nhau ra sao trên mô hình đặt sai họ, (2) biến thiên toàn phần và bất đẳng thức Pinsker đảm bảo điều gì cho các bộ phát hiện thống kê, và (3) đối ngẫu lồi ước lượng bất kỳ $D_f$ nào từ mẫu dữ liệu thông qua mạng critic bằng cách nào.

<!--en:c537fa59-->
::: {.slide title="Phân kỳ so với metric xác suất thực thụ"}

<!--en:ae07c4b9-->
[Nền tảng toán học]{.kicker}

<!--en:5a717e83-->
- **Tiên đề phân kỳ:** $D(P, Q) \ge 0$ và $D(P, Q) = 0 \iff P = Q$.

<!--en:63dc5846-->
- **Tiên đề metric thực thụ:** Đòi hỏi thêm tính đối xứng $D(P, Q) = D(Q, P)$ và bất đẳng thức tam giác $D(P, R) \le D(P, Q) + D(Q, R)$ (thỏa mãn bởi TV, $d_{\mathrm{H}}$, $\sqrt{\textrm{JS}}$, MMD, $W_1, W_2$).

<!--en:6b2741b1-->
- **Vì sao KL không phải metric:** Bất đối xứng ($0.318 \neq 0.807$ trên $\mathcal{N}(0,1)$ so với $\mathcal{N}(0,4)$) và cư xử như một khoảng cách *bình phương* $\tfrac12(\mu_1 - \mu_2)^2$, vi phạm bất đẳng thức tam giác ($2 > \tfrac12 + \tfrac12$).

<!--en:52cdf097-->
::: {.slide title="Khuôn mẫu phân kỳ f và tính không âm"}

<!--en:ff368488-->
[Thống nhất các phân kỳ tỷ số mật độ]{.kicker}

<!--en:de2eafc9-->
Viết lại phân kỳ KL thành $\mathbb{E}_{x \sim Q}[u(x)\log u(x)]$ với tỷ số mật độ $u(x) = p(x)/q(x)$ làm lộ diện khuôn mẫu tổng quát: thay $u \log u$ bằng bất kỳ hàm lồi $f : (0, \infty) \to \mathbb{R}$ nào thỏa mãn $f(1) = 0$ (giả sử $P \ll Q$):

<!--en:64cc3cae-->
- **Chứng minh tính không âm trong một dòng (bất đẳng thức Jensen):** Vì tỷ số mật độ có trung bình bằng $1$ dưới $Q$ ($\mathbb{E}_Q[u] = \sum_x q(x)\frac{p(x)}{q(x)} = \sum_x p(x) = 1$), tính lồi của $f$ lập tức suy ra:
  $$D_f(P \| Q) = \mathbb{E}_Q[f(u)] \ge f(\mathbb{E}_Q[u]) = f(1) = 0$$

<!--en:85d021bd-->
- **Tính dương ngặt và bất biến affine:** Nếu $f$ lồi ngặt tại $u = 1$ ($f(u) > c(u-1)$ với mọi $u \neq 1$), thì $D_f(P \| Q) = 0 \iff u(x) = 1$ tại mọi nơi ($P = Q$). Hơn nữa, cộng thêm $c(u - 1)$ vào $f(u)$ không làm thay đổi phân kỳ vì $\mathbb{E}_Q[c(u - 1)] = 0$.

<!--en:21402485-->
::: {.slide title="Các hàm phân kỳ thường gặp và tính chất"}

<!--en:27cec8d8-->
[Danh mục phân kỳ f]{.kicker}

<!--en:83882999-->
- **Các hàm sinh bất đối xứng:** KL thuận ($u\log u$, $f''(1)=1$), KL nghịch ($-\log u$, $f''(1)=1$) và Pearson $\chi^2$ ($(u-1)^2$, $f''(1)=2$).

<!--en:359a5925-->
- **Các hàm sinh đối xứng và metric:** Bình phương Hellinger ($(\sqrt{u}-1)^2$, $f''(1)=1/2$), Jensen–Shannon ($f''(1)=1/4$, $\sqrt{\textrm{JS}} \le \sqrt{\log 2}$) và biến thiên toàn phần ($\tfrac12|u-1|$, góc chữ V tại $u=1$).

<!--en:3f9b0b7f-->
::: {.slide title="Hình học các hàm sinh phân kỳ gần u = 1"}

<!--en:5bbf20c8-->
[So sánh hình dạng hàm phạt]{.kicker}

<!--en:a6633afd-->
Tịnh tiến mỗi hàm sinh trơn một lượng $f'(1)(u - 1)$ để mọi đường cong đều tiếp xúc trục không tại $u = 1$ cho thấy chúng thống nhất cục bộ nhưng tách xa nhau ở hai đuôi:

<!--en:e991c21f-->
- **Gần $u = 1$ (thống nhất cục bộ):** Mọi đường cong trơn đều là parabol $\tfrac12 f''(1)(u - 1)^2$, trong khi biến thiên toàn phần có góc gãy hình chữ V.

<!--en:b0be3128-->
- **Khi $u \to 0$ ($p \ll q$, mô hình đặt khối lượng vào vùng trống):** KL nghịch ($-\log u$) vọt lên $+\infty$, phạt rất nặng các đỉnh giả của mô hình.

<!--en:e81cf494-->
- **Khi $u \to \infty$ ($p \gg q$, mô hình bỏ sót dữ liệu):** KL thuận ($u \log u$) và $\chi^2$ ($(u-1)^2$) tăng siêu tuyến tính, trong khi TV và JS chỉ tăng tuyến tính.

<!--en:6c3c1492-->
::: {.slide title="Quy tắc biên: vì sao miền giá rời nhau làm đóng băng D_f"}

<!--en:4b3708f9-->
[Độ đo kỳ dị và miền giá rời nhau]{.kicker}

<!--en:42e35a08-->
Điều gì xảy ra với $D_f(P \| Q)$ khi $P$ và $Q$ đặt khối lượng xác suất lên những vùng mà phân phối kia triệt tiêu?

<!--en:a121db39-->
- **Giới hạn biên tại $p = 0$ và $q = 0$:**
  - Tại nơi $p(x) = 0 < q(x)$ ($u = 0$), phần đóng góp là $q(x)\,f(0)$ với $f(0) = \lim_{u \downarrow 0} f(u)$.
  - Tại nơi $q(x) = 0 < p(x)$ ($u \to \infty$), lấy $\lim_{q \downarrow 0} q\,f(p/q) = p \lim_{t \to \infty} f(t)/t$ cho $p(x)\,f'(\infty)$ với $f'(\infty) = \lim_{t \to \infty} f(t)/t$.

<!--en:c13c8c08-->
- **Hằng số phổ quát trên hai khối lượng điểm rời nhau ($d \neq 0$):** Tại $x = 0$ ($p=1, q=0$) và $x = d$ ($p=0, q=1$):
  $$D_f(\delta_0 \| \delta_d) = f(0) + f'(\infty) \quad \text{for every } d \neq 0$$
  - **KL thuận ($u\log u$):** $f(0) = 0$, $f'(\infty) = \infty$ $\implies$ $D_{\textrm{KL}}(\delta_0 \| \delta_d) = \infty$.
  - **Jensen–Shannon:** $f(0) = \tfrac12\log 2$, $f'(\infty) = \tfrac12\log 2$ $\implies$ $\textrm{JS}(\delta_0, \delta_d) = \log 2$.
  - **Biến thiên toàn phần ($\tfrac12|u-1|$):** $f(0) = \tfrac12$, $f'(\infty) = \tfrac12$ $\implies$ $\textrm{TV}(\delta_0, \delta_d) = 1$.

<!--en:8bc73778-->
::: {.slide title="Tính sáu phân kỳ f trên cặp phân phối ví dụ"}

<!--en:5dba7865-->
[So sánh bằng số]{.kicker}

<!--en:6d2b2ecb-->
Trên $P = (0.6, 0.3, 0.1)$ và $Q = (0.2, 0.5, 0.3)$, sáu phân kỳ trải rộng trên một bậc độ lớn (từ $0.091$ đến $1.013$), nhưng khi đổi thang theo $2/f''(1)$ thì $2\,\textrm{KL} = 0.79$, $4\,d_{\mathrm{H}}^2 = 0.74$ và $8\,\textrm{JS} = 0.73$ gần như trùng nhau:

<!--en:de0b39ff-->
::: {.slide title="Định lý bậc hai cục bộ: mọi phân kỳ trơn D_f đều thống nhất"}

<!--en:4e7b57e6-->
[Khai triển Taylor bậc hai]{.kicker}

<!--en:75673fae-->
Khai triển $f(u)$ quanh $u = 1$ rồi lấy kỳ vọng $\mathbb{E}_Q$ sẽ triệt tiêu số hạng bậc nhất $f'(1)\mathbb{E}_Q[u - 1] = 0$:

<!--en:6eab6dd2-->
- **Hình học cục bộ phổ quát:** Gần $P = Q$, ta có $2\,\textrm{KL} \approx 4\,d_{\mathrm{H}}^2 \approx 8\,\textrm{JS} \approx \chi^2$.

<!--en:ced83017-->
- **Metric thông tin Fisher:** Giữa $q_{\boldsymbol{\theta}+\mathbf{h}}$ và $q_{\boldsymbol{\theta}}$, ta có $D_f(q_{\boldsymbol{\theta}+\mathbf{h}} \| q_{\boldsymbol{\theta}}) \approx \tfrac12 f''(1)\mathbf{h}^\top\mathbf{I}(\boldsymbol{\theta})\mathbf{h}$.

<!--en:e1a13ee1-->
::: {.slide title="Kiểm chứng hội tụ bậc hai cục bộ bằng mã lệnh"}

<!--en:85e7b08c-->
[Sự thống nhất tiệm cận]{.kicker}

<!--en:ed728bed-->
Trượt $P_t = Q + t(P - Q)$ về phía $Q$ làm co $r = 2t$; khi $t$ giảm mười lần từ $0.1$ xuống $0.01$, sai lệch tương đối giữa $D_f(P_t \| Q)$ và $\tfrac12 f''(1)\chi^2(P_t \| Q)$ cũng giảm mười lần xuống $< 1\%$:

<!--en:bfded807-->
::: {.slide title="KL thuận so với KL nghịch: bao phủ đỉnh và tìm kiếm đỉnh"}

<!--en:82c756dd-->
[Tính bất đối xứng như một lựa chọn mô hình hóa]{.kicker}

<!--en:b2b9ebe5-->
- **KL thuận $D_{\textrm{KL}}(P \| Q_{\boldsymbol{\theta}})$ (tránh giá trị 0 / bao phủ đỉnh):** Bùng nổ khi $q_{\boldsymbol{\theta}}(x) \to 0$ trên dữ liệu ($f'(\infty) = \infty$), trải rộng mô hình qua mọi đỉnh của $P$ (hợp lý cực đại).

<!--en:3e98d833-->
- **KL nghịch $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \| P)$ (ép về không / tìm kiếm đỉnh):** Bùng nổ khi $p(x) \to 0$ trên mẫu sinh từ mô hình ($f(0) = \infty$), bám chặt vào một đỉnh duy nhất của $P$ với chi phí $-\log w_k$ (suy luận biến phân, RLHF).

<!--en:09a0577a-->
::: {.slide title="Khớp một phân phối Gauss đơn lẻ vào hỗn hợp hai đỉnh"}

<!--en:c42c4b1c-->
[Hành vi khi mô hình đặt sai họ]{.kicker}

<!--en:30d8b99c-->
Xét bài toán khớp $Q_{\boldsymbol{\theta}} = \mathcal{N}(\mu, \sigma^2)$ vào hỗn hợp hai đỉnh bất đối xứng $P = 0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$:

<!--en:3132f1ec-->
- **Nghiệm khớp chính xác theo KL thuận (khớp mômen):** Cực tiểu hóa $D_{\textrm{KL}}(P \| \mathcal{N}(\mu, \sigma^2))$ làm khớp kỳ vọng và phương sai của $P$:
  $$\mu^* = 0.7(-2) + 0.3(2) = -0.800, \qquad (\sigma^*)^2 = 0.6^2 + 0.7(0.3)(-2 - 2)^2 = 3.72 \implies \sigma^* = 1.929$$

<!--en:dd8619d7-->
- **Các cực tiểu cục bộ của KL nghịch (đánh rơi đỉnh):** Nếu $Q_{\boldsymbol{\theta}}$ khớp một thành phần duy nhất $\mathcal{N}(\mu_k, 0.6^2)$ mang trọng số pha trộn $w_k$, thì $p(x) \approx w_k q_{\boldsymbol{\theta}}(x)$ trên khắp đỉnh đó, nên:
  $$D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \| P) \approx \mathbb{E}_{Q_{\boldsymbol{\theta}}}\!\left[\log\frac{q_{\boldsymbol{\theta}}(x)}{w_k q_{\boldsymbol{\theta}}(x)}\right] = \log\frac{1}{w_k}$$
  - Bám vào đỉnh $70\%$ ($\mu \approx -2, \sigma \approx 0.6$) tiêu tốn $\ln(1/0.7) \approx 0.357\text{ nats}$; bám vào đỉnh $30\%$ ($\mu \approx +2$) tiêu tốn $\ln(1/0.3) \approx 1.204\text{ nats}$.

<!--en:72e32557-->
::: {.slide title="Trực quan hóa nghiệm khớp bao phủ đỉnh và tìm kiếm đỉnh"}

<!--en:d03a91fc-->
[Minh họa tối ưu hóa số]{.kicker}

<!--en:cddb9623-->
Hãy để ý cách KL nghịch đánh giá thấp độ lệch chuẩn đích hơn $>3\times$ ($\sigma = 0.603$ so với $1.929$) và hội tụ về đỉnh nào nằm gần điểm khởi tạo hơn:

<!--en:f562d955-->
::: {.slide title="Biến thiên toàn phần và kiểm định đơn mẫu tối ưu"}

<!--en:5ea1228d-->
[Ý nghĩa vận hành của TV]{.kicker}

<!--en:4a226d0e-->
Khoảng cách biến thiên toàn phần $\textrm{TV}(P, Q) = 0.4$ đảm bảo điều gì về mặt thực chất?

<!--en:35fe36e8-->
- **Độ lệch biến cố trong trường hợp xấu nhất:**
  $$\textrm{TV}(P, Q) = \frac{1}{2}\sum_x |p(x) - q(x)| = \sup_{A} |P(A) - Q(A)|$$

<!--en:affdb15d-->
- **Biến cố phân tách tối ưu:** Cận trên đúng đạt tại $A^\star = \{x : p(x) > q(x)\}$ vì thùy dương và thùy âm của $p - q$ có diện tích bằng nhau.

<!--en:83297bbe-->
- **Mức trần kiểm định giả thuyết:** Khi nhận một mẫu có xác suất sinh ngang nhau từ $P$ hoặc $Q$, *bất kỳ* bộ phát hiện nào (mạng phân biệt GAN hay bộ phát hiện văn bản AI) cũng chỉ thành công với xác suất tối đa $\tfrac12(1 + \textrm{TV}(P, Q))$.

<!--en:b5378fe9-->
::: {.slide title="Bất đẳng thức Pinsker: chặn TV thông qua KL"}

<!--en:996426ba-->
[Chứng minh hai bước qua bất đẳng thức tổng log]{.kicker}

<!--en:7c094f5d-->
**Bất đẳng thức Pinsker** chặn độ dịch xác suất biến cố xấu nhất thông qua phân kỳ log xác suất:

<!--en:c70cf2da-->
- **Bước 1 (Làm thô về $A^\star = \{p > q\}$):** Với $a = P(A^\star), b = Q(A^\star)$ ($a - b = \textrm{TV}$), bất đẳng thức xử lý dữ liệu cho $D_{\textrm{KL}}(P \| Q) \ge D_{\textrm{KL}}(\textrm{Ber}(a) \| \textrm{Ber}(b))$.

<!--en:a5d8f31b-->
- **Bước 2 (Độ cong Bernoulli $\ge 4$):** $\frac{d^2}{da^2}D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) = \frac{1}{a(1-a)} \ge 4 \implies D_{\textrm{KL}} \ge 2(a - b)^2$.

<!--en:398ee9f9-->
::: {.slide title="Độ chặt và giới hạn của bất đẳng thức Pinsker"}

<!--en:7213e337-->
[Kiểm chứng Monte Carlo]{.kicker}

<!--en:45cf88e7-->
Trên $10{,}000$ cặp phân phối 5 kết cục ngẫu nhiên, tỷ số $\textrm{TV}/\sqrt{\textrm{KL}/2}$ có trung vị khoảng $0.78$ và không bao giờ vượt quá $1$, trong khi các đồng xu gần cân bằng ($\delta \to 0$) chứng minh rằng hằng số $\tfrac12$ không thể cải thiện thêm:

<!--en:9f3e4b59-->
::: {.slide title="Bất đẳng thức xử lý dữ liệu cho phân kỳ f"}

<!--en:92e120a0-->
[Tính đơn điệu qua kênh truyền]{.kicker}

<!--en:87468d20-->
Liệu một bộ trích xuất đặc trưng, bộ lượng tử hóa hay phép biến đổi ngẫu nhiên hóa có bao giờ làm hai phân phối $P$ và $Q$ dễ phân biệt hơn không?

<!--en:f6bf90dc-->
- **Biến đổi qua kênh Markov:** Gọi $\kappa(y \mid x)$ là hạt nhân chuyển bất kỳ ánh xạ $x \mapsto y$, tạo ra hai phân phối đầu ra $(P\kappa)(y) = \sum_x \kappa(y \mid x)p(x)$ và $(Q\kappa)(y) = \sum_x \kappa(y \mid x)q(x)$.

<!--en:78178fc3-->
- **Định lý co phổ quát:** Áp dụng bất đẳng thức Jensen dưới các trọng số hậu nghiệm $\frac{\kappa(y \mid x)q(x)}{(Q\kappa)(y)}$ cho từng đầu ra $y$ chứng minh rằng với *mọi* phân kỳ $f$:
  $$D_f(P\kappa \,\|\, Q\kappa) \le D_f(P \| Q)$$

<!--en:17a147dd-->
- **Hai hệ quả then chốt cho học sâu:**
  1. Mọi phân kỳ đo trên đặc trưng trích xuất $\phi(x)$ đều là *cận dưới* của phân kỳ trên không gian thô $D_f(P \| Q)$.
  2. Mọi phép biến đổi khả nghịch $\phi$ đều đóng vai trò kênh theo cả hai chiều, ép $D_f(\phi_\# P \| \phi_\# Q) = D_f(P \| Q)$ (**bất biến theo thang đo tọa độ**).

<!--en:0f3c0d69-->
::: {.slide title="Liên hợp Legendre–Fenchel và cận tiếp tuyến"}

<!--en:dd532c1c-->
[Nền tảng đối ngẫu lồi]{.kicker}

<!--en:9bb70ea3-->
Làm thế nào để ước lượng $D_f(P \| Q)$ khi chỉ có các mẫu từ $P$ và $Q$ mà không thể tính $p(x)/q(x)$?

<!--en:6e12250f-->
- **Liên hợp lồi:** Mọi hàm lồi $f(u)$ đều là bao trên của các tiếp tuyến có hệ số góc $t$ và tung độ gốc $-f^*(t)$:
  $$f^*(t) = \sup_{u}\big(ut - f(u)\big)$$

<!--en:0c78ae36-->
- **Bất đẳng thức Fenchel–Young:** Với mọi $u$ và hệ số góc $t$:
  $$f(u) \ge ut - f^*(t)$$
  dấu bằng xảy ra tại $t = f'(u)$.

<!--en:fc7e0846-->
- **Ví dụ:** $f(u) = u\log u$ $\implies$ $f^*(t) = e^{t-1}$; $f(u) = (u-1)^2$ $\implies$ $f^*(t) = t + t^2/4$.

<!--en:c82e92cb-->
::: {.slide title="Cận biến phân critic và huấn luyện f-GAN"}

<!--en:5f4a78ae-->
[Ước lượng phân kỳ từ mẫu dữ liệu]{.kicker}

<!--en:550d7b1b-->
Áp dụng $f(p/q) \ge (p/q)T(x) - f^*(T(x))$ rồi lấy trung bình dưới $Q$ sẽ triệt tiêu tỷ số mật độ chưa biết:

<!--en:0bec12ef-->
- **Hàm critic tối ưu:** Đạt dấu bằng tại $T^\star(x) = f'(p(x)/q(x))$ ($1 + \log(p/q)$ với KL; $2(p/q - 1)$ với $\chi^2$).

<!--en:3a60eb48-->
- **GAN nguyên bản:** Đặt $T(x) = \log D(x)$ và $-f^*(T) = \log(1 - D(x))$ sẽ khôi phục $2\,\textrm{JS}(P, Q) - \log 4$.

<!--en:4ed23151-->
::: {.slide title="Khôi phục GAN nguyên bản như đối ngẫu JS"}

<!--en:ff411223-->
[Mạng phân biệt entropy chéo nhị phân]{.kicker}

<!--en:b4518337-->
Hàm mục tiêu GAN nguyên bản của Goodfellow và cộng sự (2014) là một trường hợp riêng của cận critic $f$-GAN:

<!--en:5022494d-->
- **1. Chọn hàm phân kỳ và liên hợp:** Lấy $f(u) = u\log u - (u+1)\log(u+1)$, có liên hợp trên miền $t < 0$ là $f^*(t) = -\log(1 - e^t)$.

<!--en:5bcd9439-->
- **2. Tham số hóa critic qua mạng phân biệt sigmoid $D(x) \in (0, 1)$:** Đặt $T(x) = \log D(x)$ biến $-f^*(T(x))$ thành $\log(1 - D(x))$, dẫn tới trò chơi entropy chéo nhị phân:
  $$\mathbb{E}_{x \sim P}[T(x)] - \mathbb{E}_{x \sim Q}[f^*(T(x))] = \mathbb{E}_{x \sim P}[\log D(x)] + \mathbb{E}_{x \sim Q}[\log(1 - D(x))]$$

<!--en:f5f91702-->
- **3. Mạng phân biệt tối ưu và giá trị JS:** Đặt $T^\star(x) = f'(p/q) = \log\frac{p(x)}{p(x)+q(x)}$ cho mạng phân biệt tối ưu Bayes $D^\star(x) = \frac{p(x)}{p(x)+q(x)}$. Vì $f(u) = 2f_{\textrm{JS}}(u) - (u-1)\log 2 - \log 4$, giá trị tại $D^\star$ đúng bằng $2\,\textrm{JS}(P, Q) - \log 4$.

<!--en:7a208edc-->
::: {.slide title="Những cạm bẫy thực tế của cận critic đối kháng"}

<!--en:db4d022c-->
[Ước lượng thấp và triệt tiêu gradient]{.kicker}

<!--en:451e39b2-->
Huấn luyện một critic $\chi^2$ bằng leo đồi gradient trên $P = (0.6, 0.3, 0.1)$ so với $Q = (0.2, 0.5, 0.3)$ ($\chi^2 = 1.0133$) bộc lộ hai giới hạn cấu trúc của cận biến phân:

<!--en:56b2d661-->
::: {.slide title="Những cạm bẫy thực tế của cận critic đối kháng (tiếp)"}

<!--en:db4d022c-2-->
[Ước lượng thấp và triệt tiêu gradient]{.kicker}

<!--en:a8ecc767-->
- **Độ chệch xuống dưới và bão hòa trên miền giá rời nhau:** Mọi critic dưới tối ưu ($T \neq T^\star$, kể cả $2T^\star$) đều ước lượng thấp $D_f$ một lượng $\tfrac14\mathbb{E}_Q[(T - T^\star)^2]$; trên miền giá rời nhau, $T^\star$ là hằng số ($f'(\infty)$ trên dữ liệu, $f'(0)$ trên mẫu mô hình), khiến mạng sinh nhận gradient bằng 0.

<!--en:8a0fca79-->
::: {.slide title="Kiểm tra khái niệm: phân kỳ f, Pinsker, critic"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:46195ee5-->
Hãy thực hiện ba phép tính sau:

<!--en:8607d451-->
1. **Tính tay:** Với $P = (0.6, 0.3, 0.1)$ và $Q = (0.2, 0.5, 0.3)$, hãy tính $\textrm{TV}(P, Q)$ và $\chi^2(P \| Q)$ của Pearson. Kết cục nào chi phối $\chi^2(P \| Q)$ và vì sao?

<!--en:36c84f7d-->
2. **Mức trần của bộ phát hiện văn bản AI:** Giả sử văn bản người viết $P$ và văn bản LLM $Q$ thỏa mãn $D_{\textrm{KL}}(P \| Q) = 0.02\text{ nats}$. Độ chính xác cao nhất mà bất kỳ bộ phát hiện đơn mẫu nào có thể đạt được trên hỗn hợp tỷ lệ $50/50$ là bao nhiêu? Đưa văn bản qua một bộ trích xuất đặc trưng có giúp ích không?

<!--en:1e76f097-->
3. **Diễn giải điểm số critic:** Một mạng critic được huấn luyện với hàm liên hợp $\chi^2$ là $f^*(t) = t + t^2/4$ báo cáo $\mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)] = 0.70$ trên một tập kiểm tra giữ lại hoàn toàn mới. Bạn có thể kết luận gì về giá trị thực $\chi^2(P \| Q)$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:74040711-->
1. **TV và $\chi^2$:** $\textrm{TV} = \tfrac12(0.4 + 0.2 + 0.2) = 0.40$ (đạt tại $A^\star = \{1\}$). $\chi^2 = \frac{0.4^2}{0.2} + \frac{0.2^2}{0.5} + \frac{0.2^2}{0.3} = 0.80 + 0.08 + 0.133 = 1.0133$; kết cục $1$ đóng góp $0.80$ vì $\chi^2$ chia cho $q_1 = 0.2$.

<!--en:28134c63-->
2. **Mức trần bộ phát hiện:** Theo Pinsker, $\textrm{TV}(P, Q) \le \sqrt{0.02/2} = 0.10$, nên độ chính xác tối đa là $\tfrac12(1 + \textrm{TV}) \le 55\%$. Theo bất đẳng thức xử lý dữ liệu, không bộ trích xuất đặc trưng nào có thể làm tăng $D_{\textrm{KL}}$ hay $\textrm{TV}$.

<!--en:6b89d838-->
3. **Cận critic:** Trên mẫu mới, $\chi^2(P \| Q) \ge 0.70$ theo kỳ vọng, đây là một cận dưới được đảm bảo nhưng giá trị thực có thể lớn hơn nhiều nếu $T \neq T^\star$ (giống như tại bước 5 của quá trình leo đồi khi giá trị thực là $1.0133$).

<!--en:9bc079c4-->
::: {.slide title="Tóm tắt: họ phân kỳ f và đối ngẫu"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:ed3ddf33-->
| Khái niệm / công cụ | Dạng toán học | Tính chất / định lý chính | Vai trò và lưu ý trong học sâu |

<!--en:55389cd3-->
| **Phân kỳ $f$** | $D_f(P \| Q) = \mathbb{E}_Q[f(p/q)]$ | $D_f \ge 0$ nhờ Jensen; cục bộ $D_f \approx \tfrac12 f''(1)\chi^2$ | Thống nhất KL, KL nghịch, $\chi^2$, Hellinger, TV, JS; đóng băng ở $f(0)+f'(\infty)$ trên miền giá rời nhau |

<!--en:270c333f-->
| **KL thuận và KL nghịch** | $\mathbb{E}_P[\log(p/q)]$ so với $\mathbb{E}_Q[\log(q/p)]$ | $f'(\infty) = \infty$ (thuận) so với $f(0) = \infty$ (nghịch) | KL thuận (MLE) bao phủ mọi đỉnh; KL nghịch (VI) bám vào một đỉnh và đánh giá thấp phương sai |

<!--en:ebb109ef-->
| **Biến thiên toàn phần (TV)** | $\tfrac12\|p-q\|_1 = \sup_A |P(A)-Q(A)|$ | Độ chính xác kiểm định 1 mẫu tối ưu là $\tfrac12(1 + \textrm{TV})$ | Metric thực thụ trong $[0, 1]$; bão hòa ở mức $1$ trên miền giá rời nhau |

<!--en:0cdbbbb2-->
| **Bất đẳng thức Pinsker** | $\textrm{TV}(P, Q) \le \sqrt{\tfrac12 D_{\textrm{KL}}(P \| Q)}$ | Hằng số chặt $1/2$ khi $P \to Q$; không có chiều đảo | Chuyển miền tin cậy KL (PPO) thành cận xác suất biến cố xấu nhất |

<!--en:ab02c584-->
| **Xử lý dữ liệu** | $D_f(P\kappa \| Q\kappa) \le D_f(P \| Q)$ | Co lại qua mọi kênh $\kappa(y \mid x)$ | Phân kỳ trên đặc trưng chặn dưới phân kỳ đầu vào; bất biến theo thang đo |

<!--en:f32d6c05-->
| **Cận critic Fenchel** | $D_f(P \| Q) \ge \mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]$ | Chặt tại $T^\star = f'(p/q)$; bằng $2\,\textrm{JS} - \log 4$ cho GAN | Cho phép huấn luyện đối kháng chỉ từ mẫu ($f$-GAN), nhưng chệch thấp khi $T$ chưa hoàn hảo |
