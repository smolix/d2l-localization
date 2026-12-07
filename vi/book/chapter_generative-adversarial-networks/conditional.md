<!--en:ed404131-->
# Sinh có điều kiện

<!--en:e739237a-->
Các bộ sinh trong :numref:`sec_basic_gan` và :numref:`sec_dcgan` đều là mô hình *không điều kiện*: chúng rút mẫu ngẫu nhiên từ phân phối dữ liệu biên $p(x)$ mà không có cách nào chỉ định một lớp mong muốn, một câu prompt văn bản hay một bức ảnh đầu vào. Chỉ ít lâu sau bài báo GAN gốc, :citet:`Mirza.Osindero.2014` đã giới thiệu *GAN có điều kiện* (cGAN) bằng cách đưa biến điều kiện $c$ vào cả bộ sinh $G(z, c)$ lẫn bộ phân biệt $D(x, c)$.

<!--en:2b358c20-->
Trong mục này, ta giải quyết ba câu hỏi:

<!--en:1b4716f0-->
1. Cách phát biểu có điều kiện tối ưu hóa hàm mục tiêu nào, và bộ phê bình tối ưu của nó ước lượng đại lượng gì?

<!--en:2485cd2c-->
2. Biến điều kiện $c$ nên được tích hợp vào kiến trúc của bộ sinh và bộ phân biệt bằng cách nào?

<!--en:6a67092f-->
3. Làm thế nào để đánh giá riêng rẽ một bộ sinh có điều kiện theo ba tiêu chí: độ gióng hàng điều kiện, độ chân thực mẫu và độ đa dạng nội lớp?

<!--en:b3c7601a-->
Ta minh họa các khái niệm này bằng cách huấn luyện và đánh giá một bộ sinh có điều kiện theo lớp trên 10 lớp của tập dữ liệu CIFAR-10.

<!--en:0ce06c5c-->
## Hàm mục tiêu có điều kiện

<!--en:4f64c329-->
### Bộ phê bình có điều kiện tối ưu

<!--en:54935a72-->
Giả sử các cặp dữ liệu–điều kiện $(x, c) \sim p(x, c)$ được rút từ phân phối dữ liệu đồng thời, trong đó $c$ có thể là nhãn lớp rời rạc, vector embedding văn bản hoặc một bức ảnh. Để khớp phân phối biên của điều kiện $p(c)$, ta lấy mẫu $c \sim p(c)$ từ dữ liệu thật rồi sinh $x' = G(z, c) \sim q(\cdot \mid c)$, cảm sinh phân phối đồng thời của dữ liệu sinh là $q(x, c) = p(c)\,q(x \mid c)$. Mục tiêu mất mát log có điều kiện áp dụng cách phát biểu mất mát log nhị phân cổ điển (:numref:`sec_basic_gan`) lên các cặp $(x, c)$:

<!--en:20a56e03-->
Vì bài toán tối ưu theo từng điểm đối với $D(x, c)$ giống hệt phép suy diễn không điều kiện trên không gian tích $\mathcal{X} \times \mathcal{C}$, bộ phê bình có điều kiện tối ưu chính là log tỷ số của hai mật độ đồng thời, trong đó phân phối biên chung $p(c)$ tự giản ước:

<!--en:f356be1b-->
Như vậy, ứng với từng điều kiện $c$, bộ phê bình tối ưu tính log tỷ số mật độ giữa hai phân phối có điều kiện $p(\cdot \mid c)$ và $q(\cdot \mid c)$. Thay $D^\star(x, c)$ ngược vào :eqref:`eq_gan_cond_V` cho ta kỳ vọng phân kỳ Jensen–Shannon có điều kiện:

<!--en:c0b2e78e-->
Hàm này đạt giá trị cực tiểu toàn cục $-2\log 2$ khi và chỉ khi $q(\cdot \mid c) = p(\cdot \mid c)$ với mọi điều kiện $c$ có $p(c) > 0$.

<!--en:6c81ef3a-->
### Khớp có điều kiện so với khớp biên

<!--en:79313072-->
Khớp từng lát cắt có điều kiện $q(\cdot \mid c) = p(\cdot \mid c)$ là yêu cầu chặt hơn hẳn việc chỉ khớp phân phối ảnh biên $q(x) = p(x)$. Chẳng hạn, giả sử một bộ sinh CIFAR-10 tạo ra ảnh rất chân thực nhưng lại dịch vòng toàn bộ nhãn lớp đi một nấc ($q(\cdot \mid c) = p(\cdot \mid c + 1)$). Bởi cả 10 lớp đều có xác suất tiên nghiệm bằng nhau $p(c) = 1/10$, phân phối ảnh biên $q(x)$ của nó vẫn khớp chính xác với $p(x)$, đạt phân kỳ không điều kiện tối thiểu $\mathrm{JS}(p(x), q(x)) = 0$. Thế nhưng trong mục tiêu có điều kiện :eqref:`eq_gan_cond_value`, mỗi lát cắt đều bị đem so với một lớp sai lệch ($\mathrm{JS}(p(\cdot \mid c), p(\cdot \mid c+1)) \approx \log 2$), dẫn tới phân kỳ có điều kiện gần đạt mức cực đại (Bài tập :exref:`ex_conditional-verify-decomposition-eqref-eq`).

<!--en:8e6a9bfe-->
Ở chiều ngược lại, hãy lưu ý rằng mỗi điều kiện $c$ đều được nhân trọng số theo tần suất tiên nghiệm $p(c)$ của nó trong :eqref:`eq_gan_cond_value`: một điều kiện hiếm có xác suất $p(c) = \epsilon$ đóng góp tối đa $2\epsilon \log 2$ vào hàm mục tiêu, do đó các tập dữ liệu mất cân bằng thường cần lấy mẫu cân bằng theo lớp để ngăn bộ sinh bỏ mặc các lớp hiếm.

<!--en:e71cd5ff-->
## Kiến trúc điều kiện hóa

<!--en:b4a755be-->
### Ba cơ chế điều kiện hóa

<!--en:1489fc3c-->
:numref:`fig_gan_conditioning` minh họa ba cách chính để đưa điều kiện $c$ vào bộ sinh hoặc bộ phân biệt:

<!--en:2cac0d6b-->
1. *Ghép nối* (concatenation) :cite:`Mirza.Osindero.2014` nhúng $c$ thành vector $e_c$ rồi ghép nối nó với vector tiềm ẩn $z$ (hoặc phát rộng và ghép nối dọc kênh với các bản đồ đặc trưng không gian).

<!--en:f9729191-->
2. *Điều biến đặc trưng* (feature modulation) co giãn và dịch chuyển từng kênh của bản đồ đặc trưng trung gian $h$ thông qua các hàm học được theo $c$: $a(c) \odot h + b(c)$. Khi $h$ được chuẩn hóa trước đó, đây chính là *chuẩn hóa batch có điều kiện* :cite:`De-Vries.Strub.Mary.ea.2017,Brock.Donahue.Simonyan.2019` (hoặc AdaIN / FiLM), giúp bơm thông tin điều kiện vào mọi cấp độ phân giải của bộ sinh.

<!--en:6a3fc184-->
3. *Đầu phân biệt chiếu* (projection discriminator head) :cite:`Miyato.Koyama.2018` lấy tích vô hướng giữa embedding lớp $e_c$ và vector đặc trưng đã gộp $\phi(x)$ của bộ phân biệt, rồi cộng thêm điểm số không điều kiện $\psi_0(x)$.

<!--en:bd62b65d-->
![Ba cơ chế điều kiện hóa cho GAN. Trái: ghép nối nối thêm vector embedding $e_c$ vào đầu vào hoặc bản đồ đặc trưng. Giữa: điều biến đặc trưng áp dụng phép co giãn và dịch chuyển theo kênh phụ thuộc điều kiện $a(c) \odot h + b(c)$. Phải: đầu phân biệt chiếu tính $e_c^\top \phi(x) + \psi_0(x)$.](../img/mdl-gan-conditioning.svg)

<!--en:fb0a902f-->
Dưới đây, ta lập trình lớp `Modulate` với hai bảng embedding co giãn và dịch chuyển theo từng lớp được khởi tạo tại $a(c) = 1$ và $b(c) = 0$ (ánh xạ đồng nhất), đồng thời kiểm chứng rằng một bước cập nhật gradient trên lớp 3 chỉ làm thay đổi duy nhất hàng 3 của hai bảng embedding.

<!--en:2a668a57-->
Trước khi chạy tầng này, ta có thể dự đoán trước hai điều. Lúc mới khởi tạo, đầu ra bắt buộc phải bằng đúng đầu vào bất kể nhãn lớp là gì. Và một bước cập nhật gradient trên một batch chỉ toàn yêu cầu lớp 3 (lớp mèo theo thứ tự của CIFAR-10 dùng bên dưới) chỉ được phép làm thay đổi hàng 3 của mỗi bảng chứ không chạm tới hàng nào khác, bởi phép tra cứu embedding chỉ truyền ngược gradient về đúng những hàng mà nó đã đọc. Phép kiểm tra dưới đây thực hiện một bước như vậy hướng về mục tiêu giả định $2h + 1$.

<!--en:d4edd026-->
### Suy diễn đầu chiếu nhờ quy tắc Bayes

<!--en:d143b536-->
Áp dụng quy tắc Bayes $p(x \mid c) = p(c \mid x)p(x)/p(c)$ cho cả tử số lẫn mẫu số của :eqref:`eq_gan_cond_dstar` (với tiên nghiệm chung $p(c)$) giúp tách bộ phê bình có điều kiện tối ưu thành tổng của hai số hạng:

<!--en:aaed50b8-->
Số hạng thứ nhất đo *độ gióng hàng lớp* (log tỷ số giữa xác suất hậu nghiệm lớp thật và lớp sinh tại $x$), trong khi số hạng thứ hai đo *độ chân thực mẫu không điều kiện*. Nếu ta mô hình hóa cả hai phân phối hậu nghiệm lớp bằng bộ phân loại softmax đặt trên cùng biểu diễn đặc trưng $\phi(x)$ – cụ thể là $p(c \mid x) \propto \exp(u_c^\top \phi(x))$ và $q(c \mid x) \propto \exp(w_c^\top \phi(x))$ – thì log tỷ số của chúng bằng $(u_c - w_c)^\top \phi(x)$ cộng với hiệu hai hàm phân hoạch log không phụ thuộc vào $c$. Gộp chung hiệu hàm phân hoạch log đó cùng $\log(p(x)/q(x))$ vào một đầu vô hướng duy nhất $\psi_0(x)$ và đặt $e_c = u_c - w_c$, ta thu được *bộ phân biệt chiếu* của :citet:`Miyato.Koyama.2018` (Bài tập :exref:`ex_conditional-projection-derivation-modeled-both`; đối chiếu với GAN dùng bộ phân loại phụ trợ ở Bài tập :exref:`ex_conditional-auxiliary-classifier-bias`):

<!--en:c8f97d50-->
## Sinh có điều kiện theo lớp trên CIFAR-10

<!--en:5170f39f-->
Bây giờ ta huấn luyện một bộ sinh có điều kiện theo lớp trên 50 000 ảnh huấn luyện có nhãn cỡ $32 \times 32$ của CIFAR-10 (5000 ảnh mỗi lớp, tải qua `d2l.load_cifar10_arrays`).

<!--en:51e47f10-->
### Bộ sinh có điều kiện và bộ phê bình chiếu

<!--en:07c14769-->
Ta mở rộng `d2l.Generator` và `d2l.Discriminator` (:numref:`sec_dcgan`) ở độ phân giải $32 \times 32$:

<!--en:f811f55b-->
- `CondGenerator` truyền một vector embedding lớp 64D có phương sai đơn vị được phát rộng lên kích thước $4 \times 4 \times 64$ vào khe đầu vào `extra` của bộ sinh (Bài tập :exref:`ex_conditional-modulated-generator` so sánh cách ghép nối đầu vào này với việc đặt các tầng `Modulate` ở từng khối).

<!--en:6221a3fa-->
- `ProjectionCritic` lấy tổng theo không gian trên bản đồ đặc trưng `self.phi(x)` cỡ $4 \times 4$ để thu được $\phi(x)$ rồi tính $e_c^\top \phi(x) + \psi_0(\phi(x))$ (:eqref:`eq_gan_cond_projection`), trong đó khởi tạo $e_c = 0$ để bộ phê bình bắt đầu như một bộ phân biệt không điều kiện.

<!--en:6a749dc1-->
Bộ khởi tạo mặc định của `nnx.Embed` rút các phần tử có độ lệch chuẩn bằng một chia căn bậc hai bề rộng embedding (tức một phần tám ở đây), nên đoạn mã yêu cầu tường minh bộ khởi tạo phương sai đơn vị.

<!--en:a72af257-->
Lớp `ProjectionCritic` lập trình :eqref:`eq_gan_cond_projection`. Phương thức `phi` của lớp cơ sở trả về bản đồ đặc trưng cỡ $4 \times 4$ sau tầng tích chập trộn kênh; lấy tổng qua mọi vị trí không gian cho ta $\phi(x)$. Một đầu tuyến tính đặt trên $\phi(x)$ tính $\psi_0(x)$ (thay thế đầu của lớp cơ sở vốn đọc ánh xạ trải phẳng), còn một bảng lưu giữ mỗi lớp một vector embedding $e_c$. Bảng này khởi tạo bằng không, nhờ vậy bộ phê bình xuất phát như một bộ phê bình không điều kiện rồi học dần số hạng nhãn từ dữ liệu.

<!--en:9d02a473-->
### Huấn luyện bằng các cặp cùng lớp

<!--en:5d6ec6c9-->
Ta huấn luyện bằng hàm `d2l.train_r3gan` (:numref:`sec_dcgan`) trong 15 000 bước với kích thước batch 128 và trọng số phạt gradient $\gamma = 0.5$. Trong mỗi minibatch, các ảnh sinh được điều kiện hóa theo đúng dãy nhãn lớp $y$ của minibatch thật, nên hàm mất mát ghép cặp tương đối tính $\log \sigma(D(x, c) - D(x', c))$ luôn so sánh một ảnh thật và một ảnh sinh thuộc *cùng* một lớp $c$. Lưu ý rằng vì mọi phép so sánh đều diễn ra thuần túy trong nội bộ từng lớp, $D(x, c)$ bất biến đối với phép dịch cộng thêm một hằng số độc lập $\zeta_c$ cho mỗi lớp (Bài tập :exref:`ex_conditional-critic-classifier`); độ chính xác xếp hạng cặp trên tập giữ lại $\hat P(D(x, c) > D(x', c))$ tính trên 512 cặp kiểm tra hoàn toàn bất biến trước các độ dịch theo lớp này.

<!--en:d32ff5a8-->
Ta lấy trung bình nhật ký huấn luyện trên 5000 bước cuối, riêng độ chính xác xếp hạng cặp được tính trung bình thêm trên 2000 bước đầu để đối chiếu.

<!--en:27fd4e53-->
Vẽ toàn bộ quỹ đạo của `loss_D`, `loss_G` và `accuracy` trên tập giữ lại xuyên suốt 15 000 bước cho thấy bộ phê bình chiếu cùng bộ sinh có điều kiện nhanh chóng đi vào thế cân bằng ổn định:

<!--en:4d181d02-->
Sau giai đoạn quá độ ban đầu, mất mát ghép cặp của bộ phê bình ổn định quanh mức $0.52$ (thấp hơn $\log 2 \approx 0.69$) và độ chính xác xếp hạng cặp cùng lớp trên tập giữ lại dừng quanh mức $0.80$.

<!--en:99eed541-->
### Mẫu sinh có điều kiện theo lớp

<!--en:04f38785-->
Dưới đây, ta sinh 9 mẫu cho từng lớp trong 10 lớp CIFAR-10 từ `ema_G`.

<!--en:48639466-->
Mỗi ô lưới $3 \times 3$ đều thể hiện rõ đặc trưng thị giác của lớp được yêu cầu (chẳng hạn nền trời và mặt nước xanh cho máy bay và tàu thủy, tán lá xanh cho ếch và hươu, mặt đường cho ô tô con và xe tải) đồng thời biến thiên đa dạng về góc nhìn và màu sắc qua 9 mẫu rút tiềm ẩn.

<!--en:cb526ed2-->
## Đánh giá bộ sinh có điều kiện

<!--en:64c5d380-->
Một bộ sinh có điều kiện có thể thất bại dọc theo ba trục riêng biệt:

<!--en:7056caee-->
1. *Sai lớp* (độ gióng hàng điều kiện kém),

<!--en:d2f76664-->
2. *Ảnh thiếu chân thực* (độ chân thực mẫu kém), hoặc

<!--en:f6058389-->
3. *Thiếu đa dạng nội lớp* (rớt mode bên trong từng lớp).

<!--en:78fb2bb0-->
Như tóm tắt ở :numref:`tab_gan_cond_failures`, không một thước đo đơn lẻ nào nắm bắt trọn cả ba dạng thất bại trên. Do đó, ta kết hợp một *bộ phân loại trọng tài* (đo độ gióng hàng lớp) với các khoảng cách đặc trưng biên (FD và $\mathrm{MMD}^2$) cùng precision và recall $K$-NN *theo từng lớp*.

<!--en:facee8cb-->
:Độ nhạy của các thước đo đánh giá đối với những dạng thất bại của sinh có điều kiện.

<!--en:d36f18a9-->
| dạng thất bại | độ gióng hàng lớp | FD biên, $\mathrm{MMD}^2$ | precision theo lớp | recall theo lớp |

<!--en:230c9e5b-->
| sai lớp | phát hiện được | mù | phát hiện được | phát hiện được |

<!--en:1c44a041-->
| độ chân thực ảnh kém | một phần | phát hiện được | phát hiện được | một phần |

<!--en:a8524791-->
| độ đa dạng nội lớp thấp | mù (có thể thưởng nhầm) | phát hiện được | mù (có thể thưởng nhầm) | phát hiện được |

<!--en:bab203cd-->
### Bộ phân loại trọng tài và độ gióng hàng lớp

<!--en:1eb61772-->
Ta huấn luyện bộ phân loại CIFAR-10 gồm 3 khối `d2l.FeatureCNN` (:numref:`sec_dcgan`) trong 15 epoch làm trọng tài độc lập (đạt độ chính xác kiểm tra $\sim 78\%$) và khai thác cả dự đoán lớp lẫn tầng đặc trưng áp cuối 128D của nó.

<!--en:917af285-->
Ta sinh 500 ảnh cho mỗi lớp từ `ema_G` rồi so sánh độ chính xác phân loại của trọng tài trên ảnh sinh (*độ gióng hàng*) với độ chính xác của chính nó trên ảnh kiểm tra thật thuộc từng lớp.

<!--en:20f4dc22-->
Lập bảng `align` đặt cạnh độ chính xác `cls_acc` của trọng tài trên ảnh kiểm tra thật cho cả 10 lớp giúp thấy rõ mức độ `ema_G` tôn trọng nhãn lớp được yêu cầu:

<!--en:7c9f67de-->
Độ gióng hàng lớp trung bình qua 10 lớp đạt $0.72\text{--}0.74$, chỉ thấp hơn độ chính xác của trọng tài trên ảnh kiểm tra thật CIFAR-10 ($0.78$) từ $4\text{--}6$ điểm phần trăm.

<!--en:3ae56a00-->
### Độ chân thực và độ đa dạng nội lớp

<!--en:d855dd35-->
Tiếp theo, ta chia 1000 ảnh kiểm tra mỗi lớp thành tập tham chiếu 500 ảnh (`f_real`) và tập sàn ảnh thật 500 ảnh (`f_real2`), rồi tính FD biên và $\mathrm{MMD}^2$ (`d2l.fid_score`, `d2l.kid_score`) cùng precision và recall $K$-NN theo từng lớp (`d2l.precision_recall` với $K = 3$).

<!--en:985d3d63-->
Bây giờ ta so sánh khoảng cách đặc trưng biên (`d2l.fid_score`) và bình phương MMD (`d2l.kid_score`) đối với tập tham chiếu `f_real` cho cả sàn ảnh kiểm tra thật `f_real2` lẫn hai lần rút mẫu sinh (`f_gen`, `f_gen2`), đồng thời kiểm tra tỷ lệ giá trị điểm ảnh thô vượt ngưỡng `out_of_range`:

<!--en:08ac7b78-->
Theo thước đo FD, tập ảnh sinh nằm cách tập tham chiếu xa gấp mười đến mười hai lần so với mức sàn, và lần rút mẫu thứ hai chỉ làm FD nhích chưa tới một phần mười, chứng tỏ khoảng cách ấy thuộc về bản thân bộ sinh chứ không do ngẫu nhiên rút mẫu. Theo $\mathrm{MMD}^2$, mức sàn nằm ngay tại không trong biên nhiễu, còn tập ảnh sinh nằm quanh 0.11. Chỉ khoảng một phần trăm số giá trị điểm ảnh thô nằm ngoài đoạn $[-1, 1]$ trước bước kẹp, nên thao tác kẹp chỉ chạm tới rất ít điểm ảnh và hầu như không che giấu khuyết tật nào.

<!--en:fc910fb2-->
Các khoảng cách đặc trưng gộp mọi khác biệt vào một con số duy nhất. Precision và recall theo từng lớp tách riêng hai loại sai khác: ảnh sinh không giống bất kỳ ảnh thật nào trong lớp của nó, và ảnh thật không có ảnh sinh nào trong lớp giống mình. Quanh mỗi vector đặc trưng, ta vẽ một hình cầu vươn tới láng giềng gần thứ ba trong chính tập hợp của nó (:numref:`subsec_gan_precision_recall`). *Precision* là tỷ lệ ảnh sinh thuộc lớp $c$ rơi vào bên trong ít nhất một hình cầu ảnh thật của lớp $c$, còn *recall* là tỷ lệ ảnh thật thuộc lớp $c$ rơi vào bên trong ít nhất một hình cầu ảnh sinh. Ô mã dưới đây tính cả hai đại lượng cho từng lớp đối chiếu với tập tham chiếu, in ra trung bình qua các lớp cùng lớp thấp nhất, và kết thúc bằng phương sai đặc trưng nội lớp – phương sai đặc trưng bên trong từng lớp lấy trung bình qua mọi chiều đặc trưng và mọi lớp.

<!--en:7d35c04e-->
Precision theo lớp của ảnh sinh thậm chí còn *cao hơn* cả sàn ảnh thật ($0.90$ so với $0.85$), cho thấy đặc trưng ảnh sinh nằm gọn sâu bên trong các cụm lớp thật; trái lại, recall theo lớp thấp hơn đáng kể ($0.58$ so với $0.83$, đi kèm phương sai đặc trưng nội lớp thấp hơn ~20%), chứng tỏ bộ sinh tập trung quanh các mode chính của từng lớp chứ chưa trải phủ hết toàn bộ độ đa dạng của lớp.

<!--en:5d356e2d-->
### Đường cơ sở nguyên mẫu tâm cụm

<!--en:7f22bbd9-->
Để thấy rõ vì sao độ gióng hàng cao và precision cao có thể che đậy sự nghèo nàn về độ đa dạng, ta dựng một *đường cơ sở nguyên mẫu* bằng cách chỉ chọn ra 100 ảnh sàn thật mỗi lớp có đặc trưng nằm gần tâm cụm của lớp đó nhất, rồi đem so với 100 ảnh sàn thật chọn ngẫu nhiên và 100 ảnh sinh mỗi lớp.

<!--en:230c5340-->
Đúng như dự đoán ở :numref:`tab_gan_cond_failures`, các nguyên mẫu gần tâm cụm nhất đạt độ gióng hàng gần như hoàn hảo (khoảng $0.9$, cao hơn cả ảnh thật ngẫu nhiên) và precision rất cao (khoảng $0.97$), nhưng lại chịu recall sụt giảm nghiêm trọng (dưới $0.4$ so với khoảng $0.85$) và FD tệ đi rõ rệt (khoảng $3$ so với $0.43$) vì ma trận hiệp phương sai đặc trưng bị co hẹp nhân tạo. *Thủ thuật cắt cụt* (truncation trick) của BigGAN chủ động đánh đổi recall lấy precision và độ gióng hàng cao hơn bằng cách cắt ngắn phân phối tiềm ẩn $z$ co về gần gốc không (Bài tập :exref:`ex_conditional-biggan-s-truncation-trick`).

<!--en:30ac03ff-->
## Tóm tắt

<!--en:52809c78-->
Điều kiện hóa cả bộ sinh $G(z, c)$ lẫn bộ phê bình $D(x, c)$ theo $c \sim p(c)$ mang lại bộ phê bình tối ưu theo từng lát cắt $D^\star(x, c) = \log(p(x \mid c)/q(x \mid c))$ và cực tiểu hóa kỳ vọng phân kỳ có điều kiện $\mathbb{E}_{c \sim p(c)}[2\,\mathrm{JS}(p(\cdot \mid c), q(\cdot \mid c))] - 2\log 2$. Áp dụng quy tắc Bayes giúp phân rã $D^\star(x, c)$ thành số hạng gióng hàng lớp $\log(p(c \mid x)/q(c \mid x))$ và số hạng chân thực không điều kiện $\log(p(x)/q(x))$, tạo cơ sở lý thuyết cho đầu phân biệt chiếu $D(x, c) = e_c^\top \phi(x) + \psi_0(x)$ :cite:`Miyato.Koyama.2018`. Đánh giá một bộ sinh có điều kiện đòi hỏi phải tách bạch độ gióng hàng điều kiện (qua bộ phân loại trọng tài độc lập), độ chân thực mẫu (precision theo lớp) và độ đa dạng nội lớp (recall theo lớp và các khoảng cách đặc trưng). Nếu thiếu thước đo recall, một bộ sinh chỉ phát ra các nguyên mẫu chính tắc của lớp vẫn đạt độ gióng hàng và precision rất cao trong khi làm suy sập hoàn toàn độ đa dạng nội lớp.

<!--en:2294243a-->
## Bài tập

<!--en:db791930-->
1. [code] **Hai lát cắt Gauss với mật độ đã biết.** Xét $c \in \{1, 2\}$ đồng khả năng với $p(\cdot \mid 1) = \mathcal{N}(-2, 1)$ và $p(\cdot \mid 2) = \mathcal{N}(2, 1)$, đồng thời giả sử $q(\cdot \mid 1) = \mathcal{N}(0, 1)$ còn $q(\cdot \mid 2) = \mathcal{N}(2, 1)$.
    1. Hãy tính giá trị lý thuyết :eqref:`eq_gan_cond_value` bằng phép cầu phương số 1D.
    1. Hãy huấn luyện một bộ phê bình MLP nhỏ trên $(x, \text{one\_hot}(c))$ để cực đại hóa :eqref:`eq_gan_cond_V`, kiểm chứng rằng giá trị mục tiêu khi hội tụ khớp với câu (a) và vẽ đồ thị $D(x, c)$ đối chiếu với log tỷ số mật độ chính xác :eqref:`eq_gan_cond_dstar` trên cả hai lát cắt.
    1. Bây giờ giả sử bộ sinh tráo đổi hai lớp cho nhau: $q(\cdot \mid 1) = \mathcal{N}(2, 1)$ và $q(\cdot \mid 2) = \mathcal{N}(-2, 1)$. Hãy tính cả giá trị có điều kiện :eqref:`eq_gan_cond_value` lẫn giá trị biên không điều kiện (bỏ qua $c$), rồi kiểm chứng lại bằng huấn luyện thực nghiệm.
   :exlabel:`ex_conditional-verify-decomposition-eqref-eq`

<!--en:7d7c767b-->
1. **Khả năng biểu diễn của đầu phân biệt chiếu.** Phép suy diễn :eqref:`eq_gan_cond_projection` đã giả định chung một bản đồ đặc trưng $\phi(x)$ cho cả $p(c \mid x)$ lẫn $q(c \mid x)$.
    1. Nếu $p(c \mid x) \propto \exp(u_c^\top \phi_p(x))$ và $q(c \mid x) \propto \exp(w_c^\top \phi_q(x))$ dùng hai bản đồ đặc trưng khác nhau, hãy chứng minh rằng bộ phê bình tối ưu thu được vẫn mang dạng chiếu :eqref:`eq_gan_cond_projection` trên vector đặc trưng ghép nối $(\phi_p(x), \phi_q(x))$.
    1. Với $K$ lớp rời rạc, hãy chứng minh rằng *mọi* hàm $D(x, c)$ đều viết được dưới dạng $e_c^\top \phi(x) + \psi_0(x)$ miễn là $\dim(\phi(x)) \geq K$.
   :exlabel:`ex_conditional-projection-derivation-modeled-both`

<!--en:ef429280-->
1. [short-code] **Dùng bộ phê bình chiếu làm bộ phân loại.** Bộ phê bình chiếu đã huấn luyện `net_D` gán mười điểm số $S_{ic} = D(x_i, c)$ cho mỗi ảnh $x_i$.
    1. Hãy dùng :eqref:`eq_gan_cond_bayes` để biểu diễn hiệu $D^\star(x, c) - D^\star(x, c')$ theo $p(c \mid x)$ và $q(c \mid x)$. Vì sao $\arg\max_c D^\star(x, c)$ lại khác với bộ phân loại Bayes $\arg\max_c p(c \mid x)$?
    1. Bởi ghép cặp cùng lớp để lại một độ dịch tùy ý $\zeta_c$ theo từng lớp trong $D(x, c)$, hãy ước lượng $\hat\zeta_c$ bằng điểm phê bình trung bình trên các ảnh sinh của lớp $c$, rồi so sánh độ chính xác phân loại trên `test_X` giữa $\arg\max_c S_{ic}$ thô và $\arg\max_c (S_{ic} - \hat\zeta_c)$ đã hiệu chỉnh độ dịch.
    1. Vì sao độ chính xác phân loại của bộ phê bình đã hiệu chỉnh độ dịch bắt buộc phải tiến về mức đoán ngẫu nhiên ($1/10$) khi $q(\cdot \mid c) \to p(\cdot \mid c)$?
   :exlabel:`ex_conditional-critic-classifier`

<!--en:26eefb5b-->
1. [code] **Bộ sinh điều biến đặc trưng so với ghép nối đầu vào.** ● Hãy xây dựng một bộ sinh có điều kiện đưa thông tin lớp vào qua tầng `Modulate` đặt sau mỗi khối tích chập thay vì ghép nối ở đầu vào.
    1. Lúc mới khởi tạo ($a(c) = 1, b(c) = 0$), đầu ra của bộ sinh điều biến hoàn toàn độc lập với $c$. Hãy lần theo đường truyền để giải thích cách các gradient khác không đối với $a(c)$ và $b(c)$ xuất hiện ngay ở bước cập nhật bộ sinh đầu tiên từ bộ phê bình chiếu.
    1. Hãy huấn luyện cả bộ sinh điều biến lẫn `CondGenerator` trong 4000 bước qua hai hạt giống cho mỗi mô hình, rồi so sánh độ gióng hàng lớp trung bình và recall theo lớp của chúng.
   :exlabel:`ex_conditional-modulated-generator`

<!--en:a6b90c4f-->
1. [code] **Thủ thuật cắt cụt và đánh đổi precision–recall.** Thủ thuật cắt cụt :cite:`Brock.Donahue.Simonyan.2019` lấy mẫu từng tọa độ tiềm ẩn từ phân phối chuẩn tắc bị cắt cụt trong đoạn $[-\tau, \tau]$.
    1. Với vector tiềm ẩn 100D và $\tau \in \{0.5, 1, 2\}$, hãy tính kỳ vọng bình phương chuẩn $\mathbb{E}[\|z\|^2]$ dưới phép lấy mẫu cắt cụt và đối chiếu với mức $\mathbb{E}[\|z\|^2] = 100$ trong lúc huấn luyện.
    1. Hãy đánh giá `ema_G` dưới phép lấy mẫu cắt cụt tại $\tau \in \{0.5, 1, 2, \infty\}$, báo cáo độ gióng hàng lớp, precision và recall theo lớp cùng FD đối với `f_real`. Hãy kiểm chứng rằng việc giảm $\tau$ đánh đổi recall lấy độ gióng hàng và precision cao hơn, đẩy bộ sinh tiến dần về chế độ nguyên mẫu tâm cụm.

   *Phỏng theo Simon Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), Problem 15.6.*
   :exlabel:`ex_conditional-biggan-s-truncation-trick`

<!--en:42930edb-->
1. **Độ chệch của GAN dùng bộ phân loại phụ trợ (AC-GAN).** ● Một mô hình AC-GAN :cite:`Odena.Olah.Shlens.2017` huấn luyện bộ phân loại phụ trợ $C(c \mid x)$ và cộng thêm entropy chéo $-\mathbb{E}_{c \sim p(c), x \sim q(\cdot \mid c)}[\log C(c \mid x)]$ vào hàm mất mát của bộ sinh.
    1. Hãy chứng minh rằng thành phần mất mát bộ sinh phụ trợ này bằng

       $$\mathbb{E}_{x \sim q}\Big[H\big(q(\cdot \mid x)\big) + D_{\textrm{KL}}\big(q(\cdot \mid x) \,\|\, C(\cdot \mid x)\big)\Big].$$

    1. Khi $C(c \mid x) = p(c \mid x)$ và các lớp có vùng chồng lấn ($H(p(\cdot \mid x)) > 0$), hãy giải thích vì sao việc cực tiểu hóa số hạng này khuyến khích bộ sinh né tránh các vùng chồng lấn của phân phối dữ liệu, làm giảm độ đa dạng nội lớp so với bộ phân biệt chiếu (:eqref:`eq_gan_cond_bayes`).
   :exlabel:`ex_conditional-auxiliary-classifier-bias`

<!--en:042792e0-->
[Thảo luận](https://d2l.discourse.group/t/36813)

<!--en:909a12ea-->
Sinh có điều kiện và bộ phân biệt chiếu<br>**trò chơi minimax có điều kiện · phân kỳ JS theo lát cắt · điều biến đặc trưng · đầu chiếu Miyato–Koyama · đánh giá độ gióng hàng và độ đa dạng**

<!--en:fb5c23a8-->
::: {.slide title="Vì sao GAN không điều kiện không thể tuân theo yêu cầu lớp"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:bfaa8ce0-->
Các bộ sinh không điều kiện rút mẫu ngẫu nhiên từ phân phối ảnh biên $p(x)$ mà không có bất kỳ cơ chế nào để yêu cầu một lớp cụ thể $c$ (ví dụ *"chim"* hay *"tàu thủy"*), câu mô tả văn bản hoặc ảnh nguồn:

<!--en:6bf88dcc-->
- **Khớp phân phối biên $\neq$ gióng hàng có điều kiện:** Giả sử một bộ sinh CIFAR-10 gồm 10 lớp tạo ảnh rất chân thực nhưng dịch vòng mọi nhãn: $q(x \mid c) = p(x \mid c + 1 \bmod 10)$.

<!--en:3611b1b4-->
- Vì cả $10$ lớp đều có tiên nghiệm bằng nhau $p(c) = \frac{1}{10}$, phân phối biên $q(x) = \sum_c p(c)q(x \mid c) = p(x)$ khớp dữ liệu **hoàn hảo** ($\mathrm{JS}(p(x), q(x)) = 0$), mặc dù mọi yêu cầu lớp đều trả về sai vật thể.

<!--en:2cd9bbb1-->
- **Giải pháp (Mirza và Osindero, 2014):** Đưa điều kiện $c$ vào **cả** bộ sinh $G(z, c)$ lẫn bộ phân biệt $D(x, c)$.

<!--en:bd9fbf4b-->
::: {.slide title="Trò chơi minimax có điều kiện trên các cặp (x, c)"}

<!--en:9d5e7bff-->
[Cách phát biểu và bộ phê bình tối ưu]{.kicker}

<!--en:5bccc0d5-->
- **Đối chiếu cặp đồng thời thật và sinh:** So sánh cặp thật $(x, c) \sim p(x, c)$ với cặp sinh, trong đó $c \sim p(c)$ rút từ phân phối biên thật còn $x' = G(z, c) \sim q(\cdot \mid c)$.

<!--en:403e39c7-->
- **Giản ước tiên nghiệm chung $p(c)$:** Tối ưu theo từng điểm trên $\mathcal{X} \times \mathcal{C}$ khử $p(c)$ ở cả tử số và mẫu số, khôi phục chính xác log tỷ số mật độ trên từng lát cắt.

<!--en:2e5f5ca0-->
::: {.slide title="Kỳ vọng phân kỳ JS có điều kiện và bài toán lớp hiếm"}

<!--en:78372514-->
[Giá trị quần thể và mất cân bằng lớp]{.kicker}

<!--en:f6117c1e-->
- **Trò chơi độc lập trên từng lát cắt điều kiện $c$:** Đạt cực tiểu toàn cục $-2\log 2$ khi và chỉ khi $q(\cdot \mid c) = p(\cdot \mid c)$ với mọi $c$ có $p(c) > 0$ (phát hiện ngay lập tức lỗi dịch vòng nhãn).

<!--en:31399d60-->
- **Cạm bẫy lớp hiếm:** Vì lát cắt $c$ có trọng số $p(c)$, một lớp hiếm với $p(c) = 10^{-3}$ chỉ đóng góp tối đa $0.0014$ nat – tạo động lực cho kỹ thuật lấy mẫu minibatch cân bằng theo lớp.

<!--en:85134e03-->
::: {.slide title="Ba cơ chế kiến trúc để đưa điều kiện vào mạng"}

<!--en:cbef823d-->
[Điều kiện hóa bộ sinh và bộ phê bình]{.kicker}

<!--en:7a360cf7-->
1. **Ghép nối (Mirza và Osindero, 2014):** Nhúng $c \mapsto e_c$ rồi ghép nối vào vector tiềm ẩn $z$ hoặc phát rộng qua các bản đồ đặc trưng không gian (ví dụ $4 \times 4 \times d_e$).

<!--en:102e4b8e-->
2. **Điều biến đặc trưng (BatchNorm có điều kiện / AdaIN / FiLM):** Áp dụng phép co giãn và dịch chuyển theo kênh phụ thuộc điều kiện $a(c) \odot h + b(c)$ sau các tầng tích chập dọc khắp bộ sinh.

<!--en:d6aed7b0-->
3. **Đầu phân biệt chiếu (Miyato và Koyama, 2018):** Tính tích vô hướng $e_c^\top \phi(x) + \psi_0(x)$ giữa embedding lớp $e_c$ và vector đặc trưng gộp $\phi(x)$ của bộ phê bình.

<!--en:f3f7d2da-->
::: {.slide title="Tầng điều biến đặc trưng theo kênh"}

<!--en:c3a5cd44-->
[Khởi tạo đồng nhất và gradient thưa]{.kicker}

<!--en:9f6973f1-->
Lớp `Modulate` lưu hai bảng embedding co giãn $a(c)$ và dịch chuyển $b(c)$ theo lớp, khởi tạo bằng phép biến đổi đồng nhất $a(c) = \mathbf{1}, b(c) = \mathbf{0}$. Vì phép tra cứu embedding chỉ lan truyền ngược gradient về những hàng được đọc trong minibatch, một bước cập nhật trên lớp $3$ chỉ sửa đúng hàng $3$:

<!--en:d2f8e103-->
::: {.slide title="Suy diễn đầu chiếu nhờ quy tắc Bayes"}

<!--en:ce3837d9-->
[Phân rã Miyato và Koyama]{.kicker}

<!--en:9f4a3cb5-->
- **Phân rã cộng tính:** Quy tắc Bayes tách log tỷ số có điều kiện thành **độ gióng hàng lớp** $\log(p(c \mid x)/q(c \mid x))$ cộng với **độ chân thực không điều kiện** $\log(p(x)/q(x))$.

<!--en:4ea7dc66-->
- **Đầu tích vô hướng (Miyato và Koyama, 2018):** Mô hình hóa $p(c \mid x)$ và $q(c \mid x)$ như hai bộ phân loại softmax trên đặc trưng bộ phê bình $\phi(x)$ biến log tỷ số thành hàm tuyến tính theo $\phi(x)$ với embedding lớp $e_c = u_c - w_c$.

<!--en:0d6fb44b-->
::: {.slide title="Bộ phân biệt chiếu so với bộ phân loại phụ trợ"}

<!--en:18c987fe-->
[Vì sao không ép entropy lớp xuống thấp?]{.kicker}

<!--en:a9c3c324-->
- **Thiên lệch giảm entropy của AC-GAN (Odena và cộng sự, 2017):** Cực tiểu hóa $H(q(\cdot \mid x'))$ phạt bộ sinh khi đặt mẫu vào vùng các lớp thật chồng lấn nhau ($H(p(\cdot \mid x)) > 0$), làm độ đa dạng nội lớp suy sập về các nguyên mẫu phóng đại.

<!--en:1e6c7fcd-->
- **Bộ phê bình chiếu không chệch:** Ước lượng $\log(p(c \mid x)/q(c \mid x))$, đại lượng triệt tiêu tại $q(\cdot \mid c) = p(\cdot \mid c)$ mà không ép entropy có điều kiện về không.

<!--en:3c373d43-->
::: {.slide title="Lập trình CondGenerator và ProjectionCritic"}

<!--en:2dc21d1a-->
[Mạng khung CIFAR-10 cỡ 32×32]{.kicker}

<!--en:79229161-->
::: {.slide title="Lập trình CondGenerator và ProjectionCritic (tiếp)"}

<!--en:2dc21d1a-2-->
[Mạng khung CIFAR-10 cỡ 32×32]{.kicker}

<!--en:0ddda4d5-->
Kiểm tra kích thước: bộ sinh ánh xạ vector tiềm ẩn 100 chiều cùng nhãn lớp thành ảnh RGB cỡ $32 \times 32$, còn bộ phê bình trả về một điểm số cho mỗi ảnh:

<!--en:085ecbfa-->
::: {.slide title="Ghép cặp tương đối tính cùng lớp trên CIFAR-10"}

<!--en:0dd06fbe-->
[Quy trình huấn luyện và tính bất biến dịch chuyển]{.kicker}

<!--en:bc23c4d9-->
Ta huấn luyện `CondGenerator` và `ProjectionCritic` trên $50{,}000$ ảnh CIFAR-10 ($32 \times 32$) trong $15{,}000$ bước qua `train_r3gan` (kích thước batch $128$, $\gamma = 0.5$), ghép từng ảnh thật với một ảnh sinh thuộc **cùng lớp $c$**:

<!--en:2d66ed17-->
- **Mất mát ghép cặp cùng lớp:** $-\mathbb{E}_{c}[\log \sigma(D(x, c) - D(x', c))]$ ổn định gần $0.52$ (dưới $\log 2 \approx 0.69$), còn độ chính xác xếp hạng cùng lớp trên tập giữ lại dừng quanh $0.80$.

<!--en:a8e9e47a-->
- **Bất biến dịch chuyển theo từng lớp:** Vì các phép so sánh chỉ diễn ra bên trong từng lớp $c$, phép dịch $D(x, c) \mapsto D(x, c) + \zeta_c$ thêm một hằng số tùy ý $\zeta_c$ phụ thuộc lớp không làm thay đổi hàm mất mát ghép cặp.

<!--en:8ac61b3d-->
::: {.slide title="Mẫu sinh CIFAR-10 có điều kiện theo lớp"}

<!--en:251414b2-->
[Trực quan hóa 10 lớp được yêu cầu]{.kicker}

<!--en:f92e0b4b-->
Sinh $9$ mẫu rút tiềm ẩn ngẫu nhiên cho từng lớp trong $10$ lớp CIFAR-10 được yêu cầu từ bộ sinh EMA `ema_G`:

<!--en:e5968fe0-->
::: {.slide title="Ba trục thất bại trực giao trong đánh giá mô hình"}

<!--en:f7ca5205-->
[Phân loại học đánh giá]{.kicker}

<!--en:fa42de42-->
- **Trục 1: Sai lớp ($q(\cdot \mid c) = p(\cdot \mid c')$):** Bị phát hiện ngay lập tức bởi **bộ phân loại trọng tài** độc lập, trong khi FD biên và $\mathrm{MMD}^2$ hoàn toàn mù trước lỗi này nếu phân phối hỗn hợp biên vẫn khớp.

<!--en:b32225f8-->
- **Trục 2: Độ chân thực mẫu kém (nhòe / nhiễu giả):** Được phát hiện bởi **FD biên** và **precision $K$-NN theo từng lớp**.

<!--en:8e3ffc59-->
- **Trục 3: Độ đa dạng nội lớp thấp (suy sập về nguyên mẫu):** Độ chính xác trọng tài và precision thậm chí còn *tưởng thưởng* các nguyên mẫu chính tắc; bắt buộc phải có **recall $K$-NN theo từng lớp** để bắt lỗi rớt mode bên trong lớp $c$.

<!--en:69c92dd6-->
::: {.slide title="Đo độ gióng hàng lớp bằng mạng CNN trọng tài" layout="tall-output"}

<!--en:5c465d26-->
[Trục 1: độ gióng hàng điều kiện]{.kicker}

<!--en:fcb77a4b-->
Ta huấn luyện bộ phân loại CIFAR-10 gồm 3 khối `FeatureCNN` (kèm lật ngang và dịch 4 điểm ảnh) trong $15$ epoch làm trọng tài độc lập (độ chính xác kiểm tra $78\%$) rồi đánh giá độ chính xác của nó trên $500$ ảnh sinh mỗi lớp:

<!--en:a484acf4-->
- **Bám sát ảnh chụp thật:** Độ gióng hàng lớp trung bình qua $10$ lớp đạt **$0.72\text{--}0.74$**, chỉ thấp hơn $4\text{--}6$ điểm phần trăm so với độ chính xác của trọng tài trên ảnh kiểm tra thật CIFAR-10 ($0.78$).

<!--en:1c353cef-->
- Cả ảnh thật lẫn ảnh sinh đều thấy lớp *mèo* ($0.51\text{--}0.58$) khó phân loại nhất và nhóm *ô tô con/tàu thủy/xe tải* ($\ge 0.79$) dễ phân loại nhất.

<!--en:c71b18e0-->
::: {.slide title="Khoảng cách đặc trưng biên so với sàn kiểm tra thật"}

<!--en:c9b0e3eb-->
[Trục 2: khớp phân phối biên]{.kicker}

<!--en:9614ffd7-->
Chia $10{,}000$ ảnh kiểm tra CIFAR-10 thành tập tham chiếu $5{,}000$ ảnh (`f_real`, $500$ ảnh mỗi lớp) và sàn ảnh thật $5{,}000$ ảnh (`f_real2`, $500$ ảnh mỗi lớp) để đối chuẩn $5{,}000$ ảnh sinh trên không gian đặc trưng 128D của trọng tài:

<!--en:1742ec37-->
- Tập ảnh sinh đạt $\mathrm{FD} \approx 1.6\text{--}2.0$ (gấp $10\text{--}12\times$ mức sàn mẫu hữu hạn của ảnh thật $\approx 0.15$) và $\mathrm{MMD}^2 \approx 0.11$, trong đó lần rút tiềm ẩn thứ hai chỉ làm FD thay đổi $< 0.1$. Chưa tới $1\%$ giá trị đầu ra thô của bộ sinh rơi ra ngoài $[-1, 1]$ trước khi kẹp.

<!--en:4d55e56d-->
::: {.slide title="Precision và recall theo lớp trên CIFAR-10"}

<!--en:b25ff3f4-->
[Trục 3: độ bao phủ nội lớp]{.kicker}

<!--en:c2033cd1-->
Tính precision và recall 3-NN **tách riêng bên trong từng lớp $c$** đối chiếu với $500$ ảnh kiểm tra tham chiếu của lớp $c$ giúp tách bạch độ chân thực mẫu với độ đa dạng nội lớp:

<!--en:934b30f2-->
- **Precision cao hơn cả sàn ảnh thật ($0.90$ so với $0.85$):** Đặc trưng ảnh sinh nằm gọn bên trong vùng lõi mật độ cao của từng cụm lớp thật.

<!--en:c4c4d1ad-->
- **Recall thấp hơn ($0.58$ so với $0.83$) và phương sai nội lớp thấp hơn $20\%$:** Khoảng $42\%$ ảnh kiểm tra thật không có láng giềng sinh nào nằm trong hình cầu 3-NN – cho thấy bộ sinh tập trung quanh các mode lớp chính tắc thay vì phủ trọn sự đa dạng của từng lớp.

<!--en:7edc716d-->
::: {.slide title="Bẫy nguyên mẫu: độ gióng hàng tưởng thưởng sự suy sập"}

<!--en:5c23d9ff-->
[Đường cơ sở nguyên mẫu tâm cụm]{.kicker}

<!--en:43892040-->
Để chứng minh độ gióng hàng cao và precision cao có thể che giấu sự sụp đổ độ đa dạng, ta dựng **đường cơ sở nguyên mẫu** bằng cách chọn $100$ ảnh sàn thật mỗi lớp gần tâm cụm đặc trưng lớp nhất:

<!--en:11111af9-->
**Nghịch lý nguyên mẫu:** Chỉ chọn $100$ ảnh thật chính tắc nhất mỗi lớp đẩy **độ gióng hàng lớp** lên $\approx 0.9$ (vượt cả ảnh thật ngẫu nhiên ở mức $\approx 0.8$) và **precision** lên $\approx 0.97$, trong khi đánh sập **recall** từ $\approx 0.85 \to \approx 0.37$ và làm **FD** xấu gấp bảy lần ($0.43 \to \approx 3$). *Thủ thuật cắt cụt* của BigGAN chủ động khai thác sự đánh đổi này bằng cách cắt ngắn $z \in [-\tau, \tau]$.

<!--en:ad79f5b3-->
::: {.slide title="Kiểm tra khái niệm: bộ phê bình có điều kiện và thước đo"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:3d0bf752-->
Hãy kiểm tra mức độ hiểu bài về kiến trúc GAN có điều kiện và phương pháp đánh giá:

<!--en:31ef847f-->
1. **So sánh điểm phê bình giữa các lớp khác nhau:** Sau khi huấn luyện RpGAN ghép cặp cùng lớp trên CIFAR-10, bộ phê bình chiếu có điểm trung bình $+4.2$ trên ảnh mèo thật và $-1.5$ trên ảnh xe tải thật. Điều đó có nghĩa là bộ phê bình đánh giá ảnh mèo chân thực hơn ảnh xe tải hay không?

<!--en:4d23db7f-->
2. **Tác động của cắt cụt tiềm ẩn ($\tau \downarrow$):** Thủ thuật cắt cụt của BigGAN lấy mẫu từng tọa độ tiềm ẩn từ phân phối chuẩn tắc cắt cụt về đoạn $[-\tau, \tau]$. Khi $\tau$ giảm từ $\infty$ xuống $0.5$, độ gióng hàng lớp, precision theo lớp, recall theo lớp và FD sẽ dịch chuyển theo chiều nào?

<!--en:557b98b6-->
**Đáp án:**

<!--en:bb8aa35a-->
1. **Không.** Vì ghép cặp cùng lớp chỉ tính hiệu số $D(x, c) - D(x', c)$ bên trong cùng một lớp $c$, việc cộng thêm một hằng số dịch tùy ý $\zeta_c$ theo từng lớp không làm thay đổi hàm mục tiêu. Điểm số giữa các lớp khác nhau không nằm trên cùng một thang đo chung.

<!--en:60d05002-->
2. Cắt cụt $z$ kéo các mẫu sinh co về phía tâm cụm mật độ cao của từng lớp, bắt chước **đường cơ sở nguyên mẫu gần tâm cụm nhất**: **độ gióng hàng lớp và precision tăng lên**, trong khi **recall theo lớp giảm xuống** và **FD xấu đi (tăng lên)**.

<!--en:11d1870d-->
::: {.slide title="Kiểm tra khái niệm: bộ phê bình có điều kiện và thước đo (tiếp)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:48824d90-->
3. **Dùng bộ phê bình làm bộ phân loại hậu kiểm:** Vì sao bộ phê bình có điều kiện tối ưu đã hiệu chỉnh độ dịch $D^\star(x, c) = \log(p(x \mid c)/q(x \mid c))$ bắt buộc phải tụt về mức độ chính xác phân loại đoán ngẫu nhiên ($1/10$) khi bộ sinh hội tụ ($q(\cdot \mid c) \to p(\cdot \mid c)$)?

<!--en:23db34b8-->
**Đáp án:**

<!--en:4e490368-->
3. Theo quy tắc Bayes, hiệu số $D^\star(x, c) - D^\star(x, c')$ có giá trị $= \log \frac{p(c \mid x)}{p(c' \mid x)} - \log \frac{q(c \mid x)}{q(c' \mid x)}$. Khi $q(\cdot \mid c) \to p(\cdot \mid c)$, phân phối hậu nghiệm sinh khớp với phân phối hậu nghiệm thật nên $D^\star(x, c) \to 0$ với mọi lớp $c$.

<!--en:1c6494ff-->
::: {.slide title="Tóm tắt: GAN có điều kiện và đánh giá"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:5f6d474b-->
| Thành phần / thước đo | Biểu thức toán học | Bất biến hoặc điểm mù chính | Vai trò thực tiễn trong GAN có điều kiện |

<!--en:ee7b7bc0-->
| **Trò chơi mất mát log có điều kiện** | $\max_D V = \mathbb{E}_c[2\,\mathrm{JS}(p(\cdot \mid c), q(\cdot \mid c))] - 2\log 2$ | Bộ phê bình tối ưu $D^\star(x, c) = \log \frac{p(x \mid c)}{q(x \mid c)}$ | Khớp mọi lát cắt có điều kiện $q(\cdot \mid c) = p(\cdot \mid c)$ |

<!--en:3c33657f-->
| **Tầng điều biến đặc trưng** | $\mathrm{Modulate}(h, c) = a(c) \odot h + b(c)$ | Khởi tạo $a = \mathbf{1}, b = \mathbf{0}$ (đồng nhất); gradient thưa theo hàng | Đưa thông tin lớp / mô tả / bước thời gian vào mọi khối bộ sinh |

<!--en:807e8f79-->
| **Đầu phê bình chiếu** | $D(x, c) = e_c^\top \phi(x) + \psi_0(x)$, $\;e_c = u_c - w_c$ | Suy ra từ $\log\frac{p(c \mid x)}{q(c \mid x)} + \log\frac{p(x)}{q(x)}$ | Bộ phê bình có điều kiện không chệch (tránh thiên lệch entropy của AC-GAN) |

<!--en:f0a4cc2e-->
| **Ghép cặp RpGAN cùng lớp** | $-\mathbb{E}_c[\log\sigma(D(x, c) - D(x', c))]$ | Bất biến với phép dịch theo lớp $D(x, c) + \zeta_c$ | Theo dõi độ chính xác xếp hạng cặp nội lớp trên tập giữ lại $\hat{P}(D(x,c) > D(x',c))$ |

<!--en:de48a264-->
| **Độ gióng hàng trọng tài và precision** | $\hat{P}(\text{referee}(G(z, c)) = c)$ và tỷ lệ phủ bởi cầu thật 3-NN | Mù trước suy sập nội lớp (thưởng nguyên mẫu) | Đo mức độ tuân thủ nhãn lớp và độ chân thực từng mẫu |

<!--en:8f74ecf3-->
| **Recall 3-NN theo lớp và FD** | Tỷ lệ tập kiểm tra thật lớp $c$ nằm trong cầu ảnh sinh | Nhạy với kích thước tập mẫu $n$ | Phát hiện lỗi rớt mode nội lớp và hiện tượng suy sập về nguyên mẫu |
