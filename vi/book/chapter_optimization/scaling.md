<!--en:5a3beed9-->
# Mở rộng quy mô

<!--en:408dded7-->
Mạng nơ-ron luôn được phát triển ở quy mô nhỏ rồi mới triển khai ở quy mô lớn. Vì một đợt tiền huấn luyện hàng tỷ tham số không thể gánh nổi chi phí quét lưới tìm tốc độ học, người thực hành luôn tinh chỉnh siêu tham số trên một **mô hình đại diện** nhỏ thuộc cùng họ kiến trúc rồi chuyển giao sang quy mô đích.

<!--en:4a3d2cb3-->
Dưới **cách tham số hóa tiêu chuẩn** (SP) dùng mặc định trong các framework học sâu – nơi trọng số mỗi tầng được khởi tạo với phương sai $1/\text{fan-in}$ và mọi tầng dùng chung một tốc độ học toàn cục $\eta$ – tốc độ học tối ưu *không giữ nguyên khi mở rộng độ rộng mô hình*. Khi độ rộng tầng $n$ tăng lên, chỉ một bước Adam đã làm thay đổi tiền kích hoạt của tầng ẩn đi một lượng cỡ $O(\eta n)$, bởi cả $n$ số hạng trong tích ma trận–vector $\Delta\mathbf{W}\,\mathbf{h}$ đều cùng dấu thẳng hàng với vector kích hoạt đi vào $\mathbf{h}$. Hệ quả là tốc độ học tối ưu bị trôi dần xuống thấp khi mô hình phình rộng ra.

<!--en:c36434dd-->
**Tham số hóa cập nhật cực đại** ($\mu\text{P}$, :citet:`Yang.Hu.2021,Yang.Hu.Babuschkin.ea.2022`) xóa bỏ hiện tượng trôi này bằng cách co giãn tốc độ học và thừa số nhân đầu ra của từng tầng theo tốc độ tăng trưởng fan-in và fan-out của tầng đó, bảo đảm mọi tầng ẩn đều nhận lượng cập nhật đặc trưng cỡ $\Theta(1)$ khi độ rộng $n \to \infty$. Trong mục này, chúng ta đo độ trôi tốc độ học dưới SP trên dải độ rộng MLP trải gấp $64\times$ (từ $n = 128$ lên $8{,}192$), suy ra quy tắc co giãn ngay từ bước đầu tiên, lập trình $\mu\text{P}$ và kiểm định nó bằng **phép kiểm tra tọa độ** một bước :cite:`Yang.Hu.Babuschkin.ea.2022,Dey.Anthony.Hestness.2024`, minh họa khả năng chuyển giao trực tiếp tốc độ học qua các độ rộng không cần tinh chỉnh lại, rồi mở rộng bộ quy tắc sang mạng Transformer, các bộ tối ưu chuẩn phổ và chiều sâu mạng.

<!--en:bcccc463-->
## Tốc độ học và độ rộng dưới tham số hóa tiêu chuẩn

<!--en:af4af4fc-->
### Họ độ rộng mạng và hiện tượng trôi tốc độ học

<!--en:7589d0a5-->
Xét mạng MLP ReLU ba tầng ẩn trên Fashion-MNIST có độ rộng ẩn $n$ thay đổi qua $\{128, 512, 2048, 8192\}$ (từ $1.35 \times 10^5$ lên tới $1.41 \times 10^8$ tham số). Hãy chú ý cách từng ma trận trọng số co giãn theo $n$:

<!--en:1835b8eb-->
* **Tầng đầu vào (`fc_in`, $784 \to n$):** fan-in cố định ($784$), fan-out tăng theo $n$.

<!--en:f8c39e60-->
* **Các tầng ẩn (`fc_h1`, `fc_h2`, $n \to n$):** cả fan-in lẫn fan-out đều tăng theo $n$.

<!--en:3875366a-->
* **Tầng đọc đầu ra (`fc_out`, $n \to 10$):** fan-in tăng theo $n$, fan-out cố định ($10$).

<!--en:c63cee1e-->
Dưới tham số hóa tiêu chuẩn (SP), mọi ma trận trọng số được khởi tạo từ $\mathcal{N}(0, 1/\text{fan-in})$, các hệ số điều chỉnh khởi tạo bằng không và toàn bộ tham số dùng chung một tốc độ học Adam $\eta$. Trước hết ta trải phẳng và chuẩn hóa $60{,}000$ ảnh huấn luyện Fashion-MNIST lên thiết bị tăng tốc:

<!--en:7e2c9b92-->
Tiếp theo ta định nghĩa `MLP(width)` với các tầng $784 \to n \to n \to n \to 10$ được khởi tạo với độ lệch chuẩn $\text{fan-in}^{-1/2}$ và một tốc độ học Adam duy nhất cho toàn bộ tham số:

<!--en:f6247999-->
Để đo sự phụ thuộc của tốc độ học tối ưu theo độ rộng $n$, hàm `train_mlp` huấn luyện `arch(width)` trong $400$ bước Adam ($b = 512$) rồi trả về mất mát trung bình của $50$ bước cuối (cắt trần ở $2.5$ đối với các lượt chạy phân kỳ):

<!--en:e97b1233-->
Các hàm phụ trợ `sweep`, `print_optimum` và `plot_sweep` đánh giá `train_mlp` trên lưới độ rộng, tốc độ học và hạt giống, khớp hệ số góc log–log của tốc độ học tối ưu $\eta^\star(n)$ theo $n$, rồi vẽ các đường cong mất mát lấy trung bình qua hạt giống:

<!--en:cf023828-->
Bây giờ ta chạy `sweep` trên `MLP` qua các độ rộng $n \in \{128, 512, 2048, 8192\}$ và $10$ tốc độ học chia đều theo thang logarit $\eta \in \{2^{-14}, \ldots, 2^{-5}\}$ trên hai hạt giống dùng chung:

<!--en:5b165635-->
Dưới tham số hóa tiêu chuẩn, các đường cong mất mát hình chữ U trôi đều đặn sang bên trái khi độ rộng tăng lên: tốc độ học tối ưu sụt giảm từ $16$–$32\times$ (từ $\sim 3.9 \times 10^{-3}$ ở độ rộng $128$ xuống còn $\sim 1$–$2 \times 10^{-4}$ ở độ rộng $8{,}192$, ứng với hệ số góc log–log từ $-0.7$ đến $-0.8$). Đem tốc độ học tối ưu của độ rộng $128$ áp thẳng lên mô hình độ rộng $8{,}192$ sẽ đẩy nó leo tít lên nhánh phải bất ổn của đường cong, xóa sạch hoàn toàn lợi ích từ số lượng tham số lớn gấp $1{,}000\times$.

<!--en:73940d49-->
### Độ trôi tốc độ học tối ưu ngay ở bước Adam đầu tiên

<!--en:97b482bf-->
Để thấy rõ vì sao $\eta^\star$ buộc phải giảm theo độ rộng $n$, xét một ma trận trọng số ẩn vuông $\mathbf{W} \in \mathbb{R}^{n \times n}$ ánh xạ vector kích hoạt $\mathbf{h} \in \mathbb{R}^n$ sang $\mathbf{z} = \mathbf{W}\mathbf{h}$. Vì $W_{ij} \sim \mathcal{N}(0, 1/n)$ độc lập với $\mathbf{h}$ tại thời điểm khởi tạo, mỗi tọa độ $z_i$ có phương sai cỡ $\Theta(1)$ không phụ thuộc vào $n$.

<!--en:f9c50bae-->
Xét một mẫu đơn lẻ có gradient đầu ra lan truyền ngược về là $\boldsymbol{\delta} = \partial \ell / \partial \mathbf{z}$, khi đó gradient theo trọng số là tích ngoài $\mathbf{G} = \boldsymbol{\delta}\mathbf{h}^\top$. Ngay tại bước $1$, lượng cập nhật đã hiệu chỉnh độ chệch của Adam là $\Delta\mathbf{W} = -\eta\,\operatorname{sign}(\mathbf{G}) = -\eta\,\operatorname{sign}(\boldsymbol{\delta})\operatorname{sign}(\mathbf{h})^\top$. Đem đánh giá lại trên cùng vector kích hoạt $\mathbf{h}$, độ dịch chuyển sinh ra trên tiền kích hoạt $z_i$ bằng

<!--en:9c11ca1e-->
trong đó $\overline{|h|} = \frac{1}{n}\sum_{j=1}^n |h_j| = \Theta(1)$. Vì $\Delta W_{ij}$ tương quan chặt về dấu với $h_j$, cả $n$ số hạng trong tổng đều mang cùng dấu và cộng hưởng đồng pha ($O(n)$) thay vì triệt tiêu ngẫu nhiên như các số hạng lúc khởi tạo ($O(\sqrt{n})$). Muốn giữ lượng cập nhật đặc trưng $(\Delta\mathbf{W}\,\mathbf{h})_i = \Theta(1)$ bất biến theo độ rộng $n$, tốc độ học của ma trận ẩn có fan-in bằng $n$ bắt buộc phải co giãn theo **$\eta \propto 1/n$** (hệ số góc log–log bằng $-1$; hệ số góc thực nghiệm từ $-0.7$ đến $-0.8$ trên toàn mạng MLP phản ánh sự dung hòa giữa các ma trận ẩn cỡ $n \times n$ với tầng đầu vào có fan-in cố định cùng các hệ số điều chỉnh).

<!--en:4f96f93f-->
## Tham số hóa cập nhật cực đại ($\mu\text{P}$)

<!--en:566a00a4-->
### Bộ quy tắc co giãn $\mu\text{P}$

<!--en:3045c227-->
Thay vì ép dùng chung một tốc độ học toàn cục cho các tầng có quy luật fan-in khác hẳn nhau, **tham số hóa cập nhật cực đại** ($\mu\text{P}$, :citet:`Yang.Hu.2021,Yang.Hu.Babuschkin.ea.2022`) co giãn từng tầng tương đối so với một **độ rộng cơ sở** tham chiếu $n_{\text{base}}$ thông qua **hệ số nhân độ rộng** $m = n / n_{\text{base}}$ (:numref:`tab_mup-rules`):

<!--en:eeb982ac-->
1. **Trọng số đầu vào và hệ số điều chỉnh / chuẩn hóa 1D (fan-in cố định):** Giữ nguyên phương sai khởi tạo $1/\text{fan-in}$ và tốc độ học $\eta$.

<!--en:e7f61de5-->
2. **Các ma trận ẩn (cả fan-in và fan-out $\propto n$):** Giữ phương sai khởi tạo $1/\text{fan-in} = 1/n$ và co giãn tốc độ học Adam theo **$\eta / m$**, sao cho $(\eta / m)\,n\,\overline{|h|} = \eta\,n_{\text{base}}\,\overline{|h|} = \Theta(1)$ ở mọi độ rộng.

<!--en:7ed835f9-->
3. **Ma trận đọc đầu ra (fan-in $\propto n$, fan-out cố định):** Vì cả $\Delta\mathbf{W}_{\text{out}}\,\mathbf{h}$ lẫn $\mathbf{W}_{\text{out}}\,\Delta\mathbf{h}$ đều cộng dồn $n$ số hạng tương quan vào logit đầu ra, $\mathbf{W}_{\text{out}}$ phải có độ lớn phần tử cỡ $O(1/n)$ chứ không phải $O(1/\sqrt{n})$. Cố định phương sai khởi tạo trọng số chưa co giãn tại $1/n_{\text{base}}$, nhân logit đầu ra với **$1/m$** trong lượt truyền xuôi và giữ tốc độ học Adam ở $\eta$ sẽ bảo đảm cả trọng số đầu ra hiệu dụng lẫn lượng cập nhật của nó đều co giãn theo $O(1/n)$, tạo ra cập nhật logit cỡ $\Theta(1)$ ở mọi độ rộng.

<!--en:d90f09c6-->
:Quy tắc tham số hóa cập nhật cực đại ($\mu\text{P}$) cho Adam tương đối theo độ rộng cơ sở $n_{\textrm{base}}$ với hệ số nhân độ rộng $m = n/n_{\textrm{base}}$.

<!--en:6387d4da-->
| Nhóm tham số | Phương sai khởi tạo | Tốc độ học Adam | Hệ số nhân truyền xuôi |

<!--en:7b26e829-->
| Trọng số đầu vào và mọi hệ số điều chỉnh | $1/\textrm{fan-in}$ (hệ số điều chỉnh bằng $0$) | $\eta$ | $1$ |

<!--en:61e6392f-->
| Các ma trận ẩn ($n \times n$) | $1/\textrm{fan-in} = 1/n$ | $\eta / m$ | $1$ |

<!--en:eb55f245-->
| Tầng đọc đầu ra ($n \times d_{\text{out}}$) | $1/n_{\textrm{base}}$ | $\eta$ | $1/m$ |

<!--en:47f4466b-->
*(Đặt `base_width=8192` làm cho `MuMLP` trùng khít với `MLP` tại độ rộng lớn nhất $n = 8{,}192$, giúp so sánh trực tiếp với phép quét SP ở trên; trong vận hành thực tế, `base_width` được đặt bằng độ rộng của mô hình đại diện nhỏ để $m > 1$ mở rộng lên mô hình đích.)*

<!--en:f9ef91fe-->
### Phép kiểm tra tọa độ và chuyển giao tốc độ học

<!--en:a1745e33-->
Để kiểm định bản lập trình $\mu\text{P}$ trước khi phóng một đợt quét siêu tham số, **phép kiểm tra tọa độ** :cite:`Yang.Hu.Babuschkin.ea.2022,Dey.Anthony.Hestness.2024` bước đúng một bước Adam qua dãy độ rộng $n \in \{128, 256, \ldots, 8192\}$ và đo trung bình trị tuyệt đối kích hoạt $\overline{|h_\ell|}$ của từng tầng thông qua `activations` và `coord_check`:

<!--en:e4399e60-->
Chạy `coord_check` trên mạng `MLP` tham số hóa tiêu chuẩn qua bảy độ rộng $n \in \{128, 256, \ldots, 8192\}$ tại tốc độ học tối ưu `lr_128` của độ rộng $128$ lập tức phơi bày hiện tượng kích hoạt bùng nổ dữ dội theo độ rộng:

<!--en:f73ce608-->
Chạy đúng cùng hàm `coord_check` một bước đó trên `MuMLP` tại tốc độ học độ rộng cơ sở `lr_base` xác nhận rằng $\mu\text{P}$ giữ cho cả ba tầng ẩn lẫn logit đầu ra hoàn toàn bất biến qua mọi độ rộng:

<!--en:c4ffb6a5-->
Dưới SP (`MLP`), tầng $2$, tầng $3$ và logit đầu ra tăng tiệm cận theo $O(n)$, $O(n^2)$ và $O(n^3)$ ở các độ rộng lớn nhất (logit tăng vọt khoảng $1{,}000\times$ khi đi từ độ rộng $128$ lên độ rộng $8{,}192$ chỉ sau đúng một bước). Ngược lại dưới $\mu\text{P}$ (`MuMLP`), thang kích hoạt của mọi tầng và thang logit nằm phẳng tuyệt đối qua cả bảy độ rộng.

<!--en:331675f0-->
Lặp lại phép quét tốc độ học $400$ bước dưới $\mu\text{P}$ xác nhận điểm tốc độ học tối ưu gióng thẳng hàng xuyên suốt toàn bộ dải độ rộng gấp $64\times$:

<!--en:31e73122-->
Cuối cùng, ta đối chiếu mất mát huấn luyện đạt được tại độ rộng $8{,}192$ khi chuyển giao tốc độ học tinh chỉnh trên mô hình đại diện hẹp độ rộng $128$ so với khi tinh chỉnh trực tiếp tại độ rộng $8{,}192$ dưới cả SP lẫn $\mu\text{P}$:

<!--en:27fd3c74-->
Dưới $\mu\text{P}$, hệ số góc log–log của $\eta^\star(n)$ sụp từ mức $-0.7$ hoặc dốc hơn dưới SP về sát số không (điểm tối ưu chỉ dịch tối đa một nấc lưới trên toàn dải độ rộng $64\times$): chuyển giao trực tiếp tốc độ học đã tinh chỉnh ở độ rộng $128$ sang độ rộng $8{,}192$ chỉ chịu độ lệch dưới tối ưu $\le 0.003$ nat (thấp hơn nhiều so với nhiễu hạt giống), đối lập hẳn với mức thiệt hại $0.10\text{--}0.15$ nat dưới SP.

<!--en:e827a369-->
## Mở rộng sang Transformer và các bộ tối ưu chuẩn phổ

<!--en:69e119cb-->
### Bộ quy tắc $\mu\text{P}$ cho mạng Transformer

<!--en:268db817-->
Áp dụng $\mu\text{P}$ lên một mạng Transformer như `TinyLM` (:numref:`subsec_tinylm`) có số chiều mô hình $d$ và hệ số nhân độ rộng $m = d / d_{\text{base}}$ tuân theo đúng cùng cách phân loại fan-in/fan-out ở trên, cộng thêm một quy tắc riêng cho logit chú ý (:numref:`tab_mup-transformer`): vì các vector truy vấn và khóa học được sẽ căn chỉnh dần theo nhau trong quá trình huấn luyện, tích vô hướng $\mathbf{q}^\top\mathbf{k}$ lấy trên số chiều đầu chú ý $d_k \propto d$ tăng theo $O(d_k)$, đòi hỏi chia tỷ lệ chú ý theo $1/d_k$ (tức nhân thêm một thừa số $1/\sqrt{m}$ so với cách chia tiêu chuẩn $1/\sqrt{d_k}$ :cite:`Yang.Hu.Babuschkin.ea.2022`).

<!--en:dce81039-->
:Bộ quy tắc tham số hóa cập nhật cực đại ($\mu\text{P}$) cho mạng Transformer dưới Adam ($m = d/d_{\textrm{base}}$).

<!--en:5544c29e-->
| Thành phần | Lý do co giãn | Quy tắc $\mu\text{P}$ |

<!--en:b2ca103d-->
| Bảng embedding, hệ số điều chỉnh 1D, hệ số nhân/dịch LayerNorm | Fan-in cố định (tra bảng hoặc nhân từng phần tử) | Tốc độ học $\eta$ |

<!--en:b7eead8a-->
| Các ma trận khối nội bộ (`qkv`, `proj`, `mlp1`, `mlp2`) | Cả fan-in lẫn fan-out $\propto d$ | Tốc độ học $\eta/m$, phương sai khởi tạo $1/\text{fan-in}$ |

<!--en:bacec1e1-->
| Đầu đọc từ vựng `head` | Fan-in $\propto d$, kích thước từ vựng $V$ cố định | Phương sai khởi tạo $1/d_{\text{base}}$, logit $\times 1/m$, tốc độ học $\eta$ |

<!--en:9233479a-->
| Điểm số tích vô hướng chú ý | Tích trong của các vector $d_k$ chiều đã căn chỉnh | Chia tỷ lệ điểm số cho $1/d_k$ (thêm thừa số $1/\sqrt{m}$) |

<!--en:0594f77c-->
| Các nhánh phần dư khi chiều sâu $L$ cùng tăng | $L$ đầu ra nhánh cộng dồn trên luồng phần dư | Nhân mỗi nhánh với $L_{\text{base}}/L$ (:numref:`subsec_scaling-depth`) |

<!--en:4f055d08-->
### Điều kiện co giãn chuẩn phổ và Muon

<!--en:b6a05429-->
Như :citet:`Yang.Simon.Bernstein.2023` chỉ ra, toàn bộ các quy tắc $\mu\text{P}$ đều thống nhất dưới một nguyên lý chuẩn toán tử duy nhất: đối với tầng ánh xạ $\mathbf{h} \in \mathbb{R}^{d_{\text{in}}}$ có $\|\mathbf{h}\|_2 = \Theta(\sqrt{d_{\text{in}}})$ sang $\mathbf{z} \in \mathbb{R}^{d_{\text{out}}}$ có $\|\mathbf{z}\|_2 = \Theta(\sqrt{d_{\text{out}}})$, muốn bảo toàn cả kích hoạt lẫn cập nhật theo từng phần tử ở cỡ $\Theta(1)$, cả ma trận trọng số $\mathbf{W}$ lẫn lượng cập nhật $\Delta\mathbf{W}$ của nó đều phải có chuẩn phổ

<!--en:fa248568-->
Với một ma trận ẩn vuông cỡ $n \times n$, biểu thức :eqref:`eq_spectral_condition` đòi hỏi $\|\Delta\mathbf{W}\|_2 = \Theta(1)$. Dưới Adam, bước cập nhật dấu hạng $1$ mang chuẩn phổ $\|\Delta\mathbf{W}\|_2 = \Theta(\eta n)$, kéo theo $\eta \propto 1/n$. Dưới Muon (:numref:`sec_muon`), lượng cập nhật đã trực giao hóa $\mathrm{NS}_5(\cdot)$ vốn có chuẩn phổ đơn vị theo đúng cách xây dựng; nếu nhân với $\sqrt{d_{\text{out}}/d_{\text{in}}}$ :cite:`Bernstein.2025`, tốc độ học của nó chuyển giao trực tiếp qua mọi độ rộng mà không cần hiệu chỉnh $1/m$ (trong khi thừa số khớp RMS với AdamW $0.2\sqrt{\max(d_{\text{out}}, d_{\text{in}})}$ ở :numref:`sec_muon` có chuẩn phổ $\Theta(\eta\sqrt{n})$ nên đòi hỏi co giãn $\eta \propto 1/\sqrt{n}$; Bài tập :exref:`ex_scaling-spectral`).

<!--en:868a1b58-->
### Chiều sâu, suy giảm trọng số và hiệu ứng kích thước hữu hạn

<!--en:9e0d2250-->
Tới đây ta mới chỉ thay đổi riêng độ rộng. Một đợt nâng quy mô thực tế luôn tăng thêm cả số tầng, và dưới AdamW thì hệ số suy giảm trọng số cũng phải đi theo mọi phép co giãn áp lên tốc độ học. Cả hai đều cần quy tắc riêng.

<!--en:dba6e1cd-->
Trước hết hãy xét chiều sâu. Trong một mạng gồm $L$ khối phần dư, luồng phần dư là tổng cộng dồn của $L$ đầu ra nhánh. Nếu mỗi nhánh đóng góp cỡ $\Theta(1)$, tổng đó phình lên theo $L$, kéo theo tác động của một bước tối ưu hóa lên đầu ra cũng phình theo vì mọi khối đều dịch chuyển đầu ra. Cách khắc phục có cùng dạng với hệ số nhân logit: nhân mỗi nhánh phần dư với $(L_{\text{base}}/L)^{\alpha}$. Hai số mũ đã được đề xuất trong y văn. Với $\alpha = 1/2$, đầu ra các nhánh cộng nhau như những số hạng ngẫu nhiên độc lập – đúng với bản chất của chúng lúc mới khởi tạo :cite:`Bordelon.Noci.Li.ea.2024,Yang.Yu.Zhu.ea.2024`. Với $\alpha = 1$, chúng cộng nhau như các số hạng đã đồng pha căn chỉnh – đúng với trạng thái của chúng một khi quá trình huấn luyện tạo ra tương quan giữa các khối. Đây chính là lập luận đã cho ra hệ số $1/n$ thay vì $1/\sqrt{n}$ ở tầng đọc đầu ra. :citet:`Dey.Zhang.Noci.ea.2025` nhận thấy trên mạng Transformer, chỉ có $\alpha = 1$ mới giữ cho mọi khối đều học đặc trưng khi $L$ tăng lên, và khi ấy tốc độ học chuyển giao được xuyên chiều sâu hệt như xuyên độ rộng.

<!--en:b1564ca7-->
Tiếp đến là suy giảm trọng số. Dưới AdamW, thang thời gian suy giảm $\tau = 1/(\eta\lambda)$ ấn định tốc độ trọng số tiến về chuẩn cân bằng (:numref:`sec_adam`). Một quy tắc chia tốc độ học của tầng cho $m$ nhưng giữ nguyên $\lambda$ sẽ làm $\tau$ của tầng đó tăng lên gấp $m$ lần, khiến mô hình rộng bị điều chuẩn khác hẳn mô hình nhỏ dùng để tinh chỉnh. Lựa chọn nhất quán là giữ cố định $\tau$: ở bất cứ tầng nào $\eta$ bị chia cho $m$, hãy nhân $\lambda$ với $m$ :cite:`Wang.Aitchison.2025`.

<!--en:05fb4210-->
Cuối cùng, toàn bộ các quy tắc trên chỉ chính xác tuyệt đối ở giới hạn kích thước tiến ra vô cùng. Ở những độ rộng hữu hạn trong thực tế, điểm tối ưu vẫn còn xê dịch nhẹ; ngay trong phép quét của ta ở trên nó đã dịch đi một nấc lưới. Vì thế, tốc độ học chuyển giao nên được sử dụng làm tâm điểm của một phép quét hẹp ở quy mô đích chứ không phải để thay thế hoàn toàn mọi bước kiểm chứng.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:21fa2891-->
Dưới tham số hóa tiêu chuẩn (SP), một bước Adam đơn lẻ làm biến đổi đầu ra của tầng ẩn có fan-in bằng $n$ đi một lượng $\Theta(\eta n)$, khiến tốc độ học tối ưu $\eta^\star(n)$ trôi giảm xuống khi mạng mở rộng. **Tham số hóa cập nhật cực đại ($\mu\text{P}$)** co giãn tốc độ học của các ma trận ẩn theo $1/m$ (với $m = n/n_{\text{base}}$), cố định phương sai khởi tạo tầng đầu ra tại $1/n_{\text{base}}$ đi kèm nhân logit với $1/m$, đồng thời chia tỷ lệ điểm số chú ý của Transformer theo $1/d_k$, nhờ đó đạt cập nhật đặc trưng cỡ $\Theta(1)$ và chuyển giao trực tiếp tốc độ học qua các độ rộng. **Phép kiểm tra tọa độ** một bước xác minh nhanh qua một cấp số nhân các độ rộng rằng độ lớn kích hoạt của mọi tầng luôn giữ phẳng sau bước cập nhật của bộ tối ưu. Khi nâng quy mô toàn diện, việc nhân thêm nhánh phần dư với $L_{\text{base}}/L$ theo chiều sâu và giữ cố định thang thời gian suy giảm AdamW $\tau = 1/(\eta\lambda)$ khi tốc độ học từng tầng thay đổi sẽ cung cấp mốc neo tiệm cận vững chắc để đặt tâm cho các phép quét hẹp ở quy mô đích.

<!--en:2294243a-->
## Bài tập

<!--en:eb385a8a-->
1. [code] **Chẩn đoán quy tắc $\mu\text{P}$ bị hỏng bằng phép kiểm tra tọa độ.** Hãy đặt `base_width=128` trong `MuMLP` và dùng `coord_check` tại `lr_128` để thử nghiệm lần lượt từng lỗi cố ý sau: (a) bỏ hệ số nhân logit $1/m$, (b) bỏ phép co giãn tốc độ học tầng ẩn $\eta/m$, và (c) co giãn tốc độ học tầng ẩn quá tay thành $\eta/m^2$. Hãy chỉ rõ lỗi nào bị `coord_check` bắt quả tang ngay tức khắc, và giải thích vì sao lỗi co cập nhật quá mức ($\eta/m^2$) lại cần tới phép quét mất mát nhiều bước mới phát hiện được.
   :exlabel:`ex_scaling-breaking-mup`

<!--en:2edbcc08-->
1. [code] **Ảnh hưởng của độ rộng cơ sở tham chiếu.** Hãy chạy lại phép quét $\mu\text{P}$ với `base_width=128` qua các độ rộng $\{128, 512, 2048, 8192\}$, kiểm chứng rằng hệ số góc log–log của $\eta^\star(n)$ vẫn nằm sát số không, và xác định xem tỷ số hằng định nào (tỷ số tốc độ học giữa đầu vào và tầng ẩn so với thang độ lớn logit ban đầu) giải thích cho mức chênh lệch mất mát tại độ rộng $8{,}192$.
   :exlabel:`ex_scaling-base`

<!--en:539b6328-->
1. **Điều kiện chuẩn phổ qua các tầng và các bộ tối ưu.** ● Dựa vào :eqref:`eq_spectral_condition`, hãy kiểm tra rằng bộ quy tắc $\mu\text{P}$ trong :numref:`tab_mup-rules` đem lại cho tầng đầu vào, tầng ẩn và tầng đầu ra các bước cập nhật có chuẩn phổ đúng cỡ $\Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$ dưới bước cập nhật Adam hạng $1$, đồng thời suy ra quy luật co giãn theo độ rộng của $\eta$ cần thiết cho Muon (:numref:`sec_muon`) trên bốn ma trận khối của `TinyLM`.
   :exlabel:`ex_scaling-spectral`

<!--en:8547f990-->
1. [code] **Lập trình $\mu\text{P}$ và kiểm tra tọa độ trên `TinyLM`.** ● Hãy áp dụng :numref:`tab_mup-transformer` lên `d2l.TinyLM` qua `d_model` $\in \{64, 128, 256, 512, 1024\}$ (`num_heads=2`, `base_width=64`) và kiểm chứng bằng phép kiểm tra tọa độ một bước tại $\eta = 3 \times 10^{-3}$ rằng độ lớn đầu ra của mọi tầng con cũng như logit đều giữ phẳng theo độ rộng.
   :exlabel:`ex_scaling-tinylm`

<!--en:599e7d9e-->
[Thảo luận](https://d2l.discourse.group/t/36766)

<!--en:0d4ec1de-->
Tham số hóa theo độ rộng và mở rộng quy mô bằng μP<br>**độ trôi dưới tham số hóa tiêu chuẩn · bước đầu đồng pha của Adam · tham số hóa cập nhật cực đại (μP) · kiểm tra tọa độ · điều kiện chuẩn phổ**

<!--en:a9b4c0e7-->
::: {.slide title="Vì sao tốc độ học từ mô hình nhỏ thất bại khi mạng rộng ra"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:0ec76e5d-->
- **Độ trôi của tham số hóa tiêu chuẩn (SP):** Tinh chỉnh Adam trên mô hình đại diện hẹp ($n = 128$, $\eta^\star \approx 3.9 \times 10^{-3}$) rồi đem sang mạng rộng gấp $64\times$ ($n = 8{,}192$) xóa sạch toàn bộ lợi thế tăng $1{,}000\times$ tham số (mất mát $\approx 0.34$ so với $\approx 0.23$ khi tinh chỉnh lại) vì $\eta^\star$ đã trôi giảm đi $16\times$.

<!--en:cb5655ed-->
- **Tham số hóa cập nhật cực đại ($\mu\text{P}$, Yang và cộng sự, 2022):** Co giãn tốc độ học từng tầng và hệ số nhân đầu đọc theo $m = n/n_{\text{base}}$ để $\eta^\star$ chuyển giao trực tiếp không cần tinh chỉnh lại qua mọi độ rộng.

<!--en:a92db96d-->
::: {.slide title="Sự tăng trưởng của fan-in và fan-out theo độ rộng mạng"}

<!--en:66082fdf-->
[Phân loại các tầng]{.kicker}

<!--en:5fa92e00-->
Trong mạng MLP ReLU 3 tầng ẩn $784 \to n \to n \to n \to 10$ xét qua $n \in \{128, 512, 2048, 8192\}$, bốn tầng tuyến tính thuộc về ba nhóm co giãn khác nhau:

<!--en:06963a03-->
- **1. Tầng đầu vào (`fc_in`, $784 \to n$):** Fan-in cố định ($784$); chỉ fan-out tăng theo $n$.

<!--en:c0cdd7e7-->
- **2. Các tầng ẩn (`fc_h1`, `fc_h2`, $n \to n$):** **Cả fan-in lẫn fan-out đều tăng theo $n$**.

<!--en:ca2b2b6e-->
- **3. Tầng đọc đầu ra (`fc_out`, $n \to 10$):** **Fan-in tăng theo $n$**; fan-out cố định ($10$).

<!--en:9e3df0b0-->
- **Tham số hóa tiêu chuẩn (SP):** Khởi tạo mọi ma trận trọng số từ $\mathcal{N}(0, 1/\text{fan-in})$, hệ số điều chỉnh tại $0$, và gán chung một tốc độ học Adam toàn cục $\eta$ cho mọi tầng.

<!--en:98d8af54-->
::: {.slide title="Dưới SP, tốc độ học tối ưu trôi giảm 16–32×"}

<!--en:fac34e8c-->
[Đo độ trôi của SP]{.kicker}

<!--en:efdd57f4-->
- Quét Adam qua $10$ tốc độ học chia đều logarit $\eta \in \{2^{-14}, \ldots, 2^{-5}\}$ trong $400$ bước ($b = 512$, $2$ hạt giống) cho các độ rộng $n \in \{128, 512, 2048, 8192\}$:
  - Khi độ rộng $n$ tăng $64\times$ ($128 \to 8{,}192$), các đường cong mất mát chữ U trôi đều sang trái.
  - Tốc độ học tối ưu sụt **$16\text{--}32\times$** với hệ số góc log–log từ **$-0.7$ đến $-0.8$**.
  - Ở độ rộng $8{,}192$, điểm tối ưu của độ rộng $128$ nằm chót vót trên vách phải bất ổn của đường cong.

<!--en:78770f42-->
::: {.slide title="Vì sao khởi tạo có cỡ Θ(1) nhưng bước 1 của Adam có cỡ Θ(ηn)"}

<!--en:dee534f1-->
[Tổng đồng pha so với tổng ngẫu nhiên]{.kicker}

<!--en:405a434c-->
- **Lúc khởi tạo (dấu ngẫu nhiên không tương quan $\to \Theta(1)$):** $W_{ij} \sim \mathcal{N}(0, 1/n)$ độc lập với $h_j = \Theta(1)$, nên $z_i = \sum_{j=1}^n W_{ij}h_j$ cộng theo phương sai thành $\operatorname{Var}(z_i) = \Theta(1)$.

<!--en:668c78db-->
- **Sau 1 bước Adam (dấu thẳng hàng $\to \Theta(\eta n)$):** $\Delta\mathbf{W} = -\eta\operatorname{sign}(\boldsymbol{\delta})\operatorname{sign}(\mathbf{h})^\top$ gióng thẳng dấu mọi phần tử với $\mathbf{h}$:
  $$(\Delta\mathbf{W}\,\mathbf{h})_i = -\eta\,\operatorname{sign}(\delta_i)\sum_{j=1}^n |h_j| = -\eta\,\operatorname{sign}(\delta_i)\,n\,\overline{|h|}$$

<!--en:abc1acbb-->
::: {.slide title="Quy luật fan-in: một bước Adam làm dịch đầu ra đi Θ(ηn)"}

<!--en:f63f6636-->
[Phân tích định lượng theo độ rộng]{.kicker}

<!--en:c9a3266a-->
Vì cả $n$ số hạng $|h_j| > 0$ đều cộng cùng dấu, một bước Adam làm biến đổi tiền kích hoạt nút ẩn đi $\Theta(\eta n)$ so với thang khởi tạo $\Theta(1)$ ban đầu:

<!--en:d1d6637e-->
| Độ rộng ẩn $n$ | Fan-in của `fc_h1`, `fc_h2`, `fc_out` | Độ dịch đặc trưng bước đầu $\eta n$ tại $\eta = 2^{-8} \approx 0.0039$ | Chế độ vận hành ở $\eta = 0.0039$ cố định |

<!--en:6babbe25-->
| **$n = 128$** | $128$ | $0.50\times$ thang kích hoạt | Tinh chỉnh đặc trưng ổn định |

<!--en:7dde032b-->
| **$n = 512$** | $512$ | $2.00\times$ thang kích hoạt | Bước nhảy khá lớn |

<!--en:7433560c-->
| **$n = 2{,}048$** | $2{,}048$ | $8.00\times$ thang kích hoạt | Vọt lố khỏi biểu diễn khởi tạo |

<!--en:652c441d-->
| **$n = 8{,}192$** | $8{,}192$ | **$32.0\times$ thang kích hoạt** | **Nổ tung kích hoạt tầng** |

<!--en:c70c90f7-->
**Vì sao tốc độ học tầng ẩn phải co giãn theo $1/n$:** Muốn giữ $(\Delta\mathbf{W}\,\mathbf{h})_i = \Theta(1)$ bất biến qua các độ rộng, bắt buộc phải co giãn tốc độ học Adam của mọi ma trận ẩn có fan-in bằng $n$ theo **$\eta_{\text{hidden}} \propto 1/n$** (hệ số góc log–log bằng $-1$).

<!--en:8fd9dce5-->
::: {.slide title="Bộ quy tắc tham số hóa cập nhật cực đại (μP) cho Adam"}

<!--en:9d201f65-->
[Ba quy tắc theo từng loại tầng]{.kicker}

<!--en:07670065-->
- Tương đối theo độ rộng cơ sở $n_{\text{base}}$ với hệ số nhân $m = n / n_{\text{base}}$, $\mu\text{P}$ (Yang và cộng sự, 2022) giữ kích hoạt và cập nhật của mọi tầng ở cỡ $\Theta(1)$ khi $m \to \infty$:
  - **1. Trọng số đầu vào và hệ số điều chỉnh 1D:** Phương sai khởi tạo $1/\text{fan-in}$, tốc độ học Adam $\eta$.
  - **2. Các ma trận ẩn ($n \times n$):** Phương sai khởi tạo $1/n$, tốc độ học Adam co giãn **$\eta / m$**.
  - **3. Tầng đọc đầu ra ($n \to d_{\text{out}}$):** Phương sai khởi tạo **$1/n_{\text{base}}$**, tốc độ học Adam $\eta$, hệ số nhân truyền xuôi **$1/m$**.

<!--en:d8939ca9-->
::: {.slide title="Vì sao tầng đầu ra phải lấy trung bình (1/n) và vai trò độ rộng cơ sở"}

<!--en:4d5ce1ee-->
[Co giãn đầu ra và mốc tham chiếu]{.kicker}

<!--en:536ba6fc-->
- **1. Cập nhật trọng số đầu đọc $\frac{1}{m}\Delta\mathbf{W}_{\text{out}}\,\mathbf{h}$:** Cộng $n$ số hạng cùng dấu; chia logit cho $m = n/n_{\text{base}}$ giúp giữ cập nhật logit ở $\Theta(1)$ tại tốc độ học $\eta$.

<!--en:1dcaade6-->
- **2. Cập nhật đặc trưng đi vào $\frac{1}{m}\mathbf{W}_{\text{out}}\,\Delta\mathbf{h}$:** $\Delta\mathbf{h}$ đã căn chỉnh cộng $n$ số hạng cỡ $|\frac{1}{m}W_{\text{out},ij}|$; giữ phương sai khởi tạo chưa co giãn ở $1/n_{\text{base}}$ biến trọng số hiệu dụng thành $O(1/n)$ để tổng luôn giữ ở $\Theta(1)$.

<!--en:48fe6108-->
- **Độ rộng cơ sở $n_{\text{base}}$:** Ngay tại $n = n_{\text{base}}$ ($m = 1$), $\mu\text{P}$ trùng khít hoàn toàn với SP.

<!--en:b975586f-->
::: {.slide title="Lập trình μP chỉ trong 15 dòng mã"}

<!--en:7387d4d7-->
[Kế thừa lớp tham số hóa tiêu chuẩn]{.kicker}

<!--en:33500d1b-->
- Đặt `base_width=8192` ($m = 1$ tại $n = 8{,}192$) giúp `MuMLP` trùng khít với `MLP` ở mạng rộng nhất để hai phép quét chia sẻ đúng cùng mốc neo tại $n = 8{,}192$:
  - **Quy tắc 3 (`__init__`):** Nhân trọng số `fc_out` (khởi tạo ở độ lệch chuẩn $1/\sqrt{n}$) với $\sqrt{m} = \sqrt{n / n_{\text{base}}}$ để phương sai trở thành $\frac{1}{n} \cdot \frac{n}{n_{\text{base}}} = \frac{1}{n_{\text{base}}}$.
  - **Quy tắc 3 (`forward`):** Chia đặc trưng đi vào `fc_out` cho $m$.
  - **Quy tắc 2 (`configure_adam`):** Đặt tốc độ học của các ma trận ẩn bằng `lr / self.m`.

<!--en:0cab36e2-->
::: {.slide title="Kiểm tra tọa độ một bước: SP bùng nổ theo O(n³)"}

<!--en:52ccdc68-->
[Kiểm định quy luật co giãn trước khi huấn luyện]{.kicker}

<!--en:18cd5ae7-->
- **Phép kiểm tra tọa độ** (Yang và cộng sự, 2022) bước **1 bước Adam** trên một minibatch duy nhất qua các độ rộng $n \in \{128, 256, \ldots, 8192\}$ và vẽ trung bình độ lớn kích hoạt $\overline{|h_\ell|}$ của từng tầng.

<!--en:d06cb3c5-->
- **Dưới tham số hóa tiêu chuẩn (`MLP`):**
  - **Tầng 1 (`fc_in`, fan-in $784$):** Phẳng trên mọi độ rộng ($\Theta(1)$).
  - **Tầng 2 (`fc_h1`, fan-in $n$):** Tăng tuyến tính theo độ rộng cỡ **$O(n)$** (độ dốc $+1$).
  - **Tầng 3 (`fc_h2`):** Nhân gộp đầu vào đã nổ của tầng 2 với cập nhật $O(n)$ của chính nó để tăng theo **$O(n^2)$** (độ dốc $+2$).
  - **Logit đầu ra (`fc_out`):** Tăng vọt khoảng $1{,}000\times$ trên dải độ rộng, tiệm cận **$O(n^3)$** (độ dốc $+3$) ở những độ rộng lớn nhất.

<!--en:9bd53b1e-->
::: {.slide title="Dưới μP, đường kiểm tra tọa độ của mọi tầng đều phẳng"}

<!--en:286aad5d-->
[Cập nhật đặc trưng bất biến theo độ rộng]{.kicker}

<!--en:9e229c1a-->
- Chạy đúng cùng phép kiểm tra tọa độ 1 bước đó trên `MuMLP` qua $n \in \{128, 256, \ldots, 8192\}$ tạo ra **bốn đường cong phẳng hoàn toàn** ($\Theta(1)$ ở mọi tầng và mọi độ rộng).

<!--en:f71d1e81-->
- **Sự bất đối xứng chẩn đoán cần ghi nhớ:**
  - Đường cong dốc lên trong kiểm tra tọa độ **kết tội ngay lập tức** một bản lập trình $\mu\text{P}$ bị lỗi (ví dụ quên nhân logit với $1/m$ hoặc quên chia tốc độ học ẩn thành $\eta/m$).
  - Đường cong phẳng loại trừ được lỗi cập nhật *bùng nổ* ($\gg \Theta(1)$), song một tốc độ học bị co quá tay (như $\eta/m^2$) cũng trông phẳng sau 1 bước vì trọng số hầu như chưa nhúc nhích khỏi khởi tạo.

<!--en:3ebfccd2-->
::: {.slide title="Chuyển giao trực tiếp tốc độ học qua các độ rộng dưới μP"}

<!--en:bafccee3-->
[Các điểm tối ưu thẳng hàng trên dải độ rộng 64×]{.kicker}

<!--en:64f9204f-->
- Lặp lại phép quét tốc độ học $400$ bước qua $n \in \{128, 512, 2048, 8192\}$ dưới $\mu\text{P}$:
  - Các đường cong chữ U nay **gióng thẳng hàng theo phương đứng** xuyên suốt dải độ rộng $64\times$ (từ 135K đến 141M tham số).
  - Hệ số góc log–log của $\eta^\star(n)$ sụp từ khoảng $-0.7$ dưới SP về **sát số không**, tối đa khoảng $0.2$ (điểm tối ưu giữ ở $2.4 \times 10^{-4}$ hoặc lệch không quá một nấc lưới tại mọi độ rộng).
  - Mạng rộng hơn luôn đạt mất mát huấn luyện thấp hơn ngặt tại đúng cùng tốc độ học dùng chung đó.

<!--en:857d3391-->
::: {.slide title="Định lượng thiệt hại chuyển giao: SP so với μP"}

<!--en:a5e071c9-->
[Chi phí chuyển giao từ mô hình đại diện sang mô hình đích]{.kicker}

<!--en:0ac8c2e6-->
- Ta phải trả giá bao nhiêu mất mát ở độ rộng $8{,}192$ khi dùng tốc độ học tinh chỉnh trên mô hình đại diện hẹp độ rộng $128$ (nhỏ hơn $1{,}000\times$) thay vì tinh chỉnh lại trực tiếp tại độ rộng $8{,}192$?
  - **Dưới SP:** Thiệt mất **$0.09\text{--}0.15$ nat** ($\approx 0.34$ so với $\approx 0.23$), chẳng khá hơn chính mô hình đại diện độ rộng $128$.
  - **Dưới $\mu\text{P}$:** Chỉ lệch **$\le 0.003$ nat** (đều đạt $\approx 0.23$), hoàn toàn không phân biệt được với nhiễu hạt giống.

<!--en:5a39ad1e-->
- Cũng lưu ý rằng dưới $\mu\text{P}$, các mạng đại diện hẹp hơn bị ngóc tăng sớm hơn ở sườn phải của $\eta^\star$ (nơi bước nhảy $\eta/m$ đuổi kịp cỡ trọng số khởi tạo $1/\sqrt{n}$ tại $\eta = \sqrt{n}/n_{\text{base}}$), nên bất kỳ tốc độ học nào ổn định trên mô hình đại diện hẹp đều chắc chắn ổn định trên mô hình đích rộng.

<!--en:73610737-->
::: {.slide title="Mở rộng μP sang Transformer: quy tắc chú ý 1/d_k"}

<!--en:0ad718a6-->
[Tham số hóa cho Transformer]{.kicker}

<!--en:b0391a2b-->
- **Bảng embedding và chuẩn hóa / hệ số điều chỉnh 1D (fan-in $= 1$):** Khởi tạo chuẩn, giữ nguyên tốc độ học AdamW $\eta$.

<!--en:3d100eed-->
- **Các ma trận 2D nội bộ (`qkv`, `proj`, `mlp`):** Phương sai khởi tạo $1/\text{fan-in}$, tốc độ học AdamW co giãn **$\eta / m$** ($m = d/d_{\text{base}}$).

<!--en:ad107758-->
- **Đầu đọc từ vựng `head` ($d \to V$):** Phương sai khởi tạo $1/d_{\text{base}}$, logit truyền xuôi **$\times 1/m$**, tốc độ học $\eta$.

<!--en:182b8649-->
- **Điểm số chú ý ($\mathbf{q}^\top\mathbf{k}$ trên $d_k \propto d$):** Chia tỷ lệ theo **$1/d_k$** thay vì $1/\sqrt{d_k}$ vì các cập nhật đã căn chỉnh $\Delta\mathbf{q}, \Delta\mathbf{k}$ cộng dồn $d_k$ tích đồng pha ($\Theta(d_k)$).

<!--en:95cd604b-->
::: {.slide title="Điều kiện chuẩn phổ: ||ΔW||₂ = Θ(√(d_out/d_in))"}

<!--en:578f5191-->
[Thống nhất qua chuẩn toán tử]{.kicker}

<!--en:7fa0410b-->
- **Điều kiện chuẩn phổ tổng quát (Yang, Simon và Bernstein, 2023):** Muốn giữ các phần tử kích hoạt $\mathbf{h} \in \mathbb{R}^{d_{\text{in}}}$ và $\mathbf{z} = \mathbf{W}\mathbf{h} \in \mathbb{R}^{d_{\text{out}}}$ luôn ở cỡ $\Theta(1)$, cần có:
  $$\|\mathbf{W}\|_2 = \Theta\!\left(\sqrt{\frac{d_{\text{out}}}{d_{\text{in}}}}\right), \quad \|\Delta\mathbf{W}\|_2 = \Theta\!\left(\sqrt{\frac{d_{\text{out}}}{d_{\text{in}}}}\right)$$

<!--en:f5699c24-->
- **Bước 1 của Adam là tích ngoài dấu hạng 1:** $\|\Delta\mathbf{W}\|_2 = \eta\|\mathbf{s}\|_2\|\mathbf{t}\|_2 = \Theta(\eta\sqrt{d_{\text{out}}d_{\text{in}}})$, khớp với $\Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$ khi và chỉ khi **$\eta \propto 1/d_{\text{in}}$**.

<!--en:ee382d10-->
::: {.slide title="Co giãn theo độ rộng cho bộ tối ưu chuẩn phổ (Muon so với AdamW)"}

<!--en:3afb9cbc-->
[Đối chiếu chuẩn phổ của bước cập nhật]{.kicker}

<!--en:7832438a-->
- Với ma trận ẩn cỡ $n \times n$, điều kiện $\|\Delta\mathbf{W}\|_2 = \Theta(\sqrt{n/n}) = \Theta(1)$ quyết định quy luật co giãn của $\eta$ theo độ rộng $n$:
  - **AdamW:** $\|\Delta\mathbf{W}\|_2 = \Theta(\eta n) \implies$ **$\eta \propto 1/n$** ($\eta/m$).
  - **Muon ($0.2\sqrt{n}\,\mathrm{NS}_5$):** $\|\Delta\mathbf{W}\|_2 = \Theta(\eta\sqrt{n}) \implies$ **$\eta \propto 1/\sqrt{n}$** ($\eta/\sqrt{m}$).
  - **Muon co giãn theo chuẩn phổ ($\sqrt{d_{\text{out}}/d_{\text{in}}}\,\mathrm{NS}_5$):** $\|\Delta\mathbf{W}\|_2 = \Theta(\eta) \implies$ **$\eta = \Theta(1)$** (chuyển giao trực tiếp không cần thừa số $1/m$).

<!--en:72d1c9ec-->
::: {.slide title="Kiểm tra khái niệm: tổng đồng pha, kiểm tra tọa độ và μP"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:98667bb9-->
Kiểm tra mức độ nắm vững tham số hóa theo độ rộng qua ba bài toán cụ thể:

<!--en:c12733f2-->
1. **Nhân đôi độ rộng dưới SP:** Nếu bạn nhân đôi độ rộng ẩn $n$ của mạng MLP trong khi giữ cố định tốc độ học Adam $\eta$, bước Adam đầu tiên làm biến đổi đầu ra tăng gấp mấy lần đối với (a) ma trận đầu vào `fc_in` ($784 \to n$), (b) ma trận ẩn `fc_h1` ($n \to n$) và (c) ma trận đọc đầu ra `fc_out` ($n \to 10$)?

<!--en:a870f9d8-->
2. **Đọc kết quả kiểm tra tọa độ bị lỗi:** Bạn lập trình $\mu\text{P}$ với $m = n/n_{\text{base}} \ge 1$, nhớ đặt tốc độ học ma trận ẩn bằng $\eta/m$ nhưng lại quên chia logit đầu ra cho $m$. Cả 4 đường cong của phép kiểm tra tọa độ 1 bước khi ấy sẽ có hình dạng ra sao?

<!--en:557b98b6-->
**Đáp án:**

<!--en:b57ef8f1-->
1. Bước 1 làm dịch đầu ra mỗi tầng theo $\Theta(\eta \cdot \text{fan-in})$: (a) `fc_in` có fan-in cố định $784$ $\to$ **$1\times$ (không đổi)**; (b) `fc_h1` và (c) `fc_out` đều có fan-in bằng $n$ $\to$ **độ dịch lớn gấp $2\times$**.

<!--en:c317d270-->
2. Các tầng 1, 2 và 3 (`h1`, `h2`, `h3`) sẽ **phẳng hoàn toàn ($\Theta(1)$)**, trong khi **đường cong logit đầu ra tăng tuyến tính theo độ rộng cỡ $O(n)$ (độ dốc $+1$)** vì $\Delta\mathbf{W}_{\text{out}}\,\mathbf{h}$ cộng dồn $n$ số hạng cùng dấu mà thiếu phép chia $1/m$.

<!--en:aed1d2bd-->
::: {.slide title="Kiểm tra khái niệm: co giãn tốc độ học tầng ẩn theo độ rộng"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:11fd7a6d-->
3. **Hạ tốc độ học khi mở rộng từ $n = 128$ lên $n = 2{,}048$ ($m = 16$):** Tốc độ học của ma trận ẩn phải chia giảm đi bao nhiêu lần khi mở rộng mạng gấp $16\times$ dưới (a) Adam dùng $\mu\text{P}$, (b) Muon dùng thừa số $0.2\sqrt{\max(m,n)}$ và (c) Muon dùng thừa số $\sqrt{d_{\text{out}}/d_{\text{in}}}$?

<!--en:23db34b8-->
**Đáp án:**

<!--en:67a49071-->
3. Khi mở rộng độ rộng $16\times$ ($m = 16$): (a) Adam $\mu\text{P}$ chia cho **$m = 16\times$**; (b) Muon căn chỉnh theo AdamW chia cho **$\sqrt{m} = 4\times$**; (c) Muon co giãn theo toán tử chia cho **$1\times$ (giữ nguyên không đổi)**.

<!--en:74d2891e-->
::: {.slide title="Tóm tắt: tham số hóa độ rộng và mở rộng quy mô bằng μP"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:eaf9cd77-->
| Khái niệm / quy tắc | Cơ chế toán học | Hành vi co giãn theo độ rộng $n$ ($m = n/n_{\text{base}}$) | Vai trò kỹ thuật thực hành |

<!--en:5f7b6c9b-->
| **Độ trôi bước đầu của SP** | $(\Delta\mathbf{W}\,\mathbf{h})_i = -\eta\operatorname{sign}(\delta_i)\,n\,\overline{|h|}$ | Tổng đồng pha của $n$ dấu thẳng hàng tăng theo $\Theta(\eta n)$ | Khiến $\eta^\star(n)$ trôi giảm $16\text{--}32\times$ khi $n=128 \to 8{,}192$ |

<!--en:8e8b183f-->
| **Quy tắc tầng ẩn $\mu\text{P}$** | Phương sai khởi tạo $1/n$, tốc độ học Adam $\eta / m$ | $(\eta/m)\,n\,\overline{|h|} = \eta\,n_{\text{base}}\,\overline{|h|} = \Theta(1)$ | Triệt tiêu tổng fan-in $O(n)$ trên các ma trận nội bộ $n \times n$ |

<!--en:91432ff5-->
| **Quy tắc tầng đầu ra $\mu\text{P}$** | Phương sai khởi tạo $1/n_{\text{base}}$, logit truyền xuôi $\times 1/m$, tốc độ học $\eta$ | Trọng số và cập nhật hiệu dụng co giãn theo $O(1/n)$ | Giữ cả $\Delta\mathbf{W}_{\text{out}}\mathbf{h}$ lẫn $\mathbf{W}_{\text{out}}\Delta\mathbf{h}$ ở $\Theta(1)$ |

<!--en:e70900c8-->
| **Kiểm tra tọa độ 1 bước** | Vẽ $\overline{|h_\ell|}$ theo $n \in \{128, \ldots, 8192\}$ sau 1 bước | SP bùng nổ theo $O(n), O(n^2), O(n^3)$; $\mu\text{P}$ phẳng | Phát hiện thiếu thừa số $\mu\text{P}$ chỉ trong vài giây trước khi huấn luyện |

<!--en:40a09169-->
| **Điều kiện chuẩn phổ** | $\|\Delta\mathbf{W}\|_2 = \Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$ | Thống nhất Adam ($\eta \propto 1/n$) và Muon ($\eta \propto 1/\sqrt{n}$ hoặc $1$) | Cho phép chuyển giao trực tiếp siêu tham số từ mô hình đại diện nhỏ |
