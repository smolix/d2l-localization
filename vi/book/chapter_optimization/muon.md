<!--en:ec4f9b5c-->
# Muon

<!--en:2de61e91-->
Mọi bộ tối ưu đã khảo sát tới nay (SGD, động lượng và AdamW) đều đối xử với bộ tham số của mạng nơ-ron như một vector phẳng phi cấu trúc. Ngay cả AdamW cũng chỉ duy trì độc lập hai số trung bình vô hướng $(m_{t,ij}, v_{t,ij})$ cho từng phần tử $W_{ij}$ của ma trận trọng số $\mathbf{W}$: nếu ta hoán vị tùy ý vị trí các phần tử bên trong $\mathbf{W}$, AdamW vẫn thực hiện đúng những bước cập nhật y hệt như cũ.

<!--en:5e701ddc-->
Thế nhưng hơn $80\%$ số tham số trong một mạng Transformer nằm ở các ma trận chiếu ẩn hai chiều $\mathbf{W} \in \mathbb{R}^{m \times n}$, vận hành như những toán tử tuyến tính ánh xạ vector kích hoạt của tầng $\mathbf{x} \in \mathbb{R}^n$ sang $\mathbf{y} = \mathbf{W}\mathbf{x} \in \mathbb{R}^m$. Vậy hướng hạ dốc nhất của một ma trận trọng số *khi được nhìn nhận đúng như một toán tử tuyến tính* là hướng nào?

<!--en:fa3eee24-->
Như :citet:`Bernstein.Newhouse.2024` nhấn mạnh, phép hạ dốc nhất luôn được định nghĩa tương đối theo chuẩn được chọn để chặn bước cập nhật. Đo bước đi bằng chuẩn Euclid ($\ell_2$) cho ra đúng hướng âm gradient thô của SGD; đo bằng chuẩn hộp theo tọa độ $\ell_\infty$ cho ra phép hạ theo dấu – giới hạn không trí nhớ của Adam. Ngược lại, nếu ta chặn mức biến thiên tối đa mà lượng cập nhật $\Delta\mathbf{W}$ có thể gây ra trên đầu ra của tầng $\|\Delta\mathbf{W}\mathbf{x}\|_2 / \|\mathbf{x}\|_2$ – tức **chuẩn phổ** $\|\Delta\mathbf{W}\|_2$ – thì hướng hạ dốc nhất sẽ thay mọi giá trị suy biến khác không của ma trận gradient bằng $1$, cho ra **gradient đã trực giao hóa** $\mathbf{U}\mathbf{V}^\top$.

<!--en:7de100ae-->
Tính phân tích giá trị suy biến (SVD) chính xác ở mọi bước quá chậm đối với GPU, nhưng một đa thức ma trận bậc lẻ năm bước (**phép lặp Newton–Schulz**) lại xấp xỉ được $\mathbf{U}\mathbf{V}^\top$ chỉ bằng các phép nhân ma trận thuần túy. Đem phép lặp này áp lên bộ đệm động lượng Nesterov của các ma trận trọng số ẩn 2D (trong khi để bảng embedding, tham số 1D và đầu ra dự đoán cho AdamW đảm nhiệm), ta thu được **Muon** (*Momentum Orthogonalized by Newton–Schulz* – động lượng trực giao hóa bằng Newton–Schulz, :citet:`Jordan.Jin.Boza.ea.2024`). Trong mục này, chúng ta suy ra phép hạ dốc nhất trên ba quả cầu chuẩn Euclid, $\ell_\infty$ và chuẩn phổ, phân tích phép lặp Newton–Schulz bậc năm đã tinh chỉnh, lập trình từ đầu bộ tối ưu lai Muon+AdamW và đối chuẩn nó với AdamW trên `TinyLM`.

<!--en:d6c2575c-->
## Chuẩn và phép hạ dốc nhất

<!--en:0db74f83-->
### Hạ dốc nhất trong một quả cầu chuẩn

<!--en:abd395cc-->
Từ khai triển Taylor bậc nhất $f(\mathbf{x} + \mathbf{d}) \approx f(\mathbf{x}) + \langle \mathbf{g}, \mathbf{d} \rangle$ với gradient $\mathbf{g} = \nabla f(\mathbf{x})$, bước hạ dốc nhất bán kính $\eta > 0$ dưới chuẩn $\|\cdot\|$ là nghiệm của bài toán

<!--en:a2e52008-->
Những hình học chuẩn khác nhau sinh ra các hướng cập nhật khác hẳn nhau về bản chất :cite:`Bernstein.Newhouse.2024` (:numref:`fig_opt_norm_balls` và :numref:`tab_muon_norms`):

<!--en:ec32b180-->
1. **Quả cầu Euclid ($\|\mathbf{d}\|_2 \le \eta$):** Theo bất đẳng thức Cauchy–Schwarz, nghiệm cực tiểu nằm thẳng hàng với âm gradient, $\mathbf{d}^\star = -\eta\,\mathbf{g}/\|\mathbf{g}\|_2$, làm giảm mục tiêu tuyến tính hóa đi một lượng $\eta\|\mathbf{g}\|_2$ (chính là hướng đi của SGD).

<!--en:f5ff7920-->
2. **Hình hộp theo tọa độ ($\|\mathbf{d}\|_\infty = \max_i |d_i| \le \eta$):** Cực tiểu hóa $\sum_i g_i d_i$ dưới ràng buộc $|d_i| \le \eta$ đẩy từng tọa độ ra sát biên của nó, $\mathbf{d}^\star = -\eta\,\operatorname{sign}(\mathbf{g})$, làm giảm mục tiêu tuyến tính hóa đi một lượng bằng chuẩn đối ngẫu $\ell_1$ là $\eta\|\mathbf{g}\|_1$. Đây là phép hạ theo dấu – giới hạn không trí nhớ ($\beta_1 = \beta_2 = 0$) của Adam (:numref:`sec_adam`).

<!--en:857bbe50-->
### Ma trận và chuẩn phổ

<!--en:979843e1-->
Đối với một ma trận trọng số ẩn $\mathbf{W} \in \mathbb{R}^{m \times n}$ thực hiện ánh xạ $\mathbf{x} \mapsto \mathbf{W}\mathbf{x}$, một nhiễu loạn $\Delta\mathbf{W}$ làm dịch chuyển đầu ra tối đa $\|\Delta\mathbf{W}\mathbf{x}\|_2 \le \|\Delta\mathbf{W}\|_2 \|\mathbf{x}\|_2$, trong đó $\|\Delta\mathbf{W}\|_2 = \sigma_1(\Delta\mathbf{W})$ là **chuẩn phổ** (chuẩn toán tử, :numref:`subsec_lin-alg-eigenvalues`). Giả sử ma trận gradient $\mathbf{G} \in \mathbb{R}^{m \times n}$ có phân tích giá trị suy biến thu gọn (:numref:`sec_mdl-svd-low-rank`) là

<!--en:f0bd4b85-->
trong đó $\mathbf{U} \in \mathbb{R}^{m \times r}$ và $\mathbf{V} \in \mathbb{R}^{n \times r}$ có các cột trực chuẩn và $\sigma_1 \ge \cdots \ge \sigma_r > 0$. Lưu ý rằng chuẩn Frobenius $\|\mathbf{G}\|_F = \sqrt{\sum_i \sigma_i^2}$ (tức chuẩn Euclid của ma trận đã trải phẳng) có thể lớn hơn chuẩn phổ $\sigma_1$ tới $\sqrt{\min(m, n)}$ lần khi các giá trị suy biến có độ lớn tương đương nhau.

<!--en:976b8dc3-->
Giải bài toán :eqref:`eq_muon-ball` dưới ràng buộc chuẩn phổ $\|\Delta\mathbf{W}\|_2 \le \eta$ cho ta **gradient đã trực giao hóa**:

<!--en:67bdc3a1-->
tức phép biến đổi gán mọi giá trị suy biến khác không của $\mathbf{G}$ về $1$. Phép chứng minh có ngay tức thì: với mọi ma trận $\mathbf{A}$ thỏa mãn $\|\mathbf{A}\|_2 \le 1$, tính bất biến hoán vị vòng của vết ma trận cho ta

<!--en:a8bc9ce4-->
vì $\|(\mathbf{U}^\top \mathbf{A} \mathbf{V})\|_2 \le \|\mathbf{A}\|_2 \le 1$ suy ra $|(\mathbf{U}^\top \mathbf{A} \mathbf{V})_{ii}| \le 1$ (Bài tập :exref:`ex_muon-diagonal-entry`). Đặt $\mathbf{A} = -\mathbf{U}\mathbf{V}^\top$ khiến $\mathbf{U}^\top\mathbf{A}\mathbf{V} = -\mathbf{I}_r$, đạt đúng giá trị cực tiểu $-\eta\sum_i \sigma_i = -\eta\|\mathbf{G}\|_*$ (**chuẩn hạt nhân** đối ngẫu).

<!--en:85910aca-->
![Hướng hạ dốc nhất dưới ba quả cầu chuẩn: quả cầu Euclid $\ell_2$ (hướng gradient), hình hộp tọa độ $\ell_\infty$ (hạ theo dấu) và chuẩn phổ $\|\cdot\|_2$ (gradient đã trực giao hóa $\mathbf{U}\mathbf{V}^{\top}$, nơi mọi giá trị suy biến hoạt động đều bằng $1$).](../img/mdl-opt-norm-balls.svg)

<!--en:25b7a7e1-->
Trong khi Adam chỉ san bằng độ lớn cập nhật giữa *từng phần tử ma trận riêng lẻ* (vẫn có thể sụp về một hướng hạng $1$, chẳng hạn $\operatorname{sign}\!\begin{bmatrix}3 & 1\\ 1 & 1\end{bmatrix} = \begin{bmatrix}1 & 1\\ 1 & 1\end{bmatrix}$ có hai giá trị suy biến là $2$ và $0$), phép hạ dốc nhất theo chuẩn phổ $-\eta\mathbf{U}\mathbf{V}^\top$ tiến đều một bước có cùng độ dài $\eta$ dọc theo mọi phương suy biến hoạt động $(\mathbf{u}_i, \mathbf{v}_i)$ của gradient. :numref:`fig_opt_muon_spectrum` minh họa tác động của thao tác này lên phổ: một gradient vốn bị lấn át bởi vài phương đơn lẻ trở thành bước cập nhật trao quyền ngang nhau cho tất cả các phương hoạt động.

<!--en:289952b7-->
![Các giá trị suy biến của ma trận gradient $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ chuẩn hóa theo giá trị lớn nhất $\sigma_i/\sigma_1$ (trái) và của bản trực giao hóa $\mathbf{U}\mathbf{V}^\top$ (phải). Trực giao hóa giữ nguyên các vector suy biến và đưa mọi giá trị suy biến khác không về $1$, giúp bước cập nhật tiến đúng độ dài $\eta$ dọc theo từng phương đó.](../img/mdl-opt-muon-spectrum.svg)

<!--en:16789a4c-->
:Hạ dốc nhất dưới ba hình học chuẩn khác nhau.

<!--en:6558932e-->
| Quả cầu chuẩn chặn bước cập nhật | Hướng dốc nhất | Mức giảm tuyến tính hóa (chuẩn đối ngẫu) | Nhóm tham số phù hợp |

<!--en:db71bc3b-->
| Euclid ($\|\mathbf{d}\|_2 \leq \eta$) | $-\eta\, \mathbf{g} / \|\mathbf{g}\|_2$ | $\eta\, \|\mathbf{g}\|_2$ | Vector phi cấu trúc (SGD) |

<!--en:82087f1e-->
| Hình hộp tọa độ ($\|\mathbf{d}\|_\infty \leq \eta$) | $-\eta\, \mathrm{sign}(\mathbf{g})$ | $\eta\, \|\mathbf{g}\|_1$ | Tọa độ không đồng nhất / embedding (AdamW) |

<!--en:312654d2-->
| Chuẩn phổ ($\|\Delta \mathbf{W}\|_2 \leq \eta$) | $-\eta\, \mathbf{U}\mathbf{V}^\top$ | $\eta \|\mathbf{G}\|_* = \eta \sum_i \sigma_i$ | Ma trận trọng số ẩn 2D dày đặc (Muon) |

<!--en:8733ed8a-->
### Liên hệ với bộ tiền điều kiện ma trận (Shampoo) và phân chia nhóm tham số

<!--en:1a572e43-->
Gradient đã trực giao hóa $\mathbf{U}\mathbf{V}^\top$ cũng xuất hiện tự nhiên như giới hạn không trí nhớ của tiền điều kiện ma trận phân tích Kronecker. **Shampoo** :cite:`Gupta.Koren.Singer.2018` tích lũy hai ma trận Gram trái và phải $\mathbf{L}_t = \sum_{s \le t} \mathbf{G}_s \mathbf{G}_s^\top$ cùng $\mathbf{R}_t = \sum_{s \le t} \mathbf{G}_s^\top \mathbf{G}_s$, rồi tiền điều kiện gradient qua $\mathbf{L}_t^{-1/4}\mathbf{G}_t\mathbf{R}_t^{-1/4}$. Khi tính trên một gradient đơn lẻ $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ không có tích lũy lịch sử, các giá trị suy biến giản ước sạch hoàn toàn:

<!--en:e600834e-->
Nhờ áp phép trực giao hóa lên một bộ đệm động lượng mômen bậc nhất thông thường thay vì phải lưu trữ và nghịch đảo $\mathbf{L}_t$ cùng $\mathbf{R}_t$, Muon nắm bắt được hiệu ứng tiền điều kiện toàn ma trận mà chỉ tốn đúng một bộ đệm động lượng cho mỗi ma trận (:numref:`subsec_mdl-preconditioning-ladder`).

<!--en:7e131a93-->
Vì hình học chuẩn phổ gắn riêng với các ánh xạ tuyến tính dày đặc nối giữa các không gian kích hoạt, Muon **chỉ áp dụng cho các ma trận trọng số ẩn 2D** (trọng số chú ý `qkv`/`proj` và trọng số MLP). Các bảng embedding (vốn thực hiện tra cứu hàng one-hot), hệ số điều chỉnh 1D cùng hệ số co giãn LayerNorm và đầu đọc từ vựng cuối cùng vẫn được tối ưu bằng AdamW :cite:`Jordan.Jin.Boza.ea.2024`.

<!--en:adae62e2-->
## Trực giao hóa bằng phép lặp Newton–Schulz

<!--en:4fd247fa-->
Tính trực tiếp $\mathbf{U}\mathbf{V}^\top$ bằng phân tích SVD tường minh quá chậm để chạy trong vòng lặp huấn luyện. Thay vào đó, hãy nhận xét rằng mọi **đa thức ma trận bậc lẻ** đều tác động độc lập lên từng giá trị suy biến của $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ trong khi giữ nguyên toàn bộ các vector suy biến của nó:

<!--en:2c498b6f-->
bởi $\mathbf{X}\mathbf{X}^\top = \mathbf{U}\boldsymbol{\Sigma}^2\mathbf{U}^\top$. Chuẩn hóa trước $\mathbf{X} \leftarrow \mathbf{X} / \|\mathbf{X}\|_F$ bảo đảm mọi giá trị suy biến đều nằm trong đoạn $[0, 1]$. Do đó, việc lặp liên tiếp một đa thức vô hướng bậc lẻ $p(x)$ ánh xạ $(0, 1]$ tiến về $1$ (**phép lặp Newton–Schulz**, :numref:`subsec_mdl-orthogonalized-updates`) sẽ trực giao hóa $\mathbf{X}$ mà chỉ dùng thuần túy các phép nhân ma trận tốc độ cao.

<!--en:2a0774f7-->
Thay vì dùng đa thức bậc ba cổ điển $p(x) = \frac{3}{2}x - \frac{1}{2}x^3$ (có độ dốc nhỏ $p'(0) = 1.5$ nên nâng các giá trị suy biến nhỏ quá chậm trong $5$ bước), :citet:`Jordan.Jin.Boza.ea.2024` sử dụng một đa thức bậc năm đã tinh chỉnh có độ dốc đầu rất gắt $p'(0) = 3.4445$:

<!--en:328dcff1-->
Như minh họa ở :numref:`fig_opt_ns_maps`, năm lần hợp thành liên tiếp của :eqref:`eq_muon-quintic` nâng mọi giá trị suy biến trong $[0.01, 1]$ vào dải hẹp $[0.68, 1.13]$ (và nâng mọi giá trị suy biến trên $0.0015$ lên ít nhất $0.68$), chấp nhận đánh đổi sự hội tụ tiệm cận chính xác về $1$ để đổi lấy khả năng bơm nhanh các phương suy biến nhỏ chỉ trong $5$ bước.

<!--en:1afde417-->
![Các đa thức Newton–Schulz tác động lên giá trị suy biến. Trái: một lần áp dụng đa thức bậc ba cổ điển so với đa thức bậc năm tinh chỉnh ở :eqref:`eq_muon-quintic`. Phải: hợp thành năm bước lặp trên đoạn $[10^{-3}, 1]$ (đặt cạnh biến thể đa thức thay đổi theo bước Polar Express :cite:`Amsel.Persson.Musco.ea.2026`).](../img/mdl-opt-ns-maps.svg)

<!--en:252a0f4f-->
Với một ma trận cỡ $m \times n$ ($m \le n$) và tổng cỡ batch tính theo token là $B$, năm bước lặp Newton–Schulz tốn $5(4m^2n + 2m^3)$ FLOP so với $6mnB$ FLOP của lượt truyền xuôi và truyền ngược – tức chi phí phụ trội chỉ cỡ $\sim 5m/B$ ($<1\%$ ở kích thước batch huấn luyện thực tế $B \sim 5 \times 10^5$, và $\sim 12\%$ trên `TinyLM` tại $B = 4{,}096$). Đem `newton_schulz` áp lên một ma trận Gauss cỡ $96 \times 64$ cho thấy rõ cách các bước lặp gom phẳng phổ giá trị suy biến: nén gọn vào $[0.68, 1.20]$ sau $k = 3$ bước và vào $[0.68, 1.13]$ sau $k = 5$ bước:

<!--en:10a6c2b9-->
Trên gradient mạng nơ-ron thực tế, có hai chi tiết vận hành rất có lợi cho Muon: thứ nhất, Muon trực giao hóa bộ đệm động lượng Nesterov $\mathbf{G}_t + \beta\mathbf{M}_t$ (đã lấy trung bình qua $\sim 1/(1-\beta) = 20$ bước tại $\beta = 0.95$) chứ không phải gradient nhiễu của một batch đơn lẻ; thứ hai, mọi giá trị suy biến nằm dưới $0.15\%$ chuẩn Frobenius (nơi hệ số khuếch đại $3.4445^5 \approx 485$ chưa đủ đẩy lên tới $0.68$) chỉ được khuếch đại tuyến tính chứ không bị ép vọt lên $1$, tự nhiên làm tắt dần các phương nhiễu thuần túy ở đuôi phổ.

<!--en:c8b784e4-->
## Lập trình Muon từ đầu

<!--en:64a6cdef-->
### Quy tắc cập nhật và căn chỉnh RMS

<!--en:59724c9e-->
Đối với một ma trận trọng số ẩn cỡ $m \times n$ là $\mathbf{W}$ có gradient $\mathbf{G}_t$, Muon cập nhật bộ đệm động lượng $\mathbf{M}_t$ ($\beta = 0.95$) rồi áp năm bước lặp Newton–Schulz $\mathrm{NS}_5$ lên gradient nhìn trước Nesterov $\mathbf{G}_t + \beta\mathbf{M}_t$, kết hợp cùng suy giảm trọng số tách rời :cite:`Liu.Su.Yao.ea.2025`:

<!--en:f833cb5b-->
Vì sao lại nhân với thừa số $0.2\sqrt{\max(m, n)}$? Một ma trận trực giao cỡ $m \times n$ dạng $\mathbf{U}\mathbf{V}^\top$ có $\min(m, n)$ giá trị suy biến đơn vị, chuẩn Frobenius bằng $\sqrt{\min(m, n)}$ và RMS tính theo từng phần tử bằng $\sqrt{\min(m, n)/(mn)} = 1/\sqrt{\max(m, n)}$. Nhân thêm $0.2\sqrt{\max(m, n)}$ giúp bước cập nhật luôn có RMS theo phần tử bằng $0.2\,\eta$ bất kể kích thước ma trận – khớp khít với mức RMS theo phần tử thực nghiệm $\sim 0.2\,\eta$ của AdamW đã đo tại :numref:`sec_adam`, nhờ đó cả hai bộ tối ưu có thể dùng chung một tốc độ học $\eta$ và cùng một hệ số suy giảm trọng số $\lambda$ :cite:`Liu.Su.Yao.ea.2025`.

<!--en:ce156b91-->
Chúng ta tự viết mã Muon để nhìn thấu từng bước bên trong, nhưng bản thân framework cũng tích hợp sẵn bộ tối ưu này. Các tùy chọn của thư viện liên hệ thế nào với thừa số $0.2\sqrt{\max(m, n)}$ trong :eqref:`eq_muon-update`? Để kiểm tra, ta thực hiện một bước cập nhật xuất phát từ trọng số không trên một ma trận gradient Gauss cỡ $96 \times 64$ – một lần bằng bản lập trình của ta và một lần bằng bản của thư viện – rồi đối chiếu hai lượng cập nhật:

<!--en:4e9314eb-->
Hai lượng cập nhật khớp nhau trong phạm vi khoảng một phần trăm, và cả hai đều có RMS theo phần tử quanh mức $0.18\,\eta$. Con số này nhỉnh thấp hơn mức danh nghĩa $0.2\,\eta$ một chút vì năm bước lặp Newton–Schulz dàn các giá trị suy biến nằm giữa $0.68$ và $1.13$ chứ chưa chập khít tại $1$. Các thí nghiệm dưới đây tiếp tục sử dụng bản lập trình của chính chúng ta.

<!--en:2aed377b-->
`torch.optim.Muon` chỉ nhận các tham số 2D, nên hệ số điều chỉnh, tham số chuẩn hóa và bảng embedding vẫn cần một bộ tối ưu thứ hai đi kèm. Tùy chọn `adjust_lr_fn='match_rms_adamw'` của nó chính là thừa số $0.2\sqrt{\max(m, n)}$; tùy chọn mặc định `'original'` lại nhân với $\sqrt{\max(1, m/n)}$, và hệ số suy giảm trọng số mặc định là $0.1$. Thư viện chạy phép lặp Newton–Schulz ở định dạng bfloat16, giải thích cho độ lệch khoảng một phần trăm giữa hai lượng cập nhật.

<!--en:b096c4d0-->
`optax.contrib.muon` nhận hằng số đứng trước thừa số thông qua đối số `consistent_rms`: truyền giá trị $0.2$ sẽ cho ra đúng $0.2\sqrt{\max(m, n)}$, còn nếu bỏ trống thì lượng cập nhật được nhân với $\sqrt{\max(1, \text{fan-out}/\text{fan-in})}$. Hàm này tự áp dụng Muon cho các tham số 2D và Adam cho mọi tham số còn lại, nên có thể trao toàn bộ mô hình trực tiếp cho nó.

<!--en:4daae54f-->
### Phân nhóm tham số và bộ tối ưu lai

<!--en:97795973-->
Trên `TinyLM`, việc định tuyến $8$ ma trận khối nội bộ (`qkv`, `proj`, `mlp1`, `mlp2` qua $2$ khối) sang Muon và $22$ tensor còn lại (bảng embedding, các vector LayerNorm, hệ số điều chỉnh và đầu ra dự đoán) sang AdamW sẽ giao $393{,}216$ trên tổng số $470{,}784$ tham số ($84\%$) cho Muon xử lý. Vì Muon chỉ lưu một bộ đệm động lượng trên mỗi tham số thay vì hai mômen như AdamW, bộ tối ưu lai cắt giảm được $42\%$ tổng bộ nhớ trạng thái của bộ tối ưu.

<!--en:058ac43a-->
Tiếp đó ta ghép `Muon` (có suy giảm trọng số tách rời trên các ma trận ẩn 2D) và `AdamW` (không suy giảm trọng số trên các tham số còn lại) thành một bộ tối ưu lai thống nhất thông qua hàm `muon_adamw`:

<!--en:c87b66e2-->
### So sánh với AdamW

<!--en:192729aa-->
Chúng ta đối chuẩn bộ tối ưu lai Muon+AdamW với AdamW tiêu chuẩn qua lưới tốc độ học $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}, 3 \times 10^{-2}, 10^{-1}\}$ cùng $\lambda = 0.1$ trên các ma trận ẩn trong $2{,}000$ bước từ chung bộ trọng số khởi tạo, đo mất mát kiểm định sau mỗi $250$ bước. Trước hết ta chạy phép quét đường cơ sở `adamw` bằng `run_lm`:

<!--en:fda4616d-->
Tiếp theo ta quét bộ tối ưu lai `muon_adamw` trên đúng cùng lưới tốc độ học `lrs` và cùng hạt giống khởi tạo `seed`:

<!--en:bd9a3371-->
Đối chiếu mỗi bộ tối ưu tại tốc độ học có mất mát kiểm định tốt nhất của nó (`best_adamw` và `best_muon`), ta vẽ các đường cong huấn luyện và kiểm định đã làm trơn, đồng thời lập bảng mốc bước mà tại đó mất mát kiểm định tụt xuống dưới $1.6$ nat bên cạnh miền tốc độ học dùng được:

<!--en:08ca519c-->
Trên `TinyLM`, Muon+AdamW tạo cách biệt dẫn trước $>0.1$ nat trên tập kiểm định ngay tại bước $500$, vượt qua ngưỡng $1.6$ nat sớm hơn AdamW ít nhất một mốc đánh giá ($250$ bước) và mở rộng cửa sổ tốc độ học dùng được lên tới $\eta = 3 \times 10^{-2}$ (nơi AdamW kết thúc cao vượt trên $2$ nat vì các gradient hạng $1$ ở đầu kỳ dưới chuẩn hóa từng phần tử có thể mang chuẩn phổ lớn gấp $\sqrt{\min(m, n)}$ lần so với bước cập nhật đã trực giao hóa).

<!--en:425d6803-->
Ở quy mô lớn hơn, lợi thế này thu hẹp lại và ít được đối chứng đầy đủ hơn. Khi chạy trọn lịch tốc độ học, :citet:`Wen.Hall.Ma.ea.2025` đo thấy tỷ lệ tiết kiệm số bước so với AdamW đã tinh chỉnh kỹ thu nhỏ dần khi mô hình phình to, từ khoảng $1.4\times$ ở cỡ $0.1\text{B}$ tham số xuống còn khoảng $1.1\times$ ở cỡ $1.2\text{B}$. Trong các thí nghiệm mở rộng quy mô riêng của mình, :citet:`Liu.Su.Yao.ea.2025` lại báo cáo hiệu quả tính toán gấp khoảng hai lần AdamW. Mô hình nghìn tỷ tham số Kimi K2 được huấn luyện bằng Muon kèm kỹ thuật kẹp logit chú ý :cite:`Kimi.Team.2025`, song không có lượt chạy đối chứng AdamW nào ở kích thước đó để so sánh trực tiếp. Riêng khoản tiết kiệm gần một nửa bộ nhớ trạng thái bộ tối ưu thì luôn giữ nguyên không phụ thuộc vào quy mô.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:79bec545-->
Phép hạ dốc nhất được xác định tương đối theo quả cầu chuẩn dùng để chặn bước cập nhật: quả cầu Euclid $\ell_2$ sinh ra SGD, hình hộp tọa độ $\ell_\infty$ sinh ra phép hạ theo dấu (được Adam làm trơn), còn quả cầu chuẩn phổ $\|\Delta\mathbf{W}\|_2 \le \eta$ sinh ra gradient đã trực giao hóa $-\eta\mathbf{U}\mathbf{V}^\top$, bước đi đồng đều dọc theo mọi phương suy biến hoạt động của toán tử ma trận. **Muon** xấp xỉ $\mathbf{U}\mathbf{V}^\top$ trên bộ đệm động lượng Nesterov của từng ma trận trọng số ẩn 2D thông qua năm bước lặp của đa thức bậc năm Newton–Schulz đã tinh chỉnh ở :eqref:`eq_muon-quintic`, nhân co giãn lượng cập nhật với $0.2\sqrt{\max(m, n)}$ để khớp kích thước bước RMS phần tử của AdamW, và áp dụng suy giảm trọng số tách rời trong khi giao bảng embedding, các vector 1D cùng đầu đọc từ vựng cho AdamW. Trên `TinyLM`, bộ tối ưu lai Muon+AdamW này tăng tốc hội tụ đầu kỳ, duy trì tính ổn định ở tốc độ học cao gấp $3\times$ so với AdamW và cắt giảm $42\%$ bộ nhớ trạng thái của bộ tối ưu.

<!--en:2294243a-->
## Bài tập

<!--en:9a685631-->
1. **Cận phần tử đường chéo và tính duy nhất của bước chuẩn phổ.** Cho $\mathbf{U} \in \mathbb{R}^{m \times r}$ và $\mathbf{V} \in \mathbb{R}^{n \times r}$ có các cột trực chuẩn. Hãy chứng minh rằng $\|\mathbf{U}^\top\mathbf{A}\mathbf{V}\|_2 \le \|\mathbf{A}\|_2$ cùng $|(\mathbf{U}^\top\mathbf{A}\mathbf{V})_{ii}| \le \|\mathbf{A}\|_2$, và xác định điều kiện để nghiệm cực tiểu $\Delta\mathbf{W}^\star = -\eta\mathbf{U}\mathbf{V}^\top$ trong :eqref:`eq_muon-spectral-step` là duy nhất.
   :exlabel:`ex_muon-diagonal-entry`

<!--en:c75f5092-->
1. [code] **RMS cập nhật thực nghiệm và phổ giá trị suy biến.** Hãy gắn mã đo vào `Muon` trên `TinyLM` để theo dõi RMS theo từng phần tử của $\Delta\mathbf{W} / \eta$ xuyên suốt $2{,}000$ bước, đồng thời so sánh phổ giá trị suy biến của một gradient minibatch đơn lẻ $\mathbf{G}_t$ với bộ đệm động lượng $\mathbf{M}_t$ tại bước $0$ và bước $500$.
   :exlabel:`ex_muon-step-size`

<!--en:6560717a-->
1. [code] **Số bước lặp Newton–Schulz và bậc của đa thức.** Hãy so sánh `num_iters` $\in \{1, 3, 5, 10\}$ dùng đa thức bậc năm đã tinh chỉnh ở :eqref:`eq_muon-quintic` với $5$ bước lặp của đa thức bậc ba cổ điển $p(x) = 1.5x - 0.5x^3$ trên `TinyLM`, báo cáo cả mất mát kiểm định lẫn thời gian chạy thực tế mỗi bước.
   :exlabel:`ex_muon-iterations`

<!--en:b648b5d9-->
1. [code] **Vì sao bảng embedding vẫn thuộc về AdamW.**
   :exlabel:`ex_muon-embeddings`
    1. Nếu một ma trận gradient cỡ $m \times n$ là $\mathbf{M}$ chỉ có $r \le n$ hàng khác không độc lập tuyến tính (tương ứng với $r$ token phân biệt xuất hiện trong minibatch), hãy chứng minh rằng mọi hàng đang hoạt động của $\mathbf{U}\mathbf{V}^\top$ đều có chuẩn $\ell_2$ đơn vị bất kể token của hàng đó xuất hiện một lần hay $500$ lần.
    1. Hãy chuyển `token_emb` sang nhóm tham số của Muon trên `TinyLM` và kiểm chứng thực nghiệm rằng chỉ số perplexity kiểm định suy giảm so với khi giữ `token_emb` trong nhóm AdamW.

<!--en:cd9d3531-->
[Thảo luận](https://d2l.discourse.group/t/36764)

<!--en:c6c95b7f-->
Tiền điều kiện ma trận và Muon<br>**hạ dốc nhất trên quả cầu chuẩn · chuẩn phổ và UVᵀ · đa thức bậc năm Newton–Schulz · căn chỉnh RMS · bộ tối ưu lai Muon+AdamW**

<!--en:d7fc58d1-->
::: {.slide title="Ma trận trọng số là toán tử tuyến tính chứ không phải vector phẳng"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:b53781d0-->
- **Sự mù cấu trúc của các phương pháp theo từng phần tử:** SGD, động lượng và AdamW xem $\mathbf{W} \in \mathbb{R}^{m \times n}$ như $mn$ tọa độ rời rạc – xáo trộn vị trí các phần tử của $\mathbf{W}$ không làm bước đi của AdamW thay đổi.

<!--en:f52b4369-->
- **Hình học toán tử ($83.5\%$ của `TinyLM`):** Các ma trận trọng số 2D nội bộ ánh xạ vector kích hoạt tầng $\mathbf{x} \in \mathbb{R}^n \mapsto \mathbf{y} = \mathbf{W}\mathbf{x} \in \mathbb{R}^m$.

<!--en:29776c00-->
- **Câu hỏi trung tâm:** Đâu là hướng hạ dốc nhất khi ta chặn độ dịch chuyển kích hoạt $\Delta\mathbf{y} = \Delta\mathbf{W}\,\mathbf{x}$?

<!--en:861bf260-->
::: {.slide title="Hướng hạ dốc nhất phụ thuộc vào quả cầu chuẩn"}

<!--en:847a5857-->
[Hình học của phép hạ dốc nhất]{.kicker}

<!--en:06b9879f-->
Từ khai triển Taylor bậc nhất $f(\mathbf{x} + \mathbf{d}) \approx f(\mathbf{x}) + \langle\mathbf{g}, \mathbf{d}\rangle$, bước hạ dốc nhất bán kính $\eta > 0$ dưới chuẩn $\|\cdot\|$ giải bài toán (Bernstein và Newhouse, 2024):

<!--en:d499e476-->
- **1. Quả cầu Euclid ($\|\mathbf{d}\|_2 \le \eta$):** Đạt cực tiểu dọc âm gradient $\mathbf{d}^\star = -\eta\,\frac{\mathbf{g}}{\|\mathbf{g}\|_2}$ (hướng đi của **SGD**).

<!--en:0f68f2a3-->
- **2. Hình hộp tọa độ ($\|\mathbf{d}\|_\infty = \max_i |d_i| \le \eta$):** Đẩy mọi tọa độ ra đỉnh góc $\mathbf{d}^\star = -\eta\,\operatorname{sign}(\mathbf{g})$ (**hạ theo dấu**, được làm trơn thành **Adam**).

<!--en:8fd1ec29-->
::: {.slide title="Đo bước nhảy ma trận bằng chuẩn phổ toán tử"}

<!--en:1197854b-->
[Hình học toán tử ma trận]{.kicker}

<!--en:c145343f-->
- **Chuẩn phổ chặn trực tiếp độ dịch kích hoạt:**
  $$\|\Delta\mathbf{W}\,\mathbf{x}\|_2 \le \|\Delta\mathbf{W}\|_2\,\|\mathbf{x}\|_2, \quad \|\Delta\mathbf{W}\|_2 = \sigma_1(\Delta\mathbf{W})$$

<!--en:e77f880f-->
- **SVD so với chuẩn Frobenius:** Với $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$, $\|\mathbf{G}\|_2 = \sigma_1$ đo hệ số kéo giãn cực đại theo phương, trong khi $\|\mathbf{G}\|_F = \sqrt{\sum_i \sigma_i^2}$ thổi phồng một bước trực giao hạng $r=128$ lên gấp $\sqrt{128} \approx 11.3\times$.

<!--en:51faf65e-->
::: {.slide title="Dưới chuẩn phổ, hướng hạ dốc nhất chính là UVᵀ"}

<!--en:f1b01b59-->
[Gradient đã trực giao hóa]{.kicker}

<!--en:44525c27-->
- **Hạ dốc nhất theo chuẩn phổ thay mọi giá trị suy biến hoạt động bằng $1$:**
  $$\Delta\mathbf{W}^\star = \operatorname*{argmin}_{\|\Delta\mathbf{W}\|_2 \le \eta}\; \langle\mathbf{G}, \Delta\mathbf{W}\rangle = -\eta\,\mathbf{U}\mathbf{V}^\top$$

<!--en:669a550c-->
- **Chứng minh qua đối ngẫu vết:** Với $\|\mathbf{A}\|_2 \le 1$, $\langle\mathbf{G}, \mathbf{A}\rangle = \sum_{i=1}^r \sigma_i (\mathbf{U}^\top\mathbf{A}\mathbf{V})_{ii} \ge -\sum_{i=1}^r \sigma_i = -\|\mathbf{G}\|_*$, đạt dấu bằng tại $\mathbf{A} = -\mathbf{U}\mathbf{V}^\top$.

<!--en:88cb1f6d-->
::: {.slide title="Vì sao hạ theo dấu từng phần tử dễ sụp về hạng 1"}

<!--en:3135b2f3-->
[San bằng từng phần tử so với san bằng phổ]{.kicker}

<!--en:3c1b954f-->
- Xét $\mathbf{G} = \begin{bmatrix}3 & 1\\ 1 & 1\end{bmatrix}$ ($\sigma_1 \approx 3.41, \sigma_2 \approx 0.59$):
  - **Euclid ($-\mathbf{G}/\|\mathbf{G}\|_F$):** Giá trị suy biến $(0.99, 0.17)$ bỏ đói phương thứ hai.
  - **Hình hộp tọa độ ($-\operatorname{sign}(\mathbf{G}) = -\mathbf{1}\mathbf{1}^\top$):** Giá trị suy biến $(2.00, 0.00)$ **sụp hẳn về hạng 1**.
  - **Chuẩn phổ ($-\mathbf{U}\mathbf{V}^\top = -\mathbf{I}_2$):** Giá trị suy biến **$(1.00, 1.00)$** bước trọn vẹn dọc mọi mode đặc trưng trực giao.

<!--en:a79a30f8-->
::: {.slide title="Ba hình học chuẩn và mối liên hệ với Shampoo"}

<!--en:18db82cd-->
[Thống nhất các bộ tiền điều kiện]{.kicker}

<!--en:22e5bdca-->
| Ràng buộc chuẩn lên cập nhật | Hướng dốc nhất | Mức giảm tuyến tính hóa | Nhóm tham số phù hợp |

<!--en:4e1b7052-->
| **Euclid ($\|\mathbf{d}\|_2 \le \eta$)** | $-\eta\,\mathbf{g}/\|\mathbf{g}\|_2$ | $\eta\,\|\mathbf{g}\|_2$ | Vector phi cấu trúc (SGD) |

<!--en:ce778d11-->
| **Hình hộp tọa độ ($\|\mathbf{d}\|_\infty \le \eta$)** | $-\eta\,\operatorname{sign}(\mathbf{g})$ | $\eta\,\|\mathbf{g}\|_1$ | Bảng embedding, chuẩn hóa/hệ số điều chỉnh 1D, đầu đọc (AdamW) |

<!--en:5f8f20a8-->
| **Chuẩn phổ ($\|\Delta\mathbf{W}\|_2 \le \eta$)** | $-\eta\,\mathbf{U}\mathbf{V}^\top$ | $\eta\,\|\mathbf{G}\|_* = \eta\sum_i \sigma_i$ | Ma trận chiếu ẩn 2D dày đặc (Muon) |

<!--en:dab4bb0b-->
- **Muon là Shampoo không trí nhớ:** **Shampoo** (Gupta và cộng sự, 2018) tích lũy ma trận Gram trái và phải $\mathbf{L}_t = \sum_{s \le t}\mathbf{G}_s\mathbf{G}_s^\top$ cùng $\mathbf{R}_t = \sum_{s \le t}\mathbf{G}_s^\top\mathbf{G}_s$ để tiền điều kiện theo $\mathbf{L}_t^{-1/4}\mathbf{G}_t\mathbf{R}_t^{-1/4}$. Khi tính trên một ma trận đơn lẻ $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$:
  $$(\mathbf{G}\mathbf{G}^\top)^{-1/4}\,\mathbf{G}\,(\mathbf{G}^\top\mathbf{G})^{-1/4} = \mathbf{U}\boldsymbol{\Sigma}^{-1/2}\mathbf{U}^\top \cdot \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top \cdot \mathbf{V}\boldsymbol{\Sigma}^{-1/2}\mathbf{V}^\top = \mathbf{U}\mathbf{V}^\top$$

<!--en:0dd6c57f-->
::: {.slide title="Trực giao hóa không cần SVD: các đa thức ma trận bậc lẻ"}

<!--en:90ef9d24-->
[Phép lặp Newton–Schulz]{.kicker}

<!--en:d65255f4-->
- **Đa thức ma trận bậc lẻ bảo toàn các vector suy biến:** Với $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ và $\mathbf{A} = \mathbf{X}\mathbf{X}^\top = \mathbf{U}\boldsymbol{\Sigma}^2\mathbf{U}^\top$:
  $$p(\mathbf{X}) = (a\mathbf{I} + b\mathbf{A} + c\mathbf{A}^2)\mathbf{X} = \mathbf{U}\,p(\boldsymbol{\Sigma})\,\mathbf{V}^\top$$

<!--en:3cc3ded6-->
- **Quy trình hai bước trên GPU:**
  1. Chuẩn hóa $\mathbf{X}_0 = \mathbf{G} / (\|\mathbf{G}\|_F + \epsilon)$ để mọi $\sigma_i \in [0, 1]$.
  2. Lặp $\mathbf{X}_{k+1} = p(\mathbf{X}_k)$ đúng $5$ bước nhân ma trận nhanh để $p^{(5)}(\sigma_i) \approx 1$.

<!--en:4e979f50-->
::: {.slide title="Đa thức Newton–Schulz bậc năm đã tinh chỉnh của Jordan và cộng sự"}

<!--en:e4128d7a-->
[Đánh đổi tiệm cận chính xác lấy tốc độ 5 bước]{.kicker}

<!--en:0a704b16-->
- Đa thức bậc ba cổ điển $p(x) = 1.5x - 0.5x^3$ hội tụ tiệm cận về $1$, nhưng độ dốc nhỏ tại gốc ($p'(0) = 1.5$, nên $1.5^5 \approx 7.6$) nâng các giá trị suy biến nhỏ quá chậm sau $5$ bước lặp.

<!--en:1aa93dc7-->
- **Đa thức bậc năm tinh chỉnh của Muon** (Jordan và cộng sự, 2024) cực đại hóa độ dốc tại gốc $p'(0) = 3.4445$ (khuếch đại $3.4445^5 \approx 485\times$):
  $$p(x) = 3.4445\,x - 4.7750\,x^3 + 2.0315\,x^5$$

<!--en:8b9c617b-->
- Sau $5$ bước lặp, mọi giá trị suy biến thuộc đoạn $[0.0015, 1]$ đều đáp gọn vào dải **$[0.68, 1.13]$**.

<!--en:5438a9aa-->
::: {.slide title="Lập trình Newton–Schulz và chi phí FLOP"}

<!--en:ea34d214-->
[Trực giao hóa nhanh trên GPU]{.kicker}

<!--en:bf01a058-->
- **Chuyển vị ma trận cao ($m > n$):** Khi $m > n$, ta chuyển vị $\mathbf{X} \leftarrow \mathbf{M}^\top$ để ma trận Gram $\mathbf{A} = \mathbf{X}\mathbf{X}^\top$ luôn mang kích thước nhỏ hơn là $\min(m,n) \times \min(m,n)$.

<!--en:1b2e0861-->
- **Chi phí FLOP phụ trội không đáng kể ở quy mô lớn:**
  - Với ma trận $m \times n$ ($m \le n$) và cỡ batch theo token $B$, $5$ bước Newton–Schulz tốn $5(4m^2 n + 2m^3)$ FLOP so với $6mnB$ FLOP của lượt truyền xuôi + truyền ngược.
  - Tỷ lệ phụ trội cỡ $\sim \frac{5m}{B}$: **$<1\%$** ở cỡ batch vận hành thực tế ($B \sim 5 \times 10^5$ token) và $\sim 12\%$ trên `TinyLM` ($m = 128, B = 4{,}096$).

<!--en:40019407-->
::: {.slide title="Sự gom phẳng phổ giá trị suy biến dưới phép lặp Newton–Schulz"}

<!--en:3aff906a-->
[San phẳng phổ suy biến]{.kicker}

<!--en:8abffa1c-->
- Áp `newton_schulz` lên ma trận Gauss $\mathbf{G}$ cỡ $96 \times 64$ (có các giá trị suy biến chuẩn hóa trải trên $[0.02, 0.22]$) cho thấy phổ co cụm rất nhanh:
  - **$k = 1$:** Được nâng lên tối đa $3.44\times$.
  - **$k = 3$:** Toàn bộ phổ nén gọn vào $[0.68, 1.20]$.
  - **$k = 5$:** San phẳng vào $[0.68, 1.13]$.

<!--en:549e8cc9-->
- **Tự động hãm nhiễu tích hợp sẵn:** Mọi giá trị suy biến ở đuôi phổ nằm dưới $0.15\%$ của $\|\mathbf{G}\|_F$ ($0.68 / 3.4445^5 \approx 0.0014$) vẫn giữ giá trị nhỏ thay vì bị khuếch đại vọt lên $1$.

<!--en:5b4296f8-->
::: {.slide title="Công thức cập nhật Muon hoàn chỉnh và căn chỉnh RMS phần tử"}

<!--en:e14d8b60-->
[Khớp thang tốc độ học với AdamW]{.kicker}

<!--en:e129c287-->
- **Cập nhật Muon ($\beta = 0.95$, Liu và cộng sự, 2025):**
  $$\mathbf{W}_{t+1} = (1-\eta\lambda)\mathbf{W}_t - 0.2\eta\sqrt{\max(m,n)}\;\mathrm{NS}_5(\mathbf{G}_t + \beta\mathbf{M}_t)$$

<!--en:408df713-->
- **Vì sao lấy trung bình động lượng trước khi qua $\mathrm{NS}_5$?** Giúp chắt lọc các phương suy biến bền bỉ qua $20$ bước trước khi đưa vào phép trực giao hóa phi tuyến.

<!--en:8b31d973-->
- **Vì sao nhân $0.2\sqrt{\max(m, n)}$?** Vì $\text{RMS}(\mathbf{U}\mathbf{V}^\top) = 1/\sqrt{\max(m,n)}$, hệ số nhân này đặt RMS phần tử của bước đi bằng **$0.2\,\eta$**, khớp với AdamW để cả hai dùng chung $\eta$ và $\lambda$.

<!--en:757b8914-->
::: {.slide title="Lập trình Muon từ đầu"}

<!--en:a4fbb6b9-->
[Lập trình mã nguồn]{.kicker}

<!--en:57287f91-->
`Muon` chỉ lưu **một bộ đệm động lượng (`buf`) trên mỗi tham số**, bằng đúng một nửa trạng thái bộ tối ưu của AdamW:

<!--en:184a948b-->
::: {.slide title="Phân chia tham số: bộ tối ưu lai Muon + AdamW"}

<!--en:493c4f4c-->
[Kiến trúc lai]{.kicker}

<!--en:8fcdee72-->
- Hình học chuẩn phổ gắn riêng với các phép biến đổi tuyến tính dày đặc nối giữa các vector kích hoạt liên tục:
  - **Định tuyến sang Muon ($8$ tensor, $393{,}216$ tham số, $83.5\%$):** Toàn bộ ma trận khối 2D nội bộ (`qkv`, `proj`, `mlp1`, `mlp2` ở cả hai khối Transformer), kèm suy giảm trọng số tách rời $\lambda = 0.1$.
  - **Định tuyến sang AdamW ($22$ tensor, $77{,}568$ tham số, $16.5\%$):** Bảng tra cứu embedding của token/vị trí, hệ số điều chỉnh 1D và hệ số LayerNorm cùng đầu đọc từ vựng `head` ($\lambda = 0$).

<!--en:2183e6e8-->
- **Giảm 42% bộ nhớ trạng thái bộ tối ưu:** Lưu 1 bộ đệm cho $83.5\%$ tham số và 2 bộ đệm cho $16.5\%$ tham số chỉ tốn trung bình $0.835(1) + 0.165(2) = 1.165$ bộ đệm/tham số thay vì $2.0$ (chỉ bằng $58\%$ bộ nhớ trạng thái của AdamW).

<!--en:b3f612d1-->
::: {.slide title="Đối chuẩn Muon + AdamW so với AdamW trên TinyLM"}

<!--en:6a8b4076-->
[Quỹ đạo huấn luyện và kiểm định]{.kicker}

<!--en:6b52c6b0-->
- Quét cả `AdamW` lẫn bộ tối ưu lai `Muon + AdamW` qua $\eta \in \{10^{-3}, 3{\times}10^{-3}, 10^{-2}, 3{\times}10^{-2}, 10^{-1}\}$ ($\lambda = 0.1$ trên các ma trận ẩn, $2{,}000$ bước từ cùng trọng số khởi tạo):
  - **Tiến nhanh ở đầu kỳ:** Tại bước $500$, Muon+AdamW dẫn trước về mất mát kiểm định **$>0.10$ nat** (khoảng $1.7$–$1.75$ so với $1.88$ nat).
  - **Chạm ngưỡng sớm hơn:** Băng qua mốc mất mát kiểm định $1.60$ nat **sớm hơn ít nhất $250$ bước** so với AdamW.

<!--en:dc723930-->
::: {.slide title="Ổn định ở tốc độ cao: Muon+AdamW học tốt ở tốc độ học cao gấp 3×"}

<!--en:ad21732d-->
[Miền tốc độ học dùng được]{.kicker}

<!--en:9d986920-->
- **Quét tốc độ học trên AdamW:**
  - Tại $\eta = 0.03$ (cao gấp $3\times$ đỉnh cửa sổ dùng được của nó là $\eta = 0.01$), AdamW chững lại trên $2.4$ nat vì các bước cập nhật dấu hạng 1 ở đầu kỳ mang chuẩn phổ lớn gấp $\sqrt{\min(m,n)} \approx 11\times$ so với bước cập nhật đã trực giao hóa có cùng RMS phần tử.

<!--en:921a2dde-->
- **Quét trên bộ tối ưu lai Muon + AdamW:**
  - Nhờ khóa chặt chuẩn phổ của mọi cập nhật ma trận ẩn, bộ tối ưu lai vẫn huấn luyện tốt tại $\eta = 0.03$ (mất mát kiểm định khoảng $1.67$), mở rộng biên trên của cửa sổ tốc độ học thêm $3\times$.

<!--en:8b35c6c5-->
::: {.slide title="Mở rộng Muon lên tiền huấn luyện dài hạn và kỹ thuật QK-Clip"}

<!--en:e52359b6-->
[Lưu ý cho tiền huấn luyện chân trời dài]{.kicker}

<!--en:5cd76a59-->
- **Tỷ lệ giảm số bước thu hẹp dần theo kích thước: từ ≈1.4× ở 0.1B xuống ≈1.1× ở 1.2B tham số (Wen và cộng sự, 2025).** Kimi K2 (1T, 2025) huấn luyện bằng Muon mà không có lượt chạy AdamW đối chứng. Các đợt chạy dài cần hai chốt bảo vệ:

<!--en:43e4deb9-->
- **1. Bắt buộc bật suy giảm trọng số tách rời ($\lambda > 0$):** Vì $\mathrm{NS}_5$ luôn chuẩn hóa các giá trị suy biến về $\sim 1$ ở mọi bước, chuẩn trọng số $\|\mathbf{W}\|_F$ sẽ phình lên vô hạn nếu thiếu phép co $(1-\eta\lambda)$.

<!--en:8e631e30-->
- **2. Kẹp song tuyến tính QK-Clip:** Logit chú ý $\mathbf{q}^\top\mathbf{k} = \mathbf{x}^\top\mathbf{W}_Q^\top\mathbf{W}_K\mathbf{x}$ là tích của hai ma trận; co giãn lại $\mathbf{W}_Q, \mathbf{W}_K$ mỗi khi logit cực đại vượt $100$ giúp ngăn bão hòa softmax.

<!--en:3ef29bd6-->
::: {.slide title="Kiểm tra khái niệm: chuẩn phổ, đa thức bậc năm và thang RMS"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:8e74b271-->
Tính kết quả số chính xác cho từng câu hỏi thiết kế Muon sau:

<!--en:3b5d9f15-->
1. **Khớp RMS theo từng phần tử:** Với ma trận MLP đầu tiên $\mathbf{W} \in \mathbb{R}^{512 \times 128}$ của `TinyLM`, chuẩn Frobenius và RMS theo phần tử của một ma trận trực giao chính xác $\mathbf{U}\mathbf{V}^\top \in \mathbb{R}^{512 \times 128}$ bằng bao nhiêu, và thừa số nhân $0.2\sqrt{\max(512, 128)}$ biến giá trị RMS phần tử đó thành bao nhiêu?

<!--en:aab193ca-->
2. **Vì sao bảng embedding vẫn giao cho AdamW:** Giả sử một minibatch chứa token $A$ tới $500$ lần và chỉ chứa token $B$ một lần, khiến ma trận gradient embedding $\mathbf{G}$ có hai hàng khác không trực giao nhau $\mathbf{g}_A \perp \mathbf{g}_B$ với $\|\mathbf{g}_A\|_2 = 500\,\|\mathbf{g}_B\|_2$. Phép trực giao hóa chính xác $\mathbf{U}\mathbf{V}^\top$ tác động gì lên hai hàng đó, và AdamW xử lý khác đi thế nào?

<!--en:80584480-->
3. **Tầm với của Newton–Schulz 3 bước so với 5 bước:** Biết độ dốc tại gốc của đa thức bậc năm là $p'(0) = 3.4445$, một giá trị suy biến đã chuẩn hóa $\sigma / \|\mathbf{G}\|_F$ phải lớn tối thiểu bao nhiêu để vươn tới mốc $0.68$ sau $3$ bước lặp so với sau $5$ bước lặp?

<!--en:de3e4419-->
::: {.slide title="Kiểm tra khái niệm: chuẩn phổ, đa thức bậc năm và thang RMS (đáp án)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:d475a1b7-->
1. $\mathbf{U}\mathbf{V}^\top$ có $\min(512, 128) = 128$ giá trị suy biến đơn vị, nên $\|\mathbf{U}\mathbf{V}^\top\|_F = \sqrt{128}$ trải trên $512 \times 128 = 65{,}536$ phần tử, cho ra RMS phần tử bằng $\sqrt{\frac{128}{512 \times 128}} = \frac{1}{\sqrt{512}} \approx 0.0442$. Nhân thêm $0.2\sqrt{512} \approx 4.525$ đưa RMS theo từng phần tử về đúng **$0.2$**.

<!--en:c5cbd933-->
2. Cả hai hàng đang hoạt động của $\mathbf{U}\mathbf{V}^\top$ đều nhận chuẩn $\ell_2$ bằng một (trói buộc hướng cập nhật của token hiếm và token phổ biến trên toàn bộ từ vựng với nhau), trong khi AdamW chuẩn hóa độc lập từng phần tử trên mỗi hàng theo EMA lịch sử riêng của nó $\sqrt{\hat{v}_{t,ij}}$.

<!--en:b66c8e38-->
3. Ba bước chỉ khuếch đại các giá trị nhỏ tối đa $3.4445^3 \approx 40.9$ lần, đòi hỏi $\sigma/\|\mathbf{G}\|_F \ge 0.68/40.9 \approx$ **$1.66\%$**; năm bước khuếch đại tới $3.4445^5 \approx 485$ lần, vươn sâu xuống tận **$0.14\%$**.

<!--en:cdd0014a-->
::: {.slide title="Tóm tắt: quả cầu chuẩn, Newton–Schulz và Muon"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:6e132752-->
| Khái niệm / thành phần | Công thức toán học | Tính chất tính toán / bộ nhớ | Vai trò trong học sâu |

<!--en:cfebe371-->
| **Hạ dốc nhất theo chuẩn phổ** | $\operatorname*{argmin}_{\|\Delta\mathbf{W}\|_2 \le \eta}\langle\mathbf{G}, \Delta\mathbf{W}\rangle = -\eta\,\mathbf{U}\mathbf{V}^\top$ | Đưa mọi giá trị suy biến hoạt động của $\mathbf{G}$ về $1$; giảm $\eta\|\mathbf{G}\|_*$ | Chặn độ dịch kích hoạt xấu nhất $\|\Delta\mathbf{W}\mathbf{x}\|_2 / \|\mathbf{x}\|_2 \le \eta$ |

<!--en:d6207780-->
| **Đa thức bậc năm Newton–Schulz** | $p(\mathbf{X}) = 3.4445\mathbf{X} - 4.7750\mathbf{A}\mathbf{X} + 2.0315\mathbf{A}^2\mathbf{X}$ | $5$ bước nhân ma trận nâng $\sigma/\|\mathbf{G}\|_F \ge 0.15\%$ vào $[0.68, 1.13]$ | Xấp xỉ $\mathbf{U}\mathbf{V}^\top$ trên GPU với chi phí phụ trội $\sim 5m/B < 1\%$ FLOP |

<!--en:6394cbe8-->
| **Cập nhật và thang đo Muon** | $\mathbf{W}_{t+1} = (1-\eta\lambda)\mathbf{W}_t - 0.2\eta\sqrt{\max(m,n)}\,\mathrm{NS}_5(\mathbf{G}_t+\beta\mathbf{M}_t)$ | $1$ bộ đệm động lượng mỗi ma trận ($\beta = 0.95$); RMS phần tử $\approx 0.2\eta$ | Dùng chung $\eta$ và $\lambda$ trực tiếp với AdamW; giảm $42\%$ bộ nhớ trạng thái |

<!--en:9496eb5e-->
| **Bộ tối ưu lai Muon + AdamW** | Muon cho ma trận ẩn 2D ($84\%$); AdamW cho emb/head/1D ($16\%$) | Trần tốc độ học ổn định cao hơn $3\times$ trên `TinyLM`; ít hơn $\approx 1.4\times$ bước ở 0.1B, $\approx 1.1\times$ ở 1.2B | Đi kèm suy giảm trọng số tách rời $\lambda > 0$ (và QK-Clip ở quy mô cực lớn) |
