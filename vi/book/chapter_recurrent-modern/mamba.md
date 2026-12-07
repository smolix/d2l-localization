<!--en:74dd50bf-->
# Mô hình không gian trạng thái có chọn lọc

<!--en:71a1a449-->
Tầng S4D của :numref:`sec_ssm` đối xử hệt nhau với mọi token nằm ở cùng độ trễ $k$: một đầu vào từ $k$ bước trước luôn đóng góp vào đầu ra hiện tại với trọng số tích chập cố định $K_k$, bất kể đầu vào đó là danh từ then chốt của đoạn văn hay chỉ là một dấu phẩy. Ngôn ngữ tự nhiên đòi hỏi *sự chọn lọc dựa trên nội dung*: phần lớn các token có thể nhanh chóng bỏ qua, trong khi một vài token quan trọng phải được ghi thật mạnh và lưu giữ suốt hàng trăm bước tại những vị trí thay đổi tùy theo từng câu. Liệu một mô hình không gian trạng thái có thể tự quyết định, trên từng token một, thông tin nào cần giữ lại và giữ trong bao lâu hay không?

<!--en:3df61953-->
Hai mô hình từ các mục trước mỗi bên đã nắm giữ một nửa câu trả lời:

<!--en:d6694381-->
- `MinGRU` (:numref:`sec_linear-recurrence`) tính cổng suy giảm trực tiếp từ token đầu vào hiện tại, nên có thể giữ chặt một token rồi ghi đè ngay ở token kế tiếp, nhưng các cổng của nó khởi đầu với chu kỳ bán rã chỉ một bước và mỗi kênh chỉ lưu giữ một trạng thái vô hướng đơn lẻ.

<!--en:f8e4f3e1-->
- `S4D` (:numref:`sec_ssm`) khởi đầu với các chu kỳ bán rã trải rộng từ $1$ đến $\sim 700$ bước trên $N$ trạng thái cho mỗi kênh, nhưng động lực học của nó lại bất biến theo thời gian.

<!--en:c765368b-->
Các mô hình không gian trạng thái *có chọn lọc* (selective state space models), được giới thiệu cùng kiến trúc Mamba bởi :citet:`Gu.Dao.2023`, hợp nhất cả hai thế mạnh đó: cỡ bước $\Delta_t$ của mô hình SSM rời rạc hóa, cùng với vector ghi $\mathbf{B}_t$ và vector đọc $\mathbf{C}_t$, trở thành hàm phụ thuộc vào đầu vào hiện tại $\mathbf{x}_t$. Đưa $\Delta_t \to 0$ sẽ đóng băng trạng thái và phớt lờ một token đệm không mang thông tin; đặt $\Delta_t$ lớn sẽ ghi một token nổi bật vào bộ nhớ đồng thời làm suy giảm nội dung lưu trước đó. Vì động lực học giờ đây biến thiên theo từng bước, phép tích chập qua FFT không còn áp dụng được nữa, nhưng phép quét kết hợp song song của :numref:`sec_linear-recurrence` vẫn huấn luyện tầng này chỉ trong $O(\log_2 T)$ vòng. Dưới đây chúng ta đánh giá `S4D` và `MinGRU` trên bài toán sao chép có chọn lọc, chứng minh rằng một SSM chọn lọc 1 trạng thái tương đương chính xác về mặt toán học với cổng của `MinGRU`, xây dựng `SelectiveSSM` và `Mamba` kèm phép quét ngược tùy chỉnh tiết kiệm bộ nhớ (`adjoint_scan`), khảo sát cách một tầng Mamba sau huấn luyện điền thông tin vào trạng thái và đánh giá nó trên WikiText-103 mức byte.

<!--en:f8143667-->
## Sao chép có chọn lọc

<!--en:7291086b-->
Chuẩn đánh giá *sao chép có chọn lọc* (selective copying) tổng hợp của :citet:`Gu.Dao.2023` cô lập khả năng lưu giữ phụ thuộc nội dung (:numref:`fig_selective_copy`). Trong thiết lập của chúng ta, mỗi chuỗi gồm $1{,}024$ token đệm (`0`), bên trong chèn $4$ ký hiệu được đánh dấu (rút ngẫu nhiên đều từ các token `2..9`) tại những vị trí *ngẫu nhiên*, theo sau là $4$ token truy vấn (`1`) đặt ở cuối chuỗi. Tại token truy vấn thứ $j$, mô hình phải xuất ra đúng ký hiệu được đánh dấu thứ $j$ theo thứ tự xuất hiện (độ chính xác đoán ngẫu nhiên là $1/8 = 0.125$). Vì vị trí các ký hiệu thay đổi ngẫu nhiên từ chuỗi này sang chuỗi khác, mọi bộ lọc bất biến theo thời gian chỉ đánh trọng số đầu vào dựa trên độ trễ $T - s$ chắc chắn sẽ thất bại.

<!--en:07424092-->
![Tác vụ sao chép có chọn lọc. Một vài ký hiệu được đánh dấu (tô màu) nằm rải rác giữa các token đệm (xám) tại những vị trí thay đổi qua từng chuỗi; tại các token truy vấn, mô hình phải xuất ra lại các ký hiệu đó theo đúng thứ tự.](../img/mdl-modernrnn-selective-copy.svg)

<!--en:6f064d9f-->
Để đánh giá các mô hình trên bài toán sao chép có chọn lọc, `train_copy` huấn luyện mạng trong 1500 bước bằng Adam (`lr=3e-3`, kích thước batch 64) thông qua `d2l.train_queries` rồi đo độ chính xác truy vấn trên 1024 chuỗi kiểm tra mới:

<!--en:dd4944da-->
Hàm bọc `copy_runs` huấn luyện `num_runs=2` hạt giống độc lập cho một kiến trúc, in số lượng tham số cùng độ chính xác kiểm tra rồi trả về các mô hình đã huấn luyện:

<!--en:24462ae2-->
Trước hết ta đối chiếu các mô hình `d2l.SeqLM` hai khối ở độ rộng $d = 48$ khi dùng `d2l.S4D` bất biến theo thời gian so với `d2l.MinGRU` chọn lọc theo đầu vào làm bộ trộn chuỗi:

<!--en:ecb89d7b-->
Đúng như dự báo, `S4D` bất biến theo thời gian giậm chân gần mức ngẫu nhiên ($\le 0.20$), trong khi `minGRU` chọn lọc theo đầu vào đạt từ khoảng $0.75$ đến $0.95$ tùy lần chạy. Hãy chú ý vì sao `minGRU` lại thành công ở đây mặc dù xuất phát với chu kỳ bán rã cổng chỉ một bước (vốn từng thất bại hoàn toàn trên bài toán truy hồi độ trễ cố định 1000 bước trong :numref:`sec_ssm`): ở bài toán sao chép có chọn lọc, đôi lúc các ký hiệu được đánh dấu tình cờ rơi xuống ngay sát các token truy vấn, cung cấp những tín hiệu gradient tầm ngắn dạy dần các cổng cách giữ ký hiệu qua những khoảng token đệm ngày càng dài hơn (Bài tập :exref:`ex_mamba-short-memories`).

<!--en:c7b30ca8-->
## Động lực học có chọn lọc

<!--en:13ac8514-->
### Cỡ bước phụ thuộc đầu vào

<!--en:d15b8501-->
Chúng ta xây dựng mô hình SSM chọn lọc qua hai bước. Trước tiên, hãy xét một kênh đơn lẻ chỉ có một trạng thái ($N = 1$) ở tốc độ $\lambda = -1$ dưới phép giữ bậc không (:numref:`subsec_zoh`): $h_t = e^{-\Delta} h_{t-1} + (1 - e^{-\Delta}) x_t$. Thay vì coi $\Delta$ là tham số cố định, ta tính $\Delta_t = \textrm{softplus}(s_t) = \log(1 + e^{s_t}) > 0$ từ phép chiếu tuyến tính $s_t = \mathbf{w}^\top \mathbf{x}_t + b$ của token hiện tại. Lấy hàm mũ của $-\Delta_t$ cho một đồng nhất thức đại số chính xác:

<!--en:1e1018f9-->
Đặt $z_t = \sigma(-s_t)$ sẽ biến công thức cập nhật ZOH thành $h_t = z_t h_{t-1} + (1 - z_t) x_t$, trùng khớp hoàn toàn với tổ hợp lồi của `MinGRU` (:numref:`subsec_mingru`, Định lý 1 của :citet:`Gu.Dao.2023`). Khi một token đệm tạo ra $s_t = -4.6$, ta có $\Delta_t \approx 0.01$ và $z_t = 0.99$ (giữ lại $99\%$ trạng thái, chu kỳ bán rã 69 bước); khi một ký hiệu đánh dấu tạo ra $s_t = 2$, ta có $\Delta_t \approx 2.1$ và $z_t \approx 0.12$ (ghi đè trạng thái bằng ký hiệu mới). Việc tham số hóa cổng thông qua $\Delta_t = \textrm{softplus}(s_t)$ cũng giúp kế thừa ngay phép khởi tạo đa thang thời gian của S4D: chọn hệ số điều chỉnh $b$ sao cho $\textrm{softplus}(b) \in [0.001, 0.1]$ sẽ đưa cổng khởi đầu ngay ở các chu kỳ bán rã từ $7$ đến $693$ bước, và quan trọng hơn cả, một cỡ bước kênh duy nhất $\Delta_{t,c}$ có thể điều khiển đồng thời cả $N$ trạng thái mang các tốc độ riêng biệt $\lambda_1, \ldots, \lambda_N$.

<!--en:b5f04c69-->
### Vector ghi và vector đọc

<!--en:3bac1b6d-->
Bây giờ hãy cấp cho mỗi kênh trong số $H$ kênh của tầng ($H = 2d$ trong Mamba) một vector trạng thái $N$ chiều $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$ với các tốc độ $\boldsymbol{\lambda} = (\lambda_1, \ldots, \lambda_N)^\top$ được khởi tạo bằng $(-1, \ldots, -N)^\top$. Từ đầu vào $H$ chiều hiện tại $\mathbf{x}_t$, tầng tính các cỡ bước theo từng kênh $\boldsymbol{\Delta}_t \in \mathbb{R}_+^H$ cùng với hướng ghi dùng chung $\mathbf{B}_t \in \mathbb{R}^N$ và hướng đọc dùng chung $\mathbf{C}_t \in \mathbb{R}^N$:

<!--en:6dcae741-->
Khi đó, mỗi kênh $c \in \{1, \ldots, H\}$ cập nhật $N$ trạng thái của mình và đọc ra đầu ra tương ứng theo công thức:

<!--en:e9179c3d-->
![Một bước của mô hình SSM có chọn lọc. Từ đầu vào $\mathbf{x}_t$ gồm $H$ kênh, ba phép chiếu tính các cỡ bước $\boldsymbol{\Delta}_t$ (mỗi kênh một giá trị), vector ghi $\mathbf{B}_t$ và vector đọc $\mathbf{C}_t$ (mỗi vector có độ dài $N$). Hàng $c$ của ma trận trạng thái cỡ $H \times N$ suy giảm theo $e^{\Delta_{t,c}\boldsymbol{\lambda}}$ và nhận thêm $\Delta_{t,c}\, x_{t,c}\, \mathbf{B}_t$; đầu ra $y_{t,c}$ đọc hàng đó bằng $\mathbf{C}_t$ rồi cộng thêm số hạng nối tắt $D_c\, x_{t,c}$.](../img/mdl-modernrnn-selective-ssm.svg)

<!--en:5947f02d-->
:numref:`fig_selective_ssm` chỉ rõ nơi ba phép chiếu tác động: $\boldsymbol{\Delta}_t$ co giãn các hàng của ma trận trạng thái (mỗi hàng ứng với một kênh), trong khi $\mathbf{B}_t$ và $\mathbf{C}_t$ tác động dọc theo các cột và được chia sẻ chung cho toàn bộ các kênh. Theo đúng :citet:`Gu.Dao.2023`, :eqref:`eq_selective_ssm` giữ nguyên hệ số suy giảm ZOH chính xác $e^{\Delta_{t,c}\boldsymbol{\lambda}}$ đồng thời xấp xỉ trọng số đầu vào ZOH $(e^{\Delta\lambda} - 1)/\lambda$ bằng trọng số Euler bậc nhất $\Delta_{t,c}$ (hai đại lượng khớp nhau khi $\Delta|\lambda| \ll 1$ và cho phép các bước lớn $\Delta_{t,c}$ ghi với trọng số vượt quá $1/|\lambda|$; xem Bài tập :exref:`ex_mamba-approximate-write`). Kích thước của mọi đại lượng trong :eqref:`eq_selective_ssm` được tóm tắt trong bảng sau:

<!--en:46679d73-->
| Đại lượng | Kích thước | Được tính từ |

<!--en:2e3f1cfe-->
| đầu vào $\mathbf{x}_t$ | $H$ | đầu vào của tầng tại bước $t$ |

<!--en:835819c6-->
| cỡ bước $\boldsymbol{\Delta}_t$ | $H$, mỗi kênh một giá trị | $\mathbf{x}_t$, thông qua ma trận phân tích hạng $R$ là $\mathbf{W}_\Delta \in \mathbb{R}^{H \times H}$ |

<!--en:5eddf2e4-->
| vector ghi và đọc $\mathbf{B}_t$, $\mathbf{C}_t$ | mỗi vector dài $N$, dùng chung cho mọi kênh | $\mathbf{x}_t$, thông qua $\mathbf{W}_B, \mathbf{W}_C \in \mathbb{R}^{N \times H}$ |

<!--en:10a71d35-->
| các tốc độ $\boldsymbol{\lambda}$ | $N$ giá trị mỗi kênh | tham số học được khởi tạo bằng $-1, \ldots, -N$ |

<!--en:f54727a9-->
| trạng thái $\mathbf{h}_t^{(1)}, \ldots, \mathbf{h}_t^{(H)}$ | $H \times N$ | hệ thức truy hồi :eqref:`eq_selective_ssm` |

<!--en:0a63a890-->
| đầu ra $\mathbf{y}_t$ | $H$ | phép đọc ra với $\mathbf{C}_t$ cộng số hạng nối tắt $D_c x_{t,c}$ |

<!--en:11df5dd5-->
## Tầng Mamba

<!--en:7838f754-->
### Phép chiếu, tích chập và cổng

<!--en:dd8885ff-->
Khối `Mamba` :cite:`Gu.Dao.2023` bọc mô hình SSM chọn lọc bên trong các phép chiếu trộn kênh, một tầng tích chập nhân quả theo chiều sâu độ rộng 4 và một cổng đầu ra nhân tính kiểu SwiGLU (:numref:`fig_mamba_block`):

<!--en:11710b31-->
1. Phép chiếu đầu vào $\mathbf{W}_\textrm{in}$ mở rộng đầu vào $d$ chiều thành hai nhánh có độ rộng $H = 2d$.

<!--en:68104803-->
2. Nhánh thứ nhất đi qua tầng tích chập nhân quả theo chiều sâu độ rộng 4 và hàm kích hoạt SiLU trước khi tiến vào SSM chọn lọc, cho phép $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$ đặt điều kiện trên một cửa sổ cục bộ 4 token thay vì một token đơn lẻ bị cô lập.

<!--en:9b3c8a18-->
3. Đầu ra của SSM được nhân theo từng phần tử với SiLU của nhánh thứ hai rồi chiếu trở về độ rộng $d$ qua $\mathbf{W}_\textrm{out}$.

<!--en:fde4c352-->
4. Để tiết kiệm tham số, $\mathbf{W}_\Delta \in \mathbb{R}^{H \times H}$ được phân tích nhân tử qua nút cổ chai có hạng $R = \lceil d / 16 \rceil$.

<!--en:ce92a697-->
![Tầng Mamba. Đầu vào được chiếu sang hai nhánh có độ rộng $H = 2d$; một nhánh đi qua tích chập nhân quả ngắn, hàm SiLU và SSM chọn lọc nơi cỡ bước cùng các vector ghi và đọc được tính trực tiếp từ đầu vào nhánh đó; nhánh còn lại đi qua hàm SiLU để đóng mở cổng cho kết quả. Phép chiếu cuối cùng đưa đầu ra trở về độ rộng $d$.](../img/mdl-modernrnn-mamba-block.svg)

<!--en:7f9cb1aa-->
### Huấn luyện bằng phép quét

<!--en:b56096ab-->
Vì :eqref:`eq_selective_ssm` vẫn là hệ thức truy hồi affine $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$ trên trạng thái cỡ $H \times N$ tại mỗi bước, hàm `d2l.linear_scan` tính được toàn bộ $T$ trạng thái một cách song song. Tuy nhiên, việc mở rộng trạng thái lên $H \times N$ con số trên mỗi token làm bộ nhớ kích hoạt tăng gấp $2N$ lần: nếu lấy vi phân ngây thơ xuyên qua $\lceil \log_2 T \rceil$ vòng của phép quét nhân đôi, hệ thống phải giữ lại $\sim 2\lceil \log_2 T \rceil$ tensor có kích thước $(B, T, H, N)$ (đã tốn $\sim 2\textrm{ GB}$ mỗi tầng ngay trong mô hình sao chép nhỏ của chúng ta và lên tới hàng trăm gigabyte ở quy mô LLM).

<!--en:75fe9810-->
Ta có thể tránh lưu trữ các vòng quét trung gian bằng cách nhận xét rằng gradient trạng thái lan truyền ngược $\mathbf{g}_t = \partial \ell / \partial \mathbf{h}_t$ thỏa mãn hệ thức truy hồi affine ngược thời gian:

<!--en:ba632191-->
với gradient theo các tham số là $\partial \ell / \partial \mathbf{b}_t = \mathbf{g}_t$ và $\partial \ell / \partial \mathbf{a}_t = \mathbf{g}_t \odot \mathbf{h}_{t-1}$. Nhờ vậy, lượt lan truyền ngược đơn giản chỉ là lời gọi thứ hai tới `linear_scan` chạy ngược chiều thời gian, chỉ cần lưu các hệ số suy giảm xuôi $\mathbf{a}$ và trạng thái $\mathbf{h}$ (hai tensor thay vì $\sim 20$ tensor; hạt nhân CUDA hợp nhất của Mamba còn tiến thêm một bước nữa khi giữ $\mathbf{h}$ ngay trong SRAM trên chip và tính lại nó trong lượt lan truyền ngược, như đã bàn ở :numref:`sec_memory_precision`). Hãy lập trình `adjoint_scan` với lượt lan truyền ngược tùy chỉnh và kiểm chứng nó với autograd tiêu chuẩn.

<!--en:887f27cc-->
Ta kiểm chứng trên các chuỗi ngẫu nhiên có độ dài $T = 100$ rằng đạo hàm qua `adjoint_scan` khớp với autograd tiêu chuẩn chạy qua `d2l.linear_scan` tới độ chính xác float32:

<!--en:d4f06fae-->
Gradient của phép quét ngược thời gian tùy chỉnh khớp với autograd tới sai số $\sim 10^{-6}$.

<!--en:869d223f-->
### Lập trình

<!--en:70333e7b-->
Lớp `SelectiveSSM` lập trình :eqref:`eq_selective_ssm`, khởi tạo `dt_bias` sao cho $\textrm{softplus}(\textrm{dt\_bias})$ phân bố log-đều trên đoạn $[\textrm{dt\_min}, \textrm{dt\_max}] = [0.001, 0.1]$. Truyền `selective=False` sẽ thay $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$ bằng các hằng số học được theo từng kênh (tạo ra mô hình đối chứng LTI nằm bên trong đúng cùng khối Mamba đó).

<!--en:4ffe2f84-->
Tiếp theo ta thêm phương thức `log_coefficients` để tính log-suy-giảm tại từng bước $\Delta_{t,c}\boldsymbol{\lambda}$ cùng lượng ghi $\Delta_{t,c} u_{t,c}\mathbf{B}_t$ có kích thước `(batch_size, T, H, N)`, và hàm lan truyền xuôi của tầng để chạy `adjoint_scan` rồi rút gọn trạng thái với $\mathbf{C}_t$:

<!--en:0ec0e493-->
Mô-đun `Mamba` bọc `SelectiveSSM` trong kiến trúc hai nhánh của :numref:`fig_mamba_block`, mở rộng độ rộng $d$ lên $2H = 4d$ qua `W_in`, áp dụng tích chập nhân quả theo chiều sâu `conv` và SiLU trên nhánh SSM, nhân cổng với `silu(Z)` rồi chiếu ngược về qua `W_out`:

<!--en:4134d059-->
## Mô hình Mamba đã huấn luyện

<!--en:6b8f7e8a-->
### Sao chép có chọn lọc với Mamba

<!--en:9d5b5988-->
Bây giờ ta huấn luyện `Mamba` ($N = 4$ trạng thái mỗi kênh) song song với biến thể cắt bỏ tính chọn lọc `Mamba, not selective` (`selective=False`, giữ nguyên hệt các phép chiếu, tích chập độ rộng 4 và cổng SiLU) trên bài toán sao chép có chọn lọc:

<!--en:2a4d0b44-->
`Mamba` sao chép đúng gần như toàn bộ mọi ký hiệu: độ chính xác đạt từ $95\%$ trở lên và thường xấp xỉ $100\%$, dẫn trước `minGRU`. Bản đối chứng không chọn lọc đánh mất hơn $30$ điểm phần trăm và dao động rất mạnh giữa các lần chạy, khớp với kết quả khảo sát cắt bỏ được báo cáo trong :citet:`Gu.Dao.2023`. Các phép chiếu, tầng tích chập và cổng đều giống hệt nhau ở cả hai mô hình, nên sự chênh lệch hoàn toàn đến từ cơ chế chọn lọc. Bài tập :exref:`ex_mamba-longer-sequences` sẽ kiểm tra khả năng ngoại suy độ dài không cần huấn luyện lại lên tới $4{,}096$ token đệm.

<!--en:d256100e-->
### Đóng góp của từng vị trí vào trạng thái

<!--en:26e52489-->
Để thấy *bằng cách nào* `Mamba` lưu giữ bốn ký hiệu đánh dấu trong khi phớt lờ các token đệm, ta phân rã trạng thái cuối cùng ngay tại token truy vấn đầu tiên thành phần đóng góp của từng vị trí trước đó $s \le T$. Trong hệ thức truy hồi khai triển $\mathbf{h}_T = \sum_{s=1}^T (\prod_{r=s+1}^T \mathbf{a}_r) \odot \mathbf{b}_s$, chuẩn Euclid của số hạng đã suy giảm từ vị trí $s$ là $\|\exp(\sum_{r=s+1}^T \log \mathbf{a}_r) \odot \mathbf{b}_s\|_2$ đo lường lượng thông tin ghi tại vị trí $s$ còn sống sót trong trạng thái ở bước $T$.

<!--en:6d8bc512-->
Bổ sung phương thức `log_coefficients` vào `d2l.S4D` giúp trích xuất log-suy-giảm và lượng ghi tại từng bước của nó theo đúng định dạng `(batch_size, T, d, N)` giống như `SelectiveSSM`:

<!--en:ca84bbf6-->
Chúng ta nên quan sát tầng nào trong hai tầng? Quá trình huấn luyện không hề chỉ định trước mô hình phải thực hiện chọn lọc ở tầng nào, nên ta thăm dò cả hai. Hàm `layer_contributions` chạy các khối nằm bên dưới tầng đang xét, trích xuất log-suy-giảm và lượng ghi của tầng đó trên một chuỗi kiểm tra `X` đã cắt tại token truy vấn đầu tiên (`X[:, :-3]`), rồi tính `state_contributions`. Ta áp dụng hàm này cho cả hai tầng của `S4D` cũng như của cả hai lần chạy `Mamba` đã huấn luyện:

<!--en:6a43e6bd-->
Vì phép tích chập nhân quả độ rộng 4 trải mỗi ký hiệu đánh dấu ra tối đa 4 vị trí liên tiếp, hàm `symbol_windows` thu thập cửa sổ 4 vị trí bắt đầu từ mỗi ký hiệu (chiếm $\le 1.6\%$ độ dài chuỗi). Với mỗi tầng, ta in ra tỷ trọng trạng thái cuối cùng bắt nguồn từ các cửa sổ đó. Sau đó, với mỗi mô hình, ta vẽ đồ thị đóng góp của toàn bộ $1{,}025$ vị trí tại tầng có tỷ trọng lớn hơn:

<!--en:dd011d86-->
Tỷ trọng tổng thể còn phụ thuộc vào vị trí ngẫu nhiên mà các ký hiệu rơi xuống trên một chuỗi cụ thể. Một thước đo cục bộ sắc nét hơn là *tỷ số gai* (spike ratio): mức đóng góp cực đại bên trong cửa sổ 4 bước của một ký hiệu chia cho mức đóng góp của token đệm nằm ngay liền trước nó. Ta tính trung vị của tỷ số này trên các ký hiệu của 64 chuỗi kiểm tra mới, tiếp tục đo ở cả hai tầng:

<!--en:cb5123e9-->
Biên dạng đóng góp của `S4D` bám hoàn toàn theo độ mới thời gian: nó dâng lên trơn tru về phía cuối chuỗi, và các cửa sổ chứa ký hiệu chỉ cung cấp vài phần trăm trạng thái, không cao hơn bao nhiêu so với tỷ lệ số vị trí mà chúng chiếm giữ. Bản thân mỗi ký hiệu quả thực có nhô cao hơn token đệm liền trước tối đa vài chục lần, bởi một bộ lọc cố định vẫn có thể phản ứng mạnh hơn với token này so với token kia. Nhưng nó không thể giữ token đó lại lâu hơn. Ngược lại, trong `Mamba`, tầng đảm nhận chọn lọc nâng các ký hiệu vọt lên cao hơn các token đệm lân cận từ hàng trăm tới hàng chục nghìn lần, và chỉ bốn cửa sổ ký hiệu đã cung cấp phần lớn trạng thái cuối cùng, thường chiếm quá nửa tổng đóng góp. Quá trình huấn luyện không ấn định trước tầng nào đảm nhận việc này. Ở một số lần chạy cả hai tầng cùng chọn lọc; ở những lần chạy khác chỉ một tầng làm việc đó (có thể là tầng đầu hoặc tầng sau), và khi ấy tỷ số gai của tầng còn lại không lớn hơn mức của `S4D`. Đó là lý do các bảng liệt kê đủ cả hai tầng còn đồ thị hiển thị tầng có tính chọn lọc rõ hơn.

<!--en:b5f6e63a-->
Làm thế nào một tầng tạo ra được mũi nhọn lớn đến vậy? Phỏng đoán tự nhiên nhất là nó bước một bước thật lớn tại mỗi ký hiệu để vừa ghi ký hiệu vừa xóa sạch các token đệm đi trước. Thế nhưng cỡ bước thực tế của các mô hình đã huấn luyện lại kể một câu chuyện khác. Nếu lấy trung bình trên cả $H = 96$ kênh, cỡ bước tại ký hiệu thường chẳng lớn hơn cỡ bước tại token đệm. Sự chọn lọc hóa ra là công việc của một số rất ít kênh: mỗi ký hiệu chỉ do khoảng hai hoặc ba kênh chuyên trách mang đi. Khi gặp token đệm, những kênh này lấy cỡ bước $\Delta_{t,c}$ cỡ khoảng $10^{-5}$, nên chúng gần như không suy giảm mà cũng chẳng ghi thêm gì, giữ trạng thái đóng băng hoàn toàn. Khi gặp đúng ký hiệu, chính những kênh ấy mở cỡ bước lên khoảng giữa $0.1$ và $1.5$, và vì lượng ghi $\Delta_{t,c}\, x_{t,c}\, \mathbf{B}_t$ tỷ lệ thuận với cỡ bước, ký hiệu đi vào trạng thái với toàn bộ cường độ. Một bước như vậy cũng làm suy giảm nội dung kênh giữ trước đó nhưng chỉ theo một hệ số nhỏ, và việc xóa các token đệm phía trước đóng góp không đáng kể vào độ cao của mũi nhọn. Như vậy, chọn lọc ở đây là một cú ghi mạnh vào vài kênh đang đóng băng, chứ không phải cú xả sạch toàn bộ trạng thái.

<!--en:adb5ad39-->
### Mô hình hóa ngôn ngữ

<!--en:986607fd-->
Cuối cùng, chúng ta đối chiếu `Mamba`, `minGRU` và `attention` trên chuẩn đánh giá WikiText-103 mức byte (`d2l.SeqLM`, 4 khối ở độ rộng $d = 256$, cửa sổ 128 byte, 1000 bước). Trước tiên ta nạp luồng dữ liệu `WikiText103` cửa sổ 128 byte:

<!--en:ac9e82df-->
Tiếp theo ta định nghĩa `text_model(mixer, d)` và thiết lập bốn nhánh thực nghiệm `arms`, bao gồm cấu hình cân bằng tham số `minGRU, d=309` ($3.99\textrm{M}$ tham số) khớp với tổng số tham số kênh mở rộng của `Mamba`:

<!--en:6d9eadb8-->
Gọi `d2l.text_table` sẽ huấn luyện hai hạt giống cho mỗi kiến trúc trong $1{,}000$ bước và lập bảng mất mát kiểm định theo từng dải vị trí cửa sổ kèm độ trễ mỗi bước:

<!--en:72084a19-->
`Mamba` đạt mức $1.30$ nat/byte, ngang ngửa các mô hình `LSTM` và `GRU` đầy đủ của :numref:`subsec_deep-rnn` trong khi huấn luyện bằng phép quét song song, đồng thời vượt qua `minGRU` cùng độ rộng tới $0.05$ nat/byte và vượt `minGRU, d=309` cùng số tham số $0.03$ nat/byte. Vì `Mamba` phải quét trạng thái gồm $H \times N = 512 \times 16 = 8{,}192$ con số trên mỗi token (lớn gấp $32\times$ so với trạng thái 256 số của `minGRU`), mỗi bước huấn luyện chưa hợp nhất hạt nhân của nó chậm hơn `minGRU` khoảng $2\times$–$4\times$; đổi lại ở thời điểm suy luận, trạng thái $32d$ con số đó (cộng thêm $6d$ con số cho bộ đệm tích chập độ rộng 4) chỉ tương đương bộ nhớ đệm KV của đúng 19 token trong chú ý đa đầu. Hơn thế nữa, việc nhìn trạng thái cỡ $H \times N$ của Mamba như một bộ nhớ ma trận tích ngoài $\mathbf{S}_t$ cập nhật bằng $(\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\mathbf{B}_t^\top$ và truy vấn bằng $\mathbf{C}_t$ dẫn lối trực tiếp tới các hệ thức truy hồi trạng thái ma trận cùng thuật toán huấn luyện nhân ma trận theo khối ở :numref:`sec_matrix-state`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:f723656f-->
Các mô hình không gian trạng thái bất biến theo thời gian chỉ đánh trọng số đầu vào quá khứ theo độ trễ nên thất bại trên những tác vụ chọn lọc theo nội dung như sao chép có chọn lọc. Mô hình không gian trạng thái có chọn lọc tính các cỡ bước theo từng kênh $\boldsymbol{\Delta}_t = \textrm{softplus}(\mathbf{W}_\Delta \mathbf{x}_t + \mathbf{b}_\Delta)$ cùng hai vector ghi và đọc dùng chung $\mathbf{B}_t, \mathbf{C}_t$ trực tiếp từ mỗi token đầu vào. Với một trạng thái đơn lẻ ($N = 1$), đẳng thức $e^{-\textrm{softplus}(s_t)} = \sigma(-s_t)$ thu lại đúng cổng cập nhật của `MinGRU`; khi mở rộng lên $N$ trạng thái khởi tạo ở các tốc độ $-1, \ldots, -N$ kèm hệ số điều chỉnh $\Delta$ phân bố log-đều, `Mamba` kết hợp trọn vẹn khả năng chọn lọc nội dung với bộ nhớ đa thang thời gian. Việc lấy vi phân phép quét song song thông qua một phép quét ngược thời gian (`adjoint_scan`) giúp tránh phải lưu trữ $O(\log_2 T)$ vòng nhân đôi trung gian. Trên bài toán sao chép có chọn lọc, `Mamba` đạt độ chính xác từ $95\%$ trở lên (sụt giảm $>30$ điểm khi tắt cơ chế chọn lọc) nhờ một số ít kênh giữ trạng thái đóng băng trước các token đệm rồi ghi từng ký hiệu bằng một bước lớn; đồng thời trên WikiText-103 mức byte, nó bắt kịp LSTM và GRU đầy đủ cũng như vượt qua `MinGRU` có cùng số lượng tham số với biên độ $0.03$ nat/byte.

<!--en:2294243a-->
## Bài tập

<!--en:a04cb1a8-->
1. **Xấp xỉ trọng số ghi.** Mamba giữ nguyên hệ số suy giảm $e^{\Delta\lambda}$ của phép giữ bậc không nhưng lại ghi với trọng số $\Delta$ thay vì $(e^{\Delta\lambda} - 1)/\lambda$.
   :exlabel:`ex_mamba-approximate-write`
    1. Với $\lambda = -1$, hãy tìm giá trị $\Delta$ lớn nhất mà tại đó hai trọng số ghi sai khác nhau chưa tới 10%.
    1. Xét một trạng thái đơn lẻ có $\lambda = -1$, vector ghi bằng 1 và dùng trọng số ghi chính xác, hãy chứng minh rằng trạng thái xuất phát từ không luôn nằm trong đoạn bao bởi số không và các giá trị đầu vào từng gặp. Hãy tìm một dãy đầu vào thuộc đoạn $[-1,
       1]$ khiến trạng thái dùng trọng số xấp xỉ $\Delta$ vượt ra ngoài đoạn đó. Điều gì giữ cho các giá trị trạng thái của một mô hình Mamba đã huấn luyện nằm trong miền ổn định?

<!--en:bc69a30c-->
1. **Bộ nhớ của phép quét.** Đối với một tầng Mamba có $H$ kênh và $N$ trạng thái, một minibatch gồm $B$ chuỗi có độ dài $T$ và biểu diễn số thực 32-bit, hãy đếm số byte mà quá trình lan truyền ngược phải lưu trữ cho phép quét trong ba trường hợp: (a) đi qua toàn bộ các vòng của phép quét nhân đôi, (b) dùng phép quét liên hợp, và (c) dùng một hạt nhân chỉ lưu các đầu vào của tầng rồi tính lại trạng thái trong lượt ngược. Hãy tính cụ thể cả ba con số tại $H = 4096$, $N = 16$, $B = 8$ và $T =
   8192$, rồi đem so sánh với dung lượng bộ nhớ của một GPU hiện đại.

<!--en:690e2632-->
1. [code] **Ngoại suy sang chuỗi dài hơn.** Hãy đánh giá mô hình Mamba đã huấn luyện với 1024 vị trí trước các truy vấn trên những chuỗi có 2048 và 4096 token đệm (`num_fillers`) mà không huấn luyện lại.
   :exlabel:`ex_mamba-longer-sequences`
    1. Mô hình có còn sao chép đúng các ký hiệu không? Hãy so sánh với minGRU.
    1. Với từng kênh của tầng chọn lọc mạnh hơn, hãy tính mức suy giảm của trạng thái chậm nhất qua 1000 token đệm. Có bao nhiêu kênh đủ sức mang một ký hiệu đi qua 4096 token đệm?

<!--en:1c64297d-->
1. [code] **Thành phần nào bắt buộc phải có tính chọn lọc?** ●
    1. Nằm giữa hai biến thể Mamba trong mục này còn hai cấu hình trung gian: cỡ bước phụ thuộc đầu vào đi kèm vector ghi $\mathbf{B}$ và vector đọc $\mathbf{C}$ cố định, và cỡ bước cố định đi kèm $\mathbf{B}_t$ và $\mathbf{C}_t$ phụ thuộc đầu vào. Hãy huấn luyện cả hai cấu hình, mỗi cấu hình hai lần. Cấu hình nào giải được tác vụ? Hãy liên hệ kết quả với các tỷ số gai đã đo ở trên.
    1. Trên mô hình Mamba đã huấn luyện, hãy thay cỡ bước của cả hai tầng tại bốn vị trí bắt đầu từ mỗi ký hiệu (các cửa sổ đã đo ở trên) bằng giá trị trung vị của chúng trên các vị trí token đệm, sao cho không tầng nào còn có thể ghi ký hiệu bằng bước lớn. Độ chính xác sụt giảm bao nhiêu? Hãy lặp lại phép thử theo chiều ngược lại khi thay cỡ bước tại mọi vị trí khác bằng trung vị trên các cửa sổ ký hiệu để không tầng nào bỏ qua được các token đệm. Sau đó hãy can thiệp lần lượt từng tầng một. Kết quả thu được có thống nhất với tỷ trọng đóng góp đã đo ở trên không?

<!--en:81b109d3-->
1. [code] **Sinh tự hồi quy từng bước.** Hãy bổ sung phương thức `step` vào `SelectiveSSM` và `Mamba` để xử lý từng token một khi biết trạng thái SSM cùng ba đầu vào gần nhất của tầng tích chập, trả về đầu ra và trạng thái mới. Hãy kiểm tra rằng việc chạy từng bước qua cả chuỗi tái tạo chính xác đầu ra của lượt lan truyền xuôi toàn chuỗi. Tầng này cần mang theo tất cả bao nhiêu con số từ token này sang token kế tiếp?

<!--en:c8772a6f-->
1. [code] **Tầm nhớ khởi đầu ngắn.** Mô hình minGRU vẫn học được cách sao chép mặc dù các cổng của nó xuất phát với tầm nhớ chỉ khoảng một bước. Hãy kiểm định lời giải thích rằng chính các ký hiệu tình cờ nằm gần truy vấn đã dạy cho các cổng học dần lên.
   :exlabel:`ex_mamba-short-memories`
    1. Hãy ghi nhận giá trị cổng của minGRU trên các token đệm trước và sau huấn luyện, đồng thời với mô hình đã huấn luyện, hãy đo độ chính xác riêng trên từng vị trí truy vấn được sắp xếp theo khoảng cách giữa ký hiệu và truy vấn tương ứng. Mô hình sao chép tốt nhất những ký hiệu nào?
    1. Hãy huấn luyện mô hình Mamba với cỡ bước khởi tạo nằm giữa 0.5 và 1 (`dt_min=0.5, dt_max=1.0`), sao cho mọi trạng thái đều khởi đầu với tầm nhớ tối đa hai bước. Liệu mô hình có học được cách sao chép các ký hiệu trong ngân sách huấn luyện đã cho không? Nếu có, hãy vẽ phân phối cỡ bước của tầng đầu tiên trên các token đệm trước và sau huấn luyện.
    1. Hãy lặp lại cả hai thí nghiệm với 4096 vị trí nằm trước các truy vấn (nơi việc một ký hiệu rơi gần truy vấn trở nên hiếm hơn nhiều), đồng thời thử thêm cấu hình minGRU được khởi tạo theo thang thời gian của thí nghiệm truy hồi tầm xa trong :numref:`sec_ssm`.

<!--en:5b6bf7a0-->
[Thảo luận](https://d2l.discourse.group/t/36782)

<!--en:c42b91b5-->
Mô hình không gian trạng thái có chọn lọc (Mamba)<br>**sao chép có chọn lọc · cỡ bước phụ thuộc đầu vào · đối ngẫu softplus–sigmoid · VJP liên hợp bằng quét ngược · phân rã đóng góp trạng thái**

<!--en:8c4b3d87-->
::: {.slide title="Vì sao các mô hình SSM bất biến theo thời gian thất bại khi chọn lọc nội dung"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:79883ac6-->
- **Nhược điểm của hạt nhân độ trễ cố định:** Trong §{sec_ssm}, `S4D` đánh trọng số mọi token lùi về trước $k$ bước bằng cùng hệ số tích chập cố định $K_k$, bất kể token đó là thực thể quan trọng hay từ đệm vô nghĩa.

<!--en:73347de6-->
- **Ngôn ngữ tự nhiên có tính chọn lọc theo nội dung:** Người đọc phải ghi thật mạnh các danh từ cốt lõi vào bộ nhớ và giữ chúng qua nhiều mệnh đề có độ dài thay đổi trong khi bỏ qua các từ đệm xen giữa.

<!--en:8308fd11-->
- **Vì sao không phép tích chập LTI nào giải được sao chép chọn lọc:** Khi các ký hiệu mục tiêu xuất hiện ở những vị trí ngẫu nhiên thay đổi qua từng chuỗi, không trọng số độ trễ cố định $K_k$ nào có thể căn khớp với các mục tiêu.

<!--en:3197f7d5-->
::: {.slide title="Kết hợp tính chọn lọc của minGRU với đa thang thời gian của S4D"}

<!--en:ed2509af-->
[Hợp nhất hai mô thức]{.kicker}

<!--en:3653a55f-->
- **Thế mạnh của `MinGRU` (§{sec_linear-recurrence}):** Cổng phụ thuộc đầu vào $\mathbf{z}_t(\mathbf{x}_t)$, nhưng chỉ có $N = 1$ số vô hướng mỗi kênh khởi đầu tại $\tau_{1/2} = 1$.

<!--en:6dc38fc1-->
- **Thế mạnh của `S4D` (§{sec_ssm}):** $N = 16$ tốc độ suy giảm $-1, \ldots, -16$ mỗi kênh với bước kênh phân bố log-đều (chu kỳ bán rã từ $0.4$ đến $693$ qua các kênh), nhưng cỡ bước LTI $\Delta_c$ cố định.

<!--en:3eed9347-->
- **Sự hợp nhất trong `Mamba` (§{sec_mamba}):** Bộ ba $(\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t)$ phụ thuộc từng token trên trạng thái đa thang thời gian cỡ $H \times N$, được huấn luyện qua phép quét song song và quét liên hợp.

<!--en:97bc5d37-->
::: {.slide title="Chuẩn đánh giá sao chép có chọn lọc: độ trễ ký hiệu ngẫu nhiên"}

<!--en:00ffc4b0-->
[Bài kiểm tra áp lực tổng hợp]{.kicker}

<!--en:0f986767-->
Hàm `copy_batch` kiểm nghiệm khả năng chọn lọc dựa trên nội dung trên chân trời dài $1{,}028$ token:

<!--en:2393cf88-->
- **Bố cục chuỗi:** $1{,}024$ token đệm (`0`), bên trong rải $4$ ký hiệu đánh dấu (rút đều từ các token `2..9`) vào **các vị trí ngẫu nhiên**, theo sau là $4$ token truy vấn (`1`) tại các bước $1{,}025 \ldots 1{,}028$.

<!--en:b06ff76c-->
- **Mục tiêu dự đoán:** Tại token truy vấn thứ $j$, xuất ra ký hiệu đánh dấu thứ $j$ theo đúng thứ tự (độ chính xác đoán ngẫu nhiên $= 1/8 = 0.125$).

<!--en:5ad85082-->
::: {.slide title="Kiểm tra cơ sở: S4D bất biến thời gian so với minGRU có chọn lọc"}

<!--en:d48e8fc2-->
[Kết quả cơ sở]{.kicker}

<!--en:c6827c56-->
Huấn luyện `SeqLM` 2 khối ($d = 48$) trong $1{,}500$ bước Adam ($\text{lr} = 3 \times 10^{-3}$, kích thước batch $64$, hai lần chạy mỗi mô hình):

<!--en:498aa7b0-->
- **`S4D` giậm chân gần mức ngẫu nhiên ($\le 0.20$):** Trọng số độ trễ cố định không thể bám theo các ký hiệu có vị trí dịch chuyển ngẫu nhiên giữa các chuỗi.

<!--en:d747e48e-->
- **Vì sao `minGRU` thành công ($\approx 0.75$–$0.95$) dù cổng khởi đầu ở 1 bước:** Khác với truy hồi độ trễ cố định $1{,}000$ bước (§{sec_ssm}), cách rải ngẫu nhiên đôi khi đặt các ký hiệu đánh dấu nằm cách truy vấn chỉ vài bước, tạo ra các gradient tầm ngắn dạy dần cho cổng biết khép kín trước các token đệm `0`.

<!--en:8aaa421c-->
::: {.slide title="Đối ngẫu chính xác: cỡ bước softplus chính là cổng sigmoid"}

<!--en:55c9f799-->
[Định lý 1 (Gu và Dao, 2023)]{.kicker}

<!--en:1c97577e-->
- **Tương đương 1D chính xác ($N = 1, \lambda = -1$):** Rời rạc hóa $h'(t) = -h(t) + x(t)$ với cỡ bước $\Delta_t = \textrm{softplus}(s_t)$ thu được $h_t = z_t h_{t-1} + (1 - z_t)x_t$ (`MinGRU`).

<!--en:ee45d29d-->
- **Điều biến xung nhịp:** Các token đệm ($s_t = -4.6 \implies \Delta_t \approx 0.01, z_t \approx 0.99$) đóng băng trạng thái; các ký hiệu đánh dấu ($s_t = +2.0 \implies \Delta_t \approx 2.13, z_t \approx 0.12$) ghi đè trạng thái.

<!--en:45d00d72-->
::: {.slide title="Động lực học SSM chọn lọc: cỡ bước Δt, Bt và Ct theo từng token"}

<!--en:34f219aa-->
[Hệ phương trình SSM chọn lọc]{.kicker}

<!--en:48b69c47-->
- **Các phép chiếu phụ thuộc đầu vào:** Từ $\mathbf{x}_t \in \mathbb{R}^H$, tính cỡ bước hạng $R$ là $\boldsymbol{\Delta}_t \in \mathbb{R}_+^H$ cùng hai vector dùng chung $\mathbf{B}_t, \mathbf{C}_t \in \mathbb{R}^N$.

<!--en:0377c6c0-->
- **Hệ số ghi Euler:** Giữ nguyên hệ số suy giảm ZOH chính xác $e^{\Delta_{t,c}\boldsymbol{\lambda}}$ kết hợp với lượng ghi bậc nhất $\Delta_{t,c} x_{t,c}\mathbf{B}_t$.

<!--en:8cfe9031-->
::: {.slide title="Kích thước tensor và phép chiếu cỡ bước hạng thấp"}

<!--en:b6285020-->
[Chi tiết tham số hóa]{.kicker}

<!--en:c164efbf-->
Mọi tensor trong `SelectiveSSM` đều đảm nhiệm vai trò cấu trúc rõ ràng trên $H = 2d$ kênh mở rộng và $N$ chiều trạng thái:

<!--en:94d07df3-->
| Đại lượng | Kích thước | Cách tham số hóa / tính toán |

<!--en:0d86ba93-->
| **Đầu vào kênh** $\mathbf{x}_t$ | $(H,)$ | Đầu ra của tích chập nhân quả độ rộng 4 + SiLU trên nhánh mở rộng |

<!--en:646bbaa1-->
| **Cỡ bước** $\boldsymbol{\Delta}_t$ | $(H,)$ | $\textrm{softplus}(\mathbf{W}_\Delta \mathbf{x}_t + \mathbf{b}_\Delta)$ với nút cổ chai hạng $R$ là $\mathbf{W}_\Delta \in \mathbb{R}^{H \times R} \times \mathbb{R}^{R \times H}$, $R = \lceil d/16 \rceil$ |

<!--en:e8bcd9a2-->
| **Hệ số điều chỉnh đầu** $\mathbf{b}_\Delta$ | $(H,)$ | Chọn sao cho $\textrm{softplus}(\mathbf{b}_\Delta) \in [0.001, 0.1]$ theo phân bố log-đều (`dt + log(-expm1(-dt))`) |

<!--en:b8c2ab85-->
| **Vector ghi và đọc** $\mathbf{B}_t, \mathbf{C}_t$ | mỗi vector $(N,)$ | Hai phép chiếu tuyến tính $\mathbf{W}_B \mathbf{x}_t$ và $\mathbf{W}_C \mathbf{x}_t$ dùng chung cho cả $H$ kênh |

<!--en:ef5a1a73-->
| **Tốc độ suy giảm** $\boldsymbol{\lambda}$ | $(H, N)$ | $-\exp(\text{log\_neg\_rate})$, khởi tạo bằng $-1, -2, \ldots, -N$ ở mọi kênh |

<!--en:6789646f-->
| **Trạng thái hồi tiếp** $\mathbf{h}_t$ | $(H, N)$ | Cập nhật bằng suy giảm từng phần tử $e^{\Delta_{t,c}\lambda_{c,n}}$ và ghi tích ngoài hạng 1 là $(\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\mathbf{B}_t^\top$ |

<!--en:59c4e371-->
::: {.slide title="Giải phẫu khối Mamba hoàn chỉnh"}

<!--en:25c78882-->
[Kiến trúc khối]{.kicker}

<!--en:8a324631-->
1. **Mở rộng đầu vào ($\mathbf{W}_\textrm{in}$):** Chiếu độ rộng $d$ thành hai nhánh $(\mathbf{U}, \mathbf{Z})$, mỗi nhánh có độ rộng mở rộng $H = 2d$.

<!--en:9c5b3585-->
2. **Tích chập nhân quả ngắn:** Một tầng `Conv1d` nhân quả theo chiều sâu có độ rộng $4$ theo sau bởi $\textrm{SiLU}$ trộn $4$ token liên tiếp trước khi tính $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$ để cơ chế chọn lọc nhìn được ngữ cảnh cục bộ.

<!--en:490d7a79-->
3. **SSM chọn lọc và cổng kiểu SwiGLU:** Nhân $\textrm{SSM}(\mathbf{U}) \odot \textrm{SiLU}(\mathbf{Z})$ rồi chiếu trở lại độ rộng $d$ qua $\mathbf{W}_\textrm{out}$.

<!--en:a776225f-->
::: {.slide title="Cạm bẫy: bùng nổ bộ nhớ kích hoạt trong các phép quét 4D"}

<!--en:2fc3255e-->
[Nút thắt hệ thống]{.kicker}

<!--en:97b78b22-->
- **Không còn đường tắt FFT:** $\boldsymbol{\Delta}_t$ biến thiên theo thời gian làm phá vỡ tích chập LTI, đòi hỏi phép quét song song 4D trên kích thước $(B, T, H, N)$.

<!--en:7681259a-->
- **Mở rộng trạng thái gấp 32× ($H = 2d, N = 16$):** Autograd ngây thơ lưu giữ $\sim 20$ tensor trung gian của các vòng nhân đôi, ngốn $\sim 2\text{ GB}$/tầng ngay ở bài toán nhỏ và $\sim 190\text{ GB}$/tầng ở quy mô LLM.

<!--en:879dbab0-->
::: {.slide title="Phép quét liên hợp: tính đạo hàm thông qua một phép quét ngược"}

<!--en:30b2cfb2-->
[Lan truyền ngược tiết kiệm bộ nhớ]{.kicker}

<!--en:2966c4d5-->
- **Truy hồi tuyến tính ngược thời gian:** Tính toàn bộ $\mathbf{g}_{T:1}$ chỉ qua một lời gọi ngược tới `linear_scan`.

<!--en:63d58673-->
- **Giảm bộ nhớ 10× (`adjoint_scan`):** Chỉ lưu $2$ tensor $(\mathbf{a}, \mathbf{h})$ thay vì $\sim 20$ vòng quét trung gian.

<!--en:2e4a6ea6-->
::: {.slide title="Kiểm chứng phép quét liên hợp VJP tùy chỉnh so với autograd"}

<!--en:5a9f82c4-->
[Kiểm chứng gradient]{.kicker}

<!--en:859ae12c-->
Đối chiếu hai gradient $\partial \ell / \partial \mathbf{a}$ và $\partial \ell / \partial \mathbf{b}$ tính từ `adjoint_scan` với autograd tiêu chuẩn chạy qua `linear_scan` trên một batch dài $T = 100$:

<!--en:785bef0c-->
Phép quét liên hợp ngược thời gian cho kết quả gradient trùng khớp hoàn toàn tới độ chính xác `float32` ($\sim 10^{-6}$) chỉ với một phần nhỏ bộ nhớ kích hoạt.

<!--en:9310a8a7-->
::: {.slide title="Sao chép có chọn lọc: Mamba so với bản cắt bỏ tính chọn lọc"}

<!--en:337d8cee-->
[Khảo sát cắt bỏ có đối chứng]{.kicker}

<!--en:86e36aea-->
Huấn luyện `Mamba` 2 khối ($N = 4$) song song với `Mamba, not selective` (`selective=False`, giữ nguyên hệt các phép chiếu vào/ra, tích chập nhân quả độ rộng 4 và cổng đầu ra SiLU, nhưng cố định $\boldsymbol{\Delta}, \mathbf{B}, \mathbf{C}$ thành các hằng số học được theo kênh):

<!--en:569bfac3-->
**Tính chọn lọc là cơ chế quyết định:** `Mamba` đạt **độ chính xác từ $0.95$ trở lên**, thường sát mức $1.00$, trong khi việc đóng băng $\boldsymbol{\Delta}, \mathbf{B}, \mathbf{C}$ ngay bên trong cùng khối kiến trúc đó làm độ chính xác sụt giảm **$>30$ điểm phần trăm** (phân tán rất mạnh giữa các hạt giống).

<!--en:6f6c6828-->
::: {.slide title="Phân rã trạng thái cuối cùng theo vị trí từng token"}

<!--en:0d7e8d09-->
[Diễn giải cơ chế bên trong]{.kicker}

<!--en:a7348a4c-->
- **Chuẩn sống sót theo từng vị trí:** `state_contributions` đo chuẩn Euclid của lượng ghi đã suy giảm từ vị trí $s$ còn nằm lại bên trong $\mathbf{h}_T$.

<!--en:e093d374-->
- **Cửa sổ tích chập độ rộng 4:** Mỗi ký hiệu đánh dấu lan ra trên đoạn $\{s, \ldots, s+3\}$ (chiếm $\le 1.6\%$ trong tổng số $1{,}025$ token).

<!--en:7f0da91b-->
::: {.slide title="Mamba tạo gai nhọn tại ký hiệu đánh dấu; S4D bám theo độ mới"}

<!--en:ac37ff83-->
[Biên dạng đóng góp vào trạng thái]{.kicker}

<!--en:350b591a-->
Tỷ trọng trạng thái cuối cùng bắt nguồn từ các cửa sổ ký hiệu ($1.6\%$ số vị trí) ở từng tầng, và mức đóng góp của toàn bộ $1{,}025$ vị trí tại tầng chọn lọc mạnh hơn của mỗi mô hình:

<!--en:a315ceb3-->
::: {.slide title="Định lượng tính chọn lọc: tỷ số gai giữa ký hiệu và token đệm"}

<!--en:5acea507-->
[Bước nhảy lớn trên một số ít kênh]{.kicker}

<!--en:094e1515-->
**Tỷ số gai** là mức đóng góp đỉnh bên trong cửa sổ 4 token của một ký hiệu chia cho mức đóng góp của token đệm đứng ngay trước nó. Trung vị trên các ký hiệu của $64$ chuỗi kiểm tra ở cả hai tầng:

<!--en:e7522159-->
- **Khuếch đại hàng bậc độ lớn:** Tại tầng thực hiện chọn lọc, các ký hiệu của `Mamba` vọt cao gấp **hàng trăm đến hàng chục nghìn lần** so với các token đệm liền kề. `S4D` chỉ đạt tối đa vài chục lần: bộ lọc cố định có thể phản ứng mạnh hơn với token này so với token khác, nhưng không thể lưu giữ nó lâu hơn. Cả hai tầng có thể cùng chọn lọc hoặc chỉ một tầng đảm nhận, thay đổi tùy theo lần chạy.

<!--en:416bdf3d-->
- **Chỉ vài kênh đảm nhận đóng mở cổng:** **Hai hoặc ba kênh trong tổng số $H = 96$ kênh** đảm nhận mang mỗi ký hiệu. Trên token đệm chúng lấy $\Delta_{t,c} \approx 10^{-5}$, đóng băng trạng thái và hầu như không ghi gì; tại ký hiệu chúng mở $\Delta_{t,c} \approx 0.1$ đến $1.5$, **ghi thật mạnh ký hiệu vào** ($\Delta_{t,c} x_{t,c}\mathbf{B}_t$). Bước đó chỉ làm suy giảm nhẹ trạng thái trước đó: mũi nhọn là cú ghi mạnh vào các kênh đang đóng băng chứ không phải cú xả sạch trạng thái.

<!--en:403564a1-->
::: {.slide title="Mamba trên WikiText-103 mức byte so với minGRU và chú ý"}

<!--en:a94e4287-->
[Chuẩn đánh giá mô hình hóa ngôn ngữ]{.kicker}

<!--en:0d92956e-->
So sánh các mô hình 4 khối gồm `Mamba`, `minGRU`, `attention` nhân quả ($d = 256$) và cấu hình cân bằng số tham số `minGRU, d=309` ($3.99\text{M}$ tham số) trên cửa sổ WikiText-103 dài 128 byte:

<!--en:323f8488-->
`Mamba` đạt **$1.30$ nat/byte**, ngang bằng LSTM và GRU tuần tự đầy đủ của §{sec_lstm} trong khi huấn luyện qua phép quét song song, và đánh bại `minGRU, d=309` cùng số tham số với cách biệt **$0.03$ nat/byte**.

<!--en:dfd1fd50-->
::: {.slide title="Kiểm tra khái niệm: cổng softplus, kích thước trạng thái và liên hợp"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:aa6b5a39-->
Hãy giải ba câu hỏi sau:

<!--en:a6c53d9c-->
1. Trong mô hình SSM chọn lọc 1 trạng thái ($N = 1, \lambda = -1$), tiền kích hoạt cỡ bước $s_t$ bằng bao nhiêu sẽ tạo ra hệ số lưu giữ rời rạc $z_t = e^{-\textrm{softplus}(s_t)} = 0.999$ (chu kỳ bán rã $\approx 693$ bước)?

<!--en:5c336082-->
2. Đối với một tầng `Mamba` ở độ rộng mô hình $d = 256$ ($H = 2d = 512$, $N = 16$, tích chập nhân quả độ rộng 4), tầng này mang theo tổng cộng bao nhiêu con số trên mỗi chuỗi khi sinh tự hồi quy, và con số đó tương đương bao nhiêu token trong bộ nhớ đệm KV của cơ chế chú ý ($2d$ số/token)?

<!--en:10174a7c-->
3. Vì sao `adjoint_scan` giảm được bộ nhớ kích hoạt của phép quét từ $O(B T H N \log_2 T)$ xuống còn $O(B T H N)$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:eff4cdaf-->
1. Vì $e^{-\textrm{softplus}(s_t)} = \sigma(-s_t) = 0.999$, ta cần $-s_t = \log(0.999 / 0.001) = \log 999 \approx 6.91 \implies \mathbf{s_t \approx -6.91}$ ($\Delta_t \approx 0.001$).

<!--en:e716cf2a-->
2. Trạng thái SSM lưu $H \times N = 512 \times 16 = 8{,}192 = 32d$ con số (bằng $16$ token bộ nhớ đệm KV), cộng thêm $3$ đầu vào tích chập gần nhất có độ rộng $H = 2d$ ($3 \times 2d = 6d$ con số, tức $3$ token bộ nhớ đệm KV): **tổng cộng $38d = 9{,}728$ con số, chỉ bằng đúng $19$ token bộ nhớ đệm KV của chú ý** ở mọi độ dài chuỗi.

<!--en:f22b1e91-->
3. Autograd tiêu chuẩn lưu đầu ra của mọi vòng nhân đôi ($\lceil \log_2 T \rceil$ vòng), trong khi `adjoint_scan` chỉ lưu các trạng thái xuôi cuối cùng $\mathbf{h}$ cùng hệ số suy giảm $\mathbf{a}$ rồi tính $\mathbf{g}_t = \mathbf{g}_t^{\text{direct}} + \mathbf{a}_{t+1}\odot \mathbf{g}_{t+1}$ thông qua một phép quét ngược duy nhất.

<!--en:d63c43f8-->
::: {.slide title="Tóm tắt: mô hình không gian trạng thái có chọn lọc (Mamba)"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:2d580cec-->
| Thành phần / mô hình | Cơ chế toán học | Năng lực cốt lõi và kết quả thực nghiệm |

<!--en:2e27813e-->
| **Đồng nhất thức softplus–cổng** | $e^{-\textrm{softplus}(s_t)} = \sigma(-s_t)$ | Bắc cầu giữa cỡ bước liên tục $\Delta_t$ và cổng cập nhật $z_t$ của `MinGRU` |

<!--en:43566dd1-->
| **SSM chọn lọc (`Mamba`)** | $\mathbf{h}_t^{(c)} = e^{\Delta_{t,c}\boldsymbol{\lambda}} \odot \mathbf{h}_{t-1}^{(c)} + \Delta_{t,c} x_{t,c}\mathbf{B}_t$ | $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$ phụ thuộc token + tốc độ đa thang thời gian $\lambda_n = -n$ |

<!--en:22e64d30-->
| **VJP quét liên hợp** | $\mathbf{g}_t = \nabla_{\mathbf{h}_t}\ell + \mathbf{a}_{t+1} \odot \mathbf{g}_{t+1}$ | Lấy vi phân phép quét bằng quét ngược thời gian; chỉ lưu $2$ tensor thay vì $\sim 20$ |

<!--en:bd861032-->
| **Sao chép có chọn lọc** | $4$ ký hiệu vị trí ngẫu nhiên giữa $1{,}024$ token đệm | `Mamba` đạt **từ $0.95$ trở lên** (`S4D` $\le 0.20$; Mamba tắt chọn lọc giảm $>30$ điểm) |

<!--en:f2045d14-->
| **Dữ liệu byte WikiText-103** | `SeqLM` 4 khối ($d = 256$, cửa sổ $128$ byte) | `Mamba` đạt **$1.30$ nat/byte** (ngang LSTM/GRU; vượt `minGRU, d=309` mức $0.03$) |
