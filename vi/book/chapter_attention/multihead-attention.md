<!--en:400213f5-->
# Tự chú ý và chú ý đa đầu

<!--en:cc5898f1-->
Trong các ví dụ ở :numref:`sec_attention-scoring-functions`, truy vấn đến từ một chuỗi còn khóa và giá trị đến từ một chuỗi khác. Mô hình ngôn ngữ chỉ gồm bộ giải mã (decoder-only) chỉ có một chuỗi duy nhất: để ngữ cảnh hóa từng token, cả truy vấn, khóa lẫn giá trị đều phải được suy ra từ chính chuỗi đó.

<!--en:8d797dd7-->
Xét câu *"Alice gave Bob the book"*. Để hiểu động từ *gave*, ta cần xác định người trao (*Alice*), người nhận (*Bob*) và vật được trao (*book*). Trong cơ chế *tự chú ý* (self-attention) :cite:`Cheng.Dong.Lapata.2016,Lin.Feng.Santos.ea.2017,Vaswani.Shazeer.Parmar.ea.2017`, mỗi token chiếu biểu diễn của nó thành một truy vấn, một khóa và một giá trị, cho phép *gave* truy vấn các từ còn lại trong câu và tổng hợp các giá trị của chúng.

<!--en:1a0dcb62-->
Tuy nhiên, một phép tra cứu chú ý đơn lẻ chỉ tạo ra *một* phân phối xác suất cho mỗi truy vấn và trả về một vector pha trộn duy nhất. Làm thế nào một token có thể truy xuất đồng thời nhiều đối số phân biệt mà không làm chúng sụp đổ thành một trung bình cộng duy nhất? Trước hết ta sẽ lần theo hoạt động của một đầu tự chú ý trên câu năm từ trên, tiếp đó chứng minh một cận dưới lý thuyết thông tin chỉ ra vì sao một đầu đơn lẻ không thể khôi phục hai giá trị độc lập, và cuối cùng xây dựng *chú ý đa đầu* cùng *chú ý truy vấn theo nhóm* (grouped-query attention, GQA).

<!--en:0c2e5121-->
## Tự chú ý

<!--en:3f14d969-->
Trong tự chú ý, mỗi biểu diễn token $\mathbf{x}_i \in \mathbb{R}^d$ (hàng thứ $i$ của $\mathbf{X} \in \mathbb{R}^{n \times d}$) đảm nhận ba vai trò tách biệt thông qua các phép chiếu tuyến tính học được $\mathbf{W}_q, \mathbf{W}_k \in
\mathbb{R}^{d \times d_h}$ và $\mathbf{W}_v \in \mathbb{R}^{d \times d_v}$: *truy vấn* $\mathbf{x}_i\mathbf{W}_q$ chỉ định thông tin mà token đang tìm kiếm, *khóa* $\mathbf{x}_i\mathbf{W}_k$ chỉ định thông tin mà nó chào mời các truy vấn khác, và *giá trị* $\mathbf{x}_i\mathbf{W}_v$ chỉ định nội dung được trả về khi token đó được chọn. Áp dụng chú ý tích vô hướng có chuẩn hóa tỷ lệ cho ta một *đầu* chú ý có bề rộng $d_h$:

<!--en:2f2a914f-->
### Đầu chú ý đơn trên một câu

<!--en:e3e04557-->
Để theo dõi cụ thể :eqref:`eq_self-attention`, ta biểu diễn mỗi từ trong câu *"Alice gave Bob the book"* bằng một vector 9 chiều nối giữa vector one-hot 4D chỉ vai trò ngữ pháp (người, hành động, đồ vật hoặc từ hư) và vector one-hot 5D định danh từ. Đặt $\mathbf{W}_q$ và $\mathbf{W}_k$ chỉ đọc phần vai trò 4D sang không gian $d_h = 2$ chiều, còn $\mathbf{W}_v$ trích xuất vector chỉ báo từ 5D:

<!--en:23607dad-->
| vai trò | truy vấn | khóa |

<!--en:18adebdb-->
| người (Alice, Bob) | $(1, -1)$ | $(1, 1)$ |

<!--en:1081ffe0-->
| hành động (*gave*) | $(1, 1)$ | $(1, -1)$ |

<!--en:e4a3936a-->
| đồ vật (book) | $(1, -1)$ | $(1, 1)$ |

<!--en:d3658a0d-->
| từ hư ("the") | $(0, 0)$ | $(0, 0)$ |

<!--en:a236f130-->
Đối với từ *gave*, truy vấn $(1, 1)$ có tích vô hướng bằng $2$ với khóa $(1, 1)$ của mỗi danh từ và bằng $0$ với *gave* cùng *"the"*. Chia cho $\sqrt{2}$ cho ta các điểm số đã chuẩn hóa tỷ lệ bằng $1.41$ trên mỗi danh từ và bằng $0$ tại các vị trí khác; hàm softmax chuyển chúng thành trọng số $e^{1.41}/(3e^{1.41} + 2) \approx 0.29$ trên mỗi danh từ và $0.07$ trên *gave* cùng *"the"* (:numref:`fig_self-attention`).

<!--en:53fe71d5-->
![Một đầu tự chú ý trên câu "Alice gave Bob the book" với các ánh xạ đặt tay trong đoạn mã trên ($d_h = 2$). Mỗi token phát ra một truy vấn, một khóa và một giá trị. Truy vấn của *gave* là $(1, 1)$ được chấm điểm đối chiếu với mọi khóa theo công thức $\mathbf{q} \cdot \mathbf{k}/\sqrt{2}$; hàm softmax biến các điểm số $1.41$ và $0$ thành trọng số $0.29$ và $0.07$; đầu ra của *gave* là tổng có trọng số của các giá trị đánh dấu năm từ.](../img/mdl-attention-self-attention.svg)

<!--en:a840f332-->
Ngược lại, truy vấn $(1, -1)$ của mỗi danh từ đạt điểm $1.41$ trên *gave* (trọng số $0.51$) và $0$ tại các vị trí còn lại, trong khi *"the"* có truy vấn không và chú ý đồng đều ($0.20$ trên cả năm từ). Việc áp dụng mặt nạ nhân quả giới hạn *gave* chỉ được nhìn *Alice* và chính nó, chuẩn hóa lại cặp điểm số $(1.41, 0)$ thành $(0.80, 0.20)$.

<!--en:17631875-->
### Ánh xạ riêng cho truy vấn và khóa

<!--en:2c869620-->
Vì sao phải dùng hai ma trận riêng biệt $\mathbf{W}_q$ và $\mathbf{W}_k$? Nếu dùng chung một phép chiếu $\mathbf{u}_i = \mathbf{x}_i\mathbf{W}$ cho cả truy vấn lẫn khóa, ma trận điểm số $s_{ij} = \mathbf{u}_i^\top \mathbf{u}_j / \sqrt{d_h}$ sẽ đối xứng và nửa xác định dương, thỏa mãn $s_{ij} \le
\sqrt{s_{ii}\, s_{jj}} \le \max(s_{ii}, s_{jj})$ theo bất đẳng thức Cauchy–Schwarz. Khi đó có hai điều không thể xảy ra. Thứ nhất, động từ không thể tìm kiếm danh từ mạnh hơn mức danh từ tìm kiếm động từ vì $s_{ij} = s_{ji}$. Thứ hai, hai token không bao giờ có thể cùng chấm điểm token kia cao hơn chính bản thân mình: động từ chỉ có thể ưu tiên danh từ hơn chính nó nếu danh từ có chuẩn lớn hơn, nhưng khi ấy danh từ lại ưu tiên chính nó hơn động từ. Các phép chiếu truy vấn, khóa và giá trị tách biệt giúp gỡ rời ba khía cạnh: *ai đang tìm*, *ai được tìm thấy* và *nội dung nào được truyền đi*.

<!--en:99a0ff66-->
## Giới hạn của một đầu chú ý đơn lẻ

<!--en:07b351d6-->
Trong câu năm từ của ta, *gave* đã trộn lẫn *Alice*, *Bob* và *book* thành một trung bình có trọng số duy nhất. Để định lượng nút thắt cổ chai của việc chỉ có một phân phối chú ý cho mỗi truy vấn, ta xét *tác vụ sao chép cả hai* (copy-both task): hai vị trí nguồn lưu các vector giá trị Gauss chuẩn độc lập $\mathbf{v}_1,
\mathbf{v}_2 \in \mathbb{R}^{d_v}$ với các khóa cố định chỉ phụ thuộc vào vị trí, và một truy vấn đơn lẻ phải xuất ra vector ghép nối của chúng $\mathbf{t} = [\mathbf{v}_1;
\mathbf{v}_2] \in \mathbb{R}^{2d_v}$ thông qua một phép đọc ra tuyến tính.

<!--en:37b9ab15-->
Vì các khóa chỉ phụ thuộc vào vị trí, một đầu chú ý đơn lẻ gán cặp trọng số softmax cố định $(\alpha_1, \alpha_2)$ với $\alpha_1 + \alpha_2 = 1$ và chuyển một hỗn hợp duy nhất $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2
\in \mathbb{R}^{d_v}$ tới tầng đọc ra tuyến tính.

<!--en:859946c7-->
**Mệnh đề.** Với một đầu chú ý có hai khóa cố định chỉ phụ thuộc vị trí, các giá trị Gauss chuẩn độc lập $\mathbf{v}_1, \mathbf{v}_2 \in
\mathbb{R}^{d_v}$ và một tầng đọc ra tuyến tính, sai số bình phương tương đối nhỏ nhất có thể đạt được trên tác vụ sao chép cả hai bằng $1/2$ đối với mọi cặp trọng số softmax $(\alpha_1, \alpha_2)$.

<!--en:ece735db-->
**Chứng minh.** Cho $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$, ước lượng sai số bình phương trung bình tối thiểu của $\mathbf{v}_1$ là kỳ vọng có điều kiện $\mathbb{E}[\mathbf{v}_1 \mid \mathbf{m}] =
\tfrac{\alpha_1}{\alpha_1^2 + \alpha_2^2}\, \mathbf{m}$; biểu thức này tuyến tính theo $\mathbf{m}$ và để lại phương sai thặng dư trên mỗi tọa độ bằng $1 - \tfrac{\alpha_1^2}{\alpha_1^2

<!--en:50fc153a-->
+ \alpha_2^2} = \tfrac{\alpha_2^2}{\alpha_1^2 + \alpha_2^2}$. Theo tính đối xứng, việc ước lượng $\mathbf{v}_2$ để lại phương sai thặng dư $\tfrac{\alpha_1^2}{\alpha_1^2 + \alpha_2^2}$ trên mỗi tọa độ. Tổng của chúng bằng $1$ trên mỗi tọa độ trong tổng phương sai mục tiêu bằng $2$ trên mỗi tọa độ, dẫn đến sai số bình phương tương đối bằng $1/2$ bất kể cặp $(\alpha_1, \alpha_2)$. $\blacksquare$

<!--en:f7b1f6f6-->
Để giải tác vụ sao chép cả hai, ta cần hai thành phần: (1) ít nhất hai *bộ trọng số* độc lập tuyến tính trên các khóa, và (2) *số chiều đầu ra* (không gian chứa) đủ lớn để lưu toàn bộ $2d_v$ tọa độ được truy xuất (Bài tập :exref:`ex_multihead-what-the-bound-counts`). Ta kiểm chứng cận sai số tương đối căn trung bình bình phương $\sqrt{1/2}
\approx 0.707$ đối với một đầu chú ý, đồng thời chỉ ra rằng hai đầu có bộ trọng số khác nhau (kể cả các trọng số mềm như $(0.88, 0.12)$ và $(0.12, 0.88)$) cho phép một tầng đọc ra tuyến tính nghịch đảo ma trận trộn kích thước $2 \times 2$ chính xác tới ngưỡng dấu phẩy động (:numref:`fig_one-head-averages`).

<!--en:2f2c9c93-->
![Một bộ trọng số trên mỗi truy vấn so với hai bộ trọng số. Một đầu đơn lẻ xử lý tác vụ sao chép cả hai chỉ với một bộ trọng số softmax, nên đầu ra của nó pha trộn hai giá trị cần lấy. Hai đầu với hai bộ trọng số khác nhau cung cấp hai hỗn hợp, từ đó tầng đọc ra tuyến tính khôi phục được cả hai giá trị.](../img/mdl-attention-one-head-averages.svg)

<!--en:ebcc7705-->
## Chú ý đa đầu

<!--en:da5595ab-->
### Đầu chú ý có phép chiếu

<!--en:2d09fb9b-->
*Chú ý đa đầu* (multi-head attention) :cite:`Vaswani.Shazeer.Parmar.ea.2017` chạy song song $H$ đầu chú ý độc lập, mỗi đầu có bộ ma trận chiếu truy vấn, khóa và giá trị riêng $\mathbf{W}_i^{(q)}, \mathbf{W}_i^{(k)}, \mathbf{W}_i^{(v)}
\in \mathbb{R}^{d \times d_h}$:

<!--en:212ce8a9-->
rồi ghép nối các đầu ra của chúng trước khi áp dụng phép chiếu tuyến tính cuối cùng $\mathbf{W}_o \in \mathbb{R}^{H d_h \times d}$ (:numref:`fig_multi-head-attention`):

<!--en:498d5312-->
![Chú ý đa đầu. Mỗi đầu đọc cùng các truy vấn, khóa và giá trị, chiếu chúng vào không gian con riêng của mình rồi thực hiện chú ý tại đó; đầu ra của các đầu được ghép nối lại và tái tổ hợp bằng một phép chiếu đầu ra duy nhất.](../img/mdl-attention-multi-head.svg)

<!--en:4a9bfc4f-->
### Số lượng tham số và số FLOP

<!--en:60cddb2b-->
Việc đặt bề rộng đầu chú ý là $d_h = d/H$ giữ cho tổng số chiều trên tất cả các đầu bằng $H d_h = d$. Khi xếp cạnh nhau, $H$ ma trận chiếu truy vấn tạo thành một ma trận duy nhất kích thước $d \times d$, tương tự đối với các phép chiếu khóa, giá trị và đầu ra. Nếu tính mỗi phép nhân–cộng là $2$ FLOP, một tầng tự chú ý đa đầu trên $n$ token đòi hỏi

<!--en:8eea6b05-->
Đối với một tầng của GPT-2 small ($d = 768$, $n = 1{,}024$), chi phí này tương ứng với $4.8$ GFLOP cho các phép chiếu, $3.2$ GFLOP cho bước chấm điểm và trộn giá trị, cùng $2.4 \times 10^6$ tham số. Đáng chú ý là cả số lượng tham số lẫn số FLOP bậc cao nhất đều không phụ thuộc vào số lượng đầu $H$: việc chia $d$ thành $H$ đầu làm tích vô hướng của mỗi đầu thu nhỏ đi tỷ lệ $1/H$ trong khi chạy $H$ đầu như vậy (chỉ có chi phí phụ trợ $O(Hn^2)$ của softmax là tăng theo $H$). Ngược lại, không thể giảm $d_h$ nhỏ tùy ý: tại $d_h = 1$, các điểm số vô hướng $q k_j$ biến thiên đơn điệu theo $k_j$, nên một truy vấn chỉ có thể tập trung vào các khóa cực trị (Bài tập :exref:`ex_multihead-narrow-heads`). Trong thực tế, lựa chọn tiêu chuẩn là $d_h \in \{64, 128\}$.

<!--en:518a9550-->
### So sánh với tích chập và hồi tiếp

<!--en:87722c23-->
:numref:`fig_cnn-rnn-self-attention` và :numref:`tab_cnn-rnn-attn` so sánh tích chập 1D (:numref:`chap_cnn`), hồi tiếp (:numref:`sec_rnn`) và tự chú ý trong vai trò các tầng ánh xạ chuỗi sang chuỗi trên $n$ token có bề rộng $d$.

<!--en:7facde17-->
![Tính kết nối của tầng xử lý chuỗi cho năm token. Các cạnh được tô đậm thể hiện cách đầu vào đi tới đầu ra thứ ba chỉ trong một tầng: phép tích chập với kích thước hạt nhân $k = 3$ nhìn thấy các lân cận của nó, cơ chế hồi tiếp truyền thông tin từng bước một dọc theo chuỗi, còn tự chú ý kết nối trực tiếp mọi vị trí với nhau. Bên dưới mỗi phần là độ dài đường truyền giữa các token ở xa và khả năng tính song song các đầu ra.](../img/mdl-attention-cnn-rnn-self-attention.svg)

<!--en:59403698-->
:Chi phí trên mỗi tầng khi ánh xạ $n$ token có số chiều $d$ sang $n$ token có số chiều $d$.

<!--en:83a8eff7-->
| loại tầng | độ phức tạp | số phép toán tuần tự | độ dài đường đi tối đa |

<!--en:9e063211-->
| tích chập (hạt nhân $k$) | $O(knd^2)$ | $O(1)$ | $O(n/k)$ |

<!--en:dc1110ce-->
| hồi tiếp | $O(nd^2)$ | $O(n)$ | $O(n)$ |

<!--en:30537b51-->
| tự chú ý | $O(nd^2+n^2d)$ | $O(1)$ | $O(1)$ |

<!--en:9dbc3cf4-->
Tự chú ý kết hợp $O(1)$ bước tuần tự (song song hóa hoàn toàn khi huấn luyện) với độ dài đường đi tối đa $O(1)$ giữa bất kỳ cặp token nào, loại bỏ chuỗi truyền gradient hồi tiếp dài $O(n)$ bước (:numref:`sec_bptt`). Cái giá phải trả là số hạng chấm điểm và trộn bậc hai $4n^2 d$, vốn vượt quá chi phí phép chiếu $8nd^2$ một khi $n > 2d$ ($n > 1{,}536$ đối với GPT-2 small).

<!--en:869d223f-->
### Lập trình

<!--en:a10417bb-->
Trong `MultiHeadAttention`, một tầng tuyến tính duy nhất tính đồng thời toàn bộ $H$ phép chiếu đầu chú ý, còn hàm `split_heads` đổi kích thước `(batch, length, H * d_h)` thành `(batch, H, length, d_h)` để `DotProductAttention` thực thi tất cả các đầu trong một phép toán theo batch duy nhất (:numref:`fig_head-split`). Theo quy ước của các mô hình Transformer hiện đại, các phép chiếu mặc định lược bỏ hệ số điều chỉnh cộng tính (`bias=False`). Tham số `num_kv_heads` hỗ trợ cơ chế chia sẻ đầu khóa–giá trị (:numref:`subsec_kv-head-sharing`).

<!--en:c0a58c1c-->
![Các đầu chú ý như những lát cắt của một phép chiếu duy nhất. Các truy vấn đã chiếu của $n$ token được cắt thành $H$ lát cột có bề rộng $d_h = d/H$, trở thành một trục đầu chú ý riêng biệt; mỗi đầu tự thực hiện chú ý độc lập, sau đó các đầu ra được đặt cạnh nhau trở lại trước phép chiếu đầu ra $\mathbf{W}_o$. Khóa và giá trị cũng được tách theo cùng cách đó.](../img/mdl-attention-head-split.svg)

<!--en:fd005a61-->
Hai hàm bổ trợ đổi kích thước và chuyển vị `split_heads` cùng `merge_heads` (:numref:`fig_head-split`) gập chiều cuối cùng $H d_h$ thành một trục đầu chú ý tường minh `(batch, num_heads, length, width)` trước bước chú ý rồi ghép nối lại $H$ đầu ra sau đó:

<!--en:5e388f4e-->
### Đầu học được trên tác vụ sao chép cả hai

<!--en:3f1d9e60-->
Bây giờ ta kiểm nghiệm `MultiHeadAttention` có bề rộng $d = 16$ trên tác vụ sao chép cả hai ($d_v = 8$, được đệm thêm các số không cho đủ bề rộng $16$; hai khóa $\mathbf{e}_1,
\mathbf{e}_2$ và truy vấn $\mathbf{e}_3$).

<!--en:31a7ba14-->
Huấn luyện hai hạt giống ngẫu nhiên cho mỗi cấu hình số lượng đầu $H \in \{1, 2, 4\}$ (tất cả đều có cùng tổng bề rộng $d = 16$ và số lượng tham số $1{,}024$) giúp so sánh sai số tái tạo tương đối cũng như trọng số chú ý $\alpha_1$ mà mỗi đầu đặt lên vector giá trị thứ nhất $\mathbf{v}_1$:

<!--en:d114c806-->
Mọi cấu hình đều có $4 \times 16^2 = 1{,}024$ tham số. Đúng như mệnh đề của ta dự đoán, cấu hình $H = 1$ bị chững lại ở cận $\sqrt{1/2} \approx 0.71$, trong khi $H \in \{2, 4\}$ học được các bộ trọng số phân biệt giữa các đầu và kéo sai số xuống mức $\sim 10^{-7}$.

<!--en:beca7c1b-->
### Chia sẻ khóa và giá trị

<!--en:464dc5de-->
Trong quá trình sinh tự hồi quy, các khóa và giá trị quá khứ được lưu vào bộ nhớ đệm để mỗi token mới có thể chú ý tới toàn bộ các vị trí trước đó mà không cần tính lại phép chiếu của chúng (:numref:`sec_kv-cache`). *Chú ý truy vấn theo nhóm* (GQA) :cite:`Ainslie.Lee-Thorp.Jong.ea.2023` giảm kích thước bộ nhớ đệm này đi hệ số $H /
H_\textrm{kv}$ bằng cách chia sẻ mỗi đầu khóa–giá trị cho một nhóm gồm $H /
H_\textrm{kv}$ đầu truy vấn; khi đặt $H_\textrm{kv} = 1$, ta thu được *chú ý đa truy vấn* (multi-query attention, MQA) :cite:`Shazeer.2019`.

<!--en:bd0eb6e6-->
Trên tác vụ sao chép cả hai, các đầu giá trị dùng chung bao phủ tối đa $H_\textrm{kv}
d_h$ tọa độ trên mỗi giá trị, nên việc khôi phục một giá trị $d_v$ chiều đòi hỏi $H_\textrm{kv} d_h \ge d_v$ (Bài tập :exref:`ex_multihead-sharing-keys-and-values`). Với $d = 16$ và $d_v = 8$, hai bố cục $(H, H_\textrm{kv}) = (2, 1)$ và $(4, 2)$ đều có $H_\textrm{kv} d_h =
8$ nên giải được tác vụ tới độ chính xác fp32, trong khi bố cục $(4, 1)$ chỉ có $H_\textrm{kv}
d_h = 4$ nên quay trở lại nút thắt cổ chai $0.71$ dù bốn đầu truy vấn của nó vẫn học được các bộ trọng số khác nhau:

<!--en:b43e5cd7-->
## Chú ý chéo

<!--en:55b15d40-->
Trong khi tự chú ý truyền cùng một chuỗi $\mathbf{X}$ làm truy vấn, khóa và giá trị (`attention(X, X, X)`), *chú ý chéo* (cross-attention) lấy truy vấn từ chuỗi đích $\mathbf{A}$ còn khóa và giá trị từ chuỗi nguồn $\mathbf{B}$ (`attention(A, B, B)`), tạo ra một hàng đầu ra cho mỗi token của $\mathbf{A}$. Các mô hình Transformer mã hóa–giải mã dùng chú ý chéo để đọc câu nguồn đã mã hóa trong quá trình dịch thuật, còn các mô hình đa phương thức dùng nó để cho các token văn bản truy vấn các đặc trưng thị giác :cite:`alayrac2022flamingo`.

<!--en:69f61a19-->
Tuy nhiên, ngay cả khi có nhiều đầu chú ý, tự chú ý vẫn mù trước trật tự từ: việc hoán đổi *Alice* và *Bob* trong câu *"Alice gave Bob the book"* không làm thay đổi đầu ra tại *gave*. Việc đưa trật tự chuỗi vào mô hình là chủ đề của :numref:`sec_positional-information`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:656c96ac-->
Tự chú ý chiếu mỗi token của chuỗi thành một truy vấn, một khóa và một giá trị, kết nối mọi cặp vị trí chỉ trong $O(1)$ bước tuần tự và độ dài đường đi $O(1)$ với chi phí $O(nd^2 + n^2d)$ FLOP. Vì một đầu đơn lẻ chỉ lập được một hỗn hợp lồi các giá trị cho mỗi truy vấn, bất kỳ đầu đơn lẻ nào cũng chịu sai số bình phương tương đối tối thiểu bằng $1/2$ khi phải đồng thời truy xuất hai giá trị độc lập. Chú ý đa đầu khắc phục nút thắt này bằng cách chạy song song $H$ đầu không gian con có bề rộng $d_h = d/H$ rồi kết hợp đầu ra của chúng qua $\mathbf{W}_o$, tiêu tốn $4d^2$ tham số và $8nd^2 + 4n^2d$ FLOP không phụ thuộc vào $H$. Chú ý truy vấn theo nhóm và chú ý đa truy vấn chia sẻ $H_\textrm{kv} < H$ đầu khóa–giá trị giữa các nhóm truy vấn để thu gọn bộ nhớ đệm khi sinh văn bản đi hệ số $H/H_\textrm{kv}$, vẫn bảo toàn năng lực truy xuất chừng nào bề rộng giá trị dùng chung $H_\textrm{kv} d_h$ đủ chứa các đặc trưng cần lấy.

<!--en:2294243a-->
## Bài tập

<!--en:f62bba76-->
1. [code] **Các đầu chú ý hẹp.** Với $d_h = d/H$, số hạng bậc cao nhất trong :eqref:`eq_multihead-flops` không phụ thuộc vào $H$, khiến việc tăng số đầu có vẻ như hoàn toàn miễn phí cho tới tận $H = d$. Xét một đầu có các điểm số $\mathbf{q}^\top \mathbf{k}_j / \sqrt{d_h}$ trên các khóa $\mathbf{k}_1,
   \ldots, \mathbf{k}_m \in \mathbb{R}^{d_h}$ và không dùng mặt nạ. Ta gọi một truy vấn là sắc nhọn tại khóa $j$ nếu trọng số của nó tập trung vào $\mathbf{k}_j$ khi nhân truy vấn đó với một hệ số tỷ lệ tăng không bị chặn.
    1. Với $d_h = 1$ và các khóa vô hướng đôi một phân biệt, hãy chứng minh rằng trọng số của mọi truy vấn đều biến thiên đơn điệu theo $k_j$. Từ đó hãy kết luận rằng các truy vấn của một đầu như vậy chỉ có thể sắc nhọn tại khóa lớn nhất hoặc khóa nhỏ nhất.
    1. Hãy chứng minh rằng với $d_h = 2$, ta có thể chọn các khóa và truy vấn sao cho mỗi truy vấn trong $n$ truy vấn đều sắc nhọn tại một khóa tùy chọn bất kỳ, đối với mọi phép gán truy vấn vào khóa.
    1. Hãy dùng hai kết quả trên để nêu rõ tầng chú ý phải đánh đổi những khuôn mẫu chú ý nào khi $H$ tiến dần tới $d$.
    1. Hãy đo thời gian chạy lượt truyền xuôi của `MultiHeadAttention` với dropout bằng 0 cho tự chú ý có $d = 256$ và $n = 512$ trên một minibatch gồm $8$ chuỗi với $H \in \{1, 2, 4, 8, 16, 32, 64\}$. Hãy thực hiện một lệnh gọi khởi động trước và chờ kết quả hoàn tất trước khi bấm dừng đồng hồ. Hãy báo cáo tỷ số thời gian giữa cấu hình chậm nhất và cấu hình nhanh nhất. Hãy chỉ ra phần chi phí tăng theo $H$ bị lược bỏ khỏi :eqref:`eq_multihead-flops`, và kiểm tra xem phần chi phí đó có giải thích được xu hướng đo được hay không.
   :exlabel:`ex_multihead-narrow-heads`

<!--en:2bd25bf1-->
1. [code] **Các đầu chú ý dưới dạng lát cắt.** Lớp `MultiHeadAttention` tính một phép chiếu có bề rộng $d$ cho từng thành phần truy vấn, khóa và giá trị rồi tách kết quả thành các đầu bằng `split_heads`.
    1. Đầu thứ $i$ sở hữu một lát cắt trên các đặc trưng đầu ra của `W_q`, `W_k` và `W_v`. Hãy xác định những đặc trưng đầu vào nào của `W_o` nhận đầu ra từ đầu đó. Hãy viết một lượt truyền xuôi lặp qua từng đầu, áp dụng các phép chiếu đã cắt lát và gọi `d2l.DotProductAttention` mỗi đầu một lần. Hãy kiểm chứng trên dữ liệu đầu vào ngẫu nhiên có mặt nạ đệm rằng kết quả khớp với `MultiHeadAttention` khi dropout bằng 0, sau đó mở rộng vòng lặp cho trường hợp `num_kv_heads < num_heads`.
    1. Hãy thay phần thân của `split_heads` bằng `X.reshape(X.shape[0], num_heads, X.shape[1], -1)`, vốn trả về một tensor có cùng kích thước. Hãy mô tả xem mỗi "đầu" lúc này nắm giữ những con số nào, chỉ ra trên đầu vào ngẫu nhiên rằng kết quả đầu ra bị thay đổi, và giải thích vì sao không phép kiểm tra kích thước nào phát hiện được sai sót này. Những độ dài và bề rộng đầu vào nào (nếu có) làm cho hai phiên bản cho cùng kết quả?

<!--en:88289fc0-->
1. **Hoán vị chuỗi nguồn.** Trong chú ý chéo, các truy vấn đến từ $\mathbf{A} \in \mathbb{R}^{n \times d}$ còn các khóa và giá trị đến từ $\mathbf{B} \in \mathbb{R}^{m \times d}$, cả hai đều không mang thông tin vị trí. Gọi $\boldsymbol{\Pi}$ là một ma trận hoán vị kích thước $m \times m$.
    1. Hãy chứng minh rằng việc thay $\mathbf{B}$ bằng $\boldsymbol{\Pi}\mathbf{B}$ ở cả đối số khóa lẫn đối số giá trị giữ nguyên đầu ra của `MultiHeadAttention` khi không áp dụng mặt nạ, còn nếu chỉ thay riêng ở đối số khóa thì nhìn chung đầu ra sẽ thay đổi.
    1. Bây giờ giả sử một mặt nạ đệm chỉ đánh dấu $\ell$ hàng đầu tiên của $\mathbf{B}$ là hợp lệ. Những phép hoán vị nào giữ nguyên đầu ra khi mặt nạ được giữ cố định?
   :exlabel:`ex_multihead-permuting-the-source`

<!--en:eb00465c-->
1. [code] **Các đầu gần như giống hệt nhau.** ● Hai đầu có trọng số $(0.5 + \epsilon, 0.5 - \epsilon)$ và $(0.5 - \epsilon, 0.5 +
   \epsilon)$ cung cấp hai hỗn hợp phân biệt, nên tầng đọc ra tuyến tính nghịch đảo chính xác chúng với mọi $\epsilon > 0$.
    1. Hãy viết ma trận trộn kích thước $2 \times 2$, tính các trị riêng và vector riêng của nó, rồi biểu diễn hệ số điều kiện của ma trận đó theo $\epsilon$.
    1. Hãy cộng nhiễu Gauss độc lập có độ lệch chuẩn $\sigma = 0.01$ vào cả hai hỗn hợp và đo sai số bằng hàm `readout_error` ứng với $\epsilon \in \{0.4, 0.1, 0.03, 0.01, 0.003, 0.001\}$. Hãy vẽ đồ thị sai số theo $\epsilon$ trên hai trục logarit, đọc hệ số góc trên đoạn thẳng của đường cong và giải thích hệ số góc đó bằng hệ số điều kiện tìm được ở câu (a).
    1. Mọi đầu của một tầng vừa mới khởi tạo đều gán trọng số cho hai vị trí của tác vụ sao chép cả hai ở gần mức $(0.5, 0.5)$. Hãy sửa hàm `train_copy_both` để ghi lại sai số tương đối cùng các trọng số của từng đầu sau mỗi 20 bước, rồi vẽ đồ thị cả hai đại lượng cho trường hợp $H = 2$. Hãy dùng tính chất điều kiện của ma trận trộn để giải thích hình dạng đường cong sai số trong vài trăm bước đầu tiên. Hãy lặp lại thí nghiệm với $H = 8$ và phân loại các đầu thu được lúc cuối vào ba nhóm: gần như one-hot, mềm nhưng phân biệt, và gần như trùng lặp với một đầu khác.
   :exlabel:`ex_multihead-nearly-identical-heads`

<!--en:9c826093-->
1. **Cận sai số thực sự đếm điều gì.** ● Mệnh đề trong :numref:`subsec_one-mixture-bottleneck` cố định các trọng số softmax, nhưng cận sai số của nó thực chất dựa trên một dữ kiện yếu hơn: tầng đọc ra chỉ nhận một vector duy nhất $\mathbf{m} \in \mathbb{R}^{d_v}$ mà phải tái tạo vector mục tiêu $\mathbf{t} \in \mathbb{R}^{2d_v}$.
    1. Giả sử $\mathbf{m} \in \mathbb{R}^{d_v}$ là một hàm bất kỳ theo $\mathbf{v}_1$ và $\mathbf{v}_2$ (kể cả một hỗn hợp có trọng số phụ thuộc vào các giá trị), và $\mathbf{W}_o \in \mathbb{R}^{d_v
       \times 2d_v}$ là một ma trận bất kỳ. Hãy chứng minh rằng
       $$\mathbb{E}\,\|\mathbf{m}\mathbf{W}_o - \mathbf{t}\|^2 \geq \tfrac{1}{2}\, \mathbb{E}\,\|\mathbf{t}\|^2.$$
       Từ đó hãy kết luận rằng các khóa phụ thuộc nội dung, việc xếp thêm nhiều tầng hay kết nối phần dư đều không phá vỡ được cận này chừng nào phép đọc ra còn tuyến tính và chỉ nhận vào $d_v$ con số.
    1. Một tầng có bề rộng $d$ với hai đầu bề rộng $d_h = d/2$ nhận vào các giá trị $\mathbf{v}_1, \mathbf{v}_2 \in \mathbb{R}^{d/2}$ được đệm thêm các số không lên bề rộng $d$. Hãy chỉ ra các trọng số chú ý của từng đầu, các ma trận chiếu giá trị $\mathbf{W}_i^{(v)}$ và ma trận chiếu đầu ra $\mathbf{W}_o$ giải chính xác tác vụ trên. Hãy so sánh các trọng số bạn chọn với những trọng số in ra trong :numref:`subsec_copy-both-learned`.
    1. Hãy tổng quát hóa mệnh đề cho $k$ vị trí nguồn chứa các giá trị Gauss chuẩn độc lập $\mathbf{v}_1, \ldots, \mathbf{v}_k \in
       \mathbb{R}^{d_v}$ với vector mục tiêu $[\mathbf{v}_1; \ldots;
       \mathbf{v}_k]$. Mỗi đầu trong $H$ đầu áp dụng một bộ trọng số cố định lên các giá trị, trong đó các trọng số của đầu thứ $i$ tạo thành hàng thứ $i$ của ma trận $\mathbf{A} \in \mathbb{R}^{H \times k}$, và tầng đọc ra tuyến tính quan sát toàn bộ $H$ hỗn hợp. Hãy chứng minh rằng sai số bình phương tương đối tốt nhất là
       $$1 - \frac{\operatorname{rank}(\mathbf{A})}{k},$$
       và các trọng số softmax (vốn có mọi phần tử đều dương) hoàn toàn có thể đạt được $\operatorname{rank}(\mathbf{A}) = \min(H, k)$.
   :exlabel:`ex_multihead-what-the-bound-counts`

<!--en:a3a272ee-->
1. [code] **Chia sẻ khóa và giá trị trên tác vụ sao chép cả hai.** ● Xét một tầng bề rộng $d$ gồm $H$ đầu truy vấn bề rộng $d_h = d/H$ và $H_\textrm{kv} < H$ đầu khóa–giá trị.
    1. Hãy dùng phép đếm số chiều ở Bài tập :exref:`ex_multihead-what-the-bound-counts` để chứng minh rằng tầng này chỉ có thể giải được tác vụ nếu $H_\textrm{kv} d_h \ge d_v$, và điều kiện này cũng là điều kiện đủ.
    1. Hãy huấn luyện một tầng bằng `train_copy_both(2, 1)`, trong đó hai đầu truy vấn dùng chung một đầu khóa–giá trị. Hãy tìm những tham số khác nhau giữa hai đầu và những tham số chúng dùng chung, đồng thời giải thích từ bản chất của tác vụ sao chép cả hai vì sao sự khác biệt buộc phải nằm ở đúng nơi bạn tìm thấy.
   :exlabel:`ex_multihead-sharing-keys-and-values`

<!--en:8c0660d6-->
[Thảo luận](https://d2l.discourse.group/t/36770)

<!--en:fb0a1644-->
Tự chú ý, chú ý đa đầu và chia sẻ khóa–giá trị<br>**tự chú ý · nút thắt hỗn hợp của một đầu đơn lẻ · các đầu không gian con song song · số lượng tham số và FLOP · GQA và MQA**

<!--en:629dbed1-->
::: {.slide title="Vì sao một chuỗi phải tự truy vấn chính nó theo nhiều cách"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:913159b7-->
- **Nhiều đối số cú pháp:** Trong câu *"Alice gave Bob the book"*, việc hiểu động từ *gave* đòi hỏi xác định người trao (*Alice*), người nhận (*Bob*) và vật được trao (*book*).

<!--en:b1a1ec0c-->
- **Nút thắt một đầu chú ý:** Một đầu chú ý đơn lẻ chỉ tính *một* phân phối xác suất cho mỗi truy vấn và trả về một vector pha trộn duy nhất ($64$ số thực dấu phẩy động trong GPT-2 small), lấy trung bình gộp mọi đối số được chú ý lại với nhau.

<!--en:289c384d-->
- **Các đầu không gian con song song:** Chạy song song $H$ phép tra cứu độc lập cho phép một token truy xuất đồng thời nhiều đối số phân biệt.

<!--en:23178c32-->
::: {.slide title="Tự chú ý: ba phép chiếu học được cho mỗi token"}

<!--en:bbfaf4b0-->
[Công thức tự chú ý]{.kicker}

<!--en:860561a9-->
- **Ba vai trò tách biệt từ một đầu vào $\mathbf{X} \in \mathbb{R}^{n \times d}$:**
  $$\textrm{SelfAttention}(\mathbf{X}) = \mathrm{softmax}\!\left(\frac{(\mathbf{X}\mathbf{W}_q)(\mathbf{X}\mathbf{W}_k)^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_v$$

<!--en:99dc0daf-->
- **Truy vấn ($\mathbf{q}_i = \mathbf{x}_i \mathbf{W}_q$):** Những đặc trưng ngữ cảnh mà vị trí $i$ tìm kiếm.

<!--en:1ea92cb9-->
- **Khóa ($\mathbf{k}_j = \mathbf{x}_j \mathbf{W}_k$) và giá trị ($\mathbf{v}_j = \mathbf{x}_j \mathbf{W}_v$):** Những gì vị trí $j$ chào mời và vector nội dung mà nó trả về khi được chọn.

<!--en:8852c9e9-->
::: {.slide title="Vì sao truy vấn và khóa cần các ma trận riêng biệt"}

<!--en:ecf8bbbc-->
[Tính bất đối xứng của tra cứu]{.kicker}

<!--en:75e169c3-->
- **Bẫy đối xứng nửa xác định dương ($\mathbf{W}_q = \mathbf{W}_k = \mathbf{W}$):** Đặt $\mathbf{u}_i = \mathbf{x}_i \mathbf{W}$ khiến ma trận điểm số $s_{ij} = \mathbf{u}_i^\top \mathbf{u}_j / \sqrt{d_h}$ trở nên đối xứng và nửa xác định dương.

<!--en:cd99b9cb-->
- **Cận tự ái lực Cauchy–Schwarz:**
  $$s_{ij} \le \sqrt{s_{ii}\,s_{jj}}$$

<!--en:2cc5405c-->
- **Chế độ lỗi ngôn ngữ học:** Điểm số bị đối xứng ($s_{ij} = s_{ji}$), và do $s_{ij} \le \max(s_{ii}, s_{jj})$ nên một động từ và một danh từ không bao giờ có thể *cùng* ưu tiên từ kia hơn chính bản thân nó. Hai ma trận riêng $\mathbf{W}_q \neq \mathbf{W}_k$ gỡ bỏ cả hai giới hạn này.

<!--en:28f93a01-->
::: {.slide title="Ví dụ minh họa: một đầu chú ý trên câu năm từ"}

<!--en:97c38671-->
[Theo dõi tự chú ý]{.kicker}

<!--en:02917136-->
Biểu diễn mỗi từ trong *"Alice gave Bob the book"* bằng một vector $9\text{D}$ nối vector one-hot vai trò ngữ pháp $4\text{D}$ với vector one-hot chỉ báo từ $5\text{D}$, với bề rộng đầu chú ý $d_h = 2$:

<!--en:861bbde8-->
| Token | Vai trò ngữ pháp | Truy vấn $\mathbf{x}_i\mathbf{W}_q$ | Khóa $\mathbf{x}_i\mathbf{W}_k$ |

<!--en:8f58c532-->
| *Alice, Bob* | Người | $(1, -1)$ | $(1, 1)$ |

<!--en:a78be9d0-->
| *gave* | Hành động (động từ) | $(1, 1)$ | $(1, -1)$ |

<!--en:a27ce4fd-->
| *book* | Đồ vật | $(1, -1)$ | $(1, 1)$ |

<!--en:cbe2064b-->
| *the* | Từ hư | $(0, 0)$ | $(0, 0)$ |

<!--en:f527de4c-->
- **Chấm điểm cho *gave*:** Truy vấn $(1, 1)$ của nó có tích vô hướng bằng $2$ với khóa $(1, 1)$ của mỗi danh từ và bằng $0$ với *gave* cùng *the*.

<!--en:3b0018f6-->
- **Chuẩn hóa tỷ lệ và softmax:** Chia cho $\sqrt{2}$ cho điểm số $1.41$ trên ba danh từ và $0$ ở các vị trí khác, thu được trọng số $e^{1.41}/(3e^{1.41}+2) \approx \mathbf{0.29}$ cho mỗi danh từ và $\mathbf{0.07}$ trên *gave* cùng *the*.

<!--en:ea20b190-->
::: {.slide title="Trực quan hóa một đầu chú ý trên câu 'Alice gave Bob the book'"}

<!--en:064c597f-->
[Hình học và che mặt nạ nhân quả]{.kicker}

<!--en:aba99a9a-->
![Một đầu tự chú ý chấm điểm từ "gave" đối chiếu với cả năm từ.](../img/mdl-attention-self-attention.svg){.nostretch width=90%}

<!--en:e9abe0bc-->
::: {.slide title="Tính toán một đầu chú ý trên câu 'Alice gave Bob the book'"}

<!--en:064c597f-2-->
[Hình học và che mặt nạ nhân quả]{.kicker}

<!--en:92f06108-->
::: {.slide title="Nút thắt một đầu chú ý: tác vụ sao chép cả hai"}

<!--en:b8e68af2-->
[Giới hạn lý thuyết thông tin]{.kicker}

<!--en:cb15d985-->
Trong câu ví dụ, *gave* nhận một tổ hợp pha trộn bằng nhau $0.29\,\mathbf{v}_{\textrm{Alice}} + 0.29\,\mathbf{v}_{\textrm{Bob}} + 0.29\,\mathbf{v}_{\textrm{book}}$. Để định lượng lý do một đầu đơn lẻ không thể tách gỡ nhiều đối số, ta định nghĩa **tác vụ sao chép cả hai**:

<!--en:bb10351d-->
- **Thiết lập:** Hai vị trí nguồn lưu các giá trị Gauss độc lập $\mathbf{v}_1, \mathbf{v}_2 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_v})$ với các khóa cố định chỉ phụ thuộc vị trí; một truy vấn phải xuất ra $\mathbf{t} = [\mathbf{v}_1; \mathbf{v}_2] \in \mathbb{R}^{2d_v}$ qua tầng đọc ra tuyến tính.

<!--en:141693ee-->
- **Nút thắt một hỗn hợp:** Vì các khóa cố định, một đầu chú ý đơn lẻ gán cặp trọng số cố định $(\alpha_1, \alpha_2)$ và chỉ giao cho tầng đọc ra *một* vector $d_v$ chiều $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$.

<!--en:3cb86014-->
![Một đầu chú ý chỉ tạo ra một hỗn hợp pha trộn duy nhất; hai đầu chú ý cung cấp hai hỗn hợp độc lập.](../img/mdl-attention-one-head-averages.svg){.nostretch width=100%}

<!--en:71066c75-->
::: {.slide title="Định lý: bất kỳ đầu chú ý đơn lẻ nào cũng đánh mất một nửa phương sai"}

<!--en:4967cfe6-->
[Chứng minh cận dưới]{.kicker}

<!--en:48151b9e-->
- **Ước lượng Bayes tối ưu:** Cho $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$, ước lượng MSE tối thiểu của $\mathbf{v}_1$ là $\mathbb{E}[\mathbf{v}_1 \mid \mathbf{m}] = \frac{\alpha_1}{\alpha_1^2 + \alpha_2^2}\,\mathbf{m}$, để lại phương sai phần dư $\frac{\alpha_2^2}{\alpha_1^2 + \alpha_2^2}$.

<!--en:878adbad-->
- **Bảo toàn sai số:** Việc ước lượng $\mathbf{v}_2$ để lại phương sai phần dư $\frac{\alpha_1^2}{\alpha_1^2 + \alpha_2^2}$; tổng của hai phương sai phần dư bằng $1$ trên tổng phương sai mục tiêu bằng $2$, dẫn đến MSE tương đối bằng **$1/2$** (sai số RMS $\sqrt{1/2} \approx 0.707$) với *mọi* cặp $(\alpha_1, \alpha_2)$.

<!--en:1c8e1201-->
- **Hai đầu nghịch đảo chính xác:** Hai bộ trọng số khác nhau tạo thành một ma trận trộn kích thước $2 \times 2$ khả nghịch.

<!--en:6d32d664-->
::: {.slide title="Hai đầu chú ý nghịch đảo hỗn hợp đạt tới độ chính xác máy"}

<!--en:63718f6d-->
[Kiểm chứng thực nghiệm]{.kicker}

<!--en:4b35ed12-->
Hai đầu chú ý có bộ trọng số khác nhau (ngay cả các trọng số mềm như $(0.88, 0.12)$ và $(0.12, 0.88)$) cung cấp hai hỗn hợp độc lập tuyến tính $[\mathbf{m}_1; \mathbf{m}_2] \in \mathbb{R}^{2d_v}$ mà một tầng đọc ra tuyến tính có thể nghịch đảo tới độ chính xác `float32`:

<!--en:867609d4-->
Việc khôi phục $k$ giá trị độc lập $d_v$ chiều đòi hỏi đồng thời hai nguồn lực: (1) **ít nhất $k$ bộ trọng số chú ý độc lập tuyến tính** ($\operatorname{rank}(\mathbf{A}) = k$), và (2) **ít nhất $k\,d_v$ tọa độ đầu ra tổng cộng** (không gian chứa).

<!--en:35d1c339-->
::: {.slide title="Chú ý đa đầu: các phép tra cứu không gian con song song"}

<!--en:63cf87bb-->
[Kiến trúc đa đầu]{.kicker}

<!--en:72ec7b7c-->
- **Các phép chiếu không gian con ($i = 1, \ldots, H$):** Mỗi đầu thứ $i$ chiếu $\mathbf{X} \in \mathbb{R}^{n \times d}$ sang bề rộng $d_h = d/H$ thông qua $\mathbf{W}_i^{(q)}, \mathbf{W}_i^{(k)}, \mathbf{W}_i^{(v)} \in \mathbb{R}^{d \times d_h}$:
  $$\mathbf{Z}_i = \mathrm{softmax}\!\left(\frac{(\mathbf{X}\mathbf{W}_i^{(q)})(\mathbf{X}\mathbf{W}_i^{(k)})^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_i^{(v)}$$

<!--en:f5f4b316-->
- **Ghép nối và phép chiếu đầu ra:** Ghép nối toàn bộ $H$ đầu ra thành kích thước $n \times H d_h$ rồi trộn thông tin giữa các đầu bằng $\mathbf{W}_o \in \mathbb{R}^{H d_h \times d}$:
  $$\textrm{MHA}(\mathbf{X}) = [\mathbf{Z}_1, \ldots, \mathbf{Z}_H]\,\mathbf{W}_o \in \mathbb{R}^{n \times d}$$

<!--en:097d2bc0-->
![Chú ý đa đầu thực hiện song song H phép tra cứu trên các không gian con rồi chiếu đầu ra ghép nối của chúng.](../img/mdl-attention-multi-head.svg){.nostretch width=100%}

<!--en:2ae790b2-->
::: {.slide title="Số tham số và số FLOP không phụ thuộc vào H"}

<!--en:0b56ca18-->
[Độ phức tạp tính toán]{.kicker}

<!--en:f70d4a42-->
- **Độ phức tạp bậc cao nhất (với $d_h = d / H$):**
  $$\textrm{Params} = 4d^2, \qquad \textrm{FLOPs} = 8nd^2 + 4n^2 d$$

<!--en:652f4034-->
- **Tầng GPT-2 small ($d = 768, n = 1{,}024$):** $2.36\text{M}$ tham số, $4.83\text{ GFLOPs}$ cho các phép chiếu và $3.22\text{ GFLOPs}$ cho bước chấm điểm cùng trộn giá trị, hoàn toàn giống nhau dù $H = 1$ hay $H = 12$.

<!--en:b6e0d5c7-->
- **Vì sao không chọn $H = d$ ($d_h = 1$)?** Tại $d_h = 1$, các điểm số vô hướng $q_i k_j$ biến thiên đơn điệu theo $k_j$, nên các truy vấn chỉ có thể tập trung sắc nhọn vào các khóa cực trị.

<!--en:08ed6180-->
::: {.slide title="So sánh tích chập, hồi tiếp và chú ý"}

<!--en:4bd45711-->
[Phân loại các tầng xử lý chuỗi]{.kicker}

<!--en:3ab708a0-->
| Loại tầng | Độ phức tạp FLOP | Số bước tuần tự | Độ dài đường đi tối đa |

<!--en:425f27f4-->
| **Tích chập 1D (hạt nhân $k$)** | $O(knd^2)$ | $O(1)$ | $O(n/k)$ |

<!--en:638c75be-->
| **Hồi tiếp (RNN)** | $O(nd^2)$ | $O(n)$ | $O(n)$ |

<!--en:93ee534e-->
| **Tự chú ý** | $O(nd^2 + n^2d)$ | **$O(1)$** | **$O(1)$** |

<!--en:5aed5527-->
- Tự chú ý đạt đồng thời độ sâu huấn luyện song song $O(1)$ và độ dài đường truyền trực tiếp giữa hai token bất kỳ $O(1)$; số hạng $4n^2d$ của nó chỉ vượt qua $8nd^2$ khi $n > 2d$.

<!--en:370a67c4-->
![Tính kết nối, độ dài đường truyền và mức độ song song của tích chập, hồi tiếp và tự chú ý.](../img/mdl-attention-cnn-rnn-self-attention.svg){.nostretch width=100%}

<!--en:fa2722e1-->
::: {.slide title="Vector hóa các đầu chú ý bằng đổi kích thước và chuyển vị tensor"}

<!--en:db66b284-->
[Trục đầu chú ý theo batch]{.kicker}

<!--en:ddaf6310-->
- Thay vì gọi $H$ phép nhân ma trận riêng lẻ trong một vòng lặp Python, ta chiếu toàn bộ các đầu chú ý cùng lúc thành kích thước `(batch, n, H * d_h)`.

<!--en:55afb9a1-->
- **`split_heads`:** Đổi kích thước trục đặc trưng thành `(batch, n, H, d_h)` rồi chuyển vị hai trục `1` và `2` thành `(batch, H, n, d_h)` để `H` đóng vai trò một chiều batch.

<!--en:334952a6-->
- **`merge_heads`:** Hoán đổi hai trục `1` và `2` trở lại rồi trải phẳng `(H, d_h)` thành `H * d_h` trước khi nhân với $\mathbf{W}_o$.

<!--en:6af436e6-->
![Tách một tensor đã chiếu kích thước (n, d) thành H đầu chú ý có bề rộng d_h = d/H.](../img/mdl-attention-head-split.svg){.nostretch width=100%}

<!--en:ce33121d-->
::: {.slide title="Lập trình MultiHeadAttention"}

<!--en:f18ec381-->
[Lập trình mô-đun]{.kicker}

<!--en:ca0b4701-->
Một mô-đun duy nhất bao quát cả chú ý đa đầu (`num_kv_heads = num_heads`) lẫn chú ý truy vấn theo nhóm (`num_kv_heads < num_heads`). Hàm khởi tạo định cỡ các phép chiếu khóa và giá trị theo `num_kv_heads`:

<!--en:df85fa8b-->
::: {.slide title="Lập trình MultiHeadAttention (tiếp theo)"}

<!--en:f18ec381-2-->
[Lập trình mô-đun]{.kicker}

<!--en:03e5b86b-->
Lượt truyền xuôi tách các đầu chú ý, lặp lại mỗi đầu khóa–giá trị qua nhóm truy vấn tương ứng rồi tính chú ý:

<!--en:9c538dbd-->
::: {.slide title="Cạm bẫy: đổi kích thước trực tiếp sang (B, H, n, d_h)"}

<!--en:8d193ffc-->
[Lỗi tensor âm thầm]{.kicker}

<!--en:9095a8ae-->
- **Đúng (đổi kích thước rồi hoán đổi trục 1 và 2):** Tách vector $d$ chiều của mỗi token thành $H$ khối có bề rộng $d_h$.

<!--en:97d83595-->
- **Sai (`X.reshape(B, H, n, d_h)`):** Vì bộ nhớ được sắp xếp ưu tiên theo hàng dọc theo trục chuỗi $n$, việc đổi kích thước trực tiếp sẽ gom $n/H$ *token* đầu tiên vào "đầu 0".

<!--en:8c07284f-->
- **Trùng khớp kích thước nguy hiểm:** Cả hai cách đều trả về kích thước `(B, H, n, d_h)`, nên không phép kiểm tra kích thước nào phát hiện được lỗi này.

<!--en:cd3e01aa-->
::: {.slide title="Các tầng đa đầu đã huấn luyện trên tác vụ sao chép cả hai"}

<!--en:63718f6d-2-->
[Kiểm chứng thực nghiệm]{.kicker}

<!--en:34c1f832-->
Huấn luyện `MultiHeadAttention` ($d = 16$, các giá trị $d_v = 8$ được đệm lên $16$, mọi mô hình đều có $4 \times 16^2 = 1{,}024$ tham số) trong $2{,}000$ bước Adam trên tác vụ sao chép cả hai:

<!--en:b7a9f3b2-->
- **Cấu hình $H = 1$ đầu:** Chững lại ở sai số tương đối $0.71 \approx \sqrt{1/2}$ với trọng số chú ý gần $(0.50, 0.50)$, khớp đúng với định lý.

<!--en:c5aa7129-->
- **Cấu hình $H \in \{2, 4\}$ đầu:** Tự động chuyên biệt hóa (một đầu đặt trọng số $> 0.80$ vào $\mathbf{v}_1$ trong khi một đầu khác đặt $< 0.20$ vào $\mathbf{v}_1$), kéo sai số tương đối xuống tới ngưỡng làm tròn `float32` ($\sim 10^{-7}$).

<!--en:6e99c590-->
::: {.slide title="Chú ý truy vấn theo nhóm (GQA) và chú ý đa truy vấn (MQA)"}

<!--en:88e40e22-->
[Chia sẻ đầu khóa–giá trị]{.kicker}

<!--en:6067d522-->
- **Nút thắt khi sinh chuỗi:** Giải mã tự hồi quy phải lưu đệm các khóa và giá trị quá khứ trong bộ nhớ GPU ($2 \cdot H \cdot d_h$ số thực trên mỗi token ở mỗi tầng).

<!--en:5e53a177-->
- **GQA ($H_{\textrm{kv}} < H$) và MQA ($H_{\textrm{kv}} = 1$):** Chia sẻ mỗi đầu khóa–giá trị cho một nhóm gồm $H / H_{\textrm{kv}}$ đầu truy vấn, cắt giảm bộ nhớ đệm KV đi $H / H_{\textrm{kv}}$ lần (ví dụ: giảm từ $36\text{ KiB} \to 12\text{ KiB}$/token trên GPT-2 small 16-bit khi giảm $12 \to 4$).

<!--en:e79e3c2e-->
- **Điều kiện dung lượng không gian con:** Các đầu giá trị dùng chung bao phủ $H_{\textrm{kv}} d_h$ tọa độ mỗi token, nên để sao chép các giá trị $d_v$ chiều cần thỏa mãn $H_{\textrm{kv}} d_h \ge d_v$:

<!--en:11758bf4-->
![Các cấu trúc chia sẻ đầu khóa–giá trị của MHA, GQA và MQA.](../img/mdl-transformers-gqa.svg){.nostretch width=100%}

<!--en:eb302660-->
::: {.slide title="Kiểm nghiệm chia sẻ đầu khóa–giá trị trên tác vụ sao chép cả hai"}

<!--en:63a4df4c-->
[Thí nghiệm GQA và MQA]{.kicker}

<!--en:3d36885e-->
Đánh giá các cấu hình $(H, H_{\textrm{kv}}) \in \{(2, 1), (4, 2), (4, 1)\}$ với $d = 16$ và $d_v = 8$ xác nhận ngưỡng dung lượng không gian con $H_{\textrm{kv}} d_h \ge d_v$:

<!--en:656fed8b-->
- **Đủ bề rộng giá trị ($(2, 1)$ và $(4, 2)$):** Cả hai đều có $H_{\textrm{kv}} d_h = 8 = d_v$ và giải được tác vụ sao chép cả hai tới độ chính xác máy ($\sim 10^{-7}$) chỉ với $768$ tham số thay vì $1{,}024$.

<!--en:17410334-->
- **Thắt cổ chai giá trị ($(4, 1)$):** Có bốn đầu truy vấn (bốn bộ trọng số phân biệt) nhưng chỉ có $H_{\textrm{kv}} d_h = 1 \times 4 = 4 < 8$ tọa độ giá trị dùng chung, nên quay lại cận sai số $0.71$.

<!--en:cf220479-->
::: {.slide title="Tự chú ý so với chú ý chéo"}

<!--en:0bb26711-->
[Định tuyến đầu vào]{.kicker}

<!--en:2bb81190-->
- **Tự chú ý (`attention(X, X, X)`):** Truy vấn, khóa và giá trị đều xuất phát từ cùng một chuỗi $\mathbf{X} \in \mathbb{R}^{n \times d}$, tạo ra ma trận điểm số kích thước $n \times n$.

<!--en:1a3e9b40-->
- **Chú ý chéo (`attention(A, B, B)`):** Truy vấn đến từ chuỗi đích $\mathbf{A} \in \mathbb{R}^{n \times d}$ trong khi khóa và giá trị đến từ chuỗi nguồn $\mathbf{B} \in \mathbb{R}^{m \times d}$, tạo ra ma trận điểm số kích thước $n \times m$.

<!--en:2d72d086-->
- **Tính bất biến hoán vị nguồn:** Trong chú ý chéo không che mặt nạ, phép hoán vị các hàng của nguồn $\mathbf{B} \mapsto \boldsymbol{\Pi}\mathbf{B}$ giữ nguyên đầu ra tại mọi truy vấn của $\mathbf{A}$.

<!--en:21aa31d3-->
::: {.slide title="Kiểm tra khái niệm: số đầu chú ý, FLOP và dung lượng GQA"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:805ea78e-->
Kiểm tra mức độ hiểu của bạn về quy luật co giãn đa đầu và các cận dung lượng:

<!--en:5f1d915c-->
1. **Điểm giao cắt FLOP:** Với một tầng có bề rộng ẩn $d = 4{,}096$ và $H = 32$ đầu ($d_h = 128$), tại độ dài chuỗi $n$ bằng bao nhiêu thì số FLOP bậc hai của bước chấm điểm và trộn ($4n^2 d$) bằng với số FLOP tuyến tính của các phép chiếu QKVO ($8nd^2$)? Việc đổi $H$ lên $64$ có làm thay đổi điểm giao cắt này không?

<!--en:ef42c541-->
2. **Cận sao chép tổng quát cho $k$ giá trị:** Nếu một truy vấn đơn lẻ sử dụng $H$ đầu với ma trận trọng số chú ý cố định $\mathbf{A} \in \mathbb{R}^{H \times k}$ để truy xuất $k$ giá trị Gauss độc lập $[\mathbf{v}_1; \ldots; \mathbf{v}_k]$, sai số bình phương tương đối nhỏ nhất là bao nhiêu?

<!--en:9fe3f06f-->
3. **Tính bất biến trật tự từ:** Nếu ta hoán đổi *Alice* và *Bob* thành *"Bob gave Alice the book"*, liệu đầu ra tự chú ý không che mặt nạ tại *gave* có thay đổi khi dùng $H = 12$ đầu không?

<!--en:557b98b6-->
**Đáp án:**

<!--en:95eb8e22-->
1. **$n = 2d = 8{,}192$ token** ($4n^2d = 8nd^2 \iff n = 2d$). Việc đổi $H$ sang $64$ giữ nguyên cả hai số lượng FLOP bậc cao nhất cũng như điểm giao cắt.

<!--en:205a0e31-->
2. **$1 - \operatorname{rank}(\mathbf{A}) / k$** (với điều kiện đầu ra có đủ không gian chứa $H d_h \ge k d_v$); khi $H = 1$ và $k = 2$, $\operatorname{rank}(\mathbf{A}) = 1$ cho kết quả $1 - 1/2 = 1/2$.

<!--en:abe3e9d3-->
3. **Không.** Việc hoán đổi hai token chỉ hoán vị đồng thời cặp khóa và giá trị của chúng trên mọi đầu chú ý, nên tổng có trọng số tại *gave* hoàn toàn không đổi; đây chính là động lực cho các phép mã hóa vị trí (§{sec_positional-information}).

<!--en:0492d443-->
::: {.slide title="Tóm tắt: tự chú ý và chú ý đa đầu"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:f1d94201-->
| Khái niệm / biến thể | Biểu thức toán học / số chiều | Tham số và FLOP | Năng lực chính / nút thắt |

<!--en:b08a16e8-->
| **Một đầu đơn lẻ ($H=1$)** | $\mathrm{softmax}\!\left(\frac{\mathbf{X}\mathbf{W}_q(\mathbf{X}\mathbf{W}_k)^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_v$ | $3d d_h$ tham số; $O(nd d_h + n^2 d_h)$ | Tạo 1 hỗn hợp trên mỗi truy vấn; MSE $\ge 1/2$ khi sao chép 2 giá trị |

<!--en:9bf608b4-->
| **Tách riêng $\mathbf{W}_q \neq \mathbf{W}_k$** | Ma trận điểm số bất đối xứng $\mathbf{Q}\mathbf{K}^\top$ | Gỡ rời không gian con của truy vấn và khóa | Thoát khỏi cận nửa xác định dương $s_{ij} \le \sqrt{s_{ii}s_{jj}}$ của ánh xạ chung |

<!--en:cdfc0045-->
| **Đa đầu (MHA)** | $[\mathbf{Z}_1, \ldots, \mathbf{Z}_H]\mathbf{W}_o$, $d_h = d/H$ | **$4d^2$ tham số; $8nd^2 + 4n^2d$ FLOP** | $H$ hỗn hợp phân biệt mỗi truy vấn với chi phí không phụ thuộc $H$ |

<!--en:3d0b6926-->
| **Truy vấn theo nhóm (GQA)** | $H$ đầu truy vấn chia sẻ $H_{\textrm{kv}}$ đầu KV | $(2 + 2 H_{\textrm{kv}}/H)d^2$ tham số | Giảm bộ nhớ đệm KV khi sinh đi $H/H_{\textrm{kv}}$ lần; cần $H_{\textrm{kv}}d_h \ge d_v$ |

<!--en:a1ea2100-->
| **Đa truy vấn (MQA)** | Toàn bộ $H$ đầu truy vấn dùng chung $H_{\textrm{kv}} = 1$ đầu KV | $(2 + 2/H)d^2$ tham số | Giảm bộ nhớ đệm KV tối đa $H\times$ |

<!--en:a2172bd7-->
| **Chú ý chéo** | `attention(A, B, B)` ($n$ truy vấn, $m$ khóa) | $O((n+m)d^2 + nmd)$ FLOP | Định tuyến thông tin từ nguồn $\mathbf{B}$ sang đích $\mathbf{A}$ |
