<!--en:17f19eff-->
# Truy hồi trạng thái ma trận

<!--en:1408ca56-->
Các mô hình không gian trạng thái có chọn lọc của :numref:`sec_mamba` tự quyết định trên từng token xem thông tin nào cần giữ lại và giữ trong bao lâu, nhưng chúng ta vẫn chưa đặt câu hỏi một trạng thái kích thước cố định có thể lưu trữ và truy xuất bao nhiêu liên kết phân biệt. Phần lớn bài toán mô hình hóa ngôn ngữ đòi hỏi *truy hồi liên kết* (associative recall): gắn kết một khóa với một giá trị (`rate = 0.05`, hay *"Mira is the ship's engineer"*) rồi truy xuất lại đúng giá trị đó sau hàng trăm token khi khóa xuất hiện trở lại. Các mô hình Transformer giải bài toán truy hồi liên kết bằng cách giữ lại toàn bộ khóa và giá trị quá khứ trong bộ nhớ đệm KV tăng dần rồi so sánh truy vấn với tất cả chúng. Liệu một trạng thái hồi tiếp có kích thước cố định cũng có thể lưu trữ và truy xuất các cặp khóa–giá trị không, và dung lượng của nó co giãn thế nào theo kích thước trạng thái?

<!--en:7f17cf58-->
Câu trả lời là có, khi trạng thái là một *ma trận* $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ được cập nhật bằng cách cộng các tích ngoài $\mathbf{v}_t \mathbf{k}_t^\top$ và được truy vấn bằng phép nhân ma trận–vector $\mathbf{S}_t \mathbf{q}_t$. Chúng ta từng gặp hai trường hợp cụ thể của cấu trúc này: chú ý tuyến tính chưa chuẩn hóa (:numref:`sec_windowed-linear-attention`) và ma trận kênh-nhân-trạng-thái cỡ $H \times N$ của Mamba (:numref:`sec_mamba`). Dưới đây ta suy dẫn định luật chính xác về sai số truy xuất và co giãn dung lượng của các bộ nhớ ma trận tích ngoài, bổ sung hệ số suy giảm vô hướng phụ thuộc đầu vào để quên các cặp đã cũ, thiết lập *tính đối ngẫu không gian trạng thái* giữa truy hồi ma trận có suy giảm và chú ý tuyến tính che mặt nạ nhân quả, lập trình thuật toán huấn luyện theo khối hiệu quả phần cứng (`chunked_linear_attention`), đồng thời kiểm nghiệm xem các tầng `GatedLinearAttention` sau huấn luyện có tuân theo định luật dung lượng lý thuyết trên bài toán truy hồi liên kết đa truy vấn hay không.

<!--en:0c392e24-->
## Bộ nhớ liên kết

<!--en:73238bd4-->
### Ghi và đọc các cặp

<!--en:54eae992-->
Bộ nhớ liên kết đơn giản nhất lưu trữ các cặp bằng cách lấy tổng các tích ngoài. Xét một ví dụ minh họa nhỏ trong $\mathbb{R}^2$: gắn hai khóa đơn vị trực giao $\mathbf{k}_1 = (1, 0)^\top$ và $\mathbf{k}_2 = (0, 1)^\top$ với hai giá trị vô hướng $v_1 = 3$ và $v_2 = 5$ vào vector hàng $\mathbf{S} = v_1 \mathbf{k}_1^\top + v_2 \mathbf{k}_2^\top = (3, 5)$. Nhân với khóa nào sẽ truy xuất lại đúng giá trị của khóa đó mà không có sai số: $\mathbf{S}\mathbf{k}_1 = 3$ và $\mathbf{S}\mathbf{k}_2 = 5$. Tuy nhiên, ngay khi ta cộng thêm cặp thứ ba $\mathbf{k}_3 = (1, 1)^\top / \sqrt{2}$ với $v_3 = 7$, khóa $\mathbf{k}_3$ chồng lấp lên cả $\mathbf{k}_1$ và $\mathbf{k}_2$: $\mathbf{S}$ trở thành $(3 + 7/\sqrt{2}, 5 + 7/\sqrt{2}) \approx (7.95, 9.95)$, khiến việc truy vấn $\mathbf{k}_1$ trả về $7.95$ thay vì $3$. Không gian khóa hai chiều chỉ chứa được tối đa hai khóa trực giao mà không gây nhiễu chéo.

<!--en:d9f524c8-->
Trong trường hợp tổng quát, với các vector khóa $\mathbf{k}_t \in \mathbb{R}^{d_k}$, vector giá trị $\mathbf{v}_t \in \mathbb{R}^{d_v}$ và vector truy vấn $\mathbf{q}_t \in \mathbb{R}^{d_k}$, trạng thái là một ma trận $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ được cập nhật và đọc ra tại mỗi bước theo công thức:

<!--en:47fc06ed-->
Mỗi lượt ghi cộng thêm một ma trận hạng một $\mathbf{v}_t \mathbf{k}_t^\top$ ánh xạ hướng $\mathbf{k}_t$ tới $\mathbf{v}_t$, trong đó $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$ là các phép chiếu tuyến tính học được từ biểu diễn của token.

<!--en:c9c1690f-->
### Chú ý tuyến tính

<!--en:22ff05d5-->
Khai triển :eqref:`eq_ms-recurrence` từ $\mathbf{S}_0 = \mathbf{0}$ cho thấy một hệ thức truy hồi ma trận kiểu cộng thực chất tính chú ý tuyến tính nhân quả chưa chuẩn hóa (:numref:`sec_windowed-linear-attention`, :citet:`Katharopoulos.Vyas.Pappas.ea.2020`):

<!--en:6090a26e-->
Nếu nhóm ngoặc tính từ bên phải, mỗi đầu ra $\mathbf{y}_t$ đánh trọng số cho mọi giá trị quá khứ $\mathbf{v}_s$ bằng độ tương đồng tích vô hướng $\mathbf{k}_s^\top \mathbf{q}_t$; nếu nhóm ngoặc tính từ bên trái, tổng các tích ngoài được mang tiếp đi trong trạng thái hồi tiếp kích thước cố định $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$.

<!--en:08d441d6-->
### Nhiễu giao thoa

<!--en:bec15793-->
Ma trận $\mathbf{S} = \sum_{i=1}^n \mathbf{v}_i \mathbf{k}_i^\top$ lưu được bao nhiêu cặp trước khi nhiễu chéo lấn át tín hiệu gốc? Truy vấn bằng một khóa đơn vị đã lưu $\mathbf{k}_j$ ($\|\mathbf{k}_j\| = 1$) giúp tách giá trị mục tiêu khỏi phần nhiễu giao thoa của $n - 1$ cặp còn lại:

<!--en:59a81a77-->
Phép đọc chính xác không sai số đòi hỏi các khóa đôi một trực giao, mà không gian $\mathbb{R}^{d_k}$ chỉ chứa được tối đa $d_k$ vector như vậy. Đối với các khóa đơn vị ngẫu nhiên, ta có thể tính chính xác kỳ vọng của nhiễu giao thoa.

<!--en:85b1d5a3-->
**Mệnh đề.** Giả sử $\mathbf{k}_1, \ldots, \mathbf{k}_n$ độc lập và phân phối đều trên mặt cầu đơn vị trong $\mathbb{R}^{d_k}$, đồng thời $\mathbf{v}_1, \ldots, \mathbf{v}_n \in \mathbb{R}^{d_v}$ là các vector đơn vị được chọn độc lập với các khóa. Khi đó kỳ vọng bình phương sai số truy xuất tại mọi khóa đã lưu bằng:

<!--en:e5f1234f-->
**Chứng minh.** Khai triển bình phương chuẩn của $\sum_{i \neq j} (\mathbf{k}_i^\top \mathbf{k}_j)\mathbf{v}_i$, các số hạng chéo với $i \neq l$ có kỳ vọng bằng không vì khi lấy điều kiện theo $\mathbf{k}_j$, hai tích vô hướng $\mathbf{k}_i^\top \mathbf{k}_j$ và $\mathbf{k}_l^\top \mathbf{k}_j$ độc lập và đều có kỳ vọng bằng không. Do $\|\mathbf{v}_i\|^2 = 1$, chỉ còn lại $n - 1$ số hạng đường chéo $\mathbb{E}[(\mathbf{k}_i^\top \mathbf{k}_j)^2]$. Nhờ tính đối xứng quay của mặt cầu đơn vị trong $\mathbb{R}^{d_k}$, mỗi tọa độ của $\mathbf{k}_i$ có kỳ vọng bình phương bằng $1/d_k$, suy ra $\mathbb{E}[(\mathbf{k}_i^\top \mathbf{k}_j)^2] = 1/d_k$. Lấy tổng trên $n - 1$ cặp gây nhiễu cho ta $(n - 1)/d_k$. $\blacksquare$

<!--en:fde9db7b-->
Lưu ý rằng sai số truy xuất chỉ phụ thuộc vào tỷ số tải $(n - 1)/d_k$ chứ không phụ thuộc vào *thời điểm* cặp đó được ghi: bộ nhớ kiểu cộng đánh mất các cặp vì quá tải chật chội chứ không phải vì phai mờ theo tuổi.

<!--en:696b0e5a-->
Để kiểm nghiệm thực nghiệm :eqref:`eq_ms-capacity-law` bằng NumPy, hàm `matrix_memory` ghi $n$ cặp khóa đơn vị và giá trị từ bảng mã vào $\mathbf{S} = \sum_{i=1}^n \mathbf{v}_i \mathbf{k}_i^\top$ (kèm hệ số tương quan chung hướng tùy chọn $\rho$), rồi trả về cả sai số bình phương trung bình khi truy xuất lẫn tỷ lệ truy hồi láng giềng gần nhất trên bảng mã đơn vị gồm 256 vector:

<!--en:65fd7061-->
Ta đánh giá `matrix_memory` qua các mức tải số cặp $n \in \{8, 16, \ldots, 512\}$ cho các khóa ngẫu nhiên độc lập ($d_k \in \{32, 64, 128\}, \rho = 0$) và các khóa tương quan ($d_k = 64, \rho = 0.5$), rồi vẽ sai số bình phương khi đọc đối chiếu với đường lý thuyết $(n - 1)/d_k$:

<!--en:c49f4300-->
Hai đặc tính nổi bật ngay từ đồ thị và bảng số liệu:

<!--en:21174fba-->
1. **Dung lượng truy hồi tỷ lệ với tổng số phần tử trạng thái $d_k d_v$:** Các đường cong sai số bình phương nằm trùng khít lên đường $(n - 1)/d_k$. Thế nhưng tại $n = d_k = d_v = 64$, nơi tổng sai số bình phương $\approx 1$ (lớn ngang bằng chính tín hiệu đơn vị $\|\mathbf{v}_j\|^2 = 1$), tỷ lệ truy hồi láng giềng gần nhất vẫn đạt tuyệt đối $1.00$ (và đạt $96\%$ tại $n = 128$). Vì sao lại như vậy? Bởi vector nhiễu giao thoa trải đẳng hướng ra khắp $d_v$ chiều không gian giá trị, nên hình chiếu của nó lên bất kỳ một vector ứng viên đơn lẻ nào trong bảng mã chỉ có phương sai $\approx n / (d_k d_v)$. Khi $d_v = d_k$, việc nhân đôi $d_k$ làm tăng gấp bốn số phần tử trạng thái $d_k d_v$ và tăng gấp bốn số lượng cặp truy hồi được ở cùng ngưỡng độ chính xác cố định ($96\%$ tại $n = 32$ với $d_k = 32$ và tại $n = 128$ với $d_k = 64$; $94\%$ tại $n = 512$ với $d_k = 128$; Bài tập :exref:`ex_ms-value-width` khảo sát trường hợp thay đổi độc lập $d_k$ và $d_v$).

<!--en:af16c627-->
2. **Sự tương quan giữa các khóa tạo ra sàn sai số bất khả quy:** Khi các khóa chia sẻ một hướng chung với trọng số $\rho$, độ chồng lấp cặp trung bình $\approx \rho^2$, dẫn tới kỳ vọng bình phương sai số:

   $$
   \mathbb{E}\,\big\|\mathbf{S}\mathbf{k}_j - \mathbf{v}_j\big\|^2 \approx
   (n - 1)\Big(\rho^4 + \frac{(1 - \rho^2)^2}{d_k}\Big)
   $$

   đối với các giá trị có trung bình bằng không (cộng thêm một số hạng bậc hai theo $n$ xuất phát từ trung bình mẫu của bảng mã hữu hạn; xem Bài tập :exref:`ex_ms-correlated-keys`). Vì $\rho^4$ không co nhỏ khi tăng $d_k$, các khóa tương quan ($\rho = 0.5$) cắt giảm tỷ lệ truy hồi tại $n = d_k = 64$ từ $1.00$ xuống chỉ còn $0.49$.

<!--en:f74a1750-->
## Cơ chế suy giảm

<!--en:707cfc85-->
### Quên các cặp đã cũ

<!--en:fa3dd979-->
Khi không có suy giảm, mọi cặp từng ghi đều lưu lại trong $\mathbf{S}_t$ với nguyên trọng số, khiến nhiễu giao thoa tăng không giới hạn theo độ dài chuỗi. Nhân trạng thái với hệ số suy giảm vô hướng $a_t \in (0, 1)$ trước mỗi lượt ghi sẽ làm mờ dần các cặp cũ:

<!--en:8c2f15ff-->
Ở hệ số suy giảm không đổi $a$, một cặp được ghi từ $\ell$ bước trước mang trọng số $a^\ell$. Tổng các trọng số bằng $1/(1 - a)$ (tương đương một cửa sổ hiệu dụng chứa $1/(1 - a)$ cặp), trong khi tổng các trọng số bình phương đi vào phương sai nhiễu giao thoa bằng $1/(1 - a^2)$, chặn trên kỳ vọng nhiễu ở trạng thái dừng bởi $1 / ((1 - a^2) d_k)$ bất kể tổng độ dài chuỗi lớn đến đâu (Bài tập :exref:`ex_ms-sliding-window`). Việc tính $a_t$ từ token đầu vào cho phép mỗi đầu giữ nguyên trạng thái xuyên suốt một mệnh đề rồi xả sạch tại ranh giới chuyển chủ đề hoặc chuyển mệnh đề. (Các biến thể liên quan dùng hệ số suy giảm cố định theo từng đầu trong RetNet :cite:`Sun.Dong.Huang.ea.2023`, hệ số suy giảm vô hướng phụ thuộc đầu vào theo từng đầu trong Mamba-2 :cite:`Dao.Gu.2024`, hoặc vector suy giảm theo từng tọa độ khóa $\mathbf{S}_{t-1}\textrm{diag}(\boldsymbol{\alpha}_t)$ trong chú ý tuyến tính có cổng :cite:`Yang.Wang.Shen.ea.2024`; tại đây ta dùng một hệ số suy giảm vô hướng phụ thuộc đầu vào cho mỗi đầu.)

<!--en:f49f0942-->
### Mô hình không gian trạng thái có chọn lọc dưới góc nhìn bộ nhớ ma trận

<!--en:524ea3a2-->
Xếp chồng $H$ trạng thái kênh $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$ của mô hình SSM chọn lọc trong Mamba (:numref:`sec_mamba`, tạm lược bỏ kết nối tắt $D_c x_{t,c}$) thành các hàng của ma trận $\mathbf{S}_t \in \mathbb{R}^{H \times N}$ cho thấy bản thân Mamba vốn đã là một hệ thức truy hồi trạng thái ma trận có suy giảm:

<!--en:1f0370bd-->
Đối chiếu từng số hạng với :eqref:`eq_ms-decay`, vector giá trị là $\mathbf{v}_t = \boldsymbol{\Delta}_t \odot \mathbf{x}_t \in \mathbb{R}^H$, vector khóa là $\mathbf{k}_t = \mathbf{B}_t \in \mathbb{R}^N$ và vector truy vấn là $\mathbf{q}_t = \mathbf{C}_t \in \mathbb{R}^N$. Khác biệt duy nhất là ma trận suy giảm $\mathbf{E}_t \in \mathbb{R}^{H \times N}$ của Mamba biến thiên trên cả hai chiều kênh và trạng thái; thu hẹp $\mathbf{E}_t$ về một số vô hướng duy nhất $a_t$ trên mỗi đầu sẽ dẫn tới Mamba-2 :cite:`Dao.Gu.2024` (Bài tập :exref:`ex_ms-mamba`) và mở khóa dạng đối ngẫu nhân ma trận ngay dưới đây.

<!--en:1d563f52-->
## Dạng đối ngẫu

<!--en:7bab332e-->
### Khai triển kèm suy giảm

<!--en:e662ade6-->
Khai triển :eqref:`eq_ms-decay` từ $\mathbf{S}_0 = \mathbf{0}$ cho thấy một cặp được ghi tại bước $s$ khi truyền tới bước $t \ge s$ sẽ bị suy giảm bởi tích lũy tiến $L_{ts} = a_{s+1} a_{s+2} \cdots a_t$:

<!--en:aebf667d-->
Xếp chồng $\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t, \mathbf{y}_t$ thành các hàng của $\mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{Y}$ và đặt $L_{ts} = 0$ với $s > t$ cho ta *dạng đối ngẫu*:

<!--en:5922a188-->
Biểu thức :eqref:`eq_ms-semiseparable` chính là chú ý tuyến tính nhân quả đi kèm *mặt nạ suy giảm học được và phụ thuộc đầu vào* $\mathbf{L}$, một mối tương ứng mà :citet:`Dao.Gu.2024` đặt tên là *đối ngẫu không gian trạng thái* (state space duality – SSD). Tính :eqref:`eq_ms-semiseparable` theo hệ thức truy hồi từng bước tốn khối lượng $O(T d_v d_k)$ và bộ nhớ $O(d_v d_k)$; còn tính qua ma trận đầy đủ cỡ $T \times T$ là $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ chạy bằng các phép nhân ma trận song song với khối lượng $O(T^2(d_k + d_v))$ và bộ nhớ $O(T^2)$. Hãy viết tường minh cả hai dạng, bắt đầu với hàm truy hồi tuần tự từng bước `linear_attention_recurrent`:

<!--en:be53f146-->
Tiếp theo, hàm `decay_mask(log_a)` dựng ma trận suy giảm tam giác dưới $L_{ts} = \exp(\sum_{r=s+1}^t \log a_r)$ thông qua tổng lũy tiến để `linear_attention_dual` có thể tính $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$ trên toàn bộ các vị trí cùng một lúc:

<!--en:5dbd7fcc-->
### Tính toán theo khối

<!--en:d5b3a7c5-->
Không dạng thuần túy nào trong hai dạng trên lý tưởng cho huấn luyện trên GPU: truy hồi cấp độ token phải chạy $T$ bước tuần tự nhỏ lẻ, còn dạng đối ngẫu đầy đủ phải cấp phát ma trận cỡ $T \times T$ cho mỗi đầu. Kỹ thuật *chia khối* (chunking) kết hợp ưu điểm của cả hai bằng cách phân hoạch chuỗi thành $T / m$ khối có độ dài $m$ (:numref:`fig_ms-semiseparable`). Vì mọi hệ số suy giảm xuyên khối $L_{ts}$ đều tách được thành tích (suy giảm của khóa tới cuối khối của nó) $\times$ (suy giảm qua các khối trung gian) $\times$ (suy giảm của truy vấn tính từ đầu khối của nó), mọi khối ngoài đường chéo của $\mathbf{L}$ đều có hạng bằng $1$, kéo theo mọi khối ngoài đường chéo của $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ có hạng tối đa bằng $d_k$ nên ma trận trạng thái cỡ $d_v \times d_k$ truyền qua ranh giới các khối tóm tắt được trọn vẹn thông tin này (Bài tập :exref:`ex_ms-rank-one`).

<!--en:3d0629df-->
![Mặt nạ $\mathbf{L}$ của :eqref:`eq_ms-semiseparable` ứng với các hệ số suy giảm ngẫu nhiên khi được phân hoạch thành từng khối. Các khối trên đường chéo (viền xanh dương) là những tích chú ý có mặt nạ cỡ nhỏ được tính song song. Mọi khối nằm dưới đường chéo (viền cam) đều có hạng bằng một trong $\mathbf{L}$ và hạng tối đa $d_k$ trong $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$, được hạch toán trọn vẹn thông qua trạng thái truyền từ khối này sang khối kế tiếp (các mũi tên); sắc độ nhạt dần khi các hệ số suy giảm nhân dồn lại.](../img/mdl-modernrnn-semiseparable.svg)

<!--en:676da4f0-->
Đánh chỉ số các vị trí bên trong mỗi khối từ $1$ đến $m$, thuật toán `chunked_linear_attention` tiến hành qua ba bước theo batch:

<!--en:3047b8ac-->
1. **Bên trong từng khối (các khối trên đường chéo):** Tính song song dạng đối ngẫu :eqref:`eq_ms-semiseparable` bên trong mỗi khối dài $m$ bằng mặt nạ suy giảm cỡ $m \times m$ của riêng khối đó.

<!--en:924f9621-->
2. **Xuyên qua các khối (trạng thái tại ranh giới khối):** Đặt $\gamma^{(c)} = a_1 \cdots a_m$ là tổng mức suy giảm của khối $c$. Trạng thái ở cuối khối $c$ thỏa mãn hệ thức truy hồi tuyến tính cấp độ khối

   $$\mathbf{S}^{(c)} = \gamma^{(c)}\, \mathbf{S}^{(c-1)} + \sum_{t=1}^{m}
   L_{mt}\, \mathbf{v}_t \mathbf{k}_t^\top,$$

   được `d2l.linear_scan` tính trên toàn bộ $T / m$ khối chỉ trong $\lceil \log_2(T/m) \rceil$ vòng.

<!--en:1260dfe1-->
3. **Đọc trạng thái quá khứ (các khối ngoài đường chéo):** Cộng thêm $(a_1 \cdots a_t)\,\mathbf{S}^{(c-1)}\mathbf{q}_t$ vào từng vị trí $t$ trong khối $c$.

<!--en:f7c00f01-->
Hầu như toàn bộ số phép tính FLOP giờ đây là các phép nhân ma trận dày đặc, đồng thời đỉnh bộ nhớ làm việc giảm mạnh từ $O(T^2)$ xuống còn $O(Tm + (T/m) d_v d_k)$.

<!--en:be75fd21-->
Hãy kiểm tra rằng hệ thức truy hồi tuần tự, dạng đối ngẫu đầy đủ và thuật toán chia khối qua các kích thước khối $m \in \{16, 64, 256\}$ khớp nhau tới độ chính xác float32 trên chuỗi dài $T = 512$.

<!--en:969fb426-->
Cả ba dạng khớp nhau tới sai số tương đối $\sim 10^{-6}$ (Bài tập :exref:`ex_ms-operations` phân tích cách chọn kích thước khối tối ưu $m$).

<!--en:03ba5c53-->
## Tầng chú ý tuyến tính có cổng

<!--en:2cdc020d-->
### Cấu trúc tầng

<!--en:43fb5364-->
Lớp `GatedLinearAttention` đóng gói chú ý tuyến tính theo khối đa đầu thành một bộ trộn chuỗi. Với mỗi đầu $h$, nó tính hệ số suy giảm vô hướng phụ thuộc đầu vào $a_{t,h} = \sigma(\mathbf{w}_h^\top \mathbf{x}_t + b_h)$, với các hệ số điều chỉnh được khởi tạo qua `init_decays` sao cho các thang thời gian ban đầu $\tau_h$ ($a_{t,h} \approx e^{-1/\tau_h}$) trải đều theo thang logarit trên đoạn $[4, 256]$ bước qua các đầu.

<!--en:500c3b18-->
Ta tách riêng bước cập nhật bộ nhớ vào phương thức `memory` để :numref:`sec_deltanet` có thể kế thừa `GatedLinearAttention` và thay quy tắc delta vào mà không cần viết lặp lại phần còn lại của khối. Hai hàm `heads_to_batch` và `batch_to_heads` gộp và tách trục đầu vào trục batch.

<!--en:1743c351-->
Trong lượt lan truyền xuôi (:numref:`fig_ms-gla-layer`):

<!--en:6024ab52-->
1. Một tầng tích chập nhân quả theo chiều sâu độ rộng 4 kèm hàm SiLU trộn các token liền kề vào $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ để token giá trị tại vị trí $t$ gắn kết trực tiếp được với token khóa tại vị trí $t - 1$ ngay bên trong một tầng đơn lẻ (:numref:`sec_hybrids` sẽ khảo sát cắt bỏ tầng tích chập này).

<!--en:906fcbd5-->
2. Các truy vấn và khóa được chuẩn hóa $\ell_2$ về độ dài đơn vị (khớp với giả thiết của :eqref:`eq_ms-capacity-law`).

<!--en:69cd6401-->
3. Kết quả đọc của mỗi đầu được chuẩn hóa RMS, nhân với cổng $\textrm{SiLU}(\mathbf{W}_g \mathbf{x}_t)$ rồi chiếu trở về độ rộng $d$ :cite:`Yang.Wang.Shen.ea.2024`.

<!--en:a2fecba2-->
![Tầng chú ý tuyến tính có cổng. Một phép chiếu kèm tích chập nhân quả ngắn tạo ra các truy vấn, khóa và giá trị cho mọi đầu, còn phép chiếu thứ hai cung cấp hệ số suy giảm $a_t$ cho từng đầu. Bộ nhớ ma trận được tính theo khối. Kết quả đọc được chuẩn hóa RMS trên từng đầu, nhân với cổng tính từ đầu vào rồi chiếu trở lại độ rộng $d$.](../img/mdl-modernrnn-gla-layer.svg)

<!--en:a9dfdd80-->
### Truy hồi liên kết

<!--en:3520e417-->
Liệu một mạng nơ-ron sau huấn luyện có điền thông tin vào trạng thái ma trận tuân theo định luật dung lượng bậc $O(d_k d_v)$ đã suy dẫn cho các khóa ngẫu nhiên hay không? Ta kiểm nghiệm điều này bằng chuẩn đánh giá *truy hồi liên kết đa truy vấn* tổng hợp :cite:`Arora.Eyuboglu.Timalsina.ea.2024`. Mỗi chuỗi lần lượt đưa ra $n$ cặp khóa–giá trị (một token khóa phân biệt theo sau bởi một token giá trị rút từ 4 lớp), các token đệm tùy chọn và cuối cùng lặp lại toàn bộ $n$ khóa theo thứ tự ngẫu nhiên để làm truy vấn. (Hai tùy chọn `num_rebound` và `gap` dùng để ghi đè một tập con các khóa bằng giá trị mới và sẽ được khai thác trong :numref:`sec_deltanet`.)

<!--en:2313cf0b-->
Hãy quan sát một chuỗi ngắn gồm 4 cặp và 1 khóa gắn kết lại (các token `0..3` là giá trị, `4..515` là khóa và `516` là token đệm):

<!--en:1110dfe7-->
Ta lưu khung huấn luyện `train_recall` dùng để huấn luyện mô hình trong 2000 bước AdamW (tốc độ học đỉnh $0.01$ kèm khởi động và suy giảm cosin), luân phiên qua các mức tải $n \in \{4, 8, 16, 32, 64\}$ và đánh giá tỷ lệ truy hồi ở từng mức tải trên 1024 chuỗi mới.

<!--en:d6b11775-->
Để thay đổi dung lượng trạng thái ma trận mà *không* làm đổi độ rộng mô hình hay số lượng tham số, ta cố định mô hình `SeqLM` hai khối ở độ rộng $d = 32$ trong `memory_model(num_heads)` và chia độ rộng đó thành $h \in \{8, 4, 2\}$ đầu có số chiều mỗi đầu là $e = d / h \in \{4, 8, 16\}$:

<!--en:385f4e66-->
Vì mỗi đầu duy trì một ma trận trạng thái cỡ $e \times e$, tổng số phần tử trạng thái mỗi tầng biến thiên theo $h \cdot e^2 = d \cdot e \in \{128, 256, 512\}$ trong khi tổng số tham số giữ gần như hệt nhau (khoảng $37{,}000$). Ta huấn luyện hai lần chạy cho mỗi cấu hình số đầu bằng `train_recall`:

<!--en:83e54df0-->
Vẽ đồ thị và lập bảng độ chính xác truy hồi trung bình theo số lượng cặp $n \in \{4, 8, 16, 32, 64\}$ cho thấy rõ quy luật co giãn của dung lượng truy xuất theo tổng số phần tử trạng thái:

<!--en:18be78bc-->
Cả ba cấu hình đều giải tốt mức 4 cặp ($\ge 98\%$), và khi tải số cặp tăng lên, tỷ lệ truy hồi co giãn trực tiếp theo số phần tử trạng thái: nhân đôi dung lượng trạng thái từ 128 phần tử ($8 \times 4^2$) lên 256 phần tử ($4 \times 8^2$) giúp tăng xấp xỉ gấp đôi số cặp truy hồi được ở một ngưỡng độ chính xác cho trước (nâng từ $\sim 0.50$ lên $\sim 0.75$ tại 64 cặp), còn cấu hình 512 phần tử ($2 \times 16^2$) vượt trội hơn cấu hình 128 phần tử trên mọi mức tải $\ge 16$.

<!--en:25d350da-->
Tuy nhiên, vẫn còn một khiếm khuyết cấu trúc trong mọi bộ nhớ ma trận kiểu cộng: phép ghi $\mathbf{v}_t \mathbf{k}_t^\top$ đơn thuần chỉ *cộng dồn* thêm vào bất kỳ giá trị nào đang lưu sẵn dưới khóa $\mathbf{k}_t$. Nếu một khóa được gắn kết lần thứ hai với một giá trị mới, việc truy vấn khóa đó sẽ trả về chồng chập của cả giá trị cũ lẫn giá trị mới. Dạy cho bộ nhớ biết cách *ghi đè* giá trị của khóa chính là chủ đề của :numref:`sec_deltanet`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:a435fbad-->
Một trạng thái mang giá trị ma trận $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ lưu trữ các cặp khóa–giá trị qua phép ghi tích ngoài $\mathbf{v}_t \mathbf{k}_t^\top$ và truy xuất chúng bằng phép truy vấn tuyến tính $\mathbf{S}_t \mathbf{q}_t$. Khi khai triển ra, hệ thức truy hồi này chính là chú ý tuyến tính nhân quả, và bản thân mô hình SSM chọn lọc của Mamba là một trường hợp cụ thể với khóa $\mathbf{B}_t$ và truy vấn $\mathbf{C}_t$. Dưới các khóa đơn vị ngẫu nhiên, nhiễu chéo từng đôi gây ra kỳ vọng bình phương sai số truy xuất bằng $(n - 1)/d_k$ sau $n$ lượt ghi, trong khi dung lượng truy hồi láng giềng gần nhất co giãn tỷ lệ với tổng số phần tử trạng thái $d_k d_v$. Bổ sung hệ số suy giảm vô hướng phụ thuộc đầu vào $a_t \in (0, 1)$ trên mỗi đầu giúp làm mờ dần các cặp cũ và thiết lập *tính đối ngẫu không gian trạng thái* với chú ý tuyến tính che mặt nạ nhân quả $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$. Tính dạng đối ngẫu này theo từng khối kết hợp được các phép nhân ma trận song song bên trong khối với một phép quét liên khối chỉ tốn bộ nhớ $O(T)$. Trên bài toán truy hồi liên kết đa truy vấn ở cùng số lượng tham số, việc nhân đôi số phần tử trạng thái của tầng `GatedLinearAttention` giúp tăng gần gấp đôi số cặp truy hồi được, dù các phép ghi thuần cộng vẫn chưa thể ghi đè một khóa từng được gắn kết trước đó.

<!--en:2294243a-->
## Bài tập

<!--en:17cf6afe-->
1. **Mamba dưới góc nhìn bộ nhớ ma trận.** Trong dạng biểu diễn $\mathbf{S}_t = \mathbf{E}_t \odot \mathbf{S}_{t-1} +
   (\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\, \mathbf{B}_t^\top$ với $\mathbf{E}_t = \exp(\textrm{diag}(\boldsymbol{\Delta}_t)\,
   \boldsymbol{\Lambda})$, logarit của hệ số suy giảm là ma trận tốc độ có hàng thứ $c$ được nhân tỷ lệ với cỡ bước $\Delta_{t,c}$.
    1. Dưới những điều kiện nào trên $\boldsymbol{\Delta}_t$ và trên ma trận tốc độ $\boldsymbol{\Lambda}$ thì $\mathbf{E}_t$ trở thành một bội vô hướng của ma trận toàn số một, sao cho phép cập nhật quy về dạng :eqref:`eq_ms-decay`? Mamba-2 áp đặt những điều kiện nào trong số đó và giữ thành phần nào phụ thuộc đầu vào?
    1. Với từng dạng suy giảm được nêu trong mục này (RetNet, Mamba-2, chú ý tuyến tính có cổng, Mamba), hãy đếm số đại lượng phụ thuộc đầu vào trên mỗi token dùng để xác định mức suy giảm của một đầu có kích thước $d_v \times d_k$ phần tử.
   :exlabel:`ex_ms-mamba`

<!--en:00d905e4-->
1. **Các khối hạng một.** Đặt $p_t = a_1 a_2 \cdots a_t$ là các tích lũy tiến của hệ số suy giảm trong :eqref:`eq_ms-semiseparable`.
    1. Hãy biểu diễn $L_{ts}$ thông qua các $p_t$, đồng thời chứng minh rằng mọi ma trận con của $\mathbf{L}$ có tất cả chỉ số hàng lớn hơn hoặc bằng mọi chỉ số cột đều có hạng bằng một.
    1. Từ đó hãy suy ra rằng mọi khối của $\mathbf{L} \odot
       \mathbf{Q}\mathbf{K}^\top$ ghép nối một khối hiện tại với một khối trước đó đều có hạng tối đa bằng $d_k$. Hãy chỉ rõ vị trí trong `chunked_linear_attention` áp dụng phần suy giảm phía truy vấn và phần suy giảm phía khóa của một khối như vậy.
    1. Khi dùng hệ số suy giảm riêng cho từng tọa độ khóa, $\mathbf{S}_t = \mathbf{S}_{t-1}
       \textrm{diag}(\boldsymbol{\alpha}_t) + \mathbf{v}_t
       \mathbf{k}_t^\top$, không còn một mặt nạ đơn lẻ $\mathbf{L}$ nào nhân trực tiếp với $\mathbf{Q}\mathbf{K}^\top$ nữa. Hãy viết biểu thức điểm số đã suy giảm giữa truy vấn $t$ và khóa $s$, rồi chứng minh rằng một khối ghép nối hai khối thời gian vẫn có hạng tối đa bằng $d_k$.
   :exlabel:`ex_ms-rank-one`

<!--en:1b22bd61-->
1. **Đếm số phép toán.** Quy ước mỗi phép nhân-cộng tương đương hai phép toán dấu phẩy động, đặt $d_k = d_v = d$ và chỉ giữ lại các số hạng bậc cao nhất.
    1. Hãy đếm số phép toán của dạng truy hồi, dạng đối ngẫu và dạng chia khối tại độ dài $T$ cùng kích thước khối $m$. Hãy tách số phép toán của dạng chia khối thành ba phần ứng với ba bước của thuật toán.
    1. Hãy chứng minh rằng khi $m \le d$, chi phí của dạng chia khối tối đa chỉ gấp một hằng số nhỏ lần so với dạng truy hồi, đồng thời tính tỷ số số phép toán giữa dạng chia khối và dạng đối ngẫu tại $T = 4096$, $d = 64$ và $m = 256$.
    1. Hãy mô hình hóa thời gian chạy của một lịch tính toán bằng tổng số phép toán chia cho thông lượng $P$, cộng thêm một khoảng trễ cố định $\tau$ trên mỗi bước tuần tự: $T$ bước đối với dạng truy hồi và $T/m$ bước đối với dạng chia khối. Hãy tìm kích thước khối cực tiểu hóa thời gian chạy theo khối, rồi tính giá trị cụ thể tại $T = 4096$, $d = 64$, $P = 10^{13}$ phép toán mỗi giây và $\tau = 5\,\mu\textrm{s}$. Mô hình này dự báo dạng chia khối nhanh gấp bao nhiêu lần so với dạng truy hồi?
   :exlabel:`ex_ms-operations`

<!--en:5f715f8d-->
1. **Các khóa có tương quan.** ● Các khóa ứng với $\rho > 0$ trong `matrix_memory` là phiên bản chuẩn hóa của $\sqrt{1-\rho^2}\, \mathbf{g}_i + \rho\,
   \mathbf{c}$, với các vector đơn vị ngẫu nhiên độc lập $\mathbf{g}_i$ và một vector đơn vị dùng chung $\mathbf{c}$. Công thức trong bài mô hình hóa độ chồng lấp giữa hai khóa phân biệt bởi $\rho^2 + \epsilon_{ij}$, trong đó các $\epsilon_{ij}$ độc lập có kỳ vọng bằng không và phương sai $(1-\rho^2)^2/d_k$, đồng thời giả định các giá trị có kỳ vọng bằng không.
    1. Các giá trị trong `matrix_memory` được lấy từ bảng mã gồm 256 vector ngẫu nhiên có trung bình mẫu $\bar{\mathbf{v}}$ không hoàn toàn bằng không. Hãy chứng minh rằng điều này cộng thêm một số hạng tỷ lệ với $(n-1)(n-2)\,
       \|\bar{\mathbf{v}}\|^2$ vào kỳ vọng bình phương sai số, rồi đối chiếu công thức dự đoán đầy đủ của bạn với sai số đo được.
    1. Hãy quy tâm bảng mã (trừ đi trung bình mẫu rồi chuẩn hóa lại từng phần tử) và kiểm tra rằng phần uốn cong đi lên của đường sai số biến mất.
    1. Hãy đo sai số và tỷ lệ truy hồi cho $\rho \in \{0, 0.25, 0.5,
       0.75\}$ tại $d_k = 64$ và $d_k = 256$. Ở những mức $\rho$ nào thì việc mở rộng chiều khóa vẫn còn giúp ích, và ở đâu thì sai số tiến sát tới $(n-1)
       \rho^4$?
   :exlabel:`ex_ms-correlated-keys`

<!--en:711ec0c7-->
1. [code] **Khóa và giá trị có độ rộng khác nhau.** ● Hãy bổ sung đối số độ rộng giá trị riêng `d_v` cho `matrix_memory`, sao cho bảng mã chứa 256 vector đơn vị ngẫu nhiên trong không gian $\mathbb{R}^{d_v}$.
    1. Giữ cố định tỷ số $n/(d_k d_v) = 1/32$ và đo tỷ lệ truy hồi cho các cặp $(d_k, d_v) = (64,
       64)$, $(256, 16)$ và $(16, 256)$. Liệu tỷ lệ truy hồi có chỉ phụ thuộc vào tích $d_k d_v$ mà thôi không?
    1. Hãy chỉ ra rằng kỳ vọng bình phương sai số khi đọc hoàn toàn không phụ thuộc vào $d_v$, do đó không thể giải thích được kết quả bạn vừa đo.
    1. Mỗi phần tử trong bảng mã được lưu dưới khoảng $n/256$ khóa khác nhau. Hãy chứng minh rằng độ chồng lấp của chúng với khóa đang đọc cộng thêm một thành phần có phương sai cỡ $n/(256\, d_k)$ dọc theo chính phần tử bảng mã đó, rồi dùng điều này giải thích ở những tỷ lệ kích thước nào thì định luật tích bị phá vỡ.
   :exlabel:`ex_ms-value-width`

<!--en:2c2e8660-->
1. [code] **Suy giảm dưới góc nhìn cửa sổ trượt.** ● Hãy thêm hệ số suy giảm hằng $a$ vào `matrix_memory`, sao cho cặp được ghi cách điểm cuối $\ell$ bước đi vào bộ nhớ cuối cùng với trọng số $a^\ell$.
    1. Tại $d_k = 64$ và $n = 256$, hãy đo riêng tỷ lệ truy hồi trên một phần tư số cặp cũ nhất và một phần tư số cặp mới nhất với $a \in \{1, 0.99,
       0.95, 0.9\}$. Cơ chế suy giảm mang lại lợi ích gì cho các cặp mới nhất và gây thiệt hại gì cho các cặp cũ nhất?
    1. Dựa theo phép chứng minh của mệnh đề trong bài, hãy chỉ ra rằng kỳ vọng bình phương nhiễu giao thoa tại bất kỳ khóa nào không vượt quá $1 / ((1-a^2)\, d_k)$. Hãy chứng minh tiếp rằng số lượng cặp có bình phương tín hiệu $a^{2\ell}$ lớn hơn cận nhiễu này tối đa chỉ vào khoảng $d_k / e$, bất kể giá trị $a < 1$ bằng bao nhiêu.
   :exlabel:`ex_ms-sliding-window`

<!--en:8afd5e9c-->
[Thảo luận](https://d2l.discourse.group/t/36783)

<!--en:4bc4427d-->
Truy hồi trạng thái ma trận và chú ý tuyến tính có cổng<br>**bộ nhớ khóa–giá trị tích ngoài · định luật dung lượng và nhiễu giao thoa · đối ngẫu không gian trạng thái · huấn luyện theo khối**

<!--en:6488f651-->
::: {.slide title="Từ trạng thái vector sang ma trận khóa–giá trị liên kết"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:02923d0a-->
- **Truy hồi liên kết:** Ngôn ngữ và mã nguồn liên tục gắn kết khóa với giá trị (`rate = 0.05`) rồi truy xuất lại sau hàng trăm token.

<!--en:bc56dae6-->
- **Trạng thái ma trận tích ngoài:** Nâng cấp $\mathbf{h}_t \in \mathbb{R}^d$ lên $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ giúp ghi các tích ngoài hạng 1 theo địa chỉ khóa và truy vấn qua $\mathbf{S}_t \mathbf{q}_t$.

<!--en:11907a2c-->
::: {.slide title="Phép ghi tích ngoài và nhiễu chéo trong không gian 2 chiều"}

<!--en:9914b045-->
[Trực giác hình học]{.kicker}

<!--en:fd786e2a-->
- **Chính xác tối đa $d_k$ khóa trực giao:** Trong $\mathbb{R}^2$, hai khóa trực giao $\mathbf{k}_1 = (1, 0)^\top, \mathbf{k}_2 = (0, 1)^\top$ hoàn toàn không gây nhiễu lẫn nhau ($\mathbf{k}_1^\top \mathbf{k}_2 = 0$).

<!--en:2808fd64-->
- **Nhiễu chéo ngay khi $n > d_k$:** Thêm khóa thứ 3 là $\mathbf{k}_3 = (1, 1)^\top / \sqrt{2}$ với $v_3 = 7$ làm rò rỉ $7/\sqrt{2}$ vào $\mathbf{S}\mathbf{k}_1 \approx 7.95$.

<!--en:388564bc-->
::: {.slide title="Truy hồi ma trận chính là chú ý tuyến tính chưa chuẩn hóa"}

<!--en:6c58586f-->
[Kết hợp trái so với kết hợp phải]{.kicker}

<!--en:351162c9-->
- **Kết hợp từ bên trái (hồi tiếp):** Tích lũy $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ với trạng thái bậc $O(d_v d_k)$ và khối lượng tính toán $O(d_v d_k)$ cho mỗi token giải mã.

<!--en:208b5b2c-->
- **Kết hợp từ bên phải (chú ý):** Tính các tích vô hướng $\mathbf{k}_s^\top \mathbf{q}_t$ trên từng khối thông qua các phép GEMM song song trên Tensor Core.

<!--en:8eec64e8-->
::: {.slide title="Định luật sai số truy xuất chính xác cho các khóa đơn vị ngẫu nhiên"}

<!--en:58524fa2-->
[Tín hiệu so với nhiễu giao thoa]{.kicker}

<!--en:10085186-->
- **Chật chội chứ không phải phai mờ theo tuổi:** Với các khóa đơn vị ngẫu nhiên trên mặt cầu trong $\mathbb{R}^{d_k}$, mọi cặp đã lưu đều chịu kỳ vọng bình phương sai số bằng $(n - 1)/d_k$.

<!--en:e0bc942f-->
- **Chiếu 1D lên bảng mã:** Dọc theo bất kỳ vector bảng mã sai nào $\mathbf{c} \in \mathbb{R}^{d_v}$, phương sai giảm xuống còn $(n - 1)/(d_k d_v)$.

<!--en:41026ef0-->
::: {.slide title="Sai số thực nghiệm và truy hồi bảng mã theo mức tải n cặp"}

<!--en:fe59451a-->
[Dung lượng lý thuyết so với đo đạc]{.kicker}

<!--en:da1bc446-->
Sai số bình phương đo được và tỷ lệ truy hồi láng giềng gần nhất (bảng mã 256 vector) đối chiếu với đường thẳng $(n - 1)/d_k$:

<!--en:65db5244-->
::: {.slide title="Vì sao truy hồi láng giềng gần nhất tỷ lệ với số phần tử dk dv"}

<!--en:7d5a514d-->
[Hình chiếu sai số đẳng hướng]{.kicker}

<!--en:fd43d6bc-->
Hãy nhìn hàng $d_k = d_v = 64$ của bảng: tại mức $n = 64$ cặp, sai số bình phương bằng $(64-1)/64 \approx 1.0$ (lớn ngang bằng tín hiệu đơn vị $\|\mathbf{v}_j\|^2 = 1$), thế nhưng tỷ lệ truy hồi láng giềng gần nhất vẫn đạt **$1.00$** (và đạt $0.96$ tại $n = 128$). Vì sao?

<!--en:1684dd86-->
- **Trải đẳng hướng trên cả $d_v$ chiều giá trị:** Vector nhiễu giao thoa tổng cộng có bình phương chuẩn $\approx n / d_k$, nhưng hướng của nó phân bố ngẫu nhiên trong $\mathbb{R}^{d_v}$.

<!--en:78032b1c-->
- **Hình chiếu 1D lên một vector bảng mã sai bất kỳ $\mathbf{c} \in \mathbb{R}^{d_v}$:** Chỉ thành phần dọc theo $\mathbf{c}$ mới cạnh tranh trực tiếp với giá trị đúng $\mathbf{v}_j$, và hình chiếu 1D đó có phương sai:
  $$\textrm{Var}\big(\mathbf{c}^\top (\mathbf{S}\mathbf{k}_j - \mathbf{v}_j)\big) = \frac{n - 1}{d_k\, d_v}$$

<!--en:9fdd3f65-->
- **Quy luật số phần tử bậc $O(d_k d_v)$:** Khi $d_v = d_k$, nhân đôi $d_k$ làm **tăng gấp bốn** số phần tử trạng thái $d_k^2$ và **tăng gấp bốn** số cặp truy hồi được ở độ chính xác $\sim 95\%$ ($32 \to 128 \to 512$ cặp).

<!--en:c451bfd7-->
::: {.slide title="Cạm bẫy: tương quan giữa các khóa tạo ra sàn sai số bất khả quy"}

<!--en:5ea86018-->
[Nhiễu giao thoa dị hướng]{.kicker}

<!--en:514aa53b-->
- **Sàn chồng lấp không triệt tiêu:** Khi các khóa chia sẻ hướng chung $\mathbf{c}$ với trọng số $\rho > 0$, sàn sai số $(n - 1)\rho^4$ không bao giờ co nhỏ dù $d_k \to \infty$.

<!--en:6b04a845-->
- **Sụt giảm thực nghiệm:** Tại $d_k = 64, \rho = 0.5$, tỷ lệ truy hồi 64 cặp rơi từ $1.00$ xuống $0.49$.

<!--en:1bf73291-->
::: {.slide title="Bộ nhớ nhiễu giao thoa bị chặn nhờ suy giảm phụ thuộc đầu vào"}

<!--en:3fc613cb-->
[Quên các cặp đã cũ]{.kicker}

<!--en:aa7c9867-->
- **Cửa sổ trượt hiệu dụng:** Ở hệ số suy giảm không đổi $a$, một cặp ghi từ $\ell$ bước trước mang trọng số $a^\ell$, có tổng bằng $\frac{1}{1 - a}$ ($10$ cặp tại $a = 0.9$; $100$ cặp tại $a = 0.99$).

<!--en:88fafa97-->
- **Nhiễu trạng thái dừng bị chặn:** Tổng bình phương trọng số bằng $\frac{1}{1 - a^2}$, chặn trên kỳ vọng bình phương nhiễu ở mọi độ dài $T$ bởi $\frac{1}{(1 - a^2)d_k}$.

<!--en:2259d6f9-->
::: {.slide title="Mamba và Mamba-2 dưới góc nhìn truy hồi trạng thái ma trận có suy giảm"}

<!--en:aed72d15-->
[Thống nhất SSM và chú ý tuyến tính]{.kicker}

<!--en:b2b5f05e-->
Xếp chồng $H$ trạng thái kênh $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$ của mô hình SSM chọn lọc trong Mamba (§{sec_mamba}) thành các hàng của ma trận $\mathbf{S}_t \in \mathbb{R}^{H \times N}$ làm lộ rõ đúng cùng cấu trúc bộ nhớ tích ngoài đó:

<!--en:aa44cf48-->
| Kiến trúc | Giá trị $\mathbf{v}_t$ | Khóa $\mathbf{k}_t$ và truy vấn $\mathbf{q}_t$ | Cấu trúc suy giảm trên $\mathbf{S}_{t-1} \in \mathbb{R}^{d_v \times d_k}$ |

<!--en:f15cde86-->
| **Chú ý tuyến tính** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | Không suy giảm ($a_t = 1$) |

<!--en:01458323-->
| **RetNet** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | Hằng số vô hướng cố định $a \in (0, 1)$ cho mỗi đầu |

<!--en:086dc0b2-->
| **Mamba-2 / GLA vô hướng** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | Số vô hướng phụ thuộc đầu vào $a_t \in (0, 1)$ cho mỗi đầu |

<!--en:9588f14f-->
| **GLA suy giảm vector** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | Theo từng tọa độ khóa $\mathbf{S}_{t-1}\textrm{diag}(\boldsymbol{\alpha}_t)$ ($\boldsymbol{\alpha}_t \in (0, 1)^{d_k}$) |

<!--en:2e9a9697-->
| **Mamba-1 (§{sec_mamba})** | $\boldsymbol{\Delta}_t \odot \mathbf{x}_t \in \mathbb{R}^H$ | $\mathbf{B}_t, \mathbf{C}_t \in \mathbb{R}^N$ | Ma trận đầy đủ từng phần tử $\mathbf{E}_t = \exp(\textrm{diag}(\boldsymbol{\Delta}_t)\boldsymbol{\Lambda})$ |

<!--en:4ebdb208-->
::: {.slide title="Đối ngẫu không gian trạng thái (SSD): dạng truy hồi so với dạng đối ngẫu có mặt nạ"}

<!--en:37aa3886-->
[Dạng nguyên thủy và dạng đối ngẫu]{.kicker}

<!--en:7a0e571c-->
- **Đối ngẫu không gian trạng thái (Dao và Gu, 2024):** Hệ thức truy hồi nguyên thủy bậc $O(T d_v d_k)$ là $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ và dạng đối ngẫu chú ý tuyến tính có mặt nạ nhân quả bậc $O(T^2 d)$ tính ra đúng cùng một đầu ra $\mathbf{Y}$ với $L_{ts} = \prod_{r=s+1}^t a_r$.

<!--en:5d9bdb44-->
::: {.slide title="Cấu trúc nửa tách được theo khối và huấn luyện theo khối"}

<!--en:a1391d3c-->
[Chia khối tối ưu cho phần cứng]{.kicker}

<!--en:3e604d70-->
Phân hoạch $T$ token thành $T/m$ khối có độ dài $m$ giúp kết hợp các phép GEMM trên Tensor Core với độ phức tạp tuyến tính:

<!--en:13cebff9-->
1. **Nội khối (các khối đường chéo màu xanh cỡ $m \times m$):** Tính song song $(\mathbf{L}_{\text{diag}} \odot \mathbf{Q}_c \mathbf{K}_c^\top)\mathbf{V}_c$ trên mọi khối bằng phép nhân ma trận theo batch.

<!--en:ca65f455-->
2. **Quét liên khối (các khối ngoài đường chéo màu cam):** Vì $L_{ts}$ phân tích thành nhân tử qua ranh giới khối, mọi khối ngoài đường chéo của $\mathbf{L}$ đều có **hạng $1$** (và hạng $\le d_k$ trong $\mathbf{L}\odot\mathbf{Q}\mathbf{K}^\top$). Phép quét các trạng thái cuối khối cỡ $d_v \times d_k$ theo $\mathbf{S}^{(c)} = \gamma^{(c)}\mathbf{S}^{(c-1)} + \text{writes}^{(c)}$ qua $T/m$ khối chỉ cần $\lceil\log_2(T/m)\rceil$ vòng.

<!--en:5e3e535d-->
3. **Đọc trạng thái quá khứ:** Cộng thêm $(a_1\cdots a_t)\mathbf{S}^{(c-1)}\mathbf{q}_t$ vào từng vị trí trong khối.

<!--en:cc29b9e4-->
::: {.slide title="Kiểm chứng sự tương đương giữa truy hồi, đối ngẫu và chia khối"}

<!--en:1b718c47-->
[Kiểm chứng số học]{.kicker}

<!--en:6b4b4ab2-->
Đối chiếu `linear_attention_recurrent` tuần tự, `linear_attention_dual` đầy đủ cỡ $T \times T$ và `chunked_linear_attention` ($m \in \{16, 64, 256\}$) tại $T = 512, d_k = d_v = 64$:

<!--en:0af3e80b-->
Cả ba thuật toán khớp nhau tới sai số tương đối $\sim 10^{-6}$ trong khi chia khối giảm đỉnh bộ nhớ làm việc từ $O(T^2)$ xuống $O(Tm + (T/m)d_v d_k)$.

<!--en:3f70b439-->
::: {.slide title="Bộ trộn chuỗi chú ý tuyến tính có cổng (GLA)"}

<!--en:dc7d6db5-->
[Kiến trúc tầng]{.kicker}

<!--en:5ea195b5-->
- **Tích chập nhân quả độ rộng 4 + SiLU:** Gắn kết hai token khóa và giá trị liền kề $(t-1, t)$ trước khi ghi tích ngoài.

<!--en:956f11f4-->
- **Chuẩn hóa $\ell_2$ trên $\mathbf{Q}, \mathbf{K}$ và suy giảm log-đều:** Áp đặt khóa chuẩn đơn vị và trải tầm nhìn ban đầu của các đầu trên $\tau_h \in [4, 256]$.

<!--en:354fabcf-->
- **RMSNorm theo từng đầu và cổng SiLU:** Ổn định thang độ kết quả đọc trước phép chiếu đầu ra $\mathbf{W}_o$.

<!--en:8532f0d7-->
::: {.slide title="Thiết lập chuẩn đánh giá truy hồi liên kết đa truy vấn"}

<!--en:00ffc4b0-->
[Bài kiểm tra áp lực tổng hợp]{.kicker}

<!--en:806ac4e2-->
Liệu một mạng nơ-ron đã huấn luyện có tuân theo định luật dung lượng bậc $O(d_k d_v)$ suy dẫn từ khóa đơn vị ngẫu nhiên hay không? Ta kiểm nghiệm trên **truy hồi liên kết đa truy vấn** (Arora và cộng sự, 2024):

<!--en:a4f0b65c-->
- **Định dạng chuỗi:** Đưa ra $n$ cặp khóa–giá trị (các token khóa phân biệt từ $128$ khóa khả dĩ, theo sau mỗi khóa là một token giá trị từ $4$ lớp), tiếp đến là các token đệm và cuối cùng lặp lại toàn bộ $n$ khóa theo hoán vị ngẫu nhiên để làm truy vấn.

<!--en:a66ce3e5-->
::: {.slide title="Thay đổi số phần tử trạng thái khi giữ cố định số lượng tham số"}

<!--en:a69fdbcb-->
[Thiết kế thực nghiệm và kết quả]{.kicker}

<!--en:7809603f-->
Cố định mô hình `SeqLM` 2 khối ở độ rộng $d = 32$ (khoảng $37{,}000$ tham số) và chia độ rộng thành $h \in \{8, 4, 2\}$ đầu có số chiều $d_h = 32/h \in \{4, 8, 16\}$. Mỗi đầu lưu một ma trận cỡ $d_h \times d_h$, nên tổng số phần tử trạng thái mỗi tầng tăng theo $h \cdot d_h^2 \in \{128, 256, 512\}$ với **số lượng tham số gần như hệt nhau**:

<!--en:da2dcc75-->
::: {.slide title="GLA đã huấn luyện tuân theo định luật dung lượng ma trận, trừ khi khóa bị gắn kết lại"}

<!--en:691c7277-->
[Diễn giải kết quả truy hồi và bước tiếp theo]{.kicker}

<!--en:5645bf42-->
Các đường cong truy hồi đa truy vấn xác nhận quy luật co giãn lý thuyết đồng thời làm lộ rõ một nhược điểm còn tồn đọng:

<!--en:9f5fb2eb-->
- **Dung lượng tỷ lệ với số phần tử trạng thái $h \cdot d_h^2$:** Ở mức $4$ cặp, cả ba cấu hình đầu đều đạt độ chính xác $\ge 98\%$. Ở mức $64$ cặp, nhân đôi số phần tử trạng thái từ $128$ ($8 \times 4^2$) lên $256$ ($4 \times 8^2$) nâng tỷ lệ truy hồi từ $\sim 0.50$ lên $\sim 0.75$, tức tăng xấp xỉ gấp đôi số cặp truy hồi được ở cùng mức độ chính xác mà không cần thêm bất kỳ tham số khả huấn luyện nào.

<!--en:1102ea04-->
- **Khiếm khuyết ghi đè của phép cộng:** Vì $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ chỉ *cộng thêm* các tích ngoài, việc gắn kết một khóa đã tồn tại $\mathbf{k}$ với giá trị mới $\mathbf{v}^{\text{new}}$ trả về chồng chập của cả giá trị cũ và mới. Dạy cho trạng thái ma trận biết **đọc trước khi ghi** chính là mục tiêu của §{sec_deltanet}.

<!--en:3245cd82-->
::: {.slide title="Kiểm tra khái niệm: dung lượng, bộ nhớ theo khối và tính đối ngẫu"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:aa6b5a39-->
Hãy giải ba câu hỏi sau:

<!--en:5916cec1-->
1. Ở độ rộng $d = 256$, hãy so sánh số phần tử trạng thái mỗi tầng của một tầng `GatedLinearAttention` 8 đầu ($d_h = 32$) với một tầng 4 đầu ($d_h = 64$). Tầng nào lưu trữ được nhiều cặp khóa–giá trị hơn và nhiều gấp bao nhiêu lần?

<!--en:793b0633-->
2. Xét một đầu có $T = 4{,}096$ và $d_k = d_v = 64$ ở định dạng `float32` ($4$ byte), mặt nạ đối ngẫu đầy đủ cỡ $T \times T$ là $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ chiếm bao nhiêu bộ nhớ khi so với cách tính chia khối dùng kích thước khối $m = 64$?

<!--en:6a3e45e9-->
3. Dưới hệ số suy giảm không đổi $a = 0.95$, số lượng cặp quá khứ hiệu dụng $1/(1 - a)$ được lưu giữ là bao nhiêu, và kỳ vọng bình phương nhiễu tối đa $1/((1 - a^2)d_k)$ tại $d_k = 64$ bằng bao nhiêu?

<!--en:557b98b6-->
**Đáp án:**

<!--en:803a563c-->
1. $8$ đầu cỡ $32 \times 32$ giữ $8 \times 1{,}024 = \mathbf{8{,}192\text{ entries}}$; $4$ đầu cỡ $64 \times 64$ giữ $4 \times 4{,}096 = \mathbf{16{,}384\text{ entries}}$, tức **gấp đôi số phần tử trạng thái và $\sim 2\times$ dung lượng số cặp** với đúng cùng số lượng tham số $W_{qkv}$.

<!--en:3b09942a-->
2. Ma trận đối ngẫu đầy đủ: $4{,}096^2 \times 4\text{ B} = \mathbf{64\text{ MB}}$; tính theo khối ($64$ khối mặt nạ cỡ $64 \times 64$ cộng $64$ trạng thái khối cỡ $64 \times 64$): $2 \times 64 \times 64^2 \times 4\text{ B} = \mathbf{2\text{ MB}}$ (nhỏ hơn $32\times$ và chỉ tăng tuyến tính theo $T$).

<!--en:056b13fc-->
3. Cửa sổ hiệu dụng: $1/(1 - 0.95) = \mathbf{20\text{ pairs}}$; cận nhiễu ở trạng thái dừng: $1 / ((1 - 0.95^2) \times 64) \approx 1 / (0.0975 \times 64) \approx \mathbf{0.16}$.

<!--en:633073dc-->
::: {.slide title="Tóm tắt: truy hồi trạng thái ma trận và chú ý tuyến tính"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:155c8c60-->
| Đặc tính / cơ chế | Dạng toán học | Vai trò quy mô và mô hình hóa |

<!--en:64c7f360-->
| **Bộ nhớ tích ngoài** | $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top \in \mathbb{R}^{d_v \times d_k}$, $\mathbf{y}_t = \mathbf{S}_t \mathbf{q}_t$ | Tương đương với chú ý tuyến tính nhân quả $\sum_{s \le t} (\mathbf{k}_s^\top \mathbf{q}_t)\mathbf{v}_s$ |

<!--en:cd63b668-->
| **Nhiễu với khóa ngẫu nhiên** | $\mathbb{E}\|\mathbf{S}\mathbf{k}_j - \mathbf{v}_j\|^2 = (n - 1)/d_k$ | Sai số đẳng hướng chiếu lên bảng mã với phương sai $(n-1)/(d_k d_v)$ |

<!--en:583391e8-->
| **Quy luật dung lượng truy hồi** | $n_{\max} \propto d_k d_v$ mỗi đầu ($d^2 / h$ mỗi tầng) | Dùng ít đầu nhưng mỗi đầu rộng hơn giúp lưu nhiều cặp hơn tương ứng ở cùng số tham số |

<!--en:e7a535fd-->
| **Đối ngẫu không gian trạng thái (SSD)** | $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$, $L_{ts} = \prod_{r=s+1}^t a_r$ | Thống nhất truy hồi ma trận có suy giảm với chú ý tuyến tính có mặt nạ |

<!--en:de2f4c6a-->
| **Huấn luyện theo khối** | GEMM đường chéo dài $m$ + quét $(T/m)$ bước | Khai thác các khối suy giảm ngoài đường chéo hạng 1 để đạt bộ nhớ $O(T)$ và tốc độ Tensor Core |
