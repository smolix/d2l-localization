<!--en:a7514c01-->
# Quy tắc delta

<!--en:8c450eec-->
Các bộ nhớ ma trận cộng tính trong :numref:`sec_matrix-state` lưu từng cặp mới bằng cách cộng $\mathbf{v}_t \mathbf{k}_t^\top$ vào bất cứ thứ gì đang có sẵn trong $\mathbf{S}_{t-1}$. Cơ chế đó hoạt động tốt chừng nào mỗi khóa chỉ được gắn giá trị một lần duy nhất. Thế nhưng văn bản và mã nguồn thực tế liên tục *gắn kết lại* khóa với giá trị mới: một chương trình gán `rate = 0.05` rồi về sau cập nhật thành `rate = 0.07`; một câu chuyện đưa nhân vật rời Paris sang Rome. Dưới cơ chế ghi cộng tính, truy vấn một khóa đã được ghi hai lần sẽ trả về tổng của giá trị cũ và giá trị mới, và các lần cập nhật lặp lại sẽ vùi lấp giá trị mới nhất dưới những giá trị lỗi thời. Làm thế nào một bộ nhớ ma trận kích thước cố định có thể ghi đè giá trị đang lưu dưới một khóa?

<!--en:dbcf1af4-->
Câu trả lời là *đọc trước khi ghi*: tính giá trị mà bộ nhớ hiện đang dự đoán cho $\mathbf{k}_t$ ($\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$) và chỉ ghi vào phần sai số dự đoán $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$. *Quy tắc delta* này :cite:`Widrow.Hoff.1960,Schlag.Irie.Schmidhuber.2021` thực hiện một bước hạ gradient trực tuyến trên hàm mất mát truy hồi bình phương $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ ngay trong lượt truyền xuôi. Dưới đây, ta suy dẫn hình học phép chiếu của quy tắc delta, đo lường cả lợi ích khi gắn kết lại khóa lẫn chi phí bào mòn tín hiệu trên các khóa ngẫu nhiên so với các khóa có tương quan, kết hợp nó với hệ số suy giảm vô hướng trong `GatedDeltaNet` :cite:`Yang.Kautz.Hatamizadeh.2024` được tính qua phép giải hệ tam giác theo khối :cite:`Yang.Wang.Zhang.ea.2024`, và kết lại bằng góc nhìn thống nhất xem các bộ nhớ chuỗi như những bộ giải hồi quy trực tuyến.

<!--en:addf4128-->
## Phép ghi cộng tính

<!--en:eddc9cf6-->
### Khóa được ghi hai lần

<!--en:a29e2b5a-->
Trước hết, ta hãy định lượng cách phép ghi cộng tính thất bại khi một khóa được gắn kết lại. Nếu một khóa đơn vị $\mathbf{k}$ được ghi $R$ lần với các giá trị $\mathbf{v}^{(1)}, \ldots, \mathbf{v}^{(R)}$, bộ nhớ cộng tính sẽ trả về tổng không trọng số của chúng:

<!--en:cff7d725-->
cộng thêm nhiễu giao thoa chéo giữa các khóa $\sum_i (\mathbf{k}_i^\top \mathbf{k})\mathbf{v}_i$. Hệ số suy giảm vô hướng $a_t \in (0, 1)$ làm yếu dần các giá trị cũ so với giá trị mới, nhưng nó lại làm suy giảm *mọi* khóa có cùng độ tuổi một cách không phân biệt, khiến những thông tin chỉ ghi một lần cũng phai mờ nhanh không kém các giá trị lỗi thời của những khóa được gắn kết lại (Bài tập :exref:`ex_dn-decay`).

<!--en:f3e9a211-->
Để tách bạch hiện tượng gắn kết lại khóa khỏi giao thoa chéo giữa các khóa, hàm `overwrite_recall` kiểm tra 8 khóa trực chuẩn đôi một trong $\mathbb{R}^{64}$, ghi mỗi khóa $R \in \{1, 2, 4, 8\}$ lần bằng các giá trị rút từ bộ mã đơn vị gồm 32 vector và đo tần suất mà láng giềng gần nhất trong bộ mã của $\mathbf{S}\mathbf{k}$ khớp với giá trị mới nhất $\mathbf{v}^{(R)}$.

<!--en:b915f5a8-->
Ngay cả khi hoàn toàn không có giao thoa giữa 8 khóa trực chuẩn trong $\mathbb{R}^{64}$, tỷ lệ truy hồi đúng của phép ghi cộng tính vẫn sụt từ $1.00$ tại $R = 1$ xuống $0.51$ tại $R = 2$ (chẳng khác nào tung đồng xu chọn giữa hai giá trị cộng chồng lên nhau) và chỉ còn $0.21$ tại $R = 8$ (Bài tập :exref:`ex_dn-order`).

<!--en:8acc7bc5-->
## Phép ghi dưới góc nhìn bước hạ gradient

<!--en:bb340002-->
### Quy tắc delta

<!--en:f57461fa-->
Để thay thế giá trị gắn với $\mathbf{k}_t$ trong khi làm xáo trộn các hướng khác ít nhất có thể, ta đo lỗi dự đoán bình phương của bộ nhớ trên cặp mới đi vào $(\mathbf{k}_t, \mathbf{v}_t)$:

<!--en:1e62642d-->
rồi thực hiện một bước hạ gradient $\mathbf{S}_t = \mathbf{S}_{t-1} - \beta_t \nabla_{\mathbf{S}} \ell_t(\mathbf{S}_{t-1})$ với cỡ bước (*cường độ ghi*) $\beta_t$:

<!--en:d9cace69-->
Đây chính là *quy tắc delta* :cite:`Widrow.Hoff.1960,Schlag.Irie.Schmidhuber.2021`: đọc dự đoán hiện tại $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$, rồi cộng thêm lượng hiệu chỉnh hạng một $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$. Hãy lưu ý rằng bước cập nhật gradient này diễn ra *ngay bên trong lượt truyền xuôi* trên từng token ở cả giai đoạn huấn luyện lẫn suy luận. Đối với một khóa đơn vị $\|\mathbf{k}_t\| = 1$, truy vấn $\mathbf{k}_t$ ngay sau :eqref:`eq_dn-delta` sẽ trả về $\mathbf{S}_t \mathbf{k}_t = (1 - \beta_t)\hat{\mathbf{v}}_t + \beta_t \mathbf{v}_t$, tức thay thế hoàn toàn khi $\beta_t = 1$ và pha trộn lồi khi $\beta_t \in (0, 1)$. (Ngược lại, phép ghi cộng tính $\mathbf{v}_t \mathbf{k}_t^\top$ là một bước leo đồi gradient trên độ gióng hàng tuyến tính $\mathbf{v}_t^\top \mathbf{S}\mathbf{k}_t$, vốn không hề có điểm bão hòa.)

<!--en:76991b4b-->
### Ma trận chuyển trạng thái

<!--en:1fe3a9c3-->
Đặt $\mathbf{S}_{t-1}$ làm nhân tử chung trong :eqref:`eq_dn-delta` làm lộ rõ phép chuyển ma trận tác động lên bộ nhớ hiện có:

<!--en:32eb5d1a-->
Với khóa đơn vị $\mathbf{k}_t$, ma trận đối xứng $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ giữ cố định mọi không gian con trực giao với $\mathbf{k}_t$ (trị riêng $1$) và co giãn hướng $\mathbf{k}_t$ theo trị riêng $1 - \beta_t$ (:numref:`fig_dn-geometry`):

<!--en:a57359f2-->
- $\beta_t = 0$: phép đồng nhất (không ghi);

<!--en:1f04d7b4-->
- $\beta_t \in (0, 1)$: co một phần dọc theo $\mathbf{k}_t$;

<!--en:fe753b0e-->
- $\beta_t = 1$: phép chiếu trực giao $\mathbf{I} - \mathbf{k}_t \mathbf{k}_t^\top$, xóa sạch hoàn toàn thành phần dọc theo $\mathbf{k}_t$ trước khi ghi $\mathbf{v}_t \mathbf{k}_t^\top$;

<!--en:e62cd025-->
- $\beta_t = 2$: phép phản xạ Householder $\mathbf{I} - 2\mathbf{k}_t \mathbf{k}_t^\top$ (trị riêng $-1$), đảo dấu dọc theo $\mathbf{k}_t$.

<!--en:c79aec36-->
![Ma trận chuyển $\mathbf{I} - \beta\mathbf{k}\mathbf{k}^\top$ tác động lên một vector $\mathbf{s}$ trong mặt phẳng căng bởi khóa đơn vị $\mathbf{k}$ và một hướng trực giao. Thành phần dọc theo $\mathbf{k}$ được nhân với $1 - \beta$: giữ nguyên khi $\beta = 0$, giảm một nửa khi $\beta = 0.5$, xóa bỏ khi $\beta = 1$ và đảo chiều khi $\beta = 2$. Thành phần trực giao không thay đổi.](../img/mdl-modernrnn-delta-geometry.svg)

<!--en:aec4f32b-->
Từ trị riêng $1 - \beta_t\|\mathbf{k}_t\|^2$ suy ra hai hệ quả quan trọng:

<!--en:bcc7b4af-->
1. **Khóa có chuẩn đơn vị ngăn mất ổn định:** Khi $\|\mathbf{k}_t\| = 1$ và $\beta_t \in [0, 2]$, mọi trị riêng của ma trận chuyển đều nằm trong $[-1, 1]$, nhờ đó các trạng thái bộ nhớ thuần nhất không bao giờ bùng nổ theo cấp số nhân.

<!--en:cbc20745-->
2. **Trị riêng âm mở khóa phép đếm modulo 2 (tính chẵn lẻ):** Khi $\beta_t \in [0, 1]$, toàn bộ trị riêng chuyển trạng thái đều không âm, nên với độ chính xác hữu hạn mô hình không thể theo dõi tính chẵn lẻ trên chuỗi có độ dài tùy ý :cite:`Grazzi.Siems.Franke.ea.2025`. Mở rộng $\beta_t$ lên $2$ cho phép thực hiện các phép phản xạ (trị riêng $-1$) lật trạng thái lưu trữ sau mỗi token được đếm, từ đó tính chính xác tính chẵn lẻ ở mọi độ dài. :numref:`subsec_dn-state-tracking` sẽ kiểm nghiệm xem một tầng được huấn luyện có tìm ra nghiệm này hay không.

<!--en:c0e1690e-->
### Chi phí của việc hiệu chỉnh

<!--en:1d613e91-->
Trên các khóa trực chuẩn, $\beta_t = 1$ xóa sạch giá trị cũ ở khóa được gắn kết lại mà không hề chạm tới bất kỳ khóa nào khác. Nhưng điều gì xảy ra khi $n > d_k$ hoặc khi các khóa là những vector đơn vị ngẫu nhiên khiến hai khóa phân biệt $\mathbf{k}_i$ và $\mathbf{k}_t$ có độ chồng lấp khác không $\mathbf{k}_t^\top \mathbf{k}_i$? Mỗi bước cập nhật delta kế tiếp dọc theo $\mathbf{k}_t$ sẽ chiếu loại bỏ thành phần theo hướng $\mathbf{k}_t$ khỏi $\mathbf{v}_i \mathbf{k}_i^\top$, làm co tín hiệu lưu trữ của khóa $i$ theo hệ số $1 - (\mathbf{k}_t^\top \mathbf{k}_i)^2 \approx 1 - 1/d_k$ sau mỗi bước, do đó sau $m$ lần ghi tiếp theo, chỉ còn $(1 - 1/d_k)^m \approx e^{-m/d_k}$ tín hiệu của cặp cũ còn sót lại.

<!--en:7e6fe857-->
Để thấy rõ khi nào việc xóa có mục tiêu mang lại lợi ích và khi nào gây bất lợi, hàm `delta_rule(beta)` lập trình phép ghi delta trực tuyến, còn `correction_cost` đo cả lỗi đọc bình phương lẫn tỷ lệ truy hồi láng giềng gần nhất ở độ rộng $d = 64$ qua nhiều vòng ghi và mức tương quan khóa khác nhau:

<!--en:1441e30b-->
Ta so sánh bốn quy tắc bộ nhớ (`additive`, `delta, β = 1`, `delta, β = 0.5` và phương pháp ngoại tuyến `least squares`, nơi `np.linalg.lstsq` cực tiểu hóa đồng thời $\sum_{s} \|\mathbf{S}\mathbf{k}_s - \mathbf{v}_s\|^2$ trên toàn bộ các cặp) qua ba chế độ: (1) 8 khóa trực chuẩn được ghi 4 lần mỗi khóa, (2) $n \in \{32, 64, 128, 256\}$ khóa đơn vị ngẫu nhiên độc lập chỉ ghi một lần và (3) 64 khóa có tương quan ($\rho = 0.5$) chỉ ghi một lần:

<!--en:d27535cd-->
Bảng kết quả làm nổi bật sự đánh đổi của phép chiếu trực tuyến:

<!--en:9033da41-->
- **Gắn kết lại khóa (`8 orthonormal keys, 4 writes`):** `delta` đạt tỷ lệ truy hồi $1.00$ ở cả $\beta = 1$ lẫn $\beta = 0.5$ (lỗi bình phương lần lượt là $0.00$ và $0.33$), trong khi `additive` và `least squares` không trọng số lấy trung bình cả 4 giá trị gắn cho mỗi khóa và chỉ đạt $0.28$.

<!--en:359c6209-->
- **Các khóa có tương quan (`64 keys, ρ = 0.5`):** Vì mọi khóa đều chia sẻ một hướng chung, `additive` chất chồng mọi giá trị lên thành phần chung đó (lỗi bình phương $5.82$, truy hồi $0.54$), trong khi `delta` trừ đi dự đoán dọc theo hướng chung trước khi ghi (truy hồi đạt $0.77$ tại $\beta = 1$ và $0.89$ tại $\beta = 0.5$).

<!--en:ed75b2fa-->
- **Các khóa độc lập chật chội (`128 keys`, `256 keys`):** Tại đây `delta, β = 1` có lỗi bình phương thấp hơn `additive` ($1.06$ so với $1.99$ ở $n = 128$), nhưng tỷ lệ truy hồi láng giềng gần nhất lại *thấp hơn* ($0.53$ so với $0.96$). Vì sao? Bởi việc co các giá trị đọc cũ về gần $\mathbf{0}$ giúp kéo lỗi bình phương của chúng xuống gần $\|\mathbf{0} - \mathbf{v}_j\|^2 = 1$, nhưng đồng thời làm bào mòn tín hiệu của các cặp ghi sớm so với các cặp ghi muộn. Dùng bước cập nhật nhẹ hơn $\beta = 0.5$ khôi phục được cả lỗi bình phương thấp hơn ($0.67$) lẫn tỷ lệ truy hồi cao hơn hẳn ($0.82$), tạo động lực biến $\beta_t$ thành một cổng phụ thuộc đầu vào để mạng có thể dùng $\beta_t \approx 1$ khi cần ghi đè khóa được gắn kết lại và dùng $\beta_t$ nhỏ hơn khi tích lũy thông tin mới.

<!--en:e86329ae-->
## Gated DeltaNet

<!--en:8fbf6ef5-->
### Suy giảm và hiệu chỉnh

<!--en:dfe58852-->
Vì quy tắc delta chỉ sửa đổi $\mathbf{S}_{t-1}$ dọc theo khóa hiện tại $\mathbf{k}_t$, các hướng trực giao với những khóa gần đây không bao giờ tự suy giảm. *Gated DeltaNet* :cite:`Yang.Kautz.Hatamizadeh.2024` kết hợp hệ số suy giảm vô hướng phụ thuộc đầu vào $a_t \in (0, 1)$ (để quên toàn cục) với phép cập nhật có hướng hạng một của quy tắc delta (để ghi đè khóa có mục tiêu):

<!--en:5e0c0ee7-->
Hai cổng này đảm nhiệm hai công việc khác nhau, và các thiết lập kết hợp của chúng mang lại cho tầng ba cách xử lý một cặp mới (:numref:`fig_dn-gate-modes`). Khi $a_t$ gần bằng 0, tầng xóa sạch mọi thứ đã lưu và chỉ giữ lại cặp mới, đây là phản ứng thích hợp khi chuyển đổi chủ đề. Khi $a_t \approx 1$ và $\beta_t = 1$, tầng thay thế giá trị dưới khóa hiện tại và giữ nguyên các khóa trực giao, giống như trong phép kiểm tra gắn kết lại ở trên. Khi $a_t \approx 1$ và $\beta_t$ nhỏ, tầng chỉ dịch kết quả đọc đi một phần về phía giá trị mới, sao cho nhiều lượt ghi dưới các khóa tương tự nhau sẽ được lấy trung bình thay vì để lượt ghi cuối cùng lấn át hoàn toàn.

<!--en:ea903058-->
![Một bước của Gated DeltaNet trên bộ nhớ cỡ $2 \times 2$ dưới ba thiết lập cổng. Các mũi tên biểu thị kết quả đọc dọc theo khóa hiện tại $\mathbf{k}_t$ (xanh dương) và dọc theo một khóa trực giao (tím), trước bước cập nhật (nét đứt) và sau bước cập nhật (nét liền). Hệ số suy giảm $a_t$ gần bằng 0 xóa sạch bộ nhớ và chỉ giữ lại cặp mới. Với $a_t \approx 1$, cường độ ghi $\beta_t = 1$ thay thế giá trị dưới $\mathbf{k}_t$ bằng $\mathbf{v}_t$ mà không động tới khóa kia, trong khi $\beta_t$ nhỏ chỉ dịch kết quả đọc đi một phần về phía $\mathbf{v}_t$.](../img/mdl-modernrnn-gated-delta-modes.svg)

<!--en:5dbd7fcc-->
### Tính toán theo khối

<!--en:1e26dab2-->
Vì phép chuyển tiếp $a_t(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)$ là một ma trận cỡ $d_k \times d_k$ chứ không phải số vô hướng, phép quét ngây thơ theo từng token sẽ phải nhân các ma trận cỡ $d_k \times d_k$ với chi phí $O(T d_k^3)$. :citet:`Yang.Wang.Zhang.ea.2024` đã chỉ ra cách tính :eqref:`eq_dn-gated` theo từng khối (chunk) kích thước $m$ bằng *biểu diễn WY*. Hãy viết lại :eqref:`eq_dn-gated` dưới dạng cập nhật cộng có suy giảm $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{u}_t \mathbf{k}_t^\top$ với *giá trị hiệu chỉnh hiệu dụng* $\mathbf{u}_t = \beta_t(\mathbf{v}_t - a_t \mathbf{S}_{t-1}\mathbf{k}_t)$. Bên trong một khối có độ dài $m$ xuất phát từ trạng thái đầu $\mathbf{S}_0$, việc khai triển $a_t \mathbf{S}_{t-1}\mathbf{k}_t = \gamma_t \mathbf{S}_0 \mathbf{k}_t + \sum_{s < t} L_{ts}(\mathbf{k}_s^\top \mathbf{k}_t)\mathbf{u}_s$ (trong đó $L_{ts} = \prod_{r=s+1}^t a_r$ và $\gamma_t = \prod_{r=1}^t a_r$) dẫn tới một hệ tuyến tính tam giác dưới nghiêm ngặt cỡ $m \times m$ cho các giá trị hiệu chỉnh trong khối $\mathbf{u}_1, \ldots, \mathbf{u}_m$:

<!--en:03c87c24-->
Vì vế phải có tính affine theo $\mathbf{S}_0$, hàm `delta_rule_writes` giải hệ tam giác dưới đơn vị cỡ $m \times m$ với $\mathbf{M} = \mathbf{I} + \textrm{diag}(\boldsymbol{\beta})\,\textrm{tril}_{-1}(\mathbf{L} \odot \mathbf{K}\mathbf{K}^\top)$ song song trên mọi khối và mọi đầu cho hai vế phải là $\mathbf{W} = \mathbf{M}^{-1}(\boldsymbol{\beta} \odot \mathbf{V})$ và $\mathbf{Z} = \mathbf{M}^{-1}((\boldsymbol{\beta} \odot \boldsymbol{\gamma}) \odot \mathbf{K})$, sao cho $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ ngay khi biết $\mathbf{S}_0$.

<!--en:38c5a861-->
Thế $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ vào trạng thái cuối khối $\mathbf{S}_m = \gamma_m \mathbf{S}_0 + \mathbf{U}^\top \mathbf{D}\mathbf{K}$ (trong đó $\mathbf{D}$ là ma trận đường chéo chứa các hệ số suy giảm tính tới cuối khối) giúp biểu diễn phép chuyển tiếp qua khối thành một hệ thức truy hồi ma trận affine trên $T / m$ khối:

<!--en:82ede4ce-->
Quét cặp $(\mathbf{A}, \mathbf{W}^\top \mathbf{D}\mathbf{K})$ qua $T / m$ khối chỉ tốn $(T/m) d_k^3$ phép toán (khớp với các tích ma trận nội khối bậc $O(T d_k^2)$ khi $m \approx d_k$), sau đó $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ và toàn bộ đầu ra $\mathbf{Y}$ thu được chỉ qua một phép nhân ma trận theo batch.

<!--en:90e5770f-->
Để kiểm chứng `chunked_delta_rule`, trước hết chúng ta lập trình hàm tham chiếu tuần tự theo từng token `delta_rule_recurrent`:

<!--en:1e07fc2a-->
Bây giờ ta so sánh `chunked_delta_rule` ở các kích thước khối $m \in \{16, 64\}$ với `delta_rule_recurrent` trên một chuỗi ngẫu nhiên có độ dài $T = 256$ cùng các khóa đã chuẩn hóa đơn vị:

<!--en:1a831ded-->
Thuật toán theo khối khớp với hệ thức truy hồi cấp độ token tới sai số tương đối cỡ $\sim 10^{-7}$.

<!--en:2cdc020d-->
### Cấu trúc tầng

<!--en:f9495a07-->
`GatedDeltaNet` kế thừa từ `d2l.GatedLinearAttention` (:numref:`sec_matrix-state`), chỉ thêm phép chiếu cường độ ghi `W_beta` ($\beta_{t,h} = \sigma(\mathbf{w}_{\beta,h}^\top \mathbf{x}_t + b_{\beta,h}) \in (0, 1)$ cho mỗi đầu) và ghi đè phương thức `memory` để gọi `chunked_delta_rule`. Mọi thành phần còn lại (tích chập nhân quả độ rộng 4, truy vấn và khóa chuẩn hóa $\ell_2$, hệ số suy giảm vô hướng theo từng đầu, chuẩn hóa đầu bằng RMS và cổng đầu ra SiLU) đều giữ nguyên hệt nhau.

<!--en:08491a83-->
### Gắn kết lại khóa

<!--en:b55ef495-->
Liệu một tầng `GatedDeltaNet` đã huấn luyện có thể ghi đè các khóa được gắn kết lại ở nơi mà `GatedLinearAttention` gặp khó khăn hay không? Chúng ta kiểm nghiệm một mô hình `SeqLM` một khối ($d = 64$, 4 đầu có chiều là 16, thang thời gian suy giảm ban đầu $[256, 2048]$) trên tác vụ `d2l.associative_recall` với 16 khóa rút từ 128 ký hiệu và giá trị từ 16 ký hiệu, trong đó 8 trên 16 khóa được gắn kết lại với giá trị mới chỉ sau 2 lượt ghi kể từ lần gắn kết ban đầu (`num_rebound=8, gap=2`). Giữ khoảng cách ngắn như vậy đảm bảo hai lần gắn kết có tuổi gần như bằng nhau, nên cơ chế suy giảm toàn cục theo thời gian không dễ tách giá trị mới khỏi giá trị cũ nếu không đồng thời làm quên luôn những khóa chỉ được ghi một lần. (Ta dùng một khối duy nhất vì mô hình cộng hai khối có thể xấp xỉ một bước delta qua chiều sâu; xem Bài tập :exref:`ex_dn-rebinding`.)

<!--en:5a3d9dae-->
Sử dụng `recall_by_kind` để tách riêng độ chính xác trên các khóa gắn kết lại (`rebound`) khỏi các khóa chỉ ghi một lần (`~rebound`), ta huấn luyện hai hạt giống ngẫu nhiên cho mỗi kiến trúc `GatedLinearAttention` và `GatedDeltaNet` trên tác vụ gắn kết lại 16 cặp:

<!--en:f35b0ad3-->
Việc thêm đầu `W_beta` gồm 260 tham số nâng tỷ lệ truy hồi đúng trên các khóa gắn kết lại từ khoảng $0.9$ (`gated linear attention`) lên $0.96$ hoặc cao hơn (`Gated DeltaNet`), đưa độ chính xác trên các khóa gắn kết lại tiến sát trong vòng khoảng $2$ điểm phần trăm so với các khóa chỉ ghi một lần.

<!--en:7df486a6-->
### Theo dõi trạng thái

<!--en:74e16226-->
Mọi thí nghiệm từ đầu chương tới giờ đều yêu cầu bộ nhớ lưu một thông tin rồi trả lại về sau. Một yêu cầu khác hẳn là *theo dõi* một trạng thái mà mỗi token đi qua đều có thể làm thay đổi: chiếc cốc nào đang giấu quả bóng sau một loạt lần tráo đổi, dấu ngoặc kép đang mở hay đã đóng, hoặc trong trường hợp đơn giản nhất, số lượng chữ số 1 đã đọc từ đầu tới hiện tại là chẵn hay lẻ. Tính chẵn lẻ chỉ cần đúng một bit trạng thái. Số 1 sẽ lật bit đó còn số 0 giữ nguyên nó. Không cần lưu giữ thông tin nào thật lâu, nhưng cũng không được phép bỏ sót bất kỳ bước nào, bởi chỉ trượt một bit cũng khiến mọi câu trả lời phía sau đều sai.

<!--en:5c22d934-->
Một mạng GRU giải tác vụ này theo đúng cách một chương trình máy tính thực hiện. Các cổng của nó nhìn thấy trạng thái trước đó $\mathbf{h}_{t-1}$, nên một bước có thể tính trực tiếp quy tắc "lật nếu đầu vào bằng 1". Các hệ thức truy hồi tuyến tính trong chương này đã từ bỏ khả năng đó để đổi lấy huấn luyện song song: hệ số suy giảm và lượng ghi của chúng chỉ phụ thuộc vào đầu vào (:numref:`sec_linear-recurrence`). Để lật một bit đang lưu, một hệ thức truy hồi như vậy buộc phải nhân một tọa độ trạng thái với một số âm, trong khi hệ số suy giảm $\mathbf{z}_t \in (0, 1)$ của minGRU chỉ có thể co nhỏ tọa độ chứ không bao giờ đổi được dấu của nó. Quy tắc delta cũng chịu đúng hạn chế ấy chừng nào cường độ ghi vẫn là hàm sigmoid, bởi khi đó phép chuyển tiếp :eqref:`eq_dn-transition` có trị riêng $1 - \beta_t \in (0, 1)$ dọc theo hướng khóa. Khi cho phép $\beta_t \in (0, 2)$, trị riêng này có thể chạm tới $-1$. Một tầng ghi giá trị $\mathbf{v}$ với $\beta_t = 2$ dưới một khóa cố định $\mathbf{k}$ tại mỗi số 1, và không ghi gì tại số 0, sẽ làm thay đổi kết quả đọc theo quy luật $\mathbf{S}_t\mathbf{k} = 2\mathbf{v} - \mathbf{S}_{t-1}\mathbf{k}$ tại mỗi số 1. Xuất phát từ bộ nhớ rỗng, kết quả đọc luân phiên giữa $2\mathbf{v}$ và $\mathbf{0}$, chính là tính chẵn lẻ.

<!--en:1841b126-->
Vậy là phép dựng đã tồn tại về mặt toán học, nhưng liệu quá trình huấn luyện có tìm ra nó không? Chúng ta huấn luyện mô hình `d2l.SeqLM` gồm hai khối với độ rộng 64, đúng độ sâu mà :citet:`Grazzi.Siems.Franke.ea.2025` sử dụng cho tác vụ này, trên các chuỗi nhị phân ngẫu nhiên dài 64 bit để xuất ra tính chẵn lẻ của các bit đã đọc tại mọi bước. Sau đó ta kiểm tra mô hình trên các chuỗi dài 256 bit nhằm phân biệt một mô hình thực sự học được quy tắc với một mô hình chỉ khớp các độ dài từng gặp lúc huấn luyện. Bốn bộ trộn chuỗi cùng so tài: GRU, minGRU, `GatedDeltaNet` và `GatedDeltaNetReflect` (nhân đôi hàm sigmoid của cường độ ghi và giữ nguyên mọi phần còn lại). Nếu lập luận trên là đúng, GRU và tầng có $\beta_t \in (0, 2)$ sẽ trả lời đúng tại mọi vị trí kể cả vượt quá độ dài huấn luyện, trong khi minGRU và quy tắc delta dùng sigmoid thông thường sẽ thất bại và rơi về mức đoán ngẫu nhiên $0.5$ ngay khi chuỗi dài hơn độ dài lúc huấn luyện.

<!--en:504dc123-->
Chúng ta huấn luyện hai lần chạy cho mỗi bộ trộn và báo cáo độ chính xác trên các vị trí 1–64 (độ dài gặp trong huấn luyện) cùng các vị trí 65–256:

<!--en:89905f1c-->
GRU trả lời đúng tại mọi vị trí trong cả hai lần chạy, ở cả độ dài huấn luyện lẫn vượt xa ngoài độ dài đó. Ngược lại, minGRU và quy tắc delta dùng sigmoid không làm được như vậy. Trên 64 vị trí đầu tiên chúng đạt trên mức ngẫu nhiên, với minGRU nhỉnh hơn $0.5$ đôi chút và Gated DeltaNet đạt khoảng từ $0.75$ đến $0.8$, nhưng không mô hình nào thực sự học được quy tắc: vượt qua vị trí 64, cả hai đều trả lời ở mức $0.50$, chẳng khác nào tung đồng xu. Việc nhân đôi cường độ ghi làm thay đổi hẳn cục diện. `GatedDeltaNetReflect` đạt $1.00$ trên độ dài huấn luyện và giữ vững độ chính xác đó tới tận 256 bit. Đây là kết quả điển hình chứ không phải một cặp lần chạy may mắn: trong khoảng năm mươi lần chạy bổ sung, tất cả trừ đúng một lần đều khái quát hóa theo cách này, và ngay cả trường hợp ngoại lệ đó vẫn đạt khoảng $0.9$ sau vị trí 64. Như vậy, tính tuyến tính không phải là rào cản. Thứ mà các hệ thức truy hồi tuyến tính đã từ bỏ là phép cập nhật phụ thuộc vào trạng thái, còn việc một bộ nhớ ma trận vẫn theo dõi được trạng thái hay không phụ thuộc vào miền trị riêng của ma trận chuyển tiếp. Mô hình minGRU vừa không có trị riêng âm vừa không có cổng nhìn thấy trạng thái. Thêm khối thứ hai cũng không bù đắp được dấu âm còn thiếu nên mô hình thất bại.

<!--en:c4603589-->
Tuy nhiên, phép phản xạ này khá nhạy cảm. Hàm sigmoid nhân đôi chỉ tiệm cận $\beta_t = 2$, nên mỗi lần lật cũng đồng thời làm co nhẹ bit đang lưu, và một lần chạy dừng lại chưa sát mức 2 sẽ giảm dần độ chính xác trên các chuỗi rất dài (Bài tập :exref:`ex_dn-parity`). Các bài toán theo dõi trạng thái khó hơn, chẳng hạn bám theo nhiều chiếc cốc qua hàng loạt lần tráo đổi, đòi hỏi nhiều hơn một phép phản xạ trên mỗi token.

<!--en:31afd808-->
## Bộ nhớ dưới góc nhìn hồi quy

<!--en:e4d09b7e-->
Nhìn rộng ra, mọi bộ nhớ ma trận trong chương này cũng như cơ chế chú ý softmax đều có thể hiểu là đang khớp trực tiếp một bộ dự đoán hồi quy từ các khóa $\mathbf{K}_t \in \mathbb{R}^{t \times d_k}$ sang các giá trị $\mathbf{V}_t \in \mathbb{R}^{t \times d_v}$ ngay trong quá trình đọc chuỗi :cite:`Wang.Shi.Fox.2025`. Nghiệm cực tiểu bình phương tối thiểu tuyến tính chính xác của $\sum_{s \le t} \|\mathbf{S}\mathbf{k}_s - \mathbf{v}_s\|^2$ là:

<!--en:4251c516-->
trong đó $(\mathbf{K}_t^\top \mathbf{K}_t)^{-1}$ được thay bằng nghịch đảo giả khi $t < d_k$. Hãy quan sát hai thừa số của :eqref:`eq_dn-least-squares` (:numref:`tab_dn-regression`):

<!--en:7943d2dd-->
- **Chú ý tuyến tính** chỉ giữ lại thừa số thứ nhất, tức mômen chéo chưa chuẩn hóa $\mathbf{V}_t^\top \mathbf{K}_t = \sum_{s \le t} \mathbf{v}_s \mathbf{k}_s^\top$, bỏ qua nghịch đảo Gram $(\mathbf{K}_t^\top \mathbf{K}_t)^{-1}$ có vai trò khử tương quan giữa các khóa chồng lấp.

<!--en:af53bcef-->
- **Quy tắc delta** thực hiện một bước hạ gradient ngẫu nhiên trực tuyến trên mỗi token hướng về :eqref:`eq_dn-least-squares`, trong khi **Gated DeltaNet** thêm suy giảm trọng số ($a_t < 1$) trước mỗi bước. Thay bước gradient hiện bằng bước ẩn gần kề $\arg\min_{\mathbf{S}} \frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ sẽ cho cỡ bước chuẩn hóa $\beta_t / (1 + \beta_t\|\mathbf{k}_t\|^2)$ của Longhorn :cite:`Liu.Wang.Wu.ea.2024` (Bài tập :exref:`ex_dn-implicit`), còn việc lưu giữ tường minh $(\mathbf{K}_t^\top \mathbf{K}_t + \lambda\mathbf{I})^{-1}$ dẫn tới phương pháp bình phương tối thiểu đệ quy (Bài tập :exref:`ex_dn-rls`).

<!--en:83f55fe6-->
- **Chú ý softmax** thực hiện hồi quy hàm hạt nhân Nadaraya–Watson *phi tham số* (:numref:`sec_attention-pooling`) ngay tại thời điểm truy vấn trên toàn bộ các cặp đã lưu, tránh được sai số nén tham số với cái giá là bộ nhớ đệm KV bậc $O(t)$.

<!--en:ab92c337-->
Nghiệm khớp chính xác cũng có thể được cập nhật cuốn chiếu từng cặp một. Mỗi cặp mới làm thay đổi $\mathbf{K}_t^\top \mathbf{K}_t$ một lượng cập nhật hạng một $\mathbf{k}_t\mathbf{k}_t^\top$, nên công thức Sherman–Morrison (:numref:`subsec_mdl-block-matrices`) cập nhật được ma trận nghịch đảo mà không cần giải nghịch đảo ma trận lại từ đầu. Đó chính là phương pháp bình phương tối thiểu đệ quy. Phương pháp này mang thêm một trạng thái thứ hai cỡ $d_k \times d_k$ bên cạnh bộ nhớ chính (Bài tập :exref:`ex_dn-rls`).

<!--en:c87f7ae0-->
:Các cơ chế bộ nhớ dưới góc nhìn hồi quy trên những cặp đã đọc.

<!--en:99d76f8d-->
| Bộ nhớ | Đại lượng được khớp | Cách thực hiện | Trạng thái |

<!--en:e898c6e8-->
| Chú ý softmax | trung bình có trọng số hàm hạt nhân của mọi giá trị | tại thời điểm truy vấn | toàn bộ các cặp |

<!--en:496a3722-->
| Chú ý tuyến tính | $\mathbf{V}^\top\mathbf{K}$, bình phương tối thiểu không có hiệu chỉnh khóa | một phép cộng mỗi cặp | $d_v \times d_k$ |

<!--en:bb77d212-->
| Chú ý tuyến tính có cổng | tương tự trên, đánh trọng số ưu tiên các cặp gần đây | một phép cộng mỗi cặp | $d_v \times d_k$ |

<!--en:1e980258-->
| Quy tắc delta | bình phương tối thiểu xấp xỉ | một bước gradient mỗi cặp | $d_v \times d_k$ |

<!--en:c5cb210f-->
| Gated DeltaNet | bình phương tối thiểu có suy giảm trọng số, xấp xỉ | một bước gradient mỗi cặp | $d_v \times d_k$ |

<!--en:de31b8ab-->
Trong tất cả các kiến trúc này, việc học vận hành trên hai thang thời gian: *trọng số nhanh* của trạng thái $\mathbf{S}_t$ khớp các liên kết khóa–giá trị của ngữ cảnh hiện tại trong lượt lan truyền xuôi, trong khi *trọng số chậm* của mạng ($\mathbf{W}_{qkv}, \mathbf{W}_a, \mathbf{W}_\beta, \ldots$) được huấn luyện qua nhiều chuỗi bằng lan truyền ngược nhằm tạo ra các khóa, giá trị, truy vấn và cỡ bước giúp phép khớp trực tuyến đó đạt hiệu quả cao. Tuy nhiên, ngay cả với quy tắc ghi tối ưu, một ma trận cỡ $d_v \times d_k$ vẫn chỉ có hạng hữu hạn và dung lượng bit hữu hạn; :numref:`sec_hybrids` sẽ đo giới hạn cứng đó và chỉ ra cách xen kẽ một tỷ lệ nhỏ các tầng chú ý đầy đủ để gỡ bỏ giới hạn này.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:644547ce-->
Vì các bộ nhớ ma trận kiểu cộng chồng chập mọi lượt ghi vào cùng một khóa, việc truy vấn một khóa đã được gắn kết lại sẽ trả về tổng của cả giá trị cũ lẫn giá trị mới. Quy tắc delta đọc dự đoán hiện tại $\mathbf{S}_{t-1}\mathbf{k}_t$ trước khi ghi và chỉ cộng thêm phần hiệu chỉnh sai số $\beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$, tức một bước hạ gradient trực tuyến trên $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ có ma trận chuyển tiếp $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ co bộ nhớ một cách có chọn lọc dọc theo hướng $\mathbf{k}_t$. Dù cơ chế xóa có mục tiêu vượt trội hơn phép ghi cộng bất cứ khi nào các khóa được gắn kết lại hoặc tương quan với nhau, việc xóa quá mạnh ($\beta_t = 1$) có thể làm xói mòn các tín hiệu ghi sớm hơn khi nhiều khóa ngẫu nhiên chồng lấp nhau. `GatedDeltaNet` kết hợp cường độ ghi phụ thuộc đầu vào $\beta_t$ với hệ số suy giảm vô hướng theo đầu $a_t$, đồng thời tính hệ thức truy hồi theo các khối song song thông qua phép giải hệ tam giác dưới (`delta_rule_writes`) và phép quét cấp độ khối (`chunked_delta_rule`), giúp khôi phục đáng tin cậy các khóa gắn kết lại trong bài toán truy hồi liên kết.

<!--en:2294243a-->
## Bài tập

<!--en:abdd1c3b-->
1. **Thứ tự không quan trọng.** Hãy chứng minh rằng bộ nhớ cộng sau một dãy các lượt ghi không phụ thuộc vào thứ tự thực hiện các lượt ghi đó. Từ đó hãy kết luận rằng không một quy tắc đọc nào, dù khéo léo đến đâu, có thể khôi phục giá trị mới nhất trong số $R$ giá trị được ghi dưới cùng một khóa chỉ từ bộ nhớ cộng đơn thuần, đồng thời tính tỷ lệ truy hồi đúng mà quy tắc tốt nhất đạt được khi $R$ giá trị đó đôi một phân biệt. Tỷ lệ truy hồi đo được sau tám lượt ghi thay đổi thế nào khi bảng mã tăng từ 32 lên 1024 giá trị, và vì sao?
   :exlabel:`ex_dn-order`

<!--en:00fc44cb-->
1. [code] **Dùng suy giảm thay cho hiệu chỉnh.** Hãy gắn thêm một hệ số suy giảm không đổi cho phép ghi cộng trong `overwrite_recall`, tức $\mathbf{S} \leftarrow a\mathbf{S} +
   \mathbf{v}\mathbf{k}^\top$.
    1. Với $R = 2, 4, 8$, hãy tìm hệ số suy giảm $a$ lớn nhất mà tại đó giá trị mới nhất được truy hồi đúng ít nhất 95% số lần. Vì sao đáp án phụ thuộc vào số lượt ghi xen giữa hai lần ghi của cùng một khóa, và vì sao hệ số suy giảm nhỏ hơn không bao giờ gây hại trong phép thử này?
    1. Bây giờ hãy thay các khóa trực chuẩn bằng 16 khóa đơn vị ngẫu nhiên trong không gian độ rộng 64. Hãy ghi đè 8 khóa trong số đó $R$ lần như trước, chỉ ghi 8 khóa còn lại đúng một lần ngay ở đầu chuỗi, rồi đo tỷ lệ truy hồi của cả hai loại khóa ở cuối chuỗi. Quy tắc ghi nào phục vụ tốt cả hai loại khóa?
   :exlabel:`ex_dn-decay`

<!--en:e3c84f91-->
1. **Bước cập nhật ẩn.** Hãy chứng minh rằng điểm cực tiểu hóa của $\tfrac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 +
   \tfrac{\beta}{2}\|\mathbf{S}\mathbf{k} - \mathbf{v}\|^2$ là $\mathbf{S}_{t-1} - \frac{\beta}{1 + \beta\|\mathbf{k}\|^2}
   (\mathbf{S}_{t-1}\mathbf{k} - \mathbf{v})\mathbf{k}^\top$. (Gợi ý: hãy cho gradient bằng không rồi nhân kết quả với $\mathbf{k}$ để tìm $\mathbf{S}\mathbf{k}$ trước.) Hãy tìm các trị riêng của phép chuyển tiếp tương ứng và chứng minh rằng bước cập nhật này chỉ truy hồi chính xác cặp mới ở giới hạn $\beta \to \infty$.
   :exlabel:`ex_dn-implicit`

<!--en:8eea3d19-->
1. [code] **Bình phương tối thiểu đệ quy.** Một nghiệm bình phương tối thiểu có điều chuẩn, vốn tiệm cận :eqref:`eq_dn-least-squares` khi $\lambda \to 0$, có thể được cập nhật từng cặp một nếu bộ nhớ lưu thêm $\mathbf{P}_t =
   (\mathbf{K}_t^\top \mathbf{K}_t + \lambda\mathbf{I})^{-1}$.
    1. Hãy sử dụng công thức Sherman–Morrison ở :numref:`subsec_mdl-block-matrices` để suy dẫn công thức cập nhật của $\mathbf{P}_t$ và $\mathbf{S}_t$ sau khi nhận thêm một cặp mới, đồng thời chỉ ra rằng phép cập nhật của $\mathbf{S}_t$ chính là một quy tắc delta ghi dọc theo hướng $\mathbf{P}_t\mathbf{k}_t$ thay vì $\mathbf{k}_t$. Trạng thái giờ đây lưu giữ bao nhiêu con số so với mức $d_v d_k$ của quy tắc delta?
    1. Hãy lập trình phương pháp này và so sánh với quy tắc delta trên bài kiểm tra ghi đè. Vì sao bình phương tối thiểu đệ quy, vốn là nghiệm khớp tốt nhất trên toàn bộ các cặp, lại truy hồi kém giá trị mới nhất? Cần sửa đổi như thế nào để khắc phục điều đó?
   :exlabel:`ex_dn-rls`

<!--en:78302446-->
1. [code] **Tính chẵn lẻ.** ● Cường độ ghi của `GatedDeltaNet` là hàm sigmoid, nên trị riêng $1 - \beta_t$ của phép chuyển tiếp dọc theo hướng khóa nằm trong khoảng $(0, 1)$. Khi thay $\sigma(\cdot)$ bằng $2\sigma(\cdot)$, trị riêng này nằm trong khoảng $(-1, 1)$.
    1. Ngay cả khi đó, một tầng đã huấn luyện cũng chỉ có thể tiệm cận mức $\beta_t = 2$. Trong phép dựng bài toán chẵn lẻ của :numref:`subsec_dn-state-tracking`, hãy đặt $\beta = 2 - \epsilon$ tại mỗi token được đếm và chứng minh rằng sau $n$ token được đếm, kết quả đọc bằng $\big(1 - (\epsilon - 1)^n\big)\mathbf{v}$. Khoảng chênh lệch giữa hai kết quả đọc sau số lần đếm lẻ và sau số lần đếm chẵn co nhỏ nhanh đến mức nào? Với $\epsilon = 0.01$, sau bao nhiêu token được đếm thì khoảng chênh lệch đó giảm xuống dưới 1% của $\|\mathbf{v}\|$, và điều đó có ý nghĩa gì đối với phép đọc đầu ra có độ chính xác dấu phẩy động hữu hạn?
    1. :numref:`subsec_dn-state-tracking` đã kiểm tra các mô hình ở độ dài gấp bốn lần độ dài huấn luyện. Hãy huấn luyện lại `Gated DeltaNet, 2σ` và kiểm tra trên các chuỗi dài 1024 bit và 4096 bit. Độ chính xác bắt đầu suy giảm ở độ dài nào, và độ dài đó có nhất quán với câu trả lời của bạn ở ý đầu tiên không?
   :exlabel:`ex_dn-parity`

<!--en:23506d47-->
1. [code] **Các con đường khác để xử lý gắn kết lại.** Thí nghiệm gắn kết lại đã cố định ba lựa chọn sao cho chỉ riêng quy tắc ghi mới có thể hiệu chỉnh giá trị. Hãy lần lượt nới lỏng từng lựa chọn một và giải thích từng kết quả.
    1. Hãy tắt cơ chế suy giảm của chú ý tuyến tính có cổng bằng cách ghi đè phương thức `decays` (vốn trả về $\log a_t$) để trả về các số không có cùng kích thước, sao cho mọi $a_t = 1$, rồi huấn luyện lại. Tỷ lệ truy hồi thay đổi thế nào trên các khóa bị ghi đè và trên các khóa chỉ ghi một lần?
    1. Hãy khôi phục cơ chế suy giảm và cho phép mỗi lượt ghi đè xuất hiện ở bất kỳ vị trí nào về sau (`gap=None` trong `task`). Khoảng cách hiệu năng giữa hai loại tầng có thu hẹp lại không? Hãy giải thích dựa trên tuổi của hai giá trị.
    1. Hãy huấn luyện cả hai loại tầng với hai khối thay vì một khối. Làm thế nào hai tầng cộng kết hợp với nhau lại có thể hiệu chỉnh được một giá trị?
   :exlabel:`ex_dn-rebinding`

<!--en:e74aae10-->
[Thảo luận](https://d2l.discourse.group/t/36784)

<!--en:6f6e76f7-->
Quy tắc delta và Gated DeltaNet<br>**hiệu chỉnh lỗi đọc-trước-khi-ghi · hình học phép chiếu Householder · giải hệ tam giác theo khối WY · bộ nhớ như bài toán hồi quy trực tuyến**

<!--en:149202ac-->
::: {.slide title="Vì sao bộ nhớ ma trận cộng tính thất bại trên các khóa được gắn kết lại"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:6ba14efa-->
Các chương trình và văn bản tường thuật liên tục cập nhật trạng thái (`rate = 0.05` $\to$ `rate = 0.07`, hoặc một nhân vật di chuyển từ Paris tới Rome). Khi một khóa đơn vị $\mathbf{k}$ được ghi $R$ lần với các giá trị $\mathbf{v}^{(1)}, \ldots, \mathbf{v}^{(R)}$, bộ nhớ cộng tính trả về chồng chập không trọng số của chúng:

<!--en:cb551021-->
Kiểm tra $8$ khóa trực chuẩn đôi một trong $\mathbb{R}^{64}$ (không có giao thoa chéo giữa các khóa), mỗi khóa được ghi $R \in \{1, 2, 4, 8\}$ lần:

<!--en:aa850fde-->
Ngay cả khi số chiều lớn gấp $8\times$ số khóa, tỷ lệ truy hồi giá trị mới nhất của bộ nhớ cộng tính vẫn sụp xuống mức tung đồng xu ($0.51$) tại $R = 2$ và $0.21$ tại $R = 8$. Hệ số suy giảm toàn cục $a_t < 1$ chỉ làm mờ giá trị cũ bằng cách làm già đi *mọi* khóa một cách không phân biệt.

<!--en:046c7199-->
::: {.slide title="Quy tắc delta: một bước hạ gradient trực tuyến trên mất mát truy hồi"}

<!--en:f42cfda6-->
[Đọc trước khi ghi]{.kicker}

<!--en:6c14dae3-->
- **Đọc trước khi ghi:** Đọc dự đoán $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$ trước, sau đó ghi phần dư lỗi đã co giãn $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$.

<!--en:6002e646-->
- **Thay thế chính xác tại $\beta_t = 1$:** Với $\|\mathbf{k}_t\| = 1$, ta có ngay $\mathbf{S}_t \mathbf{k}_t = \mathbf{v}_t$ chỉ sau một bước.

<!--en:e1d289da-->
::: {.slide title="Hình học phép chiếu của ma trận chuyển trạng thái delta"}

<!--en:7e4ea30e-->
[Xóa có định hướng]{.kicker}

<!--en:30cb410d-->
Đặt $\mathbf{S}_{t-1}$ làm nhân tử chung trong công thức cập nhật delta sẽ làm lộ rõ ma trận chuyển trạng thái nhân từ bên phải:

<!--en:12dd69bc-->
Với khóa đơn vị $\|\mathbf{k}_t\| = 1$, ma trận $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ có trị riêng **$1$** trên không gian con $(d_k - 1)$ chiều $\mathbf{k}_t^\perp$ và trị riêng **$1 - \beta_t$** dọc theo $\mathbf{k}_t$:

<!--en:1e237e32-->
- **$\beta_t = 0$:** Ma trận đơn vị $\mathbf{I}$ (bộ nhớ giữ nguyên).

<!--en:c73bdf92-->
- **$\beta_t \in (0, 1)$:** Co một phần dọc theo $\mathbf{k}_t$.

<!--en:c91fd284-->
- **$\beta_t = 1$:** Phép chiếu trực giao $\mathbf{I} - \mathbf{k}_t\mathbf{k}_t^\top$ (xóa hoàn toàn hướng $\mathbf{k}_t$ trước khi ghi $\mathbf{v}_t \mathbf{k}_t^\top$).

<!--en:37a8eb53-->
- **$\beta_t = 2$:** Phép phản xạ Householder $\mathbf{I} - 2\mathbf{k}_t\mathbf{k}_t^\top$ (trị riêng $-1$, đảo dấu dọc theo $\mathbf{k}_t$).

<!--en:c8f2b5b0-->
::: {.slide title="Tính ổn định nhờ khóa đơn vị và phản xạ chẵn lẻ Householder"}

<!--en:add1fec0-->
[Tính chất phổ]{.kicker}

<!--en:560229c2-->
- **Bắt buộc chuẩn hóa $\ell_2$ cho khóa:** Dọc theo $\mathbf{k}_t$, trị riêng $\lambda_{\mathbf{k}} = 1 - \beta_t\|\mathbf{k}_t\|^2$ chỉ nằm gọn trong $[-1, 1]$ với mọi $\beta_t \in [0, 2]$ khi $\|\mathbf{k}_t\| = 1$.

<!--en:c175820e-->
- **Trị riêng âm mở khóa tính chẵn lẻ:** Các hệ số suy giảm dương $a_t > 0$ không thể đếm modulo $2$; tại $\beta_t = 2$, phản xạ Householder ($\lambda_{\mathbf{k}} = -1$) lật giá trị đọc qua lại giữa $\mathbf{0} \leftrightarrow 2\mathbf{v}$.

<!--en:37abad06-->
::: {.slide title="Chi phí ẩn của việc hiệu chỉnh: hiện tượng bào mòn tín hiệu"}

<!--en:c035ecef-->
[Các khóa ngẫu nhiên chật chội]{.kicker}

<!--en:047642b0-->
- **Co rút ngoài ý muốn:** Mỗi khóa đơn vị ngẫu nhiên về sau $\mathbf{k}_s$ có bình phương độ chồng lấp kỳ vọng bằng $1/d_k$ với $\mathbf{k}_i$, làm co $\mathbf{v}_i$ theo hệ số $1 - 1/d_k$ ở mỗi bước.

<!--en:3068966a-->
- **Suy giảm khi bộ nhớ chật:** Sau $m = 2d_k$ lần ghi ngẫu nhiên với $\beta = 1$, các tín hiệu ban đầu bị bào mòn xuống còn $e^{-2} \approx 13.5\%$.

<!--en:d926a87d-->
::: {.slide title="Đánh giá chuẩn bốn quy tắc ghi qua ba chế độ" layout="code"}

<!--en:b8ef1134-->
[Cộng tính so với delta so với bình phương tối thiểu]{.kicker}

<!--en:c4fb8137-->
So sánh `additive`, `delta, β = 1`, `delta, β = 0.5` và phương pháp ngoại tuyến `least squares` ($\mathbf{S}^\star = \mathbf{V}^\top \mathbf{K}(\mathbf{K}^\top \mathbf{K})^+$, khớp đồng thời mọi cặp) tại độ rộng $d = 64$:

<!--en:f14e0e5a-->
::: {.slide title="Khi nào xóa có mục tiêu phát huy tác dụng và vì sao βt phải được học"}

<!--en:2cc16424-->
[Diễn giải bảng so sánh quy tắc ghi]{.kicker}

<!--en:ab32d595-->
Kết quả thực nghiệm bộc lộ ba chế độ rõ rệt thúc đẩy việc học cổng phụ thuộc đầu vào $\beta_t \in (0, 1)$:

<!--en:ff529376-->
1. **Gắn kết lại khóa (`8 orthonormal keys, 4 writes`):** `delta` ($\beta = 1$ hoặc $0.5$) đạt **tỷ lệ truy hồi $1.00$** cho giá trị mới nhất, trong khi `additive` và `least squares` không trọng số lấy trung bình cả $4$ giá trị gắn với mỗi khóa ($0.28$).

<!--en:de46967a-->
2. **Các khóa có tương quan (`64 keys, ρ = 0.5`):** `additive` chất chồng mọi giá trị lên hướng khóa chung (lỗi $5.82$, truy hồi $0.54$), trong khi `delta` trừ đi dự đoán theo hướng chung trước khi ghi (truy hồi đạt **$0.89$** tại $\beta = 0.5$).

<!--en:ba406d64-->
3. **Các khóa độc lập chật chội (`128 keys`, `256 keys`):** Tại $n = 128$, `delta, β = 1` có lỗi bình phương *thấp hơn* `additive` ($1.06$ so với $1.99$) nhưng tỷ lệ truy hồi lại *kém hơn* ($0.53$ so với $0.96$), vì việc co các giá trị đọc cũ về $\mathbf{0}$ kẹp lỗi bình phương gần $\|\mathbf{0} - \mathbf{v}_j\|^2 = 1$ nhưng làm bào mòn các tín hiệu ghi sớm. Giảm một nửa cỡ bước xuống $\beta = 0.5$ khôi phục **truy hồi ở mức $0.82$** cùng **lỗi bình phương $0.67$**.

<!--en:2141b3e2-->
::: {.slide title="Gated DeltaNet: suy giảm toàn cục kết hợp ghi đè có mục tiêu"}

<!--en:3792beea-->
[Hệ thức truy hồi Gated DeltaNet]{.kicker}

<!--en:954507c4-->
- **Ba chế độ vận hành (Yang và cộng sự, 2024):**
  1. **Xóa toàn cục ($a_t \to 0$):** Xóa sạch toàn bộ ma trận tại ranh giới chuyển chủ đề.
  2. **Cập nhật khóa có mục tiêu ($a_t \approx 1, \beta_t \to 1$):** Ghi đè $\mathbf{k}_t$ trong khi bảo toàn $\mathbf{k}_t^\perp$.
  3. **Tích lũy nhẹ nhàng ($a_t \approx 1, \beta_t \approx 0.2$):** Ghi liên kết với mức bào mòn thấp.

<!--en:fdc094b9-->
::: {.slide title="Tính toán theo khối qua phép giải hệ tam giác dưới (dạng WY)"}

<!--en:39be9e78-->
[Hệ tam giác nội khối]{.kicker}

<!--en:5ced0d7e-->
- **Biểu diễn WY:** Viết lại hệ thức truy hồi delta thành $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{u}_t \mathbf{k}_t^\top$ với các giá trị đã hiệu chỉnh $\mathbf{u}_t$.

<!--en:55dac04e-->
- **Giải song song hệ tam giác $m \times m$:** Giải song song $\mathbf{M}\mathbf{W} = \boldsymbol{\beta} \odot \mathbf{V}$ và $\mathbf{M}\mathbf{Z} = (\boldsymbol{\beta} \odot \boldsymbol{\gamma}) \odot \mathbf{K}$ trên toàn bộ các khối để thu được $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$.

<!--en:fbc50197-->
::: {.slide title="Phép quét ma trận liên khối và kiểm chứng số học"}

<!--en:eceb3ce9-->
[Kiểm chứng thuật toán theo khối]{.kicker}

<!--en:b8891f38-->
Thế $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ vào trạng thái cuối khối dẫn tới một hệ thức truy hồi ma trận affine qua $T/m$ khối:

<!--en:7941f9e5-->
- **Độ phức tạp cân bằng:** Hợp thành $\mathbf{A}^{(c)}$ qua $T/m$ khối tốn $(T/m)d_k^3$ FLOP, khớp với các phép GEMM nội khối bậc $O(T d_k^2)$ bất cứ khi nào kích thước khối $m \approx d_k$.

<!--en:a0132ae6-->
::: {.slide title="Lập trình GatedDeltaNet như một lớp con thay thế trực tiếp của GLA"}

<!--en:597bc086-->
[Thiết kế hướng đối tượng gọn gàng]{.kicker}

<!--en:9c8d1db4-->
Vì `GatedLinearAttention` (§{sec_matrix-state}) đã tách riêng hệ thức truy hồi trạng thái vào phương thức `memory(X, Q, K, V, log_a)`, `GatedDeltaNet` chỉ thêm đúng một phép chiếu tuyến tính `W_beta` ($d \to h$) và ghi đè `memory`:

<!--en:c98a55d1-->
Mọi thành phần khác (tích chập nhân quả độ rộng 4, truy vấn và khóa chuẩn hóa $\ell_2$, khởi tạo suy giảm theo đầu phân bố log-đều, RMSNorm theo từng đầu và cổng đầu ra SiLU) đều được kế thừa nguyên vẹn.

<!--en:383f1923-->
::: {.slide title="Thí nghiệm gắn kết lại khóa: ghi đè với khoảng cách ngắn"}

<!--en:edf40355-->
[Kết quả chuẩn đánh giá gắn kết lại]{.kicker}

<!--en:c17b2812-->
So sánh mô hình `GatedLinearAttention` 1 khối với mô hình `GatedDeltaNet` 1 khối ($d = 64$, $4$ đầu cỡ $16 \times 16$) trên bài toán truy hồi liên kết $16$ cặp, trong đó $8$ trên $16$ khóa được gắn kết lại với giá trị mới chỉ **sau `gap=2` lượt ghi kể từ lần gắn kết đầu tiên**:

<!--en:81718780-->
- **Vì sao `gap=2` cô lập được vai trò của quy tắc delta:** Khi một khóa bị ghi đè chỉ $2$ cặp sau lần gắn kết đầu tiên, hai lần gắn kết có tuổi gần như bằng nhau, nên suy giảm toàn cục $a_t$ không thể làm mờ giá trị cũ mà không xóa luôn các khóa chỉ ghi một lần trước bước đó.

<!--en:f18a6bdc-->
- **Ghi đè tin cậy:** Thêm phép chiếu `W_beta` có $260$ tham số nâng độ chính xác trên khóa gắn kết lại lên **$0.96$ hoặc cao hơn** qua các lần chạy, vượt lên trước `GatedLinearAttention` (khoảng $0.9$) và chỉ kém độ chính xác trên khóa ghi một lần khoảng $2$ điểm.

<!--en:667d2e70-->
::: {.slide title="Vì sao thử nghiệm với 1 khối: chiều sâu có thể xấp xỉ một bước delta"}

<!--en:ed9152e6-->
[Tương tác đa tầng]{.kicker}

<!--en:20632a06-->
- **Hai tầng cộng mô phỏng một bước delta:** Khối 1 (`GLA`) có thể truy vấn $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}^{(1)}\mathbf{k}_t$ đưa vào luồng phần dư để Khối 2 (`GLA`) ghi $(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$.

<!--en:4cb86c2b-->
- **Vì sao bước delta ngay trong tầng vượt trội:** `GatedDeltaNet` thực hiện đọc-trước-khi-ghi ngay bên trong *từng tầng đơn lẻ* cho số lần gắn kết lại $R$ tùy ý, giải phóng các tầng sâu hơn cho tác vụ suy luận.

<!--en:ac5f68bf-->
::: {.slide title="Bước delta gần kề ẩn (Longhorn)"}

<!--en:63b3626e-->
[Ổn định vô điều kiện không cần chuẩn hóa khóa]{.kicker}

<!--en:a7ae83c3-->
- **Hàm mục tiêu gần kề ẩn (Liu và cộng sự, 2024):** Cực tiểu hóa $\frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|_F^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ tại trạng thái *mới* $\mathbf{S}_t$.

<!--en:6d44d6ad-->
- **Ổn định vô điều kiện:** Trị riêng theo hướng khóa $\frac{1}{1 + \beta_t\|\mathbf{k}_t\|^2} \in (0, 1)$ với mọi $\|\mathbf{k}_t\|$ và $\beta_t > 0$.

<!--en:56b68b56-->
::: {.slide title="Thống nhất các bộ trộn chuỗi dưới góc nhìn bộ giải hồi quy trực tuyến"}

<!--en:f8ac5a25-->
[Góc nhìn hồi quy lúc kiểm tra]{.kicker}

<!--en:a7c172a4-->
- **Trọng số nhanh ($\mathbf{S}_t$):** Giải bài toán hồi quy tuyến tính trong ngữ cảnh $\mathbf{S}_t \mathbf{k}_s \approx \mathbf{v}_s$ qua các token $1\ldots t$ ngay trong lượt lan truyền xuôi.

<!--en:b0062406-->
- **Trọng số chậm ($\theta$):** Được huấn luyện bằng AdamW ở vòng lặp ngoài để định hình $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t, a_t, \beta_t)$.

<!--en:337a5401-->
::: {.slide title="Phân loại các bộ nhớ chuỗi dưới dạng thuật toán hồi quy"}

<!--en:de5cfb1c-->
[Bảng đối chiếu hồi quy]{.kicker}

<!--en:c760839b-->
| Bộ nhớ chuỗi | Hàm mục tiêu / bộ ước lượng hồi quy trong ngữ cảnh | Cập nhật trực tuyến trên mỗi cặp token $(\mathbf{k}_t, \mathbf{v}_t)$ | Trạng thái lưu giữ |

<!--en:f2a5d482-->
| **Chú ý tuyến tính** | Mômen chéo chưa chuẩn hóa $\mathbf{V}_t^\top \mathbf{K}_t$ (bỏ qua $(\mathbf{K}_t^\top\mathbf{K}_t)^{-1}$) | $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:b7ec41c0-->
| **Chú ý tuyến tính có cổng** | Mômen chéo đánh trọng số mũ | $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:0881a85e-->
| **DeltaNet** | SGD trực tuyến trên $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ | $\mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:df73f627-->
| **Gated DeltaNet** | SGD trực tuyến kèm suy giảm trọng số $a_t \in (0, 1)$ | $\mathbf{S}_t = a_t\mathbf{S}_{t-1}(\mathbf{I} - \beta_t\mathbf{k}_t\mathbf{k}_t^\top) + \beta_t\mathbf{v}_t\mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:392b9550-->
| **Longhorn (bước ẩn)** | Bước gần kề $\min_{\mathbf{S}} \frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ | Quy tắc delta với cỡ bước chuẩn hóa $\frac{\beta_t}{1 + \beta_t\|\mathbf{k}_t\|^2}$ | $d_v \times d_k$ |

<!--en:5b253289-->
| **Bình phương tối thiểu đệ quy** | Hồi quy ridge chính xác $\mathbf{V}_t^\top\mathbf{K}_t(\mathbf{K}_t^\top\mathbf{K}_t + \lambda\mathbf{I})^{-1}$ | Cập nhật Sherman–Morrison dọc theo $\mathbf{P}_t\mathbf{k}_t$ | $d_v d_k + d_k^2$ |

<!--en:e3054842-->
| **Chú ý softmax** | Hồi quy hàm hạt nhân phi tham số Nadaraya–Watson | Nối thêm $(\mathbf{k}_t, \mathbf{v}_t)$ vào bộ nhớ đệm; tính tại thời điểm truy vấn | $t \times (d_k + d_v)$ |

<!--en:d9a85aa2-->
::: {.slide title="Kiểm tra khái niệm: phép chuyển tiếp delta và giải hệ theo khối"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:b1fef131-->
Kiểm tra mức độ nắm vững quy tắc delta qua ba câu hỏi sau:

<!--en:88f4dcb5-->
1. Giả sử $\mathbf{S}_{t-1}\mathbf{k}_t = \hat{\mathbf{v}}_t$. Nếu áp dụng quy tắc delta với khóa đơn vị $\|\mathbf{k}_t\| = 1$ và cường độ ghi $\beta_t = 0.5$, phép đọc ngay sau đó $\mathbf{S}_t \mathbf{k}_t$ trả về giá trị gì, và điều gì xảy ra với $\mathbf{S}_t \mathbf{q}$ đối với mọi truy vấn $\mathbf{q} \perp \mathbf{k}_t$?

<!--en:a8e0db03-->
2. Vì sao phép cập nhật gần kề ẩn (Longhorn) thay $\beta_t$ bằng $\tilde{\beta}_t = \beta_t / (1 + \beta_t\|\mathbf{k}_t\|^2)$, và vì sao một bước ẩn không thể tính chính xác tính chẵn lẻ?

<!--en:7e6824e2-->
3. Trong `chunked_delta_rule`, vì sao ma trận hệ phương trình nội khối $\mathbf{M} = \mathbf{I} + \textrm{diag}(\boldsymbol{\beta})\,\textrm{tril}_{-1}(\mathbf{L} \odot \mathbf{K}\mathbf{K}^\top)$ lại là ma trận tam giác dưới đơn vị?

<!--en:557b98b6-->
**Đáp án:**

<!--en:cf367c97-->
1. $\mathbf{S}_t \mathbf{k}_t = (1 - 0.5)\hat{\mathbf{v}}_t + 0.5\mathbf{v}_t = \mathbf{\tfrac{1}{2}(\hat{\mathbf{v}}_t + \mathbf{v}_t)}$ (pha trộn một nửa); với $\mathbf{q} \perp \mathbf{k}_t$ thì $\mathbf{k}_t^\top \mathbf{q} = 0$, nên $\mathbf{S}_t \mathbf{q} = \mathbf{\mathbf{S}_{t-1}\mathbf{q}}$ (**hoàn toàn không đổi**).

<!--en:4117543a-->
2. Việc giải $\mathbf{S} - \mathbf{S}_{t-1} + \beta_t(\mathbf{S}\mathbf{k}_t - \mathbf{v}_t)\mathbf{k}_t^\top = \mathbf{0}$ sử dụng dự đoán *sau cập nhật* $\mathbf{S}\mathbf{k}_t$, cho trị riêng theo hướng khóa $1 - \tilde{\beta}_t\|\mathbf{k}_t\|^2 = \frac{1}{1 + \beta_t\|\mathbf{k}_t\|^2} \in (0, 1)$ với mọi $\beta_t > 0$, giúp ngăn vọt lố mà không cần chuẩn hóa khóa, nhưng loại trừ các trị riêng âm ($\lambda = -1$) cần thiết cho phép phản xạ tính chẵn lẻ.

<!--en:a5193fad-->
3. Vì tính nhân quả đảm bảo giá trị hiệu chỉnh $\mathbf{u}_t$ tại bước $t$ chỉ phụ thuộc vào các lượt ghi sớm hơn $s < t$ bên trong khối ($\textrm{tril}_{-1}$ có các số không trên và phía trên đường chéo, nên $\mathbf{M}$ có các giá trị $1$ trên đường chéo).

<!--en:8c964813-->
::: {.slide title="Tóm tắt: quy tắc delta và Gated DeltaNet"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:ed4ad812-->
| Khái niệm / thành phần | Dạng toán học | Năng lực chính và đánh đổi |

<!--en:dc754dcf-->
| **Quy tắc delta** | $\mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$ | Bước gradient trực tuyến trên $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$; đọc trước khi ghi |

<!--en:41170557-->
| **Hình học phép chuyển tiếp** | $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ ($\|\mathbf{k}_t\| = 1$) | Trị riêng bằng $1$ trên $\mathbf{k}_t^\perp$, bằng $1 - \beta_t$ dọc theo $\mathbf{k}_t$ (phép chiếu tại $\beta=1$, phản xạ tại $\beta=2$) |

<!--en:7ec0b203-->
| **Chi phí xói mòn tín hiệu** | $(1 - 1/d_k)^m \approx e^{-m/d_k}$ sau $m$ lượt ghi ngẫu nhiên | Đặt $\beta_t = 1$ quá mạnh làm xói mòn các khóa chồng lấp ghi sớm; học $\beta_t \in (0, 1)$ giúp cân bằng cả hai |

<!--en:7b244eb5-->
| **Gated DeltaNet** | $\mathbf{S}_t = a_t\mathbf{S}_{t-1}(\mathbf{I} - \beta_t\mathbf{k}_t\mathbf{k}_t^\top) + \beta_t\mathbf{v}_t\mathbf{k}_t^\top$ | Kết hợp suy giảm toàn cục theo đầu $a_t$ với ghi đè khóa có mục tiêu $\beta_t$ ($0.96+$ khi gắn kết lại) |

<!--en:7bb2223d-->
| **Thuật toán WY theo khối** | Giải hệ tam giác $\mathbf{M}\mathbf{W}, \mathbf{M}\mathbf{Z}$ + quét liên khối | Tính chuyển tiếp ma trận cỡ $d_k \times d_k$ với khối lượng $O(T d_k^2)$ qua các phép GEMM song song trên Tensor Core |
