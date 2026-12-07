<!--en:e68f4615-->
# Điều khiển tối ưu, LQR và điều khiển dự báo mô hình

<!--en:25f0563b-->
Quy hoạch động (:numref:`sec_valueiter`) đã giải bài toán mặt hồ băng trơn bằng cách quét qua một bảng gồm mười sáu giá trị trạng thái cho tới khi phương trình tối ưu Bellman nghiệm đúng tại mọi ô, và mọi phương pháp kể từ đó – từ Q-learning cho đến sao chép hành vi – đều lưu một hàng bảng cho từng trạng thái. Điều gì xảy ra khi trạng thái là một vector liên tục $\mathbf{x}_t \in \mathbb{R}^d$ gồm các tọa độ vị trí, góc quay và vận tốc như chiếc xe ở :numref:`sec_mdp`, còn hành động là tín hiệu điều khiển liên tục $\mathbf{u}_t \in \mathbb{R}^m$ tác động thông qua phương trình động lực học đã biết $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$? Phép chia lưới không thể mở rộng quy mô: chỉ cần chia mỗi tọa độ trong $d$ tọa độ thành $100$ ngăn đã sinh ra tới $100^d$ ô lưới – tức *lời nguyền số chiều* (curse of dimensionality) của Bellman :cite:`BellmanDPBook`.

<!--en:2d9364b2-->
Lý thuyết điều khiển đã giải quyết bài toán này trên không gian trạng thái và hành động liên tục từ rất lâu trước khi học tăng cường sâu ra đời, khởi nguồn từ một nhận xét đại số của :citet:`Kalman.1960`. Khi động lực chuyển tiếp là tuyến tính theo trạng thái và tín hiệu điều khiển, đồng thời chi phí một bước có dạng toàn phương theo cả hai biến, quy hoạch động ngược của Bellman bảo toàn nguyên vẹn dạng toàn phương của hàm giá trị ở mọi bước thời gian. Thay vì một bảng gồm $100^d$ ô, hàm giá trị chính xác $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$ được tham số hóa gọn nhẹ bởi một ma trận đối xứng $\mathbf{P}_t$ kích thước $d \times d$ chỉ chứa $d(d+1)/2$ con số độc lập. Phép cập nhật ngược Bellman rút gọn thành *truy hồi Riccati* (Riccati recursion), và chính sách tối ưu là luật phản hồi trạng thái tuyến tính $\mathbf{u}_t^* = -\mathbf{K}_t \mathbf{x}_t$: đó chính là *bộ điều chỉnh tuyến tính–bậc hai* (Linear-Quadratic Regulator – LQR) :cite:`Kalman.1960,Anderson.Moore.2007`.

<!--en:347d1d6a-->
Hầu hết các hệ vật lý thực tế đều phi tuyến và cơ cấu chấp hành đều bị bão hòa. Hai ý tưởng mở rộng LQR sang điều khiển liên tục phi tuyến và tạo thành xương sống của tối ưu hóa quỹ đạo cũng như robot học hiện đại :cite:`Tedrake.2023,Bertsekas.2025`. Thứ nhất, *LQR lặp* (iterative LQR – iLQR) :cite:`Li.Todorov.2004` liên tục tuyến tính hóa động lực phi tuyến và xấp xỉ bậc hai hàm chi phí xung quanh một quỹ đạo ứng viên, giải bài toán LQR biến thiên theo thời gian ở lượt lan truyền ngược để cải thiện quỹ đạo ở lượt chạy tiến. Thứ hai, *điều khiển dự báo mô hình* (Model Predictive Control – MPC) :cite:`Rawlings.Mayne.Diehl.2017` biến bài toán tối ưu hóa quỹ đạo tầm hữu hạn thành một chính sách vòng kín: tại mỗi bước thời gian $t$, bộ điều khiển giải lại bài toán điều khiển trên một cửa sổ nhìn trước trượt dần xuất phát từ trạng thái đo được hiện tại $\mathbf{x}_t$, chỉ thi hành duy nhất tín hiệu điều khiển đầu tiên $\mathbf{u}_{t|t}^*$ rồi lập kế hoạch lại ở bước $t+1$. Mục này phát triển lần lượt LQR, iLQR và MPC tầm trượt, chỉ rõ khi nào phản hồi tuyến tính cục bộ là đủ, khi nào bắt buộc phải bơm năng lượng phi tuyến, và cách MPC đặt nền móng cho việc lập kế hoạch với mô hình động lực học bằng mạng nơ-ron trong :numref:`sec_model_based`.

<!--en:ad8ea4d7-->
## Điều chỉnh tuyến tính–bậc hai

<!--en:f01a288f-->
### Động lực học không gian trạng thái và chi phí bậc hai

<!--en:fc623c45-->
Theo ký hiệu của lý thuyết điều khiển, trạng thái liên tục được viết là $\mathbf{x}_t \in \mathbb{R}^d$ còn hành động (hay tín hiệu điều khiển đầu vào) được viết là $\mathbf{u}_t \in \mathbb{R}^m$. Trong khi học tăng cường cực đại hóa phần thưởng $r(\mathbf{x}_t, \mathbf{u}_t)$, điều khiển tối ưu lại cực tiểu hóa chi phí từng bước $c(\mathbf{x}_t, \mathbf{u}_t) = -r(\mathbf{x}_t, \mathbf{u}_t)$. Một hệ tuyến tính thời gian rời rạc tiến triển theo phương trình

<!--en:7c80c399-->
trong đó $\mathbf{A} \in \mathbb{R}^{d \times d}$ là ma trận chuyển tiếp trạng thái và $\mathbf{B} \in \mathbb{R}^{d \times m}$ là ma trận đầu vào điều khiển (phiên bản thời gian rời rạc tương ứng với hệ phương trình vi phân thường tuyến tính trong :numref:`sec_mdl-odes-solvers`). Trạng thái đích cần hướng tới là gốc tọa độ $\mathbf{x} = \mathbf{0}$. Trên một tầm thời gian hữu hạn gồm $H$ bước, ta cực tiểu hóa tổng chi phí bậc hai

<!--en:8e23e83b-->
trong đó $\mathbf{Q} \succeq \mathbf{0}$ và $\mathbf{Q}_H \succeq \mathbf{0}$ là các ma trận chi phí trạng thái đối xứng nửa xác định dương kích thước $d \times d$, còn $\mathbf{R} \succ \mathbf{0}$ là ma trận chi phí điều khiển đối xứng xác định dương kích thước $m \times m$. Điều kiện $\mathbf{R} \succ \mathbf{0}$ bảo đảm mọi nỗ lực điều khiển lớn đều phải chịu mức phạt dương, nhờ đó bài toán cực tiểu hóa một bước theo $\mathbf{u}_t$ luôn có nghiệm hữu hạn duy nhất.

<!--en:6f1c41ad-->
### Quy hoạch động liên tục chính xác và truy hồi Riccati

<!--en:be89e91c-->
Gọi $V_t(\mathbf{x})$ là *chi phí còn lại* (cost-to-go) tối ưu tính từ trạng thái $\mathbf{x}$ tại bước $t \in \{0, \ldots, H\}$. Ở bước cuối kỳ $t = H$, không còn thao tác điều khiển nào nữa nên $V_H(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_H \mathbf{x}$ với $\mathbf{P}_H = \mathbf{Q}_H$. Đi ngược từ $t+1$ về $t$, dạng tầm hữu hạn của phương trình tối ưu Bellman (:numref:`sec_valueiter`) khẳng định rằng

<!--en:1458829c-->
Giả sử theo quy nạp ngược rằng $V_{t+1}(\mathbf{x}') = {\mathbf{x}'}^\top \mathbf{P}_{t+1} \mathbf{x}'$ ứng với một ma trận đối xứng nửa xác định dương $\mathbf{P}_{t+1} \succeq \mathbf{0}$. Thế $\mathbf{x}' = \mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}$ vào biểu thức trong ngoặc sẽ khai triển hàm giá trị hành động $Q_t(\mathbf{x}, \mathbf{u})$ thành một dạng toàn phương lồi chặt theo $\mathbf{u}$:

<!--en:b406a119-->
Cho gradient theo biến $\mathbf{u}$ bằng không,

<!--en:36c6c7ef-->
ta thu được tín hiệu điều khiển tối ưu duy nhất dưới dạng nghiệm đóng:

<!--en:92801560-->
Thế ngược $\mathbf{u} = -\mathbf{K}_t \mathbf{x}$ trở lại vào $Q_t(\mathbf{x}, \mathbf{u})$ xác nhận rằng $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$ vẫn giữ nguyên dạng toàn phương thuần túy, trong đó $\mathbf{P}_t$ tuân theo *truy hồi Riccati thời gian rời rạc* tính ngược:

<!--en:bad37c53-->
Phép truy hồi này chỉ cần chạy ngược đúng một lần xuất phát từ $\mathbf{P}_H = \mathbf{Q}_H$ mà không cần biết trạng thái cụ thể nào. Nhờ vậy khâu vận hành hệ thống cực kỳ nhẹ nhàng: tại mỗi bước, bộ điều khiển chỉ việc đo $\mathbf{x}_t$ rồi nhân với ma trận hệ số phản hồi đã lưu sẵn như minh họa ở :numref:`fig_rl_lqr_loop`.

<!--en:5e9dfeb3-->
![LQR trong vòng kín. Bộ điều khiển nhân trạng thái đo được $\mathbf{x}_t$ với hệ số phản hồi $-\mathbf{K}_t$, hệ thống (gọi là *đối tượng điều khiển* trong thuật ngữ điều khiển học) đáp ứng bằng trạng thái kế tiếp, rồi trạng thái đó lại tiếp tục được đo ở bước sau. Toàn bộ các ma trận hệ số phản hồi đều được tính sẵn bằng truy hồi Riccati ngược trước khi vòng lặp bắt đầu.](../img/mdl-rl-lqr-loop.svg)

<!--en:f92e6997-->
Ba tính chất của :eqref:`eq_lqr_gain` và :eqref:`eq_riccati_recursion` đặc biệt đáng nhấn mạnh:

<!--en:b3867507-->
1. **Không vướng lời nguyền số chiều:** Mỗi bước cập nhật ngược Bellman thay thế bài toán cực tiểu hóa trên không gian hành động vô hạn $\mathbb{R}^m$ và toàn bộ không gian trạng thái $\mathbb{R}^d$ bằng các phép toán ma trận chi phí $O(d^3 + m^3)$ trên $\mathbf{P}_{t+1}$.

<!--en:984fbcb8-->
2. **Hệ số phản hồi tuyến tính:** Chính sách tối ưu $\pi_t^*(\mathbf{x}) = -\mathbf{K}_t \mathbf{x}$ là hàm tuyến tính theo trạng thái, và ma trận hệ số phản hồi $\mathbf{K}_t \in \mathbb{R}^{m \times d}$ chỉ phụ thuộc vào $(\mathbf{A}, \mathbf{B}, \mathbf{Q}, \mathbf{R})$ chứ hoàn toàn độc lập với trạng thái xuất phát $\mathbf{x}_0$.

<!--en:f5827be8-->
3. **Tính tương đương chắc chắn (certainty equivalence):** Ngay cả khi phép chuyển tiếp chịu thêm nhiễu độc lập trung bình không $\mathbf{w}_t$ có hiệp phương sai $\boldsymbol{\Sigma}$ ($\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$), số hạng chéo $\mathbb{E}[\mathbf{w}_t^\top \mathbf{P}_{t+1}(\mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t)]$ cũng tự triệt tiêu, chỉ cộng thêm hằng số $\textrm{tr}(\mathbf{P}_{t+1}\boldsymbol{\Sigma})$ vào hàm giá trị trong khi giữ nguyên không đổi ma trận phản hồi tối ưu $\mathbf{K}_t$ (bài tập :exref:`ex_optimal-control-certainty-equivalence`).

<!--en:02354bfa-->
Khi tầm thời gian $H \to \infty$ (dưới các điều kiện điều khiển được và quan sát được tiêu chuẩn), $\mathbf{P}_t$ hội tụ về nghiệm dừng $\mathbf{P}_\infty$ của *phương trình Riccati đại số rời rạc* (Discrete Algebraic Riccati Equation – DARE), và bộ điều khiển bất biến theo thời gian $\mathbf{u}_t = -\mathbf{K}_\infty \mathbf{x}_t$ làm ổn định hóa động lực vòng kín $\mathbf{x}_{t+1} = (\mathbf{A} - \mathbf{B}\mathbf{K}_\infty)\mathbf{x}_t$ sao cho mọi trị riêng của $\mathbf{A} - \mathbf{B}\mathbf{K}_\infty$ đều nằm hẳn bên trong đường tròn đơn vị, tức $\rho(\mathbf{A} - \mathbf{B}\mathbf{K}_\infty) < 1$.

<!--en:b52bbe6e-->
### Bộ tích phân kép

<!--en:48209fb7-->
Ta kiểm nghiệm hàm `riccati_lqr` trên bài toán chiếc xe từ ví dụ mở rộng trạng thái của :numref:`sec_mdp`: một chất điểm khối lượng đơn vị chuyển động dọc theo đường thẳng với trạng thái $\mathbf{x}_t = (p_t, v_t)^\top$ (vị trí và vận tốc), tín hiệu điều khiển $u_t$ (gia tốc) và bước thời gian $\Delta t = 0.1$. Theo định luật Newton, $p_{t+1} = p_t + v_t \Delta t + \frac{1}{2} u_t \Delta t^2$ và $v_{t+1} = v_t + u_t \Delta t$. Ta phạt độ lệch vị trí và vận tốc bằng $\mathbf{Q} = \textrm{diag}(1.0, 0.1)$ rồi quét trọng số nỗ lực điều khiển $r_u \in \{0.01, 0.10, 1.00\}$ trong $\mathbf{R} = [r_u]$:

<!--en:593574f7-->
Ta cũng có thể vẽ các quỹ đạo vị trí vòng kín $p_t$ xuất phát từ $\mathbf{x}_0 = (1, 0)^\top$ ứng với ba mức phạt nỗ lực điều khiển:

<!--en:deb10f65-->
Hãy quan sát hai thành phần trong luật phản hồi dừng $u_t^* = -k_p p_t - k_v v_t$: quy hoạch động đã tự động suy ra một bộ điều khiển *tỷ lệ–vi phân* (proportional-derivative – PD), tạo lực đẩy ngược lại sai số vị trí $p_t$ với hệ số $k_p$ và giảm chấn vận tốc $v_t$ với hệ số $k_v$. Khi nỗ lực điều khiển rẻ ($R = 0.01$), LQR chọn các hệ số phản hồi mạnh mẽ $\mathbf{K}_\infty = [7.613, 4.585]$ giúp co chuẩn trạng thái theo tốc độ $\rho(\mathbf{A} - \mathbf{B}\mathbf{K}_\infty) = 0.761$ mỗi bước; khi nỗ lực điều khiển đắt đỏ ($R = 1.00$), nó dùng gia tốc êm dịu $\mathbf{K}_\infty = [0.930, 1.395]$ với tốc độ co $\rho = 0.930$ và chi phí tích lũy cao hơn $V_0(\mathbf{x}_0) = \mathbf{x}_0^\top \mathbf{P}_\infty \mathbf{x}_0$ ($P_{00} = 15.00$ so với $6.02$).

<!--en:38ae19ce-->
## Tuyến tính hóa hệ phi tuyến quanh điểm cân bằng

<!--en:d141faa3-->
### Tuyến tính hóa giải tích môi trường `Pendulum-v1`

<!--en:5ba48bcf-->
Giờ ta xét một bài toán chuẩn vật lý sẽ đồng hành xuyên suốt phần còn lại của chương này và cả :numref:`chap_deep_rl`: con lắc ngược (`Pendulum-v1`). Một thanh cứng có khối lượng $m = 1$ và chiều dài $l = 1$ gắn khớp quay ở một đầu dưới trọng trường $g = 10$ và được dẫn động bởi mômen xoắn động cơ bị chặn $u_t \in [-2, 2]$. Trạng thái liên tục của nó là $\mathbf{x}_t = (\vartheta_t, \dot\vartheta_t)^\top$, trong đó $\vartheta_t$ là góc lệch tính từ phương thẳng đứng hướng lên trên ($\vartheta = 0$ là thẳng đứng hướng lên, $\vartheta = \pi$ là buông thõng thẳng xuống dưới) và $\dot\vartheta_t \in [-8, 8]$ là vận tốc góc. Vì mômen trọng lực cực đại ở phương nằm ngang ($\vartheta = \pi/2$) bằng $mgl/2 = 5 > 2$, động cơ thuộc loại *thiếu cơ cấu chấp hành* (underactuated): nó không đủ sức nâng thẳng thanh cứng từ đáy lên đỉnh chỉ bằng một cú đẩy duy nhất. Qua một bước mô phỏng $\Delta t = 0.05\text{ s}$, phép chuyển tiếp Euler nửa ẩn $\mathbf{x}_{t+1} = f(\mathbf{x}_t, u_t)$ có dạng

<!--en:4ad09bd2-->
với vận tốc góc bị kẹp trong đoạn $[-8, 8]$. Mỗi bước phát sinh chi phí bậc hai $c(\vartheta_t, \dot\vartheta_t, u_t) = \vartheta_t^2 + 0.1\,\dot\vartheta_t^2 + 0.001\,u_t^2$ (với góc $\vartheta_t$ được cuộn về đoạn $[-\pi, \pi]$, tương ứng với $\mathbf{Q} = \textrm{diag}(1.0, 0.1)$ và $\mathbf{R} = [[0.001]]$), hay nói cách khác là phát ra phần thưởng $r_t = -c(\vartheta_t, \dot\vartheta_t, u_t)$. Các lượt chuẩn chạy trong $200$ bước ($10\text{ s}$): con lắc thả trôi không điều khiển đạt điểm khoảng từ $-1{,}200$ đến $-1{,}500$, trong khi một bộ điều khiển biết vung thanh lên và giữ thăng bằng thẳng đứng đạt trung bình khoảng $-200$ trở lên tính trên các trạng thái xuất phát ngẫu nhiên của bài toán chuẩn. Tại đây ta lập kế hoạch trực tiếp dựa trên hệ phương trình chuyển động đã biết :eqref:`eq_pendulum_discrete`; :numref:`sec_deeprl`, :numref:`sec_sac` và :numref:`sec_model_based` sẽ quay lại chính bài toán chuẩn con lắc này khi tác nhân buộc phải hành động hoặc tự học mô hình động lực mà không hề biết trước quy luật vật lý.

<!--en:8552cd51-->
Tư thế thẳng đứng $\mathbf{x}^* = (0, 0)^\top$ cùng mômen xoắn bằng không $u^* = 0$ là một điểm bất động thỏa mãn $f(\mathbf{x}^*, u^*) = \mathbf{x}^*$. Ở lân cận bất kỳ cặp tham chiếu $(\bar{\mathbf{x}}, \bar{u})$ nào, khai triển Taylor bậc nhất xấp xỉ phép chuyển tiếp phi tuyến bằng một mô hình tuyến tính cục bộ theo các độ lệch $\delta\mathbf{x}_t = \mathbf{x}_t - \bar{\mathbf{x}}$ và $\delta u_t = u_t - \bar{u}$:

<!--en:87d91525-->
Lấy đạo hàm của :eqref:`eq_pendulum_discrete` theo $(\vartheta_t, \dot\vartheta_t)$ và $u_t$ cho ra $\partial\dot\vartheta_{t+1}/\partial\vartheta_t = \frac{3g}{2l}\cos(\vartheta_t)\Delta t$ và $\partial\dot\vartheta_{t+1}/\partial u_t = \frac{3}{ml^2}\Delta t$:

<!--en:6ff9e26c-->
Ngay tại điểm bất động thẳng đứng, ma trận Jacobi vòng hở $\mathbf{A}$ có một trị riêng mất ổn định $\lambda_1 = 1.2133 > 1$: bất kỳ độ nghiêng nhỏ nào cũng phình to theo hàm mũ hơn $21\%$ sau mỗi bước thời gian như đã thấy trên chân dung pha của :numref:`sec_mdl-odes-solvers`. Giải truy hồi Riccati với hai ma trận chi phí $\mathbf{Q} = \textrm{diag}(1, 0.1)$ và $\mathbf{R} = [[0.001]]$ của `Pendulum-v1` thu được hệ số phản hồi $\mathbf{K}_\infty = [19.693, 5.263]$, kéo cả hai trị riêng vòng kín vào nằm hẳn bên trong đường tròn đơn vị ($\lambda_1 = 0.8537, \lambda_2 = 0.2467$).

<!--en:929b3736-->
### Bão hòa mômen xoắn và miền hút

<!--en:bf42e44a-->
Bộ điều khiển tuyến tính này có thể đón bắt và giữ được con lắc ở độ lệch cách đỉnh tối đa bao xa khi mômen xoắn động cơ bị kẹp trong $[-2, 2]$? Mômen trọng lực kéo con lắc đổ xuống bằng $\frac{1}{2}mgl\sin\vartheta = 5\sin\vartheta$, trong khi động cơ chỉ cung cấp tối đa $|u| = 2$. Một khi $|\vartheta| > \arcsin(2/5) \approx 0.412\text{ rad}$ ($23.6^\circ$), trọng lực đã vượt quá sức giữ tĩnh cực đại của động cơ. Ta thử nghiệm chính sách LQR có kẹp ngưỡng $u_t = \textrm{clip}(-\mathbf{K}_\infty \mathbf{x}_t, -2, 2)$ trên con lắc phi tuyến đầy đủ xuất phát từ trạng thái đứng yên ở năm góc ban đầu $\vartheta_0$:

<!--en:e0b29754-->
Bên trong ngưỡng giữ tĩnh ($\vartheta_0 = 0.20$ và $0.40\text{ rad}$), bộ điều khiển LQR tuyến tính đưa thẳng con lắc về vị trí thẳng đứng ($\vartheta_{200} = 0.000$) với chi phí xấp xỉ bằng không (lợi tức $-0.32$ và $-2.97$). Ngay bên ngoài ngưỡng đó ($\vartheta_0 = 0.50\text{ rad}$), dù phát hết công suất âm $u = -2$ động cơ vẫn không hãm nổi đà rơi, khiến thanh cứng vẫn còn đung đưa qua đáy sau 200 bước (lợi tức $-770.94$). Vượt ra ngoài ngưỡng này, kết cục không còn đơn điệu theo $\vartheta_0$ nữa. Xuất phát từ $0.60\text{ rad}$ thanh cứng cũng rơi xuống y như vậy, nhưng sau vài nhịp đung đưa nó tình cờ trồi lên đủ chậm để bộ điều khiển bị kẹp ngưỡng đón bắt được (lợi tức $-546.37$). Đó là ăn may chứ không phải điều khiển chủ động. Xuất phát từ đáy dưới ($\vartheta_0 = \pi$), bộ điều khiển tuyến tính nhận lợi tức $-1471.86$ và không bao giờ chạm tới đỉnh. Vì động cơ thiếu cơ cấu chấp hành ($u_{\max} = 2 < 5$), muốn vung con lắc từ $\vartheta_0 = \pi$ lên đỉnh bắt buộc phải thực hiện *bơm năng lượng* (energy pumping): đẩy theo một chiều, đảo chiều mômen xoắn khi con lắc vung ngược qua đáy để tích lũy dần động năng và thế năng, rồi chỉ chuyển sang chế độ giữ ổn định thẳng đứng một khi thanh cứng đã leo lọt vào miền đón bắt ở đỉnh.

<!--en:6782f321-->
## Tối ưu hóa quỹ đạo phi tuyến bằng LQR lặp

<!--en:eaf66320-->
### Tuyến tính hóa dọc theo một quỹ đạo

<!--en:7af0af04-->
Một phép tuyến tính hóa đơn lẻ tại $(\mathbf{0}, 0)$ không hề hay biết gì về độ cong phi tuyến của hàm sin$(\vartheta)$ dọc theo hành trình vung lên từ $\vartheta_0 = \pi$. Thay vào đó, *điều chỉnh tuyến tính–bậc hai lặp* (Iterative Linear-Quadratic Regulation – iLQR) :cite:`Li.Todorov.2004`, một biến thể Gauss–Newton của quy hoạch động vi phân :cite:`Mayne.1966`, thực hiện tuyến tính hóa xung quanh toàn bộ một quỹ đạo danh định.

<!--en:38d13582-->
Để áp đặt giới hạn mômen xoắn $u_t \in [-2, 2]$ một cách trơn tru mà không tạo điểm gãy khúc do kẹp cứng, ta tham số hóa $u_t = 2\tanh(v_t)$ thông qua biến điều khiển không ràng buộc $v_t \in \mathbb{R}$. Cho trước bất kỳ dãy điều khiển danh định $\bar{v}_{0:H-1}$ nào cùng quỹ đạo chạy tiến $\bar{\mathbf{x}}_{0:H}$ của nó dưới động lực phi tuyến thực $\mathbf{x}_{t+1} = f(\mathbf{x}_t, v_t)$ (bỏ qua phép kẹp vận tốc vốn không bao giờ chạm tới trong quá trình vung lên dưới đây), mỗi vòng lặp của iLQR thực hiện hai lượt tính toán:

<!--en:afcc99c6-->
1. **Lượt truy hồi Riccati ngược dọc theo $(\bar{\mathbf{x}}_{0:H}, \bar{v}_{0:H-1})$:** Tại mỗi bước $t = H-1, \ldots, 0$, tính các ma trận Jacobi cục bộ $\mathbf{A}_t = \frac{\partial f}{\partial \mathbf{x}}(\bar{\mathbf{x}}_t, \bar{v}_t)$ và $\mathbf{B}_t = \frac{\partial f}{\partial v}(\bar{\mathbf{x}}_t, \bar{v}_t)$, rồi lập xấp xỉ Taylor bậc hai cho nhiễu giá trị hành động $\delta Q_t(\delta\mathbf{x}_t, \delta v_t)$ từ các gradient chi phí từng bước $(\boldsymbol{\ell}_{\mathbf{x},t}, \ell_{v,t})$, các ma trận Hesse $(\mathbf{L}_{\mathbf{x}\mathbf{x},t}, \ell_{vv,t})$, cùng gradient hàm giá trị $\mathbf{v}_{\mathbf{x},t+1}$ và ma trận Hesse $\mathbf{V}_{\mathbf{x}\mathbf{x},t+1}$ của bước kế tiếp:

   $$
   \begin{aligned}
   \mathbf{q}_{\mathbf{x},t} &= \boldsymbol{\ell}_{\mathbf{x},t} + \mathbf{A}_t^\top \mathbf{v}_{\mathbf{x},t+1}, \qquad q_{v,t} = \ell_{v,t} + \mathbf{B}_t^\top \mathbf{v}_{\mathbf{x},t+1}, \\
   \mathbf{Q}_{\mathbf{x}\mathbf{x},t} &= \mathbf{L}_{\mathbf{x}\mathbf{x},t} + \mathbf{A}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{A}_t, \qquad \mathbf{q}_{v\mathbf{x},t} = \mathbf{B}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{A}_t, \\
   q_{vv,t} &= \ell_{vv,t} + \mu + \mathbf{B}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{B}_t,
   \end{aligned}
   $$

   trong đó $\mu > 0$ là số hạng giảm chấn Levenberg–Marquardt. Cực tiểu hóa theo $\delta v_t$ cho ra bước tiến truyền thẳng vòng hở $k_t = -q_{v,t}/q_{vv,t}$ cùng hệ số phản hồi tuyến tính cục bộ $\mathbf{K}_t = -\mathbf{q}_{v\mathbf{x},t}/q_{vv,t}$.

<!--en:361fe6f1-->
2. **Lượt chạy tiến kết hợp tìm kiếm trên tia quay lui:** Vì mô hình tuyến tính chỉ chính xác ở lân cận $(\bar{\mathbf{x}}_t, \bar{v}_t)$, ta chạy mô phỏng *động lực phi tuyến thực* với cỡ bước $\alpha \in \{1, 1/2, 1/4, \ldots\}$,

   $$
   \begin{aligned}
   v_t^{\textrm{new}} &= \bar{v}_t + \alpha\, k_t + \mathbf{K}_t(\mathbf{x}_t^{\textrm{new}} - \bar{\mathbf{x}}_t), \\
   \mathbf{x}_{t+1}^{\textrm{new}} &= f(\mathbf{x}_t^{\textrm{new}}, v_t^{\textrm{new}}),
   \end{aligned}
   $$
   :eqlabel:`eq_ilqr_forward`

   và chấp nhận giá trị $\alpha$ đầu tiên làm giảm tổng chi phí quỹ đạo phi tuyến thực.

<!--en:d6d8b592-->
Một chi tiết thiết kế trong hàm chi phí quỹ đạo rất đáng lưu tâm. Muốn bơm năng lượng xuất phát từ $\vartheta_0 = \pi$, trước hết con lắc phải lấy đà vung sang phía đối diện tới $\vartheta > \pi$ rồi mới quật ngược trở về $\vartheta = 0$. Nếu ta đặt mức phạt bậc hai $\vartheta_t^2$ quá nặng ngay từ những bước đầu $t$, một phương pháp gradient cục bộ sẽ từ chối vung ra xa góc $0$ bởi $\vartheta_t^2$ tăng lên trong pha lấy đà ngược. Việc đặt trọng số chi phí trạng thái thật nhẹ trong pha lấy đà ($q_{\textrm{run}} = 0.02$ với $t < H - 20$) và thật nặng trong cửa sổ đón bắt cuối kỳ ($q_T = 100$ với $t \geq H - 20$) cho phép iLQR tận dụng những bước đầu để bơm năng lượng và dùng những bước cuối để khóa chặt thanh cứng tại $(\vartheta, \dot\vartheta) = (0, 0)$:

<!--en:6c2fa944-->
Hãy quan sát quỹ đạo mà iLQR tự khám phá được sau 35 vòng lặp xuất phát từ vị trí đáy $(\pi, 0)$:

<!--en:eae7aee9-->
- **Từ bước 0 đến bước 10 (lấy đà ngược ban đầu):** Bộ điều khiển đẩy sang trái ($u_0 = -1.782$) đưa góc tới $\vartheta_{10} = 2.652\text{ rad}$.

<!--en:cfc48410-->
- **Từ bước 10 đến bước 30 (bơm năng lượng):** Nó đảo chiều mômen xoắn ($u_{10} = +0.965 \to u_{20} = +1.681$), lùa con lắc vung xuyên qua đáy lên tới $\vartheta_{30} = 4.038\text{ rad}$ ở sườn bên kia để tích trữ thế năng trọng trường.

<!--en:dc509d95-->
- **Từ bước 30 đến bước 60 (quật lên và đón bắt):** Nó lại đảo chiều mômen xoắn lần nữa ($u_{30} = -1.807 \to u_{40} = -1.832$), lao qua đáy với tốc độ lên tới $5.7\text{ rad/s}$ và vẫn còn đạt $\dot\vartheta_{40} = -4.440\text{ rad/s}$ khi vượt qua phương ngang ($\vartheta_{40} = 1.567\text{ rad}$) tiến thẳng vào miền đón bắt thẳng đứng ($\vartheta_{50} = 0.375\text{ rad}$), rồi hãm phanh êm ái dừng hẳn trên đỉnh ($\vartheta_{60} = 0.0009\text{ rad}$, $\vartheta_{80} = 0.0001\text{ rad}$, $u_{80} = 0.000$).

<!--en:7e6e2474-->
Bản kế hoạch trên là một nghiệm tối ưu cục bộ và ta không nên lầm tưởng đó là cách vung lên tốt nhất toàn cục. Mỗi vòng lặp iLQR chỉ cải thiện dựa trên quỹ đạo được giao, nên kết quả phụ thuộc vào dãy điều khiển khởi tạo ban đầu. Hàm `ilqr_swingup` khởi đầu bằng một cú hích nhỏ trong 15 bước đầu tiên ($\bar{v}_t = 0.2$) rồi thả không ở các bước sau cùng hệ số giảm chấn $\mu$ cố định. Cú hích ban đầu ấy rất quan trọng: nếu xuất phát từ $\bar{v} = 0$, cũng 35 vòng lặp đó sẽ không đưa được thanh cứng lên dừng yên ở đỉnh. Sự phụ thuộc vào phán đoán khởi tạo sẽ còn quay trở lại ngay dưới đây, nơi nó quyết định liệu bộ điều khiển có gượng dậy nổi sau một cú va đập mạnh hay không.

<!--en:64648dcc-->
## Điều khiển dự báo mô hình tầm trượt

<!--en:0701b5a3-->
### Kế hoạch vòng hở, ống phản hồi cục bộ và lập kế hoạch lại trực tuyến

<!--en:a4d41115-->
Một quỹ đạo tối ưu $(\bar{\mathbf{x}}_{0:H}, \bar{u}_{0:H-1})$ tự nó chưa phải là một bộ điều khiển bền vững trước nhiễu. Ta có thể thi hành bản kế hoạch theo ba cách:

<!--en:474eb915-->
1. **Thi hành vòng hở (open-loop):** Cứ áp dụng dãy điều khiển đã tính sẵn $\bar{u}_t$ mà không đoái hoài tới trạng thái thực tế $\mathbf{x}_t$. Vì tư thế thẳng đứng là điểm yên ngựa mất ổn định, chỉ một nhiễu nhỏ hoặc sai số trôi số học cũng đủ đẩy quỹ đạo chệch hẳn khỏi lộ trình.

<!--en:2f4c7d72-->
2. **Bám quỹ đạo bằng LQR biến thiên theo thời gian (TV-LQR):** Sử dụng các ma trận phản hồi cục bộ $\mathbf{K}_t$ đã tính ở lượt truy hồi ngược cuối cùng của iLQR, phát lệnh $v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$. Cách này bao quanh quỹ đạo danh định một ống phản hồi tuyến tính cục bộ mà không tốn chi phí lập kế hoạch trực tuyến, nhưng sẽ thất bại nếu một cú va đập mạnh hất $\mathbf{x}_t$ văng ra ngoài ống vào vùng đòi hỏi phải bơm năng lượng vung lên lại từ đầu.

<!--en:2f5b9dfe-->
3. **Điều khiển dự báo mô hình tầm trượt (receding-horizon MPC):** Tại mỗi bước thời gian $t$, quan sát trạng thái thực $\mathbf{x}_t$, giải lại bài toán điều khiển tầm hữu hạn trên một cửa sổ nhìn trước bắt đầu từ $\mathbf{x}_t$ (được khởi động nóng bằng cách dịch kế hoạch của bước liền trước lên một bước), *chỉ áp dụng duy nhất tín hiệu điều khiển đầu tiên* $u_{t|t}^*$, rồi lặp lại quy trình tại bước $t+1$ :cite:`Rawlings.Mayne.Diehl.2017`.

<!--en:1b060e36-->
Hàm `mpc_action` của ta giải quyết dứt điểm hai chi tiết kỹ thuật của phương án thứ ba. Chi tiết thứ nhất là độ dài cửa sổ nhìn trước. Kế hoạch sau khi dịch thời gian ngắn hơn kế hoạch liền trước một bước, nên cửa sổ bắt đầu ở mức 80 bước của kế hoạch danh định và co ngắn dần theo. Ngay khi chỉ còn lại `H_min` $= 25$ bước, kế hoạch được đệm thêm các số không ở cuối và cửa sổ trượt đi với độ dài cố định đó. Chi tiết thứ hai là cách xử lý khi khởi động nóng thất bại. Vì iLQR là phương pháp tối ưu cục bộ, kế hoạch khởi động nóng luôn bám quanh quỹ đạo cũ ngay cả khi quỹ đạo đó không còn đưa được con lắc lên tới đỉnh nữa. Nếu kế hoạch sau khi tối ưu lại kết thúc ở vị trí lệch quá $0.2\text{ rad}$ so với phương thẳng đứng, `mpc_action` lập tức hủy bỏ nó và lập mới một kế hoạch vung lên trên tầm `H_mpc` $= 60$ bước ($3\text{ s}$), bắt đầu từ cú hích khởi tạo mặc định của `ilqr_swingup`.

<!--en:64104767-->
Ta so sánh cả ba bộ điều khiển trên $T = 120$ bước xuất phát từ $\mathbf{x}_0 = (\pi, 0)$ khi một xung kích vận tốc góc từ bên ngoài $\Delta\dot\vartheta \in \{0.0, +0.5, +2.2\}\text{ rad/s}$ giáng vào con lắc tại bước $t = 45$, đúng lúc thanh cứng vừa leo qua phương ngang hướng vào miền đón bắt thẳng đứng:

<!--en:a744764b-->
:numref:`fig_rl_optimal_control` đặt ba chặng phát triển của mục này cạnh nhau: các đường đồng mức giá trị LQR cục bộ cùng ranh giới bão hòa mômen xoắn quanh điểm cân bằng thẳng đứng, quỹ đạo bơm năng lượng của iLQR trên mặt phẳng pha $(\vartheta, \dot\vartheta)$, và các quỹ đạo kháng nhiễu dưới xung kích mạnh $\Delta\dot\vartheta = +2.2\text{ rad/s}$ tại $t = 45$.

<!--en:f1f9ce22-->
![Điều khiển tối ưu từ LQR cục bộ đến MPC tầm trượt. (a) Các đường đồng mức chi phí còn lại $V_\infty(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_\infty\mathbf{x}$ của LQR thẳng đứng và ranh giới giữ tĩnh $|\vartheta| \leq \arcsin(2/5) \approx 0.412\text{ rad}$ (đường chấm): xuất phát từ $\vartheta_0 = 0.40\text{ rad}$ hội tụ về gốc tọa độ (màu lam), trong khi $\vartheta_0 = 0.50\text{ rad}$ làm bão hòa mômen động cơ $|u| \leq 2$ và rơi tuột đi (nét đứt màu cam). (b) Quỹ đạo vung lên 80 bước của iLQR trên mặt phẳng pha $(\vartheta, \dot\vartheta)$, bơm năng lượng từ $(\pi, 0)$ lên tới $\vartheta_{30} = 4.04\text{ rad}$ trước khi quật qua đáy về điểm cân bằng thẳng đứng $(0, 0)$. (c) Góc cuộn $\vartheta_t$ khi xung kích $\Delta\dot\vartheta = +2.2\text{ rad/s}$ giáng vào tại $t = 45$ ($2.25\text{ s}$, đường chấm thẳng đứng): vòng hở và TV-LQR đều thất bại, trong khi MPC tầm trượt lập kế hoạch vung lên mới và đưa con lắc quay về $\vartheta = 0$.](../img/mdl-rl-optimal-control.svg)

<!--en:c494df1b-->
Ba mức nhiễu trên bài toán chuẩn con lắc phân tách rạch ròi năng lực của ba bộ điều khiển:

<!--en:827bdd9c-->
- **Không có nhiễu ($\Delta\dot\vartheta = 0.0$):** Cả ba đều vung được con lắc lên đỉnh, thu về lợi tức nằm trong khoảng từ $-332$ đến $-334$ qua 120 bước. Các con số này thấp hơn mức $-200$ thường trích dẫn của bài toán chuẩn vì hai lý do: ta xuất phát cố định từ đáy – trạng thái bất lợi nhất – trong khi bài toán chuẩn lấy trung bình trên các điểm xuất phát ngẫu nhiên; đồng thời iLQR cực tiểu hóa hàm chi phí quỹ đạo riêng có trọng số trạng thái nhẹ trong pha lấy đà chứ không tối ưu trực tiếp hàm thưởng dùng để chấm lợi tức của con lắc. Trong 40 bước cuối sau thời điểm $t=80$, điều khiển vòng hở bắt đầu trôi dần tới $\vartheta_{120} = +0.075\text{ rad}$ tại điểm yên ngựa mất ổn định, trong khi TV-LQR và MPC giữ chặt $\vartheta_{120} = 0.000\text{ rad}$.

<!--en:bf667b07-->
- **Nhiễu vừa phải ($\Delta\dot\vartheta = +0.5\text{ rad/s}$):** Thi hành vòng hở bị hất lệch khỏi lịch mômen tính sẵn, rơi ngược trở xuống và kết thúc ở $\vartheta_{120} = -2.939\text{ rad}$ (lợi tức $-502.3$). Cả TV-LQR ($\vartheta_{120} = -0.001\text{ rad}$, lợi tức $-333.9$) lẫn MPC ($\vartheta_{120} = +0.000\text{ rad}$, lợi tức $-331.7$) đều hấp thụ gọn cú hích và khóa chặt thanh cứng ở tư thế thẳng đứng.

<!--en:9ba62eeb-->
- **Nhiễu mạnh ($\Delta\dot\vartheta = +2.2\text{ rad/s}$):** Cú va đập chặn đứng đà leo lên và hất con lắc rơi ngược về đáy. Luật phản hồi tuyến tính quanh quỹ đạo danh định cũ của TV-LQR bị bão hòa mômen xoắn và thất bại ($\vartheta_{120} = +1.959\text{ rad}$, lợi tức $-797.9$), bởi muốn gượng dậy lúc này cần một nhịp bơm năng lượng vung lên mới hoàn toàn không hề tồn tại trong lân cận tuyến tính của quỹ đạo cũ. MPC khôi phục thành công con lắc về điểm cân bằng thẳng đứng ($\vartheta_{120} = 0.000\text{ rad}$, lợi tức $-558.2$) chính nhờ quy tắc tái khởi tạo hạt giống: ngay tại bước bị va đập, kế hoạch khởi động nóng hụt mất đỉnh nên `mpc_action` lập tức vạch ra một kế hoạch vung lên mới tinh từ trạng thái sau va chạm rồi bám theo đó. Nếu chỉ lập kế hoạch lại đơn thuần từ khởi động nóng thì bộ điều khiển cũng không thể phục hồi vì kế hoạch khởi động nóng vẫn bị kẹt gần quỹ đạo cũ.

<!--en:d06401f6-->
### Từ điều khiển cổ điển đến học tăng cường

<!--en:ef0d2db7-->
:numref:`tab_control_vs_rl` tóm lược bảng từ điển đối chiếu giữa điều khiển tối ưu cổ điển và học tăng cường, đồng thời chỉ ra cách các mục kế tiếp của chương này cùng :numref:`chap_deep_rl` lần lượt nới lỏng từng giả định của LQR và iLQR:

<!--en:de521a8c-->
:Nhịp cầu nối giữa điều khiển tối ưu cổ điển và học tăng cường.

<!--en:b095358b-->
| Khái niệm | Điều khiển tối ưu cổ điển | Học tăng cường |

<!--en:feae8bf9-->
| Biến số | trạng thái $\mathbf{x}_t \in \mathbb{R}^d$, điều khiển $\mathbf{u}_t \in \mathbb{R}^m$ | trạng thái $s_t \in \mathcal{S}$, hành động $a_t \in \mathcal{A}$ |

<!--en:a470ed08-->
| Hàm mục tiêu | cực tiểu hóa chi phí tích lũy $\sum_t c(\mathbf{x}_t, \mathbf{u}_t)$ | cực đại hóa lợi tức chiết khấu kỳ vọng $\mathbb{E}[\sum_t \gamma^t r(s_t, a_t)]$ |

<!--en:97fdce49-->
| Hàm giá trị | chi phí còn lại $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$ (LQR) | giá trị trạng thái $V^\pi(s)$ hoặc giá trị hành động $Q^\pi(s, a)$ |

<!--en:23e91ca9-->
| Cập nhật ngược Bellman | truy hồi Riccati :eqref:`eq_riccati_recursion` | toán tử kỳ vọng / tối ưu Bellman (:numref:`sec_valueiter`) |

<!--en:34993305-->
| Đã biết vật lý phi tuyến $f$ | tối ưu hóa quỹ đạo dựa trên gradient (iLQR / DDP) + MPC | tìm kiếm cây hoặc MPC dựa trên lấy mẫu (:numref:`sec_model_based`) |

<!--en:555994e6-->
| Chưa biết động lực, học $\hat{f}_\phi$ | nhận dạng hệ thống + MPC tương đương chắc chắn | học tăng cường dựa trên mô hình với bắn ngẫu nhiên / CEM (:numref:`sec_model_based`) |

<!--en:a912dbc4-->
| Chưa biết động lực, không mô hình | điều khiển thích nghi không dùng mô hình | gradient chính sách (:numref:`sec_policygradient`, :numref:`sec_deeprl`), PPO (:numref:`sec_ppo`), DQN (:numref:`sec_dqn`), SAC (:numref:`sec_sac`) |

<!--en:a9ae8950-->
Khi hàm động lực $f$ chưa biết và tác nhân buộc phải hành động trực tiếp mà không khớp mô hình chuyển tiếp, ta không thể tính được các ma trận Jacobi $\mathbf{A}_t = \partial f/\partial \mathbf{x}$ và $\mathbf{B}_t = \partial f/\partial \mathbf{u}$ mà lượt truy hồi Riccati ngược đòi hỏi. :numref:`sec_policygradient` sẽ chỉ ra cách một chính sách ngẫu nhiên $\pi_\theta(a \mid s)$ đi vòng qua các đạo hàm chưa biết đó bằng cách lấy đạo hàm trực tiếp trên loga xác suất của chính các hành động được nó lấy mẫu.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:74c7b621-->
Đối với động lực tuyến tính $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t$ cùng hàm chi phí bậc hai $\mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u}$, quy hoạch động ngược của Bellman có nghiệm đóng chính xác trên không gian liên tục: chi phí còn lại mang dạng toàn phương $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$ với $\mathbf{P}_t$ tuân theo truy hồi Riccati ngược, và chính sách tối ưu là bộ điều khiển phản hồi tuyến tính $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ (LQR). Tuyến tính hóa một hệ phi tuyến xung quanh điểm bất động mất ổn định thông qua các ma trận Jacobi giải tích giúp ổn định hóa các trạng thái nằm trong miền đón bắt bị giới hạn bởi công suất cơ cấu chấp hành, nhưng thất bại ở bên ngoài miền đó khi cần bơm năng lượng vung lên cho hệ thiếu cơ cấu chấp hành. LQR lặp (iLQR) liên tục tuyến tính hóa động lực và xấp xỉ bậc hai chi phí dọc theo một quỹ đạo danh định, tự khám phá các quỹ đạo bơm năng lượng đa pha thông qua các lượt truy hồi Riccati ngược kết hợp chạy tiến phi tuyến. Việc thi hành kế hoạch vòng hở dễ dàng sụp đổ trước nhiễu loạn, còn phản hồi LQR biến thiên theo thời gian quanh quỹ đạo cố định chỉ chịu được nhiễu nhỏ; điều khiển dự báo mô hình (MPC) tầm trượt giải lại bài toán tầm hữu hạn từ trạng thái hiện tại ở từng bước thời gian và phục hồi vững vàng ngay cả khi nhiễu lớn buộc phải kiến tạo một quỹ đạo mới hoàn toàn.

<!--en:2294243a-->
## Bài tập

<!--en:dc95d141-->
1. **Phần bù bình phương trong phép cập nhật Riccati.** Đặt $\mathbf{S}_{t+1} = \mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B}$ và $\mathbf{K}_t = \mathbf{S}_{t+1}^{-1}\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}$.
    1. Bằng cách khai triển tích số, hãy chứng minh rằng với mọi $\mathbf{x} \in \mathbb{R}^d$ và $\mathbf{u} \in \mathbb{R}^m$,

       $$Q_t(\mathbf{x}, \mathbf{u}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x} + (\mathbf{u} + \mathbf{K}_t\mathbf{x})^\top \mathbf{S}_{t+1}(\mathbf{u} + \mathbf{K}_t\mathbf{x}),$$

       trong đó $\mathbf{P}_t$ được cho bởi :eqref:`eq_riccati_recursion`.
    1. Hãy sử dụng giả thiết $\mathbf{R} \succ \mathbf{0}$ và $\mathbf{P}_{t+1} \succeq \mathbf{0}$ để kết luận rằng $\mathbf{S}_{t+1} \succ \mathbf{0}$, rằng $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}$ là điểm cực tiểu toàn cục duy nhất của $Q_t(\mathbf{x}, \mathbf{u})$, và rằng $\mathbf{P}_t \succeq \mathbf{0}$.
    1. Hãy kiểm chứng dạng ổn định hóa Joseph

       $$\mathbf{P}_t = \mathbf{Q} + \mathbf{K}_t^\top\mathbf{R}\mathbf{K}_t + (\mathbf{A} - \mathbf{B}\mathbf{K}_t)^\top\mathbf{P}_{t+1}(\mathbf{A} - \mathbf{B}\mathbf{K}_t),$$

       và giải thích vì sao mọi số hạng ở vế phải đều thể hiện hiển nhiên tính nửa xác định dương ngay cả khi thay $\mathbf{K}_t$ bằng một ma trận phản hồi $\mathbf{K}$ tùy ý.

<!--en:feed7733-->
1. **Tính tương đương chắc chắn dưới nhiễu cộng Gauss.** Giả sử động lực tuyến tính :eqref:`eq_lqr_dynamics` bị nhiễu bởi các vector nhiễu độc lập có kỳ vọng bằng không $\mathbf{w}_0, \ldots, \mathbf{w}_{H-1}$ và ma trận hiệp phương sai $\mathbb{E}[\mathbf{w}_t\mathbf{w}_t^\top] = \boldsymbol{\Sigma}$, sao cho $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$.
    1. Hãy chứng minh bằng quy nạp ngược rằng chi phí còn lại tối ưu có dạng $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x} + c_t$, trong đó $\mathbf{P}_t$ tuân theo đúng phương trình truy hồi Riccati tất định :eqref:`eq_riccati_recursion` và $c_t = \sum_{k=t+1}^{H} \textrm{tr}(\mathbf{P}_k \boldsymbol{\Sigma})$.
    1. Từ đó hãy kết luận rằng chính sách phản hồi tối ưu $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ không phụ thuộc vào hiệp phương sai nhiễu $\boldsymbol{\Sigma}$. Tính tương đương chắc chắn này đổ vỡ ở đâu nếu nhiễu là nhiễu nhân, tức $\mathbf{x}_{t+1} = (\mathbf{A} + \tilde{\mathbf{A}}_t)\mathbf{x}_t + (\mathbf{B} + \tilde{\mathbf{B}}_t)\mathbf{u}_t$?
   :exlabel:`ex_optimal-control-certainty-equivalence`

<!--en:36b5f72e-->
1. [code] **Tính điều khiển được và giới hạn tầm thời gian vô hạn.** Một hệ tuyến tính $(\mathbf{A}, \mathbf{B})$ có $d$ chiều trạng thái được gọi là *điều khiển được* nếu ma trận điều khiển được $\mathcal{C} = [\mathbf{B}, \mathbf{A}\mathbf{B}, \ldots, \mathbf{A}^{d-1}\mathbf{B}]$ có hạng hàng đầy đủ bằng $d$.
    1. Hãy chứng minh rằng xuất phát từ $\mathbf{x}_0 = \mathbf{0}$, trạng thái đạt tới sau $d$ bước bằng $\mathbf{x}_d = \mathcal{C}\,[\mathbf{u}_{d-1}^\top, \mathbf{u}_{d-2}^\top, \ldots, \mathbf{u}_0^\top]^\top$, do đó việc $\mathcal{C}$ có hạng hàng đầy đủ là điều kiện cần và đủ để đi tới mọi trạng thái đích trong $\mathbb{R}^d$ sau $d$ bước.
    1. Hãy tính $\textrm{rank}(\mathcal{C})$ và $\det(\mathcal{C})$ cho hệ bộ tích phân kép $(\mathbf{A}_{\textrm{di}}, \mathbf{B}_{\textrm{di}})$ cũng như cho hệ con lắc thẳng đứng đã tuyến tính hóa $(\mathbf{A}_p, \mathbf{B}_p)$.
    1. Hãy đặt $\mathbf{B}_{\textrm{un}} = [0, 0]^\top$ ở tọa độ thứ nhất của hệ mất ổn định tách rời $\mathbf{A} = \textrm{diag}(1.2, 0.8), \mathbf{B} = [0, 1]^\top$, rồi chạy `riccati_lqr` ứng với $H \in \{10, 50, 100\}$. Phần tử nào của $\mathbf{P}_0$ phân kỳ khi $H \to \infty$, và vì sao?

<!--en:62e380fc-->
1. [code] **Định hình năng lượng so với tối ưu hóa quỹ đạo.** Điều khiển phi tuyến cổ điển thường vung con lắc lên bằng cách điều khiển cơ năng toàn phần $E(\vartheta, \dot\vartheta) = \frac{1}{6}ml^2\dot\vartheta^2 + \frac{1}{2}mgl\cos\vartheta$, đại lượng đạt giá trị $E^* = \frac{1}{2}mgl = 5$ tại điểm cân bằng đứng yên thẳng đứng $(\vartheta=0, \dot\vartheta=0)$ và bằng $-5$ tại vị trí đáy $(\vartheta=\pi, \dot\vartheta=0)$ :cite:`Tedrake.2023`.
    1. Hãy chứng minh rằng dọc theo các quỹ đạo không ma sát thời gian liên tục ($\ddot\vartheta = \frac{3g}{2l}\sin\vartheta + \frac{3}{ml^2}u$), tốc độ biến thiên năng lượng theo thời gian là $\dot E = u\dot\vartheta$, nhờ đó việc phát mômen xoắn $u = -k_E (E - E^*)\dot\vartheta$ với $k_E > 0$ sẽ kéo $(E - E^*)^2$ giảm đơn điệu bất cứ khi nào $\dot\vartheta \neq 0$.
    1. Hãy lập trình một bộ điều khiển lai trên `pendulum_step` áp dụng luật bơm năng lượng có kẹp ngưỡng $u = \textrm{clip}(-k_E (E - E^*)\dot\vartheta, -2, 2)$ (kèm một cú hích nhỏ ban đầu $u_0 = 2$) khi $|\textrm{wrap}(\vartheta)| > 0.35$, và chuyển sang bộ điều khiển LQR thẳng đứng $u = \textrm{clip}(-\mathbf{K}_\infty \mathbf{x}, -2, 2)$ ngay khi $|\textrm{wrap}(\vartheta)| \leq 0.35$. Hãy so sánh lợi tức 200 bước của nó xuất phát từ $(\pi, 0)$ với lợi tức của iLQR.

<!--en:3ae20b74-->
1. [code] **Độ dài tầm nhìn và chi phí cuối kỳ trong MPC.** Hàm `mpc_action` tối ưu lại kế hoạch đã dịch thời gian trên tối thiểu `H_min` $= 25$ bước và, khi kế hoạch đó hụt mất đỉnh, lập mới một kế hoạch vung lên trên `H_mpc` $= 60$ bước ($3\text{ s}$).
    1. Hãy lặp lại thí nghiệm xung kích $\Delta\dot\vartheta = +2.2$ của mục này với `H_mpc` $\in \{15, 25, 40, 60\}$. Với những tầm thời gian nào thì MPC đưa được con lắc quay trở lại đỉnh? Hãy đối chiếu chúng với số bước mà quỹ đạo vung lên danh định cần để chạm đỉnh, và giải thích vì sao tầm nhìn quá ngắn lại giam bộ lập kế hoạch loanh quanh ở vùng đáy.
    1. Hãy thay thế ma trận chi phí cuối kỳ $q_T \mathbf{Q}_{\textrm{base}}$ trong `ilqr_swingup` bằng ma trận DARE tầm vô hạn $\mathbf{P}_\infty$ do `riccati_lqr` tính tại điểm cân bằng thẳng đứng. Hãy chứng minh rằng đối với các trạng thái xuất phát vốn đã nằm sẵn trong miền hút thẳng đứng ($|\vartheta_0| \leq 0.35$), bộ điều khiển LQR tầm trượt dùng chi phí cuối kỳ $\mathbf{x}_H^\top \mathbf{P}_\infty \mathbf{x}_H$ sinh ra *chính xác* tín hiệu điều khiển tối ưu tầm vô hạn $\mathbf{u}_t^* = -\mathbf{K}_\infty \mathbf{x}_t$ ngay cả khi tầm nhìn trước chỉ dài đúng một bước duy nhất là $H = 1$.

<!--en:b2493278-->
1. **Đồng trạng thái Pontryagin và gradient hàm giá trị.** Xét hệ tất định trơn $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$ và hàm mục tiêu $J = \sum_{t=0}^{H-1} c(\mathbf{x}_t, \mathbf{u}_t) + c_H(\mathbf{x}_H)$. Đưa vào các nhân tử Lagrange (được gọi là *đồng trạng thái* hay *biến liên hợp*) $\boldsymbol{\lambda}_1, \ldots, \boldsymbol{\lambda}_H \in \mathbb{R}^d$ cho các ràng buộc $\mathbf{x}_{t+1} - f(\mathbf{x}_t, \mathbf{u}_t) = \mathbf{0}$.
    1. Hãy lấy đạo hàm hàm Lagrange $\mathcal{L} = J + \sum_{t=0}^{H-1} \boldsymbol{\lambda}_{t+1}^\top (f(\mathbf{x}_t, \mathbf{u}_t) - \mathbf{x}_{t+1})$ theo $\mathbf{x}_t$ và $\mathbf{u}_t$ để suy ra phương trình liên hợp ngược

       $$\boldsymbol{\lambda}_H = \nabla_{\mathbf{x}} c_H(\mathbf{x}_H), \qquad \boldsymbol{\lambda}_t = \nabla_{\mathbf{x}} c(\mathbf{x}_t, \mathbf{u}_t) + \mathbf{A}_t^\top \boldsymbol{\lambda}_{t+1},$$

       cùng biểu thức gradient $\nabla_{\mathbf{u}_t} J = \nabla_{\mathbf{u}} c(\mathbf{x}_t, \mathbf{u}_t) + \mathbf{B}_t^\top \boldsymbol{\lambda}_{t+1}$ :cite:`Pontryagin.Boltyanskii.Gamkrelidze.ea.1962`.
    1. Hãy đối chiếu truy hồi liên hợp ngược trên với các vector bậc nhất $\mathbf{v}_{\mathbf{x},t}$ và $q_{v,t}$ trong lượt lan truyền ngược của `ilqr_swingup` (cũng như với giải thuật lan truyền ngược qua thời gian trong :numref:`sec_bptt`). Phép truy hồi ma trận Hesse bậc hai $\mathbf{V}_{\mathbf{x}\mathbf{x},t}$ của iLQR bổ sung thêm điều gì vượt lên trên lan truyền ngược qua thời gian bậc nhất?

<!--en:5c578ac8-->
[Thảo luận](https://d2l.discourse.group/t/36887)

<!--en:964cfee6-->
Điều khiển tối ưu, LQR và điều khiển dự báo mô hình<br>**điều chỉnh tuyến tính–bậc hai · truy hồi Riccati ngược · tuyến tính hóa cục bộ · LQR lặp · MPC tầm trượt**

<!--en:0fe41d6b-->
::: {.slide title="Không gian trạng thái liên tục và lời nguyền của Bellman"}

<!--en:b0445376-->
[Động lực và mô hình tư duy]{.kicker}

<!--en:519a32a5-->
- **Lời nguyền số chiều:** Rời rạc hóa mỗi tọa độ trong $d$ tọa độ trạng thái thành $100$ ngăn đòi hỏi tới $100^d$ ô lưới ($10^{28}$ ô cho một cánh tay robot 7 khớp có $d = 14$).

<!--en:5f7aa81b-->
- **Phát kiến đại số của Kalman (1960):** Động lực tuyến tính đi cùng chi phí bậc hai bảo toàn chính xác hàm giá trị bậc hai $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$ chỉ với $d(d+1)/2$ phần tử ma trận độc lập.

<!--en:becc2d74-->
::: {.slide title="Bài toán bộ điều chỉnh tuyến tính–bậc hai (LQR)"}

<!--en:e82de56e-->
[Động lực tuyến tính và chi phí bậc hai]{.kicker}

<!--en:b1606d16-->
- **Động lực và các ma trận phạt:** $\mathbf{A}, \mathbf{B}$ chi phối sự tiến triển trạng thái; $\mathbf{Q} \succeq \mathbf{0}$ phạt sai số trạng thái còn $\mathbf{R} \succ \mathbf{0}$ phạt nghiêm ngặt nỗ lực điều khiển.

<!--en:7be432e0-->
::: {.slide title="Quy hoạch động liên tục chính xác"}

<!--en:3b1a2852-->
[Khai triển phép cập nhật ngược Bellman]{.kicker}

<!--en:f853f082-->
Giả sử theo quy nạp ngược từ $t = H$ ($\mathbf{P}_H = \mathbf{Q}_H$) rằng chi phí còn lại tại bước $t+1$ có dạng toàn phương $V_{t+1}(\mathbf{x}') = {\mathbf{x}'}^\top\mathbf{P}_{t+1}\mathbf{x}'$, phương trình tối ưu Bellman trở thành:

<!--en:100e9be2-->
- **Dạng toàn phương lồi chặt theo $\mathbf{u}$:** Khai triển biểu thức giá trị hành động $Q_t(\mathbf{x}, \mathbf{u})$ gom các số hạng thành phần bậc hai theo $\mathbf{x}$, số hạng chéo $2\mathbf{u}^\top\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}\mathbf{x}$ và số hạng điều khiển bậc hai $\mathbf{u}^\top(\mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B})\mathbf{u}$.

<!--en:7d5edaaf-->
- **Điều kiện tối ưu bậc nhất:** Đặt $\nabla_{\mathbf{u}} Q_t(\mathbf{x}, \mathbf{u}) = 2(\mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B})\mathbf{u} + 2\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}\mathbf{x} = \mathbf{0}$ giải tường minh phép cập nhật dưới dạng nghiệm đóng.

<!--en:4f00e5de-->
::: {.slide title="Truy hồi Riccati ngược và ma trận hệ số phản hồi"}

<!--en:bcdef964-->
[Phản hồi trạng thái tuyến tính nghiệm đóng]{.kicker}

<!--en:757c5394-->
- **Ba tính chất cấu trúc:** (1) chi phí $O(d^3 + m^3)$ mỗi bước; (2) $\mathbf{K}_t$ độc lập với trạng thái đầu $\mathbf{x}_0$; (3) nhiễu cộng Gauss $\mathbf{w}_t \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$ giữ nguyên $\mathbf{K}_t$ (*tính tương đương chắc chắn*).

<!--en:0e33df82-->
::: {.slide title="Bộ tích phân kép: LQR suy ra bộ điều khiển PD" layout="tight"}

<!--en:5bb47a6b-->
[Phản hồi dừng tầm thời gian vô hạn]{.kicker}

<!--en:01b93a7d-->
::: {.slide title="Bộ tích phân kép: LQR suy ra bộ điều khiển PD (tiếp)" layout="tight"}

<!--en:5bb47a6b-2-->
[Phản hồi dừng tầm thời gian vô hạn]{.kicker}

<!--en:1453b7fd-->
Áp dụng `riccati_lqr` cho chiếc xe 1D có $\mathbf{x}_t = (p_t, v_t)^\top$ dẫn động bằng gia tốc $u_t$ tự động suy ra bộ điều khiển tỷ lệ–vi phân (PD) $u_t^* = -k_p p_t - k_v v_t$:

<!--en:20e15f8f-->
- **Ổn định tiệm cận:** Khi $H \to \infty$, $\mathbf{P}_t \to \mathbf{P}_\infty$ (phương trình Riccati đại số rời rạc), đưa toàn bộ trị riêng của $\mathbf{A} - \mathbf{B}\mathbf{K}_\infty$ vào hẳn bên trong đường tròn đơn vị ($\rho < 1$).

<!--en:c047ff2f-->
::: {.slide title="Mức phạt nỗ lực điều khiển so với tốc độ giảm chấn"}

<!--en:4db807b3-->
[Quỹ đạo vòng kín của bộ tích phân kép]{.kicker}

<!--en:338b2db6-->
Quét mức phạt điều khiển $R \in \{0.01, 0.10, 1.00\}$ từ vị trí xuất phát $\mathbf{x}_0 = (1, 0)^\top$ cho thấy cách $\mathbf{R}$ đánh đổi giữa công suất cơ cấu chấp hành và tốc độ hội tụ:

<!--en:b0cb2959-->
- **Điều khiển rẻ ($R = 0.01$):** Hệ số phản hồi lớn $\mathbf{K}_\infty = [7.613, 4.585]$ co nhanh sai số trạng thái ($\rho = 0.761$, giá trị $P_{00} = 6.02$).

<!--en:071055c2-->
- **Điều khiển đắt ($R = 1.00$):** Hệ số phản hồi nhẹ $\mathbf{K}_\infty = [0.930, 1.395]$ hãm phanh từ tốn ($\rho = 0.930$, giá trị $P_{00} = 15.00$).

<!--en:33c15fab-->
::: {.slide title="Bài toán chuẩn điều khiển liên tục Pendulum-v1"}

<!--en:0a6dd942-->
[Bài toán chuẩn điều khiển phi tuyến]{.kicker}

<!--en:5981ea43-->
- **Thiếu cơ cấu chấp hành nghiêm trọng:** Mômen xoắn động cơ bị chặn trong $u_t \in [-2, 2]$, trong khi mômen trọng lực cực đại ở phương ngang ($\vartheta = \pi/2$) lên tới $\frac{1}{2}mgl = 5 > 2$.

<!--en:347d6790-->
- **Chi phí từng bước và ngưỡng cân bằng:** $c_t = \vartheta_t^2 + 0.1\,\dot{\vartheta}_t^2 + 0.001\,u_t^2$; điều khiển ngẫu nhiên đạt $\approx -1{,}200$, còn vung lên và giữ thăng bằng đạt trung bình **khoảng $-200$ trở lên** trên các điểm xuất phát ngẫu nhiên.

<!--en:58f3bf72-->
::: {.slide title="Tuyến tính hóa vật lý phi tuyến tại điểm cân bằng"}

<!--en:97b94b3f-->
[Xấp xỉ Taylor bậc nhất]{.kicker}

<!--en:87cbcc76-->
Đối với một hệ phi tuyến trơn $\mathbf{x}_{t+1} = f(\mathbf{x}_t, u_t)$ nằm gần điểm bất động $f(\mathbf{x}^*, u^*) = \mathbf{x}^*$, khai triển Taylor bậc nhất cung cấp mô hình tuyến tính cục bộ theo độ lệch $(\delta\mathbf{x}_t, \delta u_t)$:

<!--en:550f9f3d-->
- **Điểm cân bằng thẳng đứng của `Pendulum-v1`:** Tại $(\vartheta^*, \dot{\vartheta}^*) = (0, 0)$ với $u^* = 0$, phép xấp xỉ $\sin\vartheta_t \approx \vartheta_t$ cho ra mô hình tuyến tính cục bộ chính xác $(\mathbf{A}_p, \mathbf{B}_p)$ quanh điểm yên ngựa mất ổn định ở đỉnh.

<!--en:f8ac0d72-->
::: {.slide title="Ổn định hóa con lắc thẳng đứng bằng LQR cục bộ"}

<!--en:d8688f4d-->
[Đưa các trị riêng mất ổn định vào trong đường tròn đơn vị]{.kicker}

<!--en:c7255ef2-->
Tính chính xác các ma trận Jacobi $(\mathbf{A}_p, \mathbf{B}_p)$ của `Pendulum-v1` tại điểm cân bằng thẳng đứng $\vartheta = 0$ rồi chạy truy hồi Riccati giúp ổn định hóa điểm yên ngựa:

<!--en:8e266f8d-->
- **Mất ổn định vòng hở so với ổn định vòng kín:** Ma trận Jacobi vòng hở có trị riêng mất ổn định $\lambda_1 = 1.2133 > 1$ (độ nghiêng tăng $21\%$ mỗi bước); hệ số LQR $\mathbf{K}_\infty = [19.693, 5.263]$ kéo cả hai trị riêng vào trong đường tròn đơn vị ($0.8537$ và $0.2467$).

<!--en:36d0f5ab-->
::: {.slide title="Nơi LQR cục bộ thất bại: bão hòa mômen xoắn"}

<!--en:8da34ba4-->
[Thiếu cơ cấu chấp hành và miền đón bắt]{.kicker}

<!--en:94fe11da-->
Trọng lực kéo con lắc xuống với mômen $\frac{1}{2}mgl\sin\vartheta = 5\sin\vartheta$, trong khi động cơ bị kẹp ở $|u_t| \leq 2$, ấn định ranh giới giữ tĩnh tại $|\vartheta| = \arcsin(2/5) \approx 0.412\text{ rad}$ ($23.6^\circ$):

<!--en:0c650c16-->
- **Ngưỡng miền hút sắc nét:** Xuất phát tại $\vartheta_0 = 0.20$ hoặc $0.40\text{ rad}$, LQR tuyến tính có kẹp ngưỡng đón bắt và giữ thăng bằng thanh cứng tại $\vartheta_{200} = 0.000\text{ rad}$.

<!--en:ce823331-->
- **Thất bại bên ngoài miền hút:** Tại $\vartheta_0 = 0.50\text{ rad}$ ($5\sin 0.50 = 2.40 > 2$) hoặc từ đáy ($\vartheta_0 = \pi$), mômen tối đa $u = -2$ không thắng nổi trọng lực; muốn vung lên cần **bơm năng lượng** qua nhiều nhịp. Từ $0.60\text{ rad}$ thanh cứng cũng đổ xuống và chỉ tình cờ bắt lại được nhờ ăn may sau vài nhịp vung.

<!--en:b2e8a7f7-->
::: {.slide title="LQR lặp (iLQR): tuyến tính hóa quỹ đạo"}

<!--en:99799131-->
[Tối ưu hóa quỹ đạo Gauss–Newton]{.kicker}

<!--en:fce7b53d-->
- **Ép trơn giới hạn mômen xoắn:** $u_t = 2\tanh(v_t)$ đảm bảo $u_t \in (-2, 2)$ một cách khả vi.

<!--en:ef69c0d5-->
- **Riccati ngược + tìm kiếm tia chạy tiến:** Tính các ma trận Jacobi biến thiên theo thời gian $(\mathbf{A}_t, \mathbf{B}_t)$, giải ngược tìm $(k_t, \mathbf{K}_t)$ rồi chạy tiến động lực phi tuyến thực kèm hệ số quay lui $\alpha$.

<!--en:fe085d34-->
::: {.slide title="iLQR khám phá cơ chế bơm năng lượng đa pha" layout="tight"}

<!--en:87b66eb8-->
[Vung con lắc phi tuyến từ đáy lên đỉnh]{.kicker}

<!--en:ae54042f-->
Sau 35 vòng lặp xuất phát từ vị trí treo thẳng xuống $(\pi, 0)$, iLQR tìm ra quỹ đạo vung lên và đón bắt gồm ba pha trên $H = 80$ bước ($4.0\text{ s}$):

<!--en:f71d0087-->
- **Bước 0–10 (lấy đà ngược):** Đẩy sang trái ($u_0 = -1.78$) tới $\vartheta_{10} = 2.65\text{ rad}$.

<!--en:70870944-->
- **Bước 10–30 (bơm năng lượng):** Đảo chiều mômen ($u_{20} = +1.68$) để vung xuyên qua đáy lên $\vartheta_{30} = 4.04\text{ rad}$.

<!--en:40ab622b-->
- **Bước 30–80 (quật lên và đón bắt):** Đảo chiều lần nữa ($u_{40} = -1.83$), đạt tốc độ $\dot{\vartheta}_{40} = -4.44\text{ rad/s}$ trên đà lao lên rồi hãm dừng tại $\vartheta_{80} = 0.0001\text{ rad}$.

<!--en:db3d3971-->
::: {.slide title="iLQR khám phá cơ chế bơm năng lượng đa pha (tiếp)"}

<!--en:87b66eb8-2-->
[Vung con lắc phi tuyến từ đáy lên đỉnh]{.kicker}

<!--en:53bae74d-->
Quỹ đạo vung lên ghi nhận sau mỗi 10 bước, từ lúc treo thõng ban đầu tới trạng thái thẳng đứng được giữ vững:

<!--en:f5f1f813-->
::: {.slide title="Vòng hở so với TV-LQR và MPC tầm trượt"}

<!--en:845a98a8-->
[Từ kế hoạch quỹ đạo đến điều khiển vòng kín]{.kicker}

<!--en:f72870f8-->
1. **Vòng hở ($u_t = \bar{u}_t$):** Phát dãy mômen tính sẵn bất chấp trạng thái thực $\mathbf{x}_t$; chỉ một cú hích nhẹ cũng làm điểm yên ngựa trên đỉnh đổ nhào.

<!--en:90d2aeaa-->
2. **TV-LQR ($v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$):** Bọc quanh quỹ đạo một ống phản hồi tuyến tính cục bộ không tốn chi phí tính toán trực tuyến, nhưng thất bại nếu bị đẩy văng khỏi ống.

<!--en:11787734-->
3. **MPC tầm trượt:** Giải lại iLQR từ trạng thái đo $\mathbf{x}_t$ ở mọi bước, khởi động nóng từ kế hoạch đã dịch thời gian, chỉ phát $u_{t|t}^*$ rồi lập kế hoạch lại tại $t+1$. Nếu kế hoạch khởi động nóng hụt mất đỉnh, bộ điều khiển lập mới hoàn toàn một kế hoạch vung lên 60 bước.

<!--en:14f9d41a-->
::: {.slide title="Kháng nhiễu dưới xung kích tại t = 45" layout="tight"}

<!--en:16d9137a-->
[Thử nghiệm vòng hở, TV-LQR và MPC]{.kicker}

<!--en:44b82a94-->
Giáng một cú hích vận tốc góc ngoại lai $\Delta\dot{\vartheta} \in \{0.0, +0.5, +2.2\}\text{ rad/s}$ tại bước $t = 45$ (ngay khi con lắc đang leo vào miền đón bắt) giúp phân tách rõ ba bộ điều khiển:

<!--en:6990b962-->
::: {.slide title="Kháng nhiễu dưới xung kích tại t = 45 (tiếp)" layout="tall-output"}

<!--en:16d9137a-2-->
[Thử nghiệm vòng hở, TV-LQR và MPC]{.kicker}

<!--en:8097d6eb-->
Góc cuối kỳ và lợi tức của từng bộ điều khiển dưới mỗi mức xung kích:

<!--en:38c7aac4-->
::: {.slide title="Chân dung pha và khả năng phục hồi sau va đập mạnh"}

<!--en:caa4028d-->
[Vì sao lập kế hoạch lại trực tuyến là thiết yếu]{.kicker}

<!--en:1c64d539-->
Đối chiếu ba biểu đồ dưới đây cho thấy cách LQR cục bộ, tối ưu hóa quỹ đạo và lập kế hoạch lại tầm trượt phối hợp ăn khớp với nhau:

<!--en:b7118125-->
- **Va đập vừa ($\Delta\dot{\vartheta} = +0.5$):** Vòng hở rơi ngã ($\vartheta_{120} = -2.94$), trong khi cả TV-LQR lẫn MPC đều hấp thụ nhiễu gọn trong ống tuyến tính ($\vartheta_{120} = 0.000$).

<!--en:4cb7cdc2-->
- **Va đập mạnh ($\Delta\dot{\vartheta} = +2.2$):** Chặn đứng đà leo lên; TV-LQR bị bão hòa phản hồi tuyến tính quanh kế hoạch cũ và thất bại ($\vartheta_{120} = +1.96$), trong khi **MPC phát hiện kế hoạch khởi động nóng hụt đỉnh, tái khởi tạo quỹ đạo vung lên mới và khôi phục $\vartheta_{120} = 0.000$**.

<!--en:6f19a7bd-->
::: {.slide title="Điều khiển tối ưu cổ điển so với học tăng cường"}

<!--en:92be91c3-->
[Từ điển thống nhất giữa hai cộng đồng]{.kicker}

<!--en:933f09ed-->
- **Biến số và mục tiêu:** Điều khiển tối ưu cực tiểu hóa chi phí từng bước $\sum_t c(\mathbf{x}_t, \mathbf{u}_t)$ trên $(\mathbf{x}_t, \mathbf{u}_t) \in \mathbb{R}^d \times \mathbb{R}^m$; học tăng cường cực đại hóa lợi tức chiết khấu $\mathbb{E}[\sum_t \gamma^t r(s_t, a_t)]$.

<!--en:726d12c5-->
- **Cập nhật ngược:** Truy hồi Riccati trên $\mathbf{x}^\top\mathbf{P}_t\mathbf{x}$ song hành với toán tử Bellman $\mathcal{T}$ trên $V(s), Q(s, a)$.

<!--en:49549736-->
- **Vật lý chưa biết:** Nhận dạng hệ thống + MPC bắc cầu trực tiếp sang học tăng cường dựa trên mô hình (§{sec_model_based}) và gradient chính sách không dùng mô hình (§{sec_policygradient}).

<!--en:46bca58d-->
::: {.slide title="Kiểm tra khái niệm: LQR, iLQR và MPC"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:b28f9f39-->
Kiểm tra trực giác về phép cập nhật Riccati, bão hòa mômen xoắn và điều khiển tầm trượt:

<!--en:799e1572-->
1. **Số chiều Riccati:** Với một robot hình người có $d = 36$ chiều trạng thái, lưới chia thô mỗi trục $10$ ngăn cần bao nhiêu phần tử so với ma trận Riccati đối xứng $\mathbf{P}_t$?

<!--en:8b11b9a3-->
2. **Tính tương đương chắc chắn:** Nếu các cơn gió giật Gauss trung bình không $\mathbf{w}_t \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$ làm nhiễu bộ tích phân kép tuyến tính $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$, ma trận hệ số phản hồi tối ưu $\mathbf{K}_t$ thay đổi thế nào?

<!--en:7699d875-->
3. **TV-LQR so với MPC:** Vì sao TV-LQR phục hồi được sau xung kích $+0.5\text{ rad/s}$ tại $t = 45$ nhưng lại thất bại hoàn toàn dưới xung kích $+2.2\text{ rad/s}$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:be245716-->
1. Lưới 10 ngăn đòi hỏi tới $10^{36}$ ô, trong khi $\mathbf{P}_t \in \mathbb{R}^{36 \times 36}$ chỉ cần $d(d+1)/2 = 36 \times 37 / 2 = 666$ con số độc lập.

<!--en:3b675c10-->
2. $\mathbf{K}_t$ hoàn toàn không đổi. Trong $\mathbb{E}[(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u} + \mathbf{w})^\top\mathbf{P}_{t+1}(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u} + \mathbf{w})]$, số hạng chéo bậc nhất theo $\mathbf{w}$ triệt tiêu và $\mathbb{E}[\mathbf{w}^\top\mathbf{P}_{t+1}\mathbf{w}] = \textrm{tr}(\mathbf{P}_{t+1}\boldsymbol{\Sigma})$ chỉ cộng thêm hằng số độc lập với $\mathbf{u}$.

<!--en:3e196cab-->
3. Cú đẩy $+0.5\text{ rad/s}$ vẫn giữ thanh cứng nằm trong ống tuyến tính cục bộ quanh quỹ đạo danh định, còn cú đẩy $+2.2\text{ rad/s}$ hất nó rơi ngược xuống vùng bão hòa mômen đòi hỏi một chu trình bơm năng lượng nhiều nhịp mới hoàn toàn (được MPC lập kế hoạch lại).

<!--en:bf971734-->
::: {.slide title="Tóm tắt: các phương pháp điều khiển tối ưu cổ điển"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:a026a255-->
| Phương pháp | Mô hình động lực và chi phí | Dạng chính sách và năng lực |

<!--en:44776645-->
| **LQR hữu hạn / vô hạn** | Tuyến tính $\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}$, bậc hai $\mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u}$ | Phản hồi tuyến tính chính xác $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ qua truy hồi Riccati ngược |

<!--en:2f6b126b-->
| **LQR cân bằng cục bộ** | Tuyến tính hóa Jacobi $(\mathbf{A}, \mathbf{B})$ tại điểm bất động $(\mathbf{x}^*, u^*)$ | Ổn định hóa cục bộ điểm cân bằng mất ổn định trong giới hạn bão hòa cơ cấu chấp hành |

<!--en:7c20eacc-->
| **LQR lặp (iLQR)** | Ma trận Jacobi biến thiên $(\mathbf{A}_t, \mathbf{B}_t)$ dọc quỹ đạo danh định | Khám phá quỹ đạo phi tuyến nhiều nhịp vung nhờ Riccati ngược + tìm kiếm trên tia |

<!--en:405cc2b2-->
| **Bám quỹ đạo TV-LQR** | Ống nhiễu tuyến tính quanh quỹ đạo danh định $(\bar{\mathbf{x}}_t, \bar{v}_t)$ | Phản hồi vòng kín $v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$ chống các nhiễu nhỏ |

<!--en:43d673c8-->
| **MPC tầm trượt** | Giải lại trực tuyến bài toán tối ưu tầm hữu hạn xuất phát từ $\mathbf{x}_t$ | Phục hồi vòng kín toàn cục; lập mới kế hoạch vung lên sau va đập lớn |
