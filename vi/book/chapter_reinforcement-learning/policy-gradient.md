<!--en:765ae55e-->
# Gradient chính sách

<!--en:18a2f980-->
Trong :numref:`sec_imitation`, chính sách học từ một chuyên gia bằng cách tiến một bước tăng gradient trên loga xác suất của từng hành động minh họa với mọi hành động đều mang trọng số bằng một. Trong :numref:`sec_optimal_control`, bộ lập kế hoạch lấy đạo hàm các phương trình chuyển tiếp đã biết $f(\mathbf{x}_t, \mathbf{u}_t)$ để tính ngược các ma trận hệ số phản hồi Riccati. Giờ giả sử ta không có chuyên gia mà cũng chẳng có mô hình khả vi đã biết nào của môi trường – chỉ có những lần tự thử nghiệm của chính tác nhân và phần thưởng mà mỗi lần thử thu về. Một phán đoán tự nhiên là giữ nguyên công thức cập nhật của sao chép hành vi nhưng thay đổi trọng số: đẩy tăng loga xác suất của mọi hành động tác nhân đã thực hiện với trọng số bằng lợi tức của lượt chơi chứa hành động đó, để những hành động nằm trong các lượt chơi sinh lời trở nên dễ được chọn hơn. Liệu phán đoán này có cơ sở chặt chẽ không? Lợi tức kỳ vọng thay đổi ra sao khi bộ tham số $\theta$ của chính sách dịch chuyển?

<!--en:9ac3789b-->
Ronald Williams đã trả lời câu hỏi này vào năm 1992 :cite:`Williams.1992`. Trung bình của bước cập nhật phán đoán kia chính là gradient của lợi tức kỳ vọng, nên phán đoán đó thực chất là thuật toán tăng gradient ngẫu nhiên, được ông đặt tên là REINFORCE. Lợi tức của một lượt chơi phụ thuộc vào các xác suất chuyển tiếp của môi trường mà tác nhân không hề biết, thế nhưng công thức ước lượng lại chỉ cần các lượt chơi lấy mẫu cùng loga xác suất của bản thân chính sách. Việc biểu diễn chính sách trực tiếp dưới dạng một hàm $\pi_\theta(a \mid s)$ cũng gỡ bỏ giới hạn cố hữu của các bảng giá trị trong :numref:`sec_qlearning`. Hành động tham lam trên bảng đòi hỏi phải tìm cực đại qua một danh sách hữu hạn các hành động, trong khi một chính sách tham số hóa có thể xuất thẳng một giá trị mômen xoắn liên tục hoặc một phân phối trên toàn bộ từ vựng gồm các token. Cùng đồng nhất thức ấy, khi áp dụng lên phân phối dự đoán token kế tiếp của mô hình ngôn ngữ, giúp huấn luyện các mô hình suy luận chỉ từ một phần thưởng duy nhất chấm cho câu trả lời hoàn chỉnh.

<!--en:5fee8714-->
Ta sẽ suy ra bộ ước lượng này từ bài toán nhỏ nhất có gradient chính sách, rồi chạy thử trên tác vụ bộ kiểm chứng của :numref:`sec_mdp` – nơi mọi gradient đều tính được chính xác – cũng như trên bài toán mặt hồ. Bộ ước lượng đúng xét theo trung bình, nhưng nó đòi hỏi phải thu thập các lượt chơi mới sau mỗi bước cập nhật và để lại nhiễu rất lớn khi kích thước batch nhỏ.

<!--en:1e5b5377-->
## Tham số hóa chính sách

<!--en:3d1e860b-->
Phương pháp tăng gradient cần một chính sách biến thiên trơn tru theo bộ tham số của nó. Một chính sách tất định dựa trên phép lấy argmax là hàm hằng từng khúc: một thay đổi nhỏ ở tham số hoặc không làm đổi gì cả, hoặc làm nhảy vọt sang hành động khác. Ngược lại, các xác suất của một chính sách ngẫu nhiên có thể dịch chuyển từng lượng nhỏ tùy ý.

<!--en:a84cd6be-->
### Độ ưu tiên softmax

<!--en:ad4dd53f-->
Phương thức `Policy.tabular` từ :numref:`sec_imitation` lưu một tham số $\theta_{s,a}$, gọi là *độ ưu tiên* (preference), cho từng cặp trạng thái–hành động. Phép biến đổi softmax theo chiều hành động chuyển các độ ưu tiên tại trạng thái $s$ thành xác suất:

<!--en:62e0dc01-->
Đây chính là mô hình hồi quy softmax của :numref:`sec_softmax` nhận chỉ số trạng thái làm đầu vào – cùng dạng chính sách mà phương pháp sao chép hành vi đã khớp. Bảng toàn số không cho ra chính sách phân phối đều. Khác với $Q(s,a)$, độ ưu tiên không phải là ước lượng của lợi tức; cộng thêm cùng một hằng số vào mọi độ ưu tiên tại một trạng thái hoàn toàn không làm thay đổi chính sách.

<!--en:32c59112-->
### Hàm điểm

<!--en:a2491da0-->
Hàm softmax rất dễ lấy đạo hàm. Vì $\log \pi_\theta(a \mid s) = \theta_{s,a} - \log \sum_{a''} e^{\theta_{s,a''}}$, đạo hàm riêng theo độ ưu tiên $\theta_{s,a'}$ của bất kỳ hành động $a'$ nào tại cùng trạng thái đó bằng

<!--en:ba65204a-->
và đạo hàm theo độ ưu tiên ở mọi trạng thái khác đều bằng không. Vector $\nabla_\theta\log\pi_\theta(a\mid s)$ được gọi là *hàm điểm* (score function). Diễn đạt bằng lời, làm tăng loga xác suất của hành động $a$ đồng nghĩa với việc nâng độ ưu tiên của chính nó lên và hạ mọi độ ưu tiên tại trạng thái $s$ xuống theo tỷ lệ thuận với xác suất hiện hành của chúng. Viết $e_a$ cho vector chỉ báo của hành động $a$, hàng tương ứng với trạng thái $s$ của hàm điểm là $e_a - \pi_\theta(\cdot \mid s)$. Tổng các thành phần trên hàng này bằng không, nên hàm điểm không có thành phần nào dọc theo hướng duy nhất giữ nguyên chính sách – hướng cộng cùng một hằng số vào mọi độ ưu tiên tại $s$. Ta đối chiếu công thức giải tích này với vi phân tự động của `Policy.log_prob` trên một bảng ngẫu nhiên:

<!--en:868aa8cb-->
JAX lấy đạo hàm trên một hàm thuần túy chứ không thao tác tại chỗ trên mô-đun, nên phép kiểm tra truyền ngược mạng chính sách vào trong `log_prob` và gọi `nnx.grad` theo đối số đó giống như cách `policy_step` thực hiện.

<!--en:dd27cf6c-->
Gradient của hàm `log_prob` trong thư viện tại trạng thái 6 và hành động 2 khớp chính xác với :eqref:`eq_softmax_score`, đồng thời bằng không trên mọi hàng khác của bảng.

<!--en:d6236e11-->
## Gradient chính sách

<!--en:dcef83f6-->
Gradient của lợi tức kỳ vọng có dạng như thế nào, và liệu có thể ước lượng nó chỉ từ các lượt chơi do chính tác nhân tự trải nghiệm hay không? Câu trả lời hiện ra sáng rõ nhất ở bài toán một trạng thái và giữ nguyên cấu trúc đó khi mở rộng sang quỹ đạo nhiều bước.

<!--en:c392d439-->
### Trường hợp nhỏ nhất

<!--en:74e9b017-->
Xét một trạng thái duy nhất và hai hành động có độ ưu tiên $\theta_1$ và $\theta_2$. Hành động 1 thu phần thưởng $1$ còn hành động 2 thu phần thưởng $0$. Đặt $p = \pi_\theta(1)$. Phần thưởng kỳ vọng là $J(\theta) = p$, và theo :eqref:`eq_softmax_score` đạo hàm của nó theo $\theta_1$ bằng $p(1 - p)$. Giả sử ta không thể tính trực tiếp $p$ mà chỉ được phép thử các hành động. Đạo hàm này vẫn viết lại được dưới dạng trung bình lấy trên chính các hành động của chính sách bằng cách nhân và chia mỗi số hạng cho $\pi_\theta(a)$:

<!--en:e1f13b10-->
Như vậy, chỉ một hành động lấy mẫu đơn lẻ – lấy phần thưởng nhân với hàm điểm của nó – đã là một ước lượng của đạo hàm. Với xác suất $p$, mẫu rút ra là hành động 1 có phần thưởng bằng $1$ và hàm điểm bằng $1 - p$; với xác suất $1 - p$, phần thưởng bằng không nên ước lượng cũng bằng không. Kỳ vọng của ước lượng bằng $p(1 - p)$, tức đúng bằng đạo hàm cần tìm. Mômen bậc hai bằng $p(1-p)^2$, nên độ lệch chuẩn bằng $(1-p)\sqrt{p(1-p)}$, tức gấp

<!--en:778347fc-->
lần giá trị kỳ vọng. Khi hành động sinh lời hiếm gặp, bộ ước lượng vẫn đúng xét theo trung bình nhưng gần như vô dụng ở từng lần rút mẫu riêng lẻ: đa số các lần rút đều cho kết quả bằng không, rồi thỉnh thoảng mới vọt lên gấp khoảng $1/p$ lần giá trị thực. Lấy trung bình trên $n$ lần rút độc lập giúp chia nhỏ tỷ số độ lệch chuẩn tương đối này đi $\sqrt n$ lần.

<!--en:0522dfdd-->
Bài toán mặt hồ mang đúng cấu trúc ấy ở giai đoạn khởi đầu quá trình học. Chính sách phân phối đều chỉ chạm tới đích trong khoảng $1.4\%$ số lượt chơi (:numref:`sec_valueiter`), bất kể trên băng êm hay băng trơn, bởi một lệnh điều khiển ngẫu nhiên đều tự nó đã tạo ra bước đi ngẫu nhiên đều. Mọi lượt chơi trượt đích đều không thu được gì. Tại $p = 0.014$, tỷ số nhiễu lên tới $8.4$, và một batch gồm 16 lượt chơi hoàn toàn không chứa lượt thành công nào với xác suất $(1 - 0.014)^{16} \approx 0.80$. Khi đó cứ năm batch thì có tới bốn batch cho ước lượng gradient bằng không. Phần còn lại của mục này thực hiện đúng phép biến đổi trên khi thay hai hành động đơn lẻ bằng toàn bộ các quỹ đạo.

<!--en:1fe0f284-->
### Bài toán tối ưu hóa trên không gian quỹ đạo

<!--en:3dbf5358-->
Trên mặt hồ, mỗi lượt chơi là một quỹ đạo $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots, s_T)$ dừng lại ở trạng thái kết thúc đầu tiên $s_T$, nên độ dài $T$ của nó là một biến ngẫu nhiên. Tác nhân chọn từng hành động còn môi trường chọn từng trạng thái kế tiếp, do đó xác suất của một quỹ đạo là tích các thừa số từ chính sách, các thừa số từ hạt nhân chuyển tiếp cùng phân phối xuất phát $\mu_0$ của :numref:`sec_mdp`:

<!--en:ace8c561-->
Chỉ các thừa số của chính sách mới phụ thuộc vào $\theta$. Hàm mục tiêu là lợi tức kỳ vọng lấy trên các quỹ đạo này, với $R(\tau) = \sum_{t=0}^{T-1} \gamma^t r_t$:

<!--en:e285f867-->
Mặt hồ có trạng thái xuất phát cố định nên $J(\theta) = V^{\pi_\theta}(s_0)$ theo ký hiệu của :numref:`sec_valueiter`. Trên tác vụ bộ kiểm chứng, $\mu_0$ là phân phối đều trên bốn prompt.

<!--en:32c1454d-->
### Thủ thuật đạo hàm loga

<!--en:ae8d4541-->
Bước biến đổi ở trường hợp nhỏ nhất áp dụng sang đây không khác một chữ. Lợi tức $R(\tau)$ của một quỹ đạo cố định không phụ thuộc vào $\theta$; chỉ có xác suất xảy ra quỹ đạo đó là phụ thuộc vào tham số này. Đưa toán tử gradient vào trong dấu tổng rồi nhân và chia cho $P(\tau;\theta)$ ta được

<!--en:5647e274-->
nghĩa là,

<!--en:8b503aba-->
Đồng nhất thức $\nabla \log P = \nabla P / P$ được gọi là *thủ thuật đạo hàm loga* (log-derivative trick). Nó biến gradient quay trở lại thành một kỳ vọng lấy trên chính các quỹ đạo do chính sách hiện tại sinh ra – thứ mà ta hoàn toàn có thể lấy mẫu. Tổng lấy trên không gian quỹ đạo là tổng vô hạn vì một lượt chơi có thể kéo dài bao nhiêu bước cũng được. Dù vậy thao tác đưa đạo hàm vào dưới dấu tổng vẫn hoàn toàn hợp lệ: dưới chính sách softmax, mọi trạng thái đều có xác suất dương đi tới một trạng thái kết thúc trong vòng vài bước, nên các lượt chơi kéo dài hiếm dần theo hàm mũ trong khi mỗi bước chỉ cộng thêm một vector điểm có độ dài bị chặn.

<!--en:168894b0-->
### Triệt tiêu xác suất chuyển tiếp

<!--en:aaab4077-->
Biểu thức gradient lúc này vẫn còn chứa $\log P(\tau;\theta)$, mà $P(\tau;\theta)$ lại chứa hạt nhân chuyển tiếp vốn là thứ tác nhân không hề biết. Tuy nhiên, logarit của tích trong :eqref:`eq_traj_prob` tách thành một tổng, và sau khi lấy đạo hàm thì chỉ còn các số hạng của chính sách tồn tại:

<!--en:44af7ec5-->
:numref:`fig_rl_trajectory_chain` minh họa chuỗi các thừa số này. Phân phối trạng thái đầu và hạt nhân chuyển tiếp không phụ thuộc vào $\theta$ nên logarit của chúng có gradient bằng không. Hạt nhân chuyển tiếp vẫn quyết định những quỹ đạo nào được rút mẫu, nhưng bộ ước lượng không bao giờ cần tính giá trị của hạt nhân đó. Đây chính là cơ chế làm cho phương pháp trở nên *không dùng mô hình* (model-free), đồng thời chỉ đích danh giả định mà phép suy diễn cần tới: động lực môi trường không được phụ thuộc vào tham số của chính sách (bài tập :exref:`ex_policy-gradient-parameter-dependent-dynamics` sẽ bỏ giả định này).

<!--en:4a3306a9-->
![Xác suất của một quỹ đạo dưới dạng chuỗi các thừa số, $P(\tau;\theta) = \mu_0(s_0)\prod_t \pi_\theta(a_t \mid s_t)\,P(s_{t+1} \mid s_t, a_t)$. Chỉ các thừa số của chính sách (màu lam, phía trên chuỗi) phụ thuộc vào $\theta$. Phân phối xuất phát và hạt nhân chuyển tiếp (màu xám, phía dưới) không phụ thuộc vào tham số này nên logarit của chúng có gradient bằng không, và hàm điểm của cả quỹ đạo rút gọn thành tổng các hàm điểm của chính sách – đại lượng tính được hoàn toàn mà không cần biết $P$.](../img/mdl-rl-trajectory-chain.svg)

<!--en:a0ec3c86-->
### Bộ ước lượng REINFORCE

<!--en:3095db29-->
Thế tổng các hàm điểm vào :eqref:`eq_pg_gradient` và thay phép lấy kỳ vọng bằng trung bình mẫu trên $n$ quỹ đạo $\tau_1, \ldots, \tau_n$ rút từ chính sách hiện tại ta thu được

<!--en:707b56f1-->
Mỗi quỹ đạo đẩy tăng loga xác suất của mọi hành động xuất hiện trong nó lên một lượng tỷ lệ thuận với lợi tức của quỹ đạo. Đây chính là phán đoán trực giác nêu ở đầu bài, và vì mỗi số hạng đều có kỳ vọng bằng $\nabla_\theta J(\theta)$ nên $\hat u$ là ước lượng không chệch của gradient. Thuật toán REINFORCE :cite:`Williams.1992` thực hiện bước tăng gradient $\theta \leftarrow \theta + \eta\, \hat u$ với cỡ bước $\eta$, sau đó thu thập một batch mới từ chính sách vừa cập nhật. Trên mặt hồ mọi lợi tức đều không âm nên mọi hành động được lấy mẫu đều được đẩy tăng lên. Các hành động không được rút mẫu bị giảm xác suất thông qua thành phần $-\pi_\theta(\cdot\mid s)$ của hàm điểm, còn một lượt chơi có lợi tức bằng không sẽ không làm thay đổi bất cứ tham số nào.

<!--en:25cd73a9-->
:numref:`fig_rl_score_ascent` vẽ một bước cập nhật cho bài toán một bước có hành động liên tục – điều mà hàm softmax trên bốn hành động rời rạc không thể biểu diễn thành đường cong trơn. Chính sách là phân phối Gauss $\mathcal{N}(a; \mu, 1)$ có hàm điểm theo kỳ vọng bằng $a - \mu$. Mỗi lượt chơi chỉ gồm một hành động $a$ duy nhất nên lợi tức $R(a)$ chính là phần thưởng của hành động đó, và bước cập nhật có dạng $\mu \leftarrow \mu + \eta\, \frac{1}{n}\sum_i R(a_i)(a_i - \mu)$: giá trị trung bình dịch chuyển về phía những hành động lấy mẫu trả thưởng cao nhất. Mười hai mẫu kéo nó dịch sang $0.32$, trong khi gradient chính xác sẽ đưa nó tới $0.52$.

<!--en:0668dbbe-->
![Một bước REINFORCE trên bài toán một bước. Chính sách là $\pi_\theta(a) = \mathcal{N}(a; \mu, 1)$ với $\mu = 0$, và hàm phần thưởng là $R(a) = 0.4 + 2e^{-(a-2)^2/2}$, nên phần thưởng kỳ vọng bằng $J = 0.92$ và gradient chính xác bằng $\mathrm{d}J/\mathrm{d}\mu = 0.52$. (a) Mười hai hành động lấy mẫu đều tự đẩy tăng loga xác suất của chính mình với trọng số bằng phần thưởng tương ứng; vì mọi phần thưởng đều dương nên tất cả các mũi tên đều hướng lên. (b) Bước cập nhật $\mu \leftarrow \mu + \eta\,\frac{1}{12}\sum_i R(a_i)(a_i - \mu)$ với $\eta = 1$ dịch kỳ vọng từ $0$ lên $0.32$ hướng về phía các hành động có thưởng cao hơn; gradient chính xác lẽ ra đã đưa nó tới $0.52$.](../img/mdl-rl-score-ascent.svg)

<!--en:7130dbbc-->
## REINFORCE trên hai ví dụ xuyên suốt

<!--en:27b4451a-->
Tác vụ bộ kiểm chứng chỉ có một bước mỗi lượt và không có phép chuyển tiếp nên mọi đại lượng đều tính được chính xác. Ngược lại, mặt hồ có các lượt chơi kéo dài nhiều bước cùng một hạt nhân chuyển tiếp mà công thức cập nhật không bao giờ đọc tới.

<!--en:b5194d2b-->
### Tác vụ bộ kiểm chứng

<!--en:42eabb80-->
Tác vụ bộ kiểm chứng của :numref:`sec_mdp` gồm bốn prompt số học $x$ và chín câu trả lời ứng viên $y$ dùng chung cho tất cả các prompt. Chính sách là một bảng $\theta$ gồm một hàng độ ưu tiên cho mỗi prompt, $\pi_\theta(y \mid x)$ là softmax của hàng $x$, còn bộ kiểm chứng trả $r(x, y) = 1$ cho đáp án đúng và $0$ cho các trường hợp khác. Mỗi quỹ đạo chỉ gồm một câu trả lời đơn lẻ cho một prompt với xác suất $\mu_0(x)\,\pi_\theta(y \mid x)$ và hoàn toàn không có hạt nhân chuyển tiếp. Hàng $x$ của $\theta$ chỉ ảnh hưởng tới điểm kỳ vọng của riêng prompt $x$ là $J_x(\theta) = \sum_y \pi_\theta(y \mid x)\, r(x, y)$, và theo :eqref:`eq_softmax_score` với prompt đóng vai trò trạng thái, gradient chính xác của nó là tổng của chín số hạng:

<!--en:47445218-->
REINFORCE thay tổng chín số hạng này bằng trung bình trên $K$ câu trả lời lấy mẫu. Hàm `verifier_step` rút $K$ câu trả lời cho từng prompt, biến phần thưởng của chúng thành trọng số thông qua hàm `weighting`, rồi dịch hàng tương ứng của $\theta$ đi một lượng bằng `lr` $= \eta$ nhân với trung bình có trọng số của $K$ vector điểm. Với `weighting = lambda r: r`, trọng số chính là phần thưởng và bước cập nhật trùng khớp với :eqref:`eq_reinforce`; :numref:`sec_baselines` sẽ truyền các cách đánh trọng số khác vào đây. Bộ kiểm tra được truyền qua đối số `reward`, nhờ vậy cùng hàm cập nhật này có thể huấn luyện trước một bộ kiểm chứng khác.

<!--en:4237cb5f-->
Bộ kiểm chứng so khớp chính xác chỉ trả thưởng cho duy nhất câu trả lời đúng $y^*$, nên ước lượng tại prompt $x$ rút gọn thành $\frac{c}{K}\big(e_{y^*} - \pi_\theta(\cdot \mid x)\big)$, trong đó $c$ đếm số lần câu trả lời đúng xuất hiện trong $K$ mẫu. Số đếm $c$ tuân theo phân phối nhị thức với xác suất thành công $p = \pi_\theta(y^* \mid x)$, nên ước lượng có kỳ vọng bằng $p\,(e_{y^*} - \pi_\theta(\cdot\mid x))$ – đúng bằng gradient chính xác – và có độ lệch chuẩn tương đối $\sqrt{(1-p)/(Kp)}$, tức tỷ số của trường hợp nhỏ nhất chia cho $\sqrt K$. Tại bảng tham chiếu, $p \approx 1/8$ trên hai prompt có lời giải, nên một nhóm $K = 16$ mẫu dự kiến sẽ lệch khoảng $0.66$ lần độ dài của gradient thực.

<!--en:22a2b4d7-->
Ô mã tiếp theo kiểm chứng dự đoán này: rút 10 000 ước lượng tại bảng tham chiếu (với `lr=1.0` thì hiệu số giữa tham số sau bước đi và $\theta$ chính là ước lượng) rồi thực hiện một bước cập nhật với $\eta = 2$:

<!--en:80aadcfb-->
Một ước lượng đơn lẻ lệch $0.66$ lần độ dài gradient, khớp đúng dự đoán lý thuyết. Sai số của trung bình trên $M$ ước lượng tiếp tục giảm đều khi $M$ tăng theo quy luật trung bình $0.66/\sqrt M$ mà không hề chạm bất kỳ mặt sàn nào: bộ ước lượng hoàn toàn không chệch. Mỗi ước lượng thực chất quy về một biến đếm nhị thức trên mỗi prompt có lời giải, nên một giá trị trung bình riêng lẻ có thể rơi xuống thấp hơn hẳn tốc độ đó hoặc vọt lên cao gấp khoảng hai lần. Trên mỗi prompt có lời giải, khoảng $12\%$ số nhóm không chứa câu trả lời đúng nào do $(7/8)^{16} \approx 0.12$, và không đóng góp gì vào cập nhật. Trên hai câu `8*8` và `9*9` vốn không có ứng viên nào vượt qua bộ kiểm chứng, mọi nhóm đều rỗng: có lấy mẫu bao nhiêu đi nữa cũng không sinh ra nổi gradient cho một prompt mà không ứng viên nào giải được. Một bước cập nhật chính xác với $\eta = 2$ nâng tỷ lệ thành công từ $0.062$ lên $0.077$, và một bước lấy mẫu cũng đạt kết quả tương đương xét theo trung vị. Bước cập nhật lấy mẫu không bao giờ làm tụt tỷ lệ thành công trên tác vụ này bởi vector điểm duy nhất mang trọng số khác không luôn thuộc về đáp án đúng.

<!--en:453924d2-->
### Bài toán mặt hồ

<!--en:4e0afc88-->
Trên mặt hồ, mỗi lượt chơi kéo dài nhiều bước và hạt nhân chuyển tiếp bắt đầu tham gia. Ta sử dụng mặt hồ băng êm – nơi mọi lệnh điều khiển đều đưa tác nhân đi theo đúng hướng mong muốn – thay vì mặt băng trơn của các mục trước. Lý do nằm ở lượng thông tin mà một lượt chơi cung cấp về một hành động. Ở điểm xuất phát phân phối đều, cả hai bản đồ đều sinh ra cùng một hành trình ngẫu nhiên và cùng xác suất thành công khoảng $1.4\%$. Thế nhưng trên mặt băng trơn, mỗi lệnh điều khiển đưa tác nhân đi theo hướng đã chọn hoặc trượt sang một trong hai hướng vuông góc với xác suất $1/3$ cho mỗi hướng, nên điều duy nhất lệnh đó thực sự kiểm soát được chỉ là ngăn không cho tác nhân lùi về hướng ngược lại. Ngay tại điểm xuất phát đều, cơ chế trượt này làm gradient chính xác trên băng trơn ngắn chỉ bằng một phần ba so với trên băng êm trong khi mức nhiễu của ước lượng một lượt chơi gần như ngang nhau, khiến kích thước batch phải lớn gấp chín lần mới đạt cùng độ chính xác (bài tập :exref:`ex_policy-gradient-theorem-table` chứng minh hệ số này).

<!--en:f8eaf0dd-->
Khi chính sách tốt dần lên, khoảng cách ấy càng nới rộng: các lượt thành công trên băng trơn kéo dài hàng chục bước thay vì sáu bước, nên mỗi thành công bị san sẻ cho nhiều hành động hơn hẳn và còn bị chiết khấu bởi $\gamma^{T-1}$. REINFORCE vẫn học được trên băng trơn nhưng rất chậm (bài tập :exref:`ex_policy-gradient-softmax-plateaus`).

<!--en:f45789b7-->
Ta gỡ bỏ giới hạn mặc định 100 bước của Gymnasium đối với bản đồ này. Hàm mục tiêu trong :eqref:`eq_pg_objective` được định nghĩa trên các lượt chơi trọn vẹn, còn tổng phần thưởng của một lượt bị cắt ngang không phải là lợi tức thực của nó (:numref:`sec_mdp`). Chính sách softmax gán xác suất dương cho mọi hành động nên trên bản đồ này mọi lượt chơi đều kết thúc với xác suất bằng một, và ngưỡng trần 10 000 bước chỉ đóng vai trò chốt chặn an toàn cao vượt xa mọi lượt chơi phát sinh trong thực nghiệm:

<!--en:acee10d6-->
Lớp `Batch` lưu các bước chuyển tiếp của nhiều lượt chơi vào các mảng phẳng kèm mảng chỉ số trỏ ngay sau bước cuối cùng của từng lượt. Phương thức `episode_returns` tính $R(\tau)$ cho từng lượt, còn `per_step` lặp lại giá trị của mỗi lượt trải dọc theo toàn bộ các bước thuộc lượt đó, biến lợi tức lượt chơi thành trọng số cho từng hành động bên trong. Cấu trúc chứa này cũng ghi nhận trạng thái kế tiếp cùng cờ `term` chỉ đánh dấu *terminated* chứ không bao giờ gộp *truncated*: theo nguyên tắc ở :numref:`sec_mdp`, một lượt bị cắt ngang chưa hề chạm tới trạng thái kết thúc. Vì mọi lượt trên mặt hồ ở đây đều tự kết thúc nên cờ này chỉ phát huy vai trò một khi các lượt chơi bị cắt ngang.

<!--en:5ac47bc4-->
Hàm `rollout` thu thập dữ liệu điền vào batch. Nó chơi trọn vẹn các lượt bằng bất kỳ chính sách nào viết theo giao thức hàm `policy(obs, rng) -> action` – cùng giao thức hành động với `evaluate` trong :numref:`sec_valueiter` – rồi nối thêm trạng thái, hành động, phần thưởng, trạng thái kế tiếp và cờ kết thúc của từng bước. Mọi yếu tố ngẫu nhiên của tác nhân đều rút từ bộ sinh số ngẫu nhiên NumPy `rng`, nên hạt giống cố định hoàn toàn mọi lượt chơi lấy mẫu.

<!--en:90526c54-->
Vòng lặp huấn luyện tái sử dụng `policy_step` từ :numref:`sec_imitation` để thực hiện một bước tối ưu hóa trên $\frac{1}{N}\sum_t w_t \log \pi_\theta(a_t \mid s_t)$ qua $N$ bước của một batch. Sao chép hành vi truyền $w_t = 1$, còn REINFORCE truyền lợi tức của lượt chơi chứa bước $t$. Bên trong, `policy_step` cực tiểu hóa dấu âm của tổng này – tức một *hàm mất mát đại diện* (surrogate loss) mà bản thân giá trị số của nó không phản ánh gì về chất lượng chính sách; chỉ có gradient của nó tại $\theta$ hiện hành, tức ước lượng gradient chính sách, mới mang ý nghĩa.

<!--en:7d7ef581-->
Có hai chi tiết khác biệt so với :eqref:`eq_reinforce`. Thứ nhất, `policy_step` chia cho tổng số bước $N$ thay vì số lượt chơi $n$, tương đương với việc chia ước lượng cho độ dài lượt trung bình của batch – một hệ số dao động nhẹ giữa các batch. Thứ hai, bộ tối ưu hóa được dùng là Adam với tốc độ học $0.1$ của `Policy.tabular` chứ không phải bước tăng đơn giản $\theta \leftarrow \theta + \eta\hat u$. Tăng gradient thuần túy bò rất chậm ở bất cứ nơi nào hành động có xác suất nhỏ vì theo :eqref:`eq_softmax_score` gradient theo độ ưu tiên mang chính xác suất đó làm thừa số nhân, trong khi Adam dịch chuyển mỗi tọa độ một lượng xấp xỉ tốc độ học của nó (bài tập :exref:`ex_policy-gradient-softmax-plateaus` đối chiếu hai phương pháp). Vòng lặp thu thập một batch mới, đánh trọng số từng bước bằng lợi tức lượt chơi tương ứng, cập nhật một bước rồi trả về lợi tức trung bình cùng tổng số bước của batch:

<!--en:41092905-->
Ta huấn luyện mười hai tác nhân xuất phát từ chính sách phân phối đều với hạt giống riêng cho từng tác nhân, rồi vẽ lợi tức trung bình của mỗi batch huấn luyện – một ước lượng của $J(\theta)$ – đối chiếu với mức trần $\gamma^5 \approx 0.774$ của lộ trình sáu bước:

<!--en:10013f4a-->
Đồ thị biểu diễn đường trung vị của mười hai lượt chạy cùng dải biên trải từ lượt chậm nhất đến lượt nhanh nhất. Đường trung vị khởi đầu nằm ngang bởi như trường hợp nhỏ nhất đã dự báo, phần lớn các batch đầu tiên không có lượt thành công nào và cho ước lượng bằng không. Ngay khi một batch chạm đích thành công, các hành động trong đó tăng xác suất, thành công xuất hiện dày hơn và lợi tức trung bình vọt lên nhanh chóng. Mọi lượt chạy đều tiệm cận đường trần nét đứt chỉ sau vài chục bước cập nhật và dừng lại thấp hơn mức trần đôi chút vì chính sách vẫn còn tính ngẫu nhiên nên thỉnh thoảng rẽ chệch khỏi lộ trình ngắn nhất. Ô tiếp theo hiển thị chính sách học được của tác nhân đầu tiên kèm hành động có xác suất cao nhất và giá trị xác suất tại từng ô:

<!--en:d00085a8-->
Chính sách tập trung xác suất vào một trong ba lộ trình ngắn nhất dẫn tới đích, tùy thuộc vào những lượt chơi nào tình cờ thành công trước tiên. Các hố băng và ô đích giữ nguyên phân phối đều vì không bao giờ có hành động nào được thực hiện tại đó. Những ô nằm ngoài lộ trình được chọn lưu giữ phần lớn độ ưu tiên tích lũy từ các lượt thành công buổi đầu từng đi ngang qua chúng. Chúng chỉ thay đổi khi có một lượt chơi đi lạc qua, điều ngày càng hiếm khi lộ trình chính đã định hình vững chắc; giữa các lần ghé thăm hiếm hoi ấy, quán tính động lượng của Adam kéo dài thay đổi cuối cùng thêm vài chục bước cập nhật rồi giữ nguyên tại chỗ. Toàn bộ vòng lặp không hề đụng tới hạt nhân chuyển tiếp: `rollout` chỉ ghi lại các trạng thái kế tiếp do bộ mô phỏng rút mẫu, còn bước cập nhật chỉ đọc trạng thái, hành động và lợi tức. Đây chính là sự triệt tiêu ở :numref:`subsec_pg-cancellation` đang phát huy tác dụng trong thực tế – điều mà tác vụ bộ kiểm chứng vốn không có hạt nhân chuyển tiếp không thể phô diễn được.

<!--en:33fb9e4b-->
## Định lý gradient chính sách

<!--en:c978f12f-->
REINFORCE nhân hàm điểm của mỗi hành động với lợi tức của toàn bộ quỹ đạo, bao gồm cả những phần thưởng đã thu từ trước khi hành động đó diễn ra. Một hành động không thể xoay chuyển những phần thưởng đã bỏ túi trong quá khứ, nên xét theo trung bình các phần thưởng ấy lẽ ra không được đóng góp gì. Định lý gradient chính sách :cite:`Sutton.McAllester.Singh.ea.2000` phát biểu chặt chẽ trực giác này, đồng thời viết lại gradient thành phép lấy trung bình trên các trạng thái mà chính sách ghé thăm thay vì trên toàn bộ quỹ đạo. Để phát biểu định lý, ta quy ước chuỗi Markov đứng yên tại trạng thái kết thúc với phần thưởng bằng không sau khi lượt chơi chấm dứt sao cho $s_t$ luôn xác định với mọi $t$. Ký hiệu $d^{\pi_\theta}_t(s) = \Pr(s_t = s)$ là phân phối của $s_t$ dưới chính sách $\pi_\theta$, và

<!--en:22311afe-->
là trung bình có chiết khấu theo thời gian của nó, gọi là *phân phối chiếm giữ trạng thái có chiết khấu* (discounted state-occupancy distribution). Thừa số $1-\gamma$ giúp tổng các trọng số $\gamma^t$ bằng một, nhờ đó $d^{\pi_\theta}_\gamma$ là một phân phối xác suất hợp lệ trên tập trạng thái.

<!--en:fa871d2e-->
### Phát biểu và chứng minh

<!--en:25143585-->
**Mệnh đề (định lý gradient chính sách).** *Đối với hàm mục tiêu $J(\theta) = \mathbb{E}_{s_0 \sim \mu_0} [V^{\pi_\theta}(s_0)]$,*

<!--en:8d37cafc-->
**Chứng minh.** Theo :eqref:`eq_pg_gradient` và tính chất triệt tiêu hạt nhân chuyển tiếp, ta có $\nabla_\theta J = \mathbb{E}\big[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, R(\tau)\big]$. Tại mỗi bước $t$, tách lợi tức thành tổng các phần thưởng trước thời điểm $t$ và tổng các phần thưởng tính từ $t$ trở đi. Các phần thưởng trước $t$ đã hoàn toàn cố định một khi tác nhân đứng tại $s_t$ trong khi $a_t$ lúc đó mới chuẩn bị được rút mẫu, mà hàm điểm của $a_t$ lại có kỳ vọng bằng không khi biết $s_t$: $\sum_a \pi_\theta(a \mid s)\nabla_\theta \log\pi_\theta(a\mid s) = \sum_a \nabla_\theta \pi_\theta(a\mid s) = \nabla_\theta 1 = 0$. Vì vậy các phần thưởng quá khứ đóng góp kỳ vọng bằng không. Đối với các phần thưởng từ bước $t$ trở đi, lấy kỳ vọng có điều kiện trên $(s_t, a_t)$: theo tính chất Markov, tổng chiết khấu kỳ vọng của chúng bằng $\gamma^t Q^{\pi_\theta}(s_t, a_t)$. Ta thu được dạng biểu diễn thứ nhất. Để suy ra dạng thứ hai, gom tổng theo $t$ dựa trên trạng thái được ghé thăm: với mọi hàm $f$, $\mathbb{E}\big[\sum_t \gamma^t f(s_t, a_t)\big] = \sum_s \sum_t \gamma^t d^{\pi_\theta}_t(s)\ \mathbb{E}_{a \sim \pi_\theta(\cdot\mid s)} f(s, a)$, rồi thay định nghĩa của $d^{\pi_\theta}_\gamma$ vào. Tại các trạng thái kết thúc thì $Q^{\pi_\theta} = 0$, nên mọi bước sau khi lượt chơi kết thúc đều không đóng góp gì. $\blacksquare$

<!--en:a089e776-->
### Hệ quả

<!--en:ab46ed47-->
Định lý trên dẫn tới ba hệ quả quan trọng. Thứ nhất, hàm điểm tại thời điểm $t$ chỉ cần nhân với các phần thưởng tính từ bước $t$ trở đi, bởi phép chứng minh đã loại bỏ phần thưởng trước đó như một nhiễu trung bình không; do vậy bộ ước lượng lược bỏ phần thưởng quá khứ giữ nguyên kỳ vọng mà thường có độ nhiễu thấp hơn hẳn. Thứ hai, gradient là trung bình lấy trên các trạng thái mà chính sách ghé thăm, được đánh trọng số theo tần suất và độ sớm của lần ghé thăm; bởi thế một trạng thái mà chính sách hiếm khi đặt chân tới sẽ nhận được rất ít gradient, và một batch không hề đi qua trạng thái đó sẽ gán cho hàng tham số của nó ước lượng bằng không tuyệt đối – đây chính là lý do các ô nằm ngoài lộ trình học được ở trên gần như đứng yên. Thứ ba, nhiều bản lập trình thực tế thường bỏ luôn thừa số $\gamma^t$ khỏi dạng biểu diễn thứ nhất. Thao tác lược bỏ này thay thế $d^{\pi_\theta}_\gamma$ bằng tần suất ghé thăm không chiết khấu, làm xê dịch tỷ trọng tương đối của các trạng thái xuất hiện muộn, và nhìn chung tạo ra một trường cập nhật không còn là gradient của bất kỳ hàm mục tiêu nào :cite:`Nota.Thomas.2020`. Bài tập :exref:`ex_policy-gradient-discount-that-implementations-drop` khảo sát chi tiết sự khác biệt này.

<!--en:7ccd180d-->
## Chi phí mẫu và những hạn chế

<!--en:b0b86ca3-->
### Yêu cầu dữ liệu theo chính sách

<!--en:ab017358-->
Bộ ước lượng trong :eqref:`eq_reinforce` lấy trung bình trên các quỹ đạo rút từ chính sách *hiện tại*. Chỉ sau một bước cập nhật, bộ tham số đã thay đổi và các quỹ đạo vừa thu thập không còn tuân theo phân phối $P(\tau;\theta)$ mới nữa. Những phương pháp chịu ràng buộc này được gọi là *theo chính sách* (on-policy), buộc phải thu thập một batch mới cho từng bước cập nhật. Ngược lại, Q-learning là phương pháp *ngoài chính sách* (off-policy): công thức cập nhật của nó học về chính sách tham lam từ các bước chuyển tiếp do bất kỳ chính sách hành vi nào tạo ra (:numref:`sec_qlearning`). Ta đếm lượng dữ liệu mà REINFORCE tiêu tốn tính theo số bước tương tác môi trường:

<!--en:c49c7657-->
Lợi tức trung bình của batch lần đầu chạm mốc $0.7$ – tức khoảng $90\%$ mức trần – sau từ 25 đến 50 bước cập nhật, tương ứng từ 3000 đến 7000 bước môi trường. Toàn bộ lượt chạy 256 bước cập nhật tiêu tốn khoảng 27 000 bước môi trường vì thuật toán vẫn tiếp tục thu thập batch mới ở từng vòng lặp rất lâu sau khi chính sách đã ngừng cải thiện. Trên cùng bản đồ này, Q-learning dạng bảng với $\alpha = 0.9$ tìm ra bảng tham lam về đích ở hầu hết mọi lượt chạy mà tổng cộng chỉ mất khoảng 3500 bước (:numref:`sec_qlearning`). Tái sử dụng một batch cho nhiều bước cập nhật liên tiếp là hướng khắc phục hiển nhiên, nhưng làm vậy mà không có phép hiệu chỉnh sẽ dẫn tới sai lệch nghiêm trọng (bài tập :exref:`ex_policy-gradient-breaking-policy-rule-purpose`).

<!--en:f19bfe1b-->
### Tính không chệch và phương sai

<!--en:47ab1d45-->
Giống như tác vụ bộ kiểm chứng, bài toán mặt hồ cho phép đối chiếu trực tiếp với gradient chính xác vì mô hình chuyển tiếp đã biết tường minh. Trong :numref:`sec_valueiter`, hàm giá trị của một chính sách là nghiệm của hệ phương trình tuyến tính $V^\pi = r_\pi + \gamma P_\pi V^\pi$, trong đó $P_\pi(s' \mid s) = \sum_a \pi(a \mid s) P(s' \mid s, a)$ và $r_\pi(s) = \sum_a \pi(a \mid s)\, r(s, a)$. Do đó hàm mục tiêu viết được thành

<!--en:996939ee-->
Mọi phần tử của $P_{\pi_\theta}$ và $r_{\pi_\theta}$ đều là hàm trơn theo $\theta$, nên lấy vi phân tự động xuyên qua bộ giải hệ tuyến tính cho ra chính xác $\nabla_\theta J$. Các hố băng và ô đích đều là trạng thái hấp thụ có phần thưởng bằng không trong `TabularMDP.from_gym`, nên hệ phương trình tuyến tính này đã tính trọn hiệu ứng kết thúc lượt chơi. Ta đóng băng một chính sách thăm dò `probe` ngay sau 16 bước cập nhật của lượt chạy ứng với hạt giống 3 – thời điểm đường cong học vừa bắt đầu leo dốc:

<!--en:4c00875a-->
Hàm `policy_objective` tính $J(\theta)$ theo :eqref:`eq_pg_exact_objective` từ bảng độ ưu tiên, hạt nhân `P[s, a, s']` và mảng thưởng `r[s, a]`, rồi hàm `grad` của framework lấy đạo hàm trực tiếp qua phép giải hệ. Ta tính $J$ cùng gradient chính xác của nó tại chính sách thăm dò:

<!--en:05409cb8-->
Chính sách thăm dò nằm lưng chừng giữa chính sách đều và mức trần tối ưu. Giờ ta giữ cố định $\theta$ và rút mẫu bộ ước lượng thật nhiều lần. Hàm `tabular_score` cộng dồn các vector điểm có trọng số $w_t\,(e_{a_t} - \pi_\theta(\cdot \mid s_t))$ của một batch vào đúng hàng trạng thái tương ứng theo :eqref:`eq_softmax_score`. Hàm `reinforce_estimate` dùng nó để tính một lần rút mẫu của :eqref:`eq_reinforce` giống hệt cách `verifier_step` làm: mỗi bước được nhân trọng số bằng lợi tức lượt chơi chứa nó rồi chia tổng cho $n$. Với mỗi kích thước batch $n$, ta rút năm mươi ước lượng độc lập và in ra ba con số chuẩn hóa theo $\|\nabla_\theta J\|$: sai số căn trung bình bình phương của một lần rút, sai số của trung bình năm mươi lần rút, và mức sai số kỳ vọng mà một bộ ước lượng không chệch để lại trong trung bình đó – tức con số thứ nhất chia cho $\sqrt{50}$:

<!--en:df10ab1e-->
Tại $n = 4$, một lần rút đơn lẻ lệch vượt quá ba lần độ dài của chính vector gradient mà nó đang ước lượng, thậm chí một số lần rút còn bằng không do chẳng có lượt nào trong batch về tới đích. Sai số giảm đi một nửa mỗi khi kích thước $n$ tăng gấp bốn – đúng quy luật $1/\sqrt n$ của trường hợp nhỏ nhất. Ở mọi giá trị $n$, trung bình của năm mươi lần rút chỉ lệch đúng tầm của một bộ ước lượng không chệch nên phép thử không phát hiện độ chệch nào; bài tập :exref:`ex_policy-gradient-testing-unbiasedness` đẩy số lần rút lên lớn hơn rất nhiều để phơi bày những độ chệch nhỏ nếu có.

<!--en:f82d046d-->
### Vùng phẳng và sự hội tụ

<!--en:6430a96e-->
Hàm mục tiêu không phải là hàm lõm theo $\theta$. Ngay từ trường hợp nhỏ nhất, $J = p$ đã là hàm logistic của $\theta_1 - \theta_2$ với hai đuôi duỗi phẳng ở hai đầu. Phép tăng gradient trên một hàm không lõm nhìn chung có thể bị kẹt tại một điểm dừng kém chất lượng. Riêng đối với chính sách softmax dạng bảng thì điều đó không xảy ra: không tồn tại điểm dừng dưới tối ưu nào, và tăng gradient chính xác với cỡ bước đủ nhỏ chắc chắn hội tụ về chính sách tối ưu khi phân phối xuất phát gán xác suất dương cho mọi trạng thái :cite:`Agarwal.Kakade.Lee.ea.2021,Mei.Xiao.Szepesvari.ea.2020`. Tuy vậy, tốc độ hội tụ vẫn có thể rất chậm. Ở đâu hành động tốt hơn tại một trạng thái đang có xác suất quá nhỏ, gradient theo độ ưu tiên của nó mang chính xác suất nhỏ ấy làm nhân tử nên quá trình tăng gradient bò rề rà qua vùng phẳng, và người ta đã chỉ ra những MDP mà tăng gradient softmax chính xác cần số bước tăng theo hàm mũ của số trạng thái :cite:`Li.Wei.Chi.ea.2021`.

<!--en:ad72a7f9-->
Các bước cập nhật lấy mẫu với cỡ bước cố định còn kéo theo một rủi ro thứ hai. Vài batch ăn may liên tiếp có thể đẩy chính sách tại một trạng thái nào đó trở nên gần như tất định vào một hành động kém hơn, để rồi sau đó gradient cần thiết nhằm đảo ngược lựa chọn sai lầm ấy lại bé li ti khiến lượt chạy bị khóa chặt trong thời gian rất dài :cite:`Mei.Dai.Xiao.ea.2021`. Trên mặt hồ êm, cả mười hai lượt chạy đều về đích sát mức trần trong phạm vi vài phần trăm; nhưng trên mặt băng trơn, cùng công thức đó lại dừng ở những mức rất khác nhau tùy hạt giống, có lượt thấp hơn hẳn mức tối ưu – và bài tập :exref:`ex_policy-gradient-softmax-plateaus` sẽ lý giải nguyên nhân.

<!--en:d8e2142c-->
Đến đây ta đã biết cách cải thiện một chính sách chỉ từ các lượt thử và phần thưởng của chính nó mà không cần mô hình chuyển tiếp, không cần chuyên gia và cũng không cần bảng giá trị; đồng thời trên tác vụ bộ kiểm chứng, phép cập nhật này đã mang đúng hình hài của khâu hậu huấn luyện mô hình ngôn ngữ: mỗi câu trả lời là một quỹ đạo và phần thưởng chỉ đến ở cuối câu. Ước lượng thu được đúng xét theo trung bình, nhưng tại chính sách thăm dò với bốn lượt chơi mỗi batch, một lần rút mẫu lệch tới hơn ba lần độ dài gradient thực và mọi lượt thất bại đều không đóng góp thông tin nào. :numref:`sec_baselines` sẽ đặt câu hỏi có thể gọt bỏ bao nhiêu phần nhiễu trong đó mà không làm xê dịch giá trị kỳ vọng.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:9ebc28cf-->
Các phương pháp gradient chính sách cải thiện trực tiếp chính sách tham số hóa $\pi_\theta$ bằng phép tăng gradient trên lợi tức kỳ vọng $J(\theta)$. Thủ thuật đạo hàm loga viết $\nabla_\theta J$ thành trung bình trên chính các quỹ đạo của chính sách giữa tích lợi tức với hàm điểm của quỹ đạo; hạt nhân chuyển tiếp tự triệt tiêu khỏi hàm điểm nên có thể ước lượng gradient từ các lượt chơi lấy mẫu mà không cần biết mô hình môi trường. REINFORCE đánh trọng số hàm điểm của mọi hành động bằng lợi tức của lượt chơi chứa nó – tức công thức cập nhật của sao chép hành vi khi thay trọng số đơn vị bằng lợi tức. Trên tác vụ bộ kiểm chứng cũng như mặt hồ băng êm, ước lượng này khớp với gradient chính xác xét theo trung bình, nhưng trên mặt hồ một batch nhỏ bị lệch tới vài lần độ dài gradient thực và sai số chỉ co lại chậm chạp theo tốc độ $1/\sqrt n$. Định lý gradient chính sách chỉ ra rằng những phần thưởng thu được trước thời điểm ra hành động chỉ đóng góp nhiễu thuần túy; đồng thời mỗi bước cập nhật đều đòi hỏi một batch dữ liệu mới thu thập từ chính sách hiện hành.

<!--en:2294243a-->
## Bài tập

<!--en:87bbf6a5-->
1. **Động lực phụ thuộc tham số.** Phép suy diễn trong :numref:`subsec_pg-cancellation` giả định các xác suất chuyển tiếp không phụ thuộc vào $\theta$. Một hệ thống gợi ý vi phạm giả định này khi người dùng càng nhìn thấy một mặt hàng nhiều lần thì càng ít nhấp chuột vào nó hơn.
    1. Giả sử động lực chuyển tiếp có dạng $P_\theta(s_{t+1} \mid s_t, a_t)$. Hãy thực hiện lại phép tính $\nabla_\theta \log P(\tau; \theta)$ và chỉ ra số hạng không còn tự triệt tiêu nữa. Tác nhân cần phải biết thông tin gì mới tính được số hạng đó?
    1. Trong mô hình một bước, hệ thống gợi ý hiển thị mặt hàng 1 với xác suất $\pi_\theta(1) = \sigma(\theta)$ và mặt hàng 0 trong trường hợp ngược lại, với $\sigma$ là hàm logistic. Mặt hàng 1 khi được hiển thị sẽ được nhấp chuột với xác suất $1 - \sigma(\theta)$, mặt hàng 0 không bao giờ được nhấp, và mỗi lượt nhấp mang về phần thưởng $1$. Hãy tính $J(\theta)$ cùng đạo hàm $\mathrm{d}J/\mathrm{d}\theta$. Hãy đối chiếu đạo hàm này với kỳ vọng của ước lượng REINFORCE trong :eqref:`eq_reinforce` vốn bỏ qua số hạng động lực kia. Thuật toán tăng gradient đơn giản sẽ hội tụ về đâu khi chạy theo từng công thức trong hai công thức đó?
   :exlabel:`ex_policy-gradient-parameter-dependent-dynamics`

<!--en:a1353787-->
1. [code] **Phần thưởng thưa.** Trường hợp nhỏ nhất trong bài gồm một trạng thái, hai hành động với phần thưởng $1$ cho hành động 1 và $0$ cho hành động 2 cùng $p = \pi_\theta(1)$; ước lượng một mẫu có độ lệch chuẩn gấp $\sqrt{(1-p)/p}$ lần kỳ vọng của nó. Trên mặt hồ, đại lượng tương tự là xác suất $p_0 \approx 0.014$ để một lượt chơi dưới chính sách đều về tới đích – con số mà :numref:`subsec_vi_slippery_ice` tính được bằng đánh giá chính sách tại $\gamma = 1$.
    1. Một batch không có lượt thành công nào cho ước lượng bằng không, khi đó `policy_step` giữ nguyên bảng toàn số không nên chính sách vẫn phân phối đều cho tới tận lần thành công đầu tiên. Số bước cập nhật tính đến hết bước đầu tiên cho ước lượng khác không tuân theo phân phối xác suất nào, và kỳ vọng của nó bằng bao nhiêu đối với các batch gồm 16 lượt chơi? Hãy ghi lại con số đó trên từng lượt trong mười hai lượt huấn luyện rồi đối chiếu với dự đoán lý thuyết cũng như đoạn nằm ngang ở đầu đường cong học.
    1. Hãy chứng minh trung bình của $n$ ước lượng một mẫu độc lập có độ lệch chuẩn gấp $\sqrt{(1-p)/(np)}$ lần kỳ vọng. Cần bao nhiêu lượt chơi mỗi batch để độ lệch chuẩn bằng đúng kỳ vọng tại $p = p_0$? Đáp số thay đổi thế nào khi quá trình huấn luyện nâng dần xác suất thành công lên?
   :exlabel:`ex_policy-gradient-sparse-rewards`

<!--en:294f3897-->
1. [code] **Định lý viết trên bảng.** ● Đối với chính sách softmax dạng bảng, ký hiệu $\rho_\gamma(s) = \sum_{t \geq 0} \gamma^t d^{\pi_\theta}_t(s)$ là số lần ghé thăm có chiết khấu tại trạng thái $s$, sao cho $d^{\pi_\theta}_\gamma = (1 - \gamma)\rho_\gamma$ trong :eqref:`eq_pg_theorem`.
    1. Hãy kết hợp dạng phân phối chiếm giữ của :eqref:`eq_pg_theorem` với :eqref:`eq_softmax_score` để chứng minh rằng
       $$\frac{\partial J}{\partial \theta_{s,a'}} = \rho_\gamma(s)\, \pi_\theta(a' \mid s) \big( Q^{\pi_\theta}(s,a') - V^{\pi_\theta}(s) \big).$$
    1. Theo bài tập :exref:`ex_value-iter-linear-system`b trong :numref:`sec_valueiter`, $\rho_\gamma^\top$ chính là hàng ứng với $s_0$ của ma trận nghịch đảo $(I - \gamma P_{\pi_\theta})^{-1}$. Hãy tính $\rho_\gamma$, $V^{\pi_\theta}$ và $Q^{\pi_\theta}$ tại bộ tham số của `probe` bằng cách giải hệ tuyến tính với `mdp.P` và `mdp.r`, lắp vào công thức trên rồi so sánh kết quả với `g_exact`.
    1. Trên mặt băng trơn, lệnh điều khiển $a$ đưa tác nhân đi theo hướng $a$ hoặc trượt sang một trong hai hướng vuông góc với xác suất $1/3$ cho mỗi hướng. Hãy chứng minh rằng tại chính sách phân phối đều, cả hai bản đồ sinh ra cùng một chuỗi Markov nên có chung $\rho_\gamma$ và $V$, đồng thời $Q(s, a)$ trên băng trơn thỏa mãn $Q_\textrm{slip}(s,a) - V(s) =
       -\tfrac{1}{3}\big(Q_\textrm{calm}(s, \bar a) - V(s)\big)$ với $\bar a$ là lệnh ngược hướng với $a$. Từ đó hãy kết luận gradient chính xác tại $\theta = 0$ trên băng trơn có độ dài bằng đúng một phần ba trên băng êm, và kiểm chứng lại bằng `policy_objective` trên cả hai bảng chuyển tiếp.
   :exlabel:`ex_policy-gradient-theorem-table`

<!--en:695b3000-->
1. [code] **Tái sử dụng một batch.** ● Hãy sửa `train_reinforce_tabular` để gọi `policy_step` lặp lại $k$ lần trên mỗi batch mà không kèm bất kỳ phép hiệu chỉnh nào ứng với $k \in \{1, 2, 5, 20\}$. Ký hiệu $\theta_\textrm{old}$ là bộ tham số đã dùng để thu thập batch đó.
    1. Trên mặt hồ êm, hãy ghi nhật ký lợi tức trung bình của batch cùng giá trị trung bình và giá trị lớn nhất trên toàn batch của tỷ số $\pi_\theta(a_t \mid s_t) / \pi_{\theta_\textrm{old}}(a_t \mid s_t)$ ngay sau bước thứ $k$ (dùng `log_prob_np` để tính cho cả hai chính sách). Mỗi giá trị $k$ cần bao nhiêu bước môi trường trước khi lợi tức trung bình của batch chạm mốc $0.7$, và tỷ số xác suất kia phình lớn tới mức nào?
    1. Khi $k$ tăng lớn, các bước cập nhật tiến dần tới điểm cực đại hóa hàm đại diện $\sum_t w_t \log \pi_\theta(a_t \mid s_t)$ trên batch cố định, với $w_t$ là lợi tức của lượt chơi chứa bước $t$. Hãy tìm chính sách dạng bảng đạt cực đại dưới dạng nghiệm đóng và dùng nó để giải thích kết quả ở ý a.
    1. Hãy so sánh $k = 1$ với $k = 20$ trên bản đồ băng trơn (`is_slippery=True`) thông qua giá trị $J(\theta)$ cuối cùng được tính theo :eqref:`eq_pg_exact_objective` từ bảng chuyển tiếp băng trơn. Mỗi lượt chạy chỉ mất vài giây. Hãy dùng công thức nghiệm đóng ở ý b để giải thích sự khác biệt so với mặt hồ êm.
   :exlabel:`ex_policy-gradient-breaking-policy-rule-purpose`

<!--en:1c0a1669-->
1. [code] **Kiểm định tính không chệch.** ● Phép thử năm mươi lần rút trong bài không thể phát hiện độ chệch nhỏ hơn mức nhiễu của năm mươi mẫu. Một phép kiểm định sắc bén hơn lấy trung bình trên $M$ ước lượng: với bộ ước lượng không chệch, sai số của trung bình cộng tiếp tục co nhỏ mãi khi $M$ tăng, trong khi với bộ ước lượng chệch đường sai số sẽ đi ngang tại mức độ chệch.
    1. Tại bộ tham số của `probe`, hãy rút $M = 25{,}600$ ước lượng bằng `reinforce_estimate` ở cỡ mẫu $n = 1$. Hãy vẽ đồ thị sai số của trung bình trượt chuẩn hóa theo $\|$`g_exact`$\|$ theo biến $M$ trên hệ trục logarit và giải thích hệ số góc của đường cong.
    1. Hãy lặp lại phép đo khi dựng lại môi trường với `max_episode_steps` hạ xuống còn $20$ và $10$ rồi truyền vào `reinforce_estimate` sao cho `rollout` kết thúc một số lượt chơi do cắt ngang. Mỗi đường cong dừng lại đi ngang ở mức nào? Các ước lượng bị cắt ngang đó là ước lượng không chệch cho gradient của hàm mục tiêu nào?
   :exlabel:`ex_policy-gradient-testing-unbiasedness`

<!--en:3ea06591-->
1. **Vùng phẳng softmax.** ● Xét bài toán một trạng thái với hai hành động có phần thưởng $1$ và $0$, cùng độ ưu tiên khởi tạo $\theta = (0, L)$ với $L > 0$ sao cho hành động tốt hơn bắt đầu với xác suất nhỏ $1/(1 + e^L)$. Đây là dạng tối giản nhất của hiện tượng vùng phẳng nêu tại :numref:`subsec_pg-nonconcavity`.
    1. Hãy chứng minh $J$ chỉ phụ thuộc vào $\theta$ thông qua hiệu số $x = \theta_1 - \theta_2$ dưới dạng $J = \sigma(x)$ với $\sigma$ là hàm logistic, từ đó kết luận $J$ không phải hàm lõm.
    1. Hãy chứng minh một bước tăng gradient đơn giản với cỡ bước $\eta$ làm tăng $x$ thêm $2\eta\, \sigma(x)(1 - \sigma(x))$. Xấp xỉ quá trình này bằng một phương trình vi phân, hãy chỉ ra rằng để đi từ $x = -L$ tới $\pi_\theta(1) = 1/2$ cần xấp xỉ $e^L / (2\eta)$ bước khi $L$ lớn.
    1. Khi nhận cùng các gradient chính xác ấy, bộ tối ưu Adam dịch chuyển mỗi tọa độ xấp xỉ một lượng bằng tốc độ học $\eta$ ở mỗi bước chừng nào dấu của gradient chưa đổi. Hãy ước tính số bước mà Adam cần và đối chiếu với đáp số ở ý b tại $L = 10$ và $\eta = 0.1$. Phép so sánh này gợi ý điều gì về lý do sử dụng Adam trong `Policy.tabular`?
    1. [code] Hãy chạy `train_reinforce_tabular` trong 1024 bước cập nhật trên bản đồ băng trơn với nhiều hạt giống khác nhau và tính $J(\theta)$ cuối kỳ theo :eqref:`eq_pg_exact_objective`. Ở một lượt chạy kết thúc thấp hơn hẳn $V^*(s_0)$, chính sách cuối cùng trở nên gần như tất định tại những trạng thái nào và khóa vào những hành động nào? Hãy tính $\|\nabla_\theta J\|$ tại đó cũng như tại điểm xuất phát đều. Bộ tham số $\theta$ cuối cùng có phải là điểm dừng không? Hãy chạy tăng gradient chính xác xuất phát từ đó và xuất phát từ $\theta = 0$, rồi liên hệ kết quả quan sát được với hai ý b và c.
   :exlabel:`ex_policy-gradient-softmax-plateaus`

<!--en:04ec64f2-->
1. [code] **Thừa số chiết khấu bị lược bỏ.** ●● Nhiều bản lập trình thực tế bỏ qua thừa số $\gamma^t$ trong dạng quỹ đạo của :eqref:`eq_pg_theorem`, dẫn tới trường cập nhật

   $$F(\theta) = \mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \Big[ \sum_{t \geq 0} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\ Q^{\pi_\theta}(s_t, a_t) \Big].$$

   :citet:`Nota.Thomas.2020` chứng minh rằng $F$ không nhất thiết là gradient của bất kỳ hàm số nào, đồng thời xây dựng một MDP mà trên đó các bước cập nhật chính xác dọc theo $F$ đẩy chính sách về thẳng chính sách tệ nhất có thể. Các ý dưới đây kiểm chứng phát hiện thứ nhất trên FrozenLake rồi dựng một MDP nhỏ mà tại đó đi theo hướng $F$ làm giảm $J$ – điểm khởi đầu của phát hiện thứ hai.
    1. Làm tương tự bài tập :exref:`ex_policy-gradient-theorem-table`a, hãy chứng minh rằng

       $$F_{s,a'}(\theta) = \rho_1(s)\, \pi_\theta(a' \mid s) \big( Q^{\pi_\theta}(s,a') - V^{\pi_\theta}(s) \big),$$

       trong đó $\rho_1(s) = \sum_{t \geq 0} \Pr(s_t = s,\ t < T)$ là số lần ghé thăm kỳ vọng tại trạng thái $s$ trước khi lượt chơi kết thúc. Hãy tính $\rho_1$ bằng cách giải hệ tuyến tính sau khi đã gán về không các hàng ứng với trạng thái kết thúc trong ma trận chuyển tiếp của chính sách.
    1. Ma trận Jacobi của một trường gradient khả vi liên tục chính là ma trận Hesse nên bắt buộc phải đối xứng. Hãy tính ma trận Jacobi $DF$ tại bảng không và tại bộ tham số của `probe` bằng vi phân tự động, rồi báo cáo tỷ số $\|DF - DF^\top\| / \|DF\|$ theo chuẩn Frobenius. Hãy chạy cùng phép kiểm tra trên $\nabla_\theta J$ để làm mẫu đối chứng.
    1. Hãy đo cosin góc giữa $F$ và $\nabla_\theta J$ tại hai điểm trên, đồng thời nêu một lý do thực tiễn giải thích vì sao nhiều thư viện vẫn chấp nhận dùng $F$.
    1. Hãy chứng minh $F(\theta)^\top \nabla_\theta J(\theta) \geq 0$ đối với chính sách softmax dạng bảng tại mọi $\theta$, nghĩa là một bước tiến đủ nhỏ dọc theo $F$ không bao giờ làm giảm $J$ trên FrozenLake. Sau đó hãy xây dựng một MDP theo lượt cỡ nhỏ trong đó một tham số duy nhất điều khiển chung chính sách tại hai trạng thái được đi qua nối tiếp nhau, kèm một giá trị $\theta$ mà tại đó $F(\theta)\, \mathrm{d}J/\mathrm{d}\theta < 0$.
   :exlabel:`ex_policy-gradient-discount-that-implementations-drop`

<!--en:d3d8dcd9-->
[Thảo luận](https://d2l.discourse.group/t/36798)

<!--en:64a6a941-->
Gradient chính sách và REINFORCE<br>**độ ưu tiên softmax và hàm điểm · thủ thuật đạo hàm loga · triệt tiêu hạt nhân · REINFORCE · định lý gradient chính sách · phương sai theo chính sách**

<!--en:2e41d95c-->
::: {.slide title="Học chính sách trực tiếp từ lợi tức các lượt chơi"}

<!--en:b0445376-->
[Động lực và mô hình tư duy]{.kicker}

<!--en:423fc5cc-->
- **Từ trọng số sao chép sang trọng số lợi tức:** Sao chép hành vi tăng gradient trên $\frac{1}{N}\sum_t w_t \log \pi_\theta(a_t \mid s_t)$ với $w_t = 1$ trên dữ liệu chuyên gia; REINFORCE tự chạy chính $\pi_\theta$ và đặt $w_t = R(\tau)$.

<!--en:74d22bcc-->
- **Phát kiến của Williams (1992):** Đánh trọng số hàm điểm $\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ của mỗi hành động lấy mẫu bằng $R(\tau)$ cho ra gradient ngẫu nhiên không chệch của $J(\theta) = \mathbb{E}[R(\tau)]$.

<!--en:81b6237c-->
::: {.slide title="Độ ưu tiên softmax và hàm điểm"}

<!--en:8507060c-->
[Lấy đạo hàm một chính sách ngẫu nhiên]{.kicker}

<!--en:e2aebfbd-->
Vì chính sách $\mathrm{argmax}$ tất định có gradient bằng không hầu khắp nơi và nhảy bậc gián đoạn, các phương pháp gradient chính sách tham số hóa một chính sách ngẫu nhiên trơn $\pi_\theta(a \mid s)$:

<!--en:99fa7700-->
- **Vector điểm $\nabla_\theta \log \pi_\theta(a \mid s)$:** Tại trạng thái $s$, gradient bằng $\mathbf{e}_a - \pi_\theta(\cdot \mid s)$ – nâng độ ưu tiên của hành động được chọn thêm $1 - \pi_\theta(a \mid s)$ và hạ độ ưu tiên của mọi hành động khác theo tỷ lệ thuận với xác suất hiện hành của chúng.

<!--en:5be8ce5e-->
- **Tổng hàng bằng không:** Vì $\sum_{a'} (\mathbf{1}(a' = a) - \pi_\theta(a' \mid s)) = 0$, hàm điểm trực giao với mọi phép dịch hằng số trên từng hàng.

<!--en:fd7a3d0e-->
::: {.slide title="Trường hợp nhỏ nhất: phần thưởng hiếm kéo theo phương sai cao"}

<!--en:627804ee-->
[Độ chệch và phương sai của bộ ước lượng một trạng thái]{.kicker}

<!--en:d061d047-->
- **Không chệch nhưng gai nhọn:** Với xác suất $p$, hành động $1$ trả về ước lượng $1 - p$; với xác suất $1 - p$, hành động $2$ trả về $0$.

<!--en:944a00b9-->
- **Độ lệch chuẩn tương đối $\sqrt{(1 - p)/p}$:** Tại $p \approx 0.014$ trên FrozenLake, nhiễu của một lượt chơi đơn lẻ gấp $8.4\times$ gradient thực.

<!--en:b8602f4a-->
::: {.slide title="Xác suất quỹ đạo và thủ thuật đạo hàm loga"}

<!--en:deb34594-->
[Lấy đạo hàm xuyên qua phép lấy kỳ vọng]{.kicker}

<!--en:385fdd82-->
- **Thủ thuật đạo hàm loga ($\nabla_\theta P = P\,\nabla_\theta \log P$):** Nhân và chia cho $P(\tau; \theta)$ biến $\nabla_\theta \sum_\tau P(\tau; \theta)R(\tau)$ trở lại thành kỳ vọng có thể lấy mẫu $\mathbb{E}_{\tau \sim P}[R(\tau)\,\nabla_\theta \log P(\tau; \theta)]$.

<!--en:fe8778b4-->
::: {.slide title="Vì sao hạt nhân chuyển tiếp chưa biết tự triệt tiêu"}

<!--en:e351748a-->
[Sự triệt tiêu không dùng mô hình]{.kicker}

<!--en:b242f332-->
Lấy logarit của tích xác suất quỹ đạo $P(\tau; \theta)$ biến nó thành một tổng mà trong đó chỉ các số hạng chính sách mới phụ thuộc vào $\theta$:

<!--en:de9d12e3-->
- **Ước lượng gradient không dùng mô hình:** Động lực môi trường $P(s_{t+1} \mid s_t, a_t)$ chi phối những quỹ đạo nào được rút mẫu, nhưng đạo hàm của chúng theo $\theta$ đồng nhất bằng không.

<!--en:2024699c-->
::: {.slide title="Bộ ước lượng REINFORCE và trực giác hình học"}

<!--en:d8cf329d-->
[Gradient chính sách Monte Carlo]{.kicker}

<!--en:c44ab3eb-->
Lấy trung bình $R(\tau)\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ qua $n$ quỹ đạo lấy mẫu $\tau_1, \ldots, \tau_n$ cho ra bộ ước lượng **REINFORCE** của Williams:

<!--en:f69a7b68-->
- **Minh họa Gauss 1 bước:** Với $\pi_\theta(a) = \mathcal{N}(a; \mu, 1)$, hàm điểm là $\partial_\mu \log \pi_\theta(a) = a - \mu$.

<!--en:088f8b7c-->
- **Lực kéo có trọng số phần thưởng:** Mỗi hành động lấy mẫu $a_i$ kéo $\mu$ về phía $a_i$ tỷ lệ với $R(a_i)$, dịch $\mu$ từ $0$ lên $0.32$ sau 12 mẫu (gradient chính xác là $0.52$).

<!--en:15c2166b-->
::: {.slide title="REINFORCE trên tác vụ bộ kiểm chứng"}

<!--en:140a50c6-->
[Hậu huấn luyện mô hình ngôn ngữ một bước]{.kicker}

<!--en:e34f39a5-->
Trên `VerifierTask` (4 prompt, 9 câu trả lời), mỗi quỹ đạo là một câu trả lời đơn lẻ $y \sim \pi_\theta(\cdot \mid x)$, và `verifier_step` lấy trung bình $K$ vector điểm có trọng số phần thưởng $\mathbf{e}_y - \pi_\theta(\cdot \mid x)$ cho mỗi prompt:

<!--en:5c9eac0b-->
- **Móc đánh trọng số linh hoạt:** Truyền `weighting = lambda r: r` thực thi REINFORCE nguyên bản; trong §{sec_baselines}, truyền phần thưởng chuẩn hóa theo nhóm sẽ biến chính hàm này thành GRPO.

<!--en:7c97a577-->
::: {.slide title="Kiểm chứng tính không chệch trên tác vụ bộ kiểm chứng"}

<!--en:b8503742-->
[Ước lượng lấy mẫu so với gradient chính xác chín số hạng]{.kicker}

<!--en:d781f7f7-->
Đối chiếu $10{,}000$ ước lượng nhóm độc lập cỡ $K = 16$ với gradient chính xác 9 số hạng $\nabla_{\theta_x} J_x = \sum_y \pi_\theta(y \mid x)r(x, y)(\mathbf{e}_y - \pi_\theta(\cdot \mid x))$ xác nhận công thức phương sai lý thuyết:

<!--en:a1a57a15-->
- **Khớp chính xác với $\sqrt{(1-p)/(Kp)}$:** Tại $p \approx 1/8$ và $K = 16$, một ước lượng nhóm có sai số tương đối quân phương $\sqrt{7 / 16} = 0.66$, và lấy trung bình $M$ nhóm kéo sai số co nhỏ theo quy luật $0.66/\sqrt{M}$ (một trung bình đơn lẻ có thể vọt lên gấp khoảng hai lần mức đó) mà không hề có sàn độ chệch.

<!--en:a534dee4-->
- **Prompt vô nghiệm nhận gradient bằng không:** Trên `8*8` và `9*9` ($r = 0$ cho mọi ứng viên), $100\%$ các nhóm đều sinh ra $\hat{u} = \mathbf{0}$.

<!--en:44ba988c-->
::: {.slide title="Lập trình REINFORCE theo lượt trên FrozenLake"}

<!--en:deaa8662-->
[Gom batch lượt chạy và tăng gradient trên mất mát đại diện]{.kicker}

<!--en:a86d8671-->
`train_reinforce_tabular` thu thập $n = 16$ lượt chơi hoàn chỉnh vào một `Batch` phẳng, nhân bản lợi tức $R(\tau_i)$ của từng lượt ra khắp các bước của nó qua `batch.per_step(R)` rồi gọi `d2l.policy_step`:

<!--en:4ba31ea3-->
- **Vì sao thử trên băng êm trước:** Ở điểm xuất phát đều, băng trơn làm suy giảm khả năng điều hướng của mỗi hành động đi $1/3$, kéo $\|\nabla_\theta J\|$ co ngắn ba lần và đòi hỏi batch lớn gấp $9\times$ để đạt cùng tỷ số tín hiệu trên nhiễu.

<!--en:127fa4ff-->
::: {.slide title="Quỹ đạo huấn luyện và lưới chính sách học được" layout="tight"}

<!--en:b47186a7-->
[Từ khám phá phẳng đến lộ trình ngắn nhất tất định]{.kicker}

<!--en:4408ef86-->
Huấn luyện 12 hạt giống của `Policy.tabular(16, 4)` qua 256 bước cập nhật trên FrozenLake băng êm cho thấy đường cong chữ S đặc trưng của học gradient chính sách:

<!--en:bab91dd8-->
- **Thoát khỏi vùng phẳng ban đầu:** Các batch đầu phần lớn thất bại ($\hat{u} = \mathbf{0}$); ngay khi một batch chạm đích, Adam khuếch đại 6 hành động đó và khóa chặt vào một trong các lộ trình ngắn nhất dài 6 nước đi ($\gamma^5 \approx 0.774$).

<!--en:148f264f-->
::: {.slide title="Định lý gradient chính sách"}

<!--en:854a8a69-->
[Tính nhân quả và phân phối chiếm giữ trạng thái có chiết khấu]{.kicker}

<!--en:e6c17e94-->
- **Triệt tiêu theo tính nhân quả:** Các phần thưởng quá khứ $r_{<t}$ đã cố định tại $s_t$ trong khi $\mathbb{E}_{a_t}[\nabla_\theta \log \pi_\theta(a_t \mid s_t)] = \mathbf{0}$.

<!--en:343ca8de-->
- **Đánh trọng số theo mức chiếm giữ trạng thái:** Co giãn cập nhật tại $s$ theo $d_\gamma^{\pi_\theta}(s) = (1-\gamma)\sum_{t \geq 0} \gamma^t \Pr(s_t = s)$.

<!--en:c1e56a51-->
::: {.slide title="Chi phí mẫu của việc thu thập dữ liệu theo chính sách"}

<!--en:ffe7c45f-->
[Vì sao REINFORCE cần các lượt chơi mới ở mọi bước]{.kicker}

<!--en:c64ff3a7-->
Vì kỳ vọng $\mathbb{E}_{\tau \sim P(\cdot; \theta)}$ được lấy dưới bộ tham số $\theta$ *hiện tại*, các quỹ đạo cũ lập tức trở nên lỗi thời ngay sau một bước cập nhật tham số:

<!--en:61eb1b37-->
- **Thuế mẫu theo chính sách:** Chạm lợi tức batch $0.70$ mất trung vị $32$ lần cập nhật ($4{,}313$ bước), và 256 lần cập nhật ngốn $\approx 27{,}000$ bước – so với chỉ $\approx 3{,}500$ bước của Q-learning ngoài chính sách trên cùng mặt hồ êm.

<!--en:6476c0b5-->
::: {.slide title="Gradient chính sách chính xác qua bộ giải tuyến tính khả vi"}

<!--en:69cbf500-->
[Mốc chuẩn đối chiếu trên FrozenLake]{.kicker}

<!--en:581a899e-->
Vì $J(\theta) = V^{\pi_\theta}(s_0) = [(I - \gamma P_{\pi_\theta})^{-1}r_{\pi_\theta}]_{s_0}$ là hàm hữu tỷ trơn theo $\theta$, ta có thể lấy vi phân xuyên qua `linalg.solve` để thu gradient chính xác $\nabla_\theta J(\theta)$:

<!--en:0a770f6d-->
- **Chính sách thăm dò đóng băng:** Sau 16 bước cập nhật của hạt giống 3, chính sách thăm dò đạt $J(\theta) = 0.313$ (nằm khoảng giữa mức $0.008$ của chính sách đều và mức trần $0.774$), làm điểm mốc đo nhiễu bộ ước lượng.

<!--en:d8a526b8-->
::: {.slide title="Đo phương sai của REINFORCE so với gradient chính xác của J"}

<!--en:0d4983c6-->
[Quy luật tỷ lệ 1/sqrt(n)]{.kicker}

<!--en:b436f8f8-->
Rút 50 ước lượng batch REINFORCE độc lập tại chính sách thăm dò đóng băng ứng với các cỡ batch $n \in \{4, 16, 64\}$ giúp định lượng mức nhiễu khổng lồ của cách đánh trọng số bằng lợi tức thô:

<!--en:da96fc11-->
- **Nhiễu xấp xỉ bốn lần độ dài gradient tại $n = 4$:** Một lần rút 4 lượt chơi lệch khỏi $\nabla_\theta J$ tới **$3.85\times$ chuẩn của gradient** (và $3/50$ số batch bằng không hoàn toàn); nhân bốn $n$ giúp giảm khoảng một nửa sai số ($3.85 \to 1.78 \to 0.96$), trong khi trung bình của 50 lần rút khớp với $\textrm{one}/\sqrt{50}$, xác nhận độ chệch bằng không.

<!--en:98fdb748-->
::: {.slide title="Tính không lõm, vùng phẳng softmax và hiện tượng khóa sớm"}

<!--en:7507dbc1-->
[Địa hình tối ưu hóa của gradient chính sách]{.kicker}

<!--en:6671bdc4-->
Dù $J(\theta)$ không lõm theo $\theta$ (ngay với 1 trạng thái và 2 hành động, $J(\theta) = \sigma(\theta_1 - \theta_2)$ đã có hai đuôi sigmoid phẳng), gradient chính sách softmax dạng bảng vẫn sở hữu hình học toàn cục thuận lợi kèm vài lưu ý thực hành:

<!--en:52c16c49-->
- **Không có điểm dừng dưới tối ưu (Agarwal và cộng sự, 2021; Mei và cộng sự, 2020):** Khi $\mu_0(s) > 0$ ở mọi nơi, tăng gradient softmax dạng bảng chính xác hội tụ toàn cục về $\pi^*$.

<!--en:c9dd684f-->
- **Tiêu biến gradient trên hành động tối ưu hiếm (Li và cộng sự, 2021):** Vì $\partial_{\theta_{s,a}} J \propto \pi_\theta(a \mid s)$, nếu hành động tối ưu $a^*$ đang có xác suất quá bé $\pi_\theta(a^* \mid s) \ll 1$ thì SGD thuần túy bò qua vùng phẳng dài theo hàm mũ (được chuẩn hóa mômen bậc hai của Adam giảm nhẹ).

<!--en:4f000344-->
- **Cam kết sớm dưới nhiễu (Mei và cộng sự, 2021):** Các bước cập nhật nhiễu quá lớn có thể đẩy $\pi_\theta(\cdot \mid s)$ thành gần như tất định vào một hành động dưới tối ưu trước khi kịp thu đủ mẫu để đảo chiều.

<!--en:120a0d51-->
::: {.slide title="Kiểm tra khái niệm: gradient chính sách và REINFORCE"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:bd583f31-->
Kiểm tra mức độ nắm vững về hàm điểm, sự triệt tiêu nhờ đạo hàm loga và quy luật phương sai:

<!--en:8e494dc7-->
1. **Một quỹ đạo may mắn:** Tại chính sách phân phối đều ($\pi_\theta(a \mid s) = 1/4$) với cỡ batch $n = 16$, giả sử 15 lượt rơi xuống hố ($R = 0$) và 1 lượt về đích sau 6 bước ($R = \gamma^5 \approx 0.774$). Vector cập nhật REINFORCE $\hat{u}$ tại mỗi trạng thái trong 6 trạng thái đã đi qua bằng bao nhiêu?

<!--en:021e2b8c-->
2. **Tính chất không dùng mô hình:** Các xác suất chuyển tiếp $P(s_{t+1} \mid s_t, a_t)$ tham gia vào $\nabla_\theta J(\theta)$ ở đâu nếu chúng đã biến mất khỏi $\nabla_\theta \log P(\tau; \theta)$?

<!--en:2741072b-->
3. **Quy luật cỡ batch:** Tại chính sách thăm dò đóng băng, một batch gồm $n = 4$ lượt có sai số quân phương tương đối là $3.85$. Cần xấp xỉ bao nhiêu lượt mỗi batch để kéo sai số tương đối của một batch đơn lẻ xuống dưới $0.50$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:d09d7faa-->
1. Chỉ duy nhất lượt thành công đóng góp vào tổng: tại mỗi trạng thái trong 6 trạng thái đã ghé thăm, $\hat{u}_s = \frac{\gamma^5}{16}(\mathbf{e}_{a_t} - \frac{1}{4}\mathbf{1})$, tức đạt $+0.0363$ ở hành động đã chọn và $-0.0121$ ở ba hành động còn lại.

<!--en:e14650cc-->
2. $P(s_{t+1} \mid s_t, a_t)$ quy định phân phối lấy mẫu $P(\tau; \theta)$ mà trên đó kỳ vọng $\mathbb{E}_{\tau \sim P(\cdot; \theta)}[\cdots]$ được tính – khâu do bộ mô phỏng môi trường trực tiếp thực hiện giúp ta.

<!--en:e3fd949f-->
3. Vì sai số quân phương tỷ lệ theo $1/\sqrt{n}$, ta cần $n \approx 4 \times (3.85 / 0.50)^2 \approx 4 \times 59.3 \approx 237$ lượt mỗi batch – động lực trực tiếp thúc đẩy kỹ thuật giảm phương sai bằng mức cơ sở trong §{sec_baselines}.

<!--en:42735f67-->
::: {.slide title="Tóm tắt: nền tảng gradient chính sách"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:207d291d-->
| Khái niệm | Công thức toán học | Vai trò và điểm cốt lõi trong thực hành |

<!--en:79184098-->
| **Hàm điểm softmax** | $\nabla_{\theta_s} \log \pi_\theta(a \mid s) = \mathbf{e}_a - \pi_\theta(\cdot \mid s)$ | Vector có tổng bằng không giúp khuếch đại hành động được chọn $a$ và kìm hãm các hành động khác |

<!--en:966f2914-->
| **Thủ thuật đạo hàm loga** | $\nabla_\theta P(\tau; \theta) = P(\tau; \theta)\,\nabla_\theta \log P(\tau; \theta)$ | Chuyển gradient của một kỳ vọng thành kỳ vọng của hàm điểm có thể lấy mẫu |

<!--en:dabb4fd1-->
| **Triệt tiêu hạt nhân** | $\nabla_\theta \log P(\tau; \theta) = \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ | Loại bỏ hoàn toàn động lực chưa biết $P(s' \mid s, a)$ khỏi bộ ước lượng gradient |

<!--en:c2aae91d-->
| **Bộ ước lượng REINFORCE** | $\hat{u} = \frac{1}{n}\sum_{i=1}^n R(\tau_i)\sum_{t=0}^{T_i-1} \nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i)$ | Gradient Monte Carlo theo chính sách không chệch; phương sai cao ($O(1/\sqrt{n})$) |

<!--en:1222f89c-->
| **Định lý gradient chính sách** | $\nabla_\theta J = \mathbb{E}_\tau[\sum_{t \geq 0} \gamma^t \nabla_\theta \log \pi_\theta(a_t \mid s_t) Q^{\pi_\theta}(s_t, a_t)]$ | Chứng minh phần thưởng quá khứ $r_{<t}$ có tích kỳ vọng bằng không với hàm điểm ở bước $t$ |
