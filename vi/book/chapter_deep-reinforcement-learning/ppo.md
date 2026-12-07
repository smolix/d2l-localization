<!--en:ce329911-->
# Miền tin cậy và tối ưu chính sách gần kề

<!--en:25d8cdf3-->
Các tác nhân ở :numref:`sec_deeprl` và :numref:`sec_actorcritic` thu thập tám lượt tương tác, thực hiện đúng một bước gradient rồi vứt bỏ cả batch dữ liệu đó. Một khi tác nhân đã giữ thăng bằng thanh gỗ khá tốt, tám lượt ấy chứa tới bốn nghìn bước kinh nghiệm mà toàn bộ chỉ phục vụ một lần cập nhật duy nhất. Đã vậy bước cập nhật lại không hề có rào chắn: chẳng có gì ngăn một bước cập nhật lớn đẩy chính sách đi quá xa, rồi batch kế tiếp lại phải thu thập bằng bất kỳ chính sách nào vừa sinh ra sau cú nhảy đó. Liệu ta có thể thực hiện nhiều bước cập nhật trên cùng một batch không, và chúng được phép đi xa tới đâu?

<!--en:c14d7554-->
Câu trả lời bắt đầu từ một thực tế về không gian tham số. Cùng một độ dịch chuyển tham số có thể giữ nguyên hành vi của chính sách gần như không đổi hoặc làm biến dạng hoàn toàn hành vi đó tùy thuộc vào vị trí xuất phát, nên cỡ bước trong không gian tham số không kiểm soát được đại lượng thực sự quan trọng là mức thay đổi hành vi. Vào năm 2015, John Schulman và cộng sự đã đặt trực tiếp mức thay đổi hành vi làm đại lượng cần kiểm soát. Tối ưu chính sách miền tin cậy (Trust Region Policy Optimization – TRPO) chặn độ phân kỳ giữa phân phối hành động cũ và mới tại các trạng thái đã ghé thăm, dựa trên một định lý đảm bảo mức cải thiện tối thiểu của bước đi như vậy :cite:`Schulman.Levine.Abbeel.ea.2015`. Hai năm sau, tối ưu chính sách gần kề (Proximal Policy Optimization – PPO) thay ràng buộc đó bằng một hàm mục tiêu cắt ngưỡng mà bất kỳ bộ tối ưu gradient thông thường nào cũng chạy được :cite:`Schulman.Wolski.Dhariwal.ea.2017`. PPO từ đó trở thành phương pháp gradient chính sách mặc định trên khắp các bài toán, từ điều khiển robot mô phỏng cho tới tinh chỉnh mô hình ngôn ngữ từ phản hồi con người :cite:`ouyang2022training`.

<!--en:4bd21aa9-->
Mục này xây dựng cả hai phương pháp. Một chính sách hai hành động đơn giản chỉ ra vì sao khoảng cách tham số là thước đo sai lầm. Tiếp đó, phép đổi độ đo cho phép dùng batch thu thập bởi chính sách cũ để đánh giá chính sách mới – hoàn toàn chính xác nhưng có phương sai phình to theo độ dài lượt tương tác – và việc chỉ giữ lại một tỷ số xác suất ở từng bước giúp việc tái sử dụng dữ liệu trở nên khả thi. Một bổ đề ngắn làm rõ phần sai khác mà xấp xỉ đó bỏ qua; TRPO chặn sai số ấy bằng ràng buộc, còn PPO cắt ngưỡng trực tiếp nó trong hàm mục tiêu. Cuối cùng, trên CartPole ta đo xem việc tái sử dụng tiết kiệm được bao nhiêu bước môi trường, điều gì đổ vỡ khi bỏ phép cắt ngưỡng, và những chỉ số nào cần theo dõi trong lúc huấn luyện chính sách.

<!--en:3cf86ce2-->
Lệnh `torch.set_num_threads(1)` ngăn PyTorch chia nhỏ các phép nhân ma trận kích thước bé của những mạng này ra nhiều nhân CPU – việc vốn chỉ làm chạy chậm hơn.

<!--en:f0b46d65-->
## Không gian tham số so với không gian chính sách

<!--en:68a69362-->
Vì ta cập nhật tham số của chính sách nên câu hỏi tự nhiên là một bước dịch tham số tác động thế nào lên bản thân chính sách. Một họ chính sách chỉ có một tham số $\theta$ và hai hành động sẽ trả lời rõ ràng câu hỏi đó; ví dụ này lấy từ bài giảng về tối ưu hóa chính sách của Joshua Achiam :cite:`Achiam.2017`. Đặt

<!--en:06fce596-->
Xét hai bước cập nhật tham số có cùng độ lớn $\Delta\theta = 2$ nhưng xuất phát từ hai điểm khác nhau:

<!--en:41f12ca0-->
Bước cập nhật thứ nhất đưa tác nhân từ trạng thái trung lập giữa hai hành động sang thiên lệch mạnh về một hành động. Bước cập nhật thứ hai hầu như không tạo ra bất kỳ thay đổi nào mà người quan sát bên ngoài nhận biết được. Độ dốc của ánh xạ từ tham số sang chính sách giải thích lý do: $\sigma'(\theta)=\sigma(\theta)(1-\sigma(\theta))$ bằng $0.25$ tại $\theta=0$ nhưng chỉ khoảng $0.0025$ tại $\theta=6$. :numref:`fig_rl-policy-vs-parameter` vẽ trực quan cả hai bước cập nhật này.

<!--en:439d7b8b-->
![Hai bước cập nhật tham số có cùng độ lớn $\Delta\theta = 2$. Trái: ánh xạ $\pi_\theta(a{=}1) = \sigma(\theta)$ cùng hai bước cập nhật và độ dốc tiếp tuyến tại hai điểm xuất phát. Phải: hai phân phối hành động trước và sau mỗi lần cập nhật.](../img/mdl-rl-policy-vs-parameter.svg)

<!--en:69ba2222-->
Sự chênh lệch độ nhạy này khiến huấn luyện theo chính sách rất mong manh. Một bước cập nhật nhiễu có biên độ lớn quanh $\theta=0$ có thể đẩy tuột chính sách vào vùng bão hòa. Tại vùng bão hòa đó, hành động được chọn thường xuyên lại có hàm điểm gần như bằng không – $\nabla_\theta \log \pi_\theta(a{=}1) = 1 - \sigma(\theta) \approx 0.0025$ tại $\theta = 6$ – trong khi hành động kia có hàm điểm gần $-1$ nhưng cứ bốn trăm bước mới được lấy mẫu một lần. Các batch theo chính sách thu thập về sau vì thế mang quá ít bằng chứng để đảo ngược sai lầm. Giới hạn độ dài Euclid của bước đi trong không gian tham số không ngăn được tai họa này, bởi cùng một độ dài là vô hại tại $\theta = 6$ nhưng lại quá dữ dội tại $\theta = 0$.

<!--en:228f8a52-->
Vì vậy, phép cập nhật cần giới hạn khoảng cách giữa các chính sách thay vì khoảng cách giữa các tham số. Bên trong giới hạn ấy, bộ tối ưu được phép bước một bước tham số thật dài ở vùng ít làm thay đổi chính sách, và như ta sắp thấy, còn có thể bước nhiều bước liên tiếp trên cùng một batch dữ liệu.

<!--en:75835b54-->
## Lấy mẫu quan trọng

<!--en:e8f55151-->
### Phép đổi độ đo

<!--en:cf9be377-->
Mọi bộ ước lượng kể từ :numref:`sec_policygradient` đều dùng các quỹ đạo lấy mẫu từ chính sách hiện tại, khiến mỗi batch trở nên vô dụng ngay sau một bước gradient. Giả sử batch dữ liệu được thu thập bởi một chính sách trước đó $\pi_{\theta_{\textrm{old}}}$. Liệu batch ấy có còn cho ta biết chính sách mới cập nhật $\pi_\theta$ hoạt động tốt đến đâu không?

<!--en:3430e6e4-->
Kỹ thuật lấy mẫu quan trọng cho câu trả lời chính xác. Với bất kỳ hàm $f$ nào định nghĩa trên quỹ đạo,

<!--en:c2e5ddd8-->
đồng nhất thức này đúng miễn là mọi quỹ đạo mà chính sách mới có thể sinh ra đều có xác suất dương dưới chính sách cũ. Các chính sách softmax luôn thỏa mãn điều kiện đó vì không bao giờ gán xác suất bằng không cho bất kỳ hành động nào. Áp dụng với $f = R$ là lợi tức, đồng nhất thức viết lại hàm mục tiêu thành kỳ vọng lấy dưới *chính sách cũ*:

<!--en:76377c36-->
Như vậy, dữ liệu thu từ chính sách cũ – sau khi nhân mỗi quỹ đạo với tỷ số hợp lý của nó – sẽ ước lượng không chệch lợi tức của chính sách mới. Xác suất của một quỹ đạo là tích của xác suất trạng thái đầu, các xác suất chọn hành động của chính sách và các xác suất chuyển trạng thái của môi trường như ở :numref:`sec_policygradient`. Khi lập tỷ số, mọi thừa số ngoại trừ chính sách đều giản ước sạch, nên trọng số này hoàn toàn không cần biết mô hình môi trường:

<!--en:f9631363-->
### Tích số bùng nổ

<!--en:1d382c4e-->
Bộ ước lượng trên không chệch, nhưng phương sai của nó phình to theo độ dài lượt tương tác. Xét một chính sách bỏ qua trạng thái, thu thập dữ liệu bằng $\pi_{\theta_{\textrm{old}}} = (0.5, 0.5)$ và cần đánh giá tại $\pi_\theta = (0.6, 0.4)$. Mỗi thừa số trong :eqref:`eq_traj_ratio` nhận giá trị $1.2$ hoặc $0.8$ với xác suất bằng nhau, nên có kỳ vọng bằng $1$ và kỳ vọng bình phương bằng $(1.44 + 0.64)/2 = 1.04$. Do thừa số ở các bước khác nhau độc lập nhau, trọng số toàn quỹ đạo $W_T$ của một lượt dài $T$ bước có kỳ vọng bằng $1$ và phương sai

<!--en:678133ff-->
tức khoảng $0.5$ khi $T = 10$, khoảng $50$ khi $T = 100$ và vọt lên khoảng $3 \times 10^8$ ở độ dài $500$ bước của CartPole. Như vậy, một chính sách chỉ lệch khỏi chính sách thu thập dữ liệu mười điểm phần trăm ở mỗi quyết định đã không thể đánh giá nổi từ các lượt CartPole trọn vẹn: chỉ vài quỹ đạo mang trọng số khổng lồ sẽ thao túng toàn bộ ước lượng.

<!--en:d612b3c6-->
### Hàm mục tiêu đại diện theo từng bước

<!--en:c1d6140a-->
Phần thưởng tại bước $t$ chỉ phụ thuộc vào các hành động đã thực hiện cho tới bước $t$, nên phép hiệu chỉnh chính xác cho phần thưởng ấy chỉ cần tích các tỷ số $\rho_0 \cdots \rho_t$, trong đó

<!--en:f159741f-->
Tích $\rho_0 \cdots \rho_{t-1}$ của các tỷ số trước đó dùng để hiệu chỉnh phân phối trạng thái: nó biến phân phối của $s_t$ dưới chính sách cũ thành phân phối dưới chính sách mới. Nếu lược bỏ tích lịch sử ấy và chỉ giữ lại duy nhất $\rho_t$ cho hành động tại $s_t$, ta thu được trọng số có phương sai không còn tăng theo $t$. Phép xấp xỉ duy nhất này đánh giá hành động của chính sách mới trên phân phối trạng thái của chính sách cũ. Kết hợp với ước lượng lợi thế $\hat{A}_t^i$ tại bước $t$ của quỹ đạo $i$, *hàm mục tiêu đại diện* (surrogate objective) lấy trung bình trên toàn bộ $N = \sum_i T_i$ bước của batch gồm $n$ quỹ đạo:

<!--en:501820c4-->
Phép lấy trung bình trên tổng số bước thay vì trên số quỹ đạo khớp trực tiếp với những gì mã nguồn tính toán, đồng thời biến ràng buộc độ phân kỳ dưới đây thành trung bình qua các trạng thái. Tại $\theta = \theta_{\textrm{old}}$, mọi tỷ số đều bằng một và $\nabla_\theta \rho_t = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$, nên gradient của $\hat{L}$ tại đó chỉ cùng hướng với bộ ước lượng ở :numref:`sec_baselines`: mỗi hàm điểm được nhân trọng số với lợi thế tương ứng và lược bỏ thừa số $\gamma^t$ giống như mọi bản lập trình thực tế kể từ đó vẫn làm. Khi lợi thế đã được chuẩn hóa về trung bình bằng không, ta có $\hat{L}(\theta_{\textrm{old}}) = 0$ một cách chính xác. Khi rời xa $\theta_{\textrm{old}}$, hàm đại diện kém chính xác dần, và câu hỏi kế tiếp là ta có thể tin cậy nó đi xa đến đâu.

<!--en:7422edf9-->
## Miền tin cậy

<!--en:4d13198d-->
### Bổ đề chênh lệch hiệu năng

<!--en:34b34a38-->
Hàm mục tiêu đại diện đánh giá các hành động của chính sách mới tại các trạng thái của chính sách cũ. Để thấy phép thay thế này làm thay đổi điều gì, ta so sánh chính xác hai lợi tức. Viết $A^{\textrm{old}}(s,a)=Q^{\pi_{\theta_{\textrm{old}}}}(s,a)-V^{\pi_{\theta_{\textrm{old}}}}(s)$ cho lợi thế của chính sách cũ: mức độ tốt hơn của hành động $a$ so với mức trung bình của chính sách cũ tại trạng thái $s$, khi chính sách cũ tiếp tục hành động sau đó. Bổ đề dưới đây đúng cho các lượt tương tác kết thúc tại trạng thái kết thúc và cho các tác vụ tiếp diễn với $\gamma < 1$. Các lần chạy CartPole của ta bootstrap tại giới hạn thời gian 500 bước như trong :numref:`sec_deeprl`, nên hàm mục tiêu mà chúng tối ưu hóa là hàm mục tiêu tiếp diễn.

<!--en:5b04c238-->
**Mệnh đề** (bổ đề chênh lệch hiệu năng, :citet:`Kakade.Langford.2002`).

<!--en:bd822cb5-->
**Chứng minh.** Viết gọn $V$ thay cho $V^{\pi_{\theta_{\textrm{old}}}}$. Dọc theo bất kỳ quỹ đạo nào, tổng $\sum_t \gamma^t \big( r_t + \gamma V(s_{t+1}) - V(s_t) \big)$ triệt tiêu dây chuyền: các số hạng $V$ ở giữa triệt tiêu từng cặp và số hạng cuối cùng bằng không tại trạng thái kết thúc hoặc tiến về không khi $t \to \infty$ với $\gamma < 1$. Phần còn lại là $R(\tau) - V(s_0)$. Bây giờ lấy kỳ vọng theo $\tau \sim P(\cdot;\, \theta)$. Khi biết $(s_t, a_t)$, kỳ vọng của $r_t + \gamma V(s_{t+1})$ theo trạng thái kế tiếp là $Q^{\pi_{\theta_{\textrm{old}}}}(s_t, a_t)$ theo phương trình Bellman của chính sách cũ, do đó số hạng tại bước $t$ trở thành $\gamma^t\, \mathbb{E}\big[ A^{\textrm{old}}(s_t, a_t) \big]$. Ở vế kia, $\mathbb{E}[R(\tau)] = J(\theta)$ và $\mathbb{E}[V(s_0)] = J(\theta_{\textrm{old}})$ vì cả hai chính sách đều lấy mẫu $s_0$ từ cùng một phân phối khởi đầu. $\blacksquare$

<!--en:f63c44e4-->
Bổ đề cho biết chính sách mới cải thiện thêm một lượng bằng các lợi thế của chính sách cũ được cộng dọc theo chính các quỹ đạo của chính sách mới. Gom các số hạng theo trạng thái giúp phép so sánh với hàm mục tiêu đại diện trở nên chính xác. Gọi $d^{\pi}_\gamma(s) = (1 - \gamma) \sum_{t \geq 0} \gamma^t \Pr(s_t = s)$ là phân phối chiếm giữ trạng thái chiết khấu trong :numref:`sec_policygradient`, tức phân phối của các trạng thái mà một chính sách ghé thăm với bước $t$ có trọng số $\gamma^t$. Khi đó

<!--en:48b5d6d8-->
Hàm mục tiêu đại diện tính tổng này bằng phân phối chiếm giữ $d^{\pi_{\theta_{\textrm{old}}}}_\gamma$ của chính sách cũ thay cho phân phối của chính sách mới; phép thay thế đó là sai số duy nhất của nó. Sai số phụ thuộc vào mức độ dịch chuyển của phân phối trạng thái, và điều đó phụ thuộc vào mức độ thay đổi của chính sách chứ không phải quãng đường dịch chuyển của các tham số.

<!--en:ca147fd1-->
### Cận cải thiện đơn điệu

<!--en:2baeefc1-->
Thay phân phối chiếm giữ trong công thức trên sẽ định nghĩa phiên bản quần thể của hàm mục tiêu đại diện,

<!--en:38aa694e-->
mà trong đó $\hat{L}$ là ước lượng lấy mẫu không có thừa số $\gamma^t$. Vì lợi thế của chính sách cũ có trung bình bằng không tại mọi trạng thái nên $\bar{L}(\theta_{\textrm{old}}) = 0$. Tham số $\theta$ có thể dịch chuyển bao xa trước khi $\bar{L}$ không còn dự đoán đúng mức cải thiện? Câu trả lời là một cận biểu diễn theo mức thay đổi lớn nhất của phân phối hành động tại bất kỳ trạng thái nào.

<!--en:a20fa4d2-->
**Mệnh đề** (:citet:`Kakade.Langford.2002,Schulman.Levine.Abbeel.ea.2015`). *Với $\gamma < 1$ và $A_{\max} = \max_{s, a} \lvert A^{\textrm{old}}(s, a) \rvert$,*

<!--en:0fc7cfe6-->
Hàm mục tiêu đại diện chính xác đến một lượng phạt tỷ lệ với phân kỳ Kullback–Leibler lớn nhất giữa phân phối hành động cũ và mới tại bất kỳ trạng thái nào. Bài tập :exref:`ex_ppo-monotonic-bound` chứng minh cận này bằng cách cho hai chính sách chạy song song với các hành động ghép cặp. Cả hai vế của cận đều bằng $J(\theta_{\textrm{old}})$ tại $\theta = \theta_{\textrm{old}}$, nên bất kỳ bước cập nhật nào làm tăng vế phải đều làm tăng lợi tức thực: tối đa hóa cận này mang lại sự cải thiện đơn điệu. Tuy nhiên hằng số trong cận quá lớn để dùng trực tiếp. Tại $\gamma = 0.99$, giá trị đó gấp $4 \cdot 0.99 / 0.01^2 \approx 40{,}000$ lần $A_{\max}$, nên các bước cập nhật được nó bảo chứng là vô cùng nhỏ.

<!--en:0d569316-->
TRPO giữ nguyên dạng của cận và thay các thành phần bằng những đại lượng có thể ước lượng được từ một batch. Phương pháp này tối đa hóa hàm mục tiêu đại diện lấy mẫu dưới ràng buộc ngân sách $\Delta_{\textrm{KL}}$ áp lên phân kỳ trung bình trên các trạng thái của batch,

<!--en:eb80cf46-->
với trung bình thay cho giá trị cực đại trên mọi trạng thái và một ngân sách được chọn (thường là $\Delta_{\textrm{KL}} = 0.01$) thay cho hệ số dè dặt kia. TRPO giải bài toán này bằng một phương pháp bậc hai mà bài tập :exref:`ex_ppo-trpo` sẽ xây dựng từ các thành phần của mục này. :numref:`fig_rl_trust_region` cho thấy vì sao ràng buộc phải đặt trong không gian chính sách.

<!--en:31207e00-->
![Chặn một bước cập nhật chính sách. Trái: hàm mục tiêu đại diện $L$ tiếp xúc với hàm mục tiêu thực $J$ tại $\theta_{\textrm{old}}$ nhưng trở nên thiếu chính xác sau một thay đổi chính sách lớn. Điểm cực đại không ràng buộc của $L$ làm giảm $J$ từ $0.82$ xuống $-0.38$, trong khi điểm tốt nhất bên trong miền tin cậy tô bóng với $D_{\textrm{KL}} \leq \Delta_{\textrm{KL}}$ (với một tham số là đoạn $\theta_{\textrm{old}} \pm \delta$) nâng giá trị đó lên $1.52$. Phải: với chính sách softmax ba hành động, xấp xỉ bậc hai $\frac{1}{2}\Delta\theta^\top F \Delta\theta \leq 0.02$ của ràng buộc phân kỳ (với $F$ là ma trận Hesse của phân kỳ tại $\theta_{\textrm{old}}$) tạo thành một hình elip trong không gian tham số. Hai bước tham số có cùng độ dài Euclid làm thay đổi chính sách với phân kỳ lần lượt là $0.009$ và $0.062$: cùng một khoảng cách tham số làm dịch chuyển chính sách theo hướng này xa gấp khoảng bảy lần so với hướng kia.](../img/mdl-rl-trust-region.svg)

<!--en:95644032-->
### Hàm mục tiêu cắt ngưỡng

<!--en:878c8786-->
PPO thay bài toán bậc hai có ràng buộc bằng một hàm mục tiêu bậc nhất có tích hợp sẵn giới hạn. Nó không cắt ngưỡng trực tiếp bản thân các tỷ số, mà ngừng thưởng thêm cho một mẫu ngay khi tỷ số của mẫu đó vượt ra ngoài một dải có bán độ rộng $\epsilon_{\textrm{clip}}$ quanh giá trị 1:

<!--en:53fcda75-->
Xét một mẫu đơn lẻ. Nếu $\hat{A}_t > 0$, đóng góp của nó chỉ tăng theo $\rho_t$ cho đến khi $\rho_t = 1+\epsilon_{\textrm{clip}}$; vượt quá mức đó thì số hạng bị cắt ngưỡng là số hạng nhỏ hơn và gradient của nó bằng không. Nếu $\hat{A}_t < 0$, ngưỡng là $1-\epsilon_{\textrm{clip}}$. Với cấu hình thông thường $\epsilon_{\textrm{clip}} = 0.2$ và một hành động mà chính sách cũ chọn với xác suất $0.5$, một mẫu có lợi thế dương sẽ ngừng thưởng cho bước cập nhật ngay khi chính sách mới gán xác suất $0.6$ cho hành động đó; còn với lợi thế âm là ngay khi xác suất giảm xuống $0.4$. Phép lấy cực tiểu làm cho giới hạn mang tính một phía: thay đổi làm giảm hàm mục tiêu luôn được tính, trong khi dịch chuyển thêm theo chiều có lợi không cộng thêm gì nữa. :numref:`fig_rl_ppo_clip` vẽ đồ thị đóng góp của một mẫu cho cả hai dấu của lợi thế.

<!--en:743066ec-->
![Đóng góp của một mẫu vào hàm mục tiêu cắt ngưỡng :eqref:`eq_ppo_clip` theo tỷ số $\rho_t$. Với lợi thế dương, giá trị ngừng tăng khi vượt quá $1+\epsilon_{\textrm{clip}}$; với lợi thế âm, giá trị ngừng tăng khi xuống dưới $1-\epsilon_{\textrm{clip}}$. Ở phía bên kia của 1, phép lấy cực tiểu giữ lại số hạng không cắt ngưỡng, do đó một thay đổi làm giảm hàm mục tiêu không bao giờ bị che khuất.](../img/mdl-rl-ppo-clip.svg)

<!--en:e2ff6f49-->
Vì bản thân tỷ số không bị cắt ngưỡng nên nó vẫn có thể rời khỏi dải vì hai lý do. Mọi mẫu đều dùng chung các tham số mạng, nên bước cập nhật thực hiện cho mẫu này sẽ làm dịch chuyển tỷ số của các mẫu khác; đồng thời quán tính của Adam tiếp tục đẩy các tham số thêm vài bước sau khi gradient của một mẫu đã bằng không. :citet:`Engstrom.Ilyas.Santurkar.ea.2020` đã đo đạc và thấy các tỷ số của PPO thực sự vượt khỏi dải và phân kỳ mỗi lần cập nhật không hề bị giữ dưới bất kỳ ngân sách cố định nào. Do đó phép cắt ngưỡng đóng vai trò khuyến khích hơn là một ràng buộc cứng, và khác với :eqref:`eq_trpo_bound`, nó không đảm bảo cải thiện đơn điệu. Điều mà nó cho phép là chạy nhiều lượt tối ưu hóa trên cùng một batch mà không thưởng cho những thay đổi ngày càng lớn của từng xác suất hành động riêng lẻ.

<!--en:726a1fb3-->
### Phần thưởng cộng thêm từ entropy

<!--en:a43e13bd-->
Các bản lập trình thường cộng thêm một *phần thưởng entropy* nhỏ bằng trọng số `entropy_coef` nhân với entropy trung bình của các phân phối hành động tại những trạng thái trong batch. Khoản thưởng này đẩy các xác suất tránh xa 0 và 1 – nơi mà như trong ví dụ hai hành động, hành động thường được chọn có điểm số nhỏ và quá trình phục hồi diễn ra rất chậm. Entropy của phân phối trên $K$ hành động bằng $\log K$ trừ đi phân kỳ của nó so với phân phối đều, vì vậy khoản thưởng này chính là một lượng phạt lên khoảng cách tới chính sách đều.

<!--en:aecbe0d2-->
## PPO trong thực tế

<!--en:36893fe2-->
### Ước lượng lợi thế

<!--en:ccf059a6-->
Bất kỳ ước lượng lợi thế nào cũng có thể đặt vào vị trí của $\hat{A}$ trong :eqref:`eq_ppo_clip`. Ta sử dụng ước lượng lợi thế tổng quát (GAE) từ :numref:`sec_actorcritic`: `Batch.gae` cộng lùi các sai số TD $\delta_t = r_t + \gamma \hat{V}(s_{t+1}) - \hat{V}(s_t)$ của critic qua từng lượt tương tác với trọng số $(\gamma\lambda)^k$, trong đó $\lambda$ quyết định mỗi lợi thế nhìn xa bao nhiêu bước về phía trước. Mục đó cho thấy sai số của ước lượng này nhỏ nhất quanh vùng từ $\lambda = 0.9$ đến $0.95$; $0.95$ cũng là cấu hình trong bài báo PPO. Các lợi thế được tính bằng critic tại trạng thái trước khi khớp vào batch hiện tại, đúng theo thứ tự của bài báo GAE :cite:`Schulman.Moritz.Levine.ea.2016`. Hàm `td_weight` trong :numref:`sec_actorcritic` dùng thứ tự ngược lại vì trọng số của actor khi đó là sai số TD một bước vốn phụ thuộc hoàn toàn vào critic. Tại $\lambda = 0.95$, lợi thế chủ yếu đến từ chính các phần thưởng lấy mẫu của batch và ít phụ thuộc vào critic, nên thứ tự không làm thay đổi kết quả nào trong mục này và ta làm theo bài báo gốc.

<!--en:fc2afe82-->
### Bản lập trình

<!--en:0502771f-->
Ta giữ nguyên thiết lập CartPole của :numref:`sec_actorcritic`. Tác nhân là `ActorCritic.mlp(4, 2)` trong :numref:`sec_deeprl`: một mạng chính sách và một mạng giá trị, mỗi mạng có một tầng ẩn gồm 64 đơn vị tanh cùng bộ tối ưu hóa Adam riêng với tốc độ học $10^{-2}$. Mỗi lần cập nhật thu thập một batch gồm tám lượt tương tác và critic thực hiện `critic_steps = 20` lượt hồi quy trên đó. Có ba siêu tham số mới: `num_epochs = 20` lượt chạy của actor trên mỗi batch, bán độ rộng `epsilon_clip = 0.2` của dải cắt ngưỡng và trọng số entropy `entropy_coef = 0.01`. Hai mươi lượt chạy cũng là cấu hình CartPole của RL Baselines3 Zoo :cite:`Raffin.Hill.Gleave.ea.2021`, nhưng tốc độ học của bộ chuẩn đó là $10^{-3}$, nhỏ hơn mười lần so với của ta. Ở tốc độ học của ta, mỗi lượt chạy đẩy chính sách đi khá xa giúp huấn luyện nhanh và cũng chính là bối cảnh mà phép cắt ngưỡng phát huy vai trò; thí nghiệm cắt bỏ bên dưới sẽ cho thấy điều gì xảy ra nếu thiếu nó.

<!--en:7d59fd5a-->
Hàm mục tiêu trên từng mẫu được truyền vào bước cập nhật dưới dạng một hàm. `clipped_surrogate` ứng với :eqref:`eq_ppo_clip`, còn `plain_surrogate` chỉ gồm số hạng $\rho_t \hat{A}_t$ phục vụ cho thí nghiệm cắt bỏ bên dưới; cả hai đều nhận bán độ rộng $\epsilon_{\textrm{clip}}$ của dải dù chỉ hàm đầu tiên sử dụng tham số này.

<!--en:2f629dc2-->
`ppo_epochs` nhận các trạng thái và hành động của một batch cùng hai đại lượng được đóng băng trước khi tái sử dụng: lợi thế và log-xác suất `logp_old` của chính sách thu thập dữ liệu. Hàm thực hiện `num_epochs` bước cập nhật của bộ tối ưu hóa actor `opt_pi` trên trung bình hàm mục tiêu đại diện đổi dấu trừ đi phần thưởng entropy. Entropy cần toàn bộ phân phối tại mỗi trạng thái, nên bước cập nhật tính log-softmax trên mọi hành động một lần rồi đọc $\log\pi_\theta(a_t \mid s_t)$ từ đó. Trước mỗi lượt chạy, hàm ghi lại một hàng thông số chẩn đoán: tỷ lệ các tỷ số nằm ngoài dải, trung bình mẫu của $\log\pi_{\theta_{\textrm{old}}}-\log\pi_\theta$ và entropy trung bình. Con số thứ hai được gọi là *KL xấp xỉ*: kỳ vọng của nó dưới chính sách cũ bằng phân kỳ $D_{\textrm{KL}}(\pi_{\theta_{\textrm{old}}} \Vert \pi_\theta)$ tại các trạng thái đã ghé thăm, dù trên một batch hữu hạn nó có thể mang giá trị âm. Vì hàng chẩn đoán được ghi trước lượt cập nhật nên hàng đầu tiên luôn là 0, 0 và entropy của chính sách cũ.

<!--en:cbb82714-->
`ppo_epochs` đệm batch tới độ dài khung bằng `d2l.padded` (:numref:`sec_utils`), hàm này đồng thời trả về mặt nạ đánh dấu các hàng thực; `_ppo_step` loại các hàng đệm khỏi mọi phép tính trung bình để bước đã biên dịch có thể tái sử dụng cho các batch có độ dài khác nhau. Hàm mục tiêu đại diện là đối số tĩnh của bước biên dịch nên mỗi hàm trong hai hàm mục tiêu đại diện chỉ biên dịch một lần. Các thông số chẩn đoán được giữ trên thiết bị cho đến khi hoàn tất mọi lượt chạy.

<!--en:7545b5cc-->
Vòng lặp huấn luyện là vòng lặp actor-critic của :numref:`sec_actorcritic` với bước cập nhật actor đơn lẻ được thay bằng `ppo_epochs` và các lợi thế được tính trước các lượt hồi quy của critic. `rollout` chạy tám lượt tương tác vào một `Batch`. Sau đó vòng lặp tính các lợi thế bằng `Batch.gae` với critic hiện tại rồi chuẩn hóa chúng trên toàn batch bằng `standardize`. Nó cũng đọc `logp_old` bằng `log_prob_np`, hàm trả về $\log \pi(a \mid s)$ cho các trạng thái và hành động đã cho dưới dạng mảng NumPy. Tiếp theo, critic thực hiện các lượt hồi quy hướng tới mục tiêu lợi tức $\lambda$ bằng `Batch.lambda_return` của :numref:`sec_actorcritic` và `fit_value` của :numref:`sec_deeprl`, rồi cuối cùng actor thực hiện các lượt cập nhật của mình. Mỗi lần cập nhật trả về tổng số bước môi trường đã dùng và lợi tức trung bình của batch. Thông số chẩn đoán của mỗi batch được đưa vào danh sách `diag` do nơi gọi truyền vào; `CLIPPED`, `KL` và `ENTROPY` đặt tên cho ba cột tương ứng.

<!--en:41160d5f-->
### Tái sử dụng dữ liệu theo số bước môi trường

<!--en:6d439b61-->
Việc tái sử dụng dữ liệu tiết kiệm được bao nhiêu bước môi trường? Ta huấn luyện PPO có cắt ngưỡng với 1, 4 và 20 lượt chạy trên mỗi batch, mỗi cấu hình trên tám hạt giống ngẫu nhiên, dừng mỗi lần chạy ngay khi dùng hết 50 000 bước môi trường và vẽ đồ thị lợi tức trung bình của batch theo số bước đã dùng. Với một lượt chạy, mọi tỷ số đều bằng 1 và phép cắt ngưỡng không bao giờ kích hoạt, nên nhánh này gần giống phép quét $\lambda$ trong :numref:`sec_actorcritic` có kèm phần thưởng entropy, không chặn chuẩn gradient và tính lợi thế trước các lượt cập nhật critic. Giống như ở đó, `d2l.on_grid` đưa mỗi lần chạy lên một lưới bước chung. Các lần chạy này không cần thông số chẩn đoán nên mỗi lần nhận một danh sách rỗng.

<!--en:9fc59f93-->
Vẽ các đường cong lợi tức nội suy trong `reuse` theo `grid` cho thấy việc tái sử dụng batch đánh đổi thêm các lượt tính gradient để lấy số lần tương tác môi trường ít hơn như thế nào:

<!--en:6af2adfb-->
Tái sử dụng mỗi batch trong bốn epoch chạm trần lợi tức chỉ với khoảng một nửa số bước môi trường so với một epoch – xấp xỉ 25 000 so với 50 000 bước trở lên – và khoảng một nửa số lần cập nhật; trong ngân sách 50 000 bước, trung vị của cấu hình một epoch vẫn còn kém mức trần một chút. Tăng lên 20 epoch thay đổi rất ít so với bốn epoch và không có lần chạy có cắt ngưỡng nào bị sụp đổ. Lợi ích đến từ chính batch dữ liệu: một batch vài nghìn bước chứa nhiều thông tin hơn mức một bước gradient đơn lẻ có thể khai thác, và phép cắt ngưỡng cho phép bộ tối ưu hóa thực hiện nhiều bước mà không đẩy bất kỳ xác suất hành động nào đi quá xa.

<!--en:3dd76ef9-->
### Thí nghiệm cắt bỏ phép cắt ngưỡng

<!--en:fdb1b83a-->
Bốn lượt chạy đã đủ để thu về phần lớn lợi ích; ở tốc độ học của ta, 20 lượt chạy đẩy chính sách đi một quãng khá xa trong phạm vi một batch. Phép cắt ngưỡng có quan trọng ở chế độ đó không? Ta huấn luyện PPO 20 epoch trên cùng tám hạt giống với chế độ bật cắt ngưỡng, giữ lại các tác nhân đã huấn luyện cho những kiểm tra sau cùng toàn bộ thông số chẩn đoán cho tiểu mục kế tiếp:

<!--en:41a32367-->
Tiếp theo là nhóm đối chứng giống hệt từng dòng ngoại trừ việc hàm mục tiêu đại diện không cắt ngưỡng. Thông số chẩn đoán của mỗi nhánh sau đó được đổi kích thước thành (hạt giống, lần cập nhật, epoch, cột):

<!--en:c32d54b3-->
Hai tiêu chí tóm tắt mỗi lần chạy. Một lần chạy *giữ vững* được tác vụ nếu lợi tức batch kể từ lần đầu chạm mức 475 không bao giờ rơi xuống dưới 250 (một nửa mức tối đa). Một lần chạy kết thúc ở trạng thái *tê liệt* nếu mười lần cập nhật cuối có lợi tức trung bình dưới 100:

<!--en:be8536fd-->
Vẽ quỹ đạo lợi tức batch `r[:, :, 1]` qua tất cả các lần cập nhật làm nổi bật sự tương phản giữa vùng ổn định vững vàng của `'clipped (PPO)'` và sự sụp đổ của `'no clip'`:

<!--en:32c47d5b-->
Ở mức 20 epoch và tốc độ học $10^{-2}$, mọi hạt giống có cắt ngưỡng đều chạm trần và giữ vững kết quả. Khi bỏ cắt ngưỡng, hầu như không hạt giống nào giữ vững được và một số kết thúc ở trạng thái tê liệt. Trên 64 hạt giống chạy ngoài notebook, chỉ khoảng một trên hai mươi lần chạy giữ vững được tác vụ và khoảng một nửa tê liệt, phần lớn dừng ở lợi tức khoảng 9 – đúng bằng độ dài một lượt tương tác khi xe bị đẩy theo một chiều duy nhất ở mọi bước. Tám hạt giống là quá ít để phản ánh tin cậy các tỷ lệ này và số lần chạy tê liệt in ra ở trên có thể thấp hơn nhiều so với một nửa. Các lượt cập nhật không cắt ngưỡng lặp đi lặp lại đẩy chính sách vào vùng bão hòa, nơi mà giống như ví dụ hai hành động, gradient của log-xác suất ứng với hành động được chọn rất nhỏ; những batch kế tiếp sau đó được thu thập bởi chính sách đã bão hòa và hiếm khi chứa các hành động có thể đảo ngược tình thế. Thí nghiệm cắt bỏ trong chính bài báo PPO cũng ghi nhận kết quả tương tự: biến thể không có cả cắt ngưỡng lẫn lượng phạt là biến thể tệ nhất trong tất cả các phương án được thử nghiệm :cite:`Schulman.Wolski.Dhariwal.ea.2017`. Tốc độ học lớn chính là yếu tố khiến phép cắt ngưỡng trở nên thiết yếu. Ở tốc độ học của actor bằng $10^{-3}$ (nhỏ hơn mười lần), PPO không cắt ngưỡng không còn bị sụp đổ trên cả mười hạt giống và chạm trần nhanh ngang PPO có cắt ngưỡng, còn ở mức $3 \times 10^{-4}$ thì phép cắt ngưỡng hầu như không bao giờ kích hoạt. Tuy nhiên cả hai tốc độ học đó đều chậm hơn cấu hình của ta: chúng cần khoảng 35 000 đến 40 000 và khoảng 85 000 đến 90 000 bước để chạm trần, so với khoảng 24 000 bước ở đây. Tốc độ học lớn giúp huấn luyện nhanh, còn phép cắt ngưỡng giúp tốc độ học lớn trở nên an toàn.

<!--en:c01734a1-->
Phép cắt ngưỡng kích hoạt thường xuyên đến mức nào? Mỗi lần cập nhật kiểm tra từng mẫu một lần trong mỗi epoch, và epoch đầu tiên bắt đầu với $\rho_t=1$ cho mọi mẫu. Ta báo cáo tỷ lệ trên toàn bộ các lần kiểm tra theo epoch nằm ngoài dải cùng tỷ lệ tương ứng tại epoch cuối của mỗi batch:

<!--en:6abcccf9-->
Với các lần chạy có cắt ngưỡng, cả hai tỷ lệ đều xấp xỉ một trên hai mươi lần kiểm tra. Ở nhóm đối chứng không cắt ngưỡng, các tỷ số vượt khỏi dải thường xuyên gấp nhiều lần, và xảy ra ở epoch cuối của batch nhiều hơn mức trung bình vì không có gì ngăn chúng dịch chuyển xa hơn qua mỗi lượt chạy.

<!--en:b26fa1a6-->
### Chẩn đoán huấn luyện

<!--en:3da49be1-->
:numref:`sec_deeprl` đã chỉ ra rằng giá trị mất mát gradient chính sách không nói lên điều gì về tiến độ học: nó cứ quanh quẩn gần mức không trong khi lợi tức tăng từ 20 lên 500. Thứ đáng theo dõi là các phép đo trực tiếp trên bước cập nhật, và `diag` đã lưu sẵn chúng cho mọi nhánh chạy, hạt giống, lần cập nhật và epoch. Trước hết ta lấy trung bình qua các lần cập nhật và quan sát 20 epoch của một batch:

<!--en:dbdf75bd-->
Trong phạm vi một batch, tỷ lệ nằm ngoài dải bằng đúng không ở epoch đầu tiên khi mọi tỷ số đều bằng 1. Tỷ lệ này tăng lên đỉnh quanh epoch thứ năm hoặc thứ sáu rồi giảm xuống còn khoảng một nửa đỉnh vào epoch thứ hai mươi. Sự sụt giảm đó đến từ phép lấy cực tiểu một phía. Một mẫu có tỷ số vượt khỏi dải ở phía bất lợi vẫn giữ nguyên gradient của số hạng không cắt ngưỡng giúp kéo tỷ số quay lại, trong khi một mẫu vượt khỏi dải ở phía có lợi nhận gradient bằng không và đứng yên tại chỗ. KL xấp xỉ có cùng hình dạng và nhỏ hơn khoảng mười lần; ô mã in ra giá trị đỉnh của nó. Khi không cắt ngưỡng, phân kỳ tiếp tục tăng qua từng lượt chạy và đến epoch cuối của batch thường lớn gấp hàng chục lần so với nhánh có cắt ngưỡng.

<!--en:262361be-->
Qua các lần cập nhật, entropy của những chính sách có cắt ngưỡng cho biết mức độ dứt khoát mà chúng đạt tới:

<!--en:a69a026a-->
Entropy của các lần chạy có cắt ngưỡng giảm từ khoảng $0.65$ nat xuống khoảng $0.25$: chính sách trở nên dứt khoát hơn khi học, và phần thưởng entropy làm chậm quá trình này chứ không chặn đứng nó. Các lần chạy không cắt ngưỡng đánh mất entropy nhanh hơn nhiều – đó chính là hiện tượng bão hòa dẫn tới những lần chạy bị tê liệt.

<!--en:6b2ba619-->
Các tỷ lệ tóm tắt che khuất hình dạng phân phối thực sự của các tỷ số. Ta lấy hai tác nhân mới khởi tạo giống hệt nhau ở đầu quá trình huấn luyện – thời điểm độ trôi trong một batch là lớn nhất – rồi đưa cho cả hai cùng một batch với cùng lợi thế và log-xác suất đã đóng băng, sau đó chạy 20 lượt với một bên bật cắt ngưỡng và một bên tắt cắt ngưỡng, đọc toàn bộ các tỷ số sau mỗi lượt. Bản sao thứ ba là `collector` dùng để thu thập batch và giữ nguyên không đổi, đóng vai trò chính sách cũ cho mọi tỷ số:

<!--en:df3e4797-->
`d2l.plot_hist` (:numref:`sec_utils`) chồng biểu đồ tần suất của hai tập tỷ số sau lượt chạy cuối và đánh dấu hai biên của dải bằng đường nét đứt:

<!--en:922a4952-->
Sau 20 lượt chạy, các tỷ số của tác nhân có cắt ngưỡng vẫn tập trung gần 1 với một phần nhỏ vượt qua hai đường biên nét đứt. Các tỷ số không cắt ngưỡng dồn đống gần mức không, còn phần lớn số còn lại nằm cao hơn dải rất xa, lên tới khoảng 2 hoặc 3. Tỷ số bằng 2 hoặc 3 ứng với $1/\pi_{\theta_{\textrm{old}}}(a)$ cho một hành động mà chính sách mới khởi tạo chọn với xác suất một phần hai hoặc một phần ba còn chính sách mới gần như luôn luôn chọn; tỷ số gần không thuộc về hành động kia. Một batch được đánh trọng số lại như thế còn giữ được bao nhiêu giá trị? *Cỡ mẫu hiệu dụng* của $n$ trọng số quan trọng trả lời câu hỏi này qua công thức $N_{\textrm{eff}} = 1 / \sum_j \bar{w}_j^2$, trong đó $\bar{w}_j$ là tỷ số ở bước $j$ chia cho tổng mọi tỷ số của batch. Đại lượng này bằng $n$ khi mọi trọng số bằng nhau và bằng 1 khi một trọng số duy nhất lấn át tất cả.

<!--en:9aa572a9-->
Khi có cắt ngưỡng, các trọng số giữ mức gần như bằng nhau suốt đến epoch thứ hai mươi. Khi không cắt ngưỡng, cỡ mẫu hiệu dụng tụt xuống thấp hơn hẳn nhánh có cắt ngưỡng, chỉ còn khoảng một nửa kích thước batch. Hiện tượng bão hòa giải thích con số này. Giả sử chính sách mới chọn chắc chắn một hành động $a^*(s)$. Khi đó một mẫu tại $s$ có trọng số $1/\pi_{\theta_{\textrm{old}}}(a^* \mid s)$ nếu hành động của nó là $a^*$ (xảy ra với xác suất $\pi_{\theta_{\textrm{old}}}(a^* \mid s)$) và có trọng số bằng không trong trường hợp ngược lại. Trung bình trọng số bằng 1 còn trung bình bình phương trọng số bằng $1/\pi_{\theta_{\textrm{old}}}(a^* \mid s)$, nên khi kích thước batch tăng lên thì $N_{\textrm{eff}}/n$ tiến tới trung bình điều hòa của $\pi_{\theta_{\textrm{old}}}(a^* \mid s)$ trên các trạng thái đã ghé thăm. Với một chính sách mới khởi tạo gần như phân phối đều trên hai hành động, giá trị đó xấp xỉ một phần hai. Để kiểm chứng điều này, ta cần xác suất của mọi hành động chứ không riêng hành động được lấy mẫu; `action_probs` trả về chúng dưới dạng mảng NumPy và bản sao chưa huấn luyện `collector` chính là chính sách thu thập dữ liệu.

<!--en:454a9610-->
`action_probs` chạy chính sách qua `d2l.forward_np` (:numref:`sec_utils`), tức lượt truyền xuôi đã biên dịch mà `act` sử dụng.

<!--en:baf909fd-->
Chính sách không cắt ngưỡng đã gần như tất định và trung bình điều hòa nằm cách cỡ mẫu hiệu dụng của nhánh không cắt ngưỡng chưa đầy một phần mười, hơi thấp hơn một chút vì chính sách chưa hoàn toàn tất định. Cỡ mẫu hiệu dụng đo mức độ dàn đều của các trọng số; nó bỏ qua lợi thế cũng như những trạng thái mà chính sách mới sẽ ghé thăm, do đó nó bổ trợ cho phân kỳ và tỷ lệ cắt ngưỡng thay vì thay thế chúng.

<!--en:45a39582-->
Cuối cùng, một tác nhân có cắt ngưỡng đã huấn luyện xong khi hành động tham lam theo hành động có xác suất cao nhất nhằm loại bỏ nhiễu lấy mẫu sẽ giữ thăng bằng được thanh gỗ tới hết giới hạn thời gian:

<!--en:dd9691d3-->
### Thu thập vector hóa và minibatch

<!--en:1f63cb11-->
Vòng lặp của ta chơi trọn vẹn từng lượt tương tác trong một môi trường và cập nhật trên toàn batch. Các bản lập trình thực tế như `cleanrl/ppo.py` :cite:`Huang.Dossa.Ye.ea.2022` cho $N$ bản sao môi trường bước song song trong một tầm nhìn cố định $T$, tạo ra một bảng chữ nhật kích thước $N\times T$ gồm các bước chuyển tiếp và cắt ngang mọi lượt tương tác vẫn đang chạy tại rìa bảng chữ nhật. Tại vết cắt đó, critic cung cấp giá trị của phần tương lai chưa ghi nhận – chính là phép bootstrap mà :numref:`sec_deeprl` đã dùng tại giới hạn thời gian của CartPole. Ta thu thập một bảng chữ nhật như vậy bằng tác nhân đã huấn luyện với tám môi trường trong 32 bước:

<!--en:59b6352b-->
Tác nhân đã huấn luyện không làm đổ thanh gỗ trong vòng 32 bước nên cả tám quỹ đạo đều kết thúc tại vết cắt, và giá trị của chúng xấp xỉ $1/(1-\gamma)=100$ – giá trị chiết khấu của việc giữ thăng bằng mãi mãi. Nếu không bootstrap, GAE sẽ coi mỗi vết cắt là một lần làm đổ thanh gỗ và gán lợi thế âm rất lớn cho các hành động ngay trước vết cắt. Các môi trường vector của Gymnasium cũng tự động khởi động lại lượt tương tác vừa kết thúc: bước ngay sau khi một lượt tương tác kết thúc trả về quan sát đầu tiên của lượt tương tác mới với phần thưởng bằng không và bỏ qua hành động vừa truyền vào, vì vậy các bản lập trình che bước đó khỏi phép tính lợi thế và mất mát. Cuối cùng, mã thực tế xáo trộn bảng chữ nhật thành các minibatch rồi chạy vài epoch trên chúng (thường là bốn), nhờ vậy mỗi tỷ số được kiểm tra bốn lần thay vì hai mươi; các bước cập nhật nhỏ hơn tốn ít bộ nhớ hơn và bổ sung nhiễu gradient. Bài tập :exref:`ex_ppo-standard-recipe` sẽ xây dựng vòng lặp này.

<!--en:51d036ab-->
Thu thập vector hóa cũng làm thay đổi chi phí của một mẫu dữ liệu. Chương này đếm số bước môi trường vì trên một cánh tay robot thực, mỗi bước đều là tương tác vật lý thật. Một trình mô phỏng vật lý chạy trên GPU có thể bước đồng thời hàng nghìn bản sao robot cùng lúc :cite:`Makoviychuk.Wawrzyniak.Guo.ea.2021`, nên một bảng chữ nhật rộng hàng nghìn môi trường được thu về chỉ trong một phần nhỏ của giây và chi phí đáng kể lúc này là thời gian thực thi thực tế. PPO rất hợp với chế độ này vì batch rất lớn giúp mỗi lần cập nhật trong số ít bước cập nhật của nó đạt độ chính xác cao. Khi ngẫu nhiên hóa các tham số của trình mô phỏng để chính sách chuyển giao được sang máy thật – kỹ thuật gọi là *ngẫu nhiên hóa miền* :cite:`Tobin.Fong.Ray.ea.2017` – robot có chân có thể học đi chỉ sau vài phút huấn luyện :cite:`Rudin.Hoeller.Reist.ea.2022`. Đó là lý do PPO vẫn là lựa chọn mặc định trong lĩnh vực này, dù các phương pháp ở những mục sau cần ít bước môi trường hơn nhiều. Những phương pháp kia chiếm ưu thế khi mỗi bước tương tác diễn ra trong thế giới thực.

<!--en:d1d23f16-->
PPO cho phép tác nhân thực hiện nhiều bước cập nhật trên mỗi batch, và trên CartPole bốn epoch chạm trần chỉ với một nửa số bước môi trường so với một epoch. Phép cắt ngưỡng giới hạn quãng đường mỗi bước cập nhật làm dịch chuyển các xác suất hành động, nhưng nó chỉ chặn đường đi chứ không chặn đích đến. Entropy của các lần chạy có cắt ngưỡng vẫn giảm từ $0.65$ xuống $0.25$ nat vì hàm mục tiêu vẫn là lợi tức cộng một phần thưởng entropy nhỏ có nghiệm tối ưu gần như tất định. :numref:`sec_regularized` thay đổi chính hàm mục tiêu: giữ chính sách gần một chính sách tham chiếu cố định, qua đó dịch chuyển cả nghiệm tối ưu chứ không chỉ đường đi.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:b1def804-->
Một batch theo chính sách gồm hàng nghìn bước môi trường lẽ ra phải cung cấp thông tin cho nhiều hơn một bước gradient, nhưng những bước có độ dài bằng nhau trong không gian tham số lại có thể làm thay đổi chính sách ở những mức rất khác nhau. Lấy mẫu quan trọng đánh giá chính xác chính sách mới trên dữ liệu cũ nhưng có phương sai tăng theo hàm mũ của độ dài lượt tương tác; giữ lại một tỷ số duy nhất cho mỗi bước giúp loại bỏ tốc độ tăng đó và chuyển sang đánh giá hành động của chính sách mới tại các trạng thái của chính sách cũ. Bổ đề chênh lệch hiệu năng chỉ ra rằng phép thay thế này là sai số duy nhất của hàm mục tiêu đại diện, và TRPO chặn sai số đó bằng cách ràng buộc phân kỳ giữa phân phối hành động cũ và mới. PPO thay vào đó cắt ngưỡng đóng góp của từng mẫu vào hàm mục tiêu ngay khi tỷ số của nó rời khỏi một dải quanh 1, nhờ vậy có thể tái sử dụng mỗi batch qua vài epoch: trên CartPole, bốn epoch chạm trần chỉ với khoảng một nửa số bước môi trường so với một epoch, và phép cắt ngưỡng giữ cho tốc độ học lớn không làm sụp đổ chính sách. Tỷ lệ cắt ngưỡng, KL xấp xỉ, entropy và cỡ mẫu hiệu dụng của các tỷ số cho biết mỗi lần cập nhật đã đẩy chính sách đi xa tới đâu.

<!--en:2294243a-->
## Bài tập

<!--en:8b65e204-->
1. **Giới hạn bước cập nhật cho một logit.** ● Xét chính sách hai hành động
   $\pi_\theta(a{=}1) = \sigma(\theta)$ trong
   :numref:`fig_rl-policy-vs-parameter` cùng ba cách giới hạn một bước cập nhật
   $\theta \to \theta + \Delta$: miền tin cậy trên phân kỳ, phép cắt ngưỡng của PPO
   và ngưỡng trần lên $|\Delta|$.
    1. Hãy khai triển $D_{\textrm{KL}}\big(\pi_\theta \Vert \pi_{\theta+\Delta}\big)$
       đến bậc hai theo $\Delta$ và chứng minh rằng giá trị đó bằng
       $\frac{1}{2}\sigma'(\theta)\,\Delta^2$. Hãy tính phân kỳ chính xác của
       hai bước cập nhật với $\Delta = 2$ được vẽ trong hình, xuất phát từ
       $\theta = 0$ và từ $\theta = 6$. Bước nào trong hai bước đó nằm gọn trong miền tin cậy
       có $\Delta_{\textrm{KL}} = 0.02$?
    1. Hãy dùng dạng bậc hai để tìm $|\Delta|$ lớn nhất mà miền tin cậy này
       cho phép tại $\theta = 0$ và tại $\theta = 6$. Tại
       $\theta = 6$, hãy tính phân kỳ chính xác của hai bước có kích thước đó theo
       hai chiều ngược nhau. Vì sao dạng bậc hai ở đó kém chính xác hơn nhiều
       so với tại $\theta = 0$?
    1. Bây giờ hãy để phép cắt ngưỡng của :eqref:`eq_ppo_clip` với
       $\epsilon_{\textrm{clip}} = 0.2$ giới hạn bước cập nhật cho một mẫu có
       lợi thế dương. Bước cập nhật làm tăng xác suất của hành động được lấy mẫu,
       nên $\Delta > 0$ khi mẫu là $a = 1$ và $\Delta < 0$
       khi mẫu là $a = 2$. Hãy tìm $|\Delta|$ lớn nhất mà trên khoảng đó hàm mục tiêu
       cắt ngưỡng vẫn còn tăng đối với cả hai hành động tại $\theta = 0$ và tại
       $\theta = 6$.
    1. Giới hạn nào trong ba giới hạn trên cho phép các bước tham số lớn ở nơi
       chính sách ít nhạy với $\theta$ và chỉ cho phép các bước nhỏ ở nơi chính sách
       nhạy? Tại $\theta = 6$, với hành động lấy mẫu nào thì phép cắt ngưỡng
       lỏng hơn miền tin cậy, và với hành động nào thì chặt hơn?
   :exlabel:`ex_ppo-step-limits`

<!--en:36fddde2-->
1. **Sự bùng nổ tích các tỷ số.** Một chính sách bỏ qua trạng thái thu thập
   các lượt tương tác bằng $\pi_{\theta_{\textrm{old}}}$ và dữ liệu đó được dùng để
   đánh giá $\pi_\theta$. Ký hiệu $W_T$ là tỷ số quỹ đạo
   :eqref:`eq_traj_ratio` của một lượt tương tác dài $T$ bước.
    1. Hãy chứng minh rằng $\mathbb{E}[W_T] = 1$ và
       $\textrm{Var}[W_T] = (1 + \chi^2)^T - 1$ dưới chính sách cũ, trong đó
       $\chi^2 = \sum_a \big(\pi_\theta(a) - \pi_{\theta_{\textrm{old}}}(a)\big)^2 / \pi_{\theta_{\textrm{old}}}(a)$.
       Hãy kiểm tra lại giá trị $1.04^T - 1$ nêu trong bài với
       $\pi_{\theta_{\textrm{old}}} = (0.5, 0.5)$ và $\pi_\theta = (0.6, 0.4)$.
    1. Khi số lượng lượt tương tác $n$ tăng lên, cỡ mẫu hiệu dụng
       của các trọng số $W_T$ tiến tới $n / \mathbb{E}[W_T^2]$. Với hai
       chính sách ở câu (a), tại giá trị $n$ nào thì giới hạn này bằng 1 khi
       $T = 200$? Hãy mô phỏng một batch gồm bấy nhiêu lượt tương tác (số bước
       có $a = 1$ trong một lượt tương tác tuân theo phân phối nhị thức) và tính
       cỡ mẫu hiệu dụng của nó. Vì sao batch mô phỏng lại cho cỡ mẫu hiệu dụng
       lớn hơn nhiều so với giới hạn lý thuyết? Đại lượng nào trong hai đại lượng đó phản ánh đúng
       phương sai của ước lượng có trọng số quan trọng?
    1. Hàm mục tiêu đại diện theo từng bước :eqref:`eq_surrogate` gán trọng số cho mỗi bước bằng một
       tỷ số đơn lẻ $\rho_t$. Phương sai của trọng số đó ở đây bằng bao nhiêu, và
       xấp xỉ nào trong :eqref:`eq_surrogate` làm cho nó độc lập với
       $T$?
   :exlabel:`ex_ppo-exploding-product`

<!--en:2acf163f-->
1. **Các thông số chẩn đoán ước lượng đại lượng gì.** ● Cố định một trạng thái $s$, lấy mẫu
   $a \sim \pi_{\theta_{\textrm{old}}}(\cdot \mid s)$ và đặt
   $\rho = \pi_\theta(a \mid s) / \pi_{\theta_{\textrm{old}}}(a \mid s)$.
    1. KL xấp xỉ của `ppo_epochs` lấy trung bình $k_1 = -\log \rho$ trên toàn
       batch. Hãy chứng minh rằng
       $\mathbb{E}[k_1] = D_{\textrm{KL}}\big(\pi_{\theta_{\textrm{old}}}(\cdot \mid s) \Vert \pi_\theta(\cdot \mid s)\big)$.
       Sau đó hãy chứng minh rằng $k_3 = (\rho - 1) - \log \rho$ có cùng kỳ vọng
       và không âm với mọi mẫu. Hãy khai triển cả hai ước lượng đến bậc hai
       theo $\rho - 1$. Vì sao $k_3$ có phương sai nhỏ hơn nhiều so với
       $k_1$ khi chính sách thay đổi ít? `cleanrl/ppo.py` ghi nhận cả hai.
    1. Bài tập :exref:`ex_ppo-exploding-product`b sử dụng giới hạn
       $n / \mathbb{E}[w^2]$ cho cỡ mẫu hiệu dụng của $n$ trọng số độc lập
       $w$ có $\mathbb{E}[w] = 1$. Hãy suy ra giới hạn này bằng luật
       số lớn. Sau đó hãy chứng minh rằng $\mathbb{E}[\rho^2] = 1 + \chi^2$, từ đó
       cỡ mẫu hiệu dụng của các trọng số $\rho$ chia cho $n$
       tiến tới $1 / (1 + \chi^2)$, trong đó

       $$\chi^2 = \sum_a \frac{\big(\pi_\theta(a \mid s) - \pi_{\theta_{\textrm{old}}}(a \mid s)\big)^2}{\pi_{\theta_{\textrm{old}}}(a \mid s)}.$$

       Hãy chứng minh rằng $\chi^2 \approx 2 D_{\textrm{KL}}$ đến bậc hai theo độ thay đổi
       của chính sách.
    1. Khi các trạng thái được lấy từ một batch, $\chi^2$ trở thành trung bình của nó trên các
       trạng thái đã ghé thăm. Hai tỷ lệ
       `ess[name][-1]` trong :numref:`subsec_ppo_diagnostics` ngụ ý những giá trị nào của $\chi^2$? Hệ thức
       bậc hai ở câu (b) dự đoán KL xấp xỉ bằng bao nhiêu cho mỗi nhánh?
       Hãy so sánh từng dự đoán với ước lượng $k_1$ trên cùng các tỷ số đó bằng cách tính
       `(-np.log(rhos[arm][-1])).mean()` cho từng nhánh `arm`. Với
       tác nhân nào thì hệ thức bậc hai không còn đúng? Ngoài độ lớn của
       thay đổi chính sách, các tỷ số đo trên chính batch dùng để huấn luyện chính sách đã vi phạm
       giả thiết nào của câu (b)?

   *Phỏng theo John Schulman,
   [Approximating KL Divergence](http://joschu.net/blog/kl-approx.html),
   hai ước lượng $k_1$ và $k_3$.*
   :exlabel:`ex_ppo-diagnostics-estimate`

<!--en:19bf5cb7-->
1. [code] **Dừng sớm theo KL.** ● Bên cạnh phép cắt ngưỡng, một bản lập trình có thể
   ngừng tái sử dụng batch ngay khi chính sách đã dịch chuyển đủ xa. Bản PPO của Spinning Up
   tính KL xấp xỉ trước mỗi lượt chạy và kết thúc các lượt chạy trên
   batch ngay khi giá trị này vượt quá $1.5$ lần `target_kl` (mặc định là $0.01$).
    1. Hãy thay lời gọi `ppo_epochs` trong `train_ppo` bằng một vòng lặp gồm các lượt chạy
       đơn lẻ `ppo_epochs(..., 1, ...)`, giống vòng lặp thu thập `rhos` trong
       :numref:`subsec_ppo_diagnostics`. Trước mỗi lượt chạy, hãy tính
       KL xấp xỉ từ `log_prob_np` và áp dụng quy tắc dừng. Hãy ghi lại
       số lượt chạy đã dùng trên mỗi batch.
    1. Hãy chạy biến thể không cắt ngưỡng kèm dừng sớm trên tám hạt giống của
       thí nghiệm cắt bỏ. Riêng quy tắc dừng sớm có ngăn được sự sụp đổ không? Số
       lượt chạy trên mỗi batch thay đổi như thế nào trong quá trình huấn luyện?
    1. Hãy chạy thêm cả biến thể có cắt ngưỡng kèm dừng sớm. Cơ chế nào trong hai
       cơ chế là yếu tố thực sự giới hạn mức thay đổi chính sách của mỗi batch trong lần chạy này? Câu trả lời
       cho thấy điều gì về cách mô tả phép cắt ngưỡng như một miền tin cậy?

   *Phỏng theo Joshua Achiam,
   [Spinning Up in Deep RL](https://github.com/openai/spinningup/blob/master/spinup/algos/pytorch/ppo/ppo.py),
   bản lập trình PPO với dừng sớm theo `target_kl`.*

<!--en:9216e3f5-->
1. [code] **Công thức tiêu chuẩn.** ●● Hãy xây dựng vòng lặp mà
   :numref:`subsec_ppo_vectorized` mô tả: tám môi trường trong một
   `gym.vector.SyncVectorEnv` bước 32 bước mỗi lần cập nhật, tính GAE trên
   bảng chữ nhật kích thước $32 \times 8$ với giá trị critic tại mỗi vết cắt và che bỏ
   bước tự động đặt lại, sau đó chạy bốn epoch trên bảng chữ nhật theo
   các minibatch kích thước 64 đã xáo trộn, trong đó mỗi minibatch thực hiện một lượt `ppo_epochs`
   với lợi thế được chuẩn hóa riêng và một bước `fit_value` hướng tới
   mục tiêu lợi tức $\lambda$ được tính trước các epoch. Hãy dùng tốc độ học
   $10^{-3}$ cho cả hai mạng.
    1. Hãy huấn luyện ba hạt giống và ghi lại số bước môi trường cho tới khi tám
       lượt tương tác hoàn tất gần nhất đạt trung bình ít nhất 475. Một bản lập trình
       đúng cần khoảng 45 000 bước, dao động từ 35 000 đến 55 000 trên
       hầu hết các hạt giống: nhiều hơn nhánh bốn epoch của thí nghiệm tái sử dụng trong
       :numref:`subsec_ppo_reuse` vốn cần khoảng 25 000 bước.
    1. Hãy nâng tốc độ học của critic lên $10^{-2}$ (bằng tốc độ học trong vòng lặp của ta)
       và giữ tốc độ học của actor ở $10^{-3}$. Khi đó một bản lập trình đúng
       đạt mức 475 chỉ sau khoảng 15 000 đến 20 000 bước, ít hơn mọi nhánh trong
       thí nghiệm tái sử dụng.
       Mạng nào đã kìm hãm lần chạy ở câu (a)? Vòng lặp của ta với cùng hai tốc độ học đó
       nhưng không vector hóa và không chia minibatch cần khoảng 35 000 đến 40 000
       bước. Các bảng chữ nhật ngắn đã làm thay đổi tần suất cập nhật
       chính sách trên mỗi bước môi trường như thế nào?
    1. Hãy gỡ bỏ mặt nạ che bước tự động đặt lại. Lần chạy có còn học được không?
       Phiên bản không che đã đưa thêm những bước chuyển tiếp nào vào mục tiêu của critic,
       và vì sao CartPole hầu như không bị ảnh hưởng bởi chúng?
   :exlabel:`ex_ppo-standard-recipe`

<!--en:b65e1265-->
1. **Cận cải thiện đơn điệu.** ●● Bài tập này chứng minh
   :eqref:`eq_trpo_bound` bằng lập luận ghép cặp của
   :citet:`Schulman.Levine.Abbeel.ea.2015`. Xét một tác vụ tầm nhìn vô hạn
   với $\gamma < 1$ và viết gọn $\pi = \pi_{\theta_{\textrm{old}}}$,
   $\tilde{\pi} = \pi_\theta$, $A = A^{\textrm{old}}$ cùng
   $\bar{A}(s) = \sum_a \tilde{\pi}(a \mid s)\, A(s, a)$. Đặt
   $\Delta_{\textrm{TV}} = \max_s D_{\textrm{TV}}\big(\pi(\cdot \mid s), \tilde{\pi}(\cdot \mid s)\big)$
   với khoảng cách biến thiên toàn phần
   $D_{\textrm{TV}}(p, q) = \frac{1}{2} \sum_a |p(a) - q(a)|$.
    1. Hãy chứng minh từ :eqref:`eq_perf_diff` rằng
       $J(\theta) - J(\theta_{\textrm{old}}) = \sum_t \gamma^t \mathbb{E}_{s_t \sim \tilde{\pi}}\big[\bar{A}(s_t)\big]$
       và hàm mục tiêu đại diện quần thể :eqref:`eq_pop_surrogate` bằng
       $\bar{L}(\theta) = \sum_t \gamma^t \mathbb{E}_{s_t \sim \pi}\big[\bar{A}(s_t)\big]$,
       trong đó $s_t \sim \pi$ ký hiệu phân phối trạng thái tại thời điểm $t$ dưới
       chính sách $\pi$.
    1. Hai phân phối có khoảng cách biến thiên toàn phần $\Delta_{\textrm{TV}}$
       có thể được ghép cặp: tồn tại một phân phối đồng thời của $(a, \tilde{a})$ có
       các phân phối biên $\pi(\cdot \mid s)$ và $\tilde{\pi}(\cdot \mid s)$ sao cho
       $P(a \neq \tilde{a}) \leq \Delta_{\textrm{TV}}$ tại mọi trạng thái.
       Hãy dùng đẳng thức $\mathbb{E}_{a \sim \pi}[A(s, a)] = 0$ để chứng minh rằng
       $|\bar{A}(s)| \leq 2\Delta_{\textrm{TV}} A_{\max}$.
    1. Hãy cho cả hai chính sách chạy từ cùng trạng thái khởi đầu với các hành động ghép cặp ở
       mọi bước, và gọi $m_t$ là số bước trước thời điểm $t$ mà tại đó hai
       hành động khác nhau. Trên biến cố $m_t = 0$, hai quỹ đạo trùng khít nhau
       cho tới thời điểm $t$. Hãy chứng minh rằng

       $$\big|\mathbb{E}_{s_t \sim \tilde{\pi}}[\bar{A}(s_t)] - \mathbb{E}_{s_t \sim \pi}[\bar{A}(s_t)]\big| \leq 4\Delta_{\textrm{TV}} \big(1 - (1 - \Delta_{\textrm{TV}})^t\big) A_{\max}.$$
    1. Hãy lấy tổng theo $t$ để thu được

       $$\big|J(\theta) - J(\theta_{\textrm{old}}) - \bar{L}(\theta)\big| \leq \frac{4 \Delta_{\textrm{TV}}^2 \gamma A_{\max}}{(1-\gamma)^2},$$

       rồi hoàn tất chứng minh bằng bất đẳng thức $D_{\textrm{TV}}^2 \leq D_{\textrm{KL}}$.
    1. Hãy tính hệ số $4\gamma / (1-\gamma)^2$ tại $\gamma = 0.99$.
       Hãy dùng câu (b) để chứng minh rằng
       $\bar{L}(\theta) \leq 2\Delta_{\textrm{TV}} A_{\max} / (1-\gamma)$.
       Kết hợp với bất đẳng thức của Pinsker $D_{\textrm{KL}} \geq 2 D_{\textrm{TV}}^2$,
       hãy chứng minh rằng cận trên chỉ bảo chứng được sự cải thiện khi
       $\Delta_{\textrm{TV}} < (1-\gamma) / (4\gamma)$. Khi đó
       $\bar{L}(\theta)$ của một bước được bảo chứng có thể lớn tối đa bao nhiêu tính theo đơn vị $A_{\max}$?
       Hãy so sánh giới hạn này trên $\Delta_{\textrm{TV}}$ với độ biến thiên toàn phần
       $\sqrt{\Delta_{\textrm{KL}} / 2}$ mà bất đẳng thức của Pinsker cho phép tại
       một trạng thái có phân kỳ bằng ngân sách
       $\Delta_{\textrm{KL}} = 0.01$ mà
       :citet:`Schulman.Levine.Abbeel.ea.2015` sử dụng trong toàn bộ thí nghiệm của họ.
   :exlabel:`ex_ppo-monotonic-bound`

<!--en:0d6f9602-->
1. [extended] **Xây dựng TRPO từ các thành phần đã có.** ●● Hãy thay lời gọi `ppo_epochs` trong
   `train_ppo` bằng một bước cập nhật TRPO :cite:`Schulman.Levine.Abbeel.ea.2015` cho
   bài toán có ràng buộc :eqref:`eq_trpo_constraint` với
   $\Delta_{\textrm{KL}} = 0.01$, đồng thời giữ nguyên critic và các lợi thế.
   Hãy xem các tham số của `ac.policy` như một vector phẳng duy nhất và
   đóng băng xác suất hành động của chính sách thu thập dữ liệu
   `action_probs(ac, b.obs)` cùng với `logp_old`.
    1. Hãy tính gradient $\mathbf{g}$ của hàm mục tiêu đại diện :eqref:`eq_surrogate`
       tại $\theta_{\textrm{old}}$. Hãy viết một hàm trả về
       tích Fisher-vector $F\mathbf{v}$ – tức ma trận Hesse của phân kỳ trung bình
       trên các trạng thái của batch tại $\theta_{\textrm{old}}$ tác động lên
       vector $\mathbf{v}$ – bằng cách lấy đạo hàm lần thứ hai trên gradient của phân kỳ
       đó. Hãy kiểm tra kết quả với sai phân hữu hạn của gradient.
    1. Hãy giải xấp xỉ hệ $F\mathbf{x} = \mathbf{g}$ bằng mười vòng lặp
       gradient liên hợp rồi co giãn bước cập nhật thành $\xi\mathbf{x}$ với
       $\xi = \sqrt{2\Delta_{\textrm{KL}} / \mathbf{x}^\top F \mathbf{x}}$.
       Hãy chia đôi $\xi$ liên tiếp cho tới khi phân kỳ trung bình đo được không vượt quá
       $\Delta_{\textrm{KL}}$ và hàm mục tiêu đại diện tăng lên.
    1. Hãy huấn luyện ba hạt giống và so sánh chúng với các lần chạy có cắt ngưỡng trong
       :numref:`subsec_ppo_ablation`: đường cong học, phân kỳ đo được
       ở mỗi lần cập nhật và số lần chia đôi bước. Mỗi phương pháp tiêu tốn bao nhiêu phép tính gradient và
       tích Fisher-vector trên mỗi batch?
    1. :citet:`Engstrom.Ilyas.Santurkar.ea.2020` nhận thấy PPO và TRPO
       đạt hiệu năng tương đương khi các lựa chọn ở cấp độ mã nguồn được khớp giống nhau. Ở đây hai phương pháp
       dùng chung mọi lựa chọn ngoại trừ bước cập nhật chính sách. Phép so sánh của bạn
       có đồng nhất với nhận định đó không?
   :exlabel:`ex_ppo-trpo`

<!--en:fe4caa17-->
[Thảo luận](https://d2l.discourse.group/t/36802)

<!--en:345d6ff1-->
Miền tin cậy và tối ưu chính sách gần kề<br>**khoảng cách tham số và chính sách · lấy mẫu quan trọng · bổ đề chênh lệch hiệu năng · TRPO · cắt ngưỡng PPO · chẩn đoán batch**

<!--en:ec0e327f-->
::: {.slide title="Vì sao một bước gradient làm lãng phí batch 4000 bước"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:71c5dd2b-->
- **Khai thác chưa hết thông tin:** Hàng nghìn bước chuyển tiếp chứa nhiều tín hiệu hơn hẳn mức mà một bước bậc nhất đơn lẻ có thể hấp thụ.

<!--en:e95315d2-->
- **Vì sao tái sử dụng nhiều epoch ngây thơ thất bại:** Ngay sau khi $\theta$ cập nhật dù chỉ một lần, batch dữ liệu đã thuộc về chính sách cũ $\pi_{\theta_{\textrm{old}}}$, và việc chạy lặp nhiều lượt không rào chắn sẽ đẩy xác suất hành động sụp đổ không thể phục hồi.

<!--en:e789a251-->
::: {.slide title="Khoảng cách tham số không kiểm soát được khoảng cách chính sách"}

<!--en:b45158bc-->
[Hình học không gian chính sách]{.kicker}

<!--en:a48e41d5-->
- Xét chính sách Bernoulli 1 tham số $\pi_\theta(a{=}1) = \sigma(\theta) = (1 + e^{-\theta})^{-1}$ dưới hai bước tham số bằng nhau $\Delta \theta = 2$ (Achiam, 2017):
  - Tại $\theta = 0$ (độ dốc $\sigma'(0) = 0.25$): $\pi(a{=}1)$ nhảy vọt từ **$0.50 \to 0.88$**.
  - Tại $\theta = 6$ (độ dốc $\sigma'(6) \approx 0.0025$): $\pi(a{=}1)$ hầu như đứng yên từ **$0.9975 \to 0.9997$**.

<!--en:d03d0cca-->
- **Bẫy bão hòa:** Tại $\theta = 6$, hàm điểm $\nabla_\theta \log \pi_\theta(a{=}1) = 1 - \sigma(6) \approx 0.0025$ gần như triệt tiêu trong khi $a{=}2$ cứ $400$ lần thử mới xuất hiện một lần, giam cứng các bộ học theo chính sách.

<!--en:f1f35ab3-->
::: {.slide title="Phép đổi độ đo: đánh giá chính sách mới trên dữ liệu cũ"}

<!--en:bf736773-->
[Lấy mẫu quan trọng]{.kicker}

<!--en:0f6c722b-->
- **Triệt tiêu động lực môi trường:** Phân phối đầu $\mu_0(s_0)$ và xác suất chuyển trạng thái $P(s_{t+1} \mid s_t, a_t)$ giản ước hoàn toàn trong tỷ số $P(\tau; \theta) / P(\tau; \theta_{\textrm{old}})$, chỉ còn lại $\prod_{t=0}^{T-1} \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\textrm{old}}}(a_t \mid s_t)}$.

<!--en:ba7282ef-->
::: {.slide title="Vì sao trọng số quan trọng toàn quỹ đạo bùng nổ"}

<!--en:e2fdd1e5-->
[Lời nguyền tầm nhìn]{.kicker}

<!--en:6108d254-->
- **Phương sai tăng hàm mũ:** Ngay cả khi mỗi tỷ số bước $\rho_t \in \{0.8, 1.2\}$ có phương sai rất nhỏ là $0.04$, tích $W_T = \prod_{t=0}^{T-1} \rho_t$ vẫn có phương sai $\textrm{Var}(W_T) = 1.04^T - 1$.

<!--en:078fd999-->
- **Sụp đổ ở CartPole 500 bước:** Tại $T = 500$, $\textrm{Var}(W_T) = 3.3 \times 10^8$, khiến một quỹ đạo đơn lẻ thao túng cả batch; PPO khắc phục bằng cách chỉ giữ tỷ số một bước $\rho_t(\theta)$.

<!--en:4b090456-->
::: {.slide title="Hàm mục tiêu đại diện theo từng bước"}

<!--en:1c1ddd02-->
[Xấp xỉ cục bộ]{.kicker}

<!--en:303a02e5-->
Để xóa bỏ mức tăng hàm mũ theo độ dài tầm nhìn, ta bỏ tích lịch sử $\rho_0 \cdots \rho_{t-1}$ (phần hiệu chỉnh phân phối trạng thái tại thời điểm $t$) và chỉ giữ **tỷ số xác suất một bước** $\rho_t(\theta)$:

<!--en:c7c17a58-->
- **Nhất quán bậc nhất:** Tại $\theta = \theta_{\textrm{old}}$, mọi tỷ số đều thỏa $\rho_t(\theta_{\textrm{old}}) = 1$ và $\nabla_\theta \rho_t(\theta_{\textrm{old}}) = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$, nên $\nabla_\theta \hat{L}(\theta_{\textrm{old}})$ trùng khít gradient chính sách tiêu chuẩn.

<!--en:fde2f17d-->
- **Phần đã lược bỏ:** Hàm đại diện $\hat{L}(\theta)$ đánh giá xác suất hành động của chính sách *mới* trên phân phối ghé thăm trạng thái của chính sách *cũ*.

<!--en:927b6f28-->
::: {.slide title="Bổ đề chênh lệch hiệu năng"}

<!--en:55053c6f-->
[Phân rã lợi tức chính xác]{.kicker}

<!--en:f6625ee6-->
- **Chứng minh rút gọn ống lồng (Kakade và Langford, 2002):** Lấy tổng $\gamma^t(r_t + \gamma V^{\textrm{old}}(s_{t+1}) - V^{\textrm{old}}(s_t))$ triệt tiêu ống lồng còn $R(\tau) - V^{\textrm{old}}(s_0)$.

<!--en:a3f8a8c0-->
- **Sai số hàm đại diện:** Hàm đại diện quần thể $\bar{L}(\theta)$ đơn giản là thay phân phối chiếm giữ trạng thái mới $d^{\pi_\theta}_\gamma(s)$ bằng phân phối cũ $d^{\pi_{\theta_{\textrm{old}}}}_\gamma(s)$.

<!--en:6b9d9925-->
::: {.slide title="Cải thiện đơn điệu và cận miền tin cậy (TRPO)"}

<!--en:414a73ea-->
[Từ lý thuyết tới TRPO]{.kicker}

<!--en:2b62a928-->
- **Cận Kakade–Langford / Schulman:** Độ lệch giữa mức cải thiện thật $J(\theta) - J(\theta_{\textrm{old}})$ và $\bar{L}(\theta)$ bị chặn bởi độ phân kỳ KL xấu nhất qua các trạng thái:
  $$J(\theta) \ge J(\theta_{\textrm{old}}) + \bar{L}(\theta) - \frac{4\gamma A_{\max}}{(1-\gamma)^2} \max_s D_{\textrm{KL}}(\pi_{\theta_{\textrm{old}}} \Vert \pi_\theta)$$

<!--en:1db3b538-->
- **TRPO (Schulman và cộng sự, 2015):** Vì $4\gamma/(1-\gamma)^2 \approx 40{,}000$ tại $\gamma=0.99$ quá bảo thủ, TRPO cực đại hóa $\hat{L}(\theta)$ dưới ràng buộc KL trung bình $\bar{D}_{\textrm{KL}} \le \Delta_{\textrm{KL}} = 0.01$ thông qua phương pháp gradient liên hợp.

<!--en:85da90ea-->
::: {.slide title="PPO: cắt ngưỡng bậc nhất trong không gian tỷ số chính sách"}

<!--en:8437012b-->
[Tối ưu chính sách gần kề]{.kicker}

<!--en:7a48b182-->
- **PPO (Schulman và cộng sự, 2017)** thay ràng buộc tích Fisher–vector bậc hai của TRPO bằng hàm đại diện cắt ngưỡng bậc nhất ($\epsilon_{\textrm{clip}} = 0.2$):
  $$L^{\textrm{CLIP}}(\theta) = \frac{1}{N} \sum_{i,t} \min\Big(\rho_t^i \hat{A}_t^i,\ \textrm{clip}(\rho_t^i, 1-\epsilon_{\textrm{clip}}, 1+\epsilon_{\textrm{clip}})\hat{A}_t^i\Big)$$

<!--en:33e2322e-->
- **Cận dưới bi quan:** Khi $\hat{A}_t > 0$, hàm mục tiêu đi ngang phía trên $\rho_t = 1 + \epsilon_{\textrm{clip}}$ (gradient bằng không); khi $\hat{A}_t < 0$, hàm đi ngang phía dưới $1 - \epsilon_{\textrm{clip}}$, triệt tiêu động lực đẩy tỷ số ra ngoài đoạn $[0.8, 1.2]$.

<!--en:7676fd1e-->
::: {.slide title="Vì sao tỷ số vẫn vượt ra ngoài dải cắt ngưỡng – và phần thưởng entropy"}

<!--en:9a67a6d8-->
[Tinh tế trong tối ưu hóa]{.kicker}

<!--en:0f5dba15-->
- **Ghép nối mạng dùng chung và quán tính:** Các bước chuyển tiếp chưa bị cắt ngưỡng trong batch vẫn làm dịch chuyển bộ trọng số chung $\theta$ của những bước đã bị cắt ngưỡng, cộng thêm bộ tích lũy mômen bậc nhất $m_t$ của Adam tiếp tục trượt theo đà.

<!--en:9592a239-->
- **Độ dốc phía bất lợi và thưởng entropy (`0.01`):** Các mẫu trôi qua biên phía bất lợi ($\rho < 0.8$ khi $\hat{A} > 0$) vẫn giữ nguyên độ dốc kéo ngược về trong dải, đồng thời $+\beta_H H(\pi_\theta)$ giữ xác suất tránh xa $0$ và $1$.

<!--en:ff52c79f-->
::: {.slide title="Lập trình hàm mục tiêu đại diện có cắt ngưỡng và không cắt ngưỡng"}

<!--en:8f069e89-->
[Thành phần mã cơ bản]{.kicker}

<!--en:3c0edbb7-->
Ta lập trình cả hàm mục tiêu PPO có cắt ngưỡng lẫn hàm mục tiêu trọng số quan trọng không cắt ngưỡng ($\rho_t \hat{A}_t$) để thí nghiệm cắt bỏ so sánh chúng trong cùng điều kiện:

<!--en:512336f8-->
Trong thiết lập CartPole (`ActorCritic.mlp(4, 2)` với các tầng `tanh` 64 đơn vị và tốc độ học Adam $10^{-2}$), ta dùng GAE với $\gamma = 0.99$, $\lambda = 0.95$, `critic_steps = 20` và `num_epochs = 20` lượt chạy actor trên mỗi batch 8 lượt tương tác.

<!--en:9c4b97ae-->
::: {.slide title="Cập nhật actor đa epoch và chẩn đoán trực tiếp" layout="tight" only="pytorch"}

<!--en:44740089-->
[Vòng lặp epoch bên trong]{.kicker}

<!--en:b1cd7fb1-->
Trước mỗi lượt trong `num_epochs` lượt chạy trên batch đã đóng băng `(obs, act, adv, logp_old)`, `ppo_epochs` ghi lại ba đại lượng vô hướng chẩn đoán: **tỷ lệ cắt ngưỡng**, **KL xấp xỉ** $\frac{1}{N}\sum (\log \pi_{\theta_{\textrm{old}}} - \log \pi_\theta)$ và **entropy chính sách**:

<!--en:a60b7773-->
::: {.slide title="Cập nhật actor đa epoch và chẩn đoán trực tiếp (tiếp)" layout="tight" only="pytorch"}

<!--en:44740089-2-->
[Vòng lặp epoch bên trong]{.kicker}

<!--en:1c76b3f2-->
Mỗi lượt chạy cập nhật actor theo trung bình hàm mục tiêu đại diện có cắt ngưỡng cộng phần thưởng entropy và ghi lại ba thông số chẩn đoán:

<!--en:4553b26a-->
::: {.slide title="Cập nhật actor đa epoch và chẩn đoán trực tiếp" layout="tight" only="jax"}

<!--en:44740089-3-->
[Vòng lặp epoch bên trong]{.kicker}

<!--en:b1cd7fb1-2-->
Trước mỗi lượt trong `num_epochs` lượt chạy trên batch đã đóng băng `(obs, act, adv, logp_old)`, `ppo_epochs` ghi lại ba đại lượng vô hướng chẩn đoán: **tỷ lệ cắt ngưỡng**, **KL xấp xỉ** $\frac{1}{N}\sum (\log \pi_{\theta_{\textrm{old}}} - \log \pi_\theta)$ và **entropy chính sách**:

<!--en:e0b13df8-->
::: {.slide title="Cập nhật actor đa epoch và chẩn đoán trực tiếp (tiếp)" layout="tight" only="jax"}

<!--en:44740089-4-->
[Vòng lặp epoch bên trong]{.kicker}

<!--en:9474d9b5-->
Một bước biên dịch trả về các thông số chẩn đoán đo được trước khi cập nhật; `ppo_epochs` chạy `num_epochs` bước như vậy trên batch đã đệm:

<!--en:297fc889-->
::: {.slide title="Vòng lặp huấn luyện PPO hoàn chỉnh"}

<!--en:36914a72-->
[Vòng lặp bên ngoài]{.kicker}

<!--en:1b2e0418-->
Mỗi vòng lặp ngoài thu thập 8 lượt tương tác, đóng băng các lợi thế GAE đã chuẩn hóa (tính bằng critic trước khi khớp lại) cùng log-xác suất cũ, khớp lại critic trong 20 bước hướng tới lợi tức $\lambda$ rồi chạy `ppo_epochs`:

<!--en:a43b5020-->
::: {.slide title="Vòng lặp huấn luyện PPO hoàn chỉnh (tiếp)"}

<!--en:36914a72-2-->
[Vòng lặp bên ngoài]{.kicker}

<!--en:d03c6635-->
Mỗi vòng lặp: thu thập quỹ đạo, đóng băng lợi thế và log-xác suất cũ, khớp lại critic rồi chạy các epoch của actor:

<!--en:d603e5e5-->
::: {.slide title="Tái sử dụng batch giảm một nửa số bước môi trường cần thiết"}

<!--en:a7187495-->
[Hiệu quả mẫu]{.kicker}

<!--en:5e025b69-->
- Trên 8 hạt giống giới hạn ở $50{,}000$ bước môi trường, chạy **4 epoch** mỗi batch chạm trần lợi tức ($475+$) sau **$\sim 25{,}000$ bước** – bằng một nửa số bước và một nửa số đợt thu thập so với 1 epoch ($\ge 50{,}000$ bước).

<!--en:106c4043-->
- Ở mức 1 epoch mỗi batch, mọi tỷ số đều là $\rho_t = 1$ và phép cắt ngưỡng không bao giờ kích hoạt, đưa PPO suy biến về actor-critic dùng GAE.

<!--en:09d7116d-->
- Tăng mức tái sử dụng từ 4 lên 20 epoch chỉ giúp tăng tốc thêm đôi chút nhưng vẫn hoàn toàn ổn định nhờ phép cắt ngưỡng.

<!--en:d87320f1-->
::: {.slide title="Thí nghiệm cắt bỏ: điều gì xảy ra nếu bỏ cắt ngưỡng ở 20 epoch?"}

<!--en:a4b31f09-->
[Thí nghiệm cắt bỏ phép cắt ngưỡng]{.kicker}

<!--en:68c49a63-->
- Ở tốc độ học $10^{-2}$ và 20 epoch mỗi batch, **toàn bộ các hạt giống PPO có cắt ngưỡng (8/8)** đều đạt 500 và giữ vững tác vụ trên mức 250.

<!--en:220b0d08-->
- **Khi bỏ cắt ngưỡng**, các lượt cập nhật không được bảo vệ lặp đi lặp lại đẩy chính sách vào vùng bão hòa: trên 64 hạt giống, chỉ $\sim 1$ trên $20$ giữ vững được tác vụ và **một nửa tê liệt** ở lợi tức $\sim 9$ (đẩy xe theo một chiều cho đến khi thanh gỗ đổ).

<!--en:55b34704-->
- Giảm tốc độ học của actor đi $10\times$ xuống $10^{-3}$ ngăn được sự sụp đổ khi không cắt ngưỡng nhưng làm chậm hội tụ từ $24\text{k}$ lên $\sim 40\text{k}$ bước.

<!--en:8c2d6e88-->
::: {.slide title="Giám sát PPO: tỷ lệ cắt ngưỡng và KL xấp xỉ"}

<!--en:c43d1777-->
[Chẩn đoán huấn luyện]{.kicker}

<!--en:0979ecb9-->
- Vì mất mát gradient chính sách luôn gần không bất kể hiệu năng, ta giám sát **tỷ lệ cắt ngưỡng** và **KL xấp xỉ** qua 20 epoch bên trong mỗi batch.

<!--en:8d528925-->
- Tại epoch 1, $\rho_t = 1$ nên cả hai đều bằng $0$. Trong PPO có cắt ngưỡng, tỷ lệ nằm ngoài dải đạt đỉnh quanh epoch 5–6 ($\sim 8$–$10\%$) rồi **giảm đi một nửa** vào epoch 20.

<!--en:d4b5f38f-->
- **Vì sao tỷ lệ này giảm?** Các mẫu vượt khỏi dải ở phía *bất lợi* ($\rho < 0.8$ khi $\hat{A} > 0$) vẫn giữ nguyên gradient không cắt ngưỡng nên được kéo trở lại vào trong dải.

<!--en:e23b8b0d-->
::: {.slide title="Suy giảm entropy chính sách: có cắt ngưỡng và không cắt ngưỡng"}

<!--en:0c7bed25-->
[Chẩn đoán bão hòa]{.kicker}

<!--en:f5886b19-->
- **Sự dứt khoát có kiểm soát:** PPO có cắt ngưỡng giảm dần entropy chính sách từ $0.65$ xuống $0.25\text{ nats}$ qua 60 lần cập nhật khi làm chủ CartPole, được làm chậm lại nhờ phần thưởng `entropy_coef = 0.01`.

<!--en:18353dab-->
- **Bão hòa khi không cắt ngưỡng:** Nếu thiếu phép cắt ngưỡng, entropy chính sách lao dốc nhanh về $0\text{ nats}$ khi các lượt cập nhật lặp lại đẩy xác suất hành động về $0$ và $1$.

<!--en:6c5dc029-->
::: {.slide title="Suy sụp tỷ số và cỡ mẫu hiệu dụng" layout="tight"}

<!--en:57b01190-->
[Chẩn đoán trọng số quan trọng]{.kicker}

<!--en:8d819336-->
- Sau 20 lượt chạy trên cùng batch ban đầu, các tỷ số có cắt ngưỡng vẫn quây quần gần $1.0$, trong khi các tỷ số không cắt ngưỡng dồn đống gần $0$ và $2 \approx 1/\pi_{\theta_{\textrm{old}}}(a^*)$.

<!--en:80d07de8-->
::: {.slide title="Suy sụp tỷ số và cỡ mẫu hiệu dụng (tiếp)" layout="tight"}

<!--en:57b01190-2-->
[Chẩn đoán trọng số quan trọng]{.kicker}

<!--en:8470dad8-->
- **Cỡ mẫu hiệu dụng ($N_{\textrm{eff}} = 1 / \sum_j \bar{w}_j^2$):** PPO có cắt ngưỡng giữ lại **$N_{\textrm{eff}}/N \approx 96\%$–$97\%$** kích thước batch ở epoch 20, trong khi sự bão hòa không cắt ngưỡng làm giảm $N_{\textrm{eff}}/N$ xuống còn khoảng một nửa ($\approx 47\%$–$55\%$, gần trung bình điều hòa của $\pi_{\theta_{\textrm{old}}}(a^* \mid s)$).

<!--en:134ff6d0-->
::: {.slide title="PPO thực tế: thu thập vector hóa và bootstrap tại vết cắt"}

<!--en:5012f40d-->
[Kiến trúc hệ thống]{.kicker}

<!--en:361bdcc6-->
Các bản lập trình thực tế (`cleanrl/ppo.py`) cho $N = 8$ môi trường song song bước theo tầm nhìn cố định $T = 32$ để tạo bảng chữ nhật thu thập cỡ $32 \times 8$, bootstrap tại rìa và huấn luyện trên các minibatch đã xáo trộn:

<!--en:58ff8598-->
**Hai cạm bẫy trong thực tế:** (1) Các lượt tương tác chưa kết thúc tại bước $T$ phải bootstrap bằng $\hat{V}(s_T) \approx 100$ thay vì bằng không; (2) `SyncVectorEnv` của Gymnasium tự động đặt lại ở bước *ngay sau* khi kết thúc, nên bước chuyển tiếp đó phải được che khỏi GAE.

<!--en:f1135f78-->
::: {.slide title="Kiểm tra khái niệm: ngưỡng cắt và vết cắt cụt"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:7c8d0c29-->
Hãy kiểm tra trực giác qua ba phép tính cụ thể:

<!--en:ac454583-->
1. **Đồng nhất thức ở lượt đầu tiên:** Tại epoch 1 của một batch mới mà các lợi thế $\hat{A}_t$ đã được chuẩn hóa về trung bình $0$ và phương sai đơn vị, các giá trị $\rho_t(\theta_{\textrm{old}})$, $L^{\textrm{CLIP}}(\theta_{\textrm{old}})$ và $\nabla_\theta L^{\textrm{CLIP}}(\theta_{\textrm{old}})$ bằng bao nhiêu?

<!--en:9c0f1fc1-->
2. **Độ rộng dải tương đối:** Với $\epsilon_{\textrm{clip}} = 0.2$ và $\hat{A}_t > 0$, hàm mục tiêu thưởng cho việc tăng xác suất mới $\pi_\theta(a_t \mid s_t)$ lên tối đa tới mức nào đối với hành động có $\pi_{\theta_{\textrm{old}}} = 0.01$ so với hành động có $\pi_{\theta_{\textrm{old}}} = 0.60$?

<!--en:5e9dcf88-->
3. **Quên bootstrap tại vết cắt:** Tại vết cắt thu thập 32 bước với $\hat{V}(s_T) = 100$, $\gamma = 0.99$ và $\lambda = 0.95$, lợi thế GAE bị tụt mất bao nhiêu nếu vết cắt bị đánh dấu nhầm là trạng thái kết thúc ($\hat{V}(s_T) = 0$) tại bước $T-1$ và tại bước $T-11$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:e21ea8be-->
1. Mọi $\rho_t = 1$, do đó $L^{\textrm{CLIP}}(\theta_{\textrm{old}}) = \frac{1}{N}\sum \hat{A}_t = 0$ và $\nabla_\theta L^{\textrm{CLIP}}(\theta_{\textrm{old}}) = \frac{1}{N}\sum \hat{A}_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ (chính xác bằng gradient chính sách một bước).

<!--en:f86e7d3e-->
2. Tối đa tới $1.2 \times 0.01 = \mathbf{0.012}$ (tăng tuyệt đối $+0.002$) cho hành động hiếm, so với $1.2 \times 0.60 = \mathbf{0.72}$ (tăng $+0.12$) cho hành động phổ biến.

<!--en:0ae2a3f8-->
3. Tại bước $T-1$ giá trị tụt đi $\gamma \hat{V}(s_T) = \mathbf{99}$; mười bước trước đó ($T-11$) giá trị tụt đi $(\gamma\lambda)^{10} \cdot 99 \approx \mathbf{54}$, phạt oan các hành động tốt trước vết cắt.

<!--en:96fd4c8a-->
::: {.slide title="Tóm tắt: tối ưu hóa chính sách từ REINFORCE đến PPO"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:a33fcd14-->
| Phương pháp | Mức tái sử dụng dữ liệu mỗi batch | Cơ chế giới hạn bước | Chi phí tối ưu hóa | Hành vi trên CartPole (ngân sách $50\text{k}$) |

<!--en:be83de85-->
| **Actor-critic + GAE** | $1$ lượt ($\rho_t = 1$) | Tùy chọn gọt chuẩn gradient | $1$ bước bậc nhất | Đạt $\sim 450$ gần mốc $50{,}000$ bước |

<!--en:c3da831d-->
| **Tỷ số quan trọng không cắt ngưỡng** | $K$ lượt trên $\rho_t \hat{A}_t$ | Không có (tỷ số tự do) | $K$ bước bậc nhất | Sụp đổ về lợi tức $\sim 9$ tại $K=20, \eta=10^{-2}$ |

<!--en:fd3944ad-->
| **TRPO** | $1$ bước tìm kiếm theo tia | Ràng buộc cứng KL trung bình $\bar{D}_{\textrm{KL}} \le \Delta_{\textrm{KL}}$ | Gradient liên hợp ($F\mathbf{x}=\mathbf{g}$) | Tiến bộ đơn điệu, chi phí tính toán mỗi cập nhật cao hơn |

<!--en:7a4ebd2a-->
| **PPO có cắt ngưỡng** | $4$–$20$ epoch trên $L^{\textrm{CLIP}}$ | Cắt ngưỡng tỷ số một phía $1 \pm \epsilon_{\textrm{clip}}$ | $K$ bước Adam bậc nhất | Giải được CartPole ($475+$) trong $\sim 25{,}000$ bước |
