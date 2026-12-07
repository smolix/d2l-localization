<!--en:6e4c07ac-->
# Actor-critic mềm

<!--en:36dcbe6a-->
Ở cuối :numref:`sec_deeprl`, một mạng chính sách đã học được cách vung con lắc lên và giữ nó thăng bằng, nhưng phải tốn tới vài trăm nghìn bước môi trường. Mỗi batch gồm 1600 bước chỉ phục vụ một lần cập nhật duy nhất rồi bị vứt bỏ. Trên trình mô phỏng thì những bước như vậy rất rẻ, nhưng trên cánh tay robot thực thì không: mỗi bước đều tốn thời gian thực, làm hao mòn phần cứng và tiềm ẩn nguy cơ hỏng hóc. Mục này đặt câu hỏi làm thế nào tác nhân có thể học được cùng bộ điều khiển đó chỉ từ vài nghìn bước tương tác.

<!--en:bb369864-->
Hai ý tưởng ta từng gặp đóng góp phần lớn mức tiết kiệm này. Phát lại kinh nghiệm – bộ đệm lưu các bước chuyển tiếp quá khứ mà :numref:`sec_dqn` dùng để huấn luyện – cho phép mỗi bước chuyển tiếp tham gia vào nhiều lần cập nhật thay vì chỉ một, miễn là critic học được từ những hành động do chính sách cũ đã chọn. Sau đó gradient theo đường đi của :numref:`sec_deeprl` dịch chuyển actor bằng cách lấy đạo hàm trực tiếp qua critic theo chính biến hành động. DDPG :cite:`Lillicrap.Hunt.Pritzel.ea.2016` kết hợp hai ý tưởng đó với một actor tất định nhưng tỏ ra mong manh, bởi một actor leo theo độ dốc của critic cũng đồng thời leo thẳng vào các vùng sai số của critic. TD3 :cite:`Fujimoto.vanHoof.Meger.2018` truy nguyên phần lớn sự mong manh này về độ chệch cực đại hóa của :numref:`subsec_dqn-max-bias` và huấn luyện song song hai critic, chỉ tin theo giá trị thấp hơn trong hai mạng. Thuật toán actor-critic mềm (SAC) :cite:`Haarnoja.Zhou.Abbeel.ea.2018,Haarnoja.Zhou.Hartikainen.ea.2018` giữ lại cả hai cải tiến và bổ sung ý tưởng thứ ba là phần thưởng entropy của :numref:`sec_regularized`. Chính sách được trả thưởng để duy trì tính ngẫu nhiên, nhờ vậy actor huấn luyện dựa trên critic của chính nó vẫn tiếp tục khám phá thay vì sụp đổ vào một hành động duy nhất mà critic tạm thời ưa thích.

<!--en:7d62f33b-->
Tóm gọn trong một câu, SAC cộng entropy của chính sách vào phần thưởng, học hàm giá trị thu được theo lối ngoài chính sách từ các bước chuyển tiếp phát lại và cập nhật actor bằng cách lấy đạo hàm của critic xuyên qua hành động được lấy mẫu từ chính actor. Có hai chi tiết kỹ thuật cần xử lý cẩn thận. Mômen xoắn giới hạn trong đoạn $[-2, 2]$ đòi hỏi một chính sách bị chặn có mật độ xác suất chuẩn xác vì gradient nay truyền trực tiếp qua biến hành động. Đồng thời trọng số đặt lên entropy phải tương thích với thang độ lớn của phần thưởng, nên SAC tự học trọng số này thay vì ấn định cố định. Ta sẽ lần lượt thiết lập bước đánh giá và bước cải thiện của hàm mục tiêu điều chuẩn entropy, xây dựng và kiểm chứng chính sách bị chặn, lắp ghép bước cập nhật hoàn chỉnh, rồi đo xem con lắc cần bao nhiêu bước môi trường cũng như dự đoán của critic đáng tin cậy tới đâu.

<!--en:37de964a-->
Ví dụ xuyên suốt mục này là môi trường Pendulum từ :numref:`sec_deeprl`. Một con lắc treo trên trục quay có gắn động cơ. Tác nhân quan sát $(\cos\vartheta, \sin\vartheta, \dot\vartheta)$ với $\vartheta$ là góc lệch so với phương thẳng đứng hướng lên và tác dụng mômen xoắn $u \in [-2, 2]$. Mỗi bước chịu chi phí $\vartheta^2 + 0.1\,\dot\vartheta^2 + 0.001\,u^2$, nên con lắc buông thõng đứng yên ở vị trí thấp nhất $\vartheta = \pi$ tốn chi phí $\pi^2 \approx 9.9$ mỗi bước – đắt hơn mọi vị trí cân bằng tĩnh khác. Mỗi lượt tương tác kéo dài 200 bước. Mômen xoắn ngẫu nhiên phân phối đều mang lại lợi tức khoảng $-1{,}200$, còn một bộ điều khiển vung lên và giữ thăng bằng tốt đạt lợi tức khoảng $-200$ hoặc cao hơn. Mọi lần chạy bên dưới dùng tối đa 20 000 bước môi trường và mỗi cấu hình được huấn luyện với ba hạt giống; $c = 2$ là biên độ hành động. Các khoảng số bước và nhận định về tần suất xuất hiện qua các lần chạy đều đã được kiểm chứng trên hai mươi lần chạy cho mỗi cấu hình.

<!--en:c4abc28d-->
## Hàm mục tiêu cực đại hóa entropy

<!--en:b2c3e389-->
### Entropy đóng vai trò phần thưởng

<!--en:24fb225a-->
:numref:`sec_regularized` giữ chính sách gần một chính sách tham chiếu cố định $\pi_{\textrm{ref}}$ bằng cách trừ $\beta\, D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ khỏi phần thưởng kỳ vọng, với $\beta > 0$ cân đối giữa phân kỳ và phần thưởng. Khi tham chiếu là phân phối đều trên $|\mathcal{A}|$ hành động, $D_{\textrm{KL}}(\pi \Vert \textrm{uniform}) = \log|\mathcal{A}| - H(\pi)$ với $H(\pi) = -\mathbb{E}_{a \sim \pi}[\log \pi(a)]$ là entropy của chính sách. Khi đó lượng phạt trở thành khoản thưởng entropy cộng một hằng số không phụ thuộc vào chính sách. Điều tương tự cũng đúng trên đoạn mômen xoắn của Pendulum: mật độ đều trên đoạn $[-2, 2]$ có entropy bằng $\log 4 \approx 1.39$ nat – lớn nhất trong mọi hàm mật độ trên đoạn đó – và $\log 4$ thay thế vị trí của $\log|\mathcal{A}|$. SAC cộng khoản thưởng này ở mọi bước thời gian:

<!--en:fa8bfbc3-->
Tác nhân thu thêm $\beta$ đơn vị phần thưởng cho mỗi nat entropy tại mọi trạng thái mà nó ghé thăm, do đó *nhiệt độ* $\beta$ có thứ nguyên là phần thưởng trên mỗi nat. Ta giữ nguyên ký hiệu $\beta$ của :numref:`sec_regularized`. Các bài báo SAC gốc viết là $\alpha$, vốn đã được cuốn sách này dùng cho kích thước bước của học sai phân thời gian.

<!--en:26d25071-->
Khác với khoản thưởng entropy tùy chọn thêm vào mất mát actor trong :numref:`sec_ppo`, số hạng này nằm ngay trong bản thân hàm mục tiêu. Nó làm thay đổi nghiệm tối ưu khiến chính sách tốt nhất vẫn duy trì tính ngẫu nhiên ở bất cứ nơi nào có nhiều hành động tốt gần ngang nhau. Với hành động liên tục, $H$ là entropy vi phân – tích phân của $-\pi \log \pi$ theo hàm mật độ – và mang giá trị âm khi mật độ tập trung trên một đoạn ngắn hơn 1. Học tăng cường cực đại hóa entropy đã ra đời từ trước kỷ nguyên học sâu :cite:`Ziebart.Maas.Bagnell.ea.2008`; SAC chính là thuật toán actor-critic ngoài chính sách của khung lý thuyết này.

<!--en:70fa3051-->
Giống các phương pháp khác trong chương, SAC luân phiên hai loại bước đúng như khuôn mẫu lặp chính sách tổng quát (:numref:`fig_rl_gpi`): bước đánh giá kéo các ước lượng giá trị tiến về giá trị của chính sách hiện tại, còn bước cải thiện dịch chuyển chính sách về phía các hành động được những ước lượng đó đánh giá cao. Sự góp mặt của entropy làm thay đổi cả hai bước. Một trạng thái đơn lẻ với hai hành động sẽ cho thấy rõ cơ chế này trước khi đưa mạng nơ-ron vào.

<!--en:73554caf-->
### Tính tay trên hai hành động

<!--en:d8bf959d-->
Xét một trạng thái có hai hành động với giá trị $Q = (1, 0)$ và đặt $\beta = 0.5$. :numref:`sec_regularized` đã chỉ ra rằng nghiệm tối ưu điều chuẩn KL nhân chính sách tham chiếu với $e^{Q/\beta}$ rồi chuẩn hóa lại và đạt giá trị $\beta \log Z$. Với chính sách tham chiếu đều,

<!--en:a0892825-->
Ở đây $\pi^\star = (e^2, 1)/(e^2 + 1) = (0.88, 0.12)$. Entropy của nó bằng $0.37$ nat và $\mathbb{E}_{\pi^\star}[Q] = 0.88$, nên giá trị mềm bằng $0.88 + 0.5 \cdot 0.37 = 1.06$, khớp đúng với $0.5 \log(e^2 + 1)$. Giá trị mềm vượt mức cực đại cứng bằng $1$: chính sách nghiêng hy sinh $0.12$ giá trị kỳ vọng để đổi lấy $0.18$ phần thưởng entropy. Một tính chất thứ hai đóng vai trò quan trọng cho phần sau: biểu thức trong ngoặc $Q(a) - \beta \log \pi^\star(a)$ nhận cùng một giá trị cho cả hai hành động, lần lượt là $1 + 0.5 \cdot 0.13$ và $0 + 0.5 \cdot 2.13$, cả hai đều bằng $1.06$. Tại nghiệm tối ưu, chỉ cần một hành động lấy mẫu duy nhất đã cho ra chính xác giá trị mềm mà không hề có sai số. Ô mã dưới đây so sánh $\pi^\star$ với chính sách đều và với một chính sách gần như tham lam:

<!--en:2d7e293c-->
Chính sách nghiêng đạt $\beta \log Z = 1.063$, còn hai chính sách kia đều thấp hơn: chính sách gần tham lam đạt $1.018$ và chính sách đều đạt $0.847$. Dưới hai chính sách không tối ưu đó, biểu thức trong ngoặc nhận giá trị khác nhau giữa hai hành động (lệch nhau đúng một đơn vị đối với chính sách đều), nên một hành động lấy mẫu đơn lẻ chỉ cho ước lượng có nhiễu của giá trị mềm. Chỉ tại đúng nghiệm tối ưu thì ước lượng một mẫu mới hoàn toàn chính xác.

<!--en:bcbbe7ee-->
### Đánh giá chính sách mềm

<!--en:50a48faf-->
Giá trị mềm của một trạng thái tính gộp cả lượng entropy thu được ngay tại đó cùng phần thưởng tương lai, $V^\pi(s) = \mathbb{E}_{a \sim \pi}\big[Q^\pi(s, a) - \beta \log \pi(a \mid s)\big]$, trong đó $Q^\pi(s, a)$ đã bao gồm khoản thưởng entropy của mọi trạng thái về sau nhưng chưa tính entropy tại chính trạng thái $s$. Critic của :numref:`sec_actorcritic` hồi quy về mục tiêu một bước $r + \gamma V(s')$ (rút về $r$ tại trạng thái kết thúc). Critic của SAC học hàm $Q$, nên nó cần biểu diễn giá trị của trạng thái kế tiếp thông qua $Q$, và lấy giá trị đó từ đồng nhất thức trên chỉ bằng một hành động lấy mẫu mới. Gọi $Q_{w^-}$ là bản sao thay đổi chậm của critic $Q_w$ – tức mạng mục tiêu của :numref:`sec_dqn` giúp mục tiêu hồi quy không bị dịch chuyển theo từng bước cập nhật. Khi đó mục tiêu hồi quy là

<!--en:b9a64894-->
Số hạng mới duy nhất là $-\beta \log \pi_\theta(\tilde{a}' \mid s')$ – khoản thưởng entropy tại $s'$ được ước lượng qua hành động vừa rút mẫu. Bước chuyển tiếp $(s, a, r, s')$ lấy từ bộ đệm phát lại, nhưng $\tilde{a}'$ được lấy mẫu mới trực tiếp từ chính sách hiện tại vì $V^\pi$ là kỳ vọng dưới chính sách đang được đánh giá. Bộ đệm cung cấp những gì đã xảy ra trong quá khứ; chính sách hiện tại cung cấp hành động mà nó sẽ làm ở bước kế tiếp.

<!--en:496c6d05-->
Một lần rút mẫu đơn lẻ ước lượng giá trị mềm của chính sách hiện tại, vì vậy bước này là đánh giá chính sách mềm. Nó không phải phép cập nhật ngược log-tổng-mũ của :numref:`sec_regularized` vốn tính trực tiếp giá trị của nghiệm tối ưu nghiêng. Hai phép tính chỉ trùng nhau khi chính sách hiện tại đã đạt tới nghiệm tối ưu đó, nơi biểu thức trong ngoặc bằng nhau cho mọi hành động như trong ví dụ hai hành động ở trên. Đánh giá mềm thực chất là đánh giá chính sách thông thường trên phần thưởng đã cộng thêm thưởng entropy, nên lập luận của :numref:`sec_valueiter` vẫn áp dụng nguyên vẹn: mỗi lần tác động toán tử đánh giá làm co sai số lớn nhất theo thừa số $\gamma$, và lặp liên tiếp sẽ hội tụ về $Q^\pi$. Lập luận này đòi hỏi phần thưởng mở rộng bị chặn, nên cả entropy lẫn phần thưởng đều phải bị chặn. Điều kiện đó hiển nhiên đúng khi tập hành động hữu hạn, và cũng đúng cho các chính sách liên tục có hàm mật độ bị chặn như ta giả thiết ở đây.

<!--en:e534471b-->
### Cải thiện chính sách mềm

<!--en:c738412e-->
Bước cải thiện cũng xuất phát trực tiếp từ :numref:`sec_regularized`, nơi đã chứng minh rằng giá trị mục tiêu có điều chuẩn của bất kỳ chính sách nào cũng kém giá trị tối ưu đúng một lượng bằng phân kỳ KL:

<!--en:76e2ad1a-->
trong đó $\pi^\star \propto \pi_{\textrm{ref}}\, e^{r/\beta}$ là nghiệm tối ưu nghiêng. Khi thay $r$ bằng $Q(s, \cdot)$ và dùng chính sách tham chiếu đều, việc tối đa hóa $\mathbb{E}_\pi[Q] + \beta H(\pi)$ tại một trạng thái hoàn toàn tương đương với cực tiểu hóa $D_{\textrm{KL}}\big(\pi \Vert e^{Q/\beta}/Z\big)$ vì hai biểu thức chỉ lệch nhau hằng số $\beta \log Z$ không phụ thuộc vào $\pi$. Một chính sách mạng nơ-ron thường không biểu diễn được chính xác phân phối nghiêng tổng quát, nên SAC kéo nó về thành viên gần nhất trong họ phân phối của mạng theo phân kỳ này – gọi là *phép chiếu KL ngược*. Theo chiều phân kỳ này, mọi khối lượng xác suất đặt vào vùng có $e^{Q/\beta}$ nhỏ đều bị phạt nặng, nên khi phân phối nghiêng có hai đỉnh tách rời thì một phân phối Gauss sẽ chọn bám gọn vào một đỉnh thay vì trải bè qua cả hai (:numref:`subsec_kl_direction`). Biểu diễn hành động như một hàm khả vi theo nhiễu cho ta hàm mất mát của actor:

<!--en:ae6c4e07-->
với $z \sim \mathcal{N}(0, I)$ và các trạng thái lấy từ bộ đệm phát lại $\mathcal{D}$. Hàm mất mát này là âm giá trị mềm của một hành động lấy mẫu mới, nên giảm mất mát sẽ đồng thời nâng cao cả giá trị theo critic lẫn entropy; phép nén $c \tanh$ giữ hành động nằm trong giới hạn biên độ sẽ là chủ đề của tiểu mục kế tiếp. Gradient của mất mát này chính là gradient theo đường đi của :numref:`sec_deeprl`. Với hành động phân phối Gauss $a = \mu + \sigma z$, gradient có dạng $\nabla_\mu \mathbb{E}[Q(a)] = \mathbb{E}[Q'(\mu + \sigma z)]$: lấy đạo hàm xuyên qua hành động thay vì nhân trọng số cho hàm điểm, và trên ví dụ của mục trước phương sai một mẫu của nó chỉ là $1.0$ so với $21.75$ của phương pháp hàm điểm. Đổi lại nó cần một critic khả vi theo biến hành động. Với hành động rời rạc, ta tính trực tiếp kỳ vọng bằng phép lấy tổng trên mọi hành động.

<!--en:0e967b2c-->
Nếu bài toán tối đa hóa tại từng trạng thái đều giải được chính xác, bước cải thiện sẽ nâng giá trị mềm lên ở khắp mọi nơi.

<!--en:d1c07b76-->
**Mệnh đề.** Giả sử phần thưởng và entropy đều bị chặn, đồng thời họ chính sách $\Pi$ chứa $\pi_{\textrm{old}}$ và cho phép chọn chính sách độc lập tại từng trạng thái giống như dạng bảng. Nếu $\pi_{\textrm{new}}(\cdot \mid s)$ tối đa hóa $\mathbb{E}_{a \sim \pi}\big[ Q^{\pi_{\textrm{old}}}(s, a) \big] + \beta H(\pi(\cdot \mid s))$ trên họ $\Pi$ tại mọi trạng thái $s$, thì $V^{\pi_{\textrm{new}}} \geq V^{\pi_{\textrm{old}}}$ tại mọi nơi.

<!--en:df01ce48-->
**Chứng minh.** Ký hiệu $H_t$ là entropy của $\pi_{\textrm{new}}$ tại $s_t$. Vì $\pi_{\textrm{old}} \in \Pi$, tính tối ưu tại $s_0 = s$ kết hợp với $Q^{\pi_{\textrm{old}}}(s, a) = r(s, a) + \gamma\, \mathbb{E}[V^{\pi_{\textrm{old}}}(s_1)]$ cho ta

<!--en:481a4431-->
Áp dụng liên tiếp cùng bất đẳng thức đó cho $V^{\pi_{\textrm{old}}}(s_1)$, rồi cho $V^{\pi_{\textrm{old}}}(s_2)$ và cứ thế $n$ lần, ta thu được $V^{\pi_{\textrm{old}}}(s) \leq \mathbb{E}_{\pi_{\textrm{new}}}\big[ \sum_{t < n} \gamma^t (r_t + \beta H_t) \big] + \gamma^n\, \mathbb{E}\big[V^{\pi_{\textrm{old}}}(s_n)\big]$. Vì hàm giá trị bị chặn nên số hạng cuối tiến về không khi $n \to \infty$, còn tổng riêng tiến về $V^{\pi_{\textrm{new}}}(s)$. $\blacksquare$

<!--en:700227f8-->
SAC chỉ thực hiện một bước gradient trên mỗi hàm mất mát trong khi bản thân critic vẫn đang học, nên mệnh đề trên mô tả thuật toán chính xác lý tưởng chứ không phải vòng lặp thực tế ta chạy; :citet:`Haarnoja.Zhou.Abbeel.ea.2018` trình bày chứng minh đầy đủ trong Phụ lục B của bài báo đó.

<!--en:757e46a5-->
## Chính sách Gauss bị nén

<!--en:45adbc80-->
### Cắt ngưỡng và gradient theo đường đi

<!--en:32bbb7d0-->
Chính sách Gauss trong :numref:`sec_deeprl` lấy mẫu một mômen xoắn không bị chặn rồi để môi trường cắt ngưỡng giá trị đó vào đoạn $[-2, 2]$. Cách làm này không gây hại cho bộ ước lượng hàm điểm số, vốn không bao giờ lấy vi phân đi qua hành động. Tuy nhiên, bộ ước lượng theo đường đi (pathwise estimator) của SAC lại lấy vi phân qua hành động, khiến phép cắt ngưỡng gây ra hai vấn đề. Bên ngoài đoạn giới hạn, đạo hàm của phép cắt ngưỡng bằng không, nên một mẫu vượt quá biên không cung cấp gradient nào cho actor, ngay cả tại những trạng thái mà mômen xoắn ở biên là hành động tốt nhất. Hơn nữa, phép cắt ngưỡng dồn toàn bộ xác suất vượt quá mỗi biên vào chính điểm biên đó, nên phân phối sau khi cắt không có mật độ tại biên và $\log \pi$ trong :eqref:`eq_sac_target` cũng như :eqref:`eq_sac_actor` không xác định. Một phân phối bị chặn thu được qua ánh xạ trơn, khả nghịch từ phân phối Gauss sẽ loại bỏ cả hai vấn đề trên. :numref:`fig_rl_clip_vs_tanh` đặt phép cắt ngưỡng bên cạnh ánh xạ mà chúng ta sẽ sử dụng là $2 \tanh u$.

<!--en:2c4fc1ea-->
![Cắt ngưỡng và nén một mẫu Gauss $u$ vào đoạn $[-2, 2]$. (a) Phép cắt ngưỡng có hệ số góc bằng không bên ngoài hai biên, nên một mẫu rơi vào vùng đó không mang lại gradient cho actor; trong khi đó $2 \tanh u$ có hệ số góc dương ở mọi nơi. (b) Với $u \sim \mathcal{N}(0.7, 0.8^2)$, phép cắt ngưỡng dồn phần xác suất vượt quá cận trên (khoảng $0.05$) vào một hành động duy nhất $a = 2$, nơi phân phối bị cắt không có mật độ; ngược lại, phép nén tạo ra mật độ xác định trên toàn bộ đoạn.](../img/mdl-rl-clip-vs-tanh.svg)

<!--en:53ca4a82-->
### Phép đổi biến tanh

<!--en:b8dfebb7-->
Lấy mẫu $u \sim \mathcal{N}\big(\mu_\theta(s), \sigma_\theta(s)^2\big)$ rồi nén lại theo $a = c \tanh u$. Vì ánh xạ này trơn và đồng biến, một khoảng ngắn quanh $u$ và ảnh của nó quanh $a$ có cùng xác suất, nhưng khoảng ảnh ngắn hơn theo hệ số $da/du = c\,(1 - \tanh^2 u)$. Do đó, mật độ của $a$ bằng mật độ Gauss chia cho hệ số này trên từng tọa độ:

<!--en:ea588970-->
Mỗi số hạng trong tổng hiệu chỉnh log-mật độ Gauss cho độ nén của một tọa độ. :numref:`fig_rl_squashed_density` minh họa hiệu ứng này ứng với một cặp kỳ vọng và độ trải. Gần $a = 2$, phép nén gom toàn bộ đuôi trên của $u$ vào một khoảng hành động ngắn nên mật độ tại đó dâng cao. Nếu bỏ số hạng hiệu chỉnh, biểu thức sẽ bỏ sót sự nén này và có tích phân bằng $1.13$ thay vì $1$.

<!--en:155bcc5f-->
![Phân phối Gauss bị nén. (a) Mật độ của $u \sim \mathcal{N}(0.7, 0.8^2)$. (b) Mật độ của hành động $a = 2\tanh u$. Khi có số hạng Jacobi trong :eqref:`eq_tanh_logdet`, mật độ có tích phân bằng 1 và dâng cao gần $a = 2$, nơi phép nén gom đuôi trên của $u$ vào một khoảng ngắn. Nếu không có số hạng này, biểu thức chỉ là mật độ Gauss tính tại $\operatorname{arctanh}(a/2)$, có tích phân bằng 1.13 và bỏ sót phần tích tụ đó.](../img/mdl-rl-squashed-density.svg)

<!--en:2ace714b-->
Số hạng $\log c$ không làm thay đổi gradient của actor, nhưng làm dịch chuyển mọi log-mật độ – kéo theo giá trị entropy được ghi nhận và số hạng $\beta \log \pi$ của mục tiêu – một lượng bằng $\log 2 \approx 0.69$ nat. Ta giữ lại số hạng này để các giá trị entropy báo cáo phản ánh đúng phân phối mômen xoắn thực tế.

<!--en:be13197f-->
Mạng chính sách là đầu ra `GaussianHead` trong :numref:`sec_deeprl`. Một *thân mạng* (trunk) tính toán các đặc trưng, một tầng tuyến tính ánh xạ chúng sang kỳ vọng $\mu_\theta(s)$, và với `state_std=True`, một tầng tuyến tính thứ hai cho ra $\log \sigma_\theta(s)$ được kẹp vào đoạn $[-5, 2]$. SAC cần độ trải phụ thuộc vào trạng thái vì phần thưởng cộng thêm từ entropy được tính tại mọi trạng thái: con lắc đang giữ thăng bằng ở đỉnh cần một chính sách hẹp, trong khi con lắc đang lấy đà vung lên có thể dùng chính sách rộng, và một giá trị $\sigma$ dùng chung duy nhất không thể đáp ứng cả hai. Đối với thân mạng, ta dùng hai tầng ReLU gồm 64 đơn vị – cùng kích thước với các critic bên dưới – thay cho một tầng tanh duy nhất ở :numref:`sec_deeprl`; các bản lập trình SAC công bố thường dùng cùng cấu trúc này với 256 đơn vị. Phép kẹp không bao giờ chạm biên trong các lần chạy của ta, khi $\log \sigma$ luôn nằm trên khoảng $-3.5$, và việc bỏ phép kẹp cũng không làm đổi kết quả. Ta vẫn giữ nó làm chốt bảo vệ: nó giữ $\sigma$ cách xa số không để $\log\pi$ trong mục tiêu không bùng nổ khi độ trải co sập. Phép kẹp này không chặn dưới entropy của hành động đã nén, bởi kỳ vọng tiến sâu qua vùng bão hòa của hàm nén vẫn kéo entropy xuống thấp. Các bản lập trình thông dụng thường kẹp vào đoạn $[-20, 2]$.

<!--en:2f3ebfc4-->
Lớp `SquashedGaussianPolicy` bao bọc đầu mạng trên. Phương thức `sample` lấy mẫu $u = \mu + \sigma z$ và trả về hành động đã nén cùng log-xác suất tương ứng (cả hai đều khả vi) để tính các hàm mất mát. Phương thức `log_prob_u` tính :eqref:`eq_tanh_logdet` trực tiếp từ giá trị $u$ trước khi nén mà bộ lấy mẫu lưu lại, nhờ đó không có hàm tanh ngược nào xuất hiện trên đường tính đạo hàm. Phương thức `act` sinh hành động kiểu NumPy cho môi trường, `act_logp` trả về hành động như vậy kèm log-xác suất để phục vụ các phép đo ở cuối mục này, và cả hai đều lấy mẫu $u$ từ `_draw`; còn `act_greedy` trả về kỳ vọng đã nén $c \tanh \mu_\theta(s)$. Lớp này được lưu vào thư viện để mục tiếp theo tái sử dụng.

<!--en:579c1fce-->
`_draw` (được dùng chung bởi `act` và `act_logp`) cùng với `act_greedy` chạy đầu mạng thông qua `d2l.forward_np`, hàm biên dịch một lượt lan truyền xuôi cho mỗi mạng và đọc bộ tham số hiện hành ở từng lời gọi (:numref:`sec_utils`), nên việc chọn hành động cho từng trạng thái một không cần biên dịch lại sau mỗi bước cập nhật.

<!--en:908645f6-->
Bên trong `log_prob_u`, cả số hạng Gauss lẫn số hạng Jacobi đều được lấy tổng theo các tọa độ hành động trước khi lấy trung bình trên batch. Nếu lấy tổng số hạng này nhưng lại lấy trung bình số hạng kia, kết quả vẫn đúng cho không gian hành động một chiều của Pendulum nhưng sẽ sai trên mọi không gian hành động lớn hơn.

<!--en:95dc4a84-->
### Định thức logarit ổn định số

<!--en:9703249c-->
Dạng trực tiếp `log(1 - tanh(u)**2)` thực hiện phép trừ hai số xấp xỉ bằng nhau khi $\tanh u$ tiến sát $1$, và gặp lỗi ngay khi kiểu float32 làm tròn $\tanh u$ thành đúng $1$. Vì $1 - \tanh^2 u = 4 e^{-2u} / (1 + e^{-2u})^2$, lấy logarit hai vế ta được

<!--en:98ad3da1-->
một đồng nhất thức đúng với mọi $u$ và không chứa phép trừ hai số xấp xỉ bằng nhau; `log_prob_u` sử dụng dạng này. Phép tính float32 dưới đây so sánh dạng trực tiếp, một biến thể bảo vệ phổ biến cộng thêm $10^{-6}$ và dạng ổn định số:

<!--en:afe5bd16-->
Dạng trực tiếp đã bắt đầu lệch nhẹ tại $u = 8$, nơi float32 chỉ còn vài chữ số có nghĩa cho $1 - \tanh^2 u$, và trả về $-\infty$ từ $u = 10$ trở đi. Biến thể cộng chốt bảo vệ tránh được vô cùng, nhưng lại cao hơn giá trị đúng quá một nat tại $u = 8$ và đóng băng ở $\log 10^{-6} = -13.8155$ từ $u = 10$ trở đi, nên không còn ghi nhận được mức độ bão hòa sâu hơn. Khi đó, giá trị entropy báo cáo và số hạng entropy trong :eqref:`eq_sac_actor` đều bị sai lệch dù đường cong lợi tức trông vẫn bình thường.

<!--en:6d8cd9de-->
Điều kiện chuẩn hóa cung cấp một phép kiểm tra độc lập thứ hai cho công thức đổi biến. Chúng ta tính mật độ trên một lưới mịn các hành động, nghịch đảo phép nén trên lưới đó, rồi lấy tích phân :eqref:`eq_tanh_logdet` bằng quy tắc hình thang khi có và không có số hạng Jacobi:

<!--en:1354c8cb-->
Khi có số hạng hiệu chỉnh, tích phân mật độ bằng $1.000000$ ở cả hai thiết lập; khi bỏ số hạng này, tích phân lần lượt bằng $1.65$ và $1.13$. Sai sót này hầu như không làm thay đổi lợi tức trên bài toán Pendulum nhưng làm sai lệch mọi giá trị entropy được báo cáo, và phép kiểm tra trên phát hiện ra nó ngay mà không cần huấn luyện. Lưới tính toán dừng lại cách $\pm c$ một khoảng $10^{-6}$ vì tại biên $\operatorname{arctanh}$ tiến ra vô cùng; đó là lý do phép kiểm tra dùng giá trị $\sigma$ vừa phải.

<!--en:cb93618d-->
## Thuật toán

<!--en:359b81a7-->
### Hai critic sinh đôi và mục tiêu Polyak

<!--en:8afdde55-->
Giá trị lớn nhất của các ước lượng nhiễu bị chệch lên trên (:numref:`subsec_dqn-max-bias`): hai ước lượng độc lập của cùng một giá trị, mỗi ước lượng lệch bởi nhiễu có kỳ vọng bằng không và độ lệch chuẩn $\sigma$, có giá trị lớn nhất vượt quá giá trị thực trung bình khoảng $0.56\sigma$. Một actor leo theo gradient của critic cũng thực hiện điều tương tự một cách liên tục. Nó dịch chuyển về phía những hành động mà critic tình cờ ước lượng quá cao, rồi phép bootstrap lại truyền sai số đó sang mục tiêu kế tiếp. Theo hướng tiếp cận của TD3, SAC huấn luyện hai critic $Q_{w_1}$ và $Q_{w_2}$ từ các khởi tạo khác nhau và dùng giá trị nhỏ nhất theo từng điểm giữa chúng trong mục tiêu,

<!--en:a1d4078b-->
cũng như trong hàm mất mát của actor :eqref:`eq_sac_actor`, nơi $\min_j Q_{w_j}$ thay thế cho $Q_w$. Cả hai critic cùng hồi quy về một mục tiêu chung $y$. Tại những nơi hai mạng bất đồng, phép lấy giá trị nhỏ nhất tin theo mạng cho giá trị thấp hơn, tạo thành một ước lượng bi quan có chủ đích. Ở cuối mục này, chúng ta sẽ đo xem sự bi quan đó gây tốn kém gì và ngăn chặn được điều gì.

<!--en:f3f753b7-->
Mỗi critic có một bản sao mục tiêu $w_j^-$ giống như trong DQN, nhưng bản sao này không bị ghi đè cứng sau mỗi 250 bước môi trường như ở :numref:`sec_dqn`. Sau mỗi lần cập nhật, nó nhích một phần nhỏ $\nu$ về phía trọng số trực tuyến:

<!--en:aa298a67-->
Phép *lấy trung bình Polyak* này là trung bình trượt hàm mũ có chu kỳ bán rã $\ln 2/\nu \approx 139$ lần cập nhật, nhờ vậy mục tiêu hồi quy dịch chuyển từ từ thay vì đứng yên rồi nhảy vọt. Chỉ các critic mới có bản sao mục tiêu. Hành động $\tilde{a}'$ trong mục tiêu được lấy từ chính sách hiện tại, và mục tiêu không cần làm trơn thêm hành động đó vì bản thân chính sách ngẫu nhiên đã lấy trung bình mục tiêu trên độ trải của nó. :numref:`fig_rl_sac_update` minh họa cách các thành phần trong một bước cập nhật kết nối với nhau.

<!--en:81184639-->
![Một bước cập nhật SAC. Hàng trên: mục tiêu mềm $y$, được tính bởi các critic mục tiêu tại hành động mới $\tilde a'$ lấy mẫu từ actor hiện tại ở trạng thái $s'$ (giá trị nhỏ nhất giữa hai mạng trừ đi $\beta \log \pi_\theta(\tilde a' \mid s')$). Hàng giữa: các critic hồi quy $Q_{w_j}(s, a)$ về $y$. Hàng dưới: mất mát của actor truyền về actor đi qua các critic và hành động mới $\tilde a$ (màu đỏ, gradient theo đường đi), còn nhiệt độ có hàm mất mát riêng trên cùng log-xác suất đó; mũi tên cam nét đứt là cập nhật Polyak, cung duy nhất ghi vào các critic mục tiêu.](../img/mdl-rl-sac-update.svg)

<!--en:85cdf46e-->
### Nhiệt độ tự động

<!--en:ab4f4804-->
Một hệ số $\beta$ cố định ấn định tỷ giá quy đổi giữa phần thưởng và entropy, trong khi tỷ giá phù hợp lại phụ thuộc vào đơn vị đo phần thưởng. Nhân mọi phần thưởng với $10$ có cùng tác động lên chính sách tối ưu như chia $\beta$ cho $10$ (bài tập :exref:`ex_sac-quadratic-critic`), nên nhiệt độ đã tinh chỉnh cho một tác vụ sẽ trở nên sai lệch cho chính tác vụ đó khi đo bằng đơn vị khác. Bài báo SAC thứ hai :cite:`Haarnoja.Zhou.Hartikainen.ea.2018` chuyển sang cố định mức entropy. Bài báo tìm chính sách tốt nhất sao cho entropy trung bình tại các trạng thái đi qua đạt ít nhất một ngưỡng mục tiêu $\bar H$,

<!--en:32564c77-->
và xem $\beta$ là nhân tử Lagrange của ràng buộc này. Lựa chọn phổ biến là $\bar H = -\dim \mathcal{A}$, ở đây bằng $-1$ nat. Nhân tử này được học bằng hạ gradient trên hàm

<!--en:4ae23dac-->
có đạo hàm theo $\log\beta$ bằng $\hat H - \bar H$, tức phần dư của ước lượng entropy trên batch $\hat H = -\mathbb{E}[\log \pi_\theta]$ so với mức mục tiêu. Do đó, mỗi bước cập nhật sẽ hạ $\beta$ khi chính sách ngẫu nhiên hơn mức mục tiêu (khiến việc từ bỏ tính ngẫu nhiên trở nên rẻ hơn) và nâng $\beta$ khi chính sách ít ngẫu nhiên hơn. Ta học $\log\beta$ để đảm bảo $\beta$ luôn dương, khởi tạo từ $\beta = 1$ (giá trị mặc định của các bản lập trình phổ biến) và dùng bộ tối ưu Adam với cùng tốc độ học của các mạng là $3 \times 10^{-4}$. Adam dịch chuyển tham số xấp xỉ bằng tốc độ học ở mỗi bước chừng nào gradient còn giữ nguyên dấu, nên khi entropy còn cao hơn mục tiêu thì $\log \beta$ giảm khoảng $3 \times 10^{-4}$ sau mỗi lần cập nhật. Sau 6000 lần cập nhật, quy luật đó dự đoán $\beta \approx e^{-1.8} \approx 0.17$; ta sẽ đối chiếu con số này với quỹ đạo đo được thực tế.

<!--en:47b7e476-->
Bài báo SAC đầu tiên đã huấn luyện hai critic cùng một mạng riêng cho giá trị trạng thái. Thuật toán xây dựng ở đây bỏ mạng giá trị trạng thái và tự học nhiệt độ như trong bài báo thứ hai; đây cũng là phiên bản mà các bản lập trình thông dụng hiện nay sử dụng.

<!--en:a22f4fb4-->
### Bước cập nhật và vòng lặp huấn luyện

<!--en:279d12c3-->
Bộ đệm phát lại `d2l.ReplayBuffer` ở :numref:`sec_dqn` lưu các chuyển tiếp $(s, a, r, s', \textrm{term})$ trong những mảng cấp phát sẵn. Phương thức `add` ghi thêm một chuyển tiếp và ghi đè lên mẫu cũ nhất khi bộ đệm đầy, còn `sample` lấy mẫu đều một batch và trả về dưới dạng `d2l.Batch`. Cột hành động của lớp đó lưu số nguyên. Lớp `ReplayBufferC` mở rộng cột này thành vector số thực dấu phẩy động và giữ nguyên mọi phần còn lại. Giống như lớp chính sách, nó được lưu vào thư viện để mục tiếp theo tái sử dụng.

<!--en:a3f33be1-->
SAC học ngoài chính sách mà không cần tỷ số trọng số quan trọng. Mục tiêu của critic :eqref:`eq_sac_target_twin` không phụ thuộc vào chính sách đã thu thập chuyển tiếp, vì hành động kế tiếp được lấy mẫu mới hoàn toàn, và hàm mất mát của actor cũng tự lấy mẫu hành động riêng. Việc phát lại từ bộ đệm vẫn làm thay đổi phân phối trạng thái mà trên đó các hàm mất mát được lấy trung bình, bởi các trạng thái trong bộ đệm do những chính sách cũ đi qua, và không có tỷ số xác suất hành động nào hiệu chỉnh sự dịch chuyển phân phối trạng thái đó.

<!--en:deb748b4-->
Lớp chứa `ActorCritic` trong :numref:`sec_deeprl` – gồm một chính sách đi kèm một mạng giá trị trạng thái và bộ tối ưu tương ứng – không phù hợp với SAC, vốn dùng các critic giá trị hành động, các bản sao mục tiêu của chúng và tham số nhiệt độ. Lớp `SoftActorCritic` lưu giữ actor, danh sách các critic cùng danh sách bản sao mục tiêu, $\log\beta$, và ba bộ tối ưu Adam riêng biệt cho actor, nhóm critic và $\log\beta$. Khi đặt `beta=None`, nhiệt độ sẽ được học từ giá trị khởi tạo $\beta = 1$; truyền vào một con số sẽ cố định nhiệt độ ở mức đó. Phương thức `beta` trả về nhiệt độ dưới dạng mảng vô hướng. Phương thức `min_q` tính giá trị nhỏ nhất trên một danh sách critic (mặc định là các mạng trực tuyến), còn `q_np` thực hiện phép tính tương tự trên đầu vào NumPy cho các phép đo cuối mục.

<!--en:d213fd0f-->
Hàm `make_critic` dựng một critic là mạng ánh xạ vector ghép nối trạng thái và hành động sang một số thực duy nhất, gồm hai tầng ReLU với 64 đơn vị mỗi tầng. Hàm `make_sac` khởi tạo tác nhân sao cho các bản sao mục tiêu ban đầu có trọng số giống hệt các critic tương ứng.

<!--en:3f9f2d09-->
Một bước cập nhật tuân theo sơ đồ ở :numref:`fig_rl_sac_update`, với ba hàm thành phần biểu diễn các hàm mất mát. Hàm `soft_target` tính mục tiêu :eqref:`eq_sac_target_twin` tại một hành động mới lấy từ chính sách hiện hành; đây là dữ liệu cố định cho bài toán hồi quy nên không có gradient nào truyền ngược qua đó. Hàm `critic_loss` hồi quy mọi critic về mục tiêu chung này, còn `actor_loss` biểu diễn :eqref:`eq_sac_actor` với giá trị nhỏ nhất của các critic tại một hành động tái tham số hóa mới, đồng thời trả về log-xác suất để hàm mất mát nhiệt độ tái sử dụng.

<!--en:604d6f23-->
Hàm `sac_step` thực thi bước cập nhật. Các critic thực hiện một bước tối ưu trên `critic_loss`, tiếp theo actor thực hiện một bước trên `actor_loss`. Nếu tác nhân có học $\beta$, tham số nhiệt độ sẽ cập nhật một bước trên $J(\beta)$ dựa vào log-xác suất vừa tính của actor. Cuối cùng, các critic mục tiêu dịch chuyển theo hệ số $\nu$ (đặt tên là `polyak` trong mã nguồn). Hàm trả về trung bình trên batch của $\log\pi_\theta$ (giá trị đối của nó ước lượng entropy của chính sách) và giữ nguyên kết quả trên thiết bị tính toán để vòng lặp huấn luyện không phải chờ đồng bộ ở từng bước cập nhật.

<!--en:d9cbc8cc-->
`descend` thực hiện một bước cập nhật của bộ tối ưu trên hàm mất mát; `lerp_` dịch chuyển mỗi trọng số mục tiêu một tỷ lệ `polyak` về phía trọng số của critic tương ứng.

<!--en:7fdf2c2a-->
`sac_step` được biên dịch bằng `nnx.jit`, nên nhận vào trực tiếp các mảng của batch cùng khóa ngẫu nhiên thay vì đối tượng `d2l.Batch`. `nnx.grad` lấy vi phân từng hàm mất mát theo đối số đầu tiên (nhóm critic hoặc actor); mục tiêu `y` đi vào hàm mất mát của critic như dữ liệu tĩnh. Kích thước batch không đổi nên bước cập nhật chỉ cần biên dịch một lần. `optax.incremental_update` tính trung bình Polyak giữa tham số của mỗi critic và bản sao mục tiêu của nó.

<!--en:20dedf9d-->
Hàm `train_sac` chạy một tác nhân trên môi trường Pendulum. Trong `warmup` bước đầu tiên, tác nhân chọn mômen xoắn ngẫu nhiên đều; sau đó actor điều khiển hành động, và theo sau mỗi bước môi trường là `utd` bước cập nhật. *Tỷ số cập nhật trên dữ liệu* (update-to-data ratio) này là số bước gradient thực hiện trên mỗi bước tương tác với môi trường. Vòng lặp lưu cờ `terminated` chứ không lưu `truncated`. Môi trường Pendulum không bao giờ kết thúc tự nhiên mà mỗi lượt tương tác chỉ dừng ở giới hạn thời gian 200 bước, nên cờ được lưu luôn bằng không và critic bootstrap xuyên qua điểm cắt đúng như yêu cầu đối với giới hạn thời gian (:numref:`sec_deeprl`). Cuối mỗi lượt, vòng lặp trả về tổng số bước, lợi tức của lượt đó, trung bình của $-\log\pi_\theta$ qua các lần cập nhật trong lượt (dùng làm ước lượng entropy) và giá trị $\beta$ hiện hành. Tỷ số cập nhật và bộ đệm được truyền làm đối số để mọi thí nghiệm bên dưới dùng chung một vòng lặp duy nhất – chính là vòng lặp ngoài chính sách của `train_dqn` trong :numref:`sec_dqn` mở rộng sang hành động liên tục. Hàm `make_update` gắn `sac_step` với tác nhân và chuyển một `d2l.Batch` lấy mẫu được thành các mảng, đồng thời khởi tạo hạt giống cho nhiễu lấy mẫu để kết quả của một lượt chạy không đổi dù chạy độc lập hay chạy nối tiếp sau các lượt khác.

<!--en:90b2f004-->
`nnx.cached_partial` gắn tác nhân vào bước cập nhật đã biên dịch một lần duy nhất, giúp vòng lặp không phải duyệt lại cây mô-đun của tác nhân ở mỗi lời gọi.

<!--en:3f3d8ba7-->
Hàm `run_arm` huấn luyện một cấu hình trên nhiều hạt giống ngẫu nhiên và giữ lại các tác nhân để đo đạc về sau. Bộ đệm của nó lưu toàn bộ chuyển tiếp của cả lượt chạy. Ta bắt đầu với hai cấu hình dùng hai critic sinh đôi và nhiệt độ học tự động: một lần cập nhật cho mỗi bước môi trường trong 20 000 bước, và mười lần cập nhật cho mỗi bước trong 4000 bước.

<!--en:9e1dbd17-->
## Hiệu quả mẫu và hiệu chuẩn giá trị

<!--en:f439845f-->
### Lợi tức theo số bước môi trường

<!--en:e83ebda9-->
Đồ thị biểu diễn lợi tức của từng lượt tương tác – lấy trung bình trượt trên năm lượt gần nhất – theo số bước môi trường, trong đó mức $-200$ đánh dấu ngưỡng của một bộ điều khiển biết vung con lắc lên và giữ thăng bằng. Biến `crossings` liệt kê, cho từng hạt giống của mỗi nhánh thử nghiệm, bước đầu tiên mà trung bình năm lượt chạm ngưỡng này (tìm bằng `d2l.steps_to` trong :numref:`sec_actorcritic`); giá trị `inf` đánh dấu lượt chạy không bao giờ đạt ngưỡng.

<!--en:cd024928-->
Ở cấu hình một lần cập nhật trên mỗi bước môi trường, mọi hạt giống đều vượt ngưỡng $-200$ sau khoảng năm đến mười một nghìn bước môi trường. Thuật toán REINFORCE kèm mức cơ sở học được chỉ vượt qua cùng ngưỡng đó trên tác vụ này sau vài trăm nghìn bước (:numref:`sec_deeprl`), tức nhiều hơn từ một đến hai bậc độ lớn. Ba thay đổi giải thích cho sự khác biệt này. Bộ đệm phát lại cho phép mỗi bước môi trường kích hoạt ngay một bước cập nhật gradient, trong khi REINFORCE phải tiêu tốn 1600 bước cho một lần cập nhật. Mục tiêu bootstrap giúp critic học từ từng chuyển tiếp đơn lẻ thay vì phải chờ lợi tức của cả lượt tương tác. Và gradient theo đường đi truyền trực tiếp hiểu biết của critic về việc giá trị thay đổi ra sao theo mômen xoắn sang cho actor.

<!--en:f5188bbd-->
Trước khi đi lên, các đường cong đều sụt xuống. Các lượt chạy dưới mômen xoắn ngẫu nhiên trong giai đoạn khởi động đạt lợi tức khoảng $-1{,}200$; ngay khi actor tiếp quản, lợi tức tụt xuống khoảng $-1{,}600$ trong khoảng từ 1500 đến 3000 bước – tệ hơn cả hành động ngẫu nhiên – trước khi tăng trở lại. Có hai kiểu hành vi có thể gây thiệt hại lớn như vậy: hoặc actor quay tròn con lắc liên tục và chịu phạt vận tốc, hoặc actor ghìm con lắc đứng yên ở đáy và chịu mức phạt góc lớn nhất. Để phân biệt hai khả năng, chúng ta đo tác động thực tế của chính sách lên con lắc: hàm `behavior` chạy mười lượt tương tác và báo cáo lợi tức trung bình, giá trị trung bình của $\cos\vartheta$ (bằng $-1$ ở đáy và $1$ ở đỉnh), cùng tốc độ góc trung bình $|\dot\vartheta|$. Ba bộ điều khiển cố định được dùng làm mốc đối chiếu: mômen xoắn bằng không, bộ điều khiển quay tròn luôn đẩy thuận chiều chuyển động với mômen xoắn $2\,\mathrm{sign}(\dot\vartheta)$ và bộ điều khiển giảm chấn $-2\tanh(2\dot\vartheta)$ luôn cản lại mọi chuyển động.

<!--en:235802e8-->
Ta so sánh ba bộ điều khiển mốc này với actor của từng hạt giống sau 2000 bước (ngay giữa vùng trũng lợi tức) và với một tác nhân đã huấn luyện xong. Vì mỗi lượt chạy đều ấn định hạt giống riêng, việc huấn luyện lại một hạt giống trong 2000 bước sẽ tái hiện chính xác đoạn đầu của lượt chạy ở trên. Ta đo hành động trung bình $c \tanh \mu_\theta(s)$ của actor:

<!--en:26768077-->
Sau 2000 bước, mọi actor đều giữ con lắc quanh vị trí đáy với $\cos\vartheta$ khoảng $-0.9$ và gần như đứng yên ở tốc độ không quá một radian mỗi giây. Hành vi này giống hệt bộ điều khiển giảm chấn – vốn có điểm số tệ nhất trong ba mốc tham chiếu – trong khi tác nhân đã huấn luyện giữ được con lắc gần đỉnh. Bộ điều khiển quay tròn cũng nhận mức lợi tức tương đương nhưng bằng chuyển động hoàn toàn khác: quay nhanh và có $\cos\vartheta$ gần bằng không, điều không xuất hiện ở bất kỳ actor nào. Như vậy, thoạt đầu actor học cách hãm dao động, khiến con lắc treo lơ lửng ở vị trí chịu phạt nặng nhất, rồi về sau mới học được cách bơm năng lượng để vung con lắc lên đỉnh. Trên cả hai mươi lượt chạy, hành động trung bình của actor sau 2000 bước đều ghìm con lắc ở đáy theo cùng một cách. Một nguyên nhân hợp lý (dù ta chưa kiểm chứng tách biệt) là critic non trẻ mới chỉ lan truyền chi phí đi trước vài bước, mà trong phạm vi vài bước ngắn ngủi thì chi phí vận tốc và mômen xoắn là thứ hành động tác động trực tiếp nhất, nên giảm chấn trông có vẻ tối ưu.

<!--en:bba4361e-->
Đường cong thứ hai thực hiện mười lần cập nhật sau mỗi bước môi trường. Nó vượt ngưỡng $-200$ chỉ sau 2400 đến 4000 bước môi trường, so với 5400 đến 11 200 bước khi cập nhật một lần mỗi bước, tức ít hơn khoảng 2.5 lần. Vùng trũng xuất hiện sớm hơn, quanh mốc 1200 bước, và biến mất trước mốc 1600. Số bước môi trường tiết kiệm được đánh đổi bằng chi phí tính toán: tính đến lúc vượt ngưỡng, tỷ số cập nhật cao hơn cần số bước gradient gấp khoảng ba lần, và toàn bộ lượt chạy 4000 bước thực hiện 30 000 bước gradient, gấp khoảng 1.6 lần con số 19 000 bước của lượt chạy 20 000 bước môi trường. Tỷ số cập nhật cao đổi năng lực tính toán lấy tương tác môi trường – đúng kiểu đánh đổi mà một cánh tay robot thực tế cần. Dưới ngưỡng 2400 bước, cách làm này hầu như không thể rút ngắn thêm vì 1000 bước đầu tiên là ngẫu nhiên và trung bình trượt năm lượt không thể chạm mức $-200$ trước bước 2000. Trên những tác vụ khó hơn, sự đánh đổi này vấp phải hai giới hạn. Một là hiện tượng ước lượng quá cao sẽ phân tích ngay dưới đây. Hai là *thiên kiến ưu tiên dữ liệu đầu* (primacy bias): mạng bị cập nhật quá nhiều lần trên một vài chuyển tiếp đầu tiên sẽ khớp chặt vào chúng đến mức học kém hiệu quả trên dữ liệu mới về sau; việc định kỳ khởi tạo lại trọng số mạng trong khi vẫn giữ nguyên bộ đệm là biện pháp khắc phục tiêu chuẩn :cite:`Nikishin.Schwarzer.DOro.ea.2022`.

<!--en:0698b6c4-->
### Entropy và nhiệt độ

<!--en:7fd7d762-->
Để thấy rõ vai trò của nhiệt độ học tự động, ta so sánh nó với mức cố định $\beta = 0.2$ – giá trị được nhiều bản lập trình sử dụng – qua ba lượt chạy bổ sung ở chế độ một lần cập nhật trên mỗi bước môi trường:

<!--en:0ea71f26-->
Nhiệt độ cố định vượt ngưỡng $-200$ trong cùng khoảng số bước như nhiệt độ học tự động, không bên nào vượt sớm hơn một cách nhất quán. Dưới đây là ước lượng entropy của cả hai cấu hình đặt cạnh mức mục tiêu $-1$ nat:

<!--en:abf9f08e-->
Với nhiệt độ học tự động, entropy giảm đều từ mức trên một nat xuống bám vào mục tiêu và giữ ổn định quanh đó từ khoảng bước 15 000 trở đi. Với mức cố định $\beta = 0.2$, entropy tụt xuống thấp hơn số không vài phần mười nat trong giai đoạn đang học vung lên, rồi lại dâng cao trở lại. Khi con lắc đã giữ thăng bằng được, mặt giá trị của critic trở nên gần như phẳng quanh mômen xoắn tối ưu nên việc trải rộng phân phối hầu như không làm giảm giá trị: đối với một critic bậc hai theo hành động có độ cong $h$, phân phối Gauss tối ưu có phương sai $\beta/h$ (bài tập :exref:`ex_sac-quadratic-critic`), nên critic càng phẳng thì chính sách càng được phép mở rộng. Tại mốc 20 000 bước, đà tăng này vẫn chưa dừng lại, nghĩa là entropy cuối cùng khi cố định nhiệt độ phụ thuộc vào thời điểm dừng huấn luyện. Quỹ đạo nhiệt độ của hai cấu hình trên thang logarit như sau:

<!--en:a9884e84-->
Cho tới khoảng bước 10 000, hệ số $\beta$ học tự động giảm từ $1$ theo một đường thẳng trên thang logarit: đó chính là bước dịch chuyển xấp xỉ bằng tốc độ học mỗi lần cập nhật của Adam khi entropy vẫn đang cao hơn mục tiêu. Giá trị này nằm gần $0.2$ vào thời điểm các lượt chạy vượt ngưỡng $-200$, sát với mức dự đoán $0.17$ sau 6000 lần cập nhật. Ngay khi entropy chạm mục tiêu, tốc độ giảm chậm lại và $\beta$ kết thúc ở mức vài phần trăm. Nhờ hạ thấp $\beta$ khi critic phẳng dần, cơ chế học nhiệt độ loại bỏ được cả cú sụt lẫn pha bật tăng trở lại của entropy, dù không làm thay đổi tốc độ học bài toán con lắc.

<!--en:77760a16-->
Lợi tức trong quá trình huấn luyện đến từ chính sách ngẫu nhiên vì bản thân entropy là một phần mục tiêu mà chính sách đó cực đại hóa. Ta cũng đánh giá riêng hành động trung bình tất định $c\tanh\mu_\theta(s)$ của từng tác nhân sau huấn luyện trên hai mươi lượt tương tác mỗi tác nhân:

<!--en:03df6812-->
Hành động trung bình của mọi tác nhân đều đạt lợi tức trong khoảng từ $-120$ đến $-190$, và việc lấy mẫu ngẫu nhiên từ chính sách chỉ làm lợi tức thay đổi tối đa khoảng mười điểm. Độ trải phụ thuộc trạng thái học được giúp duy trì tính ngẫu nhiên của chính sách với chi phí lợi tức không đáng kể.

<!--en:45c7d4a9-->
### Hiệu chuẩn critic

<!--en:0ed24a86-->
Vì actor leo theo critic nên sai số của critic sẽ trở thành sai số của actor. Để kiểm tra xem phép lấy giá trị nhỏ nhất của hai critic có thực hiện đúng chức năng thiết kế hay không, chúng ta so sánh dự đoán tại trạng thái đầu tiên của lượt tương tác với tổng giá trị mà chính sách thực sự thu về sau đó. Với mỗi tác nhân, ta chạy hai mươi lượt ngẫu nhiên và ghi lại $\min_j Q_{w_j}(s_0, a_0)$ bên cạnh lợi tức mềm chiết khấu thực tế $r_0 + \sum_{t \geq 1} \gamma^t \big(r_t - \beta \log \pi_\theta(a_t \mid s_t)\big)$, tức đại lượng mà một critic mềm dự đoán. Lợi tức thực tế trên có tính cả $-\beta \log \pi_\theta(a_0 \mid s_0)$, nhưng kỳ vọng của số hạng này bằng $\beta$ nhân với entropy tại $s_0$, có độ lớn dưới $0.1$ đối với các tác nhân đang xét. Tổng thực tế dừng ở bước 200 trong khi critic bootstrap vượt qua giới hạn thời gian và dự đoán tổng vô hạn; phần đuôi bị khuyết bằng $\gamma^{200} \approx 0.13$ nhân với giá trị tại bước 200, vốn xấp xỉ bằng không khi con lắc đã cân bằng.

<!--en:adcf44e8-->
Để có đối chứng khi không lấy giá trị nhỏ nhất, ta huấn luyện thêm các tác nhân chỉ dùng một critic duy nhất với mười lần cập nhật mỗi bước môi trường – chế độ mà cặp critic sinh đôi ở trên học nhanh nhất:

<!--en:4fb1bc40-->
Tác nhân một critic cũng chạm ngưỡng $-200$ trong cùng khoảng bước như cặp critic sinh đôi ở tỷ số cập nhật này, nên riêng đường cong lợi tức không phân biệt được hai bên. Nhưng phép đo hiệu chuẩn thì phân biệt rất rõ:

<!--en:c817f4b7-->
Giá trị nhỏ nhất của cặp critic nằm thấp hơn lợi tức thực tế ở hầu hết mọi lượt chạy, và chỉ nhỉnh hơn vài điểm ở các lượt còn lại. Ngược lại, mạng critic đơn lẻ dự đoán cao hơn giá trị nhỏ nhất của cặp critic ở mọi lượt chạy và cao hơn lợi tức thực tế trong phần lớn trường hợp. Qua hai mươi lượt chạy cho mỗi cấu hình, dấu sai lệch trên giữ nguyên nhất quán, trong khi độ lớn khoảng chênh lệch dao động hàng chục điểm giữa các lượt. Như vậy, phép lấy giá trị nhỏ nhất ngăn chặn được hiện tượng ước lượng quá cao của critic đơn lẻ, đổi lại bản thân nó dự đoán hơi thấp hơn thực tế; trên bài toán Pendulum, cả hai xu hướng này đều chưa làm thay đổi lợi tức cuối cùng. Câu hỏi liệu tỷ số cập nhật cao hơn có khiến critic đơn lẻ ước lượng quá cao nặng hơn hay không sẽ được khảo sát trong bài tập :exref:`ex_sac-update-ratio`.

<!--en:229aaa71-->
Bài toán con lắc giờ đã học xong chỉ sau vài nghìn bước môi trường, và tỷ số cập nhật cao hơn cho phép đổi thêm tính toán lấy số bước tương tác. Tuy thế, mỗi chuyển tiếp vẫn chỉ dạy cho critic một con số duy nhất là mục tiêu của một phép hồi quy, và ngay cả khi cập nhật mười lần mỗi bước thì pha vung lên vẫn cần tới vài nghìn chuyển tiếp. Một người chỉ cần đẩy xích đu vài lần đã đoán được nó sẽ đi đâu tiếp theo. :numref:`sec_model_based` đặt câu hỏi liệu một tác nhân học trực tiếp quy luật vật lý của con lắc từ các chuyển tiếp có thể lập kế hoạch để vung lên chỉ sau vài trăm bước hay không.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:3d809c0c-->
SAC cực đại hóa tổng phần thưởng và entropy bằng kiến trúc actor-critic ngoài chính sách. Bước đánh giá chính sách mềm cộng thêm $-\beta \log \pi$ vào mục tiêu bootstrap của critic, còn bước cải thiện chính sách mềm dịch chuyển actor về phía phép chiếu KL ngược của $e^{Q/\beta}$ thông qua gradient theo đường đi xuyên qua critic. Phép nén tanh giữ cho hành động bị chặn, và log-mật độ của nó cần số hạng đổi biến được tính dưới dạng ổn định số. Cặp critic sinh đôi cùng các bản sao trung bình Polyak ngăn critic ước lượng quá cao, trong khi nhiệt độ học tự động giữ entropy bám sát mức mục tiêu thay vì ấn định cứng tỷ giá giữa phần thưởng và entropy. Trên môi trường Pendulum, SAC vung con lắc lên thành công chỉ sau khoảng năm đến mười một nghìn bước môi trường khi cập nhật một lần mỗi bước, và sau khoảng ba nghìn bước khi cập nhật mười lần mỗi bước – ít hơn REINFORCE từ một đến hai bậc độ lớn.

<!--en:2294243a-->
## Bài tập

<!--en:06619925-->
1. **Entropy trong mục tiêu.** Số hạng $-\beta \log \pi_\theta$ trong
   :eqref:`eq_sac_target` giúp critic định giá cả lượng entropy thu được ở các
   trạng thái về sau, trong khi phần thưởng entropy cộng thêm của :numref:`sec_ppo` chỉ tác động trong
   hàm mất mát của actor. Xét trạng thái xuất phát $s_0$ có hai hành động L và R đều
   có phần thưởng bằng $0$. Hành động L dẫn tới trạng thái $s_L$ chỉ có một hành động
   khả dĩ duy nhất, còn hành động R dẫn tới trạng thái $s_R$ có $n$ hành động khả dĩ.
   Mọi hành động tại $s_L$ và $s_R$ đều có phần thưởng bằng $0$ và kết thúc lượt tương tác.
    1. Theo :eqref:`eq_maxent_objective`, hãy tính giá trị mềm tối ưu của
       $s_L$ và $s_R$ cùng xác suất tối ưu của hành động R tại $s_0$. Hãy tính giá trị số của
       xác suất này với $n = 10$ và $\gamma = 0.99$. Kết quả phụ thuộc vào
       $\beta$ như thế nào?
    1. Giả sử mục tiêu của critic bỏ qua số hạng $-\beta \log \pi_\theta$ trong khi
       hàm mất mát của actor vẫn giữ $\beta \log \pi_\theta$. Khi đó actor hội tụ về xác suất chọn R
       bằng bao nhiêu, và biến thể này thực chất tối ưu hóa hàm mục tiêu nào?
    1. Khoản phạt KL trong :numref:`sec_regularized` với phân phối tham chiếu
       đều trên tập hành động khả dĩ tại mỗi trạng thái bằng với phần thưởng cộng thêm
       entropy sai khác một hằng số. Hãy làm lại ý a với khoản phạt này. Vì sao
       hằng số đó làm thay đổi chính sách tối ưu ở đây nhưng lại không làm thay đổi
       chính sách tối ưu trên môi trường Pendulum?
   :exlabel:`ex_sac-entropy-in-target`

<!--en:35f1fb9f-->
1. [code] **Critic bậc hai.** Quanh hành động tốt nhất $a^\star$, giả sử critic có dạng
   bậc hai theo hành động một chiều,
   $Q(s, a) = Q(s, a^\star) - \frac{h}{2} (a - a^\star)^2$ với
   độ cong $h > 0$, và chính sách là phân phối Gauss chưa nén
   $\mathcal{N}(\mu, \sigma^2)$.
    1. Hãy cực đại hóa $\mathbb{E}_{a \sim \pi}[Q(s, a)] + \beta H(\pi)$ theo $\mu$ và
       $\sigma$. Hãy chứng minh rằng nghiệm cực đại là phân phối nghiêng mũ
       $e^{Q(s, \cdot)/\beta}/Z$, nghĩa là phép chiếu KL ngược trong
       :numref:`subsec_sac-soft-improvement` là chính xác đối với họ phân phối này.
    1. Hãy chứng minh rằng chính sách tối ưu chịu mức hụt giá trị
       $Q(s, a^\star) - \mathbb{E}_{a \sim \pi}[Q(s, a)] = \beta/2$ với mọi
       $h$.
    1. Bài tập :exref:`ex_regularized-identifiability`c trong
       :numref:`sec_regularized` đã chỉ ra cho bài toán một quyết định rằng việc nhân
       phần thưởng với một hệ số có cùng tác động như chia hệ số KL cho chính
       hệ số đó. Hãy chứng minh rằng trong mọi MDP, việc nhân mọi phần thưởng với
       $k > 0$ đều dẫn tới cùng chính sách tối ưu theo
       :eqref:`eq_maxent_objective` như khi chia $\beta$ cho $k$. Vì sao
       một giá trị $\beta$ cố định bắt buộc phải tinh chỉnh lại khi đơn vị đo phần thưởng thay đổi?
    1. Cho $\beta \to 0$. Chuyện gì xảy ra với $\sigma$? Tại $\beta = 0$ và
       $\sigma_\theta = 0$, hàm mất mát :eqref:`eq_sac_actor` trở thành
       $-Q_w\big(s, c \tanh \mu_\theta(s)\big)$, chính là hàm mất mát của actor
       tất định trong DDPG :cite:`Lillicrap.Hunt.Pritzel.ea.2016`. Khi đó sự
       khám phá của tác nhân phải đến từ đâu? Giới hạn này liên hệ thế nào với
       bài tập :exref:`ex_deep-rl-gaussian-score`b trong :numref:`sec_deeprl`?
    1. Hãy nhân mọi phần thưởng với $10$ trước khi đưa vào bộ đệm, giữ nguyên không nhân thang đo
       cho lợi tức lượt tương tác khi báo cáo, rồi huấn luyện một hạt giống với mức cố định
       $\beta = 0.2$ và một hạt giống với nhiệt độ học tự động. Hãy dùng kết quả ý c để
       dự đoán xem entropy của lượt chạy thứ nhất và giá trị $\beta$ cuối cùng của lượt chạy
       thứ hai thay đổi thế nào so với các lượt chạy trong :numref:`subsec_sac-entropy`, sau đó
       kiểm chứng bằng thực nghiệm. :citet:`Haarnoja.Zhou.Abbeel.ea.2018` minh họa độ nhạy của
       SAC dùng nhiệt độ cố định trước thang đo phần thưởng ở Hình 3(b) của bài báo.
   :exlabel:`ex_sac-quadratic-critic`

<!--en:71252ca2-->
1. [code] **Entropy của chính sách bị nén.** Cho
   $u \sim \mathcal{N}(\mu, \sigma^2)$ và $a = c \tanh u$ với $c = 2$ như
   trong `SquashedGaussianPolicy`.
    1. Hãy dùng :eqref:`eq_tanh_logdet` để chứng minh rằng

       $$H(\pi) = \tfrac{1}{2} \log(2 \pi e \sigma^2) + \mathbb{E}_u\big[\log(1 - \tanh^2 u)\big] + \log c.$$

       Tại $\mu = 0$, số hạng nào tăng theo $\sigma$ và số hạng nào giảm?
    1. Hãy tính $H$ tại $\mu = 0$ với $\sigma \in \{0.1, 0.3, 1, 3\}$ dưới dạng
       kỳ vọng theo $u$, bằng phương pháp Monte Carlo dùng `log_prob_u` hoặc bằng cầu phương số
       theo $u$. Giá trị $H$ đạt đỉnh quanh mức $\sigma$ nào? Hãy so sánh giá trị đỉnh đó với
       $\log 2c$ – entropy của phân phối đều trên $[-c, c]$, vốn là cận trên mà không
       mật độ nào trên đoạn này vượt qua được.
    1. Hãy khởi tạo mới một `SquashedGaussianPolicy` cho bài toán
       Pendulum. Hãy ước lượng entropy của nó bằng Monte Carlo qua `sample`, lấy trung bình
       trên $1{,}000$ trạng thái thu được dưới mômen xoắn ngẫu nhiên đều giống giai đoạn
       khởi động của `train_sac`. Ước lượng này gần tới mức nào so với
       giá trị ở ý b tại $\mu = 0$ và $\sigma = 1$? Những đầu ra nào của
       mạng vừa khởi tạo trên các trạng thái đó giải thích cho phần chênh lệch (nếu có)? Nếu hàm mất mát của actor
       chỉ giữ lại duy nhất số hạng $\beta \log \pi_\theta$, quỹ đạo entropy trong
       :numref:`subsec_sac-entropy` sẽ tiến về giá trị nào?

    *Phỏng theo môn CS 285 của Berkeley,
    [Assignment 3](https://rail.eecs.berkeley.edu/deeprlcourse/static/homeworks/hw3.pdf),
    Mục 3.3.*
   :exlabel:`ex_sac-squashed-entropy`

<!--en:59171369-->
1. **Học ngoài chính sách không cần tỷ số.** Bộ đệm của `train_sac` lưu giữ mọi
   chuyển tiếp của lượt chạy, bao gồm cả $1{,}000$ hành động khởi động ngẫu nhiên
   đều, trong khi :eqref:`eq_sac_target` và :eqref:`eq_sac_actor` luôn lấy mẫu
   hành động mới từ chính sách hiện hành.
    1. Xét một biến thể của `sac_step` thay $\tilde{a}'$ bằng hành động thực tế mà
       chính sách thu thập dữ liệu đã thực hiện ở bước kế tiếp tại $s'$. Khi đó critic
       ước lượng giá trị của chính sách nào, và số hạng
       $-\beta \log \pi_\theta(a' \mid s')$ đo đại lượng gì tại hành động ấy? Tỷ số
       nào sẽ hiệu chỉnh lại mục tiêu cho đúng, và vì sao không thể tính được tỷ số đó từ
       bộ đệm hiện tại?
    1. Cả hai hàm mất mát đều lấy trung bình trên các trạng thái lấy từ bộ đệm thay vì từ
       chính sách hiện hành. Mệnh đề trong
       :numref:`subsec_sac-soft-improvement` đảm bảo cải thiện chính sách tại từng
       trạng thái riêng lẻ. Vì sao trọng số phân bố giữa các trạng thái không ảnh hưởng khi cực đại hóa chính xác
       trên từng trạng thái? Vì sao trọng số đó lại quan trọng đối với một mạng actor có
       năng lực biểu diễn hữu hạn?
   :exlabel:`ex_sac-off-policy-without-ratios`

<!--en:e771d181-->
1. [code] **Lực hồi phục của số hạng Jacobi.** ● Trong hàm mất mát của actor
   :eqref:`eq_sac_actor`, số hạng $\beta \log \pi_\theta$ chứa
   $-\beta \log(1 - \tanh^2 u)$ cho mỗi tọa độ hành động, với
   $u = \mu_\theta(s) + \sigma_\theta(s) z$.
    1. Hãy dùng :eqref:`eq_tanh_logdet_stable` để chứng minh rằng số hạng này đóng góp
       $2 \beta \tanh(u)\, \partial u / \partial \theta$ vào gradient của
       hàm mất mát. Nó đẩy $u$ theo chiều nào và lực đẩy này có thể lớn tới mức nào?
    1. Dùng vi phân tự động trong float32, hãy tính đạo hàm
       theo $u$ của dạng ổn định số và của biểu thức có chốt bảo vệ
       `log(1 - tanh(u)**2 + 1e-6)` tại $u \in \{3, 5, 7, 10, 20\}$, rồi
       so sánh cả hai với $-2 \tanh u$. Vượt quá ngưỡng $|u|$ nào thì một actor
       huấn luyện bằng biểu thức có chốt bảo vệ sẽ đánh mất lực đẩy ở ý a?
    1. Hãy xóa `logdet` khỏi `log_prob_u`. Hãy chứng minh rằng số hạng entropy còn lại
       làm thay đổi hàm mất mát với tốc độ $-\beta/\sigma$ trên mỗi đơn vị $\sigma$ và
       không phụ thuộc vào $\mu$. Vì sao số hạng critic trong hàm mất mát không thể kìm
       $\sigma$ lại một khi $u$ đã bão hòa? Quỹ đạo theo dõi sẽ báo cáo mức entropy bằng bao nhiêu
       nếu $\sigma$ chạm ngưỡng kẹp trên $e^2$, và giá trị đó so sánh thế nào
       với cận trên ở bài tập :exref:`ex_sac-squashed-entropy`b?
    1. Hãy huấn luyện lại một hạt giống khi đã xóa số hạng trên. Hãy ghi lại đường cong lợi tức,
       quỹ đạo entropy và phép kiểm tra cầu phương của `squashed_logp` áp dụng cho
       mật độ đã sửa đổi. Những phép đo nào trong ba phép đo đó làm lộ ra lỗi sai?
   :exlabel:`ex_sac-jacobian-force`

<!--en:8fd00e6d-->
1. [code] **Tỷ số cập nhật.** Các lượt chạy trong
   :numref:`subsec_sac-sample-efficiency` thực hiện một và mười lần cập nhật cho mỗi
   bước môi trường.
    1. Hãy huấn luyện ba hạt giống với `utd=20` trong 3000 bước môi trường, lần lượt với
       cặp critic sinh đôi và với một critic đơn lẻ. Điểm vượt ngưỡng có đến sớm hơn
       so với mức mười lần cập nhật mỗi bước không? Hãy lặp lại thí nghiệm với `warmup=200`.
    1. Hãy đo các tác nhân ở ý a bằng hàm `calibration`. Độ chênh lệch của critic đơn lẻ
       có phình to thêm khi tăng từ mười lên hai mươi lần cập nhật mỗi bước không? Giá trị nhỏ nhất của cặp critic
       có tiếp tục nằm bằng hoặc thấp hơn lợi tức thực tế không?
    1. Hãy đếm số bước gradient mà mỗi lượt chạy thực hiện trước khi vượt ngưỡng
       $-200$ ở các mức một, mười và hai mươi lần cập nhật mỗi bước. Tỷ số cập nhật cao hơn
       đánh đổi thứ gì để tiết kiệm số bước môi trường, và yếu tố nào giới hạn mức độ
       đánh đổi đó?
   :exlabel:`ex_sac-update-ratio`

<!--en:be9a20d9-->
1. [extended] **Actor-critic mềm rời rạc.** ● Với tập hành động hữu hạn,
   mạng chính sách xuất trực tiếp các xác suất $\pi_\theta(\cdot \mid s)$
   qua hàm softmax, và mỗi critic xuất một giá trị cho từng hành động giống như
   mạng Q trong :numref:`sec_dqn` :cite:`Christodoulou.2019`.
    1. Hãy viết mục tiêu của critic và hàm mất mát của actor khi các kỳ vọng theo
       $\tilde{a}'$ và $\tilde{a}$ được tính chính xác bằng phép lấy tổng qua mọi hành động.
       Những thành phần nào của `SquashedGaussianPolicy` không còn cần thiết nữa? Vì sao
       gradient của actor không còn đòi hỏi critic phải khả vi
       theo hành động?
    1. Vì sao mức mục tiêu $\bar{H} = -\dim \mathcal{A}$ của cơ chế nhiệt độ tự động
       trong :numref:`subsec_sac-temperature` không còn có nghĩa đối với chính sách
       rời rạc, và mục tiêu entropy cho $|\mathcal{A}|$ hành động phải nằm trong
       khoảng nào?
    1. Hãy lập trình phương pháp này trên môi trường CartPole với cặp critic sinh đôi và mục tiêu Polyak,
       rồi so sánh lợi tức theo số bước môi trường với `train_dqn` của
       :numref:`sec_dqn` dưới cùng ngân sách bước và cùng các hạt giống.
   :exlabel:`ex_sac-discrete`

<!--en:e28a5f88-->
[Thảo luận](https://d2l.discourse.group/t/36805)

<!--en:dc7582ed-->
Điều khiển liên tục: DDPG, TD3 và actor-critic mềm<br>**học tăng cường cực đại hóa entropy · gradient theo đường đi · định thức Jacobi của phân phối Gauss nén · hai critic sinh đôi · nhiệt độ tự động · tỷ số cập nhật trên dữ liệu**

<!--en:1f6db362-->
::: {.slide title="Vì sao điều khiển liên tục cần phát lại kinh nghiệm và đạo hàm theo đường đi"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:6f63e2a0-->
- **Vì sao không thể áp dụng trực tiếp DQN:** Với mômen xoắn liên tục $u \in [-2, 2]$, tính $\max_{u'} Q_w(s', u')$ bên trong mỗi mục tiêu Bellman đòi hỏi giải một bài toán tối ưu hóa con ở từng bước.

<!--en:6169a044-->
- **Actor theo đường đi + phát lại kinh nghiệm:** Giữ lại bộ đệm phát lại và mạng mục tiêu của DQN, đồng thời huấn luyện actor $\tilde{a}_\theta(s, z)$ leo trực tiếp theo $\partial Q_w(s, a)/\partial a$ – cắt giảm chi phí mẫu trên Pendulum từ $\sim 300{,}000$ xuống $\sim 3{,}000$ bước.

<!--en:df56e321-->
::: {.slide title="Từ DDPG và TD3 đến actor-critic mềm (SAC)"}

<!--en:ea151974-->
[Tiến trình phát triển thuật toán]{.kicker}

<!--en:211a39bd-->
- **DDPG (2016):** Actor tất định $\mu_\theta(s)$ + một critic duy nhất $Q_{w^-}$; mong manh vì actor khai thác các đỉnh nhọn sai số của critic.

<!--en:55a8cd3c-->
- **TD3 (2018):** Bổ sung **hai critic sinh đôi** $\min_{j=1,2} Q_{w_j^-}(s', \tilde{a}')$ để triệt tiêu độ chệch cực đại hóa dương, nhưng vẫn dựa vào nhiễu khám phá gắn thêm thủ công.

<!--en:ef4f305d-->
- **SAC (2018):** Kết hợp hai critic sinh đôi với **actor phân phối Gauss nén ngẫu nhiên** và phần thưởng cực đại hóa entropy $-\beta \log \pi_\theta$.

<!--en:2a328e2a-->
::: {.slide title="Hàm mục tiêu học tăng cường cực đại hóa entropy"}

<!--en:9b0446a6-->
[Học tăng cường cực đại hóa entropy]{.kicker}

<!--en:e39250ce-->
- **Nhiệt độ $\beta > 0$:** Thiết lập tỷ giá quy đổi theo đơn vị phần thưởng trên mỗi nat entropy vi phân $H(\pi) = -\mathbb{E}[\log \pi(a \mid s)]$.

<!--en:b48f45ca-->
- **Ghi nhận công trạng entropy tương lai:** Cộng thưởng $\beta H(\pi(\cdot \mid s'))$ bên trong mục tiêu critic khuyến khích những hành động dẫn tới các trạng thái tương lai giàu lựa chọn và có entropy cao.

<!--en:fb0d5ed6-->
::: {.slide title="Tính tay hai hành động: giá trị mềm một mẫu chính xác"}

<!--en:21490583-->
[Trực giác cụ thể]{.kicker}

<!--en:2ce78d51-->
Xét một trạng thái đơn lẻ có hai hành động với giá trị $Q = (1, 0)$ ở nhiệt độ $\beta = 0.5$. Theo §{sec_regularized}, nghiệm tối ưu nghiêng là $\pi^\star \propto e^{Q/\beta} = (e^2, 1)/(e^2 + 1) = (0.88, 0.12)$ với giá trị mềm $\beta \log(e^2 + 1) = 1.063$:

<!--en:ddd39126-->
**Tính chất phương sai bằng không tại $\pi^\star$:** Tại nghiệm tối ưu nghiêng $\pi^\star(a) = e^{Q(a)/\beta}/Z$, biểu thức giá trị mềm $Q(a) - \beta \log \pi^\star(a) = \beta \log Z = 1.063$ nhận **đúng cùng một giá trị cho mọi hành động $a$**.

<!--en:a4494992-->
::: {.slide title="Đánh giá chính sách mềm: một hành động mới trong mục tiêu"}

<!--en:aff7f43d-->
[Đánh giá chính sách mềm]{.kicker}

<!--en:b94e2eb0-->
- **Không cần tỷ số lấy mẫu quan trọng:** Bước chuyển tiếp $(s, a, r, s')$ rút từ bộ đệm phát lại, còn hành động kế tiếp $\tilde{a}' \sim \pi_\theta(\cdot \mid s')$ được lấy mẫu *mới* từ chính sách hiện tại.

<!--en:5cce934f-->
- **Đảm bảo tính co:** Đánh giá chính sách mềm chính xác là một phép co hệ số $\gamma$ khi phần thưởng và entropy bị chặn.

<!--en:0a78767d-->
::: {.slide title="Cải thiện chính sách mềm qua phép chiếu KL ngược"}

<!--en:6e8f02fe-->
[Cải thiện chính sách mềm]{.kicker}

<!--en:76eb3867-->
Tại mỗi trạng thái $s$, tối đa hóa $\mathbb{E}_{a \sim \pi}[Q_w(s, a)] + \beta H(\pi(\cdot \mid s))$ tương đương với cực tiểu hóa **phân kỳ KL ngược** tới phân phối Boltzmann $e^{Q_w(s, \cdot)/\beta} / Z(s)$:

<!--en:72ad1e5b-->
- **Hành vi tìm đỉnh:** Khi $Q_w(s, \cdot)$ có hai đỉnh tách biệt, cực tiểu hóa KL ngược $D_{\textrm{KL}}(\pi_\theta \Vert e^{Q/\beta}/Z)$ phạt nặng việc đặt xác suất vào thung lũng giữa hai đỉnh, giúp chính sách đơn đỉnh bám gọn vào một đỉnh duy nhất.

<!--en:52946d31-->
- **Tái tham số hóa (gradient theo đường đi):** Viết $\tilde{a}_\theta(s, z) = c \tanh\big(\mu_\theta(s) + \sigma_\theta(s) z\big)$ cho phép $\nabla_\theta L_\pi(\theta)$ truyền thẳng qua $\partial Q_w(s, a) / \partial a$ theo quy tắc đạo hàm hàm hợp.

<!--en:a9e3f451-->
- **Định lý cải thiện chính sách mềm:** Nếu phép chiếu KL ngược tại mọi trạng thái đều cải thiện so với $\pi_{\textrm{old}}$, thì $V^{\pi_{\textrm{new}}}(s) \ge V^{\pi_{\textrm{old}}}(s)$ đúng trên mọi trạng thái $s$.

<!--en:d66c160e-->
::: {.slide title="Vì sao cắt ngưỡng cứng làm hỏng gradient theo đường đi"}

<!--en:1a02c719-->
[Hành động liên tục bị chặn]{.kicker}

<!--en:4f72deb8-->
- **Vì sao cắt ngưỡng cứng thất bại:** Với $|u| > c$, đạo hàm $\frac{d}{du}\textrm{clip}(u, -c, c) = 0$ triệt tiêu hoàn toàn gradient actor theo đường đi, đồng thời việc dồn khối lượng đuôi phân phối lên hai biên $\pm c$ làm mật độ liên tục $\log \pi(a \mid s)$ không xác định.

<!--en:35b3cbdc-->
- **Phân phối Gauss nén trơn:** Lấy mẫu $u \sim \mathcal{N}(\mu_\theta(s), \sigma_\theta(s)^2)$ rồi đặt $a = c\tanh(u) \in (-c, c)$ giữ cho $da/du = c(1 - \tanh^2 u) > 0$ tại khắp mọi nơi.

<!--en:f26f37a7-->
::: {.slide title="Hệ số Jacobi đổi biến của hàm tanh"}

<!--en:adc8d257-->
[Thiết lập hàm mật độ]{.kicker}

<!--en:f135fbf4-->
- Vì $a_i = c \tanh(u_i)$ nén các khoảng gần hai biên $\pm c$ theo thừa số Jacobi $da_i / du_i = c(1 - \tanh^2 u_i)$, bảo toàn xác suất $\pi(a)\,da = \mathcal{N}(u; \mu, \sigma)\,du$ cho ta:
  $$\log \pi(a \mid s) = \sum_{i=1}^d \Big[\log \mathcal{N}(u_i; \mu_i, \sigma_i) - \log(1 - \tanh^2 u_i) - \log c\Big]$$

<!--en:699f940c-->
- Gần $a = \pm 2$, việc nén phần đuôi của $u$ tạo nên gai mật độ sát biên; bỏ sót số hạng Jacobi sẽ không tính phần dồn khối lượng này và cho tích phân bằng $1.13 \neq 1$.

<!--en:0e9ec8e3-->
::: {.slide title="Lập trình chính sách Gauss bị nén"}

<!--en:927d2e90-->
[Lập trình chính sách]{.kicker}

<!--en:99758412-->
`SquashedGaussianPolicy` bao bọc thân mạng ReLU 2 tầng cùng các đầu ra kỳ vọng và log độ lệch chuẩn phụ thuộc trạng thái (`state_std=True`), tính $\log \pi(a \mid s)$ trực tiếp từ mẫu $u$ trước khi nén mà không bao giờ gọi `arctanh`:

<!--en:cbfb6e63-->
::: {.slide title="Lập trình chính sách Gauss bị nén (tiếp)"}

<!--en:927d2e90-2-->
[Lập trình chính sách]{.kicker}

<!--en:4e5c3e98-->
Phép đổi biến: `log_prob_u` tính điểm cho mẫu $u$ trước khi nén, còn `sample` lấy mẫu hành động tái tham số hóa kèm theo log-xác suất:

<!--en:6f38d51d-->
::: {.slide title="Lập trình chính sách Gauss bị nén (tương tác)"}

<!--en:927d2e90-3-->
[Lập trình chính sách]{.kicker}

<!--en:286a115b-->
Tương tác với môi trường nhận vào trạng thái kiểu numpy: `_draw` lấy mẫu $u$ từ đầu mạng cùng nhiễu của `rng`, rồi `act` nén mẫu đó lại:

<!--en:503b5857-->
::: {.slide title="Lập trình chính sách Gauss bị nén (tương tác, tiếp)"}

<!--en:927d2e90-4-->
[Lập trình chính sách]{.kicker}

<!--en:855b5fe8-->
`act_logp` trả về thêm $\log \pi(a \mid s)$, còn `act_greedy` nén giá trị kỳ vọng để phục vụ đánh giá:

<!--en:e70decf0-->
::: {.slide title="Định thức logarit ổn định số và kiểm tra cầu phương"}

<!--en:16100594-->
[Độ chính xác số]{.kicker}

<!--en:3dbc339e-->
Trong `float32`, $\tanh(u)$ làm tròn thành $1.000000$ khi $|u| \ge 10$, khiến $\log(1 - \tanh^2 u) = -\infty$ (trong khi chốt bảo vệ ngây thơ $+10^{-6}$ bị đóng băng ở $-13.82$ và triệt tiêu gradient hồi phục $-2\tanh u$). Biến đổi đại số giúp loại bỏ hoàn toàn hiện tượng triệt tiêu thảm khốc:

<!--en:6b9ddb5d-->
::: {.slide title="Hai critic sinh đôi và mạng mục tiêu trung bình Polyak"}

<!--en:5dd2ff1d-->
[Kiến trúc critic]{.kicker}

<!--en:b5770f1d-->
- **Double-Q cắt dưới (hai critic sinh đôi):** Vì actor leo theo $\nabla_a Q_w(s, a)$ sẽ có xu hướng tìm đến các hành động bị ước lượng quá cao, SAC huấn luyện hai critic độc lập $Q_{w_1}, Q_{w_2}$ và lấy **giá trị nhỏ nhất theo từng điểm** trong cả mục tiêu lẫn hàm mất mát của actor:
  $$y = r + \gamma(1 - \textrm{term})\Big(\min_{j=1,2} Q_{w_j^-}(s', \tilde{a}') - \beta \log \pi_\theta(\tilde{a}' \mid s')\Big)$$

<!--en:e060fc71-->
- **Trung bình Polyak ($\nu = 0.005$):** Thay vì cập nhật nhảy bậc sau mỗi $250$ bước, trọng số mạng mục tiêu dịch chuyển dần sau mỗi bước cập nhật: $w_j^- \leftarrow \nu w_j + (1 - \nu) w_j^-$ (chu kỳ bán rã $\ln 2 / \nu \approx 139$ lần cập nhật).

<!--en:15576e8a-->
::: {.slide title="Tự động điều chỉnh nhiệt độ qua hạ gradient đối ngẫu"}

<!--en:c830629f-->
[Ràng buộc entropy]{.kicker}

<!--en:3877a89e-->
- **Entropy mục tiêu $\bar{H} = -\dim(\mathcal{A})$:** Áp đặt mức $-1.0\text{ nat}$ trên Pendulum bất kể thang đo phần thưởng.

<!--en:654b0ab0-->
- **Vòng phản hồi tự động:** Với $\partial J / \partial \log\beta = \hat{H}_{\textrm{batch}} - \bar{H}$, mức ngẫu nhiên dư thừa ($\hat{H} > \bar{H}$) làm giảm $\log\beta$, trong khi entropy quá hẹp ($\hat{H} < \bar{H}$) làm tăng $\log\beta$.

<!--en:8be8012b-->
::: {.slide title="Lớp chứa SoftActorCritic và các hàm mất mát"}

<!--en:d5663700-->
[Các thành phần mô-đun]{.kicker}

<!--en:2dcea2e4-->
`SoftActorCritic` đóng gói actor Gauss bị nén, hai critic giá trị hành động sinh đôi $Q_{w_1}, Q_{w_2}$ (nhận vector ghép nối $[s, a] \in \mathbb{R}^4$), các bản sao mục tiêu Polyak của chúng và $\log \beta$:

<!--en:556bceaf-->
::: {.slide title="Thực thi một bước cập nhật SAC hoàn chỉnh" layout="tight" only="pytorch"}

<!--en:61ab2693-->
[Bước cập nhật]{.kicker}

<!--en:51b6823b-->
Mỗi lời gọi `sac_step` hồi quy cả hai critic về mục tiêu mềm dùng chung $y$ (lấy giá trị nhỏ nhất của hai mạng), cập nhật actor qua gradient theo đường đi của $\beta \log \pi_\theta - \min_j Q_{w_j}$, cập nhật $\log \beta$ để entropy chính sách bám theo $\bar{H} = -1$ và pha trộn mạng mục tiêu với hệ số $\nu = 0.005$:

<!--en:291e231e-->
::: {.slide title="Thực thi một bước cập nhật SAC hoàn chỉnh (tiếp)" layout="tight" only="pytorch"}

<!--en:61ab2693-2-->
[Bước cập nhật]{.kicker}

<!--en:c495f3c8-->
Bước cập nhật nhiệt độ điều chỉnh $\log \beta$ nhằm đẩy entropy của chính sách về mức mục tiêu, còn phép trung bình Polyak dịch chuyển dần các critic mục tiêu:

<!--en:2dd30582-->
::: {.slide title="Thực thi một bước cập nhật SAC hoàn chỉnh" layout="tight" only="jax"}

<!--en:61ab2693-3-->
[Bước cập nhật]{.kicker}

<!--en:51b6823b-2-->
Mỗi lời gọi `sac_step` hồi quy cả hai critic về mục tiêu mềm dùng chung $y$ (lấy giá trị nhỏ nhất của hai mạng), cập nhật actor qua gradient theo đường đi của $\beta \log \pi_\theta - \min_j Q_{w_j}$, cập nhật $\log \beta$ để entropy chính sách bám theo $\bar{H} = -1$ và pha trộn mạng mục tiêu với hệ số $\nu = 0.005$:

<!--en:31bd7697-->
::: {.slide title="Thực thi một bước cập nhật SAC hoàn chỉnh (tiếp)" layout="tight" only="jax"}

<!--en:61ab2693-4-->
[Bước cập nhật]{.kicker}

<!--en:c495f3c8-2-->
Bước cập nhật nhiệt độ điều chỉnh $\log \beta$ nhằm đẩy entropy của chính sách về mức mục tiêu, còn phép trung bình Polyak dịch chuyển dần các critic mục tiêu:

<!--en:1b95cb3b-->
::: {.slide title="Vòng lặp huấn luyện liên tục ngoài chính sách"}

<!--en:b0a65151-->
[Vòng lặp huấn luyện]{.kicker}

<!--en:c1aad572-->
Sau `warmup = 1000` bước ngẫu nhiên đều, `train_sac` thực hiện `utd` (**tỷ số cập nhật trên dữ liệu**) bước gradient cho mỗi bước môi trường – cho phép đánh đổi chi phí tính toán lấy số lần tương tác thực tế:

<!--en:db5e9a83-->
::: {.slide title="Vòng lặp huấn luyện liên tục ngoài chính sách (tiếp)"}

<!--en:b0a65151-2-->
[Vòng lặp huấn luyện]{.kicker}

<!--en:d6de6c4d-->
Mỗi bước môi trường chọn hành động (ngẫu nhiên đều trong giai đoạn khởi động), lưu chuyển tiếp và chạy `utd` lần cập nhật; cuối mỗi lượt tương tác báo cáo lợi tức, entropy và $\beta$:

<!--en:87ff1839-->
::: {.slide title="Hiệu quả mẫu trên Pendulum: UTD 1 so với UTD 10"}

<!--en:a7187495-->
[Hiệu quả mẫu]{.kicker}

<!--en:b12ed616-->
- **1 lần cập nhật mỗi bước (`UTD 1`):** Vượt ngưỡng $-200$ sau **$5{,}400$ đến $11{,}200$ bước** trên 20 hạt giống ($5{,}400$–$6{,}600$ ở ba hạt giống minh họa) – ít bước hơn gần $50\times$ so với REINFORCE.

<!--en:d96b3565-->
- **10 lần cập nhật mỗi bước (`UTD 10`):** Vượt ngưỡng $-200$ sau **$2{,}400$ đến $4{,}000$ bước** trên 20 hạt giống ($2{,}400$–$2{,}600$ ở ba hạt giống minh họa, sát ngưỡng sàn $2{,}000$ bước của giai đoạn khởi động cộng cửa sổ trung bình), đổi lại tốn số bước gradient gấp $\sim 3\times$ tính đến lúc vượt ngưỡng.

<!--en:089ce766-->
::: {.slide title="Chẩn đoán vùng trũng lợi tức đầu kỳ: giảm chấn trước khi bơm năng lượng"}

<!--en:0ef4395b-->
[Phân tích hành vi]{.kicker}

<!--en:3782b1e8-->
Vì sao lợi tức tụt từ mức $-1{,}200$ của chính sách ngẫu nhiên xuống $-1{,}700$ quanh bước $2{,}000$ trước khi leo lên $-170$? So sánh actor ở bước $2{,}000$ với ba bộ điều khiển giải tích giúp lý giải cú sụt này:

<!--en:0d4228ff-->
**Giai đoạn giảm chấn thiển cận:** Tại mốc $2{,}000$ bước, critic non trẻ mới chỉ lan truyền phần thưởng đi trước vài bước, nơi việc giảm chi phí vận tốc góc $0.1\dot\vartheta^2$ chiếm ưu thế. Vì vậy actor **hãm chuyển động** ($|\dot\vartheta| < 1\text{ rad/s}$), để con lắc treo đứng yên ở đáy ($\cos\vartheta \approx -0.93$, tốn chi phí $\pi^2 \approx 9.9$ mỗi bước) cho tới khi giá trị vung lên qua nhiều bước kịp lan truyền về.

<!--en:3d5c2b80-->
::: {.slide title="Động lực entropy của chính sách: beta học tự động so với cố định"}

<!--en:9e35e966-->
[Quỹ đạo entropy]{.kicker}

<!--en:ff697da5-->
- **$\beta$ học tự động (xanh dương):** Đưa entropy chính sách giảm mượt từ khoảng $+1.3\text{ nats}$ xuống bám đúng mục tiêu $\bar{H} = -1.0\text{ nat}$ và giữ phẳng từ mốc $15{,}000$ bước trở đi.

<!--en:9c5bcf97-->
- **$\beta = 0.2$ cố định (cam):** Entropy tụt xuống dưới mức 0 vài phần mười nat trong lúc học vung lên, rồi **bật tăng trở lại** sau khi đã giữ thăng bằng thuần thục – bởi critic khi cân bằng có độ cong $h$ phẳng, mà phương sai Gauss tối ưu của critic bậc hai tỷ lệ theo $\sigma^2 = \beta / h$.

<!--en:24f4b275-->
::: {.slide title="Quỹ đạo nhiệt độ đối ngẫu và chi phí lấy mẫu" layout="tight"}

<!--en:ebde68c7-->
[Nhiệt độ và đánh giá]{.kicker}

<!--en:a8e6633d-->
- **Suy giảm tuyến tính theo log:** Chừng nào $\hat{H} > -1$, Adam kéo $\log \beta$ giảm xuống một lượng xấp xỉ tốc độ học $\approx 3 \times 10^{-4}$ mỗi lần cập nhật, khớp với dự đoán $e^{-1.8} \approx 0.17$ ở $6{,}000$ lần cập nhật ($7\text{k}$ bước môi trường) trước khi ổn định gần $0.03$.

<!--en:8a2dbc78-->
::: {.slide title="Quỹ đạo nhiệt độ đối ngẫu và chi phí lấy mẫu (tiếp)" layout="tight"}

<!--en:ebde68c7-2-->
[Nhiệt độ và đánh giá]{.kicker}

<!--en:7d15b2bb-->
- **Khám phá hầu như không tốn chi phí khi hội tụ:** Đánh giá hành động trung bình tất định $c\tanh\mu_\theta(s)$ so với lấy mẫu ngẫu nhiên cho thấy độ trải phụ thuộc trạng thái chỉ làm giảm tối đa $\sim 10$ điểm lợi tức.

<!--en:69256d1a-->
::: {.slide title="Hiệu chuẩn critic: giá trị nhỏ nhất của cặp critic so với critic đơn"}

<!--en:b9106305-->
[Hiệu chuẩn giá trị]{.kicker}

<!--en:6d78db23-->
So sánh dự đoán ở trạng thái đầu $\min_j Q_{w_j}(s_0, a_0)$ với lợi tức mềm chiết khấu thực tế trong 200 bước $\sum_{t=0}^{199} \gamma^t (r_t - \beta \log \pi_\theta(a_t \mid s_t))$ cho thấy rõ điều mà phép lấy giá trị nhỏ nhất của cặp critic ngăn chặn:

<!--en:2ef729ed-->
Dù cả hai đều chạm ngưỡng $-200$ trên Pendulum, **critic đơn ước lượng quá cao một cách hệ thống** lợi tức mềm thực tế trên hầu hết mọi hạt giống, trong khi **giá trị nhỏ nhất của cặp critic** nằm dưới lợi tức thực tế ở gần như mọi lượt chạy (cao hơn cùng lắm vài điểm).

<!--en:b104f0fc-->
::: {.slide title="Kiểm tra khái niệm: giới hạn, độ cong và lực hồi phục Jacobi"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:29bcd7d9-->
Kiểm tra mức độ nắm vững cơ chế toán học của SAC:

<!--en:a43955d3-->
1. **Giới hạn tất định:** Nếu đặt đồng thời nhiệt độ $\beta = 0$ và độ lệch chuẩn chính sách $\sigma_\theta = 0$ trong hàm mất mát của actor và mục tiêu cặp critic của SAC, ta thu lại được thuật toán nào và thuật toán đó phải khám phá bằng cách nào?

<!--en:a1fcfdf0-->
2. **Đổi thang đo phần thưởng:** Nếu nhân toàn bộ phần thưởng của Pendulum với $10$, hệ số $\beta$ phải thay đổi thế nào để chính sách tối ưu chính xác $\pi^\star$ giữ nguyên không đổi, và cơ chế tự động điều chỉnh nhiệt độ sẽ phản ứng ra sao?

<!--en:f67053a0-->
3. **Lực hồi phục Jacobi:** Sử dụng $\log(1 - \tanh^2 u) = 2(\log 2 - u - \operatorname{softplus}(-2u))$, đạo hàm $\frac{\partial}{\partial u}\big[-\beta \log(1 - \tanh^2 u)\big]$ trong hàm mất mát của actor bằng bao nhiêu, và chuyện gì xảy ra nếu dùng công thức có chốt bảo vệ $\log(1 - \tanh^2 u + 10^{-6})$ tại $u = 12$ trong `float32`?

<!--en:557b98b6-->
**Đáp án:**

<!--en:7ecb603d-->
1. Hàm mất mát của actor trở thành $-\min_{j=1,2} Q_{w_j}(s, c\tanh\mu_\theta(s))$: đó chính là **DDPG kết hợp cặp critic sinh đôi của TD3**. Vì chính sách là tất định, cần phải cộng thêm nhiễu bên ngoài vào hành động trong quá trình thu thập dữ liệu.

<!--en:aad6789f-->
2. Đổi thang đo $r \to 10r$ đòi hỏi **$\beta \to 10\beta$** để tỷ số $r/\beta$ bất biến; cơ chế tự động điều chỉnh nhiệt độ sẽ tự hội tụ về mức $\beta$ lớn hơn $10\times$ vì $\partial J(\beta)/\partial \log\beta = \hat{H} - \bar{H}$ chỉ phụ thuộc vào entropy.

<!--en:a69fac6c-->
3. Đạo hàm chính xác bằng **$+2\beta \tanh(u)$**, có tác dụng kéo các kích hoạt $u$ bị bão hòa trước phép nén quay về gần $0$; trong `float32` tại $u = 12$, hiệu $1 - \tanh^2(12)$ bị tràn dưới về $0$, khiến đạo hàm của công thức gắn chốt bảo vệ triệt tiêu về **$0$**.

<!--en:b0e32c95-->
::: {.slide title="Tóm tắt: các thành phần và vai trò trong actor-critic mềm"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:a0b98ceb-->
| Thành phần SAC | Biểu thức toán học | Vấn đề giải quyết | Hiệu quả đo được trên Pendulum |

<!--en:1fe5cca1-->
| **Mục tiêu critic mềm** | $r + \gamma(1-\textrm{term})\big(\min_j Q_{w_j^-}(s', \tilde{a}') - \beta \log \pi_\theta(\tilde{a}' \mid s')\big)$ | Ước lượng giá trị ngoài chính sách không cần tỷ số quan trọng | Đánh giá phần thưởng + entropy tương lai từ 1 mẫu mới $\tilde{a}'$ |

<!--en:946fa5b5-->
| **Mất mát actor theo đường đi** | $\mathbb{E}_{s, z}\big[\beta \log \pi_\theta(\tilde{a}_\theta \mid s) - \min_j Q_{w_j}(s, \tilde{a}_\theta)\big]$ | Phương sai cao của gradient hàm điểm số | Độ dốc trực tiếp $\partial Q / \partial a$; ít bước hơn $\sim 50\times$ so với REINFORCE |

<!--en:cb175832-->
| **Log-định thức Jacobi của tanh** | $-2\big(\log 2 - u - \operatorname{softplus}(-2u)\big) - \log c$ | Mật độ không xác định và mất gradient khi cắt ngưỡng cứng | Tích phân mật độ bằng $1.000000$, không bị tràn dưới `float32` |

<!--en:3cf2f648-->
| **Hai critic sinh đôi + Polyak** | $\min(Q_{w_1^-}, Q_{w_2^-})$, $w_j^- \leftarrow 0.005 w_j + 0.995 w_j^-$ | Độ chệch cực đại hóa liên tục khi actor leo theo $Q$ | Giữ giá trị mềm dự đoán bằng hoặc thấp hơn lợi tức thực tế ở hầu hết lượt chạy |

<!--en:55257f7e-->
| **Nhiệt độ đối ngẫu ($\beta$)** | $\min_{\log\beta} -\log\beta\, \mathbb{E}[\log \pi_\theta(a \mid s) + \bar{H}]$ | Độ nhạy của $\beta$ cố định với thang đo thưởng và độ cong critic | Khóa entropy chính sách ở $\bar{H} = -1\text{ nat}$ ngay cả khi critic phẳng dần |
