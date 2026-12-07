<!--en:7902ddfd-->
# Đọc thêm

<!--en:e3a1d72f-->
Bảy mục vừa qua đã đưa chúng ta đi từ quỹ đạo của một điểm đơn lẻ đến một dòng biến nhiễu thành dữ liệu, và trên chặng đường đó đã lướt qua khá nhiều câu hỏi mà không dừng lại giải đáp. Tích phân ngẫu nhiên nào mô tả đúng nhiễu trong một hệ vật lý? Phương pháp liên hợp sẽ biến đổi ra sao khi bản thân mô hình là một SDE? Mỗi mục ngắn dưới đây sẽ đón lấy một câu hỏi như vậy và chỉ rõ nơi tìm thấy câu trả lời.

<!--en:25736441-->
Phần thực hành của các mô hình khuếch tán thuộc về :numref:`chap_diffusion` cùng mục đọc thêm của chương đó (:numref:`sec_diffusion-further-reading`), nên những phương pháp được trình bày ở đó chỉ được dẫn chiếu ngắn gọn tại đây. Phần còn lại là toán học. Chúng tôi gợi ý đọc ba mục đầu tiên trước: bộ tích phân hàm mũ, một lý do giải thích vì sao bộ lấy mẫu khuếch tán chỉ cần rất ít bước; dòng gradient Wasserstein, cho biết mật độ khuếch tán thực sự đang đi xuống theo đại lượng nào; và cầu Schrödinger, bản đối ứng ngẫu nhiên của phép ghép cặp tối ưu. Các mục còn lại giải đáp những câu hỏi mà người đọc có thể đặt ra hoặc không. Người đọc dừng lại ở :numref:`sec_mdl-flow-matching-transport` sẽ không bỏ lỡ bất kỳ kiến thức nào mà phần còn lại của cuốn sách sử dụng.

<!--en:86e5b87a-->
## Bộ giải

<!--en:96f8e5b4-->
### Bộ tích phân hàm mũ

<!--en:85c914c1-->
ODE dòng xác suất của quá trình bảo toàn phương sai (VP) với hàm điểm đã học (:numref:`sec_mdl-score-based-generative-modeling`), $\dot{\mathbf x}=-\tfrac12\beta\,\mathbf x-\tfrac12\beta\,\mathbf s_{\boldsymbol\theta}(\mathbf x,t)$, có dạng bán tuyến tính: gồm một số hạng tuyến tính đã biết dưới dạng đóng cộng với một thành phần học được. Một bước Runge–Kutta rời rạc hóa cả hai phần, nên số hạng tuyến tính vừa cộng thêm vào sai số vừa giới hạn kích thước bước thông qua ngưỡng ổn định ở :numref:`sec_mdl-stiffness-implicit`, bất kể thành phần học được trơn đến mức nào. Điều đó thật lãng phí vì số hạng tuyến tính vốn giải được chính xác. Bộ tích phân hàm mũ xem thành phần học được như tín hiệu đầu vào của một phương trình tuyến tính có cưỡng bức (:numref:`subsec_mdl-ode-driven-linear`): công thức biến thiên hằng số truyền trạng thái qua số hạng tuyến tính một cách chính xác, và chỉ riêng tích phân của thành phần học được mới cần xấp xỉ.

<!--en:a0ad20ba-->
Nếu giữ cố định thành phần học được trên toàn bước, kết quả chính là phép giữ bậc không của tiểu mục đó, với đầu ra của mạng đóng vai trò đầu vào cưỡng bức. Bước tính sẽ hoàn toàn chính xác nếu đầu ra ấy không đổi, và đạt bậc nhất khi đầu ra biến thiên. Chương này đã từng thực hiện bước đi ấy một lần mà chưa gọi tên: phép chia cho $\sqrt{\bar\alpha_t}$ trong :numref:`sec_mdl-ddim-guidance` đã khử bỏ số hạng tuyến tính, rồi DDIM giữ nguyên dự đoán nhiễu trên suốt một sải bước. Như vậy, DDIM chính là bộ tích phân hàm mũ bậc nhất.

<!--en:6ddb12f6-->
Các bộ lấy mẫu thuộc họ này khác nhau ở đại lượng mà chúng giữ cố định (hàm điểm, dự đoán nhiễu hay dự đoán điểm sạch) và ở biến thời gian được chọn. Các phương pháp bậc cao hơn thay hằng số bằng một đa thức nội suy qua nhiều giá trị dự đoán. :citet:`Hochbruck.Ostermann.2010` tổng quan lý thuyết này. Những bộ lấy mẫu khuếch tán xây dựng trên đó gồm có DEIS :cite:`Zhang.Chen.2023` và DPM-Solver :cite:`Lu.Zhou.Bao.ea.2022`. Bộ lấy mẫu thứ hai là chủ đề của bài tập :exref:`ex_samplers-dpm-solver` trong :numref:`sec_diffusion-samplers`, còn các hậu duệ của nó được liệt kê ở :numref:`sec_diffusion-further-reading`. Đối với SDE, cùng ý tưởng đó dẫn tới bước Euler–Maruyama hàm mũ trong bài tập :exref:`ex_mdl-sdes-exact-vp-discretization` của :numref:`sec_mdl-sdes`.

<!--en:c8d19ae2-->
### Tích phân hình học và phương pháp nhảy cóc

<!--en:a097bea8-->
Trên một bộ dao động không ma sát, phương pháp Euler tiến làm tăng năng lượng sau mỗi bước còn Euler lùi làm mất năng lượng, nên khi chạy dài hạn phương pháp thứ nhất văng ra xa vô cùng còn phương pháp thứ hai dừng hẳn lại. Dùng phương pháp bậc cao hơn chỉ trì hoãn chứ không xóa bỏ hiện tượng này. *Tích phân hình học* đặt ra một yêu cầu khác cho bộ giải: nó phải bảo toàn cấu trúc hình học của dòng chính xác, dù có bám sát quỹ đạo tức thời hay không. Một phương pháp *symplectic*, chẳng hạn Euler symplectic hay phương pháp nhảy cóc (leapfrog), bảo toàn diện tích trong mặt phẳng vị trí và xung lượng giống hệt như dòng chính xác (khi có nhiều tọa độ hơn thì diện tích trở thành thể tích).

<!--en:3c680ab6-->
Khi đó, phân tích sai số ngược chứng minh rằng một phương pháp như vậy sẽ bám theo dòng chính xác của một hàm năng lượng hơi biến dạng đôi chút, với sai số nhỏ cỡ hàm mũ theo $1/h$. Nhờ vậy sai số năng lượng thực của nó luôn bị chặn trên những khoảng thời gian rất dài thay vì tăng dần theo chân trời tích phân. Bài tập :exref:`ex_mdl-odes-solvers-symplectic-euler` của :numref:`sec_mdl-euler-runge-kutta` tìm hàm năng lượng biến dạng này cho Euler symplectic trên bộ dao động: các đường mức của nó là những hình elip nằm sát các đường tròn của năng lượng thực. Hạ gradient cũng có phân tích tương tự khi thay năng lượng bằng hàm mất mát, và số hạng cộng thêm vào hàm mất mát chính là thành phần điều chuẩn gradient ẩn của :citet:`Barrett.Dherin.2021` (bài tập :exref:`ex_mdl-odes-solvers-implicit-gradient-regularization` trong cùng mục). :citet:`Hairer.Lubich.Wanner.2006` trình bày chi tiết lý thuyết này.

<!--en:88e5e63d-->
Phương pháp nhảy cóc cũng là bộ tích phân nằm bên trong thuật toán Hamiltonian Monte Carlo :cite:`Duane.Kennedy.Pendleton.ea.1987,Neal.2011`. Bộ lấy mẫu này đề xuất một bước dịch chuyển xa bằng cách mô phỏng một hạt không ma sát có thế năng bằng đối số logarit mật độ mục tiêu, rồi chấp nhận hay bác bỏ đề xuất theo quy tắc Metropolis (:numref:`sec_mdl-bayes-mcmc`). Bước dịch chuyển xa có tỷ lệ chấp nhận cao vì sai số năng lượng của phương pháp nhảy cóc luôn bị chặn. Hơn nữa, vì mỗi bước nhảy cóc vừa khả nghịch theo thời gian vừa bảo toàn thể tích, quy tắc chấp nhận chỉ cần so sánh hai mức năng lượng mà không cần tính định thức ma trận Jacobi.

<!--en:77bb31eb-->
## Mô hình thời gian liên tục

<!--en:1902d89b-->
### Dòng có định thức chi phí thấp

<!--en:0bb35516-->
Các dòng chuẩn hóa rời rạc áp đặt ràng buộc lên từng tầng sao cho định thức của ma trận Jacobi tính được với chi phí thấp, và :numref:`sec_mdl-continuous-normalizing-flows` đã nhắc tới ràng buộc thông dụng nhất là ma trận Jacobi tam giác mà chưa giải thích làm cách nào một tầng tạo ra cấu trúc đó. Một tầng ghép nối :cite:`dinh2014nice,dinh2017density` giữ nguyên một nửa số tọa độ rồi dịch chuyển và co giãn nửa còn lại bằng các hàm phụ thuộc vào nửa đầu. Ma trận Jacobi của nó có dạng tam giác, còn phép nghịch đảo tầng chỉ cần một phép trừ và một phép chia. Mỗi tầng chỉ biến đổi một nửa trạng thái nên nhiều tầng được xếp chồng lên nhau, và hai nửa hoán đổi vai trò qua từng tầng kế tiếp.

<!--en:dbec08fc-->
Mạng phần dư khả nghịch :cite:`Behrmann.Grathwohl.Chen.ea.2019` lại áp đặt một ràng buộc khác. Mỗi khối phần dư là một bước Euler (:numref:`sec_mdl-neural-odes`), và một nhánh có hằng số Lipschitz nhỏ hơn một sẽ làm bước Euler đó khả nghịch, giống như dòng của một trường Lipschitz (:numref:`subsec_mdl-ode-flow-map`). Ma trận Jacobi giữ nguyên dạng tổng quát, còn logarit định thức của nó được ước lượng bằng chuỗi lũy thừa trong bài tập :exref:`ex_mdl-odes-solvers-residual-logdet` của :numref:`sec_mdl-neural-odes-cnf`. :citet:`Papamakarios.Nalisnick.Rezende.ea.2021` tổng quan các họ mô hình dòng và sự đánh đổi của từng họ.

<!--en:7b17430b-->
### Bộ giải khả nghịch và dòng có điều chuẩn

<!--en:c4a80ee0-->
Phương pháp liên hợp trong :numref:`sec_mdl-adjoint-method` tiết kiệm bộ nhớ nhờ tái tạo các trạng thái chiều xuôi trên đường tích phân ngược, và một dòng co sẽ khuếch đại sai số làm tròn của quá trình tái tạo đó. Quá trình tái tạo còn chịu một nguồn sai số thứ hai không hề cần tới tính co. Một bước lùi của bộ giải tuy gần với phép nghịch đảo của bước tiến nhưng không trùng khít với nghịch đảo đó. Vì thế các trạng thái thu lại trên đường về không phải là những trạng thái đã đi ra ở lượt xuôi, khiến gradient tính được không phải là gradient chính xác của phép tính đã chạy. Bộ giải khả nghịch được thiết kế sao cho mỗi bước đều hoàn tác được chính xác bằng đại số, nhờ đó triệt tiêu nguồn sai số thứ hai này. Tuy nhiên sai số làm tròn vẫn bị khuếch đại, nên với các trường cứng thì lưu điểm kiểm tra vẫn là lựa chọn an toàn hơn; :citet:`Kidger.2022` (chương 5) so sánh kỹ hai cách tiếp cận.

<!--en:6153f544-->
Một dòng được huấn luyện bằng hợp lý cực đại không có lý do tự nhiên nào để dễ tích phân: hàm hợp lý chỉ phụ thuộc vào điểm đích mà mỗi hạt đi tới chứ không phụ thuộc vào lộ trình nó đã đi qua. Vì vậy :citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` phạt thêm động năng $\int\mathbb{E}\|\mathbf f_{\boldsymbol\theta}\|^2\,dt$ trong quá trình huấn luyện. Giữa hai đầu mút cố định, đường thẳng đi với tốc độ không đổi có động năng nhỏ nhất, nên số hạng phạt sẽ nắn thẳng các quỹ đạo, giúp bộ giải đi hết quỹ đạo thẳng chỉ sau vài bước. Khớp dòng cũng theo đuổi cùng mục tiêu đó thông qua các mục tiêu hồi quy thẳng và phép ghép cặp giữa nhiễu với dữ liệu (:numref:`sec_mdl-ot-connection`).

<!--en:b9a0c8c8-->
### Phương trình vi phân tiềm ẩn và có điều khiển

<!--en:2a366507-->
Các mô hình trong chương này ánh xạ một trạng thái ban đầu sang một trạng thái cuối. Thế nhưng chuỗi thời gian thực tế, chẳng hạn hồ sơ bệnh án của bệnh nhân, lại xuất hiện tại những thời điểm không đều nhau, và mô hình phù hợp cần tiếp nhận từng quan sát ngay khi nó tới. Một ODE tiềm ẩn :cite:`Rubanova.Chen.Duvenaud.2019` mới giải quyết được một nửa yêu cầu đó. Nó mã hóa toàn bộ chuỗi quan sát thành một trạng thái ban đầu duy nhất rồi giải mã quỹ đạo tại tập thời điểm bất kỳ, nên một quan sát đến muộn hơn không thể làm thay đổi quỹ đạo đã định.

<!--en:91cbfb6c-->
Phương trình vi phân có điều khiển bằng mạng nơ-ron :cite:`Kidger.Morrill.Foster.ea.2020` cho phép mọi quan sát đều tác động trực tiếp. Nó dẫn động trạng thái bằng chính đường dữ liệu nội suy $\mathbf X_t$, theo phương trình $d\mathbf z=\mathbf f_{\boldsymbol\theta}(\mathbf z)\,d\mathbf X_t$ với $\mathbf f_{\boldsymbol\theta}$ nhận giá trị ma trận. Phương trình này mang hình thức của một SDE với dữ liệu thay chỗ cho quỹ đạo Brown, nhưng vì đường nội suy trơn nên tích phân chỉ là tích phân thông thường. Bước Euler tương ứng, $\mathbf z_{n+1}=\mathbf z_n+\mathbf f_{\boldsymbol\theta}(\mathbf z_n)(\mathbf X_{n+1}-\mathbf X_n)$, chính là một mạng hồi tiếp đọc trực tiếp các số gia của dữ liệu.

<!--en:5a42a7b9-->
### Transformer dưới góc nhìn hệ hạt tương tác

<!--en:80d6cc3a-->
Một mạng phần dư dịch chuyển từng trạng thái đơn lẻ qua các bước Euler (:numref:`sec_mdl-neural-odes`). Ngược lại, một mô hình transformer dịch chuyển đồng thời tất cả các token của chuỗi, trong đó cơ chế chú ý làm cho vận tốc của mỗi token phụ thuộc vào vị trí của các token còn lại. Các token đóng vai trò những hạt tương tác lẫn nhau. :citet:`Geshkovski.Letrouit.Polyanskiy.ea.2023` khảo sát hệ động lực này trong một mô hình lý tưởng hóa, nơi chuẩn hóa theo tầng giữ mọi token nằm trên mặt cầu đơn vị, và chứng minh rằng các token tụ lại thành từng cụm khi chiều sâu tăng lên. Điểm khác biệt duy nhất so với nội dung trong chương là trường vận tốc phụ thuộc vào chính mật độ mà nó vận chuyển, khiến phương trình liên tục không còn tuyến tính theo mật độ nữa.

<!--en:1842496b-->
## Nhiễu

<!--en:30de2a42-->
### Dòng gradient Wasserstein

<!--en:e36d2003-->
Một điểm chuyển động theo dòng gradient sẽ đi xuống dọc theo hàm mất mát của nó (:numref:`sec_mdl-gd-as-solver`). Mật độ của một quá trình khuếch tán cũng tiến hóa tất định theo phương trình Fokker–Planck. Vậy mật độ đó có đang đi xuống theo một phiếm hàm nào hay không? Câu trả lời là có khi trường trôi là một gradient, $\mathbf f=-\nabla V$, và hệ số $g$ là hằng số. Khi ấy mật độ đi xuống theo năng lượng tự do $\mathcal F(p)=\int Vp\,d\mathbf x+\tfrac{g^2}2\int p\log p\,d\mathbf x$. Số hạng thứ nhất là thế năng trung bình, đạt giá trị thấp nhất khi toàn bộ khối lượng tập trung ở đáy của $V$. Số hạng thứ hai là đối số của entropy, đạt giá trị thấp nhất khi khối lượng trải rộng ra. Thành phần trôi phục vụ mục tiêu thứ nhất còn nhiễu phục vụ mục tiêu thứ hai, và hai xu hướng cân bằng nhau tại mật độ dừng tỷ lệ với $e^{-2V/g^2}$.

<!--en:ae635dea-->
Hướng dốc nhất luôn phụ thuộc vào cách đo khoảng cách, và ở đây khoảng cách giữa hai mật độ phải là khoảng cách Wasserstein-2 đo chi phí vận chuyển mật độ này thành mật độ kia. Bước Euler lùi trong :numref:`sec_mdl-gd-as-solver` cho thấy rõ nơi khoảng cách xuất hiện: đối với hàm mất mát lồi, nó cực tiểu hóa $\mathcal L(\mathbf x)+\tfrac1{2\eta}\|\mathbf x-\mathbf x_k\|^2$. Lược đồ JKO :cite:`Jordan.Kinderlehrer.Otto.1998` chính là bước cập nhật này khi thay các điểm bằng các hàm mật độ và thay bình phương khoảng cách bằng chi phí vận chuyển, $p_{k+1}=\arg\min_p\,\mathcal F(p)+\tfrac1{2\eta}W_2^2(p,p_k)$. Khi $\eta\to0$, dãy bước lặp hội tụ về nghiệm của phương trình Fokker–Planck.

<!--en:b007d2c8-->
Động lực học Langevin là trường hợp tiêu biểu cần ghi nhớ. Trường trôi của nó bằng một nửa hàm điểm của phân phối mục tiêu và nhiễu có $g=1$ (:numref:`sec_mdl-langevin-sampling`). Ký hiệu $p_\infty$ cho mật độ mục tiêu để dành $p$ cho mật độ của đám mây hạt. Khi đó $V=-\tfrac12\log p_\infty$, và năng lượng tự do trở thành $\tfrac12D_{\textrm{KL}}(p\,\|\,p_\infty)$. Một đám mây các hạt Langevin thực chất đang chạy hạ gradient trên phân kỳ KL tới phân phối mục tiêu, với khoảng cách được đo bằng chi phí vận chuyển. Đó là lý do vì sao bài toán vận chuyển, từ phương trình liên tục cho đến định lý Benamou–Brenier :cite:`Benamou.Brenier.2000`, liên tục xuất hiện trở lại trong toàn chương.

<!--en:00509409-->
### Nhiễu vật lý và định lý Wong–Zakai

<!--en:ce3236a7-->
:numref:`sec_mdl-ito-integral` định nghĩa tích phân Itô bằng đầu mút trái và lưu ý rằng quy tắc trung điểm, tức cách định nghĩa tích phân Stratonovich, bảo toàn quy tắc dây chuyền thông thường. Vậy cách tích phân nào mô tả đúng một hệ vật lý? Nhiễu trong một hệ vật lý thực không phải là đường đi Brown lý tưởng. Nó có bộ nhớ ngắn cùng quỹ đạo trơn, mà với quỹ đạo trơn thì chỉ có duy nhất một phép tích phân là tích phân thông thường. :citet:`Wong.Zakai.1965` đã chứng minh rằng khi các quỹ đạo trơn như vậy tiến dần về quỹ đạo Brown, nghiệm của các phương trình vi phân thông thường sẽ hội tụ về nghiệm theo nghĩa Stratonovich. Trong không gian một chiều, phương trình $dX=f\,dt+g\,dW$ hiểu theo nghĩa Stratonovich tương đương với phương trình Itô có hệ số trôi $f+\tfrac12g\,\partial_xg$.

<!--en:c76997b9-->
Hai cách hiểu trùng nhau đối với nhiễu cộng tính trong các mô hình khuếch tán. Nhưng với nhiễu nhân tính thì hai cách cho kết quả khác nhau, và định lý trên chỉ rõ nguyên tắc lựa chọn. Một phương trình lý tưởng hóa nhiễu vật lý trơn phải được đọc theo nghĩa Stratonovich. Ngược lại, một mô hình xây dựng trong thời gian rời rạc, nơi hệ số khuếch tán không thể biết trước số gia ngẫu nhiên mà nó nhân vào, phải được đọc theo nghĩa Itô, và mỗi bước cập nhật của hạ gradient ngẫu nhiên thuộc loại thứ hai này.

<!--en:5ec6a72e-->
### Hạ gradient ngẫu nhiên dưới dạng SDE

<!--en:980ad8bf-->
Hạ gradient là phương pháp Euler tiến áp dụng trên dòng gradient (:numref:`sec_mdl-gd-as-solver`). Vậy hạ gradient ngẫu nhiên là phép rời rạc hóa của phương trình liên tục nào? Gradient trên một minibatch bằng gradient toàn phần cộng thêm nhiễu có ma trận hiệp phương sai $\boldsymbol\Sigma$ co lại theo tỷ lệ $1/B$ đối với kích thước batch $B$. :citet:`Li.Tai.E.2017` đề xuất phương trình SDE $d\boldsymbol\theta=-\nabla\mathcal L\,dt+\sqrt{\eta}\,\boldsymbol\Sigma^{1/2}d\mathbf W$. Khi thực hiện một bước Euler–Maruyama độ dài $\eta$, hệ số nhiễu được nhân thêm một thừa số $\sqrt\eta$ nữa, và kết quả thu được khớp đúng với một bước hạ gradient ngẫu nhiên có tốc độ học $\eta$.

<!--en:8af7bb48-->
Như vậy tốc độ học xuất hiện hai lần: vừa là độ dài bước thời gian vừa nằm bên trong biên độ nhiễu. Khi $\boldsymbol\Sigma$ bằng cùng một bội $c\,\mathbf I$ của ma trận đơn vị tại mọi nơi, công thức năng lượng tự do ở trên áp dụng được với $V=\mathcal L$ và $g^2=\eta c$, đóng vai trò trọng số cân bằng giữa entropy và hàm mất mát. Theo nghĩa này, tốc độ học chính là nhiệt độ. Trên hàm mất mát bậc hai, các điểm lặp ổn định vào phân phối Gauss dừng của quá trình OU (:numref:`sec_mdl-ornstein-uhlenbeck`) có phương sai tăng theo tỷ số $\eta/B$. :citet:`Mandt.Hoffman.Blei.2017` khai thác tính chất này để vận hành hạ gradient ngẫu nhiên như một bộ lấy mẫu hậu nghiệm xấp xỉ. Tuy nhiên mô hình đòi hỏi tốc độ học nhỏ và nhiễu gradient gần chuẩn Gauss, mà cả hai giả thiết này đều có thể không thỏa mãn trong thực tế.

<!--en:a5f93a21-->
### SDE nơ-ron

<!--en:e056f93e-->
Phương pháp liên hợp sẽ ra sao khi bản thân mô hình học được là một SDE có cả trường trôi lẫn biên độ nhiễu $g$ đều là hàm học được? Khi đó phương trình liên hợp trở thành một SDE ngược thời gian chạy trên cùng quỹ đạo Brown của lượt đi, quỹ đạo này cần được lưu lại hoặc tái sinh từ hạt giống ngẫu nhiên :cite:`Li.Wong.Chen.ea.2020`. Hàm mất mát cũng thay đổi theo. Đầu ra của mô hình là đại lượng ngẫu nhiên nên không thể đem một điểm cuối đơn lẻ so sánh trực tiếp với một đích cố định. Tín hiệu huấn luyện phải là một phân kỳ giữa phân phối của toàn bộ các quỹ đạo, hoặc một mạng phân biệt dùng để đối chiếu chúng :cite:`Kidger.2022`.

<!--en:b376600f-->
Định lý Girsanov :cite:`Oksendal.2003` cho biểu thức dạng đóng của phân kỳ này đối với hai quá trình có cùng hệ số khuếch tán $g$ và hai trường trôi $\mathbf f$, $\mathbf f'$. Phân kỳ KL giữa hai phân phối trên không gian quỹ đạo bằng phân kỳ KL giữa hai phân phối khởi đầu cộng với $\tfrac12\int\mathbb{E}\|\mathbf f-\mathbf f'\|^2/g^2\,dt$, trong đó kỳ vọng lấy theo các quỹ đạo của quá trình thứ nhất. Điều kiện dùng chung $g$ không thể lược bỏ: hai quá trình có $g$ khác nhau có thể phân biệt được hoàn toàn chỉ từ một quỹ đạo duy nhất thông qua biến thiên bậc hai của nó (:numref:`sec_mdl-quadratic-variation`), nên phân kỳ KL giữa hai luật quỹ đạo bằng vô cùng.

<!--en:68bbb405-->
Phân phối tại thời điểm cuối không thể chênh lệch nhiều hơn phân phối của toàn bộ quỹ đạo, theo bất đẳng thức xử lý dữ liệu trong :numref:`subsec_mdl-f-div-data-processing`. Do đó, khi áp dụng cho trường trôi ngược chính xác và trường trôi ngược học được của mô hình khuếch tán, công thức Girsanov cho ngay cận hợp lý mà bài tập :exref:`ex_mdl-score-matching-diffusion-flow-likelihood-bound` của :numref:`sec_mdl-score-matching-diffusion-flow` đã suy ra mà không cần dùng luật trên không gian quỹ đạo.

<!--en:88b03294-->
## Bộ sinh học được

<!--en:08b536d0-->
Phần lớn nội dung tiếp nối chương này theo hướng mô hình sinh sẽ được trình bày trong :numref:`chap_diffusion`. Các mục tiêu dự đoán, trọng số hàm mất mát và lịch nhiễu nằm ở :numref:`sec_diffusion-design-space`, nơi logarit của tỷ số tín hiệu trên nhiễu, tức $-2\log\bar\sigma_t$ theo ký hiệu của :numref:`sec_mdl-ddim-guidance`, giúp sắp xếp thống nhất các lựa chọn thiết kế :cite:`Kingma.Salimans.Poole.ea.2021`. Kỹ thuật sinh mẫu trong một hoặc vài bước nằm ở :numref:`sec_diffusion-few-step`. Bốn chủ đề dưới đây nằm ngoài phạm vi của cả hai chương.

<!--en:941c0c9a-->
### Khớp hàm điểm lát cắt

<!--en:b796e83f-->
:numref:`sec_mdl-score-matching` đã gác lại phương pháp khớp hàm điểm ẩn vì chi phí tính vết ma trận quá đắt, đồng thời từng nhắc tới một lối thoát mà chưa đi sâu vào: ước lượng Hutchinson chỉ cần một tích vector–Jacobi cho mỗi hướng ngẫu nhiên. Khi huấn luyện bằng ước lượng đó, phương pháp được gọi là khớp hàm điểm lát cắt :cite:`Song.Garg.Shi.ea.2019`. Nó học trực tiếp hàm điểm của chính phân phối dữ liệu mà không cần chọn mức nhiễu. Tuy nhiên mô hình khuếch tán không tận dụng được ưu điểm ấy: quá trình lấy mẫu cần hàm điểm của dữ liệu đã làm nhiễu ở mọi mức độ, mà khớp hàm điểm qua khử nhiễu lại cung cấp tất cả các hàm điểm đó mà không hề cần tính vết, và đó là lý do khử nhiễu trở thành chuẩn mực.

<!--en:dd71487c-->
### Sai số hàm điểm và sai số lấy mẫu

<!--en:c5634f2d-->
Hầu hết các bộ lấy mẫu trong chương đều chạy thử trên hàm điểm chính xác, trong khi hàm điểm đã huấn luyện không bao giờ chính xác tuyệt đối tại bất kỳ đâu. Vậy hàm điểm cần tốt đến mức nào? Chỉ cần tốt theo nghĩa trung bình là đủ. :citet:`Chen.Chewi.Li.ea.2023` chặn khoảng cách biến thiên toàn phần giữa phân phối dữ liệu và đầu ra của SDE ngược rời rạc bằng tổng của ba số hạng mà ta đều đã từng gặp riêng rẽ trong chương. Khoảng cách từ $p_T$ tới phân phối Gauss khởi tạo của bộ lấy mẫu suy giảm theo hàm mũ $e^{-T}$, còn sai số rời rạc hóa tăng theo số chiều và giảm theo kích thước bước; :numref:`sec_mdl-time-reversal` đã đo cả hai nguồn sai số này. Số hạng thứ ba là căn bậc hai sai số bình phương trung bình của hàm điểm dưới phân phối dữ liệu làm nhiễu, tức chính phần dư phía trên ngưỡng sàn mà hàm mất mát khử nhiễu đo lường. Định lý khẳng định không còn yếu tố nào khác tham gia, với giả thiết rất nhẹ: dữ liệu có mômen bậc hai hữu hạn và hàm điểm của các mật độ làm nhiễu thỏa mãn Lipschitz. Phân phối không cần đơn đỉnh, nên trường hợp hai đỉnh từng làm thất bại động lực học Langevin trong :numref:`sec_mdl-langevin-sampling` vẫn được bao phủ hoàn toàn.

<!--en:77190567-->
### Cầu Schrödinger và vận chuyển có điều chuẩn entropy

<!--en:14cbdb7b-->
Vào năm 1931, Schrödinger đã đặt ra một câu hỏi về hệ hạt. Một đám mây khuếch tán tự do được quan sát thấy ở một hình dạng tại thời điểm hiện tại và lại mang một hình dạng khác rất khó xảy ra ở thời điểm sau đó: đâu là cách diễn biến có khả năng cao nhất đã đưa đám mây tới hình dạng ấy? Với một đám mây lớn gồm các hạt độc lập, xác suất quan sát thấy đám mây đi theo một luật quỹ đạo khác giảm theo hàm mũ, với tốc độ quyết định bởi phân kỳ KL từ luật đó tới quá trình khuếch tán tự do. Vì thế câu trả lời chính là luật quỹ đạo gần quá trình khuếch tán tự do nhất theo phân kỳ KL trong số mọi luật có đúng hai phân phối biên đã cho. Quá trình đó được gọi là *cầu Schrödinger*.

<!--en:636411c2-->
Hãy đặt bài toán cầu Schrödinger bên cạnh phép ghép cặp theo minibatch trong :numref:`sec_mdl-ot-connection`. Phép ghép cặp kia là một phép gán tất định trên từng batch và bộ sinh mà nó huấn luyện là một ODE. Ngược lại, cầu Schrödinger ghép hai đầu mút theo kế hoạch vận chuyển tối ưu có điều chuẩn entropy, tính bằng vòng lặp Sinkhorn ở :numref:`subsec_mdl-sinkhorn` :cite:`Cuturi.2013,Peyre.Cuturi.2019`, còn bộ sinh tương ứng là một SDE. Khi cường độ nhiễu của khuếch tán tự do co dần về không, kế hoạch ghép cặp này tiến dần về kế hoạch vận chuyển tối ưu chính xác.

<!--en:309ef511-->
So với mô hình khuếch tán thông thường, cầu Schrödinger là bài toán khó hơn. Mô hình khuếch tán cố định quá trình thuận, chỉ cần học chiều ngược và chỉ tiến gần phân phối tiên nghiệm một cách xấp xỉ. Cầu Schrödinger nối khít hai phân phối bất kỳ cho trước trong thời gian hữu hạn, nên cả hai chiều thuận và nghịch đều phải học. :citet:`DeBortoli.Thornton.Heng.ea.2021` khớp luân phiên quá trình khuếch tán thuận và ngược, trong đó vòng lặp đầu tiên chính là bước huấn luyện một mô hình khuếch tán chuẩn. :citet:`Albergo.Boffi.VandenEijnden.2023` thu được cả hai loại bộ sinh ODE và SDE mà không cần giải bài toán cầu. Chỉ cần lấy mẫu $\mathbf x_0$ và $\mathbf x_1$ từ hai phân phối bất kỳ cùng một nhiễu Gauss độc lập $\mathbf w$: đường nội suy $a_t\mathbf x_0+b_t\mathbf x_1+c_t\mathbf w$ với $c_t$ bằng không ở cả hai đầu mút có các phân phối biên mà cả một ODE lẫn một họ SDE đều có thể sinh ra (bài tập :exref:`ex_mdl-score-matching-diffusion-flow-stochastic-interpolants` của :numref:`sec_mdl-flow-matching-transport`).

<!--en:ea666aec-->
### Ghép cặp thẳng và ghép cặp tối ưu

<!--en:c1e1db73-->
Một phép ghép cặp bất biến qua phép Reflow tạo ra các quỹ đạo thẳng không cắt nhau, nhưng trong không gian từ hai chiều trở lên nó không nhất thiết tối ưu. Ví dụ trong :numref:`sec_mdl-ot-connection` ghép mỗi điểm của đám mây Gauss với ảnh quay một phần tư vòng tròn của chính điểm đó. Các đoạn thẳng nối cặp không bao giờ cắt nhau nhưng có chi phí bằng $4$ trong khi $W_2^2=0$. Thứ mà phép ghép cặp ấy có còn phép ghép cặp tối ưu không có chính là độ xoáy. Trường vận tốc của một dòng tối ưu luôn là gradient của một hàm thế :cite:`Benamou.Brenier.2000`, trong khi trường quay đám mây quanh gốc tọa độ thì không phải là trường gradient.

<!--en:9c6d535b-->
Do đó :citet:`Liu.2022` giới hạn trường vận tốc vào dạng trường gradient $\nabla\phi_t$ và lập luận rằng những phép ghép cặp giữ bất biến qua bước Reflow có ràng buộc này chính là các phép ghép cặp tối ưu. Tuy nhiên khẳng định đó đòi hỏi thêm giả thiết chặt hơn mức đã nêu. :citet:`Hertrich.Chambolle.Delon.2025` chứng minh khẳng định đúng khi đám mây đang vận chuyển phủ kín toàn bộ không gian tại mọi thời điểm, đồng thời đưa ra các phản ví dụ khi đám mây tách thành nhiều mảnh rời nhau. Vì vậy ràng buộc trường gradient vẫn chưa khép lại trọn vẹn câu hỏi mà :numref:`sec_mdl-ot-connection` bỏ ngỏ: làm thế nào tìm được phép ghép cặp tối ưu hoàn toàn chỉ nhờ huấn luyện mạng.

<!--en:77fc72da-->
## Tài liệu chung về động lực học và dòng sinh

<!--en:d87a6a53-->
Một lời lưu ý trước khi mở các tài liệu tham khảo dưới đây: tập bài giảng và khóa học của MIT, tài liệu *Flow Matching Guide* cùng hai bài báo gốc về khớp dòng đều cho thời gian chạy từ nhiễu tại $0$ đến dữ liệu tại $1$, trong khi chương này quy ước chiều ngược lại (:numref:`fig_mdl-dyn-time-conventions`).

<!--en:cd0bff15-->
**Sách và bài giảng**

<!--en:89d51682-->
- [Nonlinear Dynamics and Chaos – Steven Strogatz](https://www.stevenstrogatz.com/books/nonlinear-dynamics-and-chaos-with-applications-to-physics-biology-chemistry-and-engineering): tài liệu nhập môn giàu trực giác hình học về dòng, điểm bất động và tính ổn định, bao quát nền tảng của :numref:`sec_mdl-odes-solvers`.

<!--en:a70411fb-->
- [On Neural Differential Equations – Patrick Kidger (2022)](https://arxiv.org/abs/2202.02435): chuyên khảo dài cỡ một cuốn sách về ODE nơ-ron, phương trình vi phân có điều khiển và ngẫu nhiên, trình bày đầy đủ cơ chế liên hợp của :numref:`sec_mdl-neural-odes-cnf` kèm lời khuyên thực tế khi chọn bộ giải trong :numref:`sec_mdl-euler-runge-kutta`.

<!--en:5157c74d-->
- [Applied Stochastic Differential Equations – Särkkä & Solin](https://users.aalto.fi/~asolin/sde-book/sde-book.pdf): giáo trình định hướng ứng dụng về giải tích Itô, SDE và phương trình Fokker–Planck phục vụ :numref:`sec_mdl-sdes` và :numref:`sec_mdl-fokker-planck-probability-flow`; nhóm tác giả cung cấp miễn phí toàn văn bản PDF.

<!--en:bdd1055b-->
- [Stochastic Differential Equations: An Introduction with Applications – Bernt Øksendal](https://link.springer.com/book/10.1007/978-3-642-14394-6): tài liệu tham khảo chặt chẽ về chuyển động Brown, tích phân Itô và lý thuyết tồn tại nghiệm làm nền tảng cho :numref:`sec_mdl-sdes`.

<!--en:cc2b7925-->
- [Numerical Solution of Stochastic Differential Equations – Kloeden & Platen](https://link.springer.com/book/10.1007/978-3-662-12616-5): tài liệu chuẩn về các lược đồ Euler–Maruyama, Milstein cùng các lược đồ bậc cao và bậc hội tụ mạnh, yếu của chúng cho phần mô phỏng trong :numref:`sec_mdl-sdes`.

<!--en:21d945a4-->
- [An Introduction to Flow Matching and Diffusion Models (MIT 6.S184 lecture notes) – Holderrieth & Erives](https://diffusion.csail.mit.edu/docs/lecture-notes.pdf): tập bài giảng khép kín xây dựng mô hình khuếch tán và khớp dòng từ SDE cùng phương trình liên tục, rất thích hợp để đọc song hành với :numref:`sec_mdl-score-matching-diffusion-flow` và :numref:`sec_mdl-flow-matching-transport`.

<!--en:e59c5bd6-->
**Khóa học và hướng dẫn chuyên đề**

<!--en:296e4fea-->
- [MIT 6.S184: Generative AI with Stochastic Differential Equations](https://diffusion.csail.mit.edu/): bộ bài giảng, slide và bài thực hành xây dựng mô hình khuếch tán từ những nguyên lý đầu tiên theo lộ trình từ :numref:`sec_mdl-fokker-planck-probability-flow` đến :numref:`sec_mdl-flow-matching-transport`; phát hành theo giấy phép mở.

<!--en:d927865f-->
- [Understanding Diffusion Models: A Unified Perspective – Calvin Luo (2022)](https://arxiv.org/abs/2208.11970): suy diễn song song góc nhìn biến phân và góc nhìn dựa trên hàm điểm của mô hình khuếch tán, bổ trợ cho :numref:`sec_mdl-score-matching-diffusion-flow`.

<!--en:594ec7b6-->
- [Flow Matching Guide and Code – Lipman et al. (2024)](https://arxiv.org/abs/2412.06264): tài liệu tham khảo chi tiết về khớp dòng cho :numref:`sec_mdl-flow-matching-transport`, đi kèm thư viện PyTorch [`facebookresearch/flow_matching`](https://github.com/facebookresearch/flow_matching).

<!--en:d63f4e40-->
**Các bài báo nền tảng**

<!--en:c066a683-->
- [Neural Ordinary Differential Equations – Chen et al. (NeurIPS 2018)](https://arxiv.org/abs/1806.07366): tham số hóa động lực của mạng bằng một ODE và huấn luyện bằng phương pháp liên hợp như trong :numref:`sec_mdl-neural-odes-cnf`.

<!--en:813c7ef8-->
- [Generative Modeling by Estimating Gradients of the Data Distribution – Song & Ermon (NeurIPS 2019)](https://arxiv.org/abs/1907.05600): mô hình sinh dựa trên hàm điểm sử dụng khớp hàm điểm qua khử nhiễu và lấy mẫu Langevin tôi luyện cho :numref:`sec_mdl-score-matching-diffusion-flow`.

<!--en:2265ceb8-->
- [Denoising Diffusion Probabilistic Models – Ho, Jain & Abbeel (NeurIPS 2020)](https://arxiv.org/abs/2006.11239): công thức DDPM thời gian rời rạc được :numref:`sec_mdl-score-matching-diffusion-flow` diễn giải như một SDE rời rạc hóa.

<!--en:cdc87fc5-->
- [Score-Based Generative Modeling through SDEs – Song et al. (ICLR 2021)](https://arxiv.org/abs/2011.13456): thống nhất khớp hàm điểm và khuếch tán thành cặp SDE thuận và ngược, đồng thời giới thiệu ODE dòng xác suất của :numref:`sec_mdl-fokker-planck-probability-flow`.

<!--en:30f50e8f-->
- [Denoising Diffusion Implicit Models – Song, Meng & Ermon (ICLR 2021)](https://arxiv.org/abs/2010.02502): bộ lấy mẫu tất định của :numref:`sec_mdl-score-matching-diffusion-flow`, tái sử dụng mạng DDPM đã huấn luyện với ít bước lấy mẫu hơn.

<!--en:4f139db9-->
- [Flow Matching for Generative Modeling – Lipman et al. (ICLR 2023)](https://arxiv.org/abs/2210.02747): huấn luyện không cần mô phỏng các dòng liên tục bằng hồi quy trường vector có điều kiện, tức phương pháp của :numref:`sec_mdl-flow-matching-transport`.

<!--en:b2ee27b6-->
- [Flow Straight and Fast: Rectified Flow – Liu, Gong & Liu (ICLR 2023)](https://arxiv.org/abs/2209.03003): đường nội suy thẳng và kỹ thuật Reflow phục vụ lấy mẫu ít bước cho :numref:`sec_mdl-flow-matching-transport`.

<!--en:959bee44-->
**Bài viết blog và minh họa trực quan**

<!--en:47132f47-->
- [Generative Modeling by Estimating Gradients of the Data Distribution – Yang Song](https://yang-song.net/blog/2021/score/): bài giải thích trực quan kèm hình vẽ của chính tác giả, kết nối khớp hàm điểm, động lực học Langevin và bức tranh SDE của :numref:`sec_mdl-score-matching-diffusion-flow`.

<!--en:15e13d3e-->
- [What are Diffusion Models? – Lilian Weng](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/): bài tổng quan về mô hình khuếch tán từ DDPM tới SDE hàm điểm và dẫn hướng, được cập nhật đến năm 2024 cho :numref:`sec_mdl-score-matching-diffusion-flow`.

<!--en:de445ead-->
- [Perspectives on Diffusion – Sander Dieleman](https://sander.ai/2023/07/20/perspectives.html): chỉ ra cách một mô hình khuếch tán đồng thời là bộ khử nhiễu, bộ ước lượng hàm điểm, bộ giải SDE ngược và một dòng vận chuyển, tương ứng với cuốn từ điển chuyển đổi ở :numref:`sec_mdl-score-velocity-dictionary`.

<!--en:b5b5d4a7-->
- [The Annotated Diffusion Model – Hugging Face](https://huggingface.co/blog/annotated-diffusion): bản lập trình PyTorch giải thích từng dòng mã của DDPM, gắn kết phần toán học ở :numref:`sec_mdl-score-matching-diffusion-flow` với mã nguồn chạy được.

<!--en:48a210aa-->
[Thảo luận](https://d2l.discourse.group/t/36870)
