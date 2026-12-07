<!--en:d448a3cd-->
# Khám phá

<!--en:0fc3f14f-->
Quay lại một nhà hàng quen thuộc đảm bảo cho ta một bữa ăn ngon; thử một quán mới có thể mang lại bữa ăn ngon hơn hoặc tệ hơn, nhưng nếu cứ gắn bó mãi với quán quen thì ta sẽ chẳng bao giờ biết được. Cùng câu hỏi đó xuất hiện bất cứ khi nào ta phải lựa chọn lặp đi lặp lại giữa nhiều phương án mà giá trị của chúng chỉ có thể học được bằng cách trực tiếp chọn chúng: ta nên thử điều mới thường xuyên đến mức nào, và khi nào thì được phép dừng lại?

<!--en:24e1ffeb-->
William Thompson đã đặt ra bài toán này vào năm 1933 trong y học: bệnh nhân tiếp theo nên được điều trị bằng phác đồ nào trong hai phác đồ, dựa trên kết quả đáp ứng của những bệnh nhân trước đó :cite:`Thompson.1933`? Năm 1952, Herbert Robbins phát biểu lại bài toán dưới dạng lấy mẫu lặp lại từ hai tổng thể, mỗi lần tự chọn một tổng thể để rút mẫu :cite:`Robbins.1952`. Không lâu sau, bài toán mang tên *máy kéo hai tay* (two-armed bandit), đặt theo loại máy đánh bạc có một cần gạt ở sòng bạc; khi có nhiều hơn hai lựa chọn, nó trở thành bài toán *máy kéo nhiều tay* (multi-armed bandit). Năm 1985, Tze Leung Lai và Robbins chứng minh rằng chi phí của việc học bắt buộc phải tăng theo tổng số lần thử, nhưng có thể kìm giữ ở mức nhỏ cỡ logarit của số lần thử đó :cite:`Lai.Robbins.1985`.

<!--en:3150b4cd-->
Thuật toán Q-learning trong :numref:`sec_qlearning` đã đối diện với chính câu hỏi này và giải quyết một cách thô sơ. Nó chỉ học được những ô trong bảng mà nó từng thử qua, và để tiếp tục thử cả những lệnh di chuyển bị bảng đánh giá thấp, nó hành động ngẫu nhiên với xác suất $\epsilon$. Quy tắc ấy có một cái giá nhìn thấy rõ: khi bị buộc hành động ngẫu nhiên trung bình một lần trong hai mươi bước, chính sách tối ưu trên mặt hồ trơn chỉ thành công khoảng 54% số lượt thay vì 73%. Liệu đó có phải mức độ thử nghiệm hợp lý hay không? Liệu một quy tắc khác có thể học được nhiều tương đương mà đánh mất ít phần thưởng hơn không?

<!--en:44da0725-->
Câu hỏi này lại tiếp tục đóng vai trò trọng yếu đối với các mô hình ngôn ngữ được huấn luyện cùng một bộ kiểm chứng (verifier). Mô hình lấy mẫu nhiều câu trả lời cho một prompt, bộ chấm điểm đánh giá chúng, rồi mô hình dịch chuyển về phía những câu trả lời đạt điểm cao hơn. Nếu mọi câu trả lời đều nhận điểm số ngang nhau thì chẳng có hướng nào để dịch chuyển, và sự ngẫu nhiên nội tại của chính mô hình là con đường duy nhất giúp nó tìm ra một câu trả lời tốt hơn.

<!--en:46c260f0-->
Trước hết ta nghiên cứu sự đánh đổi này trong bài toán chỉ có một trạng thái duy nhất là máy kéo nhiều tay, nơi chi phí của nó đo được chính xác. Sau đó ta quay lại các quá trình quyết định Markov (MDP), nơi việc thử một cặp trạng thái–hành động chưa từng ghé thăm có thể đòi hỏi cả một chuỗi hành động dài, và khép lại mục bằng tác vụ bộ kiểm chứng của :numref:`sec_mdp`.

<!--en:ea434966-->
## Máy kéo nhiều tay

<!--en:9892452c-->
Máy kéo nhiều tay là một MDP chỉ có một trạng thái duy nhất. Ở mỗi vòng, tác nhân kéo một trong nhiều tay kéo và nhận về một phần thưởng ngẫu nhiên. Không hành động nào của tác nhân làm biến đổi những gì diễn ra ở vòng kế tiếp, và cũng không có phần thưởng nào bị trễ, nên chỉ còn lại duy nhất một câu hỏi: tay kéo nào là tốt nhất? Tác nhân chỉ có thể trả lời bằng cách trực tiếp kéo thử, và mỗi lần kéo phải một tay kém hơn là một cơ hội bị mất không được dành cho tay tốt nhất.

<!--en:1c89abee-->
### Tay kéo và độ tiếc nuối

<!--en:a18a1bb2-->
Ta sử dụng mười tay kéo có phần thưởng Bernoulli: tay $a$ trả về $1$ với xác suất $\mu_a$ và trả về $0$ trong trường hợp còn lại. Tay tốt nhất là tay thứ ba có $\mu^* = \max_a \mu_a = 0.90$; tay tốt thứ nhì có kỳ vọng $0.60$. Tác nhân không biết các giá trị $\mu_a$. Sau $n(a)$ lần kéo tay $a$, nó biết trung bình thực nghiệm $\hat\mu(a)$, tức tỷ lệ những lần kéo tay đó trả về $1$. Một *quy tắc chọn tay* (bandit rule) ánh xạ các số đếm thống kê này sang tay kéo ở vòng kế tiếp. Hàm `bandit_run` chạy một quy tắc trong `num_pulls` vòng, rút mọi số ngẫu nhiên từ bộ sinh `rng`; nó duy trì hai mảng đếm `wins` và `count` cho mọi tay rồi truyền chúng vào quy tắc:

<!--en:33d84b8f-->
Hàm trên ghi lại mức thiếu hụt của mỗi lần kéo thay vì bản thân phần thưởng nhận được. Tỷ lệ thành công cho biết một chính sách tốt đến đâu; nhưng với một thuật toán học, ta muốn biết quá trình học đã tiêu tốn cái giá bao nhiêu. Việc kéo tay $a_u$ ở vòng $u$ làm hụt mất một lượng kỳ vọng $\mu^* - \mu_{a_u}$ so với tay tốt nhất, và *độ tiếc nuối* (regret) sau $t$ lần kéo là tổng cộng dồn của các khoảng thiếu hụt ấy:

<!--en:d67387d9-->
Dạng biểu diễn thứ hai gom các lần kéo theo từng tay: khoảng cách $\Delta_a$ của mỗi tay nhân với số lần $n_t(a)$ mà tay đó được kéo. Độ tiếc nuối chính là phần lợi ích mà tác nhân đánh mất so với một đối thủ đã biết sẵn tay tốt nhất ngay từ đầu. Một quy tắc cứ kéo mãi một tay có kỳ vọng $0.50$ sẽ mất $0.40$ sau mỗi lần kéo, mất $800$ sau $2000$ lần kéo, và độ tiếc nuối của nó tăng tuyến tính theo $t$. Nếu độ tiếc nuối của một quy tắc tăng chậm hơn $t$, quy tắc đó kéo các tay kém ngày một thưa dần và độ tiếc nuối trung bình trên mỗi lần kéo tiến dần về không.

<!--en:534e3c3d-->
### Quy tắc tham lam và epsilon-tham lam

<!--en:a4b29c7a-->
Quy tắc ở :numref:`sec_qlearning` áp dụng nguyên vẹn tại đây. Hàm `d2l.epsilon_greedy(q, epsilon, rng)` nhận một hàng các ước lượng giá trị, ở đây là mười trung bình thực nghiệm. Với xác suất $\epsilon$, nó chọn ngẫu nhiên đều một tay; ngược lại, nó chọn tay có ước lượng lớn nhất và phá thế đồng hạng ngẫu nhiên. Một tay chưa từng được kéo có trung bình thực nghiệm bằng $0$. Khi $\epsilon = 0$, quy tắc trở thành *tham lam* (greedy). Giá trị $\epsilon$ cố định tiếp tục khám phá mãi mãi với cùng tần suất, trong khi quy tắc *giảm dần* (annealed) hạ thấp $\epsilon$ theo thời gian. Ta dùng $\epsilon_t = \min(1, 20/t)$ ở vòng $t$, nghĩa là kéo hoàn toàn ngẫu nhiên trong hai mươi vòng đầu rồi thưa dần về sau. Lịch giảm này chỉ phụ thuộc vào chỉ số vòng chứ không phụ thuộc vào bất cứ thông tin gì mà tác nhân đã học được.

<!--en:d8c8135c-->
Mỗi quy tắc trên biến một hàng ước lượng giá trị thành một phân phối xác suất trên các hành động, như :numref:`fig_rl_exploration` minh họa cho một hàng gồm bốn giá trị hành động ứng với bốn hướng di chuyển trên mặt hồ. Quy tắc tham lam dồn toàn bộ xác suất vào ước lượng lớn nhất, còn $\epsilon$-tham lam trải đều tỷ phần $\epsilon$ lên tất cả các hành động. Quy tắc thứ ba, *khám phá Boltzmann* (Boltzmann exploration), đặt xác suất của mỗi hành động tỷ lệ thuận với $\exp(\hat Q(s, a)/\beta)$. Đây chính là hàm softmax ở :numref:`sec_softmax` với nhiệt độ $\beta$: $\beta$ lớn tiến về phân phối đều, còn giá trị nhỏ tiến về quy tắc tham lam. Khác với $\epsilon$-tham lam, quy tắc này thử một hành động gần tốt nhất thường xuyên hơn so với một hành động rõ ràng tệ hại.

<!--en:5d84e9ee-->
![Ba quy tắc khám phá áp dụng lên một hàng giá trị hành động $\hat Q(s, \cdot) = (0.20, 0.90, 0.55, 0.10)$ cho bốn nước đi trên mặt hồ. Quy tắc tham lam dồn toàn bộ xác suất vào giá trị lớn nhất. Quy tắc $\epsilon$-tham lam với $\epsilon = 0.3$ chia cho mỗi hành động $0.075$ và dồn phần còn lại vào giá trị lớn nhất. Hàm softmax với nhiệt độ $0.3$ xếp hạng xác suất các hành động theo đúng thứ tự giá trị của chúng.](../img/mdl-rl-exploration.svg)

<!--en:19abab2e-->
Hàm `eps_rule` biến một lịch $t \mapsto \epsilon_t$ thành một quy tắc chọn tay áp dụng `d2l.epsilon_greedy` lên các trung bình thực nghiệm. Hàm `regret_runs` chạy một quy tắc qua hai mươi lượt độc lập và trả về các đường cong độ tiếc nuối; mỗi lượt gieo bộ sinh số ngẫu nhiên riêng từ mã luồng và chỉ số lượt chạy để các quy tắc khác nhau nhận các lượt chạy độc lập. Hàm `report` in ra trung vị cùng hai tứ phân vị của độ tiếc nuối cuối kỳ qua các lượt chạy. Ta báo cáo trung vị bởi chỉ vài lượt cá biệt cũng đủ làm lệch giá trị trung bình:

<!--en:7645e53f-->
Quy tắc tham lam cho kết quả tệ nhất, và nguyên nhân có thể tính ra chính xác. Mọi trung bình thực nghiệm đều khởi đầu bằng $0$, nên lần kéo đầu tiên rơi vào một tay ngẫu nhiên. Nếu lần kéo đó trả về $0$, trung bình của tay ấy vẫn bằng $0$ và cả mười tay tiếp tục đồng hạng. Nhưng chỉ cần nó trả về $1$, trung bình của tay đó lập tức trở nên dương và giữ giá trị dương mãi mãi: một lần thắng duy nhất giữ cho tỷ lệ thắng luôn lớn hơn không trong khi mọi tay còn lại vẫn mang giá trị $0$. Do đó, quy tắc tham lam kéo ngẫu nhiên các tay cho tới khi có một tay trả thưởng lần đầu tiên, rồi từ đó về sau không bao giờ kéo bất kỳ tay nào khác nữa. Trong mỗi lần kéo ngẫu nhiên ấy, tay $a$ được chọn với xác suất $1/10$ và trả về $1$ với xác suất $\mu_a$, nên xác suất để thuật toán chốt cứng vào tay $a$ là $\mu_a / \sum_b \mu_b$. Tay tốt nhất chỉ thắng cuộc xổ số này với xác suất $0.90/4.87$, tức chỉ khoảng một trên năm lượt chạy. Một lượt chạy chốt nhầm vào tay $a$ sẽ chịu thiệt $\Delta_a$ ở hầu như mọi lần kéo, tổng cộng khoảng $2000\,\Delta_a$, nên độ tiếc nuối kỳ vọng bằng

<!--en:e0386834-->
Mỗi lượt chạy đơn lẻ chịu mất một trong các mức $2000\,\Delta_a$, trải từ $0$ (khoảng một trên năm lượt) tới $1300$; mức trung vị quanh $800$ thuộc về những lượt chạy bị khóa vào một tay có kỳ vọng $0.50$.

<!--en:5f9e3b6d-->
Quy tắc cố định $\epsilon = 0.1$ tìm ra tay tốt nhất ở hầu hết mọi lượt chạy nhưng không bao giờ chịu ngừng khám phá. Mỗi lần kéo ngẫu nhiên thua kém tay tốt nhất một lượng bằng khoảng cách trung bình $0.90 - 0.487 = 0.41$, trong đó $0.487$ là trung bình cộng của mười giá trị $\mu_a$. Chỉ riêng hoạt động khám phá đã tiêu tốn $0.1 \times 0.41 \approx 0.04$ mỗi lần kéo, chiếm khoảng $83$ trong tổng độ tiếc nuối trung vị $106$, và khoản chi phí này không hề co lại: độ tiếc nuối của $\epsilon$ cố định tăng tuyến tính theo $t$.

<!--en:bd4bcfd1-->
Quy tắc giảm dần thực hiện khoảng $112$ lần kéo ngẫu nhiên trong $2000$ vòng: hai mươi lần ở đầu và khoảng $20 \ln(2000/20) \approx 92$ lần về sau. Với chi phí $0.41$ mỗi lần, chúng tiêu tốn $46$, khớp đúng với độ tiếc nuối trung vị $46$. Gần như toàn bộ độ tiếc nuối của quy tắc này chỉ chi cho việc khám phá, còn các lần kéo tham lam xen giữa đều đi vào đúng tay tốt nhất. Vì tổng số lần kéo ngẫu nhiên tính tới vòng $t$ tăng cỡ $20 \ln t$ nên độ tiếc nuối cũng tăng theo tốc độ đó: chọn $\epsilon_t$ tỷ lệ với $1/t$ mang lại độ tiếc nuối tăng theo hàm logarit. Tuy nhiên, hằng số nhân đóng vai trò quyết định. Nếu hằng số quá nhỏ, quy tắc sẽ ngừng khám phá trước khi kịp phân biệt tay tốt nhất với tay tốt thứ nhì. Phân tích của :citet:`Auer.CesaBianchi.Fischer.2002` đảm bảo độ tiếc nuối logarit trên mọi bài toán $m$ tay kéo có khoảng cách nhỏ nhất $\Delta_{\min}$ khi chọn $\epsilon_t = \min(1, c\,m/(\Delta_{\min}^2 t))$ với bất kỳ $c > 5$. Đối với bộ tay kéo của ta có $\Delta_{\min} = 0.30$, hệ số lý thuyết đó lớn gấp gần ba mươi lần mức $20/t$. Hằng số của ta được chọn riêng cho bộ tay kéo này và không nằm trong vùng được định lý bảo chứng.

<!--en:ab4824c9-->
## Nguyên lý lạc quan và lấy mẫu hậu nghiệm

<!--en:c7b5c804-->
Các quy tắc $\epsilon$-tham lam khám phá một cách mù quáng. Một lượt kéo ngẫu nhiên có khả năng rơi vào tay tệ nhất ngang bằng với tay tốt thứ nhì, và một tay đã kéo cả trăm lần cũng có xác suất bị thử lại ngang với một tay mới chỉ kéo hai lần. Một quy tắc tốt hơn sẽ hướng sự khám phá vào những tay có kỳ vọng còn bất định và vẫn có cơ hội là tay tốt nhất, bởi chỉ những lần kéo ấy mới có thể làm thay đổi quyết định.

<!--en:d18f73a0-->
### Cận trên khoảng tin cậy

<!--en:cd9d65c3-->
Một cách hiện thực hóa ý tưởng này là nguyên lý lạc quan: hãy đối xử với mỗi tay như thể nó tốt tới mức tối đa mà dữ liệu hiện có vẫn còn cho phép. Một tay chưa từng thử có thể mang giá trị cao tùy ý, nên nó sẽ được thử. Một tay đã kéo nhiều lần sẽ có ước lượng chuẩn xác và chỉ được kéo tiếp nếu bản thân ước lượng đó thực sự cao. Quy tắc *cận trên khoảng tin cậy* (upper confidence bound – UCB) cộng thêm vào mỗi trung bình thực nghiệm một lượng thưởng đo mức độ bất định của nó, rồi kéo tay có tổng lớn nhất :cite:`Auer.CesaBianchi.Fischer.2002`:

<!--en:fa4ee9b1-->
Lượng thưởng này co nhỏ theo $1/\sqrt{n(a)}$ – đúng tốc độ thu hẹp sai số của trung bình cộng trên $n(a)$ phần thưởng – và tăng chậm theo $t$ chừng nào tay $a$ không được kéo, nhờ vậy không có tay nào bị bỏ rơi vĩnh viễn. Một tay được kéo hoặc vì trung bình của nó cao, hoặc vì trung bình của nó còn bất định. Mọi tay đều được kéo một lần trước khi quy tắc bắt đầu vận hành, do lượng thưởng chưa xác định tại $n(a) = 0$. :numref:`fig_rl_ucb` minh họa lượng thưởng và các chỉ số của một lượt chạy.

<!--en:73edbb30-->
![Lạc quan trước sự bất định với $\kappa = 0.5$. (a) Lượng thưởng $\kappa\sqrt{\log t/n(a)}$ thu hẹp theo số lần kéo $n(a)$ của tay và tăng chậm theo thời gian $t$. (b) Một lượt chạy quy tắc UCB trên mười tay sau 2000 lần kéo: mỗi cột là ước lượng $\hat\mu(a)$ của tay kèm phần lượng thưởng chồng lên đỉnh, được ghi nhãn bằng số lần kéo của tay đó, còn các vạch đen là kỳ vọng thực. Gần như toàn bộ số lần kéo đều dồn vào tay tốt nhất có chỉ số cao nhất; các tay ít được thử giữ chỉ số nằm sát ngay dưới mức đó nên từng tay vẫn sẽ được thử lại khi $\log t$ lớn dần.](../img/mdl-rl-ucb.svg)

<!--en:355b5341-->
Độ lớn của lượng thưởng xuất phát từ bất đẳng thức Hoeffding :cite:`Hoeffding.1963`: trung bình $\hat\mu_n$ của $n$ phần thưởng độc lập nằm trong $[0, 1]$ vượt quá kỳ vọng thực $\mu$ nhiều hơn $h$ với xác suất tối đa $e^{-2 n h^2}$, và tương tự cho chiều hụt xuống dưới. Chọn $h = \kappa \sqrt{\log t / n}$, xác suất để kỳ vọng thực nằm cao hơn chỉ số UCB bị chặn trên bởi $t^{-2\kappa^2}$ ứng với số lần kéo cố định $n$. Chọn $\kappa$ lớn hơn giúp những lần ước lượng hụt như vậy hiếm gặp hơn nhưng lại tiêu tốn nhiều lượt kéo hơn vào các tay tồi. Với $\kappa = \sqrt{2}$, quy tắc trở thành thuật toán UCB1 của :citet:`Auer.CesaBianchi.Fischer.2002` có độ tiếc nuối tăng theo hàm logarit của $t$ trên mọi bài toán máy kéo nhiều tay có phần thưởng trong $[0, 1]$; tính chất tương tự cũng đúng với mọi $\kappa > 1$ :cite:`Bubeck.CesaBianchi.2012`, và bài tập :exref:`ex_qlearning-ucb-logarithmic-regret` sẽ chứng minh cận này.

<!--en:23ea66f3-->
### Lấy mẫu Thompson

<!--en:81ec2e95-->
Quy tắc năm 1933 của Thompson thay lượng thưởng bằng một phân phối niềm tin. Với mỗi tay, thuật toán lưu giữ một phân phối hậu nghiệm cho kỳ vọng của tay đó, rút một mẫu từ từng phân phối hậu nghiệm rồi kéo tay có giá trị mẫu rút ra lớn nhất. Đối với phần thưởng trong $\{0, 1\}$ và tiên nghiệm đều trên $[0, 1]$, phân phối hậu nghiệm sau $w$ lần thắng trong $n$ lần kéo là phân phối Beta $\mathrm{Beta}(1 + w, 1 + n - w)$. Một tay thắng $3$ trong $4$ lần kéo có hậu nghiệm $\mathrm{Beta}(4, 2)$ với kỳ vọng $2/3$ nhưng độ trải còn rộng. Một tay chưa thử có hậu nghiệm đều $\mathrm{Beta}(1, 1)$, và mẫu rút từ nó vượt qua mẫu rút từ $\mathrm{Beta}(4, 2)$ với xác suất $1/3$. :numref:`fig_rl_thompson` minh họa một vòng như vậy, trong đó tay chưa thử thậm chí còn vượt qua cả một tay đã thắng tới $18$ trên $20$ lần kéo. Khi số lần kéo tích lũy nhiều lên, các phân phối hậu nghiệm thu hẹp dần và mỗi tay được kéo theo đúng xác suất hậu nghiệm mà nó là tay tốt nhất. Lấy mẫu Thompson cũng đạt độ tiếc nuối logarit :cite:`Agrawal.Goyal.2012` mà không cần chọn bất kỳ hằng số điều chỉnh nào.

<!--en:2d6e704e-->
![Một vòng lấy mẫu Thompson với ba tay kéo: một tay chưa thử, một tay thắng $3$ trong $4$ lần kéo và một tay thắng $18$ trong $20$ lần. Các đường cong là phân phối hậu nghiệm Beta cho kỳ vọng của từng tay, càng hẹp khi tay đó càng được kéo nhiều lần. Quy tắc rút một giá trị từ mỗi hậu nghiệm (các hình tam giác) và kéo tay có giá trị rút lớn nhất – trong vòng này chính là tay chưa từng thử.](../img/mdl-rl-thompson.svg)

<!--en:2b5ebcf5-->
### So sánh UCB và lấy mẫu Thompson

<!--en:5a0fa5ad-->
Hàm `ucb(kappa)` trả về quy tắc UCB có hệ số $\kappa$, còn `thompson` rút mẫu từ các phân phối hậu nghiệm Beta. Ta chạy UCB với $\kappa = 0.5$ (một giá trị chọn phù hợp cho bộ tay kéo này mà ta sẽ phân tích ngay bên dưới) cùng thuật toán lấy mẫu Thompson, sau đó vẽ đồ thị cả năm quy tắc. Hàm `d2l.plot_curves` vẽ đường trung vị qua các lượt chạy kèm dải giữa hai tứ phân vị tại 100 mốc lượt kéo cách đều trên các trục logarit:

<!--en:aedd031f-->
Cả hai quy tắc đều kết thúc với độ tiếc nuối trung vị khoảng $30$ đến $40$, chỉ bằng chừng một phần ba so với $\epsilon$ cố định và thấp hơn cả quy tắc giảm dần. Kết quả của hai phương pháp nằm rất sát nhau: chênh lệch giữa chúng còn nhỏ hơn độ phân tán giữa các lượt chạy. Trên hệ trục logarit, độ tiếc nuối tăng tuyến tính biểu diễn thành một đường thẳng có hệ số góc bằng một. Quy tắc tham lam và $\epsilon$ cố định tiệm cận độ dốc đó, trong khi UCB, lấy mẫu Thompson và quy tắc giảm dần đều uốn cong thoải xuống khỏi đường thẳng ấy. Khoảng thời gian $2000$ lần kéo chưa đủ để chứng minh tốc độ tiệm cận, nhưng độ uốn cong đó chính là hình dáng đặc trưng của tốc độ tăng logarit.

<!--en:f974cbf7-->
### Hệ số của UCB

<!--en:a3216fb1-->
Giá trị $\kappa = 0.5$ nằm thấp hơn miền $\kappa > 1$ mà lý thuyết bảo chứng. Hệ số này ảnh hưởng lớn tới mức nào? Ô mã dưới đây chạy bốn mươi lượt cho từng hệ số trong ba hệ số và in ra trung vị cùng hai cực trị của độ tiếc nuối:

<!--en:3a813b45-->
Tại mốc $2000$ lần kéo, hệ số này định đoạt hoàn toàn kết quả. UCB1 ($\kappa = \sqrt{2}$) kết thúc gần mức $200$, gấp năm đến sáu lần độ tiếc nuối của $\kappa = 0.5$. Với $\kappa = 0.15$, trung vị đạt mức thấp nhất (chỉ khoảng mười), nhưng giá trị cực đại lại rất lớn. Với lượng thưởng nhỏ như vậy, một lượt chạy mà tay tốt nhất chẳng may gặp vài lần thua liên tiếp lúc khởi đầu có thể bị kẹt lại ở một tay kém hơn và cứ thế mất $0.3$ trở lên sau mỗi lần kéo. Hiện tượng này xảy ra ở khoảng một trên mười lượt chạy; trung vị che khuất những lượt thất bại đó, nhưng trung bình cộng thì không.

<!--en:be9bba45-->
Người ta có thể kỳ vọng hệ số $\kappa$ của lý thuyết sẽ giành phần thắng một khi tầm thời gian đủ dài. Thế nhưng trên bộ tay kéo này điều đó không xảy ra: trong các lượt chạy dài từ $10^5$ lần kéo trở lên (được tái hiện ở bài tập :exref:`ex_exploration-long-horizons`), $\kappa = \sqrt{2}$ vẫn chịu độ tiếc nuối gấp sáu đến tám lần so với $\kappa = 0.5$, và cả hai cùng tăng theo $\log t$. Chính độ lớn của lượng thưởng giải thích tỷ số này. UCB tiếp tục kéo một tay kém $a$ cho tới khi lượng thưởng $\kappa\sqrt{\log t / n(a)}$ co xuống ngang khoảng $\Delta_a$, tức sau khoảng $\kappa^2 \log t / \Delta_a^2$ lần kéo; do đó ở các lượt chạy dài, tỷ số giữa hai độ tiếc nuối tiến về $(\sqrt{2}/0.5)^2 = 8$. Điều mà lý thuyết bảo chứng thực chất nằm ở khía cạnh khác: $\kappa = \sqrt{2}$ đạt độ tiếc nuối logarit trên *mọi* bài toán máy kéo nhiều tay có phần thưởng trong $[0, 1]$, còn $\kappa = 0.5$ không có bảo chứng toàn cục như vậy. Bất đẳng thức Hoeffding phải bao quát cả trường hợp xấu nhất là một tay có phương sai $1/4$. Trong bài toán của ta, tay tốt nhất chỉ có phương sai $0.9 \times 0.1 = 0.09$, nên trung bình thực nghiệm của nó chính xác hơn mức bất đẳng thức giả định và một lượng thưởng nhỏ hơn đã đủ dùng. Lấy mẫu Thompson sánh ngang với quy tắc UCB đã tinh chỉnh mà không cần tinh chỉnh hằng số nào.

<!--en:9c8a0c7f-->
### Cận dưới của độ tiếc nuối

<!--en:869a08a0-->
Độ tiếc nuối có thể giảm thấp tới mức nào? Lai và Robbins đã chứng minh rằng bất kỳ quy tắc nào hoạt động tốt trên mọi bài toán trong một họ máy kéo nhiều tay đều bắt buộc, trong $t$ lần kéo, phải kéo mỗi tay kém $a$ ít nhất xấp xỉ $\ln t / D(\mu_a \,\|\, \mu^*)$ lần :cite:`Lai.Robbins.1985`. Ở đây

<!--en:51e34157-->
là entropy tương đối giữa hai phân phối Bernoulli có kỳ vọng $p$ và $q$. Đại lượng này nhỏ khi hai kỳ vọng nằm gần nhau, nghĩa là một tay tốt gần bằng tay tốt nhất sẽ rất khó phân biệt và buộc phải được kéo thử nhiều lần hơn. Với tay có kỳ vọng $0.60$, ta có $D(0.60 \,\|\, 0.90) = 0.31$, nên tính tới vòng $2000$ nó phải được kéo ít nhất khoảng $\ln 2000 / 0.31 \approx 24$ lần. Kết hợp với :eqref:`eq_regret`, độ tiếc nuối của mọi quy tắc nhất quán như vậy phải tăng ít nhất cỡ $\ln t$. Cả UCB lẫn lấy mẫu Thompson đều tăng đúng theo tốc độ này, nên trong dài hạn không quy tắc nào vượt qua chúng quá một thừa số hằng số; ngược lại, $\epsilon$ cố định có độ tiếc nuối tăng tuyến tính nên không đạt tới tốc độ tối ưu ấy.

<!--en:f0d81958-->
## Khám phá trong các MDP

<!--en:a0a27bdb-->
Trong bài toán máy kéo nhiều tay, mọi tay đều có thể được kéo ngay ở mọi vòng. Ngược lại, trong một MDP, một cặp trạng thái–hành động chỉ có thể được thử khi tác nhân đang đứng tại trạng thái đó, mà để đi tới trạng thái ấy có thể cần một chuỗi hành động cụ thể. Các hành động ngẫu nhiên tạo ra một chuỗi cố định với xác suất suy giảm theo cấp số nhân của độ dài chuỗi: chỉ với hai hành động, một chuỗi cụ thể dài $k$ bước chỉ xuất hiện với xác suất $2^{-k}$.

<!--en:149c9ac2-->
### Chuỗi các trạng thái

<!--en:e0b943ec-->
Một mô hình chuỗi thẳng thể hiện chính xác khó khăn này. Chuỗi gồm $N$ trạng thái nối tiếp nhau và bắt đầu tại trạng thái $0$. Hành động $1$ tiến thêm một trạng thái, hành động $0$ quay thẳng về vạch xuất phát, còn việc bước vào trạng thái cuối cùng mang lại phần thưởng bằng $1$ và kết thúc lượt chơi (mỗi lượt bị cắt ngang sau tối đa $2N$ bước). Để thành công, tác nhân buộc phải chọn hành động $1$ trong $N - 1$ bước liên tiếp, bởi chỉ một lần chọn hành động $0$ duy nhất cũng đẩy nó quay lại điểm xuất phát (:numref:`fig_rl_chain`).

<!--en:a95581ab-->
![Chuỗi gồm $N$ trạng thái. Hành động $1$ (màu xanh dương) tiến lên một trạng thái, hành động $0$ (màu cam) quay về trạng thái $0$ từ bất kỳ đâu, và phần thưởng duy nhất bằng $1$ đạt được khi đi vào trạng thái cuối cùng làm kết thúc lượt.](../img/mdl-rl-chain.svg)

<!--en:7114e044-->
Hàm `chain` xây dựng MDP này dưới dạng một `d2l.TabularMDP(P, r, gamma)` gồm các mảng của :numref:`sec_mdp`: `P[s, a]` là phân phối trạng thái kế tiếp và `r[s, a]` là phần thưởng kỳ vọng. Hàm `success_random` tính xác suất chính xác để các hành động ngẫu nhiên đều chạm tới đích trong phạm vi `horizon` bước. Nó lấy trung bình hạt nhân chuyển tiếp trên hai hành động theo $P_\pi(s' \mid s) = \frac12 \sum_a P(s' \mid s, a)$, rồi lan truyền phân phối trạng thái xuất phát từ trạng thái $0$ qua $P_\pi$ từng bước một. Vì trạng thái cuối cùng có tính hấp thụ nên xác suất tại đó sau `horizon` bước chính là xác suất đã tới đích:

<!--en:646f3dcb-->
Hàm `d2l.q_learning(seed, Q, visits, env, num_episodes, gamma, alpha, epsilon)` ở :numref:`sec_qlearning` cập nhật bảng `Q` tại chỗ từ các chuyển tiếp thu thập bằng hành động $\epsilon$-tham lam, đếm số lần ghé thăm trong `visits` và trả về lợi tức của từng lượt. Nó chỉ tương tác với môi trường thông qua `env.reset` và `env.step`, và lớp `ModelEnv` cung cấp hai phương thức đó cho `TabularMDP`: `reset` đặt tác nhân về trạng thái $0$, còn `step` rút mẫu trạng thái kế tiếp từ `P[s, a]`, báo kết thúc khi vào trạng thái kết thúc và báo cắt ngang sau `max_steps` bước.

<!--en:bfe6f10d-->
Thuật toán học ở đây chính là Q-learning của :numref:`sec_qlearning` chỉ với một thay đổi duy nhất: mọi phần tử của bảng đều khởi đầu bằng $1$ (một cận trên của mọi lợi tức khả dĩ), và tác nhân hành động hoàn toàn tham lam với $\epsilon = 0$. Đây là kỹ thuật *khởi tạo lạc quan* (optimistic initialization), đưa ý tưởng đằng sau UCB áp dụng vào bảng giá trị: một cặp chưa từng thử trông hấp dẫn ngang mức tối đa có thể. Để đối chiếu, ô mã in ra số lượt kỳ vọng cho tới khi hành động ngẫu nhiên thành công lần đầu tiên, bằng nghịch đảo xác suất tính từ `success_random`. Thuật toán Q-learning xuất phát từ bảng toàn số không hành xử giống hệt bước đi ngẫu nhiên này cho tới lần thành công đầu tiên bất kể chọn $\epsilon$ bằng bao nhiêu, bởi mọi hàng đều đồng hạng và được phá đồng hạng ngẫu nhiên (bài tập :exref:`ex_qlearning-exploration-schedule`):

<!--en:3e88f275-->
Hành động ngẫu nhiên cần số lượt tăng gấp khoảng hai lần cho mỗi trạng thái cộng thêm vào chuỗi: $23$ lượt tại $N = 8$, khoảng $3{,}400$ lượt tại $N = 16$ và khoảng $46{,}000$ lượt tại $N = 20$. Ngược lại, tác nhân khởi tạo lạc quan chỉ cần vỏn vẹn vài lượt – khoảng tám lượt tại $N = 20$, một con số chỉ tăng xấp xỉ tỷ lệ bậc nhất với $N$. Sự lạc quan phát huy tác dụng bởi mỗi cặp đã thử đều lập tức bị đánh dấu là đã thử. Chỉ sau một lần thử vào một cặp không trả thưởng, giá trị của ô đó dịch chuyển về phía mục tiêu $r + \gamma \max_{a'} Q(s', a')$ tối đa chỉ bằng $\gamma < 1$, nên tụt xuống thấp hơn mọi ô chưa thử vốn vẫn mang giá trị $1$. Nhờ vậy, quy tắc tham lam luôn ưu tiên cặp chưa được thử và dẫn dắt tác nhân rà quét qua chuỗi một cách có hệ thống thay vì trông chờ may rủi. Số lượt cần thiết chỉ tăng đa thức theo $N$ thay vì tăng theo hàm mũ.

<!--en:80cb99f6-->
### Phần thưởng cộng thêm dựa trên số lượt đếm

<!--en:24add65a-->
Khởi tạo lạc quan khám phá một cặp cho tới khi lần thử đầu tiên kéo thấp giá trị của nó xuống. Trong một MDP ngẫu nhiên, một lần thử duy nhất chưa nói lên được nhiều điều và mỗi cặp cần được ghé thăm lặp lại nhiều lần trước khi biết rõ giá trị thực. *Phần thưởng cộng thêm dựa trên số lượt đếm* (count-based bonuses) chuyển quy tắc UCB sang các MDP. Chúng cộng thêm vào phần thưởng của mỗi cặp một lượng thưởng co nhỏ cỡ $1/\sqrt{n(s, a)}$ theo số lần ghé thăm, rồi để các phép cập nhật lùi giá trị truyền lượng thưởng đó ngược về những trạng thái dẫn tới đó, giúp tác nhân chủ động lên kế hoạch tìm đường đi tới những cặp mà nó còn ít hiểu biết. Phương pháp ước lượng khoảng dựa trên mô hình thực hiện điều này cùng một mô hình môi trường học được :cite:`Strehl.Littman.2008`, và thuật toán Q-learning đi kèm lượng thưởng như vậy đạt độ tiếc nuối chỉ tăng cỡ căn bậc hai của tổng số bước (sai khác các thừa số đa thức theo kích thước MDP) :cite:`Jin.AllenZhu.Bubeck.ea.2018`. Khi thay bảng tra bằng mạng nơ-ron, hiếm có trạng thái nào được ghé thăm lặp lại đúng hai lần, nên các tác nhân thực tế thay bộ đếm bằng một thước đo mức độ mới lạ học được, chẳng hạn sai số dự đoán của một mạng được huấn luyện để khớp một hàm ngẫu nhiên cố định của trạng thái :cite:`Burda.Edwards.Storkey.ea.2019`.

<!--en:8a841493-->
### Độ bao phủ trên mặt hồ đóng băng

<!--en:cc862339-->
Liệu bài toán mặt hồ có cần tới những kỹ thuật tinh vi này không? Trong :numref:`sec_qlearning`, Q-learning trên mặt hồ êm (nơi mọi nước đi đều di chuyển đúng hướng được ra lệnh) sử dụng cỡ bước $\alpha = 0.9$ trong $512$ lượt và bảng tham lam thu được đã giải xong mặt hồ. Ta lặp lại thí nghiệm đó trong $256$ lượt dưới ba lịch khám phá: tham lam $\epsilon = 0$; luôn ngẫu nhiên $\epsilon = 1$; và lịch mặc định của `q_learning` là `d2l.linear_schedule(1.0, 0.05, 128)` hạ $\epsilon$ tuyến tính từ $1$ xuống $0.05$ trong nửa đầu quá trình huấn luyện. Trong mỗi lần chạy trên tổng số hai mươi lần chạy, sau từng lượt chơi, ô mã ghi lại tỷ lệ trong tổng số $44$ cặp đã được thử ít nhất một lần ($11$ ô có thể xuất phát nhân với bốn hành động mỗi ô). Đồng thời nó cũng ghi lại tỷ lệ các lượt huấn luyện chạm tới đích và kiểm tra xem chính sách tham lam của bảng cuối cùng có tới đích hay không (được hàm `d2l.evaluate` ở :numref:`sec_valueiter` kiểm tra chỉ bằng một lượt trên mặt hồ tất định này):

<!--en:5db5942b-->
Trên mặt hồ êm, chỉ riêng cơ chế phá đồng hạng ngẫu nhiên đã đủ khiến quy tắc tham lam tự khám phá: nó thử khoảng chín phần mười số cặp, và bảng tham lam cuối kỳ giải được mặt hồ ở hầu hết mọi lần chạy, ngang ngửa bảng của hai lịch còn lại. Với $\epsilon = 1$, tác nhân thử sạch mọi cặp nhưng hầu như không về được đích trong các lượt huấn luyện. Học ra một bảng giá trị tốt và thu thập phần thưởng ngay trong lúc học là hai mục tiêu khác nhau, và tham số $\epsilon$ đánh đổi mục tiêu này lấy mục tiêu kia. Yếu tố kìm hãm cả ba lịch chính là lần thành công đầu tiên. Cho tới thời điểm đó, mọi phần tử trong bảng đều bằng không và mọi lịch đều hành động ngẫu nhiên như nhau, nên ứng với cùng một hạt giống ngẫu nhiên thì lần thành công đầu tiên xuất hiện ở cùng một lượt dưới cả ba lịch. Ô đích chỉ cách điểm xuất phát sáu nước đi nên bước đi ngẫu nhiên dễ dàng tìm thấy nó chỉ trong vài chục lượt. Mặt hồ này quá nhỏ để bộc lộ độ khó của bài toán chuỗi trạng thái. Ngược lại, trên mặt băng trơn ở phần mở đầu của mục này, một lần ghé thăm duy nhất vào một cặp chẳng cho biết được bao nhiêu thông tin và việc chỉ thử qua mỗi cặp một lần là hoàn toàn chưa đủ (bài tập :exref:`ex_qlearning-exploration-schedule`).

<!--en:d23d09a6-->
## Khám phá trên tác vụ bộ kiểm chứng

<!--en:3ef78366-->
Tác vụ bộ kiểm chứng ở :numref:`sec_mdp` gồm bốn prompt số học $x$, chín câu trả lời ứng viên $y$ dùng chung cho cả bốn prompt, và một bộ kiểm chứng trả về $r(x, y) = 1$ nếu $y$ là đáp án đúng của prompt đó và $0$ trong trường hợp ngược lại. Chính sách tham chiếu $\pi_{\textrm{ref}}$ (một hàm softmax trên một hàng độ ưu tiên cho mỗi prompt) trải đều xác suất lên tám ứng viên thông thường, và hầu như không phân bổ xác suất cho ứng viên thứ chín – một câu trả lời nước đôi liệt kê mọi đáp án nên không bao giờ được bộ kiểm chứng đối sánh chính xác chấp nhận. Hai prompt $2+2$ và $3 \times 4$ có đáp án nằm trong tập ứng viên; còn với $8 \times 8$ và $9 \times 9$ thì không có ứng viên nào khớp. Tính trung bình trên cả bốn prompt, một câu trả lời rút mẫu ngẫu nhiên chỉ đúng với xác suất $0.062$.

<!--en:de6710df-->
Ở mỗi vòng, một prompt xuất hiện, một câu trả lời được chấm điểm và lượt tương tác kết thúc ngay. Prompt đóng vai trò ngữ cảnh mà tác nhân quan sát được nhưng không thể tác động làm thay đổi, còn câu trả lời chính là tay kéo. Một bài toán máy kéo nhiều tay có tay tốt nhất phụ thuộc vào ngữ cảnh quan sát được gọi là *máy kéo theo ngữ cảnh* (contextual bandit): tác nhân đối diện với một máy kéo riêng cho từng prompt và, khi dùng chung một mô hình, có thể chia sẻ tri thức học được qua các prompt khác nhau.

<!--en:af335427-->
Một mô hình ngôn ngữ khám phá tác vụ kiểu này theo cách khác hẳn các quy tắc ở trên. Một phương pháp huấn luyện phổ biến (đã xây dựng trong :numref:`sec_baselines`) rút mẫu một nhóm gồm $K$ câu trả lời cho cùng một prompt từ chính sách hiện tại, chấm điểm chúng, rồi tăng xác suất cho những câu trả lời đạt điểm cao hơn trung bình nhóm đồng thời giảm xác suất những câu thấp hơn trung bình nhóm. Một nhóm mà mọi câu trả lời đều đạt điểm y hệt nhau sẽ không có phần tử nào cao hơn hay thấp hơn trung bình nên không tạo ra bất kỳ cập nhật nào. Nếu chính sách trả lời đúng một prompt với xác suất $p = \pi(\textrm{correct} \mid x)$, một nhóm gồm $K$ câu trả lời độc lập sẽ đồng nhất điểm số với xác suất

<!--en:d2ae0d50-->
tức xác suất cả $K$ câu cùng sai cộng với xác suất tất cả các câu cùng đúng. Ô mã dưới đây lấy mẫu $1{,}000$ nhóm cho mỗi prompt và đối chiếu tỷ lệ nhóm đồng nhất thực nghiệm với công thức trên. Phép đo được thực hiện tại chính sách tham chiếu và tại một chính sách gần như đã giải xong hai prompt có đáp án (được dựng thủ công bằng cách cộng thêm $5$ vào độ ưu tiên của mỗi đáp án đúng chứ không phải chính sách qua huấn luyện). Mảng `R[x, y]` lưu điểm số của bộ kiểm chứng cho từng cặp:

<!--en:eb69ac0a-->
Các tỷ lệ lấy mẫu khớp chặt chẽ với công thức lý thuyết. Một nửa tổng số nhóm luôn đồng nhất ở mọi giá trị $K$: trên hai prompt không có ứng viên đúng, mọi câu trả lời đều thất bại và dù có lấy mẫu bao nhiêu lần cũng không thể tìm ra một đáp án mà bản thân chính sách không có khả năng sinh ra. Trên hai prompt có đáp án, chính sách tham chiếu trả lời đúng với xác suất $p \approx 0.125$, nên nhóm càng lớn càng dễ thu được điểm số pha trộn: khoảng $78\%$ số nhóm cỡ hai bị đồng nhất, giảm xuống còn một phần ba với nhóm cỡ tám và gần như bằng không với nhóm cỡ $32$. Một khi prompt đã gần như được giải xong, các nhóm lại trở nên đồng nhất một lần nữa (chiếm khoảng hai phần ba ở $K = 8$), lúc này là bởi hầu như mọi câu trả lời đều đúng, khiến tốc độ học trên prompt đó chậm lại.

<!--en:44ba2cbb-->
Thuật toán học chỉ khám phá thông qua chính thao tác lấy mẫu của nó. Xác suất để một nhóm chứa ít nhất một câu trả lời đúng, $1 - (1 - p)^K$, chính là điểm số *pass@$K$* thường dùng để đánh giá các mô hình sinh mã và suy luận :cite:`Chen.Tworek.Jun.ea.2021`. Trên một prompt mà chính sách thường xuyên làm sai, đại lượng này gần như trùng với xác suất để một nhóm mang lại tín hiệu học tập khác không. Việc lấy mẫu ở nhiệt độ cao hơn giúp dàn trải xác suất ra nhiều câu trả lời hơn và tạo nhiều nhóm pha trộn hơn trên những prompt mà chính sách đã gần giải được, đổi lại phải chịu nhiều câu trả lời sai hơn. Tuy nhiên, tăng nhiệt độ cũng hoàn toàn bất lực ở nơi không tồn tại ứng viên đúng nào.

<!--en:4b9e6986-->
Mọi quy tắc trong mục này đều học xem hành động nào tốt bằng cách trực tiếp thử chúng, và cái giá của việc thử là những lần kéo phải tay kém, những lượt đi dạo ngẫu nhiên hay những nhóm mẫu không dạy thêm được điều gì. Trên chuỗi trạng thái, một cặp chưa thử rất khó tiếp cận; còn trên tác vụ bộ kiểm chứng, một đáp án đúng mà chính sách không bao giờ phát sinh sẽ chẳng bao giờ được tìm thấy. Một chuyên gia làm mẫu sẵn các hành động tốt sẽ giúp tác nhân tránh khỏi toàn bộ gánh nặng mò mẫm ấy, và :numref:`sec_imitation` sẽ học trực tiếp từ những dữ liệu minh họa như vậy.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:b8ed2967-->
Một tác nhân tự học từ hành động của chính mình buộc phải thử cả những hành động trông có vẻ kém hơn để kiểm chứng giá trị thực của chúng, và độ tiếc nuối đo lường chi phí của quá trình ấy so với một tác nhân đã biết sẵn hành động tốt nhất ngay từ đầu. Trên bài toán máy kéo mười tay, quy tắc tham lam chốt cứng vào tay đầu tiên trả thưởng, còn $\epsilon$ cố định chịu mất một lượng không đổi trên mỗi lần kéo mãi mãi. Lịch $\epsilon$ suy giảm cỡ $1/t$, UCB và lấy mẫu Thompson giữ cho độ tiếc nuối chỉ tăng theo logarit của số lần kéo – tốc độ tối ưu tuyệt đối theo định lý của Lai và Robbins. Hệ số của UCB quyết định độ tiếc nuối trên từng bài toán cụ thể: hệ số theo lý thuyết an toàn cho mọi máy kéo nhưng lại chậm hơn trên bài toán đang xét. Trong một MDP, hành động ngẫu nhiên tìm ra một chuỗi hành động bắt buộc với xác suất suy giảm theo cấp số nhân của độ dài chuỗi, trong khi các giá trị khởi tạo lạc quan thúc đẩy tác nhân chủ động tìm tới những cặp chưa thử. Khi một bộ kiểm chứng chấm điểm từng nhóm câu trả lời lấy mẫu, những nhóm có điểm số bằng nhau không mang lại tín hiệu học tập nào, và bản thân phép lấy mẫu của chính sách là cơ chế khám phá duy nhất của nó.

<!--en:2294243a-->
## Bài tập

<!--en:0256cad4-->
1. [code] **Lịch khám phá.** ●● Trên một bảng giá trị khởi tạo toàn số không, `epsilon_greedy` phá mọi thế đồng hạng hoàn toàn ngẫu nhiên theo phân phối đều, và mọi phần thưởng của FrozenLake đều không âm.
    1. Hãy chứng minh rằng mọi phần tử trong bảng đều giữ nguyên giá trị đúng bằng không cho tới lượt thành công đầu tiên, và trước thời điểm đó mọi giá trị $\epsilon$ đều tạo ra hành vi y hệt nhau. Nhận xét này có ý nghĩa gì đối với việc dùng chỉ số lượt đạt thành công đầu tiên làm tiêu chí chọn $\epsilon$?
    1. Ngay sau lần thành công đầu tiên, những phần tử nào mang giá trị dương? Hãy chứng minh rằng một phần tử một khi đã dương sẽ luôn giữ giá trị dương, và quy tắc tham lam ($\epsilon = 0$) không bao giờ thử lại các phần tử bằng không nằm trên một hàng đã chứa phần tử dương. Thí nghiệm độ bao phủ trong mục này cho thấy quy tắc tham lam vẫn thử khoảng chín phần mười số cặp trên mặt hồ êm và học được cách về đích tại đó. Hãy dự đoán xem liệu nó có học được một chính sách tốt trên mặt băng trơn hay không.
    1. Đối số tùy chọn `epsilon` của `q_learning` nhận một hàm ánh xạ từ chỉ số lượt sang tốc độ khám phá, chẳng hạn các hàm trả về từ `linear_schedule`. Trên mặt hồ trơn với $4000$ lượt như ở :numref:`sec_qlearning`, hãy chạy năm hạt giống cho từng cấu hình giữ cố định $\epsilon$ ở $0$, $0.1$, $0.5$ và $1$, cùng với lịch `linear_schedule(1.0, 0.05, num_episodes // 2)` mà `q_learning` sử dụng trong :numref:`sec_qlearning`. Với mỗi cấu hình, hãy báo cáo lợi tức huấn luyện trung bình, tỷ lệ thành công của chính sách tham lam cuối kỳ qua `d2l.evaluate` trên $1000$ lượt, tỷ lệ các cặp đã được thử và $\max_s |\max_a \hat{Q}(s, a) - V^*(s)|$. Dự đoán của bạn có chính xác không?
    1. Hãy xếp hạng các cấu hình theo lợi tức trong lúc huấn luyện và theo tỷ lệ thành công của chính sách tham lam cuối kỳ. Hai bảng xếp hạng bất đồng ở đâu, và điều gì giải thích sự khác biệt đó?
   :exlabel:`ex_qlearning-exploration-schedule`

<!--en:673c4d4b-->
1. **Độ tiếc nuối logarit của UCB.** ●● Với $\kappa = \sqrt{2}$, quy tắc trong :eqref:`eq_ucb` chính là thuật toán UCB1 của :citet:`Auer.CesaBianchi.Fischer.2002`, trong đó Định lý 1 chặn độ tiếc nuối kỳ vọng sau $t$ lần kéo trên các tay có phần thưởng thuộc $[0, 1]$ bởi
   $$\sum_{a:\, \Delta_a > 0} \frac{8 \ln t}{\Delta_a} + \Big(1 + \frac{\pi^2}{3}\Big) \sum_a \Delta_a, \qquad \Delta_a = \mu^* - \mu_a.$$
   Hãy chứng minh cận trên. Công cụ sử dụng là bất đẳng thức Hoeffding: trung bình $\hat{\mu}_n$ của $n$ phần thưởng độc lập trong $[0, 1]$ có kỳ vọng $\mu$ thỏa mãn
   $$P(\hat{\mu}_n \geq \mu + h) \leq e^{-2 n h^2},$$
   và tương tự cho đuôi bên dưới.
    1. Cố định một tay dưới tối ưu $a$ và đặt $n_0 = \lceil 8 \ln t / \Delta_a^2 \rceil$. Hãy chứng minh rằng nếu tay $a$ được kéo tại bước $u \leq t$ khi đã có $n(a) \geq n_0$, thì hoặc chỉ số của tay tốt nhất nằm thấp hơn hay bằng $\mu^*$, hoặc trung bình thực nghiệm của tay $a$ vượt quá $\mu_a$ nhiều hơn lượng thưởng của chính nó.
    1. Với số lần kéo cố định của cả hai tay, hãy chặn xác suất xảy ra mỗi biến cố trong hai biến cố trên tại bước $u$ bởi $u^{-4}$. Áp dụng cận hợp trên các giá trị số lần kéo rồi lấy tổng theo $u$ để chứng minh $\mathbb{E}[n(a)] \leq n_0 + \pi^2/3$ sau $t$ lần kéo.
    1. Kết hợp câu (b) với phép phân rã độ tiếc nuối trong :eqref:`eq_regret` để thu được định lý. Hãy tính giá trị của cận này cho `arms` tại $t = 2000$ và so sánh với độ tiếc nuối trung vị gần mức $200$ mà phép quét hệ số của mục này đã in ra cho $\kappa = \sqrt{2}$. Bước đánh giá nào trong phép chứng minh làm nới lỏng cận nhiều nhất?
    1. Hãy lặp lại lập luận trên cho hệ số tổng quát $\kappa$. Với những giá trị $\kappa$ nào thì tổng lấy theo các bước ở câu (b) vẫn hội tụ, và câu trả lời đó nói lên điều gì về lựa chọn $\kappa = 0.5$ của mục này? (Cận hợp lấy trên mọi số đếm vốn khá lỏng; kỹ thuật tách lớp của :cite:`Bubeck.CesaBianchi.2012` mở rộng được tới mọi $\kappa > 1$.)
   :exlabel:`ex_qlearning-ucb-logarithmic-regret`

<!--en:dd8fd72b-->
1. **Phân phối hậu nghiệm của Thompson.** ● Lấy mẫu Thompson rút kỳ vọng của mỗi tay từ phân phối $\mathrm{Beta}(1 + w, 1 + n - w)$ sau $w$ lần thắng trên $n$ lần kéo.
    1. Hãy chứng minh rằng đây đúng là phân phối hậu nghiệm của kỳ vọng Bernoulli dưới tiên nghiệm đều trên $[0, 1]$.
    1. Giả sử tay A thắng $3$ trong $4$ lần kéo còn tay B chưa từng được thử. Hãy chứng minh rằng lấy mẫu Thompson sẽ kéo tay B với xác suất $1/3$. Tổng quát hơn, khi đối đầu với một tay chưa thử, hãy chứng minh xác suất thuật toán kéo tay chưa thử bằng một trừ đi kỳ vọng hậu nghiệm của tay kia.
    1. Hãy chứng minh rằng khi biết dữ liệu đã quan sát, lấy mẫu Thompson kéo mỗi tay theo đúng xác suất hậu nghiệm để tay đó có kỳ vọng lớn nhất.
    1. [code] Hãy thay tiên nghiệm đều lần lượt bằng $\mathrm{Beta}(1, 9)$ (kỳ vọng sẵn rằng các tay đều kém) và bằng $\mathrm{Beta}(9, 1)$ (kỳ vọng sẵn rằng các tay đều tốt). Độ tiếc nuối trung vị sau $2000$ lần kéo thay đổi như thế nào? Tiên nghiệm nào trong hai tiên nghiệm trên hành xử giống khởi tạo lạc quan, và vì sao?
   :exlabel:`ex_exploration-thompson-posterior`

<!--en:ddd2933e-->
1. [code] **Tầm thời gian dài.** ●● Hàm `bandit_run` hiện chỉ chạy từng lượt một.
    1. Hãy viết một phiên bản chạy đồng thời nhiều lượt cùng lúc: lưu `wins` và `count` dưới dạng các mảng có kích thước (runs, arms) và chọn tay cho toàn bộ các lượt chạy trong một bước vector hóa cho UCB và cho lấy mẫu Thompson. Hãy kiểm tra rằng các giá trị trung vị tại $2000$ lần kéo khớp với kết quả trong mục này trong phạm vi độ phân tán giữa các lượt chạy.
    1. Hãy chạy $200$ lượt cho UCB với $\kappa \in \{0.15, 0.3, 0.5, \sqrt{2}\}$ và cho lấy mẫu Thompson lên tới $10^5$ lần kéo, rồi vẽ đồ thị độ tiếc nuối trung vị trên các trục logarit. Liệu $\kappa = \sqrt{2}$ có đuổi kịp $\kappa = 0.5$ không?
    1. Riêng với $\kappa = 0.15$, hãy vẽ cả độ tiếc nuối trung bình bên cạnh đường trung vị. Vì sao hai đường tăng theo tốc độ khác nhau, và đại lượng nào mô tả đúng rủi ro đối với một người dùng chỉ chạy quy tắc đúng một lần?
   :exlabel:`ex_exploration-long-horizons`

<!--en:cba4edf5-->
1. [extended] **Khám phá sâu.** ●● Xét bài toán chuỗi trạng thái trong mục này: các trạng thái $0, \ldots, N-1$, xuất phát tại trạng thái $0$, hành động $0$ quay về trạng thái $0$, hành động $1$ tiến lên một trạng thái, chạm tới trạng thái $N-1$ nhận phần thưởng $1$ và kết thúc, đồng thời mỗi lượt bị cắt ngang sau $2N$ bước.
    1. Hãy chứng minh rằng chính sách ngẫu nhiên đều chỉ thành công trong một lượt với xác suất tối đa $2N \cdot 2^{-(N-1)}$, kéo theo số lượt kỳ vọng cho tới lần thành công đầu tiên ít nhất bằng $2^{N-2}/N$, và hãy so sánh cận này với các giá trị chính xác mà ô mã bài toán chuỗi đã in ra. Theo câu (a) của bài tập :exref:`ex_qlearning-exploration-schedule`, Q-learning $\epsilon$-tham lam xuất phát từ bảng toàn số không hành động ngẫu nhiên đều cho tới lần thành công đầu tiên, nên cận dưới này áp dụng cho nó bất kể giá trị $\epsilon$.
    1. Hãy lần theo từng lượt đầu tiên của tác nhân tham lam khởi tạo lạc quan trên chuỗi có $N = 4$: mỗi lượt làm giảm giá trị những ô nào trong bảng? Hãy dùng quy luật đó để lập luận rằng số lượt mà tác nhân này cần chỉ tăng tối đa theo đa thức của $N$.
    1. Hãy đưa cả hai thuật toán học sang môi trường `gym.make('FrozenLake-v1', map_name='8x8', is_slippery=True)` (cắt ngang ở $100$ bước). Hãy so sánh tác nhân tham lam khởi tạo lạc quan với tác nhân khởi tạo bằng không dùng lịch `linear_schedule(1.0, 0.05, num_episodes // 2)` tại mốc $4000$ và $20000$ lượt, mỗi cấu hình chạy năm hạt giống. Hãy báo cáo tỷ lệ thành công của chính sách tham lam qua `d2l.evaluate`, tổng số bước tương tác môi trường đã dùng, kèm mốc tham chiếu là tỷ lệ thành công của chính sách tối ưu tính bằng lặp giá trị. Liệu sự lạc quan có giữ được ưu thế trên bản đồ ngẫu nhiên hay không, và cái giá phải trả là gì?

   Bài tập mở rộng này tốn khoảng vài phút chạy trên CPU.
   :exlabel:`ex_exploration-deep-exploration`

<!--en:86533589-->
1. **Những nhóm mẫu không dạy được gì.** ● Trên một prompt mà chính sách trả lời đúng với xác suất $p$, một nhóm gồm $K$ câu trả lời độc lập có điểm số đồng nhất với xác suất $(1 - p)^K + p^K$.
    1. Cố định $K \geq 2$, giá trị $p$ nào làm cho xác suất thu được nhóm pha trộn đạt cực đại, và xác suất cực đại đó bằng bao nhiêu?
    1. Khi $p$ nhỏ, hãy chứng minh rằng kích thước nhóm $K$ nhỏ nhất để một nhóm có điểm pha trộn với xác suất ít nhất $1/2$ là xấp xỉ $\ln 2 / p$. Hãy tính giá trị này cho chính sách tham chiếu của tác vụ bộ kiểm chứng ($p \approx 0.125$) và cho $p = 0.01$.
    1. Giả sử các prompt trong tập huấn luyện có xác suất thành công $p$ phân bố đều trên $[0, 1]$. Tỷ lệ bao nhiêu phần các nhóm kích thước $K = 8$ sẽ bị đồng nhất, và những prompt nào sinh ra chúng?
    1. Trên hai prompt không có ứng viên đúng của `VerifierTask`, mọi nhóm đều đồng nhất với mọi $K$ và mọi nhiệt độ lấy mẫu. Hãy nêu hai thay đổi (đối với tác vụ hoặc đối với thuật toán học) giúp mô hình học được trên những prompt này, đồng thời chỉ rõ mỗi thay đổi cần thêm thông tin gì mà riêng bộ kiểm chứng không cung cấp.
   :exlabel:`ex_exploration-identical-groups`

<!--en:ed056592-->
[Thảo luận](https://d2l.discourse.group/t/36871)

<!--en:fa846604-->
Máy kéo nhiều tay và khám phá<br>**độ tiếc nuối tích lũy · tham lam và epsilon-tham lam · UCB và nguyên lý lạc quan · lấy mẫu Thompson · cận dưới Lai–Robbins · khám phá sâu trong MDP · pass@K**

<!--en:38345d19-->
::: {.slide title="Thuế khám phá: các bước đi ngẫu nhiên đánh mất 19 điểm phần trăm"}

<!--en:b0445376-->
[Động lực và mô hình tư duy]{.kicker}

<!--en:6e9852ad-->
- **Chi phí khám phá mù quáng trên FrozenLake:** Ép chính sách tối ưu $\pi^*$ hành động ngẫu nhiên với xác suất $\epsilon = 0.05$ kéo tỷ lệ thành công trong 100 bước sụt từ **$73.0\%$ xuống $53.7\%$**.

<!--en:7543c642-->
- **Khám phá mù quáng so với có định hướng:** Quy tắc $\epsilon$-tham lam lãng phí số lần thử vào những hành động đã biết chắc là thảm họa ngang bằng với những phương án đầy triển vọng.

<!--en:e87c7a20-->
- **Khám phá trong hậu huấn luyện LLM:** Khi cả $K$ câu trả lời lấy mẫu cho một prompt đều nhận cùng điểm số từ bộ kiểm chứng, lượng cập nhật tương đối theo nhóm bị triệt tiêu hoàn toàn.

<!--en:0b47547c-->
::: {.slide title="Máy kéo nhiều tay và độ tiếc nuối tích lũy"}

<!--en:9db6bd9d-->
[Cô lập bài toán khám phá trong một trạng thái đơn lẻ]{.kicker}

<!--en:81dd77af-->
- **Bài kiểm chuẩn 10 tay kéo:** Tay tốt nhất $\mu^* = \mu_3 = 0.90$ và khoảng cách nhỏ nhất $\Delta_{\min} = 0.90 - 0.60 = 0.30$ (tay 7).

<!--en:f7cbfcc9-->
- **Độ tiếc nuối tuyến tính so với dưới tuyến tính:** Kéo mãi một tay $0.50$ làm mất $\Delta_a = 0.40$ mỗi vòng; để đạt độ tiếc nuối dưới tuyến tính ($\textrm{Regret}(t)/t \to 0$), tác nhân phải kéo các tay dưới tối ưu ngày một hiếm dần.

<!--en:75fb1ffc-->
::: {.slide title="Khung mô phỏng máy kéo nhiều tay"}

<!--en:d3104e8d-->
[Theo dõi số lần thắng, số lượt kéo và mức thiếu hụt thực nghiệm]{.kicker}

<!--en:89d1cf2a-->
Hàm `bandit_run` duy trì các bộ đếm `wins` và `count` cho từng tay (nhờ đó trung bình thực nghiệm là $\hat{\mu}(a) = \textrm{wins}[a]/\textrm{count}[a]$) đồng thời cộng dồn mức thiếu hụt kỳ vọng $\mu^* - \mu_{a_t}$ ở mỗi vòng:

<!--en:10daa253-->
Ghi lại khoảng cách kỳ vọng `arms.max() - arms[a]` thay vì phần thưởng nhị phân có nhiễu giúp khử phương sai tung đồng xu khỏi thước đo đánh giá mà vẫn giữ cho thuật toán học hoàn toàn không nhìn thấy `arms`.

<!--en:b36372b6-->
::: {.slide title="Lựa chọn tham lam, epsilon-tham lam và Boltzmann"}

<!--en:d6146688-->
[Chuyển ước lượng giá trị thành xác suất chọn hành động]{.kicker}

<!--en:66c3a2f0-->
Cho một hàng giá trị ước lượng $\hat{Q}(s, \cdot) = (0.20, 0.90, 0.55, 0.10)$, ba quy tắc kinh nghiệm phân bổ xác suất khám phá theo ba cách khác nhau:

<!--en:4b88bd16-->
- **Tham lam ($\epsilon = 0$):** Dồn $100\%$ khối lượng xác suất vào tay có trung bình thực nghiệm lớn nhất hiện tại $\mathrm{argmax}_a \hat{\mu}(a)$.

<!--en:ced89ed4-->
- **$\epsilon$-tham lam:** Dành riêng xác suất $\epsilon/m$ ($0.3/4 = 0.075$) cho mọi hành động bất kể hành động đó từng thể hiện tệ đến đâu.

<!--en:5adafb8a-->
- **Boltzmann (softmax) $\propto \exp(\hat{Q}/\beta)$:** Xếp hạng trơn các hành động theo giá trị ước lượng, thử các hành động gần tối ưu thường xuyên hơn các hành động quá tệ.

<!--en:d4237843-->
::: {.slide title="Vì sao tham lam thuần túy bị khóa cứng vào tay trả thưởng đầu tiên"}

<!--en:7053aee4-->
[Chế độ lỗi khi không khám phá]{.kicker}

<!--en:073d6e4e-->
- **Xổ số lần thắng đầu tiên:** Xuất phát từ $\hat{\mu}_0(a) = 0$, ngay khi một tay $a$ bất kỳ trả về $1$, trung bình thực nghiệm $\hat{\mu}(a) > 0$ của nó sẽ vượt trên mọi tay chưa thử ($0$) mãi mãi.

<!--en:9d8e4c4f-->
- **Tỷ lệ trúng xổ số:** Tay tốt nhất $\mu_3 = 0.90$ chỉ thắng lượt rút đầu này trong $0.90 / 4.87 \approx 18.5\%$ số lần chạy.

<!--en:20e1e6e4-->
::: {.slide title="Độ tiếc nuối của epsilon-tham lam cố định so với giảm dần"}

<!--en:82da6b08-->
[Thuế tuyến tính so với suy giảm logarit]{.kicker}

<!--en:2293d588-->
So sánh tham lam thuần túy, hằng số $\epsilon = 0.1$ và lịch giảm điều hòa $\epsilon_t = \min(1, 20/(t+1))$ qua 20 lần chạy dài $2{,}000$ lượt kéo phơi bày cái giá của khám phá vô hướng:

<!--en:a4a5e0df-->
- **Hằng số $\epsilon = 0.1$ chịu thuế tuyến tính:** Mỗi lượt kéo ngẫu nhiên mất trung bình $0.90 - 0.487 = 0.413$, tốn $0.1 \times 0.413 \approx 0.041$ mỗi vòng ($\approx 83$ trên tổng độ tiếc nuối trung vị $106$) kéo dài mãi mãi.

<!--en:aeb130de-->
- **Lịch điều hòa $\epsilon_t = 20/t$ đạt độ tiếc nuối $O(\ln t)$:** Chỉ thực hiện tổng cộng $20 + 20\ln(2000/20) \approx 112$ lần kéo ngẫu nhiên (chi phí khám phá $\approx 46$, độ tiếc nuối trung vị $46$), nhưng hằng số $20$ phải được tinh chỉnh theo $\Delta_{\min}^{-2}$.

<!--en:29d94d1d-->
::: {.slide title="Lạc quan trước sự bất định: cận trên khoảng tin cậy"}

<!--en:6749b4d5-->
[Định hướng khám phá bằng lượng thưởng Hoeffding]{.kicker}

<!--en:78ffe537-->
Thay vì khám phá mù quáng, **cận trên khoảng tin cậy** (UCB) cộng một lượng thưởng bất định vào mỗi trung bình thực nghiệm và chọn tất định tay có chỉ số lạc quan cao nhất (Auer và cộng sự, 2002):

<!--en:332329d4-->
- **Nền tảng bất đẳng thức tập trung Hoeffding:** Với $n$ phần thưởng độc lập trong $[0, 1]$, $\Pr(\mu_a > \hat{\mu}_n(a) + h) \leq e^{-2nh^2}$; đặt $h = \kappa\sqrt{\log t / n(a)}$ chặn xác suất ước lượng thấp hơn thực tế của tay $a$ bởi $t^{-2\kappa^2}$.

<!--en:cb544925-->
- **Hai lý do khiến một tay được kéo:** Hoặc trung bình thực nghiệm $\hat{\mu}(a)$ của nó lớn (khai thác), hoặc số lần kéo $n(a)$ của nó còn nhỏ so với $\log t$ (khám phá có định hướng).

<!--en:23eda293-->
::: {.slide title="Trực quan hóa chỉ số UCB và phân bổ số lần kéo"}

<!--en:5a3f919e-->
[Cách sự lạc quan loại bỏ các tay kéo tồi]{.kicker}

<!--en:6bdd8e5c-->
Sau khi kéo mỗi tay một lần để khởi tạo $n(a) \geq 1$, UCB dồn gần như toàn bộ số lần kéo vào tay tối ưu đồng thời giữ chỉ số của các tay dưới tối ưu nằm ngay sát dưới $\mu^*$:

<!--en:8acdfd00-->
- **Thanh bất định thu hẹp dần:** Ở phần (a), lượng thưởng $\kappa\sqrt{\log t / n(a)}$ giảm theo $n(a)^{-1/2}$ khi được kéo và chỉ nhích lên rất chậm theo $\sqrt{\log t}$ trong lúc nằm nghỉ.

<!--en:f157df7e-->
- **Các chỉ số tự cân bằng:** Ở phần (b), sau $2{,}000$ lần kéo với $\kappa = 0.5$, tay 3 ($\mu^* = 0.90$) nhận tới $1{,}951$ lần kéo, trong khi các tay tồi dừng hẳn ngay khi cận trên khoảng tin cậy của chúng tụt xuống dưới $0.90$.

<!--en:173d6491-->
::: {.slide title="Lấy mẫu hậu nghiệm (lấy mẫu Thompson)"}

<!--en:6be462a9-->
[Đối sánh xác suất Bayes]{.kicker}

<!--en:67f72f52-->
- **Cập nhật liên hợp Beta–Bernoulli:** Tiên nghiệm đều $\mathrm{Beta}(1, 1)$ sau khi cập nhật $w_a$ lần thắng và $n_a - w_a$ lần thua cho phân phối hậu nghiệm $\mathrm{Beta}(1 + w_a, 1 + n_a - w_a)$.

<!--en:5e8d521d-->
- **Đối sánh xác suất không cần tinh chỉnh:** Rút một mẫu $\tilde{\mu}_a$ cho mỗi tay rồi kéo $\mathrm{argmax}_a \tilde{\mu}_a$, khớp tự động với xác suất hậu nghiệm để mỗi tay là tay tối ưu.

<!--en:fa54714e-->
::: {.slide title="So sánh cả năm quy tắc chọn tay trên hệ trục log–log" layout="tight"}

<!--en:c9aa3a51-->
[Đường cong độ tiếc nuối thực nghiệm]{.kicker}

<!--en:c7c2f414-->
Vẽ độ tiếc nuối tích lũy trên hai trục logarit tách bạch rõ các quy tắc tiếc nuối tuyến tính (độ dốc bằng $1$) khỏi các quy tắc tiếc nuối logarit (uốn thoải dần):

<!--en:8f7e7f8c-->
- **Cải thiện gấp ba lần:** UCB ($\kappa = 0.5$) và lấy mẫu Thompson kết thúc với độ tiếc nuối trung vị $30$–$38$, chỉ bằng khoảng một phần ba mức cố định $\epsilon = 0.1$ ($106$) và thấp hơn cả lịch giảm $\epsilon_t = 20/t$ ($46$).

<!--en:b109740f-->
::: {.slide title="Độ nhạy theo hệ số khám phá của UCB"}

<!--en:e01a0543-->
[Bảo chứng trường hợp xấu nhất so với phương sai thực nghiệm]{.kicker}

<!--en:92eeecce-->
Quét $\kappa \in \{0.15, 0.50, \sqrt{2}\}$ qua 40 lượt chạy giải thích lý do UCB1 lý thuyết ($\kappa = \sqrt{2}$) thua kém $\kappa = 0.5$ trên bài kiểm chuẩn này:

<!--en:0a121051-->
- **Vì sao UCB1 ($\kappa = \sqrt{2}$) tốn kém gấp $5\times$ tại đây:** UCB kéo tay $a$ cho tới khi $\kappa\sqrt{\log t / n(a)} \approx \Delta_a$, nên $n(a) \propto \kappa^2 \log t / \Delta_a^2$; Hoeffding chặn phương sai Bernoulli xấu nhất là $1/4$, trong khi tay tốt nhất của ta chỉ có phương sai $0.9 \times 0.1 = 0.09$.

<!--en:fe95726e-->
- **Vì sao $\kappa = 0.15$ nguy hiểm:** Dù trung vị độ tiếc nuối chỉ bằng $8$, một khởi đầu xui xẻo sẽ bẫy các lượt chạy chậm kẹt cứng ở tay dưới tối ưu (độ tiếc nuối cực đại lên tới $709$); lấy mẫu Thompson tự thích nghi mà không cần chỉnh $\kappa$.

<!--en:f7126a50-->
::: {.slide title="Cận dưới lý thuyết thông tin Lai–Robbins"}

<!--en:89bbdc51-->
[Vì sao không thuật toán nào vượt qua tốc độ tiếc nuối logarit]{.kicker}

<!--en:86cd5bd4-->
Lai và Robbins (1985) chứng minh rằng mọi thuật toán chọn tay nhất quán đều phải kéo mỗi tay dưới tối ưu $a$ số lần tối thiểu tỷ lệ với $\ln t$ chia cho phân kỳ KL $D(\mu_a \,\|\, \mu^*)$:

<!--en:ba4859cf-->
- **Phân biệt các tay gần tối ưu:** Với tay tốt thứ nhì ($\mu_7 = 0.60$ so với $\mu^* = 0.90$), $D(0.60 \,\|\, 0.90) = 0.311$, đòi hỏi tối thiểu $\ln(2000)/0.311 \approx 24.4$ lần kéo ($\approx 7.3$ đơn vị tiếc nuối) tính tới $t = 2000$.

<!--en:630a2ada-->
- **Tối ưu về bậc tốc độ:** Lấy tổng $\Delta_a n_t(a)$ cho thấy $\textrm{Regret}(t) = \Omega(\ln t)$ là không thể cải thiện thêm; cả UCB lẫn lấy mẫu Thompson đều đạt tốc độ tăng tối ưu $\Theta(\ln t)$ này.

<!--en:3ec6843f-->
::: {.slide title="Khám phá sâu trong MDP: chuỗi N trạng thái"}

<!--en:6022f919-->
[Khi để tới một trạng thái chưa biết cần k bước liên tiếp]{.kicker}

<!--en:c521a9b8-->
- **Suy giảm cấp số nhân của bước đi ngẫu nhiên:** Khi hành động $1$ tiến lên và hành động $0$ quay về trạng thái $0$, việc chạm tới trạng thái $N-1$ đòi hỏi $N - 1$ bước đi sang phải liên tiếp (xác suất đi ngẫu nhiên chỉ là $2^{-(N-1)}$).

<!--en:25bc10c4-->
- **Q-learning khởi tạo bằng không:** Cho tới khi thu được phần thưởng đích đầu tiên, mọi ô trong bảng đều bằng $0$ và $\epsilon$-tham lam chỉ lang thang như một bước đi ngẫu nhiên mù quáng.

<!--en:c92ffa15-->
::: {.slide title="Khởi tạo lạc quan so với tốc độ co giãn của bước đi ngẫu nhiên"}

<!--en:d056bd1d-->
[Khám phá đa thức so với hàm mũ]{.kicker}

<!--en:f82a0ff9-->
Khởi tạo lạc quan toàn bộ các ô trong bảng bằng $Q_0(s, a) = 1.0$ (cận trên của lợi tức) đi kèm lựa chọn tham lam thuần túy ($\epsilon = 0$) xóa bỏ hoàn toàn nút thắt hàm mũ của bước đi ngẫu nhiên:

<!--en:f4bdcad1-->
- **Vì sao sự lạc quan tiến bước có hệ thống:** Một lần ghé thăm vào cặp có phần thưởng bằng không cập nhật $Q(s, a)$ về phía $\gamma \max_{a'} Q(s', a') = \gamma < 1$, kéo nó xuống thấp hơn mọi cặp chưa thử ($1.0$) để phép chọn tham lam rà quét có hệ thống dọc theo chuỗi (chỉ mất $8$ lượt tại $N = 20$ so với $46{,}000$ lượt nếu đi ngẫu nhiên).

<!--en:d096741b-->
::: {.slide title="Lượng thưởng đếm lượt và độ bao phủ trên FrozenLake" layout="tight"}

<!--en:ffdb399d-->
[Từ chuỗi tất định đến lưới ngẫu nhiên]{.kicker}

<!--en:6d787e45-->
Trên các MDP ngẫu nhiên, một lần ghé thăm không đủ nhận diện $P(\cdot \mid s, a)$, trong khi trên các lưới tất định cỡ nhỏ chỉ riêng phá đồng hạng ngẫu nhiên đã bao phủ hầu hết các cặp:

<!--en:2d72f2bc-->
- **Lượng thưởng UCB dựa trên số lượt đếm:** Cộng thêm $c / \sqrt{n(s, a)}$ vào phần thưởng trong các bước cập nhật Bellman thúc đẩy tác nhân tìm tới những cặp ít được ghé thăm, đạt độ tiếc nuối $\tilde{O}(\sqrt{T})$ (Jin và cộng sự, 2018).

<!--en:299f7116-->
- **Độ bao phủ trên FrozenLake êm:** Vì đích chỉ cách 6 nước đi, phá đồng hạng tham lam đã thử tới $93\%$ số cặp hoạt động và giải được mặt hồ êm ở $19/20$ hạt giống đồng thời thắng luôn $60\%$ số lượt huấn luyện.

<!--en:973857ef-->
::: {.slide title="Khám phá theo nhóm trên tác vụ bộ kiểm chứng"}

<!--en:adf76019-->
[Máy kéo theo ngữ cảnh và pass@K trong hậu huấn luyện LLM]{.kicker}

<!--en:49184dd7-->
Trong các phương pháp tối ưu chính sách theo nhóm (như GRPO ở §{sec_baselines}), mô hình lấy mẫu $K$ câu trả lời cho mỗi prompt $x$ từ $\pi_\theta(\cdot \mid x)$ rồi cập nhật ưu tiên về phía những câu trả lời vượt mức trung bình nhóm:

<!--en:739d9774-->
- **Các nhóm không mang tín hiệu:** Khi cả $K$ câu trả lời cùng sai ($(1-p)^K$) hoặc cả $K$ câu cùng đúng ($p^K$), mọi lợi thế tương đối đều bằng không; chính sách chỉ khám phá thông qua chính xác suất lấy mẫu của mình là $\text{pass@}K = 1 - (1 - p)^K$.

<!--en:d2383643-->
::: {.slide title="Kiểm tra khái niệm: cận độ tiếc nuối và khám phá"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:94f0b26a-->
Giải ba bài toán định lượng về khám phá sau:

<!--en:81b4334f-->
1. **Tay dưới tối ưu ở gần so với ở xa:** Theo cận Lai–Robbins tại $t = 2000$ ($\ln 2000 \approx 7.6$), tay $0.60$ ($D = 0.31$) cần $\approx 24$ lần kéo. Tay $0.25$ có $D(0.25 \,\|\, 0.90) \approx 1.19$; nó cần tối thiểu bao nhiêu lần kéo, và tay nào đóng góp nhiều độ tiếc nuối tích lũy hơn?

<!--en:aa307142-->
2. **Xác suất trong lấy mẫu Thompson:** Tay A thắng $3$ trong $4$ lần kéo ($\mathrm{Beta}(4, 2)$) còn tay B chưa từng thử ($\mathrm{Beta}(1, 1)$). Lấy mẫu Thompson sẽ kéo tay chưa thử B với xác suất bằng bao nhiêu?

<!--en:94400018-->
3. **Kích thước nhóm cho khám phá LLM:** Trên một prompt có đáp án với $p = 0.125$, kích thước nhóm $K$ nhỏ nhất là bao nhiêu để một nhóm gồm $K$ câu trả lời có điểm số pha trộn (không đồng nhất toàn bộ) ít nhất $50\%$ số lần?

<!--en:557b98b6-->
**Đáp án:**

<!--en:4c1eb88f-->
1. Tay $0.25$ cần $\approx 7.6 / 1.19 \approx 6.4$ lần kéo. Độ tiếc nuối của nó là $6.4 \times 0.65 \approx 4.2$, trong khi tay $0.60$ tiêu tốn $24.4 \times 0.30 \approx 7.3$ – các tay gần tối ưu gây tổng độ tiếc nuối lớn hơn vì mất nhiều lượt thử hơn để phân biệt.

<!--en:3558396f-->
2. Với $X \sim \mathrm{Beta}(4, 2)$ và $U \sim \mathrm{Uniform}(0, 1)$, ta có $\Pr(U > X) = \mathbb{E}[1 - X] = 1 - \frac{4}{4+2} = 1/3$.

<!--en:a58dc43a-->
3. Ta cần $1 - (0.875^K + 0.125^K) \geq 0.5$: tại $K = 5$, $1 - 0.513 = 0.487 < 0.5$; tại $K = 6$, $1 - 0.449 = 0.551 \geq 0.5$, vậy $K = 6$ (hoặc ước lượng nhanh qua $\ln 2 / p \approx 5.5$).

<!--en:b33f2fbb-->
::: {.slide title="Tóm tắt: máy kéo nhiều tay và khám phá"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:2470f2a1-->
| Chiến lược | Quy tắc chọn hành động | Tốc độ tăng độ tiếc nuối và đánh đổi thực tế |

<!--en:b5f12cee-->
| **Tham lam thuần túy** | $\mathrm{argmax}_a \hat{\mu}(a)$ | Tiếc nuối tuyến tính $\Theta(t)$; khóa cứng vào tay đầu tiên trả thưởng |

<!--en:1de451d9-->
| **$\epsilon$-tham lam cố định** | Ngẫu nhiên với xác suất $\epsilon$, ngược lại $\mathrm{argmax}_a \hat{\mu}(a)$ | Tiếc nuối tuyến tính $\Theta(\epsilon t)$; lãng phí lượt kéo vào các tay tồi mãi mãi |

<!--en:e48bfc29-->
| **Giảm dần $\epsilon_t \propto 1/t$** | Ngẫu nhiên với xác suất $\min(1, c/t)$ | Đạt $O(\ln t)$ nếu $c \gtrsim m/\Delta_{\min}^2$, nhưng đòi hỏi biết trước $\Delta_{\min}$ |

<!--en:351516df-->
| **UCB** | $\mathrm{argmax}_a [\hat{\mu}(a) + \kappa\sqrt{\log t / n(a)}]$ | Đạt $O(\ln t)$ khớp cận Lai–Robbins; nhạy với hệ số tỷ lệ $\kappa$ |

<!--en:85dee438-->
| **Lấy mẫu Thompson** | Lấy mẫu $\tilde{\mu}_a \sim \mathrm{Beta}(1+w_a, 1+n_a-w_a)$, kéo cực đại | Đạt tốc độ tối ưu $O(\ln t)$ mà không cần tinh chỉnh siêu tham số nào |

<!--en:1a309ed1-->
| **Khởi tạo lạc quan / thưởng đếm** | $Q_0(s, a) = R_{\max}$ hoặc $r + c/\sqrt{n(s, a)}$ | Thay thời gian đi ngẫu nhiên $\Theta(2^N)$ trên chuỗi bằng $O(N)$ lượt quét có định hướng |
