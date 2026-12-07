<!--en:4fb31a04-->
# Học sai phân thời gian

<!--en:b1663aa0-->
Mục trước đã tìm ra lộ trình tốt nhất vượt qua mặt hồ băng trơn bằng cách đọc trực tiếp bảng chuyển tiếp của nó: tại mỗi ô và ứng với mỗi lệnh điều khiển, thuật toán lấy tổng qua cả ba vị trí mà tác nhân có thể trượt tới. Một tác nhân bước chân lên mặt hồ thực ngoài đời không hề có sẵn cuốn bảng nào như vậy. Nó chỉ có thể ra lệnh hành động, xem mình đáp xuống đâu và nhặt phần thưởng phát sinh sau đó. Mỗi bước đi chỉ hé lộ duy nhất một trạng thái kế tiếp do môi trường chọn ngẫu nhiên, chứ không bao giờ phơi bày danh sách đầy đủ các trạng thái kế tiếp khả dĩ kèm xác suất của chúng. Liệu tác nhân vẫn có thể học được độ tốt của từng lệnh điều khiển – và từ đó suy ra chính sách tối ưu – chỉ từ những mẫu rút đơn lẻ như thế hay không?

<!--en:2f632049-->
Câu trả lời được Richard Sutton tìm ra cho bài toán dự báo giá trị vào năm 1988 và được Chris Watkins mở rộng sang bài toán chọn hành động vào năm 1989 :cite:`Sutton.1988,Watkins.1989,Watkins.Dayan.1992`. Ý tưởng cốt lõi là coi trạng thái kế tiếp duy nhất mà tác nhân vừa chứng kiến như một ước lượng một mẫu cho tổng kỳ vọng không thể tính trực tiếp kia, rồi nhích ô bảng tương ứng một bước nhỏ hướng về ước lượng đó. Qua nhiều lần ghé thăm, các bước nhích nhỏ sẽ tự động lấy trung bình các mẫu, mà trung bình ấy chính là phép cập nhật ngược của quy hoạch động. Phương pháp thu được – *Q-learning* – không cần biết mô hình môi trường. Khi thay chiếc bảng tra cứu bằng một mạng nơ-ron, nó trở thành thuật toán Q-learning sâu của chương kế tiếp.

<!--en:b4e04cad-->
Việc học trực tiếp từ mẫu đặt ra hai câu hỏi. Thứ nhất, các mẫu mang nhiễu ngẫu nhiên nên cỡ bước cập nhật phải nhỏ dần khi số lần ghé thăm tích lũy tăng lên; vậy giảm nhanh tới mức nào là vừa? Thứ hai, ô bảng ứng với một lệnh điều khiển không bao giờ được thử sẽ chẳng bao giờ được cập nhật, nên tác nhân bắt buộc phải thỉnh thoảng thử cả những lệnh mà bảng hiện tại đang đánh giá thấp. Mục này giải quyết câu hỏi thứ nhất và đáp ứng câu hỏi thứ hai bằng quy tắc đơn giản nhất là hành động ngẫu nhiên với một tỷ lệ nhỏ; :numref:`sec_exploration` sẽ phân tích cái giá phải trả của quy tắc ấy. Cuối mục, ta khai thác chính các bước chuyển tiếp quan sát được theo một hướng thứ hai: ước lượng trực tiếp bảng chuyển tiếp rồi lập kế hoạch ngay trên mô hình ước lượng đó.

<!--en:4daebbe4-->
## Phép cập nhật ngược lấy mẫu

<!--en:b77db790-->
Ta khởi đầu từ phương trình mà thuật toán lặp giá trị đã giải và đặt câu hỏi thành phần nào trong đó thực sự cần tới mô hình môi trường.

<!--en:cd00a1e3-->
### Từ toán tử Bellman đến ước lượng một mẫu

<!--en:25694936-->
Thuật toán lặp giá trị trong :numref:`sec_valueiter` lặp đi lặp lại một thao tác duy nhất là phép cập nhật tối ưu Bellman. Khi viết cho giá trị hành động thay vì giá trị trạng thái, toán tử Bellman $\mathcal{T}$ ánh xạ một bảng $Q$ sang bảng mới

<!--en:808dd994-->
Mỗi phần tử của $\mathcal{T}Q$ bằng phần thưởng tức thời kỳ vọng cộng với giá trị có chiết khấu của việc hành động tham lam theo $Q$ tính từ bất kỳ vị trí nào tác nhân đáp xuống. Điểm bất động của toán tử là $Q^*$, và việc áp dụng lặp đi lặp lại toán tử này từ bất kỳ bảng khởi tạo nào cũng hội tụ về $Q^*$ bởi $\mathcal{T}$ co khoảng cách lớn nhất giữa hai bảng bất kỳ theo hệ số $\gamma$ – đúng lập luận ánh xạ co của :numref:`sec_valueiter` chuyển sang cho giá trị hành động.

<!--en:72090934-->
Mô hình môi trường chỉ xuất hiện trong phép cập nhật ở duy nhất một chỗ: phép lấy trung bình theo trạng thái kế tiếp $s'$. Mà một giá trị trung bình thì hoàn toàn có thể ước lượng từ mẫu. Giả sử tác nhân đang đứng tại $s$, ra lệnh $a$, nhận phần thưởng $r$ và đáp xuống $s'$. Con số $r + \gamma \max_{a'} Q(s', a')$ là một đại lượng ngẫu nhiên. Trên mặt hồ, cả phần thưởng cũng phụ thuộc vào ô đáp xuống. Khi lấy trung bình theo cả trạng thái kế tiếp lẫn phần thưởng, con số này bằng đúng $(\mathcal{T}Q)(s, a)$. Do đó, một bước chuyển tiếp đơn lẻ chính là ước lượng một mẫu không chệch cho một ô của phép cập nhật ngược Bellman.

<!--en:9f0bcfa7-->
Đây là lý do giải thích vì sao điều khiển không dùng mô hình phải học $Q$ chứ không thể chỉ học $V$. Phép cập nhật giá trị trạng thái $V(s) \leftarrow \max_a [r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V(s')]$ đặt toán tử lấy cực đại nằm *bên ngoài* phép lấy trung bình theo $s'$. Một bước chuyển tiếp chỉ cho thấy kết quả của một hành động duy nhất chứ không hé lộ gì về biểu thức trong ngoặc của các hành động còn lại, nên không thể dùng để ước lượng giá trị cực đại giữa chúng. Ngược lại, ở dạng $Q$, mỗi hành động sở hữu một ô riêng, phép lấy trung bình nằm lọt *bên trong* từng ô, còn phép lấy cực đại chỉ thao tác trên những con số đã nằm sẵn trong bảng. Cùng cấu trúc ấy giúp chính sách tham lam $\mathrm{argmax}_a Q(s, a)$ trở thành thao tác tra cứu trên một hàng của bảng mà hoàn toàn không cần tới mô hình chuyển tiếp.

<!--en:79d5761f-->
Q-learning dịch chuyển ô vừa ghé thăm đi một tỷ phần $\alpha$ quãng đường hướng về phía giá trị mẫu – đại lượng được gọi là *mục tiêu* (target) của bước cập nhật:

<!--en:c5d39adc-->
Cỡ bước $\alpha \in (0, 1]$ quy định mức độ dịch chuyển: $\alpha = 1$ thay thế thẳng giá trị trong ô bằng mục tiêu mới, còn $\alpha$ nhỏ giúp lấy trung bình mượt qua nhiều mục tiêu liên tiếp. Vì mục tiêu được dựng lên từ chính ước lượng hiện hành của bảng tại trạng thái kế tiếp nên phép cập nhật này được gọi là *tự nâng* (bootstrapping). Sắp xếp lại các số hạng, lượng thay đổi tỷ lệ thuận với một con số duy nhất:

<!--en:f043993a-->
Đại lượng $\delta$ được gọi là *sai số sai phân thời gian* (temporal-difference error) :cite:`Sutton.1988`: chênh lệch giữa giá trị ước tính của cặp trạng thái–hành động nhìn từ một bước sau đó với giá trị mà bảng đã ghi nhận trước khi bước đi diễn ra. Phần (d) của :numref:`fig_rl_backups` minh họa phép thay thế này: cập nhật chính xác lấy tổng qua mọi trạng thái kế tiếp, còn cập nhật lấy mẫu đi theo duy nhất nhánh chuyển tiếp thực tế quan sát được rồi giữ nguyên phép lấy cực đại tại trạng thái kế tiếp.

<!--en:a989c960-->
Kỹ thuật tự nâng là một sự lựa chọn có chủ đích. Ước lượng *Monte Carlo* chờ cho tới khi lượt chơi kết thúc hẳn rồi lấy lợi tức thực tế thu được làm mục tiêu cho $Q(s_t, a_t)$. Mục tiêu đó không chệch đối với hàm giá trị của chính sách đã sinh ra lượt chơi, nhưng phải gánh toàn bộ phương sai ngẫu nhiên tích tụ qua mọi bước chuyển tiếp về sau. Ngược lại, mục tiêu *sai phân thời gian* chỉ nhìn trước đúng một bước và tin tưởng vào bảng giá trị cho phần đường còn lại. Nó mang độ chệch chừng nào bảng giá trị còn chưa chính xác, nhưng đổi lại thường có phương sai thấp hơn rất nhiều :cite:`Sutton.1988,Sutton.Barto.2018`. Q-learning gắn thêm toán tử cực đại vào mục tiêu một bước này, nhờ đó ước lượng thẳng $Q^*$ thay vì hàm giá trị của chính sách thu thập dữ liệu.

<!--en:8cc3e9a3-->
### Tính tay qua một bước chuyển tiếp

<!--en:08c4aa20-->
Hãy xuất phát từ bảng toàn số không trên mặt hồ băng trơn với $\gamma = 0.95$ và chọn $\alpha = 0.5$ để dễ tính nhẩm. Mọi mục tiêu đều bằng không cho tới lần đầu tiên tác nhân chạm đích, bởi phần thưởng ở mọi nơi khác đều bằng không và mọi ô bảng có thể dùng để tự nâng cũng đang bằng không. Giả sử lần thành công đầu tiên xuất phát từ ô $14$, nơi lệnh sang *phải* trượt vào ô đích $15$ với xác suất $1/3$. Ô đích là trạng thái kết thúc nên mục tiêu chỉ gồm riêng phần thưởng tức thời, và

<!--en:dcdaea37-->
Không một ô nào khác trong bảng thay đổi. Ít lâu sau, tác nhân đứng ở ô $13$, ra lệnh sang *phải* và trượt tới ô $14$. Mục tiêu lúc này là $0 + 0.95 \cdot \max_{a'} Q(14, a') = 0.95 \cdot 0.5 = 0.475$, nên $Q(13, \textrm{right}) \leftarrow 0.5 \cdot 0.475 \approx 0.24$. Trước khi ô $14$ được cập nhật, cũng bước chuyển tiếp y hệt từ ô $13$ ấy sẽ chẳng dạy thêm được điều gì cho tác nhân. Như vậy, giá trị lan truyền ngược từ đích về từng ô một qua mỗi lần ghé thăm dọc theo những bước chuyển tiếp mà tác nhân tình cờ đi qua; trong khi đó thuật toán lặp giá trị truyền ngược giá trị đi một ô sau mỗi lượt quét dọc theo tất cả các nhánh chuyển tiếp cùng lúc.

<!--en:50e0bd8c-->
Các giá trị mục tiêu biến động rất mạnh do nhiễu. Nếu lần tới tại ô $14$ tác nhân lại ra lệnh sang *phải* nhưng bị trượt ngược lên ô $10$ vốn vẫn còn toàn số không, mục tiêu nhận được sẽ là $0$ và kéo $Q(14, \textrm{right}) \leftarrow 0.25$. Ô bảng này cứ nhảy qua nhảy lại giữa các mục tiêu $1$ và $0$, rồi về sau lại dao động giữa các giá trị tự nâng từ ô $10$ và ô $14$. Chỉ có giá trị trung bình của dòng mục tiêu ấy mới trùng với phép cập nhật ngược chính xác, và tốc độ giảm cỡ bước để hình thành trung bình đó là chủ đề của tiểu mục bàn về cỡ bước ngay bên dưới.

<!--en:cb983037-->
### Bình phương tối thiểu và bài toán lấy mẫu kép

<!--en:e3b7ae62-->
Vì sao những bước cập nhật đầy nhiễu như vậy lại dẫn tới lời giải đúng? Hãy giữ cố định bảng giá trị và lấy trung bình sai số sai phân thời gian theo trạng thái kế tiếp cùng phần thưởng:

<!--en:d22e6f56-->
Bước cập nhật kỳ vọng $Q(s, a) \leftarrow Q(s, a) + \alpha \big((\mathcal{T}Q)(s, a) - Q(s, a)\big)$ chính là một bước lặp giá trị có giảm chấn tác động lên riêng ô bảng đó. Nói cách khác, Q-learning là thuật toán lặp giá trị được thực thi từng ô lấy mẫu một, với mỗi bước đi bị nhiễu bởi một sai số ngẫu nhiên có kỳ vọng bằng không.

<!--en:201cf635-->
Bạn đọc quen thuộc với các mô hình hồi quy hẳn sẽ thắc mắc rằng cách tự nhiên nhất để khớp một bảng với các mục tiêu là phương pháp bình phương tối thiểu. Cho trước $N$ bước chuyển tiếp đã ghi nhận $(s_i, a_i, r_i, s_i')$, ta hoàn toàn có thể cực tiểu hóa bình phương sai số sai phân thời gian bằng hạ gradient:

<!--en:adac7b82-->
Gradient của mỗi số hạng gồm hai phần: một phần đi qua $Q(s_i, a_i)$ và phần kia đi qua toán tử cực đại nằm bên trong mục tiêu. Công thức cập nhật trong :eqref:`eq_td_error` chỉ giữ lại phần thứ nhất và vứt bỏ phần thứ hai bằng cách coi mục tiêu là hằng số cố định. Vì lẽ đó nó được gọi là bước *bán gradient* (semi-gradient) chứ không phải phép hạ gradient thực sự trên hàm $\ell$.

<!--en:23f30319-->
Chính việc loại bỏ phần đạo hàm thứ hai lại là điều giữ cho Q-learning hội tụ đúng! Giả sử tập dữ liệu chứa mỗi cặp $(s, a)$ theo tần suất $d(s, a)$ – phân phối ghé thăm của chính sách thu thập dữ liệu – với số lượng mẫu tiến ra vô hạn. Lấy kỳ vọng có điều kiện trên $(s, a)$ tách mỗi số hạng bình phương kỳ vọng thành bình phương của kỳ vọng cộng với phương sai của mục tiêu:

<!--en:eefb0cad-->
Số hạng thứ nhất là bình phương phần dư Bellman và triệt tiêu tại $Q^*$. Số hạng thứ hai là phương sai của mục tiêu theo trạng thái kế tiếp và phần thưởng, vốn phụ thuộc vào $Q$ bất cứ khi nào phép chuyển tiếp mang tính ngẫu nhiên. Cực tiểu hóa $L$ sẽ đánh đổi giữa việc giữ phần dư Bellman nhỏ với việc ép mục tiêu ít biến thiên hơn, nên điểm cực tiểu của nó không nhất thiết trùng với $Q^*$. Một ví dụ chỉ gồm ba trạng thái cho thấy rõ chiều hướng méo lệch này. Từ trạng thái $s$, hành động duy nhất dẫn tới $u_1$ (trả thưởng $1$ rồi kết thúc) hoặc $u_2$ (trả thưởng $0$ rồi kết thúc) với xác suất $1/2$ cho mỗi nhánh; như vậy $Q^*(u_1) = 1$, $Q^*(u_2) = 0$ và $Q^*(s) = \gamma/2$. Phương sai của mục tiêu tại $s$ bằng $\gamma^2 (Q(u_1) - Q(u_2))^2/4$, nên nghiệm cực tiểu hóa $L$ sẽ tìm cách ép nhỏ phương sai này bằng cách kéo giá trị của hai trạng thái kế tiếp xích lại gần nhau, rời xa hai giá trị đúng $1$ và $0$. Bài tập :exref:`ex_qlearning-double-sampling-counterexample` tính tường minh độ lệch đó.

<!--en:2c90a146-->
Các phương pháp gradient phần dư hạ theo gradient đầy đủ của bình phương phần dư Bellman cũng vấp phải đúng trở ngại trên :cite:`Baird.1995`. Muốn có ước lượng không chệch cho gradient đó, ta cần hai trạng thái kế tiếp độc lập xuất phát từ cùng một cặp trạng thái–hành động: một mẫu dùng để tính mục tiêu và một mẫu độc lập khác dùng để tính đạo hàm, trong khi tác nhân trải nghiệm dọc theo một quỹ đạo thực tế chỉ nhìn thấy đúng một kết cục. Đây được gọi là *bài toán lấy mẫu kép* (double-sampling problem). Khi phép chuyển tiếp và phần thưởng đều tất định, số hạng phương sai tự triệt tiêu nên hai cách tiếp cận trùng nhau. Thao tác giữ cố định mục tiêu sẽ còn tái xuất hiện ở các mô hình mạng nơ-ron dưới hình thức một bản sao thứ hai của mạng được cập nhật chậm dùng riêng để tính mục tiêu – tức mạng mục tiêu (target network) của :numref:`sec_dqn`.

<!--en:ca1b4742-->
### Cỡ bước và sự hội tụ

<!--en:8902acb0-->
Ví dụ tính tay ở trên cho thấy một ô bảng nhận vào một dòng các mục tiêu nhiễu $y_1, y_2, \ldots$ nối tiếp nhau. Cách giản dị nhất để gộp chúng lại là lấy trung bình cộng. Chọn cỡ bước $\alpha_n = 1/n$ ở lần ghé thăm thứ $n$ của cặp trạng thái–hành động, công thức cập nhật có dạng $Q_n = Q_{n-1} + (y_n - Q_{n-1})/n = \big((n-1) Q_{n-1} + y_n\big)/n$, và theo quy nạp ta thu được

<!--en:d0e9f938-->
tức đúng bằng trung bình mẫu của các mục tiêu bất kể giá trị khởi tạo ban đầu. Nếu các mục tiêu là những mẫu rút độc lập có cùng kỳ vọng cố định, giá trị trong ô sẽ hội tụ về kỳ vọng đó theo luật số lớn. Robbins và Monro đã thiết lập các điều kiện tổng quát đảm bảo một dãy cỡ bước giảm dần mang lại hiệu ứng hội tụ tương tự :cite:`Robbins.Monro.1951`:

<!--en:d2b12f99-->
Điều kiện thứ nhất cho phép tổng quãng đường dịch chuyển vươn xa tùy ý để xóa bỏ hoàn toàn ảnh hưởng của giá trị khởi tạo ban đầu. Điều kiện thứ hai giữ cho tổng phương sai nhiễu tích lũy hữu hạn. Quy tắc trung bình mẫu $\alpha_n = 1/n$ thỏa mãn cả hai điều kiện. Ngược lại, cỡ bước hằng số vi phạm điều kiện thứ hai nên giá trị trong ô cứ dao động mãi quanh kỳ vọng với phương sai cỡ $\alpha$ khi $\alpha$ nhỏ.

<!--en:9d0da42b-->
**Mệnh đề (sự hội tụ của Q-learning dạng bảng).** *Cho tập trạng thái và tập hành động hữu hạn, phần thưởng bị chặn và $\gamma < 1$. Nếu mọi cặp $(s, a)$ đều được cập nhật vô hạn lần với dãy cỡ bước thỏa mãn điều kiện Robbins–Monro thì $Q$ hội tụ về $Q^*$ với xác suất bằng một* :cite:`Watkins.Dayan.1992,Jaakkola.Jordan.Singh.1994,Tsitsiklis.1994`.

<!--en:337d4354-->
Chỉ riêng phép lấy trung bình chưa đủ để chứng minh mệnh đề này bởi các mục tiêu được tính từ chính chiếc bảng đang học nên không hề có kỳ vọng cố định. Hạ gradient phần dư cũng có bước cập nhật kỳ vọng triệt tiêu tại một điểm bất động, song lại là điểm bất động sai. Yếu tố làm nên sự khác biệt của Q-learning chính là tính co: dù sai số hiện tại phân bố thế nào, bước cập nhật kỳ vọng luôn bóp nhỏ sai số lớn nhất trong bảng, còn điều kiện cỡ bước giúp triệt tiêu dần nhiễu ngẫu nhiên xoay quanh các bước co đó.

<!--en:a4fd3e94-->
Trên mặt băng êm – nơi mọi lệnh điều khiển đều đi đúng hướng đã định – mỗi cặp trạng thái–hành động chỉ có một trạng thái kế tiếp duy nhất nên mục tiêu không mang nhiễu chuyển tiếp. Khi đó phép cập nhật với $\alpha$ hằng số trở thành phép cập nhật ngược có giảm chấn $Q(s, a) \leftarrow (1 - \alpha) Q(s, a) + \alpha (\mathcal{T}Q)(s, a)$, và khi áp dụng lên mọi ô sẽ co chuẩn cực đại theo hệ số $(1 - \alpha) + \alpha \gamma < 1$. Một cỡ bước lớn tới $\alpha = 0.9$ lúc này vẫn hoàn toàn an toàn.

<!--en:ba485de8-->
Tuy nhiên, các điều kiện Robbins–Monro chỉ nói về giới hạn tiệm cận chứ không tối ưu cho ngân sách mẫu hữu hạn. Trung bình mẫu đánh trọng số ngang nhau cho mọi mục tiêu, kể cả những mục tiêu thuở ban đầu được tính từ chiếc bảng hầu như toàn số không – vốn quá nhỏ trên bài toán mặt hồ. Với $\alpha_n = 1/n$, số bước cập nhật mà Q-learning cần có thể tăng theo hàm mũ của $1/(1 - \gamma)$ (ở đây là $20$); trong khi với $\alpha_n = 1/n^\omega$ cho $1/2 < \omega < 1$, độ phức tạp mẫu chỉ tăng theo đa thức :cite:`EvenDar.Mansour.2003`. Dưới đây ta thử nghiệm $\alpha_n = 1/(1 + n)$, tức trung bình mẫu có tính thêm giá trị khởi tạo bằng không như một mục tiêu đầu tiên. Lịch mặc định của ta là $\alpha_n = 1/(1 + 0.1\, n)$ cũng thỏa mãn trọn vẹn cả hai điều kiện Robbins–Monro mà có cỡ bước tiệm cận gấp mười lần trung bình mẫu. Lịch này dồn trọng số mạnh hơn hẳn cho các mục tiêu đến sau – mục tiêu thứ $k$ mang trọng số tỷ lệ xấp xỉ $k^9$ (bài tập :exref:`ex_qlearning-step-sizes`) – giúp ước lượng bám nhanh theo đà cải thiện của các mục tiêu.

<!--en:04feb20a-->
### Mặt nạ trạng thái kết thúc

<!--en:c124d2c4-->
Trên các tác vụ theo lượt, biểu thức mục tiêu cần một phép hiệu chỉnh biên. Một trạng thái kết thúc – ở đây là hố băng hoặc ô đích – không còn diễn biến tương lai nào theo sau, nên giá trị đi tiếp của nó bằng không và mục tiêu chỉ gồm riêng phần thưởng tức thời:

<!--en:bc0244f5-->
Mặt nạ này chỉ dùng cờ `terminated` chứ tuyệt đối không dùng `truncated`. Như :numref:`sec_mdp` đã giải thích, giới hạn thời gian chỉ ngắt khâu ghi nhận tại một trạng thái mà thực chất quá trình vẫn có thể đi tiếp, nên giá trị đi tiếp tại đó khác không. Đánh đồng cắt ngang với kết thúc tự nhiên sẽ dạy sai cho bảng giá trị rằng ô cuối cùng của mọi lượt chơi kéo dài đều vô giá trị. Trong mã nguồn, phép hiệu chỉnh gói gọn trong một nhân tử duy nhất: `gamma * (1 - terminated) * Q[s_next].max()`.

<!--en:dc02fb55-->
## Q-learning trên mặt hồ băng trơn

<!--en:b1653528-->
Giờ ta chạy thuật toán cập nhật này trên mặt hồ băng trơn của :numref:`sec_mdp` với $\gamma = 0.95$ và chấm điểm kết quả thu được đối chiếu với nghiệm chính xác của :numref:`sec_valueiter`. Thuật toán học chỉ giao tiếp với môi trường qua hai hàm `reset` và `step`. Đối tượng mô hình `mdp`, giá trị tối ưu `V_star`, giá trị hành động tối ưu `Q_star` (một bước cập nhật ngược từ $V^*$) cùng chính sách tối ưu `pi_star` chỉ dùng riêng cho khâu chấm điểm đánh giá.

<!--en:1a5e768e-->
### Chính sách hành vi

<!--en:d884c02c-->
Q-learning cần một quy tắc chọn hành động trong suốt quá trình học, gọi là *chính sách hành vi* (behavior policy) $\pi_e$. Nếu cứ hành động tham lam thuần túy theo bảng hiện tại, thuật toán sẽ thất bại theo hai cách. Thứ nhất, trên bảng khởi tạo toàn số không, mọi hàng đều hòa nhau cả bốn hướng và `np.argmax` luôn trả về chỉ số đầu tiên, khiến tác nhân tham lam cứ đâm đầu ra lệnh sang *trái* mãi mãi và chẳng bao giờ tìm thấy đích. Thứ hai, một hành động đang có giá trị ước lượng thấp trong bảng sẽ không bao giờ được chọn thử, khiến ô của nó không bao giờ được cập nhật và sai số đánh giá thấp trở thành vĩnh viễn. Cách sửa chữa đơn giản nhất là chọn hành động ngẫu nhiên với một xác suất nhỏ $\epsilon$:

<!--en:6da01a76-->
Đây chính là chính sách *$\epsilon$-tham lam*. Nó khám phá với xác suất $\epsilon$ và chọn hành động tham lam trong trường hợp còn lại, đồng thời phá thế hòa trong argmax một cách ngẫu nhiên đều. Hàm dưới đây rút một số ngẫu nhiên đều để quyết định chế độ, sau đó chọn ngẫu nhiên một hành động bất kỳ hoặc chọn ngẫu nhiên một phần tử trong tập các hành động đạt cực đại:

<!--en:6e07d801-->
Một chiếc bảng chưa biết gì nên khám phá thật nhiều, còn một chiếc bảng đã gần đúng nên tập trung khai thác. Vì thế ta cho $\epsilon$ giảm dần theo tiến trình huấn luyện. Hàm `linear_schedule` biến giá trị đầu, giá trị cuối cùng số lượng bước thành một hàm theo chỉ số bước thực hiện nội suy tuyến tính rồi giữ cố định ở giá trị cuối:

<!--en:f0852b4a-->
### Vòng lặp học

<!--en:605dc9dd-->
Hàm `q_learning` thực thi phép cập nhật trong :eqref:`q_learning` kèm mặt nạ kết thúc. Hàm nhận vào bảng `Q` cùng bảng đếm số lần ghé thăm `visits` và sửa đổi trực tiếp tại chỗ cả hai bảng. Số đếm ấn định cỡ bước cho từng cặp trạng thái–hành động thông qua hàm `alpha(n)`, đồng thời ghi nhận lại những cặp nào đã được thử sau khi chạy xong. Tốc độ khám phá là một hàm `epsilon(k)` theo chỉ số lượt chơi, mặc định giảm từ $1$ xuống $0.05$ trong nửa đầu quá trình huấn luyện rồi giữ nguyên ở $0.05$ trong nửa sau. Thân vòng lặp chọn hành động, quan sát một bước chuyển tiếp và dịch chuyển một ô bảng đi $\alpha\delta$; hàm trả về lợi tức của từng lượt chơi theo cơ chế sinh dòng dữ liệu:

<!--en:efd8d8aa-->
Mọi ô mã trong mục này đều viết bằng NumPy thuần túy vì thao tác trên bảng chỉ cần số học chỉ số mảng. Ta huấn luyện một bảng cho mỗi hạt giống trong $4{,}000$ lượt chơi và vẽ đồ thị lợi tức theo từng lượt:

<!--en:10fd7323-->
Mỗi điểm trên đường cong là trung bình trượt của $200$ lượt chơi kết thúc tại đó nên đường cong bắt đầu từ lượt $200$, còn dải màu bao trùm các hạt giống. Lợi tức nằm sát mức không khi thành công còn thưa thớt, tăng dần lên khi giá trị lan truyền ngược từ ô đích về, rồi đi ngang quanh mức $0.5$ sau khi tốc độ khám phá chạm sàn tại lượt $2{,}000$.

<!--en:6ea8a72c-->
### Bảng học được và nghiệm chính xác

<!--en:523fcfc0-->
Lợi tức quanh mức $0.5$ liệu đã tốt hay chưa? Chính sách tối ưu của :numref:`sec_valueiter` về tới đích trong giới hạn $100$ bước khoảng $73\%$ số lần. Chính sách đó cực đại hóa lợi tức có chiết khấu vốn ưu tiên tốc độ về đích nhanh, nên một chính sách bỏ qua chiết khấu còn đạt tỷ lệ thành công nhỉnh hơn khoảng một điểm phần trăm. Hơn thế nữa, đường cong huấn luyện đang đo chính sách hành vi – vốn vẫn chọn bừa ngẫu nhiên một bước trong mỗi hai mươi bước – nên nó chưa phản ánh chất lượng thực sự của bản thân bảng giá trị.

<!--en:51a44728-->
Vì đã biết mô hình chính xác ở đây, ta có thể chấm điểm trực tiếp chiếc bảng học được. Với $\gamma = 1$ và phần thưởng bằng $1$ chỉ xuất hiện tại đích, giá trị của trạng thái xuất phát chính là xác suất về tới đích. Khi chạy đúng $100$ lượt quét xuất phát từ vector không, hàm `policy_evaluation` của :numref:`sec_valueiter` tính ra xác suất chạm đích trong vòng $100$ bước, và hàm `success` gói thao tác này cho một chính sách biểu diễn dưới dạng bảng xác suất hành động theo từng hàng trạng thái. Mặt nạ `live` đánh dấu các ô mà tác nhân thực sự ra hành động, còn `greedy` lưu chính sách tham lam trích từ mỗi bảng. Ô mã dưới đây in ra sai số giá trị trạng thái và sai số giá trị hành động của từng bảng, mức hao hụt lớn nhất dưới $Q^*$ của hành động tham lam học được, tỷ lệ thành công chính xác, tỷ lệ thành công của $\pi^*$ khi bị buộc hành động ngẫu nhiên với xác suất $0.05$, cùng tổng số bước môi trường mỗi lượt chạy đã dùng:

<!--en:1499f299-->
Dòng thứ ba bằng không tuyệt đối trên mọi hạt giống: không có bất kỳ ô nào mà hành động tham lam học được chịu mất mát giá trị dưới $Q^*$, nghĩa là mọi chính sách tham lam đều tối ưu (sai khác cùng lắm ở cách chọn khi đồng hạng) và đạt đúng tỷ lệ thành công $73\%$ của $\pi^*$. Đây là kết quả điển hình chứ chưa phải cam kết chắc chắn tuyệt đối ở mức ngân sách mẫu này. Trong khoảng một trên tám lượt chạy, vẫn còn vài hành động tham lam dưới tối ưu sau $4{,}000$ lượt chơi, thường chỉ gây thiệt hại rất nhỏ (tỷ lệ thành công từ $71\%$ đến $74\%$). Ở trường hợp tệ nhất rất hiếm gặp, tác nhân vẫn chuộng lệnh sang *phải* ngay tại ô xuất phát và thành công chưa tới một nửa số lần. Hai hành động tốt nhất tại ô đó chênh nhau chưa đầy $0.01$ trong $Q^*$, các ước lượng của lượt chạy ấy bị hụt thấp, mà ước lượng thấp lại sửa rất chậm vì quy tắc tham lam chỉ thử lại hành động đó trong những bước khám phá ngẫu nhiên. Sai số hàm giá trị trạng thái nằm gọn trong khoảng $0.03$ so với $V^*$ qua các hạt giống. Sai số giá trị hành động lớn gấp vài lần, dao động từ khoảng $0.05$ đến $0.17$: những ô thuộc về các hành động mà chính sách tham lam không chọn chủ yếu chỉ được cập nhật khi tác nhân khám phá, nên chúng lấy trung bình trên ít mục tiêu hơn hẳn.

<!--en:27ce36d7-->
Ngay cả bản thân chính sách tối ưu $\pi^*$, khi bị ép phải chọn ngẫu nhiên một bước trong mỗi hai mươi bước, cũng chỉ về đích thành công khoảng $54\%$ số lần. Đoạn đi ngang quanh mức $0.5$ của đường cong huấn luyện chính là cái giá của việc khám phá chứ không phải khiếm khuyết của bảng học được.

<!--en:e8049ffc-->
Một lượt chạy điển hình sử dụng khoảng $96{,}000$ bước môi trường. Thuật toán lặp giá trị xác nhận $V^*$ sau $164$ lượt quét nhân với $64$ phép cập nhật mỗi lượt, tức khoảng $10{,}500$ phép cập nhật ngược, nhưng hai con số này đo hai đơn vị thông tin khác hẳn nhau: một phép cập nhật ngược đọc trọn cả một hàng của bảng chuyển tiếp, trong khi một bước môi trường chỉ hé lộ duy nhất một trạng thái kế tiếp lấy mẫu. Bài tập :exref:`ex_qlearning-samples-backups` đặt hai phương pháp lên bàn cân khi tính rõ yêu cầu thông tin này.

<!--en:33fcf77e-->
Các giá trị học được và mũi tên điều hướng của hạt giống đầu tiên đặt cạnh nghiệm chính xác:

<!--en:a15af705-->
Các mũi tên học được tái hiện trọn vẹn chiến lược né trượt thông minh của :numref:`sec_valueiter` ngoại trừ tại ô $6$, nơi Q-learning ra lệnh sang *phải* còn $\pi^*$ ra lệnh sang *trái*. Ô $6$ nằm kẹp giữa hai hố băng $5$ và $7$, và hai lệnh điều khiển này có giá trị bằng nhau tuyệt đối dưới $Q^*$, nên khác biệt đó chỉ là hai cách phá thế hòa khác nhau của một cặp đồng hạng chính xác. Các con số giá trị khớp sát nhất tại những ô tác nhân thường xuyên đi qua và thô hơn ở góc trên bên phải vốn ít khi ghé tới.

<!--en:038b30e9-->
### So sánh các lịch giảm cỡ bước

<!--en:6ad62b70-->
Trên mặt băng êm, các mục tiêu không hề mang nhiễu chuyển tiếp nên lập luận ánh xạ co ở trên cho phép dùng cỡ bước hằng số $\alpha = 0.9$. Khi đó chỉ một phần tám ngân sách số lượt chơi gần như luôn đủ để giải xong bài toán, và chính sách tham lam trích từ bảng cuối cùng về tới đích trong mọi lượt thử:

<!--en:3b3678ee-->
Lượt chạy trên băng êm chỉ mất khoảng $3{,}500$ bước môi trường, so với khoảng $96{,}000$ bước trên băng trơn. Trong lượt chạy thất bại hiếm hoi, tác nhân chạm đích quá ít lần nên giá trị chưa kịp lan truyền ngược về tới ô xuất phát – một thất bại về khám phá mà :numref:`sec_exploration` sẽ khảo sát. Như vậy chính nhiễu chuyển tiếp chứ không phải bản thân quy tắc học mới là thủ phạm ngốn phần lớn chi phí mẫu. Trên băng trơn, cách chọn lịch cỡ bước đóng vai trò quyết định. Ta so sánh ba lịch cỡ bước trên cùng bộ hạt giống bằng cách theo dõi một ô duy nhất là $Q(s_0, \textrm{left})$, có giá trị chính xác $0.180$ chính là giá trị tại điểm xuất phát dưới $\pi^*$. Đồ thị vẽ đường trung vị qua các hạt giống cùng dải biên từ giá trị nhỏ nhất đến lớn nhất:

<!--en:d6f1a061-->
Cỡ bước hằng số không bao giờ lắng đọng hội tụ. Mỗi mục tiêu mới lại giật ước lượng dịch đi $90\%$ sai số tức thời, nên sau $4{,}000$ lượt chơi các ước lượng cuối kỳ phân tán rất rộng quanh mốc $0.180$, trải từ gần $0.05$ lên quá $0.25$. Lịch mặc định kết thúc nằm gọn trong phạm vi khoảng $0.02$ quanh giá trị chính xác ở lượt chạy điển hình. Lịch trung bình mẫu $1/(1 + n)$ tuy cũng thỏa mãn đầy đủ điều kiện Robbins–Monro nhưng mọi lượt chạy đều bị kẹt dưới mức $0.03$ – chưa nổi một phần sáu giá trị thực – ở ngân sách mẫu này, bởi các mục tiêu đầu kỳ tính từ bảng toàn số không vẫn giữ nguyên trọng số ngang bằng các mục tiêu về sau. Đây chính là tốc độ hội tụ chậm chạp mà Even-Dar và Mansour đã tiên đoán. Các điều kiện lý thuyết chỉ bảo chứng giới hạn ở vô cùng chứ không chọn giúp ta một lịch cỡ bước hiệu quả cho ngân sách hữu hạn.

<!--en:06619221-->
### Vòng phản hồi giữa ước lượng và thu thập dữ liệu

<!--en:61cd5ba2-->
Chính sách hành vi phụ thuộc trực tiếp vào các ước lượng hiện hành, nên sai số trong bảng ước lượng sẽ làm thay đổi những dữ liệu nào được thu thập tiếp theo. Nếu $Q(s, a)$ đang bị ước lượng vọt lên quá cao, chính sách $\epsilon$-tham lam sẽ chọn $a$ thường xuyên hơn và thu về các bước chuyển tiếp có mục tiêu kéo ước lượng đó hạ xuống. Ngược lại, nếu $Q(s, a)$ bị ước lượng tụt xuống quá thấp, hành động ấy chỉ còn cơ hội được thử trong những bước khám phá ngẫu nhiên nên sai số được sửa cực kỳ chậm chạp như thực nghiệm trên đã chỉ rõ. Bởi thế, sai số đánh giá quá cao có khả năng tự sửa còn sai số đánh giá quá thấp thì không – đó là lý do lượt chạy bị tụt thấp ở trên phải mất rất nhiều thời gian mới đổi được hành động đầu tiên.

<!--en:cf3e4aa1-->
Tại một điểm bất động của phép cập nhật, lượng hiệu chỉnh kỳ vọng triệt tiêu trên mọi cặp trạng thái–hành động mà chính sách hành vi ghé thăm: $Q(s, a) = (\mathcal{T}Q)(s, a)$ tại những cặp đó. Tuy nhiên đây vẫn chưa phải là phương trình tối ưu Bellman toàn cục, bởi phép lấy cực đại bên trong $\mathcal{T}Q$ vẫn quét qua cả những ô không bao giờ được ghé thăm và do đó không chịu bất kỳ ràng buộc nào. Một chiếc bảng hoàn toàn có thể nghiệm đúng phương trình trên tập các cặp đã thăm mà vẫn sai lệch trên toàn cục – đó là lý do định lý hội tụ bắt buộc mọi cặp đều phải được thử vô hạn lần. Một tác nhân học thụ động từ nhật ký chuyển tiếp cố định đánh mất hoàn toàn vòng phản hồi tự sửa này; chương kế tiếp sẽ quay trở lại tình huống đó.

<!--en:453a9043-->
## Học ngoài chính sách

<!--en:449b7134-->
Toán tử lấy cực đại bên trong mục tiêu giúp Q-learning học về một chính sách trong khi đang hành động theo một chính sách khác. Hai tiểu mục dưới đây đặt tên cho tính chất ấy cùng độ chệch đi kèm với nó.

<!--en:7ea44568-->
### Mục tiêu ngoài chính sách và SARSA

<!--en:5c7f78da-->
Phép lấy $\max_{a'}$ trong :eqref:`eq_td_error` định giá chặng đi tiếp tham lam bất kể chính sách hành vi thực sự chọn hành động nào tiếp theo tại $s'$. Vì vậy Q-learning thuộc nhóm *ngoài chính sách* (off-policy): nó ước lượng hàm giá trị của chính sách tham lam trong khi dữ liệu lại đến từ chính sách khám phá $\pi_e$. Phương án thay thế theo chính sách thực hiện tự nâng từ chính hành động $a'$ mà chính sách hành vi thực sự lựa chọn tại $s'$:

<!--en:3dd16099-->
Phương pháp này mang tên *SARSA*, ghép từ bộ năm đại lượng $(s, a, r, s', a')$ mà mỗi bước cập nhật sử dụng :cite:`Rummery.Niranjan.1994,Sutton.Barto.2018`. Với một chính sách hành vi cố định, bước cập nhật SARSA kỳ vọng nhận phương trình kỳ vọng Bellman của $\pi_e$ làm điểm bất động, nên SARSA học $Q^{\pi_e}$ – hàm giá trị của chính sách khám phá đã tính gộp cả rủi ro từ những bước đi ngẫu nhiên của nó. Trên mặt hồ băng trơn, một tác nhân SARSA duy trì $\epsilon = 0.05$ sẽ định giá các ô nằm sát hố băng thấp hơn mức $\pi^*$ đạt được tại đó vì những bước sảy chân ngẫu nhiên của chính nó thỉnh thoảng làm nó rơi xuống hố. Ngược lại, Q-learning có thể kiên trì khám phá mãi mà vẫn xuất ra chính sách tham lam khớp đúng với $\pi^*$ như ta đã thấy ở trên. Cùng tính chất này cho phép Q-learning học lại từ kinh nghiệm cũ, học từ tác nhân khác hoặc học từ tệp nhật ký cố định, miễn là dữ liệu bao phủ đủ các cặp trạng thái–hành động mà chính sách tham lam cần tới. Tuy nhiên, khi thay chiếc bảng bằng mạng nơ-ron, sự linh hoạt ấy có thể làm quá trình học mất ổn định như chương kế tiếp sẽ chỉ rõ.

<!--en:9d46ae7f-->
### Độ chệch cực đại hóa

<!--en:286a23f0-->
Giá trị lớn nhất của các ước lượng mang nhiễu có xu hướng vượt cao hơn giá trị lớn nhất của các kỳ vọng thực, bởi toán tử cực đại luôn nhặt ra những ô tình cờ đang mang sai số dương. Vì hàm cực đại là hàm lồi nên theo bất đẳng thức Jensen ta có $\mathbb{E}[\max_{a'} \hat{Q}(s', a')] \geq \max_{a'} \mathbb{E}[\hat{Q}(s', a')]$, khiến mọi mục tiêu tự nâng từ một hàng ước lượng nhiễu đều thừa hưởng *độ chệch cực đại hóa* (maximization bias) này. Các đường theo dõi cỡ bước ở trên cho thấy rất rõ hiện tượng đó. Dưới lịch cỡ bước mặc định, ước lượng của $Q(s_0, \textrm{left})$ thoạt tiên trèo vọt lên trên mốc $0.180$ rồi sau đó mới hạ dần về vị trí cân bằng. Nếu không có nhiễu thì ước lượng không tài nào vọt lố như vậy được: xuất phát từ bảng toàn số không với phần thưởng không bao giờ âm, mọi phép cập nhật ngược chính xác chỉ có thể nâng dần giá trị đi lên hướng tới $Q^*$, nên thuật toán lặp giá trị luôn tiệm cận $0.180$ từ phía dưới. Thế nhưng đường trung vị thực nghiệm lại nằm ở khoảng $0.22$ trở lên suốt từ lượt $500$ đến lượt $1{,}500$; nhiễu truyền qua hàm cực đại đã đẩy nó dâng cao lên. Đỉnh của các lượt chạy in ra nằm trong khoảng từ $0.2$ đến $0.33$, và qua mười hai hạt giống thì hầu hết các lượt đều vọt lố theo cách này từ vài phần trăm cho tới hơn một phần mười đơn vị. Lịch cỡ bước hằng số vốn có ước lượng nhiễu hơn còn vọt lố mạnh hơn nữa, lên tới khoảng $0.5$ trong phần lớn một nghìn lượt đầu tiên.

<!--en:536f2e19-->
Độ chệch này co nhỏ dần khi các ước lượng dạng bảng hội tụ, nhưng nó có thể tồn tại dai dẳng dưới xấp xỉ hàm – nơi nhiễu không bao giờ triệt tiêu hoàn toàn. Thuật toán Q-learning kép (Double Q-learning) duy trì hai bộ ước lượng độc lập, dùng bộ thứ nhất để chọn hành động đạt cực đại rồi dùng bộ thứ hai để định giá hành động đó, nhờ vậy xóa bỏ được độ chệch hướng lên dù đôi lúc ước lượng của nó có thể hơi thấp hơn giá trị thực :cite:`vanHasselt.2010`. Bài tập :exref:`ex_qlearning-maximization-bias` xây dựng thuật toán này trên một tác vụ mà độ chệch cực đại hóa đánh lừa tác nhân đi sai hướng.

<!--en:1e62898a-->
## Lập kế hoạch trên mô hình học được

<!--en:a4135651-->
Q-learning chỉ dùng mỗi bước chuyển tiếp đúng một lần duy nhất: nó nhích một ô bảng rồi vứt bỏ ngay mẫu đó, để rồi lần tới khi giá trị quanh ô đích thay đổi thì bước chuyển tiếp cũ không còn ở đó để tải sự thay đổi truyền ngược về nữa. Thay vì vứt bỏ, ta hoàn toàn có thể đếm lại chính các bước chuyển tiếp ấy. Gọi $N(s, a, s')$ là số lần quan sát thấy bước chuyển từ $s$ dưới hành động $a$ sang $s'$, và đặt $N(s, a) = \sum_{s'} N(s, a, s')$. Các số đếm này lập tức cho ta một mô hình ước lượng:

<!--en:f68165ab-->
tức tần suất thực nghiệm của từng trạng thái kế tiếp cùng phần thưởng trung bình của từng cặp trạng thái–hành động. Chạy thuật toán lặp giá trị trực tiếp trên $(\hat{P}, \hat{r})$ – coi mô hình ước lượng như thể mô hình chính xác – được gọi là nguyên lý *tương đương chắc chắn* (certainty equivalence). Nó đưa bài toán không biết mô hình quay trở về đúng bài toán quen thuộc của :numref:`sec_valueiter`.

<!--en:798fb7e3-->
Lớp `Counts` bọc bên ngoài một môi trường: nó chuyển tiếp nguyên vẹn mọi bước tương tác đồng thời ghi nhận số đếm $N(s, a, s')$ và tổng phần thưởng cộng dồn. Vì `q_learning` chỉ chạm vào môi trường qua `reset` và `step` nên nó chạy nguyên xi trên lớp bọc này và học ra đúng chiếc bảng y hệt như khi không có lớp bọc. Hàm `learned_model` chia các số đếm để tạo $\hat{P}$ và $\hat{r}$ rồi trả về một đối tượng `d2l.TabularMDP`. Các hàng ứng với những cặp chưa từng được thử vẫn giữ nguyên giá trị không, nên bộ lập kế hoạch tự động coi chúng là những ngõ cụt không sinh thưởng:

<!--en:270c1e87-->
Mô hình ước lượng khai thác dữ liệu hiệu quả hơn tới mức nào? Ta cấp cho Q-learning một ngân sách ngắn gồm $500$ lượt chơi và một ngân sách dài hơn gồm $2{,}000$ lượt, mỗi mức là một lượt chạy độc lập trọn vẹn với lịch giảm khám phá riêng. Trên tập các bước chuyển tiếp thu được ở từng lượt chạy, ta đặt hai bảng giá trị lên bàn cân: bảng do Q-learning học trực tiếp và bảng giá trị hành động của mô hình ước lượng (thu được từ một bước cập nhật ngược trên nghiệm lặp giá trị của mô hình đó). Hàm `grade` trả về sai số chuẩn cực đại của hàm giá trị so với `V_star` cùng tỷ lệ thành công chính xác của chính sách tham lam tương ứng tính qua `success`:

<!--en:c43df607-->
Khi dữ liệu còn ít – khoảng $10{,}000$ bước – chính sách tham lam do mô hình lập kế hoạch vượt trội rõ rệt. Nó thường về đích khoảng hai trên ba số lần so với chỉ khoảng một trên hai của Q-learning, và đạt kết quả tốt bằng hoặc hơn trong khoảng chín trên mười lượt chạy. Sai số hàm giá trị trường hợp xấu nhất ở mức ngân sách này bị chi phối bởi vài ô hiếm khi ghé thăm; thông thường mô hình có sai số nhỏ hơn nhưng không phải luôn luôn, và năm lượt in ra ở đây tình cờ lại nghiêng nhẹ về phía Q-learning trên thước đo đó. Khi có khoảng $47{,}000$ bước, cả hai chính sách tham lam đều đạt tối ưu ở đa số lượt chạy, đồng thời các giá trị do mô hình lập kế hoạch chính xác gấp khoảng hai lần. Chúng thắng trên hầu hết mọi hạt giống và đạt độ chính xác ngang ngửa bảng của Q-learning chạy với số lượt chơi gấp đôi. Lý do chính là điều mà ví dụ tính tay ở đầu bài đã phơi bày: Q-learning chỉ truyền ngược giá trị đi một bước chuyển tiếp ở mỗi lần ghé thăm bằng những mục tiêu tính từ chiếc bảng vốn còn sai lệch tại thời điểm bước chuyển tiếp đó xảy ra. Ngược lại, mô hình lưu giữ toàn bộ mọi bước chuyển tiếp, và mỗi lượt quét trong vài trăm lượt quét của lặp giá trị đều lan truyền phần thưởng của ô đích xuyên qua tất cả các bước chuyển tiếp ấy cùng lúc. Bài tập :exref:`ex_qlearning-batch-td-monte-carlo` minh họa đúng hiệu ứng này trên một quá trình chỉ gồm hai trạng thái.

<!--en:8f429352-->
Tất nhiên phương pháp mô hình cũng có cái giá riêng của nó. Nó phải lưu $|\mathcal{S}|^2 |\mathcal{A}|$ biến đếm – ở đây mới khoảng một nghìn con số nhưng với không gian trạng thái lớn thì hoàn toàn bất khả thi – đồng thời mỗi khi có thêm dữ liệu mới lại phải giải lại mô hình. Bộ lập kế hoạch cũng đặt trọn niềm tin vào ước lượng thực nghiệm: một cặp chưa từng được thử trông chẳng khác nào ngõ cụt vô giá trị, còn một cặp mới thử đúng một lần mà ăn may lại trông hấp dẫn hơn thực tế. :numref:`sec_model_based` sẽ khớp một mô hình động lực như vậy trên bài toán Pendulum bằng hồi quy thay cho phép đếm rồi lập kế hoạch bên trong mô hình đó.

<!--en:3364ec8f-->
Tới đây tác nhân đã có thể học giá trị hành động tối ưu thuần túy từ mẫu để ra quyết định, hoặc gom chính các mẫu đó thành mô hình rồi lập kế hoạch. Cả hai hướng đều phụ thuộc sống còn vào cách tác nhân thu thập dữ liệu, mà quy tắc $\epsilon$-tham lam dùng ở đây vẫn còn khá thô sơ. Khi bị ép chọn ngẫu nhiên một bước trong mỗi hai mươi bước, ngay cả $\pi^*$ cũng chỉ thành công khoảng $54\%$ thay vì $73\%$, chưa kể bảng tham lam luôn đòi hỏi tập hành động phải hữu hạn để lấy cực đại. :numref:`sec_exploration` sẽ đặt câu hỏi liệu có quy tắc thu thập dữ liệu nào vừa học hiệu quả ngang bằng vừa đỡ tốn chi phí khám phá hơn không; và xa hơn nữa ở phần sau của chương, bản thân chính sách sẽ trở thành đối tượng được học trực tiếp.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:4b56f23f-->
Q-learning thay thế phép lấy kỳ vọng trong cập nhật ngược Bellman bằng một bước chuyển tiếp thực tế quan sát được và dịch chuyển ô vừa ghé thăm một bước $\alpha$ dọc theo sai số sai phân thời gian $\delta$. Bước cập nhật kỳ vọng chính là một bước lặp giá trị có giảm chấn, và nhờ tính co của toán tử Bellman, Q-learning dạng bảng hội tụ chắc chắn về $Q^*$ khi mọi cặp trạng thái–hành động đều được thử vô hạn lần với cỡ bước thỏa mãn điều kiện Robbins–Monro. Đây là một phương pháp bán gradient: hạ gradient đầy đủ trên bình phương sai số sai phân thời gian sẽ hội tụ lệch sang điểm khác khi phép chuyển tiếp mang tính ngẫu nhiên – tức bài toán lấy mẫu kép. Trên mặt hồ băng trơn, bảng tham lam thu được đạt tối ưu ở lượt chạy điển hình, lịch giảm cỡ bước quyết định tốc độ tiến tới nghiệm, còn toán tử cực đại trong mục tiêu giúp thuật toán học ngoài chính sách đồng thời gây độ chệch hướng lên khi ước lượng còn nhiều nhiễu. Kiểm đếm lại chính các bước chuyển tiếp đó rồi lập kế hoạch trên mô hình ước lượng mang lại hàm giá trị chính xác hơn từ cùng một lượng dữ liệu, đổi lại chi phí lưu trữ và giải mô hình.

<!--en:2294243a-->
## Bài tập

<!--en:82cde62d-->
1. **TD theo batch đối đầu với Monte Carlo.** Một quá trình phần thưởng Markov là một MDP không có hành động: mỗi trạng thái có một phân phối cố định sinh phần thưởng và trạng thái kế tiếp. Xét một quá trình như vậy gồm hai trạng thái chưa kết thúc là $x$ và $y$ cùng $\gamma = 1$. Một batch dữ liệu lưu tám lượt chạy: một lượt đi từ $x$ sang $y$ với phần thưởng $0$ rồi kết thúc với phần thưởng $0$; sáu lượt bắt đầu tại $y$ rồi kết thúc với phần thưởng $1$; một lượt bắt đầu tại $y$ rồi kết thúc với phần thưởng $0$. TD(0) là dạng hàm giá trị trạng thái của :eqref:`eq_td_error` khi bỏ toán tử cực đại: $V(s) \leftarrow V(s) + \alpha \big(r + \gamma V(s') - V(s)\big)$.
    1. Hãy tính ước lượng Monte Carlo của $V(x)$ và $V(y)$ từ batch trên, đồng thời tìm các giá trị mà TD(0) hội tụ tới khi phát lại batch đó lặp đi lặp lại nhiều lần với cỡ bước nhỏ.
    1. Cặp ước lượng nào có tổng bình phương sai số nhỏ hơn trên tám lợi tức thực tế đã quan sát trong batch?
    1. Hãy ước lượng các xác suất chuyển tiếp và phần thưởng kỳ vọng của quá trình bằng phép đếm tần suất rồi giải chính xác phương trình Bellman của nó. Nghiệm thu được trùng với cặp ước lượng nào trong hai cặp trên?
    1. Bạn kỳ vọng cặp ước lượng nào sẽ dự báo lợi tức của các lượt chạy tương lai xuất phát từ $x$ tốt hơn, và dự báo ấy dựa trên giả định nào về bản chất quá trình?

    *Phỏng theo Richard S. Sutton và Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Ví dụ 6.4.*
   :exlabel:`ex_qlearning-batch-td-monte-carlo`

<!--en:c788c1fe-->
1. **Cắt ngang bị đánh đồng với kết thúc tự nhiên.** Xét một tác vụ chỉ gồm một trạng thái và một hành động, trả phần thưởng $1$ ở mọi bước và không bao giờ tự kết thúc. Một giới hạn thời gian cắt ngang mọi lượt chơi sau $H$ bước giống như cách `FrozenLake-v1` dừng sau $100$ bước. Một bản lập trình mắc lỗi đã che mặt nạ số hạng tự nâng bằng `terminated or truncated` thay vì chỉ dùng `terminated`.
    1. Với cỡ bước giảm dần, ước lượng hội tụ về giá trị mà tại đó tổng cập nhật kỳ vọng qua $H$ bước chuyển tiếp của một lượt triệt tiêu. Hãy tìm giá trị hội tụ này theo $\gamma$ và $H$, rồi đối chiếu với giá trị đúng $1/(1 - \gamma)$ tại $\gamma = 0.95$ và $H = 100$. Bản lập trình mắc lỗi kia thực chất đang ngầm sử dụng hệ số chiết khấu hiệu dụng bằng bao nhiêu?
    1. Ngược lại, giả sử giới hạn thời gian là quy định nội tại của tác vụ sao cho lợi tức thực sự chấm dứt sau $H$ bước. Hãy chỉ ra rằng không một con số đơn lẻ nào có thể làm giá trị đúng cho trạng thái đó. Hãy ghép thêm số bước còn lại $h$ vào trạng thái giống bài tập :exref:`ex_mdp-time-limits` của :numref:`sec_mdp`, tìm giá trị của từng trạng thái mở rộng $(s, h)$ và chứng minh rằng khi đó mặt nạ `terminated or truncated` lại hoàn toàn chính xác.
   :exlabel:`ex_qlearning-truncation-termination`

<!--en:221a3720-->
1. **SARSA tham lam và Q-learning.** SARSA thay toán tử cực đại trong :eqref:`eq_td_error` bằng giá trị của hành động $a'$ do chính sách hành vi chọn tại $s'$ như trong :eqref:`eq_qlearning_sarsa`. Một bản lập trình chọn sẵn $a'$ trước khi cập nhật $Q(s, a)$ rồi thực thi đúng hành động $a'$ đó ở bước kế tiếp. Giả sử cả hai phương pháp đều chọn hành động hoàn toàn tham lam trên bảng hiện hành của mình và phá thế hòa theo cùng một quy tắc cố định. Khi đó SARSA và Q-learning có trở thành cùng một thuật toán – đưa ra cùng lựa chọn hành động và cùng phép cập nhật – hay không? Nếu hai thuật toán khác nhau, hãy dựng một bước chuyển tiếp trên mặt hồ băng êm cùng các giá trị bảng cụ thể sao cho hai phương pháp chọn hai hành động khác nhau ở bước kế tiếp.

    *Phỏng theo Richard S. Sutton và Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Bài tập 6.12.*
   :exlabel:`ex_qlearning-greedy-sarsa`

<!--en:61ee3bbd-->
1. [code] **Phản ví dụ lấy mẫu kép.** ● Hãy dựng một MDP ba trạng thái trong đó mỗi trạng thái chỉ có một hành động duy nhất. Từ trạng thái $s$, hành động trả phần thưởng $0$ và chuyển sang $u_1$ hoặc $u_2$ với xác suất $1/2$ cho mỗi nhánh. Từ $u_1$, hành động trả thưởng $1$ rồi kết thúc; từ $u_2$, hành động trả thưởng $0$ rồi kết thúc. Ký hiệu ba ô trong bảng là $Q(s)$, $Q(u_1)$ và $Q(u_2)$.
    1. Hãy lấy đạo hàm một số hạng của hàm mục tiêu lấy mẫu trong :eqref:`q_learning_optimization_problem` theo các phần tử của bảng. Những ô nào có đạo hàm khác không, và phép cập nhật bán gradient trong :eqref:`eq_td_error` đã vứt bỏ đạo hàm nào trong số đó?
    1. Hãy viết tường minh nghiệm đúng $Q^*$ cho cả ba ô.
    1. Với phân phối $d$ đều trên cả ba cặp, hãy viết tường minh hàm mục tiêu quần thể trong :eqref:`eq_double_sampling` và tìm điểm cực tiểu dưới dạng nghiệm đóng theo $\gamma$. Điểm cực tiểu này làm méo lệch những ô nào so với $Q^*$ và lệch theo chiều nào?
    1. Hãy ghé thăm ba cặp với tần suất ngang nhau và chạy với cỡ bước giảm dần cả phép cập nhật bán gradient lẫn thuật toán hạ gradient ngẫu nhiên dùng đạo hàm đầy đủ ở ý (a). Hãy xác nhận mỗi phương pháp hội tụ về đúng điểm lý thuyết đã dự báo tại các ý (b) và (c).
    1. Giả sử bộ mô phỏng cho phép đặt lại trạng thái về đúng $s$ sao cho mỗi lần ghé thăm $s$ sinh ra được hai trạng thái kế tiếp độc lập. Hãy dùng một mẫu để tính mục tiêu và mẫu kia để tính đạo hàm ở ý (a). Hãy chứng minh gradient ngẫu nhiên thu được là ước lượng không chệch cho gradient của bình phương phần dư Bellman, và kiểm chứng bằng mô phỏng rằng nó hội tụ chuẩn xác về $Q^*$.
   :exlabel:`ex_qlearning-double-sampling-counterexample`

<!--en:ab077ea7-->
1. [code] **Cỡ bước dưới ngân sách mẫu hữu hạn.** ● Mục này đã so sánh cỡ bước hằng số với họ lịch giảm $\alpha = 1/(1 + c\, n)$ ứng với $c = 0.1$ và $c = 1$, trong đó $n$ đếm số lần ghé thăm ô bảng tính cả lần hiện tại. Để phân tích giải tích, hãy coi dòng mục tiêu mà một ô nhận vào là các mẫu rút độc lập có cùng kỳ vọng $m$ và phương sai $\sigma^2$.
    1. Với $\alpha$ hằng số, hãy tìm phương sai giới hạn của ước lượng sau nhiều lần cập nhật. Hãy tính giá trị số tại $\alpha = 0.9$ cho ô $Q(s_0, \textrm{left})$ khi lấy mục tiêu là $r + \gamma V^*(s')$ với $s'$ rút từ `mdp.P[0, a0]` cùng `V_star` của mục này, rồi đối chiếu độ lệch chuẩn thu được với độ trải rộng của các ước lượng cỡ bước hằng số cuối kỳ quanh giá trị chính xác $0.180$ đã in trong bài. Giả định nào của mô hình phân tích bị vi phạm tại ô này, và phần độ trải rộng dôi thêm kia bắt nguồn từ đâu?
    1. Với $c = 1$, hãy biểu diễn ước lượng sau $n$ lần ghé thăm thành tổng có trọng số của giá trị khởi tạo ban đầu và $n$ mục tiêu. Giá trị khởi tạo bằng không mang trọng số bao nhiêu?
    1. Với $c$ tổng quát, hãy viết trọng số của mục tiêu thứ $k$ sau $n$ lần ghé thăm dưới dạng một tích số, rồi so sánh logarit của tích đó với một tích phân để chứng minh trọng số tăng theo quy luật $k^{1/c - 1}$ theo $k$ khi $k \leq n$ lớn. Lựa chọn $c = 0.1$ đối xử thế nào với các mục tiêu thuở ban đầu vốn tính từ chiếc bảng chưa chính xác?
    1. Hãy quét $c \in \{0.01, 0.03, 0.1, 0.3, 1\}$ trên mặt hồ băng trơn với năm hạt giống cho mỗi giá trị, rồi vẽ theo $c$ cả sai số cuối kỳ $|\hat{Q}(s_0, \textrm{left}) - Q^*(s_0, \textrm{left})|$ lẫn sai số chuẩn cực đại $\|\hat{Q} - Q^*\|_\infty$ trên toàn bảng. Hãy dùng kết quả các ý (a) và (c) để giải thích hình dạng các đường cong. Hai thước đo sai số trên có chọn cùng một giá trị $c$ tối ưu hay không?
   :exlabel:`ex_qlearning-step-sizes`

<!--en:0467eb2c-->
1. [code] **Đối chiếu số mẫu với số phép cập nhật ngược.** ● Lấy `Q_star` làm mốc chân lý.
    1. Hãy ghi lại $\|\hat{Q} - Q^*\|_\infty$ sau mỗi lượt chơi của `q_learning` trên mặt hồ băng trơn và vẽ đồ thị theo tổng số bước môi trường được kiểm đếm trong sổ cái `visits`. Trên cùng hệ trục, hãy vẽ sai số của thuật toán lặp giá trị với $Q_k$ = `mdp.backup` tác động lên nghiệm lặp thứ $k$ của `d2l.value_iteration` theo tổng số phép cập nhật ngược Bellman (mỗi lượt quét gồm $64$ phép cập nhật). Thuật toán lặp giá trị cần bao nhiêu phép cập nhật ngược để đạt tới mức sai số mà Q-learning đạt được sau $4000$ lượt chơi?
    1. Hãy chạy `q_learning` trên `Counts(env)`, rồi lần lượt sau $100$, $400$, $1000$ và $4000$ lượt chơi hãy giải `learned_model` bằng `d2l.value_iteration` giống như trong bài. Vẽ bổ sung sai số giá trị hành động của mô hình ước lượng lên cùng đồ thị tại các mốc số bước môi trường tương ứng. Mô hình ước lượng cần bao nhiêu bước môi trường để chạm mức sai số của Q-learning sau $4000$ lượt chơi, và mỗi lần giải mô hình tiêu tốn bao nhiêu phép cập nhật ngược?
    1. Lặp giá trị tiêu thụ phép cập nhật ngược trên mô hình, Q-learning tiêu thụ bước tương tác môi trường, còn mô hình ước lượng ở ý (b) tiêu thụ cả hai. Giả sử một bước tương tác môi trường tốn chi phí tính toán tương đương $b$ phép cập nhật ngược. Từ số liệu đo được, hãy xác định miền giá trị của $b$ mà trên đó từng phương pháp trong ba phương pháp chạm tới mức sai số của Q-learning sau $4000$ lượt với tổng chi phí thấp nhất. Những phương pháp nào vẫn khả dụng đối với một tác nhân không được phép đọc trực tiếp hạt nhân chuyển tiếp?
   :exlabel:`ex_qlearning-samples-backups`

<!--en:631dde7a-->
1. [code] **Độ chệch cực đại hóa trên tác vụ hai trạng thái.** ● Mọi lượt chơi đều xuất phát từ trạng thái $s_0$ gồm hai hành động: *phải* kết thúc ngay với phần thưởng $0$, còn *trái* đi sang trạng thái $s_1$ với phần thưởng $0$. Tại $s_1$, mỗi hành động trong $m$ hành động đều kết thúc ngay với phần thưởng rút từ phân phối $\mathcal{N}(-0.1, 1)$, nên rẽ sang *trái* rõ ràng là một lựa chọn sai lầm. Sử dụng $\gamma = 1$, cỡ bước hằng số $\alpha = 0.1$, bảng khởi tạo bằng không và `epsilon_greedy` với $\epsilon = 0.1$.
    1. Hãy lập trình Q-learning dạng bảng ứng với $m = 10$, rồi vẽ theo chỉ số lượt chơi tỷ phần các lượt chạy chọn đi sang *trái* tại $s_0$ lấy trung bình qua $1000$ lượt chạy độc lập, mỗi lượt gồm $300$ lượt chơi. Một tác nhân $\epsilon$-tham lam hành động trực tiếp trên $Q^*$ sẽ chọn *trái* với tỷ phần bao nhiêu?
    1. Thuật toán Q-learning kép :cite:`vanHasselt.2010` duy trì hai bảng $Q_1$ và $Q_2$, chọn hành động $\epsilon$-tham lam trên tổng $Q_1 + Q_2$ và tung một đồng xu cân bằng ở mỗi bước chuyển tiếp. Nếu ra mặt ngửa thì cập nhật
       $$Q_1(s, a) \leftarrow Q_1(s, a) + \alpha \big( r + \gamma\, Q_2(s', \mathrm{argmax}_{a'} Q_1(s', a')) - Q_1(s, a) \big),$$
       còn nếu ra mặt sấp thì thực hiện cùng công thức cập nhật nhưng hoán đổi vai trò hai bảng cho nhau. Hãy vẽ thêm đường cong của Q-learning kép lên cùng đồ thị.
    1. Mọi phần thưởng có thể chạm tới sau khi rẽ *trái* đều có kỳ vọng âm. Hãy giải thích vì sao ước lượng $Q(s_0, \textrm{left})$ của Q-learning vẫn vọt lên mang giá trị dương. Hãy dự đoán đường cong Q-learning sẽ thay đổi ra sao khi $m = 1$ và khi $m = 100$ rồi chạy kiểm chứng. Ở trường hợp $m = 100$, phần nào của hiệu ứng bắt nguồn từ các ước lượng mang nhiễu, và phần nào bắt nguồn từ những hành động chưa từng được thử?

    *Phỏng theo Richard S. Sutton và Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Ví dụ 6.7.*
   :exlabel:`ex_qlearning-maximization-bias`

<!--en:1eaf2b87-->
1. [code] **SARSA và Q-learning bên bờ vực.** ● Trong môi trường `CliffWalking-v1`, tác nhân băng qua lưới kích thước $4 \times 12$ từ ô góc dưới bên trái sang ô góc dưới bên phải. Mỗi bước đi chịu phần thưởng $-1$, riêng bước hụt chân xuống vách vực chạy dọc theo cạnh dưới cùng chịu phạt $-100$ và đưa tác nhân quay về ô xuất phát. Sử dụng $\gamma = 1$, cỡ bước hằng số $\alpha = 0.5$ và hệ số khám phá hằng số $\epsilon = 0.1$.
    1. Hãy viết hàm `sarsa` phỏng theo `q_learning`: chọn sẵn hành động kế tiếp $a'$ bằng `d2l.epsilon_greedy` trước khi cập nhật, đưa hành động đó vào mục tiêu của :eqref:`eq_qlearning_sarsa` rồi thực thi nó ở bước tiếp theo. Huấn luyện cả hai phương pháp trong $500$ lượt chơi qua mười hạt giống và vẽ đồ thị lợi tức theo từng lượt chơi.
    1. Lần theo chính sách tham lam trích từ bảng cuối cùng của mỗi phương pháp kể từ ô xuất phát. Mỗi phương pháp học được lộ trình nào và lộ trình đó dài bao nhiêu bước? Trong suốt quá trình đang học, phương pháp nào thu về nhiều tổng phần thưởng hơn, và vì sao hai câu trả lời lại trái ngược nhau?
    1. Hãy cho $\epsilon$ giảm dần về không theo tiến trình huấn luyện. Điều gì xảy ra với hai lộ trình học được, và ở giới hạn mỗi phương pháp hội tụ về những giá trị nào?

    *Phỏng theo Richard S. Sutton và Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Ví dụ 6.6.*
   :exlabel:`ex_qlearning-cliff-walking`

<!--en:f8c6172a-->
[Thảo luận](https://d2l.discourse.group/t/36797)

<!--en:356fdf80-->
Học sai phân thời gian<br>**cập nhật ngược lấy mẫu · Q-learning và SARSA · độ chệch lấy mẫu kép · cỡ bước Robbins–Monro · độ chệch cực đại hóa · lập kế hoạch tương đương chắc chắn**

<!--en:2f1f4b17-->
::: {.slide title="Học cách hành động mà không cần bảng chuyển tiếp P"}

<!--en:b0445376-->
[Động lực và mô hình tư duy]{.kicker}

<!--en:0ab460ad-->
Quy hoạch động lấy tổng qua mọi nhánh trượt khả dĩ nhờ biết sẵn tensor $P(s' \mid s, a)$, trong khi tác nhân đứng trên mặt hồ chưa biết chỉ quan sát được duy nhất một bước chuyển tiếp thực tế ở mỗi nhịp:

<!--en:13ec2826-->
- **Thực tế một mẫu đơn lẻ:** Ra lệnh đi *xuống* tại ô 9 chỉ trả về một mẫu rút $(r, s')$ từ môi trường chứ không bao giờ cho biết phân phối đầy đủ $(1/3, 1/3, 1/3)$ trên các ô 8, 13 và 10.

<!--en:fe810973-->
- **Xấp xỉ ngẫu nhiên:** Sutton (1988) và Watkins (1989) thay kỳ vọng chính xác trong phép cập nhật Bellman bằng trạng thái kế tiếp đơn lẻ vừa quan sát được rồi nhích một bước giảm chấn nhỏ $\alpha$ về phía đó.

<!--en:d826ecad-->
::: {.slide title="Vì sao điều khiển không dùng mô hình phải học giá trị hành động Q"}

<!--en:1825611e-->
[Giá trị trạng thái so với giá trị hành động]{.kicker}

<!--en:498c3c69-->
- **Vì sao không thể lấy mẫu $V^*(s)$:** Trong $\max_a \mathbb{E}_{s'}[r + \gamma V(s')]$, toán tử $\max_a$ nằm *bên ngoài* kỳ vọng.

<!--en:28382a73-->
- **Vì sao có thể lấy mẫu $Q^*(s, a)$:** Với $(s, a)$ cố định, $\mathbb{E}_{s'}$ nằm *bên ngoài* $\max_{a'} Q(s', a')$, biến $r + \gamma \max_{a'} Q(s', a')$ thành mẫu không chệch của $(\mathcal{T}Q)(s, a)$.

<!--en:fafe2110-->
::: {.slide title="Từ cập nhật Bellman chính xác đến mục tiêu lấy mẫu"}

<!--en:ecb9103a-->
[Phép cập nhật ngược Q-learning]{.kicker}

<!--en:0ba3b488-->
Phần (c) đối chiếu với phần (d) cho thấy cách Q-learning thay trung bình môi trường bằng bước chuyển tiếp đơn lẻ quan sát được trong khi giữ nguyên phép cực đại hóa tham lam tại trạng thái kế tiếp $s'$:

<!--en:6aa19915-->
- **Sai số sai phân thời gian (TD) $\delta_t$:** Đo độ chênh giữa mục tiêu tự nâng một bước $y_t = r_t + \gamma \max_{a'} Q(s_{t+1}, a')$ và ước lượng hiện tại $Q(s_t, a_t)$.

<!--en:c732830b-->
::: {.slide title="Tự nâng so với ước lượng Monte Carlo"}

<!--en:eb86dc8c-->
[Đánh đổi độ chệch–phương sai trong mục tiêu giá trị]{.kicker}

<!--en:b7bc5ff4-->
- **Mục tiêu Monte Carlo ($R_t = \sum_{k \geq 0} \gamma^k r_{t+k}$):** Phải chờ hết lượt chơi; không chệch đối với $Q^{\pi_e}$ của chính sách hành vi nhưng tích tụ phương sai chuyển tiếp lớn dọc suốt phần đuôi lượt chơi.

<!--en:6f880448-->
- **Mục tiêu TD một bước ($y_t = r_t + \gamma \max_{a'} Q(s_{t+1}, a')$):** Cập nhật trực tuyến ngay sau từng bước chuyển tiếp với phương sai một bước thấp, đổi nhiễu đuôi lấy độ chệch hiện thời của bảng đồng thời ước lượng $Q^*$ ngoài chính sách.

<!--en:c7041c83-->
::: {.slide title="Lần theo dòng chảy ngược của giá trị qua các lần ghé thăm"}

<!--en:5111126b-->
[Ví dụ tính tay từng bước]{.kicker}

<!--en:c1eba7bf-->
- **Lần đầu vào đích ($14 \xrightarrow{\textrm{right}} 15$):** Mục tiêu kết thúc $y = 1$ cập nhật $Q(14, \textrm{right}) \leftarrow 0.500$.

<!--en:7076647d-->
- **Bước vào ô 14 ($13 \xrightarrow{\textrm{right}} 14$):** Tự nâng $y = 0.95(0.500) = 0.475$, gán $Q(13, \textrm{right}) \leftarrow 0.238$.

<!--en:cefdc94f-->
- **Trượt sang ô 10 chưa thăm ($14 \xrightarrow{\textrm{right}} 10$):** Mục tiêu $y = 0$ kéo $Q(14, \textrm{right}) \leftarrow 0.250$, cho thấy lý do $\alpha_n$ buộc phải giảm dần.

<!--en:1f050bb8-->
::: {.slide title="Vì sao Q-learning là bán gradient chứ không phải bình phương tối thiểu"}

<!--en:d229612b-->
[Bài toán lấy mẫu kép]{.kicker}

<!--en:9733aff9-->
- **Vì sao gradient đầy đủ trên $\delta^2$ thất bại (Baird, 1995):** Cực tiểu hóa $\delta_i^2$ thực nghiệm vô tình phạt cả phương sai chuyển tiếp $\textrm{Var}(y \mid s, a)$, kéo giá trị các nhánh ngẫu nhiên $Q(u_1), Q(u_2)$ xích lại gần nhau.

<!--en:bff111d8-->
- **Cách khắc phục bán gradient:** Giữ cố định $y_i = r_i + \gamma \max_{a'} Q(s_i', a')$ trong bước cập nhật để $\mathbb{E}[\delta \mid s, a] = (\mathcal{T}Q)(s, a) - Q(s, a)$.

<!--en:91a7e54a-->
::: {.slide title="Cỡ bước Robbins–Monro và sự hội tụ"}

<!--en:92092676-->
[Triệt tiêu nhiễu chuyển tiếp qua lấy trung bình]{.kicker}

<!--en:d74843d6-->
Ở lần ghé thăm thứ $n$ tại cặp $(s, a)$, đặt $\alpha_n = 1/n$ tính đúng trung bình mẫu của các mục tiêu; tổng quát hơn, Robbins và Monro (1951) yêu cầu:

<!--en:d593e228-->
- **Định lý hội tụ tiệm cận (Watkins và Dayan, 1992):** Trong MDP hữu hạn với $\gamma < 1$, nếu mọi cặp $(s, a)$ được thăm vô hạn lần và $\alpha_n(s, a)$ thỏa mãn Robbins–Monro thì $Q_n \to Q^*$ với xác suất $1$.

<!--en:9bf2ec86-->
- **Cạm bẫy ngân sách hữu hạn của $\alpha_n = 1/n$:** Đánh trọng số ngang nhau khiến các mục tiêu đầu kỳ (tự nâng khi $Q$ hầu như toàn số không) nặng ngang mục tiêu cuối kỳ, đòi hỏi số bước cập nhật tăng theo hàm mũ của $1/(1-\gamma)$ (Even-Dar và Mansour, 2003).

<!--en:debee8b2-->
- **Lịch mặc định trọng số đa thức:** Lịch $\alpha_n = 1/(1 + 0.1\,n)$ vẫn thỏa mãn Robbins–Monro trong khi đánh trọng số mục tiêu thứ $k$ tỷ lệ với $\approx k^9$, nhanh chóng quên đi các mục tiêu không ban đầu.

<!--en:b0f73b5f-->
::: {.slide title="Chỉ che mặt nạ tự nâng khi kết thúc thực sự"}

<!--en:8f52446a-->
[Xử lý đúng điểm cuối lượt chơi]{.kicker}

<!--en:a1f09f98-->
Khi bước chuyển tiếp đáp xuống $s'$, ta bắt buộc phải triệt tiêu số hạng tự nâng $\max_{a'} Q(s', a')$ khi kết thúc vật lý (`terminated=True`) nhưng phải giữ nguyên nó khi hết giờ (`truncated=True`):

<!--en:0290dce9-->
- **Hố băng và ô đích kết thúc:** Có lợi tức tương lai bằng không, nên `(1 - terminated)` che bỏ `Q[s_next].max()`.

<!--en:74bd13bc-->
- **Giới hạn thời gian 100 bước:** Ngắt quá trình ghi ngay trên mặt băng còn đi tiếp được; che mặt nạ theo `truncated` sẽ kéo sai các giá trị gần bước 100 về không.

<!--en:c66251ee-->
::: {.slide title="Chính sách hành vi epsilon-tham lam có phá thế hòa"}

<!--en:1d01f36f-->
[Đảm bảo mọi cặp đều được thử]{.kicker}

<!--en:69ef0087-->
Để ngăn phép chọn tham lam bị kẹt cứng trên bảng không chưa thăm hoặc bỏ qua vĩnh viễn một hành động bị đánh giá thấp, chính sách hành vi $\pi_e$ khám phá với xác suất $\epsilon$:

<!--en:2ae3818e-->
- **Vì sao phá thế hòa ngẫu nhiên là thiết yếu:** Trên bảng toàn số không, `np.argmax` luôn trả về tất định chỉ số `0` (*trái*), trong khi phá thế hòa ngẫu nhiên đều giúp khám phá ngay cả khi $\epsilon$ nhỏ.

<!--en:76759ca2-->
::: {.slide title="Vòng lặp huấn luyện Q-learning dạng bảng"}

<!--en:908271a0-->
[Lập trình gọn bằng NumPy]{.kicker}

<!--en:fcfdcd06-->
`q_learning` giảm tuyến tính $\epsilon$ từ $1.0$ xuống $0.05$ trong nửa đầu quá trình huấn luyện và co giãn cỡ bước của từng cặp theo số lần ghé thăm `visits[s, a]`:

<!--en:30342af8-->
- **Số học chỉ số thuần túy:** Mỗi bước môi trường cập nhật đúng một ô bảng `Q[s, a]` với thời gian $O(|\mathcal{A}|)$ chỉ từ bộ `(s, a, r, s_next, terminated)`.

<!--en:46ea1a8f-->
::: {.slide title="Vì sao đường cong huấn luyện đi ngang gần mức 0.50"}

<!--en:2b4e4bb4-->
[Lợi tức hành vi so với đánh giá tham lam]{.kicker}

<!--en:4e6e9d05-->
Qua 5 hạt giống gồm $4{,}000$ lượt chơi trên FrozenLake băng trơn, trung bình trượt 200 lượt của lợi tức huấn luyện leo dần rồi đi ngang gần mức $0.50$:

<!--en:ded4fb6a-->
- **Đường cong thực sự đo đại lượng nào:** Lợi tức huấn luyện chấm điểm *chính sách hành vi* $\pi_e$, vốn vẫn chọn ngẫu nhiên một bước trong mỗi hai mươi bước ($\epsilon = 0.05$) sau lượt $2{,}000$.

<!--en:c3220adb-->
- **Thuế khám phá:** Ngay cả chính sách tối ưu chính xác $\pi^*$, khi bị buộc hành động ngẫu nhiên ở mức $\epsilon = 0.05$, cũng bị tụt tỷ lệ thành công trong 100 bước từ **$73.0\%$ xuống còn $53.7\%$**.

<!--en:0a8bd8c1-->
::: {.slide title="Chấm điểm bảng học được so với V* và Q* chính xác"}

<!--en:7d16f0b2-->
[Đánh giá chính xác trên mô hình]{.kicker}

<!--en:12205e5f-->
Đánh giá các chính sách tham lam học được $\mathrm{argmax}_a \hat{Q}(s, a)$ ở $\epsilon = 0$ bằng đánh giá chính sách chính xác cho thấy mọi hạt giống đều khôi phục được chính sách tối ưu:

<!--en:4a420ff4-->
- **Độ tiếc nuối tham lam bằng không:** Mọi hạt giống đều đạt độ tiếc nuối $0.000$ dưới $Q^*$ và trọn vẹn tỷ lệ thành công **$73.0\%$** sau trung vị $\approx 96{,}000$ bước môi trường.

<!--en:f5b9cabf-->
- **Sai số bất đối xứng:** Giá trị trạng thái $\max_a \hat{Q}(s, a)$ khớp $V^*$ trong phạm vi $0.03$, trong khi các ô hành động dưới tối ưu có sai số lớn hơn ($0.05$–$0.17$) vì chỉ được ghé thăm trong các bước khám phá ngẫu nhiên.

<!--en:f11a23a3-->
::: {.slide title="Bảng Q học được so với lặp giá trị chính xác"}

<!--en:775e9956-->
[Trực quan hóa chính sách tham lam]{.kicker}

<!--en:0263a7de-->
Đối chiếu các giá trị học được $\max_a \hat{Q}(s, a)$ cùng mũi tên lệnh tham lam của hạt giống 0 với thuật toán lặp giá trị chính xác xác nhận chiến lược né trượt:

<!--en:7e587962-->
- **Phá thế hòa chính xác tại ô 6:** Hạt giống 0 ra lệnh sang *phải* (`>`) ở ô 6 trong khi lặp giá trị chọn sang *trái* (`<`); cả hai hành động đều có $Q^*(6, \textrm{left}) = Q^*(6, \textrm{right})$ như nhau và cùng mức rủi ro rơi hố $1/3$.

<!--en:2ec0fa29-->
::: {.slide title="Lịch cỡ bước trên băng êm so với băng trơn" layout="tight"}

<!--en:6ba35433-->
[Động lực hội tụ dưới ngân sách hữu hạn]{.kicker}

<!--en:f553becf-->
Trên băng êm tất định, mục tiêu có phương sai chuyển tiếp bằng không nên $\alpha = 0.9$ hằng số giải xong mặt hồ sau $3{,}500$ bước; trên băng trơn, theo dõi $Q(s_0, \textrm{left})$ so với $Q^*(s_0, \textrm{left}) = 0.180$ tách biệt rõ ba lịch cỡ bước:

<!--en:05564744-->
- **Hằng số $\alpha = 0.9$:** Không bao giờ hội tụ, dao động dữ dội trong khoảng từ $0.05$ đến $0.25+$ theo từng cú trượt riêng lẻ.

<!--en:f1846d16-->
- **Trung bình mẫu $1/(1+n)$:** Bị giam dưới mức $0.03$ vì các mục tiêu không đầu kỳ vẫn giữ nguyên trọng số $1/n$.

<!--en:439d7d74-->
- **Mặc định $1/(1+0.1n)$:** Giảm đủ chậm để quên đi các số không ban đầu và hội tụ sát $0.180$.

<!--en:39b3f45a-->
::: {.slide title="Q-learning ngoài chính sách so với SARSA theo chính sách"}

<!--en:1e9febfa-->
[Chính sách mục tiêu so với chính sách hành vi]{.kicker}

<!--en:39bc8a82-->
- **Ngoài chính sách (Q-learning):** Học $Q^*$ của chính sách mục tiêu tham lam bất kể chính sách hành vi nào đã sinh ra $(s, a, r, s')$.

<!--en:41d76097-->
- **Theo chính sách (SARSA):** Tự nâng từ hành động $a' \sim \pi_e(\cdot \mid s')$ thực sự được chọn ở bước kế tiếp, hội tụ về $Q^{\pi_e}$.

<!--en:a95a8b96-->
::: {.slide title="Độ chệch cực đại hóa và Q-learning kép"}

<!--en:a0420b05-->
[Vì sao cực đại trên ước lượng nhiễu bị vọt lố]{.kicker}

<!--en:6445e5cf-->
Trên đường theo dõi cỡ bước của $Q(s_0, \textrm{left})$ ở trên, phép cập nhật chính xác từ không tiến đơn điệu từ dưới lên $0.180$, thế nhưng Q-learning lại vọt lố lên mức $0.22$–$0.33$ trong khoảng giữa lượt 500 và lượt 1500:

<!--en:d0e3f35c-->
- **Bất đẳng thức Jensen trên hàm $\max$:** Lấy cực đại trên các ước lượng mang nhiễu luôn chọn trúng hành động nào đang có sai số ước lượng dương, làm chệch lên mọi mục tiêu tự nâng.

<!--en:2faf54a9-->
- **Q-learning kép (van Hasselt, 2010):** Duy trì hai bảng độc lập $\hat{Q}_A$ và $\hat{Q}_B$, dùng $\hat{Q}_A$ để chọn $a^* = \mathrm{argmax}_{a'} \hat{Q}_A(s', a')$ và dùng $\hat{Q}_B(s', a^*)$ để định giá mục tiêu, giúp triệt tiêu độ chệch cực đại hóa hướng lên.

<!--en:f9a73ce6-->
::: {.slide title="Lập kế hoạch tương đương chắc chắn trên mô hình học được"}

<!--en:afa21842-->
[Hiệu quả mẫu: không dùng mô hình so với dựa trên mô hình]{.kicker}

<!--en:5290c04b-->
Thay vì vứt bỏ từng bước chuyển tiếp $(s, a, r, s')$ ngay sau một bước TD, ta có thể kiểm đếm tần suất chuyển tiếp thực nghiệm $N(s, a, s')$ thành $\hat{P}(s' \mid s, a) = N(s, a, s')/N(s, a)$ rồi chạy lặp giá trị trên $(\hat{P}, \hat{r})$:

<!--en:5cac4c79-->
- **Lan truyền toàn cục so với cục bộ:** Ở mức 500 lượt chơi ($\approx 10{,}000$ bước), lập kế hoạch trên $\hat{P}$ đạt tỷ lệ thành công trung vị $63.9\%$ so với $48.6\%$ của Q-learning vì lặp giá trị quét phần thưởng lan qua toàn bộ các bước chuyển tiếp đã ghi nhận cùng một lúc.

<!--en:7cd8a964-->
::: {.slide title="Kiểm tra khái niệm: điều khiển sai phân thời gian"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:9da0f1b0-->
Kiểm tra mức độ nắm vững về cập nhật TD, cỡ bước và mô hình thực nghiệm:

<!--en:d5a2d7fa-->
1. **Tính tay bước TD:** Giả sử $Q(14, \textrm{right}) = 0.25$ và ở lần ghé thăm kế tiếp lệnh sang *phải* trượt thẳng vào ô đích kết thúc ($r = 1$). Với $\alpha = 0.5$, sai số TD $\delta$ và giá trị mới của ô bảng bằng bao nhiêu?

<!--en:9c0deb6d-->
2. **Điều kiện Robbins–Monro:** Vì sao $\alpha_n = 1/(1 + n)$ thỏa mãn định lý hội tụ Robbins–Monro nhưng lại hoạt động rất kém sau $4{,}000$ lượt chơi trên FrozenLake băng trơn?

<!--en:7f8b737e-->
3. **Cạm bẫy dựa trên mô hình:** Trong lập kế hoạch tương đương chắc chắn, hạt nhân thực nghiệm $\hat{P}$ ngầm giả định điều gì về một cặp trạng thái–hành động $(s, a)$ mới được thử đúng một lần và tình cờ trượt xuống hố?

<!--en:557b98b6-->
**Đáp án:**

<!--en:a6beb8c3-->
1. Vì ô đích là trạng thái kết thúc nên mục tiêu bằng $y = 1.0$, sai số TD là $\delta = 1.0 - 0.25 = +0.75$, và $Q(14, \textrm{right}) \leftarrow 0.25 + 0.5(0.75) = 0.625$.

<!--en:ba413a81-->
2. Lịch $\alpha_n = 1/(1+n)$ đánh trọng số mọi mục tiêu ngang nhau (trung bình mẫu $1/n$); vì các mục tiêu buổi đầu được tự nâng từ bảng toàn số không nên cần số lần ghé thăm tăng theo hàm mũ của $1/(1-\gamma) = 20$ mới gột sạch các số không đó.

<!--en:c37e56e5-->
3. Với $N(s, a) = 1$, $\hat{P}(\textrm{hole} \mid s, a) = 1/1 = 1.0$; bộ lập kế hoạch tin tuyệt đối vào ước lượng thực nghiệm và coi $(s, a)$ là con đường chắc chắn rơi xuống hố cho tới khi bước khám phá ép thử lại lần nữa.

<!--en:492b4da4-->
::: {.slide title="Tóm tắt: điều khiển dạng bảng không dùng mô hình và dựa trên mô hình"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:59a03092-->
| Phương pháp | Mục tiêu / quy tắc cập nhật | Loại chính sách và đặc tính cốt lõi |

<!--en:1868d39f-->
| **Monte Carlo** | $Q(s_t, a_t) \leftarrow Q + \alpha(R_t - Q(s_t, a_t))$ | Mục tiêu không chệch; phương sai cao dọc suốt phần đuôi lượt chơi |

<!--en:b285a5c7-->
| **SARSA** | $Q(s, a) \leftarrow Q + \alpha(r + \gamma Q(s', a') - Q(s, a))$ | TD theo chính sách; học $Q^{\pi_e}$ bao gồm cả rủi ro khám phá |

<!--en:7bc3bc82-->
| **Q-learning** | $Q(s, a) \leftarrow Q + \alpha(r + \gamma \max_{a'} Q(s', a') - Q(s, a))$ | TD bán gradient ngoài chính sách; hội tụ về $Q^*$ dưới điều kiện Robbins–Monro |

<!--en:e037837b-->
| **Q-learning kép** | $y = r + \gamma Q_B(s', \mathrm{argmax}_{a'} Q_A(s', a'))$ | Tách rời khâu chọn hành động khỏi khâu định giá để khử độ chệch cực đại |

<!--en:d03f4730-->
| **Lập kế hoạch thực nghiệm** | Giải $V = \mathcal{T}_{\hat{P}, \hat{r}} V$ trên $\hat{P} = N(s,a,s')/N(s,a)$ | Hiệu quả mẫu cao; tốn bộ nhớ lưu mô hình $O(|\mathcal{S}|^2|\mathcal{A}|)$ |
