<!--en:2f930a8b-->
# Học tăng cường ngoại tuyến

<!--en:0cc7f509-->
Mọi phương pháp từ đầu chương đến giờ đều có quyền thử nghiệm thực tế. Khi Q-learning lỡ ước lượng quá cao một hành động, sớm muộn tác nhân cũng chọn thử hành động đó, chứng kiến kết quả thật rồi sửa lại bảng giá trị; bộ lập kế hoạch ở :numref:`sec_model_based` cũng chỉ tin mô hình học được quanh những trạng thái mà các lượt chạy của nó từng đi qua, và thu thập thêm lượt mới bất cứ khi nào cần. Bây giờ giả sử không còn lượt tương tác mới nào nữa. Bệnh viện lưu hồ sơ điều trị suốt nhiều năm nhưng không thể đem bệnh nhân ra thử nghiệm ngẫu nhiên. Doanh nghiệp nắm nhật ký của hệ thống gợi ý đã triển khai năm ngoái. Phòng thí nghiệm robot lưu hàng giờ dữ liệu điều khiển từ xa của người vận hành. Liệu có thể học một chính sách chỉ thuần túy từ hồ sơ cố định như vậy không, và chính sách học được sẽ tốt đến mức nào?

<!--en:ef2bae7f-->
Hồ sơ dữ liệu được thu thập bởi một *chính sách hành vi* $\pi_e$ nào đó, và vì mục tiêu của Q-learning không phụ thuộc vào ai đã chọn hành động nên ta hoàn toàn có thể chạy Q-learning trên các bước chuyển tiếp ghi trong nhật ký. Khó khăn nảy sinh ngay sau đó. Muốn vượt qua chính sách hành vi, chính sách học được buộc phải ưu tiên những hành động mà chính sách hành vi ít khi chọn – nhưng đó lại chính là những hành động có ước lượng giá trị dựa trên ít mẫu nhất. Phép lấy cực đại trong mục tiêu nhặt ra các ước lượng cao nhất, mà ước lượng cao nhất thường rơi vào những hành động gặp may do nhiễu mẫu ít, và sẽ chẳng bao giờ có phép thử mới nào kiểm chứng chúng. Giải pháp khắc phục được gọi là *nguyên lý bi quan* (pessimism): hoài nghi một ước lượng tỷ lệ thuận với mức độ khan hiếm dữ liệu đứng sau nó. Đây chính là hình ảnh phản chiếu qua gương của nguyên lý lạc quan từng thúc đẩy khám phá ở :numref:`sec_exploration`.

<!--en:63bd9e2f-->
Chúng ta làm việc trên bài toán mặt hồ trơn trượt của :numref:`sec_valueiter` – nơi đã biết nghiệm tối ưu chính xác – để mọi con số mà bảng giá trị học được dự đoán đều đối chiếu trực tiếp được với chân lý. Trước hết, ta hỏi quy tắc cập nhật nào về nguyên tắc có thể dùng dữ liệu của chính sách khác. Sau đó, ta học từ hai loại nhật ký cố định, đo xem dự đoán vọt lố khỏi mức trần mà bất kỳ chính sách nào có thể đạt tới bao nhiêu, rồi quan sát những gì nguyên lý bi quan sửa chữa được cũng như khi nào nó không cần thiết.

<!--en:f42c105a-->
## Học từ hồ sơ dữ liệu cố định

<!--en:b3c53532-->
### Những mục tiêu dùng được dữ liệu của chính sách khác

<!--en:3954d209-->
Các quy tắc cập nhật trong hai chương vừa qua chia làm hai họ. Gradient chính sách là kỳ vọng lấy trên quỹ đạo của chính chính sách hiện tại, nên mẫu sinh từ chính sách khác sẽ ước lượng một đại lượng khác hẳn. Vì vậy REINFORCE và actor-critic thuộc họ *theo chính sách*, còn PPO chỉ kéo giãn một batch dùng thêm vài epoch nhờ hiệu chỉnh xác suất từng hành động bằng tỷ số quan trọng. Ngược lại, mục tiêu Q-learning $r + \gamma \max_{a'} \hat{Q}(s', a')$ chỉ phụ thuộc vào cách môi trường phản hồi trước cặp $(s, a)$ chứ không phụ thuộc vào chính sách đã chọn $a$. Do đó, một bước chuyển tiếp thu từ chính sách cũ, từ tác nhân khác hay từ nhật ký cố định đều là mẫu hợp lệ của cùng phép cập nhật ngược ấy, nên Q-learning thuộc họ *ngoài chính sách*. :numref:`fig_rl_data_rules` đặt ba chế độ sử dụng dữ liệu cạnh nhau.

<!--en:b5a22b83-->
![Ba chế độ dữ liệu. (a) Theo chính sách: mỗi batch đến từ chính sách hiện tại và lỗi thời ngay sau lần cập nhật; tỷ số xác suất của PPO cho phép tái sử dụng qua vài epoch. (b) Ngoài chính sách: bộ đệm lưu giữ các bước chuyển tiếp cũ vì mục tiêu Bellman không phụ thuộc vào chính sách đã thu thập chúng. (c) Ngoại tuyến: quét lặp đi lặp lại trên một tập dữ liệu cố định và không có bước chuyển tiếp mới nào kiểm chứng các hành động mà chính sách triển khai lựa chọn.](../img/mdl-rl-data-rules.svg)

<!--en:ddf5883c-->
SARSA – người họ hàng theo chính sách của Q-learning ở :numref:`sec_qlearning` – thực hiện bootstrap dựa trên hành động $a'$ mà chính sách hành vi thực sự đã chọn tại $s'$ thay vì chọn hành động tốt nhất. Ta nhắc lại sai số sai phân thời gian của nó từ :numref:`sec_qlearning`:

<!--en:8ac89a88-->
Khi lấy trung bình theo $a' \sim \pi_e(\cdot \mid s')$, mục tiêu này chính là phép cập nhật ngược kỳ vọng Bellman của $\pi_e$, nên SARSA học $Q^{\pi_e}$ – tức giá trị của chính sách đã thu thập dữ liệu. Một bản nhật ký của người khác chỉ dạy cho SARSA biết về chính người đó mà thôi. Ngược lại, Q-learning học $Q^*$ từ bất kỳ nhật ký nào; bài tập :exref:`ex_qlearning-cliff-walking` ở :numref:`sec_qlearning` đã đặt hai thuật toán cạnh nhau trên bài toán đi men vách đá.

<!--en:06b062ee-->
Ngoài chính sách không có nghĩa là dữ liệu nào cũng học tốt được. Mỗi ô trong bảng Q-learning chỉ tốt ngang chất lượng các bước chuyển tiếp đứng sau nó, nên những cặp trạng thái–hành động mà chính sách tham lam lựa chọn tại mọi trạng thái nó đi tới đều phải từng được thử qua, và thử đủ nhiều lần để ước lượng đáng tin cậy. Yêu cầu này gọi là *điều kiện độ phủ* (coverage condition). Khi học trực tuyến, tác nhân tự vá lỗ hổng độ phủ bằng cách đi tới những nơi ước lượng còn bất định. Trong *học tăng cường ngoại tuyến* (offline reinforcement learning), tác nhân chỉ nhận đúng một tập dữ liệu cố định và không gì khác :cite:`Levine.Kumar.Tucker.ea.2020`, nên độ phủ của bản nhật ký là tất cả những gì ta có.

<!--en:382edc4e-->
### Hai bản nhật ký trên mặt hồ trơn trượt

<!--en:cb0e9a43-->
Mặt hồ trơn trượt có 16 ô và 4 hành động. Mười một ô không phải hố băng cũng không phải đích, nên tác nhân có thể hành động trên 44 cặp trạng thái–hành động còn sống, và mỗi bước đi bị trượt ngang mất hai phần ba số lần. Người làm thí nghiệm biết bảng chuyển trạng thái thật của mặt hồ và nạp nó vào `d2l.TabularMDP` – tức hai mảng $P(s' \mid s, a)$ và $r(s, a)$ của :numref:`sec_mdp`; các bộ học dưới đây tuyệt đối không được nhìn thấy bảng thật này. Ta sinh 40 bản nhật ký cho mỗi loại trong hai loại sau:

<!--en:0ebe2ebe-->
Thuật toán lặp giá trị ở :numref:`sec_valueiter` chạy trên mô hình thật cung cấp thước đo chuẩn: không chính sách nào kiếm được nhiều hơn $V^*(s_0)$ tính từ ô xuất phát. Hàm `greedy` biến bảng giá trị hành động thành chính sách tham lam tương ứng (viết dưới dạng bảng xác suất hành động) và chia đều xác suất khi đồng hạng giống như `d2l.epsilon_greedy` (nếu dùng quy tắc luôn chọn hành động đầu tiên khi hòa điểm thì tác nhân trên một hàng toàn số không sẽ cứ thế bước sang trái). Phương thức `mdp.policy_value` đánh giá chính xác một chính sách dạng bảng như vậy bằng cách giải hệ phương trình tuyến tính Bellman $V^\pi = (I - \gamma P_\pi)^{-1} r_\pi$ của :numref:`sec_valueiter`. Mọi giá trị mà một chính sách *thực sự thu được* dưới đây đều tính chính xác theo cách này chứ không cần chạy mô phỏng lấy mẫu.

<!--en:4dbcc763-->
Loại nhật ký thứ nhất đến từ một tác nhân hoàn toàn không có kỹ năng: 500 lượt tương tác chọn hành động ngẫu nhiên đều. Nó thử mọi hành động ở mọi nơi nhưng hiếm khi chạm tới đích. Loại thứ hai đến từ một người vận hành thành thạo nhưng chưa hoàn hảo: 100 lượt tương tác hành động theo $\epsilon$-tham lam trên $Q^*$ với $\epsilon = 0.2$, nghĩa là chọn hành động tối ưu với xác suất $0.8 + 0.2/4 = 0.85$ và chọn ngẫu nhiên trong trường hợp còn lại. Ta gọi đây là nhật ký *hẹp*, vì nó dồn mẫu vào các lựa chọn quen thuộc của người vận hành. Hàm `make_log` thu thập nhật ký bằng `d2l.rollout` – chạy trọn vẹn các lượt tương tác rồi trả về đối tượng `d2l.Batch` gồm các trường `obs`, `act`, `rew`, `next_obs` và `term`; hạt giống cố định nội dung nhật ký. Hàm `count` kiểm đếm $n(s, a)$ – số lần nhật ký đã thử từng cặp. Mỗi phần tử trong `logs` còn mang kèm bảng xác suất hành động của chính sách hành vi để ta đánh giá chính xác cả chính sách thu thập đó:

<!--en:42c3e24e-->
Tác nhân ngẫu nhiên chỉ kiếm được $0.008$ từ ô xuất phát – bằng khoảng một phần hai mươi mức tối ưu $0.180$ – nhưng 500 lượt của nó thử đủ mọi cặp còn sống, trung bình một cặp điển hình được thử khoảng bốn mươi lần. Người vận hành kiếm được $0.087$ – khoảng một nửa mức tối ưu – từ bản nhật ký ngắn bằng một nửa (tính theo tổng số bước). Nhưng bản nhật ký ấy dồn mẫu vào các lựa chọn riêng của người vận hành, bỏ trống hai cặp chưa từng thử và chỉ cấp cho một cặp điển hình vỏn vẹn tám mẫu. Độ phủ và năng lực kéo ngược chiều nhau, và hai bản nhật ký này nằm ở hai đầu thái cực đó.

<!--en:a1df4a35-->
### Lệch phân phối đối chiếu với nghiệm tối ưu chính xác

<!--en:30505c11-->
Q-learning quét qua bản nhật ký giống hệt cách nó tương tác với môi trường. Hàm `offline_q_sweeps` xáo trộn các bước chuyển tiếp trong nhật ký, áp dụng phép cập nhật của :numref:`sec_qlearning` với cỡ bước giảm dần $1/(1 + 0.1\, n)$ của `d2l.q_learning` (trong đó $n$ đếm số lần cặp đó đã được cập nhật), và lặp lại suốt 200 lượt quét:

<!--en:1de5e643-->
Mỗi lượt quét đều đi qua đúng cùng tập bước chuyển tiếp ấy, nên bảng giá trị hội tụ về một điểm bất động chỉ phụ thuộc vào bản nhật ký. Hãy đếm nhật ký thành một mô hình ước lượng: $\hat{P}(s' \mid s, a)$ là tỷ lệ số lần thử $(s, a)$ rơi vào $s'$, còn $\hat{r}(s, a)$ là phần thưởng trung bình tương ứng. Điểm bất động chính là bảng giá trị hành động tối ưu của *MDP thực nghiệm* (empirical MDP) này – tức bảng tương đương chắc chắn ở :numref:`sec_qlearning`. Hàm `offline_q` tính trực tiếp nghiệm đó bằng lặp giá trị trên mô hình đếm tần suất. Đối số `kappa` là lượng phạt theo từng cặp bị trừ đi bên trong mỗi bước cập nhật ngược (tạm giữ bằng không cho tới khi ta chuyển sang phần nguyên lý bi quan ở dưới). Một cặp chưa từng thử có hàng xác suất chuyển toàn số không nên chẳng dẫn đi đâu và có giá trị bằng không. Phép xén dưới ở mức không – giá trị nhỏ nhất mà bất kỳ chính sách nào có thể nhận trên mặt hồ này do phần thưởng không bao giờ âm – ngăn lượng phạt kéo giá trị xuống âm. Khi `kappa` dương, hàm cũng gán mức phạt vô cùng cho cặp chưa từng thử nhưng phép xén lại đưa nó về đúng sàn số không, nên nguyên lý bi quan giữ các cặp chưa thử ở nguyên vị trí mà bảng ngây thơ đã đặt:

<!--en:f948b945-->
Vòng lặp cập nhật tuần tự và nghiệm giải trực tiếp có khớp nhau không? Ta chạy cả hai trên bản nhật ký đều đầu tiên:

<!--en:2942d193-->
Hai bảng chênh nhau chưa tới một phần trăm đơn vị ở mọi phần tử, và hai chính sách tham lam suy ra từ chúng kiếm được lợi tức bằng hệt nhau. Vì vòng lặp tốn vài giây cho mỗi nhật ký trong khi giải trực tiếp chỉ mất vài mili-giây nên các thí nghiệm dưới đây đều gọi `offline_q`. Bài tập :exref:`ex_offline-rl-dataset-size` khảo sát tốc độ co nhỏ của phần sai số còn lại khi tăng kích thước nhật ký.

<!--en:e7c62b4e-->
Bộ học đối chứng thứ hai là sao chép hành vi từ :numref:`sec_imitation`, khớp lại chính sách đã thu thập nhật ký. Trên bảng giá trị, huấn luyện entropy chéo khôi phục đúng tần suất chọn hành động của nhật ký tại mỗi trạng thái, nên `clone_policy` đếm trực tiếp tần suất đó và chọn phân phối đều tại trạng thái chưa từng xuất hiện trong nhật ký. Bản sao dự đoán đúng kết quả mà nhật ký đã đạt được, tức lợi tức chiết khấu trung bình của các lượt tương tác trong nhật ký:

<!--en:26db761b-->
Trên từng bản trong 40 nhật ký của mỗi loại, ta khớp bảng Q ngây thơ (không phạt) cùng bản sao hành vi, rồi ghi lại giá trị mỗi phương pháp dự đoán tại ô xuất phát và giá trị thực mà chính sách của nó thu được tại đó. Hàm `fit_and_score` thực hiện việc này cho bảng Q với hệ số phạt `kappa` bất kỳ, còn phương thức `episode_returns` của `Batch` trả về lợi tức chiết khấu của mọi lượt trong nhật ký để lấy dự đoán cho bản sao hành vi:

<!--en:1cdc9338-->
Hàm `summary` in các giá trị trung vị qua 40 bản nhật ký, kèm số lượng nhật ký mà giá trị dự đoán vượt quá mức tối ưu thật cũng như vượt quá giá trị thực của chính sách tương ứng; hàm `tally` đếm số nhật ký mà chính sách của bộ học này kiếm được nhiều hơn, ít hơn hoặc bằng bộ học kia:

<!--en:d495e091-->
Trên các nhật ký đều, bảng ngây thơ dự đoán cao hơn lợi tức thực của chính nó ở 36 trên 40 nhật ký, và cao hơn mức tối đa mà bất kỳ chính sách nào có thể đạt tới ở 28 nhật ký; dự đoán trung vị khoảng $0.20$, vượt trên mức tối ưu $0.18$. Trên các nhật ký hẹp, khoảng cách còn ngoác rộng hơn: dự đoán vượt $V^*$ ở 39 trên 40 nhật ký với trung vị $0.25$, trong khi chính sách thực tế chỉ kiếm được khoảng $0.1$. Đối chiếu những gì bộ học dự đoán với những gì chính sách của nó thực sự kiếm được là phép chẩn đoán tiêu chuẩn của học tăng cường ngoại tuyến, và khi dùng mạng sâu thì khoảng cách ảo tưởng này còn có thể lớn hơn gấp bội :cite:`Fujimoto.Meger.Precup.2019`.

<!--en:193df6b7-->
Các dự đoán bị thổi phồng đó từ đâu mà ra? Ta lấy bản nhật ký hẹp đầu tiên, vẽ từng cặp còn sống đã được thử theo số mẫu hỗ trợ $n(s, a)$ và sai số $\hat{Q}(s, a) - Q^*(s, a)$ của bảng ngây thơ, đồng thời đánh dấu cặp được chính sách tham lam chọn tại mỗi ô (nơi có hai hành động bằng điểm nhau, `argmax` đánh dấu hành động đầu tiên còn `greedy` chia đều xác suất; hiện tượng đồng hạng giữa các lựa chọn thắng cuộc rất hiếm trên những nhật ký này):

<!--en:5b305700-->
Mọi cặp có trên hai mươi mẫu đều lệch dương khoảng $0.05$ đến $0.15$. Bản thân xác suất chuyển trạng thái của các cặp này được ước lượng khá chuẩn, nhưng mục tiêu của chúng lại bootstrap từ giá trị của các ô kế tiếp – vốn mang theo sai số của những ô phía sau nữa đã bị phép lấy cực đại ở mỗi bước cập nhật ngược nghiêng dần lên trên. Ở vùng dưới mười mẫu, sai số tản rộng về cả hai phía từ $-0.15$ đến $+0.26$, và những lựa chọn ít mẫu của chính sách tham lam ôm trọn hai sai số dương lớn nhất trên đồ thị: hai lựa chọn chỉ dựa trên hai mẫu và một lựa chọn dựa trên năm mẫu, trong đó hai cặp bị ước lượng quá cao tới $0.26$ và $0.20$ – lớn hơn cả bản thân giá trị tối ưu. Một nhật ký đơn lẻ có thể chỉ là trùng hợp, nên ta gộp toàn bộ lựa chọn tham lam qua cả 40 nhật ký hẹp và so sánh những lựa chọn chỉ dựa trên từ một đến năm mẫu với toàn bộ các cặp có mức hỗ trợ ít ỏi tương tự:

<!--en:6587a646-->
Khoảng một phần tư số lựa chọn của chính sách tham lam chỉ dựa trên tối đa năm mẫu, và các lựa chọn này bị ước lượng quá cao khoảng $0.2$ – gấp hai đến ba lần sai số điển hình của các cặp ít mẫu nói chung. Phép lấy cực đại không nhặt ngẫu nhiên các cặp thưa mẫu: nó chọn lọc đúng những cặp thưa mẫu tình cờ mang sai số dương – tức độ chệch cực đại hóa ở :numref:`subsec_dqn-max-bias` – rồi bước cập nhật ngược kế tiếp lại truyền giá trị thổi phồng ấy về các ô đứng trước chúng. Sự lệch pha sinh ra giữa những hành động có mặt dày dặn trong nhật ký và những hành động mà chính sách học được lựa chọn gọi là *lệch phân phối* (distribution shift). Khi học trực tuyến, lỗi này tự động được sửa: tác nhân sẽ đi thử hành động bị đánh giá quá cao, thu về các bước chuyển tiếp kéo giá trị của nó tụt xuống rồi chuyển sang hướng khác. Nhưng khi học ngoại tuyến, nhật ký vĩnh viễn đứng yên nên sai số cứ thế tồn tại mãi.

<!--en:ec50538d-->
### Sao chép hành vi và khâu nối quỹ đạo

<!--en:f6326055-->
Bản sao hành vi gần như được hiệu chuẩn hoàn hảo. Dự đoán của nó là lợi tức trung bình ngay trong nhật ký – một ước lượng không chệch cho giá trị của chính sách hành vi mà bản sao bám rất sát; dự đoán nằm cao hơn giá trị thật của bản sao ở khoảng một nửa số nhật ký và thấp hơn ở nửa còn lại. Thế nhưng trên các nhật ký đều, chính đặc tính ấy lại là điểm yếu chí mạng: nó sao chép nguyên xi bước đi ngẫu nhiên nên chỉ kiếm được $0.01$.

<!--en:afd2fd00-->
Bảng Q ngây thơ đánh bại bản sao hành vi trên cả 40 nhật ký đều và kiếm được khoảng $0.14$ (bằng ba phần tư mức tối ưu) từ nguồn dữ liệu mà tác nhân thu thập chỉ kiếm nổi $0.008$. Bí quyết nằm ở phép cập nhật ngược theo từng bước chuyển tiếp. Giả sử một lượt chạy ngẫu nhiên đi tới ô 10 rồi rơi xuống hố băng, trong khi một lượt khác đi vòng đường khác tới ô 10 rồi trượt tiếp về đích (:numref:`fig_rl_stitching`). Phép cập nhật ngược định giá ô 10 theo chặng nối tiếp về đích của lượt thứ hai rồi truyền ngược giá trị đó dọc theo chặng đầu của lượt thứ nhất, ghép thành một lộ trình hoàn chỉnh mà chưa từng có lượt đơn lẻ nào trong nhật ký đi trọn vẹn. Phép ghép nối này gọi là *khâu nối quỹ đạo* (stitching), và chính nó giúp Q-learning ngoại tuyến vượt lên trên chính sách đã thu thập dữ liệu. Tuy nhiên, sang tới nhật ký hẹp thì bản sao hành vi trở thành một đối chứng rất mạnh: nó bắt chước người vận hành vốn kiếm được $0.087$ nên tự kiếm được khoảng $0.09$, trong khi bảng ngây thơ bị đánh lừa bởi các lựa chọn thưa mẫu nên chỉ thắng được bản sao ở 27 trên 40 nhật ký.

<!--en:78161965-->
![Khâu nối quỹ đạo trên mặt hồ. (a) Hai lượt tương tác trong nhật ký cùng đi qua ô 10 (viền đậm): lượt thứ nhất (xanh dương) đi dọc mép trái xuống rồi rơi vào hố 11; lượt thứ hai (cam) đi dọc hàng trên cùng rồi trượt tới đích. (b) Phép cập nhật ngược theo từng bước chuyển tiếp nối chặng đầu của lượt thứ nhất với chặng về đích của lượt thứ hai, tạo nên lộ trình mà chưa một lượt nào trong nhật ký từng đi trọn.](../img/mdl-rl-stitching.svg)

<!--en:8fa19aaa-->
## Nguyên lý bi quan

<!--en:4f4d0fa3-->
### Tính tay trên bài toán bandit hai tay kéo

<!--en:e25527a6-->
Trước khi sửa bộ học trên mặt hồ, ta xét trường hợp nhỏ nhất có thể. Một bản nhật ký ngoại tuyến cho bài toán bandit hai tay kéo lưu 100 lần kéo tay 1 (luôn trả thưởng $1/2$) và đúng một lần kéo duy nhất ở tay 2 (trả thưởng $1$ với xác suất $1/4$ và trả $0$ trong trường hợp còn lại). Giả sử lần kéo duy nhất ấy tình cờ trả thưởng $1$ – điều xảy ra với xác suất một phần tư. Khi đó tay có trung bình thực nghiệm cao nhất là tay 2 (đạt $1$ so với $0.5$), và chọn nó chỉ mang lại lợi tức trung bình $0.25$.

<!--en:a8864dce-->
Quy tắc *cận dưới khoảng tin cậy* (lower confidence bound – LCB) trừ khỏi mỗi trung bình thực nghiệm $\hat{r}(a)$ một bán kính bất định giảm dần theo số lần thử $n(a)$ của tay kéo đó. Với phần thưởng nằm trong đoạn $[0, 1]$, bất đẳng thức Hoeffding cho bán kính

<!--en:cc4828e8-->
ứng với $K$ tay kéo và xác suất sai hỏng $q$: với xác suất ít nhất $1 - q$, kỳ vọng thật của mọi tay kéo đều nằm trong phạm vi $b(a)$ quanh trung bình thực nghiệm của nó. Với $K = 2$ và $q = 0.1$, ta có $b(1) = \sqrt{\log 40 / 200} \approx 0.136$ và $b(2) = \sqrt{\log 40 / 2} \approx 1.358$. Các cận dưới lần lượt là $0.5 - 0.136 = 0.364$ cho tay 1 và $1 - 1.358 = -0.358$ cho tay 2, nên quy tắc chọn tay 1 :cite:`Rashidinejad.Zhu.Ma.ea.2021`. Nếu lấy trung bình qua các kết quả có thể xảy ra của lần kéo đơn lẻ ở tay 2, quy tắc chọn trung bình thực nghiệm cao nhất kiếm được $\frac34 \cdot 0.5 + \frac14 \cdot 0.25 \approx 0.44$, còn quy tắc cận dưới luôn kiếm chắc $0.5$ trong mọi trường hợp.

<!--en:878254ba-->
Tất nhiên sự bi quan cũng có cái giá của nó. Giả sử tay 2 thực sự tốt hơn với mức thưởng trung bình $0.7$ và trung bình thực nghiệm cũng đạt $0.7$, quy tắc cận dưới vẫn sẽ liên tục từ chối tay 2 cho đến khi $0.7 - \sqrt{\log 40 / (2 n_2)}$ vượt qua $0.364$ – điều chỉ xảy ra từ mốc $n_2 = 17$ lần kéo trở đi. Một bộ học bi quan đành bỏ lỡ những hành động tốt cho tới khi dữ liệu đủ dày để bảo chứng cho chúng.

<!--en:e09a48e7-->
### Thêm lượng phạt chỉ bằng một dòng công thức

<!--en:5e9272b0-->
Bộ học trên mặt hồ được xử lý theo đúng cách đó. Mỗi ô của bảng ngây thơ lấy trung bình trên $n(s, a)$ mục tiêu có nhiễu, nên sai số lấy mẫu của nó co lại theo bậc $1/\sqrt{n(s, a)}$. Với $\kappa > 0$, hàm `offline_q` trừ đi $\kappa/\sqrt{n(s, a)}$ bên trong mỗi bước cập nhật ngược và xén kết quả không cho âm,

<!--en:11af50cb-->
Phép cập nhật giữ nguyên như bản ngây thơ; điểm khác biệt duy nhất là lượng phạt đạt giá trị lớn nhất tại nơi bản nhật ký thưa mẫu nhất. Một cặp chưa từng thử vẫn nằm ở sàn số không dù có phạt hay không. Công thức này chính là phiên bản dạng bảng của thuật toán lặp giá trị bi quan :cite:`Jin.Yang.Wang.2021`. Ở đây $\kappa$ là hệ số co giãn tự do thay vì hằng số cố định của bất đẳng thức Hoeffding, bởi các mục tiêu của cùng một cặp cùng bootstrap từ những ước lượng trạng thái kế tiếp nên không độc lập thống kê.

<!--en:c577d488-->
Lượng phạt này đối xứng qua gương với phần thưởng khuyến khích của quy tắc cận trên khoảng tin cậy ở :numref:`sec_exploration` vốn chọn tay có $\hat{\mu}(a) + \kappa\sqrt{\log t / n(a)}$ lớn nhất. Cả hai số hạng đều co lại theo $1/\sqrt{n}$ nhưng trái dấu nhau vì cơ chế phản hồi khác nhau. Khi trực tuyến, ước lượng lạc quan cử tác nhân đi thử hành động đó để kết quả phép thử tự hiệu chỉnh ước lượng. Khi ngoại tuyến, không thể thử nghiệm thêm nữa nên cũng chính độ bất định ấy bị trừ đi, buộc tác nhân chỉ chọn hành động nào đã được dữ liệu hậu thuẫn vững chắc.

<!--en:a78be2ac-->
### Dữ liệu hẹp và dữ liệu đều

<!--en:5c2eeed9-->
Bây giờ ta chạy lại `offline_q` – tức phép cập nhật ngược :eqref:`eq_offline_pessimistic` với $\kappa = 0.1$ – trên cùng 80 bản nhật ký trước đó:

<!--en:bb964254-->
Trên các nhật ký hẹp, nguyên lý bi quan phát huy đúng hiệu quả như bài toán bandit đã hứa hẹn. Giá trị dự đoán giảm từ $0.25$ xuống khoảng $0.13$ và chỉ còn vượt mức tối ưu ở 4 nhật ký. Chính sách thu được kiếm nhiều lợi tức hơn bảng ngây thơ ở 29 trên 40 nhật ký và chỉ kém hơn ở 1 nhật ký (đạt trung vị khoảng $0.14$), đồng thời đánh bại bản sao hành vi trên 39 trong số 40 nhật ký.

<!--en:97b68437-->
Trên các nhật ký đều, cùng lượng phạt đó loại bỏ hoàn toàn hiện tượng ước lượng quá cao (không còn dự đoán nào vượt mức tối ưu), nhưng lại làm giảm lợi tức thực tế ở 28 trên 40 nhật ký và chỉ tăng ở 4 nhật ký. Khi mọi hành động đều đã được thử hàng chục lần, chẳng còn mấy ước lượng ăn may để mà phòng vệ, nên một lượng phạt chênh lệch giữa các cặp chỉ làm xáo trộn thứ tự giữa những hành động vốn đều đã đủ dữ liệu. Lý thuyết học ngoại tuyến bi quan chỉ rõ khi nào xảy ra kết quả nào: đảm bảo hội tụ của bộ học cận dưới chỉ yêu cầu nhật ký phủ tốt các cặp của *chính sách tối ưu* chứ không cần phủ đều mọi cặp :cite:`Rashidinejad.Zhu.Ma.ea.2021`. Nhật ký hẹp phủ dày các lựa chọn của chính sách tối ưu và phủ mỏng phần còn lại – đúng bối cảnh mà tính bi quan tỏa sáng; ngược lại, nhật ký đều đã phủ dày mọi nơi nên bảng ngây thơ không cần bảo vệ thêm.

<!--en:7cc44447-->
### Chọn hệ số phạt

<!--en:e7d8e68d-->
Nên đặt $\kappa$ lớn bao nhiêu? Giá trị càng lớn khiến bảng giá trị càng dè dặt; ta thử đặt $\kappa = 0.3$ trên cùng bộ nhật ký:

<!--en:d4261d1b-->
Tại $\kappa = 0.3$, giá trị tại ô xuất phát bị ép sát về không trên hầu hết mọi nhật ký, và chính sách thu được thua bảng ngây thơ ở 36 trên 40 nhật ký hẹp cũng như trên cả 40 nhật ký đều. Nguyên nhân là lượng phạt bị trừ lặp lại ở mọi bước cập nhật ngược trong khi giá trị là tổng chiết khấu dọc theo cả đường đi. Dọc theo một lộ trình mà mỗi cặp có khoảng $n$ mẫu, tổng lượng phạt cộng dồn lên tới tối đa khoảng $\kappa / (\sqrt{n}\,(1 - \gamma))$ – gấp hai mươi lần mức phạt một bước tại $\gamma = 0.95$ (thực tế lượt tương tác dừng khi chạm đích hoặc rơi xuống hố nên tổng lượng phạt thực thu dọc đường nhỏ hơn cận đó). Ngay cả cận trên này cũng sẽ thấp hơn $V^*(s_0) = 0.18$ tại $\kappa = 0.3$ một khi mọi cặp trên lộ trình đều có hơn một nghìn mẫu, trong khi các nhật ký 100 lượt chỉ có vài trăm mẫu ở ô xuất phát và ít hơn nhiều ở các ô sâu bên trong. Nếu thu thập lượng dữ liệu gấp năm lần từ cùng người vận hành đó, mức phạt mỗi bước co lại $\sqrt{5}$ lần: đa số cặp dọc theo đường tối ưu khi ấy có vài trăm mẫu – vẫn chưa đủ một nghìn mẫu như cận lý thuyết đòi hỏi – nhưng như bài tập :exref:`ex_offline-rl-how-much-pessimism` chỉ ra, $\kappa = 0.3$ lúc đó hầu như không còn gây hại nữa vì tổng lượng phạt thực tế dọc đường đã đủ nhỏ. Hệ số phạt phải tương xứng với quy mô dữ liệu, nên chọn $\kappa$ thực chất là một bài toán lựa chọn mô hình.

<!--en:49991b7b-->
### Hiệu chuẩn và lựa chọn mô hình

<!--en:75a22ff4-->
Mọi phép so sánh ở trên đều dựa vào mô hình mặt hồ chính xác của người làm thí nghiệm – thứ mà không hệ thống triển khai ngoại tuyến thực tế nào có được. Khi triển khai thực tế, ta chỉ có vỏn vẹn bản nhật ký và buộc phải ước lượng hiệu năng của từng chính sách ứng viên (ứng với mỗi giá trị $\kappa$ hay mỗi bảng học được) chỉ từ bản nhật ký ấy. Một bộ ước lượng đánh trọng số lại các lượt tương tác trong nhật ký theo tỷ số xác suất chọn hành động giữa chính sách ứng viên và chính sách hành vi. Trọng số của cả lượt là tích các tỷ số đó qua từng bước – chính là tích có phương sai bùng nổ theo độ dài lượt ở :numref:`sec_ppo` – và với một ứng viên tham lam tất định thì hầu hết các lượt trong nhật ký đều nhận trọng số bằng không. Cách thứ hai đánh giá ứng viên trên MDP thực nghiệm dựng từ một phần nhật ký tách riêng làm tập kiểm định, nhưng cách này chỉ đáng tin cậy ở những vùng mà tập kiểm định phủ kín các lựa chọn của ứng viên. Ta cũng có thể kiểm tra sơ bộ tính hiệu chuẩn: một bảng giá trị nào dự đoán cao hơn cả lợi tức chiết khấu tốt nhất từng xuất hiện trong nhật ký của chính nó thì rất đáng ngờ. Trên bài toán mặt hồ, chốt kiểm tra này không bao giờ báo động vì lượt may mắn nhất trong mọi bản nhật ký đều đạt lợi tức khoảng $0.5$ trở lên – cao hơn mọi con số dự đoán trong mục này. Bài tập :exref:`ex_offline-rl-what-you-cannot-measure` thử nghiệm cả hai bộ ước lượng ngoại tuyến trên tập nhật ký đều.

<!--en:c25fbbb0-->
## Vượt ra ngoài bảng giá trị

<!--en:6d4ab51b-->
### Ràng buộc chính sách hoặc phạt giá trị

<!--en:2591873f-->
Khi trạng thái và hành động đều liên tục, ta không còn bảng đếm số lần xuất hiện, nhưng hai hướng ứng phó của mục này vẫn giữ nguyên giá trị: hoặc giữ chính sách nằm gần các hành động được nhật ký hỗ trợ, hoặc ép thấp giá trị của những hành động không có dữ liệu bảo chứng. Hướng thứ nhất chính là hàm mục tiêu có điều chuẩn KL của :numref:`sec_regularized` với chính sách hành vi đóng vai trò phân phối tham chiếu. Tại mỗi trạng thái, chính sách cực đại hóa

<!--en:3b7c239b-->
và bất kỳ hành động nào chưa từng xuất hiện trong nhật ký đều chịu mức phạt vô cùng. Trong thực tế, ta không biết biểu thức tường minh của $\pi_e$ nên thay trực tiếp bằng dữ liệu trong nhật ký. Chẳng hạn, TD3+BC cộng thêm bình phương khoảng cách giữa hành động của chính sách và hành động ghi trong nhật ký vào hàm mục tiêu của actor :cite:`Fujimoto.Gu.2021`. Sai khác một hằng số cộng, bình phương khoảng cách chính là âm log-hợp lý của hành động trong nhật ký dưới phân phối Gauss có tâm đặt tại hành động của chính sách, nên số hạng đó là ước lượng mẫu của độ phân kỳ KL theo chiều ngược lại, $D_{\textrm{KL}}(\pi_e \Vert \pi)$. Tối ưu hóa thị hiếu trực tiếp (DPO) ở cuối mục tiếp theo cũng học từ tập dữ liệu cố định gồm các cặp câu trả lời được so sánh dưới đúng ràng buộc ấy, với chính sách tham chiếu thế vào vai trò của $\pi_e$.

<!--en:cdaba0ae-->
Hướng ứng phó thứ hai thay lượng phạt $\kappa/\sqrt{n}$ (vốn đòi hỏi phép đếm) bằng một số hạng phạt chỉ dùng đầu ra của mạng nơ-ron. Q-learning bảo toàn (Conservative Q-learning – CQL) cộng vào hàm mất mát sai phân thời gian một số hạng ép thấp giá trị của mọi hành động tại trạng thái trong nhật ký đồng thời nâng giá trị của hành động thực tế đã ghi trong nhật ký lên; với hành động rời rạc, số hạng đó là $\alpha_{\textrm{c}}\big(\log\sum_{a'} e^{Q(s, a')} - Q(s, a)\big)$ :cite:`Kumar.Zhou.Tucker.ea.2020`. Phần đầu của số hạng này là cực đại mềm qua mọi hành động, nên gradient của nó hạ mỗi giá trị xuống tỷ lệ thuận với trọng số softmax tương ứng: hành động nào trông có vẻ cao điểm nhất sẽ bị ép xuống mạnh nhất bất kể nhật ký có hỗ trợ hay không, và chỉ duy nhất hành động xuất hiện trong nhật ký mới được kéo lên (:numref:`fig_rl_cql_push_pull`). :numref:`tab_rl_offline_families` đối chiếu hai họ phương pháp sâu này với những gì mục này đã thực hiện qua phép đếm.

<!--en:c1c09b85-->
![Số hạng phạt bảo toàn tại một trạng thái trong nhật ký với sáu hành động, trong đó nhật ký lưu hành động $a_3$. (a) Lượng phạt là khoảng chênh giữa cực đại mềm $\log\sum_{a'} e^{Q(s, a')}$ của các giá trị (đường nét đứt) và giá trị của hành động trong nhật ký. (b) Một bước gradient cỡ bằng một trên lượng phạt hạ mọi giá trị xuống theo trọng số softmax tương ứng (giá trị lớn nhất bị hạ mạnh nhất) và cộng thêm một vào giá trị hành động trong nhật ký – giá trị duy nhất được tăng lên. Tổng các mức thay đổi bằng không.](../img/mdl-rl-cql-push-pull.svg)

<!--en:9595701d-->
:Hai họ phương pháp ngoại tuyến và phiên bản tương ứng trên bài toán mặt hồ.

<!--en:c8f9ef2c-->
| họ phương pháp | đối tượng bị ràng buộc | trong mục này | đại diện tiêu biểu |

<!--en:6918034d-->
| ràng buộc chính sách | giữ chính sách nằm gần các hành động trong nhật ký | sao chép hành vi (ở mức cực đoan) | TD3+BC |

<!--en:23c2e267-->
| phạt giá trị | ép thấp giá trị của các hành động thiếu dữ liệu hỗ trợ | $\kappa/\sqrt{n}$ trong `offline_q` | CQL |

<!--en:eb2221b0-->
Một quy tắc cứng chỉ cho phép xét các hành động từng xuất hiện trong nhật ký bên trong phép lấy cực đại sẽ chẳng thay đổi được gì trên bài toán mặt hồ: một cặp chưa từng thử vốn đã nhận giá trị bằng không (mức sàn thấp nhất) nên đằng nào cũng không bao giờ thắng được phép cực đại. Khó khăn ở đó nằm ở các cặp *ít mẫu* chứ không phải các cặp *vắng mẫu*. Phần Đọc thêm của chương này (:numref:`sec_deep_rl-further-reading`) so sánh chi tiết các phương pháp học sâu phát triển từ hai ý tưởng trên.

<!--en:b381d1ed-->
### Điều kiện hóa theo lợi tức

<!--en:83e46a25-->
Hướng tiếp cận thứ ba né tránh hoàn toàn phép lấy cực đại. Decision Transformer xem mỗi quỹ đạo trong nhật ký là một chuỗi đan xen gồm tổng phần thưởng còn lại, trạng thái và hành động, huấn luyện mô hình tự hồi quy dự đoán từng hành động, rồi lúc chạy thực tế đặt điều kiện cho mô hình theo một mức lợi tức mong muốn thật cao :cite:`Chen.Lu.Rajeswaran.ea.2021`. Một mạng nhỏ đặt điều kiện theo lợi tức bằng học có giám sát thông thường cũng thu lại phần lớn hiệu năng đó, cho thấy tác dụng chủ yếu đến từ bản thân việc đặt điều kiện theo lợi tức chứ không phải kiến trúc mô hình chuỗi :cite:`Emmons.Eysenbach.Kostrikov.ea.2022`. Các phương pháp điều kiện hóa theo lợi tức đạt kết quả ngang ngửa nhóm phương pháp dựa trên hàm giá trị trên những bộ chuẩn đo đã có sẵn các quỹ đạo tốt trong nhật ký. Tuy nhiên, chúng hụt hơi ở những bài toán buộc phải khâu nối chính sách tốt từ nhiều mảnh của các lượt tương tác khác nhau, và có thể thất bại trong môi trường ngẫu nhiên – nơi mức lợi tức cao trong nhật ký đôi khi chỉ là ăn may :cite:`Paster.McIlraith.Ba.2022,Brandfonbrener.Bietti.Buckman.ea.2022`.

<!--en:894ffea5-->
Ví dụ nhỏ nhất chỉ rõ kiểu thất bại này. Trong bài toán một bước, hành động A trả thưởng $1$ với xác suất $1/2$ và trả $0$ trong trường hợp ngược lại, còn hành động B luôn trả chắc chắn $0.6$; chính sách hành vi ngẫu nhiên đều đã ghi nhật ký cả hai hành động rất nhiều lần. Mọi lượt tương tác trong nhật ký đạt mức lợi tức $1$ đều đã chọn hành động A, nên một chính sách đặt điều kiện theo mức lợi tức cao nhất trong nhật ký sẽ luôn chọn A và chỉ kiếm được trung bình $0.5$, kém hơn mức $0.6$ của B. Chính sách điều kiện hóa theo lợi tức bắt chước các lượt ăn may, trong khi bộ học Q lấy trung bình toàn bộ kết quả của từng hành động nên chọn đúng B.

<!--en:2d03aff7-->
Giờ đây ta đã biết cách học chính sách từ bản nhật ký cố định, đối chiếu dự đoán của nó với lợi tức thực thu và phân biệt ước lượng có dữ liệu bảo chứng với ước lượng ăn may. Nguyên lý bi quan cải thiện rõ rệt bảng ngây thơ khi nhật ký hẹp, nhưng nên lược bỏ khi nhật ký đã phủ đều mọi hành động. Số đếm tần suất cho thấy nhật ký phủ các cặp đồng đều tới đâu nhưng không cho biết nó đã phủ trúng các cặp của chính sách tối ưu hay chưa, và bản thân nhật ký cũng không tự ấn định được giá trị $\kappa$. Lời giải thực tế phổ biến là không bó mình thuần túy ngoại tuyến nữa: học khởi đầu từ nhật ký, sau đó thu thập thêm một ít dữ liệu tương tác mới để tinh chỉnh trực tuyến. Một ý tưởng của mục này còn vươn sang :numref:`sec_rl_sequences`: tại đó, DPO huấn luyện mô hình ngôn ngữ từ tập dữ liệu so sánh thị hiếu cố định dưới đúng ràng buộc KL nói trên.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:acb0f7d6-->
Học tăng cường ngoại tuyến học chính sách từ một bản nhật ký cố định – nguồn dữ liệu mà chỉ các mục tiêu ngoài chính sách như của Q-learning mới khai thác được, và cũng chỉ hiệu quả ở những nơi nhật ký phủ đủ các cặp trạng thái–hành động mà chính sách học được lựa chọn. Khi không còn tương tác mới, phép lấy cực đại trong bước cập nhật ngược nhặt ra những hành động ít mẫu tình cờ có ước lượng vọt cao mà không bao giờ có phép thử mới nào đính chính chúng: trên mặt hồ trơn trượt, bảng ngây thơ dự đoán cao hơn cả mức tối ưu ở đa số nhật ký nhưng lại kiếm được ít hơn nhiều so với mức nó hứa hẹn. Nguyên lý bi quan trừ đi lượng phạt bất định $\kappa/\sqrt{n}$ bên trong bước cập nhật ngược – đối xứng qua gương với phần thưởng khuyến khích khám phá. Nó giúp cải thiện chính sách khi nhật ký hẹp nhưng làm hao hụt lợi tức khi nhật ký đã phủ kín mọi hành động, đồng thời hệ số phạt phải được chọn khi không có phép đánh giá chính xác trên môi trường thật như các thí nghiệm ở đây đã dùng. Các phương pháp học sâu ngoại tuyến hoặc ràng buộc chính sách hướng về hành động trong nhật ký hoặc phạt thấp các giá trị thiếu dữ liệu, còn các phương pháp điều kiện hóa theo lợi tức né được phép lấy cực đại nhưng phải trả giá bằng khả năng khâu nối quỹ đạo và nguy cơ tin nhầm các lượt ăn may.

<!--en:2294243a-->
## Bài tập

<!--en:59fd218d-->
1. [code] **Mức độ bi quan bao nhiêu là vừa.** Hãy chạy lại `offline_q` với $\kappa \in \{0, 0.02, 0.05, 0.1, 0.2, 0.3, 1\}$ trên bộ nhật ký đều và nhật ký hẹp, cùng hai loại nhật ký nữa (mỗi loại 40 bản): 500 lượt của người vận hành $\epsilon = 0.2$, và 100 lượt của người vận hành $\epsilon = 0.1$.
    1. Với mỗi loại nhật ký, hãy vẽ giá trị chính xác trung vị của chính sách tham lam theo $\kappa$, kèm đường nằm ngang biểu diễn giá trị của bản sao hành vi. Ở đâu lượng phạt có ích, ở đâu vô hại và ở đâu gây hại?
    1. Chính sách tham lam hành động ra sao tại $\kappa = 1$, và dự đoán của nó được hiệu chuẩn tốt đến đâu? Trường hợp này nói lên điều gì nếu dùng độ hiệu chuẩn làm tiêu chí chọn $\kappa$?
    1. Giá trị $\kappa$ tốt nhất dịch chuyển thế nào khi quy mô nhật ký tăng từ 100 lên 500 lượt của cùng người vận hành? Hãy liên hệ câu trả lời với cận trên $\kappa / (\sqrt{n}\,(1 - \gamma))$ của tổng phí phạt tích lũy, và giải thích vì sao tổng phí phạt thực tế thu dọc đường lại nhỏ hơn cận đó.
    1. Để tìm ra $\kappa$ tốt nhất vừa rồi, bạn đã dùng thông tin nào mà một hệ thống triển khai ngoại tuyến thực tế không hề có?
   :exlabel:`ex_offline-rl-how-much-pessimism`

<!--en:ddbfa5ec-->
1. **Đặt điều kiện vào sự may mắn.** Học có giám sát điều kiện hóa theo lợi tức – dạng bảng đơn giản nhất của Decision Transformer – chọn hành động tại trạng thái $s$ ứng với lợi tức mục tiêu $g$ theo phân phối hành động thực nghiệm trong nhật ký tính riêng trên những lượt từng đạt được $g$, tức $\pi(a \mid s, g) = P_{\mathcal{D}}(a \mid s, G = g)$ :cite:`Brandfonbrener.Bietti.Buckman.ea.2022`. Xét lại bài toán một bước trong bài viết, nhưng cho hành động A trả thưởng $1$ với xác suất $p$.
    1. Với những giá trị $p$ nào thì việc đặt điều kiện theo mức lợi tức cao nhất trong nhật ký chọn đúng hành động tối ưu?
    1. Q-learning ngoại tuyến học được gì từ cùng tập dữ liệu đó, và vì sao các lượt ăn may không đánh lừa được nó?
    1. [code] Trên bài toán mặt hồ trơn trượt, với mỗi nhật ký đều hãy chỉ giữ lại những lượt tương tác đã về tới đích, sao chép chúng bằng `clone_policy` rồi đánh giá chính xác chính sách thu được. Kết quả đó so với bản sao trên toàn bộ nhật ký và so với bảng Q ngây thơ như thế nào? Phép so sánh này bộc lộ hạn chế nào trong hai hạn chế của phương pháp điều kiện hóa theo lợi tức đã nêu trong bài?

<!--en:b4fba1bc-->
1. [code] **Kích thước tập dữ liệu và sàn sai số.** Mỗi ô của bảng ngây thơ lấy trung bình trên $n(s, a)$ mục tiêu, gợi ý rằng sai số sẽ giảm theo quy luật $1/\sqrt{n}$. Hãy sinh năm nhật ký đều cho mỗi quy mô $100$, $500$ và $2{,}000$ lượt tương tác. Gộp chung số mẫu hỗ trợ $n$ và sai số tuyệt đối $e = |\hat{Q} - Q^*|$ của tất cả các cặp còn sống, rồi tính trung vị của $e\sqrt{n}$ cho $n$ thuộc các khoảng $[1, 10)$, $[10, 30)$, $[30, 100)$ và $[100, \infty)$. Đại lượng $e\sqrt{n}$ có giữ nguyên hằng số không? Nếu nó tăng theo $n$ thì tức là sai số giảm chậm hơn $1/\sqrt{n}$. Hãy giải thích phần sai số dư này dựa trên cấu trúc mục tiêu của một cặp giàu mẫu: ngoài các mẫu của chính cặp đó ra, mục tiêu còn chứa thành phần nào khác, và sai số của thành phần ấy co lại ra sao khi toàn bộ nhật ký lớn lên?
   :exlabel:`ex_offline-rl-dataset-size`

<!--en:3ef72739-->
1. **Nguyên lý bi quan trong bài toán bandit hai tay kéo.** ● Một nhật ký ngoại tuyến cho bandit hai tay kéo lưu $n_1$ lần kéo tay 1 (luôn trả thưởng $1/2$) và $n_2$ lần kéo tay 2 (trả thưởng $1$ với xác suất $1/4$ và trả $0$ trong trường hợp ngược lại). Ký hiệu $r(a)$ là phần thưởng kỳ vọng của tay $a$, $\hat{r}(a)$ là trung bình thực nghiệm và $a^*$ là tay tốt nhất (nếu hòa điểm thì ưu tiên chọn tay 1).
    1. Tay tốt nhất thực nghiệm cực đại hóa $\hat{r}(a)$. Hãy tính xác suất quy tắc này chọn nhầm tay 2 cùng mức hụt thưởng kỳ vọng $r(a^*) - r(\hat{a})$ ứng với $n_2 \in \{1, 5, 20\}$. Đáp số phụ thuộc thế nào vào $n_1$?
    1. Quy tắc cận dưới khoảng tin cậy trong bài chọn $\hat{a} = \operatorname{argmax}_a \hat{r}(a) - b(a)$ với $b(a) = \sqrt{\log(2K/q) / (2 n(a))}$. Giả sử mỗi tay đều có ít nhất một lần kéo. Hãy dùng bất đẳng thức Hoeffding (như đã phát biểu ở bài tập :exref:`ex_qlearning-ucb-logarithmic-regret` của :numref:`sec_exploration`) kết hợp cận hợp để chứng minh $r(a^*) - r(\hat{a}) \leq 2 b(a^*)$ với xác suất ít nhất $1 - q$.
    1. Quy tắc lạc quan $\operatorname{argmax}_a \hat{r}(a) + b(a)$ có dạng giống hệt quy tắc cận trên khoảng tin cậy. Hãy suy ra cận sai số tương tự cho quy tắc này. Bây giờ cận sai số phụ thuộc vào số lần kéo của tay nào, và vì sao sự phụ thuộc ấy vô hại khi học trực tuyến nhưng lại tai hại khi học ngoại tuyến?
    1. Giả sử đổi lại tay 2 trả thưởng $1$ với xác suất $0.7$, lấy $n_1 = 100$ và $q = 0.1$. Với $n_2 \in \{5, 10, 17, 30\}$, hãy tính xác suất chính xác để mỗi quy tắc (trung bình thực nghiệm cao nhất và cận dưới) chọn tay 2 cùng phần thưởng kỳ vọng tương ứng của mỗi quy tắc. Đối chiếu với phần (a) khi tay 2 là tay kém hơn: nguyên lý bi quan bảo vệ ta khỏi điều gì và bắt ta trả giá bằng điều gì?

<!--en:3768d179-->
1. [code] **Đánh giá khi không có trình mô phỏng.** ● Mọi phép so sánh trong mục này đều đánh giá chính xác chính sách học được trên mô hình thật – điều bất khả thi khi triển khai ngoại tuyến thực thụ. Lấy mẫu quan trọng thông thường ước lượng giá trị của chính sách mục tiêu $\pi$ từ $m$ lượt tương tác của chính sách hành vi $\pi_e$ bằng $\frac{1}{m} \sum_i w_i G_i$, còn lấy mẫu quan trọng tự chuẩn hóa dùng $\sum_i w_i G_i / \sum_i w_i$, trong đó $G_i$ là lợi tức chiết khấu của lượt $i$ và $w_i = \prod_t \pi(a_t \mid s_t) / \pi_e(a_t \mid s_t)$ là tích tỷ số xác suất qua các bước của lượt đó.
    1. Đối với chính sách tham lam rút ra từ bảng ngây thơ của bản nhật ký đều đầu tiên, có bao nhiêu lượt trong tổng số 500 lượt của nhật ký nhận trọng số khác không? Hãy giải thích con số đó dựa vào độ dài các lượt tương tác.
    1. Thay vào đó, hãy đánh giá phiên bản $\epsilon$-tham lam (với $\epsilon = 0.3$) của bảng ngây thơ trên chính bản nhật ký đều đã huấn luyện ra nó. Tính cả hai ước lượng cùng cỡ mẫu hiệu dụng $(\sum_i w_i)^2 / \sum_i w_i^2$ của bộ trọng số, rồi đối chiếu với giá trị chính xác `mdp.policy_value(pi)[0]` mà chỉ người làm thí nghiệm mới tính được. Với một chính sách mục tiêu cố định cho trước, lấy mẫu quan trọng thông thường vốn không chệch. Độ phân tán của các trọng số giải thích sai số của hai ước lượng trên như thế nào?
    1. Liệu một trong hai bộ ước lượng này có thể dùng để chọn $\kappa$ đáng tin cậy trong bài tập :exref:`ex_offline-rl-how-much-pessimism` không?

    *Phỏng theo Richard S. Sutton và Andrew G. Barto, [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf), Mục 5.5.*
   :exlabel:`ex_offline-rl-what-you-cannot-measure`

<!--en:ee3f6dde-->
1. **Q-learning bảo toàn trên bảng giá trị.** ●● Q-learning bảo toàn :cite:`Kumar.Zhou.Tucker.ea.2020` cộng thêm vào sai số Bellman bình phương một số hạng kéo giảm giá trị dưới phân phối hành động tùy chọn $\mu(a \mid s)$ và nâng giá trị dưới phân phối hành động thực nghiệm của nhật ký $\hat{\pi}_e(a \mid s) = n(s, a) / n(s)$, với $n(s) = \sum_a n(s, a)$. Trên bảng giá trị, mỗi bước lặp chọn
   $$
   \begin{aligned}
   \hat{Q}_{k+1} &= \operatorname*{argmin}_Q\; \alpha_{\textrm{c}} \Big( \mathbb{E}_{s \sim \mathcal{D},\, a \sim \mu(\cdot \mid s)}\big[Q(s, a)\big] - \mathbb{E}_{(s, a) \sim \mathcal{D}}\big[Q(s, a)\big] \Big) \\
   &\quad + \frac{1}{2} \mathbb{E}_{(s, a) \sim \mathcal{D}} \Big[ \big( Q(s, a) - \hat{\mathcal{T}} \hat{Q}_k(s, a) \big)^2 \Big],
   \end{aligned}
   $$
   trong đó $\mathbb{E}_{\mathcal{D}}$ lấy trung bình trên các bước chuyển tiếp của nhật ký, $\alpha_{\textrm{c}} > 0$ chỉnh cường độ phạt và $\hat{\mathcal{T}} \hat{Q}_k(s, a)$ lấy trung bình mục tiêu Q-learning $r + \gamma \max_{a'} \hat{Q}_k(s', a')$ trên các bước chuyển tiếp xuất phát từ $(s, a)$ trong nhật ký. Giả sử $\mu(a \mid s) > 0$ chỉ tại những nơi có $n(s, a) > 0$; nếu không hàm mục tiêu sẽ không bị chặn dưới.
    1. Hãy chứng minh rằng mọi cặp có $n(s, a) > 0$ đều thỏa mãn
       $$\hat{Q}_{k+1}(s, a) = \hat{\mathcal{T}} \hat{Q}_k(s, a) - \alpha_{\textrm{c}} \Big( \frac{\mu(a \mid s)}{\hat{\pi}_e(a \mid s)} - 1 \Big).$$
       Lượng phạt này hạ thấp những cặp nào và nâng cao những cặp nào?
    1. Đặt $\mu = \pi$ với một chính sách $\pi$ nào đó. Hãy chứng minh rằng một bước lặp làm giảm $\sum_a \pi(a \mid s) \hat{Q}_{k+1}(s, a)$ một lượng $\alpha_{\textrm{c}} \big( \sum_a \pi(a \mid s)^2 / \hat{\pi}_e(a \mid s) - 1 \big)$ so với trung bình tương ứng của bước cập nhật ngược, và lượng giảm này luôn không âm.
    1. Hãy chọn $\mu$ là chính sách tham lam của bảng ngây thơ trên nhật ký hẹp đầu tiên. Với các cặp còn sống của nó, hãy vẽ đồ thị lượng phạt CQL ở phần (a) và lượng phạt $\kappa / \sqrt{n(s, a)}$ của `offline_q` theo $n(s, a)$. Mỗi lượng phạt phản ứng trước đặc trưng nào của dữ liệu, và hai lượng phạt đối xử khác nhau với những cặp nào?

<!--en:020c9d61-->
[Thảo luận](https://d2l.discourse.group/t/36806)

<!--en:00f52c3d-->
Học tăng cường ngoại tuyến: lệch phân phối và nguyên lý bi quan<br>**tập dữ liệu cố định · khâu nối quỹ đạo · ngoại suy ngoài phân phối · cận dưới khoảng tin cậy · CQL và ràng buộc chính sách**

<!--en:a480379a-->
::: {.slide title="Học chính sách khi không được phép thử bất kỳ hành động mới nào"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:2b5ccfa1-->
- **Bối cảnh ngoại tuyến thuần túy:** Hồ sơ bệnh án lâm sàng, nhật ký hệ gợi ý và dữ liệu điều khiển robot từ xa cung cấp một tập dữ liệu cố định $\mathcal{D}$ **hoàn toàn không có tương tác môi trường mới**.

<!--en:8ebf5f4e-->
- **Độ chệch cực đại hóa không được kiểm chứng:** Trên 100 lượt FrozenLake hẹp ($V^*(s_0) = 0.180$), Q-learning ngoại tuyến ngây thơ dự đoán **$0.25$** nhưng thực tế chỉ thu về **$0.11$** vì không có lượt chạy thử nào bác bỏ các hành động ít mẫu gặp may.

<!--en:7434d8f9-->
::: {.slide title="Ba chế độ dữ liệu: theo chính sách, ngoài chính sách và ngoại tuyến"}

<!--en:9bcb4542-->
[Tính tương thích dữ liệu và mục tiêu]{.kicker}

<!--en:8f4d4475-->
- **Theo chính sách (REINFORCE, A2C, PPO):** Đòi hỏi quỹ đạo từ chính sách hiện tại $\pi_\theta$; tỷ số $\rho_t$ chỉ kéo giãn một batch dùng trong vài epoch.

<!--en:6c181ba6-->
- **TD theo chính sách ($\delta_{\textrm{SARSA}} = r + \gamma Q(s', a') - Q(s, a)$):** Vì $a' \sim \pi_e(\cdot \mid s')$, chạy SARSA trên nhật ký cố định hội tụ về $Q^{\pi_e}$ (chỉ đánh giá bộ thu thập chứ không cải thiện nó).

<!--en:f5c0a2be-->
- **Tối ưu ngoài chính sách ($r + \gamma \max_{a'} Q(s', a')$):** Không phụ thuộc vào $\pi_e$ và nhắm thẳng tới $Q^*$ – miễn là $\mathcal{D}$ thỏa mãn **điều kiện độ phủ** trên mọi cặp mà chính sách tham lam ghé thăm.

<!--en:b35c598f-->
::: {.slide title="Hai loại nhật ký cố định trên mặt hồ trơn trượt FrozenLake"}

<!--en:1d93fbaf-->
[Chuẩn đo thực nghiệm]{.kicker}

<!--en:d925f941-->
Trên FrozenLake trơn trượt kích thước $4 \times 4$ ($11$ ô chưa kết thúc $\times 4$ hành động $= 44$ cặp còn sống, giá trị tối ưu chính xác tại ô đầu $V^*(s_0) = 0.180$), ta sinh 40 tập dữ liệu cho mỗi chính sách trong hai chính sách hành vi đối lập:

<!--en:b6bba99b-->
- **Đánh đổi giữa độ phủ và năng lực:**
  - **Nhật ký đều (500 lượt ngẫu nhiên):** Lợi tức hành vi rất tệ ($0.008$), nhưng thử đủ $44/44$ cặp còn sống với số mẫu trung vị $n(s, a) = 42$.
  - **Nhật ký hẹp (100 lượt chuyên gia $\epsilon$-tham lam, $\epsilon = 0.2$):** Lợi tức hành vi khá tốt ($0.087$), nhưng dồn $85\%$ hành động vào $\pi^*$, khiến số mẫu hỗ trợ trung vị chỉ còn $8$ mẫu mỗi cặp.

<!--en:d0c882ba-->
::: {.slide title="Quét Q-learning dạng bảng trên nhật ký cố định"}

<!--en:dfd24976-->
[Q ngoại tuyến cập nhật dần]{.kicker}

<!--en:97670018-->
Ta có thể chạy Q-learning dạng bảng tiêu chuẩn (`offline_q_sweeps`) trên nhật ký cố định $\mathcal{D}$ bằng cách xáo trộn các bước chuyển tiếp đã ghi suốt 200 epoch với cỡ bước giảm dần $\alpha_n = 1/(1 + 0.1 n(s, a))$:

<!--en:5563fa44-->
::: {.slide title="Tương đương chắc chắn: giải MDP thực nghiệm"}

<!--en:634596ab-->
[Điểm bất động thực nghiệm]{.kicker}

<!--en:8db10f11-->
Vì mỗi lượt quét đều đi qua đúng cùng các bước chuyển tiếp trong nhật ký, Q-learning cập nhật dần hội tụ về bảng giá trị tối ưu của **MDP thực nghiệm** dựng từ nhật ký ($\hat{P}(s' \mid s, a) = n(s, a, s')/n(s, a)$, $\hat{r}(s, a) = \sum r / n(s, a)$):

<!--en:a0b2de32-->
::: {.slide title="Tương đương chắc chắn: giải MDP thực nghiệm (kiểm chứng)"}

<!--en:634596ab-2-->
[Điểm bất động thực nghiệm]{.kicker}

<!--en:119ffd2d-->
Trên nhật ký 500 lượt (khoảng 4000 bước chuyển tiếp) từ chính sách đều, kết quả quét cập nhật dần và nghiệm giải trực tiếp khớp khít nhau:

<!--en:5c02a558-->
::: {.slide title="Sao chép hành vi và khâu nối quỹ đạo"}

<!--en:2d32e5c8-->
[Khâu nối các đoạn quỹ đạo]{.kicker}

<!--en:deba1571-->
- **Sao chép hành vi (`clone_policy`):** Sao chép tần suất thực nghiệm $\hat{\pi}_e(a \mid s) = n(s, a)/n(s)$ mà không cải thiện thêm.

<!--en:5dbdfd65-->
- **Khâu nối quỹ đạo:** Các bước cập nhật ngược Bellman lan truyền chặng về đích của lượt 2 từ ô 10 ngược về chặng đầu đi nhanh của lượt 1.

<!--en:e7372c1b-->
::: {.slide title="Q-learning ngoại tuyến ngây thơ so với sao chép hành vi"}

<!--en:343fa0a9-->
[So sánh thực nghiệm]{.kicker}

<!--en:f89024af-->
So sánh giá trị mỗi bộ học **dự đoán** tại ô xuất phát ($\max_a \hat{Q}(s_0, a)$) với lợi tức chính sách của nó **thực sự kiếm được** ($V^\pi(s_0)$ giải chính xác trên MDP thật) qua 40 nhật ký đều và 40 nhật ký hẹp:

<!--en:146425cf-->
- **Khâu nối quỹ đạo trên nhật ký đều:** Sao chép hành vi bắt chước bước đi ngẫu nhiên nên chỉ thu về **$0.01$**, trong khi Q-learning ngây thơ khâu nối các đoạn tốt từ nhiều lượt ngẫu nhiên khác nhau để thu về **$0.14$** (thắng bản sao trên cả $40/40$ nhật ký).

<!--en:c67f6ffc-->
- **Ước lượng quá cao trên nhật ký hẹp:** Q-learning ngây thơ dự đoán **$0.25 > V^* = 0.18$** ở $39/40$ nhật ký hẹp nhưng thực tế chỉ kiếm được **$0.11$** (chỉ nhỉnh hơn mức $0.09$ của bản sao ở $27/40$ nhật ký).

<!--en:bd1aa539-->
::: {.slide title="Nguồn gốc của các dự đoán bị thổi phồng"}

<!--en:ef4e9d12-->
[Lựa chọn ngoài phân phối]{.kicker}

<!--en:25b030e0-->
- Vẽ sai số ước lượng $\hat{Q}(s, a) - Q^*(s, a)$ theo số mẫu $n(s, a)$ của từng cặp trên nhật ký hẹp đầu tiên phơi bày lý do Q-learning ngây thơ thất bại:

<!--en:d23c2d9c-->
- Với các cặp thưa mẫu ($n \le 10$), xác suất chuyển thực nghiệm có phương sai rất lớn, trải rộng sai số từ $-0.15$ tới **$+0.26$**.

<!--en:5074c256-->
- Toán tử tham lam $\operatorname{argmax}_a \hat{Q}(s, a)$ chọn lọc có hệ thống đúng những cặp thưa mẫu ($n = 2$ hoặc $n = 5$) tình cờ gặp sai số dương may mắn.

<!--en:0f2fb0e9-->
::: {.slide title="Gộp các lựa chọn tham lam trên toàn bộ 40 nhật ký hẹp"}

<!--en:17b075e2-->
[Đo lường lệch phân phối]{.kicker}

<!--en:87400ca6-->
Gộp các cặp trạng thái–hành động được chính sách tham lam chọn qua cả 40 tập dữ liệu hẹp xác nhận toán tử $\max_a$ đóng vai trò màng lọc nhặt ra những hành động ít mẫu bị ước lượng quá cao:

<!--en:2d926f7b-->
**Lệch phân phối ngoại tuyến:** Tới **$23\%$ số lựa chọn của chính sách tham lam** chỉ dựa trên từ $1$ đến $5$ bước chuyển tiếp trong nhật ký, mang sai số dương trung vị **$+0.22$** (lớn hơn cả giá trị tối ưu thật $V^*(s_0) = 0.180$). Vì nhật ký cố định nên không bao giờ có lượt chạy trực tuyến nào bác bỏ các giá trị ảo này.

<!--en:32ec57e8-->
::: {.slide title="Nguyên lý bi quan trước bất định: bài toán bandit hai tay kéo"}

<!--en:95a92155-->
[Cận dưới khoảng tin cậy]{.kicker}

<!--en:709237c1-->
- **Argmax thực nghiệm ngây thơ:** Bị đánh lừa bởi 1 lần kéo may mắn của tay kéo 2 ($\hat{r}(2) = 1.0$, kỳ vọng thật $0.25$), chỉ thu được lợi tức kỳ vọng $0.4375$.

<!--en:bea038e5-->
- **Cận dưới khoảng tin cậy (LCB):** Trừ bán kính bất định $b(1) = 0.136$ so với $b(2) = 1.358$, chọn an toàn tay kéo 1 giàu dữ liệu ($+0.364 > -0.358$).

<!--en:bdd5a639-->
::: {.slide title="Lặp giá trị bi quan trên bài toán mặt hồ"}

<!--en:5b80a234-->
[Bi quan dạng bảng]{.kicker}

<!--en:18af06c9-->
Trong một MDP, **lặp giá trị bi quan** (Jin, Yang và Wang, 2021) trừ đi lượng phạt tỷ lệ nghịch căn bậc hai số mẫu $\kappa / \sqrt{n(s, a)}$ bên trong mọi bước cập nhật ngược Bellman (xén dưới tại sàn giá trị đã biết của môi trường là $0$):

<!--en:28aef53f-->
- **Hình ảnh đối xứng của khám phá UCB (§{sec_exploration}):** UCB trực tuyến *cộng thêm* $+\kappa \sqrt{\log t / n(s, a)}$ để khuyến khích tác nhân ghé thăm các cặp bất định nhằm thu thập dữ liệu sửa sai; LCB ngoại tuyến *trừ đi* $-\kappa / \sqrt{n(s, a)}$ để đẩy chính sách tránh xa các cặp thiếu dữ liệu nơi không bao giờ có thêm mẫu mới.

<!--en:09bec38a-->
::: {.slide title="Khi nào tính bi quan có ích – và khi nào gây hại"}

<!--en:764d8e2e-->
[Nhật ký hẹp so với nhật ký đều]{.kicker}

<!--en:810bc883-->
Chạy lặp giá trị bi quan tại $\kappa = 0.1$ trên toàn bộ 40 nhật ký hẹp và 40 nhật ký đều minh họa đúng ranh giới lý thuyết của nguyên lý bi quan ngoại tuyến (Rashidinejad và cộng sự, 2021):

<!--en:c55c2199-->
- **Trên nhật ký chuyên gia hẹp ($\kappa = 0.1$ thắng):** Xóa bỏ ước lượng quá cao ($0.25 \to 0.13$), thắng Q-learning ngây thơ trên **$29/40$ nhật ký** (chỉ thua $1$) và thắng sao chép hành vi trên **$39/40$ nhật ký**.

<!--en:dd957bca-->
- **Trên nhật ký ngẫu nhiên đều ($\kappa = 0.1$ gây hại):** Khi mọi cặp đều đã được phủ dày ($n \approx 42$), không còn điểm ngoại lai ít mẫu ăn may nào cần cắt tỉa, nên mức phạt không đồng đều giữa các cặp làm méo mó chênh lệch giá trị thực (thua Q ngây thơ trên $28/40$ nhật ký).

<!--en:ee723c4f-->
::: {.slide title="Bi quan quá mức và bài toán nan giải khi chọn mô hình ngoại tuyến"}

<!--en:34a4af66-->
[Chọn hệ số kappa]{.kicker}

<!--en:811385d1-->
Điều gì xảy ra nếu ta vặn mạnh hệ số phạt lên $\kappa = 0.3$ trên các nhật ký hẹp 100 lượt?

<!--en:58ae8850-->
- **Phí phạt cộng dồn theo tầm nhìn:** Vì $-\kappa/\sqrt{n(s,a)}$ bị trừ ở *mọi* bước cập nhật ngược, lượng phạt tích lũy dọc theo quỹ đạo lên tới $\sim \frac{\kappa}{\sqrt{n}(1 - \gamma)} = 20 \frac{\kappa}{\sqrt{n}}$, ép giá trị ô xuất phát sập về $0.00$ tại $\kappa = 0.3$.

<!--en:508d448f-->
- **Vì sao tinh chỉnh $\kappa$ ngoại tuyến rất khó:** Khi không có trình mô phỏng, đánh giá ngoài chính sách bằng trọng số quan trọng toàn quỹ đạo $\prod_t \frac{\pi(a_t \mid s_t)}{\pi_e(a_t \mid s_t)}$ gán trọng số $0$ cho đa số lượt dưới chính sách tất định và làm nổ phương sai trên phần còn lại.

<!--en:f6e78aab-->
::: {.slide title="RL sâu ngoại tuyến: ràng buộc chính sách và phạt giá trị"}

<!--en:0c75face-->
[Vượt ra ngoài bảng đếm]{.kicker}

<!--en:e31b8e4f-->
- **1. Ràng buộc chính sách (TD3+BC, IQL, DPO):** Giữ $\pi(\cdot \mid s)$ nằm gần chính sách hành vi $\pi_e(\cdot \mid s)$ thông qua phạt KL hoặc phạt khoảng cách hành động $L_2$.

<!--en:820058ca-->
- **2. Q-learning bảo toàn (CQL; Kumar và cộng sự, 2020):** Cộng thêm $\alpha_{\textrm{c}}\mathbb{E}_s[\log\sum_{a'} e^{Q_w(s,a')} - Q_w(s, a_{\textrm{log}})]$ để ép toàn bộ giá trị hành động xuống (dập các đỉnh ảo ngoài phân phối) đồng thời kéo các hành động có trong nhật ký lên theo tỷ lệ $\hat{\pi}_e(a \mid s)$.

<!--en:a5736104-->
::: {.slide title="Mô hình hóa chuỗi có điều kiện theo lợi tức và những cạm bẫy"}

<!--en:7c1baf25-->
[Điều kiện hóa theo lợi tức]{.kicker}

<!--en:0ff26c1e-->
**Decision Transformer** (Chen và cộng sự, 2021) bỏ qua hoàn toàn phép cập nhật ngược Bellman và toán tử $\max_{a'}$ bằng cách huấn luyện mô hình chuỗi tự hồi quy trên $(g_0, s_0, a_0, g_1, s_1, a_1, \dots)$ để dự đoán $a_t$ khi cho trước tổng phần thưởng còn lại mong muốn $g_t$:

<!--en:23915724-->
- **Ưu điểm (tránh bộ ba tử thần):** Thuần túy dùng hàm mất mát có giám sát entropy chéo/MSE trên chuỗi nhật ký – không bootstrap và không phân kỳ giá trị ngoài phân phối.

<!--en:1be4844d-->
- **Hạn chế 1 (khâu nối yếu):** Khi đặt điều kiện ở mức lợi tức cao $g$, mô hình bắt chước nguyên cả quỹ đạo từng đạt $g$ thay vì khâu nối các đoạn con từ những lượt thất bại khác nhau.

<!--en:b1b9095f-->
- **Hạn chế 2 (bẫy may mắn ngẫu nhiên):** Trong bài toán bandit 1 bước mà **Hành động A** trả $1$ với xác suất $0.5$ (còn lại trả $0$, kỳ vọng $0.5$) còn **Hành động B** trả tất định $0.6$:
  - Mọi lượt trong nhật ký đạt lợi tức $g = 1.0$ đều đã chọn Hành động A.
  - Do đó, đặt điều kiện theo lợi tức cực đại $g = 1.0$ sẽ chọn Hành động A ($0.50$) thay vì Hành động B tối ưu ($0.60$).

<!--en:fc9fefcc-->
::: {.slide title="Kiểm tra khái niệm: khâu nối, ngưỡng LCB và CQL"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:9e55f275-->
Hãy kiểm tra mức độ nắm vững các nguyên lý RL ngoại tuyến:

<!--en:b32c4788-->
1. **Hiệu chuẩn so với lợi tức thực:** Trên nhật ký FrozenLake ngẫu nhiên đều, vì sao sao chép hành vi được hiệu chuẩn hoàn hảo ($\text{pred } 0.01 \approx \text{earned } 0.01$) nhưng lợi tức lại kém hơn mười lần so với Q-learning ngoại tuyến ngây thơ ($\text{earned } 0.14$)?

<!--en:a4167b05-->
2. **Số mẫu tối thiểu cho LCB:** Trong bài toán bandit 2 tay ($b(a) = \sqrt{\log 40 / (2n(a))}$, LCB tay 1 $= 0.364$), nếu tay 2 có trung bình thực nghiệm $\hat{r}(2) = 0.70$, vì sao LCB từ chối tay 2 ở $n(2) = 10$ lần kéo nhưng chấp nhận ở $n(2) = 17$ lần kéo?

<!--en:f22563cb-->
3. **Điểm bất động của CQL dạng bảng:** Trong CQL dạng bảng, mỗi bước đặt $\hat{Q}(s, a) = \hat{\mathcal{T}}\hat{Q}(s, a) - \alpha_{\textrm{c}}\big(\frac{\mu(a \mid s)}{\hat{\pi}_e(a \mid s)} - 1\big)$. Những cặp trạng thái–hành động nào bị kéo giảm giá trị, và những cặp nào được nâng giá trị lên?

<!--en:557b98b6-->
**Đáp án:**

<!--en:4b6eb8ff-->
1. Sao chép hành vi ước lượng đúng lợi tức trung bình của bộ thu thập ngẫu nhiên mà không chịu độ chệch $\max_a$; trong khi đó Q-learning ngoại tuyến **khâu nối** một lượt ngẫu nhiên đi tới ô trung gian với một lượt *khác* đi từ ô đó tới đích.

<!--en:0c6e0ed9-->
2. Tại $n(2) = 10$, $0.70 - \sqrt{\log 40 / 20} = 0.70 - 0.430 = \mathbf{0.270 < 0.364}$; tại $n(2) = 17$, $0.70 - \sqrt{\log 40 / 34} = 0.70 - 0.329 = \mathbf{0.371 > 0.364}$.

<!--en:b38d171d-->
3. Những hành động được $\mu$ chọn *thường xuyên hơn* tần suất trong nhật ký hành vi ($\mu(a \mid s) > \hat{\pi}_e(a \mid s)$) bị **ép giảm xuống**, còn những hành động phổ biến trong nhật ký ($\mu(a \mid s) < \hat{\pi}_e(a \mid s)$) được **kéo tăng lên**.

<!--en:6789a403-->
::: {.slide title="Tóm tắt: các phương pháp học tăng cường ngoại tuyến"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:1d065aef-->
| Phương pháp | Đại lượng tối ưu | Khả năng khâu nối | Bảo vệ trước hành động OOD | Hành vi trên nhật ký hẹp so với đều |

<!--en:5d1edee0-->
| **Sao chép hành vi (BC)** | Có giám sát $\max_\pi \mathbb{E}_{\mathcal{D}}[\log \pi(a \mid s)]$ | **Không** | Tuyệt đối (bám trên $\hat{\pi}_e$) | Mạnh trên nhật ký chuyên gia hẹp ($0.09$), thất bại trên đều ($0.01$) |

<!--en:4944aef5-->
| **SARSA ngoại tuyến** | TD theo chính sách $r + \gamma Q(s', a'_{\textrm{log}})$ | **Không** | Chỉ đánh giá $Q^{\pi_e}$ | Hội tụ về giá trị bộ thu thập mà không cải thiện |

<!--en:da9fc920-->
| **Q ngoại tuyến ngây thơ** | Bellman thực nghiệm $\max_{a'} \hat{Q}(s', a')$ | **Cao** | **Không** (chọn cặp ít mẫu ăn may) | Xuất sắc trên đều ($0.14$), ước lượng quá cao trên hẹp ($0.25$ so với $0.11$) |

<!--en:626dd8a7-->
| **Q bi quan / CQL** | Phạt bước cập nhật ngược bởi $-\kappa/\sqrt{n}$ hoặc log-sum-exp | **Cao** | **Mạnh** (dập các cặp ít mẫu) | Thắng trên nhật ký hẹp ($0.14$, thắng BC ở $39/40$); gây hại nếu phạt quá tay |

<!--en:8cf430c7-->
| **Điều kiện hóa lợi tức (DT)** | Tự hồi quy $\pi(a_t \mid s_{\le t}, g_{\le t})$ | **Hạn chế** | Tránh toán tử $\max_{a'}$ | Dễ dính bẫy độ chệch "quỹ đạo may mắn" ngẫu nhiên |
