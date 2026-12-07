<!--en:01465484-->
# Mô hình học được và lập kế hoạch

<!--en:8c8a5af5-->
Actor-critic mềm đã vung con lắc đứng thẳng lên sau vài nghìn bước chuyển tiếp, và nó dùng mọi bước chuyển tiếp theo đúng một cách duy nhất: làm mục tiêu vô hướng cho một phép hồi quy của critic, gồm phần thưởng cộng với giá trị chiết khấu của trạng thái kế tiếp. Thế nhưng một bước chuyển tiếp ghi lại nhiều thông tin hơn thế. Nó cho thấy con lắc đã chuyển động ra sao dưới một mômen xoắn cụ thể, và quy luật vật lý chi phối chuyển động ấy luôn bất biến ở mọi lần ghé thăm. Một đứa trẻ được đẩy xích đu vài lần đã có thể đoán ngay lát nữa chiếc xích đu sẽ ở đâu và cần đẩy mạnh cỡ nào để lên cao hơn. Liệu tác nhân có thể học quy luật vật lý của con lắc chỉ từ vài trăm bước rồi tự lập kế hoạch vung lên đỉnh mà không cần cả critic lẫn mạng chính sách hay không?

<!--en:7dc05427-->
:numref:`sec_qlearning` đã làm điều này trên bài toán mặt hồ đóng băng: tác nhân đếm các bước chuyển tiếp từng thấy để dựng một mô hình ước lượng rồi chạy lặp giá trị trên đó như thể mô hình hoàn toàn chính xác. :numref:`sec_optimal_control` lập kế hoạch trên không gian trạng thái liên tục của Pendulum bằng cách lấy vi phân phương trình vật lý đã biết trong iLQR và lập lại kế hoạch ở mọi bước bằng điều khiển dự báo theo mô hình (Model Predictive Control – MPC) tầm nhìn trượt. Khi chưa biết phương trình vật lý, ta không thể đếm tần suất trên trạng thái liên tục của Pendulum, nên phép hồi quy thế chỗ phép đếm: một mạng nơ-ron học cách dự đoán trạng thái kế tiếp và phần thưởng từ trạng thái hiện tại cùng mômen xoắn. Phép tìm kiếm tầm nhìn trượt thế chỗ lặp giá trị hay iLQR: tác nhân thử nhiều chuỗi mômen xoắn bên trong mô hình học được rồi thực thi mômen xoắn đầu tiên của chuỗi tốt nhất. Kiến trúc Dyna của Sutton đã kết hợp mô hình học được với lập kế hoạch từ năm 1990 :cite:`Sutton.1990`, và các mô hình mạng nơ-ron kết hợp tìm kiếm kiểu này có thể điều khiển robot mô phỏng chỉ sau vài phút thu thập kinh nghiệm :cite:`Nagabandi.Kahn.Fearing.ea.2018`.

<!--en:ae482f38-->
Mô hình môi trường cho phép tác nhân lấy tính toán thay thế kinh nghiệm thực tế: theo sau mỗi bước tương tác thật có thể là hàng nghìn bước tưởng tượng. Quá trình tìm kiếm cũng có thể xuất phát từ gợi ý của một chính sách rồi dạy ngược kết quả tìm được cho chính sách đó. AlphaZero và MuZero đã học chơi các trò chơi bàn cờ vượt trình độ con người theo con đường này :cite:`Silver.Hubert.Schrittwieser.ea.2018,Schrittwieser.Antonoglou.Hubert.ea.2020`, và tìm kiếm có định hướng bởi chính sách học được cũng là một cách để các mô hình ngôn ngữ bỏ thêm chi phí tính toán lúc suy luận. Trong mục này, chúng ta khớp mô hình động lực của Pendulum chỉ từ một lượt tương tác ngẫu nhiên, đo tốc độ phình sai số dọc theo kế hoạch, lập kế hoạch trực tiếp bằng mô hình đó, rồi chưng cất bộ tìm kiếm thành một chính sách tốt hơn. Một câu hỏi xuyên suốt luôn đồng hành cùng ta: có thể tin cậy mô hình đi xa khỏi vùng dữ liệu của nó đến mức nào?

<!--en:b0da4cc8-->
## Học mô hình động lực học từ dữ liệu

<!--en:150b2515-->
### Dùng hồi quy thay cho phép đếm

<!--en:451c1594-->
Pendulum (`Pendulum-v1`) là bài toán điều khiển liên tục chuẩn từng được giới thiệu kèm phương trình vật lý tường minh ở :numref:`sec_optimal_control` và giải theo hướng không mô hình ở :numref:`sec_deeprl` cùng :numref:`sec_sac`. Một thanh lắc treo trên trục quay có gắn động cơ; trạng thái là $s = (\cos\vartheta, \sin\vartheta, \dot\vartheta)$ với $\vartheta$ là góc lệch so với phương thẳng đứng hướng lên, còn hành động là mômen xoắn $a \in [-2, 2]$. Mỗi bước trả phần thưởng $-(\vartheta^2 + 0.1\,\dot\vartheta^2 + 0.001\,a^2)$ với $\vartheta$ cuộn về $[-\pi, \pi]$, và mỗi lượt tương tác kéo dài 200 bước. Con lắc treo đứng yên ở vị trí thấp nhất mất $\pi^2 \approx 9.9$ điểm mỗi bước, tức khoảng $2{,}000$ điểm mỗi lượt; mômen xoắn ngẫu nhiên mất khoảng $900$ đến $1{,}700$ điểm; còn bộ điều khiển vung được con lắc lên và giữ thăng bằng sẽ vượt ngưỡng $-200$ của :numref:`sec_optimal_control` và :numref:`sec_deeprl`, chỉ mất từ không đến vài trăm điểm tùy góc xuất phát.

<!--en:fa3f4188-->
Một *mô hình* của môi trường dự đoán phản ứng của môi trường. Ta ký hiệu $\hat f_\phi$ là mạng nơ-ron có tham số $\phi$ ánh xạ cặp trạng thái và hành động sang dự đoán về trạng thái kế tiếp cùng phần thưởng,

<!--en:95d23be1-->
Ở bài toán mặt hồ đóng băng, mô hình là một bảng tần suất mà mỗi ô chỉ được ước lượng từ những lần ghé thăm đúng cặp trạng thái–hành động đó. Mạng nơ-ron chia sẻ tham số giữa mọi trạng thái, nên một bước chuyển tiếp ở góc này cũng dạy cho mô hình biết về các góc lân cận. Ta khớp mạng bằng bình phương tối thiểu trên các bước chuyển tiếp đã lưu $(s_i, a_i, r_i, s'_i)$,

<!--en:44ff6cca-->
Phép khớp yêu cầu mô hình tái tạo trạng thái kế tiếp và phần thưởng đã ghi nhận của mọi bước chuyển tiếp trong kho. Nếu thay mạng bằng một bảng giá trị, nghiệm cực tiểu tại mỗi cặp sẽ là trung bình cộng các kết quả quan sát được tại đó – chính là mô hình đếm tần suất của :numref:`sec_qlearning` rút gọn về giá trị trung bình. Vì Pendulum là hệ tất định nên kết quả trung bình cũng chính là kết quả duy nhất. Với môi trường ngẫu nhiên, ta sẽ cần mô hình hóa toàn bộ phân phối xác suất của trạng thái kế tiếp giống như bảng đếm tần suất đã làm trên mặt hồ.

<!--en:bfa29d98-->
Hai lựa chọn thiết kế giúp bài toán hồi quy trở nên dễ dàng. Thứ nhất, mạng dự đoán độ biến thiên trạng thái $s' - s$ thay vì trực tiếp dự đoán $s'$, bởi trong một bước dài 0.05 giây con lắc chỉ dịch chuyển một lượng rất nhỏ và phần biến thiên đó mới là thứ đáng học. Thứ hai, mọi tọa độ đầu vào và mục tiêu đều được chuẩn hóa về kỳ vọng bằng không và phương sai bằng một trên tập dữ liệu đã lưu, vì các tọa độ vốn nằm trên những thang đo rất khác nhau: cosin và sin nằm trong $[-1, 1]$, vận tốc góc nằm trong $[-8, 8]$, còn phần thưởng nằm khoảng $[-16, 0]$. Nếu không chuẩn hóa, bình phương tối thiểu sẽ dồn hầu hết nỗ lực vào việc khớp phần thưởng.

<!--en:5624b82a-->
Các thiết lập chung cho toàn mục được khai báo trước tiên: giới hạn mômen xoắn $c = 2$, độ sâu kế hoạch $n = 25$, số lượng kế hoạch ứng viên mà bộ tìm kiếm thử qua, số bước Adam trong mỗi lần khớp mô hình, số hạt giống thí nghiệm và hạt giống dùng để cố định các trạng thái xuất phát của bài kiểm tra.

<!--en:e857c11e-->
Dữ liệu được thu thập trọn từng lượt tương tác. Hàm `run_episode` tương tác trên *môi trường vector hóa* – cấu trúc bao của thư viện gymnasium cho phép bước đồng bộ nhiều bản sao Pendulum cùng lúc để một lời gọi hàm chạy được bộ điều khiển từ mười trạng thái xuất phát song song. Bộ điều khiển là bất kỳ hàm nào ánh xạ một batch quan sát sang một batch hành động, và `random_controller` trả về bộ điều khiển lấy mẫu đều mômen xoắn ngẫu nhiên. Hàm `score` chạy bộ điều khiển suốt một lượt từ mười trạng thái đầu cố định (ứng với hạt giống môi trường từ 1000 đến 1009) rồi trả về lợi tức trung bình; đây là bài kiểm tra chung cho mọi bộ điều khiển trong mục này. Các bước chuyển tiếp được đưa vào `d2l.ReplayBufferC` – bộ đệm phát lại của :numref:`sec_sac` với cột hành động số thực dấu phẩy động. Ở đây nó chỉ đóng vai trò kho lưu mảng chứ ta không bao giờ lấy mẫu minibatch từ nó.

<!--en:43d31f38-->
Hàm `model_data` biến đổi các bước chuyển tiếp đã lưu thành đầu vào $(s, a)$ và mục tiêu hồi quy $(s' - s, r)$ kèm theo kỳ vọng và độ lệch chuẩn của chúng.

<!--en:10d38d0b-->
Lớp `DynamicsModel` là một perceptron đa tầng gồm hai tầng ẩn (mỗi tầng 64 đơn vị) dùng hàm kích hoạt trơn SiLU (:numref:`sec_mlp`). Mô-đun này lưu trực tiếp các thống kê chuẩn hóa bên trong trạng thái của nó bên cạnh bộ tham số; lượt lan truyền xuôi chuẩn hóa đầu vào, khử chuẩn hóa đầu ra rồi cộng độ biến thiên dự đoán vào trạng thái hiện tại. Hàm `fit_model` tính lại các thống kê trên toàn bộ dữ liệu đang lưu rồi thực hiện các bước Adam trên những minibatch gồm 256 bước chuyển tiếp. Bộ tối ưu được khởi tạo một lần duy nhất cùng với mô hình bên trong `make_model`, nhờ vậy mỗi lần khớp lại về sau đều tiếp nối từ bộ tham số trước đó thay vì học lại từ đầu.

<!--en:53897f86-->
Các tầng mạng dùng `d2l.Linear` – cách khởi tạo chung cho mọi mạng JAX trong hai chương này (:numref:`sec_deeprl`). Các thống kê được bọc trong `nnx.Variable` để những hàm biên dịch dưới đây luôn đọc đúng giá trị mới nhất sau mỗi đợt khớp lại. `model_step` là một bước Adam đã biên dịch, còn `nnx.cached_partial` gắn kết mô hình và bộ tối ưu vào hàm đó một lần cho mỗi đợt khớp.

<!--en:e7b6e9e3-->
Ta thu thập một lượt tương tác với mômen xoắn ngẫu nhiên từ hạt giống 0 và khớp mô hình trên 200 bước chuyển tiếp của lượt đó:

<!--en:301912b6-->
Lượt chạy ngẫu nhiên mất khoảng một nghìn điểm, và giá trị hàm mất mát khi kết thúc quá trình khớp chỉ bằng một phần rất nhỏ so với phương sai mục tiêu (vốn bằng một trên đơn vị đã chuẩn hóa).

<!--en:ce341011-->
### Kiểm tra thủ công một bước dự đoán

<!--en:ff6286ea-->
Hàm mất mát huấn luyện nhỏ chưa cho ta hình dung cụ thể mô hình dự đoán ra sao. Hãy soi kỹ một bước chuyển tiếp của lượt tương tác trên đơn vị vật lý gốc của bài toán. Hàm `rollout_model` đưa một trạng thái và một chuỗi hành động đi qua mô hình, lấy trạng thái dự đoán của bước trước làm đầu vào cho bước sau; khi chuỗi chỉ gồm một hành động thì đó là phép dự đoán một bước.

<!--en:a5172b7b-->
Hàm `rollout_model` chạy chuỗi bước bằng `jax.lax.scan` bên trong hàm biên dịch `_rollout_model` (chỉ biên dịch một lần cho mỗi kích thước đầu vào, và cả mục này chỉ gọi với vài kích thước cố định); kết quả trả về dưới dạng mảng NumPy giống như ở thẻ bên kia.

<!--en:035c72d7-->
Tại bước 100, con lắc nằm ở góc $\vartheta = \operatorname{atan2}(-0.3394, -0.9407) = -2.795$ radian (lệch khoảng $160$ độ so với phương thẳng đứng hướng lên), đang vung với vận tốc góc $5.69$ radian/giây trong khi mômen xoắn xấp xỉ bằng không. Phần thưởng tương ứng là $-(2.795^2 + 0.1 \cdot 5.690^2 + 0.001 \cdot 0.08^2) = -11.05$, khớp với số in ra. Sau 0.05 giây của một bước, góc quay chuyển tới $\operatorname{atan2}(-0.5789, -0.8154) = -144.6$ độ – tức dịch đi khoảng $5.6 \times 0.05 = 0.28$ radian hay 16 độ – và mô hình dự đoán cú dịch chuyển này chính xác tới từng phần nhỏ của một độ. Dự đoán phần thưởng cũng chỉ lệch chưa tới ba phần mười điểm. Dự đoán một bước rất dễ vì nó chỉ là lượng hiệu chỉnh nhỏ xuất phát từ một trạng thái thật vừa được cung cấp cho mô hình.

<!--en:8c5fef1b-->
### Sai số tích lũy

<!--en:65586f12-->
Lập kế hoạch đòi hỏi nhìn xa hơn một bước. Để chấm điểm một chuỗi mômen xoắn, mô hình phải dự đoán trước 25 bước, và từ bước thứ hai trở đi đầu vào của nó chính là dự đoán của bước liền trước. Mô hình chỉ được huấn luyện trên các trạng thái thật chứ chưa từng học trên những dự đoán hơi lệch của chính nó, nên sai số ở bước trước sẽ làm biến dạng đầu vào của bước sau: lệch một chút ở góc quay sẽ làm sai mômen trọng lực, kéo theo sai vận tốc góc rồi lại làm góc quay lệch thêm nữa. Ta đo hiện tượng này bằng các lượt chạy *vòng hở* (open-loop) – bám theo đúng chuỗi hành động ghi trong lượt tương tác thật trong khi để mô hình tự dự đoán chuỗi trạng thái – rồi đối chiếu góc dự đoán sau $k$ bước với góc thực tế đã ghi nhận.

<!--en:6cef5db4-->
Hàm `kstep_error` phát động một lượt chạy mô hình từ mọi bước còn cách cuối lượt ít nhất 25 bước, rồi báo cáo căn sai số bình phương trung bình của góc quay sau $k = 1, 5, 10, 25$ bước (có cuộn góc để $+179$ độ và $-179$ độ được tính đúng là cách nhau hai độ).

<!--en:2ff95cda-->
Ứng với mỗi hạt giống trong năm hạt giống, ta khớp mô hình trên một lượt tương tác ngẫu nhiên rồi kiểm tra nó trên một lượt ngẫu nhiên thứ hai sinh từ cùng hạt giống đó:

<!--en:fc41ee12-->
Trên mọi hạt giống, sai số sau mười bước lớn gấp vài lần sai số sau một bước (vốn chỉ bằng một phần nhỏ của độ ở đa số hạt giống). Sau 25 bước, mức sai số dao động tùy hạt giống nhưng trên các lượt kiểm tra độc lập này vẫn nằm dưới khoảng 20 độ: dưới mômen xoắn ngẫu nhiên, con lắc chỉ đung đưa quanh đáy dưới – đúng vùng mà lượt huấn luyện cũng đã đi qua. Ta sẽ quay lại lưu ý quan trọng này ngay sau khi bộ lập kế hoạch đưa con lắc vươn tới những vùng trạng thái khác.

<!--en:65d58b37-->
Độ sâu của kế hoạch cũng là một núm điều chỉnh giống như tham số $n$ của lợi tức $n$ bước trong :numref:`sec_actorcritic`. Kế hoạch sâu hơn nhìn thấy hệ quả xa hơn của mômen xoắn; một cú lấy đà vung con lắc lên đỉnh cần vài chục bước, nên một kế hoạch kết thúc trước khi con lắc kịp nhô cao sẽ không thể phân biệt chuỗi lấy đà tốt với chuỗi tồi. Nhưng mỗi bước nhìn xa hơn lại cộng dồn thêm sai số mô hình vào dự đoán. Ta chọn $n = 25$ bước (tương ứng 1.25 giây), và bài tập :exref:`ex_model-based-horizon` sẽ khảo sát việc xoay núm điều chỉnh này.

<!--en:e5bcc74d-->
## Lập kế hoạch bên trong mô hình

<!--en:c176557c-->
### Bắn thử ngẫu nhiên

<!--en:e4f32593-->
Bên trong mô hình, thử nghiệm một chuỗi mômen xoắn chỉ tốn vài phép nhân ma trận mà không mất bước tương tác thật nào. Phép tìm kiếm đơn giản nhất tận dụng trực tiếp điều đó. Giả sử con lắc đang treo đứng yên ở vị trí đáy dưới. Ta sinh năm chuỗi ngẫu nhiên gồm 25 mômen xoắn, cho chạy từng chuỗi qua mô hình vừa khớp ở trên rồi cộng tổng phần thưởng dự đoán:

<!--en:f47fca04-->
Nếu cứ treo đứng yên suốt 25 bước thì sẽ mất khoảng $25 \times 9.9 \approx 247$ điểm, trong khi cả năm dự đoán đều cao hơn mức đó khá xa và chỉ chênh nhau vài điểm. Cột cuối cùng chạy lại đúng năm chuỗi ấy trong môi trường thật từ cùng trạng thái đầu. Thực tế chúng mất từ 223 đến 242 điểm: đung đưa nhẹ con lắc khỏi vị trí đáy chỉ tiết kiệm được từ 5 đến 24 điểm so với đứng yên, chứ không phải 60 đến 80 điểm như mô hình lạc quan dự báo. Mô hình ước lượng quá cao từ 40 đến 70 điểm trên cả năm chuỗi. Nguyên nhân nhiều khả năng nằm ở độ phủ dữ liệu: trong lượt chạy ngẫu nhiên ban đầu, con lắc vung vèo qua vị trí đáy rất nhanh nên mô hình chưa từng thấy cảnh nó treo gần như đứng yên tại đó, dẫn tới dự đoán phần thưởng ở trạng thái ấy bị cao quá mức. Dẫu vậy, chuỗi có lợi tức dự đoán cao nhất vẫn đúng là chuỗi tốt nhất trong năm chuỗi trên môi trường thật – mà việc chọn ứng viên chỉ cần đúng thứ hạng chứ không cần đúng giá trị tuyệt đối. Trong năm chuỗi, ta sẽ chọn chuỗi đứng đầu ấy và áp dụng mômen xoắn đầu tiên của nó. Câu hỏi tin cậy mô hình đến đâu đã hiện diện ngay ở ví dụ nhỏ nhất này: ở đây giá trị dự đoán của mô hình sai, nhưng lựa chọn của nó vẫn đúng.

<!--en:42f34c92-->
Đó chính là phương pháp *bắn thử ngẫu nhiên* (random shooting): lấy mẫu nhiều chuỗi ứng viên $(a_0^{(j)}, \ldots, a_{n-1}^{(j)})$, dự đoán lợi tức của chúng theo

<!--en:4916ff17-->
trong đó $\hat r_t^{(j)}$ là phần thưởng mô hình dự đoán ở bước $t$ của ứng viên $j$, rồi giữ lại chuỗi tốt nhất. Tổng này không chiết khấu vì trên tầm nhìn 25 bước với $\gamma = 0.99$, hệ số chiết khấu chỉ làm thay đổi trọng số tối đa khoảng một phần năm. Tác nhân chỉ thực thi đúng mômen xoắn đầu tiên của chuỗi thắng cuộc; sang bước kế tiếp, nó quan sát trạng thái thực tế mới rồi lập kế hoạch lại từ đó. Đây chính là *điều khiển dự báo theo mô hình* (model-predictive control – MPC) tầm nhìn trượt ở :numref:`sec_optimal_control` vốn từng lập kế hoạch bằng phương trình chuyển động đã biết của con lắc; chỉ khác là giờ đây phép tìm kiếm diễn ra bên trong mô hình học được $\hat f_\phi$. Lập lại kế hoạch ở mọi bước giúp ngăn sai số mô hình tích lũy dọc theo quỹ đạo thực thi, bởi quan sát thực tế kế tiếp đã thay thế dự đoán trước khi sai số kịp phình to; tuy nhiên sai số ở những bước cuối của tầm nhìn kế hoạch vẫn chi phối việc mômen xoắn đầu tiên nào giành chiến thắng.

<!--en:197007b4-->
Hàm `plan` thực hiện quy trình trên cho cả một batch gồm $B$ trạng thái cùng lúc. Với mỗi trạng thái, nó làm nhiễu một kế hoạch cho trước bằng nhiễu Gauss để tạo ra 500 ứng viên (giữ nguyên chính kế hoạch gốc làm một ứng viên trong số đó), xén mômen xoắn vào đoạn $[-c, c]$, chạy toàn bộ ứng viên qua `rollout_model` rồi trả về chuỗi tốt nhất của từng trạng thái kèm lợi tức dự đoán tương ứng. Nhờ giữ lại kế hoạch gốc trong tập ứng viên, kế hoạch trả về không bao giờ có lợi tức dự đoán thấp hơn kế hoạch xuất phát. Mỗi hành động tiêu tốn $500 \times 25 = 12{,}500$ lần gọi đánh giá mô hình.

<!--en:66b8cddb-->
### Khởi động nóng

<!--en:bbb23120-->
Phép tìm kiếm nên bắt đầu từ kế hoạch gốc nào? Nếu không giữ lại tri thức gì từ bước trước, nó sẽ phải sinh mới hoàn toàn các chuỗi ngẫu nhiên ở mọi bước. Làm vậy là vứt bỏ kế hoạch vừa tìm được một bước trước đó (vốn nhiều khả năng là một kế hoạch tốt) và ép bộ tìm kiếm phải mò lại từ đầu một chuỗi vung lên đỉnh giữa 500 chuỗi ngẫu nhiên ở từng bước, khiến các mômen xoắn liên tiếp xuất phát từ những kế hoạch chẳng ăn nhập gì với nhau. Kỹ thuật *khởi động nóng* (warm start) tái sử dụng kế hoạch liền trước: vì mômen xoắn đầu tiên vừa được thực thi xong, ta dịch 24 bước còn lại lên trước một nấc, nối thêm mômen xoắn bằng không vào cuối, rồi lấy kế hoạch đã dịch này làm tâm để gây nhiễu tìm kiếm. Nhờ đó, một kế hoạch tốt chỉ cần tìm thấy một lần rồi được tinh chỉnh dần qua từng bước. :numref:`fig_rl_model_planning` minh họa một bước của phép tìm kiếm này.

<!--en:d1088e90-->
![Lập kế hoạch trong mô hình học được bằng bắn thử ngẫu nhiên có khởi động nóng. (a) Tại trạng thái $s_t$, các chuỗi hành động ứng viên lấy mẫu quanh kế hoạch bước trước đã dịch lên một nấc (đường nét đứt) được chạy qua $\hat f_\phi$ trong 25 bước và chấm điểm bằng tổng phần thưởng dự đoán (các con số bên phải); chỉ hành động đầu tiên của chuỗi tốt nhất (màu xanh dương) được đem ra thực thi. (b) Trạng thái thật kế tiếp hơi lệch một chút so với dự đoán (vòng tròn rỗng), và bộ lập kế hoạch lại bắt đầu tìm kiếm từ trạng thái thật đó xoay quanh kế hoạch tốt nhất của phần (a) đã dịch một bước. (c) Sai số vòng hở của mô hình phình dần theo tầm nhìn – một lý do buộc phải lập lại kế hoạch ở mọi bước. Trục tung và điểm số trong hình lấy từ một mô hình một chiều minh họa chứ không phải trực tiếp từ Pendulum; vì điểm số cộng dồn phần thưởng ở mọi bước (bao gồm cả chi phí vận tốc và mômen xoắn) nên chuỗi kết thúc gần vị trí thẳng đứng nhất không nhất thiết đạt điểm cao nhất.](../img/mdl-rl-model-planning.svg)

<!--en:47f308e4-->
Hàm `mpc` dựng một bộ điều khiển như vậy từ mô hình động lực. Các kế hoạch hiện hành được lưu trong bao đóng của hàm điều khiển (mỗi môi trường một kế hoạch, khởi tạo ở lần gọi đầu tiên); nhiễu tìm kiếm có độ lệch chuẩn đúng bằng giới hạn mômen xoắn $c = 2$. Trong các lượt chạy riêng biệt trên năm hạt giống (chấm điểm trên một bộ mười trạng thái xuất phát khác), chúng ta đã so sánh nó với bộ lập kế hoạch luôn lấy mới 500 chuỗi ngẫu nhiên đều ở mọi bước. Sau 600 bước thật, bộ lập kế hoạch khởi động nóng đạt điểm từ khoảng $-115$ đến $-155$ ở mọi lượt chạy, trong khi bộ lập kế hoạch lấy mẫu mới chỉ đạt từ $-165$ đến $-555$; thậm chí sau 1000 bước thật, bộ lấy mẫu mới vẫn kém hơn từ 40 đến 110 điểm trên tất cả các hạt giống.

<!--en:68067265-->
### Vung con lắc đứng lên chỉ sau vài lượt tương tác

<!--en:b48ae6e1-->
Bộ lập kế hoạch cần bao nhiêu bước tương tác thật? Hàm `mpc_run` bắt đầu bằng một lượt tương tác ngẫu nhiên. Sau đó, lặp lại ba vòng liên tiếp: khớp lại mô hình trên toàn bộ dữ liệu hiện có, chấm điểm bộ lập kế hoạch trên mười trạng thái xuất phát kiểm tra, rồi dùng chính bộ lập kế hoạch chạy thêm một lượt tương tác để thu thập dữ liệu mới; cuối cùng thực hiện thêm một lần khớp lại và chấm điểm chốt sổ. Như vậy bốn cột điểm số đo năng lực của bộ lập kế hoạch được dựng từ 200, 400, 600 và 800 bước thật.

<!--en:152d9293-->
Kết quả in ra dưới đây hiển thị lợi tức của bốn lượt thu thập dữ liệu cùng bốn cột điểm kiểm tra trên năm hạt giống:

<!--en:9b123c58-->
Điểm số bao nhiêu được coi là tốt? Xuất phát từ mười trạng thái kiểm tra, một bộ điều khiển vung lên và giữ thăng bằng tốt gần như không mất điểm nào ở trạng thái đầu nằm sát đỉnh trên, và mất khoảng 250 đến 320 điểm ở mỗi trạng thái trong năm trạng thái nằm gần đáy dưới – tính trung bình toàn bộ mất khoảng 170 điểm. Actor-critic mềm ở :numref:`sec_sac` (khi chấm điểm actor tham lam theo đúng cách này sau mỗi lượt) hội tụ quanh mức $-170$ và lần đầu vượt mốc $-200$ sau khoảng 5000 đến 7500 bước với tỷ lệ một bước cập nhật trên mỗi bước môi trường.

<!--en:b7e9e816-->
Chỉ sau 600 bước thật (tức ba lượt tương tác), bộ lập kế hoạch đã đạt điểm từ khoảng $-165$ đến $-215$ trên mọi lượt chạy – tiệm cận mức tối ưu trên – và sau 800 bước thì đạt từ $-170$ đến $-195$. Nó lần đầu chạm mốc $-200$ sau khoảng 200 đến 800 bước thật, đa số đạt ngay ở mốc 600 bước. Trên ba trong năm hạt giống, chỉ riêng mô hình khớp từ một lượt ngẫu nhiên đầu tiên đã tạo ra bộ lập kế hoạch đạt điểm từ $-175$ đến $-340$, bỏ xa mức $-1{,}000$ trở xuống của chính sách ngẫu nhiên. Ở hai hạt giống còn lại (hạt giống 3 và 4), bộ lập kế hoạch đầu tiên thất bại với điểm số quanh $-1{,}500$; một hoặc hai lượt thu thập đầu của nó cũng thất bại theo, nhưng tới mốc 600 bước thật thì chính bộ lập kế hoạch ấy đã thành công.

<!--en:1d277183-->
### Độ phủ dữ liệu

<!--en:4cb692f6-->
Hai hạt giống học chậm đúng là hai hạt giống có lượt chạy ngẫu nhiên đầu tiên mất nhiều điểm nhất (khoảng $1{,}500$ và $1{,}700$ điểm): các mômen xoắn ngẫu nhiên chưa một lần nhấc nổi con lắc lên quá phương ngang. Hãy lấy mô hình chỉ mới khớp trên một lượt ngẫu nhiên đầu tiên ấy của từng hạt giống (giống như ở bảng sai số trước đó), nhưng đem kiểm tra dọc theo chính các lượt tương tác do bộ lập kế hoạch tạo ra về sau thay vì kiểm tra trên một lượt ngẫu nhiên thứ hai:

<!--en:3f583262-->
Ở các hạt giống từ 0 đến 2, sai số dọc theo quỹ đạo của bộ lập kế hoạch khởi đầu nhỏ không kém gì trên dữ liệu ngẫu nhiên (chỉ một phần nhỏ của độ sau một bước) rồi tăng lên vài chục độ sau 25 bước. Những lượt chạy này dành phần lớn thời gian ở gần vị trí thẳng đứng phía trên – điểm cân bằng không bền nơi chỉ một sai số góc dự đoán rất nhỏ cũng quyết định con lắc đổ sang bên nào. Trái lại, ở hạt giống 3 và 4, sai số đã lên tới vài độ chỉ ngay sau một bước và vọt lên hàng chục độ sau năm bước. Mô hình chỉ chính xác tại vùng mà dữ liệu huấn luyện từng đi qua và đoán sai ở những vùng còn lại. Trên bài toán mặt hồ đóng băng, một cặp trạng thái–hành động chưa từng thử qua trông chẳng có giá trị gì dưới con mắt của mô hình đếm tần suất; còn ở đây, mạng nơ-ron ngoại suy vào nửa vòng tròn phía trên mà nó chưa từng thấy, và phép ngoại suy đó bị sai. Chính những nỗ lực thất bại của bộ lập kế hoạch đã tự sửa lỗi này: một cú thử vung lên, dù thất bại, vẫn đưa con lắc lên cao hơn hẳn các mômen xoắn ngẫu nhiên và ghi lại quy luật chuyển động thật tại vùng cao đó. Ở lần khớp lại kế tiếp, mô hình đã có dữ liệu tại những trạng thái ấy nên kế hoạch dựng trên nó thành công. Bộ lập kế hoạch tự động khám phá mà không cần bất kỳ quy tắc khám phá tường minh nào, bởi nó luôn lao tới nơi mô hình hứa hẹn phần thưởng cao, và bất cứ nơi nào mô hình hứa sai đều lập tức được dữ liệu thực tế hiệu chỉnh.

<!--en:81281258-->
### Chi phí của một bước tương tác thật

<!--en:3fe68179-->
Bộ lập kế hoạch lần đầu vượt mốc $-200$ sau 200 đến 800 bước thật. Đo trên cùng thang điểm trung bình mười trạng thái xuất phát ấy, actor-critic mềm lần đầu đạt $-200$ sau khoảng 5000 đến 7500 bước thật khi cập nhật một bước gradient trên mỗi bước môi trường, và sau khoảng 1600 đến 4000 bước thật khi tăng lên mười bước gradient trên mỗi bước môi trường (chạy trực tiếp mã nguồn của :numref:`sec_sac` với nhiệt độ học tự động, năm hạt giống mỗi cấu hình, tính gộp cả một nghìn bước khởi động ngẫu nhiên ban đầu). Xét trên trục số bước môi trường, bộ lập kế hoạch tiết kiệm gấp khoảng mười lần so với cấu hình thứ nhất và gấp vài lần so với cấu hình thứ hai.

<!--en:15ef39a8-->
Trục chi phí còn lại là tính toán. Mỗi hành động của bộ lập kế hoạch là cả một cuộc tìm kiếm gồm 12 500 lần đánh giá mô hình (mất vài mili-giây trên một nhân CPU đối với mạng nhỏ này), cộng thêm một đợt khớp lại một nghìn bước Adam sau mỗi lượt tương tác. Trong khi đó, actor-critic mềm chỉ tốn một hoặc mười bước gradient trên ba mạng nhỏ ở mỗi bước thật, và lúc hành động chỉ cần đúng một lượt lan truyền xuôi qua mạng actor. Trên robot thực tế, toàn bộ phép tìm kiếm còn phải hoàn tất gọn trong một chu kỳ điều khiển – ở đây là 0.05 giây. Mô hình thế giới không biến việc học thành miễn phí: nó chỉ chuyển dịch chi phí từ kinh nghiệm tương tác (vốn khan hiếm trên phần cứng robot) sang năng lực tính toán (vốn khan hiếm trên bộ vi điều khiển của robot).

<!--en:4d849b71-->
## Tìm kiếm trong vai trò cải thiện chính sách

<!--en:15c62343-->
### Tìm kiếm khởi mầm từ mạng actor

<!--en:017481e2-->
Bộ lập kế hoạch chưa hề có mạng chính sách. Mọi hành động đều đòi hỏi chạy lại cả một cuộc tìm kiếm, và những gì nó tìm ra không được lưu giữ lại ở đâu ngoại trừ gián tiếp qua mô hình động lực và kế hoạch dịch bước liền trước. Một mạng chính sách sẽ ra quyết định chỉ bằng một lượt lan truyền xuôi và khái quát hóa qua các trạng thái, nhưng mạng đó cần được huấn luyện, mà :numref:`sec_sac` từng tốn hàng nghìn bước mới huấn luyện xong một mạng như vậy thông qua critic. Liệu chính bộ tìm kiếm có thể đứng ra huấn luyện mạng chính sách được không?

<!--en:9613b242-->
Hãy phát động phép tìm kiếm từ chính kế hoạch do mạng chính sách đề xuất. Gọi actor là mạng ánh xạ mỗi trạng thái sang một mômen xoắn $\bar a_\theta(s)$. Bên trong mô hình, kế hoạch của actor xuất phát từ trạng thái $s$ là chuỗi mômen xoắn mà nó lần lượt chọn dọc theo quỹ đạo dự đoán của chính mình: $a_0 = \bar a_\theta(s)$, sinh $\hat s_1$ từ $\hat f_\phi(s, a_0)$, chọn $a_1 = \bar a_\theta(\hat s_1)$, và cứ thế tiếp tục đủ $n$ bước. Hàm `actor_plan` tính kế hoạch này cho một batch trạng thái. Hàm `improve` chuyển kế hoạch đó cho `plan` thế vào chỗ của kế hoạch bước trước đã dịch – giữ nguyên 500 ứng viên và cùng mức nhiễu – rồi trả về mômen xoắn đầu tiên của ứng viên tốt nhất.

<!--en:28d65407-->
Vì bản thân kế hoạch của actor đã là một trong các ứng viên, phép tìm kiếm luôn trả về hành động thuộc một kế hoạch có lợi tức dự đoán ít nhất cũng cao bằng kế hoạch của actor. Xét bên trong mô hình và trên tầm nhìn $n$ bước, tìm kiếm khởi mầm từ chính sách không bao giờ tệ hơn chính sách đó. Đây chính là bước cải thiện tham lam của lặp chính sách ở :numref:`subsec_vi_policy_iteration` – tại mọi trạng thái luôn chọn một hành động ít nhất tốt ngang hành động của chính sách hiện tại theo thang giá trị của chính chính sách đó; còn ở đây vị giám khảo là dự đoán của mô hình trong 25 bước kế tiếp. Tất nhiên, đảm bảo này chỉ có hiệu lực bên trong mô hình và trong phạm vi tầm nhìn hữu hạn: một mô hình sai vẫn có thể chứng nhận nhầm cho hành động kém hơn, và một kế hoạch dừng ở bước 25 không thể định giá những gì xảy ra xa hơn nữa.

<!--en:65cc1a75-->
### Chưng cất kết quả vào mạng actor

<!--en:3fce70ae-->
Một khi phép tìm kiếm đã tốt hơn actor, ta có thể huấn luyện actor bắt chước lại bộ tìm kiếm. Đây chính là sao chép hành vi của :numref:`sec_imitation` với bộ tìm kiếm đóng vai chuyên gia: gán nhãn các trạng thái bằng `improve` rồi hồi quy mômen xoắn của actor theo các nhãn đó bằng sai số bình phương (do mômen xoắn liên tục). Actor dùng lớp `d2l.SquashedGaussianPolicy` từ :numref:`sec_sac` – một mạng hai tầng có trung bình Gauss được nén qua hàm $c \tanh$ vào miền mômen xoắn hợp lệ; ở đây ta chỉ huấn luyện phần trung bình đã nén $\bar a_\theta(s) = c \tanh \mu_\theta(s)$ (với $\mu_\theta$ là trung bình Gauss như ở mục đó), tức đại lượng mà phương thức `act_greedy` trả về. Hàm `make_actor` khởi tạo actor kèm bộ tối ưu Adam, còn `distill` chạy 1000 bước Adam cho bài toán hồi quy này.

<!--en:9f7a3491-->
`distill_step` là một bước hồi quy Adam đã biên dịch, được gắn với actor và bộ tối ưu một lần trong mỗi lời gọi `distill` thông qua `nnx.cached_partial`, giống hệt cách `model_step` gắn với mô hình động lực.

<!--en:1da91b95-->
Mỗi vòng của `search_and_distill` (:numref:`fig_rl_search_distill`) khớp lại mô hình, dùng bộ tìm kiếm gán nhãn cho 200 trạng thái lấy ngẫu nhiên từ kho lưu trữ, chưng cất các nhãn này vào actor, rồi thu thập thêm một lượt tương tác thật bằng cách hành động trực tiếp với bộ tìm kiếm. Chỉ các nhãn mới của vòng hiện tại mới dùng để huấn luyện actor; nhãn từ các vòng trước không được giữ lại. Việc hành động bằng bộ tìm kiếm giúp mỗi lượt tương tác thu thập đạt chất lượng cao nhất trong khả năng của mô hình và actor hiện hành, đưa dữ liệu vươn tới đúng những trạng thái mà một bộ điều khiển tốt sẽ ghé thăm. Nếu bổ sung thêm một nhánh dự đoán giá trị cho từng trạng thái, thay bằng tìm kiếm cây trên các nước đi rời rạc và dùng bộ đệm lưu giữ mục tiêu tìm kiếm qua nhiều ván đấu, vòng lặp hành động bằng tìm kiếm – gán nhãn – chưng cất này chính là vòng lặp cốt lõi của AlphaZero.

<!--en:1ac764e7-->
![Một vòng tìm kiếm và chưng cất. Mô hình được khớp lại trên toàn bộ bước chuyển tiếp đã lưu; phép tìm kiếm khởi mầm từ actor gán nhãn cho 200 trạng thái trong kho; actor được hồi quy khớp vào các nhãn đó; và một lượt tương tác thật thực hiện bằng bộ tìm kiếm sẽ cung cấp các bước chuyển tiếp mới cho vòng kế tiếp.](../img/mdl-rl-search-distill.svg)

<!--en:38abf4f6-->
Ở mỗi vòng, vòng lặp ghi lại lợi tức của lượt tương tác thu thập bằng tìm kiếm cùng điểm số của một mình mạng actor khi tự hành động hoàn toàn không có tìm kiếm; khi kết thúc toàn bộ các vòng, nó chấm điểm thêm phương án hành động có tìm kiếm trên mười trạng thái xuất phát chuẩn. Hai đường cong đo hai đại lượng khác nhau: đường thứ nhất chỉ là một lượt huấn luyện duy nhất mỗi vòng xuất phát từ trạng thái ngẫu nhiên bất kỳ của lượt đó nên biến động theo điểm xuất phát không kém gì theo năng lực tác nhân (gặp một góc xuất phát khó là tạo ngay một hõm sụt xuống); đường thứ hai là trung bình trên mười trạng thái kiểm tra cố định – thước đo dùng chung xuyên suốt mục này.

<!--en:a6e5b741-->
Tám vòng lặp nối tiếp sau một lượt ngẫu nhiên ban đầu, nên actor ở vòng thứ $r$ đã trải qua $200 r$ bước thật. Ta chạy ba hạt giống và vẽ đường trung vị kèm dải biến thiên qua các hạt giống:

<!--en:76c85a93-->
### Vòng lặp tìm kiếm và chưng cất

<!--en:371312e0-->
Khi hành động kèm tìm kiếm, tác nhân vung được con lắc lên đỉnh chỉ sau hai hoặc ba vòng trên cả ba lượt chạy hiển thị, và sau tám vòng đạt điểm từ khoảng $-185$ đến $-245$ trên mười điểm xuất phát – sát nút bộ lập kế hoạch khởi động nóng ở trên trong đa số lượt chạy. Bản thân mạng actor khi chạy độc lập cũng tiến bộ trên mọi lượt chạy, từ mức khoảng $-900$ đến $-1{,}600$ sau vòng đầu tiên lên mức khoảng $-190$ đến $-1{,}100$ sau vòng thứ tám, dù điểm số của nó có thể sụt hàng trăm điểm giữa hai vòng liên tiếp. Mạng nơ-ron đã học được một phần tri thức của bộ tìm kiếm, nhưng khi tự xoay xở một mình thì vẫn hụt hơi.

<!--en:889cc4d8-->
Bản thân các lượt chạy trên chưa chỉ ra vì sao mạng actor độc lập lại hụt hơi, và có ba nguyên nhân khả dĩ. Thứ nhất là hiện tượng lệch phân phối mà :numref:`sec_imitation` từng đo trên bài toán mặt hồ: các trạng thái đem gán nhãn được lấy từ kho lưu trữ, mà ngoại trừ lượt ngẫu nhiên đầu tiên thì đó đều là những trạng thái do bộ tìm kiếm ghé thăm. Một actor bắt chước chưa hoàn hảo khi tự hành động một mình sẽ trôi dạt sang những vùng trạng thái có rất ít nhãn và sai số cứ thế tích lũy tại đó; trên mặt hồ, DAgger (:numref:`subsec_il_dagger`) đã sửa lỗi này bằng cách gán nhãn trực tiếp trên các trạng thái do chính bộ học đi qua. Thứ hai là kích thước tập huấn luyện quá nhỏ: mỗi vòng chỉ huấn luyện actor trên 200 nhãn mới rồi vứt bỏ nhãn các vòng trước, trong khi DAgger gộp tích lũy nhãn qua mọi vòng và AlphaZero lưu mục tiêu tìm kiếm trong bộ đệm lớn. Thứ ba nằm ở chính bản thân các nhãn: mỗi nhãn là mômen xoắn đầu tiên của ứng viên tốt nhất trong 500 mẫu thử ngẫu nhiên nên mang khá nhiều nhiễu. Bài tập :exref:`ex_model-based-dagger` tách bạch hai nguyên nhân đầu tiên. Bản thân AlphaZero khi thi đấu thực tế vẫn chạy tìm kiếm, nên mạng nơ-ron của nó chỉ cần cung cấp điểm khởi đầu thật tốt cho bộ tìm kiếm là đủ. Khi đó tìm kiếm và mạng nơ-ron nâng đỡ lẫn nhau: actor tốt hơn giúp khởi mầm cuộc tìm kiếm sắc bén hơn, rồi cuộc tìm kiếm sắc bén hơn lại dạy ngược cho actor.

<!--en:ba12708c-->
### Dùng các bước chuyển tiếp tưởng tượng làm dữ liệu

<!--en:8fc44cdd-->
Mô hình thế giới cũng có thể cấp dữ liệu cho một bộ học không hề có bộ lập kế hoạch. Dyna :cite:`Sutton.1990` đan xen các bước tương tác thật với các bước cập nhật trên dữ liệu chuyển tiếp lấy mẫu từ mô hình, và tối ưu hóa chính sách dựa trên mô hình (MBPO) :cite:`Janner.Fu.Zhang.ea.2019` áp dụng đúng ý tưởng ấy cho actor-critic mềm: cứ sau vài trăm bước, nó khớp lại mô hình, cho actor hiện tại chạy thử vài bước ngắn bên trong mô hình xuất phát từ các trạng thái trong bộ đệm phát lại, rồi lấp đầy phần lớn mỗi batch huấn luyện bằng những bước chuyển tiếp tưởng tượng đó (:numref:`fig_rl_branched_rollouts`). Dữ liệu tưởng tượng dồi dào tới đâu chỉ tùy thuộc năng lực tính toán cho phép. Tuy nhiên, sai số của mô hình sẽ thâm nhập vào mục tiêu của critic, và việc giới hạn độ dài nhánh tưởng tượng thật ngắn chính là cách MBPO kìm hãm sai số tích lũy đã đo ở trên.

<!--en:433be11a-->
![Minh họa các nhánh chạy thử ngắn rẽ ra từ dữ liệu thật. Những nhánh tưởng tượng ngắn (màu cam, nét đứt) – ở đây mỗi nhánh chỉ gồm ba bước mô hình – bắt đầu từ các trạng thái thật trong bộ đệm phát lại (màu xanh dương), nhờ vậy sai số mô hình (dải tô mờ) chỉ tích lũy qua vài bước ngắn. Ngược lại, một lượt tưởng tượng kéo dài liên tục từ trạng thái đầu tiên (màu xám, chấm tròn) nhanh chóng trôi dạt xa khỏi vùng dữ liệu.](../img/mdl-rl-branched-rollouts.svg)

<!--en:67e3c977-->
Cách làm này có giúp giảm số bước thật trên Pendulum không? Chúng ta đã chạy actor-critic mềm với nhiệt độ cố định ở 0.2, mười bước gradient trên mỗi bước môi trường và các batch pha trộn 5% bước chuyển tiếp thật với 95% bước chuyển tiếp tưởng tượng từ các nhánh chạy ba bước (khớp lại mô hình sau mỗi 250 bước). Trên năm hạt giống, actor tham lam lần đầu đạt $-200$ trở lên sau 1500 đến 3000 bước; khi bỏ mô hình đi và giữ nguyên tốc độ mười lần cập nhật mỗi bước, nó chỉ mất 1500 đến 2500 bước. (Các lượt chạy này dùng một bộ mười điểm xuất phát cố định khác dễ hơn bộ chuẩn của ta đôi chút nên chạm mốc $-200$ sớm hơn các con số trích dẫn ở trên.) Khi đặt ngang tỷ số cập nhật, các bước chuyển tiếp tưởng tượng không hề làm giảm số bước thật cần thiết. Phần lớn lợi ích mà MBPO vượt trội so với actor-critic mềm cập nhật một lần mỗi bước thực chất có thể đến từ số lần cập nhật tăng thêm trên mỗi bước thật – điều mà riêng bộ đệm phát lại đã đáp ứng được mà không cần mô hình; quả vậy, một bộ học không mô hình chạy ở tỷ số cập nhật cao kèm tổ hợp nhiều critic để kìm hãm hiện tượng ước lượng quá cao cũng đạt hiệu quả mẫu ngang ngửa MBPO :cite:`Chen.Wang.Zhou.ea.2021`. Bài tập :exref:`ex_model-based-dyna` tái hiện phép đối chiếu này. Mô hình động lực phát huy giá trị lớn nhất ở đúng vai trò mà mục này đã khai thác: nhìn trước tương lai trước khi ra quyết định và chưng cất kết quả tìm kiếm thành chính sách. Tổ hợp nhiều mô hình tự nhận biết vùng bất định, mô hình hoạt động trên không gian trạng thái tiềm ẩn học được và các phép tìm kiếm kết thúc bằng hàm giá trị học được sẽ đưa những ý tưởng này đi xa hơn nữa; :numref:`sec_deep_rl-further-reading` giới thiệu chi tiết về chúng.

<!--en:771073f7-->
Giờ đây ta đã biết cách khớp mô hình động lực học chỉ từ vài trăm bước, lập kế hoạch xuyên qua nó và dạy lại chính sách những gì phép tìm kiếm khám phá được. Mọi bước đi vừa qua chỉ tin cậy mô hình tại những vùng mà các lượt tương tác đã ghé thăm và chỉ trong tầm nhìn 25 bước, đồng thời luôn có thể kiểm chứng niềm tin đó bằng cách hành động thực tế rồi khớp lại mô hình. :numref:`sec_offline` sẽ tước bỏ quyền hành động thử nghiệm ấy: dữ liệu chỉ còn là một bản nhật ký cố định, và bất kỳ lời hứa hẹn nào của mô hình hay hàm giá trị vượt ra ngoài bản nhật ký đó đều không bao giờ kiểm chứng được nữa.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:ff792294-->
Mỗi bước chuyển tiếp ghi lại quy luật vận động của môi trường, và một mạng nơ-ron khớp trên các bước chuyển tiếp bằng bình phương tối thiểu, $\hat f_\phi(s, a) \to (\hat s', \hat r)$, mở rộng mô hình đếm tần suất của bài toán mặt hồ sang không gian trạng thái liên tục. Sai số một bước của nó rất nhỏ nhưng tích lũy dần dọc theo quỹ đạo tự hồi quy, và trở nên rất lớn ở bất cứ vùng nào dữ liệu chưa từng đi qua. Điều khiển dự báo theo mô hình tìm kiếm các chuỗi mômen xoắn bên trong mô hình, thực thi mômen xoắn đầu tiên rồi lập kế hoạch lại ở bước kế tiếp; kết hợp khởi động nóng, bộ lập kế hoạch dựng từ một đến ba lượt tương tác đã vung được con lắc đứng lên chỉ sau vài trăm bước thật (trong khi actor-critic mềm cần tới hàng nghìn bước), đổi lại mỗi hành động tiêu tốn hàng nghìn lần đánh giá mô hình. Phép tìm kiếm khởi mầm từ một chính sách không bao giờ dự đoán lợi tức thấp hơn bản thân chính sách đó nên đóng vai trò cải thiện chính sách, và hồi quy mạng actor theo hành động của bộ tìm kiếm giúp chuyển giao một phần mức cải thiện ấy sang mạng; tuy nhiên khi tự hành động một mình thì actor vẫn tụt lại phía sau. Nhãn huấn luyện của nó chủ yếu nằm trên các trạng thái của bộ tìm kiếm, số lượng mỗi vòng ít và còn nhiều nhiễu – các lượt chạy ở đây chưa tách bạch yếu tố nào trong ba yếu tố đó quyết định nhiều nhất. Cuối cùng, việc dùng các bước chuyển tiếp tưởng tượng làm dữ liệu huấn luyện không làm giảm số bước thật của actor-critic mềm khi so sánh ở cùng số lần cập nhật trên mỗi bước.

<!--en:2294243a-->
## Bài tập

<!--en:da6d42b2-->
1. [code] **Độ sâu của kế hoạch.** Bộ lập kế hoạch hiện nhìn trước $n = 25$ bước.
    1. Trước khi chạy mã, hãy dựa vào hai bảng sai số trong mục này để dự đoán điều gì sẽ xảy ra với điểm kiểm tra khi đặt $n = 10$ và khi đặt $n = 50$ (giữ nguyên 500 ứng viên).
    1. Hãy chạy `mpc_run` với cả hai độ sâu trên ba hạt giống và so sánh điểm số sau 600 bước thật với kết quả của $n = 25$.
    1. Một cú vung từ đáy lên đỉnh cần vài chục bước lấy đà. Hãy giải thích kết quả ở $n = 10$ dựa trên những gì lợi tức dự đoán của nó phân biệt được và không phân biệt được, còn kết quả ở $n = 50$ dựa trên các bảng sai số. Chi phí tính toán của một hành động thay đổi theo $n$ như thế nào?
   :exlabel:`ex_model-based-horizon`

<!--en:03aeb26d-->
1. [code] **Cần bao nhiêu dữ liệu ngẫu nhiên.** Hạt giống 3 và 4 cần tới các lượt chạy thất bại của chính bộ lập kế hoạch thì mô hình mới phủ tới nửa vòng tròn phía trên.
    1. Với cả hai hạt giống đó, hãy khớp mô hình trên một, hai và năm lượt tương tác ngẫu nhiên. Báo cáo độ cao lớn nhất mà con lắc từng chạm tới trong tập dữ liệu (giá trị $\cos\vartheta$ lớn nhất) cùng sai số 25 bước của từng mô hình dọc theo các lượt tương tác của bộ lập kế hoạch giống như trong bảng độ phủ.
    1. Một bộ lập kế hoạch chỉ dựng thuần túy từ dữ liệu ngẫu nhiên cần bao nhiêu lượt ngẫu nhiên để vung lên thành công từ đa số điểm xuất phát kiểm tra? Hãy so sánh với con số 600 bước khi thu thập bằng chính các lượt chạy của bộ lập kế hoạch và giải thích sự khác biệt.
   :exlabel:`ex_model-based-data`

<!--en:c333293f-->
1. [code] **Phương pháp entropy chéo.** *Phương pháp entropy chéo* :cite:`Rubinstein.Kroese.2004` lặp lại phép bắn thử ngẫu nhiên nhiều vòng cho mỗi hành động và khớp lại phân phối lấy mẫu theo nhóm ứng viên tốt nhất.
    1. Hãy sửa hàm `plan` để chạy năm vòng lặp: sau mỗi vòng, gán kỳ vọng và độ lệch chuẩn của từng mômen xoắn trong kế hoạch bằng kỳ vọng và độ lệch chuẩn tính trên 50 ứng viên tốt nhất trong 500 ứng viên, rồi lấy mẫu 500 ứng viên kế tiếp từ phân phối Gauss mới này.
    1. Hãy so sánh điểm kiểm tra sau 600 bước thật và số lần đánh giá mô hình trên mỗi hành động với phương pháp bắn thử ngẫu nhiên khởi động nóng của mục này.
    1. Hãy chạy phương pháp entropy chéo mà không dùng khởi động nóng (mỗi bước đều xuất phát từ kỳ vọng mômen xoắn bằng không và độ lệch chuẩn bằng $c$). Việc tinh chỉnh nhiều vòng ngay trong một bước có thay thế được việc kế thừa tinh chỉnh qua các bước liên tiếp không?
   :exlabel:`ex_model-based-cem`

<!--en:8f002f2a-->
1. [code] **Sự bất đồng làm tín hiệu đo độ tin cậy.** ● Một tổ hợp nhiều mô hình có thể tự cho biết vùng nào nó chưa nắm chắc :cite:`Chua.Calandra.McAllister.ea.2018`.
    1. Với hạt giống 3 và 4, hãy khớp ba mô hình có hạt giống khởi tạo khác nhau trên cùng lượt chạy ngẫu nhiên đầu tiên. Dọc theo các lượt chạy của bộ lập kế hoạch, hãy so sánh mức độ bất đồng giữa ba mô hình (độ lệch chuẩn giữa ba góc dự đoán) với sai số của dự đoán trung bình sau 1, 5 và 25 bước. Mức độ bất đồng lớn có dự báo đúng sai số lớn không?
    1. Hãy chấm điểm từng ứng viên trong `plan` bằng lợi tức dự đoán trung bình của ba mô hình trừ đi $\kappa$ nhân tổng mức bất đồng cộng dồn qua các bước, ứng với $\kappa \in \{0, 1, 10\}$. Lượt chạy MPC đầu tiên của hạt giống 3 và 4 thay đổi như thế nào?
    1. Hãy lặp lại phần b nhưng đổi thành dấu cộng (tức dùng $-\kappa$ để thưởng cho sự bất đồng). Dấu nào phù hợp với tác nhân vẫn còn được phép thu thập thêm dữ liệu, và dấu nào phù hợp với tác nhân không được phép thu thập thêm?
   :exlabel:`ex_model-based-ensemble`

<!--en:33616801-->
1. [code] **Gán nhãn trên trạng thái của chính actor.** ● Vòng lặp trong mục này thu thập các lượt tương tác bằng cách hành động kèm tìm kiếm và ở mỗi vòng chỉ huấn luyện actor trên 200 nhãn của riêng vòng đó.
    1. Hãy giữ nguyên cách thu thập bằng tìm kiếm nhưng gộp tích lũy nhãn: nối thêm các trạng thái và mômen xoắn đã gán nhãn của mỗi vòng vào một tập dữ liệu lớn dần rồi chưng cất actor trên toàn bộ tập đó. Chạy năm hạt giống và so sánh điểm số từng vòng của actor với kết quả trong mục này.
    1. Bây giờ hãy thu thập lượt tương tác của mỗi vòng chỉ bằng riêng mạng actor (`actor.act_greedy`), dùng `improve` gán nhãn các trạng thái trong những lượt do actor đi qua, và gộp tích lũy nhãn như ở phần (a). Đây chính là thuật toán DAgger của :numref:`sec_imitation` với bộ tìm kiếm đóng vai chuyên gia. Trong ba phiên bản, phiên bản nào cho ra mạng actor ổn định nhất, và phép so sánh này nói lên điều gì về các nguyên nhân được nêu trong bài?
    1. Ở một số hạt giống, phiên bản DAgger có thể không bao giờ vung nổi con lắc lên đỉnh. Hãy kiểm tra dữ liệu của một lượt chạy như vậy và dùng bảng độ phủ của mục này để giải thích nguyên nhân thất bại. Làm thế nào để kết hợp hai cách thu thập dữ liệu lại với nhau?
   :exlabel:`ex_model-based-dagger`

<!--en:f1707e36-->
1. [extended] **Bước chuyển tiếp tưởng tượng cho actor-critic mềm.** ●● Tối ưu hóa chính sách dựa trên mô hình :cite:`Janner.Fu.Zhang.ea.2019` huấn luyện actor-critic mềm trên các bước chuyển tiếp do mô hình tưởng tượng ra.
    1. Hãy chép `train_sac` từ :numref:`sec_sac` sang notebook của bạn. Sau giai đoạn khởi động, cứ mỗi 250 bước môi trường, hãy khớp lại một `DynamicsModel` trên bộ đệm phát lại rồi cho actor hiện tại chạy thử ba bước bên trong mô hình xuất phát từ 2000 trạng thái lấy trong bộ đệm. Lưu các bước chuyển tiếp tưởng tượng của bốn đợt khớp gần nhất vào một `d2l.ReplayBufferC` thứ hai và lấy 95% dữ liệu của mỗi batch huấn luyện từ bộ đệm thứ hai này.
    1. Với mười lần cập nhật trên mỗi bước môi trường, hãy chạy năm hạt giống trong 4000 bước và chấm điểm actor tham lam trên mười trạng thái xuất phát kiểm tra sau mỗi 250 bước. Chạy thêm nhánh đối chứng – giữ nguyên vòng lặp nhưng bỏ mô hình đi – trên cùng các hạt giống đó. Báo cáo bước đầu tiên mà mỗi lượt chạy đạt $-200$ trở lên.
    1. Vì sao nhánh đối chứng bắt buộc phải dùng cùng số lần cập nhật trên mỗi bước môi trường? Hãy lặp lại cả hai nhánh ở mức một lần cập nhật mỗi bước và giải thích sự khác biệt.
    1. Hãy đổi độ dài nhánh chạy thử tưởng tượng thành một bước và mười bước. Bảng sai số trong mục này dự đoán kết quả sẽ ra sao, và thực tế bạn quan sát thấy gì?
   :exlabel:`ex_model-based-dyna`

<!--en:499cb71b-->
1. [code] **Nhìn trước kết hợp hàm giá trị.** Bộ lập kế hoạch của mục này chỉ cộng phần thưởng trên một tầm nhìn cố định và bỏ qua toàn bộ phần phía sau đó. Khi có thêm hàm giá trị, tầm nhìn có thể rút xuống chỉ còn một bước.
    1. Trên CartPole, hãy khớp một `DynamicsModel` có trạng thái bốn chiều trên 5000 bước chuyển tiếp thu từ hành động ngẫu nhiên; dùng quy tắc đã biết của CartPole trên góc thanh và vị trí xe để xác định sự kiện kết thúc lượt.
    1. Hãy huấn luyện DQN của :numref:`sec_dqn` trong 10 000 bước rồi hành động tham lam theo hai cách: theo $\operatorname{argmax}_a Q(s, a)$, và theo phép nhìn trước một bước $\operatorname{argmax}_a \big[\hat r(s, a) + \gamma \max_{a'} Q(\hat s'(s, a), a')\big]$. So sánh lợi tức trung bình trên 20 lượt tương tác qua năm hạt giống.
    1. Hãy lặp lại phép so sánh sau 40 000 bước huấn luyện DQN. Khi nào phép nhìn trước mang lại lợi ích, và khi nào sai số của mô hình động lực lấn át phần giá trị mà nó đóng góp?
   :exlabel:`ex_model-based-cartpole`

<!--en:1353574c-->
[Thảo luận](https://d2l.discourse.group/t/36872)

<!--en:b5ae5fe4-->
RL sâu dựa trên mô hình: học mô hình thế giới và lập kế hoạch<br>**hồi quy động lực học · sai số tích lũy khi chạy tự hồi quy · MPC bắn thử ngẫu nhiên · khởi động nóng · chưng cất chính sách · Dyna và MBPO**

<!--en:8c9c520e-->
::: {.slide title="Vì sao mỗi bước chuyển tiếp dạy được nhiều hơn một giá trị vô hướng"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:28787bf3-->
- **Tín hiệu giám sát giàu thông tin hơn:** SAC không mô hình chỉ trích xuất một mục tiêu critic vô hướng 1 chiều $y_t \in \mathbb{R}$ từ mỗi bước, trong khi mô hình thế giới hồi quy trên toàn bộ vector vật lý 4 chiều $(s_{t+1} - s_t, r_t) \in \mathbb{R}^4$.

<!--en:80dde352-->
- **Từ hàng nghìn bước xuống vài trăm bước:** Lập kế hoạch trong mô hình động lực học được $\hat{f}_\phi$ vung được Pendulum lên đỉnh chỉ sau **1 đến 3 lượt tương tác ($200$–$600$ bước thật)**.

<!--en:6769363b-->
::: {.slide title="Khớp mô hình động lực học nơ-ron bằng bình phương tối thiểu"}

<!--en:ddf4a183-->
[Hồi quy mô hình thế giới]{.kicker}

<!--en:c095ae31-->
- **1. Dự đoán độ biến thiên trạng thái ($s' - s$):** Qua khoảng $\Delta t = 0.05\text{ s}$, $s' \approx s$; dự đoán phần dư $\Delta s = s' - s$ kèm kết nối tắt $\hat{s}' = s + \Delta\hat{s}$ giúp tập trung năng lực biểu diễn vào lượng thay đổi.

<!--en:5af98b90-->
- **2. Chuẩn hóa từng tọa độ:** Chuẩn hóa điểm Z cho mọi chiều đầu vào và mục tiêu ngăn không cho phần thưởng có phương sai lớn $r \in [-16.2, 0]$ lấn át hàm mất mát $L_2$.

<!--en:333f94f6-->
::: {.slide title="Kiến trúc DynamicsModel và phép chuẩn hóa" only="pytorch"}

<!--en:2faeb046-->
[Lập trình mô hình]{.kicker}

<!--en:94fac2ce-->
`DynamicsModel` dùng MLP 2 tầng ẩn với $64$ đơn vị kích hoạt trơn `SiLU` và lưu trực tiếp các thống kê chuẩn hóa của tập dữ liệu $(\mu_x, \sigma_x, \mu_y, \sigma_y)$ bên trong mô-đun:

<!--en:67352da1-->
::: {.slide title="Kiến trúc DynamicsModel và phép chuẩn hóa (tiếp)" only="pytorch"}

<!--en:2faeb046-2-->
[Lập trình mô hình]{.kicker}

<!--en:fddc0747-->
Hàm `forward` ánh xạ đầu ra mạng về lại đơn vị dữ liệu gốc, còn `make_model` ghép đôi mô hình với bộ tối ưu Adam của nó:

<!--en:6755f4f1-->
::: {.slide title="Kiến trúc DynamicsModel và phép chuẩn hóa (khớp dữ liệu)" only="pytorch"}

<!--en:2faeb046-3-->
[Lập trình mô hình]{.kicker}

<!--en:97c9eb9a-->
Hàm `fit_model` chép thống kê dữ liệu vào mô-đun rồi hồi quy mạng trên các đầu vào và mục tiêu đã chuẩn hóa:

<!--en:1acc68c7-->
::: {.slide title="Kiến trúc DynamicsModel và phép chuẩn hóa" only="jax"}

<!--en:2faeb046-4-->
[Lập trình mô hình]{.kicker}

<!--en:94fac2ce-2-->
`DynamicsModel` dùng MLP 2 tầng ẩn với $64$ đơn vị kích hoạt trơn `SiLU` và lưu trực tiếp các thống kê chuẩn hóa của tập dữ liệu $(\mu_x, \sigma_x, \mu_y, \sigma_y)$ bên trong mô-đun:

<!--en:80e846b1-->
::: {.slide title="Kiến trúc DynamicsModel và phép chuẩn hóa (tiếp)" only="jax"}

<!--en:2faeb046-5-->
[Lập trình mô hình]{.kicker}

<!--en:683e3592-->
Phương thức `__call__` ánh xạ đầu ra mạng về lại đơn vị dữ liệu gốc; `make_model` và hàm biên dịch `model_step` thiết lập quá trình huấn luyện:

<!--en:134ad584-->
::: {.slide title="Kiến trúc DynamicsModel và phép chuẩn hóa (khớp dữ liệu)" only="jax"}

<!--en:2faeb046-6-->
[Lập trình mô hình]{.kicker}

<!--en:97c9eb9a-2-->
Hàm `fit_model` chép thống kê dữ liệu vào mô-đun rồi hồi quy mạng trên các đầu vào và mục tiêu đã chuẩn hóa:

<!--en:cc82c449-->
::: {.slide title="Độ chính xác một bước chỉ từ một lượt tương tác ngẫu nhiên"}

<!--en:a61e0fed-->
[Kiểm chứng một bước]{.kicker}

<!--en:33cd0acb-->
Khớp `DynamicsModel` qua $1{,}000$ bước Adam chỉ trên **một lượt ngẫu nhiên duy nhất ($200$ bước chuyển tiếp)** rồi kiểm tra bước chuyển tiếp $i = 100$ theo đơn vị vật lý:

<!--en:4871c124-->
Tại bước 100 ($\vartheta = -160.2^\circ$, $\dot\vartheta = 5.69\text{ rad/s}$), con lắc quay một góc $15.6^\circ$ trong $0.05\text{ s}$; mô hình học được dự đoán góc kế tiếp sai lệch trong vòng **$0.4^\circ$** ($0.30^\circ$–$0.39^\circ$) và phần thưởng ($-11.05$) lệch chưa tới $0.25$.

<!--en:731181f5-->
::: {.slide title="Chạy tự hồi quy và sai số mô hình tích lũy" layout="tight"}

<!--en:28e5bcb8-->
[Nút thắt tầm nhìn]{.kicker}

<!--en:83b7e4fc-->
Để đánh giá một chuỗi ứng viên gồm $n = 25$ mômen xoắn, mô hình phải chạy **tự hồi quy** (vòng hở), lấy từng trạng thái dự đoán $\hat{s}_{t+1}$ đưa ngược vào làm đầu vào cho bước $t+1$:

<!--en:fa8b13f1-->
::: {.slide title="Chạy tự hồi quy và sai số mô hình tích lũy (tiếp)" layout="tight"}

<!--en:28e5bcb8-2-->
[Nút thắt tầm nhìn]{.kicker}

<!--en:2312bad6-->
- **Vì sao sai số tích lũy:** Mô hình chỉ được huấn luyện trên trạng thái thật chứ chưa từng thấy các dự đoán hơi nhiễu của chính nó; một sai số góc nhỏ làm lệch mômen trọng lực dự đoán, gây nhiễu vận tốc rồi phình dần qua $k = 10 \to 25$ bước.

<!--en:e04077ab-->
::: {.slide title="Bắn thử ngẫu nhiên: xếp hạng ứng viên trong trí tưởng tượng"}

<!--en:e9bc7091-->
[Lập kế hoạch bằng tìm kiếm]{.kicker}

<!--en:a681c76d-->
Tại trạng thái $s$, **bắn thử ngẫu nhiên** lấy mẫu $J$ chuỗi hành động ứng viên $A^{(j)} = (a_0^{(j)}, \dots, a_{n-1}^{(j)})$, chạy song song cả $J$ chuỗi qua $\hat{f}_\phi$, rồi chấm điểm từng chuỗi bằng lợi tức $n$ bước dự đoán $\hat{G}^{(j)} = \sum_{t=0}^{n-1} \hat{r}_t^{(j)}$:

<!--en:012c49bc-->
**Thứ hạng so với hiệu chuẩn:** Từ trạng thái treo đứng yên ở đáy ($\vartheta = \pi$, nơi đứng yên 25 bước mất $-247$ điểm), mô hình ước lượng quá cao mọi chuỗi từ $40$–$70$ điểm vì lượt huấn luyện ngẫu nhiên chỉ lướt vèo qua đáy – thế nhưng mô hình vẫn **xếp hạng đúng chuỗi thực tế tốt nhất lên vị trí số một**.

<!--en:8c83d980-->
::: {.slide title="MPC tầm nhìn trượt kết hợp khởi động nóng dịch bước"}

<!--en:18a88977-->
[Điều khiển dự báo theo mô hình]{.kicker}

<!--en:76c88157-->
- **Thực thi tầm nhìn trượt (MPC, §{sec_optimal_control}):** Giống hệt MPC giải tích ở §{sec_optimal_control}, chỉ thực thi *mômen xoắn đầu tiên* $a_0^\star$ của kế hoạch 25 bước thắng cuộc, quan sát trạng thái thật kế tiếp $s_{t+1}$ rồi lập kế hoạch lại – ngăn không cho sai số mô hình vòng hở tích lũy dọc theo quỹ đạo thực.

<!--en:1d047627-->
- **Tìm kiếm khởi động nóng:** Thay vì sinh mới 500 chuỗi ngẫu nhiên ở bước $t+1$, ta dịch kế hoạch thắng cuộc của bước $t$ lên trước 1 bước, nối thêm $0$ vào cuối rồi gây nhiễu Gauss ($\sigma = c = 2$, giữ nguyên kế hoạch dịch không nhiễu làm ứng viên $0$).

<!--en:78236320-->
::: {.slide title="Lập trình phép tìm kiếm bắn thử ngẫu nhiên vector hóa"}

<!--en:20522ea4-->
[Lập trình tìm kiếm]{.kicker}

<!--en:31af908f-->
Với một batch gồm $B$ trạng thái, `plan` làm nhiễu chuỗi hành động $n$ bước ban đầu thành `num_cand = 500` ứng viên (giữ chuỗi không nhiễu tại chỉ số $0$), xén mômen xoắn vào $[-c, c]$ và đánh giá toàn bộ $B \times 500 \times 25$ bước chỉ trong một lời gọi `rollout_model` theo batch:

<!--en:8194af88-->
::: {.slide title="Lập trình bộ điều khiển MPC tầm nhìn trượt khởi động nóng"}

<!--en:1efc0615-->
[Bộ điều khiển MPC]{.kicker}

<!--en:6b17dfb6-->
Hàm `mpc` lưu kế hoạch thắng cuộc của bước trước trong bao đóng, dịch lên một bước (`plans[:, 1:]` nối thêm mômen xoắn bằng không), và chỉ thực thi mômen xoắn đầu tiên `plans[:, 0]` của kế hoạch vừa tinh chỉnh:

<!--en:a96316e4-->
Qua 5 hạt giống tại mốc 600 bước thật, khởi động nóng cải thiện lợi tức kiểm tra 10 điểm xuất phát từ $[-555, -165]$ (bắn ngẫu nhiên mới ở mọi bước) lên **$[-155, -115]$**.

<!--en:3fd1ee39-->
::: {.slide title="Vung con lắc Pendulum đứng lên chỉ trong 200 đến 600 bước môi trường"}

<!--en:d4dc47ef-->
[Vung con lắc sau vài lượt]{.kicker}

<!--en:2216ffb8-->
Xuất phát từ 1 lượt ngẫu nhiên (200 bước), `mpc_run` luân phiên khớp lại mô hình trên toàn bộ bước chuyển tiếp đã thu thập, chấm điểm bộ lập kế hoạch MPC trên 10 trạng thái xuất phát cố định và thu thập thêm 1 lượt mới bằng MPC:

<!--en:bef7598e-->
- **Chuẩn đo 10 điểm xuất phát (mức trần $\approx -170$):** Tới mốc **600 bước thật (3 lượt)**, mọi hạt giống đều đạt điểm từ $-165$ đến $-215$ – thậm chí 3 trong 5 hạt giống đã vung lên thành công ngay sau **một lượt ngẫu nhiên duy nhất (200 bước)**.

<!--en:4cd58738-->
::: {.slide title="Ngoại suy ngoài miền dữ liệu và khả năng tự hiệu chỉnh"}

<!--en:969f6682-->
[Phân tích độ phủ]{.kicker}

<!--en:95c572e4-->
Vì sao hạt giống 3 và 4 chỉ đạt $\sim -1{,}500$ sau lượt ngẫu nhiên đầu tiên (200 bước) nhưng lại thành công ở mốc 600 bước? Đánh giá mô hình 200 bước dọc theo các quỹ đạo vung lên *về sau* của bộ lập kế hoạch phơi bày rõ nguyên nhân:

<!--en:62400eca-->
**Khám phá ngầm nhờ sự lạc quan của mô hình:** Ở hạt giống 3 và 4, lượt ngẫu nhiên đầu tiên chưa bao giờ nhấc con lắc qua khỏi phương ngang, nên mô hình 200 bước mắc **sai số $40^\circ$–$72^\circ$ chỉ sau 5 bước** trên nửa mặt phẳng phía trên. Tuy nhiên, ngay cả một nỗ lực vung MPC thất bại cũng đẩy con lắc vươn tới những góc cao chưa từng ghé thăm đó, ghi lại quy luật vật lý thật để lần khớp kế tiếp thành công.

<!--en:634ba532-->
::: {.slide title="Đánh đổi kinh nghiệm và tính toán: bộ lập kế hoạch MPC so với SAC"}

<!--en:cb9ed94c-->
[Đánh đổi hệ thống]{.kicker}

<!--en:225829ee-->
- **Bộ lập kế hoạch MPC khởi động nóng:** Giải Pendulum chỉ trong **$200$–$800$ bước thật**, nhưng phải thực hiện $500 \times 25 = 12{,}500$ lần gọi mô hình ($\sim\text{ms}$) ở mỗi bước điều khiển lúc chạy thực tế.

<!--en:b5474f30-->
- **SAC không mô hình (`UTD = 1` đến `10`):** Cần **$1{,}600$–$7{,}500$ bước thật**, nhưng chỉ tốn một lượt lan truyền xuôi qua mạng actor ($\sim\mu\text{s}$) lúc chạy thực tế nhờ đã khấu hao việc lập kế hoạch vào trọng số chính sách $\theta$.

<!--en:74390922-->
::: {.slide title="Tìm kiếm trong vai trò toán tử cải thiện chính sách"}

<!--en:869634f4-->
[Tìm kiếm khởi mầm từ actor]{.kicker}

<!--en:2cb82625-->
- **Cải thiện đơn điệu bên trong $\hat{f}_\phi$:** Gán ứng viên $0$ của `plan` bằng lượt chạy không nhiễu của chính actor đảm bảo ứng viên thắng cuộc luôn đạt lợi tức dự đoán ít nhất cao bằng kế hoạch của actor.

<!--en:c1e414c0-->
::: {.slide title="Chưng cất nhãn tìm kiếm vào mạng actor" layout="tight"}

<!--en:383a7832-->
[Chưng cất chính sách]{.kicker}

<!--en:904e23d8-->
- **Khấu hao phép tìm kiếm vào $\pi_\theta$:** Hồi quy trung bình tất định $c\tanh\mu_\theta(s)$ của actor khớp vào hành động tìm kiếm 500 ứng viên `improve(model, actor, obs)` bằng mất mát $L_2$ (`distill`).

<!--en:4abed4e7-->
::: {.slide title="Chưng cất nhãn tìm kiếm vào mạng actor (mã nguồn)" layout="tight"}

<!--en:383a7832-2-->
[Chưng cất chính sách]{.kicker}

<!--en:9c32c6e1-->
::: {.slide title="Lặp vòng tìm kiếm và chưng cất (vòng lặp AlphaZero)"}

<!--en:c3adfeb8-->
[Tìm kiếm và chưng cất]{.kicker}

<!--en:6f2edf6c-->
- Mỗi vòng của `search_and_distill` khớp lại $\hat{f}_\phi$, gán nhãn 200 trạng thái trong bộ đệm bằng tìm kiếm khởi mầm từ actor `improve`, hồi quy $\bar{a}_\theta(s)$ vào các nhãn đó (`distill`) và thu thập 1 lượt tương tác hành động kèm tìm kiếm.

<!--en:1db86e1f-->
- **Hành động kèm tìm kiếm (xanh dương):** vung lên đỉnh ổn định chỉ sau $2$–$3$ vòng ($400$–$600$ bước).

<!--en:51ccdfcb-->
- **Riêng mạng actor (cam):** tiến bộ từ $-1{,}400$ về gần $-200$, nhưng vẫn tụt sau tìm kiếm trực tiếp do lệch phân phối hiệp biến (bắt chước không gộp nhãn kiểu DAgger) và nhãn bắn thử 500 mẫu còn nhiễu.

<!--en:b3118d92-->
::: {.slide title="Dyna và MBPO: bước chuyển tiếp tưởng tượng so với tỷ số UTD cao"}

<!--en:616b1f09-->
[Dữ liệu sinh từ mô hình]{.kicker}

<!--en:f5ba1b7a-->
- **Nhánh chạy thử ngắn (Janner và cộng sự, 2019):** Rẽ các nhánh chạy ngắn $k = 3$ bước từ trạng thái thật trong bộ đệm bên trong $\hat{f}_\phi$ để dữ liệu tổng hợp luôn neo sát phân phối trạng thái thật mà không bị trôi dạt tầm nhìn dài.

<!--en:df39a631-->
- **Đối chứng ngang UTD (lượt chạy thực nghiệm):** Khi giữ ngang `UTD = 10`, batch pha $95\%$ tưởng tượng cần $1{,}500$–$3{,}000$ bước thật để chạm $-200$, còn chỉ phát lại dữ liệu thật cần $1{,}500$–$2{,}500$ bước: mô hình không làm giảm số bước thật. Tổ hợp critic không mô hình ở UTD cao (REDQ, Chen và cộng sự, 2021) cũng đạt hiệu năng ngang MBPO.

<!--en:c0964c46-->
::: {.slide title="Kiểm tra khái niệm: tầm nhìn, độ biến thiên và tổ hợp mô hình"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:d319f8f5-->
Hãy suy luận qua ba câu hỏi thiết kế dựa trên mô hình sau:

<!--en:5310b0cb-->
1. **Đánh đổi tầm lập kế hoạch:** Trên Pendulum ($\Delta t = 0.05\text{ s}$), điều gì sẽ hỏng nếu rút ngắn tầm nhìn bắn thử ngẫu nhiên từ $n = 25$ xuống $n = 5$, và điều gì sẽ hỏng nếu kéo dài lên $n = 100$?

<!--en:aff39415-->
2. **Vì sao dự đoán độ biến thiên trạng thái?** Vì sao ta huấn luyện MLP dự đoán phần dư đã chuẩn hóa $(s' - s)/\sigma_{\Delta s}$ thay vì dự đoán trực tiếp $s'$ trên tọa độ thô?

<!--en:8fb40609-->
3. **Tổ hợp mô hình:** Nếu huấn luyện một tổ hợp gồm $M = 5$ mạng động lực học $\hat{f}_{\phi_1}, \dots, \hat{f}_{\phi_5}$ từ các khởi tạo ngẫu nhiên khác nhau trên lượt ngẫu nhiên duy nhất của hạt giống 4, dự đoán của chúng sẽ bất đồng mạnh nhất ở đâu?

<!--en:557b98b6-->
**Đáp án:**

<!--en:8e1a8e21-->
1. Tại **$n = 5$ ($0.25\text{ s}$)**, bộ lập kế hoạch quá thiển cận nên không thấy việc lấy đà ở đáy sẽ thu quả ngọt sau đó $20$ bước gần đỉnh thẳng đứng; tại **$n = 100$ ($5.0\text{ s}$)**, sai số vòng hở tích lũy biến các phần thưởng dự đoán ở cuối tầm nhìn thành nhiễu thuần túy.

<!--en:d84aa0c0-->
2. Khi $\Delta t = 0.05\text{ s}$ thì $s' \approx s$, nên dự đoán trực tiếp tốn phần lớn dung lượng chỉ để học ánh xạ đồng nhất $s' = s$; ngoài ra MSE chưa chuẩn hóa sẽ bị chi phối bởi phần thưởng $r \in [-16, 0]$ ($\text{var} \sim 20$) lấn át $\Delta\cos\vartheta$ ($\text{var} \sim 0.01$).

<!--en:2b0b516e-->
3. Cả 5 mạng đồng thuận chặt ở nửa vòng tròn dưới (nơi có dữ liệu huấn luyện) và **bất đồng gay gắt ở nửa vòng tròn trên chưa từng ghé thăm** – biến phương sai tổ hợp thành tín hiệu đo bất định nhận thức rất hiệu quả (PETS; Chua và cộng sự, 2018).

<!--en:96b6f310-->
::: {.slide title="Tóm tắt: học tăng cường sâu dựa trên mô hình"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:19c02b26-->
| Phương pháp / thành phần | Cơ chế toán học | Ưu điểm chính | Hạn chế chính |

<!--en:17cd8704-->
| **MLP độ biến thiên trạng thái ($\hat{f}_\phi$)** | $\hat{s}' = s + \sigma_{\Delta s} f_\phi((s,a-\mu_x)/\sigma_x) + \mu_{\Delta s}$ | Học quy luật vật lý toàn cục từ $200$ bước | Sai số tích lũy qua lượt chạy $k$ bước |

<!--en:cd69d0f4-->
| **MPC bắn thử ngẫu nhiên** | $\operatorname{argmax}_{A^{(j)}} \sum_{t=0}^{n-1} \hat{r}_t^{(j)}$, chỉ thực thi $a_0^\star$ | Lập lại kế hoạch ngăn tích lũy sai số | Chi phí tính toán lúc chạy cao ($J \times n$ lần gọi mô hình) |

<!--en:ff913187-->
| **Khởi động nóng dịch bước** | Đặt tâm ứng viên quanh $A^\star_{1:n}$ từ bước $t-1$ | Truyền kế hoạch nhiều bước tốt xuyên thời gian | Có thể kẹt vào nghiệm quỹ đạo cục bộ |

<!--en:c38d41a2-->
| **Chưng cất tìm kiếm** | Hồi quy actor $\bar{a}_\theta(s)$ vào `improve(s)` khởi mầm từ actor | Suy luận chính sách $O(1)$ cực nhanh lúc chạy | Lệch phân phối hiệp biến nếu không gộp nhãn (DAgger) |

<!--en:a09c3c17-->
| **Nhánh chạy thử Dyna / MBPO** | Huấn luyện critic trên các nhánh chạy mô hình ngắn $k$ bước | Nhân bội dữ liệu cập nhật critic | Giữ ngang `UTD` trên phát lại dữ liệu thật thường tốt tương đương |
