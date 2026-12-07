<!--en:b69328c5-->
# Học từ dữ liệu minh họa

<!--en:6b6b50e3-->
Mọi mô hình trong Phần Cơ bản đều học từ các mẫu có nhãn: một bức ảnh đi kèm lớp của nó, hay một câu văn đi kèm từ kế tiếp. Mục trước đã cho thấy một tác nhân chịu thiệt hại lớn đến nhường nào khi không có ai cung cấp nhãn và nó phải tự mò tìm hành động tốt thông qua việc nếm trải các hành động tồi. Thế nhưng trong nhiều bài toán, hoàn toàn có người có thể làm mẫu cho ta. Giả sử ta ghi lại những gì một tài xế lành nghề nhìn thấy và thao tác: hình ảnh camera tại từng thời điểm cùng góc đánh lái tương ứng. Liệu ta có thể huấn luyện một chính sách lái xe từ các cặp dữ liệu đó theo đúng cách đã huấn luyện bộ phân loại trên Fashion-MNIST, lấy hình ảnh làm đầu vào và góc đánh lái làm nhãn hay không?

<!--en:9d6af0a1-->
Cuối thập niên 1980 tại Đại học Carnegie Mellon, Dean Pomerleau đã xây dựng một mạng nơ-ron đúng như vậy. Mạng ALVINN của ông, chỉ với một tầng ẩn duy nhất, ánh xạ ảnh chụp mặt đường sang hướng đánh lái và điều khiển một chiếc xe tải nhỏ chạy dọc theo con đường :cite:`Pomerleau.1989`; một phiên bản kế tiếp học lái xe chỉ sau vài phút quan sát con người điều khiển :cite:`Pomerleau.1991`. Phương pháp này ngày nay được gọi là *sao chép hành vi* (behavior cloning). Nó không cần mô hình chuyển tiếp của môi trường mà cũng chẳng cần hàm phần thưởng – chỉ cần một chuyên gia có thể ghi lại các lựa chọn hành động – và đây cũng là cách phổ biến nhất để học từ chuyên gia hiện nay: tinh chỉnh một mô hình ngôn ngữ trên các câu trả lời tuyển chọn chính là sao chép hành vi, với phần văn bản tính tới hiện tại là trạng thái và token kế tiếp là hành động.

<!--en:c92bd798-->
Đồng thời, chính Pomerleau cũng sớm nhận ra điểm yếu chí mạng của phương pháp này. Người tài xế luôn giữ xe chạy ngay giữa làn đường, nên toàn bộ băng ghi không hề chứa khung hình nào nhìn từ sát lề đường và cũng không có mẫu đánh lái cứu xe quay lại giữa làn. Một khi mạng nơ-ron chệch nhẹ hướng lái, nó lập tức đối diện với những hình ảnh chưa từng được học, buộc ông phải tổng hợp nhân tạo các góc nhìn mặt đường bị dịch ngang kèm nhãn góc đánh lái đưa xe trở lại làn. Một bộ phân loại thông thường được kiểm tra trên các đầu vào có cùng phân phối với dữ liệu huấn luyện, nhưng một chính sách lại tự chọn lấy những đầu vào mà nó sẽ nhìn thấy ở bước tiếp theo. Mục này đo lường chính xác cái giá của hiện tượng đó trên mặt hồ đóng băng, chỉ ra cách mức thiệt hại có thể phình to theo độ dài tác vụ, rồi thay đổi quy trình thu thập dữ liệu để chuyên gia gán nhãn trực tiếp trên những trạng thái mà tác nhân tự mình đi tới.

<!--en:986d80b0-->
## Sao chép hành vi

<!--en:6afad21b-->
Một *minh họa* (demonstration) là một quỹ đạo được ghi lại từ chuyên gia. Sao chép hành vi chỉ giữ lại các trạng thái mà chuyên gia đã đi qua cùng những hành động chuyên gia thực hiện tại đó; phương pháp hoàn toàn không dùng tới phần thưởng hay mô hình chuyển tiếp. Trên mặt hồ đóng băng, chuyên gia chính là chính sách tối ưu $\pi^*$ do thuật toán lặp giá trị tính ra ở :numref:`sec_valueiter`, vì vậy trong mục này ký hiệu $\pi^*$ vừa chỉ chính sách tối ưu vừa chỉ chuyên gia. Ta xét mặt băng êm, nơi mọi lệnh điều khiển đều đưa tác nhân đi đúng hướng mong muốn. Khi đó, ở mọi lượt, chuyên gia đều bước theo đúng một lộ trình sáu nước đi từ ô xuất phát tới đích, và tập trạng thái của chuyên gia tạo thành một đường ống hẹp xuyên qua mặt hồ – hệt như vệt giữa làn đường trong băng ghi của Pomerleau. Nhờ biết rõ mô hình toán học của mặt hồ, ta có thể tính chính xác tuyệt đối mọi tỷ lệ thành công và so sánh tác nhân học với chuyên gia mà không bị nhiễu lấy mẫu.

<!--en:25d83aba-->
### Quy về bài toán phân loại

<!--en:35a34e73-->
Ô mã dưới đây dựng mặt hồ êm dưới dạng một `TabularMDP` gồm hai mảng $P$ và $r$ cùng hệ số chiết khấu $\gamma$ của :numref:`sec_mdp`, giải nó bằng `d2l.value_iteration`, rồi trích xuất chuyên gia từ `mdp.backup` (toán tử Bellman tác động lên $V^*$) bằng cách chọn hành động tốt nhất tại từng trạng thái. Hàm `demonstrations` cho chuyên gia chạy trong môi trường và chỉ ghi lại những gì chuyên gia nhìn thấy cùng hành động đã chọn:

<!--en:9fce0f97-->
Ba lượt chạy cho ra 18 cặp có nhãn – thực chất là đúng sáu cặp lặp lại ba lần, bởi trên mặt băng êm mọi lượt đi của chuyên gia đều y hệt nhau: *xuống*, *xuống*, *phải*, *xuống*, *phải*, *phải*. Tại trạng thái 0 và trạng thái 9, hai hướng *xuống* và *phải* đều dẫn tới đích ngắn ngang nhau và quy tắc phá đồng hạng chọn *xuống*. Chuyên gia không bao giờ đặt chân tới các ô băng an toàn 1, 2, 3, 6 và 10.

<!--en:e0f8a284-->
Sao chép hành vi xử lý các cặp dữ liệu này giống hệt cách :numref:`sec_softmax` xử lý ảnh và nhãn: trạng thái là đầu vào, hành động của chuyên gia là lớp mục tiêu, và ta khớp phân phối có điều kiện $\pi_\theta(a \mid s)$ mang tham số $\theta$ bằng cách cực đại hóa hàm hợp lý loga $\sum_i \log \pi_\theta(a_i \mid s_i)$, tức cực tiểu hóa entropy chéo. Tất cả những gì ta cần là một chính sách có tham số và cơ chế thực hiện các bước cập nhật gradient trên nó.

<!--en:87eac8f6-->
### Bộ chứa chính sách

<!--en:800c18c8-->
Lớp `Policy` nắm giữ một mạng `policy` ánh xạ mỗi trạng thái sang một điểm số cho từng hành động để $\pi_\theta(\cdot \mid s)$ là softmax của các điểm số tại $s$, đi kèm bộ tối ưu Adam `opt_pi` cho các tham số của mạng. Phương thức `log_prob` trả về $\log \pi_\theta(a \mid s)$ cho một batch trạng thái và các hành động tương ứng – chính là đại lượng mà sao chép hành vi cực đại hóa:

<!--en:ecb2886a-->
Hàm tạo `tabular` là một mô hình hồi quy softmax dạng bảng: một bảng embedding lưu một độ ưu tiên $\theta_{s,a}$ cho mỗi cặp trạng thái–hành động, trạng thái nguyên dùng để tra hàng tương ứng, rồi hàm softmax sinh ra $\pi_\theta(\cdot\mid s)$. Khởi tạo bằng không làm cho chính sách ban đầu có phân phối đều.

<!--en:56149477-->
Đối số `seed` cố định phép khởi tạo ngẫu nhiên của các mạng mà hàm tạo này và các hàm tạo về sau xây dựng. Hàm ngữ cảnh `seeded` khởi động bộ sinh số ngẫu nhiên CPU của PyTorch từ `seed` bên trong khối `with` rồi khôi phục nguyên trạng bộ sinh ngay sau đó, nhờ vậy hạt giống này không ảnh hưởng tới bất kỳ lượt rút ngẫu nhiên nào bên ngoài hàm tạo.

<!--en:8e8cfc6e-->
Bảng tra ở đây dùng `d2l.Embed` (:numref:`subsec_utils_embed`), một biến thể của `nnx.Embed` tính gradient bằng một phép nhân ma trận thay vì các phép cộng nguyên tử trên bộ tăng tốc. Các phép cộng nguyên tử vào cùng một hàng hoàn tất theo thứ tự không cố định, khiến vài bit cuối của mỗi bước cập nhật – và sau nhiều bước với tốc độ học lớn là toàn bộ lượt huấn luyện – bị sai khác giữa các lần chạy.

<!--en:a578aee7-->
Môi trường giao tiếp bằng số nguyên và mảng NumPy, nên ba phương thức đảm nhận việc chuyển đổi tại ranh giới. Phương thức `act` lấy mẫu hành động từ $\pi_\theta(\cdot \mid s)$ thông qua một bộ sinh NumPy do phía gọi truyền vào, đảm bảo mọi yếu tố ngẫu nhiên đi tới môi trường đều xuất phát từ một nguồn tường minh duy nhất. Giao thức này khớp với `d2l.evaluate` từ :numref:`sec_valueiter` vốn tính trung bình lợi tức của các lượt lấy mẫu. Phương thức `act_greedy` trả về hành động có xác suất cao nhất, còn `log_prob_np` trả về xác suất loga dưới dạng mảng NumPy:

<!--en:19c129d1-->
Cả ba phương thức đều chạy dưới chế độ `torch.inference_mode` vì không có kết quả nào của chúng cần lấy đạo hàm.

<!--en:599c107e-->
Hai phương thức `act` và `act_greedy` chạy mạng thông qua `d2l.forward_np`; `log_prob_np` cùng `policy_step` bên dưới đệm batch lên độ dài khung cố định bằng `d2l.padded` để tái sử dụng mã đã biên dịch qua nhiều kích thước batch khác nhau; `d2l.shared_adam` cấp chung một bộ tối ưu cho mọi tác nhân có cùng tốc độ học để dùng chung hàm cập nhật đã biên dịch. Các hàm bổ trợ này nằm trong :numref:`sec_utils`. Phương thức `log_prob` nhận thêm đối số tùy chọn `policy` vì `nnx.value_and_grad` lấy đạo hàm theo mô-đun được truyền trực tiếp vào nó, và bước cập nhật sẽ truyền mô-đun đó quay vào trong. JAX chỉ tính gradient bên trong một phép biến đổi hàm như vậy.

<!--en:c169ca01-->
Đối với một chính sách trên tập trạng thái nhỏ, phương thức `probs` đọc toàn bộ bảng $\pi_\theta(a \mid s)$ từ mô hình học ra thành một mảng để phục vụ các phép tính chính xác trong chương này:

<!--en:68fa13d0-->
### Khớp bản sao chính sách

<!--en:6e72879f-->
Khớp bản sao chính sách là thực hiện tăng gradient trên hàm $\frac{1}{n}\sum_i w_i \log \pi_\theta(a_i \mid s_i)$ với mọi trọng số $w_i$ đều bằng một. Phương thức `policy_step` thực hiện một bước cập nhật tối ưu trên mục tiêu này cho một batch gồm các trạng thái, hành động và trọng số:

<!--en:480f0f64-->
Các trọng số đi vào dưới dạng mảng NumPy, tức là dữ liệu thuần túy, và không có gradient nào truyền ngược qua chúng. Đối với sao chép hành vi, tất cả trọng số đều bằng một.

<!--en:fd83b020-->
Quá trình khớp nên chạy trong bao lâu? Nếu huấn luyện tới khi hội tụ hoàn toàn, một bảng có riêng một hàng cho mỗi trạng thái sẽ sao chép chính xác tuyệt đối sáu hành động được minh họa, và trên mặt băng êm bản sao đó sẽ đi đúng lộ trình của chuyên gia trong mọi lần chạy. Tuy nhiên, các bộ phân loại thực tế không bao giờ tuyệt đối chính xác: những đầu vào trông tương tự nhau, dung lượng mô hình hữu hạn và nhãn có nhiễu luôn để lại một tỷ lệ lỗi nhất định ngay trên phân phối huấn luyện. Để mô phỏng mức lỗi đó cho bản sao, hàm `clone` gọi `policy_step` với trọng số đơn vị cho tới khi xác suất bất đồng trung bình giữa $\pi_\theta$ và các hành động minh họa giảm xuống không quá $\varepsilon = 0.2$ tính trên các cặp dữ liệu. Quy tắc dừng này cố định $\varepsilon$, nhờ đó mọi phép so sánh trong mục này đều giữ nguyên cùng một mức lỗi khớp:

<!--en:4216b5ce-->
Mười bốn bước cập nhật Adam kéo tỷ lệ bất đồng xuống mức 0.182. Mọi trạng thái được minh họa đều xuất hiện với tần suất bằng nhau và nhận cùng gradient như nhau, nên mỗi hàng trong sáu hàng đó kết thúc với xác suất 0.818 đặt vào hành động của chuyên gia và 0.061 đặt vào mỗi hành động trong ba hành động còn lại, như hàng của trạng thái 9 cho thấy. Trạng thái 10 chưa từng xuất hiện trong dữ liệu minh họa. Hàng của nó không nhận được gradient nào và giữ nguyên phân phối đều, nên tại đó bản sao bất đồng với chuyên gia ba phần tư số lần. Việc lặp lại dữ liệu nhiều lần hơn không làm thay đổi kết quả khớp: hàm mất mát trung bình trên ba bản sao của sáu cặp cũng hệt như trung bình trên một bản sao, nên bản sao học từ một lượt chuyên gia hay học từ một trăm lượt chuyên gia đều cho ra cùng một bảng duy nhất.

<!--en:94193d26-->
## Dịch chuyển phân phối

<!--en:6a40f976-->
### Huấn luyện và triển khai

<!--en:417e3491-->
Bảo chứng thống kê của một bộ phân loại chỉ phát biểu trên chính phân phối đã sinh ra dữ liệu huấn luyện của nó. Sao chép hành vi huấn luyện trên các trạng thái mà chuyên gia ghé thăm, nhưng khi triển khai lại phải vận hành trên những trạng thái do chính các hành động của nó tạo ra. Ta triển khai bản sao theo hai chế độ: tham lam (luôn chọn hành động có xác suất cao nhất) và lấy mẫu từ $\pi_\theta$ bằng `act` (giống cách mô hình ngôn ngữ lấy mẫu token tiếp theo).

<!--en:3fbc8f76-->
Vì mô hình mặt hồ đã biết trọn vẹn, phân phối trạng thái của một chính sách có thể tính chính xác thay vì ước lượng qua lấy mẫu. Gọi $d^\pi_t(s)$ là xác suất chính sách $\pi$ ở tại trạng thái $s$ sau $t$ bước. Phân phối bắt đầu với toàn bộ khối lượng xác suất tập trung tại trạng thái xuất phát, và mỗi bước lặp đẩy khối lượng xác suất dịch chuyển qua chính sách cùng hạt nhân chuyển tiếp:

<!--en:15a42a7f-->
Khối lượng xác suất tại $s'$ ở bước kế tiếp là tổng khối lượng mà từng trạng thái gửi tới đó dưới các hành động do chính sách lựa chọn. Hàm `visitation` thực thi phép đệ quy này tới giới hạn thời gian 100 bước của mặt hồ; ô đích và các hố băng kết thúc lượt chơi nên giữ nguyên khối lượng xác suất rơi vào chúng, nhờ đó khối lượng tích tại ô đích sau 100 bước chính là xác suất thành công. Một lượt chạy Monte Carlo bằng `d2l.evaluate` kiểm chứng lại con số chính xác này cho bản sao lấy mẫu:

<!--en:7c9ff1fd-->
Chuyên gia về đích trong mọi lượt, và bản sao triển khai tham lam cũng vậy: tại mỗi hàng đã được minh họa, hành động có xác suất cao nhất luôn là hành động của chuyên gia, nên bản sao tham lam bước đúng theo lộ trình chuyên gia. Ngược lại, bản sao lấy mẫu chỉ về đích trong 66% số lượt và rơi xuống hố băng ở phần còn lại; kết quả 1000 lượt lấy mẫu khớp với giá trị lý thuyết trong phạm vi nhiễu ngẫu nhiên. Trên mặt băng êm không hề có yếu tố ngẫu nhiên nào ngoài chính lựa chọn của bản sao, nên mọi bước chệch khỏi lộ trình đều xuất phát từ hành động sai của bản thân nó.

<!--en:92d1bf5b-->
Có phải lỗi nằm ở bộ phân loại chưa đủ tốt? Ô mã tiếp theo đo tần suất bản sao bất đồng với chuyên gia trên ba tập trạng thái: các cặp huấn luyện ban đầu, các trạng thái thuộc 100 lượt chạy mới của chuyên gia, và các trạng thái mà bản sao tự mình ghé thăm (đánh trọng số theo tần suất ghé thăm của nó). Sau đó ô mã tiến hành sao chép lần lượt trên 1, 10 và 100 lượt của chuyên gia:

<!--en:02dfcbe6-->
Trên các lượt chuyên gia mới, bản sao mắc lỗi với tần suất đúng bằng trên tập huấn luyện là 18%, nghĩa là hoàn toàn không có khoảng cách khái quát hóa: dữ liệu minh họa đã bao phủ trọn phân phối của chuyên gia. Ở đây, việc thu thập thêm dữ liệu chuyên gia không giúp ích gì được nữa: nó không bổ sung thêm bất kỳ trạng thái mới nào, và mọi bản sao khớp trên sáu cặp lặp lại đều cho ra cùng một bảng với tỷ lệ thành công 66%. Thế nhưng trên chính các trạng thái do bản sao tự đi tới, tỷ lệ lỗi của nó vọt lên 22%, bởi một số trạng thái trong đó là những ô không hề có dữ liệu huấn luyện nơi nó bất đồng với chuyên gia tới xác suất $3/4$. Tập trạng thái mà chính sách bị sát hạch đã dịch chuyển đi chỗ khác, và chính các hành động của nó đã đẩy chúng đi. Hiện tượng này gọi là *dịch chuyển phân phối* (distribution shift). Trên tác vụ chỉ dài sáu bước thì mức dịch chuyển còn nhỏ, và :numref:`subsec_il_state_divergence` sẽ bóc tách cụ thể phần sụt giảm hiệu năng mà nó gây ra.

<!--en:c28616b4-->
### Thiếu độ bao phủ

<!--en:c837160f-->
Thiếu độ bao phủ lại là một dạng thất bại khác hẳn. Trên mặt băng trơn, bản thân chuyên gia cũng bị trượt chân nên tập trạng thái mà chuyên gia ghé thăm biến thiên ngẫu nhiên, và chỉ vài lượt minh họa có thể bỏ sót một trạng thái nơi hành động đúng đóng vai trò quyết định. Ô mã kế tiếp dựng mặt hồ trơn cùng chính sách tối ưu của nó, rút 200 tập dữ liệu gồm $n$ lượt chuyên gia ứng với từng giá trị $n$, rồi đánh giá chính xác bản sao tham lam của mỗi tập dữ liệu. Bản sao tham lam này chọn đúng hành động chuyên gia tại mọi trạng thái từng được minh họa; tại mọi trạng thái chưa gặp, hàng xác suất của nó phân bố đều và quy tắc phá đồng hạng chọn hành động 0. Ô mã ghi trực tiếp bảng chính sách này ra để đánh giá thay vì phải chạy tối ưu khớp 600 bản sao:

<!--en:8f888116-->
Khi chỉ có một lượt minh họa, cứ khoảng ba tập dữ liệu thì có một tập sinh ra bản sao đạt chưa đầy một nửa tỷ lệ thành công của chuyên gia; với ba lượt minh họa, tỷ lệ hỏng giảm xuống chỉ còn một hoặc hai phần trăm; và tới mười lượt thì không còn tập nào trong cả 200 tập bị hỏng. Hiện tượng thiếu độ bao phủ biến mất khi dữ liệu chuyên gia tích lũy đủ nhiều. Ngược lại, dịch chuyển phân phối không bao giờ tự biến mất theo cách đó, bởi những trạng thái mà bản sao lạc vào do sai lầm của chính nó là những trạng thái chuyên gia chẳng bao giờ đặt chân tới.

<!--en:97eac60b-->
## Lỗi tích lũy

<!--en:e48dbf40-->
### Mức tăng lỗi bậc hai và bậc nhất

<!--en:0d4ab126-->
Lộ trình của chuyên gia trên mặt hồ chỉ dài sáu nước đi. Chi phí của một tỷ lệ lỗi nhỏ ở từng bước sẽ phình to ra sao khi tác vụ kéo dài hơn? Học có giám sát chỉ chặn xác suất mắc lỗi tại một quyết định đơn lẻ. Trong bài toán tuần tự, một sai lầm sớm làm biến đổi toàn bộ các trạng thái về sau và có thể đánh mất mọi phần thưởng còn lại. Dữ liệu minh họa chỉ lấy mẫu trạng thái từ các phân phối $d^{\pi^*}_t$ của chuyên gia, nên sao chép hành vi chỉ kiểm soát được tỷ lệ lỗi của bản sao tại đó mà không kiểm soát ở bất kỳ nơi nào khác.

<!--en:f6d9ac75-->
**Mệnh đề (lỗi tích lũy).** *Xét một tác vụ theo lượt dài $T$ bước có phần thưởng thuộc $[0, 1]$ ở mỗi bước, cùng một chính sách $\hat\pi$ mà tại mỗi bước $t$ bất đồng với chuyên gia với xác suất không quá $\varepsilon$ khi trạng thái được rút từ phân phối $d^{\pi^*}_t$ của chuyên gia. (i) Lợi tức kỳ vọng của $\hat\pi$ thua kém chuyên gia tối đa $\varepsilon T(T+1)/2 \leq \varepsilon T^2$, và tồn tại những tác vụ mà mức thiếu hụt thực sự đạt đúng bậc độ lớn này bất cứ khi nào $\varepsilon T \leq 1$. (ii) Ngược lại, nếu $\hat\pi$ bất đồng với xác suất không quá $\varepsilon$ khi trạng thái được rút từ chính phân phối $d^{\hat\pi}_t$ của nó, đồng thời một hành động sai theo sau bởi hành vi của chuyên gia chỉ gây thiệt hại tối đa $u$, thì mức thiếu hụt lợi tức bị chặn trên bởi $u \varepsilon T$* :cite:`Ross.Bagnell.2010`.

<!--en:e717e562-->
**Chứng minh.** (i) Cho $\hat\pi$ và chuyên gia xuất phát từ cùng trạng thái đầu với cùng nguồn ngẫu nhiên của môi trường để hai quỹ đạo trùng khít nhau cho tới bước đầu tiên mà $\hat\pi$ chọn hành động khác chuyên gia. Trạng thái của chuyên gia ở bước $t$ tuân theo $d^{\pi^*}_t$, và sự bất đồng đầu tiên chỉ có thể xảy ra tại bước $t$ nếu $\hat\pi$ bất đồng ngay tại trạng thái đó – biến cố có xác suất tối đa $\varepsilon$. Từ thời điểm ấy trở đi, $\hat\pi$ có thể đánh mất tối đa toàn bộ phần thưởng của các bước $t, \ldots, T$, gồm $T-t+1$ bước. Lấy tổng theo $t$, mức thiếu hụt tối đa bằng $\sum_{t=1}^{T} \varepsilon (T-t+1) = \varepsilon T(T+1)/2$. (ii) Gọi $\pi_k$ là chính sách lai đi theo $\hat\pi$ trong $k$ bước đầu rồi chuyển sang đi theo chuyên gia ở phần còn lại, sao cho $\pi_0$ là chuyên gia còn $\pi_T$ là $\hat\pi$. Hai chính sách lai liên tiếp $\pi_{k-1}$ và $\pi_k$ chỉ khác nhau ở hành động tại bước $k$ được thực hiện trên trạng thái rút từ $d^{\hat\pi}_k$. Hành động đó bất đồng với chuyên gia với xác suất tối đa $\varepsilon$, và một lần bất đồng theo sau bởi hành vi chuyên gia chỉ làm mất tối đa $u$. Hiệu lợi tức giữa chuyên gia và $\hat\pi$ bằng tổng rút gọn của $T$ hiệu số giữa các cặp chính sách lai liên tiếp, do đó không vượt quá $u \varepsilon T$. $\blacksquare$

<!--en:56768b55-->
Ý thứ hai chính là lập luận tổng rút gọn (telescoping) kinh điển của :citet:`Kakade.Langford.2002`. Nếu $\varepsilon$ là trung bình cộng tỷ lệ lỗi của từng bước qua $T$ bước thay vì giá trị lớn nhất của chúng, tổng ở phần (i) vẫn bị chặn bởi $\varepsilon T^2$. Phần (i) bắt sai lầm đầu tiên phải gánh chịu toàn bộ thiệt hại về sau, bởi kể từ sau sai lầm đó chính sách rơi vào những trạng thái không còn gì kiểm soát tỷ lệ lỗi của nó nữa. Phần (ii) chuyển phép đo $\varepsilon$ sang chính phân phối trạng thái của chính sách học, và cận này thực sự hữu ích khi $u$ nhỏ – tức khi bản thân tác vụ cho phép sửa sai sau một hành động lệch hướng đơn lẻ. Nếu chỉ một sai lầm đã gây hậu quả chí mạng không thể cứu vãn, $u$ sẽ lớn ngang tầm thời gian còn lại và phần (ii) quay trở về bậc $\varepsilon T^2$.

<!--en:330cdd33-->
Vì tầm thời gian trên mặt hồ là cố định, ta quan sát quy luật tăng theo $T$ trên một chuỗi gồm $T$ bước. Chuyên gia luôn bước sang phải ở mọi bước và thu về phần thưởng bằng một mỗi bước. Hai tác nhân bắt chước bất đồng độc lập với chuyên gia với xác suất $\varepsilon$ ở mỗi bước. Đối với tác nhân bắt chước *sao chép*, một sai lầm là vĩnh viễn: nó trượt khỏi chuỗi sang những trạng thái chưa từng được học và không thu thêm được phần thưởng nào từ đó về sau, nên nó chỉ nhận được phần thưởng ở bước $t$ với xác suất $(1-\varepsilon)^t$. Ngược lại, tác nhân bắt chước *biết phục hồi* quay trở lại chuỗi ngay sau một bước, nên mỗi sai lầm chỉ làm mất đúng một đơn vị phần thưởng – tương ứng phần (ii) với $u = 1$ – và nó nhận phần thưởng ở bước $t$ với xác suất $1-\varepsilon$. Ô mã tính chính xác lượng lợi tức đánh mất ứng với $\varepsilon = 0.01$ và $T$ chạy tới 64:

<!--en:fcb2ad1a-->
Trên hệ trục logarit, tác nhân sao chép bám sát đường tham chiếu bậc hai $\varepsilon T(T+1)/2$ (chỉ lệch trong vòng 3% tại $T = 10$ và 10% tại $T = 30$) rồi dần dần nằm thấp hơn đường tham chiếu khi $\varepsilon T$ lớn lên, bởi sai lầm đầu tiên chỉ có thể xảy ra đúng một lần: lần bất đồng đầu tiên rơi vào bước $t$ với xác suất $\varepsilon(1-\varepsilon)^{t-1}$, nhỏ hơn mức $\varepsilon$ mà cận lý thuyết tính gộp. Đường cong không bao giờ vượt lên trên đường tham chiếu, đúng như phần (i) khẳng định. Trong khi đó, tác nhân biết phục hồi chỉ mất đúng $\varepsilon T$. Tại $T = 64$, tác nhân sao chép đánh mất khoảng 17 đơn vị phần thưởng còn tác nhân biết phục hồi chỉ mất 0.64, nhỏ hơn khoảng 27 lần. Bài tập :exref:`ex_imitation-chain-closed-form` suy ra biểu thức dạng đóng cho cả hai đường cong này.

<!--en:8c4c625c-->
### Phân rã mức sụt giảm hiệu năng của bản sao

<!--en:4f23af7c-->
Quay trở lại mặt hồ đóng băng, trong mức sụt giảm 34 điểm phần trăm của bản sao thì bao nhiêu phần thực sự đến từ dịch chuyển phân phối? Bản sao có thể thất bại theo hai con đường. Nó có thể rơi thẳng xuống hố băng ngay từ lộ trình của chuyên gia do chọn sai hành động tại một trong sáu trạng thái đã được huấn luyện; đó là lỗi $\varepsilon$ ngay trên phân phối chuyên gia mà chỉ có việc khớp mô hình chính xác hơn mới khắc phục được. Hoặc nó có thể bước chệch khỏi lộ trình sang một ô không có dữ liệu rồi thất bại từ đó; đó mới là hệ quả của dịch chuyển phân phối. Ô mã kế tiếp biến các ô nằm ngoài lộ trình thành trạng thái hấp thụ để `visitation` đo chính xác tần suất bản sao rời bỏ lộ trình, đồng thời so sánh tỷ lệ về đích giữa những lượt luôn bám trên lộ trình và những lượt đi chệch ra ngoài. Dòng cuối cùng đánh giá một mô hình giả định có cùng tỷ lệ lỗi 18% tại mọi ô cả trong lẫn ngoài lộ trình:

<!--en:a8d93a85-->
Bản sao đi chệch khỏi lộ trình trong 17% số lượt, luôn xuất phát từ một hành động sai tại trạng thái 0 bước sang ô 1, hoặc tại trạng thái 9 hay 14 bước sang ô 10 (:numref:`fig_rl_compounding_error`). Những lượt giữ vững trên lộ trình về đích tới 72% số lần, trong khi những lượt chệch ra ngoài chỉ về đích được 39% số lần. Mức hao hụt tách thành hai phần tương ứng. Trong 34 điểm phần trăm đánh mất, có 24 điểm là rơi thẳng xuống hố từ ngay trên lộ trình ($0.828 \times 0.285$) và 10 điểm là thất bại sau khi đã rời khỏi lộ trình ($0.172 \times 0.606$). Một tác nhân giữ mức lỗi 18% đồng đều tại mọi ô trên bản đồ sẽ về đích 73.5% số lần, nghĩa là việc bổ sung nhãn cho các ô ngoài lộ trình khôi phục được khoảng 7.5 trên 34 điểm (thấp hơn con số 10 vì ngay cả ô đã có nhãn vẫn mắc lỗi 18% số lần). Trên mặt hồ nhỏ này, dịch chuyển phân phối chỉ chiếm khoảng một phần năm tổng mức hao hụt của bản sao; phần còn lại chính là bản thân mức lỗi 18% cả trong lẫn ngoài lộ trình mà không sự thay đổi dữ liệu nào xóa bỏ được. Tuy nhiên, trên lộ trình dài hơn thì bản sao sẽ trượt khỏi đường ống thường xuyên hơn nhiều; bài tập :exref:`ex_imitation-dagger-s-budget` sẽ khảo sát sự biến đổi của hai thành phần hao hụt đó trên mặt hồ $8 \times 8$.

<!--en:d28756ab-->
![Hành trình của bản sao trong mục này trên mặt hồ êm. Các mũi tên xanh dương đánh dấu lộ trình sáu nước đi của chuyên gia. Mỗi ô hiển thị xác suất để bản sao khi triển khai (lấy mẫu hành động và bất đồng với chuyên gia với xác suất $\varepsilon = 0.18$ trên các trạng thái chuyên gia) bước vào ô đó trong giới hạn 100 bước; màu càng đậm thể hiện tần suất ghé thăm càng cao. Các mũi tên nét đứt là những lối thoát đưa bản sao chệch khỏi lộ trình sang các ô không có dữ liệu nơi nó hành động ngẫu nhiên đều: từ 0 sang 1, và từ 9 hoặc 14 sang 10. Bản sao chạm đích với xác suất $0.66$; hai hố băng nằm sát lộ trình là 5 và 12 nuốt trọn phần lớn số lượt còn lại.](../img/mdl-rl-compounding-error.svg)

<!--en:1c571f9c-->
## Thu thập dữ liệu tương tác

<!--en:a81a5e9e-->
### Tổng hợp tập dữ liệu

<!--en:fa9487b6-->
Thu thập thêm dữ liệu minh họa không thể khắc phục hiện tượng dịch chuyển phân phối, bởi chuyên gia không bao giờ đặt chân tới những ô mà bản sao đi lạc vào. Chính tác nhân học phải tự đi tới các ô đó và chuyên gia phải gán nhãn cho chúng. Thuật toán *DAgger*, viết tắt của tổng hợp tập dữ liệu (dataset aggregation), thực hiện đúng quy trình này :cite:`Ross.Gordon.Bagnell.2011`: nó cho tác nhân hiện tại chạy thử, hỏi chuyên gia xem chuyên gia sẽ chọn hành động nào tại từng trạng thái mà tác nhân đã ghé thăm, gộp thêm các cặp mới này vào tập dữ liệu tích lũy, rồi khớp lại mô hình (:numref:`fig_rl_dagger_loop`). Mô hình, hàm mất mát, bộ tối ưu và quy tắc dừng đều giữ nguyên như cũ; chỉ có dữ liệu là thay đổi.

<!--en:71585537-->
![Một vòng lặp của DAgger. Tác nhân học tự chọn các trạng thái còn chuyên gia cung cấp nhãn: tác nhân được chạy trong môi trường, chuyên gia chỉ định hành động lẽ ra phải thực hiện tại mỗi trạng thái mà tác nhân vừa đi qua, rồi các cặp dữ liệu mới này được gộp vào tập dữ liệu để khớp lại tác nhân. Tập dữ liệu ban đầu chính là các quỹ đạo minh họa của chuyên gia.](../img/mdl-rl-dagger-loop.svg)

<!--en:5d92c5f0-->
Hàm `relabel` cho tác nhân chạy bằng `act` (lấy mẫu y hệt lúc triển khai) và gán nhãn các trạng thái nó đi qua bằng hành động của chuyên gia:

<!--en:4d3d38e4-->
Hàm `dagger` khởi đầu từ ba lượt minh họa ban đầu, chạy bốn vòng thu thập (mỗi vòng gồm mười lượt của tác nhân học), khớp lại bằng `clone` sau mỗi vòng và đánh giá chính xác từng tác nhân thu được. Hàm `d2l.run_seeds` từ :numref:`sec_utils` thực thi quy trình này trên mười hạt giống và xếp chồng kết quả lại:

<!--en:96c9c87f-->
Vòng 0 chính là sao chép hành vi đạt tỷ lệ 0.66. Mỗi vòng tiếp theo bổ sung khoảng 65 nhãn, phần lớn nằm trên sáu trạng thái của lộ trình chuẩn và thỉnh thoảng rơi vào một ô nằm ngoài lộ trình. Chỉ trong bốn vòng (vài trăm nhãn), trung vị trên mười hạt giống tăng lên mức 0.70 đến 0.735 (tùy bộ mười hạt giống), chạm tới hoặc tiệm cận sát mức trần 0.735 của một tác nhân mang cùng tỷ lệ lỗi khớp tại mọi ô; trên mọi hạt giống, tác nhân ở vòng thứ tư đều vượt trên sao chép hành vi. Ngược lại, sao chép hành vi dù có bao nhiêu nhãn của chuyên gia đi nữa vẫn dậm chân ở 0.66. DAgger khôi phục đúng phần hiệu năng bị mất do các trạng thái nằm ngoài lộ trình. Khoảng cách còn lại so với chuyên gia chính là tỷ lệ lỗi khớp 18% nội tại mà DAgger không can thiệp tới. Hơn nữa, một tác nhân chạm tới mốc 0.735 là chạm chính xác tuyệt đối chứ không chỉ xấp xỉ: Adam chia bước cập nhật của mỗi tham số cho độ lớn gradient của riêng tham số đó, mà gradient của một hàng đã có nhãn bằng số lượng nhãn của hàng ấy nhân với một thừa số chung cho mọi hàng có nhãn, nên mọi hàng đã được gán nhãn đều kết thúc ở đúng xác suất 0.818 bất kể nó được gán nhãn bao nhiêu lần. Vì vậy, tác nhân hoàn toàn được xác định bởi tập các ô đã có nhãn, và một khi mọi ô nó có thể đi tới đều đã nhận ít nhất một nhãn thì nó trở thành đúng tác nhân đạt 0.735.

<!--en:21049617-->
Các vòng lặp không nhất thiết phải cải thiện đơn điệu. Trên một số hạt giống, có vòng làm tỷ lệ thành công giảm nhẹ (tệ nhất xuống 0.649), và bài tập :exref:`ex_imitation-dagger-guarantee` sẽ tìm nguyên nhân của hiện tượng này. Bảo chứng lý thuyết của :citet:`Ross.Gordon.Bagnell.2011` phát biểu cho tác nhân tốt nhất trong dãy các vòng (hoặc một tác nhân rút ngẫu nhiên đều từ dãy đó) chứ không phải tác nhân ở vòng cuối cùng. Định lý giả định có nhiều vòng thu thập dữ liệu, một thuật toán học không tiếc nuối (no-regret) huấn luyện trên tập dữ liệu tích lũy và – trong phân tích gốc – một sự pha trộn giữa hành động của chuyên gia và của tác nhân trong lúc thu thập. Ngoài ra, thuật toán cũng đòi hỏi chuyên gia luôn túc trực để gán nhãn cho bất kỳ trạng thái nào tác nhân đi tới. Việc giữ lại dữ liệu của toàn bộ các vòng trước ngăn không cho chính sách khớp được chỉ phụ thuộc vào những quỹ đạo gần nhất.

<!--en:eb460ec4-->
### Tinh chỉnh có giám sát dưới góc nhìn sao chép hành vi

<!--en:c267efa5-->
Mô hình MDP mức token ở :numref:`sec_mdp` biến bước tinh chỉnh có giám sát của mô hình ngôn ngữ thành một trường hợp cụ thể của sao chép hành vi. Trạng thái là ngữ cảnh (gồm prompt nối với các token đã viết ra tính tới hiện tại); hành động là token kế tiếp; hàm chuyển tiếp nối thêm token đó với xác suất bằng một; còn các câu trả lời tuyển chọn chính là dữ liệu minh họa của chuyên gia. Hàm mất mát entropy chéo khi tinh chỉnh chính là hàm hợp lý cực đại loga âm của sao chép hành vi lấy tổng qua các token của mỗi câu trả lời. Tầm thời gian $T$ là độ dài câu trả lời, còn $u$ là cái giá của một token sai nếu sau đó mô hình vẫn viết tiếp tốt: rất nhỏ nếu chỉ là một từ đồng nghĩa hơi lạ nhưng vô hại, nhưng rất lớn nếu viết sai một chữ số ngay ở đầu phép tính mà mọi bước lập luận sau đó đều dựa vào. Khi triển khai thực tế, mô hình tự lấy mẫu các token của chính nó và đặt điều kiện lên chúng, nên ngữ cảnh của mô hình trôi dạt dần khỏi phân phối của các câu trả lời tuyển chọn khi câu trả lời dài ra.

<!--en:f1db1044-->
Muốn áp dụng DAgger cho mô hình ngôn ngữ, ta cần một chuyên gia gán nhãn trực tiếp trên các tiền tố do chính mô hình sinh ra: ứng với mỗi ngữ cảnh mà mô hình học trò vừa viết, token nào nên xuất hiện tiếp theo. Con người không thể gán nhãn kiểu này cho hàng triệu tiền tố, nhưng một mô hình lớn hơn thì làm được. Chưng cất theo chính sách (on-policy distillation) huấn luyện mô hình học trò ngay trên các mẫu tự sinh của nó, sử dụng phân phối token kế tiếp từ mô hình thầy làm nhãn :cite:`Agarwal.Vieillard.Zhou.ea.2024`; đây chính là DAgger với mô hình thầy đóng vai chuyên gia trực chiến. Sao chép hành vi cũng là phương pháp đối chứng tiêu chuẩn đầu tiên trong học tăng cường ngoại tuyến, nơi ta chỉ có một tập dữ liệu cố định duy nhất, và :numref:`sec_offline` sẽ so sánh các phương pháp ngoại tuyến với đối chứng này.

<!--en:8db2ea81-->
Sao chép hành vi biến các lựa chọn đã ghi lại của chuyên gia thành một chính sách chỉ bằng một bộ phân loại thông thường, còn DAgger gỡ bỏ phần hao hụt phát sinh từ các trạng thái riêng của tác nhân chỉ bằng cách thay đổi nguồn dữ liệu. Tuy nhiên, cả hai đều cần tới chuyên gia: một người làm mẫu ban đầu, và với DAgger là một người luôn túc trực để gán nhãn cho mọi nơi tác nhân đi tới. Khi không có sẵn chuyên gia, vẫn còn lại hai con đường. Nếu quy luật động lực của môi trường đã biết rõ và lấy đạo hàm được, ta có thể tính trực tiếp các hành động tốt từ quy luật đó, như :numref:`sec_optimal_control` thực hiện cho không gian trạng thái và hành động liên tục. Còn nếu quy luật môi trường cũng chưa biết, công thức cập nhật của sao chép hành vi vẫn tiếp tục dùng được một khi ta thay trọng số đơn vị $w_i = 1$ bằng một con số phản ánh kết quả tốt xấu của hành động vừa thử. :numref:`sec_policygradient` sẽ suy ra trọng số đó từ tín hiệu phần thưởng.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:8ef07467-->
Sao chép hành vi khớp một chính sách $\pi_\theta(a \mid s)$ vào các cặp trạng thái–hành động của chuyên gia bằng hàm mất mát entropy chéo như trong hồi quy softmax mà không cần mô hình chuyển tiếp hay phần thưởng; mỗi bước khớp là một bước cập nhật gradient trên xác suất loga với trọng số đơn vị. Quá trình khớp kiểm soát lỗi của chính sách trên phân phối trạng thái của chuyên gia, nhưng chính sách khi triển khai lại ghé thăm những trạng thái do chính các hành động của nó sinh ra. Tỷ lệ lỗi mỗi bước $\varepsilon$ trên trạng thái chuyên gia có thể gây thiệt hại lợi tức lên tới $\varepsilon T(T+1)/2$ qua $T$ bước, trong khi cùng tỷ lệ lỗi đó nếu được giữ vững ngay trên các trạng thái của chính sách học chỉ làm mất tối đa $u \varepsilon T$ khi mỗi sai lầm đơn lẻ tốn không quá $u$. Trên lộ trình sáu bước của mặt hồ êm, việc thu thập thêm dữ liệu chuyên gia không làm thay đổi bản sao, và sự dịch chuyển sang các trạng thái mà chuyên gia không bao giờ ghé qua chiếm khoảng một phần năm tổng mức hao hụt. DAgger gán nhãn các trạng thái do chính tác nhân đi tới bằng hành động của chuyên gia và khôi phục trọn phần hao hụt đó chỉ bằng cách thay đổi dữ liệu.

<!--en:2294243a-->
## Bài tập

<!--en:709f0dd5-->
1. **Nghiệm dạng đóng của bài toán chuỗi.** Trong thí nghiệm chuỗi ở :numref:`subsec_il_error_bounds`, một tác nhân bắt chước bất đồng độc lập với chuyên gia với xác suất $\varepsilon$ tại mỗi bước $t = 1, \ldots, T$. Tác nhân sao chép chỉ nhận được phần thưởng ở bước $t$ nếu nó đồng thuận ở mọi bước tính tới $t$. Tác nhân biết phục hồi nhận phần thưởng bất cứ khi nào nó đồng thuận tại bước $t$.
    1. Hãy suy ra biểu thức dạng đóng cho phần lợi tức kỳ vọng $G(T)$ mà tác nhân sao chép đánh mất so với chuyên gia, đồng thời chứng minh rằng tác nhân biết phục hồi đánh mất $\varepsilon T$. Hãy đối chiếu cả hai công thức với các con số in ra ứng với $\varepsilon = 0.01$ và $T = 64$.
    1. Hãy khai triển $G(T)$ đến bậc hai theo $\varepsilon$. Hãy chứng minh rằng số hạng bậc nhất chính là cận $\varepsilon T(T+1)/2$ của mệnh đề, và tìm số hạng bậc hai. Dấu của số hạng bậc hai cho biết đường cong của tác nhân sao chép nằm ở phía nào so với đường tham chiếu? Với $\varepsilon = 0.01$, số hạng bậc nhất xấp xỉ $G(T)$ với sai lệch trong vòng 10% cho tới tầm thời gian tối đa bằng bao nhiêu?
    1. Hàm $G(T)$ tăng theo quy luật nào một khi $\varepsilon T \gg 1$, và do đó chế độ tăng bậc hai đòi hỏi điều kiện gì đối với $\varepsilon T$? Hãy tính tỷ số giữa hai mức hao hụt tại $\varepsilon = 0.01$ và $T = 64$ (điểm đầu mút bên phải của đồ thị) rồi so sánh với tỷ số $(T+1)/2$ của hai đường tham chiếu.
   :exlabel:`ex_imitation-chain-closed-form`

<!--en:12ae6aa0-->
1. **Tinh chỉnh như sao chép hành vi.** :numref:`subsec_il_sft` đồng nhất tinh chỉnh có giám sát trên mô hình ngôn ngữ với sao chép hành vi: ngữ cảnh là trạng thái, token tiếp theo là hành động, còn các câu trả lời tuyển chọn là dữ liệu minh họa.
    1. Mệnh đề trong :numref:`subsec_il_error_bounds` giả thiết cùng một tỷ lệ lỗi $\varepsilon$ ở mọi bước. Một mô hình sau tinh chỉnh có thể chỉ mắc lỗi với tỷ lệ hằng số nhỏ dọc theo các câu trả lời tuyển chọn, nhưng lại mắc lỗi với tỷ lệ ngày càng tăng theo vị trí dọc theo các câu trả lời tự sinh của chính nó. Hãy giải thích vì sao, và nêu rõ phần nào của mệnh đề mô tả đúng trường hợp này.
    1. Ngoài rào cản về số lượng, vì sao con người là nguồn gán nhãn DAgger không phù hợp cho mô hình ngôn ngữ? Chưng cất theo chính sách gán nhãn mỗi tiền tố của mô hình trò bằng toàn bộ phân phối token kế tiếp của mô hình thầy thay vì chỉ một token đơn lẻ. Hãy viết hàm mất mát thu được và chứng minh rằng nó suy biến về đúng hàm mất mát sao chép hành vi khi mô hình thầy tập trung toàn bộ xác suất vào một token duy nhất.

<!--en:8caec13f-->
1. [code] **Số lượt minh họa cần thiết để đạt độ bao phủ.** ● Ô mã kiểm tra độ bao phủ trong :numref:`subsec_il_distribution_shift` xây dựng mặt hồ trơn `mdp_ice` cùng chính sách tối ưu `pi_ice`. Xác suất để một chính sách tất định `pi` chạm tới đích chính là khối lượng xác suất tại ô đích sau lệnh gọi `visitation(mdp_ice, one_hot[pi])`.
    1. Với từng trạng thái chưa kết thúc $s$, hãy tính xác suất thành công của chính sách đi theo `pi_ice` ở mọi nơi ngoại trừ tại $s$ thì chọn hành động 0. Ta gọi trạng thái $s$ là trọng yếu nếu sai lệch đơn lẻ này kéo xác suất thành công xuống dưới một nửa so với `pi_ice`. Những trạng thái nào là trạng thái trọng yếu?
    1. Gọi $q_s$ là xác suất một lượt chạy của chuyên gia ghé thăm trạng thái $s$. Hãy tính chính xác $q_s$ bằng đối số `absorbing` của `visitation`: biến $s$ thành trạng thái hấp thụ rồi đọc khối lượng xác suất tại $s$ sau 100 bước. Trạng thái chưa kết thúc nào có $q_s = 0$, và điều đó kéo theo hệ quả gì dù có thu thập bao nhiêu dữ liệu chuyên gia đi nữa? Xác suất để một tập dữ liệu gồm ba lượt chuyên gia không bao giờ đi qua trạng thái 13 là bao nhiêu?
    1. Xem việc ghé thăm các trạng thái trọng yếu là độc lập nhau, hãy dự đoán từ các giá trị $q_s$ xác suất để $n \in \{1, 3, 10\}$ lượt chuyên gia bỏ sót ít nhất một trạng thái trọng yếu chưa được minh họa, rồi đối chiếu với các tỷ lệ thực nghiệm mà ô mã đã in ra. Dự đoán này cao hơn hay thấp hơn thực tế, và điều đó phản ánh mối quan hệ gì giữa các lần ghé thăm những trạng thái trọng yếu khác nhau?
   :exlabel:`ex_imitation-demonstrations-coverage`

<!--en:9e1e5755-->
1. [code] **DAgger trên lộ trình dài hơn.** ● Trên mặt hồ êm kích thước $4 \times 4$, dịch chuyển phân phối chỉ chiếm khoảng một phần năm mức hao hụt của bản sao. Hãy lặp lại thí nghiệm trên mặt hồ êm kích thước $8 \times 8$ bằng `gym.make('FrozenLake-v1', map_name='8x8', is_slippery=False)` có lộ trình tối ưu dài 14 nước đi: dựng lại `env`, `mdp`, `pi_star`, `demo_s` cùng `demo_a`, rồi chạy lại các ô mã của mục này.
    1. Hãy tính xác suất thành công của bản sao lấy mẫu, xác suất bản sao rời khỏi lộ trình chuyên gia và xác suất thành công của một tác nhân có cùng mức lỗi của bản sao tại mọi ô. Phần tỷ trọng nào trong mức hao hụt của bản sao phát sinh sau khi rời khỏi lộ trình, và phần tỷ trọng nào có thể khôi phục được nhờ gán nhãn ngoài lộ trình? Vì sao đại lượng thứ nhất tăng lên theo độ dài lộ trình trong khi đại lượng thứ hai lại không như vậy?
    1. Hãy chạy DAgger trên mười hạt giống và vẽ đồ thị tỷ lệ thành công theo tổng số lượt truy vấn chuyên gia, đặt cạnh sao chép hành vi dùng số lượng nhãn chuyên gia ít nhất ngang bằng.
    1. Một chính sách dạng bảng thực chất chỉ cần tối đa một nhãn cho mỗi trạng thái. Hãy đếm số trạng thái phân biệt mà DAgger đã gán nhãn sau từng vòng, và ước tính xem thuật toán sẽ chỉ cần bao nhiêu lượt truy vấn nếu nó chỉ hỏi chuyên gia tại những trạng thái chưa từng có nhãn.
   :exlabel:`ex_imitation-dagger-s-budget`

<!--en:2a7f3bd8-->
1. **Bảo chứng lý thuyết của DAgger.** ● Trong phân tích của :citet:`Ross.Gordon.Bagnell.2011`, chính sách thu thập dữ liệu $\pi_i$ ở vòng lặp thứ $i$ chọn hành động của chuyên gia với xác suất $\beta_i$ tại mỗi bước và chọn hành động của tác nhân hiện tại $\hat\pi_i$ trong trường hợp còn lại. Tác nhân kế tiếp $\hat\pi_{i+1}$ cực tiểu hóa hàm mất mát trên tập dữ liệu gộp của các vòng $1, \ldots, i$, giống như bước khớp lại bằng `clone`. Ký hiệu $d_\pi = \frac{1}{T}\sum_{t=1}^T d^\pi_t$ là phân phối trạng thái trung bình của $\pi$, gọi $c(s, \pi) \in [0, c_{\max}]$ là hàm mất mát phân loại của $\pi$ tại $s$ (chẳng hạn $\mathbf{1}(\pi(s) \neq \pi^*(s))$), và đặt $c_i(\pi) = \mathbb{E}_{s \sim d_{\pi_i}}[c(s, \pi)]$.
    1. Hãy chứng minh rằng $\|d_{\pi_i} - d_{\hat\pi_i}\|_1 \leq 2\min(1, T\beta_i)$.
    1. Đặt $\varepsilon_N = \min_\pi \frac{1}{N}\sum_{i=1}^N c_i(\pi)$ là mức mất mát của chính sách tốt nhất xét hồi cố, và giả sử dãy tác nhân có độ tiếc nuối trung bình không vượt quá $\delta_N$:
       $$\frac{1}{N}\sum_{i=1}^N c_i(\hat\pi_i) - \varepsilon_N \leq \delta_N.$$
       Hãy chứng minh rằng tồn tại một tác nhân $\hat\pi_j$ trong dãy thỏa mãn
       $$\mathbb{E}_{s \sim d_{\hat\pi_j}}[c(s, \hat\pi_j)] \leq \varepsilon_N + \delta_N + \frac{2c_{\max}}{N}\sum_{i=1}^N \min(1, T\beta_i).$$
       Phép chứng minh Định lý 4.1 của bài báo gốc suy ra cận này trước khi rút gọn tổng cuối cùng.
    1. Vòng lặp trong :numref:`subsec_il_dagger` sử dụng $\beta_1 = 1$ và $\beta_i = 0$ với mọi $i \geq 2$. Hãy cụ thể hóa cận trên cho lịch này cùng hàm mất mát 0-1, rồi kết hợp với phần (ii) của mệnh đề trong :numref:`subsec_il_error_bounds`. Số vòng $N$ phải tăng như thế nào theo $T$ để số hạng không chứa $\varepsilon_N$ hay $\delta_N$ luôn bị chặn?
    1. Trên một số hạt giống của lượt chạy in ra trong bài, tác nhân sau vòng thu thập đầu tiên lại kém hơn cả sao chép hành vi. Hãy chứng minh rằng việc chỉ gán nhãn thêm duy nhất trạng thái 1 làm giảm tỷ lệ thành công chính xác của bản sao trên mặt hồ êm, và giải thích sự sụt giảm đó dựa vào hành động của chuyên gia tại trạng thái 1 cùng các hàng xác suất của tác nhân tại trạng thái 1 và 2 trước và sau khi gán nhãn. Để xác định được tác nhân tốt nhất trong một dãy các vòng, ta cần thêm công đoạn gì?
   :exlabel:`ex_imitation-dagger-guarantee`

<!--en:0804f968-->
1. **Phần thưởng ẩn sau các minh họa.** ● Nội dung bài học từ trực tiếp các hành động của chuyên gia. Ngược lại, *học tăng cường ngược* suy luận ra một hàm phần thưởng mà dưới đó các minh họa là tối ưu, rồi lập kế hoạch bằng hàm phần thưởng ấy.
    1. Theo lập luận tổng rút gọn ở :numref:`subsec_vi_shaping`, mọi phép định hình phần thưởng dựa trên hàm thế $\tilde r(s, a, s') = r(s, a) + \gamma
       \Phi(s') - \Phi(s)$ của $r$ với $\Phi = 0$ tại các trạng thái kết thúc đều giữ nguyên tính tối ưu của chuyên gia. Hãy chứng minh rằng hàm phần thưởng hằng số bằng không cũng biến chuyên gia thành tối ưu. Hai nhận xét đó hàm ý điều gì về bài toán khôi phục $r$ từ dữ liệu minh họa?
    1. Học tăng cường ngược cực đại hóa entropy :cite:`Ziebart.Maas.Bagnell.ea.2008` mô hình hóa các quỹ đạo của một tác vụ theo lượt tất định có trạng thái xuất phát cố định theo phân phối $P_\theta(\tau) \propto \exp\big(\sum_t r_\theta(s_t, a_t)\big)$ trên tập các quỹ đạo khả thi, rồi khớp $\theta$ bằng cách cực đại hóa hợp lý của các quỹ đạo minh họa. Vì sao tiêu chí này bác bỏ hàm phần thưởng bằng không đối với một chuyên gia luôn đi tới đích? Giả sử mọi quỹ đạo khả thi đều kết thúc tại một trạng thái kết thúc. Vì sao khi đó tiêu chí này không thể phân biệt $r$ với dạng định hình hàm thế của nó ứng với $\gamma = 1$, và bước nào trong lập luận của bạn không còn đúng đối với những quỹ đạo bị cắt ngang bởi giới hạn thời gian?

<!--en:98c64ec1-->
[Thảo luận](https://d2l.discourse.group/t/36796)

<!--en:2c4e9eab-->
Học từ dữ liệu minh họa<br>**sao chép hành vi · dịch chuyển biến đồng hành và phân phối · lỗi tích lũy bậc hai · DAgger · tinh chỉnh có giám sát và chưng cất**

<!--en:61882b83-->
::: {.slide title="Vì sao một bản sao chính xác 82% chỉ thành công 66% số lượt"}

<!--en:b0445376-->
[Động lực và mô hình tư duy]{.kicker}

<!--en:7466c255-->
- **Mạng ALVINN của Pomerleau (1989):** Vì tài xế con người luôn giữ xe ở giữa làn, dữ liệu camera mặt đường không chứa bất kỳ mẫu nào dạy cách đánh lái cứu xe khi trôi sát lề đường.

<!--en:a1707bed-->
- **Bài kiểm chuẩn FrozenLake êm:** Một bản sao khớp $\pi^*$ với xác suất $0.818$ trên các trạng thái được minh họa chỉ về đích thành công trong **$66.0\%$** số lượt – bất kể được huấn luyện trên $3$ lượt chuyên gia hay $1{,}000$ lượt.

<!--en:047aee1b-->
::: {.slide title="Ghi lại dữ liệu minh họa của chuyên gia trên mặt băng êm"}

<!--en:d3bf98f8-->
[Quy về bài toán phân loại có giám sát]{.kicker}

<!--en:81a21615-->
Một **minh họa** là quỹ đạo chuyên gia $(s_0, a_0^*, s_1, a_1^*, \ldots)$; **sao chép hành vi** lược bỏ phần thưởng và động lực chuyển tiếp, chỉ giữ lại các cặp $(s_i, a_i^*)$:

<!--en:51722905-->
- **Đường ống hẹp trong không gian trạng thái:** Trên mặt băng êm, mọi lượt của chuyên gia đều đi theo đúng lộ trình 6 ô $[0, 4, 8, 9, 13, 14]$ (*xuống, xuống, phải, xuống, phải, phải*), bỏ trống hoàn toàn các ô băng an toàn $1, 2, 3, 6, 10$ không một lần ghé qua.

<!--en:76e8cf7b-->
::: {.slide title="Bộ chứa chính sách khả vi" only="pytorch"}

<!--en:360bda5c-->
[Hồi quy softmax trên độ ưu tiên trạng thái–hành động]{.kicker}

<!--en:1a87b3e6-->
Lớp `Policy` bọc một mô hình chấm điểm dạng mạng nơ-ron hoặc dạng bảng cùng bộ tối ưu Adam và tính $\log \pi_\theta(a \mid s)$ thông qua `log_softmax`:

<!--en:b9e2573c-->
- **Chuyên biệt hóa dạng bảng (`Policy.tabular`):** Dùng bảng embedding kích thước $16 \times 4$ khởi tạo bằng không chứa các độ ưu tiên $\theta_{s,a}$ để $\pi_\theta(a \mid s) = \exp(\theta_{s,a}) / \sum_{a'} \exp(\theta_{s,a'})$ bắt đầu bằng phân phối đều $1/4$.

<!--en:4794fdbe-->
::: {.slide title="Bộ chứa chính sách khả vi" only="jax"}

<!--en:360bda5c-2-->
[Hồi quy softmax trên độ ưu tiên trạng thái–hành động]{.kicker}

<!--en:1a87b3e6-2-->
Lớp `Policy` bọc một mô hình chấm điểm dạng mạng nơ-ron hoặc dạng bảng cùng bộ tối ưu Adam và tính $\log \pi_\theta(a \mid s)$ thông qua `log_softmax`:

<!--en:b9e2573c-2-->
- **Chuyên biệt hóa dạng bảng (`Policy.tabular`):** Dùng bảng embedding kích thước $16 \times 4$ khởi tạo bằng không chứa các độ ưu tiên $\theta_{s,a}$ để $\pi_\theta(a \mid s) = \exp(\theta_{s,a}) / \sum_{a'} \exp(\theta_{s,a'})$ bắt đầu bằng phân phối đều $1/4$.

<!--en:06b636c4-->
::: {.slide title="Bước tăng hợp lý cực đại loga có trọng số"}

<!--en:cbdfc1b3-->
[Phép toán tối ưu chính sách dùng chung]{.kicker}

<!--en:628ece46-->
Cả sao chép hành vi lẫn các phương pháp gradient chính sách (§{sec_policygradient}–§{sec_deeprl}) đều gọi `policy_step` để thực hiện một bước tăng trên $\frac{1}{n}\sum_{i=1}^n w_i \log \pi_\theta(a_i \mid s_i)$:

<!--en:2ef2cb89-->
- **Trọng số đơn vị khi sao chép:** Sao chép hành vi truyền $w_i = 1$ cho mọi cặp minh họa, tương đương cực tiểu hóa hàm mất mát entropy chéo đa lớp tiêu chuẩn.

<!--en:d99fd3c9-->
::: {.slide title="Khớp bản sao tới tỷ lệ bất đồng cố định"}

<!--en:75dd128a-->
[Kiểm soát lỗi phân loại trên tập huấn luyện]{.kicker}

<!--en:963d33d3-->
Để mô phỏng các bộ phân loại thực tế không hoàn hảo (dung lượng hạn chế, trùng lặp đặc trưng hoặc nhãn con người có nhiễu), `clone` dừng ngay khi độ bất đồng huấn luyện trung bình giảm xuống dưới $\varepsilon = 0.20$:

<!--en:77dca41a-->
- **Hàng đã minh họa so với hàng chưa minh họa:** Mười bốn bước Adam đẩy mọi ô đã minh họa (chẳng hạn $s = 9$) lên $\pi_{\textrm{bc}}(a^* \mid s) = 0.818$ ($\varepsilon = 0.182$), trong khi ô chưa minh họa $s = 10$ nhận gradient bằng không nên giữ nguyên phân phối đều ($0.250$, bất đồng với $\pi^*$ tới $3/4$ thời gian).

<!--en:28e0cd74-->
::: {.slide title="Lan truyền chính xác phân phối ghé thăm trạng thái"}

<!--en:ac0cee2b-->
[Đánh giá chính sách không bị nhiễu lấy mẫu]{.kicker}

<!--en:f13559ca-->
- **Xác suất thành công chính xác trong 100 bước:** Biến các hố kết thúc và ô đích thành trạng thái hấp thụ trong $P_\pi$ đảm bảo $d_{100}^\pi(\textrm{goal})$ bằng đúng tỷ lệ thành công chính xác sau 100 bước.

<!--en:427a392f-->
::: {.slide title="Triển khai tham lam so với triển khai lấy mẫu trên bản sao"}

<!--en:31ed7e26-->
[Đo tỷ lệ thành công khi triển khai]{.kicker}

<!--en:74721f19-->
Triển khai bản sao đã khớp theo chế độ tham lam ($\mathrm{argmax}_a \pi_{\textrm{bc}}(a \mid s)$) so với chế độ lấy mẫu ($a_t \sim \pi_{\textrm{bc}}(\cdot \mid s)$, giống cách mô hình ngôn ngữ sinh token) làm lộ rõ mức sụt giảm $34$ điểm phần trăm:

<!--en:cf2ae308-->
- **Vì sao triển khai tham lam thành công $100\%$:** Tại mọi ô trên lộ trình 6 nước đi, hành động của chuyên gia đều mang xác suất cao nhất ($0.818 > 0.061$), nên `argmax` luôn bám chặt trong đường ống mãi mãi.

<!--en:3c8ae140-->
- **Vì sao triển khai lấy mẫu tụt xuống $66.0\%$:** Một hành động sai ($\varepsilon = 0.182$ mỗi bước) chỉ gây chết ngay khi đứng sát hố 5 và 12; ở các vị trí khác nó va vào tường, bước ngược lại lộ trình hoặc trượt sang hai ô 1 và 10 vốn có phân phối đều $1/4$.

<!--en:f3ee12e5-->
::: {.slide title="Chẩn đoán dịch chuyển phân phối do chính sách gây ra"}

<!--en:efb18f6b-->
[Vì sao thu thập thêm dữ liệu chuyên gia không giúp ích]{.kicker}

<!--en:6a6e8950-->
So sánh tỷ lệ bất đồng $1 - \pi_{\textrm{bc}}(\pi^*(s) \mid s)$ của bản sao trên ba phân phối trạng thái chứng minh rằng nguyên nhân thất bại là **dịch chuyển phân phối** chứ không phải quá khớp:

<!--en:24ccee18-->
- **Không có khoảng cách khái quát hóa trên $d^{\pi^*}$:** Bản sao mắc lỗi $18.2\%$ trên 18 cặp huấn luyện và vẫn đúng $18.2\%$ trên 100 lượt chuyên gia mới, nên sao chép từ 1, 10 hay 100 lượt chuyên gia đều tạo ra đúng một bảng đạt $66.0\%$.

<!--en:cd800605-->
- **Tỷ lệ lỗi tăng cao trên $d^{\pi_{\textrm{bc}}}$:** Khi tính trọng số theo phân phối chiếm giữ trạng thái của chính bản sao, tỷ lệ lỗi vọt lên **$21.6\%$** vì chính những sai lầm của nó đã dẫn nó lạc vào các ô chưa từng gặp có tỷ lệ lỗi lên tới $75\%$.

<!--en:d5c52488-->
::: {.slide title="Dịch chuyển phân phối so với thiếu độ bao phủ chuyên gia"}

<!--en:49105e94-->
[Hai sự thiếu hụt dữ liệu khác bản chất]{.kicker}

<!--en:5a76f01c-->
Trên mặt băng *trơn*, bản thân chuyên gia cũng bị trượt sang các ô khác nhau qua từng lượt, cho phép ta đối chiếu sự thiếu hụt độ bao phủ do mẫu hữu hạn với dịch chuyển phân phối:

<!--en:a70a6879-->
- **Thiếu độ bao phủ triệt tiêu dần khi $n$ tăng:** Trên băng trơn, $1$ lượt chuyên gia bỏ sót các ô trọng yếu ở $32.0\%$ số tập mẫu, $3$ lượt chỉ còn hỏng $1.5\%$, và $10$ lượt bao phủ trọn vẹn mọi trạng thái khả đạt của chuyên gia ($0.0\%$ thất bại).

<!--en:6dbbf56d-->
- **Dịch chuyển phân phối tồn tại dai dẳng với mọi $n$:** Ngay cả khi có vô hạn dữ liệu chuyên gia ($n \to \infty$), những trạng thái nằm ngoài giá của chuyên gia ($d^{\pi^*}(s) = 0$) vẫn không bao giờ nhận được nhãn.

<!--en:a36a2b43-->
::: {.slide title="Định lý lỗi tích lũy"}

<!--en:4d30d636-->
[Quy luật bậc hai so với bậc nhất theo tầm thời gian]{.kicker}

<!--en:a3cd7cc3-->
- **$O(\varepsilon T^2)$ dưới sao chép hành vi:** Sai lầm đầu tiên tại bước $t$ có thể đánh mất toàn bộ $T - t + 1$ bước còn lại.

<!--en:4e8282e0-->
- **$O(u\varepsilon T)$ qua tổng rút gọn chính sách lai:** Hai chính sách lai liên tiếp $\pi_{k-1}, \pi_k$ chỉ khác nhau tại bước $k$ trên $d_k^{\hat{\pi}}$, làm mất tối đa $u\varepsilon$ mỗi bước.

<!--en:cd2d5070-->
::: {.slide title="Mức tăng lỗi bậc hai so với bậc nhất trên chuỗi 64 bước"}

<!--en:5e8f4a2f-->
[Trực quan hóa hình phạt theo tầm thời gian]{.kicker}

<!--en:92fecc07-->
Trên chuỗi dài $T$ bước (chuyên gia thu $1$ điểm mỗi bước, tác nhân bắt chước mắc lỗi với $\varepsilon = 0.01$), sao chép tách xa hẳn khỏi cơ chế có phục hồi ($u = 1$):

<!--en:4757eb80-->
- **Tác nhân sao chép:** Nhận phần thưởng bước $t$ với xác suất $(1-\varepsilon)^t$, đánh mất **$17.03$** điểm thưởng tại $T = 64$ (bám theo $\varepsilon T(T+1)/2 = 20.80$).

<!--en:92243490-->
- **Tác nhân biết phục hồi:** Quay lại lộ trình sau hình phạt 1 bước ($u = 1$), chỉ đánh mất đúng $\varepsilon T = \mathbf{0.64}$ điểm thưởng – **giảm tới $27\times$**.

<!--en:3b9b41e8-->
::: {.slide title="Nơi bản sao đi lạc trên mặt hồ FrozenLake êm"}

<!--en:c28ab8f7-->
[Bản đồ xác suất ghé thăm trạng thái]{.kicker}

<!--en:a036ea11-->
Theo dõi xác suất ghé thăm trạng thái của bản sao trên 16 ô chỉ ra chính xác những vị trí nó thoát khỏi đường ống 6 nước đi của chuyên gia:

<!--en:73de3916-->
- **Ba lối thoát khỏi lộ trình (mũi tên nét đứt):** Bản sao rời khỏi đường màu xanh của chuyên gia trong **$17.2\%$** số lượt – bước sang phải từ ô 0 vào ô 1, hoặc bước lên/sang phải từ ô 9 và ô 14 vào ô 10.

<!--en:0b819fe4-->
- **Trôi dạt không nhãn:** Một khi lọt vào ô 1 hoặc ô 10, bản sao hành động ngẫu nhiên đều ($1/4$ mỗi hướng), thường xuyên lang thang rơi xuống các hố 5, 7 và 11.

<!--en:e68e0353-->
::: {.slide title="Phân rã mức sụt giảm hiệu năng 34 điểm của bản sao"}

<!--en:ccc6dce7-->
[Lỗi khớp trên lộ trình so với dịch chuyển phân phối ngoài lộ trình]{.kicker}

<!--en:8e9c777e-->
Biến các ô ngoài lộ trình thành hấp thụ giúp tách mức mất mát $34.0$ điểm ($1.000 \to 0.660$) thành lỗi ngay trên lộ trình và dịch chuyển phân phối ngoài lộ trình:

<!--en:7f04a97f-->
- **Rơi hố ngay từ lộ trình ($23.6$ điểm):** Trong $82.8\%$ số lượt không bao giờ rời lộ trình, bản sao về đích $71.5\%$ số lần ($0.828 \times 0.285 = 0.236$ bị mất do rơi thẳng xuống hai hố sát cạnh 5 và 12).

<!--en:dbde9acd-->
- **Thất bại ngoài lộ trình ($10.4$ điểm):** Trong $17.2\%$ số lượt trượt khỏi lộ trình, chỉ có $39.4\%$ cứu vãn được ($0.172 \times 0.606 = 0.104$ bị mất); nếu gán nhãn toàn bộ các ô ngoài lộ trình với cùng mức lỗi $18.2\%$, tỷ lệ thành công tổng thể tăng từ **$0.660$ lên $0.735$**.

<!--en:4cf2d70b-->
::: {.slide title="DAgger: tổng hợp tập dữ liệu"}

<!--en:26b4af2b-->
[Thu thập trạng thái từ tác nhân học, lấy nhãn từ chuyên gia]{.kicker}

<!--en:f910b1f9-->
- **Gán nhãn lại tương tác (Ross và cộng sự, 2011):** Cho tác nhân hiện tại $\hat{\pi}_k$ chạy tương tác rồi truy vấn chuyên gia $\pi^*$ ngay trên các trạng thái mà tác nhân thực sự đi qua.

<!--en:be67064f-->
- **Tích lũy qua mọi vòng:** Gộp các cặp vừa gán nhãn vào $\mathcal{D}_k = \mathcal{D}_{k-1} \cup \mathcal{D}_{\textrm{new}}$ rồi khớp lại $\hat{\pi}_{k+1}$ để không bao giờ quên các trạng thái ở những vòng trước.

<!--en:d985e8e8-->
::: {.slide title="Bốn vòng DAgger khôi phục phần hao hụt ngoài lộ trình"}

<!--en:fbcd4abc-->
[Hội tụ thực nghiệm tới trần bao phủ toàn phần]{.kicker}

<!--en:2def91f0-->
Chạy 4 vòng DAgger (10 lượt tác nhân mỗi vòng qua 10 hạt giống) khép kín khoảng cách dịch chuyển phân phối từ $0.660$ lên mức trần bao phủ toàn phần $0.735$:

<!--en:90efa0ec-->
- **Vì sao DAgger chạm mức $0.735$ rồi dừng lại:** Một khi tác nhân ghé thăm và nhận nhãn chuyên gia tại các ô 1, 2, 3, 6 và 10, mọi trạng thái khả đạt đều mang lỗi $\varepsilon = 0.182$; khoảng cách còn lại ($0.735$ so với $1.000$) chính là tỷ lệ lỗi phân loại mỗi bước $\varepsilon$.

<!--en:a02cd973-->
::: {.slide title="Tinh chỉnh có giám sát và chưng cất theo chính sách"}

<!--en:ef2970b1-->
[Học bắt chước trong các mô hình ngôn ngữ lớn]{.kicker}

<!--en:b8f3919f-->
Trong MDP mức token của §{sec_mdp}, các giai đoạn hậu huấn luyện tiêu chuẩn của mô hình ngôn ngữ lớn ánh xạ trực tiếp sang sao chép hành vi và DAgger:

<!--en:caa2f926-->
| Khái niệm học bắt chước | Đối ứng trong hậu huấn luyện mô hình ngôn ngữ |

<!--en:450f4710-->
| **Trạng thái $s_t$ và hành động $a_t$** | Prompt cộng tiền tố đã sinh $(x, y_{<t})$ và token kế tiếp $y_t$ |

<!--en:44572b2c-->
| **Sao chép hành vi trên $\mathcal{D}^*$** | **Tinh chỉnh có giám sát (SFT):** entropy chéo trên các câu trả lời chuyên gia tuyển chọn |

<!--en:ec50c1a1-->
| **Dịch chuyển phân phối khi triển khai** | Độ chệch tiếp xúc tự hồi quy khi mô hình đặt điều kiện trên các token tự lấy mẫu |

<!--en:59ef564c-->
| **Chi phí phục hồi $u$ so với tầm $T$** | $u$ nhỏ đối với một từ đồng nghĩa văn phong, nhưng $u \approx T - t$ nếu sai dấu số học ngay từ đầu |

<!--en:971925b9-->
| **DAgger với chuyên gia tương tác** | **Chưng cất theo chính sách:** mô hình trò tự sinh tiền tố $y_{<t} \sim \pi_\theta$, mô hình thầy gán nhãn $\pi^*(\cdot \mid x, y_{<t})$ |

<!--en:2c49e808-->
::: {.slide title="Kiểm tra khái niệm: học bắt chước và DAgger"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:7a1a4355-->
Kiểm tra mức độ nắm vững về dịch chuyển phân phối, lỗi tích lũy và DAgger:

<!--en:2ca377af-->
1. **Mở rộng lượng dữ liệu:** Trên FrozenLake êm, vì sao việc tăng tập dữ liệu sao chép hành vi từ $3$ lượt chuyên gia lên $1{,}000$ lượt chuyên gia vẫn giữ nguyên tỷ lệ thành công của bản sao lấy mẫu ở đúng mức $0.660$?

<!--en:5eb90420-->
2. **Cận bậc hai so với cận bậc nhất:** Dưới điều kiện nào của tác vụ thì phần (ii) của mệnh đề lỗi tích lũy ($u\,\varepsilon\,T$) suy biến ngược trở lại tốc độ bậc hai $O(\varepsilon\,T^2)$ ngay cả khi $\varepsilon$ đã nhỏ trên $d_t^{\hat{\pi}}$?

<!--en:1bf2b8bd-->
3. **Thu hẹp khoảng cách còn lại:** Sau 4 vòng DAgger trên FrozenLake êm, tỷ lệ thành công của tác nhân bão hòa ở $0.735$. Cần thay đổi yếu tố nào để đẩy tỷ lệ thành công từ $0.735$ tiến về $1.000$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:6235286f-->
1. Trên mặt băng êm tất định, chuyên gia luôn đi đúng lộ trình 6 ô như nhau ở mọi lượt; thêm $1{,}000$ lượt chỉ lặp lại đúng 6 cặp đó mà không bao giờ gán nhãn cho các ô ngoài lộ trình là $1, 2, 3, 6, 10$.

<!--en:4a68f0ae-->
2. Khi một sai lầm đơn lẻ mang tính chí mạng không thể cứu vãn (chẳng hạn rơi xuống hố băng), chi phí phục hồi sau một bước $u$ lớn ngang tầm thời gian còn lại $\approx T - t$, khiến $u\,\varepsilon\,T = \Theta(\varepsilon\,T^2)$.

<!--en:325b514d-->
3. Ta buộc phải giảm lỗi khớp mỗi bước $\varepsilon$ của bộ phân loại xuống dưới $0.182$ (chẳng hạn huấn luyện nhiều bước hơn hoặc triển khai theo chế độ tham lam); DAgger chỉ xóa bỏ dịch chuyển phân phối chứ không giảm lỗi phân loại cơ sở $\varepsilon$.

<!--en:0e99ede7-->
::: {.slide title="Tóm tắt: các phương pháp học bắt chước"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:0d3fd178-->
| Phương pháp / chế độ | Phân phối huấn luyện | Thiếu hụt lợi tức kỳ vọng và tính chất chính |

<!--en:c1c97352-->
| **Sao chép hành vi (BC)** | Trạng thái chuyên gia $s \sim d_t^{\pi^*}$ | $\leq \varepsilon T(T+1)/2 = O(\varepsilon T^2)$; không cần tương tác môi trường hay phần thưởng |

<!--en:e889f802-->
| **Triển khai BC tham lam** | Trạng thái chuyên gia $s \sim d_t^{\pi^*}$ | Thành công trên tác vụ tất định nếu $\mathrm{argmax}_a \hat{\pi}(a \mid s) = \pi^*(s)$ dọc lộ trình |

<!--en:6cf19062-->
| **DAgger** | Trạng thái tác nhân tích lũy $s \sim d_t^{\hat{\pi}_k}$ | $\leq u\,\varepsilon\,T = O(u\varepsilon T)$ cho tác vụ có thể phục hồi; cần chuyên gia tương tác trực chiến |

<!--en:a6815f37-->
| **SFT mô hình ngôn ngữ** | Tiền tố tuyển chọn từ người/mô hình thầy | Chịu độ chệch tiếp xúc trên chuỗi suy luận dài khi lỗi làm trôi ngữ cảnh |

<!--en:ce713421-->
| **Chưng cất theo chính sách** | Tiền tố của trò được thầy gán nhãn lại | Hiện thực hóa DAgger cho LLM bằng phân phối logit của thầy $\pi^*(\cdot \mid x, y_{<t})$ |

<!--en:4da0c222-->
**Tiếp theo (điều khiển tối ưu ở §{sec_optimal_control} và gradient chính sách ở §{sec_policygradient}):** Khi không có sẵn chuyên gia để bắt chước, ta hoặc lấy đạo hàm trực tiếp xuyên qua động lực vật lý liên tục đã biết $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$ bằng LQR, iLQR và MPC (§{sec_optimal_control}), hoặc tối ưu hóa trực tiếp chính sách có tham số $\pi_\theta(a \mid s)$ từ các phần thưởng vô hướng lấy mẫu thông qua gradient chính sách hàm điểm (§{sec_policygradient}).
