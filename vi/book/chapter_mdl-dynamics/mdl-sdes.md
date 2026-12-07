<!--en:ff7f2011-->
# Phương trình vi phân ngẫu nhiên

<!--en:7c0f24b1-->
Mọi quỹ đạo ở các mục trước đều hoàn toàn xác định bởi điểm xuất phát, và một dòng tất định không bao giờ quên nó đến từ đâu: hai điểm đầu khác nhau luôn đi tới hai điểm cuối khác nhau. Ngược lại, các mô hình khuếch tán của :numref:`chap_diffusion` được xây dựng trên một quá trình biết quên. *Quá trình thuận* của chúng trộn dần nhiễu mới vào trạng thái từng chút một cho tới khi không còn chút dấu vết nào của điểm xuất phát, nhờ đó quá trình sinh dữ liệu – vốn chạy ngược lại từ cuối về đầu – luôn có một phân phối xuất phát cố định đã biết trước. Một quá trình như vậy cũng tuân theo phương trình vi phân, nhưng không phải loại phương trình mà giải tích thông thường xử lý được.

<!--en:b435d507-->
Chúng ta hãy bắt đầu bằng một ví dụ đủ nhỏ để nhẩm theo bằng tay. Lấy một con số $x_0 = 2$. Ở mỗi bước, giữ lại $99\%$ giá trị hiện tại rồi cộng thêm một biến ngẫu nhiên Gauss độc lập có độ lệch chuẩn $\sqrt{0.02} \approx 0.14$:

<!--en:e2f2b0d5-->
Sau $400$ bước, kỳ vọng giảm xuống còn $2 \cdot 0.99^{400} \approx 0.036$, và phương sai tiến sát tới $1$ – điểm cân bằng nơi phần phương sai $2\%$ bị gọt đi ở mỗi bước vừa khít với lượng $0.02$ được bơm bù vào. Bất kỳ điểm xuất phát nào khác cũng kết thúc ở cùng chỗ đó: một mẫu rút từ phân phối xấp xỉ $\mathcal{N}(0, 1)$. Tuy nhiên có một chi tiết trong công thức truy hồi này trông khá lạ. Nếu xem đây là quá trình thời gian liên tục rời rạc hóa với bước thời gian $h = 0.01$, thì hệ số suy giảm $0.99 = 1 - h$ làm thay đổi $x$ một lượng cỡ $h$, trong khi nhiễu lại có độ lớn cỡ $\sqrt{h}$ chứ không phải $h$. Cách chọn bậc này là bắt buộc: nhiễu cỡ $h$ sẽ triệt tiêu hoàn toàn khi $h \to 0$, chỉ có nhiễu cỡ $\sqrt{h}$ mới tồn tại được ở giới hạn – kéo theo bình phương của nó có bậc $h$, ngang bậc với số hạng trôi. Giải tích thông thường luôn vứt bỏ bình phương của các số gia nhỏ, vì vậy chỉ riêng sự thật này đã đòi hỏi cả một phép tính vi tích phân mới.

<!--en:0538cde5-->
Giới hạn liên tục của loại nhiễu ấy là chuyển động Brown, đặt theo tên nhà thực vật học Robert Brown, người vào năm 1827 đã quan sát các hạt nhỏ phóng ra từ hạt phấn hoa rung lắc hỗn loạn trong nước. Norbert Wiener xây dựng nền tảng toán học chặt chẽ cho nó vào năm 1923, và Kiyoshi Itô thiết lập giải tích ngẫu nhiên vào thập niên 1940 :cite:`Ito.1944` xoay quanh một quy tắc duy nhất: bình phương của các số gia Brown ngắn cộng dồn lại bằng đúng khoảng thời gian trôi qua, làm quy tắc đạo hàm hàm hợp xuất hiện thêm số hạng đạo hàm cấp hai.

<!--en:61777fbc-->
Chúng ta sẽ dựng chuyển động Brown từ trò tung đồng xu và dựng giải tích Itô từ quy tắc bình phương số gia đó. Sau đó ta giải tường minh quá trình đứng sau hệ thức truy hồi mở đầu bài – chính là quá trình thuận của :numref:`sec_diffusion-gaussian-paths`. Khi biết điểm xuất phát, phân phối của trạng thái tại mọi thời điểm đều là phân phối Gauss, nhờ đó mô hình khuếch tán có thể làm nhiễu dữ liệu tới bất kỳ mức nào chỉ bằng một lần rút mẫu duy nhất. Phần mô phỏng số và đo lường bậc sai số của nó có thể để dành cho lần đọc thứ hai. Trong toàn bài, chỉ có quy tắc cộng bình phương số gia là khó tin thoạt đầu, nhưng chứng minh của nó vỏn vẹn có sáu dòng.

<!--en:30ccf6fd-->
## Chuyển động Brown

<!--en:f453f989-->
### Nhiễu trong vai trò quá trình thuận

<!--en:ee5b333a-->
Trước khi xây dựng bộ máy toán học, hãy kiểm tra xem một quá trình thuận bắt buộc phải làm được việc gì. Khởi hành từ dữ liệu phân phối theo $p_0 = p_{\textrm{data}}$, nó phải kết thúc tại một phân phối cố định đã biết bất kể dữ liệu ban đầu có hình thù ra sao:

<!--en:153024a1-->
nhằm bảo đảm khâu sinh dữ liệu luôn biết rõ phải bắt đầu từ đâu. Không một dòng tất định cố định nào làm được việc này đồng thời cho hai tập dữ liệu khác nhau. Dòng là một ánh xạ khả nghịch $\Phi$ (:numref:`sec_mdl-odes-solvers`), nên nếu nó đưa hai phân phối $p$ và $q$ về cùng một phân phối đích thì chỉ cần tác động $\Phi^{-1}$ sẽ suy ra ngay $p = q$.

<!--en:373a4ef7-->
Chúng ta hãy thử ba quá trình khác nhau trên hai "tập dữ liệu" tối giản nhất có thể: khối điểm đặt tại $x_0 = 2$ và khối điểm đặt tại $x_0 = -2$.

<!--en:173cba01-->
- **Chỉ có độ trôi**, $\dot{x} = -x$. Nghiệm $x(t) = x_0 e^{-t}$ đưa hai điểm xuất phát về $\pm 2e^{-3} = \pm 0.0996$ tại $t = 3$. Chúng chụm về điểm đơn $0$ chứ không phải phân phối Gauss, và ở mọi thời điểm hữu hạn chúng vẫn là hai điểm rời rạc tách biệt.

<!--en:3321b299-->
- **Chỉ có nhiễu**, $dX = \sqrt{2}\, dW$, nghĩa là $X_t = x_0 + \sqrt{2}\, W_t$ với quá trình nhiễu $W$ có phương sai tăng tuyến tính theo thời gian (tiểu mục kế tiếp sẽ kiến thiết tường minh quá trình này). Phân phối của $X_t$ là $\mathcal{N}(x_0, 2t)$: mỗi đám mây vẫn giữ nguyên tâm tại $\pm 2$ trong khi độ lệch chuẩn $\sqrt{2t}$ phình ra không giới hạn (bằng $2.45$ tại $t = 3$). Điểm xuất phát chỉ mờ nhạt đi một cách tương đối so với bề rộng đang phình to mãi chứ không có phân phối giới hạn dừng.

<!--en:83bfd0b9-->
- **Kết hợp cả hai**, $dX = -X\,dt + \sqrt{2}\, dW$. Xuất phát từ bất kỳ điểm nào trong hai điểm, phân phối tại $t = 3$ là $\mathcal{N}(\pm 0.0996,\, 0.9975)$, như :numref:`sec_mdl-ornstein-uhlenbeck` sẽ chứng minh. Hai phân phối này gần như không thể phân biệt với nhau và cũng không thể phân biệt với $\mathcal{N}(0, 1)$.

<!--en:35ba17f3-->
![Một quá trình thất bại, một quá trình dùng được và quá trình ta chọn dùng, khởi hành từ hai điểm đầu $x_0=\pm2$. Chỉ có độ trôi sẽ gom mọi điểm đầu về điểm $0$. Chỉ có nhiễu sẽ giữ nguyên mỗi điểm đầu làm tâm của đám mây có đường bao hai lần độ lệch chuẩn $x_0\pm2\sqrt{2t}$ (nét đứt) phình mãi không bị chặn. Kết hợp cả hai sẽ đưa mọi điểm đầu về chung một phân phối giới hạn $\mathcal N(0,1)$ vẽ xoay ngang ở bên phải. Các đường màu lục biểu diễn kỳ vọng.](../img/mdl-dyn-sde-paths.svg)

<!--en:cf1ad5c4-->
:numref:`fig_mdl-dyn-sde-paths` vẽ so sánh cả ba trường hợp. Chỉ có quá trình đầu tiên thất bại hoàn toàn. Quá trình thứ hai dùng được và thực tế vẫn đang được sử dụng: một khi phương sai $2t$ lớn vượt trội phương sai của dữ liệu gốc, vị trí xuất phát hầu như không còn đáng kể; những quá trình kiểu này gọi là *bùng nổ phương sai* vì do không có phân phối giới hạn nên chúng buộc phải đẩy phương sai cuối lên thật lớn. Quá trình thứ ba là ví dụ xuyên suốt của mục này, và hệ thức truy hồi mở đầu bài chính là mô phỏng rời rạc của nó: lực trôi kéo mọi điểm xuất phát về điểm không trong khi nhiễu bơm bù lại phần phương sai vừa bị lực trôi lấy mất, giúp hai tác động cân bằng ổn định tại phương sai $1$.

<!--en:45d6d527-->
Tổng quát, một quá trình thuận thuộc họ này gồm một trường vector tất định cộng với một số hạng nhiễu. Với dữ liệu trong $\mathbb{R}^d$, ta viết

<!--en:0af15bdd-->
đọc theo trực giác là: trong khoảng thời gian ngắn $dt$, trạng thái dịch chuyển theo vận tốc $\mathbf{f}$ nhân với $dt$, đồng thời nhận thêm một cú hích ngẫu nhiên có biên độ quy định bởi $g$. Độ trôi điều khiển kỳ vọng, còn khuếch tán bơm phương sai. Tới lúc này ký hiệu $d\mathbf{W}$ mới chỉ là hình thức. Ta sẽ định nghĩa chặt chẽ nó trên một tọa độ trước, rồi mới quay lại không gian $\mathbb{R}^d$ ở cuối phần giải tích Itô.

<!--en:e0cc7d24-->
### Từ bước đi ngẫu nhiên đến quá trình Wiener

<!--en:5c4b8f66-->
Ta gắn đối tượng toán học cụ thể cho ký hiệu trên bằng cách lấy giới hạn của quá trình ngẫu nhiên đơn giản nhất có thể: bước đi ngẫu nhiên điều khiển bởi các lần tung đồng xu. Phép lấy giới hạn này giải thích trọn vẹn nguồn gốc của dấu căn bậc hai trong công thức truy hồi.

<!--en:2ea9e82e-->
Cố định thời lượng mỗi bước $\Delta t$ và cho một chất điểm thực hiện các bước nhảy độc lập có độ lớn $\pm\sqrt{\Delta t}$, dấu cộng hay trừ được chọn bằng một đồng xu cân đối. Sau $k$ bước, tại thời điểm $t = k\,\Delta t$, vị trí chất điểm là tổng của $k$ bước nhảy độc lập có kỳ vọng bằng không và phương sai mỗi bước bằng $\Delta t$. Do phương sai của các biến độc lập cộng được với nhau (:numref:`subsec_mdl-covariance`), ta có

<!--en:eaac1a0f-->
bất kể kích thước bước bằng bao nhiêu. Chẳng hạn với $\Delta t = 0.01$, $100$ bước cỡ $\pm 0.1$ cho phương sai $100 \cdot 0.01 = 1$ tại thời điểm $1$. Nếu đi bước cỡ $\pm 0.01$ trên cùng chiếc đồng hồ đó thì phương sai tụt xuống $0.01$, còn đi bước cỡ $\pm 1$ thì phương sai vọt lên $100$. Tổng quát, bước nhảy cỡ $c\,\Delta t^{a}$ tạo ra phương sai $c^2\, t\, \Delta t^{2a - 1}$ tại thời điểm $t$; đại lượng này tiến về $0$ nếu $a > \tfrac12$ và tiến ra $\infty$ nếu $a < \tfrac12$. Duy nhất lũy thừa căn bậc hai để lại phương sai hữu hạn khác không ở giới hạn, và đó là lý do căn bậc hai xuất hiện trở lại trong số hạng nhiễu của mọi lược đồ số về sau.

<!--en:e45351f9-->
Khi $\Delta t \to 0$, số bước nhảy trước thời điểm $t$ tăng ra vô hạn, và định lý giới hạn trung tâm (:numref:`subsec_mdl-gaussian-clt`) biến vị trí chất điểm thành biến Gauss: tổng của rất nhiều số hạng độc lập có kỳ vọng bằng không và tổng phương sai bằng $t$ tuân theo phân phối xấp xỉ $\mathcal{N}(0, t)$.

<!--en:59b3439d-->
Quá trình giới hạn thu được mang tên **chuyển động Brown** hay **quá trình Wiener** :cite:`Wiener.1923`, được định nghĩa bởi bốn tính chất:

<!--en:7ed5f095-->
2. **số gia độc lập**: với mọi $s < t$, số gia $W_t - W_s$ độc lập với toàn bộ quỹ đạo tính đến thời điểm $s$;

<!--en:8608fa13-->
3. **số gia Gauss**: $W_t - W_s \sim \mathcal{N}(0,\, t - s)$;

<!--en:3570656f-->
4. các quỹ đạo mẫu liên tục.

<!--en:fadae081-->
Sự tồn tại của một quá trình thỏa mãn trọn bốn tính chất trên là định lý Wiener, còn sự hội tụ của các bước đi ngẫu nhiên đã co giãn về quá trình đó là định lý Donsker; ta công nhận cả hai định lý này. Quá trình lan rộng mãi với độ lệch chuẩn $\sqrt{t}$ (:numref:`fig_mdl-dyn-brownian-paths`), và các số gia của nó có dạng

<!--en:c5870210-->
tức một biến ngẫu nhiên phân phối chuẩn tắc nhân với $\sqrt{\Delta t}$.

<!--en:258ca581-->
![Một đường đi tung đồng xu gồm $1000$ bước $\pm\sqrt{0.001}$, quan sát trên các lưới $\Delta t=0.1$, $0.01$ và $0.001$ (nét xám mờ là đường đi đầy đủ). Mỗi góc nhìn trên lưới thưa bản thân nó cũng là một bước đi ngẫu nhiên có phương sai bước bằng $\Delta t$; làm mịn lưới chỉ điền thêm chi tiết nhỏ chứ không làm đổi hình dáng ở thang lớn. Tại mỗi thời điểm cố định, độ trải rộng bám theo hai đường bao $\pm\sqrt t$ và $\pm2\sqrt t$.](../img/mdl-dyn-brownian-paths.svg)

<!--en:3aab2198-->
Tính độc lập của các số gia cũng ấn định luôn mối tương quan giữa hai giá trị của $W$ tại hai thời điểm bất kỳ. Với $s \le t$, viết $W_t = W_s + (W_t - W_s)$. Số gia độc lập với $W_s$ và có kỳ vọng bằng không nên $\textrm{Cov}(W_s, W_t) = \mathbb{E}[W_s^2] = s = \min(s, t)$: quá trình mang nguyên vị trí tại thời điểm $s$ đi tiếp rồi cộng chồng thêm phần nhiễu không tương quan lên trên. Công thức ngắn gọn này giàu ý nghĩa hơn nhiều so với chứng minh một dòng của nó: vì phân phối Gauss đồng thời hoàn toàn xác định bởi kỳ vọng và hiệp phương sai, mọi quá trình có phân phối Gauss đồng thời tại mọi tập hữu hạn thời điểm, kỳ vọng bằng không, hiệp phương sai $\min(s, t)$ và quỹ đạo liên tục đều chính là chuyển động Brown.

<!--en:8a51c6d8-->
Chính quy luật co giãn của số gia làm cho quỹ đạo trở nên nhám cực độ. Quỹ đạo Brown liên tục ở mọi nơi nhưng không khả vi tại bất kỳ điểm nào – một định lý của Paley, Wiener và Zygmund :cite:`Paley.Wiener.Zygmund.1933`. Quy luật số gia ở :eqref:`eq_mdl-sde-increment` chỉ ra ngay lý do trực quan:

<!--en:86b22cbf-->
khiến tỷ sai phân phình to không giới hạn khi bước thời gian co nhỏ. Đây chưa phải chứng minh chặt chẽ (nó mới bác bỏ sự tồn tại đạo hàm tại từng thời điểm cố định, trong khi khẳng định "không khả vi tại bất kỳ đâu" xét đồng thời mọi thời điểm trên quỹ đạo), nhưng đã chỉ trúng trở ngại cốt lõi.

<!--en:f7a154dd-->
Co giãn thời gian đi hệ số $c$ đồng thời co giãn không gian đi $\sqrt{c}$ lại trả về một chuyển động Brown mới (bài tập :exref:`ex_mdl-sdes-brownian-scaling-exit-times`), nên dù phóng đại vào quỹ đạo ở thang độ nhỏ tới đâu ta vẫn thấy nguyên độ nhám lởm chởm ấy, trái hẳn với đường cong khả vi vốn duỗi phẳng dần thành tiếp tuyến. Do đó đạo hàm $dW/dt$ không tồn tại, và ký hiệu $dW$ bắt buộc phải được định nghĩa trực tiếp bên trong dấu tích phân. Giải tích Itô đảm nhận nhiệm vụ đó.

<!--en:b5bcac24-->
### Mô phỏng quỹ đạo Brown

<!--en:34c5c28c-->
Biểu thức số gia ở :eqref:`eq_mdl-sde-increment` đồng thời là công thức mô phỏng trực tiếp: chỉ cần lấy tổng tích lũy của các bước nhảy $\sqrt{\Delta t}\,\xi$. Chúng ta sinh $20{,}000$ quỹ đạo trên đoạn $[0, 1]$ với $500$ bước chia và đặt ra một câu hỏi. Tại một thời điểm đơn lẻ bất kỳ, $W_t \sim \mathcal{N}(0, t)$ nên có $95.4\%$ số quỹ đạo nằm lọt bên trong dải $\pm 2\sqrt{t}$ – đường bao ngoài trên :numref:`fig_mdl-dyn-brownian-paths`. Vậy có bao nhiêu phần các quỹ đạo nằm lọt bên trong đường bao đó *tại mọi thời điểm* suốt từ đầu đến cuối? Rất đáng thử đoán trước khi chạy ô mã.

<!--en:0b61dce5-->
Xét riêng tại mốc cuối $t = 1$, tỷ lệ đúng bằng khoảng $95\%$ như lý thuyết bắt buộc. Thế nhưng chỉ khoảng bảy trên mười quỹ đạo nằm trong đường bao tại đủ cả $50$ mốc chia đều, và chỉ còn nhỉnh hơn một nửa một chút khi kiểm tra trên đủ $500$ mốc. Một dải tin cậy đúng tại từng thời điểm riêng rẽ không hề đúng cho toàn bộ đường đi: mỗi lần ngó thêm vào quỹ đạo là thêm một cơ hội bắt gặp nó vọt ra ngoài biên. Nếu giám sát liên tục tại mọi thời điểm tức thời thì không một quỹ đạo nào nằm gọn bên trong cả, bởi ở sát $t = 0$ quỹ đạo Brown cắt qua biên $\pm 2\sqrt{t}$ vô hạn lần (theo luật logarit lặp mà ta không chứng minh). Phát biểu về phân phối tại một thời điểm yếu hơn rất nhiều so với phát biểu trên toàn quỹ đạo; sự phân biệt này sẽ quay trở lại dưới hình hài sai số yếu và sai số mạnh của thuật toán mô phỏng (:numref:`sec_mdl-sde-strong-weak`).

<!--en:c0dbd53c-->
## Giải tích Itô

<!--en:46e155d7-->
### Biến thiên bậc hai

<!--en:b75cb6df-->
Giải tích cổ điển dừng khai triển Taylor ở bậc nhất vì bình phương của một số gia nhỏ có thể bỏ qua. Với chuyển động Brown điều đó không còn đúng nữa, và kết quả của tiểu mục này cho biết chính xác lượng bình phương còn sót lại bằng bao nhiêu. Toàn bộ phần còn lại của mục đều đứng trên kết quả này.

<!--en:67452993-->
Xét một phân hoạch $0 = t_0 < t_1 < \cdots < t_n = t$ với các bước thời gian $\Delta t_i = t_{i+1} - t_i$ và độ mịn lưới $h_{\max} = \max_i \Delta t_i$, rồi cộng tất cả bình phương số gia của một đường đi dọc theo phân hoạch đó. Đối với đường đi khả vi $x$ có đạo hàm bị chặn $|x'| \le M$, định lý giá trị trung bình cho $|\Delta x_i| \le M\, \Delta t_i$, suy ra

<!--en:59fc8cc0-->
tiến về không khi lưới mịn dần: bình phương số gia của hàm trơn có bậc $\Delta t^2$. Trái lại, bình phương số gia Brown có bậc $\Delta t$ vì $\mathbb{E}[(\Delta W_i)^2] = \Delta t_i$, nên tổng của chúng luôn bằng $t$ dù lưới chia mịn tới đâu (:numref:`fig_mdl-dyn-qv-convergence`). Tổng trên lưới hữu hạn là biến ngẫu nhiên, nhưng dao động của nó triệt tiêu hoàn toàn ở giới hạn.

<!--en:7cf34bb8-->
**Mệnh đề (biến thiên bậc hai của chuyển động Brown).** *Khi độ mịn lưới $h_{\max} \to 0$,*

<!--en:c0743fc3-->
**Chứng minh.** Mỗi số gia tuân theo phân phối $\mathcal{N}(0, \Delta t_i)$, nên $\mathbb{E}[(\Delta W_i)^2] = \Delta t_i$ và $\mathbb{E}[Q_n] = \sum_i \Delta t_i = t$ trên mọi phân hoạch. Để tính độ phân tán, sử dụng mômen bậc bốn của biến Gauss là $3\,\Delta t_i^2$, ta có $\textrm{Var}\!\left((\Delta W_i)^2\right) = 3\Delta t_i^2 - \Delta t_i^2
= 2\Delta t_i^2$; vì các số gia độc lập với nhau nên phương sai của tổng bằng tổng các phương sai:

<!--en:1128b7ca-->
từ đó suy ra hội tụ trung bình bình phương. $\blacksquare$

<!--en:ba1cb219-->
Khẳng định trên rất đáng dừng lại suy ngẫm: từng số gia riêng lẻ hoàn toàn ngẫu nhiên, vậy mà ở giới hạn tổng bình phương của chúng lại tất định. Trên lưới chia đều gồm $n$ khoảng của đoạn $[0, 1]$, chứng minh trên cho biết tổng bình phương có độ lệch chuẩn $\sqrt{2/n}$ – bằng $0.35$ khi $n = 16$ và chỉ còn $0.003$ khi $n = 2^{18}$.

<!--en:e3320174-->
![Tổng tích lũy bình phương các số gia dọc theo một quỹ đạo Brown ứng với lưới chia $n = 16$, $256$ và $4096$ khoảng (màu càng sẫm lưới càng mịn). Các đường tổng hội tụ sát về đường thẳng $y = t$, trong khi tổng tương ứng của đường cong trơn $\sin 2\pi t$ (màu xám) co về không theo quy luật $2\pi^2/n$.](../img/mdl-dyn-qv-convergence.svg)

<!--en:cf3592df-->
Mệnh đề vừa chứng minh thường được tóm gọn thành **bảng nhân Itô** – bộ quy tắc thực hành cho tích các vi phân:

<!--en:bd648622-->
Quy tắc đầu tiên là cách viết tốc ký cho :eqref:`eq_mdl-sde-qv`, và cần nhớ đây là phát biểu về tổng tích lũy. Bình phương của một số gia đơn lẻ bằng $\Delta t\,\xi^2$, hiếm khi nằm sát $\Delta t$: cứ khoảng bốn lần thì có một lần nó nhỏ hơn một phần mười $\Delta t$, và khoảng sáu lần thì có một lần nó vượt quá hai lần $\Delta t$. Chỉ khi cộng gộp qua thật nhiều bước thì các dao động mới triệt tiêu để hội tụ như chứng minh đã chỉ ra. (Riêng với bước đi tung đồng xu thì bình phương mỗi bước luôn bằng đúng $\Delta t$ ngay tức khắc.) Hai quy tắc còn lại ghi nhận rằng $dW\,dt$ (cỡ $\Delta t^{3/2}$) và $(dt)^2$ đều tiến về không nhanh hơn $\Delta t$ nên không đóng góp gì ở giới hạn.

<!--en:30afdaba-->
Trên các lưới đủ mịn, dao động nhỏ tới mức chỉ một quỹ đạo duy nhất đã phô bày rõ giới hạn. Ta lấy mẫu một quỹ đạo trên $2^{18}$ khoảng chia của $[0, 1]$, quan sát nó trên các lưới con thưa hơn và in tổng bình phương đặt cạnh độ lệch chuẩn lý thuyết. Để đối chứng, ta in cùng tổng đó cho đường cong trơn $x(t) = \sin 2\pi t$ đặt cạnh giá trị xấp xỉ $2\pi^2/n$ – tức bước lưới $1/n$ nhân với $\int_0^1 x'(t)^2\,dt = 2\pi^2$.

<!--en:9c6cf51c-->
Cột chuyển động Brown dao động quanh mốc $1$ với đúng độ lệch chuẩn $\sqrt{2/n}$ như chứng minh dự báo: trên $16$ khoảng chia nó thường rơi vào khoảng $0.5$ đến $1.6$, và tới $n = 2^{18}$ thì nằm sát $1$ trong phạm vi khoảng $0.01$. Cột hàm trơn vẫn còn ở mức $1.22$ khi $n = 16$, nhưng co nhỏ nhanh theo $2\pi^2/n$ và khớp với công thức dự báo tới ba chữ số có nghĩa kể từ $n = 256$ trở đi.

<!--en:ec6da67a-->
### Tích phân Itô

<!--en:9b573eeb-->
Quỹ đạo không khả vi buộc ta phải định nghĩa trực tiếp tích phân theo $dW$. Hãy thử ngay với tích phân đơn giản nhất là $\int_0^t W\,dW$, và ta sẽ thấy định nghĩa tổng Riemann quen thuộc không còn cho ra một đáp số duy nhất nữa.

<!--en:b5a4fad2-->
Khi tích phân theo hàm trơn, các tổng Riemann lấy giá trị hàm dưới dấu tích phân tại đầu mút trái, đầu mút phải hay điểm giữa của từng khoảng chia đều hội tụ về chung một giới hạn. Ở đây thì không. Khi bản thân $W$ là hàm dưới dấu tích phân, tổng lấy tại đầu mút phải lớn hơn tổng lấy tại đầu mút trái một lượng bằng

<!--en:f95d2e80-->
theo đúng mệnh đề biến thiên bậc hai vừa chứng minh. Hai cách rời rạc hóa của "cùng một" tích phân lại lệch nhau một lượng hữu hạn và hoàn toàn tất định. Hãy kiểm chứng ngay trên một quỹ đạo gồm $1000$ bước.

<!--en:432fa0c6-->
Tổng đầu mút trái là một số ngẫu nhiên thay đổi theo từng lần chạy. Tổng đầu mút phải luôn lớn hơn tổng trái đúng bằng tổng bình phương các số gia tới tận chữ số in ra cuối cùng, y hệt đồng nhất thức đại số ở trên. Điều mà lượt chạy số cho thấy rõ thêm là độ lớn của khoảng chênh đó: nó luôn nằm quanh mốc $1$ trong phạm vi khoảng $0.1$ (độ lệch chuẩn bằng $\sqrt{2/1000} \approx 0.045$), và chia lưới mịn đến mấy cũng không làm khoảng chênh này khép lại.

<!--en:6191f2fb-->
Cả hai tổng đều có giới hạn, và ta tìm được ngay cả hai từ những gì đã biết. Tổng cộng của chúng rút gọn nối tiếp vì $\left(W_{t_{i+1}} + W_{t_i}\right)\Delta W_i = W_{t_{i+1}}^2 - W_{t_i}^2$ cộng lại bằng đúng $W_t^2$ trên mọi phân hoạch, trong khi hiệu của chúng tiến tới $t$. Suy ra tổng đầu mút trái hội tụ trung bình bình phương về $\tfrac12\left(W_t^2 - t\right)$ và tổng đầu mút phải hội tụ về $\tfrac12\left(W_t^2 + t\right)$. Giải tích thông thường hẳn sẽ trả lời $\tfrac12 W_t^2$ – không trùng với giới hạn nào mà lại bằng trung bình cộng của cả hai. Ta buộc phải chọn cố định một điểm đánh giá hàm trên mỗi khoảng chia, và lựa chọn đó làm thay đổi giá trị tích phân. Vậy nên chọn tổng nào làm định nghĩa tích phân?

<!--en:8000af2e-->
Itô chọn đầu mút trái để hàm dưới dấu tích phân không bao giờ được nhìn trước số gia sắp xảy ra. Trò chơi đặt cược công bằng giải thích rất rõ lý do. Hãy xem $\Delta W_i$ là kết quả thắng thua của ván cược công bằng thứ $i$ và $H_i$ là số tiền đặt cược vào ván đó. Người chơi buộc phải quyết định mức cược chỉ dựa trên thông tin đã biết tại thời điểm $t_i$ trước khi ván cược ngã ngũ, và tổng tiền lãi thu được là $\sum_i H_i\,\Delta W_i$. Vì kết quả $\Delta W_i$ độc lập với mọi thông tin đã biết tại $t_i$ (bao gồm cả $H_i$), tiền lãi kỳ vọng của mỗi ván đều bằng $\mathbb{E}[H_i\,\Delta W_i] = \mathbb{E}[H_i]\,\mathbb{E}[\Delta W_i] = 0$; nghĩa là không chiến lược đặt cược nào tạo ra kỳ vọng thắng dương từ một trò chơi công bằng. Ngược lại, một mức cược được phép nhìn trộm kết quả tương lai chắc chắn sẽ kiếm lời trung bình: tổng đầu mút phải chính là kiểu đặt cược nhìn trước như vậy, và quả thực kỳ vọng của nó bằng $t$ chứ không bằng số không.

<!--en:a3c0dd36-->
Định nghĩa chính thức ghi lại nguyên tắc không nhìn trước đó. Một hàm dưới dấu tích phân được gọi là *tiên đoán được* nếu giá trị của nó trên mỗi khoảng được ấn định trước khi rút số gia nhiễu trên khoảng ấy. Một **quá trình tiên đoán được đơn giản** $H$ nhận giá trị hằng trên từng khoảng chia, $H_s = H_i$ với $s \in (t_i, t_{i+1}]$, trong đó $H_i$ hoàn toàn xác định từ quỹ đạo tính tới thời điểm $t_i$ và thỏa mãn $\mathbb{E}[H_i^2] < \infty$. **Tích phân Itô** của nó là tổng tiền lãi qua các ván:

<!--en:a7902a57-->
Lập luận trò chơi công bằng ở trên cho thấy tích phân này có kỳ vọng bằng không: $\mathbb{E}\!\left[\int_0^t H\,dW\right] = 0$. Hơn nữa, phương sai của nó cũng tính được tường minh.

<!--en:f76364ea-->
**Mệnh đề (đẳng cự Itô).** *Với mọi quá trình tiên đoán được đơn giản $H$,*

<!--en:a4fff5f4-->
**Chứng minh.** Khai triển bình phương của tổng trong :eqref:`eq_mdl-sde-ito-integral`. Bước cần lưu tâm là xử lý các số hạng chéo. Mỗi số hạng chéo với $i < j$ chứa nhân tử $\Delta W_j$ vốn độc lập với mọi đại lượng đã biết tại thời điểm $t_j$, bao gồm cả tích $H_i\,\Delta W_i\,H_j$. Nhờ vậy kỳ vọng tách thành tích: $\mathbb{E}\!\left[H_i\,\Delta W_i\, H_j\, \Delta W_j\right] =
\mathbb{E}\!\left[H_i\,\Delta W_i\, H_j\right]\mathbb{E}[\Delta W_j] = 0$. Mỗi số hạng đường chéo cũng tách tương tự thành $\mathbb{E}\!\left[H_i^2\right]\mathbb{E}\!\left[(\Delta W_i)^2\right] =
\mathbb{E}\!\left[H_i^2\right]\Delta t_i$. Cộng dọc theo đường chéo cho ta $\sum_i \mathbb{E}[H_i^2]\,\Delta t_i = \int_0^t \mathbb{E}[H_s^2]\,ds$. $\blacksquare$

<!--en:7d4392d9-->
Đẳng cự Itô đồng thời là cây cầu mở rộng định nghĩa vượt ra khỏi các quá trình bậc thang để áp dụng cho những hàm liên tục như chính $H = W$. Đẳng cự nói rằng ánh xạ $H \mapsto \int H\,dW$ bảo toàn chuẩn $\|H\|^2 = \int_0^t \mathbb{E}[H_s^2]\,ds$. Do đó nếu một dãy quá trình tiên đoán được đơn giản hội tụ về $H$ theo chuẩn này thì dãy tích phân tương ứng cũng hội tụ trung bình bình phương, và giới hạn đó được dùng làm định nghĩa cho $\int_0^t H\,dW$. Tính chất kỳ vọng bằng không và đẳng cự Itô được bảo toàn qua giới hạn cho mọi quá trình tiên đoán được $H$ có chuẩn hữu hạn, đồng thời các tổng đầu mút trái của hàm liên tục thuộc lớp này hội tụ về đúng tích phân của nó. Ta không chứng minh chi tiết bước mở rộng này; bạn đọc có thể xem chương 3 của :citet:`Oksendal.2003`.

<!--en:9283919a-->
Tích phân mở đầu tiểu mục nay đã có giá trị xác định, bằng giới hạn của các tổng đầu mút trái:

<!--en:3cd55abe-->
Kết quả bằng đáp số của giải tích thông thường trừ đi $t/2$. Chính số hạng $-t/2$ kéo kỳ vọng về bằng không như trò chơi công bằng đòi hỏi, vì $\mathbb{E}[W_t^2] = t$. Ta cũng kiểm tra lại được ngay đẳng cự Itô trên công thức này: đẳng cự biến phương sai của tích phân nhiễu thành tích phân xác định thông thường của mômen bậc hai – tại $t = 1$ bằng $\int_0^1 \mathbb{E}[W_s^2]\,ds = \int_0^1 s\,ds = \tfrac12$ – khớp hoàn toàn với biểu thức dạng đóng vì $W_1^2$ là bình phương của biến chuẩn tắc có phương sai bằng $2$, nên $\textrm{Var}\big(\tfrac12(W_1^2 - 1)\big) = \tfrac14 \cdot 2 = \tfrac12$.

<!--en:a9432953-->
Chọn các điểm đánh giá khác sẽ sinh ra các phép tính tích phân khác. Lựa chọn điểm giữa – hoặc trung bình cộng của tổng trái và tổng phải – định nghĩa *tích phân Stratonovich* :cite:`Stratonovich.1966`. Tích phân này tuân theo quy tắc đạo hàm hàm hợp cổ điển như giá trị trung bình $\tfrac12 W_t^2$ ở trên gợi ý, đổi lại phải từ bỏ tính chất kỳ vọng bằng không vì hàm dưới dấu tích phân nhìn thấy một nửa số gia sắp tới. Cuốn sách này thống nhất dùng quy ước Itô vì hai lý do: kỳ vọng bằng không giúp việc tính giá trị trung bình cực kỳ thuận tiện, và bước mô phỏng số đơn giản nhất – tính các hệ số tại đầu mỗi bước thời gian – tự nhiên trùng với tổng Itô (bài tập :exref:`ex_mdl-sdes-ito-versus-stratonovich`).

<!--en:b9f07385-->
### Độ trôi, khuếch tán và nghiệm

<!--en:47ea1c17-->
Khi đã có tích phân Itô trong tay, khuôn mẫu quá trình thuận ở :eqref:`eq_mdl-sde-template` lập tức có nghĩa toán học chặt chẽ. Một **phương trình vi phân ngẫu nhiên** được viết dưới dạng

<!--en:5fbc76c3-->
trong đó dạng vi phân là cách viết tắt cho phương trình tích phân

<!--en:7c7c35dc-->
gồm một tích phân thông thường cộng với một tích phân Itô. Trên một bước thời gian ngắn khi đóng băng các hệ số tại đầu bước, ta có $\mathbb{E}[dX] = f\,dt$ và $\textrm{Var}(dX) = g^2\,dt$. Vì vậy **độ trôi** $f$ là vận tốc trung bình có điều kiện, còn hệ số **khuếch tán** $g$ ấn định tốc độ $g^2$ bơm phương sai vào hệ. Khi $g \equiv 0$, phương trình quay về ODE của :numref:`sec_mdl-odes-solvers`; khi $f \equiv 0$ và $g$ là hằng số, nó trở thành quá trình thuần nhiễu $X_t = X_0 + g\,W_t$ trên :numref:`fig_mdl-dyn-sde-paths`.

<!--en:c1903223-->
Thế nào là một nghiệm? Với ODE, nghiệm là một đường cong duy nhất. Còn với SDE, nghiệm là một đường cong ứng với từng quỹ đạo Brown cụ thể. Nếu $f$ và $g$ liên tục Lipschitz theo $x$ và tăng tối đa tuyến tính, $|f(x, t)| + |g(x, t)| \le C(1 + |x|)$, đồng thời $X_0$ độc lập với $W$ và thỏa mãn $\mathbb{E}[X_0^2] < \infty$, thì cặp điểm đầu cùng quỹ đạo Brown xác định duy nhất quỹ đạo nghiệm (:citet:`Oksendal.2003`, Định lý 5.2.1). Phép chứng minh là phiên bản ngẫu nhiên của phép lặp Picard trong :numref:`sec_mdl-ode-existence-uniqueness`, dùng đẳng cự Itô thay cho phép chặn tích phân tất định. Như vậy toàn bộ tính ngẫu nhiên đều nằm gọn trong $W$. Chạy phương trình nhiều lần từ cùng một điểm đầu với các mẫu nhiễu mới sẽ tạo ra đám mây quỹ đạo như trên :numref:`fig_mdl-dyn-sde-paths`, và đối tượng mà mô hình sinh quan tâm là phân phối xác suất của đám mây ấy tại mỗi thời điểm.

<!--en:2c0938be-->
Có một sự phân biệt sẽ đóng vai trò quyết định khi mô phỏng số. Nhiễu được gọi là **cộng tính** nếu biên độ của nó chỉ phụ thuộc vào thời gian, $g = g(t)$ – như trong khuôn mẫu :eqref:`eq_mdl-sde-template` cũng như mọi phương trình SDE của mô hình khuếch tán trong chương này, bao gồm cả ví dụ xuyên suốt của ta. Nhiễu được gọi là **nhân tính** nếu biên độ phụ thuộc vào trạng thái, $g = g(X, t)$ – chẳng hạn giá cổ phiếu có biên độ biến động tỷ lệ thuận với thị giá hiện tại. Khác biệt này thoạt nhìn chỉ mang tính hình thức, nhưng lại quyết định bậc chính xác mà quỹ đạo mô phỏng bám theo quỹ đạo thực (:numref:`sec_mdl-sde-strong-weak`).

<!--en:11c1a042-->
### Bổ đề Itô

<!--en:b9dfa6b4-->
Để tính toán giải tích trên SDE, ta cần quy tắc dây chuyền: nếu $X$ giải một SDE thì hàm hợp $\phi(X_t, t)$ sẽ giải phương trình nào? Quy tắc dây chuyền cổ điển dự đoán $d(W^2) = 2W\,dW$, mà ta đã biết công thức này sai vì $\int_0^t 2W\,dW = W_t^2 - t$ theo :eqref:`eq_mdl-sde-wdw`. Rõ ràng đã có một số hạng bị bỏ sót.

<!--en:ab8ee5bc-->
Chỉ một bước nhảy của bước đi ngẫu nhiên đã chỉ ra ngay số hạng bị thiếu đến từ đâu và có dạng gì đối với hàm tổng quát. Xét $\phi(x) = x^2$ cùng một bước nhảy $\pm\sqrt{\Delta t}$ xuất phát từ $x$, mỗi dấu có xác suất $\tfrac12$. Giá trị trung bình của $\phi$ ngay sau bước nhảy là

<!--en:3a685135-->
vì $\phi'' = 2$. Lượng tăng thêm xuất phát từ bình phương của bước nhảy – vốn luôn bằng đúng $\Delta t$ ở mỗi lần tung đồng xu – mà quy tắc dây chuyền thông thường đã vứt bỏ.

<!--en:7e430f27-->
Cụ thể, với $x = 0.7$ và $\Delta t = 0.25$, bước nhảy đáp xuống $0.2$ hoặc $1.2$, nơi $\phi$ nhận giá trị $0.04$ hoặc $1.44$. Trung bình cộng $0.74$ nằm cao hơn $\phi(0.7) = 0.49$ đúng một khoảng $0.25 = \Delta t$ (:numref:`fig_mdl-dyn-ito-jensen`). Một hàm lồi luôn được hưởng lợi từ nhiễu đối xứng, và vì bình phương số gia Brown có bậc $dt$, tốc độ tăng trung bình trên mỗi đơn vị thời gian là $\tfrac12\phi''$ không hề triệt tiêu khi qua giới hạn.

<!--en:f140fa45-->
![Số hạng hiệu chỉnh Itô nhìn như khoảng cách Jensen. Một bước nhảy đối xứng $\pm\sqrt{\Delta t}$ từ $x$ đẩy giá trị trung bình của hàm lồi $\phi$ lên cao hơn $\phi(x)$ một đoạn $\tfrac12\phi''(x)\,\Delta t$; ở đây $\phi=x^2$, $x=0.7$, $\Delta t=0.25$ và khoảng chênh bằng $0.25$.](../img/mdl-dyn-ito-jensen.svg)

<!--en:0330b8ed-->
Công thức tổng quát suy ra từ đúng phép tính đó. Giả sử $X$ giải phương trình $dX = f\,dt + g\,dW$ và $\phi(x, t)$ là hàm trơn. Khai triển số gia nhỏ của $\phi$ tới bậc hai – vì dừng ở bậc nhất nay không còn đủ nữa – cho ta

<!--en:02647c3f-->
Thay $dX = f\,dt + g\,dW$ và nhân khai triển $(dX)^2$ bằng bảng nhân ở :eqref:`eq_mdl-sde-ito-table`:

<!--en:e44c5aa2-->
Bình phương độ trôi và tích chéo đều triệt tiêu, duy nhất bình phương số hạng nhiễu sống sót ở bậc nhất. Gom các số hạng cùng loại lại ta thu được quy tắc dây chuyền của giải tích ngẫu nhiên. Lập luận trên mang tính gợi mở trực quan nên ta phát biểu kết quả chính thức thành định lý không chứng minh.

<!--en:7e9636b5-->
**Định lý (bổ đề Itô).** *Giả sử $X$ là nghiệm của $dX = f\,dt + g\,dW$ dưới các điều kiện của tiểu mục trước, và $\phi \in C^{1,2}$ khả vi liên tục một lần theo thời gian và hai lần theo trạng thái. Khi đó $Y_t = \phi(X_t, t)$ thỏa mãn*

<!--en:d515740c-->
Đây là công thức tác nghiệp chủ lực của toàn bộ lĩnh vực: quy tắc dây chuyền thông thường cộng thêm một nửa đạo hàm cấp hai nhân với tốc độ bơm phương sai. Số hạng mới xuất hiện $\tfrac12 g^2 \phi_{xx}\,dt$ được gọi là **hiệu chỉnh Itô**. Chứng minh chặt chẽ phải kiểm soát phần dư bậc cao của khai triển Taylor theo chuẩn trung bình bình phương (:citet:`Oksendal.2003`, chương 4), và đòi hỏi đủ đạo hàm cấp hai theo trạng thái: bổ đề không áp dụng nguyên dạng cho hàm có điểm gãy góc như $\phi(x) = |x|$.

<!--en:9f2202fa-->
**Ví dụ 1: $W^2$.** Chọn $X = W$ (tức $f = 0$, $g = 1$) và $\phi(x) = x^2$. Bổ đề cho ngay $d(W^2) = 2W\,dW + dt$, khôi phục đúng số hạng $dt$ mà quy tắc dây chuyền cổ điển đánh rơi. Viết sang dạng tích phân, đẳng thức trở thành $W_t^2 = \int_0^t 2W_s\,dW_s + t$, chính là :eqref:`eq_mdl-sde-wdw`. Chỉ một dòng áp dụng bổ đề đã thay thế toàn bộ phép tách tổng rút gọn lúc trước.

<!--en:4a7dcef9-->
Ta có thể quan sát trực tiếp số hạng hiệu chỉnh tích lũy dần theo thời gian. Trên mọi lưới chia, độ chênh giữa $W_t^2$ và tổng đầu mút trái xấp xỉ $\int_0^t 2W\,dW$ rút gọn nối tiếp thành $W_t^2 - \sum_{t_i < t} 2W_{t_i}\Delta W_i = \sum_{t_i < t} (\Delta W_i)^2$ – chính là biến thiên bậc hai tích lũy nên phải bám sát đường thẳng $t$. Ô mã dùng lại ngay quỹ đạo từng tính tổng trái và tổng phải trước đó.

<!--en:65e79715-->
Đường cong gắn nhãn ngây thơ là tích phân Itô $\int_0^t 2W\,dW$ mà quy tắc dây chuyền cổ điển nhầm tưởng là $W_t^2$. Đường này võng hẳn xuống dưới $W_t^2$, và chỉ cần cộng thêm $t$ là nó chồng khít trở lại lên trên. Suốt dọc quỹ đạo, khoảng chênh thường nằm trong phạm vi $0.1$ quanh $t$, bởi theo chứng minh của :eqref:`eq_mdl-sde-qv` độ lệch chuẩn tại thời điểm $t$ không vượt quá $\sqrt{2t\,\Delta t} \le 0.045$ trên lưới này. Tại $t = 1$, khoảng chênh trùng khít với tổng bình phương các số gia mà ô mã trước đã in ra.

<!--en:af10d78e-->
**Ví dụ 2: chuyển động Brown hình học.** Phương trình SDE $dX = \mu X\,dt + \nu X\,dW$ với $X_0 > 0$ mô hình hóa một đại lượng tăng trưởng với tốc độ trung bình $\mu$ kèm nhiễu tỷ lệ thuận với quy mô hiện tại. Đây là mô hình giá cổ phiếu của Samuelson :cite:`Samuelson.1965`, nền tảng cho công thức định giá quyền chọn của Black và Scholes :cite:`Black.Scholes.1973`. Nhiễu ở đây là nhiễu nhân tính. Hãy áp dụng bổ đề cho hàm $\phi(x) = \log x$ có $\phi' = 1/x$, $\phi'' = -1/x^2$ và $g^2 = \nu^2 x^2$. Vì hàm logarit chỉ trơn trên miền $x > 0$, tạm thời ta giả sử $X$ luôn giữ giá trị dương:

<!--en:91a7fa37-->
Biểu thức nghiệm thu được luôn dương với mọi thời điểm, và áp dụng ngược lại bổ đề Itô cho biểu thức đó như hàm của $W_t$ và $t$ xác nhận nó thực sự giải phương trình ban đầu, giúp gỡ bỏ giả thiết tạm thời. Số hạng $-\tfrac12\nu^2$ chính là hiệu chỉnh Itô khi $\phi'' < 0$: ngược với hàm lồi, hàm lõm chịu thiệt dưới tác động của nhiễu đối xứng. Vì thế nhiễu kéo tốc độ tăng trưởng điển hình $\mu - \tfrac12\nu^2$ xuống thấp hơn tốc độ tăng trưởng của kỳ vọng là $\mu$; bài tập :exref:`ex_mdl-sdes-geometric-brownian-motion-correction` chỉ rõ kỳ vọng và trung vị của $X_t$ trôi dạt xa nhau tới mức nào. Lát nữa ta sẽ dùng chính nghiệm dạng đóng này làm mốc chuẩn để đo sai số mô phỏng.

<!--en:02564ffd-->
Trong không gian nhiều chiều, cấu trúc công thức hoàn toàn tương tự và ta công nhận kết quả tổng quát :cite:`Oksendal.2003`. Với hệ $d\mathbf{X} = \mathbf{f}\,dt + \mathbf{G}\,d\mathbf{W}$ trên $\mathbf{X} \in \mathbb{R}^d$, ma trận khuếch tán $\mathbf{G}$ và chuyển động Brown $\mathbf{W}$ có các tọa độ là những chuyển động Brown vô hướng độc lập, bảng nhân vi phân có dạng $dW_i\, dW_j = \delta_{ij}\,dt$, và mọi hàm khả vi liên tục hai lần $\phi$ đều thỏa mãn

<!--en:c8cc6353-->
Số hạng hiệu chỉnh nhân mỗi đạo hàm riêng cấp hai với tốc độ hiệp phương sai $\mathbf{G}\mathbf{G}^\top$ của nhiễu. Các phương trình SDE của mô hình khuếch tán trong chương này tác động đẳng hướng lên mọi tọa độ với $\mathbf{G} = g(t)\,\mathbf{I}$; khi đó hiệu chỉnh Itô rút gọn thành $\tfrac12 g(t)^2 \sum_i \partial^2\phi/\partial x_i^2\; dt$, tức bội số của toán tử Laplace tác động lên $\phi$. Mục kế tiếp sẽ cần bổ đề Itô ở đúng dạng đẳng hướng này.

<!--en:11c515af-->
## Quá trình Ornstein–Uhlenbeck

<!--en:af719b6c-->
Ví dụ xuyên suốt từ đầu bài nay chính thức nhận tên gọi và lời giải tường minh của nó. Quá trình Ornstein–Uhlenbeck (OU) :cite:`Uhlenbeck.Ornstein.1930` là phương trình

<!--en:780b2058-->
tức phương trình ODE suy giảm $\dot{x} = -\theta x$ trong :numref:`sec_mdl-linear-odes-stability` được cộng thêm nhiễu có biên độ hằng $g$. Hai tác giả ban đầu viết phương trình này cho vận tốc của một hạt lơ lửng vừa liên tục bị các phân tử xung quanh va đập vừa bị ma sát hãm chậm lại. Lực trôi kéo mọi chuyến đi lệch quay trở về điểm không với tốc độ $\theta$, trong khi nhiễu không ngừng tạo ra những đợt lệch mới (:numref:`fig_mdl-dyn-ou-mean-reversion`). Hệ thức truy hồi ở phần mở đầu chính là quá trình này tại $\theta = 1$ và $g = \sqrt{2}$, mô phỏng trên lưới có bước $h = 0.01$ bằng cách đóng băng độ trôi trên từng bước: mỗi bước nhân trạng thái với $1 - \theta h = 0.99$ rồi cộng nhiễu có độ lệch chuẩn $g\sqrt{h} = \sqrt{0.02}$.

<!--en:d507611c-->
![Sự kéo về trung bình. Lực trôi $-\theta x$ (các mũi tên) kéo mọi đường đi về $0$ với tốc độ $\theta=1$ trong khi nhiễu biên độ $g=\sqrt2$ giữ cho hạt tiếp tục dao động; các quỹ đạo xuất phát từ ba vị trí khác nhau quên hẳn điểm đầu chỉ sau vài lần hằng số thời gian $1/\theta$ rồi dao động bên trong dải hai lần độ lệch chuẩn của phân phối giới hạn là $\pm2\sqrt{g^2/2\theta}=\pm2$ (gắn nhãn dừng). Bên phải: hàm mật độ dừng tương ứng.](../img/mdl-dyn-ou-mean-reversion.svg)

<!--en:84154bbb-->
### Hạt nhân chuyển tiếp

<!--en:78af57e3-->
Quá trình OU là một trong số rất ít SDE có phân phối xác định ở dạng đóng tại mọi thời điểm, và đó chính là lý do các mô hình khuếch tán lấy nó làm nền tảng. Phân phối của $X_t$ khi biết điểm xuất phát $X_0 = x_0$ – xem như hàm phụ thuộc điểm xuất phát – được gọi là *hạt nhân chuyển tiếp* (không liên quan gì tới các hạt nhân của phép tích chập). Đối với quá trình OU, hạt nhân chuyển tiếp là phân phối Gauss. Trong toàn bộ các kết quả của mục này, đây là kết quả được các chương sau của sách sử dụng nhiều nhất.

<!--en:64c36531-->
**Mệnh đề (hạt nhân chuyển tiếp OU).** *Đối với quá trình OU ở :eqref:`eq_mdl-sde-ou`,*

<!--en:93858840-->
**Chứng minh.** Thừa số tích phân $e^{\theta t}$ từng giải gọn phương trình suy giảm có tín hiệu đầu vào trong :numref:`subsec_mdl-ode-driven-linear` (qua công thức biến thiên hằng số), và nó vẫn phát huy tác dụng y hệt khi đầu vào là nhiễu ngẫu nhiên. Áp dụng bổ đề Itô ở :eqref:`eq_mdl-sde-ito-lemma` cho hàm $\phi(x, t) = e^{\theta t} x$ có $\phi_t = \theta e^{\theta t} x$, $\phi_x = e^{\theta t}$ và $\phi_{xx} = 0$ nên không phát sinh số hạng hiệu chỉnh:

<!--en:3eb10e7a-->
Số hạng độ trôi tự triệt tiêu; lấy tích phân từ $0$ đến $t$ rồi nhân hai vế với $e^{-\theta t}$ cho ta

<!--en:b8331baa-->
Tích phân còn lại có hàm dưới dấu tích phân hoàn toàn tất định, nên nó là giới hạn của các tổng có trọng số gồm những số gia Gauss độc lập, suy ra tuân theo phân phối Gauss có kỳ vọng bằng không (ta công nhận rằng giới hạn trung bình bình phương của dãy biến Gauss vẫn là biến Gauss). Đẳng cự Itô ở :eqref:`eq_mdl-sde-ito-isometry` cho ngay phương sai của nó:

<!--en:e089bc74-->
Nghiệm ở :eqref:`eq_mdl-sde-ou-solution` mang hình ảnh một bộ nhớ phai mờ dần theo thời gian. Điểm xuất phát suy giảm với tốc độ $\theta$, và một cú hích nhiễu xảy ra tại thời điểm $s$ chỉ còn sống sót với trọng số $e^{-\theta(t-s)}$: nhiễu mới đây còn giữ ảnh hưởng, nhiễu cũ kỹ dần bị lãng quên. Trong hệ thức truy hồi rời rạc, cú hích từ $k$ bước trước còn lại trọng số $0.99^k \approx e^{-0.01k}$. Mọi mục về sau – cũng như :numref:`sec_diffusion-gaussian-paths` trong phần chính văn – đều viết gọn hạt nhân này qua hai hệ số là hệ số co trung bình và độ lệch chuẩn:

<!--en:c67668ee-->
Dữ liệu gốc chỉ đi vào thông qua kỳ vọng $\alpha_t x_0$, còn nhiễu chỉ đi vào thông qua phương sai $\sigma_t^2$. Với ví dụ xuyên suốt ($\theta = 1$, $g = \sqrt{2}$, $\sigma_t^2 = 1 - e^{-2t}$) khởi hành từ $x_0 = 2$, hạt nhân lần lượt là $\mathcal{N}(1.213,\, 0.795^2)$ tại $t = 0.5$, $\mathcal{N}(0.736,\, 0.930^2)$ tại $t = 1$ và $\mathcal{N}(0.037,\, 1.000^2)$ tại $t = 4$. Nhờ hạt nhân luôn là phân phối Gauss tại mọi thời điểm và cho mọi điểm đầu, mọi đại lượng của trạng thái nhiễu khi biết điểm đầu đều có công thức dạng đóng – bao gồm cả gradient của logarit mật độ là $-(x-\alpha_t x_0)/\sigma_t^2$. Khâu sinh dữ liệu về sau sẽ xoay quanh chính gradient này.

<!--en:923c6380-->
Hệ thức truy hồi chỉ là phép rời rạc hóa của quá trình liên tục, nên đám mây điểm của nó sẽ bám rất sát hạt nhân lý thuyết nhưng không nhất thiết trùng khít tuyệt đối. Ta chạy vòng lặp đơn giản trên $10{,}000$ bản sao xuất phát từ $x_0 = 2$, lưu đám mây tại năm mốc thời gian rồi in trung bình mẫu và độ lệch chuẩn mẫu đặt cạnh $2\alpha_t$ cùng $\sigma_t$, kèm theo tỷ lệ điểm nằm lọt trong dải $2\alpha_t \pm 2\sigma_t$.

<!--en:dc3d66c6-->
Trung bình mẫu và độ lệch chuẩn mẫu đều khớp với hạt nhân lý thuyết trong phạm vi hai đến ba lần sai số chuẩn (khoảng $0.01$ cho kỳ vọng và $0.007$ cho độ lệch chuẩn trên $10{,}000$ mẫu). Khoảng $95\%$ đám mây nằm gọn trong dải ở mọi thời điểm, đúng tính chất của phân phối Gauss. Đám mây khởi đầu từ điểm đơn $2$ loang rộng rất nhanh rồi ngừng phình thêm. Ở cỡ mẫu này, sai lệch do rời rạc hóa nhỏ tới mức mắt thường chưa thể nhận ra.

<!--en:59f58997-->
### Phân phối dừng

<!--en:ca240089-->
Một quá trình thuận bắt buộc phải quên điểm xuất phát của nó, và biểu thức hạt nhân ở :eqref:`eq_mdl-sde-ou-kernel` xác nhận quá trình OU làm được điều đó. Khi $t \to \infty$, kỳ vọng $x_0 e^{-\theta t}$ tắt dần về không còn phương sai tiến tới $g^2/(2\theta)$, do đó

<!--en:e218d924-->
Đây chính là đích đến chung cho mọi dữ liệu mà :numref:`sec_mdl-why-randomness` từng đặt ra. Giới hạn này còn mang ý nghĩa sâu hơn một điểm dừng cuối: nếu quá trình khởi hành ngay từ phân phối ấy thì nó sẽ ở nguyên trong phân phối ấy mãi mãi; một phân phối có tính chất bất biến đó gọi là phân phối *dừng*. Để kiểm tra, giả sử $X_0 \sim \mathcal{N}(0, g^2/2\theta)$ độc lập với $W$. Theo :eqref:`eq_mdl-sde-ou-solution`, $X_t$ khi đó là tổng của $X_0 e^{-\theta t}$ với một biến Gauss độc lập có phương sai $\sigma_t^2$, nên cũng là biến Gauss có kỳ vọng bằng không và phương sai bằng

<!--en:abf917f1-->
Sự suy giảm của trạng thái đầu gọt bớt đúng bằng lượng phương sai mà nhiễu mới bơm thêm vào. Quá trình quên diễn ra trong bao lâu? Thang thời gian đặc trưng của nó là $1/\theta$, gọi là *thời gian hồi phục*, và chỉ sau vài lần khoảng thời gian này thì thừa số $e^{-\theta t}$ đã nhỏ không đáng kể. Trong ví dụ xuyên suốt của ta, $g^2/2\theta = 1$ và $1/\theta = 1$, nên phân phối dừng là $\mathcal{N}(0, 1)$, và tới $t = 4$ kỳ vọng đã tụt từ $2$ xuống chỉ còn $0.037$.

<!--en:05714b79-->
Hệ thức truy hồi rời rạc cũng có phân phối dừng riêng, nhưng hơi lệch đi đôi chút. Một bước cập nhật biến phương sai $v$ thành $(1 - \theta h)^2 v + g^2 h$. Xuất phát từ $v = 1$, một bước của ví dụ xuyên suốt cho $0.9801 + 0.02 = 1.0001$, nhỉnh hơn $1$ một chút, và điểm bất động của ánh xạ phương sai này là

<!--en:c7caefea-->
Như vậy công thức truy hồi dừng ở mức cao hơn nửa phần trăm so với phương sai chính xác bằng $1$. Một đám mây gồm $10{,}000$ điểm mẫu chưa đủ tinh để lộ rõ nửa phần trăm đó, nhưng cây bút chì tính tay thì thấy ngay. Đây là dấu hiệu đầu tiên của sai số rời rạc hóa, và :numref:`sec_mdl-sde-strong-weak` sẽ chỉ ra rằng độ lệch này co nhỏ tỷ lệ bậc nhất theo kích thước bước $h$.

<!--en:5aebc59f-->
### Chuẩn hóa bảo toàn phương sai

<!--en:fbcfb4d3-->
Phương sai dừng $g^2/2\theta$ là một tham số tự do, và các mô hình khuếch tán ấn định nó bằng $1$ thông qua cách chọn

<!--en:2b5e9e1b-->
Ví dụ xuyên suốt của ta đã chọn đúng quan hệ này. Nhờ vậy $\sigma_t^2 = 1 - \alpha_t^2$, nên chỉ một hệ số duy nhất đã mô tả trọn vẹn hạt nhân chuyển tiếp.

<!--en:d3cf7cdc-->
Từ đầu mục tới giờ điểm xuất phát mới là một con số cố định $x_0$. Bây giờ hãy cho điểm đầu là một biến ngẫu nhiên $X_0$ rút từ phân phối dữ liệu. Xét theo phân phối, nghiệm ở :eqref:`eq_mdl-sde-ou-solution` viết thành $X_t = \alpha_t X_0 + \sqrt{1 - \alpha_t^2}\,\epsilon$ với biến Gauss chuẩn tắc $\epsilon$ độc lập với $X_0$. Phân phối của $X_t$ – tức hạt nhân chuyển tiếp lấy trung bình trên phân phối dữ liệu – được gọi là *phân phối biên* tại thời điểm $t$. Đa số bài báo chuyên ngành ký hiệu hệ số này bằng một chữ cái hơi khác theo quy ước của mô hình xác suất khuếch tán khử nhiễu (DDPM) của :citet:`ho2020denoising` – mô hình khuếch tán thời gian rời rạc trong :numref:`sec_diffusion-gaussian-paths` – nơi người ta viết $\bar{\alpha}_t$ cho đại lượng $\alpha_t^2 = e^{-2\theta t}$ của ta. Phần chính văn của sách dùng quy ước đó và tại đây ta cũng thống nhất theo:

<!--en:298e5a08-->
Phân phối biên là tổ hợp có trọng số giữa dữ liệu sạch và nhiễu mới, với hai trọng số có tổng bình phương bằng một. Giả sử dữ liệu có kỳ vọng bằng không và phương sai đơn vị. Lấy phương sai trên tổng hai thành phần độc lập cho ta

<!--en:5752e78a-->
Đó chính là ý nghĩa của tên gọi **bảo toàn phương sai** (VP). Đối với dữ liệu có phương sai đơn vị, phương sai biên luôn bằng đúng $1$ tại mọi thời điểm chứ không riêng gì ở giới hạn vô cùng. Quá trình chuyển dần ngân sách phương sai từ dữ liệu sang nhiễu – tỷ lệ $\bar{\alpha}_t$ vẫn do dữ liệu nắm giữ và phần $1 - \bar{\alpha}_t$ đã bị thay thế bằng nhiễu – mà không hề làm đổi tổng phương sai. Cần nhớ tên gọi này chỉ hoàn toàn chuẩn xác khi dữ liệu đầu vào có phương sai đơn vị: nếu dữ liệu có phương sai $s^2$, phương sai biên sẽ trôi dần từ $s^2$ về $1$ (bài tập :exref:`ex_mdl-sdes-variance-preservation-exactly`), nên thang đo của dữ liệu có ảnh hưởng thực sự. Ảnh chuẩn hóa về đoạn $[-1, 1]$ như trong :numref:`sec_diffusion-denoising` thường có phương sai nhỏ hơn một, trong khi các mô hình khuếch tán tiềm ẩn luôn co giãn không gian tiềm ẩn về xấp xỉ phương sai đơn vị :cite:`Rombach.Blattmann.Lorenz.ea.2022`.

<!--en:ee8a9630-->
Phương sai được giữ nguyên, nhưng hình dáng của phân phối thì biến đổi hoàn toàn. Hãy lấy dữ liệu nhận hai giá trị $\pm 1$ với xác suất đều $\tfrac12$, tức kết quả tung đồng xu. Mômen bậc bốn ban đầu của nó bằng $1$ – so với mức $3$ của phân phối Gauss chuẩn tắc – và dọc theo quá trình thuận đại lượng này tăng dần theo quy luật $\mathbb{E}[X_t^4] = 3 - 2\bar{\alpha}_t^2$, đạt $2.264$ tại $t = 0.25$ và $2.963$ tại $t = 1$ trên ví dụ xuyên suốt (xem cùng bài tập trên). Phân phối hai vạch của đồng xu uốn dần thành đường cong hình chuông trong khi phương sai không nhúc nhích.

<!--en:88cc19c8-->
Các mô hình khuếch tán thực tế thường cho tốc độ biến thiên theo thời gian. Phương trình **VP-SDE** của mô hình khuếch tán dựa trên hàm điểm :cite:`song2021score`,

<!--en:f9c3b012-->
chính là quá trình OU có tốc độ phụ thuộc thời gian $\theta(t) = \beta(t)/2$ và biên độ nhiễu $g(t)^2 = \beta(t)$; ví dụ xuyên suốt tương ứng với lịch hằng $\beta = 2$. Phương trình luôn duy trì tỷ lệ $g^2 = 2\theta$ tại mọi thời điểm nên phương sai giữ nguyên ở mức $1$ dọc suốt toàn bộ lịch nhiễu, và phân phối biên của nó vẫn có dạng :eqref:`eq_mdl-sde-vp-marginal` với $\bar{\alpha}_t = e^{-\int_0^t \beta(s)\,ds}$ (bài tập :exref:`ex_mdl-sdes-exact-vp-discretization` chứng minh các bước chuyển của nó là phân phối Gauss chính xác). Đây chính là quỹ đạo bảo toàn phương sai của :numref:`sec_diffusion-gaussian-paths`, tức quá trình thuận mà mô hình khuếch tán học cách đảo ngược.

<!--en:3bce61f4-->
## Mô phỏng

<!--en:46dcb863-->
### Lược đồ Euler–Maruyama

<!--en:6a836bb8-->
Phần lớn phương trình SDE không có nghiệm dạng đóng nên ta cần mô phỏng chúng bằng số. Hệ thức truy hồi quen thuộc đã chỉ sẵn cách làm. Để mô phỏng :eqref:`eq_mdl-sde-general` trên lưới $t_n = n\,\Delta t$, ta đóng băng các hệ số trên từng bước giống như Euler tiến làm cho ODE (:numref:`sec_mdl-euler-runge-kutta`), rồi cộng thêm cú hích Gauss có biên độ do công thức số gia ở :eqref:`eq_mdl-sde-increment` quy định. Quy tắc cập nhật **Euler–Maruyama** :cite:`Maruyama.1955` có dạng

<!--en:e1ff17da-->
trong đó $\hat{X}_n$ xấp xỉ $X_{t_n}$ và $\hat X_0 = X_0$. Cú hích co giãn theo $\sqrt{\Delta t}$ vì mọi số mũ khác đều làm nhiễu tiêu biến hoặc bùng nổ ở giới hạn (:numref:`sec_mdl-wiener-process`), và khi $g = 0$ lược đồ thu gọn về Euler tiến.

<!--en:241ee22c-->
Đối với quá trình OU, bước cập nhật được viết thành

<!--en:c065d864-->
trong đó biểu thức thứ hai chính là ví dụ xuyên suốt tại $\Delta t = h = 0.01$ – hệ thức truy hồi mà ta đã chạy từ đầu bài.

<!--en:b8a9f24c-->
Riêng với quá trình này, lẽ ra ta có thể mô phỏng tốt hơn nữa. Khi $g^2 = 2\theta$, hạt nhân ở :eqref:`eq_mdl-sde-ou-kernel` trên một bước lưới là $\mathcal{N}(e^{-\theta\Delta t}x, 1 - e^{-2\theta\Delta t})$, và rút mẫu trực tiếp từ nó chính là bước thuận của DDPM (:numref:`sec_diffusion-gaussian-paths`), $x_k = \sqrt{1 - \beta_k}\, x_{k-1} + \sqrt{\beta_k}\,\epsilon_k$ với $\beta_k = 1 - e^{-2\theta\Delta t}$. Như vậy bước chuyển của DDPM chính xác tuyệt đối ở mọi kích thước bước, còn Euler–Maruyama là xấp xỉ bậc nhất của nó. Tại $\theta = 1$ và $\Delta t = 0.01$, bước chính xác nhân trạng thái với $e^{-0.01} = 0.99005$ và cộng nhiễu có phương sai $\beta_k = 1 - e^{-0.02} = 0.0198$, thay vì $0.99$ và $0.02$. Cần tránh nhầm lẫn hai ký hiệu beta này: hệ số rời rạc $\beta_k$ là phần tỷ lệ phương sai được một bước thay mới bằng nhiễu, xấp xỉ bằng $\beta(t)\,\Delta t$ tính theo tốc độ liên tục $\beta(t)$ trong :eqref:`eq_mdl-sde-vp-sde` – ở đây là $0.0198$ so với $2 \cdot 0.01$. Tuy nhiên chỉ phương trình tuyến tính mới cho bước chuyển chính xác như thế (bài tập :exref:`ex_mdl-sdes-exact-vp-discretization`); với độ trôi phi tuyến tổng quát không tồn tại phân phối chuyển dạng đóng, nên lược đồ xấp xỉ là công cụ duy nhất ta có.

<!--en:c19c3a1c-->
Hàm phụ trợ dưới đây lập trình :eqref:`eq_mdl-sde-em` đồng thời cho cả một batch các quỹ đạo. Hàm nhận mảng số gia $\Delta W$ làm đối số tường minh để hai lượt mô phỏng ở độ phân giải khác nhau có thể chạy trên cùng một mẫu nhiễu. Ta cần tính năng này ngay lập tức: khi bật nhiễu ngẫu nhiên lên, bản thân khái niệm "sai số" cần được định nghĩa lại, và có tới hai định nghĩa khác nhau.

<!--en:bb80f981-->
### Hội tụ mạnh và hội tụ yếu

<!--en:9cd8bc55-->
Quỹ đạo mô phỏng là ngẫu nhiên mà quỹ đạo thực cũng ngẫu nhiên. Hai định nghĩa sai số khác nhau ở đối tượng được đem ra so sánh: từng đường đi hay phân phối xác suất – đúng hai kiểu phát biểu mà thí nghiệm đường bao lúc trước đã phân biệt.

<!--en:64820ec8-->
Gọi $N = T/\Delta t$ là tổng số bước để $\hat{X}_N$ xấp xỉ $X_T$, và dùng chung một quỹ đạo số gia Brown để điều khiển cả lược đồ số lẫn nghiệm chính xác. **Sai số mạnh** $\mathbb{E}\,|\hat{X}_N - X_T|$ đo khả năng bám sát từng quỹ đạo: liệu đường đi mô phỏng có đi theo sát đường đi thực ứng với đúng mẫu nhiễu đó hay không? Ngược lại, **sai số yếu** $|\mathbb{E}\,\varphi(\hat{X}_N) - \mathbb{E}\,\varphi(X_T)|$ xét trên các hàm thử trơn $\varphi$ chỉ đo xem phân phối xác suất tại thời điểm cuối $T$ có khớp hay không. Một mô hình sinh chỉ cần độ chính xác yếu vì nó chỉ sử dụng tập mẫu ở thời điểm cuối cùng. Độ chính xác mạnh trở nên thiết yếu khi cần ghép cặp các quỹ đạo qua nhiều độ phân giải lưới, chẳng hạn trong phương pháp Monte Carlo đa mức – kỹ thuật tính phần lớn ước lượng bằng nhiều quỹ đạo thô rẻ tiền rồi tinh chỉnh lại bằng vài cặp quỹ đạo mịn đắt tiền (bài tập :exref:`ex_mdl-sdes-multilevel-monte-carlo`). :numref:`fig_mdl-dyn-strong-weak` đặt hai khái niệm này cạnh nhau.

<!--en:5afb5655-->
![Hội tụ mạnh so với hội tụ yếu của Euler–Maruyama trên ví dụ xuyên suốt xuất phát từ $X_0=2$ trên đoạn $[0,1]$. Trái: một quỹ đạo lưới thô ($16$ bước, màu cam) đặt cạnh quỹ đạo tham chiếu lưới mịn ($4096$ bước, màu lam) chạy trên cùng các số gia Brown; dải nhỏ bên dưới phóng đại độ lệch giữa hai đường tại các mốc lưới thô – đại lượng mà sai số mạnh đo lường. Phải: biểu đồ tần suất tại thời điểm cuối của $20{,}000$ quỹ đạo ở hai kích thước bước gần như trùng nhau và khớp với phân phối chính xác (nét đen), dù ở $16$ bước phương sai hơi dư khoảng $4\%$.](../img/mdl-dyn-strong-weak.svg)

<!--en:af6c929a-->
Một lược đồ được gọi là có bậc mạnh $p$ nếu sai số mạnh bị chặn trên bởi $C\,\Delta t^{p}$, và định nghĩa bậc yếu $p$ hoàn toàn tương tự. Hai bậc hội tụ của Euler–Maruyama là kết quả kinh điển.

<!--en:4e84df19-->
**Định lý (bậc hội tụ của Euler–Maruyama; phát biểu không chứng minh).** *Giả sử $f$, $g$ và $\varphi$ đều trơn, thỏa mãn các điều kiện tăng trưởng cùng điều kiện mômen của $X_0$ được :citet:`Kloeden.Platen.1992` quy định chi tiết.*

<!--en:29dc6d4b-->
1. *Euler–Maruyama có bậc mạnh bằng $\tfrac12$: $\mathbb{E}\,|\hat{X}_N - X_T| \le C\,\Delta t^{1/2}$.*

<!--en:96f1c7f2-->
2. *Nếu nhiễu là cộng tính, $g = g(t)$, bậc mạnh tăng lên bằng $1$: $\mathbb{E}\,|\hat{X}_N - X_T| \le C\,\Delta t$.*

<!--en:d6c24f09-->
3. *Bậc yếu luôn bằng $1$ cho cả nhiễu cộng tính lẫn nhiễu nhân tính: $|\mathbb{E}\,\varphi(\hat{X}_N) - \mathbb{E}\,\varphi(X_T)| \le C\,\Delta t$.*

<!--en:ad330462-->
Đếm bậc sai số trên từng bước đơn lẻ sẽ giải thích rõ nguồn gốc các số mũ trên. Tất nhiên đó chưa phải chứng minh hoàn chỉnh vì phép đếm cộng thẳng sai số các bước như thể sai số nằm yên tại nơi phát sinh, trong khi chứng minh chặt chẽ còn phải kiểm soát cách hệ động lực ở các bước sau khuếch đại sai số cũ đi tiếp.

<!--en:a5f62fe5-->
Euler–Maruyama đóng băng hệ số $g$ suốt cả bước nhảy, trong khi thực tế $g$ dịch chuyển theo quỹ đạo. Tại thời điểm $s$ nằm bên trong bước nhảy, quỹ đạo đã xê dịch một lượng cỡ $g\,(W_s - W_{t_n})$, nên hệ số khuếch tán tại đó xấp xỉ $g + g\,\partial_x g\,(W_s - W_{t_n})$. Số hạng lớn nhất bị lược đồ bỏ sót là tích phân của phần số hạng thứ hai theo $dW$ – chính là :eqref:`eq_mdl-sde-wdw` áp dụng cho chuyển động Brown dịch gốc $W_s - W_{t_n}$ khởi đầu mới từ $t_n$:

<!--en:d3e1ae72-->
Lược đồ Milstein bù chính số hạng này trở lại công thức cập nhật :cite:`Milstein.1975`. Nhân tử ngẫu nhiên trong đó chính là quy tắc bình phương số gia khi nhìn riêng từng bước một: $(\Delta W)^2 = \Delta t$ chỉ đúng khi lấy tổng qua nhiều bước, còn ở từng bước lẻ nó lệch đi một đại lượng có kỳ vọng bằng không và độ lớn cỡ $\Delta t$. Qua $N = T/\Delta t$ bước, các sai số không tương quan kiểu này cộng dồn như một bước đi ngẫu nhiên tạo ra độ lệch tổng cỡ $\sqrt{N}\,\Delta t = \sqrt{T\,\Delta t}$ – tức bậc hội tụ $\tfrac12$.

<!--en:f2f660d0-->
Khi nhiễu là cộng tính, $\partial_x g = 0$ làm số hạng trên biến mất hoàn toàn. Các số hạng ngẫu nhiên bị bỏ sót tiếp theo chỉ có cỡ $\Delta t^{3/2}$ mỗi bước nên cộng dồn thành $\sqrt{N}\,\Delta t^{3/2} = O(\Delta t)$, ngang bậc với tổng phần dư tất định $N\,\Delta t^2 = O(\Delta t)$, nâng bậc mạnh lên $1$. Còn đối với sai số yếu thì chỉ có kỳ vọng mới đóng vai trò quyết định: mọi số hạng ngẫu nhiên bị bỏ sót đều có kỳ vọng bằng không, độ chệch kỳ vọng của mỗi bước có cỡ $\Delta t^2$, nên cộng qua $N$ bước luôn cho sai số yếu cỡ $O(\Delta t)$ bất kể bản chất của nhiễu.

<!--en:9d6d27ac-->
Chúng ta đo thực nghiệm cả hai bậc hội tụ mạnh trên cùng một mẫu nhiễu. Chuyển động Brown hình học ($\mu = \nu = 1$, $X_0 = 1.5$) được đem so với nghiệm chính xác ở :eqref:`eq_mdl-sde-gbm`, còn ví dụ OU xuyên suốt từ $X_0 = 2$ được so với quỹ đạo tham chiếu trên lưới mịn $4096$ bước (bởi bản thân tích phân nhiễu trong nghiệm giải tích ở :eqref:`eq_mdl-sde-ou-solution` cũng phải tính xấp xỉ trên lưới). Mỗi số gia trên lưới thô được tạo bằng cách cộng gộp các số gia liên tiếp trên lưới mịn để mọi độ phân giải đều nhìn thấy đúng cùng một quỹ đạo Brown.

<!--en:49423cff-->
Hai hệ số góc đo được nằm sát $1$ đối với quá trình OU nhiễu cộng tính và nằm sát $\tfrac12$ đối với chuyển động Brown hình học nhiễu nhân tính – khớp đúng hai bậc mạnh trong định lý. Hai đường cong nằm ở độ cao khác nhau vì hai quá trình có thang độ lớn khác nhau; điều có ý nghĩa so sánh là tốc độ dốc xuống của chúng: mỗi lần chia đôi bước thời gian giúp giảm một nửa sai số của quá trình OU, nhưng chỉ chia sai số của chuyển động Brown hình học cho khoảng $\sqrt{2}$.

<!--en:15edc738-->
Để đo bậc hội tụ yếu, ta thậm chí không cần lấy mẫu Monte Carlo. Euler–Maruyama áp dụng trên quá trình OU là hệ thức truy hồi Gauss tuyến tính: nếu $\hat{X}_n$ là biến Gauss thì $\hat{X}_{n+1}$ cũng là biến Gauss. Nhờ vậy phân phối biên mô phỏng là phân phối Gauss chính xác ở mọi bước, với kỳ vọng và phương sai thỏa mãn

<!--en:1c30aaeb-->
Kỳ vọng nhân với $1 - \theta\Delta t$ sau mỗi bước trong khi nghiệm chính xác nhân với $e^{-\theta\Delta t}$ ($0.900$ so với $0.905$ tại $\Delta t = 0.1$). Hệ thức truy hồi phương sai thu gọn thành tổng cấp số nhân $v_n = g^2\Delta t\,(1 - a^{2n})/(1 - a^2)$ với $a = 1 - \theta\Delta t$ và $v_0 = 0$, có giới hạn đúng bằng điểm bất động $v_\infty$ tìm được trước đó. Tính các biểu thức dạng đóng này tại $T = 1$ từ $X_0 = 2$ qua sáu mức số bước cho ta sai số chính xác của phân phối mô phỏng mà không bị nhiễu lấy mẫu làm nhòe hệ số góc.

<!--en:bb422d4f-->
Ở $10$ bước, phân phối mô phỏng có kỳ vọng $0.697$ và phương sai $0.925$ so với giá trị thực $0.736$ và $0.865$ (ứng với hạt nhân $\mathcal{N}(0.736,\, 0.930^2)$ ở trên); tới $320$ bước, hai con số này đạt $0.735$ và $0.866$. Cả hai hệ số góc khớp được đều bằng $1.01$: giảm một nửa bước thời gian làm giảm một nửa sai số của phân phối mô phỏng, xác nhận hội tụ yếu bậc $1$.

<!--en:cf934efd-->
Phép tính tương tự cho chuyển động Brown hình học cũng cho bậc yếu bằng $1$; như vậy nhiễu nhân tính làm mất nửa bậc hội tụ trên từng đường đi nhưng không làm mất chút nào trên phân phối xác suất. Đáng chú ý là một lược đồ trông có vẻ chính xác hơn đôi khi lại hội tụ sang phương trình khác hẳn: phương pháp Heun – do lấy trung bình hệ số khuếch tán ở hai đầu bước nhảy – sẽ hội tụ về nghiệm Stratonovich thay vì nghiệm Itô (bài tập :exref:`ex_mdl-sdes-ito-versus-stratonovich`).

<!--en:78628b03-->
Mô phỏng số giúp sinh các mẫu của quá trình thuận, còn hạt nhân chuyển tiếp cho biết phân phối từ một điểm xuất phát đơn lẻ. Nhưng bài toán sinh dữ liệu đòi hỏi nhiều hơn thế. Tập dữ liệu thực không phải một điểm đơn lẻ: phân phối biên $p_t$ của dữ liệu nhiễu là trung bình của hạt nhân trên toàn bộ các điểm xuất phát, nên với dữ liệu thực vốn chỉ biết qua mẫu thì nó không có công thức dạng đóng. Thế nhưng để chạy ngược quá trình từ nhiễu về dữ liệu, ta lại bắt buộc phải có gradient của $\log p_t$ – đại lượng mà ta mới chỉ viết được khi cố định một điểm đầu – và tới thời điểm này ta thậm chí còn chưa biết phương trình vi phân nào chi phối sự tiến hóa của bản thân $p_t$.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:3b0da499-->
Quá trình thuận phải quên đi trạng thái xuất phát – điều mà không dòng tất định nào làm được – nên phải có nhiễu dẫn dắt. Nhiễu còn tồn tại qua giới hạn bước thời gian nhỏ có bậc độ lớn $\sqrt{\Delta t}$, và tổng bình phương các số gia của nó bằng đúng thời gian trôi qua, $(dW)^2 = dt$. Vì thế, tích phân theo $dW$ phụ thuộc vào điểm lấy giá trị hàm dưới dấu tích phân; cách chọn đầu mút trái của Itô giúp tích phân có kỳ vọng bằng không và thỏa mãn đẳng cự $\mathbb{E}[(\int H\,dW)^2] = \int \mathbb{E}[H^2]\,ds$. Cũng vì lý do đó, quy tắc dây chuyền xuất hiện thêm số hạng hiệu chỉnh $\tfrac12 g^2 \phi_{xx}\,dt$. Nhờ các công cụ này, ta giải được quá trình Ornstein–Uhlenbeck $dX = -\theta X\,dt + g\,dW$: khi biết điểm đầu $x_0$, trạng thái tại mọi thời điểm đều tuân theo phân phối Gauss với kỳ vọng $x_0 e^{-\theta t}$ và phương sai $\tfrac{g^2}{2\theta}(1 - e^{-2\theta t})$; khi chọn $g^2 = 2\theta$, đây chính là quá trình thuận bảo toàn phương sai của mô hình khuếch tán. Những phương trình không có nghiệm dạng đóng được mô phỏng bằng lược đồ Euler–Maruyama, tức bước Euler cộng thêm cú hích cỡ $\sqrt{\Delta t}$, bám theo quỹ đạo với bậc hội tụ $1$ cho nhiễu cộng tính, bậc $\tfrac12$ cho nhiễu nhân tính, và tái tạo phân phối với bậc $1$ trong cả hai trường hợp.

<!--en:2294243a-->
## Bài tập

<!--en:92f8c4cc-->
1. **Biến thiên toàn phần vô hạn.** Biến thiên toàn phần của quỹ đạo $x$ trên phép phân hoạch $0 = t_0 < t_1 < \cdots < t_n = t$ là $V_n = \sum_i |x(t_{i+1}) - x(t_i)|$. Tích phân theo từng quỹ đạo $\int H\,dx$, được định nghĩa là giới hạn của tổng $\sum_i H(s_i)\,\Delta x_i$ với các điểm lấy giá trị tùy ý $s_i \in [t_i, t_{i+1}]$, tồn tại với mọi hàm liên tục $H$ khi $V_n$ bị chặn lúc kích thước lưới tiến về không.
    1. Đặt $x = W$ và xét phân hoạch đều với $\Delta t_i = t/n$. Hãy tính $\mathbb{E}[V_n]$ và $\textrm{Var}(V_n)$, sử dụng $\mathbb{E}|\xi| = \sqrt{2/\pi}$ cho $\xi \sim \mathcal{N}(0, 1)$, rồi suy ra $V_n \to \infty$ theo xác suất khi $n \to \infty$.
    1. Giả sử $x$ liên tục và thỏa mãn $V_n \le V$ với mọi phân hoạch. Hãy chứng minh $\max_i |\Delta x_i| \to 0$ khi kích thước lưới co về không, từ đó suy ra $\sum_i (\Delta x_i)^2 \le \max_i |\Delta x_i| \cdot V \to 0$: quỹ đạo như vậy có biến thiên bậc hai bằng không. Vì sao :eqref:`eq_mdl-sde-qv` từ đó cung cấp một chứng minh thứ hai rằng quỹ đạo Brown có biến thiên toàn phần không bị chặn?
    1. Giả sử $x$ liên tục và có biến thiên toàn phần bị chặn. Hãy chứng minh tổng đầu mút trái $\sum_i x(t_i)\,\Delta x_i$ và tổng đầu mút phải $\sum_i x(t_{i+1})\,\Delta x_i$ đều hội tụ về $\tfrac12\left(x(t)^2 - x(0)^2\right)$. Hãy so sánh với hai giới hạn khi $x = W$ trong :numref:`sec_mdl-ito-integral`. Bước nào trong lập luận của bạn không còn đúng đối với quỹ đạo Brown?
   :exlabel:`ex_mdl-sdes-infinite-total-variation`

<!--en:009f2a64-->
1. [code] **Tính co giãn Brown và thời điểm thoát.**
    1. Với $c > 0$, đặt $\tilde{W}_t = W_{ct}/\sqrt{c}$. Hãy kiểm tra các tính chất 1–4 trong :numref:`sec_mdl-wiener-process` và kết luận rằng $\tilde{W}$ là một chuyển động Brown. Phép biến đổi này làm chính xác hóa tính chất nào của bước ngẫu nhiên $\pm\sqrt{\Delta t}$?
    1. Gọi $\tau_a$ là thời điểm đầu tiên $|W_t|$ chạm ngưỡng $a > 0$. Hãy dùng ý (a) để chứng minh $\tau_a$ có cùng phân phối với $a^2 \tau_1$, từ đó suy ra $\mathbb{E}[\tau_a] = a^2\, \mathbb{E}[\tau_1]$.
    1. Công nhận $\mathbb{E}[\tau_1] = 1$ (suy ra từ $\mathbb{E}[W_{\tau}^2] = \mathbb{E}[\tau]$, hệ quả của :eqref:`eq_mdl-sde-wdw` và tính chất kỳ vọng bằng không của tích phân Itô tính đến một thời điểm dừng), hãy mô phỏng $4{,}000$ quỹ đạo với các bước Gauss có phương sai $\Delta t = 10^{-3}$ và ước lượng $\mathbb{E}[\tau_a]$ tại $a = 0.5, 1, 2$ kèm sai số chuẩn Monte Carlo. Các ước lượng thường cao hơn $a^2$ một chút, rõ nhất khi $a$ nhỏ. Hãy giải thích dấu của độ chệch này dựa vào cách bước ngẫu nhiên rời rạc vượt qua ngưỡng, và nêu quy luật tỷ lệ của nó theo $a$ và $\Delta t$.
    1. Trong thí nghiệm của bài học, có hơn một nửa số quỹ đạo một chút nằm trọn bên trong miền $\pm 2\sqrt{t}$ tại cả $500$ mốc lưới thời gian. Hãy dùng ý (a) để chứng minh tỷ lệ này chỉ phụ thuộc vào số mốc lưới $n$ chứ không phụ thuộc vào độ dài khoảng thời gian. Hãy đo tỷ lệ đó với $n = 50$, $500$ và $5000$. Mỗi khi $n$ tăng gấp mười lần thì tỷ lệ này giảm đi bao nhiêu lần, và điều đó cho biết gì về giới hạn khi $n \to \infty$?
   :exlabel:`ex_mdl-sdes-brownian-scaling-exit-times`

<!--en:4753adec-->
1. **Chuyển động Brown hình học và số hạng hiệu chỉnh $-\nu^2/2$.** Xét phương trình $dX = \mu X\,dt + \nu X\,dW$ với $X_0 > 0$ cùng nghiệm của nó cho bởi :eqref:`eq_mdl-sde-gbm`.
    1. Sử dụng $\mathbb{E}\big[e^{\lambda Z}\big] = e^{\lambda^2 v/2}$ với $Z \sim \mathcal{N}(0, v)$, hãy chứng minh $\mathbb{E}[X_t] = X_0 e^{\mu t}$ và $\mathbb{E}[X_t^2] = X_0^2 e^{(2\mu + \nu^2) t}$. Hãy tìm trung vị của $X_t$.
    1. Chọn $\mu = 0.1$ và $\nu = 0.6$. Điều gì xảy ra với kỳ vọng, trung vị và một quỹ đạo điển hình khi $t \to \infty$? Làm sao ba khẳng định này có thể cùng đúng một lúc?
    1. Với $\mu > 0$ cố định, tại những giá trị nào của $\nu$ thì trung vị ngừng tăng? Hãy kiểm tra điều kiện đó với bộ tham số ở ý (b) trên $100$ quỹ đạo mô phỏng bằng `euler_maruyama` tới $t = 20$ với $\Delta t = 10^{-2}$: tỷ lệ quỹ đạo kết thúc dưới mức $X_0$ là bao nhiêu, và nghiệm chính xác :eqref:`eq_mdl-sde-gbm` dự đoán tỷ lệ này bằng bao nhiêu?

   *Phỏng theo Simo Särkkä và Arno Solin,
   [Applied Stochastic Differential Equations](https://users.aalto.fi/~asolin/sde-book/sde-book.pdf),
   Bài tập 4.3.*
   :exlabel:`ex_mdl-sdes-geometric-brownian-motion-correction`

<!--en:2d0da9b6-->
1. [code] **Bậc hội tụ mạnh và hiệu chỉnh Milstein.** Như đã giải thích trong :numref:`sec_mdl-sde-strong-weak`, lược đồ Euler–Maruyama bỏ qua số hạng Milstein $\tfrac12 g\,\partial_x g\left((\Delta W)^2 - \Delta t\right)$, nên bậc hội tụ mạnh của nó chỉ đạt $\tfrac12$ trừ khi số hạng đó triệt tiêu.
    1. Theo :eqref:`eq_mdl-sde-gbm`, biến $Y = \log X$ thỏa mãn một SDE có nhiễu cộng tính. Hãy áp dụng `euler_maruyama` cho SDE đó với các số gia `dW_f` và các kích thước bước trong thí nghiệm bậc hội tụ mạnh, lấy hàm mũ tại điểm cuối và đo sai số mạnh so với `gbm_exact`. Hãy giải thích kết quả thu được.
    1. Hãy dùng bổ đề Itô để chứng minh rằng với $dX = f(X)\,dt + g(X)\,dW$ có $g > 0$, phép đổi biến $Y = \psi(X)$ thỏa mãn $\psi' = 1/g$ đưa phương trình về nhiễu cộng tính đơn vị, và hãy tìm hệ số trôi của nó.
    1. Lược đồ Milstein :cite:`Milstein.1975` cộng thêm số hạng trên vào bước Euler–Maruyama:

       $$\hat X_{n+1} = \hat X_n + f\,\Delta t + g\,\Delta W_n + \tfrac12\, g\,\partial_x g\left((\Delta W_n)^2 - \Delta t\right),$$

       trong đó $f$, $g$ và $\partial_x g$ được tính tại $(\hat X_n, t_n)$. Hãy lập trình lược đồ này cho chuyển động Brown hình học trong thí nghiệm bậc hội tụ mạnh, rồi đo hệ số góc bậc mạnh trên cùng bộ số gia và kích thước bước. Tại $\Delta t = 2^{-8}$, lược đồ giảm sai số mạnh đi bao nhiêu lần?
   :exlabel:`ex_mdl-sdes-milstein-correction`

<!--en:2450ea4a-->
1. **Bảo toàn phương sai một cách chính xác.** Giả sử $X_t$ tuân theo :eqref:`eq_mdl-sde-vp-marginal` với dữ liệu có kỳ vọng bằng không $X_0$.
    1. Giả sử dữ liệu có phương sai đơn vị, hãy chứng minh $\mathbb{E}[X_t^4] = 3 + \bar{\alpha}_t^2\left(\mathbb{E}[X_0^4] - 3\right)$. Áp dụng cho dữ liệu Rademacher $X_0 = \pm 1$ để thu được dự đoán $3 - 2\bar{\alpha}_t^2$ nêu trong bài.
    1. Độ nhọn dư $\mathbb{E}[X^4]/\textrm{Var}(X)^2 - 3$ bằng không đối với mọi phân phối Gauss. Đại lượng này suy giảm theo $t$ với tốc độ nào đối với $X_t$? Hãy so sánh tốc độ đó với tốc độ mà kỳ vọng có điều kiện $\mathbb{E}[X_t \mid X_0]$ quên đi dữ liệu ban đầu.
    1. Giả sử ngược lại rằng dữ liệu có phương sai $s^2$. Hãy tìm $\textrm{Var}(X_t)$. Với $s = 2$ và $\theta = 1$, quá trình phải chạy trong bao lâu để $\textrm{Var}(X_T)$ nằm trong phạm vi sai lệch $1\%$ so với phương sai của phân phối tham chiếu $\mathcal{N}(0, 1)$?
   :exlabel:`ex_mdl-sdes-variance-preservation-exactly`

<!--en:84dcc604-->
1. [code] **Itô so với Stratonovich.** ● Tổng đầu mút trái và tổng đầu mút phải của $\int_0^t W\,dW$ cộng lại đúng bằng $W_t^2$ trên mọi phép phân hoạch (:numref:`sec_mdl-ito-integral`), nên trung bình cộng của chúng bằng $\tfrac12 W_t^2$. Những tổng dạng này định nghĩa tích phân Stratonovich :cite:`Stratonovich.1966`, vốn tuân theo quy tắc dây chuyền thông thường.
    1. Phương pháp Heun trong :numref:`sec_mdl-euler-runge-kutta` mở rộng sang SDE nếu xem số hạng nhiễu như một hệ số góc thứ hai. Bước dự đoán là bước Euler–Maruyama $\tilde{X} = \hat X_n + f(\hat X_n)\,\Delta t + g(\hat X_n)\,\Delta W_n$, còn bước hiệu chỉnh lấy trung bình cả hai hệ số:

       $$\hat X_{n+1} = \hat X_n + \tfrac12\left[f(\hat X_n) + f(\tilde{X})\right]\Delta t + \tfrac12\left[g(\hat X_n) + g(\tilde{X})\right]\Delta W_n.$$

       Hãy lập trình lược đồ này cho chuyển động Brown hình học trong thí nghiệm bậc hội tụ mạnh trên cùng bộ số gia `dW_f` và kích thước bước. Hãy so sánh giá trị điểm cuối với nghiệm Itô chính xác :eqref:`eq_mdl-sde-gbm` và với biểu thức $X_0 \exp(\mu T + \nu W_T)$. Lược đồ hội tụ về biểu thức nào trong hai biểu thức đó?
    1. Hãy khai triển số hạng nhiễu của bước hiệu chỉnh đến bậc nhất theo $\tilde{X} - \hat X_n$, rồi dùng $(\Delta W_n)^2 \approx \Delta t$ để chứng minh lược đồ hoạt động giống Euler–Maruyama áp dụng cho một SDE Itô có hệ số trôi đã biến đổi. Hãy tìm hệ số trôi đó và kiểm tra rằng nó giải thích giới hạn ở ý (a).
    1. Vì sao cả hai quy ước tích phân đều cho cùng một nghiệm đối với mọi SDE có dạng :eqref:`eq_mdl-sde-template`?
   :exlabel:`ex_mdl-sdes-ito-versus-stratonovich`

<!--en:f02d88d6-->
1. **Chuyển tiếp chính xác của SDE tuyến tính.** ● Xét SDE tuyến tính $dX = -\theta(t) X\,dt + g(t)\,dW$ với các hàm liên tục $\theta$ và $g$, và đặt $\Theta(t) = \int_0^t \theta(u)\,du$.
    1. Hãy áp dụng bổ đề Itô cho $\phi(x, t) = e^{\Theta(t)} x$ để chứng minh rằng khi biết $X_s$, trạng thái $X_t$ tại thời điểm $t$ sau đó tuân theo phân phối Gauss với kỳ vọng $e^{-(\Theta(t) - \Theta(s))} X_s$ và phương sai $\int_s^t e^{-2(\Theta(t) - \Theta(u))}\, g(u)^2\, du$.
    1. Áp dụng ý (a) cho VP-SDE :eqref:`eq_mdl-sde-vp-sde` để chứng minh rằng bước chuyển tiếp với độ dài bất kỳ luôn biến trạng thái có phương sai đơn vị thành trạng thái có phương sai đơn vị. Ngược lại, với SDE tuyến tính ở ý (a), giả sử $\textrm{Var}(X_t) = 1$ với mọi $t \ge 0$ hễ $\textrm{Var}(X_0) = 1$; hãy chứng minh $g(t)^2 = 2\,\theta(t)$ tại mọi $t$.
    1. Xét SDE bán tuyến tính $dX = \left(-\theta X + q(X)\right)dt + g\,dW$ với các hằng số $\theta, g > 0$ và hàm trơn $q$. Bước Euler–Maruyama hàm mũ giữ cố định $q$ tại giá trị $q(\hat X_n)$ suốt bước độ dài $\Delta t$ rồi giải chính xác phần SDE tuyến tính còn lại theo phương pháp ở ý (a). Hãy viết công thức bước cập nhật này. Chứng minh rằng nó khớp với bước Euler–Maruyama :eqref:`eq_mdl-sde-em` đến bậc nhất theo $\Delta t$ và chính xác tuyệt đối khi $q$ là hằng số. Với $q \equiv 0$, Euler–Maruyama chỉ làm tắt dần kỳ vọng khi $\Delta t < 2/\theta$ (:numref:`sec_mdl-stiffness-implicit`). Yếu tố nào giới hạn kích thước bước của lược đồ hàm mũ?
    1. Các bước chính xác có sai số yếu bằng không tại mọi kích thước bước. Tính chất nào của hệ số trôi và hệ số khuếch tán trong VP-SDE cho phép thực hiện bước chính xác như vậy? Bộ lấy mẫu sinh của mô hình khuếch tán mô phỏng ngược thời gian một SDE có hệ số trôi $-\tfrac12\beta(t)\,x - \beta(t)\,\nabla \log p_t(x)$: tức hệ số trôi VP cộng với bội của $\nabla \log p_t$, *hàm điểm* của phân phối biên thuận, vốn là hàm phi tuyến theo $x$ khi dữ liệu không phải Gauss. Vì sao không thể làm cho các bước của quá trình ngược này chính xác tuyệt đối? Các bộ tích phân hàm mũ cho bộ lấy mẫu khuếch tán :cite:`Zhang.Chen.2023` áp dụng ý tưởng ở câu (c) cho bản đối ứng tất định của bộ lấy mẫu này – một ODE có hệ số trôi gồm hai phần tương tự nhưng hệ số của số hạng hàm điểm giảm đi một nửa (:numref:`sec_mdl-fokker-planck-probability-flow`). Bước cập nhật đó xử lý chính xác phần nào của hệ số trôi và xấp xỉ phần nào?
   :exlabel:`ex_mdl-sdes-exact-vp-discretization`

<!--en:91a99091-->
1. [extended] **Monte Carlo đa mức.** ●● Ước lượng $\mathbb{E}[\varphi(X_T)]$ bằng trung bình trên các quỹ đạo Euler–Maruyama chịu hai nguồn sai số: độ chệch yếu của lược đồ và nhiễu lấy mẫu. Phương pháp Monte Carlo đa mức :cite:`Giles.2008` giảm chi phí bằng cách ghép cặp các quỹ đạo giữa các kích thước bước khác nhau – một trong những ứng dụng của độ chính xác mạnh được nêu ở :numref:`sec_mdl-sde-strong-weak`. Xuyên suốt bài này, sai số mạnh trung bình bình phương $\mathbb{E}\big[(\hat X_N - X_T)^2\big]^{1/2}$ có cùng bậc hội tụ với sai số mạnh trong mục đó.
    1. Monte Carlo thông thường lấy trung bình $\varphi(\hat X_N)$ trên $M$ quỹ đạo độc lập với chi phí $MT/\Delta t$ bước. Giả sử độ chệch yếu là $c_1\,\Delta t$ và phương sai của $\varphi(\hat X_N)$ là $v$. Hãy chứng minh rằng để đạt sai số bình phương trung bình nhỏ hơn $\varepsilon^2$, cần chi phí cỡ $\varepsilon^{-3}$ bước khi chọn tối ưu $M$ và $\Delta t$.
    1. Đặt $P_l$ là giá trị của $\varphi$ tại điểm cuối Euler–Maruyama với kích thước bước $h_l = T\,2^{-l}$, và viết $\mathbb{E}[P_L] = \mathbb{E}[P_0] + \sum_{l=1}^{L}\mathbb{E}[P_l - P_{l-1}]$. Mỗi số hạng được ước lượng từ $M_l$ cặp quỹ đạo độc lập, trong đó quỹ đạo thô dùng tổng từng cặp số gia mịn liên tiếp giống như trong thí nghiệm bậc hội tụ mạnh. Với hàm $\varphi$ liên tục Lipschitz, hãy chặn trên $V_l = \textrm{Var}(P_l - P_{l-1})$ theo sai số mạnh trung bình bình phương. Chọn $\varphi(x) = x$, hãy dự đoán quy luật tỷ lệ của $V_l$ theo $h_l$ đối với quá trình OU và chuyển động Brown hình học cùng bộ tham số trong thí nghiệm đó. Hãy đo $V_l$ với $l = 1, \ldots, 8$ bằng `euler_maruyama` và khớp hệ số góc trên các mức lưới mịn.
    1. Hãy cực tiểu hóa tổng chi phí $\sum_l M_l / h_l$ với ràng buộc $\sum_l V_l / M_l \le \varepsilon^2 / 2$ bằng nhân tử Lagrange. Chọn mức mịn nhất $L$ sao cho độ chệch không vượt quá $\varepsilon / \sqrt{2}$. Giả sử $V_l \propto h_l^{r}$, hãy chứng minh tổng chi phí có bậc $\varepsilon^{-2}$ khi $r = 2$ và bậc $\varepsilon^{-2} (\log \varepsilon)^2$ khi $r = 1$.
    1. Hãy lập trình cả hai bộ ước lượng cho $\mathbb{E}[X_T] = X_0 e^{\mu T}$ của chuyển động Brown hình học trong thí nghiệm bậc hội tụ mạnh, sử dụng $M_l$ từ ý (c) và các giá trị $V_l$ đã đo được. Với $\varepsilon \in \{0.2, 0.1, 0.05, 0.02\}$, hãy ghi lại tổng số bước mỗi bộ ước lượng tiêu tốn và kiểm tra sai số qua một vài lần lặp lại. Hãy vẽ đồ thị $\varepsilon^2$ nhân với chi phí theo $\varepsilon$. Lặp lại thí nghiệm khi thay Euler–Maruyama bằng lược đồ Milstein ở bài tập :exref:`ex_mdl-sdes-milstein-correction`c. Do `euler_maruyama` lưu toàn bộ quỹ đạo, hãy mô phỏng các $M_l$ lớn theo từng batch.
    1. Lặp lại phép đo ở ý (b) cho hàm gián đoạn $\varphi(x) = \mathbf{1}(x > X_0)$. Vì sao $V_l$ suy giảm chậm hơn, và tốc độ suy giảm chậm hơn đó ảnh hưởng thế nào đến tổng chi phí?
   :exlabel:`ex_mdl-sdes-multilevel-monte-carlo`

<!--en:620e008f-->
[Thảo luận](https://d2l.discourse.group/t/36838)

<!--en:20d5f936-->
Phương trình vi phân ngẫu nhiên, chuyển động Brown và bổ đề Itô<br>**quá trình Wiener · biến thiên bậc hai (dW)² = dt · tích phân và đẳng cự Itô · bổ đề Itô · Ornstein–Uhlenbeck**

<!--en:76824be1-->
::: {.slide title="Hệ thức truy hồi biến mọi điểm xuất phát thành N(0, 1)"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:667aadf1-->
Khởi tạo 10 000 bản sao tại $x_0 = 2$ và lặp $x_{k+1} = 0.99\,x_k + \sqrt{0.02}\,\xi_k$ với $\xi_k \sim \mathcal{N}(0, 1)$ ($h = 0.01$, $t = kh$). Sau 400 bước, mọi dấu vết của $x_0 = 2$ đã hòa tan hoàn toàn vào $\mathcal{N}(0, 1)$:

<!--en:bea83f3a-->
**Vì sao là $\sqrt{h}$ thay vì $h$?** Trên bước $h = 0.01$, suy giảm tất định $0.99 = 1 - h$ làm đổi $x$ một lượng cỡ $O(h)$, nhưng cú hích nhiễu $\sqrt{2h} = \sqrt{0.02} \approx 0.141$ có độ lớn cỡ $O(\sqrt{h})$. **Bình phương** của nó có bậc $O(h)$, phá vỡ quy tắc dây chuyền thông thường.

<!--en:3372cbd5-->
::: {.slide title="Vì sao dòng tất định không thể quên điểm xuất phát"}

<!--en:3933e91a-->
[Quá trình gây nhiễu thuận]{.kicker}

<!--en:c2f4136f-->
Mô hình sinh khuếch tán cần một quá trình thuận ánh xạ **mọi** phân phối dữ liệu $p_0 = p_{\text{data}}$ về chung một phân phối tiên nghiệm dễ lấy mẫu $p_T \approx \mathcal{N}(\mathbf{0}, \mathbf{I})$. Không một dòng ODE khả nghịch $\Phi_T$ nào làm được việc này (nếu $\Phi_T$ đưa hai phân phối $p \ne q$ về cùng một phân phối thì tác động $\Phi_T^{-1}$ sẽ ép $p = q$):

<!--en:2fe0490c-->
- **Chỉ có độ trôi ($\dot{x} = -x$):** Gom $x_0 = \pm 2$ về khối điểm đơn tại $0$ ($\pm 0.0996$ ở $t=3$), không phải phân phối Gauss.

<!--en:aca2d67e-->
- **Chỉ có nhiễu ($dX = \sqrt{2}\,dW$):** Trải rộng từng điểm đầu thành $\mathcal{N}(x_0, 2t)$ (**bùng nổ phương sai**); dùng được khi $\sqrt{2t} \gg |x_0|$, nhưng không có phân phối giới hạn dừng.

<!--en:75cd536e-->
- **Độ trôi cộng nhiễu ($dX = -X\,dt + \sqrt{2}\,dW$):** Suy giảm kỳ vọng và bơm nhiễu cân bằng nhau tại phân phối dừng $\mathcal{N}(0, 1)$ (đạt $\mathcal{N}(\pm 0.0996, 0.9975)$ ngay tại $t = 3$).

<!--en:77479dd9-->
::: {.slide title="Từ bước đi ngẫu nhiên đến quy luật co giãn √Δt"}

<!--en:3ba610f8-->
[Kiến thiết chuyển động Brown]{.kicker}

<!--en:0699e8e8-->
Qua $k = t/\Delta t$ bước nhảy độc lập có kích thước $\pm c(\Delta t)^a$, tổng phương sai tại thời điểm $t$ co giãn theo:

<!--en:9ade3d15-->
- **Số mũ tới hạn duy nhất ($a = 1/2$):** Nếu $a > 1/2$, phương sai triệt tiêu khi $\Delta t \to 0$; nếu $a < 1/2$, phương sai bùng nổ ra $\infty$. Chỉ các bước nhảy $\pm\sqrt{\Delta t}$ mới tồn tại ở giới hạn $W_t \sim \mathcal{N}(0, t)$.

<!--en:b95d8fc4-->
::: {.slide title="Quá trình Wiener: tiên đề, hiệp phương sai và độ nhám"}

<!--en:6c410b17-->
[Chuyển động Brown]{.kicker}

<!--en:608ec6fc-->
Giới hạn thời gian liên tục $W_t$ (**chuyển động Brown** hay **quá trình Wiener**) được đặc trưng bởi bốn tiên đề: (1) $W_0 = 0$; (2) **số gia độc lập** $W_t - W_s$ với $s < t$; (3) **số gia Gauss** $W_t - W_s \sim \mathcal{N}(0, t - s)$; và (4) **quỹ đạo mẫu liên tục**.

<!--en:67d9d233-->
- **Công thức số gia chính xác:** Trên mọi khoảng $\Delta t$,
  $$\Delta W = W_{t + \Delta t} - W_t = \sqrt{\Delta t}\,\xi, \quad \xi \sim \mathcal{N}(0, 1)$$

<!--en:df4454e4-->
- **Hiệp phương sai hai thời điểm:** Với $s \le t$, viết $W_t = W_s + (W_t - W_s)$ cho $\operatorname{Cov}(W_s, W_t) = \mathbb{E}[W_s^2] = \min(s, t)$.

<!--en:9548ed42-->
- **Quỹ đạo không đâu khả vi:** Tỷ sai phân bùng nổ khi $\Delta t \to 0$:
  $$\left|\frac{\Delta W}{\Delta t}\right| = \frac{|\xi|}{\sqrt{\Delta t}} \;\xrightarrow{\Delta t \to 0}\; \infty$$

<!--en:1766f82f-->
::: {.slide title="Phân phối biên tại từng thời điểm so với đường bao toàn quỹ đạo"}

<!--en:06508599-->
[Mô phỏng quỹ đạo Brown]{.kicker}

<!--en:547b7a4e-->
Tại mỗi thời điểm cố định $t$, $W_t \sim \mathcal{N}(0, t)$ nằm trong đường bao hai lần độ lệch chuẩn $\pm 2\sqrt{t}$ với xác suất $95.4\%$. Vậy có bao nhiêu phần trong $20{,}000$ quỹ đạo mô phỏng nằm gọn trong dải $\pm 2\sqrt{t}$ tại *tất cả* các mốc lưới trên $[0, 1]$?

<!--en:9d52a2d8-->
**Theo từng thời điểm so với theo toàn quỹ đạo:** Mỗi mốc kiểm tra bổ sung lại trao cho đường đi răng cưa thêm một cơ hội vượt rào ($70\%$ nằm trong biên qua 50 mốc, $54\%$ qua 500 mốc và $0\%$ trong thời gian liên tục vì quỹ đạo Brown cắt qua $\pm 2\sqrt{t}$ vô hạn lần quanh $t = 0$).

<!--en:44b26d4d-->
::: {.slide title="Biến thiên bậc hai của chuyển động Brown: (dW)² = dt"}

<!--en:8e75e3d7-->
[Nền tảng của giải tích Itô]{.kicker}

<!--en:84603f1c-->
Phân hoạch đoạn $[0, t]$ thành $0 = t_0 < t_1 < \cdots < t_n = t$ với độ mịn $h_{\max} = \max_i \Delta t_i$. Với đường cong trơn $|x'(t)| \le M$, tổng bình phương số gia triệt tiêu ($\sum_i (\Delta x_i)^2 \le M^2 h_{\max} t \to 0$). Với chuyển động Brown, tổng ngẫu nhiên này hội tụ về thời gian tất định $t$:

<!--en:f3c12dd2-->
- **Kỳ vọng bằng thời gian trôi qua:** Do $\Delta W_i \sim \mathcal{N}(0, \Delta t_i)$,
  $$\mathbb{E}[Q_n] = \sum_{i=0}^{n-1} \mathbb{E}\!\left[(\Delta W_i)^2\right] = \sum_{i=0}^{n-1} \Delta t_i = t$$

<!--en:b5d9b412-->
- **Phương sai tiêu biến cỡ $O(h_{\max})$:** Dùng $\mathbb{E}[\xi^4] = 3$, ta có $\operatorname{Var}((\Delta W_i)^2) = 2\Delta t_i^2$, nên nhờ tính độc lập:
  $$\mathbb{E}\!\left[(Q_n - t)^2\right] = \operatorname{Var}(Q_n) = 2\sum_{i=0}^{n-1} \Delta t_i^2 \le 2h_{\max}t \to 0$$

<!--en:2a0e94bf-->
::: {.slide title="Đo biến thiên bậc hai ngay trên một quỹ đạo đơn lẻ"}

<!--en:1b718c47-->
[Kiểm chứng số]{.kicker}

<!--en:a71a297d-->
Quan sát một quỹ đạo Brown đơn lẻ trên $[0, 1]$ qua các lưới con từ $n = 16$ tới $2^{18}$ khoảng chia xác nhận $\sum_{i=0}^{n-1} (\Delta W_i)^2 \to 1$ với độ lệch chuẩn $\sqrt{2/n}$, trong khi $\sum (\Delta \sin 2\pi t_i)^2 \approx 2\pi^2 / n \to 0$:

<!--en:e561605a-->
**Bảng nhân Itô:** Trong phép tính vi phân ngẫu nhiên, bình phương số gia Brown sống sót ở bậc nhất trong khi các tích bậc cao hơn đều triệt tiêu:
$$(dW)^2 = dt, \qquad dW\,dt = 0, \qquad (dt)^2 = 0$$

<!--en:b3073999-->
::: {.slide title="Vì sao các tổng Riemann bất đồng trên tích phân ngẫu nhiên"}

<!--en:c7e31ce8-->
[Bài toán chọn điểm đánh giá]{.kicker}

<!--en:e0b6d591-->
Trên đường cong trơn, tổng Riemann đầu mút trái và đầu mút phải hội tụ về cùng một tích phân. Với $\int_0^t W_s\,dW_s$, hiệu giữa hai tổng chính là biến thiên bậc hai:

<!--en:7ce63e77-->
- **Hai giới hạn khác nhau:** Vì tổng cộng của hai xấp xỉ trái và phải rút gọn nối tiếp ($\sum_i (W_{t_{i+1}} + W_{t_i})\Delta W_i = \sum_i (W_{t_{i+1}}^2 - W_{t_i}^2) = W_t^2$), tổng đầu mút trái hội tụ về $\frac{1}{2}(W_t^2 - t)$ trong khi tổng đầu mút phải hội tụ về $\frac{1}{2}(W_t^2 + t)$.

<!--en:9e130fd3-->
::: {.slide title="Tích phân Itô và đẳng cự Itô"}

<!--en:70094b5f-->
[Phép lấy tích phân ngẫu nhiên]{.kicker}

<!--en:7be09125-->
**Tích phân Itô** đánh giá $H_s$ tại **đầu mút trái** $t_i$, nhờ đó $H_i$ độc lập với cú hích tương lai $\Delta W_i = W_{t_{i+1}} - W_{t_i}$:

<!--en:d5d6278f-->
- **Tính martingale và đẳng cự Itô:** Đánh giá tại đầu mút trái bảo đảm kỳ vọng bằng không và triệt tiêu mọi số hạng chéo $i < j$ khi bình phương tổng.

<!--en:e7f2a5bb-->
::: {.slide title="Phương trình vi phân ngẫu nhiên Itô: độ trôi và nhiễu"}

<!--en:28e7d8c8-->
[Cấu trúc của một SDE]{.kicker}

<!--en:0f1f3be9-->
Một **phương trình vi phân ngẫu nhiên (SDE) Itô** kết hợp mũi tên vận tốc tất định với cú hích Brown ngẫu nhiên:

<!--en:e380486b-->
- **Độ trôi $f(X, t)$:** Vận tốc trung bình có điều kiện trên khoảng thời gian ngắn, $\mathbb{E}[dX \mid X_t] = f(X_t, t)\,dt$.

<!--en:a8224196-->
- **Khuếch tán $g(X, t)$:** Biên độ nhiễu ấn định tốc độ bơm phương sai cục bộ, $\operatorname{Var}(dX \mid X_t) = g(X_t, t)^2\,dt$.

<!--en:980103ea-->
- **Nhiễu cộng tính so với nhiễu nhân tính:**
  - **Nhiễu cộng tính ($g = g(t)$):** Biên độ nhiễu chỉ phụ thuộc thời gian (dùng trong mọi mô hình khuếch tán tiêu chuẩn).
  - **Nhiễu nhân tính ($g = g(X, t)$):** Biên độ nhiễu co giãn theo trạng thái (chẳng hạn chuyển động Brown hình học $g(X) = \nu X$).

<!--en:e6c2b101-->
::: {.slide title="Vì sao quy tắc dây chuyền thông thường thất bại: khoảng cách Jensen"}

<!--en:9f64ac72-->
[Trực giác hình học của bổ đề Itô]{.kicker}

<!--en:35527ae0-->
Quy tắc dây chuyền cổ điển dự đoán $d(W_t^2) = 2W_t\,dW_t$, tích phân ra $\int_0^t 2W_s\,dW_s = W_t^2 - t$, đánh mất số hạng $+t$. Một bước tung đồng xu cho thấy ngay vì sao mọi hàm uốn cong $\phi(x)$ đều nhận thêm độ trôi tất định dưới nhiễu đối xứng:

<!--en:e15e7ce4-->
- **Cú hích đối xứng trên đường cong lồi:** Xuất phát từ $x$, bước nhảy $\pm\sqrt{\Delta t}$ đáp xuống $x + \sqrt{\Delta t}$ hoặc $x - \sqrt{\Delta t}$ với xác suất $\frac{1}{2}$ mỗi bên.

<!--en:2a2e92a5-->
- **Khoảng cách Jensen bậc hai:** Với $\phi(x) = x^2$ ($\phi''(x) = 2$), giá trị trung bình ngay sau bước nhảy là:
  $$\frac{1}{2}\left[(x + \sqrt{\Delta t})^2 + (x - \sqrt{\Delta t})^2\right] = x^2 + \Delta t = \phi(x) + \frac{1}{2}\phi''(x)\,\Delta t$$

<!--en:52a12212-->
- **Tốc độ khác không ở giới hạn:** Do $(\Delta W)^2 \approx \Delta t$, phần tăng do độ cong $+\frac{1}{2}\phi''(x)$ trên mỗi đơn vị thời gian không hề biến mất khi $\Delta t \to 0$.

<!--en:9075a0b2-->
::: {.slide title="Định lý: bổ đề Itô (quy tắc dây chuyền ngẫu nhiên)"}

<!--en:0fcbf466-->
[Định lý cốt lõi]{.kicker}

<!--en:2bd74413-->
Khai triển $\phi(X_t, t)$ tới bậc hai theo $dX = f\,dt + g\,dW$ và áp dụng $(dX)^2 = g^2(dW)^2 = g^2\,dt$ đem lại **bổ đề Itô**:

<!--en:d4e551db-->
- **Dạng đa biến đẳng hướng ($\mathbb{R}^d$):** $d\phi = (\partial_t\phi + \nabla\phi\cdot\mathbf{f} + \tfrac12 g(t)^2\Delta\phi)\,dt + g(t)\nabla\phi\cdot d\mathbf{W}_t$, trong đó $\tfrac12 g^2\Delta\phi$ là số hạng hiệu chỉnh độ cong Itô.

<!--en:a3b5abee-->
::: {.slide title="Quan sát số hạng hiệu chỉnh Itô tích lũy dọc một quỹ đạo"}

<!--en:27b6be3c-->
[Kiểm chứng số bổ đề Itô]{.kicker}

<!--en:c5557f79-->
Trên $X_t = W_t$ ($f = 0, g = 1$) với $\phi(x) = x^2$, bổ đề Itô cho $d(W_t^2) = 2W_t\,dW_t + dt$, nên $W_t^2 - \int_0^t 2W_s\,dW_s = t$ một cách tất định dọc theo từng quỹ đạo riêng lẻ:

<!--en:27a5bbd1-->
Đường quy tắc dây chuyền ngây thơ $\int_0^t 2W_s\,dW_s$ võng xuống dưới $W_t^2$ đúng bằng biến thiên bậc hai tích lũy $\sum (\Delta W_i)^2 \approx t$; cộng bù $+t$ khôi phục sự trùng khít trên toàn quỹ đạo.

<!--en:084a3349-->
::: {.slide title="Ứng dụng chi tiết: chuyển động Brown hình học"}

<!--en:4c31277e-->
[Nhiễu nhân tính và độ dịch trôi hàm lõm]{.kicker}

<!--en:6d4cb371-->
Phương trình SDE $dX_t = \mu X_t\,dt + \nu X_t\,dW_t$ ($X_0 > 0$) mô hình hóa đại lượng dương có biên độ nhiễu $g(X) = \nu X$ tỷ lệ với mức độ hiện tại (**nhiễu nhân tính**):

<!--en:0f295729-->
- **Biến đổi logarit qua bổ đề Itô:** Áp dụng bổ đề Itô cho $\phi(x) = \log x$ với $\phi'(x) = \frac{1}{x}$ và $\phi''(x) = -\frac{1}{x^2}$:
  $$d\log X_t = \frac{1}{X_t}\,dX_t + \frac{1}{2}\left(-\frac{1}{X_t^2}\right)(\nu^2 X_t^2)\,dt = \left(\mu - \frac{1}{2}\nu^2\right)dt + \nu\,dW_t$$

<!--en:e7f05325-->
- **Nghiệm dạng đóng chính xác:** Lấy tích phân từ $0$ đến $t$ rồi lấy hàm mũ cho ta:
  $$X_t = X_0 \exp\!\left(\left(\mu - \frac{1}{2}\nu^2\right)t + \nu W_t\right)$$

<!--en:ebbb50ab-->
- **Tách biệt giữa kỳ vọng và trung vị:** Vì $\log x$ lõm nghiêm ngặt ($\phi'' < 0$), nhiễu đối xứng kìm tốc độ tăng trưởng trung vị xuống $\mu - \frac{1}{2}\nu^2$ mặc dù kỳ vọng vẫn tăng theo đúng tốc độ trôi $\mathbb{E}[X_t] = X_0 e^{\mu t}$.

<!--en:06c17415-->
::: {.slide title="Quá trình Ornstein–Uhlenbeck và sự kéo về trung bình"}

<!--en:ef07149e-->
[Quá trình khuếch tán chính tắc]{.kicker}

<!--en:2be01088-->
Cộng nhiễu Brown biên độ hằng $g\,dW$ vào phương trình suy giảm tuyến tính $\dot{x} = -\theta x$ ($\theta > 0$) tạo ra **quá trình Ornstein–Uhlenbeck (OU)**:

<!--en:6b36e8a2-->
- **Nghiệm chính xác qua thừa số tích phân:** Áp dụng bổ đề Itô cho $\phi(x, t) = e^{\theta t}x$. Vì $\phi$ tuyến tính theo $x$ ($\phi_{xx} = 0$) nên hiệu chỉnh Itô **bằng không**:
  $$d\!\left(e^{\theta t}X_t\right) = \theta e^{\theta t}X_t\,dt + e^{\theta t}(-\theta X_t\,dt + g\,dW_t) = g\,e^{\theta t}\,dW_t$$

<!--en:aa0aed6c-->
- **Tích phân bộ nhớ phai dần:** Lấy tích phân từ $0$ đến $t$ thu được:
  $$X_t = X_0\,e^{-\theta t} + g\int_0^t e^{-\theta(t-s)}\,dW_s$$

<!--en:7e194dd6-->
::: {.slide title="Hạt nhân Gauss dạng đóng và phân phối dừng của quá trình OU"}

<!--en:5d61fcfa-->
[Hạt nhân chuyển tiếp]{.kicker}

<!--en:08ad679a-->
Vì hàm dưới dấu tích phân $e^{-\theta(t-s)}$ hoàn toàn tất định, $\int_0^t e^{-\theta(t-s)}\,dW_s$ là biến ngẫu nhiên Gauss có kỳ vọng bằng $0$ và phương sai cho trực tiếp bởi **đẳng cự Itô**:

<!--en:ff48566c-->
**Mệnh đề (hạt nhân chuyển tiếp OU):** Khi biết $X_0 = x_0$, trạng thái tại mọi thời điểm $t > 0$ tuân theo phân phối Gauss chính xác:
$$X_t \mid X_0 = x_0 \;\sim\; \mathcal{N}\!\left(\alpha_t x_0,\; \sigma_t^2\right), \qquad \alpha_t = e^{-\theta t}, \qquad \sigma_t^2 = \frac{g^2}{2\theta}\left(1 - e^{-2\theta t}\right)$$

<!--en:fba642dd-->
- **Phân phối dừng ($t \to \infty$):** Sau vài lần thời gian hồi phục $1/\theta$, kỳ vọng $x_0 e^{-\theta t} \to 0$ và phương sai bão hòa tại $\sigma_\infty^2 = \frac{g^2}{2\theta}$, nên $X_t \to \mathcal{N}\!\left(0, \frac{g^2}{2\theta}\right)$ từ mọi trạng thái đầu $x_0$.

<!--en:1aa97064-->
::: {.slide title="Chuẩn hóa bảo toàn phương sai và phương trình VP-SDE"}

<!--en:af937992-->
[Nền tảng của DDPM]{.kicker}

<!--en:1243e560-->
Chọn $g^2 = 2\theta$ cố định phương sai dừng ở mức $\frac{g^2}{2\theta} = 1$ và gắn trực tiếp phương sai nhiễu vào độ suy giảm tín hiệu qua $\sigma_t^2 = 1 - \alpha_t^2$. Viết $\bar{\alpha}_t = \alpha_t^2 = e^{-2\theta t}$ (ký hiệu của DDPM):

<!--en:e949f841-->
- **Vì sao gọi là bảo toàn phương sai (VP):** Nếu phân phối dữ liệu $X_0$ có kỳ vọng bằng $0$ và phương sai đơn vị $\operatorname{Var}(X_0) = 1$, thì tại **mọi** thời điểm $t \ge 0$:
  $$\operatorname{Var}(X_t) = \bar{\alpha}_t \operatorname{Var}(X_0) + (1 - \bar{\alpha}_t) = \bar{\alpha}_t + 1 - \bar{\alpha}_t = 1$$

<!--en:c61845c4-->
- **Biến đổi hình dáng phân phối:** Các mômen bậc cao vẫn tiến hóa thành phân phối Gauss – với dữ liệu Rademacher $X_0 \in \{\pm 1\}$, mômen bậc bốn tăng trơn tru từ $\mathbb{E}[X_0^4] = 1$ lên $\mathbb{E}[X_t^4] = 3 - 2\bar{\alpha}_t^2 \to 3$.

<!--en:34245be2-->
- **Lịch phụ thuộc thời gian (VP-SDE):** Cho phép tốc độ $\beta(t) = 2\theta(t) = g(t)^2$ tăng dần theo thời gian dẫn tới $dX = -\frac{1}{2}\beta(t)X\,dt + \sqrt{\beta(t)}\,dW$, có phân phối biên ứng với $\bar{\alpha}_t = \exp\!\big(-\int_0^t \beta(s)\,ds\big)$.

<!--en:b3ec95de-->
::: {.slide title="Mô phỏng SDE: Euler–Maruyama so với bước chuyển chính xác"}

<!--en:4ea66207-->
[Lược đồ số cho SDE]{.kicker}

<!--en:4e0b6dcb-->
**Euler–Maruyama** đóng băng $f$ và $g$ ở đầu mỗi bước $\Delta t$ rồi bơm một cú hích Gauss thang $\sqrt{\Delta t}$:

<!--en:003b6f63-->
- **OU chính xác so với Euler–Maruyama ($\theta = 1, g = \sqrt{2}, \Delta t = 0.01$):** Bước DDPM chính xác dùng $a = e^{-\theta\Delta t}$ và $b = 1 - e^{-2\theta\Delta t}$ ($v_\infty = 1.000$), trong khi thừa số $1 - \theta\Delta t$ của Euler–Maruyama thổi phồng $v_\infty = 1.005$ (chệch $+0.5\%$).

<!--en:7b14f5c0-->
::: {.slide title="Lập trình Euler–Maruyama theo batch với nhiễu dùng chung"}

<!--en:038c5778-->
[Bộ mô phỏng SDE gọn gàng]{.kicker}

<!--en:32f3aee1-->
Truyền mảng số gia Brown `dW` làm đối số tường minh cho phép điều khiển lưới thời gian thô và lưới mịn bằng **cùng một mẫu nhiễu duy nhất** khi đo hội tụ mạnh theo quỹ đạo:

<!--en:c476c19a-->
- **Hiệu chỉnh bậc cao Milstein ($p_{\text{strong}} = 1$):** Cộng bù tích phân khuếch tán nội bước bị bỏ sót $\frac{1}{2}g(\hat{X}_n)\,\partial_x g(\hat{X}_n)\big((\Delta W_n)^2 - \Delta t\big)$ vào bước cập nhật Euler–Maruyama giúp khôi phục bậc mạnh bằng $1$ ngay cả đối với nhiễu nhân tính.

<!--en:76ffcbdc-->
::: {.slide title="Sai số mạnh theo quỹ đạo so với sai số yếu theo phân phối"}

<!--en:8ad08df4-->
[Hai khái niệm hội tụ]{.kicker}

<!--en:9a076ce0-->
Vì nghiệm SDE là biến ngẫu nhiên, độ chính xác số có thể đánh giá theo mức độ quỹ đạo mô phỏng bám sát một mẫu hiện thực cụ thể của $W_t$, hoặc theo mức độ biểu đồ tần suất tại thời điểm $T$ khớp với phân phối biên thực:

<!--en:2d512ff9-->
- **Sai số mạnh ($\mathbb{E}\,|\hat{X}_N - X_T| \le C\,\Delta t^p$):** Ghép cặp lượt chạy thô và mịn trên **cùng một quỹ đạo Brown** $W_t$. Bắt buộc phải có trong Monte Carlo đa mức.

<!--en:29ce00b0-->
- **Sai số yếu ($|\mathbb{E}\,\varphi(\hat{X}_N) - \mathbb{E}\,\varphi(X_T)| \le C\,\Delta t^p$):** So sánh kỳ vọng hoặc phân phối tại thời điểm $T$ trên các mẫu nhiễu độc lập. **Các bộ lấy mẫu sinh khuếch tán chỉ đòi hỏi hội tụ yếu.**

<!--en:3e9a4d21-->
::: {.slide title="Bậc hội tụ mạnh: nhiễu cộng tính so với nhiễu nhân tính"}

<!--en:10d0da67-->
[Hội tụ theo quỹ đạo]{.kicker}

<!--en:022123aa-->
Vì sao Euler–Maruyama đạt bậc mạnh $p = 1$ trên quá trình OU nhiễu cộng tính, nhưng lại tụt xuống bậc mạnh $p = 1/2$ trên chuyển động Brown hình học nhiễu nhân tính ($g(X) = \nu X$)?

<!--en:3ed729ed-->
- **Số hạng Milstein bị bỏ sót:** Đóng băng $g(X)$ làm mất biến thiên nội bước $g(X_s) - g(X_{t_n}) \approx g\,\partial_x g\,(W_s - W_{t_n})$, có tích phân Itô trên đoạn $[t_n, t_{n+1}]$ bằng:
  $$g\,\partial_x g \int_{t_n}^{t_{n+1}} (W_s - W_{t_n})\,dW_s = \frac{1}{2}g\,\partial_x g\left((\Delta W_n)^2 - \Delta t\right)$$

<!--en:aadcfa03-->
- **Bước đi ngẫu nhiên của các sai số bước:** Mỗi bước bỏ sót một sai số có kỳ vọng bằng không cỡ $O(\Delta t)$; cộng dồn $N = T/\Delta t$ sai số độc lập tạo ra $\sqrt{N}\,\Delta t = O(\Delta t^{1/2})$, trừ phi $\partial_x g = 0$ (nhiễu cộng tính, nơi bậc mạnh đạt $O(\Delta t)$).

<!--en:fd805158-->
::: {.slide title="Đo bậc hội tụ yếu bằng 1 qua công thức truy hồi mômen chính xác"}

<!--en:d1b9c9ed-->
[Hội tụ theo phân phối]{.kicker}

<!--en:7c641fb2-->
Vì mọi số hạng ngẫu nhiên bị bỏ sót đều có **kỳ vọng bằng không**, độ chệch phân phối một bước của Euler–Maruyama chỉ ở bậc $O(\Delta t^2)$, tích lũy qua $N = T/\Delta t$ bước thành **bậc yếu bằng $1$** ($O(\Delta t)$) cho cả nhiễu cộng tính lẫn nhiễu nhân tính:

<!--en:64908a6a-->
**Cạm bẫy Itô so với Stratonovich:** Không thể lắp trực tiếp các bộ giải ODE bậc cao vào SDE nhiễu nhân tính – áp dụng lược đồ dự đoán – hiệu chỉnh Heun lên $g(X)$ sẽ lấy trung bình hai đầu mút trái phải, làm nghiệm hội tụ sang nghiệm **Stratonovich** $X_0 e^{\mu T + \nu W_T}$ thay vì nghiệm Itô $X_0 e^{(\mu - \nu^2/2)T + \nu W_T}$.

<!--en:1cc0de35-->
::: {.slide title="Kiểm tra khái niệm: giải tích Itô và quá trình Ornstein–Uhlenbeck"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:f5ee458d-->
Hãy giải ba bài toán giải tích ngẫu nhiên sau:

<!--en:ecd2d85d-->
1. **Bổ đề Itô trên hàm bậc ba:** Với chuyển động Brown chuẩn tắc $W_t$, hãy tính vi phân ngẫu nhiên $d(W_t^3)$ rồi tìm $\mathbb{E}[W_t^3]$ và $\mathbb{E}[W_t^2]$.

<!--en:f106d5cc-->
2. **Phương sai dừng:** Xét quá trình OU $dX_t = -3X_t\,dt + \sqrt{3}\,dW_t$ xuất phát từ $X_0 = 5$. Phân phối giới hạn của nó khi $t \to \infty$ là gì?

<!--en:8e2ca0aa-->
3. **Bậc mạnh so với bậc yếu:** Nếu bạn giảm kích thước bước đi bốn lần $\Delta t \to \Delta t / 4$ trong Euler–Maruyama trên một SDE nhiễu nhân tính, **sai số mạnh** giảm đi mấy lần và **sai số yếu** giảm đi mấy lần?

<!--en:557b98b6-->
**Đáp án:**

<!--en:5b4fbf91-->
1. Với $\phi(x) = x^3$, ta có $\phi' = 3x^2$ và $\phi'' = 6x$, nên $d(W_t^3) = 3W_t^2\,dW_t + \frac{1}{2}(1)^2(6W_t)\,dt = 3W_t^2\,dW_t + 3W_t\,dt$. Nhờ tính đối xứng $\mathbb{E}[W_t^3] = 0$, trong khi $d(W_t^2) = 2W_t\,dW_t + dt \implies \mathbb{E}[W_t^2] = t$.

<!--en:cce96e62-->
2. Với $\theta = 3$ và $g^2 = 3$, phân phối dừng là $\mathcal{N}\!\left(0, \frac{g^2}{2\theta}\right) = \mathcal{N}\!\left(0, \frac{1}{2}\right)$.

<!--en:22daccd1-->
3. Sai số mạnh (bậc $1/2$) giảm $4^{1/2} = 2\times$; sai số yếu (bậc $1$) giảm $4^1 = 4\times$.

<!--en:f2569b54-->
::: {.slide title="Tóm tắt: chuyển động Brown, giải tích Itô và SDE"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:6b834c03-->
| Khái niệm | Công thức toán học | Vai trò trong khuếch tán và mô hình ngẫu nhiên |

<!--en:da492180-->
| **Số gia Brown** | $\Delta W = W_{t+\Delta t} - W_t = \sqrt{\Delta t}\,\xi$, $\xi \sim \mathcal{N}(0, 1)$ | Quy luật co giãn duy nhất giữ phương sai hữu hạn khác không $\operatorname{Var}(W_t) = t$ |

<!--en:1fc2436a-->
| **Biến thiên bậc hai** | $\sum_i (\Delta W_i)^2 \to t$ trong $L^2$ $\iff (dW)^2 = dt$ | Khiến số hạng Taylor bậc hai sống sót ở cùng bậc $dt$ |

<!--en:6c90996a-->
| **Tích phân và đẳng cự Itô** | $\mathbb{E}\!\left[\int_0^t H_s\,dW_s\right] = 0$, $\mathbb{E}\!\left[\left(\int_0^t H_s\,dW_s\right)^2\right] = \int_0^t \mathbb{E}[H_s^2]\,ds$ | Đánh giá tại đầu mút trái bảo toàn kỳ vọng bằng không và giúp tính phương sai |

<!--en:99352bae-->
| **Bổ đề Itô** | $d\phi = (\phi_t + f\phi_x + \frac{1}{2}g^2\phi_{xx})\,dt + g\phi_x\,dW$ | Quy tắc dây chuyền ngẫu nhiên; sinh ra toán tử Laplace $\frac{1}{2}g^2\Delta\phi$ trong $\mathbb{R}^d$ |

<!--en:29b4953e-->
| **Hạt nhân OU / VP-SDE** | $X_t \mid X_0 \sim \mathcal{N}(\sqrt{\bar{\alpha}_t}X_0, (1-\bar{\alpha}_t)\mathbf{I})$ ($g^2 = 2\theta$) | Gây nhiễu thuận dạng đóng tiến tới $\mathcal{N}(\mathbf{0}, \mathbf{I})$ chỉ bằng một lần rút mẫu Gauss |

<!--en:7d43962e-->
| **Euler–Maruyama** | $\hat{X}_{n+1} = \hat{X}_n + f\Delta t + g\sqrt{\Delta t}\,\xi_n$ | Bậc mạnh bằng $1$ (nhiễu cộng tính) hoặc $1/2$ (nhiễu nhân tính); bậc yếu luôn bằng $1$ |
