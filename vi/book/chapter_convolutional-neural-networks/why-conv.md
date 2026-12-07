<!--en:de6402d5-->
# Từ tầng kết nối đầy đủ đến tích chập

<!--en:eef99ec7-->
Các perceptron đa tầng của :numref:`chap_perceptrons` trải phẳng mỗi bức ảnh thành một vector số không có thứ tự: cách này phù hợp với dữ liệu dạng bảng, nhưng lãng phí đối với ảnh vì việc trải phẳng vứt bỏ thông tin điểm ảnh nào nằm cạnh điểm ảnh nào. Trên một bức ảnh xám một megapixel ($1000 \times 1000$), ngay cả một tầng ẩn khiêm tốn gồm 1000 đơn vị cũng đòi hỏi $10^6 \times 10^3 = 10^9$ trọng số (4 GB ở định dạng fp32), còn một bản đồ ẩn giữ nguyên độ phân giải đầy đủ cỡ $1000 \times 1000$ đòi hỏi tới $10^{12}$ trọng số. Thế nhưng ảnh tự nhiên hoàn toàn không giống các vector một triệu chiều tùy ý: các điểm ảnh lân cận có tương quan chặt chẽ (*tính cục bộ*), và một đặc trưng thị giác như sợi ria mèo mang cùng một ý nghĩa dù xuất hiện ở bất cứ đâu trong khung hình (*tính đẳng biến tịnh tiến*).

<!--en:9ac408b5-->
Điều gì sẽ xảy ra nếu chúng ta áp đặt trực tiếp hai nguyên lý hình học đó lên một tầng kết nối đầy đủ ánh xạ lưới điểm ảnh 2D sang lưới ẩn 2D? Chỉ riêng tính đẳng biến tịnh tiến đã cắt giảm $10^{12}$ trọng số xuống còn xấp xỉ $4 \times 10^6$, và việc giới hạn mỗi đơn vị ẩn chỉ quan sát một vùng lân cận cục bộ nhỏ tiếp tục rút gọn con số đó xuống chỉ còn vài trăm. Thứ còn trụ lại sau cả hai ràng buộc chính là *tầng tích chập*.

<!--en:11b632d3-->
## Tính đẳng biến và tính bất biến

<!--en:12014b14-->
Trò chơi thiếu nhi "Where's Waldo" (:numref:`img_waldo`) khắc họa đúng thách thức của nhận thức thị giác. Mỗi khung cảnh đông đúc tràn ngập chi tiết gây nhiễu với Waldo ẩn nấp ở một nơi bất ngờ nào đó, nhưng *hình dáng của Waldo* không phụ thuộc vào *nơi anh ta đứng*. Nhờ vậy, chúng ta có thể quét một bộ phát hiện Waldo duy nhất qua khắp bức ảnh, chấm điểm từng mảnh theo mức độ khớp với Waldo bằng đúng một quy tắc tại mọi vị trí. Các quy trình phát hiện vật thể :cite:`Girshick.Donahue.Darrell.ea.2014` và phân vùng ngữ nghĩa :cite:`Long.Shelhamer.Darrell.2015` hiện đại đều được xây dựng trực tiếp trên ý tưởng này.

<!--en:9adfb91b-->
![Bạn có tìm thấy Waldo không (ảnh do William Murphy (Infomatique) cung cấp)?](../img/waldo-football.jpg)

<!--en:78a61406-->
Trực giác này chỉ ra hai nguyên lý định hướng cho các tầng đầu của một mạng thị giác:

<!--en:0d9b406b-->
1. Chúng cần phản ứng hệt nhau trước cùng một mảnh cục bộ bất kể mảnh đó xuất hiện ở đâu, sao cho khi dịch chuyển đầu vào thì đầu ra cũng dịch chuyển đi đúng một lượng tương ứng.

<!--en:57981b65-->
1. Chúng chỉ nên chú ý tới những vùng lân cận cục bộ nhỏ mà không cần bận tâm tới các phần ở xa trong bức ảnh, tức nguyên lý *tính cục bộ* (locality).

<!--en:cff4ba40-->
Các tầng tiếp theo sau đó có thể tổ hợp những phản ứng cục bộ này thành các mẫu ngày càng lớn và trừu tượng hơn, cuối cùng đi tới dự đoán cho toàn bộ bức ảnh.

<!--en:32911ddc-->
Để hình thức hóa nguyên lý thứ nhất, gọi $T_v$ là toán tử dịch chuyển làm tịnh tiến bức ảnh đi một độ lệch $v = (v_1, v_2)$, đưa điểm ảnh $(i, j)$ tới $(i + v_1, j + v_2)$ sao cho $[T_v \mathbf{X}]_{i,j} = [\mathbf{X}]_{i-v_1, j-v_2}$. Một ánh xạ từ ảnh sang ảnh $f$ được gọi là *đẳng biến tịnh tiến* (translation equivariant) nếu dịch chuyển đầu vào làm dịch chuyển đầu ra đi đúng cùng vector đó, trong khi một ánh xạ từ ảnh sang nhãn là *bất biến tịnh tiến* (translation invariant) nếu dịch chuyển đầu vào giữ cho đầu ra hoàn toàn không đổi:

<!--en:a03a79ee-->
:numref:`fig_why_conv_equivariance` minh họa tính đẳng biến tịnh tiến dưới dạng một biểu đồ giao hoán. Ở đây $f$ đối sánh một mẫu nhỏ với từng cửa sổ của bức ảnh, chính là phép toán mà chúng ta sắp suy dẫn. Dịch chuyển trước rồi đối sánh sau tạo ra bản đồ giống hệt như đối sánh trước rồi dịch chuyển sau.

<!--en:4bcbf106-->
![Tính đẳng biến tịnh tiến. Đầu vào chứa một mảnh gồm toàn số một cỡ $2\times 2$, và $f$ so sánh mọi cửa sổ cỡ $2\times 2$ với mảnh đó, nên phản ứng bằng 4 tại nơi cửa sổ phủ trọn mảnh. Dịch chuyển đầu vào đi $v = (3, 2)$ rồi áp dụng $f$ (hàng dưới) cho cùng bản đồ như áp dụng $f$ trước rồi dịch chuyển phản ứng (cột phải).](../img/why-conv-equivariance.svg)

<!--en:62983fa5-->
Hãy chú ý sự phân công rõ ràng: *tính đẳng biến* bảo toàn thông tin mẫu xuất hiện *ở đâu*, trong khi *tính bất biến* loại bỏ vị trí. Một bộ phát hiện Waldo cần có tính đẳng biến để bản đồ điểm số của nó bám theo Waldo khắp khung cảnh; còn việc trả lời câu hỏi có-hoặc-không "Waldo có trong bức ảnh này không?" cần có tính bất biến, đạt được ở bước cuối bằng cách tổng hợp bản đồ đẳng biến trên toàn không gian (chẳng hạn bằng cách lấy giá trị cực đại).

<!--en:173ce326-->
## Ràng buộc trên tầng kết nối đầy đủ

<!--en:687768a8-->
Cả hai ràng buộc đều trở nên hết sức rõ ràng trong không gian một chiều, nơi chúng ta có thể vẽ toàn bộ ma trận trọng số. Hãy xét tín hiệu tám mẫu $x_0, \ldots, x_7$ được một tầng kết nối đầy đủ ánh xạ sang tám đơn vị ẩn, $h_i = u_i + \sum_k W_{i,k} x_k$. Ma trận trọng số cỡ $8 \times 8$ của nó có 64 phần tử độc lập, được biểu diễn trong phần (a) của :numref:`fig_why_conv_weight_sharing`.

<!--en:7c15e517-->
![Trọng số của một tầng tuyến tính ánh xạ tín hiệu một chiều gồm 8 mẫu (các cột) sang 8 đơn vị ẩn (các hàng). Cùng màu biểu thị các trọng số bằng nhau; màu trắng là số không. (a) Kết nối đầy đủ: mọi trọng số đều tự do. (b) Đẳng biến tịnh tiến: trọng số chỉ phụ thuộc vào độ lệch giữa đầu vào và đầu ra, nên ma trận không đổi dọc theo từng đường chéo. (c) Đẳng biến và cục bộ: chỉ các độ lệch $-1$, $0$ và $1$ mới có trọng số khác không.](../img/why-conv-weight-sharing.svg)

<!--en:50da4510-->
Tính đẳng biến tịnh tiến áp đặt điều gì lên $\mathbf{W}$? Tạm bỏ qua các hệ số điều chỉnh (chứng minh bên dưới cho thấy mọi hệ số điều chỉnh đều phải trùng nhau), hãy đưa vào một xung đơn vị có một giá trị 1 duy nhất tại mẫu $k$: tầng sẽ xuất ra cột $k$ của $\mathbf{W}$. Dịch xung đó sang $k + 1$, tầng sẽ xuất ra cột $k + 1$. Tính đẳng biến đòi hỏi cột $k + 1$ phải bằng cột $k$ dịch xuống dưới một hàng, tức là $W_{i+1, k+1} = W_{i, k}$. Hệ quả là $\mathbf{W}$ phải không đổi dọc theo mọi đường chéo (một ma trận *Toeplitz*), như trong phần (b). Mỗi đường chéo ứng với một độ lệch tương đối duy nhất $a = k - i$, thu gọn 64 trọng số tự do xuống chỉ còn 15 (các độ lệch từ $-7$ đến $7$).

<!--en:d1306670-->
Tính cục bộ cắt tỉa gần như toàn bộ 15 trọng số còn lại đó. Việc giới hạn mỗi đơn vị ẩn chỉ nhìn các lân cận trong khoảng cách 1 sẽ triệt tiêu mọi độ lệch nằm ngoài $\{-1, 0, 1\}$, chỉ để lại 3 trọng số dùng chung lặp lại trên mọi hàng ở phần (c). Giờ đây tầng này quét một mẫu nhỏ gồm 3 trọng số qua toàn bộ tín hiệu. Đó chính là toàn bộ phép suy dẫn ở dạng thu nhỏ; việc chuyển sang ảnh 2D đơn giản chỉ là thêm một chỉ số không gian thứ hai.

<!--en:c40f013b-->
Đối với ảnh, cả đầu vào $\mathbf{X}$ lẫn biểu diễn ẩn $\mathbf{H}$ đều là lưới hai chiều, với điểm ảnh đầu vào $[\mathbf{X}]_{k,l}$ tại $(k, l)$ và đơn vị ẩn $[\mathbf{H}]_{i,j}$ tại $(i, j)$. Việc nối mọi đơn vị ẩn với mọi điểm ảnh biến các trọng số thành một tensor bậc bốn $\mathsf{W}$ đi kèm một ma trận hệ số điều chỉnh $\mathbf{U}$:

<!--en:509475b9-->
Vì cả hai ràng buộc đều phụ thuộc vào vị trí *tương đối* của điểm ảnh so với đơn vị ẩn $(i, j)$, chúng ta đánh lại chỉ số theo các độ lệch $a = k - i$ và $b = l - j$, định nghĩa $[\mathsf{V}]_{i, j, a, b} = [\mathsf{W}]_{i, j, i+a, j+b}$:

<!--en:82c1d42a-->
Ở đây $a$ và $b$ trải qua cả các độ lệch dương lẫn âm. Việc đánh lại chỉ số này thuần túy chỉ là đổi cách viết: chúng ta đơn giản đọc $\mathsf{W}$ dọc theo các đường chéo của nó mà chưa hề giảm số lượng tham số. Trên một bức ảnh cỡ $1000 \times 1000$ ánh xạ sang lưới ẩn cỡ $1000 \times 1000$, riêng tầng đơn lẻ này vẫn đòi hỏi tới $10^6 \times 10^6 = 10^{12}$ trọng số.

<!--en:c60a638e-->
### Tính đẳng biến tịnh tiến

<!--en:4b50c132-->
Giống hệt như trong không gian một chiều, một tầng có dạng :eqref:`eq_mlp_fourth_order` là đẳng biến tịnh tiến khi và chỉ khi các trọng số và hệ số điều chỉnh của nó độc lập với vị trí $(i, j)$. Việc kiểm tra rằng trọng số dùng chung suy ra tính đẳng biến chỉ mất một dòng; chiều đảo mới là điều khiến phép tích chập trở nên tất yếu, bởi tính đẳng biến không chừa lại bất kỳ lựa chọn tuyến tính nào khác.

<!--en:4758f4ad-->
Để xử lý viền khung một cách gọn gàng (nơi phép dịch đẩy các điểm ảnh ra khỏi mép khung hữu hạn), chúng ta nhúng bức ảnh lên một lưới vô hạn được đệm các số không bên ngoài miền giá trị khác không của nó để không có thông tin nào rời khỏi lưới. Trên các bức ảnh hữu hạn, tính đẳng biến đúng nghiêm ngặt khi ở xa các viền, một chi tiết mà ta sẽ giải quyết trong :numref:`sec_padding`.

<!--en:227468d0-->
**Mệnh đề.** Giả sử đầu vào (chỉ có hữu hạn điểm ảnh khác không) và biểu diễn ẩn nằm trên lưới vô hạn. Tầng :eqref:`eq_mlp_fourth_order` đẳng biến tịnh tiến với mọi độ dịch $v$ khi và chỉ khi tồn tại một số vô hướng $u$ và một ma trận $\mathbf{K}$ sao cho $[\mathbf{U}]_{i,j} = u$ và $[\mathsf{V}]_{i,j,a,b} = [\mathbf{K}]_{a,b}$ với mọi $i, j, a, b$.

<!--en:80c83d83-->
**Chứng minh.** Nếu cả trọng số lẫn hệ số điều chỉnh đều không phụ thuộc vào $(i, j)$, thì việc dịch đầu vào đi $v$ sẽ trực tiếp làm dịch đầu ra đi $v$:

<!--en:df55eda6-->
Ngược lại, giả sử tầng có tính đẳng biến. Bức ảnh gồm toàn số không bất biến dưới mọi phép dịch và ánh xạ thành $\mathbf{U}$, buộc $\mathbf{U} = T_v \mathbf{U}$ với mọi $v$, nên hệ số điều chỉnh phải là hằng số $u$. Trừ $u$ ở cả hai vế cho thấy riêng phần tuyến tính cũng có tính đẳng biến. Đưa vào một bức ảnh có một giá trị 1 duy nhất tại $(k, l)$ và bằng không ở mọi nơi khác: phản ứng của nó tại $(i, j)$ là $[\mathsf{W}]_{i,j,k,l}$. Dịch xung đó đi $v$ sẽ đưa nó tới $(k + v_1, l + v_2)$, và tính đẳng biến đòi hỏi $[\mathsf{W}]_{i, j, k+v_1, l+v_2} = [\mathsf{W}]_{i-v_1, j-v_2, k, l}$. Đặt $(k, l) = (a, b)$ và $v = (i, j)$ ta được $[\mathsf{V}]_{i,j,a,b} = [\mathsf{W}]_{i,j,i+a,j+b} = [\mathsf{W}]_{0,0,a,b}$, không phụ thuộc vào $(i, j)$. $\blacksquare$

<!--en:159b4f9b-->
Tóm lại, việc thăm dò tầng bằng một điểm ảnh sáng duy nhất buộc mọi vị trí phải chia sẻ đúng cùng các trọng số, thu gọn tầng về dạng

<!--en:f4f8e981-->
Mỗi đơn vị ẩn giờ đây áp dụng cùng một mẫu $\mathbf{K}$ đặt tâm ngay tại tọa độ của chính nó. Trên một bức ảnh cỡ $1000 \times 1000$ được đệm số không, chỉ các độ lệch $a, b \in [-999, 999]$ mới chạm tới điểm ảnh khác không, cắt giảm $10^{12}$ trọng số xuống còn $1999^2 \approx 4 \times 10^6$.

<!--en:5d2de8a7-->
### Tính cục bộ

<!--en:c55c08b0-->
Bốn triệu trọng số cho một bộ lọc đơn lẻ vẫn là quá nhiều, và phần lớn số trọng số đó lại nối một đơn vị ẩn với các điểm ảnh ở tận phía bên kia bức ảnh. Việc áp đặt *tính cục bộ* (yêu cầu $[\mathbf{H}]_{i,j}$ chỉ phụ thuộc vào các điểm ảnh trong phạm vi khoảng cách $\Delta$ dọc theo mỗi trục) sẽ đặt $[\mathbf{K}]_{a, b} = 0$ bất cứ khi nào $|a| > \Delta$ hoặc $|b| > \Delta$, cho ta

<!--en:76bc2a3e-->
Mỗi đơn vị ẩn giờ đây tính một tổng có trọng số trên cửa sổ cục bộ cỡ $(2\Delta+1) \times (2\Delta+1)$ đặt tâm tại $(i, j)$, chỉ dùng $(2\Delta+1)^2$ trọng số dùng chung và một hệ số điều chỉnh: 9 trọng số ứng với $\Delta = 1$ (cửa sổ cỡ $3 \times 3$), hoặc 121 trọng số ứng với $\Delta = 5$. Vì $\Delta$ thường nhỏ hơn nhiều so với 10, chỉ vài chục hoặc vài trăm trọng số đã thay thế được $4 \times 10^6$ trọng số mà vẫn bảo toàn độ phân giải không gian đầy đủ của bản đồ ẩn.

<!--en:cc0521a8-->
:eqref:`eq_conv-layer` định nghĩa một *tầng tích chập*, khối xây dựng cơ bản của *mạng nơ-ron tích chập* (CNN). Ma trận dùng chung $\mathbf{K}$ được gọi là *hạt nhân* (convolution kernel) hay *bộ lọc* (filter). Những công trình tiên phong sớm nhất về chia sẻ trọng số theo không gian và thời gian bao gồm mạng nơ-ron trễ thời gian cho nhận dạng tiếng nói :cite:`Waibel.Hanazawa.Hinton.ea.1989` và các mạng bất biến dịch chuyển của :citet:`Zhang.ea.1988`.

<!--en:1eac75f5-->
Điểm mấu chốt là số lượng tham số giảm mạnh từ $10^{12}$ xuống $(2\Delta + 1)^2$ nhờ thu hẹp lớp giả thuyết về các ánh xạ cục bộ và đẳng biến tịnh tiến. *Thiên kiến quy nạp* tích hợp sẵn này (:numref:`sec_generalization_deep`) cải thiện vượt bậc hiệu quả mẫu mỗi khi các đặc trưng mang tính cục bộ và độc lập vị trí (chẳng hạn như biên và kết cấu bề mặt), dù một tầng đơn lẻ không thể phân biệt các mảnh giống hệt nhau chỉ dựa vào vị trí tuyệt đối (ví dụ con mắt gần phía trên ảnh hộ chiếu so với lỗ mũi ở phía dưới). Việc xếp chồng nhiều tầng kèm các hàm phi tuyến cho phép các đơn vị ở tầng sâu tích hợp ngữ cảnh trên những vùng ngày càng rộng hơn.

<!--en:e5caaa8c-->
## Tích chập và tương quan chéo

<!--en:2685cbd7-->
Nói một cách chặt chẽ, tên gọi "tích chập" trong học sâu hơi lệch so với thuật ngữ gốc. Trong toán học, phép *tích chập* rời rạc của hai hàm 1D là $(f * g)(i) = \sum_a f(a) g(i-a)$ (với dạng tích phân trên $\mathbb{R}^d$), đo mức độ chồng lấp giữa $f$ và một bản sao *đã lật* rồi dịch chuyển của $g$. Trong không gian hai chiều,

<!--en:6d41e24f-->
Hãy so sánh biểu thức này với :eqref:`eq_conv-layer`, nơi $\mathbf{X}$ được đánh chỉ số tại $(i + a, j + b)$ thay vì $(i - a, j - b)$. Thay $-a$ cho $a$ và $-b$ cho $b$ cho thấy :eqref:`eq_conv-layer` chính là phép tích chập toán học của $\mathbf{X}$ với hạt nhân đã lật $[\mathbf{K}']_{a,b} = [\mathbf{K}]_{-a,-b}$:

<!--en:dc12f185-->
Phép lật đảo ngược hạt nhân dọc theo cả hai trục, sao cho trọng số ở góc trên bên trái trở thành trọng số ở góc dưới bên phải (:numref:`fig_conv_flipped_kernel`).

<!--en:80c9ec72-->
![Một hạt nhân $\mathbf{K}$ cỡ $3 \times 3$ và bản sao đã lật $\mathbf{K}'$ của nó, với các hàng và cột được đánh chỉ số theo độ lệch $a$ và $b$. Phép lật đảo ngược cả hai trục: hai trọng số tô bóng di chuyển từ độ lệch $(-1, -1)$ và $(-1, 0)$ sang $(1, 1)$ và $(1, 0)$. Tương quan chéo với $\mathbf{K}$ chính là tích chập với $\mathbf{K}'$.](../img/conv-flipped-kernel.svg)

<!--en:5ee1bcc7-->
Phép toán không lật có tên gọi chuẩn xác là *tương quan chéo* (cross-correlation). Vì các hạt nhân CNN được học từ dữ liệu, sự phân biệt này không ảnh hưởng gì tới năng lực biểu diễn: một tầng lấy tương quan chéo với $\mathbf{K}$ học đúng cùng họ hàm như tầng lấy tích chập với $\mathbf{K}'$. Các framework học sâu tính tương quan chéo và gọi đó là tích chập, và chúng ta cũng tuân theo quy ước tiêu chuẩn này xuyên suốt cuốn sách.

<!--en:a2c36647-->
## Kênh

<!--en:2da7a27a-->
Cho đến nay chúng ta mới coi cả đầu vào lẫn bản đồ ẩn là các lưới ảnh xám đơn lẻ. Ảnh màu thực tế có ba giá trị cường độ tại mỗi điểm ảnh (đỏ, lục và lam), nên một bức ảnh là tensor bậc ba $\mathsf{X}$ có kích thước $3 \times \textrm{height} \times \textrm{width}$ với các phần tử $[\mathsf{X}]_{c,i,j}$. Trục *kênh* (channel) đứng đầu gắn một vector đặc trưng vào từng điểm ảnh không gian, và hạt nhân lấy tổng trên cả cửa sổ không gian cục bộ lẫn toàn bộ các kênh đầu vào.

<!--en:054e1f79-->
Quan trọng không kém, một hạt nhân đơn lẻ chỉ tạo ra một bản đồ phản ứng duy nhất (như bản đồ điểm số tìm Waldo trong :numref:`fig_waldo_mask`), chỉ nắm bắt được một mẫu thị giác. Các biểu diễn thị giác phong phú đòi hỏi phát hiện song song nhiều mẫu (các biên có hướng, góc, tương phản màu sắc, kết cấu bề mặt), nên biểu diễn ẩn $\mathsf{H}$ cũng trở thành một tensor bậc ba xếp chồng dọc theo trục *kênh đầu ra*. Mỗi kênh đầu ra $o$ có lát cắt hạt nhân học được và hệ số điều chỉnh $u_o$ của riêng nó, biến $\mathsf{K}$ thành một tensor bậc bốn:

<!--en:65beb6c1-->
Ở đây $c$ đánh chỉ số các kênh đầu vào và $o$ đánh chỉ số các kênh đầu ra; chúng ta giữ quy ước kênh đầu ra đứng trước kênh đầu vào này xuyên suốt cả chương. Vì mỗi kênh đầu ra ánh xạ vị trí nơi một đặc trưng học được cụ thể xuất hiện trên lưới, các kênh ẩn còn được gọi là *bản đồ đặc trưng* (feature map), và toàn bộ chồng kênh đó được đưa vào tầng tiếp theo. Với $c_\textrm{i}$ kênh đầu vào và $c_\textrm{o}$ kênh đầu ra, tầng tích chập cần $(2\Delta+1)^2 c_\textrm{i} c_\textrm{o}$ trọng số và $c_\textrm{o}$ hệ số điều chỉnh. Do đó, một tầng cỡ $3 \times 3$ ánh xạ ảnh RGB sang 64 bản đồ đặc trưng chỉ có $9 \cdot 3 \cdot 64 + 64 = 1{,}792$ tham số, hoàn toàn độc lập với độ phân giải của bức ảnh.

<!--en:be185e73-->
![Bộ phát hiện Waldo: phản ứng của hạt nhân khớp với Waldo đạt đỉnh ngay tại vị trí của anh ta (ảnh do William Murphy (Infomatique) cung cấp).](../img/waldo-mask.jpg)

<!--en:daa61dce-->
Không có bước nào trong phép suy dẫn này bị bó buộc vào không gian hai chiều: đúng cùng lập luận đó mang lại phép tích chập 1D trượt qua các mẫu âm thanh hoặc chuỗi token văn bản, và phép tích chập 3D trượt qua các khung hình video hoặc ảnh chụp y khoa dạng khối.

<!--en:904f7cf3-->
:eqref:`eq_conv-layer-channels` là nền tảng cho phần còn lại của chương này. Vì chúng ta suy dẫn nó trên lưới vô hạn lý tưởng hóa, vẫn còn ba vấn đề thực tiễn cần giải quyết: xử lý viền ảnh hữu hạn, mở rộng phạm vi bức ảnh mà các đơn vị ở tầng sâu có thể quan sát, và tổng hợp các bản đồ đặc trưng không gian thành một quyết định duy nhất ở cấp độ toàn ảnh (chẳng hạn liệu Waldo có xuất hiện ở *bất kỳ đâu* trong khung cảnh hay không). Tuy nhiên, trước hết ta sẽ hiện thực hóa :eqref:`eq_conv-layer` bằng mã nguồn.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:e36b09e5-->
Việc trải phẳng một bức ảnh thành vector phi cấu trúc khiến các tầng kết nối đầy đủ phình to tới mức bất khả thi ($10^{12}$ trọng số để ánh xạ ảnh một megapixel sang lưới ẩn cùng kích thước). Hai giả định tự nhiên về ảnh giúp thu gọn con số đó xuống chỉ còn vài trăm: *tính đẳng biến tịnh tiến* buộc mọi vị trí không gian phải chia sẻ chung một hạt nhân (như đã chứng minh trên lưới vô hạn), và *tính cục bộ* giới hạn hạt nhân đó trong một cửa sổ nhỏ. Tầng thu được thực hiện phép tương quan chéo (được gọi phổ biến là tích chập trong học sâu), đồng thời việc xếp chồng nhiều kênh đầu vào và đầu ra cho phép một tầng đơn lẻ phát hiện đồng thời nhiều mẫu thị giác trong khi giữ số lượng tham số độc lập với kích thước ảnh. Những lợi ích đó bắt nguồn trực tiếp từ thiên kiến quy nạp: tầng tích chập đánh đổi khả năng biểu diễn các ánh xạ phụ thuộc vị trí tùy ý để lấy năng lực khái quát hóa mạnh mẽ trên dữ liệu có cấu trúc không gian.

<!--en:2294243a-->
## Bài tập

<!--en:994fc53e-->
1. **Chia sẻ trọng số trên vòng tuần hoàn.** Hãy lặp lại lập luận của :numref:`fig_why_conv_weight_sharing` cho một tín hiệu gồm bốn mẫu trên lưới tuần hoàn, nơi mẫu đứng ngay sau mẫu cuối cùng quay vòng lại thành mẫu đầu tiên, sao cho phép dịch không làm mất thông tin nào.
    1. Hãy lần lượt đưa vào tầng một giá trị 1 duy nhất tại từng mẫu và viết ra ma trận trọng số cỡ $4 \times 4$ của một tầng đẳng biến tịnh tiến. Ma trận này có bao nhiêu trọng số tự do? Hãy so sánh với $2 \cdot 4 - 1 = 7$ độ lệch của bốn mẫu được bao quanh bởi các số không.
    1. Hãy áp đặt tính cục bộ với các độ lệch $-1$, $0$ và $1$. Những phần tử nào của ma trận khác không, và những phần tử nào trong số đó không có phần tử tương ứng trong phần (c) của hình vẽ?

<!--en:21deb4f8-->
2. **Tính giao hoán của tích chập.**
    1. Hãy chứng minh rằng phép tích chập ở :eqref:`eq_2d-conv-discrete` có tính giao hoán, tức là $f * g = g * f$.
    1. Hãy định nghĩa phép tương quan chéo $(f \star g)(i, j) = \sum_a \sum_b f(i+a, j+b)\, g(a, b)$, tức phép toán của :eqref:`eq_conv-layer` với đầu vào $f$ và hạt nhân $g$. Hãy biểu diễn $(g \star f)(i, j)$ thông qua các giá trị của $f \star g$, và từ biểu thức đó kết luận xem tương quan chéo có tính giao hoán hay không.

<!--en:7773c061-->
3. **Tích chập cho âm thanh.** Dữ liệu âm thanh thường được biểu diễn dưới dạng một chuỗi mẫu một chiều.
    1. Hãy suy dẫn dạng tương tự một chiều của :eqref:`eq_conv-layer`.
    1. Hãy nêu một tác vụ âm thanh mà ở đó một tầng cục bộ và đẳng biến tịnh tiến theo thời gian là lựa chọn phù hợp, cùng một tác vụ mà ở đó nó không phù hợp. Hãy giải thích cho từng lựa chọn.
    1. Ảnh phổ biểu diễn một bản ghi âm dưới dạng mảng hai chiều có hai trục là thời gian và tần số, với tần số theo thang tuyến tính đơn vị hertz. Với mỗi trục, hãy cho biết liệu tính đẳng biến tịnh tiến có phải là giả định hợp lý hay không, và giải thích câu trả lời dựa trên tác động của phép dịch dọc theo trục đó đối với âm thanh. Sau đó hãy trả lời cùng câu hỏi cho trục tần số theo thang logarit.

<!--en:68319090-->
4. **Tính đẳng biến so với tính bất biến.** Một bộ phân loại tích chập tính các bản đồ đặc trưng $h(\mathsf{X})$ bằng các tầng xếp chồng dạng :eqref:`eq_conv-layer-channels` xen kẽ các hàm phi tuyến ở giữa, rồi đưa ra dự đoán $g(h(\mathsf{X}))$ thông qua một đầu phân loại $g$.
    1. Giả sử làm việc trên lưới tuần hoàn, nơi cột đứng sau cột cuối cùng quay vòng lại thành cột đầu tiên; trên lưới đó, $h$ có tính đẳng biến tịnh tiến theo lập luận của mệnh đề. Giả sử $g$ lấy trung bình từng kênh của $h(\mathsf{X})$ trên mọi vị trí. Sử dụng :eqref:`eq_equivariance_invariance`, hãy chỉ ra rằng dự đoán cuối cùng có tính bất biến tịnh tiến.
    1. Một bức ảnh hiển thị một chữ số duy nhất nằm trong một trong chín ô của lưới cỡ $3 \times 3$, và tác vụ đặt ra là chỉ ra tên ô đó. Hãy giải thích vì sao bộ phân loại ở ý thứ nhất không thể giải được tác vụ này. Hãy mô tả một đầu phân loại $g$ giải được tác vụ đó từ cùng các bản đồ đặc trưng $h(\mathsf{X})$.

<!--en:a755c6d5-->
5. **Tính đẳng biến quay.** ● Mệnh đề trong mục này đã suy dẫn cơ chế chia sẻ trọng số từ tính đẳng biến đối với phép dịch. Hãy đặt câu hỏi tương tự cho phép quay. Trên lưới vô hạn của mệnh đề, gọi $R$ là phép quay bức ảnh đi $90^\circ$ quanh gốc tọa độ, $[R\mathbf{X}]_{i,j} = [\mathbf{X}]_{-j,i}$.
    1. Hãy chứng minh rằng tầng tích chập :eqref:`eq_conv-layer` thỏa mãn $f(R\mathbf{X}) = R f(\mathbf{X})$ với mọi ảnh $\mathbf{X}$ khi và chỉ khi $[\mathbf{K}]_{a,b} = [\mathbf{K}]_{-b,a}$ với mọi độ lệch $(a, b)$.
    1. Với $\Delta = 1$, một hạt nhân như vậy có bao nhiêu trọng số tự do? Hãy chỉ ra rằng phản ứng của nó trước một bức ảnh không đổi khi bức ảnh được quay $90^\circ$ quanh điểm ảnh đang xét, khiến nó không thể phân biệt biên dọc với biên ngang.
    1. Thay vì ràng buộc một hạt nhân duy nhất, hãy dùng bốn kênh đầu ra có hạt nhân là bản sao của một hạt nhân không ràng buộc $\mathbf{K}$, được quay lần lượt các góc $0^\circ$, $90^\circ$, $180^\circ$ và $270^\circ$. Hãy chứng minh rằng khi quay đầu vào, mọi bản đồ đầu ra đều quay theo đồng thời bốn kênh hoán vị vòng quanh với nhau. Tầng này giữ lại được thông tin gì mà hạt nhân bị ràng buộc ở ý đầu tiên đánh mất?

<!--en:ad409fba-->
[Thảo luận](https://d2l.discourse.group/t/64)

<!--en:23eb38f8-->
Từ tầng kết nối đầy đủ đến tích chập<br>**tính đẳng biến tịnh tiến · tính cục bộ · chia sẻ trọng số · tương quan chéo · kênh**

<!--en:3b89280e-->
::: {.slide title="Vì sao các tầng kết nối đầy đủ thất bại trên ảnh độ phân giải cao"}

<!--en:c1155a99-->
[Nút thắt mở rộng quy mô]{.kicker}

<!--en:3a97f384-->
- **Bùng nổ bậc hai khi nối toàn bộ:** Ánh xạ ảnh cỡ $1000 \times 1000$ sang lưới ẩn cùng kích thước cần $10^{12}$ trọng số (**4 TB** với ảnh xám, **36 TB** với ảnh RGB).

<!--en:87917efb-->
- **Ngay cả phép chiếu hẹp cũng thất bại:** Chiếu một khung hình RGB 1MP xuống chỉ 300 đơn vị ẩn đã đòi hỏi $9 \times 10^8$ trọng số (**3.6 GB**).

<!--en:a642b4ad-->
- **Nguyên nhân gốc rễ:** Các tầng kết nối đầy đủ gán trọng số riêng cho từng cặp tọa độ đầu vào–đầu ra và bỏ qua quan hệ lân cận không gian 2D.

<!--en:aae17c5f-->
::: {.slide title="Nhận thức thị giác dựa trên hai đối xứng không gian"}

<!--en:50ccdc3d-->
[Trực giác từ trò chơi tìm Waldo]{.kicker}

<!--en:5183f8a0-->
Việc tìm kiếm một mẫu mục tiêu trong khung cảnh thị giác rối rắm minh họa hai nguyên lý hình học chi phối các tầng thị giác đầu tiên:

<!--en:51cf2a23-->
- **Hình dáng độc lập với vị trí:** Diện mạo của Waldo không phụ thuộc vào nơi anh ta đứng, nên một mẫu cục bộ duy nhất có thể quét qua mọi mảnh của khung cảnh.

<!--en:fa9adf73-->
- **Tính đẳng biến tịnh tiến:** Dịch chuyển ảnh đầu vào làm dịch chuyển bản đồ phản ứng của bộ phát hiện đi đúng cùng một độ lệch.

<!--en:33378b1f-->
- **Tính cục bộ:** Các bộ phát hiện đặc trưng ở tầng đầu chỉ cần kiểm tra vùng lân cận nhỏ quanh mỗi điểm ảnh, nhường việc tổng hợp ngữ cảnh toàn cục cho các tầng sâu hơn.

<!--en:cc3cedc3-->
::: {.slide title="Tính đẳng biến tịnh tiến so với tính bất biến tịnh tiến"}

<!--en:00a942ee-->
[Hình thức hóa các đối xứng không gian]{.kicker}

<!--en:6794dc13-->
- **Toán tử dịch chuyển $T_v$:** Tịnh tiến ảnh đi $v = (v_1, v_2)$ sao cho $[T_v \mathbf{X}]_{i,j} = [\mathbf{X}]_{i-v_1, j-v_2}$.

<!--en:05db6145-->
- **Tính đẳng biến ($f(T_v \mathbf{X}) = T_v f(\mathbf{X})$):** Bản đồ đặc trưng dịch chuyển cùng đầu vào, bảo toàn thông tin *vị trí* xuất hiện của mẫu để định vị.

<!--en:20bc109d-->
- **Tính bất biến ($f(T_v \mathbf{X}) = f(\mathbf{X})$):** Các bộ phân loại toàn ảnh gộp các bản đồ đẳng biến trên không gian để nhãn cuối cùng độc lập với dịch chuyển.

<!--en:0a7c2355-->
::: {.slide title="Tính đẳng biến dưới dạng biểu đồ giao hoán"}

<!--en:8b462a97-->
[Dịch trước lọc sau bằng lọc trước dịch sau]{.kicker}

<!--en:b2560476-->
Khi $f$ chấm điểm mọi cửa sổ cỡ $2 \times 2$ so với mảnh gồm toàn số một cỡ $2 \times 2$, cả hai đường đi trên biểu đồ đều tạo ra lưới đầu ra giống hệt nhau:

<!--en:a41b1c52-->
**Bất biến giao hoán:** Dịch chuyển đầu vào đi $v = (3, 2)$ rồi áp dụng bộ lọc $f$ (đường dưới) cho ra bản đồ phản ứng giống hệt như áp dụng $f$ trước rồi dịch chuyển đầu ra đi $v$ (đường bên phải).

<!--en:bcda1502-->
::: {.slide title="Trực giác 1D: từ 64 trọng số xuống 15, rồi xuống 3"}

<!--en:5df8652b-->
[Cấu trúc Toeplitz và tính cục bộ trong 1D]{.kicker}

<!--en:8371d424-->
Trên tín hiệu 1D gồm 8 mẫu được ánh xạ sang 8 đơn vị ẩn ($h_i = u_i + \sum_k W_{i,k} x_k$), mỗi ràng buộc hình học lại cắt tỉa bớt ma trận trọng số $\mathbf{W}$ cỡ $8 \times 8$:

<!--en:9fc3fee7-->
- **(a) Kết nối đầy đủ (64 trọng số):** Mọi phần tử $W_{i,k}$ đều độc lập.

<!--en:f27032e2-->
- **(b) Đẳng biến / Toeplitz (15 trọng số):** Dịch một xung đơn vị tại $k$ sang $k+1$ làm dịch đầu ra xuống một hàng ($W_{i+1,k+1} = W_{i,k}$), khiến $\mathbf{W}$ không đổi dọc theo từng đường chéo $a = k - i \in \{-7,\dots,7\}$.

<!--en:19279bc2-->
- **(c) Đẳng biến + cục bộ (3 trọng số):** Giới hạn mỗi đơn vị chỉ nhìn các lân cận trong khoảng cách $\Delta = 1$ sẽ triệt tiêu mọi đường chéo có $|a| > 1$, chỉ để lại một hạt nhân 3 điểm quét qua mọi hàng.

<!--en:80c82f1a-->
::: {.slide title="Đánh lại chỉ số tầng kết nối đầy đủ 2D theo độ lệch tương đối"}

<!--en:b43a1599-->
[Từ tensor trọng số 4D sang các độ lệch không gian]{.kicker}

<!--en:a1a9adfb-->
- **Đổi biến:** Thay độ lệch tương đối $(a, b) = (k - i, l - j)$ và định nghĩa $[\mathsf{V}]_{i, j, a, b} = [\mathsf{W}]_{i, j, i+a, j+b}$.

<!--en:7f68aafc-->
- **Chưa giảm tham số:** Việc đánh lại chỉ số chỉ đơn thuần đọc $\mathsf{W}$ dọc theo các đường chéo không gian (vẫn là $10^{12}$ trọng số tự do cho tới khi bỏ sự phụ thuộc vào $(i,j)$).

<!--en:20da5483-->
::: {.slide title="Mệnh đề: chia sẻ trọng số suy ra tính đẳng biến"}

<!--en:6ad2acb3-->
[Chứng minh điều kiện đủ trên lưới vô hạn]{.kicker}

<!--en:786a2fa5-->
- **Lưới vô hạn đệm số không:** Đảm bảo các phép dịch không bao giờ cắt mất điểm ảnh khác không tại viền khung hữu hạn.

<!--en:d019a06a-->
- **Điều kiện đủ:** Ràng buộc $[\mathbf{U}]_{i,j} = u$ và $[\mathsf{V}]_{i,j,a,b} = [\mathbf{K}]_{a,b}$ giúp $f$ giao hoán với mọi phép dịch $T_v$.

<!--en:30b86525-->
::: {.slide title="Chứng minh chiều đảo: tính đẳng biến buộc phải chia sẻ trọng số"}

<!--en:a1745b09-->
[Chứng minh điều kiện cần qua thăm dò bằng xung đơn vị]{.kicker}

<!--en:f574c4a1-->
- **1. Hệ số điều chỉnh hằng:** $T_v \mathbf{0} = \mathbf{0} \implies \mathbf{U} = T_v \mathbf{U}$, do đó $[\mathbf{U}]_{i,j} = u$.

<!--en:46b9cb0b-->
- **2. Thăm dò bằng xung:** Đưa một giá trị $1$ duy nhất tại $(k,l)$ và dịch đi $v = (i,j)$ buộc $[\mathsf{V}]_{i,j,a,b} = [\mathsf{W}]_{0,0,a,b} \equiv [\mathbf{K}]_{a,b}$.

<!--en:15bdabe2-->
- **Định lý đẳng biến:** Tầng tuyến tính giao hoán với các phép dịch $\iff$ nó dùng chung một hạt nhân $\mathbf{K}$ và hệ số điều chỉnh vô hướng $u$ ($10^{12} \to 4 \times 10^6$ trọng số).

<!--en:f2e54e5e-->
::: {.slide title="Áp đặt tính cục bộ tạo ra tầng tích chập"}

<!--en:531bb03c-->
[Cắt tỉa các độ lệch ở xa về cửa sổ cỡ $(2\Delta+1) \times (2\Delta+1)$]{.kicker}

<!--en:962baced-->
- **Cửa sổ cục bộ $|a|, |b| \le \Delta$:** Triệt tiêu các độ lệch ở xa để mỗi đơn vị chỉ kiểm tra vùng lân cận cỡ $(2\Delta+1) \times (2\Delta+1)$.

<!--en:c8865c5f-->
- **Thu gọn 11 bậc độ lớn:** Với $\Delta = 1$ (hạt nhân cỡ $3 \times 3$), $10^{12}$ trọng số (**4 TB**) co lại chỉ còn **9 trọng số dùng chung** (**36 B**).

<!--en:10e6b66f-->
::: {.slide title="Thiên kiến quy nạp: hiệu quả mẫu so với năng lực biểu diễn"}

<!--en:096cde0b-->
[Những gì đạt được và những gì đánh đổi]{.kicker}

<!--en:5902303e-->
- **Hiệu quả mẫu:** Tổng hợp bằng chứng trên toàn bộ $H \times W$ vị trí giúp ngăn quá khớp trên các cấu trúc thị giác cục bộ, đẳng biến dịch chuyển.

<!--en:35076420-->
- **Điểm mù của một tầng đơn lẻ:** Trọng số ràng buộc chung không thể phân biệt các mảnh cục bộ giống hệt nhau chỉ qua vị trí tuyệt đối (ví dụ con mắt so với lỗ mũi).

<!--en:3060526f-->
- **Khôi phục qua chiều sâu:** Xếp chồng nhiều tầng kèm hàm phi tuyến giúp mở rộng vùng tiếp nhận để nắm bắt bố cục toàn vật thể.

<!--en:17ef3020-->
::: {.slide title="Tích chập toán học so với tương quan chéo"}

<!--en:e31fd85a-->
[Vì sao các thư viện học sâu bỏ qua bước lật hạt nhân]{.kicker}

<!--en:d171eefe-->
- **Quy ước dấu:** Tích chập toán học dùng $(i-a, j-b)$; tương quan chéo dùng $(i+a, j+b)$.

<!--en:1e766698-->
- **Cùng lớp giả thuyết:** Vì $[\mathbf{K}']_{a,b} = [\mathbf{K}]_{-a,-b}$ chỉ là phép lật 180° của các trọng số học được, các framework lập trình tương quan chéo và gọi đó là tầng tích chập.

<!--en:21c579c9-->
::: {.slide title="Từ lưới ảnh xám sang tensor kênh 3D"}

<!--en:b139de3c-->
[Đầu vào đa kênh và các bản đồ đặc trưng]{.kicker}

<!--en:8e9fdf8c-->
Ảnh thực tế mang nhiều giá trị tại mỗi điểm ảnh (ví dụ đỏ, lục, lam), và các tầng ẩn phải phát hiện song song hàng chục mẫu thị giác khác nhau:

<!--en:a13814a6-->
- **Tensor đầu vào $\mathsf{X} \in \mathbb{R}^{c_\textrm{i} \times H \times W}$:** Gắn một vector $c_\textrm{i}$ chiều vào từng điểm ảnh không gian $(i, j)$ ($c_\textrm{i} = 3$ với ảnh RGB).

<!--en:d78a6236-->
- **Giới hạn của một kênh đơn lẻ:** Một hạt nhân chỉ tạo ra một bản đồ điểm số duy nhất (như bản đồ kích hoạt tìm Waldo đơn lẻ ở bên phải).

<!--en:a19d9807-->
- **Tensor đầu ra $\mathsf{H} \in \mathbb{R}^{c_\textrm{o} \times H \times W}$:** Xếp chồng $c_\textrm{o}$ **bản đồ đặc trưng** song song, mỗi bản đồ phát hiện một mẫu học được khác nhau (biên có hướng, tương phản màu sắc, kết cấu bề mặt).

<!--en:be6bd6b3-->
::: {.slide title="Hạt nhân 4D và số lượng tham số"}

<!--en:0a4cbd46-->
[Kết nối kênh toàn bộ kết hợp chia sẻ trọng số không gian]{.kicker}

<!--en:e8a33ab5-->
- **Hạt nhân 4D $\mathsf{K} \in \mathbb{R}^{c_\textrm{o} \times c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}}$:** Tổng số tham số $= c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$.

<!--en:b7d8816e-->
- **Độc lập với độ phân giải:** Một tầng cỡ $3 \times 3$ ánh xạ từ RGB sang 64 kênh dùng đúng $1{,}792$ tham số trên cả ảnh cỡ $28 \times 28$ lẫn ảnh cỡ $4000 \times 4000$.

<!--en:4ea517b7-->
::: {.slide title="Tích chập vượt ra ngoài ảnh 2D: 1D, 2D và 3D"}

<!--en:6e5465b7-->
[Cùng một nguyên lý đối xứng trên nhiều phương thức dữ liệu]{.kicker}

<!--en:978fc8f2-->
- **Lưới 1D, 2D và 3D:** Tính đẳng biến cộng với tính cục bộ dẫn tới tích chập 1D theo thời gian $(c_\textrm{i}, T)$, 2D trên ảnh $(c_\textrm{i}, H, W)$ và 3D trên video hoặc dữ liệu khối $(c_\textrm{i}, D, H, W)$.

<!--en:773ee4fb-->
- **Khi tính đẳng biến bị phá vỡ:** Trên ảnh phổ có trục Hz tuyến tính, việc dịch tần số làm thay đổi các tỷ số hài, đòi hỏi phải chuyển sang trục tần số logarit (mel) trước khi áp dụng tích chập 2D.

<!--en:a4a422e7-->
::: {.slide title="Kiểm tra khái niệm: suy dẫn và đếm tham số tích chập"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:e09e9983-->
Hãy giải ba câu hỏi sau từ các nguyên lý cơ bản:

<!--en:ee05fe7a-->
1. **Sự thu gọn trọng số trên lưới 28×28:** Trên một ảnh một kênh cỡ $28 \times 28$ ánh xạ sang lưới cỡ $28 \times 28$, một tầng kết nối đầy đủ có bao nhiêu trọng số, bao nhiêu trọng số còn lại sau khi áp đặt tính đẳng biến tịnh tiến (đệm số không bên ngoài khung hình), và bao nhiêu trọng số còn lại với cửa sổ cục bộ cỡ $5 \times 5$ ($\Delta = 2$)?

<!--en:80e529a3-->
2. **Độ phân giải so với số tham số:** Một tầng cỡ $3 \times 3$ ánh xạ từ $c_\textrm{i}=3$ sang $c_\textrm{o}=64$ kênh. Tầng này có bao nhiêu tham số trên ảnh cỡ $224 \times 224$ so với trên ảnh cỡ $1024 \times 1024$? Hãy so sánh với $200{,}704$ trọng số ở tầng đầu tiên của mô hình MLP cho Fashion-MNIST ($784 \to 256$).

<!--en:dcfaf507-->
3. **Vòng biên tuần hoàn:** Trên một vòng tuần hoàn 1D gồm 4 mẫu (nơi chỉ số 4 quay vòng về 0), một ma trận đẳng biến cỡ $4 \times 4$ có bao nhiêu trọng số tự do trước khi áp đặt tính cục bộ?

<!--en:382d96cc-->
**Đáp án:**
(1) Kết nối đầy đủ: $784^2 = 614{,}656$; đẳng biến (các độ lệch $-27 \dots 27$): $55^2 = 3{,}025$; cục bộ cỡ $5 \times 5$: $25$ trọng số ($+1$ hệ số điều chỉnh).
(2) Cả hai độ phân giải đều dùng $64 \times 3 \times 9 + 64 = 1{,}792$ tham số ($< 0.9\%$ tầng đầu tiên của MLP).
(3) Có đúng $4$ trọng số tự do (một ma trận vòng nơi mỗi hàng dịch vòng đi 1 vị trí, so với $2(4)-1 = 7$ trên đường thẳng đệm số không).

<!--en:ba43a2dd-->
::: {.slide title="Tóm tắt và các ý chính"}

<!--en:ce12e85f-->
[Tổng hợp mục]{.kicker}

<!--en:39e6da9f-->
| Nguyên lý / cơ chế | Dạng toán học | Số lượng tham số ($c_\textrm{i} \to c_\textrm{o}$, lưới $H \times W$) | Vai trò trong học sâu |

<!--en:f859eddc-->
| **Tầng kết nối đầy đủ trên lưới 2D** | $[\mathbf{H}]_{i,j} = [\mathbf{U}]_{i,j} + \sum_{a,b} [\mathsf{V}]_{i,j,a,b}[\mathbf{X}]_{i+a,j+b}$ | $c_\textrm{o} c_\textrm{i} H^2 W^2 + c_\textrm{o} HW$ | Kết nối không gian tùy ý; bất khả thi ở độ phân giải cao |

<!--en:271fa928-->
| **Tính đẳng biến tịnh tiến** | $f(T_v \mathbf{X}) = T_v f(\mathbf{X}) \iff [\mathsf{V}]_{i,j,a,b} = [\mathbf{K}]_{a,b}$ | $c_\textrm{o} c_\textrm{i} (2H-1)(2W-1) + c_\textrm{o}$ | Ràng buộc chung trọng số trên không gian để bản đồ đặc trưng di chuyển cùng đầu vào |

<!--en:33d2f4b2-->
| **Tính cục bộ ($\|a\|, \|b\| \le \Delta$)** | $[\mathbf{K}]_{a,b} = 0$ bên ngoài $(2\Delta+1) \times (2\Delta+1)$ | $c_\textrm{o} c_\textrm{i} (2\Delta+1)^2 + c_\textrm{o}$ | Giới hạn mỗi đơn vị trong vùng lân cận cục bộ; độc lập với $H, W$ |

<!--en:81a41628-->
| **Tương quan chéo so với tích chập** | $(\mathbf{X} \star \mathbf{K})_{i,j} = (\mathbf{K}' * \mathbf{X})_{i,j}$ | Như nhau | Đánh chỉ số không lật $(i+a, j+b)$ được lập trình trong mọi framework |

<!--en:1d647a79-->
**Tiếp theo (§{sec_conv_layer}):** Lập trình phép tương quan chéo 2D trong mã nguồn, thiết kế thủ công và *học* hạt nhân phát hiện biên bằng hạ gradient, biểu diễn lại tích chập thành phép nhân ma trận (*im2col*) và phân tích vùng tiếp nhận đa tầng.
