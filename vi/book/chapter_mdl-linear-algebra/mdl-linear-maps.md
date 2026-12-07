<!--en:ec9b42f4-->
# Ma trận dưới góc nhìn ánh xạ tuyến tính

<!--en:8d05172a-->
Trong :numref:`sec_mdl-geometry-linear-algebraic-ops`, chúng ta đã đọc tích ma trận–vector $\mathbf{A}\mathbf{x}$ từng hàng một: phần tử thứ $i$ là tích vô hướng giữa hàng thứ $i$ với $\mathbf{x}$, ứng với một phép kiểm tra siêu phẳng đơn lẻ. Góc nhìn theo hàng cho biết ma trận tính ra con số gì đối với một vector đầu vào riêng lẻ, nhưng lại che khuất cách ma trận tác động lên toàn bộ không gian đầu vào cùng lúc. Cụ thể, nó không cho biết ánh xạ ấy bảo toàn thông tin hay làm thất thoát thông tin, và liệu tác động của nó có bao giờ hoàn tác được hay không.

<!--en:7ea5b28d-->
Câu hỏi này xuất hiện ngay khi một tầng mạng nơ-ron hẹp hơn đầu vào của nó. Một tầng kết nối đầy đủ ánh xạ 784 điểm ảnh của bức ảnh Fashion-MNIST sang 256 đặc trưng ẩn chính là một ma trận kích thước $256 \times 784$. Vì đầu ra chứa ít con số hơn đầu vào, nó bắt buộc phải ép xẹp không gian: theo phép đếm mà ta sẽ làm chặt chẽ ngay sau đây, ít nhất $784 - 256 = 528$ phương đầu vào độc lập bị đưa về không, khiến những bức ảnh khác nhau có thể sinh ra cùng một vector đặc trưng trước cả khi bất kỳ hàm phi tuyến nào kịp nhìn thấy chúng.

<!--en:bc99ff47-->
Ngay cả một ma trận vuông cũng có thể đánh mất thông tin. Hãy xét ma trận xuyên suốt chương này là $\mathbf{A} = \left(\begin{smallmatrix}1 & 2\\ -1 & 3\end{smallmatrix}\right)$. Nó đưa $(2, -1)$ thành $(0, -5)$, và tồn tại một ma trận khác đưa $(0, -5)$ quay ngược về đúng $(2, -1)$. Thực tế, ma trận thứ hai đó hoàn tác $\mathbf{A}$ trên mọi đầu vào, nên $\mathbf{A}$ không làm mất chút thông tin nào. Hãy đối lập với $\mathbf{B} = \left(\begin{smallmatrix}2 & 1\\ 4 & 2\end{smallmatrix}\right)$, ma trận đưa cả $(1, 1)$ lẫn $(0, 3)$ tới cùng điểm $(3, 6)$. Nếu chỉ biết đầu ra $(3, 6)$, ta không có cách nào phân biệt đầu vào nào đã tạo ra nó, nên không ma trận nào đảo ngược được $\mathbf{B}$.

<!--en:bdcd5eb9-->
Một ánh xạ tuyến tính có hoàn tác được hay không sẽ quyết định một tầng mạng có vứt bỏ thông tin hay không, một hệ phương trình tuyến tính có nghiệm duy nhất hay không và một hàm mật độ xác suất co giãn thế nào qua phép đổi biến (:numref:`subsec_mdl-change-of-variables`). Để trả lời dứt khoát câu hỏi này, chúng ta chuyển góc nhìn từ hàng sang cột. Cột thứ $j$ của ma trận đơn giản là vị trí mà nó đưa trục tọa độ thứ $j$ tới, và chỉ riêng các ảnh ấy đã ấn định toàn bộ ánh xạ. Đếm xem có bao nhiêu cột độc lập tuyến tính cho biết bao nhiêu chiều đầu vào sống sót qua ánh xạ, còn đo thể tích có dấu của khối lập phương đơn vị sau biến đổi cho một con số duy nhất phát hiện ngay liệu có chiều nào bị đánh mất hay không. Ta phát triển cả hai ý tưởng trước hết trong không gian hai chiều, nơi mọi khẳng định đều hiện thành hình vẽ, rồi mở rộng lên $n$ chiều.

<!--en:7ed4149e-->
Ba kết quả định hình cấu trúc toàn mục: sự cân bằng giữa số chiều sống sót và số chiều bị ép sập, điều kiện chính xác để một ma trận vuông có nghịch đảo và quy tắc nhân hệ số co giãn thể tích khi hợp nối hai ánh xạ. Phép dựng định thức tổng quát trong không gian $n$ chiều (:numref:`subsec_mdl-determinant-general`) là nội dung nặng tính kỹ thuật nhất và có thể đọc lướt trong lần đọc đầu.

<!--en:0aa5f6f0-->
## Ánh xạ tuyến tính

<!--en:d7834f5d-->
### Cột là ảnh của các trục tọa độ

<!--en:2c4655a8-->
Một ma trận tác động lên vô số vector đầu vào, thế nhưng lại được lưu trữ chỉ bằng một bảng số hữu hạn. Làm thế nào chỉ bốn con số đã ấn định đầu ra cho mọi vector trên mặt phẳng? Xét ma trận $\mathbf{A}$ kích thước $2 \times 2$ có các phần tử $p, q, r, s$ tác động lên $\mathbf{x} = (x, y)$. Gom riêng các số hạng nhân với $x$ và các số hạng nhân với $y$ cho ta

<!--en:4c9c261d-->
Như vậy $\mathbf{A}\mathbf{x}$ đơn giản là tổng có trọng số của hai cột trong $\mathbf{A}$, lấy chính tọa độ của $\mathbf{x}$ làm trọng số. Vì $\mathbf{A}\mathbf{e}_1 = (p, r)$ và $\mathbf{A}\mathbf{e}_2 = (q, s)$, các cột chính là ảnh của hai vector cơ sở chuẩn $\mathbf{e}_1 = (1, 0)$ và $\mathbf{e}_2 = (0, 1)$. Một khi biết hai trục ấy đáp xuống đâu, ảnh của mọi vector khác trên mặt phẳng đều được xác định hoàn toàn.

<!--en:9a5dd830-->
Với ma trận xuyên suốt của chúng ta ($p = 1$, $q = 2$, $r = -1$, $s = 3$), hai trục tọa độ chuyển tới $\mathbf{A}\mathbf{e}_1 = (1, -1)$ và $\mathbf{A}\mathbf{e}_2 = (2, 3)$. Vì đầu vào $\mathbf{v} = (2, -1)$ viết được thành $2\mathbf{e}_1 - \mathbf{e}_2$, ảnh của nó là đúng tổ hợp tương ứng của hai cột:

<!--en:de1ab8bb-->
Kiểm tra lại theo từng hàng xác nhận kết quả: $(1, 2)\cdot(2, -1) = 0$ và $(-1, 3)\cdot(2, -1) = -5$. Cả hai góc nhìn đều tính cùng một tích, nhưng góc nhìn theo cột cho thấy ngay $\mathbf{A}$ biến đổi toàn bộ mặt phẳng cùng lúc như thế nào. :numref:`fig_mdl-la-linear-map` minh họa hình học này: hình vuông đơn vị căng bởi $\mathbf{e}_1$ và $\mathbf{e}_2$ biến thành hình bình hành căng bởi hai cột, còn nút lưới $\mathbf{v}$ đáp xuống đúng nút tương ứng $\mathbf{A}\mathbf{v}$ trên lưới đã biến đổi.

<!--en:b98fd90b-->
![Ma trận xuyên suốt $\mathbf{A} = \left(\begin{smallmatrix}1 & 2\\ -1 & 3\end{smallmatrix}\right)$ tác động lên mặt phẳng. (a) Lưới đầu vào, hình vuông đơn vị tô đậm, hai vector cơ sở và đầu vào $\mathbf{v} = (2, -1)$. (b) Ảnh qua ánh xạ: $\mathbf{e}_1$ chuyển tới $(1, -1)$, $\mathbf{e}_2$ tới $(2, 3)$ và $\mathbf{v}$ tới $(0, -5)$. Đường thẳng vẫn là đường thẳng, gốc tọa độ đứng yên và các điểm cách đều vẫn cách đều. Hình vuông tô đậm biến thành hình bình hành tô đậm mà diện tích của nó dẫn thẳng tới khái niệm định thức. Phần (b) được vẽ theo tỷ lệ bằng một phần ba của (a).](../img/mdl-la-linear-map.svg)

<!--en:77bad75b-->
Bức tranh theo cột tương tự giữ nguyên ở mọi số chiều. Một ma trận kích thước $m \times n$ ánh xạ các vector thuộc $\mathbb{R}^n$ sang các vector thuộc $\mathbb{R}^m$, và nó có tính *tuyến tính*:

<!--en:9256b810-->
Diễn đạt bằng lời, ảnh của một tổng có trọng số bằng đúng tổng có trọng số ấy của các ảnh. Viết đầu vào bất kỳ dưới dạng $\mathbf{x} = \sum_j x_j \mathbf{e}_j$ cho $\mathbf{A}\mathbf{x} = \sum_j x_j\,\mathbf{A}\mathbf{e}_j$, trong đó phép nhân với $\mathbf{e}_j$ trích ra cột thứ $j$. Chiều ngược lại, mọi ánh xạ $f : \mathbb{R}^n \to \mathbb{R}^m$ thỏa mãn quy tắc tuyến tính này đều biểu diễn được bằng một ma trận có cột thứ $j$ là $f(\mathbf{e}_j)$, bởi $f(\mathbf{x}) = f(\sum_j x_j\mathbf{e}_j) = \sum_j x_j f(\mathbf{e}_j)$. Do đó, các ánh xạ tuyến tính từ $\mathbb{R}^n$ vào $\mathbb{R}^m$ và các ma trận kích thước $m \times n$ là hai cách mô tả cùng một đối tượng.

<!--en:9027c71d-->
Chính tính tuyến tính giữ cho lưới tọa độ trong :numref:`fig_mdl-la-linear-map` vẫn mang hình hài một lưới tọa độ. Mọi đường thẳng $\mathbf{p} + t\mathbf{u}$ đều biến thành $\mathbf{A}\mathbf{p} + t\,\mathbf{A}\mathbf{u}$, tức lại là một đường thẳng (hoặc suy biến thành một điểm duy nhất nếu $\mathbf{A}\mathbf{u} = \mathbf{0}$), và gốc tọa độ không bao giờ dịch chuyển: $\mathbf{A}\mathbf{0} = \mathbf{0}$.

<!--en:07b295aa-->
Không có điều gì ở đây bắt buộc ma trận phải vuông. Một ma trận kích thước $2 \times 3$ ánh xạ $\mathbb{R}^3$ vào bao tuyến tính của ba cột trong $\mathbb{R}^2$, lấp đầy toàn bộ mặt phẳng đầu ra chừng nào có ít nhất hai cột độc lập tuyến tính. Theo chiều ngược lại, ma trận kích thước $3 \times 2$ nhúng mặt phẳng vào $\mathbb{R}^3$, nơi tập đầu ra tạo thành một mặt phẳng qua gốc tọa độ, một đường thẳng hoặc chỉ riêng gốc tọa độ tùy theo hai cột của nó. Mọi tầng kết nối đầy đủ trong mạng nơ-ron đều là một ánh xạ chữ nhật thuộc dạng này, theo sau bởi phép cộng hệ số điều chỉnh và hàm kích hoạt phi tuyến.

<!--en:29ed95bc-->
Để rèn trực giác hình học, :numref:`fig_mdl-la-map-gallery` trưng bày sáu ma trận kích thước $2 \times 2$ thông qua tác động của chúng lên hình vuông đơn vị. Phép quay ngược chiều kim đồng hồ góc $90^\circ$ đưa $\mathbf{e}_1$ tới $\mathbf{e}_2$ và đưa $\mathbf{e}_2$ tới $-\mathbf{e}_1$, nên hai cột của nó là $(0, 1)$ và $(-1, 0)$. Phép trượt ngang giữ nguyên $\mathbf{e}_1$ và nghiêng $\mathbf{e}_2$ thành $(1, 1)$, đẩy mọi đường nằm ngang trượt sang bên theo tỷ lệ thuận với độ cao của đường đó. Hai phần cuối khác biệt hẳn về chất: chúng đánh mất một chiều, ép bẹp toàn bộ hình vuông và kéo theo toàn bộ mặt phẳng xuống chỉ còn một đường thẳng duy nhất.

<!--en:670bef09-->
![Sáu cách một ma trận kích thước $2 \times 2$ biến đổi hình vuông đơn vị (nét đứt). Trong mỗi phần, các mũi tên biểu diễn hai cột, tức ảnh của $\mathbf{e}_1$ (màu xanh) và $\mathbf{e}_2$ (màu cam), còn miền tô màu là ảnh của hình vuông. Hai phần (e) và (f) ép sập mặt phẳng xuống một đường thẳng; ở (f) cả hai cột đều bằng $(1, 1)$.](../img/mdl-la-map-gallery.svg)

<!--en:66696db6-->
Có một phép biến đổi quen thuộc vắng bóng rõ rệt trong bộ sưu tập trên: phép tịnh tiến $\mathbf{x} \mapsto \mathbf{x} + \mathbf{c}$ với $\mathbf{c} \neq \mathbf{0}$. Vì làm xê dịch gốc tọa độ nên nó không phải ánh xạ tuyến tính. Một tầng affine $\mathbf{W}\mathbf{x} + \mathbf{b}$ trong mạng nơ-ron vì vậy là một ánh xạ tuyến tính nối tiếp bởi một phép tịnh tiến.

<!--en:1ff253c3-->
### Hợp nối các ánh xạ

<!--en:e33bdbbe-->
Hai tầng tuyến tính đặt nối tiếp nhau mà không có hàm phi tuyến nào xen giữa sẽ gộp lại thành một ánh xạ tuyến tính duy nhất. Ma trận nào biểu diễn ánh xạ kết hợp đó? Hãy thử trên hai ánh xạ cụ thể từ :numref:`fig_mdl-la-map-gallery`: phép quay $90^\circ$ ký hiệu $\mathbf{R}_{90}$ và phép trượt ngang $\mathbf{T}$ (ký hiệu theo tác động làm nghiêng trục tung):

<!--en:8c001347-->
Cả hai ma trận này sẽ còn xuất hiện xuyên suốt chương. Hãy lần theo vị trí mới của hai vector cơ sở chuẩn dưới từng thứ tự ghép. Nếu trượt ngang trước, $\mathbf{e}_1$ đứng yên tại $(1, 0)$ rồi qua phép quay chuyển tới $(0, 1)$; trong khi đó $\mathbf{e}_2$ trượt sang $(1, 1)$ rồi quay tới $(-1, 1)$. Như vậy phép hợp "trượt ngang rồi mới quay" có hai cột là $(0, 1)$ và $(-1, 1)$. Ở thứ tự ngược lại, phép quay đưa $\mathbf{e}_1$ tới $(0, 1)$ rồi phép trượt đẩy tiếp sang $(1, 1)$, đồng thời đưa $\mathbf{e}_2$ tới $(-1, 0)$ mà phép trượt giữ nguyên không đổi. Do đó hai ánh xạ hợp lần lượt là

<!--en:f81e810c-->
Chúng không phải cùng một ánh xạ, như :numref:`fig_mdl-la-composition` thể hiện rõ ràng.

<!--en:f255d43c-->
![Thứ tự hợp nối tạo ra khác biệt. (a) Tác động phép trượt $\mathbf{T}$ (viền chấm) trước rồi tới phép quay $\mathbf{R}_{90}$ tạo thành $\mathbf{R}_{90}\mathbf{T}$. (b) Tác động phép quay (viền chấm) trước rồi tới phép trượt tạo thành $\mathbf{T}\mathbf{R}_{90}$. Nhãn trên hình chỉ vị trí ảnh cuối cùng của $\mathbf{e}_1$ (xanh) và $\mathbf{e}_2$ (cam). Tích các ma trận luôn được đọc theo chiều từ phải sang trái.](../img/mdl-la-composition.svg)

<!--en:55b4de63-->
Phép nhân ma trận chính là quy tắc đại số dùng để tính các ánh xạ hợp như vậy. Với hai ma trận $\mathbf{A}$ và $\mathbf{B}$ bất kỳ có kích thước tương thích, hãy tác động $\mathbf{B}$ lên $\mathbf{v}$, rồi tác động $\mathbf{A}$ lên kết quả vừa thu được và quan sát tọa độ thứ $i$:

<!--en:5d2f384c-->
Thực hiện liên tiếp hai ánh xạ đồng nhất với việc nhân một ma trận duy nhất $\mathbf{A}\mathbf{B}$, có phần tử $(i, k)$ là tích vô hướng giữa hàng thứ $i$ của $\mathbf{A}$ và cột thứ $k$ của $\mathbf{B}$. Hãy lưu ý chiều đọc: tích $\mathbf{A}\mathbf{B}$ có nghĩa là "tác động $\mathbf{B}$ trước, sau đó mới tới $\mathbf{A}$", đọc từ phải sang trái hệt như phép hợp hàm $f(g(x))$. Thay $\mathbf{v} = \mathbf{e}_j$ vào :eqref:`eq_mdl-composition` còn cho một quy tắc cột rất hữu ích: cột thứ $j$ của $\mathbf{A}\mathbf{B}$ chính là $\mathbf{A}\mathbf{b}_j$, tức ảnh qua $\mathbf{A}$ của cột thứ $j$ trong $\mathbf{B}$. Chúng ta sẽ dựa vào nhận xét này khi khảo sát định thức.

<!--en:e63e4e3e-->
Nhìn phép nhân ma trận như phép hợp ánh xạ giải thích trọn vẹn định nghĩa thoạt trông có vẻ kỳ lạ của nó. Công thức lấy hàng nhân cột không phải quy ước áp đặt tùy tiện; đó đơn giản là kết quả tất yếu khi ghép nối hai ánh xạ tuyến tính. Góc nhìn này cũng làm các tính chất đại số trở nên hiển nhiên. Phép nhân ma trận có tính kết hợp, $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$, bởi phép hợp hàm có tính kết hợp: cả hai vế đều tác động $\mathbf{C}$ trước, tiếp đến $\mathbf{B}$, rồi sau cùng là $\mathbf{A}$. Và nhìn chung nó không có tính giao hoán, bởi thực hiện hai thao tác hình học theo thứ tự ngược nhau thường dẫn tới kết quả khác nhau. Trong NumPy, phép nhân ma trận dùng toán tử `@`. Hãy kiểm tra rằng toán tử này tái tạo đúng cả hai phép hợp giữa ma trận quay và ma trận trượt (lưu dưới tên `R90` và `S` bên dưới).

<!--en:38117d12-->
Tất nhiên vẫn có những cặp ma trận giao hoán với nhau. Hai phép quay trên mặt phẳng giao hoán với nhau, vì quay góc $\phi$ rồi quay tiếp góc $\psi$ theo thứ tự nào cũng đều cho phép quay góc $\phi + \psi$. Hai ma trận đường chéo cũng giao hoán với nhau, vì mỗi ma trận chỉ co giãn độc lập từng trục tọa độ. Bài tập :exref:`ex_mdl-linear-maps-commute-rotation` đặc trưng hóa toàn bộ các ma trận kích thước $2 \times 2$ giao hoán với $\mathbf{R}_{90}$.

<!--en:3972634c-->
### Ma trận trực giao

<!--en:de43d63c-->
Một số ánh xạ tuyến tính di chuyển không gian một cách rắn chắc, giữ nguyên vẹn mọi độ dài và mọi góc. Những ma trận nào mang tính chất đó? Hãy xét phép quay ngược chiều kim đồng hồ góc $\phi$ trên mặt phẳng. Nó đưa $\mathbf{e}_1$ tới $(\cos\phi, \sin\phi)$ và đưa $\mathbf{e}_2$ tới $(-\sin\phi, \cos\phi)$, nên ma trận của nó là

<!--en:298911c8-->
Hai cột của ma trận đều có độ dài đơn vị, $\sqrt{\cos^2\phi + \sin^2\phi} = 1$, và có tích vô hướng bằng không, $-\cos\phi\sin\phi + \sin\phi\cos\phi = 0$. Chúng lập thành hệ trực chuẩn, điều kiện đã được ta viết ở :numref:`sec_mdl-geometry-linear-algebraic-ops` dưới dạng $\mathbf{R}_\phi^\top\mathbf{R}_\phi = \mathbf{I}$. Đặt $\phi = 90^\circ$ thu lại $\mathbf{R}_{90}$, biến $(3, 2)$ thành $(-2, 3)$; cả hai vector đều có độ dài $\sqrt{13}$. Phép đối xứng gương $\operatorname{diag}(1, -1)$ qua trục $x$ cũng có các cột trực chuẩn.

<!--en:9bea61dc-->
Ở bất kỳ số chiều nào, một ma trận vuông $\mathbf{Q}$ được gọi là *trực giao* khi các cột của nó trực chuẩn, tức là

<!--en:479c4f8d-->
Có hai điểm tinh tế trong định nghĩa này rất đáng lưu tâm. Thứ nhất, các cột chỉ vuông góc nhau thôi là chưa đủ: $\operatorname{diag}(1, 10)$ có hai cột vuông góc mang độ dài $1$ và $10$, thế nhưng nó bẻ góc vuông $90^\circ$ giữa $(1, 1)$ và $(1, -1)$ thành góc tù $\arccos(-99/101) \approx 169^\circ$ (:exref:`ex_mdl-geometry-linear-algebraic-ops-angle-preserving`). Thứ hai, tên gọi "ma trận trực giao" chỉ dành riêng cho ma trận vuông. Một ma trận cao kích thước $n \times k$ có $k < n$ cột trực chuẩn vẫn bảo toàn độ dài, nhưng nó nhúng $\mathbb{R}^k$ vào không gian lớn hơn $\mathbb{R}^n$ nên không thể có nghịch đảo hai phía (:numref:`subsec_mdl-inverses`).

<!--en:9cf2615b-->
Một ánh xạ trực giao bảo toàn mọi tích vô hướng:

<!--en:cb5fdbe3-->
Chọn $\mathbf{y} = \mathbf{x}$ cho $\|\mathbf{Q}\mathbf{x}\| = \|\mathbf{x}\|$ nên mọi độ dài đều không đổi; và vì góc chỉ phụ thuộc vào tích vô hướng cùng độ dài nên mọi góc cũng giữ nguyên không đổi. Nếu bạn quay toàn bộ tập vector embedding bằng cùng một ma trận trực giao, mọi độ tương đồng cosin từng cặp đều giữ nguyên y hệt.

<!--en:b044b8c2-->
Phương trình định nghĩa $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$ cho biết tác động $\mathbf{Q}^\top$ *sau* $\mathbf{Q}$ sẽ hoàn tác nó. Với ma trận vuông $\mathbf{Q}$, hóa ra $\mathbf{Q}^\top$ cũng hoàn tác $\mathbf{Q}$ ngay cả khi tác động *trước* nó, tức $\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$, nghĩa là các hàng của $\mathbf{Q}$ cũng trực chuẩn và $\mathbf{Q}^{-1} =
\mathbf{Q}^\top$. Tính chất này không hiển nhiên nếu chỉ nhìn riêng định nghĩa; nó suy ra từ một định lý tổng quát về ma trận vuông mà ta sẽ chứng minh trong :numref:`subsec_mdl-inverses`.

<!--en:95304685-->
Trong không gian hai chiều, các phép quay và phép đối xứng gương là những ma trận trực giao duy nhất. Cột thứ nhất bắt buộc là một vector đơn vị $(\cos\phi, \sin\phi)$, chỉ chừa lại đúng hai vector đơn vị vuông góc với nó cho cột thứ hai: $\pm(-\sin\phi, \cos\phi)$. Dấu cộng cho phép quay $\mathbf{R}_\phi$. Dấu trừ cho $\mathbf{R}_\phi\operatorname{diag}(1, -1)$, tức phép đối xứng qua trục $x$ nối tiếp bởi một phép quay, mà bản thân phép hợp ấy lại là phép đối xứng gương qua một đường thẳng đi qua gốc tọa độ. Chẳng bao lâu nữa, dấu của định thức sẽ giúp phân biệt tức thì phép quay với phép đối xứng gương (:numref:`subsec_mdl-multiplicativity`).

<!--en:41701e97-->
### Tensor và quy ước lấy tổng Einstein

<!--en:e42e6072-->
Trong mô hình transformer, cơ chế tự chú ý đối chiếu mọi truy vấn với mọi khóa trên tất cả các đầu chú ý và tất cả các chuỗi trong một batch. Đánh chỉ số phần tử trong batch bởi $b$, đầu chú ý bởi $h$, vị trí truy vấn bởi $i$, vị trí khóa bởi $t$ và chiều đặc trưng bên trong mỗi đầu bởi $j$, điểm chú ý bằng

<!--en:7728644c-->
trong đó $q_{bhij}$ và $k_{bhtj}$ là phần tử của hai tensor bốn trục biểu diễn truy vấn và khóa (:numref:`sec_ndarray`). Mỗi điểm số là một tích vô hướng dọc theo trục đặc trưng $j$, thực hiện cho mọi tổ hợp của bốn chỉ số còn lại. Ký hiệu ma trận cổ điển không có cách viết gọn phép co bốn chỉ số này; gọi nó là "phép nhân ma trận theo batch kèm chuyển vị trên hai trục cuối" chỉ làm mờ đi việc thực chất trục nào đang được lấy tổng.

<!--en:245002e0-->
Lùi lại một bước, ta sẽ nhận ra mọi phép nhân từng gặp từ đầu sách đều đi theo đúng một khuôn mẫu duy nhất. Tích vô hướng, tích ma trận–vector, tích hai ma trận và *vết* $\operatorname{tr}(\mathbf{A})$ (tổng các phần tử trên đường chéo chính của ma trận vuông) lần lượt có dạng

<!--en:6ab0e659-->
Khái niệm vết mới xuất hiện lần đầu tại đây và sẽ trở lại trong :numref:`sec_mdl-eigendecompositions` dưới dạng tổng các trị riêng của ma trận. Cả bốn công thức trên đều nhân các phần tử với nhau rồi lấy tổng theo chỉ số xuất hiện lặp lại hai lần. *Ký hiệu Einstein* nâng khuôn mẫu đó thành quy ước: lược bỏ dấu tổng và mặc định lấy tổng trên mọi chỉ số lặp lại. Theo quy ước này, $\mathbf{v}\cdot\mathbf{w} = v_i w_i$ và $(\mathbf{A}\mathbf{B})_{ik} = a_{ij}b_{jk}$.

<!--en:35c936fa-->
Công thức điểm chú ý phơi bày chỗ hạn chế của quy ước cổ điển: hai chỉ số batch $b$ và đầu chú ý $h$ cùng xuất hiện ở cả hai nhân tử, nhưng ta muốn giữ chúng lại ở đầu ra chứ không cộng triệt tiêu chúng. Các thư viện tính toán số giải quyết gọn vấn đề này trong hàm `einsum` bằng cách yêu cầu liệt kê tường minh những chỉ số giữ lại. Bạn truyền vào một chuỗi ký tự gồm các chỉ số đầu vào, mũi tên `->` và các chỉ số đầu ra; bất kỳ chỉ số nào vắng mặt ở vế phải mũi tên sẽ được lấy tổng. Hãy biểu diễn cả bốn phép toán cơ bản theo cú pháp này và kiểm tra trên các ma trận xuyên suốt của chương.

<!--en:5dac6180-->
Mọi kết quả đầu ra đều khớp phép tính tay trước đó, kể cả $\operatorname{tr}\mathbf{A} = 1 + 3 = 4$. Phép tính điểm chú ý cũng chỉ gói gọn trong một dòng theo cùng ký hiệu ấy. Dưới đây, chúng ta tính chúng bằng `einsum`, đối chiếu trùng khít với tích ma trận theo batch nhân với tensor khóa chuyển vị và đếm tổng số phép nhân–cộng.

<!--en:7d187bba-->
Tensor đầu ra có kích thước $(2, 3, 4, 5)$, cho một bảng điểm cỡ $4 \times 5$ ứng với mỗi chuỗi và mỗi đầu chú ý. Hai biểu thức khớp nhau hoàn toàn, và phép co tensor thực hiện $2 \cdot 3 \cdot 4 \cdot 5 \cdot 8 = 960$ phép nhân–cộng, đơn giản bằng tích kích thước của cả năm chỉ số.

<!--en:1e54b0a7-->
Không chỉ tiện trong mã nguồn, ký hiệu chỉ số còn đem lại những chứng minh một dòng hết sức nhẹ nhàng. Với $\mathbf{A} \in \mathbb{R}^{m \times n}$ và $\mathbf{B} \in \mathbb{R}^{n \times m}$ bất kỳ, cả $\mathbf{A}\mathbf{B}$ lẫn $\mathbf{B}\mathbf{A}$ đều là ma trận vuông và vết của chúng thỏa mãn

<!--en:bd2c4877-->
Bước ở giữa chỉ đơn thuần đổi chỗ hai số thực vô hướng trong khi giữ nguyên các chỉ số lấy tổng. Đáng ngạc nhiên là vết của tích hai ma trận không phụ thuộc vào thứ tự nhân, ngay cả khi $\mathbf{A}\mathbf{B} \neq \mathbf{B}\mathbf{A}$ và ngay cả khi hai ma trận tích không có cùng kích thước. Một hệ quả trực tiếp sẽ đóng vai trò quan trọng khi ta học trị riêng: nếu $\mathbf{V}$ có ma trận nghịch đảo $\mathbf{V}^{-1}$ (:numref:`subsec_mdl-inverses`), thì $\operatorname{tr}(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) =
\operatorname{tr}(\mathbf{A}\mathbf{V}^{-1}\mathbf{V}) =
\operatorname{tr}(\mathbf{A})$. Vì $\mathbf{V}\mathbf{A}\mathbf{V}^{-1}$ biểu diễn cùng ánh xạ tuyến tính $\mathbf{A}$ trong một hệ tọa độ khác, vết là thuộc tính nội tại của bản thân ánh xạ chứ không phải sản phẩm phụ của hệ tọa độ ta chọn. Chẳng bao lâu nữa ta sẽ thấy định thức cũng mang tính bất biến này (:numref:`subsec_mdl-multiplicativity`).

<!--en:33c60a7f-->
Một lưu ý thực hành quan trọng: khi biểu thức `einsum` kết hợp từ ba tensor trở lên, chuỗi chỉ số quy định kết quả toán học cuối cùng nhưng chưa quy định thứ tự thực hiện từng cặp phép co, mà thứ tự đó có thể tạo ra chênh lệch tốc độ khổng lồ. Với các ma trận kích thước $n \times n$, tính $(\mathbf{A}\mathbf{B})\mathbf{v}$ tốn xấp xỉ $n^3$ phép nhân–cộng, trong khi tính $\mathbf{A}(\mathbf{B}\mathbf{v})$ chỉ tốn $2n^2$ phép nhân–cộng.

<!--en:b62cae67-->
## Hạng và tính khả nghịch

<!--en:81442481-->
### Không gian cột và không gian hạt nhân

<!--en:6520a88f-->
Một ma trận thực sự tạo ra được những đầu ra nào và xóa bỏ những đầu vào nào? Để nhìn thấy cả hai cùng một lúc, hãy khảo sát ví dụ suy biến của chúng ta:

<!--en:8ddfbd47-->
Hai cột của nó là $\mathbf{b}_1 = (2, 4)$ và $\mathbf{b}_2 = (1, 2)$, nên cột thứ nhất đơn giản gấp đôi cột thứ hai: $\mathbf{b}_1 = 2\mathbf{b}_2$. Vì mọi đầu ra của $\mathbf{B}$ đều là tổng có trọng số của hai cột, mọi đầu ra đều co lại thành một bội vô hướng của $\mathbf{b}_2$:

<!--en:dfd3a224-->
Như vậy $\mathbf{B}$ dồn toàn bộ mặt phẳng hai chiều lên một đường thẳng duy nhất $y = 2x$ đi qua $(1, 2)$. Hệ quả tất yếu là các đầu vào phân biệt va chập nhau trên đường thẳng ấy: cả $(1, 1)$ lẫn $(0, 3)$ đều đáp xuống $(3, 6)$. Do tính tuyến tính, hiệu $(1, -2)$ giữa chúng phải ánh xạ thành hiệu hai đầu ra, tức $\mathbf{B}(1, -2) = \mathbf{0}$. Góc nhìn theo hàng đem lại cách giải thích thứ hai: cả hai hàng của $\mathbf{B}$, là $(2, 1)$ và $(4, 2)$, đều vuông góc với $(1, -2)$, nên cả hai phép kiểm tra siêu phẳng đều trả về không. :numref:`fig_mdl-la-null-collapse` đặt hai đường thẳng này cạnh nhau.

<!--en:cffb5146-->
![Ma trận $\mathbf{B} = \left(\begin{smallmatrix}2 & 1\\ 4 & 2\end{smallmatrix}\right)$ ép sập mặt phẳng. (a) Trên mặt phẳng đầu vào, đường thẳng không gian hạt nhân nét đứt đi qua $(1, -2)$ vuông góc với phương hàng $(2, 1)$; ba đầu vào được đánh dấu gồm $\mathbf{x}_1 = (1, 1)$, $\mathbf{x}_2 = (0, 3)$ và $\mathbf{x}_3 = (1, -2)$ nằm trên đường thẳng không gian hạt nhân. (b) Trên mặt phẳng đầu ra (cùng tỷ lệ), mọi đầu ra đều rơi lên không gian cột, tức đường thẳng $y = 2x$ sinh bởi $\mathbf{b}_1$ và $\mathbf{b}_2$; cả $\mathbf{x}_1$ lẫn $\mathbf{x}_2$ cùng ánh xạ tới $(3, 6)$, còn $\mathbf{x}_3$ sập về gốc tọa độ. Vì những đầu vào khác nhau có chung ảnh nên không thể tồn tại ma trận nghịch đảo.](../img/mdl-la-null-collapse.svg)

<!--en:b18cd841-->
Ví dụ này minh họa hai không gian con cơ bản gắn liền với mọi ma trận $\mathbf{A}$ kích thước $m \times n$. *Không gian cột*, ký hiệu $\operatorname{col}\mathbf{A}$, là bao tuyến tính của các cột trong $\mathbf{A}$. Vì $\mathbf{A}\mathbf{x}$ là tổ hợp có trọng số các cột với bộ trọng số $x_1, \ldots, x_n$, không gian cột chính xác là tập hợp mọi đầu ra có thể vươn tới. *Không gian hạt nhân* (null space, còn gọi ngắn là *hạt nhân* hay kernel và ký hiệu $\ker\mathbf{A}$) là tập hợp mọi đầu vào bị $\mathbf{A}$ đưa về không:

<!--en:8e1d0ad9-->
Đây là một không gian con của $\mathbb{R}^n$: nếu $\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{y} = \mathbf{0}$, thì $\mathbf{A}(\alpha\mathbf{x} + \beta\mathbf{y}) = \alpha\mathbf{A}\mathbf{x} +
\beta\mathbf{A}\mathbf{y} = \mathbf{0}$. Đối với $\mathbf{B}$, không gian cột là đường thẳng $y = 2x$ trên mặt phẳng đầu ra, còn không gian hạt nhân là đường thẳng đi qua $(1, -2)$ trên mặt phẳng đầu vào. (Việc cả hai cùng nằm trong $\mathbb{R}^2$ chỉ là sự trùng hợp do $\mathbf{B}$ vuông; trong trường hợp tổng quát, $\ker\mathbf{A} \subseteq
\mathbb{R}^n$ và $\operatorname{col}\mathbf{A} \subseteq \mathbb{R}^m$.)

<!--en:b1f0e692-->
Ba nhận xét tổng quát chuyển thẳng từ ví dụ này sang mọi ma trận:

<!--en:66a70d10-->
1. *Không gian hạt nhân gồm tất cả các đầu vào vuông góc với mọi hàng.* Theo góc nhìn hàng, $(\mathbf{A}\mathbf{x})_i$ là tích vô hướng của hàng thứ $i$ với $\mathbf{x}$, nên toàn bộ các tọa độ của $\mathbf{A}\mathbf{x}$ triệt tiêu khi và chỉ khi $\mathbf{x}$ trực giao với mọi hàng.

<!--en:1dd63d5f-->
2. *Các cột phụ thuộc tuyến tính khi và chỉ khi không gian hạt nhân chứa một vector khác không.* Một ràng buộc phụ thuộc không tầm thường $\sum_j x_j\mathbf{a}_j = \mathbf{0}$ giữa các cột $\mathbf{a}_j$ đơn giản phát biểu rằng $\mathbf{A}\mathbf{x} = \mathbf{0}$ với một vector $\mathbf{x}$ khác không, và đọc ngược phương trình lại sẽ cho chiều đảo. Với $\mathbf{B}$, hệ thức $\mathbf{b}_1 - 2\mathbf{b}_2 = \mathbf{0}$ cho ngay vector thuộc không gian hạt nhân $(1, -2)$.

<!--en:26344982-->
3. *Hai đầu vào cho cùng một đầu ra khi và chỉ khi chúng sai khác nhau một vector thuộc không gian hạt nhân.* Thật vậy, $\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{y}$ tương đương với $\mathbf{A}(\mathbf{x} - \mathbf{y}) = \mathbf{0}$. Tập hợp mọi đầu vào mà $\mathbf{B}$ ánh xạ thành $(3, 6)$ là đường thẳng tịnh tiến $(1, 1) + t(1, -2)$, đi qua $(0, 3)$ tại $t = -1$. Bất cứ khi nào $\ker\mathbf{A}$ chứa một vector khác không, các đầu vào phân biệt đều va chập nhau và không thể tồn tại nghịch đảo.

<!--en:95d5b50a-->
### Hạng của ma trận

<!--en:d2570392-->
Có bao nhiêu chiều đầu vào sống sót qua một ánh xạ tuyến tính? *Hạng* của ma trận là số chiều của không gian cột, hay tương đương là số lượng tối đa các cột độc lập tuyến tính:

<!--en:af8230d1-->
Ma trận $\mathbf{B}$ của chúng ta có hạng bằng $1$: hai cột của nó phụ thuộc tuyến tính và không cột nào bằng không. Để có ví dụ phong phú hơn, hãy xét ma trận kích thước $4 \times 5$ sau:

<!--en:83f02ff8-->
ma trận này có hạng bằng $2$: hai cột đầu tiên độc lập tuyến tính, nhưng tất cả $\binom{5}{3} = 10$ bộ ba cột đều phụ thuộc tuyến tính.

<!--en:6ba10b7a-->
Đáng chú ý thay, số chiều sống sót qua ánh xạ cộng với số chiều bị ép sập về không luôn bằng đúng số chiều của không gian đầu vào.

<!--en:dba456de-->
**Mệnh đề (định lý hạng–độ hụt).** *Với ma trận $\mathbf{A}$ kích thước $m \times n$,*

<!--en:8a3871ca-->
**Chứng minh.** Chọn một cơ sở $\mathbf{w}_1, \ldots, \mathbf{w}_k$ của $\ker\mathbf{A}$ rồi bổ sung thành cơ sở $\mathbf{w}_1, \ldots,
\mathbf{w}_k, \mathbf{u}_1, \ldots, \mathbf{u}_{n-k}$ của $\mathbb{R}^n$. (Việc mọi hệ độc lập tuyến tính đều bổ sung được thành cơ sở và mọi cơ sở của cùng một không gian con đều có cùng lực lượng là hai kết quả chuẩn ta sử dụng không chứng minh.) Các ảnh $\mathbf{A}\mathbf{u}_1, \ldots,
\mathbf{A}\mathbf{u}_{n-k}$ sinh ra $\operatorname{col}\mathbf{A}$, bởi mọi đầu vào $\mathbf{x} \in \mathbb{R}^n$ đều là tổ hợp của cơ sở đầy đủ mà các $\mathbf{w}_j$ lại triệt tiêu qua $\mathbf{A}$. Hệ ảnh này cũng độc lập tuyến tính: nếu $\sum_i c_i \mathbf{A}\mathbf{u}_i = \mathbf{0}$ thì $\sum_i c_i \mathbf{u}_i$ thuộc $\ker\mathbf{A}$ nên biểu diễn được thành tổ hợp tuyến tính của $\mathbf{w}_1, \ldots, \mathbf{w}_k$. Bên trong một cơ sở, điều đó bất khả thi trừ khi mọi $c_i = 0$. Vậy $\operatorname{col}\mathbf{A}$ có số chiều $n - k$. $\blacksquare$

<!--en:62aaeace-->
:numref:`fig_mdl-la-rank-nullity` minh họa cơ sở mà phép chứng minh vừa xây dựng. Mỗi vector trong $n$ vector cơ sở hoặc triệt tiêu dưới $\mathbf{A}$, hoặc đóng góp đúng một chiều vào không gian cột, và không vector nào làm cả hai.

<!--en:b3dd1291-->
![Cơ sở trong chứng minh định lý hạng–độ hụt. $k$ vector $\mathbf{w}_1, \ldots, \mathbf{w}_k$ sinh ra $\ker\mathbf{A}$ và bị đưa về $\mathbf{0}$. $n-k$ vector $\mathbf{u}_1, \ldots, \mathbf{u}_{n-k}$ bổ sung chúng thành một cơ sở của $\mathbb{R}^n$, đồng thời ảnh của chúng lập thành một cơ sở của $\operatorname{col}\mathbf{A}$.](../img/mdl-la-rank-nullity.svg)

<!--en:dbe21616-->
Hãy kiểm tra định luật bảo toàn số chiều này trên các ví dụ đã xét. Với $\mathbf{B}$, ta có $1 + 1 = 2$. Với tầng Fashion-MNIST kích thước $256 \times 784$ ở đầu mục, hạng không thể vượt quá $256$ tọa độ đầu ra, nên không gian hạt nhân bắt buộc có số chiều ít nhất là $784 - 256 = 528$. Với $\mathbf{C}$, không gian hạt nhân phải có số chiều $5 - 2 = 3$, nghĩa là bất kỳ ba vector độc lập tuyến tính nào thuộc không gian hạt nhân cũng lập thành cơ sở của $\ker\mathbf{C}$. Dưới đây, ta xác nhận $(3, -1, 3, 0, 0)$, $(1, 0, 0, 1, 0)$ và $(0, 0, 1, 0, 1)$ đều bị $\mathbf{C}$ ánh xạ về không, đồng thời kiểm tra hạng của ma trận `Z` nhận ba vector ấy làm cột.

<!--en:fd672a89-->
Hạng của $\mathbf{B}$ và $\mathbf{C}$ lần lượt tính ra bằng $1$ và $2$, phần tử lớn nhất của $|\mathbf{C}\mathbf{Z}|$ bằng không và ba cột của `Z` có hạng bằng $3$, xác nhận $2 + 3 = 5$.

<!--en:f24b82e8-->
Sẽ ra sao nếu ta đọc ma trận theo từng hàng thay vì từng cột? *Hạng hàng* (row rank), tức số lượng tối đa các hàng độc lập tuyến tính, đếm số phép kiểm tra siêu phẳng độc lập mà ma trận thực hiện. Trong $\mathbf{C}$, hàng 3 bằng hàng 1 cộng hàng 2 và hàng 4 bằng hàng 1 trừ hàng 2, nên hạng hàng bằng $2$, khớp đúng với hạng cột. Sự trùng khớp đó là định luật phổ quát.

<!--en:4459dcaf-->
**Mệnh đề (hạng hàng bằng hạng cột).** *Với mọi ma trận $\mathbf{A}$, số lượng lớn nhất các hàng độc lập tuyến tính bằng số lượng lớn nhất các cột độc lập tuyến tính.*

<!--en:bb6e9dc3-->
**Chứng minh.** Đặt $r = \operatorname{rank}\mathbf{A}$ và xếp một cơ sở của $\operatorname{col}\mathbf{A}$ làm các cột của ma trận $\mathbf{G}$ kích thước $m \times r$. Vì mỗi cột của $\mathbf{A}$ đều là tổ hợp tuyến tính các cột của $\mathbf{G}$, việc lưu bộ hệ số biểu diễn cột thứ $j$ của $\mathbf{A}$ vào cột thứ $j$ của ma trận $\mathbf{H}$ kích thước $r \times n$ cho phép phân rã

<!--en:06c0e30f-->
Bây giờ hãy đọc chính tích ấy theo từng hàng. Hàng thứ $i$ của $\mathbf{A}$ bằng $\sum_k g_{ik}\,(\textrm{row } k \textrm{ of } \mathbf{H})$, nên mọi hàng của $\mathbf{A}$ đều nằm trong bao tuyến tính của $r$ hàng trong $\mathbf{H}$. Suy ra hạng hàng của $\mathbf{A}$ tối đa bằng $r$. Lặp lại cùng lập luận cho $\mathbf{A}^\top$, ma trận có các cột chính là các hàng của $\mathbf{A}$, cho thấy hạng cột tối đa bằng hạng hàng, nên hai đại lượng bắt buộc bằng nhau. $\blacksquare$

<!--en:a38c1a44-->
Phân rã $\mathbf{A} = \mathbf{G}\mathbf{H}$ còn có giá trị vượt xa một thủ thuật chứng minh. Nó cho thấy mọi ma trận hạng $r$ đều dẫn đầu vào đi qua một cổ chai có độ rộng $r$: ma trận $\mathbf{H}$ nén $\mathbf{x} \in \mathbb{R}^n$ xuống còn $r$ con số, rồi $\mathbf{G}$ bung $r$ con số đó trở lại $\mathbb{R}^m$. Khi $r$ nhỏ hơn nhiều so với $m$ và $n$, việc lưu $\mathbf{G}$ và $\mathbf{H}$ chỉ cần $r(m + n)$ tham số thay vì $mn$, chính là ý tưởng cốt lõi đằng sau các phép cập nhật hạng thấp trong :numref:`subsec_mdl-low-rank-updates`.

<!--en:1e9b5d6d-->
Trong thực tế, tìm hạng bằng cách thử từng tập con các cột sẽ tốn thời gian hàm mũ. Khi tính tay người ta dùng phép khử Gauss (nội dung chương này không trình bày). Ngược lại, các thư viện tính toán số như `np.linalg.matrix_rank` đếm số *giá trị suy biến* (:numref:`sec_mdl-svd-low-rank`) vượt lên trên một ngưỡng dung sai nhỏ. Ngưỡng dung sai là điều không thể tránh khỏi vì hạng không phải hàm liên tục theo các phần tử ma trận: chỉ một nhiễu loạn cực nhỏ cũng có thể làm hạng nhảy vọt từ thiếu hụt lên đủ hạng (:numref:`subsec_mdl-det-limits`).

<!--en:ac9be38f-->
### Ma trận nghịch đảo

<!--en:4a94a451-->
Khi biết đầu ra $\mathbf{A}\mathbf{x}$, trong điều kiện nào ta khôi phục được chắc chắn đầu vào $\mathbf{x}$? *Ma trận nghịch đảo* của ma trận vuông $\mathbf{A}$ là ma trận $\mathbf{A}^{-1}$ hoàn tác tác động của $\mathbf{A}$ từ cả hai phía:

<!--en:15deea9f-->
nhờ đó $\mathbf{x} = \mathbf{A}^{-1}(\mathbf{A}\mathbf{x})$ với mọi đầu vào $\mathbf{x}$. Với ma trận kích thước $2 \times 2$ gồm các phần tử $p, q, r, s$ thỏa mãn $ps - qr \neq 0$, ta có công thức tường minh:

<!--en:cd540cf2-->
Nhân thử nhanh sẽ xác nhận ngay: nhân $\left(\begin{smallmatrix}s & -q\\ -r & p\end{smallmatrix}\right)$ với $\mathbf{A}$ theo bất kỳ thứ tự nào cũng cho $(ps - qr)\,\mathbf{I}$, và chia cho $ps - qr$ sẽ còn lại $\mathbf{I}$. Điều kiện $ps - qr \neq 0$ không thể bỏ qua. Nếu $ps - qr = 0$, tích trên trở thành ma trận không; nhân hai vế với nghịch đảo giả định $\mathbf{A}^{-1}$ sẽ buộc $\left(\begin{smallmatrix}s & -q\\ -r & p\end{smallmatrix}\right) =
\mathbf{0}$, kéo theo $\mathbf{A} = \mathbf{0}$, vốn hiển nhiên không có nghịch đảo. Chúng ta sẽ gặp lại đại lượng $ps - qr$ dưới vai trò diện tích có dấu trong :numref:`subsec_mdl-parallelogram-area`. Với ma trận xuyên suốt của chương, $ps - qr = 3 + 2 = 5$, do đó

<!--en:dae5ae27-->
Quả nhiên, $\mathbf{A}^{-1}$ đảo ngược chính xác ví dụ minh họa ở :numref:`subsec_mdl-column-view`.

<!--en:6affe084-->
Bất cứ khi nào ma trận nghịch đảo tồn tại thì nó là duy nhất. Tuyệt vời hơn, mọi nghịch đảo trái và mọi nghịch đảo phải của cùng một ma trận bắt buộc phải trùng nhau: nếu $\mathbf{L}\mathbf{A} = \mathbf{I}$ và $\mathbf{A}\mathbf{X} = \mathbf{I}$, thì nhờ tính kết hợp,

<!--en:5f4903b1-->
Trong trường hợp tổng quát, khi nào ma trận nghịch đảo tồn tại? Với ma trận vuông, câu trả lời chỉ cần tới không gian hạt nhân và định lý hạng–độ hụt, và toàn bộ phần còn lại của chương dựa vào kết quả này nhiều hơn bất kỳ kết quả nào khác của mục.

<!--en:4dbfadfc-->
**Mệnh đề (ma trận khả nghịch).** *Với ma trận $\mathbf{A}$ kích thước $n \times n$, các khẳng định sau tương đương nhau:*
(i) *$\mathbf{A}$ khả nghịch;*
(ii) *các cột của $\mathbf{A}$ độc lập tuyến tính;*
(iii) *$\ker\mathbf{A} = \{\mathbf{0}\}$;*
(iv) *$\operatorname{rank}\mathbf{A} = n$.*

<!--en:080621ee-->
**Chứng minh.** Hai khẳng định (ii) và (iii) tương đương nhau theo nhận xét 2 ở :numref:`subsec_mdl-column-null-space`, còn (iii) và (iv) tương đương nhau theo định lý hạng–độ hụt. Nếu $\mathbf{A}$ khả nghịch và $\mathbf{A}\mathbf{x} =
\mathbf{0}$, nhân từ bên trái với $\mathbf{A}^{-1}$ cho $\mathbf{x} = \mathbf{A}^{-1}\mathbf{A}\mathbf{x} = \mathbf{0}$, nên (i) kéo theo (iii).

<!--en:57fd92da-->
Chiều đảo đòi hỏi nhiều công sức hơn vì ta phải thực sự dựng ra ma trận nghịch đảo. Theo (iv), không gian cột là một không gian con $n$ chiều của $\mathbb{R}^n$, nên bắt buộc trùng với toàn bộ $\mathbb{R}^n$: nếu ghép thêm bất kỳ vector nào nằm ngoài nó vào một cơ sở của $\operatorname{col}\mathbf{A}$ sẽ tạo ra $n + 1$ vector độc lập tuyến tính trong $\mathbb{R}^n$, điều bất khả thi. Như vậy mọi vector đích trong $\mathbb{R}^n$ đều vươn tới được. Theo (iii) cùng nhận xét 3, không có hai đầu vào khác nhau nào cùng ánh xạ tới một đầu ra. Nhờ đó ta định nghĩa được cột thứ $j$ của ma trận $\mathbf{X}$ là nghiệm duy nhất của phương trình $\mathbf{A}\mathbf{x} =
\mathbf{e}_j$. Ngay từ cách dựng, $\mathbf{A}\mathbf{X} = \mathbf{I}$. Để thấy $\mathbf{X}$ cũng là nghịch đảo ở phía trái, lấy $\mathbf{x} \in
\mathbb{R}^n$ bất kỳ: vì $\mathbf{A}(\mathbf{X}\mathbf{A}\mathbf{x}) =
(\mathbf{A}\mathbf{X})\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{x}$ và không có hai đầu vào khác nhau nào va chập, ta bắt buộc có $\mathbf{X}\mathbf{A}\mathbf{x} = \mathbf{x}$. Suy ra $\mathbf{X}\mathbf{A} = \mathbf{I}$, và $\mathbf{X} =
\mathbf{A}^{-1}$. $\blacksquare$

<!--en:1a3131cd-->
Kết quả này giải quyết ngay lập tức khẳng định còn bỏ ngỏ trong :numref:`subsec_mdl-orthogonal-matrices`. Với ma trận trực giao vuông $\mathbf{Q}$ (thỏa mãn $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$), nếu $\mathbf{Q}\mathbf{c} = \mathbf{0}$ thì $\mathbf{c} = \mathbf{Q}^\top\mathbf{Q}\mathbf{c} = \mathbf{0}$, nên $\ker\mathbf{Q} = \{\mathbf{0}\}$. Theo mệnh đề trên, $\mathbf{Q}$ khả nghịch, nghịch đảo trái $\mathbf{Q}^\top$ bắt buộc trùng với $\mathbf{Q}^{-1}$, và vì vậy $\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$.

<!--en:80f54214-->
Một ma trận vuông không có nghịch đảo được gọi là *suy biến* (singular); $\mathbf{B}$ là ví dụ chuẩn của chúng ta. Ma trận chữ nhật không bao giờ có nghịch đảo hai phía. Hạng của ma trận kích thước $m \times n$ tối đa là $\min(m, n)$. Khi $m > n$, không gian cột có số chiều tối đa $n < m$, nên ánh xạ không phải *toàn ánh*: luôn có những điểm đích trong $\mathbb{R}^m$ không bao giờ chạm tới được. Khi $n > m$, định lý hạng–độ hụt buộc không gian hạt nhân có số chiều ít nhất $n - m > 0$, nên ánh xạ không phải *đơn ánh*: các đầu vào khác nhau luôn va chập. Muốn chạy ngược một ánh xạ cần đồng thời cả hai tính chất, và vẻ đẹp của mệnh đề trên nằm ở chỗ đối với ma trận vuông, hễ có một tính chất thì ắt có tính chất còn lại.

<!--en:80ba2e75-->
### Giải hệ phương trình tuyến tính trong thực hành

<!--en:93ac79a0-->
Ma trận nghịch đảo là công cụ không thể thiếu trong biến đổi đại số và chứng minh toán học, thế nhưng trong tính toán số ta hầu như không bao giờ lập tường minh nó. Khi cần giải hệ $\mathbf{A}\mathbf{x} = \mathbf{b}$, hãy dùng `np.linalg.solve(A, b)` thay vì `np.linalg.inv(A) @ b`.

<!--en:afc834f5-->
Có hai lý do chính: tốc độ và độ chính xác. Thứ nhất, `solve` phân rã $\mathbf{A}$ một lần thành các ma trận tam giác (*phân rã LU*, tốn khoảng $n^3/3$ phép nhân–cộng) rồi giải nhanh hai hệ tam giác. Tính tường minh $\mathbf{A}^{-1}$ tốn xấp xỉ $n^3$ phép nhân–cộng, gấp ba lần khối lượng công việc trước cả khi kịp nhân với $\mathbf{b}$. Thứ hai, `solve` có tính *ổn định ngược*: nghiệm máy tính ra là nghiệm chính xác của một hệ bị nhiễu nhẹ mà các phần tử chỉ lệch khỏi $\mathbf{A}$ và $\mathbf{b}$ ở mức sai số làm tròn dấu phẩy động. Nhờ đó chuẩn phần dư $\|\mathbf{A}\mathbf{x} - \mathbf{b}\|$ luôn giữ ở cỡ độ chính xác máy nhân với $\|\mathbf{A}\|\,\|\mathbf{x}\|$ (theo chuẩn phổ ở :numref:`subsec_lin-algebra-norms`). Cách tính `inv(A) @ b` không có đảm bảo nào như thế; phần dư của nó có thể phình lớn hơn tới hệ số bằng *số điều kiện* $\kappa(\mathbf{A})$, đại lượng đo mức độ $\mathbf{A}$ tiến gần tới suy biến (:numref:`subsec_mdl-condition-number`).

<!--en:e22b1ab1-->
Một ma trận nằm gần ngưỡng suy biến tới đâu là thuộc tính nội tại của bản thân bài toán chứ không phải của thuật toán giải. Ở độ chính xác kép (khoảng mười sáu chữ số thập phân), cả hai phương pháp đều có thể đánh mất tới khoảng $\log_{10}\kappa(\mathbf{A})$ chữ số chính xác trong nghiệm $\mathbf{x}$. Đó là cận cho trường hợp xấu nhất chứ không phải dự đoán cứng cho mọi vế phải đơn lẻ, nên hãy xem một ví dụ khét tiếng tiến sát cận này tới mức nào. *Ma trận Hilbert* với các phần tử $h_{ij} = 1/(i + j - 1)$ là bài thử kinh điển về ma trận gần suy biến. Ta chọn $\mathbf{x}_{\textrm{true}} = \mathbf{1}$, lập $\mathbf{b} = \mathbf{H}\mathbf{1}$ với ma trận Hilbert $\mathbf{H}$ kích thước $10 \times 10$, rồi thử khôi phục $\mathbf{x}$ theo cả hai cách.

<!--en:38fe2c05-->
Số điều kiện lên tới $\kappa(\mathbf{H}) \approx 1.6 \cdot 10^{13}$, cảnh báo rằng có thể mất tới mười ba chữ số có nghĩa. Đúng như cam kết, `solve` giữ phần dư sát độ chính xác máy, trong khi `inv` chịu phần dư lớn hơn khoảng mười một bậc độ lớn, khớp ngay với thừa số $\kappa$. Tuy nhiên hãy lưu ý rằng phần dư cực nhỏ không đảm bảo nghiệm thu được chính xác. Cả hai cách đều đánh mất từ mười hai trên mười sáu chữ số trở lên, tiệm cận cận trường hợp xấu nhất, trong đó `inv` vẫn tệ hơn trên một bậc độ lớn.

<!--en:54f467c6-->
Ma trận thưa bổ sung thêm lý do thứ ba mang tính quyết định để không bao giờ nghịch đảo tường minh. Một ma trận kích thước một triệu nhân một triệu nhưng chỉ có năm triệu phần tử khác không nằm gọn nhẹ trong bộ nhớ, trong khi ma trận nghịch đảo của nó thường dày đặc hoàn toàn, đòi hỏi xấp xỉ $10^{12}$ phần tử.

<!--en:9bb07281-->
## Định thức

<!--en:5ebbc395-->
### Diện tích hình bình hành

<!--en:f15aecbb-->
Một ma trận co giãn diện tích theo hệ số bằng bao nhiêu? Hãy nhìn lại :numref:`fig_mdl-la-linear-map`: ma trận xuyên suốt $\mathbf{A}$ đưa hình vuông đơn vị (hai cạnh $\mathbf{e}_1$ và $\mathbf{e}_2$, diện tích $1$) thành hình bình hành có hai cạnh $\mathbf{a}_1 = (1, -1)$ và $\mathbf{a}_2 = (2, 3)$ cùng bốn đỉnh $(0, 0)$, $(1, -1)$, $(3, 2)$ và $(2, 3)$. Hình bình hành ấy nằm vừa khít bên trong hình chữ nhật bao $[0, 3] \times [-1, 3]$ có diện tích $12$. Phần diện tích thừa xung quanh gồm bốn tam giác vuông có các cặp cạnh góc vuông là $1$ và $1$, $2$ và $3$, $1$ và $1$, cùng $2$ và $3$, có tổng diện tích bằng $\tfrac12 + 3 + \tfrac12 + 3 = 7$. Trừ phần thừa đi còn lại diện tích $12 - 7 = 5$ (:numref:`fig_mdl-la-parallelogram-area`, phần (a)). Ma trận $\mathbf{A}$ đã nhân diện tích hình vuông đơn vị lên $5$ lần.

<!--en:129271ae-->
![Ảnh của hình vuông đơn vị qua $\mathbf{A}$ có diện tích bằng $5$. (a) Phương pháp hộp bao: hình chữ nhật $[0, 3] \times [-1, 3]$ diện tích $12$ trừ đi bốn tam giác vuông có tổng diện tích $7$. (b) Cạnh đáy nhân chiều cao: cạnh đáy $\mathbf{a}_1 = (1, -1)$ có độ dài $\sqrt{2}$, pháp tuyến đơn vị $\mathbf{n} = (1, 1)/\sqrt{2}$ vuông góc với đáy và chiều cao của $\mathbf{a}_2 = (2, 3)$ so với đường thẳng đáy là $\mathbf{a}_2\cdot\mathbf{n} = 5/\sqrt{2}$.](../img/mdl-la-parallelogram-area.svg)

<!--en:c6b28fb4-->
Cách cắt gọt các tam giác bao ngoài dùng tốt cho một hình cụ thể, nhưng mỗi cách sắp đặt đỉnh mới lại đòi hỏi vẽ lại sơ đồ mới. Công thức cạnh đáy nhân chiều cao giải quyết gọn mọi trường hợp chỉ trong một nhát cắt. Giả sử hình bình hành có hai cạnh $\mathbf{u} = (p, r)$ và $\mathbf{w} = (q, s)$, tức hai cột của ma trận tổng quát cỡ $2 \times 2$. Cạnh đáy của nó có độ dài $\|\mathbf{u}\|$. Quay $\mathbf{u}$ ngược chiều kim đồng hồ một góc $90^\circ$ cho $\mathbf{R}_{90}\mathbf{u} = (-r, p)$, do đó

<!--en:a641a54d-->
là vector đơn vị vuông góc với cạnh đáy. Theo :numref:`sec_mdl-geometry-linear-algebraic-ops`, thành phần chiếu có dấu của $\mathbf{w}$ dọc theo vector đơn vị $\mathbf{n}$ chính là tích vô hướng $\mathbf{w}\cdot\mathbf{n}$. Về mặt hình học, đây là chiều cao của hình bình hành tính từ cạnh đáy kèm theo dấu: dương khi $\mathbf{w}$ nằm về phía ngược chiều kim đồng hồ so với $\mathbf{u}$ và âm khi nằm về phía thuận chiều kim đồng hồ. Nhân cạnh đáy với chiều cao có dấu cho ta

<!--en:1922899e-->
Thật thuận tiện, độ dài $\|\mathbf{u}\|$ tự triệt tiêu hoàn toàn, để lại một đa thức gọn đẹp theo bốn phần tử ma trận mà không cần rẽ nhánh xét dấu. Với ma trận xuyên suốt của chương, $\|\mathbf{u}\| = \sqrt{2}$, $\mathbf{n} = (1, 1)/\sqrt{2}$ và $\mathbf{w}\cdot\mathbf{n} = 5/\sqrt{2}$, cho diện tích có dấu bằng $5$ (phần (b)), mang dấu dương vì $\mathbf{a}_2$ nằm lệch theo chiều ngược kim đồng hồ tính từ $\mathbf{a}_1$.

<!--en:de3a2cca-->
Ta định nghĩa *định thức* của ma trận kích thước $2 \times 2$ chính là diện tích có dấu này của ảnh hình vuông đơn vị:

<!--en:0d456609-->
Độ lớn $|\det\mathbf{A}|$ là hệ số mà ánh xạ co giãn diện tích, còn dấu của nó ghi nhận liệu ảnh của $\mathbf{e}_1$ và $\mathbf{e}_2$ có giữ nguyên định hướng ngược chiều kim đồng hồ ban đầu hay không. Với $\mathbf{A}$, ta thu được $1 \cdot 3 - 2 \cdot (-1) = 5$. Đổi chỗ hai cột của $\mathbf{A}$ tạo ra ma trận $\left(\begin{smallmatrix}2 & 1\\ 3 & -1\end{smallmatrix}\right)$, căng nên đúng cùng hình bình hành đó nhưng liệt kê hai cạnh theo thứ tự ngược lại, và định thức đảo dấu thành $-2 - 3 = -5$. Với ma trận suy biến $\mathbf{B}$, ta có $2 \cdot 2 - 1 \cdot 4 = 0$: hình vuông đơn vị bị ép dẹt thành đoạn thẳng nối từ $\mathbf{0}$ tới $(3, 6)$ có diện tích bằng không.

<!--en:848ef966-->
:numref:`fig_mdl-la-determinant` đặt ba chế độ này cạnh nhau để đối chiếu: định thức dương bảo toàn định hướng, định thức âm đảo ngược định hướng và định thức bằng không ép sập hình vuông.

<!--en:4a9f4d35-->
![Định thức dưới góc nhìn diện tích có dấu cho ba ví dụ cỡ $2 \times 2$. Hình vuông đơn vị (nét đứt) ánh xạ thành miền căng bởi hai cột. (a) Ma trận $\mathbf{A}$ có định thức $5$: hai cột giữ nguyên thứ tự ngược chiều kim đồng hồ (mũi tên cong). (b) Ma trận $\mathbf{A}$ sau khi tráo hai cột, định thức $-5$: cùng hình bình hành nhưng đảo ngược định hướng. (c) Ma trận $\mathbf{B}$, định thức $0$: hình vuông ép sập thành một đoạn trên đường thẳng $y = 2x$. Phần (c) được vẽ theo tỷ lệ bằng một nửa của (a) và (b).](../img/mdl-la-determinant.svg)

<!--en:17e36f2d-->
Cạnh đáy nhân chiều cao giải quyết trọn vẹn mặt phẳng. Để bước lên không gian $n$ chiều, ta cần thể tích có dấu của hình hộp $n$ chiều.

<!--en:19deaac8-->
### Định thức trong trường hợp tổng quát

<!--en:50bf9252-->
Làm thế nào để định nghĩa thể tích có dấu của khối hộp căng bởi $n$ cột trong $\mathbb{R}^n$? Thay vì cố tính thể tích nhiều chiều bằng cách cắt ghép các khối hình học, ta chọn con đường sáng sủa hơn: viết ra ba tính chất hình học mà mọi khái niệm thể tích có dấu đều phải tuân theo, rồi để chính những tính chất ấy ấn định duy nhất công thức. Xem như hàm của các cột $\mathbf{a}_1, \ldots, \mathbf{a}_n$ trong ma trận kích thước $n \times n$, định thức có ba tính chất:

<!--en:01dbaee4-->
1. **Đa tuyến tính**: tuyến tính riêng theo từng cột khi giữ cố định tất cả các cột còn lại. (Kéo giãn một cạnh của hình hộp làm thể tích co giãn theo cùng hệ số; tách một cạnh thành tổng hai vector cũng tách thể tích tương ứng.)

<!--en:e03a4d28-->
2. **Thay phiên**: bằng không bất cứ khi nào có hai cột giống hệt nhau. (Khi hai cạnh trùng khít lên nhau, hình hộp xẹp xuống thành tấm phẳng số chiều thấp hơn có thể tích bằng không.)

<!--en:956b805b-->
3. **Chuẩn hóa**: $\det \mathbf{I} = 1$. (Khối lập phương đơn vị có thể tích bằng $1$.)

<!--en:b6e0b864-->
Hãy kiểm tra rằng công thức cỡ $2 \times 2$ là $ps - qr$ thỏa mãn cả ba tính chất: tuyến tính theo $(p, r)$ và theo $(q, s)$, triệt tiêu mỗi khi $(p, r) = (q, s)$ và bằng $1$ tại $\mathbf{I}$. Chỉ riêng từ ba tiên đề này đã suy ra ngay hai hệ quả mạnh mẽ: quy tắc đổi dấu khi tráo cột và công thức tường minh chứng minh rằng có tối đa một hàm thỏa mãn cả ba tiên đề.

<!--en:e81896dc-->
Thứ nhất, **tráo chỗ hai cột bất kỳ làm đảo dấu định thức**. Để thấy lý do, hãy đặt $\mathbf{u} + \mathbf{w}$ vào hai vị trí cột rồi khai triển nhờ tính đa tuyến tính:

<!--en:fb1d0fad-->
Vế trái, số hạng đầu và số hạng cuối đều chứa hai cột giống hệt nhau nên cùng triệt tiêu theo tính thay phiên. Phần còn lại là

<!--en:1985a9c6-->
Đổi chỗ hai cạnh của hình hộp làm đảo ngược định hướng của nó, đúng như ta đã thấy ở phần (b) của :numref:`fig_mdl-la-determinant`.

<!--en:d0745cfc-->
Thứ hai, ba tính chất trên xác định hoàn toàn công thức tính. Hãy khai triển từng cột theo cơ sở chuẩn dưới dạng $\mathbf{a}_j = \sum_i a_{ij}\,\mathbf{e}_i$ rồi áp dụng tính đa tuyến tính lần lượt qua từng cột. Phép khai triển biến $\det\mathbf{A}$ thành tổng lớn gồm các số hạng $a_{i_1 1} a_{i_2 2} \cdots a_{i_n n}\, \det(\mathbf{e}_{i_1}, \ldots,
\mathbf{e}_{i_n})$, mỗi số hạng ứng với một cách chọn chỉ số hàng $i_j$ ở từng cột $j$. Bất cứ khi nào có hai chỉ số hàng được chọn trùng nhau, số hạng tương ứng triệt tiêu do tính thay phiên. Khi cả $n$ chỉ số hàng đôi một phân biệt, dãy $\mathbf{e}_{i_1}, \ldots, \mathbf{e}_{i_n}$ chỉ là một cách sắp xếp lại các cột của $\mathbf{I}$, nên thực hiện liên tiếp các bước tráo cột sẽ đưa $\det(\mathbf{e}_{i_1}, \ldots, \mathbf{e}_{i_n})$ về $\pm 1$.

<!--en:5410d3d0-->
Trong trường hợp $2 \times 2$, với hai cột $\mathbf{a}_1 = p\,\mathbf{e}_1 +
r\,\mathbf{e}_2$ và $\mathbf{a}_2 = q\,\mathbf{e}_1 + s\,\mathbf{e}_2$, khai triển có bốn số hạng. Hai số hạng lặp lại vector cơ sở tự triệt tiêu, chỉ còn lại

<!--en:6c7fa41c-->
thu lại đúng công thức diện tích có dấu ta đã tìm bằng hình học. Trong trường hợp tổng quát, $\det\mathbf{A}$ là tổng có dấu trên mọi cách chọn mỗi hàng một phần tử và mỗi cột một phần tử. Ký hiệu $\sigma(j)$ là chỉ số hàng được chọn ở cột thứ $j$, ta thu được *công thức hoán vị*:

<!--en:b9681263-->
trong đó $\sigma$ chạy qua toàn bộ $n!$ hoán vị của $\{1, \ldots, n\}$, còn $\operatorname{sgn}(\sigma) = \det(\mathbf{e}_{\sigma(1)}, \ldots,
\mathbf{e}_{\sigma(n)})$ bằng $+1$ nếu $\sigma$ cần một số chẵn lần tráo đổi và bằng $-1$ nếu cần một số lẻ lần tráo đổi. Vì mọi hàm thỏa mãn ba tiên đề đều bắt buộc bằng công thức này nên chỉ có tối đa một hàm định thức duy nhất.

<!--en:51ea03c0-->
Ở đây chúng ta không chứng minh đầy đủ chiều tồn tại. Điểm tinh vi nằm ở việc chứng minh $\operatorname{sgn}(\sigma)$ xác định tốt (không một hoán vị nào vừa phân tích được thành số chẵn vừa phân tích được thành số lẻ các phép tráo đổi), một kết quả đại số tiêu chuẩn ta trích dẫn từ :cite:`Horn.Johnson.2012`. Một khi đã có tính bất biến chẵn lẻ ấy, công thức trên thỏa mãn trọn vẹn cả ba tiên đề: mỗi số hạng chứa đúng một phần tử từ mỗi cột (cho tính đa tuyến tính), trên ma trận $\mathbf{I}$ chỉ duy nhất hoán vị đồng nhất sống sót (cho điều kiện chuẩn hóa) và tính thay phiên suy ra từ cùng lập luận chẵn lẻ đó (ta lược bỏ chi tiết).

<!--en:2a8a6a19-->
Hãy để ý rằng tiên đề chuẩn hóa chỉ xuất hiện ở bước cuối cùng của phép suy dẫn. Nhận xét ấy đem lại một công cụ sắc bén hơn mà ta sẽ dùng ngay ở tiểu mục kế tiếp: nếu $f$ là hàm đa tuyến tính và thay phiên *bất kỳ* theo các cột, cùng quy tắc đổi dấu khi tráo cột và cùng phép khai triển ở trên đều áp dụng nguyên vẹn, biến mỗi nhân tử $f(\mathbf{e}_{\sigma(1)}, \ldots, \mathbf{e}_{\sigma(n)})$ thành $\operatorname{sgn}(\sigma)\,f(\mathbf{I})$. Hệ quả là

<!--en:4377af8b-->
Nói ngắn gọn, mọi hàm đa tuyến tính thay phiên theo các cột đều chỉ là một bội vô hướng của định thức.

<!--en:17f8019e-->
Đối với các phép tính tay cỡ nhỏ, nhóm các số hạng của :eqref:`eq_mdl-det-permutation` theo chỉ số hàng được chọn ở cột $1$ sinh ra *khai triển theo phần bù đại số*: mỗi phần tử $a_{i1}$ nhân với định thức của ma trận con kích thước $(n-1) \times (n-1)$ thu được khi xóa hàng $i$ và cột $1$, kèm theo dấu đan xen $(-1)^{i+1}$. Với ma trận kích thước $3 \times 3$

<!--en:651fa5cf-->
khai triển dọc theo cột đầu tiên cho ta

<!--en:4d867e72-->
Như vậy $\mathbf{M}$ biến khối lập phương đơn vị trong $\mathbb{R}^3$ thành hình hộp có thể tích bằng $8$.

<!--en:438e7575-->
Đối với ma trận tam giác, định thức rút gọn một cách ngoạn mục: nó đơn giản là tích các phần tử nằm trên đường chéo chính. Trong tất cả các quy tắc tính định thức, đây là quy tắc cần khắc cốt ghi tâm nhất. Giả sử $\mathbf{U}$ là ma trận tam giác trên, sao cho $u_{ij} = 0$ mỗi khi $i > j$. Trong công thức hoán vị, một số hạng khác không phải chọn từ mỗi cột một phần tử nằm ở các hàng đôi một khác nhau. Ở cột $1$, phần tử khác không duy nhất nằm tại hàng $1$. Sang cột $2$, hàng $1$ đã được dùng còn các hàng $3, \ldots, n$ đều bằng không, buộc ta phải chọn hàng $2$. Tiếp tục sang các cột kế tiếp, chỉ duy nhất hoán vị đường chéo sống sót mà không cần phép tráo đổi nào, do đó

<!--en:bffb2d81-->
Chạy ngược cùng lập luận ấy từ cột thứ $n$ về cột đầu sẽ chứng minh cho ma trận tam giác dưới. Tuyệt hơn nữa, quy tắc này mở rộng thẳng sang ma trận khối. Hãy xét ma trận *tam giác trên theo khối* $\left(\begin{smallmatrix}\mathbf{D}_1 & *\\ \mathbf{0} &
\mathbf{D}_2\end{smallmatrix}\right)$ có hai khối vuông trên đường chéo là $\mathbf{D}_1$ và $\mathbf{D}_2$ không nhất thiết tự chúng là tam giác. Bất kỳ số hạng hoán vị khác không nào cũng phải chọn các phần tử ở những cột thuộc $\mathbf{D}_1$ nằm ngay trong các hàng thuộc $\mathbf{D}_1$, bởi toàn bộ khối bên dưới bằng không. Lựa chọn đó dùng hết sạch các hàng của $\mathbf{D}_1$, buộc các cột còn lại phải chọn phần tử từ những hàng của $\mathbf{D}_2$; khối ngoài đường chéo $*$ không bao giờ góp mặt. Mỗi hoán vị sống sót tách thành một cặp hoán vị độc lập trên hai khối, dấu của chúng nhân với nhau và tổng phân tích gọn thành tích:

<!--en:3f8d92cb-->
:numref:`fig_mdl-la-triangular-det` đánh dấu những phần tử tham gia vào định thức trong từng trường hợp.

<!--en:b0f5f31c-->
![Những phần tử đi vào giá trị định thức. (a) Trong ma trận tam giác trên, các số không nằm dưới đường chéo loại bỏ mọi hoán vị trừ hoán vị đường chéo, nên định thức bằng tích các phần tử đường chéo. (b) Trong ma trận tam giác trên theo khối, khối không giam mọi hoán vị sống sót nằm gọn trong hai khối đường chéo $\mathbf{D}_1$ và $\mathbf{D}_2$. Các phần tử đánh dấu $*$ không bao giờ xuất hiện trong kết quả.](../img/mdl-la-triangular-det.svg)

<!--en:fb686b2e-->
Hai quy tắc này đóng vai trò cốt tử trong học máy hiện đại chứ không chỉ trong các bài tính tay. Một dòng chuẩn hóa biến đổi biến ngẫu nhiên đơn giản đi qua mạng nơ-ron khả nghịch và phải tính log-định thức của ma trận Jacobi tại mỗi bước, bởi công thức đổi biến chia mật độ xác suất cho hệ số co giãn thể tích cục bộ (:numref:`subsec_mdl-change-of-variables`). Vì vậy các kiến trúc dòng luôn được thiết kế sao cho mỗi tầng có ma trận Jacobi dạng tam giác hoặc tam giác khối: khi ấy log-định thức thu gọn thành tổng của $n$ logarit vô hướng, tránh được khối lượng xấp xỉ $n^3/3$ phép nhân–cộng của một ma trận tổng quát.

<!--en:35df33fe-->
Một tính chất đối xứng hữu ích khác là phép chuyển vị giữ nguyên định thức: $\det\mathbf{A}^\top = \det\mathbf{A}$. Trong công thức hoán vị viết cho $\mathbf{A}^\top$, mỗi số hạng có dạng $\operatorname{sgn}(\sigma)\prod_j a_{j\sigma(j)}$. Đặt $j = \sigma^{-1}(i)$ viết lại tích đó thành $\prod_i a_{\sigma^{-1}(i)\, i}$, chính là số hạng của $\mathbf{A}$ ứng với hoán vị ngược $\sigma^{-1}$. Vì hoàn tác một chuỗi phép tráo đổi cần đúng bấy nhiêu phép tráo đổi, ta có $\operatorname{sgn}(\sigma^{-1}) = \operatorname{sgn}(\sigma)$. Hai tổng do đó chứa đúng cùng các số hạng như nhau, nghĩa là mọi mệnh đề phát biểu cho cột của định thức đều đúng nguyên vẹn cho hàng.

<!--en:d9c2034b-->
Với $n!$ số hạng, công thức hoán vị thuần túy là công cụ lý thuyết và không bao giờ dùng để tính số ngoài những ma trận cực nhỏ. Các thư viện số tính định thức bằng cách phân rã ma trận thành các nhân tử tam giác (giống như trong `solve`) rồi nhân các phần tử đường chéo lại, hiệu chỉnh dấu theo số lần đổi chỗ hàng, với chi phí chỉ khoảng $n^3/3$ phép nhân–cộng.

<!--en:7bcbc3b1-->
### Tính nhân tính

<!--en:baa6705a-->
Nếu $\mathbf{B}$ co giãn diện tích theo hệ số $\det\mathbf{B}$ và $\mathbf{A}$ co giãn diện tích theo hệ số $\det\mathbf{A}$, thì tác động $\mathbf{B}$ trước rồi tới $\mathbf{A}$ hẳn phải co giãn diện tích theo tích của hai hệ số. Hãy kiểm tra trên hai ví dụ. Với ma trận xuyên suốt của chương, $\mathbf{A}^2 =
\left(\begin{smallmatrix}-1 & 8\\ -4 & 7\end{smallmatrix}\right)$ có $\det\mathbf{A}^2 = -7 + 32 = 25 = 5^2$. Với phép hợp ở :numref:`subsec_mdl-composition`, ta có $\det(\mathbf{R}_{90}\mathbf{T}) = 0 \cdot
1 - (-1) \cdot 1 = 1$, khớp với $\det\mathbf{R}_{90} \cdot \det\mathbf{T} =
1 \cdot 1$.

<!--en:b1af69b0-->
Một bức tranh lát gạch đơn giản giải thích vì sao quy luật này đúng trong trường hợp tổng quát. Hãy phủ một miền phẳng bất kỳ bằng lưới mịn gồm các ô vuông nhỏ li ti. Vì ánh xạ tuyến tính tác động đồng đều khắp không gian, nó biến mỗi ô vuông nhỏ thành một hình bình hành có diện tích gấp $|\det\mathbf{A}|$ lần diện tích ô vuông ban đầu. Hệ quả là ánh xạ tuyến tính co giãn diện tích của *mọi* hình phẳng theo cùng hệ số $|\det\mathbf{A}|$. Tác động $\mathbf{B}$ lên miền có diện tích $V$ tạo ra diện tích $|\det\mathbf{B}|\,V$, rồi tác động tiếp $\mathbf{A}$ sẽ nhân diện tích thành $|\det\mathbf{A}|\,|\det\mathbf{B}|\,V$. Vì ánh xạ hợp $\mathbf{A}\mathbf{B}$ tự nó là một ánh xạ tuyến tính duy nhất nên hệ số co giãn của nó bắt buộc bằng tích trên. Nhờ đặc trưng hóa ở :numref:`subsec_mdl-determinant-general`, ta biến trực giác này thành chứng minh gọn trong ba dòng xử lý trọn vẹn cả phần dấu.

<!--en:d7840a6a-->
**Mệnh đề (tính nhân tính của định thức).** *Với hai ma trận vuông cùng kích thước $\mathbf{A}$ và $\mathbf{B}$,*

<!--en:4f47ae0f-->
**Chứng minh.** Cố định $\mathbf{A}$ và xét $D(\mathbf{B}) = \det(\mathbf{A}\mathbf{B})$ như hàm theo các cột của $\mathbf{B}$. Theo :numref:`subsec_mdl-composition`, cột thứ $j$ của $\mathbf{A}\mathbf{B}$ bằng $\mathbf{A}\mathbf{b}_j$. Vì $\mathbf{A}$ tuyến tính và $\det$ đa tuyến tính nên $D$ đa tuyến tính theo các cột của $\mathbf{B}$. Nếu hai cột của $\mathbf{B}$ trùng nhau thì hai cột tương ứng của $\mathbf{A}\mathbf{B}$ cũng trùng nhau, nên $D(\mathbf{B}) = 0$ và $D$ có tính thay phiên. Mọi hàm đa tuyến tính thay phiên theo các cột đều là bội vô hướng của định thức (:numref:`subsec_mdl-determinant-general`), suy ra

<!--en:1260df23-->
Bốn hệ quả của :eqref:`eq_mdl-det-multiplicative` lặp đi lặp lại xuyên suốt phần còn lại của chương:

<!--en:7f4c4709-->
1. *Định thức giao hoán ngay cả khi ma trận không giao hoán.* Vì định thức là những số vô hướng thông thường, $\det(\mathbf{A}\mathbf{B}) =
   \det\mathbf{A}\,\det\mathbf{B} = \det\mathbf{B}\,\det\mathbf{A} =
   \det(\mathbf{B}\mathbf{A})$. Với phép quay và phép trượt đã xét, $\mathbf{R}_{90}\mathbf{T} \neq \mathbf{T}\mathbf{R}_{90}$, nhưng cả hai tích đều có định thức bằng $1$.

<!--en:9a085680-->
2. *Bất biến đồng dạng.* Với mọi ma trận khả nghịch $\mathbf{V}$, áp dụng hệ quả 1 cho hai nhân tử $\mathbf{V}\mathbf{A}$ và $\mathbf{V}^{-1}$ cho $\det(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) =
   \det(\mathbf{V}^{-1}\mathbf{V}\mathbf{A}) = \det\mathbf{A}$. Ma trận $\mathbf{V}\mathbf{A}\mathbf{V}^{-1}$ đơn giản là ánh xạ $\mathbf{A}$ viết trong hệ tọa độ có các trục là các cột của $\mathbf{V}^{-1}$, mà việc đổi hệ tọa độ thì không thể làm thay đổi hệ số co giãn thể tích.

<!--en:b785ed27-->
3. *Định thức của ma trận nghịch đảo.* Nếu $\mathbf{A}$ khả nghịch, chọn $\mathbf{B} =
   \mathbf{A}^{-1}$ cho $\det\mathbf{A}\,\det\mathbf{A}^{-1} =
   \det\mathbf{I} = 1$. Do đó mọi ma trận khả nghịch đều thỏa mãn $\det\mathbf{A} \neq 0$ và $\det\mathbf{A}^{-1} = 1/\det\mathbf{A}$ (với ma trận xuyên suốt của chúng ta là $1/5 = 0.2$).

<!--en:e90cc334-->
4. *Ma trận trực giao.* Kết hợp tính nhân tính với $\det\mathbf{Q}^\top = \det\mathbf{Q}$ trên đẳng thức $\mathbf{Q}^\top\mathbf{Q} =
   \mathbf{I}$ cho ta

   $$
   \det(\mathbf{Q})^2 = \det(\mathbf{Q}^\top)\det(\mathbf{Q})
    = \det(\mathbf{Q}^\top\mathbf{Q}) = \det(\mathbf{I}) = 1,
   $$

   suy ra $\det\mathbf{Q} = \pm 1$. Các chuyển động rắn không bao giờ làm đổi thể tích, và dấu của định thức phân biệt rạch ròi phép quay bảo toàn định hướng ($\det = +1$) với phép đối xứng gương đảo ngược định hướng ($\det = -1$) trên mặt phẳng (:numref:`subsec_mdl-orthogonal-matrices`).

<!--en:12aa97d1-->
### Tính khả nghịch và định thức

<!--en:d5dc1dea-->
Định thức bổ sung điều kiện tương đương thứ năm vào định lý khả nghịch ở :numref:`subsec_mdl-inverses`, và đây là điều kiện duy nhất gói gọn trong một con số đơn lẻ. Trong không gian hai chiều, sự tương đương thấy ngay tức khắc: diện tích có dấu $ps - qr$ triệt tiêu khi và chỉ khi hai cột cùng nằm trên một đường thẳng qua gốc tọa độ (hoặc một cột bằng $\mathbf{0}$), nghĩa là khi và chỉ khi hai cột phụ thuộc tuyến tính. Khẳng định tương tự nghiệm đúng ở mọi số chiều.

<!--en:e980c79b-->
**Mệnh đề (tính khả nghịch và định thức).** *Ma trận $\mathbf{A}$ kích thước $n \times n$ khả nghịch khi và chỉ khi $\det\mathbf{A} \neq 0$. Tương đương, $\det\mathbf{A} = 0$ khi và chỉ khi các cột của $\mathbf{A}$ phụ thuộc tuyến tính.*

<!--en:b77b5779-->
**Chứng minh.** Nếu $\mathbf{A}$ khả nghịch thì $\det\mathbf{A}\,\det\mathbf{A}^{-1} = 1$ theo hệ quả 3 của tính nhân tính, nên $\det\mathbf{A} \neq 0$. Ngược lại, giả sử $\mathbf{A}$ không khả nghịch. Theo mệnh đề ở :numref:`subsec_mdl-inverses`, các cột của nó phụ thuộc tuyến tính, nên có một cột biểu diễn được thành tổ hợp tuyến tính của các cột còn lại: $\mathbf{a}_j = \sum_{i \neq j} c_i\mathbf{a}_i$. Khai triển cột thứ $j$ nhờ tính đa tuyến tính cho $\det\mathbf{A} = \sum_{i \neq j} c_i\det(\ldots, \mathbf{a}_i, \ldots)$, trong đó $\mathbf{a}_i$ nay xuất hiện đồng thời ở cả vị trí $i$ lẫn vị trí $j$. Mỗi số hạng đều có hai cột giống hệt nhau nên triệt tiêu hoàn toàn theo tính thay phiên. $\blacksquare$

<!--en:b934f937-->
Với ma trận xuyên suốt chương, $\det\mathbf{A} = 5 \neq 0$ chứng nhận tính khả nghịch; với $\mathbf{B}$, giá trị $\det\mathbf{B} = 0$ xác nhận tính suy biến. Tuy nhiên hãy luôn ghi nhớ điều định lý này *không* hứa hẹn: định thức khác không chỉ đảm bảo $\mathbf{A}^{-1}$ tồn tại về mặt toán học chứ không đảm bảo việc tính nó bằng số là an toàn (:numref:`subsec_mdl-det-limits`).

<!--en:66d12e21-->
### Ma trận khối và cập nhật hạng thấp

<!--en:b05022a0-->
Trong nhiều bài toán, ta đã biết sẵn nghịch đảo của một phần ma trận: nghịch đảo của một khối con, hoặc nghịch đảo của ma trận trước khi chịu một thay đổi nhỏ. Liệu ta có tận dụng lại được kết quả ấy không? Câu trả lời đến từ một bước khử duy nhất thực hiện trên các khối thay vì từng con số riêng lẻ. Hãy chia ma trận vuông $\mathbf{M}$ thành bốn khối $\mathbf{M}_{11}$, $\mathbf{M}_{12}$, $\mathbf{M}_{21}$ và $\mathbf{M}_{22}$, trong đó $\mathbf{M}_{11}$ vuông và khả nghịch. Lấy hàng khối thứ hai trừ đi $\mathbf{M}_{21}\mathbf{M}_{11}^{-1}$ nhân với hàng khối thứ nhất sẽ xóa sạch khối góc dưới bên trái, và bước tương tự trên các cột sẽ xóa sạch khối góc trên bên phải. Viết dưới dạng tích ba ma trận khối:

<!--en:bdd5a9e5-->
như có thể kiểm tra ngay bằng cách nhân ba nhân tử ra. Ma trận $\mathbf{S}$ được gọi là *phần bù Schur* (Schur complement) của $\mathbf{M}_{11}$: đó là phần còn lại của $\mathbf{M}_{22}$ sau khi đã khử khối thứ nhất. Với ma trận xuyên suốt của chúng ta khi chia thành các khối cỡ $1 \times 1$, ta có $\mathbf{S} = 3 - (-1) \cdot 1^{-1} \cdot 2
= 5$.

<!--en:8ef1edc6-->
Hai nhân tử bên ngoài đều là ma trận tam giác có toàn số một trên đường chéo nên mỗi nhân tử đều có định thức bằng $1$. Tính nhân tính cùng quy tắc định thức khối lập tức cho $\det\mathbf{M} = \det\mathbf{M}_{11}\,\det\mathbf{S}$ (trong ví dụ là $1 \cdot 5$), đồng thời $\mathbf{M}$ khả nghịch khi và chỉ khi $\mathbf{S}$ khả nghịch. Nghịch đảo của mỗi nhân tử bên ngoài thu được đơn giản bằng cách đổi dấu khối ngoài đường chéo của nó. Do đó lấy nghịch đảo ba nhân tử theo thứ tự đảo ngược cho ta

<!--en:a6773a5a-->
Khối dưới bên phải của $\mathbf{M}^{-1}$ đơn giản là $\mathbf{S}^{-1}$, còn khối trên bên trái bằng $\mathbf{M}_{11}^{-1} +
\mathbf{M}_{11}^{-1}\mathbf{M}_{12}\mathbf{S}^{-1}\mathbf{M}_{21}\mathbf{M}_{11}^{-1}$. Tuy nhiên không có gì bắt buộc ta phải khử từ góc trên bên trái trước. Nếu khử $\mathbf{M}_{22}$ trước, vai trò các khối đổi chỗ cho nhau và khối trên bên trái của $\mathbf{M}^{-1}$ hiện ra dưới dạng nghịch đảo của phần bù Schur còn lại là $\mathbf{M}_{11} -
\mathbf{M}_{12}\mathbf{M}_{22}^{-1}\mathbf{M}_{21}$. Ma trận ấy sẽ tái ngộ chúng ta dưới vai trò ma trận hiệp phương sai có điều kiện của phân phối Gauss nhiều chiều trong :numref:`subsec_mdl-mvn-conditioning`.

<!--en:6a979864-->
Hai biểu thức cùng mô tả khối trên bên trái bắt buộc phải bằng nhau, và sự đồng nhất này hữu ích đến bất ngờ. Giả sử ta đã biết $\mathbf{A}^{-1}$ của ma trận $\mathbf{A}$ kích thước $n \times n$, sau đó $\mathbf{A}$ thay đổi thêm một lượng có hạng $k$ viết dưới dạng $\mathbf{U}\mathbf{W}^\top$ với $\mathbf{U}, \mathbf{W} \in \mathbb{R}^{n \times k}$. Hãy chọn bốn khối $\mathbf{M}_{11} = \mathbf{A}$, $\mathbf{M}_{12} = -\mathbf{U}$, $\mathbf{M}_{21} = \mathbf{W}^\top$ và $\mathbf{M}_{22} = \mathbf{I}_k$. Khi đó một phần bù Schur là $\mathbf{A} + \mathbf{U}\mathbf{W}^\top$, còn phần bù Schur kia là ma trận kích thước $k \times k$ bằng $\mathbf{I}_k +
\mathbf{W}^\top\mathbf{A}^{-1}\mathbf{U}$. Cho hai biểu thức của khối trên bên trái bằng nhau sinh ra *đồng nhất thức Woodbury*:

<!--en:adcadb91-->
Một biến đổi hạng $k$ trên ma trận chỉ làm ma trận nghịch đảo thay đổi một lượng có hạng tối đa bằng $k$, và để tìm lượng thay đổi đó chỉ cần nghịch đảo một ma trận cỡ $k \times k$. Khi đã có sẵn $\mathbf{A}^{-1}$, bước cập nhật chỉ tốn cỡ $n^2k$ phép nhân–cộng thay vì $n^3$ của một lần nghịch đảo mới từ đầu. Khi $\mathbf{A}$ là ma trận đường chéo, giải hệ tuyến tính với $\mathbf{A} + \mathbf{U}\mathbf{W}^\top$ chỉ tốn chi phí cỡ $nk^2$. Hai cách khử khối cũng cho hai biểu thức của $\det\mathbf{M}$, từ đó suy ra $\det(\mathbf{A} + \mathbf{U}\mathbf{W}^\top)
= \det\mathbf{A}\,\det(\mathbf{I}_k +
\mathbf{W}^\top\mathbf{A}^{-1}\mathbf{U})$. Với $k = 1$, phép nghịch đảo bên trong thu về phép chia một số vô hướng, và đồng nhất thức mang tên *công thức Sherman–Morrison*:

<!--en:303f7d9e-->
Công thức này giải thích vì sao mô hình bình phương tối thiểu có thể tiếp nhận thêm hoặc loại bỏ từng mẫu dữ liệu một cách trực tuyến: mỗi mẫu chỉ làm $\mathbf{X}^\top\mathbf{X}$ thay đổi một số hạng hạng một. Bài tập :exref:`ex_mdl-geometry-linear-algebraic-ops-det-rank-one-update` vận dụng cả công thức định thức lẫn nghịch đảo này vào một tầng dòng chuẩn hóa.

<!--en:0d8038f6-->
### Giới hạn của định thức

<!--en:2e9891f6-->
Biết $\det\mathbf{A} \neq 0$ cho ta khẳng định ma trận khả nghịch, nhưng lại chẳng cho biết chút gì về việc ma trận nằm *gần* ngưỡng ép sập không gian đến đâu hay ép theo những phương nào. Hai ví dụ đối cực làm rõ nhận xét này từ hai chiều ngược nhau. Thứ nhất, ma trận đơn vị co giãn $0.1\,\mathbf{I}_{400}$ có điều kiện tốt hết mức có thể với nghịch đảo $10\,\mathbf{I}_{400}$, thế nhưng định thức $10^{-400}$ của nó nhỏ đến nỗi bị tràn dưới về không trong biểu diễn dấu phẩy động độ chính xác kép. Thứ hai, ma trận trượt cực đoan $\left(\begin{smallmatrix}1 & 10^8\\ 0 & 1\end{smallmatrix}\right)$ có định thức bằng đúng $1$, thế nhưng chỉ cần thay đổi phần tử góc dưới bên trái đi $10^{-8}$ đã biến nó thành suy biến (:exref:`ex_mdl-geometry-linear-algebraic-ops-det-near-singular`).

<!--en:ee7d19fe-->
Dưới đây, chúng ta tính cả hai định thức (dùng `slogdet` cho ma trận đầu để lấy dấu và log-độ lớn an toàn) cùng các giá trị suy biến của ma trận trượt. Trước khi chạy ô mã, hãy thử đoán xem NumPy sẽ báo hạng bằng bao nhiêu cho ma trận trượt *chưa hề bị nhiễu*.

<!--en:7f5e9e4c-->
Đúng như dự đoán, hàm `det` trên $0.1\,\mathbf{I}_{400}$ tràn dưới thành `0.0`, trong khi `slogdet` tính nhẹ nhàng $400 \ln 0.1 \approx -921.03$. Ma trận trượt nguyên gốc có định thức bằng $1$, còn ma trận trượt sau khi làm nhiễu có định thức bằng $0$ tới mức làm tròn, ấy vậy mà `matrix_rank` lại báo hạng bằng $1$ cho *cả hai*. Trong số học chính xác, ma trận trượt nguyên gốc có hạng $2$, nhưng hai giá trị suy biến của nó xấp xỉ $10^8$ và $10^{-8}$. NumPy xem mọi giá trị suy biến là bằng không một khi nó tụt xuống dưới tích giữa giá trị suy biến lớn nhất, kích thước ma trận và độ chính xác máy, ở đây là $10^8 \cdot 2 \cdot 2.2 \cdot 10^{-16} \approx 4 \cdot
10^{-8}$. Mặc dù các phần tử của ma trận trượt được lưu chính xác tuyệt đối, phép tính dấu phẩy động với những con số cỡ $10^8$ vẫn sinh ra sai số làm tròn quanh mức $10^{-8}$, nên xét về mặt tính toán số thì ma trận trượt này không thể phân biệt với một ma trận suy biến.

<!--en:9b1a240e-->
Một con số đơn lẻ không tài nào nắm bắt nổi cách một ma trận kéo giãn và nén ép không gian dọc theo các phương khác nhau. Để nhìn rõ từng phương ấy, ta cần tới trị riêng và giá trị suy biến. Với ma trận xuyên suốt $\mathbf{A}$, hai trị riêng là $2 \pm i$, có tích bằng $5 = \det\mathbf{A}$ (:numref:`sec_mdl-eigendecompositions`), còn hai giá trị suy biến xấp xỉ $3.618$ và $1.382$, có tích bằng $5 = |\det\mathbf{A}|$ (:numref:`sec_mdl-svd-low-rank`). Thực chất với mọi ma trận vuông, định thức luôn bằng tích các trị riêng (tính cả bội đại số và các cặp nghiệm phức), còn $|\det\mathbf{A}|$ luôn bằng tích các giá trị suy biến. Chính *tỷ số* giữa giá trị suy biến lớn nhất và giá trị suy biến nhỏ nhất chứ không phải định thức mới đo lường mức độ ma trận tiến gần tới việc ép sập không gian, và tìm các hệ số theo phương đó là nhiệm vụ tiếp theo của chúng ta.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:fe527adf-->
Mỗi ma trận là một ánh xạ tuyến tính được xác định hoàn toàn từ các cột của nó, nơi ghi lại vị trí mới của các trục tọa độ chuẩn, và phép nhân ma trận đơn giản là phép hợp nối các ánh xạ tuyến tính đọc theo chiều từ phải sang trái. Ký hiệu Einstein cùng `einsum` thống nhất tích vô hướng, tích ma trận, vết và các phép co tensor đa trục như cơ chế chú ý trong transformer dưới một quy tắc chỉ số duy nhất.

<!--en:65a75cea-->
Mọi ma trận kích thước $m \times n$ đều xác định một không gian cột gồm những đầu ra vươn tới được và một không gian hạt nhân gồm những đầu vào bị đưa về không, gắn kết với nhau qua định lý hạng–độ hụt $\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$: một tầng kích thước $256 \times 784$ tất yếu xóa bỏ ít nhất $528$ chiều đầu vào. Đối với ma trận vuông, các cột độc lập tuyến tính, không gian hạt nhân tầm thường, đủ hạng, định thức khác không và tồn tại nghịch đảo đều tương đương nhau. Định thức đo hệ số có dấu mà ánh xạ co giãn thể tích; nó nhân với nhau qua phép hợp ánh xạ và bằng tích các phần tử đường chéo đối với mọi ma trận tam giác. Một bước khử khối sinh ra phần bù Schur, cho phép tính định thức và nghịch đảo của ma trận khối cũng như nghịch đảo của ma trận sau cập nhật hạng thấp thông qua đồng nhất thức Woodbury. Dù vậy, định thức khác không tuy đảm bảo nghịch đảo tồn tại nhưng lại không thể cho biết ma trận nằm gần ngưỡng suy biến tới mức nào, câu hỏi dẫn thẳng sang trị riêng và giá trị suy biến.

<!--en:2294243a-->
## Bài tập

<!--en:ef3b01db-->
1. **Những ánh xạ bảo toàn góc.** Quay mọi vector embedding bằng cùng một ma trận trực giao giữ nguyên toàn bộ các độ tương đồng cosin. Bài toán này tìm tất cả những ánh xạ tuyến tính có tính chất đó.
    1. Hãy tìm điều kiện trên các cột của ma trận vuông $\mathbf{A}$ để $\mathbf{A}\mathbf{e}_1$ và $\mathbf{A}\mathbf{e}_2$ trực giao với nhau. Hãy chỉ ra rằng $\mathbf{A} = \operatorname{diag}(1, 10)$ thỏa mãn điều kiện đó nhưng làm thay đổi góc giữa $(1, 1)$ và $(1, -1)$.
    1. Giả sử ma trận khả nghịch $\mathbf{A}$ bảo toàn góc giữa mọi cặp vector khác không. Hãy áp dụng giả thiết này cho các cặp $\mathbf{e}_i, \mathbf{e}_j$ và $\mathbf{e}_i + \mathbf{e}_j, \mathbf{e}_i - \mathbf{e}_j$ với $i \neq j$ để chứng minh $\mathbf{A}^\top\mathbf{A} = c^2\mathbf{I}$ với một hằng số $c > 0$ nào đó, tức $\mathbf{A} = c\mathbf{Q}$ với $\mathbf{Q}$ trực giao. Ngược lại, hãy chứng minh mọi ma trận có dạng như thế đều bảo toàn mọi độ tương đồng cosin.
    1. Bây giờ giả sử $\|\mathbf{A}\mathbf{x}\| = \|\mathbf{x}\|$ với mọi $\mathbf{x}$. Hãy khai triển $\|\mathbf{x} + \mathbf{y}\|^2$ và $\|\mathbf{x} - \mathbf{y}\|^2$ để chứng minh $\mathbf{A}$ bảo toàn mọi tích vô hướng, từ đó suy ra $\mathbf{A}$ là ma trận trực giao.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-angle-preserving`

<!--en:a04e760e-->
1. **Hạng của tích hai ma trận.** Một bộ tự mã hóa tuyến tính đưa đầu vào $d$ chiều đi qua tầng ẩn có độ rộng $k < d$ theo ánh xạ $\mathbf{x} \mapsto \mathbf{W}_2\mathbf{W}_1\mathbf{x}$ với $\mathbf{W}_1 \in \mathbb{R}^{k \times d}$ và $\mathbf{W}_2 \in \mathbb{R}^{d \times k}$.
    1. Cho ma trận $\mathbf{A}$ kích thước $m \times n$ và ma trận $\mathbf{B}$ kích thước $n \times p$. Hãy chứng minh không gian cột của $\mathbf{A}\mathbf{B}$ nằm trong không gian cột của $\mathbf{A}$, đồng thời không gian hạt nhân của $\mathbf{B}$ nằm trong không gian hạt nhân của $\mathbf{A}\mathbf{B}$. Hãy dùng khẳng định đầu tiên và kết hợp định lý hạng–độ hụt với khẳng định thứ hai để chứng minh $\operatorname{rank}(\mathbf{A}\mathbf{B}) \le
       \min(\operatorname{rank}\mathbf{A}, \operatorname{rank}\mathbf{B})$.
    1. Hãy suy ra $\mathbf{W}_2\mathbf{W}_1$ có hạng tối đa bằng $k$. Số chiều nhỏ nhất có thể của không gian hạt nhân của nó là bao nhiêu? Số chiều lớn nhất của một không gian con mà trên đó bộ tự mã hóa khôi phục chính xác tuyệt đối mọi đầu vào bằng bao nhiêu?
    1. Hãy dựng một ma trận kích thước $2 \times 3$ và một ma trận kích thước $3 \times 2$, cả hai đều có hạng bằng hai, sao cho tích kích thước $2 \times 2$ của chúng chỉ có hạng bằng một.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-rank-of-product`

<!--en:7cb82b50-->
1. **Các ma trận giao hoán với phép quay.** Nhìn chung tích hai ma trận không giao hoán. Bài tập này tìm các ngoại lệ giao hoán được với $\mathbf{R}_{90}$.
    1. Hãy tìm tất cả các ma trận $\mathbf{X}$ kích thước $2 \times 2$ thỏa mãn $\mathbf{X}\mathbf{R}_{90} = \mathbf{R}_{90}\mathbf{X}$ và chứng minh chúng đều có dạng $\left(\begin{smallmatrix}p & -q\\ q & p\end{smallmatrix}\right)
       = p\mathbf{I} + q\mathbf{R}_{90}$.
    1. Dùng $\mathbf{R}_{90}^2 = -\mathbf{I}$, hãy chứng minh $(p\mathbf{I} + q\mathbf{R}_{90})(r\mathbf{I} + s\mathbf{R}_{90}) =
       (pr - qs)\,\mathbf{I} + (ps + qr)\,\mathbf{R}_{90}$, cho thấy các ma trận này nhân với nhau hệt như số phức $p + qi$.
    1. Với $(p, q) \neq (0, 0)$, hãy chứng minh $p\mathbf{I} + q\mathbf{R}_{90} =
       \sqrt{p^2 + q^2}\,\mathbf{R}_\phi$ ứng với góc $\phi$ xác định bởi $(\cos\phi, \sin\phi) = (p, q)/\sqrt{p^2 + q^2}$, tức một phép quay kèm co giãn. Hãy tính định thức của nó và kết luận ma trận luôn khả nghịch trừ khi $p = q = 0$.
    1. Ma trận xuyên suốt $\mathbf{A}$ có giao hoán với $\mathbf{R}_{90}$ hay không? Hãy tính trực tiếp cả hai tích.
   :exlabel:`ex_mdl-linear-maps-commute-rotation`

<!--en:05419465-->
1. **Phép đối xứng gương Householder.** Cho vector đơn vị $\mathbf{u}$ trong $\mathbb{R}^n$ và đặt $\mathbf{H} = \mathbf{I} - 2\mathbf{u}\mathbf{u}^\top$.
    1. Hãy chứng minh $\mathbf{H}$ đối xứng và trực giao, $\mathbf{H}\mathbf{u} = -\mathbf{u}$ và $\mathbf{H}\mathbf{x} =
       \mathbf{x}$ với mọi $\mathbf{x}$ vuông góc với $\mathbf{u}$, nghĩa là $\mathbf{H}$ thực hiện phép đối xứng gương qua siêu phẳng có pháp tuyến $\mathbf{u}$.
    1. Hãy viết $\mathbf{H} = \mathbf{I} - 2\mathbf{P}$ với $\mathbf{P} = \mathbf{u}\mathbf{u}^\top$ và giải thích công thức này dựa trên phép chiếu lên $\mathbf{u}$ ở :numref:`sec_mdl-geometry-linear-algebraic-ops`: biểu thức $\mathbf{x} - 2\mathbf{P}\mathbf{x}$ tác động thế nào lên thành phần của $\mathbf{x}$ dọc theo phương $\mathbf{u}$?
    1. Hãy chứng minh $\det\mathbf{H} = -1$. Để làm điều đó, hãy bổ sung $\mathbf{u}$ thành một cơ sở trực chuẩn xếp làm các cột của ma trận trực giao $\mathbf{Q} = [\mathbf{u}\
       \mathbf{q}_2 \cdots \mathbf{q}_n]$, tính $\mathbf{Q}^\top\mathbf{H}\mathbf{Q}$ rồi áp dụng tính nhân tính.
    1. Hãy tìm vector đơn vị $\mathbf{u}$ mà phép đối xứng gương qua nó biến $(3, 4)$ thành $(5, 0)$ (gợi ý: $\mathbf{u}$ song song với hiệu $(3, 4) - (5, 0)$), viết tường minh ma trận $\mathbf{H}$ và kiểm tra $\det\mathbf{H} = -1$. Những phép đối xứng gương thuộc loại này, áp dụng lần lượt qua từng cột, chính là cách các thư viện số phân rã một ma trận thành tích của nhân tử trực giao và nhân tử tam giác.
   :exlabel:`ex_mdl-linear-maps-householder`

<!--en:c1a671fe-->
1. [code] **Định thức và trạng thái gần suy biến.** Một ma trận vuông khả nghịch khi và chỉ khi định thức của nó khác không. Độ lớn của định thức đo lường tốt tới đâu mức độ ma trận tiến sát trạng thái suy biến?
    1. Hãy dùng tính đa tuyến tính để chứng minh $\det(c\mathbf{A}) = c^n\det\mathbf{A}$ với ma trận $\mathbf{A}$ kích thước $n \times n$ và số vô hướng $c$, rồi kiểm tra đồng nhất thức này bằng mã nguồn trên ma trận $\mathbf{M}$ ở :eqref:`eq_mdl-det-3x3` với $c = 2$.
    1. Hãy sinh ngẫu nhiên một ma trận tam giác dưới kích thước $n \times n$ có các phần tử trên và dưới đường chéo là biến Gauss chuẩn tắc độc lập, ứng với $n = 20$, $100$ và $1000$. Hãy đối chiếu giá trị logarit do `np.linalg.slogdet` trả về với tổng logarit của trị tuyệt đối các phần tử đường chéo, vốn chính xác tới giới hạn làm tròn theo quy tắc tam giác. Bắt đầu từ giá trị $n$ nào thì hai kết quả lệch nhau, và lệch bao nhiêu tại $n = 1000$? Hãy tính `np.linalg.cond` tại $n = 20$ và $n = 100$ rồi giải thích nguyên nhân thất bại. (Hàm thư viện không hề biết ma trận có dạng tam giác; nó vẫn phân rã kèm tráo hàng như với mọi ma trận khác.)
    1. Nội dung bài học khẳng định rằng chỉ cần thay đổi $10^{-8}$ ở phần tử góc dưới bên trái đã làm ma trận trượt $\left(\begin{smallmatrix}1 & 10^8\\ 0 &
       1\end{smallmatrix}\right)$ trở nên suy biến. Hãy kiểm chứng khẳng định đó và chứng minh không có thay đổi nào nhỏ hơn trên một phần tử đơn lẻ làm được điều ấy.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-det-near-singular`

<!--en:054f5081-->
1. **Định thức của cập nhật hạng một.** ● Một *dòng phẳng* :cite:`rezende2015variational` biến đổi $\mathbf{z} \in \mathbb{R}^d$ theo công thức $f(\mathbf{z}) = \mathbf{z} + \mathbf{u}\,h(\mathbf{w}\cdot\mathbf{z} + b)$ với các vector $\mathbf{u}, \mathbf{w}$, số vô hướng $b$ và hàm phi tuyến vô hướng $h$. Tính mật độ xác suất của $f(\mathbf{z})$ đòi hỏi định thức của ma trận Jacobi $\mathbf{I} + h'(\mathbf{w}\cdot\mathbf{z} + b)\,\mathbf{u}\mathbf{w}^\top$.
    1. Hãy dùng tính đa tuyến tính và tính thay phiên để chứng minh $\det(\mathbf{u}\mathbf{w}^\top) = 0$ đối với các ma trận kích thước $n \times n$ khi $n \ge 2$.
    1. Hãy kiểm chứng hai phép phân rã khối
       $$\begin{aligned}\begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{w}^\top & 1\end{bmatrix} &= \begin{bmatrix}\mathbf{I} & \mathbf{0}\\ \mathbf{w}^\top & 1\end{bmatrix}\begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{0}^\top & 1 + \mathbf{w}\cdot\mathbf{u}\end{bmatrix} \\ &= \begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{0}^\top & 1\end{bmatrix}\begin{bmatrix}\mathbf{I} + \mathbf{u}\mathbf{w}^\top & \mathbf{0}\\ \mathbf{w}^\top & 1\end{bmatrix}.\end{aligned}$$
       Hãy dùng công thức hoán vị :eqref:`eq_mdl-det-permutation` để chứng minh một ma trận có cột cuối cùng bằng $\mathbf{e}_{n+1}$ thì có định thức đúng bằng định thức khối góc trên bên trái kích thước $n \times n$. Từ :eqref:`eq_mdl-det-multiplicative` và quy tắc tam giác, hãy suy ra $\det(\mathbf{I} + \mathbf{u}\mathbf{w}^\top) = 1 + \mathbf{w}\cdot\mathbf{u}$.
    1. Hãy viết biểu thức logarit trị tuyệt đối định thức Jacobi của một dòng phẳng và so sánh chi phí tính biểu thức đó với chi phí tính định thức tổng quát cỡ $d \times d$. Với $h = \tanh$, những giá trị nào của $\mathbf{u}\cdot\mathbf{w}$ giữ cho ma trận Jacobi khả nghịch tại mọi $\mathbf{z}$?
    1. Hãy dùng công thức Sherman–Morrison :eqref:`eq_mdl-sherman-morrison` để viết nghịch đảo của ma trận Jacobi $\mathbf{I} + c\,\mathbf{u}\mathbf{w}^\top$, trong đó $c = h'(\mathbf{w}\cdot\mathbf{z} + b)$. Hãy kiểm tra rằng công thức nghịch đảo mất hiệu lực tại đúng những giá trị $c$ làm định thức triệt tiêu, đồng thời đếm số phép nhân–cộng cần thiết để nhân ma trận nghịch đảo ấy với một vector. Nghịch đảo ma trận Jacobi chưa phải ánh xạ ngược của bản thân $f$: hãy chỉ ra rằng việc khôi phục $\mathbf{z}$ từ $f(\mathbf{z})$ quy về giải duy nhất một phương trình vô hướng theo ẩn $\mathbf{w}\cdot\mathbf{z}$.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-det-rank-one-update`

<!--en:55a1533f-->
1. [code] **Quy ước tổng Einstein cho cơ chế chú ý.** Giả sử ba tensor truy vấn, khóa và giá trị lần lượt có kích thước $(n_b, n_h, n_q, d_h)$, $(n_b, n_h, n_k, d_h)$ và $(n_b, n_h, n_k, d_h)$.
    1. Hãy viết chuỗi chỉ số `einsum` cho điểm chú ý $s_{bhit} = \sum_j
       q_{bhij}k_{bhtj}$ và cho tổng có trọng số của các giá trị $o_{bhij} =
       \sum_t p_{bhit}\,v_{bhtj}$, trong đó $p_{bhit}$ là các trọng số chú ý, rồi kiểm tra cả hai đối chiếu với toán tử `@` kết hợp `swapaxes`.
    1. Hãy đếm số phép nhân–cộng của từng phép co dưới dạng tích các kích thước. Hãy so sánh chúng với số phép nhân–cộng khi áp dụng một ánh xạ tuyến tính kích thước $d_h \times d_h$ lên mọi truy vấn, và tìm số lượng khóa $n_k$ mà vượt quá ngưỡng đó phép tính điểm chú ý sẽ tốn kém hơn.
    1. Hãy viết $\operatorname{tr}(\mathbf{A}^\top\mathbf{A})$, $\operatorname{tr}(\mathbf{A}\mathbf{A}^\top)$ và $\sum_{ij}
       a_{ij}^2$ thành ba lời gọi `einsum` riêng cho một ma trận ngẫu nhiên cỡ $3 \times 5$ và kiểm tra rằng cả ba cho cùng kết quả. Đẳng thức nào trong hai đẳng thức nối ba biểu thức ấy là trường hợp riêng của :eqref:`eq_mdl-trace-cyclic`, và vì sao đẳng thức còn lại nghiệm đúng?
   :exlabel:`ex_mdl-linear-maps-einsum-attention`

<!--en:883f609c-->
[Thảo luận](https://d2l.discourse.group/t/36855)

<!--en:3a462572-->
Ma trận dưới góc nhìn ánh xạ tuyến tính<br>**hình học theo cột · hợp ánh xạ và einsum · định lý hạng–độ hụt · tính khả nghịch · định thức và co giãn thể tích**

<!--en:2ccd0091-->
::: {.slide title="Khi nào một tầng tuyến tính làm mất thông tin?"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:a4515305-->
- **Từ hàng sang cột:** Đọc $\mathbf{A}\mathbf{x}$ theo hàng cho thấy $m$ phép kiểm tra siêu phẳng, trong khi đọc theo cột cho thấy các trục tọa độ đầu vào đáp xuống đâu.

<!--en:7dd06f83-->
- **Nút cổ chai số chiều:** Một tầng Fashion-MNIST kích thước $256 \times 784$ xuất ra ít số hơn lượng nó nhận vào, ép sập ít nhất $784 - 256 = 528$ phương về không.

<!--en:f88f65a6-->
- **Khả nghịch so với suy biến:** Ma trận xuyên suốt $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ đảo ngược được, trong khi $\mathbf{B} = \left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$ gộp chung $(1, 1)$ và $(0, 3)$ vào $(3, 6)$.

<!--en:7a50eed7-->
::: {.slide title="Cột chính là ảnh của các trục tọa độ"}

<!--en:7378b465-->
[Hình học theo cột]{.kicker}

<!--en:c95d81c5-->
- **Tác động lên các vector cơ sở:** Viết $\mathbf{x} = x\mathbf{e}_1 + y\mathbf{e}_2$ cho thấy $\mathbf{A}\mathbf{x}$ là tổ hợp có trọng số các cột của $\mathbf{A}$:
  $$\mathbf{A}\mathbf{x} = x\,\mathbf{A}\mathbf{e}_1 + y\,\mathbf{A}\mathbf{e}_2$$

<!--en:5c606fcd-->
- **Ma trận xuyên suốt $\mathbf{A}$:** Cột 1 là $\mathbf{A}\mathbf{e}_1 = (1, -1)$ và cột 2 là $\mathbf{A}\mathbf{e}_2 = (2, 3)$, nên $\mathbf{v} = (2, -1)$ ánh xạ thành $2(1, -1) - (2, 3) = (0, -5)$.

<!--en:f7483625-->
- **Bảo toàn cấu trúc lưới:** Vì $\mathbf{A}(\alpha\mathbf{x} + \beta\mathbf{y}) = \alpha\mathbf{A}\mathbf{x} + \beta\mathbf{A}\mathbf{y}$, đường thẳng biến thành đường thẳng, gốc tọa độ giữ cố định ($\mathbf{A}\mathbf{0} = \mathbf{0}$) và hình vuông đơn vị biến thành hình bình hành.

<!--en:6856f3c0-->
::: {.slide title="Sáu tác động hình học lên hình vuông đơn vị"}

<!--en:0dc7da6f-->
[Bộ sưu tập ánh xạ tuyến tính]{.kicker}

<!--en:0e50d297-->
- **Ánh xạ đủ hạng so với hụt hạng:** Co giãn, phép quay $\mathbf{R}_{90} = \left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$, phép trượt $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ và phép đối xứng gương biến hình vuông đơn vị thành hình bình hành 2 chiều, trong khi phép chiếu (e) và hai cột phụ thuộc tuyến tính (f) ép bẹp cả mặt phẳng xuống đường thẳng 1 chiều.

<!--en:cde0f5df-->
- **Tầng affine ($\mathbf{W}\mathbf{x} + \mathbf{b}$):** Phép cộng hệ số điều chỉnh khác không làm dịch chuyển gốc tọa độ ($\mathbf{0} \mapsto \mathbf{b}$), biến tầng affine thành một ánh xạ tuyến tính theo sau bởi một phép tịnh tiến.

<!--en:92d5d6a9-->
::: {.slide title="Phép nhân ma trận chính là hợp nối ánh xạ"}

<!--en:bfe139b3-->
[Hợp nối ánh xạ]{.kicker}

<!--en:997c5c2b-->
- **Hợp nối đọc từ phải sang trái:** Tác động $\mathbf{B}$ trước rồi $\mathbf{A}$ sau lên $\mathbf{v}$ đúng bằng tác động ma trận tích $\mathbf{A}\mathbf{B}$ có cột thứ $j$ là $\mathbf{A}\mathbf{b}_j$:
  $$\bigl(\mathbf{A}(\mathbf{B}\mathbf{v})\bigr)_i = \sum_k \Bigl(\sum_j a_{ij} b_{jk}\Bigr) v_k = \bigl((\mathbf{A}\mathbf{B})\mathbf{v}\bigr)_i$$

<!--en:1c505a47-->
- **Thứ tự quyết định kết quả ($\mathbf{R}_{90}\mathbf{T} \neq \mathbf{T}\mathbf{R}_{90}$):** Trượt rồi quay đưa $\mathbf{e}_1 \mapsto (0, 1)$, trong khi quay rồi trượt đưa $\mathbf{e}_1 \mapsto (1, 1)$.

<!--en:3dc4cd27-->
- **Tính kết hợp:** Đẳng thức $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$ tự động nghiệm đúng vì phép hợp hàm có tính kết hợp.

<!--en:de1a609b-->
::: {.slide title="Ma trận trực giao bảo toàn độ dài và góc"}

<!--en:06b2e4b5-->
[Chuyển động rắn]{.kicker}

<!--en:a4cbebd2-->
- **Các cột trực chuẩn ($\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$):** Ma trận vuông $\mathbf{Q}$ bảo toàn tích vô hướng $(\mathbf{Q}\mathbf{x})\cdot(\mathbf{Q}\mathbf{y}) = \mathbf{x}^\top\mathbf{Q}^\top\mathbf{Q}\mathbf{y} = \mathbf{x}\cdot\mathbf{y}$, độ dài và góc.

<!--en:a02cd1ee-->
- **Nghịch đảo hai phía ($\mathbf{Q}^{-1} = \mathbf{Q}^\top$):** Trong $\mathbb{R}^2$, chỉ có phép quay $\mathbf{R}_\phi$ và phép đối xứng gương là trực giao.

<!--en:d8d9bdc3-->
- **Độ dài bằng nhau là điều kiện cốt yếu:** $\operatorname{diag}(1, 10)$ có hai cột vuông góc nhưng bẻ góc $90^\circ$ thành $169^\circ$.

<!--en:ce3a1bc9-->
::: {.slide title="Quy ước tổng Einstein thống nhất các phép co tensor"}

<!--en:a85bae55-->
[Ký hiệu chỉ số]{.kicker}

<!--en:c58ab825-->
- **Một quy tắc cho mọi phép nhân:** Nhân các phần tử rồi lấy tổng trên những chỉ số bị lược bỏ sau mũi tên `->`.

<!--en:ceabed54-->
- **Bất biến hoán vị vòng quanh của vết:** $\operatorname{tr}(\mathbf{A}\mathbf{B}) = \sum_{i,j} a_{ij}b_{ji} = \operatorname{tr}(\mathbf{B}\mathbf{A})$, suy ra $\operatorname{tr}(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) = \operatorname{tr}(\mathbf{A})$.

<!--en:303d5503-->
::: {.slide title="Phép co cơ chế chú ý đa đầu bằng einsum"}

<!--en:1a9930ea-->
[Ký hiệu chỉ số trong thực hành]{.kicker}

<!--en:5bfc4938-->
- **Đặt tên rõ trục giữ lại và trục lấy tổng:** Chuỗi `'bhij,bhtj->bhit'` giữ nguyên batch $b$, đầu chú ý $h$, truy vấn $i$, khóa $t$ và lấy tổng dọc theo chiều đặc trưng $j$.

<!--en:a865184c-->
- **Cạm bẫy thứ tự co tensor:** Tính $\mathbf{A}(\mathbf{B}\mathbf{v})$ chỉ tốn $2n^2$ phép toán so với $n^3$ khi tính $(\mathbf{A}\mathbf{B})\mathbf{v}$.

<!--en:9fa0b371-->
::: {.slide title="Không gian cột và không gian hạt nhân của ma trận"}

<!--en:43a8f470-->
[Các không gian con cơ bản]{.kicker}

<!--en:5dac562f-->
- **Không gian cột ($\operatorname{col}\mathbf{A} \subseteq \mathbb{R}^m$):** Bao tuyến tính của các cột trong $\mathbf{A}$, chính là tập hợp mọi đầu ra vươn tới được $\{\mathbf{A}\mathbf{x} : \mathbf{x} \in \mathbb{R}^n\}$.

<!--en:fffa38c6-->
- **Không gian hạt nhân ($\ker\mathbf{A} \subseteq \mathbb{R}^n$):** Không gian con gồm những đầu vào bị ép về không, $\{\mathbf{x} \in \mathbb{R}^n : \mathbf{A}\mathbf{x} = \mathbf{0}\}$, chứa mọi vector trực giao với tất cả các hàng của $\mathbf{A}$.

<!--en:9562901d-->
- **Ví dụ suy biến $\mathbf{B} = \left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$:** Vì $\mathbf{b}_1 = 2\mathbf{b}_2$, không gian cột $\operatorname{col}\mathbf{B}$ là đường thẳng $y = 2x$ còn $\ker\mathbf{B}$ là đường thẳng qua $(1, -2)$: hai đầu vào $(1, 1)$ và $(0, 3)$ sai khác nhau $(1, -2)$ nên va chập tại $(3, 6)$.

<!--en:4f686ff0-->
::: {.slide title="Định lý hạng–độ hụt: bảo toàn số chiều"}

<!--en:dcd9166e-->
[Hạng và số chiều]{.kicker}

<!--en:510fc8af-->
- **Bảo toàn số chiều:** Với mọi $\mathbf{A} \in \mathbb{R}^{m \times n}$, ta có $\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$.

<!--en:0daece81-->
- **Chứng minh bằng bổ sung cơ sở:** Bổ sung cơ sở $\mathbf{w}_1, \ldots, \mathbf{w}_k$ của $\ker\mathbf{A}$ thêm các vector $\mathbf{u}_1, \ldots, \mathbf{u}_{n-k}$ sẽ cho các ảnh độc lập tuyến tính $\mathbf{A}\mathbf{u}_i$ sinh ra $\operatorname{col}\mathbf{A}$.

<!--en:0fe5068b-->
- **Các tầng thắt cổ chai:** Tầng kích thước $256 \times 784$ có $\operatorname{rank}\mathbf{A} \le 256$, buộc $\dim\ker\mathbf{A} \ge 528$.

<!--en:feed87e7-->
::: {.slide title="Hạng hàng bằng hạng cột và phân rã thắt cổ chai"}

<!--en:68730bc0-->
[Hạng và cổ chai]{.kicker}

<!--en:666c3ae6-->
- **Phân rã hạng $r$ ($\mathbf{A} = \mathbf{G}\mathbf{H}$):** Ma trận $\mathbf{G} \in \mathbb{R}^{m \times r}$ chứa cơ sở không gian cột còn $\mathbf{H} \in \mathbb{R}^{r \times n}$ chứa hệ số biểu diễn cơ sở không gian hàng, chứng minh hạng hàng bằng hạng cột.

<!--en:da617ab1-->
- **Lưu trữ hạng thấp:** Dạng tích $\mathbf{G}\mathbf{H}$ chỉ lưu $r(m+n)$ con số thay vì $mn$.

<!--en:a677fb01-->
::: {.slide title="Ma trận nghịch đảo và công thức tường minh cỡ 2×2"}

<!--en:f61c5022-->
[Tính khả nghịch]{.kicker}

<!--en:2a2425ac-->
- **Nghịch đảo hai phía ($\mathbf{A}^{-1}\mathbf{A} = \mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$):** Khôi phục duy nhất đầu vào qua $\mathbf{x} = \mathbf{A}^{-1}(\mathbf{A}\mathbf{x})$.

<!--en:3803a2fc-->
- **Công thức tường minh cỡ $2 \times 2$:** Khi $ps - qr \neq 0$, ta có $\mathbf{A}^{-1} = \frac{1}{ps - qr}\left(\begin{smallmatrix}s & -q \\ -r & p\end{smallmatrix}\right)$.

<!--en:2273acbd-->
- **Ma trận xuyên suốt $\mathbf{A}$:** Giá trị $ps - qr = 5$ cho $\mathbf{A}^{-1} = \frac{1}{5}\left(\begin{smallmatrix}3&-2\\1&1\end{smallmatrix}\right)$, đưa $(0, -5) \mapsto (2, -1)$.

<!--en:c0c943b4-->
::: {.slide title="Định lý ma trận khả nghịch cho ánh xạ vuông"}

<!--en:f61c5022-2-->
[Tính khả nghịch]{.kicker}

<!--en:67096cfd-->
Đối với ma trận vuông $\mathbf{A}$ kích thước $n \times n$, tính đơn ánh và tính toàn ánh lên $\mathbb{R}^n$ tương đương với nhau, gắn kết trọn vẹn các điều kiện không gian con:

<!--en:41657c37-->
**Mệnh đề (ma trận khả nghịch).** Với ma trận $\mathbf{A}$ kích thước $n \times n$, các điều kiện sau tương đương:
(i) $\mathbf{A}$ khả nghịch; (ii) các cột của $\mathbf{A}$ độc lập tuyến tính; (iii) $\ker\mathbf{A} = \{\mathbf{0}\}$; (iv) $\operatorname{rank}\mathbf{A} = n$.

<!--en:b4af9dcc-->
- **Dựng $\mathbf{A}^{-1}$ từng cột một:** Khi $\operatorname{rank}\mathbf{A} = n$, ta có $\operatorname{col}\mathbf{A} = \mathbb{R}^n$ và $\ker\mathbf{A} = \{\mathbf{0}\}$, nên phương trình $\mathbf{A}\mathbf{x} = \mathbf{e}_j$ có nghiệm duy nhất $\mathbf{x}_j$ cho từng trục; ghép $\mathbf{X} = [\mathbf{x}_1 \cdots \mathbf{x}_n]$ cho $\mathbf{A}\mathbf{X} = \mathbf{I}$ và $\mathbf{X}\mathbf{A} = \mathbf{I}$.

<!--en:75e16ae6-->
- **Vì sao ma trận chữ nhật không có nghịch đảo hai phía:** Nếu $m > n$ (ma trận cao) thì $\operatorname{rank}\mathbf{A} \le n < m$ nên ánh xạ không bao giờ toàn ánh; nếu $n > m$ (ma trận rộng) thì $\dim\ker\mathbf{A} \ge n - m > 0$ nên luôn có các đầu vào phân biệt va chập nhau.

<!--en:f6ba87ed-->
::: {.slide title="Quy tắc tính toán số: giải hệ tuyến tính chứ đừng nghịch đảo"}

<!--en:23e7d6f0-->
[Đại số tuyến tính số]{.kicker}

<!--en:6014bc63-->
- **Tốc độ và ổn định ngược:** Hàm `np.linalg.solve(A, b)` phân rã $\mathbf{A}$ qua LU trong $\sim n^3/3$ phép toán và đảm bảo phần dư đạt độ chính xác máy $\|\mathbf{A}\hat{\mathbf{x}} - \mathbf{b}\|$, trong khi `np.linalg.inv(A) @ b` tốn $\sim n^3$ phép toán và có thể phóng đại phần dư lên tới $\kappa(\mathbf{A})$ lần:

<!--en:bf2bbb4a-->
**Tính điều kiện so với tính ổn định:** Trên ma trận Hilbert có điều kiện xấu cỡ $10 \times 10$ ($\kappa \approx 1.6 \times 10^{13}$), `solve` đạt phần dư $10^{-16}$ trong khi `inv` để lại phần dư $10^{-5}$; ngoài ra với ma trận thưa, `inv` phá hủy tính thưa khi lấp đầy bộ nhớ bằng các phần tử dày đặc.

<!--en:ba3adce1-->
::: {.slide title="Định thức 2×2 dưới góc nhìn diện tích có dấu của hình bình hành"}

<!--en:a2f35155-->
[Định thức]{.kicker}

<!--en:f86ef4d2-->
- **Cạnh đáy nhân chiều cao có dấu:** Với hai cột $\mathbf{u} = (p, r)$ và $\mathbf{w} = (q, s)$, quay $\mathbf{u}$ góc $+90^\circ$ cho pháp tuyến đơn vị $\mathbf{n} = (-r, p)/\|\mathbf{u}\|$.

<!--en:4928f5e1-->
- **Độ dài tự triệt tiêu gọn gàng:** Chiếu $\mathbf{w}$ lên $\mathbf{n}$ cho chiều cao có dấu, nên diện tích bằng:
  $$\det\begin{bmatrix}p & q \\ r & s\end{bmatrix} = \|\mathbf{u}\|(\mathbf{w}\cdot\mathbf{n}) = ps - qr$$

<!--en:1410ea70-->
- **Ma trận xuyên suốt ($\det\mathbf{A} = 5$):** Hộp bao diện tích $12$ trừ đi các tam giác vuông bao quanh diện tích $7$ còn lại $5$, khớp với $1(3) - 2(-1) = 5$.

<!--en:d63303c8-->
::: {.slide title="Dấu định hướng và hiện tượng sập thể tích"}

<!--en:fd5c72fe-->
[Các chế độ hình học]{.kicker}

<!--en:5e7fd4a8-->
- **Ba chế độ hình học:** $|\det\mathbf{A}|$ là hệ số co giãn diện tích: $\det > 0$ bảo toàn định hướng ngược chiều kim đồng hồ (a), $\det < 0$ đảo ngược định hướng khi tráo hai cột (b) và $\det = 0$ ép sập hình vuông thành đoạn thẳng có diện tích bằng không (c).

<!--en:fd5eae36-->
::: {.slide title="Ba tiên đề xác định định thức n chiều"}

<!--en:ca855df1-->
[Định thức tổng quát]{.kicker}

<!--en:db49ba99-->
- **1. Đa tuyến tính theo từng cột:** Nhân co giãn hoặc cộng trên cột thứ $j$ làm co giãn hoặc cộng tương ứng thể tích có dấu.

<!--en:8598049d-->
- **2. Thay phiên ($\det = 0$ khi có hai cột bằng nhau):** Hai cột trùng nhau ép phẳng hình hộp; đổi chỗ hai cột bất kỳ làm đảo dấu định thức.

<!--en:b22da505-->
- **3. Chuẩn hóa ($\det\mathbf{I} = 1$):** Ấn định duy nhất công thức tổng $n!$ hoán vị $\det\mathbf{A} = \sum_\sigma \operatorname{sgn}(\sigma)\prod_j a_{\sigma(j)j}$.

<!--en:da3abd08-->
::: {.slide title="Ma trận tam giác, quy tắc khối và khai triển phần bù đại số"}

<!--en:7b3213d5-->
[Tính định thức]{.kicker}

<!--en:21a305e5-->
- **Lối tắt tam giác:** Chỉ hoán vị đồng nhất $\sigma(j) = j$ tránh được các số không, nên $\det\mathbf{U} = \prod_i u_{ii}$ và $\det\left(\begin{smallmatrix}\mathbf{D}_1 & * \\ \mathbf{0} & \mathbf{D}_2\end{smallmatrix}\right) = \det\mathbf{D}_1\det\mathbf{D}_2$.

<!--en:41328772-->
- **Đối xứng qua chuyển vị:** $\det\mathbf{A}^\top = \det\mathbf{A}$.

<!--en:70de0145-->
- **Dòng chuẩn hóa:** Ma trận Jacobi dạng tam giác biến $\log|\det\mathbf{J}| = \sum_i \log|J_{ii}|$ thành tổng chi phí $O(d)$ thay vì $O(d^3)$.

<!--en:3f46eb86-->
::: {.slide title="Tính nhân tính: co giãn thể tích qua phép hợp ánh xạ"}

<!--en:17bc2979-->
[Tính nhân tính]{.kicker}

<!--en:b86c4527-->
- **Tính nhân tính ($\det(\mathbf{A}\mathbf{B}) = \det\mathbf{A}\det\mathbf{B}$):** Phiếm hàm $D(\mathbf{B}) = \det(\mathbf{A}\mathbf{B})$ đa tuyến tính và thay phiên theo các cột của $\mathbf{B}$, nên $D(\mathbf{B}) = D(\mathbf{I})\det\mathbf{B}$.

<!--en:453372a8-->
- **Các hệ quả then chốt:** Giao hoán vô hướng $\det(\mathbf{A}\mathbf{B}) = \det(\mathbf{B}\mathbf{A})$, bất biến đồng dạng $\det(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) = \det\mathbf{A}$, nghịch đảo $\det(\mathbf{A}^{-1}) = 1/\det\mathbf{A}$ và ma trận trực giao $\det\mathbf{Q} = \pm 1$.

<!--en:c27bee65-->
::: {.slide title="Tiêu chuẩn khả nghịch: det A ≠ 0"}

<!--en:49dee9dc-->
[Tính khả nghịch và thể tích]{.kicker}

<!--en:2639c398-->
**Mệnh đề (tính khả nghịch qua định thức).** Ma trận $\mathbf{A}$ kích thước $n \times n$ khả nghịch khi và chỉ khi $\det\mathbf{A} \neq 0$. Tương đương, $\det\mathbf{A} = 0$ khi và chỉ khi các cột của $\mathbf{A}$ phụ thuộc tuyến tính.

<!--en:70050730-->
- **Chứng minh (cả hai chiều):**
  - Nếu $\mathbf{A}$ khả nghịch thì $\det(\mathbf{A})\det(\mathbf{A}^{-1}) = \det\mathbf{I} = 1$, nên $\det\mathbf{A} = 0$ không thể xảy ra.
  - Nếu $\mathbf{A}$ không khả nghịch thì một cột biểu diễn được thành tổ hợp tuyến tính các cột còn lại, $\mathbf{a}_j = \sum_{i \neq j} c_i \mathbf{a}_i$; khai triển cột thứ $j$ nhờ tính đa tuyến tính tạo ra tổng các định thức mà mỗi số hạng đều có hai cột $\mathbf{a}_i$ trùng nhau nên bằng không.

<!--en:74baa303-->
- **Năm điều kiện tương đương thống nhất cho ma trận cỡ $n \times n$:** Khả nghịch $\iff$ các cột độc lập tuyến tính $\iff$ $\ker\mathbf{A} = \{\mathbf{0}\}$ $\iff$ $\operatorname{rank}\mathbf{A} = n$ $\iff$ $\det\mathbf{A} \neq 0$.

<!--en:3db4b4b5-->
::: {.slide title="Vì sao độ lớn định thức không đo lường tính chất điều kiện"}

<!--en:a6dc8563-->
[Cạm bẫy tính toán số]{.kicker}

<!--en:4503e8cf-->
- **Hai tình huống thất bại đối lập:** Định thức cực nhỏ chưa chắc báo hiệu ma trận gần suy biến, và $\det = 1$ cũng chưa chắc đồng nghĩa ma trận có điều kiện tốt:

<!--en:53e7fd3c-->
- **Tràn số dưới so với tính điều kiện xấu:** Ma trận $0.1\,\mathbf{I}_{400}$ có điều kiện hoàn hảo ($\kappa = 1$, nghịch đảo $10\,\mathbf{I}_{400}$) nhưng `det` bị tràn dưới về `0.0` ($10^{-400}$, buộc phải dùng `slogdet`), trong khi ma trận trượt cực đoan $\left(\begin{smallmatrix}1&10^8\\0&1\end{smallmatrix}\right)$ có $\det = 1$ nhưng mang hai giá trị suy biến $10^8$ và $10^{-8}$, chỉ cách ngưỡng suy biến đúng $10^{-8}$.

<!--en:281d13cb-->
::: {.slide title="Giới thiệu trước: trị riêng so với giá trị suy biến"}

<!--en:84a4f31e-->
[Hướng tới các mục sau]{.kicker}

<!--en:bd5b86d1-->
- **Vì sao một con số vô hướng là không đủ:** Định thức nhân gộp tất cả các hệ số co giãn theo phương qua cả $n$ chiều vào một tích duy nhất, che khuất việc ma trận kéo giãn đều mọi trục hay ép bẹp một trục đồng thời phóng đại trục khác.

<!--en:6919740e-->
- **Ma trận xuyên suốt $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$:**
  - Các trị riêng là $\lambda_{1,2} = 2 \pm i$, có tích $(2+i)(2-i) = 5 = \det\mathbf{A}$ (§{sec_mdl-eigendecompositions}).
  - Các giá trị suy biến là $\sigma_1 \approx 3.618$ và $\sigma_2 \approx 1.382$, có tích $3.618 \times 1.382 = 5 = |\det\mathbf{A}|$ (§{sec_mdl-svd-low-rank}).

<!--en:d5ad3b48-->
- **Khoảng cách thực tới ngưỡng suy biến:** Tỷ số $\kappa(\mathbf{A}) = \sigma_1/\sigma_n$, chứ không phải $\det\mathbf{A}$, đo mức độ ma trận tiến gần tới việc ép sập không gian.

<!--en:bb2516b3-->
::: {.slide title="Kiểm tra khái niệm: ánh xạ tuyến tính, hạng và định thức"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:104562fe-->
1. **Kiểm tra tính giao hoán:** Hai ma trận $\mathbf{D} = \operatorname{diag}(2, 1)$ và phép quay $90^\circ$ là $\mathbf{R}_{90} = \left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ có giao hoán với nhau không? Hãy thử cả hai tích trên $\mathbf{e}_1 = (1, 0)$.

<!--en:1dff751f-->
2. **Vận dụng định lý hạng–độ hụt:** Với $\mathbf{M} = \left(\begin{smallmatrix}1&1\\2&2\end{smallmatrix}\right)$, hãy tìm không gian cột, một vector cơ sở của không gian hạt nhân, hạng và định thức của nó.

<!--en:099cff9e-->
3. **Cổ chai bộ tự mã hóa:** Một bộ tự mã hóa tuyến tính $\mathbf{W}_2\mathbf{W}_1$ ánh xạ $\mathbb{R}^{100} \to \mathbb{R}^{16} \to \mathbb{R}^{100}$. Số chiều nhỏ nhất có thể của $\ker(\mathbf{W}_2\mathbf{W}_1)$ bằng bao nhiêu?

<!--en:7cbf5152-->
**Đáp án:**
**1.** Không: $\mathbf{R}_{90}\mathbf{D}\mathbf{e}_1 = \mathbf{R}_{90}(2, 0) = (0, 2)$, trong khi $\mathbf{D}\mathbf{R}_{90}\mathbf{e}_1 = \mathbf{D}(0, 1) = (0, 1)$.
**2.** Cả hai cột đều bằng $(1, 2)$, nên $\operatorname{col}\mathbf{M}$ là đường thẳng $y = 2x$, $\ker\mathbf{M} = \operatorname{span}\{(1, -1)\}$, $\operatorname{rank}\mathbf{M} = 1$ và $\det\mathbf{M} = 2 - 2 = 0$.
**3.** Không gian trung gian có số chiều $16$, nên $\operatorname{rank}(\mathbf{W}_2\mathbf{W}_1) \le 16$ và $\dim\ker(\mathbf{W}_2\mathbf{W}_1) \ge 100 - 16 = 84$.

<!--en:1d9ec1c6-->
::: {.slide title="Tóm tắt: ma trận dưới góc nhìn ánh xạ tuyến tính"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:af6f9890-->
| Khái niệm | Quy tắc toán học | Ý nghĩa hình học và vai trò trong học sâu |

<!--en:629cc03b-->
| **Góc nhìn theo cột** | $\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j \mathbf{a}_j$, $\mathbf{a}_j = \mathbf{A}\mathbf{e}_j$ | Các cột là ảnh của trục tọa độ; ấn định tác động lên toàn bộ lưới đầu vào |

<!--en:8bfd1242-->
| **Hợp nối và `einsum`** | $(\mathbf{A}\mathbf{B})_{ik} = \sum_j a_{ij}b_{jk}$ | Tác động $\mathbf{B}$ rồi tới $\mathbf{A}$; `einsum` tổng quát hóa phép co cho tensor chú ý 4 chiều |

<!--en:2e0f8046-->
| **Ma trận trực giao** | $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I} \iff \mathbf{Q}^{-1} = \mathbf{Q}^\top$ | Phép quay / đối xứng gương rắn bảo toàn tích vô hướng, chuẩn Euclid và góc |

<!--en:b3423e44-->
| **Định lý hạng–độ hụt** | $\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$ | Số chiều sống sót ($\operatorname{col}\mathbf{A}$) cộng số chiều bị xóa ($\ker\mathbf{A}$) bằng độ rộng đầu vào $n$ |

<!--en:43c9ccb4-->
| **Khả nghịch và `solve`** | $\ker\mathbf{A} = \{\mathbf{0}\} \iff \operatorname{rank}\mathbf{A} = n \iff \det\mathbf{A} \neq 0$ | Ánh xạ vuông song ánh; luôn dùng `solve(A, b)` ($n^3/3$), không dùng `inv(A)` |

<!--en:291b4b39-->
| **Thể tích định thức** | $\det(\mathbf{A}\mathbf{B}) = \det\mathbf{A}\det\mathbf{B}$, $\det\mathbf{U} = \prod_i u_{ii}$ | Hệ số co giãn thể tích có dấu; ma trận Jacobi tam giác giúp tính `slogdet` trong $O(n)$ ở dòng chuẩn hóa |
