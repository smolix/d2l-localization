<!--en:2867bcfd-->
# Tối ưu hóa có ràng buộc

<!--en:0e94fa30-->
Cho tới thời điểm này, mọi tham số mà chúng ta tối ưu đều tự do nhận giá trị thực bất kỳ, nên tìm cực tiểu đồng nghĩa với đi tìm điểm mà tại đó gradient triệt tiêu. Thế nhưng nhiều đại lượng trong học sâu không có sự tự do ấy. Trọng số chú ý phải không âm và có tổng bằng một, gọt gradient chặn chuẩn của bước cập nhật tại một ngưỡng cố định, ngân sách chuẩn giới hạn kích thước vector trọng số, và máy vector hỗ trợ đòi hỏi lề của mọi mẫu huấn luyện tối thiểu bằng một. Khi các biến buộc phải nằm trong một tập chấp nhận được, gradient hiếm khi triệt tiêu tại điểm tối ưu, khiến phép kiểm tra gradient bằng không ở các mục trước không còn dùng được nữa. Làm thế nào để nhận diện một điểm tối ưu dưới các ràng buộc, và làm sao để tính được nó?

<!--en:40c9fac7-->
Gọt gradient mang lại ví dụ cụ thể đơn giản nhất. Giả sử ta muốn gọt vector $\mathbf{y} = (3, 4)$ sao cho chuẩn của nó tối đa bằng $1$. Co giãn nó về độ dài đơn vị trả về $(0.6, 0.8)$, tức điểm thuộc hình tròn đơn vị nằm gần $\mathbf{y}$ nhất. Nói cách khác, $(0.6, 0.8)$ cực tiểu hóa khoảng cách bình phương $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ trên hình tròn $\|\mathbf{x}\| \le 1$, đạt giá trị tối ưu $f = 8$. Thế nhưng gradient tại đó là $(-2.4, -3.2)$, hoàn toàn không gần không chút nào. Điều biến $(0.6, 0.8)$ thành điểm tối ưu là không có phương *được phép* nào làm giảm $f$: mọi dịch chuyển giữ nguyên $\|\mathbf{x}\| \le 1$ đều làm tăng $f$ hoặc giữ nguyên giá trị của nó tới bậc nhất. Để giải quyết những bài toán thuộc loại này, ta cần cả điều kiện thay thế cho điều kiện gradient bằng không lẫn thuật toán thay thế cho hạ gradient thuần túy, vốn tự nó sẽ bước vọt ngay ra ngoài tập chấp nhận được.

<!--en:e2aca00f-->
Điều kiện thay thế cho "gradient bằng không" đưa vào một vô hướng cho mỗi ràng buộc, gọi là *nhân tử* của ràng buộc đó, đo lực mà điểm tối ưu ép lên biên ràng buộc. Tại $(0.6, 0.8)$, biên đẩy ngược lại với cường độ $4$ dọc theo pháp tuyến hướng ra ngoài, sao cho $(-2.4, -3.2) + 4\,(0.6, 0.8) = \mathbf{0}$. Các nhân tử cho ta điều kiện tối ưu bậc nhất: điều kiện Lagrange cho ràng buộc đẳng thức và điều kiện Karush–Kuhn–Tucker (KKT) cho ràng buộc bất đẳng thức. Trong khi đó, phép chiếu ánh xạ $(3, 4)$ về $(0.6, 0.8)$ gợi mở ngay một thuật toán trực tiếp: thực hiện bước gradient thông thường rồi chiếu ngược về điểm chấp nhận được gần nhất. Và khi bức tường biên cứng được thay bằng một hàm phạt có điểm gãy, chẳng hạn số hạng phạt giá trị tuyệt đối mà hồi quy lasso đặt lên từng trọng số, phép chiếu được tổng quát hóa thành *bước cận kề*, kéo các trọng số nhỏ về đúng số không tuyệt đối. Xuyên suốt mục này, tính lồi (:numref:`sec_mdl-convexity`) là chìa khóa biến các điều kiện ấy thành đảm bảo tối ưu toàn cục và bảo đảm các thuật toán hội tụ.

<!--en:c13c2743-->
Ba ý tưởng giữ vai trò xương sống cho toàn mục: các điều kiện KKT cùng tính đủ của chúng cho bài toán lồi, bất đẳng thức góc tù đặc trưng cho phép chiếu và phép cắt ngưỡng mềm.

<!--en:44420906-->
## Ràng buộc đẳng thức và nhân tử Lagrange

<!--en:4d911d1c-->
### Điều kiện tiếp xúc và điều kiện Lagrange

<!--en:22daf9e8-->
Ràng buộc đẳng thức đơn giản hơn bất đẳng thức, nên trước hết ta hãy thay đĩa tròn đặc trong ví dụ gọt gradient bằng đường biên của nó: cực tiểu hóa $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ với $\mathbf{y} = (3, 4)$ trên đường tròn đơn vị, viết dưới dạng $h(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) = 0$. Tổng quát hơn, ta muốn cực tiểu hóa hàm mục tiêu khả vi $f : \mathbb{R}^n \to \mathbb{R}$ thỏa mãn một ràng buộc đẳng thức duy nhất:

<!--en:e4132a97-->
Vì tập chấp nhận được là một mặt (một đường cong trong không gian hai chiều) chứ không phải miền có số chiều đầy đủ, mọi dịch chuyển hợp lệ đều phải nằm lại trên mặt đó.

<!--en:2cdfffbb-->
:numref:`fig_mdl-opt-lagrange-tangency` minh họa dấu hiệu hình học của điểm tối ưu. Giả sử ta đứng tại một điểm chấp nhận được nơi đường mức của $f$ *cắt ngang* đường tròn. Khi đó $\nabla f$ có thành phần khác không dọc theo đường tròn, nên trượt dọc theo đường tròn ngược chiều với thành phần ấy sẽ làm giảm $f$ mà không rời khỏi tập chấp nhận được. Điểm như vậy không thể tối ưu. Điểm tối ưu chỉ có thể xuất hiện tại nơi đường mức *tiếp xúc* với đường tròn, sao cho mọi dịch chuyển dọc theo đường tròn đều giữ nguyên $f$ đến bậc nhất. Vì hai đường cong tiếp xúc có các vector pháp tuyến song song với nhau, $\nabla f$ bắt buộc phải là một bội vô hướng của $\nabla h$ tại điểm tối ưu.

<!--en:c119099e-->
![Cực tiểu hóa $f=\tfrac12\|\mathbf{x}-\mathbf{y}\|^2$ với $\mathbf{y}=(3,4)$ trên đường tròn đơn vị $h(\mathbf{x})=0$. Tại nơi đường mức cắt đường tròn, $\nabla f$ có thành phần dọc theo ràng buộc, tạo ra phương giảm chấp nhận được. Tại $\mathbf{x}^\star=(0.6,0.8)$, đường mức tiếp xúc với đường tròn và $\nabla f=-4\,\nabla h$. Điểm đối tâm $(-0.6,-0.8)$ cũng thỏa mãn điều kiện tiếp xúc với $\nu=-6$ và là điểm cực đại.](../img/mdl-opt-lagrange-tangency.svg)

<!--en:00542f2e-->
**Mệnh đề (điều kiện Lagrange).** *Giả sử $\mathbf{x}^\star$ là điểm cực tiểu cục bộ của $f$ trên $\{\mathbf{x} : h(\mathbf{x}) = 0\}$. Giả sử $f$ khả vi tại $\mathbf{x}^\star$, $h$ khả vi liên tục quanh $\mathbf{x}^\star$ và $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$. Khi đó tồn tại duy nhất một vô hướng $\nu^\star$, gọi là **nhân tử Lagrange**, sao cho*

<!--en:a8e53cd0-->
Diễn đạt bằng lời, gradient của hàm mục tiêu cân bằng với một bội của vector pháp tuyến ràng buộc. Đây chính là điều kiện Lagrange đã chứng minh trong :numref:`subsec_mdl-lagrange`, nơi ràng buộc được viết thành $g(\mathbf{x}) = c$ và điều kiện có dạng $\nabla f = \mu\,\nabla g$. Đặt $h = g - c$ và $\nu = -\mu$ sẽ thống nhất hai biểu thức; ở đây ta dùng dấu cộng vì nó khớp với dấu trong hàm Lagrange sẽ giới thiệu ngay sau đây.

<!--en:8c81616a-->
Kiểm tra điểm tiếp xúc $(0.6, 0.8)$ trong :numref:`fig_mdl-opt-lagrange-tangency`, ta có $\nabla f = \mathbf{x} - \mathbf{y} = (-2.4, -3.2)$ và $\nabla h = \mathbf{x} = (0.6, 0.8)$. Hai vector quả thực cùng phương với $\nabla f = -4\,\nabla h$, suy ra $\nu^\star = 4$.

<!--en:45f64196-->
Giả thiết $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ là ví dụ đầu tiên về một **điều kiện chuẩn tắc ràng buộc**, và đây là yêu cầu thiết yếu chứ không chỉ là chi tiết kỹ thuật. Hãy xét bài toán cực tiểu hóa $f(\mathbf{x}) = x_1$ thỏa mãn $h(\mathbf{x}) = x_1^2 + x_2^2 = 0$. Tập chấp nhận được chỉ gồm một điểm duy nhất $\mathbf{0}$, nên tự động là điểm cực tiểu. Thế nhưng $\nabla f(\mathbf{0}) = (1, 0)$ trong khi $\nabla h(\mathbf{0}) = \mathbf{0}$, nên không nhân tử $\nu^\star$ nào thỏa mãn được :eqref:`eq_mdl-opt-lagrange-condition`. Vì tập chấp nhận được đã suy biến về một điểm đơn độc không có phương tiếp tuyến nào, lập luận tiếp xúc không còn điểm tựa để áp dụng.

<!--en:9cb507a0-->
### Hàm Lagrange

<!--en:075d0b3e-->
Hãy để ý rằng ta có hai ẩn số là $\mathbf{x}$ cùng $\nu$, đi kèm hai yêu cầu: hai gradient cùng phương và điều kiện chấp nhận được. Cả hai yêu cầu có thể gói gọn vào điều kiện dừng của một hàm duy nhất theo $(\mathbf{x}, \nu)$, gọi là **hàm Lagrange**, cộng thêm ràng buộc nhân với nhân tử của nó vào hàm mục tiêu:

<!--en:d2e34577-->
Cho toàn bộ các đạo hàm riêng của $\mathcal{L}$ bằng không dẫn tới

<!--en:0e95aa19-->
khôi phục đồng thời cả :eqref:`eq_mdl-opt-lagrange-condition` lẫn ràng buộc đẳng thức. Bằng cách này, bài toán tối ưu có ràng buộc theo $\mathbf{x}$ trở thành bài toán tìm điểm dừng không ràng buộc theo $(\mathbf{x}, \nu)$.

<!--en:150fe69f-->
Ta hãy giải bài toán đường tròn đơn vị bằng hàm Lagrange. Điều kiện dừng theo $\mathbf{x}$ cho $\nabla_{\mathbf{x}}\mathcal{L} = (\mathbf{x} - \mathbf{y}) + \nu\mathbf{x} = \mathbf{0}$, nên $\mathbf{x} = \mathbf{y}/(1 + \nu)$ phải nằm trên đường thẳng đi qua gốc tọa độ và $\mathbf{y}$. Áp điều kiện chấp nhận được $\|\mathbf{x}\| = 1$ đòi hỏi $|1 + \nu| = \|\mathbf{y}\| = 5$, sinh ra hai nghiệm:

<!--en:ee3fa255-->
* $\nu = 4$: $\mathbf{x} = (0.6, 0.8)$, cách $\mathbf{y}$ một khoảng $4$, với $f = 8$;

<!--en:8446d07f-->
* $\nu = -6$: $\mathbf{x} = (-0.6, -0.8)$, cách $\mathbf{y}$ một khoảng $6$, với $f = 18$.

<!--en:d9631d07-->
Nghiệm thứ hai chính là điểm trên đường tròn nằm *xa* $\mathbf{y}$ nhất. Kết quả này nhấn mạnh một lưu ý quan trọng: điều kiện Lagrange chỉ là điều kiện cần chứ chưa phải điều kiện đủ, bởi nó thỏa mãn tại mọi điểm dừng của $f$ dọc theo mặt ràng buộc, bao gồm cả cực đại và điểm yên ngựa. Ở đây dấu của nhân tử giúp phân biệt điểm cực tiểu với điểm cực đại. Khi chuyển sang ràng buộc bất đẳng thức ở mục con kế tiếp, các điều kiện KKT sẽ biến quy tắc dấu ấy thành định luật tổng quát.

<!--en:6b4aea98-->
Khi có nhiều ràng buộc đẳng thức $h_j(\mathbf{x}) = 0$ với $j = 1, \ldots, p$, mỗi ràng buộc nhận một nhân tử riêng và hàm Lagrange có dạng $\mathcal{L} = f + \sum_j \nu_j h_j$. Miễn là các gradient ràng buộc $\nabla h_j(\mathbf{x}^\star)$ độc lập tuyến tính, lập luận tương tự chỉ ra rằng $\nabla f(\mathbf{x}^\star)$ nằm trong *bao tuyến tính* của các pháp tuyến ràng buộc, nghĩa là gradient hàm mục tiêu cân bằng với một tổ hợp tuyến tính của các gradient ràng buộc.

<!--en:290942e6-->
### Điểm gần nhất trên một siêu phẳng

<!--en:a7816eb9-->
Bài toán có ràng buộc đơn giản nhất với ràng buộc tuyến tính yêu cầu tìm điểm trên một siêu phẳng nằm gần gốc tọa độ nhất: cực tiểu hóa $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|^2$ thỏa mãn $h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = 0$. Cho gradient của $\mathcal{L} = \tfrac12\|\mathbf{x}\|^2 + \nu(\mathbf{a}^\top\mathbf{x} - b)$ bằng không dẫn tới $\mathbf{x} + \nu\mathbf{a} = \mathbf{0}$, nên điểm gần nhất buộc phải nằm dọc theo vector pháp tuyến $\mathbf{a}$. Thay $\mathbf{x} = -\nu\mathbf{a}$ vào phương trình ràng buộc cho $-\nu\|\mathbf{a}\|^2 = b$, ấn định $\nu^\star = -b/\|\mathbf{a}\|^2$. Do đó nghiệm và giá trị tối ưu là

<!--en:904be79b-->
Về mặt hình học, điểm gần nhất nằm ở khoảng cách có dấu $b/\|\mathbf{a}\|$ dọc theo pháp tuyến đơn vị $\mathbf{a}/\|\mathbf{a}\|$, trùng với công thức phép chiếu trong :numref:`sec_mdl-geometry-linear-algebraic-ops`.

<!--en:d86f540d-->
Với $\mathbf{a} = (3, 4)$ và $b = 5$, một lần nữa ta thu được $(0.6, 0.8)$, lần này ứng với $\nu^\star = -0.2$ và $p^\star = \tfrac12$: đường thẳng $3x_1 + 4x_2 = 5$ tiếp xúc với đường tròn đơn vị ngay tại $(0.6, 0.8)$. Hãy lưu ý rằng nhân tử không đơn thuần là biến phụ đại số. Nếu ta dịch nhẹ $b$ từ $5$ lên $5.1$, đẩy đường thẳng ra xa gốc tọa độ thêm một chút, giá trị tối ưu sẽ tăng thêm xấp xỉ $0.02 = -\nu^\star \cdot 0.1$. Như :numref:`subsec_mdl-shadow-prices` sẽ chứng minh ở dạng tổng quát hoàn toàn, đó chính là đại lượng mà nhân tử luôn đo lường: độ nhạy của giá trị tối ưu khi dịch chuyển ràng buộc tương ứng.

<!--en:845d66e9-->
## Ràng buộc bất đẳng thức và điều kiện KKT

<!--en:6d439bac-->
### Ràng buộc hoạt động và không hoạt động

<!--en:a58f414a-->
Hầu hết các ràng buộc trong học máy đều là ràng buộc một phía: chuẩn không vượt quá $r$, xác suất tối thiểu bằng $0$, hoặc ngân sách tài nguyên không bị vượt mức. Ta viết các ràng buộc bất đẳng thức ở dạng chuẩn:

<!--en:a2168a9b-->
sao cho mỗi $g_i$ nhận giá trị âm hẳn ở phần trong của miền và bằng không dọc theo biên. Tại nghiệm $\mathbf{x}^\star$, mọi bất đẳng thức đều rơi vào một trong hai chế độ. Nếu $g_i(\mathbf{x}^\star) < 0$, ràng buộc là **không hoạt động**: nghiệm nằm hẳn ở phần trong của miền nên xét cục bộ ràng buộc không gây tác động nào. Nếu $g_i(\mathbf{x}^\star) = 0$, ràng buộc là **hoạt động**: nghiệm nằm ngay trên biên, nơi bất đẳng thức đóng vai trò như một đẳng thức.

<!--en:a34f5462-->
Gọt gradient minh họa gọn gàng cả hai chế độ. Giả sử ta chiếu vector $\mathbf{y}$ lên hình cầu Euclid bán kính $r$ bằng cách cực tiểu hóa $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ thỏa mãn $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - r^2) \le 0$. Đưa vào nhân tử $\lambda$, điều kiện dừng của $f + \lambda g$ cho $(\mathbf{x} - \mathbf{y}) + \lambda\mathbf{x} = \mathbf{0}$, nên $\mathbf{x} = \mathbf{y}/(1 + \lambda)$ luôn là phép co giãn xuyên tâm của $\mathbf{y}$. Chế độ nào xảy ra tùy thuộc vào $\|\mathbf{y}\|$:

<!--en:9c6e1853-->
* Nếu $\|\mathbf{y}\| \le r$, thì $\mathbf{y}$ đã chấp nhận được và trực tiếp đạt cực tiểu của $f$. Ràng buộc không hoạt động, $\lambda^\star = 0$ và $\mathbf{x}^\star = \mathbf{y}$; chẳng hạn $\mathbf{y} = (0.3, 0.4)$ với $r = 1$ được giữ nguyên.

<!--en:4e5d4527-->
* Nếu $\|\mathbf{y}\| > r$, không điểm trong nào có thể tối ưu, vì bất kỳ cực tiểu trong nào cũng phải là cực tiểu không ràng buộc của $f$, mà cực tiểu không ràng buộc duy nhất lại là điểm không chấp nhận được $\mathbf{y}$. Do đó ràng buộc bắt buộc phải hoạt động, và $\|\mathbf{x}^\star\| = r$ kéo theo $\lambda^\star = \|\mathbf{y}\|/r - 1 > 0$. Với $\mathbf{y} = (3, 4)$ và $r = 1$, ta thu được $\lambda^\star = 4$, $\mathbf{x}^\star = (0.6, 0.8)$ và $p^\star = \tfrac12 \cdot 4^2 = 8$.

<!--en:85e5d559-->
Cả hai trường hợp gộp lại thành một công thức duy nhất:

<!--en:7b0983c6-->
giữ nguyên các vector ngắn và co các vector dài về chuẩn $r$. Khi áp dụng lên vector gradient, đây chính là *gọt gradient* :cite:`Pascanu.Mikolov.Bengio.2013`. Trong mã lệnh, phép chia trường hợp rút gọn thành một hàm `max` duy nhất, và ta có thể kiểm tra trực tiếp rằng tại điểm sau khi gọt, gradient của $f$ bị triệt tiêu đúng bởi $\lambda^\star$ nhân với gradient ràng buộc $\nabla g(\mathbf{x}) = \mathbf{x}$.

<!--en:84fda57e-->
Điều kiện dừng vẫn thỏa mãn dù $\nabla f$ khác không rất xa: gradient mục tiêu $(-2.4, -3.2)$ và lực đẩy của biên $(2.4, 3.2)$ có tổng bằng không, với nhân tử $\lambda^\star = 4$ chính là tỷ số độ dài của chúng.

<!--en:c8995615-->
Hãy chú ý ý nghĩa hình học của dấu nhân tử. Vì $g(\mathbf{x})$ tăng khi đi ra khỏi hình cầu, gradient $\nabla g = \mathbf{x}$ hướng ra phía ngoài. Điều kiện dừng viết dưới dạng $-\nabla f = \lambda\nabla g$ với $\lambda > 0$ cho biết phương đi xuống $-\nabla f$ kéo ra ngoài, trong khi vách biên đẩy ngược trở lại. Nếu $-\nabla f$ lại hướng vào trong, ta hoàn toàn có thể bước vào phần trong hình cầu để làm giảm $f$, nên điểm đó không thể tối ưu. Vì thế nhân tử âm bị loại trừ: $\lambda = -6$ sẽ chọn điểm đối diện xa nhất $(-0.6, -0.8)$ trên đường tròn, tức điểm cực đại chứ không phải cực tiểu trên đĩa tròn. Khác với ràng buộc đẳng thức, vách biên bất đẳng thức chỉ đẩy theo một chiều duy nhất.

<!--en:1430fa5b-->
### Điều kiện Karush–Kuhn–Tucker

<!--en:3d991241-->
Kết hợp cả ràng buộc bất đẳng thức và đẳng thức cho bài toán tối ưu tổng quát:

<!--en:cd35ba8a-->
**Hàm Lagrange** của nó gán một nhân tử cho mỗi ràng buộc, trong đó các nhân tử bất đẳng thức được yêu cầu không âm:

<!--en:06da237d-->
Tại mọi điểm cực tiểu cục bộ $\mathbf{x}^\star$ nơi thỏa mãn một điều kiện chuẩn tắc ràng buộc (sẽ nêu cụ thể ở tiểu mục kế tiếp), tồn tại các nhân tử thỏa mãn bốn **điều kiện Karush–Kuhn–Tucker (KKT)** :cite:`Karush.1939,Kuhn.Tucker.1951`:

<!--en:abfae1b8-->
Ta đã gặp ba điều kiện đầu trong các ví dụ trước: cân bằng gradient, thỏa mãn bản thân các ràng buộc và ràng buộc dấu một chiều đối với nhân tử bất đẳng thức. Điều kiện thứ tư, **độ bù lỏng**, phát biểu rằng với mỗi $i$, ít nhất một trong hai đại lượng $\lambda_i^\star$ và $g_i(\mathbf{x}^\star)$ phải bằng không. Hệ quả là mọi ràng buộc không hoạt động ($g_i(\mathbf{x}^\star) < 0$) tự động nhận $\lambda_i^\star = 0$ và biến mất khỏi phương trình dừng. Cần lưu ý một sự bất đối xứng tinh tế: nhân tử dương đảm bảo ràng buộc đang hoạt động, nhưng một ràng buộc hoạt động vẫn có thể có $\lambda_i^\star = 0$ nếu nó tình cờ chạm vào $\mathbf{x}^\star$ mà không tác dụng lực nào. Trong ví dụ chiếu lên hình cầu, độ bù lỏng mã hóa đúng phép chia hai trường hợp mà ta đã giải tay, và tại $(0.6, 0.8)$ ta có $\lambda^\star g(\mathbf{x}^\star) = 4 \cdot 0 = 0$.

<!--en:bbd23a40-->
:numref:`fig_mdl-opt-kkt-active-set` thể hiện đồng thời hình học của điều kiện dừng và tính chấp nhận được đối ngẫu. Tại điểm tối ưu, phương giảm $-\nabla f$ phải là tổ hợp tuyến tính không âm của các pháp tuyến hướng ra ngoài thuộc các ràng buộc hoạt động. Nói tương đương, $-\nabla f$ nằm trong hình nón sinh bởi các pháp tuyến hướng ra ngoài đó (*nón pháp tuyến*), còn các ràng buộc không hoạt động không đóng góp gì.

<!--en:426e7ac3-->
![Hình học của các điều kiện KKT trên miền chấp nhận được do hai ràng buộc bất đẳng thức xác định. Ở (a), một ràng buộc hoạt động tại $\mathbf{x}^\star$ và ràng buộc kia không hoạt động: $-\nabla f$ cùng hướng với pháp tuyến ngoài của biên hoạt động ứng với $\lambda_1 > 0$, còn $\lambda_2 = 0$. Ở (b), cả hai ràng buộc cùng hoạt động tại một đỉnh góc, nên $-\nabla f$ phải nằm trong nón pháp tuyến tô đậm sinh bởi cả hai pháp tuyến ngoài. Các cung màu cam biểu diễn đường mức của $f$ quanh điểm cực tiểu không ràng buộc (+).](../img/mdl-opt-kkt-active-set.svg)

<!--en:98f28c69-->
Giống như điều kiện Lagrange, các điều kiện KKT là điều kiện bậc nhất nên tự chúng chưa phải điều kiện đủ. Xét bài toán cực tiểu hóa $f(x) = -x^2$ trên $[-1, 1]$, viết dưới dạng $x - 1 \le 0$ và $-1 - x \le 0$. Tại $x = 0$, gradient triệt tiêu, cả hai ràng buộc đều không hoạt động, và đặt cả hai nhân tử bằng không thỏa mãn trọn vẹn bốn điều kiện KKT, thế nhưng $x = 0$ lại là điểm *cực đại*. Hai điểm cực tiểu thực sự $x = \pm 1$ cũng là điểm KKT, mỗi điểm có nhân tử bằng $2$ trên ràng buộc biên hoạt động tương ứng.

<!--en:3ee3f851-->
### Điều kiện chuẩn tắc ràng buộc và điều kiện đủ

<!--en:7a5416b2-->
Điều này để lại hai câu hỏi bổ sung cho nhau. Thứ nhất, khi nào một điểm cực tiểu cục bộ *chắc chắn* thỏa mãn điều kiện KKT? Thứ hai, khi nào một điểm KKT *chắc chắn* là điểm cực tiểu?

<!--en:166c0f5e-->
Với câu hỏi thứ nhất, câu trả lời song hành với trường hợp đẳng thức: điểm cực tiểu buộc phải thỏa mãn điều kiện KKT bất cứ khi nào có một điều kiện chuẩn tắc ràng buộc được đảm bảo. Điều kiện tổng quát phổ biến nhất là *điều kiện chuẩn tắc ràng buộc độc lập tuyến tính* (LICQ). Giả sử $\mathbf{x}^\star$ là cực tiểu cục bộ của :eqref:`eq_mdl-opt-standard-problem` với $f$, $g_i$ và $h_j$ khả vi liên tục. Nếu tập gồm gradient của mọi ràng buộc bất đẳng thức hoạt động cùng với gradient của mọi ràng buộc đẳng thức, $\{\nabla g_i(\mathbf{x}^\star) : g_i(\mathbf{x}^\star) = 0\} \cup \{\nabla h_j(\mathbf{x}^\star) : j = 1, \ldots, p\}$, là độc lập tuyến tính, thì chắc chắn tồn tại bộ nhân tử thỏa mãn :eqref:`eq_mdl-opt-kkt` (:citet:`Nocedal.Wright.2006`, chương 12). LICQ mở rộng trực tiếp điều kiện $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$, và Bài tập :exref:`ex_mdl-constrained-degenerate-constraints` minh họa điều gì có thể sai lệch khi LICQ bị vi phạm.

<!--en:98df1be5-->
Đối với các bài toán lồi, có một phép kiểm tra đơn giản hơn nhiều chỉ đòi hỏi tìm một điểm chấp nhận được duy nhất thay vì phải xét gradient tại nghiệm chưa biết. Gọi bài toán :eqref:`eq_mdl-opt-standard-problem` là *lồi* khi $f$ và mọi $g_i$ đều lồi còn mọi $h_j$ đều là hàm affine. Một bài toán lồi thỏa mãn **điều kiện Slater** :cite:`Slater.1950` nếu tồn tại điểm $\bar{\mathbf{x}}$ sao cho

<!--en:4aad0c89-->
Nói một cách trực quan, $\bar{\mathbf{x}}$ phải chấp nhận được và nằm hẳn bên trong mọi ràng buộc bất đẳng thức cong; nếu toàn bộ ràng buộc đều affine thì chỉ riêng tính chấp nhận được đã đủ thỏa mãn điều kiện Slater. (Khi $f$ hoặc một số $g_i$ chỉ xác định trên tập con của $\mathbb{R}^n$, trường hợp không xuất hiện ở đây, $\bar{\mathbf{x}}$ còn phải nằm trong phần trong tương đối của miền xác định đó.) Với hình cầu Euclid, $\bar{\mathbf{x}} = \mathbf{0}$ thỏa mãn ngay lập tức vì $g(\mathbf{0}) = -r^2/2 < 0$. Bất cứ khi nào điều kiện Slater thỏa mãn cho bài toán lồi có $f$ và $g_i$ khả vi, mọi điểm cực tiểu đều là điểm KKT :cite:`Boyd.Vandenberghe.2004`. Lý do sâu xa hơn nằm ở đối ngẫu mạnh, kết quả mà :numref:`subsec_mdl-strong-duality` suy ra từ đúng điều kiện này.

<!--en:aa6929d5-->
Tính lồi cũng giải quyết trọn vẹn câu hỏi thứ hai, mang lại kết quả hữu ích nhất trong toàn mục này.

<!--en:e34b34f1-->
**Mệnh đề (điều kiện đủ của KKT dưới tính lồi).** *Trong bài toán :eqref:`eq_mdl-opt-standard-problem`, giả sử $f$ cùng mọi $g_i$ đều lồi và khả vi, còn mọi $h_j$ đều là hàm affine. Nếu $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ thỏa mãn các điều kiện KKT :eqref:`eq_mdl-opt-kkt`, thì $\mathbf{x}^\star$ là điểm cực tiểu toàn cục.*

<!--en:5342166d-->
**Chứng minh.** Đặt $\varphi(\mathbf{x}) = \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$. Vì $\lambda_i^\star \ge 0$, $\varphi$ là tổ hợp không âm của các hàm lồi cộng thêm các số hạng affine, nên $\varphi$ là hàm lồi. Điều kiện dừng cho $\nabla\varphi(\mathbf{x}^\star) = \mathbf{0}$, nghĩa là $\mathbf{x}^\star$ là điểm cực tiểu *toàn cục* của $\varphi$ trên toàn bộ $\mathbb{R}^n$. Giờ lấy bất kỳ điểm chấp nhận được $\mathbf{x}$ nào. Vì $\lambda_i^\star \ge 0$, $g_i(\mathbf{x}) \le 0$ và $h_j(\mathbf{x}) = 0$, ta có

<!--en:9c7ce807-->
trong đó đẳng thức cuối cùng suy ra từ độ bù lỏng ($\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$) và tính chấp nhận được gốc ($h_j(\mathbf{x}^\star) = 0$). $\blacksquare$

<!--en:5fe45b2c-->
Hãy để ý một nguyên lý rộng hơn ẩn bên trong chứng minh ngắn gọn trên. Với *bất kỳ* bộ nhân tử cố định nào thỏa mãn $\boldsymbol{\lambda} \ge 0$, bất đẳng thức đầu tiên luôn đúng cho mọi $\mathbf{x}$ chấp nhận được, nên cực tiểu hóa hàm Lagrange theo $\mathbf{x}$ luôn tạo ra một cận dưới của giá trị tối ưu có ràng buộc; tại bộ nhân tử KKT, cận dưới đó khớp chính xác. :numref:`sec_mdl-lagrangian-duality` xây dựng toàn bộ lý thuyết đối ngẫu từ nhận xét này. Tóm lại, đối với bài toán lồi, các điều kiện KKT luôn là điều kiện đủ, và dưới điều kiện Slater chúng cũng là điều kiện cần, qua đó đặc trưng hoàn toàn các điểm cực tiểu toàn cục.

<!--en:1763ee2b-->
## Phép chiếu và hạ gradient có chiếu

<!--en:bf130831-->
Các điều kiện KKT cho biết cách *nhận diện* một điểm tối ưu, và với các ràng buộc đơn giản chúng cho phép ta giải nghiệm bằng tay. Để *tính toán* nghiệm tổng quát hơn, ta ghép hạ gradient với phép tìm điểm chấp nhận được gần nhất: đi một bước gradient tiêu chuẩn, và bất cứ khi nào bước ấy rời khỏi tập chấp nhận được thì chiếu ngay nó quay trở lại.

<!--en:84098937-->
### Phép chiếu lên tập lồi

<!--en:8c34800f-->
Đối với tập lồi đóng khác rỗng $C \subseteq \mathbb{R}^n$, **hình chiếu** của điểm $\mathbf{y}$ lên $C$ là điểm duy nhất thuộc $C$ nằm gần $\mathbf{y}$ nhất:

<!--en:a4eeda9a-->
Vì sao luôn tồn tại điểm cực tiểu duy nhất? Bởi ta có thể lấy giao của $C$ với một hình cầu đóng đủ lớn có tâm tại $\mathbf{y}$ mà không làm mất điểm tối ưu; phần giao đó vừa đóng vừa bị chặn (tức compact), nên hàm mục tiêu liên tục chắc chắn đạt cực tiểu trên đó. Tính lồi ngặt của khoảng cách bình phương sau đó loại bỏ trường hợp đồng hạng, giúp $\Pi_C$ trở thành ánh xạ xác định duy nhất.

<!--en:78c5d641-->
Ta đã tính hai phép chiếu dưới dạng đóng: chiếu lên siêu phẳng (bài toán tìm điểm gần nhất) và chiếu lên hình cầu (công thức gọt gradient). Phép chiếu lên nửa không gian $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \ge b\}$ suy ra ngay lập tức từ công thức siêu phẳng. Nếu $\mathbf{y}$ đã thỏa mãn bất đẳng thức thì giữ nguyên nó; nếu vi phạm, ta dịch thẳng dọc theo $\mathbf{a}$ tới siêu phẳng biên:

<!--en:a472c276-->
Phép chiếu lên các tập lồi đóng tuân theo một đặc trưng hình học hết sức gọn gàng. Gọi $\hat{\mathbf{x}} = \Pi_C(\mathbf{y})$ là điểm cực tiểu hóa $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ trên $C$. Với mọi điểm khác $\mathbf{x} \in C$, tính lồi đảm bảo toàn bộ đoạn thẳng nối từ $\hat{\mathbf{x}}$ tới $\mathbf{x}$ nằm trọn trong $C$. Do đó việc di chuyển từ $\hat{\mathbf{x}}$ về phía $\mathbf{x}$ không thể làm giảm hàm mục tiêu tới bậc nhất, nên đạo hàm theo hướng của nó không âm: $(\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge 0$. Đổi dấu biểu thức cho ta **bất đẳng thức góc tù** (hay bất đẳng thức biến phân):

<!--en:d655ce84-->
Về mặt hình học, vector *phần dư* $\mathbf{y} - \Pi_C(\mathbf{y})$ hợp một góc tối thiểu $90^\circ$ với vector nối từ $\Pi_C(\mathbf{y})$ tới mọi điểm $\mathbf{x} \in C$ (:numref:`fig_mdl-opt-projection-inequality`, phần (a)). Nói cách khác, siêu phẳng đi qua $\Pi_C(\mathbf{y})$ nhận $\mathbf{y} - \Pi_C(\mathbf{y})$ làm pháp tuyến là một *siêu phẳng tựa* của $C$, giữ toàn bộ tập $C$ nằm ở phía bên kia của nó.

<!--en:d2333d33-->
![(a) Phần dư $\mathbf{y}-\Pi_C(\mathbf{y})$ tạo góc ít nhất $90^\circ$ với mọi hướng đi vào $C$, nên $C$ nằm trọn ở phía bên kia của đường thẳng tựa đi qua $\Pi_C(\mathbf{y})$. (b) Phép chiếu lên tập lồi đóng không bao giờ làm tăng khoảng cách: $\|\mathbf{u}-\mathbf{v}\|\le\|\mathbf{x}-\mathbf{x}'\|$.](../img/mdl-opt-projection-inequality.svg)

<!--en:b44cc86a-->
Hãy kiểm tra bất đẳng thức này trên ví dụ xuyên suốt của ta. Với $\mathbf{y} = (3, 4)$ chiếu lên đĩa tròn đơn vị, phần dư là $(2.4, 3.2) = 4\,(0.6, 0.8)$, một lần nữa đúng bằng nhân tử nhân với pháp tuyến hướng ra ngoài. Với mọi $\mathbf{x}$ thỏa mãn $\|\mathbf{x}\| \le 1$,

<!--en:9d0550fe-->
trong đó bất đẳng thức thứ nhất dùng Cauchy–Schwarz, $\mathbf{u}^\top\mathbf{v} \le \|\mathbf{u}\|\,\|\mathbf{v}\|$. Đường thẳng tựa ở đây là $3x_1 + 4x_2 = 5$, chính là siêu phẳng trong ví dụ tìm điểm gần nhất của chúng ta.

<!--en:e201122f-->
Quan trọng không kém, bất đẳng thức góc tù cũng là điều kiện *đủ*. Giả sử một điểm $\hat{\mathbf{x}} \in C$ nào đó thỏa mãn :eqref:`eq_mdl-opt-proj-variational`, và đặt $\varphi(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$, có gradient tại $\hat{\mathbf{x}}$ là $\hat{\mathbf{x}} - \mathbf{y}$. Vì một hàm lồi khả vi luôn nằm phía trên các mặt phẳng tiếp diện của nó (:numref:`sec_mdl-convexity`), ta có $\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}}) + (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}})$. Theo giả thiết, số hạng cuối không âm với mọi $\mathbf{x} \in C$, nên $\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}})$ trên toàn bộ $C$, chứng minh $\hat{\mathbf{x}} = \Pi_C(\mathbf{y})$. Như vậy :eqref:`eq_mdl-opt-proj-variational` *đặc trưng hoàn toàn* phép chiếu. Mọi tính chất cần dùng cho các thuật toán có chiếu đều suy trực tiếp từ đây, bắt đầu từ tính chất phép chiếu không bao giờ kéo giãn khoảng cách.

<!--en:642a6c04-->
**Mệnh đề (phép chiếu có tính không giãn).** *Với tập lồi đóng khác rỗng $C$ và mọi $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$,*

<!--en:2d947fd4-->
**Chứng minh.** Đặt $\mathbf{u} = \Pi_C(\mathbf{x})$ và $\mathbf{v} = \Pi_C(\mathbf{y})$. Áp dụng :eqref:`eq_mdl-opt-proj-variational` hai lần – lần đầu tại $\mathbf{x}$ với $\mathbf{v} \in C$, lần sau tại $\mathbf{y}$ với $\mathbf{u} \in C$ – cho ta

<!--en:f0a903c8-->
Cộng hai bất đẳng thức này lại cho $(\mathbf{x} - \mathbf{y} - (\mathbf{u} - \mathbf{v}))^\top(\mathbf{v} - \mathbf{u}) \le 0$, biến đổi lại thành

<!--en:13a2457c-->
theo bất đẳng thức Cauchy–Schwarz. Chia hai vế cho $\|\mathbf{u} - \mathbf{v}\|$ hoàn tất chứng minh (khi $\|\mathbf{u} - \mathbf{v}\| = 0$ khẳng định hiển nhiên đúng). $\blacksquare$

<!--en:002a81d0-->
Phần (b) của :numref:`fig_mdl-opt-projection-inequality` minh họa trực quan tính chất này: hai điểm bên ngoài đĩa tròn luôn cách nhau ít nhất bằng khoảng cách giữa hai hình chiếu của chúng. Tính lồi của $C$ giữ vai trò quyết định ở đây. Lấy tập hai điểm không lồi $C = \{-1, 1\}$: khi đó $y = 0.01$ chiếu về $1$ còn $y = -0.01$ chiếu về $-1$, biến khoảng cách đầu vào $0.02$ thành khoảng cách đầu ra bằng $2$, và tại $y = 0$ hình chiếu thậm chí không còn duy nhất. Phép chiếu lên một tập không lồi có thể vừa gián đoạn vừa đa trị.

<!--en:a93e0f23-->
### Hạ gradient có chiếu

<!--en:6b02b539-->
**Hạ gradient có chiếu** (PGD) biến phép chiếu thành bộ giải lặp bằng cách chiếu ngay sau mỗi bước gradient:

<!--en:5fab0a77-->
Mọi điểm lặp đều giữ tính chấp nhận được ngay từ cách dựng. Hơn thế nữa, các điểm bất động của PGD trùng khít với các điểm dừng có ràng buộc. Với mọi hàm khả vi $f$, tập lồi đóng $C$ và cỡ bước $\eta > 0$, phương trình điểm bất động $\mathbf{x}^\star = \Pi_C(\mathbf{x}^\star - \eta \nabla f(\mathbf{x}^\star))$ đúng khi và chỉ khi $\mathbf{x}^\star \in C$ thỏa mãn bất đẳng thức góc tù :eqref:`eq_mdl-opt-proj-variational` với $\mathbf{y} = \mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)$. Giản ước $\mathbf{x}^\star$ và chia cho $\eta > 0$ biến bất đẳng thức đó thành

<!--en:e01cc0fe-->
Nói ngắn gọn, không có phương chấp nhận được nào là phương giảm. Đây là điều kiện bậc nhất có ràng buộc tổng quát, rút gọn về $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ khi $C = \mathbb{R}^n$. Khi $f$ lồi, bất đẳng thức mặt phẳng tiếp diện lập tức biến điều kiện này thành điều kiện đủ cho cực tiểu toàn cục; khi $f$ không lồi, nó chứng nhận tính dừng. Và khi $C = \{\mathbf{x} : g_i(\mathbf{x}) \le 0\}$ với các hàm lồi khả vi $g_i$ thỏa mãn điều kiện Slater, nó hoàn toàn tương đương với điều kiện KKT.

<!--en:8764d31a-->
Bước chiếu bổ sung có làm hạ gradient chậm đi không? Đáng ngạc nhiên là không, và tính không giãn cho một chứng minh chỉ dài ba dòng.

<!--en:7a541b5f-->
**Mệnh đề (PGD co nhanh ít nhất bằng GD).** *Giả sử $C$ khác rỗng, đóng và lồi, $f$ khả vi liên tục hai lần thỏa mãn $\mu\mathbf{I} \preceq \nabla^2 f \preceq L\mathbf{I}$ với $0 < \mu \le L$ nào đó, $\mathbf{x}^\star$ là cực tiểu của $f$ trên $C$ và $\eta > 0$. Khi đó các điểm lặp của :eqref:`eq_mdl-opt-pgd` thỏa mãn*

<!--en:203438c2-->
**Chứng minh.** (i) Vì $\mathbf{x}^\star$ là điểm bất động của PGD, ta viết được $\mathbf{x}^\star = \Pi_C(\mathbf{b})$ với $\mathbf{b} = \mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)$. (ii) Cách chọn $\mathbf{b}$ ấy chính là bước then chốt: áp dụng tính không giãn cho $\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k)$ và $\mathbf{b}$ sẽ gỡ bỏ hoàn toàn phép chiếu:

<!--en:ad13a624-->
(iii) Theo định lý cơ bản của giải tích dọc theo đoạn thẳng nối $\mathbf{x}^\star$ với $\mathbf{x}_k$, ta có $\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star) = \bar{\mathbf{H}}(\mathbf{x}_k - \mathbf{x}^\star)$, với $\bar{\mathbf{H}} = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t(\mathbf{x}_k - \mathbf{x}^\star))\,dt$. Ma trận Hesse trung bình này đối xứng với mọi trị riêng nằm trong $[\mu, L]$, nên mọi trị riêng của $\mathbf{I} - \eta\bar{\mathbf{H}}$ đều có dạng $1 - \eta h$ với $h \in [\mu, L]$ và có độ lớn tối đa bằng $\rho$. Vì vậy vế phải không vượt quá $\rho\,\|\mathbf{x}_k - \mathbf{x}^\star\|$. $\blacksquare$

<!--en:79b0690d-->
Một khi bước (ii) đã loại bỏ phép chiếu, phần còn lại chỉ là phép co của hạ gradient không ràng buộc. Đối với hàm bậc hai $f = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, ta có $\bar{\mathbf{H}} = \mathbf{A}$, và bước (iii) khôi phục đúng hệ số co từng mode $|1 - \eta\lambda_i(\mathbf{A})|$ từ :numref:`sec_mdl-gradient-based-optimization`, nhỏ hơn ngặt so với $1$ bất cứ khi nào $0 < \eta < 2/L$. Đối với hàm lồi $L$-trơn $f$ nhưng không lồi mạnh, PGD với $\eta = 1/L$ cũng giữ nguyên tốc độ giảm giá trị hàm mục tiêu $O(1/k)$ của hạ gradient :cite:`Nesterov.2018`.

<!--en:732dfb84-->
Hãy kiểm nghiệm xem hệ số co $\rho$ chặt đến mức nào trong thực tế. Xét hàm bậc hai có điều kiện xấu $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ có số điều kiện $\kappa = 10^3$, cực tiểu hóa trên nửa không gian $x_1 + x_2 \ge 1$ (viết thành $g(\mathbf{x}) = 1 - x_1 - x_2 \le 0$). Ta giải tay điều kiện KKT: điểm cực tiểu không ràng buộc $\mathbf{0}$ không chấp nhận được, nên ràng buộc buộc phải hoạt động. Điều kiện dừng $(x_1, 1000\,x_2) - \lambda(1, 1) = \mathbf{0}$ cho $x_1 = \lambda$ và $x_2 = \lambda/1000$; thay vào $x_1 + x_2 = 1$ thu được $\lambda^\star = 1000/1001 \approx 0.999$, $\mathbf{x}^\star = (1000/1001,\; 1/1001) \approx (0.999, 0.001)$ và $p^\star = 500/1001 \approx 0.4995$.

<!--en:91a77350-->
Giờ hãy chạy PGD với cỡ bước $\eta = 0.0015$, nằm an toàn dưới giới hạn ổn định $2/L = 0.002$. Mệnh đề đảm bảo hệ số co mỗi bước là $\rho = \max(1 - \eta,\ |1 - 1000\,\eta|) = 0.9985$. Xuất phát từ $(3, 4)$ cách $\mathbf{x}^\star$ khoảng cách $4.47$, cận đó dự đoán tối đa $\log(4.47 \times 10^6)/\log(1/\rho) \approx 10{,}200$ bước để thu hẹp khoảng cách xuống $10^{-6}$. Đoạn mã dưới đây chạy PGD và kiểm tra tỷ số một bước lớn nhất, số bước thực tế, thời điểm mọi bước bắt đầu chạm biên, hệ số co dọc theo biên cùng gradient cuối cùng.

<!--en:c50285cf-->
Tỷ số một bước lớn nhất là $0.9977$, rất sát với $\rho = 0.9985$, nên cận trường hợp xấu nhất trên từng bước gần như chặt. Tuy nhiên, tổng số bước lặp lại mang đến bất ngờ thú vị: chỉ $738$ bước thay vì $10{,}200$. Các thông số chẩn đoán in ra cho thấy lý do: quỹ đạo diễn ra qua hai pha tách biệt. Ở pha thứ nhất, ràng buộc không hoạt động sau bước đầu tiên: tọa độ cứng $x_2$ co sụp chỉ sau vài chục vòng lặp, trong khi tọa độ thoải $x_1$ bò dần vào trong theo thừa số $1 - \eta$ mỗi bước giống hệt hạ gradient không ràng buộc. Đi tới đường biên từ $x_1 = 3$ mất xấp xỉ $\log 3 / \eta \approx 730$ bước. Từ bước $733$ trở đi, mọi cập nhật đều đâm qua biên và được chiếu lên đường thẳng $x_1 + x_2 = 1$. Dọc theo đường thẳng đó, hàm bậc hai có độ cong $(1 + 1000)/2 = 500.5$, nên khoảng cách tới $\mathbf{x}^\star$ co lại theo thừa số $1 - 500.5\,\eta = 0.249$ mỗi bước – đúng tốc độ của hạ gradient một chiều dọc theo đường biên – và chỉ vài bước nữa là kết thúc. Trong khi $\rho$ phải phòng ngừa độ cong xấu nhất ở bất kỳ đâu trên mặt phẳng, một khi ràng buộc trở nên hoạt động thì chỉ độ cong *dọc theo biên* mới còn quyết định. Cuối cùng, hãy để ý gradient khi kết thúc: $(0.999, 0.999) = \lambda^\star(1, 1) = -\lambda^\star\nabla g$. Thay vì triệt tiêu, nó trao lại đúng nhân tử $\lambda^\star = 1000/1001$ mà ta đã tìm bằng tay.

<!--en:1be411be-->
PGD là công cụ chủ lực bất cứ khi nào $\Pi_C$ tính được nhanh gọn. Ràng buộc không âm chiếu lên góc phần tư thứ nhất đơn giản bằng cách xóa các phần tử âm về không, và ràng buộc chuẩn cực đại trên các hàng của ma trận trọng số co giãn lại từng hàng lên hình cầu sau mỗi cập nhật. Ứng dụng học sâu nổi tiếng nhất có lẽ là sinh mẫu đối nghịch bằng leo đồi gradient có chiếu trên nhiễu đầu vào $\boldsymbol{\delta}$ thỏa mãn $\|\boldsymbol{\delta}\|_\infty \le \epsilon$, nơi phép chiếu chỉ đơn giản cắt ngưỡng từng phần tử vào $[-\epsilon, \epsilon]$ :cite:`Madry.Makelov.Schmidt.ea.2018`. Hãy nhớ rằng gọt gradient cũng sử dụng phép chiếu lên hình cầu, nhưng nó chiếu *vector gradient* chứ không chiếu tham số, nên không phải là PGD cho bất kỳ ràng buộc nào trên trọng số (Bài tập :exref:`ex_mdl-constrained-projected-fixed-points` làm rõ sự khác biệt này). Điều gọt gradient thực sự mang lại là một bước đi luôn an toàn tại những vùng độ cong tăng theo độ lớn gradient (:numref:`subsec_mdl-relaxed-smoothness`).

<!--en:09ad72b6-->
### Phép chiếu lên đơn hình

<!--en:80593b7c-->
Trọng số chú ý và xác suất các lớp nằm trên **đơn hình xác suất** $\Delta = \{\mathbf{x} : \mathbf{x} \ge 0,\; \sum_i x_i = 1\}$. Cho vector điểm số thực $\mathbf{y}$, làm thế nào để tìm điểm gần nhất trên $\Delta$? Bài toán

<!--en:e2a099d1-->
là một bài toán **quy hoạch toàn phương** (QP) cỡ nhỏ – hàm mục tiêu bậc hai lồi dưới các ràng buộc affine – và điều kiện KKT rút gọn nó về việc tìm một vô hướng duy nhất. Đưa vào nhân tử $\tau$ cho ràng buộc tổng và các nhân tử $\lambda_i \ge 0$ cho các ràng buộc không âm $-x_i \le 0$. Điều kiện dừng cho $x_i - y_i + \tau - \lambda_i = 0$, và độ bù lỏng chia các tọa độ thành hai nhóm. Tại mọi nơi $x_i > 0$, bắt buộc $\lambda_i = 0$ và do đó $x_i = y_i - \tau$. Tại mọi nơi $x_i = 0$, điều kiện dừng cho $\lambda_i = \tau - y_i$, và tính chấp nhận được đối ngẫu $\lambda_i \ge 0$ buộc $y_i \le \tau$. Ghép hai trường hợp lại cho ta

<!--en:a7567159-->
Nói cách khác, chiếu lên đơn hình chỉ đơn giản là dịch mọi điểm số xuống cùng một ngưỡng $\tau$ rồi cắt các kết quả âm về không. Đáng chú ý là công thức cắt ngưỡng này tự động thỏa mãn điều kiện dừng, độ bù lỏng, tính chấp nhận được đối ngẫu và tính không âm với *mọi* $\tau$; riêng ngân sách tổng bằng một $\sum_i x_i = 1$ ấn định duy nhất $\tau$. Vì vế trái $\varphi(\tau) = \sum_i \max(y_i - \tau, 0)$ liên tục, tuyến tính từng khúc và nghịch biến ngặt tại mọi nơi nó nhận giá trị dương, luôn tồn tại duy nhất một $\tau$ giải phương trình $\varphi(\tau) = 1$.

<!--en:511c9c0a-->
Một phép tính tay nhanh cho thấy cách tìm $\tau$. Lấy vector đã sắp thứ tự giảm dần $\mathbf{y} = (0.9, 0.5, -0.2)$ và thử đoán rằng $k$ điểm số lớn nhất còn dương. Khi đó ngân sách $\sum_{j \le k}(y_j - \tau) = 1$ dự đoán ngưỡng ứng viên $\tau_k = (\sum_{j \le k} y_j - 1)/k$, chỉ tự nhất quán nếu điểm số thứ $k$ vẫn lớn hơn ngặt so với $\tau_k$:

<!--en:4174c0d5-->
* $k = 1$: $\tau_1 = -0.1$, và $y_1 = 0.9 > \tau_1$;

<!--en:458a2c11-->
* $k = 2$: $\tau_2 = 0.2$, và $y_2 = 0.5 > \tau_2$;

<!--en:ab7ce4bb-->
* $k = 3$: $\tau_3 \approx 0.067$, nhưng $y_3 = -0.2 < \tau_3$.

<!--en:caabe2a3-->
Lựa chọn hợp lệ lớn nhất là $k = 2$, cho $\tau = 0.2$ và $\mathbf{x}^\star = (0.7, 0.3, 0)$ (:numref:`fig_mdl-opt-simplex-threshold`). Để đối chiếu, softmax áp dụng lên cùng bộ điểm số trên trả về $(0.50, 0.33, 0.17)$, giữ mọi thành phần dương ngặt.

<!--en:88237bd5-->
![Hình chiếu của $\mathbf{y}=(0.9,0.5,-0.2)$ lên đơn hình xác suất ở (a): mọi điểm số đều bị dịch xuống một ngưỡng $\tau=0.2$ và cắt tại không, với $\tau$ được xác định duy nhất bởi $\sum_i x_i=1$. Softmax trên cùng bộ điểm số ở (b) giữ mọi tọa độ dương ngặt.](../img/mdl-opt-simplex-threshold.svg)

<!--en:4054936f-->
Hai nhận xét đơn giản biến phép kiểm tra tay trên thành thuật toán tổng quát. Thứ nhất, *miền giá* $\{i : x_i^\star > 0\}$ luôn gồm những điểm số lớn nhất: nếu $y_i > y_j$ và $x_j^\star > 0$, thì $x_i^\star \ge y_i - \tau > y_j - \tau = x_j^\star > 0$. (Các ràng buộc dấu *hoạt động* chính là những tọa độ bằng không còn lại.) Thứ hai, sau khi đã sắp xếp điểm số giảm dần $u_1 \ge \cdots \ge u_n$, phép kiểm tra $u_k > \tau_k$ đúng với mọi $k$ cho tới đúng kích thước miền giá thực và sai kể từ sau đó. Thật vậy, biến đổi $u_k > \tau_k$ cho $\sum_{j < k}(u_j - u_k) < 1$, chính là $\varphi(u_k) < 1 = \varphi(\tau)$; vì $\varphi$ nghịch biến ngặt nên điều kiện này tương đương với $u_k > \tau$. Do đó ta sắp xếp $\mathbf{y}$, chọn $k$ lớn nhất thỏa mãn $u_k > \tau_k$ rồi đặt $\tau = \tau_k$, tốn thời gian $O(n \log n)$ :cite:`Held.Wolfe.Crowder.1974,Duchi.Shalev-Shwartz.Singer.ea.2008`.

<!--en:460011a7-->
Khi áp dụng lên điểm số chú ý, phép chiếu đơn hình này được gọi là *sparsemax* :cite:`Martins.Astudillo.2016`, bởi nó gán trọng số bằng không tuyệt đối cho những vị trí có điểm số thấp. Softmax và sparsemax chỉ khác nhau đúng một số hạng điều chuẩn: khai triển khoảng cách bình phương cho thấy sparsemax cực đại hóa $\mathbf{y}^\top\mathbf{x} - \tfrac12\|\mathbf{x}\|^2$ trên $\Delta$, trong khi softmax cực đại hóa $\mathbf{y}^\top\mathbf{x} + H(\mathbf{x})$, thay hàm phạt bậc hai bằng entropy Shannon (:numref:`sec_mdl-lagrangian-duality`).

<!--en:8734eafe-->
Mỗi khi lập trình một phép chiếu, thói quen tốt là kiểm chứng đầu ra của nó. Các phần dư KKT là phép thử tự nhiên đầu tiên, song ta phải cẩn trọng xem phần dư nào thực sự có khả năng phân biệt nghiệm đúng với sai. Ô mã dưới đây thử trên sáu điểm số ngẫu nhiên tại cả giá trị $\tau$ tính được lẫn giá trị nhiễu $\tau + 0.3$, sau đó kiểm tra chứng chỉ tối ưu từ bất đẳng thức góc tù :eqref:`eq_mdl-opt-proj-variational`. Vì vế trái của :eqref:`eq_mdl-opt-proj-variational` là hàm affine theo $\mathbf{x}$, giá trị cực đại của nó trên $\Delta$ đạt tại một đỉnh, nên chỉ cần kiểm tra tại $n$ vector cơ sở chính tắc $\mathbf{e}_i$ là đủ chứng nhận cho toàn bộ đơn hình.

<!--en:b2effafc-->
Thông thường có từ ba đến năm trong sáu tọa độ bị đưa về đúng số không; đó là các ràng buộc không âm hoạt động, mỗi ràng buộc mang nhân tử dương $\tau - y_i$. Hãy chú ý bẫy chẩn đoán ở đây: điều kiện dừng, độ bù lỏng và tính chấp nhận được đối ngẫu đều đạt tới mức sai số làm tròn cho *cả* $\tau$ đúng lẫn giá trị sai. Chỉ duy nhất ràng buộc tổng bằng một phát hiện ra lỗi, nên nếu chỉ kiểm tra ba phần dư kia thì không thể khẳng định nghiệm đúng. Chứng chỉ tại các đỉnh giải quyết trọn vẹn việc này: thấy $\max_i (\mathbf{y} - \mathbf{x}^\star)^\top(\mathbf{e}_i - \mathbf{x}^\star) \le 0$ tới sai số làm tròn sẽ chứng minh không có điểm nào trên đơn hình nằm gần $\mathbf{y}$ hơn.

<!--en:1529c3d8-->
## Toán tử cận kề và hạ theo tọa độ

<!--en:3f65a794-->
### Cắt ngưỡng mềm và toán tử cận kề

<!--en:c18103f7-->
Vách biên cứng không phải là cách duy nhất để kiểm soát độ lớn trọng số. Hồi quy **lasso** :cite:`Tibshirani.1996` thay bức tường cứng bằng số hạng phạt $\ell_1$ có điểm gãy cộng vào mất mát bình phương tối thiểu:

<!--en:3f97adc0-->
mà điểm cực tiểu của nó thường đưa nhiều tọa độ về đúng số không. Ta chủ ý viết trọng số phạt là $\lambda$ vì nó đóng vai trò như nhân tử Lagrange cho ràng buộc chuẩn $\|\mathbf{w}\|_1 \le c$: mọi điểm cực tiểu của $F$ cũng đồng thời cực tiểu hóa mất mát bình phương tối thiểu dưới ngân sách $\ell_1$ bằng $c$ mà nó sử dụng, và ngược lại mọi ngân sách $c > 0$ đều ứng với một hệ số phạt $\lambda$ nào đó. :numref:`subsec_mdl-weight-decay-duality` chứng minh cả hai chiều cho cả lasso lẫn suy giảm trọng số $\ell_2$.

<!--en:97537f1d-->
Để quan sát hiện tượng bằng số, ta hãy cài sẵn một vector thưa $\mathbf{w}$ trong $\mathbb{R}^8$ có năm tọa độ bằng không, sinh $n = 100$ quan sát tuyến tính có nhiễu và đặt $\lambda = 3$. Ta chọn cỡ bước $\eta = 1/L$, với $L = \lambda_{\max}(\mathbf{A}^\top\mathbf{A})$ là trị riêng lớn nhất của $\mathbf{A}^\top\mathbf{A}$ đồng thời là hằng số trơn của số hạng bình phương tối thiểu.

<!--en:06eb0212-->
Ở đây $L$ thường rơi vào khoảng từ $130$ đến $190$, còn bình phương chuẩn các cột $\|\mathbf{a}_j\|^2$ của $\mathbf{A}$ nằm quanh mức $100$.

<!--en:d8237e1b-->
Thuật toán ngây thơ nhất có thể thử là hạ dưới gradient. Nhắc lại từ :numref:`sec_mdl-convexity` rằng tập dưới gradient của $|w|$ là $\mathrm{sign}(w)$ khi $w \neq 0$ và là toàn bộ đoạn $[-1, 1]$ tại điểm gãy $w = 0$. Chọn $\mathrm{sign}(\mathbf{w})$ ở mỗi bước cho quy tắc cập nhật $\mathbf{w} \leftarrow \mathbf{w} - \eta\left(\mathbf{A}^\top(\mathbf{A}\mathbf{w} - \mathbf{b}) + \lambda\,\mathrm{sign}(\mathbf{w})\right)$. Liệu nó có khôi phục được năm số không hay không?

<!--en:bd403d4e-->
Nó hoàn toàn không tạo ra được các phần tử bằng không đúng nghĩa. Không một tọa độ nào dừng tại không, và năm tọa độ *rỗng* (những tọa độ cài sẵn bằng không) đảo dấu gần như sau mỗi vòng lặp, nảy qua lại với biên độ xấp xỉ $\eta\lambda$. Thủ phạm chính là điểm gãy tại không. Tại nghiệm lasso thực sự, gradient trơn trên một tọa độ rỗng có độ lớn nhỏ hơn ngặt so với $\lambda$. Vì thế ở gần điểm không, số hạng phạt $-\eta\lambda\,\mathrm{sign}(w_j)$ át hẳn bước đi và đá văng tọa độ nhảy qua điểm không một đoạn khoảng $\eta\lambda$ ở mọi lần cập nhật. Bởi hạ dưới gradient cam kết chọn một hệ số góc đơn lẻ trong đoạn $[-\lambda, \lambda]$ ở mỗi bước, một cỡ bước cố định không bao giờ dừng được tại đúng hệ số góc giúp triệt tiêu vừa khít gradient trơn.

<!--en:2a6d8839-->
Cách chữa trị rất đơn giản: thay vì tuyến tính hóa số hạng phạt có điểm gãy, hãy xử lý nó một cách *chính xác*. Bắt đầu từ bài toán một chiều cực tiểu hóa $\lambda|x| + \tfrac12(x - z)^2$ theo $x \in \mathbb{R}$. Vì hàm mục tiêu lồi, $x$ là tối ưu khi và chỉ khi $0$ thuộc tập dưới gradient của nó:

<!--en:2b775dc5-->
* Nếu $x \neq 0$, hàm mục tiêu khả vi tại $x$, nên $\lambda\,\mathrm{sign}(x) + x - z = 0$. Khi $x > 0$ phương trình cho $x = z - \lambda$, đòi hỏi $z > \lambda$; khi $x < 0$ phương trình cho $x = z + \lambda$, đòi hỏi $z < -\lambda$.

<!--en:1e8a04c0-->
* Nếu $x = 0$, tập dưới gradient là đoạn $[-\lambda, \lambda] - z$, chứa $0$ khi và chỉ khi $|z| \le \lambda$.

<!--en:88aca6e5-->
Hai trường hợp này phân hoạch toàn bộ trục số thực và gộp lại thành phép **cắt ngưỡng mềm**:

<!--en:4cb4e898-->
Mọi đầu vào có độ lớn tối đa $\lambda$ đều bị kéo sập về đúng số không, trong khi các đầu vào lớn hơn bị co về phía không một lượng $\lambda$. Chẳng hạn với $\lambda = 0.7$, $z = 0.5$ ánh xạ về $0$, $z = 2$ ánh xạ về $1.3$ và $z = -2$ ánh xạ về $-1.3$ (:numref:`fig_mdl-opt-soft-threshold`). Vùng chết $[-\lambda, \lambda]$ ấy chính là cơ chế giúp điều chuẩn $\ell_1$ tạo ra tính thưa tuyệt đối, trong khi điều chuẩn $\ell_2$ chỉ làm co trọng số về gần không mà không bao giờ xóa hẳn chúng về không.

<!--en:124f61ce-->
![Phép cắt ngưỡng mềm $\mathrm{prox}_{\lambda|\cdot|}(z)$ ứng với $\lambda = 0.7$ (nét liền). Các đầu vào nằm trong vùng chết $[-\lambda, \lambda]$ ánh xạ về $0$ như tại $z = 0.5$, còn mọi đầu vào khác dịch về phía $0$ một lượng $\lambda$ như tại $z = 2$. Đường nét đứt là ánh xạ đồng nhất. Đường chấm tròn là ánh xạ tương ứng của hàm phạt bình phương $\tfrac12 x^2$, chia đôi mọi đầu vào và không đưa điểm nào ngoài $z = 0$ về không.](../img/mdl-opt-soft-threshold.svg)

<!--en:ba42acd8-->
Cắt ngưỡng mềm là một trường hợp cụ thể của một phép toán tổng quát hơn nhiều. **Toán tử cận kề** của hàm $\psi$ cân bằng giữa việc hạ thấp $\psi(\mathbf{x})$ với việc giữ điểm nghiệm nằm gần điểm tham chiếu $\mathbf{z}$:

<!--en:6ceb6e5b-->
Ánh xạ này xác định duy nhất cho mọi hàm *lồi đóng chính thường* $\psi$ – nghĩa là hàm lồi, nhận giá trị trong $\mathbb{R} \cup \{+\infty\}$, hữu hạn tại ít nhất một điểm và có trên đồ thị đóng. Dưới các điều kiện đó, hàm mục tiêu trong :eqref:`eq_mdl-opt-prox` lồi mạnh hệ số $1$ nên luôn có điểm cực tiểu duy nhất :cite:`Parikh.Boyd.2014`.

<!--en:93a4d220-->
Ba trường hợp riêng cho thấy cách toán tử cận kề thống nhất những khái niệm ta đã biết:

<!--en:88cc9f1d-->
* Khi $\psi = 0$, toán tử cận kề đơn giản là ánh xạ đồng nhất.

<!--en:3c483480-->
* Khi $\psi$ là *hàm chỉ thị* của tập lồi đóng $C$ (bằng $0$ trên $C$ và $+\infty$ ở bên ngoài), mọi điểm cực tiểu buộc phải nằm trong $C$, nên toán tử cận kề rút gọn về phép chiếu Euclid $\mathrm{prox}_\psi = \Pi_C$. Toán tử cận kề chính là phép chiếu được mở rộng từ tập hợp sang hàm số.

<!--en:d11e8a0c-->
* Khi $\psi = \lambda\|\cdot\|_1$, hàm mục tiêu tách rời hoàn toàn qua từng tọa độ, nên toán tử cận kề áp dụng phép cắt ngưỡng mềm :eqref:`eq_mdl-opt-soft-threshold` lên từng tọa độ một.

<!--en:a61c63d7-->
Bài tập :exref:`ex_mdl-constrained-group-lasso-prox` tính toán tử cận kề của chuẩn Euclid vốn xóa đồng thời cả một khối trọng số về không, còn Bài tập :exref:`ex_mdl-convexity-moreau-decomposition` chứng minh tổng của toán tử cận kề một chuẩn và phép chiếu lên hình cầu đối ngẫu của nó bằng ánh xạ đồng nhất.

<!--en:62e1f35c-->
### Hạ gradient cận kề

<!--en:bdb3a728-->
Hàm mục tiêu lasso có dạng hợp thành $F = s + \psi$, kết hợp một mất mát trơn $s$ với một hàm phạt không trơn $\psi$ có toán tử cận kề tính được nhanh. Giả sử $s$ lồi có gradient liên tục Lipschitz hệ số $L$, $\psi$ lồi đóng chính thường và $0 < \eta \le 1/L$. Theo bổ đề giảm (:numref:`sec_mdl-gradient-based-optimization`, với $1/\eta \ge L$), $s$ bị chặn trên bởi mô hình bậc hai $s(\mathbf{x}_k) + \nabla s(\mathbf{x}_k)^\top(\mathbf{x} - \mathbf{x}_k) + \tfrac{1}{2\eta}\|\mathbf{x} - \mathbf{x}_k\|^2$. Thay vì tuyến tính hóa luôn cả $\psi$, ta cực tiểu hóa cận trên bậc hai này của $s$ cộng với hàm $\psi$ *chính xác*. Biến đổi đưa về bình phương đủ cho thấy điểm cực tiểu là

<!--en:35f13d69-->
tức một bước gradient thông thường trên phần trơn nối tiếp bởi một bước cận kề trên phần có điểm gãy. Lặp lại quy tắc cập nhật này,

<!--en:e22965fb-->
cho ta thuật toán **hạ gradient cận kề**, được gọi là **ISTA** (thuật toán co rút–cắt ngưỡng lặp) khi $\psi = \lambda\|\cdot\|_1$. Nó bao hàm cả hạ gradient có chiếu (lấy $\psi$ là hàm chỉ thị của $C$) lẫn hạ gradient thuần túy (lấy $\psi = 0$).

<!--en:ede157e7-->
Ngay cả khi $F$ không khả vi, hạ gradient cận kề với $\eta = 1/L$ vẫn đạt cùng tốc độ $O(1/k)$ như hạ gradient trơn: $F(\mathbf{x}_k) - F^\star \le L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(2k)$ (:citet:`Beck.Teboulle.2009`, Định lý 3.1). Hơn nữa, nếu $s$ khả vi liên tục hai lần và $\mu$-lồi mạnh ($\mu\mathbf{I} \preceq \nabla^2 s$), chứng minh tính co của PGD chuyển nguyên văn sang đây, vì tất cả những gì chứng minh ấy cần là $\mathbf{x}^\star$ là điểm bất động và $\mathrm{prox}_{\eta\psi}$ có tính không giãn giống hệt $\Pi_C$ (Bài tập :exref:`ex_mdl-convexity-accelerated-proximal-gradient` chứng minh tính chất này).

<!--en:d427314f-->
Đối với lasso, bước cận kề là cắt ngưỡng mềm với ngưỡng $\eta\lambda$, kéo mọi tọa độ nằm trong khoảng $\eta\lambda$ quanh không về thẳng số không. Ngưỡng cắt ấy khớp đúng với biên độ dao động rung lắc của hạ dưới gradient, nên ISTA sẽ giữ chặt các tọa độ rỗng nằm yên tại không. Hãy kiểm chứng.

<!--en:fce9cfda-->
Sau cùng năm mươi vòng lặp – với chi phí mỗi bước ngang bằng hạ dưới gradient – ISTA khôi phục chính xác miền giá, đưa cả năm tọa độ rỗng về đúng số không và giữ ba tọa độ hoạt động khác không. Ba phần tử này nằm cách giá trị cài sẵn khoảng $0.05$; chúng không thể tiến sát hơn nhiều vì bản thân số hạng phạt $\ell_1$ cũng kéo nghiệm lasso thực sự co về phía không một lượng xấp xỉ $\lambda/\|\mathbf{a}_j\|^2 \approx 0.03$.

<!--en:4d9571de-->
### Hạ theo tọa độ

<!--en:d78978af-->
Bạn có thể bỏ qua tiểu mục này trong lần đọc đầu tiên: hạ theo tọa độ là bộ giải tiêu chuẩn cho bài toán lasso, dù mạng nơ-ron không được huấn luyện theo cách này.

<!--en:d357e652-->
Trên bài toán lasso, cực tiểu hóa dọc theo một tọa độ đơn lẻ $w_j$ khi giữ cố định mọi tọa độ khác quy về đúng bài toán một chiều mà ta vừa giải. Gọi $\mathbf{r}_{-j} = \mathbf{b} - \sum_{i \neq j}\mathbf{a}_i w_i$ là phần dư tính khi bỏ tọa độ $j$. Bài toán con thứ $j$, $\tfrac12\|\mathbf{a}_j w_j - \mathbf{r}_{-j}\|^2 + \lambda|w_j|$, bằng $\|\mathbf{a}_j\|^2\left(\tfrac12(w_j - c_j/\|\mathbf{a}_j\|^2)^2 + (\lambda/\|\mathbf{a}_j\|^2)|w_j|\right)$ sai khác một hằng số cộng, với $c_j = \mathbf{a}_j^\top\mathbf{r}_{-j}$. Cắt ngưỡng mềm với ngưỡng $\lambda/\|\mathbf{a}_j\|^2$ giải bài toán con này dưới dạng đóng:

<!--en:c804bd73-->
Bất cứ khi nào tương quan $c_j$ giữa một đặc trưng và phần dư hiện tại có độ lớn tối đa bằng $\lambda$, trọng số của nó lập tức được đặt về không. Quét vòng quanh các tọa độ bằng quy tắc cập nhật này chính là thuật toán đứng sau gói phần mềm nổi tiếng `glmnet` :cite:`Friedman.Hastie.Tibshirani.2010`. Nhờ cập nhật tăng dần vector phần dư ngay sau mỗi lần đổi một tọa độ, một lượt quét trọn vẹn qua cả $d$ tọa độ chỉ tốn chi phí ngang với một lần tính gradient duy nhất.

<!--en:e2cf5614-->
Cùng nguyên lý đó áp dụng cho mọi hàm mục tiêu khả vi $f$ có các hằng số trơn theo từng tọa độ $L_j$:

<!--en:a3a5856d-->
trong đó cực tiểu hóa cận trên bậc hai theo $t$ sinh ra phép cập nhật **hạ theo tọa độ**:

<!--en:fef6bcd5-->
Vì $L_j$ chỉ đo độ cong dọc theo một trục đơn lẻ, nó có thể nhỏ hơn đáng kể so với hằng số trơn toàn cục $L$, cho phép đi những bước lớn hơn: trong bài toán lasso của ta, $L_j = \|\mathbf{a}_j\|^2 \approx 100$, so với $L \in [130, 190]$. Đối với hàm bậc hai xác định dương $f(\mathbf x)=\tfrac12\mathbf x^\top\mathbf{A}\mathbf x-\mathbf b^\top\mathbf x$, cận trên khớp chính xác với $L_j = A_{jj}$, và phép cập nhật

<!--en:af85d9c1-->
cực tiểu hóa chính xác $f$ dọc theo tọa độ $j$. Quét tuần hoàn qua tất cả các tọa độ sẽ khôi phục phép lặp Gauss–Seidel cổ điển cho hệ phương trình $\mathbf{A}\mathbf x = \mathbf b$.

<!--en:3ac6ec87-->
Một lượt quét tọa độ nhanh hơn một bước ISTA có cùng chi phí tính toán bao nhiêu lần? Hãy đếm số lượt duyệt qua dữ liệu mà mỗi phương pháp cần để ép khoảng cách hàm mục tiêu $F(\mathbf{w}) - F^\star$ xuống dưới $10^{-8}$ trên bài toán lasso đang xét.

<!--en:a811257b-->
Trên đồ thị thang logarit, cả hai phương pháp đều vạch ra đường thẳng – tức hội tụ tuyến tính – nhưng hạ theo tọa độ lao dốc nhanh hơn hẳn, thường chạm mức sai lệch $10^{-8}$ chỉ sau bốn đến sáu lượt quét so với mười hai đến hai mươi lăm bước của ISTA. Không kết quả nào ta chứng minh trong mục này dự đoán được chính xác hệ số tăng tốc đó. Các tốc độ hội tụ sắc bén nhất cho hạ theo tọa độ được chứng minh khi chọn tọa độ ngẫu nhiên :cite:`Nesterov.2012`; phép quét tuần hoàn như ở đây cũng có tốc độ hội tụ được đảm bảo nhưng với các hằng số yếu hơn :cite:`Beck.Tetruashvili.2013`.

<!--en:4bd45453-->
Hạ theo tọa độ có một hạn chế quan trọng. Nếu điểm gãy không trơn không tách biến qua các tọa độ, hạ theo tọa độ có thể bị kẹt ở rất xa điểm tối ưu: với $f(x, y) = \max(|x|, |y|)$ tại $(1, 1)$, di chuyển chỉ dọc theo $x$ hoặc chỉ dọc theo $y$ đều không thể làm giảm $f$, mặc dù cực tiểu toàn cục bằng $0$ nằm ngay tại gốc tọa độ. Hạ theo tọa độ thành công trên lasso là nhờ số hạng phạt không trơn $\lambda\sum_j |w_j|$ tách biến hoàn toàn qua từng tọa độ :cite:`Tseng.2001`. Đối với các mô hình tuyến tính thưa và bài toán cực tiểu hóa luân phiên theo khối, đây vẫn là phương pháp được ưu tiên hàng đầu. Tuy nhiên đối với huấn luyện các mạng nơ-ron kết nối đầy đủ, phương pháp này không đóng vai trò gì, bởi các bộ tăng tốc phần cứng hiện đại được thiết kế cho phép nhân ma trận song song chứ không phải cho chuỗi cập nhật vô hướng tuần tự.

<!--en:7d63bb3a-->
Hãy để ý một mô thức xuyên suốt mọi nội dung ta đã thực hiện trong mục này: mỗi khi muốn tìm nhân tử, trước hết ta đều giải tìm $\mathbf{x}$. Trong :numref:`sec_mdl-lagrangian-duality`, chúng ta lật ngược câu hỏi và tìm cách giải *trực tiếp* các nhân tử, đồng thời xem một cách chọn nhân tử bất kỳ cung cấp chứng chỉ chứng minh không điểm chấp nhận được nào vượt qua được một cận dưới cho trước ra sao. Ví dụ gọt gradient của ta với $\lambda^\star = 4$ và $p^\star = 8$ sẽ là bài toán mở màn của mục đó.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:b098ac35-->
Tại một điểm tối ưu có ràng buộc, gradient không nhất thiết phải triệt tiêu; thay vào đó, không có hướng chấp nhận được nào có thể làm giảm hàm mục tiêu. Đối với một ràng buộc đẳng thức duy nhất với $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$, điều này có nghĩa là $\nabla f + \nu\nabla h = \mathbf{0}$ với nhân tử Lagrange $\nu$ đo mức độ nghiệm ép mạnh vào ràng buộc. Việc bổ sung các ràng buộc bất đẳng thức dẫn đến bốn điều kiện KKT, trong đó tính chấp nhận được đối ngẫu ($\lambda_i \ge 0$) áp đặt các bức tường một chiều và độ bù lỏng ($\lambda_i g_i = 0$) triệt tiêu nhân tử của mọi ràng buộc không hoạt động. Đối với các bài toán lồi, mọi điểm KKT đều là cực tiểu toàn cục, và dưới một điều kiện chuẩn tắc ràng buộc (chẳng hạn như LICQ hoặc điều kiện Slater), mọi điểm cực tiểu đều là điểm KKT.

<!--en:6f2ced4d-->
Để tính nghiệm có ràng buộc theo kiểu lặp, hạ gradient có chiếu thực hiện phép chiếu Euclid $\Pi_C$ ngay sau mỗi bước gradient. Vì phép chiếu lên một tập lồi đóng là duy nhất, được đặc trưng bởi bất đẳng thức góc tù và có tính không giãn, hạ gradient có chiếu bảo toàn tốc độ hội tụ của hạ gradient không ràng buộc. Các phép chiếu lên hình cầu, nửa không gian và đơn hình xác suất đều quy về việc giải tìm một nhân tử vô hướng duy nhất. Cuối cùng, toán tử cận kề tổng quát hóa phép chiếu từ các tập hợp sang các hàm không trơn: phép cắt ngưỡng mềm là toán tử cận kề của $\lambda|\cdot|$, và cả ISTA lẫn hạ theo tọa độ đều dùng nó để giải bài toán lasso với các phần tử bằng không đúng nghĩa mà hạ dưới gradient không thể đạt được.

<!--en:2294243a-->
## Bài tập

<!--en:f75c9832-->
1. **Ràng buộc suy biến.** Điều kiện Lagrange :eqref:`eq_mdl-opt-lagrange-condition` và các điều kiện KKT :eqref:`eq_mdl-opt-kkt` chỉ đúng tại điểm cực tiểu khi có một điều kiện chuẩn tắc ràng buộc. Mỗi bài toán dưới đây đều vi phạm một điều kiện như vậy.
    1. Hãy cực tiểu hóa $f(\mathbf{x}) = x_1 + x_2^2$ trên $\mathbb{R}^3$ với ràng buộc $h_1(\mathbf{x}) = x_3 = 0$ và $h_2(\mathbf{x}) = x_3 - x_1^2 = 0$. Hãy chứng minh rằng tập chấp nhận được là một đường thẳng, tìm điểm cực tiểu và chứng minh rằng cả hai gradient ràng buộc đều khác không ở mọi nơi. Hãy chứng minh rằng không có các nhân tử $\nu_1, \nu_2$ nào thỏa mãn $\nabla f + \nu_1 \nabla h_1 + \nu_2 \nabla h_2 = \mathbf{0}$ tại điểm cực tiểu. Hãy mô tả cùng đường thẳng đó bằng hai ràng buộc đẳng thức khác sao cho tồn tại các nhân tử. Điều kiện chuẩn tắc ràng buộc là tính chất của tập chấp nhận được hay của các hàm dùng để mô tả nó?
    1. Hãy cực tiểu hóa $f(x) = x$ trên $\mathbb{R}$ với ràng buộc $x^2 \le 0$. Hãy tìm $p^\star$ và chứng minh rằng không có $\lambda \ge 0$ nào thỏa mãn điều kiện dừng KKT tại điểm cực tiểu. Trong hai điều kiện LICQ và điều kiện Slater, điều kiện nào không thỏa mãn? Hãy giải thích lý do cho từng điều kiện.
    1. Hãy cực tiểu hóa $f(x) = x$ trên $\mathbb{R}$ với ràng buộc $-x \le 0$ được viết hai lần, $g_1(x) = g_2(x) = -x$. Hãy chứng minh rằng LICQ không thỏa mãn còn điều kiện Slater thỏa mãn. Hãy tìm tất cả các cặp $(\lambda_1^\star, \lambda_2^\star)$ thỏa mãn các điều kiện KKT tại điểm cực tiểu. Dưới các ràng buộc nới lỏng $-x \le u_1$ và $-x \le u_2$, hãy tính giá trị tối ưu $p^\star(u_1, u_2)$, và kiểm chứng rằng mọi cặp KKT đều thỏa mãn $p^\star(\mathbf{u}) \ge p^\star(\mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u}$ với mọi $\mathbf{u}$. Hàm $p^\star$ có khả vi tại $\mathbf{0}$ hay không, và quan hệ nào thay thế cho đẳng thức $\boldsymbol{\lambda}^\star = -\nabla p^\star(\mathbf{0})$?
   :exlabel:`ex_mdl-constrained-degenerate-constraints`

<!--en:ad250440-->
1. **Điểm bất động có chiếu.** Đối với một tập lồi đóng $C$, các điểm bất động của hạ gradient có chiếu :eqref:`eq_mdl-opt-pgd` chính là các điểm dừng có ràng buộc, bất kể cỡ bước $\eta > 0$.
    1. Cho $C = \{\mathbf{x} : \mathbf{x} \ge 0\}$. Hãy chứng minh rằng $\mathbf{x}^\star$ là một điểm bất động khi và chỉ khi, với mọi tọa độ $i$, hoặc $\partial f / \partial x_i (\mathbf{x}^\star) = 0$ và $x_i^\star \ge 0$, hoặc $\partial f / \partial x_i (\mathbf{x}^\star) > 0$ và $x_i^\star = 0$. Hãy chứng minh rằng các điều kiện này chính là các điều kiện KKT cho các ràng buộc $-x_i \le 0$, và biểu diễn các nhân tử theo $\nabla f(\mathbf{x}^\star)$.
    1. Gọt gradient cập nhật $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\,\Pi_{B_c}(\nabla f(\mathbf{x}_k))$, trong đó $B_c = \{\mathbf{z} : \|\mathbf{z}\| \le c\}$. Hãy tìm các điểm bất động của phép cập nhật này và so sánh chúng với các điểm bất động của hạ gradient có chiếu lên hình cầu tham số $\{\mathbf{x} : \|\mathbf{x}\| \le r\}$. Phép cập nhật nào trong hai phép cập nhật trên giải một bài toán có ràng buộc?
    1. Trọng số nhị phân giới hạn một tham số vào tập không lồi $C = \{-1, 1\}$, và phép chiếu lên $C$ làm tròn về phần tử gần hơn (làm tròn về $1$ nếu cách đều). Cho $f(x) = \tfrac12 (x - a)^2$ với $0 < a < 1$. Với những cỡ bước nào thì $x = 1$ là điểm bất động của :eqref:`eq_mdl-opt-pgd`, và với những cỡ bước nào thì $x = -1$ là điểm bất động? Các điểm lặp sẽ diễn biến ra sao khi $\eta$ vượt quá cả hai khoảng đó? Điểm nào cực tiểu hóa $f$ trên $C$? Có điểm nào thỏa mãn $f'(x^\star)(x - x^\star) \ge 0$ với mọi $x \in C$ hay không? Bước nào trong lập luận điểm bất động không còn đúng đối với tập hợp này?
    1. Hãy chạy ô mã PGD trên nửa không gian với $\eta = 2.2/1000$ thay vì $0.0015$. Phép chiếu có tính không giãn; tại sao lần chạy này vẫn phân kỳ? Thừa số nào trong mệnh đề co vượt quá $1$?
   :exlabel:`ex_mdl-constrained-projected-fixed-points`

<!--en:96f784cf-->
1. [code] **Sparsemax và hình cầu $\ell_1$.** Hàm `project_simplex` tính phép chiếu lên đơn hình theo :eqref:`eq_mdl-opt-simplex`, tức là sparsemax; đầu ra thứ nhất của nó là vector sau khi chiếu.
    1. Hãy chứng minh rằng việc cộng cùng một hằng số vào mọi điểm số không làm thay đổi kết quả phép chiếu. Hãy chia các điểm số cho nhiệt độ $T > 0$, và gọi $u_1 > u_2$ là hai phần tử lớn nhất của $\mathbf{y}$. Hãy chứng minh rằng hình chiếu của $\mathbf{y} / T$ có dạng one-hot khi và chỉ khi $T \le u_1 - u_2$, đồng thời tìm giới hạn của nó khi $T \to \infty$. Hãy vẽ đồ thị số phần tử khác không của hình chiếu của $\mathbf{y} / T$ theo $T$ cho mười điểm số theo phân phối chuẩn tắc.
    1. Gọi $S$ là giá của $\mathbf{x}^\star$, và giả sử không có $y_i$ nào bằng ngưỡng $\tau$. Hãy suy ra ma trận Jacobi $\partial \mathbf{x}^\star / \partial \mathbf{y}$ từ :eqref:`eq_mdl-opt-simplex` :cite:`Martins.Astudillo.2016` và kiểm tra kết quả bằng sai phân hữu hạn trung tâm. Lượt lan truyền ngược qua sparsemax cần bao nhiêu phép toán số học cho một đầu vào có độ dài $n$?
    1. Hãy chứng minh rằng phép chiếu lên hình cầu $\ell_1$ là $\{\mathbf{x} : \|\mathbf{x}\|_1 \le z\}$ giữ nguyên dấu của $\mathbf{y}$ và, khi $\|\mathbf{y}\|_1 > z$, bằng $\mathrm{sign}(\mathbf{y}) \odot z\,\Pi_\Delta(|\mathbf{y}| / z)$ :cite:`Duchi.Shalev-Shwartz.Singer.ea.2008`. Hãy lập trình phép chiếu này bằng `project_simplex`. Hãy kiểm chứng kết quả bằng bất đẳng thức biến phân $(\mathbf{y} - \hat{\mathbf{x}})^\top(\mathbf{x} - \hat{\mathbf{x}}) \le 0$, được kiểm tra tại $2n$ điểm $\pm z\,\mathbf{e}_i$. Tại sao chỉ kiểm tra tại các điểm này là đủ?

<!--en:4f2ce876-->
1. **Điều kiện bậc hai trên mặt cầu.** ● Điều kiện Lagrange là điều kiện bậc nhất nên không thể phân biệt điểm cực tiểu với điểm yên ngựa. Một phép kiểm tra bậc hai phải tính đến độ cong của ràng buộc.
    1. Giả sử $f$ và $h$ khả vi liên tục hai lần, và giả sử $\mathbf{x}^\star$ thỏa mãn :eqref:`eq_mdl-opt-lagrange-condition` với nhân tử $\nu^\star$. Với mọi đường cong $\mathbf{x}(t)$ nằm trên $\{h = 0\}$ thỏa mãn $\mathbf{x}(0) = \mathbf{x}^\star$ và $\dot{\mathbf{x}}(0) = \mathbf{v}$, hãy chứng minh rằng

       $$\left.\frac{d^2}{dt^2} f(\mathbf{x}(t))\right|_{t=0} = \mathbf{v}^\top \nabla^2_{\mathbf{x}} \mathcal{L}(\mathbf{x}^\star, \nu^\star)\, \mathbf{v},$$

       với hàm Lagrange :eqref:`eq_mdl-opt-lagrangian-eq`. Từ đó hãy suy ra $\mathbf{v}^\top \nabla^2_{\mathbf{x}} \mathcal{L}\, \mathbf{v} \ge 0$ với mọi hướng tiếp tuyến $\mathbf{v}$ tại một điểm cực tiểu cục bộ. Tại sao chỉ riêng ma trận Hesse của $f$ lại không phải là ma trận đúng cho phép kiểm tra này? Ngược lại, tính xác định dương trên không gian tiếp tuyến kéo theo điểm cực tiểu cục bộ ngặt (:citet:`Nocedal.Wright.2006`, chương 12).
    1. Cho $\mathbf{A}$ là ma trận đối xứng có các trị riêng phân biệt $a_1 < a_2 < \cdots < a_n$ và các vector riêng đơn vị $\mathbf{q}_1, \ldots, \mathbf{q}_n$, đồng thời xét bài toán cực tiểu hóa $f(\mathbf{x}) = \mathbf{x}^\top \mathbf{A} \mathbf{x}$ với ràng buộc $\mathbf{x}^\top \mathbf{x} = 1$. Hãy chứng minh rằng các điểm Lagrange là $\pm \mathbf{q}_i$ với $\nu^\star = -a_i$, và tìm các trị riêng của $\nabla^2_{\mathbf{x}} \mathcal{L}$ trên không gian tiếp tuyến tại $\mathbf{q}_i$. Những điểm Lagrange nào là cực tiểu cục bộ, những điểm nào là cực đại cục bộ và những điểm nào là điểm yên ngựa? Tại $\mathbf{q}_i$ có bao nhiêu hướng giảm độc lập?
    1. Hạ gradient có chiếu lên mặt cầu, $\mathbf{x} \leftarrow (\mathbf{x} - \eta \nabla f(\mathbf{x})) / \|\mathbf{x} - \eta \nabla f(\mathbf{x})\|$, chiếu lên một tập không lồi. Hãy chứng minh rằng đối với hàm $f$ này, đây chính là phép lặp lũy thừa cho ma trận $\mathbf{I} - 2\eta \mathbf{A}$. Giả sử $a_1 + a_n > 0$. Xuất phát từ một điểm khởi tạo ngẫu nhiên, các điểm lặp $\mathbf{x}_k$ và các giá trị $f(\mathbf{x}_k)$ sẽ diễn biến như thế nào? Câu trả lời phụ thuộc ra sao vào $\eta > 0$?

<!--en:d77d2b57-->
1. **Cắt ngưỡng mềm theo khối.** Lượng phạt $\lambda\|\mathbf{w}\|_2$ đặt lên toàn bộ một vector chỉ có điểm gãy tại $\mathbf{w} = \mathbf{0}$. Các dưới gradient của nó là $\mathbf{w}/\|\mathbf{w}\|$ khi $\mathbf{w} \neq \mathbf{0}$ và là mọi vector thuộc hình cầu đơn vị tại $\mathbf{0}$ (nhân với $\lambda$).
    1. Hãy chứng minh rằng $\mathrm{prox}_{\lambda\|\cdot\|_2}(\mathbf{z}) = \max\left(0,\; 1 - \lambda/\|\mathbf{z}\|\right)\mathbf{z}$.
    1. Hãy so sánh mẫu phần tử bằng không của toán tử này với phép cắt ngưỡng mềm theo từng tọa độ :eqref:`eq_mdl-opt-soft-threshold`. Khi nào toán tử cận kề theo khối trả về đúng $\mathbf{0}$, và liệu nó có thể triệt tiêu một tọa độ đơn lẻ trong một khối hay không?
    1. Lượng phạt $\lambda\sum_u\|\mathbf{w}_u\|_2$, lấy tổng trên các vector trọng số đi ra $\mathbf{w}_u$ của các nút ẩn $u$ trong một mạng, có tác động gì lên mạng đó?
    1. [code] Hãy kiểm chứng câu (a) bằng cách cực tiểu hóa vét cạn trên một lưới 2 chiều với $\mathbf{z} = (0.3, 0.4)$ và $\mathbf{z} = (3, 4)$ khi $\lambda = 1$. Kết quả thu được là $\mathbf{0}$ và $(2.4, 3.2)$; vector $(2.4, 3.2)$ đã xuất hiện ở đâu trong mục này?
   :exlabel:`ex_mdl-constrained-group-lasso-prox`

<!--en:48a48c5d-->
1. **Phân rã Moreau.** ● *Liên hợp lồi* của $\psi$ là $\psi^*(\mathbf{y}) = \sup_{\mathbf{x}}\left(\mathbf{y}^\top\mathbf{x} - \psi(\mathbf{x})\right)$. Đối với một hàm lồi đóng chính thường $\psi$, có hai tính chất kết nối liên hợp lồi với toán tử cận kề :eqref:`eq_mdl-opt-prox`: $\mathbf{x} = \mathrm{prox}_\psi(\mathbf{z})$ khi và chỉ khi $\mathbf{z} - \mathbf{x} \in \partial \psi(\mathbf{x})$ (tập các dưới gradient), và $\mathbf{y} \in \partial \psi(\mathbf{x})$ khi và chỉ khi $\mathbf{x} \in \partial \psi^*(\mathbf{y})$ :cite:`Parikh.Boyd.2014`.
    1. Hãy suy ra phân rã Moreau $\mathbf{z} = \mathrm{prox}_\psi(\mathbf{z}) + \mathrm{prox}_{\psi^*}(\mathbf{z})$.
    1. Liên hợp của $\psi = \lambda\|\cdot\|_1$ là hàm chỉ thị của hình hộp $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le \lambda\}$. Hãy chứng minh rằng phân rã này biểu diễn phép cắt ngưỡng mềm :eqref:`eq_mdl-opt-soft-threshold` dưới dạng $\mathbf{z}$ trừ đi một bản sao bị gọt ngưỡng của $\mathbf{z}$.
    1. Liên hợp của $\psi = \lambda\|\cdot\|_2$ là hàm chỉ thị của hình cầu $\ell_2$ bán kính $\lambda$, mà toán tử cận kề của nó chính là phép chiếu lên hình cầu, tức ánh xạ gọt theo chuẩn trong kỹ thuật gọt gradient. Hãy dùng phân rã Moreau để khôi phục công thức cắt ngưỡng mềm theo khối ở bài tập group lasso từ công thức gọt theo chuẩn. Với $\mathbf{z} = (3, 4)$ và $\lambda = 1$, hai vector nào trong mục này có tổng bằng $\mathbf{z}$?
   :exlabel:`ex_mdl-convexity-moreau-decomposition`

<!--en:78145982-->
1. [code] **Gradient cận kề tăng tốc.** ● FISTA :cite:`Beck.Teboulle.2009` bổ sung động lượng vào phép cập nhật ISTA :eqref:`eq_mdl-opt-ista` cho $F = s + \psi$. Với $\mathbf{v}_1 = \mathbf{x}_0$ và $t_1 = 1$, thuật toán lặp với $k \ge 1$ theo công thức

   $$\begin{aligned}\mathbf{x}_k &= \mathrm{prox}_{\eta \psi}\bigl(\mathbf{v}_k - \eta \nabla s(\mathbf{v}_k)\bigr), \\ t_{k+1} &= \tfrac12\Bigl(1 + \sqrt{1 + 4t_k^2}\Bigr), \\ \mathbf{v}_{k+1} &= \mathbf{x}_k + \frac{t_k - 1}{t_{k+1}}\,(\mathbf{x}_k - \mathbf{x}_{k-1}).\end{aligned}$$

   Với $\eta = 1/L$, độ lệch hàm mục tiêu của FISTA thỏa mãn $F(\mathbf{x}_k) - F^\star \le 2L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(k+1)^2$, so với $O(1/k)$ của ISTA.
    1. Hãy chứng minh rằng toán tử cận kề có tính không giãn, $\|\mathrm{prox}_{\eta\psi}(\mathbf{u}) - \mathrm{prox}_{\eta\psi}(\mathbf{v})\| \le \|\mathbf{u} - \mathbf{v}\|$, bằng cách cộng hai bất đẳng thức dưới gradient đặc trưng cho $\mathrm{prox}_{\eta\psi}(\mathbf{u})$ và $\mathrm{prox}_{\eta\psi}(\mathbf{v})$, tương tự như trong chứng minh cho phép chiếu.
    1. Hãy thêm FISTA vào ô mã ISTA trên cùng bài toán lasso, rồi vẽ đồ thị $F(\mathbf{x}_k) - F^\star$ của cả hai phương pháp qua 100 bước trên trục logarit, với $F^\star$ được lấy từ $10^4$ bước ISTA. Phương pháp nào dẫn trước sau 10 bước, và phương pháp nào dẫn trước sau 30 bước? Hãy giải thích đường thẳng của ISTA bằng mệnh đề co của PGD và kết quả câu (a).
    1. Giá trị $F(\mathbf{x}_k)$ có đơn điệu dọc theo các bước lặp FISTA hay không?
    1. Hãy thay $\mathbf{A}$ bằng một ma trận Gauss cỡ $30 \times 100$, gài cùng ba hệ số khác không như trước, rồi chạy cả hai phương pháp trong 1000 bước. Lúc này FISTA dẫn trước trên khoảng giá trị nào của $k$? Tại sao ISTA vẫn kết thúc bằng một pha hội tụ tuyến tính nhanh mặc dù $\mathbf{A}^\top\mathbf{A}$ suy biến?
   :exlabel:`ex_mdl-convexity-accelerated-proximal-gradient`

<!--en:6b68d4f6-->
[Thảo luận](https://d2l.discourse.group/t/36831)

<!--en:27bad0b5-->
Tối ưu hóa có ràng buộc<br>**nhân tử Lagrange · điều kiện KKT · phép chiếu Euclid và chiếu đơn hình · toán tử cận kề và ISTA · hạ theo tọa độ**

<!--en:3fc41ac8-->
::: {.slide title="Khi điểm tối ưu có gradient khác không"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:97a948a1-->
Chiếu $\mathbf{y} = (3, 4)$ lên đĩa tròn đơn vị $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - 1) \le 0$ cực tiểu hóa $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|_2^2$:

<!--en:a15989bd-->
- **Gradient khác không tại $\mathbf{x}^\star = (0.6, 0.8)$:** $\nabla f(\mathbf{x}^\star) = (-2.4, -3.2) \neq \mathbf{0}$.

<!--en:672eed55-->
- **Cân bằng lực:** Không dịch chuyển hợp lệ nào làm giảm $f$ vì pháp tuyến biên hướng ra ngoài $\nabla g(\mathbf{x}^\star)$ đẩy ngược lại với nhân tử $\lambda^\star = 4$.

<!--en:e9075685-->
::: {.slide title="Ràng buộc đẳng thức và tính tiếp xúc của đường mức"}

<!--en:b87e66e5-->
[Nhân tử Lagrange]{.kicker}

<!--en:e1612161-->
Xét bài toán cực tiểu hóa hàm mục tiêu khả vi $f(\mathbf{x})$ trên mặt đẳng thức $h(\mathbf{x}) = 0$ (chẳng hạn đường tròn đơn vị $h(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) = 0$):

<!--en:63c21f14-->
- **Đường mức cắt ngang không thể tối ưu:** Nếu đường mức của $f$ cắt $\{h = 0\}$, thì $\nabla f$ có thành phần khác không tiếp tuyến với mặt ràng buộc, tạo ra phương giảm chấp nhận được.

<!--en:76fdca57-->
- **Điều kiện tiếp xúc:** Tại mọi cực trị địa phương $\mathbf{x}^\star$ thỏa mãn $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$, đường mức của $f$ tiếp xúc với $\{h = 0\}$, nên hai vector pháp tuyến song song với nhau:
  $$\nabla f(\mathbf{x}^\star) + \nu^\star\,\nabla h(\mathbf{x}^\star) = \mathbf{0}$$

<!--en:75a136d9-->
::: {.slide title="Hàm Lagrange và điều kiện dừng trên đường tròn"}

<!--en:b87e66e5-2-->
[Nhân tử Lagrange]{.kicker}

<!--en:6e363a63-->
Ta gói cả hai yêu cầu – hai pháp tuyến cùng phương và điều kiện chấp nhận được $h(\mathbf{x}) = 0$ – vào một hàm duy nhất của $(\mathbf{x}, \nu)$ là **hàm Lagrange**:

<!--en:942b48ff-->
- **Giải bài toán đường tròn đơn vị ($\mathbf{y} = (3, 4)$):**
  1. Điều kiện dừng $\nabla_{\mathbf{x}}\mathcal{L} = (\mathbf{x} - \mathbf{y}) + \nu\mathbf{x} = \mathbf{0}$ đặt $\mathbf{x} = \frac{\mathbf{y}}{1 + \nu}$ nằm trên tia đi qua $\mathbf{y}$.
  2. Tính chấp nhận được $\|\mathbf{x}\|_2 = 1$ đòi hỏi $|1 + \nu| = \|\mathbf{y}\|_2 = 5$, cho hai nghiệm:
     - **$\nu^\star = +4$:** $\mathbf{x}^\star = (0.6, 0.8)$ cách $\mathbf{y}$ khoảng cách $4$ ($f = 8$, **cực tiểu toàn cục**).
     - **$\nu = -6$:** $\mathbf{x} = (-0.6, -0.8)$ cách $\mathbf{y}$ khoảng cách $6$ ($f = 18$, **cực đại toàn cục**).

<!--en:5c616901-->
- **Vì sao cần $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$:** Trên bài toán $\min x_1$ thỏa mãn $h(x_1, x_2) = x_1^2 + x_2^2 = 0$, điểm chấp nhận được duy nhất $\mathbf{0}$ có $\nabla f(\mathbf{0}) = (1, 0)$ nhưng $\nabla h(\mathbf{0}) = \mathbf{0}$, nên không tồn tại nhân tử $\nu$ nào.

<!--en:71a31778-->
::: {.slide title="Điểm gần nhất trên siêu phẳng và giá bóng"}

<!--en:b87e66e5-3-->
[Nhân tử Lagrange]{.kicker}

<!--en:f3911b8f-->
Cực tiểu hóa $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|_2^2$ trên siêu phẳng $h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = 0$ cho $\mathbf{x} = -\nu\mathbf{a}$ và:

<!--en:235ccc85-->
- **Giá bóng:** Lấy đạo hàm $p^\star(b)$ theo ngưỡng $b$ cho thấy $\frac{\partial p^\star(b)}{\partial b} = -\nu^\star$.

<!--en:0b83bc9f-->
::: {.slide title="Ràng buộc bất đẳng thức: vách biên hoạt động và không hoạt động"}

<!--en:337be85b-->
[Ràng buộc bất đẳng thức]{.kicker}

<!--en:1a5c79be-->
Cực tiểu hóa $\tfrac12\|\mathbf{x} - \mathbf{y}\|_2^2$ trên hình cầu đặc $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - r^2) \le 0$ tách thành hai chế độ:

<!--en:2b5a606c-->
- **Không hoạt động ($g(\mathbf{x}^\star) < 0$, $\|\mathbf{y}\| < r$):** $\mathbf{x}^\star = \mathbf{y}$ nằm bên trong hình cầu và $\lambda^\star = 0$.

<!--en:46fd58d2-->
- **Hoạt động ($g(\mathbf{x}^\star) = 0$, $\|\mathbf{y}\| \ge r$):** $\mathbf{x}^\star = r\mathbf{y}/\|\mathbf{y}\|$ nằm ngay trên mặt cầu biên với $\lambda^\star \ge 0$.

<!--en:2ba6b73b-->
::: {.slide title="Kiểm chứng cân bằng lực trong gọt gradient"}

<!--en:337be85b-2-->
[Ràng buộc bất đẳng thức]{.kicker}

<!--en:4f206d35-->
Với $\mathbf{y} = (3, 4)$ và bán kính $r = 1$, công thức ràng buộc hoạt động cho $\lambda^\star = 5/1 - 1 = 4$ và $\mathbf{x}^\star = (0.6, 0.8)$:

<!--en:a3f667c5-->
**Vì sao nhân tử bất đẳng thức phải không âm ($\lambda^\star \ge 0$):** Do $\nabla g(\mathbf{x}^\star)$ hướng *ra ngoài* tập chấp nhận được $\{g \le 0\}$, điều kiện dừng $-\nabla f(\mathbf{x}^\star) = \lambda^\star \nabla g(\mathbf{x}^\star)$ với $\lambda^\star \ge 0$ đảm bảo phương đi xuống $-\nabla f$ kéo ra phía ngoài ép vào vách biên. Nếu $\lambda^\star < 0$, $-\nabla f$ sẽ hướng *vào trong*, nên chỉ cần bước vào phần trong miền sẽ làm giảm $f$.

<!--en:e2295582-->
::: {.slide title="Bốn điều kiện Karush–Kuhn–Tucker (KKT)"}

<!--en:03246263-->
[Điều kiện KKT]{.kicker}

<!--en:5e79d6f2-->
Với bài toán $\min_{\mathbf{x}} f(\mathbf{x})$ thỏa mãn $g_i(\mathbf{x}) \le 0$ và $h_j(\mathbf{x}) = 0$, lập $\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f(\mathbf{x}) + \sum_i \lambda_i g_i(\mathbf{x}) + \sum_j \nu_j h_j(\mathbf{x})$:

<!--en:b2d6f59f-->
- **Tính chấp nhận được:** Gốc ($g_i(\mathbf{x}^\star) \le 0, h_j(\mathbf{x}^\star) = 0$) và đối ngẫu ($\lambda_i^\star \ge 0$).

<!--en:93edc294-->
- **Độ bù lỏng:** $\lambda_i^\star g_i(\mathbf{x}^\star) = 0$ với mọi $i$ (các vách biên không hoạt động không tác dụng lực).

<!--en:88c8e0a1-->
::: {.slide title="Hình học nón pháp tuyến của các ràng buộc hoạt động"}

<!--en:03246263-2-->
[Điều kiện KKT]{.kicker}

<!--en:6148fd1d-->
Nhờ độ bù lỏng, các ràng buộc không hoạt động ($g_i(\mathbf{x}^\star) < 0$) có $\lambda_i^\star = 0$ và rút khỏi tổng điều kiện dừng. Ký hiệu $\mathcal{A}(\mathbf{x}^\star) = \{i : g_i(\mathbf{x}^\star) = 0\}$ là tập hoạt động, với $\lambda_i^\star \ge 0$:

<!--en:de7c92a7-->
- **Nón pháp tuyến:** Tại điểm tối ưu, phương giảm nhanh nhất $-\nabla f(\mathbf{x}^\star)$ phải nằm trong hình nón lồi sinh bởi các pháp tuyến ngoài $\nabla g_i(\mathbf{x}^\star)$ của những vách biên hoạt động.

<!--en:0f8b3ad5-->
- **Lưu ý phi lồi:** Trên bài toán $\min_{x \in [-1, 1]} -x^2$, điểm trong $x = 0$ thỏa mãn cả bốn điều kiện KKT với $\lambda_1 = \lambda_2 = 0$, nhưng $x = 0$ lại là *cực đại* toàn cục.

<!--en:00a52566-->
::: {.slide title="Điều kiện chuẩn tắc ràng buộc: LICQ và quy tắc Slater"}

<!--en:449fc0b5-->
[Điều kiện cần và đủ của KKT]{.kicker}

<!--en:561d1d6d-->
Hai điều kiện chính quy đảm bảo mọi cực tiểu cục bộ đều là điểm KKT (ngăn các điểm nhọn suy biến trên biên nơi gradient ràng buộc sụp đổ):

<!--en:5ab442db-->
- **1. Điều kiện chuẩn tắc ràng buộc độc lập tuyến tính (LICQ, bài toán trơn tổng quát):**
  Các gradient của mọi bất đẳng thức hoạt động và mọi đẳng thức tại $\mathbf{x}^\star$,
  $$\big\{\nabla g_i(\mathbf{x}^\star) : i \in \mathcal{A}(\mathbf{x}^\star)\big\} \cup \big\{\nabla h_j(\mathbf{x}^\star) : j = 1, \ldots, p\big\},$$
  độc lập tuyến tính với nhau.

<!--en:3174f87d-->
- **2. Điều kiện Slater (bài toán lồi: $f, g_i$ lồi, $h_j$ affine):**
  Tồn tại một điểm chấp nhận được ngặt $\bar{\mathbf{x}}$ thỏa mãn:
  $$g_i(\bar{\mathbf{x}}) < 0 \;\text{ (for all non-affine } g_i\text{)}, \qquad g_i(\bar{\mathbf{x}}) \le 0 \;\text{ (for affine } g_i\text{)}, \qquad h_j(\bar{\mathbf{x}}) = 0 \;\forall\,j$$
  Kiểm tra điều kiện Slater chỉ cần tìm đúng một điểm trong (chẳng hạn $\bar{\mathbf{x}} = \mathbf{0}$ cho mọi hình cầu chuẩn bán kính $r > 0$) mà không cần biết trước $\mathbf{x}^\star$.

<!--en:6d26d651-->
::: {.slide title="Chứng minh điều kiện đủ của KKT dưới tính lồi"}

<!--en:449fc0b5-2-->
[Điều kiện cần và đủ của KKT]{.kicker}

<!--en:71287f67-->
Đối với bài toán lồi ($f$ và $g_i$ lồi và khả vi, $h_j$ affine), các điều kiện KKT **luôn là điều kiện đủ** cho tối ưu toàn cục mà không cần bất kỳ điều kiện chuẩn tắc ràng buộc nào:

<!--en:048fea72-->
- **Mệnh đề:** Nếu $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ thỏa mãn các điều kiện KKT trên bài toán lồi, thì $f(\mathbf{x}^\star) \le f(\mathbf{x})$ với mọi $\mathbf{x}$ chấp nhận được.

<!--en:ea213e18-->
- **Chứng minh trong ba dòng:**
  1. Cố định các nhân tử KKT và xét $\varphi(\mathbf{x}) = \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) = f(\mathbf{x}) + \sum_i \lambda_i^\star g_i(\mathbf{x}) + \sum_j \nu_j^\star h_j(\mathbf{x})$. Vì $\lambda_i^\star \ge 0$, $\varphi(\mathbf{x})$ là tổng có trọng số không âm của các hàm lồi cộng thêm hàm affine, nên $\varphi$ lồi trên $\mathbb{R}^n$.
  2. Theo điều kiện dừng KKT, $\nabla\varphi(\mathbf{x}^\star) = \mathbf{0}$, nên $\mathbf{x}^\star$ là cực tiểu toàn cục không ràng buộc của $\varphi$: $\varphi(\mathbf{x}) \ge \varphi(\mathbf{x}^\star)$ với mọi $\mathbf{x} \in \mathbb{R}^n$.
  3. Với mọi $\mathbf{x}$ chấp nhận được ($g_i(\mathbf{x}) \le 0, h_j(\mathbf{x}) = 0$), độ bù lỏng ($\lambda_i^\star g_i(\mathbf{x}^\star) = 0$) suy ra:
     $$f(\mathbf{x}) \ge f(\mathbf{x}) + \sum_{i=1}^m \lambda_i^\star g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j^\star h_j(\mathbf{x}) = \varphi(\mathbf{x}) \ge \varphi(\mathbf{x}^\star) = f(\mathbf{x}^\star)$$

<!--en:c81b9aec-->
::: {.slide title="Phép chiếu Euclid lên tập lồi đóng"}

<!--en:ffb1cc92-->
[Phép chiếu]{.kicker}

<!--en:db2b6ee0-->
Với mọi tập lồi đóng khác rỗng $C \subseteq \mathbb{R}^n$, **phép chiếu Euclid** $\Pi_C(\mathbf{y})$ ánh xạ $\mathbf{y} \in \mathbb{R}^n$ tới điểm gần nhất duy nhất thuộc $C$:

<!--en:874ec675-->
- **Sự tồn tại và tính duy nhất:** Giao $C$ với một hình cầu đóng quanh $\mathbf{y}$ tạo ra tập compact (đảm bảo tồn tại nhờ tính liên tục), còn tính lồi mạnh hệ số $1$ của $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ đảm bảo tính duy nhất.

<!--en:f497f485-->
- **Từ điển dạng đóng của các phép chiếu cơ bản:**
  - *Hình cầu Euclid $\{ \|\mathbf{x}\|_2 \le r \}$:* $\Pi_C(\mathbf{y}) = \frac{\mathbf{y}}{\max(1,\, \|\mathbf{y}\|_2 / r)}$.
  - *Hình hộp căn chỉnh trục $[a_i, b_i]$:* $\Pi_C(\mathbf{y})_i = \min\big(b_i, \max(a_i, y_i)\big)$ (cắt ngưỡng theo từng tọa độ).
  - *Nửa không gian $\{ \mathbf{a}^\top\mathbf{x} \ge b \}$:* $\Pi_C(\mathbf{y}) = \mathbf{y} + \frac{\max(0,\, b - \mathbf{a}^\top\mathbf{y})}{\|\mathbf{a}\|_2^2}\,\mathbf{a}$.

<!--en:ba489448-->
::: {.slide title="Bất đẳng thức biến phân góc tù"}

<!--en:ffb1cc92-2-->
[Phép chiếu]{.kicker}

<!--en:9c649b53-->
Điểm $\hat{\mathbf{x}} \in C$ là hình chiếu $\Pi_C(\mathbf{y})$ khi và chỉ khi vector phần dư $\mathbf{y} - \hat{\mathbf{x}}$ hợp một góc tù (hoặc góc vuông) $\ge 90^\circ$ với mọi dây cung chấp nhận được $\mathbf{x} - \hat{\mathbf{x}}$ đi vào $C$ ($\forall\,\mathbf{x} \in C$):

<!--en:48925e4e-->
- **Điều kiện cần:** Dịch chuyển dọc theo $(1-\theta)\hat{\mathbf{x}} + \theta\mathbf{x} \in C$ không thể làm giảm $\varphi(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$, nên $\nabla\varphi(\hat{\mathbf{x}})^\top(\mathbf{x} - \hat{\mathbf{x}}) = (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge 0$.

<!--en:5a320c57-->
- **Điều kiện đủ:** Theo cận tiếp tuyến cho hàm lồi $\varphi$, $\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}}) + (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge \varphi(\hat{\mathbf{x}})$.

<!--en:19d25f80-->
::: {.slide title="Chứng minh phép chiếu có tính không giãn"}

<!--en:ffb1cc92-3-->
[Phép chiếu]{.kicker}

<!--en:eafd7bae-->
Chiếu hai điểm lên tập lồi đóng $C$ không bao giờ làm tăng khoảng cách Euclid giữa chúng:

<!--en:ba347460-->
- **Chứng minh trong ba dòng:** Cộng hai bất đẳng thức góc tù $(\mathbf{x} - \mathbf{u})^\top(\mathbf{v} - \mathbf{u}) \le 0$ và $(\mathbf{y} - \mathbf{v})^\top(\mathbf{u} - \mathbf{v}) \le 0$ (với $\mathbf{u} = \Pi_C(\mathbf{x}), \mathbf{v} = \Pi_C(\mathbf{y})$) để thu được $\|\mathbf{u} - \mathbf{v}\|_2^2 \le (\mathbf{x} - \mathbf{y})^\top(\mathbf{u} - \mathbf{v})$, rồi áp dụng bất đẳng thức Cauchy–Schwarz.

<!--en:f7328b02-->
::: {.slide title="Hạ gradient có chiếu và điểm bất động"}

<!--en:a5da397f-->
[Hạ gradient có chiếu]{.kicker}

<!--en:9457b46a-->
**Hạ gradient có chiếu (PGD)** luân phiên một bước gradient với phép chiếu Euclid lên $C$:

<!--en:aadb6a96-->
- **Chứng chỉ điểm bất động:** $\mathbf{x}^\star = \Pi_C(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star))$ khi và chỉ khi $\nabla f(\mathbf{x}^\star)^\top(\mathbf{x} - \mathbf{x}^\star) \ge 0$ với mọi $\mathbf{x} \in C$ (không còn phương giảm chấp nhận được; là tối ưu toàn cục khi $f$ lồi).

<!--en:618d29f5-->
::: {.slide title="Vì sao PGD co nhanh ngang với GD không ràng buộc"}

<!--en:a5da397f-2-->
[Hạ gradient có chiếu]{.kicker}

<!--en:407b2fae-->
Việc thêm bước chiếu sau mỗi cập nhật gradient có làm chậm tốc độ hội tụ không? Trên hàm $\mu$-lồi mạnh và $L$-trơn ($\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$), tính không giãn đảm bảo *đúng cùng* hệ số co trường hợp xấu nhất $\rho = \max(|1 - \eta\mu|, |1 - \eta L|)$ như hạ gradient không ràng buộc:

<!--en:8502c261-->
- **Bước 1: viết $\mathbf{x}^\star$ dưới dạng điểm bất động:** $\mathbf{x}^\star = \Pi_C\big(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)\big)$.

<!--en:4e5e3f43-->
- **Bước 2: gỡ bỏ $\Pi_C$ nhờ tính không giãn:**
  $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| = \big\|\Pi_C(\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k)) - \Pi_C(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star))\big\| \le \big\|(\mathbf{x}_k - \mathbf{x}^\star) - \eta\big(\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star)\big)\big\|$$

<!--en:52b8d0d8-->
- **Bước 3: áp dụng định lý cơ bản của giải tích:** Với $\bar{\mathbf{H}} = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t(\mathbf{x}_k - \mathbf{x}^\star))\,dt$ ($\mu\mathbf{I} \preceq \bar{\mathbf{H}} \preceq L\mathbf{I}$),
  $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \big\|(\mathbf{I} - \eta\bar{\mathbf{H}})(\mathbf{x}_k - \mathbf{x}^\star)\big\| \le \max\big(|1 - \eta\mu|,\, |1 - \eta L|\big)\,\|\mathbf{x}_k - \mathbf{x}^\star\|$$

<!--en:09fb2a26-->
::: {.slide title="Động lực học hai pha của PGD trên thung lũng κ = 1000"}

<!--en:a5da397f-3-->
[Hạ gradient có chiếu]{.kicker}

<!--en:f3d08a2a-->
Cực tiểu hóa $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ trên nửa không gian $x_1 + x_2 \ge 1$ ($\mathbf{x}^\star = (\frac{1000}{1001}, \frac{1}{1001})$, $\lambda^\star = \frac{1000}{1001}$) bằng PGD với $\eta = 1.5 \times 10^{-3}$ từ $(3, 4)$:

<!--en:b2b5a5ad-->
- **Vì sao chỉ mất $738$ bước thay vì $10{,}200$?** Sau bước đầu tiên có chiếu, điểm lặp trôi qua phần trong miền tới bước $732$ ở tốc độ chậm $1 - \eta = 0.9985$. Ngay khi chạm đường biên $x_1 + x_2 = 1$ ở bước $733$, hàm bậc hai thu hẹp dọc theo đường thẳng có độ cong $500.5$, co nhanh với hệ số $1 - 500.5\eta = 0.249$ mỗi bước.

<!--en:8745beec-->
::: {.slide title="Chiếu lên đơn hình xác suất (sparsemax)"}

<!--en:8ffaa442-->
[Phép chiếu đơn hình]{.kicker}

<!--en:80f6d60d-->
Để chiếu vector điểm số $\mathbf{y} \in \mathbb{R}^n$ lên đơn hình xác suất $\Delta = \{\mathbf{x} \succeq \mathbf{0} : \mathbf{1}^\top\mathbf{x} = 1\}$, giải bài toán $\min_{\mathbf{x} \in \Delta}\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$:

<!--en:538d112d-->
- **Điều kiện dừng và bù lỏng KKT:** Với nhân tử $\tau$ trên $\sum_i x_i = 1$ và $\lambda_i \ge 0$ trên $-x_i \le 0$, điều kiện dừng $x_i - y_i + \tau - \lambda_i = 0$ cùng $\lambda_i x_i = 0$ thu gọn về $x_i^\star = \max(y_i - \tau,\, 0)$, trong đó $\tau$ được xác định duy nhất bởi ngân sách tổng đơn vị:
  $$\sum_{i=1}^n \max(y_i - \tau,\, 0) = 1$$

<!--en:b39abe67-->
- **Thuật toán sắp xếp và cắt ngưỡng chính xác $O(n\log n)$:** Sắp xếp $u_1 \ge \cdots \ge u_n$, lập $\tau_k = \frac{1}{k}\big(\sum_{j=1}^k u_j - 1\big)$ và chọn $k$ lớn nhất thỏa mãn $u_k > \tau_k$.

<!--en:b3b793df-->
::: {.slide title="Chứng nhận phép chiếu đơn hình qua kiểm tra các đỉnh"}

<!--en:8ffaa442-2-->
[Phép chiếu đơn hình]{.kicker}

<!--en:9338f552-->
Vì $x_i(\tau) = \max(y_i - \tau, 0)$ và $\lambda_i(\tau) = \max(0, \tau - y_i)$ luôn thỏa mãn điều kiện dừng, tính chấp nhận được đối ngẫu và độ bù lỏng với *mọi* vô hướng $\tau$, việc chỉ kiểm tra ba phần dư KKT đó rất dễ bị đánh lừa bởi một giá trị $\tau$ sai:

<!--en:a3bd6bd8-->
- Chỉ ngân sách tổng đơn vị $\sum_i x_i = 1$ cùng chứng chỉ góc tù kiểm tra tại $n$ đỉnh đơn hình $\mathbf{e}_i$ là $\max_{1 \le i \le n}(\mathbf{y} - \mathbf{x}^\star)^\top(\mathbf{e}_i - \mathbf{x}^\star) \le 0$ mới chứng nhận chắc chắn rằng $\mathbf{x}^\star = \Pi_\Delta(\mathbf{y})$.

<!--en:a7174e79-->
::: {.slide title="Vì sao hạ dưới gradient không tạo ra được tính thưa"}

<!--en:f48e9910-->
[Toán tử cận kề]{.kicker}

<!--en:b9c976c0-->
Hồi quy **lasso** cực tiểu hóa $F(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|_2^2 + \lambda\|\mathbf{w}\|_1$ ($\mathbf{A} \in \mathbb{R}^{100 \times 8}$, cài sẵn $5$ trọng số bằng không, $\lambda = 3$). Điều gì xảy ra nếu chạy hạ dưới gradient $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\big(\mathbf{A}^\top(\mathbf{A}\mathbf{w}_k - \mathbf{b}) + \lambda\,\mathrm{sign}(\mathbf{w}_k)\big)$ tại $\eta = 1/L$?

<!--en:a33a045c-->
**Vì sao các bước dưới gradient rung lắc qua điểm không:** Tại một tọa độ cài sẵn bằng không, gradient trơn có độ lớn $< \lambda$, nên cú hích dưới gradient $\pm\eta\lambda$ lấn át nó và lật dấu tọa độ gần như ở mọi bước, kết quả là thu được $0$ phần tử bằng không đúng nghĩa.

<!--en:f53f0da1-->
::: {.slide title="Cắt ngưỡng mềm và toán tử cận kề"}

<!--en:f48e9910-2-->
[Toán tử cận kề]{.kicker}

<!--en:d30e774d-->
**Toán tử cận kề** cực tiểu hóa hàm phạt lồi không trơn $\psi(\mathbf{x})$ cân bằng với lực neo bậc hai vào điểm $\mathbf{z}$:

<!--en:ea1bbf69-->
- **Cắt ngưỡng mềm 1D ($\psi(x) = \lambda|x|$):** Theo quy tắc Fermat $0 \in \lambda\partial|x| + (x - z)$, ta có $\mathrm{prox}_{\lambda|\cdot|}(z) = \mathrm{sign}(z)\max(|z| - \lambda, 0)$, tạo ra **vùng chết** bằng không tuyệt đối khi $|z| \le \lambda$.

<!--en:e65d17ab-->
::: {.slide title="Hạ gradient cận kề (ISTA) khôi phục các tọa độ bằng không đúng nghĩa"}

<!--en:f48e9910-3-->
[Toán tử cận kề]{.kicker}

<!--en:e94d170e-->
Với hàm mục tiêu hợp thành $F(\mathbf{w}) = s(\mathbf{w}) + \psi(\mathbf{w})$ trong đó $s$ lồi và $L$-trơn còn $\psi$ lồi đóng chính thường, **hạ gradient cận kề** cực tiểu hóa cận trên bậc hai từ tính $L$-trơn của $s$ cộng với hàm phạt $\psi$ *chính xác*:

<!--en:1e49517a-->
- Khi $\psi(\mathbf{w}) = \lambda\|\mathbf{w}\|_1$, phép cập nhật này là **ISTA** (thuật toán co rút–cắt ngưỡng lặp): vùng chết $[-\eta\lambda, \eta\lambda]$ hấp thụ trọn biên độ rung lắc của hạ dưới gradient, khôi phục gọn gàng cả $5$ số không cài sẵn.

<!--en:32fc2098-->
::: {.slide title="Hạ theo tọa độ tuần hoàn trên bài toán lasso"}

<!--en:07d2c9a4-->
[Hạ theo tọa độ]{.kicker}

<!--en:81f2c977-->
Vì $\|\mathbf{w}\|_1 = \sum_{j=1}^d |w_j|$ tách biến qua từng tọa độ, cực tiểu hóa hàm lasso dọc theo một trọng số đơn lẻ $w_j$ (với phần dư từng phần $\mathbf{r}_{-j} = \mathbf{b} - \sum_{i \neq j}\mathbf{a}_i w_i$ và tương quan $c_j = \mathbf{a}_j^\top\mathbf{r}_{-j}$) có nghiệm dạng đóng chính xác:

<!--en:a4b62c49-->
- **Vì sao quét tọa độ thắng ISTA:** Mỗi bước tọa độ dùng độ cong cột đơn của riêng nó $L_j = \|\mathbf{a}_j\|_2^2 \approx 100$ thay vì trần trị riêng toàn cục $L = \lambda_{\max}(\mathbf{A}^\top\mathbf{A}) \approx 160$, chạm ngưỡng $10^{-8}$ sau $4$–$6$ lượt quét so với $12$–$25$ bước của ISTA.

<!--en:6e44ef82-->
::: {.slide title="Kiểm tra khái niệm: KKT, chiếu đơn hình và toán tử cận kề"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:e713842f-->
Thực hiện ba phép tính sau bằng quy tắc KKT và toán tử cận kề:

<!--en:1b806048-->
1. Chiếu $\mathbf{y}_1 = (1.5, 2.0)$ và $\mathbf{y}_2 = (0.3, 0.4)$ lên đĩa tròn đơn vị $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - 1) \le 0$. Điểm tối ưu $\mathbf{x}^\star$ và nhân tử KKT $\lambda^\star$ của từng trường hợp bằng bao nhiêu?

<!--en:9426e669-->
2. Chiếu vector điểm số $\mathbf{y} = (0.9, 0.5, -0.2)$ lên đơn hình xác suất $\Delta$: có bao nhiêu tọa độ còn dương ($k$), ngưỡng $\tau$ bằng bao nhiêu và $\Pi_\Delta(\mathbf{y})$ là gì?

<!--en:66611403-->
3. Tính toán tử cắt ngưỡng mềm $\mathrm{prox}_{\lambda|\cdot|}(z)$ với $\lambda = 0.7$ tại $z = 0.5$ và tại $z = -2.0$.

<!--en:59d4060d-->
**Đáp án:** **(1)** $\|\mathbf{y}_1\|_2 = 2.5 > 1$ (hoạt động): $\lambda^\star = 2.5 - 1 = \mathbf{1.5}$ và $\mathbf{x}^\star = \mathbf{y}_1 / 2.5 = \mathbf{(0.6, 0.8)}$. $\|\mathbf{y}_2\|_2 = 0.5 < 1$ (không hoạt động): $\lambda^\star = \mathbf{0}$ và $\mathbf{x}^\star = \mathbf{(0.3, 0.4)}$. **(2)** Các ngưỡng ứng viên $\tau_k = (\sum_{j \le k} y_j - 1)/k$: $\tau_1 = -0.1 < 0.9$ (hợp lệ), $\tau_2 = (1.4 - 1)/2 = 0.2 < 0.5$ (hợp lệ), $\tau_3 = 0.2/3 \approx 0.067 \not< -0.2$ (không hợp lệ). Vậy $k = 2$, $\tau = \mathbf{0.2}$ và $\Pi_\Delta(\mathbf{y}) = \mathbf{(0.7, 0.3, 0.0)}$. **(3)** Tại $z = 0.5$, $|0.5| \le 0.7$ rơi vào vùng chết nên $\mathrm{prox}_{0.7|\cdot|}(0.5) = \mathbf{0}$. Tại $z = -2.0$, $\mathrm{prox}_{0.7|\cdot|}(-2.0) = -(2.0 - 0.7) = \mathbf{-1.3}$.

<!--en:c6788622-->
::: {.slide title="Tóm tắt: tối ưu hóa có ràng buộc và các toán tử"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:fc612d2e-->
| Bài toán / phương pháp | Điều kiện toán học / quy tắc cập nhật | Đảm bảo tối ưu / tốc độ hội tụ | Vai trò trong học sâu và học máy |

<!--en:f2b24e1f-->
| **Lagrange đẳng thức** | $\nabla f(\mathbf{x}^\star) + \sum_j \nu_j^\star \nabla h_j(\mathbf{x}^\star) = \mathbf{0}$, $h_j = 0$ | Điều kiện cần dưới LICQ; $\nu_j^\star = -\partial p^\star/\partial b_j$ | Phép chiếu siêu phẳng, ràng buộc chuẩn hóa |

<!--en:5747d380-->
| **KKT bất đẳng thức** | Điều kiện dừng, chấp nhận được gốc/đối ngẫu ($\lambda_i^\star \ge 0$), $\lambda_i^\star g_i(\mathbf{x}^\star) = 0$ | Điều kiện đủ cho bài toán lồi; điều kiện cần dưới Slater | Gọt gradient, SVM, điều chuẩn ngân sách chuẩn |

<!--en:82ba748b-->
| **Phép chiếu Euclid $\Pi_C$** | $(\mathbf{y} - \Pi_C(\mathbf{y}))^\top(\mathbf{x} - \Pi_C(\mathbf{y})) \le 0\;\forall\mathbf{x}\in C$ | Duy nhất và không giãn ($\|\Pi_C(\mathbf{x}) - \Pi_C(\mathbf{y})\| \le \|\mathbf{x}-\mathbf{y}\|$) | PGD $\mathbf{x}_{k+1} = \Pi_C(\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k))$ co nhanh ít nhất bằng GD (cùng $\rho$) |

<!--en:950ef665-->
| **Phép chiếu đơn hình** | $x_i^\star = \max(y_i - \tau, 0)$ với $\sum_i x_i^\star = 1$ | Sắp xếp và cắt ngưỡng chính xác $O(n\log n)$ | Trọng số chú ý `sparsemax` có các phần tử bằng không đúng nghĩa |

<!--en:4db68f42-->
| **Gradient cận kề (ISTA)** | $\mathbf{w}_{k+1} = \mathrm{prox}_{\eta\psi}(\mathbf{w}_k - \eta\nabla s(\mathbf{w}_k))$ | $O(1/k)$ khi lồi, tuyến tính $(1-\mu/L)^k$ khi lồi mạnh | Cắt ngưỡng mềm $\mathrm{prox}_{\lambda\|\cdot\|_1}$ tạo tính thưa trọng số chính xác |
