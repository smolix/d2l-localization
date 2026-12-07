<!--en:75c07670-->
# Tính lồi

<!--en:ff8ee6bf-->
Khi một quá trình huấn luyện kết thúc, thông thường ta chỉ biết duy nhất một điều về điểm dừng: hàm mất mát không còn giảm tại đó nữa. Hạ gradient với cỡ bước an toàn sẽ đi tới một điểm như vậy một cách tin cậy, nơi gradient xấp xỉ bằng không (:numref:`sec_mdl-gradient-based-optimization`), còn phương pháp Newton đến đó nhanh hơn nữa, ngay cả khi điểm dừng hóa ra lại là một điểm yên ngựa (:numref:`sec_mdl-curvature-methods`). Không đảm bảo nào trong hai kết quả ấy cho ta biết liệu có một điểm tốt hơn nhiều đang ẩn ở nơi khác hay không. Trong mục này, ta đặt câu hỏi khi nào một điểm dừng thực sự là điểm tốt nhất có thể, và hạ gradient hội tụ về đó nhanh đến mức nào.

<!--en:3c25e1d1-->
Một thí nghiệm một chiều đơn giản cho thấy đây không phải là câu hỏi viển vông. Giả sử ta chạy cùng một vòng lặp hạ gradient từ $500$ điểm khởi tạo ngẫu nhiên, trước hết trên mặt bát $f(x) = (x - \tfrac12)^2$ rồi sau đó trên hàm hố đôi nghiêng $\phi(x) = (x^2 - 1)^2 + x/2$. Trên mặt bát, tất cả các lần chạy đều dừng tại cùng một điểm cực tiểu. Trên hàm hố đôi, gần một nửa số lần chạy bị mắc kẹt trong thung lũng nông hơn với giá trị mất mát cao hơn cực tiểu toàn cục gần một đơn vị. Những lần chạy bị mắc kẹt đó vẫn có gradient bằng không, đúng tất cả những gì một đảm bảo về tính dừng hứa hẹn, và chỉ nhìn vào gradient thì không có dấu hiệu nào cho thấy một thung lũng sâu hơn đang nằm ngay gần đó.

<!--en:2e54a59c-->
Sự khác biệt giữa hai hàm quy về một tính chất hình học duy nhất. Mọi dây cung nối hai điểm trên mặt bát đều nằm phía trên đồ thị của nó, trong khi hàm hố đôi có những dây cung cắt xuống phía dưới đường cong. Các hàm mà mọi dây cung luôn nằm trên hoặc phía trên đồ thị được gọi là *hàm lồi*, và đối với chúng, câu hỏi mở đầu của ta có câu trả lời gọn gàng nhất có thể: mọi cực tiểu cục bộ đều là cực tiểu toàn cục. Chứng minh chỉ mất ba dòng (:numref:`subsec_mdl-local-global`). Ẩn bên dưới kết quả này là một sự kiện còn hữu ích hơn nữa: bất kỳ đường tiếp tuyến nào của một hàm lồi cũng đều nằm bên dưới đồ thị trên toàn bộ miền xác định, do đó thông tin cục bộ tại một điểm duy nhất ràng buộc hàm số ở mọi nơi. Lấy tổng cận dưới tiếp tuyến này dọc theo các bước lặp của hạ gradient cho ta tốc độ hội tụ đúng từ mọi điểm khởi tạo. Lấy trung bình nó theo một biến ngẫu nhiên cho ta bất đẳng thức Jensen, công cụ chủ lực của các chương xác suất và lý thuyết thông tin.

<!--en:7a9de611-->
Mục này trình bày khá nhiều nội dung, nhưng không phải kết quả nào cũng có tầm quan trọng ngang nhau. Có ba ý tưởng đáng để bạn luôn ghi nhớ: cận dưới tiếp tuyến, tính chất mọi cực tiểu cục bộ đều là toàn cục và tốc độ hội tụ tuyến tính của hạ gradient, mà chứng minh của nó dựa trên một bất đẳng thức duy nhất vẫn còn đúng ngay cả khi tính lồi không còn. Ta sẽ bắt đầu với tập lồi và ba phép kiểm tra tương đương cho hàm lồi, suy ra các hệ quả chính, rồi xây dựng một bộ quy tắc ngắn gọn để nhận biết các hàm mất mát lồi. Vì hàm mất mát của mạng sâu không lồi, ta khép lại bằng câu hỏi những phần nào của lý thuyết này vẫn chuyển sang được cho chúng. Nếu đang vội, bạn có thể đọc điều kiện dây cung và điều kiện tiếp diện trong :numref:`subsec_mdl-three-lenses` rồi chuyển thẳng tới :numref:`subsec_mdl-why-convexity-matters`. Hai ví dụ sẽ đồng hành cùng ta xuyên suốt: hàm bậc hai quen thuộc của chương $\tfrac12(x_1^2 + 1000\,x_2^2)$ để đo tốc độ hội tụ, và hàm hố đôi $\phi$, vốn vi phạm mọi phép kiểm tra tính lồi mà ta áp dụng lên nó.

<!--en:3896d366-->
## Tập lồi

<!--en:b850c450-->
Vì hàm lồi được định nghĩa dọc theo các đoạn thẳng nối các điểm trong miền xác định của chúng, ta bắt đầu với các tập hợp chứa những điểm đó. Miền xác định của hàm mất mát, miền chấp nhận được của bài toán có ràng buộc và tập hợp tất cả các điểm cực tiểu đều là các tập hợp. May mắn là ta chỉ cần một bộ công cụ ngắn gọn: một định nghĩa, ba họ ví dụ chuẩn và một quy tắc để xây dựng tập lồi mới từ các tập lồi cũ.

<!--en:21ba3fb9-->
### Định nghĩa và ví dụ

<!--en:89f8bc2d-->
Về mặt hình học, một tập hợp là lồi nếu đoạn thẳng nối hai điểm bất kỳ của nó nằm hoàn toàn bên trong tập hợp đó. Một cách hình thức, tập hợp $C \subseteq \mathbb{R}^d$ gồm các điểm $d$ chiều được gọi là **lồi** nếu

<!--en:274230d2-->
Khi $\theta$ di chuyển từ $1$ về $0$, tổ hợp $\theta\mathbf{x} + (1-\theta)\mathbf{y}$ quét trọn đoạn thẳng từ $\mathbf{x}$ đến $\mathbf{y}$. :numref:`fig_mdl-opt-convex-vs-nonconvex-set` đối chiếu một tập lồi với hình lưỡi liềm không lồi và minh họa hai tập lồi xuất hiện thường xuyên nhất trong học sâu: đơn hình xác suất và nửa không gian.

<!--en:eb0bdfd1-->
![Tập lồi và tập không lồi. Trái: tập lồi, nơi đoạn thẳng nối hai điểm bất kỳ luôn nằm bên trong. Giữa: hình lưỡi liềm không lồi, nơi một dây cung nối hai điểm của nó đi ra ngoài tập hợp. Phải: đơn hình xác suất $\{\mathbf{p}\succeq0,\ \mathbf{1}^\top\mathbf{p}=1\}$ và nửa không gian $\{\mathbf{x}:\mathbf{a}^\top\mathbf{x}\leq b\}$, cả hai đều lồi.](../img/mdl-opt-convex-vs-nonconvex-set.svg)

<!--en:f2f3f9c0-->
Để thấy định nghĩa này loại trừ điều gì, hãy xét hình vành khuyên $\{\mathbf{x} : 1 \le \|\mathbf{x}\| \le 2\}$. Tập này chứa cả $(\tfrac32, 0)$ lẫn $(-\tfrac32, 0)$, nhưng trung điểm của chúng là gốc tọa độ lại nằm trong lỗ rỗng ở giữa. Chỉ một trung điểm bị thiếu cũng đủ vi phạm :eqref:`eq_mdl-opt-convex-set`.

<!--en:4fa3d563-->
Ba họ tập lồi bao quát hầu như mọi tập hợp ta gặp trong chương này. Thứ nhất, mọi siêu phẳng $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} = b\}$ và mọi nửa không gian $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \le b\}$ đều lồi vì $\mathbf{a}^\top\mathbf{x}$ là hàm tuyến tính: trung bình có trọng số của hai số bằng $b$ (hoặc không vượt quá $b$) cũng bằng $b$ (hoặc không vượt quá $b$). Thứ hai, mọi hình cầu chuẩn $\{\mathbf{x} : \|\mathbf{x}\| \le r\}$ đều lồi nhờ bất đẳng thức tam giác và tính thuần nhất, $\|\theta\mathbf{x} + (1-\theta)\mathbf{y}\| \le \theta\|\mathbf{x}\| + (1-\theta)\|\mathbf{y}\| \le r$. Chỉ một kiểm tra này đã bao hàm cả các hình cầu $\ell_2$ của suy giảm trọng số và gọt gradient lẫn các hình cầu $\ell_1$ của điều chuẩn tạo tính thưa. Thứ ba là đơn hình xác suất $\Delta = \{\mathbf{p} \in \mathbb{R}^d : \mathbf{p} \succeq 0,\ \mathbf{1}^\top\mathbf{p} = 1\}$, trong đó $\mathbf{p} \succeq 0$ nghĩa là mọi phần tử đều không âm. Trọng số chú ý, xác suất lớp và trọng số trộn đều nằm trên $\Delta$, và tính lồi của nó suy ra ngay lập tức từ quy tắc tiếp theo.

<!--en:3df53121-->
### Xây dựng tập lồi mới từ tập lồi cũ

<!--en:e068cc9e-->
Giao của một họ bất kỳ các tập lồi, hữu hạn hay vô hạn, luôn là tập lồi. Nếu hai điểm nằm trong phần giao thì chúng nằm trong mọi tập hợp thuộc họ đó, nên đoạn thẳng nối chúng nằm trong mọi tập hợp và do đó nằm trong phần giao. Về trực giác, một tập lồi không có vết lõm, và việc gọt một tập không lõm bằng một tập không lõm khác không thể tạo ra vết lõm. Ngược lại, phép hợp không có đảm bảo như vậy: $[0,1] \cup [2,3]$ là hợp của hai đoạn lồi, nhưng đoạn thẳng nối từ $1$ đến $2$ lại đi ra ngoài tập hợp.

<!--en:f6a475ab-->
Chỉ riêng quy tắc lấy giao này đã chứng nhận cùng lúc hai tập hợp trung tâm. Đơn hình xác suất là giao của một siêu phẳng ($\mathbf{1}^\top\mathbf{p} = 1$) với $d$ nửa không gian ($-p_i \le 0$), nên nó là tập lồi. Tương tự, tập hợp các ma trận đối xứng nửa xác định dương (PSD) là tập lồi vì nó là giao của vô hạn nửa không gian: với mỗi vector cố định $\mathbf{z}$, ràng buộc $\mathbf{z}^\top \mathbf{A} \mathbf{z} \ge 0$ là một bất đẳng thức tuyến tính đơn lẻ theo các phần tử của $\mathbf{A}$.

<!--en:44646dcb-->
Ta cũng có thể xây dựng tập lồi từ trong ra ngoài. **Bao lồi** của một tập $S$ là tập hợp tất cả các trung bình có trọng số $\sum_i \theta_i \mathbf{x}_i$ của các điểm $\mathbf{x}_i \in S$ với $\theta_i \ge 0$ và $\sum_i \theta_i = 1$. Tập này lồi, và thực chất là tập lồi nhỏ nhất chứa $S$ (Bài tập :exref:`ex_mdl-convexity-prove-jensen-s-finite`). Nhìn theo cách này, đơn hình xác suất đơn giản là bao lồi của các vector cơ sở chuẩn $\mathbf{e}_1, \ldots, \mathbf{e}_d$: mọi phân phối xác suất đều là trung bình có trọng số của các trạng thái chắc chắn.

<!--en:533dffd2-->
## Hàm lồi

<!--en:f9e4bff9-->
Cũng như một tập lồi không có vết lõm, một hàm lồi là hàm có đồ thị uốn cong lên trên mà không bao giờ võng xuống tạo thành thung lũng thứ hai. Bây giờ ta xây dựng ba phép kiểm tra tương đương cho tính lồi, lần lượt đòi hỏi không, một và hai đạo hàm, tiếp nối bởi hai mở rộng quan trọng: tính lồi mạnh, quyết định tốc độ hội tụ của hạ gradient, và dưới gradient, dùng để xử lý các hàm mất mát có góc nhọn. Nếu chỉ nhớ một trong ba phép kiểm tra, hãy chọn phép kiểm tra thứ hai: cận dưới tiếp diện chính là động cơ đứng sau hầu hết mọi chứng minh trong mục này.

<!--en:8ef3421c-->
### Điều kiện dây cung

<!--en:e91f5187-->
Phép kiểm tra đầu tiên hoàn toàn không cần đạo hàm, nghĩa là nó áp dụng cho hàm trị tuyệt đối và mất mát bản lề cũng dễ dàng như cho các hàm mục tiêu trơn. Một hàm $f : C \to \mathbb{R}$ trên miền lồi $C$ được gọi là **lồi** nếu đồ thị của nó nằm trên hoặc bên dưới mọi dây cung nối hai điểm của đồ thị:

<!--en:9857a3e8-->
Ở đây vế trái tính giá trị của $f$ tại một điểm nằm trên đoạn thẳng nối $\mathbf{x}$ và $\mathbf{y}$, còn vế phải cho độ cao của dây cung thẳng nối $(\mathbf{x}, f(\mathbf{x}))$ với $(\mathbf{y}, f(\mathbf{y}))$ ngay phía trên điểm đó. Hãy kiểm tra một trường hợp cụ thể: với $f(x) = x^2$ tại $x = 0$, $y = 2$ và $\theta = \tfrac12$, đồ thị nằm ở $f(1) = 1$ trong khi dây cung nằm ở $\tfrac12 \cdot 0 + \tfrac12 \cdot 4 = 2$, và quả thực $1 \le 2$. Với $x$, $y$ và $\theta$ bất kỳ, khai triển các bình phương cho thấy độ chênh chiều cao giữa dây cung và đồ thị là

<!--en:6fdc76d6-->
Do đó $x^2$ là hàm lồi, với độ chênh tăng theo bậc hai của khoảng cách giữa hai điểm. Chẳng bao lâu nữa ta sẽ gặp lại đúng biểu thức này dưới vai trò phương sai trong bất đẳng thức Jensen.

<!--en:ba992571-->
Có hai khái niệm lân cận đáng được đặt tên ngay lúc này. Nếu bất đẳng thức :eqref:`eq_mdl-opt-chord` xảy ra ngặt mỗi khi $\mathbf{x} \neq \mathbf{y}$ và $\theta \in (0, 1)$, ta gọi $f$ là **lồi ngặt**; nếu $-f$ lồi, ta gọi $f$ là **lõm**. Lưu ý rằng hàm tuyến tính $f(x) = x$ vừa lồi (vừa lõm) nhưng không lồi ngặt, vì mọi dây cung đều nằm trùng ngay trên đồ thị của nó. Cũng hãy lưu ý lý do miền $C$ phải lồi: nếu thiếu điều kiện đó, điểm trung gian $\theta\mathbf{x} + (1-\theta)\mathbf{y}$ thậm chí có thể không thuộc miền nơi $f$ được xác định.

<!--en:6cff0c2c-->
Hàm lồi và tập lồi là hai mặt của cùng một đồng xu hình học. **Trên đồ thị** của $f$ là miền nằm trên và phía trên đồ thị của nó, $\{(\mathbf{x}, t) : t \ge f(\mathbf{x})\}$. Một hàm $f$ là lồi khi và chỉ khi trên đồ thị của nó là một tập lồi, bởi một dây cung nối hai điểm thuộc trên đồ thị luôn nằm phía trên đồ thị đúng khi :eqref:`eq_mdl-opt-chord` thỏa mãn. Tính lồi cũng truyền từ hàm sang tập hợp thông qua các **tập mức dưới** $\{\mathbf{x} \in C : f(\mathbf{x}) \le c\}$: nếu $f(\mathbf{x}) \le c$ và $f(\mathbf{y}) \le c$, bất đẳng thức dây cung lập tức cho $f(\theta\mathbf{x} + (1-\theta)\mathbf{y}) \le \theta c + (1-\theta) c = c$. Đây là lý do mọi ràng buộc bất đẳng thức $g(\mathbf{x}) \le 0$ với $g$ lồi đều tự động cắt ra một miền chấp nhận được lồi. Phần (a) của :numref:`fig_mdl-opt-epigraph-sublevel` minh họa cả hai tập hợp này cho một parabol.

<!--en:51ced664-->
![Trên đồ thị và tập mức dưới. (a) Trên đồ thị của hàm lồi $f(x) = \tfrac12 x^2 + \tfrac14$ (phần tô màu, kéo dài lên trên không bị chặn) là một tập lồi, nên dây cung nối hai điểm bất kỳ của nó luôn nằm bên trong nó. Cắt trên đồ thị tại độ cao $c$ rồi chiếu xuống trục $x$ cho ta tập mức dưới $\{f \le c\}$. (b) Mọi tập mức dưới của $f(x) = \sqrt{|x|}$ đều là một đoạn thẳng, nhưng trên đồ thị lại không lồi: trung điểm của dây cung nằm bên dưới đồ thị.](../img/mdl-opt-epigraph-sublevel.svg)

<!--en:cfa27d6b-->
Tuy nhiên cần cẩn thận: chiều ngược lại không đúng. Mọi tập mức dưới của $f(x) = \sqrt{|x|}$ đều là đoạn lồi $\{|x| \le c^2\}$, nhưng bản thân hàm $f$ lại không lồi. Tại $x = 0$, $y = 1$ và $\theta = \tfrac12$, đồ thị nằm ở $\sqrt{1/2} \approx 0.71$ trong khi dây cung nằm thấp hơn ở $0.5$ (phần (b) của :numref:`fig_mdl-opt-epigraph-sublevel`).

<!--en:2a5e20d5-->
### Cực tiểu cục bộ cũng là cực tiểu toàn cục

<!--en:11cd2ece-->
Đáng chú ý là chỉ riêng điều kiện dây cung đã đủ để trả lời câu hỏi ta đặt ra ở đầu mục. :numref:`fig_mdl-opt-local-equals-global` đối chiếu hai cảnh quan mất mát: một lòng chảo duy nhất trên hàm mục tiêu lồi so với hai lòng chảo cạnh tranh nhau trên hàm hố đôi.

<!--en:4d0516ac-->
![(a) Trên hàm mục tiêu lồi, hạ gradient với cỡ bước cố định nhỏ đi tới điểm cực tiểu toàn cục từ cả hai điểm khởi tạo. (b) Trên hàm hố đôi, cùng phép cập nhật đó xuất phát từ các điểm khác nhau lại đi tới các điểm cực tiểu khác nhau; hai lòng chảo gặp nhau tại điểm cực đại cục bộ.](../img/mdl-opt-local-equals-global.svg)

<!--en:14171149-->
**Mệnh đề (cực tiểu cục bộ là toàn cục).** *Nếu $f$ lồi trên tập lồi $C$ thì mọi điểm cực tiểu cục bộ của $f$ trên $C$ đều là điểm cực tiểu toàn cục.*

<!--en:14a5c097-->
**Chứng minh.** Giả sử $\mathbf{x}^\star$ là một điểm cực tiểu cục bộ và $\mathbf{y} \in C$ là một điểm bất kỳ khác. Với $\theta > 0$ đủ nhỏ, điểm $\mathbf{z}_\theta = (1-\theta)\mathbf{x}^\star + \theta\mathbf{y}$ nằm trên đoạn thẳng hướng về $\mathbf{y}$ sẽ rơi vào bên trong lân cận nơi $\mathbf{x}^\star$ đạt cực tiểu. Kết hợp tính cực tiểu cục bộ với bất đẳng thức dây cung cho ta

<!--en:b27b891b-->
Trừ $(1-\theta)f(\mathbf{x}^\star)$ ở cả hai vế rồi chia cho $\theta > 0$, ta thu được $f(\mathbf{x}^\star) \le f(\mathbf{y})$. $\blacksquare$

<!--en:6c1143fe-->
Bức tranh hình học cũng sắc nét không kém: nếu tồn tại bất kỳ điểm $\mathbf{y}$ nào tốt hơn ngặt ở đâu đó trong $C$, dây cung từ $\mathbf{x}^\star$ hướng tới $\mathbf{y}$ sẽ dốc xuống ngay lập tức, buộc đồ thị hạ xuống dưới $f(\mathbf{x}^\star)$ ở những vị trí gần $\mathbf{x}^\star$ tùy ý và mâu thuẫn với tính cực tiểu cục bộ.

<!--en:f62d9851-->
Bây giờ ta hãy chạy thí nghiệm ở đầu mục để xem mệnh đề này thể hiện bằng số như thế nào. Ta áp dụng cùng một vòng lặp hạ gradient (cỡ bước $0.05$, $600$ bước) cho cả mặt bát $(x - \tfrac12)^2$ lẫn hàm hố đôi $\phi$, xuất phát từ cùng $500$ điểm lấy mẫu đều trên $[-1.5, 1.5]$. Vì cỡ bước nhỏ, mỗi điểm lặp lăn xuống dốc mà không nhảy qua gò giữa, nên một lần chạy trên $\phi$ sẽ rơi vào hố nào nằm cùng phía với điểm khởi tạo so với cực đại cục bộ. Ta tính điểm cực đại cục bộ đó như một nghiệm của $\phi'(x) = 4x^3 - 4x + \tfrac12$ và kiểm tra xem tỷ lệ điểm khởi tạo nằm bên phải nó có khớp với tỷ lệ lần chạy kết thúc ở hố nông bên phải hay không.

<!--en:46aa4227-->
Trên mặt bát, cả $500$ lần chạy đều hội tụ về $x = 0.5$ trong phạm vi sai số làm tròn số học. Trên hàm hố đôi, các lần chạy tách rõ thành hai nhóm: một nhóm tại $x \approx -1.0575$ với $\phi \approx -0.515$, và nhóm kia tại $x \approx 0.9304$ với $\phi \approx 0.483$, tệ hơn gần trọn một đơn vị. Cực đại cục bộ ngăn cách hai lòng chảo nằm ở $x \approx 0.127$, nên tỷ lệ $(1.5 - 0.127)/3 \approx 0.458$ các điểm khởi tạo đều rơi về phía bên phải nó. Qua các lần lấy mẫu ngẫu nhiên, tỷ lệ quan sát được dao động quanh $46\%$ trong khoảng vài điểm phần trăm, khớp với dự đoán trong phạm vi nhiễu lấy mẫu của $500$ điểm khởi tạo.

<!--en:8ec25432-->
Cả hai thí nghiệm đều chạy cùng một bộ tối ưu hóa; chỉ có hàm mục tiêu thay đổi. Tính lồi loại bỏ lòng chảo thứ hai, dù bản thân nó chưa tự đảm bảo rằng hạ gradient sẽ đi tới điểm cực tiểu – điều đó vẫn cần tính trơn và cỡ bước an toàn như trong :numref:`subsec_mdl-gd-smoothness`.

<!--en:a849caf9-->
### Điều kiện bậc nhất

<!--en:65c97375-->
Điều kiện dây cung có ưu điểm là không cần đạo hàm, nhưng các chứng minh trong tối ưu hóa lại được xây dựng từ gradient. Khi $f$ khả vi, tính lồi mang một dạng bậc nhất tương đương: siêu phẳng tiếp diện tại bất kỳ điểm nào cũng là một *ước lượng dưới toàn cục* của hàm số,

<!--en:84f06534-->
Hãy kiểm tra điều này trên $f(x) = x^2$ tại $x = 1$: đường tiếp tuyến là $1 + 2(y - 1) = 2y - 1$, và khoảng cách theo phương thẳng đứng giữa đồ thị và tiếp tuyến là $y^2 - (2y - 1) = (y - 1)^2 \ge 0$ với mọi $y$. Hãy dừng lại một chút để thấy phát biểu :eqref:`eq_mdl-opt-first-order` mạnh đến mức nào: chỉ một gradient duy nhất, tính tại một điểm duy nhất $\mathbf{x}$, đã chặn dưới $f$ tại mọi điểm khác trong toàn bộ miền xác định. Hầu như mọi chứng minh trong phần còn lại của mục này đều dựa trên bất đẳng thức duy nhất đó. :numref:`fig_mdl-opt-chord-above-graph` đặt hai phép kiểm tra đầu tiên cạnh nhau: dây cung nằm phía trên đồ thị, còn tiếp tuyến nằm bên dưới đồ thị.

<!--en:992465aa-->
![Hai điều kiện tương đương. (a) Dây cung nối hai điểm của đồ thị nằm phía trên đồ thị: $f(\theta\mathbf{x}+(1-\theta)\mathbf{y})\le\theta f(\mathbf{x})+(1-\theta)f(\mathbf{y})$. (b) Tiếp diện tại điểm bất kỳ nằm bên dưới đồ thị: $f(\mathbf{y})\ge f(\mathbf{x})+\nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$.](../img/mdl-opt-chord-above-graph.svg)

<!--en:995af2b5-->
### Điều kiện bậc hai

<!--en:237024ae-->
Đối với các hàm mục tiêu trơn, cách nhanh nhất để kiểm chứng tính lồi thường là một phép kiểm tra ma trận. Khi $f$ khả vi hai lần trên một miền lồi **mở** $C$, $f$ là lồi khi và chỉ khi ma trận Hesse của nó nửa xác định dương ở mọi nơi:

<!--en:767c0037-->
Trong không gian một chiều, điều kiện này rút gọn về quy tắc giải tích quen thuộc $f''(x) \ge 0$: đường cong uốn lên trên. Trong không gian $d$ chiều, nó nói rằng mọi lát cắt một chiều đi qua $\mathbf{x}$ đều uốn lên trên, vì $\mathbf{v}^\top \nabla^2 f(\mathbf{x})\, \mathbf{v}$ chính là đạo hàm bậc hai của $f$ dọc theo đường thẳng theo hướng $\mathbf{v}$ (:numref:`sec_mdl-multivariable_calculus`).

<!--en:11f5ca83-->
Phép kiểm tra ma trận này giải quyết ngay ba ví dụ chủ lực. Thứ nhất, hàm bậc hai $\tfrac12\mathbf{x}^\top \mathbf{A} \mathbf{x} + \mathbf{b}^\top\mathbf{x}$ với $\mathbf{A}$ đối xứng có ma trận Hesse hằng $\mathbf{A}$, nên nó lồi khi và chỉ khi $\mathbf{A} \succeq 0$. Thứ hai, mất mát bình phương tối thiểu $\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ với ma trận thiết kế $\mathbf{X} \in \mathbb{R}^{n \times d}$ ($n$ mẫu, $d$ trọng số) có ma trận Hesse $\mathbf{X}^\top \mathbf{X}$; vì $\mathbf{v}^\top \mathbf{X}^\top\mathbf{X} \mathbf{v} = \|\mathbf{X}\mathbf{v}\|^2 \ge 0$ với mọi $\mathbf{v}$, bài toán bình phương tối thiểu luôn lồi (:numref:`subsec_mdl-psd`). Thứ ba, các hàm vô hướng $e^x$, $-\log x$ và $x \log x$ đều lồi trên miền xác định của chúng, vì các đạo hàm bậc hai $e^x$, $1/x^2$ và $1/x$ đều dương ở mọi nơi.

<!--en:16be4dec-->
Tại sao ta lại đòi hỏi miền $C$ phải mở? Trên một miền có số chiều thấp hơn, chỉ những hướng nằm bên trong $C$ mới có ý nghĩa: chẳng hạn, $x^2 - y^2$ là hàm lồi khi thu hẹp lên đường thẳng $y = 0$, mặc dù ma trận Hesse hai chiều đầy đủ của nó không xác định dấu.

<!--en:cd477d12-->
Bây giờ ta kiểm chứng rằng cả ba phép kiểm tra đều chỉ ra đúng cùng một lớp hàm. Chứng minh gồm bốn phần ngắn, trong đó phần thứ hai rất đáng nhớ: áp dụng cận dưới tiếp diện tại điểm *trung gian* của một dây cung làm các số hạng gradient triệt tiêu nhau, đúng thủ thuật ta sẽ dùng lại để chứng minh bất đẳng thức Jensen.

<!--en:986a4d51-->
**Mệnh đề (ba đặc trưng thống nhất với nhau).** *Giả sử $f$ khả vi trên miền lồi mở $C$. Khi đó điều kiện dây cung :eqref:`eq_mdl-opt-chord` và điều kiện bậc nhất :eqref:`eq_mdl-opt-first-order` là tương đương. Nếu $f$ khả vi hai lần thì cả hai đều tương đương với $\nabla^2 f(\mathbf{x}) \succeq 0$ trên $C$.*

<!--en:e4bcfe29-->
**Chứng minh.** *(Dây cung $\Rightarrow$ bậc nhất.)* Cố định $\mathbf{x}, \mathbf{y} \in C$ và $\theta \in (0, 1]$. Áp dụng bất đẳng thức dây cung tại điểm trung gian $\mathbf{x} + \theta(\mathbf{y} - \mathbf{x})$, trừ $f(\mathbf{x})$ ở cả hai vế rồi chia cho $\theta$:

<!--en:d53a5641-->
Cho $\theta \downarrow 0$, vế trái tiến tới đạo hàm theo hướng $\nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x})$, suy ra :eqref:`eq_mdl-opt-first-order`.

<!--en:e0c7e4fb-->
*(Bậc nhất $\Rightarrow$ dây cung.)* Đặt $\mathbf{z} = \theta\mathbf{x} + (1-\theta)\mathbf{y}$ và áp dụng cận dưới tiếp diện tại $\mathbf{z}$ hai lần, mỗi lần hướng tới một đầu mút:

<!--en:82d30ac3-->
Nhân bất đẳng thức thứ nhất với $\theta$, bất đẳng thức thứ hai với $1 - \theta$ rồi cộng lại. Các số hạng tuyến tính gộp thành $\nabla f(\mathbf{z})^\top(\theta\mathbf{x} + (1-\theta)\mathbf{y} - \mathbf{z}) = 0$, để lại :eqref:`eq_mdl-opt-chord`.

<!--en:477e3ca3-->
*(Bậc hai $\Rightarrow$ bậc nhất.)* Thu hẹp $f$ lên đoạn thẳng nối $\mathbf{x}$ và $\mathbf{y}$ bằng cách đặt $g(t) = f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))$. Đạo hàm bậc hai của hàm này là $g''(t) = (\mathbf{y} - \mathbf{x})^\top \nabla^2 f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))\,(\mathbf{y} - \mathbf{x}) \ge 0$. Theo định lý Taylor với phần dư Lagrange (:numref:`sec_mdl-single_variable_calculus`), $g(1) = g(0) + g'(0) + \tfrac12 g''(\tau)$ với một $\tau \in (0, 1)$ nào đó. Bỏ đi phần dư không âm ta thu được :eqref:`eq_mdl-opt-first-order`.

<!--en:9e1372f8-->
*(Bậc nhất $\Rightarrow$ bậc hai.)* Giả sử phản chứng rằng $\mathbf{v}^\top \nabla^2 f(\mathbf{x})\, \mathbf{v} < 0$ tại một điểm $\mathbf{x} \in C$ và một hướng $\mathbf{v}$ nào đó. Khai triển $f$ dọc theo $\mathbf{v}$ cho ta

<!--en:27160f2f-->
Với $t > 0$ đủ nhỏ, số hạng bậc hai âm lấn át phần dư $o(t^2)$, nên $f(\mathbf{x} + t\mathbf{v})$ tụt xuống thấp hơn ngặt so với giá trị tiếp diện $f(\mathbf{x}) + t \nabla f(\mathbf{x})^\top\mathbf{v}$, mâu thuẫn với :eqref:`eq_mdl-opt-first-order`. $\blacksquare$

<!--en:ef309e68-->
### Kiểm tra số cho ba điều kiện

<!--en:1d016cbd-->
Hãy đưa cả ba phép kiểm tra vào thử nghiệm số trên hai hàm mất mát: hàm mục tiêu bình phương tối thiểu $f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ với $n = 20$ mẫu ngẫu nhiên cùng $d = 2$ trọng số, và hàm hố đôi $\phi$ từ thí nghiệm mở đầu. Đối với bình phương tối thiểu, ta đã biết công thức chính xác cho các mức vi phạm: khai triển bình phương như đã làm với $x^2$ cho độ chênh dây cung (đồ thị trừ dây cung) bằng $-\tfrac12\theta(1-\theta)\|\mathbf{X}(\mathbf{u} - \mathbf{v})\|^2$ và độ chênh tiếp diện (tiếp diện trừ đồ thị) bằng $-\tfrac12\|\mathbf{X}(\mathbf{v} - \mathbf{u})\|^2$, cả hai đều không dương. Với mỗi hàm mất mát, đoạn mã dưới đây lấy mẫu $1{,}000$ dây cung và tiếp diện ngẫu nhiên trong $[-1.5, 1.5]^d$, báo cáo mức vi phạm lớn nhất của từng loại và kiểm tra trị riêng nhỏ nhất của ma trận Hesse trên các điểm lấy mẫu.

<!--en:8db38376-->
Đối với bình phương tối thiểu, không một dây cung lấy mẫu nào võng xuống dưới đồ thị, không một tiếp diện nào vượt lên trên đồ thị và các trị riêng của ma trận Hesse đều giữ giá trị dương, đúng như biến đổi đại số đã dự đoán. Hàm hố đôi thất bại ở cả ba phép kiểm tra: dây cung tệ nhất của nó cắt thấp hơn đồ thị gần một đơn vị giữa các điểm nằm ở hai thung lũng, các tiếp tuyến cắt xuyên qua đường cong và đạo hàm bậc hai tụt xuống gần $-4$ tại gò giữa, nơi $\phi''(0) = -4$. Tuy nhiên, hãy để ý sự bất đối xứng giữa các phép kiểm tra. Lấy mẫu ngẫu nhiên có thể *bác bỏ* tính lồi – chỉ một dây cung vi phạm đã là phản ví dụ hoàn chỉnh cho $\phi$ – nhưng không bao giờ có thể *chứng minh* tính lồi; đối với bình phương tối thiểu, nó chỉ đơn thuần là không tìm thấy vi phạm nào. Điều thực sự chứng minh tính lồi cho bình phương tối thiểu là phép kiểm tra ma trận Hesse, bởi $\mathbf{X}^\top \mathbf{X}$ là cùng một ma trận PSD tại mọi $\mathbf{w}$.

<!--en:f2f22fcf-->
### Tính lồi ngặt và tính lồi mạnh

<!--en:a6b7b66f-->
Tính lồi thông thường vẫn cho phép những đoạn phẳng tùy ý, và trên một đoạn phẳng thì hạ gradient có thể bò chậm đến mức tùy ý. Để đảm bảo hội tụ nhanh, ta cần độ cong luôn cách không một khoảng dương ở mọi nơi. Ba hàm số đơn giản minh họa hệ phân cấp này được thể hiện trong phần (a) của :numref:`fig_mdl-opt-convexity-hierarchy`. Đường thẳng $f(x) = x$ lồi nhưng không lồi ngặt vì các dây cung của nó nằm trùng ngay trên đồ thị. Hàm bậc bốn $x^4$ lồi ngặt – đạo hàm bậc hai $12x^2$ chỉ triệt tiêu tại $0$ nên hệ số góc tăng ngặt ở mọi nơi – thế nhưng $f''(0) = 0$ khiến nó hoàn toàn bẹt tại điểm cực tiểu. Ngược lại, hàm bậc hai $x^2$ có độ cong hằng $f''(x) = 2$ tại mọi điểm.

<!--en:ffcfe37f-->
Tính lồi mạnh biến nhận xét này thành một cận định lượng. Với $\mu > 0$, một hàm $f$ được gọi là **$\mu$-lồi mạnh** nếu trừ đi một hàm bậc hai có độ cong $\mu$ vẫn để lại một hàm lồi, tức là nếu $h(\mathbf{x}) = f(\mathbf{x}) - \tfrac{\mu}{2}\|\mathbf{x}\|^2$ là hàm lồi. Khi $f$ khả vi, áp dụng điều kiện bậc nhất cho $h$ (có gradient là $\nabla f(\mathbf{x}) - \mu\mathbf{x}$) và dùng đồng nhất thức $\|\mathbf{y}\|^2 - \|\mathbf{x}\|^2 - 2\mathbf{x}^\top(\mathbf{y} - \mathbf{x}) = \|\mathbf{y} - \mathbf{x}\|^2$ cho ta bất đẳng thức tương đương

<!--en:a585a5b1-->
Về mặt hình học, đồ thị của $f$ không chỉ nằm phía trên đường tiếp tuyến tại $\mathbf{x}$, mà còn phải nằm phía trên một parabol có độ cong $\mu$ tiếp xúc với nó tại đó. Áp dụng điều kiện bậc hai cho $h$ cho ta phép kiểm tra ma trận: một hàm $f$ khả vi hai lần là $\mu$-lồi mạnh khi và chỉ khi $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ ở mọi nơi, trong đó $\mathbf{I}$ là ma trận đơn vị. Như vậy $x^2$ là $2$-lồi mạnh, trong khi $x^4$ không lồi mạnh trên bất kỳ lân cận nào của $0$ vì $f''(0) = 0 < \mu$ với mọi $\mu > 0$. Cũng hãy lưu ý một lợi ích thực tiễn: cộng thêm lượng phạt ridge $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ vào bất kỳ hàm mất mát lồi nào cũng lập tức biến tổng thu được thành hàm $\lambda$-lồi mạnh, vì trừ đi $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ sẽ khôi phục lại hàm mất mát lồi ban đầu. Suy giảm trọng số không chỉ co nhỏ tham số mà còn đảm bảo tính lồi mạnh.

<!--en:93c9238c-->
![(a) Lồi, lồi ngặt, lồi mạnh: $x$ có dây cung trùng với đồ thị, $x^4$ bẹt tại gốc tọa độ, $x^2$ cong ở mọi nơi. (b) Một hàm $\mu$-lồi mạnh và $L$-trơn, ở đây là $f(x)=\tfrac12x^2+3\log\cosh x$, nằm kẹp giữa hai parabol tiếp xúc tại $x_0=1$ với độ cong $\mu=1$ và $L=4$; tỷ số giữa chúng là $\kappa$.](../img/mdl-opt-convexity-hierarchy.svg)

<!--en:d5ffa2c7-->
Tính lồi mạnh là đối trọng tự nhiên của tính trơn. Hãy nhớ lại từ :numref:`subsec_mdl-gd-smoothness` rằng $f$ là **$L$-trơn** khi gradient của nó liên tục $L$-Lipschitz, $\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\| \le L\|\mathbf{x} - \mathbf{y}\|$; đối với hàm lồi khả vi hai lần, điều này có nghĩa là $\nabla^2 f \preceq L\mathbf{I}$. Tính trơn đặt một trần bậc hai phía trên đồ thị, $f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$, trong khi tính lồi mạnh đặt một sàn bậc hai :eqref:`eq_mdl-opt-strong-convexity` bên dưới nó. Kết hợp lại, hai tính chất này kẹp $f$ giữa hai parabol tiếp xúc có độ cong $\mu$ và $L$, như minh họa trong phần (b) của :numref:`fig_mdl-opt-convexity-hierarchy` cho $f(x) = \tfrac12 x^2 + 3\log\cosh x$, hàm có đạo hàm bậc hai $f''(x) = 1 + 3/\cosh^2 x$ biến thiên giữa $\mu = 1$ và $L = 4$.

<!--en:fed5d6cb-->
Tỷ số $\kappa = L/\mu$ là **số điều kiện**, tổng quát hóa tỷ số trị riêng mà ta đã gặp đối với hàm bậc hai trong :numref:`subsec_mdl-quadratic-model`. Trên hàm bậc hai xuyên suốt $\tfrac12(x_1^2 + 1000\,x_2^2)$, hai độ cong cực trị là $\mu = 1$ và $L = 1000$, cho $\kappa = 10^3$.

<!--en:c8455b4b-->
### Dưới gradient

<!--en:69d13674-->
Những hàm mất mát quan trọng như chuẩn $\ell_1$ là $\|\mathbf{x}\|_1$ và mất mát bản lề $\max(0, 1 - z)$ có các góc nhọn, nơi gradient không tồn tại nên :eqref:`eq_mdl-opt-first-order` không thể viết trực tiếp như trên. Thay vì từ bỏ cận dưới tiếp diện, ta giữ lại *vai trò* mà gradient đảm nhiệm – tạo ra một ước lượng dưới tuyến tính toàn cục – rồi biến chính vai trò đó thành định nghĩa. Một vector $\mathbf{g}$ được gọi là **dưới gradient** của $f$ tại $\mathbf{x}$ nếu

<!--en:46e4a657-->
Tập hợp tất cả các dưới gradient tại $\mathbf{x}$ được gọi là **dưới vi phân**, ký hiệu $\partial f(\mathbf{x})$. Tại mọi nơi hàm lồi $f$ khả vi, dưới vi phân thu gọn về một vector duy nhất, $\{\nabla f(\mathbf{x})\}$. Tuy nhiên, tại một góc nhọn, nó xòe ra thành cả một tập các hệ số góc nâng đỡ (:numref:`fig_mdl-opt-subgradient-fan`). Với $f(x) = |x|$ tại $x = 0$, mọi hệ số góc $g \in [-1, 1]$ đều thỏa mãn $|y| \ge g y$ với mọi $y$, nên $\partial f(0) = [-1, 1]$; tương tự, đối với mất mát bản lề $\max(0, 1 - z)$ tại điểm gãy $z = 1$, ta có $\partial f(1) = [-1, 0]$.

<!--en:1c09a385-->
![Tại điểm gãy của $f(x) = |x|$, gradient không tồn tại nhưng dưới vi phân là một tập hợp: mọi hệ số góc $g \in \left(-1, 1\right)$ đều xác định một đường thẳng nâng đỡ nằm bên dưới hình chữ V, còn hai hệ số góc biên $\pm 1$ nằm dọc theo chính hai nhánh, do đó $\partial f(0)$ là toàn bộ đoạn từ $-1$ đến $1$. Phần tử có hệ số góc bằng không (màu cam) là chứng chỉ tối ưu $0 \in \partial f(0)$: điểm góc được chứng nhận là cực tiểu mà không cần tính khả vi.](../img/mdl-opt-subgradient-fan.svg)

<!--en:656c7b8d-->
Điều này lập tức cho ta một phép kiểm tra tối ưu không cần đạo hàm: $\mathbf{x}^\star$ cực tiểu hóa $f$ khi và chỉ khi $\mathbf{0} \in \partial f(\mathbf{x}^\star)$. Chứng minh chỉ là một dòng hiển nhiên: thay $\mathbf{g} = \mathbf{0}$ vào :eqref:`eq_mdl-opt-subgradient` cho ta $f(\mathbf{y}) \ge f(\mathbf{x}^\star)$ với mọi $\mathbf{y}$, đúng nguyên văn định nghĩa điểm cực tiểu toàn cục.

<!--en:e58b5bd5-->
Liệu một hàm lồi có luôn có dưới gradient hay không? Tại mọi điểm trong của miền xác định, câu trả lời là có – một sự kiện mà ta sẽ dùng để chứng minh bất đẳng thức Jensen. Trong không gian một chiều, lý do rất sơ cấp. Với ba điểm bất kỳ $a < b < c$ trong một khoảng mở nơi $f$ lồi, biến đổi lại bất đẳng thức dây cung tại $b$ cho ta

<!--en:c948b032-->
nghĩa là hệ số góc dây cung không giảm từ trái sang phải. Hệ quả là tỷ sai phân $q(x) = (f(x) - f(x_0))/(x - x_0)$ tại bất kỳ điểm trong $x_0$ nào cũng không giảm theo $x$, nên hai giới hạn một phía của nó – đạo hàm trái và đạo hàm phải $f'_-(x_0) \le f'_+(x_0)$ – đều tồn tại và hữu hạn. Mọi hệ số góc $g \in [f'_-(x_0), f'_+(x_0)]$ đều là dưới gradient: với $y > x_0$ ta có $q(y) \ge f'_+(x_0) \ge g$, viết lại thành $f(y) \ge f(x_0) + g(y - x_0)$, còn trường hợp $y < x_0$ hoàn toàn đối xứng.

<!--en:4db7a88a-->
Đảm bảo tương tự mở rộng sang không gian $d$ chiều: tại mọi điểm trong của miền xác định, hàm lồi có ít nhất một dưới gradient, nên luôn có một siêu phẳng nâng đỡ nằm bên dưới đồ thị của nó (:citet:`Rockafellar.1970`; :citet:`Boyd.Vandenberghe.2004`, mục 2.5). Ta sẽ sử dụng kết quả này mà không chứng minh. Tuy vậy, cần nhớ rằng xét như một hướng tìm kiếm thì dưới gradient yếu hơn nhiều so với gradient thực sự: bước theo hướng $-\mathbf{g}$ không nhất thiết làm giảm $f$ (tại điểm cực tiểu $x = 0$ của $|x|$, dưới gradient hợp lệ $g = \tfrac12$ đưa điểm lặp tới $-\eta/2$, làm tăng hàm mất mát). Vì lý do đó, phương pháp dưới gradient đòi hỏi cỡ bước giảm dần và hội tụ chậm, với sai số chỉ giảm theo cỡ $1/\sqrt{k}$.

<!--en:06502333-->
## Hệ quả của tính lồi

<!--en:e1c57cd9-->
Phần còn lại của cuốn sách khai thác ba hệ quả lớn của tính lồi, và cả ba đều bắt nguồn từ cùng một cội nguồn hình học: một đường thẳng hay siêu phẳng nâng đỡ chặn dưới hàm số ở mọi nơi. Khi lấy trung bình theo một biến ngẫu nhiên, cận dưới đó cho ra bất đẳng thức Jensen. Khi xét tại một điểm dừng, nó chứng nhận tính tối ưu toàn cục, làm sắc bén thêm kết quả mà :numref:`subsec_mdl-local-global` đã suy ra chỉ từ điều kiện dây cung. Khi lấy tổng dọc theo các bước của hạ gradient, nó biến tiến triển cục bộ thành tốc độ hội tụ toàn cục. Bất đẳng thức Jensen đứng độc lập, nên nếu bạn đọc thuần túy vì mục tiêu tối ưu hóa thì có thể chuyển thẳng sang tiểu mục tiếp theo.

<!--en:89da2f99-->
### Bất đẳng thức Jensen

<!--en:7cef0fc3-->
Mất mát kỳ vọng, hợp lý log trung bình và phân kỳ KL đều đối diện với cùng một câu hỏi cơ bản: giá trị của hàm tại trung bình so với trung bình các giá trị của hàm thì bên nào lớn hơn? Ví dụ hai điểm đơn giản nhất cho thấy chiều của bất đẳng thức. Giả sử $Z$ nhận hai giá trị $0$ và $2$ với xác suất mỗi giá trị là $\tfrac12$, và xét $f(x) = x^2$. Tính $f$ tại kỳ vọng cho ta $f(\mathbb{E}[Z]) = f(1) = 1$, trong khi lấy trung bình của $f$ trên các kết quả cho ta $\mathbb{E}[f(Z)] = \tfrac12 \cdot 0 + \tfrac12 \cdot 4 = 2$. Độ chênh bằng $1$ chính là phương sai của $Z$; thực vậy, với $f(x) = x^2$, hiệu $\mathbb{E}[Z^2] - (\mathbb{E}[Z])^2$ luôn là phương sai. Hãy nhìn lại phần (a) của :numref:`fig_mdl-opt-chord-above-graph`: bất đẳng thức dây cung thực hiện đúng phép so sánh này cho phân phối hai điểm với trọng số $\theta$ và $1 - \theta$, còn độ chênh $\theta(1-\theta)(x - y)^2$ mà ta đã tính trước đó cho $x^2$ chính là phương sai của phân phối ấy.

<!--en:865080bc-->
Không có điểm nào trong lập luận này bị giới hạn ở hai điểm. Áp dụng :eqref:`eq_mdl-opt-chord` bằng quy nạp (Bài tập :exref:`ex_mdl-convexity-prove-jensen-s-finite`) cho ta dạng hữu hạn

<!--en:1c0a0085-->
Vì các trọng số không âm có tổng bằng một xác định một phân phối xác suất rời rạc trên các điểm $\mathbf{x}_i$, phép tổng quát hóa tự nhiên là thay trung bình hữu hạn bằng một kỳ vọng tùy ý.

<!--en:ec16afbb-->
**Mệnh đề (bất đẳng thức Jensen).** *Giả sử $f$ lồi trên tập lồi $C \subseteq \mathbb{R}^d$, và giả sử $\mathbf{Z}$ là vector ngẫu nhiên nhận giá trị trong $C$, thỏa mãn $\mathbb{E}\|\mathbf{Z}\| < \infty$ và có kỳ vọng $\mathbf{m} = \mathbb{E}[\mathbf{Z}]$ nằm ở phần trong của $C$. Khi đó*

<!--en:3485b54c-->
*Nếu $f$ lồi ngặt thì dấu bằng xảy ra khi và chỉ khi $\mathbf{Z} = \mathbf{m}$ với xác suất bằng một.*

<!--en:4cb30ec0-->
**Chứng minh.** Vì $\mathbf{m}$ nằm ở phần trong của $C$, hàm $f$ có ít nhất một dưới gradient $\mathbf{g} \in \partial f(\mathbf{m})$. Siêu phẳng nâng đỡ tại $\mathbf{m}$ chặn dưới $f$ đồng thời cho mọi kết quả có thể: theo :eqref:`eq_mdl-opt-subgradient`,

<!--en:7ff0f251-->
Bây giờ lấy kỳ vọng cả hai vế. Vì $\mathbb{E}[\mathbf{Z} - \mathbf{m}] = \mathbf{0}$, số hạng tuyến tính triệt tiêu, để lại $\mathbb{E}[f(\mathbf{Z})] \ge f(\mathbf{m})$. Khi $f$ lồi ngặt, siêu phẳng nâng đỡ này *chỉ* chạm đồ thị tại $\mathbf{m}$: nếu nó còn chạm tại một điểm $\mathbf{x} \neq \mathbf{m}$ nào khác, tính lồi ngặt sẽ buộc $f\bigl(\tfrac{\mathbf{x} + \mathbf{m}}{2}\bigr) < \tfrac12 f(\mathbf{x}) + \tfrac12 f(\mathbf{m})$, đặt đồ thị nằm thấp hơn ngặt so với siêu phẳng nâng đỡ tại trung điểm, dẫn tới mâu thuẫn. Do đó bất đẳng thức từng điểm là ngặt mỗi khi $\mathbf{Z} \neq \mathbf{m}$, nên dấu bằng ở kỳ vọng buộc $\mathbf{Z} = \mathbf{m}$ với xác suất bằng một. $\blacksquare$

<!--en:8ec1afc7-->
Một hệ quả thuận lợi kèm theo là cùng cận dưới từng điểm đó cho thấy $f(\mathbf{Z})$ bị chặn dưới bởi một biến ngẫu nhiên khả tích, nên $\mathbb{E}[f(\mathbf{Z})]$ luôn xác định tốt (có thể bằng $+\infty$, khi đó bất đẳng thức hiển nhiên đúng). Nói một cách dễ hiểu, việc trải rộng một biến ngẫu nhiên ra trong khi giữ nguyên kỳ vọng của nó chỉ có thể làm tăng giá trị kỳ vọng của một hàm lồi. Đối với hàm lõm $f$, bất đẳng thức đổi chiều: $\mathbb{E}[f(\mathbf{Z})] \le f(\mathbb{E}[\mathbf{Z}])$.

<!--en:12ebdb6d-->
Trong học máy, ứng dụng thường gặp nhất của bất đẳng thức Jensen là chứng minh phân kỳ KL không bao giờ âm; :numref:`sec_mdl-information_theory` gặp lại kết quả này dưới tên bất đẳng thức Gibbs.

<!--en:9f86bada-->
**Hệ quả (tính không âm của phân kỳ KL).** *Với hai phân phối xác suất $p$ và $q$ trên cùng một bảng chữ cái hữu hạn, thỏa mãn $q(x) > 0$ tại mọi nơi có $p(x) > 0$,*

<!--en:3dbf6202-->
*dấu bằng xảy ra khi và chỉ khi $p = q$.*

<!--en:5e9dad9b-->
**Chứng minh.** Lấy mẫu $Z \sim p$ rồi áp dụng bất đẳng thức Jensen cho hàm lồi ngặt $-\log$ và biến ngẫu nhiên dương $R = q(Z)/p(Z)$:

<!--en:3c3d5ca9-->
trong đó bước cuối sử dụng $\sum_{x : p(x) > 0} q(x) \le 1$. Theo điều kiện xảy ra đẳng thức của bất đẳng thức Jensen, dấu bằng xảy ra khi và chỉ khi $R$ là hằng số với xác suất bằng một và $q$ không đặt khối lượng xác suất nào bên ngoài giá của $p$, nghĩa là $q = c\,p$ với $c = 1$. $\blacksquare$

<!--en:b001c2ef-->
Áp dụng cùng ý tưởng đó cho hàm lõm $\log$ thu được **bất đẳng thức trung bình cộng – trung bình nhân** kinh điển: với mọi số dương $x_1, \ldots, x_N$, tính lõm cho $\log\bigl(\tfrac1N \sum_i x_i\bigr) \ge \tfrac1N \sum_i \log x_i$, và lấy hàm mũ hai vế dẫn đến

<!--en:7a07b059-->
với dấu bằng xảy ra khi và chỉ khi tất cả các $x_i$ bằng nhau, vì $\log$ lõm ngặt. Tương tự, cận dưới bằng chứng (ELBO) trong :numref:`sec_mdl-latent-em-elbo`, vốn chặn dưới logarit của một kỳ vọng, cũng là một ứng dụng trực tiếp khác của bất đẳng thức Jensen cho hàm $\log$.

<!--en:5f110595-->
Hãy kiểm tra bằng số cả độ chênh Jensen lẫn trường hợp đẳng thức của phân kỳ KL. Thứ nhất, với $Z \sim \mathcal{N}(0, 1)$ và $f(x) = e^x$, ta có thể tính dạng đóng cả hai vế – $\mathbb{E}[e^Z] = \sqrt{e} \approx 1.649$ so với $e^{\mathbb{E}[Z]} = 1$ – rồi xem ước lượng Monte Carlo khớp với chúng sát đến đâu. Thứ hai, khi ta pha $q$ vào $p$ theo $(1 - \varepsilon)p + \varepsilon q$, phân kỳ KL triệt tiêu nhanh tới mức nào: tuyến tính theo $\varepsilon$, hay nhanh hơn?

<!--en:1ca47878-->
Các trung bình Monte Carlo rơi ngay quanh $1.65$ so với $1.00$; lấy thêm mẫu làm giảm nhiễu ước lượng, nhưng độ chênh cấu trúc Jensen vẫn giữ nguyên. Trong thí nghiệm KL, phân kỳ triệt tiêu nhanh hơn $\varepsilon$ rất nhiều: mỗi lần giảm $\varepsilon$ đi mười lần lại cắt giảm phân kỳ trung vị đi xấp xỉ một trăm lần. Khai triển logarit giải thích lý do: $D_{\textrm{KL}}(p \,\|\, (1-\varepsilon)p + \varepsilon q) \approx \tfrac{\varepsilon^2}{2}\sum_x (q(x) - p(x))^2/p(x)$ một khi $\varepsilon\,q(x)/p(x)$ đủ nhỏ với mọi $x$. (Những cặp mà $p$ gán xác suất rất nhỏ cho một ký hiệu nào đó sẽ bước vào chế độ bậc hai này muộn nhất, đó là lý do ta báo cáo trung vị thay vì giá trị lớn nhất.) Trạng thái đẳng thức được tiệm cận theo bậc hai và chỉ đạt tới ở giới hạn $q \to p$.

<!--en:5a805be6-->
### Cực tiểu cục bộ và cực tiểu toàn cục

<!--en:ef4ab970-->
Ta đã chứng minh rằng mọi cực tiểu cục bộ của hàm lồi đều là cực tiểu toàn cục (:numref:`subsec_mdl-local-global`). Ba tính chất đi kèm suy ra nhẹ nhàng không kém, mỗi tính chất chỉ trong một dòng. Thứ nhất, tập hợp tất cả các điểm cực tiểu toàn cục là một tập lồi: nếu cả $\mathbf{x}$ và $\mathbf{y}$ đều đạt giá trị nhỏ nhất $f^\star$, bất đẳng thức dây cung buộc mọi điểm nằm giữa chúng có giá trị bằng hoặc nhỏ hơn $f^\star$. Thứ hai, đối với hàm lồi khả vi $f$ trên một tập mở, $\nabla f(\mathbf{x}) = \mathbf{0}$ lập tức kéo theo $f(\mathbf{x}) = f^\star$, vì điều kiện bậc nhất với gradient bằng không viết thành $f(\mathbf{y}) \ge f(\mathbf{x})$ với mọi $\mathbf{y}$. Thứ ba, gradient nhỏ đảm bảo độ lệch dưới tối ưu nhỏ: áp dụng điều kiện bậc nhất hướng về điểm cực tiểu $\mathbf{x}^\star$ cho ta $f(\mathbf{x}) - f^\star \le \nabla f(\mathbf{x})^\top(\mathbf{x} - \mathbf{x}^\star) \le \|\nabla f(\mathbf{x})\|\,\|\mathbf{x} - \mathbf{x}^\star\|$. Như vậy, kết quả về tính dừng ở :numref:`subsec_mdl-gd-smoothness` – rằng hạ gradient với $\eta = 1/L$ đưa chuẩn gradient nhỏ nhất về không – được nâng cấp đối với hàm mục tiêu lồi thành đảm bảo trực tiếp trên chính *giá trị mất mát*, miễn là các điểm lặp luôn nằm trong khoảng cách bị chặn quanh $\mathbf{x}^\star$. Trong :numref:`subsec_mdl-convergence-rates`, ta sẽ chứng minh chúng thực sự thỏa mãn điều đó và xác định tốc độ hội tụ chính xác.

<!--en:d8e6b35a-->
Hãy lưu ý hai điều mà tính lồi thông thường *không* đảm bảo: điểm cực tiểu không nhất thiết duy nhất (một hàm lồi có thể phẳng dọc theo cả một đoạn thẳng), và thậm chí không nhất thiết tồn tại ($e^x$ tiến về $0$ khi $x \to -\infty$ nhưng không bao giờ đạt tới giá trị đó). Tính lồi ngặt loại bỏ khả năng có nhiều điểm cực tiểu, còn tính lồi mạnh đảm bảo cả sự tồn tại lẫn tính duy nhất.

<!--en:f07bf119-->
**Mệnh đề (tính duy nhất).** *Một hàm lồi ngặt $f$ có nhiều nhất một điểm cực tiểu. Một hàm liên tục $\mu$-lồi mạnh $f$ trên tập lồi đóng khác rỗng $C$ có phần trong khác rỗng có đúng một điểm cực tiểu.*

<!--en:10ba11d5-->
**Chứng minh.** Giả sử $\mathbf{x} \neq \mathbf{y}$ đều là điểm cực tiểu toàn cục cùng có giá trị $f^\star$. Theo bất đẳng thức dây cung ngặt tại $\theta = \tfrac12$, trung điểm của chúng sẽ thỏa mãn $f\bigl(\tfrac{\mathbf{x} + \mathbf{y}}{2}\bigr) < f^\star$, mâu thuẫn. Vì tính lồi mạnh kéo theo tính lồi ngặt, ta chỉ còn phải chứng minh sự tồn tại. Ta chứng minh cho hàm khả vi $f$ trên $C = \mathbb{R}^d$, bao quát các hàm mất mát không ràng buộc trong cuốn sách này; trường hợp tổng quát thực hiện theo đúng các bước tương tự bằng cách dùng một dưới gradient của $f - \tfrac{\mu}{2}\|\cdot\|^2$ tại một điểm trong của $C$. Cố định một điểm xuất phát $\mathbf{x}_0$ bất kỳ. Trong :eqref:`eq_mdl-opt-strong-convexity`, số hạng tuyến tính lớn hơn hoặc bằng $-\|\nabla f(\mathbf{x}_0)\|\,\|\mathbf{y} - \mathbf{x}_0\|$, nên $f(\mathbf{y}) > f(\mathbf{x}_0)$ mỗi khi $\|\mathbf{y} - \mathbf{x}_0\| > 2\|\nabla f(\mathbf{x}_0)\|/\mu$. Do đó tập mức dưới $\{\mathbf{y} : f(\mathbf{y}) \le f(\mathbf{x}_0)\}$ bị chặn, và tính liên tục của $f$ đảm bảo tập này đóng. Mọi hàm liên tục trên một tập đóng và bị chặn khác rỗng đều đạt giá trị nhỏ nhất, và cực tiểu trên tập mức dưới này tự động là cực tiểu toàn cục trên $\mathbb{R}^d$. $\blacksquare$

<!--en:53e948e4-->
Các giả thiết kỹ thuật trên $C$ và tính liên tục chỉ nhằm loại trừ những hàm bệnh lý nhảy vọt lên tại biên của miền xác định, vốn không bao giờ xuất hiện ở các hàm mất mát trong cuốn sách này. Ngược lại, hiện tượng thiếu điểm cực tiểu của $e^x$ lại xuất hiện ngay trong học máy thực tế: Bài tập :exref:`ex_mdl-convexity-minimizer-existence` truy nguyên nó trực tiếp tới hồi quy logistic trên dữ liệu tách được tuyến tính.

<!--en:268ca032-->
### Tốc độ hội tụ

<!--en:ff0caaf1-->
Tính lồi cho ta biết hạ gradient dừng *ở đâu*, nhưng không cho biết nó đi tới đó *nhanh cỡ nào* – và về mặt tốc độ, tính lồi thông thường hứa hẹn ít một cách đáng ngạc nhiên. Hãy so sánh $f(x) = x^2$ và $f(x) = x^4$: cả hai đều lồi ngặt với điểm cực tiểu duy nhất là $0$, nhưng chỉ có $x^2$ là lồi mạnh. Ta hãy chạy cùng một vòng lặp hạ gradient ($\eta = \tfrac18$, khởi tạo từ $x_0 = 1$) trên cả hai hàm trong $10^4$ bước và quan sát sự khác biệt trong hành vi của chúng.

<!--en:b0ddb527-->
Sự tương phản rất rõ rệt. Trên $x^2$, mỗi bước nhân điểm lặp với một hệ số hằng $1 - 2\eta = 0.75$, đưa nó xuống dưới $10^{-6}$ chỉ sau $49$ bước; hàm mất mát rơi khỏi đáy biểu đồ gần như ngay lập tức. Ngược lại, trên $x^4$, mỗi bước nhân $x_k$ với $1 - 4\eta x_k^2$, một hệ số co tiến ngày càng sát tới $1$ khi điểm lặp lại gần thung lũng bẹt tại $0$. Các tích $x_k\sqrt{k}$ in ra ổn định quanh $1$, cho thấy $x_k$ chỉ suy giảm cỡ $1/\sqrt{k}$ và vẫn còn ở mức $0.01$ sau $10{,}000$ bước. Do đó, trên đồ thị log–log, độ lệch mất mát $x_k^4$ vạch ra một đường thẳng có hệ số góc $-2$. Tính lồi ngặt loại bỏ khả năng có nhiều điểm cực tiểu, nhưng không thể đảm bảo hội tụ nhanh; tốc độ cấp số nhân đòi hỏi $\mu > 0$.

<!--en:ccc25186-->
Hai mệnh đề tiếp theo biến sự tương phản này thành quy luật hoàn toàn tổng quát: mọi hàm lồi mạnh trơn đều hội tụ theo cấp số nhân giống $x^2$, trong khi nếu thiếu $\mu > 0$ thì ta chỉ có thể đảm bảo tốc độ suy giảm $O(1/k)$. Cả hai chứng minh đều bắt đầu bằng **bổ đề giảm** từ :numref:`subsec_mdl-gd-smoothness`: với hàm $L$-trơn $f$ và bước cập nhật gradient $\mathbf{x}_{k+1} = \mathbf{x}_k - \tfrac1L\nabla f(\mathbf{x}_k)$,

<!--en:cd59d500-->
Mỗi bước làm giảm hàm mục tiêu ít nhất $\|\nabla f(\mathbf{x}_k)\|^2/(2L)$. Trên một hàm không lồi tổng quát, điều đó chỉ chứng minh được rằng gradient co dần về không. Tính lồi cung cấp mắt xích còn thiếu nối giữa gradient và độ lệch dưới tối ưu: chừng nào $f(\mathbf{x}_k) - f^\star$ còn lớn thì gradient buộc phải đủ lớn để tiếp tục tạo ra tiến triển, nhờ vậy dãy điểm lặp không thể chững lại khi còn ở xa điểm tối ưu.

<!--en:acabd28d-->
**Mệnh đề (hạ gradient trên hàm lồi trơn).** *Giả sử $f$ lồi và $L$-trơn với một điểm cực tiểu $\mathbf{x}^\star$. Hạ gradient với $\eta = 1/L$ thỏa mãn, với mọi $k \ge 1$,*

<!--en:c746bd44-->
Như vậy độ lệch mất mát suy giảm nhanh ít nhất cỡ $1/k$, nhân với hằng số trơn và bình phương khoảng cách ban đầu tới điểm cực tiểu. Để hình dung bằng con số, nếu $L = 1$ và $\|\mathbf{x}_0 - \mathbf{x}^\star\| = 10$ thì cận trên là $50/k$, đảm bảo độ lệch xuống dưới $10^{-2}$ trong vòng $5{,}000$ bước.

<!--en:ede5f310-->
**Chứng minh.** Kết hợp bổ đề giảm với điều kiện bậc nhất :eqref:`eq_mdl-opt-first-order` lấy tại $\mathbf{x}_k$ hướng về điểm tối ưu, $f(\mathbf{x}_k) - f(\mathbf{x}^\star) \le \nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{x}^\star)$:

<!--en:1bda333e-->
Bây giờ đến bước khéo léo: thêm bớt bình phương đủ để biến vế phải thành hiệu của hai bình phương khoảng cách tới $\mathbf{x}^\star$,

<!--en:357c2142-->
Để ý rằng chuẩn thứ hai đơn giản chính là $\|\mathbf{x}_{k+1} - \mathbf{x}^\star\|^2$. Lấy tổng theo $j = 0, \ldots, k - 1$, vế phải rút gọn kiểu ống nhòm rất gọn:

<!--en:7528e2f5-->
Vì bổ đề giảm đảm bảo $f(\mathbf{x}_j)$ không bao giờ tăng, số hạng cuối $f(\mathbf{x}_k) - f(\mathbf{x}^\star)$ là số hạng nhỏ nhất trong tổng, nên $k\left(f(\mathbf{x}_k) - f(\mathbf{x}^\star)\right)$ bị chặn trên bởi toàn bộ tổng. Chia hai vế cho $k$ cho ta :eqref:`eq_mdl-opt-rate-convex`. $\blacksquare$

<!--en:c6a596ad-->
Có hai đặc điểm của chứng minh này rất đáng chú ý. Thứ nhất, số chiều $d$ hoàn toàn không xuất hiện: một mô hình có một tỷ trọng số nhưng cùng hằng số $L$ và cùng khoảng cách ban đầu vẫn được hưởng chính xác cùng một đảm bảo trường hợp xấu nhất. Thứ hai, trước khi lấy tổng, bất đẳng thức từng bước có vế trái không âm $f(\mathbf{x}_{k+1}) - f^\star \ge 0$, buộc $\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \|\mathbf{x}_k - \mathbf{x}^\star\|$: từng bước lặp đơn lẻ đều tiến gần hơn một cách đơn điệu tới mọi điểm cực tiểu.

<!--en:1cab575b-->
Bổ sung thêm tính lồi mạnh sẽ chuyển tốc độ suy giảm $1/k$ này thành tốc độ hội tụ cấp số nhân.

<!--en:0dbd6b5d-->
**Mệnh đề (tốc độ tuyến tính dưới tính lồi mạnh).** *Giả sử $f$ là hàm $\mu$-lồi mạnh và $L$-trơn, với điểm cực tiểu $\mathbf{x}^\star$. Hạ gradient với $\eta = 1/L$ thỏa mãn*

<!--en:01106eb8-->
Diễn đạt bằng lời, mỗi vòng lặp cắt giảm ít nhất một tỷ lệ $\mu/L = 1/\kappa$ của độ lệch mất mát còn lại.

<!--en:3e2f2a65-->
**Chứng minh.** Chứng minh tách thành hai bước ngắn. Thứ nhất, tính lồi mạnh chặn dưới bình phương chuẩn gradient thông qua độ lệch dưới tối ưu. Cực tiểu hóa cả hai vế của :eqref:`eq_mdl-opt-strong-convexity` theo $\mathbf{y}$: vế trái đạt giá trị nhỏ nhất $f(\mathbf{x}^\star)$, trong khi vế phải là một hàm bậc hai đơn giản theo $\mathbf{y}$ đạt cực tiểu tại $\mathbf{y} = \mathbf{x} - \tfrac{1}{\mu}\nabla f(\mathbf{x})$, nơi giá trị của nó bằng $f(\mathbf{x}) - \tfrac{1}{2\mu}\|\nabla f(\mathbf{x})\|^2$. Sắp xếp lại các số hạng cho ta

<!--en:98fe0429-->
Thứ hai, thay trực tiếp :eqref:`eq_mdl-opt-pl` vào bổ đề giảm:

<!--en:99bbb3a5-->
Áp dụng phép co này $k$ lần hoàn tất chứng minh. $\blacksquare$

<!--en:d5ce0f53-->
Hãy nhìn kỹ nửa sau của chứng minh vừa rồi: nó hoàn toàn không dùng tới tính lồi, mà chỉ dùng bất đẳng thức :eqref:`eq_mdl-opt-pl`. Ta sẽ quay lại sự kiện bất ngờ này trong :numref:`subsec_mdl-beyond-convexity`. Cũng hãy để ý mức tăng tốc khổng lồ so với trường hợp không lồi mạnh: để đạt độ chính xác tương đối $\epsilon$, giờ đây chỉ cần xấp xỉ $\kappa \log(1/\epsilon)$ bước thay vì $O(1/\epsilon)$. Trên hàm bậc hai xuyên suốt có $\kappa = 10^3$, việc đạt sáu chữ số chính xác, $(1 - 10^{-3})^k \le 10^{-6}$, mất khoảng $13{,}800$ bước theo cận này.

<!--en:b382bfd5-->
Trong thực tế, cận :eqref:`eq_mdl-opt-rate-strong` chặt đến mức nào? Hãy đo trực tiếp trên một bài toán bình phương tối thiểu có ma trận Hesse $\mathbf{X}^\top\mathbf{X}$ được thiết kế với hai trị riêng $1$ và $10$ ($\mu = 1$, $L = 10$, $\kappa = 10$). Ta chạy hạ gradient với $\eta = 1/L$ và theo dõi tỷ số thực tế qua từng bước giữa hai độ lệch mất mát liên tiếp, $(f(\mathbf{w}_{k+1}) - f^\star)/(f(\mathbf{w}_k) - f^\star)$.

<!--en:5bc5eb4b-->
Cận lý thuyết của ta hứa hẹn hệ số co $0.9$ sau mỗi bước, thế nhưng từ bước thứ hai trở đi tỷ số đo được lại là $0.81$, tức bằng $(1 - \mu/L)^2$. (Tỷ số ở bước đầu tiên phụ thuộc vào hướng khởi tạo ngẫu nhiên nên thay đổi giữa các lần chạy.) Quan sát phép cập nhật trong hệ tọa độ vector riêng của $\mathbf{X}^\top\mathbf{X}$ sẽ giải thích điều đã xảy ra. Với $\eta = 1/L$, bước đầu tiên nhân thành phần riêng cứng của $\mathbf{w} - \mathbf{w}^\star$ với $1 - L/L = 0$, xóa sạch nó hoàn toàn. Trong không gian hai chiều, chỉ còn lại thành phần chậm; khoảng cách của nó tới $\mathbf{w}^\star$ co lại theo thừa số $1 - \mu/L$ sau mỗi bước, nên độ lệch mất mát – vốn phụ thuộc bậc hai vào khoảng cách đó – co lại theo thừa số $(1 - \mu/L)^2$. Trong không gian nhiều chiều hơn, tỷ số này tăng dần về $(1 - \mu/L)^2$ khi các thành phần riêng nhanh hơn tắt dần.

<!--en:98c55b1d-->
Chứng minh ngắn gọn của ta đã đánh rơi một mũ bình phương trong hệ số co. Một phân tích chặt hơn chỉ ra rằng hạ gradient với $\eta = 1/L$ thực chất làm co $f - f^\star$ theo thừa số $(1 - \mu/L)^2$ sau mỗi bước trên *mọi* hàm $L$-trơn và $\mu$-lồi mạnh :cite:`Taylor.Hendrickx.Glineur.2018`, trong đó hàm bậc hai đạt dấu bằng; Bài tập :exref:`ex_mdl-convexity-distance-contraction` chứng minh cận gần gũi $\kappa(1 - \mu/L)^{2k}$. Quay lại hàm bậc hai xuyên suốt có $\kappa = 10^3$, sáu chữ số chính xác ở độ lệch mất mát (tương ứng ba chữ số chính xác ở khoảng cách tới điểm cực tiểu) tốn khoảng $13{,}800$ bước theo cận đơn giản, khoảng $6{,}900$ bước theo tốc độ thực $(1 - \mu/L)^2$, và chỉ một nửa số đó, tức $3{,}454$ bước, tại cỡ bước cố định tối ưu $\eta = 2/(\mu + L)$. Con số này bằng một nửa so với $6{,}908$ bước mà :numref:`sec_mdl-gradient-based-optimization` đã đếm tại cùng cỡ bước đó để đạt sáu chữ số chính xác theo khoảng cách. Một thừa số hai đến từ độ lỏng của chứng minh, còn thừa số hai thứ hai đến từ việc nhân đôi cỡ bước.

<!--en:f4bde6c4-->
## Nhận biết tính lồi

<!--en:83281031-->
Tính tối ưu toàn cục và các tốc độ hội tụ gọn gàng chỉ hữu ích khi ngay từ đầu ta phân biệt được một hàm mất mát cho trước có lồi hay không. Việc tính ma trận Hesse bằng tay nhanh chóng trở nên cồng kềnh (và thất bại hoàn toàn tại các điểm gãy), nên trong thực tế ta hiếm khi kiểm tra tính lồi từ đầu. Thay vào đó, ta nhận biết các hàm mục tiêu lồi bằng cách lắp ghép chúng từ những khối xây dựng lồi đơn giản.

<!--en:3cd93f17-->
### Phép tính trên các hàm lồi

<!--en:28eb4318-->
Bốn phép toán sơ cấp bảo toàn tính lồi, và hầu như mọi hàm mất mát lồi trong học máy đều được dựng lên từ các hàm nguyên tử lồi cơ bản chỉ bằng bốn quy tắc này.

<!--en:332dc3eb-->
1. **Tổng có trọng số không âm.** Nếu $f_1, \ldots, f_m$ lồi và $w_i \ge 0$ thì $\sum_i w_i f_i$ cũng lồi: chỉ cần nhân bất đẳng thức dây cung của từng $f_i$ với $w_i$ rồi cộng lại. Đặc biệt, lấy trung bình một hàm mất mát lồi trên từng mẫu qua toàn bộ tập huấn luyện luôn tạo ra một hàm mục tiêu lồi.

<!--en:892140b2-->
2. **Tiền hợp với ánh xạ affine.** Nếu $f$ lồi thì hàm $\mathbf{x} \mapsto f(\mathbf{A}\mathbf{x} + \mathbf{b})$ cũng lồi: một ánh xạ affine biến đoạn thẳng nối $\mathbf{x}$ và $\mathbf{y}$ thành đoạn thẳng nối hai ảnh của chúng với đúng cùng trọng số $\theta$, nên bất đẳng thức dây cung được chuyển sang trực tiếp. Hệ quả là bất kỳ hàm mất mát nào lồi theo *dự đoán* của mô hình cũng tự động lồi theo *trọng số của mô hình tuyến tính* sinh ra các dự đoán đó.

<!--en:d752cea1-->
3. **Cực đại và cận trên đúng từng điểm.** Nếu mọi $f_i$ đều lồi thì $\max_i f_i$ cũng lồi. Chứng minh nhanh nhất dùng trên đồ thị: trên đồ thị của cực đại từng điểm chính là giao của từng trên đồ thị thành phần, mà giao của các tập lồi là một tập lồi. Do đó, bao trên của bất kỳ họ hàm affine nào cũng đều lồi, bất kể họ đó lớn đến đâu.

<!--en:f0dfff30-->
4. **Hợp hàm đơn điệu.** Nếu $g$ lồi và $h$ vừa lồi *vừa không giảm* thì hàm hợp $h \circ g$ lồi. Chỉ hai dòng là đủ chứng minh:

   $$
   h\bigl(g(\theta\mathbf{x} + (1-\theta)\mathbf{y})\bigr)
   \;\le\; h\bigl(\theta g(\mathbf{x}) + (1-\theta) g(\mathbf{y})\bigr)
   \;\le\; \theta\, h(g(\mathbf{x})) + (1-\theta)\, h(g(\mathbf{y})),
   $$

   trong đó bất đẳng thức thứ nhất dùng tính lồi của $g$ kết hợp với tính đơn điệu của $h$, còn bất đẳng thức thứ hai dùng tính lồi của $h$. Đừng quên điều kiện đơn điệu trên $h$: $h(t) = t^2$ lồi nhưng không phải hàm không giảm, và lấy hợp của nó với hàm lồi $g(x) = x^2 - 1$ sẽ tạo ra hàm hố đôi không lồi $(x^2 - 1)^2$ (trở thành $\phi$ sau khi cộng thêm $x/2$).

<!--en:90e53495-->
Bốn quy tắc này chứng nhận gần như toàn bộ các hàm mất mát lồi chuẩn chỉ trong một lượt. Mất mát bản lề $\max(0, 1 - y\,\mathbf{w}^\top\mathbf{x})$ là cực đại của hai hàm affine theo $\mathbf{w}$ (quy tắc 3 và 2). Chuẩn $\ell_1$ là $\|\mathbf{w}\|_1 = \sum_i \max(w_i, -w_i)$, tức tổng các cực đại của những hàm affine (quy tắc 1, 3 và 2). Mất mát logistic $\log(1 + e^{-y\,\mathbf{w}^\top\mathbf{x}})$ bắt đầu từ hàm vô hướng $t \mapsto \log(1 + e^t)$ – lồi vì đạo hàm bậc hai $e^t/(1 + e^t)^2$ dương ngặt – rồi tiền hợp với một ánh xạ affine (quy tắc 2) và lấy tổng trên các mẫu huấn luyện (quy tắc 1). Cộng thêm lượng phạt ridge $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ vào bất kỳ hàm nào trong số trên cũng tạo ra một hàm mục tiêu lồi mạnh. Tuy nhiên, hãy lưu ý rằng tính lồi không tự động nâng cấp thành tính lồi mạnh dưới quy tắc 3: hàm $\max(x^2, 1 - x)$ lồi, nhưng nó trùng với đường thẳng affine phẳng $1 - x$ trên toàn bộ khoảng $(-1.618, 0.618)$ nằm giữa hai nghiệm của $x^2 = 1 - x$, nên không lồi mạnh.

<!--en:08fc6ea5-->
Hãy để ý điều vắng mặt rõ rệt trong danh sách trên: phép hợp với một ánh xạ bên trong vừa không affine vừa không lồi. Một mạng nơ-ron hai tầng $\mathbf{W}_2\,\mathrm{relu}(\mathbf{W}_1\mathbf{x})$ chính là một hàm hợp như vậy theo các trọng số của nó, và đây là điểm chính xác nơi tính lồi bị phá vỡ (:numref:`subsec_mdl-beyond-convexity`).

<!--en:1c77ea07-->
### Hàm log-sum-exp và hiệp phương sai softmax

<!--en:97aa70eb-->
Có một hàm mất mát nền tảng nằm ngay ngoài bốn quy tắc trên: hàm log-sum-exp $\mathrm{lse}(\mathbf{x}) = \log \sum_{i=1}^d e^{x_i}$ ở tâm điểm của mọi hàm mất mát entropy chéo softmax. Về mặt hình học, $\mathrm{lse}(\mathbf{x})$ là xấp xỉ trên trơn của $\max_i x_i$ và không bao giờ vượt quá giá trị cực đại đó quá $\log d$. Thay vì ép nó vào các quy tắc hợp hàm, ta có thể chứng nhận tính lồi trực tiếp qua ma trận Hesse – vốn có một diễn giải xác suất hết sức gọn đẹp.

<!--en:433510e8-->
**Mệnh đề (log-sum-exp là hàm lồi).** *Ma trận Hesse của $\mathrm{lse}$ tại $\mathbf{x}$ là*

<!--en:b75a86fd-->
*đây chính là ma trận hiệp phương sai của biểu diễn one-hot cho một lớp được lấy mẫu từ phân phối $\mathbf{s}$. Vì mọi ma trận hiệp phương sai đều PSD, $\mathrm{lse}$ là hàm lồi.*

<!--en:b7f541a3-->
**Chứng minh.** Lấy đạo hàm một lần cho $\partial\, \mathrm{lse} / \partial x_i = e^{x_i} / \sum_k e^{x_k} = s_i$, nên gradient của $\mathrm{lse}$ đơn giản là vector softmax $\mathbf{s}$. Lấy đạo hàm $s_i = e^{x_i}/\sum_k e^{x_k}$ lần thứ hai bằng quy tắc đạo hàm thương cho ta

<!--en:ec5af53f-->
chính là phần tử $(i, j)$ của $\mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$ (cùng ma trận Jacobi của softmax đã suy ra trong :numref:`sec_mdl-matrix-calculus`). Bây giờ gọi $Y$ là chỉ số lớp ngẫu nhiên được lấy mẫu với xác suất $P(Y = i) = s_i$, và gọi $\mathbf{e}_Y$ là vector one-hot tương ứng. Khi đó $\mathbb{E}[\mathbf{e}_Y] = \mathbf{s}$ và $\mathbb{E}[\mathbf{e}_Y \mathbf{e}_Y^\top] = \mathrm{diag}(\mathbf{s})$, nên ma trận Hesse đúng theo nghĩa đen là $\textrm{Cov}(\mathbf{e}_Y) = \mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$. Mọi ma trận hiệp phương sai đều PSD; viết tường minh theo một hướng $\mathbf{v}$ bất kỳ,

<!--en:ec06593b-->
Nói cách khác, độ cong của hàm log-sum-exp dọc theo hướng $\mathbf{v}$ chẳng qua chính là phương sai của tọa độ $v_Y$ dưới phân phối softmax.

<!--en:5658f425-->
Ba hệ quả thực tiễn suy ra ngay lập tức từ công thức này. Thứ nhất, mất mát entropy chéo xem như hàm theo các logit, $\ell(\mathbf{z}) = \mathrm{lse}(\mathbf{z}) - z_y$ với lớp đúng $y$, là hàm log-sum-exp trừ đi một số hạng tuyến tính, do đó là hàm lồi. Thứ hai, hồi quy softmax (:numref:`sec_softmax`) đưa các logit affine $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ vào $\ell(\mathbf{z})$, nên theo quy tắc 2 hàm mất mát lồi theo các trọng số: huấn luyện một bộ phân loại tuyến tính trên các đặc trưng cố định luôn là bài toán lồi. Thứ ba, công thức phương sai lập tức dự đoán một trị riêng *bằng không* dọc theo vector toàn một $\mathbf{1}$, bởi $\textrm{Var}(v_Y) = 0$ mỗi khi mọi phần tử $v_i$ bằng nhau. Hướng phẳng đó phản ánh tính bất biến dịch $\mathrm{lse}(\mathbf{x} + c\mathbf{1}) = \mathrm{lse}(\mathbf{x}) + c$ giúp phép tính softmax ổn định số học trở nên khả thi. Chính ma trận Jacobi $\mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$ này cũng chi phối lượt lan truyền ngược của mọi đầu chú ý, nơi các trọng số chú ý là softmax của điểm số truy vấn – khóa (:numref:`sec_attention-scoring-functions`).

<!--en:c0f7d4e9-->
Độ cong của log-sum-exp có thể lớn đến mức nào? Như Bài tập :exref:`ex_mdl-convexity-smoothing-maximum` chứng minh, không trị riêng nào của ma trận Hesse này vượt quá $\tfrac12$, bất kể các logit nhận giá trị gì, nên $\tfrac12$ là hằng số trơn toàn cục. Ngưỡng trần đó đạt xấp xỉ ở đâu, và hàm mất mát cong mức nào tại những logit điển hình? Dưới đây, ta lấy mẫu $10{,}000$ vector logit sáu lớp ngẫu nhiên, co giãn chúng theo hệ số nhân nhiệt độ $c$, rồi báo cáo cả trị riêng Hesse lớn nhất trên toàn bộ các mẫu lẫn giá trị trung vị.

<!--en:bd729257-->
Đúng như dự đoán, trị riêng lớn nhất không bao giờ vượt quá $\tfrac12$, xác nhận rằng entropy chéo softmax là hàm $\tfrac12$-trơn theo các logit ở mọi mức nhiệt độ. Khi các logit nhỏ ($c = 0.1$), phân phối softmax gần như đều trên cả sáu lớp và độ cong dao động ngay trên $\tfrac16$. Ở thang độ vừa phải, độ cong điển hình đạt đỉnh với trung vị gần $0.3$. Thế nhưng khi đẩy $c$ lên lớn hơn, một sự phân tách xuất hiện: một mẫu điển hình trở nên rất tự tin (gần như one-hot), khiến độ cong trung vị sụp về không – hàm mất mát gần như phẳng hoàn toàn quanh một dự đoán tự tin. Trong khi đó, *giá trị lớn nhất* trên $10{,}000$ mẫu lại leo dần về $\tfrac12$, xuất phát từ những mẫu hiếm hoi nơi hai logit cao nhất gần bằng nhau và softmax chia đều xác suất giữa hai lớp.

<!--en:b5b089fc-->
## Vượt ra ngoài tính lồi

<!--en:d7a42409-->
Các mạng nơ-ron sâu không có cảnh quan mất mát lồi. Trong tiểu mục cuối cùng này, ta chỉ ra lý do chỉ với hai trọng số vô hướng, xác định điều kiện yếu hơn giúp bảo toàn tốc độ hội tụ tuyến tính của hạ gradient mà không cần tính lồi, đồng thời đặt câu hỏi làm thế nào bộ tối ưu hóa chọn ra một nghiệm cụ thể khi có vô số điểm cực tiểu toàn cục.

<!--en:c66d598f-->
### Các mạng không lồi

<!--en:6a58ade7-->
Hãy xét $f(a, b) = (ab - 1)^2$: một mô hình tuyến tính gồm hai trọng số vô hướng xếp nối tiếp nhau dưới hàm mất mát bình phương, tức mạng "sâu" đơn giản nhất có thể. Như :numref:`fig_mdl-opt-factored-model` cho thấy, các điểm cực tiểu toàn cục của nó tạo thành đường hyperbol $\{ab = 1\}$. Ta đã chứng minh trong :numref:`subsec_mdl-why-convexity-matters` rằng tập điểm cực tiểu của bất kỳ hàm lồi nào cũng phải lồi, thế nhưng đường hyperbol hiển nhiên không lồi: trung điểm của hai điểm cực tiểu $(1, 1)$ và $(-1, -1)$ là gốc tọa độ $(0, 0)$, nơi $f(0, 0) = 1$ nằm cao hẳn so với giá trị cực tiểu $0$. Gốc tọa độ là điểm dừng chứ không phải cực tiểu: ma trận Hesse $\nabla^2 f(0, 0)$ có các trị riêng $\pm 2$, biến nó thành một điểm yên ngựa.

<!--en:e46f10de-->
![Mô hình hai trọng số $(ab-1)^2$. Tập điểm cực tiểu của nó tạo thành đường hyperbol $ab=1$, không phải tập lồi: trung điểm của $(1,1)$ và $(-1,-1)$ là gốc tọa độ, nơi $f=1$ và ma trận Hesse có các trị riêng $\pm2$.](../img/mdl-opt-factored-model.svg)

<!--en:90b1a8e7-->
Các mạng nơ-ron thực tế đánh mất tính lồi vì một lý do cấu trúc gắn bó mật thiết với ví dụ trên. Hoán vị các nút ẩn của bất kỳ tầng nào – cùng với các trọng số đi vào và đi ra của chúng – giữ nguyên ánh xạ đầu vào – đầu ra của mạng, nên mỗi điểm cực tiểu tự động đi kèm một số lượng khổng lồ các bản sao đối xứng rải khắp không gian tham số. Ở trường hợp tổng quát, các bản sao này đôi một khác nhau, và lấy trung bình hai bản sao sẽ làm thay đổi hàm tính toán và làm tăng mất mát, hệt như khi lấy trung bình $(1, 1)$ với $(-1, -1)$ rơi đúng vào điểm yên ngựa tại gốc tọa độ. Một tập điểm cực tiểu chứa các điểm phân biệt nhưng không chứa trung điểm của chúng không thể thuộc về một hàm mục tiêu lồi.

<!--en:d0bed95d-->
Ngay cả một mạng tí hon chỉ có hai nút ReLU cũng đã bộc lộ hiện tượng này. Vector tham số $(w_1, v_1, w_2, v_2) = (1, 1, -1, 1)$ trong biểu thức $v_1\,\mathrm{relu}(w_1 x) + v_2\,\mathrm{relu}(w_2 x)$ tính hàm $|x|$, và tráo đổi hai nút đó vẫn tính chính xác hàm $|x|$. Thế nhưng khi lấy trung bình hai vector tham số, các trọng số đầu vào triệt tiêu nhau về không và làm mạng sụp về hàm không.

<!--en:5593b62f-->
### Điều kiện Polyak–Łojasiewicz

<!--en:7fdb4db3-->
Bạn còn nhớ chứng minh tốc độ hội tụ tuyến tính dưới tính lồi mạnh đã vận hành như thế nào không? Chứng minh ấy *chỉ* dùng tính lồi ở bước thứ nhất để suy ra :eqref:`eq_mdl-opt-pl`; bước thứ hai hoàn toàn không đụng tới tính lồi. Bất đẳng thức trung gian đó có tên gọi riêng. Một hàm $f$ có cận dưới đúng $f^\star$ thỏa mãn **bất đẳng thức Polyak–Łojasiewicz (PL)** với hằng số $\mu > 0$ nếu $\tfrac12\|\nabla f(\mathbf{x})\|^2 \ge \mu\,(f(\mathbf{x}) - f^\star)$ với mọi $\mathbf{x}$, một điều kiện được Polyak và Łojasiewicz đưa ra độc lập vào năm 1963 :cite:`Polyak.1963,Lojasiewicz.1963`. Về trực giác, điều kiện này nói rằng gradient chỉ được phép nhỏ ở những nơi hàm mất mát đã ở sát mức tối ưu.

<!--en:de626095-->
**Mệnh đề (tốc độ tuyến tính dưới điều kiện PL).** *Giả sử $f$ là hàm $L$-trơn, bị chặn dưới với $f^\star = \inf f$, và thỏa mãn bất đẳng thức PL với hằng số $\mu$. Khi đó hạ gradient với $\eta = 1/L$ thỏa mãn $f(\mathbf{x}_k) - f^\star \le (1 - \mu/L)^k\,(f(\mathbf{x}_0) - f^\star)$.*

<!--en:a470dc02-->
**Chứng minh.** Lặp lại nguyên văn nửa sau của chứng minh cho tính lồi mạnh: kết hợp bổ đề giảm với bất đẳng thức PL cho ta $f(\mathbf{x}_{k+1}) - f^\star \le (1 - \mu/L)(f(\mathbf{x}_k) - f^\star)$ :cite:`Karimi.Nutini.Schmidt.2016`, và lặp $k$ lần là hoàn tất chứng minh. $\blacksquare$

<!--en:48619841-->
Điều làm nên sức hấp dẫn của điều kiện PL là mức độ phi lồi mà nó chấp nhận được. Một hàm PL có thể có nhiều điểm cực tiểu, những đa tạp phẳng gồm toàn điểm cực tiểu và cả những vùng có độ cong âm. Tuy nhiên, có hai yêu cầu không thể nhượng bộ: mọi điểm dừng đều phải là điểm cực tiểu toàn cục (vì $\nabla f(\mathbf{x}) = \mathbf{0}$ buộc $f(\mathbf{x}) = f^\star$), *và* $f - f^\star$ phải tăng ít nhất theo bậc hai khi rời xa tập điểm cực tiểu. Hàm bậc bốn $x^4$ cho thấy vì sao yêu cầu thứ hai quan trọng: nó chỉ có một điểm dừng duy nhất chính là cực tiểu toàn cục, nhưng vẫn vi phạm PL vì $\tfrac12 f'(x)^2 = 8x^6$ không thể lớn hơn hoặc bằng $\mu x^4$ khi $x \to 0$ với bất kỳ $\mu > 0$ nào. Thất bại đó chính là lý do hạ gradient bò chậm trên $x^4$ trong :numref:`subsec_mdl-convergence-rates`. Tóm lại, tính lồi mạnh kéo theo PL (như ta đã chứng minh ở trên), nhưng chiều ngược lại không đúng.

<!--en:6c7efbd6-->
Ví dụ kinh điển về một hàm PL không lồi là $f(x) = x^2 + 3\sin^2 x$, có đạo hàm bậc hai $2 + 6\cos 2x$ tụt xuống tận $-4$ và đạt đỉnh tại $L = 8$. Hãy ước lượng hằng số PL của hàm này bằng số trên $[-5, 5]$ rồi chạy hạ gradient từ $x_0 = 4.5$ với cỡ bước $\eta = \tfrac1{16} = 1/(2L)$. (Ta chọn $1/(2L)$ thay vì $1/L$ vì tại $\eta = 1/L$, hệ số co cục bộ $1 - f''(0)\,\eta$ triệt tiêu ngay tại gốc tọa độ, che khuất tốc độ tiệm cận.) Tại $\eta = 1/(2L)$, trần bậc hai đảm bảo mức giảm mỗi bước là $\tfrac{3}{8L} f'(x_k)^2$, và bất đẳng thức PL biến mức giảm đó thành hệ số co $1 - \tfrac{3\mu}{4L}$.

<!--en:efad8e5b-->
Hằng số PL trên $[-5, 5]$ là $\mu \approx 0.1755$, còn giá trị nhỏ nhất của $f''$ là $-4$: hàm này không lồi nhưng vẫn thỏa mãn PL. Cửa sổ quan sát đó là đủ, bởi bên ngoài nó tỷ số $\tfrac12 f'(x)^2 / f(x)$ luôn nằm cao hơn hẳn giá trị này và tiến về $2$ khi $|x| \to \infty$; Bài tập :exref:`ex_mdl-convexity-show-that-polyak-ojasiewicz` chứng minh cận trên.

<!--en:cb1e8a8a-->
Với giá trị $\mu$ này, hệ số co được đảm bảo là khoảng $0.98$ mỗi bước. Tỷ số đo được lớn nhất, khoảng $0.978$, xuất hiện tại $x \approx 2.2$, nơi $\tfrac12 f'(x)^2/f(x)$ đạt cực tiểu bằng $\mu$, nên tại đó cận đảm bảo gần như chặt. Khi lại gần điểm cực tiểu, tỷ số ổn định ở $0.25$. Giới hạn đó đến từ xấp xỉ bậc hai cục bộ: gần $0$, $f \approx \tfrac12 f''(0)\,x^2$ với $f''(0) = 8$, mỗi bước nhân $x$ với $1 - 8/16 = \tfrac12$, và nhân độ lệch mất mát, vốn bậc hai theo $x$, với $\tfrac14$.

<!--en:a3c12568-->
Điều kiện PL cũng có thể chỉ nghiệm đúng trên một phần của không gian. Đối với hàm $(ab - 1)^2$, gradient thỏa mãn $\tfrac12\|\nabla f\|^2 = 2(a^2 + b^2) f$, nên điều kiện PL đúng với hằng số $2r^2$ trên miền $\{a^2 + b^2 \ge r^2\}$ nhưng không có hằng số dương nào gần điểm yên ngựa tại gốc tọa độ. Các phân tích về mạng rộng thiết lập những bất đẳng thức PL cục bộ như vậy quanh các nghiệm nội suy :cite:`Liu.Zhu.Belkin.2022`, qua đó cho tốc độ hội tụ của mất mát huấn luyện nhưng không nói gì về khả năng khái quát hóa.

<!--en:f10c4872-->
### Thiên kiến ngầm

<!--en:df0273ff-->
Khi một hàm mất mát có nhiều điểm cực tiểu toàn cục, dù lồi hay không, bộ tối ưu hóa sẽ quyết định nó đi tới điểm nào: nó mang một **thiên kiến ngầm**. Đối với học sâu, đây không phải là chuyện bên lề chỉ để tò mò. Một mạng có nhiều trọng số hơn số mẫu huấn luyện có thể khớp dữ liệu theo nhiều cách khác nhau, tất cả đều có cùng mất mát huấn luyện nhưng cho dự đoán khác nhau ở những nơi khác, nên sự lựa chọn giữa chúng quyết định khả năng khái quát hóa của mô hình. Trường hợp đơn giản nhất là bình phương tối thiểu dưới xác định, khi số mẫu ít hơn số trọng số và $\mathbf{X}$ có hạng hàng đầy đủ. Mọi gradient $\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ đều nằm trong không gian hàng của $\mathbf{X}$, nên các điểm lặp khởi tạo từ $\mathbf{w}_0 = \mathbf{0}$ không bao giờ rời khỏi không gian đó. Vì vậy giới hạn hội tụ chính là nghiệm nội suy duy nhất nằm trong không gian hàng, tức nghiệm nội suy *chuẩn cực tiểu* do nghịch đảo giả tính ra (Bài tập :exref:`ex_mdl-svd-low-rank-ridgeless-gradient-descent` trong :numref:`sec_mdl-svd-low-rank`). Đối với hồi quy logistic trên dữ liệu tách được, hàm mất mát hoàn toàn không có điểm cực tiểu hữu hạn, thế nhưng hướng của dãy điểm lặp lại hội tụ về siêu phẳng phân tách lề cực đại, tức nghiệm của máy vector hỗ trợ lề cứng :cite:`Soudry.Hoffer.Nacson.ea.2018` (Bài tập :exref:`ex_mdl-convexity-max-margin-bias`). Việc điểm cực tiểu nào được chọn phụ thuộc vào mô hình, hàm mất mát, điểm khởi tạo và quy tắc cập nhật. Chẳng hạn, một bộ tiền điều kiện đường chéo cố định $\mathbf{D}$ sẽ dẫn tới nghiệm nội suy cực tiểu hóa $\mathbf{w}^\top\mathbf{D}^{-1}\mathbf{w}$ thay vì $\|\mathbf{w}\|^2$ (Bài tập :exref:`ex_mdl-convexity-implicit-bias-verified`), do đó các bước cập nhật theo từng tọa độ của Adam (:numref:`sec_adam`) không nhất thiết chọn cùng nghiệm mà hạ gradient chọn.

<!--en:4557e09f-->
Mọi kết quả trong mục này đều giả định ta có gradient chính xác và vector trọng số được tự do biến thiên trên toàn bộ $\mathbb{R}^d$. Quá trình huấn luyện thực tế dùng các gradient minibatch chỉ đúng theo nghĩa trung bình (:numref:`sec_mdl-stochastic-gradient-methods`), còn khi vector trọng số bị giới hạn trong một hình cầu, một đơn hình hay một nửa không gian thì cần tới các phép chiếu và nhân tử của :numref:`sec_mdl-constrained-optimization-duality`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:3b1d6e3c-->
Một hàm lồi luôn nằm bên dưới các dây cung của nó. Với hàm khả vi, điều này tương đương với việc đồ thị nằm phía trên mọi tiếp tuyến, và với hàm khả vi hai lần thì tương đương với ma trận Hesse nửa xác định dương; tại các điểm gãy góc, dưới gradient thay thế vai trò của gradient. Nhờ một gradient duy nhất đã chặn dưới hàm số trên toàn không gian, mọi điểm dừng đều là điểm cực tiểu toàn cục, và bổ đề giảm chuyển thành các tốc độ hội tụ toàn cục cho hạ gradient: $L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(2k)$ đối với hàm lồi trơn $f$, và co theo hệ số $1 - \mu/L$ mỗi bước khi có thêm tính lồi mạnh, tức cần khoảng $\kappa\log(1/\epsilon)$ bước. Bất đẳng thức Jensen là bất đẳng thức dây cung viết cho kỳ vọng và suy ra $D_{\textrm{KL}} \ge 0$. Bốn quy tắc đóng bảo toàn tính lồi chứng nhận các hàm mất mát bản lề, chuẩn $\ell_1$ và logistic; hàm log-sum-exp – kéo theo entropy chéo softmax – là hàm lồi vì ma trận Hesse của nó là một ma trận hiệp phương sai. Hàm mất mát của mạng nơ-ron nói chung không lồi. Ở nơi bất đẳng thức PL thỏa mãn, tốc độ hội tụ tuyến tính vẫn được giữ nguyên mà không cần tính lồi, và giữa vô số điểm cực tiểu thì động lực học của bộ tối ưu sẽ chọn ra một nghiệm cụ thể.

<!--en:2294243a-->
## Bài tập

<!--en:f452c86c-->
1. **Dưới vi phân của chuẩn và hàm cực đại.** Hãy tính từng dưới vi phân sau trực tiếp từ định nghĩa ở :eqref:`eq_mdl-opt-subgradient`.
    1. Hãy tính $\partial \|\mathbf{x}\|_2$ tại mọi $\mathbf{x} \in \mathbb{R}^d$, bao gồm cả $\mathbf{x} = \mathbf{0}$.
    1. Cho $f(\mathbf{x}) = \max_i x_i$ và gọi $\mathcal{A}(\mathbf{x}) = \{i : x_i = f(\mathbf{x})\}$ là tập các tọa độ hoạt động của nó. Hãy chứng minh $\partial f(\mathbf{x})$ là bao lồi của $\{\mathbf{e}_i : i \in \mathcal{A}(\mathbf{x})\}$. Khi lan truyền ngược qua tầng gộp cực đại, thuật toán truyền gradient đi tới chỉ một đầu vào đạt cực đại duy nhất, tức chọn một đỉnh $\mathbf{e}_i$ của bao lồi này. Giả sử có từ hai đầu vào trở lên cùng đạt giá trị lớn nhất. Hãy chứng minh một bước nhảy nhỏ theo hướng $-\mathbf{e}_i$ không làm giảm $f$. Với những vector $\mathbf{g} \in \partial f(\mathbf{x})$ nào thì $-\mathbf{g}$ là hướng giảm thực sự, và vector nào trong số đó làm đạo hàm theo hướng của $f$ dọc theo $-\mathbf{g}/\|\mathbf{g}\|$ âm nhất?
    1. Hãy dùng câu (a) cùng tiêu chuẩn tối ưu $\mathbf{0} \in \partial(\cdot)$ để cực tiểu hóa $\lambda\|\mathbf{w}\|_2 + \tfrac12\|\mathbf{w} - \mathbf{z}\|^2$ theo $\mathbf{w} \in \mathbb{R}^d$, tức tìm toán tử cận kề của $\lambda\|\cdot\|_2$. Hãy so sánh cấu trúc các phần tử bằng không của nghiệm này với phép cắt ngưỡng mềm theo từng tọa độ $w_i = \mathrm{sign}(z_i)\max(|z_i| - \lambda, 0)$. Số hạng phạt này gây tác dụng gì khi $\mathbf{w}$ gom toàn bộ các trọng số đi ra từ một đơn vị ẩn?
   :exlabel:`ex_mdl-convexity-compute-full-subdifferential-f`

<!--en:ea60ac33-->
1. **Tổ hợp lồi và bất đẳng thức Jensen.** Viết $\sum_{i=1}^N \theta_i \mathbf{x}_i$ với $\theta_i \ge 0$ và $\sum_i \theta_i = 1$ cho tổ hợp lồi của $N$ điểm.
    1. Hãy chứng minh bằng quy nạp theo $N$ rằng một tập lồi $C$ luôn chứa mọi tổ hợp lồi của các điểm thuộc $C$. Bao hàm thức này hoàn tất mô tả về bao lồi trong :numref:`subsec_mdl-convex-sets`.
    1. Hãy áp dụng câu (a) cho trên đồ thị của hàm lồi $f$ để suy ra dạng hữu hạn ở :eqref:`eq_mdl-opt-jensen-finite` của bất đẳng thức Jensen.
    1. Giả sử $f$ khả vi hai lần với $\alpha \le f'' \le \beta$ trên một khoảng chứa toàn bộ miền giá trị của biến ngẫu nhiên $Z$ có kỳ vọng $m$ và phương sai $s^2$. Hãy chứng minh độ chênh Jensen $\mathbb{E}[f(Z)] - f(m)$ luôn nằm giữa $\alpha s^2/2$ và $\beta s^2/2$. Hãy kiểm tra hai cận này trên ví dụ hai điểm trong bài là $Z \in \{0, 2\}$ với $f(x) = x^2$, nơi $\alpha = \beta = 2$. Sau đó hãy áp dụng kết quả cho $f = -\log$ để chặn $\log \mathbb{E}[Z] - \mathbb{E}[\log Z]$ khi $Z$ nhận giá trị trong $[a, b] \subset (0, \infty)$.
   :exlabel:`ex_mdl-convexity-prove-jensen-s-finite`

<!--en:79416eb2-->
1. **Sự tồn tại điểm cực tiểu.** Đặt $\ell(\mathbf{w}) = \sum_i \log\bigl(1 + e^{-y_i \mathbf{w}^\top \mathbf{x}_i}\bigr)$ là hàm mất mát logistic ứng với các nhãn $y_i \in \{\pm 1\}$, và gọi $\mathbf{X}$ là ma trận có các hàng $\mathbf{x}_i^\top$. Mệnh đề về tính duy nhất trong :numref:`subsec_mdl-why-convexity-matters` khẳng định rằng hàm lồi ngặt có tối đa một điểm cực tiểu, còn hàm lồi mạnh liên tục trên một tập lồi đóng khác rỗng có phần trong khác rỗng thì có duy nhất một điểm cực tiểu.
    1. Giả sử tồn tại vector $\mathbf{w}$ thỏa mãn $y_i \mathbf{w}^\top \mathbf{x}_i > 0$ với mọi $i$, tức dữ liệu tách được tuyến tính bởi một siêu phẳng đi qua gốc tọa độ. Hãy chứng minh $\inf_{\mathbf{w}} \ell(\mathbf{w}) = 0$ và $\ell$ không đạt cực tiểu tại điểm hữu hạn nào.
    1. Hãy chứng minh $\ell$ lồi ngặt bất cứ khi nào $\mathbf{X}$ có hạng cột đầy đủ. Vì sao điều này không mâu thuẫn với câu (a)?
    1. Hãy chứng minh $\ell(\mathbf{w}) + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$ có duy nhất một điểm cực tiểu với mọi $\lambda > 0$ và mọi tập dữ liệu. Số hạng phạt đã bổ sung giả thiết nào cho mệnh đề duy nhất nghiệm?
   :exlabel:`ex_mdl-convexity-minimizer-existence`

<!--en:bedbd322-->
1. **Điều kiện PL vượt ra ngoài tính lồi.** Ô mã khảo sát hàm $f(x) = x^2 + 3\sin^2 x$ đo được hằng số PL $\mu \approx 0.1755$ trên cửa sổ $[-5, 5]$.
    1. Hãy chặn dưới $|f'(x)|$ và chặn trên $f(x)$ trên miền $|x| \ge 5$. Từ đó hãy kết luận bất đẳng thức PL ở :eqref:`eq_mdl-opt-pl` nghiệm đúng trên toàn bộ $\mathbb{R}$ với đúng hằng số đã đo trên cửa sổ.
    1. Cho $\mathbf{X} \in \mathbb{R}^{n \times d}$ với $n < d$ có hạng hàng đầy đủ, và xét $f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$. Hãy chứng minh $f$ không lồi mạnh và có vô số điểm cực tiểu, nhưng vẫn thỏa mãn bất đẳng thức PL với $\mu = \lambda_{\min}(\mathbf{X}\mathbf{X}^\top)$ là trị riêng nhỏ nhất của $\mathbf{X}\mathbf{X}^\top$. Khi đó hạ gradient với $\eta = 1/L$ đạt tốc độ hội tụ tuyến tính nào, và hằng số $L$ liên hệ ra sao với $\mathbf{X}\mathbf{X}^\top$?
   :exlabel:`ex_mdl-convexity-show-that-polyak-ojasiewicz`

<!--en:f2de82c9-->
1. [code] **Hệ số co khoảng cách.** ● Tốc độ hội tụ ở :eqref:`eq_mdl-opt-rate-strong` bảo đảm hệ số co mỗi bước là $1 - \mu/L$ cho hiệu $f - f^\star$, nhưng ô mã kiểm tra tốc độ lại đo được $(1 - \mu/L)^2$. Giả sử $f$ khả vi liên tục hai lần thỏa mãn $\mu \mathbf{I} \preceq \nabla^2 f \preceq L \mathbf{I}$, và xét $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta \nabla f(\mathbf{x}_k)$. Ta dùng hai kết quả từ :numref:`sec_mdl-gradient-based-optimization`: cận trên bậc hai $f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$ cùng bước nhảy tối ưu cố định trên hàm bậc hai $\eta^\star = 2/(\mu + L)$.
    1. Hãy viết $\nabla f(\mathbf{x}_k) = \bar{\mathbf{H}}_k (\mathbf{x}_k - \mathbf{x}^\star)$ với $\bar{\mathbf{H}}_k = \int_0^1 \nabla^2 f\bigl(\mathbf{x}^\star + s(\mathbf{x}_k - \mathbf{x}^\star)\bigr)\,ds$, và chứng minh rằng

       $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \max\bigl(|1 - \eta\mu|,\, |1 - \eta L|\bigr)\, \|\mathbf{x}_k - \mathbf{x}^\star\|.$$

    1. Đặt $\eta = 1/L$ và $\kappa = L/\mu$. Hãy kết hợp câu (a) với cận dưới ở :eqref:`eq_mdl-opt-strong-convexity` và cận trên bậc hai – cả hai đều lấy tại $\mathbf{x}^\star$ – để chứng minh $f(\mathbf{x}_k) - f^\star \le \kappa\,(1 - \mu/L)^{2k}\,(f(\mathbf{x}_0) - f^\star)$. Bắt đầu từ chỉ số $k$ nào trở đi thì cận này chặt hơn :eqref:`eq_mdl-opt-rate-strong`?
    1. Hãy dự đoán hệ số co mỗi bước của $f - f^\star$ trên bài toán có $\kappa = 10$ trong ô mã kiểm tra tốc độ khi chọn $\eta^\star = 2/11$. (Gợi ý: cả hai thành phần riêng đều bị nhân với các số có giá trị tuyệt đối bằng $9/11$.) Hãy kiểm chứng dự đoán bằng cách sửa cỡ bước trong ô mã đó, và giải thích vì sao – khác với khi dùng $\eta = 1/L$ – tỷ số ở bước đầu tiên không còn khác biệt nữa.
   :exlabel:`ex_mdl-convexity-distance-contraction`

<!--en:dd06d228-->
1. **Làm trơn hàm cực đại.** ● Cực đại của các hàm affine – hình dạng đặc trưng của mất mát kiểu bản lề và hàm mục tiêu trường hợp xấu nhất – có điểm gãy góc ở mọi nơi hai nhánh thành phần bằng nhau. Với tham số nhiệt độ $\tau > 0$, đặt $\mathrm{lse}_\tau(\mathbf{z}) = \tau\, \mathrm{lse}(\mathbf{z}/\tau)$ cho $\mathbf{z} \in \mathbb{R}^m$. Kỹ thuật làm trơn này do :citet:`Nesterov.2005` đề xuất.
    1. Hãy chứng minh $\max_j z_j \le \mathrm{lse}(\mathbf{z}) \le \max_j z_j + \log m$, từ đó suy ra $\max_j z_j \le \mathrm{lse}_\tau(\mathbf{z}) \le \max_j z_j + \tau\log m$.
    1. Hãy dùng :eqref:`eq_mdl-opt-lse-hessian` để chứng minh trị riêng lớn nhất của $\nabla^2 \mathrm{lse}_\tau(\mathbf{z})$ không vượt quá $1/(2\tau)$, bằng cách chặn $\textrm{Var}(v_Y)$ bởi $\mathbb{E}[(v_Y - c)^2]$ với hằng số $c$ chọn thích hợp. Cận trên này có đạt được dấu bằng không?
    1. Đặt $F(\mathbf{w}) = \max_j (\mathbf{A}\mathbf{w} + \mathbf{r})_j$ và $F_\tau(\mathbf{w}) = \mathrm{lse}_\tau(\mathbf{A}\mathbf{w} + \mathbf{r})$, đồng thời giả sử $F_\tau$ có một điểm cực tiểu nằm trong phạm vi khoảng cách $R$ tính từ $\mathbf{w}_0$. Hãy dùng câu (b) để chứng minh $F_\tau$ là hàm $L$-trơn với $L = \|\mathbf{A}\|_2^2/(2\tau)$, và $k$ bước hạ gradient trên $F_\tau$ với $\eta = 1/L$ đảm bảo

       $$F(\mathbf{w}_k) - \min F \le \tau \log m + \frac{\|\mathbf{A}\|_2^2 R^2}{4\tau k}.$$

       Hãy chọn $\tau$ để cực tiểu hóa vế phải và tính số bước cần thiết nhằm bảo đảm độ chính xác $\epsilon$. Số bước này thay đổi thế nào nếu thay hạ gradient bằng một phương pháp tăng tốc có sai số $O(LR^2/k^2)$?
   :exlabel:`ex_mdl-convexity-smoothing-maximum`

<!--en:6f2dfe68-->
1. [code] **Thiên kiến ngầm và bộ tối ưu.** ● Bài tập :exref:`ex_mdl-svd-low-rank-ridgeless-gradient-descent` trong :numref:`sec_mdl-svd-low-rank` đã chứng minh bằng giải tích rằng hạ gradient trên $\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ (với $\mathbf{X} \in \mathbb{R}^{n \times d}$, $n < d$ có hạng hàng đầy đủ) khi xuất phát từ $\mathbf{w}_0 = \mathbf{0}$ sẽ luôn nằm trong không gian hàng của $\mathbf{X}$ và hội tụ về nghiệm nội suy chuẩn cực tiểu $\mathbf{X}^+\mathbf{y}$. Ở bài này, ta giữ nguyên điểm đầu $\mathbf{w}_0 = \mathbf{0}$ nhưng thay đổi thuật toán tối ưu. Hãy sinh ngẫu nhiên một hệ $4 \times 10$, rồi so sánh nghiệm giới hạn cùng chuẩn của từng phương pháp với `np.linalg.pinv(X) @ y`.
    1. Hãy chạy hạ gradient với $\eta = 1/\lambda_{\max}(\mathbf{X}^\top \mathbf{X})$, đồng thời theo dõi chuẩn của thành phần $\mathbf{w}_k$ trực giao với không gian hàng thông qua phép chiếu $\mathbf{I} - \mathbf{X}^+\mathbf{X}$.
    1. Động lượng quả cầu nặng cập nhật theo quy tắc $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\nabla f(\mathbf{w}_k) + \beta(\mathbf{w}_k - \mathbf{w}_{k-1})$. Hãy chứng minh các điểm lặp của nó vẫn nằm trọn trong không gian hàng và dự đoán giới hạn của chúng. Hãy kiểm chứng dự đoán đó bằng cỡ bước ở câu (a) với $\beta = 0.9$.
    1. Hãy thay phép cập nhật bằng bước tiền điều kiện đường chéo $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\, \mathbf{D} \mathbf{X}^\top (\mathbf{X}\mathbf{w}_k - \mathbf{y})$, trong đó $\mathbf{D}$ là ma trận đường chéo cố định có các phần tử rút đều từ $[0.1, 10]$ và $\eta = 1/\lambda_{\max}(\mathbf{D}^{1/2} \mathbf{X}^\top \mathbf{X} \mathbf{D}^{1/2})$. Hãy đổi biến $\mathbf{u} = \mathbf{D}^{-1/2}\mathbf{w}$ để tìm nghiệm giới hạn ở dạng đóng và kiểm chứng bằng số. Giới hạn thu được có còn là nghiệm nội suy chuẩn cực tiểu nữa không? Kết quả này gợi ý điều gì về thiên kiến ngầm của các phương pháp thích nghi như Adam (:numref:`sec_adam`) vốn dùng cỡ bước riêng cho từng tọa độ tương tự vai trò của $\mathbf{D}$?
    1. Hãy chạy hạ theo tọa độ tuần hoàn chính xác trong 1000 lượt quét, với $\mathbf{A} = \mathbf{X}^\top \mathbf{X}$, $\mathbf{b} = \mathbf{X}^\top \mathbf{y}$ và quy tắc cập nhật $w_j \leftarrow (b_j - \sum_{i \ne j} A_{ji} w_i)/A_{jj}$ lần lượt cho $j = 1, \ldots, d$. Hãy kiểm tra rằng nghiệm giới hạn nội suy đúng dữ liệu. Nó có phải nghiệm nội suy chuẩn cực tiểu không, và bước nào trong lập luận không gian hàng không còn đúng? Hãy chạy lại ba lần với thứ tự tọa độ rút ngẫu nhiên đều: giới hạn thu được có phụ thuộc vào dãy ngẫu nhiên đã rút không?
   :exlabel:`ex_mdl-convexity-implicit-bias-verified`

<!--en:e208cbb4-->
1. [extended] **Thiên kiến lề cực đại của hạ gradient.** ●● Trên dữ liệu tách được tuyến tính qua gốc tọa độ, mất mát logistic không có điểm cực tiểu hữu hạn (câu (a) của Bài tập :exref:`ex_mdl-convexity-minimizer-existence`). Dù vậy, :citet:`Soudry.Hoffer.Nacson.ea.2018` chứng minh rằng hạ gradient trên hàm mất mát này phân kỳ theo một phương hoàn toàn xác định: dãy điểm lặp thỏa mãn $\mathbf{w}_k = \hat{\mathbf{w}} \log k + \boldsymbol{\rho}_k$ với phần dư $\boldsymbol{\rho}_k$ bị chặn trên hầu hết mọi tập dữ liệu, trong đó

   $$\hat{\mathbf{w}} = \mathop{\mathrm{argmin}}_{\mathbf{w}} \|\mathbf{w}\| \quad \textrm{subject to} \quad y_i \mathbf{w}^\top \mathbf{x}_i \ge 1 \textrm{ for all } i$$

   là nghiệm SVM lề cứng có độ rộng lề $\gamma = 1/\|\hat{\mathbf{w}}\|$. Vector $\hat{\mathbf{w}}$ được đặc trưng bởi biểu diễn $\hat{\mathbf{w}} = \sum_i \alpha_i y_i \mathbf{x}_i$ với $\alpha_i \ge 0$, trong đó $\alpha_i = 0$ trừ những điểm đạt dấu bằng $y_i \hat{\mathbf{w}}^\top \mathbf{x}_i = 1$; các điểm đạt dấu bằng đó là các vector hỗ trợ.
    1. Hãy suy ra phương hội tụ bằng lập luận gợi mở. Thay mất mát logistic bằng phần đuôi hàm mũ $e^{-q}$ theo lề $q = y_i \mathbf{w}^\top \mathbf{x}_i$, và giả sử $\mathbf{w}_k = g(k)\,\mathbf{u} + O(1)$ với $\|\mathbf{u}\| = 1$ cùng $g(k) \to \infty$. Hãy chỉ ra rằng âm gradient tiệm cận một tổ hợp không âm của những điểm $y_i\mathbf{x}_i$ có lề nhỏ nhất $y_i \mathbf{u}^\top \mathbf{x}_i$. Từ đó hãy kết luận $\mathbf{u}$ tỷ lệ với $\hat{\mathbf{w}}$.
    1. Hãy suy ra tốc độ tăng độ dài. Chỉ giữ lại các vector hỗ trợ trong dòng gradient $\dot{\mathbf{w}} = -\nabla \ell(\mathbf{w})$, hãy chỉ ra rằng $\dot g \approx c\, e^{-\gamma g}$ với hằng số $c > 0$, từ đó kết luận $\|\mathbf{w}(t)\| \approx \|\hat{\mathbf{w}}\| \log t$.
    1. Chọn các vector hỗ trợ $\mathbf{x}_1 = (0.5, 1.5)$ và $\mathbf{x}_2 = (1.5, 0.5)$ mang nhãn $+1$, hai vector đối của chúng mang nhãn $-1$, cùng 12 điểm ngẫu nhiên (mỗi lớp 6 điểm) thỏa mãn $y_i \hat{\mathbf{w}}^\top \mathbf{x}_i > 1$ với $\hat{\mathbf{w}} = (\tfrac12, \tfrac12)$. Gọi $\mathbf{X}$ là ma trận cỡ $16 \times 2$ có các hàng $\mathbf{x}_i^\top$. Hãy chạy hạ gradient trên tổng mất mát logistic xuất phát từ $\mathbf{w}_0 = \mathbf{0}$ với $\eta = 1/\|\mathbf{X}\|_2^2$ trong $10^6$ bước (chỉ mất vài giây bằng NumPy vector hóa). Hãy vẽ theo $k$ trên trục logarit bốn đại lượng: chuẩn $\|\mathbf{w}_k\|$, mất mát huấn luyện, góc giữa $\mathbf{w}_k$ với $\hat{\mathbf{w}}$, và độ hụt lề $\gamma - \min_i y_i \mathbf{w}_k^\top \mathbf{x}_i / \|\mathbf{w}_k\|$. Hãy đối chiếu hệ số góc của $\|\mathbf{w}_k\|$ theo $\log k$ với kết quả câu (b).
    1. Lỗi phân loại trên tập huấn luyện chạm mức không ngay sau vài bước đầu tiên. Giữa $k = 10^3$ và $k = 10^6$, độ hụt lề và mất mát huấn luyện thay đổi bao nhiêu lần? Phép so sánh đó gợi ý điều gì về việc dừng huấn luyện ngay khi lỗi huấn luyện vừa giảm về không?
   :exlabel:`ex_mdl-convexity-max-margin-bias`

<!--en:aee20456-->
1. **Tính lồi của hàm log-phân hoạch.** Bài tập này tổng quát hóa mệnh đề log-sum-exp sang các hàm log-phân hoạch làm nền tảng cho :numref:`sec_mdl-exponential-family`. Trên tập hữu hạn $\mathcal{X}$, với trọng số dương $h(x) > 0$, vector thống kê $\mathbf{T}(x) \in \mathbb{R}^p$ và tham số tự nhiên $\boldsymbol{\eta} \in \mathbb{R}^p$ (ở đây không phải cỡ bước), đặt $A(\boldsymbol{\eta}) = \log\sum_{x \in \mathcal{X}} h(x)\exp(\boldsymbol{\eta}^\top\mathbf{T}(x))$ và $p_{\boldsymbol{\eta}}(x) = h(x)\exp(\boldsymbol{\eta}^\top\mathbf{T}(x) - A(\boldsymbol{\eta}))$.
    1. Hãy chứng minh $\nabla A(\boldsymbol{\eta}) = \mathbb{E}_{\boldsymbol{\eta}}[\mathbf{T}]$ và $\nabla^2 A(\boldsymbol{\eta}) = \textrm{Cov}_{\boldsymbol{\eta}}[\mathbf{T}]$, trong đó kỳ vọng và hiệp phương sai lấy theo phân phối $p_{\boldsymbol{\eta}}$.
    1. Từ đó hãy kết luận $A$ là hàm lồi, và lồi ngặt khi và chỉ khi không tồn tại vector khác không $\mathbf{v}$ nào làm cho $\mathbf{v}^\top\mathbf{T}(x)$ không đổi trên toàn $\mathcal{X}$.
    1. Hãy thu lại :eqref:`eq_mdl-opt-lse-hessian` bằng cách chọn $\mathcal{X} = \{1, \ldots, d\}$, $\mathbf{T}(x) = \mathbf{e}_x$ và $h \equiv 1$, đồng thời chỉ ra phương mà theo đó $A$ phẳng.
    1. Với các quan sát $x_1, \ldots, x_n$ có thống kê trung bình $\bar{\mathbf{T}} = \tfrac1n\sum_i \mathbf{T}(x_i)$, hãy chứng minh âm log hợp lý trung bình $A(\boldsymbol{\eta}) - \boldsymbol{\eta}^\top\bar{\mathbf{T}} - \tfrac1n\sum_i \log h(x_i)$ là hàm lồi theo $\boldsymbol{\eta}$, và mọi điểm cực tiểu của nó đều thỏa mãn $\mathbb{E}_{\boldsymbol{\eta}}[\mathbf{T}] = \bar{\mathbf{T}}$ (đối sánh mômen). Trong trường hợp softmax ở câu (c), vì sao không tồn tại điểm cực tiểu khi có một lớp không bao giờ xuất hiện trong dữ liệu quan sát?
   :exlabel:`ex_mdl-convexity-log-partition`

<!--en:0773990d-->
[Thảo luận](https://d2l.discourse.group/t/36830)

<!--en:80446db9-->
Tính lồi<br>**tập lồi · dây cung, tiếp diện và ma trận Hesse · dưới gradient · bất đẳng thức Jensen · tốc độ hội tụ · điều kiện PL**

<!--en:9cd731ab-->
::: {.slide title="Khi nào điểm dừng là tối ưu toàn cục?"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:fff4d3fb-->
Hạ gradient với $\eta = 1/L$ tìm tới điểm có $\nabla f(\mathbf{x}) \approx \mathbf{0}$ một cách tin cậy, còn phương pháp Newton đến đó nhanh hơn nữa. Tuy nhiên, riêng tính dừng cục bộ không thể cho biết liệu có một thung lũng sâu hơn nhiều ở nơi khác hay không:

<!--en:b07e8d6b-->
- **Thí nghiệm ($500$ điểm khởi tạo ngẫu nhiên trên $[-1.5, 1.5]$):** Chạy cùng thuật toán hạ gradient ($600$ bước, $\eta = 0.05$) trên hai hàm 1D:
  - **Mặt bát bậc hai** $f(x) = (x - \tfrac12)^2$: Mọi lần chạy đều hội tụ về cực tiểu toàn cục duy nhất $x^\star = 0.5$.
  - **Hố đôi nghiêng** $\phi(x) = (x^2 - 1)^2 + \tfrac12 x$: Khoảng $46\%$ số lần chạy bị mắc kẹt tại $x \approx 0.93$ ($\phi \approx 0.48$), tệ hơn gần một đơn vị so với cực tiểu toàn cục tại $x \approx -1.06$ ($\phi \approx -0.52$).

<!--en:3f48f90c-->
- **Ranh giới hình học:** Mọi dây cung nối hai điểm trên mặt bát đều nằm phía trên đồ thị của nó, trong khi các dây cung bắc qua gò giữa của hàm hố đôi lại cắt xuống bên dưới đường cong.

<!--en:ad64379f-->
- **Lợi ích của tính lồi:** Trên một hàm lồi, mọi siêu phẳng tiếp diện đều ước lượng dưới hàm mục tiêu trên phạm vi toàn cục, biến $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ thành chứng chỉ vững chắc cho tính tối ưu toàn cục.

<!--en:b195e95c-->
::: {.slide title="Tập lồi: đoạn thẳng nối luôn nằm trong tập"}

<!--en:a8826c43-->
[Tập lồi]{.kicker}

<!--en:f0dd9e3b-->
Một tập $C \subseteq \mathbb{R}^d$ được gọi là **lồi** nếu đoạn thẳng nối hai điểm bất kỳ $\mathbf{x}, \mathbf{y} \in C$ nằm hoàn toàn bên trong $C$ với mọi $\theta \in [0, 1]$:

<!--en:ddf9d996-->
- **Phản ví dụ không lồi:** Hình vành khuyên $\{1 \le \|\mathbf{x}\|_2 \le 2\}$ chứa $(\pm\tfrac32, 0)$, nhưng trung điểm $\mathbf{0}$ của chúng lại rơi vào lỗ rỗng ở giữa.

<!--en:33ed726c-->
- **Ba họ tập lồi cốt lõi:**
  1. **Siêu phẳng và nửa không gian:** $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} = b\}$ và $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \le b\}$ (nhờ tính tuyến tính).
  2. **Hình cầu chuẩn:** $\{\mathbf{x} : \|\mathbf{x}\| \le r\}$ với chuẩn bất kỳ (nhờ bất đẳng thức tam giác và tính thuần nhất).
  3. **Đơn hình xác suất:** $\Delta = \{\mathbf{p} \succeq \mathbf{0} : \mathbf{1}^\top\mathbf{p} = 1\}$.

<!--en:916d6604-->
::: {.slide title="Phép giao và bao lồi tạo ra tập lồi mới"}

<!--en:a8826c43-2-->
[Tập lồi]{.kicker}

<!--en:b13e7b3f-->
- **Giao tùy ý bảo toàn tính lồi:** Nếu mọi $C_i$ đều lồi thì $\bigcap_{i \in \mathcal{I}} C_i$ cũng lồi (ví dụ: đơn hình $\Delta$ và nón PSD $\mathbb{S}_+^d$).

<!--en:e99a2684-->
- **Bao lồi (xây dựng từ trong ra ngoài):** Tập lồi nhỏ nhất chứa $S$ là tập tất cả các tổ hợp lồi:
  $$\mathrm{conv}(S) = \left\{\sum_{i=1}^m \theta_i \mathbf{x}_i : \mathbf{x}_i \in S,\; \theta_i \ge 0,\; \sum_{i=1}^m \theta_i = 1\right\}$$

<!--en:e2ff44f4-->
::: {.slide title="Kiểm tra bậc không: dây cung nằm phía trên đồ thị"}

<!--en:4015f8bd-->
[Hàm lồi]{.kicker}

<!--en:f2ee8071-->
Một hàm $f : C \to \mathbb{R}$ trên tập lồi $C$ là **lồi** nếu mọi dây cung nằm trên hoặc phía trên đồ thị của nó ($\theta \in [0, 1]$):

<!--en:d8437643-->
- **Trên đồ thị:** $f$ là hàm lồi khi và chỉ khi $\mathrm{epi}(f) = \{(\mathbf{x}, t) : t \ge f(\mathbf{x})\}$ là một tập lồi.

<!--en:02ecbaff-->
- **Tập mức dưới:** Mọi tập mức dưới $\{\mathbf{x} : f(\mathbf{x}) \le c\}$ của hàm lồi đều là tập lồi (nhưng chiều ngược lại không đúng đối với $\sqrt{|x|}$).

<!--en:3fa07f14-->
::: {.slide title="Mọi cực tiểu cục bộ của hàm lồi đều là cực tiểu toàn cục"}

<!--en:b100cd5e-->
[Tối ưu toàn cục]{.kicker}

<!--en:4ac05efc-->
Bất đẳng thức dây cung bậc không lập tức loại bỏ các cực tiểu cục bộ giả:

<!--en:b06df74f-->
- **Định lý:** Nếu $f$ lồi trên tập lồi $C$, mọi điểm cực tiểu cục bộ $\mathbf{x}^\star$ của $f$ trên $C$ đều là điểm cực tiểu toàn cục.

<!--en:d36cceac-->
- **Chứng minh ba dòng:** Với mọi $\mathbf{y} \in C$ và $\theta > 0$ đủ nhỏ, điểm $\mathbf{z}_\theta = (1 - \theta)\mathbf{x}^\star + \theta\mathbf{y}$ nằm trong lân cận cục bộ nơi $\mathbf{x}^\star$ đạt cực tiểu:
  $$f(\mathbf{x}^\star) \le f(\mathbf{z}_\theta) \le (1 - \theta)f(\mathbf{x}^\star) + \theta f(\mathbf{y})$$

<!--en:84c3b383-->
- Trừ $(1-\theta)f(\mathbf{x}^\star)$ và chia cho $\theta > 0$ cho ta $f(\mathbf{x}^\star) \le f(\mathbf{y})$ với mọi $\mathbf{y} \in C$.

<!--en:20076d86-->
::: {.slide title="Hai lòng chảo cạnh tranh trên hàm hố đôi nghiêng"}

<!--en:b100cd5e-2-->
[Tối ưu toàn cục]{.kicker}

<!--en:f32d4238-->
Chạy $600$ bước hạ gradient ($\eta = 0.05$) từ $500$ điểm khởi tạo ngẫu nhiên đều trên $[-1.5, 1.5]$ làm nổi bật sự đối lập giữa lòng chảo duy nhất của $(x - \tfrac12)^2$ và hai lòng chảo của $\phi(x) = (x^2 - 1)^2 + \tfrac12 x$:

<!--en:40b9f993-->
- Cực đại cục bộ ngăn cách hai lòng chảo của $\phi$ là nghiệm giữa của $\phi'(x) = 4x^3 - 4x + \tfrac12 = 0$ tại $x_{\max} \approx 0.127$, nên tỷ lệ $(1.5 - 0.127)/3 \approx 45.8\%$ số điểm khởi tạo rơi vào hố phải dưới tối ưu.

<!--en:4a1cec23-->
::: {.slide title="Kiểm tra bậc nhất: tiếp diện ước lượng dưới f"}

<!--en:4015f8bd-2-->
[Hàm lồi]{.kicker}

<!--en:76b2b73b-->
Khi $f$ khả vi trên tập lồi $C$, tính lồi tương đương với việc đòi hỏi siêu phẳng tiếp diện tại mọi điểm $\mathbf{x} \in C$ phải là một **ước lượng dưới toàn cục** của $f$ với mọi $\mathbf{y} \in C$:

<!--en:9744116a-->
- **Vì sao tính chất này vận hành các chứng minh tối ưu:** Chỉ *một* gradient duy nhất tính tại $\mathbf{x}$ đã chặn dưới $f(\mathbf{y})$ trên toàn bộ miền xác định.

<!--en:53dacb90-->
- **Chứng chỉ tối ưu tức thời:** Nếu $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ thì $f(\mathbf{y}) \ge f(\mathbf{x}^\star) + \mathbf{0}^\top(\mathbf{y} - \mathbf{x}^\star) = f(\mathbf{x}^\star)$ với mọi $\mathbf{y} \in C$.

<!--en:20ee7bd0-->
::: {.slide title="Kiểm tra bậc hai: ma trận Hesse nửa xác định dương"}

<!--en:4015f8bd-3-->
[Hàm lồi]{.kicker}

<!--en:e89c6ac0-->
Khi $f$ khả vi hai lần trên một tập lồi *mở* $C$, $f$ là lồi khi và chỉ khi ma trận Hesse của nó nửa xác định dương ở mọi nơi:

<!--en:0f766e7c-->
- **Diễn giải hình học:** Mọi lát cắt 1D $g(t) = f(\mathbf{x} + t\mathbf{v})$ đều có đạo hàm bậc hai không âm $g''(0) = \mathbf{v}^\top \nabla^2 f(\mathbf{x})\mathbf{v} \ge 0$, nên bề mặt uốn cong lên theo mọi hướng.

<!--en:01ffc71f-->
- **Các ví dụ chủ lực được kiểm chứng trong một dòng:**
  - *Hàm bậc hai:* $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x} + \mathbf{b}^\top\mathbf{x}$ có $\nabla^2 f(\mathbf{x}) = \mathbf{A}$, nên lồi $\iff \mathbf{A} \succeq \mathbf{0}$.
  - *Bình phương tối thiểu tuyến tính:* $f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ có $\nabla^2 f(\mathbf{w}) = \mathbf{X}^\top\mathbf{X}$, và $\mathbf{v}^\top\mathbf{X}^\top\mathbf{X}\mathbf{v} = \|\mathbf{X}\mathbf{v}\|^2 \ge 0$ với mọi $\mathbf{v}$.
  - *Các hàm nguyên tử vô hướng:* $e^x$ ($f'' = e^x > 0$), $-\log x$ trên miền $x > 0$ ($f'' = 1/x^2 > 0$) và $x\log x$ trên miền $x > 0$ ($f'' = 1/x > 0$).

<!--en:10f50a00-->
::: {.slide title="Ba đặc trưng chứng minh tương đương lẫn nhau như thế nào"}

<!--en:7a33f583-->
[Chứng minh tương đương]{.kicker}

<!--en:12728b35-->
Cả ba phép kiểm tra đều xác định đúng cùng một lớp hàm trơn:

<!--en:23c30b95-->
- **Bậc 0 $\Rightarrow$ bậc 1:** Chia bất đẳng thức dây cung tại $\mathbf{x} + \theta(\mathbf{y} - \mathbf{x})$ cho $\theta$ rồi cho $\theta \downarrow 0$.

<!--en:26d83a91-->
- **Bậc 1 $\Rightarrow$ bậc 0:** Áp dụng cận dưới tiếp diện tại $\mathbf{z} = \theta\mathbf{x} + (1-\theta)\mathbf{y}$ hướng tới $\mathbf{x}$ và $\mathbf{y}$, sau đó lấy tổng có trọng số của chúng.

<!--en:c5b90c0c-->
- **Bậc 1 $\iff$ bậc 2:** Bằng khai triển Taylor 1D dọc theo $\mathbf{x} + t(\mathbf{y}-\mathbf{x})$, độ chênh phía trên tiếp diện là $\tfrac12(\mathbf{y}-\mathbf{x})^\top\nabla^2 f(\mathbf{z}_\tau)(\mathbf{y}-\mathbf{x}) \ge 0$.

<!--en:559519a0-->
::: {.slide title="Kiểm tra dây cung, tiếp diện và ma trận Hesse bằng mã"}

<!--en:63718f6d-->
[Kiểm chứng thực nghiệm]{.kicker}

<!--en:b3fb47aa-->
Lấy mẫu $1{,}000$ cặp điểm ngẫu nhiên trên $[-1.5, 1.5]^d$ để kiểm tra cả ba điều kiện trên bài toán bình phương tối thiểu $\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ so với hàm hố đôi $\phi(x)$:

<!--en:ea5f41fe-->
**Tính bất đối xứng của kiểm tra số:** Chỉ một độ chênh dây cung hoặc tiếp diện dương đã là phản ví dụ hoàn chỉnh *bác bỏ* tính lồi của hàm hố đôi ($\phi''(0) = -4 < 0$), trong khi để chứng minh tính lồi cho bình phương tối thiểu cần chứng minh giải tích $\mathbf{X}^\top\mathbf{X} \succeq \mathbf{0}$.

<!--en:f4e8803e-->
::: {.slide title="Tính lồi ngặt so với tính lồi mạnh và sàn bậc hai"}

<!--en:4ee0f87f-->
[Tính lồi mạnh]{.kicker}

<!--en:87a72c3c-->
Tính lồi thông thường và ngay cả tính lồi ngặt vẫn cho phép những vùng phẳng tùy ý nơi hạ gradient bò rất chậm (chẳng hạn $f(x) = x^4$ gần $x = 0$, nơi $f''(0) = 0$). **Tính $\mu$-lồi mạnh** ($\mu > 0$) đòi hỏi $f(\mathbf{x}) - \tfrac{\mu}{2}\|\mathbf{x}\|^2$ phải là hàm lồi:

<!--en:cd37f07f-->
- **Đặc trưng ma trận:** Với $f$ khả vi hai lần, tính $\mu$-lồi mạnh đúng khi và chỉ khi $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ ở mọi nơi (mọi trị riêng của ma trận Hesse đều lớn hơn hoặc bằng $\mu$).

<!--en:ec5e6b50-->
- **Sự tồn tại và tính duy nhất:** Mọi hàm liên tục $\mu$-lồi mạnh trên một tập lồi đóng đều có các tập mức dưới bị chặn và do đó có *duy nhất* một điểm cực tiểu toàn cục $\mathbf{x}^\star$.

<!--en:f78a8d75-->
- **Vì sao suy giảm trọng số hỗ trợ tối ưu hóa:** Cộng $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ vào bất kỳ hàm mất mát lồi nào cũng lập tức biến hàm mục tiêu thành $\lambda$-lồi mạnh.

<!--en:16d3105b-->
::: {.slide title="Cặp kẹp độ cong và số điều kiện"}

<!--en:4ee0f87f-2-->
[Tính lồi mạnh]{.kicker}

<!--en:f1ca05d7-->
Kết hợp tính $\mu$-lồi mạnh với tính $L$-trơn ($\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$) kẹp $f(\mathbf{y})$ giữa hai parabol tiếp xúc tại mọi điểm $\mathbf{x}$:

<!--en:92cbef3c-->
- **Sàn bậc hai ($\mu$):**
  $$f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \tfrac{\mu}{2}\|\mathbf{y}-\mathbf{x}\|^2$$

<!--en:8dd0cb9b-->
- **Trần bậc hai ($L$):**
  $$f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \tfrac{L}{2}\|\mathbf{y}-\mathbf{x}\|^2$$

<!--en:16168754-->
- **Số điều kiện tổng quát:** $\kappa = L/\mu \ge 1$ ($\mu = 1, L = 4 \implies \kappa = 4$ cho hàm $\tfrac12 x^2 + 3\log\cosh x$ ở hình bên phải).

<!--en:0f324e80-->
::: {.slide title="Dưới gradient: siêu phẳng nâng đỡ tại các điểm góc"}

<!--en:50f1e4aa-->
[Tính lồi không trơn]{.kicker}

<!--en:0e1c0b7d-->
Các hàm mất mát lồi không trơn như $\|\mathbf{x}\|_1$ và mất mát bản lề $\max(0, 1 - z)$ có các điểm gãy nơi gradient không tồn tại. Một vector $\mathbf{g} \in \mathbb{R}^d$ là **dưới gradient** của $f$ tại $\mathbf{x}$ nếu nó xác định một siêu phẳng nâng đỡ toàn cục với mọi $\mathbf{y}$:

<!--en:a940a468-->
- **Dưới vi phân $\partial f(\mathbf{x})$:** Tập hợp tất cả các dưới gradient tại $\mathbf{x}$ (ví dụ: $\partial|x|(0) = [-1, 1]$).

<!--en:509d0cb4-->
- **Quy tắc tối ưu phổ quát:** $\mathbf{x}^\star$ là điểm cực tiểu toàn cục của $f$ khi và chỉ khi $\mathbf{0} \in \partial f(\mathbf{x}^\star)$.

<!--en:d7b945fa-->
::: {.slide title="Bất đẳng thức Jensen: kỳ vọng của hàm lồi"}

<!--en:fcd9e0bd-->
[Hệ quả của tính lồi]{.kicker}

<!--en:f0f71b66-->
Với mọi hàm lồi $f : C \to \mathbb{R}$ và vector ngẫu nhiên $\mathbf{Z} \in C$ có kỳ vọng $\mathbf{m} = \mathbb{E}[\mathbf{Z}]$:

<!--en:0e181874-->
- **Chứng minh ba dòng:** Chọn một dưới gradient $\mathbf{g} \in \partial f(\mathbf{m})$ để có $f(\mathbf{Z}) \ge f(\mathbf{m}) + \mathbf{g}^\top(\mathbf{Z} - \mathbf{m})$; lấy kỳ vọng sẽ triệt tiêu số hạng tuyến tính $\mathbf{g}^\top\mathbb{E}[\mathbf{Z} - \mathbf{m}] = 0$.

<!--en:239bfef5-->
- **Điều kiện xảy ra đẳng thức ngặt:** Với $f$ lồi ngặt, dấu bằng xảy ra khi và chỉ khi $\mathbf{Z} = \mathbf{m}$ hầu chắc chắn.

<!--en:a7b455d2-->
::: {.slide title="Bất đẳng thức Jensen chứng minh phân kỳ KL ≥ 0"}

<!--en:e3be9381-->
[Lý thuyết thông tin]{.kicker}

<!--en:51b32d5b-->
Bất đẳng thức Jensen là công cụ chủ lực đứng sau các bất đẳng thức nền tảng trong xác suất, thống kê và suy luận biến phân:

<!--en:284e65a3-->
- **Tính không âm của phân kỳ KL (bất đẳng thức Gibbs):** Với hai phân phối $p, q$ và $R = q(Z)/p(Z)$ trong đó $Z \sim p$, áp dụng bất đẳng thức Jensen cho hàm lồi ngặt $-\log$:
  $$D_{\mathrm{KL}}(p \,\|\, q) = \mathbb{E}_p\big[-\log R\big] \ge -\log\big(\mathbb{E}_p[R]\big) = -\log\sum_x p(x)\frac{q(x)}{p(x)} = -\log 1 = 0$$
  Tính lồi ngặt của $-\log$ đảm bảo $D_{\mathrm{KL}}(p \,\|\, q) = 0 \iff R = 1$ hầu chắc chắn $\iff p = q$.

<!--en:3bf2bb19-->
- **Bất đẳng thức AM–GM:** Áp dụng bất đẳng thức Jensen cho hàm lõm $\log$ cho ta $\frac{1}{N}\sum_{i=1}^N x_i \ge \big(\prod_{i=1}^N x_i\big)^{1/N}$ với $x_i > 0$.

<!--en:582a684b-->
- **Cận dưới bằng chứng (ELBO):** Đánh giá $\log \mathbb{E}_{q(z)}[p(x, z)/q(z)] \ge \mathbb{E}_{q(z)}[\log(p(x, z)/q(z))]$ làm nền tảng cho bộ tự mã hóa biến phân và thuật toán EM.

<!--en:96f818c0-->
::: {.slide title="Kiểm chứng Monte Carlo cho độ chênh Jensen và quy luật tỷ lệ KL"}

<!--en:e3be9381-2-->
[Lý thuyết thông tin]{.kicker}

<!--en:d1fb8799-->
Lấy $10^6$ mẫu chuẩn tắc $Z \sim \mathcal{N}(0, 1)$ xác nhận độ chênh cấu trúc Jensen cố định cho $f(x) = e^x$, trong khi pha trộn $q$ vào $p$ cho thấy tốc độ hội tụ bậc hai $O(\varepsilon^2)$ của phân kỳ KL:

<!--en:a21b110e-->
- Với $Z \sim \mathcal{N}(0, 1)$, $\mathbb{E}[e^Z] = e^{1/2} \approx 1.6487 > 1 = e^{\mathbb{E}[Z]}$.

<!--en:542a5403-->
- Mỗi lần giảm $\varepsilon$ đi $10\times$ sẽ cắt giảm $D_{\mathrm{KL}}(p \,\|\, (1-\varepsilon)p + \varepsilon q) \approx \frac{\varepsilon^2}{2}\sum_x \frac{(q(x)-p(x))^2}{p(x)}$ đi $100\times$.

<!--en:780a0661-->
::: {.slide title="Vì sao tính lồi thông thường vẫn có thể bò chậm: x² so với x⁴"}

<!--en:9050d033-->
[Tốc độ hội tụ]{.kicker}

<!--en:e3c6fb43-->
Cả $f(x) = x^2$ lẫn $f(x) = x^4$ đều trơn và lồi ngặt với điểm cực tiểu toàn cục duy nhất $x^\star = 0$, nhưng chỉ có $x^2$ là lồi mạnh. Chạy hạ gradient ($\eta = 1/8$, $x_0 = 1$) bộc lộ khoảng cách tốc độ rất lớn:

<!--en:2796c0b6-->
- Trên $x^2$ ($\mu = 2$), $x_k = (0.75)^k$ giảm xuống dưới $10^{-6}$ sau $49$ bước; trên $x^4$ ($f''(0) = 0$), hệ số co $1 - 4\eta x_k^2 \to 1$ và $x_k \sim 1/\sqrt{k}$ ($f(x_k) \sim 1/k^2$).

<!--en:165fdd8a-->
::: {.slide title="Chứng minh tốc độ O(1/k) cho hạ gradient lồi trơn"}

<!--en:92320639-->
[Chứng minh hội tụ]{.kicker}

<!--en:81d7acc1-->
Với mọi hàm lồi và $L$-trơn $f$ có điểm cực tiểu $\mathbf{x}^\star$, hạ gradient với $\eta = 1/L$ thỏa mãn:

<!--en:d162cd14-->
- **Bước 1: kết hợp bổ đề giảm và cận dưới tiếp diện:** Vì $f(\mathbf{x}_k) - f^\star \le \nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{x}^\star)$,
  $$f(\mathbf{x}_{j+1}) - f^\star \le \nabla f(\mathbf{x}_j)^\top(\mathbf{x}_j - \mathbf{x}^\star) - \frac{1}{2L}\|\nabla f(\mathbf{x}_j)\|^2$$

<!--en:34ed45c4-->
- **Bước 2: thêm bớt bình phương đủ thành mức giảm khoảng cách:**
  $$f(\mathbf{x}_{j+1}) - f^\star \le \frac{L}{2}\Big(\|\mathbf{x}_j - \mathbf{x}^\star\|^2 - \big\|\mathbf{x}_j - \tfrac{1}{L}\nabla f(\mathbf{x}_j) - \mathbf{x}^\star\big\|^2\Big) = \frac{L}{2}\Big(\|\mathbf{x}_j - \mathbf{x}^\star\|^2 - \|\mathbf{x}_{j+1} - \mathbf{x}^\star\|^2\Big)$$

<!--en:bb5f595e-->
- **Bước 3: lấy tổng rút gọn theo $j = 0, \ldots, k-1$:** Vì $f(\mathbf{x}_j)$ không tăng, $k(f(\mathbf{x}_k) - f^\star) \le \sum_{j=0}^{k-1}(f(\mathbf{x}_{j+1}) - f^\star) \le \frac{L}{2}\|\mathbf{x}_0 - \mathbf{x}^\star\|^2$, không phụ thuộc vào số chiều $d$.

<!--en:52dd19f1-->
::: {.slide title="Chứng minh tốc độ tuyến tính dưới tính lồi mạnh"}

<!--en:92320639-2-->
[Chứng minh hội tụ]{.kicker}

<!--en:73099295-->
Bổ sung tính $\mu$-lồi mạnh nâng cấp tốc độ dưới tuyến tính $O(1/k)$ lên hội tụ cấp số nhân (tuyến tính):

<!--en:ea749ebe-->
- **Bước 1: chặn dưới chuẩn gradient bằng độ lệch dưới tối ưu:** Cực tiểu hóa hai vế của sàn bậc hai $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \tfrac{\mu}{2}\|\mathbf{y}-\mathbf{x}\|^2$ theo $\mathbf{y}$ (vế phải đạt cực tiểu tại $\mathbf{y} = \mathbf{x} - \tfrac{1}{\mu}\nabla f(\mathbf{x})$):
  $$f^\star \ge f(\mathbf{x}) - \frac{1}{2\mu}\|\nabla f(\mathbf{x})\|^2 \implies \frac12\|\nabla f(\mathbf{x})\|^2 \ge \mu\big(f(\mathbf{x}) - f^\star\big)$$

<!--en:2526f1eb-->
- **Bước 2: thay vào bổ đề giảm tại $\eta = 1/L$:**
  $$f(\mathbf{x}_{k+1}) - f^\star \le \big(f(\mathbf{x}_k) - f^\star\big) - \frac{1}{2L}\|\nabla f(\mathbf{x}_k)\|^2 \le \left(1 - \frac{\mu}{L}\right)\big(f(\mathbf{x}_k) - f^\star\big)$$

<!--en:582851f3-->
- **Phép co cấp số nhân:** Lặp lại $k$ bước cho $f(\mathbf{x}_k) - f^\star \le (1 - 1/\kappa)^k(f(\mathbf{x}_0) - f^\star)$, đạt độ chính xác tương đối $\epsilon$ sau $O(\kappa \log(1/\epsilon))$ vòng lặp.

<!--en:4d93f125-->
::: {.slide title="Đo hệ số co thực sự trên hàm bậc hai"}

<!--en:63718f6d-2-->
[Kiểm chứng thực nghiệm]{.kicker}

<!--en:2f4003d3-->
Thử nghiệm hạ gradient với $\eta = 1/L$ trên bài toán bình phương tối thiểu có các trị riêng $\mu = 1$ và $L = 10$ ($\kappa = 10$) cho thấy độ lệch mất mát thực tế co lại theo $(1 - \mu/L)^2 = 0.81$ chứ không phải $1 - \mu/L = 0.90$:

<!--en:3928dd22-->
- **Vì sao hệ số co được bình phương:** Tại $\eta = 1/L$, bước đầu tiên nhân sai số theo vector riêng cứng với $1 - L/L = 0$; khoảng cách theo hướng chậm còn lại co đi theo thừa số $1 - \mu/L = 0.9$ sau mỗi bước, nên độ lệch mất mát bậc hai co đi theo $(1 - \mu/L)^2 = 0.81$.

<!--en:0c6ba39e-->
::: {.slide title="Bốn quy tắc đóng để nhận biết hàm mất mát lồi"}

<!--en:1f29e515-->
[Giải tích lồi]{.kicker}

<!--en:8afceaec-->
- **Tổng trọng số không âm và đầu vào affine:** $\sum_{i=1}^m w_i f_i(\mathbf{x})$ ($w_i \ge 0$) và $\mathbf{w} \mapsto f(\mathbf{X}\mathbf{w} + \mathbf{b})$ bảo toàn tính lồi.

<!--en:18639ae6-->
- **Cực đại từng điểm:** $\max_i f_i(\mathbf{x})$ lồi vì $\mathrm{epi}(\max_i f_i) = \bigcap_i \mathrm{epi}(f_i)$ (chứng nhận tính lồi cho mất mát bản lề và $\|\mathbf{w}\|_1$).

<!--en:b03d5ac7-->
- **Hợp hàm đơn điệu:** $h(g(\mathbf{x}))$ lồi khi $g$ lồi và $h$ vừa lồi *vừa không giảm* (bỏ điều kiện đơn điệu sẽ sinh ra hàm hố đôi không lồi $(x^2 - 1)^2$).

<!--en:8d7280ca-->
::: {.slide title="Hàm log-sum-exp và ma trận Hesse hiệp phương sai softmax"}

<!--en:1f29e515-2-->
[Giải tích lồi]{.kicker}

<!--en:d9ebe4a6-->
Đối với entropy chéo đa lớp, $\mathrm{lse}(\mathbf{x}) = \log\sum_{i=1}^d e^{x_i}$ có gradient $\nabla\mathrm{lse}(\mathbf{x}) = \mathbf{s} = \mathrm{softmax}(\mathbf{x})$ và ma trận Hesse bằng hiệp phương sai của vector lớp one-hot $\mathbf{e}_Y$ lấy mẫu từ $Y \sim \mathbf{s}$:

<!--en:94281aa2-->
- Vì $v_Y$ bị chặn, $\lambda_{\max}(\nabla^2\mathrm{lse}(\mathbf{x})) \le \tfrac12$ ở mọi nơi (tức hàm $\tfrac12$-trơn), với độ cong bằng không dọc theo $\mathbf{1}$ (bất biến dịch) và độ cong xấp xỉ không khi dự đoán có độ tự tin cao.

<!--en:d6629923-->
::: {.slide title="Vì sao mạng nơ-ron sâu không lồi"}

<!--en:c74a1608-->
[Vượt ra ngoài tính lồi]{.kicker}

<!--en:ad1e3d46-->
Ngay cả một mạng vô hướng hai trọng số $f(a, b) = (ab - 1)^2$ cũng phá vỡ tính lồi vì phép hợp với một tầng trong không affine vi phạm các quy tắc đóng của ta:

<!--en:5befc1c4-->
- **Tập điểm cực tiểu không lồi:** Các điểm cực tiểu toàn cục tạo thành hyperbol $\{ab = 1\}$. Trung điểm của $(1, 1)$ và $(-1, -1)$ là gốc tọa độ $(0, 0)$, một điểm yên ngựa với $f(0, 0) = 1$ và các trị riêng ma trận Hesse bằng $\pm 2$.

<!--en:4dfbf226-->
- **Đối xứng hoán vị trong mạng sâu:** Hoán vị $m$ nút ẩn của một tầng sinh ra $m!$ vector tham số phân biệt có cùng giá trị mất mát, nhưng trung điểm của chúng lại làm sụp các đặc trưng ẩn và đẩy hàm mất mát tăng lên.

<!--en:7339282e-->
::: {.slide title="Điều kiện Polyak–Łojasiewicz và thiên kiến ngầm"}

<!--en:c74a1608-2-->
[Vượt ra ngoài tính lồi]{.kicker}

<!--en:65b591a7-->
Hãy nhìn lại chứng minh cho tính lồi mạnh: chứng minh đó *chỉ* dùng tính lồi để thiết lập **bất đẳng thức Polyak–Łojasiewicz (PL)**:

<!--en:48dedfb4-->
- **Cảnh quan PL không lồi:** $f(x) = x^2 + 3\sin^2 x$ có $f''(x) \in [-4, 8]$ (không lồi), nhưng vẫn thỏa mãn PL với $\mu \approx 0.1755$ và hội tụ tuyến tính. Các mạng rộng dư tham số thỏa mãn điều kiện PL cục bộ quanh các đa tạp nghiệm cực tiểu nội suy, nơi **thiên kiến ngầm** của bộ tối ưu hóa chọn ra một nghiệm cụ thể (ví dụ: chuẩn $\ell_2$ cực tiểu hoặc lề cực đại).

<!--en:c812d48e-->
::: {.slide title="Kiểm tra khái niệm: tính lồi, tốc độ hội tụ và dưới gradient"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:a36280b3-->
Hãy kiểm tra mức độ nắm vững các phép kiểm tra tính lồi, dưới gradient và tốc độ hội tụ:

<!--en:180ee966-->
1. Xét $f(x) = x\log x$ trên miền $x > 0$. Hàm $f$ có lồi trên $(0, \infty)$ không? Nó có $\mu$-lồi mạnh trên $(0, 1]$ không? Nó có $\mu$-lồi mạnh trên $(0, \infty)$ không?

<!--en:ee1df048-->
2. Dưới vi phân $\partial f(z)$ của mất mát bản lề $f(z) = \max(0, 1 - z)$ tại điểm gãy $z = 1$ là gì?

<!--en:5a73af4e-->
3. Trên $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ với $\eta = 1/L = 10^{-3}$, cần bao nhiêu bước để co nhỏ $f(\mathbf{x}_k) - f^\star$ đi $10^{-6}$ lần theo cận tổng quát $(1 - \mu/L)^k$ so với tốc độ bậc hai chính xác $(1 - \mu/L)^{2k}$?

<!--en:ca5ab381-->
**Đáp án:** **(1)** Vì $f''(x) = 1/x > 0$, hàm $f$ lồi ngặt trên $(0, \infty)$. Trên $(0, 1]$, $f''(x) \ge 1$ nên hàm là $1$-lồi mạnh. Trên $(0, \infty)$, $f''(x) = 1/x \to 0$ khi $x \to \infty$, nên không có hằng số dương $\mu > 0$ nào chặn dưới được $f''(x)$ trên toàn cục. **(2)** Đạo hàm trái là $f'_-(1) = -1$ và đạo hàm phải là $f'_+(1) = 0$, do đó $\partial f(1) = [-1, 0]$. **(3)** Cận tổng quát $(1 - 10^{-3})^k \le 10^{-6}$ cho $k \approx 13{,}815$ bước; phép co bậc hai chính xác $(1 - 10^{-3})^{2k}$ giảm một nửa xuống còn $\approx 6{,}908$ bước (và cỡ bước tối ưu $\eta^\star = 2/(\mu+L)$ giảm thêm một nửa nữa xuống còn $3{,}454$).

<!--en:cb6f66c4-->
::: {.slide title="Tóm tắt: tính lồi và các đảm bảo tối ưu hóa"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:66c27d60-->
| Lớp hàm | Điều kiện toán học xác định | Tính chất điểm cực tiểu | Tốc độ hạ gradient ($\eta = 1/L$) | Ví dụ điển hình |

<!--en:ce0bffd7-->
| **Lồi ($L$-trơn)** | $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$ ($\nabla^2 f \succeq \mathbf{0}$) | Cục bộ = toàn cục; tập điểm cực tiểu lồi | $f(\mathbf{x}_k) - f^\star \le \frac{L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{2k}$ | Bình phương tối thiểu, entropy chéo logistic và softmax |

<!--en:6c5c2cde-->
| **Lồi ngặt** | Bất đẳng thức dây cung/tiếp diện ngặt với $\mathbf{x} \neq \mathbf{y}$ | Nhiều nhất một điểm cực tiểu toàn cục | Dưới tuyến tính nếu $f''(\mathbf{x}^\star) = 0$ (ví dụ: $x^4 \sim 1/k^2$) | $x^4$, $e^x$, phân kỳ KL $D_{\mathrm{KL}}(p \,\|\, q)$ |

<!--en:36cf1f76-->
| **$\mu$-lồi mạnh** | $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I} \succ \mathbf{0}$ ($\kappa = L/\mu$) | Luôn tồn tại duy nhất điểm cực tiểu toàn cục $\mathbf{x}^\star$ | $f(\mathbf{x}_k) - f^\star \le (1 - 1/\kappa)^k(f_0 - f^\star)$ | Mọi mất mát lồi + suy giảm trọng số ridge $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ |

<!--en:9812987c-->
| **Lồi không trơn** | Siêu phẳng nâng đỡ $\mathbf{g} \in \partial f(\mathbf{x})$ | $\mathbf{x}^\star$ tối ưu $\iff \mathbf{0} \in \partial f(\mathbf{x}^\star)$ | $O(1/\sqrt{k})$ với cỡ bước dưới gradient giảm dần | Lượng phạt $\ell_1$ là $\|\mathbf{w}\|_1$, mất mát bản lề SVM |

<!--en:90b66439-->
| **PL không lồi** | $\tfrac12\|\nabla f(\mathbf{x})\|^2 \ge \mu(f(\mathbf{x}) - f^\star)$ | Mọi điểm dừng đều là cực tiểu toàn cục | $f(\mathbf{x}_k) - f^\star \le (1 - \mu/L)^k(f_0 - f^\star)$ | $x^2 + 3\sin^2 x$; mạng rộng nội suy ở phạm vi cục bộ |
