<!--en:572c847e-->
# Đối ngẫu

<!--en:e7119089-->
Khi một bộ giải lặp ngừng cải thiện và báo cáo đã hội tụ, một câu hỏi tự nhiên vẫn còn đó: liệu điểm mà nó trả về có thực sự tối ưu hay không? Đối với hàm lồi không ràng buộc, gradient bằng không sẽ giải quyết câu hỏi này ngay lập tức (:numref:`sec_mdl-convexity`). Tuy nhiên, khi có ràng buộc, điểm tối ưu thường nằm trên biên với gradient khác không (:numref:`sec_mdl-constrained-optimization-duality`), khiến phép kiểm tra đơn giản kia không còn dùng được nữa. Do đó, cả các bộ giải số lẫn các phép chứng minh toán học đều cần một công cụ khác: một cận dưới đáng tin cậy cho giá trị tối ưu. Trong mục này, chúng ta sẽ xây dựng một phương pháp có hệ thống để thiết lập các cận như vậy, đồng thời làm sáng tỏ ý nghĩa thực sự mà các nhân tử Lagrange trong điều kiện KKT đo lường.

<!--en:52215460-->
Để thấy rõ khó khăn này một cách cụ thể, hãy quay lại bài toán gọt chuẩn trong :numref:`subsec_mdl-kkt-conditions`. Ở đó, ta cực tiểu hóa bình phương khoảng cách $\tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$ tới điểm đích $\mathbf{x}_0 = (3, 4)$ trên hình tròn đơn vị $\|\mathbf{x}\| \le 1$, và tìm được điểm tối ưu $\mathbf{x}^\star = (0.6, 0.8)$ với giá trị tối ưu bằng $8$. (Tại đây ta viết $\mathbf{x}_0$ thay cho $\mathbf{y}$, dành ký hiệu $\mathbf{y}$ cho nhãn và cho đối số của liên hợp lồi ở phần sau.) Bây giờ, hãy hình dung một bộ giải lặp dừng lại tại $\mathbf{x} = (0.55, 0.835)$. Điểm này chấp nhận được vì $\|\mathbf{x}\|^2 = 0.9997 \le 1$, và đạt giá trị hàm mục tiêu là $8.01$. Làm sao ta biết được $8.01$ đã gần tối ưu, hay vẫn còn một điểm nào khác trong hình tròn đạt tới giá trị $7$? Gradient tại điểm tối ưu thực sự là $(-2.4, -3.2)$, hoàn toàn không gần không, trong khi hình tròn chứa vô số điểm nên việc kiểm tra từng điểm một là điều bất khả thi.

<!--en:777003f0-->
Ý tưởng cốt lõi là gộp ràng buộc vào trong hàm mục tiêu. Hãy cộng thêm một bội không âm $\lambda \ge 0$ của hàm ràng buộc $\tfrac12(\|\mathbf{x}\|^2 - 1)$ vào hàm mục tiêu. Tại mọi điểm chấp nhận được, số hạng cộng thêm này đều không dương, nên việc cực tiểu hóa hàm mục tiêu đã biến đổi trên *toàn bộ* không gian $\mathbb{R}^2$ chắc chắn mang lại một giá trị không lớn hơn giá trị tối ưu có ràng buộc. Nhờ đó, mỗi cách chọn $\lambda \ge 0$ sẽ sinh ra một cận dưới thông qua bài toán cực tiểu hóa không ràng buộc, và $\lambda = 4$ cho ta cận dưới bằng $8$ – chứng minh ngay lập tức rằng giá trị $8.01$ của bộ giải chỉ lệch tối đa $0.01$ so với mức tối ưu. Việc tìm kiếm cận dưới chặt nhất như vậy xác định nên một bài toán tối ưu hóa song hành, gọi là *bài toán đối ngẫu*. Đáng chú ý là bài toán đối ngẫu luôn lồi, ngay cả khi bài toán ban đầu không lồi. Đối với một bài toán lồi có điểm chấp nhận được nghiêm ngặt, giá trị tối ưu đối ngẫu khớp chính xác với giá trị tối ưu có ràng buộc, và các nhân tử tối ưu cho ta biết giá trị tối ưu cải thiện nhanh đến mức nào khi từng ràng buộc được nới lỏng.

<!--en:5ccb2b35-->
Dưới đây, trước hết chúng ta dùng ý tưởng chặn dưới này để chứng minh tính tối ưu cho bài toán gọt chuẩn và phát biểu tính chất *đối ngẫu yếu*, một lập luận chỉ vỏn vẹn hai dòng đúng cho mọi bài toán tối ưu hóa. Tiếp đến, ta thiết lập tính chất *đối ngẫu mạnh* cho các bài toán lồi – phép chứng minh chứa bước hình học tinh tế duy nhất trong mục này – rồi diễn giải các nhân tử tối ưu như những *giá bóng*, qua đó kết nối trực tiếp suy giảm trọng số với các ràng buộc chuẩn. Sau khi giới thiệu *liên hợp lồi* như một công cụ thuận tiện để tính đối ngẫu của các bài toán ràng buộc tuyến tính (phần này có thể đọc lướt trong lần đọc đầu tiên), ta phân tích chi tiết ba ví dụ điển hình: máy vector hỗ trợ, bài toán phân bổ công suất kiểu rót nước và một bài toán không lồi có cận đối ngẫu tốt nhất vẫn nhỏ hơn nghiêm ngặt so với giá trị tối ưu thực. Mọi phép tính đều đủ gọn để thực hiện bằng NumPy, và `d2l` sẽ đảm nhiệm việc vẽ đồ thị.

<!--en:40c031e5-->
## Bài toán đối ngẫu

<!--en:e47938fc-->
Mục tiêu đầu tiên của chúng ta là chứng minh không có điểm chấp nhận được nào của bài toán gọt chuẩn đạt giá trị nhỏ hơn $8$, mà không phải kiểm tra từng điểm chấp nhận được một. Mọi cận dưới trong mục này đều dựa trên một nhận xét sơ cấp duy nhất: tại bất kỳ điểm chấp nhận được nào, mọi hàm ràng buộc bất đẳng thức đều không dương.

<!--en:67511456-->
### Cận dưới từ một nhân tử

<!--en:57d90043-->
Hãy nhắc lại bài toán gọt chuẩn: cực tiểu hóa $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$ với $\mathbf{x}_0 = (3, 4)$, thỏa mãn ràng buộc $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$. Đưa thừa số $\tfrac12$ vào hàm $g$ đơn giản giúp gradient của nó bằng đúng $\mathbf{x}$. Từ điều kiện KKT, ta đã biết nghiệm của bài toán: $\mathbf{x}^\star = \mathbf{x}_0 / \|\mathbf{x}_0\| = (0.6, 0.8)$ với giá trị tối ưu $p^\star = \tfrac12(5 - 1)^2 = 8$ và nhân tử tối ưu $\lambda^\star = 4$, được xác định bởi điều kiện dừng $\nabla f(\mathbf{x}^\star) + \lambda^\star \mathbf{x}^\star = (-2.4, -3.2) + 4\,(0.6, 0.8) = \mathbf{0}$.

<!--en:0bb19240-->
Bây giờ, hãy chọn bất kỳ nhân tử $\lambda \ge 0$ và bất kỳ điểm chấp nhận được $\mathbf{x}$ nào. Vì $g(\mathbf{x}) \le 0$ và $\lambda \ge 0$, tích $\lambda g(\mathbf{x})$ không dương, nghĩa là $f(\mathbf{x}) + \lambda g(\mathbf{x}) \le f(\mathbf{x})$. Việc cực tiểu hóa vế trái trên toàn bộ $\mathbb{R}^2$ chỉ có thể làm giá trị nhỏ đi thêm, do đó giá trị cực tiểu không ràng buộc này không vượt quá $f(\mathbf{x})$. Vì bất đẳng thức trên đúng với mọi điểm chấp nhận được $\mathbf{x}$, nên nó cũng đúng với điểm chấp nhận được tốt nhất $\mathbf{x}$:

<!--en:12379109-->
Hãy tính tường minh vế trái. Hàm đang được cực tiểu hóa chính là hàm Lagrange $\mathcal{L}(\mathbf{x}, \lambda) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2 + \tfrac\lambda2(\|\mathbf{x}\|^2 - 1)$. Với mọi $\lambda \ge 0$, đây là một hàm bậc hai lồi theo $\mathbf{x}$ có ma trận Hesse bằng $(1 + \lambda)\mathbf{I}$, nên điểm cực tiểu duy nhất của nó xuất hiện tại nơi gradient $(\mathbf{x} - \mathbf{x}_0) + \lambda \mathbf{x}$ triệt tiêu: $\mathbf{x}(\lambda) = \mathbf{x}_0 / (1 + \lambda)$. Khi tăng $\lambda$, điểm $\mathbf{x}_0$ bị co mạnh hơn về phía gốc tọa độ. Thay $\mathbf{x}(\lambda)$ ngược trở lại hàm Lagrange – sử dụng $\mathbf{x}(\lambda) - \mathbf{x}_0 = -\lambda\mathbf{x}_0 / (1 + \lambda)$ và $\|\mathbf{x}_0\|^2 = 25$ – ta được $\tfrac12\|\mathbf{x}(\lambda) - \mathbf{x}_0\|^2 = \tfrac{25}{2}\lambda^2/(1+\lambda)^2$ và $\tfrac\lambda2\|\mathbf{x}(\lambda)\|^2 = \tfrac{25}{2}\lambda/(1+\lambda)^2$. Cộng hai phân thức này sẽ giản ước được một thừa số $(1 + \lambda)$, để lại giá trị cực tiểu dưới dạng một hàm đơn giản theo $\lambda$:

<!--en:8ea99047-->
Hai số hạng kéo theo hai chiều ngược nhau. Khi $\lambda$ tăng, số hạng thứ nhất tiến dần lên $12.5$, trong khi số hạng thứ hai – xuất phát từ hằng số $-\tfrac12$ bên trong hàm $g$ – giảm tuyến tính không giới hạn. Cận dưới chặt nhất nằm tại nơi hai tác động này cân bằng nhau.

<!--en:bf076653-->
Thay thử vài con số sẽ thấy rõ sự cân bằng này: $q(0) = 0$, $q(1) = 5.75$, $q(2) = 7.33$, $q(3) = 7.875$, $q(4) = 8$, $q(5) = 7.92$ và $q(8) = 7.11$. Từng giá trị nêu trên đều là một cận dưới hợp lệ của $p^\star$. Lấy đạo hàm cho ta $q'(\lambda) = \tfrac{25}{2(1 + \lambda)^2} - \tfrac12$, triệt tiêu khi $(1 + \lambda)^2 = 25$, tức $\lambda = 4$. Vì $q''(\lambda) = -25/(1 + \lambda)^3 < 0$, nên $\lambda = 4$ là điểm cực đại duy nhất, đạt giá trị $q(4) = 10 - 2 = 8 = p^\star$. Cận dưới tốt nhất bằng đúng giá trị tối ưu thực sự, và nhân tử đạt được cận đó chính là nhân tử KKT. Điều này chứng nhận rằng giá trị $8.01$ của bộ giải nằm trong phạm vi $0.01$ quanh mức tối ưu; thậm chí một dự đoán chưa tối ưu như $\lambda = 3$ cũng đã chứng nhận được sai lệch không quá $0.135$.

<!--en:f09aa88d-->
Tại sao $\lambda = 4$ lại chạm đúng giá trị tối ưu? Hãy quan sát giá trị hàm ràng buộc tại điểm cực tiểu của hàm Lagrange: $g(\mathbf{x}(\lambda)) = \tfrac12\bigl(25/(1 + \lambda)^2 - 1\bigr)$. Khi $\lambda < 4$, nhân tử còn quá yếu để kéo điểm cực tiểu vào bên trong hình tròn đơn vị (chẳng hạn, $\mathbf{x}(1) = (1.5, 2)$ có chuẩn bằng $2.5$), nên $g(\mathbf{x}(\lambda)) > 0$ và cận thu được phản ánh một điểm không chấp nhận được. Khi $\lambda > 4$, nhân tử lại kéo điểm cực tiểu lùi quá sâu vào bên trong (chẳng hạn, $\mathbf{x}(8)$ có chuẩn bằng $\tfrac59$), khiến $\lambda g(\mathbf{x}(\lambda)) < 0$ kéo tụt giá trị cận xuống. Ngay tại $\lambda = 4$, điểm cực tiểu $\mathbf{x}(4) = (0.6, 0.8)$ nằm đúng trên đường tròn biên, số hạng phạt $\lambda g(\mathbf{x}(\lambda))$ triệt tiêu và giá trị cận trùng khớp với giá trị hàm mục tiêu tại một điểm chấp nhận được.

<!--en:ff322069-->
Hãy vẽ đồ thị $q(\lambda)$ cùng với $p^\star$ trên một lưới giá trị của $\lambda$ để quan sát hành vi của các cận này.

<!--en:820973a4-->
Đường cong thu được là hàm lõm và luôn nằm dưới đường thẳng nằm ngang $p^\star = 8$, chỉ tiếp xúc duy nhất một lần tại $\lambda = 4$. Đáng ngạc nhiên là tính lõm ở đây không hề phụ thuộc vào hình học của hình tròn: như ta sẽ chứng minh ngay sau đây, hàm đối ngẫu luôn lõm đối với *mọi* bài toán tối ưu hóa.

<!--en:0f078303-->
### Hàm đối ngẫu Lagrange

<!--en:dc07b7a5-->
Không có chi tiết nào trong lập luận chặn dưới ở trên phụ thuộc riêng vào bài toán gọt chuẩn. Hãy áp dụng cùng cách dựng đó cho bài toán tối ưu có ràng buộc tổng quát từ :numref:`subsec_mdl-kkt-conditions`,

<!--en:8fc1451c-->
với giá trị tối ưu $p^\star$, được định nghĩa là cận dưới đúng (infimum) của $f$ trên mọi điểm chấp nhận được (quy ước $p^\star = +\infty$ nếu không tồn tại điểm chấp nhận được nào). Ở đây $\mathcal{D}$ là miền xác định chung của $f$ và tất cả các hàm ràng buộc; thông thường nó chính là $\mathbb{R}^n$, trừ khi ta giữ lại một tập hợp làm ràng buộc cứng, như ta sẽ làm với đoạn $[0, 1]$ trong ví dụ về khoảng cách đối ngẫu ở cuối mục này. Hàm Lagrange đưa vào một nhân tử cho mỗi ràng buộc,

<!--en:593d2a74-->
với $\lambda_i \ge 0$ cho các ràng buộc bất đẳng thức và $\nu_j \in \mathbb{R}$ không hạn chế dấu cho các ràng buộc đẳng thức. Ta viết $\boldsymbol{\lambda} \succeq 0$ để chỉ $\lambda_i \ge 0$ với mọi tọa độ $i$.

<!--en:d1c47070-->
Cực tiểu hóa hàm Lagrange theo $\mathbf{x}$ với các nhân tử cố định biến cách dựng cận dưới của ta thành một hàm theo $(\boldsymbol{\lambda}, \boldsymbol{\nu})$. **Hàm đối ngẫu Lagrange** được định nghĩa là

<!--en:49672262-->
Diễn đạt bằng lời, $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ đặt câu hỏi hàm $f$ có thể xuống thấp tới mức nào một khi ta bỏ đi các ràng buộc cứng và thay chúng bằng các số hạng phạt tuyến tính có trọng số $\boldsymbol{\lambda}$ và $\boldsymbol{\nu}$. Đối với bài toán gọt chuẩn, phép tính này dẫn tới :eqref:`eq_mdl-opt-ball-dual`. Trong trường hợp tổng quát, cận dưới đúng không nhất thiết đạt được tại một điểm hữu hạn, và thậm chí có thể bằng $-\infty$. Chẳng hạn, giả sử ta cực tiểu hóa $x$ với ràng buộc $-x \le 0$: hàm Lagrange $(1 - \lambda)x$ không bị chặn dưới trừ khi $\lambda = 1$, nên $q(1) = 0$ và $q(\lambda) = -\infty$ với mọi $\lambda$ khác. Một cận dưới bằng $-\infty$ tuy đúng một cách tầm thường nhưng hoàn toàn vô dụng. Tập hợp các nhân tử mà tại đó $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) > -\infty$ được gọi là *miền hữu hiệu* của $q$; khi ta thiết lập bài toán đối ngẫu của máy vector hỗ trợ ở phần dưới, hạn chế miền ngầm định này sẽ lộ diện thành một ràng buộc đẳng thức tường minh.

<!--en:1eca180d-->
Hai tính chất nền tảng của $q$ luôn nghiệm đúng mà không cần bất kỳ giả thiết nào trên $f$, $g_i$ hay $h_j$ – kể cả tính lồi hay tính khả vi.

<!--en:f61675fa-->
**Mệnh đề (hàm đối ngẫu là hàm lõm).** *Với mọi bài toán gốc, hàm $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ trong :eqref:`eq_mdl-opt-dual-function` là hàm lõm.*

<!--en:a6b2ddff-->
**Chứng minh.** Cố định một điểm $\mathbf{x} \in \mathcal{D}$ bất kỳ. Vì các nhân tử đi vào $\mathcal{L}$ một cách tuyến tính, ánh xạ $(\boldsymbol{\lambda}, \boldsymbol{\nu}) \mapsto \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$ là hàm affine. Hàm đối ngẫu $q$ là cận dưới đúng theo từng điểm của họ các hàm affine này. Do đó, **dưới đồ thị** của nó – tức tập hợp các điểm nằm trên hoặc phía dưới đồ thị hàm số – là giao của các nửa không gian nằm phía dưới những hàm affine đó. Vì giao của một họ bất kỳ các tập lồi luôn là tập lồi, nên $q$ là hàm lõm. $\blacksquare$

<!--en:b449d6fc-->
:numref:`fig_mdl-opt-dual-envelope` minh họa cách dựng này cho bài toán gọt chuẩn. Mỗi đường nét đứt biểu diễn hàm Lagrange ứng với một điểm $\mathbf{x}$ cố định xem như hàm theo $\lambda$, còn $q$ là đường cong nằm phía dưới tất cả các đường thẳng đó. Hàm mục tiêu của bài toán gọt chuẩn tình cờ là hàm lồi, nhưng lập luận trên không hề dùng đến tính chất ấy: hình bao dưới của các đường thẳng luôn là hàm lõm bất kể $f$ và $g$ có hình dạng ra sao.

<!--en:8dd7c903-->
![Hàm đối ngẫu của bài toán gọt chuẩn dưới dạng hình bao dưới. Mỗi điểm $\mathbf{x}$ cố định đóng góp một đường thẳng $\lambda \mapsto \mathcal{L}(\mathbf{x}, \lambda)$ (nét đứt), và $q(\lambda)$ là giá trị thấp nhất mà các đường thẳng này nhận tại $\lambda$. Các đường thẳng được vẽ ứng với những điểm cực tiểu $\mathbf{x}(\lambda) = \mathbf{x}_0/(1+\lambda)$ tại một số giá trị của $\lambda$, và mỗi đường tiếp xúc với $q$ tại đúng giá trị $\lambda$ tương ứng (các chấm tròn). Đường thẳng ứng với $\mathbf{x}^\star = \mathbf{x}(4)$ nằm ngang vì $g(\mathbf{x}^\star) = 0$; nó tiếp xúc với $q$ tại điểm cực đại $d^\star = q(4) = p^\star = 8$.](../img/mdl-opt-dual-envelope.svg)

<!--en:4cc68c5a-->
**Mệnh đề (đối ngẫu yếu).** *Nếu $\mathbf{x}$ chấp nhận được và $\boldsymbol{\lambda} \succeq 0$, thì $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le f(\mathbf{x})$. Hệ quả là,*

<!--en:480fe1c0-->
**Chứng minh.** Với mọi điểm chấp nhận được $\mathbf{x}$ và mọi $\boldsymbol{\lambda} \succeq 0$, ta có $\lambda_i g_i(\mathbf{x}) \le 0$ (vì $\lambda_i \ge 0$ và $g_i(\mathbf{x}) \le 0$) cũng như $\nu_j h_j(\mathbf{x}) = 0$. Do đó,

<!--en:1bcd02d2-->
Lấy cận trên đúng (supremum) theo $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ với $\boldsymbol{\lambda} \succeq 0$ ở vế trái và cận dưới đúng theo mọi $\mathbf{x}$ chấp nhận được ở vế phải sẽ cho ta :eqref:`eq_mdl-opt-weak-duality`. $\blacksquare$

<!--en:21660043-->
Đối ngẫu yếu chính là bất đẳng thức hai dòng đã biến mọi giá trị $q(\lambda)$ trong bài toán gọt chuẩn thành một cận dưới có chứng nhận. Đây cũng chính là cơ chế đứng sau điều kiện đủ KKT trong :numref:`subsec_mdl-kkt-conditions`, nơi việc tính cùng chuỗi bất đẳng thức ấy tại các nhân tử KKT làm cho cả hai dấu bất đẳng thức trở thành dấu bằng thông qua điều kiện độ bù lỏng.

<!--en:569722bc-->
Bài toán cực đại hóa $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ theo $\boldsymbol{\lambda} \succeq 0$ và $\boldsymbol{\nu}$ được gọi là **bài toán đối ngẫu**. Vì đây là bài toán cực đại hóa một hàm lõm trên một tập lồi, nên bài toán đối ngẫu *luôn* là bài toán tối ưu lồi, ngay cả khi bài toán gốc phi lồi phức tạp đến đâu. Giá trị tối ưu $d^\star$ của nó là cận dưới chặt nhất mà phép dựng này có thể cung cấp, và mọi cặp $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ chấp nhận được đối ngẫu đều cho một cận dưới hợp lệ. Hiệu không âm $p^\star - d^\star \ge 0$ được gọi là **khoảng cách đối ngẫu**. Đối với bài toán gọt chuẩn, khoảng cách này bằng không, trong khi ví dụ minh họa cuối cùng của chúng ta sẽ chỉ ra một khoảng cách dương nghiêm ngặt. Câu hỏi tự nhiên tiếp theo là khi nào ta có thể đảm bảo trước rằng khoảng cách đối ngẫu triệt tiêu.

<!--en:8d7df980-->
## Đối ngẫu mạnh

<!--en:3c57ca05-->
Trong bài toán gọt chuẩn, cận đối ngẫu tốt nhất khớp chính xác với giá trị tối ưu gốc. Tuy nhiên, đối với bài toán không lồi, cận đối ngẫu có thể hụt hơn một khoảng dương nghiêm ngặt và chỉ chứng nhận được một phần đáp số. May mắn thay, chỉ hai điều kiện nhẹ nhàng – tính lồi và sự tồn tại của một điểm chấp nhận được nghiêm ngặt duy nhất – đã đủ để khép kín khoảng cách đó. Một góc nhìn hình học đơn giản về tập các cặp giá trị ràng buộc và hàm mục tiêu có thể đạt tới sẽ cho thấy vì sao cần cả hai điều kiện này.

<!--en:9ad8f1db-->
### Điều kiện Slater

<!--en:ca1f9704-->
**Mệnh đề (điều kiện Slater suy ra đối ngẫu mạnh).** *Giả sử bài toán là lồi ($f$ cùng mọi $g_i$ đều lồi, mọi $h_j$ đều affine) và thỏa mãn điều kiện Slater (:numref:`subsec_mdl-constraint-qualifications`): tồn tại một điểm chấp nhận được $\bar{\mathbf{x}}$ nằm trong phần trong tương đối của $\mathcal{D}$ sao cho $g_i(\bar{\mathbf{x}}) < 0$ với mọi ràng buộc bất đẳng thức $g_i$ không affine. Khi đó $d^\star = p^\star$, và bất cứ khi nào $p^\star$ hữu hạn thì cực trị đối ngẫu đạt được.*

<!--en:82193ac2-->
Đây chính là điều kiện chính quy ràng buộc đã được giới thiệu cho các bài toán lồi trong :numref:`subsec_mdl-kkt-conditions`: phải có ít nhất một điểm nằm hẳn bên trong mọi ràng buộc bất đẳng thức cong. (Xem :citet:`Boyd.Vandenberghe.2004`, mục 5.3.2 để biết chứng minh đầy đủ trong không gian nhiều chiều.) Bài toán gọt chuẩn thỏa mãn điều kiện Slater một cách dễ dàng: cả $f$ và $g$ đều lồi, và gốc tọa độ $\mathbf{0}$ thỏa mãn $g(\mathbf{0}) = -\tfrac12 < 0$. Nhờ vậy, đẳng thức $q(4) = p^\star$ đã được bảo đảm ngay từ trước khi ta tính bất kỳ đạo hàm nào.

<!--en:5b53975c-->
Để hiểu *tại sao* tính lồi và tính chấp nhận được nghiêm ngặt lại khép kín khoảng cách đối ngẫu, hãy xét bài toán chỉ có một ràng buộc bất đẳng thức $g(\mathbf{x}) \le 0$. Ánh xạ mỗi điểm $\mathbf{x} \in \mathcal{D}$ sang cặp $(g(\mathbf{x}), f(\mathbf{x}))$ gồm giá trị ràng buộc và giá trị hàm mục tiêu của nó, rồi thu thập tất cả các điểm nằm phía trên và bên phải những cặp này:

<!--en:13a2b897-->
Trong mặt phẳng $(u, t)$ này, các điểm chấp nhận được tương ứng với $u \le 0$, nên giá trị tối ưu gốc $p^\star$ đơn giản là độ cao $t$ thấp nhất mà tập $\mathcal{A}$ chạm tới trên trục tung $u = 0$. Bây giờ, hãy cố định $\lambda \ge 0$. Trên mọi cặp $(u, t)$ do một điểm $\mathbf{x}$ cho trước đóng góp, hàm tuyến tính $t + \lambda u$ đạt cực tiểu tại $(g(\mathbf{x}), f(\mathbf{x}))$, nên $q(\lambda) = \inf_{(u, t) \in \mathcal{A}} (t + \lambda u)$. Về mặt hình học, ta lấy một đường thẳng $t + \lambda u = c$ có hệ số góc $-\lambda$ và đẩy nó từ dưới lên cho đến khi vừa chạm và tựa vào $\mathcal{A}$; tung độ gốc của nó trên trục đứng $u = 0$ chính là $q(\lambda)$. Vì toàn bộ tập $\mathcal{A}$ nằm trên hoặc phía trên đường thẳng tựa này, nên tung độ gốc $q(\lambda)$ không bao giờ vượt quá $p^\star$. Đây chính là hình ảnh trực quan của đối ngẫu yếu (:numref:`fig_mdl-opt-primal-dual-gap`).

<!--en:63c7230c-->
![Hình học đường thẳng tựa của tính đối ngẫu. Mỗi điểm $\mathbf{x}$ ánh xạ sang $(g(\mathbf{x}),f(\mathbf{x}))$; miền tô đậm $\mathcal{A}$ chứa các cặp này cùng mọi điểm nằm phía trên và bên phải chúng. Việc tính hàm đối ngẫu tại $\lambda$ tương ứng với đẩy một đường thẳng có hệ số góc $-\lambda$ lên cho đến khi nó tựa vào $\mathcal{A}$ từ phía dưới, và tung độ gốc tại $u=0$ là $q(\lambda)$. (a) Bài toán gọt chuẩn: $\mathcal{A}$ lồi và $\mathbf{0}$ chấp nhận được nghiêm ngặt, nên đường thẳng tựa tối ưu tiếp xúc tại $(0,p^\star)$ với hệ số góc $-4$, cho $d^\star=p^\star=8$. (b) Cực tiểu hóa $-x^2$ trên $[0,1]$ với ràng buộc $x\le\tfrac12$: $\mathcal{A}$ không lồi, nên đường thẳng tựa cao nhất vẫn đi qua hẳn phía dưới $(0,p^\star)$, để lại $d^\star=-\tfrac12<-\tfrac14=p^\star$.](../img/mdl-opt-primal-dual-gap.svg)

<!--en:fd143e5f-->
Với bức tranh hình học này, phép chứng minh đối ngẫu mạnh cho trường hợp một ràng buộc bất đẳng thức trở nên hết sức sáng tỏ.

<!--en:84ceb212-->
**Chứng minh (một ràng buộc bất đẳng thức với $g(\bar{\mathbf{x}}) < 0$, $p^\star$ hữu hạn).** Trước hết, tập $\mathcal{A}$ là tập lồi. Lấy hai điểm bất kỳ $(u_1, t_1)$ và $(u_2, t_2)$ thuộc $\mathcal{A}$, lần lượt ứng với $\mathbf{x}_1$ và $\mathbf{x}_2$, cùng $\theta \in [0, 1]$ bất kỳ. Do tính lồi của $g$, điểm tổ hợp $\mathbf{x}_\theta = \theta\mathbf{x}_1 + (1 - \theta)\mathbf{x}_2$ thỏa mãn $g(\mathbf{x}_\theta) \le \theta g(\mathbf{x}_1) + (1 - \theta) g(\mathbf{x}_2) \le \theta u_1 + (1 - \theta) u_2$, và bất đẳng thức tương tự cũng đúng cho $f$. Do đó tổ hợp lồi của $(u_1, t_1)$ và $(u_2, t_2)$ thuộc $\mathcal{A}$.

<!--en:1b9651b0-->
Thứ hai, điểm $(0, p^\star)$ nằm trên biên của $\mathcal{A}$: nó là giới hạn của các điểm trong $\mathcal{A}$, trong khi $(0, p^\star - \varepsilon) \notin \mathcal{A}$ với mọi $\varepsilon > 0$. Mọi điểm biên của một tập lồi đều nhận một đường thẳng tựa: tồn tại vector khác không $(\lambda, \gamma) \neq (0, 0)$ sao cho $\gamma t + \lambda u \ge \gamma p^\star$ với mọi $(u, t) \in \mathcal{A}$ (:citet:`Boyd.Vandenberghe.2004`, mục 2.5.2; đây cũng chính là tính chất hình học sinh ra dưới vi phân trong :numref:`sec_mdl-convexity`). Vì $\mathcal{A}$ mở rộng vô hạn lên phía trên và sang bên phải, ta buộc phải có $\gamma \ge 0$ và $\lambda \ge 0$.

<!--en:c053643c-->
Liệu $\gamma = 0$ có thể xảy ra không? Nếu vậy, đường thẳng tựa sẽ thẳng đứng và $\lambda > 0$, kéo theo $\lambda u \ge 0$ (và do đó $u \ge 0$) trên toàn bộ $\mathcal{A}$. Điều này mâu thuẫn với điểm chấp nhận được nghiêm ngặt $\bar{\mathbf{x}}$, vốn đóng góp giá trị $u = g(\bar{\mathbf{x}}) < 0$. Bởi vậy $\gamma > 0$. Chia hai vế cho $\gamma$ ta được $t + (\lambda/\gamma)\,u \ge p^\star$ với mọi $(u, t) \in \mathcal{A}$, nghĩa là $q(\lambda/\gamma) \ge p^\star$. Kết hợp với đối ngẫu yếu, ta thu được $q(\lambda/\gamma) = p^\star$: cực trị đối ngẫu đạt được và bằng đúng $p^\star$. $\blacksquare$

<!--en:50f6400b-->
Hãy lưu ý cách hai giả thiết tách bạch rất rạch ròi trong phép chứng minh. Tính lồi được dùng đúng một lần để đảm bảo $\mathcal{A}$ lồi nhằm tồn tại đường thẳng tựa tại $(0, p^\star)$. Điều kiện Slater cũng được dùng đúng một lần để ngăn đường thẳng tựa đó thẳng đứng – tình huống ứng với nhân tử tiến ra vô cùng. Trong phần (a) của :numref:`fig_mdl-opt-primal-dual-gap`, đối với bài toán gọt chuẩn, một điểm có chuẩn $\|\mathbf{x}\| = r$ đạt giá trị mục tiêu nhỏ nhất là $\tfrac12(5 - r)^2$ và giá trị ràng buộc $u = \tfrac12(r^2 - 1)$, nên biên dưới của $\mathcal{A}$ là đường cong $t = \tfrac12\bigl(5 - \sqrt{1 + 2u}\bigr)^2$. Hệ số góc của nó tại $u = 0$ bằng $-4$, khớp với đường thẳng tựa tối ưu có hệ số góc $-\lambda^\star = -4$. Phần (b) hé lộ trước ví dụ không lồi ở cuối mục này: tại đó $\mathcal{A}$ uốn cong theo chiều ngược lại, nên mọi đường thẳng nằm dưới $\mathcal{A}$ đều đi qua hẳn phía dưới điểm $(0, p^\star)$.

<!--en:fc55be48-->
### Điểm yên ngựa

<!--en:5d43e006-->
Đối ngẫu mạnh cũng có thể được phát biểu lại thuần túy theo hàm Lagrange mà không cần nhắc tới hàm đối ngẫu. Nhận xét rằng ta có thể viết lại bài toán gốc thành một bài toán cực tiểu – cực đại (min–max): với mọi $\mathbf{x} \in \mathcal{D}$,

<!--en:66d24b5c-->
Nếu $\mathbf{x}$ vi phạm bất kỳ ràng buộc nào, ta có thể phóng đại nhân tử tương ứng để đẩy $\mathcal{L}$ ra $+\infty$; còn nếu $\mathbf{x}$ chấp nhận được, cách tốt nhất mà các nhân tử có thể làm là đặt $\lambda_i = 0$ trên mọi ràng buộc lỏng, chỉ để lại $f(\mathbf{x})$. Hệ quả là $p^\star = \inf_{\mathbf{x}} \sup_{\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu}} \mathcal{L}$, trong khi theo định nghĩa $d^\star = \sup_{\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu}} \inf_{\mathbf{x}} \mathcal{L}$. Đối ngẫu yếu đơn giản là bất đẳng thức phổ quát $\sup \inf \le \inf \sup$ vốn đúng cho mọi hàm hai biến. Đối ngẫu mạnh khẳng định rằng ta có thể hoán đổi thứ tự lấy cực tiểu và cực đại mà không làm thay đổi giá trị. Khi cả hai cực trị đều đạt được, khả năng hoán đổi này tương đương với sự tồn tại điểm yên ngựa của hàm Lagrange.

<!--en:165d5173-->
**Mệnh đề (đối ngẫu mạnh tương đương điểm yên ngựa).** *Giả sử đối ngẫu mạnh nghiệm đúng và cả hai cực trị đều đạt được tại nghiệm tối ưu gốc $\mathbf{x}^\star$ và nghiệm tối ưu đối ngẫu $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$. Khi đó $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ là một* **điểm yên ngựa** *của hàm Lagrange: với mọi $\mathbf{x} \in \mathcal{D}$, mọi $\boldsymbol{\lambda} \succeq 0$ và mọi $\boldsymbol{\nu}$,*

<!--en:37ec584e-->
*Ngược lại, bất kỳ điểm yên ngựa nào của $\mathcal{L}$ trên $\mathbf{x} \in \mathcal{D}$ và $(\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu})$ cũng đều khép kín khoảng cách đối ngẫu, với giá trị yên ngựa bằng $p^\star = d^\star$.*

<!--en:b00567e3-->
**Chứng minh.** Theo định nghĩa của hàm $q$ và tính chất đối ngẫu yếu,

<!--en:c316cfea-->
trong đó bất đẳng thức cuối cùng đúng vì $\lambda_i^\star \ge 0$ và $g_i(\mathbf{x}^\star) \le 0$ làm cho mọi số hạng phạt đều không dương. Đối ngẫu mạnh ($d^\star = p^\star$) buộc mọi dấu bất đẳng thức trong chuỗi này phải trở thành dấu bằng. Dấu bằng ở bên trái có nghĩa là $\mathbf{x}^\star$ cực tiểu hóa $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$, cho ta bất đẳng thức vế phải của :eqref:`eq_mdl-opt-saddle-point`. Dấu bằng ở bên phải buộc $\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$, chính là điều kiện độ bù lỏng. Do đó, với mọi $\boldsymbol{\lambda} \succeq 0$ và $\boldsymbol{\nu}$, ta có $\mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu})
= f(\mathbf{x}^\star) + \sum_i \lambda_i g_i(\mathbf{x}^\star)
\le f(\mathbf{x}^\star)
= \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$, cho ta bất đẳng thức vế trái của :eqref:`eq_mdl-opt-saddle-point`.

<!--en:22beb46f-->
Ngược lại, nếu $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ là điểm yên ngựa thì

<!--en:8b6455d8-->
suy ra $p^\star \le d^\star$. Đối ngẫu yếu cung cấp chiều bất đẳng thức ngược lại, vậy $p^\star = d^\star$. $\blacksquare$

<!--en:6b69060b-->
Trong ví dụ gọt chuẩn của chúng ta, điểm yên ngựa là $(\mathbf{x}^\star, \lambda^\star) = ((0.6, 0.8), 4)$: việc làm lệch $\mathbf{x}$ khỏi $\mathbf{x}^\star$ làm tăng $\mathcal{L}(\cdot, 4)$, trong khi thay đổi $\lambda$ vẫn giữ $\mathcal{L}(\mathbf{x}^\star, \lambda) = 8$ nằm phẳng vì $g(\mathbf{x}^\star) = 0$.

<!--en:ec0ee7dc-->
Đối ngẫu mạnh mang lại ba lợi ích thiết thực:

<!--en:a38b5087-->
- *Bài toán đối ngẫu có thể đơn giản hơn hoặc nhỏ gọn hơn bài toán gốc.* Bài toán đối ngẫu của máy vector hỗ trợ chỉ có một biến cho mỗi điểm dữ liệu với các ràng buộc dấu đơn giản và tối đa một ràng buộc đẳng thức; bài toán đối ngẫu của hồi quy ridge trong Bài tập :exref:`ex_mdl-lagrangian-duality-ridge-dual` rút gọn về một hệ phương trình tuyến tính có kích thước bằng số lượng mẫu thay vì số chiều đặc trưng.

<!--en:ea7c6fd1-->
- *Mỗi điểm đối ngẫu cung cấp một tiêu chuẩn dừng.* Với mọi điểm chấp nhận được gốc $\mathbf{x}$ và mọi cặp chấp nhận được đối ngẫu $(\boldsymbol{\lambda}, \boldsymbol{\nu})$, độ chênh lệch $f(\mathbf{x}) - q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ chặn trên khoảng cách từ $f(\mathbf{x})$ tới $p^\star$.

<!--en:a84c9e43-->
- *Nghiệm đối ngẫu giúp khôi phục nghiệm gốc.* Theo :eqref:`eq_mdl-opt-saddle-point`, điểm $\mathbf{x}^\star$ *nằm trong số* các điểm cực tiểu hóa $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$. Khi điểm cực tiểu đó là duy nhất (chẳng hạn khi $f$ lồi ngặt), nó lập tức cho ta $\mathbf{x}^\star$, giống như trong bài toán gọt chuẩn với $\mathbf{x}(4) = \mathbf{x}_0 / 5 = \mathbf{x}^\star$. Khi điểm cực tiểu không duy nhất, điều kiện chấp nhận được cùng độ bù lỏng sẽ lọc ra $\mathbf{x}^\star$ từ tập điểm cực tiểu đó. Trong quy hoạch tuyến tính, hàm $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star)$ phẳng theo $\mathbf{x}$; còn trong mô hình SVM có hệ số dịch không bị phạt dưới đây, việc cực tiểu hóa hàm Lagrange chưa xác định được hệ số dịch, và điều kiện độ bù lỏng sẽ ấn định giá trị của nó.

<!--en:a4c21721-->
Mệnh đề điểm yên ngựa cũng giải quyết trọn vẹn tính cần của điều kiện KKT – vốn đã được chứng minh là điều kiện đủ cho bài toán lồi trong :numref:`subsec_mdl-kkt-conditions`. Giả sử một bài toán lồi có các hàm khả vi $f$, $g_i$ và $h_j$ trên $\mathcal{D} = \mathbb{R}^n$ thỏa mãn điều kiện Slater và đạt cực trị tại $\mathbf{x}^\star$. Khi đó đối ngẫu mạnh nghiệm đúng với nghiệm tối ưu đối ngẫu đạt được tại $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$. Vì $\mathbf{x}^\star$ cực tiểu hóa $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ trên toàn bộ $\mathbb{R}^n$, gradient $\nabla_{\mathbf{x}} \mathcal{L}$ triệt tiêu tại đó, đồng thời điều kiện độ bù lỏng cũng nghiệm đúng như ta vừa thấy. Kết hợp với tính chấp nhận được gốc và đối ngẫu, đây chính xác là bốn điều kiện KKT: dưới điều kiện Slater, chúng vừa là điều kiện cần vừa là điều kiện đủ.

<!--en:d4685887-->
Cuối cùng, cấu trúc cực tiểu – cực đại còn xuất hiện ngay cả trong những bài toán học sâu không có ràng buộc tường minh. Mạng đối kháng sinh (:numref:`sec_basic_gan`) và huấn luyện đối kháng được phát biểu trực tiếp dưới dạng trò chơi $\min_{\boldsymbol{\theta}} \max_{\boldsymbol{\phi}}$ :cite:`Goodfellow.Pouget-Abadie.Mirza.ea.2014,Madry.Makelov.Schmidt.ea.2018`. Nếu không tồn tại điểm yên ngựa, một khoảng cách có thể tách rời hai giá trị $\min\max$ và $\max\min$ của chúng. Ngay cả khi điểm yên ngựa thực sự tồn tại, việc thực hiện đồng thời bước hạ gradient theo biến cực tiểu hóa và bước leo gradient theo biến cực đại hóa vẫn có thể không hội tụ: đối với hàm mục tiêu song tuyến tính đơn giản $xy$ có điểm yên ngựa tại gốc tọa độ, phép hạ – leo đồng thời sẽ xoáy ra xa vô tận với mọi cỡ bước dương (Bài tập :exref:`ex_mdl-lagrangian-duality-descent-ascent`).

<!--en:d3317854-->
## Nhân tử dưới góc nhìn giá cả

<!--en:235d3159-->
Một ràng buộc đáng giá bao nhiêu? Trong bài toán gọt chuẩn, nếu ta nới rộng hình tròn đơn vị thêm đôi chút thì có thể tiến gần hơn tới $\mathbf{x}_0$ thêm bao nhiêu? Nhân tử Lagrange tối ưu trả lời trực tiếp câu hỏi ấy. Thú vị hơn nữa, cùng lập luận phân tích độ nhạy này còn cho thấy rằng đối với hàm mất mát lồi, suy giảm trọng số và ràng buộc chuẩn trên trọng số vạch ra chính xác cùng một họ nghiệm.

<!--en:1ef82dda-->
### Giá bóng

<!--en:97163e32-->
Để đo giá trị của từng ràng buộc, hãy làm nhiễu vế phải của nó và theo dõi sự thay đổi của giá trị mục tiêu tối ưu. Với các vector nhiễu $\mathbf{u} \in \mathbb{R}^m$ và $\mathbf{v} \in \mathbb{R}^p$, ta định nghĩa giá trị tối ưu sau nhiễu là

<!--en:bf4ceac2-->
Tại $(\mathbf{0}, \mathbf{0})$, ta thu lại giá trị tối ưu ban đầu $p^\star(\mathbf{0}, \mathbf{0})$, trong khi chọn $u_i > 0$ tương ứng với việc nới lỏng ràng buộc bất đẳng thức thứ $i$. Ta đã gặp hàm số này dưới góc độ hình học: với một ràng buộc bất đẳng thức duy nhất, $p^\star(u)$ chính là độ cao $t$ thấp nhất mà tập $\mathcal{A}$ trong :numref:`fig_mdl-opt-primal-dual-gap` chạm tới tại hoành độ $u$. Biên dưới của $\mathcal{A}$ là đồ thị của hàm $p^\star(u)$, và đường thẳng tựa có hệ số góc $-\lambda^\star$ luôn nằm phía dưới đồ thị đó. Mệnh đề tiếp theo mở rộng bất đẳng thức hình học này cho số lượng ràng buộc bất kỳ.

<!--en:c38c6829-->
**Mệnh đề (nhân tử là giá bóng).** *Giả sử đối ngẫu mạnh nghiệm đúng với nghiệm tối ưu đối ngẫu $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$. Khi đó với mọi $\mathbf{u}$ và $\mathbf{v}$,*

<!--en:84e66b9f-->
*và nếu $p^\star$ khả vi tại $(\mathbf{0}, \mathbf{0})$, thì $\nabla_{\mathbf{u}} p^\star = -\boldsymbol{\lambda}^\star$ và $\nabla_{\mathbf{v}} p^\star = -\boldsymbol{\nu}^\star$ tại điểm đó.*

<!--en:278a6978-->
**Chứng minh.** Gọi $\mathbf{x}$ là một điểm chấp nhận được bất kỳ của bài toán sau nhiễu, tức $g_i(\mathbf{x}) \le u_i$ và $h_j(\mathbf{x}) = v_j$. Sử dụng đối ngẫu mạnh, định nghĩa của $q$ dưới dạng cận dưới đúng, điều kiện $\lambda_i^\star \ge 0$ cùng các ràng buộc sau nhiễu, ta thu được

<!--en:c4a5b3e5-->
Lấy cận dưới đúng theo mọi điểm $\mathbf{x}$ chấp nhận được sau nhiễu sẽ dẫn tới :eqref:`eq_mdl-opt-shadow-price`. Nếu $p^\star$ khả vi tại gốc tọa độ, hàm không âm $p^\star(\mathbf{u}, \mathbf{v}) - p^\star(\mathbf{0}, \mathbf{0}) + \boldsymbol{\lambda}^{\star\top}\mathbf{u} + \boldsymbol{\nu}^{\star\top}\mathbf{v}$ đạt cực tiểu toàn cục bằng $0$ tại $(\mathbf{0}, \mathbf{0})$, nên gradient của nó phải triệt tiêu tại đây. $\blacksquare$

<!--en:1ef9ea18-->
Nhân tử tối ưu $\lambda_i^\star$ được gọi là **giá bóng** của ràng buộc $i$: nó đo tốc độ cải thiện của giá trị tối ưu khi ràng buộc được nới lỏng. Lưu ý rằng bất đẳng thức ở :eqref:`eq_mdl-opt-shadow-price` mang tính toàn cục, đúng cho nhiễu có độ lớn *bất kỳ*. Việc nới lỏng ràng buộc $i$ một lượng $u_i > 0$ chỉ có thể làm giảm giá trị tối ưu tối đa $\lambda_i^\star u_i$, ngược lại siết chặt nó cùng một lượng sẽ làm tăng giá trị tối ưu ít nhất $\lambda_i^\star u_i$; xấp xỉ bậc nhất khi $p^\star$ khả vi cho mức biến thiên bằng $-\lambda_i^\star u_i$. Một ràng buộc lỏng có $\lambda_i^\star = 0$ theo điều kiện độ bù lỏng, hoàn toàn khớp với trực giác: nới lỏng một ràng buộc vốn chưa chạm biên thì không thể cải thiện giá trị tối ưu.

<!--en:92c79868-->
Hãy kiểm chứng điều này trên bài toán gọt chuẩn. Nới lỏng $g(\mathbf{x}) \le 0$ thành $g(\mathbf{x}) \le u$ sẽ mở rộng hình tròn tới bán kính $r = \sqrt{1 + 2u}$, cho ta $p^\star(u) = \tfrac12\bigl(5 - \sqrt{1 + 2u}\bigr)^2$ – chính là biên dưới của tập $\mathcal{A}$ mà ta đã tính trước đó – có đạo hàm tại $u = 0$ đúng bằng $-4 = -\lambda^\star$. Nếu nới lỏng ràng buộc thêm $u = \tfrac12$ (hình tròn bán kính $\sqrt2$), giá trị tối ưu mới là $p^\star(\tfrac12) = \tfrac12(5 - \sqrt2)^2 \approx 6.43$, nằm an toàn phía trên cận dưới toàn cục $8 - 4 \cdot \tfrac12 = 6$ được bảo đảm bởi :eqref:`eq_mdl-opt-shadow-price`.

<!--en:b2f67a97-->
Có một điểm tinh tế cần lưu ý: giá trị của nhân tử phụ thuộc vào cách đặt tỷ lệ cho hàm ràng buộc. Ở đây $\lambda^\star = 4$ định giá cho đại lượng $u$, tức *một nửa* bình phương bán kính chứ không phải bản thân bán kính $r$. Tính trên mỗi đơn vị bán kính, quy tắc đạo hàm hàm hợp cho $\mathrm{d}p^\star / \mathrm{d}r = -(5 - r)$, bằng $r$ nhân với đạo hàm theo $u$ và chỉ khớp với $-\lambda^\star$ nhờ $r = 1$. Việc đổi tỷ lệ hàm ràng buộc sẽ làm đổi tỷ lệ nhân tử tương ứng: nếu viết $\|\mathbf{x}\|^2 - 1 \le 0$ mà bỏ thừa số $\tfrac12$ thì nhân tử sẽ giảm một nửa xuống còn $2$.

<!--en:3a522141-->
Bài toán tìm điểm gần nhất trong :numref:`subsec_mdl-closest-point` minh họa cho trường hợp ràng buộc đẳng thức. Tại đó, giá trị cực tiểu của $\tfrac12\|\mathbf{x}\|^2$ trên siêu phẳng $\mathbf{a}^\top\mathbf{x} = b$ là $p^\star(b) = b^2 / (2\|\mathbf{a}\|^2)$, và công thức $\partial p^\star / \partial b = -\nu^\star$ đơn giản là :eqref:`eq_mdl-opt-shadow-price` áp dụng cho nhiễu $h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = v$, tức phép dịch siêu phẳng tới $b + v$. Điều này giải thích mức tăng $0.02 = 0.2 \cdot 0.1$ mà ta đã quan sát bằng số trong mục đó.

<!--en:cb335928-->
### Suy giảm trọng số và ràng buộc chuẩn

<!--en:7c9c65b7-->
Trong học sâu, chúng ta thường xuyên kiểm soát độ phức tạp của mô hình bằng cách cộng thêm suy giảm trọng số (:numref:`sec_weight_decay`) vào hàm mất mát huấn luyện $\ell(\mathbf{w})$ hoặc áp đặt một ràng buộc chuẩn cứng lên các trọng số. Theo quy ước ký hiệu của cuốn sách, hai bài toán này là

<!--en:4688b0a2-->
Tại một điểm dừng của bài toán có phạt, $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$. Đối với bài toán có ràng buộc, việc đưa nhân tử $\lambda \ge 0$ vào cho hàm $g(\mathbf{w}) = \tfrac12\|\mathbf{w}\|^2 - \tfrac12 r^2$ dẫn tới điều kiện dừng KKT là $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$: hoàn toàn cùng một phương trình, trong đó hệ số suy giảm trọng số đóng vai trò nhân tử Lagrange.

<!--en:450b5476-->
Khi hàm mất mát $\ell$ là *hàm lồi*, sự tương đương này vận hành theo cả hai chiều. Đi từ bài toán có phạt sang bài toán có ràng buộc, gọi $\mathbf{w}_\lambda$ là điểm cực tiểu hóa mục tiêu có phạt và chọn ngân sách chuẩn $r = \|\mathbf{w}_\lambda\|$. Khi đó $\mathbf{w}_\lambda$ chấp nhận được, ràng buộc chạm biên (thỏa mãn điều kiện độ bù lỏng) và điều kiện dừng KKT tự động được đáp ứng. Vì các điều kiện KKT là điều kiện đủ cho bài toán lồi (:numref:`subsec_mdl-kkt-conditions`), nên $\mathbf{w}_\lambda$ giải bài toán có ràng buộc.

<!--en:bce1c70c-->
Đi theo chiều từ ràng buộc sang hàm phạt, hãy lấy bất kỳ ngân sách $r > 0$ nào. Gốc tọa độ $\mathbf{w} = \mathbf{0}$ chấp nhận được nghiêm ngặt nên điều kiện Slater nghiệm đúng. Nếu cực tiểu có ràng buộc đạt được tại $\mathbf{w}^\star$, điều kiện cần KKT cung cấp một nhân tử $\lambda^\star(r) \ge 0$, và $\mathbf{w}^\star$ cực tiểu hóa hàm mục tiêu lồi có phạt $\ell(\mathbf{w}) + \tfrac{\lambda^\star}{2}\|\mathbf{w}\|^2$. Bất cứ khi nào $\lambda^\star > 0$, số hạng bậc hai làm cho mục tiêu này lồi ngặt nên $\mathbf{w}^\star$ là điểm cực tiểu duy nhất của nó; còn khi ngân sách lỏng, $\lambda^\star = 0$ và bài toán có phạt suy biến về bài toán cực tiểu hóa không điều chuẩn. Theo mệnh đề giá bóng, $\lambda^\star(r) = -\partial p^\star / \partial(\tfrac12 r^2)$: hệ số suy giảm trọng số chính là mức giảm biên của mất mát huấn luyện trên mỗi đơn vị nửa bình phương chuẩn.

<!--en:325d14fc-->
Thực ra, cả hai chiều suy luận đều không phụ thuộc riêng vào chuẩn $\ell_2$. Hãy thay $\tfrac12\|\mathbf{w}\|^2$ bằng bất kỳ hàm phạt lồi $\Omega(\mathbf{w})$ nào, chẳng hạn chuẩn $\ell_1$ ký hiệu $\|\mathbf{w}\|_1$ dùng trong hồi quy lasso (:numref:`subsec_mdl-proximal-operators`). Mọi điểm cực tiểu $\mathbf{w}_\lambda$ của $\ell + \lambda\Omega$ đều giải bài toán có ràng buộc với ngân sách $\Omega(\mathbf{w}) \le \Omega(\mathbf{w}_\lambda)$, vì mọi $\mathbf{w}$ nằm trong ngân sách đó đều thỏa mãn $\ell(\mathbf{w}) \ge \ell(\mathbf{w}_\lambda) + \lambda\,(\Omega(\mathbf{w}_\lambda) - \Omega(\mathbf{w})) \ge \ell(\mathbf{w}_\lambda)$. Ngược lại, với hàm $\ell$ lồi và mọi ngân sách lớn hơn nghiêm ngặt so với $\inf \Omega$, điều kiện Slater nghiệm đúng và mệnh đề điểm yên ngựa bảo đảm rằng mọi điểm cực tiểu có ràng buộc cũng đồng thời cực tiểu hóa $\ell + \lambda^\star\Omega$.

<!--en:b0e393c0-->
Tuy nhiên, tính lồi của $\ell$ là yếu tố thiết yếu để có sự tương đương trọn vẹn. Đối với hàm mất mát không lồi, một điểm dừng của bài toán có phạt vẫn là điểm KKT của bài toán ràng buộc tương ứng, nhưng tập nghiệm toàn cục của hai bài toán có thể khác nhau, và một số mức ngân sách chuẩn có thể không bao giờ đạt tới được với *bất kỳ* trọng số phạt $\lambda$ nào (Bài tập :exref:`ex_mdl-lagrangian-duality-penalty-nonconvex`).

<!--en:96d1aa2c-->
Cũng đáng ghi nhận thêm cách diễn giải thứ ba cho cùng số hạng bậc hai này. Đối với hàm mất mát bình phương có phương sai nhiễu $\sigma^2$ và tiên nghiệm phân phối Gauss đẳng hướng $\mathcal{N}(\mathbf{0}, \tau^2\mathbf{I})$ trên các trọng số, số hạng phạt $\tfrac\lambda2\|\mathbf{w}\|^2$ với $\lambda = \sigma^2/\tau^2$ chính là âm log tiên nghiệm sai khác một hằng số cộng và hệ số tỷ lệ chung (:numref:`sec_mdl-maximum_likelihood`). Như vậy, cùng một con số $\lambda$ có thể được hiểu theo ba cách: hệ số suy giảm trọng số, nhân tử Lagrange cho ngân sách chuẩn và tỷ số giữa phương sai nhiễu với phương sai tiên nghiệm.

<!--en:16d30b1e-->
Hãy kiểm chứng sự tương đương này bằng tính toán số. Với hàm mất mát bình phương tối thiểu lồi $\ell(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|^2$ trên dữ liệu ngẫu nhiên, ta giải bài toán có phạt ở dạng đóng thông qua hệ $(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})\mathbf{w} = \mathbf{A}^\top\mathbf{b}$, đặt $r = \|\mathbf{w}_\lambda\|$, rồi giải bài toán có ràng buộc bằng hạ gradient có chiếu với cỡ bước $1/\lambda_{\max}(\mathbf{A}^\top\mathbf{A})$ và chiếu lên hình cầu bán kính $r$ bằng phép gọt chuẩn. Liệu bộ giải có ràng buộc có khôi phục đúng bộ trọng số ấy không, và liệu nhân tử tính từ điều kiện dừng – lấy tích vô hướng của $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$ với $\mathbf{w}$ để thu được $\lambda = -\mathbf{w}^\top\nabla\ell(\mathbf{w}) / r^2$ – có khớp với $\lambda$ ban đầu không?

<!--en:ba5f24c4-->
Ở mọi hàng kết quả, nghiệm có ràng buộc trùng khớp với nghiệm có phạt tới độ chính xác máy, và nhân tử khôi phục từ điều kiện dừng khớp với $\lambda$ trên cả sáu chữ số thập phân được in ra (giá trị ngân sách $r$ cụ thể thay đổi tùy theo mẫu ngẫu nhiên). Hàm phạt và ràng buộc đơn giản là hai cách tham số hóa của cùng một đường nghiệm, với nhân tử Lagrange đóng vai trò cầu nối chuyển đổi giữa chúng.

<!--en:1a6399a9-->
## Liên hợp lồi

<!--en:483b3ac5-->
Tính hàm đối ngẫu $q$ thông thường đòi hỏi phải giải một bài toán cực tiểu hóa không ràng buộc mới cho từng cách chọn nhân tử. Tuy nhiên, khi các ràng buộc là tuyến tính, ta có thể tách phần công việc chung ra ngoài và thực hiện phép cực tiểu hóa đó một lần duy nhất cho mọi trường hợp. Với ràng buộc $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$, hàm Lagrange có dạng $f(\mathbf{x}) + \boldsymbol{\lambda}^\top(\mathbf{A}\mathbf{x} - \mathbf{b})$, do đó

<!--en:a119b51f-->
Hãy lưu ý rằng cận dưới đúng này chỉ phụ thuộc vào hàm $f$ và một vector duy nhất $\mathbf{A}^\top\boldsymbol{\lambda}$, chứ không phụ thuộc riêng rẽ vào $\mathbf{A}$ hay $\mathbf{b}$. Nếu ứng với mỗi hàm mục tiêu phổ biến $f$, ta tính sẵn một lần giá trị $\inf_{\mathbf{x}} [f(\mathbf{x}) - \mathbf{y}^\top\mathbf{x}]$ như một hàm theo $\mathbf{y}$, thì bài toán đối ngẫu của *bất kỳ* bài toán ràng buộc tuyến tính nào có hàm mục tiêu $f$ cũng có thể tra cứu trực tiếp ngay từ bảng. Bảng tra cứu đó chính là liên hợp lồi.

<!--en:9e0ca218-->
### Đường thẳng tựa

<!--en:7ffc00d6-->
Hãy bắt đầu trong không gian một chiều với hàm $f(x) = \tfrac12 x^2$ và chọn hệ số góc $y = 2$. Những đường thẳng $t = 2x + c$ có hệ số góc $2$ nào luôn nằm trên hoặc phía dưới parabol? Ta cần $2x + c \le \tfrac12 x^2$ với mọi $x$, nghĩa là $c \le \min_x (\tfrac12 x^2 - 2x) = -2$, đạt được tại $x = 2$. Đường thẳng cao nhất như vậy là $t = 2x - 2$, tiếp xúc với parabol tại điểm $(2, 2)$ nơi $f'(2) = 2$. Khi hạ dần một đường thẳng có hệ số góc $2$ xuống cho đến khi chạm vào đồ thị, tung độ gốc của nó dừng ở $-2$, và con số $\max_x (2x - \tfrac12 x^2) = 2$ chính là số đối của tung độ gốc đó, như minh họa trong phần (a) của :numref:`fig_mdl-opt-conjugate-intercept`.

<!--en:f906f08d-->
![Liên hợp lồi dưới góc nhìn đường thẳng tựa. (a) Với $f(x)=\tfrac12x^2$ và hệ số góc $2$, hạ đường nét đứt có hệ số góc $2$ xuống cho đến khi chạm đồ thị sẽ tiếp xúc tại $x=2$ với tung độ gốc $-2$, cho $f^*(2)=2$. (b) Với $f(x)=|x|$, đường thẳng có hệ số góc $\tfrac12$ tựa vào đồ thị tại gốc tọa độ với tung độ gốc $0$, trong khi đường thẳng có hệ số góc $2$ dốc lên nhanh hơn $|x|$ với mọi tung độ gốc, dẫn đến $f^*(\tfrac12)=0$ và $f^*(2)=+\infty$. Như vậy, liên hợp nhận giá trị hữu hạn tại đúng những hệ số góc cho phép một đường thẳng tựa nằm dưới đồ thị.](../img/mdl-opt-conjugate-intercept.svg)

<!--en:4d2a6fe7-->
**Liên hợp lồi** (còn gọi là phép biến đổi Fenchel–Legendre) của hàm $f : \mathbb{R}^n \to \mathbb{R} \cup \{+\infty\}$ ghi lại tung độ gốc đổi dấu này ứng với mọi vector độ dốc $\mathbf{y}$ (ta dùng dấu hoa thị $*$ cho hàm liên hợp và dấu sao $\star$ cho nghiệm tối ưu):

<!--en:ff5caa31-->
Về mặt hình học, $f^*(\mathbf{y})$ là số đối của tung độ gốc thuộc hàm affine cao nhất có độ dốc $\mathbf{y}$ nằm hoàn toàn phía dưới đồ thị của $f$. Thay vì mô tả $f$ qua giá trị tại từng điểm, hàm liên hợp mô tả $f$ thông qua họ các đường thẳng tựa của nó. Đối với $f(x) = \tfrac12 x^2$ và hệ số góc $y$ bất kỳ, cận trên đúng đạt được tại $x = y$, cho $f^*(y) = \tfrac12 y^2$: hàm bậc hai này là liên hợp của chính nó.

<!--en:a533e28a-->
Cho phép $f$ nhận giá trị $+\infty$ là cách thuận tiện để mã hóa một miền xác định bị thu hẹp: những điểm có $f(\mathbf{x}) = +\infty$ không bao giờ đóng góp vào cận trên đúng, và tính lồi của một hàm nhận giá trị mở rộng như vậy đơn giản có nghĩa là trên đồ thị của nó là tập lồi.

<!--en:2b703676-->
Bản thân cận trên đúng cũng có thể bằng $+\infty$. Hãy xét $f(x) = |x|$ và hệ số góc $y = 2$. Với $x > 0$, biểu thức $2x - |x| = x$ tăng không giới hạn: không có đường thẳng nào mang hệ số góc $2$ có thể nằm dưới đồ thị hình chữ V, cho dù tung độ gốc thấp đến đâu. Ngược lại, bất cứ khi nào $|y| \le 1$, ta đều có $yx - |x| \le 0$ với dấu bằng tại $x = 0$, nên đường thẳng có hệ số góc $y$ đi qua gốc tọa độ tựa vào đồ thị. Do đó $f^*(y) = 0$ khi $|y| \le 1$ và $f^*(y) = +\infty$ trong trường hợp ngược lại (phần (b) của :numref:`fig_mdl-opt-conjugate-intercept`). Nói cách khác, liên hợp của hàm giá trị tuyệt đối là *hàm chỉ thị* của đoạn $[-1, 1]$ – tức hàm nhận giá trị $0$ bên trong tập hợp và $+\infty$ bên ngoài tập hợp đó.

<!--en:a5ea470b-->
Hai tính chất trực tiếp suy ra ngay từ :eqref:`eq_mdl-opt-conjugate`. Thứ nhất, $f^*$ *luôn* là hàm lồi, bất kể bản thân $f$ có lồi hay không. Với mỗi $\mathbf{x}$ cố định, biểu thức $\mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ là hàm affine theo $\mathbf{y}$, và cận trên đúng theo từng điểm của các hàm affine luôn lồi vì trên đồ thị của nó là giao của các nửa không gian nằm phía trên chúng (hình ảnh phản chiếu đối xứng hoàn toàn với lập luận đã chứng minh $q$ lõm).

<!--en:f61859de-->
Thứ hai, vì $f^*(\mathbf{y})$ là cận trên đúng trên mọi $\mathbf{x}$, nên ta luôn có $f^*(\mathbf{y}) \ge \mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ với mọi $\mathbf{x}$ và $\mathbf{y}$. Chuyển vế sắp xếp lại cho ta **bất đẳng thức Fenchel–Young**,

<!--en:42eae714-->
Dấu bằng xảy ra khi và chỉ khi $\mathbf{x}$ đạt cận trên đúng trong :eqref:`eq_mdl-opt-conjugate`. Khi $f$ lồi và khả vi, điều này xảy ra đúng khi $\mathbf{y} = \nabla f(\mathbf{x})$, bởi lẽ ánh xạ $\mathbf{x} \mapsto \mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ khi đó là hàm lõm và đạt cực đại tại nơi gradient triệt tiêu. Tính lồi đóng vai trò quyết định ở đây: hàm hố đôi không lồi $\phi_0(x) = (x^2 - 1)^2$ có $\phi_0'(0) = 0$, nhưng $\phi_0^*(0) = -\min \phi_0 = 0$ và $\phi_0(0) + \phi_0^*(0) = 1 > 0$, bởi $x = 0$ là điểm cực đại cục bộ chứ không phải điểm mà đường nằm ngang tựa vào đồ thị từ phía dưới. Đối với cặp tự liên hợp $\tfrac12\|\mathbf{x}\|^2$, bất đẳng thức Fenchel–Young rút gọn về bất đẳng thức quen thuộc $\mathbf{y}^\top\mathbf{x} \le \tfrac12\|\mathbf{x}\|^2 + \tfrac12\|\mathbf{y}\|^2$.

<!--en:acbc5454-->
Liệu việc chuyển sang hàm liên hợp có làm mất mát thông tin nào không? Với mọi hàm lồi $f$ *chính thường* (không bao giờ nhận giá trị $-\infty$ và không đồng nhất bằng $+\infty$) đồng thời *đóng* (trên đồ thị của nó là tập đóng), họ các đường thẳng tựa xác định hoàn toàn đồ thị hàm số, và việc lấy liên hợp lần thứ hai sẽ khôi phục lại chính hàm $f$, tức là $f^{**} = f$ :cite:`Rockafellar.1970`. Khi $f$ không lồi (và bị chặn dưới bởi ít nhất một hàm affine), $f^{**}$ là hàm lồi đóng lớn nhất nằm phía dưới $f$ – tức bao lồi dưới của nó (Bài tập :exref:`ex_mdl-convexity-conjugate-pairs`d).

<!--en:95b3ffb0-->
Dưới đây là bốn cặp hàm liên hợp mà chúng ta sử dụng trong mục này và phần bài tập:

<!--en:b2bb5740-->
- $\tfrac12\|\mathbf{x}\|^2$ và $\tfrac12\|\mathbf{y}\|^2$, cặp tự liên hợp;

<!--en:81105514-->
- $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ và $\tfrac12\mathbf{y}^\top\mathbf{A}^{-1}\mathbf{y}$ với $\mathbf{A} \succ 0$ (đạt được tại $\mathbf{x} = \mathbf{A}^{-1}\mathbf{y}$);

<!--en:157c6b6b-->
- $e^x$ và $y \log y - y$ với $y > 0$, nhận giá trị $0$ tại $y = 0$ và $+\infty$ khi $y < 0$ (đạt được tại $x = \log y$, chẳng hạn $f^*(1) = -1$ và $f^*(e) = 0$);

<!--en:9df6acd0-->
- $\lambda\|\mathbf{x}\|_1$ và hàm chỉ thị của hình hộp $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le \lambda\}$, phiên bản vector của hàm giá trị tuyệt đối ở trên.

<!--en:59df5aa5-->
### Bài toán đối ngẫu của bài toán ràng buộc tuyến tính

<!--en:5a8221ce-->
Bây giờ hãy quay lại bài toán ràng buộc tuyến tính đã tạo động lực cho khái niệm liên hợp: cực tiểu hóa $f(\mathbf{x})$ với ràng buộc $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$. Đưa dấu trừ ra ngoài cận dưới đúng sẽ biến nó trực tiếp thành cận trên đúng định nghĩa nên $f^*$:

<!--en:4184aaa8-->
Đối với ràng buộc đẳng thức $\mathbf{A}\mathbf{x} = \mathbf{b}$, ba dòng biến đổi y hệt cho ta $q(\boldsymbol{\nu}) = -f^*(-\mathbf{A}^\top\boldsymbol{\nu}) - \mathbf{b}^\top\boldsymbol{\nu}$, với $\boldsymbol{\nu}$ không hạn chế dấu. Lưu ý rằng công thức này mang lại lời giải thích thứ hai cho tính lõm của $q$: hàm $f^*$ lồi, đối số của nó tuyến tính theo $\boldsymbol{\lambda}$, và dấu trừ phía trước lật tính lồi thành tính lõm.

<!--en:b2742340-->
Hãy thử áp dụng :eqref:`eq_mdl-opt-dual-conjugate` trên ví dụ nhỏ gọn nhất có thể: tìm điểm gần gốc tọa độ nhất trong một nửa mặt phẳng, $\min_{\mathbf{x}} \tfrac12\|\mathbf{x}\|^2$ thỏa mãn $\mathbf{a}^\top\mathbf{x} \le b$, với $\mathbf{a} = (1, 2)$ và $b = -1$. Vì gốc tọa độ vi phạm ràng buộc ($\mathbf{a}^\top\mathbf{0} = 0 > -1$), ràng buộc chắc chắn chạm biên tại điểm tối ưu. Thay $f^*(\mathbf{y}) = \tfrac12\|\mathbf{y}\|^2$ và $\|\mathbf{a}\|^2 = 5$ vào :eqref:`eq_mdl-opt-dual-conjugate` cho ta hàm đối ngẫu chỉ sau một bước:

<!--en:53adc8f5-->
Đặt $q'(\lambda) = 1 - 5\lambda = 0$ cho $\lambda^\star = \tfrac15$ và $d^\star = \tfrac15 - \tfrac1{10} = \tfrac1{10}$. Điểm cực tiểu hóa hàm Lagrange tại $\lambda^\star$ chính là điểm đạt cận trên đúng của liên hợp, $\mathbf{x} = -\lambda^\star\mathbf{a} = (-0.2, -0.4)$. Kiểm tra trực tiếp, ta thấy $\mathbf{a}^\top\mathbf{x} = -1 = b$ và $f(\mathbf{x}) = \tfrac12(0.04 + 0.16) = \tfrac1{10} = d^\star$, nên đối ngẫu yếu chứng nhận $\mathbf{x}$ là tối ưu. Kết quả này khớp với công thức chiếu $(b / \|\mathbf{a}\|^2)\,\mathbf{a}$ từ :numref:`subsec_mdl-closest-point`, thu được ở đây cho một siêu phẳng khác – và trong khi bài toán gốc có hai biến thì bài toán đối ngẫu chỉ có một biến và được giải gọn trong một dòng duy nhất.

<!--en:28adf05c-->
### Hàm log-sum-exp và entropy

<!--en:f28e32a3-->
Xuyên suốt lĩnh vực học sâu, hàm softmax chuyển đổi các điểm số thô thành xác suất bằng cách lấy hàm mũ rồi chuẩn hóa. Tại sao lại là hàm mũ mà không phải một hàm dương nào khác? Liên hợp lồi của hàm log-sum-exp, $\mathrm{lse}(\mathbf{x}) = \log \sum_i e^{x_i}$, mang lại câu trả lời thật gọn gàng. Ký hiệu $\Delta = \{\mathbf{p} : \mathbf{p} \succeq 0,\ \mathbf{1}^\top\mathbf{p} = 1\}$ là đơn hình xác suất và $H(\mathbf{p}) = -\sum_i p_i \log p_i$ là entropy Shannon.

<!--en:9985e750-->
Để tính $\mathrm{lse}^*(\mathbf{p}) = \sup_{\mathbf{x}} \bigl(\mathbf{p}^\top\mathbf{x} - \mathrm{lse}(\mathbf{x})\bigr)$, trước tiên hãy kiểm tra khi nào cận trên đúng có thể hữu hạn. Nếu có bất kỳ tọa độ $p_i$ nào âm, cho $x_i \to -\infty$ sẽ đẩy $\mathbf{p}^\top\mathbf{x}$ ra $+\infty$ trong khi $\mathrm{lse}(\mathbf{x})$ vẫn bị chặn, nên cận trên đúng bằng $+\infty$. Nếu $\mathbf{1}^\top\mathbf{p} \neq 1$, việc dịch đồng loạt mọi tọa độ theo hằng số $\mathbf{x} = c\mathbf{1}$ cho giá trị $c(\mathbf{1}^\top\mathbf{p} - 1) - \log n$ (vì $\mathrm{lse}(c\mathbf{1}) = c + \log n$), cũng lại tiến ra vô cùng khi $c \to \pm\infty$. Do đó $\mathrm{lse}^*(\mathbf{p})$ chỉ hữu hạn trên đơn hình xác suất $\Delta$.

<!--en:4eea0f23-->
Với $\mathbf{p}$ nằm trong phần trong của $\Delta$ (mọi $p_i > 0$), cho gradient theo $\mathbf{x}$ bằng không dẫn tới $\mathrm{softmax}(\mathbf{x}) = \mathbf{p}$, có nghiệm $\mathbf{x} = \log\mathbf{p}$ (sai khác một hằng số cộng) và mang lại giá trị $\sum_i p_i \log p_i$. Nếu $\mathbf{p}$ nằm trên biên của $\Delta$ với một số $p_i = 0$, không tồn tại điểm cực đại hữu hạn vì đầu ra của softmax luôn dương nghiêm ngặt; tuy nhiên, cho các tọa độ tương ứng tiến theo $x_i \to -\infty$ sẽ tiệm cận tới cùng giá trị trên, nên công thức mở rộng liên tục lên toàn bộ $\Delta$ theo quy ước chuẩn $0 \log 0 = 0$. Vì $\mathrm{lse}$ lồi và hữu hạn khắp nơi, ta có $\mathrm{lse}^{**} = \mathrm{lse}$, thu được cặp liên hợp

<!--en:5a8c8d02-->
Hãy diễn đạt dòng thứ hai của :eqref:`eq_mdl-opt-lse-entropy` bằng lời: hàm log-sum-exp chính là giá trị cực đại của điểm số kỳ vọng $\mathbf{p}^\top\mathbf{x}$ cộng với phần thưởng entropy $H(\mathbf{p})$ trên mọi phân phối xác suất của $n$ kết cục. Phân phối nào đạt cực đại này? Theo điều kiện dấu bằng của bất đẳng thức Fenchel–Young, đó là $\mathbf{p} = \nabla\mathrm{lse}(\mathbf{x})$, có phần tử thứ $i$ bằng $\partial\,\mathrm{lse}/\partial x_i = e^{x_i} / \sum_j e^{x_j}$ – chính xác là hàm softmax (mà ma trận Hesse của nó đã được tính trong :numref:`sec_mdl-convexity`). Nói cách khác, trong mọi phân phối đạt cùng mức điểm số kỳ vọng $\mathbf{p}^\top\mathbf{x}$, softmax là phân phối có entropy lớn nhất, khớp với cách suy dẫn cực đại hóa entropy trong :numref:`subsec_mdl-max-entropy-derivation` (và Bài tập :exref:`ex_mdl-lagrangian-duality-max-entropy` sẽ thiết lập hàm softmax theo hướng ràng buộc đó). Nếu bỏ số hạng entropy, việc cực đại hóa $\mathbf{p}^\top\mathbf{x}$ trên $\Delta$ sẽ dồn toàn bộ khối lượng xác suất vào $\arg\max_i x_i$; bổ sung thêm entropy sẽ làm mềm phép chọn cứng đó thành một phân phối xác suất trơn. Chính phép dựng liên hợp này, khi áp dụng cho hàm sinh lồi của một phân kỳ $f$, sẽ tạo ra các cận biến phân dùng để huấn luyện mô hình $f$-GAN (:numref:`sec_mdl-f-gan-dual`).

<!--en:20a08b01-->
## Ví dụ minh họa

<!--en:320f6403-->
Bây giờ chúng ta sẽ lần lượt phân tích ba ví dụ làm nổi bật những gì tính đối ngẫu hé lộ trong thực tiễn. Ở mô hình máy vector hỗ trợ, điều kiện độ bù lỏng cô đọng nghiệm vào chỉ một vài điểm dữ liệu, đồng thời bài toán đối ngẫu chỉ tiếp xúc với dữ liệu thông qua các tích vô hướng. Ở bài toán rót nước, nhân tử Lagrange mang đơn vị kỹ thuật hữu hình: tốc độ truyền thông trên mỗi đơn vị công suất. Cuối cùng, một bài toán không lồi một chiều sẽ minh họa rõ khoảng cách đối ngẫu dương nghiêm ngặt mà tính lồi vốn ngăn chặn.

<!--en:f15cda19-->
### Bài toán đối ngẫu của máy vector hỗ trợ

<!--en:c216616e-->
Cho tập dữ liệu huấn luyện tách được tuyến tính $(\mathbf{x}_i, y_i)$ với nhãn $y_i \in \{\pm 1\}$, máy vector hỗ trợ :cite:`Boser.Guyon.Vapnik.1992` tìm siêu phẳng phân tách $\mathbf{w}^\top\mathbf{x} + b = 0$ có lề rộng nhất có thể. Bài toán gốc của nó là

<!--en:d5ee7aa7-->
Vì khoảng cách từ một điểm $\mathbf{x}$ tới siêu phẳng bằng $|\mathbf{w}^\top\mathbf{x} + b| / \|\mathbf{w}\|$ (:numref:`sec_mdl-geometry-linear-algebraic-ops`), hai siêu phẳng lề $\mathbf{w}^\top\mathbf{x} + b = \pm 1$ nằm cách biên quyết định một khoảng $1/\|\mathbf{w}\|$ về hai phía, tức cách nhau $2/\|\mathbf{w}\|$. Do đó, cực tiểu hóa $\tfrac12\|\mathbf{w}\|^2$ đồng nghĩa với cực đại hóa độ rộng lề. Đây là bài toán quy hoạch toàn phương lồi với một bất đẳng thức affine cho mỗi điểm huấn luyện. Vì các ràng buộc đều là affine, điều kiện Slater chỉ đòi hỏi sự tồn tại của một điểm chấp nhận được – điều ta dễ dàng thu được bằng cách đổi tỷ lệ một cặp phân tách $(\mathbf{w}, b)$ bất kỳ cho đến khi mọi điểm đều có lề tối thiểu bằng $1$. Nhờ vậy, đối ngẫu mạnh được bảo đảm.

<!--en:e4ee6636-->
Đưa vào một nhân tử không âm $\alpha_i \ge 0$ cho từng ràng buộc và lập hàm Lagrange,

<!--en:df442b4c-->
Để tính hàm đối ngẫu $q(\boldsymbol{\alpha}) = \inf_{\mathbf{w}, b} \mathcal{L}$, trước hết nhận xét rằng $\mathcal{L}$ là hàm affine theo độ dịch không bị phạt $b$ với hệ số $-\sum_i \alpha_i y_i$. Nếu hệ số đó khác không, cho $b \to \pm\infty$ sẽ đẩy $\mathcal{L}$ xuống $-\infty$, nên $q(\boldsymbol{\alpha}) = -\infty$ bất cứ khi nào $\sum_i \alpha_i y_i \neq 0$. Tại đây ta thấy rõ miền hữu hiệu của :eqref:`eq_mdl-opt-dual-function` phát huy tác dụng: điều kiện hữu hạn $\sum_i \alpha_i y_i = 0$ trở thành một ràng buộc đẳng thức tường minh trong bài toán đối ngẫu. Trên miền này, số hạng chứa $b$ triệt tiêu, chỉ còn lại một hàm bậc hai lồi ngặt theo $\mathbf{w}$ đạt cực tiểu duy nhất tại nơi $\nabla_{\mathbf{w}} \mathcal{L} = \mathbf{0}$:

<!--en:1afe8d33-->
Như vậy vector trọng số tối ưu là một tổ hợp tuyến tính của các đầu vào huấn luyện với trọng số là các nhân tử tương ứng. Thay biểu thức này ngược vào $\mathcal{L}$ cho ta **bài toán đối ngẫu SVM**:

<!--en:8653be82-->
Hai hệ quả ấn tượng suy ra ngay cả trước khi ta chọn bộ giải. Thứ nhất, điều kiện độ bù lỏng $\alpha_i (1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)) = 0$ cho biết mọi điểm có $\alpha_i > 0$ đều buộc phải thỏa mãn $y_i(\mathbf{w}^\top\mathbf{x}_i + b) = 1$, tức nằm ngay trên một trong hai siêu phẳng lề. Những điểm này được gọi là các **vector hỗ trợ**. Trong :numref:`fig_mdl-opt-svm-margin`, chúng chỉ có thể nằm trong số bốn điểm được khoanh tròn. Ràng buộc tại đó chạm biên và các vector pháp tuyến của chúng cân bằng với $\nabla f$, giống như trong :numref:`fig_mdl-opt-kkt-active-set`, trong khi mọi điểm có $\alpha_i = 0$ đều biến mất hoàn toàn khỏi $\mathbf{w}$. Thứ hai, các đầu vào huấn luyện đi vào :eqref:`eq_mdl-opt-svm-dual` chỉ thông qua những tích vô hướng $\mathbf{x}_i^\top\mathbf{x}_j$. Việc thay các tích vô hướng ấy bằng một hàm hạt nhân $k(\mathbf{x}_i, \mathbf{x}_j)$ lập tức tạo ra một bộ phân loại phi tuyến – cấu trúc vốn bị che khuất trong công thức bài toán gốc.

<!--en:191df6e3-->
![Phân tách lề cực đại cho tám điểm dữ liệu được sử dụng trong ô mã bên dưới. Đường liền nét là biên quyết định $\mathbf{w}^{\star\top}\mathbf{x} + b^\star = 0$ với $\mathbf{w}^\star = (\tfrac47, \tfrac47)$ và $b^\star = -\tfrac37$. Hai đường nét đứt là hai siêu phẳng lề $\mathbf{w}^{\star\top}\mathbf{x} + b^\star = \pm 1$, cách nhau một khoảng $2/\|\mathbf{w}^\star\|$. Chỉ bốn điểm khoanh tròn nằm trên siêu phẳng lề mới có thể mang nhân tử $\alpha_i > 0$.](../img/mdl-opt-svm-margin.svg)

<!--en:8796a539-->
Hãy lưu ý rằng ràng buộc đẳng thức $\sum_i \alpha_i y_i = 0$ xuất hiện thuần túy vì độ dịch không bị phạt $b$ làm cho hàm Lagrange có dạng affine theo một phương. Để giữ cho tập chấp nhận được đối ngẫu đơn giản như góc phần tư không âm (nơi phép chiếu chỉ việc gọt các phần tử âm về không), trong mã nguồn ta giải một biến thể liên hệ chặt chẽ bằng cách gộp độ dịch vào chung với vector trọng số: mở rộng mỗi đầu vào bằng một đặc trưng hằng $\tilde{\mathbf{x}}_i = (\mathbf{x}_i, 1)$, đặt $\tilde{\mathbf{w}} = (\mathbf{w}, b)$ và cực tiểu hóa $\tfrac12\|\tilde{\mathbf{w}}\|^2$ với ràng buộc $y_i \tilde{\mathbf{w}}^\top \tilde{\mathbf{x}}_i \ge 1$. Vì biến thể này phạt cả $b$, biên quyết định của nó có thể lệch đôi chút so với :eqref:`eq_mdl-opt-svm-primal`; đổi lại, hàm Lagrange của nó lồi ngặt theo mọi biến gốc, giúp loại bỏ ràng buộc đẳng thức. Đặt $\mathbf{Q}_{ij} = y_i y_j \tilde{\mathbf{x}}_i^\top \tilde{\mathbf{x}}_j$, bài toán đối ngẫu trở thành

<!--en:b25ab82b-->
một hàm bậc hai lõm trên góc phần tư không âm. Áp dụng phương pháp leo gradient có chiếu – tức phép cập nhật của :numref:`subsec_mdl-projected-gd` nhưng đảo dấu bước đi – ta lặp theo công thức $\boldsymbol{\alpha} \leftarrow \max(\mathbf{0},\, \boldsymbol{\alpha} + \eta\,(\mathbf{1} - \mathbf{Q}\boldsymbol{\alpha}))$ với cỡ bước an toàn $\eta = 1/\lambda_{\max}(\mathbf{Q})$. Hãy chạy thuật toán leo này trên tám điểm trong mặt phẳng và kiểm tra ba dự đoán: liệu siêu phẳng khôi phục được có phân tách dữ liệu không, liệu mọi nhân tử dương có nằm đúng tại các điểm có lề bằng $1$ không và liệu giá trị đối ngẫu có khớp với giá trị gốc không?

<!--en:9455b74d-->
Cả ba dự đoán đều nghiệm đúng. Bốn nhân tử nhận giá trị dương, và đúng bốn điểm tương ứng nằm tại lề bằng $1$; bốn điểm còn lại có lề nằm trong khoảng từ $1.29$ đến $2.43$ với $\alpha_i = 0$. Các chữ số in ra khớp với nghiệm chính xác $\tilde{\mathbf{w}}^\star = (\tfrac47, \tfrac47, -\tfrac37)$ – tức $\mathbf{w}^\star = (\tfrac47, \tfrac47)$ và $b^\star = -\tfrac37$ – với $p^\star = d^\star = \tfrac{41}{98} \approx 0.418367$ cùng khoảng cách đối ngẫu xấp xỉ $10^{-16}$. (Sự bằng nhau giữa giá trị gốc và giá trị đối ngẫu cũng suy ra trực tiếp từ đồng nhất thức $\sum_i \alpha_i^\star = \|\tilde{\mathbf{w}}^\star\|^2$ tại điểm tối ưu; xem Bài tập :exref:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual`a.)

<!--en:130d0530-->
Kết quả in ra cũng làm nổi bật một chi tiết tinh tế khi diễn giải nghiệm đối ngẫu. Vì hàm mục tiêu gốc $\tfrac12\|\tilde{\mathbf{w}}\|^2$ lồi ngặt nên nghiệm tối ưu gốc $\tilde{\mathbf{w}}^\star$ là duy nhất. Tuy nhiên, nghiệm tối ưu đối ngẫu $\boldsymbol{\alpha}^\star$ thì *không* duy nhất. Ở đây $\mathbf{Q} = \mathbf{G}\mathbf{G}^\top$, trong đó $\mathbf{G}$ là ma trận cỡ $8 \times 3$ gồm các hàng $y_i\tilde{\mathbf{x}}_i^\top$, nên $\mathbf{Q}$ có hạng tối đa bằng $3$. Vì bốn vector hỗ trợ tương ứng với bốn vector trong không gian $\mathbb{R}^3$, chúng phụ thuộc tuyến tính: tồn tại vector khác không $\mathbf{d}$ chỉ khác không trên bốn chỉ số đó sao cho $\mathbf{G}^\top\mathbf{d} = \mathbf{0}$. Việc dịch chuyển $\boldsymbol{\alpha}^\star$ dọc theo $\mathbf{d}$ giữ nguyên số hạng bậc hai (vì $\mathbf{Q}\mathbf{d} = \mathbf{0}$) và cũng giữ nguyên số hạng tuyến tính, bởi mọi vector hỗ trợ đều có lề bằng $1$: $\mathbf{1}^\top\mathbf{d} = \sum_i d_i\, y_i\tilde{\mathbf{w}}^{\star\top}\tilde{\mathbf{x}}_i = \tilde{\mathbf{w}}^{\star\top}\mathbf{G}^\top\mathbf{d} = 0$. Như vậy, cả một đoạn thẳng gồm các vector nhân tử đều tối ưu, tất cả đều sinh ra cùng một $\tilde{\mathbf{w}}^\star$ và cùng một giá trị đối ngẫu; phép leo có chiếu xuất phát từ $\mathbf{0}$ đơn giản trả về một điểm trên đoạn thẳng ấy. Tại mỗi đầu mút của đoạn thẳng, một trong bốn điểm có lề bằng $1$ thực chất nhận $\alpha_i = 0$ (Bài tập :exref:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual`c). Hãy nhớ rằng điều kiện độ bù lỏng chỉ đi theo một chiều: $\alpha_i > 0$ bảo đảm lề bằng $1$, nhưng lề bằng $1$ không bắt buộc $\alpha_i > 0$.

<!--en:c48a714f-->
### Rót nước

<!--en:5b6754a6-->
Ví dụ minh họa thứ hai của chúng ta vừa có nghiệm dạng đóng vừa gắn với một hình ảnh vật lý khó quên. Giả sử một máy phát cần phân chia tổng ngân sách công suất $P$ cho $n$ kênh truyền thông độc lập. Kênh $i$ có công suất nhiễu nền $N_i > 0$, và việc cấp công suất $P_i \ge 0$ cho kênh đó mang lại tốc độ truyền dẫn $\log(1 + P_i / N_i)$ nat trên mỗi lần sử dụng kênh :cite:`Cover.Thomas.1999`. (Cover và Thomas đưa thêm thừa số $\tfrac12$ cho kênh phân phối Gauss thực; thừa số này chỉ đổi tỷ lệ nhân tử Lagrange bên dưới mà không làm thay đổi phân bổ tối ưu.) Để cực đại hóa tổng tốc độ truyền, ta giải bài toán

<!--en:70620c6d-->
Cực đại hóa hàm lõm $U$ tương đương với cực tiểu hóa hàm lồi $-U$ dưới các ràng buộc affine. Vì luôn tồn tại một phương án phân bổ chấp nhận được dương nghiêm ngặt, điều kiện Slater nghiệm đúng và các điều kiện KKT vừa là điều kiện cần vừa là điều kiện đủ. Đưa nhân tử $\nu$ vào cho ràng buộc đẳng thức ngân sách $\sum_i P_i - P = 0$ và các nhân tử $\lambda_i \ge 0$ cho các ràng buộc không âm $-P_i \le 0$, điều kiện dừng của hàm Lagrange ứng với $-U$ có dạng

<!--en:4e29a72a-->
Bây giờ hãy đọc kết quả theo hai trường hợp. Bất cứ khi nào kênh $i$ nhận công suất dương ($P_i > 0$), điều kiện độ bù lỏng buộc $\lambda_i = 0$, suy ra $N_i + P_i = 1/\nu$: mọi kênh đang hoạt động đều đạt tới cùng một tổng mức năng lượng $1/\nu$. Ngược lại, bất cứ khi nào kênh $i$ không nhận công suất ($P_i = 0$), điều kiện chấp nhận được đối ngẫu $\lambda_i = \nu - 1/N_i \ge 0$ đòi hỏi $N_i \ge 1/\nu$. Đặt $\theta = 1/\nu$ làm ngưỡng chung này, phương án phân bổ tối ưu có dạng thu gọn là

<!--en:b5214aa9-->
Đây chính là quy tắc **rót nước** kinh điển. Hãy hình dung mỗi kênh như một chiếc bể có đáy nằm ở độ cao $N_i$, rồi rót một thể tích nước $P$ vào hệ thống các bể đó. Như minh họa trong :numref:`fig_mdl-opt-water-filling`, mặt nước sẽ dâng tới một cao độ đồng nhất $\theta$, rót nhiều công suất nhất vào những kênh ít nhiễu nhất và để khô hoàn toàn mọi bể có đáy cao vượt quá $\theta$. Vì hàm $\sum_i \max(\theta - N_i, 0)$ liên tục, tuyến tính từng khúc, bằng không khi $\theta \le \min_i N_i$ và tăng nghiêm ngặt khi $\theta > \min_i N_i$, nên mọi ngân sách $P > 0$ đều xác định duy nhất một mực nước $\theta$ mà thuật toán chia đôi tìm ra dễ dàng. (Phép chiếu lên đơn hình trong :numref:`subsec_mdl-projected-gd` cũng có cùng cấu trúc ngưỡng nhưng theo chiều ngược lại: trừ đi một mức chung khỏi từng tọa độ rồi gọt tại không.)

<!--en:b05e09bd-->
![Quy tắc rót nước cho các sàn nhiễu và ngân sách trong ô mã bên dưới: rót $P=3$ đơn vị công suất vào các bể có đáy ở độ cao $N_i$ sẽ làm đầy ba kênh ít nhiễu nhất tới mức chung $\theta=1/\nu^\star\approx1.43$, phân bổ $P_i^\star=\theta-N_i$ cho mỗi kênh, trong khi hai bể có đáy cao hơn $\theta$ không nhận công suất nào đúng như điều kiện độ bù lỏng yêu cầu.](../img/mdl-opt-water-filling.svg)

<!--en:f6a6baeb-->
Mệnh đề giá bóng mang lại cho $\nu^\star$ một ý nghĩa kỹ thuật tức thì. Vì cực đại hóa $U$ tương đương cực tiểu hóa $-U$, việc nới lỏng ngân sách từ $P$ lên $P + v$ làm thay đổi $-U^\star$ với tốc độ $-\nu^\star$, nghĩa là $\mathrm{d}U^\star / \mathrm{d}P = \nu^\star = 1/\theta$: nhân tử tối ưu chính là tốc độ truyền thông tăng thêm trên mỗi đơn vị công suất bổ sung. Hãy tính phân bổ rót nước cho năm kênh và đối chiếu dự đoán giá bóng này với sai phân hữu hạn tại $P \pm 10^{-4}$.

<!--en:41b0307d-->
Ngân sách công suất được đáp ứng tới độ chính xác máy, ba kênh hoạt động đều dừng ở mức chung $\theta = (3 + 0.1 + 0.4 + 0.8)/3 \approx 1.4333$, còn hai kênh nhiễu lớn tại $1.6$ và $2.5$ hoàn toàn không nhận công suất đúng như điều kiện chấp nhận được đối ngẫu đòi hỏi. Hơn nữa, nhân tử $\nu^\star = 1/\theta = 0.697674$ khớp với độ nhạy sai phân hữu hạn $\mathrm{d}U^\star / \mathrm{d}P$ trên cả sáu chữ số được in ra.

<!--en:9e5deb0e-->
### Một khoảng cách đối ngẫu tường minh

<!--en:9c3ae3c3-->
Đối ngẫu yếu nghiệm đúng cho mọi bài toán, nhưng đối ngẫu mạnh thì không. Một ví dụ không lồi một chiều sẽ chỉ rõ khoảng cách này. Trên miền $\mathcal{D} = [0, 1]$, hãy xét bài toán

<!--en:5b958b5c-->
Vì hàm $f(x) = -x^2$ lõm chứ không lồi, nên bài toán trên không lồi. Tập chấp nhận được là $[0, \tfrac12]$, và giá trị cực tiểu nằm tại đầu mút bên phải, $p^\star = f(\tfrac12) = -\tfrac14$. Ta chỉ đối ngẫu hóa ràng buộc $g(x) \le 0$ và giữ $\mathcal{D} = [0, 1]$ làm ràng buộc miền cứng để cận dưới đúng trong :eqref:`eq_mdl-opt-dual-function` lấy trên $[0, 1]$ (đối ngẫu yếu vẫn áp dụng nguyên vẹn). Với mọi $\lambda \ge 0$, hàm Lagrange $\mathcal{L}(x, \lambda) = -x^2 + \lambda(x - \tfrac12)$ là hàm lõm theo $x$, nên cực tiểu của nó trên đoạn $[0, 1]$ bắt buộc phải đạt tại một trong hai đầu mút: $\mathcal{L}(0, \lambda) = -\lambda/2$ hoặc $\mathcal{L}(1, \lambda) = \lambda/2 - 1$. Do đó,

<!--en:8f787b2a-->
đây là hàm tuyến tính từng khúc và lõm, đúng như lý thuyết đảm bảo. Hai đường thẳng cắt nhau tại $\lambda^\star = 1$, nơi $d^\star = -\tfrac12 < -\tfrac14 = p^\star$: xuất hiện khoảng cách đối ngẫu dương nghiêm ngặt bằng $\tfrac14$. Hãy vẽ đồ thị $q(\lambda)$ cùng với $p^\star$ để so sánh đường cong đối ngẫu không lồi này với đồ thị bài toán gọt chuẩn ở đầu mục.

<!--en:4f77df99-->
Khác với đường cong gọt chuẩn vốn dâng lên trơn tru để chạm vào $p^\star$, đồ thị hình mái lều này đạt đỉnh tại $-\tfrac12$, thấp hơn giá trị tối ưu gốc đúng một phần tư đơn vị. Lưu ý rằng điểm chấp nhận được nghiêm ngặt hoàn toàn tồn tại – điểm $x = \tfrac14$ nằm trong phần trong của $\mathcal{D}$ với $g(\tfrac14) = -\tfrac14 < 0$ – nên khoảng cách đối ngẫu hoàn toàn do thiếu tính lồi gây ra chứ không phải do vi phạm điều kiện Slater. Quay lại phần (b) của :numref:`fig_mdl-opt-primal-dual-gap`, đường cong ảnh $\{(u, -(u + \tfrac12)^2) : u \in [-\tfrac12, \tfrac12]\}$ uốn cong xuống dưới, khiến không một đường thẳng tựa nào nằm dưới $\mathcal{A}$ có thể vươn tới $(0, p^\star)$; đường cao nhất, có hệ số góc $-1$, chỉ chứng nhận được mức $-\tfrac12$.

<!--en:95b911ce-->
Vẫn còn hai thách thức bỏ ngỏ. Thứ nhất, đối với bài toán không lồi, bài toán đối ngẫu có thể chặn dưới giá trị tối ưu nhưng không nhất thiết chạm tới nó. Thứ hai, ngay cả khi điểm yên ngựa tồn tại, việc cập nhật đồng thời $\mathbf{x}$ và $\boldsymbol{\lambda}$ có thể không hội tụ – một khó khăn trung tâm trong huấn luyện cực tiểu – cực đại. Dù việc huấn luyện toàn bộ mạng học sâu là bài toán không lồi, nhiều khối cấu thành của nó (phép chiếu, cập nhật có gọt, khớp tầng cuối và các bài toán con miền tin cậy lồi) lại là lồi, và toàn bộ kết quả trong mục này áp dụng trực tiếp cho chúng. Tuy nhiên, cho tới nay mọi suy dẫn trong chương này đều giả định số học thực chính xác; trong mục tiếp theo, chúng ta sẽ chuyển sang tìm hiểu điều gì xảy ra khi độ chính xác dấu phẩy động hữu hạn, chứ không phải bản thân thuật toán tối ưu hóa, quyết định kết quả nhận được.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:859aafdf-->
Với mọi bài toán tối ưu hóa có ràng buộc, hàm đối ngẫu Lagrange $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{x} \in \mathcal{D}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$ luôn là hàm lõm và thỏa mãn tính chất đối ngẫu yếu $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^\star$, nên mọi cách chọn $\boldsymbol{\lambda} \succeq 0$ đều chứng nhận một cận dưới cho giá trị tối ưu gốc. Khi bài toán gốc là lồi và thỏa mãn điều kiện Slater (tồn tại điểm chấp nhận được nghiêm ngặt cho mọi bất đẳng thức không affine), đối ngẫu mạnh sẽ khép kín khoảng cách ($d^\star = p^\star$) và cặp nghiệm tối ưu gốc – đối ngẫu đạt được tạo thành điểm yên ngựa của hàm Lagrange. Với các ràng buộc tuyến tính, hàm đối ngẫu rút gọn về liên hợp lồi $q(\boldsymbol{\lambda}) = -f^*(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}$, biến các cặp liên hợp như hàm log-sum-exp và âm entropy trực tiếp thành những công thức đối ngẫu. Dưới điều kiện đối ngẫu mạnh, các nhân tử tối ưu đóng vai trò giá bóng ($\lambda_i^\star = -\partial p^\star / \partial u_i$ và $\nu_j^\star = -\partial p^\star / \partial v_j$ tại mọi nơi $p^\star$ khả vi), qua đó giải thích vì sao suy giảm trọng số tương đương với ràng buộc chuẩn đối với hàm mất mát lồi, vì sao các nhân tử SVM triệt tiêu ngoài tập vector hỗ trợ và vì sao nhân tử rót nước $1/\theta$ đo tốc độ truyền thông trên mỗi đơn vị công suất. Nếu thiếu tính lồi, khoảng cách đối ngẫu dương nghiêm ngặt có thể tồn tại, như đã thấy khi cực tiểu hóa $-x^2$ trên $[0, 1]$ với ràng buộc $x \le \tfrac12$.

<!--en:2294243a-->
## Bài tập

<!--en:3cb5eba8-->
1. **Các cặp hàm liên hợp.** Hãy tính từng hàm liên hợp dưới đây từ định nghĩa ở :eqref:`eq_mdl-opt-conjugate`.
    1. $f(\mathbf{x}) = \lambda\|\mathbf{x}\|_1$ với $\lambda > 0$.
    1. $f(\mathbf{x}) = \tfrac12 \mathbf{x}^\top \mathbf{A} \mathbf{x}$ với $\mathbf{A} \succ 0$. Bất đẳng thức Fenchel–Young ở :eqref:`eq_mdl-opt-fenchel-young` phát biểu điều gì cho cặp hàm này?
    1. Hàm softplus $f(t) = \log(1 + e^t)$ trên $\mathbb{R}$. Entropy chéo nhị phân của một logit $t$ đối với nhãn mềm $p \in [0, 1]$ là $\log(1 + e^t) - pt$. Hãy dùng bất đẳng thức Fenchel–Young để chứng minh rằng đại lượng này lớn hơn hoặc bằng entropy nhị phân $H(p) = -p\log p - (1-p)\log(1-p)$, với dấu bằng xảy ra khi và chỉ khi $p = 1/(1 + e^{-t})$, tức hàm sigmoid của $t$. Hãy biểu diễn hiệu giữa hai vế dưới dạng một phân kỳ KL.
    1. Hàm hố đôi $\phi_0(x) = (x^2 - 1)^2$ trong :numref:`subsec_mdl-recognizing-convexity` (tức hàm $\phi$ ở đó khi bỏ số hạng nghiêng $x/2$) không phải là hàm lồi. Hãy tìm bao lồi dưới $\phi_0^{**}$ của nó và tập hợp những điểm mà tại đó $\phi_0^{**} < \phi_0$.

   *Phỏng theo Boyd và Vandenberghe, [Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/), Ví dụ 3.22 và 3.26.*
   :exlabel:`ex_mdl-convexity-conjugate-pairs`

<!--en:9843fc77-->
1. **Entropy cực đại và nhiệt độ.** Entropy của một vector xác suất $\mathbf{p} \in \mathbb{R}^n$ là $H(\mathbf{p}) = -\sum_i p_i \log p_i$. Bài tập này suy dẫn hàm softmax từ phía bài toán có ràng buộc.
    1. Hãy cực đại hóa $H$ dưới ràng buộc $\sum_i p_i = 1$ với một nhân tử Lagrange, tạm bỏ qua các ràng buộc dấu $p_i \ge 0$. Hãy chứng minh rằng điểm dừng duy nhất là phân phối đều. Tại sao việc bỏ qua các ràng buộc dấu lại không làm thay đổi đáp số?
    1. Cố định các điểm số $s_1, \ldots, s_n$ không đồng nhất bằng nhau cùng một mức đích $\bar s$ nằm nghiêm ngặt giữa $\min_i s_i$ và $\max_i s_i$, rồi thêm ràng buộc $\sum_i p_i s_i = \bar s$. Hãy chứng minh rằng điểm cực đại là $\mathbf{p} = \mathrm{softmax}(\beta\mathbf{s})$ ứng với một vô hướng $\beta$ được xác định bởi nhân tử của ràng buộc điểm số. Hãy chứng minh rằng điểm số trung bình theo phân phối $\mathrm{softmax}(\beta\mathbf{s})$ tăng nghiêm ngặt theo $\beta$, nên có duy nhất một giá trị $\beta$ đạt đúng mức đích.
    1. Gọi $H^\star(\bar s)$ là giá trị entropy cực đại. Hãy chứng minh rằng $\mathrm{d}H^\star / \mathrm{d}\bar s = -\beta$, nghĩa là nhân tử định giá cho ràng buộc điểm số giống hệt cách nhân tử trong :numref:`subsec_mdl-closest-point` định giá cho độ dịch $b$. Với những mức đích $\bar s$ nào thì $\beta$ nhận giá trị âm? Điều gì xảy ra với nhiệt độ softmax $1/\beta$ khi $\bar s$ tiến dần tới $\max_i s_i$?
   :exlabel:`ex_mdl-lagrangian-duality-max-entropy`

<!--en:86524813-->
1. **Chứng chỉ đối ngẫu cho bài toán cực tiểu hóa chuẩn $\ell_1$.** Bài toán theo đuổi cơ sở,

   $$\min_{\mathbf{x}}\; \|\mathbf{x}\|_1 \quad \textrm{subject to} \quad \mathbf{A}\mathbf{x} = \mathbf{b},$$

   với $\mathbf{A} \in \mathbb{R}^{m \times n}$ và $m < n$, chọn ra một nghiệm thưa của hệ phương trình tuyến tính dưới xác định. Các ràng buộc của bài toán đều là affine, nên điều kiện Slater chỉ cần một điểm chấp nhận được và bảo đảm $d^\star = p^\star$ bất cứ khi nào hệ có nghiệm. Liên hợp của chuẩn $\|\cdot\|_1$ là hàm chỉ thị của hình hộp $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le 1\}$.
    1. Hãy sử dụng dạng ràng buộc đẳng thức của :eqref:`eq_mdl-opt-dual-conjugate` để chứng minh rằng sau khi thay $\boldsymbol{\nu}$ bằng $-\boldsymbol{\nu}$, bài toán đối ngẫu có dạng $\max_{\boldsymbol{\nu}} \mathbf{b}^\top \boldsymbol{\nu}$ thỏa mãn $\|\mathbf{A}^\top \boldsymbol{\nu}\|_\infty \le 1$.
    1. Hãy giải tay cả hai bài toán cho trường hợp $\mathbf{A} = (1\;\; 2)$ và $b = 2$, rồi kiểm tra rằng $d^\star = p^\star$.
    1. Gọi $\mathbf{x}^\star$ và $\boldsymbol{\nu}^\star$ là các nghiệm tối ưu. Hãy chứng minh rằng $x_i^\star = 0$ tại mọi chỉ số có $|(\mathbf{A}^\top \boldsymbol{\nu}^\star)_i| < 1$, và $(\mathbf{A}^\top \boldsymbol{\nu}^\star)_i = \mathrm{sign}(x_i^\star)$ tại mọi chỉ số có $x_i^\star \neq 0$. Cho trước một ứng viên $\mathbf{x}$ thỏa mãn $\mathbf{A}\mathbf{x} = \mathbf{b}$. Một vector $\boldsymbol{\nu}$ phải thỏa mãn những điều kiện nào để chứng nhận $\mathbf{x}$ là nghiệm tối ưu mà không cần giải toàn bộ bài toán?

<!--en:0d13d622-->
1. **Vector hỗ trợ và giá trị đối ngẫu.** Đối với bài toán đối ngẫu SVM đã gộp độ dịch ở :eqref:`eq_mdl-opt-svm-dual-folded`, gọi $\boldsymbol{\alpha}^\star$ là nghiệm tối ưu và $\tilde{\mathbf{w}}^\star = \sum_i \alpha_i^\star y_i \tilde{\mathbf{x}}_i$.
    1. Hãy chứng minh rằng $\sum_i \alpha_i^\star = \|\tilde{\mathbf{w}}^\star\|^2$ bằng cách viết các điều kiện KKT của bài toán đối ngẫu trên góc phần tư không âm. Từ đó suy ra giá trị tối ưu đối ngẫu bằng giá trị gốc $\tfrac12 \|\tilde{\mathbf{w}}^\star\|^2$.
    1. Hãy chứng minh rằng việc xóa bỏ một điểm huấn luyện có $\alpha_j^\star = 0$ vẫn giữ nguyên tính tối ưu của các nhân tử còn lại cho bài toán thu gọn và không làm thay đổi $\tilde{\mathbf{w}}^\star$. Trong kiểm định chéo bỏ một mẫu, mô hình SVM huấn luyện trên $n - 1$ điểm còn lại sẽ phân loại điểm bị bỏ ra trong từng lượt của $n$ điểm. Hãy suy ra rằng tỷ lệ lỗi kiểm định bỏ một mẫu không vượt quá tỷ lệ các điểm có $\alpha_i^\star > 0$, đúng với mọi nghiệm tối ưu $\boldsymbol{\alpha}^\star$. Nghiệm tối ưu $\boldsymbol{\alpha}^\star$ nào mang lại cận tốt nhất?
    1. [code] Ma trận $\mathbf{Q}$ trong ô mã SVM có hạng bằng $3$. Gọi $S$ là tập bốn chỉ số có $\alpha_i^\star > 0$ và gọi $\mathbf{G}_S$ là các hàng tương ứng của `G`. Hãy tìm một vector khác không $\mathbf{d} \in \mathbb{R}^4$ sao cho $\mathbf{G}_S^\top\mathbf{d} = \mathbf{0}$ (sử dụng `np.linalg.svd` trên $\mathbf{G}_S^\top$), rồi dịch chuyển $\boldsymbol{\alpha}^\star_S + t\mathbf{d}$ về mỗi phía cho đến khi một tọa độ chạm không. Hãy kiểm chứng rằng cả hai đầu mút đều chấp nhận được đối ngẫu, cùng có giá trị đối ngẫu $\tfrac{41}{98}$ và cho cùng vector $\tilde{\mathbf{w}}^\star$. Điểm có lề bằng $1$ nào nhận $\alpha_i = 0$ tại mỗi đầu mút? Điều này cho thấy lưu ý gì khi xác định "vector hỗ trợ" chỉ dựa vào các nhân tử? (Bạn sẽ tìm được hai đầu mút là $(0, 0.204, 0, 0, 0, 0.192, 0, 0.441)$ và $(0.204, 0, 0, 0, 0, 0.273, 0, 0.359)$.)
   :exlabel:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual`

<!--en:f06790ef-->
1. [code] **Hạ – leo gradient.** ● Các phương pháp gốc – đối ngẫu và quá trình huấn luyện GAN cập nhật đồng thời biến cực tiểu hóa bằng hạ gradient và biến cực đại hóa bằng leo gradient.
    1. Đối với trò chơi song tuyến tính $\min_x \max_y\, xy$ có điểm yên ngựa tại gốc tọa độ, hãy biểu diễn phép hạ – leo đồng thời $x \leftarrow x - \eta y$ và $y \leftarrow y + \eta x$ dưới dạng một ánh xạ tuyến tính. Hãy chứng minh rằng mọi điểm khởi đầu khác không đều xoáy ra xa điểm yên ngựa với mọi $\eta > 0$. Hãy chứng minh tiếp rằng phiên bản luân phiên – trong đó phép cập nhật của $y$ sử dụng giá trị $x$ mới – là một ánh xạ tuyến tính có định thức bằng $1$. Các điểm lặp của nó vận động thế nào khi $\eta < 2$?
    1. Hãy chạy phép hạ – leo đồng thời trên hàm Lagrange $\mathcal{L}(\mathbf{x}, \nu) = \tfrac12\mathbf{x}^\top \mathbf{x} + \nu(\mathbf{a}^\top \mathbf{x} - b)$ của bài toán tìm điểm gần nhất trong :numref:`subsec_mdl-closest-point`, ở đây lấy $\mathbf{a} = (1, 2)$, $b = 1$ và xuất phát từ $\mathbf{x} = \mathbf{0}$, $\nu = 0$. Hãy tìm các cỡ bước mà tại đó dãy lặp hội tụ về $(\mathbf{x}^\star, \nu^\star)$. Hãy suy dẫn khoảng cỡ bước đó từ các trị riêng của phép cập nhật tác động lên cặp $(\mathbf{a}^\top \mathbf{x} / \|\mathbf{a}\|, \nu)$ và lên các thành phần của $\mathbf{x}$ trực giao với $\mathbf{a}$.
    1. Hãy cộng thêm $\tfrac{\epsilon}{2} x^2$ với $0 < \epsilon \le 2$ vào hàm mục tiêu của trò chơi song tuyến tính. Khi đó phép hạ – leo đồng thời hội tụ với những cỡ bước nào? Số hạng nào trong hàm Lagrange ở ý trước đóng vai trò của $\epsilon$?
   :exlabel:`ex_mdl-lagrangian-duality-descent-ascent`

<!--en:1194be41-->
1. [code] **Hàm phạt so với ràng buộc khi thiếu tính lồi.** ● Đối với hàm mất mát lồi, :numref:`subsec_mdl-weight-decay-duality` cho thấy suy giảm trọng số và ràng buộc chuẩn vạch ra cùng một tập nghiệm. Ngược lại, hãy xét hàm mất mát không lồi một chiều $\ell(w) = (w - 1)^2 (w - 3)^2 - w$, có các cực tiểu cục bộ nằm gần $w = 1.16$ và $w = 3.11$.
    1. Trên một lưới mịn của $w$, hãy tính các điểm cực tiểu có phạt $w_\lambda = \mathrm{argmin}_w\, \ell(w) + \tfrac\lambda2 w^2$ ứng với $\lambda$ trên một lưới logarit, cùng giá trị tối ưu có ràng buộc $p^\star(r) = \min \{\ell(w) : w^2 \le r^2\}$ với $r \in [0, 3.2]$. Hãy vẽ các điểm $(w_\lambda^2, \ell(w_\lambda))$ đè lên đường cong $(r^2, p^\star(r))$. Những mức ngân sách $r$ nào không bao giờ bằng chuẩn $|w_\lambda|$ của một điểm cực tiểu có phạt?
    1. Hãy chứng minh rằng $w_\lambda$ cực tiểu hóa $\ell(w) + \tfrac\lambda2 w^2$ khi và chỉ khi đường thẳng có hệ số góc $-\tfrac\lambda2$ đi qua $(w_\lambda^2, \ell(w_\lambda))$ nằm phía dưới mọi điểm thuộc tập $\{(w^2, \ell(w)) : w \in \mathbb{R}\}$. Hãy kết hợp nhận xét này với bức tranh đường thẳng tựa ở :numref:`fig_mdl-opt-primal-dual-gap` để giải thích khoảng ngân sách bị khuyết đó.
    1. Hãy chọn một ngân sách $r$ nằm trong khoảng bị khuyết sao cho ràng buộc chạm biên. Hãy tính nhân tử KKT $\lambda$ của nghiệm có ràng buộc (viết ràng buộc dưới dạng $\tfrac12 w^2 \le \tfrac12 r^2$ như trong bài học) và chỉ ra một điểm mà tại đó hàm mục tiêu có phạt ứng với $\lambda$ này đạt giá trị thấp hơn. Hãy tính khoảng cách đối ngẫu $p^\star(r) - d^\star(r)$ của bài toán có ràng buộc.
   :exlabel:`ex_mdl-lagrangian-duality-penalty-nonconvex`

<!--en:c7b7aec4-->
1. [extended] **Vận chuyển tối ưu có điều chuẩn entropy.** ●● Cho các vector xác suất $\mathbf{p} \in \mathbb{R}^n$ và $\mathbf{r} \in \mathbb{R}^m$ cùng ma trận chi phí $\mathbf{C} \in \mathbb{R}^{n \times m}$, bài toán vận chuyển tối ưu tìm kế hoạch rẻ nhất $\boldsymbol{\Gamma}$ để chuyển khối lượng $\mathbf{p}$ sang khối lượng $\mathbf{r}$,

   $$\mathrm{OT} = \min_{\boldsymbol{\Gamma} \ge 0}\; \sum_{i,j} C_{ij} \Gamma_{ij} \quad \textrm{subject to} \quad \boldsymbol{\Gamma} \mathbf{1} = \mathbf{p}, \;\; \boldsymbol{\Gamma}^\top \mathbf{1} = \mathbf{r},$$

   một bài toán quy hoạch tuyến tính gồm $nm$ biến. Điều chuẩn entropy :cite:`Cuturi.2013` cộng thêm số hạng $\varepsilon \sum_{i,j} \Gamma_{ij} (\log \Gamma_{ij} - 1)$ vào hàm mục tiêu với $\varepsilon > 0$; gọi $\boldsymbol{\Gamma}_\varepsilon$ là nghiệm tối ưu đã điều chuẩn. Nghiệm của nó thông qua phép lặp Sinkhorn được sử dụng rộng rãi để so sánh các phân phối :cite:`Peyre.Cuturi.2019`.
    1. Hãy lập hàm Lagrange với các số hạng $\boldsymbol{\phi}^\top (\mathbf{p} - \boldsymbol{\Gamma} \mathbf{1}) + \boldsymbol{\psi}^\top (\mathbf{r} - \boldsymbol{\Gamma}^\top \mathbf{1})$ cho các ràng buộc phân phối biên. Hãy chứng minh rằng $\boldsymbol{\Gamma}_\varepsilon = \mathrm{diag}(\mathbf{u})\, \mathbf{K}\, \mathrm{diag}(\mathbf{v})$ với $K_{ij} = e^{-C_{ij} / \varepsilon}$, $u_i = e^{\phi_i / \varepsilon}$ và $v_j = e^{\psi_j / \varepsilon}$. Tại sao có thể bỏ các ràng buộc dấu $\Gamma_{ij} \ge 0$ ra khỏi hàm Lagrange?
    1. Hãy chứng minh rằng hàm đối ngẫu có dạng

       $$q(\boldsymbol{\phi}, \boldsymbol{\psi}) = \mathbf{p}^\top \boldsymbol{\phi} + \mathbf{r}^\top \boldsymbol{\psi} - \varepsilon \sum_{i,j} e^{(\phi_i + \psi_j - C_{ij}) / \varepsilon},$$

       và việc cực đại hóa chính xác hàm này theo $\boldsymbol{\phi}$ khi giữ cố định $\boldsymbol{\psi}$ cho phép cập nhật Sinkhorn $\mathbf{u} = \mathbf{p} / (\mathbf{K} \mathbf{v})$ theo từng phần tử. Từ đó suy ra thuật toán Sinkhorn chính là phép leo tọa độ theo khối trên một hàm lõm và giá trị đối ngẫu của nó không bao giờ giảm. Tại sao mọi giá trị đối ngẫu đều là một cận dưới của $\mathrm{OT}$?
    1. Đặt $H(\boldsymbol{\Gamma}) = -\sum_{i,j} \Gamma_{ij} \log \Gamma_{ij}$, và công nhận rằng mọi kế hoạch chấp nhận được đều thỏa mãn $\max(H(\mathbf{p}), H(\mathbf{r})) \le H(\boldsymbol{\Gamma}) \le H(\mathbf{p}) + H(\mathbf{r})$. Hãy chứng minh rằng $0 \le \sum_{i,j} C_{ij} (\boldsymbol{\Gamma}_\varepsilon)_{ij} - \mathrm{OT} \le \varepsilon \min(H(\mathbf{p}), H(\mathbf{r}))$.
    1. Giả sử các chi phí nằm trong đoạn $[0, 1]$. Ở định dạng float64, $e^{-x}$ bị làm tròn về không khi $x$ vượt quá khoảng $745$. Với những giá trị $\varepsilon$ nào thì các phần tử của $\mathbf{K}$ có thể bị triệt tiêu về không, và khi đó điều gì xảy ra với các phép cập nhật nhân tính $\mathbf{u} = \mathbf{p} / (\mathbf{K}\mathbf{v})$? Hãy giải thích vì sao việc cập nhật trực tiếp $\boldsymbol{\phi}$ và $\boldsymbol{\psi}$ kèm theo phép tính log-sum-exp thay cho phép nhân với $\mathbf{K}$ lại tránh được sự cố này.
   :exlabel:`ex_mdl-lagrangian-duality-entropic-ot`

<!--en:35adf513-->
1. [code] **Bài toán đối ngẫu của hồi quy ridge.** Hãy viết lại bài toán $\min_{\mathbf{w}}\tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|^2 + \tfrac\lambda2\|\mathbf{w}\|^2$ với $\mathbf{A} \in \mathbb{R}^{n \times d}$ thành $\min_{\mathbf{w}, \mathbf{z}}\tfrac12\|\mathbf{z}\|^2 + \tfrac\lambda2\|\mathbf{w}\|^2$ thỏa mãn $\mathbf{A}\mathbf{w} - \mathbf{b} - \mathbf{z} = \mathbf{0}$, đi kèm nhân tử $\boldsymbol{\alpha} \in \mathbb{R}^n$.
    1. Hãy cực tiểu hóa hàm Lagrange theo $\mathbf{z}$ và $\mathbf{w}$ để thu được $\mathbf{z} = \boldsymbol{\alpha}$, $\mathbf{w} = -\mathbf{A}^\top\boldsymbol{\alpha}/\lambda$ và hàm đối ngẫu $q(\boldsymbol{\alpha}) = -\tfrac12\|\boldsymbol{\alpha}\|^2 - \tfrac1{2\lambda}\boldsymbol{\alpha}^\top\mathbf{A}\mathbf{A}^\top\boldsymbol{\alpha} - \mathbf{b}^\top\boldsymbol{\alpha}$. Tại sao đối ngẫu mạnh lại nghiệm đúng?
    1. Hãy cực đại hóa $q$ để tìm được $\boldsymbol{\alpha}^\star = -\lambda(\mathbf{A}\mathbf{A}^\top + \lambda\mathbf{I})^{-1}\mathbf{b}$ và $\mathbf{w}^\star = \mathbf{A}^\top(\mathbf{A}\mathbf{A}^\top + \lambda\mathbf{I})^{-1}\mathbf{b}$. Hãy giải thích vì sao nghiệm thu được là một tổ hợp tuyến tính của các hàng trong $\mathbf{A}$ (tương tự như vector trọng số SVM là tổ hợp của các điểm dữ liệu), và vì sao dữ liệu chỉ xuất hiện thông qua tích $\mathbf{A}\mathbf{A}^\top$.
    1. Với $n = 20$ mẫu và $d = 50$ đặc trưng, hãy kiểm chứng bằng số rằng phép giải bài toán gốc $(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ và công thức đối ngẫu khớp nhau tới khoảng $10^{-14}$, đồng thời giá trị gốc và giá trị đối ngẫu trùng nhau. Cách giải nào tiết kiệm chi phí tính toán hơn khi $n \ll d$? Việc thay $\mathbf{A}\mathbf{A}^\top$ bằng một ma trận hạt nhân sẽ mang lại mô hình gì?
   :exlabel:`ex_mdl-lagrangian-duality-ridge-dual`

<!--en:b81ac181-->
[Thảo luận](https://d2l.discourse.group/t/36860)

<!--en:5c6046df-->
Đối ngẫu<br>**hàm đối ngẫu Lagrange · đối ngẫu yếu và mạnh · điều kiện Slater · giá bóng · liên hợp Fenchel · SVM và rót nước**

<!--en:540d09bf-->
::: {.slide title="Chứng nhận tính tối ưu khi gradient khác không"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:0bb3660b-->
Giả sử bộ giải lặp cho bài toán $\min_{\|\mathbf{x}\|_2 \le 1}\tfrac12\|\mathbf{x} - \mathbf{x}_0\|_2^2$ (với $\mathbf{x}_0 = (3, 4)$) dừng lại tại điểm chấp nhận được $\mathbf{x} = (0.55, 0.835)$ với $f(\mathbf{x}) = 8.01 \ge p^\star$:

<!--en:f701a7a6-->
- **Vì sao kiểm tra không ràng buộc thất bại:** Tại điểm tối ưu có ràng buộc $\mathbf{x}^\star = (0.6, 0.8)$, ta có $\nabla f(\mathbf{x}^\star) = (-2.4, -3.2) \neq \mathbf{0}$.

<!--en:3e61db22-->
- **Chứng chỉ cận dưới đối ngẫu:** Với mọi $\lambda \ge 0$, tích $\lambda g(\mathbf{x}) \le 0$ trên hình tròn, nên cực tiểu hóa $f(\mathbf{x}) + \lambda g(\mathbf{x})$ trên toàn bộ $\mathbb{R}^2$ chứng nhận một cận dưới vững chắc $q(\lambda) \le p^\star$.

<!--en:f595dfb0-->
::: {.slide title="Gộp ràng buộc thành các cận dưới không ràng buộc"}

<!--en:1ca48427-->
[Bài toán đối ngẫu]{.kicker}

<!--en:09442e20-->
Đối với bài toán gọt chuẩn ($f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$, $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$, $\|\mathbf{x}_0\|^2 = 25$), cố định $\lambda \ge 0$ bất kỳ:

<!--en:b0f4da25-->
- **Cực tiểu hóa không ràng buộc dạng đóng:** Đặt $\nabla_{\mathbf{x}}\mathcal{L}(\mathbf{x}, \lambda) = (\mathbf{x} - \mathbf{x}_0) + \lambda\mathbf{x} = \mathbf{0}$ thu được điểm cực tiểu duy nhất $\mathbf{x}(\lambda) = \frac{\mathbf{x}_0}{1 + \lambda}$.

<!--en:a6f7d250-->
- **Tính cận dưới $q(\lambda) = \mathcal{L}(\mathbf{x}(\lambda), \lambda)$:**
  $$q(\lambda) = \frac{25}{2}\frac{\lambda^2}{(1+\lambda)^2} + \frac{\lambda}{2}\left(\frac{25}{(1+\lambda)^2} - 1\right) = \frac{25}{2}\frac{\lambda}{1 + \lambda} - \frac{\lambda}{2}$$

<!--en:396871de-->
- **Cận dưới chặt nhất:** Đặt $q'(\lambda) = \frac{25}{2(1+\lambda)^2} - \frac12 = 0$ chọn ra $\lambda^\star = 4$, tại đó $q(4) = 10 - 2 = \mathbf{8 = p^\star}$, chứng minh ngay rằng $8.01$ chỉ lệch không quá $0.01$ so với mức tối ưu.

<!--en:d8f6f97d-->
::: {.slide title="Trực quan hóa hàm đối ngẫu trên hình tròn đơn vị"}

<!--en:1ca48427-2-->
[Bài toán đối ngẫu]{.kicker}

<!--en:ef3dec2e-->
Mỗi $\lambda \ge 0$ cung cấp một cận dưới hợp lệ $q(\lambda) \le p^\star = 8$:

<!--en:b9addcaf-->
- Với $\lambda < 4$, điểm $\mathbf{x}(\lambda)$ nằm ngoài hình tròn ($g > 0$).

<!--en:4a46c5ed-->
- Với $\lambda > 4$, điểm $\mathbf{x}(\lambda)$ bị kéo hẳn vào bên trong ($g < 0$).

<!--en:37b63ff7-->
- Tại $\lambda^\star = 4$, điểm $\mathbf{x}(4) = (0.6, 0.8)$ nằm ngay trên đường tròn biên ($g = 0$).

<!--en:f521a4e5-->
::: {.slide title="Hàm đối ngẫu Lagrange luôn lõm"}

<!--en:1ca48427-3-->
[Bài toán đối ngẫu]{.kicker}

<!--en:0187b497-->
**Hàm đối ngẫu Lagrange** là cận dưới đúng không ràng buộc của $\mathcal{L}$ theo $\mathbf{x} \in \mathcal{D}$:

<!--en:a91621ee-->
- **Tính lõm phổ quát:** Với mỗi $\mathbf{x}$ cố định, hàm $\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$ là hàm affine theo $(\boldsymbol{\lambda}, \boldsymbol{\nu})$. Vì cận dưới đúng theo từng điểm của các hàm affine luôn là hàm lõm, nên **$q$ luôn lõm ngay cả khi bài toán gốc không lồi**.

<!--en:488fad6a-->
::: {.slide title="Đối ngẫu yếu và khoảng cách đối ngẫu"}

<!--en:1ca48427-4-->
[Bài toán đối ngẫu]{.kicker}

<!--en:e15cea5a-->
Cực đại hóa hàm đối ngẫu lõm trên tập nhân tử chấp nhận được đối ngẫu ($\boldsymbol{\lambda} \succeq \mathbf{0}$) xác định **bài toán đối ngẫu** lồi:

<!--en:875372b1-->
- **Chứng minh hai dòng của đối ngẫu yếu ($d^\star \le p^\star$):** Với mọi $\mathbf{x}$ chấp nhận được gốc ($g_i(\mathbf{x}) \le 0, h_j(\mathbf{x}) = 0$) và mọi cặp chấp nhận được đối ngẫu $(\boldsymbol{\lambda} \succeq \mathbf{0}, \boldsymbol{\nu})$, từng số hạng phạt thỏa mãn $\lambda_i g_i(\mathbf{x}) \le 0$ và $\nu_j h_j(\mathbf{x}) = 0$:
  $$q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{z} \in \mathcal{D}}\mathcal{L}(\mathbf{z}, \boldsymbol{\lambda}, \boldsymbol{\nu}) \le \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f(\mathbf{x}) + \sum_{i=1}^m \lambda_i g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j h_j(\mathbf{x}) \le f(\mathbf{x})$$

<!--en:78108cda-->
- **Khoảng cách đối ngẫu và chứng chỉ dừng:** Hiệu không âm $p^\star - d^\star \ge 0$ là **khoảng cách đối ngẫu**. Mọi cặp chấp nhận được đối ngẫu $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ lập tức chặn độ lệch dưới tối ưu của bất kỳ ứng viên chấp nhận được gốc $\mathbf{x}$ nào qua bất đẳng thức $f(\mathbf{x}) - p^\star \le f(\mathbf{x}) - q(\boldsymbol{\lambda}, \boldsymbol{\nu})$.

<!--en:f79c54ae-->
::: {.slide title="Điều kiện Slater và đối ngẫu mạnh"}

<!--en:ba03859a-->
[Đối ngẫu mạnh]{.kicker}

<!--en:e4ac947e-->
- **Điều kiện Slater ($\Rightarrow d^\star = p^\star$):** Nếu bài toán gốc lồi ($f, g_i$ lồi và $h_j$ affine) đồng thời tồn tại một điểm $\bar{\mathbf{x}} \in \mathrm{relint}(\mathcal{D})$ thỏa mãn $g_i(\bar{\mathbf{x}}) < 0$ (với các $g_i$ không affine), $g_i(\bar{\mathbf{x}}) \le 0$ (với các $g_i$ affine) và $h_j(\bar{\mathbf{x}}) = 0$, thì **đối ngẫu mạnh nghiệm đúng ($d^\star = p^\star$)** và tồn tại các nhân tử tối ưu đối ngẫu $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$.

<!--en:7a1b5090-->
- **Trường hợp rút gọn affine:** Khi mọi ràng buộc bất đẳng thức đều tuyến tính hoặc affine (quy hoạch tuyến tính, SVM), chỉ riêng tính chấp nhận được đã là đủ.

<!--en:142df958-->
::: {.slide title="Hình học đường thẳng tựa của đối ngẫu mạnh"}

<!--en:ba03859a-2-->
[Đối ngẫu mạnh]{.kicker}

<!--en:861c196b-->
Với một ràng buộc bất đẳng thức duy nhất $g(\mathbf{x}) \le 0$, lập tập trên đồ thị của các cặp giá trị ràng buộc và mục tiêu có thể đạt tới:

<!--en:6a1a37d9-->
- **Trực quan hóa $p^\star$ và $q(\lambda)$:** Giá trị $p^\star$ là tung độ $t$ thấp nhất của $\mathcal{A}$ trên trục tung $u = 0$. Phép tính $q(\lambda) = \inf_{(u,t)\in\mathcal{A}}(t + \lambda u)$ đẩy một đường thẳng có hệ số góc $-\lambda$ từ dưới lên cho đến khi tựa vào $\mathcal{A}$; tung độ gốc tại $u = 0$ chính là $q(\lambda)$.

<!--en:40b4247a-->
- **Vì sao tính lồi kết hợp điều kiện Slater phát huy tác dụng:** Tính lồi làm cho $\mathcal{A}$ lồi để tồn tại đường thẳng tựa tại $(0, p^\star)$; điểm Slater $u = g(\bar{\mathbf{x}}) < 0$ ngăn không cho đường thẳng đó thẳng đứng.

<!--en:0bc188e7-->
::: {.slide title="Điểm yên ngựa và tính hoán đổi cực tiểu – cực đại"}

<!--en:ba03859a-3-->
[Đối ngẫu mạnh]{.kicker}

<!--en:ef6d22c8-->
Nghiệm tối ưu gốc và đối ngẫu tương ứng với hai thứ tự lấy cực trị trong trò chơi min–max trên $\mathcal{L}$:

<!--en:11695b42-->
- **Tương đương điểm yên ngựa:** Đẳng thức $d^\star = p^\star$ với các cực trị đạt được nghiệm đúng khi và chỉ khi $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ là một điểm yên ngựa ($\mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu}) \le \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) \le \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$).

<!--en:369a91ec-->
- **Điều kiện cần KKT:** Cực tiểu hóa theo $\mathbf{x}$ cho $\nabla_{\mathbf{x}}\mathcal{L} = \mathbf{0}$, và đẳng thức $d^\star = p^\star$ buộc $\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$.

<!--en:ed1deffa-->
::: {.slide title="Trò chơi cực tiểu – cực đại trong học sâu: GAN và tính bền vững"}

<!--en:ba03859a-4-->
[Đối ngẫu mạnh]{.kicker}

<!--en:5ccc136e-->
- **Khôi phục nghiệm gốc và giảm chiều:** Khi $f$ lồi ngặt, $\mathbf{x}^\star = \mathrm{argmin}_{\mathbf{x}}\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ giúp khôi phục nghiệm gốc từ bài toán đối ngẫu gồm $n$ biến (ví dụ: SVM hạt nhân khi $n \ll d$).

<!--en:d5426d44-->
- **Bất ổn định xoáy trong GAN và huấn luyện đối kháng:** Trên trò chơi song tuyến tính $\min_x\max_y xy$, phép hạ – leo gradient đồng thời nhân bán kính thêm thừa số $\sqrt{1 + \eta^2} > 1$ ở mỗi bước, xoáy ra xa dần trừ khi được ổn định bằng phương pháp ngoại gradient hoặc giảm chấn.

<!--en:55b6a930-->
::: {.slide title="Nhân tử Lagrange dưới góc nhìn giá bóng"}

<!--en:cdaeec6a-->
[Độ nhạy và giá cả]{.kicker}

<!--en:50ad3a7f-->
Giá trị tối ưu cải thiện được bao nhiêu nếu ta nới lỏng các ràng buộc thành $g_i(\mathbf{x}) \le u_i$ và $h_j(\mathbf{x}) = v_j$? Ký hiệu $p^\star(\mathbf{u}, \mathbf{v})$ là giá trị tối ưu sau nhiễu:

<!--en:028e0d65-->
- **Cận dưới độ nhạy toàn cục:** Dưới điều kiện đối ngẫu mạnh với nghiệm tối ưu đối ngẫu $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$, mọi điểm $\mathbf{x}$ chấp nhận được cho $(\mathbf{u}, \mathbf{v})$ đều thỏa mãn:
  $$p^\star(\mathbf{0}, \mathbf{0}) = q(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) \le f(\mathbf{x}) + \sum_{i=1}^m \lambda_i^\star g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j^\star h_j(\mathbf{x}) \le f(\mathbf{x}) + \boldsymbol{\lambda}^{\star\top}\mathbf{u} + \boldsymbol{\nu}^{\star\top}\mathbf{v}$$
  Lấy cận dưới đúng trên mọi $\mathbf{x}$ chấp nhận được sau nhiễu cho ta:
  $$p^\star(\mathbf{u}, \mathbf{v}) \ge p^\star(\mathbf{0}, \mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u} - \boldsymbol{\nu}^{\star\top}\mathbf{v}$$

<!--en:2ee71d49-->
- **Giá bóng vi phân:** Tại những nơi $p^\star(\mathbf{u}, \mathbf{v})$ khả vi quanh $(\mathbf{0}, \mathbf{0})$,
  $$\lambda_i^\star = -\frac{\partial p^\star}{\partial u_i}(\mathbf{0}, \mathbf{0}), \qquad \nu_j^\star = -\frac{\partial p^\star}{\partial v_j}(\mathbf{0}, \mathbf{0})$$

<!--en:da50e5fc-->
::: {.slide title="Tính tương đương giữa suy giảm trọng số và ngân sách chuẩn"}

<!--en:cdaeec6a-2-->
[Độ nhạy và giá cả]{.kicker}

<!--en:75e10d57-->
Với hàm lồi $\ell(\mathbf{w})$, việc cộng thêm số hạng phạt chuẩn $\ell_2$ tương đương theo toàn bộ đường nghiệm với việc ràng buộc trọng số trong một hình cầu chuẩn:

<!--en:17c7c1c0-->
- **Điều kiện dừng KKT trùng khớp:** Cả hai bài toán đều có chung phương trình $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$.

<!--en:99d55019-->
- **Tương ứng song ánh:** Điểm cực tiểu có phạt $\mathbf{w}_\lambda$ giải bài toán hình cầu bán kính $r = \|\mathbf{w}_\lambda\|_2$, và nhân tử của hình cầu thỏa mãn $\lambda^\star = -\partial p^\star/\partial(\tfrac12 r^2)$.

<!--en:18ad2d61-->
::: {.slide title="Kiểm chứng số: hàm phạt so với phép chiếu lên hình cầu"}

<!--en:cdaeec6a-3-->
[Độ nhạy và giá cả]{.kicker}

<!--en:754fc022-->
Trên hàm mất mát bình phương tối thiểu lồi $\ell(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|_2^2$ (cỡ $30 \times 5$), ta giải bài toán ridge có phạt ở dạng đóng với $\lambda \in \{0.1, 1.0, 10.0\}$, đặt $r = \|\mathbf{w}_\lambda\|_2$ và chạy PGD trên hình cầu bán kính $r$:

<!--en:2c96b715-->
- PGD trên hình cầu chuẩn khôi phục nghiệm có phạt $\mathbf{w}_\lambda$ tới độ chính xác máy ($10^{-16}$), và nhân tử khôi phục từ $-\mathbf{w}^\top\nabla\ell(\mathbf{w})/r^2$ khớp với $\lambda$ trên cả sáu chữ số thập phân.

<!--en:96041f54-->
::: {.slide title="Liên hợp lồi Fenchel: đường thẳng tựa"}

<!--en:d2ab5ffe-->
[Liên hợp lồi]{.kicker}

<!--en:65a75c17-->
**Liên hợp lồi** (hay liên hợp Fenchel) $f^*(\mathbf{y})$ mã hóa hàm $f(\mathbf{x})$ thông qua tung độ gốc của các siêu phẳng tựa có độ dốc $\mathbf{y}$:

<!--en:28214bb8-->
- **Luôn lồi và tính song liên hợp:** Hàm $f^*$ là cận trên đúng theo từng điểm của các hàm affine theo $\mathbf{y}$, nên luôn lồi. Nếu $f$ chính thường, đóng và lồi thì $f^{**} = f$.

<!--en:dd0b2ccc-->
- **Bất đẳng thức Fenchel–Young ($\forall\,\mathbf{x}, \mathbf{y}$):**
  $$\mathbf{y}^\top\mathbf{x} \le f(\mathbf{x}) + f^*(\mathbf{y})$$
  Với hàm $f$ lồi và khả vi, dấu bằng xảy ra khi và chỉ khi $\mathbf{y} = \nabla f(\mathbf{x})$.

<!--en:6e5df341-->
::: {.slide title="Bốn cặp liên hợp Fenchel thiết yếu"}

<!--en:d2ab5ffe-2-->
[Liên hợp lồi]{.kicker}

<!--en:1847b3ff-->
- **Hàm bậc hai:** Hàm $\tfrac12\|\mathbf{x}\|_2^2$ tự liên hợp ($\tfrac12\|\mathbf{y}\|_2^2$), còn $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ (với $\mathbf{A} \succ \mathbf{0}$) có liên hợp là $\tfrac12\mathbf{y}^\top\mathbf{A}^{-1}\mathbf{y}$.

<!--en:7af9ec43-->
- **Hàm mũ đối ngẫu $\leftrightarrow$ entropy:** Hàm $f(x) = e^x$ có liên hợp $f^*(y) = y\log y - y$ với $y > 0$ (đạt được tại $x^\star = \log y$).

<!--en:149fc90c-->
- **Hàm phạt $\ell_1$ đối ngẫu $\leftrightarrow$ hình hộp $\ell_\infty$:** Hàm $f(\mathbf{x}) = \lambda\|\mathbf{x}\|_1$ có liên hợp là $I_{\{\|\mathbf{y}\|_\infty \le \lambda\}}(\mathbf{y})$.

<!--en:775bb9c9-->
::: {.slide title="Đối ngẫu một dòng cho bài toán ràng buộc tuyến tính"}

<!--en:d2ab5ffe-3-->
[Liên hợp lồi]{.kicker}

<!--en:61bf9ddb-->
Với mọi bài toán ràng buộc tuyến tính $\min_{\mathbf{x}} f(\mathbf{x})$ thỏa mãn $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$ (hoặc $\mathbf{A}\mathbf{x} = \mathbf{b}$), hàm đối ngẫu $q(\boldsymbol{\lambda})$ rút gọn trực tiếp về liên hợp Fenchel $f^*$:

<!--en:8760bba9-->
- **Ví dụ minh họa (điểm gần nhất trên nửa mặt phẳng):** Cực tiểu hóa $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|_2^2$ với ràng buộc $\mathbf{a}^\top\mathbf{x} \le b$, trong đó $\mathbf{a} = (1, 2)$ (có $\|\mathbf{a}\|^2 = 5$) và $b = -1$.

<!--en:8f97ead0-->
- **Đối ngẫu một dòng qua $f^*(\mathbf{y}) = \tfrac12\|\mathbf{y}\|_2^2$:**
  $$q(\lambda) = -f^*(-\lambda\mathbf{a}) - b\lambda = -\tfrac12\lambda^2\|\mathbf{a}\|_2^2 - b\lambda = \lambda - \tfrac52\lambda^2 \quad (\lambda \ge 0)$$

<!--en:742ac6eb-->
- Đặt $q'(\lambda) = 1 - 5\lambda = 0$ cho $\lambda^\star = \tfrac15$, $d^\star = p^\star = \tfrac{1}{10}$ và nghiệm tối ưu gốc $\mathbf{x}^\star = -\lambda^\star\mathbf{a} = (-0.2, -0.4)$.

<!--en:f59a4c1d-->
::: {.slide title="Hàm log-sum-exp và âm entropy Shannon"}

<!--en:d2ab5ffe-4-->
[Liên hợp lồi]{.kicker}

<!--en:c9be4cad-->
Liên hợp Fenchel của hàm $\mathrm{lse}(\mathbf{x}) = \log\sum_{i=1}^n e^{x_i}$ là âm entropy Shannon trên đơn hình xác suất $\Delta$:

<!--en:fd0dbf9d-->
- **Quy luật biến phân song liên hợp ($\mathrm{lse}^{**} = \mathrm{lse}$):** Ta có $\mathrm{lse}(\mathbf{x}) = \max_{\mathbf{p} \in \Delta}(\mathbf{p}^\top\mathbf{x} + H(\mathbf{p}))$, đạt cực đại duy nhất tại $\mathbf{p}^\star = \mathrm{softmax}(\mathbf{x})$.

<!--en:8ef88646-->
::: {.slide title="Thiết lập bài toán đối ngẫu máy vector hỗ trợ (SVM)"}

<!--en:158c57bf-->
[Ví dụ đối ngẫu: SVM]{.kicker}

<!--en:f2f8fe4e-->
Với tập dữ liệu tách được tuyến tính $\{(\mathbf{x}_i, y_i)\}_{i=1}^n$ có $y_i \in \{\pm 1\}$, mô hình SVM lề cứng cực đại hóa lề hình học $2/\|\mathbf{w}\|_2$ bằng cách giải bài toán quy hoạch toàn phương lồi:

<!--en:57672f7c-->
- **Lập và cực tiểu hóa hàm Lagrange ($\alpha_i \ge 0$):**
  $$\mathcal{L}(\mathbf{w}, b, \boldsymbol{\alpha}) = \tfrac12\|\mathbf{w}\|_2^2 + \sum_{i=1}^n \alpha_i\big(1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)\big)$$
  1. **Cực tiểu hóa theo $b$:** Đạo hàm $\partial_b\mathcal{L} = -\sum_{i=1}^n \alpha_i y_i = 0$ (nếu không thì $\inf_b \mathcal{L} = -\infty$).
  2. **Cực tiểu hóa theo $\mathbf{w}$:** Gradient $\nabla_{\mathbf{w}}\mathcal{L} = \mathbf{w} - \sum_{i=1}^n \alpha_i y_i \mathbf{x}_i = \mathbf{0} \implies \mathbf{w}^\star = \sum_{i=1}^n \alpha_i^\star y_i \mathbf{x}_i$.

<!--en:c1d32d3d-->
::: {.slide title="Vector hỗ trợ và thủ thuật hạt nhân"}

<!--en:158c57bf-2-->
[Ví dụ đối ngẫu: SVM]{.kicker}

<!--en:3b063b7b-->
Thay $\mathbf{w}^\star = \sum_i \alpha_i^\star y_i \mathbf{x}_i$ và $\sum_i \alpha_i y_i = 0$ vào $\mathcal{L}$ thu được **bài toán đối ngẫu SVM**:

<!--en:3d50d0bf-->
- **Tính thưa của vector hỗ trợ:** Theo điều kiện độ bù lỏng, $\alpha_i^\star > 0$ chỉ xảy ra tại các điểm chạm biên trên lề $y_i(\mathbf{w}^{\star\top}\mathbf{x}_i + b^\star) = 1$.

<!--en:f780dc02-->
- **Thủ thuật hạt nhân:** Quá trình huấn luyện và dự đoán chỉ phụ thuộc vào $\mathbf{x}_i$ thông qua các tích vô hướng $\mathbf{x}_i^\top\mathbf{x}_j \mapsto k(\mathbf{x}_i, \mathbf{x}_j)$.

<!--en:3207b5fb-->
::: {.slide title="Giải bài toán đối ngẫu SVM bằng leo gradient có chiếu"}

<!--en:158c57bf-3-->
[Ví dụ đối ngẫu: SVM]{.kicker}

<!--en:0ed65246-->
Gộp độ dịch $b$ vào $\tilde{\mathbf{w}} = (\mathbf{w}, b)$ với $\tilde{\mathbf{x}}_i = (\mathbf{x}_i, 1)$ biến bài toán đối ngẫu thành $\max_{\boldsymbol{\alpha} \succeq \mathbf{0}}\big(\mathbf{1}^\top\boldsymbol{\alpha} - \tfrac12\boldsymbol{\alpha}^\top\mathbf{Q}\boldsymbol{\alpha}\big)$ trên góc phần tư không âm, giải được bằng leo gradient có chiếu:

<!--en:b00c4e70-->
- Cả $4$ nhân tử dương đều nằm tại lề $1.0000$, và $p^\star = d^\star = 41/98 \approx 0.418367$ với khoảng cách đối ngẫu $10^{-16}$.

<!--en:c10b61ee-->
::: {.slide title="Phân bổ công suất kiểu rót nước qua các kênh"}

<!--en:bc8a5ac0-->
[Ví dụ đối ngẫu: rót nước]{.kicker}

<!--en:c11bcb6d-->
Chia tổng công suất $P > 0$ cho $n$ kênh có sàn nhiễu $N_i > 0$ nhằm cực đại hóa tổng dung lượng Shannon:

<!--en:c63d1530-->
- **Điều kiện dừng KKT:** Với nhân tử $\nu$ gắn cho $\sum_i P_i = P$ và $\lambda_i \ge 0$ gắn cho $-P_i \le 0$ ($\lambda_i P_i = 0$), điều kiện dừng đòi hỏi $\frac{1}{N_i + P_i} = \nu - \lambda_i$.

<!--en:d9cce500-->
- **Mực nước đồng nhất $\theta = 1/\nu^\star$:** Các kênh hoạt động được rót đầy tới mức $\theta$ ($P_i^\star = \max(\theta - N_i,\, 0)$), trong đó $\theta$ là nghiệm của phương trình:
  $$\sum_{i=1}^n \max(\theta - N_i,\, 0) = P$$

<!--en:142662f4-->
::: {.slide title="Kiểm chứng quy tắc rót nước và giá bóng"}

<!--en:bc8a5ac0-2-->
[Ví dụ đối ngẫu: rót nước]{.kicker}

<!--en:325c41bb-->
Với các sàn nhiễu $\mathbf{N} = (0.1, 0.4, 0.8, 1.6, 2.5)$ và tổng ngân sách $P = 3.0$, phương pháp chia đôi tìm ra mực nước $\theta$ và kiểm chứng rằng nhân tử Lagrange $\nu^\star = 1/\theta$ bằng đúng dung lượng biên $\mathrm{d}U^\star / \mathrm{d}P$:

<!--en:3292990f-->
- Ba kênh ít nhiễu nhất được làm đầy tới $N_i + P_i^\star = \theta = 1.433333$, hai kênh nhiều nhiễu ($N_i > \theta$) không nhận công suất ($P_4^\star = P_5^\star = 0$), và $\nu^\star = 1/\theta = 0.697674$ khớp với $\mathrm{d}U^\star/\mathrm{d}P$ tới sáu chữ số.

<!--en:23951907-->
::: {.slide title="Khi đối ngẫu mạnh thất bại: khoảng cách đối ngẫu tường minh"}

<!--en:87f9b99b-->
[Đối ngẫu không lồi]{.kicker}

<!--en:70c8d4fc-->
Để thấy vì sao đối ngẫu mạnh cần tính lồi, hãy cực tiểu hóa hàm mục tiêu *lõm* $f(x) = -x^2$ trên $\mathcal{D} = [0, 1]$ với ràng buộc $g(x) = x - \tfrac12 \le 0$ ($p^\star = f(\tfrac12) = -\tfrac14$):

<!--en:e61145f4-->
- Dù $x = 1/4$ chấp nhận được nghiêm ngặt ($g(1/4) = -1/4 < 0$), tính phi lồi vẫn để lại một khoảng cách đối ngẫu dương nghiêm ngặt $p^\star - d^\star = 1/4$.

<!--en:72a18dda-->
::: {.slide title="Kiểm tra khái niệm: cận đối ngẫu, giá cả và mực nước"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:aad51b96-->
Hãy kiểm tra mức độ hiểu của bạn về chứng chỉ đối ngẫu, giá bóng và quy tắc rót nước:

<!--en:24bd50c0-->
1. Trong bài toán gọt chuẩn trên hình tròn ($p^\star = 8$), bộ giải dừng tại một điểm chấp nhận được có $f(\mathbf{x}) = 8.01$. Không cần tìm $\lambda^\star = 4$, nhân tử chưa tối ưu $\lambda = 3$ ($q(3) = 7.875$) chứng nhận cận độ lệch dưới tối ưu bằng bao nhiêu?

<!--en:fa0e6d78-->
2. Bài toán gọt điểm $(3, 4)$ về hình tròn đơn vị ($\tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$) có $p^\star(0) = 8$ và nhân tử tối ưu $\lambda^\star = 4$. Nếu nới lỏng ràng buộc thêm $u = \tfrac12$ (mở rộng hình tròn tới bán kính $r = \sqrt{2}$), giá bóng bảo đảm cận dưới nào cho $p^\star(\tfrac12)$, và cận đó so với giá trị thực $p^\star(\tfrac12)$ ra sao?

<!--en:4a34f4e3-->
3. Trong bài toán rót nước với các sàn nhiễu $(0.1, 0.4, 0.8, 1.6, 2.5)$, làm thế nào ta tính nhẩm được chính xác mực nước $\theta = 1.433333$ ứng với $P = 3$?

<!--en:e41de942-->
**Đáp án:** **(1)** Đối ngẫu yếu bảo đảm $p^\star \ge q(3) = 7.875$, chứng nhận ngay lập tức rằng $f(\mathbf{x}) - p^\star \le 8.01 - 7.875 = \mathbf{0.135}$. **(2)** Cận độ nhạy toàn cục bảo đảm $p^\star(\tfrac12) \ge p^\star(0) - \lambda^\star u = 8 - 4(\tfrac12) = \mathbf{6.00}$. Giá trị tối ưu mới chính xác là $\tfrac12(5 - \sqrt{2})^2 \approx \mathbf{6.43} > 6.00$. **(3)** Dự đoán rằng $3$ kênh ít nhiễu nhất hoạt động, ta có $\sum_{i=1}^3(\theta - N_i) = 3\theta - (0.1 + 0.4 + 0.8) = 3 \implies 3\theta = 4.3 \implies \theta = \mathbf{4.3/3 \approx 1.4333}$, hoàn toàn nhất quán vì $0.8 < 1.4333 < 1.6$.

<!--en:2c677b90-->
::: {.slide title="Tóm tắt: đối ngẫu Lagrange và hàm liên hợp"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:ac4e390e-->
| Khái niệm / định lý | Phát biểu toán học | Giả thiết yêu cầu | Ý nghĩa thực tiễn |

<!--en:3f9e48a0-->
| **Hàm đối ngẫu Lagrange $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$** | $\inf_{\mathbf{x} \in \mathcal{D}}\big(f(\mathbf{x}) + \sum_i \lambda_i g_i(\mathbf{x}) + \sum_j \nu_j h_j(\mathbf{x})\big)$ | Không cần | Luôn lõm theo $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ ngay cả khi bài toán gốc không lồi |

<!--en:8503bd9b-->
| **Đối ngẫu yếu** | $d^\star = \sup_{\boldsymbol{\lambda} \succeq \mathbf{0}, \boldsymbol{\nu}} q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^\star$ | Không cần | Mọi cặp chấp nhận được đối ngẫu $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ đều chứng nhận cận dưới cho $p^\star$ |

<!--en:32eadba3-->
| **Đối ngẫu mạnh (Slater)** | $d^\star = p^\star$ và điểm yên ngựa của $\mathcal{L}$ | Bài toán gốc lồi + điểm trong nghiêm ngặt $\bar{\mathbf{x}}$ | Khoảng cách đối ngẫu bằng không; điều kiện KKT vừa cần vừa đủ |

<!--en:f2c8c8ba-->
| **Giá bóng** | $p^\star(\mathbf{u}, \mathbf{v}) \ge p^\star(\mathbf{0}, \mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u} - \boldsymbol{\nu}^{\star\top}\mathbf{v}$ | Đối ngẫu mạnh ($d^\star = p^\star$) | $\lambda_i^\star = -\partial p^\star/\partial u_i$; đồng nhất suy giảm trọng số với ngân sách chuẩn |

<!--en:25c79312-->
| **Liên hợp Fenchel $f^*(\mathbf{y})$** | $\sup_{\mathbf{x}}(\mathbf{y}^\top\mathbf{x} - f(\mathbf{x}))$; $\mathbf{y}^\top\mathbf{x} \le f(\mathbf{x}) + f^*(\mathbf{y})$ | $f^{**} = f$ nếu chính thường, đóng và lồi | Đối ngẫu ràng buộc tuyến tính là $-f^*(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}$; $\mathrm{lse}^* = -H$ |
