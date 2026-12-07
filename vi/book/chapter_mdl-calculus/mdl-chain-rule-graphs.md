<!--en:79fa9fa0-->
# Quy tắc dây chuyền trên đồ thị tính toán

<!--en:9b276d51-->
Mỗi bước huấn luyện trong cuốn sách này đều bắt đầu bằng một lời gọi duy nhất, `backward()` hoặc `grad`, trả về độ dốc của hàm mất mát theo từng trọng số trong mạng. Trong :numref:`sec_mdl-multivariable_calculus`, chúng ta đã thấy những độ dốc ấy có ý nghĩa gì: hợp lại, chúng tạo thành gradient, vector dự đoán mức thay đổi của hàm mất mát dưới bất kỳ dịch chuyển đồng thời nhỏ nào của các tham số. Điều còn chưa giải thích là bằng cách nào một chương trình tính được hàng triệu độ dốc như vậy chỉ trong khoảng thời gian tương đương vài lần tính giá trị mạng. Cách làm ngây thơ, dịch nhẹ từng trọng số một rồi chạy lại mạng cho mỗi nhiễu loạn, đòi hỏi một lượt chạy riêng cho từng trọng số và nhanh chóng trở nên bất khả thi.

<!--en:1cc5c285-->
Quy tắc dây chuyền làm tốt hơn thế rất nhiều, và lý do rất dễ nhận ra ngay cả trước khi viết bất kỳ biểu thức đại số nào. Mạng nơ-ron là phép hợp sâu của những hàm đơn giản, nên đạo hàm theo vô số trọng số của nó dùng chung gần như toàn bộ phần việc tính toán: ảnh hưởng của mọi trọng số đều phải đi qua các tầng phía sau để tới được hàm mất mát. Một công thức lồng nhau đơn lẻ che khuất cấu trúc dùng chung này, trong khi *đồ thị tính toán* (computational graph) phơi bày nó rõ ràng: mỗi nút biểu diễn một giá trị trung gian và mỗi cạnh có hướng biểu diễn một quan hệ phụ thuộc trực tiếp. Nhìn trên đồ thị, quy tắc dây chuyền trở thành tổng trên các đường đi, và việc tận dụng phần tính toán chung quy về chọn cách nhóm tổng đó. Nhóm các đường đi ngược từ đầu ra về trước sẽ cho đạo hàm theo mọi đầu vào chỉ trong một lượt duyệt. Cách nhóm ấy chính là lan truyền ngược.

<!--en:d586f615-->
Để mọi bước đều cụ thể và dễ kiểm tra bằng tay, chúng ta làm việc xuyên suốt trên các đồ thị nhỏ gồm những biến vô hướng nhận giá trị nguyên. Toàn bộ phần xây dựng dựa trên một kết quả duy nhất từ :numref:`sec_mdl-multivariable_calculus`: gần bất kỳ điểm nào mà hàm số khả vi, độ biến thiên của nó xấp xỉ bằng tích vô hướng giữa bước dịch chuyển và gradient, tức mô hình tuyến tính của :numref:`subsec_mdl-gradient`. Mở rộng ý tưởng này sang các tầng ánh xạ từ vector sang vector và đo chi phí tính toán trên mạng thực tế sẽ được trình bày trong hai mục kế tiếp.

<!--en:c290ea67-->
## Quy tắc dây chuyền dưới dạng tổng theo đường đi

<!--en:1672aa14-->
### Đồ thị của các đại lượng vô hướng

<!--en:d0d323f9-->
Hãy bắt đầu bằng một ví dụ cụ thể đủ nhỏ để lần theo trọn vẹn bằng tay. Bốn đầu vào vô hướng $w, x, y, z$ đi qua hai tầng biến trung gian để tạo ra một đầu ra vô hướng duy nhất:

<!--en:8e2b508f-->
Các phương trình này xác định một đồ thị có hướng không chu trình (:numref:`fig_mdl-chain-1`), trong đó mỗi nút lưu một giá trị trung gian và mỗi mũi tên biểu thị một phụ thuộc hàm trực tiếp. Phép bình phương ở đây không có gì đặc biệt; ta chọn chúng đơn giản vì chúng giữ cho mọi giá trị trung gian và đạo hàm đều là số nguyên chính xác. Xuyên suốt mục này, $f$ ký hiệu đầu ra vô hướng của đồ thị đang xét.

<!--en:77989587-->
![Đồ thị phụ thuộc của :eqref:`eq_mdl-multi_func_def`: mỗi nút biểu diễn một biến và mỗi cạnh có hướng biểu diễn một phụ thuộc hàm trực tiếp.](../img/mdl-cal-chain-net1.svg)

<!--en:1a33eb2a-->
### Hai đường đi qua một bước hợp hàm

<!--en:e8af79fb-->
Trước khi xử lý toàn bộ đồ thị, hãy xét riêng bước hợp hàm cuối cùng $f(u(a,b), v(a,b))$ và hỏi xem $f$ phản ứng thế nào khi ta dịch nhẹ $a$ một lượng nhỏ $\epsilon$. Cả hai nút trung gian đều cảm nhận nhiễu loạn này theo đạo hàm riêng của chúng: $u$ dịch thành $u + \epsilon\frac{\partial u}{\partial a}$ và $v$ dịch thành $v + \epsilon\frac{\partial v}{\partial a}$. Thay cả hai độ dịch vào xấp xỉ tuyến tính bậc nhất (:numref:`subsec_mdl-gradient`) của $f$ cho ta

<!--en:e949353b-->
Đọc hệ số của $\epsilon$ cho ta đạo hàm của hàm hợp theo $a$, chính là quy tắc dây chuyền nhiều biến:

<!--en:50a33455-->
Hãy lưu ý hai ký hiệu vi phân khác nhau; từ đây trở đi chúng ta sẽ phân biệt chúng thật nghiêm ngặt. Ký hiệu cong $\partial$ biểu thị đạo hàm của hàm định nghĩa tại một nút đơn lẻ theo một đối số trực tiếp của nó khi giữ cố định các đối số còn lại. Ký hiệu thẳng đứng $\mathrm{d}$ biểu thị đạo hàm *toàn phần* $\mathrm{d}f/\mathrm{d}a$, cho phép mọi biến xuôi dòng phía sau $a$ cùng thay đổi theo. (Đối với nút đầu vào, đạo hàm toàn phần trùng với đạo hàm riêng thông thường của $f$ khi xem như một hàm chỉ của các đầu vào.) Về mặt hình học, có hai *đường đi* có hướng mà qua đó $a$ tác động lên $f$, cụ thể là $a \to u \to f$ và $a \to v \to f$. Mỗi đường đi đóng góp tích các đạo hàm dọc theo những cạnh của nó, và đạo hàm toàn phần cộng các đóng góp đó trên mọi đường đi.

<!--en:2b3a028d-->
Cách suy dẫn này song hành với chứng minh một biến của quy tắc dây chuyền (:numref:`sec_mdl-derivative_table`): ta đưa biến thiên tuyến tính của các hàm bên trong vào mô hình tuyến tính của hàm bên ngoài. Tuy nhiên, vì hai biến dịch chuyển đồng thời, $f$ phải *khả vi* tại $(u, v)$ chứ không chỉ đơn thuần có các đạo hàm riêng. Hãy nhớ lại phản ví dụ $2xy/(x^2+y^2)$ từ :numref:`subsec_mdl-gradient`: dọc theo đường chéo $x = y = t$, cả hai đạo hàm riêng đều triệt tiêu tại gốc tọa độ, nên quy tắc dây chuyền sẽ dự đoán đạo hàm bằng $0$ tại $t = 0$, trong khi hàm số thực chất nhảy gián đoạn từ $0$ lên $1$ tại đó.

<!--en:c5d798b3-->
### Đạo hàm cạnh và đạo hàm toàn phần

<!--en:f322f94e-->
Lập luận tương tự mở rộng bằng quy nạp cho bất kỳ đồ thị có hướng không chu trình nào. Ta định nghĩa *đạo hàm cạnh* (edge derivative) của một nút theo một nút cha của nó là đạo hàm riêng của hàm tại nút đó theo nút cha ấy khi giữ cố định tất cả các nút cha còn lại. Khi đó, đạo hàm toàn phần của đầu ra $f$ theo đầu vào $x$ là

<!--en:61a80f28-->
Diễn đạt bằng lời, mỗi đường đi có hướng từ $x$ tới $f$ nhân các tốc độ biến thiên cục bộ dọc theo những cạnh của nó, và đạo hàm toàn phần cộng tất cả các tích theo đường đi đó lại với nhau.

<!--en:8dbb8527-->
Một đồ thị có kết nối tắt làm sáng tỏ vì sao không bao giờ được nhầm lẫn đạo hàm cạnh với đạo hàm toàn phần. Hãy xét hệ năm nút

<!--en:aef4de5c-->
Ở đây $f$ phụ thuộc vào $r$ và $s$, đồng thời phụ thuộc trực tiếp vào $p$ qua một cạnh tắt (:numref:`fig_mdl-chain-2`). Hệ quả là đầu vào $y$ đi tới $f$ dọc theo ba đường đi phân biệt: $y \to p \to r \to f$, nhánh tắt $y \to p \to f$ và $y \to q \to s \to f$. Các đạo hàm cạnh cục bộ lần lượt là $\partial f/\partial r = \partial f/\partial p = \partial f/\partial s = 1$, $\partial r/\partial p = 2p$, $\partial s/\partial q = 2q$, $\partial p/\partial y = 1$ và $\partial q/\partial y = -1$. Cộng ba tích theo đường đi cho ta

<!--en:fc5cf4d8-->
Ta có thể kiểm tra trực tiếp kết quả này bằng cách thế mọi biến vào $f$: $f = (x+y)^2 + (x+y) + (x-y)^2$, có đạo hàm theo $y$ quả thực bằng $1 + 4y$. Tại $(x, y) = (1, 2)$, ta có $p = 3$ và $q = -1$, nên ba đường đi đóng góp $6 + 1 + 2 = 9 = 1 + 4 \cdot 2$. Hãy chú ý sự khác biệt sắc nét tại nút $p$: đạo hàm *cạnh* $\partial f/\partial p$ chỉ bằng $1$ (khi giữ $r$ cố định), trong khi đạo hàm *toàn phần* $\mathrm{d}f/\mathrm{d}p$ tính đến cả cạnh tắt lẫn nhánh gián tiếp đi qua $r$, cho giá trị $2p + 1 = 7$. Nhầm lẫn hai đại lượng này là sai lầm phổ biến nhất khi áp dụng quy tắc dây chuyền nhiều biến.

<!--en:9d185778-->
![Đồ thị phụ thuộc của :eqref:`eq_mdl-multi_func_def_2`: đầu vào $y$ đi tới $f$ theo ba đường đi, gồm $y\to p\to r\to f$, cạnh tắt $y\to p\to f$ và $y\to q\to s\to f$.](../img/mdl-cal-chain-net2.svg)

<!--en:1d9f6bb7-->
Góc nhìn tổng theo đường đi này cũng giải thích cách gradient di chuyển qua các kiến trúc sâu. Những cơ chế đóng hoặc mở đường đi, chẳng hạn các cổng trong mạng LSTM (:numref:`sec_lstm`) hay các kết nối tắt trong mạng phần dư (:numref:`sec_resnet`), định hình trực tiếp quá trình học bằng cách kiểm soát đường đi nào truyền tín hiệu gradient ngược về các tầng phía trước.

<!--en:c3c9823b-->
## Lan truyền ngược

<!--en:5cbd0f46-->
Xét như một đồng nhất thức toán học, tổng theo đường đi :eqref:`eq_mdl-chain-rule-paths` hoàn toàn tổng quát: nó cho mọi đạo hàm trên mọi đồ thị tính toán. Tuy nhiên, nếu dùng nguyên xi làm thuật toán thì vô vọng, bởi số lượng đường đi có thể tăng theo hàm mũ theo chiều sâu. Ngay cả một chuỗi đơn giản gồm $m$ chặng với hai nút song song ở mỗi chặng cũng đã chứa tới $2^m$ đường đi từ đầu đến cuối. May mắn là các đường đi ấy chồng lấp nhau rất nhiều, và bất kỳ tích con nào được nhiều đường đi dùng chung cũng chỉ cần tính một lần duy nhất. Thứ tự ta đặt các tích con dùng chung đó ra làm nhân tử quyết định chi phí tính toán.

<!--en:b052fdcc-->
### Chế độ xuôi

<!--en:0d53ea45-->
Hãy so sánh hai cách đặt nhân tử cho tổng đường đi trên hàm bốn đầu vào :eqref:`eq_mdl-multi_func_def` tại điểm $(w, x, y, z) = (1, 1, -2, 1)$. Một *lượt lan truyền xuôi* tính giá trị các nút theo thứ tự tô-pô: $a = 1^2 = 1$, $b = 3^2 = 9$, $u = 10^2 = 100$, $v = (-8)^2 = 64$ và $f = 164^2 = 26896$. Từ giá trị các nút này, ta đọc ra toàn bộ các đạo hàm cạnh cục bộ:

<!--en:6fe669d2-->
Mỗi đạo hàm cạnh là một con số cục bộ được tính hoàn toàn từ một nút và các nút cha trực tiếp của nó.

<!--en:0de02097-->
Để tìm $\mathrm{d}f/\mathrm{d}w$, hãy để ý rằng cả bốn đường đi từ $w$ tới $f$ trước hết đều đi qua $a$ hoặc $b$, rồi sau đó đi qua $u$ hoặc $v$. Đặt nhân tử chung cho các đường đi theo chiều xuôi từ đầu vào $w$ qua đồ thị cho ta

<!--en:fc39b061-->
Hai tổng trong ngoặc đơn giản là $\mathrm{d}u/\mathrm{d}w = 160$ và $\mathrm{d}v/\mathrm{d}w = 64$, tức đạo hàm toàn phần của các nút trung gian theo $w$. Lan truyền độ nhạy đối với một đầu vào theo chiều xuôi qua đồ thị theo cách này được gọi là *chế độ xuôi* (forward mode). Ta có thể kiểm chứng phép tính này bằng Python thuần:

<!--en:01324504-->
Chế độ xuôi trả về $\mathrm{d}f/\mathrm{d}w = 73472$, nhưng không đạo hàm trung gian nào của nó tái sử dụng được cho $x$, $y$ hay $z$: cả $\mathrm{d}u/\mathrm{d}w$ lẫn $\mathrm{d}v/\mathrm{d}w$ đều gắn riêng với mình $w$. Vì việc huấn luyện mạng nơ-ron đòi hỏi đạo hàm của một hàm mất mát vô hướng duy nhất theo mọi tham số, tính lần lượt từng đầu vào một sẽ bỏ phí phần lớn cấu trúc dùng chung.

<!--en:bdf523ee-->
### Biến liên hợp và lượt lan truyền ngược

<!--en:d99fe186-->
Cách khắc phục là đảo ngược góc nhìn: giữ cố định đầu ra thay vì đầu vào. Chế độ xuôi cố định một đầu vào rồi hỏi mọi nút xuôi dòng phản ứng với nó ra sao. Bây giờ ta cố định đầu ra duy nhất $f$ và hỏi nó phản ứng thế nào trước mọi nút ngược dòng. Ta định nghĩa *biến liên hợp* (adjoint) $\bar{n}$ của nút $n$ là đạo hàm toàn phần $\mathrm{d}f/\mathrm{d}n$ của đầu ra theo $n$: tổng của tích các đạo hàm cạnh trên mọi đường đi có hướng từ $n$ tới $f$. Mỗi đường đi như vậy đều phải rời $n$ qua một trong các nút con trực tiếp $c$ của nó, và phần đường đi còn lại từ $c$ tới $f$ có tổng đúng bằng $\bar{c}$. Nhóm tổng đường đi :eqref:`eq_mdl-chain-rule-paths` theo cạnh đi ra đầu tiên này biến nó thành một hệ thức truy hồi đơn giản:

<!--en:d431eb95-->
Ở vế phải chỉ xuất hiện các đạo hàm cạnh cục bộ và biến liên hợp của những nút xuôi dòng. Xuất phát từ $\bar f = 1$ và duyệt các nút theo thứ tự tô-pô ngược, biến liên hợp của mọi nút con đều đã biết vào thời điểm ta cần tới nó. Chẳng hạn trên đồ thị có cạnh tắt :eqref:`eq_mdl-multi_func_def_2`, công thức truy hồi cho $\bar r = 1$ và $\bar p = \bar r \cdot 2p + \bar f \cdot 1 = 7$, khớp với đạo hàm toàn phần ta đã tìm trước đó. Áp dụng cùng lượt quét ấy cho đồ thị bốn đầu vào cho ta:

<!--en:058ba842-->
* $\bar{a} = \bar{u}\cdot 20 + \bar{v}\cdot(-16) = 1312$ và
  $\bar{b} = \bar{u}\cdot 20 + \bar{v}\cdot 16 = 11808$;

<!--en:febc6148-->
* $\bar{w} = \bar{x} = \bar{a}\cdot 2 + \bar{b}\cdot 6 = 73472$ và
  $\bar{y} = \bar{z} = \bar{a}\cdot 2 - \bar{b}\cdot 6 = -68224$.

<!--en:f6c81987-->
Như vậy, chỉ một *lượt lan truyền ngược* duy nhất đã tạo ra đạo hàm riêng theo cả bốn đầu vào cùng lúc (:numref:`fig_mdl-cal-backward-sweep`). Hãy chạy lượt quét ngược này trong Python, tái sử dụng các đạo hàm cạnh từ ô mã trước.

<!--en:154bbe90-->
![(a) Lượt lan truyền xuôi ghi lại mọi giá trị nút và đạo hàm cạnh cục bộ. (b) Lượt lan truyền ngược tích lũy các biến liên hợp xuất phát từ $\bar f = 1$, cho $\bar a = 328\cdot 20 + 328\cdot(-16) = 1312$ và $\bar w = 1312\cdot 2 + 11808\cdot 6 = 73472$.](../img/mdl-cal-backward-sweep.svg)

<!--en:91d07a0e-->
Đạo hàm theo $w$ và $x$ trùng nhau, cũng như đạo hàm theo $y$ và $z$, bởi $f$ chỉ phụ thuộc vào các đầu vào thông qua hai tổ hợp $w + x$ và $y + z$.

<!--en:5f9e192e-->
Đếm nhanh số phép toán sẽ làm lợi thế này trở nên cụ thể. Chế độ xuôi cần sáu phép nhân cho mỗi đầu vào (mỗi đại lượng $\mathrm{d}u/\mathrm{d}w$, $\mathrm{d}v/\mathrm{d}w$ và $\mathrm{d}f/\mathrm{d}w$ cần hai phép nhân), tức tổng cộng $24$ phép nhân cho cả bốn đầu vào. Lượt lan truyền ngược cần bốn phép nhân để tính $\bar a$ và $\bar b$ rồi thêm hai phép nhân cho mỗi đầu vào, tức tổng cộng $12$ phép nhân, vì nó chỉ duyệt phần trên dùng chung của đồ thị đúng một lần. Hệ số tiết kiệm gấp đôi trên đồ thị minh họa tuy khiêm tốn, nhưng khoảng cách này nới rộng rất nhanh theo số lượng đầu vào: mỗi đầu vào tăng thêm buộc chế độ xuôi tốn nguyên một lượt duyệt toàn đồ thị, trong khi lượt lan truyền ngược chỉ cần thêm hai phép nhân.

<!--en:c4e1ee21-->
### Lan truyền ngược trong framework

<!--en:7d234ed0-->
Tính đạo hàm bằng cách lan truyền các biến liên hợp từ đầu ra ngược về các đầu vào chính là *lan truyền ngược* (backpropagation) :cite:`Rumelhart.Hinton.Williams.ea.1988`, phương pháp được :numref:`sec_backprop` áp dụng cho perceptron đa tầng. Mọi bộ máy vi phân tự động hiện đại đều thực thi đúng hai lượt này: ghi lại các giá trị trung gian (hoặc các phép toán cần thiết để lập đạo hàm cạnh) trong lượt lan truyền xuôi, rồi tích lũy các biến liên hợp trong lượt lan truyền ngược. Hãy đối chiếu phép tính tay của chúng ta với vi phân tự động của framework trên cùng bốn đầu vào đó.

<!--en:b511dc74-->
Framework trả về $(73472, 73472, -68224, -68224)$, khớp với các biến liên hợp từ phép tính tay của chúng ta. Sự trùng khớp này là tuyệt đối chứ không chỉ xấp xỉ, bởi mọi con số trung gian đều là số nguyên nhỏ hơn $2^{24}$, miền mà dấu phẩy động độ chính xác đơn biểu diễn không hề có sai số làm tròn.

<!--en:674d3790-->
Đến đây mỗi nút trong đồ thị của chúng ta đều là một số vô hướng, nên ta có thể đếm nhẩm số phép nhân trên giấy nháp. Trong một mạng nơ-ron thực sự, mỗi tầng ánh xạ một vector sang một vector, do đó các đạo hàm cạnh trở thành ma trận và thứ tự nhân những ma trận ấy quan trọng hơn nhiều so với thứ tự nhân các số vô hướng. Chúng ta sẽ thực hiện bước chuyển đó trong :numref:`sec_mdl-matrix-calculus`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:80fc84f9-->
Trên một đồ thị tính toán, đạo hàm toàn phần của đầu ra theo đầu vào bằng tổng, lấy trên mọi đường đi có hướng nối giữa chúng, của tích các đạo hàm cạnh cục bộ. Biến liên hợp của một nút, tức đạo hàm toàn phần của đầu ra theo nút đó, gom toàn bộ các đường đi xuất phát từ nó. Đặt nhân tử chung cho các đường đi ấy theo cạnh đi ra đầu tiên sẽ cho một hệ thức truy hồi mà khi chạy ngược từ đầu ra sẽ tính được mọi biến liên hợp chỉ trong một lượt duyệt. Phép tích lũy ngược này chính là lan truyền ngược. Ngược lại, lan truyền xuôi từ một đầu vào chỉ tính được đạo hàm theo riêng đầu vào đó; đây là lý do việc lấy đạo hàm một hàm mất mát vô hướng theo nhiều tham số luôn được thực hiện theo chiều ngược.

<!--en:2294243a-->
## Bài tập

<!--en:fd8d1db7-->
1. [code] **Lượt lan truyền ngược cho hai nút ẩn tanh.** Một mạng có một đầu vào $x$, hai nút ẩn và một đầu ra thực hiện phép tính sau cho giá trị mục tiêu $t$:

   $$h_i = \tanh(w_i x + b_i) \quad (i = 1, 2), \qquad f = v_1 h_1 + v_2 h_2, \qquad \ell = \tfrac12 (f - t)^2.$$

    1. Hãy vẽ đồ thị phụ thuộc của $\ell$. Bằng Python thuần, hãy viết một lượt lan truyền xuôi lưu lại mọi giá trị trung gian và một lượt lan truyền ngược trả về đạo hàm riêng của $\ell$ theo cả sáu tham số $w_1, b_1, w_2, b_2, v_1, v_2$. Hãy kiểm tra kết quả đối chiếu với vi phân tự động tại $x = 1.5$, $t = 0.5$ và $(w_1, b_1, w_2, b_2, v_1, v_2) = (0.5, 0, -1, 0.2, 1, -0.5)$. Đạo hàm trung gian nào được cả sáu đạo hàm riêng cùng tái sử dụng?
    1. Đặt $w_1 = 5$ và $x = 2$, giữ nguyên các giá trị còn lại. Hãy tính $\partial \ell / \partial w_1$ bằng lượt lan truyền ngược viết bằng Python thuần và giải thích độ lớn của nó từ tích các đạo hàm cạnh dọc theo đường đi tương ứng. Hãy so sánh giá trị này với kết quả mà vi phân tự động trả về ở độ chính xác đơn và giải thích sự khác biệt. Điều đó hàm ý gì đối với việc huấn luyện một nút ẩn có tiền kích hoạt lớn?
    1. Đặt $w_1 = w_2$, $b_1 = b_2$ và $v_1 = v_2$. Từ lượt lan truyền ngược, hãy chứng minh rằng hai nút ẩn nhận gradient giống hệt nhau, do đó hạ gradient giữ chúng giống hệt nhau ở mọi bước. Điều đó hàm ý gì đối với việc khởi tạo các nút ẩn?

<!--en:f18a9b71-->
1. **Các đường đi qua chồng khối phần dư.** ● Trong mô hình một chiều của mạng phần dư ở :numref:`sec_resnet`, các khối vô hướng tính $x_{l+1} = x_l + g_l(x_l)$ với $l = 0, \ldots, m-1$ và các hàm khả vi $g_l$.
    1. Hãy dùng quy tắc dây chuyền để viết $\partial x_m / \partial x_0$ thành tích của $m$ nhân tử.
    1. Hãy khai triển tích đó và đối ứng từng số hạng với một đường đi có hướng từ $x_0$ tới $x_m$ trong đồ thị phụ thuộc. Có tất cả bao nhiêu đường đi, và bao nhiêu đường trong số đó đi qua đúng $k$ hàm $g_l$? Hãy so sánh tổng số đường đi với số phép nhân mà một lượt lan truyền ngược cần để tính $\partial x_m / \partial x_0$.
    1. Trên một mạng đã huấn luyện gồm $m = 54$ khối phần dư, :citet:`Veit.Wilber.Belongie.2016` nhận thấy gần như toàn bộ gradient chảy dọc theo các đường đi qua từ $5$ đến $17$ khối. Những đường đi này chiếm tỷ lệ bao nhiêu trong tổng số đường đi? Bây giờ giả sử $g_l'(x_l) = c > 0$ ở mọi khối. Giá trị nào của $c$ làm cho các đường đi qua khoảng $11$ khối đóng góp nhiều nhất vào $\partial x_m / \partial x_0$, và khi đó các đường đi qua từ $5$ đến $17$ khối mang bao nhiêu phần của đạo hàm này?

<!--en:94a5ffd8-->
1. [code] **Kiểm tra gradient ở độ chính xác đơn.** ● Phép kiểm tra gradient đối chiếu lượt lan truyền ngược với sai phân trung tâm $\bigl(f(w + h, x, y, z) - f(w - h, x, y, z)\bigr) / (2h)$. Gọi $f$ là hàm số trong :eqref:`eq_mdl-multi_func_def`, có đạo hàm riêng chính xác tại $(w, x, y, z) = (1, 1, -2, 1)$ là $\partial f / \partial w = 73472$.
    1. Hãy lập trình hàm $f$ trong NumPy và tính sai phân trung tâm tại điểm này với $h = 10^{-1}, 10^{-2}, \ldots, 10^{-12}$, một lần ở `float64` và một lần ở `float32`. Hãy vẽ đồ thị sai số tương đối theo $h$ trên hệ trục log-log cho cả hai mức độ chính xác, rồi đọc ra giá trị $h$ tốt nhất và sai số tương đối nhỏ nhất của từng mức.
    1. Sai số của sai phân trung tâm gồm thành phần cắt cụt cỡ $h^2$ cộng với thành phần làm tròn cỡ $\varepsilon_{\textrm{mach}} |f| / h$, trong đó epsilon máy $\varepsilon_{\textrm{mach}}$ xấp xỉ $2.2 \times 10^{-16}$ với `float64` và $1.2 \times 10^{-7}$ với `float32`. Giá trị $h$ tốt nhất và sai số tương đối nhỏ nhất phải thay đổi theo hệ số bao nhiêu khi chuyển từ `float64` sang `float32`? Hãy đối chiếu các hệ số dự đoán đó với đồ thị.
    1. Một phép kiểm tra gradient ở `float32` có thể dùng ngưỡng dung sai sai số tương đối bằng bao nhiêu để không bác bỏ nhầm một lượt lan truyền ngược đúng? Vì sao các phép kiểm tra gradient lại được chạy ở độ chính xác kép?
    1. Vì sao ước lượng ở `float32` lại bằng đúng không tại những giá trị $h$ nhỏ nhất?
   :exlabel:`ex_mdl-multivariable-calculus-gradient-check`

<!--en:c1136f50-->
[Thảo luận](https://d2l.discourse.group/t/36877)

<!--en:6517b282-->
Quy tắc dây chuyền trên đồ thị tính toán<br>**đồ thị DAG phụ thuộc · đạo hàm cạnh và đạo hàm toàn phần · tổng theo đường đi · chế độ xuôi · biến liên hợp và lan truyền ngược**

<!--en:93948f9f-->
::: {.slide title="Vì sao một lượt lan truyền ngược thay thế hàng triệu phép làm nhiễu"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:5cfd0b5d-->
- **Nút cổ chai làm nhiễu:** Dịch nhẹ từng tham số trong $N = 10^8$ tham số đòi hỏi $10^8$ lượt lan truyền xuôi riêng biệt.

<!--en:1368ff45-->
- **Các nhánh con xuôi dòng dùng chung:** Tác động của mọi tham số ở tầng sớm đều đi qua đúng cùng các tầng phía trên để tới hàm mất mát vô hướng $f$.

<!--en:72a78c07-->
- **Lan truyền ngược như phép đặt nhân tử chung trên đường đi:** Nhóm quy tắc dây chuyền dạng tổng đường đi ngược từ $f$ về trước giúp tái sử dụng mọi đạo hàm xuôi dòng cho tất cả các đầu vào.

<!--en:8eb9ca3e-->
::: {.slide title="Biểu diễn hàm số dưới dạng đồ thị tính toán"}

<!--en:438da543-->
[Đồ thị có hướng không chu trình]{.kicker}

<!--en:0932638a-->
- **Bài toán chuẩn số nguyên 4 đầu vào cụ thể:** Bốn đầu vào $(w, x, y, z)$ đi qua các nút tầng 1 là $a = (w + x + y + z)^2$ và $b = (w + x - y - z)^2$, rồi qua các nút tầng 2 là $u = (a + b)^2$ và $v = (a - b)^2$, để tạo ra đầu ra vô hướng:
  $$f(u, v) = (u + v)^2$$

<!--en:67869503-->
- **Nút và cạnh có hướng:** Mỗi nút lưu một biến trung gian, và cạnh có hướng $n \to c$ cho biết công thức định nghĩa của nút $c$ nhận trực tiếp $n$ làm đối số.

<!--en:4504860f-->
- **Số học nguyên chính xác:** Phép bình phương giữ cho mọi giá trị nút và đạo hàm đều là số nguyên chính xác để ta kiểm chứng từng bước mà không gặp sai số làm tròn dấu phẩy động.

<!--en:7affa82f-->
::: {.slide title="Lan truyền nhiễu loạn qua các nhánh song song"}

<!--en:27498137-->
[Quy tắc dây chuyền nhiều biến]{.kicker}

<!--en:38f697ae-->
- **1. Làm nhiễu các nút con trung gian:** Dịch nhẹ $a \mapsto a + \epsilon$ làm dịch $u$ một lượng $\Delta u \approx \epsilon\frac{\partial u}{\partial a}$ và dịch $v$ một lượng $\Delta v \approx \epsilon\frac{\partial v}{\partial a}$.

<!--en:a85ed1ea-->
- **2. Thay vào mô hình tuyến tính của $f(u, v)$:** $\Delta f \approx \frac{\partial f}{\partial u}\Delta u + \frac{\partial f}{\partial v}\Delta v$.

<!--en:d98145bd-->
- **3. Cộng các nhánh song song:** $\frac{\mathrm{d}f}{\mathrm{d}a} = \frac{\partial f}{\partial u}\frac{\partial u}{\partial a} + \frac{\partial f}{\partial v}\frac{\partial v}{\partial a}$.

<!--en:e6dae895-->
::: {.slide title="Đạo hàm cạnh (∂) so với đạo hàm toàn phần (d)"}

<!--en:1fcc4bdb-->
[Ký hiệu và ngữ nghĩa]{.kicker}

<!--en:77a0a0c5-->
- **Đạo hàm cạnh $\frac{\partial c}{\partial n}$:** Đạo hàm riêng cục bộ trong công thức của nút con $c$ theo nút cha $n$, khi giữ **tất cả các nút cha trực tiếp khác của $c$ cố định**.

<!--en:5d5ec7d4-->
- **Đạo hàm toàn phần (biến liên hợp) $\bar{n} = \frac{\mathrm{d}f}{\mathrm{d}n}$:** Tốc độ biến thiên toàn phần của đầu ra cuối $f$ khi nút $n$ bị dịch nhẹ và **mọi nút xuôi dòng cùng phản ứng** dọc theo tất cả các đường đi có hướng $n \to \cdots \to f$.

<!--en:8e055180-->
::: {.slide title="Quy tắc dây chuyền tổng quát dưới dạng tổng theo đường đi"}

<!--en:45b0fbda-->
[Công thức tổng theo đường đi]{.kicker}

<!--en:9709fb0f-->
- **Quy tắc dây chuyền tổng đường đi:** $\frac{\mathrm{d}f}{\mathrm{d}x} = \sum_{\text{paths } x \to \cdots \to f} \prod_{(u \to v)} \frac{\partial v}{\partial u}$ (nhân dọc theo các cạnh của từng đường đi, cộng qua các đường đi song song).

<!--en:a9cf7fbd-->
- **Bùng nổ hàm mũ của cách liệt kê ngây thơ:** Một đồ thị $m$ chặng với 2 nút song song mỗi chặng có tới $2^m$ đường đi; quy hoạch động (vi phân tự động) đặt nhân tử chung tại các nút dùng chung trong thời gian $O(|\text{Edges}|)$.

<!--en:8a58818e-->
::: {.slide title="Kết nối tắt và giao thoa đa đường"}

<!--en:b02ff776-->
[Ví dụ minh họa]{.kicker}

<!--en:44e25374-->
- **Đồ thị DAG 5 nút có cạnh tắt:** Đặt $p = x + y$, $q = x - y$, $r = p^2$, $s = q^2$ và $f(r, p, s) = r + p + s$.

<!--en:c869085c-->
- **Ba đường đi từ $y$ tới $f$:** Đường đi $y \to p \to r \to f$ đóng góp $1 \cdot 2p \cdot 1 = 2p$, cạnh tắt $y \to p \to f$ đóng góp $1 \cdot 1 = 1$ và đường đi $y \to q \to s \to f$ đóng góp $1 \cdot 2q \cdot (-1) = -2q$:
  $$\frac{\mathrm{d}f}{\mathrm{d}y} = 2p + 1 - 2q = 1 + 4y$$

<!--en:404c69f0-->
- **Tại $(x, y) = (1, 2)$ ($p = 3, q = -1$):** Ba đường đi đóng góp $6 + 1 + 2 = 9 = 1 + 4(2)$.

<!--en:0e5cc713-->
- **Đạo hàm cạnh so với đạo hàm toàn phần tại nút $p$:** Cạnh tắt trực tiếp có $\frac{\partial f}{\partial p} = 1$ (giữ $r$ cố định), trong khi đạo hàm toàn phần là $\frac{\mathrm{d}f}{\mathrm{d}p} = 2p + 1 = 7$.

<!--en:321b69d6-->
::: {.slide title="Bài học kiến trúc: ResNet và các cổng định hình đường đi"}

<!--en:8db841f9-->
[Liên hệ với học sâu]{.kicker}

<!--en:35b09515-->
- **Chồng khối phần dư ($x_{l+1} = x_l + g_l(x_l)$):** Mỗi khối rẽ thành một cạnh tắt đồng nhất (hệ số góc $1$) và một nhánh phần dư (hệ số góc $g_l'$), cho $\frac{\mathrm{d}x_m}{\mathrm{d}x_0} = \prod_{l=0}^{m-1}(1 + g_l'(x_l))$.

<!--en:2b648add-->
- **Tập hợp đường đi ($2^m$ đường đi):** Khai triển tích trên cho $\binom{m}{k}$ đường đi xuyên qua $k$ khối phi tuyến và đi tắt qua $m - k$ khối với hệ số góc đơn vị (Veit và cộng sự, 2016).

<!--en:122b468d-->
::: {.slide title="Lượt lan truyền xuôi và các đạo hàm cạnh cục bộ"}

<!--en:9b873311-->
[Tính tay: bước 1]{.kicker}

<!--en:4945d9ff-->
- **Giá trị xuôi tại $(1, 1, -2, 1)$:** Tầng 1 cho $a = 1^2 = 1$ và $b = 3^2 = 9$; tầng 2 cho $u = 10^2 = 100$ và $v = (-8)^2 = 64$; đầu ra là $f = 164^2 = 26{,}896$.

<!--en:ca63b1e8-->
- **Biết ngay toàn bộ 14 hệ số góc trên cạnh:** Các đạo hàm riêng cục bộ ($\partial a/\partial w = 2$, $\partial b/\partial w = 6$, $\partial u/\partial a = 20$, $\partial v/\partial a = -16$, $\partial f/\partial u = 328$) chỉ phụ thuộc vào từng nút và các nút cha trực tiếp của nó.

<!--en:8665f67e-->
::: {.slide title="Chế độ xuôi: phân tách đường đi từ một đầu vào ra ngoài"}

<!--en:7ce6ceb6-->
[Tích lũy xuôi]{.kicker}

<!--en:e7cd3689-->
- **Đẩy độ nhạy của một đầu vào về phía trước:** Cố định $w$, ta tính $\mathrm{d}a/\mathrm{d}w = 2, \mathrm{d}b/\mathrm{d}w = 6 \implies \mathrm{d}u/\mathrm{d}w = 160, \mathrm{d}v/\mathrm{d}w = 64 \implies \mathrm{d}f/\mathrm{d}w = 328(160 + 64) = 73{,}472$.

<!--en:860f9882-->
- **Vì sao chế độ xuôi mở rộng kém theo $N$:** Các đạo hàm tiếp tuyến trung gian $\mathrm{d}u/\mathrm{d}w$ và $\mathrm{d}v/\mathrm{d}w$ gắn riêng với $w$, nên cần $N$ lượt quét tách biệt ($4 \times 6 = 24$ phép nhân) cho $N$ đầu vào.

<!--en:13504114-->
::: {.slide title="Thực thi chế độ xuôi bằng Python thuần"}

<!--en:f989df99-->
[Kiểm chứng bằng mã]{.kicker}

<!--en:cd26a198-->
Chạy lượt lan truyền xuôi và đẩy độ nhạy theo $w$ về phía trước trong Python xác nhận $\mathrm{d}f/\mathrm{d}w = 73472$ với chi phí $6$ phép nhân cho riêng một đầu vào đó:

<!--en:dcf580d5-->
::: {.slide title="Thực thi chế độ xuôi bằng Python thuần (tiếp)"}

<!--en:f989df99-2-->
[Kiểm chứng bằng mã]{.kicker}

<!--en:592d05ac-->
Tính toàn bộ gradient trên cả $4$ đầu vào bằng chế độ xuôi đòi hỏi $4 \times 6 = 24$ phép nhân ($N$ lượt quét xuôi riêng biệt cho $N$ đầu vào).

<!--en:05832826-->
::: {.slide title="Biến liên hợp và phân tách đường đi chế độ ngược"}

<!--en:9efce640-->
[Tích lũy ngược]{.kicker}

<!--en:8c634445-->
- **Đảo góc nhìn, cố định đầu ra $f$:** Định nghĩa **biến liên hợp** $\bar{n} = \frac{\mathrm{d}f}{\mathrm{d}n}$ của nút $n$ là đạo hàm toàn phần của đầu ra cuối $f$ theo $n$, khởi tạo tại $\bar{f} = 1$.

<!--en:5e555481-->
- **Nhóm các đường đi theo cạnh đi ra đầu tiên:** Mọi đường đi từ $n$ tới $f$ trước tiên phải bước sang một nút con trực tiếp $c$ nào đó của $n$, và các đường đi còn lại từ $c$ tới $f$ có tổng bằng $\bar{c}$:
  $$\bar{n} = \sum_{c \in \mathrm{children}(n)} \bar{c}\,\frac{\partial c}{\partial n}$$

<!--en:d5d3e295-->
- **Một lượt quét ngược cho mọi đầu vào:** Duyệt các nút theo thứ tự tô-pô ngược đảm bảo biến liên hợp $\bar{c}$ của mọi nút con đều sẵn sàng trước khi tính $\bar{n}$.

<!--en:c41ef000-->
::: {.slide title="Lần theo lượt quét ngược qua tất cả các nút"}

<!--en:ec6dc05e-->
[Tính tay: bước 2]{.kicker}

<!--en:2b5a03c6-->
- **Truy hồi biến liên hợp từ trên xuống ($\bar{n} = \sum_c \bar{c}\frac{\partial c}{\partial n}$):** Khởi tạo $\bar{f} = 1 \implies \bar{u} = \bar{v} = 328 \implies \bar{a} = 1{,}312, \bar{b} = 11{,}808$.

<!--en:1312de57-->
- **Cả 4 đầu vào chỉ với 12 phép nhân:** $\bar{w} = \bar{x} = 1312(2) + 11808(6) = 73{,}472$ và $\bar{y} = \bar{z} = 1312(2) - 11808(6) = -68{,}224$.

<!--en:2eb455af-->
::: {.slide title="Thực thi lượt quét ngược bằng Python thuần"}

<!--en:f989df99-3-->
[Kiểm chứng bằng mã]{.kicker}

<!--en:1052c74e-->
Vì $\bar{a} = 1312$ và $\bar{b} = 11808$ đã tóm lược trọn vẹn phần đồ thị phía trên, mỗi đầu vào bổ sung chỉ tốn thêm $2$ phép nhân ở tầng dưới cùng:

<!--en:d69a416f-->
Kiểm tra tính đối xứng: $w$ và $x$ chỉ đi vào $a$ và $b$ qua tổng $w + x$ nên $\bar{w} = \bar{x} = 73472$; tương tự, $y$ và $z$ chỉ đi vào qua $y + z$ kèm dấu trừ trong $b$ nên $\bar{y} = \bar{z} = -68224$.

<!--en:fd1a39e6-->
::: {.slide title="Đối chiếu biến liên hợp tính tay với autograd của framework"}

<!--en:9964fa76-->
[Thực thi trên framework]{.kicker}

<!--en:63e288a5-->
Mọi bộ máy vi phân tự động hiện đại đều thực thi đúng thuật toán hai pha này: ghi lại các giá trị trong lượt lan truyền xuôi và tích lũy các biến liên hợp trong `backward()`:

<!--en:427a0e63-->
Framework trả về `[73472., 73472., -68224., -68224.]`, khớp từng bit với phép tính tay của chúng ta vì mọi số nguyên trung gian đều nhỏ hơn $2^{24} \approx 1.68 \times 10^7$, giới hạn biểu diễn số nguyên chính xác của chuẩn IEEE 754 `float32`.

<!--en:61726cf6-->
::: {.slide title="Cạm bẫy thực tế: kiểm tra gradient với float32"}

<!--en:1b718c47-->
[Kiểm chứng số]{.kicker}

<!--en:184a2502-->
- **Hai nguồn sai số đối nghịch trong sai phân trung tâm:** Sai số cắt cụt tỷ lệ theo $O(h^2)$ khi $h$ lớn, còn sai số triệt tiêu phép trừ tỷ lệ theo $O(\varepsilon_{\text{mach}}|f|/h)$ khi $h$ nhỏ, dẫn đến bước tối ưu $h^\star \propto \varepsilon_{\text{mach}}^{1/3}$ và sai số nhỏ nhất $O(\varepsilon_{\text{mach}}^{2/3})$.

<!--en:fc0dffbe-->
- **Vì sao bắt buộc dùng `float64`:** `float64` đạt sai số tương đối $\sim 10^{-11}$ tại $h^\star \approx 10^{-5}$, trong khi `float32` chững lại ở $\sim 10^{-4}$ và gặp tràn dưới khiến $w + h == w$ làm đạo hàm xấp xỉ rơi về bằng 0 khi $h \le 10^{-8}$.

<!--en:56d4b52f-->
::: {.slide title="Kiểm tra khái niệm: quy tắc dây chuyền trên đồ thị tính toán"}

<!--en:b6d9a92f-->
[Ôn tập và thực hành]{.kicker}

<!--en:e76c05a1-->
Hãy giải ba câu hỏi sau về đồ thị tính toán và biến liên hợp:

<!--en:417a71d1-->
1. **Đạo hàm cạnh so với đạo hàm toàn phần:** Trên đồ thị $p = x + y$, $r = p^2$, $f = r + 3p$, đạo hàm cạnh $\frac{\partial f}{\partial p}$ và đạo hàm toàn phần (biến liên hợp) $\bar{p} = \frac{\mathrm{d}f}{\mathrm{d}p}$ tại $p = 4$ bằng bao nhiêu?

<!--en:a47c490d-->
2. **Biến liên hợp trung gian dùng chung:** Trong mạng có hai nút ẩn $h_1, h_2$, dự đoán $f = v_1 h_1 + v_2 h_2$ và mất mát $\ell = \tfrac{1}{2}(f - t)^2$, biến liên hợp nào chỉ cần tính một lần để mọi trọng số trong mạng tái sử dụng?

<!--en:b73da965-->
3. **Bẫy đối xứng (khởi tạo trọng số):** Nếu hai nút ẩn $h_1 = \tanh(w_1 x + b_1)$ và $h_2 = \tanh(w_2 x + b_2)$ được khởi tạo giống hệt nhau ($w_1 = w_2$, $b_1 = b_2$, $v_1 = v_2$), điều gì xảy ra với hai biến liên hợp $\bar{w}_1, \bar{w}_2$ trong quá trình lan truyền ngược?

<!--en:557b98b6-->
**Đáp án:**

<!--en:5bfb03e0-->
1. Đạo hàm cạnh trực tiếp khi giữ $r$ cố định là $\frac{\partial f}{\partial p} = 3$. Đạo hàm toàn phần cộng cả hai đường đi xuất phát từ $p$: $\bar{p} = \frac{\partial f}{\partial r}\frac{\partial r}{\partial p} + \frac{\partial f}{\partial p} = 1(2p) + 3 = 2(4) + 3 = 11$.

<!--en:29209686-->
2. Đường đi từ mọi tham số tới $\ell$ đều đi qua $f$, nên biến liên hợp của dự đoán $\bar{f} = \frac{\mathrm{d}\ell}{\mathrm{d}f} = f - t$ được tính một lần và dùng chung cho tất cả các tham số.

<!--en:fb20f7c0-->
3. Vì hai nhánh đối xứng nhau nên $\bar{h}_1 = \bar{h}_2$, $\bar{w}_1 = \bar{w}_2$ và $\bar{b}_1 = \bar{b}_2$ ở mọi bước, khiến hạ gradient cập nhật hai nút giống hệt nhau mãi mãi. Các nút ẩn bắt buộc phải được khởi tạo ngẫu nhiên bất đối xứng.

<!--en:ccb5a959-->
::: {.slide title="Tóm tắt: đồ thị tính toán và lan truyền ngược"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:6d283e1c-->
| Khái niệm / phương pháp | Công thức toán học | Vai trò tính toán và kiến trúc |

<!--en:f1f67057-->
| **Đạo hàm cạnh ($\partial$)** | $\frac{\partial c}{\partial n}$ (cố định các nút cha trực tiếp khác của $c$) | Độ nhạy cục bộ của một phép toán sơ cấp đơn lẻ |

<!--en:d4f5c287-->
| **Đạo hàm toàn phần ($\mathrm{d}$ / $\bar{n}$)** | $\bar{n} = \frac{\mathrm{d}f}{\mathrm{d}n}$ (mọi nút xuôi dòng cùng phản ứng) | Độ nhạy thực sự của đầu ra cuối $f$ đối với nút trung gian $n$ |

<!--en:62309da6-->
| **Quy tắc dây chuyền tổng đường đi** | $\frac{\mathrm{d}f}{\mathrm{d}x} = \sum_{\text{paths } x \to f} \prod_{(u \to v)} \frac{\partial v}{\partial u}$ | Giải thích xa lộ gradient qua kết nối tắt ($2^m$ đường đi trong ResNet) |

<!--en:dbf5df8e-->
| **Lượt quét chế độ xuôi** | $\dot{n} = \frac{\mathrm{d}n}{\mathrm{d}x_j} = \sum_{p \in \mathrm{parents}(n)} \frac{\partial n}{\partial p}\dot{p}$ | Đẩy một hạt giống đầu vào về trước; cần $N$ lượt quét cho $N$ tham số |

<!--en:2b231e80-->
| **Chế độ ngược (lan truyền ngược)** | $\bar{f} = 1$, $\bar{n} = \sum_{c \in \mathrm{children}(n)} \bar{c}\frac{\partial c}{\partial n}$ | Kéo một hạt giống đầu ra về sau; tính toàn bộ $N$ gradient trong $1$ lượt quét |

<!--en:326e6598-->
| **Kiểm tra sai phân trung tâm** | $\frac{f(w+h)-f(w-h)}{2h} = f'(w) + O(h^2) + O(\frac{\varepsilon_{\text{mach}}}{h})$ | Phải chạy ở `float64` ($h \approx 10^{-5}$) để tránh sàn sai số làm tròn của `float32` |
