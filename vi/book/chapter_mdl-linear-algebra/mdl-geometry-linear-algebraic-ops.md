<!--en:9c9d630d-->
# Vector, góc và phép chiếu

<!--en:5bc50d68-->
Xuyên suốt các chương Cơ bản, chúng ta biểu diễn mọi đầu vào dưới dạng vector: một bức ảnh trở thành danh sách cường độ điểm ảnh, còn một từ trở thành một vector embedding. Xét đến tận cùng, các mô hình học máy thực hiện ba phép toán hình học trên những vector ấy. Chúng *so sánh* các vector, như khi đo xem hai embedding có tương đồng hay không; chúng *khớp* các vector, như khi tìm tổ hợp đặc trưng bám sát tập giá trị mục tiêu nhất; và chúng *phân tách* các vector, như khi bộ phân loại quyết định một đầu vào nằm về phía nào của mặt ranh giới. Trên mặt phẳng hai chiều, mỗi phép toán đều gắn với bức tranh quen thuộc về độ dài, góc và hình chiếu bóng. Tuy nhiên, dữ liệu đầu vào thực tế nằm trong không gian hàng trăm hoặc hàng nghìn chiều mà không ai vẽ nổi. Liệu những bức tranh hình học ấy còn mang ý nghĩa gì ở đó hay không?

<!--en:7ee4d288-->
Bài toán phân biệt áo phông với quần dài đem lại một phép thử rất cụ thể. Mỗi bức ảnh Fashion-MNIST kích thước $28 \times 28$ (:numref:`sec_fashion_mnist`) là danh sách gồm $784$ cường độ điểm ảnh, tức một điểm trong không gian $\mathbb{R}^{784}$. Hãy xét quy tắc đơn giản nhất có thể hình dung: tính bức ảnh áo phông trung bình và bức ảnh quần dài trung bình, rồi gán mỗi ảnh mới vào lớp nào có trung bình nằm gần hơn. Trên mặt phẳng, "gần hơn" là điều kiểm tra được ngay bằng mắt thường; trong $\mathbb{R}^{784}$, nó trở thành phép tính chỉ cần đúng một tích vô hướng cho mỗi bức ảnh. Trên $2{,}000$ ảnh kiểm tra thuộc hai lớp này, quy tắc ấy phân loại đúng khoảng $92\%$. Việc một quy tắc mộc mạc đến thế đạt hiệu quả cao cho thấy hai đám mây điểm nằm tách biệt khá rõ, đồng thời các khái niệm hình học như khoảng cách vẫn giữ nguyên ý nghĩa ngay cả ở nơi mắt thường không thể nhìn thấy.

<!--en:cbcdeee9-->
Công cụ đưa hình học mặt phẳng lên không gian số chiều tùy ý chính là tích vô hướng. Độ dài là căn bậc hai của tích vô hướng, bóng chiếu của vector này lên vector kia là tỷ số hai tích vô hướng và góc giữa hai vector cũng được định nghĩa trực tiếp từ đó. Chúng ta phát triển hình học này qua ba chặng. Thứ nhất, ta khảo sát một cặp vector: phép chiếu lên đường thẳng, góc giữa hai vector và bất đẳng thức Cauchy–Schwarz, kết quả từng được :numref:`sec_linear-algebra` chứng minh bằng đại số và nay được chứng minh lại trực tiếp từ tam giác vuông. Thứ hai, ta giới thiệu ngôn ngữ của không gian con (bao tuyến tính, độc lập tuyến tính, cơ sở và số chiều) làm nền cho phần còn lại của chương, rồi giải bài toán bình phương tối thiểu dưới góc nhìn phép chiếu với công cụ tính toán là phân rã QR. Thứ ba, ta đưa các ý tưởng này lên dữ liệu ảnh nhiều chiều, tìm hiểu mức tương đồng ngẫu nhiên giữa các vector không liên quan trong $\mathbb{R}^d$ và diễn giải bộ phân loại tuyến tính như một siêu phẳng.

<!--en:0182e39c-->
Ba kết quả nổi bật lên trên hết: phần dư của phép chiếu luôn trực giao với đường thẳng hoặc không gian con mà ta chiếu lên, chính là điều biến hình chiếu thành điểm gần nhất; bất đẳng thức Cauchy–Schwarz, đảm bảo khái niệm góc luôn xác định tốt ở mọi số chiều; và thang độ lớn điển hình $1/\sqrt{d}$ của cosin góc giữa các hướng ngẫu nhiên trong $\mathbb{R}^d$. Ngoại trừ bước nạp bộ dữ liệu, toàn bộ mã nguồn trong mục này đều viết bằng NumPy thuần và chạy giống hệt nhau trên mọi framework.

<!--en:43823348-->
## Vector và hình học của vector

<!--en:d7802703-->
### Điểm và hướng dịch chuyển

<!--en:cb61033d-->
Ta có thể hình dung một vector theo hai cách bổ trợ cho nhau. Nhìn như một *điểm*, $\mathbf{v} = (3, 2)$ đánh dấu vị trí nằm cách *gốc tọa độ* $3$ đơn vị sang phải và $2$ đơn vị lên trên. Góc nhìn này biến toàn bộ tập dữ liệu thành một đám mây điểm, đưa nhiệm vụ phân loại như tách áo phông khỏi quần dài về bài toán hình học tách hai đám mây. Nhìn như một *hướng* (hay độ dời), cũng vector đó chỉ dẫn ta bước $3$ bước sang phải và $2$ bước lên trên. Vì một độ dời có thể bắt đầu từ bất kỳ đâu, mọi mũi tên song song cùng chiều và cùng độ dài trong :numref:`fig_mdl-la-vectors` đều biểu diễn cùng một vector.

<!--en:95cb6fca-->
![Hai cách đọc một vector: như một *điểm* mang tọa độ $(x, y)$ (trái), hoặc như một *hướng*, tức mũi tên có thể xuất phát ở bất cứ đâu nên mọi mũi tên trên hình đều biểu diễn cùng vector $(3, 2)$ (phải).](../img/mdl-la-vectors.svg)

<!--en:6427ec43-->
Góc nhìn theo hướng làm cho phép cộng hai vector trở nên trực quan tức thì: đi theo mũi tên thứ nhất, rồi từ ngọn của nó đi tiếp theo mũi tên thứ hai, như minh họa ở :numref:`fig_mdl-la-vector-add`.

<!--en:32984767-->
![Phép cộng vector nối đuôi tiếp ngọn: đi theo mũi tên thứ nhất, rồi đi tiếp theo mũi tên thứ hai bắt đầu từ điểm kết thúc của mũi tên thứ nhất.](../img/mdl-la-vector-add.svg)

<!--en:5e069ed1-->
Phép trừ vận hành theo đúng cách đó. Vì $\mathbf{u} = \mathbf{v} + (\mathbf{u}-\mathbf{v})$, hiệu $\mathbf{u}-\mathbf{v}$ đơn giản là mũi tên độ dời đưa ta đi từ điểm $\mathbf{v}$ tới điểm $\mathbf{u}$.

<!--en:63536ed4-->
Mọi nội dung còn lại của mục này đều nảy mầm từ một phép toán duy nhất, *tích vô hướng* đã giới thiệu trong :numref:`sec_linear-algebra`. Cho hai vector $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$, phép toán nhân từng cặp phần tử tương ứng rồi cộng tất cả các tích lại:

<!--en:d4c9e49e-->
Vì tích vô hướng có tính đối xứng, $\mathbf{u}^\top\mathbf{v} = \mathbf{v}^\top\mathbf{u}$, ta thường viết nó là $\mathbf{u}\cdot\mathbf{v}$: dùng dấu chấm khi hình dung hai mũi tên hình học và dùng ký hiệu chuyển vị khi tích nằm bên trong biểu thức ma trận. Với $\mathbf{u} = (1, 3)$ và $\mathbf{v} = (2, 1)$, ta có $\mathbf{u}\cdot\mathbf{v} = 2 + 3 = 5$, còn bình phương độ dài của $\mathbf{u}$ là $\mathbf{u}\cdot\mathbf{u} = 1 + 9 = 10$.

<!--en:4f07e707-->
### Phép chiếu lên một đường thẳng

<!--en:fb98743b-->
Bao nhiêu phần của vector $\mathbf{v}$ hướng dọc theo một vector khác $\mathbf{w}$? Tương đương, bội vô hướng $t\mathbf{w}$ nào nằm gần $\mathbf{v}$ nhất? Đây là bài toán khớp dữ liệu đơn giản nhất trong đại số tuyến tính: ta xấp xỉ $\mathbf{v}$ chỉ bằng một hướng duy nhất và tìm hệ số $t$ tốt nhất.

<!--en:7fb2c9c3-->
Hãy thử trực tiếp trên cặp $\mathbf{v} = (1, 3)$ và $\mathbf{w} = (2, 1)$ với vài giá trị của $t$. Tại $t = 1$, vector sai số $\mathbf{v} - t\mathbf{w} = (-1, 2)$ có bình phương độ dài bằng $5$. Tại $t = 0.5$, sai số là $(0, 2.5)$ với bình phương độ dài $6.25$; tại $t = 1.5$, sai số là $(-2, 1.5)$, cũng có bình phương độ dài $6.25$. Cực tiểu đạt tại $t = 1$, cho điểm gần nhất là $(2, 1)$. Ta gọi phần sai số còn lại là *phần dư* (residual). Ở đây phần dư là $\mathbf{r} = (-1, 2)$, và hãy chú ý tích vô hướng của nó với $\mathbf{w}$: $\mathbf{r}\cdot\mathbf{w} = -2 + 2 = 0$. Đoạn sai số ngắn nhất hạ vuông góc xuống đường thẳng. Đẹp hơn nữa, các bình phương độ dài thỏa mãn hệ thức tam giác vuông: $\|\mathbf{v}\|^2 = 10$, điểm gần nhất có bình phương độ dài $5$, phần dư có bình phương độ dài $5$ và $10 = 5 + 5$.

<!--en:78ef8837-->
Quy luật này nghiệm đúng ở mọi số chiều.

<!--en:f11f6e46-->
**Mệnh đề (phép chiếu trực giao).** *Giả sử $\mathbf{w} \neq \mathbf{0}$. Bội của $\mathbf{w}$ nằm gần $\mathbf{v}$ nhất là*

<!--en:b4cb8a0e-->
*và phần dư $\mathbf{r} = \mathbf{v} - \operatorname{proj}_{\mathbf{w}}\mathbf{v}$ thỏa mãn $\mathbf{r}\cdot\mathbf{w} = 0$.*

<!--en:7392742b-->
**Chứng minh.** Ta cực tiểu hóa sai số bình phương như một hàm theo biến $t$. Khai triển tích vô hướng của $\mathbf{v} - t\mathbf{w}$ với chính nó thu được tam thức bậc hai theo $t$:

<!--en:ad464355-->
Vì hệ số bậc cao nhất $\|\mathbf{w}\|^2$ dương, $q(t)$ đạt cực tiểu duy nhất tại nơi đạo hàm $q'(t) = 2\|\mathbf{w}\|^2 t - 2\,\mathbf{v}\cdot\mathbf{w}$ triệt tiêu, tức tại $t^\star = (\mathbf{v}\cdot\mathbf{w}) / (\mathbf{w}\cdot\mathbf{w})$. Thay $t^\star$ vào cho ta :eqref:`eq_mdl-projection`. Kiểm tra phần dư, ta thấy ngay $\mathbf{r}\cdot\mathbf{w} = \mathbf{v}\cdot\mathbf{w} - t^\star\,\mathbf{w}\cdot\mathbf{w} = 0$. $\blacksquare$

<!--en:64f6be81-->
Trong ví dụ của chúng ta, $q(t) = 5t^2 - 10t + 10$ đạt giá trị nhỏ nhất bằng $5$ tại $t^\star = 5/5 = 1$, khớp với các giá trị thử nghiệm lúc đầu. Ta gọi $\operatorname{proj}_{\mathbf{w}}\mathbf{v}$ là *hình chiếu*, hay *bóng chiếu*, của $\mathbf{v}$ lên $\mathbf{w}$. Hình chiếu giữ lại thành phần của $\mathbf{v}$ song hành cùng $\mathbf{w}$, còn phần dư giữ lại thành phần vuông góc với nó. Hãy lưu ý lý do ta yêu cầu $\mathbf{w} \neq \mathbf{0}$: vector không chẳng xác định phương nào cả, và việc đặt $\mathbf{w} = \mathbf{0}$ sẽ dẫn tới phép chia cho không.

<!--en:3c8c7e7e-->
Chính góc vuông ấy là lý do các bình phương độ dài cộng gộp với nhau thật gọn gàng. Hai vector $\mathbf{a}$ và $\mathbf{b}$ được gọi là *trực giao* bất cứ khi nào $\mathbf{a}\cdot\mathbf{b} = 0$. Khai triển bình phương độ dài của tổng hai vector khi đó cho ta *định lý Pythagoras*:

<!--en:17fcc80b-->
Ở bất kỳ số chiều nào, các thành phần trực giao đều cộng gộp bình phương độ dài mà không hề có số hạng chéo. Áp dụng cho phép phân tích $\mathbf{v} = \operatorname{proj}_{\mathbf{w}}\mathbf{v} + \mathbf{r}$ cho ta $\|\mathbf{v}\|^2 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2$, ứng với $10 = 5 + 5$ trong ví dụ vừa xét.

<!--en:6bd8ab0a-->
Chúng ta cũng sẽ cần độ dài của bóng chiếu kèm theo dấu cho biết bóng chiếu cùng chiều hay ngược chiều với $\mathbf{w}$. Nhân hệ số $t^\star$ với $\|\mathbf{w}\|$ cho ta *độ dài có dấu* này:

<!--en:e2b6348d-->
Trong ví dụ đang xét, đại lượng này bằng $5/\sqrt{5} = \sqrt{5}$, đúng bằng độ dài của vector $(2, 1)$. Độ dài có dấu này sẽ tái xuất hiện ở cuối mục dưới dạng khoảng cách có dấu từ một điểm tới một siêu phẳng. :numref:`fig_mdl-la-projection` minh họa trọn vẹn cấu trúc hình học đó.

<!--en:68c6ab69-->
![(a) Hình chiếu (bóng chiếu) của $\mathbf{v}=(1, 3)$ lên $\mathbf{w}=(2, 1)$ là $(2, 1)$; phần dư $(-1, 2)$ vuông góc với $\mathbf{w}$, nên $\|\mathbf{v}\|^2 = 10 = 5 + 5$. (b) Trường hợp dấu bằng của Cauchy–Schwarz: $\mathbf{v}$ cùng phương với $\mathbf{w}$ và phần dư triệt tiêu.](../img/mdl-la-projection.svg)

<!--en:5157fe18-->
### Bất đẳng thức Cauchy–Schwarz và góc giữa hai vector

<!--en:5034ed7d-->
Trong không gian $784$ chiều không có chiếc thước đo góc nào cả. Liệu "góc giữa hai bức ảnh" còn có ý nghĩa gì không? Đáng ngạc nhiên là câu trả lời xuất phát từ một câu hỏi đơn giản hơn nhiều: bóng chiếu của một vector có bao giờ dài hơn chính vector đó không? Phần (a) của :numref:`fig_mdl-la-projection` trả lời là không, bởi bóng chiếu chỉ là một cạnh góc vuông trong tam giác vuông nhận $\mathbf{v}$ làm cạnh huyền. Định lý Pythagoras biến bức tranh trực quan ấy thành một chứng minh đúng ở mọi số chiều.

<!--en:20fd32c9-->
**Mệnh đề (Cauchy–Schwarz).** *Với mọi vector $\mathbf{v}, \mathbf{w}$,*

<!--en:c2873e0f-->
*dấu bằng xảy ra khi và chỉ khi $\mathbf{v}$ và $\mathbf{w}$ cùng phương (vector này là một bội vô hướng của vector kia).*

<!--en:9c1f295e-->
**Chứng minh.** Nếu $\mathbf{w} = \mathbf{0}$, cả hai vế đều bằng không và hai vector hiển nhiên cùng phương. Ngược lại, tách $\mathbf{v}$ thành hình chiếu lên $\mathbf{w}$ cộng với phần dư trực giao $\mathbf{r}$. Theo định lý Pythagoras :eqref:`eq_mdl-pythagoras`,

<!--en:cd096625-->
Nhân cả hai vế với $\|\mathbf{w}\|^2$ rồi lấy căn bậc hai sẽ cho bất đẳng thức cần chứng minh. Dấu bằng xảy ra khi và chỉ khi $\mathbf{r} = \mathbf{0}$, tức $\mathbf{v} = t^\star\mathbf{w}$. Ngược lại, nếu $\mathbf{v} = t\mathbf{w}$ thì $|\mathbf{v}\cdot\mathbf{w}| = |t|\,\|\mathbf{w}\|^2 = \|\mathbf{v}\|\,\|\mathbf{w}\|$. $\blacksquare$

<!--en:fa7a1120-->
Nói một cách mộc mạc, cái bóng của một vector không bao giờ dài hơn bản thân vector ấy, và chỉ dài bằng đúng vector khi không còn sót lại gì trong phần dư. Nếu :numref:`sec_linear-algebra` chứng minh bất đẳng thức Cauchy–Schwarz bằng đại số, thì ở đây nó bước thẳng ra từ phần (a) của :numref:`fig_mdl-la-projection`, còn phần (b) minh họa trường hợp xảy ra dấu bằng.

<!--en:ad1703e5-->
Giờ ta đã có thể định nghĩa góc trong không gian có số chiều bất kỳ. Trên mặt phẳng, định lý hàm số cosin cho $\mathbf{v}\cdot\mathbf{w} = \|\mathbf{v}\|\|\mathbf{w}\|\cos\theta$ (:numref:`sec_linear-algebra`). Trong $\mathbb{R}^d$, ta không có tam giác vật lý nào để đặt thước đo, nên ta biến đồng nhất thức này thành định nghĩa. Với hai vector khác không $\mathbf{v}, \mathbf{w} \in \mathbb{R}^d$, *góc* giữa chúng là

<!--en:6d39c8db-->
Vì hàm $\arccos$ chỉ xác định trên đoạn $[-1, 1]$, công thức này chỉ có nghĩa khi tỷ số bên trong nằm gọn trong đoạn đó, và bất đẳng thức Cauchy–Schwarz đảm bảo điều ấy luôn đúng. Nhờ vậy góc xác định tốt ở mọi số chiều, và công thức tích vô hướng trên mặt phẳng lập tức nghiệm đúng ở khắp nơi như một hệ quả trực tiếp:

<!--en:e027dd9b-->
Hai trường hợp dấu bằng của bất đẳng thức Cauchy–Schwarz tương ứng với $\theta = 0$ (hai vector cùng chiều) và $\theta = \pi$ (hai vector ngược chiều).

<!--en:fd46839c-->
Một băn khoăn tự nhiên đặt ra: liệu định nghĩa đại số này có khớp với số đo góc mà chiếc thước đo góc thực sự đo được hay không? Câu trả lời là có. Hai vector bất kỳ luôn cùng nằm trong một mặt phẳng hai chiều (hoặc một đường thẳng nếu chúng cùng phương), và bên trong mặt phẳng đó hình học phẳng thông thường áp dụng nguyên vẹn. Phép chiếu xây dựng cho ta hệ tọa độ vuông góc ngay trên mặt phẳng ấy: đặt $\mathbf{q}_1 = \mathbf{w}/\|\mathbf{w}\|$ và, nếu $\mathbf{r} \neq \mathbf{0}$, đặt $\mathbf{q}_2 = \mathbf{r}/\|\mathbf{r}\|$. Hai vector này có độ dài đơn vị và trực giao nhau, nên tích vô hướng giữa các tổ hợp tuyến tính của chúng hành xử hệt như tích vô hướng trong $\mathbb{R}^2$. Trong hệ tọa độ này, $\mathbf{w} = (\|\mathbf{w}\|, 0)$ và $\mathbf{v} = (\mathbf{v}\cdot\mathbf{w}/\|\mathbf{w}\|,\ \|\mathbf{r}\|)$. Góc mà thước đo góc đo được giữa hai mũi tên phẳng ấy có cosin bằng $(\mathbf{v}\cdot\mathbf{w}/\|\mathbf{w}\|)/\|\mathbf{v}\|$, khớp hoàn toàn với :eqref:`eq_mdl-angle_formula`. Với cặp ví dụ $\mathbf{v} = (1, 3)$ và $\mathbf{w} = (2, 1)$, ta thu được $\cos\theta = 5/(\sqrt{10}\sqrt{5}) = 1/\sqrt{2}$, tức $\theta = 45^\circ$.

<!--en:c37d00ee-->
Với các vector khác không, tính trực giao đồng nghĩa với $\theta = \pi/2$. Định nghĩa tính trực giao qua điều kiện $\mathbf{v}\cdot\mathbf{w} = 0$ mang lại sự tiện lợi nhỏ là bao gồm luôn cả vector không: nó trực giao với mọi vector dù không có góc nào xác định cho nó.

<!--en:5ee71a04-->
Chuyển :eqref:`eq_mdl-angle_formula` thành mã nguồn chỉ mất hai dòng, đi kèm một chốt an toàn thực tế rất đáng chú ý. Hãy thử hàm trên cặp ví dụ quen thuộc và trên một cặp cùng phương cố tình chọn thật hiểm hóc, $\mathbf{v} = (10^8 + 1, 3, 7)$ và $3\mathbf{v}$, có cosin thực bằng $1$ và góc thực bằng $0$. Với cặp cùng phương này, ta cũng in thêm hiệu giữa cosin thô và $1$ cùng kết quả `arccos` khi chưa kẹp biên.

<!--en:3f9251d9-->
Con số đầu tiên là $0.785 = \pi/4$, khớp với góc $45^\circ$ của cặp ví dụ tính tay. Ba giá trị tiếp theo cho thấy vì sao `np.clip` là thiết yếu. Trong số học chính xác, bất đẳng thức Cauchy–Schwarz giữ tỷ số nằm trọn trong $[-1, 1]$. Nhưng trong số học dấu phẩy động, sai số làm tròn có thể đẩy nó nhô nhẹ qua biên một đơn vị ở chữ số cuối cùng: ở đây cặp cùng phương cho ra $1 + 2.2 \times 10^{-16}$, khiến `np.arccos` trả về `nan`. Kẹp giá trị vào đoạn $[-1, 1]$ khôi phục đúng đáp số bằng $0$.

<!--en:7e89e81d-->
Bất đẳng thức Cauchy–Schwarz cũng chứng minh rằng độ dài của tổng không bao giờ vượt quá tổng các độ dài. Khai triển $\|\mathbf{v} + \mathbf{w}\|^2$ rồi chặn số hạng chéo $2\,\mathbf{v}\cdot\mathbf{w}$ bởi $2\,\|\mathbf{v}\|\|\mathbf{w}\|$ nhờ :eqref:`eq_mdl-cauchy-schwarz` cho ta *bất đẳng thức tam giác*, $\|\mathbf{v} + \mathbf{w}\| \le \|\mathbf{v}\| + \|\mathbf{w}\|$, giống hệt như trong :numref:`sec_linear-algebra`.

<!--en:1b1046c8-->
## Không gian con và bình phương tối thiểu

<!--en:d3495f0e-->
### Bao tuyến tính, cơ sở và không gian con

<!--en:419d5f9e-->
Giả sử ta đo một đại lượng ba lần tại các thời điểm $t = 0, 1, 2$ và muốn khớp đường thẳng tốt nhất $C + Dt$ vào dữ liệu. Hãy xếp các giá trị đo thành vector $\mathbf{y} \in \mathbb{R}^3$, gom các mốc thời gian thành $\mathbf{t} = (0, 1, 2)$ và đặt $\mathbf{1} = (1, 1, 1)$. Tính giá trị đường thẳng tại ba thời điểm sinh ra vector $C\mathbf{1} + D\mathbf{t}$. Tìm đường thẳng tốt nhất do đó chính là tìm vector có dạng $C\mathbf{1} + D\mathbf{t}$ nằm gần $\mathbf{y}$ nhất. Khi $C$ và $D$ quét qua mọi số thực, các vector ứng viên này quét thành một mặt phẳng đi qua gốc tọa độ trong $\mathbb{R}^3$. Phép chiếu lên đường thẳng mới xử lý một hướng duy nhất; để xử lý các mặt phẳng và những đối tượng tương ứng ở số chiều cao hơn, ta cần một số khái niệm cơ bản. Bạn đọc đã quen với bao tuyến tính, cơ sở và không gian con có thể chuyển thẳng sang tiểu mục tiếp theo, nơi ta hoàn tất bài toán khớp đường thẳng.

<!--en:bef40482-->
Một tổng có trọng số $a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$ được gọi là một *tổ hợp tuyến tính* của $\mathbf{v}_1, \ldots, \mathbf{v}_k$. Tập hợp tất cả các tổ hợp tuyến tính như thế được gọi là *bao tuyến tính* (span) của chúng:

<!--en:a9e21417-->
Trong $\mathbb{R}^2$ (:numref:`fig_mdl-la-span`), bao tuyến tính của một vector khác không đơn lẻ là đường thẳng đi qua gốc tọa độ dọc theo hướng của nó, còn bao tuyến tính của hai vector không cùng nằm trên một đường thẳng qua gốc tọa độ là toàn bộ mặt phẳng. Trong bài toán khớp đường thẳng, tập hợp mọi đường ứng viên chính là $\operatorname{span}(\mathbf{1}, \mathbf{t})$.

<!--en:e12cb16d-->
![Trái: bao tuyến tính của một vector khác không $\mathbf{v}$ là tập hợp mọi bội vô hướng của nó, tạo thành đường thẳng qua gốc tọa độ và do đó là không gian con một chiều. Phải: hai vector không cùng nằm trên một đường thẳng qua gốc tọa độ sinh ra toàn bộ mặt phẳng; hình bình hành nét đứt phân tích $\mathbf{x}$ thành $2\mathbf{u} + \mathbf{w}$ với bộ tọa độ duy nhất nhờ $\mathbf{u}$ và $\mathbf{w}$ độc lập tuyến tính.](../img/mdl-la-span.svg)

<!--en:b5eefee7-->
Hãy để ý rằng một bao tuyến tính luôn đóng kín dưới phép cộng và phép nhân vô hướng: cộng hai tổ hợp tuyến tính hoặc nhân một tổ hợp tuyến tính với số thực đều tạo ra một tổ hợp tuyến tính khác. Bất kỳ tập vector khác rỗng nào thỏa mãn hai tính chất đóng này đều được gọi là *không gian con*. Mọi không gian con bắt buộc phải chứa vector không $\mathbf{0}$ (chỉ cần nhân một phần tử bất kỳ với $0$), nghĩa là đường thẳng hay mặt phẳng không đi qua gốc tọa độ thì không phải không gian con. Trong $\mathbb{R}^2$, các không gian con duy nhất gồm tập chỉ chứa gốc tọa độ, các đường thẳng đi qua gốc tọa độ và chính $\mathbb{R}^2$; trong $\mathbb{R}^3$, danh sách này có thêm các mặt phẳng đi qua gốc tọa độ.

<!--en:db1a9cbc-->
Một hệ vector sinh ra không gian con có thể chứa phần tử dư thừa. Bất cứ khi nào một vector đã nằm sẵn trong bao tuyến tính của các vector còn lại, ta có thể loại bỏ nó mà không hề làm co nhỏ bao tuyến tính. Một hệ vector được gọi là *độc lập tuyến tính* khi không có sự dư thừa nào như vậy, nghĩa là tổ hợp tuyến tính duy nhất $a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$ bằng $\mathbf{0}$ là tổ hợp tầm thường với mọi $a_i = 0$. Hai vector $\mathbf{1}$ và $\mathbf{t}$ của chúng ta độc lập tuyến tính: $a_1\mathbf{1} + a_2\mathbf{t} = (a_1,\, a_1 + a_2,\, a_1 + 2a_2)$ chỉ triệt tiêu khi $a_1 = a_2 = 0$.

<!--en:67c38f91-->
Một *cơ sở* của không gian con là một hệ vector độc lập tuyến tính sinh ra không gian con đó. Hai vector quen thuộc $\mathbf{e}_1 = (1, 0)$ và $\mathbf{e}_2 = (0, 1)$ lập thành *cơ sở chuẩn* của $\mathbb{R}^2$, dù cặp vector xiên góc trong :numref:`fig_mdl-la-span` cũng là một cơ sở tốt ngang hàng. Một định lý nền tảng của đại số tuyến tính (được chúng ta sử dụng không chứng minh) khẳng định rằng mọi cơ sở của cùng một không gian con đều chứa số lượng vector bằng nhau; số lượng chung ấy được gọi là *số chiều* của không gian con. Nhờ đó chữ $d$ trong cụm "không gian $d$ chiều" có ý nghĩa thật chuẩn xác: $\mathbb{R}^d$ có số chiều $d$ vì $\mathbf{e}_1, \ldots, \mathbf{e}_d$ là một cơ sở của nó. Tương tự, tập các đường thẳng ứng viên đang xét tạo thành một không gian con hai chiều nằm trong $\mathbb{R}^3$.

<!--en:317ca8f8-->
Chính tính độc lập tuyến tính mang lại bộ tọa độ duy nhất cho mọi điểm trong không gian con. Nếu $\mathbf{v}_1, \ldots, \mathbf{v}_k$ là cơ sở của không gian con $S$, thì mỗi $\mathbf{x} \in S$ chỉ có thể biểu diễn dưới dạng $\mathbf{x} = a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$ theo đúng một cách duy nhất. Tồn tại ít nhất một biểu diễn vì cơ sở sinh ra $S$. Nếu có hai biểu diễn ứng với các hệ số $a_i$ và $b_i$, trừ vế với vế sẽ cho $\sum_i (a_i - b_i)\,\mathbf{v}_i = \mathbf{0}$, và tính độc lập tuyến tính buộc $a_i = b_i$ với mọi $i$.

<!--en:ad2b1e90-->
Một khi đã cố định cơ sở, không gian con $k$ chiều hành xử hệt như $\mathbb{R}^k$: mỗi điểm được bộ hệ số $(a_1, \ldots, a_k)$ định danh duy nhất. Trong bài toán khớp đường thẳng của chúng ta, hai tọa độ ấy đơn giản là tung độ gốc $C$ và hệ số góc $D$.

<!--en:629b53ef-->
### Phép chiếu lên một không gian con

<!--en:381ab7b6-->
Hãy quay lại bài toán khớp đường thẳng với số liệu đo cụ thể $\mathbf{y} = (6, 0, 0)$. Ta muốn tìm điểm $C\mathbf{1} + D\mathbf{t}$ trên mặt phẳng $\operatorname{span}(\mathbf{1}, \mathbf{t})$ nằm gần $\mathbf{y}$ nhất. Khi chiếu lên một đường thẳng đơn lẻ, điểm gần nhất để lại phần dư trực giao với đường thẳng đó. Khi chiếu lên mặt phẳng, điểm gần nhất phải để lại phần dư trực giao với toàn bộ mặt phẳng, và vì thế trực giao với cả $\mathbf{1}$ lẫn $\mathbf{t}$ (điều ta sẽ chứng minh ngay bên dưới). Đặt cả hai tích vô hướng bằng không cho hệ hai phương trình tuyến tính hai ẩn:

<!--en:223d0bdd-->
Lấy phương trình thứ hai trừ phương trình thứ nhất được $2D = -6$, suy ra $D = -3$ và $C = 5$. Đường thẳng khớp tốt nhất là $5 - 3t$. Giá trị dự đoán tại $t = 0, 1, 2$ là $(5, 2, -1)$, để lại phần dư $\mathbf{r} = \mathbf{y} - (5, 2, -1) = (1, -2, 1)$. Cả hai điều kiện trực giao đều thỏa mãn: $\mathbf{r}\cdot\mathbf{1} = 1 - 2 + 1 = 0$ và $\mathbf{r}\cdot\mathbf{t} = 0 - 2 + 2 = 0$. Định lý Pythagoras một lần nữa tách gọn bình phương độ dài của $\mathbf{y}$: $36 = 30 + 6$. Để so sánh, nếu chỉ chiếu $\mathbf{y}$ lên riêng $\mathbf{1}$ thì ta thu được hàm hằng khớp $\mathbf{y}\cdot\mathbf{1}/\mathbf{1}\cdot\mathbf{1} = 2$ (trung bình mẫu), có phần dư $(4, -2, -2)$ mang bình phương độ dài bằng $24$. Cho phép thêm hệ số góc dọc theo $\mathbf{t}$ đã hạ sai số bình phương từ $24$ xuống chỉ còn $6$. :numref:`fig_mdl-la-least-squares` minh họa phép chiếu này trong $\mathbb{R}^3$.

<!--en:5881c1fd-->
![Bình phương tối thiểu dưới góc nhìn phép chiếu: vector đo $\mathbf{y}=(6, 0, 0)$ nằm ngoài mặt phẳng các đường thẳng ứng viên $C\mathbf{1}+D\mathbf{t}$; điểm gần nhất trên mặt phẳng là $(5, 2, -1)$ (ứng với đường thẳng $5-3t$), còn phần dư $(1, -2, 1)$ vuông góc với cả $\mathbf{1}$ lẫn $\mathbf{t}$.](../img/mdl-la-least-squares.svg)

<!--en:806b6db2-->
Để phát biểu và chứng minh kết quả tổng quát thật gọn gàng, ta nên chọn một cơ sở gồm các vector đôi một trực giao và có độ dài đơn vị. Một cơ sở $\mathbf{q}_1, \ldots, \mathbf{q}_k$ của không gian con $S \subseteq \mathbb{R}^n$ được gọi là *trực chuẩn* (orthonormal) khi mọi vector đều thỏa mãn $\|\mathbf{q}_i\| = 1$ và hai vector phân biệt bất kỳ thỏa mãn $\mathbf{q}_i\cdot\mathbf{q}_j = 0$. Mọi hệ sinh hữu hạn đều có một cơ sở như vậy: :numref:`subsec_mdl-gram-schmidt` dựng trực tiếp cơ sở đó mà không dùng gì ngoài phép chiếu lên đường thẳng. Nếu xếp các vector cơ sở này làm các cột của ma trận $\mathbf{Q}$ kích thước $n \times k$, tính trực chuẩn viết gọn thành $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_k$, bởi phần tử $(i, j)$ của $\mathbf{Q}^\top\mathbf{Q}$ chính là $\mathbf{q}_i\cdot\mathbf{q}_j$. Xuyên suốt chương này, ta dành riêng chữ cái $\mathbf{Q}$ cho ma trận có các cột trực chuẩn. Mệnh đề sau đây là kết quả chủ lực mà phần còn lại của chương viện dẫn nhiều nhất.

<!--en:1065ae07-->
**Mệnh đề (phép chiếu lên không gian con).** *Giả sử $\mathbf{Q}$ có các cột trực chuẩn sinh ra $S$, và đặt $\mathbf{P} =
\mathbf{Q}\mathbf{Q}^\top$. Khi đó với mọi $\mathbf{x} \in \mathbb{R}^n$:*
(i) *$\mathbf{P}\mathbf{x} \in S$, và phần dư $\mathbf{x} -
\mathbf{P}\mathbf{x}$ trực giao với mọi vector thuộc $S$;*
(ii) *$\mathbf{P}\mathbf{x}$ là điểm thuộc $S$ nằm gần $\mathbf{x}$ nhất và là duy nhất;*
(iii) *$\mathbf{P}^2 = \mathbf{P}$ và $\mathbf{P}^\top = \mathbf{P}$.*

<!--en:ac543032-->
**Chứng minh.** Với (i), $\mathbf{P}\mathbf{x} = \mathbf{Q}(\mathbf{Q}^\top\mathbf{x})$ là tổ hợp tuyến tính các cột của $\mathbf{Q}$ nên nằm trong $S$. Nhân phần dư từ bên trái với $\mathbf{Q}^\top$ cho ta

<!--en:0d321c20-->
nên phần dư trực giao với từng cột $\mathbf{q}_i$, và do đó trực giao với mọi tổ hợp tuyến tính của chúng. Với (ii), lấy bất kỳ $\mathbf{s} \in S$ và viết $\mathbf{x} - \mathbf{s} = (\mathbf{x} - \mathbf{P}\mathbf{x}) + (\mathbf{P}\mathbf{x} - \mathbf{s})$. Vì $\mathbf{P}\mathbf{x} - \mathbf{s}$ nằm trong $S$ còn $\mathbf{x} - \mathbf{P}\mathbf{x}$ trực giao với $S$, định lý Pythagoras :eqref:`eq_mdl-pythagoras` cho

<!--en:70de726d-->
dấu bằng chỉ xảy ra khi $\mathbf{s} = \mathbf{P}\mathbf{x}$. Với (iii), $\mathbf{P}^2 = \mathbf{Q}(\mathbf{Q}^\top\mathbf{Q})\mathbf{Q}^\top =
\mathbf{Q}\mathbf{Q}^\top = \mathbf{P}$ và $\mathbf{P}^\top = (\mathbf{Q}^\top)^\top\mathbf{Q}^\top = \mathbf{P}$. $\blacksquare$

<!--en:bbf24b27-->
Ngược lại, điều kiện trực giao ở (i) xác định duy nhất điểm gần nhất. Nếu một điểm $\mathbf{s} \in S$ nào đó để lại phần dư $\mathbf{x} - \mathbf{s}$ trực giao với $S$, thì hiệu $\mathbf{P}\mathbf{x} - \mathbf{s} = (\mathbf{x} - \mathbf{s}) - (\mathbf{x} - \mathbf{P}\mathbf{x})$ vừa nằm trong $S$ vừa trực giao với $S$, suy ra tự trực giao với chính nó, buộc $\mathbf{s} = \mathbf{P}\mathbf{x}$. Đó là lý do việc giải hai phương trình trực giao trong bài toán khớp đường thẳng chắc chắn trả về điểm gần nhất.

<!--en:6b0a66d2-->
Mỗi vế trong tính chất (iii) đều mang ý nghĩa hình học rõ rệt. Đẳng thức $\mathbf{P}^2 = \mathbf{P}$ nói rằng chiếu thêm lần thứ hai không làm thay đổi gì nữa, vì lần chiếu đầu tiên đã rơi vào trong $S$. Tính đối xứng $\mathbf{P}^\top = \mathbf{P}$ chính là điều làm cho phép chiếu trở thành *trực giao*. Một ma trận thỏa mãn $\mathbf{P}^2 = \mathbf{P}$ nhưng không đối xứng là phép chiếu *xiên*: nó đưa các vector vào không gian cột dọc theo một phương nghiêng và nhìn chung không trúng điểm gần nhất (:exref:`ex_mdl-geometry-linear-algebraic-ops-projectors`). Trong trường hợp một chiều $k = 1$, chọn cột đơn vị duy nhất $\mathbf{q} = \mathbf{w}/\|\mathbf{w}\|$ sẽ thu gọn $\mathbf{P} = \mathbf{q}\mathbf{q}^\top$ thẳng về công thức chiếu lên đường thẳng :eqref:`eq_mdl-projection` trước đó.

<!--en:b116e9c4-->
Bài toán khớp đường thẳng của chúng ta là một ví dụ của *bình phương tối thiểu*, bài toán tối ưu hóa nằm ở trái tim của hồi quy tuyến tính. Gọi $\mathbf{A}$ là ma trận dữ liệu có các hàng là mẫu và các cột là đặc trưng, còn $\mathbf{y}$ là vector mục tiêu. Bình phương tối thiểu tìm vector hệ số $\mathbf{x}$ cực tiểu hóa sai số bình phương:

<!--en:2ea316d1-->
Khi $\mathbf{x}$ quét qua mọi vector hệ số, tích $\mathbf{A}\mathbf{x}$ quét ra bao tuyến tính của các cột trong $\mathbf{A}$, được gọi là *không gian cột* $\operatorname{col}(\mathbf{A})$. Do đó, bình phương tối thiểu đi tìm điểm thuộc $\operatorname{col}(\mathbf{A})$ nằm gần $\mathbf{y}$ nhất. Theo mệnh đề phép chiếu, điểm đó là điểm có phần dư $\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}$ trực giao với mọi cột của $\mathbf{A}$. Viết điều kiện trực giao này dưới dạng $\mathbf{A}^\top(\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}) = \mathbf{0}$ sinh ra *hệ phương trình chuẩn* (normal equations):

<!--en:24a0a268-->
Đây chính là dạng ma trận của hệ $2 \times 2$ ta đã giải bằng tay: với bài toán khớp đường thẳng, $\mathbf{A} = [\mathbf{1}\ \mathbf{t}]$ cho $\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}3&3\\3&5\end{smallmatrix}\right)$ và $\mathbf{A}^\top\mathbf{y} = (6, 0)$. Bất cứ khi nào các cột của $\mathbf{A}$ độc lập tuyến tính, ma trận $\mathbf{A}^\top\mathbf{A}$ khả nghịch và bộ hệ số tối ưu $\hat{\mathbf{x}}$ là duy nhất. Ngay cả khi các cột phụ thuộc tuyến tính, vector dự đoán $\mathbf{A}\hat{\mathbf{x}}$ vẫn duy nhất vì nó vẫn là điểm gần nhất trong $\operatorname{col}(\mathbf{A})$, dù có thể có nhiều hơn một vector hệ số $\hat{\mathbf{x}}$ cùng tạo ra nó.

<!--en:e863250c-->
Trong mã nguồn, vì thế ta có hai cách tính đường thẳng khớp $5 - 3t$: giải trực tiếp hệ phương trình chuẩn, hoặc chiếu thông qua $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$. Để thu được $\mathbf{Q}$, ta gọi `np.linalg.qr`, hàm xây dựng cơ sở trực chuẩn cho không gian cột của ma trận có các cột độc lập tuyến tính (chúng ta sẽ tự tay dựng cơ sở này ở tiểu mục kế tiếp).

<!--en:9b7ccddf-->
Cả hai con đường đều thu lại đúng kết quả tính tay: hai hệ số $C = 5$ và $D = -3$, vector giá trị chiếu $(5, 2, -1)$ cùng phần dư $(1, -2, 1)$. Hai chuẩn kiểm tra ở dòng thứ hai đều triệt tiêu tới mức làm tròn dấu phẩy động, xác nhận $\mathbf{P}^2 = \mathbf{P}$ và $\mathbf{Q}^\top\mathbf{r} = \mathbf{0}$.

<!--en:f30c7218-->
Trên một bài toán nhỏ và có điều kiện tốt như thế này, hai phương pháp trùng khít hoàn toàn. Tuy nhiên, khi các cột của $\mathbf{A}$ gần phụ thuộc tuyến tính, việc nhân lập $\mathbf{A}^\top\mathbf{A}$ sẽ làm bình phương số điều kiện của bài toán, tức độ nhạy trước sai số làm tròn (như chúng ta sẽ chứng minh trong :numref:`subsec_mdl-condition-number`). Vì lý do đó, các bộ giải bình phương tối thiểu thực tế đều tránh hệ phương trình chuẩn và làm việc trực tiếp trên cơ sở trực chuẩn của không gian cột.

<!--en:1e921c1c-->
### Quá trình Gram–Schmidt và phân rã QR

<!--en:96f1ccae-->
Làm thế nào ta thực sự xây dựng được một cơ sở trực chuẩn? Bằng cách chiếu lặp tiếp nối nhau. Cho hai vector độc lập tuyến tính, hãy giữ nguyên hướng của vector thứ nhất rồi lấy vector thứ hai trừ đi bóng chiếu của nó dọc theo vector thứ nhất. Theo mệnh đề phép chiếu, phần còn lại chắc chắn trực giao với vector thứ nhất.

<!--en:792335e2-->
Hãy thực hiện cụ thể trên $\mathbf{a}_1 = (3, 4)$ và $\mathbf{a}_2 = (1, 0)$. Chuẩn hóa $\mathbf{a}_1$ cho $\mathbf{q}_1 = \mathbf{a}_1/5 = (0.6, 0.8)$. Bóng chiếu của $\mathbf{a}_2$ lên $\mathbf{q}_1$ bằng $(\mathbf{q}_1\cdot\mathbf{a}_2)\,\mathbf{q}_1 = 0.6\,(0.6, 0.8) = (0.36, 0.48)$. Trừ bóng chiếu này đi còn lại $(1, 0) - (0.36, 0.48) = (0.64, -0.48)$, một vector có độ dài $0.8$ và quả thực trực giao với $\mathbf{q}_1$ ($0.384 - 0.384 = 0$). Chuẩn hóa phần dư đó cho $\mathbf{q}_2 = (0.8, -0.6)$. Đọc ngược lại từng bước sẽ biểu diễn mỗi vector ban đầu theo cơ sở trực chuẩn mới:

<!--en:c1400eeb-->
Viết bằng ký hiệu ma trận, đây chính là $\mathbf{A} = \mathbf{Q}\mathbf{R}$, trong đó $\mathbf{A} = [\mathbf{a}_1\ \mathbf{a}_2]$, $\mathbf{Q} = [\mathbf{q}_1\ \mathbf{q}_2]$ và $\mathbf{R} = \left(\begin{smallmatrix}5&0.6\\0&0.8\end{smallmatrix}\right)$ gom các tích vô hướng $\mathbf{q}_i\cdot\mathbf{a}_j$. Hãy để ý lý do $\mathbf{R}$ có dạng tam giác trên: ngay từ cách dựng, mỗi $\mathbf{a}_j$ chỉ phụ thuộc vào $\mathbf{q}_1, \ldots, \mathbf{q}_j$.

<!--en:bf691021-->
Mở rộng ý tưởng này cho hệ độc lập tuyến tính bất kỳ $\mathbf{a}_1, \ldots, \mathbf{a}_k$ ta được *quá trình Gram–Schmidt*. Ta lần lượt xử lý các vector theo thứ tự: với mỗi $\mathbf{a}_j$, trừ đi các hình chiếu :eqref:`eq_mdl-projection` của nó lên những vector đơn vị $\mathbf{q}_1, \ldots, \mathbf{q}_{j-1}$ đã dựng trước đó, rồi chuẩn hóa phần dư để thu $\mathbf{q}_j$. Kết quả vừa là một cơ sở trực chuẩn cho $\operatorname{span}(\mathbf{a}_1, \ldots, \mathbf{a}_k)$ vừa là *phân rã QR* $\mathbf{A} = \mathbf{Q}\mathbf{R}$, trong đó $\mathbf{Q}$ có các cột trực chuẩn còn $\mathbf{R}$ là ma trận tam giác trên có các phần tử đường chéo dương. Tính độc lập tuyến tính là điều kiện thiết yếu cho dạng phân rã này, bởi nếu một vector đã nằm sẵn trong bao tuyến tính của những vector đứng trước thì phần dư bằng không và không thể chuẩn hóa. Nếu chỉ cần tìm một cơ sở trực chuẩn cho bao tuyến tính, ta đơn giản bỏ qua mọi vector có phần dư bằng không rồi đi tiếp. Nhờ vậy mọi hệ sinh hữu hạn đều cho một cơ sở trực chuẩn, chứng minh khẳng định tồn tại mà ta đã dựa vào ở trên.

<!--en:9979f561-->
Các thư viện tính toán số thực hiện phân rã QR bằng một thuật toán khác dựa trên các phép đối xứng gương, vốn ổn định hơn nhiều trong số học dấu phẩy động. Đầu ra của nó chỉ khớp với Gram–Schmidt sai khác dấu: đổi dấu một cột của $\mathbf{Q}$ đồng thời với hàng tương ứng của $\mathbf{R}$ giữ nguyên tích $\mathbf{Q}\mathbf{R}$. Khi $\mathbf{A}$ có các cột độc lập tuyến tính, những phép lật dấu ấy là sự tùy ý duy nhất. Hãy đối chiếu phép tính Gram–Schmidt hai bước của chúng ta với `np.linalg.qr` và xác nhận chúng tạo ra cùng các cột sai khác dấu.

<!--en:78f737a8-->
Quá trình Gram–Schmidt cho $(0.6, 0.8)$ và $(0.8, -0.6)$, trong khi `np.linalg.qr` trả về vector đối của cả hai cột kèm theo hai phần tử đường chéo $-5$ và $-0.8$ trong $\mathbf{R}$: cùng một cơ sở và, nếu kể tới dấu, cùng đúng các tích vô hướng $5$, $0.6$ và $0.8$ ta đã tìm bằng tay. Trong số học dấu phẩy động, thứ tự thực hiện các phép trừ cũng tạo ra khác biệt lớn. Trên những cột gần phụ thuộc tuyến tính, công thức viết ở trên, gọi là Gram–Schmidt *cổ điển*, dần dần đánh mất tính trực giao (:exref:`ex_mdl-geometry-linear-algebraic-ops-gram-schmidt`).

<!--en:fb799edf-->
## Độ tương đồng trong không gian nhiều chiều

<!--en:3e11721f-->
Tới thời điểm này, mọi kết quả đều đi kèm hình vẽ minh họa trong $\mathbb{R}^2$ hoặc $\mathbb{R}^3$. Bây giờ chúng ta bước sang những không gian không thể vẽ hình được nữa, đặt câu hỏi hai bức ảnh thực tế tương đồng tới mức nào và mức tương đồng ngẫu nhiên giữa hai vector không liên quan bằng bao nhiêu. Ta nạp bộ dữ liệu Fashion-MNIST (:numref:`sec_fashion_mnist`) qua `d2l.FashionMNIST` dưới dạng mảng NumPy, trải phẳng mỗi bức ảnh thành một hàng gồm $784$ điểm ảnh chuẩn hóa về đoạn $[0, 1]$.

<!--en:9a18cdc3-->
Mỗi bức ảnh trong $70{,}000$ bức ảnh này giờ là một điểm trong $\mathbb{R}^{784}$.

<!--en:cdacda60-->
### Độ tương đồng cosin

<!--en:baaf30d4-->
Tỷ số nằm bên trong :eqref:`eq_mdl-angle_formula` chính là *độ tương đồng cosin* (:numref:`sec_linear-algebra`):

<!--en:dd159002-->
Độ tương đồng cosin so sánh phương hướng và bỏ qua độ dài: một bức ảnh cùng bản sao của nó bị giảm độ sáng xuống còn $10\%$ nằm cách rất xa nhau theo khoảng cách Euclid, thế nhưng độ tương đồng cosin giữa chúng vẫn bằng $1$.

<!--en:f92b2d05-->
Tính bất biến theo thang độ lớn ấy đưa độ tương đồng cosin trở thành thước đo chuẩn cho truy vấn lân cận gần nhất trên không gian embedding và cho các hàm mục tiêu học tương phản như SimCLR :cite:`Chen.Kornblith.Norouzi.ea.2020`, vốn căn chỉnh hướng của các embedding sinh ra từ hai góc nhìn của cùng một bức ảnh. Tầng chú ý trong kiến trúc transformer gốc lại chọn hướng khác: nó dùng tích vô hướng *chưa chuẩn hóa* chia tỷ lệ cho $1/\sqrt{d}$ (vì lý do ta sẽ suy ra ngay sau đây), nên độ dài vector vẫn mang thông tin tại đó. Nhiều mô hình đời sau chuẩn hóa truy vấn và khóa trước tiên (:numref:`subsec_qk-norm`), đưa điểm chú ý quay trở lại dạng cosin có co giãn.

<!--en:1aa17ceb-->
### Tính gần trực giao của các hướng ngẫu nhiên

<!--en:301e8003-->
Giả sử ta chọn ngẫu nhiên hai bức ảnh không liên quan hoặc hai vector embedding không liên quan. Ta nên kỳ vọng độ tương đồng cosin giữa chúng bằng bao nhiêu thuần túy do ngẫu nhiên? Nếu thiếu mức chuẩn cơ sở, ta không thể phán đoán một giá trị cosin quan sát được có thực sự lớn hay không. Chuẩn cơ sở sáng sủa nhất là một hướng được chọn ngẫu nhiên đều trên mặt cầu đơn vị, không thiên vị bất kỳ vùng không gian nào.

<!--en:3b1a9ff9-->
**Mệnh đề (tính gần trực giao).** *Cố định một vector đơn vị $\mathbf{u} \in
\mathbb{R}^d$ và rút ngẫu nhiên đều $\mathbf{v}$ trên mặt cầu đơn vị trong $\mathbb{R}^d$. Khi đó $\cos\theta = \mathbf{u}\cdot\mathbf{v}$ thỏa mãn*

<!--en:fe1ec783-->
**Chứng minh.** Vì phân phối đều trên mặt cầu bất biến dưới phép quay, ta có thể quay hệ trục tọa độ để $\mathbf{u} = \mathbf{e}_1$; khi đó $\cos\theta = v_1$. Phân phối cũng không đổi khi đảo dấu $\mathbf{v} \mapsto -\mathbf{v}$, nên $\mathbb{E}[v_1] = 0$. Do tính đối xứng giữa các trục, mọi tọa độ đều có cùng mômen bậc hai $\mathbb{E}[v_i^2]$. Vì $\sum_{i=1}^d v_i^2 = \|\mathbf{v}\|^2 = 1$, lấy kỳ vọng hai vế cho $d\,\mathbb{E}[v_1^2] = \mathbb{E}\bigl[\sum_{i=1}^d v_i^2\bigr] = 1$, suy ra $\textrm{Var}(\cos\theta) = \mathbb{E}[v_1^2] = 1/d$. Cận xác suất đuôi suy trực tiếp từ bất đẳng thức Chebyshev, $\Pr(|X - \mathbb{E}[X]| \ge \varepsilon) \le \textrm{Var}(X)/\varepsilon^2$ (:numref:`sec_prob`). $\blacksquare$

<!--en:caf824ff-->
Như vậy giá trị cosin điển hình giữa hai hướng ngẫu nhiên có cỡ $1/\sqrt{d}$. Ở $d = 784$, độ lệch chuẩn bằng $1/28 \approx 0.036$, nghĩa là hai hướng ngẫu nhiên trong không gian ảnh hầu như lúc nào cũng chỉ lệch khỏi góc vuông vài độ. Bất đẳng thức Chebyshev chặn xác suất gặp $|\cos\theta| \ge 0.1$ ở mức $1/(784 \cdot 0.01) \approx 0.13$, trong khi xác suất thực sự nhỏ hơn $0.01$. Cận Chebyshev khá lỏng vì chỉ sử dụng phương sai; các cận suy giảm hàm mũ chặt hơn sẽ xuất hiện trong :numref:`sec_mdl-concentration-generalization`.

<!--en:9f0ccbbb-->
Không gian ít chiều lại mang diện mạo hoàn toàn khác (:numref:`fig_mdl-la-cosine-highd`). Trên mặt phẳng ($d = 2$), góc giữa một hướng cố định và một hướng ngẫu nhiên phân phối đều trên $[0, \pi]$, nên xác suất rơi trong phạm vi $0.1$ radian quanh phương vuông góc cũng bằng đúng xác suất rơi trong phạm vi $0.1$ radian quanh phương cùng phương (mỗi vùng khoảng $6\%$). Thế nhưng giá trị *cosin* lại dồn đống gần $\pm 1$, bởi hàm $\cos\theta$ thoải phẳng ra ở gần $\theta = 0$ và $\theta = \pi$: xác suất để $|\cos\theta| > 0.9$ lên tới khoảng $0.29$, so với chỉ $0.06$ cho $|\cos\theta| < 0.1$. Trong không gian $d = 3$, cosin phân phối đều trên đoạn $[-1, 1]$, một kết quả cổ điển mà Archimedes đã biết. Bắt đầu từ $d = 4$, hàm mật độ nhô đỉnh tại $0$; tới $d = 10$ nó tạo thành hình chuông có bề rộng cỡ $1/\sqrt{10} \approx 0.32$, và tới $d = 1000$ nó đã thu hẹp thành một mũi nhọn sắc có bề rộng xấp xỉ $0.03$.

<!--en:bacff0e4-->
![Biểu đồ tần suất cosin góc giữa các cặp vector đơn vị ngẫu nhiên độc lập ở số chiều $d = 2$, $10$ và $1000$. Tại $d = 2$, giá trị cosin dồn về gần $\pm 1$ dù góc phân phối đều. Tới $d = 10$, phân phối mang dáng hình chuông quanh $0$, và tới $d = 1000$ thì tập trung thành một đỉnh nhọn bề rộng $\approx 1/\sqrt{d}$, khớp đúng mệnh đề.](../img/mdl-la-cosine-highd.svg)

<!--en:3d0eff3b-->
Hãy kiểm tra chuẩn cơ sở đẳng hướng này tại $d = 784$ bằng mô phỏng. Vì phân phối của vector Gauss chuẩn tắc bất biến quay, chuẩn hóa nó về độ dài một sẽ sinh ra một vector đơn vị ngẫu nhiên đều. Ngay trong cùng ô mã, ta cũng ước lượng thêm một phương sai sắp dùng cho cơ chế chú ý: phương sai của $\mathbf{q}\cdot\mathbf{k}$ đối với hai vector chuẩn tắc độc lập trong không gian $64$ chiều.

<!--en:d5b6876d-->
Độ lệch chuẩn thực nghiệm khớp với $1/\sqrt{784} \approx 0.036$, còn phương sai của tích vô hướng chưa chuẩn hóa nằm sát $64$, đúng bằng số chiều.

<!--en:a55c9d3d-->
Tuy nhiên, dữ liệu thực tế hiếm khi đẳng hướng. Liệu hai bức ảnh Fashion-MNIST không liên quan có hành xử như hai vector gần trực giao không? Hãy lấy mẫu $5{,}000$ cặp ảnh kiểm tra ngẫu nhiên và đo cosin của chúng, trước hết trên giá trị điểm ảnh thô rồi sau đó trên ảnh đã trừ ảnh trung bình tập huấn luyện.

<!--en:bdc7c618-->
Khác xa hoàn toàn. Các ảnh thô có cosin trung bình khoảng $0.6$ kèm độ lệch chuẩn cỡ $0.18$, chẳng hề giống mức $0 \pm 0.036$. Lý do rất đơn giản: cường độ điểm ảnh không âm, nên mọi bức ảnh đều nằm chung trong góc phần tư dương của $\mathbb{R}^{784}$, khiến tích vô hướng âm không bao giờ xảy ra. Trừ đi bức ảnh trung bình sẽ đưa trung bình cosin về $0$, nhưng độ lệch chuẩn của chúng vẫn khoảng $0.34$, gần gấp mười lần mức đẳng hướng. Theo mệnh đề vừa chứng minh, độ trải $0.34$ tương ứng với các hướng ngẫu nhiên chỉ trong khoảng tám hoặc chín chiều ($1/0.34^2$ nằm giữa $8$ và $9$). Đánh giá qua cosin góc, đám mây ảnh sau quy tâm hành xử như thể sống trong không gian chưa tới mười chiều chứ không phải $784$ chiều, hé lộ sớm cấu trúc hạng thấp mà ta sẽ nghiên cứu trong :numref:`sec_mdl-svd-low-rank`. Về mặt thực hành, điều này có nghĩa một giá trị cosin chỉ được xem là lớn khi nó vượt trội rõ rệt so với độ trải nền của các cặp không liên quan rút từ *cùng* bộ dữ liệu; việc huấn luyện mô hình embedding chính là quá trình đẩy các cặp có liên quan vượt lên trên mức nền đó.

<!--en:c078f0e2-->
### Thang độ lớn của điểm số chú ý

<!--en:aa1c0d22-->
Cơ chế chú ý tích vô hướng (:numref:`sec_attention-scoring-functions`) chấm điểm truy vấn $\mathbf{q} \in \mathbb{R}^d$ đối chiếu với các khóa $\mathbf{k}_1, \mathbf{k}_2, \ldots$ bằng biểu thức $\mathbf{q}\cdot\mathbf{k}_j/\sqrt{d}$ rồi đưa các điểm số ấy qua hàm softmax :cite:`Vaswani.Shazeer.Parmar.ea.2017`. Một phép tính phương sai ngắn gọn giải thích thừa số $\sqrt{d}$ từ đâu mà có. Giả sử toàn bộ $2d$ phần tử của $\mathbf{q}$ và $\mathbf{k}$ độc lập đôi một với kỳ vọng $0$ và phương sai $1$. Khi đó mỗi tích $q_i k_i$ có kỳ vọng $0$ và phương sai $\mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] = 1$, đồng thời các số hạng khác chỉ số không tương quan vì $\mathbb{E}[(q_i k_i)(q_j k_j)] = \mathbb{E}[q_i]\,\mathbb{E}[k_i]\,\mathbb{E}[q_j]\,\mathbb{E}[k_j] = 0$ với mọi $i \neq j$. Do vậy phương sai của $d$ số hạng cộng thẳng vào nhau:

<!--en:b15a3f27-->
Suy ra tích vô hướng thô có độ lệch chuẩn $\sqrt{d}$ tăng dần theo số chiều mỗi đầu chú ý; chia cho $\sqrt{d}$ sẽ khôi phục phương sai đơn vị. Nếu không chia tỷ lệ như vậy, hàm softmax sẽ bão hòa thành những trọng số gần như one-hot. Với $d = 64$, điểm số thô có độ lệch chuẩn bằng $8$, và hai điểm số cách nhau $8$ đơn vị nhận trọng số softmax $0.9997$ và $0.0003$; chia cho $\sqrt{d} = 8$ đưa cặp trọng số trở về mức cân đối $0.73$ và $0.27$. Góc nhìn hình học cũng dẫn tới đúng tỷ lệ ấy: mỗi vector có độ dài cỡ $\sqrt{d}$, trong khi cosin góc giữa hai hướng không liên quan cỡ $1/\sqrt{d}$, nên tích vô hướng của chúng có độ lớn điển hình bằng $\sqrt{d}\cdot\sqrt{d}\cdot (1/\sqrt{d}) = \sqrt{d}$.

<!--en:4e03ff86-->
Tuy vậy, tính gần trực giao không làm cho các khóa không liên quan trở nên vô hại khi số lượng khóa rất lớn. Dù một giá trị cosin không liên quan đơn lẻ có thang $1/\sqrt{d}$, giá trị cosin *lớn nhất* trong số $n$ khóa độc lập lại tăng, ở bậc cao nhất, theo $\sqrt{2\ln n / d}$. Trong một chỉ mục truy hồi lớn, mức khớp nền trường hợp xấu nhất này cao gấp nhiều lần $1/\sqrt{d}$, nên khóa thực sự liên quan phải vượt qua ngưỡng cao hơn hẳn, và quá trình huấn luyện đảm nhiệm việc tạo ra khoảng cách đó (:exref:`ex_mdl-geometry-linear-algebraic-ops-random-cosines` định lượng cụ thể hiệu ứng này bằng số liệu).

<!--en:f9f996c7-->
## Siêu phẳng và ranh giới quyết định

<!--en:09326fa0-->
Một bộ phân loại tuyến tính đặt hai câu hỏi hình học về vector đầu vào $\mathbf{x}$: nó rơi về phía nào của ranh giới quyết định, và nó nằm cách ranh giới đó bao xa? Xuyên suốt mục này, ta viết phương trình ranh giới dưới dạng $\mathbf{w}\cdot\mathbf{x} + b = 0$.

<!--en:267a7007-->
### Siêu phẳng và khoảng cách có dấu

<!--en:ded15950-->
Trên mặt phẳng, phương trình này xác định một đường thẳng, và một ví dụ nhanh sẽ làm rõ vai trò của $\mathbf{w}$ cùng $b$. Chọn $\mathbf{w} = (2, 1)$ và $b = -1$. Các điểm thỏa mãn $2x + y - 1 = 0$ tạo thành đường thẳng $y = 1 - 2x$. Mọi điểm $\mathbf{x}$ trên đường thẳng này đều thỏa mãn $\mathbf{w}\cdot\mathbf{x} = -b$, nên bóng chiếu của nó lên $\mathbf{w}$ có cùng độ dài có dấu :eqref:`eq_mdl-signed-length`:

<!--en:de579ee2-->
Về mặt hình học, đường thẳng chạy vuông góc với $\mathbf{w}$ và cắt vector đó tại vị trí có dấu $-b/\|\mathbf{w}\|$, cách gốc tọa độ một khoảng $|b|/\|\mathbf{w}\| = 1/\sqrt{5} \approx 0.45$.

<!--en:5b710d5e-->
Sang số chiều cao hơn không có gì thay đổi. Một *siêu phẳng* (hyperplane) trong $\mathbb{R}^d$ là tập hợp $\{\mathbf{x} : \mathbf{w}\cdot\mathbf{x} + b = 0\}$ với $\mathbf{w} \neq \mathbf{0}$; ta gọi $\mathbf{w}$ là vector *pháp tuyến* và $b$ là *độ lệch* của nó. Nó đơn giản là bản sao tịnh tiến của không gian con $\mathbf{w}\cdot\mathbf{x} = 0$, vốn có số chiều $d - 1$ (:numref:`subsec_mdl-rank`): là đường thẳng trong $\mathbb{R}^2$, là mặt phẳng trong $\mathbb{R}^3$ và là tấm phẳng $783$ chiều bên trong không gian ảnh. Siêu phẳng chia $\mathbb{R}^d$ thành hai *nửa không gian*, $\mathbf{w}\cdot\mathbf{x} + b > 0$ và $\mathbf{w}\cdot\mathbf{x} + b < 0$. Thay đổi $b$ sẽ tịnh tiến siêu phẳng song song với chính nó dọc theo phương $\mathbf{w}$ mà không làm nghiêng góc của nó.

<!--en:b183d8d7-->
Một điểm tùy ý $\mathbf{x}$ nằm cách siêu phẳng bao xa? Chọn bất kỳ điểm $\mathbf{x}_0$ nằm trên siêu phẳng, sao cho $\mathbf{w}\cdot\mathbf{x}_0 = -b$. Khoảng cách từ $\mathbf{x}$ tới siêu phẳng chính là độ dài có dấu của bóng chiếu vector độ dời $\mathbf{x} - \mathbf{x}_0$ lên pháp tuyến $\mathbf{w}$, cho ta *khoảng cách có dấu*

<!--en:6df46c96-->
Hãy để ý rằng $\mathbf{x}_0$ tự triệt tiêu hoàn toàn: khoảng cách có dấu chỉ phụ thuộc vào $\mathbf{x}$, $\mathbf{w}$ và $b$. Nó mang dấu dương ở phía mà $\mathbf{w}$ trỏ tới, mang dấu âm ở phía đối diện và bằng không ngay trên siêu phẳng. Trong ví dụ phẳng vừa xét, gốc tọa độ nằm ở khoảng cách có dấu $-1/\sqrt{5}$, còn điểm $(1, 1)$ có điểm số $\mathbf{w}\cdot\mathbf{x} + b = 2$, nằm ở khoảng cách có dấu $+2/\sqrt{5} \approx 0.89$ về phía dương; điểm gần nó nhất trên đường thẳng là $(1, 1) - (2/5)(2, 1) = (0.2, 0.6)$. Điểm $(0, 1)$ có điểm số $0$ nên nằm ngay trên đường thẳng (:numref:`fig_mdl-la-hyperplane`).

<!--en:9318899b-->
![Siêu phẳng $\mathbf{w}\cdot\mathbf{x}+b=0$ có pháp tuyến $\mathbf{w}$. Trái: với $\mathbf{w}=(2, 1)$ và $b=-1$, siêu phẳng là đường thẳng $2x+y=1$ cách gốc tọa độ $1/\sqrt{5}$; điểm $(1, 1)$ nằm ở khoảng cách có dấu $2/\sqrt{5}$ về phía $\mathbf{w}$ hướng tới, và nửa mặt phẳng tô màu là miền $\mathbf{w}\cdot\mathbf{x}+b>0$. Phải: trong không gian ba chiều, cùng phương trình ấy xác định một mặt phẳng.](../img/mdl-la-hyperplane.svg)

<!--en:07751cce-->
Với một mẫu có nhãn $(\mathbf{x}, y)$ trong đó $y \in \{-1, +1\}$, ta còn muốn biết nó có rơi về *đúng* phía hay không. Nhân khoảng cách có dấu với nhãn xác định *lề* (margin) $y\,(\mathbf{w}\cdot\mathbf{x} + b)/\|\mathbf{w}\|$, đại lượng mang giá trị dương khi phân loại đúng và càng lớn khi điểm dữ liệu nằm càng sâu bên trong nửa không gian của lớp nó. Phép nhân co giãn $(\mathbf{w}, b) \to (c\mathbf{w}, cb)$ với $c > 0$ bất kỳ giữ nguyên cả siêu phẳng lẫn lề, trong khi nhân điểm số thô $\mathbf{w}\cdot\mathbf{x} + b$ lên $c$ lần. Do đó mọi hàm mục tiêu học máy cực đại hóa điểm số thô đều phải kèm theo ràng buộc lên thang độ lớn của $\mathbf{w}$.

<!--en:18cd2177-->
### Bộ phân loại trung bình gần nhất

<!--en:894b69eb-->
Ta nên chọn siêu phẳng nào để phân tách hai lớp dữ liệu? Quy tắc đơn giản nhất không cần bất kỳ bước huấn luyện lặp nào: gán $\mathbf{x}$ về lớp có vector trung bình nằm gần hơn. Đáng chú ý là bản thân quy tắc này chính là một siêu phẳng duy nhất. Ký hiệu $\bar{\mathbf{x}}_0$ và $\bar{\mathbf{x}}_1$ là trung bình của hai lớp. Khai triển hai bình phương khoảng cách, số hạng bậc hai $\|\mathbf{x}\|^2$ tự triệt tiêu ở cả hai vế:

<!--en:9317fa38-->
Áp dụng hằng đẳng thức $\|\mathbf{a}\|^2 - \|\mathbf{c}\|^2 = (\mathbf{a} - \mathbf{c})\cdot(\mathbf{a} + \mathbf{c})$, bất đẳng thức cuối trở thành $\mathbf{w}\cdot\mathbf{x} + b > 0$ với

<!--en:3f565447-->
Như vậy quy tắc "trung bình gần nhất" chẳng qua là siêu phẳng trung trực: pháp tuyến của nó hướng từ tâm lớp này sang tâm lớp kia, và bản thân siêu phẳng cắt ngang ngay qua trung điểm nối hai tâm. Không có ngưỡng nào cần tinh chỉnh thủ công, và quy tắc này bất biến dưới phép co giãn đồng đều cường độ điểm ảnh: nhân mọi điểm ảnh với $c > 0$ sẽ biến $\mathbf{w} \to c\mathbf{w}$ và $b \to c^2 b$, nhân mọi điểm số lên $c^2$ lần mà không làm đổi bất kỳ dự đoán nào (:exref:`ex_mdl-geometry-linear-algebraic-ops-nearest-centroid` mở rộng tính bất biến này sang phép quay và phép tịnh tiến, đồng thời chỉ ra một phép co giãn riêng từng điểm ảnh *có* làm thay đổi dự đoán).

<!--en:bed05b0b-->
Trước khi thử nghiệm bộ phân loại này trên áo phông và quần dài, hãy quan sát hai ảnh trung bình của hai lớp và tính góc giữa chúng.

<!--en:caaa38a9-->
Cả hai bức ảnh trung bình tuy mờ nhòe nhưng nhận ra được ngay lập tức. Chúng chỉ lệch nhau khoảng $33^\circ$ (cosin bằng $0.84$), còn xa mới trực giao, bởi cả hai trang phục đều chiếm vùng sáng ở chính giữa khung hình. Nhìn hai vector trung bình sát góc nhau đến thế dễ làm ta bi quan, nhưng bộ phân loại trung bình gần nhất không đòi hỏi hai trung bình phải trực giao; nó chỉ dựa vào *hiệu* của chúng. Hãy đánh giá nó trên toàn bộ $2{,}000$ ảnh kiểm tra của áo phông và quần dài.

<!--en:25abcf77-->
Quy tắc phân loại đúng khoảng $92\%$ số ảnh kiểm tra, chỉ đặt nhầm $169$ ảnh trong tổng số $2{,}000$ ảnh sang phía bên kia. Toàn bộ việc ta làm chỉ là lấy trung bình từng lớp rồi kiểm tra mỗi ảnh kiểm tra rơi về phía nào của một siêu phẳng duy nhất.

<!--en:302a4735-->
Để hiểu số lỗi còn lại phát sinh từ đâu, ta nén mỗi bức ảnh kiểm tra thành một con số duy nhất là khoảng cách có dấu :eqref:`eq_mdl-signed-distance` từ nó tới ranh giới, rồi vẽ biểu đồ tần suất cho từng lớp.

<!--en:ede3ffaa-->
Hai lớp tạo thành hai đỉnh phân bố tách biệt có phần đuôi vắt qua ranh giới. Lớp áo phông tạo thành gò rộng tập trung quanh $-4$, trong khi lớp quần dài tạo đỉnh nhọn hơn gần $+4$ kèm phần đuôi dài vươn về phía điểm không. Xét trung bình, mỗi lớp nằm gần khoảng cách có dấu của trung bình tập huấn luyện tương ứng là $\mp\|\mathbf{w}\|/2 \approx \mp 3.2$. Hãy định lượng bức tranh này bằng cách tính độ lệch chuẩn của từng lớp dọc theo phương $\mathbf{w}$ và đếm số mẫu rơi sang phía sai.

<!--en:f7018da8-->
Dọc theo phương $\mathbf{w}$, áo phông có độ lệch chuẩn khoảng $2.4$ và quần dài khoảng $1.7$, với $101$ áo phông và $68$ quần dài bị phân loại nhầm. Vì tâm mỗi lớp nằm cách ranh giới chưa đầy hai lần độ lệch chuẩn, tỷ lệ lỗi vài phần trăm là điều hoàn toàn dễ hiểu. Hãy lưu ý hạn chế cố hữu của quy tắc trung điểm: nó chỉ nhìn vào hai trung bình lớp mà không có cách nào tính đến kích thước hay hình dạng trải rộng của từng đám mây. Điều gì xảy ra khi ta áp dụng nó cho những cặp lớp khó hơn có ngoại hình giống nhau hơn nhiều, chẳng hạn áo phông so với áo sơ mi hoặc áo len chui đầu so với áo khoác?

<!--en:12d45569-->
Độ chính xác sụt giảm mạnh: cặp áo phông và áo sơ mi tụt xuống khoảng $79\%$, còn cặp áo len chui đầu và áo khoác tụt xuống khoảng $72\%$. Các cột số liệu còn lại giải thích rõ nguyên nhân. Mỗi tâm huấn luyện nằm cách ranh giới một khoảng $\|\mathbf{w}\|/2$, và đại lượng chi phối mức chồng lấp chính là khoảng cách ấy đo theo đơn vị độ lệch chuẩn của từng lớp dọc theo $\mathbf{w}$. Với áo phông và quần dài, khoảng cách này đạt từ $1.4$ đến $1.9$ độ lệch chuẩn. Với hai cặp khó hơn, nó co lại chỉ còn từ $0.6$ đến $1.0$ độ lệch chuẩn, khiến mặt ranh giới đặt tại trung điểm cắt xuyên thẳng qua phần thân dày đặc của cả hai lớp. Cách chữa trị là nghiêng pháp tuyến $\mathbf{w}$ tránh khỏi những hướng mà hai lớp biến thiên rộng, chính là ý tưởng đằng sau biệt thức tuyến tính Fisher (:exref:`ex_mdl-geometry-linear-algebraic-ops-fisher-direction`). Hồi quy softmax tiến thêm một bước bằng cách học đồng thời cả góc nghiêng lẫn độ lệch trực tiếp từ dữ liệu, trong khi mạng sâu biến đổi chính các đầu vào sang một không gian biểu diễn nơi các lớp trở nên gần như tách biệt tuyến tính chỉ bởi một siêu phẳng.

<!--en:9e773092-->
### Tầng mạng dưới góc nhìn chồng siêu phẳng

<!--en:dba2c88b-->
Một tầng mạng nơ-ron tuyến tính thực hiện song song nhiều phép kiểm tra siêu phẳng cùng lúc. Phần tử thứ $i$ của tích ma trận–vector $\mathbf{A}\mathbf{x}$ là tích vô hướng giữa hàng thứ $i$ của $\mathbf{A}$ với $\mathbf{x}$, tức điểm số $\mathbf{a}_i\cdot\mathbf{x}$ chiếu theo pháp tuyến $\mathbf{a}_i$, và việc cộng thêm vector hệ số điều chỉnh biến từng tọa độ thành một điểm số siêu phẳng hoàn chỉnh. Chẳng hạn, tầng softmax mười lớp ở :numref:`sec_softmax` trên Fashion-MNIST lưu mười vector pháp tuyến $\mathbf{w}_1, \ldots, \mathbf{w}_{10}$ cùng mười độ lệch. Vì mô hình dự đoán lớp có điểm số cao nhất, ranh giới quyết định ngăn cách lớp $i$ với lớp $j$ chính là siêu phẳng $(\mathbf{w}_i - \mathbf{w}_j)\cdot\mathbf{x} + (b_i - b_j) = 0$ nơi hai điểm số bằng nhau.

<!--en:f52205a0-->
Để thấy thật cụ thể, hãy lấy ma trận xuyên suốt chương này $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ và đầu vào $\mathbf{x} = (2, -1)$. Hàng thứ nhất cho $1\cdot 2 + 2\cdot(-1) = 0$, nghĩa là $\mathbf{x}$ nằm ngay trên siêu phẳng qua gốc tọa độ có pháp tuyến $(1, 2)$. Hàng thứ hai cho $-2 - 3 = -5$, đặt $\mathbf{x}$ về phía âm của siêu phẳng có pháp tuyến $(-1, 3)$ tại khoảng cách có dấu $-5/\sqrt{10} \approx -1.58$. Xếp chồng hai kết quả lại cho $\mathbf{A}\mathbf{x} = (0, -5)$.

<!--en:18123cee-->
Đọc tích $\mathbf{A}\mathbf{x}$ theo từng hàng cho thấy một tầng tuyến tính là chồng các phép kiểm tra siêu phẳng, song vẫn để ngỏ hai câu hỏi cốt lõi: những đầu vào nào bị phép biến đổi ép sập về không, và khi nào tác động của nó khả nghịch? Đọc chính tích ấy theo từng cột sẽ giải đáp trọn vẹn cả hai câu hỏi trong :numref:`sec_mdl-linear-maps`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:95f216a3-->
Tích vô hướng mở rộng độ dài, góc và phép chiếu từ mặt phẳng lên không gian số chiều bất kỳ bằng đúng cùng những công thức ấy. Chiếu lên một đường thẳng hay một không gian con tạo ra điểm gần nhất duy nhất, đặc trưng bởi phần dư trực giao với không gian đích; chỉ từ một sự kiện hình học này đã suy ra bất đẳng thức Cauchy–Schwarz (giúp góc ở số chiều cao xác định chặt chẽ) và hệ phương trình chuẩn của bình phương tối thiểu. Quá trình Gram–Schmidt biến mọi hệ sinh thành cơ sở trực chuẩn, cung cấp nhân tử $\mathbf{Q}$ của phân rã QR. Dù các hướng ngẫu nhiên trong $\mathbb{R}^d$ gần như trực giao với giá trị cosin điển hình cỡ $1/\sqrt{d}$, các bộ dữ liệu ảnh thực tế lại khác xa trạng thái đẳng hướng, nên một giá trị cosin quan sát được chỉ mang ý nghĩa khi so với những cặp không liên quan rút từ cùng phân phối. Cuối cùng, bộ phân loại trung bình gần nhất xác định một siêu phẳng trung trực duy nhất chia đôi đoạn nối hai tâm lớp: nó đạt độ chính xác khoảng $92\%$ giữa áo phông và quần dài, nhưng giảm xuống mức $72\%$–$79\%$ trên những cặp trang phục trông giống nhau, nơi độ trải của từng lớp dọc theo pháp tuyến ranh giới đóng vai trò quyết định.

<!--en:2294243a-->
## Bài tập

<!--en:2f3f25a5-->
1. [code] **Cosin giữa các vector ngẫu nhiên.**
    1. Hãy lấy mẫu $1{,}000$ cặp vector đơn vị ngẫu nhiên độc lập trong không gian $d = 10{,}000$ chiều bằng cách chuẩn hóa các vector Gauss chuẩn tắc, rồi tính cosin của từng cặp. Hãy so sánh độ lệch chuẩn thực nghiệm với dự đoán lý thuyết $1/\sqrt{d} = 0.01$ từ mệnh đề gần trực giao, đồng thời báo cáo giá trị $|\cos\theta|$ lớn nhất quan sát được.
    1. Một hệ thống truy hồi đối chiếu một truy vấn với $n$ khóa và trả về khóa có cosin lớn nhất. Hãy mô hình hóa truy vấn và các khóa bằng những vector đơn vị ngẫu nhiên độc lập trong không gian $d = 256$ chiều. Hãy tính giá trị lớn nhất trong $n$ cosin với $n = 10$, $10^3$ và $10^5$, rồi so sánh với $\sqrt{2\ln n / d}$, ước lượng bậc cao nhất cho cực đại của $n$ biến Gauss độc lập có phương sai $1/d$. Một khóa hoàn toàn không liên quan đạt tới mức cosin lớn bao nhiêu khi đứng đầu trong $10^5$ khóa? Ngưỡng để kết luận hai vector embedding thực sự có liên hệ nên tăng theo $n$ và $d$ như thế nào?
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-random-cosines`

<!--en:ea01aada-->
1. **Trung bình gần nhất và tính bất biến.** Quy tắc trung bình gần nhất gán $\mathbf{x}$ vào lớp $1$ khi $\mathbf{w}\cdot\mathbf{x} + b > 0$, trong đó $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ và $b = -\mathbf{w}\cdot\tfrac12(\bar{\mathbf{x}}_0 + \bar{\mathbf{x}}_1)$.
    1. Giả sử mọi ảnh huấn luyện và kiểm tra đều chịu cùng phép biến đổi $\mathbf{x} \mapsto c\mathbf{Q}\mathbf{x} + \mathbf{z}$, với $c > 0$, ma trận vuông $\mathbf{Q}$ thỏa mãn $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$ và vector cố định $\mathbf{z}$, sau đó ta tính lại trung bình hai lớp cùng $b$. Hãy chứng minh không có dự đoán nào thay đổi và liên hệ kết quả này với phép co giãn $\mathbf{w} \to c\mathbf{w}$, $b \to c^2 b$ đã bàn trong bài.
    1. Chuẩn hóa từng điểm ảnh riêng lẻ về phương sai đơn vị tương đương với thay $\mathbf{x}$ bằng $\mathbf{D}\mathbf{x}$ với ma trận đường chéo dương $\mathbf{D}$. Hãy dựng hai trung bình lớp cùng một điểm kiểm tra trong $\mathbb{R}^2$ sao cho lớp dự đoán bị đảo ngược dưới tác động của một ma trận $\mathbf{D}$ như thế.
    1. Với $q$ lớp theo quy tắc trung bình gần nhất, hãy chứng minh miền được gán cho lớp $i$ là giao của $q - 1$ nửa không gian $(\bar{\mathbf{x}}_i - \bar{\mathbf{x}}_j)\cdot\mathbf{x} + b_{ij} > 0$ ứng với mọi $j \neq i$, và tìm biểu thức $b_{ij}$. Hãy đối chiếu với các ranh giới từng cặp $(\mathbf{w}_i - \mathbf{w}_j)\cdot\mathbf{x} + (b_i - b_j) = 0$ của tầng softmax: cách chọn trọng số và hệ số điều chỉnh nào giúp tầng softmax tái hiện chính xác bộ phân loại trung bình gần nhất?
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-nearest-centroid`

<!--en:21bae1e5-->
1. **Toán tử chiếu trực giao và toán tử chiếu xiên.**
    1. Giả sử $\mathbf{P}$ thỏa mãn $\mathbf{P}^2 = \mathbf{P}$ và $\mathbf{P}^\top = \mathbf{P}$. Hãy chứng minh rằng với mọi $\mathbf{x}$, vector $\mathbf{P}\mathbf{x}$ nằm trong không gian cột của $\mathbf{P}$ và $\mathbf{x} - \mathbf{P}\mathbf{x}$ trực giao với không gian cột đó. Nhờ định lý Pythagoras, hãy suy ra $\mathbf{P}\mathbf{x}$ là điểm gần nhất trong không gian cột mà không cần viện dẫn cơ sở trực chuẩn.
    1. Ma trận $\mathbf{P}_{\mathrm{o}} = \left(\begin{smallmatrix}1&1\\0&0\end{smallmatrix}\right)$ thỏa mãn $\mathbf{P}_{\mathrm{o}}^2 = \mathbf{P}_{\mathrm{o}}$ nhưng không đối xứng. Với $\mathbf{x} = (1, 1)$, hãy tính $\mathbf{P}_{\mathrm{o}}\mathbf{x}$ và hình chiếu trực giao của $\mathbf{x}$ lên cùng không gian cột đó (trục tọa độ thứ nhất), kèm theo khoảng cách từ mỗi điểm chiếu tới $\mathbf{x}$. Toán tử $\mathbf{P}_{\mathrm{o}}$ chiếu các điểm dọc theo phương nào?
    1. Hãy chứng minh mọi ma trận $\mathbf{P}$ thỏa mãn $\mathbf{P}^2 = \mathbf{P}$ đều phân tích mỗi $\mathbf{x}$ thành $\mathbf{P}\mathbf{x} + (\mathbf{x} - \mathbf{P}\mathbf{x})$, trong đó số hạng đầu thuộc không gian cột của $\mathbf{P}$ còn số hạng sau thuộc không gian hạt nhân $\{\mathbf{z} : \mathbf{P}\mathbf{z} = \mathbf{0}\}$. Hãy chứng minh hai không gian con này trực giao với nhau khi và chỉ khi $\mathbf{P}^\top = \mathbf{P}$.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-projectors`

<!--en:eef7d563-->
1. [code] **Nghiêng mặt ranh giới.** ● Vector pháp tuyến hiệu hai trung bình $\boldsymbol{\Delta} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ bỏ qua cách các bức ảnh trong từng lớp trải rộng quanh tâm của chúng. Gọi $\mathbf{C}$ là trung bình cộng hai ma trận hiệp phương sai nội lớp trên tập huấn luyện. Biệt thức tuyến tính Fisher :cite:`Fisher.1936` chọn pháp tuyến $\mathbf{w}$ cực đại hóa tỷ số

   $$
   J(\mathbf{w}) = \frac{(\mathbf{w}\cdot\boldsymbol{\Delta})^2}{\mathbf{w}^\top\mathbf{C}\mathbf{w}},
   $$

   tức bình phương độ tách biệt giữa hai trung bình lớp sau khi chiếu đem chia cho phương sai nội lớp của các hình chiếu. Khi $\mathbf{C}$ xác định dương ($\mathbf{v}^\top\mathbf{C}\mathbf{v} > 0$ với mọi $\mathbf{v} \neq \mathbf{0}$), nghịch đảo $\mathbf{C}^{-1}$ tồn tại và phương cực đại hóa thỏa mãn $\mathbf{w} \propto \mathbf{C}^{-1}\boldsymbol{\Delta}$. (Bài tập này sử dụng ma trận nghịch đảo từ :numref:`subsec_mdl-inverses`, tính xác định dương từ :numref:`subsec_mdl-psd` và số điều kiện từ :numref:`subsec_mdl-condition-number`.)
    1. Hãy chứng minh $J(c\mathbf{w}) = J(\mathbf{w})$ với mọi $c \neq 0$. Khi $\mathbf{C} = s^2\mathbf{I}$, hãy áp dụng bất đẳng thức Cauchy–Schwarz để chứng minh $\boldsymbol{\Delta}$ cực đại hóa $J$.
    1. Dùng hai mảng `X0` và `X1` chứa ảnh áo phông và quần dài trong bài, hãy tính $\mathbf{C}$ và đặt $\bar s^2 = \operatorname{tr}(\mathbf{C})/784$ làm phương sai điểm ảnh trung bình. Trên dữ liệu ảnh này, $\mathbf{C}$ có số điều kiện khoảng $10^9$ vì một số điểm ảnh sát viền hầu như không đổi. Với $\gamma \in \{10^{-4}, 10^{-2}, 1, 10^{2}, 10^{4}\}$, hãy lập pháp tuyến có điều chuẩn $\mathbf{w}_\gamma = (\mathbf{C} + \gamma\bar s^2\mathbf{I})^{-1}\boldsymbol{\Delta}$, đặt mặt ranh giới đi qua trung điểm hai tâm lớp rồi tính độ chính xác trên cả tập huấn luyện lẫn tập kiểm tra. Tiếp theo, hãy tách riêng $1{,}000$ ảnh huấn luyện mỗi lớp làm tập kiểm định, tính lại $\mathbf{C}$ cùng hai trung bình lớp trên phần còn lại, chọn $\gamma$ theo độ chính xác kiểm định trên phần tách riêng rồi vẽ lại biểu đồ tần suất khoảng cách có dấu ứng với $\mathbf{w}_\gamma$ đó.
    1. Vì sao $\mathbf{w}_\gamma$ quay về cùng phương với $\boldsymbol{\Delta}$ khi $\gamma \to \infty$? Vì sao nên nhân hệ số điều chuẩn với $\bar s^2$ thay vì chỉ cộng một bội cố định của $\mathbf{I}$?
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-fisher-direction`

<!--en:a770551a-->
1. [code] **Quá trình Gram–Schmidt trong số học dấu phẩy động.** ● Quá trình Gram–Schmidt có thể thực thi theo hai trình tự tương đương nhau về mặt đại số. Gram–Schmidt cổ điển (CGS) tính $\mathbf{q}_j$ bằng cách chuẩn hóa $\mathbf{a}_j - \sum_{i<j}(\mathbf{q}_i\cdot\mathbf{a}_j)\,\mathbf{q}_i$, giống như trong ví dụ hai vector của chúng ta. Gram–Schmidt cải biên (MGS) khởi tạo $\mathbf{v} = \mathbf{a}_j$, cập nhật tuần tự $\mathbf{v} \leftarrow \mathbf{v} - (\mathbf{q}_i\cdot\mathbf{v})\,\mathbf{q}_i$ cho $i = 1, \ldots, j-1$, rồi mới chuẩn hóa $\mathbf{v}$.
    1. Hãy chứng minh CGS và MGS sinh ra các vector giống hệt nhau trong số học chính xác.
    1. Hãy lập trình cả hai thuật toán và chạy chúng trên các ma trận Hilbert $\mathbf{H}_n$ có phần tử $1/(i + j - 1)$ với $n = 4, 6, 8, 10, 12$, vốn có các cột gần phụ thuộc tuyến tính. Hãy vẽ đồ thị chuẩn Frobenius $\|\mathbf{Q}^\top\mathbf{Q} - \mathbf{I}\|_F$ theo $n$ cho CGS, MGS và `np.linalg.qr`. Với từng phương pháp, bắt đầu từ giá trị $n$ nào thì $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ không còn hành xử như toán tử chiếu nữa khi đo bằng $\|\mathbf{P}^2 - \mathbf{P}\|_F$?
    1. Hãy áp dụng bước trừ CGS hai lần liên tiếp trên mỗi cột, trong đó lượt thứ hai chạy trên vector phần dư còn lại sau lượt thứ nhất. Các cột thu được tiến sát tính trực chuẩn đến mức nào khi so với một lượt CGS đơn lẻ và so với MGS? Hãy giải thích mức cải thiện bằng cách so sánh độ lớn của các thành phần dọc theo $\mathbf{q}_1, \ldots, \mathbf{q}_{j-1}$ đi vào lượt thứ nhất với những thành phần đi vào lượt thứ hai.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-gram-schmidt`

<!--en:582ab067-->
1. [extended] **Nhồi các hướng gần trực giao.** ●● Mặc dù $\mathbb{R}^d$ chỉ chứa được tối đa $d$ hướng đôi một trực giao hoàn toàn, nó lại chứa được nhiều hơn thế gấp bội các hướng có cosin từng cặp vẫn rất nhỏ. :citet:`Elhage.Hume.Olsson.ea.2022` sử dụng hình học này để giải thích cách một tầng có độ rộng $d$ biểu diễn được nhiều hơn $d$ đặc trưng ở trạng thái *chồng chập* dưới dạng những hướng gần trực giao. Các đặc trưng ở đây có tính *thưa*: mỗi đặc trưng chỉ kích hoạt trên một tỷ lệ nhỏ đầu vào, nên tại mỗi thời điểm chỉ cần đọc ra vài đặc trưng cùng lúc. Gọi $\mathbf{u}_1, \ldots, \mathbf{u}_n$ là các vector đơn vị trong $\mathbb{R}^d$, xếp thành các hàng của ma trận $\mathbf{U} \in \mathbb{R}^{n \times d}$, và đặt $\mu = \max_{i \neq j}|\mathbf{u}_i\cdot\mathbf{u}_j|$ là mức giao thoa từng cặp xấu nhất.
    1. Hãy khai triển $\sum_{i,j}(\mathbf{u}_i\cdot\mathbf{u}_j)^2$ theo tọa độ và chứng minh tổng đó bằng $\sum_{k,l}\bigl(\sum_i u_{ik}u_{il}\bigr)^2$, tức tổng bình phương các phần tử của ma trận $\mathbf{U}^\top\mathbf{U}$ kích thước $d \times d$. Hãy chặn dưới tổng này nhờ $d$ phần tử trên đường chéo kết hợp với bất đẳng thức Cauchy–Schwarz dạng $\sum_{k=1}^d a_k^2 \ge \bigl(\sum_k a_k\bigr)^2/d$, lưu ý rằng $\sum_k (\mathbf{U}^\top\mathbf{U})_{kk} = n$. Tiếp đó hãy chặn trên tổng ban đầu bởi $n + n(n-1)\mu^2$ để suy ra *cận Welch* :cite:`Welch.1974`:

       $$
       \mu^2 \ge \frac{n - d}{d\,(n - 1)}.
       $$

       Hãy tính giá trị cận này tại $d = 32$ ứng với $n = 64$ và $n = 512$.
    1. Áp dụng cận hợp trên mọi cặp cho thấy các hướng ngẫu nhiên độc lập giữ được $\mu \le \varepsilon$ với $n$ có bậc cỡ $e^{d\varepsilon^2/4}$ (:numref:`sec_mdl-concentration-generalization`). Với $d = 32$ và $n \in \{64, 128, 256, 512\}$, hãy tính $\mu$ trên các vector đơn vị ngẫu nhiên rồi so sánh với cận Welch.
    1. Hãy giảm $\mu$ trực tiếp bằng tối ưu hóa: cực tiểu hóa $\sum_{i \neq j}(\mathbf{u}_i\cdot\mathbf{u}_j)^{p}$ với số mũ chẵn chẳng hạn $p = 10$ bằng các bước cập nhật gradient trên $\mathbf{U}$, chuẩn hóa lại từng hàng sau mỗi bước. Với $d \in \{16, 32, 48, 64\}$ và $n \in \{d, 2d, 4d, 8d, 16d\}$, hãy vẽ đồ thị $\mu$ theo $n$ cho các vector ngẫu nhiên, các vector đã tối ưu hóa và cận Welch.
    1. Dựa vào các đường cong đó, hãy ước lượng với từng giá trị $d$ số lượng $n$ lớn nhất mà các hướng đã tối ưu hóa vẫn giữ được $\mu \le 0.2$. Sức chứa này tăng theo $d$ như thế nào khi so với tốc độ $e^{d\varepsilon^2/4}$ của các hướng ngẫu nhiên? Kết luận của bạn sẽ thay đổi ra sao nếu một số đặc trưng quan trọng hơn những đặc trưng khác, hoặc nếu nhiều đặc trưng cùng kích hoạt đồng thời?
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-packing-directions`

<!--en:95b92a21-->
[Thảo luận](https://d2l.discourse.group/t/410)

<!--en:c42dea04-->
[Thảo luận](https://d2l.discourse.group/t/1084)

<!--en:b4721c01-->
[Thảo luận](https://d2l.discourse.group/t/1085)

<!--en:b4721c01-2-->
[Thảo luận](https://d2l.discourse.group/t/1085)

<!--en:15467fc6-->
Vector, góc và phép chiếu<br>**tích vô hướng · bóng chiếu trực giao · Cauchy–Schwarz · không gian con và QR · cosin ở số chiều cao · siêu phẳng**

<!--en:a9c1ec6a-->
::: {.slide title="Chỉ một tích vô hướng phân loại đúng 92% ảnh kiểm tra"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:47056570-->
- **Ba phép toán hình học trong học máy:** Mô hình *so sánh* các biểu diễn (độ tương đồng), *khớp* mục tiêu (chiếu bình phương tối thiểu) và *phân tách* các lớp (ranh giới siêu phẳng).

<!--en:fa0bc20e-->
- **Phép thử cụ thể trong $\mathbb{R}^{784}$:** Mỗi bức ảnh Fashion-MNIST kích thước $28 \times 28$ là một điểm trong không gian $784$ chiều nơi không thể vẽ hình minh họa trực tiếp.

<!--en:415ac22a-->
- **Bộ phân loại đơn giản nhất:** Lấy trung bình mọi ảnh áo phông huấn luyện và mọi ảnh quần dài huấn luyện, rồi gán mỗi ảnh kiểm tra về lớp có trung bình gần hơn, một quy tắc rút gọn về đúng một tích vô hướng và đạt **độ chính xác kiểm tra $92\%$**.

<!--en:cd796efe-->
::: {.slide title="Vector dưới góc nhìn điểm và độ dời"}

<!--en:bbf06bea-->
[Hình học vector]{.kicker}

<!--en:4b544592-->
- **Góc nhìn điểm:** Vector $\mathbf{v} = (3, 2)$ định danh một vị trí tọa độ cố định so với gốc $\mathbf{0}$, biến tập dữ liệu gồm $n$ mẫu thành đám mây $n$ điểm trong $\mathbb{R}^d$.

<!--en:c0b51f40-->
- **Góc nhìn hướng:** Cùng vector ấy biểu diễn một độ dời ($3$ bước sang phải, $2$ bước lên trên) có thể bắt đầu từ bất cứ đâu; mọi mũi tên song song cùng độ dài đều biểu diễn cùng một vector.

<!--en:ec195854-->
- **Động cơ tích vô hướng:** Mọi đại lượng hình học trong $\mathbb{R}^d$ đều nảy sinh từ một phép toán đối xứng duy nhất ($|\mathbf{u}| = \sqrt{\mathbf{u}\cdot\mathbf{u}}$):
  $$\mathbf{u}^\top\mathbf{v} = \mathbf{u}\cdot\mathbf{v} = \sum_{i=1}^d u_i v_i$$

<!--en:6a5e329f-->
::: {.slide title="Phép cộng nối ngọn và độ dời tương đối"}

<!--en:bbf06bea-2-->
[Hình học vector]{.kicker}

<!--en:721efa3d-->
- **Phép cộng vector ($\mathbf{u} + \mathbf{v}$):** Theo góc nhìn độ dời, cộng hai vector nghĩa là đi dọc mũi tên $\mathbf{u}$ rồi từ ngọn của nó đi tiếp theo mũi tên $\mathbf{v}$.

<!--en:8ee882f2-->
- **Phép trừ vector ($\mathbf{u} - \mathbf{v}$):** Vì $\mathbf{u} = \mathbf{v} + (\mathbf{u} - \mathbf{v})$, hiệu $\mathbf{u} - \mathbf{v}$ chính là mũi tên độ dời đưa điểm $\mathbf{v}$ tới điểm $\mathbf{u}$.

<!--en:be628cf2-->
- **Khoảng cách Euclid:** Khoảng cách giữa hai điểm dữ liệu $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$ đơn giản là độ dài mũi tên hiệu giữa chúng, $\|\mathbf{u} - \mathbf{v}\| = \sqrt{(\mathbf{u} - \mathbf{v})\cdot(\mathbf{u} - \mathbf{v})}$.

<!--en:99d89c25-->
::: {.slide title="Phép chiếu lên đường thẳng: bội vô hướng gần nhất"}

<!--en:0b4c6a7e-->
[Phép chiếu trực giao]{.kicker}

<!--en:51eb74eb-->
- **Bài toán khớp một chiều:** Cho $\mathbf{v} = (1, 3)$ và phương $\mathbf{w} = (2, 1)$, bội vô hướng $t\mathbf{w}$ nào nằm gần $\mathbf{v}$ nhất?

<!--en:7481d346-->
- **Đường cong sai số bậc hai:** Khai triển sai số bình phương cho một parabol lồi theo biến $t$:
  $$q(t) = \|\mathbf{v} - t\mathbf{w}\|^2 = \|\mathbf{w}\|^2 t^2 - 2(\mathbf{v}\cdot\mathbf{w})t + \|\mathbf{v}\|^2$$

<!--en:eb149cb2-->
- **Điểm cực tiểu duy nhất ($q'(t^\star) = 0$):** Giải $2\|\mathbf{w}\|^2 t - 2(\mathbf{v}\cdot\mathbf{w}) = 0$ cho $t^\star = (\mathbf{v}\cdot\mathbf{w})/(\mathbf{w}\cdot\mathbf{w})$. Với cặp vector trên, $t^\star = 5/5 = 1$, cho bóng chiếu $(2, 1)$ và phần dư $\mathbf{r} = (-1, 2)$.

<!--en:aa1da602-->
::: {.slide title="Tính trực giao và định lý Pythagoras ở mọi số chiều"}

<!--en:0b4c6a7e-2-->
[Phép chiếu trực giao]{.kicker}

<!--en:32adf452-->
- **Công thức phép chiếu trực giao:** Bội của $\mathbf{w} \neq \mathbf{0}$ gần $\mathbf{v}$ nhất là $\operatorname{proj}_{\mathbf{w}}\mathbf{v} = \frac{\mathbf{v}\cdot\mathbf{w}}{\mathbf{w}\cdot\mathbf{w}}\mathbf{w}$, để lại phần dư $\mathbf{r} = \mathbf{v} - \operatorname{proj}_{\mathbf{w}}\mathbf{v} \perp \mathbf{w}$.

<!--en:75c44c55-->
- **Định lý Pythagoras ($\mathbf{a}\cdot\mathbf{b} = 0$):** Các số hạng chéo triệt tiêu, nên $\|\mathbf{v}\|^2 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2$ ($10 = 5 + 5$).

<!--en:dd179828-->
- **Độ dài bóng chiếu có dấu:** Nhân $t^\star$ với $\|\mathbf{w}\|$ cho $(\mathbf{v}\cdot\mathbf{w})/\|\mathbf{w}\|$.

<!--en:e74383dd-->
::: {.slide title="Bất đẳng thức Cauchy–Schwarz nhìn từ tam giác vuông"}

<!--en:3dda3eba-->
[Góc ở số chiều cao]{.kicker}

<!--en:735768a9-->
- **Bất đẳng thức Cauchy–Schwarz:** Với mọi $\mathbf{v}, \mathbf{w} \in \mathbb{R}^d$, ta có $|\mathbf{v}\cdot\mathbf{w}| \le \|\mathbf{v}\|\,\|\mathbf{w}\|$, dấu bằng xảy ra khi và chỉ khi $\mathbf{v}$ và $\mathbf{w}$ cùng phương.

<!--en:c9875454-->
- **Chứng minh gọn trong một dòng:** Bỏ $\|\mathbf{r}\|^2 \ge 0$ trong đẳng thức Pythagoras cho $\|\mathbf{v}\|^2 \ge \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 = (\mathbf{v}\cdot\mathbf{w})^2/\|\mathbf{w}\|^2$.

<!--en:56b84b5e-->
- **Bất đẳng thức tam giác:** Đánh giá $2\mathbf{v}\cdot\mathbf{w} \le 2\|\mathbf{v}\|\|\mathbf{w}\|$ chứng minh được $\|\mathbf{v} + \mathbf{w}\| \le \|\mathbf{v}\| + \|\mathbf{w}\|$.

<!--en:0ad26fec-->
::: {.slide title="Định nghĩa góc và phòng ngừa sai số làm tròn"}

<!--en:3dda3eba-2-->
[Góc ở số chiều cao]{.kicker}

<!--en:b9cf4381-->
- **Góc trong không gian nhiều chiều:** Bất đẳng thức Cauchy–Schwarz giữ tỷ số cosin nằm trong $[-1, 1]$, cho phép định nghĩa $\theta = \arccos\!\left(\frac{\mathbf{v}\cdot\mathbf{w}}{\|\mathbf{v}\|\|\mathbf{w}\|}\right) \in [0, \pi]$.

<!--en:468639e4-->
- **Chốt bảo vệ dấu phẩy động:** Hai vector cùng phương có thể bị làm tròn thành $1 + 2.2\times 10^{-16}$; hãy luôn bọc tỷ số trong `np.clip(cos, -1, 1)`.

<!--en:964e9d13-->
::: {.slide title="Bao tuyến tính, độc lập tuyến tính, cơ sở và số chiều"}

<!--en:7ad73785-->
[Không gian con]{.kicker}

<!--en:9fdf5347-->
- **Bao tuyến tính và không gian con:** Tập hợp mọi tổ hợp tuyến tính $\operatorname{span}(\mathbf{v}_1, \ldots, \mathbf{v}_k) = \{\sum_{i=1}^k a_i \mathbf{v}_i\}$ đóng kín dưới phép cộng và phép nhân vô hướng, tạo thành một *không gian con* đi qua gốc $\mathbf{0}$.

<!--en:0d82d0cf-->
- **Độc lập tuyến tính:** Các vector $\mathbf{v}_1, \ldots, \mathbf{v}_k$ độc lập tuyến tính khi không có vector nào dư thừa: tổ hợp duy nhất cho $\sum_i a_i \mathbf{v}_i = \mathbf{0}$ là $a_1 = \cdots = a_k = 0$.

<!--en:72814f4c-->
- **Cơ sở và tọa độ duy nhất:** Cơ sở của không gian con $S$ là một hệ sinh độc lập tuyến tính; số lượng vector của nó là *số chiều* $\dim S$, và mọi $\mathbf{x} \in S$ đều có bộ tọa độ duy nhất $(a_1, \ldots, a_k)$.

<!--en:6a09de9d-->
::: {.slide title="Khớp đường thẳng chính là chiếu lên một mặt phẳng"}

<!--en:9d5ad7d6-->
[Bình phương tối thiểu]{.kicker}

<!--en:acc27e82-->
- **Không gian con ứng viên trong $\mathbb{R}^3$:** Khớp $C + Dt$ vào $\mathbf{y} = (6, 0, 0)$ tại các mốc $\mathbf{t} = (0, 1, 2)$ đi tìm vector $C\mathbf{1} + D\mathbf{t}$ gần nhất trong mặt phẳng 2 chiều $S = \operatorname{span}(\mathbf{1}, \mathbf{t})$.

<!--en:a3266051-->
- **Hệ phương trình trực giao:** Phần dư $\mathbf{r} = \mathbf{y} - C\mathbf{1} - D\mathbf{t}$ phải vuông góc với toàn bộ mặt phẳng $S$, tức vuông góc với cả hai vector cơ sở ($\mathbf{1}\cdot\mathbf{r} = 6 - 3C - 3D = 0$ và $\mathbf{t}\cdot\mathbf{r} = -3C - 5D = 0$):
  $$3C + 3D = 6 \implies C = 5, \; D = -3$$

<!--en:331334c2-->
- **Nghiệm và phân tách sai số:** Đường thẳng tốt nhất $5 - 3t$ cho vector dự đoán $(5, 2, -1)$ và phần dư $\mathbf{r} = (1, -2, 1)$ thỏa mãn $\|\mathbf{y}\|^2 = 36 = 30 + 6$.

<!--en:a60abbaa-->
::: {.slide title="Ma trận chiếu lên không gian con P = QQᵀ"}

<!--en:9d5ad7d6-2-->
[Bình phương tối thiểu]{.kicker}

<!--en:37ced6b3-->
- **Ma trận cơ sở trực chuẩn $\mathbf{Q} \in \mathbb{R}^{n \times k}$:** Các cột $\mathbf{q}_1, \ldots, \mathbf{q}_k$ sinh ra $S$ và thỏa mãn $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_k$.

<!--en:642e838f-->
- **Điểm gần nhất duy nhất:** $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ chiếu lên $S$ với $\mathbf{x} - \mathbf{P}\mathbf{x} \perp S$, cực tiểu hóa $\|\mathbf{x} - \mathbf{s}\|^2 = \|\mathbf{x} - \mathbf{P}\mathbf{x}\|^2 + \|\mathbf{P}\mathbf{x} - \mathbf{s}\|^2$.

<!--en:cac1d6b3-->
- **Đại số toán tử chiếu:** Lũy đẳng ($\mathbf{P}^2 = \mathbf{P}$) và đối xứng ($\mathbf{P}^\top = \mathbf{P}$).

<!--en:e0ac8e4d-->
::: {.slide title="Hệ phương trình chuẩn so với phép chiếu trực chuẩn"}

<!--en:9d5ad7d6-3-->
[Bình phương tối thiểu]{.kicker}

<!--en:7568ce8f-->
- **Hệ phương trình chuẩn:** $\mathbf{A}^\top(\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}) = \mathbf{0} \implies \mathbf{A}^\top\mathbf{A}\hat{\mathbf{x}} = \mathbf{A}^\top\mathbf{y}$.

<!--en:8bc4ca03-->
- **Vì sao bộ giải số ưu tiên QR:** Nhân lập $\mathbf{A}^\top\mathbf{A}$ làm bình phương số điều kiện $\kappa(\mathbf{A})$, trong khi $\mathbf{A} = \mathbf{Q}\mathbf{R}$ bảo toàn tính chất điều kiện.

<!--en:ff4ca9b1-->
::: {.slide title="Quá trình Gram–Schmidt và phân rã QR"}

<!--en:3c63ed48-->
[Trực chuẩn hóa]{.kicker}

<!--en:7a6282f0-->
- **Chiếu tuần tự:** Trừ đi các hình chiếu lên $\mathbf{q}_1, \ldots, \mathbf{q}_{j-1}$ rồi chuẩn hóa: $\mathbf{v}_j = \mathbf{a}_j - \sum_{i<j}(\mathbf{q}_i\cdot\mathbf{a}_j)\mathbf{q}_i$, $\mathbf{q}_j = \mathbf{v}_j/\|\mathbf{v}_j\|$.

<!--en:daa4d4fb-->
- **Ví dụ minh họa kích thước $2 \times 2$:** $\mathbf{a}_1 = (3, 4) \implies \mathbf{q}_1 = (0.6, 0.8)$; $\mathbf{a}_2 = (1, 0) \implies \mathbf{v}_2 = (0.64, -0.48) \implies \mathbf{q}_2 = (0.8, -0.6)$.

<!--en:6da00f6f-->
- **Dạng tam giác trên $\mathbf{A} = \mathbf{Q}\mathbf{R}$:** Đọc ngược các bước trừ cho $r_{ij} = \mathbf{q}_i\cdot\mathbf{a}_j$ ($i \le j$).

<!--en:286e457d-->
::: {.slide title="Gram–Schmidt tính tay so với QR phản xạ Householder"}

<!--en:3c63ed48-2-->
[Trực chuẩn hóa]{.kicker}

<!--en:7b10f373-->
Đối chiếu phép trực giao hóa Gram–Schmidt hai bước với `np.linalg.qr` xác nhận cả hai xây dựng cùng một cơ sở trực chuẩn sai khác phép đổi dấu cột:

<!--en:b997392c-->
**Phép phản xạ trong số học dấu phẩy động:** Các thư viện số tính $\mathbf{A} = \mathbf{Q}\mathbf{R}$ bằng các phép đối xứng gương Householder thay vì phép trừ Gram–Schmidt cổ điển, giúp bảo toàn tính trực giao tới độ chính xác máy ngay cả khi các cột gần cùng phương.

<!--en:dad93edf-->
::: {.slide title="Độ tương đồng cosin trong không gian nhiều chiều"}

<!--en:2c8c006e-->
[Hình học nhiều chiều]{.kicker}

<!--en:fcad341a-->
- **Thước đo hướng bất biến tỷ lệ:** Độ tương đồng cosin $\cos\theta = (\mathbf{v}\cdot\mathbf{w})/(\|\mathbf{v}\|\|\mathbf{w}\|) \in [-1, 1]$ đo mức căn chỉnh phương hướng thuần túy.

<!--en:58e0fc94-->
- **Bất biến theo độ sáng:** Giảm độ sáng bức ảnh xuống còn $10\%$ làm đổi khoảng cách Euclid nhưng giữ nguyên $\cos\theta = 1$.

<!--en:bbc6f58c-->
- **Truy hồi so với cơ chế chú ý:** Học tương phản (SimCLR, CLIP) chuẩn hóa độ dài vector, còn cơ chế chú ý dùng $\mathbf{q}\cdot\mathbf{k}/\sqrt{d}$.

<!--en:f448c7b3-->
::: {.slide title="Hướng ngẫu nhiên trong ℝᵈ gần như trực giao"}

<!--en:b61e1bca-->
[Tập trung độ đo]{.kicker}

<!--en:4ad33aaa-->
- **Chuẩn cơ sở đẳng hướng:** Cố định vector đơn vị $\mathbf{u} \in \mathbb{R}^d$ và rút đều $\mathbf{v}$ trên mặt cầu đơn vị. Nhờ tính bất biến quay, chọn $\mathbf{u} = \mathbf{e}_1$ để có $\cos\theta = v_1$.

<!--en:6c0b2989-->
- **Kỳ vọng và phương sai:** Tính đối xứng dấu cho $\mathbb{E}[\cos\theta] = \mathbb{E}[v_1] = 0$, và tính đối xứng giữa các tọa độ trong $\sum_{i=1}^d v_i^2 = 1$ buộc $d\,\mathbb{E}[v_1^2] = 1$:
  $$\operatorname{Var}(\cos\theta) = \mathbb{E}[v_1^2] = \frac{1}{d}$$

<!--en:f6f01709-->
- **Đỉnh nhọn tập trung:** Các giá trị cosin ngẫu nhiên điển hình có cỡ $1/\sqrt{d}$ ($\approx 0.036$ trong $\mathbb{R}^{784}$), co cụm thành đỉnh nhọn hẹp quanh $0$ ($90^\circ$).

<!--en:da8845d5-->
::: {.slide title="Mô phỏng cosin ngẫu nhiên so với cosin trên ảnh thực"}

<!--en:b61e1bca-2-->
[Tập trung độ đo]{.kicker}

<!--en:9e0232b9-->
Chuẩn hóa các vector Gauss chuẩn tắc xác nhận độ trải $1/\sqrt{784} \approx 0.036$, trong khi các ảnh kiểm tra Fashion-MNIST thực tế hành xử rất khác:

<!--en:0b9f0e27-->
::: {.slide title="Mô phỏng cosin ngẫu nhiên so với cosin trên ảnh thực (tiếp)"}

<!--en:b61e1bca-3-->
[Tập trung độ đo]{.kicker}

<!--en:afc91a62-->
::: {.slide title="Vì sao dữ liệu thực lệch khỏi chuẩn cơ sở đẳng hướng"}

<!--en:dd90cc28-->
[Hình học dữ liệu]{.kicker}

<!--en:e90f7b36-->
- **Độ dịch do góc phần tư dương ($\approx 0.60 \pm 0.18$):** Điểm ảnh thô thuộc $[0, 1]^{784}$ nằm trọn trong góc phần tư không âm nơi tích vô hướng không bao giờ âm.

<!--en:ec842e69-->
- **Số chiều hiệu dụng thấp sau quy tâm ($\approx 0.00 \pm 0.34$):** Trừ ảnh trung bình đưa tâm phân bố cosin về $0$, nhưng độ trải $0.34$ tương ứng với số chiều hiệu dụng $d_{\text{eff}} = 1/0.34^2 \approx 8.6$.

<!--en:d4d1d8aa-->
- **Quy tắc đối chuẩn truy hồi:** Hãy luôn đối chiếu giá trị cosin với các cặp ngẫu nhiên rút từ *cùng* phân phối dữ liệu đó.

<!--en:7afc305b-->
::: {.slide title="Vì sao cơ chế chú ý tích vô hướng chia cho √d"}

<!--en:ab6d2e14-->
[Hình học Transformer]{.kicker}

<!--en:eab1533c-->
- **Phương sai tăng theo số chiều ($\operatorname{Var}(\mathbf{q}\cdot\mathbf{k}) = d$):** Với các tọa độ độc lập phương sai đơn vị, $d$ tích không tương quan $q_i k_i$ cộng dồn tạo ra độ lệch chuẩn $\sqrt{d}$.

<!--en:1120da0b-->
- **Ngăn ngừa bão hòa softmax:** Ở $d = 64$, điểm thô có $\sigma = 8$, đẩy chênh lệch $1\sigma$ thành $(0.9997, 0.0003)$; chia cho $\sqrt{d} = 8$ khôi phục tỷ lệ $(0.73, 0.27)$.

<!--en:6e319573-->
- **Ngưỡng truy hồi qua $n$ khóa:** Cosin nền lớn nhất trong $n$ khóa ngẫu nhiên tăng theo $\sqrt{2\ln n / d}$.

<!--en:eb0e7757-->
::: {.slide title="Siêu phẳng và khoảng cách có dấu tới ranh giới"}

<!--en:a376ac07-->
[Ranh giới quyết định tuyến tính]{.kicker}

<!--en:2e7febb2-->
- **Phương trình siêu phẳng:** Trong $\mathbb{R}^d$, tập $\{\mathbf{x} : \mathbf{w}\cdot\mathbf{x} + b = 0\}$ với pháp tuyến $\mathbf{w} \neq \mathbf{0}$ và độ lệch $b$ là tấm phẳng $(d-1)$ chiều chia không gian thành hai nửa không gian ($\gtrless 0$).

<!--en:c2267dda-->
- **Công thức khoảng cách có dấu:** Chọn điểm $\mathbf{x}_0$ bất kỳ trên siêu phẳng ($\mathbf{w}\cdot\mathbf{x}_0 = -b$) rồi chiếu $\mathbf{x} - \mathbf{x}_0$ lên $\mathbf{w}$ cho ta:
  $$\text{dist}(\mathbf{x}) = \frac{\mathbf{w}\cdot(\mathbf{x} - \mathbf{x}_0)}{\|\mathbf{w}\|} = \frac{\mathbf{w}\cdot\mathbf{x} + b}{\|\mathbf{w}\|}$$

<!--en:09a59ef3-->
- **Lề hình học:** Với nhãn $y \in \{-1, +1\}$, lề $y(\mathbf{w}\cdot\mathbf{x} + b)/\|\mathbf{w}\|$ dương khi phân loại đúng và bất biến tỷ lệ dưới phép co giãn $(\mathbf{w}, b) \mapsto (c\mathbf{w}, cb)$.

<!--en:82739b85-->
::: {.slide title="Phân loại trung bình gần nhất chỉ là một siêu phẳng"}

<!--en:61e48d66-->
[Bộ phân loại tuyến tính]{.kicker}

<!--en:8dbf045f-->
- **Triệt tiêu số hạng bậc hai:** Trong bất đẳng thức $\|\mathbf{x} - \bar{\mathbf{x}}_1\|^2 < \|\mathbf{x} - \bar{\mathbf{x}}_0\|^2$, đại lượng $\|\mathbf{x}\|^2$ tự triệt tiêu ở cả hai vế.

<!--en:5eb1a43a-->
- **Siêu phẳng trung trực:** Pháp tuyến $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ cùng độ lệch qua trung điểm $b = -\mathbf{w}\cdot\tfrac{1}{2}(\bar{\mathbf{x}}_0 + \bar{\mathbf{x}}_1)$ đạt độ chính xác $92\%$ trên bài toán áo phông và quần dài.

<!--en:5470f574-->
::: {.slide title="Biểu đồ tần suất khoảng cách có dấu và vùng chồng lấp hai lớp"}

<!--en:445e312d-->
[Phân tích lỗi]{.kicker}

<!--en:c26972f0-->
- **Chiếu 1 chiều dọc theo $\mathbf{w}$:** Chiếu toàn bộ $2{,}000$ ảnh kiểm tra lên pháp tuyến $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ nén mỗi bức ảnh $784$ điểm ảnh thành khoảng cách có dấu $(\mathbf{w}\cdot\mathbf{x} + b)/\|\mathbf{w}\|$ tính tới mặt ranh giới.

<!--en:981006e8-->
- **Trung bình lớp tại $\mp\|\mathbf{w}\|/2 \approx \mp 3.2$ (đỉnh gần $\mp 4$):** Áo phông tạo gò rộng ($\sigma \approx 2.4$) bên phía âm còn quần dài tạo đỉnh nhọn hơn ($\sigma \approx 1.7$) bên phía dương.

<!--en:5ac9a725-->
- **Chồng lấp phần đuôi ($169$ lỗi):** Vì mặt ranh giới nằm cách tâm mỗi lớp từ $1.4\sigma$ đến $1.9\sigma$, hai đuôi phân bố vắt qua điểm không ($101$ áo phông và $68$ quần dài bị phân loại nhầm).

<!--en:2e2673f0-->
::: {.slide title="Vì sao trung bình gần nhất suy giảm trên các cặp phương sai lớn"}

<!--en:fecb6f23-->
[Hạn chế của bộ phân loại]{.kicker}

<!--en:6621ae01-->
- **Tỷ số tín hiệu trên độ trải:** Quy tắc trung điểm chỉ nhìn vào hai tâm lớp $\bar{\mathbf{x}}_0, \bar{\mathbf{x}}_1$ và bỏ qua độ trải rộng của mỗi đám mây dọc theo phương $\mathbf{w}$:

<!--en:36b1ca05-->
- **Từ $92\%$ tụt xuống $72\%$:** Trên những trang phục có ngoại hình giống nhau (áo phông so với áo sơ mi, áo len chui đầu so với áo khoác), nửa khoảng cách $\|\mathbf{w}\|/2$ co lại còn mức $0.6\sigma$–$1.0\sigma$, cắt ngang qua cả hai đám mây.

<!--en:f189fd46-->
- **Tầng mạng như chồng các siêu phẳng:** Tầng tuyến tính $\mathbf{A}\mathbf{x} + \mathbf{b}$ tính song song $m$ điểm số siêu phẳng (mỗi hàng một siêu phẳng), và việc học qua biệt thức Fisher, hồi quy softmax hay biểu diễn sâu sẽ nghiêng các pháp tuyến tránh khỏi những phương có phương sai lớn.

<!--en:7ed1e7fb-->
::: {.slide title="Kiểm tra khái niệm: phép chiếu, cosin và siêu phẳng"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:6bb59b70-->
1. **Phép chiếu và định lý Pythagoras:** Hãy chiếu $\mathbf{v} = (3, 2)$ lên $\mathbf{w} = (2, 1)$, tìm phần dư $\mathbf{r}$ và kiểm tra đẳng thức $\|\mathbf{v}\|^2 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2$.

<!--en:327acaa2-->
2. **Chia tỷ lệ điểm chú ý:** Trong một đầu chú ý Transformer có số chiều $d = 100$ và các phần tử truy vấn/khóa có phương sai đơn vị, độ lệch chuẩn của tích vô hướng thô $\mathbf{q}\cdot\mathbf{k}$ trước khi chia tỷ lệ bằng bao nhiêu?

<!--en:fc0cdb87-->
3. **Góc nhìn siêu phẳng theo hàng:** Với $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ và $\mathbf{x} = (2, -1)$, điểm $\mathbf{x}$ có khoảng cách có dấu bằng bao nhiêu tới hai siêu phẳng qua gốc tọa độ xác định bởi hai hàng của $\mathbf{A}$?

<!--en:c334d885-->
**Đáp án:**
**1.** $t^\star = \frac{8}{5} = 1.6$, nên $\operatorname{proj}_{\mathbf{w}}\mathbf{v} = (3.2, 1.6)$ và $\mathbf{r} = (-0.2, 0.4)$ thỏa mãn $\mathbf{r}\cdot\mathbf{w} = 0$ cùng $13 = 12.8 + 0.2$.
**2.** $\operatorname{Std}(\mathbf{q}\cdot\mathbf{k}) = \sqrt{d} = 10$, đó là lý do cơ chế chú ý chia các điểm số cho $\sqrt{100} = 10$.
**3.** Hàng 1 cho $\mathbf{a}_1\cdot\mathbf{x} = 0$ (nằm ngay trên siêu phẳng 1); hàng 2 cho $\mathbf{a}_2\cdot\mathbf{x} = -5$, nên khoảng cách có dấu bằng $-5/\sqrt{10} \approx -1.58$.

<!--en:a1a0ae70-->
::: {.slide title="Tóm tắt: vector, góc và phép chiếu"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:f51ab8b6-->
| Khái niệm | Công thức toán học | Tính chất chính / vai trò trong học sâu |

<!--en:c3d67178-->
| **Chiếu lên đường thẳng** | $\operatorname{proj}_{\mathbf{w}}\mathbf{v} = \frac{\mathbf{v}\cdot\mathbf{w}}{\mathbf{w}\cdot\mathbf{w}}\mathbf{w}$ | Phần dư $\mathbf{r} = \mathbf{v} - \operatorname{proj}_{\mathbf{w}}\mathbf{v} \perp \mathbf{w}$; Pythagoras $\|\mathbf{v}\|^2 = \|\operatorname{proj}\|^2 + \|\mathbf{r}\|^2$ |

<!--en:f162a735-->
| **Cauchy–Schwarz và góc** | $|\mathbf{v}\cdot\mathbf{w}| \le \|\mathbf{v}\|\|\mathbf{w}\|$, $\cos\theta = \frac{\mathbf{v}\cdot\mathbf{w}}{\|\mathbf{v}\|\|\mathbf{w}\|}$ | Giữ cosin nằm trong $[-1, 1]$ ở mọi số chiều; cần kẹp vào $[-1, 1]$ khi tính dấu phẩy động |

<!--en:8937a78b-->
| **Ma trận chiếu không gian con** | $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ ($\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_k$) | Điểm gần nhất duy nhất trong $S$; lũy đẳng ($\mathbf{P}^2 = \mathbf{P}$) và đối xứng ($\mathbf{P}^\top = \mathbf{P}$) |

<!--en:e358e2c3-->
| **Bình phương tối thiểu và QR** | $\mathbf{A}^\top\mathbf{A}\hat{\mathbf{x}} = \mathbf{A}^\top\mathbf{y}$, $\mathbf{A} = \mathbf{Q}\mathbf{R}$ | Phân rã QR Gram–Schmidt / Householder tránh làm bình phương $\kappa(\mathbf{A})$ như hệ phương trình chuẩn |

<!--en:70268dc5-->
| **Cosin ngẫu nhiên trong $\mathbb{R}^d$** | $\mathbb{E}[\cos\theta] = 0$, $\operatorname{Var}(\cos\theta) = 1/d$ | Các hướng ngẫu nhiên lệch khỏi góc vuông cỡ $\pm 1/\sqrt{d}$; cơ chế chú ý nhân tỷ lệ $1/\sqrt{d}$ |

<!--en:fc4fcee6-->
| **Siêu phẳng và trung bình gần nhất** | $\text{dist}(\mathbf{x}) = \frac{\mathbf{w}\cdot\mathbf{x} + b}{\|\mathbf{w}\|}$, $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ | Mặt trung trực đạt $92\%$ trên áo phông và quần dài; tầng tuyến tính xếp chồng $m$ siêu phẳng |
