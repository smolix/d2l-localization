<!--en:56381601-->
# Phân phối đồng thời và biến đổi biến

<!--en:2474da82-->
Trong :numref:`sec_mdl-random_variables`, chúng ta đã rút gọn chiếc phi tiêu cắm trên bia bán kính $1$ về một con số duy nhất: khoảng cách $R$ tính từ tâm, có hàm mật độ $2r$. Thế nhưng trên thực tế, phi tiêu cắm xuống một điểm có cả hoành độ $X$ lẫn tung độ $Y$. Hầu hết các đại lượng ta mô hình hóa trong học máy đều đi theo từng nhóm như vậy. Một bức ảnh gồm hàng nghìn điểm ảnh có giá trị phụ thuộc lẫn nhau, và mọi bài toán học có giám sát đều ghép cặp một đầu vào với một mục tiêu. Chỉ biết hàm mật độ riêng rẽ của từng biến là chưa đủ, bởi các hàm mật độ tách rời không nói lên điều gì về cách các biến cùng biến thiên.

<!--en:15bbcff8-->
Hai câu hỏi dẫn lối cho chúng ta trong mục này. Câu hỏi thứ nhất là một biến cho ta biết điều gì về biến kia. Nếu phi tiêu cắm gần mép trên của bia tại $Y=0.9$, thì $X$ buộc phải nằm trong khoảng $0.44$ tính từ đường trục giữa, nên việc quan sát $Y$ chắc chắn cung cấp thông tin về $X$. Thế nhưng thật đáng ngạc nhiên, ta sẽ thấy rằng dự đoán đơn trị tốt nhất cho $X$ vẫn luôn là $0$ bất kể giá trị của $Y$, và hiệp phương sai giữa hai tọa độ bằng không. Sự phụ thuộc, khả năng dự đoán được và sự tương quan là ba khái niệm hoàn toàn tách biệt, và ta cần hàm mật độ đồng thời của cặp biến để phân biệt rõ chúng. Câu hỏi thứ hai là chuyện gì xảy ra với hàm mật độ khi ta biến đổi một biến ngẫu nhiên, chẳng hạn khi một tầng mạng nơ-ron tác động lên đầu vào của nó hoặc khi một bộ lấy mẫu uốn nắn nhiễu đều. Ta đã thấy khoảng cách của phi tiêu có thể rút mẫu theo $R=\sqrt U$ từ biến đều $U$, và phép lấy căn bậc hai đã biến một mật độ phẳng thành mật độ tuyến tính $2r$. Rõ ràng, một phép biến đổi tác động lên hàm mật độ sâu sắc hơn nhiều so với việc chỉ đổi nhãn trên trục tọa độ.

<!--en:b591a8fe-->
Ba kết quả từ mục này sẽ gánh vác phần lớn vai trò ở các chương sau của cuốn sách: luật phương sai toàn phần :eqref:`eq_mdl-tower`, kỳ vọng có điều kiện với vai trò bộ dự đoán tối ưu theo sai số bình phương :eqref:`eq_mdl-best_predictor` và công thức đổi biến :eqref:`eq_mdl-cov_density`. Tiểu mục ma trận hiệp phương sai cùng nhận xét hình học rằng hệ số tương quan là một cosin có thể bỏ qua an toàn trong lần đọc đầu tiên.

<!--en:e6724ecb-->
## Mật độ đồng thời và mật độ có điều kiện

<!--en:a253ea56-->
Mọi câu hỏi ta có thể đặt ra về một cặp biến ngẫu nhiên liên tục đều được gói trọn trong một hàm số duy nhất của hai đối số. Hãy định nghĩa hàm số đó, rồi xem cách trích xuất ba đại lượng thiết yếu từ nó: phân phối của riêng một tọa độ, phân phối của một tọa độ sau khi đã quan sát tọa độ kia, và giá trị trung bình của một biến khi biết biến kia – tức đại lượng mà mô hình hồi quy ước lượng.

<!--en:1debf484-->
### Mật độ đồng thời và mật độ biên

<!--en:fcbb61a4-->
Cũng như mật độ một chiều đo xác suất trên mỗi đơn vị chiều dài qua các khoảng ngắn, phiên bản hai chiều của nó đo xác suất trên mỗi đơn vị diện tích qua các hình vuông nhỏ. *Mật độ đồng thời* (joint density) $p_{X,Y}$ của cặp $(X,Y)$ cho biết xác suất rơi vào một hình vuông nhỏ cạnh $\epsilon$ tại $(x,y)$ xấp xỉ bằng diện tích nhân với mật độ,

<!--en:cd5b1892-->
Giống như trong không gian một chiều, việc lát kín một miền $\mathcal D$ trên mặt phẳng bằng các hình vuông như vậy dẫn tới tính chất mà ta dùng làm định nghĩa hình thức: $p_{X,Y}\ge0$ và $P((X,Y)\in\mathcal{D})=\iint_{\mathcal{D}} p_{X,Y}(x,y)\,dx\,dy$, sao cho tổng thể tích nằm dưới mặt mật độ đồng thời trên toàn mặt phẳng bằng $1$. Với $n$ biến, cùng định nghĩa đó áp dụng cho các hình hộp $n$ chiều và tích phân bội $n$.

<!--en:ef023486-->
Đối với chiếc phi tiêu của ta, mọi vùng trên hình tròn đơn vị đều đồng khả năng và mặt bia có diện tích $\pi$, nên mật độ đồng thời bằng $p_{X,Y}(x,y)=1/\pi$ bên trong hình tròn và bằng $0$ ở bên ngoài. Hãy để ý rằng dù mật độ này phẳng trên hình tròn, nó không thể viết thành tích một hàm theo $x$ với một hàm theo $y$: vành tròn của tấm bia đã ràng buộc hai tọa độ lại với nhau.

<!--en:00669453-->
Nhiều khi ta biết mật độ đồng thời nhưng chỉ quan tâm tới phân phối riêng của một tọa độ, được gọi là *phân phối biên* (marginal distribution) của nó. Một dải dọc mảnh $X\in[x,x+\epsilon]$ có xác suất xấp xỉ $\epsilon\,p_X(x)$. Cắt dải đó thành các hình vuông nhỏ dọc theo trục $y$ rồi cộng xác suất của chúng lại cho ta

<!--en:7811ed48-->
Giản ước một thừa số $\epsilon$ và nhận diện tổng còn lại là tổng Riemann theo $y$, ta thu được

<!--en:07fa231a-->
Diễn đạt bằng lời, mật độ biên tại $x$ là tích phân của mật độ đồng thời dọc theo dải thẳng đứng tại $x$, như minh họa trong :numref:`fig_mdl-prob-marginal`: ta chỉ đơn giản *lấy tích phân khử* biến không cần dùng tới. Đối với phi tiêu, dải dọc tại $x$ cắt ngang mặt bia từ $-\sqrt{1-x^2}$ đến $\sqrt{1-x^2}$, cho kết quả

<!--en:04bde322-->
vạch ra một nửa đường tròn. Để kiểm tra nhanh, $\int_{-1}^1\sqrt{1-x^2}\,dx$ là diện tích nửa hình tròn đơn vị, tức $\pi/2$, nên tích phân của $p_X$ quả thực bằng $1$. Mặc dù mật độ đồng thời phẳng, mật độ biên lại uốn cong: dải dọc đi qua chính giữa tấm bia dài hơn dải nằm gần vành bia.

<!--en:73138f70-->
![Một hàm mật độ đồng thời liên tục $p_{X,Y}(x,y)$ biểu diễn qua các đường đồng mức, với một dải dọc tại $x$ được tô nổi bật. Lấy tích phân mật độ đồng thời dọc theo dải đó trên toàn bộ $y$ cho ta độ cao của hàm mật độ biên $p_X(x)$ vẽ dọc theo trục $\mathit{x}$ phía dưới. Quét dải dọc qua mọi vị trí $x$ sẽ vạch ra toàn bộ hàm mật độ biên.](../img/mdl-prob-marginal.svg)

<!--en:7a29a033-->
### Mật độ có điều kiện và tính độc lập

<!--en:72fa3869-->
Một khi đã quan sát thấy $Y=y$, hàm mật độ của $X$ phải thay đổi như thế nào? Đối với biến rời rạc, câu trả lời đơn giản là $P(X=x\mid Y=y)=P(X=x,Y=y)/P(Y=y)$. Tuy nhiên, với mật độ liên tục thì công thức đó dẫn tới phép chia số không cho số không vì $P(Y=y)=0$. Lối thoát vẫn là chính lập luận lấy giới hạn từng dùng để định nghĩa hàm mật độ ngay từ đầu: ta lấy điều kiện trên một dải ngang mảnh $Y\in[y,y+\epsilon]$ có xác suất dương, rồi cho dải đó co hẹp lại. Áp dụng xấp xỉ hình vuông cho tử số và quy tắc một biến cho mẫu số cho ta

<!--en:91106c9f-->
Bên trong dải ngang này, xác suất của một khoảng ngắn theo $x$ bằng độ dài $\epsilon$ của nó nhân với $p_{X,Y}(x,y)/p_Y(y)$. Tỷ số đó là xác suất trên mỗi đơn vị chiều dài của $X$ khi biết $Y=y$, nên ta định nghĩa *mật độ có điều kiện* (conditional density) là

<!--en:87c8fc54-->
Với mọi giá trị cố định $y$ thỏa mãn $p_Y(y)>0$, đây là một hàm mật độ hợp lệ theo $x$: nó không âm, và theo quy tắc lấy biên :eqref:`eq_mdl-marginal`, tích phân của nó bằng $p_Y(y)/p_Y(y)=1$. Về mặt hình học, ta cắt mặt mật độ đồng thời dọc theo đường nằm ngang $Y=y$ rồi chuẩn hóa lại tiết diện đó về diện tích đơn vị. Đối với phi tiêu, đường ngang $Y=y$ cắt qua mặt bia theo dây cung $[-\sqrt{1-y^2},\sqrt{1-y^2}]$, nên

<!--en:2d9b9396-->
Khi biết $Y=y$, vị trí ngang $X$ phân phối đều dọc theo dây cung ở độ cao $y$. Vì dây cung đó ngắn lại khi $|y|$ lớn lên, việc quan sát $Y$ làm thay đổi phân phối của $X$.

<!--en:edaa42ce-->
Sắp xếp lại :eqref:`eq_mdl-cond_density` cho ta *quy tắc dây chuyền* (chain rule) $p_{X,Y}(x,y)=p_{X\mid Y}(x\mid y)\,p_Y(y)$. Viết mật độ đồng thời theo cả hai chiều, $p_{X\mid Y}\,p_Y=p_{Y\mid X}\,p_X$, rồi giải tìm $p_{X\mid Y}$ dẫn tới *quy tắc Bayes cho hàm mật độ*,

<!--en:123add04-->
Giống như định lý Bayes cho các biến rời rạc trong :numref:`sec_prob`, đồng nhất thức này chuyển một mô hình sinh $Y$ từ $X$ thành phân phối trên $X$ sau khi đã quan sát $Y$.

<!--en:ba1fbb35-->
Trong trường hợp đặc biệt khi việc quan sát $Y$ không mang lại thông tin gì mới về $X$, tức là $p_{X\mid Y}(x\mid y)=p_X(x)$ tại mọi nơi có $p_Y(y)>0$, ta gọi hai biến là *độc lập* (independent) và ký hiệu $X\perp Y$. Theo quy tắc dây chuyền, tính độc lập tương đương với việc mật độ đồng thời phân tích thành tích $p_{X,Y}(x,y)=p_X(x)\,p_Y(y)$ (sai khác trên các tập có xác suất bằng không): nhân với $p_Y(y)$ để suy ra một chiều và chia cho nó để suy ra chiều ngược lại.

<!--en:f9d096af-->
Về mặt trực giác, tính độc lập có nghĩa là mật độ có điều kiện của $X$ là cùng một hàm theo $x$, có cùng vị trí và cùng hình dạng ở mọi độ cao $y$. Hãy xét mật độ đồng thời $p_{X,Y}(x,y)=4xy$ trên hình vuông đơn vị $[0,1]^2$. Mật độ biên của nó là $p_Y(y)=\int_0^1 4xy\,dx=2y$, suy ra $p_{X\mid Y}(x\mid y)=4xy/(2y)=2x$ bất kể giá trị $y$, vậy $X\perp Y$. Chiếc phi tiêu là trường hợp trái ngược: mật độ có điều kiện của nó đều phẳng tại mọi $y$, nhưng lại nằm trên một dây cung có độ dài phụ thuộc vào $y$.

<!--en:7ed1524b-->
Như :numref:`fig_mdl-prob-conditional-slice` chỉ ra, chỉ có cùng hình dạng thôi là chưa đủ để kết luận độc lập. Với một cặp biến tương quan, các mật độ có điều kiện ở ba độ cao có chung hình dáng nhưng tâm bị lệch đi, nên cặp biến phụ thuộc nhau; chỉ khi mật độ đồng thời phân tích được thành tích thì cả ba lát cắt mới trùng khít lên nhau.

<!--en:58117802-->
![Lấy điều kiện như phép cắt lát. Trái: mật độ đồng thời cùng ba lát cắt ngang tại $y_0=-1,0,1$. Phải: mỗi lát cắt sau khi chuẩn hóa lại về diện tích đơn vị chính là mật độ có điều kiện $p(x\mid y_0)$. Hàng trên: cặp biến tương quan; ba hàm mật độ có điều kiện có cùng hình dạng nhưng tâm dịch chuyển, nên mật độ có điều kiện phụ thuộc vào $y_0$ và cặp biến phụ thuộc nhau. Hàng dưới: cặp biến có mật độ đồng thời tách tích; cả ba hàm mật độ có điều kiện trùng khít nhau, tức hai biến độc lập.](../img/mdl-prob-conditional-slice.svg)

<!--en:3f2fe5b1-->
Tính độc lập cũng mang lại một công thức gọn gàng cho mật độ của tổng hai biến. Khi $X\perp Y$, cặp $(X,X+Y)$ có mật độ đồng thời $p_X(x)\,p_Y(s-x)$ tại $(x,s)$, và lấy tích phân khử $x$ qua :eqref:`eq_mdl-marginal` để lại *tích chập* $p_{X+Y}(s)=\int p_X(x)\,p_Y(s-x)\,dx$.

<!--en:10cd18d3-->
### Kỳ vọng có điều kiện

<!--en:582e3abf-->
Một mô hình hồi quy dự đoán mục tiêu từ đầu vào. Để nhất quán với tiểu mục trước, ta giữ $X$ làm mục tiêu và $Y$ làm đầu vào quan sát được (trong khi phần chính cuốn sách viết cặp biến theo chiều ngược lại). Huấn luyện với mất mát bình phương tìm kiếm một hàm $h$ làm cho $\mathbb{E}[(X-h(Y))^2]$ nhỏ nhất có thể. Hàm nào là tốt nhất? Bên trong bất kỳ dải mảnh $Y\approx y$ nào, mô hình buộc phải dự đoán một con số duy nhất cho cả một dải phân tán các mục tiêu khả dĩ. Với mọi biến ngẫu nhiên $X$, hằng số $c$ gần nó nhất theo khoảng cách bình phương trung bình chính là kỳ vọng $\mu_X$, bởi khai triển bình phương quanh $\mu_X$ cho $\mathbb{E}[(X-c)^2]=\textrm{Var}(X)+(\mu_X-c)^2$. Điều đó gợi ý dự đoán giá trị trung bình của $X$ bên trong từng dải. Theo đó, *kỳ vọng có điều kiện* (conditional expectation) của $X$ khi biết $Y=y$ là kỳ vọng của mật độ có điều kiện,

<!--en:5a4ecc3d-->
Đó đơn giản là trung bình của $X$ trên mọi kết quả có $Y=y$. Khi $y$ biến thiên, $\mathbb{E}[X\mid Y{=}y]$ vạch nên một hàm theo $y$; khi thay biến ngẫu nhiên $Y$ vào, nó trở thành biến ngẫu nhiên $\mathbb{E}[X\mid Y]$ chỉ phụ thuộc vào $Y$. Cùng phép lấy trung bình trên dải đó định nghĩa $\mathbb{E}[g(X,Y)\mid Y{=}y]=\int g(x,y)\,p_{X\mid Y}(x\mid y)\,dx$ cho mọi hàm $g$. Vì nhân tử $h(Y)$ là hằng số bên trong mỗi dải, nó được đưa thẳng ra ngoài kỳ vọng có điều kiện:

<!--en:2859c454-->
Tương tự, độ phân tán của $X$ bên trong một dải là *phương sai có điều kiện* (conditional variance) $\textrm{Var}(X\mid Y)=\mathbb{E}[X^2\mid Y]-(\mathbb{E}[X\mid Y])^2$, vốn chỉ là đồng nhất thức tính phương sai của :numref:`sec_mdl-random_variables` được áp dụng bên trong từng dải.

<!--en:f7bad574-->
Theo trực giác, lấy trung bình của các trung bình trên từng dải sẽ thu lại trung bình tổng thể, còn phương sai tổng thể sẽ tách thành độ phân tán bên trong các dải cộng với độ phân tán giữa các dải. Cả hai khẳng định đều đúng, và khẳng định thứ hai tỏ ra đặc biệt hữu hiệu.

<!--en:9035992c-->
**Mệnh đề (luật kỳ vọng toàn phần và luật phương sai toàn phần).** *Cho $X,Y$ có mật độ đồng thời và $X$ có phương sai hữu hạn (với cặp biến rời rạc, cùng các đồng nhất thức đó vẫn đúng khi thay tích phân bằng tổng). Khi đó*

<!--en:5037c2b1-->
**Chứng minh.** Với đồng nhất thức thứ nhất – thường gọi là *tính chất tháp* (tower property) – hãy viết tường minh kỳ vọng bên trong và áp dụng quy tắc dây chuyền $p_{X\mid Y}(x\mid y)\,p_Y(y)=p_{X,Y}(x,y)$ để ghép các dải trở lại thành mật độ đồng thời:

<!--en:957b0169-->
Những giá trị $y$ có $p_Y(y)=0$, nơi mật độ có điều kiện không xác định, không đóng góp vào vế nào cả vì $Y$ rơi vào đó với xác suất bằng không. Cùng phép tính ấy với $g(x,y)$ thay cho $x$ cho $\mathbb{E}\bigl[\mathbb{E}[g(X,Y)\mid Y]\bigr]=\mathbb{E}[g(X,Y)]$. Đối với đồng nhất thức thứ hai, hãy khai triển cả hai số hạng ở vế phải. Áp dụng tính chất tháp cho $X^2$ được

<!--en:a167c9e7-->
Áp dụng $\textrm{Var}(Z)=\mathbb{E}[Z^2]-(\mathbb{E}[Z])^2$ (:numref:`sec_mdl-random_variables`) cho biến ngẫu nhiên $\mathbb{E}[X\mid Y]$ – vốn có kỳ vọng bằng $\mathbb{E}[X]$ theo tính chất tháp – cho ta

<!--en:486712b7-->
Cộng hai dòng lại, số hạng ở giữa $\mathbb{E}[(\mathbb{E}[X\mid Y])^2]$ triệt tiêu và để lại $\mathbb{E}[X^2]-\mathbb{E}[X]^2=\textrm{Var}(X)$. $\blacksquare$

<!--en:8c199b27-->
Đồng nhất thức thứ hai thường được gọi là *luật Eve* (Eve's law), đặt theo chuỗi chữ cái E, V, V, E ở vế phải của nó. Công thức tách tổng phương sai của $X$ thành hai phần: phương sai trung bình bên trong từng dải – phần mà việc biết $Y$ không bao giờ khử bỏ được – và phương sai của chính các giá trị trung bình dải – tức phần biến thiên mà $Y$ giải thích được. Các nhà thống kê dùng phép phân rã này để quy gán biến thiên dữ liệu cho các nhóm dưới tên gọi phân tích phương sai (ANOVA). Như ta sẽ chứng minh ngay bây giờ, cùng phép phân rã đó giải quyết trọn vẹn câu hỏi hồi quy của chúng ta.

<!--en:1ef63c3b-->
**Mệnh đề (kỳ vọng có điều kiện là bộ dự đoán tối ưu theo sai số bình phương).** *Cho $X$ có phương sai hữu hạn và $h$ là bất kỳ hàm số nào thỏa mãn $\mathbb{E}[h(Y)^2]<\infty$. Khi đó*

<!--en:5a6743c0-->
**Chứng minh.** Đặt $m(Y)=\mathbb{E}[X\mid Y]$ và tách sai số dự đoán thành hai phần, $X-h(Y)=(X-m(Y))+(m(Y)-h(Y))$. Bình phương lên tạo ra hai số hạng bình phương cùng một số hạng chéo, và chỉ số hạng chéo cần lưu tâm. Kỳ vọng của bình phương thứ nhất bằng $\mathbb{E}[\textrm{Var}(X\mid Y)]$ theo tính chất tháp. Số hạng chéo $2(X-m(Y))(m(Y)-h(Y))$ có kỳ vọng có điều kiện bằng không: thừa số $m(Y)-h(Y)$ chỉ phụ thuộc vào $Y$ nên đưa được ra ngoài trung bình dải, để lại $\mathbb{E}[X-m(Y)\mid Y]=m(Y)-m(Y)=0$. Nhờ tính chất tháp, kỳ vọng tổng thể của nó cũng bằng không. $\blacksquare$

<!--en:90709fae-->
Hãy nhìn vào hai số hạng ở vế phải. Số hạng thứ nhất hoàn toàn không phụ thuộc vào $h$, trong khi số hạng thứ hai không âm và triệt tiêu khi $h(Y)=\mathbb{E}[X\mid Y]$. Như vậy kỳ vọng có điều kiện là bộ dự đoán tối ưu dưới sai số bình phương, và không bộ dự đoán nào đạt được sai số bình phương kỳ vọng thấp hơn phương sai trung bình bên trong các dải. Do đó, một mạng được huấn luyện bằng mất mát bình phương thực chất đang ước lượng $\mathbb{E}[\textrm{target}\mid\textrm{input}]$, đúng như cách diễn giải mô hình trong :numref:`sec_linear_regression` (được viết ở đó là $\mathbb{E}[y\mid\mathbf x]$).

<!--en:07ca21b7-->
Hai ví dụ giúp phép phân rã này trở nên cụ thể. Thứ nhất, hãy quay lại chiếc phi tiêu và thử dự đoán $X$ từ $Y$. Khi biết $Y=y$, hoành độ $X$ phân phối đều trên một dây cung đối xứng qua $0$, nên $\mathbb{E}[X\mid Y=y]=0$. Biến phân phối đều trên đoạn có bán độ rộng $w$ có phương sai $w^2/3$, cho $\textrm{Var}(X\mid Y=y)=(1-y^2)/3$. Do tính đối xứng $\mathbb{E}[X^2]=\mathbb{E}[Y^2]=\tfrac12\mathbb{E}[R^2]=\tfrac14$, nên luật Eve cho

<!--en:13234ce1-->
Toàn bộ phương sai nằm trọn ở số hạng không giải thích được. Biết $Y$ giúp thu hẹp miền giá trị của $X$ nhưng không bao giờ làm dịch chuyển tâm của nó, nên bộ dự đoán tối ưu theo sai số bình phương cho $X$ từ $Y$ vẫn là hằng số $0$, mặc dù $X$ và $Y$ phụ thuộc nhau.

<!--en:0dc9e2c4-->
Ở ví dụ thứ hai, hãy rút một nhãn nhị phân $Z$ bằng $1$ với xác suất $0.2$ và bằng $0$ với xác suất $0.8$. Khi $Z=1$, rút $X$ từ phân phối chuẩn $\mathcal N(3,1)$ có kỳ vọng $3$ và phương sai $1$; khi $Z=0$, rút $X$ từ $\mathcal N(-1,1)$. Hỗn hợp này tạo ra hàm mật độ hai đỉnh trong :numref:`fig_mdl-prob-pdf-area`. Kỳ vọng tổng thể của nó bằng $0.2\cdot3+0.8\cdot(-1)=-0.2$. Bên trong mỗi thành phần, phương sai đều bằng $1$, nên $\mathbb{E}[\textrm{Var}(X\mid Z)]=1$. Giữa hai thành phần, $\mathbb{E}[X\mid
Z]$ nhận hai giá trị $3$ và $-1$, có phương sai $0.2\cdot0.8\cdot(3-(-1))^2=2.56$. Do đó tổng phương sai bằng $3.56$, và nhãn $Z$ giải thích được $2.56/3.56=72\%$ lượng phương sai đó. Trong một mẫu gồm một triệu lần rút, hai số hạng thực nghiệm trong nhóm và giữa các nhóm sẽ rơi vào gần $1$ và $2.56$. Trước khi chạy đoạn mã, hãy tự hỏi: tổng của chúng khớp với phương sai mẫu chỉ xấp xỉ thôi, hay khớp chính xác tuyệt đối?

<!--en:a52a0cbd-->
Chính xác tuyệt đối. Từng phần riêng lẻ nằm sát giá trị lý thuyết của nó ($1$ và $2.56$) với nhiễu lấy mẫu ở chữ số thập phân thứ ba, nhưng tổng của chúng luôn bằng đúng phương sai mẫu trong mọi lần chạy cho tới chữ số làm tròn cuối cùng được in ra. Luật Eve là một đồng nhất thức chính xác ngay trên bản thân mẫu dữ liệu, với tỷ phần nhóm thực nghiệm và phương sai nhóm thực nghiệm đóng vai trò xác suất và phương sai có điều kiện.

<!--en:ff696632-->
## Hiệp phương sai và tương quan

<!--en:2a06d896-->
Kỳ vọng có điều kiện mô tả cách trung bình của $X$ di chuyển theo $Y$, nên bản thân nó là cả một hàm số. Nhiều khi ta muốn có một con số tóm tắt duy nhất: $X$ và $Y$ có xu hướng cùng lớn lên với nhau, hay biến này lớn khi biến kia nhỏ? Hiệp phương sai chính là con số đó. Nó mang hai hạn chế mà phần còn lại của mục này sẽ lần lượt khắc phục hoặc phơi bày: nó mang theo đơn vị đo của cả hai biến – điều mà hệ số tương quan sẽ loại bỏ – và nó chỉ phát hiện được các xu hướng đường thẳng – điều không phép đổi thang nào chữa được.

<!--en:a98ec867-->
### Hiệp phương sai

<!--en:726f2b3e-->
:numref:`sec_prob` đã định nghĩa *hiệp phương sai* (covariance) là kỳ vọng của tích hai độ lệch so với kỳ vọng của từng biến. Đối với hai biến rời rạc $X,Y$ nhận cặp giá trị $(x_i,y_j)$ với xác suất $p_{ij}$, hiệp phương sai bằng

<!--en:84c48a11-->
trong đó dạng thứ hai suy ra từ phép khai triển tích, giống hệt công thức tính gọn của phương sai. Nói riêng, $\textrm{Cov}(X,X)=\textrm{Var}(X)$. Xuyên suốt mục này ta giả sử cả hai phương sai đều hữu hạn; vì $|xy|\le(x^2+y^2)/2$ nên kỳ vọng của $XY$ chắc chắn tồn tại.

<!--en:7c52a5eb-->
Làm ví dụ cụ thể, cho $X\in\{1,3\}$ và $Y\in\{-1,3\}$ với các xác suất đồng thời

<!--en:2b28a8d8-->
ứng với tham số $\theta\in[0,1]$. Ta sẽ gọi đây là *ví dụ bốn ô*. Mỗi biến nhận hai giá trị của mình với xác suất $\tfrac12$, nên $\mu_X=2$ và $\mu_Y=1$. Kỳ vọng của tích bằng

<!--en:bc3285a4-->
từ đó suy ra $\textrm{Cov}(X,Y)=4\theta-2$: nó bằng $+2$ tại $\theta=1$, bằng $-2$ tại $\theta=0$ và bằng $0$ tại $\theta=\tfrac12$.

<!--en:eb468ba1-->
Đối với các biến liên tục có hàm mật độ đồng thời, phép lấy tổng chuyển thành tích phân kép,

<!--en:2c8bb2ea-->
lấy trung bình tích hai độ lệch theo mật độ đồng thời. Với chiếc phi tiêu của ta, cả hai tọa độ đều có kỳ vọng $0$, và $\textrm{Cov}(X,Y)=\mathbb{E}[XY]=\frac1\pi\iint_{\textrm{disk}}xy\,dx\,dy=0$ bởi hàm dưới dấu tích phân là hàm lẻ theo $x$ trên hình tròn đối xứng. Thế nhưng $X$ và $Y$ vẫn phụ thuộc nhau như sự co ngắn của các dây cung đã chứng tỏ. Hiệp phương sai chỉ dò tìm xu hướng tuyến tính, mà mối phụ thuộc hình tròn của phi tiêu lại không có xu hướng tuyến tính nào, nên hiệp phương sai bằng không không kéo theo tính độc lập (:numref:`sec_prob` đã nêu một ví dụ rời rạc là $Y=X^2$). :numref:`fig_mdl-prob-dart-three-questions` thể hiện đồng thời cả hai sự kiện này trên hình tròn.

<!--en:28d5f140-->
![Tọa độ của phi tiêu phụ thuộc nhau, nhưng không dự đoán được về kỳ vọng và không tương quan. (a) Dây cung ở độ cao $Y=0.9$ giam $X$ trong khoảng $|X|\le0.44$, trong khi dây cung gần tâm dài hơn hẳn, nên $X$ phụ thuộc vào $Y$. Mọi dây cung đều có tâm tại $x=0$ (các chấm lục), nên $\mathbb{E}[X\mid Y]=0$. (b) Tích $xy$ dương trên hai góc phần tư và âm trên hai góc phần tư còn lại với diện tích bằng nhau, nên $\mathrm{Cov}(X,Y)=0$.](../img/mdl-prob-dart-three-questions.svg)

<!--en:e772bdfc-->
Hiệp phương sai cũng mang đơn vị đo của cả hai biến. Trong :numref:`fig_mdl-prob-covariance`, hàng dưới vẽ đúng các mẫu rút giống hệt hàng trên, chỉ đổi đơn vị của $Y$ từ đô la sang xu. Mọi hiệp phương sai mẫu lập tức nhảy vọt gấp $100$ lần dù không đám mây điểm nào thay đổi hình dạng. Nếu không kèm đơn vị đo, chỉ có dấu của hiệp phương sai là mang ý nghĩa; hệ số tương quan dưới đây sẽ triệt tiêu hoàn toàn đơn vị đo.

<!--en:816b821d-->
![Hàng trên: đám mây phân tán của các cặp $(X,Y)$ có hiệp phương sai được chỉnh âm, bằng không và dương (từ trái sang phải) với $Y$ tính bằng đô la: hiệp phương sai âm làm đám mây nghiêng xuống sang phải, bằng không giữ đám mây tròn đều, dương làm đám mây nghiêng lên sang phải. Hàng dưới: đúng các điểm mẫu đó nhưng biểu diễn lại $Y$ theo đơn vị xu. Mọi hiệp phương sai mẫu đều nhân lên $100$ lần trong khi hệ số tương quan $\rho$ ở góc trên mỗi khung hình giữ nguyên không đổi: độ lớn của hiệp phương sai mang đơn vị đo, chỉ có dấu của nó là bất biến theo thang.](../img/mdl-prob-covariance.svg)

<!--en:750af7e0-->
Hiệp phương sai tuyến tính theo từng đối số. Cộng thêm một hằng số làm dịch chuyển cả biến lẫn kỳ vọng của nó đi cùng một lượng, nên phép tịnh tiến tự triệt tiêu khỏi độ lệch, còn thừa số nhân được đưa thẳng ra ngoài: $\textrm{Cov}(cX+d,Y)=c\,\textrm{Cov}(X,Y)$. Tương tự, độ lệch của một tổng bằng tổng các độ lệch, nên $\textrm{Cov}(X+Z,Y)=\textrm{Cov}(X,Y)+\textrm{Cov}(Z,Y)$ nhờ tính tuyến tính của kỳ vọng, và các quy tắc y hệt áp dụng cho vị trí đối số thứ hai. Hơn nữa, hai biến độc lập luôn có hiệp phương sai bằng không: bất cứ khi nào mật độ đồng thời tách thành tích, tích phân kép tính $\mathbb{E}[XY]$ đều tách thành $\mathbb{E}[X]\,\mathbb{E}[Y]$.

<!--en:313a8bc3-->
Hiệp phương sai cũng hoàn thiện quy tắc tính phương sai của một tổng. Đặt $\tilde X=X-\mu_X$ và $\tilde Y=Y-\mu_Y$. Theo tính tuyến tính, $X+Y$ có kỳ vọng $\mu_X+\mu_Y$ và do đó có độ lệch $\tilde X+\tilde Y$. Khai triển $\mathbb{E}[(\tilde X+\tilde Y)^2]=\mathbb{E}[\tilde X^2]+2\,\mathbb{E}[\tilde X\tilde Y]+\mathbb{E}[\tilde Y^2]$ cho ta

<!--en:e96298d3-->
Khi $X$ và $Y$ độc lập, hiệp phương sai bằng không và phương sai của tổng đơn giản bằng tổng hai phương sai.

<!--en:b629c7a5-->
Hệ quả quan trọng nhất của quy tắc này là điều xảy ra khi ta lấy trung bình cộng nhiều mẫu rút. Khai triển bình phương của tổng $n$ độ lệch theo cùng cách trên cho $\textrm{Var}(\sum_i X_i)=\sum_i\sum_j\textrm{Cov}(X_i,X_j)$. Giả sử $X_1,\ldots,X_n$ độc lập và có chung phương sai $\sigma^2$. Mọi số hạng chéo đều bằng không nên tổng có phương sai $n\sigma^2$, và nhân với hằng số $c=1/n$ làm phương sai chia cho $n^2$. Vì vậy trung bình cộng $\bar X_n=\frac1n\sum_{i=1}^n X_i$ có phương sai

<!--en:863fd8b9-->
Lấy trung bình $n$ mẫu độc lập giúp chia phương sai cho $n$ và chia độ lệch chuẩn cho $\sqrt n$: muốn giảm một nửa sai số điển hình, bạn cần số lượng mẫu gấp bốn lần. Quy luật tỷ lệ $\sigma/\sqrt n$ này là nền tảng của mọi ước lượng *Monte Carlo*, nơi trung bình của các mẫu mô phỏng đứng thay cho kỳ vọng lý thuyết (:numref:`subsec_mdl-monte-carlo`). Đối với phi tiêu của ta, khoảng cách trung bình qua $n$ lần ném độc lập có phương sai $1/(18n)$, nên chỉ cần $556$ lần ném là đủ kéo độ lệch chuẩn xuống mức $0.01$. Lưu ý rằng tốc độ $\sigma/\sqrt n$ đòi hỏi phương sai hữu hạn. Bản thân *luật số lớn* – phát biểu rằng $\bar X_n$ hội tụ về kỳ vọng – chỉ đòi hỏi kỳ vọng hữu hạn (:numref:`sec_mdl-statistics`). Phân phối Cauchy không có cả hai đại lượng này, và trung bình cộng các mẫu rút từ nó không bao giờ ổn định dù $n$ lớn tới đâu.

<!--en:41986c8e-->
### Tương quan

<!--en:e20db842-->
Hiệp phương sai $4\theta-2$ trong ví dụ bốn ô của ta được xem là lớn hay nhỏ còn tùy thuộc vào đơn vị đo của $X$ và $Y$. Để gạt bỏ đơn vị đo, ta chia cho hai độ lệch chuẩn vốn mang đúng cùng đơn vị đó. *Hệ số tương quan* (correlation coefficient) là

<!--en:ede3a592-->
:numref:`sec_prob` đã nêu rằng $\rho$ luôn nằm giữa $-1$ và $1$. Hãy chứng minh cận đó và chỉ rõ khi nào dấu bằng xảy ra.

<!--en:f64523fb-->
**Mệnh đề (cận của hệ số tương quan).** *Với mọi cặp $X,Y$ có phương sai hữu hạn và khác không, ta luôn có $-1\le\rho(X,Y)\le 1$. Dấu bằng xảy ra khi và chỉ khi $Y=cX+d$ với xác suất bằng một ứng với các hằng số $c\ne0$ và $d$, trong đó $\rho=1$ khi $c>0$ và $\rho=-1$ khi $c<0$.*

<!--en:a6e1aa68-->
**Chứng minh.** Phương sai không bao giờ âm, nên $\textrm{Var}(tX+Y)\ge 0$ với mọi số thực $t$. Áp dụng quy tắc phương sai của một tổng và quy tắc co giãn affine biến bất đẳng thức này thành một tam thức bậc hai theo $t$,

<!--en:b48674cd-->
Một tam thức bậc hai có hệ số bậc cao nhất dương mà không bao giờ nhận giá trị âm chỉ có thể có tối đa một nghiệm thực, nên biệt thức của nó phải không dương:

<!--en:537f55d7-->
Chia cả hai vế cho $\sigma_X^2\sigma_Y^2$ cho ta $\rho^2\le 1$. Nếu $\rho^2=1$, biệt thức bằng không và tam thức bậc hai có nghiệm kép $t^\star$ thỏa mãn $\textrm{Var}(t^\star X+Y)=0$. Một biến ngẫu nhiên có phương sai bằng không là hằng số với xác suất bằng một, nên $Y=-t^\star X+d$ với xác suất bằng một, đồng thời $t^\star\ne0$ vì $\textrm{Var}(Y)>0$. Ngược lại, nếu $Y=cX+d$ với $c\ne0$ thì $\textrm{Cov}(X,Y)=c\,\textrm{Var}(X)$ và $\sigma_Y=|c|\sigma_X$, suy ra $\rho=c/|c|=\pm1$. $\blacksquare$

<!--en:527cc035-->
Hệ số tương quan đo mức độ bám chặt của $X$ và $Y$ quanh một đường thẳng cùng với dấu của hệ số góc đường thẳng đó, nhưng bỏ qua độ lớn của hệ số góc: cả $Y=0.5X$ lẫn $Y=2X$ đều có $\rho=1$. Trong ví dụ bốn ô, $\sigma_X=1$ và $\sigma_Y=2$, nên $\rho=(4\theta-2)/2=2\theta-1$, quét từ $-1$ sang $1$ khi $\theta$ chạy từ $0$ đến $1$. :numref:`fig_mdl-prob-correlation` làm nổi bật hai điểm mù của $\rho$: hai đám mây điểm có cùng hệ số tương quan nhưng khác hệ số góc, và một đám mây nằm trên đường parabol có tương quan bằng không.

<!--en:e110444f-->
![Hệ số tương quan đo độ khít và dấu của quan hệ tuyến tính chứ không đo độ dốc: (a) và (b) có cùng $\rho\approx0.9$ ở hai hệ số góc $0.5$ và $2$. Nó cũng bỏ sót quan hệ phi tuyến: ở (c), $Y$ là hàm xác định của $X$ nhưng $\rho\approx0$.](../img/mdl-prob-correlation.svg)

<!--en:0a865223-->
Hãy để ý rằng phép chứng minh trên chính là chứng minh kinh điển của bất đẳng thức Cauchy–Schwarz $|\mathbf u^\top\mathbf v|\le\|\mathbf u\|\,\|\mathbf v\|$, và đây không phải sự trùng hợp: hệ số tương quan theo đúng nghĩa đen là một giá trị cosin. Trên không gian các biến ngẫu nhiên có kỳ vọng bằng không và phương sai hữu hạn, kỳ vọng của tích đóng vai trò một tích vô hướng (xem hai biến là đồng nhất khi chúng bằng nhau với xác suất một). Với hai biến đã quy tâm $\tilde X$ và $\tilde Y$, tích vô hướng này là $\langle \tilde X,\tilde Y\rangle=\mathbb{E}[\tilde X\tilde Y]=\textrm{Cov}(X,Y)$, độ dài cảm sinh là độ lệch chuẩn $\|\tilde X\|=\sqrt{\mathbb{E}[\tilde X^2]}=\sigma_X$, và hệ số tương quan chính là cosin $\langle \tilde X,\tilde Y\rangle/(\|\tilde X\|\,\|\tilde Y\|)$. Về mặt hình học, hai biến không tương quan thì trực giao với nhau, còn $\rho=\pm1$ có nghĩa là chúng song song.

<!--en:886db974-->
### Ma trận hiệp phương sai

<!--en:b0501049-->
Khi theo dõi $n$ biến cùng một lúc, cứ mỗi cặp biến lại có một hiệp phương sai, và cách sắp xếp tự nhiên nhất là đặt chúng vào một ma trận. Với vector ngẫu nhiên $\mathbf X=(X_1,\ldots,X_n)^\top$ có kỳ vọng $\boldsymbol\mu$, *ma trận hiệp phương sai* (covariance matrix) là kỳ vọng tích ngoài của vector độ lệch với chính nó,

<!--en:36a0bb8b-->
Đường chéo của nó chứa các phương sai riêng lẻ, còn các phần tử ngoài đường chéo chứa hiệp phương sai của từng cặp biến. Vì $\textrm{Cov}(X_i,X_j)=\textrm{Cov}(X_j,X_i)$ nên ma trận này đối xứng. Nó cũng bán xác định dương: với mọi vector cố định $\mathbf a$, phép chiếu vô hướng $\mathbf a^\top\mathbf X=\sum_i a_iX_i$ có độ lệch $\mathbf a^\top(\mathbf X-\boldsymbol\mu)$, do đó

<!--en:3eb12e1b-->
Diễn đạt bằng lời, dạng toàn phương $\mathbf a^\top\boldsymbol\Sigma\,\mathbf a$ đơn giản là phương sai của dữ liệu khi chiếu lên phương $\mathbf a$, mà phương sai thì không bao giờ âm. Đối với chiếc phi tiêu, $\boldsymbol\Sigma=\operatorname{diag}(\tfrac14,\tfrac14)$: hai tọa độ của nó không tương quan và có độ phân tán ngang nhau. Ở các phần sau của cuốn sách, các vector riêng của $\boldsymbol\Sigma$ sẽ xuất hiện trở lại với tư cách các phương của phép phân tích thành phần chính (:numref:`sec_mdl-svd-low-rank`) và các trục của đường đồng mức elip trong phân phối Gauss đa biến (:numref:`sec_mdl-distributions`).

<!--en:e6e593f6-->
## Phép biến đổi biến ngẫu nhiên

<!--en:9f747979-->
Học máy biến đổi các biến ngẫu nhiên liên tục: hàm kích hoạt tác động lên giá trị tiền kích hoạt, bộ lấy mẫu uốn nắn nhiễu đều và dòng chuẩn hóa uốn một phân phối Gauss đơn giản thành phân phối dữ liệu phức tạp. Nếu $X$ có hàm mật độ đã biết và ta đặt $Y=g(X)$, hàm mật độ của $Y$ là gì?

<!--en:f2fd984e-->
### Quy tắc một chiều

<!--en:70961cd6-->
Phán đoán đầu tiên bạn có thể thử là $p_Y(y)=p_X(g^{-1}(y))$, nhưng công thức này sai và chiếc phi tiêu của ta đã cho thấy lý do. Khoảng cách tới tâm của nó có thể sinh từ $R=\sqrt U$ với $U$ có phân phối đều trên $[0,1]$, thế nhưng ánh xạ này lại biến mật độ phẳng của $U$ thành mật độ dốc $2r$. Nguyên nhân là thứ được bảo toàn qua phép biến đổi là khối lượng xác suất chứ không phải độ cao của hàm mật độ. Một đoạn hẹp có bề rộng $\Delta x$ quanh $x$ mang xác suất xấp xỉ $p_X(x)\,\Delta x$, và ánh xạ $g$ đưa nó thành đoạn có bề rộng xấp xỉ $\Delta y=|g'(x)|\,\Delta x$ quanh $y=g(x)$ buộc phải mang cùng lượng xác suất đó:

<!--en:2737084e-->
Ở bất cứ nơi nào $g$ kéo giãn trục số, cùng một lượng xác suất bị trải rộng trên đoạn dài hơn nên mật độ phải mỏng đi theo hệ số kéo giãn $|g'(x)|$; ngược lại ở nơi $g$ nén trục số lại, mật độ phải dâng cao lên. :numref:`fig_mdl-prob-change-of-variables` minh họa hai dải có diện tích bằng nhau này cho $Y=e^X$.

<!--en:179dff8f-->
![Đổi biến số. Một đoạn có bề rộng $\Delta x$ dưới $p_X$ (dưới) được ánh xạ qua $g$ thành đoạn có bề rộng $\Delta y=g'(x)\,\Delta x$ dưới $p_Y$ (trái). Hai phần diện tích tô bóng biểu diễn cùng một xác suất, do đó ở nơi $g$ kéo giãn ($\Delta y>\Delta x$), mật độ $p_Y$ phải thấp hơn theo thừa số $|g'(x)|$. Ở đây $X\sim\mathcal N(0,1)$ và $Y=e^X$.](../img/mdl-prob-change-of-variables.svg)

<!--en:08601335-->
**Mệnh đề (đổi biến số trong không gian một chiều).** *Giả sử $X$ có hàm mật độ $p_X$ liên tục trên một khoảng mở $I$ thỏa $P(X\in I)=1$, và $g:I\to\mathbb{R}$ khả vi liên tục với $g'\ne0$ trên $I$ sao cho $g$ đơn điệu ngặt và song ánh. Khi đó $Y=g(X)$ có hàm mật độ*

<!--en:c5c32fc8-->
*trên khoảng $g(I)$ và bằng $0$ ở bên ngoài khoảng đó.*

<!--en:bdb7ea7b-->
**Chứng minh.** Trước hết giả sử $g$ đồng biến. Khi đó $g(X)\le y$ xảy ra khi và chỉ khi $X\le g^{-1}(y)$, nên các hàm phân phối tích lũy thỏa mãn $F_Y(y)=F_X(g^{-1}(y))$ với $y\in g(I)$. Lấy đạo hàm theo quy tắc hàm hợp kết hợp $F_X' = p_X$ (:numref:`sec_mdl-random_variables`) cho ta $p_Y(y)=p_X(g^{-1}(y))\,\frac{dg^{-1}}{dy}(y)$. Ngược lại nếu $g$ nghịch biến thì $g(X)\le y$ xảy ra khi $X\ge g^{-1}(y)$, nên $F_Y(y)=1-F_X(g^{-1}(y))$. Đạo hàm của biểu thức này sinh thêm một dấu trừ vừa khéo triệt tiêu dấu âm của $dg^{-1}/dy$; lấy giá trị tuyệt đối sẽ bao quát cả hai trường hợp cùng lúc. Trong cả hai trường hợp, $F_Y$ đều khả vi liên tục trên $g(I)$ – miền mang toàn bộ xác suất – nên theo định lý cơ bản của giải tích, đạo hàm của nó là hàm mật độ của $Y$. $\blacksquare$

<!--en:93dc33ff-->
Diễn đạt bằng lời, mật độ mới tại $y$ bằng mật độ cũ tính tại điểm ánh xạ tới $y$ nhân với hệ số nén cục bộ của ánh xạ ngược. Vì $dg^{-1}/dy=1/g'(x)$ tại $x=g^{-1}(y)$, đây chính xác là thừa số $1/|g'(x)|$ ta đã thu được từ lập luận kéo giãn ở trên.

<!--en:8eecd991-->
Lấy mẫu biến đổi ngược chính là một phép đổi biến và quy tắc trên lập tức khôi phục lại mật độ khoảng cách của phi tiêu từ bộ lấy mẫu của nó. Chọn $X=U$ phân phối đều trên $I=(0,1)$ và $g(u)=\sqrt u$, suy ra $g^{-1}(r)=r^2$ và $|dg^{-1}/dr|=2r$. Khi đó :eqref:`eq_mdl-cov_density_1d` cho $p_R(r)=1\cdot 2r$, đúng bằng hàm mật độ khoảng cách của phi tiêu.

<!--en:0c493b73-->
Khi $g$ không phải là ánh xạ một–một, nhiều điểm đầu vào có thể cùng ánh xạ tới một đầu ra $y$ và đóng góp xác suất của chúng đơn giản là cộng lại với nhau:

<!--en:a4578f88-->
với những giá trị $y$ có hữu hạn tạo ảnh mà mỗi tạo ảnh đều thỏa $g'(x)\ne0$. Với $Y=X^2$ và $y>0$, hai tạo ảnh $\pm\sqrt y$ đều có $|g'|=2\sqrt y$, nên $p_Y(y)=[p_X(\sqrt y)+p_X(-\sqrt y)]/(2\sqrt y)$. Giả thiết $g'\ne0$ thực sự đóng vai trò sống còn. Hàm kích hoạt ReLU có $g'=0$ trên toàn bộ nửa trục âm $(-\infty,0)$, dồn toàn bộ khối lượng xác suất đó vào điểm duy nhất $0$ và tạo ra một nguyên tử điểm thay vì một hàm mật độ thuần túy (bài tập :exref:`ex_mdl-random-variables-rectified-gaussian`).

<!--en:de8b3d37-->
Xét một ví dụ tính cụ thể: cho $X\sim\mathcal N(0,1)$ có mật độ chuẩn tắc $p_X(x)=e^{-x^2/2}/\sqrt{2\pi}$ và đặt $Y=e^X$. Ở đây $g^{-1}(y)=\log y$ và $|dg^{-1}/dy|=1/y$ với $y>0$, nên quy tắc đổi biến cho ra mật độ *log-chuẩn* (log-normal):

<!--en:d034beba-->
Thừa số đứng đầu $1/y$ là hệ số hiệu chỉnh đổi biến. Cho đạo hàm của $\log p_Y(y)=-\log y-\tfrac12(\log y)^2+\textrm{const}$ bằng không sẽ thu được $\log y=-1$, nghĩa là hàm mật độ thực đạt đỉnh tại $y=e^{-1}\approx0.368$. Ngược lại, cách thay ngây thơ $p_X(\log y)$ đặt đỉnh tại $y=1$ và thậm chí không phải một hàm mật độ hợp lệ: đổi biến $y=e^x$ cho thấy tổng diện tích của nó bằng $\int p_X(x)\,e^x\,dx=\mathbb{E}[e^X]=e^{1/2}\approx1.65$ (tách bình phương đủ cho $x-x^2/2=\tfrac12-\tfrac12(x-1)^2$).

<!--en:c2636c59-->
Cùng phép tính đó cho ta mọi mômen $\mathbb{E}[Y^k]=\mathbb{E}[e^{kX}]=e^{k^2/2}$ đều hữu hạn. Dù vậy, phần đuôi trên $P(Y>t)=P(X>\log t)$ lại suy giảm chậm hơn bất kỳ hàm mũ nào theo $t$. Do đó phân phối log-chuẩn là phân phối đuôi nặng, nhưng khác với phân phối Cauchy ở chỗ nó vẫn có mômen hữu hạn ở mọi bậc.

<!--en:1320db2a-->
Ta hãy vẽ biểu đồ tần suất của $10^5$ mẫu $e^X$ bên cạnh hai đường cong ứng viên. Ta đã biết đường cong ngây thơ bao phủ dư mất $0.65$ đơn vị diện tích; trước khi nhìn vào hình, bạn hãy thử đoán xem phần diện tích dư đó nằm ở đâu.

<!--en:329a728b-->
Biểu đồ tần suất bám sát mật độ log-chuẩn trong phạm vi nhiễu lấy mẫu, với đỉnh nằm lệch hẳn sang bên trái mốc $y=1$, gần $e^{-1}$. Đường cong ngây thơ đặt đỉnh sai vị trí: vì nó bằng mật độ thực nhân với $y$ nên nó nằm thấp hơn dữ liệu khi $y<1$ và vọt lên cao hơn dữ liệu khi $y>1$ theo một hệ số ngày càng lớn khi đi sâu vào phần đuôi.

<!--en:79b80949-->
### Quy tắc đa biến

<!--en:81674f5d-->
Trong không gian nhiều chiều, phép biến đổi kéo giãn diện tích và thể tích thay vì độ dài nên hệ số kéo giãn trở thành một định thức. Bắt đầu từ trường hợp đơn giản nhất là ánh xạ tuyến tính $\mathbf Y=\mathbf A\mathbf X$ với $\mathbf A=\operatorname{diag}(2,3)$. Ánh xạ này biến hình vuông đơn vị thành hình chữ nhật kích thước $2\times3$ có diện tích $6=\det\mathbf A$. Vì hình chữ nhật phải mang cùng xác suất với hình vuông ban đầu nên mật độ của $\mathbf Y$ phải bằng một phần sáu mật độ của $\mathbf X$ tại điểm tương ứng: $p_{\mathbf Y}(\mathbf y)=p_{\mathbf X}(\mathbf A^{-1}\mathbf y)/6$.

<!--en:38bbf485-->
Với ánh xạ phi tuyến, độ kéo giãn cục bộ thay đổi tùy theo từng điểm và định lý đổi biến cho tích phân bội sẽ xử lý chính xác điều đó (:numref:`sec_mdl-integral_calculus`). Giả sử $g$ là song ánh khả vi liên tục giữa hai miền của $\mathbb{R}^n$ có ánh xạ ngược cũng khả vi liên tục, và ký hiệu $J_{g^{-1}}$ là ma trận Jacobi gồm các đạo hàm riêng của ánh xạ ngược. Về mặt cục bộ, $g^{-1}$ co giãn thể tích theo tỷ lệ $|\det J_{g^{-1}}|$, nên phép thế $\mathbf x=g^{-1}(\mathbf y)$ trong tích phân trên tạo ảnh của miền $\mathcal D$ cho ta

<!--en:01b39b8d-->
Bây giờ đặt $\mathbf Y=g(\mathbf X)$. Biến cố $\mathbf Y\in\mathcal D$ trùng với biến cố $\mathbf X\in g^{-1}(\mathcal D)$, nên áp dụng định lý trên với $f=p_{\mathbf X}$ thu được

<!--en:922bb96c-->
Biểu thức dưới dấu tích phân ở vế phải do đó chính là hàm mật độ của $\mathbf Y$:

<!--en:72f6d9cf-->
Dòng thứ hai sử dụng đẳng thức $J_{g^{-1}}(\mathbf y)=J_g(\mathbf x)^{-1}$. Đưa một mẫu đi qua ánh xạ $g$ đơn giản là trừ đi logarit của độ giãn thể tích cục bộ khỏi log mật độ của nó. Vì $\log|\det(J_2 J_1)| = \log|\det J_1| + \log|\det J_2|$, hợp của nhiều ánh xạ sẽ trừ đi tổng các log-định thức tương ứng. Đây chính là cơ chế giúp *dòng chuẩn hóa* (normalizing flow) tính hàm hợp lý chính xác: xếp chồng các tầng khả nghịch có log-định thức rẻ để tính toán :cite:`rezende2015variational`, và :numref:`sec_mdl-continuous-normalizing-flows` xây dựng một mô hình như thế với các tầng là từng bước của một phương trình vi phân. Bài tập :exref:`ex_mdl-random-variables-affine-coupling` lập trình từ đầu một tầng ghép nối.

<!--en:7014b062-->
Chiếc phi tiêu mang đến minh họa cuối cùng. Hãy mô tả vị trí của nó trong tọa độ cực gồm khoảng cách $R$ và góc $\Theta$ qua phép đặt $(x,y)=(r\cos\theta,r\sin\theta)$. Định thức Jacobi của ánh xạ từ $(r,\theta)$ sang $(x,y)$ là $\cos\theta\cdot r\cos\theta-(-r\sin\theta)\sin\theta=r$, nên quy tắc nhiều chiều cho ra

<!--en:592f35e2-->
Mật độ đồng thời tách thành tích hết sức gọn gàng. Góc $\Theta$ phân phối đều trên $[0,2\pi)$, khoảng cách $R$ một lần nữa khôi phục lại mật độ $2r$ (lần này rút thẳng từ định thức Jacobi), và hai biến ngẫu nhiên độc lập với nhau. Trong tọa độ Descartes, hai tọa độ $X$ và $Y$ của phi tiêu phụ thuộc lẫn nhau; nhưng trong hệ tọa độ phù hợp, vẫn chiếc phi tiêu đó lại được mô tả bởi hai biến độc lập.

<!--en:94f299eb-->
Mục này còn để ngỏ một câu hỏi trung tâm về trung bình mẫu. Hiện ta đã biết trung bình của $n$ lần rút mẫu độc lập có phương sai $\sigma^2/n$ :eqref:`eq_mdl-var_mean`, nhưng chưa biết phân phối của nó có hình dạng ra sao. Bất đẳng thức Chebyshev (:numref:`sec_mdl-random_variables`) chuyển phương sai đó thành cận $\sigma^2/(n\epsilon^2)$ chặn xác suất trung bình lệch từ $\epsilon$ trở lên, tuy nhiên với các mẫu bị chặn hoặc tuân theo phân phối Gauss thì cận này quá bi quan: xác suất sai lệch thực sự giảm nhanh theo hàm mũ của $n$. Ta sẽ xác định phân phối mà trung bình mẫu tiến tới trong :numref:`subsec_mdl-gaussian-clt` và thiết lập tốc độ suy giảm hàm mũ trong :numref:`sec_mdl-concentration-generalization`. Trước khi giải quyết hai câu hỏi đó, ta cần một danh mục các phân phối phong phú hơn là chỉ riêng chiếc phi tiêu.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:7fb01995-->
Mật độ biên thu được bằng cách lấy tích phân khử đi các biến không cần tới, còn mật độ có điều kiện thu được bằng cách cắt mật độ đồng thời dọc theo một dải hẹp rồi chuẩn hóa lại. Kỳ vọng có điều kiện là bộ dự đoán tối ưu theo sai số bình phương, và luật phương sai toàn phần tách phương sai của một biến thành phần được giải thích bởi biến điều kiện và phần không thể giải thích được. Hiệp phương sai và tương quan đo mối liên hệ tuyến tính chứ không đo sự phụ thuộc tổng quát, còn việc lấy trung bình $n$ mẫu rút độc lập có phương sai hữu hạn giúp giảm phương sai xuống $\sigma^2/n$. Qua một ánh xạ trơn khả nghịch, hàm mật độ được chia cho hệ số giãn thể tích cục bộ bằng giá trị tuyệt đối của định thức Jacobi. Ví dụ chiếc phi tiêu gắn kết toàn bộ những ý tưởng trên: hai tọa độ Descartes của nó phụ thuộc nhưng không tương quan, trong khi ở hệ tọa độ cực chúng trở thành hai biến ngẫu nhiên độc lập.

<!--en:2294243a-->
## Bài tập

<!--en:6d404002-->
1. **Không tương quan nhưng phụ thuộc.** Phép làm trắng dữ liệu, chẳng hạn dùng các
   thành phần chính của :numref:`sec_mdl-svd-low-rank`, biến các tọa độ trở nên
   không tương quan. Cặp biến dưới đây có từng tọa độ tuân theo phân phối Gauss
   và hiệp phương sai bằng không. Cho $X \sim \mathcal{N}(0, 1)$, gọi $S$ là dấu ngẫu nhiên
   độc lập với $X$ thỏa $P(S = 1) = P(S = -1) = \tfrac12$, và đặt
   $Y = SX$.
    1. Hãy chứng minh rằng $Y \sim \mathcal{N}(0, 1)$ bằng cách tính hàm phân phối tích lũy của nó, đồng thời chứng minh
       rằng $\textrm{Cov}(X, Y) = 0$.
    1. Hãy so sánh $P(|X| \le 1, |Y| \le 1)$ với
       $P(|X| \le 1)\,P(|Y| \le 1)$. Hai biến $X$ và $Y$ có độc lập không?
    1. Hãy chứng minh rằng $X + Y$ có một nguyên tử xác suất tại $0$, do đó $X + Y$ không tuân theo
       phân phối Gauss. Với xác suất bằng 1, điểm $(X, Y)$ nằm trên một trong
       hai đường thẳng $y = \pm x$, mà tích phân kép trên một đường thẳng thì bằng không
       vì đường thẳng không có diện tích. Hãy kết luận rằng cặp $(X, Y)$ không có
       hàm mật độ đồng thời mặc dù từng tọa độ riêng lẻ đều có mật độ.
   :exlabel:`ex_mdl-random-variables-uncorrelated-dependent`

<!--en:75527cf1-->
1. **Lấy trung bình các ước lượng có tương quan.** Bài học đã thiết lập
   $\textrm{Var}(\bar X_n) = \sigma^2/n$ cho các lần rút mẫu độc lập. Trung bình của
   các ước lượng phụ thuộc vận hành theo cách khác.
    1. Giả sử $Y_1, \ldots, Y_n$ đều có phương sai $\sigma^2$ với hệ số
       tương quan $\rho$ giữa mọi cặp, giống như dự đoán của $n$
       thành viên trong một tổ hợp mô hình cùng huấn luyện trên một tập dữ liệu. Hãy chứng minh rằng

       $$\textrm{Var}\Bigl(\frac1n\sum_{i=1}^n Y_i\Bigr) = \sigma^2\Bigl(\rho + \frac{1-\rho}{n}\Bigr).$$

       Phép lấy trung bình đạt được điều gì khi $n \to \infty$?
    1. Hãy dùng tính chất $\mathbf{a}^\top \boldsymbol\Sigma\, \mathbf{a} \ge 0$ của
       ma trận hiệp phương sai $\boldsymbol\Sigma$ của $Y_1, \ldots, Y_n$ để chứng minh
       rằng $\rho \ge -1/(n-1)$. Hãy chỉ ra một hệ biến ngẫu nhiên đạt đúng dấu bằng của cận này.
   :exlabel:`ex_mdl-random-variables-using-textrmvar-x-y`

<!--en:82ac0693-->
1. [code] **Hàm sigmoid của một biến Gauss.** Cho $X \sim \mathcal{N}(0, s^2)$ là
   giá trị tiền kích hoạt của một nút sigmoid, và đặt
   $Y = \operatorname{sigmoid}(X)$ có hàm ngược là
   $\operatorname{logit}(y) = \log\bigl(y/(1-y)\bigr)$.
    1. Hãy dùng :eqref:`eq_mdl-cov_density_1d` để tìm hàm mật độ $p_Y$ trên khoảng
       $(0, 1)$.
    1. Với những giá trị $s$ nào thì $y = \tfrac12$ là điểm cực tiểu địa phương của $p_Y$? Viết
       $\log p_Y$ dưới dạng hàm theo $z = \operatorname{logit}(y)$ sẽ giúp đơn giản hóa
       phép tính.
    1. Hãy chỉnh sửa ô mã `#random-variables-change-of-variables` để so sánh
       biểu đồ tần suất của $Y$ với $p_Y$ ứng với $s \in \{1, \sqrt{2}, 3\}$. Hình dạng
       biểu đồ tần suất tại $s = 3$ ngụ ý điều gì cho đạo hàm
       $\operatorname{sigmoid}'(X) = Y(1 - Y)$ – nơi lan truyền ngược
       truyền gradient đi qua các nút này?
   :exlabel:`ex_mdl-random-variables-sigmoid-gaussian`

<!--en:bcd94d31-->
1. **Phương sai giải thích được.** ● Một mô hình hồi quy $h$ dự đoán mục tiêu $X$
   từ đầu vào $Y$. Tỷ lệ phương sai mà mô hình giải thích được là
   $R^2 = 1 - \mathbb{E}\bigl[(X - h(Y))^2\bigr]/\textrm{Var}(X)$.
    1. Hãy dùng :eqref:`eq_mdl-best_predictor` và luật phương sai toàn phần
       :eqref:`eq_mdl-tower` để chứng minh rằng mọi bộ dự đoán đều thỏa mãn
       $R^2 \le \textrm{Var}\bigl(\mathbb{E}[X \mid Y]\bigr)/\textrm{Var}(X)$.
       Hãy tính giá trị trần này cho mô hình hỗn hợp hai thành phần trong bài khi
       dự đoán $X$ từ nhãn $Z$, và cho chiếc phi tiêu khi dự đoán $X$
       từ $Y$.
    1. Khi biết đầu vào, mục tiêu nhận giá trị $-1$ hoặc $+1$ với xác suất
       mỗi bên là $\tfrac12$. Dự đoán nào cực tiểu hóa sai số bình phương
       kỳ vọng, và mục tiêu thực sự nhận giá trị dự đoán đó thường xuyên tới mức nào? Những
       dự đoán nào cực tiểu hóa sai số tuyệt đối kỳ vọng
       $\mathbb{E}\bigl[|X - h(Y)|\bigr]$?
   :exlabel:`ex_mdl-random-variables-best-predictor`

<!--en:c4dd321f-->
1. [code] **Tầng ghép nối affine và phép biến đổi Box–Muller.** ● Dòng chuẩn hóa
   xếp chồng các ánh xạ khả nghịch có log-định thức trong
   :eqref:`eq_mdl-cov_density` rẻ để tính toán. Tầng ghép nối affine
   của RealNVP :cite:`dinh2017density` ánh xạ $\mathbf{x} \in
   \mathbb{R}^2$ sang

   $$y_1 = x_1, \qquad y_2 = x_2\, e^{s(x_1)} + t(x_1),$$

   trong đó $s$ và $t$ là hai hàm tùy ý, chẳng hạn các mạng nơ-ron
   nhỏ.
    1. Hãy viết ánh xạ ngược và ma trận Jacobi $J_g(\mathbf{x})$. Hãy chứng minh
       rằng $\log|\det J_g(\mathbf{x})| = s(x_1)$ bất kể $s$
       và $t$ phức tạp tới mức nào.
    1. Cho $X_1$ và $X_2$ là hai biến chuẩn tắc độc lập, đồng thời
       chọn $s(x_1) = \tanh(x_1)$ và $t(x_1) = x_1^2/2$. Hãy dùng
       :eqref:`eq_mdl-cov_density` để viết $\log p_{\mathbf{Y}}(\mathbf{y})$
       ở dạng đóng. Bằng NumPy, hãy tính $p_{\mathbf{Y}}$ trên lưới phủ miền
       $[-6, 6] \times [-12, 24]$ với bước lưới $0.02$ và kiểm tra xem
       tổng Riemann của nó có xấp xỉ $1$ hay không. Hãy đối chiếu log-định thức với
       định thức của ma trận Jacobi tính bằng sai phân hữu hạn tại vài điểm ngẫu nhiên.
    1. Tọa độ thứ nhất đi xuyên qua tầng mà không đổi. Phân phối
       của $Y_1$ là gì bất kể $s$ và $t$ ra sao? Tầng ghép nối thứ hai
       phải được bố trí như thế nào để ánh xạ hợp có thể làm thay đổi cả hai
       phân phối biên, và log-định thức của ánh xạ hợp bằng bao nhiêu?
    1. Luồng biến đổi cũng có thể đi từ nhiễu đều sang phân phối Gauss. Cho $U_1, U_2$
       độc lập và phân phối đều trên $(0, 1)$, đặt
       $R = \sqrt{-2\log U_1}$, $\Theta = 2\pi U_2$ và
       $(Z_1, Z_2) = (R\cos\Theta, R\sin\Theta)$. Hãy tìm mật độ của $R$
       bằng quy tắc một chiều, sau đó tìm mật độ đồng thời của
       $(R, \Theta)$, rồi đổi sang tọa độ Descartes bằng định thức Jacobi tọa độ cực
       trong bài để chứng minh rằng $Z_1$ và $Z_2$ là hai biến chuẩn tắc
       độc lập. Đây là phương pháp Box–Muller. Hãy kiểm tra
       trên $10^5$ mẫu rằng ma trận hiệp phương sai mẫu của
       $(Z_1, Z_2)$ xấp xỉ ma trận đơn vị.
   :exlabel:`ex_mdl-random-variables-affine-coupling`

<!--en:b526d670-->
[Thảo luận](https://d2l.discourse.group/t/36880)

<!--en:15cc7cd3-->
Phân phối đồng thời và biến đổi biến: lấy điều kiện, hiệp phương sai và định thức Jacobi<br>**mật độ đồng thời và mật độ biên · cắt lát có điều kiện · luật Eve · bộ dự đoán MSE tối ưu · hiệp phương sai và tương quan · đổi biến Jacobi**

<!--en:b0049432-->
::: {.slide title="Phụ thuộc, khả năng dự đoán và tương quan khác nhau"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:4338afb3-->
- **Phụ thuộc ($p_{X,Y} \ne p_X p_Y$):** Trên hình tròn đơn vị, quan sát thấy $Y = 0.9$ giới hạn $|X| \le \sqrt{1 - 0.9^2} \approx 0.44$.

<!--en:fcc63a7c-->
- **Không dự đoán được về kỳ vọng ($\mathbb{E}[X \mid Y = y] = 0$):** Mọi dây cung ngang đều đối xứng qua $0$, nên biết $Y$ chỉ thu hẹp miền giá trị của $X$ mà không làm dịch tâm.

<!--en:3d6cf199-->
- **Không tương quan ($\mathrm{Cov}(X, Y) = 0$):** Tính độc lập suy ra $\mathbb{E}[X \mid Y] = \mathbb{E}[X]$, từ đó suy ra $\mathrm{Cov}(X, Y) = 0$, nhưng **không chiều mũi tên nào đảo ngược được**.

<!--en:4e7f515e-->
::: {.slide title="Mật độ đồng thời: xác suất trên đơn vị diện tích"}

<!--en:4bdfe6fd-->
[Mật độ nhiều biến]{.kicker}

<!--en:4e19c66b-->
- **Mật độ đồng thời của phi tiêu:** Nhận hằng số $p_{X,Y}(x, y) = 1/\pi$ bên trong hình tròn đơn vị $x^2 + y^2 \le 1$ (diện tích $\pi$) và bằng $0$ ở bên ngoài.

<!--en:6ad82b1b-->
- **Vì sao phẳng $\ne$ tách tích:** Dù $1/\pi$ là hằng số bên trong hình tròn, hàm chỉ báo miền giá tròn $\mathbf{1}_{x^2 + y^2 \le 1}$ không thể tách thành $a(x)\,b(y)$.

<!--en:ce9d4ca6-->
::: {.slide title="Mật độ biên: lấy tích phân khử biến"}

<!--en:ba44c9fe-->
[Quy tắc tổng cho hàm mật độ liên tục]{.kicker}

<!--en:b927876b-->
- Để khôi phục mật độ của riêng $X$, lấy tổng xác suất các hình vuông nhỏ $\epsilon^2 p_{X,Y}(x, \epsilon i)$ dọc theo dải đứng tại $x$ rồi giản ước $\epsilon$:
  $$p_X(x) = \int_{-\infty}^{\infty} p_{X,Y}(x, y)\,dy$$

<!--en:b2ccc0a9-->
- **Mật độ biên của phi tiêu là nửa đường tròn:** Tại hoành độ $x \in [-1, 1]$, dải dọc cắt qua hình tròn từ $y = -\sqrt{1-x^2}$ đến $+\sqrt{1-x^2}$:
  $$p_X(x) = \int_{-\sqrt{1-x^2}}^{\sqrt{1-x^2}} \frac{1}{\pi}\,dy = \frac{2}{\pi}\sqrt{1 - x^2}$$

<!--en:e232389e-->
- Mật độ đồng thời phẳng sinh ra mật độ biên cong vì các dây cung đi qua tâm dài hơn các dây cung nằm gần vành.

<!--en:dffbbf46-->
::: {.slide title="Mật độ có điều kiện: cắt lát và chuẩn hóa lại"}

<!--en:fa630499-->
[Lấy điều kiện trên các biến cố có xác suất bằng không]{.kicker}

<!--en:98d4d46c-->
- Vì $P(Y = y) = 0$, công thức rời rạc $P(X, Y)/P(Y)$ chia số không cho số không. Lấy điều kiện trên dải mảnh $Y \in [y, y+\epsilon]$ rồi cho $\epsilon \downarrow 0$ thu được **mật độ có điều kiện**:
  $$p_{X \mid Y}(x \mid y) = \frac{p_{X,Y}(x, y)}{p_Y(y)} \quad \text{for } p_Y(y) > 0$$

<!--en:78b7673a-->
- **Bức tranh hình học:** Cắt mặt mật độ đồng thời $p_{X,Y}$ dọc theo đường ngang $Y = y$ và chia cho diện tích lát cắt $p_Y(y)$ để mặt cắt có tích phân bằng $1$.

<!--en:fe1228dc-->
- **Mật độ có điều kiện của phi tiêu:** Khi biết $Y = y$, $X$ phân phối đều dọc theo dây cung $[-\sqrt{1-y^2}, \sqrt{1-y^2}]$ với mật độ $\frac{1}{2\sqrt{1-y^2}}$.

<!--en:4856a900-->
::: {.slide title="Quy tắc dây chuyền, quy tắc Bayes và tính độc lập"}

<!--en:8597ed3e-->
[Phân tích nhân tử và tổng các biến độc lập]{.kicker}

<!--en:6610dcf4-->
- **Tính độc lập ($X \perp Y$):** Đúng khi và chỉ khi $p_{X,Y}(x, y) = p_X(x)\,p_Y(y)$ (ví dụ $4xy = (2x)(2y)$ trên $[0, 1]^2$, khác với $1/\pi$ trên hình tròn).

<!--en:54e15681-->
- **Tích chập của tổng:** Khi $X \perp Y$, lấy biên của cặp $(X, X+Y)$ cho $p_{X+Y}(s) = \int_{-\infty}^\infty p_X(x)\,p_Y(s - x)\,dx$.

<!--en:bbc37509-->
::: {.slide title="Kỳ vọng có điều kiện và tính chất tháp"}

<!--en:1f4270a2-->
[Lấy trung bình bên trong từng dải]{.kicker}

<!--en:e491b297-->
**Kỳ vọng có điều kiện** $\mathbb{E}[X \mid Y = y]$ là trọng tâm của hàm mật độ có điều kiện trên lát cắt $Y = y$:

<!--en:1e05aa85-->
- **Đưa nhân tử đã biết ra ngoài:** Bên trong dải $Y = y$, mọi hàm $h(Y)$ đều đóng vai trò hằng số:
  $$\mathbb{E}\bigl[h(Y)\,g(X, Y) \mid Y\bigr] = h(Y)\,\mathbb{E}\bigl[g(X, Y) \mid Y\bigr]$$

<!--en:458ec80f-->
- **Luật kỳ vọng toàn phần (tính chất tháp):** Lấy trung bình các trung bình trên từng dải sẽ khôi phục kỳ vọng tổng thể:
  $$\mathbb{E}\bigl[\mathbb{E}[X \mid Y]\bigr] = \int \left(\int x\,p_{X \mid Y}(x \mid y)\,dx\right) p_Y(y)\,dy = \iint x\,p_{X,Y}(x, y)\,dx\,dy = \mathbb{E}[X]$$

<!--en:e9c045fd-->
::: {.slide title="Luật phương sai toàn phần (luật Eve)"}

<!--en:453d5f49-->
[Tách phương sai thành phần trong dải và phần giữa các dải]{.kicker}

<!--en:0b61eb6a-->
- **Phần không giải thích được (trong dải):** $\mathbb{E}[\mathrm{Var}(X \mid Y)] = \mathbb{E}[X^2] - \mathbb{E}[(\mathbb{E}[X \mid Y])^2]$ đo độ phân tán trung bình còn sót lại bên trong từng lát cắt $Y = y$.

<!--en:08cb816c-->
- **Phần giải thích được (giữa các dải):** $\mathrm{Var}(\mathbb{E}[X \mid Y]) = \mathbb{E}[(\mathbb{E}[X \mid Y])^2] - (\mathbb{E}[X])^2$ đo mức độ dịch chuyển của tâm các lát cắt khi $Y$ thay đổi.

<!--en:1c3ad360-->
::: {.slide title="Kỳ vọng có điều kiện tối ưu hóa sai số bình phương"}

<!--en:4c5f8b1e-->
[Nền tảng lý thuyết của hồi quy]{.kicker}

<!--en:97614d92-->
- **Phép tách trực giao:** Viết $X - h(Y) = (X - m(Y)) + (m(Y) - h(Y))$ với $m(Y) = \mathbb{E}[X \mid Y]$, số hạng chéo triệt tiêu trên mọi dải $Y = y$.

<!--en:93be25d7-->
- **Nghiệm cực tiểu MSE duy nhất và trần $R^2$:** Đặt $h(Y) = \mathbb{E}[X \mid Y]$ làm triệt tiêu số hạng thứ hai, giải thích được tối đa tỷ phần $R^2 \le \frac{\mathrm{Var}(\mathbb{E}[X \mid Y])}{\mathrm{Var}(X)}$ trong $\mathrm{Var}(X)$.

<!--en:9c4674c5-->
::: {.slide title="Luật Eve trong thực tế: phi tiêu so với hỗn hợp Gauss"}

<!--en:45d13783-->
[Phân rã phương sai giải tích và thực nghiệm]{.kicker}

<!--en:5516c273-->
- **Phi tiêu trên hình tròn ($0\%$ được giải thích):** Mỗi dây cung ở độ cao $y$ đều đối xứng ($\mathbb{E}[X \mid Y=y] = 0$) với phương sai đều $(1 - y^2)/3$. Vì $\mathbb{E}[Y^2] = \frac{1}{2}\mathbb{E}[R^2] = \frac{1}{4}$:
  $$\mathrm{Var}(X) = \frac{1 - 1/4}{3} + \mathrm{Var}(0) = \frac{1}{4} + 0$$

<!--en:c4671428-->
- **Hỗn hợp hai thành phần ($72\%$ được giải thích):** Nhãn $Z \sim \mathrm{Bernoulli}(0.2)$ chọn giữa $\mathcal{N}(3, 1)$ và $\mathcal{N}(-1, 1)$. Phương sai trong nhóm bằng $1$; phương sai giữa các nhóm bằng $0.2(0.8)(3 - (-1))^2 = 2.56$ (tổng bằng $3.56$).

<!--en:3ea5825c-->
Mô phỏng $10^6$ mẫu hỗn hợp xác nhận luật Eve nghiệm đúng *chính xác tuyệt đối* ngay trên bản thân mẫu thực nghiệm:

<!--en:ca632152-->
::: {.slide title="Hiệp phương sai: đo sự đồng biến tuyến tính"}

<!--en:e1f22bb2-->
[Mômen bậc hai của hai biến]{.kicker}

<!--en:65852c40-->
- **Hiệp phương sai** lấy trung bình tích hai độ lệch so với kỳ vọng tương ứng:
  $$\sigma_{XY} = \mathrm{Cov}(X, Y) = \mathbb{E}\bigl[(X - \mu_X)(Y - \mu_Y)\bigr] = \mathbb{E}[XY] - \mu_X\mu_Y$$

<!--en:fa987398-->
- **Tính song tuyến tính và bất biến tịnh tiến:**
  - $\mathrm{Cov}(X, X) = \mathrm{Var}(X)$
  - $\mathrm{Cov}(cX + d, Y) = c\,\mathrm{Cov}(X, Y)$
  - $\mathrm{Cov}(X + Z, Y) = \mathrm{Cov}(X, Y) + \mathrm{Cov}(Z, Y)$

<!--en:58f9b227-->
- **Nhạy cảm với đơn vị đo:** Đổi $Y$ từ đô la sang xu làm $\mathrm{Cov}(X, Y)$ nhân lên $100$ lần mà không hề làm thay đổi hình dạng đám mây điểm.

<!--en:834f2d65-->
::: {.slide title="Phương sai của tổng và tốc độ Monte Carlo 1/√n"}

<!--en:53d6e699-->
[Vì sao lấy trung bình giúp giảm nhiễu]{.kicker}

<!--en:75c2caf3-->
- **Các mẫu độc lập ($\mathrm{Cov} = 0$):** $\mathrm{Var}(\bar{X}_n) = \sigma^2/n \implies \sigma_{\bar{X}_n} = \sigma/\sqrt{n}$ (muốn giảm một nửa sai số cần số mẫu gấp $4\times$).

<!--en:03b7789d-->
- **Tổ hợp tương quan ($\mathrm{Corr} = \rho$):** $\mathrm{Var}(\bar{Y}_n) = \sigma^2\bigl(\rho + \frac{1-\rho}{n}\bigr) \to \rho\sigma^2$, để lại ngưỡng sàn tương quan không thể khử bỏ.

<!--en:ed0e8d0b-->
::: {.slide title="Hệ số tương quan và hình học cosin"}

<!--en:40a17cbd-->
[Liên kết tuyến tính không phụ thuộc thang đo]{.kicker}

<!--en:b755e695-->
- Chia cho cả hai độ lệch chuẩn giúp loại bỏ đơn vị vật lý để định nghĩa **hệ số tương quan**:
  $$\rho(X, Y) = \frac{\mathrm{Cov}(X, Y)}{\sigma_X \sigma_Y} \in [-1, 1]$$

<!--en:1baac071-->
- **Chứng minh $|\rho| \le 1$ (Cauchy–Schwarz):** Với mọi $t \in \mathbb{R}$,
  $$\mathrm{Var}(tX + Y) = \sigma_X^2 t^2 + 2\,\mathrm{Cov}(X, Y)t + \sigma_Y^2 \ge 0$$
  Tam thức bậc hai không âm có biệt thức $\Delta \le 0$, suy ra $\mathrm{Cov}(X,Y)^2 \le \sigma_X^2\sigma_Y^2$, với $\rho = \pm 1 \iff Y = cX + d$.

<!--en:00325cd2-->
- **Góc nhìn không gian Hilbert:** Dưới tích vô hướng $\langle \tilde{X}, \tilde{Y} \rangle = \mathbb{E}[\tilde{X}\tilde{Y}]$, hệ số tương quan đúng bằng $\cos\angle(\tilde{X}, \tilde{Y})$.

<!--en:9b59911a-->
::: {.slide title="Cạm bẫy: không tương quan không có nghĩa là độc lập"}

<!--en:2ee40c19-->
[Ba phản ví dụ kinh điển]{.kicker}

<!--en:c41a5a9e-->
- **Vì sao $\mathrm{Cov}(X, Y) = 0$ yếu hơn $X \perp Y$:** Hiệp phương sai bằng không chỉ loại trừ độ dốc *tuyến tính*; sự ghép nối phi tuyến đối xứng vẫn giữ nguyên $\mathbb{E}[XY] = \mathbb{E}[X]\mathbb{E}[Y]$.

<!--en:2b5376b4-->
- **Ba phản ví dụ:** Hình tròn ($x^2+y^2 \le 1$), parabol ($Y = X^2$) và biến Gauss gắn dấu ngẫu nhiên ($Y = SX$ với $|Y| = |X|$).

<!--en:e3bdfde7-->
- **Bài học cho học biểu diễn:** Phép làm trắng tuyến tính PCA ($\boldsymbol{\Sigma} = \mathbf{I}$) khử tương quan tuyến tính nhưng không làm các đặc trưng độc lập với nhau trừ khi chúng có phân phối *đồng thời* Gauss.

<!--en:3f7d28dc-->
::: {.slide title="Ma trận hiệp phương sai và phương sai theo phương"}

<!--en:54563a61-->
[Mômen bậc hai của vector ngẫu nhiên]{.kicker}

<!--en:ce4fdf05-->
Với vector ngẫu nhiên $\mathbf{X} = (X_1, \dots, X_n)^\top$ có vector kỳ vọng $\boldsymbol{\mu} = \mathbb{E}[\mathbf{X}]$, **ma trận hiệp phương sai** cỡ $n \times n$ gom tất cả các phương sai lên đường chéo và các hiệp phương sai từng đôi vào ngoài đường chéo:

<!--en:d68df033-->
- **Tính đối xứng:** $\boldsymbol{\Sigma}^\top = \boldsymbol{\Sigma}$ vì $\mathrm{Cov}(X_i, X_j) = \mathrm{Cov}(X_j, X_i)$.

<!--en:4af6ccf7-->
- **Tính bán xác định dương ($\boldsymbol{\Sigma} \succeq \mathbf{0}$):** Chiếu $\mathbf{X}$ lên bất kỳ vector phương cố định $\mathbf{a} \in \mathbb{R}^n$ nào cũng tạo ra biến ngẫu nhiên vô hướng $\mathbf{a}^\top \mathbf{X}$ có phương sai là dạng toàn phương:
  $$\mathrm{Var}(\mathbf{a}^\top \mathbf{X}) = \mathbb{E}\bigl[\mathbf{a}^\top (\mathbf{X} - \boldsymbol{\mu})(\mathbf{X} - \boldsymbol{\mu})^\top \mathbf{a}\bigr] = \mathbf{a}^\top \boldsymbol{\Sigma}\mathbf{a} \ge 0$$

<!--en:e1903941-->
- **Diễn giải phổ:** Các vector riêng của $\boldsymbol{\Sigma}$ hướng dọc theo các trục phương sai chính (PCA), còn đối với chiếc phi tiêu đối xứng trên hình tròn đơn vị thì $\boldsymbol{\Sigma} = \mathrm{diag}(1/4, 1/4)$.

<!--en:db475f56-->
::: {.slide title="Đổi biến 1D: bảo toàn khối lượng xác suất"}

<!--en:f55ac4bd-->
[Cách các phép biến đổi uốn nắn hàm mật độ]{.kicker}

<!--en:01f8d489-->
- Nếu $X$ có mật độ $p_X$ và $Y = g(X)$ với ánh xạ trơn đơn điệu ngặt $g$, vì sao $p_Y(y) \ne p_X(g^{-1}(y))$?

<!--en:048de1b2-->
- **Khối lượng xác suất được bảo toàn chứ không phải chiều cao mật độ:** Một đoạn có bề rộng $\Delta x$ mang xác suất $p_X(x)\Delta x$ và bị co giãn thành bề rộng $\Delta y \approx |g'(x)|\Delta x$:
  $$p_Y(y)\,\Delta y \approx p_X(x)\,\Delta x \implies p_Y(y) = \frac{p_X(x)}{|g'(x)|}$$

<!--en:f12fc474-->
- **Quy tắc 1D hình thức:** Trên khoảng ảnh $g(I)$,
  $$p_Y(y) = p_X\bigl(g^{-1}(y)\bigr)\left|\frac{dg^{-1}}{dy}(y)\right|$$

<!--en:999ea26a-->
::: {.slide title="Ví dụ chi tiết: phân phối log-chuẩn so với phép thay thế trực tiếp ngây thơ"}

<!--en:98f6229e-->
[Vì sao thừa số Jacobi 1/y làm dịch chuyển đỉnh]{.kicker}

<!--en:42b21652-->
- Cho $X \sim \mathcal{N}(0, 1)$ và $Y = e^X > 0$. Ở đây $g^{-1}(y) = \log y$ và $\left|\frac{dg^{-1}}{dy}\right| = \frac{1}{y}$, cho mật độ **log-chuẩn**:
  $$p_Y(y) = \frac{1}{y\sqrt{2\pi}}\exp\!\left(-\frac{(\log y)^2}{2}\right), \quad y > 0$$

<!--en:1cc2b201-->
- **Dịch chuyển đỉnh:** Lấy đạo hàm $\log p_Y(y) = -\log y - \frac{1}{2}(\log y)^2 + C$ cho yếu vị **$y = e^{-1} \approx 0.368$**.

<!--en:6c8d3b92-->
- **Thất bại của phép thay ngây thơ $p_X(\log y)$:** Bỏ sót $1/y$ đặt đỉnh tại $y = 1$ và bao phủ tổng diện tích $\int p_X(x)e^x\,dx = \mathbb{E}[e^X] = e^{1/2} \approx 1.65 \ne 1$.

<!--en:4921b61c-->
::: {.slide title="Đổi biến đa biến và dòng chuẩn hóa"}

<!--en:bf9e1d7d-->
[Định thức Jacobi trong mô hình sinh sâu]{.kicker}

<!--en:93b71244-->
- **Độ giãn thể tích cục bộ:** Một ánh xạ khả nghịch $\mathbf{y} = g(\mathbf{x})$ giãn thể tích theo hệ số $|\det J_g(\mathbf{x})|$, nên xếp chồng $L$ tầng luồng sẽ trừ đi $\sum_{\ell=1}^L \log|\det J_{g_\ell}|$.

<!--en:6aec98ee-->
- **Ghép nối affine tam giác (RealNVP):** Đặt $y_1 = x_1$ và $y_2 = x_2 e^{s(x_1)} + t(x_1)$ biến $J_g$ thành ma trận tam giác dưới có log-định thức $s(x_1)$ tính trong thời gian $O(1)$.

<!--en:33f16e0f-->
::: {.slide title="Chọn hệ tọa độ: phi tiêu trong tọa độ cực"}

<!--en:0ba0afbc-->
[Tháo gỡ sự phụ thuộc nhờ định thức Jacobi]{.kicker}

<!--en:cbf6bb36-->
Biểu diễn vị trí Descartes $(x, y)$ của phi tiêu trong tọa độ cực $(r, \theta)$ qua $(x, y) = (r\cos\theta, r\sin\theta)$:

<!--en:7fa24fdb-->
- **Áp dụng quy tắc đổi biến nhiều chiều** từ $(x, y)$ (nơi $p_{X,Y} = 1/\pi$) sang $(r, \theta) \in [0, 1] \times [0, 2\pi)$:
  $$p_{R,\Theta}(r, \theta) = p_{X,Y}(r\cos\theta, r\sin\theta)\,\bigl|\det J_g(r, \theta)\bigr| = \frac{1}{\pi}\cdot r = \underbrace{2r}_{p_R(r)} \cdot \underbrace{\frac{1}{2\pi}}_{p_\Theta(\theta)}$$

<!--en:41aa91ae-->
- **Phân tích thành các tọa độ độc lập:** Trong tọa độ Descartes, $X$ và $Y$ ràng buộc với nhau bởi vành tròn; trong tọa độ cực, mật độ đồng thời tách gọn thành $R \perp \Theta$ với $p_R(r) = 2r$ và $\Theta \sim \mathrm{Unif}[0, 2\pi)$.

<!--en:962322f8-->
::: {.slide title="Kiểm tra khái niệm: lấy điều kiện, phương sai và ma trận Jacobi"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:6486c975-->
Hãy kiểm tra mức độ nắm vững phân phối đồng thời và phép biến đổi mật độ qua ba bài toán:

<!--en:7fa350b5-->
1. **Trần phương sai giải thích được ($R^2$):** Dùng luật Eve và phân rã bộ dự đoán tối ưu, giá trị $R^2 = 1 - \frac{\mathbb{E}[(X - h(Y))^2]}{\mathrm{Var}(X)}$ lớn nhất mà một mô hình $h(Y)$ bất kỳ có thể đạt được khi dự đoán tọa độ $X$ từ $Y$ của phi tiêu là bao nhiêu?

<!--en:0032e632-->
2. **Tương quan cực tiểu của $n$ biến khả hoán:** Nếu $Y_1, \dots, Y_n$ đều có phương sai $\sigma^2$ và tương quan từng cặp $\rho$, hãy dùng $\mathrm{Var}(\sum_{i=1}^n Y_i) \ge 0$ để tìm hệ số tương quan âm $\rho$ nhỏ nhất có thể.

<!--en:9256bd60-->
3. **Mật độ biến đổi không bị chặn:** Nếu $U \sim \mathrm{Unif}(0, 1)$, hàm mật độ $p_Y(y)$ của $Y = U^2$ trên $(0, 1)$ là gì? Vì sao hàm này tiến ra vô cùng gần $y = 0$ nhưng vẫn có tích phân bằng $1$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:e7bfca7d-->
1. $R^2 \le \frac{\mathrm{Var}(\mathbb{E}[X \mid Y])}{\mathrm{Var}(X)}$. Với chiếc phi tiêu, $\mathbb{E}[X \mid Y] = 0$ là hằng số nên $\mathrm{Var}(\mathbb{E}[X \mid Y]) = 0$ và mức trần là **$R^2 = 0$** đối với *mọi* bộ dự đoán $h(Y)$.

<!--en:9713c9b2-->
2. $\mathrm{Var}(\sum_{i=1}^n Y_i) = n\sigma^2(1 + (n-1)\rho) \ge 0 \implies \boldsymbol{\rho \ge -\frac{1}{n-1}}$ (đạt dấu bằng khi $\sum_{i=1}^n Y_i = 0$, chẳng hạn $Y_2 = -Y_1$ cho $\rho = -1$ với $n=2$).

<!--en:4bc2abf6-->
3. $g^{-1}(y) = \sqrt{y}$ có đạo hàm $\frac{1}{2\sqrt{y}}$, do đó **$p_Y(y) = \frac{1}{2\sqrt{y}}$** trên $(0, 1)$. Phép bình phương nén rất mạnh các khoảng gần $0$, dồn mật độ xác suất vọt tới $\infty$ khi $y \downarrow 0$, nhưng $\int_0^1 \frac{1}{2\sqrt{y}}\,dy = [\sqrt{y}]_0^1 = 1$.

<!--en:c9d5841f-->
::: {.slide title="Tóm tắt: phân phối đồng thời và phép biến đổi"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:ec071c21-->
| Phép toán / định lý | Công thức toán học | Ví dụ phi tiêu / bài toán mẫu | Vai trò trong học sâu |

<!--en:bf9dc3dc-->
| **Lấy phân phối biên** | $p_X(x) = \int_{-\infty}^\infty p_{X,Y}(x, y)\,dy$ | Đĩa phẳng $1/\pi \to$ nửa hình tròn $\frac{2}{\pi}\sqrt{1-x^2}$ | Tích phân khử các biến tiềm ẩn |

<!--en:b21f57ff-->
| **Lấy điều kiện và độc lập** | $p_{X\mid Y}(x\mid y) = \frac{p_{X,Y}(x,y)}{p_Y(y)}$; $X \perp Y \iff p_{X,Y} = p_X p_Y$ | Đều trên dây cung $\|x\| \le \sqrt{1-y^2}$ (phụ thuộc) | Mô hình phân biệt và tự hồi quy |

<!--en:fd457a2f-->
| **Bộ dự đoán MSE tối ưu** | $\mathbb{E}[(X-h(Y))^2] = \mathbb{E}[\mathrm{Var}(X\mid Y)] + \mathbb{E}[(\mathbb{E}[X\mid Y]-h(Y))^2]$ | Bộ dự đoán tốt nhất $h^\star(Y) = \mathbb{E}[X \mid Y]$ | Mạng nơ-ron huấn luyện với mất mát $L_2$ |

<!--en:cca8909e-->
::: {.slide title="Tóm tắt: phân phối đồng thời và phép biến đổi (tiếp)"}

<!--en:c5a222f8-2-->
[Các ý chính]{.kicker}

<!--en:ec071c21-2-->
| Phép toán / định lý | Công thức toán học | Ví dụ phi tiêu / bài toán mẫu | Vai trò trong học sâu |

<!--en:43b91bb6-->
| **Luật phương sai toàn phần** | $\mathrm{Var}(X) = \mathbb{E}[\mathrm{Var}(X \mid Y)] + \mathrm{Var}(\mathbb{E}[X \mid Y])$ | Hỗn hợp: $1.00\text{ (within)} + 2.56\text{ (between)} = 3.56$ | ANOVA, trần $R^2$ và phân rã nhiễu |

<!--en:67f30abd-->
| **Hiệp phương sai và phương sai tổng** | $\mathrm{Cov}(X,Y) = \mathbb{E}[XY]-\mu_X\mu_Y$; $\mathrm{Var}(\bar{X}_n) = \sigma^2/n$ | $\mathrm{Cov}(X,Y)=0$ trên đĩa dù vẫn phụ thuộc | Sai số Monte Carlo $\sigma/\sqrt{n}$ và đa dạng tổ hợp |

<!--en:d9aba8ea-->
| **Ma trận hiệp phương sai $\boldsymbol{\Sigma}$** | $\boldsymbol{\Sigma} = \mathbb{E}[(\mathbf{X}-\boldsymbol{\mu})(\mathbf{X}-\boldsymbol{\mu})^\top]$; $\mathrm{Var}(\mathbf{a}^\top\mathbf{X}) = \mathbf{a}^\top\boldsymbol{\Sigma}\mathbf{a} \ge 0$ | Đĩa tròn $\boldsymbol{\Sigma} = \mathrm{diag}(1/4, 1/4)$ | PCA, làm trắng đặc trưng và khoảng cách Mahalanobis |

<!--en:2997e9d5-->
| **Quy tắc mật độ Jacobi** | $\log p_{\mathbf{Y}}(\mathbf{y}) = \log p_{\mathbf{X}}(\mathbf{x}) - \log\|\det J_g(\mathbf{x})\|$ | Đỉnh log-chuẩn $e^{-1}$; cực $p_{R,\Theta} = 2r \cdot \frac{1}{2\pi}$ | Dòng chuẩn hóa và mật độ tái tham số hóa |
