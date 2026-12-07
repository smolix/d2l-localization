<!--en:59be8661-->
# Biến ngẫu nhiên

<!--en:8312be12-->
Trong :numref:`sec_prob`, chúng ta đã xây dựng lý thuyết xác suất bằng phép đếm. Một con xúc xắc có sáu mặt, một nhãn thuộc về một trong mười lớp và xác suất của một biến cố đơn giản là tổng xác suất của các kết quả cấu thành nó. Thế nhưng phần lớn những con số mà mạng nơ-ron làm việc hàng ngày không giống như vậy. Cường độ sáng của điểm ảnh, trọng số rút ngẫu nhiên lúc khởi tạo hay nhiễu Gauss mà mô hình khuếch tán cộng vào bức ảnh đều có thể nhận bất kỳ giá trị nào trên một khoảng liên tục – nhiều tới mức không tài nào liệt kê từng giá trị một. Vậy xác suất của một giá trị đơn lẻ trong số đó là bao nhiêu?

<!--en:30c68742-->
Hãy hình dung một chiếc phi tiêu được ném vào tấm bia tròn một cách ngẫu nhiên tới mức nó có khả năng cắm xuống mọi vị trí trên mặt bia như nhau, và giả sử nó dừng lại ở vị trí cách tâm đúng nửa bán kính. Nếu được hỏi khả năng xảy ra điều đó là bao nhiêu, hẳn ta sẽ làm tròn khoảng cách (chẳng hạn nằm giữa $0.45$ và $0.55$ lần bán kính) – biến cố xảy ra khoảng một trên mười lần ném. Đòi hỏi chính xác thêm một chữ số thập phân sẽ làm xác suất nhỏ đi mười lần, và thêm một chữ số nữa lại nhỏ đi mười lần tiếp. Khi đòi hỏi chính xác tới vô hạn chữ số, xác suất tụt về bằng không, ấy thế mà chiếc phi tiêu rõ ràng đã cắm xuống một điểm cụ thể nào đó.

<!--en:a104fe7b-->
Lối thoát là ngừng hỏi xác suất của một điểm đơn lẻ và chuyển sang hỏi xác suất tích lũy nhanh tới mức nào ở vùng lân cận quanh điểm đó. Mỗi lần ta thu hẹp khoảng đo đi mười lần thì xác suất cũng giảm đi mười lần, nên tỷ số giữa xác suất và bề rộng khoảng đo vẫn giữ nguyên không đổi. Lượng xác suất trên mỗi đơn vị chiều dài ấy chính là *hàm mật độ* (density). Có nó trong tay, mọi công cụ của xác suất rời rạc đều chuyển sang các đại lượng biến thiên liên tục bằng cách thay phép lấy tổng bằng phép lấy tích phân.

<!--en:80bd6322-->
Một phần nội dung tiếp theo ôn lại :numref:`sec_prob`, nay được mở rộng sang biến liên tục kèm chứng minh chặt chẽ: vì ý nghĩa trực giác của kỳ vọng và phương sai đã được trình bày ở đó nên ta đi thẳng vào dạng tích phân liên tục cùng các quy tắc đại số của chúng. Song hành với hai đại lượng ấy, ta giới thiệu bản thân khái niệm hàm mật độ, phương pháp tổng quát để rút mẫu từ hàm phân phối tích lũy, các cận đuôi của Markov và Chebyshev, cùng một hàm mật độ hình chuông có đuôi nặng tới mức làm cả hai cận đuôi đều bất lực. Nếu chỉ giữ lại hai kết quả từ mục này, bạn hãy nhớ mối quan hệ giữa hàm mật độ và hàm phân phối tích lũy :eqref:`eq_mdl-cdf_deriv` cùng bất đẳng thức Markov :eqref:`eq_mdl-markov` – gốc rễ sinh ra mọi cận đuôi còn lại của toàn chương. Ta sẽ đồng hành cùng chiếc phi tiêu xuyên suốt mục, tập trung vào một con số duy nhất là khoảng cách từ nó tới tâm bia và để dành hai tọa độ phẳng cùng phép biến đổi mật độ cho :numref:`sec_mdl-joint-distributions`.

<!--en:dda2e5ce-->
## Hàm mật độ

<!--en:57cc73a4-->
Ta phát triển khái niệm hàm mật độ qua ba bước: trước hết tại một điểm đơn lẻ như giới hạn của những ngăn chia ngày càng hẹp; tiếp theo trên một khoảng như diện tích nằm dưới đường cong; và cuối cùng thông qua hàm tích lũy phần diện tích đó – công cụ đồng thời trao cho ta cách rút mẫu ngẫu nhiên trong thực tế.

<!--en:6498ae3d-->
### Từ các ngăn chia đến hàm mật độ

<!--en:103b29bd-->
Để làm chuẩn xác hóa cụm từ "xác suất trên mỗi đơn vị chiều dài", trước tiên ta cần tính xác suất chiếc phi tiêu rơi vào một khoảng cách nhất định. Gọi $R$ là khoảng cách từ điểm cắm của phi tiêu tới tâm tấm bia có bán kính bằng $1$. Phi tiêu rơi trong phạm vi khoảng cách $r$ tính từ tâm khi và chỉ khi nó cắm vào hình tròn đồng tâm bán kính $r$. Vì mọi phần trên mặt bia đều đồng khả năng nên xác suất này đơn giản bằng tỷ lệ diện tích mà hình tròn đó chiếm trên mặt bia:

<!--en:508cb5eb-->
Nửa bán kính bên trong chỉ nắm giữ một phần tư xác suất vì nó chỉ chiếm một phần tư diện tích mặt bia. Do đó một ngăn có bề rộng $\epsilon$ đặt tâm tại $0.5$ mang xác suất $(0.5+\epsilon/2)^2-(0.5-\epsilon/2)^2=\epsilon$, sinh ra đúng các con số trong ví dụ mở đầu của ta:

<!--en:9d99c0bd-->
| ngăn | bề rộng $\epsilon$ | xác suất | xác suất $/\ \epsilon$ |

<!--en:7a713eb4-->
Mỗi lần thu hẹp bề rộng đi mười lần đều chia xác suất cho mười và giữ nguyên tỷ số. Tỷ số giới hạn ấy chính là đại lượng ta muốn đặt tên. *Mật độ xác suất* (probability density) của biến ngẫu nhiên $X$ tại điểm $x$ là xác suất trên mỗi đơn vị chiều dài ở lân cận $x$,

<!--en:016cbcc1-->
tại mọi nơi giới hạn này tồn tại. Tương đương, trên một đoạn ngắn, xác suất xấp xỉ bằng chiều dài đoạn nhân với mật độ:

<!--en:f8774122-->
với sai số co nhỏ nhanh hơn $\epsilon$. Công thức này mô tả hàm mật độ tại từng điểm riêng lẻ – chừng đó là đủ cho lúc này; ta sẽ đưa ra định nghĩa hình thức thông qua các khoảng trong tiểu mục kế tiếp. Với chiếc phi tiêu tại khoảng cách $r$ bất kỳ thuộc $(0,1)$, đoạn $[r,r+\epsilon)$ có xác suất $(r+\epsilon)^2-r^2=2r\epsilon+\epsilon^2$. Chia cho bề rộng $\epsilon$ được $2r+\epsilon$, rồi cho $\epsilon\to 0$ thu được

<!--en:d89b4852-->
Mật độ tăng tuyến tính từ tâm ra vành bia, phản chiếu đúng chu vi đường tròn tại bán kính $r$: càng ra xa tâm thì diện tích mặt bia càng rộng. Tại $r=0.5$, mật độ bằng $1$, khớp với tỷ số trong bảng trên.

<!--en:728a9fed-->
Hãy lưu ý rằng giá trị mật độ không phải là xác suất. Tại $r=0.9$, mật độ của phi tiêu bằng $1.8$, và một biến ngẫu nhiên rơi đồng khả năng vào bất cứ đâu trên đoạn $[0,0.1]$ có mật độ bằng $10$ trên đoạn đó vì nó dồn toàn bộ xác suất bằng $1$ vào chiều dài $0.1$. Hàm mật độ có thể nhận bất kỳ giá trị không âm nào, tuy nhiên nó chỉ có thể vượt quá $10$ trên một tập hợp có tổng chiều dài nhỏ hơn $1/10$, nếu không xác suất của tập hợp ấy sẽ vượt quá $1$. Hãy hình dung mật độ như một tốc độ tích lũy, giống hệt vận tốc của chiếc xe. Vận tốc cho biết quãng đường tích lũy nhanh tới đâu chứ không cho biết xe đã đi được bao xa. Tương tự, mật độ bằng $1.8$ tại $r=0.9$ cho biết xác suất tích lũy nhanh như thế nào khi $r$ vượt qua mốc $0.9$, chứ không phải lượng xác suất nằm ngay tại điểm $0.9$.

<!--en:accf86e3-->
Vì một điểm đơn lẻ có chiều dài bằng không nên nó cũng mang xác suất bằng không. Với mọi $\epsilon>0$, điểm $x$ nằm gọn trong $[x,x+\epsilon)$ nên $P(X=x)$ tối đa xấp xỉ $\epsilon\,p(x)$ – đại lượng tiến về 0 khi $\epsilon$ co về 0. Như vậy, với mọi biến ngẫu nhiên có hàm mật độ,

<!--en:e2863b97-->
Kết quả này hóa giải trọn vẹn nghịch lý mở đầu: chiếc phi tiêu cắm xuống đúng khoảng cách $0.5$ với xác suất bằng không, giống hệt mọi khoảng cách chính xác tuyệt đối khác, nhưng chắc chắn vẫn phải cắm xuống một vị trí nào đó. Trong xác suất liên tục, một biến cố có xác suất bằng không không đồng nghĩa với bất khả thi.

<!--en:e96f051d-->
Một điểm đơn lẻ thực sự mang xác suất dương được gọi là một *nguyên tử* (atom). Biến ngẫu nhiên có hàm mật độ không chứa nguyên tử nào, ngược lại biến rời rạc như kết quả gieo xúc xắc hoàn toàn được tạo nên từ các nguyên tử. Một số biến ngẫu nhiên kết hợp cả hai. Chẳng hạn đầu ra của nút ReLU khi nhận đầu vào chuẩn tắc sẽ bằng $0$ với xác suất $\tfrac12$ (một nguyên tử) và trải đều một nửa xác suất còn lại trên khoảng $(0,\infty)$ theo một hàm mật độ (bài tập :exref:`ex_mdl-random-variables-rectified-gaussian` giải chi tiết ví dụ này).

<!--en:7de9bcf5-->
Bảng số liệu ở trên đến từ công thức diện tích chính xác, nhưng mô phỏng máy tính thì chẳng cần công thức nào cả. Để ném phi tiêu phân phối đều lên tấm bia tròn, máy tính có thể ném đều lên hình vuông bao ngoài $[-1,1]^2$ rồi chỉ giữ lại những mũi rơi vào trong hình tròn, đảm bảo mọi vùng trên mặt bia đều đồng khả năng. Bên dưới, ta đếm tỷ lệ phi tiêu rơi vào từng ngăn trong ba ngăn rồi chia cho bề rộng ngăn.

<!--en:e4425d73-->
Đúng như dự đoán, mỗi lần thu hẹp ngăn đi mười lần làm giảm tỷ lệ trúng đi mười lần trong khi vẫn giữ thương số nằm gần $1=p(0.5)$. Tuy nhiên điều mà bảng lý thuyết che giấu là một ngăn quá hẹp sẽ chịu nhiễu lớn tới mức nào trong thực tế. Có khoảng $3.1$ triệu trong bốn triệu mũi phi tiêu rơi trúng mặt bia, nhưng chỉ khoảng $3{,}000$ mũi lọt vào ngăn có bề rộng $0.001$, khiến tỷ số cuối cùng dao động vài phần trăm qua mỗi lần chạy.

<!--en:3400f33b-->
### Xác suất dưới góc nhìn diện tích

<!--en:f94348e3-->
Từ đầu đến giờ ta đọc giá trị mật độ từ xác suất của những đoạn cực ngắn. Bây giờ hãy đảo chiều bài toán: khi đã cho hàm mật độ, làm sao tìm xác suất của cả một khoảng lớn? Hãy chia trục số thực thành các ngăn $[\epsilon i,\epsilon(i+1))$ có bề rộng $\epsilon$. Theo :eqref:`eq_mdl-pdf_def`, mỗi ngăn mang xác suất xấp xỉ $\epsilon\,p(\epsilon i)$, và vì các ngăn rời nhau từng đôi nên xác suất của chúng cộng lại được. Tổng của tích bề rộng nhân chiều cao lập thành tổng Riemann, tiến tới diện tích nằm dưới đường cong – tức tích phân xác định (:numref:`sec_mdl-integral_calculus`) – khi $\epsilon$ co về 0. Vì $X$ bắt buộc phải nhận một giá trị thực nào đó nên toàn bộ các ngăn gộp lại mang tổng xác suất bằng 1:

<!--en:7b9ae1b7-->
Chỉ cộng riêng các ngăn nằm giữa $a$ và $b$ gợi ý rằng xác suất của một khoảng đơn giản là phần diện tích nằm dưới đường mật độ ngay phía trên khoảng đó. Nói cho thật chặt chẽ thì lập luận trên mới dừng ở bước gợi mở trực giác chứ chưa phải chứng minh: có khoảng $1/\epsilon$ ngăn và sai số riêng của từng ngăn (dù nhỏ so với $\epsilon$) chỉ cộng lại thành tổng không đáng kể khi chúng co nhỏ đều theo $x$. Để đặt nền móng vững chắc, ta lấy thẳng công thức diện tích này làm định nghĩa hình thức.

<!--en:24c47a5d-->
**Định nghĩa.** Biến ngẫu nhiên $X$ được gọi là *có hàm mật độ* $p$ khi $p\ge0$ và với mọi $a<b$,

<!--en:90a800ba-->
Cho $a\to-\infty$ và $b\to\infty$ xác nhận tổng diện tích nằm dưới mọi hàm mật độ đều bằng $1$. Thực tế, chỉ hai điều kiện không âm ($p\ge 0$) và tổng diện tích bằng đơn vị đã là toàn bộ những gì một hàm số cần để trở thành hàm mật độ hợp lệ. :numref:`fig_mdl-prob-pdf-area` minh họa định nghĩa này cho một hàm mật độ hai đỉnh. Chiếc phi tiêu của ta cũng vượt qua bài kiểm tra này: với $0\le a<b\le 1$, tích phân $\int_a^b 2r\,dr=b^2-a^2$ khôi phục đúng xác suất theo diện tích $P(a<R\le b)$, khẳng định $2r$ chính là hàm mật độ của nó. Đặc biệt, xác suất phi tiêu cắm vào nửa vành ngoài của bán kính bằng $\int_{0.5}^1 2r\,dr=1-0.25=0.75$: tới trọn ba phần tư diện tích mặt bia nằm cách tâm xa hơn một nửa bán kính.

<!--en:de85b065-->
![Hàm mật độ xác suất $p(x)$. Tổng diện tích dưới đường cong bằng $1$; xác suất để $X$ rơi vào khoảng từ $a$ đến $b$ là diện tích dải tô bóng ngay phía trên khoảng đó, $\int_a^b p(x)\,dx$. Bản thân giá trị mật độ không phải xác suất (nó có thể vượt quá $1$); chỉ tích phân của nó trên một khoảng mới là xác suất.](../img/mdl-prob-pdf-area.svg)

<!--en:b8e5444e-->
### Hàm phân phối tích lũy

<!--en:079a7c09-->
Trong nhiều trường hợp, làm việc với một hàm số mà bản thân giá trị của nó là xác suất thực thụ và xử lý thống nhất cả biến rời rạc lẫn biến liên tục sẽ thuận tiện hơn nhiều. *Hàm phân phối tích lũy* (CDF) của $X$ cho biết xác suất để $X$ nhận giá trị nhỏ hơn hoặc bằng $x$. Khi $X$ có hàm mật độ, đây đơn giản là phần diện tích nằm dưới hàm mật độ tính từ bên trái tới mốc $x$:

<!--en:d09f4650-->
Nói cách khác, $F$ quét dọc trục số thực từ trái sang phải và tích lũy dần xác suất trên đường đi. Hàm xuất phát từ $0$ khi $x\to-\infty$ và tiến lên $1$ khi $x\to\infty$. Hàm không bao giờ giảm vì mật độ không âm $p$ chỉ cộng thêm diện tích, và bất cứ khi nào $X$ có hàm mật độ thì $F$ liên tục. Với chiếc phi tiêu, ta đã tính hàm này ngay từ đầu mục: $F(r)=0$ khi $r<0$, $F(r)=r^2$ khi $0\le r\le 1$ và $F(r)=1$ khi $r>1$. Chính hàm số đó là điểm xuất phát ban đầu của ta và mật độ $2r$ đã bước thẳng ra từ nó.

<!--en:26458abf-->
Khác với hàm mật độ, hàm phân phối tích lũy luôn xác định cho mọi biến ngẫu nhiên. Một đồng xu cân bằng trả về $0$ hoặc $1$ có

<!--en:73d6689d-->
là một đường *bậc thang* nhảy vọt lên một đoạn bằng xác suất của từng nguyên tử. Vì $F(x)=P(X\le x)$ tính gộp cả nguyên tử nằm ngay tại $x$ nên hàm nhận giá trị bậc trên tại mỗi điểm nhảy. Tổng quát hơn, mọi hàm phân phối tích lũy đều *liên tục phải*, nghĩa là $\lim_{y\downarrow x}F(y)=F(x)$. Một biến hỗn hợp kết hợp cả hai hành vi: đầu ra ReLU nhắc tới ở trên có CDF bằng $0$ khi $x<0$, nhảy vọt lên $\tfrac12$ tại $x=0$ rồi leo trơn tru tiến dần tới $1$. Như vậy chỉ một khái niệm hàm duy nhất đã thống nhất trọn vẹn biến rời rạc, biến liên tục và biến hỗn hợp; :numref:`fig_mdl-prob-cdf-types` minh họa từng loại một.

<!--en:76d489a4-->
![Ba hàm phân phối tích lũy. (a) Khoảng cách từ phi tiêu tới tâm bia: $F(r)=r^2$ tăng liên tục từ $0$ lên $1$. (b) Đồng xu cân bằng nhận giá trị $0$ hoặc $1$: đường bậc thang nhảy $\tfrac12$ tại mỗi nguyên tử và nhận giá trị bậc trên tại điểm nhảy (chấm đặc). (c) Hàm ReLU tác động lên biến Gauss chuẩn: $F$ bằng $0$ khi $x<0$, nhảy lên $\tfrac12$ tại $x=0$ rồi từ đó đi theo hàm phân phối tích lũy Gauss $\Phi(x)$.](../img/mdl-prob-cdf-types.svg)

<!--en:c2867aa6-->
Khi tồn tại hàm mật độ, hàm phân phối tích lũy và hàm mật độ mang lượng thông tin y hệt nhau: lấy tích phân $p$ sinh ra $F$ và lấy đạo hàm $F$ khôi phục lại $p$. Tính chất này đưa ta quay về giới hạn thu hẹp ngăn ở đầu mục, nay được khẳng định thành một định lý chặt chẽ.

<!--en:8c227fd5-->
**Mệnh đề (hàm mật độ là đạo hàm của hàm phân phối tích lũy).** *Nếu $X$ có hàm mật độ $p$ liên tục tại $x$, thì $F$ khả vi tại $x$ và*

<!--en:3fa09c75-->
*Đặc biệt, xác suất trên đơn vị chiều dài $P(x\le X<x+\epsilon)/\epsilon$ tiến tới $p(x)$ khi $\epsilon\downarrow0$.*

<!--en:33f7c6ac-->
**Chứng minh.** Theo :eqref:`eq_mdl-cdf_def`, $F$ là hàm diện tích cộng dồn của $p$. Định lý cơ bản của giải tích khẳng định đạo hàm của hàm diện tích cộng dồn bằng đúng hàm dưới dấu tích phân tại mọi điểm mà hàm dưới dấu tích phân liên tục (:numref:`sec_mdl-integral_calculus`). Với khẳng định thứ hai, riêng điểm đơn lẻ $x$ có xác suất không vượt quá $\int_{x-\delta}^{x}p(t)\,dt$ với mọi $\delta>0$, mà tích phân này tiến về 0 khi $\delta$ tiến về 0. Do đó việc tính gộp hay bỏ bớt một đầu mút không làm thay đổi xác suất, suy ra $P(x\le X<x+\epsilon)=F(x+\epsilon)-F(x)$ và tỷ số đang xét đơn giản là tỷ sai phân của $F$. $\blacksquare$

<!--en:e20d9020-->
Với chiếc phi tiêu, $F'(r)=2r$ trên khoảng $(0,1)$, khôi phục đúng hàm mật độ ta tìm được từ các ngăn chia. :numref:`fig_mdl-prob-pdf-cdf` đặt hai hàm cạnh nhau: diện tích tô bóng $\int_a^b p$ ở bên trái bằng đúng độ dâng theo phương thẳng đứng $F(b)-F(a)$ ở bên phải.

<!--en:d589375f-->
![Trái: hàm mật độ $p$ với phần diện tích trên đoạn từ $a$ đến $b$ được tô bóng. Phải: hàm phân phối tích lũy tương ứng $F(x)=\int_{-\infty}^x p$ là đường cong tăng từ $0$ lên $1$; độ tăng $F(b)-F(a)$ bằng diện tích tô bóng bên trái. Hàm mật độ là độ dốc của CDF $\left(F'=p\right)$, còn CDF là diện tích cộng dồn dưới hàm mật độ.](../img/mdl-prob-pdf-cdf.svg)

<!--en:046ae7f7-->
### Phân vị và lấy mẫu biến đổi ngược

<!--en:183dd68d-->
Máy tính cung cấp sẵn các số ngẫu nhiên có khả năng rơi như nhau vào bất kỳ vị trí nào giữa $0$ và $1$. Để mô phỏng chiếc phi tiêu hay bất kỳ phân phối liên tục nào khác, ta cần một cơ chế biến những mẫu rút phân phối đều đó thành mẫu mang phân phối mục tiêu mong muốn.

<!--en:c6f80010-->
Viên gạch nền tảng của ta là hàm mật độ đơn giản nhất trong mọi hàm mật độ. Biến ngẫu nhiên $U$ có *phân phối đều trên $[0,1]$* nếu hàm mật độ của nó bằng $1$ trên $[0,1]$ và bằng $0$ ở ngoài đoạn đó. Khi ấy mọi đoạn con của $[0,1]$ đều có xác suất bằng chính chiều dài của nó, và hàm phân phối tích lũy đơn giản là $F_U(u)=u$ với $0\le u\le 1$.

<!--en:20552630-->
Hàm phân phối tích lũy ánh xạ một giá trị $x$ sang mức xác suất $u$. Đảo ngược ánh xạ đó – hỏi xem ngưỡng giá trị nào mà bên dưới nó chứa đúng tỷ lệ $u$ xác suất – sẽ cho *hàm phân vị* (quantile function). Bất cứ khi nào $F$ liên tục và đồng biến ngặt trên khoảng $I$ nơi $0<F<1$, nó ánh xạ một–một khoảng $I$ lên $(0,1)$ và hàm ngược $F^{-1}:(0,1)\to I$ chính là hàm phân vị. Các giá trị của nó tại $u=0.25, 0.5, 0.75$ gọi là các *tứ phân vị* (quartiles), trong đó tứ phân vị giữa $F^{-1}(0.5)$ chính là *trung vị* (median). Với chiếc phi tiêu, $F(r)=r^2$ có hàm ngược $F^{-1}(u)=\sqrt{u}$, cho ba tứ phân vị là $0.5$, $0.707$ và $0.866$. Để ý rằng mũi phi tiêu trung vị cắm ở khoảng cách $0.707$ – vượt xa mốc nửa bán kính vì tới ba phần tư diện tích mặt bia nằm ngoài mốc $0.5$.

<!--en:e3299ad4-->
Đáng chú ý hơn cả, hàm phân vị còn là một bộ lấy mẫu vạn năng.

<!--en:5b0bf111-->
**Mệnh đề (lấy mẫu biến đổi ngược).** *Giả sử $F$ là hàm phân phối tích lũy liên tục, đồng biến ngặt trên khoảng $I$ nơi $0<F<1$, và $U$ có phân phối đều trên $[0,1]$. Khi đó $X=F^{-1}(U)$ có hàm phân phối tích lũy đúng bằng $F$.*

<!--en:a501ce81-->
**Chứng minh.** Với xác suất bằng 1, $U$ nằm trong khoảng mở $(0,1)$ nên $X$ xác định và nằm trong $I$. Với mọi $x$ thuộc $I$, hai biến cố $F^{-1}(U)\le x$ và $U\le F(x)$ trùng nhau vì $F$ đồng biến trên $I$. Do $U$ phân phối đều trên $[0,1]$ nên biến cố thứ hai có xác suất bằng chiều dài đoạn $[0,F(x)]$:

<!--en:a93a3515-->
Với $x$ nằm bên trái $I$, $F(x)=0$ và luôn có $X>x$; với $x$ nằm bên phải $I$, $F(x)=1$ và luôn có $X\le x$. $\blacksquare$

<!--en:2cea06af-->
Để ý rằng giả thiết trên cho phép $F$ nằm ngang bên ngoài một khoảng, giống hệt CDF của phi tiêu ($F=0$ khi $r<0$ và $F=1$ khi $r>1$). Thay $F^{-1}$ bằng *hàm ngược suy rộng* $F^{-}(u)=\min\{x:F(x)\ge u\}$ sẽ gỡ bỏ hoàn toàn giả thiết trơn và rút mẫu được cả các CDF hình bậc thang rời rạc.

<!--en:4b30b511-->
Với chiếc phi tiêu, lấy mẫu biến đổi ngược cho công thức $R=\sqrt{U}$. Rất dễ nảy sinh cám dỗ đi đường tắt $R=U$, và ta thấy ngay vì sao cách đó sai mà chẳng cần chạy dòng mã nào: đặt $R=U$ sẽ nhét một nửa số phi tiêu vào vùng $r<0.5$ nơi thực tế chỉ đáng chứa một phần tư. :numref:`fig_mdl-prob-inverse-transform` minh họa hình học của phép dựng này trên hàm mật độ hai đỉnh. Ở bất cứ nơi nào mật độ cao thì đường CDF dốc đứng lên, nén một dãy mức chia đều nhau trên trục tung thành một cụm mẫu dày đặc trên trục hoành.

<!--en:75343d2a-->
![Lấy mẫu biến đổi ngược. Các mức phân phối đều $U$ trên trục tung (bên trái) phản chiếu qua đường CDF $F$ xuống thành các giá trị $x=F^{-1}(U)$ trên trục hoành. Ở nơi $F$ dốc đứng – tức nơi hàm mật độ $p=F'$ lớn – các mức rải đều bị nén lại thành cụm mẫu dày đặc, nhờ vậy biểu đồ tần suất của các điểm phản chiếu tái tạo lại đúng hình dạng $p$.](../img/mdl-prob-inverse-transform.svg)

<!--en:cb474090-->
Hiện giờ ta có hai cách hoàn toàn khác nhau để sinh khoảng cách của phi tiêu: ném phi tiêu vào hình vuông rồi chỉ giữ lại những mũi trúng bia tròn, hoặc đơn giản tính $\sqrt{U}$. Ô mã dưới đây đối chiếu hai cách đó bên cạnh lối tắt ngây thơ $R=U$.

<!--en:5fc29ee2-->
Hai phương pháp hợp lệ cho kết quả khớp nhau. Cả hai đều đặt một phần tư số khoảng cách xuống dưới $0.5$ và có khoảng cách trung bình xấp xỉ $0.667$ – con số ta sẽ tính giải tích trong tiểu mục kế tiếp. Lối tắt ngây thơ $U$ lại đặt một nửa số mẫu dưới $0.5$ vì rải khoảng cách đều khắp $[0,1]$, bỏ qua thực tế hình học rằng mặt bia có diện tích gần vành ngoài lớn hơn gần tâm rất nhiều.

<!--en:bab057e7-->
## Kỳ vọng và phương sai

<!--en:c06c4294-->
Một hàm mật độ quy định trọn vẹn toàn bộ phân phối, tuy nhiên chỉ hai con số tóm tắt thường đã cho biết phần lớn những gì ta cần: phân phối đặt tâm ở đâu và trải rộng tới mức nào. :numref:`sec_prob` đã giới thiệu cả hai đại lượng cho biến rời rạc và nêu động lực sử dụng chúng; tại đây ta mở rộng sang hàm mật độ và chứng minh các quy tắc đại số làm nền tảng tính toán.

<!--en:a7abf451-->
### Kỳ vọng

<!--en:16abd423-->
Kỳ vọng lấy trung bình các giá trị của $X$ với trọng số là xác suất tương ứng. Đối với biến ngẫu nhiên có hàm mật độ, cắt trục số thực thành các ngăn bề rộng $\epsilon$ như trước cho thấy ngăn tại $\epsilon
i$ đóng góp giá trị $\epsilon
i$ nhân với xác suất xấp xỉ $\epsilon\,p(\epsilon i)$ của nó, và tổng thu được tiến tới tích phân. Do đó *trung bình* hay *kỳ vọng* (expectation) của $X$ là

<!--en:0cacd263-->
Giống hệt trường hợp rời rạc, kỳ vọng đóng vai trò điểm cân bằng cơ học: một thanh mảnh có mật độ khối lượng $p$ dọc theo chiều dài sẽ nằm thăng bằng ngay tại điểm tựa $\mu_X$. Để định nghĩa này có nghĩa, ta yêu cầu $\sum_i|x_i|\,p_i<\infty$ ở trường hợp rời rạc và $\int|x|\,p(x)\,dx<\infty$ đối với hàm mật độ. Khi điều kiện hội tụ tuyệt đối đó bị vi phạm thì kỳ vọng không tồn tại, và ngay dưới đây ta sẽ gặp một hàm mật độ cụ thể rơi vào tình huống ấy. Dùng cùng các trọng số xác suất này cho phép ta lấy trung bình trực tiếp một hàm bất kỳ $g(X)$:

<!--en:4a3aceff-->
tất nhiên vẫn với điều kiện tổng hoặc tích phân của $|g|$ hữu hạn. Hãy để ý sự tiện lợi của công thức này: ta đánh trọng số các giá trị của $g$ trực tiếp bằng xác suất của $X$ mà không cần tìm trước phân phối của biến đã biến đổi $g(X)$. Quy tắc này nổi tiếng với tên gọi *luật nhà thống kê vô thức* vì nó tự nhiên khi áp dụng tới mức người ta dễ quên mất đây là một định lý cần chứng minh chứ không phải định nghĩa gốc của $\mathbb{E}[g(X)]$. Hãy luôn nhớ rằng $\mathbb{E}[g(X)]$ nhìn chung khác với $g(\mathbb{E}[X])$; khi $g$ là hàm lồi, bất đẳng thức Jensen (:numref:`subsec_mdl-jensen`) cho biết vế nào lớn hơn.

<!--en:9cc3fe99-->
Đối với chiếc phi tiêu của ta,

<!--en:89da6252-->
Khoảng cách trung bình bằng $0.667$ chứ không phải $0.5$, một lần nữa vì mặt bia có diện tích gần vành ngoài lớn hơn gần tâm. Cũng để ý rằng kỳ vọng nằm thấp hơn trung vị $0.707$ đôi chút: số ít phi tiêu cắm gần tâm kéo giá trị trung bình tụt xuống mạnh hơn mức chúng làm xê dịch vị trí điểm giữa.

<!--en:c55e32f7-->
Tính chất của kỳ vọng mà ta sử dụng thường xuyên nhất là tính tuyến tính. Ta đã dựa vào nó trong :numref:`sec_prob`; bây giờ ta chứng minh chặt chẽ tính chất này.

<!--en:1d547a72-->
**Mệnh đề (tính tuyến tính của kỳ vọng).** *Với các biến ngẫu nhiên $X,Y$ có kỳ vọng tồn tại và các hằng số $c,d$,*

<!--en:5db89b9c-->
**Chứng minh.** Cả hai đồng nhất thức đều suy ra từ tính tuyến tính của phép lấy tổng (hoặc tích phân) định nghĩa kỳ vọng. Với đẳng thức thứ nhất, $\mathbb{E}[cX+d]=\sum_i(cx_i+d)p_i = c\sum_i x_i p_i + d\sum_i p_i =
c\,\mathbb{E}[X]+d$ nhờ $\sum_i p_i=1$. Với đẳng thức thứ hai, gọi $p_{ij}$ là xác suất $(X,Y)=(x_i,y_j)$ – tức phân phối đồng thời của cặp biến như trong :numref:`sec_prob`. Tách đôi tổng và nhận diện hai phân phối biên $\sum_j p_{ij}=P(X=x_i)$ cùng $\sum_i p_{ij}=P(Y=y_j)$ cho ta

<!--en:fdc7f154-->
Đối với các hàm mật độ, đúng phép biến đổi tương tự diễn ra với tích phân trên hàm mật độ đồng thời – bản tương ứng liên tục của $p_{ij}$ sẽ được định nghĩa trong :numref:`sec_mdl-joint-distributions`. $\blacksquare$

<!--en:1c6c0f78-->
Điểm mấu chốt là đồng nhất thức thứ hai hoàn toàn không đòi hỏi giả thiết độc lập nào: kỳ vọng của một tổng luôn bằng tổng các kỳ vọng bất kể $X$ và $Y$ phụ thuộc chặt chẽ vào nhau tới đâu. Mỗi khi ta viết mất mát kỳ vọng dưới dạng trung bình cộng trên toàn tập dữ liệu là ta đang dựa vào sự thật này.

<!--en:8c574509-->
### Phương sai và độ lệch chuẩn

<!--en:ef9bf0db-->
Kỳ vọng cho biết phân phối tọa lạc ở đâu nhưng không nói lên điều gì về mức độ tập trung quanh tâm đó. Giống như trong :numref:`sec_prob`, ta đo độ phân tán bằng bình phương khoảng cách trung bình tới kỳ vọng, gọi là *phương sai* (variance),

<!--en:9ee94c83-->
xác định bất cứ khi nào $\mathbb{E}[X^2]<\infty$. Khai triển hằng đẳng thức bình phương và áp dụng tính tuyến tính :eqref:`eq_mdl-exp_linear` khi xem $\mu_X$ là hằng số sẽ cho ra công thức thường dễ tính hơn nhiều: trung bình của bình phương trừ đi bình phương của trung bình,

<!--en:272c24ec-->
Do đó với biến ngẫu nhiên có hàm mật độ, kỳ vọng và phương sai được xác định bởi hai tích phân

<!--en:f1c89a4e-->
Với chiếc phi tiêu, $\mathbb{E}[R^2]=\int_0^1 r^2\cdot 2r\,dr=\tfrac12$, nên $\textrm{Var}(R)=\tfrac12-\tfrac49=\tfrac1{18}\approx 0.056$. Với biến phân phối đều $U$ trên $[0,1]$, $\mu_U=\int_0^1 u\,du=\tfrac12$ và $\textrm{Var}(U)=\tfrac13-\tfrac14=\tfrac1{12}$.

<!--en:3587c835-->
Đổi đơn vị đo hay quy tâm dữ liệu đều là các phép biến đổi affine. Qua ánh xạ affine $cX+d$, độ tịnh tiến $d$ triệt tiêu khỏi phương sai trong khi hệ số tỷ lệ $c$ đi ra ngoài ở dạng bình phương. Thật vậy, tính tuyến tính cho $\mu_{cX+d}=c\mu_X+d$, nên độ lệch khỏi kỳ vọng là $(cX+d)-\mu_{cX+d}=c(X-\mu_X)$; bình phương lên rồi lấy kỳ vọng thu được

<!--en:c21c3ea8-->
Có thêm hai tính chất nữa rất đáng ghi nhớ. Thứ nhất, phương sai không bao giờ âm và chỉ bằng không khi và chỉ khi $X$ là hằng số với xác suất bằng 1, bởi kỳ vọng của đại lượng không âm $(X-\mu_X)^2$ chỉ có thể triệt tiêu khi đại lượng đó bằng không với xác suất bằng 1. Thứ hai, phương sai của các biến ngẫu nhiên độc lập cộng được với nhau (:numref:`sec_prob`); ta sẽ chứng minh tính chất này trong :numref:`subsec_mdl-covariance` cùng với số hạng hiệp phương sai xuất hiện thế chỗ khi các biến tương tác với nhau.

<!--en:c8a2d823-->
Vì phương sai bình phương các độ lệch nên nó mang đơn vị bình phương, chẳng hạn đô la bình phương đối với lợi nhuận tính bằng đô la. Lấy căn bậc hai giúp khôi phục lại đơn vị gốc ban đầu và cho ta *độ lệch chuẩn* (standard deviation),

<!--en:b7e50e42-->
co giãn tuyến tính qua các ánh xạ affine theo quy tắc $\sigma_{cX+d}=|c|\,\sigma_X$. Với chiếc phi tiêu, $\sigma_R=\sqrt{1/18}\approx 0.236$, đo theo đơn vị bán kính mặt bia.

<!--en:c4214046-->
## Phần đuôi phân phối

<!--en:a6c8665f-->
Độ lệch chuẩn xác lập thang đo tự nhiên cho những dao động điển hình quanh kỳ vọng. Câu hỏi tự nhiên tiếp theo là có tối đa bao nhiêu xác suất nằm dạt ra xa tận hai đuôi khi ta chỉ biết kỳ vọng, hoặc chỉ biết kỳ vọng cùng phương sai. Hai bất đẳng thức kinh điển trả lời câu hỏi này cho mọi phân phối cùng lúc. Cả hai cận đều khá thô, nhưng đáng ngạc nhiên là chúng đã chặt tới mức tối đa nếu không đặt thêm giả thiết phụ, như một phân phối ba điểm đơn giản sẽ chứng minh ngay sau đây. Cuối cùng ta xét một hàm mật độ hình chuông không có cả kỳ vọng lẫn phương sai để thấy hai giả thiết hữu hạn kia đã bảo vệ ta khỏi điều gì.

<!--en:659653f3-->
### Bất đẳng thức Markov và bất đẳng thức Chebyshev

<!--en:c8117ae8-->
Cận đầu tiên chỉ dùng duy nhất kỳ vọng và áp dụng cho mọi biến ngẫu nhiên không âm. Chứng minh của nó chỉ gói gọn trong một dòng, thế nhưng gần như mọi cận đuôi trong chương này đều nảy sinh từ việc áp dụng nó lên một hàm chọn khéo của biến ngẫu nhiên.

<!--en:e0cf3c31-->
**Mệnh đề (bất đẳng thức Markov).** *Nếu $X\ge 0$ có kỳ vọng hữu hạn và $t>0$, thì*

<!--en:c8e723be-->
**Chứng minh.** Gọi $\mathbf{1}_{X\ge t}$ là biến chỉ báo nhận giá trị $1$ khi $X\ge t$ và bằng $0$ trong trường hợp ngược lại. Khi đó $X \ge t\,\mathbf{1}_{X\ge t}$ đúng với mọi kết quả: khi $X\ge t$ thì vế phải bằng $t\le X$, còn khi ngược lại thì vế phải bằng $0\le X$. Lấy kỳ vọng hai vế và dùng $\mathbb{E}[\mathbf{1}_{X\ge t}]=P(X\ge t)$ cho ta $\mathbb{E}[X]\ge t\,P(X\ge t)$. $\blacksquare$

<!--en:593c4649-->
Về mặt hình học, trên nửa trục $[0,\infty)$, hàm bậc thang bằng $0$ ở dưới $t$ và bằng $t$ kể từ $t$ trở đi luôn nằm thấp hơn đường thẳng $y=x$ (:numref:`fig_mdl-prob-markov-step`), do đó giá trị trung bình $t\,P(X\ge t)$ của nó buộc phải nằm dưới giá trị trung bình của $X$. Đặt $t$ gấp mười lần kỳ vọng cho ngay một quy tắc nhẩm nhanh: không quá một phần mười bất kỳ quần thể không âm nào có thể vượt quá mười lần mức trung bình của nó, dù ta đang xét thu nhập, dung lượng tệp tin hay chuẩn gradient.

<!--en:5aebaa75-->
![Hình học của bất đẳng thức Markov. Với $x\ge0$, hàm bậc thang $t\,\mathbf{1}\{x\geq t\}$ (màu cam) nằm bên dưới đường thẳng $y=x$ (màu xanh dương), nên giá trị trung bình $t\,P(X\geq t)$ không thể vượt quá $\mathbb{E}[X]$. Khoảng hở tô bóng là phần mà cận này chấp nhận nới lỏng.](../img/mdl-prob-markov-step.svg)

<!--en:a2875b30-->
Vì bất đẳng thức Markov chỉ dùng riêng kỳ vọng nên nó tất yếu khá thô. Áp dụng nó cho bình phương độ lệch $(X-\mu_X)^2$ – đại lượng có kỳ vọng chính là phương sai – sẽ chặn đồng thời cả hai phía đuôi. Kết quả này thuộc về Bienaymé và Chebyshev :cite:`Chebyshev.1867`.

<!--en:b340c2ab-->
**Mệnh đề (bất đẳng thức Chebyshev).** *Với mọi $X$ có phương sai hữu hạn khác không và mọi $\alpha>0$,*

<!--en:522deabc-->
**Chứng minh.** Biến $Z=(X-\mu_X)^2$ không âm có kỳ vọng $\textrm{Var}(X)=\sigma_X^2$, và biến cố $|X-\mu_X|\ge\alpha\sigma_X$ trùng khít với biến cố $Z\ge\alpha^2\sigma_X^2$. Vì $\sigma_X>0$ nên ngưỡng $t=\alpha^2\sigma_X^2$ dương, áp dụng bất đẳng thức Markov :eqref:`eq_mdl-markov` cho ngay $P(|X-\mu_X|\ge\alpha\sigma_X) \le \sigma_X^2/(\alpha^2\sigma_X^2) = 1/\alpha^2$. $\blacksquare$

<!--en:a52c13e5-->
Đặc biệt, tối đa chỉ có $1\%$ của bất kỳ phân phối nào có thể nằm cách kỳ vọng từ mười độ lệch chuẩn trở lên. Lặp lại cùng chứng minh trên với ngưỡng tuyệt đối $\epsilon>0$ thay cho $\alpha\sigma_X$ cho dạng tương đương chỉ đòi hỏi phương sai hữu hạn và bao quát luôn cả trường hợp suy biến $\sigma_X=0$:

<!--en:d1130cdf-->
Với chiếc phi tiêu, $\mu_R=0.667$ và $\sigma_R=0.236$. Thấp hơn kỳ vọng hai độ lệch chuẩn là mốc $0.195$, còn cao hơn kỳ vọng hai độ lệch chuẩn đã vượt ra ngoài mặt bia, nên $P(|R-\mu_R|\ge 2\sigma_R)=P(R\le 0.195)=0.195^2\approx 0.038$, nhỏ hơn rất nhiều so với cận Chebyshev $\tfrac14$.

<!--en:cf583159-->
Thấy cận $\tfrac14$ lỏng tới mức ấy trên chiếc phi tiêu, liệu một cận áp dụng cho mọi phân phối có thể làm chặt hơn nữa không? Câu trả lời là không thể nếu không bổ sung giả thiết, và một phân phối chỉ đặt trên đúng ba điểm chứng minh điều đó. Cho $X$ nhận hai giá trị $a-2$ và $a+2$ với xác suất mỗi điểm là $q$, và nhận giá trị $a$ với xác suất còn lại $1-2q$, trong đó $0<q\le\tfrac12$. Ta gọi đây là *ví dụ ba nguyên tử*. Do đối xứng nên kỳ vọng bằng $a$ và phương sai bằng $\textrm{Var}(X)=\mathbb{E}[(X-a)^2]=4q+4q=8q$, suy ra $\sigma_X=2\sqrt{2q}$. Chọn $\alpha=2$. Khi $q$ nhỏ dần, ngưỡng $2\sigma_X=4\sqrt{2q}$ co nhỏ theo, trong khi hai nguyên tử rìa ngoài đứng cố định ở khoảng cách $2$ tính từ $a$. :numref:`fig_mdl-prob-chebyshev` minh họa ba chế độ thu được. Khi $q>\tfrac18$, ngưỡng vượt quá $2$ nên cả hai nguyên tử ngoài đều không rơi vào vùng đuôi và xác suất bằng $0$. Tại $q=\tfrac18$, ngưỡng rơi đúng vào mốc $2$, cho $\sigma_X=1$ và đặt $a\pm 2$ nằm cách kỳ vọng đúng hai độ lệch chuẩn; cả hai nguyên tử ngoài đều được tính với tổng xác suất $2q=\tfrac14$, đạt dấu bằng tuyệt đối trong cận Chebyshev. Khi $q<\tfrac18$, hai nguyên tử ngoài vẫn nằm quá ngưỡng nhưng tổng khối lượng xác suất $2q$ của chúng tụt xuống dưới $\tfrac14$.

<!--en:91842d93-->
![Cận Chebyshev trên ví dụ ba nguyên tử: các khối lượng xác suất $q$, $1-2q$, $q$ vẽ thành các cột thẳng đứng tại $a-2$, $a$, $a+2$, kèm khoảng cách ngưỡng $\alpha\sigma_X=4\sqrt{2q}$ ứng với $\alpha=2$ được đánh dấu bằng ngoặc ngang từ $a-\alpha\sigma_X$ đến $a+\alpha\sigma_X$. Ba phần của hình biểu diễn các chế độ $q>1/8$, $q=1/8$ (nơi cận đạt dấu bằng) và $q<1/8$. Các nguyên tử tô cam nằm từ ngưỡng trở ra ngoài nên được tính vào biến cố $|X-a|\ge\alpha\sigma_X$.](../img/mdl-prob-chebyshev.svg)

<!--en:0d2d9b5d-->
Cùng cách dựng đó giải quyết trọn vẹn mọi $\alpha\ge 1$. Chọn $q=1/(2\alpha^2)$ (không vượt quá $\tfrac12$) cho $\sigma_X=2\sqrt{2q}=2/\alpha$, khiến ngưỡng $\alpha\sigma_X=2$ rơi trúng hai nguyên tử ngoài và $P(|X-a|\ge\alpha\sigma_X)=2q=1/\alpha^2$. Dấu bằng xảy ra chứng tỏ không một hằng số nào nhỏ hơn $1/\alpha^2$ có thể đúng cho mọi phân phối. (Khi $\alpha<1$, cận lớn hơn $1$ nên không mang thông tin gì.)

<!--en:f94bedc0-->
Như vậy bất đẳng thức Chebyshev nắm bắt kịch bản xấu nhất trên toàn bộ các phân phối có cùng phương sai cho trước. Với những phân phối thông dụng ta thường gặp, cận này khá lỏng. Phân phối Gauss có kỳ vọng $\mu$ và độ lệch chuẩn $\sigma$ – đường hình chuông có mật độ $e^{-(x-\mu)^2/(2\sigma^2)}/(\sigma\sqrt{2\pi})$ được khảo sát đầy đủ trong :numref:`subsec_mdl-gaussian-clt` – đặt lượng xác suất vượt quá hai và ba độ lệch chuẩn ít hơn nhiều so với mức Chebyshev cho phép:

<!--en:6e1398d3-->
| khoảng cách tới kỳ vọng | cận Chebyshev | phân phối Gauss |

<!--en:a6897de4-->
| từ $2\sigma$ trở lên | $25\%$ | $4.6\%$ |

<!--en:7ab0f230-->
| từ $3\sigma$ trở lên | $11\%$ | $0.27\%$ |

<!--en:b267edee-->
Phân phối trường hợp xấu nhất dồn toàn bộ khối lượng vùng đuôi vào đúng một khoảng cách duy nhất giống như ví dụ ba nguyên tử. Các phân phối điển hình trải phần đuôi ra và làm mỏng chúng rất nhanh.

<!--en:4f273728-->
### Phân phối đuôi nặng

<!--en:697471b1-->
Bất đẳng thức Chebyshev đòi hỏi phương sai hữu hạn, và bản thân kỳ vọng cũng đòi hỏi $\int|x|\,p(x)\,dx<\infty$. Đáng ngạc nhiên là cả hai điều kiện đều có thể thất bại ngay trên một đường hình chuông trơn tru tưởng chừng vô hại. *Phân phối Cauchy* có hàm mật độ

<!--en:77b55ecc-->
Đây là hàm mật độ hợp lệ vì $\int_{-\infty}^\infty\frac{dx}{1+x^2}=[\arctan
x]_{-\infty}^{\infty}=\pi$. Khác với phân phối Gauss có hai đuôi lao dốc nhanh như $e^{-x^2/2}$, đuôi phân phối Cauchy chỉ giảm chậm theo hàm đại số $1/(\pi x^2)$. Mômen bậc hai là thứ đổ vỡ đầu tiên. Lấy tích phân trên đoạn $[-L,L]$ cho ta

<!--en:593d6236-->
lần lượt nhận giá trị $5.43$, $62.7$ và $636$ tại $L=10$, $100$ và $1000$, tăng mãi không giới hạn bởi hàm dưới dấu tích phân $x^2/(\pi(1+x^2))$ tiến về hằng số khác không $1/\pi$. Do đó $\mathbb{E}[X^2]=\infty$ và phân phối Cauchy không có phương sai hữu hạn.

<!--en:8e29a61c-->
Kỳ vọng đổ vỡ theo một cách tinh vi hơn. Vì hàm dưới dấu tích phân $x\,p(x)$ là hàm lẻ nên rất dễ vội kết luận kỳ vọng bằng $0$ nhờ tính đối xứng, và quả thật $\int_{-L}^{L}x\,p(x)\,dx=0$ với mọi $L$. Thế nhưng định nghĩa của kỳ vọng đòi hỏi tích phân hội tụ tuyệt đối, trong khi

<!--en:87e97c99-->
tăng ra vô cùng khi $L\to\infty$. Hệ quả là kỳ vọng của phân phối Cauchy không tồn tại. Khi thiếu hội tụ tuyệt đối, giá trị tích phân phụ thuộc vào cách cho hai cận tiến ra vô cùng: chẳng hạn lấy trên đoạn lệch $[-L,2L]$,

<!--en:b3a9ebff-->
Khi không có kỳ vọng để hội tụ về, chuyện gì xảy ra nếu ta lấy trung bình cộng các mẫu Cauchy độc lập? Người ta vẫn có thể hy vọng trung bình của $1000$ mẫu sẽ nằm gần $0$ hơn một mẫu đơn lẻ vốn rơi ra ngoài $[-1,1]$ với xác suất $P(|X|>1)=1-\tfrac2\pi\arctan 1=\tfrac12$. Ô mã bên dưới vẽ trung bình trượt của $10^5$ mẫu Cauchy bên cạnh trung bình trượt của $10^5$ mẫu Gauss chuẩn tắc, sau đó đếm xem trong $1000$ trung bình mẫu độc lập (mỗi trung bình tính trên $1000$ mẫu Cauchy) còn bao nhiêu giá trị vẫn nằm cách $0$ xa hơn $1$.

<!--en:b8b55e4d-->
Trung bình trượt của phân phối Gauss lắng êm ái về $0$. Ngược lại, trung bình trượt Cauchy không bao giờ lắng xuống: nó giật cục bằng những cú nhảy đột ngột mỗi khi bắt gặp một mẫu ngoại lai cực lớn, và một cú nhảy cỡ đơn vị có thể giáng xuống ở bất kỳ cỡ mẫu $n$ nào. Phép lấy trung bình không đem lại chút cải thiện nào. Khoảng một nửa số trung bình của $1000$ mẫu vẫn nằm cách $0$ xa hơn $1$, y hệt tỷ lệ của một mẫu đơn lẻ. Thực chất – như ta nêu không chứng minh tại đây – trung bình cộng của $n$ biến Cauchy chuẩn độc lập có đúng cùng phân phối với một biến Cauchy chuẩn duy nhất.

<!--en:a8fb5974-->
Một phân phối được gọi là *đuôi nặng* (heavy-tailed) khi hai đuôi của nó suy giảm chậm hơn mọi hàm mũ $e^{-\lambda t}$ với $\lambda>0$. Đuôi luật lũy thừa có $P(|X|>t)$ giảm theo dạng $t^{-\alpha}$ là ví dụ kinh điển: chúng buộc mọi mômen $\mathbb{E}[|X|^k]$ với $k\ge\alpha$ đều bằng vô cùng, trong đó phân phối Cauchy ứng với $\alpha=1$. Tuy nhiên đuôi nặng không mặc nhiên kéo theo mômen vô hạn; phân phối log-chuẩn mà ta thiết lập trong :numref:`subsec_mdl-change-of-variables` là phân phối đuôi nặng nhưng vẫn có mọi mômen hữu hạn. Phân phối đuôi nặng đóng vai trò quan trọng trong học sâu vì trung bình mẫu trên chúng hội tụ rất chậm hoặc không hội tụ. Chẳng hạn nhiễu gradient minibatch từng được lập luận là mang đuôi nặng :cite:`Simsekli.Sagun.Gurbuzbalaban.2019` – một giả thuyết mà bài tập :exref:`ex_mdl-random-variables-heavy-tail-averages` cho phép bạn trực tiếp kiểm nghiệm.

<!--en:ff82de90-->
Toàn bộ nội dung trong mục này mới làm việc với từng con số đơn lẻ, trong khi chiếc phi tiêu cắm trên mặt phẳng và có tới hai tọa độ. Hai tọa độ ấy hóa ra không tương quan nhưng lại hoàn toàn không độc lập, và để lý giải thấu đáo hiện tượng đó ta cần các hàm mật độ trên mặt phẳng sẽ được trình bày trong :numref:`sec_mdl-joint-distributions`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:91e569fc-->
Một biến ngẫu nhiên liên tục gán xác suất bằng không cho từng giá trị riêng lẻ, vì vậy ta mô tả phân phối của nó thông qua hàm mật độ – lượng xác suất trên mỗi đơn vị chiều dài. Lấy tích phân hàm mật độ trên một khoảng cho xác suất của khoảng đó, hàm phân phối tích lũy cộng dồn diện tích này từ trái sang phải với $F'=p$, và đảo ngược hàm phân phối tích lũy giúp biến nhiễu đều thành các mẫu mang phân phối mong muốn. Bất đẳng thức Markov và bất đẳng thức Chebyshev chặn hai đuôi của mọi phân phối chỉ từ kỳ vọng hoặc phương sai; cận Chebyshev chặt tuyệt đối trong trường hợp xấu nhất nhưng khá lỏng đối với các phân phối thông thường. Những phân phối đuôi nặng như phân phối Cauchy không có cả kỳ vọng lẫn phương sai, và việc lấy trung bình các mẫu của chúng hoàn toàn không làm giảm độ phân tán. Hơn hết, hãy mang theo bất đẳng thức Markov sang chặng kế tiếp: mọi cận đuôi trong :numref:`sec_mdl-concentration-generalization` đều bắt nguồn từ nó.

<!--en:2294243a-->
## Bài tập

<!--en:798da330-->
1. **Đuôi luật lũy thừa.** Cho $X$ có hàm mật độ $p(x) = 1/x^2$ với
   $x \ge 1$ và $p(x) = 0$ ở những nơi khác.
    1. Hãy kiểm tra rằng $p$ là hàm mật độ hợp lệ, đồng thời tính $P(X > 2)$ và hàm phân phối tích lũy
       $F(x)$ tại mọi số thực $x$.
    1. Hãy tìm hàm phân vị $F^{-1}(u)$ với $u \in (0, 1)$, trung vị
       và hai tứ phân vị còn lại. Hãy viết công thức bộ lấy mẫu
       biến đổi ngược $X = F^{-1}(U)$ của
       :numref:`fig_mdl-prob-inverse-transform` cho phân phối này.
    1. Hãy chứng minh rằng $\mathbb{E}[X] = \infty$. Phép cắt ngưỡng $X$ tại mức $c > 1$ – giống như
       gọt gradient tác động lên chuẩn gradient – tạo ra biến $\min(X, c)$.
       Hãy tính $\mathbb{E}[\min(X, c)]$ và mô tả tốc độ tăng của nó theo $c$.
    1. Với hàm mật độ Cauchy $p_C(x) = 1/\bigl(\pi(1+x^2)\bigr)$, hãy dẫn xuất
       giá trị của hai tích phân $\int_{-L}^{L} x\,p_C(x)\,dx$ và
       $\int_{-L}^{2L} x\,p_C(x)\,dx$ nêu trong bài học cùng giới hạn của chúng
       khi $L \to \infty$. Hai giới hạn khác nhau đó nói lên điều gì về kỳ vọng của
       phân phối Cauchy? Vì sao sự nhập nhằng tương tự không thể xảy ra đối với
       kỳ vọng của biến không âm $X$ ở câu (a)?
   :exlabel:`ex_mdl-random-variables-power-law-tail`

<!--en:fed4817c-->
1. **Biến Gauss chỉnh lưu.** Cho $X \sim \mathcal{N}(0, 1)$ có mật độ
   chuẩn tắc $p_X(x) = \tfrac{1}{\sqrt{2\pi}}e^{-x^2/2}$ cùng hàm phân phối tích lũy
   $\Phi(x) = \int_{-\infty}^x p_X(t)\,dt$, và đặt $Y = \max(0, X)$. Đây là
   đầu ra của một nút ReLU
   nhận giá trị tiền kích hoạt chuẩn tắc – mô hình thường dùng cho một nút mạng ở thời điểm
   khởi tạo.
    1. Hãy biểu diễn CDF $F_Y$ qua $\Phi$ và phác họa đồ thị của nó. Biến
       $Y$ có nguyên tử tại đâu và mang khối lượng xác suất bao nhiêu? Biến $Y$ là biến rời rạc, biến
       có hàm mật độ thuần túy hay biến hỗn hợp?
    1. Hãy giải thích vì sao $Y$ không có hàm mật độ. Với một phép biến đổi đơn điệu ngặt,
       khả vi liên tục $Y = g(X)$, quy tắc đổi biến của
       :numref:`subsec_mdl-change-of-variables`
       cho hàm mật độ $p_Y(y) = p_X(g^{-1}(y))\,|(g^{-1})'(y)|$. Giả thiết nào
       của quy tắc đó bị vi phạm đối với hàm ReLU?
    1. Cắt ngưỡng vào đoạn $[-c, c]$ với ngưỡng $c > 0$ – giống hàm kích hoạt hard-tanh
       tại $c = 1$ – cho biến $C = \min(\max(X, -c), c)$. Hãy viết
       hàm phân phối tích lũy của $C$, và tìm ngưỡng $c$ mà tại đó các nguyên tử
       của $C$ gộp lại nắm giữ $10\%$ tổng xác suất. Phương trình này không có
       nghiệm dạng đóng; hãy dùng bảng tra giá trị $\Phi$ hoặc `math.erf`
       với $\Phi(z) = \tfrac12\bigl(1 + \operatorname{erf}(z/\sqrt{2})\bigr)$.
    1. Hãy chứng minh rằng $\mathbb{E}[Y^2] = \tfrac12$ và
       $\mathbb{E}[Y] = 1/\sqrt{2\pi}$. Gợi ý: viết
       $X^2 = Y^2 + \min(0, X)^2$ và sử dụng tính đối xứng của $X$. Phép
       khởi tạo He trong :numref:`subsec_he_init` nhân phương sai trọng số
       với $2$; thừa số đó bù đắp cho mômen nào trong hai mômen vừa tính?
   :exlabel:`ex_mdl-random-variables-rectified-gaussian`

<!--en:b9f4c76a-->
1. [code] **Phân phối logistic và hiệu chuẩn.** Phân phối logistic
   có hàm phân phối tích lũy
   $F(x) = \operatorname{sigmoid}(x) = 1/(1 + e^{-x})$.
    1. Hãy tìm hàm mật độ của nó nhờ :eqref:`eq_mdl-cdf_deriv` cùng hàm
       phân vị tương ứng. Ba tứ phân vị của phân phối này bằng bao nhiêu?
    1. Giả sử $X$ có hàm phân phối tích lũy $F$ liên tục và đồng biến ngặt. Hãy chứng minh rằng
       $F(X)$ có phân phối đều trên $[0, 1]$. Đây là mệnh đề đảo của
       lấy mẫu biến đổi ngược.
    1. Một mô hình hồi quy xác suất dự đoán cho từng đầu vào thứ $i$ một
       phân phối logistic cho mục tiêu $y_i$ đặt đúng tâm tại
       vị trí $\mu_i$ nhưng có thang đo $s$, tức có CDF là
       $\operatorname{sigmoid}\bigl((y - \mu_i)/s\bigr)$. Sai số thực tế
       $y_i - \mu_i$ tuân theo phân phối logistic chuẩn. Hãy rút $10^4$
       sai số bằng hàm phân vị ở câu (a), tính
       $u_i = \operatorname{sigmoid}\bigl((y_i - \mu_i)/s\bigr)$ ứng với
       $s \in \{0.5, 1, 2\}$ và vẽ ba biểu đồ tần suất của các $u_i$.
       Hình dạng nào cho thấy phân phối dự đoán quá hẹp, và hình dạng
       nào cho thấy phân phối dự đoán quá rộng? Những biểu đồ tần suất như vậy là
       bài kiểm tra hiệu chuẩn tiêu chuẩn cho các dự báo xác suất
       :cite:`Gneiting.Balabdaoui.Raftery.2007`.
   :exlabel:`ex_mdl-random-variables-logistic-calibration`

<!--en:a640d4b3-->
1. **Bất đẳng thức Chebyshev một phía.** ● Bất đẳng thức Chebyshev
   :eqref:`eq_mdl-chebyshev` chặn đồng thời cả hai đuôi. Bất đẳng thức Cantelli
   chặn riêng một phía đuôi: với $X$ có kỳ vọng $\mu$ và phương sai
   $\sigma^2$, và với mọi $t > 0$,

   $$P(X - \mu \ge t) \le \frac{\sigma^2}{\sigma^2 + t^2}.$$

    1. Với mọi $u \ge 0$, hãy áp dụng bất đẳng thức Markov :eqref:`eq_mdl-markov`
       lên $(X - \mu + u)^2$ để chứng minh rằng
       $P(X - \mu \ge t) \le (\sigma^2 + u^2)/(t + u)^2$. Hãy chọn $u$ phù hợp để suy ra
       bất đẳng thức Cantelli.
    1. Hãy viết cận trên tại $t = \alpha\sigma$ và so sánh với
       :eqref:`eq_mdl-chebyshev` tại $\alpha = 1$ và $\alpha = 2$.
    1. Với $\mu$, $\sigma$ và $t$ cho trước, hãy tìm một phân phối trên hai điểm
       có kỳ vọng $\mu$ và phương sai $\sigma^2$ đạt đúng dấu bằng của cận này.
   :exlabel:`ex_mdl-random-variables-one-sided-chebyshev`

<!--en:31eae73b-->
1. [extended] **Trung bình mẫu trên phân phối đuôi nặng.** ●●
   :citet:`Simsekli.Sagun.Gurbuzbalaban.2019` lập luận rằng nhiễu gradient
   của SGD trong mạng sâu mang đuôi nặng và được mô tả tốt hơn bởi
   phân phối $\alpha$-ổn định (có phương sai vô hạn khi
   $\alpha < 2$) thay vì phân phối Gauss. Dự án bài tập này đo hành vi của trung bình
   Monte Carlo trong chế độ đó rồi kiểm tra tiền đề trên một mô hình
   nhỏ. Mật độ Pareto $p(x) = \alpha x^{-\alpha-1}$ trên $x \ge 1$ với
   $\alpha > 0$ chứa mật độ của bài tập
   :exref:`ex_mdl-random-variables-power-law-tail` như trường hợp riêng $\alpha = 1$.
    1. Hãy tổng quát hóa bài tập :exref:`ex_mdl-random-variables-power-law-tail`b
       và c cho họ Pareto này: chứng minh rằng $\mathbb{E}[X^k] < \infty$ khi và chỉ
       khi $k < \alpha$, tính kỳ vọng $\mu$ khi $\alpha > 1$ và viết
       công thức bộ lấy mẫu biến đổi ngược.
    1. Xét $1 < \alpha < 2$ sao cho kỳ vọng hữu hạn nhưng phương sai bằng
       vô cùng. Hãy chứng minh rằng giá trị lớn nhất trong $n$ mẫu rút độc lập vượt quá $t$ với
       xác suất xấp xỉ $n t^{-\alpha}$ khi $n t^{-\alpha}$ nhỏ,
       từ đó tìm bậc độ lớn điển hình $t_n$ mà mẫu lớn nhất thường chạm tới.
       Hãy lập luận định tính rằng sai số $|\bar X_n - \mu|$ của trung bình
       mẫu có bậc $n^{1/\alpha - 1}$ thay vì $n^{-1/2}$. Định lý
       giới hạn trung tâm suy rộng mà Simsekli và cộng sự viện dẫn làm cho
       lập luận này hoàn toàn chặt chẽ.
    1. Ứng với $\alpha \in \{1.5, 2.5, 3\}$ và $n \in \{10, 10^2, \ldots, 10^5\}$,
       hãy ước lượng trung vị của $|\bar X_n - \mu|$ qua $400$ lần lặp độc lập và
       khớp hệ số góc của logarit sai số trung vị theo $\log n$.
       Hãy đối chiếu hệ số góc tại $\alpha = 1.5$ với tốc độ $n^{1/\alpha - 1}$
       ở câu (b), đồng thời đối chiếu hệ số góc tại $\alpha = 2.5$ và $\alpha = 3$ với
       tốc độ $n^{-1/2}$ khi phương sai hữu hạn.
    1. Trong mỗi lần lặp, hãy lập khoảng
       $\bar X_n \pm 1.96\,\hat\sigma_n/\sqrt{n}$ với $\hat\sigma_n$ là
       độ lệch chuẩn mẫu; đối với trung bình mẫu Gauss thì khoảng này chứa $\mu$
       với xác suất khoảng $95\%$. Hãy ghi lại tần suất khoảng này thực sự chứa $\mu$.
       Hãy giải thích độ phủ đo được tại $\alpha = 1.5$ và $n = 10^5$, dù rằng
       $\hat\sigma_n$ luôn hữu hạn trong từng lần chạy riêng lẻ. Kết quả này ngụ ý điều gì cho các thanh
       sai số tính từ mẫu đuôi nặng như gradient minibatch?
    1. Ước lượng Hill :cite:`Hill.1975` ước lượng chỉ số đuôi từ
       $k$ giá trị lớn nhất trong $m$ mẫu dương sắp thứ tự
       $X_{(1)} \ge X_{(2)} \ge \cdots \ge X_{(m)}$ theo công thức

       $$\hat\alpha_k = \Bigl(\frac1k \sum_{i=1}^k \log\frac{X_{(i)}}{X_{(k+1)}}\Bigr)^{-1}.$$

       Hãy kiểm tra công thức trên $10^5$ mẫu rút Pareto với $\alpha \in \{1.5, 3\}$ và
       $k \in \{10^2, 10^3, 10^4\}$. Sau đó hãy huấn luyện mô hình hồi quy softmax
       của :numref:`sec_softmax_concise`. Tại bộ tham số đã huấn luyện, hãy thu thập
       các tọa độ hiệu giữa gradient minibatch và
       gradient toàn batch qua $1000$ minibatch ứng với kích thước batch $32$
       và $256$. Hãy vẽ đồ thị $\hat\alpha_k$ trên giá trị tuyệt đối của chúng theo $k$
       cho cả hai kích thước batch. Giá trị ước lượng có nằm dưới $2$ không? Kết luận
       phụ thuộc nhiều tới mức nào vào việc chọn $k$?
   :exlabel:`ex_mdl-random-variables-heavy-tail-averages`

<!--en:6f6c53fb-->
[Thảo luận](https://d2l.discourse.group/t/415)

<!--en:de036e57-->
[Thảo luận](https://d2l.discourse.group/t/1094)

<!--en:ca58de08-->
[Thảo luận](https://d2l.discourse.group/t/1095)

<!--en:ca58de08-2-->
[Thảo luận](https://d2l.discourse.group/t/1095)

<!--en:386e2003-->
Biến ngẫu nhiên: hàm mật độ, phân phối tích lũy, mômen và cận đuôi<br>**mật độ xác suất $p(x)$ · CDF $F'(x) = p(x)$ · lấy mẫu biến đổi ngược · kỳ vọng và phương sai · Markov và Chebyshev · phân phối đuôi nặng**

<!--en:29590a0b-->
::: {.slide title="Phi tiêu cắm ở khoảng cách 0.5: xác suất đó bằng bao nhiêu?"}

<!--en:d07bc3d4-->
[Nghịch lý liên tục]{.kicker}

<!--en:20710cfc-->
- **Kết quả liên tục:** Phi tiêu rơi phân phối đều trên đĩa tròn đơn vị có khoảng cách xuyên tâm $R \in [0, 1]$ với tỷ lệ diện tích đĩa $P(R \le r) = r^2$.

<!--en:6f4a8802-->
- **Thu hẹp dần ngăn quanh $r = 0.5$:** Khi bề rộng ngăn $\epsilon$ giảm từ $0.1 \to 0.01 \to 0.001$, xác suất $P(R \in \text{bin})$ co nhỏ tương ứng trong khi tỷ số $P/\epsilon = 1$ giữ nguyên không đổi.

<!--en:1a03e21c-->
- **Xác suất bằng không $\ne$ bất khả thi:** Mọi điểm đơn lẻ đều có $P(R = r) = 0$ vì điểm có bề rộng bằng không, nhưng xác suất vẫn tích lũy với tốc độ cục bộ hữu hạn.

<!--en:618c581d-->
::: {.slide title="Mật độ xác suất là xác suất trên mỗi đơn vị chiều dài"}

<!--en:ca85bb87-->
[Tốc độ tích lũy cục bộ]{.kicker}

<!--en:72115f0b-->
- **Thiết lập mật độ phi tiêu:** Chia $P(r \le R < r+\epsilon) = (r+\epsilon)^2 - r^2 = 2r\epsilon + \epsilon^2$ cho $\epsilon$ thu được $p(r) = 2r$ trên $[0, 1]$.

<!--en:a76ecdd4-->
- **Ý nghĩa hình học:** Mật độ tăng tuyến tính theo $r$ vì chu vi vành tròn $2\pi r$ lớn hơn khi tiến ra mép ngoài.

<!--en:e0b74497-->
- **Tốc độ chứ không phải xác suất:** Mật độ hoàn toàn có thể vượt quá $1$ (ví dụ $p(0.9) = 1.8$ hoặc $p(x) = 10$ trên $[0, 0.1]$).

<!--en:aa1f2679-->
::: {.slide title="Xác suất là diện tích nằm dưới đường cong mật độ"}

<!--en:43a05416-->
[Định nghĩa tích phân hình thức]{.kicker}

<!--en:5c37f10c-->
- Chia $(a, b]$ thành các ngăn có bề rộng $\epsilon$ và cộng xác suất $\sum_i \epsilon\,p(\epsilon i)$ tạo thành tổng Riemann hội tụ về tích phân xác định:
  $$P(X \in (a, b]) = \int_a^b p(x)\,dx$$

<!--en:e4382b80-->
- **Hai điều kiện xác định mọi hàm mật độ hợp lệ:**
  1. **Tính không âm:** $p(x) \ge 0$ với mọi $x \in \mathbb{R}$.
  2. **Tổng diện tích bằng đơn vị:** $\int_{-\infty}^{\infty} p(x)\,dx = 1$.

<!--en:ed85b3f9-->
- **Vành ngoài của bia phi tiêu:** $\int_{0.5}^1 2r\,dr = [r^2]_{0.5}^1 = 0.75$ – trọn ba phần tư mặt bia nằm ngoài nửa bán kính.

<!--en:41f4b958-->
::: {.slide title="Mô phỏng bia phi tiêu: từ ngăn chia đến tỷ số"}

<!--en:7213e337-->
[Kiểm chứng Monte Carlo]{.kicker}

<!--en:f6835ce7-->
Để ném phi tiêu phân phối đều trên đĩa đơn vị không cần công thức, ta lấy mẫu đều trên hình vuông bao ngoài $[-1, 1]^2$, giữ lại các điểm thỏa $x^2 + y^2 \le 1$ rồi chia tần suất ngăn tại $r = 0.5$ cho bề rộng $\epsilon$:

<!--en:edb95232-->
**Nhiễu ngăn ở mẫu hữu hạn:** Thu hẹp $\epsilon$ mười lần làm giảm số lượt trúng ngăn đi mười lần (chỉ $\sim 3{,}100$ trong $3.14 \times 10^6$ mũi rơi vào ngăn $\epsilon = 0.001$), khiến tỷ số thực nghiệm dao động vài phần trăm quanh $p(0.5) = 1$.

<!--en:fface902-->
::: {.slide title="Nguyên tử, hàm mật độ và biến hỗn hợp trong học sâu"}

<!--en:b62ed923-->
[Rời rạc so với liên tục so với hỗn hợp]{.kicker}

<!--en:fc154e13-->
- **Nguyên tử so với hàm mật độ:** Một điểm $x$ có $P(X = x) > 0$ gọi là **nguyên tử** (nhãn lớp rời rạc $Y \in \{1,\dots,K\}$), trong khi các trọng số thuần liên tục $W_{ij} \sim \mathcal{N}(0, \sigma^2)$ không có nguyên tử nào.

<!--en:0bf19e72-->
- **Phân phối hỗn hợp (Gauss chỉnh lưu / ReLU):** Đưa $X \sim \mathcal{N}(0, 1)$ đi qua $Y = \max(0, X)$ dồn toàn bộ đầu vào âm vào một **nguyên tử $P(Y = 0) = 1/2$**.

<!--en:e6d57d82-->
- **Nửa trục dương:** $50\%$ xác suất còn lại trải liên tục trên $(0, \infty)$ theo mật độ Gauss $\frac{1}{\sqrt{2\pi}}e^{-y^2/2}$.

<!--en:e002d1e8-->
::: {.slide title="Hàm phân phối tích lũy (CDF)"}

<!--en:11cf4499-->
[Thống nhất biến rời rạc, liên tục và hỗn hợp]{.kicker}

<!--en:4f4fca8b-->
- **Quy tắc phổ quát:** Mọi CDF đều đơn điệu không giảm, liên tục phải ($\lim_{y \downarrow x} F(y) = F(x)$) và chạy từ $F(-\infty) = 0$ lên $F(+\infty) = 1$.

<!--en:c502767a-->
- **Dấu hiệu trực quan:** Đường cong trơn cho mật độ liên tục ($F(r) = r^2$), đường bậc thang cho nguyên tử rời rạc, và bước nhảy kết hợp leo trơn cho đầu ra ReLU hỗn hợp.

<!--en:9f22c2ab-->
::: {.slide title="Hàm mật độ là đạo hàm của CDF"}

<!--en:6233b93e-->
[Định lý cơ bản của giải tích]{.kicker}

<!--en:2f199925-->
- **Mệnh đề:** Nếu $X$ có hàm mật độ $p$ liên tục tại $x$, thì $F$ khả vi tại $x$ và
  $$F'(x) = p(x)$$

<!--en:8061002b-->
- **Ý tưởng chứng minh:** Vì $F(x) = \int_{-\infty}^x p(t)\,dt$ là hàm diện tích cộng dồn nên định lý cơ bản của giải tích cho $F'(x) = p(x)$. Do từng điểm đơn lẻ mang khối lượng bằng không,
  $$\frac{P(x \le X < x + \epsilon)}{\epsilon} = \frac{F(x + \epsilon) - F(x)}{\epsilon} \xrightarrow{\epsilon \downarrow 0} F'(x)$$

<!--en:32b91030-->
- **Đối ngẫu diện tích–độ dốc:** Diện tích tô bóng $\int_a^b p(x)\,dx$ ở bên trái bằng độ tăng thẳng đứng $F(b) - F(a)$ ở bên phải.

<!--en:7aea7e7f-->
::: {.slide title="Phân vị, tứ phân vị và lấy mẫu biến đổi ngược"}

<!--en:c835ea75-->
[Biến nhiễu đều thành mẫu phân phối mục tiêu]{.kicker}

<!--en:f4964554-->
- **Hàm phân vị $F^{-1}(u)$:** Trong khi $F$ ánh xạ giá trị $x$ sang mức xác suất $u \in (0, 1)$, hàm ngược $F^{-1}(u)$ trả về ngưỡng mà bên dưới nó chứa đúng tỷ lệ $u$ phân phối.
  - Phi tiêu ($F(r) = r^2 \implies F^{-1}(u) = \sqrt{u}$): các tứ phân vị là $0.50$, **trung vị $\sqrt{0.5} \approx 0.707$** và $0.866$.

<!--en:086537d9-->
- **Mệnh đề (lấy mẫu biến đổi ngược):** Nếu $U \sim \mathrm{Unif}(0, 1)$ thì $X = F^{-1}(U)$ có CDF là $F$:
  $$P\bigl(F^{-1}(U) \le x\bigr) = P\bigl(U \le F(x)\bigr) = F(x)$$

<!--en:d886314f-->
- Nơi nào $p = F'$ lớn thì $F$ dốc đứng và nén các mức đều theo chiều dọc thành cụm mẫu dày theo chiều ngang.

<!--en:91607942-->
::: {.slide title="Vì sao lối tắt ngây thơ R = U thất bại trên đĩa tròn"}

<!--en:da5fba20-->
[Cạm bẫy lấy mẫu và kiểm chứng]{.kicker}

<!--en:70c6bb89-->
Đối chiếu $10^6$ mẫu biến đổi ngược $R = \sqrt{U}$ với phi tiêu lấy mẫu từ chối 2D và lối tắt ngây thơ $R = U$:

<!--en:d8ec70e6-->
**Biến dạng hình học của $R = U$:** Đặt $R = U$ rải khoảng cách xuyên tâm đều trên $[0, 1]$, nhét $50\%$ số phi tiêu vào vùng $r < 0.5$ thay vì $25\%$ và đánh giá thấp bán kính trung bình ($0.500$ so với $0.667$).

<!--en:a62f8cb1-->
::: {.slide title="Kỳ vọng: khối tâm của một phân phối"}

<!--en:b9dd6c54-->
[Mômen bậc một và luật nhà thống kê vô thức]{.kicker}

<!--en:015272e4-->
- **Trung bình so với trung vị của phi tiêu:** $\mathbb{E}[R] = \int_0^1 r(2r)\,dr = \frac{2}{3} \approx 0.667$, nằm thấp hơn trung vị $\sqrt{0.5} \approx 0.707$ đôi chút vì cái đuôi trải dài bên trái kéo khối tâm dịch vào trong.

<!--en:93729bed-->
- **LOTUS và điều kiện tồn tại:** Hàm bất kỳ $g(X)$ được lấy trung bình trực tiếp theo $p(x)$ mà không cần tìm $p_{g(X)}$, miễn là $\int |g(x)|\,p(x)\,dx < \infty$.

<!--en:ce7fc577-->
::: {.slide title="Tính tuyến tính của kỳ vọng không cần giả thiết độc lập"}

<!--en:f337c0f6-->
[Đại số của kỳ vọng]{.kicker}

<!--en:617a9e42-->
**Mệnh đề (tính tuyến tính của kỳ vọng):** Với mọi biến ngẫu nhiên $X, Y$ có kỳ vọng hữu hạn và mọi hằng số $c, d \in \mathbb{R}$,

<!--en:f89e5627-->
- **Chứng minh tính cộng tính:** Đánh trọng số $x_i + y_j$ theo phân phối đồng thời $p_{ij} = P(X=x_i, Y=y_j)$ rồi lấy tổng biên riêng cho từng vế cho ta
  $$\sum_{i,j} (x_i + y_j)p_{ij} = \sum_i x_i \underbrace{\sum_j p_{ij}}_{p_X(x_i)} + \sum_j y_j \underbrace{\sum_i p_{ij}}_{p_Y(y_j)}$$

<!--en:c1415628-->
- **Vì sao tính chất này thiết yếu trong học sâu:**
  - $\mathbb{E}[X + Y] = \mathbb{E}[X] + \mathbb{E}[Y]$ vẫn đúng **ngay cả khi $X$ và $Y$ phụ thuộc chặt vào nhau**.
  - Kỳ vọng mất mát trung bình trên một minibatch có tương quan hoặc một chuỗi token luôn bằng trung bình cộng của từng mất mát kỳ vọng riêng lẻ.

<!--en:46148c86-->
::: {.slide title="Phương sai và độ lệch chuẩn"}

<!--en:8269df49-->
[Mômen trung tâm bậc hai]{.kicker}

<!--en:700c48d8-->
- **Quy tắc biến đổi affine:** Tịnh tiến thêm $d$ giữ nguyên độ phân tán, còn nhân tỷ lệ với $c$ nhân phương sai lên bình phương ($\mathrm{Var}(cX + d) = c^2\,\mathrm{Var}(X)$ và $\sigma_{cX + d} = |c|\,\sigma_X$).

<!--en:c086bfda-->
- **Các mốc chuẩn tính sẵn:** Bán kính phi tiêu $R$ có $\mathbb{E}[R^2] = 1/2 \implies \mathrm{Var}(R) = 1/2 - 4/9 = 1/18$ ($\sigma_R \approx 0.236$); phân phối đều $U(0, 1)$ có $\mathrm{Var}(U) = 1/3 - 1/4 = 1/12$.

<!--en:644c7896-->
::: {.slide title="Bất đẳng thức Markov: chặn đuôi chỉ từ kỳ vọng"}

<!--en:4fdee0af-->
[Tổ tiên của mọi cận tập trung]{.kicker}

<!--en:51a57a8b-->
- **Chứng minh một dòng:** Vì $X \ge t\,\mathbf{1}_{X \ge t}$ đúng tại từng điểm cho mọi kết quả $X \ge 0$, lấy kỳ vọng hai vế cho ngay $\mathbb{E}[X] \ge t\,P(X \ge t)$.

<!--en:51b99297-->
- **Quy tắc ngón tay cái và phả hệ:** Không quá $10\%$ một quần thể không âm có thể vượt quá $10\times$ mức trung bình của nó; áp dụng Markov cho $(X-\mu)^2$ sinh ra Chebyshev, và cho $e^{\lambda X}$ sinh ra Chernoff/Hoeffding.

<!--en:3455cb52-->
::: {.slide title="Bất đẳng thức Chebyshev và tính chặt ba nguyên tử"}

<!--en:8a5d2a6b-->
[Cận phương sai hai phía]{.kicker}

<!--en:996deb64-->
- **Mệnh đề (bất đẳng thức Chebyshev):** Với mọi $X$ có phương sai hữu hạn $\sigma_X^2 > 0$ và mọi $\alpha > 0$,
  $$P\bigl(|X - \mu_X| \ge \alpha\sigma_X\bigr) \le \frac{1}{\alpha^2}$$

<!--en:425ccea2-->
- **Chứng minh:** Áp dụng bất đẳng thức Markov cho biến không âm $Z = (X - \mu_X)^2$ (có kỳ vọng $\sigma_X^2$) tại ngưỡng $t = \alpha^2\sigma_X^2$.

<!--en:9b9cf5a2-->
- **Vì sao không thể làm chặt hơn $1/\alpha^2$:** Phân phối ba nguyên tử tại $a - 2, a, a + 2$ với xác suất $q, 1-2q, q$ có $\sigma_X = 2\sqrt{2q}$. Chọn $q = \frac{1}{2\alpha^2}$ đặt hai nguyên tử biên nằm đúng tại $\alpha\sigma_X = 2$, đạt dấu bằng tuyệt đối $P(|X - a| \ge \alpha\sigma_X) = 2q = 1/\alpha^2$.

<!--en:e5bdbc43-->
::: {.slide title="Đuôi trường hợp xấu nhất so với đuôi điển hình"}

<!--en:9428249a-->
[Chebyshev đối chiếu với các phân phối trơn]{.kicker}

<!--en:14c0f8d1-->
Bất đẳng thức Chebyshev buộc phải bao quát cả phân phối xấu nhất vốn dồn toàn bộ khối lượng đuôi nằm ngay trên ngưỡng $\pm \alpha\sigma$. Các phân phối trơn mỏng đi nhanh hơn rất nhiều:

<!--en:bb5bbe6d-->
| Khoảng cách tới kỳ vọng $|X - \mu|$ | Cận trên Chebyshev ($1/\alpha^2$) | Khoảng cách phi tiêu $R$ ($p(r)=2r$) | Phân phối Gauss $\mathcal{N}(\mu, \sigma^2)$ |

<!--en:cf42b50a-->
| $\ge 3\sigma$ ($\alpha = 3$) | $11.1\%$ | $0.0\%$ (nằm ngoài $[0,1]$) | $0.27\%$ |

<!--en:91d272de-->
**Giá trị của cận phi phân phối:** Tuy $1/\alpha^2$ khá lỏng trên một biến Gauss đơn lẻ, áp dụng nó lên trung bình mẫu $\bar{X}_n$ (có phương sai $\sigma^2/n$) đã đủ để chứng minh luật yếu số lớn cho *mọi* phân phối có phương sai hữu hạn.

<!--en:de1f58d9-->
::: {.slide title="Đuôi nặng và phân phối Cauchy"}

<!--en:c273b1d7-->
[Khi các mômen không tồn tại]{.kicker}

<!--en:221a93f8-->
- **Mômen bậc hai vô hạn ($\mathbb{E}[X^2] = \infty$):** Vì đuôi giảm theo hàm đại số $1/(\pi x^2)$ nên $\int_{-L}^L x^2 p(x)\,dx = \frac{2}{\pi}(L - \arctan L) \to \infty$.

<!--en:91dcc427-->
- **Kỳ vọng không xác định ($\mathbb{E}[|X|] = \infty$):** Vì $\int_{-L}^L |x|\,p(x)\,dx = \frac{1}{\pi}\log(1+L^2) \to \infty$ nên lấy giới hạn bất đối xứng $[-L, 2L]$ làm dịch $\int x\,p(x)\,dx \to \frac{\log 2}{\pi} \approx 0.221$.

<!--en:d1d0b38f-->
::: {.slide title="Khi phép lấy trung bình thất bại: mẫu Gauss so với mẫu Cauchy"}

<!--en:f53a25b4-->
[Luật số lớn sụp đổ]{.kicker}

<!--en:e545dc7a-->
- **Những cú nhảy thảm khốc:** Khi $n$ tăng tới $10^5$, trung bình trượt Gauss lắng êm về $0$ ở tốc độ $1/\sqrt{n}$, trong khi trung bình trượt Cauchy hứng chịu những cú giật cỡ $O(1)$ bất cứ khi nào gặp một mẫu cực đoan ở đuôi.

<!--en:f8cf5308-->
- **Tính bất biến thang đo của trung bình Cauchy:** Trung bình cộng của $n$ mẫu Cauchy chuẩn độc lập có *đúng cùng phân phối* với một mẫu Cauchy đơn lẻ ($P(|\bar{X}_{1000}| > 1) = 0.50$, giống hệt $P(|X_1| > 1) = 0.50$).

<!--en:f6f22062-->
- **Tác động tới học sâu:** Khi nhiễu gradient SGD minibatch mang đuôi nặng luật lũy thừa ($P(|X| > t) \sim t^{-\alpha}$ với $\alpha < 2$), lấy trung bình ngây thơ thất bại và cần dùng gọt gradient.

<!--en:d3b10bd0-->
::: {.slide title="Kiểm tra khái niệm: hàm mật độ, phân vị và cận đuôi"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:294413a6-->
Hãy kiểm tra trực giác qua ba phép tính nền tảng của mục này:

<!--en:f8ca750e-->
1. **Bộ lấy mẫu luật lũy thừa và gọt ngưỡng:** Cho $p(x) = 1/x^2$ với $x \ge 1$ (bằng $0$ ở nơi khác). Hàm CDF $F(x)$, bộ lấy mẫu biến đổi ngược $X = F^{-1}(U)$ và kỳ vọng $\mathbb{E}[X]$ của nó bằng bao nhiêu?

<!--en:95f93e65-->
2. **Phương sai affine và Chebyshev:** Nếu $\mathrm{Var}(X) = 2$ thì $\mathrm{Var}(3X - 7)$ bằng bao nhiêu? Với biến ngẫu nhiên bất kỳ có $\sigma_X > 0$, xác suất lớn nhất có thể để $|X - \mu_X| \ge 4\sigma_X$ là bao nhiêu?

<!--en:1e52ac85-->
3. **Khởi tạo He và biến Gauss chỉnh lưu:** Với đầu ra ReLU $Y = \max(0, X)$ có $X \sim \mathcal{N}(0, 1)$, hãy dùng tính đối xứng ($X^2 = Y^2 + \min(0, X)^2$) để tìm $\mathbb{E}[Y^2]$. Vì sao khởi tạo He nhân phương sai trọng số với $2$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:caf5621d-->
1. $F(x) = \int_1^x t^{-2}\,dt = 1 - 1/x$ với $x \ge 1$. Giải $1 - 1/x = U$ cho bộ lấy mẫu **$X = 1/(1 - U)$** (trung vị $= 2$). Kỳ vọng $\int_1^\infty x(1/x^2)\,dx = [\log x]_1^\infty = \boldsymbol{\infty}$ (gọt tại ngưỡng $c$ cho kỳ vọng hữu hạn $1 + \log c$).

<!--en:656b584f-->
2. $\mathrm{Var}(3X - 7) = 3^2 \mathrm{Var}(X) = \mathbf{18}$ (tịnh tiến biến mất, hệ số nhân bình phương). Theo Chebyshev, $P(|X - \mu_X| \ge 4\sigma_X) \le 1/4^2 = \mathbf{1/16 = 6.25\%}$.

<!--en:2f250402-->
3. Vì $\mathbb{E}[X^2] = 1$ và $Y^2$ cùng phân phối với $\min(0, X)^2$ đồng thời $Y \cdot \min(0, X) = 0$, ta có $2\mathbb{E}[Y^2] = 1 \implies \boldsymbol{\mathbb{E}[Y^2] = 1/2}$. Khởi tạo He nhân phương sai trọng số với $2$ để khôi phục mômen bậc hai đơn vị của kích hoạt qua các tầng.

<!--en:a0938641-->
::: {.slide title="Tóm tắt: biến ngẫu nhiên, mômen và phần đuôi"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:b4bb6742-->
| Khái niệm | Định nghĩa / quy tắc toán học | Mốc chuẩn phi tiêu ($R$ trên đĩa đơn vị) | Vai trò trong học sâu |

<!--en:4714054b-->
| **Mật độ xác suất $p(x)$** | $P(a < X \le b) = \int_a^b p(x)\,dx$, $p \ge 0$, $\int p = 1$ | $p(r) = 2r$ trên $[0, 1]$ ($P(R = r) = 0$) | Biểu diễn liên tục, trọng số và nhiễu |

<!--en:591d6529-->
| **CDF và đạo hàm** | $F(x) = P(X \le x) = \int_{-\infty}^x p(t)\,dt$, $F'(x) = p(x)$ | $F(r) = r^2$, $P(R > 0.5) = 1 - 0.5^2 = 0.75$ | Thống nhất biến liên tục, rời rạc và hỗn hợp (ReLU) |

<!--en:a8bfa667-->
| **Bộ lấy mẫu biến đổi ngược** | $X = F^{-1}(U)$ với $U \sim \mathrm{Unif}(0, 1)$ có CDF $F$ | $R = \sqrt{U}$ (trung vị $F^{-1}(0.5) \approx 0.707$) | Lấy mẫu phân phối 1D tùy ý và hiệu chuẩn |

<!--en:511f91d9-->
| **Kỳ vọng và tính tuyến tính** | $\mathbb{E}[g(X)] = \int g(x)p(x)\,dx$; $\mathbb{E}[X+Y] = \mathbb{E}[X]+\mathbb{E}[Y]$ | $\mathbb{E}[R] = \int_0^1 2r^2\,dr = 2/3 \approx 0.667$ | Rủi ro thực nghiệm và gradient SGD không chệch |

<!--en:579e8d8c-->
| **Phương sai và co giãn affine** | $\mathrm{Var}(X) = \mathbb{E}[X^2] - \mu^2$; $\mathrm{Var}(cX+d) = c^2\mathrm{Var}(X)$ | $\mathbb{E}[R^2] = 1/2 \implies \mathrm{Var}(R) = 1/18$ | Kiểm soát thang kích hoạt và chuẩn hóa theo tầng |

<!--en:2a4eacc5-->
| **Cận Markov và Chebyshev** | $P(X \ge t) \le \mathbb{E}[X]/t$; $P(\|X-\mu\| \ge \alpha\sigma) \le 1/\alpha^2$ | Đuôi $2\sigma$ thực so với cận: $3.8\% \le 25\%$ | Bảo chứng hội tụ và chặn đuôi phi phân phối |

<!--en:82b9d9ab-->
| **Đuôi nặng (Cauchy)** | Suy giảm đại số $p(x) \sim x^{-(\alpha+1)}$ ($\mathbb{E}[\|X\|^k] = \infty, k \ge \alpha$) | Cauchy ($\alpha=1$): không kỳ vọng/phương sai, $\bar{X}_n \stackrel{d}{=} X_1$ | Gọt gradient dưới nhiễu SGD đuôi nặng |
