<!--en:101c63b8-->
# Thông tin tương hỗ

<!--en:e42daee2-->
Các mục trước đã so sánh hai phân phối xác suất trên cùng một biến, chẳng hạn phân phối dữ liệu và phân phối mô hình. Tuy nhiên, rất nhiều câu hỏi trong học sâu lại xoay quanh một cặp biến: một bức ảnh cùng dòng chú thích của nó, hai mảnh cắt từ cùng một tấm hình, hoặc một câu văn và bản dịch tương ứng. Biến này cho ta biết bao nhiêu thông tin về biến kia?

<!--en:0443e33a-->
Thước đo phụ thuộc quen thuộc nhất là hệ số tương quan chỉ phát hiện được các quan hệ tuyến tính. Hãy xét $X\sim\mathcal N(0,1)$ và đặt $Y=X^2+0.3\,\epsilon$, trong đó $\epsilon\sim\mathcal N(0,1)$ là nhiễu độc lập. Vì hàm $X^3$ đối xứng lẻ quanh số không nên $\textrm{Cov}(X,Y)=\mathbb{E}[X^3]=0$, kéo theo hệ số tương quan giữa $X$ và $Y$ bằng không. Thế nhưng $X$ gần như quyết định hoàn toàn $Y$: một khi biết $X$, giá trị $Y$ chỉ còn dao động bởi nhiễu có độ lệch chuẩn $0.3$, trong khi xét riêng lẻ thì $Y$ trải rộng từ khoảng $0$ đến $9$. Đại lượng mà chúng ta định nghĩa trong mục này nắm bắt sự phụ thuộc ấy ngay lập tức: thậm chí nó còn ghi nhận lượng thông tin chung cho cặp biến trên cao hơn cả một cặp biến chuẩn Gauss hai chiều có hệ số tương quan $0.9$.

<!--en:c98899c8-->
Thứ ta mong muốn là một thước đo bằng không khi và chỉ khi hai biến độc lập, tăng lên khi mức độ phụ thuộc chặt hơn và giữ bất biến khi một trong hai biến được biểu diễn lại trong hệ tọa độ khác. Chúng ta đã có sẵn đúng công cụ cần thiết để xây dựng nó: phân kỳ KL $D_{\textrm{KL}}(P\|Q)$ từ :numref:`sec_mdl-information_theory`, vốn theo bất đẳng thức Gibbs luôn không âm và chỉ triệt tiêu khi $P=Q$. Chọn $P$ là phân phối đồng thời thực sự của cặp biến và chọn $Q$ là phân phối tích mà cặp biến sẽ tuân theo nếu hai thành phần độc lập nhau sẽ cho ta *thông tin tương hỗ* $I(X;Y)$.

<!--en:3d10eb95-->
Định nghĩa thông tin tương hỗ rất ngắn gọn; giá trị thực sự của nó nằm ở những hệ quả suy ra từ định nghĩa ấy. Chúng ta sẽ thiết lập ba kết quả nền tảng. Thứ nhất, mọi phép xử lý trên một biến không bao giờ làm tăng thông tin tương hỗ của nó với bất kỳ biến nào khác, nên không tầng nào của mạng nơ-ron mang nhiều thông tin về đầu vào hơn tầng nằm ngay dưới nó. Thứ hai, một bộ phân loại không thể đạt tới tỷ lệ lỗi mục tiêu trừ khi đầu vào của nó mang tối thiểu một lượng thông tin nhất định về nhãn. Thứ ba, mất mát kiểm tra của bất kỳ mô hình xác suất nào cũng trực tiếp chứng nhận một cận dưới cho lượng thông tin đó. Sau đó ta chuyển sang hai câu hỏi nền tảng của Shannon (một kênh nhiễu tải được tối đa bao nhiêu thông tin và một bộ nén có mất mát cần giữ lại tối thiểu bao nhiêu), cùng câu hỏi thứ ba nảy sinh tự nhiên từ bài toán nén: một biểu diễn học được nên giữ lại những gì? Xuyên suốt mục này ta giả sử các phân phối nền đã biết; bài toán khó hơn là ước lượng thông tin tương hỗ chỉ từ các mẫu quan sát sẽ được giải quyết ở :numref:`sec_mdl-mi-estimation`.

<!--en:b2cdb548-->
Như các mục trước, ta làm việc theo đơn vị nat, với $1$ bit $=\ln 2\approx0.693$ nat. Mọi logarit đều là logarit tự nhiên; ta viết $\log$ trong công thức tổng quát và viết $\ln$ khi thay số tính toán cụ thể. Ta ký hiệu hàm entropy nhị phân là $H_b(p)=-p\log p-(1-p)\log(1-p)$.

<!--en:fe0861fb-->
## Thước đo mức độ phụ thuộc

<!--en:5668d440-->
Để giữ cho mọi định nghĩa luôn cụ thể, trước hết ta tính từng đại lượng trên cùng một bảng xác suất kích thước $2 \times 2$, bảng này sẽ quay lại làm ví dụ xuyên suốt toàn mục.

<!--en:5c4e12c1-->
### Entropy đồng thời và entropy có điều kiện

<!--en:eeb1e15c-->
Giả sử $X$ là một bit cân bằng, còn $Y$ là bản sao của $X$ bị lật ngẫu nhiên với xác suất $\delta=0.1$. Ta có thể đọc $X$ là bit gửi qua đường truyền có nhiễu và $Y$ là bit thu được, hoặc đọc $Y$ là nhãn nhị phân còn $X$ là đặc trưng nhiễu khớp với nhãn trong $90\%$ trường hợp. Vì bảng xác suất đối xứng nên không có kết quả nào dưới đây phụ thuộc vào cách diễn giải ta chọn. Đánh chỉ số hàng theo $x\in\{0,1\}$ và cột theo $y\in\{0,1\}$, phân phối đồng thời có dạng

<!--en:984850c3-->
và lấy tổng theo từng hàng, từng cột sẽ cho hai phân phối biên $p_X=p_Y=(\tfrac12,\tfrac12)$. Ta gọi cặp biến này là bài toán *bit bị lật*. Xuyên suốt chương, chỉ số dưới ghi tên biến của phân phối và được lược bỏ khi đối số đã làm rõ phân phối đang xét, chẳng hạn trong xác suất có điều kiện $p(y\mid x)$.

<!--en:09415ac1-->
Ngoài hai entropy riêng lẻ $H(X)$ và $H(Y)$, một cặp biến ngẫu nhiên còn có hai đại lượng entropy tự nhiên đã giới thiệu trong :numref:`subsec_mdl-joint-conditional-entropy`. *Entropy đồng thời* là entropy của cặp biến khi xem cả cặp như một biến ngẫu nhiên duy nhất (ở đây là biến có bốn kết cục):

<!--en:a08f5161-->
Đối với bảng trên, $H(X,Y)=-2(0.45\ln0.45)-2(0.05\ln0.05)=1.018$ nat. Giá trị này lớn hơn mức $0.693$ nat của một bit cân bằng đơn lẻ, nhưng nhỏ hơn mức $1.386$ nat của hai bit cân bằng độc lập.

<!--en:b22fd943-->
*Entropy có điều kiện* đo lượng bất ngờ còn sót lại ở $Y$ sau khi đã biết $X$. Nó bằng trung bình entropy của các hàng có điều kiện $p(y\mid x)=p_{X,Y}(x,y)/p_X(x)$:

<!--en:6e1c3fb8-->
Ở ví dụ bit bị lật, hai hàng có điều kiện là $(0.9,0.1)$ và $(0.1,0.9)$, mỗi hàng đều có entropy $H_b(0.1)=0.325$ nat, nên $H(Y\mid X)=0.325$ nat. Ngay cả sau khi quan sát $X$, biến $Y$ vẫn còn giữ $0.325$ nat trong tổng số $0.693$ nat bất ngờ ban đầu.

<!--en:cd05760f-->
Hãy để ý ba con số vừa tính thỏa mãn $1.018=0.693+0.325$. Đó chính là quy tắc dây chuyền $H(X,Y)=H(X)+H(Y\mid X)$ từ :numref:`subsec_mdl-joint-conditional-entropy`: độ bất ngờ của cả cặp bằng độ bất ngờ của $X$ cộng với phần bất ngờ tăng thêm của $Y$ khi đã biết $X$.

<!--en:7dc55780-->
### Thông tin tương hỗ

<!--en:6b7f5b0a-->
Entropy có điều kiện nắm bắt phần bất ngờ ở $Y$ mà $X$ không giải thích được. Thứ ta cần bây giờ là phần thông tin mà hai biến chia sẻ chung. Nếu $X$ và $Y$ độc lập, phân phối đồng thời của chúng sẽ là tích hai phân phối biên $P_X \otimes P_Y$, đặt xác suất $p_X(x)\,p_Y(y)$ vào mỗi ô. *Thông tin tương hỗ* chính là phân kỳ KL từ phân phối đồng thời thực tế tới phân phối tích độc lập đó:

<!--en:e68b25e0-->
Với bài toán bit bị lật, tích hai phân phối biên đặt $0.25$ vào mọi ô. Tỷ số giữa xác suất đồng thời và xác suất tích độc lập do đó bằng $0.45/0.25=1.8$ trên đường chéo nơi $X$ và $Y$ trùng nhau, và bằng $0.05/0.25=0.2$ ngoài đường chéo nơi hai biến lệch nhau. Lấy trung bình logarit các tỷ số này dưới phân phối đồng thời cho ta

<!--en:245c58e4-->
Các trường hợp trùng nhau xuất hiện thường xuyên gấp $1.8$ lần mức dự đoán khi độc lập, còn trường hợp lệch nhau chỉ xuất hiện bằng một phần năm; thông tin tương hỗ đơn giản là kỳ vọng logarit của hệ số chênh lệch này. Vì phân kỳ KL đồng thời đo chiều dài mã dôi thêm khi dùng sai mô hình (:numref:`sec_mdl-coding-compression`), $I(X;Y)$ chính là số nat bị lãng phí trên mỗi cặp nếu dùng một bộ mã xem $X$ và $Y$ độc lập nhau. Ta sẽ gặp lại đúng lượng phạt này ở :numref:`sec_diffusion-discrete` khi mạng dự đoán độc lập hai token bị che.

<!--en:98c5546c-->
Ta cũng có thể đọc :eqref:`eq_mdl-mut_ent_def` theo từng hàng một của bảng. Chia cả tử và mẫu cho $p_X(x)$ biến tỷ số thành $p(y\mid x)/p_Y(y)$, qua đó viết lại kỳ vọng trên các cặp thành trung bình theo $x$ của phân kỳ KL giữa phân phối có điều kiện và phân phối biên của $Y$:

<!--en:e9d68ba3-->
Ở dạng này, thông tin tương hỗ đo mức độ trung bình mà việc quan sát $x$ làm dịch chuyển phân phối của $Y$ ra xa phân phối biên của nó. Với bit bị lật, mỗi hàng có điều kiện $(0.9,0.1)$ hoặc $(0.1,0.9)$ nằm cách phân phối biên $(0.5,0.5)$ một khoảng $0.9\ln1.8+0.1\ln0.2=0.368$ nat. Góc nhìn bất đối xứng này đặc biệt tự nhiên khi hai biến đóng vai trò khác nhau – chẳng hạn đầu vào và đầu ra của một bộ mã hóa có nhiễu – và ta sẽ quay lại với nó trong :numref:`sec_mdl-information-bottleneck`.

<!--en:48512817-->
**Mệnh đề (các tính chất của thông tin tương hỗ).** *Với mọi cặp biến $(X,Y)$, ta có $I(X;Y)=I(Y;X)\ge0$, và dấu bằng xảy ra khi và chỉ khi $X$ và $Y$ độc lập. Khi các entropy liên quan đều hữu hạn,*

<!--en:b650beb7-->
**Chứng minh.** Hoán đổi $X$ và $Y$ giữ nguyên tỷ số trong :eqref:`eq_mdl-mut_ent_def`, chứng minh tính đối xứng. Tính không âm cùng điều kiện dấu bằng suy ra trực tiếp từ bất đẳng thức Gibbs áp dụng cho $P_{X,Y}$ và $P_X \otimes P_Y$: phân kỳ KL luôn không âm và chỉ bằng không khi và chỉ khi $p_{X,Y}(x,y) = p_X(x)\,p_Y(y)$ tại mọi nơi, tức đúng định nghĩa tính độc lập. Để thu được các đẳng thức liên hệ với entropy, ta tách logarit của thương thành ba số hạng rồi lấy kỳ vọng:

<!--en:cebdd00f-->
Thay quy tắc dây chuyền theo cả hai thứ tự $H(X,Y) = H(Y) + H(X \mid Y)=H(X)+H(Y\mid X)$ vào sẽ cho hai biểu thức còn lại. $\blacksquare$

<!--en:40bc1030-->
Như vậy $X$ tiết lộ về $Y$ đúng bấy nhiêu thông tin mà $Y$ tiết lộ về $X$. Đẳng thức cuối diễn giải thông tin tương hỗ như mức giảm độ bất định: quan sát $X$ kéo độ bất ngờ của $Y$ từ $H(Y)$ xuống còn $H(Y\mid X)$ (trong ví dụ bit bị lật là từ $0.693$ xuống $0.325$ nat). Tính không âm cũng kéo theo bất đẳng thức dưới cộng tính $H(X,Y)\le H(X)+H(Y)$, đạt dấu bằng duy nhất khi độc lập: một cặp biến không bao giờ chứa nhiều bất ngờ hơn tổng bất ngờ của hai thành phần xét riêng rẽ. :numref:`fig_mdl-mi-overlap` minh họa trực quan các quan hệ này; mỗi đẳng thức trong mệnh đề đơn giản là một cách tính diện tích phần giao nhau.

<!--en:23273e6a-->
![Thông tin tương hỗ $I(X;Y)$ biểu diễn qua phần giao của hai hình entropy $H(X)$ và $H(Y)$: hai phần trăng khuyết hai bên là các entropy có điều kiện $H(X\mid Y)$ và $H(Y\mid X)$, phần hợp là entropy đồng thời $H(X,Y)$, và ba công thức tương đương cho $I(X;Y)$ suy ra ngay khi đọc diện tích các miền.](../img/mdl-it-mi-overlap.svg)

<!--en:59ef5d84-->
Hàm `mutual_information` dưới đây lập trình công thức phân kỳ cho bất kỳ bảng phân phối đồng thời rời rạc nào và sẽ được dùng lại xuyên suốt mục. Ô mã đồng thời kiểm tra đẳng thức $I(X;Y) = H(Y) - H(Y\mid X)$ bằng cách lấy trung bình entropy các hàng.

<!--en:28d26b1e-->
Cả hai cách tính đều trả về $0.3681$ nat, tương đương $0.531$ bit: một bản sao cứ mười lần bị lật một lần vẫn truyền tải được hơn nửa bit thông tin về bản gốc.

<!--en:1e69c8a0-->
### Cặp biến Gauss

<!--en:5e9063de-->
Từ đầu mục đến giờ ta mới làm việc trên các bảng rời rạc, trong khi phần lớn biến số trong học sâu (kích hoạt, gradient và embedding) đều liên tục. Có một trường hợp liên tục giải được trọn vẹn bằng tay là phân phối chuẩn Gauss hai chiều. Nó sẽ đóng vai trò ví dụ xuyên suốt thứ hai và làm nền tảng cho cả đường cong tốc độ–độ méo lẫn nút thắt thông tin ở cuối mục này. Đối với hàm mật độ liên tục, entropy rời rạc được thay bằng entropy vi phân $h$ của :numref:`subsec_mdl-differential-entropy` vốn có thể nhận giá trị âm và phụ thuộc vào đơn vị đo. Định nghĩa thông tin tương hỗ qua phân kỳ KL tránh được cả hai nhược điểm đó. Vì các biến đổi đại số của quy tắc dây chuyền không hề dựa vào tính rời rạc, ta vẫn có $I(X;Y)=h(X)+h(Y)-h(X,Y)=h(Y)-h(Y\mid X)$ bất cứ khi nào các đại lượng liên quan hữu hạn, trong đó $h(Y\mid X)$ ký hiệu entropy vi phân của mật độ có điều kiện $p(y\mid x)$ lấy trung bình theo $x$.

<!--en:e8e3b1c9-->
**Mệnh đề (thông tin tương hỗ của cặp biến Gauss).** *Nếu $(X, Y)$ tuân theo phân phối Gauss hai chiều với phương sai $\sigma_X^2,\sigma_Y^2>0$ và hệ số tương quan $\rho$ thỏa mãn $\rho^2<1$, thì*

<!--en:66c57ba9-->
**Chứng minh.** Ta dùng công thức $I(X;Y)=h(Y)-h(Y\mid X)$. Một biến Gauss có phương sai $\sigma^2$ mang entropy vi phân $\tfrac12\log(2\pi e\sigma^2)$ (:numref:`subsec_mdl-gaussian-max-entropy`), nên $h(Y)=\tfrac12\log(2\pi e\sigma_Y^2)$. Khi lấy điều kiện theo $X=x$, biến $Y$ vẫn là biến Gauss với phương sai $\sigma_Y^2(1-\rho^2)$ không phụ thuộc vào $x$. Đây chính là phương sai phần dư còn lại sau khi trừ đi dự đoán tuyến tính tốt nhất của $Y$ từ $X$, và với phân phối Gauss hai chiều thì phần dư đó độc lập hoàn toàn với $X$ (:numref:`subsec_mdl-mvn-conditioning`). Suy ra $h(Y\mid X)=\tfrac12\log\big(2\pi e\sigma_Y^2(1-\rho^2)\big)$, và lấy hiệu hai đại lượng cho ngay $-\tfrac12\log(1-\rho^2)$. $\blacksquare$

<!--en:dcab4b28-->
Kết quả chỉ phụ thuộc duy nhất vào $1-\rho^2$, tức tỷ phần phương sai của $Y$ chưa được $X$ giải thích. Hãy để ý rằng đơn vị đo của $Y$ đã tự triệt tiêu sạch: đây là hình ảnh hé lộ đầu tiên của tính bất biến hệ tọa độ sẽ được chứng minh tổng quát ở :numref:`sec_mdl-mi-nonlinear-correlation`.

<!--en:0c118726-->
Khi $\rho = 0$, hai biến độc lập và $I(X;Y) = 0$. Khi $\rho \to \pm 1$, mật độ đồng thời bẹp xuống một đường thẳng và $I(X;Y) \to \infty$. Nằm giữa hai cực đó, $\rho = 0.5$ cho $0.144$ nat, $\rho = 0.9$ cho $0.830$ nat và $\rho = 0.99$ cho $1.959$ nat. Phân phối Gauss hai chiều có hai biên chuẩn tắc cùng $\rho=0.9$ sẽ xuất hiện lặp đi lặp lại trong toàn mục; ta gọi gọn nó là *cặp Gauss tại $\rho=0.9$*.

<!--en:4b21b2dd-->
Như giới hạn $\rho \to \pm 1$ cho thấy, thông tin tương hỗ hoàn toàn có thể bằng vô cùng. Hiện tượng này sẽ quay lại hai lần về sau: đối với các tầng tất định của mạng nơ-ron và đối với bộ mã hóa của nút thắt thông tin. Nếu $Y=X$ với biến ngẫu nhiên liên tục $X$, việc biết $X$ sẽ ấn định cứng $Y$ tới vô hạn chữ số thập phân, và điều tương tự vẫn xảy ra bất cứ khi nào $Y$ là một hàm tất định của $X$ không tập trung xác suất dương vào điểm đơn lẻ nào. Ngược lại, thông tin tương hỗ không bao giờ tiến ra vô cùng khi $Y$ rời rạc và có entropy hữu hạn: khi đó $I(X;Y)=H(Y)-H(Y\mid X)\le H(Y)$ bất kể $X$ là gì, với $H(Y\mid X)$ là trung bình theo $x$ của entropy phân phối $p(\cdot\mid x)$. Chẳng hạn với biến chuẩn tắc $X$, dấu của $X$ mang đúng $\ln 2$ nat. Chính ngưỡng trần này khóa phân kỳ Jensen–Shannon của :numref:`sec_basic_gan` ở mức tối đa $\ln 2$: như đã chỉ ra tại đó, phân kỳ Jensen–Shannon bằng đúng thông tin tương hỗ giữa một mẫu dữ liệu và nhãn nhị phân cho biết mẫu ấy đến từ nguồn thực hay giả.

<!--en:b4dc2f6a-->
### Thông tin tương hỗ điểm

<!--en:5f9e5e7b-->
Thông tin tương hỗ lấy trung bình trên toàn bộ các cặp kết cục nên che khuất mất cặp cụ thể nào tạo ra sự phụ thuộc. Nhiều khi điều ta quan tâm lại nằm ở một cặp riêng lẻ: liệu việc nhìn thấy từ *new* có làm từ kế tiếp là *york* dễ xuất hiện hơn hẳn ngẫu nhiên hay không? Biểu thức dưới dấu tổng trong :eqref:`eq_mdl-mut_ent_def` trả lời trực tiếp câu hỏi này. Đó là *thông tin tương hỗ điểm*,

<!--en:197f55d6-->
dùng để so sánh tần suất xuất hiện thực tế của cặp cụ thể $(x, y)$ với tần suất dự kiến nếu $X$ và $Y$ độc lập. Giá trị pmi dương cho biết hai kết cục hút nhau (đồng xuất hiện nhiều hơn mức ngẫu nhiên), giá trị pmi âm cho biết chúng đẩy nhau, còn $I(X;Y) = \mathbb{E}_{(x,y) \sim P_{X,Y}}[\textrm{pmi}(x,y)]$ là lực hút trung bình trên toàn phân phối. Với bài toán bit bị lật, pmi bằng $\ln1.8=+0.588$ tại hai ô trùng nhau và bằng $\ln0.2=-1.609$ tại hai ô lệch nhau – chính là hai giá trị logarit ta đã lấy trung bình ở trên.

<!--en:cf3a3aaf-->
Thông tin tương hỗ điểm là công cụ kinh điển trong xử lý ngôn ngữ tự nhiên :cite:`Church.Hanks.1990`, giúp tách các *kết hợp từ cố định* – những cặp từ tự nhiên gắn bó với nhau – khỏi những cặp từ đồng xuất hiện đơn thuần chỉ vì cả hai đều là từ thông dụng. Giả sử ta đếm các cặp từ liên tiếp (bigram) trong một kho ngữ liệu nhỏ và thống kê số lần mỗi từ *new*, *machine*, *the* đứng ngay trước *york*, *learning* hoặc *day*:

<!--en:79e8a1bc-->
| số lần xuất hiện | york | learning | day |

<!--en:800fba53-->
| **new** | 38 | 3 | 9 |

<!--en:b25b4118-->
| **machine** | 1 | 46 | 3 |

<!--en:cc61eb68-->
| **the** | 11 | 21 | 168 |

<!--en:6333785b-->
Số đếm thô rất dễ đánh lừa trực giác ở đây. Cặp "the day" xuất hiện áp đảo nhất ($168$ lần so với $38$ lần của "new york") đơn giản vì cả *the* lẫn *day* đều là những từ có tần suất cao. Đoạn mã dưới đây chia tần suất đồng thời của từng ô cho tích hai tần suất biên, in ra giá trị pmi của bốn cặp tiêu biểu và báo cáo thông tin tương hỗ của toàn bảng.

<!--en:caa3d330-->
Ngay sau khi hiệu chỉnh theo tần suất biên, các kết hợp từ thực thụ lập tức nổi lên dẫn đầu: "new york" đạt $1.52$ nat và "machine learning" đạt $1.37$ nat, trong khi cặp xuất hiện dày đặc "the day" chỉ đạt $0.34$ nat. Ở chiều ngược lại, "the york" nhận giá trị âm $-1.11$ nat, tức ít xuất hiện hơn khoảng ba lần so với dự đoán độc lập. Thông tin tương hỗ toàn bảng là $0.41$ nat, tóm lược mức độ ràng buộc trung bình của từ đứng trước lên từ đứng sau. Chính phép hiệu chỉnh tần suất biên này tái xuất hiện trong các mô hình nhúng từ học được ([:numref:`sec_word2vec`]{.content-hidden when-profile="staging"}[:numref:`sec_lm_word_embeddings`]{.content-visible when-profile="staging"}): khi huấn luyện mô hình skip-gram phân biệt các cặp từ lân cận quan sát được với $K$ cặp từ ghép ngẫu nhiên, ta đã ngầm phân tích nhân tử ma trận thông tin tương hỗ điểm dịch mức $\textrm{pmi}(x,y)-\log K$ :cite:`Levy.Goldberg.2014`, như bài tập :exref:`ex_mdl-mutual-information-negative-sampling-pmi` của :numref:`sec_mdl-mi-estimation` sẽ chứng minh.

<!--en:84bb4f3c-->
### Thông tin tương hỗ và hệ số tương quan

<!--en:0e5d3d2c-->
Hệ số tương quan $\rho(X,Y)=\textrm{Cov}(X,Y)/(\sigma_X\sigma_Y)$ trong :numref:`sec_mdl-joint-distributions` chỉ phát hiện được sự phụ thuộc tuyến tính: điều kiện $\rho(X,Y)=0$ hoàn toàn không kéo theo tính độc lập. Ngược lại, thông tin tương hỗ triệt tiêu khi và chỉ khi hai biến thực sự độc lập. Quay lại ví dụ mở đầu mục sẽ làm rõ sự khác biệt này bằng con số cụ thể.

<!--en:a3b51e4e-->
Xét $X \sim \mathcal{N}(0, 1)$ và $Y = X^2 + 0.3\,\epsilon$ với nhiễu độc lập $\epsilon \sim \mathcal{N}(0,1)$ – một cặp biến có tương quan tuyến tính $\rho=0$. Viết $I(X;Y)=h(Y)-h(Y\mid X)$ cho phép ta tính thông tin tương hỗ chỉ qua các tích phân một chiều. Khi lấy điều kiện theo $X=x$, phần ngẫu nhiên duy nhất còn lại trong $Y$ là nhiễu cộng tính, mà phép tịnh tiến phân phối đi hằng số đã biết $x^2$ không làm đổi entropy vi phân, nên $h(Y\mid X)=h(0.3\,\epsilon)=\tfrac12\ln(2\pi e\cdot0.09)=0.215$ nat. Trước khi tính số $h(Y)$, ta có thể chặn trên nó bằng giải tích: biến $Y$ có phương sai $\textrm{Var}(X^2)+0.09=2.09$, và trong mọi mật độ có cùng phương sai thì phân phối Gauss đạt entropy vi phân lớn nhất (:numref:`subsec_mdl-gaussian-max-entropy`), suy ra $h(Y)\le\tfrac12\ln(2\pi e\cdot2.09)=1.79$ nat và do đó $I(X;Y)\le1.79-0.215=1.57$ nat. Vì mật độ biên của $Y$ là tích phân trộn liên tục theo $x$, $p_Y(y)=\int\mathcal N(x;0,1)\,\mathcal N(y;x^2,0.09)\,dx$, không có biểu thức dạng đóng, ta lấy tích phân số để thu được $h(Y)$.

<!--en:52ac87e2-->
Cặp biến này chia sẻ $1.141$ nat. Con số ấy nằm thấp hơn đáng kể so với cận trên Gauss $1.57$ nat vì mật độ của $Y$ (tập trung dày gần số không kèm đuôi phải kéo dài) khác rất xa hình chuông Gauss. Đồng thời, nó vẫn vượt xa mức $0.830$ nat của cặp Gauss tại $\rho=0.9$, mặc dù tương quan tuyến tính của nó bằng không. :numref:`fig_mdl-mi-corr-vs-mi` đặt cả ba trường hợp cạnh nhau để đối chiếu.

<!--en:a69280fc-->
![So sánh ba cặp biến qua hệ số tương quan và qua thông tin tương hỗ. (a) Cặp biến Gauss có hệ số tương quan $0.9$. (b) Quan hệ $Y=X^2+0.3\epsilon$ có tương quan triệt tiêu do tính đối xứng dù $X$ gần như xác định hoàn toàn $Y$; lưu ý thang chia trục tung khác biệt ở hình (b). (c) Một cặp biến độc lập. Hệ số tương quan không phân biệt nổi (b) với (c), trong khi thông tin tương hỗ xếp (b) cao hơn cả (a).](../img/mdl-it-mi-corr-vs-mi.svg)

<!--en:190ed4d7-->
Hệ số tương quan và thông tin tương hỗ còn khác nhau ở một điểm căn bản thứ hai: cách chúng biến đổi khi đổi hệ tọa độ. Đo nhiệt độ theo độ Fahrenheit thay vì độ Celsius, hay ghi chép giá cả trên thang logarit, không làm thay đổi chút nào lượng thông tin mà biến đó mang lại về các đại lượng khác, nên một thước đo phụ thuộc có cơ sở nguyên lý vững chắc phải giữ bất biến.

<!--en:c93a9b4c-->
**Mệnh đề (bất biến tái tham số hóa).** *Giả sử $\phi$ và $\psi$ là hai ánh xạ khả nghịch trên miền giá trị của $X$ và của $Y$. Khi đó $I(\phi(X);\psi(Y))=I(X;Y)$.*

<!--en:23df772b-->
**Chứng minh.** Đối với biến rời rạc, các ánh xạ khả nghịch đơn thuần chỉ đặt lại nhãn cho các kết cục: phân phối đồng thời của $(\phi(X), \psi(Y))$ gán cùng xác suất như phân phối của $(X, Y)$ cho các kết cục đã đổi nhãn, giữ nguyên tổng trong :eqref:`eq_mdl-mut_ent_def`. Đối với biến liên tục, ta chứng minh trường hợp trơn tại đây để thấy rõ cơ chế triệt tiêu, còn :numref:`subsec_mdl-dpi` sẽ gỡ bỏ giả thiết trơn. Giả sử $\phi$ và $\psi$ khả vi liên tục cùng với ánh xạ ngược khả vi liên tục, thực hiện đổi biến $(x, y) \mapsto (\phi(x), \psi(y))$. Mật độ đồng thời của cặp biến mới tại $(\phi(x),\psi(y))$ bằng $p_{X,Y}(x,y)\,|\det D\phi(x)|^{-1}|\det D\psi(y)|^{-1}$, trong khi hai mật độ biên cũng nhân thêm đúng hai thừa số $|\det D\phi(x)|^{-1}$ và $|\det D\psi(y)|^{-1}$. Các định thức ma trận Jacobi này tự giản ước hoàn toàn trong tỷ số mật độ, nên hàm dưới dấu tích phân của :eqref:`eq_mdl-mut_ent_def` nhận cùng giá trị tại các điểm tương ứng và kỳ vọng không đổi. Một tập điểm ngoại lệ có xác suất bằng không – chẳng hạn gốc tọa độ đối với phép lập phương $x\mapsto x^3$ – không làm thay đổi giá trị tích phân. $\blacksquare$

<!--en:94da0b0b-->
Entropy vi phân không có tính bất biến này vì thừa số định thức Jacobi của nó không có mẫu số đối ứng để triệt tiêu, và đó là lý do $h$ phụ thuộc vào đơn vị đo. Hệ số tương quan chỉ bảo toàn (sai khác dấu) dưới các phép biến đổi affine. Chẳng hạn khi áp dụng song ánh $x\mapsto x^3$ lên tọa độ thứ nhất của cặp Gauss tại $\rho=0.9$, thông tin tương hỗ giữ nguyên ở mức $0.830$ nat, trong khi hệ số tương quan tụt từ $0.9$ xuống còn $3\rho/\sqrt{15}=0.697$ (do $\mathbb{E}[X^3Y]=3\rho$ và $\textrm{Var}(X^3)=15$ với biến chuẩn tắc $X$). Thông tin tương hỗ đặt câu hỏi liệu hai biến có mang thông tin về nhau trong *bất kỳ* hệ tọa độ nào hay không, chứ không hỏi liệu chúng có tình cờ xếp dọc theo một đường thẳng hay không.

<!--en:49768418-->
## Xử lý dữ liệu và dự đoán

<!--en:c38ba4fc-->
Bây giờ chúng ta thiết lập ba kết quả đã hứa ở đoạn mở đầu. Hai kết quả đầu là những giới hạn bất khả vượt qua: xử lý dữ liệu không thể tự tạo thêm thông tin, còn dự đoán chính xác đòi hỏi tối thiểu một lượng thông tin nhất định. Cả hai đều suy ra từ một đồng nhất thức duy nhất là quy tắc dây chuyền cho thông tin tương hỗ. Kết quả thứ ba biến mất mát entropy chéo của bất kỳ mô hình xác suất nào thành cận dưới trực tiếp cho lượng thông tin do đầu vào của nó mang lại.

<!--en:f53934d2-->
### Thông tin tương hỗ có điều kiện và quy tắc dây chuyền

<!--en:5397a8eb-->
Ta hãy nối dài bài toán bit bị lật thêm một chặng nữa. Giả sử biến $Z$ được tạo ra bằng cách lật $Y$ thêm một lần độc lập với xác suất $0.2$ – tức một bit cân bằng truyền qua hai đường dây có nhiễu mắc nối tiếp, hoặc một nhãn đi kèm đặc trưng nhiễu rồi tới bản sao nhiễu của đặc trưng đó (:numref:`fig_mdl-it-bsc-chain`). Hai lần lật nối tiếp tương đương một lần lật gộp: bit thu được ở cuối bị đảo ngược khi và chỉ khi đúng một trong hai đường dây lật nó, xảy ra với xác suất $0.1\cdot0.8+0.9\cdot0.2=0.26$. Cặp $(X,Z)$ do đó là bài toán bit bị lật với $\delta=0.26$, cho $I(X;Z)=\ln2-H_b(0.26)=0.120$ nat. Đường dây nhiễu thứ hai đã xóa mất hai phần ba trong tổng số $0.368$ nat mà $Y$ từng mang theo.

<!--en:22e280fd-->
![Hai lần lật nối tiếp: bit cân bằng $X$ bị lật với xác suất $0.1$ sinh ra $Y$, rồi $Y$ bị lật với xác suất $0.2$ sinh ra $Z$; hai chặng lật hợp lại thành một phép lật duy nhất có xác suất $0.26$. Lần lật thứ hai làm mất hai phần ba lượng thông tin, và đẳng thức $I(X;Z\mid Y)=0$ diễn đạt việc $Z$ không biết thêm điều gì về $X$ ngoài những gì $Y$ đã biết.](../img/mdl-it-bsc-chain.svg)

<!--en:d1a95bb9-->
Khi có ba biến, một câu hỏi mới nảy sinh: $X$ và $Y$ còn chia sẻ bao nhiêu thông tin một khi đã biết trước $Z$? Cũng giống như entropy có phiên bản có điều kiện, thông tin tương hỗ cũng vậy:

<!--en:873d43c4-->
trong đó $H(X\mid Y,Z)$ là entropy có điều kiện của $X$ khi biết cặp $(Y,Z)$. Viết từng entropy có điều kiện dưới dạng kỳ vọng rồi gộp các biểu thức logarit lại cho ta dạng phân kỳ $I(X; Y \mid Z) = \mathbb{E}_{z}\big[D_{\textrm{KL}}(P_{X,Y \mid z}\,\|\, P_{X \mid z} \otimes P_{Y \mid z})\big]$, đơn giản là thông tin tương hỗ thông thường lấy trung bình trên các phân phối có điều kiện ứng với từng giá trị $z$. Vì là kỳ vọng của các phân kỳ KL nên $I(X; Y \mid Z)$ luôn không âm, và bằng không khi và chỉ khi $X$ và $Y$ độc lập có điều kiện khi biết $Z$.

<!--en:852dd854-->
Định nghĩa này cho phép tách lượng thông tin mà cặp $(Y,Z)$ mang lại về $X$ thành hai phần. Trừ rồi cộng thêm $H(X\mid Z)$ vào biểu thức $I(X;Y,Z)=H(X)-H(X\mid Y,Z)$ cho ta

<!--en:4e9e1e79-->
Đồng nhất thức này là *quy tắc dây chuyền cho thông tin tương hỗ*, đúng hoàn toàn tổng quát khi viết từng số hạng ở dạng phân kỳ KL. Diễn đạt bằng lời, lượng thông tin mà cặp $(Y,Z)$ cho biết về $X$ bằng phần mà $Z$ cho biết cộng thêm phần mà $Y$ bổ sung sau khi đã biết $Z$. Ta cũng có thể lấy điều kiện theo $Y$ trước hoàn toàn tương đương. Với bài toán hai lần lật nối tiếp, hai thứ tự tách cùng một tổng thông tin theo hai cách khác nhau. Vì $Z$ sinh ra từ $Y$ và nhiễu độc lập, một khi biết $Y$ thì $Z$ không bổ sung thêm chút gì về $X$: $I(X;Z\mid Y)=0$, nên đặt $Y$ trước cho $I(X;Y,Z)=I(X;Y)+0=0.368$ nat. Đặt $Z$ trước lại tách cùng $0.368$ nat đó thành $I(X;Z)+I(X;Y\mid Z)=0.120+I(X;Y\mid Z)$, suy ra $I(X;Y\mid Z)=0.248$ nat. Ở đây việc lấy điều kiện theo $Z$ làm giảm phần thông tin mà $Y$ tiết lộ thêm về $X$, bởi $Z$ đã nắm giữ sẵn một phần thông tin đó rồi. Tuy nhiên, như ta sẽ thấy ngay ở tiểu mục kế tiếp, phép lấy điều kiện cũng có thể làm *tăng* thông tin tương hỗ.

<!--en:d2282988-->
### Bất đẳng thức xử lý dữ liệu

<!--en:3f8a6e7a-->
Trong mạng nơ-ron, mỗi tầng ẩn được tính từ tầng nằm ngay dưới nó, còn tầng dưới lại được tính từ đầu vào. Liệu một chuỗi tính toán như vậy có bao giờ tự tạo ra được thông tin về đầu vào mà tầng trước đó chưa từng chứa hay không? Với hai đường dây nhiễu nối tiếp câu trả lời là không, và lý do hoàn toàn không giới hạn riêng cho dữ liệu nhị phân.

<!--en:c14ceaab-->
Ba biến ngẫu nhiên $X, Y, Z$ lập thành một *chuỗi Markov*, ký hiệu $X \to Y \to Z$, khi $Z$ chỉ phụ thuộc vào $(X, Y)$ thông qua riêng $Y$, nghĩa là $p(z \mid x, y) = p(z \mid y)$. Điều kiện này nắm bắt chính xác cấu trúc của mọi quá trình xử lý tuần tự: $Y$ được sinh ra từ $X$ (qua phép đo, ánh xạ đặc trưng hay tầng ẩn), rồi $Z$ được tính chỉ từ $Y$, có thể kèm thêm nguồn ngẫu nhiên mới độc lập. Một cách tương đương, $X$ và $Z$ độc lập có điều kiện khi biết $Y$, tức $I(X; Z \mid Y) = 0$.

<!--en:0280bcdf-->
**Mệnh đề (bất đẳng thức xử lý dữ liệu).** *Nếu $X \to Y \to Z$ là một chuỗi Markov và các entropy liên quan đều hữu hạn, thì*

<!--en:62d792b6-->
*đạt dấu bằng khi và chỉ khi $I(X; Y \mid Z) = 0$, tức khi và chỉ khi $X \to Z \to Y$ cũng là một chuỗi Markov* :cite:`Cover.Thomas.1999`.

<!--en:29c52487-->
**Chứng minh.** Khai triển $I(X; Y, Z)$ theo quy tắc dây chuyền ở cả hai thứ tự:

<!--en:cbde2c4e-->
Theo tính chất Markov, số hạng cuối ở vế phải triệt tiêu, còn lại $I(X; Z) = I(X; Y) - I(X; Y \mid Z) \leq I(X; Y)$ vì thông tin tương hỗ có điều kiện luôn không âm. Dấu bằng xảy ra khi và chỉ khi $I(X; Y \mid Z) = 0$. $\blacksquare$

<!--en:77a85d9d-->
Không một phép biến đổi nào thực hiện trên $Y$, dù tất định hay ngẫu nhiên hóa, có thể làm tăng lượng thông tin mà nó mang theo về $X$. Với hai lần lật bit nối tiếp, bất đẳng thức đơn giản ghi nhận $0.120 \le 0.368$.

<!--en:16d0730e-->
Hãy lưu ý rằng bất đẳng thức này dựa chặt chẽ vào cấu trúc chuỗi Markov chứ không đúng cho phép lấy điều kiện nói chung: bên ngoài chuỗi Markov, việc quan sát thêm một biến có thể tạo ra sự phụ thuộc giữa hai biến vốn hoàn toàn độc lập. Giả sử $X$ và $Y$ là hai bit cân bằng độc lập còn $Z = X \oplus Y$ là phép tuyển loại trừ (XOR) của chúng. Xét riêng biên thì $X$ và $Y$ không chia sẻ chút thông tin nào, thế nhưng ngay khi tiết lộ $Z$, biết $Y$ sẽ xác định hoàn toàn $X$. Đoạn mã dưới đây tính các đại lượng thông tin tương hỗ cho cả hệ hai lần lật nối tiếp lẫn bộ ba XOR này.

<!--en:c543dbf4-->
Với hai lần lật nối tiếp, kết quả $I(X; Z \mid Y) = 0$ xác nhận bằng số tính chất Markov, và cả hai cách phân rã dây chuyền của $I(X; Y, Z)$ đều cho $0.3681$ nat. Với phép tuyển loại trừ, lấy điều kiện theo $Z$ đẩy thông tin tương hỗ giữa $X$ và $Y$ từ $0$ vọt lên trọn $\ln2=0.693$ nat của một bit.

<!--en:e556ae03-->
Khi nào quá trình xử lý không làm thất thoát chút thông tin nào? Theo mệnh đề trên, dấu bằng xảy ra khi và chỉ khi $X\to Z\to Y$ cũng là một chuỗi Markov, nghĩa là $Z$ giữ lại trọn vẹn mọi điều $Y$ cho biết về $X$. Một phép biến đổi khả nghịch $Z=g(Y)$ hiển nhiên đạt được điều này vì có thể khôi phục nguyên vẹn $Y$ từ $Z$. Tuy nhiên một ánh xạ vẫn có thể lược bỏ bớt một phần của $Y$ mà không mất chút thông tin nào về $X$, miễn là mọi phần bị vứt bỏ đều không liên quan tới $X$. Chẳng hạn, tổng số lần ngửa trong một chuỗi tung đồng xu bảo toàn trọn vẹn mọi thông tin chuỗi đó mang lại về độ lệch của đồng xu, bởi thứ tự xuất hiện cụ thể không mang chút thông tin nào về độ lệch ấy. Mọi đại lượng tóm tắt $T(Y)$ thỏa mãn tính chất này (sao cho $p(x \mid y)$ chỉ phụ thuộc vào $y$ thông qua $T(y)$, kéo theo $I(X;T(Y))=I(X;Y)$) được gọi là một *thống kê đủ*. Các thống kê đủ của họ phân phối mũ (:numref:`sec_mdl-exponential-family`) chính là những đại lượng tóm tắt thuộc loại này, với $Y$ đóng vai trò dữ liệu quan sát còn $X$ là tham số $\theta$ (trang bị phân phối tiên nghiệm để $I(\theta;Y)$ xác định).

<!--en:68b7cba0-->
Bản thân bất đẳng thức xử lý dữ liệu không cần các entropy phải hữu hạn và cũng không cần hàm mật độ tồn tại. Vì thông tin tương hỗ là một phân kỳ KL, mà không ánh xạ biến đổi dữ liệu nào – dù ngẫu nhiên hay tất định – có thể làm tăng phân kỳ KL (:numref:`subsec_mdl-f-div-data-processing` đã chứng minh tính chất này cho tập đếm được và kết quả đúng hoàn toàn tổng quát), bài tập :exref:`ex_mdl-mutual-information-dpi-from-f-divergence` sẽ biến nhận xét đó thành phép chứng minh tổng quát cho bất đẳng thức. Áp dụng bất đẳng thức một lần cho ánh xạ khả nghịch và một lần cho ánh xạ ngược của nó cũng suy ra ngay tính bất biến tái tham số hóa ở :numref:`sec_mdl-mi-nonlinear-correlation` mà không cần giả thiết khả vi trơn.

<!--en:2e54e127-->
Khi áp dụng vào mạng học sâu, bất đẳng thức xử lý dữ liệu rất dễ bị hiểu nhầm. Các tầng của một mạng lập thành chuỗi Markov $X \to Z_1 \to Z_2 \to \cdots$, nên $I(X; Z_\ell)$ không thể tăng theo chiều sâu $\ell$. Từ đây đến hết chặng này, ta quy ước ký hiệu $Y$ cho nhãn dự đoán thay vì biến trung gian của chuỗi. Mọi điều mạng biết được về nhãn đều buộc phải đi qua đầu vào, nên $Y \to X \to Z_1 \to Z_2 \to \cdots$ cũng là một chuỗi Markov và $I(Y; Z_\ell)$ cũng không thể tăng theo $\ell$. Không kiến trúc mạng nào tự bịa thêm được thông tin nhãn vốn vắng mặt ở đầu vào, và cũng không tầng phía sau nào cứu vãn lại được thông tin mà tầng phía trước đã đánh rơi.

<!--en:d40c7a80-->
Điều đó *hoàn toàn không* có nghĩa là tăng chiều sâu vô ích. Các tầng ẩn không cộng thêm thông tin mới về nhãn; thay vào đó, chúng sắp xếp lại thông tin sẵn có sao cho một tầng cuối đơn giản có thể đọc ra dễ dàng. Giả sử nhãn $Y$ là một bit cân bằng, còn đầu vào $X \in \mathbb{R}^2$ phân phối đều trên đường tròn bán kính $1$ khi $Y=0$ và trên đường tròn bán kính $2$ khi $Y=1$. Đầu vào xác định nhãn một cách chính xác tuyệt đối nên $I(Y;X)=\ln2$, thế nhưng không đường thẳng nào tách rời được hai đường tròn đồng tâm. Bộ phân loại tuyến tính tốt nhất đặt siêu phẳng quyết định tiếp xúc với đường tròn trong: nó phân loại đúng toàn bộ đường tròn trong cùng một phần ba cung đường tròn ngoài nằm vượt qua bên kia tiếp tuyến, đạt độ chính xác tối đa $2/3$. Bây giờ hãy tính một đặc trưng phi tuyến duy nhất $Z=\|X\|^2$ chỉ nhận hai giá trị $1$ và $4$. Một phép cắt ngưỡng đơn giản nằm giữa hai số đó lập tức phân loại hoàn hảo mọi điểm, mặc dù $I(Y;Z)=\ln2$ không hề lớn hơn $I(Y;X)$. Phép biến đổi không tạo thêm chút thông tin nào nhưng đã làm cho toàn bộ lượng thông tin ấy đọc ra được bằng bộ phân loại tuyến tính. Bài tập :exref:`ex_mdl-mutual-information-usable-information` hình thức hóa khái niệm thông tin khả dụng chỉ đếm phần thông tin mà một họ bộ phân loại bị giới hạn trích xuất nổi.

<!--en:1ad93300-->
Còn một lưu ý thận trọng cuối cùng đối với chuỗi biến đổi đầu vào $X \to Z_1 \to Z_2 \to \cdots$. Với một tầng tất định, $H(Z_\ell\mid X)=0$. Nếu biểu diễn rời rạc hoặc đã lượng tử hóa, $I(X;Z_\ell)$ rút gọn thẳng về entropy $H(Z_\ell)$; còn nếu biểu diễn liên tục thì $I(X;Z_\ell)$ thường bằng vô cùng (:numref:`subsec_mdl-mi-gaussian`). Do đó, xét với tư cách thước đo lượng thông tin mà một tầng giữ lại về đầu vào, đại lượng $I(X;Z_\ell)$ chỉ thực sự mang ý nghĩa khi tầng đó có bơm thêm nhiễu hoặc xuất ra giá trị rời rạc.

<!--en:4968dd42-->
### Bất đẳng thức Fano

<!--en:91fffbba-->
Dự đoán chính xác đòi hỏi phải có đủ thông tin tương hỗ. Một bộ phân loại đạt tỷ lệ lỗi $5\%$ trên $1{,}000$ lớp bắt buộc phải nhận đầu vào mang phần lớn entropy của nhãn, và bất đẳng thức Fano cho biết con số tối thiểu chính xác là bao nhiêu.

<!--en:cefdef4c-->
**Mệnh đề (bất đẳng thức Fano).** *Giả sử $Y$ nhận giá trị trong một tập gồm $k$ phần tử, gọi $\hat Y=g(X)$ là ước lượng bất kỳ của $Y$ tính từ $X$ và nhận giá trị trong cùng tập đó, đồng thời đặt $P_e=P(\hat Y\ne Y)$ là xác suất lỗi của nó. Khi đó*

<!--en:37450ab4-->
Vế trái mang một ý nghĩa mã hóa rất sáng sủa là chi phí sửa lỗi cho ước lượng $\hat Y$: cần tốn $H_b(P_e)$ nat để báo xem $\hat Y$ có đoán sai hay không, và mỗi khi đoán sai (xảy ra với xác suất $P_e$) thì cần tối đa $\log(k-1)$ nat để chỉ rõ nhãn nào trong $k-1$ nhãn còn lại mới là nhãn đúng. Bất kỳ ai nắm trong tay cả bản ước lượng lẫn bản tin sửa lỗi đều biết chính xác tuyệt đối $Y$, nên chi phí sửa lỗi không thể nhỏ hơn lượng bất định về $Y$ còn sót lại khi biết $\hat Y$ – mà theo bất đẳng thức xử lý dữ liệu thì lượng bất định đó tối thiểu bằng lượng bất định còn lại khi biết $X$.

<!--en:2448cdd3-->
Phép chứng minh biến trực giác trên thành bất đẳng thức chặt chẽ chỉ nhờ một thủ thuật nhỏ: đưa vào biến chỉ báo xem lỗi có xảy ra hay không. Toàn bộ phần còn lại chỉ là quy tắc dây chuyền.

<!--en:116d0fb8-->
**Chứng minh.** Đặt $W = \mathbf{1}\{\hat Y \neq Y\}$ là biến chỉ báo lỗi. Ta khai triển $H(W, Y \mid \hat Y)$ – độ bất định còn lại về cả biến cố lỗi lẫn nhãn thực khi đã biết ước lượng – theo hai thứ tự. Thứ nhất, $W$ hoàn toàn xác định khi biết cặp $(Y,\hat Y)$ nên không cộng thêm chút entropy nào, suy ra $H(W, Y \mid \hat Y) = H(Y \mid \hat Y)$. Thứ hai, quy tắc dây chuyền cho $H(W, Y \mid \hat Y) = H(W \mid \hat Y) + H(Y \mid W, \hat Y)$, và ta chặn trên riêng từng số hạng:

<!--en:a03058b1-->
* Phép lấy điều kiện không thể làm tăng entropy vì $H(W)-H(W\mid\hat Y)=I(W;\hat Y)\ge0$. Do đó $H(W \mid \hat Y) \leq H(W) = H_b(P_e)$.

<!--en:b4727a8a-->
* Khi $W=0$, nhãn thực bằng đúng $\hat Y$ nên độ bất định bằng không. Khi $W=1$ (xảy ra với xác suất $P_e$), nhãn thực phải thuộc một trong $k-1$ giá trị khác $\hat Y$, nên entropy tối đa bằng $\log(k-1)$. Lấy trung bình theo $W$ cho $H(Y \mid W, \hat Y) \leq P_e \log(k-1)$.

<!--en:87d032b9-->
Gộp hai cận trên thu được $H(Y\mid\hat Y)\le H_b(P_e)+P_e\log(k-1)$. Cuối cùng, vì $\hat Y$ chỉ tính từ $X$ nên bộ ba $Y \to X \to \hat Y$ lập thành chuỗi Markov, và bất đẳng thức xử lý dữ liệu cho $I(Y; \hat Y) \leq I(Y; X)$, hay tương đương $H(Y \mid \hat Y) \geq H(Y \mid X)$. $\blacksquare$

<!--en:f278d399-->
Lưu ý rằng con số $k-1$ nhãn còn lại ở bước đánh giá thứ hai phụ thuộc vào giả thiết $\hat Y$ bắt buộc phải chọn giá trị bên trong chính tập nhãn đó. Nếu cho phép bộ phân loại trả lời "từ chối dự đoán", thì phải thay $\log(k-1)$ bằng $\log k$, bằng không bất đẳng thức đã nêu sẽ sụp đổ: với bit cân bằng $Y$ độc lập với $X$ và một bộ phân loại luôn luôn từ chối dự đoán, ta có $P_e=1$ khiến vế trái bằng $H_b(1)+\ln1=0$, nhỏ hơn $H(Y\mid X)=\ln2$.

<!--en:9b230c79-->
Trong trường hợp đơn giản nhất, cận Fano đạt dấu bằng chính xác. Với bài toán bit bị lật dùng ước lượng $\hat Y=X$, ta có $P_e=0.1$ và $k=2$, nên vế trái bằng $H_b(0.1)+0.1\ln1=0.325$, khớp đúng với $H(Y\mid X)$.

<!--en:1b828271-->
Không bộ phân loại nào, bất kể kiến trúc hay quy trình huấn luyện tinh vi đến đâu, vượt qua được giới hạn Fano. Với $1{,}000$ lớp cân bằng, $H(Y)=\ln1000=6.91$ nat; rút $I(X;Y)$ từ :eqref:`eq_mdl-fano` cho biết lượng thông tin tương hỗ tối thiểu cần có để chạm tới từng mức tỷ lệ lỗi mục tiêu.

<!--en:a594b16d-->
Muốn đạt tỷ lệ lỗi $5\%$, đầu vào phải mang ít nhất $6.36$ trong tổng số $6.91$ nat entropy của nhãn (tức $92\%$ tổng lượng thông tin), và ngay cả một bộ phân loại đoán sai tới một nửa số lần cũng cần tới $2.76$ nat, tương đương hai phần năm tổng entropy.

<!--en:eee66f95-->
### Chứng chỉ từ hàm mất mát

<!--en:44130fe4-->
Bất đẳng thức Fano chuyển tỷ lệ lỗi phân loại cứng thành cận dưới cho thông tin tương hỗ. Tuy nhiên một mô hình ngôn ngữ không được đánh giá bằng tỷ lệ đoán sai cứng; giống hầu hết các mô hình huấn luyện bằng hợp lý cực đại, nó báo cáo mất mát entropy chéo. Giá trị mất mát đó cũng trực tiếp cung cấp một cận dưới cho thông tin tương hỗ, với phép chứng minh chỉ dài ba dòng.

<!--en:e01c2f93-->
**Mệnh đề (hàm mất mát chứng nhận thông tin).** *Gọi $q(y\mid x)$ là mô hình phân phối nhãn bất kỳ khi biết đầu vào, có mất mát entropy chéo $L=\mathbb{E}[-\log q(Y\mid X)]$ dưới phân phối thực $P_{X,Y}$. Khi đó*

<!--en:00387ed3-->
*và đối với $k$ lớp cân bằng, $I(X;Y)\ge\log k-L$.*

<!--en:7d2fe50e-->
**Chứng minh.** Theo định nghĩa, $I(X;Y)=H(Y)-H(Y\mid X)$. Ứng với mỗi $x$, entropy chéo của $q(\cdot\mid x)$ dưới phân phối thực $p(\cdot\mid x)$ lớn hơn entropy có điều kiện thực của $p(\cdot\mid x)$ một lượng đúng bằng $D_{\textrm{KL}}(p(\cdot\mid x)\,\|\,q(\cdot\mid x))\ge0$ (:numref:`sec_mdl-information_theory`). Lấy trung bình theo $x$ cho $H(Y\mid X)\le L$, rồi lấy $H(Y)$ trừ đi hai vế là hoàn tất chứng minh. $\blacksquare$

<!--en:407f8237-->
Vì mất mát trên tập kiểm định tách riêng ước lượng cho $L$, mất mát kiểm tra của bất kỳ bộ phân loại hay mô hình ngôn ngữ nào cũng trực tiếp chứng nhận một cận dưới cho lượng thông tin chứa trong đầu vào. Ví dụ, một bộ phân loại $10$ lớp cân bằng đạt mất mát kiểm tra $0.3$ nat chứng nhận rằng đầu vào của nó mang ít nhất $\ln10-0.3=2.0$ trong tổng số $2.30$ nat của nhãn. Bất đẳng thức cận vẫn hoàn toàn đúng ngay cả khi mô hình hiệu chỉnh xác suất kém hoặc huấn luyện chưa tới; mô hình yếu hơn đơn giản chỉ chứng nhận được một cận dưới thấp hơn. Đây chính là cận biến phân của :citet:`Barber.Agakov.2003` khi dùng bộ phân loại đóng vai trò bộ giải mã, và :numref:`sec_mdl-mi-variational-bounds` sẽ phát triển ý tưởng này thành cả một họ rộng lớn các bộ ước lượng thông tin tương hỗ.

<!--en:fddc9ba5-->
Chứng chỉ mất mát đạt dấu bằng chặt khi và chỉ khi $q(y\mid x)$ khớp hoàn toàn với phân phối có điều kiện thực $p(y\mid x)$. Trên bài toán bit bị lật, một mô hình dự đoán $\hat Y=X$ với mức độ tự tin $c$ có mất mát kỳ vọng $L=-0.9\log c-0.1\log(1-c)$, được ta tính dưới đây tại bốn mức tự tin khác nhau.

<!--en:b5bf877e-->
Chỉ duy nhất mô hình được hiệu chỉnh đúng ($c=0.9$) chứng nhận trọn vẹn $0.368$ nat. Mô hình quá tự tin ($c=0.99$) phải trả giá đắt mỗi khi đoán trật nên chỉ chứng nhận được $0.22$ nat, còn mô hình thiếu tự tin ($c=0.6$) chỉ chứng nhận $0.14$ nat. Thế nhưng cả bốn mô hình đều đưa ra quyết định nhãn cứng giống hệt nhau và đều sai đúng $10\%$ số lần, nên bất đẳng thức Fano – vốn chỉ nhìn thấy tỷ lệ lỗi cứng – chứng nhận trọn $0.368$ nat cho cả bốn. Ngược lại, mất mát entropy chéo nhìn thấy cả xác suất dự đoán và phạt nặng sự lệch hiệu chỉnh. Cả hai kết quả đều chặn trên cùng một entropy có điều kiện $H(Y\mid X)$ (Fano đi qua tỷ lệ lỗi còn chứng chỉ đi qua hàm mất mát), rồi biến cận trên đó thành cận dưới cho $I(X;Y)$. Thật ra hai công cụ này còn gắn bó khăng khít hơn vẻ bề ngoài: bài tập :exref:`ex_mdl-mutual-information-certificate-and-fano` chỉ ra rằng bản thân cận Fano chính là chứng chỉ mất mát của một mô hình cụ thể, và một bộ phân loại hiệu chỉnh tốt biết nhận diện lúc nào mình không chắc chắn sẽ chứng nhận được lượng thông tin lớn hơn ngặt so với Fano.

<!--en:a19060e9-->
## Truyền thông và nén dữ liệu

<!--en:dfe25c75-->
Shannon đã đặt ra hai câu hỏi kỹ thuật nền tảng mà lời giải hóa ra chính là giá trị cực đại và cực tiểu của thông tin tương hỗ: một kênh truyền có nhiễu tải được tin cậy tối đa bao nhiêu thông tin, và một bộ nén có mất mát cần giữ lại tối thiểu bao nhiêu thông tin. Bạn đọc quan tâm chủ yếu tới học biểu diễn có thể đọc lướt tiểu mục dung lượng kênh trong lần đọc đầu, nhưng lý thuyết tốc độ–độ méo là kiến thức thiết yếu vì phần cuối của mục này xây dựng trực tiếp trên đó.

<!--en:0efd7e03-->
### Dung lượng kênh

<!--en:8a9e12e9-->
Có bao nhiêu thông tin sống sót qua được một đường dây truyền thông lật độc lập từng bit với xác suất $\delta$? Một *kênh truyền* không nhớ được xác định qua phân phối có điều kiện $p(y\mid x)$ tác động độc lập lên từng ký hiệu đầu vào, trong đó mỗi ký hiệu gửi đi tính là một lần sử dụng kênh. Bài toán bit bị lật của ta chính là một kênh như vậy với đầu vào $X$ và đầu ra $Y$. Dù nhiễu của kênh đã cố định, bên phát vẫn toàn quyền chọn phân phối đầu vào $p(x)$. *Dung lượng* của kênh là mức thông tin tương hỗ lớn nhất đạt được trên mọi cách chọn phân phối đầu vào, đo theo đơn vị nat trên mỗi lần sử dụng kênh:

<!--en:56bb54e2-->
Một bên phát chủ yếu chỉ gửi toàn chữ số không sẽ khai thác dưới mức khả năng của kênh, bởi nguồn đầu vào như vậy vốn mang rất ít entropy ngay từ đầu. Định lý mã hóa kênh của Shannon trao cho đại lượng trên ý nghĩa vận hành trọn vẹn. Định nghĩa *tốc độ* của bộ mã là số nat thông điệp truyền tải thành công trên mỗi lần sử dụng kênh, Shannon chứng minh rằng bằng cách mã hóa đồng thời những khối ký hiệu đủ dài, ta có thể truyền tin tin cậy – với xác suất lỗi nhỏ tùy ý – ở mọi tốc độ thấp hơn $C$, trong khi việc truyền tin tin cậy ở bất kỳ tốc độ nào vượt quá $C$ là bất khả thi :cite:`Shannon.1948,Cover.Thomas.1999`. Ta công nhận định lý này không chứng minh.

<!--en:6cbd7c60-->
Đối với kênh lật bit – thường gọi là *kênh đối xứng nhị phân* – việc tính dung lượng chỉ gói gọn trong một dòng. Viết $I(X;Y)=H(Y)-H(Y\mid X)$. Mọi hàng của $p(y\mid x)$ đều gồm hai phần tử $(1-\delta,\delta)$ sai khác thứ tự, nên $H(Y\mid X)=H_b(\delta)$ bất kể phân phối đầu vào ra sao. Trong khi đó $H(Y)\le\ln2$, đạt dấu bằng khi và chỉ khi $Y$ phân phối đều. Vì $P(Y=1)=\delta+P(X=1)(1-2\delta)$, mỗi khi $\delta\ne\tfrac12$ thì đầu ra phân phối đều khi và chỉ khi đầu vào phân phối đều. Suy ra

<!--en:1625d486-->
đạt được bởi đầu vào phân phối đều. Tại $\delta=0.1$, công thức khôi phục đúng con số $0.368$ nat của bài toán bit bị lật (vốn đã dùng đầu vào đều); với hai đường dây mắc nối tiếp ($\delta=0.26$), dung lượng giảm xuống còn $0.120$ nat. Tại $\delta=\tfrac12$, đầu ra độc lập hoàn toàn với đầu vào và dung lượng bằng không. Ngược lại tại $\delta=1$, dung lượng tăng trở lại trọn vẹn $\ln2$ nat, bởi bên thu biết chắc mọi bit đều bị đảo ngược nên chỉ cần lật ngược lại là xong: nhiễu chỉ phá hủy thông tin ở chừng mực mà bên thu không thể đoán trước được nó. Đoạn mã dưới đây trước hết quét phân phối đầu vào trên kênh có $\delta=0.1$, sau đó quét xác suất lật $\delta$ ứng với đầu vào phân phối đều.

<!--en:fd72b7d0-->
Một nguồn phát chỉ gửi bit $1$ trong $10\%$ thời gian vốn chỉ đem vào kênh $H_b(0.1)=0.325$ nat và chỉ đưa lọt qua được $0.146$ nat, tức vỏn vẹn hai phần năm mức đạt được của đầu vào đều. Khung bên trái của :numref:`fig_mdl-it-capacity-rd` vẽ đồ thị dung lượng theo hàm của $\delta$. Bản thân các mạng nơ-ron cũng chứa những kênh truyền nội tại: kỹ thuật dropout xóa một đặc trưng với xác suất $\alpha$ và giữ nguyên trong trường hợp ngược lại, và bài tập :exref:`ex_mdl-information-theory-binary-channels` chỉ ra rằng một đặc trưng nhị phân đẩy qua tầng dropout được tối đa $(1-\alpha)\ln2$ nat.

<!--en:f3270016-->
![Hai đường cong giới hạn vận hành của Shannon tính theo nat. Trái: dung lượng $C=\ln2-H_b(\delta)$ của kênh đối xứng nhị phân, đánh dấu vị trí bit bị lật ($\delta=0.1$) và hai kênh lật nối tiếp ($\delta=0.26$); kênh lật với xác suất $1/2$ không tải được chút thông tin nào, còn kênh luôn luôn lật lại tải trọn $\ln2$. Phải: hàm tốc độ–độ méo Gauss cho nguồn có phương sai $\sigma_X^2=1$; tốc độ tiến ra vô cùng khi $D\to0$ và chạm mức 0 ngay khi $D$ bằng phương sai nguồn.](../img/mdl-it-capacity-rd.svg)

<!--en:f485ea58-->
### Lý thuyết tốc độ–độ méo

<!--en:e0a42511-->
Nén không mất mát đòi hỏi $H(X)$ nat cho mỗi ký hiệu (:numref:`sec_mdl-coding-compression`), đồng nghĩa một bộ mã không mất mát chính xác tuyệt đối cho nguồn liên tục sẽ đòi hỏi vô hạn nat. Trong thực tế, ta thường chỉ cần một bản khôi phục xấp xỉ đủ tốt: bộ mã hóa ảnh có thể làm lệch nhẹ giá trị các điểm ảnh, còn biểu diễn học được có thể chủ động vứt bỏ các chi tiết râu ria. Giả sử ta chọn một thước đo *độ méo* không âm $d(x,\hat x)\ge0$ chấm mức độ sai khác khi dùng $\hat x$ khôi phục $x$, và cho phép độ méo trung bình tối đa là $D$. Khi đó cần ít nhất bao nhiêu nat cho mỗi mẫu? *Hàm tốc độ–độ méo* trả lời câu hỏi này thông qua lượng thông tin tương hỗ nhỏ nhất mà một bộ mã hóa $p(\hat x\mid x)$ buộc phải giữ lại để không vượt ngân sách độ méo:

<!--en:7d71cff4-->
Ngân sách độ méo càng khắt khe thì lượng thông tin đòi hỏi càng lớn. Định lý tốc độ–độ méo của Shannon soi chiếu đối xứng với định lý mã hóa kênh, trong đó tốc độ giờ đây đo số nat mà bộ mã chi tiêu trên mỗi mẫu nguồn: các bộ mã khối hoạt động ở bất kỳ tốc độ nào cao hơn $R(D)$ đều đạt được độ méo trung bình $D$, trong khi không một bộ mã nào có tốc độ thấp hơn $R(D)$ làm nổi điều đó :cite:`Shannon.1959`.

<!--en:ebfc90b1-->
Trong thực hành, thay ràng buộc cứng về độ méo bằng một số hạng phạt thường dễ giải hơn nhiều: ta cực tiểu hóa $I(X;\hat X)+\lambda\,\mathbb{E}[d(X,\hat X)]$ trên mọi bộ mã hóa ứng với nhân tử $\lambda>0$. Mỗi bộ mã hóa tương ứng với một điểm trên mặt phẳng độ méo–tốc độ nằm từ đường cong $R(D)$ trở lên, còn hàm mục tiêu có phạt nhận giá trị hằng trên các đường thẳng có hệ số góc $-\lambda$. Vì $R(D)$ là hàm lồi, giá trị cực tiểu đạt được tại tiếp điểm nơi đường thẳng hệ số góc $-\lambda$ nâng đỡ đường cong từ phía dưới: $\lambda$ càng lớn sẽ chọn điểm có độ méo càng thấp đi kèm tốc độ càng cao. Nút thắt thông tin trong :numref:`sec_mdl-information-bottleneck` được phát biểu theo đúng dạng hàm Lagrange này.

<!--en:db6dcac7-->
**Mệnh đề (hàm tốc độ–độ méo Gauss).** *Đối với nguồn phát $X\sim\mathcal N(0,\sigma_X^2)$ dưới độ méo sai số bình phương $d(x,\hat x)=(x-\hat x)^2$,*

<!--en:32b03cfb-->
Giải ngược công thức này theo độ méo cho $D=\sigma_X^2 e^{-2R}$: cứ tăng thêm mỗi bit tốc độ ($\ln2$ nat) sẽ cắt giảm sai số bình phương đi bốn lần.

<!--en:babea475-->
**Chứng minh.** Thiết lập cận dưới là bước chính yếu, dựa trên một kết quả duy nhất từ :numref:`subsec_mdl-gaussian-max-entropy`: trong mọi mật độ có cùng phương sai $s^2$, phân phối Gauss cực đại hóa entropy vi phân tại mức $\tfrac12\log(2\pi e s^2)$, vốn là hàm đồng biến theo $s^2$. Xét bộ mã hóa bất kỳ thỏa mãn $\mathbb{E}[(X-\hat X)^2]\le D$. Khi đó

<!--en:3fa9d5f6-->
Đẳng thức thứ hai đúng vì trừ đi giá trị đã biết $\hat X$ chỉ tịnh tiến mật độ có điều kiện mà không làm đổi entropy vi phân. Bất đẳng thức thứ nhất dùng tính chất lấy điều kiện không làm tăng entropy, còn bất đẳng thức thứ hai áp dụng cận entropy cực đại của phân phối Gauss do sai số khôi phục $X-\hat X$ có phương sai không vượt quá $\mathbb{E}[(X-\hat X)^2]\le D$. Khi $D\ge\sigma_X^2$, bộ mã hóa hằng không truyền chút thông tin nào và luôn xuất ra kỳ vọng $0$ đã thỏa mãn ngay ngân sách độ méo, nên $R(D)=0$.

<!--en:54a2851c-->
Phần việc còn lại là chỉ ra một bộ mã hóa thực sự chạm tới cận dưới này khi $D<\sigma_X^2$. Đặt $\sigma_X^2=1$ và cộng thêm nhiễu Gauss độc lập: $Z=X+\sigma\epsilon$ với $\epsilon\sim\mathcal N(0,1)$ và $\sigma>0$. Khi đó $\textrm{Cov}(X,Z)=1$ và $\textrm{Var}(Z)=1+\sigma^2$, cho bình phương hệ số tương quan $\rho_{XZ}^2=1/(1+\sigma^2)$. Áp dụng :eqref:`eq_mdl-gaussian_mi` cho lượng thông tin tương hỗ được bộ mã hóa giữ lại:

<!--en:930c035d-->
Bây giờ khôi phục $X$ bằng kỳ vọng có điều kiện $\hat X=\mathbb{E}[X\mid Z]=Z/(1+\sigma^2)$ – tức phép hồi quy tuyến tính tối ưu của $X$ theo $Z$ với hệ số góc $\textrm{Cov}(X,Z)/\textrm{Var}(Z)$. Sai số bình phương trung bình của nó bằng phương sai có điều kiện $D=1-1/(1+\sigma^2)=\sigma^2/(1+\sigma^2)$, quét kín toàn bộ khoảng $(0,1)$ khi $\sigma$ biến thiên. Vì $\hat X$ là phép co giãn khả nghịch của $Z$, ta có $I(X;\hat X)=\tfrac12\log(1+\sigma^{-2})=\tfrac12\log(1/D)$. Với phương sai tổng quát $\sigma_X^2$, chỉ cần co giãn tỷ lệ đồng thời $X$ và $\hat X$. $\blacksquare$

<!--en:b7a7aa6a-->
Bộ mã hóa dùng trong chứng minh trên – tín hiệu chịu nhiễu cộng Gauss độc lập – chính là *kênh Gauss* có tỷ số tín hiệu trên nhiễu $\sigma^{-2}$, và :eqref:`eq_mdl-gaussian-channel` là dung lượng của kênh đó (Bài tập :exref:`ex_mdl-mutual-information-gaussian-channel`). Quá trình làm nhiễu chiều thuận của mô hình khuếch tán (:numref:`chap_diffusion`) là một kênh y hệt như vậy: bất kể phân phối dữ liệu gốc có hình thù ra sao, một tọa độ đã làm nhiễu tới tỷ số tín hiệu trên nhiễu bằng $s$ chỉ còn mang tối đa $\tfrac12\log(1+s)$ nat về giá trị sạch ban đầu. Đoạn mã dưới đây mô phỏng bộ mã hóa này trên một triệu mẫu tại $\sigma^2=1/9$, $1$ và $3$ (tương ứng $D=0.1$, $0.5$ và $0.75$) rồi kiểm chứng sai số bình phương thu được.

<!--en:e0c725cf-->
Sai số bình phương thực nghiệm khớp sát $D$ tới vài phần nghìn: mức méo $D=0.1$ tiêu tốn $1.15$ nat trên mỗi mẫu, $D=0.5$ tốn $0.35$ nat (nửa bit) và $D=0.75$ chỉ tốn $0.14$ nat.

<!--en:5defefa6-->
Cần ghi nhớ rằng bộ mã hóa cộng nhiễu trên đạt tới $R(D)$ dưới dạng giá trị thông tin tương hỗ chứ chưa phải kích thước tệp nhị phân thực tế. Một bộ mã thực dụng phải ánh xạ mẫu sang chuỗi bit rời rạc, và nó chỉ tiệm cận đường cong tốc độ–độ méo khi mã hóa đồng thời những khối mẫu dài. Mọi bộ lượng tử hóa vô hướng xử lý từng mẫu riêng lẻ đều nằm cao hơn ngặt so với đường cong lý thuyết. Ví dụ đơn giản nhất là chỉ giữ lại dấu của $X$: phương án này tốn $\ln2=0.693$ nat và khôi phục thành $\pm\sqrt{2/\pi}$ (kỳ vọng của $|X|$), chịu sai số bình phương $1-2/\pi=0.363$, trong khi đường cong tốc độ–độ méo chỉ đòi hỏi $0.506$ nat cho cùng mức sai số đó.

<!--en:2bc2a9e3-->
Khung bên phải của :numref:`fig_mdl-it-capacity-rd` vẽ toàn bộ đường cong tốc độ–độ méo. Khi $D\to0$, tốc độ đòi hỏi leo dốc không bị chặn (phản ánh lượng thông tin vô hạn nằm trong bản sao chính xác của một biến liên tục), và chạm về $0$ ngay khi $D$ bằng $\sigma_X^2$. Nhánh dốc đứng gần $D=0$ giải thích vì sao các mô hình sinh ảnh hiện đại luôn nén ảnh trước khi mô hình hóa: những chi tiết điểm ảnh cực mịn mắt thường hầu như không nhận ra lại ngốn phần lớn tổng số bit, nên :numref:`sec_diffusion-latent` giao phó phần việc đó cho một bộ tự mã hóa đảm nhận.

<!--en:e756e257-->
## Nút thắt thông tin

<!--en:2a9ea7e5-->
Một biểu diễn tốt nên giữ lại những gì giúp dự đoán nhãn và lược bỏ phần còn lại. Thoạt nhìn, vứt bỏ bất kỳ thứ gì tưởng như phản tác dụng, bởi bất đẳng thức xử lý dữ liệu cho biết đánh rơi thông tin không bao giờ cải thiện được bộ dự đoán tối ưu Bayes. Thế nhưng trong thực tế, những chi tiết không liên quan lại gây ra cái giá rất thật. Bức ảnh chụp một chú chó đồng thời ghi lại cả ánh sáng môi trường, bãi cỏ phía sau và vị trí ngẫu nhiên của chú chó trong khung hình. Lưu trữ toàn bộ các sắc thái ngoại lai ấy vừa tiêu tốn thêm nhiều nat, vừa khiến một bộ phân loại huấn luyện trên tập ảnh hữu hạn dễ nhận nhầm chúng thành dấu hiệu dự đoán nhãn. Nút thắt thông tin hình thức hóa sự đánh đổi này bằng hai đại lượng thông tin tương hỗ: đó chính là một bài toán tốc độ–độ méo trong đó bản thân nhãn dự đoán tự động định nghĩa hàm độ méo.

<!--en:d301883b-->
### Hàm mục tiêu nút thắt

<!--en:edcfbabd-->
Gọi $Z$ là biểu diễn của đầu vào $X$ do bộ mã hóa ngẫu nhiên $p(z\mid x)$ sinh ra, và gọi $Y$ là nhãn đích. Khi $Z$ liên tục, bộ mã hóa bắt buộc phải ngẫu nhiên, bởi một ánh xạ tất định thường làm cho $I(X;Z)=\infty$ (:numref:`subsec_mdl-mi-gaussian`). *Nút thắt thông tin* (information bottleneck) :cite:`Tishby.Pereira.Bialek.1999` tìm biểu diễn $Z$ giữ lại càng ít thông tin về $X$ càng tốt trong khi bảo toàn càng nhiều thông tin về $Y$ càng tốt:

<!--en:0b1b220c-->
Ở đây $I(X;Z)$ là tốc độ (lượng thông tin biểu diễn giữ lại về đầu vào), còn $I(Y;Z)$ nhân với trọng số $\beta>0$ là lượng thông tin biểu diễn giữ được về nhãn. Vì bộ mã hóa chỉ quan sát thấy $X$, ba biến lập thành chuỗi Markov $Y\to X\to Z$, và bất đẳng thức xử lý dữ liệu áp đặt ràng buộc $I(Y; Z) \leq \min\{I(X; Y),\, I(X; Z)\}$. Một biểu diễn không bao giờ biết về nhãn nhiều hơn bản thân đầu vào, và cũng không thể dự đoán tốt nếu không giữ lại thông tin đầu vào.

<!--en:634e091e-->
Nhân tử $\beta$ điều khiển sự đánh đổi này, và hai thái cực của nó rất dễ hiểu. Bất cứ khi nào $\beta\le1$, không giữ lại gì cả là phương án tối ưu: theo bất đẳng thức trên, $I(X;Z)-\beta I(Y;Z)\ge(1-\beta)\,I(X;Z)\ge0$, mà một bộ mã hóa hằng lờ đi hoàn toàn $X$ đạt được ngay $I(X;Z)=I(Y;Z)=0$. Khi bộ mã hóa hằng là nghiệm tối ưu, ta nói nút thắt bị *suy sụp*. Ngược lại, khi $\beta$ tăng rất lớn, số hạng thông tin nhãn chiếm ưu thế và bộ mã hóa giữ lại mọi thành phần giúp dự đoán $Y$. Ở giới hạn đó, $I(Y;Z)$ tiệm cận mức trần $I(X;Y)$, còn biểu diễn tiệm cận một *thống kê đủ tối tiểu*: bản tóm tắt thô gọn nhất của $X$ mà vẫn dự đoán $Y$ tốt ngang ngửa chính $X$. Tất nhiên, khi bộ mã hóa bị giới hạn trong một họ hàm có tham số (như mọi mạng nơ-ron), nó có thể dừng lại thấp hơn ngưỡng trần lý thuyết đó.

<!--en:b183f06e-->
**Mệnh đề (nút thắt dưới dạng bài toán tốc độ–độ méo).** *Nếu $Y\to X\to Z$ là một chuỗi Markov, thì*

<!--en:7ed4580c-->
**Chứng minh.** Khai triển $I(Y;X,Z)$ theo quy tắc dây chuyền ở cả hai thứ tự: $I(Y;Z)+I(Y;X\mid Z)=I(Y;X)+I(Y;Z\mid X)$. Tính chất Markov cho $I(Y;Z\mid X)=0$. Viết thông tin tương hỗ có điều kiện còn lại sang dạng phân kỳ KL thu được $I(Y;X\mid Z)=\mathbb{E}_{(x,z)}\big[D_{\textrm{KL}}(p(y\mid x,z)\,\|\,p(y\mid z))\big]$, rồi dùng tiếp tính chất Markov rút gọn $p(y\mid x,z)$ thành $p(y\mid x)$. $\blacksquare$

<!--en:0870d5ca-->
Thay :eqref:`eq_mdl-ib-as-rd` vào hàm mục tiêu sẽ biến :eqref:`eq_mdl-ib_lagrangian` thành $I(X;Z)+\beta\,\mathbb{E}[d(X,Z)]-\beta I(X;Y)$, với hàm độ méo $d(x,z)=D_{\textrm{KL}}(p(y\mid x)\,\|\,p(y\mid z))$. Vì số hạng cuối $\beta I(X;Y)$ không phụ thuộc vào bộ mã hóa, nút thắt thông tin chính xác là dạng hàm Lagrange của một bài toán tốc độ–độ méo. Thay vì bắt người thiết kế tự đặt ra một thước đo sai khác thủ công, bản thân nhãn đích tự động cung cấp thước đo ấy: một mã $z$ là biểu diễn trung thành của $x$ bất cứ khi nào nó dự đoán $Y$ chuẩn xác ngang ngửa $x$. Tuy nhiên khác với bài toán tốc độ–độ méo thông thường, hàm độ méo tại đây phụ thuộc ngược vào chính bộ mã hóa thông qua $p(y\mid z)$, khiến bài toán tối ưu hóa khó giải hơn đáng kể.

<!--en:208ec15c-->
### Nút thắt thông tin Gauss

<!--en:246ec7e3-->
Trong một trường hợp đặc biệt, mọi đại lượng của nút thắt thông tin đều giải được tường minh dưới dạng đóng :cite:`Chechik.Globerson.Tishby.ea.2005`. Chọn $(X, Y)$ là cặp Gauss tại $\rho = 0.9$ có $I(X; Y) = 0.830$ nat, và sử dụng bộ mã hóa cộng nhiễu từ :numref:`subsec_mdl-rate-distortion`:

<!--en:65f444da-->
chỉ phụ thuộc vào duy nhất tham số biên độ nhiễu $\sigma$. Tốc độ $I(X;Z)$ đã biết sẵn từ :eqref:`eq_mdl-gaussian-channel`. Đối với thông tin nhãn, ta có $\textrm{Cov}(Y,Z)=\textrm{Cov}(Y,X)=\rho$ và $\textrm{Var}(Z)=1+\sigma^2$, suy ra $\rho_{YZ}^2=\rho^2/(1+\sigma^2)$. Áp dụng :eqref:`eq_mdl-gaussian_mi` cho ngay cả hai thông tin tương hỗ:

<!--en:0e917b0d-->
Khi $\sigma$ giảm dần từ $\infty$ về $0$, biểu diễn chuyển dịch trơn tru từ chỗ không biết chút gì về $X$ đến chỗ biết chính xác $X$, đồng thời thông tin nhãn của nó tăng từ $0$ lên tới trần xử lý dữ liệu là $0.830$ nat.

<!--en:0e17b955-->
Để trực quan hóa trực tiếp đường đánh đổi này, ta viết $u=I(X;Z)$ cho tốc độ (dành ký hiệu $R$ cho hàm tốc độ–độ méo $R(D)$). Giải ngược :eqref:`eq_mdl-gaussian-ib-info` được $\sigma^{-2}=e^{2u}-1$, suy ra $1/(1+\sigma^2)=1-e^{-2u}$, giúp biểu diễn trực tiếp thông tin nhãn theo hàm của tốc độ:

<!--en:dec7cfba-->
Đạo hàm của hàm này giảm đơn điệu từ $\rho^2$ tại $u=0$ tiến dần về $0$, nên đường cong lõm ngặt. Rời khỏi gốc tọa độ với hệ số góc $\rho^2=0.81$, nat thông tin đầu vào đầu tiên chỉ đổi lấy được tối đa $0.81$ nat thông tin nhãn, và mỗi nat tăng thêm về sau lại đem về lợi tức giảm dần khi $I(Y;Z)$ tiến sát trần $I(X;Y)$. :citet:`Chechik.Globerson.Tishby.ea.2005` đã chứng minh rằng đối với cặp biến Gauss, không bộ mã hóa nào – dù tuyến tính hay phi tuyến – có thể vượt lên phía trên đường cong này, biến nó thành đường biên tối ưu chính xác; ta công nhận kết quả đó không chứng minh. Ứng với mỗi giá trị $\beta$ đã chọn, điểm cực tiểu của hàm Lagrange sẽ ấn định một *điểm làm việc* duy nhất dọc theo đường biên này.

<!--en:4390507e-->
**Mệnh đề (điểm làm việc và hiện tượng suy sụp).** *Trong nút thắt Gauss với $\rho^2<1$, hàm Lagrange $u-\beta\,I(Y;Z)$ là hàm lồi theo $u$, có đạo hàm bằng $1-\beta\rho^2$ tại $u=0$. Khi $\beta\le1/\rho^2$, điểm cực tiểu nằm tại $u=0$ ứng với bộ mã hóa hằng. Khi $\beta>1/\rho^2$, điểm cực tiểu và lượng thông tin nhãn tương ứng bằng*

<!--en:bb9b312d-->
**Chứng minh.** Vì $I(Y;Z)$ là hàm lõm theo $u$ nên hàm Lagrange $u-\beta I(Y;Z)$ lồi, có đạo hàm $1-\beta\rho^2/(\rho^2+(1-\rho^2)e^{2u})$. Tại $u=0$, đạo hàm này bằng $1-\beta\rho^2$. Bất cứ khi nào $\beta\rho^2\le1$, đạo hàm không âm tại $u=0$ và tăng ngặt, nên cực tiểu trên miền $u\ge0$ đạt tại $u=0$. Trong trường hợp ngược lại, cho đạo hàm bằng không thu được $\rho^2+(1-\rho^2)e^{2u}=\beta\rho^2$, hay $e^{2u}=\rho^2(\beta-1)/(1-\rho^2)$. Thay $\rho^2e^{-2u}=(1-\rho^2)/(\beta-1)$ vào biểu thức $I(Y;Z)=-\tfrac12\log(1-\rho^2+\rho^2e^{-2u})$ sẽ cho công thức thứ hai. $\blacksquare$

<!--en:1ba7e94f-->
Trước đó, lập luận xử lý dữ liệu tổng quát mới chỉ bảo đảm sự suy sụp khi $\beta\le1$. Trên cặp Gauss tại $\rho=0.9$, miền suy sụp thực chất kéo dài tới tận $\beta\le1/\rho^2=1.235$. Phía dưới ngưỡng ấy, mỗi nat tốc độ cộng thêm $1$ vào hàm mục tiêu nhưng chỉ kéo giảm tối đa $\beta\rho^2\le1$, bởi hệ số góc của đường biên không bao giờ vượt quá giá trị khởi đầu $\rho^2$. Khi vượt lên trên ngưỡng, tăng $\beta$ sẽ đẩy điểm làm việc trượt dọc theo đường biên lên phía trần: $\beta=2$ cho tốc độ $u^*=\tfrac12\ln(0.81/0.19)=0.725$ nat và thông tin nhãn $0.484$ nat, còn $\beta=16$ đạt $2.079$ và $0.798$ nat. :numref:`fig_mdl-ib-tradeoff` vẽ đường biên này cùng các điểm làm việc trên *mặt phẳng thông tin*, với trục hoành là tốc độ $I(X;Z)$ và trục tung là thông tin nhãn $I(Y;Z)$.

<!--en:1dd2c63d-->
![Mặt phẳng thông tin của nút thắt Gauss với $\rho = 0.9$. Đường biên lõm vạch mức $I(Y;Z)$ lớn nhất đạt được tại mỗi tốc độ $I(X;Z)$; miền tô mờ phía trên là bất khả thi, còn đường đứt nét nằm ngang là giới hạn trần xử lý dữ liệu $I(X;Y) = -\tfrac{1}{2}\log(1-\rho^2) \approx 0.830$ nat. Đường biên rời gốc tọa độ với hệ số góc $\rho^2$, và nhân tử chọn đúng tiếp điểm có hệ số góc bằng $1/\beta$; khi $\beta\le1/\rho^2\approx1.23$, điểm tối ưu suy sụp về gốc tọa độ.](../img/mdl-it-ib-tradeoff.svg)

<!--en:f205f04a-->
Một sự chuyển pha sắc nét đến vậy rất đáng kiểm chứng bằng số: mệnh đề dự đoán bộ mã hóa tối ưu không giữ lại chút thông tin nào tại $\beta=1.2$ nhưng bắt đầu giữ thông tin ngay tại $\beta=1.25$. Dưới đây, ta cực tiểu hóa trực tiếp hàm Lagrange trên một lưới gồm $4{,}001$ mức nhiễu mà không viện dẫn công thức nghiệm dạng đóng.

<!--en:2d026be7-->
Kết quả tìm kiếm trên lưới và công thức dạng đóng khớp nhau tới một phần nghìn nat, xác nhận ngưỡng suy sụp nằm đúng nơi mệnh đề dự đoán: tại $\beta=1.2$ bộ mã hóa hằng là tối ưu, nhưng sang tới $\beta=1.25$ bộ mã hóa đã giữ lại $0.032$ nat. Cũng lưu ý rằng chính bộ mã hóa với biên độ nhiễu $\sigma$ này đồng thời đạt tới đường cong tốc độ–độ méo $R(D)$ đối với sai số bình phương tại $D=\sigma^2/(1+\sigma^2)$. Lý thuyết tốc độ–độ méo chấm điểm bộ mã hóa theo độ trung thực khi tái tạo $X$, còn nút thắt thông tin chấm điểm nó theo độ chính xác khi dự đoán $Y$.

<!--en:d8c7a5d0-->
### Nút thắt thông tin biến phân

<!--en:0bfdcea0-->
Đối với cặp biến Gauss, ta tính được cả hai thông tin tương hỗ trong hàm mục tiêu nút thắt bằng giải tích. Trên dữ liệu thực tế thì ta không tính trực tiếp được đại lượng nào cả vì phân phối đồng thời thực chưa biết: tất cả những gì ta quan sát được chỉ là các cặp mẫu $(x,y)$ đi kèm bộ mã hóa $p(z\mid x)$ do ta tự thiết kế. *Nút thắt thông tin biến phân* :cite:`Alemi.Fischer.Dillon.ea.2017` biến hàm mục tiêu này thành bài toán huấn luyện được bằng cách thay mỗi thông tin tương hỗ bằng một cận dễ tính ước lượng được từ mẫu.

<!--en:c3497264-->
Với số hạng thông tin nhãn, ta đã có sẵn cận dưới cần thiết. Đưa vào bộ giải mã $q(y\mid z)$ (một bộ phân loại dự đoán nhãn từ biểu diễn) có mất mát entropy chéo $L_Z=\mathbb{E}[-\log q(Y\mid Z)]$. Áp dụng chứng chỉ mất mát :eqref:`eq_mdl-info-certificate` cho cặp $(Z,Y)$ cho ngay $I(Y;Z)\ge H(Y)-L_Z$.

<!--en:48219d90-->
Ngược lại, vì muốn *cực tiểu hóa* tốc độ $I(X;Z)$ nên ta cần một cận trên cho nó. Viết tốc độ ở dạng có điều kiện :eqref:`eq_mdl-mi-conditional-form` là $I(X;Z)=\mathbb{E}_x\big[D_{\textrm{KL}}(p(z\mid x)\,\|\,p(z))\big]$. Dù bộ mã hóa $p(z\mid x)$ do ta chọn đã biết tường minh, mật độ biên gộp $p(z)$ lại chưa biết vì nó lấy trung bình $p(z\mid x)$ trên phân phối dữ liệu chưa biết. Hãy thay $p(z)$ bằng một mật độ tiên nghiệm cố định $r(z)$ bất kỳ tự chọn, chẳng hạn phân phối chuẩn tắc. Dùng đồng nhất thức $\log\frac{p(z\mid x)}{r(z)}=\log\frac{p(z\mid x)}{p(z)}+\log\frac{p(z)}{r(z)}$ rồi lấy kỳ vọng theo $x$ và $z$ cho ta

<!--en:3b2c638d-->
Mọi sự lệch nhau giữa tiên nghiệm tự chọn $r$ và mật độ biên thực $p(z)$ chỉ có thể làm phình to thêm cận trên của tốc độ; bài tập :exref:`ex_mdl-mutual-information-vae-rate` tính tường minh độ vênh này cho bộ mã hóa Gauss. Kết hợp cả hai cận cho thấy số hạng phân kỳ KL ở vế trái của :eqref:`eq_mdl-vib-rate-bound` cộng với $\beta L_Z$ sẽ chặn trên hàm mục tiêu nút thắt :eqref:`eq_mdl-ib_lagrangian` sai khác hằng số $\beta H(Y)$. Vì cả hai số hạng đều là kỳ vọng đơn giản trên các mẫu huấn luyện, mạng nơ-ron có thể cực tiểu hóa trực tiếp cận này bằng hạ gradient ngẫu nhiên.

<!--en:17f259a8-->
Bất kỳ ai từng huấn luyện bộ tự mã hóa biến phân (VAE) sẽ nhận ra ngay vế trái của :eqref:`eq_mdl-vib-rate-bound`. Một bộ tự mã hóa biến phân (:numref:`sec_diffusion-latent`) chính là cấu trúc này khi lấy bản thân đầu vào làm nhãn đích cho chính nó: gồm bộ mã hóa $p(z\mid x)$, tiên nghiệm cố định $r(z)$ và bộ giải mã tái tạo lại $x$ từ $z$ thay vì dự đoán nhãn lớp riêng biệt. Hàm mất mát huấn luyện của nó gồm sai số tái tạo cộng với số hạng phạt phân kỳ KL có trọng số. Nhìn qua lăng kính của ta, số hạng phạt KL đó chính là cận trên của tốc độ nén, giới hạn số nat mà mã tiềm ẩn được phép lưu trữ về đầu vào, còn sai số tái tạo đóng vai trò độ méo. Điểm khác biệt duy nhất nằm ở vị trí đặt trọng số đánh đổi: :eqref:`eq_mdl-ib_lagrangian` nhân trọng số $\beta$ vào lượng thông tin bảo toàn, còn bộ tự mã hóa biến phân đặt trọng số vào số hạng tốc độ KL, nên trọng số phạt KL lớn ở bên kia tương ứng với hệ số $\beta$ nhỏ ở đây.

<!--en:951b1d19-->
Mất mát entropy chéo của bộ giải mã và phân kỳ KL tới tiên nghiệm là hai đại lượng duy nhất trong toàn mục này tính được trực tiếp chỉ từ tập mẫu – cung cấp cận dưới cho một thông tin tương hỗ và cận trên cho thông tin tương hỗ kia. Mọi con số khác ta từng tính đều dựa vào giả thiết biết trước phân phối đồng thời, thứ không bao giờ có sẵn đối với ảnh hay văn bản thực tế. Sang :numref:`sec_mdl-mi-estimation`, ta sẽ đặt câu hỏi có thể ước lượng được bao nhiêu về bản thân thông tin tương hỗ khi chỉ có các mẫu dữ liệu trong tay.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:4fd3ebe5-->
Thông tin tương hỗ là phân kỳ KL giữa phân phối đồng thời và tích hai phân phối biên của nó, $I(X;Y)=D_{\textrm{KL}}(P_{X,Y}\,\|\,P_X\otimes P_Y)$; đại lượng này bằng không khi và chỉ khi $X$ và $Y$ độc lập, đồng thời bất biến dưới mọi phép tái tham số hóa khả nghịch trên từng biến. Khác với tương quan tuyến tính, nó phát hiện được mọi quan hệ phụ thuộc phi tuyến – gán $1.14$ nat cho cặp $X$ và $Y=X^2+0.3\epsilon$ dù tương quan tuyến tính của chúng bằng không. Theo bất đẳng thức xử lý dữ liệu, xử lý tuần tự không thể tự tạo thêm thông tin, dù các tầng mạng nơ-ron có thể sắp xếp lại thông tin sẵn có để bộ phân loại dễ trích xuất hơn. Bất đẳng thức Fano biến mọi mục tiêu tỷ lệ lỗi thành yêu cầu tối thiểu về thông tin tương hỗ, còn mất mát entropy chéo $L$ của bất kỳ mô hình xác suất nào cũng chứng nhận cận $I(X;Y)\ge H(Y)-L$. Dung lượng kênh và hàm tốc độ–độ méo của Shannon lần lượt xuất hiện như giá trị cực đại của thông tin tương hỗ theo đầu vào và giá trị cực tiểu theo bộ mã hóa có mất mát. Cuối cùng, nút thắt thông tin $\min I(X;Z)-\beta I(Y;Z)$ đặt bài toán học biểu diễn dưới dạng bài toán tốc độ–độ méo với độ méo do chính nhãn đích quy định: trên cặp biến Gauss nó suy sụp cho tới khi $\beta$ vượt quá $1/\rho^2$, còn ở dạng biến phân thì số hạng phạt tốc độ của nó trở thành bộ điều chuẩn KL quen thuộc của bộ tự mã hóa biến phân.

<!--en:2294243a-->
## Bài tập

<!--en:b9514c15-->
1. [code] **Các cặp từ hiếm và PMI.** Thông tin tương hỗ điểm :eqref:`eq_mdl-pmi_def` hiệu chỉnh số đếm đồng xuất hiện theo tần suất riêng của hai từ (:numref:`subsec_mdl-pmi`).
    1. Hãy chứng minh $\textrm{pmi}(x, y) \leq \min\{-\log p_X(x), -\log p_Y(y)\}$. Khi nào từng cận trong hai cận này đạt dấu bằng?
    1. Mở rộng bảng `counts` bằng cách thêm từ thứ nhất thứ tư là *sri* và từ thứ hai thứ tư là *lanka* chỉ xuất hiện duy nhất trong cặp bigram "sri lanka" với số đếm bằng $2$. Hãy tính lại pmi của "new york", "machine learning", "the day" và "sri lanka", rồi lặp lại với số đếm bằng $1$. Các ô có số đếm bằng không cho $\textrm{pmi} = -\infty$ khiến biểu thức `(p * pmi).sum()` trả về `nan`, nên hãy giới hạn tổng trên các ô khác không giống như hàm `mutual_information`.
    1. Hãy so sánh phần đóng góp $p_{X,Y}(x, y)\,\textrm{pmi}(x, y)$ của "new york" và "sri lanka" vào tổng $I(X;Y)$. Sau đó cộng thêm $1$ vào mọi ô đếm rồi tính lại hai giá trị pmi đó. Bạn sẽ dùng thước đo nào trong các điểm số trên để xếp hạng kết hợp từ và vì sao?
   :exlabel:`ex_mdl-mutual-information-rare-pairs`

<!--en:967370ca-->
1. **Thông tin Shannon so với thông tin khả dụng.** Nhãn $Y$ là một bit cân bằng. Khi $Y = 0$, đầu vào $X \in \mathbb{R}^2$ phân phối đều trên đường tròn bán kính $1$; khi $Y = 1$, đầu vào phân phối đều trên đường tròn bán kính $2$. Biểu diễn tính đặc trưng $Z = \|X\|^2$.
    1. Hãy chứng minh $I(Y;Z) = I(Y;X) = \ln 2$, mặc dù ánh xạ $x \mapsto \|x\|^2$ không khả nghịch. Điều kiện đạt dấu bằng nào trong bất đẳng thức xử lý dữ liệu ở :numref:`subsec_mdl-dpi` đã được thỏa mãn?
    1. Hãy chứng minh không có bộ phân loại tuyến tính $\hat y = \mathbf{1}(\mathbf{w}^\top \mathbf{x} + b > 0)$ nào phân loại đúng mọi điểm đầu vào, trong khi một phép cắt ngưỡng trên $Z$ làm được hoàn hảo.
    1. Các tầng của một mạng lập thành chuỗi Markov $X \to Z_1 \to Z_2 \to \cdots$. Hãy chỉ ra rằng tỷ lệ lỗi của bộ phân loại tốt nhất không giới hạn dạng hàm đọc từ $Z_\ell$ không thể giảm xuống khi $\ell$ tăng. Thế nhưng độ chính xác của một bộ phân loại tuyến tính khớp trên $Z_\ell$ vẫn thường xuyên tăng theo $\ell$. Vì sao ở đây không hề có mâu thuẫn?
    1. :citet:`Xu.Zhao.Song.ea.2020` đo lượng thông tin mà một họ hạn chế $\mathcal{V}$ gồm các bộ dự đoán $q(y \mid x)$ trích xuất được. Đặt $H_{\mathcal{V}}(Y \mid X) = \inf_{q \in \mathcal{V}} \mathbb{E}[-\log q(Y \mid X)]$, và gọi $H_{\mathcal{V}}(Y)$ là infimum tương tự lấy trên các bộ dự đoán thuộc $\mathcal{V}$ bỏ qua đầu vào. *Thông tin khả dụng* được định nghĩa là

       $$I_{\mathcal{V}}(X \to Y) = H_{\mathcal{V}}(Y) - H_{\mathcal{V}}(Y \mid X).$$

       Chọn $\mathcal{V}$ là họ hồi quy logistic trên đầu vào tương ứng. Hãy chứng minh $I_{\mathcal{V}}(X \to Y) = 0$ và $I_{\mathcal{V}}(Z \to Y) = \ln 2$. Đối với $X$, hãy sử dụng tính chất mất mát logistic kỳ vọng là hàm lồi theo $(\mathbf{w}, b)$ và bất biến khi quay vector $\mathbf{w}$. Đại lượng $I_{\mathcal{V}}$ đã vi phạm bất đẳng thức nào của :numref:`subsec_mdl-dpi`?
   :exlabel:`ex_mdl-mutual-information-usable-information`

<!--en:d6f095fe-->
1. **Hiệu ứng hiệp đồng và biểu đồ Venn.** Giả sử $X$ và $Y$ là hai bit cân bằng độc lập và $Z = X \oplus Y$ là phép tuyển loại trừ của chúng – bộ ba mà bài học đã tính được $I(X;Y) = 0$ và $I(X;Y \mid Z) = \ln 2$.
    1. Trong ba chuỗi Markov $X \to Z \to Y$, $X \to Y \to Z$ và $Y \to X \to Z$, chuỗi nào thực sự đúng? Do đó bất đẳng thức xử lý dữ liệu phát biểu được điều gì về bộ ba này?
    1. Trên phiên bản ba biến của biểu đồ :numref:`fig_mdl-mi-overlap`, phần diện tích chung của cả ba hình tròn sẽ ứng với *thông tin tương tác* $I(X;Y;Z) = I(X;Y) - I(X;Y \mid Z)$. Hãy chứng minh $I(X;Y;Z) = H(X) + H(Y) + H(Z) - H(X,Y) - H(X,Z) - H(Y,Z) + H(X,Y,Z)$, từ đó kết luận $I(X;Y;Z)$ đối xứng theo cả ba đối số.
    1. Hãy tính giá trị $I(X;Y;Z)$ cho bộ ba ở ý (a) và cho bộ ba bản sao giống hệt nhau $X = Y = Z$ của một bit cân bằng. Hai giá trị trái dấu ấy nói lên điều gì về việc vẽ biểu đồ ba hình tròn cho entropy?

   *Phỏng theo Thomas M. Cover và Joy A. Thomas,
   [Elements of Information Theory, 2nd ed.](https://www.wiley.com/en-us/Elements+of+Information+Theory%2C+2nd+Edition-p-9780471241959),
   Exercise 2.25, và David J. C. MacKay,
   [Information Theory, Inference, and Learning Algorithms](https://www.inference.org.uk/itprnn/book.pdf),
   Exercise 8.8.*
   :exlabel:`ex_mdl-mutual-information-synergy-conditioning-can-create`

<!--en:da4042cd-->
1. [code] **Suy diễn bất đẳng thức xử lý dữ liệu từ họ phân kỳ $f$.** Với mọi kênh ngẫu nhiên $\kappa$ ánh xạ đầu vào sang đầu ra ngẫu nhiên và hai phân phối đầu vào $P$ và $Q$ bất kỳ, hai phân phối đầu ra luôn thỏa mãn $D_f(P\kappa\,\|\,Q\kappa)\le D_f(P\,\|\,Q)$ đối với mọi phân kỳ $f$ (:numref:`subsec_mdl-f-div-data-processing`). Phân kỳ KL và phân kỳ $\chi^2(P\|Q)=\sum_x p(x)^2/q(x)-1$ là hai trường hợp cụ thể trong họ này.
    1. Giả sử $X\to Y\to Z$ là một chuỗi Markov. Chọn $P=P_{X,Y}$, $Q=P_X\otimes P_Y$ và kênh $\kappa$ biến $(x,y)$ thành $(x,z)$ với $z\sim p(z\mid y)$. Hãy chỉ ra rằng $P\kappa=P_{X,Z}$ và $Q\kappa=P_X\otimes P_Z$, từ đó kết luận $I(X;Z)\le I(X;Y)$.
    1. Cách chứng minh này không cung cấp được phần khẳng định nào trong mệnh đề xử lý dữ liệu của bài học?
    1. Với bài toán hai lần lật nối tiếp có xác suất lật $0.1$ và $0.2$, hãy tính phân kỳ KL và phân kỳ $\chi^2$ từ từng bảng đồng thời tới tích hai phân phối biên của nó ở thời điểm trước và sau lần lật thứ hai.
    1. Hãy chứng minh rằng đối với đầu vào cân bằng đi qua kênh lật xác suất $\delta$, ta có $\chi^2(P_{X,Y}\,\|\,P_X\otimes P_Y)=(1-2\delta)^2$, và kiểm tra lại các con số ở ý (c). Từ đó kết luận một lần lật tiếp theo với xác suất $\delta'$ sẽ nhân phân kỳ này với hệ số $(1-2\delta')^2$, tức bằng $0.36$ trong ví dụ trên. Tỷ số $I(X;Z)/I(X;Y)$ ở ý (c) có bằng đúng hệ số nhân này không?
   :exlabel:`ex_mdl-mutual-information-dpi-from-f-divergence`

<!--en:6c786c14-->
1. **Bất đẳng thức Fano và một mệnh đề đảo.** ● Bất đẳng thức Fano :eqref:`eq_mdl-fano` chặn dưới xác suất lỗi của mọi ước lượng $\hat Y = g(X)$ cho nhãn $Y$ gồm $k$ giá trị.
    1. Gọi $\hat Y(x) = \arg\max_y p(y \mid x)$ là nhãn có xác suất hậu nghiệm cao nhất. Hãy chứng minh xác suất lỗi của nó thỏa mãn $P_e \leq 1 - e^{-H(Y \mid X)}$. Hãy chặn dưới $\max_y p(y \mid x)$ bằng $\sum_y p(y \mid x)^2=\mathbb{E}[p(Y\mid X)\mid X=x]$, sau đó áp dụng bất đẳng thức Jensen một lần cho $\mathbb{E}[p(Y\mid X)]=\mathbb{E}\big[e^{\log p(Y\mid X)}\big]$.
    1. Một quan sát $X$ mang $I(X;Y) = 9$ nat về nhãn cân bằng $Y$ gồm $10{,}000$ lớp. Hãy dùng :eqref:`eq_mdl-fano` cùng kết quả ý (a) để kẹp khoảng tỷ lệ lỗi của bộ phân loại tốt nhất. Vì :eqref:`eq_mdl-fano` không giải được nghiệm dạng đóng theo $P_e$, hãy giải bằng phương pháp số. Độ rộng của khoảng kẹp này nói lên điều gì về việc dự báo tỷ lệ lỗi hạ nguồn chỉ từ giá trị thông tin tương hỗ?
   :exlabel:`ex_mdl-mutual-information-fano-converse`

<!--en:e39471f2-->
1. **Chứng chỉ mất mát và bất đẳng thức Fano.** Một bộ phân loại trên $k=10$ lớp cân bằng có tỷ lệ lỗi kiểm tra $P_e=0.08$ và mất mát kiểm tra $L=0.30$ nat.
    1. Bất đẳng thức Fano :eqref:`eq_mdl-fano` chứng nhận bao nhiêu nat cho $I(X;Y)$, và chứng chỉ mất mát :eqref:`eq_mdl-info-certificate` chứng nhận bao nhiêu nat?
    1. Với ước lượng $\hat Y=g(X)$ bất kỳ có xác suất lỗi $P_e$, xét mô hình $q(y\mid x)$ gán xác suất $1-P_e$ cho nhãn $y=g(x)$ và rải đều phần xác suất $P_e$ cho $k-1$ nhãn còn lại. Hãy chứng minh mất mát entropy chéo của mô hình này bằng đúng $H_b(P_e)+P_e\log(k-1)$, từ đó kết luận bất đẳng thức Fano chính là chứng chỉ mất mát của mô hình cụ thể ấy. Nó trùng với mô hình nào trong bốn mô hình đã đánh giá ở :numref:`subsec_mdl-loss-certificate`?
    1. Bộ phân loại ở ý (a) báo cáo mất mát nhỏ hơn mô hình được xây dựng từ quyết định cứng của nó ở ý (b). Độ tự tin dự đoán của nó phải có đặc điểm gì để đạt được điều đó? Hãy chỉ ra một cặp $(X,Y)$ có nhãn nhị phân cùng một mô hình có tỷ lệ lỗi $P_e$ chứng nhận được lượng thông tin lớn hơn hẳn mức mà bất đẳng thức Fano chứng nhận.
   :exlabel:`ex_mdl-mutual-information-certificate-and-fano`

<!--en:814ffd62-->
1. **Các kênh nhị phân.** ● Làm việc theo đơn vị nat với hàm entropy nhị phân $H_b$.
    1. Một *kênh chữ Z* truyền nguyên vẹn bit $0$ nhưng biến bit $1$ thành bit $0$ với xác suất $\tfrac12$. Hãy tính $I(X;Y)=H(Y)-H(Y\mid X)$ theo hàm của $a=P(X=1)$, và chứng minh biểu thức đạt cực đại tại $a=\tfrac25$ với giá trị $\ln\tfrac54$ nat. Vì sao phân phối đầu vào tối ưu lại gửi ký hiệu kém tin cậy ít hơn một nửa thời gian, nhưng không phải là không bao giờ gửi?
    1. Một đặc trưng nhận hai giá trị $\pm 1$ đi qua tầng dropout với tỷ lệ $\alpha$ – bị thay bằng $0$ với xác suất $\alpha$ và được co giãn lại nếu giữ nguyên. Hãy chứng minh *kênh xóa nhị phân* này có dung lượng bằng $(1 - \alpha)\ln2$ nat.
    1. Hãy tìm xác suất lật $\delta$ mà tại đó kênh đối xứng nhị phân có cùng dung lượng với tầng dropout ở mức $\alpha = 0.5$. Vì sao một bit bị lật ngấm ngầm lại làm tổn hao dung lượng nặng nề hơn một bit bị xóa công khai?
   :exlabel:`ex_mdl-information-theory-binary-channels`

<!--en:2eb79670-->
1. **Kênh truyền Gauss.** Xét $Y=X+N$ với nhiễu $N\sim\mathcal N(0,\sigma_N^2)$ độc lập với $X$, trong đó tín hiệu đầu vào chịu ràng buộc công suất $\mathbb{E}[X^2]\le P$.
    1. Hãy chỉ ra rằng $I(X;Y)=h(Y)-h(N)$ với mọi đầu vào có hàm mật độ.
    1. Trong các mật độ có cùng phương sai $s^2$, phân phối Gauss đạt entropy vi phân lớn nhất là $\tfrac12\log(2\pi e s^2)$. Hãy dùng tính chất này để chứng minh $h(Y)\le\tfrac12\log\big(2\pi e(P+\sigma_N^2)\big)$, từ đó kết luận dung lượng kênh bằng $C=\tfrac12\log(1+P/\sigma_N^2)$ và đạt được khi đầu vào tuân theo phân phối Gauss.
    1. Hãy tính giá trị $C$ tại các tỷ số tín hiệu trên nhiễu $P/\sigma_N^2=1,10,100$ theo cả đơn vị nat lẫn bit. Hãy chứng minh ở vùng tỷ số tín hiệu trên nhiễu cao, mỗi lần nhân đôi công suất $P$ chỉ cộng thêm khoảng $\tfrac12\ln2$ nat, tức nửa bit.
    1. Một mô hình khuếch tán thay một tọa độ dữ liệu $X$ (đã chuẩn hóa để $\mathbb{E}[X^2]=1$) bằng $\sqrt{a}\,X+\sqrt{1-a}\,\epsilon$ với $0<a<1$ và nhiễu độc lập $\epsilon\sim\mathcal N(0,1)$. Hãy chứng minh tọa độ đã làm nhiễu mang tối đa $\tfrac12\log\frac{1}{1-a}$ nat thông tin về $X$ bất kể phân phối của $X$ là gì, rồi tính giá trị cận này tại $a=0.5$ và $a=0.01$. Với phân phối dữ liệu nào thì cận đạt dấu bằng?
   :exlabel:`ex_mdl-mutual-information-gaussian-channel`

<!--en:5157012c-->
1. **Cận tốc độ của bộ tự mã hóa biến phân.** Xét $X\sim\mathcal N(0,1)$, chọn bộ mã hóa $Z=X+\sigma\epsilon$ như trong :numref:`subsec_mdl-gaussian-bottleneck` để $p(z\mid x)=\mathcal N(z;x,\sigma^2)$, và chọn tiên nghiệm $r=\mathcal N(0,1)$. Hãy sử dụng công thức $D_{\textrm{KL}}\big(\mathcal N(\mu,s^2)\,\|\,\mathcal N(0,1)\big)=\tfrac12(\mu^2+s^2-1-\log s^2)$.
    1. Hãy tính tường minh cả ba số hạng của :eqref:`eq_mdl-vib-rate-bound` và kiểm nghiệm lại đồng nhất thức. Tại $\sigma=1$, số hạng phạt KL đánh giá vọt cao hơn tốc độ thực bao nhiêu nat?
    1. Co giãn lại mã tiềm ẩn thành $Z'=Z/\sqrt{1+\sigma^2}$. Hãy chứng minh $I(X;Z')=I(X;Z)$ và lúc này bất đẳng thức cận trở thành đẳng thức chính xác.
    1. Tốc độ thông tin không phụ thuộc vào đơn vị thang đo của mã, nhưng cận biến phân thì có. Với một bộ mã hóa cho trước, tiên nghiệm $r$ nào biến cận trên thành đẳng thức? Do đó việc cực tiểu hóa số hạng phạt KL thực chất còn ép mã tiềm ẩn làm thêm điều gì ngoài việc hạ thấp tốc độ?
   :exlabel:`ex_mdl-mutual-information-vae-rate`

<!--en:d2e9212f-->
[Thảo luận](https://d2l.discourse.group/t/36836)

<!--en:95fa049a-->
Thông tin tương hỗ và nút thắt thông tin<br>**sự phụ thuộc · PMI · xử lý dữ liệu · bất đẳng thức Fano · dung lượng kênh · tốc độ–độ méo · IB**

<!--en:7beee3f5-->
::: {.slide title="Vì sao hệ số tương quan bỏ sót phụ thuộc phi tuyến"}

<!--en:acee9d16-->
[Động lực: tương quan bằng không, thông tin cao]{.kicker}

<!--en:c2c68ba5-->
Tương quan tuyến tính $\rho(X, Y) = \frac{\textrm{Cov}(X, Y)}{\sigma_X \sigma_Y}$ chỉ phát hiện các quan hệ đường thẳng. Hãy xét $X \sim \mathcal{N}(0, 1)$ và đường parabol nhiễu $Y = X^2 + 0.3\epsilon$ với $\epsilon \sim \mathcal{N}(0, 1)$:

<!--en:473fc21f-->
- Vì $X^3$ đối xứng lẻ quanh số không nên $\textrm{Cov}(X, Y) = \mathbb{E}[X^3] = 0$, kéo theo ($\implies$) $\rho(X, Y) = 0$; thế nhưng biết $X$ sẽ neo chặt $Y$ trong độ lệch chuẩn $0.3$ và chia sẻ **$1.14\text{ nats}$**, cao hơn cả cặp biến Gauss hai chiều tại $\rho = 0.9$ ($0.83\text{ nats}$).

<!--en:d33e01db-->
::: {.slide title="Entropy đồng thời và có điều kiện trên bài toán bit bị lật"}

<!--en:7b67a4e4-->
[Bài toán chuẩn xuyên suốt: kênh đối xứng nhị phân]{.kicker}

<!--en:cd2d76cd-->
Xét $X \in \{0, 1\}$ là một bit cân bằng ($H(X) = \ln 2 \approx 0.693\text{ nats}$) bị lật với xác suất $\delta = 0.1$ để sinh ra $Y$:

<!--en:502e9476-->
- **Entropy có điều kiện và đồng thời:** Mỗi hàng có $H(Y \mid X = x) = H_b(0.1) = 0.325\text{ nats}$, nên $H(X, Y) = 0.693 + 0.325 = 1.018\text{ nats}$ và $I(X; Y) = 0.693 - 0.325 = 0.368\text{ nats}$.

<!--en:acb783c7-->
::: {.slide title="Thông tin tương hỗ: phân kỳ KL tới phân phối độc lập"}

<!--en:55623f5d-->
[Định nghĩa cốt lõi]{.kicker}

<!--en:3c47a1ee-->
Nếu $X$ và $Y$ độc lập, phân phối đồng thời của chúng sẽ là tích hai phân phối biên $P_X \otimes P_Y$. **Thông tin tương hỗ** là phân kỳ KL từ phân phối đồng thời thực tới phân phối tích độc lập:

<!--en:0275e927-->
- **Tính trên bài toán bit bị lật ($\delta = 0.1$):** Phân phối tích độc lập đặt $0.25$ vào mọi ô, nên tỷ số $p_{X,Y}/(p_X p_Y)$ bằng $0.45/0.25 = 1.8$ trên đường chéo trùng nhau (trọng số $0.9$) và bằng $0.05/0.25 = 0.2$ ngoài đường chéo (trọng số $0.1$):
  $$I(X; Y) = 0.9\ln 1.8 + 0.1\ln 0.2 = 0.529 - 0.161 = 0.368\text{ nats} \approx 0.531\text{ bits}$$

<!--en:c24932c4-->
- **Góc nhìn KL có điều kiện (theo từng hàng):** Vì $\frac{p_{X,Y}(x, y)}{p_X(x)p_Y(y)} = \frac{p(y \mid x)}{p_Y(y)}$, đại lượng $I(X; Y) = \mathbb{E}_{x \sim P_X}\big[D_{\textrm{KL}}(p(y \mid x) \,\|\, p_Y(y))\big]$ đo mức độ quan sát $x$ làm dịch chuyển $Y$ ra xa tiên nghiệm biên $p_Y$.

<!--en:1af8dd7c-->
::: {.slide title="Tính đối xứng, không âm và phần giao entropy"}

<!--en:f311954a-->
[Các đồng nhất thức nền tảng]{.kicker}

<!--en:874ca09c-->
Thông tin tương hỗ kết nối với entropy thành phần, entropy đồng thời và entropy có điều kiện như thế nào?

<!--en:8b315f4f-->
- **Tính không âm và độc lập:** Theo bất đẳng thức Gibbs, $I(X; Y) = I(Y; X) \ge 0$, và $I(X; Y) = 0 \iff P_{X,Y} = P_X \otimes P_Y$ ($X$ và $Y$ độc lập).

<!--en:4e8dc7c7-->
- **Ba phân rã entropy tương đương:** Khai triển $\log\frac{p(x,y)}{p(x)p(y)}$ cho ta:
  $$I(X; Y) = H(X) + H(Y) - H(X, Y)$$
  $$I(X; Y) = H(X) - H(X \mid Y) = H(Y) - H(Y \mid X)$$

<!--en:78aafe80-->
- **Mức giảm độ bất định:** Trên bài toán bit bị lật, quan sát $X$ cắt giảm độ bất định của $Y$ một lượng $0.693 - 0.325 = 0.368\text{ nats}$.

<!--en:d7544852-->
::: {.slide title="Kiểm chứng thông tin tương hỗ rời rạc bằng mã lệnh"}

<!--en:da8d42f3-->
[Dạng phân kỳ KL so với mức giảm entropy]{.kicker}

<!--en:e344bb1e-->
Tính cả công thức phân kỳ KL lẫn mức giảm entropy có điều kiện $H(Y) - H(Y \mid X)$ trên bảng bit bị lật kích thước $2 \times 2$ đều xác nhận $I(X; Y) = 0.3681\text{ nats}$ ($0.531\text{ bits}$):

<!--en:25395426-->
::: {.slide title="Kiểm chứng thông tin tương hỗ rời rạc bằng mã lệnh (tiếp)"}

<!--en:da8d42f3-2-->
[Dạng phân kỳ KL so với mức giảm entropy]{.kicker}

<!--en:6c5248e1-->
Khi đã thiết lập bảng đồng thời cùng hai hàm phụ trợ, các phân phối biên cho phép tính $H(Y \mid X)$ và hai con đường tính $I(X; Y)$ cho kết quả khớp nhau:

<!--en:29ba9d06-->
::: {.slide title="Thông tin tương hỗ của cặp biến Gauss hai chiều"}

<!--en:4b8bedf4-->
[Công thức dạng đóng chính xác trong không gian liên tục]{.kicker}

<!--en:689b667d-->
Đối với cặp biến Gauss hai chiều $(X, Y)$ có hệ số tương quan $\rho \in (-1, 1)$, lấy điều kiện theo $X$ thu hẹp phương sai của $Y$ từ $\sigma_Y^2$ xuống $\sigma_Y^2(1 - \rho^2)$:

<!--en:57ef379b-->
- **Quy luật phương sai chưa giải thích:** Chỉ phụ thuộc duy nhất vào $1 - \rho^2$ ($0$ nat tại $\rho = 0$, $0.830$ nat tại $\rho = 0.9$, $1.959$ nat tại $\rho = 0.99$ và tiến ra $\infty$ khi $\rho \to \pm 1$).

<!--en:198eacca-->
::: {.slide title="Thông tin tương hỗ điểm và kết hợp từ cố định"}

<!--en:bbafe2a7-->
[Lực hút cục bộ so với lực đẩy]{.kicker}

<!--en:1a59ea52-->
Trong khi $I(X; Y)$ lấy trung bình trên mọi cặp kết cục, logarit tỷ số cho riêng một cặp đơn lẻ $(x, y)$ là **thông tin tương hỗ điểm**:

<!--en:3affe2db-->
- Chia cho tích hai tần suất biên $p_X(x)p_Y(y)$ giúp tách các kết hợp từ thực thụ (*new york*, *machine learning*) khỏi những cặp từ đi cạnh nhau chỉ vì cả hai đều phổ biến (*the day*):

<!--en:7d465a73-->
::: {.slide title="Tính thông tin tương hỗ phi tuyến trên parabol nhiễu"}

<!--en:f19f3738-->
[Cầu phương số 1D so với cận trên Gauss]{.kicker}

<!--en:f5909264-->
Với $X \sim \mathcal{N}(0, 1)$ và $Y = X^2 + 0.3\epsilon$ ($\rho = 0$), lấy điều kiện theo $X = x$ chỉ để lại nhiễu cộng Gauss $0.3\epsilon$ nên $h(Y \mid X) = \tfrac12\ln(2\pi e \cdot 0.09) = 0.215\text{ nats}$, trong khi cầu phương số 1D trên $p_Y(y)$ cho $h(Y) = 1.356\text{ nats}$ và $I(X; Y) = 1.141\text{ nats}$:

<!--en:dd051826-->
::: {.slide title="Bất biến tái tham số hóa dưới các song ánh"}

<!--en:d70da6fe-->
[Độc lập hệ tọa độ]{.kicker}

<!--en:c80c449c-->
Khác với entropy vi phân $h(X)$ (bị dịch chuyển theo đơn vị đo) hay tương quan tuyến tính $\rho(X, Y)$ (bị biến đổi dưới các phép kéo giãn phi tuyến), thông tin tương hỗ bất biến dưới mọi phép biến đổi khả nghịch của từng biến:

<!--en:f3dc5902-->
- **Vì sao định thức ma trận Jacobi triệt tiêu:** Với hai song ánh trơn $\tilde{x} = \phi(x)$ và $\tilde{y} = \psi(y)$, mật độ đồng thời biến đổi thành $p_{\tilde{X},\tilde{Y}}(\tilde{x}, \tilde{y}) = p_{X,Y}(x, y)|\det D\phi(x)|^{-1}|\det D\psi(y)|^{-1}$, còn tích hai mật độ biên $p_{\tilde{X}}(\tilde{x})p_{\tilde{Y}}(\tilde{y})$ cũng nhân thêm đúng hai thừa số định thức Jacobi đó nên giản ước sạch trong tỷ số $\frac{p_{\tilde{X},\tilde{Y}}}{p_{\tilde{X}}p_{\tilde{Y}}}$.

<!--en:94cb1038-->
- **Minh họa cụ thể trên cặp Gauss $\rho = 0.9$:** Áp dụng song ánh lập phương $X \mapsto X^3$ giữ nguyên hoàn toàn $I(X^3; Y) = I(X; Y) = 0.830\text{ nats}$, trong khi hệ số tương quan tuyến tính giảm từ $\rho = 0.900$ xuống $\frac{\mathbb{E}[X^3 Y]}{\sqrt{\textrm{Var}(X^3)\textrm{Var}(Y)}} = \frac{3\rho}{\sqrt{15}} = 0.697$.

<!--en:8b20a5b6-->
::: {.slide title="Thông tin tương hỗ có điều kiện và quy tắc dây chuyền"}

<!--en:000b53ac-->
[Phân rã ba biến]{.kicker}

<!--en:606a4192-->
Hai biến $X$ và $Y$ còn chia sẻ bao nhiêu thông tin sau khi đã quan sát biến thứ ba $Z$?

<!--en:a9802757-->
- **Thông tin tương hỗ có điều kiện:**
  $$I(X; Y \mid Z) = H(X \mid Z) - H(X \mid Y, Z) \ge 0$$
  bằng $\mathbb{E}_z[D_{\textrm{KL}}(P_{X,Y\mid z} \| P_{X\mid z}\otimes P_{Y\mid z})]$ và chỉ triệt tiêu khi và chỉ khi $X \perp Y \mid Z$.

<!--en:59e2e25b-->
- **Quy tắc dây chuyền cho thông tin tương hỗ:**
  $$I(X; Y, Z) = I(X; Z) + I(X; Y \mid Z) = I(X; Y) + I(X; Z \mid Y)$$

<!--en:9400d48e-->
- **Hai kênh lật nối tiếp ($\delta_1 = 0.1, \delta_2 = 0.2 \implies \delta = 0.26$):** $I(X; Y, Z) = 0.368 = 0.120 + 0.248\text{ nats}$.

<!--en:8f4cb2a6-->
::: {.slide title="Bất đẳng thức xử lý dữ liệu (DPI)"}

<!--en:16ea4e4a-->
[Xử lý tuần tự không thể tự sinh ra thông tin]{.kicker}

<!--en:c11f3f68-->
Ba biến ngẫu nhiên lập thành một **chuỗi Markov** $X \to Y \to Z$ nếu $Z$ chỉ phụ thuộc vào $(X, Y)$ thông qua $Y$ ($p(z \mid x, y) = p(z \mid y)$, hay tương đương $I(X; Z \mid Y) = 0$).

<!--en:82a7d2dc-->
**Định lý (bất đẳng thức xử lý dữ liệu):** Nếu $X \to Y \to Z$ là một chuỗi Markov thì
$$I(X; Z) \le I(X; Y)$$
đạt dấu bằng khi và chỉ khi $I(X; Y \mid Z) = 0$ (nghĩa là $X \to Z \to Y$ cũng là một chuỗi Markov).

<!--en:d7df146b-->
- **Chứng minh hai dòng từ quy tắc dây chuyền:** Khai triển $I(X; Y, Z)$ theo cả hai thứ tự:
  $$\begin{aligned} I(X; Z) + I(X; Y \mid Z) &= I(X; Y, Z) = I(X; Y) + \underbrace{I(X; Z \mid Y)}_{= 0 \text{ (Markov)}} \\ \implies I(X; Z) &= I(X; Y) - \underbrace{I(X; Y \mid Z)}_{\ge 0} \le I(X; Y) \quad \blacksquare \end{aligned}$$

<!--en:53c747b4-->
- **Thống kê đủ:** Đẳng thức $I(X; T(Y)) = I(X; Y)$ xảy ra khi và chỉ khi $T(Y)$ giữ lại trọn vẹn mọi điều $Y$ tiết lộ về $X$ ($p(x \mid y) = p(x \mid T(y))$, ví dụ tổng số mặt ngửa khi ước lượng độ lệch đồng xu).

<!--en:1c9ffe2f-->
::: {.slide title="Lấy điều kiện khác với xử lý tuần tự: hiệu ứng hiệp đồng XOR"}

<!--en:af0f3f9e-->
[Khi phép lấy điều kiện làm tăng thông tin tương hỗ]{.kicker}

<!--en:8905644d-->
Bất đẳng thức $I(X; Y \mid Z) \le I(X; Y)$ đúng bên trong chuỗi Markov $X \to Y \to Z$, nhưng *không* đúng trong trường hợp tổng quát. Nếu $X, Y$ là hai bit cân bằng độc lập và $Z = X \oplus Y$, việc quan sát $Z$ làm lượng thông tin chung giữa chúng nhảy vọt từ $0$ lên $\ln 2 = 0.693\text{ nats}$:

<!--en:fefa4e5b-->
::: {.slide title="Vai trò của các tầng mạng sâu: thông tin khả dụng"}

<!--en:478ba0ba-->
[Diễn giải DPI trong học sâu]{.kicker}

<!--en:cc3a9c8e-->
Dọc theo một mạng truyền thẳng $Y \to X \to Z_1 \to Z_2 \to \cdots$, bất đẳng thức xử lý dữ liệu bảo đảm:

<!--en:7c81ec36-->
- **Vì sao chiều sâu hữu ích:** Các tầng ẩn không thể tự tạo ra thông tin Shannon mới, nhưng chúng gỡ rối các đa tạp đồng tâm (ví dụ $Z_1 = \|X\|_2^2 \in \{1, 4\}$) để một tầng đọc tuyến tính bị giới hạn $\mathcal{V}$ trích xuất được trọn vẹn $\ln 2$ nat (**thông tin khả dụng**).

<!--en:40185af0-->
::: {.slide title="Bất đẳng thức Fano: muốn dự đoán đúng phải có thông tin"}

<!--en:bdb5f4d8-->
[Chặn dưới lỗi phân loại]{.kicker}

<!--en:a3abf1c7-->
Đầu vào $X$ phải mang tối thiểu bao nhiêu thông tin tương hỗ $I(X; Y)$ về nhãn $k$ lớp $Y$ để *bất kỳ* bộ phân loại nào $\hat{Y} = g(X) \in \{1, \ldots, k\}$ đạt được xác suất lỗi $P_e = \Pr(\hat{Y} \neq Y)$?

<!--en:d5cf21ad-->
**Định lý (bất đẳng thức Fano):** Với mọi nhãn đích $k$ lớp $Y$ và mọi bộ ước lượng $\hat{Y} = g(X) \in \{1, \ldots, k\}$ có tỷ lệ lỗi $P_e = \Pr(\hat{Y} \neq Y)$,
$$H_b(P_e) + P_e \log(k - 1) \ge H(Y \mid X) = H(Y) - I(X; Y)$$

<!--en:f6fe6a32-->
- **Trực giác mã hóa (sửa lỗi cho $\hat{Y}$):** Để khôi phục $Y$ từ $\hat{Y}$, ta truyền $H_b(P_e)$ nat báo xem $\hat{Y}$ có sai không, cộng thêm tối đa $\log(k-1)$ nat chỉ định lớp đúng trong số $k-1$ lớp còn lại mỗi khi dự đoán sai (xác suất $P_e$).

<!--en:8942ac01-->
::: {.slide title="Chứng minh ba bước cho bất đẳng thức Fano"}

<!--en:b5050e3a-->
[Biến chỉ báo lỗi và quy tắc dây chuyền]{.kicker}

<!--en:a5cd4e08-->
Đặt $W = \mathbf{1}\{\hat{Y} \neq Y\} \in \{0, 1\}$ là biến chỉ báo lỗi nhị phân ($P(W = 1) = P_e$). Khai triển entropy có điều kiện $H(W, Y \mid \hat{Y})$ theo hai thứ tự:

<!--en:72f63103-->
- **Bước 1 ($W$ là hàm tất định của $Y$ và $\hat{Y}$):**
  $$H(W, Y \mid \hat{Y}) = H(Y \mid \hat{Y}) + \underbrace{H(W \mid Y, \hat{Y})}_{= 0} = H(Y \mid \hat{Y})$$

<!--en:f3a8d82e-->
- **Bước 2 (khai triển theo $W$ trước rồi chặn trên cả hai số hạng):**
  $$H(W, Y \mid \hat{Y}) = \underbrace{H(W \mid \hat{Y})}_{\le H(W) = H_b(P_e)} + \underbrace{H(Y \mid W, \hat{Y})}_{= (1-P_e)\cdot 0 + P_e H(Y \mid W=1, \hat{Y}) \le P_e \log(k-1)}$$

<!--en:1d01ebcc-->
- **Bước 3 (áp dụng xử lý dữ liệu cho $Y \to X \to \hat{Y}$):** Vì $I(Y; \hat{Y}) \le I(Y; X)$ nên ta có $H(Y \mid X) \le H(Y \mid \hat{Y}) \le H_b(P_e) + P_e \log(k - 1)$. $\blacksquare$

<!--en:1adb090d-->
::: {.slide title="Chứng chỉ mất mát kiểm tra: I(X; Y) ≥ H(Y) − L"}

<!--en:8ea1d6d6-->
[Chứng chỉ biến phân Barber–Agakov]{.kicker}

<!--en:9a1ac2c9-->
Trong khi bất đẳng thức Fano dùng tỷ lệ lỗi cứng $P_e$, mọi bộ dự đoán xác suất $q(y \mid x)$ có mất mát entropy chéo kiểm định $L = \mathbb{E}_{(x,y) \sim P_{X,Y}}[-\log q(y \mid x)]$ đều trực tiếp chứng nhận một cận dưới cho $I(X; Y)$:

<!--en:2e08dc2e-->
::: {.slide title="Hai đường cong của Shannon: dung lượng kênh và tốc độ–độ méo"}

<!--en:ca5d986f-->
[Cực trị hóa thông tin tương hỗ]{.kicker}

<!--en:3200c44b-->
Hai giới hạn vận hành nền tảng của Shannon cho truyền thông và nén có mất mát là cặp bài toán cực trị đối ngẫu trên thông tin tương hỗ:

<!--en:dbde9b07-->
- **Dung lượng kênh (bên trái):** Cố định kênh nhiễu $p(y \mid x)$ và *cực đại hóa* theo phân phối đầu vào của bên phát: $C = \max_{p(x)} I(X; Y)$.

<!--en:6371804c-->
- **Tốc độ–độ méo (bên phải):** Cố định nguồn phát $p(x)$ và *cực tiểu hóa* theo bộ mã hóa có mất mát $p(\hat{x} \mid x)$ dưới ngân sách độ méo $D$: $R(D) = \inf_{p(\hat{x} \mid x): \mathbb{E}[d(X, \hat{X})] \le D} I(X; \hat{X})$.

<!--en:59c37705-->
::: {.slide title="Dung lượng của kênh đối xứng nhị phân"}

<!--en:bdc88c69-->
[Cực đại hóa theo phân phối đầu vào]{.kicker}

<!--en:4417ed13-->
Đối với kênh đối xứng nhị phân lật độc lập từng bit truyền đi với xác suất $\delta \in [0, 1]$, mọi hàng của $p(y \mid x)$ đều có entropy $H_b(\delta)$, nên $I(X; Y) = H(Y) - H_b(\delta)$ đạt cực đại khi $Y$ (và kéo theo $X$) có phân phối đều ($\tfrac12, \tfrac12$):

<!--en:3e0b5023-->
::: {.slide title="Tốc độ–độ méo Gauss: 1 bit giảm một nửa sai số RMS"}

<!--en:ff022d96-->
[Cực tiểu hóa trên các bộ mã hóa có mất mát]{.kicker}

<!--en:8a735c16-->
Đối với nguồn phát Gauss $X \sim \mathcal{N}(0, \sigma_X^2)$ dưới độ méo sai số bình phương $\mathbb{E}[(X - \hat{X})^2] \le D < \sigma_X^2$, hàm tốc độ–độ méo bằng:

<!--en:a6b4c083-->
- **Chứng minh cận dưới:**
  $$\begin{aligned} I(X; \hat{X}) &= h(X) - h(X - \hat{X} \mid \hat{X}) \ge h(X) - h(X - \hat{X}) \\ &\ge \tfrac12\log(2\pi e\sigma_X^2) - \tfrac12\log(2\pi e D) = \tfrac12\log(\sigma_X^2/D). \end{aligned}$$

<!--en:dacee9a1-->
- **Đạt dấu bằng qua kênh cộng nhiễu Gauss:** Mã hóa $Z = X + \sigma\epsilon$ rồi khôi phục bằng kỳ vọng hậu nghiệm $\hat{X} = \mathbb{E}[X \mid Z] = \frac{\sigma_X^2}{\sigma_X^2 + \sigma^2}Z$:

<!--en:25032209-->
::: {.slide title="Nút thắt thông tin dưới góc nhìn tốc độ–độ méo"}

<!--en:7785b855-->
[Học biểu diễn hướng tác vụ]{.kicker}

<!--en:775cbdfe-->
Dọc theo chuỗi $Y \to X \to Z$, **nút thắt thông tin** (Tishby và cộng sự, 1999) đánh đổi tốc độ nén lấy lượng thông tin nhãn được bảo toàn:

<!--en:fe9e26ce-->
- **Đồng nhất thức tốc độ–độ méo:** $I(Y; Z) = I(X; Y) - \mathbb{E}[D_{\textrm{KL}}(p(y \mid x) \| p(y \mid z))]$, và bộ mã hóa luôn suy sụp hoàn toàn ($I(X; Z) = 0$) bất cứ khi nào $\beta \le 1$.

<!--en:18d47a00-->
::: {.slide title="Nghiệm dạng đóng của nút thắt thông tin Gauss"}

<!--en:f3999d7e-->
[Đường biên lõm và chuyển pha]{.kicker}

<!--en:58bd9e8f-->
Đối với cặp biến Gauss hai chiều $(X, Y)$ có tương quan $\rho = 0.9$ ($I(X; Y) = 0.830\text{ nats}$) và bộ mã hóa cộng nhiễu $Z = X + \sigma\epsilon$, đặt tốc độ $u = I(X; Z) = \tfrac12\log(1 + \sigma^{-2})$ sẽ cho đường biên tối ưu chính xác:

<!--en:d5cf71e6-->
- **Đường cong lõm trên mặt phẳng thông tin:**
  $$I(Y; Z) = -\frac{1}{2}\log\Big(1 - \rho^2\big(1 - e^{-2u}\big)\Big)$$

<!--en:eaafdacf-->
- **Chuyển pha tại $\beta_c = 1/\rho^2$:** Đường biên rời gốc $(0, 0)$ với hệ số góc $\frac{dI(Y;Z)}{du}\big|_{u=0} = \rho^2 = 0.81$. Với mọi $\beta \le 1/\rho^2 \approx 1.235$, bộ mã hóa tối ưu **suy sụp** ($u^* = 0$).

<!--en:da41a32d-->
- **Điểm làm việc khi $\beta > 1/\rho^2$:**
  $$u^* = \frac{1}{2}\log\frac{\rho^2(\beta - 1)}{1 - \rho^2}$$

<!--en:a5abeba0-->
::: {.slide title="Kiểm chứng chuyển pha nút thắt và VIB"}

<!--en:bb361bb0-->
[Tìm kiếm lưới và bộ tự mã hóa biến phân]{.kicker}

<!--en:3a09721b-->
Tìm kiếm trên lưới $4{,}001$ mức nhiễu $\sigma$ xác nhận hiện tượng suy sụp tại $\beta = 1.20$ và kích hoạt mở mã hóa tại $\beta = 1.25$:

<!--en:a03ce4b3-->
- **Nút thắt thông tin biến phân (VIB) và VAE:** Khi chưa biết $p(z)$, thay nó bằng tiên nghiệm $r(z) = \mathcal{N}(0, I)$ sẽ chặn trên tốc độ qua $\mathbb{E}_x[D_{\textrm{KL}}(p(z \mid x) \| r(z))] = I(X; Z) + D_{\textrm{KL}}(p(z) \| r(z)) \ge I(X; Z)$, đúng bằng số hạng điều chuẩn KL của bộ tự mã hóa biến phân.

<!--en:ec8af6e0-->
::: {.slide title="Kiểm tra khái niệm: kênh ghép tầng, dung lượng và IB"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:e140a4fa-->
Hãy tự giải ba bài toán dưới đây:

<!--en:90ca82e6-->
1. **Hai đường truyền nhiễu mắc nối tiếp:** Bit cân bằng $X$ đi qua kênh lật có $\delta_1 = 0.1$ sinh ra $Y$, rồi $Y$ đi qua kênh lật độc lập có $\delta_2 = 0.2$ sinh ra $Z$. Hãy tính $I(X; Y)$, $I(X; Z)$, $I(X; Z \mid Y)$ và $I(X; Y \mid Z)$?

<!--en:10a664c4-->
2. **Dung lượng kênh đối xứng nhị phân:** Vì sao kênh BSC có xác suất lật $\delta = 1.0$ lại đạt cùng dung lượng ($\ln 2\text{ nats}$) như kênh không nhiễu ($\delta = 0$), trong khi $\delta = 0.5$ có dung lượng bằng $0$?

<!--en:82db2a1b-->
3. **Điểm làm việc của nút thắt Gauss:** Đối với cặp Gauss tại $\rho = 0.9$ ($\rho^2 = 0.81$), hãy tính tốc độ tối ưu $u^* = I(X; Z)^*$ và thông tin nhãn bảo toàn $I(Y; Z)^*$ tại nhân tử đánh đổi $\beta = 2$.

<!--en:29b5f4fc-->
::: {.slide title="Kiểm tra khái niệm: kênh ghép tầng, dung lượng và IB (tiếp)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:61ccedf4-->
1. **Các kênh lật nối tiếp:** $I(X; Y) = \ln 2 - H_b(0.1) = 0.368\text{ nats}$. Xác suất lật gộp bằng $0.1(0.8) + 0.9(0.2) = 0.26$, nên $I(X; Z) = \ln 2 - H_b(0.26) = 0.120\text{ nats}$. Theo chuỗi Markov $X \to Y \to Z$, ta có $I(X; Z \mid Y) = 0$, và quy tắc dây chuyền cho $I(X; Y \mid Z) = 0.368 - 0.120 = 0.248\text{ nats}$.

<!--en:1c996b23-->
2. **Dung lượng BSC:** $C(\delta) = \ln 2 - H_b(\delta)$. Tại $\delta = 1$, mọi bit đều bị đảo ngược một cách tất định ($H_b(1) = 0$) nên bên thu chỉ cần lật ngược lại; tại $\delta = 0.5$, đầu ra là đồng xu cân bằng độc lập với đầu vào ($H_b(0.5) = \ln 2 \implies C = 0$).

<!--en:7fa4c5a5-->
3. **Nút thắt Gauss tại $\beta = 2$:** Vì $\beta = 2 > 1/0.81 = 1.235$, ta có $u^* = \tfrac12\ln\frac{0.81(1)}{0.19} = 0.725\text{ nats}$ và $I(Y; Z)^* = \tfrac12\ln\frac{1}{2(0.19)} = 0.484\text{ nats}$.

<!--en:58236a55-->
::: {.slide title="Tóm tắt: thông tin tương hỗ và nút thắt thông tin"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:aa4f0aae-->
| Khái niệm / định lý | Công thức toán học | Tính bất biến / cận then chốt | Vai trò trong học sâu |

<!--en:ee62a718-->
| **Thông tin tương hỗ** | $I(X; Y) = D_{\textrm{KL}}(P_{X,Y} \| P_X \otimes P_Y)$ | $I(\phi(X); \psi(Y)) = I(X; Y)$ với mọi song ánh | Đo sự phụ thuộc phi tuyến tùy ý theo đơn vị nat |

<!--en:b2b0f861-->
| **Thông tin tương hỗ Gauss** | $I(X; Y) = -\tfrac12\log(1 - \rho^2)$ | Chỉ phụ thuộc vào tỷ phần phương sai chưa giải thích $1-\rho^2$ | Bài toán chuẩn chính xác; phân kỳ khi $\rho \to \pm 1$ ($Y = X$) |

<!--en:a02b1212-->
| **Thông tin tương hỗ điểm (PMI)** | $\textrm{pmi}(x, y) = \log\frac{p(x,y)}{p(x)p(y)}$ | $\mathbb{E}_{P_{X,Y}}[\textrm{pmi}] = I(X; Y)$; $\mathbb{E}_{P_X\otimes P_Y}[e^{\textrm{pmi}}] = 1$ | Xếp hạng kết hợp từ NLP; nghiệm critic tối ưu của Word2Vec và InfoNCE |

<!--en:ee010d62-->
| **Xử lý dữ liệu (DPI)** | $X \to Y \to Z \implies I(X; Z) \le I(X; Y)$ | Độ hụt là $I(X; Y \mid Z) \ge 0$ (bằng 0 khi và chỉ khi là thống kê đủ) | Các tầng không tạo thêm thông tin nhãn mà biến đổi cho dễ đọc tuyến tính |

<!--en:25ba3240-->
| **Fano và chứng chỉ mất mát** | $H_b(P_e) + P_e\log(k-1) \ge H(Y \mid X)$; $I \ge H(Y) - L$ | Đúng với mọi bộ phân loại $\hat{Y} = g(X)$ hay mô hình $q(y \mid x)$ | Chứng nhận thông tin đầu vào tối thiểu từ độ chính xác kiểm tra hoặc NLL |

<!--en:b457bcb6-->
| **Dung lượng và tốc độ–độ méo** | $C = \max_{p(x)} I(X; Y)$; $R(D) = \min_{\mathbb{E}d \le D} I(X; \hat{X})$ | BSC: $\ln 2 - H_b(\delta)$; tốc độ–độ méo Gauss: $\tfrac12\log(\sigma_X^2/D)$ | Giới hạn cơ bản của kênh truyền nhiễu và bộ tự mã hóa có mất mát |

<!--en:d145d996-->
| **Nút thắt thông tin** | $\min_{p(z\mid x)} I(X; Z) - \beta I(Y; Z)$ | Suy sụp Gauss khi $\beta \le 1/\rho^2$; tốc độ VIB $\le \mathbb{E}[D_{\textrm{KL}}(p \| r)]$ | Nén hướng tác vụ; lý giải số hạng điều chuẩn KL của VAE |
