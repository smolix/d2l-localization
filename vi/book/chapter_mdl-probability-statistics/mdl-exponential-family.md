<!--en:8bc79012-->
# Họ phân phối mũ

<!--en:2b826c43-->
Hồi quy tuyến tính, hồi quy logistic và hồi quy softmax mỗi mô hình cực tiểu hóa một hàm mất mát khác nhau. Thế nhưng khi lấy đạo hàm các hàm mất mát đó theo trọng số mô hình, cả ba lại cho ra đúng cùng một quy tắc huấn luyện: đầu vào nhân với hiệu giữa dự đoán và quan sát. Khi ba phép suy dẫn tưởng chừng tách biệt cùng hội tụ về một công thức, thường sẽ có một cấu trúc chung nằm bên dưới. Danh mục phân phối trong :numref:`sec_mdl-distributions`, nơi kỳ vọng và phương sai của mỗi phân phối dường như đòi hỏi một mẹo biến đổi đại số riêng, cũng gợi lên cùng mối nghi vấn đó.

<!--en:87ff74cf-->
Hãy xét đồng xu xuyên suốt chương này với 9 lần ngửa trong 13 lần tung. Ước lượng tự nhiên cho xác suất mặt ngửa của nó là $9/13\approx0.69$. Nếu ta khớp một mô hình hồi quy logistic chỉ gồm một hệ số điều chỉnh duy nhất vào đúng 13 lần tung ấy, mô hình đi tới con số $9/13$ theo một con đường gián tiếp: tầng cuối của nó tính tỷ số cược logarit (log-odds) $\log(9/4)\approx0.81$, rồi hàm sigmoid ánh xạ giá trị đó ngược trở lại $9/13$. Vì sao phải đi đường vòng qua log-odds thay vì làm việc trực tiếp với xác suất?

<!--en:eabb1d2a-->
Một ý tưởng duy nhất giải đáp trọn vẹn cả hai câu đố. Hầu hết các phân phối trong danh mục của chúng ta đều viết được dưới một dạng chính tắc chung, trong đó tham số chỉ đi vào qua hàm mũ của một tổ hợp tuyến tính gồm vài thống kê của dữ liệu. Những phân phối mang cấu trúc này hợp thành *họ phân phối mũ* (exponential family), và đối với đồng xu, tham số nằm trên số mũ chính là log-odds. Đáng chú ý là bốn tính chất trọng tâm suy ra trực tiếp chỉ từ dạng biểu diễn này: kỳ vọng và phương sai đơn giản là hai đạo hàm đầu tiên của cùng một hàm số; ước lượng hợp lý cực đại trở thành bài toán tối ưu lồi có gradient luôn bằng dự đoán trừ quan sát; hàm softmax tự động xuất hiện khi ta mô hình hóa nhãn lớp; và tiên nghiệm có cùng dạng cấu trúc được cập nhật chỉ bằng phép cộng số đếm.

<!--en:07fb0f7f-->
Đối với học sâu, tính chất thứ hai là kết quả trung tâm, còn tính chất thứ nhất là công cụ để chứng minh nó (:numref:`subsec_mdl-moment-matching` và :numref:`subsec_mdl-glm`). Kết hợp lại, chúng cho biết nên ghép hàm mất mát nào với một kiểu nhãn mới, chẳng hạn dữ liệu đếm, và khi nào phép khớp hợp lý cực đại không hề có nghiệm hữu hạn, như trường hợp đồng xu ra mặt ngửa trong tất cả các lần tung. Hai phần trong mục này có thể bỏ qua ở lần đọc đầu tiên: cách suy dẫn từ nguyên lý entropy cực đại (:numref:`subsec_mdl-max-entropy-derivation`), vốn giải thích nguồn gốc của dạng mũ, cùng các cách suy dẫn khác của hàm softmax từ bài toán lựa chọn có nhiễu và vật lý thống kê.

<!--en:c1b046d8-->
## Một dạng chung cho nhiều phân phối

<!--en:2db131ca-->
Hãy bắt đầu với phân phối đơn giản nhất trong danh mục là một phép tung đồng xu đơn lẻ, rồi biến đổi đại số cho tới khi đại lượng log-odds tự tách riêng ra. Bước biến đổi nhỏ đó sẽ hé lộ dạng tổng quát phải có cấu trúc như thế nào.

<!--en:3b52c6d0-->
### Phân phối Bernoulli ở dạng mũ

<!--en:b576acb9-->
Một đồng xu có xác suất mặt ngửa $p$ sẽ ra mặt ngửa ($x=1$) với xác suất $p$ và mặt sấp ($x=0$) với xác suất $1-p$. Ở mục trước ta đã gộp cả hai trường hợp vào một biểu thức duy nhất là $p^x(1-p)^{1-x}$. Để thấy kết quả $x$ và tham số $p$ tương tác ra sao, hãy lấy logarit và nhóm các số hạng chứa $x$ lại:

<!--en:b91082d3-->
Hãy để ý hai vai trò tách bạch rõ rệt đến mức nào: kết quả chỉ xuất hiện qua tích của $x$ với log-odds $\log\frac{p}{1-p}$, trong khi số hạng thứ hai chỉ phụ thuộc vào $p$. Hãy đặt tên cho log-odds là $\eta=\log\frac{p}{1-p}$ và viết lại số hạng thứ hai theo $\eta$. Giải theo $p$ cho $p=e^\eta/(1+e^\eta)$, suy ra $1-p=1/(1+e^\eta)$ và $\log(1-p)=-\log(1+e^\eta)$. Lấy hàm mũ hai vế, ta được

<!--en:1ef41930-->
Xác suất của đồng xu giờ đây là hàm mũ của một hàm tuyến tính theo $x$, trừ đi một số hạng hoàn toàn không phụ thuộc vào $x$. Số hạng thứ hai ấy đơn giản là hằng số chuẩn hóa: hai trọng số chưa chuẩn hóa là $e^{0}=1$ và $e^\eta$, có tổng bằng $1+e^\eta$.

<!--en:f9561e8e-->
Ba thành phần từ biểu thức này sẽ lặp lại xuyên suốt mục này. *Thống kê* $T(x)=x$ là phần thông tin quan trọng của kết quả. *Tham số tự nhiên* (natural parameter) $\eta$ nhân với thống kê đó; với phân phối Bernoulli, đây chính là log-odds, còn gọi là *logit*. Cuối cùng, *hàm log phân hoạch* (log-partition function) $A(\eta)=\log(1+e^\eta)$ là logarit của hằng số chuẩn hóa, một hàm quen thuộc dưới tên gọi *softplus*. Đọc ngược lại phép thế ở trên,

<!--en:0cc4b161-->
Như vậy, hàm sigmoid của hồi quy logistic chẳng qua chỉ là ánh xạ đưa tham số tự nhiên của đồng xu quay về kỳ vọng của nó. Không ai phải tự nghĩ ra hàm này cả.

<!--en:4e89b38b-->
Đối với ví dụ đồng xu xuyên suốt của ta, tần suất mặt ngửa thực nghiệm $9/13$ tương ứng với tham số tự nhiên

<!--en:42a0731c-->
và hàm sigmoid đưa nó quay trở lại ngay lập tức: $\operatorname{sigmoid}(\log\frac94)=\frac{9/4}{1+9/4}=\frac{9}{13}$. Ngay sau đây, ta sẽ thấy vì sao $\hat\eta$ là ước lượng hợp lý cực đại của log-odds, và độ cong của hàm mất mát quanh $\hat\eta$ cho biết điều gì về mức độ bất định của ước lượng đó.

<!--en:536cf90c-->
### Định nghĩa và các thành viên

<!--en:86e7a195-->
Cách viết lại phân phối Bernoulli của ta có ba bộ phận chuyển động: một thống kê của dữ liệu, một tham số nhân với nó và một đại lượng chuẩn hóa. Tổng quát hóa lên nhiều thống kê cùng lúc, đồng thời cho phép một trọng số cố định không phụ thuộc tham số trên mỗi kết quả, ta thu được một khuôn mẫu duy nhất bao trùm phần lớn danh mục phân phối.

<!--en:18de9a23-->
Một họ phân phối được gọi là *họ phân phối mũ* nếu hàm khối xác suất hoặc hàm mật độ của nó có thể viết dưới dạng

<!--en:df4eb014-->
Ở dạng này, dữ liệu và tham số chỉ tương tác với nhau thông qua tích vô hướng $\boldsymbol\eta^\top T(\mathbf x)$. *Độ đo cơ sở* (base measure) $h(\mathbf x)\ge0$ gán một trọng số cố định cho từng kết quả độc lập với tham số, và miền nơi $h>0$ xác định giá (support) của phân phối. Các *tham số tự nhiên* $\boldsymbol\eta\in\mathbb R^d$ là những tham số điều chỉnh được, còn các *thống kê đủ* (sufficient statistics) $T(\mathbf x)\in\mathbb R^d$ là các đặc trưng của dữ liệu được nhân với chúng. *Hàm log phân hoạch* là logarit của hằng số chuẩn hóa,

<!--en:f677e5c1-->
với phép tích phân dành cho hàm mật độ liên tục và phép lấy tổng dành cho biến rời rạc $\mathbf x$. Nói một cách giản dị, $A$ là hằng số bảo đảm :eqref:`eq_mdl-exp_family` có tích phân hoặc tổng bằng một, và miền tham số tự nhiên hợp lệ gồm những giá trị làm cho $A(\boldsymbol\eta)$ hữu hạn. Phân phối Bernoulli là trường hợp đặc biệt ứng với $h(x)=1$, $T(x)=x$ và $A(\eta)=\log(1+e^\eta)$.

<!--en:47709c82-->
Vì sao các đặc trưng $T(\mathbf x)$ được gọi là *đủ*? Bởi vì chúng nắm giữ toàn bộ thông tin mà dữ liệu có thể cung cấp về $\boldsymbol\eta$. Với $n$ quan sát độc lập, hàm hợp lý đồng thời phân tích thành

<!--en:9bd2ca60-->
Các tham số chỉ tiếp xúc với dữ liệu thông qua tổng $\sum_i T(\mathbf x_i)$. Hai tập dữ liệu bất kỳ có cùng tổng này sẽ sinh ra hai hàm hợp lý chỉ sai khác nhau một thừa số hằng độc lập với $\boldsymbol\eta$, nên chúng cho ra cùng một ước lượng tham số. Đối với đồng xu, tổng này đơn giản là tổng số lần ngửa. Mọi hoán vị của 13 lần tung đều có cùng xác suất dưới mọi giá trị tham số của đồng xu, nên một khi đã biết có 9 lần ra mặt ngửa thì thứ tự xuất hiện của chúng không bổ sung thêm bất kỳ thông tin nào nữa.

<!--en:146d02a0-->
Đối chiếu từng thành phần với :eqref:`eq_mdl-exp_family` giúp nhận diện nhanh chóng các thành viên khác của họ. Với phân phối Poisson có tốc độ $\lambda$, xác suất xảy ra $k$ sự kiện là $\frac{\lambda^k e^{-\lambda}}{k!}=\frac{1}{k!}\exp(k\log\lambda-\lambda)$, nên ta đọc được ngay $h(k)=1/k!$, $T(k)=k$, $\eta=\log\lambda$ và $A(\eta)=e^\eta=\lambda$. Một phân phối Gauss chưa biết cả kỳ vọng lẫn phương sai cần tới hai thống kê. Khai triển bình phương trên số mũ và gom các số hạng theo $x$ và $x^2$ cho ta

<!--en:ff94da24-->
suy ra $T(x)=(x,x^2)^\top$ và $h(x)=1/\sqrt{2\pi}$. Lưu ý rằng tham số tự nhiên thứ hai bắt buộc phải âm ngặt: khi $\eta_2<0$, thừa số $e^{\eta_2 x^2}$ tạo ra sự suy giảm nhanh ở hai đuôi của phân phối Gauss, trong khi với $\eta_2\ge0$ thì tích phân chuẩn hóa tính $A$ phân kỳ. :numref:`tab_mdl-exp-family-members` tổng hợp các phân phối này cùng một số thành viên thông dụng khác.

<!--en:cfaffde1-->
:Các thành viên của họ phân phối mũ. Ở mỗi hàng, xác suất hoặc hàm mật độ có dạng $h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$; phân phối nhị thức đòi hỏi số phép thử $n$ cố định và phân phối Laplace đòi hỏi tham số vị trí $\mu$ cố định.

<!--en:a55d4b51-->
| phân phối | $h(\mathbf x)$ | $T(\mathbf x)$ | $\boldsymbol\eta$ | $A(\boldsymbol\eta)$ |

<!--en:8db143d3-->
| Bernoulli($p$) | $1$ | $x$ | $\log\frac{p}{1-p}$ | $\log(1+e^\eta)$ |

<!--en:dc56212e-->
| Nhị thức($n,p$) | $\binom nx$ | $x$ | $\log\frac{p}{1-p}$ | $n\log(1+e^\eta)$ |

<!--en:21b7fc9d-->
| Poisson($\lambda$) | $1/k!$ | $k$ | $\log\lambda$ | $e^\eta$ |

<!--en:8c9ad817-->
| Hạng mục, one-hot $\mathbf y$ | $1$ | $\mathbf y$ | các logit $\mathbf z$ | $\log\sum_k e^{z_k}$ |

<!--en:bbbfc8e0-->
| Mũ($\lambda$) | $1$ với $x\ge0$ | $x$ | $-\lambda$ | $-\log(-\eta)$ |

<!--en:0ee9af8a-->
| Laplace($\mu,b$) | $1$ | $\lvert x-\mu\rvert$ | $-1/b$ | $\log(-2/\eta)$ |

<!--en:9ec2eb22-->
Hàng phân phối hạng mục biểu diễn xác suất các lớp thông qua các logit, làm nảy sinh hàm softmax mà nguồn gốc của nó sẽ được khảo sát trong :numref:`subsec_mdl-softmax-origins`. Hai thành viên nữa nằm ở số chiều cao hơn: phân phối Gauss đa biến với thống kê đủ $\mathbf x$ và $\mathbf x\mathbf x^\top$ cùng tham số tự nhiên $\boldsymbol\Sigma^{-1}\boldsymbol\mu$ và $-\frac12\boldsymbol\Sigma^{-1}$, và phân phối đa thức với số lần rút cố định. Cần nhớ rằng cách tách giữa $h$, $\boldsymbol\eta$ và $T$ không phải duy nhất. Sự dư thừa duy nhất có ảnh hưởng về sau nằm ở hàng phân phối hạng mục: vì tổng $K$ phần tử của vector one-hot luôn bằng một, một trong $K$ giá trị logit là dư thừa (:numref:`subsec_mdl-moment-matching`).

<!--en:28675ccd-->
### Phân phối nằm ngoài họ phân phối mũ

<!--en:a3f2c92c-->
Không phải phân phối nào cũng khớp vào khuôn mẫu :eqref:`eq_mdl-exp_family`, và hai ngoại lệ kinh điển thất bại vì hai lý do khác nhau rất giàu tính gợi mở.

<!--en:3051d62e-->
Thứ nhất, hãy xét phân phối đều $U(0,\theta)$ có hàm mật độ bằng $1/\theta$ trên $[0,\theta]$ và bằng không ở ngoài đoạn đó. Ở đây chính miền giá của phân phối dịch chuyển theo tham số $\theta$. Ngược lại, mọi họ phân phối mũ đều có miền giá cố định là tập hợp nơi $h>0$, bởi thừa số hàm mũ không bao giờ triệt tiêu. Miền giá thay đổi làm biến đổi căn bản bài toán ước lượng. Giả sử ta quan sát ba mẫu rút: $0.1$, $0.2$ và $0.9$. Hàm hợp lý bằng $\theta^{-3}$ khi $\theta\ge0.9$ và bằng $0$ khi $\theta<0.9$ (một giá trị $\theta$ nhỏ hơn không bao giờ sinh ra nổi $0.9$), nên ước lượng hợp lý cực đại chính là cực đại mẫu $\hat\theta=\max_i x_i=0.9$.

<!--en:01d0b203-->
Bên trong một họ phân phối mũ, như ta sẽ sớm chứng minh, ước lượng hợp lý cực đại luôn cho kỳ vọng theo mô hình của thống kê đủ bằng với trung bình mẫu của nó. Nếu đem quy tắc ấy áp vào đây, việc đặt kỳ vọng $\theta/2$ bằng $\bar x=0.4$ sẽ cho $\theta=0.8$, một giá trị mà dưới đó mẫu quan sát $0.9$ là bất khả thi. Vì hàm hợp lý của phân phối đều phụ thuộc vào dữ liệu thông qua giá trị cực đại chứ không phải qua một tổng, bộ công cụ của mục này không áp dụng được. Bài tập :exref:`ex_mdl-maximum-likelihood-moving-support` trong :numref:`sec_mdl-maximum_likelihood` so sánh dáng điệu của hai ước lượng này khi cỡ mẫu tăng lên.

<!--en:5d7dce8a-->
Các phân phối đuôi nặng nằm ngoài họ mũ vì một lý do thứ hai. Phân phối *Student-$t$* phát sinh khi lấy một phân phối Gauss có độ chính xác $1/\sigma^2$ ngẫu nhiên; phép lấy trung bình theo độ chính xác đó thay thế hai đuôi suy giảm nhanh dạng $e^{-x^2}$ bằng hai đuôi suy giảm đa thức (bài tập :exref:`ex_mdl-distributions-student-t` suy dẫn hàm mật độ này). Với thang đo đơn vị và $\nu$ bậc tự do, hàm hợp lý của $n$ quan sát là tích các nhân tử $\bigl(1+(x_i-\mu)^2/\nu\bigr)^{-(\nu+1)/2}$, không thể nén lại thành bất kỳ số lượng cố định các tổng nào của dữ liệu. Thực tế, một định lý cổ điển của Pitman, Koopman và Darmois khẳng định rằng trong các họ chính quy có miền giá cố định, chỉ các họ phân phối mũ mới sở hữu thống kê đủ có số chiều cố định :cite:`Darmois.1935,Koopman.1936,Pitman.1936`.

<!--en:4faaf7be-->
Hệ quả thực tiễn là tính lồi của âm log hợp lý, điều mà ta sẽ chứng minh luôn đúng cho mọi họ phân phối mũ, có thể bị phá vỡ bên ngoài họ này. Đối với phân phối Student-$t$, khi dữ liệu tách thành hai cụm cách xa nhau, hàm âm log hợp lý theo tham số vị trí $\mu$ sẽ xuất hiện một cực tiểu cục bộ riêng ở gần mỗi cụm.

<!--en:d5404ca4-->
## Entropy cực đại

<!--en:af6bb889-->
Cho đến nay, dạng mũ mới chỉ xuất hiện nhờ viết lại các phân phối quen thuộc. Một câu hỏi sâu sắc hơn là dạng biểu diễn này thực chất bắt nguồn từ đâu. Giả sử toàn bộ những gì ta biết về một đại lượng ngẫu nhiên chỉ là giá trị trung bình của một vài thống kê. Ta nên chọn phân phối nào? Đáng ngạc nhiên là phân phối không giả định thêm bất cứ điều gì ngoài các giá trị trung bình ấy luôn là một thành viên của họ phân phối mũ.

<!--en:7663b62d-->
### Entropy và con xúc xắc thiên lệch

<!--en:a73fb297-->
Để diễn đạt chính xác ý "không giả định thêm điều gì ngoài các giá trị trung bình", ta cần một thước đo mức độ dàn trải hay không thiên kiến áp đặt của một phân phối. Với phân phối $p=(p_1,\dots,p_K)$ trên một tập hữu hạn, *entropy* được định nghĩa là

<!--en:1e129d82-->
đo bằng đơn vị nat, với quy ước $0\log0=0$. Mỗi số hạng lấy độ bất ngờ $-\log p_k$ của kết quả $k$ nhân trọng số là xác suất của nó, nên entropy đơn giản là độ bất ngờ trung bình. Con xúc xắc sáu mặt cân bằng gán cho mỗi mặt độ bất ngờ $\log6$, tạo ra entropy bằng $\log6\approx1.79$ nat. Con xúc xắc luôn ra mặt sáu không ẩn chứa chút bất ngờ nào và có entropy bằng $0$. Trong tất cả các phân phối trên $K$ kết quả, phân phối đều đạt mức entropy lớn nhất có thể là $\log K$, một khẳng định mà ta sẽ chứng minh ngay sau đây.

<!--en:e3ee0141-->
E. T. Jaynes đã đặt bài toán qua một câu đố cụ thể :cite:`Jaynes.1957`. Giả sử ai đó cho bạn biết một con xúc xắc sáu mặt có điểm trung bình bằng $4.5$ thay vì $3.5$, và không nói thêm bất cứ điều gì khác. Có rất nhiều phân phối trên $\{1,\dots,6\}$ đạt kỳ vọng $4.5$. Gán xác suất $1/2$ cho mặt $3$ và $1/2$ cho mặt $6$ là một lựa chọn như vậy, song nó lại mạnh bạo khẳng định rằng các mặt $1$, $2$, $4$ và $5$ không bao giờ xuất hiện, một tuyên bố hoàn toàn không có cơ sở từ thông tin được cung cấp. Entropy của nó chỉ vỏn vẹn bằng $\log2\approx0.69$.

<!--en:5f173b7d-->
*Nguyên lý entropy cực đại* (principle of maximum entropy) của Jaynes chọn, trong số mọi phân phối khớp với các giá trị trung bình đã biết, phân phối có entropy lớn nhất – tức lựa chọn ít áp đặt nhất phù hợp với tri thức hiện có. Hãy nêu kết quả trước khi đi vào chứng minh. Nghiệm cực đại duy nhất là một *phép nghiêng mũ* (exponential tilt) của phân phối đều,

<!--en:115b6a04-->
với $\eta$ được chỉnh sao cho kỳ vọng bằng $4.5$. Phân phối chỉ tập trung vào mặt ba và mặt sáu đã đánh mất $\log6-\log2\approx1.10$ trên tổng số $1.79$ nat của xúc xắc cân bằng để đạt mức kỳ vọng này. Trước khi chạy đoạn mã dưới đây, hãy tạm dừng và đoán xem phép nghiêng mũ phải hy sinh bao nhiêu entropy. Vì kỳ vọng của phân phối nghiêng mũ tăng đơn điệu theo $\eta$, phương pháp chia đôi đơn giản sẽ tìm ra giá trị chính xác của $\eta$.

<!--en:9396c2f1-->
Phân phối thu được lập thành cấp số nhân qua các mặt: mỗi mặt có xác suất cao gấp $e^{0.371}\approx1.45$ lần mặt liền dưới nó. Entropy của nó đạt $1.61$ nat, chỉ hy sinh $0.18$ nat so với xúc xắc cân bằng, và đặt $\eta=0$ sẽ khôi phục lại xúc xắc cân bằng. :numref:`fig_mdl-prob-maxent-die` so sánh các phép nghiêng mũ ứng với ba mức kỳ vọng yêu cầu khác nhau.

<!--en:729f115b-->
![Các phân phối entropy cực đại của con xúc xắc khi điểm gieo trung bình được cố định ở $3.5$, $4.5$ và $5.5$ (các hình tam giác đen). Mỗi phân phối là một phép nghiêng mũ $p_k\propto e^{\eta k}$ của phân phối đều; khi kỳ vọng yêu cầu tăng lên, độ nghiêng $\eta$ lớn dần và entropy $H$ giảm xuống.](../img/mdl-prob-maxent-die.svg)

<!--en:6460058c-->
Hãy để ý rằng phép nghiêng này đã mang sẵn dạng họ phân phối mũ :eqref:`eq_mdl-exp_family`, với $h\equiv1$ trên sáu mặt, thống kê $T(k)=k$ và tham số tự nhiên $\eta$. Việc cố định kỳ vọng của một thống kê rồi cực đại hóa entropy đã dẫn ta đi thẳng tới hàm mũ của một bội số thống kê đó. Đây không phải sự trùng hợp riêng của con xúc xắc.

<!--en:b412bcee-->
### Mệnh đề entropy cực đại

<!--en:3b915aec-->
Để phát biểu định lý tổng quát, ta cần mở rộng nhẹ khái niệm entropy, bởi một số không gian kết quả mang sẵn các trọng số nền tự nhiên. Với phân phối $q$ và độ đo cơ sở $h$, *entropy tương đối theo* $h$ là

<!--en:8b1b8fd5-->
cho các kết quả rời rạc, và thay dấu tổng bằng dấu tích phân cho các hàm mật độ liên tục. Đặt $h\equiv1$ sẽ thu lại entropy thông thường đã định nghĩa ở trên.

<!--en:cd9c22a7-->
Phép chứng minh so sánh trực tiếp một phân phối ứng viên bất kỳ $q$ với một thành viên $p$ của họ phân phối mũ. Cho hai phân phối $p$ và $q$ trên cùng không gian với $p(\mathbf x)>0$ tại mọi nơi có $q(\mathbf x)>0$, *phân kỳ Kullback–Leibler* của $q$ so với $p$ là $D_{\textrm{KL}}(q\|p)=\sum q\log(q/p)$ lấy tổng trên các kết quả có $q>0$, hoặc tích phân tương ứng đối với hàm mật độ :cite:`Cover.Thomas.1999`. :numref:`sec_mdl-information_theory` nghiên cứu sâu về entropy và phân kỳ này. Toàn bộ những gì ta cần ở đây chỉ là một bất đẳng thức sơ cấp được chứng minh bằng một đường tiếp tuyến duy nhất: vì hàm logarit lõm nên $\log u\le u-1$ với mọi $u>0$, và dấu bằng chỉ xảy ra tại $u=1$ (:numref:`fig_mdl-prob-gibbs-tangent`).

<!--en:5256800a-->
![Cận đường tiếp tuyến $\log u\le u-1$. Đường logarit lõm (màu lam) nằm phía dưới tiếp tuyến của nó tại $u=1$ (màu cam) với mọi $u>0$ và chỉ tiếp xúc tại đúng điểm đó.](../img/mdl-prob-gibbs-tangent.svg)

<!--en:d3831096-->
**Bổ đề (bất đẳng thức Gibbs).** *Phân kỳ Kullback–Leibler không bao giờ âm,*

<!--en:3ad9ecc7-->
*và dấu bằng xảy ra khi và chỉ khi $q=p$.*

<!--en:006d5240-->
**Chứng minh.** Áp dụng cận tiếp tuyến $\log u \le u-1$ với $u=p(\mathbf x)/q(\mathbf x)$ rồi lấy tổng trên mọi kết quả có $q(\mathbf x)>0$:

<!--en:1831a734-->
Dấu bằng ở bất đẳng thức thứ nhất đòi hỏi $p=q$ tại mọi nơi có $q>0$. Điều đó kéo theo $\sum_{q>0}p=1$, khiến $p$ không còn chút khối lượng xác suất nào bên ngoài miền giá của $q$, do đó $p=q$ ở khắp mọi nơi. $\blacksquare$

<!--en:3094e2ff-->
**Mệnh đề (entropy cực đại).** *Cho $p(\mathbf x)=h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$ là một thành viên của họ phân phối mũ, và cho $q$ là bất kỳ phân phối nào (có hàm mật độ, trong trường hợp liên tục) triệt tiêu tại mọi nơi $h$ triệt tiêu, có kỳ vọng thống kê hữu hạn $\mathbb{E}_q[T(\mathbf x)]$ và khớp với $p$ trên kỳ vọng đó: $\mathbb{E}_q[T(\mathbf x)]=\mathbb{E}_p[T(\mathbf x)]$. Khi đó $H_h[q]\le H_h[p]$, và dấu bằng xảy ra khi và chỉ khi $q=p$.*

<!--en:34e90e8d-->
**Chứng minh.** Tách logarit trong $H_h[q]$ bằng cách chèn $p$ vào giữa: $\log\frac qh=\log\frac qp+\log\frac ph$. Số hạng thứ nhất cho $-D_{\textrm{KL}}(q\|p)\le0$ theo bất đẳng thức Gibbs, vốn áp dụng được vì $p>0$ tại mọi nơi có $h>0$. Số hạng thứ hai tuyến tính theo thống kê đủ, $\log\frac ph=\boldsymbol\eta^\top T-A(\boldsymbol\eta)$, nên $q$ chỉ xuất hiện thông qua kỳ vọng của nó trên $T$:

<!--en:f1011b40-->
Đẳng thức ở giữa dùng ràng buộc kỳ vọng, còn đẳng thức cuối lặp lại đúng phép tính đó với $p$ thay cho $q$. Kết hợp hai số hạng cho ta $H_h[q]=H_h[p]-D_{\textrm{KL}}(q\|p)\le H_h[p]$, với dấu bằng chỉ xảy ra khi $q=p$. $\blacksquare$

<!--en:998eab3a-->
Bước then chốt nằm ở số hạng thứ hai: vì $\log(p/h)$ tuyến tính theo $T$, số hạng chéo chỉ phụ thuộc vào $q$ thông qua $\mathbb{E}_q[T]$, vốn đã bị giữ cố định bởi ràng buộc. Nói một cách dễ hiểu, *bất cứ khi nào có một thành viên của họ phân phối mũ thỏa mãn các ràng buộc kỳ vọng, nó chính là phân phối duy nhất đạt entropy lớn nhất trong tất cả các phân phối thỏa mãn các ràng buộc đó*. Đáng chú ý là ta không hề cần tới nhân tử Lagrange, và phép chứng minh xác nhận trực tiếp cực đại toàn cục chứ không chỉ là một điểm dừng.

<!--en:f0f1a02a-->
Đối với con xúc xắc thiên lệch, phép nghiêng mũ với $\eta\approx0.371$ thuộc họ phân phối có $h\equiv1$ cùng $T(k)=k$ và đạt kỳ vọng $4.5$, nên nó là nghiệm cực đại duy nhất. Ba phân phối quen thuộc suy ra ngay lập tức như những hệ quả trực tiếp:

<!--en:3798277c-->
* *Không có ràng buộc* ($T\equiv0$): mọi $q$ đều hợp lệ và nghiệm cực đại là $p\propto h$, miễn là $h$ có tổng hữu hạn. Trên một tập hữu hạn với $h\equiv1$, đây là phân phối đều có entropy $\log K$; con xúc xắc cân bằng ứng với $K=6$.

<!--en:374039aa-->
* *Cố định kỳ vọng và phương sai trên $\mathbb R$*: với $T(x)=(x,x^2)$ và $h$ là hằng số, nghiệm cực đại là phân phối Gauss. Vì $h$ hằng số chỉ làm dịch chuyển $H_h$ đi một hằng số cố định, phân phối Gauss có entropy lớn nhất trong mọi hàm mật độ có kỳ vọng và phương sai cho trước.

<!--en:cedb4cf7-->
* *Cố định kỳ vọng trên tập số đếm* $\{0,1,2,\dots\}$ với $T(k)=k$: chọn $h(k)=1/k!$ biến nghiệm cực đại hóa $H_h$ có kỳ vọng $m$ thành phân phối Poisson với tốc độ $\lambda=m$, trong khi chọn $h\equiv1$ lại cho phân phối hình học $p_k=(1-r)r^k$ với $r=m/(1+m)$. Chính độ đo cơ sở quyết định phân phối nào sẽ xuất hiện, như được khảo sát trong bài tập :exref:`ex_mdl-distributions-max-entropy-integers`.

<!--en:4477359b-->
Cần cẩn thận không bỏ qua giả thiết rằng tồn tại một thành viên trong họ thỏa mãn các ràng buộc. Giả sử ta chỉ cố định kỳ vọng $m$ trên toàn bộ $\mathbb R$ với $h\equiv1$. Hàm mật độ ứng viên $e^{\eta x}$ không khả tích trên $\mathbb R$ với bất kỳ $\eta$ nào, nên không có thành viên nào tồn tại. Mà bản thân bài toán cực đại hóa cũng không có nghiệm: phân phối Gauss $\mathcal N(m,s^2)$ có kỳ vọng $m$ và entropy $\frac12\log(2\pi e s^2)$, tăng không bị chặn khi $s\to\infty$.

<!--en:a2e4d3cd-->
## Hàm log phân hoạch

<!--en:6a878855-->
Trong danh mục của :numref:`sec_mdl-distributions`, mỗi kỳ vọng và phương sai dường như đều đòi hỏi một thủ thuật riêng: $X^2=X$ cho phân phối Bernoulli, tổng các lần tung độc lập cho phân phối nhị thức, phép dịch chỉ số chuỗi cho phân phối Poisson và tích phân từng phần cho phân phối Gauss. Bên trong họ phân phối mũ, tất cả các phép tính ấy gom gọn vào một thao tác duy nhất: lấy đạo hàm của hàm log phân hoạch $A$. Đạo hàm bậc nhất cho kỳ vọng, đạo hàm bậc hai cho phương sai, và chính hàm số đó chi phối ước lượng hợp lý cực đại.

<!--en:b49a1e74-->
### Tính chất mômen

<!--en:2e519c27-->
Hãy nhớ lại rằng $A(\boldsymbol\eta)$ là logarit của một tích phân hoặc tổng các hàm mũ $\exp(\boldsymbol\eta^\top T(\mathbf x))$. Khi lấy đạo hàm một hàm logarit như vậy, thừa số $T(\mathbf x)$ được kéo xuống và gắn trọng số là xác suất của $\mathbf x$, tức đơn giản là kỳ vọng của $T$.

<!--en:7bd98881-->
**Mệnh đề (kỳ vọng của thống kê đủ).** *Đối với một phân phối thuộc họ mũ :eqref:`eq_mdl-exp_family`,*

<!--en:d509ff8f-->
**Chứng minh.** Lấy đạo hàm :eqref:`eq_mdl-log_partition` dưới dấu tích phân. Phép đổi thứ tự này hợp lệ ở phần trong của tập tham số tự nhiên nơi $A(\boldsymbol\eta)<\infty$ :cite:`Folland.1999`; tập hợp đó lồi (theo bất đẳng thức Hölder), và từ đây về sau ta luôn xét $\boldsymbol\eta$ nằm trong phần trong của nó. Viết $Z(\boldsymbol\eta)=e^{A(\boldsymbol\eta)}=\int h(\mathbf x)e^{\boldsymbol\eta^\top T(\mathbf x)}d\mathbf x$, quy tắc dây chuyền cho $\nabla A = (\nabla Z)/Z$, trong đó

<!--en:88381bad-->
Chia cho $Z=e^{A}$ đưa thừa số $e^{-A}$ vào bên trong dấu tích phân, hoàn thiện hàm mật độ :eqref:`eq_mdl-exp_family`:

<!--en:86caf876-->
Lấy đạo hàm $\nabla A=(\nabla Z)/Z$ lần thứ hai với cùng phép đổi thứ tự dưới dấu tích phân sẽ tạo ra ma trận hiệp phương sai của các thống kê đủ:

<!--en:7d832733-->
Nói ngắn gọn, độ dốc của $A$ là kỳ vọng của $T$, còn độ cong của nó là hiệp phương sai của $T$. Vì mọi ma trận hiệp phương sai đều bán xác định dương ($\mathbf v^\top\textrm{Cov}(T)\mathbf v=\textrm{Var}(\mathbf v^\top T)\ge0$ với mọi $\mathbf v$; :numref:`subsec_mdl-psd`), hàm log phân hoạch $A$ luôn là hàm lồi.

<!--en:81ac625a-->
Hãy kiểm tra kết quả này trên hai ví dụ quen thuộc. Đối với đồng xu, $A(\eta)=\log(1+e^\eta)$ cho $A'(\eta)=\operatorname{sigmoid}(\eta)=p$ là kỳ vọng Bernoulli, và $A''(\eta)=\operatorname{sigmoid}(\eta)\bigl(1-\operatorname{sigmoid}(\eta)\bigr)=p(1-p)$ là phương sai của nó. Tại $\hat\eta=\log\frac94$, hai giá trị này lần lượt bằng $9/13\approx0.692$ và $\frac{9}{13}\cdot\frac{4}{13}=\frac{36}{169}\approx0.213$. Đối với phân phối Poisson, đạo hàm của $A(\eta)=e^\eta$ là chính nó, nên tại $\lambda=4$ ($\eta=\log4$) cả $A'$ lẫn $A''$ đều bằng $4$. Vì các mômen đơn thuần là các đạo hàm, vi phân tự động có thể tính trực tiếp chúng cho bất kỳ hàm $A$ nào viết được bằng mã lệnh. Hãy kiểm chứng cả hai trường hợp.

<!--en:1682f1da-->
Cả hai đạo hàm đều khớp với kỳ vọng và phương sai giải tích trên cả bốn chữ số được in ra. Hãy để ý rằng đẳng thức nổi tiếng giữa kỳ vọng và phương sai của phân phối Poisson, vốn từng đòi hỏi biến đổi chuỗi lũy thừa trong danh mục trước đây, nay rút gọn về đúng một dòng: $A=A'=A''$ với $A(\eta)=e^\eta$.

<!--en:3d6bc368-->
### Ước lượng hợp lý cực đại như phép khớp mômen

<!--en:ef636d4f-->
Tính chất mômen biến ước lượng hợp lý cực đại thành một điều kiện hết sức gọn gàng trên kỳ vọng: mô hình sau khi khớp phải tái tạo đúng trung bình mẫu của các thống kê đủ. Cho các quan sát độc lập $\mathbf x_1,\dots,\mathbf x_n$, lấy âm logarit của hàm hợp lý dạng tích từ :eqref:`eq_mdl-exp_family` cho ta

<!--en:bc1d398e-->
Ở đây dữ liệu chỉ xuất hiện thông qua tổng $\sum_{i=1}^n T(\mathbf x_i)$. Vì $A$ lồi còn số hạng thứ hai tuyến tính theo $\boldsymbol\eta$, hàm âm log hợp lý là hàm lồi theo $\boldsymbol\eta$. Cho gradient của nó bằng không và áp dụng tính chất mômen :eqref:`eq_mdl-exp_family_moment`, ta thu được

<!--en:a9492f94-->
Do đó, ước lượng hợp lý cực đại đặt kỳ vọng thống kê đủ theo mô hình bằng với trung bình mẫu quan sát được – một nguyên lý gọi là *khớp mômen* (moment matching). Và vì hàm mục tiêu lồi, mọi nghiệm của phương trình này đều tự động là điểm cực tiểu toàn cục.

<!--en:e8072e76-->
Hãy xem nguyên lý này cho kết quả gì đối với đồng xu có 9 mặt ngửa trong 13 lần tung. Hàm âm log hợp lý của nó là $13A(\eta)-9\eta=13\log(1+e^\eta)-9\eta$. Đạo hàm $13\operatorname{sigmoid}(\eta)-9$ triệt tiêu tại đúng điểm thỏa mãn $\operatorname{sigmoid}(\hat\eta)=9/13$, cho $\hat\eta=\log\frac94\approx0.811$. Tại điểm cực tiểu này, hàm mất mát bằng

<!--en:80f9bd29-->
tức gấp 13 lần entropy của một đồng xu có xác suất mặt ngửa $9/13$, $-\frac9{13}\log\frac9{13}-\frac4{13}\log\frac4{13}\approx0.617$. Tại điểm tối ưu, mất mát trung bình trên mỗi lần tung đúng bằng entropy của đồng xu đã khớp.

<!--en:87945294-->
Đồng nhất thức này đúng cho mọi họ phân phối mũ có $h\equiv1$: âm log hợp lý trung bình tại $\hat{\boldsymbol\eta}$ bằng $A(\hat{\boldsymbol\eta})-\hat{\boldsymbol\eta}^\top\bar T$, trong khi entropy của phân phối đã khớp bằng $A(\hat{\boldsymbol\eta})-\hat{\boldsymbol\eta}^\top\nabla A(\hat{\boldsymbol\eta})$. Vì $\nabla A(\hat{\boldsymbol\eta})=\bar T$, hai đại lượng này trùng khít nhau.

<!--en:f459688d-->
Đạo hàm bậc hai của hàm mất mát tại điểm cực tiểu là $13A''(\hat\eta)=13\cdot\frac{36}{169}=\frac{36}{13}\approx2.77$. Độ cong lớn có nghĩa là hàm mất mát dốc đứng lên khi rời khỏi $\hat\eta$, giúp ghim chặt giá trị log-odds. Mười ba lần tung vẫn để lại biên độ dao động khá rộng: dịch chuyển một khoảng $1/\sqrt{2.77}\approx0.60$ ra xa $\hat\eta\approx0.81$ chỉ làm hàm mất mát tăng thêm chừng nửa nat. :numref:`sec_mdl-maximum_likelihood` nhận diện độ cong này là thông tin Fisher và chuyển nó thành thanh sai số. :numref:`fig_mdl-prob-log-partition` minh họa cả đường tiếp tuyến của $A$ tại $\hat\eta$ lẫn hình dáng của hàm âm log hợp lý.

<!--en:1b322e5c-->
![Trái: hàm log phân hoạch Bernoulli $A(\eta)=\log(1+e^\eta)$ cùng các đường tiệm cận và tiếp tuyến tại $\hat\eta=\log(9/4)$ có hệ số góc bằng kỳ vọng $9/13$. Phải: hàm âm log hợp lý $13A(\eta)-x\eta$ ứng với $x=9$ mặt ngửa trong 13 lần tung (đạt cực tiểu tại $\hat\eta$) và ứng với $x=13$ mặt ngửa (giảm đơn điệu với mọi $\eta$ và không có điểm cực tiểu hữu hạn).](../img/mdl-prob-log-partition.svg)

<!--en:d41a3653-->
Có một lưu ý quan trọng: phương trình khớp mômen $\nabla A(\hat{\boldsymbol\eta})=\bar T$ chỉ có nghiệm nếu $\bar T$ là giá trị kỳ vọng mà một thành viên nào đó trong họ thực sự đạt tới được. Đối với đồng xu Bernoulli, các kỳ vọng đạt được có dạng $\operatorname{sigmoid}(\eta)$ với $\eta$ thực, tức khoảng mở $(0,1)$. Nếu cả 13 lần tung đều ra mặt ngửa thì $\bar T=1$ nằm trên biên và không thể đạt tới. Hàm âm log hợp lý trở thành $13A(\eta)-13\eta=13\log(1+e^{-\eta})$, giảm đơn điệu với mọi $\eta$: nó bằng $9.01$ tại $\eta=0$, $0.087$ tại $\eta=5$ và $0.0006$ tại $\eta=10$. Hàm tiến sát về $0$ nhưng không bao giờ chạm tới, nên không tồn tại điểm cực tiểu hữu hạn; xác suất được khớp tiến dần tới $1$ khi $\hat\eta\to\infty$.

<!--en:109e606c-->
Hồi quy logistic đụng phải đúng bức tường này bất cứ khi nào có một siêu phẳng tách biệt hoàn toàn hai lớp trong tập huấn luyện: hàm mất mát cứ tiếp tục giảm khi trọng số phóng lớn lên, đẩy các trọng số tiến ra vô cùng. Bổ sung một phân phối tiên nghiệm lên tham số (như ta sẽ giới thiệu ở cuối mục này) hoặc sử dụng suy giảm trọng số sẽ khôi phục điểm tối ưu hữu hạn; bài tập :exref:`ex_mdl-maximum-likelihood-small-samples-boundary` trong :numref:`sec_mdl-maximum_likelihood` trình bày chi tiết vấn đề này.

<!--en:73696a36-->
Khi điểm cực tiểu tồn tại, nó sẽ là duy nhất nếu hàm âm log hợp lý lồi ngặt. Điều đó xảy ra khi $\textrm{Cov}(T)$ xác định dương, nghĩa là không có tổ hợp tuyến tính không tầm thường nào của các thống kê đủ nhận giá trị hằng trên toàn bộ miền giá. Cách tham số hóa như vậy được gọi là *tối tiểu* (minimal). Phân phối hạng mục tham số hóa bằng đủ cả $K$ giá trị logit không phải là tối tiểu: $K$ tọa độ one-hot luôn có tổng bằng một, nên cộng cùng một hằng số vào mọi logit không làm thay đổi bất kỳ xác suất nào. Hệ quả là hàm âm log hợp lý phẳng dọc theo phương $\mathbf 1$, và tập nghiệm cực tiểu tạo thành một đường thẳng chứ không phải một điểm đơn lẻ. Các thư viện học sâu vẫn giữ nguyên cả $K$ logit và tận dụng tính bất biến tịnh tiến này để trừ đi logit lớn nhất trước khi lấy hàm mũ nhằm bảo đảm ổn định số (:numref:`sec_softmax_concise`).

<!--en:88369871-->
### Mô hình tuyến tính tổng quát

<!--en:ea490941-->
Các mô hình học có giám sát dự đoán phân phối có điều kiện của nhãn $y$ khi biết đầu vào $\mathbf x$. Một *mô hình tuyến tính tổng quát* (generalized linear model, GLM) chọn phân phối đó từ một họ phân phối mũ :eqref:`eq_mdl-exp_family` và đưa đầu vào đi qua một ánh xạ tuyến tính $\mathbf W^\top\mathbf x$ (gộp hệ số điều chỉnh vào một đặc trưng hằng số). Lựa chọn gọn đẹp nhất đặt ánh xạ tuyến tính này bằng trực tiếp tham số tự nhiên, $\boldsymbol\eta = \mathbf W^\top\mathbf x$, cách ghép đôi được gọi là *hàm liên kết chính tắc* (canonical link). Viết $\boldsymbol\mu(\mathbf x) = \nabla A(\boldsymbol\eta) = \mathbb{E}[T(y)\mid\mathbf x]$ cho kỳ vọng của thống kê đủ do mô hình dự đoán, âm log hợp lý của một mẫu đơn lẻ là $A(\boldsymbol\eta) - \boldsymbol\eta^\top T(y) - \log h(y)$. Theo tính chất mômen :eqref:`eq_mdl-exp_family_moment`, gradient của nó theo $\boldsymbol\eta$ đơn giản là $\boldsymbol\mu(\mathbf x) - T(y)$. Áp dụng quy tắc dây chuyền qua $\boldsymbol\eta = \mathbf W^\top\mathbf x$ lập tức cho ta

<!--en:e085ef9d-->
Dù thuộc họ phân phối mũ nào, gradient cũng luôn bằng đầu vào nhân với sai số dự đoán: kỳ vọng dự đoán trừ đi thống kê quan sát được. Khi đã nắm trong tay tính chất mômen, điều bí ẩn ở đầu mục này được giải đáp chỉ trong hai dòng. Hơn nữa, hàm mất mát lồi theo $\mathbf W$ vì nó là hàm hợp của hàm lồi $A$ với một hàm tuyến tính theo $\mathbf W$ rồi cộng thêm một số hạng tuyến tính. Lưu ý rằng công thức gradient gọn gàng này gắn riêng với hàm liên kết chính tắc: mô hình probit trong :numref:`subsec_mdl-softmax-origins` lại đưa cùng điểm số tuyến tính đó vào hàm phân phối tích lũy Gauss, khiến gradient xuất hiện thêm một thừa số biến thiên theo giá trị dự đoán. Bốn mô hình quen thuộc lần lượt xuất hiện chỉ bằng cách thay đổi họ phân phối mũ:

<!--en:8675ed42-->
| nhãn $y$ | họ phân phối | $T(y)$ | kỳ vọng $\boldsymbol\mu(\mathbf x)$ | mô hình |

<!--en:7c7f0de8-->
| số thực | phân phối Gauss, phương sai 1 | $y$ | $\eta$ | hồi quy tuyến tính |

<!--en:01e50342-->
| có hoặc không | Bernoulli | $y \in \{0, 1\}$ | $\operatorname{sigmoid}(\eta)$ | hồi quy logistic |

<!--en:a24cb1ac-->
| một trong $K$ lớp | hạng mục | one-hot $\mathbf y$ | $\mathrm{softmax}(\boldsymbol\eta)$ | hồi quy softmax |

<!--en:a99e5965-->
| số đếm | Poisson | $y$ | $e^{\eta}$ | hồi quy Poisson |

<!--en:6e359d6e-->
Để quan sát quy tắc này trên một loại nhãn ít quen thuộc hơn, hãy xét mô hình Poisson cho dữ liệu đếm. Nếu mô hình dự đoán kỳ vọng $e^\eta=3$ cho một đầu vào mà số đếm quan sát được là $y=5$, thì gradient của hàm mất mát theo $\eta$ bằng $3-5=-2$. Một bước hạ gradient do đó sẽ làm tăng $\eta$ và đẩy kỳ vọng dự đoán nhích lên về phía $5$.

<!--en:03db5103-->
Ở hàng đầu tiên, việc cố định phương sai Gauss bằng $1$ đẩy số hạng bậc hai $e^{-y^2/2}$ vào độ đo cơ sở $h(y)$, nhờ đó âm log hợp lý rút gọn về hàm mất mát bình phương của :numref:`sec_linear_regression` sai khác một hằng số cộng. Mạng nơ-ron sâu giữ nguyên tầng cuối cùng này (một ánh xạ tuyến tính sang tham số tự nhiên kết hợp với âm log hợp lý của họ phân phối), đồng thời thay đầu vào thô $\mathbf x$ bằng các biểu diễn học được. Mặc dù hàm mất mát tổng thể không còn lồi theo trọng số của mạng, gradient của nó theo các tham số tự nhiên tại tầng đầu ra vẫn luôn bằng dự đoán trừ quan sát :cite:`Bishop.2006`.

<!--en:33ee911f-->
## Nguồn gốc của hàm softmax

<!--en:5b50a897-->
Xuyên suốt phần chính của cuốn sách, các bộ phân loại chuyển đổi vector gồm $K$ logit $\mathbf z$ thành xác suất của các lớp thông qua hàm *softmax*,

<!--en:5393518e-->
Ta vừa thấy ánh xạ này xuất hiện từ hàng phân phối hạng mục trong các bảng họ phân phối mũ. Nó sở hữu những tính chất mong muốn rất hiển nhiên: mỗi xác suất tăng theo logit tương ứng của nó, mọi xác suất đều dương và có tổng bằng một. Thế nhưng có rất nhiều ánh xạ khác cũng thỏa mãn các tính chất ấy; chẳng hạn chuẩn hóa $\log(1+e^{z_k})$ thay vì $e^{z_k}$ cũng tạo ra các xác suất dương bảo toàn thứ hạng của các logit. Điểm làm nên sự khác biệt của softmax nằm ở chỗ hiệu hai logit chính là tỷ số cược logarit: $z_i-z_j=\log(p_i/p_j)$. Đáng ngạc nhiên là ba lập luận độc lập từ ba lĩnh vực khác nhau đều cùng hội tụ về đúng công thức này: mô hình lựa chọn có nhiễu của con người, phân phối Boltzmann trong vật lý thống kê và họ phân phối mũ. Lập luận thứ ba ngắn gọn nhất và cũng là lập luận duy nhất mà phần còn lại của mục này sử dụng.

<!--en:a1f7832c-->
### Lựa chọn có nhiễu và nhiễu Gumbel

<!--en:a7bad269-->
Lập luận thứ nhất mô hình hóa cơ chế sinh ra các nhãn rời rạc ngay từ gốc. Hãy hình dung một người ra quyết định, chẳng hạn người mua hàng chọn sản phẩm hoặc người gán nhãn phân loại một bức ảnh, gán cho mỗi phương án $k$ một điểm số nền $z_k$ nhưng đôi lúc mắc sai sót. Một cách tự nhiên để mô hình hóa sự lựa chọn có nhiễu là cộng nhiễu ngẫu nhiên độc lập $\epsilon_k$ vào từng điểm số rồi chọn phương án có điểm số sau nhiễu cao nhất:

<!--en:2e74d1c1-->
Dưới mô hình này, xác suất của lớp $k$ là cơ hội để phương án $k$ chiến thắng cuộc đua có nhiễu, nên công thức của nó được quyết định bởi phân phối của nhiễu. Nhiễu Gauss là lựa chọn đầu tiên mà hầu hết mọi người thử dùng. Với hai phương án và $\epsilon_k\sim\mathcal N(0,s^2)$, phương án 1 thắng bất cứ khi nào $\epsilon_2-\epsilon_1<z_1-z_2$. Vì hiệu $\epsilon_2-\epsilon_1$ cũng tuân theo phân phối Gauss với phương sai $2s^2$, xác suất thắng bằng

<!--en:adcf4f10-->
trong đó $\Phi$ ký hiệu hàm phân phối tích lũy chuẩn tắc (và $\phi$ là hàm mật độ của nó). Đây là mô hình *probit*: xác suất lựa chọn chỉ phụ thuộc vào khoảng cách điểm số đo theo đơn vị thang nhiễu.

<!--en:27834be4-->
Đáng tiếc là mô hình probit đánh mất biểu thức dạng đóng ngay khi có nhiều hơn hai phương án. Xác suất để phương án $k$ vượt qua tất cả $K-1$ đối thủ trở thành tích phân của tích $K-1$ hàm phân phối tích lũy Gauss, không có công thức sơ cấp và buộc phải tính tích phân số cùng với gradient của nó cho từng mẫu huấn luyện ở mỗi bước cập nhật.

<!--en:55934ac7-->
Chuyển từ nhiễu Gauss sang nhiễu Gumbel loại bỏ hoàn toàn tích phân đó. Phân phối *Gumbel* chuẩn có hàm phân phối tích lũy $G(x)=\exp(-e^{-x})$. Nó xuất hiện tự nhiên trong lý thuyết giá trị cực trị với vai trò phân phối giới hạn của giá trị lớn nhất (sau khi dịch tâm và co giãn phù hợp) của nhiều mẫu độc lập rút từ một phân phối có đuôi suy giảm mũ như phân phối Gauss hay phân phối mũ :cite:`Gumbel.1954`, và :citet:`McFadden.1974` đã đưa nó vào để mô hình hóa hành vi lựa chọn kinh tế.

<!--en:cabb008d-->
**Mệnh đề (nhiễu Gumbel sinh ra softmax).** *Nếu $\epsilon_1,\dots,\epsilon_K$ là các biến ngẫu nhiên Gumbel chuẩn độc lập, thì argmax có nhiễu tuân theo phân phối softmax,*

<!--en:a2153339-->
**Chứng minh.** Đặt $S=\sum_j e^{z_j}$. Mỗi điểm số bị nhiễu $z_j+\epsilon_j$ có hàm phân phối tích lũy $G(t-z_j)=\exp(-e^{z_j}e^{-t})$. Khi lấy điều kiện trên biến cố phương án $k$ đạt mức điểm $t=z_k+\epsilon_k$, tính độc lập suy ra tất cả $K-1$ phương án còn lại đều nằm dưới $t$ với xác suất $\prod_{j\ne k}\exp(-e^{z_j}e^{-t})=\exp\bigl(-(S-e^{z_k})e^{-t}\bigr)$. Nhân với hàm mật độ $e^{z_k}e^{-t}\exp(-e^{z_k}e^{-t})$ của $t=z_k+\epsilon_k$, lấy tích phân theo $t$ rồi đổi biến $v=e^{-t}$ cho ta

<!--en:b1ca4a39-->
Phép tính thành công là nhờ tích các hàm phân phối tích lũy Gumbel vẫn là một hàm phân phối tích lũy Gumbel. Xét trên toàn bộ $K$ phương án, điểm số lớn nhất thỏa mãn $P\bigl(\max_j(z_j+\epsilon_j)\le t\bigr)=\exp(-Se^{-t})=G(t-\log S)$, nghĩa là điểm số thắng cuộc đơn giản là một biến Gumbel chuẩn được tịnh tiến thêm lượng log-sum-exp $\log\sum_j e^{z_j}$. Nhìn theo cách này, log-sum-exp đóng vai trò hàm cực đại trơn của các logit, còn gradient của nó là hàm softmax cho biết xác suất để từng phương án giành vị trí cực đại đó. Bài tập :exref:`ex_mdl-distributions-exponential-races` cung cấp cách chứng minh thứ hai cho cùng đồng nhất thức này thông qua cuộc đua giữa các thời gian chờ theo phân phối mũ.

<!--en:892b68b7-->
Đọc theo chiều ngược lại, mệnh đề trên kiêm luôn vai trò một thuật toán lấy mẫu: để rút một hạng mục từ $\mathrm{softmax}(\mathbf z)$, chỉ cần cộng nhiễu Gumbel chuẩn độc lập vào từng logit rồi lấy argmax. Đây là *thủ thuật Gumbel-max* (Gumbel-max trick) được sử dụng rất rộng rãi.

<!--en:9a99b6f2-->
Trong phần còn lại của :numref:`subsec_mdl-softmax-origins`, ta theo quy ước của phần chính cuốn sách và dùng $T$ để ký hiệu nhiệt độ thay vì thống kê đủ. Vì $\operatorname{argmax}_k(z_k+T\epsilon_k)=\operatorname{argmax}_k(z_k/T+\epsilon_k)$ với mọi $T>0$, việc nhân nhiễu Gumbel với hệ số $T$ tương đương lấy mẫu từ $\mathrm{softmax}(\mathbf z/T)$: quyết định càng nhiều nhiễu ứng với nhiệt độ càng cao. Hãy kiểm nghiệm trực tiếp thủ thuật Gumbel-max bằng cách rút $10^5$ lựa chọn trên bốn logit tại $T=1$ và $T=2$, rồi so sánh tỷ lệ thắng thực nghiệm với xác suất softmax chính xác.

<!--en:25c0fed9-->
Các tần suất thực nghiệm khớp với $\mathrm{softmax}(\mathbf z/T)$ trong sai số vài phần nghìn, ngay tại ngưỡng nhiễu Monte Carlo của $10^5$ lần rút. Việc nhân đôi thang nhiễu làm phẳng tỷ lệ thắng theo đúng cách mà việc chia đôi các logit tạo ra.

<!--en:2962e934-->
Khi có hai phương án, hiệu của hai biến ngẫu nhiên Gumbel chuẩn độc lập tuân theo phân phối logistic có hàm phân phối tích lũy $\operatorname{sigmoid}(x)=1/(1+e^{-x})$, nên mô hình *logit* này cho $P(y=1)=\operatorname{sigmoid}(z_1-z_2)$. Vì hàm sigmoid bám rất sát hàm phân phối tích lũy Gauss đã đổi thang ($|\operatorname{sigmoid}(1.7x)-\Phi(x)|<0.01$ với mọi $x$), hai mô hình probit và logit sau khi khớp cho ra xác suất gần như trùng nhau trên các mẫu thông thường. Điểm chúng tách biệt nằm ở phần đuôi: trên một điểm ngoại lai bị gán sai nhãn với độ tự tin cao, mất mát logit chỉ tăng tuyến tính theo chênh lệch điểm số, trong khi mất mát probit tăng bậc hai, khiến các điểm ngoại lai kéo lệch mô hình probit mạnh hơn nhiều (bài tập :exref:`ex_mdl-distributions-probit-logit`).

<!--en:73c2844b-->
### Nhiệt độ và phân phối Boltzmann

<!--en:59ec1010-->
Lập luận thứ hai đến từ vật lý thống kê, nơi đúng quy luật hàm mũ ấy chi phối các trạng thái năng lượng. Một hệ vật lý ở trạng thái cân bằng nhiệt tại nhiệt độ $T$, chẳng hạn một phân tử khí, chiếm giữ trạng thái $k$ có năng lượng $E_k$ với xác suất

<!--en:5852bb1f-->
trong đó $k_{\mathrm B}$ là hằng số Boltzmann. Các trạng thái có năng lượng thấp hơn có xác suất cao hơn, và nhiệt độ $T$ điều khiển mức độ tập trung sắc nét của xác suất vào các trạng thái đó. Boltzmann đã khám phá ra phân phối này cho các phân tử khí, và :citet:`Gibbs.1902` đã xây dựng cơ học thống kê dựa trên nó. Nếu ta đo nhiệt độ theo đơn vị năng lượng (đặt $k_{\mathrm B}=1$) và đồng nhất năng lượng với đối của logit ($E_k=-z_k$), định luật Boltzmann trở thành $\mathrm{softmax}(\mathbf z/T)$. Trong ngôn ngữ này, logit là năng lượng âm, còn lớp có khả năng cao nhất đơn giản là trạng thái có năng lượng thấp nhất.

<!--en:e52f6dd0-->
Mệnh đề entropy cực đại của ta suy ra cùng công thức đó mà hoàn toàn không cần viện dẫn vật lý. Nhà vật lý cố định năng lượng trung bình và không giả định thêm điều gì khác; trong bài toán phân loại, ràng buộc tương ứng là cố định kỳ vọng logit $\sum_k p_k z_k$. Hãy coi $K$ lớp là các kết quả với $h\equiv1$ và xem logit $z_k$ là thống kê. Trong mọi phân phối trên $K$ lớp đạt mức kỳ vọng logit cho trước (nằm ngặt giữa phần tử nhỏ nhất và lớn nhất của $\mathbf z$), phân phối đạt entropy cực đại có dạng $p_k\propto e^{\eta z_k}$. Bất cứ khi nào mức trung bình mục tiêu lớn hơn trung bình cộng không trọng số của các logit thì $\eta>0$, và đặt $T=1/\eta$ sẽ thu lại $\mathrm{softmax}(\mathbf z/T)$. Khi $T$ hạ nhiệt từ $\infty$ xuống $0$, kỳ vọng logit tăng trơn tru từ trung bình cộng của các logit lên tới giá trị lớn nhất của chúng. Với các logit $\mathbf z=(2,1,0.1,-1)$ trong mô phỏng của ta, hàm softmax tiêu chuẩn ($T=1$) đạt kỳ vọng logit bằng $1.49$, nằm giữa trung bình không trọng số $0.525$ và cực đại $2$.

<!--en:2eb0108f-->
### Phân phối hạng mục như một họ phân phối mũ

<!--en:8b88ca6f-->
Lập luận thứ ba chính là điều ta đã phát hiện ở đầu mục này. Khi mã hóa nhãn lớp bằng vector one-hot $\mathbf y$, phân phối hạng mục có dạng $P(\mathbf y)=\exp\bigl(\mathbf z^\top\mathbf y-A(\mathbf z)\bigr)$ với hàm log phân hoạch $A(\mathbf z)=\log\sum_k e^{z_k}$ – một họ phân phối mũ có tham số tự nhiên chính là các logit. Theo tính chất mômen, kỳ vọng của nó là $\nabla A(\mathbf z)=\mathrm{softmax}(\mathbf z)=\mathbb{E}[\mathbf y]$. Hàm âm log hợp lý của nó tự động lồi theo $\mathbf z$, và theo :eqref:`eq_mdl-glm-gradient`, gradient của nó đơn giản bằng $\mathrm{softmax}(\mathbf z)-\mathbf y$.

<!--en:85ae35e7-->
Cả ba lập luận đều dẫn tới cùng một hàm số, nhưng mỗi lập luận lại soi sáng một khía cạnh riêng: bài toán lựa chọn có nhiễu trao cho ta bộ lấy mẫu chính xác, phân phối Boltzmann lý giải phép co giãn theo nhiệt độ, còn họ phân phối mũ mang lại hàm mất mát lồi cùng công thức gradient hết sức gọn nhẹ.

<!--en:878705db-->
## Tiên nghiệm liên hợp

<!--en:7099f5dc-->
Ước lượng hợp lý cực đại nén 9 lần ngửa trong 13 lần tung thành một con số duy nhất là $9/13$. Riêng một ước lượng điểm không thể cho biết ta nên tin tưởng vào nó đến mức nào: 9 lần ngửa trong 13 lần tung và 900 lần ngửa trong 1300 lần tung cho ra đúng cùng một tỷ số. Biểu diễn hiểu biết của ta dưới dạng một phân phối xác suất trên xác suất mặt ngửa của đồng xu sẽ nắm bắt trực tiếp độ bất định đó, và lý tưởng nhất là phân phối ấy có thể hấp thụ từng lần tung mới qua một bước cập nhật đơn giản thay vì phải tính lại từ đầu.

<!--en:2451d40c-->
Từ đây trở đi, ta coi bản thân xác suất mặt ngửa là một đại lượng ngẫu nhiên chưa biết và ký hiệu nó bằng $\theta$, khớp với ký hiệu của các mục tiếp theo. Một phân phối trên $\theta$ trước khi quan sát dữ liệu được gọi là phân phối *tiên nghiệm* (prior). Quy tắc Bayes nhân tiên nghiệm với hàm hợp lý rồi chuẩn hóa kết quả, $p(\theta\mid x)\propto p(\theta)\,P(x\mid\theta)$, tạo ra phân phối *hậu nghiệm* (posterior). Một tiên nghiệm được gọi là *liên hợp* (conjugate) với hàm hợp lý khi hậu nghiệm thuộc về đúng cùng một họ phân phối với tiên nghiệm, sao cho việc quan sát dữ liệu chỉ đơn thuần cập nhật các tham số của nó.

<!--en:f8b6497e-->
### Tiên nghiệm Beta cho đồng xu

<!--en:9fe2b8c2-->
Tiên nghiệm cho xác suất mặt ngửa của đồng xu phải là một hàm mật độ có giá trên $[0,1]$. Xem như hàm theo $\theta$, hàm hợp lý của $x$ lần ngửa trong $n$ lần tung là $\theta^x(1-\theta)^{n-x}$, nên một tiên nghiệm có cùng dạng đại số sẽ kết hợp với nó đơn giản bằng cách cộng các số mũ. Hằng số chuẩn hóa của nó sử dụng hàm Gamma $\Gamma(z)=\int_0^\infty t^{z-1}e^{-t}\,dt$ từ :numref:`sec_mdl-distributions`, vốn tổng quát hóa giai thừa qua $\Gamma(z+1)=z\,\Gamma(z)$ và $\Gamma(n+1)=n!$. Phân phối *Beta* với hai tham số $a,b>0$ có hàm mật độ

<!--en:633edf0f-->
trong đó hằng số chuẩn hóa $B(a,b)=\int_0^1\theta^{a-1}(1-\theta)^{b-1}d\theta$ bằng $\Gamma(a)\Gamma(b)/\Gamma(a+b)$. Kỳ vọng suy ra rất nhẹ nhàng từ hằng số chuẩn hóa này, bởi việc nhân hàm mật độ với $\theta$ chỉ đơn giản làm tăng $a$ thêm một đơn vị:

<!--en:0c227b31-->
ở đây ta đã dùng $\Gamma(a+1)=a\,\Gamma(a)$ và $\Gamma(a+b+1)=(a+b)\Gamma(a+b)$ để giản ước các thừa số Gamma. Áp dụng cùng thủ thuật đó hai lần cho ta phương sai; viết $m=a/(a+b)$ cho kỳ vọng,

<!--en:73a35dad-->
Giá trị $a+b$ càng lớn thì hàm mật độ càng tập trung chặt quanh kỳ vọng, trong khi $a=b=1$ cho hàm mật độ đều phẳng trên $[0,1]$.

<!--en:828727da-->
Bây giờ giả sử ta quan sát được $x$ lần ngửa trong $n$ lần tung. Nhân tiên nghiệm với hàm hợp lý sẽ cộng trực tiếp các số mũ lại,

<!--en:9d60fd08-->
sau khi chuẩn hóa lại vẫn là một hàm mật độ Beta với các tham số được dịch chuyển theo số đếm quan sát được:

<!--en:800066a4-->
Quy tắc cập nhật này mang cách diễn giải *số đếm giả* (pseudo-count) rất sáng rõ: $a$ và $b$ đóng vai trò số lần ngửa và sấp tiên nghiệm, còn việc quan sát $x$ lần ngửa cùng $n-x$ lần sấp chỉ đơn thuần cộng dồn chúng vào bảng kiểm đếm. Kỳ vọng hậu nghiệm,

<!--en:c43bdeb0-->
là tỷ lệ mặt ngửa sau khi gộp chung các số đếm giả đó. Giá trị này nằm giữa kỳ vọng tiên nghiệm $a/(a+b)$ và ước lượng hợp lý cực đại $x/n$, hội tụ về $x/n$ khi $n$ tiến ra lớn.

<!--en:6718f61f-->
Hãy cẩn trọng trước một điểm tinh tế: tiên nghiệm tương đương bao nhiêu lần tung phụ thuộc vào đại lượng tóm tắt mà bạn tính. Khi cả hai tham số hậu nghiệm đều lớn hơn $1$, yếu vị hậu nghiệm (posterior mode) bằng $(a+x-1)/(a+b+n-2)$, nên tiên nghiệm đóng góp $a-1$ mặt ngửa và $b-1$ mặt sấp vào yếu vị. Để giữ quy ước rõ ràng dứt khoát: *$a$ và $b$ là các số đếm giả của kỳ vọng hậu nghiệm, trong khi $a-1$ và $b-1$ là các số đếm giả của yếu vị hậu nghiệm*. Dưới tiên nghiệm đều $\mathrm{Beta}(1,1)$, kỳ vọng bao gồm một mặt ngửa giả định và một mặt sấp giả định, còn yếu vị thì không có lần giả định nào.

<!--en:0e08e91e-->
Quay lại đồng xu của chương này dưới tiên nghiệm đều, 9 lần ngửa trong 13 lần tung cập nhật $\mathrm{Beta}(1,1)$ thành $\mathrm{Beta}(10,5)$. Kỳ vọng hậu nghiệm của nó bằng $10/15=2/3$, một công thức kinh điển gọi là *quy tắc nối tiếp Laplace* (Laplace's rule of succession), $(x+1)/(n+2)$ :cite:`Laplace.1814`. Yếu vị $9/13$ trùng với ước lượng hợp lý cực đại, còn độ lệch chuẩn bằng $\sqrt{(2/3)(1/3)/16}\approx0.118$.

<!--en:4eab466e-->
Nếu thay vào đó ta quan sát 90 lần ngửa trong 130 lần tung, hậu nghiệm co hẹp lại thành $\mathrm{Beta}(91,41)$, với kỳ vọng $0.689$ và độ lệch chuẩn $0.040$. Thu thập lượng phép tung gấp mười lần làm độ lệch chuẩn thu nhỏ đi hệ số $2.9\approx\sqrt{133/16}$: độ bất định hậu nghiệm thu hẹp theo tốc độ $1/\sqrt n$, đúng bằng quy luật tỷ lệ mà ta sẽ gặp lại ở sai số chuẩn trong :numref:`sec_mdl-statistics`.

<!--en:d17a6c8c-->
Ta nên gán xác suất bao nhiêu cho việc lần tung tiếp theo ra mặt ngửa? Khi biết $\theta$, xác suất đó bằng $\theta$; lấy trung bình theo niềm tin hậu nghiệm cho ta $P(\text{heads}\mid x)=\int_0^1\theta\,p(\theta\mid x)\,d\theta=\mathbb{E}[\theta\mid x]$. Với đồng xu của ta, xác suất dự đoán đó bằng $2/3$: quy tắc Laplace cho trực tiếp xác suất xuất hiện mặt ngửa tiếp theo.

<!--en:9b62746d-->
Tính liên hợp đã giúp ta thoát khỏi việc tính tích phân chuẩn hóa trong quy tắc Bayes. Điều gì xảy ra nếu tiên nghiệm không liên hợp? Trong không gian một chiều, ta chỉ cần tính tích giữa tiên nghiệm và hàm hợp lý trên một lưới mịn các giá trị $\theta$ rồi chuẩn hóa tổng. Hãy xét một tiên nghiệm Gauss đặt trên tham số tự nhiên, $\eta\sim\mathcal N(0,1)$, cùng loại tiên nghiệm mà :numref:`sec_mdl-bayesian-computation` đặt lên trọng số hồi quy logistic. Tiên nghiệm này thể hiện niềm tin rằng đồng xu nhiều khả năng gần cân bằng, và nó không liên hợp với hàm hợp lý Bernoulli: qua phép đổi biến, mật độ của nó theo $\theta$ bằng $\phi(\eta)/\bigl(\theta(1-\theta)\bigr)$ với $\phi$ là mật độ chuẩn tắc, vốn không phải mật độ Beta. Hãy tính hậu nghiệm dưới cả hai tiên nghiệm trên cùng một lưới và so sánh các đại lượng đặc trưng của chúng.

<!--en:4c3d0be0-->
Dưới tiên nghiệm đều, phép tính trên lưới khôi phục chính xác các mômen của $\mathrm{Beta}(10,5)$: kỳ vọng $0.667$, độ lệch chuẩn $0.118$ và yếu vị $9/13\approx0.692$. Việc đặt tiên nghiệm Gauss lên log-odds kéo hậu nghiệm xích lại gần đồng xu cân bằng hơn, hạ kỳ vọng xuống $0.644$, yếu vị xuống $0.665$ và giảm nhẹ độ lệch chuẩn xuống $0.111$. Lưới điểm xử lý tiên nghiệm không liên hợp dễ dàng chẳng kém gì tiên nghiệm liên hợp, nhưng chỉ nhờ $\theta$ là số vô hướng; :numref:`sec_mdl-bayesian-computation` phát triển các phương pháp mở rộng được lên những vector tham số nhiều chiều. :numref:`fig_mdl-prob-beta-posterior` trực quan hóa quá trình hậu nghiệm Beta nhọn dần khi số lần tung tích lũy.

<!--en:cddbce70-->
![Cập nhật Bayes cho xác suất mặt ngửa $\theta$ của đồng xu. Trái: tiên nghiệm phẳng $\mathrm{Beta}(1,1)$. Giữa: hậu nghiệm $\mathrm{Beta}(10,5)$ sau 9 lần ngửa trong 13 lần tung một đồng xu có giá trị thực $\theta^\ast=0.7$ (nét đứt), với kỳ vọng $2/3$ và độ lệch chuẩn $0.12$. Phải: hậu nghiệm $\mathrm{Beta}(91,41)$ sau 130 lần tung, với độ lệch chuẩn $0.04$. Mỗi lần cập nhật cộng số mặt ngửa và mặt sấp quan sát được vào các số đếm giả, và bề rộng hậu nghiệm co lại theo cỡ $1/\sqrt{n}$.](../img/mdl-prob-beta-posterior.svg)

<!--en:3809838a-->
### Tính liên hợp cho mọi họ phân phối mũ

<!--en:82c4ff89-->
Thoạt nhìn, quy tắc cập nhật Beta giống như một sự trùng hợp đại số may mắn. Thực chất, đó là tính chất phổ quát của các họ phân phối mũ: mọi họ phân phối mũ đều có tiên nghiệm liên hợp, và việc cập nhật nó luôn quy về phép cộng các thống kê đủ.

<!--en:5e3c2112-->
**Mệnh đề (tiên nghiệm liên hợp).** *Xét hàm hợp lý :eqref:`eq_mdl-exp_family` và phân phối tiên nghiệm trên các tham số tự nhiên của nó*

<!--en:1dd6cab9-->
*trong đó $\boldsymbol\nu\in\mathbb R^d$ và $\kappa\in\mathbb R$ được chọn sao cho hàm mật độ chuẩn hóa được. Sau $n$ quan sát độc lập $\mathbf x_1,\dots,\mathbf x_n$, phân phối hậu nghiệm giữ nguyên đúng dạng cấu trúc đó, với $\boldsymbol\nu$ được cập nhật thành $\boldsymbol\nu+\sum_i T(\mathbf x_i)$ và $\kappa$ được cập nhật thành $\kappa+n$.*

<!--en:8873285a-->
**Chứng minh.** Lược bỏ các thừa số không phụ thuộc vào $\boldsymbol\eta$, hàm hợp lý đóng góp $\exp\bigl(\boldsymbol\eta^\top\sum_i T(\mathbf x_i)-nA(\boldsymbol\eta)\bigr)$. Nhân nó với tiên nghiệm sẽ gộp các số mũ lại chỉ trong một dòng:

<!--en:0c68e38d-->
Chuẩn hóa tích này cho ta hậu nghiệm, do đó thuộc về cùng một họ phân phối với các tham số đã cập nhật $\boldsymbol\nu+\sum_i T(\mathbf x_i)$ và $\kappa+n$. $\blacksquare$

<!--en:7092ed76-->
Các tham số $\boldsymbol\nu$ và $\kappa$ của tiên nghiệm, được gọi là *siêu tham số* (hyperparameters), vận hành giống như *dữ liệu giả* (pseudo-data): $\boldsymbol\nu$ đóng vai trò tổng thống kê đủ tiên nghiệm còn $\kappa$ là cỡ mẫu tiên nghiệm :cite:`Bishop.2006`. Đối với đồng xu Bernoulli, tiên nghiệm này được viết theo logit $\eta=\log\frac{\theta}{1-\theta}$; đổi biến từ $\eta$ sang $\theta$ biến nó thành $\mathrm{Beta}(\nu,\kappa-\nu)$, và phép cập nhật tổng quát $\nu\to\nu+x$, $\kappa\to\kappa+n$ tái tạo đúng cập nhật Beta $a\to a+x$, $b\to b+n-x$. Bài tập :exref:`ex_mdl-distributions-conjugate-recipe` giải chi tiết phép đổi biến này cùng định thức Jacobi của nó.

<!--en:043d51e3-->
### Cặp Gamma–Poisson và Dirichlet–đa thức

<!--en:7b679fb7-->
Hai cặp liên hợp thông dụng khác cũng đi theo đúng khuôn mẫu trên, một cặp cho tốc độ sự kiện và một cặp cho xác suất hạng mục trên từ vựng hoặc lớp phân loại. Xem như hàm theo tốc độ $\lambda$, hàm hợp lý của $n$ số đếm Poisson $x_1,\dots,x_n$ tỷ lệ với $\lambda^{\sum_i x_i}e^{-n\lambda}$. Tiên nghiệm liên hợp tương ứng là phân phối *Gamma* có tham số hình dạng $a>0$ và tốc độ $b>0$, với hàm mật độ $\mathrm{Gamma}(\lambda\mid a,b)=\frac{b^a}{\Gamma(a)}\lambda^{a-1}e^{-b\lambda}$ cho $\lambda>0$ (có kỳ vọng $a/b$). Nhân tiên nghiệm với hàm hợp lý thu được hậu nghiệm $\mathrm{Gamma}\bigl(a+\sum_i x_i,\ b+n\bigr)$, nghĩa là tiên nghiệm mã hóa $a$ sự kiện giả định trải trên $b$ khoảng thời gian giả định. Bài tập :exref:`ex_mdl-distributions-conjugate-recipe` suy dẫn cặp liên hợp này trực tiếp từ mệnh đề tổng quát.

<!--en:ef9a8d64-->
Để tổng quát hóa tiên nghiệm Beta từ hai kết quả lên $K$ hạng mục, ta dùng phân phối *Dirichlet*, một hàm mật độ trên các vector xác suất $\mathbf p$ thỏa mãn $p_k\ge0$ và $\sum_k p_k=1$. Với các tham số tập trung $a_k>0$, hàm mật độ của nó là

<!--en:fa121c8f-->
có kỳ vọng $\mathbb{E}[p_k]=a_k/\sum_j a_j$ và rút gọn về phân phối Beta khi $K=2$. Quan sát các số đếm theo hạng mục $x_1,\dots,x_K$ tạo ra hàm hợp lý tỷ lệ với $\prod_k p_k^{x_k}$, nên hậu nghiệm là $\mathrm{Dir}(\mathbf a+\mathbf x)$: số đếm quan sát được của mỗi hạng mục được cộng thẳng vào số đếm giả của nó.

<!--en:6281e28b-->
Để thấy ý nghĩa thực tiễn của điều này, giả sử một từ vựng gồm ba từ sinh ra vector số đếm $(3,0,1)$. Ước lượng hợp lý cực đại $(0.75,0,0.25)$ gán xác suất bằng không cho từ thứ hai chưa từng gặp, khiến mọi văn bản tương lai chứa từ đó bị xem là bất khả thi. Đặt tiên nghiệm đều $\mathrm{Dir}(1,1,1)$ lên $\mathbf p$ cho hậu nghiệm $\mathrm{Dir}(4,1,2)$ có kỳ vọng $(4/7,1/7,2/7)\approx(0.571,0.143,0.286)$. Thao tác cộng thêm một vào mọi số đếm trước khi chuẩn hóa, thường gọi là *làm trơn cộng một* (add-one smoothing), chẳng qua chính là kỳ vọng hậu nghiệm dưới tiên nghiệm Dirichlet này; bộ phân loại Bayes ngây thơ trong :numref:`sec_mdl-naive_bayes` sử dụng trường hợp hai lớp của nó.

<!--en:a3d30cc9-->
Hậu nghiệm dạng đóng là ngoại lệ chứ không phải thông lệ: bên ngoài các cặp liên hợp, suy luận Bayes đòi hỏi tính xấp xỉ số (:numref:`sec_mdl-bayesian-computation`). Tuy nhiên, trước khi bước sang chủ đề đó, ta cần trả lời một câu hỏi cơ bản hơn về các ước lượng điểm. Từ 13 lần tung ta thu được con số đơn lẻ $9/13$ không kèm thanh sai số: $9/13$ có thể lệch khỏi giá trị thực bao xa, và một đồng xu ra 11 lần ngửa trong 13 lần tung có thực sự khác một đồng xu ra 9 lần ngửa hay không? :numref:`sec_mdl-statistics` sẽ giải quyết những câu hỏi này.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:9552448f-->
Hầu hết mọi phân phối trong danh mục của ta đều có chung dạng họ phân phối mũ $h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$, trong đó dữ liệu và tham số chỉ tương tác thông qua tích vô hướng $\boldsymbol\eta^\top T(\mathbf x)$, và việc cực đại hóa entropy dưới các giá trị trung bình thống kê cố định cũng dẫn thẳng tới dạng này. Lấy đạo hàm của hàm log phân hoạch $A$ sẽ sinh ra các mômen: $\nabla A$ là kỳ vọng của $T$ còn $\nabla^2 A$ là ma trận hiệp phương sai của nó, qua đó lập tức chứng minh $A$ là hàm lồi. Hệ quả là ước lượng hợp lý cực đại trở thành bài toán tối ưu lồi khớp kỳ vọng thống kê đủ theo mô hình với trung bình mẫu của chúng, và luôn có nghiệm hữu hạn chừng nào trung bình mẫu đó nằm trong miền đạt được. Ghép một họ phân phối mũ với hàm liên kết chính tắc tạo nên mô hình tuyến tính tổng quát có gradient luôn bằng đầu vào nhân với hiệu giữa dự đoán và quan sát, thống nhất hồi quy tuyến tính, logistic, softmax và Poisson đồng thời giải thích vì sao các liên kết không chính tắc như probit lại hành xử khác biệt. Hàm softmax xuất hiện tự nhiên như ánh xạ kỳ vọng của họ hạng mục (cũng như từ nhiễu Gumbel và phân phối Boltzmann). Cuối cùng, mọi họ phân phối mũ đều có tiên nghiệm liên hợp được cập nhật đơn giản bằng cách cộng dồn các thống kê đủ; đối với đồng xu, $\mathrm{Beta}(a,b)$ đóng góp $a$ và $b$ số đếm giả vào kỳ vọng hậu nghiệm cùng $a-1$ và $b-1$ vào yếu vị hậu nghiệm.

<!--en:2294243a-->
## Bài tập

<!--en:a1640575-->
1. **Cuộc đua giữa các biến mũ.** Cho $X_1,\dots,X_m$ độc lập với $X_i\sim\mathrm{Exp}(\lambda_i)$, chẳng hạn là thời gian chờ tới sự kiện tiếp theo trong $m$ dòng sự kiện độc lập.
    1. Hãy chứng minh rằng $\min_i X_i\sim\mathrm{Exp}\bigl(\sum_i\lambda_i\bigr)$.
    1. Hãy chứng minh dòng thứ $j$ kích hoạt đầu tiên với xác suất $P\bigl(X_j=\min_i X_i\bigr)=\lambda_j/\sum_i\lambda_i$.
    1. Cho $V_1,\dots,V_K$ là các biến $\mathrm{Exp}(1)$ độc lập và $\mathbf z\in\mathbb R^K$ là vector gồm các logit. Hãy dùng ý (b) để chứng minh $\operatorname{argmax}_k\,(z_k-\log V_k)$ tuân theo phân phối xác suất softmax :eqref:`eq_mdl-exp_family_softmax`. Vì $-\log V_k$ có phân phối Gumbel chuẩn, đây là cách chứng minh thứ hai rằng nhiễu Gumbel sinh ra hàm softmax.
   :exlabel:`ex_mdl-distributions-exponential-races`

<!--en:7dcf7bc5-->
1. **Entropy cực đại trên các số nguyên không âm.** Xét các phân phối $(p_0,p_1,p_2,\dots)$ trên $\{0,1,2,\dots\}$ có kỳ vọng cố định $m>0$.
    1. Hãy cực đại hóa entropy Shannon $H[p]=-\sum_k p_k\log p_k$ dưới ràng buộc $\sum_k p_k=1$ và $\sum_k k\,p_k=m$ bằng phương pháp nhân tử Lagrange (:numref:`subsec_mdl-lagrange-multipliers`). Hãy chứng minh điểm dừng là phân phối hình học $p_k=(1-r)\,r^k$ và biểu diễn $r$ theo $m$.
    1. Hãy lặp lại phép suy dẫn trên cho entropy tương đối theo $h(k)=1/k!$, $H_h[p]=-\sum_k p_k\log\bigl(p_k/h(k)\bigr)$, và chứng minh điểm dừng là $\mathrm{Poisson}(m)$.
    1. Tại $m=4$, hãy tính số giá trị entropy Shannon của cả hai phân phối. Phân phối nào có entropy lớn hơn, và vì sao bắt buộc phải như vậy? Hãy so sánh $P(X\ge15)$ dưới hai phân phối. Việc lựa chọn độ đo cơ sở đã mã hóa giả định gì về các số đếm lớn?
    1. Điểm dừng của hàm Lagrange không nhất thiết là cực đại. Hãy dùng mệnh đề entropy cực đại để chứng minh hai phân phối ở ý (a) và (b) thực sự là nghiệm cực đại toàn cục, bằng cách chỉ ra mỗi phân phối là thành viên của một họ phân phối mũ có kỳ vọng bằng $m$.
   :exlabel:`ex_mdl-distributions-max-entropy-integers`

<!--en:e793a596-->
1. **Tìm mômen từ hàm log phân hoạch.** Tính chất mômen :eqref:`eq_mdl-exp_family_moment` và dạng bậc hai $\nabla^2A=\textrm{Cov}(T)$ biến việc tính các mômen thành phép lấy đạo hàm.
    1. Đối với phân phối Poisson, $A(\eta)=e^\eta$. Hãy suy ra kỳ vọng và phương sai từ $A$. Tính chất nào của hàm $A$ khiến hai đại lượng này bằng nhau?
    1. Đối với phân phối Gauss, các tham số tự nhiên là $\eta_1=\mu/\sigma^2$ và $\eta_2=-1/(2\sigma^2)$. Hãy chứng minh $A=-\eta_1^2/(4\eta_2)-\frac12\log(-2\eta_2)$, rồi lấy đạo hàm của hàm này để khôi phục $\mathbb{E}[x]$, $\mathbb{E}[x^2]$, $\textrm{Var}(x)$ và $\textrm{Cov}(x,x^2)$.
    1. Phân phối Laplace với vị trí $\mu$ cố định và tham số thang $b$ có thống kê đủ $T(x)=|x-\mu|$. Hãy viết phân phối này dưới dạng :eqref:`eq_mdl-exp_family`, và dùng $A$ để tính $\mathbb{E}\,|x-\mu|$ cùng $\textrm{Var}|x-\mu|$. Hãy kiểm tra kết quả bằng cách đối chiếu với phương sai $2b^2$ của phân phối Laplace.
    1. Với $n$ quan sát Gauss, hãy viết hai phương trình khớp mômen $\nabla A(\hat{\boldsymbol\eta})=\bar T$ và giải tìm $\hat\mu$ cùng $\hat\sigma^2$. Điều gì xảy ra khi $n=1$? Hãy liên hệ câu trả lời của bạn với điều kiện $\bar T$ phải là một kỳ vọng đạt tới được.
   :exlabel:`ex_mdl-distributions-log-partition-moments`

<!--en:b67b2ede-->
1. [code] **Probit và logit.** Với bài toán hai lớp có chênh lệch điểm số $m=z_1-z_2$, mô hình logit cho $P(y=1)=\operatorname{sigmoid}(m)$ còn mô hình probit với thang nhiễu $s$ cho $P(y=1)=\Phi\bigl(m/(\sqrt2\,s)\bigr)$.
    1. Hãy chứng minh hiệu của hai biến Gumbel chuẩn độc lập có hàm phân phối tích lũy $\operatorname{sigmoid}(x)$. Phân phối Gumbel chuẩn có phương sai $\pi^2/6$. Hãy tìm hệ số co giãn $c$ để phân phối có hàm phân phối tích lũy $\operatorname{sigmoid}(cx)$ đạt phương sai bằng 1 giống như phân phối chuẩn tắc.
    1. Hãy tìm bằng phương pháp số hệ số $c$ cực tiểu hóa $\max_x|\operatorname{sigmoid}(cx)-\Phi(x)|$, cùng giá trị cực đại đó. Vì sao hệ số này nhỏ hơn hệ số tìm được ở ý (a)?
    1. Một mẫu thuộc lớp 2 nằm sai phía của ranh giới quyết định với $m>0$. Hãy chứng minh âm log hợp lý $-\log\operatorname{sigmoid}(-m)$ của nó dưới mô hình logit nằm giữa $m$ và $m+e^{-m}$, đồng thời đạo hàm của nó theo $m$ nhỏ hơn 1. Hãy dùng cận $\frac{x}{1+x^2}\,\phi(x)\le1-\Phi(x)\le\frac{\phi(x)}{x}$ với $x>0$ để chứng minh âm log hợp lý $-\log\Phi\bigl(-m/(\sqrt2\,s)\bigr)$ dưới mô hình probit tăng theo cỡ $m^2/(4s^2)$, và đạo hàm của nó tăng tuyến tính theo $m$.
    1. Hãy rút 100 đầu vào $x\sim\mathcal N(1,1)$ thuộc lớp 1 và 100 đầu vào $x\sim\mathcal N(-1,1)$ thuộc lớp 2, rồi đặt $m=wx+b$. Hãy khớp $(w,b)$ bằng ước lượng hợp lý cực đại dưới cả hai mô hình. Sau đó thêm ba mẫu tại $x=6$ nhưng gán nhãn lớp 2 rồi khớp lại. Với mỗi mô hình, hãy tính tỷ số giữa hệ số góc $w$ khi có các mẫu gán sai nhãn và hệ số góc khi chưa có chúng, rồi dùng ý (c) để giải thích sự khác biệt giữa hai mô hình. Hãy tính $\log\Phi$ bằng một hàm ổn định số như `scipy.special.log_ndtr`.
   :exlabel:`ex_mdl-distributions-probit-logit`

<!--en:51ae1622-->
1. **Họ phân phối hạng mục tối tiểu.** ● Mã hóa kết quả hạng mục thành vector one-hot $\mathbf x\in\{0,1\}^K$ với xác suất các lớp $\mathbf p=\mathrm{softmax}(\mathbf z)$, viết dưới dạng họ phân phối mũ có $T(\mathbf x)=\mathbf x$, tham số tự nhiên $\mathbf z$ và $A(\mathbf z)=\log\sum_ke^{z_k}$.
    1. Hãy tính $\nabla^2 A(\mathbf z)$ và chứng minh nó bằng ma trận hiệp phương sai $\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$ của vector one-hot $\mathbf x$. Mọi vector one-hot đều thỏa mãn $\mathbf x\mathbf x^\top=\operatorname{diag}(\mathbf x)$. Hãy chứng minh $\nabla^2A(\mathbf z)\,\mathbf 1=\mathbf 0$, và gradient của âm log hợp lý trên một tập dữ liệu trực giao với $\mathbf 1$ tại mọi $\mathbf z$. Thuật toán hạ gradient với cỡ bước nhỏ chạy trên các logit xuất phát từ điểm khởi tạo $\mathbf z_0$, và mọi lớp đều xuất hiện trong dữ liệu. Hàm số nào của $\mathbf z$ không bao giờ thay đổi qua các bước hạ gradient? Nhờ đó thuật toán hội tụ về nghiệm nào trong tập các điểm cực tiểu?
    1. Cố định $z_K=0$. Điều này tạo ra biểu diễn tối tiểu với $\boldsymbol\eta=(z_1,\dots,z_{K-1})$ và $T(\mathbf x)=(x_1,\dots,x_{K-1})$. Hãy chứng minh $\nabla^2A(\boldsymbol\eta)$ xác định dương bất cứ khi nào mọi $p_k>0$. Khi biết số đếm các lớp $n_1,\dots,n_K$, hãy giải điều kiện khớp mômen $\nabla A(\hat{\boldsymbol\eta})=\bar T$ để tìm ước lượng hợp lý cực đại $\hat{\boldsymbol\eta}$. Điều gì xảy ra khi có một lớp nào đó mang số đếm $n_k=0$?
   :exlabel:`ex_mdl-distributions-minimal-categorical`

<!--en:194c095c-->
1. [code] **Hồi quy Poisson.** ● Mô hình tuyến tính tổng quát cho dữ liệu đếm đặt tham số tự nhiên của phân phối Poisson là hàm affine theo đặc trưng: $y_i\mid\mathbf x_i\sim\mathrm{Poisson}(e^{\eta_i})$ với $\eta_i=\mathbf w^\top\mathbf x_i+b$.
    1. Hãy dùng âm log hợp lý :eqref:`eq_mdl-exp_family_nll` để viết hàm mất mát theo $(\mathbf w,b)$, rồi tính gradient và ma trận Hesse của nó. Hãy chứng minh hàm mất mát là hàm lồi. Điều kiện gradient bằng không áp đặt những phương trình nào lên các kỳ vọng đã khớp $\hat m_i=e^{\hat\eta_i}$?
    1. Hãy sinh $n=1000$ mẫu với $\mathbf x_i\sim\mathcal N(\mathbf 0,\mathbf I_2)$, $\mathbf w=(-0.3,1.0)$ và $b=0.5$. Khởi tạo từ điểm 0, hãy khớp $\mathbf u=(\mathbf w,b)$ bằng phương pháp Newton thông qua bước lặp $\mathbf u\leftarrow\mathbf u-\bigl(\nabla^2L(\mathbf u)\bigr)^{-1}\nabla L(\mathbf u)$ cho hàm mất mát $L$, và kiểm tra các phương trình ở ý (a) tại nghiệm tìm được.
    1. Hãy nhân mỗi tốc độ với một biến độc lập $g_i\sim\mathrm{Gamma}(1,1)$ có kỳ vọng bằng $1$, sao cho các số đếm trở nên quá phân tán trong khi kỳ vọng có điều kiện của chúng vẫn giữ nguyên bằng $e^{\eta_i}$. Hãy khớp mô hình Poisson trên $200$ tập dữ liệu như vậy và trên $200$ tập dữ liệu không có thừa số nhân. Hãy so sánh trung bình và độ lệch chuẩn của các ước lượng qua các tập dữ liệu, đồng thời giải thích dáng điệu của trung bình ước lượng bằng các phương trình ở ý (a).
   :exlabel:`ex_mdl-distributions-poisson-regression`

<!--en:a682c82f-->
1. **Suy dẫn tiên nghiệm liên hợp từ tham số tự nhiên.** ● Với tham số tự nhiên vô hướng $\eta$, tiên nghiệm liên hợp :eqref:`eq_mdl-exp_family_conjugate` có dạng $p(\eta)\propto\exp\bigl(\nu\,\eta-\kappa\,A(\eta)\bigr)$, và $n$ quan sát cập nhật nó theo $\nu\to\nu+\sum_i T(x_i)$ cùng $\kappa\to\kappa+n$.
    1. Đối với phân phối Poisson, $\eta=\log\lambda$ và $A(\eta)=e^\eta$. Hãy đổi biến từ $\eta$ sang $\lambda$ (kể cả nhân tử Jacobi) và chứng minh tiên nghiệm trên $\lambda$ là phân phối Gamma. Hãy xác định tham số hình dạng cùng tham số tốc độ của nó, và kiểm tra rằng quy tắc cập nhật tái tạo đúng hậu nghiệm Gamma trong :numref:`subsec_mdl-other-conjugate-pairs`.
    1. Đối với phân phối Bernoulli, $\eta=\log\frac{\theta}{1-\theta}$ và $A(\eta)=\log(1+e^\eta)$. Hãy chứng minh tiên nghiệm trên $\theta$ là $\mathrm{Beta}(\nu,\kappa-\nu)$, và tìm miền giá trị của $(\nu,\kappa)$ để mật độ này chuẩn hóa được.
    1. Hãy lấy tiên nghiệm phẳng trên logit với $\nu=\kappa=0$. Nó cảm sinh hàm mật độ nào trên $\theta$, và mật độ đó có chuẩn hóa được không? Sau khi quan sát $x$ lần ngửa trong $n$ lần tung, khi nào thì phân phối hậu nghiệm chuẩn hóa được, và kỳ vọng của nó bằng bao nhiêu? Hãy so sánh kết quả với kỳ vọng của hậu nghiệm :eqref:`eq_mdl-beta_posterior` dưới tiên nghiệm đều $\mathrm{Beta}(1,1)$ trên $\theta$. Phép so sánh này nói lên điều gì về cụm từ "tiên nghiệm phẳng"?
   :exlabel:`ex_mdl-distributions-conjugate-recipe`

<!--en:2a77e68d-->
[Thảo luận](https://d2l.discourse.group/t/36862)

<!--en:c3ce7f3d-->
Họ phân phối mũ: thống kê đủ, cumulant, entropy cực đại và tính liên hợp<br>**dạng chính tắc $h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ · entropy cực đại · $\nabla A = \mathbb{E}[T]$ và $\nabla^2 A = \mathrm{Cov}(T)$ · GLM · nguồn gốc softmax · tiên nghiệm liên hợp**

<!--en:75ed21f2-->
::: {.slide title="Bốn mô hình hồi quy, bốn hàm mất mát, một công thức gradient"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:07628c5b-->
- **Một quy tắc huấn luyện phổ quát:** Hồi quy tuyến tính, logistic, softmax và Poisson đều chia sẻ đúng cùng một công thức gradient vì các phân phối mục tiêu của chúng đều thuộc **họ phân phối mũ**.

<!--en:0a86fbf5-->
- **Bốn lợi ích của dạng chính tắc:** Đạo hàm sinh cumulant ($\nabla A = \mathbb{E}[T]$, $\nabla^2 A = \mathrm{Cov}(T)$), MLE khớp mômen lồi, entropy cực đại và tiên nghiệm liên hợp cộng tính.

<!--en:e5f2fc89-->
::: {.slide title="Viết lại phân phối Bernoulli sang dạng mũ"}

<!--en:734253f8-->
[Cách log-odds và softplus xuất hiện]{.kicker}

<!--en:803e3459-->
- **Tham số tự nhiên (logit):** $\eta = \log\frac{p}{1-p} \in \mathbb{R}$, có ánh xạ ngược là hàm sigmoid logistic $p = \mathrm{sigmoid}(\eta) = (1 + e^{-\eta})^{-1}$.

<!--en:4d7d6788-->
- **Hàm log phân hoạch (softplus):** $A(\eta) = -\log(1-p) = \log(1 + e^\eta)$ chuẩn hóa $P(X = x) = \exp(\eta x - A(\eta))$.

<!--en:c7a6e133-->
::: {.slide title="Họ phân phối mũ chính tắc"}

<!--en:a89b98d4-->
[Định nghĩa tổng quát và thống kê đủ]{.kicker}

<!--en:63a52229-->
- **Bốn thành phần xây dựng:** Độ đo cơ sở không phụ thuộc tham số $h(\mathbf{x}) \ge 0$, thống kê đủ $T(\mathbf{x}) \in \mathbb{R}^d$, tham số tự nhiên $\boldsymbol{\eta} \in \mathbb{R}^d$ và hàm chuẩn hóa log phân hoạch $A(\boldsymbol{\eta}) = \log \int h(\mathbf{x})e^{\boldsymbol{\eta}^\top T(\mathbf{x})}\,d\mathbf{x}$.

<!--en:36fd2bb8-->
- **Vì sao $T(\mathbf{x})$ là thống kê đủ:** Qua $n$ mẫu độc lập cùng phân phối, $\boldsymbol{\eta}$ chỉ tương tác với tập dữ liệu thông qua tổng có kích thước cố định $\sum_{i=1}^n T(\mathbf{x}_i)$.

<!--en:b9c0432b-->
::: {.slide title="Danh mục các thành viên của họ phân phối mũ"}

<!--en:fed34223-->
[Thống nhất các phân phối rời rạc và liên tục]{.kicker}

<!--en:cf9c1f3a-->
Mỗi hàng dưới đây đều biểu diễn $p(\mathbf{x} \mid \boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$:

<!--en:44cc99cc-->
| Phân phối | Độ đo cơ sở $h(\mathbf{x})$ | Thống kê đủ $T(\mathbf{x})$ | Tham số tự nhiên $\boldsymbol{\eta}$ | Log phân hoạch $A(\boldsymbol{\eta})$ |

<!--en:6e12c38f-->
| **$\mathrm{Binomial}(n, p)$** ($n$ cố định) | $\binom{n}{x}$ | $x \in \{0, \dots, n\}$ | $\log\frac{p}{1-p}$ | $n\log(1 + e^\eta)$ |

<!--en:d6b14db7-->
| **$\mathrm{Categorical}(\mathbf{p})$** | $1$ | One-hot $\mathbf{y} \in \{0, 1\}^K$ | Các logit $\mathbf{z} \in \mathbb{R}^K$ | $\log \sum_{k=1}^K e^{z_k}$ |

<!--en:2ae19f18-->
| **$\mathrm{Laplace}(\mu, b)$** ($\mu$ cố định) | $1$ | $\|x - \mu\|$ | $-1/b < 0$ | $\log(-2/\eta)$ |

<!--en:5bf456a9-->
::: {.slide title="Những phân phối nào nằm ngoài họ mũ?"}

<!--en:dbc1f862-->
[Miền giá dịch chuyển và tính phi lồi đuôi nặng]{.kicker}

<!--en:de238aa4-->
- **Miền giá dịch chuyển ($\mathrm{Unif}(0, \theta)$):** Vì miền giá $[0, \theta]$ phụ thuộc vào $\theta$, ước lượng MLE là cực trị mẫu $\hat{\theta}_{\mathrm{MLE}} = \max_i x_i$ thay vì trung bình khớp mômen.

<!--en:bdb460e7-->
- **Đuôi nặng đại số (phân phối Student $t_\nu(\mu)$):** Tích $\prod_{i=1}^n \bigl(1 + (x_i-\mu)^2/\nu\bigr)^{-(\nu+1)/2}$ không có thống kê đủ kích thước cố định (định lý Pitman–Koopman–Darmois), khiến âm log hợp lý **phi lồi** và có nhiều cực tiểu cục bộ.

<!--en:aaa0ffca-->
::: {.slide title="Con xúc xắc thiên lệch của Jaynes và entropy cực đại"}

<!--en:656a1723-->
[Nguồn gốc của dạng phân phối mũ]{.kicker}

<!--en:8c2e5588-->
- **Entropy Shannon** đo mức độ bất ngờ trung bình (tính bằng nat):
  $$H[p] = -\sum_{k=1}^K p_k \log p_k \quad (\text{fair die: } H = \log 6 \approx 1.792)$$

<!--en:aab796fa-->
- **Câu đố của Jaynes:** Một con xúc xắc 6 mặt có điểm gieo trung bình $\mathbb{E}[k] = 4.5$ thay vì $3.5$. Đặt khối lượng xác suất $1/2$ lên $\{3, 6\}$ đạt đúng kỳ vọng $4.5$, nhưng lại áp đặt giả định các mặt $\{1, 2, 4, 5\}$ không bao giờ xảy ra ($H = \log 2 \approx 0.693$).

<!--en:eb855354-->
- **Nguyên lý entropy cực đại:** Phân phối ít áp đặt giả định phụ nhất mà vẫn khớp $\mathbb{E}[k] = 4.5$ là **phép nghiêng mũ**:
  $$p_k = \frac{e^{\eta k}}{\sum_{j=1}^6 e^{\eta j}}, \quad \eta \approx 0.371 \quad (H \approx 1.614)$$

<!--en:97aff252-->
::: {.slide title="Tìm độ nghiêng entropy cực đại bằng phương pháp chia đôi"}

<!--en:5edd62b5-->
[Tính đơn điệu của thống kê kỳ vọng]{.kicker}

<!--en:bbd439f7-->
Điểm gieo trung bình $\sum_k k\,p_k(\eta)$ tăng ngặt theo $\eta$ (đạo hàm $\mathrm{Var}_\eta(k) > 0$), nên 50 bước chia đôi tìm ra $\eta \approx 0.371$:

<!--en:a21bdc60-->
**Hy sinh entropy tối thiểu:** Phép nghiêng mũ chỉ từ bỏ $\log 6 - 1.614 \approx 0.18\text{ nats}$ entropy để dịch chuyển kỳ vọng từ $3.5$ lên $4.5$, so với mức mất $1.10\text{ nats}$ của phân phối hai điểm trên $\{3, 6\}$.

<!--en:ff20300f-->
::: {.slide title="Bất đẳng thức Gibbs: phân kỳ KL không âm"}

<!--en:95148b1d-->
[Một đường tiếp tuyến chứng minh tính tối ưu toàn cục]{.kicker}

<!--en:ad550695-->
- **Chứng minh bằng tiếp tuyến ($\log u \le u - 1$):** Thay $u = p(\mathbf{x})/q(\mathbf{x})$ cho ta $-D_{\mathrm{KL}}(q \| p) \le \sum_{q>0} q(\mathbf{x})\bigl(\frac{p(\mathbf{x})}{q(\mathbf{x})} - 1\bigr) = \sum_{q>0} p(\mathbf{x}) - 1 \le 0$.

<!--en:fe5c60d1-->
- **Tính duy nhất:** Đẳng thức $\log u = u - 1$ chỉ xảy ra tại $u = 1$, buộc $p(\mathbf{x}) = q(\mathbf{x})$ ở khắp mọi nơi.

<!--en:1d938266-->
::: {.slide title="Định lý entropy cực đại và các hệ quả"}

<!--en:0a73a7e9-->
[Vì sao mọi phân phối cực đại hóa entropy dưới ràng buộc mômen đều thuộc họ mũ]{.kicker}

<!--en:b1997ea0-->
Định nghĩa entropy tương đối theo độ đo cơ sở $h(\mathbf{x})$ là $H_h[q] = -\sum_{\mathbf{x}} q(\mathbf{x})\log\frac{q(\mathbf{x})}{h(\mathbf{x})}$.

<!--en:12a9ed25-->
**Mệnh đề (entropy cực đại):** Cho $p(\mathbf{x}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$, và cho $q$ là *bất kỳ* phân phối nào khớp các thống kê kỳ vọng của nó, $\mathbb{E}_q[T(\mathbf{x})] = \mathbb{E}_p[T(\mathbf{x})]$. Khi đó:

<!--en:fda14fd8-->
- **Chứng minh hai dòng:** Tách $\log\frac{q}{h} = \log\frac{q}{p} + \log\frac{p}{h}$. Tổng thứ nhất bằng $-D_{\mathrm{KL}}(q \| p) \le 0$. Vì $\log\frac{p}{h} = \boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta})$ tuyến tính theo $T$, tổng thứ hai chỉ phụ thuộc vào $q$ qua kỳ vọng đã bị ràng buộc: $-\boldsymbol{\eta}^\top\mathbb{E}_q[T] + A(\boldsymbol{\eta}) = -\boldsymbol{\eta}^\top\mathbb{E}_p[T] + A(\boldsymbol{\eta}) = H_h[p]$. $\blacksquare$

<!--en:c635a798-->
- **Các hệ quả nổi tiếng:**
  - **Không ràng buộc ($T \equiv 0$, $h \equiv 1$ trên $K$ kết quả):** Phân phối đều ($H = \log K$).
  - **Cố định kỳ vọng $\mu$ và phương sai $\sigma^2$ trên $\mathbb{R}$ ($T(x) = (x, x^2)$, $h \equiv 1$):** Phân phối Gauss $\mathcal{N}(\mu, \sigma^2)$.
  - **Cố định kỳ vọng $m$ trên $\{0, 1, 2, \dots\}$ ($T(k) = k$):** $\mathrm{Poisson}(m)$ khi $h(k) = 1/k!$, hoặc phân phối $\mathrm{Geometric}$ khi $h(k) = 1$.

<!--en:4e96a6de-->
::: {.slide title="Tính chất mômen: các đạo hàm của A(η)"}

<!--en:41fb24d5-->
[Sinh cumulant và tính lồi]{.kicker}

<!--en:c1912d00-->
- **Sinh mômen bằng phép lấy đạo hàm:** Lấy đạo hàm $A(\boldsymbol{\eta}) = \log \int h(\mathbf{x})e^{\boldsymbol{\eta}^\top T(\mathbf{x})}\,d\mathbf{x}$ một lần cho kỳ vọng của $T(\mathbf{x})$; lấy đạo hàm hai lần cho ma trận hiệp phương sai của nó.

<!--en:c930c4ce-->
- **Tính lồi phổ quát:** Vì mọi ma trận hiệp phương sai đều bán xác định dương, $A(\boldsymbol{\eta})$ và hàm âm log hợp lý **luôn lồi** theo $\boldsymbol{\eta}$.

<!--en:3b5cd594-->
::: {.slide title="Tính các mômen bằng vi phân tự động"}

<!--en:53c763aa-->
[Kiểm chứng giải tích và autograd]{.kicker}

<!--en:cd4e1500-->
- **Bernoulli ($A(\eta) = \log(1 + e^\eta)$):** $A'(\eta) = \mathrm{sigmoid}(\eta) = p$ và $A''(\eta) = \mathrm{sigmoid}(\eta)(1 - \mathrm{sigmoid}(\eta)) = p(1 - p)$.

<!--en:77a2b94a-->
- **Poisson ($A(\eta) = e^\eta$ với $\eta = \log\lambda$):** Vì đạo hàm của $e^\eta$ là chính nó nên $A'(\eta) = A''(\eta) = e^\eta = \lambda$, giải thích gọn trong một dòng vì sao kỳ vọng Poisson luôn bằng phương sai của nó.

<!--en:1e4d1412-->
::: {.slide title="Tính các mômen bằng vi phân tự động (tiếp)"}

<!--en:53c763aa-2-->
[Kiểm chứng giải tích và autograd]{.kicker}

<!--en:61ce9ed5-->
::: {.slide title="Ước lượng hợp lý cực đại như phép khớp mômen lồi"}

<!--en:27e361ad-->
[Tối ưu hóa toàn cục hàm log hợp lý]{.kicker}

<!--en:db81be44-->
- Với $n$ quan sát độc lập cùng phân phối $\mathbf{x}_1, \dots, \mathbf{x}_n$, hàm âm log hợp lý (NLL) lồi theo $\boldsymbol{\eta}$:
  $$\mathcal{L}(\boldsymbol{\eta}) = n\,A(\boldsymbol{\eta}) - \boldsymbol{\eta}^\top \sum_{i=1}^n T(\mathbf{x}_i) - \sum_{i=1}^n \log h(\mathbf{x}_i)$$

<!--en:c7596c75-->
- **Điều kiện tối ưu khớp mômen ($\nabla_{\boldsymbol{\eta}} \mathcal{L} = \mathbf{0}$):**
  $$\nabla A(\hat{\boldsymbol{\eta}}) = \bar{T} = \frac{1}{n}\sum_{i=1}^n T(\mathbf{x}_i)$$

<!--en:05776037-->
- **Đồng xu ($9/13$ mặt ngửa):** $\mathrm{sigmoid}(\hat{\eta}) = \frac{9}{13} \implies \hat{\eta} = \log\frac{9}{4} \approx 0.811$. Tại $\hat{\eta}$, NLL trung bình đúng bằng entropy của đồng xu đã khớp ($0.617\text{ nats/flip}$).

<!--en:01bf27d6-->
::: {.slide title="Phân kỳ tại biên và tính dư thừa của logit"}

<!--en:51edc476-->
[Khi phép khớp mômen không có nghiệm hữu hạn hoặc nghiệm duy nhất]{.kicker}

<!--en:9b86decc-->
- **Kỳ vọng biên không thể đạt tới ($13/13$ mặt ngửa):** Vì $\mathrm{sigmoid}(\eta) \in (0, 1)$ là khoảng mở, $\bar{T} = 1$ không có nghiệm hữu hạn ($\hat{\eta} \to +\infty$, giống hệt hồi quy logistic tách được tuyến tính khi không có suy giảm trọng số).

<!--en:cd60726f-->
- **Logit softmax không tối tiểu:** Vì tổng các tọa độ one-hot thỏa mãn $\mathbf{1}^\top \mathbf{y} = 1$, phép dịch $\mathbf{z} \to \mathbf{z} + c\mathbf{1}$ giữ nguyên mọi xác suất – được `logsumexp` tận dụng ($c = \max_k z_k$) để chống tràn số.

<!--en:a9728f43-->
::: {.slide title="Mô hình tuyến tính tổng quát và hàm liên kết chính tắc"}

<!--en:62f2d42e-->
[Vì sao mọi hàm mất mát thông dụng đều có gradient bằng đầu vào × (dự đoán − mục tiêu)]{.kicker}

<!--en:f87ef7f3-->
- **Liên kết chính tắc ($\boldsymbol{\eta} = \mathbf{W}^\top\mathbf{x}$):** Quy tắc dây chuyền qua $\nabla_{\boldsymbol{\eta}} A(\boldsymbol{\eta}) = \boldsymbol{\mu}(\mathbf{x})$ cho kết quả bằng đầu vào nhân sai số dự đoán đối với mọi hàm mất mát thuộc họ phân phối mũ.

<!--en:7c5982ff-->
- **Bốn đầu ra GLM:** Đồng nhất $\eta$ (hồi quy tuyến tính), $\mathrm{sigmoid}(\eta)$ (logistic), $\mathrm{softmax}(\boldsymbol{\eta})$ (đa lớp) và $e^\eta$ (hồi quy đếm Poisson).

<!--en:a589a4e3-->
::: {.slide title="Nguồn gốc của softmax: hữu dụng có nhiễu và Gumbel-max"}

<!--en:5ecb751d-->
[Lý thuyết lựa chọn rời rạc và lấy mẫu hạng mục chính xác]{.kicker}

<!--en:c0eb245f-->
Giả sử người ra quyết định chọn lớp có điểm số nhiễu loạn cao nhất $y = \operatorname{argmax}_{k \in \{1,\dots,K\}}(z_k + \epsilon_k)$:

<!--en:6ea75f09-->
- **Vì sao nhiễu Gauss ($\epsilon_k \sim \mathcal{N}(0, s^2)$) bế tắc khi $K > 2$:** Mô hình **probit** $P(y=1) = \Phi\!\left(\frac{z_1 - z_2}{\sqrt{2}s}\right)$ đòi hỏi tích phân số $(K-1)$ chiều không có dạng đóng ngay khi $K \ge 3$.

<!--en:76138d81-->
- **Mệnh đề (nhiễu Gumbel sinh ra softmax):** Nếu $\epsilon_1, \dots, \epsilon_K$ là các biến **Gumbel** chuẩn độc lập cùng phân phối có CDF $G(t) = \exp(-e^{-t})$, thì $z_j + \epsilon_j$ có CDF $\exp(-e^{z_j}e^{-t})$. Lấy tích phân theo điểm thắng cuộc $t = z_k + \epsilon_k$ với $S = \sum_{j=1}^K e^{z_j}$ và $v = e^{-t}$ cho nghiệm giải tích dạng đóng:
  $$P\Bigl(\operatorname*{argmax}_j (z_j + \epsilon_j) = k\Bigr) = \int_{-\infty}^{\infty} e^{z_k}e^{-t}\exp(-Se^{-t})\,dt = e^{z_k}\int_0^{\infty} e^{-Sv}\,dv = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}$$

<!--en:1c51e145-->
- **Log-sum-exp như hàm cực đại trơn:** Bản thân điểm thắng cuộc thỏa mãn $\max_j(z_j + \epsilon_j) \sim \mathrm{Gumbel}(\log \sum_j e^{z_j})$, và gradient của nó theo $\mathbf{z}$ chính là vector softmax.

<!--en:8e1ea261-->
::: {.slide title="Thủ thuật Gumbel-max và co giãn theo nhiệt độ"}

<!--en:57e1ad1c-->
[Ba góc nhìn hội tụ về softmax]{.kicker}

<!--en:269a405a-->
- **1. Bộ lấy mẫu Gumbel-max:** Vì $\operatorname{argmax}_k(z_k + T\epsilon_k) = \operatorname{argmax}_k(z_k/T + \epsilon_k)$, cộng nhiễu Gumbel có thang đo $T > 0$ rồi lấy argmax sẽ rút mẫu chính xác từ $\mathrm{softmax}(\mathbf{z}/T)$.

<!--en:7e204b39-->
- **2. Vật lý thống kê (định luật Boltzmann):** Ở nhiệt độ $T$ với năng lượng trạng thái $E_k = -z_k$, trạng thái cân bằng nhiệt gán $p_k \propto e^{-E_k/T} = e^{z_k/T}$ (cũng chính là phân phối entropy cực đại khi cố định kỳ vọng logit $\sum_k p_k z_k$).

<!--en:9a5c56e1-->
- **3. Đuôi probit so với đuôi logit:** Dù $|\mathrm{sigmoid}(1.7x) - \Phi(x)| < 0.01$, trên một điểm ngoại lai bị gán sai nhãn ($m \gg 0$), mất mát logit chỉ tăng tuyến tính ($\sim m$) trong khi mất mát probit tăng bậc hai ($\sim m^2/4s^2$).

<!--en:12909654-->
::: {.slide title="Thủ thuật Gumbel-max và co giãn theo nhiệt độ (tiếp)"}

<!--en:57e1ad1c-2-->
[Ba góc nhìn hội tụ về softmax]{.kicker}

<!--en:8d5ec2cc-->
Kiểm chứng bộ lấy mẫu Gumbel-max trên $\mathbf{z} = (2, 1, 0.1, -1)$ qua $10^5$ phép thử tại $T = 1$ và $T = 2$:

<!--en:2e0f165e-->
::: {.slide title="Cập nhật Bayes và tiên nghiệm liên hợp Beta"}

<!--en:b1539098-->
[Từ ước lượng điểm đến phân phối hậu nghiệm]{.kicker}

<!--en:17bd9033-->
- **Số đếm giả cộng tính:** Các tham số tiên nghiệm $(a, b)$ đóng vai trò số mặt ngửa và mặt sấp ảo được cộng trực tiếp vào số đếm quan sát được $(x, n-x)$.

<!--en:8399a6e0-->
- **Kỳ vọng so với yếu vị:** Kỳ vọng hậu nghiệm $\frac{a+x}{a+b+n}$ dùng số đếm giả $(a, b)$ (cho quy tắc Laplace $\frac{x+1}{n+2} = \frac{2}{3}$ dưới tiên nghiệm $\mathrm{Beta}(1,1)$), trong khi yếu vị $\frac{a+x-1}{a+b+n-2}$ dùng $(a-1, b-1)$.

<!--en:c0f2cdd9-->
::: {.slide title="Co hẹp hậu nghiệm và tiên nghiệm trên lưới không liên hợp"}

<!--en:fdd53a3b-->
[Cập nhật Beta giải tích so với tích phân số 1D]{.kicker}

<!--en:d506b15b-->
- **Co hẹp theo tốc độ $1/\sqrt{n}$:** Từ $\mathrm{Beta}(1, 1)$, $9/13$ mặt ngửa cho $\mathrm{Beta}(10, 5)$ ($\mathrm{sd} \approx 0.118$); $90/130$ mặt ngửa cho $\mathrm{Beta}(91, 41)$ ($\mathrm{sd} \approx 0.040$, nhỏ hơn $\sqrt{133/16} \approx 2.9\times$).

<!--en:4d084765-->
- **Tiên nghiệm không liên hợp ($\eta \sim \mathcal{N}(0, 1)$ trên log-odds):** Qua phép đổi biến, $p(\theta) = \frac{\phi(\eta)}{\theta(1-\theta)}$ không phải mật độ Beta, nhưng trong không gian 1D một lưới mịn chuẩn hóa trực tiếp $p(\theta)P(x\mid\theta)$:

<!--en:7801c83b-->
::: {.slide title="Tính liên hợp phổ quát và làm trơn Dirichlet"}

<!--en:2fbb70db-->
[Tiên nghiệm tổng quát cho họ phân phối mũ]{.kicker}

<!--en:988f871a-->
**Mệnh đề (tiên nghiệm liên hợp phổ quát):** Mọi hàm hợp lý thuộc họ phân phối mũ $p(\mathbf{x} \mid \boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ đều có tiên nghiệm liên hợp được tham số hóa bởi tổng thống kê giả $\boldsymbol{\nu} \in \mathbb{R}^d$ và cỡ mẫu giả $\kappa > 0$:

<!--en:8906cc36-->
| Cặp liên hợp | Mật độ tiên nghiệm | Dữ liệu quan sát ($n$ lần rút) | Cập nhật hậu nghiệm | Ứng dụng thực tế trong học máy |

<!--en:7f97e97a-->
| **Beta–nhị thức** | $\mathrm{Beta}(\theta \mid a, b)$ | $x$ mặt ngửa, $n - x$ mặt sấp | $\mathrm{Beta}(a + x,\ b + n - x)$ | Độ chính xác nhị phân và tỷ lệ nhấp A/B |

<!--en:fcf0ad5f-->
| **Gamma–Poisson** | $\mathrm{Gamma}(\lambda \mid a, b)$ | Tổng số đếm $\sum_{i=1}^n x_i$ | $\mathrm{Gamma}(a + \sum_i x_i,\ b + n)$ | Ước lượng tốc độ đến ($a$ sự kiện trong $b$ cửa sổ) |

<!--en:3aae0783-->
| **Dirichlet–đa thức** | $\mathrm{Dir}(\mathbf{p} \mid \mathbf{a}) \propto \prod_{k=1}^K p_k^{a_k - 1}$ | Vector số đếm lớp $\mathbf{x}$ | $\mathrm{Dir}(\mathbf{a} + \mathbf{x})$ | **Làm trơn cộng một:** số đếm $(3,0,1)$ với $\mathrm{Dir}(\mathbf{1}) \to$ kỳ vọng $(4/7, 1/7, 2/7) \ne 0$ |

<!--en:19d0e625-->
::: {.slide title="Kiểm tra khái niệm: cumulant, GLM và tính liên hợp"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:cad67d0d-->
Hãy kiểm tra mức độ nắm vững họ phân phối mũ qua ba bài toán:

<!--en:f7aba96d-->
1. **Tìm mômen từ hàm log phân hoạch:** Phân phối mũ $\mathrm{Exp}(\lambda)$ có $T(x) = x$, tham số tự nhiên $\eta = -\lambda < 0$ và $A(\eta) = -\log(-\eta)$. Hãy tính $A'(\eta)$ và $A''(\eta)$ để khôi phục $\mathbb{E}[X]$ và $\mathrm{Var}(X)$.

<!--en:dc5fd1c0-->
2. **Bước gradient của GLM Poisson:** Mô hình hồi quy Poisson liên kết chính tắc ($\hat{\lambda} = e^\eta$ với $\eta = \mathbf{w}^\top\mathbf{x}$) dự đoán $\hat{\lambda} = 3$ cho đầu vào $\mathbf{x}$ và quan sát thấy số đếm $y = 5$. Gradient của NLL theo $\eta$ và theo $\mathbf{w}$ bằng bao nhiêu?

<!--en:834924b9-->
3. **Làm trơn cộng một Dirichlet:** Một từ vựng 4 từ có số đếm quan sát $\mathbf{x} = (5, 0, 1, 0)$ ($n = 6$). Vector xác suất MLE so với kỳ vọng hậu nghiệm dưới tiên nghiệm đều $\mathrm{Dir}(1, 1, 1, 1)$ là bao nhiêu?

<!--en:557b98b6-->
**Đáp án:**

<!--en:a54dffd4-->
1. $A'(\eta) = -\frac{1}{\eta} = \mathbf{\frac{1}{\lambda} = \mathbb{E}[X]}$ và $A''(\eta) = \frac{1}{\eta^2} = \mathbf{\frac{1}{\lambda^2} = \mathrm{Var}(X)}$.

<!--en:3dcfc7a4-->
2. Theo công thức $\nabla_\eta \mathcal{L} = \mu - T(y)$, gradient theo $\eta$ bằng **$3 - 5 = -2$**, và theo $\mathbf{w}$ bằng **$-2\mathbf{x}$** (do đó hạ gradient làm tăng $\eta$ và đẩy $\hat{\lambda}$ tiến về $5$).

<!--en:a3bdbeb2-->
3. $\hat{\mathbf{p}}_{\mathrm{MLE}} = (5/6, 0, 1/6, 0)$ gán xác suất bằng không cho các từ chưa gặp. Hậu nghiệm dưới $\mathrm{Dir}(1,1,1,1)$ là $\mathrm{Dir}(6, 1, 2, 1)$ với kỳ vọng hậu nghiệm **$(0.6, 0.1, 0.2, 0.1)$**.

<!--en:4f655948-->
::: {.slide title="Tóm tắt: họ phân phối mũ"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:0b8311d5-->
| Tính chất cốt lõi | Phát biểu toán học | Kết quả trên đồng xu / bài toán chuẩn | Ý nghĩa trong học sâu |

<!--en:8b294cd7-->
| **Dạng chính tắc** | $p(\mathbf{x}\mid\boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ | Bernoulli: $\eta = \log\frac{p}{1-p}$, $A(\eta) = \log(1+e^\eta)$ | Thống nhất Bernoulli, hạng mục, Gauss, Poisson |

<!--en:316cb7d6-->
| **Thống kê đủ** | $\prod_{i=1}^n p(\mathbf{x}_i\mid\boldsymbol{\eta}) \propto \exp(\boldsymbol{\eta}^\top \sum_i T(\mathbf{x}_i) - nA(\boldsymbol{\eta}))$ | Tổng số mặt ngửa $\sum_i x_i = 9$ giữ trọn thông tin | Nén tập dữ liệu cỡ tùy ý thành các tổng kích thước cố định |

<!--en:695d4855-->
| **Entropy cực đại** | $H_h[q] = H_h[p] - D_{\mathrm{KL}}(q \| p) \le H_h[p]$ khi $\mathbb{E}_q[T]=\mathbb{E}_p[T]$ | Xúc xắc lệch ($\mathbb{E}=4.5$): nghiêng $p_k \propto e^{0.371k}$ | Giải thích vì sao Gauss, Poisson và Boltzmann xuất hiện |

<!--en:388932f6-->
| **Đạo hàm cumulant** | $\nabla A(\boldsymbol{\eta}) = \mathbb{E}[T(\mathbf{x})]$; $\nabla^2 A(\boldsymbol{\eta}) = \mathrm{Cov}(T(\mathbf{x})) \succeq \mathbf{0}$ | Poisson $A(\eta) = e^\eta \implies \text{mean} = \text{var} = \lambda$ | Chứng minh $A(\boldsymbol{\eta})$ và NLL lồi toàn cục |

<!--en:ad1b747e-->
| **Khớp mômen và GLM** | $\nabla A(\hat{\boldsymbol{\eta}}) = \bar{T}$; $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{x}(\boldsymbol{\mu}(\mathbf{x}) - T(y))^\top$ | $\mathrm{sigmoid}(\hat{\eta}) = 9/13$; phân kỳ nếu $\bar{T} \in \{0, 1\}$ | Công thức gradient tầng đầu ra phổ quát cho mọi mất mát |

<!--en:6e7283ad-->
| **Softmax và tính liên hợp** | $\operatorname{argmax}_k(z_k + T\epsilon_k) \sim \mathrm{softmax}(\mathbf{z}/T)$; $\boldsymbol{\nu} \to \boldsymbol{\nu}+\sum_i T_i$ | $\mathrm{Beta}(1,1) \to \mathrm{Beta}(10,5)$, kỳ vọng $2/3$ | Lấy mẫu Gumbel-max, nhiệt độ và làm trơn Laplace |
