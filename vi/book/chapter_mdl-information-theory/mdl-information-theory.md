<!--en:adf410d9-->
# Entropy, entropy chéo và phân kỳ KL

<!--en:f457903e-->
Đường cong mất mát là thứ đầu tiên chúng ta kiểm tra khi huấn luyện một bộ phân loại, và ta nhanh chóng học được cách đọc hình dạng của nó: đường cong đi xuống là tín hiệu tốt, còn đường đi ngang thì đáng ngờ. Tuy nhiên, các con số trên trục tung lại khó diễn giải hơn nhiều. Cho đến nay ta mới chỉ giải thích được một con số trong số đó. Một bộ phân loại mười lớp vừa được khởi tạo báo cáo mức mất mát xấp xỉ $2.30$, giá trị mà :numref:`sec_mlp-implementation` đã dùng để kiểm tra đối chứng trên mạng chưa huấn luyện. Con số ấy chính là $\ln 10$, chi phí chỉ định một trong mười nhãn khi mô hình vẫn xem cả mười nhãn có khả năng ngang nhau. Đầu bên kia của đường cong đặt ra những câu hỏi sâu sắc hơn. Mức mất mát cuối cùng bằng $0.6$ đã là tốt chưa? Khi đường cong đi ngang, vùng bão hòa đó là lỗi trong huấn luyện hay là tính chất không thể tránh khỏi của dữ liệu? Và nếu một số nhãn bị gán sai, bất kỳ mô hình nào có thể hy vọng hạ mất mát xuống thấp đến đâu?

<!--en:28fe09f3-->
Mất mát entropy chéo là trung bình của $-\log q(y)$, đo mức độ bất ngờ của mô hình trước nhãn $y$ thực sự xuất hiện. Giá trị trung bình này tách một cách tự nhiên thành hai phần. Phần thứ nhất là *entropy*: mức độ bất ngờ trung bình của một người đã biết sẵn phân phối thực của các nhãn. Vì entropy do chính dữ liệu ấn định, không mô hình nào có thể làm giảm nó. Phần thứ hai là *phân kỳ Kullback–Leibler (KL)*: lượng bất ngờ phụ trội phát sinh do dùng một mô hình chưa hoàn hảo thay cho phân phối thực. Đại lượng này không bao giờ âm và chỉ triệt tiêu khi mô hình khớp hoàn toàn với phân phối thực. Do đó, một giá trị mất mát chỉ có thể được đánh giá khi đối chiếu với ngưỡng sàn bất khả quy này.

<!--en:0e108da0-->
Chúng ta đã bắt gặp hai trong số những ý tưởng trên ở chương trước: hợp lý cực đại cực tiểu hóa entropy chéo (:numref:`subsec_mdl-nll-crossentropy`), và phân kỳ KL không bao giờ âm (:numref:`subsec_mdl-max-entropy-derivation`), một kết quả mang tên bất đẳng thức Gibbs. Nếu ở chương trước các kết quả ấy chỉ đóng vai trò công cụ, thì tại đây chúng là chủ đề chính. Chúng ta bắt đầu với một bộ bài tây và một nguồn bốn ký hiệu, nơi entropy đơn giản là phép đếm số câu hỏi có/không. Từ đó ta so sánh các cặp phân phối, quay lại tìm ngưỡng sàn mất mát của bộ phân loại, rồi cuối cùng khảo sát điều gì thay đổi khi nhãn đích được làm mềm hoặc khi kết cục là các số thực liên tục.

<!--en:7d145ddb-->
Cơ số của logarit chỉ đơn thuần là cách chọn đơn vị đo: cơ số $2$ đo thông tin bằng *bit*, còn cơ số $e$ đo bằng *nat*. **Chúng ta làm việc theo đơn vị nat xuyên suốt chương**, khớp với hàm logarit tự nhiên `log` trong các thư viện tính toán số và trong các giá trị mất mát huấn luyện được báo cáo. Đơn vị bit thuận tiện hơn khi đếm câu hỏi có/không, nên ta đánh dấu các đại lượng tính theo bit bằng chỉ số dưới $2$, chẳng hạn $H_2$ cho entropy. Một bit bằng $\ln 2 \approx 0.693$ nat. :numref:`tab_mdl-it-notation` tập hợp các ký hiệu sử dụng xuyên suốt chương này.

<!--en:0c3e62aa-->
:Các ký hiệu của chương lý thuyết thông tin. Entropy nhị phân $H_b(p)$ là hàm của một con số chứ không phải của biến ngẫu nhiên. Thông tin tương hỗ $I(X;Y)$ và năm hàng cuối được định nghĩa ở các mục sau.

<!--en:1f8afa60-->
| Ký hiệu | Ý nghĩa | Đơn vị |

<!--en:a4ac8c20-->
| $I(x) = -\log p(x)$ | lượng tin riêng (lượng tin bất ngờ) của kết cục $x$ (theo quy ước dùng chung chữ cái với thông tin tương hỗ $I(X;Y)$) | nat |

<!--en:ee222ec3-->
| $H(X)$, $H(P)$ | entropy của biến ngẫu nhiên rời rạc hoặc phân phối rời rạc; chỉ số dưới $2$ như trong $H_2$ và $\textrm{CE}_2$ biểu thị đơn vị bit | nat |

<!--en:7bbb2df2-->
| $H_b(p)$ | entropy nhị phân của đồng xu có xác suất mặt ngửa $p$ | nat |

<!--en:afd824fa-->
| $h(X)$ | entropy vi phân của biến ngẫu nhiên liên tục | nat, phụ thuộc vào đơn vị đo của $X$ |

<!--en:288cf38b-->
| $D_{\textrm{KL}}(P \Vert Q)$ | phân kỳ KL từ $P$ sang $Q$ | nat |

<!--en:75c1fada-->
| $\textrm{CE}(P, Q)$ | entropy chéo từ $P$ sang $Q$ | nat |

<!--en:c0862614-->
| $k$ | số lớp (kích thước tập các kết cục) | |

<!--en:b51256c3-->
| $n$ | số mẫu dữ liệu, hoặc số ký hiệu trong một thông điệp; số chiều trong $\mathbb{R}^n$ | |

<!--en:1561cbed-->
| $\mathbf{p}$, $\mathbf{q}$ | các vector xác suất trên $k$ lớp (phân phối thực, mô hình) | |

<!--en:51aa484c-->
| $\mathbf{z}$ | vector logit, với $\mathbf{q} = \mathrm{softmax}(\mathbf{z})$ | |

<!--en:841b4dfe-->
| $\epsilon$ | khối lượng làm mượt nhãn (ở các mục sau là biến nhiễu) | |

<!--en:3cc400e1-->
| $\tau$ | nhiệt độ | |

<!--en:6f2a81a8-->
| $\rho$ | tỷ lệ nhiễu nhãn: xác suất nhãn ghi nhận không trùng với lớp sạch | |

<!--en:ad75907d-->
| $H(X \mid Y)$, $I(X;Y)$ | entropy có điều kiện, thông tin tương hỗ | nat |

<!--en:f4713f11-->
| $D_f(P \Vert Q)$ | phân kỳ f với hàm phân kỳ $f$ | |

<!--en:0b3c9cbe-->
| $T$ | critic: hàm mà trung bình của nó dưới hai phân phối chặn dưới một phân kỳ | |

<!--en:ef4a119e-->
| $g$ | hàm kiểm thử của một metric xác suất tích phân | |

<!--en:80a4a113-->
| $\gamma$ | phép ghép cặp (kế hoạch vận chuyển) của hai phân phối | |

<!--en:da40b878-->
| $N$ | số điểm trong mỗi tập của hai mẫu được đem so sánh; số ứng viên trong một batch tương phản | |

<!--en:6d941be0-->
## Thông tin và entropy

<!--en:af667dcc-->
### Lượng tin riêng

<!--en:d09c1777-->
Xét bốn thông báo về một bộ bài tây vừa được xáo kỹ. Câu "Tôi thấy một lá bài" không truyền tải thông tin gì vì biến cố đó chắc chắn xảy ra. Câu "Tôi thấy một lá cơ" thu hẹp kết cục về một trong bốn chất đồng khả năng, câu "Đó là lá ba bích" chỉ đích danh một trong $52$ lá đồng khả năng, còn việc đọc ra thứ tự của toàn bộ cỗ bài xác định một trong $52!$ cách sắp xếp khả dĩ. Một biến cố càng ít khả năng xảy ra thì khi quan sát được nó, ta càng biết thêm nhiều thông tin. Shannon :cite:`Shannon.1948` đã lượng hóa ý tưởng này bằng *lượng tin riêng* của một kết cục $x$ xảy ra với xác suất $p(x)$:

<!--en:3873a44b-->
Đại lượng này còn được gọi là *lượng tin bất ngờ* của kết cục, thuật ngữ đã dùng trong :numref:`subsec_info_theory_basics`: ta càng ít kỳ vọng một kết cục bao nhiêu thì nó càng gây bất ngờ bấy nhiêu. Điểm quan trọng là sự bất ngờ thuộc về chủ thể đã gán xác suất đó, nên một mô hình tự tin nhưng sai lầm sẽ thấy những biến cố bình thường trở nên vô cùng bất ngờ. Một biến cố chắc chắn không mang thông tin nào, và giảm một nửa xác suất của kết cục sẽ cộng thêm $\ln 2$ nat (một bit) vào lượng tin bất ngờ của nó. Ba thông báo rút bài đầu tiên lần lượt mang $0$, $\ln 4 \approx 1.39$ và $\ln 52 \approx 3.95$ nat. Tính theo bit, trong đó một bit là lượng thông tin thu được từ một lần tung đồng xu cân bằng, chúng lần lượt mang $0$, $2$ và $5.70$ bit.

<!--en:25909466-->
Vì sao lại chọn hàm logarit? Ta mong muốn ba tính chất: biến cố chắc chắn mang lượng tin bằng 0, biến cố hiếm hơn mang nhiều thông tin hơn và lượng tin của hai biến cố độc lập cộng lại với nhau. Vì xác suất của các biến cố độc lập nhân với nhau, yêu cầu thứ ba viết thành $I(p_1 p_2) = I(p_1) + I(p_2)$. Những hàm nghịch biến duy nhất thỏa mãn đồng nhất thức này là các bội dương của $-\log p$ (:citet:`Csiszar.2008`; Bài tập :exref:`ex_mdl-information-theory-show-that-self-information` trình bày chi tiết chứng minh). Chọn hằng số nhân đơn giản là chọn đơn vị đo.

<!--en:6835bc6a-->
![Lượng tin riêng $I(x) = -\log p(x)$ tính theo nat như một hàm của xác suất $p$. Biến cố chắc chắn ($p = 1$) mang lượng tin bằng 0, đồng xu cân bằng ($p = \tfrac{1}{2}$) mang $\ln 2 \approx 0.693$ nat, và đường cong phân kỳ khi $p \to 0$.](../img/mdl-it-self-info-curve.svg)

<!--en:68cafe39-->
:numref:`fig_mdl-self-info-curve` vẽ đường cong này: nó nghịch biến và lồi, chạm mức 0 tại $p = 1$ và phân kỳ ra vô cùng khi $p \to 0$. Thông báo rút bài thứ tư, tức thứ tự của toàn bộ cỗ bài, nằm tít ngoài xa trên đường cong tại $\ln 52!$. Ta có thể tính giá trị của nó thông qua hàm log-gamma, $\ln 52! = \ln \Gamma(53)$, mà không bao giờ phải tạo ra số nguyên 68 chữ số $52!$.

<!--en:e47ec18e-->
Chỉ ra thứ tự của một bộ bài đã xáo mang $156$ nat, xấp xỉ lượng thông tin của $226$ lần tung đồng xu cân bằng.

<!--en:87229dba-->
### Entropy

<!--en:64fccc31-->
Ta chỉ tính được lượng tin bất ngờ sau khi kết cục đã xuất hiện. Trước khi kết cục xảy ra, ta có thể hỏi mức độ bất ngờ trung bình được kỳ vọng là bao nhiêu. Gọi $X$ là biến ngẫu nhiên rời rạc nhận giá trị $x_i$ với xác suất $p_i$. *Entropy* của nó là kỳ vọng lượng tin riêng của kết cục:

<!--en:92d985a1-->
với quy ước $0 \log 0 = 0$, hợp lý nhờ tính liên tục ($t \log t \to 0$ khi $t \to 0$): một kết cục không thể xảy ra không đóng góp gì. Vì entropy chỉ phụ thuộc vào phân phối $P$ của $X$, ta viết $H(P)$ và $H(X)$ thay thế cho nhau.

<!--en:7890b09e-->
Trên một tập hữu hạn, entropy tính bằng bit mang ý nghĩa vận hành rất cụ thể: nó đếm số câu hỏi có/không trung bình mà một người hỏi khéo léo cần đặt ra để xác định kết cục. Xét phân phối $P = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$ trên bốn ký hiệu $a, b, c, d$. Chúng ta sẽ dùng xuyên suốt ví dụ này trong mục này và gọi nó là *nguồn lũy thừa nhị phân*, vì mọi xác suất của nó đều là lũy thừa của $\tfrac12$. Một người hỏi khôn ngoan trước hết hỏi "Đó có phải $a$ không?", giải quyết xong một nửa số trường hợp. Nếu không phải, họ hỏi tiếp "Đó có phải $b$ không?", rồi "Đó có phải $c$ không?", mà nếu câu trả lời là "không" thì chỉ còn lại $d$. Số câu hỏi kỳ vọng là

<!--en:25406378-->
trùng khít với entropy tính theo bit: $H_2(P) = \tfrac12 \log_2 2 + \tfrac14 \log_2 4 + 2 \cdot \tfrac18 \log_2 8
= 1.75$ bit, hay $1.213$ nat. Mỗi kết cục được xác định sau $\log_2(1/p_i)$ câu hỏi, chính là lượng tin riêng tính theo bit của nó.

<!--en:5f7a2ea5-->
Ngược lại, một người hỏi phớt lờ các xác suất sẽ hỏi "Đó là $a$ hay $b$ phải không?" rồi hỏi tiếp "Là ký hiệu nào trong hai ký hiệu?", luôn cần đúng $2$ câu hỏi. Hãy để ý rằng một chiến lược đặt câu hỏi chính là một mã nhị phân trá hình: viết $1$ cho câu trả lời có và $0$ cho câu trả lời không, chuỗi câu trả lời xác định một kết cục sẽ trở thành từ mã của nó, ở đây lần lượt là $1$, $01$, $001$ và $000$ cho $a$, $b$, $c$ và $d$. Số câu hỏi trung bình khớp chính xác với entropy trong ví dụ này vì mọi xác suất đều là lũy thừa của $\tfrac12$. Theo ngôn ngữ mã hóa, :numref:`sec_mdl-coding-compression` chứng minh rằng con số này không bao giờ lệch đi xa: với mọi phân phối trên tập hữu hạn, chiến lược tốt nhất cần trung bình từ $H_2$ đến $H_2 + 1$ câu hỏi.

<!--en:90789fe9-->
Trong mã lệnh, hàm `entropy` che bỏ các xác suất bằng 0 để thực thi quy ước $0 \log 0 = 0$. Ta sẽ tái sử dụng hàm này xuyên suốt mục này, bắt đầu với nguồn lũy thừa nhị phân.

<!--en:d2e90601-->
Hàm trả về đúng $1.75$ bit mà ta đã đếm qua số câu hỏi.

<!--en:cdf9c16c-->
Vì $0 \le p_i \le 1$, mọi số hạng $-p_i \log p_i$ đều không âm, nên $H(X) \ge 0$ và dấu bằng chỉ xảy ra đối với khối lượng điểm (biến ngẫu nhiên có kết cục chắc chắn). Cũng cần lưu ý rằng entropy chỉ phụ thuộc vào danh sách các xác suất chứ không phụ thuộc vào giá trị số hay tên gọi của kết cục. Một biến nhận các giá trị $1$, $100$, $10^6$ và $10^9$ với bộ xác suất lũy thừa nhị phân trên vẫn có entropy bằng $1.75$ bit.

<!--en:5c4e12c1-->
### Entropy đồng thời và entropy có điều kiện

<!--en:6f122b6c-->
Trong học máy, nhãn luôn đi kèm với đầu vào và một ký tự luôn xuất hiện sau đoạn văn bản đứng trước nó. Vì vậy ta cần cả entropy của hai biến xét gộp cùng nhau lẫn lượng entropy còn lại trong một biến sau khi biến kia đã biết. Đại lượng thứ nhất không đòi hỏi khái niệm gì mới: cặp $(X, Y)$ có hàm khối xác suất đồng thời $p(x, y)$ đơn giản là một biến ngẫu nhiên duy nhất mà kết cục là các cặp giá trị, nên *entropy đồng thời* của nó là $H(X, Y) = -\mathbb{E}[\log p(X, Y)]$. *Entropy có điều kiện* là lượng tin bất ngờ trung bình còn lại ở $Y$ sau khi đã quan sát $X$:

<!--en:3f380818-->
trong đó $H(Y \mid X = x)$ là entropy của phân phối có điều kiện $p(\cdot \mid x)$. Vì $\log p(x, y) = \log p(x) + \log p(y \mid x)$, lấy kỳ vọng hai vế sẽ cho *quy tắc dây chuyền* của entropy:

<!--en:a0115464-->
Diễn đạt bằng lời, entropy của một cặp biến bằng entropy của biến thứ nhất cộng với độ bất định còn lại ở biến thứ hai sau khi đã biết biến thứ nhất. Áp dụng lặp lại quy tắc dây chuyền cho $H(X_1, \ldots, X_n) = \sum_{i=1}^n H(X_i \mid X_1, \ldots, X_{i-1})$: entropy của một chuỗi bằng tổng entropy của từng ký hiệu với điều kiện biết toàn bộ các ký hiệu đứng trước nó. Mô hình ngôn ngữ dự đoán văn bản theo đúng thứ tự từ trái sang phải ấy, từng ký hiệu một.

<!--en:68d4519e-->
Trò chơi đặt câu hỏi minh họa trực tiếp đồng nhất thức này. Gọi $X$ là câu trả lời cho câu hỏi đầu tiên "Đó có phải $a$ không?", và $Y$ là kết cục của nguồn lũy thừa nhị phân. Vì câu trả lời có phân phối như đồng xu cân bằng nên $H_2(X) = 1$ bit. Sau câu trả lời "có", không cần hỏi thêm gì nữa ($0$ bit). Sau câu trả lời "không", kết cục là $b$, $c$ hoặc $d$ với xác suất $(\tfrac12, \tfrac14, \tfrac14)$, có entropy bằng $1.5$ bit. Lấy trung bình trên hai câu trả lời cho $H_2(Y \mid X) = \tfrac12 \cdot 0 + \tfrac12 \cdot 1.5 = 0.75$ bit. Theo quy tắc dây chuyền, $H_2(X, Y) = 1 + 0.75 = 1.75$ bit: câu trả lời đầu tiên cung cấp một bit và các câu hỏi tiếp theo cung cấp phần còn lại. Tổng này đúng bằng $H_2(Y)$ như bắt buộc phải thế: biết kết cục $Y$ sẽ xác định hoàn toàn câu trả lời $X$, nên $H(X \mid Y) = 0$, và quy tắc dây chuyền theo thứ tự ngược lại viết thành $H(X, Y) = H(Y) + 0$.

<!--en:d4d2990c-->
### Entropy cực đại trên tập hữu hạn

<!--en:f2d1aae7-->
Entropy của một biến ngẫu nhiên có $k$ kết cục có thể lớn đến mức nào? Hãy bắt đầu từ trường hợp nhỏ nhất: một lần tung đồng xu. Biến Bernoulli có xác suất mặt ngửa $p$ có *entropy nhị phân*

<!--en:58797f63-->
đây là hàm của đại lượng vô hướng $p$ chứ không phải của biến ngẫu nhiên. :numref:`fig_mdl-bernoulli-entropy` vẽ đường cong này. Entropy triệt tiêu tại $p \in \{0, 1\}$, nơi kết cục hoàn toàn chắc chắn, và đạt cực đại tại đồng xu cân bằng với $H_b(\tfrac12) = \ln 2 \approx 0.693$ nat (một bit). Một đồng xu lệch có $p = 0.1$ chỉ có $H_b(0.1) \approx 0.325$ nat vì kết cục của nó dễ đoán hơn nhiều.

<!--en:fa354ae4-->
![Entropy nhị phân $H_b(p)$ tính theo nat, đối xứng qua $p = \tfrac{1}{2}$, nơi nó đạt đỉnh tại $\ln 2 \approx 0.693$ nat. Tại hai đầu mút tất định $p = 0$ và $p = 1$, kết cục không gây bất ngờ nên entropy triệt tiêu. Đường cong này lõm: mọi dây cung đều nằm phía dưới nó.](../img/mdl-it-bernoulli-entropy.svg)

<!--en:afd29438-->
Hãy để ý rằng đường cong này là hàm lõm: dây cung nối bất kỳ hai điểm nào trên đồ thị đều nằm bên dưới đường cong. Nó đạt đỉnh tại đồng xu phân phối đều, và cùng nguyên lý đó vẫn đúng cho bất kỳ số lượng kết cục hữu hạn nào. Nếu $X$ nhận tối đa $k$ giá trị thì

<!--en:14279248-->
dấu bằng xảy ra khi và chỉ khi $X$ có phân phối đều trên cả $k$ giá trị. Phân phối đều dàn trải khối lượng xác suất đồng đều nhất có thể, khiến kết cục khó đoán ở mức tối đa. Với bốn kết cục, cận trên là $\log_2 4 = 2$ bit, cao hơn $0.25$ bit so với mức $1.75$ bit của nguồn lũy thừa nhị phân. Ta tạm hoãn chứng minh lại ít phút cho tới khi thiết lập xong bất đẳng thức Gibbs; khi đó chứng minh chỉ gói gọn trong một dòng duy nhất. Vì bất đẳng thức ấy so sánh hai phân phối, tiếp theo chúng ta chuyển sang bài toán so sánh các phân phối.

<!--en:9d469bf5-->
## Phân kỳ KL và entropy chéo

<!--en:3e606c39-->
### Phân kỳ Kullback–Leibler

<!--en:d5e71d28-->
Giả sử ta muốn đo mức độ sai lệch khi một mô hình $Q$ biểu diễn phân phối thực $P$. Lý thuyết thông tin trả lời câu hỏi này bằng *phân kỳ Kullback–Leibler (KL)*, còn gọi là *entropy tương đối* :cite:`Kullback.Leibler.1951`: lượng tin bất ngờ phụ trội trung bình mà một người tin vào $Q$ phải gánh chịu khi các kết cục thực tế được rút từ $P$. Trong trò chơi đặt câu hỏi, phân kỳ KL tính theo bit là số câu hỏi phụ trội trung bình mà chiến lược thiết kế cho $Q$ phải hỏi thêm trên các kết cục sinh từ $P$, sai khác phần làm tròn về số nguyên câu hỏi. Gọi $p$ và $q$ là hàm khối xác suất (hoặc mật độ) của $P$ và $Q$. Phân kỳ KL từ $P$ sang $Q$ là

<!--en:7257bc6e-->
Đại lượng bên trong kỳ vọng là $\log p(x) - \log q(x) = (-\log q(x)) - (-\log p(x))$, tức lượng tin bất ngờ của người tin vào $Q$ trừ đi lượng tin bất ngờ của người tin vào $P$. Nó dương tại nơi $Q$ đánh giá thấp một kết cục ($q(x) < p(x)$) và âm tại nơi $Q$ đánh giá quá cao kết cục đó. Phân kỳ KL lấy trung bình hiệu số này dưới phân phối thực $P$.

<!--en:491eea98-->
Vì $P$ cung cấp cả mẫu lấy kỳ vọng lẫn tử số, định nghĩa này bất đối xứng: nhìn chung $D_{\textrm{KL}}(P\|Q) \neq D_{\textrm{KL}}(Q\|P)$. Những kết cục có $p(x) = 0$ không đóng góp gì theo quy ước $0 \log(0/q) = 0$. Tuy nhiên, nếu tồn tại kết cục có $p(x) > 0$ trong khi $q(x) = 0$, thì $D_{\textrm{KL}}(P\|Q) = +\infty$.

<!--en:0d345e6f-->
Một ví dụ số nhỏ sẽ làm định nghĩa trở nên cụ thể, và ta sẽ dùng tiếp nó trong các tiểu mục còn lại của mục này. Cho phân phối thực $P = (0.6, 0.3, 0.1)$ và mô hình $Q = (0.2, 0.5, 0.3)$ trên ba kết cục. Khi đó

<!--en:d08211c5-->
trong khi chiều ngược lại cho $D_{\textrm{KL}}(Q\|P) = 0.365$ nat. Tính theo bit, hai chiều lần lượt bằng $0.571$ và $0.527$. Không chỉ khác nhau, giá trị thứ nhất còn cho biết người đặt câu hỏi tin theo $Q$ sẽ phải hỏi nhiều hơn mức cần thiết trung bình $0.57$ câu hỏi trên mỗi kết cục khi xét trên chuỗi dài các kết cục rút từ $P$.

<!--en:82b781df-->
Dưới đây là mã lệnh tính phân kỳ KL rời rạc, thực thi quy ước $0 \log 0 = 0$ bằng cách che bỏ các xác suất bằng 0 của $P$ giống hệt như trong hàm `entropy`. Ta tính giá trị của nó trên cặp phân phối ví dụ theo cả hai chiều, cũng như trên mô hình $Q' = (0.5, 0.5, 0)$ vốn tuyên bố kết cục thứ ba là không thể xảy ra.

<!--en:443ec452-->
Dòng kết quả thứ hai là điều cần ghi nhớ. Mô hình $Q'$ gán xác suất bằng 0 cho một kết cục xảy ra với tần suất một phần mười, khiến phân kỳ KL của nó bằng vô cùng: một mô hình khẳng định biến cố là bất khả sẽ chịu độ bất ngờ vô hạn khi biến cố ấy thực sự diễn ra.

<!--en:0f9d1ad9-->
### Bất đẳng thức Gibbs

<!--en:767a295a-->
Liệu lượng tin bất ngờ phụ trội trung bình có bao giờ âm được không? Nếu có thể, một mô hình sai sẽ ít bất ngờ hơn cả phân phối thực xét về trung bình. Bất đẳng thức Gibbs :cite:`Gibbs.1902` loại trừ khả năng đó: xét trung bình, không mô hình nào vượt qua được sự thật. Vì toàn bộ nội dung tiếp theo dựa trên kết quả này, ta sẽ chứng minh đầy đủ nó như một hệ quả của việc lấy trung bình một hàm lõm. Với mọi hàm lõm $f$ và mọi biến ngẫu nhiên $X$ có kỳ vọng hữu hạn, *bất đẳng thức Jensen* phát biểu rằng

<!--en:332c8906-->
Diễn đạt bằng lời, lấy trung bình trước rồi tác động $f$ sau sẽ cho giá trị lớn hơn. Khi $X$ nhận hai giá trị, đây đơn giản là phát biểu rằng dây cung nằm phía dưới đường cong trong :numref:`fig_mdl-bernoulli-entropy`. Nếu $f$ lõm ngặt, dấu bằng chỉ xảy ra khi $X$ là hằng số với xác suất bằng một (:numref:`subsec_mdl-jensen` chứng minh trường hợp tổng quát). Ở đây ta chỉ cần bất đẳng thức Jensen cho duy nhất một hàm là hàm logarit vốn lõm ngặt: logarit của trung bình luôn lớn hơn hoặc bằng trung bình của các logarit.

<!--en:17cce663-->
**Mệnh đề (bất đẳng thức Gibbs).** *Với mọi phân phối $P$ và $Q$ trên cùng một không gian,*

<!--en:43ed68a2-->
*dấu bằng xảy ra khi và chỉ khi $P = Q$.*

<!--en:7c669841-->
**Chứng minh.** Nếu $q(x) = 0$ tại một $x$ nào đó có $p(x) > 0$, thì phân kỳ bằng $+\infty$ và không còn gì phải chứng minh, nên ta giả sử điều ngược lại. Viết lại phân kỳ thành âm của trung bình $\log(q(x)/p(x))$ dưới $x \sim P$, rồi áp dụng bất đẳng thức Jensen cho hàm logarit:

<!--en:bbce3aab-->
Dấu trừ phía trước đảo chiều "nhỏ hơn hoặc bằng" của Jensen thành "lớn hơn hoặc bằng". Phần còn lại của chứng minh diễn ra ở dòng thứ hai. Kỳ vọng chỉ chạy trên miền giá của $P$, tức tập các kết cục có $p(x) > 0$. Các thừa số $p(x)$ triệt tiêu nhau, chỉ để lại tổng xác suất theo $Q$ của miền giá đó, một con số không vượt quá $1$, nên âm logarit của nó không âm. Với các hàm mật độ liên tục, các bước hoàn toàn tương tự khi thay tổng bằng tích phân. Để dấu bằng xảy ra, cả hai bất đẳng thức đều phải đạt dấu bằng. Vì hàm logarit lõm ngặt, bất đẳng thức thứ nhất chỉ thành đẳng thức khi $q(x)/p(x)$ bằng hằng số $c$ với $P$-hầu khắp mọi $x$ (tức bên ngoài một tập có xác suất theo $P$ bằng không), còn bất đẳng thức thứ hai đòi hỏi $Q(\textrm{supp}\,P) = 1$. Lấy tổng (hoặc tích phân) $q = c\,p$ trên miền giá của $P$ khi đó buộc $c = 1$, suy ra $q = p$ (với mật độ cũng hiểu là bên ngoài một tập có xác suất bằng không). $\blacksquare$

<!--en:cd80021e-->
Chứng minh trên xoay quanh một ý tưởng duy nhất. Khi lấy trung bình trên phân phối thực, tỷ số $q/p$ tối đa bằng $1$, nên trung bình logarit của nó tối đa bằng $0$, và dấu bằng chỉ đạt được khi $q/p$ hoàn toàn không biến thiên (nghĩa là $q = p$). Một mô hình chỉ không gánh thêm bất ngờ phụ trội khi nó đúng.

<!--en:47eed681-->
Bất đẳng thức Gibbs lập tức giải quyết cận trên phân phối đều mà ta còn để ngỏ. Với mọi phân phối $P$ trên $k$ kết cục và phân phối đều $U$ trên cùng tập đó, $D_{\textrm{KL}}(P\|U) = \sum_i p_i \log(k\,p_i) = \log k - H(P)$, đại lượng này không âm và chỉ triệt tiêu khi $P = U$.

<!--en:f0fcdff1-->
Nó cũng chứng minh rằng việc lấy điều kiện không thể làm tăng entropy xét theo trung bình. Hãy so sánh phân phối đồng thời của cặp $(X, Y)$ với tích hai phân phối biên của nó. Log tỷ số là $\log \frac{p(x, y)}{p(x)\,p(y)} = \log p(y \mid x) - \log p(y)$, có kỳ vọng dưới phân phối đồng thời bằng $H(Y) - H(Y \mid X)$. Vì kỳ vọng ấy chính là một phân kỳ KL nên

<!--en:edffd633-->
dấu bằng xảy ra khi và chỉ khi $X$ và $Y$ độc lập. Xét trung bình, biết $X$ không bao giờ làm $Y$ bất định hơn. Tuy nhiên, một quan sát *cụ thể* thì có thể. Giả sử $Y$ chắc chắn ra mặt sấp khi $X = 0$, và là đồng xu cân bằng khi $X = 1$, trong đó $X = 1$ xảy ra với xác suất một phần năm. Tính chung, $Y$ ra mặt ngửa với xác suất $0.1$, nên $H(Y) = H_b(0.1) \approx 0.325$ nat. Quan sát thấy $X = 1$ đẩy độ bất định về $Y$ tăng lên tới $\ln 2 \approx 0.693$ nat, nhưng entropy có điều kiện lấy trung bình trên cả hai kết cục của $X$, cho $H(Y \mid X) = 0.2 \cdot 0.693 \approx 0.139$ nat, chưa bằng một nửa $H(Y)$.

<!--en:a20658a9-->
### Entropy chéo

<!--en:f5ee3160-->
Các bộ phân loại được huấn luyện bằng một đại lượng họ hàng gần của phân kỳ KL. *Entropy chéo* từ $P$ sang $Q$ là lượng tin bất ngờ trung bình của người tin vào $Q$ trước các kết cục rút từ $P$:

<!--en:cd24a0c6-->
Cộng và trừ $\log p(x)$ bên trong kỳ vọng, phép biến đổi hợp lệ bất cứ khi nào $H(P)$ hữu hạn, sẽ tách lượng tin bất ngờ của mô hình thành entropy nội tại của phân phối thực cộng với phần phân kỳ dư:

<!--en:06c9ac1b-->
Vì vậy entropy chéo chính là một ngưỡng sàn entropy bất khả quy cộng thêm phần dư không âm: theo bất đẳng thức Gibbs, $\textrm{CE}(P, Q) \ge H(P)$ và dấu bằng xảy ra khi và chỉ khi $Q = P$. Trên cặp phân phối ví dụ, $\textrm{CE}(P, Q) = -(0.6 \ln 0.2 + 0.3 \ln 0.5 + 0.1 \ln 0.3) = 1.294$ nat và $H(P) = 0.898$ nat; hiệu của chúng là $0.396$ nat, đúng bằng phân kỳ KL đã tính ở trên. Vì $H(P)$ không phụ thuộc vào $Q$, cực tiểu hóa entropy chéo theo $Q$ hoàn toàn tương đương với cực tiểu hóa phân kỳ KL. Hợp lý cực đại trên dữ liệu rời rạc thực hiện chính xác điều này: trung bình âm log hợp lý của nó chính là entropy chéo từ phân phối dữ liệu thực nghiệm sang mô hình (:numref:`subsec_mdl-nll-crossentropy`).

<!--en:34d1a24b-->
:numref:`fig_mdl-code-length-bars` minh họa phân rã này trong trò chơi đặt câu hỏi cho nguồn lũy thừa nhị phân $P$ và mô hình đều $U = (\tfrac14, \tfrac14, \tfrac14, \tfrac14)$. Đặt câu hỏi thích ứng theo $P$ cần trung bình $H_2(P) = 1.75$ câu hỏi. Đặt hai câu hỏi cố định theo chiến lược đều tốn $\textrm{CE}_2(P, U) = 2$ câu hỏi, nên phần lãng phí là $D_{\textrm{KL}}(P\|U) = 0.25$ bit. Vì mỗi chiến lược hỏi là một mã nhị phân, các con số này cũng chính là độ dài từ mã trung bình tính bằng bit trên mỗi ký hiệu. (Riêng với cặp phân phối đặc biệt này, phân kỳ chiều ngược lại $D_{\textrm{KL}}(U\|P)$ tình cờ cũng bằng $0.25$ bit, đó là lý do trước đó ta đã dùng một cặp khác để chỉ ra tính bất đối xứng của phân kỳ KL.)

<!--en:a0762d01-->
![Phân rã :eqref:`eq_mdl-ce_decomp` cho nguồn lũy thừa nhị phân $P = (\tfrac{1}{2}, \tfrac{1}{4}, \tfrac{1}{8}, \tfrac{1}{8})$ và mô hình đều $U$, tính theo bit. Đặt câu hỏi thích ứng với $P$ tốn trung bình $H_2(P) = 1.75$ câu hỏi, đặt hai câu hỏi cố định tốn $\textrm{CE}_2(P, U) = 2.0$, và phần lãng phí là $D_{\textrm{KL}}(P\|U) = 0.25$ bit.](../img/mdl-it-code-length-bars.svg)

<!--en:d7a5f8ef-->
### Quy tắc dây chuyền cho phân kỳ KL

<!--en:0e352f05-->
Entropy tách dọc theo một cặp biến: độ bất ngờ trong $(X, Y)$ bằng độ bất ngờ trong $X$ cộng với độ bất ngờ còn lại trong $Y$ (:numref:`subsec_mdl-joint-conditional-entropy`). Phân kỳ KL cũng tách theo đúng cách đó và vì cùng một lý do. Cho $P_{X,Y}$ và $Q_{X,Y}$ là hai phân phối đồng thời, phân tích thành $p(x, y) = p(x)\,p(y \mid x)$ và $q(x, y) = q(x)\,q(y \mid x)$. Khi đó logarit của tỷ số $p(x, y)/q(x, y)$ là tổng của hai số hạng, và lấy kỳ vọng dưới $P_{X,Y}$ cho ta *quy tắc dây chuyền* của phân kỳ KL:

<!--en:e75ed93a-->
Một mô hình sai về cặp biến phải trả giá cho sai lầm của nó về $X$, rồi xét trung bình phải trả giá tiếp cho sai lầm về $Y$ sau khi đã biết $X$. Lưu ý rằng trung bình được lấy trên phân phối thực $P_X$ chứ không phải trên mô hình. Đồng nhất thức này chỉ mất một dòng đại số, nhưng các chương còn lại của cuốn sách dựa rất nhiều vào ba hệ quả của nó.

<!--en:d426c390-->
Thứ nhất, phân kỳ KL cộng tính trên các tọa độ độc lập. Nếu $X$ và $Y$ độc lập dưới cả $P$ lẫn $Q$, số hạng có điều kiện không còn phụ thuộc vào $x$, và phân kỳ của cặp biến bằng tổng hai phân kỳ thành phần. Mười mẫu rút độc lập từ cặp phân phối ví dụ do đó tách biệt $P$ khỏi $Q$ một lượng $10 \cdot 0.396 = 3.96$ nat, giải thích vì sao mẫu dài giúp phân biệt hai phân phối tốt hơn hẳn mẫu ngắn. Thứ hai, phân kỳ giữa hai phân phối đồng thời luôn lớn hơn hoặc bằng phân kỳ giữa hai phân phối biên của chúng, vì số hạng có điều kiện không âm theo bất đẳng thức Gibbs. Vứt bỏ một biến chỉ có thể khiến hai phân phối khó phân biệt hơn. Các mô hình biến ẩn dựa vào tính chất này: phân kỳ đồng thời trên dữ liệu và biến ẩn, sai khác một hằng số, là hàm mục tiêu mà chúng tính được, và nó lớn hơn phân kỳ chỉ xét trên dữ liệu đúng bằng số hạng có điều kiện, tức khoảng chênh của cận dưới bằng chứng (:numref:`sec_mdl-latent-em-elbo`). Thứ ba, áp dụng lặp lại quy tắc này cho một chuỗi cho ta

<!--en:7bf29762-->
nên mất mát dư của một mô hình tự hồi quy trên toàn bộ chuỗi bằng tổng các mất mát dư tại từng bước riêng lẻ. Vì thế, dự đoán tốt từng token kế tiếp chính là cùng một bài toán với mô hình hóa tốt toàn bộ chuỗi, và :numref:`subsec_mdl-perplexity` dùng phân rã này để chặn dưới mất mát của mọi mô hình ngôn ngữ.

<!--en:996ce8b6-->
## Hàm mất mát phân loại

<!--en:fce7da77-->
Trong bài toán phân loại $k$ lớp, đích của một mẫu đơn lẻ là phân phối one-hot đặt toàn bộ khối lượng xác suất vào nhãn được ghi nhận $y$, trong khi mô hình xuất ra phân phối dự đoán $\mathbf{q} = (q_1, \ldots, q_k)$. Entropy chéo :eqref:`eq_mdl-ce_def` giữa chúng thu gọn về một số hạng duy nhất là $-\log q_y$, đơn giản chính là lượng tin bất ngờ của mô hình tại nhãn quan sát được. Lấy trung bình trên $n$ mẫu có nhãn $y_i$ và dự đoán $\mathbf{q}_i$, ta thu được *mất mát entropy chéo*

<!--en:4f10b806-->
đo bằng nat. Các framework học sâu tính trực tiếp mất mát này từ các *logit* $\mathbf{z}$, tức các điểm số chưa chuẩn hóa mà softmax của chúng là $\mathbf{q}$. Bên trong, chúng áp dụng hàm log-softmax ổn định số, bởi việc tính xác suất trước có thể gây tràn trên khi logit lớn và tràn dưới về $\log 0$ khi logit âm rất sâu (:numref:`subsec_softmax-implementation-revisited`; :numref:`subsec_mdl-stable-softmax` suy ra biểu thức ổn định này). Trong các tiểu mục tiếp theo, ta sẽ làm rõ hàm mất mát này cho biết điều gì về nhiễu trong dữ liệu, hiệu chỉnh xác suất và các nhãn đích được làm mềm.

<!--en:0b39acbd-->
### Mất mát bất khả quy

<!--en:ccb51b6b-->
Ở đầu mục này, chúng ta đã hỏi mất mát có thể giảm xuống thấp đến đâu khi một số nhãn bị sai. Trên một tập huấn luyện cố định, câu trả lời không mang lại thông tin gì: một mạng đủ lớn để ghi nhớ tập dữ liệu có thể khớp mọi nhãn được ghi nhận, kể cả nhãn sai, và kéo mất mát huấn luyện tiến về không. Câu hỏi chỉ thực sự có ý nghĩa trên những mẫu mới mà mô hình chưa từng gặp, và tại đó đích one-hot không phải là toàn bộ sự thật. Trong dữ liệu thực tế, nhãn hiếm khi là hàm tất định của đầu vào: cùng một bức ảnh có thể nhận các nhãn khác nhau do sự nhập nhằng thực chất hoặc do lỗi gán nhãn. Sự thật ứng với đầu vào $\mathbf{x}$ là phân phối có điều kiện mà từ đó nhãn của nó được rút ra, còn nhãn ghi nhận chỉ là một mẫu đơn lẻ từ phân phối ấy.

<!--en:b8998ea3-->
Giả sử đầu vào $\mathbf{x}$ và nhãn $y \in \{1, \ldots, k\}$ tuân theo một phân phối đồng thời, trong đó $p(\cdot \mid \mathbf{x})$ là phân phối có điều kiện thực của nhãn và $q(\cdot \mid \mathbf{x})$ là dự đoán của một mô hình bất kỳ. Khi số lượng mẫu mới tăng lên, mất mát trung bình của chúng hội tụ về kỳ vọng theo $(\mathbf{x}, y)$, gọi là *mất mát quần thể*. Không mô hình nào có thể đẩy mất mát quần thể này xuống thấp hơn entropy trung bình của nhãn khi biết đầu vào.

<!--en:ab014162-->
**Mệnh đề (mất mát phân loại bất khả quy).** *Mất mát entropy chéo quần thể của mọi mô hình đều thỏa mãn*

<!--en:5c9a8584-->
*dấu bằng xảy ra khi và chỉ khi $q(\cdot \mid \mathbf{x}) = p(\cdot \mid
\mathbf{x})$ với hầu khắp mọi $\mathbf{x}$ (tức với mọi đầu vào nằm ngoài một tập có xác suất bằng không).*

<!--en:18283561-->
**Chứng minh.** Lấy điều kiện theo $\mathbf{x}$. Kỳ vọng bên trong theo $y$ chính là entropy chéo $\textrm{CE}(p(\cdot \mid \mathbf{x}), q(\cdot \mid \mathbf{x}))$, nên phân rã :eqref:`eq_mdl-ce_decomp` áp dụng tại từng điểm $\mathbf{x}$ (mọi entropy đều hữu hạn, tối đa bằng $\log k$). Lấy kỳ vọng bên ngoài theo $\mathbf{x}$ sẽ thu được đồng nhất thức. Theo bất đẳng thức Gibbs, mọi số hạng KL đều không âm, và trung bình của các số hạng không âm chỉ triệt tiêu khi và chỉ khi hầu hết chúng bằng không. $\blacksquare$

<!--en:ea089feb-->
Ngưỡng sàn này là entropy có điều kiện của nhãn khi biết đầu vào (:numref:`subsec_mdl-joint-conditional-entropy`). Đó là tính chất nội tại của dữ liệu: không kiến trúc mạng, lượng dữ liệu huấn luyện bổ sung hay lịch huấn luyện kéo dài nào có thể hạ thấp nó. Trong tất cả các kết quả của mục này, đây là điều cần luôn ghi nhớ mỗi khi bạn đọc một đường cong mất mát. Ba trường hợp sau minh họa hệ quả của nó:

<!--en:e39c5dfb-->
* Mô hình dự đoán phân phối đều chịu mức entropy chéo $\ln k$ trên mọi đầu vào bất kể nhãn là gì, cho con số quen thuộc $2.30$ nat khi $k = 10$.

<!--en:1941d01f-->
* Khi nhãn là hàm tất định của đầu vào, mọi $H(p(\cdot \mid \mathbf{x}))$ đều bằng không và một mô hình hoàn hảo đạt mức mất mát bằng $0$.

<!--en:c3aabe82-->
* Dưới nhiễu nhãn đối xứng, lớp sạch hoàn toàn do đầu vào xác định, trong khi nhãn ghi nhận khớp với lớp sạch với xác suất $1 - \rho$ và rơi vào mỗi lớp trong $k - 1$ lớp còn lại với xác suất $\rho/(k-1)$. Tại mọi đầu vào, entropy có điều kiện là $H = -(1-\rho)\log(1-\rho) - \rho\log\tfrac{\rho}{k-1} = H_b(\rho) + \rho\log(k-1)$. Với $\rho = 0.1$ và $k = 10$, ngưỡng sàn này bằng $0.325 + 0.220 = 0.545$ nat. Chừng nào $1 - \rho > \rho/(k-1)$, dự đoán lớp sạch vẫn là tối ưu, nên độ chính xác cao nhất có thể đạt tới là $1 - \rho$ (ở đây là $90\%$).

<!--en:5e6488a0-->
Trước khi chạy ô mã tiếp theo, hãy dừng lại một chút và đoán mức mất mát của một bộ dự đoán tự tin gán xác suất $0.99$ cho lớp sạch trong bối cảnh nhiễu này. Nó đoán đúng chín trên mười lần và gần như chắc chắn ở mọi lần đoán. Đoạn mã so sánh nó với bộ dự đoán đều và *bộ dự đoán Bayes*, tức bộ dự đoán báo cáo đúng phân phối có điều kiện thực $q = p$.

<!--en:c69a5e60-->
Bộ dự đoán quá tự tin chịu mức mất mát $0.689$, cao hơn hẳn ngưỡng sàn: mỗi nhãn bị lật đều khiến nó bất ngờ nặng nề, và sự tự tin quá mức khiến nó trả giá trên một phần mười số nhãn bị lật lớn hơn nhiều so với phần lợi thu được trên chín phần mười còn lại. Chỉ duy nhất bộ dự đoán Bayes chạm tới ngưỡng sàn.

<!--en:afb0a593-->
Giờ ta đã có thể trả lời câu hỏi đặt ra ở đầu bài: mất mát cuối cùng bằng $0.6$ đã tốt chưa? Trên nhãn sạch có ngưỡng sàn bằng không, mức $0.6$ vẫn còn rất nhiều dư địa cho một mô hình tốt hơn. Tuy nhiên, trên tập nhãn nhiễu này, nó chỉ cách ngưỡng sàn chưa đầy $0.06$ nat và hầu như không còn dư địa cải thiện. Đường mất mát đi ngang tại ngưỡng sàn đơn thuần là tính chất của dữ liệu; chỉ khi đi ngang cao hơn ngưỡng sàn thì mới phản ánh hạn chế của mô hình hoặc quá trình huấn luyện. Hãy nhớ rằng toàn bộ lập luận trên áp dụng cho dữ liệu mới. Trên một tập giữ lại, mức mất mát *thấp hơn* ngưỡng sàn không thể xuất phát từ một mô hình tốt hơn, và Bài tập :exref:`ex_mdl-information-theory-label-noise-floor` đặt câu hỏi hiện tượng đó thực chất báo hiệu điều gì.

<!--en:2439503e-->
Cho đến giờ ta đã thiết lập ngưỡng sàn mất mát cho một hàm phạt duy nhất ($-\log q_y$), cho nhãn one-hot nguyên gốc và cho các kết cục đếm được. Trong các tiểu mục còn lại của mục này, ta lần lượt nới lỏng từng giả thiết trong ba giả thiết ấy để khảo sát các hàm phạt khác, nhãn đích làm mềm và kết cục nhận giá trị thực liên tục.

<!--en:b6613594-->
### Quy tắc chấm điểm hợp thức

<!--en:0113616e-->
Ngưỡng sàn mất mát chỉ đạt được bởi chính các xác suất có điều kiện thực, và đó đúng là tính chất ta mong muốn nếu định diễn giải đầu ra của bộ phân loại như xác suất. Lý thuyết quyết định đặt tên riêng cho tính chất này. Một *quy tắc chấm điểm* ấn định mức phạt $S(\mathbf{q}, y)$ khi báo cáo vector xác suất $\mathbf{q}$ trong khi lớp $y$ thực sự xảy ra. Quy tắc được gọi là *hợp thức* nếu báo cáo trung thực là tối ưu: khi nhãn tuân theo $\mathbf{p}$, mức phạt kỳ vọng $\mathbb{E}_{y \sim \mathbf{p}}[S(\mathbf{q}, y)]$ đạt cực tiểu khi báo cáo $\mathbf{q} = \mathbf{p}$. Quy tắc là *hợp thức ngặt* nếu báo cáo trung thực này là điểm cực tiểu duy nhất. Mất mát entropy chéo chính là *điểm số log* $S(\mathbf{q}, y) = -\log q_y$, và bất đẳng thức Gibbs cho thấy nó hợp thức ngặt: mức phạt kỳ vọng của nó là $\textrm{CE}(\mathbf{p}, \mathbf{q})$, đạt cực tiểu duy nhất tại $\mathbf{q} = \mathbf{p}$.

<!--en:5459c1ec-->
Hệ quả là tại điểm tối ưu quần thể trên một lớp mô hình đủ giàu để chứa phân phối thực, bộ phân loại được huấn luyện bằng entropy chéo sẽ xuất ra đúng các xác suất có điều kiện thực. Đặc biệt, các dự đoán của nó *được hiệu chỉnh*: trong tất cả những đầu vào mà mô hình dự đoán xác suất $0.8$ cho một lớp nhất định, lớp đó thực sự xuất hiện trong $80\%$ số trường hợp. (Trong thực tế, tập huấn luyện hữu hạn hoặc lớp mô hình bị hạn chế vẫn có thể khiến mạng sau huấn luyện bị lệch hiệu chỉnh.)

<!--en:6cf3c037-->
Điểm số log không phải là quy tắc chấm điểm hợp thức ngặt duy nhất. *Điểm số Brier*, $S(\mathbf{q}, y) = \sum_j (q_j - \mathbf{1}(j = y))^2$, cũng hợp thức ngặt, và khác với điểm số log, nó áp mức phạt bị chặn đối với những sai lầm tự tin cao nơi $-\log q_y$ phân kỳ :cite:`Gneiting.Raftery.2007`. Bài tập :exref:`ex_mdl-information-theory-scoring-rule-is-strictly` tính phần phạt dư của nó và xem xét một quy tắc thoạt nhìn rất hợp lý nhưng hóa ra lại không hợp thức.

<!--en:b3b9e624-->
### Làm mượt nhãn

<!--en:d5d86cc2-->
Cho tới nay, đích huấn luyện của chúng ta luôn là nhãn one-hot. Thay nó bằng một đích mềm hơn sẽ làm thay đổi cả yêu cầu mà hàm mất mát đặt lên các logit lẫn vị trí ngưỡng sàn của nó, và có một lý do thực tiễn để làm như vậy. Đích one-hot đòi hỏi một điều mà tầng softmax thực chất không thể tạo ra: gán xác suất $1$ cho lớp đúng buộc logit của nó phải lớn hơn vô hạn so với mọi logit khác. Kết quả là hàm mất mát không có điểm cực tiểu hữu hạn, và hạ gradient cứ tiếp tục đẩy các logit tách xa nhau chừng nào quá trình huấn luyện còn chạy. *Làm mượt nhãn* (label smoothing) :cite:`Szegedy.Vanhoucke.Ioffe.ea.2016` khắc phục vấn đề này bằng cách pha trộn đích one-hot $\mathbf{e}_y$ với tỷ phần $\epsilon$ của phân phối đều trên cả $k$ lớp:

<!--en:307f1981-->
Dưới đích mới này, lớp đúng nhận xác suất $1 - \epsilon +
\epsilon/k$ và mỗi lớp còn lại nhận $\epsilon/k$. Hàm mục tiêu huấn luyện vẫn là entropy chéo thông thường $\textrm{CE}(\mathbf{p}^\epsilon, \mathbf{q})$ tính đối với đích đã làm trơn (chính là hàm mất mát dùng trong :numref:`sec_training_recipes`). Nó đạt cực tiểu tại $\mathbf{q} = \mathbf{p}^\epsilon$, giá trị mà softmax đạt được với một khoảng cách hữu hạn giữa logit của lớp đúng và từng logit cạnh tranh:

<!--en:0285be0d-->
Với $k = 10$ lớp và $\epsilon = 0.1$, khoảng cách logit tối ưu này là $\ln 91 \approx 4.51$, và mất mát tại điểm tối ưu bằng entropy của đích đã làm trơn, $H(\mathbf{p}^\epsilon) = 0.500$ nat.

<!--en:ccc7fd3d-->
Quan sát tốc độ trôi của các logit khi không làm mượt nhãn mang lại nhiều điều bổ ích. Xét một mẫu đơn lẻ có các logit bắt đầu tại 0, được cập nhật bằng hạ gradient với cỡ bước bằng $1$. Gradient của entropy chéo theo các logit là $\mathbf{q} - \mathbf{p}^\epsilon$. Với đích one-hot, mọi lớp sai luôn bằng nhau và mỗi bước mở rộng khoảng cách $g$ giữa lớp đúng với phần còn lại thêm một lượng $(1 - q_y) + q_j = k/(e^g + k - 1)$, xấp xỉ $k e^{-g}$ khi $g$ đủ lớn. Cộng thêm $k e^{-g}$ vào $g$ nhân $e^g$ với $e^{k e^{-g}} \approx 1 + k e^{-g}$, qua đó cộng thêm xấp xỉ $k$ vào $e^g$ sau mỗi bước. Do đó sau $t$ bước ta kỳ vọng $e^g \approx kt$, hay $g \approx \ln(kt)$. Khoảng cách này không bao giờ ngừng tăng, dù tốc độ tăng là logarit: gấp mười lần số bước chỉ cộng thêm $\ln 10 \approx 2.30$. Sau $10{,}000$ bước, ta kỳ vọng $g \approx \ln 10^5 \approx 11.51$. Ô mã tiếp theo chạy hạ gradient cho cả hai trường hợp không có và có làm mượt nhãn.

<!--en:5b2a77f6-->
Với đích one-hot, khoảng cách logit lần lượt đạt $4.29$, $6.87$, $9.21$ và $11.51$. Xấp xỉ $\ln(kt)$ của ta dự đoán $4.61$, $6.91$, $9.21$ và $11.51$: khoảng cách thực tế ban đầu hơi thấp hơn ước lượng (khi xấp xỉ $k e^{-g}$ còn thô) rồi trùng khít tới hai chữ số thập phân từ mốc $1{,}000$ bước trở đi. Trong lúc đó, mất mát cứ nhích dần xuống dưới mà không bao giờ chạm không. Trong một mạng nơ-ron đủ lớn để khớp tập huấn luyện, hiện tượng trôi không bị chặn này biểu hiện thành các trọng số ngày càng phình to và xác suất dự đoán tiệm cận $1$ trên mọi mẫu huấn luyện, bao gồm cả những mẫu gán sai nhãn. Ngược lại, với $\epsilon = 0.1$, khoảng cách dừng ổn định ở $4.51$ ngay tại bước $100$ và đứng yên ở đó, trong khi mất mát hội tụ về $0.500$.

<!--en:977615e9-->
Quá trình huấn luyện giờ đã có điểm tối ưu hữu hạn, song cần diễn giải mô hình làm mượt nhãn một cách cẩn trọng. Ngay cả khi dự đoán đích đã làm mượt không chút sai số, mất mát huấn luyện của nó vẫn bão hòa tại $H(\mathbf{p}^\epsilon)$ thay vì bằng 0. Hơn nữa, đầu ra của nó không còn là xác suất có điều kiện thực: không lớp nào có thể nhận xác suất vượt quá $1 - \epsilon + \epsilon/k$ (ở đây là $0.91$). Trong thực tế, $\epsilon = 0.1$ là lựa chọn tiêu chuẩn và công thức huấn luyện trong :numref:`sec_training_recipes` sử dụng giá trị này. Bài tập :exref:`ex_mdl-information-theory-label-smoothing` khảo sát tác động của làm mượt nhãn lên logit của các lớp sai.

<!--en:19e6ffa3-->
### Chưng cất tri thức

<!--en:9ca9621d-->
Đích mềm cũng có thể đến từ một mô hình đã huấn luyện khác. *Chưng cất tri thức* :cite:`Hinton.Vinyals.Dean.2015` huấn luyện một mạng *trò* nhỏ gọn bắt chước một mạng *thầy* lớn hơn[, một hướng tiếp cận được áp dụng cho mô hình ngôn ngữ trong :numref:`sec_lm_distillation`]{.content-visible when-profile="staging"}. Thay vì học từ nhãn one-hot, mạng trò học trên toàn bộ phân phối xác suất qua các lớp của mạng thầy. Thực tế là một chữ số viết tay "2" giống chữ số "7" hơn nhiều so với chữ số "0" là thông tin bị nhãn one-hot vứt bỏ; thông tin ấy nằm trong các logit của lớp sai mà mạng thầy xuất ra. (Bài tập :exref:`ex_mdl-information-theory-label-smoothing` hỏi vì sao một mạng thầy được huấn luyện kèm làm mượt nhãn lại truyền lại ít thông tin loại này hơn.)

<!--en:052d96e4-->
Giống như với bất kỳ phân phối đích cố định nào, hàm mất mát đạt cực tiểu khi mạng trò tái tạo đúng phân phối đích, nên phân rã :eqref:`eq_mdl-ce_decomp` không bổ sung điều gì mới ở đây. Điểm thực sự cần giải thích là hệ số tỷ lệ của hàm mất mát, vốn mang một thừa số thoạt nhìn có vẻ tùy tiện.

<!--en:c08a9951-->
Vì đầu ra softmax của một mạng thầy đã huấn luyện tốt gần như là one-hot, xác suất nó gán cho các lớp sai thường quá nhỏ để tạo lực kéo đáng kể lên mạng trò. Do đó trước tiên ta *làm mềm* cả hai phân phối bằng cách chia các logit cho một *nhiệt độ* $\tau > 0$ trước khi đưa qua softmax:

<!--en:a6a1e311-->
Đặt $\tau > 1$ sẽ nén khoảng cách giữa các logit và chuyển dịch khối lượng xác suất sang các lớp sai. Mất mát chưng cất là phân kỳ KL giữa hai phân phối đã làm mềm này, nhân với $\tau^2$:

<!--en:7577611f-->
Mất mát này triệt tiêu khi và chỉ khi mạng trò khớp với mạng thầy đã làm mềm. Để thấy vì sao cần thừa số $\tau^2$, ta lấy đạo hàm của số hạng KL chưa nhân tỷ lệ theo một logit của mạng trò. Chỉ phần entropy chéo $-\sum_j p_j^{(\tau)} \log q_j^{(\tau)}$ phụ thuộc vào mạng trò, và đạo hàm của hàm log-softmax ở nhiệt độ $\tau$ là biểu thức hiệu giữa softmax và đích quen thuộc được nhân tỷ lệ với $1/\tau$:

<!--en:28fdebbc-->
Như vậy mỗi logit của mạng trò được điều chỉnh theo hiệu số giữa xác suất làm mềm của mạng trò và mạng thầy tại lớp đó, chia cho $\tau$.

<!--en:35d18054-->
Ở nhiệt độ cao, hiệu xác suất đó cũng co nhỏ lại. Trừ đi trung bình logit $\bar z$ giữ nguyên giá trị softmax, và khi $\tau$ lớn ta có thể khai triển bậc nhất $e^{(z_j - \bar z)/\tau} \approx 1 + (z_j - \bar z)/\tau$. Vì tổng các độ lệch đã quy tâm $z_j - \bar z$ bằng không, mẫu số của softmax xấp xỉ $k$, cho $\mathrm{softmax}(\mathbf{z}/\tau)_j \approx \tfrac{1}{k}\big(1 + (z_j - \bar z)/\tau\big)$. Hệ quả là $q_j^{(\tau)} - p_j^{(\tau)}$ co lại theo cỡ $1/\tau$, còn gradient chưa nhân tỷ lệ co lại theo cỡ $1/\tau^2$:

<!--en:b5e7b760-->
Nhân hàm mất mát với $\tau^2$ sẽ triệt tiêu sự suy giảm này và giữ cho độ lớn gradient xấp xỉ không đổi khi $\tau$ biến thiên. Tính ổn định đó rất thiết yếu trong thực tế vì mất mát chưng cất hiếm khi được dùng đơn độc: nó thường được cộng với một trọng số cố định vào mất mát entropy chéo tiêu chuẩn trên nhãn cứng. Nếu thiếu thừa số $\tau^2$, việc tinh chỉnh $\tau$ sẽ vô tình làm thay đổi trọng số tương đối giữa hai hàm mất mát. Khi có thừa số này, nhiệt độ chỉ điều khiển mức độ mạng trò nhìn thấy các xác suất nhỏ ở lớp sai của mạng thầy.

<!--en:de80765b-->
Ta hãy kiểm chứng quy luật co giãn này bằng số với logit mạng thầy $(5, 2, -1)$ và logit mạng trò $(3, 3, 0)$. Cả hai vector đều có trung bình bằng $2$, nên $\tau^2$ nhân với gradient sẽ hội tụ về $\tfrac13\big((1, 1, -2) - (3, 0, -3)\big) = (-0.667, 0.333, 0.333)$, có chuẩn bằng $0.816$. Trong ô mã dưới đây, ta dùng vi phân tự động để tính gradient của số hạng KL chưa nhân tỷ lệ qua năm mức nhiệt độ và so sánh chuẩn của nó trước và sau khi nhân với $\tau^2$.

<!--en:b9baa118-->
Khi không có thừa số $\tau^2$, gradient sụp đổ nhanh chóng: chuẩn của nó tụt từ $0.64$ tại $\tau = 1$ xuống $0.0021$ tại $\tau = 20$, nhỏ hơn khoảng ba trăm lần, và lần nhân đôi $\tau$ cuối cùng chia nhỏ chuẩn đi khoảng bốn lần đúng như quy luật $1/\tau^2$ dự đoán. Khi đưa thừa số vào, chuẩn luôn nằm trong khoảng từ $0.64$ đến $0.92$. Nó hơi vượt nhẹ qua giới hạn tiệm cận $0.816$, đạt đỉnh gần $\tau = 5$, rồi hạ chậm dần về giới hạn với tốc độ cỡ $1/\tau$ (vẫn đạt $0.854$ tại $\tau = 20$). Cũng lưu ý rằng tại $\tau = 1$, hàm mất mát rút gọn về phân kỳ KL thông thường, và với một mạng thầy one-hot (có entropy bằng không) nó trở thành mất mát entropy chéo thông thường, nên huấn luyện có giám sát tiêu chuẩn chỉ là một trường hợp riêng.

<!--en:113ca48a-->
## Entropy và phân kỳ KL cho hàm mật độ

<!--en:ca753667-->
Cho đến nay mọi kết cục đều rời rạc và đếm được. Ngược lại, đích hồi quy là một số thực mô tả bằng hàm mật độ xác suất, nên các tổng chuyển thành tích phân. Phân kỳ KL vượt qua bước chuyển này nguyên vẹn, trong khi entropy thì không: entropy liên tục có thể nhận giá trị âm và phụ thuộc vào đơn vị đo của biến số. Hệ quả là mất mát âm log hợp lý của một mô hình liên tục có thể xuống dưới 0, và ngưỡng sàn của nó dịch chuyển mỗi khi ta đổi thang dữ liệu. Thứ còn giữ nguyên ý nghĩa tuyệt đối là phần dư nằm trên ngưỡng sàn, kéo theo hiệu số mất mát giữa bất kỳ hai mô hình nào được đánh giá trên cùng một tập dữ liệu. (Trong lần đọc đầu tiên, bạn có thể bỏ qua ba tiểu mục này và đọc tiếp ở đoạn văn cuối cùng của mục.)

<!--en:b3cc656e-->
### Entropy vi phân

<!--en:e38956d6-->
Đối với biến ngẫu nhiên liên tục $X$ có hàm mật độ $p$, thay tổng trong entropy rời rạc bằng tích phân sẽ cho *entropy vi phân*:

<!--en:88a68453-->
Đây là kỳ vọng của âm log mật độ, mà giá trị mật độ không phải là xác suất: chúng mang đơn vị $1/x$ và dễ dàng vượt quá $1$. Ta dùng chữ $h$ viết thường để phân biệt entropy vi phân với entropy rời rạc $H$, bởi hai đại lượng này cư xử rất khác nhau.

<!--en:e85bb139-->
Ví dụ đơn giản nhất đã cho thấy ngay nguyên nhân. Mật độ đều trên $[0, a]$ bằng $1/a$ trên toàn đoạn, nên $h = -\int_0^a \tfrac1a \log \tfrac1a \,dx = \log a$. Khi $a = \tfrac12$, biểu thức này cho $-\ln 2 \approx -0.693$ nat, một giá trị entropy âm mà không phân phối rời rạc nào có thể có. Tệ hơn nữa, đo cùng một độ dài ấy bằng xentimét thay vì mét sẽ nhân $a$ lên $100$ lần và cộng thêm $\ln 100 \approx 4.61$ nat vào $h$, mặc dù độ bất định bản chất bên dưới không hề thay đổi.

<!--en:463498b7-->
Hiện tượng dịch chuyển tương tự xảy ra dưới bất kỳ phép đổi biến trơn nào. Nếu $y = g(x)$ khả nghịch có đạo hàm $g'$, thì mật độ của $Y$ tại $g(x)$ là $p_X(x)/\lvert g'(x)\rvert$, và do đó

<!--en:16e0f1db-->
Đối với vector ngẫu nhiên $\mathbf{x} \in \mathbb{R}^n$, cả định nghĩa lẫn quy tắc biến đổi này đều giữ nguyên hình thức với tích phân trên $\mathbb{R}^n$ và định thức ma trận Jacobi $\lvert\det \partial g/\partial \mathbf{x}\rvert$ thay cho $\lvert g'\rvert$. Kéo giãn biến số làm tăng entropy vi phân của nó, còn nén biến số lại đẩy entropy xuống thấp không giới hạn. Như ta sẽ thiết lập trong :numref:`subsec_mdl-gaussian-max-entropy`, phân phối Gauss có độ lệch chuẩn $\sigma$ mang entropy vi phân $h = \tfrac12 \log(2\pi e \sigma^2)$, chuyển sang âm ngay khi $\sigma < (2\pi e)^{-1/2} \approx 0.24$.

<!--en:e477902f-->
May mắn là phân kỳ KL không mắc phải tính nhạy cảm với đơn vị đo này. Nếu áp dụng cùng một phép đổi biến cho cả mật độ dữ liệu $p$ lẫn mật độ mô hình $q$, cả hai đều bị chia cho cùng một thừa số Jacobi nên tự triệt tiêu bên trong tỷ số $p/q$. Vì vậy phân kỳ KL bất biến trước mọi phép tái tham số hóa khả nghịch. Chẳng hạn, với hai mật độ đều $p_1$ trên $[0, a_1]$ và $p_2$ trên $[0, a_2]$ thỏa mãn $a_1 \le a_2$, ta có $\int p_1 \log(p_1/p_2)\,dx = \log(a_2/a_1)$: khi $a_1 = \tfrac12$ và $a_2 = 1$, kết quả luôn bằng $\ln 2 \approx 0.693$ nat dù đo bằng mét hay xentimét. Entropy chéo $-\mathbb{E}_P[\log q]$ dùng để huấn luyện mô hình liên tục bị dịch chuyển cùng một hằng số như $h$, và vì hằng số ấy không phụ thuộc vào mô hình nên cả gradient lẫn điểm cực tiểu đều giữ nguyên. Bất cứ khi nào $h(p)$ hữu hạn, phân rã :eqref:`eq_mdl-ce_decomp` vẫn đúng khi thay $H$ bằng $h$, nên hợp lý cực đại cho hàm mật độ vẫn cực tiểu hóa $D_{\textrm{KL}}(p\|q_{\boldsymbol\theta})$ ở cấp độ quần thể.

<!--en:0de1c3a5-->
Cũng cần lưu ý rằng entropy vi phân không đơn thuần là giới hạn của entropy rời rạc khi chia giỏ ngày càng mịn. Hãy chia trục số thực thành các ô có bề rộng $\Delta$ và gọi $X_\Delta$ là biến ghi nhận ô chứa $X$. Với điểm $x_i$ nằm trong ô $i$, $P(X_\Delta = i) \approx p(x_i)\Delta$, và

<!--en:995c2b26-->
bất cứ khi nào $p$ đủ chính quy để tổng Riemann hội tụ về tích phân (chẳng hạn khi $p$ liên tục và cả $p$ lẫn $p \log p$ đều khả tích Riemann). Bản thân entropy rời rạc $H(X_\Delta)$ phân kỳ theo $\log(1/\Delta)$ vì lưới mịn hơn luôn đòi hỏi nhiều câu hỏi có/không hơn, còn $h(X)$ là phần bù hữu hạn còn lại sau khi trừ đi tốc độ tăng đó. Đối với mật độ đều trên $[0, 1]$ với $\Delta = \tfrac18$, cả tám ô có khả năng ngang nhau, nên $H_2(X_\Delta) = 3$ bit và $\log_2 \Delta = -3$, cộng lại bằng $0 = h$. Bài tập :exref:`ex_mdl-information-theory-quantized-entropy` chứng minh giới hạn này và kiểm nghiệm bằng số trên phân phối Gauss.

<!--en:772dd800-->
### Phân kỳ KL giữa các phân phối Gauss

<!--en:29339f9e-->
Khi một mô hình hồi quy dự đoán một số thực kèm theo độ bất định của nó, mô hình thường xuất ra một phân phối Gauss gồm kỳ vọng và phương sai. So sánh mô hình như vậy với dữ liệu, hoặc so sánh hai mô hình Gauss với nhau, đòi hỏi phân kỳ KL giữa hai phân phối Gauss, vốn có công thức dạng đóng rất gọn. Với $P = \mathcal{N}(\mu_1, \sigma_1^2)$ và $Q = \mathcal{N}(\mu_2, \sigma_2^2)$,

<!--en:44fe2e47-->
Công thức trên kết hợp log tỷ số giữa hai độ lệch chuẩn với phương sai và bình phương sai số kỳ vọng của $P$, cả hai đều được đo tương đối theo phương sai $\sigma_2^2$ của mô hình. Đúng như bất đẳng thức Gibbs đảm bảo, đại lượng này không âm và chỉ triệt tiêu khi $\mu_1 = \mu_2$ và $\sigma_1 = \sigma_2$. Nó cũng thể hiện rõ tính bất đối xứng vì $\sigma_1$ và $\sigma_2$ đi vào biểu thức theo hai cách khác nhau. Bài tập :exref:`ex_mdl-information-theory-gaussian-kl` thiết lập trực tiếp biểu thức này từ định nghĩa.

<!--en:1472a758-->
Hãy bắt đầu từ trường hợp đơn giản nhất: độ dịch kỳ vọng bằng một đơn vị với phương sai bằng nhau, $P = \mathcal{N}(0, 1)$ và $Q = \mathcal{N}(1, 1)$. Khi đó công thức rút gọn về $(\mu_1 - \mu_2)^2/(2\sigma^2) = \tfrac12$ nat theo cả hai chiều. Giờ hãy để hai phương sai khác nhau: lấy $P = \mathcal{N}(0, 1)$ và $Q = \mathcal{N}(0, 4)$, tức $\sigma_2 = 2$. Thay số vào cho $D_{\textrm{KL}}(P\|Q) = \ln 2 + \tfrac18 - \tfrac12 \approx 0.318$ nat, trong khi chiều ngược lại cho $D_{\textrm{KL}}(Q\|P) = -\ln 2 + 2 - \tfrac12 \approx 0.807$ nat, lớn hơn gấp hơn $2.5$ lần.

<!--en:91cb02d2-->
:numref:`fig_mdl-kl-integrand` cho thấy từng phần phân kỳ bắt nguồn từ đâu. Ở cả hai chiều, hàm dưới dấu tích phân đổi dấu tại $|x| = (8 \ln 2/3)^{1/2} \approx 1.36$, nơi hai đường mật độ cắt nhau. Trong phần (a), mô hình rộng giải thích dữ liệu hẹp: nó bất ngờ quá mức ở vùng lõi ($|x| < 1.36$, đóng góp $+0.424$) và hơi ít bất ngờ hơn sự thật ở hai đuôi (đóng góp $-0.106$). Trong phần (b), mô hình hẹp phải giải thích dữ liệu rộng: vùng lõi đóng góp $-0.240$, trong khi hai đuôi, nơi mô hình hẹp gán xác suất cực nhỏ cho các kết cục thực sự xuất hiện, đóng góp tới $+1.046$.

<!--en:746d7dbb-->
![Nguồn gốc phân kỳ KL giữa $\mathcal{N}(0,1)$ và $\mathcal{N}(0,4)$. (a) Phân phối hẹp mô tả bằng mô hình rộng: vùng lõi dương và hai đuôi âm nhẹ cộng lại bằng $0.318$ nat. (b) Phân phối rộng mô tả bằng mô hình hẹp: hai đuôi, nơi mô hình hẹp gán xác suất rất nhỏ, đóng góp $1.05$ nat so với $-0.24$ ở vùng lõi, cho tổng cộng $0.807$. Hàm đổi dấu tại $|x| = 1.36$ ở cả hai chiều.](../img/mdl-it-kl-integrand.svg)

<!--en:ae0a3365-->
Mô hình hẹp bất ngờ trước dữ liệu rộng hơn rất nhiều so với mức bất ngờ của mô hình rộng trước dữ liệu hẹp. Nhìn chung, phân kỳ KL phạt rất nặng mỗi khi xuất hiện kết cục mà mô hình gần như đã loại trừ, nhưng lại phạt nhẹ khi mô hình chỉ dàn trải thêm xác suất sang những vùng không có dữ liệu. Tính bất đối xứng này mang ý nghĩa gì khi khớp mô hình sinh theo chiều này hay chiều ngược lại chính là chủ đề của :numref:`sec_mdl-fwd-vs-rev-kl`.

<!--en:843e8264-->
Định nghĩa trên cũng gợi mở cách tổng quát để ước lượng phân kỳ KL khi không có công thức dạng đóng: rút mẫu từ $P$ rồi lấy trung bình $\log p(x) - \log q(x)$. Vì về sau ta sẽ dựa vào các ước lượng từ mẫu, rất đáng kiểm tra độ chính xác của chúng ngay trên cặp phân phối Gauss này. Ô mã tiếp theo lập trình cả công thức dạng đóng lẫn ước lượng Monte Carlo kèm sai số chuẩn của nó.

<!--en:757f5f39-->
Với trường hợp dịch kỳ vọng, ta có thể dự đoán trước độ chính xác của bộ ước lượng. Log tỷ số là $\log p(x) - \log q(x) = \tfrac12 - x$, có phương sai bằng $1$ dưới $P$, nên trung bình của $n = 2 \cdot 10^5$ mẫu có sai số chuẩn $1/\sqrt{n} = 0.0022$.

<!--en:30101f12-->
Tuy nhiên, với cặp phân phối khác phương sai, độ khó ước lượng ở hai chiều không hề ngang nhau. Sai khác về dấu, cả hai đều lấy trung bình cùng một hàm là $\ln 2 - \tfrac38 x^2$, nhưng một chiều lấy mẫu từ phân phối Gauss hẹp còn chiều kia lấy mẫu từ phân phối Gauss rộng, nơi $x^2$ biến động mạnh gấp bốn lần. Hãy ước lượng cả ba phân kỳ để kiểm chứng.

<!--en:b2eb0f54-->
Các sai số chuẩn lần lượt thu được là $0.0022$, $0.0012$ và $0.0047$, và mọi ước lượng đều nằm trong phạm vi vài lần sai số chuẩn quanh giá trị dạng đóng. Hãy để ý rằng chiều lấy mẫu từ phân phối Gauss rộng nhiễu gấp bốn lần so với chiều ngược lại, nghĩa là cần số lượng mẫu gấp mười sáu lần để đạt cùng độ chính xác. Phần (b) của :numref:`fig_mdl-kl-integrand` giải thích lý do: phần lớn phân kỳ này đến từ hai đuôi, nơi log tỷ số lớn mà mẫu lại thưa thớt. Chúng ta sẽ gặp lại đúng khó khăn lấy mẫu này ở quy mô lớn hơn nhiều trong :numref:`sec_mdl-mi-estimation`.

<!--en:4b8f970a-->
### Entropy cực đại và phân phối Gauss

<!--en:e4c863ce-->
Trên tập hữu hạn, phân phối đều cực đại hóa độ bất định. Hàm mật độ nào trên trục số thực đóng vai trò tương tự? Nếu không đặt ràng buộc nào thì không có mật độ nào cả: không hàm mật độ nào có thể phân phối đều trên toàn bộ $\mathbb{R}$, và việc kéo giãn mật độ sẽ đẩy entropy vi phân tăng lên vô hạn. Thay vào đó, giả sử ta cố định hai mômen mà một mô hình Gauss báo cáo là kỳ vọng $\mu$ và phương sai $\sigma^2$. Trong tất cả các hàm mật độ có cùng hai mômen ấy, phân phối Gauss có entropy vi phân lớn nhất. Theo đúng nghĩa chính xác này, mô hình nhiễu Gauss đưa ra ít giả định nhất: nó chỉ cam kết về kỳ vọng cùng phương sai và không áp đặt thêm bất cứ điều gì khác.

<!--en:bc1a80ec-->
Chứng minh song hành với lập luận một dòng cho cận đều của chúng ta, chỉ thêm một điểm tinh tế duy nhất. Ở trường hợp rời rạc, $-\log u(x) = \log k$ là hằng số trên mọi kết cục, nên mọi phân phối $P$ đều có cùng entropy chéo $\log k$ đối với mô hình đều. Ở đây, gọi $\varphi$ là hàm mật độ Gauss có kỳ vọng $\mu$ và phương sai $\sigma^2$. Lượng tin bất ngờ $-\log \varphi(x) = \tfrac{1}{2}\log(2\pi\sigma^2) + \tfrac{(x-\mu)^2}{2\sigma^2}$ không còn là hằng số, nhưng là một hàm bậc hai theo $x$, mà kỳ vọng của hàm bậc hai chỉ phụ thuộc vào $P$ thông qua đúng hai mômen đã cố định. Với mọi mật độ $P$ có kỳ vọng $\mu$ và phương sai $\sigma^2$,

<!--en:5046add7-->
Đáng chú ý là entropy chéo đối với $\varphi$ không phụ thuộc vào việc mật độ $P$ nào trong họ đó đã sinh ra dữ liệu. Đặt $P = \varphi$ giúp rút gọn entropy chéo về entropy, nên hằng số này chính là entropy vi phân của bản thân phân phối Gauss, tức công thức dạng đóng mà ta đã trích dẫn trước đó. Với bất kỳ mật độ $P$ nào khác có cùng hai mômen, phân rã :eqref:`eq_mdl-ce_decomp` (thay $H$ bằng $h$) cùng bất đẳng thức Gibbs cho ta

<!--en:13244b51-->
dấu bằng xảy ra khi và chỉ khi $P = \mathcal{N}(\mu, \sigma^2)$. (Nếu $h(P) = -\infty$, bất đẳng thức hiển nhiên đúng.) Khoảng chênh trong cận này là $D_{\textrm{KL}}(P\|\varphi)$ cũng mang ý nghĩa trực tiếp: đó là phần mất mát dư mà mô hình Gauss tốt nhất có thể phải chịu khi dữ liệu thực không tuân theo phân phối Gauss (Bài tập :exref:`ex_mdl-information-theory-gaussian-excess`).

<!--en:fdf340d7-->
Phân phối đều và phân phối Gauss là hai trường hợp cụ thể của cùng một nguyên lý chung. Bất cứ khi nào lượng tin bất ngờ của một mật độ ứng viên có kỳ vọng bằng cùng một hằng số dưới mọi phân phối thỏa mãn các ràng buộc, mật độ ứng viên đó sẽ cực đại hóa entropy trong toàn bộ lớp phân phối ấy. :numref:`subsec_mdl-max-entropy-derivation` thiết lập kết quả này ở dạng tổng quát hoàn toàn cho các ràng buộc trên kỳ vọng của những thống kê tùy ý, nơi các phân phối đạt cực đại tạo thành một họ mũ. Phân phối hình học trên tập các số nguyên không âm $\{0, 1, 2, \ldots\}$ là ví dụ thứ ba: lượng tin bất ngờ của nó là hàm affine theo kết cục, nên nó cực đại hóa entropy trong mọi phân phối trên các số nguyên không âm có kỳ vọng cho trước.

<!--en:e665849e-->
Hãy lùi lại một bước để nhìn những vấn đề còn bỏ ngỏ. Ở phần trước, mô hình rời rạc $Q'$ gán xác suất bằng 0 cho một kết cục thực sự xuất hiện khiến phân kỳ KL của nó bằng vô cùng; phân phối Gauss hẹp trong :numref:`fig_mdl-kl-integrand` cũng tiến gần tới tình trạng ấy khi tích lũy phần lớn phân kỳ ở hai đuôi mà nó gần như đã loại bỏ. Một mô hình sinh ánh xạ vài số ngẫu nhiên thành một bức ảnh sẽ đặt toàn bộ khối lượng xác suất lên một mặt mỏng bên trong không gian điểm ảnh. Nếu dữ liệu thực không nằm đúng trên mặt đó, phân kỳ KL sẽ bằng vô cùng bất kể mặt ấy đi sát ngay cạnh dữ liệu hay nằm cách xa hàng dặm. :numref:`sec_mdl-divergences-distances` chỉ ra rằng mọi phân kỳ xây dựng từ tỷ số mật độ $p/q$ đều mắc chung chứng mù khoảng cách này, và :numref:`sec_mdl-test-functions-transport` phát triển các thước đo so sánh vẫn phân biệt được gần với xa. Một câu hỏi thứ hai thậm chí còn nằm ngay trước mắt. Trước đó ta đã đếm số câu hỏi có/không và đọc chúng như các từ mã nhị phân, nhưng mới chỉ xét nguồn lũy thừa nhị phân có lượng tin bất ngờ là số nguyên bit. :numref:`sec_mdl-coding-compression` xây dựng bộ mã cho các nguồn tùy ý và đặt câu hỏi một bộ nén thực tế có thể tiến sát tới entropy đến mức nào.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:5e2d16a0-->
Mất mát entropy chéo đo lượng tin bất ngờ trung bình của mô hình trên dữ liệu. Nó phân rã thành entropy của dữ liệu, phần không mô hình nào có thể hạ thấp, cộng với phân kỳ KL từ dữ liệu sang mô hình, phần không bao giờ âm theo bất đẳng thức Gibbs và chỉ triệt tiêu tại đúng phân phối thực. Do đó mọi giá trị mất mát đều phải được đánh giá đối chiếu với ngưỡng sàn bất khả quy của nó là entropy có điều kiện của nhãn khi biết đầu vào; trên dữ liệu mới, chỉ các xác suất có điều kiện thực mới chạm tới ngưỡng sàn này. Ngưỡng sàn ấy bằng không khi đầu vào xác định duy nhất nhãn, và bằng $H_b(\rho) + \rho \log(k-1)$ dưới nhiễu nhãn đối xứng ở tỷ lệ $\rho$.

<!--en:638f85df-->
Tính theo bit, entropy của một nguồn hữu hạn bằng số câu hỏi có/không trung bình cần thiết để xác định kết cục (sai khác không quá một câu hỏi) và tối đa bằng $\log_2 k$ cho $k$ kết cục. Làm mềm nhãn đích sẽ dịch chuyển điểm tối ưu: làm mượt nhãn tạo ra khoảng cách logit tối ưu hữu hạn kèm ngưỡng sàn mất mát dương, trong khi chưng cất tri thức khớp theo mạng thầy đã làm mềm với thừa số $\tau^2$ giữ cho quy mô gradient ổn định khi nhiệt độ thay đổi. Đối với các hàm mật độ liên tục, entropy vi phân có thể âm và dịch chuyển theo đơn vị đo, trong khi cả phân kỳ KL lẫn điểm cực tiểu hóa của entropy chéo vẫn hoàn toàn bất biến.

<!--en:2294243a-->
## Bài tập

<!--en:fe1ed2af-->
1. **Tính duy nhất của lượng tin riêng.** ● Hãy chỉ ra rằng lượng tin riêng là duy nhất sai khác một hệ số tỷ lệ: nếu hàm nghịch biến ngặt $I(p)$ trên $(0, 1]$ thỏa mãn $I(1) = 0$ và $I(p_1 p_2) = I(p_1) + I(p_2)$ với mọi $p_1, p_2 \in (0, 1]$, thì $I(p) = -c \log p$ với hằng số $c > 0$ nào đó. Hãy làm việc với hàm $g(t) = I(e^{-t})$ cho $t \geq 0$.
   :exlabel:`ex_mdl-information-theory-show-that-self-information`

<!--en:d24c9049-->
1. [code] **Ngưỡng sàn nhiễu nhãn.** Nhãn trên $k$ lớp là chính xác với xác suất $1-\rho$, còn trong trường hợp ngược lại được chọn đều trên $k-1$ lớp còn lại một cách độc lập với đầu vào.
    1. Giả sử nhãn sạch là hàm của đầu vào. Hãy chỉ ra rằng entropy chéo quần thể của mọi bộ phân loại đều lớn hơn hoặc bằng $H_b(\rho) + \rho\log(k-1)$, dự đoán tối ưu chính là phân phối có điều kiện nhiễu, và độ chính xác tối ưu bằng $1-\rho$ bất cứ khi nào $1 - \rho > \rho/(k-1)$.
    1. Hãy tính ngưỡng sàn này cho $k = 10$ và $\rho = 0.05, 0.1, 0.2$.
    1. Một đồng nghiệp báo cáo mất mát kiểm định là $0.40$ nat trên một tập dữ liệu 10 lớp đã biết có $10\%$ nhiễu loại này ở mọi tập con. Hãy liệt kê các cách giải thích khả dĩ, đồng thời cho biết ngưỡng sàn loại trừ được cách giải thích nào và không loại trừ được cách nào.
    1. Hãy huấn luyện mô hình hồi quy softmax của :numref:`sec_softmax_scratch` trên Fashion-MNIST với $10\%$ nhãn huấn luyện và nhãn kiểm tra bị lật theo cách này. Hãy so sánh mất mát kiểm tra với $0.545$ và độ chính xác kiểm tra với $90\%$. Khoảng cách chênh lệch là rất lớn. Fashion-MNIST vi phạm giả định nào của câu (a), lỗi nội tại của bản thân mô hình tuyến tính cộng thêm phần gì, và bạn có thể ước lượng ngưỡng sàn thực sự áp dụng ở đây bằng cách nào?
   :exlabel:`ex_mdl-information-theory-label-noise-floor`

<!--en:89192a16-->
1. **Các quy tắc chấm điểm khác.** Một quy tắc chấm điểm $S(\mathbf{q}, y)$ là hợp thức ngặt nếu mức phạt kỳ vọng $\mathbb{E}_{y \sim \mathbf{p}}[S(\mathbf{q}, y)]$ đạt cực tiểu duy nhất tại $\mathbf{q} = \mathbf{p}$. Với điểm số log, tính chất này chính là bất đẳng thức Gibbs.
    1. Hãy chỉ ra rằng điểm số Brier kỳ vọng với $S(\mathbf{q}, y) = \sum_j (q_j - \mathbf{1}(j = y))^2$ vượt quá điểm số Brier kỳ vọng của báo cáo trung thực đúng một lượng $\|\mathbf{q} - \mathbf{p}\|^2$, từ đó suy ra điểm số Brier là hợp thức ngặt :cite:`Gneiting.Raftery.2007`.
    1. Điểm số tuyến tính $S(\mathbf{q}, y) = -q_y$ thưởng trực tiếp xác suất đặt vào lớp quan sát được. Báo cáo nào cực tiểu hóa mức phạt kỳ vọng của nó? Điểm số tuyến tính có hợp thức không? Một bộ phân loại huấn luyện bằng điểm số này sẽ báo cáo gì cho một đầu vào có nhãn là lớp $1$ với xác suất $0.6$ và lớp $2$ với xác suất $0.4$?
   :exlabel:`ex_mdl-information-theory-scoring-rule-is-strictly`

<!--en:67265319-->
1. **Làm mượt nhãn trên các đầu vào nhập nhằng.** ● Làm mượt nhãn huấn luyện mô hình với đích :eqref:`eq_mdl-label-smoothing-target`.
    1. Trong phân phối huấn luyện, đầu vào $\mathbf{x}$ mang nhãn $y$ với xác suất $p(y \mid \mathbf{x})$. Hãy chỉ ra rằng mất mát làm mượt kỳ vọng tại đầu vào này đạt cực tiểu tại $\mathbf{q}^*(\cdot \mid \mathbf{x}) = (1 - \epsilon)\,
       p(\cdot \mid \mathbf{x}) + \tfrac{\epsilon}{k}\mathbf{1}$. Làm thế nào để khôi phục $p(\cdot \mid \mathbf{x})$ từ $\mathbf{q}^*$? Xác suất lớn nhất mà nghiệm cực tiểu này có thể gán cho một lớp là bao nhiêu?
    1. Với một mẫu có vector logit $\mathbf{z}$ và $\mathbf{q} = \mathrm{softmax}(\mathbf{z})$, gradient của $\textrm{CE}(\mathbf{p}^\epsilon, \mathbf{q})$ theo $z_j$ là $q_j - p^\epsilon_j$. Với $\epsilon > 0$, hãy chỉ ra rằng tất cả các logit của lớp sai đều bằng nhau tại mọi điểm dừng.
    1. Với đích one-hot ($\epsilon = 0$), gradient theo một logit của lớp sai là $q_j$ và hàm mất mát không có điểm dừng. Hãy chỉ ra rằng hạ gradient trên các logit của một mẫu đơn lẻ vẫn thu hẹp khoảng cách giữa hai logit của lớp sai, và giải thích vì sao sự thu hẹp này chững lại khi $q_y \to 1$. Trong mạng nơ-ron, logit của mọi mẫu đều được tính từ các đặc trưng dùng chung. Do đó những khác biệt nào giữa các logit của lớp sai có thể tồn tại sau quá trình huấn luyện với $\epsilon = 0$? Vì sao huấn luyện với $\epsilon > 0$ lại xóa bỏ chúng?
    1. :citet:`Muller.Kornblith.Hinton.2019` nhận thấy các mạng thầy được huấn luyện với làm mượt nhãn tạo ra mạng trò kém hơn dưới mất mát chưng cất :eqref:`eq_mdl-distill-loss`. Hãy giải thích quan sát này từ kết quả của câu (b) và câu (c).
   :exlabel:`ex_mdl-information-theory-label-smoothing`

<!--en:720a9793-->
1. [code] **Chưng cất ở nhiệt độ cao.** ● :citet:`Hinton.Vinyals.Dean.2015` nêu trong Mục 2.1 của họ rằng ở nhiệt độ cao, chưng cất tri thức rút gọn về bài toán khớp các logit có trung bình bằng không theo sai số bình phương.
    1. Đặt $q_j = p_j(1 + u_j)$ sao cho $\sum_j p_j u_j = 0$, rồi khai triển $D_{\textrm{KL}}(\mathbf{p} \| \mathbf{q}) = -\sum_j p_j \log(1 + u_j)$ đến bậc hai để thu được

       $$
       D_{\textrm{KL}}(\mathbf{p} \| \mathbf{q}) =
       \frac{1}{2}\sum_j \frac{(q_j - p_j)^2}{p_j}
       + O\big(\|\mathbf{q} - \mathbf{p}\|^3\big).
       $$

       Hãy kết hợp khai triển này với xấp xỉ $\mathrm{softmax}(\mathbf{z}/\tau)$ khi $\tau$ lớn trong :numref:`subsec_mdl-distillation` để chỉ ra rằng khi $\tau \to \infty$,

       $$
       \tau^2 D_{\textrm{KL}}\big(\mathbf{p}^{(\tau)} \,\|\, \mathbf{q}^{(\tau)}\big)
       \to \frac{1}{2k} \sum_{j=1}^k
       \Big(\big(z^{\textrm{stu}}_j - \bar z^{\textrm{stu}}\big)
       - \big(z^{\textrm{tea}}_j - \bar z^{\textrm{tea}}\big)\Big)^2.
       $$

    1. Hãy tính $\tau^2 D_{\textrm{KL}}(\mathbf{p}^{(\tau)} \| \mathbf{q}^{(\tau)})$ tại $\tau = 1, 2, 5, 10, 100$ với các logit `z_tea` $= (5, 2, -1)$ và `z_stu` $= (3, 3, 0)$ của :numref:`subsec_mdl-distillation`, rồi so sánh với giá trị giới hạn.
    1. Ở nhiệt độ thấp, những logit nào của mạng thầy hầu như không ảnh hưởng tới hàm mất mát? :citet:`Hinton.Vinyals.Dean.2015` lập luận rằng điều này vừa có thể là ưu điểm vừa có thể là nhược điểm. Hãy nêu một lập luận cho mỗi phía dựa trên tác động của chính quá trình huấn luyện entropy chéo của mạng thầy lên các logit đó.
   :exlabel:`ex_mdl-information-theory-distillation-high-temperature`

<!--en:bd46fede-->
1. [code] **Entropy lượng tử hóa so với entropy vi phân.** Giả sử $X$ có mật độ $p$, và $X_\Delta$ ghi nhận ô $[i\Delta, (i+1)\Delta)$ chứa $X$.
    1. Hãy chỉ ra rằng $H(X_\Delta) + \log \Delta \to h(X)$ khi $\Delta \to 0$ nếu $p$ liên tục và cả $p$ lẫn $p \log p$ đều khả tích Riemann. Hãy viết $P(X_\Delta = i) = p(x_i)\Delta$ với một điểm $x_i$ nào đó trong ô theo định lý giá trị trung bình cho tích phân.
    1. Hãy kiểm tra giới hạn bằng tay cho mật độ đều trên $[0, 1]$ với $\Delta = \tfrac18$. Điều gì xảy ra nếu bề rộng ô không chia hết $1$, chẳng hạn $\Delta = 0.3$?
    1. Hãy tính bằng số $H(X_\Delta) + \log \Delta$ cho $X \sim \mathcal{N}(0, 1)$ với $\Delta = 0.5, 0.1, 0.01$, sử dụng hàm phân phối tích lũy Gauss để tính xác suất từng ô, rồi so sánh với $h = \tfrac12\log(2\pi e) \approx 1.4189$ nat. (Tại $\Delta = 0.5$ bạn sẽ thu được $1.4292$.)
    1. Vì sao bản thân $H(X_\Delta)$ lại phân kỳ khi $\Delta \to 0$? Một đích hồi quy được chia giỏ vào các ô có bề rộng $\Delta$ và được dự đoán bằng bộ phân loại softmax. Mất mát của nó ở trường hợp tốt nhất tiệm cận đại lượng nào, và phải cộng thêm số hạng nào vào trước khi có thể đem so sánh với âm log mật độ của một mô hình liên tục?
   :exlabel:`ex_mdl-information-theory-quantized-entropy`

<!--en:9851aa0d-->
1. **Phân kỳ KL giữa hai phân phối Gauss.** Cho $P = \mathcal{N}(\mu_1, \sigma_1^2)$.
    1. Hãy thiết lập công thức dạng đóng :eqref:`eq_mdl-gaussian_kl` bằng cách viết tường minh $\mathbb{E}_{x\sim P}[\log p(x) - \log q(x)]$ và sử dụng $\mathbb{E}_{x \sim P}[x] = \mu_1$ cùng $\mathbb{E}_{x\sim P}[(x-\mu_1)^2] = \sigma_1^2$.
    1. Giả sử $Q$ có kỳ vọng $\mu_1 + \delta$ và độ lệch chuẩn $\sigma_1 e^{\eta}$. Hãy khai triển cả $D_{\textrm{KL}}(P\|Q)$ lẫn $D_{\textrm{KL}}(Q\|P)$ đến bậc hai theo $\delta$ và $\eta$. Hai chiều bắt đầu khác nhau từ bậc nào?
    1. Hãy tính giá trị xấp xỉ bậc hai cho $P = \mathcal{N}(0, 1)$ và $Q = \mathcal{N}(0, 4)$, rồi đối chiếu với hai giá trị chính xác $0.318$ và $0.807$ nat của hai chiều.
   :exlabel:`ex_mdl-information-theory-gaussian-kl`

<!--en:ad8edede-->
1. **Mất mát dư của mô hình Gauss.** Một mô hình hồi quy báo cáo phân phối Gauss $\mathcal{N}(m, s^2)$ cho một đích có mật độ $P$ mang kỳ vọng $\mu$, phương sai $\sigma^2$ và entropy vi phân hữu hạn.
    1. Hãy chỉ ra rằng $\textrm{CE}(P, \mathcal{N}(m, s^2))$ đạt nhỏ nhất tại $m = \mu$ và $s^2 = \sigma^2$, đồng thời mô hình Gauss tốt nhất này vượt quá ngưỡng sàn $h(P)$ một lượng $D_{\textrm{KL}}(P\|\varphi) = h(\varphi) - h(P)$, trong đó $\varphi$ là hàm mật độ của $\mathcal{N}(\mu, \sigma^2)$.
    1. Hãy tính phần mất mát dư cho mật độ đều trên $[0, a]$ có phương sai $a^2/12$, và cho mật độ Laplace $\tfrac{1}{2b} e^{-|x|/b}$ có phương sai $2b^2$ cùng entropy vi phân $1 + \log(2b)$. (Bạn sẽ thu được xấp xỉ $0.176$ và $0.072$ nat.)
    1. Không đáp số nào trong hai đáp số trên phụ thuộc vào tham số thang đo $a$ hay $b$. Hãy giải thích vì sao mà không cần tính toán, dựa trên nội dung của :numref:`subsec_mdl-differential-entropy` về phép đổi đơn vị đo.
    1. Phân phối Gauss có entropy lớn nhất ứng với phương sai cho trước nên không mật độ nào có ngưỡng sàn cao hơn. Liệu có tồn tại mức mất mát dư lớn nhất hay không? Hãy xét các mật độ tập trung gần hai điểm $\mu \pm \sigma$. Câu trả lời của bạn nói lên điều gì khi dùng mô hình Gauss cho một đích có hai đỉnh tách biệt rõ rệt?
   :exlabel:`ex_mdl-information-theory-gaussian-excess`

<!--en:0846e3a3-->
[Thảo luận](https://d2l.discourse.group/t/1104)

<!--en:231af68f-->
Entropy, entropy chéo và phân kỳ KL<br>**lượng tin riêng · entropy Shannon · bất đẳng thức Gibbs · mất mát bất khả quy · làm mượt nhãn · chưng cất tri thức**

<!--en:2747c0b4-->
::: {.slide title="Các con số trên đường cong mất mát thực sự có ý nghĩa gì?"}

<!--en:d0ab186a-->
[Động lực và câu hỏi cốt lõi]{.kicker}

<!--en:bf6b1c51-->
- **Đường cơ sở 10 lớp chưa huấn luyện ($\ln 10 \approx 2.30$ nat):** Đoán đều ($q_j = 1/10$) chịu mức bất ngờ $2.30$ nat trên mỗi mẫu.

<!--en:31b00edb-->
- **Ngưỡng sàn nhãn sạch so với nhãn nhiễu ($0$ so với $0.545$ nat):** Nhãn tất định sạch có ngưỡng sàn bằng $0$, trong khi $10\%$ nhiễu nhãn đối xứng tạo ra ngưỡng sàn bất khả quy $H(Y \mid X) = 0.545$ nat.

<!--en:b1547b3b-->
- **Chẩn đoán vùng đi ngang:** Bão hòa ở mức $0.60$ nat là kém trên nhãn sạch, nhưng lại nằm sát mức tối ưu Bayes trong phạm vi $0.055$ nat dưới $10\%$ nhiễu nhãn.

<!--en:214ee31a-->
::: {.slide title="Lượng tin riêng lượng hóa độ bất ngờ của biến cố"}

<!--en:ea40a500-->
[Lượng tin riêng]{.kicker}

<!--en:153b9b66-->
Ta thu được bao nhiêu thông tin khi quan sát một kết cục $x$ có xác suất $p(x)$?

<!--en:352711ee-->
- **Ba yêu cầu của Shannon:**
  1. Biến cố chắc chắn ($p = 1$) không gây bất ngờ: $I(1) = 0$.
  2. Biến cố hiếm hơn gây bất ngờ lớn hơn ngặt: $I(p)$ giảm dần theo $p$.
  3. Các biến cố độc lập có độ bất ngờ cộng tính: $I(p_1 p_2) = I(p_1) + I(p_2)$.

<!--en:7b8c6f2f-->
- **Nghiệm toán học duy nhất:** Sai khác một hệ số tỷ lệ (cơ số logarit), hàm duy nhất thỏa mãn các tiên đề trên là **lượng tin riêng** (hay *lượng tin bất ngờ*):
  $$I(x) = -\log p(x)$$

<!--en:c4e40c65-->
- **Đơn vị đo:** Cơ số $e$ đo thông tin bằng **nat**; cơ số $2$ đo bằng **bit** ($1\text{ bit} = \ln 2 \approx 0.693\text{ nats}$).

<!--en:4982250d-->
::: {.slide title="Tính lượng tin bất ngờ qua nhiều quy mô: 52! lá bài"}

<!--en:76cb8e63-->
[Lượng tin riêng trong thực tế]{.kicker}

<!--en:8af76847-->
Lượng tin bất ngờ co giãn theo hàm logarit từ một lần tung đồng xu đơn lẻ đến các không gian tổ hợp khổng lồ mà không bị tràn số:

<!--en:78135b6e-->
| Quan sát từ bộ bài đã xáo | Xác suất $p(x)$ | Lượng tin bất ngờ theo nat ($-\ln p$) | Lượng tin bất ngờ theo bit ($-\log_2 p$) |

<!--en:ea9e5a05-->
| "Tôi thấy một lá bài" (biến cố chắc chắn) | $1$ | $0.00$ | $0.00$ |

<!--en:1bf22cbf-->
| "Tôi thấy một lá cơ" (1 trong 4 chất) | $1/4$ | $\ln 4 \approx 1.39$ | $2.00$ |

<!--en:6a4cd7d0-->
| "Đó là lá ba bích" (1 trong 52 lá) | $1/52$ | $\ln 52 \approx 3.95$ | $5.70$ |

<!--en:26a23c69-->
| Thứ tự đầy đủ của toàn bộ cỗ bài 52 lá | $1/52!$ | $\ln \Gamma(53) \approx 156.36$ | $225.58$ |

<!--en:b46e4dba-->
::: {.slide title="Entropy Shannon là kỳ vọng của lượng tin riêng"}

<!--en:423e0ace-->
[Entropy rời rạc]{.kicker}

<!--en:6b02d1b8-->
Với biến ngẫu nhiên rời rạc $X \sim P$ có các xác suất $p_i$, **entropy Shannon** là lượng tin bất ngờ kỳ vọng:

<!--en:269bc5a8-->
- **Quy tắc xác suất không ($0\log 0 = 0$):** Các biến cố bất khả không đóng góp vào độ bất ngờ kỳ vọng.

<!--en:15ad163d-->
- **Miền giá trị và tính bất biến:** $0 \le H(P) \le \log k$ (bằng $0$ khi và chỉ khi tất định, bằng $\log k$ khi và chỉ khi phân phối đều), chỉ phụ thuộc vào $\mathbf{p}$ chứ không bao giờ phụ thuộc vào giá trị số của kết cục.

<!--en:c92fdd5a-->
::: {.slide title="Ý nghĩa vận hành: số câu hỏi có/không tối ưu"}

<!--en:b6e6576d-->
[Entropy và mã nhị phân]{.kicker}

<!--en:3ba89a05-->
Trên tập hữu hạn, $H_2(P)$ tính theo bit đếm số câu hỏi có/không trung bình mà chiến lược tối ưu cần dùng để xác định một kết cục:

<!--en:1c681f23-->
- **Nguồn lũy thừa nhị phân:** Xét $P = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$ trên bốn ký hiệu $\{a, b, c, d\}$, có lượng tin bất ngờ lần lượt là $(1, 2, 3, 3)$ bit.

<!--en:7f743b89-->
- **Chiến lược đặt câu hỏi thích nghi:** Hỏi *"Đó có phải $a$ không?"* trước tiên (kết thúc trò chơi trong $50\%$ số lần chỉ sau $1$ câu hỏi), tiếp theo hỏi *"Đó có phải $b$ không?"*, rồi *"Đó có phải $c$ không?"* (sinh ra các từ mã `1`, `01`, `001`, `000`):
  $$\mathbb{E}[\text{questions}] = \tfrac12 \cdot 1 + \tfrac14 \cdot 2 + \tfrac18 \cdot 3 + \tfrac18 \cdot 3 = 1.75\text{ bits} = H_2(P)$$

<!--en:fbbbc818-->
::: {.slide title="Entropy đồng thời, entropy có điều kiện, quy tắc dây chuyền"}

<!--en:a3dae932-->
[Cặp biến và chuỗi]{.kicker}

<!--en:e267c4e6-->
Vì $\log p(x, y) = \log p(x) + \log p(y \mid x)$, lấy kỳ vọng sẽ phân rã độ bất định đồng thời theo phép cộng:

<!--en:17e36b1d-->
- **Quy tắc dây chuyền cho chuỗi tự hồi quy:** $H(X_1, \ldots, X_n) = \sum_{i=1}^n H(X_i \mid X_{<i})$.

<!--en:89cf9a72-->
- **Kiểm tra trên nguồn lũy thừa nhị phân:** Câu hỏi *"Đó có phải $a$ không?"* dùng $H_2(X) = 1.00$ bit và để lại $H_2(Y \mid X) = \tfrac12(0) + \tfrac12(1.5) = 0.75$ bit, tổng cộng là $1.75$ bit.

<!--en:3184a07a-->
::: {.slide title="Entropy nhị phân và cận trên phân phối đều"}

<!--en:f9b6fa37-->
[Entropy rời rạc cực đại]{.kicker}

<!--en:d9f7276e-->
Một biến ngẫu nhiên rời rạc trên $k$ kết cục có thể bất định tối đa đến mức nào?

<!--en:b446d1c2-->
- **Hàm entropy nhị phân:** Với đồng xu Bernoulli có xác suất mặt ngửa $p \in [0, 1]$:
  $$H_b(p) = -p \log p - (1-p)\log(1-p)$$

<!--en:a7152e61-->
- **Tính lõm ngặt và điểm cực đại:** $H_b(p)$ triệt tiêu tại hai đầu mút tất định $p \in \{0, 1\}$ và đạt cực đại duy nhất tại đồng xu cân bằng $p = \tfrac12$, nơi $H_b(\tfrac12) = \ln 2 \approx 0.693$ nat ($1$ bit).

<!--en:08faf7e5-->
- **Mức trần tổng quát cho $k$ kết cục:** Mọi phân phối $P$ trên $k$ kết cục đều thỏa mãn $H(P) \le \log k$, dấu bằng xảy ra khi và chỉ khi $P$ là phân phối đều ($p_i = 1/k$).

<!--en:36d8d4ed-->
::: {.slide title="Phân kỳ KL đo lượng tin bất ngờ phụ trội trung bình"}

<!--en:09699190-->
[Phân kỳ Kullback–Leibler]{.kicker}

<!--en:1f496139-->
Giả sử dữ liệu được rút từ phân phối thực $P$, nhưng ta lại đánh giá xác suất bằng mô hình $Q$. **Phân kỳ KL** (hay *entropy tương đối*) lấy trung bình lượng tin bất ngờ phụ trội dưới $P$:

<!--en:26c4dd28-->
- **Ý nghĩa vận hành theo bit:** $D_{\textrm{KL}}^{(2)}(P \| Q)$ là số câu hỏi có/không *phụ trội* kỳ vọng trên mỗi ký hiệu phát sinh do thiết kế chiến lược hỏi theo $Q$ trong khi kết cục thực tế tuân theo $P$.

<!--en:ec1ea8fa-->
- **Tính toán minh họa trên cặp phân phối ví dụ:** Với $P = (0.6, 0.3, 0.1)$ và $Q = (0.2, 0.5, 0.3)$:
  $$D_{\textrm{KL}}(P \| Q) = 0.6 \ln\frac{0.6}{0.2} + 0.3 \ln\frac{0.3}{0.5} + 0.1 \ln\frac{0.1}{0.3} = 0.659 - 0.153 - 0.110 = 0.396\text{ nats}$$

<!--en:132a9c8a-->
- **Tính bất đối xứng cố hữu:** Hoán đổi vai trò giữa phân phối thực và mô hình cho $D_{\textrm{KL}}(Q \| P) = 0.365\text{ nats} \neq D_{\textrm{KL}}(P \| Q)$.

<!--en:309abea8-->
::: {.slide title="Tính bất đối xứng của KL và mức phạt xác suất bằng 0"}

<!--en:2889fd05-->
[Phân kỳ KL bằng mã lệnh]{.kicker}

<!--en:d3ce88e9-->
Nếu $q'(x) = 0$ tại nơi $p(x) > 0$, lượng tin bất ngờ $-\log q'(x)$ bằng vô cùng và $D_{\textrm{KL}}(P \| Q') = +\infty$:

<!--en:b27a8d8d-->
**Vì sao softmax không bao giờ xuất giá trị 0:** Vì $e^{z_j} > 0$ với mọi logit hữu hạn $z_j$, bộ phân loại softmax luôn đảm bảo $q_j > 0$ ở mọi nơi và tránh được mất mát KL vô hạn.

<!--en:6ccb87ee-->
::: {.slide title="Bất đẳng thức Gibbs: không mô hình nào thắng được sự thật"}

<!--en:2a08e6cc-->
[Định lý nền tảng]{.kicker}

<!--en:47c40450-->
Với mọi phân phối $P$ và $Q$, **bất đẳng thức Gibbs** khẳng định $D_{\textrm{KL}}(P \| Q) \ge 0$, dấu bằng xảy ra khi và chỉ khi $P = Q$:

<!--en:7c4015cb-->
- **Bước Jensen:** Hàm $\log$ lõm ngặt chặn $-\mathbb{E}_P[\log(q/p)] \ge -\log\mathbb{E}_P[q/p] = -\log Q(\textrm{supp}\,P) \ge 0$.

<!--en:96b1bc61-->
- **Điều kiện dấu bằng:** Tính lõm ngặt ép $q(x)/p(x) = 1$ trên toàn bộ $\textrm{supp}\,P$, nên $P = Q$.

<!--en:e950ac5b-->
::: {.slide title="Hai hệ quả trực tiếp của bất đẳng thức Gibbs"}

<!--en:db351716-->
[Cận đều và phép lấy điều kiện]{.kicker}

<!--en:cf547a8c-->
Bất đẳng thức Gibbs giải quyết gọn hai tính chất nền tảng của entropy, mỗi tính chất chỉ trong một dòng:

<!--en:3c783b04-->
- **1. Phân phối đều cực đại hóa entropy rời rạc ($H(P) \le \log k$):**
  So sánh phân phối $P$ bất kỳ trên $k$ kết cục với phân phối đều $U = (1/k, \ldots, 1/k)$:
  $$0 \le D_{\textrm{KL}}(P \| U) = \sum_{i=1}^k p_i \log\frac{p_i}{1/k} = \log k - H(P) \implies H(P) \le \log k$$

<!--en:8bb3fb03-->
- **2. Lấy điều kiện không bao giờ làm tăng entropy xét trung bình ($H(Y \mid X) \le H(Y)$):**
  So sánh phân phối đồng thời $p_{X,Y}$ với tích độc lập của hai phân phối biên $p_X p_Y$:
  $$H(Y) - H(Y \mid X) = \mathbb{E}_{p_{X,Y}}\!\left[\log\frac{p(x, y)}{p(x)p(y)}\right] = D_{\textrm{KL}}(p_{X,Y} \,\|\, p_X p_Y) \ge 0$$
  *(Lưu ý: Một giá trị cụ thể $X = x$ vẫn có thể có $H(Y \mid X = x) > H(Y)$, chẳng hạn khi chỉ báo hiếm $X=1$ tiết lộ rằng đồng xu vốn tất định nay lại là đồng xu cân bằng.)*

<!--en:4387eed4-->
::: {.slide title="Entropy chéo phân rã thành entropy cộng phân kỳ KL"}

<!--en:0b7af27d-->
[Phân rã hàm mất mát]{.kicker}

<!--en:76c7f62f-->
**Entropy chéo** từ $P$ sang $Q$ là lượng tin bất ngờ trung bình mà $Q$ gặp phải trên dữ liệu rút từ $P$:

<!--en:f0122dde-->
- **Phân tách cộng tính chính xác:** Cộng và trừ $\log p(x)$ bên trong $\textrm{CE}(P, Q) = -\mathbb{E}_P[\log q(x)]$ cho ta:
  $$\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P \| Q)$$

<!--en:23de2e96-->
- **Vì sao MLE cực tiểu hóa KL:** Vì entropy dữ liệu $H(P)$ không phụ thuộc vào tham số mô hình $\boldsymbol{\theta}$, cực tiểu hóa $\textrm{CE}(P, Q_{\boldsymbol{\theta}})$ hoàn toàn trùng với cực tiểu hóa $D_{\textrm{KL}}(P \| Q_{\boldsymbol{\theta}})$.

<!--en:13897af5-->
- **Các ví dụ xuyên suốt:** Trên $(P, Q)$, $1.294 = 0.898 + 0.396$ nat; trên nguồn lũy thừa nhị phân so với phân phối đều $U$, $2.00 = 1.75 + 0.25$ bit.

<!--en:36ed8790-->
::: {.slide title="Phân loại one-hot và log-softmax ổn định số"}

<!--en:2ea46926-->
[Mất mát phân loại có giám sát]{.kicker}

<!--en:1014f8e1-->
Trong bài toán phân loại $k$ lớp, công thức entropy chéo tổng quát biến thành hàm mất mát huấn luyện bằng cách nào?

<!--en:ebf33364-->
- **Mất mát trên một mẫu:** Với nhãn ghi nhận $y \in \{1, \ldots, k\}$, đích thực nghiệm là vector one-hot $\mathbf{e}_y$, nên $\textrm{CE}(\mathbf{e}_y, \mathbf{q}) = -\sum_{j=1}^k \mathbf{1}(j = y)\log q_j = -\log q_y$.

<!--en:412b6af3-->
- **NLL thực nghiệm trên tập dữ liệu:** Lấy trung bình qua $n$ mẫu huấn luyện $\{(\mathbf{x}_i, y_i)\}_{i=1}^n$ cho:
  $$\mathcal{L}_{\textrm{CE}} = -\frac{1}{n}\sum_{i=1}^n \log q_{i, y_i}$$

<!--en:13badb2c-->
- **Ổn định số nhờ LogSumExp:** Tính $q_j = e^{z_j}/\sum_\ell e^{z_\ell}$ trước sẽ gây tràn trên với logit lớn và tràn dưới về $\log 0 = -\infty$ với logit âm sâu. Các framework dịch theo $m = \max_\ell z_\ell$ trực tiếp trong không gian log:
  $$\log q_y = (z_y - m) - \log \sum_{\ell=1}^k e^{z_\ell - m}$$

<!--en:94d3803f-->
::: {.slide title="Ngưỡng sàn mất mát phân loại bất khả quy"}

<!--en:e64ac5df-->
[Phân rã mất mát quần thể]{.kicker}

<!--en:6090a944-->
Trên các mẫu kiểm tra mới $(\mathbf{x}, y) \sim P$, entropy chéo quần thể tách thành entropy nhãn có điều kiện cộng với kỳ vọng phân kỳ KL:

<!--en:452e0aa6-->
- **Cực tiểu toàn cục duy nhất:** Đạt $H(Y \mid X)$ khi và chỉ khi $q(\cdot \mid \mathbf{x}) = p(\cdot \mid \mathbf{x})$ hầu khắp nơi.

<!--en:6db37113-->
- **Ngưỡng sàn nhiễu đối xứng (tỷ lệ $\rho$, $k$ lớp):** $H(Y \mid X) = H_b(\rho) + \rho\log(k - 1)$.

<!--en:adfa136f-->
::: {.slide title="Nhiễu nhãn đối xứng và cái giá của sự quá tự tin"}

<!--en:a1ecbdd8-->
[Ví dụ minh họa: 10% nhiễu nhãn]{.kicker}

<!--en:55195f9c-->
Với $k = 10$ lớp và tỷ lệ nhiễu nhãn $\rho = 0.1$, ngưỡng sàn là $H_b(0.1) + 0.1 \ln 9 = 0.325 + 0.220 = 0.545$ nat. Hãy so sánh ba bộ dự đoán trên phân phối kiểm tra nhiễu này:

<!--en:d99dbb04-->
**Vì sao quá tự tin gây hại:** Bộ phân loại dự đoán $0.99$ vào lớp sạch đạt độ chính xác tối đa có thể là $90\%$, nhưng lại chịu mất mát $0.689$ nat vì mỗi nhãn trong $10\%$ nhãn bị lật gây ra tới $-\ln(0.01/9) = 6.80$ nat bất ngờ.

<!--en:da17232c-->
::: {.slide title="Quy tắc chấm điểm hợp thức ngặt và hiệu chỉnh"}

<!--en:20e5bbeb-->
[Lý thuyết quyết định và hiệu chỉnh]{.kicker}

<!--en:24b153a2-->
- **Quy tắc chấm điểm hợp thức ngặt:** Hàm phạt $S(\mathbf{q}, y)$ có điểm kỳ vọng $\mathbb{E}_{y \sim \mathbf{p}}[S(\mathbf{q}, y)]$ đạt cực tiểu duy nhất khi báo cáo $\mathbf{q} = \mathbf{p}$ (đảm bảo xác suất được hiệu chỉnh).

<!--en:450a208e-->
- **Điểm số log ($-\log q_y$):** Phần dư so với phân phối thực là $D_{\textrm{KL}}(\mathbf{p} \| \mathbf{q}) \ge 0$; phân kỳ khi $q_y \to 0$, phạt rất nặng các sai lầm tự tin cao.

<!--en:f643e758-->
- **Điểm số Brier ($\sum_j(q_j - \mathbf{1}_{j=y})^2$):** Phần dư so với phân phối thực là $\|\mathbf{q} - \mathbf{p}\|_2^2 \ge 0$; luôn không vượt quá $2$ ngay cả khi $q_y = 0$.

<!--en:be2d474a-->
::: {.slide title="Làm mượt nhãn tạo ra khoảng cách tối ưu hữu hạn"}

<!--en:a1a64269-->
[Nhãn đích làm mềm]{.kicker}

<!--en:4887a82b-->
Với đích one-hot ($\mathbf{e}_y$), để đạt $q_y = 1$ cần khoảng cách logit vô hạn $z_y - z_j \to \infty$, gây phình trọng số không chặn và quá tự tin. **Làm mượt nhãn** pha trộn $\mathbf{e}_y$ với khối lượng phân phối đều $\epsilon \in (0, 1)$:

<!--en:d89249ab-->
- **Khoảng cách logit tối ưu hữu hạn:** Cực tiểu hóa $\textrm{CE}(\mathbf{p}^\epsilon, \mathbf{q})$ đặt $q_y = 1 - \epsilon + \epsilon/k$ và $q_j = \epsilon/k$ ($j \neq y$), được softmax đạt tới tại khoảng cách hữu hạn:
  $$z_y - z_j = \log\frac{1 - \epsilon + \epsilon/k}{\epsilon/k} = \log\!\left(1 + \frac{k(1 - \epsilon)}{\epsilon}\right)$$

<!--en:a768790a-->
- **Con số cụ thể ($k = 10, \epsilon = 0.1$):** Khoảng cách logit tối ưu là $\ln 91 \approx 4.51$, xác suất dự đoán tối đa bị chặn ở $0.91$, và mất mát huấn luyện bão hòa tại $H(\mathbf{p}^\epsilon) = 0.500$ nat thay vì $0$.

<!--en:b35c6005-->
::: {.slide title="Hiện tượng trôi logit dưới đích one-hot và đích làm trơn"}

<!--en:1edfba85-->
[Động lực học gradient]{.kicker}

<!--en:2d529053-->
Dưới hạ gradient trên một mẫu ($\nabla_{\mathbf{z}} \textrm{CE} = \mathbf{q} - \mathbf{p}^\epsilon$), đích one-hot ($\epsilon = 0$) mở rộng khoảng cách logit $g_t$ thêm $\approx k e^{-g_t}$ mỗi bước, gây trôi logarit $g_t \approx \ln(kt)$, trong khi $\epsilon = 0.1$ neo giữ khoảng cách tại $\ln 91 = 4.51$:

<!--en:4d8f3e7d-->
::: {.slide title="Chưng cất tri thức và co giãn theo nhiệt độ"}

<!--en:20e325c8-->
[Chưng cất thầy–trò]{.kicker}

<!--en:aeb207dd-->
Trong **chưng cất tri thức**, mạng trò nhỏ gọn $\mathbf{z}^{\textrm{stu}}$ học khớp tri thức ẩn trong xác suất các lớp sai của mạng thầy bằng cách làm mềm cả hai với nhiệt độ $\tau > 0$:

<!--en:a6111841-->
- **Vì sao phải nhân với $\tau^2$?** Gradient của $D_{\textrm{KL}}(\mathbf{p}^{(\tau)} \| \mathbf{q}^{(\tau)})$ chưa nhân tỷ lệ theo logit mạng trò $z_j^{\textrm{stu}}$ bằng $\frac{1}{\tau}(q_j^{(\tau)} - p_j^{(\tau)})$.

<!--en:719c4e82-->
- **Khai triển Taylor ở nhiệt độ cao ($\tau \gg 1$):** Khai triển $\mathrm{softmax}(\mathbf{z}/\tau)_j \approx \frac{1}{k}(1 + \frac{z_j - \bar{z}}{\tau})$ cho thấy độ chênh xác suất co lại theo $1/\tau$, nên gradient chưa nhân tỷ lệ suy giảm theo $1/\tau^2$:
  $$\frac{\partial}{\partial z_j^{\textrm{stu}}} D_{\textrm{KL}}\!\left(\mathbf{p}^{(\tau)} \,\|\, \mathbf{q}^{(\tau)}\right) \approx \frac{1}{k\tau^2}\Big(\big(z_j^{\textrm{stu}} - \bar{z}^{\textrm{stu}}\big) - \big(z_j^{\textrm{tea}} - \bar{z}^{\textrm{tea}}\big)\Big)$$

<!--en:e2f2149f-->
::: {.slide title="Kiểm chứng quy tắc co giãn gradient τ² bằng mã lệnh"}

<!--en:8d8183a3-->
[Tính toán số trong chưng cất]{.kicker}

<!--en:ec627a5b-->
Nếu bỏ thừa số $\tau^2$, việc tăng $\tau$ từ $1$ lên $20$ làm chuẩn gradient chưng cất co nhỏ $300\times$ (từ $0.64$ xuống $0.0021$); nhân thêm $\tau^2$ giữ cho độ lớn gradient ổn định quanh giới hạn khớp logit trung bình không:

<!--en:40154215-->
::: {.slide title="Entropy vi phân dịch chuyển theo đơn vị tọa độ"}

<!--en:005cc84b-->
[Biến ngẫu nhiên liên tục]{.kicker}

<!--en:87af9b7f-->
Đối với biến ngẫu nhiên liên tục $X$ có mật độ $p(x)$, **entropy vi phân** là $h(X) = -\int p(x)\log p(x)\,dx$. Khác với entropy rời rạc $H(X)$, entropy vi phân vừa có thể âm vừa không bất biến theo thang đo:

<!--en:61995073-->
- **Giá trị âm và tính nhạy đơn vị đo:** Với $X \sim \mathrm{Unif}[0, a]$, $p(x) = 1/a$ cho $h(X) = \log a$. Tại $a = \tfrac12\text{ m}$, $h(X) = -\ln 2 \approx -0.693$ nat; ghi lại cùng chiều dài đó theo xentimét ($a = 50\text{ cm}$) sẽ cộng thêm $\ln 100 \approx 4.61$ nat.

<!--en:b41ed89e-->
- **Quy luật đổi biến:** Dưới mọi song ánh trơn $\mathbf{y} = g(\mathbf{x})$, định thức ma trận Jacobi làm dịch chuyển $h$:
  $$h(g(\mathbf{X})) = h(\mathbf{X}) + \mathbb{E}\big[\log |\det Dg(\mathbf{X})|\big]$$

<!--en:5d73723f-->
- **Giới hạn lượng tử hóa và tính bất biến của KL:** Chia giỏ $X$ thành các ô có bề rộng $\Delta$ cho $H(X_\Delta) + \log \Delta \to h(X)$ khi $\Delta \to 0$. Trong $D_{\textrm{KL}}(P \| Q) = \int p(x)\log\frac{p(x)}{q(x)}\,dx$, các thừa số Jacobi tự triệt tiêu trong tỷ số $p/q$, nên **phân kỳ KL hoàn toàn bất biến trước phép đổi thang tọa độ**.

<!--en:0bf88c1c-->
::: {.slide title="Phân kỳ KL giữa hai phân phối Gauss một biến"}

<!--en:abb8289b-->
[Công thức dạng đóng và bất đối xứng ở đuôi]{.kicker}

<!--en:3442f48a-->
So sánh hai phân phối Gauss $P = \mathcal{N}(\mu_1, \sigma_1^2)$ và $Q = \mathcal{N}(\mu_2, \sigma_2^2)$ cho công thức dạng đóng chính xác:

<!--en:b4b97bcb-->
- **Công thức KL chính xác cho phân phối Gauss:**
  $$D_{\textrm{KL}}(P \| Q) = \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac{1}{2}$$

<!--en:8b5e1fef-->
- **Mô hình rộng so với dữ liệu hẹp:** $D_{\textrm{KL}}(\mathcal{N}(0, 1) \| \mathcal{N}(0, 4)) = \ln 2 + \tfrac18 - \tfrac12 \approx 0.318$ nat.

<!--en:9c3ee9ef-->
- **Mô hình hẹp so với dữ liệu rộng:** $D_{\textrm{KL}}(\mathcal{N}(0, 4) \| \mathcal{N}(0, 1)) = -\ln 2 + 2 - \tfrac12 \approx 0.807$ nat (lớn gấp $2.5\times$ do lượng tin bất ngờ rất nặng ở phần đuôi với $|x| > 1.36$).

<!--en:af8b22e8-->
::: {.slide title="Ước lượng KL bằng Monte Carlo và entropy cực đại"}

<!--en:0c49d67f-->
[Phương sai lấy mẫu và tính tối ưu của phân phối Gauss]{.kicker}

<!--en:1ecd928f-->
Ước lượng $D_{\textrm{KL}}(P \| Q)$ từ $n = 2 \times 10^5$ mẫu chịu nhiễu lớn gấp $4\times$ khi lấy mẫu từ phân phối Gauss rộng (cần số mẫu gấp $16\times$ để có cùng độ chính xác) vì phân kỳ tập trung ở phần đuôi thưa thớt:

<!--en:e599512c-->
**Định lý entropy cực đại của phân phối Gauss:** Vì lượng tin bất ngờ của phân phối Gauss $-\log \varphi(x) = \tfrac12\log(2\pi\sigma^2) + \frac{(x-\mu)^2}{2\sigma^2}$ là hàm bậc hai, nên $\textrm{CE}(P, \varphi) = \tfrac12\log(2\pi e\sigma^2) = h(\varphi)$ với *mọi* mật độ $P$ có kỳ vọng $\mu$ và phương sai $\sigma^2$. Do đó $h(P) = h(\varphi) - D_{\textrm{KL}}(P \| \varphi) \le \tfrac12\log(2\pi e\sigma^2)$, dấu bằng xảy ra khi và chỉ khi $P = \mathcal{N}(\mu, \sigma^2)$.

<!--en:6d441018-->
::: {.slide title="Kiểm tra khái niệm: entropy, ngưỡng sàn nhiễu, đơn vị đo"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:8a68ba3a-->
Hãy thực hiện ba phép tính chẩn đoán sau:

<!--en:75723d69-->
1. **Đường cơ sở chưa huấn luyện:** Một bộ phân loại đều vừa khởi tạo báo cáo mất mát entropy chéo bằng bao nhiêu trên $3$ lớp tính theo nat, và trên $10$ lớp tính theo bit?

<!--en:5bbf3a9e-->
2. **Mất mát kiểm định đáng ngờ:** Trên một tập dữ liệu 10 lớp mà mọi tập con đều chịu $20\%$ nhiễu nhãn đối xứng, ngưỡng sàn mất mát quần thể bất khả quy bằng bao nhiêu? Bạn buộc phải kết luận gì nếu đồng nghiệp báo cáo mất mát kiểm định là $0.40$ nat?

<!--en:47905f59-->
3. **Đổi thang đích liên tục:** Chiều cao người trưởng thành xấp xỉ phân phối Gauss có độ lệch chuẩn $\sigma = 0.07\text{ m}$. Điều gì xảy ra với entropy vi phân $h(X)$ và với $D_{\textrm{KL}}(P \| Q)$ khi đổi chiều cao sang xentimét?

<!--en:557b98b6-->
**Đáp án:**

<!--en:570cf6c8-->
1. **Đường cơ sở chưa huấn luyện:** $\ln 3 \approx 1.10\text{ nats}$ với $3$ lớp; $\log_2 10 = \frac{\ln 10}{\ln 2} \approx 3.32\text{ bits}$ ($2.30\text{ nats}$) với $10$ lớp.

<!--en:2b8467bc-->
2. **Ngưỡng sàn nhiễu:** $H_b(0.2) + 0.2\ln 9 = 0.500 + 0.439 = 0.940\text{ nats}$ (độ chính xác tối đa $80\%$). Mất mát kiểm định $0.40 < 0.940$ không thể đến từ một mô hình tốt hơn mà báo hiệu rò rỉ dữ liệu hoặc nhãn kiểm định đã được làm sạch.

<!--en:727f5886-->
3. **Đơn vị đo:** Tính theo mét, $h = \tfrac12\ln(2\pi e) + \ln 0.07 = 1.42 - 2.66 = -1.24\text{ nats}$. Đổi sang xentimét nhân $\sigma$ lên $100$ lần, cộng thêm $\ln 100 = 4.61\text{ nats}$ thành $+3.36\text{ nats}$, trong khi $D_{\textrm{KL}}(P \| Q)$ hoàn toàn không đổi.

<!--en:ce4150a6-->
::: {.slide title="Tóm tắt: các đại lượng lý thuyết thông tin"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:4f747513-->
| Đại lượng | Định nghĩa toán học | Miền giá trị và tính bất biến | Vai trò trong học sâu |

<!--en:96643d3c-->
| **Lượng tin riêng** | $I(x) = -\log p(x)$ | $[0, \infty]$; cộng tính trên các biến cố độc lập | Mất mát âm log hợp lý trên một mẫu đơn lẻ |

<!--en:f2ee06ff-->
| **Entropy rời rạc** | $H(P) = -\sum_{i=1}^k p_i \log p_i$ | $[0, \log k]$; đạt đỉnh tại phân phối đều $U$ | Ngưỡng sàn mất mát bất khả quy $H(Y \mid X)$; số câu hỏi kỳ vọng |

<!--en:74edb845-->
| **Entropy vi phân** | $h(P) = -\int p(x)\log p(x)\,dx$ | $(-\infty, \infty)$; dịch chuyển thêm $\mathbb{E}[\log|\det Dg|]$ | Entropy cực đại Gauss $\tfrac12\log(2\pi e\sigma^2)$ khi cố định phương sai |

<!--en:41a5a6e6-->
| **Phân kỳ KL** | $D_{\textrm{KL}}(P \| Q) = \mathbb{E}_P[\log(p/q)]$ | $[0, \infty]$; bằng $0 \iff P = Q$; bất biến thang đo | Lượng tin bất ngờ phụ trội; mức phạt sai lệch mô hình |

<!--en:ac8a245c-->
| **Entropy chéo** | $\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P \| Q)$ | $[H(P), \infty]$; điểm số log hợp thức ngặt | Hàm mục tiêu huấn luyện tiêu chuẩn cho bộ phân loại và LLM |

<!--en:dda6b1e2-->
| **Làm mượt nhãn** | $\mathbf{p}^\epsilon = (1-\epsilon)\mathbf{e}_y + (\epsilon/k)\mathbf{1}$ | Khoảng cách logit tối ưu $\log(1 + k(1-\epsilon)/\epsilon)$ | Ngăn hiện tượng trôi logit không chặn và sự quá tự tin |

<!--en:ab9390b1-->
| **Mất mát chưng cất** | $\tau^2 D_{\textrm{KL}}(\mathbf{p}^{(\tau)} \| \mathbf{q}^{(\tau)})$ | Bậc độ lớn gradient $\mathcal{O}(1)$ với mọi $\tau > 0$ | Truyền tải tri thức ẩn ở các lớp sai từ mạng thầy |
