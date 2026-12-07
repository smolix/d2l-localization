<!--en:83fb8e63-->
# Môi trường và dịch chuyển phân phối

<!--en:54e53241-->
Mọi đảm bảo trong :numref:`chap_classification_generalization` đều dựa trên một giả định thầm lặng: dữ liệu lúc triển khai được lấy từ đúng cùng một phân phối với tập huấn luyện và tập kiểm tra của ta. Trong thế giới thực, giả định đó liên tục bị phá vỡ. Máy quét và máy ảnh được nâng cấp, các đợt cúm theo mùa làm thay đổi tỷ lệ lưu hành bệnh chỉ sau một đêm, tiếng lóng vùng miền biến đổi, và tệ hơn nữa, chính việc triển khai mô hình có thể khiến quần thể thay đổi hành vi của họ. Giả sử một ngân hàng phát hiện trong hồ sơ lịch sử rằng những người vay tiền đi giày tây Oxford trả nợ đúng hạn thường xuyên hơn những người đi giày thể thao, rồi triển khai một bộ phân loại duyệt hồ sơ đi giày Oxford và từ chối giày thể thao; chỉ trong vài tuần, mọi người đi vay đều mang giày Oxford đến ngân hàng trong khi tỷ lệ vỡ nợ thực chất không hề suy chuyển, một ví dụ kinh điển của *định luật Goodhart* (khi một đại lượng tương quan thống kê trở thành mục tiêu ra quyết định, nó không còn là đại lượng tương quan hợp lệ nữa).

<!--en:ef31390f-->
Trong mục này, ta nghiên cứu cách phát hiện và hiệu chỉnh dịch chuyển phân phối (distribution shift) giữa *phân phối nguồn* $p_S(\mathbf{x}, y)$ (nơi ta có dữ liệu huấn luyện có nhãn) và *phân phối đích* $p_T(\mathbf{x}, y)$ (nơi ta chỉ quan sát được các đầu vào triển khai không nhãn $\mathbf{x}$). Ta sắp xếp ba dạng dịch chuyển thụ động kinh điển theo nhân tử nào của phân phối đồng thời còn giữ bất biến, suy dẫn và lập trình *hiệu chỉnh dịch chuyển biến đồng hành* (covariate shift) bằng trọng số tầm quan trọng cùng *hiệu chỉnh dịch chuyển nhãn* (label shift) qua ma trận nhầm lẫn, rồi khép lại bằng dịch chuyển khái niệm (concept shift) và các vòng lặp phản hồi.

<!--en:97a1eb6d-->
## Phân loại dịch chuyển phân phối

<!--en:5723e1f6-->
Nếu không có *một giả định cấu trúc nào đó* liên kết $p_S(\mathbf{x}, y)$ với $p_T(\mathbf{x}, y)$, việc thích nghi sang một miền đích không nhãn là bất khả thi về mặt toán học: nếu $p_T(\mathbf{x}) = p_S(\mathbf{x})$ giữ nguyên y hệt trong khi nhãn của mèo và chó âm thầm tráo đổi cho nhau qua đêm ($p_T(y = \textrm{cat} \mid \mathbf{x}) = p_S(y = \textrm{dog} \mid \mathbf{x})$), không một thuật toán nào chỉ nhìn vào ảnh đích không nhãn mà phát hiện được sự tráo đổi ấy.

<!--en:0a5eae36-->
Mọi phân phối đồng thời đều phân tích được theo hai cách:

<!--en:de79d1b2-->
Giữ một nhân tử có điều kiện bất biến trong khi phân phối biên trôi dạt sẽ xác định ba chế độ dịch chuyển phân phối kinh điển (:numref:`fig_mdl-clf-shift-types`):

<!--en:47945c8c-->
| Chế độ dịch chuyển | Thành phần thay đổi | Thành phần cố định | Bối cảnh nhân quả tự nhiên |

<!--en:969d4dfb-->
| **Dịch chuyển biến đồng hành** | $p(\mathbf{x})$ | $p(y \mid \mathbf{x})$ | đặc trưng $\mathbf{x}$ gây ra nhãn $y$ |

<!--en:a0c7d4b4-->
| **Dịch chuyển nhãn** | $p(y)$ | $p(\mathbf{x} \mid y)$ | nhãn $y$ gây ra đặc trưng $\mathbf{x}$ |

<!--en:beed80f0-->
| **Dịch chuyển khái niệm** | $p(y \mid \mathbf{x})$ | thường là $p(\mathbf{x})$ | định nghĩa nhãn trôi dạt theo thời gian hoặc không gian |

<!--en:a10b7c61-->
![Ba chế độ dịch chuyển phân phối đối với đầu vào 1D $x$ và hai lớp (trên: nguồn $p_S$; dưới: đích $p_T$; đường chấm chấm: biên quyết định tối ưu). Dịch chuyển biến đồng hành làm dịch chuyển $p(x)$ nhưng giữ nguyên $p(y \mid x)$ và biên quyết định thực; dịch chuyển nhãn làm thay đổi tiên nghiệm lớp $p(y)$ nhưng giữ cố định $p(x \mid y)$ (đẩy biên Bayes về phía lớp hiếm hơn); dịch chuyển khái niệm làm thay đổi trực tiếp $p(y \mid x)$.](../img/mdl-clf-shift-types.svg)

<!--en:02b268f9-->
### Dịch chuyển biến đồng hành, dịch chuyển nhãn và dịch chuyển khái niệm

<!--en:14b9ab62-->
1. **Dịch chuyển biến đồng hành ($p(y \mid \mathbf{x})$ bất biến):** Xuất hiện tự nhiên bất cứ khi nào $\mathbf{x}$ là nguyên nhân gây ra $y$. Giả sử ta huấn luyện bộ phân loại mèo và chó trên ảnh chụp thật (:numref:`fig_cat-dog-train`) rồi triển khai nó trên tranh hoạt hình (:numref:`fig_cat-dog-test`). Một chú mèo hoạt hình vẫn là mèo ($p(y \mid \mathbf{x})$ không đổi), nhưng phân phối biên của đầu vào $p(\mathbf{x})$ đã dịch chuyển sang một vùng mới trong không gian điểm ảnh. Mặc dù biên quyết định Bayes thực sự không hề xê dịch, một mô hình sai đặc tả hoặc bị giới hạn dung lượng khi khớp trên ảnh chụp nguồn sẽ tập trung độ chính xác vào nơi $p_S(\mathbf{x})$ dày đặc và có thể thất bại nặng nề tại nơi $p_T(\mathbf{x})$ cư ngụ.

<!--en:883103e9-->
2. **Dịch chuyển nhãn ($p(\mathbf{x} \mid y)$ bất biến):** Xuất hiện tự nhiên bất cứ khi nào $y$ là nguyên nhân gây ra $\mathbf{x}$: chẳng hạn bệnh tật gây ra triệu chứng, nên trong mùa dịch cúm tỷ lệ lưu hành $p(y)$ của bệnh cúm tăng vọt trong khi phân phối triệu chứng $p(\mathbf{x} \mid y)$ của một bệnh nhân cúm vẫn không đổi. Theo định lý Bayes, $p(y \mid \mathbf{x}) \propto p(\mathbf{x} \mid y)\,p(y)$, do đó sự dịch chuyển ở xác suất tiên nghiệm lớp làm dịch chuyển biên quyết định tối ưu. Hiệu chỉnh dịch chuyển nhãn chỉ đòi hỏi ước lượng $q$ tỷ số tiên nghiệm lớp thay vì một tỷ số mật độ nhiều chiều trên $\mathbf{x}$.

<!--en:d27cd01c-->
3. **Dịch chuyển khái niệm ($p(y \mid \mathbf{x})$ thay đổi):** Bản thân ý nghĩa của nhãn thay đổi theo vùng địa lý hoặc thời gian, dù là tên gọi địa phương dành cho nước ngọt có ga tại các quận ở Hoa Kỳ (:numref:`fig_popvssoda`), tiêu chuẩn chẩn đoán y khoa cập nhật dần hay ý định mua sắm theo mùa.

<!--en:9dd3d137-->
![Ảnh huấn luyện miền nguồn cho bài toán phân loại mèo và chó: ảnh chụp thật (nguồn ảnh minh họa: Lafeez Hossain / 500px / Getty Images; ilkermetinkursova / iStock / Getty Images Plus; GlobalP / iStock / Getty Images Plus; Musthafa Aboobakuru / 500px / Getty Images).](../img/cat-dog-train.png)

<!--en:8426f49e-->
![Ảnh triển khai miền đích cho bài toán phân loại mèo và chó: tranh hoạt hình (nguồn ảnh minh họa: SIBAS_minich / iStock / Getty Images Plus; Ghrzuzudu / iStock / Getty Images Plus; id-work / DigitalVision Vectors / Getty Images; Yime / iStock / Getty Images Plus).](../img/cat-dog-test.png)

<!--en:77daf79b-->
![Dịch chuyển khái niệm theo địa lý: từ phổ biến nhất dùng để chỉ đồ uống có ga có đường ("pop", "soda" hoặc "coke") trên khắp các quận của Hoa Kỳ (CC-BY: Alan McConchie, PopVsSoda.com).](../img/popvssoda.png)

<!--en:8bbdf031-->
## Hiệu chỉnh dịch chuyển biến đồng hành

<!--en:2dbf84a4-->
### Trọng số tầm quan trọng

<!--en:7dbd49dc-->
Khi triển khai, ta muốn cực tiểu hóa *rủi ro đích* $R_T[f] = \mathbb{E}_{(\mathbf{x}, y) \sim p_T}[l(f(\mathbf{x}), y)]$. Dưới dịch chuyển biến đồng hành ($p_T(y \mid \mathbf{x}) = p_S(y \mid \mathbf{x}) = p(y \mid \mathbf{x})$), bất cứ khi nào miền giá nguồn bao phủ miền giá đích ($p_S(\mathbf{x}) > 0$ tại mọi nơi có $p_T(\mathbf{x}) > 0$), nhân và chia cho $p_S(\mathbf{x})$ giúp viết lại rủi ro đích thành kỳ vọng trên phân phối *nguồn* :cite:`Shimodaira.2000`:

<!--en:7e4604f3-->
trong đó $\beta(\mathbf{x}) = p_T(\mathbf{x}) / p_S(\mathbf{x})$ là *trọng số tầm quan trọng* của đầu vào $\mathbf{x}$. Xấp xỉ :eqref:`eq_covariate-shift-identity` trên $n$ ví dụ nguồn có nhãn dẫn tới *cực tiểu hóa rủi ro thực nghiệm có trọng số*:

<!--en:6c77d41e-->
Hãy để ý vì sao điều kiện *chồng lấp miền giá* ($p_S(\mathbf{x}) > 0$ tại mọi nơi có $p_T(\mathbf{x}) > 0$) là không thể nhân nhượng: nếu một công ty khởi nghiệp y tế thu thập mẫu máu bệnh từ các bệnh nhân cao tuổi và mẫu đối chứng khỏe mạnh chỉ từ sinh viên đại học 20 tuổi, không một phép đánh lại trọng số nào có thể tạo ra nhóm đối chứng người cao tuổi khỏe mạnh tại vùng mà $p_S(\mathbf{x}) = 0$. Ngay cả khi hai miền giá chồng lấp, các tỷ số cực lớn ở đuôi bên phải (:numref:`fig_mdl-clf-density-ratio`) vẫn có thể khiến chỉ vài điểm dữ liệu chi phối toàn bộ tổng, làm sụp đổ *cỡ mẫu hiệu dụng* $n_{\textrm{eff}} = (\sum_i \beta_i)^2 / \sum_i \beta_i^2$; việc cắt ngưỡng trọng số tại mức trần $\min(\beta_i, c)$ chấp nhận một chút độ chệch nhỏ để đổi lấy $n_{\textrm{eff}}$ lớn hơn nhiều.

<!--en:9794efd0-->
![Mật độ nguồn $p_S = \mathcal{N}(0, 1)$, mật độ đích dịch chuyển $p_T = \mathcal{N}(2, 1)$ (trên) và trọng số tầm quan trọng tương ứng $\beta(x_1) = p_T(x_1)/p_S(x_1) = e^{2x_1 - 2}$ trên thang logarit với ngưỡng cắt $c = 5$ (dưới).](../img/mdl-clf-density-ratio.svg)

<!--en:6d35b765-->
### Ước lượng trọng số bằng bộ phân loại miền

<!--en:35625807-->
Làm thế nào để ước lượng $\beta(\mathbf{x}) = p_T(\mathbf{x}) / p_S(\mathbf{x})$ mà không phải ước lượng riêng rẽ hai mật độ nhiều chiều $p_S$ và $p_T$? Hãy gộp chung $n$ đầu vào nguồn (gán nhãn miền $z = 0$) với $m$ đầu vào đích không nhãn (gán nhãn miền $z = 1$) rồi huấn luyện một *bộ phân loại miền* hồi quy logistic nhị phân $P(z = 1 \mid \mathbf{x}) = \sigma(h(\mathbf{x}))$ có logit $h(\mathbf{x})$. Theo định lý Bayes,

<!--en:c38897ee-->
Bỏ đi thừa số hằng $n/m$ (chỉ co giãn hàm mục tiêu mà không làm dịch chuyển điểm cực tiểu của nó), ta đơn giản đánh trọng số cho mỗi ví dụ nguồn bằng $\beta_i = \exp(h(\mathbf{x}^{(i)}))$ (hoặc $\min(\exp(h(\mathbf{x}^{(i)})), c)$).

<!--en:d96af1fd-->
Bộ phân loại miền còn có công dụng thứ hai: nó cho ta biết liệu có sự dịch chuyển nào cần hiệu chỉnh hay không. Nếu $p_T(\mathbf{x}) = p_S(\mathbf{x})$, không có gì tách biệt đầu vào nguồn với đầu vào đích, nên trên các đầu vào gộp chung chưa từng dùng khi huấn luyện, bộ phân loại miền chỉ đạt mức đoán ngẫu nhiên ($1/2$ khi $n = m$). Do đó, độ chính xác vượt rõ rệt trên mức ngẫu nhiên chính là bằng chứng cho thấy đầu vào đã dịch chuyển. Phép kiểm tra này được gọi là *kiểm định hai mẫu bằng bộ phân loại* :cite:`Lopez-Paz.Oquab.2017`. Dịch chuyển nhãn thậm chí còn có phép kiểm tra rẻ hơn nữa: chạy bộ phân loại đang triển khai trên các đầu vào đích không nhãn rồi so sánh tần suất nó dự đoán từng lớp với chính các tần suất ấy trên dữ liệu kiểm định nguồn. Một hệ thống đang vận hành cần theo dõi cả hai con số này, bởi sự dịch chuyển phải được nhận diện trước khi có thể hiệu chỉnh.

<!--en:d6423074-->
### Ví dụ hai chiều

<!--en:75ff9b02-->
Hãy quan sát cách phép đánh lại trọng số bằng bộ phân loại miền giải cứu một bộ phân loại tuyến tính trong bài toán 2D có $p_S = \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$, $p_T = \mathcal{N}((2, 0)^\top, \mathbf{I}_2)$ và nhãn thực $y = \mathbf{1}(x_2 > \frac{1}{2}x_1^2 - 1)$. Vì biên quyết định parabol thực sự uốn cong lên trên, đường biên tuyến tính tốt nhất quanh $(0, 0)$ gần như nằm ngang và thất bại thảm hại ở vùng quanh $(2, 0)$. Ta sinh $n = 1{,}000$ điểm nguồn cùng $1{,}000$ điểm đích, khớp bộ phân loại miền logistic $h(\mathbf{x})$ để ước lượng $\beta_i = \exp(h(\mathbf{x}^{(i)}))$, rồi so sánh hồi quy logistic không trọng số, có trọng số tầm quan trọng và có trọng số cắt ngưỡng ($c = 5$):

<!--en:acd3485d-->
Thao tác học nguyên thủy duy nhất của ta là hồi quy logistic có trọng số được huấn luyện bằng hạ gradient. Theo :numref:`subsec_softmax_and_derivatives`, gradient của entropy chéo theo logit chính là phần dư $\sigma(\mathbf{w}^\top \mathbf{x} + b) - y$, nên đánh trọng số ví dụ $i$ bởi $\beta_i$ đơn giản chỉ nhân phần dư của nó với $\beta_i$.

<!--en:0bc3bb7a-->
Trước tiên, ta gộp `X_src` (nhãn miền $z = 0$) và `X_tgt` ($z = 1$) để huấn luyện bộ phân loại miền `(w_h, b_h)` qua `fit_logreg`, đối chiếu logit học được $h(\mathbf{x})$ với log tỷ số Gauss giải tích $2x_1 - 2$, rồi kiểm tra các trọng số tầm quan trọng nguồn `beta` cùng cỡ mẫu hiệu dụng `ess` của chúng. Những dòng cuối cùng lấy mới các đầu vào nguồn và đích để đo tần suất bộ phân loại miền phân biệt đúng hai miền:

<!--en:48c2ce96-->
Trên các đầu vào mới, bộ phân loại miền tách biệt nguồn khỏi đích với độ chính xác khoảng $0.84$ so với mức đoán ngẫu nhiên $0.50$, nên sự dịch chuyển này rất dễ phát hiện. Không bộ phân loại nào có thể làm tốt hơn ở đây: hai phân phối Gauss chỉ khác nhau ở kỳ vọng theo $x_1$, quy tắc tối ưu là $x_1 > 1$ và nó dự đoán đúng với xác suất $\Phi(1) \approx 0.84$, trong đó $\Phi$ là hàm phân phối chuẩn tắc.

<!--en:5a179b8b-->
Tiếp theo, ta huấn luyện `fit_logreg` trên dữ liệu nguồn có nhãn `(X_src, y_src)` dưới ba phương án đánh trọng số (`'unweighted'`, trọng số tầm quan trọng thô `'weighted'` và trọng số cắt ngưỡng `'clipped'` tại mức $5$), rồi đánh giá độ chính xác của từng bộ phân loại trên `X_tgt` và `X_src`:

<!--en:4fdaaa71-->
Để hình dung trực quan vì sao đánh lại trọng số lại cải thiện mạnh mẽ đến vậy, ta vẽ đám mây điểm đích và điểm nguồn (co giãn diện tích dấu chấm nguồn theo `beta`) cùng đường cong parabol thực $x_2 = \frac{1}{2}x_1^2 - 1$ và hai biên quyết định tuyến tính `'unweighted'` và `'weighted'`:

<!--en:4f073357-->
Hãy nhìn vào kết quả: trên đám mây đích đã dịch chuyển, huấn luyện không trọng số chỉ đạt $\sim 50\%$–$60\%$ (tệ hơn cả việc lúc nào cũng đoán lớp đa số ở mức $\sim 70\%$), trong khi đánh lại trọng số tầm quan trọng làm nghiêng biên quyết định tuyến tính dọc theo nhánh phải của đường parabol và nâng độ chính xác trên miền đích lên tới $\sim 95\%$ mà *không* cần một nhãn đích nào.

<!--en:e87f632d-->
Sẽ là sai lầm nếu kết luận rằng ta luôn phải đánh lại trọng số dưới dịch chuyển biến đồng hành. Phép đánh lại trọng số phát huy tác dụng ở đây bởi một đường thẳng không thể uốn theo một đường parabol: mô hình bị sai đặc tả nên buộc phải chọn vùng nào để ưu tiên độ chính xác. Một mô hình đủ linh hoạt để khớp đúng $p(y \mid \mathbf{x})$ tại mọi nơi miền nguồn có dữ liệu sẽ không thu thêm lợi ích gì, vì khi ấy hàm mục tiêu có trọng số và không trọng số có cùng điểm cực tiểu :cite:`Shimodaira.2000`. Các mạng sâu nằm rất gần chế độ này. Một khi chúng được huấn luyện tới mức mất mát huấn luyện thấp, tác động của trọng số tầm quan trọng mờ nhạt dần :cite:`Byrd.Lipton.2019`, và trên bộ kiểm chuẩn WILDS gồm các dịch chuyển thực tế, những phương pháp thiết kế riêng cho dịch chuyển phân phối hiếm khi vượt qua cực tiểu hóa rủi ro thực nghiệm thuần túy :cite:`Koh.Sagawa.Marklund.ea.2021`. Trong thực tế, dịch chuyển biến đồng hành chủ yếu được xử lý bằng cách huấn luyện trên dữ liệu đa dạng hơn và tinh chỉnh trên một lượng nhỏ ví dụ đích có nhãn.

<!--en:7021f174-->
## Hiệu chỉnh dịch chuyển nhãn

<!--en:019d54c4-->
Dưới dịch chuyển nhãn ($p_T(\mathbf{x} \mid y) = p_S(\mathbf{x} \mid y)$ trong khi tỷ lệ các lớp $p_T(y) \neq p_S(y)$ thay đổi), chính đồng nhất thức đánh trọng số tầm quan trọng ở trên sẽ nhân mỗi ví dụ nguồn thuộc lớp $y$ với tỷ số tiên nghiệm lớp $\beta(y) = p_T(y) / p_S(y)$. Vì $p_S(y)$ đã biết từ các nhãn huấn luyện, thách thức duy nhất còn lại là ước lượng tỷ lệ các lớp miền đích $\mathbf{p}_T \in \mathbb{R}^q$ từ dữ liệu đích *không nhãn*.

<!--en:b0619740-->
### Ước lượng tỷ lệ lớp đích qua ma trận nhầm lẫn

<!--en:4b05189b-->
Gọi $\mathbf{C} \in \mathbb{R}^{q \times q}$ là ma trận nhầm lẫn đã chuẩn hóa theo cột của bộ phân loại nguồn từ :numref:`sec_softmax_scratch`, với các phần tử $C_{ij} = P_S(\hat{c} = i \mid y = j)$ được ước lượng trên dữ liệu kiểm định nguồn có nhãn. Vì $\hat{c}$ chỉ là hàm của riêng $\mathbf{x}$ và $p(\mathbf{x} \mid y)$ giữ bất biến dưới dịch chuyển nhãn, đẳng thức $P_T(\hat{c} = i \mid y = j) = C_{ij}$ cũng nghiệm đúng trên miền đích. Theo công thức xác suất đầy đủ, vector $\boldsymbol{\mu} \in \mathbb{R}^q$ gồm tần suất các lớp dự đoán trên đầu vào đích không nhãn thỏa mãn :cite:`Saerens.Latinne.Decaestecker.2002,Lipton.Wang.Smola.2018`

<!--en:46921c63-->
Bất cứ khi nào $\mathbf{C}$ khả nghịch (điều này luôn được đảm bảo nếu bộ phân loại đoán đúng trên một nửa số mẫu của từng lớp, tức $C_{jj} > 1/2$; xem Bài tập :exref:`ex_environment-and-distribution-shift-label-shift-system`), việc giải hệ phương trình tuyến tính cỡ $q \times q$ là $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ sẽ khôi phục tỷ lệ lớp đích chưa biết mà không cần một nhãn đích nào. Hơn nữa, nếu xác suất đầu ra của bộ phân loại nguồn xấp xỉ tốt xác suất hậu nghiệm nguồn $p_S(y \mid \mathbf{x})$ (một yêu cầu chặt hơn hiệu chuẩn lớp đứng đầu trong :numref:`sec_classification`), quy tắc Bayes giúp thích nghi dự đoán của nó sang miền đích ngay lập tức mà không cần tái huấn luyện, chỉ bằng cách cộng độ dịch log tiên nghiệm $\log(\hat{p}_T(y) / p_S(y))$ vào logit của từng lớp.

<!--en:26d47f84-->
Hãy kiểm thử phép nghịch đảo ma trận nhầm lẫn và hiệu chỉnh logit Bayes trên Fashion-MNIST. Trước hết ta huấn luyện `d2l.SoftmaxRegression` trên tập huấn luyện cân bằng và thu thập các logit kiểm định `O`, nhãn `y` cùng lớp dự đoán `pred = O.argmax(axis=1)`:

<!--en:6604117c-->
Tiếp theo, ta chia ngẫu nhiên $10{,}000$ ví dụ kiểm định thành tập kiểm định nguồn `src` gồm $5{,}000$ ảnh (dùng để ước lượng ma trận nhầm lẫn chuẩn hóa theo cột cỡ $10 \times 10$ là `C`) và kho dữ liệu đích `pool`, từ đó lấy ra một tập đích lệch `tgt` trong đó $50\%$ tổng số trang phục là áo sơ mi ($400$ áo sơ mi và $45$ mẫu cho mỗi lớp còn lại), rồi giải `p_hat = np.linalg.solve(C, mu)` từ tần suất dự đoán đích không nhãn `mu`:

<!--en:3840b3cf-->
Cuối cùng, ta thích nghi các dự đoán của bộ phân loại sang phân phối đích ước lượng được bằng cách cộng độ dịch log tiên nghiệm `log_w = np.log(np.maximum(p_hat, 1e-6) / 0.1)` vào các logit đích `O[tgt]`, rồi so sánh độ chính xác trên tập đích trước và sau khi hiệu chỉnh:

<!--en:189e12b9-->
Mặc dù bộ phân loại gốc chỉ dự đoán "áo sơ mi" trên khoảng $\sim 20\%$–$40\%$ số ảnh đích (làm tràn phần còn lại sang các kiểu áo trông tương tự), phép tính $\mathbf{C}^{-1}\boldsymbol{\mu}$ gỡ rối sự nhầm lẫn đó để khôi phục tỷ lệ áo sơ mi sát với mức thực $0.50$ (thường chỉ lệch vài phần trăm, đôi lúc lệch gần một phần mười), và việc cộng $\log(\hat{\mathbf{p}}_T / 0.1)$ vào các logit nâng độ chính xác miền đích thêm khoảng 5 đến 15 điểm phần trăm mà không tốn một nhãn đích hay một bước cập nhật gradient nào.

<!--en:2bef31d8-->
## Dịch chuyển khái niệm và phản hồi

<!--en:d7ef2ea8-->
Khi *dịch chuyển khái niệm* làm biến đổi trực tiếp $p(y \mid \mathbf{x})$, các nhãn lịch sử đã trở nên lỗi thời và không một phép đánh lại trọng số tầm quan trọng nào trên dữ liệu cũ có thể dạy cho mô hình quy tắc gán nhãn mới; việc giám sát liên tục trên một luồng nhỏ các ví dụ mới được gán nhãn cùng tinh chỉnh hoặc tái huấn luyện định kỳ là điều thiết yếu.

<!--en:a75b302b-->
Càng cần thận trọng hơn nữa khi dự đoán của mô hình kích hoạt *những hành động làm biến đổi dữ liệu huấn luyện trong tương lai* (*dự đoán tác tạo* và *vòng lặp phản hồi*). Trong hoạt động tuần tra dự báo tội phạm (:numref:`fig_mdl-clf-feedback-loop`), việc điều thêm lực lượng tuần tra tới các khu phố có mức dự báo tội phạm cao khiến nhiều vụ việc bị ghi nhận tại đó hơn; đưa những hồ sơ bắt giữ mang độ chệch ấy quay ngược vào vòng huấn luyện kế tiếp sẽ củng cố chính dự báo ban đầu thành một vòng lặp mất kiểm soát. Muốn phá vỡ hoặc kiểm định các vòng lặp như vậy, ta cần khám phá ngẫu nhiên hóa hoặc thu thập dữ liệu độc lập, bước qua ranh giới từ học có giám sát thụ động sang *học tăng cường* (:numref:`chap_reinforcement_learning`).

<!--en:d7b0ea77-->
![Một vòng lặp phản hồi mất kiểm soát trong tuần tra dự báo: dự đoán của mô hình định hướng việc phân bổ tuần tra, sự hiện diện của lực lượng tuần tra quyết định nơi vụ việc được ghi nhận, rồi các vụ việc được ghi nhật ký lại trở thành tập dữ liệu huấn luyện cho vòng tiếp theo.](../img/mdl-clf-feedback-loop.svg)

<!--en:30ac03ff-->
## Tóm tắt

<!--en:40d9f9d1-->
Không thể thích nghi sang môi trường triển khai không nhãn nếu thiếu một tính bất biến cấu trúc kết nối phân phối nguồn $p_S(\mathbf{x}, y)$ với phân phối đích $p_T(\mathbf{x}, y)$, được phân tích thành dịch chuyển biến đồng hành ($p(y \mid \mathbf{x})$ cố định khi $p(\mathbf{x})$ trôi dạt), dịch chuyển nhãn ($p(\mathbf{x} \mid y)$ cố định khi $p(y)$ trôi dạt) hoặc dịch chuyển khái niệm ($p(y \mid \mathbf{x})$ trôi dạt). Dưới dịch chuyển biến đồng hành có miền giá chồng lấp, đánh trọng số mất mát nguồn bởi $\beta(\mathbf{x}) = p_T(\mathbf{x})/p_S(\mathbf{x}) \propto \exp(h(\mathbf{x}))$, được ước lượng bằng bộ phân loại miền logistic tách biệt đầu vào nguồn khỏi đầu vào đích không nhãn, sẽ gióng hàng các mô hình sai đặc tả theo đúng rủi ro đích. Dưới dịch chuyển nhãn, nghịch đảo ma trận nhầm lẫn nguồn qua $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ giúp khôi phục tỷ lệ lớp đích từ các dự đoán đích không nhãn và thích nghi trực tiếp các logit đã hiệu chuẩn bằng cách cộng thêm $\log(\hat{\mathbf{p}}_T/\mathbf{p}_S)$. Khi dịch chuyển khái niệm hoặc vòng lặp phản hồi do quyết định tạo ra làm biến đổi chính môi trường, đánh lại trọng số thụ động là không đủ: hệ thống triển khai cần các nhãn đích mới và cơ chế khám phá độc lập.

<!--en:2294243a-->
## Bài tập

<!--en:efe39533-->
1. **Thiếu miền giá.** Giả sử $p_S(\mathbf{x}) = 0$ trên một miền đầu vào $\mathcal{A}$ có xác suất $\pi > 0$ dưới phân phối đích, và $p_S(\mathbf{x}) > 0$ tại mọi nơi còn lại. Định nghĩa $\beta(\mathbf{x}) = p_T(\mathbf{x})/p_S(\mathbf{x})$ ở bên ngoài $\mathcal{A}$.
    1. Hãy chứng minh rằng rủi ro nguồn có trọng số $\mathbb{E}_{(\mathbf{x}, y) \sim p_S}[\beta(\mathbf{x})\, l(f(\mathbf{x}), y)]$ bằng đúng rủi ro đích sau khi đã loại bỏ phần đóng góp của $\mathcal{A}$. Hãy viết số hạng bị khuyết dưới dạng $\pi$ nhân với một kỳ vọng có điều kiện.
    1. Hãy giải thích vì sao không cách chọn trọng số nào trên các ví dụ nguồn có thể khôi phục được số hạng bị khuyết đó. Hãy dựng hai mô hình trùng nhau bên ngoài $\mathcal{A}$, có cùng rủi ro nguồn có trọng số nhưng lại có rủi ro đích khác nhau.

<!--en:56d1269d-->
1. [code] **Khi đánh lại trọng số thất bại.** Đoạn mã trong :numref:`subsec_covariate-shift-correction` (`fit_logreg`, `X_src`, `X_tgt`, `label`) đặt kỳ vọng đích tại $(2, 0)$. Hãy quét kỳ vọng đích qua $(s, 0)$ với $s \in \{0, 0.5, 1, 2, 3, 4, 6\}$, giữ cố định $n = 1000$ và quy tắc gán nhãn.
    1. Với mỗi $s$, hãy báo cáo độ chính xác của bộ phân loại miền $h$ trên dữ liệu gộp tách riêng, rồi diễn giải sự tăng dần của nó theo $s$ dưới góc độ mức độ dễ phát hiện của sự dịch chuyển.
    1. Với mỗi $s$, hãy ghi lại độ chính xác trên tập đích của các mô hình không trọng số, có trọng số, có cắt ngưỡng ($c = 5$) và của quy tắc luôn dự đoán lớp phổ biến nhất trên tập đích. Hãy giải thích vì sao chỉ nhìn vào độ chính xác trên tập đích thì không thể biết liệu đánh lại trọng số có còn hiệu quả ở các giá trị $s$ lớn hay không.
   :exlabel:`ex_environment-and-distribution-shift-when-reweighting-fails`

<!--en:0c928452-->
1. **Hệ phương trình dịch chuyển nhãn.** Gọi $\mathbf{C}$ là ma trận nhầm lẫn chuẩn hóa theo cột của :eqref:`eq_label-shift-system`.
    1. Hãy chứng minh rằng $\mathbf{C}$ khả nghịch bất cứ khi nào $C_{jj} > \frac{1}{2}$ với mọi lớp $j$. Gợi ý: giả sử $\mathbf{v}^\top \mathbf{C} = \mathbf{0}$ với $\mathbf{v} \neq \mathbf{0}$ nào đó, hãy xét cột $j$ ứng với $|v_j|$ lớn nhất và sử dụng tính chất tổng các phần tử trên mỗi cột bằng 1.
    1. Hãy đưa ra ví dụ về một bộ phân loại có ma trận $\mathbf{C}$ suy biến, và mô tả xem $\boldsymbol{\mu}$ vẫn có thể tiết lộ điều gì về $\mathbf{p}_T$ trong trường hợp ấy.
    1. Trong bài toán hai lớp, hãy chứng minh rằng sai số $\delta$ ở tỷ lệ dự đoán dương tính $\mu_1$ làm thay đổi tỷ lệ dương tính ước lượng một lượng bằng $\delta/(C_{11} - C_{10})$. Sử dụng sai số chuẩn $\sqrt{\mu_1 (1 - \mu_1)/m}$ của tỷ lệ ước lượng từ $m$ đầu vào đích, hãy tìm xem ví dụ sàng lọc cần bao nhiêu đầu vào đích để đạt sai số chuẩn bằng 0.01 trên tỷ lệ bệnh nhân ước lượng. Hãy lặp lại phép tính cho một xét nghiệm yếu hơn có $C_{11} = 0.6$ và $C_{10} = 0.4$ trên cùng quần thể đó.
   :exlabel:`ex_environment-and-distribution-shift-label-shift-system`

<!--en:1b4b48e6-->
1. [code] **Trọng số học được so với trọng số thực.** ● Hãy tái sử dụng phép quét trong Bài tập :exref:`ex_environment-and-distribution-shift-when-reweighting-fails` qua các kỳ vọng đích $(s, 0)$.
    1. Hãy suy dẫn log tỷ số thực $\log(p_T(\mathbf{x})/p_S(\mathbf{x}))$ theo hàm của $s$, rồi so sánh nó với hàm $h$ học được tại từng giá trị $s$. Hãy giải thích vì sao bộ phân loại miền có thể đạt độ chính xác rất cao khi $s$ lớn dù $h$ lệch xa khỏi log tỷ số thực.
    1. Hãy chứng minh rằng dưới phân phối nguồn, các trọng số thực thỏa mãn $\mathbb{E}[\beta(\mathbf{x})] = 1$ và $\mathbb{E}[\beta(\mathbf{x})^2] = e^{s^2}$, sao cho khi $n$ lớn thì cỡ mẫu hiệu dụng của chúng xấp xỉ $n e^{-s^2}$. Hãy tính giá trị này với $n = 1000$ và $s = 1, 2, 3$.
    1. Với mỗi $s$, hãy tính cỡ mẫu hiệu dụng của các trọng số thực và của các trọng số học được ngay trên mẫu nguồn thực tế. Hãy giải thích vì sao tại $s = 2$ giá trị tính trên mẫu thường lớn hơn nhiều so với $1000\, e^{-4} \approx 18$, và điều này có ý nghĩa gì khi đánh giá độ tin cậy của phép khớp có trọng số chỉ dựa trên mẫu. Cắt ngưỡng tại $c = 5$ có khắc phục được sự thiếu hụt dữ liệu đó không?
   :exlabel:`ex_environment-and-distribution-shift-learned-true-weights`

<!--en:1ddf9dad-->
1. **Giả định dịch chuyển nhìn từ dữ liệu không nhãn.** ● Trong một miền nguồn nhị phân, $p_S(y = 1) = p_S(y = 0) = \frac{1}{2}$, còn đầu vào vô hướng thỏa mãn $x \mid y = 1 \sim \mathcal{N}(1, 1)$ và $x \mid y = 0 \sim \mathcal{N}(-1, 1)$. Suy ra $p_S(y = 1 \mid x) = 1/(1 + \exp(-2x))$. Các đầu vào đích không nhãn tuân theo phân phối hỗn hợp

   $$p_T(x) = 0.8\, \mathcal{N}(x; 1, 1) + 0.2\, \mathcal{N}(x; -1, 1).$$

    1. Giả sử xảy ra dịch chuyển nhãn. Hãy tìm $p_T(y = 1)$ và ngưỡng trên $x$ của bộ phân loại đích tối ưu Bayes.
    1. Ngược lại, giả sử xảy ra dịch chuyển biến đồng hành với cùng phân phối $p_T(x)$ đó. Hãy tính bằng số $p_T(y = 1)$ và nêu ngưỡng tối ưu Bayes.
    1. Hãy dùng kết quả vừa tìm được để giải thích vì sao không một thống kê nào tính từ mẫu đích không nhãn có thể quyết định xem phép hiệu chỉnh nào trong hai phép hiệu chỉnh của mục này là phù hợp.

<!--en:df536fb8-->
[Thảo luận](https://d2l.discourse.group/t/105)

<!--en:2b5f0b30-->
Môi trường và dịch chuyển phân phối: biến đồng hành, nhãn và khái niệm<br>**phân tích phân phối đồng thời · dịch chuyển biến đồng hành · đánh trọng số tỷ số mật độ · bộ phân loại miền · nghịch đảo dịch chuyển nhãn · vòng lặp phản hồi**

<!--en:2dfa0987-->
::: {.slide title="Khi độ chính xác kiểm tra cao lại sụp đổ lúc triển khai"}

<!--en:94f4a38d-->
[Khoảng cách triển khai]{.kicker}

<!--en:a0f00715-->
Mọi đảm bảo thống kê trong §{chap_classification_generalization} đều giả định rằng dữ liệu triển khai đến từ đúng cùng một phân phối $p_S(\mathbf{x}, y)$ như các tập huấn luyện và kiểm tra. Trong thực tế, phân phối triển khai $p_T(\mathbf{x}, y)$ trôi dạt không ngừng:

<!--en:a0c9122d-->
- **Dịch chuyển thụ động và chủ động:** Máy ảnh cùng máy quét bệnh viện được nâng cấp (ảnh chụp $\to$ tranh vẽ), dịch bệnh theo mùa làm đảo lộn tỷ lệ lưu hành bệnh qua đêm, và các quy tắc quyết định khi triển khai kích hoạt sự thích nghi có tính toán của con người (*định luật Goodhart*: duyệt vay theo giày tây Oxford khiến người vay đổi giày mà không làm giảm rủi ro vỡ nợ).

<!--en:cb8fed40-->
::: {.slide title="Vì sao thích nghi không nhãn cần các giả định bất biến"}

<!--en:09e25449-->
[Tính bất khả thi của chuyển giao không giả định]{.kicker}

<!--en:d69db0cf-->
Khi triển khai, ta quan sát các ví dụ **nguồn** có nhãn $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n \sim p_S(\mathbf{x}, y)$ và các đầu vào **đích không nhãn** $\{\tilde{\mathbf{x}}^{(j)}\}_{j=1}^m \sim p_T(\mathbf{x})$:

<!--en:7899ced6-->
- **Phản ví dụ lật nhãn đối kháng:** Giả sử $p_T(\mathbf{x}) = p_S(\mathbf{x})$, trong khi các nhãn có điều kiện âm thầm tráo đổi qua đêm ($p_T(y = \text{cat} \mid \mathbf{x}) = p_S(y = \text{dog} \mid \mathbf{x})$).

<!--en:3d84c082-->
- **Không thể nhận diện từ đầu vào không nhãn:** Vì $p_T(\mathbf{x}) = p_S(\mathbf{x})$, không phép kiểm định nào trên đầu vào đích không nhãn có thể phát hiện ra sự tráo đổi ấy (độ chính xác nguồn $100\%$, độ chính xác đích $\to 0\%$).

<!--en:e43a2351-->
::: {.slide title="Hai cách phân tích nhân tử xác định ba chế độ dịch chuyển"}

<!--en:7405723d-->
[Phân loại dịch chuyển phân phối]{.kicker}

<!--en:6a97d696-->
Mọi phân phối đồng thời $p(\mathbf{x}, y)$ đều phân tích được theo hai chiều nhân quả:

<!--en:a3d5fbba-->
- **Dịch chuyển biến đồng hành ($\mathbf{x} \to y$):** $p(\mathbf{x})$ trôi dạt trong khi $p(y \mid \mathbf{x})$ giữ bất biến (ví dụ ảnh chụp $\to$ tranh hoạt hình).

<!--en:9bb1fb78-->
- **Dịch chuyển nhãn ($y \to \mathbf{x}$):** $p(y)$ trôi dạt trong khi $p(\mathbf{x} \mid y)$ giữ bất biến (ví dụ đợt bùng phát cúm mùa đông).

<!--en:9cd2161c-->
- **Dịch chuyển khái niệm:** Bản thân quy tắc có điều kiện $p(y \mid \mathbf{x})$ trôi dạt theo địa lý hoặc thời gian ("soda" so với "pop").

<!--en:bc394a6a-->
::: {.slide title="So sánh hình học ba chế độ dịch chuyển"}

<!--en:08a4baa3-->
[Mật độ đầu vào 1D và biên quyết định Bayes tối ưu]{.kicker}

<!--en:909db329-->
Mật độ đồng thời $p(x, y)$ ở miền nguồn (trên) so với miền đích (dưới); đường chấm chấm là biên tối ưu Bayes:

<!--en:96f65616-->
- **Dịch chuyển biến đồng hành (trái):** $p(x)$ dịch sang phải trong khi $p(y \mid x)$ và biên Bayes đứng yên, nhưng một mô hình sai đặc tả được khớp tại nơi $p_S(x)$ dày đặc vẫn có thể thất bại tại nơi $p_T(x)$ tập trung.

<!--en:c3af0068-->
- **Dịch chuyển nhãn (giữa) và dịch chuyển khái niệm (phải):** Thay đổi $p(y)$ đẩy biên về phía lớp hiếm hơn qua $p(y \mid x) \propto p(x \mid y)p(y)$; dịch chuyển khái niệm làm biến đổi trực tiếp $p(y \mid x)$.

<!--en:b12f28a4-->
::: {.slide title="Chi tiết về dịch chuyển biến đồng hành và dịch chuyển nhãn"}

<!--en:4f8a2437-->
[Vì sao mô hình sai đặc tả cần đánh lại trọng số]{.kicker}

<!--en:28d2d95a-->
- **Dịch chuyển biến đồng hành ($p(y \mid \mathbf{x})$ cố định):** Nếu lớp hàm $\mathcal{F}$ chứa hàm thực $p(y \mid \mathbf{x})$, việc khớp trên vô hạn dữ liệu nguồn sẽ tối ưu ở mọi nơi. Ngược lại, một mô hình hạn chế (dùng đường thẳng cho đường biên cong) sẽ hy sinh độ chính xác tại những vùng $p_S(\mathbf{x})$ nhỏ.

<!--en:62049350-->
- **Dịch chuyển nhãn ($p(\mathbf{x} \mid y)$ cố định):** Thích nghi chỉ cần ước lượng **$q$ tỷ lệ lớp** $p_T(y)$, không cần tỷ số mật độ trên $\mathbb{R}^d$.

<!--en:ff172ae8-->
::: {.slide title="Dịch chuyển khái niệm: khi quy tắc gán nhãn thay đổi"}

<!--en:cb46dc40-->
[Trôi dạt theo địa lý và thời gian]{.kicker}

<!--en:2a51ddf3-->
- **Ngữ nghĩa nhãn biến đổi:** Trong dịch chuyển khái niệm, chính phân phối có điều kiện $p(y \mid \mathbf{x})$ thay đổi: cùng các đặc trưng sản phẩm hoặc mô tả đồ uống được gán nhãn `"pop"` ở vùng Trung Tây, `"soda"` ở vùng Đông Bắc và `"coke"` ở miền Nam Hoa Kỳ.

<!--en:6453997c-->
- **Vì sao đầu vào không nhãn không chữa được dịch chuyển khái niệm:** Khi $p(y \mid \mathbf{x})$ trôi dạt mà không làm đổi $p(\mathbf{x})$, các nhãn lịch sử đã lỗi thời; muốn thích nghi buộc phải thu thập đều đặn một dòng nhãn đích mới và liên tục tinh chỉnh hoặc tái huấn luyện.

<!--en:8a275c23-->
::: {.slide title="Đánh trọng số tầm quan trọng dưới dịch chuyển biến đồng hành"}

<!--en:a81010f9-->
[Gióng hàng huấn luyện miền nguồn với rủi ro miền đích]{.kicker}

<!--en:ef9f61c4-->
Dưới dịch chuyển biến đồng hành ($p_T(y \mid \mathbf{x}) = p_S(y \mid \mathbf{x}) = p(y \mid \mathbf{x})$) kèm điều kiện chồng lấp miền giá ($p_S(\mathbf{x}) > 0$ tại mọi nơi có $p_T(\mathbf{x}) > 0$), rủi ro đích được viết lại thành kỳ vọng có trọng số trên $p_S$ (Shimodaira, 2000):

<!--en:c25c175a-->
- **ERM có trọng số:** Trên $n$ ví dụ nguồn có nhãn, cực tiểu hóa $\frac{1}{n}\sum_{i=1}^n \beta_i\,l(f(\mathbf{x}^{(i)}), y^{(i)})$.

<!--en:792928be-->
::: {.slide title="Chồng lấp miền giá, bùng nổ đuôi phải và cắt ngưỡng trọng số"}

<!--en:f868944a-->
[Phương sai và cỡ mẫu hiệu dụng]{.kicker}

<!--en:8cbc7d28-->
Đánh trọng số tầm quan trọng đối mặt với hai nguy cơ thống kê căn bản:

<!--en:6fff7f6c-->
- **Thiếu miền giá ($p_S(\mathbf{x}) = 0$ tại nơi $p_T(\mathbf{x}) > 0$):** Nếu nhóm đối chứng nguồn chỉ gồm người 20 tuổi trong khi bệnh nhân đích là người 70 tuổi, $\beta(\mathbf{x})$ không xác định và không phép đánh trọng số nào trên nhóm 20 tuổi có thể tạo ra dữ liệu của nhóm 70 tuổi.

<!--en:3471f16d-->
- **Bùng nổ trọng số và cỡ mẫu hiệu dụng ($n_{\text{eff}}$):** Với $p_S = \mathcal{N}(0,1)$ và $p_T = \mathcal{N}(2,1)$, đại lượng $\beta(x_1) = e^{2x_1 - 2}$ vọt lên $55$ tại $x_1 = 3$, làm suy sụp:
  $$n_{\mathrm{eff}} = \frac{\big(\sum_{i=1}^n \beta_i\big)^2}{\sum_{i=1}^n \beta_i^2} \ll n$$

<!--en:e438db2a-->
- **Cắt ngưỡng trọng số:** Chặn trần $\tilde{\beta}_i = \min(\beta_i, c)$ (ví dụ $c = 5$) chấp nhận một độ chệch nhỏ để giảm mạnh phương sai.

<!--en:136979a0-->
::: {.slide title="Ước lượng tỷ số mật độ thông qua bộ phân loại miền"}

<!--en:93c25ad8-->
[Tránh bài toán ước lượng mật độ nhiều chiều]{.kicker}

<!--en:b5d2e64d-->
Thay vì ước lượng riêng rẽ $p_S(\mathbf{x})$ và $p_T(\mathbf{x})$ trong $\mathbb{R}^d$, hãy gộp $n$ đầu vào nguồn ($z = 0$) với $m$ đầu vào đích không nhãn ($z = 1$) rồi huấn luyện một **bộ phân loại miền** logistic $P(z = 1 \mid \mathbf{x}) = \sigma(h(\mathbf{x}))$:

<!--en:28df1aa0-->
- **Công thức tỷ số mật độ trực tiếp:** $\beta(\mathbf{x}) = \frac{n}{m}\exp(h(\mathbf{x})) \propto \exp(h(\mathbf{x}))$, **không cần nhãn đích nào**.

<!--en:e65227a4-->
::: {.slide title="Bài toán kiểm chuẩn dịch chuyển biến đồng hành 2D: thiết lập"}

<!--en:a50ab8b3-->
[Biên thực hình parabol dưới phân phối Gauss dịch chuyển]{.kicker}

<!--en:b65ccb42-->
Đặt $p_S = \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$, $p_T = \mathcal{N}((2, 0)^\top, \mathbf{I}_2)$ và quy tắc bất biến thực $y = \mathbf{1}(x_2 > \frac{1}{2}x_1^2 - 1)$:

<!--en:573e3f4a-->
::: {.slide title="Huấn luyện bộ phân loại miền và trọng số tầm quan trọng"}

<!--en:a50ab8b3-2-->
[Biên thực hình parabol dưới phân phối Gauss dịch chuyển]{.kicker}

<!--en:748d079d-->
Gộp `X_src` ($z = 0$) và `X_tgt` ($z = 1$) giúp ước lượng log tỷ số mật độ $h(\mathbf{x})$, các trọng số nguồn $\beta_i = \exp(h(\mathbf{x}^{(i)}))$ cùng cỡ mẫu hiệu dụng của chúng:

<!--en:729b2237-->
::: {.slide title="Bộ phân loại miền khôi phục log tỷ số mật độ"}

<!--en:a50ab8b3-3-->
[Biên thực hình parabol dưới phân phối Gauss dịch chuyển]{.kicker}

<!--en:3bca8e64-->
- **Log tỷ số và cắt ngưỡng:** Hàm học được $h(\mathbf{x}) \approx 2x_1 - 2$ khớp với $\log(p_T/p_S)$, trong khi cắt ngưỡng $\beta_i \le 5$ nâng $n_{\mathrm{eff}}$ lên $\sim 200$.

<!--en:a8f9c840-->
- **Phát hiện dịch chuyển:** Độ chính xác phân loại miền trên dữ liệu tách riêng $\approx 0.84$ khớp với mức trần Bayes $\Phi(1) \approx 0.84$ (so với mức ngẫu nhiên $0.50$).

<!--en:fd881cc7-->
::: {.slide title="Hồi quy logistic có trọng số tầm quan trọng"}

<!--en:871ff5c1-->
[ERM không trọng số, có trọng số tầm quan trọng và có cắt ngưỡng]{.kicker}

<!--en:71c34a45-->
Đánh trọng số phần dư gradient của từng ví dụ nguồn bởi $\beta_i = \exp(h(\mathbf{x}^{(i)}))$ bên trong `fit_logreg`:

<!--en:8501e968-->
::: {.slide title="Hồi quy logistic có trọng số nâng cao độ chính xác miền đích"}

<!--en:871ff5c1-2-->
[ERM không trọng số, có trọng số tầm quan trọng và có cắt ngưỡng]{.kicker}

<!--en:7de4b298-->
Đánh lại trọng số nâng độ chính xác miền đích từ $\sim 50\%$–$60\%$ lên $\sim 95\%$ mà không dùng một nhãn đích nào:

<!--en:5beb1ee8-->
::: {.slide title="Trọng số tầm quan trọng làm nghiêng biên quyết định tuyến tính ra sao"}

<!--en:cf7f8ecb-->
[Hiệu ứng hình học của hiệu chỉnh dịch chuyển biến đồng hành]{.kicker}

<!--en:5a38eb1c-->
Vẽ đám mây nguồn (diện tích hình tròn $\propto \beta_i$), đám mây đích đã dịch chuyển (màu cam) cùng các biên tuyến tính khớp được giúp giải thích cú nhảy vọt từ $35$ đến $45$ điểm độ chính xác:

<!--en:884d1431-->
- **Biên tuyến tính không trọng số (màu lục):** Khớp đáy đường parabol quanh $(0, 0)$ bằng một đường gần như nằm ngang ($x_2 \approx -0.6$), phân loại sai gần một nửa đám mây đích quanh $(2, 0)$.

<!--en:7b67bb2b-->
- **Biên có trọng số tầm quan trọng (màu đỏ):** Giảm trọng số các điểm ở vùng $x_1 \le 0$ và nhấn mạnh các điểm nguồn ở đuôi bên phải ($x_1 > 1$), làm nghiêng đường thẳng ôm sát nhánh phải của parabol nơi dữ liệu đích tập trung.

<!--en:4968e2d5-->
::: {.slide title="Hiệu chỉnh dịch chuyển nhãn qua ma trận nhầm lẫn"}

<!--en:3ff023dc-->
[Ước lượng dịch chuyển hộp đen (BBSE / Saerens và cộng sự)]{.kicker}

<!--en:1a9a84b4-->
Dưới **dịch chuyển nhãn** ($p_T(\mathbf{x} \mid y) = p_S(\mathbf{x} \mid y)$, $p_T(y) \neq p_S(y)$), làm thế nào để ước lượng tiên nghiệm đích chưa biết $\mathbf{p}_T \in \mathbb{R}^q$ từ các đầu vào đích **không nhãn**?

<!--en:dc78cf53-->
- **Tính bất biến của ma trận nhầm lẫn chuẩn hóa theo cột $\mathbf{C}$:** Vì $p(\mathbf{x} \mid y)$ bất biến nên $C_{ij} = P(\hat{c}(\mathbf{x}) = i \mid y = j)$ giống hệt nhau trên cả nguồn và đích.

<!--en:c8fb6fcf-->
- **Công thức xác suất đầy đủ trên tần suất dự đoán miền đích $\boldsymbol{\mu}$:**
  $$\mu_i = P_T(\hat{c}(\mathbf{x}) = i) = \sum_{j=1}^q C_{ij}\,p_T(y = j) \iff \mathbf{C}\,\mathbf{p}_T = \boldsymbol{\mu}$$

<!--en:3576789e-->
::: {.slide title="Nghịch đảo C để khôi phục tỷ lệ lớp miền đích"}

<!--en:15753c27-->
[Ví dụ lâm sàng minh họa và điều kiện khả nghịch]{.kicker}

<!--en:45e63f26-->
Bất cứ khi nào $\mathbf{C}$ khả nghịch (được đảm bảo nếu recall từng lớp $C_{jj} > 1/2$), giải hệ $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ sẽ khôi phục tiên nghiệm lớp đích mà không cần nhãn đích nào:

<!--en:d0321a42-->
- **Ví dụ lâm sàng minh họa (độ nhạy $90\%$, tỷ lệ FPR $5\%$):** Khi một phòng khám mùa đông ghi nhận $\mu_2 = 13.5\%$ ca cảnh báo dương tính:
  $$0.05(1 - p) + 0.90p = 0.135 \implies 0.85p = 0.085 \implies p = 0.10$$
  gỡ rối được tỷ lệ lưu hành cúm thực sự $10\%$ ra khỏi $4.5\%$ báo động giả và $1\%$ ca bỏ sót.

<!--en:3eae04ad-->
::: {.slide title="Gỡ rối dịch chuyển nhãn trên Fashion-MNIST"}

<!--en:e1e70e85-->
[Áo sơ mi tăng vọt lên 50% và hiệu chỉnh logit Bayes tức thì]{.kicker}

<!--en:02f1364c-->
Ước lượng $\mathbf{C}$ trên $5{,}000$ ảnh kiểm định cân bằng rồi kiểm thử trên một tập đích không nhãn nơi **tỷ lệ áo sơ mi tăng vọt từ $10\%$ lên $50\%$**:

<!--en:e65a3660-->
::: {.slide title="Hiệu chỉnh logit Bayes tức thì"}

<!--en:e1e70e85-2-->
[Áo sơ mi tăng vọt lên 50% và hiệu chỉnh logit Bayes tức thì]{.kicker}

<!--en:33175287-->
- **Hiệu chỉnh logit Bayes tức thì:** Cộng $\log\frac{\hat{p}_T(y)}{p_S(y)}$ vào từng logit lớp giúp nâng độ chính xác miền đích thêm $\sim 5\text{--}15$ điểm mà không cần bước cập nhật gradient nào.

<!--en:b7e348e3-->
- **Không cần tái huấn luyện:** Trọng số mô hình nguồn giữ cố định; chỉ các xác suất tiên nghiệm lớp dịch chuyển.

<!--en:a11dc798-->
::: {.slide title="Dịch chuyển khái niệm và vòng lặp phản hồi tác tạo"}

<!--en:a3c2dd61-->
[Khi mô hình tự làm biến đổi môi trường của chính nó]{.kicker}

<!--en:fc31d780-->
Trong các hệ thống kỹ thuật–xã hội đang vận hành, dự đoán không chỉ quan sát thế giới một cách thụ động mà còn kích hoạt các **hành động** làm biến đổi phân phối dữ liệu tương lai (*dự đoán tác tạo*):

<!--en:a471d16c-->
- **Vòng lặp phản hồi mất kiểm soát trong tuần tra dự báo:** Dự báo tội phạm cao ở khu phố $A$ khiến lực lượng tuần tra được điều thêm tới $A$; sự hiện diện dày hơn ghi nhận nhiều vi phạm nhỏ hơn ở $A$ trong khi bỏ trống khu phố $B$; tái huấn luyện trên nhật ký bắt giữ càng củng cố thiên kiến ban đầu.

<!--en:66418113-->
- **Phá vỡ vòng lặp phản hồi:** Đánh lại trọng số tầm quan trọng thụ động không thể sửa chữa dữ liệu đã bị chính quyết định của mô hình sàng lọc mất; việc kiểm định đòi hỏi khám phá ngẫu nhiên hóa (tay máy đánh bạc / học tăng cường) hoặc đo lường kết cục độc lập.

<!--en:231ae278-->
::: {.slide title="Kiểm tra khái niệm: chẩn đoán và khắc phục dịch chuyển phân phối"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:bd9216d9-->
Hãy kiểm tra khả năng chẩn đoán và mức độ hiểu biết toán học của bạn về dịch chuyển phân phối:

<!--en:f09d1907-->
1. **Phân loại dịch chuyển:** Hãy xác định mỗi tình huống sau thuộc *dịch chuyển biến đồng hành*, *dịch chuyển nhãn* hay *dịch chuyển khái niệm*: *(a)* nâng cấp camera trạm thu phí cao tốc lên độ tương phản cao hơn; *(b)* một đợt nắng nóng mùa hè làm tỷ trọng đơn đặt hàng xăng-đan trên cửa hàng trực tuyến tăng gấp ba; *(c)* cẩm nang tâm thần học sửa đổi tiêu chuẩn chẩn đoán cho một hội chứng.

<!--en:1189f46d-->
2. **Tỷ số trọng số tầm quan trọng:** Trong ví dụ Gauss 2D có $\beta(\mathbf{x}) = \exp(2x_1 - 2)$, một điểm nguồn tại $(3, 0)$ mang trọng số lớn gấp bao nhiêu lần so với điểm nguồn tại $(1, 0)$, và tỷ lệ cỡ mẫu hiệu dụng lý thuyết khi $n$ lớn là $n_{\text{eff}} / n = 1 / \mathbb{E}_S[\beta^2]$ bằng bao nhiêu ứng với khoảng cách dịch chuyển $s = 2$ ($\mathbb{E}_S[\beta^2] = e^{s^2}$)?

<!--en:5e562342-->
3. **Tính bất khả nhận diện khi thiếu tri thức nhân quả (Bài tập 5):** Nếu các đầu vào đích không nhãn $x$ dịch chuyển về phía giá trị dương, liệu có phép kiểm định thống kê nào trên đầu vào đích không nhãn cho bạn biết đã xảy ra *dịch chuyển biến đồng hành* hay *dịch chuyển nhãn* không?

<!--en:667fad3d-->
**Đáp án:** **(1)** *(a)* Dịch chuyển biến đồng hành ($p(\mathbf{x})$ đổi, danh tính phương tiện $p(y\mid\mathbf{x})$ cố định); *(b)* Dịch chuyển nhãn ($p(y)$ đổi, ảnh sản phẩm $p(\mathbf{x}\mid y)$ cố định); *(c)* Dịch chuyển khái niệm ($p(y\mid\mathbf{x})$ đổi). **(2)** $\beta(3,0) = e^4 \approx 54.6$ so với $\beta(1,0) = e^0 = 1$ (trọng số lớn gấp $54.6\times$); về lý thuyết $n_{\mathrm{eff}} \approx n e^{-s^2} = 1000 e^{-4} \approx 18.3$ ví dụ hiệu dụng. **(3)** Không: cùng một phân phối biên đích $p_T(x)$ có thể phát sinh từ việc $p_T(x)$ dịch chuyển khi $p(y\mid x)$ cố định (lúc này ngưỡng tối ưu giữ nguyên) hoặc từ việc $p_T(y=1)$ tăng lên khi $p(x\mid y)$ cố định (lúc này ngưỡng tối ưu dịch chuyển). Muốn chọn đúng phép hiệu chỉnh buộc phải dựa vào tri thức nhân quả của miền bài toán.

<!--en:4da51157-->
::: {.slide title="Tóm tắt: các chế độ dịch chuyển phân phối và phép hiệu chỉnh"}

<!--en:27de615d-->
[Tóm tắt mục]{.kicker}

<!--en:1787017a-->
| Chế độ dịch chuyển | Nhân tử bất biến | Thuật toán hiệu chỉnh | Điều kiện cốt lõi và cạm bẫy |

<!--en:13851209-->
| **Dịch chuyển biến đồng hành** | $p(y \mid \mathbf{x})$ cố định ($p(\mathbf{x})$ đổi) | ERM có trọng số $\beta(\mathbf{x}) = \frac{p_T(\mathbf{x})}{p_S(\mathbf{x})} \propto \exp(h(\mathbf{x}))$ từ bộ phân loại miền logistic | Cần chồng lấp miền giá ($p_S > 0$ nơi $p_T > 0$); cắt ngưỡng $\min(\beta_i, c)$ để bảo toàn $n_{\mathrm{eff}}$ |

<!--en:699ea068-->
| **Dịch chuyển nhãn** | $p(\mathbf{x} \mid y)$ cố định ($p(y)$ đổi) | Giải $\mathbf{C}\,\hat{\mathbf{p}}_T = \boldsymbol{\mu}$ tìm tiên nghiệm đích; đánh trọng số $\hat{p}_T(y)/p_S(y)$ hoặc dịch logit $+\log\frac{\hat{p}_T(y)}{p_S(y)}$ | Cần ma trận nhầm lẫn nguồn $\mathbf{C}$ khả nghịch (đảm bảo nếu recall từng lớp $C_{jj} > 1/2$) |

<!--en:f2083461-->
| **Dịch chuyển khái niệm** | Không nhân tử nào ($p(y \mid \mathbf{x})$ đổi) | Giám sát liên tục trên dữ liệu đích gán nhãn mới + tinh chỉnh / tái huấn luyện định kỳ | Đầu vào đích không nhãn không thể phát hiện dịch chuyển khái niệm khi $p(\mathbf{x})$ không đổi |

<!--en:e8a7654e-->
| **Vòng lặp phản hồi** | Tác tạo: hành động mô hình làm đổi $p_T(\mathbf{x}, y)$ | Thu thập dữ liệu đối chứng độc lập không qua bộ lọc quyết định của mô hình; dùng khám phá ngẫu nhiên | Tái huấn luyện trên nhật ký bị mô hình kiểm duyệt tạo vòng lặp tự củng cố mất kiểm soát |
