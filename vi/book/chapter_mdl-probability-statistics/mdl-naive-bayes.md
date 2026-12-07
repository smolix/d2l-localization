<!--en:abc623fb-->
# Bayes ngây thơ

<!--en:2528f4d3-->
Trong :numref:`sec_softmax_concise`, ta đã huấn luyện hồi quy softmax trên Fashion-MNIST bằng cách chạy hạ gradient trực tiếp trên xác suất của nhãn khi biết ảnh. Mô hình đó khớp 7850 tham số (một trọng số cho mỗi cặp điểm ảnh và lớp, cộng thêm mười hệ số bù), đạt độ chính xác khoảng 83% và vượt qua bài kiểm tra hiệu chuẩn của :numref:`sec_classification`. Thế nhưng hạ gradient không phải con đường duy nhất để xây dựng một bộ phân loại. Thay vào đó, ta có thể mô tả cách từng lớp sinh ra các bức ảnh của nó – nắm bắt hình dáng điển hình của một chiếc áo khoác hay một đôi dép – rồi để quy tắc Bayes đảo ngược mô tả ấy thành dự đoán nhãn. Hướng tiếp cận thay thế này hoạt động hiệu quả tới đâu, và ta phải đánh đổi điều gì khi chọn nó?

<!--en:1430b057-->
Trở ngại trước mắt là quy mô tổ hợp. Mô tả hình dáng những chiếc áo khoác đồng nghĩa với việc gán xác suất cho mọi bức ảnh khả dĩ. Ngay cả khi ta giản lược mỗi điểm ảnh về một bit duy nhất (có mực hoặc trắng), số lượng bức ảnh kích thước $28\times28$ khả dĩ vẫn lớn hơn nhiều số nguyên tử trong vũ trụ quan sát được, trong khi ta chỉ có 60 000 ảnh huấn luyện. Bộ phân loại *Bayes ngây thơ* (naive Bayes) lách qua trở ngại này chỉ bằng một giả thiết táo bạo duy nhất: một khi đã biết nhãn lớp, các đặc trưng không còn cho biết thêm bất kỳ thông tin gì về nhau nữa.

<!--en:50359633-->
Ý tưởng này bắt nguồn từ công trình tiên phong của Maron về phân loại văn bản theo các từ xuất hiện bên trong :cite:`Maron.1961`, và đứng sau các bộ lọc thư rác suốt thập niên 1990 :cite:`Sahami.Dumais.Heckerman.ea.1998`. Dưới giả thiết độc lập, một bộ lọc thư rác chỉ cần biết tần suất từng từ xuất hiện trong thư rác so với thư thường, còn bộ phân loại trang phục chỉ cần biết tần suất từng điểm ảnh có mực trong mỗi lớp. Việc huấn luyện rút gọn về phép đếm, và việc dự đoán rút gọn về phép nhân.

<!--en:5dfbbf4b-->
Bayes ngây thơ là bộ phân loại *sinh* (generative classifier) đơn giản nhất, được xây dựng từ mô hình mô tả cách từng lớp tạo ra dữ liệu đầu vào của nó. Mô hình khớp xong chỉ sau một lượt duyệt dữ liệu duy nhất mà không cần bộ tối ưu hóa, đồng thời xử lý gọn gàng các đặc trưng bị khuyết chỉ bằng cách bỏ qua những nhân tử tương ứng. Giả thiết độc lập của nó hiển nhiên là sai đối với dữ liệu ảnh cũng như phần lớn dữ liệu thực tế, và không một mô hình nào khác minh họa rõ nét bằng nó tác động của một giả thiết độc lập sai lệch lên quyết định phân loại cũng như độ tin cậy của xác suất dự đoán.

<!--en:052c1db3-->
Mục này đóng vai trò nghiên cứu tình huống tổng hợp của toàn chương. Sau các cận khái quát trong :numref:`sec_mdl-generalization-bounds`, phần toán học ở đây rất nhẹ nhàng; giá trị cốt lõi nằm ở chỗ quy tụ các công cụ của cả chương vào cùng một mô hình cụ thể. Hợp lý cực đại khớp tham số, phân phối hậu nghiệm Beta làm trơn chúng, kỹ thuật bootstrap gắn thanh sai số cho độ chính xác và phép kiểm tra độ tin cậy thẩm định các xác suất dự đoán.

<!--en:f2b9cc2a-->
Bản lập trình dưới đây chỉ dùng NumPy thuần túy; framework học sâu chỉ cung cấp bộ nạp dữ liệu.

<!--en:f509a7a0-->
## Quy tắc Bayes cho bài toán phân loại

<!--en:baf7914a-->
Có hai con đường dẫn tới xác suất của nhãn khi biết đầu vào. Ở phần đầu cuốn sách, ta đã học trực tiếp xác suất đó. Tại đây ta đi theo con đường gián tiếp thông qua mô hình sinh đầu vào, tìm hiểu vì sao bài toán tổng quát hoàn toàn bất khả tính và biến nó thành khả thi nhờ giả thiết đã đặt tên cho bộ phân loại này.

<!--en:23886dc9-->
### Hướng tiếp cận sinh

<!--en:55333ae3-->
Một bộ phân loại gán nhãn $y\in\{1,\ldots,K\}$ cho đầu vào $\mathbf x$. Nếu biết phân phối hậu nghiệm thực $p(y\mid\mathbf x)$ (xác suất của từng nhãn khi biết đầu vào), quy tắc quyết định đúng thường xuyên nhất đơn giản là chọn nhãn có xác suất cao nhất:

<!--en:2adc04ad-->
Với Fashion-MNIST, $K=10$. Nếu mỗi điểm trong 784 điểm ảnh được ghi nhận dưới dạng nhị phân có mực hoặc trắng, $\mathbf x$ là một trong $2^{784}$ mẫu nhị phân. Vì $784\log_{10}2=236.0$ nên con số đó lên tới khoảng $10^{236}$ bức ảnh phân biệt. Một bảng tra cứu trực tiếp $p(y\mid\mathbf x)$ sẽ cần một hàng cho mỗi mẫu nhị phân, và 60 000 ảnh huấn luyện sẽ bỏ trống gần như toàn bộ bảng.

<!--en:78c00ee4-->
Quy tắc Bayes (:numref:`sec_mdl-joint-distributions`) viết lại xác suất hậu nghiệm thành $p(y\mid\mathbf x)=p(\mathbf x\mid y)\,p(y)/p(\mathbf x)$. Vì mẫu số $p(\mathbf x)$ không phụ thuộc vào $y$ nên nó không làm thay đổi lớp nào đạt cực đại:

<!--en:804afcdf-->
Ứng với mỗi lớp, bộ phân loại nhân độ hợp lý của bức ảnh dưới lớp đó với tần suất phổ biến chung của lớp. Ta gọi tích $p(\mathbf x\mid y)\,p(y)$ là *tử số Bayes*. Chia $K$ tử số này cho tổng của chúng sẽ khôi phục lại mẫu số $p(\mathbf x)$ và thu được phân phối hậu nghiệm đầy đủ.

<!--en:5e9fcc3d-->
Công thức này chia các phương pháp phân loại thành hai họ lớn. *Bộ phân loại sinh* mô hình hóa cách dữ liệu đầu vào của từng lớp hình thành bằng cách kết hợp phân phối có điều kiện theo lớp $p(\mathbf x\mid y)$ với tiên nghiệm lớp $p(y)$ rồi áp dụng quy tắc Bayes. Ngược lại, *bộ phân loại phân biệt* (discriminative classifier) mô hình hóa trực tiếp $p(y\mid\mathbf x)$ mà không bao giờ mô tả cách bản thân đầu vào được sinh ra; hồi quy softmax (:numref:`sec_softmax`) là ví dụ nguyên mẫu.

<!--en:d1524dfe-->
Bạn hoàn toàn có lý khi phản biện rằng riêng quy tắc Bayes chưa hề giải quyết được bài toán bùng nổ quy mô: $p(\mathbf x\mid y)$ vẫn là một phân phối trên $2^{784}$ mẫu nhị phân. Phản biện đó hoàn toàn xác đáng, và quy tắc dây chuyền của xác suất chỉ thẳng nơi ẩn chứa sự bùng nổ tổ hợp ấy. Khai triển lần lượt từng đặc trưng một, ta có

<!--en:cd96d3d4-->
Mỗi nhân tử đều lấy điều kiện trên toàn bộ lịch sử các đặc trưng đi trước, nên chỉ riêng nhân tử cuối cùng đã cần một bảng tra trên $2^{d-1}$ lịch sử. Tiểu mục kế tiếp sẽ lược bỏ hoàn toàn những lịch sử đó.

<!--en:01f7eb83-->
### Giả thiết ngây thơ

<!--en:2922b056-->
Để ước lượng được $p(\mathbf x\mid y)$ từ tập dữ liệu kích thước thực tế, ta cần số lượng tham số ít hơn hẳn. Giả thiết ngây thơ phát biểu một cách mộc mạc rằng một khi đã biết loại trang phục, việc biết một điểm ảnh có mực không cung cấp thêm chút thông tin nào về bất kỳ điểm ảnh nào khác. Viết bằng ký hiệu, các đặc trưng *độc lập có điều kiện khi biết nhãn*, nhờ vậy mọi nhân tử trong quy tắc dây chuyền đều quên sạch lịch sử phía trước:

<!--en:346e9efb-->
Với các điểm ảnh nhị phân, mỗi nhân tử được xác định chỉ bởi một con số duy nhất: xác suất điểm ảnh thứ $i$ có mực trong lớp $y$. Một phân phối $p(\mathbf x\mid y)$ không ràng buộc cần tới $2^{784}-1$ tham số xác suất tự do cho mỗi lớp, trong khi mô hình phân tích nhân tử chỉ cần đúng $784$. Mỗi con số trong 784 con số đó là một tần suất thông thường, được 6000 ảnh huấn luyện mỗi lớp ước lượng với sai số chuẩn không quá $0.5/\sqrt{6000}\approx0.0065$ (:numref:`sec_mdl-statistics`). Cả hai mô hình đều cần thêm $K-1=9$ tham số cho phân phối tiên nghiệm của các lớp.

<!--en:56282045-->
Lưu ý rằng giả thiết này là điều kiện đồng thời trên toàn bộ $d$ đặc trưng cùng lúc; chỉ kiểm tra từng cặp đặc trưng là không đủ để xác nhận nó. Trong phạm vi một lớp, giả sử $x_1$ và $x_2$ là hai bit cân bằng độc lập còn $x_3=x_1\oplus x_2$ bằng $1$ khi có đúng một trong hai bit bằng $1$. Mọi cặp đặc trưng đều độc lập đôi một, thế nhưng đặc trưng thứ ba lại hoàn toàn bị ấn định bởi hai đặc trưng đầu. Hệ quả là mẫu $(1,1,1)$ có xác suất thực bằng $0$, trong khi tích của ba phân phối biên lại gán cho nó xác suất $\tfrac18$ (bài tập :exref:`ex_mdl-naive-bayes-xor`).

<!--en:32dd066f-->
Khi vẽ thành đồ thị có hướng với mũi tên đi từ mỗi biến tới những biến chịu ảnh hưởng trực tiếp của nó, phép phân tích nhân tử tạo thành hình sao: nhãn $y$ là nút cha của mọi đặc trưng và không có cạnh nào nối giữa các đặc trưng với nhau (phần bên trái của :numref:`fig_mdl-naive-independence`). Một mô hình giàu biểu diễn hơn giữ lại sự phụ thuộc có điều kiện giữa các đặc trưng sẽ bổ sung các cạnh nối giữa chúng (bên phải).

<!--en:a7cfdb0c-->
![Cấu trúc độc lập có điều kiện. Trái: trong Bayes ngây thơ, nhãn $y$ là nút cha của mọi đặc trưng và không có cạnh nào nối giữa các đặc trưng, biểu diễn $p(\mathbf x\mid y)=\prod_i p(x_i\mid y)$. Phải: mô hình giữ lại sự phụ thuộc có điều kiện giữa các đặc trưng bổ sung thêm các cạnh nối giữa chúng.](../img/mdl-prob-naive-independence.svg)

<!--en:20a644af-->
Thay phép phân tích nhân tử :eqref:`eq_mdl-naive_assumption` vào quy tắc Bayes cho ta *quy tắc Bayes ngây thơ* :cite:`Maron.1961`:

<!--en:9a362235-->
Đối với ảnh, giả thiết này rõ ràng là sai. Các điểm ảnh lân cận trên cùng một món trang phục thường cùng có mực hoặc cùng để trắng vì chúng thuộc về cùng một ống tay áo hay cùng một gấu áo. Ở phần dưới, ta sẽ đo cụ thể giả thiết này bị vi phạm nặng tới mức nào trên Fashion-MNIST và sự vi phạm đó gây hệ quả gì cho bộ phân loại.

<!--en:635cadee-->
### Bộ lọc thư rác hai từ

<!--en:808a1cf3-->
Trước khi mở rộng lên 784 điểm ảnh, ta hãy giải tay trọn vẹn ví dụ nhỏ nhất có thể. Xét một bộ lọc thư điện tử chỉ kiểm tra hai đặc trưng nhị phân: bức thư có chứa từ "free" hay không và có chứa từ "meeting" hay không. Giả sử tập huấn luyện gồm mười bức thư (4 thư rác và 6 thư thường) với bảng đếm sau:

<!--en:d758ca69-->
| | thư rác (4 thư) | thư thường (6 thư) |

<!--en:98230d4c-->
| có chứa "free" | 3 | 1 |

<!--en:6dc72ec6-->
| có chứa "meeting" | 0 | 4 |

<!--en:d34c566d-->
Phép đếm đơn giản cung cấp mọi con số mà mô hình cần. Xác suất tiên nghiệm là $\hat p(\text{spam})=4/10=0.4$. Từ "free" xuất hiện trong $3/4$ số thư rác và $1/6$ số thư thường, trong khi "meeting" xuất hiện trong $0/4$ số thư rác và $4/6$ số thư thường. Bây giờ giả sử một bức thư mới có chứa "free" và không chứa "meeting". Hai tử số Bayes của nó là

<!--en:df1d6b32-->
cho xác suất hậu nghiệm là thư rác bằng $0.30/(0.30+0.033)=0.90$. Cùng phép tính ấy thậm chí còn minh bạch hơn nữa khi viết qua tỷ số cược (odds). Mỗi đặc trưng quan sát được nhân tỷ số cược tiên nghiệm với tỷ số hợp lý của nó – tức xác suất thấy đặc trưng đó trong thư rác chia cho xác suất tương ứng trong thư thường:

<!--en:92aa849d-->
Tỷ số cược $9$ ăn $1$ tương ứng với xác suất $9/10$. Bộ phân loại 784 điểm ảnh ta xây dựng bên dưới thực hiện chính xác phép tính này, chỉ khác là dùng 784 tỷ số hợp lý thay vì hai. Ta sẽ còn quay lại bộ lọc tí hon này ba lần nữa: khi gặp một số đếm bằng không, khi chuyển sang không gian logarit và khi một đặc trưng bị đếm lặp hai lần.

<!--en:dcc5b874-->
## Học bằng phép đếm

<!--en:b7a14c19-->
Quy tắc Bayes ngây thơ cần xác suất tiên nghiệm của từng lớp cùng một xác suất cho mỗi cặp lớp và đặc trưng. Những ước lượng đó lấy từ đâu, và làm thế nào máy tính nhân được tích của 785 xác suất mà không đánh mất chúng vì tràn dưới số học?

<!--en:4b6feeb1-->
### Hợp lý cực đại và làm trơn

<!--en:c50f2d7c-->
Trong bộ lọc thư rác ở trên, ta đã thay thẳng các tần suất quan sát được vào công thức. Nguyên lý hợp lý cực đại bảo chứng cho lựa chọn đó và đồng thời chỉ rõ nơi nó gặp sự cố. Ký hiệu $\theta_{iy}=p(x_i=1\mid y)$ là xác suất đặc trưng thứ $i$ bật sáng trong lớp $y$. Giả sử lớp $y$ xuất hiện $n_y$ lần trong tổng số $n$ mẫu huấn luyện, và đặc trưng $i$ bật sáng ở $n_{iy}$ mẫu trong số đó. Dưới phép phân tích nhân tử Bayes ngây thơ, hàm log hợp lý của toàn bộ tập huấn luyện tách thành một số hạng cho tiên nghiệm lớp và các số hạng hoàn toàn độc lập cho từng cặp lớp và đặc trưng:

<!--en:ab49bbbb-->
Mỗi biểu thức trong ngoặc vuông đơn giản là hàm log hợp lý khi thấy $n_{iy}$ mặt ngửa trong $n_y$ lần tung một đồng xu có xác suất mặt ngửa $\theta_{iy}$, do đó từng tham số đều có thể khớp riêng rẽ. Vì ước lượng hợp lý cực đại cho xác suất mặt ngửa của đồng xu là tần suất quan sát được (:numref:`sec_mdl-maximum_likelihood`), ta thu được $\hat\theta_{iy}=n_{iy}/n_y$ và $\hat p(y)=n_y/n$.

<!--en:e88fffc2-->
Tuy nhiên tần suất thô mang theo một mối nguy hiểm nghiêm trọng. Nếu đặc trưng $i$ chưa từng xuất hiện trong các mẫu huấn luyện của lớp $y$ thì $\hat\theta_{iy}=0$, khiến mọi mẫu tương lai có đặc trưng $i$ bật sáng đều nhận tử số Bayes bằng $0$ cho lớp $y$ bất kể toàn bộ các đặc trưng khác ủng hộ mạnh tới đâu. Một đặc trưng đơn lẻ phủ quyết cả lớp. Bộ lọc thư rác hai từ của ta đã vấp ngay con số không như vậy: từ "meeting" chưa từng xuất hiện trong bốn thư rác huấn luyện, nên một bức thư chứa cả "free" lẫn "meeting" nhận tử số thư rác bằng $0.4\cdot\frac34\cdot0=0$ và bị kết luận chắc chắn tuyệt đối là thư thường. Ngay bên dưới, ta sẽ kiểm tra xem trên Fashion-MNIST thường xuyên có bao nhiêu điểm ảnh chưa từng có mực trong một lớp cho trước.

<!--en:8a6cb7da-->
Cách khắc phục tiêu chuẩn là *làm trơn Laplace* (Laplace smoothing) :cite:`Laplace.1814`: cộng thêm một mẫu giả định có đặc trưng bật sáng và một mẫu giả định có đặc trưng tắt, thu được

<!--en:042dae21-->
Phép hiệu chỉnh này kéo nhẹ mọi ước lượng về phía $\tfrac12$ và đảm bảo không có xác suất ước lượng nào nhận giá trị $0$ hoặc $1$.

<!--en:eb1e1212-->
Làm trơn Laplace còn có một cách diễn giải theo Bayes rất gọn gàng. Dưới phân phối tiên nghiệm đều trên $\theta$, quan sát thấy $n_{iy}$ lần thành công trong $n_y$ phép thử dẫn tới phân phối hậu nghiệm $\mathrm{Beta}(n_{iy}+1,\,n_y-n_{iy}+1)$ có trung bình đúng bằng $(n_{iy}+1)/(n_y+2)$ (:numref:`sec_mdl-exponential-family`); Laplace gọi đây là quy tắc nối tiếp.

<!--en:178e0bd3-->
Quay lại bộ lọc thư rác hai từ, làm trơn đổi xác suất ước lượng của "free" và "meeting" thành $4/6$ và $1/6$ trong thư rác, cùng $2/8$ và $5/8$ trong thư thường, trong khi giữ tiên nghiệm ở mức $0.4$. Bức thư chứa cả hai từ nay có hai tử số Bayes lần lượt là $0.4\cdot\frac46\cdot\frac16=0.044$ và $0.6\cdot\frac28\cdot\frac58=0.094$, cho xác suất thư rác bằng $0.32$ thay vì $0$. Đồng thời, bức thư đầu tiên (có "free" nhưng không có "meeting") giảm từ $0.90$ xuống $0.80$, phản ánh đúng thực tế rằng chỉ bốn mẫu thư rác là bằng chứng khá khiêm tốn để khẳng định thư rác không bao giờ nhắc tới cuộc họp.

<!--en:f8975eb4-->
### Điểm số trong không gian logarit

<!--en:6b883235-->
Ngay cả khi đã làm trơn, tính trực tiếp quy tắc Bayes ngây thơ vẫn phải nhân $d+1$ con số nằm giữa $0$ và $1$, và đối với một bức ảnh thì tích đó nhỏ tới mức biến mất. Nếu mỗi thừa số đều bằng $\tfrac12$, tích của 784 thừa số như vậy sẽ bằng $2^{-784}\approx10^{-236}$. Số dấu phẩy động dương nhỏ nhất ở độ chính xác đơn vào khoảng $1.4\cdot10^{-45}$ và ở độ chính xác kép vào khoảng $4.9\cdot10^{-324}$, nên tích này lập tức tràn dưới về $0$ trong độ chính xác đơn. Độ chính xác kép chịu được $2^{-784}$, nhưng vẫn không chịu nổi điểm số ảnh thực tế mà ta sẽ tính bên dưới khi một số giá trị tụt xuống gần $10^{-1000}$.

<!--en:58741644-->
Lấy logarit biến phép nhân thành phép cộng. Vì hàm $\log$ đồng biến ngặt nên lớp chiến thắng không hề thay đổi (:numref:`sec_mdl-numerical-stability-conditioning` bàn sâu hơn về kỹ thuật này trong bối cảnh tổng quát). Định nghĩa *điểm số lớp* $s_y(\mathbf x)$ là logarit của tử số Bayes, quy tắc quyết định trở thành

<!--en:71226b70-->
Tổng của 785 số hạng logarit thay thế cho tích của 785 xác suất, và mọi số hạng đều hữu hạn chừng nào không có xác suất nào bằng $0$ – điều mà phép làm trơn đã bảo đảm. Với bộ lọc thư rác chưa làm trơn, điểm log của bức thư đầu tiên là $\log0.30=-1.20$ và $\log\frac1{30}=-3.40$; hiệu của chúng là $2.20=\log 9$, đúng bằng logarit của tỷ số cược hậu nghiệm ta đã tính tay.

<!--en:2f2c76ae-->
### Biên quyết định tuyến tính

<!--en:73adb544-->
Đối với các đặc trưng nhị phân, điểm số lớp rút gọn về một dạng quen thuộc đáng ngạc nhiên, qua đó hé lộ chính xác họ bộ phân loại mà Bayes ngây thơ có thể biểu diễn. Một đặc trưng nhị phân đóng góp $\log\theta_{iy}$ khi bật sáng và $\log(1-\theta_{iy})$ khi tắt, do đó $\log p(x_i\mid y)=x_i\log\theta_{iy}+(1-x_i)\log(1-\theta_{iy})$. Gom các số hạng nhân với $x_i$ và các số hạng không chứa nó lại cho ta

<!--en:2a520fa6-->
Mỗi điểm ảnh có mực cộng thêm $w_{iy}$ – tức log-odds điểm ảnh $i$ có mực trong lớp $y$ – còn hệ số bù $b_y$ chính là điểm số của một bức ảnh trắng hoàn toàn. Vì điểm số của mọi lớp đều là hàm affine theo $\mathbf x$, biên quyết định giữa hai lớp bất kỳ (nơi điểm số của chúng bằng nhau) là một siêu phẳng :cite:`Bishop.2006`. Đây là kết quả đầu tiên trong hai kết quả đáng nhớ của mục này: Bayes ngây thơ Bernoulli là một bộ phân loại tuyến tính nằm trong đúng cùng họ mô hình với hồi quy softmax, với các mảng tham số có cùng kích thước ($784\times10$ trọng số và $10$ hệ số bù). Hai phương pháp chỉ khác nhau ở cách chọn ra những con số đó: đếm tần suất hay chạy hạ gradient trên $p(y\mid\mathbf x)$. Với bài toán hai lớp, xác suất hậu nghiệm thu gọn về hàm sigmoid của hiệu hai điểm số, $p(y=1\mid\mathbf x)=\operatorname{sigmoid}\bigl((\mathbf w_1-\mathbf w_0)^\top\mathbf x+b_1-b_0\bigr)$, có dạng giống hệt hồi quy logistic (bài tập :exref:`ex_mdl-naive-bayes-discussion-after-eqref-eq`).

<!--en:0ead35cf-->
Biên quyết định có giữ được tính tuyến tính hay không phụ thuộc vào phân phối của đặc trưng. Bayes ngây thơ Gauss mô hình hóa mỗi đặc trưng liên tục $x_i$ trong lớp $y$ bằng phân phối Gauss có trung bình $\mu_{iy}$ và phương sai $\sigma_{iy}^2$, đóng góp $-(x_i-\mu_{iy})^2/(2\sigma_{iy}^2)$ vào điểm số lớp. Nếu mỗi đặc trưng có cùng phương sai trên tất cả các lớp, các số hạng $x_i^2$ giống hệt nhau ở mọi điểm số lớp nên tự triệt tiêu khi so sánh từng cặp và để lại biên quyết định tuyến tính. Khi phương sai thay đổi riêng theo từng lớp, các số hạng $x_i^2$ còn giữ lại làm biên quyết định trở thành bậc hai theo từng $x_i$, dù vẫn không có các số hạng chéo $x_ix_j$ (bài tập :exref:`ex_mdl-naive-bayes-gaussian-boundaries`).

<!--en:1a697642-->
Trường hợp Gauss cho phép ta hình dung trực quan phương pháp khớp tham số tạo ra khác biệt lớn tới đâu. Trong :numref:`fig_mdl-naive-genvdisc`, hai đặc trưng tương quan mạnh bên trong từng lớp làm cả hai đám mây điểm nghiêng chéo. Bayes ngây thơ khớp mỗi lớp bằng một phân phối Gauss song song với các trục tọa độ (hai lớp có cùng phương sai nên biên quyết định là một đường thẳng). Vì các hình elip song song trục bỏ qua độ nghiêng chéo nên đường biên thu được cắt ngang cả hai đám mây và phân loại sai tới 19% số điểm. Phần bên phải của hình vẽ biên tuyến tính thu được khi khớp trực tiếp $p(y\mid\mathbf x)$ với lượng dữ liệu đủ lớn. Đường biên này xoay dọc theo đúng góc nghiêng của đám mây và đạt tỷ lệ lỗi chỉ 7% – mức tối ưu của bài toán này mà không một bộ phân loại nào có thể vượt qua.

<!--en:fb6999d3-->
![Hai con đường dẫn tới bộ phân loại tuyến tính trên cùng tập dữ liệu có hai đặc trưng tương quan bên trong từng lớp. Trái: phép khớp sinh ngây thơ mô hình hóa mỗi lớp bằng phân phối Gauss có các đặc trưng độc lập (các đường elip ở mức một và hai độ lệch chuẩn) rồi suy ra đường biên qua quy tắc Bayes. Phải: đường biên tuyến tính khớp trực tiếp vào $p(y\mid\mathbf x)$. Tỷ lệ lỗi là giá trị quần thể ứng với tiên nghiệm hai lớp bằng nhau.](../img/mdl-prob-naive-genvdisc.svg)

<!--en:06059a11-->
Xét theo lịch sử, văn bản chứ không phải điểm ảnh mới là ứng dụng tiêu biểu nhất của Bayes ngây thơ: một bộ lọc thư rác thực tế chỉ là ví dụ hai từ của ta mở rộng lên hàng chục nghìn từ :cite:`Manning.Raghavan.Schutze.2008`. Một văn bản có thể được biểu diễn theo tập từ có xuất hiện hay không, hoặc theo số lần xuất hiện của từng từ, và trong cả hai cách điểm số lớp đều tuyến tính. Tại đây ta tiếp tục làm việc với điểm ảnh; bài tập :exref:`ex_mdl-naive-bayes-two-event-models` phát triển cả hai mô hình biến cố văn bản và chỉ ra tình huống chúng bất đồng ngay trên cùng một tài liệu.

<!--en:6108c417-->
## Phân loại Fashion-MNIST bằng phép đếm

<!--en:8af2e41b-->
Bộ lọc thư rác hai từ rất dễ kiểm tra bằng tay. Còn liệu phép đếm đơn giản ấy có vẫn hoạt động được trên 784 điểm ảnh tương quan rõ rệt hay không thì chỉ có thể trả lời bằng thực nghiệm, và Fashion-MNIST cho phép ta đối chiếu trực tiếp kết quả với hồi quy softmax ngay trên cùng những bức ảnh đó.

<!--en:392ba6f4-->
### Điểm ảnh nhị phân

<!--en:7a702270-->
Fashion-MNIST :cite:`Xiao.Rasul.Vollgraf.2017` gồm 60 000 ảnh huấn luyện và 10 000 ảnh kiểm tra thuộc mười lớp trang phục, mỗi ảnh là một lưới đa cấp xám kích thước $28\times28$ (:numref:`sec_fashion_mnist`). Vì các điểm ảnh nền nhận giá trị bằng $0$ tuyệt đối, ta có thể chuyển mỗi ảnh thành một vector nhị phân bằng cách đặt $x_i=1$ tại mọi vị trí điểm ảnh $i$ mang giá trị dương (thuộc phần trang phục) và $x_i=0$ trên nền. Bộ nạp dữ liệu cung cấp ảnh thô cho cả hai tập để ta trải phẳng thành các vector gồm 784 đặc trưng nhị phân.

<!--en:c352e32b-->
Khoảng một nửa tổng số điểm ảnh có mực. Mỗi lớp có đúng 6000 ảnh huấn luyện và 1000 ảnh kiểm tra, nên phân phối tiên nghiệm ước lượng được là phân phối đều $0.1$ và chỉ cộng thêm cùng một hằng số vào mọi điểm số lớp; ta vẫn giữ số hạng tiên nghiệm trong mã nguồn để bản lập trình đảm bảo tính tổng quát.

<!--en:83adc49d-->
### Khuôn mẫu lớp và mẫu sinh

<!--en:6947299e-->
Quá trình huấn luyện chỉ cần đúng hai phép đếm: số lượng ảnh trong từng lớp $n_y$ và số ảnh trong lớp đó có từng điểm ảnh mang mực $n_{iy}$. Ô mã bên dưới lưu các ước lượng đã làm trơn Laplace $\hat\theta_{iy}$ vào mảng `P_xy`, mỗi hàng ứng với một lớp. Đồng thời ô mã trả lời luôn câu hỏi thực tế ta đã nêu về phép làm trơn: có bao nhiêu điểm ảnh chưa từng có mực trong toàn bộ ảnh huấn luyện của một lớp, và có bao nhiêu ảnh kiểm tra tình cờ có mực đúng vào một trong những vị trí đó?

<!--en:5a5dd9f8-->
Số đếm bằng không khá hiếm ở đây: bốn trên mười lớp hoàn toàn không có điểm ảnh nào bằng không, lớp quần dài có 13 điểm và lớp giày thể thao có 57 điểm (vì giày thể thao có dáng thấp nên bỏ trắng dải phía trên khung hình). Trên toàn bộ tập kiểm tra, chỉ có 5 bức ảnh mang mực tại vị trí mà lớp thực của chúng chưa từng có mực lúc huấn luyện. Nếu không làm trơn, cả năm bức ảnh ấy đều nhận điểm $-\infty$ cho lớp thực của mình và chắc chắn bị phân loại sai bất kể 783 điểm ảnh còn lại ủng hộ mạnh tới đâu.

<!--en:2ca4132a-->
Vì mỗi hàng của `P_xy` ghi lại tỷ lệ ảnh huấn luyện có mực tại từng điểm ảnh, ta có thể đổi kích thước mười hàng đó trở lại thành các ảnh cỡ $28\times28$ để quan sát trực tiếp những gì mô hình đã học được cho từng lớp trang phục.

<!--en:03c0b14b-->
Các khuôn mẫu thu được trông giống như đường nét mờ nhòe của mười loại trang phục. Vì mỗi khuôn mẫu đơn giản là trung bình từng điểm ảnh của lớp tương ứng nên độ nhòe đó phản ánh sự biến thiên thực sự về kiểu dáng và vị trí đặt trang phục. Bất kỳ mô hình nào khớp đúng tần suất từng điểm ảnh của dữ liệu – dù có giả định tính độc lập hay không – cũng đều tạo ra đúng những khuôn mẫu y hệt như vậy; độ nhòe thuộc về bản thân dữ liệu chứ không phải do giả thiết ngây thơ gây ra. Điều mà giả thiết ngây thơ nói thêm là khẳng định rằng các giá trị trung bình này cùng với tiên nghiệm lớp đã là toàn bộ mọi thông tin cần biết. Để thấy khẳng định ấy kéo theo hệ quả gì, ta có thể rút các bức ảnh nhân tạo từ mô hình bằng cách tung một đồng xu độc lập có xác suất $\hat\theta_{iy}$ cho từng điểm ảnh một.

<!--en:af45edc5-->
Mỗi mẫu sinh ra vẫn giữ đúng bóng dáng tổng thể, nhưng đường biên của nó nham nhở và lốm đốm hạt vì từng điểm ảnh dọc theo biên được quyết định bởi một lần tung đồng xu độc lập riêng. Ta có thể định lượng trực tiếp sự khác biệt thị giác này. Khi quét ngang một hàng của bức ảnh thật, trạng thái mực và nền chỉ chuyển đổi vài lần; còn trong mẫu sinh từ mô hình, số lần chuyển đổi hẳn sẽ dày hơn nhiều. Bên dưới, ta so sánh cả tỷ lệ mực tổng thể lẫn số lần chuyển trạng thái mực – nền trung bình trên mỗi hàng qua tập huấn luyện và qua 1000 mẫu sinh cho mỗi lớp.

<!--en:cfb189a6-->
Các mẫu sinh mang tổng lượng mực ngang bằng dữ liệu thật – điều bắt buộc phải xảy ra vì từng điểm ảnh đều có đúng xác suất biên. Thế nhưng chúng nhảy qua lại giữa mực và nền thường xuyên hơn hẳn: khoảng 5 lần chuyển mỗi hàng thay vì 3 đối với áo len chui đầu, và khoảng 8 lần thay vì 3 đối với dép và túi xách. Trang phục thật có đường viền trơn tru vì các điểm ảnh lân cận thường đồng thuận với nhau, và chính sự đồng thuận cục bộ ấy là thứ bị giả thiết độc lập vứt bỏ.

<!--en:0ab99c4f-->
### Kiểm tra giả thiết độc lập

<!--en:6bcb9b92-->
Các mẫu ảnh sinh ra cho thấy giả thiết độc lập thất bại trên toàn cục bức ảnh; còn một cặp điểm ảnh duy nhất sẽ ghim chặt sự thất bại đó bằng những con số cụ thể. Xét hai điểm ảnh nằm sát cạnh nhau dọc theo gấu dưới của áo len chui đầu tại hàng 26, cột 14 và 15. Nếu hai điểm ảnh đó độc lập có điều kiện khi biết lớp, tỷ lệ áo len có mực ở cả hai vị trí phải bằng tích hai tỷ lệ có mực riêng lẻ. Ta hãy đối chiếu tích đó với tần suất đồng thời thực tế trên cả tập áo len huấn luyện lẫn 1000 mẫu áo len sinh từ mô hình.

<!--en:f62c59a8-->
Mỗi điểm ảnh có mực trong khoảng 55% số áo len chui đầu. Dưới giả thiết độc lập, cả hai cùng có mực trong khoảng $0.55\times0.55\approx30\%$ số mẫu. Thế nhưng trong dữ liệu thực, cả hai cùng có mực tới 54% số áo len – gần như cao ngang tần suất của từng điểm ảnh đứng riêng. Gấu áo len hoặc dài chạm tới hàng 26 hoặc dừng lại phía trên đó, nên hai điểm ảnh kề nhau này hành xử gần giống như một đặc trưng duy nhất được ghi chép lặp lại hai lần. Trong khi đó các mẫu sinh của mô hình theo đúng cách dựng đương nhiên khớp với tích xác suất.

<!--en:58e1c0c4-->
### Độ chính xác kiểm tra

<!--en:7f16ad43-->
Để phân loại tập kiểm tra, ta dùng dạng affine :eqref:`eq_mdl-naive_bayes_affine`. Ta tính các trọng số $w_{iy}$ và hệ số bù $b_y$ từ `P_xy` và `P_y`, chấm điểm toàn bộ ảnh kiểm tra trên cả mười lớp chỉ bằng một phép nhân ma trận duy nhất và lưu lại các dự đoán để phục vụ phân tích tiếp theo. Hồi quy softmax đã đạt độ chính xác khoảng 83% bằng hàm điểm có đúng dạng toán học này; ta phải đánh đổi bao nhiêu phần trăm khi chuyển sang dùng phép đếm?

<!--en:e53b6e8d-->
Bayes ngây thơ phân loại đúng khoảng 71% số ảnh kiểm tra, vượt xa mức cơ sở 10% của đoán mò ngẫu nhiên. Vì phép đếm không chứa yếu tố ngẫu nhiên nào nên con số này hoàn toàn tất định qua mọi lần chạy; ngay sau đây ta sẽ gắn thanh sai số cho độ bất định lấy mẫu của nó.

<!--en:17c62bb0-->
Độ chính xác trên tập huấn luyện cũng giàu thông tin không kém. Ngay trên 60 000 bức ảnh dùng để khớp tham số, mô hình chỉ đúng 72% số lần – nhỉnh hơn tập kiểm tra chưa từng thấy vỏn vẹn một điểm phần trăm. Một mô hình bị quá khớp với tập huấn luyện sẽ để lộ khoảng cách lớn giữa hai con số này; ở đây khoảng cách gần như bằng không. Do đó các lỗi phân loại không hề xuất phát từ việc thiếu dữ liệu huấn luyện. Mô hình mắc cùng những sai lầm đó ngay trên tập huấn luyện của chính nó giống như trên ảnh mới bởi giả thiết của mô hình quá gò bó: theo ngôn ngữ của :numref:`sec_mdl-statistics`, lỗi bị chi phối bởi độ chệch chứ không phải phương sai. Thu thập thêm ảnh hầu như sẽ không cải thiện được kết quả. Thứ ta cần là một bộ tham số tốt hơn, và phép đối chiếu với hồi quy softmax bên dưới sẽ xác nhận rằng một bộ phân loại tuyến tính vượt trội hơn hẳn vẫn nằm ngay trong chính họ mô hình này.

<!--en:245ffa89-->
Các điểm số log này còn cho phép ta kiểm tra điều gì sẽ xảy ra nếu tính trực tiếp tích thô :eqref:`eq_mdl-naive_bayes`. Vì mỗi điểm số là logarit tự nhiên của tử số Bayes nên chia cho $\log 10$ sẽ cho số mũ cơ số 10 của nó. Ta hãy so sánh các tử số này với số dương nhỏ nhất ở độ chính xác đơn và số dương *chuẩn hóa* nhỏ nhất ở độ chính xác kép (ngưỡng mà dưới đó độ chính xác kép bắt đầu mất dần các chữ số có nghĩa).

<!--en:e62c2add-->
Các tử số Bayes trải rộng từ khoảng $10^{-32}$ xuống tới tận $10^{-1000}$, trong đó lớp chiến thắng của một bức ảnh điển hình nằm quanh $10^{-81}$. Với 96% số ảnh kiểm tra, ngay cả tử số lớn nhất trong mười lớp cũng rơi xuống dưới số dấu phẩy động dương nhỏ nhất ở độ chính xác đơn, nên phép nhân trực tiếp ở độ chính xác đơn sẽ chỉ nhìn thấy mười số không và bó tay hoàn toàn. Ở độ chính xác kép, 44% tổng số tử số tụt xuống dưới ngưỡng số chuẩn hóa nhỏ nhất của float64, dù hầu hết thuộc về các lớp thua cuộc. Tử số lớn nhất vẫn còn biểu diễn được trên tất cả ngoại trừ ba ảnh trong mười nghìn ảnh, nên tích thô float64 đạt độ chính xác lệch chưa tới một phần mười nghìn so với tính trong không gian logarit. Tuy vậy, độ chính xác kép vượt qua được 784 điểm ảnh chỉ với khoảng dự trữ rất mỏng: với điểm thắng điển hình ở mức $10^{-81}$, chỉ cần đầu vào dài gấp bốn lần là float64 cũng tràn dưới theo. Làm việc trong không gian logarit giữ mọi điểm số nằm gọn gàng trong miền biểu diễn dấu phẩy động thông thường.

<!--en:98467770-->
## Đánh giá bộ phân loại

<!--en:38e2726e-->
Con số độ chính xác tổng thể 71% lập tức gợi lên ba câu hỏi. Ước lượng đó chính xác tới mức nào? Những sự nhầm lẫn nào tạo nên 29% lỗi còn lại? Và liệu ta có thể tin cậy các xác suất mà bộ phân loại báo cáo hay không?

<!--en:205f914b-->
### Thanh sai số

<!--en:f2fc7cf4-->
Độ chính xác kiểm tra của ta là trung bình cộng trên 10 000 ảnh kiểm tra ngẫu nhiên, nên một tập mẫu kiểm tra khác sẽ cho con số xê dịch đôi chút. Mỗi ảnh kiểm tra mang lại một kết quả Bernoulli duy nhất: đúng hoặc sai. Đây chính là phép tung đồng xu mở đầu chương được thực hiện một lần cho mỗi ảnh kiểm tra, nên độ chính xác quan sát được $\hat p$ là trung bình mẫu của $n$ lần tung và có sai số chuẩn $\sqrt{\hat p(1-\hat p)/n}$ (:numref:`sec_mdl-statistics`). Với $\hat p=0.706$ và $n=10{,}000$,

<!--en:7824612d-->
cho khoảng tin cậy 95% mở rộng khoảng $0.9$ điểm phần trăm về mỗi phía. Kỹ thuật bootstrap (:numref:`sec_mdl-statistics`) cung cấp phép kiểm tra thứ hai không cần công thức: lấy mẫu lại có hoàn lại các ảnh kiểm tra, tính lại độ chính xác trên từng mẫu rút lại rồi lấy 95% nằm giữa của phân phối thu được.

<!--en:d0c9c079-->
Khoảng bootstrap chạy từ khoảng 0.70 đến 0.715, khớp đúng với bán độ rộng nhị thức $0.009$. Do đó ta nên báo cáo độ chính xác là $71\%\pm0.9$ điểm phần trăm; các chữ số thập phân lẻ trong "70.59%" chỉ là nhiễu lấy mẫu. Khi so sánh hai bộ phân loại trên cùng một tập kiểm tra, lỗi của chúng có tương quan với nhau, nên phân tích ghép cặp trên hiệu độ đúng sai từng ảnh sẽ sắc bén hơn nhiều so với việc đặt hai khoảng tin cậy rời rạc cạnh nhau (bài tập :exref:`ex_mdl-naive-bayes-paired-comparison`).

<!--en:1bf52104-->
### Ma trận nhầm lẫn và trọng số

<!--en:b93f8ffb-->
Độ chính xác chung cho biết bộ phân loại sai bao nhiêu phần trăm; còn ma trận nhầm lẫn của :numref:`sec_classification` cho biết nó sai *theo kiểu nào*. Theo quy ước của :numref:`sec_softmax_scratch`, các hàng ứng với lớp dự đoán và các cột ứng với lớp thực, nhờ vậy mỗi cột lần theo đích đến của 1000 ảnh kiểm tra thuộc một loại trang phục cho trước.

<!--en:92025f49-->
Một bảng đếm kích thước $10\times10$ dễ đọc hơn nhiều khi ta trích riêng những lỗi lớn nhất. Bên dưới, ta in ra sáu phần tử ngoài đường chéo lớn nhất theo định dạng từ lớp thực sang lớp dự đoán, kèm độ chính xác riêng của từng lớp (phần tử trên đường chéo chia cho tổng cột của nó).

<!--en:dc9bf60b-->
Các lỗi phân loại tập trung rất cục bộ. Áo khoác bị nhầm thành áo len chui đầu 372 lần và áo len chui đầu bị nhầm thành áo khoác 242 lần; áo sơ mi bị nhầm thành áo len chui đầu, áo khoác và áo phông mỗi loại hơn 200 lần; còn dép bị nhầm thành giày thể thao 232 lần. Quần dài (91%) và giày thể thao (89%) rất dễ nhận diện, trong khi áo khoác (48%) và áo sơ mi (17%) khó hơn hẳn. Đây chính xác là hai cụm nhầm lẫn mà hồi quy softmax từng chật vật trong :numref:`sec_softmax_scratch` – bốn loại áo thân trên và ba loại giày dép – nhưng mô hình dựa trên phép đếm tỏ ra kém hơn nhiều ở nhóm áo thân trên: hồi quy softmax nhận đúng áo sơ mi từ 40% đến 60% số lần, trong khi Bayes ngây thơ chỉ đoán trúng khoảng một trên sáu chiếc.

<!--en:1c9cad54-->
Phải chăng 71% đơn giản là giới hạn trần của mọi bộ phân loại tuyến tính trên điểm ảnh nhị phân? Hồi quy softmax xác định các siêu phẳng có cùng dạng toán học nhưng chọn trọng số bằng cách cực tiểu hóa entropy chéo của $p(y\mid\mathbf x)$. Ta hãy huấn luyện hồi quy softmax ngay trên các điểm ảnh nhị phân này bằng hạ gradient ngẫu nhiên theo minibatch để hai bên chỉ khác nhau duy nhất ở quy trình khớp tham số. Bước cập nhật sử dụng kết quả từ :numref:`sec_softmax` rằng gradient của entropy chéo theo các logit đơn giản là vector xác suất dự đoán trừ đi nhãn one-hot.

<!--en:e36a88c8-->
Hồi quy softmax đạt độ chính xác khoảng 83%, bỏ xa Bayes ngây thơ mười hai điểm phần trăm và cắt giảm khoảng một nửa số lỗi nhầm qua lại giữa áo len chui đầu và áo khoác. Như vậy bản thân họ mô hình tuyến tính không phải là nút thắt; khoảng cách này hoàn toàn đến từ cách phép đếm thiết lập các trọng số. Ta sẽ chỉ rõ vì sao phép đếm làm méo mó những trọng số đó ngay khi kiểm tra tính hiệu chuẩn dưới đây.

<!--en:3165f0cf-->
Trước tiên, nhìn trực tiếp vào các trọng số của Bayes ngây thơ sẽ cho thấy bộ phân loại dựa vào những đặc trưng nào để tách biệt hai lớp. Hiệu điểm số giữa áo len chui đầu và áo khoác là một hàm affine có vector trọng số $\mathbf w_{\text{pullover}}-\mathbf w_{\text{coat}}$: mỗi khi điểm ảnh $i$ có mực thay vì để trắng, nó đẩy điểm số nghiêng về phía áo len chui đầu thêm một lượng bằng phần tử thứ $i$ của vector này. Ta hãy vẽ vector hiệu này thành bức ảnh cỡ $28\times28$ với màu đỏ nghiêng về áo len chui đầu, màu xanh dương nghiêng về áo khoác, đồng thời in ra phần tử có độ lớn cao nhất kèm các số đếm gốc bên dưới.

<!--en:5adc5400-->
Các điểm ảnh màu đỏ chạy dọc hai bên sườn ảnh và băng ngang những hàng trên cùng, nơi áo len chui đầu có mực thường xuyên hơn áo khoác. Các điểm ảnh màu xanh dương phủ kín vùng thân áo với trọng số quanh $-1$, tuy nhiên sẽ là sai lầm nếu đọc các điểm màu xanh đó như bằng chứng mạnh ủng hộ áo khoác mỗi khi thấy chúng có mực. Hãy nhớ rằng mỗi trọng số đo điểm số của một điểm ảnh có mực *so với* khi điểm ảnh đó để trắng. Một điểm ảnh vùng thân áo có mực ở khoảng 99% số áo len và hơn 99.5% số áo khoác, nên việc nhìn thấy nó có mực hầu như không làm thay đổi cán cân – chỉ dịch khoảng $-0.01$ nat. Trọng số $-1$ thực chất là lượng điểm mà mô hình cộng nghiêng về phía áo len chui đầu trong tình huống hiếm hoi khi một điểm ảnh giữa thân áo bị bỏ trắng. Trên thực tế, quyết định phân loại được định đoạt dọc theo hai bên sườn. Trong khi đó, trọng số đơn lẻ lớn nhất (khoảng 3 nat) lại nằm ở một góc khung hình chỉ có mực trên khoảng hai mươi chiếc áo len và không chiếc áo khoác nào, nghĩa là độ lớn của nó chủ yếu do số đếm giả Laplace chi phối chứ không phải do dữ liệu dồi dào.

<!--en:df319108-->
Trước khi phê phán phép khớp sinh sâu hơn, hãy ghi nhận một ưu thế thực sự mà nó nắm giữ so với mô hình phân biệt. Nếu một số điểm ảnh bị khuyết lúc kiểm tra – chẳng hạn bị che khuất – Bayes ngây thơ đơn giản là bỏ các nhân tử tương ứng khỏi tích xác suất. Dưới mô hình sinh, thao tác này chính xác tuyệt đối về mặt toán học vì lấy tổng biên $p(x_i\mid y)$ qua cả hai giá trị của biến chưa quan sát $x_i$ bằng đúng $1$. Hồi quy softmax không có quy tắc lấy phân phối biên tương ứng nên buộc phải điền khuyết giá trị thay thế cho các điểm ảnh bị che (bài tập :exref:`ex_mdl-naive-bayes-missing-pixels`).

<!--en:0f5e0631-->
### Hiệu chuẩn xác suất

<!--en:30c7f4fc-->
Các điểm số lớp không chỉ làm nhiệm vụ xếp hạng mười lớp. Lấy hàm mũ của chúng sẽ khôi phục các tử số Bayes, rồi chuẩn hóa lại sẽ khôi phục mẫu số $p(\mathbf x)$ đã lược bỏ lúc trước, do đó xác suất hậu nghiệm của mô hình đơn giản là hàm softmax của các điểm số:

<!--en:0f451339-->
Nhờ vậy mỗi dự đoán đều đi kèm một độ tự tin được công bố, chính là giá trị lớn nhất trong các xác suất hậu nghiệm này. Như trong :numref:`sec_classification`, một bộ phân loại được gọi là *có hiệu chuẩn tốt* (calibrated) khi độ tự tin công bố khớp với tần suất đúng thực nghiệm: trong tất cả các dự đoán đưa ra với độ tự tin $c$, tỷ lệ dự đoán thực sự đúng phải bằng $c$. Để kiểm tra hiệu chuẩn, ta chia các ảnh kiểm tra vào từng ngăn độ tự tin và so sánh độ tự tin công bố trung bình với độ chính xác thực tế trong mỗi ngăn.

<!--en:e374e2c6-->
*Sai số hiệu chuẩn kỳ vọng* (ECE) cô đọng bảng này thành một con số duy nhất: trung bình có trọng số của độ chênh lệch giữa độ tự tin công bố và độ chính xác thực đạt qua các ngăn, với trọng số là tỷ lệ ảnh kiểm tra rơi vào từng ngăn. Bên dưới, ta tính hàm softmax ở dạng ổn định số học bằng cách trừ đi điểm số lớn nhất trước tiên (:numref:`subsec_mdl-stable-softmax`), đồng thời in ra khoảng cách trung vị giữa điểm số lớp cao nhất và cao thứ nhì.

<!--en:30976603-->
Kết quả thật đáng kinh ngạc: trung bình mô hình tuyên bố tự tin tới 99% trong khi chỉ đoán đúng 71% số dự đoán. Khoảng 92% tổng số ảnh kiểm tra rơi dồn vào ngăn cao nhất – nơi mô hình khẳng định chắc chắn tới ba chữ số thập phân nhưng thực tế chỉ đúng khoảng 73% số lần. Ở ba ngăn thấp hơn, mô hình công bố độ tự tin từ 73% đến 99.6% trong khi chỉ đạt độ chính xác từ 35% đến 42%. Vì mọi ngăn đều tự tin quá mức nên sai số hiệu chuẩn kỳ vọng bằng đúng khoảng chênh giữa độ tự tin trung bình và độ chính xác, xấp xỉ 0.29 – so với mức dưới 0.03 của hồi quy softmax trong :numref:`sec_classification`. Thứ tự xếp hạng của độ tự tin vẫn mang tín hiệu hữu ích vì độ chính xác tăng dần qua từng ngăn, nhưng hoàn toàn không thể tin theo giá trị danh nghĩa của các xác suất được công bố.

<!--en:ce03c085-->
Thủ phạm chính là hiện tượng ta đã chứng kiến ở gấu áo len: các điểm ảnh tương quan bị đếm như những mảnh bằng chứng độc lập. Phiên bản tối giản nhất của sai lầm này là một đặc trưng đơn lẻ bị sao chép lặp lại nhiều lần, với phép tính số học chỉ gói gọn trong ba dòng. Xét hai lớp có tiên nghiệm $\pi_0$ và $\pi_1$ và một đặc trưng $x$ có tỷ số hợp lý $r(x)=p(x\mid y=1)/p(x\mid y=0)$. Giả sử tập dữ liệu chứa $k$ bản sao giống hệt nhau của $x$. Vì cả $k$ bản sao luôn đồng nhất tuyệt đối nên chúng không mang thêm bất kỳ thông tin nào so với một bản duy nhất, do đó log tỷ số cược hậu nghiệm thực vẫn là $\log(\pi_1/\pi_0)+\log r(x)$. Thế nhưng Bayes ngây thơ lại coi các bản sao ấy độc lập có điều kiện, nhân $k$ nhân tử giống hệt nhau $p(x\mid y)$ và báo cáo

<!--en:0b78aafa-->
Bằng chứng bị nhân bản làm nhân log-odds lên $k$ lần. Khi hai lớp có tiên nghiệm bằng nhau, nhân log-odds với hằng số dương không bao giờ làm đổi dấu của nó, nên Bayes ngây thơ dự đoán đúng cùng một lớp với mọi $k$, nhưng lại tuyên bố tỷ số cược hậu nghiệm lên tới $\bar r^k$ ở nơi giá trị đúng chỉ là $\bar r$, với $\bar r=\max(r,1/r)$. Đây là kết quả thứ hai đáng ghi nhớ của mục này: thứ tự xếp hạng sống sót, còn độ tự tin sụp đổ.

<!--en:31f35936-->
Một con số cụ thể làm sự thổi phồng này hiện lên sống động. Xét một manh mối đúng 80% số lần với $p(x=1\mid y=1)=0.8$ và $p(x=1\mid y=0)=0.2$, sao cho $r=4$ khi manh mối xuất hiện. Một bản duy nhất cho độ tự tin đúng là $0.80$. Lưu hai, ba, bốn và năm bản sao sẽ đẩy độ tự tin mà Bayes ngây thơ tuyên bố vọt lên $0.94$, $0.985$, $0.996$ và $0.999$, mặc dù dự đoán của nó thực chất vẫn chỉ đúng 80% số lần. Nhân đôi từ "free" trong bộ lọc thư rác hai từ cũng gây hiệu ứng y hệt: tỷ số cược của bức thư đầu tiên nhảy từ $9$ lên $\frac23\cdot4.5^2\cdot3=40.5$, nâng xác suất thư rác công bố lên tới $0.976$.

<!--en:2a135536-->
Tuy nhiên đừng đánh giá quá cao độ an toàn của thứ tự xếp hạng: lập luận bảo toàn dấu ở trên dựa vào giả thiết tiên nghiệm hai lớp bằng nhau, và điều kiện đó rất quan trọng. Với tỷ số cược tiên nghiệm $\pi_1/\pi_0=1/5$ và $r=4$, một bản duy nhất cho tỷ số cược hậu nghiệm $4/5$ và dự đoán đúng lớp $0$; chỉ cần hai bản sao đã đẩy tỷ số cược lên $16/5$ và lật ngược dự đoán sang lớp $1$. Bằng chứng lặp lại có thể áp đảo một phân phối tiên nghiệm mà lẽ ra một quan sát đơn lẻ chưa đủ sức lật đổ. Thứ tự xếp hạng chỉ còn nguyên vẹn khi bản thân bằng chứng đã thuận chiều với tiên nghiệm hoặc khi chỉ một bản sao đã đủ sức thắng tiên nghiệm.

<!--en:efcbca16-->
Trên Fashion-MNIST, 784 điểm ảnh không phải là bản sao y nguyên theo nghĩa đen của nhau, nhưng những mảnh lớn điểm ảnh tương quan rất chặt với nhau. Hai điểm ảnh gấu áo lúc trước hành xử gần như một đặc trưng bị đếm hai lần, và hàng chục vùng tương quan như thế chồng chất lên nhau tạo ra khoảng cách trung vị lên tới khoảng 60 nat giữa điểm số lớp cao nhất và cao thứ nhì. Vì $e^{-60}\approx10^{-26}$ nên hàm softmax biến khoảng cách 60 nat thành độ tự tin báo cáo $1.000$. Việc Bayes ngây thơ vẫn xếp hạng các lớp hữu ích bất chấp tình trạng tự tin quá mức cực đoan là một tính chất kinh điển của mô hình :cite:`Domingos.Pazzani.1997`. Dù vậy, thứ tự xếp hạng không hoàn toàn vô can: các mảnh tương quan có kích thước lớn nhỏ khác nhau, nên một vùng rộng chứa toàn điểm ảnh dư thừa dễ dàng áp đảo phiếu bầu của một vùng nhỏ hơn nhưng mang thông tin độc lập quý giá. Sự mất cân đối ấy là lời giải thích hợp lý cho mười hai điểm phần trăm thua kém hồi quy softmax – mô hình có khả năng giảm nhẹ trọng số của những điểm ảnh chỉ lặp lại tiếng vọng của các điểm lân cận – dù riêng thí nghiệm của ta chưa tách biệt độc lập cơ chế này.

<!--en:50b9c716-->
Tình trạng tự tin quá mức có một cách sửa hậu kỳ đơn giản đáng ngạc nhiên mà ta chỉ điểm tên tại đây. Co giãn nhiệt độ (:numref:`sec_classification`) chia mọi điểm số lớp cho một số vô hướng duy nhất $T$ được khớp trên tập dữ liệu kiểm định giữ riêng, bảo toàn tuyệt đối thứ tự xếp hạng các lớp; với $k$ bản sao giống hệt nhau và tiên nghiệm bằng nhau, chọn $T=k$ sẽ khôi phục chính xác phân phối hậu nghiệm. Bài tập :exref:`ex_mdl-naive-bayes-temperature-scaling` khớp $T$ cho mô hình đếm của ta. Tự tin quá mức cũng không phải căn bệnh riêng của Bayes ngây thơ: mạng nơ-ron sâu cũng có thể mắc cùng thiên lệch này dù thường ở mức nhẹ hơn tùy kiến trúc và công thức huấn luyện :cite:`Guo.Pleiss.Sun.Weinberger.2017`, do đó kiểm tra độ tin cậy là thói quen thực hành tốt cho bất kỳ bộ phân loại nào dùng xác suất đầu ra để ra quyết định.

<!--en:9d34a5aa-->
Còn một câu hỏi tự nhiên vẫn đang bỏ ngỏ. Với 6000 ảnh mỗi lớp, phép khớp phân biệt giành chiến thắng áp đảo. Thế nhưng khi có rất ít mẫu huấn luyện, thứ hạng thường đảo chiều: :citet:`Ng.Jordan.2002` đã chứng minh rằng các tham số của Bayes ngây thơ hội tụ chỉ sau số lượng mẫu tăng theo hàm logarit của số chiều $d$, trong khi hồi quy logistic có thể cần số mẫu tăng tuyến tính theo $d$. Bài tập :exref:`ex_mdl-naive-bayes-generative-vs-discriminative` khảo sát điểm giao cắt này trên hai lớp áo len chui đầu và áo khoác.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:3dcb4f74-->
Quy tắc Bayes biến mô hình sinh mô tả cách từng lớp tạo ra dữ liệu đầu vào thành một bộ phân loại, nhưng việc ước lượng bảng $p(\mathbf x\mid y)$ không ràng buộc trên $10^{236}$ ảnh nhị phân là điều bất khả thi. Giả định tính độc lập có điều kiện giữa các đặc trưng khi biết lớp thu gọn mô hình về một tần suất duy nhất cho mỗi cặp lớp và đặc trưng được làm trơn bằng một số đếm giả Laplace, đưa quá trình huấn luyện về phép đếm thuần túy. Vì logarit của tử số Bayes ngây thơ là hàm affine theo các đặc trưng nhị phân, Bayes ngây thơ Bernoulli là một bộ phân loại tuyến tính nằm trong đúng cùng họ mô hình với hồi quy softmax.

<!--en:697b29bb-->
Trên Fashion-MNIST, bộ phân loại dựa trên phép đếm này đạt độ chính xác khoảng $71\%\pm0.9$ điểm phần trăm, thấp hơn mười hai điểm so với hồi quy softmax khớp trực tiếp trên cùng các điểm ảnh nhị phân. Mô hình báo cáo độ tự tin trung bình tới 99% vì các điểm ảnh tương quan bị đối xử như bằng chứng độc lập và bằng chứng bị lặp lại làm nhân bội giá trị log-odds. Tình trạng tự tin quá mức cực đoan đó cho thấy vì sao ta luôn phải kiểm tra tính hiệu chuẩn mỗi khi sử dụng xác suất của một bộ phân loại trong thực tế.

<!--en:2294243a-->
## Bài tập

<!--en:7da238f9-->
1. **Hàm XOR và giả thiết ngây thơ.** Bốn điểm $(0,0)$, $(0,1)$,
   $(1,0)$ và $(1,1)$ mang nhãn $y=x_1\oplus x_2$, tức lần lượt là $0$, $1$,
   $1$ và $0$. Mỗi điểm xuất hiện đúng một lần trong tập huấn luyện.
    1. Hãy tính ước lượng hợp lý cực đại của $p(y)$ và
       $\theta_{iy}=p(x_i=1\mid y)$, cùng điểm số lớp của cả bốn
       điểm. Quy tắc Bayes ngây thơ
       :eqref:`eq_mdl-naive_bayes` đưa ra những dự đoán nào?
    1. Hãy dùng dạng affine :eqref:`eq_mdl-naive_bayes_affine` của điểm số lớp để chứng minh rằng không có bộ tham số Bayes ngây thơ Bernoulli nào phân loại đúng cả
       bốn điểm. Vì sao các tham số suy biến
       $\theta_{iy}\in\{0,1\}$ cũng không giúp ích được? (Mỗi lớp bắt buộc phải gán xác suất dương
       cho hai điểm thuộc về lớp đó.)
    1. Hãy thay tích hai nhân tử $p(x_1\mid y)\,p(x_2\mid y)$ bằng bảng phân phối đồng thời
       $p(x_1,x_2\mid y)$. Theo ngôn ngữ của mạng Bayes
       :cite:`Koller.Friedman.2009`, thao tác này bổ sung cạnh nối giữa $x_1$ và
       $x_2$ như minh họa ở phần bên phải của :numref:`fig_mdl-naive-independence`.
       Hãy ước lượng mô hình này từ bốn điểm dữ liệu và chứng minh rằng nó
       phân loại đúng cả bốn điểm. Vì sao điểm số lớp lúc này không còn là hàm affine theo
       $\mathbf x$ nữa?
    1. Trong phạm vi một lớp, cho $x_1$ và $x_2$ là hai bit cân bằng độc lập và đặt
       $x_3=x_1\oplus x_2$. Hãy chứng minh rằng mọi cặp hai đặc trưng trong ba đặc trưng đều
       độc lập với nhau. Hãy so sánh xác suất của từng mẫu trong tám mẫu nhị phân
       với tích ba phân phối biên. Vì sao việc kiểm tra toàn bộ
       các tương quan từng cặp bên trong mỗi lớp vẫn không đủ để xác nhận giả thiết
       :eqref:`eq_mdl-naive_assumption`?
   :exlabel:`ex_mdl-naive-bayes-xor`

<!--en:e80a7c37-->
1. **Bayes ngây thơ dưới góc nhìn hồi quy logistic.** Xét bài toán hai lớp
   $y\in\{0,1\}$ với tiên nghiệm $\pi_1=p(y=1)$ và các tham số Bernoulli
   $\theta_{iy}=p(x_i=1\mid y)$.
    1. Hãy chứng minh rằng xác suất hậu nghiệm của Bayes ngây thơ có dạng
       $p(y=1\mid\mathbf x)=\operatorname{sigmoid}(\mathbf w^\top\mathbf x+b)$
       với $\operatorname{sigmoid}(z)=1/(1+e^{-z})$ và
       $w_i=\log\frac{\theta_{i1}(1-\theta_{i0})}{\theta_{i0}(1-\theta_{i1})}$.
       Hãy biểu diễn $b$ qua các $\theta_{iy}$ và $\pi_1$. Trọng số $w_i$ mang dấu gì
       đối với một điểm ảnh có mực ở lớp $1$ thường xuyên hơn so với ở lớp
       $0$?
    1. Ngược lại, hãy chứng minh rằng mọi cặp $(\mathbf w,b)$ đều sinh ra từ một
       cách chọn $\theta_{iy}\in(0,1)$ và $\pi_1\in(0,1)$ nào đó. Như vậy Bayes ngây thơ và
       hồi quy logistic xác định cùng một họ phân phối hậu nghiệm và
       chỉ khác nhau ở cách khớp tham số.
    1. Giả sử hai lớp trong tập huấn luyện tách được tuyến tính.
       Hàm hợp lý có điều kiện của hồi quy logistic thay đổi thế nào khi
       nhân một cặp phân tách $(\mathbf w,b)$ với thừa số $t\to\infty$?
       Điều này kéo theo hệ quả gì cho ước lượng hợp lý cực đại của
       $(\mathbf w,b)$? Trong khi đó Bayes ngây thơ có làm trơn Laplace
       trả về cặp $(\mathbf w,b)$ như thế nào trên cùng tập dữ liệu ấy?
   :exlabel:`ex_mdl-naive-bayes-discussion-after-eqref-eq`

<!--en:3f340057-->
1. **Phân phối có điều kiện theo lớp dạng Gauss.** Một đặc trưng đơn lẻ tuân theo
   $x\mid y=0\sim\mathcal N(0,1)$ và $x\mid y=1\sim\mathcal N(0,4)$, đồng thời cả hai
   lớp có cùng tiên nghiệm $1/2$.
    1. Hãy tìm tập các giá trị $x$ mà bộ phân loại Bayes gán cho lớp $1$.
       Vì sao không một ngưỡng cắt đơn lẻ nào trên $x$ tạo ra được tập này? Đặc trưng biến đổi
       nào sẽ biến biên quyết định thành một ngưỡng cắt đơn giản?
    1. Trong không gian $d$ chiều, Bayes ngây thơ Gauss với phương sai riêng cho từng lớp
       có điểm số lớp
       $$\log p(y)-\sum_{i=1}^d\left[\frac{(x_i-\mu_{iy})^2}{2\sigma_{iy}^2}+\frac12\log\left(2\pi\sigma_{iy}^2\right)\right].$$
       Hãy chứng minh rằng biên quyết định giữa hai lớp là một mặt bậc hai
       không chứa các số hạng chéo $x_ix_j$.
    1. Hai lớp trong không gian hai chiều có tiên nghiệm bằng nhau và phân phối
       có điều kiện theo lớp là $\mathcal N(\mathbf 0,\boldsymbol\Sigma_+)$ cùng
       $\mathcal N(\mathbf 0,\boldsymbol\Sigma_-)$ với
       $\boldsymbol\Sigma_\pm=\left(\begin{smallmatrix}1&\pm\rho\\\pm\rho&1\end{smallmatrix}\right)$
       cho $0<\rho<1$ nào đó. Hãy chứng minh rằng hiệu hai điểm số lớp
       bằng $2\rho x_1x_2/(1-\rho^2)$, do đó bộ phân loại Bayes gán
       lớp $+$ khi và chỉ khi $x_1x_2>0$, mặc dù từng điểm số riêng lẻ vẫn
       phụ thuộc vào $x_1^2+x_2^2$. Hai lớp này có cùng các phân phối biên, nên
       Bayes ngây thơ Gauss chỉ đoán ngang mức ngẫu nhiên kể cả khi có lượng dữ liệu vô hạn. Dưới
       $\mathcal N(\mathbf 0,\boldsymbol\Sigma_+)$, ta có
       $P(x_1x_2>0)=\frac12+\frac1\pi\arcsin\rho$ (công thức Sheppard). Hãy tìm
       lỗi Bayes dưới dạng hàm theo $\rho$ và tính giá trị tại
       $\rho=0.1$ cùng $\rho=0.9$.
   :exlabel:`ex_mdl-naive-bayes-gaussian-boundaries`

<!--en:ae5df3bc-->
1. **Hai mô hình biến cố cho văn bản.** Bộ từ vựng $V$ gồm bốn từ
   *goal*, *match*, *vote* và *poll*. Tập huấn luyện chứa ba
   văn bản thể thao là "goal goal match", "goal match match" và "match vote",
   cùng ba văn bản chính trị là "vote poll poll", "vote vote match" và
   "poll vote". Mô hình đa thức xem mỗi văn bản như một chuỗi các
   lần rút từ độc lập từ một phân phối đặc trưng theo lớp trên $V$. Mô hình
   Bernoulli chỉ ghi nhận cho từng từ thuộc $V$ xem từ đó có xuất hiện trong
   văn bản hay không.
    1. Hãy ước lượng cả hai mô hình kèm làm trơn Laplace. Với mô hình
       đa thức, cộng thêm $1$ vào số đếm từng từ của mỗi lớp và cộng $|V|$ vào
       tổng số từ của lớp đó. Với mô hình Bernoulli, ước lượng xác suất một
       từ xuất hiện bằng $(n_{iy}+1)/(n_y+2)$, trong đó $n_{iy}$ đếm số
       văn bản thuộc lớp $y$ có chứa từ thứ $i$.
    1. Hãy phân loại văn bản "goal match poll poll" bằng cả hai mô hình. Những
       từ nào dẫn dắt quyết định của từng mô hình?
    1. Hãy ghép nối một văn bản với chính nó $k$ lần liên tiếp. Log tỷ số cược hậu nghiệm
       của hai mô hình thay đổi như thế nào? Trong văn bản thực tế, một từ đã xuất hiện
       một lần trong tài liệu thường có xu hướng lặp lại tiếp :cite:`Church.Gale.1995` – hiện tượng
       mà bài tập :exref:`ex_mdl-distributions-word-burstiness`
       trong :numref:`sec_mdl-distributions` tái tạo lại. Hiện tượng này vi phạm giả thiết nào của
       mô hình đa thức?
   :exlabel:`ex_mdl-naive-bayes-two-event-models`

<!--en:9dfa4f0e-->
1. [code] **So sánh ghép cặp.** Bài học đã so sánh Bayes ngây thơ với hồi quy
   softmax qua độ chính xác của hai vector dự đoán `pred` và `pred_sr`.
    1. Hãy chạy bootstrap trên hiệu độ đúng sai của từng ảnh với cùng bộ
       chỉ số lấy mẫu lại cho cả hai mô hình, và báo cáo khoảng tin cậy 95% cho
       hiệu hai độ chính xác.
    1. Hãy so sánh bề rộng của khoảng tin cậy này với bề rộng của hai khoảng tin cậy
       biên và với sai số chuẩn không ghép cặp
       $\sqrt{p_1(1-p_1)/n+p_2(1-p_2)/n}$. Hãy tính hệ số tương quan giữa hai
       vector chỉ báo đúng sai và dùng nó để giải thích vì sao phép ghép cặp giúp thu hẹp khoảng bất định.
    1. Hãy đếm số ảnh kiểm tra mà cả hai mô hình cùng sai, chỉ riêng Bayes
       ngây thơ đoán đúng và chỉ riêng hồi quy softmax đoán đúng. Những số đếm nào
       trong ba con số đó quyết định hiệu hai độ chính xác? Bảng đếm sẽ có dạng
       như thế nào đối với một mô hình chỉ khác Bayes ngây thơ ở chỗ
       sửa được một số lỗi của nó mà không tạo thêm lỗi mới?
   :exlabel:`ex_mdl-naive-bayes-paired-comparison`

<!--en:a0d57b26-->
1. **Bằng chứng bị nhân bản và tương quan.** Hai lớp có tiên nghiệm bằng nhau,
   và một đặc trưng nhị phân có $p(x=1\mid y=1)=0.8$ cùng $p(x=1\mid y=0)=0.2$.
    1. Một quy trình dữ liệu lưu lặp đặc trưng đó $k$ lần. Hãy tìm $k$ nhỏ nhất để
       Bayes ngây thơ tuyên bố độ tự tin ít nhất 99.9% cho những dự đoán
       thực chất chỉ đúng 80% số lần.
    1. Bây giờ lưu hai bản sao chỉ đồng thuận một phần: khi biết $y$, bản sao thứ hai
       bằng bản thứ nhất với xác suất $q$ và trong trường hợp ngược lại được rút mới độc lập
       từ cùng phân phối có điều kiện theo lớp. Hãy chứng minh rằng cả hai
       bản sao đều có cùng phân phối biên như $x$, do đó Bayes ngây thơ vẫn tuyên bố độ tự tin
       $16/17\approx0.94$ khi cả hai bản sao đều bằng $1$. Hãy chứng minh rằng xác suất hậu nghiệm
       đúng bằng $r/(1+r)$ với $r=4(0.8+0.2q)/(0.2+0.8q)$, và tính giá trị cho
       $q\in\{1,0.75,0.5,0.25,0\}$. Mức độ đếm trùng phụ thuộc như thế nào vào
       tương quan giữa hai bản sao?
    1. Hãy chứng minh rằng chia mọi điểm số lớp cho $T=k$ trước khi đưa qua softmax
       sẽ khôi phục đúng xác suất hậu nghiệm ở câu (a). Vì sao kết quả này đòi hỏi hai lớp phải có tiên nghiệm bằng nhau?
       (Số hạng tiên nghiệm cũng bị chia cho $k$.)
   :exlabel:`ex_mdl-naive-bayes-duplicated-features`

<!--en:40c7328a-->
1. [code] **Dịch chuyển nhãn.** Dưới hiện tượng dịch chuyển nhãn
   (:numref:`sec_environment-and-distribution-shift`), phân phối tiên nghiệm đích
   $p_T(y)$ khác với tiên nghiệm nguồn $p_S(y)$, trong khi
   $p(\mathbf x\mid y)$ giữ nguyên không đổi.
    1. Hãy chứng minh rằng xác suất hậu nghiệm dưới tiên nghiệm đích thỏa mãn
       $p_T(y\mid\mathbf x)\propto p_S(y\mid\mathbf x)\,p_T(y)/p_S(y)$. Vì sao
       Bayes ngây thơ không cần huấn luyện lại để áp dụng công thức hiệu chỉnh này?
    1. Hãy dựng một tập kiểm tra trong đó áo len chui đầu chiếm tới 90% số ảnh: gồm toàn bộ
       1000 ảnh kiểm tra của áo len chui đầu và 111 ảnh rút ngẫu nhiên từ các lớp
       còn lại. Hãy so sánh độ chính xác của `pred` trên tập này với quy tắc
       đã hiệu chỉnh ở câu (a) khi đặt $p_T(\text{pullover})=0.9$ và
       $p_T(y)=1/90$ cho mọi lớp khác.
    1. Phép hiệu chỉnh cộng thêm $\log 9\approx2.2$ nat vào điểm số áo len chui đầu và
       trừ $2.2$ khỏi các lớp còn lại. Hãy đối chiếu lượng dịch này với khoảng cách điểm số trong
       ô mã `#mdl-naive-bayes-calibration-3` và giải thích quy mô thay đổi
       bạn đo được ở câu (b).
   :exlabel:`ex_mdl-naive-bayes-label-shift`

<!--en:7b102511-->
1. [code] **Co giãn nhiệt độ.** ● Bài tập
   :exref:`ex_mdl-naive-bayes-duplicated-features` chỉ ra rằng chia
   các điểm số lớp cho $T=k$ sẽ hóa giải hiện tượng nhân bản đặc trưng gấp $k$ lần. Trên
   Fashion-MNIST, hệ số nhân bản hiệu dụng là chưa biết nên kỹ thuật co giãn nhiệt độ
   :cite:`Guo.Pleiss.Sun.Weinberger.2017` khớp $T$ trên tập dữ liệu giữ riêng:
   xác suất hậu nghiệm trở thành hàm softmax của $s_y(\mathbf x)/T$.
    1. Hãy khớp lại mô hình trên $50{,}000$ ảnh huấn luyện đầu tiên và chọn
       $T$ bằng cách cực tiểu hóa hàm âm log hợp lý trung bình của
       xác suất hậu nghiệm trên $10{,}000$ ảnh còn lại. Vì sao $T$ không làm thay đổi
       độ chính xác kiểm tra?
    1. Hãy áp dụng giá trị $T$ vừa khớp lên điểm số của mô hình $50{,}000$ ảnh đó
       trên tập kiểm tra, rồi lập lại bảng độ tin cậy của ô mã
       `#mdl-naive-bayes-calibration-3` với các mốc chia ngăn $0$, $0.5$,
       $0.7$, $0.9$, $0.99$ và $1$. Hãy so sánh độ tự tin công bố trung bình với
       độ chính xác thực tế.
    1. Trong bối cảnh của bài tập
       :exref:`ex_mdl-naive-bayes-duplicated-features`, hãy chứng minh rằng
       độ lệch chuẩn của hiệu điểm số trên dữ liệu thực gấp $\sqrt k$ lần
       độ lệch chuẩn mà mô hình tự dự đoán. Hãy tính bình phương của
       tỷ số này cho ba cặp áo len/áo khoác, áo phông/áo sơ mi và
       áo len/áo sơ mi, rồi đối chiếu với giá trị $T$ khớp được.
    1. Hãy áp dụng phép hiệu chỉnh tiên nghiệm của bài tập
       :exref:`ex_mdl-naive-bayes-label-shift` lên phân phối hậu nghiệm đã co giãn nhiệt độ
       trên tập kiểm tra dựng ở bài đó. Vì sao tiên nghiệm đã hiệu chỉnh
       làm thay đổi nhiều dự đoán hơn hẳn sau khi đã co giãn nhiệt độ?
   :exlabel:`ex_mdl-naive-bayes-temperature-scaling`

<!--en:4cb400c9-->
1. [code] **Điểm ảnh bị khuyết.** Hãy che ẩn ngẫu nhiên một nửa số điểm ảnh của mỗi ảnh kiểm tra
   bằng mặt nạ logic `M` có cùng kích thước với `X_test` nhận giá trị `True` tại
   các điểm ảnh nhìn thấy được.
    1. Hãy chứng minh rằng dưới mô hình sinh, lấy tổng biên khử một điểm ảnh bị ẩn khỏi
       $p(\mathbf x\mid y)$ tương đương với xóa bỏ nhân tử của nó, sao cho điểm số của phần
       điểm ảnh nhìn thấy là $\log p(y)+\sum_{i\text{ visible}}\log p(x_i\mid y)$.
       Hãy lập trình công thức này bằng hai tích ma trận
       `(X_test * M) @ np.log(P_xy).T + ((1 - X_test) * M) @ np.log(1 - P_xy).T`
       cộng với log tiên nghiệm, rồi so sánh độ chính xác đạt được với mức 71% trên ảnh
       đầy đủ.
    1. Thay vào đó, hãy điền các điểm ảnh bị ẩn bằng $0$, bằng $1$ hoặc bằng trung bình của
       các ảnh huấn luyện rồi chấm điểm bằng công thức dạng affine. Hãy giải thích từng mức
       độ chính xác dựa vào :eqref:`eq_mdl-naive_bayes_affine`; việc điền bằng
       $0$ thực chất đã cộng thêm lượng nào vào điểm số của mỗi lớp?
    1. Hãy chấm điểm mô hình hồi quy softmax trong bài học trên các bức ảnh có điểm ảnh ẩn
       được đặt bằng $0$. Mô hình phân biệt thiếu mất phép toán nào
       mà mô hình sinh đã sử dụng ở câu (a)?
   :exlabel:`ex_mdl-naive-bayes-missing-pixels`

<!--en:905d616c-->
1. [extended] **Học sinh đối chiếu với học phân biệt.** ●●
   :citet:`Ng.Jordan.2002` so sánh Bayes ngây thơ với hồi quy logistic – mô hình mà
   theo bài tập :exref:`ex_mdl-naive-bayes-discussion-after-eqref-eq`
   khớp cùng một họ phân phối hậu nghiệm bằng cách cực đại hóa hàm hợp lý
   có điều kiện. Họ chứng minh rằng các tham số Bayes ngây thơ tiến sát
   giá trị quần thể chỉ sau số lượng mẫu tăng theo hàm logarit của $d$. Với
   hồi quy logistic, số mẫu cần thiết để tiến sát
   lỗi tiệm cận tối đa tăng tuyến tính theo $d$, và trong trường hợp xấu nhất cũng
   tối thiểu tăng tuyến tính theo $d$. Trên nhiều tập trong số $15$ tập dữ liệu của họ, Bayes ngây thơ
   có lỗi kiểm tra thấp hơn khi tập huấn luyện nhỏ, còn hồi quy logistic thắng thế
   khi tập huấn luyện lớn.
    1. Giả sử mỗi lớp có ít nhất $m$ mẫu huấn luyện. Hãy dùng bất đẳng thức Hoeffding
       (:numref:`sec_mdl-concentration-generalization`) kết hợp cận hợp để chứng minh rằng
       toàn bộ $2d$ ước lượng chưa làm trơn $\hat\theta_{iy}$ của mô hình hai lớp
       nằm cách giá trị quần thể không quá $\varepsilon$ với xác suất
       ít nhất $1-\delta$ khi
       $$m\ge\frac{\log(4d/\delta)}{2\varepsilon^2}.$$
       Hãy tính giá trị cận này tại $d=784$, $\varepsilon=0.05$ và $\delta=0.05$.
    1. Một cận đều trên $|\hat\theta_{iy}-\theta_{iy}|$ tự thân nó chưa chặn được
       mức biến thiên của điểm số lớp. Vì sao lại như vậy đối với các điểm ảnh có
       $\theta_{iy}$ nằm sát $0$ hoặc $1$, chẳng hạn điểm ảnh ở góc khung hình
       mang trọng số phân biệt áo len – áo khoác lớn nhất nêu trong bài? Cần giả thiết
       thêm điều kiện gì trên các $\theta_{iy}$ để điểm số lớp hội tụ cùng tốc độ
       với các tham số?
    1. Hãy thu hẹp dữ liệu về hai lớp áo len chui đầu và áo khoác. Ứng với các tổng kích thước
       tập huấn luyện $n\in\{10,20,50,100,200,500,1000,2000,5000\}$ và trên toàn bộ
       $12{,}000$ ảnh, hãy rút các tập con huấn luyện ngẫu nhiên có chứa cả hai
       lớp: $20$ lần cho mỗi kích thước từ $n=200$ trở xuống và $5$ lần cho mỗi kích thước lớn
       hơn. Hãy khớp Bayes ngây thơ kèm làm trơn Laplace và hồi quy logistic
       không có suy giảm trọng số. Khi $n$ nhỏ, dữ liệu huấn luyện tách được tuyến tính
       và theo bài tập :exref:`ex_mdl-naive-bayes-discussion-after-eqref-eq`c thì mất mát
       logistic không có điểm cực tiểu hữu hạn, vì vậy hãy chạy một số bước hạ gradient toàn batch cố định
       xuất phát từ khởi tạo bằng không. Hãy vẽ lỗi kiểm tra trung bình của cả hai
       bộ phân loại theo $n$ trên trục logarit bằng `d2l.plot`. Trong
       khoảng giá trị nào của $n$ (nếu có) thì Bayes ngây thơ đạt lỗi thấp hơn?
    1. Hãy lặp lại câu (c) trên dữ liệu tổng hợp thỏa mãn đúng giả thiết ngây thơ:
       rút nhãn cân bằng rồi lấy mẫu độc lập từng điểm ảnh từ
       $\mathrm{Bernoulli}(\theta_{iy})$ với các $\theta_{iy}$ ước lượng
       từ toàn bộ ảnh huấn luyện của hai lớp. Hai đường cong học
       và mức lỗi tiệm cận của chúng thay đổi ra sao?
    1. Định lý 4 của :citet:`Ng.Jordan.2002` chặn phần lỗi dư của Bayes
       ngây thơ qua xác suất hiệu điểm số của mô hình quần thể
       rơi vào vùng lân cận số không. Hãy so sánh xác suất này trên điểm ảnh thật và trên
       dữ liệu tổng hợp của câu (d), đồng thời giải thích cách phép so sánh này kết hợp với
       các mức lỗi tiệm cận ở câu (c) và (d) lý giải hình dạng của hai cặp
       đường cong học.
   :exlabel:`ex_mdl-naive-bayes-generative-vs-discriminative`

<!--en:2fcf4a1f-->
[Thảo luận](https://d2l.discourse.group/t/418)

<!--en:f8d644e1-->
[Thảo luận](https://d2l.discourse.group/t/1100)

<!--en:847c7565-->
[Thảo luận](https://d2l.discourse.group/t/1101)

<!--en:847c7565-2-->
[Thảo luận](https://d2l.discourse.group/t/1101)

<!--en:ad1a4b34-->
Bayes ngây thơ cùng bộ phân loại sinh và phân biệt<br>**sinh so với phân biệt · độc lập có điều kiện · làm trơn Laplace · tính tuyến tính theo log-odds · hiệu chuẩn và tự tin quá mức**

<!--en:cdbb7a1f-->
::: {.slide title="10^236 ảnh nhị phân nhưng chỉ có 60 000 mẫu huấn luyện"}

<!--en:ccb1ec6c-->
[Động lực và sự bùng nổ tổ hợp]{.kicker}

<!--en:06bfbcc7-->
Ở các chương trước, ta đã huấn luyện hồi quy softmax trên Fashion-MNIST bằng hạ gradient trực tiếp trên xác suất nhãn có điều kiện $p(y \mid \mathbf{x})$ ($7{,}850$ tham số, độ chính xác $\approx 83\%$). Điều gì xảy ra nếu thay vào đó ta mô hình hóa cách từng lớp trang phục sinh ra ảnh $p(\mathbf{x} \mid y)$ rồi đảo ngược qua quy tắc Bayes?

<!--en:8bcfc1e2-->
- **Bức tường tổ hợp:** Ngay cả khi giản lược mỗi điểm trong $d = 28 \times 28 = 784$ điểm ảnh thành một bit nhị phân $x_i \in \{0, 1\}$ (có mực hoặc trắng), vẫn có tới $2^{784} \approx 10^{236}$ ảnh nhị phân khác nhau.

<!--en:a36d653c-->
- **Bảng tra không ràng buộc là bất khả thi:** Xác định một phân phối tùy ý $p(\mathbf{x} \mid y)$ cần $2^{784} - 1$ tham số xác suất tự do cho mỗi lớp, trong khi toàn bộ tập huấn luyện chỉ có $60{,}000$ ảnh ($6{,}000$ ảnh mỗi lớp).

<!--en:a80fe847-->
- **Đường tắt Bayes ngây thơ:** Giả định rằng khi đã biết lớp $y$, cả $d$ đặc trưng độc lập có điều kiện với nhau – đưa việc huấn luyện về phép đếm tần suất từng điểm ảnh và việc dự đoán về phép cộng log-odds.

<!--en:c2e62719-->
::: {.slide title="Quy tắc Bayes: hướng tiếp cận sinh so với phân biệt"}

<!--en:140639c5-->
[Hai họ bộ phân loại]{.kicker}

<!--en:3c842c97-->
- **Hướng tiếp cận sinh (Bayes ngây thơ):** Khớp riêng $p(\mathbf{x} \mid y)$ và $p(y)$ cho từng lớp, sau đó đảo ngược qua tử số Bayes $p(y)\prod_i p(x_i \mid y)$.

<!--en:1e793eea-->
- **Hướng tiếp cận phân biệt (hồi quy softmax):** Bỏ qua việc mô hình hóa $p(\mathbf{x} \mid y)$ và tối ưu hóa trực tiếp biên quyết định $p(y \mid \mathbf{x})$ bằng NLL có điều kiện.

<!--en:28e6bee8-->
::: {.slide title="Giả thiết độc lập có điều kiện ngây thơ"}

<!--en:d1d2a0bb-->
[Phân tích nhân tử mật độ có điều kiện theo lớp]{.kicker}

<!--en:fe882cdf-->
- **Quên lịch sử đặc trưng:** Bayes ngây thơ giả định rằng khi đã biết lớp $y$, việc biết một đặc trưng $x_i$ không cho biết thêm điều gì về đặc trưng $x_j$ khác:
  $$p(\mathbf{x} \mid y) = \prod_{i=1}^d p(x_i \mid y)$$

<!--en:313fa164-->
- **Giảm số tham số theo cấp số mũ:** Với $d = 784$ đặc trưng nhị phân và $K = 10$ lớp, $2^{784} - 1$ tham số mỗi lớp thu gọn về $784$ tần suất Bernoulli $\theta_{iy} = p(x_i = 1 \mid y)$ (mỗi tần suất ước lượng với sai số chuẩn $\le \frac{0.5}{\sqrt{6000}} \approx 0.0065$).

<!--en:5f5bdd82-->
- **Độc lập đồng thời so với độc lập từng cặp:** Không tương quan từng cặp không suy ra độc lập có điều kiện đồng thời (ví dụ nếu $x_1, x_2$ là hai bit cân bằng và $x_3 = x_1 \oplus x_2$ thì mọi cặp đều độc lập nhưng $p(1,1,1) = 0 \neq \frac{1}{8}$).

<!--en:1c9ce51b-->
::: {.slide title="Ví dụ chi tiết: tính tay bộ lọc thư rác hai từ"}

<!--en:b08ecb18-->
[Nhân các tỷ số hợp lý]{.kicker}

<!--en:e41684d8-->
- **Nhân bằng chứng:** Tỷ số cược tiên nghiệm ($2/3$), sự xuất hiện của `"free"` ($\times 4.5$) và sự vắng mặt của `"meeting"` ($\times 3.0$) nhân lại thành tỷ số cược hậu nghiệm $9:1$ ($P = 0.90$).

<!--en:70533c54-->
- **Cộng log-odds:** Trong không gian logarit, phép nhân các tỷ số hợp lý trở thành phép cộng các log-odds ($-0.41 + 1.50 + 1.10 = +2.20$ nat).

<!--en:773dd669-->
::: {.slide title="Phép đếm hợp lý cực đại và quyền phủ quyết của số đếm bằng không"}

<!--en:39c3e00f-->
[Làm trơn cộng một Laplace]{.kicker}

<!--en:353bfa84-->
Dưới giả thiết độc lập có điều kiện, hàm log hợp lý trên tập huấn luyện tách thành các hàm log hợp lý tung đồng xu độc lập cho từng lớp $y$ và đặc trưng $i$ (với $n_y$ là số mẫu của lớp đó và $n_{iy}$ là số mẫu kích hoạt đặc trưng tương ứng trong lớp $y$):

<!--en:89ffa8ef-->
- **Bệnh lý số đếm bằng không của MLE thô ($\hat{\theta}_{iy} = n_{iy}/n_y$):** Hễ $n_{iy} = 0$ (như từ `"meeting"` trong $4$ thư rác huấn luyện), $\hat{\theta}_{iy} = 0$ làm mọi mẫu kiểm tra về sau có $x_i = 1$ nhận tử số Bayes bằng $0$ cho lớp $y$ – một đặc trưng duy nhất phủ quyết toàn bộ lớp đó.

<!--en:1e8ed807-->
- **Làm trơn Laplace (trung bình hậu nghiệm Beta):** Cộng thêm một mẫu dương ảo và một mẫu âm ảo cho trung bình hậu nghiệm dưới tiên nghiệm đều $\mathrm{Beta}(1,1)$:
  $$\hat{\theta}_{iy} = \frac{n_{iy} + 1}{n_y + 2} \in (0, 1)$$
  Nhờ làm trơn, bức thư chứa cả `"free"` lẫn `"meeting"` nhận xác suất thư rác là $0.32$ thay vì $0$.

<!--en:134262d9-->
::: {.slide title="Ngăn tràn dưới dấu phẩy động trong không gian logarit"}

<!--en:1d7f3c62-->
[Điểm số lớp cộng tính]{.kicker}

<!--en:1d1ce785-->
Nhân trực tiếp $d = 784$ xác suất điểm ảnh $\prod_{i=1}^{784} p(x_i \mid y)$ trong số học dấu phẩy động thất bại thảm hại: nếu mỗi thừa số là $1/2$, tích của chúng bằng $2^{-784} \approx 10^{-236}$, thấp hơn rất xa số dương dưới chuẩn nhỏ nhất của `float32` ($1.4 \times 10^{-45}$). Phép lấy logarit chuyển tích thành **điểm số lớp** cộng tính:

<!--en:077c822d-->
Kiểm tra các số mũ thập phân $\log_{10} = s_y(\mathbf{x}) / \log 10$ trên $10{,}000$ ảnh kiểm tra Fashion-MNIST khẳng định vì sao không gian logarit là bắt buộc:

<!--en:ddd90c3c-->
::: {.slide title="Định lý: Bayes ngây thơ Bernoulli là một bộ phân loại tuyến tính"}

<!--en:2568fb5b-->
[Ma trận trọng số log-odds và hệ số bù]{.kicker}

<!--en:9b4be85c-->
Với đặc trưng nhị phân $x_i \in \{0, 1\}$, ta viết được $\log p(x_i \mid y) = x_i \log\theta_{iy} + (1 - x_i)\log(1 - \theta_{iy})$. Gom các số hạng nhân với $x_i$ và các số hạng độc lập với $x_i$ cho thấy mọi điểm số lớp đều là **hàm affine theo $\mathbf{x}$**:

<!--en:ad8ebdc8-->
- **Kiến trúc trùng khít với hồi quy softmax:** Bayes ngây thơ Bernoulli lưu một ma trận trọng số $\mathbf{W}$ cỡ $10 \times 784$ (trong đó $w_{iy}$ là log-odds điểm ảnh $i$ có mực ở lớp $y$) và vector hệ số điều chỉnh $\mathbf{b}$ gồm $10$ phần tử (trong đó $b_y$ là điểm log của bức ảnh trắng hoàn toàn).

<!--en:00d4aa93-->
- **Tương đương nhị phân với hồi quy logistic:** Với $K = 2$ lớp, $p(y = 1 \mid \mathbf{x}) = \operatorname{sigmoid}\bigl((\mathbf{w}_1 - \mathbf{w}_0)^\top \mathbf{x} + b_1 - b_0\bigr)$.

<!--en:23497d37-->
- **Biên quyết định của Bayes ngây thơ Gauss:** Với đặc trưng liên tục $x_i \mid y \sim \mathcal{N}(\mu_{iy}, \sigma_{iy}^2)$, phương sai dùng chung ($\sigma_{iy}^2 = \sigma_i^2$) triệt tiêu các số hạng bậc hai $x_i^2$ để tạo biên **tuyến tính**, còn phương sai riêng từng lớp tạo biên **bậc hai chéo** không chứa số hạng chéo $x_i x_j$.

<!--en:9784bba2-->
::: {.slide title="Hình học của siêu phẳng sinh so với siêu phẳng phân biệt"}

<!--en:d8f3bd2f-->
[Vì sao đặc trưng tương quan làm nghiêng biên quyết định]{.kicker}

<!--en:947782ef-->
- **Cùng lớp giả thuyết tuyến tính nhưng nghiệm khớp khác nhau:** Vì sao hai bộ phân loại tuyến tính thuộc đúng cùng một họ mô hình lại có tỷ lệ lỗi khác nhau?

<!--en:2a4bc89b-->
- **Nghiệm khớp sinh ngây thơ (trái, lỗi $19\%$):** Khi hai đặc trưng $x_1, x_2$ tương quan bên trong mỗi lớp, đám mây điểm thực nghiêng chéo. Bayes ngây thơ Gauss khớp các hình elip song song trục ($\operatorname{Cov} = \operatorname{diag}$), và đảo ngược các elip đặt sai mô hình đó qua quy tắc Bayes sẽ đặt siêu phẳng ở góc nghiêng sai.

<!--en:5acd1b58-->
- **Nghiệm khớp phân biệt trực tiếp (phải, lỗi $7\%$):** Khớp trực tiếp $p(y \mid \mathbf{x})$ xoay siêu phẳng theo đúng độ nghiêng tương quan, đạt tỷ lệ lỗi tối ưu Bayes.

<!--en:47516cf7-->
::: {.slide title="Huấn luyện Bayes ngây thơ trên Fashion-MNIST trong bốn dòng mã"}

<!--en:5b479bd3-->
[Đếm một lượt duy nhất trong mã nguồn]{.kicker}

<!--en:fab6ee17-->
Sau khi nhị phân hóa Fashion-MNIST ($x_i = 1$ tại mọi nơi cường độ xám $> 0$, cho tỷ lệ có mực chung là $0.50$), việc khớp toàn bộ $7{,}850$ tham số chỉ cần một lượt đếm duy nhất mà không tốn bước gradient nào:

<!--en:e79b6bb7-->
- **Vì sao làm trơn Laplace là không thể thiếu:** Giày thể thao không bao giờ có mực ở $57$ điểm ảnh sát mép trên khung hình lúc huấn luyện, và có $5$ ảnh kiểm tra mang mực tại vị trí mà lớp thực của chúng chưa từng có mực trong $6{,}000$ mẫu huấn luyện – nếu thiếu số đếm giả $+1 / +2$, cả $5$ ảnh đều nhận điểm $-\infty$ cho lớp thực của mình.

<!--en:b093df2d-->
::: {.slide title="Khuôn mẫu lớp học được so với mẫu điểm ảnh sinh ra"}

<!--en:47027d6d-->
[Những gì mô hình sinh ghi nhớ và bỏ quên]{.kicker}

<!--en:4f04e8b6-->
**Khuôn mẫu lớp theo từng điểm ảnh ($\hat{\theta}_{iy}$)**

<!--en:a931097e-->
**Mẫu tung đồng xu độc lập từng điểm ảnh**

<!--en:18b14184-->
- **Khuôn mẫu phản ánh phân phối biên của dữ liệu:** Mỗi khuôn mẫu bên trái là trung bình chính xác từng điểm ảnh của $6{,}000$ ảnh huấn luyện; mọi mô hình khớp đúng phân phối biên đều cho ra đúng những khuôn mẫu này.

<!--en:d4b16fde-->
- **Mẫu sinh phơi bày ngụy biện độc lập:** Tung $784$ đồng xu độc lập với xác suất $\hat{\theta}_{iy}$ (bên phải) sinh ra đường biên lốm đốm răng cưa vì các điểm ảnh biên lân cận không phối hợp với nhau.

<!--en:bee84fa3-->
::: {.slide title="Định lượng sự vi phạm tính độc lập trên trang phục thực"}

<!--en:2d6f9bcd-->
[Số lần chuyển trạng thái trên hàng và tương quan cặp ở gấu áo]{.kicker}

<!--en:a471f981-->
Ta đo được mức độ vi phạm tính độc lập có điều kiện cả trên toàn cục (đếm số lần chuyển mực – nền dọc theo từng dòng quét ngang) lẫn cục bộ (trên hai điểm ảnh kề nhau ở hàng $26$, cột $14$ và $15$ dọc gấu dưới áo len chui đầu):

<!--en:19620fc2-->
- **Gần như một đặc trưng ghi lặp hai lần:** Mỗi điểm ảnh gấu áo có mực ở $55\%$ số áo len. Giả thiết độc lập dự đoán cả hai cùng có mực ở $0.55^2 = 30\%$ số áo, trong khi trên dữ liệu thực cả hai cùng có mực ở tới **$54\%$** số áo.

<!--en:0672c48b-->
::: {.slide title="Suy luận vector hóa và thanh sai số bootstrap"}

<!--en:456a1645-->
[Độ chính xác kiểm tra 70.6% +/- 0.9%]{.kicker}

<!--en:199ab188-->
Nhờ dạng affine $s_y(\mathbf{x}) = \mathbf{w}_y^\top \mathbf{x} + b_y$, một phép nhân ma trận duy nhất `X_test @ W.T + b` phân loại toàn bộ $10{,}000$ ảnh kiểm tra, và $1{,}000$ lần lấy mẫu lại bootstrap xác nhận sai số chuẩn nhị thức:

<!--en:86d95e34-->
- **Độ chệch cao, độ chênh quá khớp gần bằng không:** Độ chính xác huấn luyện ($71.7\%$) chỉ cao hơn độ chính xác kiểm tra ($70.6\% \pm 0.9\%$) khoảng $1$ điểm phần trăm. Thu thập thêm dữ liệu huấn luyện không thể xóa được $29\%$ lỗi còn lại – nút thắt nằm ở **độ chệch** của giả thiết độc lập.

<!--en:84f5e5a4-->
::: {.slide title="Đối đầu trực tiếp: Bayes ngây thơ so với hồi quy softmax"}

<!--en:1474b258-->
[Cùng họ tuyến tính nhưng khác hàm mục tiêu]{.kicker}

<!--en:a12090b4-->
Phải chăng $71\%$ là mức tốt nhất mà mọi bộ phân loại siêu phẳng tuyến tính có thể đạt được trên điểm ảnh nhị phân $28 \times 28$? Huấn luyện hồi quy softmax ngay trên cùng các vector nhị phân $\mathbf{X}$ bằng cách cực tiểu hóa entropy chéo $-\sum_i \log p(y_i \mid \mathbf{x}_i)$ giải đáp dứt điểm câu hỏi này:

<!--en:3984e686-->
- **Bước nhảy $12$ điểm phần trăm ngay trong cùng họ mô hình:** Hồi quy softmax đạt độ chính xác **khoảng $83\%$** và cắt giảm một nửa số lần nhầm áo len$\leftrightarrow$áo khoác (khoảng $300$ so với $614$) vì hạ gradient phân biệt điều chỉnh đồng thời các trọng số để tránh đếm kép các mảnh điểm ảnh tương quan.

<!--en:9ec9e2c6-->
::: {.slide title="Phân tích ma trận nhầm lẫn qua các nhóm trang phục"}

<!--en:d09f07b7-->
[Nơi phép đếm chật vật nhất]{.kicker}

<!--en:e0eb0c4b-->
Trích ra sáu phần tử ngoài đường chéo lớn nhất của ma trận nhầm lẫn $N_{ij}$ cỡ $10 \times 10$ (cột $j$ là lớp thực, hàng $i$ là lớp dự đoán) chỉ rõ nơi Bayes ngây thơ đánh mất $12$ điểm phần trăm đó:

<!--en:b8f9c7af-->
- **Hai cụm nhầm lẫn chính:** Bốn loại áo thân trên dài tay (áo khoác, áo len chui đầu, áo sơ mi, áo phông) và ba lớp giày dép (dép, giày thể thao, bốt cổ ngắn) chiếm đại đa số lỗi, trong đó áo sơ mi chỉ được nhận đúng **$17\%$** số lần.

<!--en:b922892b-->
- **Các hình dáng đặc trưng vẫn dễ phân biệt:** Những lớp có khuôn hình không gian riêng biệt như quần dài ($91\%$) và giày thể thao ($89\%$) được tách rất gọn ngay cả khi chỉ đếm điểm ảnh độc lập.

<!--en:6b88886d-->
::: {.slide title="Trực quan hóa trọng số phân biệt log-odds"}

<!--en:47f35a52-->
[Diễn giải w_pullover - w_coat]{.kicker}

<!--en:fa42270c-->
- **Hiệu log-odds tuyến tính ($\mathbf{w}_{\text{pullover}} - \mathbf{w}_{\text{coat}}$):** Khi điểm ảnh $i$ có mực ($x_i = 1$) thay vì để trắng ($x_i = 0$), nó làm dịch log-odds giữa áo len chui đầu và áo khoác đi $w_{i,\text{pullover}} - w_{i,\text{coat}}$ nat.

<!--en:6ea25d8b-->
- **Vì sao vùng thân áo màu xanh ($-1$ nat) không bầu cho áo khoác khi có mực:** Điểm ảnh thân áo có mực ở $\approx 99.0\%$ áo len và $\approx 99.6\%$ áo khoác, nên thấy mực ở thân áo chỉ làm dịch log tỷ số $\log\frac{0.990}{0.996} \approx -0.006$ nat. Trọng số $-1$ nat xuất phát từ $-\log\frac{1-0.990}{1-0.996}$: đó là lượng phạt khi điểm ảnh thân áo bị bỏ *trắng*.

<!--en:e71d0431-->
- **Quyết định diễn ra dọc hai sườn đỏ:** Các điểm ảnh bờ vai và ống tay ngoài mới thực sự dẫn dắt sự phân tách trên các mẫu áo có mực.

<!--en:11ee39e9-->
::: {.slide title="Kiểm định hiệu chuẩn: tự tin 99.2% nhưng chỉ đúng 70.6%"}

<!--en:149cbf91-->
[Sai số hiệu chuẩn kỳ vọng (ECE)]{.kicker}

<!--en:95c46a29-->
Lấy hàm mũ rồi chuẩn hóa các điểm số lớp sẽ khôi phục xác suất hậu nghiệm $p(y \mid \mathbf{x}) = \frac{\exp s_y(\mathbf{x})}{\sum_{y'} \exp s_{y'}(\mathbf{x})}$. Gom $10{,}000$ dự đoán kiểm tra vào các ngăn độ tự tin phơi bày tình trạng **tự tin quá mức** trầm trọng:

<!--en:83580eca-->
**92% số ảnh kiểm tra tuyên bố tự tin $\ge 99.9\%$ (`1.000`):** Trên toàn tập kiểm tra, khoảng cách trung vị giữa hai điểm số lớp dẫn đầu lên tới **$60$ nat** ($e^{-60} \approx 10^{-26}$), gây ra sai số hiệu chuẩn kỳ vọng $\mathrm{ECE} = 0.29$ (so với $< 0.03$ của hồi quy softmax).

<!--en:052d1692-->
::: {.slide title="Vì sao đặc trưng tương quan gây tự tin quá mức cực đoan"}

<!--en:b4b10ceb-->
[Định lý bằng chứng nhân bản]{.kicker}

<!--en:b25afe35-->
- **Nhân bản làm nhân log-odds lên $k$ lần:** Khi một manh mối có tỷ số hợp lý $r = 4$ (độ chính xác thực $80\%$) bị sao chép $k = 5$ lần, Bayes ngây thơ báo cáo tỷ số cược $4^5 = 1024$ (tự tin $99.9\%$).

<!--en:d7df09cb-->
- **Khắc phục:** Co giãn nhiệt độ $s_y(\mathbf{x})/T$ với $T = k$ khôi phục log-odds đã hiệu chuẩn mà không làm đổi thứ tự xếp hạng lớp khi tiên nghiệm bằng nhau.

<!--en:95e73be7-->
::: {.slide title="Hiệu chỉnh hậu kỳ: co giãn nhiệt độ và dịch chuyển nhãn"}

<!--en:bed13cdf-->
[Sửa xác suất không cần huấn luyện lại]{.kicker}

<!--en:12482acf-->
Hai điều chỉnh vận hành lúc kiểm tra giúp sửa lại xác suất của Bayes ngây thơ mà không chạm vào $7{,}840$ tần suất điểm ảnh đã học $\hat{\theta}_{iy}$:

<!--en:5ccd06b8-->
- **1. Co giãn nhiệt độ ($p_T(y \mid \mathbf{x}) = \operatorname{softmax}\bigl(s_y(\mathbf{x})/T\bigr)$):** Chia mọi điểm số lớp cho một nhiệt độ vô hướng duy nhất $T > 1$ (khớp bằng cách cực tiểu hóa NLL trên tập kiểm định giữ riêng) co các khoảng cách $60$ nat trở về log-odds đã hiệu chuẩn mà không làm đổi $\operatorname{argmax}_y s_y(\mathbf{x})$. Với $k$ đặc trưng nhân bản dưới tiên nghiệm đều, chọn $T = k$ khôi phục đúng phân phối hậu nghiệm.

<!--en:78adc8b5-->
- **2. Thích nghi dịch chuyển nhãn không cần huấn luyện lại:** Nếu tiên nghiệm lớp khi triển khai $p_T(y)$ khác tiên nghiệm huấn luyện $p_S(y)$ trong khi $p(\mathbf{x} \mid y)$ giữ nguyên (*dịch chuyển nhãn*), bộ phân loại sinh cập nhật hệ số bù chỉ trong một dòng:
  $$s_y^{\mathrm{target}}(\mathbf{x}) = s_y^{\mathrm{source}}(\mathbf{x}) + \log\frac{p_T(y)}{p_S(y)}$$
  (Lưu ý rằng co giãn nhiệt độ phải áp dụng *trước* khi cộng độ dịch tiên nghiệm để tổng đặc trưng $60$ nat không nhấn chìm độ dịch tiên nghiệm $2.2$ nat.)

<!--en:aa24b3d7-->
::: {.slide title="Nơi bộ phân loại sinh chiến thắng: đặc trưng bị khuyết"}

<!--en:327674dd-->
[Lấy phân phối biên giải tích chính xác]{.kicker}

<!--en:f32707ad-->
- **Lấy phân phối biên chính xác:** Cộng khử các điểm ảnh bị che khuất $j \in \mathcal{U}$ đơn giản là lược bỏ nhân tử của chúng khỏi điểm số $s_y(\mathbf{x}_{\mathcal{V}}) = \log p(y) + \sum_{i \in \mathcal{V}} \log p(x_i \mid y)$.

<!--en:38fb3677-->
- **Cạm bẫy điền số không:** Đặt $x_j = 0$ trong $\mathbf{w}_y^\top\mathbf{x} + b_y$ lại coi các điểm ảnh bị che như vùng nền trắng đã quan sát thông qua $b_y = \log p(y) + \sum_j \log(1-\theta_{jy})$.

<!--en:9ffe30cf-->
::: {.slide title="Điểm giao cắt độ phức tạp mẫu của Ng và Jordan (2002)"}

<!--en:6ac9ebaf-->
[Đường cong học O(log d) so với O(d)]{.kicker}

<!--en:331b6f07-->
- **Khi $n$ nhỏ (Bayes ngây thơ có thể thắng):** Vì các tần suất điểm ảnh $1\text{D}$ tách rời nhau, cận hợp trên $2d$ tham số chỉ cần $n = O(\log d)$ mẫu để chạm sàn tiệm cận (phương sai thấp, độ chệch cao hơn).

<!--en:df3f03f7-->
- **Khi $n$ lớn (phương pháp phân biệt thắng):** Hồi quy logistic/softmax khớp $d$ trọng số ràng buộc nhau nên có thể cần $n = O(d)$ mẫu nhưng đạt lỗi tiệm cận thấp hơn. Trên toàn bộ tập huấn luyện Fashion-MNIST: độ chính xác khoảng $83\%$ so với $71\%$.

<!--en:bb42bee3-->
- **Đường cong minh họa sơ đồ định lý.** Việc hai đường có cắt nhau trên Fashion-MNIST hay không và cắt ở đâu được dành làm bài tập thực hành.

<!--en:8df44132-->
::: {.slide title="So sánh tổng hợp bộ phân loại sinh và phân biệt"}

<!--en:9f41cf81-->
[Tổng hợp đối chiếu]{.kicker}

<!--en:1e4a6c96-->
| Khía cạnh | Bayes ngây thơ Bernoulli (sinh) | Hồi quy logistic / softmax (phân biệt) |

<!--en:adcf4423-->
| **Hàm mục tiêu xác suất** | Hợp lý đồng thời $\prod_i p(\mathbf{x}_i \mid y_i)\,p(y_i)$ | Hợp lý có điều kiện $\prod_i p(y_i \mid \mathbf{x}_i)$ |

<!--en:b5cd81d3-->
| **Điểm quyết định $s_y(\mathbf{x})$** | Affine $\mathbf{w}_y^\top \mathbf{x} + b_y$ ($w_{iy} = \log\frac{\theta_{iy}}{1-\theta_{iy}}$) | Affine $\mathbf{w}_y^\top \mathbf{x} + b_y$ (khớp trực tiếp bằng SGD) |

<!--en:54ab405b-->
| **Thuật toán huấn luyện** | Đếm dạng đóng một lượt duy nhất ($O(nd)$) | Tối ưu hóa lặp bằng gradient qua nhiều epoch |

<!--en:dc2bcbbd-->
| **Độ phức tạp mẫu** | **$O(\log d)$** mẫu để chạm sàn tiệm cận | **$O(d)$** mẫu để chạm sàn tiệm cận |

<!--en:c657efae-->
| **Độ chính xác tiệm cận ($n \gg d$)** | Thấp hơn ($70.6\%$ trên Fashion-MNIST; độ chệch cao) | Cao hơn ($\approx 83\%$ trên Fashion-MNIST; độ chệch thấp) |

<!--en:0e5a3a14-->
| **Hiệu chuẩn xác suất** | Tự tin quá mức nặng ($\mathrm{ECE} = 0.29$; đếm kép) | Hiệu chuẩn tốt ($\mathrm{ECE} < 0.03$) |

<!--en:ae32d906-->
| **Khuyết đặc trưng lúc kiểm tra** | Lấy phân phối biên dạng đóng chính xác (bỏ nhân tử) | Không có quy tắc lấy biên; phải điền khuyết |

<!--en:db472332-->
::: {.slide title="Kiểm tra khái niệm: Bayes ngây thơ và hiệu chuẩn"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:24a5f3cd-->
1. **Bayes ngây thơ Bernoulli có học được XOR không?** Giả sử $y = x_1 \oplus x_2$ trên bốn điểm nhị phân $(0,0), (0,1), (1,0), (1,1)$. Vì sao không có bộ tham số Bayes ngây thơ Bernoulli $\theta_{iy} \in (0, 1)$ nào phân loại đúng cả bốn điểm?

<!--en:c3fcefad-->
2. **Manh mối nhân bản đối đầu tiên nghiệm mạnh:** Hai lớp có tỷ số cược tiên nghiệm $\frac{\pi_1}{\pi_0} = \frac{1}{5}$. Một đặc trưng nhị phân $x=1$ có tỷ số hợp lý $r = \frac{p(x=1\mid y=1)}{p(x=1\mid y=0)} = 4$, và quy trình xử lý sao chép $x$ thành ba bản ($k = 3$). Phân phối hậu nghiệm thực dự đoán lớp nào, còn Bayes ngây thơ dự đoán lớp nào?

<!--en:527ecfca-->
3. **Vì sao điền số không không phải là lấy phân phối biên:** Trong hàm điểm affine $s_y(\mathbf{x}) = \mathbf{w}_y^\top \mathbf{x} + b_y$, vì sao việc đặt điểm ảnh bị che khuất $x_i = 0$ không tương đương với lấy tổng biên khử $x_i$ khỏi $p(\mathbf{x} \mid y)$?

<!--en:55575ea1-->
::: {.slide title="Kiểm tra khái niệm: Bayes ngây thơ và hiệu chuẩn (tiếp)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:549fd1ab-->
1. Bayes ngây thơ Bernoulli tạo ra điểm số log-odds affine $(\mathbf{w}_1 - \mathbf{w}_0)^\top \mathbf{x} + (b_1 - b_0)$ có biên quyết định là một siêu phẳng thẳng duy nhất, trong khi XOR không tách được tuyến tính (thậm chí mỗi tần suất biên $\hat{\theta}_{iy} = 1/2$ làm mọi trọng số $w_{iy} = \log 1 = 0$).

<!--en:df2c568e-->
2. Tỷ số cược hậu nghiệm thực là $\frac{1}{5} \times 4 = \frac{4}{5} < 1$, dự đoán **lớp $0$** ($p(y=1\mid x=1) = 4/9 \approx 44\%$). Bayes ngây thơ lại tính tỷ số cược $\frac{1}{5} \times 4^3 = \frac{64}{5} = 12.8 > 1$, lật ngược dự đoán sang **lớp $1$** với độ tự tin công bố $92.8\%$.

<!--en:75647432-->
3. Vì $b_y = \log p(y) + \sum_{j=1}^d \log(1 - \theta_{jy})$ đã cộng sẵn $\log(1 - \theta_{iy})$ cho mọi điểm ảnh, việc đặt $x_i = 0$ tính điểm cho điểm ảnh $i$ như **vùng nền trắng đã quan sát được** ($p(x_i=0\mid y) = 1-\theta_{iy}$) thay vì bỏ hẳn nhân tử của điểm ảnh $i$ (thừa số $1$).

<!--en:c8912351-->
::: {.slide title="Tóm tắt: Bayes ngây thơ và phân loại sinh"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:f932efc8-->
| Khái niệm | Biểu thức toán học | Vai trò trong thống kê và học sâu |

<!--en:29f45595-->
| **Quy tắc Bayes sinh** | $\hat{y} = \operatorname{argmax}_y p(\mathbf{x} \mid y)\,p(y)$ | Đảo ngược mô hình dữ liệu có điều kiện theo lớp thành bộ phân loại |

<!--en:cbfaa886-->
| **Phân tích nhân tử ngây thơ** | $p(\mathbf{x} \mid y) = \prod_{i=1}^d p(x_i \mid y)$ | Thu gọn bảng $2^d - 1$ phần tử mỗi lớp về $d$ phân phối biên độc lập |

<!--en:039f7267-->
| **Làm trơn Laplace** | $\hat{\theta}_{iy} = \frac{n_{iy} + 1}{n_y + 2}$ (trung bình $\mathrm{Beta}(1,1)$) | Ngăn các tổ hợp đặc trưng – lớp chưa gặp ($n_{iy} = 0$) phủ quyết lớp $y$ |

<!--en:6b9c92a7-->
| **Điểm affine log-odds** | $s_y(\mathbf{x}) = \mathbf{w}_y^\top \mathbf{x} + b_y$, $w_{iy} = \log\frac{\theta_{iy}}{1-\theta_{iy}}$ | Chứng minh Bayes ngây thơ Bernoulli là bộ phân loại tuyến tính thuộc họ softmax |

<!--en:7bba0e4b-->
| **Thiên lệch nhân bản bằng chứng** | $\log\text{odds}_{\mathrm{NB}} = \log\frac{\pi_1}{\pi_0} + k\log r(x)$ | Đặc trưng tương quan nhân log-odds lên nhiều lần, thổi phồng độ tự tin ($\mathrm{ECE} = 0.29$) |

<!--en:39894a9b-->
| **Đánh đổi Ng–Jordan** | Bayes ngây thơ: $O(\log d)$ mẫu; logistic: $O(d)$ | Phép đếm sinh hội tụ nhanh hơn khi $n$ nhỏ; SGD phân biệt thắng khi $n$ lớn |
