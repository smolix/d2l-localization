<!--en:dc36ac7b-->
# Làm việc với dữ liệu chuỗi

<!--en:61354138-->
Khi ứng dụng thư điện tử nhìn thấy tiền tố "Thank you for your", nó tự nhiên gợi ý các từ nối tiếp như "help" hoặc "time". Tương tự, một cơ quan khí tượng ghi nhận nhiệt độ mỗi giờ sẽ dựa vào những số đo gần nhất để dự báo giá trị kế tiếp. Trong cả hai tình huống, một dự đoán tốt không chỉ phụ thuộc vào những gì đã xuất hiện trước đó mà còn phụ thuộc vào đúng thứ tự xuất hiện của chúng: xáo trộn câu chữ thành "your thank for you" sẽ làm đổi hẳn phần tiếp nối, và một đường nhiệt độ đang đi xuống đòi hỏi dự báo hoàn toàn khác với một đường đang đi lên. Không mô hình nào ở các chương trước nắm bắt trực tiếp được cấu trúc này, bởi chúng ánh xạ một đầu vào duy nhất có kích thước cố định – một vector $\mathbf{x} \in \mathbb{R}^d$ – sang một đầu ra và đối xử với từng mẫu tách biệt hoàn toàn khỏi phần còn lại. Một câu văn, một bản thu âm hay một dòng dữ liệu cảm biến đều vi phạm cả hai giả định đó: độ dài của chúng thay đổi tùy từng mẫu và các phần tử bên trong phụ thuộc chặt chẽ vào nhau.

<!--en:8b55dc8b-->
Trong mục này, ta phát biểu lại bài toán mô hình hóa chuỗi về một bài toán vốn đã quen thuộc: hồi quy. Ta dự đoán mỗi phần tử dựa trên các phần tử đứng trước nó, thu gọn phần lịch sử ngày một dài ra về một đầu vào kích thước cố định bằng một trong hai cách: giữ lại một cửa sổ gồm các quan sát gần nhất hoặc duy trì một bản tóm lược cập nhật liên tục cho mọi thứ đã gặp tính đến thời điểm hiện tại. Để kiểm nghiệm các ý tưởng này trong một bối cảnh biết rõ quy luật thực chính xác, ta khớp một mô hình tự hồi quy tuyến tính trên cửa sổ cố định vào sóng hình sin có nhiễu. Như ta sẽ sớm nhận thấy, dự báo trước một bước rất đơn giản, trong khi dự báo xa nhiều bước bằng cách cho mô hình ăn lại chính các dự đoán của nó lại khó hơn đáng kể. Phần còn lại của chương sẽ chuyển giao nguyên vẹn những nguyên lý này sang dữ liệu văn bản.

<!--en:f65a78d3-->
## Dữ liệu tuần tự

<!--en:c68629c6-->
Một *chuỗi* là một danh sách có thứ tự gồm các vector đặc trưng $\mathbf{x}_1, \ldots, \mathbf{x}_T$, hoặc trong trường hợp vô hướng là các giá trị $x_1, \ldots, x_T$, trong đó chỉ số $t \in \mathbb{Z}^+$ biểu thị *bước thời gian* còn độ dài $T$ có thể thay đổi từ chuỗi này sang chuỗi khác. Những ví dụ quen thuộc có ở khắp nơi: văn bản là chuỗi các ký tự, từ con hoặc từ; âm thanh (dù là tiếng nói hay âm nhạc) là chuỗi các mẫu dạng sóng hoặc các khung phổ tần; còn chuỗi thời gian như giá cổ phiếu, số đọc cảm biến và dấu hiệu sinh tồn của bệnh nhân lần lượt gửi về từng phép đo một theo thời gian.

<!--en:a982c6e3-->
Mặc dù ta vẫn tiếp tục giả định rằng *toàn bộ* các chuỗi riêng rẽ – chẳng hạn từng văn bản hoàn chỉnh hay từng đợt nằm viện trọn vẹn – được rút độc lập từ một phân phối nền tảng duy nhất trên không gian các chuỗi, ta chắc chắn không thể giả định các phần tử *bên trong* cùng một chuỗi là độc lập với nhau. Phác đồ thuốc mà bệnh nhân nhận vào ngày nằm viện thứ mười phụ thuộc rất mạnh vào diễn biến suốt chín ngày trước đó. Thay vì là điều phiền toái, sự phụ thuộc nội tại này chính là cơ sở giúp quá khứ mang thông tin dự báo: nếu các phần tử liên tiếp độc lập với nhau, việc lấy điều kiện trên những quan sát cũ sẽ chẳng cho ta biết thêm điều gì về giá trị sắp tới. Ta cũng không cần giả định mọi vị trí trong chuỗi đều có chung phân phối biên; đoạn kết của một văn bản thường rất khác câu mở đầu, và tình trạng bệnh nhân biến chuyển dần qua quá trình điều trị theo hướng hồi phục hoặc suy giảm.

<!--en:894ca335-->
Các bài toán dự đoán trên chuỗi xuất hiện dưới nhiều hình thái rõ rệt. Ta có thể muốn gán một nhãn duy nhất cho toàn bộ chuỗi (như phân loại sắc thái cảm xúc của một bài đánh giá phim), sinh ra một chuỗi từ đầu vào cố định (như đặt chú thích cho bức ảnh), hoặc ánh xạ chuỗi đầu vào sang chuỗi đầu ra (như dịch một câu văn hay gỡ băng tiếng nói). Tuy nhiên, trước khi giải quyết bất kỳ mục tiêu có giám sát nào, việc mô hình hóa bản thân chuỗi thông qua ước lượng xác suất đồng thời $P(x_1, \ldots, x_T)$ mang lại rất nhiều bài học nền tảng. Ước lượng phân phối này không đòi hỏi nhãn gắn ngoài, bởi mỗi phần tử tự nhiên đóng vai trò mục tiêu dự đoán cho các phần tử đứng trước nó. Hơn nữa, một mô hình gán được xác suất cho chuỗi vừa có thể sinh chuỗi mới vừa có thể xếp hạng các ứng viên cạnh tranh – chẳng hạn chọn ra bản gỡ băng hợp lý hơn giữa hai phương án cho cùng một đoạn âm thanh.

<!--en:e481b0b6-->
## Mô hình tự hồi quy

<!--en:578125aa-->
Xét một chuỗi số chẳng hạn chỉ số chứng khoán hay bản ghi nhiệt độ theo từng giờ. Người làm dự báo cần ra quyết định trước phép đo sắp tới chủ yếu quan tâm tới phân phối có điều kiện của giá trị tiếp theo khi biết toàn bộ các quan sát đã ghi nhận được:

<!--en:e8ba4994-->
Vì tiền tố $x_1, \ldots, x_{t-1}$ xuất hiện xuyên suốt chương này, ta viết tắt nó là $x_{<t}$. Ngay cả khi việc ước lượng trọn vẹn phân phối có điều kiện gặp nhiều khó khăn, kỳ vọng có điều kiện $\mathbb{E}[x_t \mid x_{<t}]$ tự thân đã là một tóm lược hữu ích – đại lượng mà ta có thể thử khớp bằng hồi quy tuyến tính (:numref:`sec_linear_regression`). Mọi mô hình thực hiện hồi quy một tín hiệu dựa trên chính các giá trị quá khứ của nó đều được gọi là *mô hình tự hồi quy*, bởi cả đặc trưng lẫn mục tiêu đều lấy từ cùng một chuỗi.

<!--en:63696e68-->
Tuy nhiên, có một vướng mắc xuất hiện ngay lập tức: số lượng đầu vào làm điều kiện trong $x_{<t}$ tăng dần theo $t$, nghĩa là mỗi bước thời gian lại có số lượng đặc trưng khác nhau nên không thể đưa thẳng vào một mô hình đầu vào cố định. Hai chiến lược tổng quát sau hóa giải sự lệch pha này bằng cách nén lịch sử vào một biểu diễn kích thước cố định (:numref:`fig_ar-vs-latent`). Cả hai đều là mô hình tự hồi quy, chỉ khác nhau ở lượng thông tin quá khứ mà chúng giữ lại.

<!--en:2b317836-->
### Cửa sổ cố định

<!--en:fb800885-->
Chiến lược thứ nhất chỉ lấy điều kiện trên $m$ quan sát gần nhất là $x_{t-m}, \ldots, x_{t-1}$ và loại bỏ toàn bộ lịch sử cũ hơn. Với mọi $t > m$, mỗi mẫu huấn luyện đều có đúng $m$ đặc trưng, nên bất kỳ kiến trúc đầu vào cố định nào – tuyến tính hay học sâu – đều áp dụng được ngay. Đây là dạng tự hồi quy cổ điển, với $m$ được gọi là *độ dài cửa sổ*. Cửa sổ cố định rất dễ lập trình và dễ song song hóa qua các bước thời gian, bởi mỗi dự đoán chỉ phụ thuộc vào lát cắt cục bộ của riêng nó trên chuỗi. Nhược điểm của cách làm này là một chân trời cứng nhắc: mọi sự kiện lùi xa quá $m$ bước về trước đều hoàn toàn vô hình đối với mô hình.

<!--en:0be973ac-->
### Tóm lược tiềm ẩn

<!--en:632e477a-->
Chiến lược thứ hai duy trì một bản tóm lược chạy kích thước cố định $\mathbf{h}_t$ cho toàn bộ các quan sát $x_1, \ldots, x_t$, cập nhật đệ quy mỗi khi có giá trị mới gửi tới theo $\mathbf{h}_t = g(\mathbf{h}_{t-1}, x_t)$ và dự đoán phần tử kế tiếp từ bản tóm lược đó qua $\hat{x}_{t+1} = f(\mathbf{h}_t)$. Vì $\mathbf{h}_t$ không bao giờ được quan sát trực tiếp, mô hình như vậy được gọi là *mô hình tự hồi quy tiềm ẩn*. Vector trạng thái $\mathbf{h}_t$ luôn chiếm cùng một dung lượng bộ nhớ cố định bất kể chuỗi dài tới đâu, cho phép mô hình tóm lược lịch sử dài tùy ý trong không gian bị chặn. Các mạng nơ-ron hồi tiếp (:numref:`sec_rnn`) chính là những mô hình tự hồi quy tiềm ẩn với hàm chuyển trạng thái $g$ học từ dữ liệu, cũng giống như các mô hình không gian trạng thái của :numref:`chap_modern_rnn`. Quyết định xem trạng thái ẩn cần ghi nhớ điều gì và cập nhật nó sao cho đáng tin cậy là những câu hỏi thiết kế trọng tâm của các chương đó.

<!--en:3e444837-->
![Hai cách cung cấp đầu vào kích thước cố định cho mô hình chuỗi. (trái) Cửa sổ cố định lấy điều kiện trên $m$ quan sát gần nhất và bỏ phần còn lại. (phải) Tóm lược tiềm ẩn truyền đi trạng thái $\mathbf{h}_t$ tóm tắt toàn bộ quá khứ trong kích thước cố định.](../img/mdl-rnn-ar-vs-latent.svg)

<!--en:56544633-->
### Từ xác suất có điều kiện đến toàn chuỗi

<!--en:b2ebf13c-->
Dù chọn cách biểu diễn nào, các phân phối có điều kiện một bước cũng xác định trọn vẹn mô hình xác suất trên toàn bộ chuỗi. Theo *quy tắc dây chuyền của xác suất*, mọi phân phối đồng thời đều phân tích thành tích của các phân phối có điều kiện, mỗi bước thời gian một thừa số lấy điều kiện trên toàn bộ các phần tử đi trước:

<!--en:da6c1542-->
Tại $t = 1$, tiền tố $x_{<1}$ rỗng nên thừa số đầu tiên đơn giản là $P(x_1)$. Vì đồng nhất thức này đúng chính xác cho mọi phân phối đồng thời trên chuỗi, việc mô hình hóa phần tử kế tiếp tương đương hoàn toàn về mặt toán học với mô hình hóa cả chuỗi. Chẳng hạn, với một cụm ba từ,

<!--en:db4e2c4c-->
do đó nếu mô hình lần lượt gán các xác suất $0.05$, $0.01$ và $0.2$ cho ba thừa số đó thì cả câu nhận xác suất đồng thời bằng $10^{-4}$. Trong thực hành, ta chấm điểm một chuỗi bằng cách cộng tổng logarit của các xác suất có điều kiện thay vì nhân trực tiếp chúng lại, nhằm tránh lỗi tràn dưới số học trên các chuỗi dài. Để sinh một chuỗi mới, ta đảo chiều quy trình: lấy mẫu $x_1$, tiếp đó lấy mẫu $x_2$ khi biết $x_1$, và tiếp tục đưa từng giá trị vừa rút được vào phân phối có điều kiện của bước kế tiếp.

<!--en:592d8204-->
Hãy lưu ý rằng :eqref:`eq_chain_rule` đã ngầm chọn một trật tự phân tích: ta tách chuỗi từ trái sang phải. Về nguyên tắc, bất kỳ hoán vị nào của các chỉ số cũng cho một phân tích hợp lệ về mặt toán học. Tuy nhiên, trong những miền có tính nhân quả, chiều thuận thời gian thường dễ mô hình hóa hơn nhiều, bởi dự đoán kết quả từ nguyên nhân có xu hướng đơn giản hơn bài toán ngược :cite:`Peters.Janzing.Scholkopf.2017`. Vì dự báo tương lai từ quá khứ cũng chính là nhu cầu thực tế của ta, toàn bộ chương này luôn phân tích chuỗi theo chiều từ trái sang phải.

<!--en:1a1472de-->
Khi các phần tử của chuỗi là những token rời rạc, mỗi phân phối có điều kiện trở thành một bộ phân loại trên bộ từ vựng, và bài toán ước lượng $P(x_1, \ldots, x_T)$ được gọi là *mô hình hóa ngôn ngữ* (:numref:`sec_language-model`). Trong đoạn còn lại của mục này, ta tạm gắn bó với các giá trị liên tục để tập trung trực tiếp vào cơ chế dự báo tự hồi quy.

<!--en:cd034ab6-->
## Mô hình Markov và tính dừng

<!--en:12aecfa3-->
Việc sử dụng cửa sổ cố định ngầm giả định rằng các quan sát cũ hơn có thể được bỏ qua một cách an toàn, trong khi việc khớp một mô hình duy nhất trên mọi bước thời gian giả định rằng quy tắc dự đoán bên dưới không trôi dạt theo thời gian. Cả hai giả định đều là những khái niệm kinh điển trong xác suất và phân tích chuỗi thời gian.

<!--en:435b801b-->
### Điều kiện Markov

<!--en:455884ce-->
Khi việc đặt điều kiện trên $m$ bước gần nhất mang lại năng lực dự đoán ngang bằng với việc đặt điều kiện trên toàn bộ lịch sử, ta nói rằng chuỗi thỏa mãn *điều kiện Markov*: tương lai độc lập có điều kiện với quá khứ xa khi biết quá khứ gần. Khi $m = 1$, quá trình là một mô hình Markov *bậc nhất*; tổng quát hơn, đó là mô hình Markov bậc $m^{\textrm{th}}$. Dưới điều kiện bậc nhất, mỗi thừa số trong :eqref:`eq_chain_rule` chỉ phụ thuộc vào phần tử đứng ngay trước nó, và xác suất đồng thời rút gọn thành tích trên các cặp liền kề:

<!--en:0faf688e-->
Các chuỗi trong thế giới thực hiếm khi tuân theo điều kiện Markov một cách tuyệt đối. Trong văn bản tự nhiên, việc mở rộng ngữ cảnh tiếp tục mang lại thông tin hữu ích, dù lợi ích tăng thêm giảm dần theo mỗi token bổ sung. Dẫu vậy, giả định điều kiện Markov bậc $m^{\textrm{th}}$ thường là một nhu cầu thực tế, bởi nó giúp mô hình khả thi về mặt tính toán và ước lượng từ dữ liệu hữu hạn; ngay cả các mô hình ngôn ngữ lớn hiện đại cũng vận hành trên một cửa sổ ngữ cảnh hữu hạn thay vì lịch sử vô hạn. Đối với chuỗi rời rạc, mô hình Markov đơn giản nhất ước lượng trực tiếp $P(x_t \mid x_{t-1})$ bằng cách đếm tần suất mỗi phần tử kế tiếp theo sau từng ngữ cảnh – đúng theo nguyên lý đằng sau các mô hình ngôn ngữ $n$-gram mà chúng ta sẽ xây dựng trong :numref:`sec_language-model`.

<!--en:93449f23-->
### Tính dừng

<!--en:26549769-->
Việc khớp một bộ dự đoán duy nhất trên mọi bước thời gian dựa trên giả định thứ hai: rằng *động lực* sinh ra mỗi phần tử từ các phần tử đứng trước không thay đổi theo thời gian. Các quá trình có động lực bất biến theo thời gian được gọi là *thuần nhất theo thời gian* – hoặc nói lỏng hơn nhưng phổ biến hơn nhiều trong học máy là có *tính dừng*. Bản thân các giá trị quan sát vẫn có thể biến động mạnh; thứ giữ nguyên không đổi là phân phối có điều kiện $P(x_t \mid x_{t-m}, \ldots, x_{t-1})$. Điều cốt yếu là một quy tắc chuyển trạng thái cố định không buộc các phần tử phải có cùng phân phối: phần cuối của một tài liệu vẫn hành xử khác với phần đầu vì cùng một quy tắc được tính trên một ngữ cảnh khác. Tính dừng chính là cơ sở cho phép gộp các mẫu từ những phần khác nhau của một chuỗi duy nhất, hoặc từ nhiều chuỗi khác nhau, bằng cách trượt một cửa sổ dọc theo chuỗi để tập hợp thành một tập huấn luyện chung.

<!--en:53e956e5-->
## Dự báo sóng sin có nhiễu

<!--en:b18f8a64-->
Để thấy các khái niệm này vận hành trong một bối cảnh mà ta biết chính xác giá trị thực, hãy khớp một mô hình tự hồi quy đơn giản trên dữ liệu tổng hợp và so sánh dự báo trước một bước với cuộn nhiều bước.

<!--en:b283db49-->
### Dữ liệu và mô hình

<!--en:0bd5863f-->
Chúng ta sinh một chuỗi gồm $T = 1000$ bước thời gian từ một sóng sin có nhiễu, $x_t = \sin(0.01\, t) + \epsilon_t$, trong đó nhiễu cộng $\epsilon_t \sim \mathcal{N}(0, 0.2^2)$ được lấy mẫu độc lập tại mỗi bước. Ở tần số này, một chu kỳ đầy đủ trải dài $2\pi / 0.01 \approx 628$ bước.

<!--en:78791433-->
Khởi tạo `Data` và vẽ đồ thị `data.x` theo `data.time` cho thấy khoảng một chu kỳ rưỡi của dao động có nhiễu này.

<!--en:48f794ca-->
Để biến chuỗi này thành các mẫu huấn luyện có giám sát, chúng ta áp dụng chiến lược cửa sổ cố định với độ dài cửa sổ $m$: mỗi mẫu ghép cặp vector đặc trưng $(x_{t-m}, \ldots, x_{t-1})$ với nhãn mục tiêu $y = x_t$. Cách này tạo ra tổng cộng $T - m$ mẫu, vì $m$ phần tử đầu tiên không có đủ lịch sử nên bị lược bỏ (đệm số không là một lựa chọn thay thế phổ biến). Phương thức `lag_features` xây dựng toàn bộ ma trận đặc trưng cùng lúc, với mỗi cột ứng với một độ trễ, và bộ nạp dữ liệu dùng 600 mẫu đầu tiên – chưa đầy một chu kỳ của sóng sin – để huấn luyện. :numref:`fig_lag-matrix` minh họa bảng thu được với thiết lập $m = 4$ và $T = 1000$.

<!--en:536cd0d5-->
![Các đặc trưng trễ và nhãn cho $m = 4$ và $T = 1000$. Hàng $i$ ghép bốn giá trị $(x_i, \ldots, x_{i+3})$ với nhãn $x_{i+4}$, do đó 996 hàng kết thúc tại $x_{1000}$. 600 hàng đầu tiên được dùng để huấn luyện và 396 hàng còn lại dùng để kiểm định.](../img/mdl-rnn-lag-matrix.svg)

<!--en:9540c9ec-->
Đối với bộ dự đoán, chúng ta dùng hồi quy tuyến tính thông thường trên $m = 4$ đặc trưng trễ – gần như là mô hình tự hồi quy đơn giản nhất có thể hình dung.

<!--en:34723083-->
### Dự đoán trước một bước

<!--en:6ce4ef32-->
Chúng ta bắt đầu với trường hợp dễ: dự đoán $\hat{x}_t$ từ $m$ giá trị đứng trước *đã quan sát được* tại mọi bước thời gian $t > m$.

<!--en:2049d6a6-->
Ta vẽ chồng các dự đoán trước một bước `onestep_preds` lên nhãn thực `labels` trên toàn bộ $T - m = 996$ bước thời gian.

<!--en:69295ffa-->
Các dự đoán trước một bước bám sát sóng gốc ngay cả sau bước 600, nơi mô hình được đánh giá trên dữ liệu nằm ngoài tập huấn luyện.

<!--en:679aecbc-->
### Cuộn nhiều bước

<!--en:4e234952-->
Dự báo nhiều bước trong tương lai khó hơn đáng kể. Giả sử các quan sát dừng lại ở bước thời gian $t$ và ta muốn dự báo $\hat{x}_{t+5}$. Ta không thể tính trực tiếp bộ dự đoán một bước, vì $x_{t+1}, \ldots, x_{t+4}$ chưa được quan sát. Thay vào đó, ta đưa chính các dự đoán của mô hình quay trở lại làm đầu vào như thể chúng là quan sát thực, tiến lên từng bước thời gian một:

<!--en:f16e4a8a-->
Từ bước thứ năm trở đi, mô hình hoàn toàn dựa vào các dự đoán trước đó của chính nó. Ta gọi $\hat{x}_{t+k}$ là *dự đoán trước $k$ bước*, và quá trình nối chuỗi các dự đoán một bước tiến về phía trước là *cuộn* (rollout). Đoạn mã dưới đây cuộn mô hình tuyến tính tiến lên từ $t = 604$ – giá trị cuối cùng thuộc tập huấn luyện – cho đến hết chuỗi.

<!--en:4b2d52cc-->
Trong JAX, vòng lặp qua các bước thời gian được viết bằng `jax.lax.scan`: hàm này mang cửa sổ từ bước này sang bước kế tiếp và xếp chồng các dự đoán.

<!--en:bcdfab8c-->
Quá trình cuộn thất bại hoàn toàn trong việc bám theo dao động: xuất phát gần mức của cửa sổ quan sát cuối cùng, nó trôi dần về một hằng số trong khi sóng thực tiếp tục dâng lên và hạ xuống. Làm sao một mô hình có sai số một bước thấp đến vậy lại sụp đổ triệt để như thế? Kiểm tra các trọng số học được sẽ giải thích ngay lý do.

<!--en:2f3d04a5-->
Cả bốn trọng số đều nằm sát mức $1/4$, nghĩa là mô hình đơn thuần học cách dự đoán quan sát kế tiếp bằng trung bình cộng của bốn quan sát trước đó. Đối với dự đoán một bước, đây là chiến lược hợp lý: sóng sin dịch chuyển tối đa $0.01$ mỗi bước, trong khi nhiễu cộng có độ lệch chuẩn $0.2$. Lấy trung bình bốn phép đo nhiễu giúp giảm phương sai nhiễu đi bốn lần (từ $0.04$ xuống $0.01$), còn việc trễ hơn đường cong biến thiên chậm một hoặc hai bước chỉ gây ra độ chệch không đáng kể. Thế nhưng khi được nạp chính đầu ra của mình, một trung bình trượt chỉ có thể duy trì mức hiện tại của nó – và vì tổng các trọng số nhỏ hơn một đôi chút, mức đó suy giảm chậm về điểm bất động của quá trình cuộn là $b / (1 - \sum_i w_i)$, trong đó $b$ là hệ số điều chỉnh (tỷ số của hai số nhỏ, nên đường tiệm cận chính xác thay đổi qua từng lần chạy). Mô hình chưa bao giờ học được độ cong của sóng sin vì hàm mục tiêu một bước hầu như không tưởng thưởng cho điều đó, và trên tầm dự báo dài, thiếu sót ấy chi phối hoàn toàn sai số. Điều quan trọng là bản thân tính tuyến tính không phải thủ phạm. Khi không có nhiễu, sóng sin thỏa mãn hệ thức truy hồi bậc hai chính xác $x_t = 2\cos(0.01)\, x_{t-1} - x_{t-2}$, nên chỉ cần hai độ trễ với trọng số gần $2$ và $-1$ là đủ tái tạo dao động vô thời hạn. Tuy nhiên, khi có nhiễu, các trọng số đó sẽ khuếch đại phương sai nhiễu lên gấp năm lần, nên việc cực tiểu hóa sai số bình phương một bước đẩy nghiệm khớp về phía lấy trung bình (bài tập :exref:`ex_sequence-window-length`).

<!--en:085ddbf8-->
### Mức tăng sai số theo tầm dự báo

<!--en:405b0864-->
Để đo tốc độ suy giảm chất lượng dự báo khi tầm dự báo $k$ tăng lên, chúng ta tính đồng thời các dự đoán trước $k$ bước xuất phát từ mọi vị trí hợp lệ trong chuỗi. Hàm phụ trợ `k_step_pred` duy trì một danh sách các cột, mỗi mục ứng với một chỉ số bắt đầu: nó khởi đầu bằng $m$ độ trễ quan sát được rồi nối thêm từng vòng dự đoán được tính từ $m$ cột gần nhất, trả về một danh sách mà phần tử $(j-1)^{\textrm{th}}$ của nó chứa các dự báo trước $j$ bước.

<!--en:abe2f551-->
Sử dụng `k_step_pred`, chúng ta cuộn mô hình đã huấn luyện tiến lên tối đa $k = 64$ bước phía trước từ mọi cửa sổ bắt đầu hợp lệ trong `data.x`.

<!--en:f731a3f8-->
Bây giờ ta vẽ các đường cong dự báo thu được tại các tầm dự báo $k \in \{1, 4, 16, 64\}$ từ `preds` để quan sát cách sai số tích lũy theo độ dài tầm dự báo.

<!--en:a76ee624-->
Các dự báo 1 bước và 4 bước bám sát chuỗi, trong khi dự báo 16 bước trễ pha thấy rõ còn dự báo 64 bước trông như một bản sao của sóng bị dịch đi khoảng 64 bước và suy giảm biên độ rõ rệt (với mức độ co rút phụ thuộc vào việc tổng trọng số thấp hơn một bao nhiêu). Ta có thể định lượng sự suy giảm này qua sai số bình phương trung bình so với các giá trị quan sát, lấy phương sai của chuỗi – tức sai số của dự báo hằng số tầm thường luôn dự đoán giá trị trung bình – làm mốc cơ sở.

<!--en:53c3df48-->
Ở dự báo trước một bước, sai số bình phương trung bình nằm gần $0.05$: gồm phương sai nhiễu bất khả quy $0.2^2 = 0.04$ cộng với phương sai nhiễu $0.01$ còn sót lại trong trung bình của bốn quan sát. Mức tăng tiếp theo theo $k$ hầu như được giải thích trọn vẹn bởi độ trễ pha. Vì dự báo $k$ bước tái tạo xấp xỉ mức của chuỗi ở $k$ bước trước đó, sai số tăng thêm của nó đúng bằng mức dịch chuyển của sóng sin qua $k$ bước. Lấy trung bình trên pha $a$ của sóng, bình phương độ biến thiên đó là

<!--en:7fbc9091-->
cho giá trị $0.001$ với $k = 4$, $0.013$ với $k = 16$ và $0.20$ với $k = 64$. Cộng thêm mức sàn cơ sở $0.05$ cho ra các sai số dự đoán khoảng $0.05$, $0.05$, $0.065$ và $0.25$ – khớp sát với kết quả đo đạc của chúng ta. Tới tầm dự báo trước 64 bước, sai số đã gấp bốn đến sáu lần sai số một bước và xấp xỉ một nửa phương sai của toàn bộ chuỗi.

<!--en:77e3794b-->
Hãy lưu ý một điểm tinh tế quan trọng: không có phần nào của sai số này phát sinh từ sự tích lũy mất kiểm soát. Vì mô hình lấy trung bình làm tắt dần bất cứ thứ gì được đưa ngược vào nó, quá trình cuộn suy giảm mượt mà về một hằng số thay vì phân kỳ; dự báo $k$ bước lệch mục tiêu là vì sóng thực đã tiến đi tiếp, chứ không phải vì các sai số nhỏ nhân lên theo hàm mũ. Rộng hơn, một mô hình chỉ được huấn luyện trên mục tiêu một bước sẽ chỉ học những gì có ích cho một bước phía trước. Khi cuộn qua nhiều bước, hiệu năng phụ thuộc vào việc nắm bắt đúng động lực thực sự bên dưới, và mất mát một bước thấp không hề đảm bảo rằng các động lực đó đã được học.

<!--en:519dd121-->
Cuộn nhiều bước còn đối mặt với một kiểu hỏng hóc thứ hai nổi tiếng hơn mà mô hình tuyến tính tắt dần này không bộc lộ: vì mọi sai số dự đoán đều trở thành một phần đầu vào cho tất cả các bước kế tiếp, một mô hình khuếch đại thay vì làm tắt nhiễu loạn có thể trôi ngày càng xa khỏi phân phối dữ liệu. Trong mô hình hóa ngôn ngữ, vài token được lấy mẫu kém may mắn có thể lái bộ sinh sang lối diễn đạt thiếu tự nhiên chưa từng thấy lúc huấn luyện, khiến nó lạc đề hoặc rơi vào vòng lặp; các bộ mô phỏng vật lý học được cũng mất ổn định trên quỹ đạo dài vì lý do tương tự. Hai nhóm chiến lược chính giúp giảm thiểu sự lệch pha này. Trong lúc huấn luyện, mô hình có thể được tiếp xúc với chính các dự đoán của nó bên cạnh lịch sử nhãn thực để các tiền tố chưa hoàn hảo không còn nằm ngoài phân phối. Ở thời điểm suy luận, quy tắc giải mã chuyển mỗi phân phối dự đoán thành đầu ra cụ thể có thể được thiết kế để triệt tiêu các lựa chọn xác suất thấp làm chệch hướng quá trình cuộn – chủ đề mà chúng ta sẽ quay lại cho văn bản trong :numref:`sec_decoding`. Tuy nhiên, trước hết ta cần biến đổi văn bản thô thành dạng biểu diễn mà các mô hình chuỗi có thể xử lý.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:042a4f01-->
Các mô hình tự hồi quy đưa bài toán mô hình hóa chuỗi về dự đoán có giám sát bằng cách ước lượng mỗi phần tử từ các phần tử đứng trước nó, sử dụng hoặc một cửa sổ cố định gồm $m$ quan sát gần nhất (nguyên lý đằng sau mô hình $n$-gram) hoặc một trạng thái tiềm ẩn có kích thước hữu hạn tóm tắt toàn bộ quá khứ (nguyên lý đằng sau mạng hồi tiếp). Theo quy tắc dây chuyền của xác suất, việc nhân các phân phối có điều kiện một bước tạo ra một mô hình xác suất hoàn chỉnh của chuỗi, có khả năng vừa chấm điểm vừa sinh chuỗi mới. Việc khớp một mô hình duy nhất trên mọi bước thời gian dựa vào tính dừng – giả định rằng quy tắc có điều kiện sinh ra mỗi phần tử từ lịch sử của nó không đổi theo thời gian. Cuối cùng, độ chính xác một bước cao không đảm bảo dự báo nhiều bước tốt, bởi huấn luyện một bước chỉ tưởng thưởng các đặc trưng tầm ngắn: trên sóng sin có nhiễu của chúng ta, mô hình tuyến tính lấy trung bình tiến sát sàn nhiễu một bước nhưng lại chịu sai số lớn gấp bốn đến sáu lần khi dự báo trước 64 bước, ngay cả trước khi tính đến hiện tượng trôi dạt tích lũy ở những mô hình khuếch đại sai số trong quá trình cuộn.

<!--en:2294243a-->
## Bài tập

<!--en:e17a120d-->
1. [code] **Độ dài cửa sổ.** Lớp `Data` cung cấp `m=4` đặc trưng trễ và `d2l.LinearRegression` khớp chúng.
    1. Hãy tăng `m` và huấn luyện lại. Cần bao nhiêu quan sát quá khứ trước khi sai số kiểm định ngừng cải thiện?
    1. Hãy bỏ số hạng nhiễu trong `Data` và khớp `m=2`. Hãy so sánh hai trọng số học được với $2\cos(0.01)$ và $-1$, rồi cuộn mô hình. Sau đó khôi phục nhiễu ở các mức độ lệch chuẩn từ $0.001$ đến $0.2$. Ở mức nhiễu nào thì các trọng số từ bỏ độ cong và chuyển sang lấy trung bình?
   :exlabel:`ex_sequence-window-length`

<!--en:c233aa95-->
1. [code] **Mô hình tự hồi quy phi tuyến.** Hãy thay `d2l.LinearRegression` bằng một MLP nhỏ trên cùng bốn đặc trưng trễ và huấn luyện lại, có thể với nhiều epoch hơn. Các dự đoán một bước và nhiều bước thay đổi như thế nào?

<!--en:738ab061-->
1. [code] **Mức tăng sai số theo tầm dự báo.** Với mỗi $k$, phần tử cuối cùng của danh sách mà `k_step_pred(model, data.x, data.m, k)` trả về lưu các dự đoán trước $k$ bước của `data.x[data.m+k-1:]`.
    1. Với $k \in \{1, 2, 4, \ldots, 256\}$, hãy vẽ đồ thị sai số bình phương trung bình $k$ bước theo $k$ trên trục logarit. Đường cong uốn lên ở đâu, và chỗ uốn đó liên hệ thế nào với sự suy giảm biên độ của các dự báo 16 bước và 64 bước?
    1. Hãy tìm giá trị $k$ nhỏ nhất mà tại đó sai số bình phương trung bình $k$ bước vượt quá phương sai của chuỗi. Dự báo vượt quá tầm này có mang lại lợi ích gì hơn so với dự báo hằng số không?

<!--en:67a27f26-->
1. [code] **Các độ trễ giãn cách và lấy trung bình.** ● Hãy giữ bốn đặc trưng cho `d2l.LinearRegression` nhưng cho phép chúng vươn xa hơn về quá khứ: một lần dưới dạng các độ trễ $x_{t-1}, x_{t-2}, x_{t-4}, x_{t-8}$, và một lần dưới dạng bốn trung bình khối $\frac{1}{4}\sum_{i=0}^{3} x_{t-4j+i}$ với $j = 1, \ldots, 4$. Hãy so sánh sai số kiểm định của chúng với trường hợp $m = 4$ và $m = 16$. Cách xây dựng nào hữu ích, và vì sao?

<!--en:49cb9c6e-->
1. [code] **Chuyển đổi chế độ.** ● Hãy thay sóng sin đơn trong `Data` bằng một chuỗi luân phiên giữa $\sin(0.01\,t)$ và $\sin(0.05\,t)$ sau mỗi 200 bước thời gian, đồng thời giữ nguyên nhiễu cộng. Khi đó cả hai chế độ đều xuất hiện trong các mẫu huấn luyện lẫn các mẫu kiểm định. Chuỗi chuyển đổi này vi phạm giả định tính dừng của :numref:`subsec_stationarity`. Liệu một mô hình tuyến tính duy nhất với $m = 4$ có vẫn khớp được cả hai chế độ hay không, và vì sao? Hãy báo cáo riêng sai số huấn luyện và kiểm định cho từng chế độ, đồng thời xác định các vị trí dọc theo chuỗi mà mô hình khớp kém nhất.

<!--en:c2442f26-->
[Thảo luận](https://d2l.discourse.group/t/113)

<!--en:5e820f28-->
[Thảo luận](https://d2l.discourse.group/t/114)

<!--en:215d9bd1-->
[Thảo luận](https://d2l.discourse.group/t/1048)

<!--en:5fe44a9a-->
[Thảo luận](https://d2l.discourse.group/t/18010)

<!--en:3b45919c-->
Làm việc với dữ liệu chuỗi<br>**tự hồi quy · cửa sổ cố định so với trạng thái tiềm ẩn · quy tắc dây chuyền · mô hình Markov · tính dừng · sai số cuộn nhiều bước**

<!--en:e638d5a8-->
::: {.slide title="Vì sao dữ liệu chuỗi phá vỡ giả định i.i.d."}

<!--en:687ed302-->
[Động lực và mô hình tư duy cốt lõi]{.kicker}

<!--en:98feba81-->
- **Độ dài biến thiên và trật tự thời gian nghiêm ngặt:** Một văn bản, dạng sóng tiếng nói hay dòng dấu hiệu sinh tồn có độ dài $T$ thay đổi tùy mẫu, và việc hoán vị thứ tự (*"Thank you for your"* $\to$ *"your thank for you"*) phá hủy hoàn toàn ý nghĩa.

<!--en:bdd78ab7-->
- **Phụ thuộc thống kê nội tại:** Dù các quỹ đạo riêng rẽ có thể được rút độc lập, các phần tử liên tiếp $x_t$ *bên trong* một chuỗi lại phụ thuộc chặt vào tiền tố $x_{<t} = (x_1, \ldots, x_{t-1})$.

<!--en:d1c851ad-->
- **Khoảng cách dự báo nhiều bước:** Trên $x_t = \sin(0.01t) + \epsilon_t$, mô hình tuyến tính đọc 4 giá trị quá khứ đạt MSE 1 bước gần tối ưu ($\approx 0.05$) nhưng sụp đổ khi cuộn tự do 64 bước về trước (MSE $\approx 0.25$).

<!--en:c7598575-->
::: {.slide title="Phân loại các bài toán học trên chuỗi"}

<!--en:b245e065-->
[Phát biểu bài toán]{.kicker}

<!--en:830718db-->
- **Ánh xạ chuỗi có giám sát:** Tác vụ có thể ánh xạ chuỗi độ dài biến thiên sang một hạng mục duy nhất (**chuỗi sang nhãn**), bung một đầu vào cố định thành chuỗi (**cố định sang chuỗi**), hoặc biến đổi chuỗi đầu vào $\mathbf{x}_{1:T}$ sang chuỗi mục tiêu không gióng hàng $\mathbf{y}_{1:T'}$ (**chuỗi sang chuỗi**).

<!--en:332639bb-->
- **Ước lượng mật độ không giám sát:** Mô hình hóa xác suất đồng thời $P(x_1, \ldots, x_T)$ **không cần nhãn ngoài** vì mỗi phần tử $x_t$ tự đóng vai trò mục tiêu giám sát cho tiền tố $x_{<t}$ của chính nó.

<!--en:788e499d-->
- **Giá trị sử dụng kép:** Một phân phối đồng thời trên chuỗi hỗ trợ đồng thời cả xếp hạng độ hợp lý ứng viên (như chấm điểm lại trong nhận dạng tiếng nói) lẫn sinh mẫu tổ tiên.

<!--en:710ee506-->
::: {.slide title="Dự báo tự hồi quy và tiền tố ngày một dài"}

<!--en:2a007293-->
[Mô hình tự hồi quy]{.kicker}

<!--en:950f935f-->
- **Vì sao gọi là "tự hồi quy":** Cả các đặc trưng làm điều kiện $x_{<t}$ lẫn mục tiêu hồi quy $x_t$ đều xuất phát từ *chính cùng* một chuỗi nền tảng.

<!--en:6de9991f-->
- **Rào cản số chiều biến thiên:** Tại $t = 2$, $x_{<2}$ có 1 đặc trưng; tại $t = 500$, $x_{<500}$ có 499 đặc trưng. Các bộ dự đoán đầu vào cố định lại đòi hỏi số chiều đặc trưng không đổi.

<!--en:aabfae73-->
- **Hai chiến lược nén lịch sử:** Hoặc **cắt ngắn** $x_{<t}$ về một cửa sổ cố định gồm $m$ bước gần nhất, hoặc cập nhật một **trạng thái tiềm ẩn đệ quy** $\mathbf{h}_{t-1}$.

<!--en:db51337e-->
::: {.slide title="Cửa sổ cố định so với trạng thái tự hồi quy tiềm ẩn"}

<!--en:8b8c5735-->
[Hai chiến lược nén lịch sử]{.kicker}

<!--en:4857d85a-->
Cả hai chiến lược đều đưa bài toán dự báo chuỗi về dự đoán với đầu vào cố định, khác nhau ở cách giới hạn bộ nhớ:

<!--en:3da4c77d-->
- **Chiến lược 1 – Cửa sổ cố định $m$ bước:** Chỉ lấy điều kiện trên $m$ quan sát gần nhất $(x_{t-m}, \ldots, x_{t-1})$ và loại bỏ $x_{\le t-m-1}$:
  $$\hat{x}_t = f(x_{t-m}, \ldots, x_{t-1})$$
  Đơn giản và song song hóa được trên mọi $t$, nhưng áp đặt **chân trời nhớ cứng** chỉ dài $m$ bước (nền tảng của các mô hình $n$-gram).

<!--en:d0dbbf59-->
- **Chiến lược 2 – Tóm lược tự hồi quy tiềm ẩn:** Duy trì một vector số chiều cố định $\mathbf{h}_t \in \mathbb{R}^h$ được cập nhật đệ quy ở mỗi bước:
  $$\mathbf{h}_t = g(\mathbf{h}_{t-1}, x_t)$$
  Dự đoán đọc ra $\hat{x}_{t+1} = f(\mathbf{h}_t)$, tóm lược lịch sử dài tùy ý trong không gian $O(1)$ (nền tảng của RNN và mô hình không gian trạng thái).

<!--en:bf490b9c-->
::: {.slide title="Quy tắc dây chuyền phân tích xác suất đồng thời của chuỗi"}

<!--en:bbdb2912-->
[Nền tảng xác suất]{.kicker}

<!--en:fe68b496-->
- **Tương đương chính xác:** Mô hình hóa các xác suất có điều kiện một bước $P(x_t \mid x_{<t})$ quy định trọn vẹn xác suất đồng thời trên toàn chuỗi.

<!--en:3e497fd3-->
- **Chấm điểm trên miền log:** Nhân hàng trăm xác suất trong $(0, 1)$ sẽ gây tràn dưới `float32` về $0.0$; thay vào đó ta cộng các log-xác suất $\sum_{t=1}^T \log P(x_t \mid x_{<t})$.

<!--en:b64a6cf9-->
- **Thứ tự nhân quả từ trái sang phải:** Phân tích thuận theo chiều thời gian phù hợp với quan hệ nhân quả vật lý và cho phép lấy mẫu tổ tiên từng bước.

<!--en:a3ae875f-->
::: {.slide title="Điều kiện Markov: chân trời bộ nhớ hữu hạn"}

<!--en:1964c03e-->
[Các giả định thống kê]{.kicker}

<!--en:e4ff6f51-->
- **Điều kiện Markov bậc $m^\textrm{th}$:** Tương lai $x_t$ độc lập có điều kiện với quá khứ xa $x_{\le t-m-1}$ khi đã biết $m$ quan sát gần nhất.

<!--en:9d2ab183-->
- **Trường hợp bậc nhất ($m = 1$):** Mỗi phần tử chỉ phụ thuộc vào phần tử đứng ngay trước nó, $P(x_{1:T}) = P(x_1)\prod_{t=2}^T P(x_t \mid x_{t-1})$.

<!--en:feea4588-->
- **Xấp xỉ so với tính khả trị:** Ngôn ngữ tự nhiên không bao giờ thực sự thỏa tính Markov, nhưng cửa sổ hữu hạn giúp các bảng đếm và mô hình ngữ cảnh hữu hạn trở nên khả trị.

<!--en:ab249fe0-->
::: {.slide title="Tính dừng: động lực chuyển trạng thái thuần nhất theo thời gian"}

<!--en:1964c03e-2-->
[Các giả định thống kê]{.kicker}

<!--en:051b6129-->
- **Quy luật có điều kiện bất biến theo thời gian:** Việc khớp *một* bộ dự đoán chia sẻ duy nhất $f$ qua mọi bước $t \in \{m+1, \ldots, T\}$ giả định phân phối chuyển tiếp $P(x_t \mid x_{t-m:t-1})$ không trôi dạt theo $t$.

<!--en:66ff44fe-->
- **Động lực dừng so với giá trị tiến triển:** Một quy tắc chuyển tiếp cố định *không* ép phân phối biên $P(x_t)$ phải đứng yên – đoạn kết của cuốn tiểu thuyết khác hẳn dòng mở đầu vì cùng một quy tắc được tính trên ngữ cảnh khác nhau.

<!--en:9b988ba7-->
- **Gộp các cửa sổ trượt:** Tính dừng là cơ sở cho phép trích xuất $T - m$ cặp huấn luyện từ một quỹ đạo duy nhất dài $T$.

<!--en:f6b56d59-->
::: {.slide title="Chuẩn đánh giá tổng hợp: sóng sin có nhiễu"}

<!--en:49abe507-->
[Thí nghiệm có kiểm soát với giá trị thực đã biết]{.kicker}

<!--en:fea9fcac-->
Để kiểm nghiệm tự hồi quy cửa sổ cố định khi động lực thực đã biết dưới dạng giải tích, ta sinh $T = 1000$ bước của sóng sin có nhiễu với chu kỳ $2\pi / 0.01 \approx 628$ bước:

<!--en:4a2054ca-->
- **Quá trình sinh dữ liệu:**
  $$x_t = \sin(0.01\,t) + \epsilon_t, \qquad \epsilon_t \stackrel{\textrm{i.i.d.}}{\sim} \mathcal{N}(0, 0.2^2)$$

<!--en:a840cb28-->
- **Tỷ lệ tín hiệu trên nhiễu:** Sóng không nhiễu thay đổi tối đa $0.01$ mỗi bước ($|\cos(0.01t)| \cdot 0.01 \le 0.01$), trong khi nhiễu trắng cộng có độ lệch chuẩn $\sigma = 0.2$ (lớn gấp $20\times$ gia số tín hiệu của một bước) và phương sai bất khả quy $\sigma^2 = 0.04$.

<!--en:7594587e-->
- **Chia tập huấn luyện/kiểm định:** `num_train = 600` cửa sổ đầu tiên (~1 chu kỳ đầy đủ) tạo thành tập huấn luyện; các cửa sổ còn lại kiểm tra khả năng dự báo ngoài mẫu.

<!--en:052fda9f-->
::: {.slide title="Biến chuỗi thời gian thành các cửa sổ trễ trượt"}

<!--en:f04c6d25-->
[Xây dựng đặc trưng có giám sát]{.kicker}

<!--en:da2c398e-->
- **Xếp chồng độ trễ vector hóa:** Cắt bốn lát dịch chuyển của `self.x` tạo ra ma trận đặc trưng cỡ $(T - m) \times m = 996 \times 4$ ghép cặp với cột mục tiêu $\mathbf{y} \in \mathbb{R}^{996 \times 1}$.

<!--en:3aad966d-->
- **Phân chia theo trình tự thời gian:** Các hàng $1\text{--}600$ ($t = 5\text{--}604$) huấn luyện mô hình; các hàng $601\text{--}996$ ($t = 605\text{--}1000$) đánh giá dự báo ngoài mẫu.

<!--en:b9f0c7f3-->
::: {.slide title="Huấn luyện mô hình tự hồi quy tuyến tính trên bốn độ trễ"}

<!--en:2a3892d1-->
[Thiết lập mô hình và đánh giá một bước]{.kicker}

<!--en:523c29c2-->
Ta khớp mô hình hồi quy tuyến tính thông thường $\hat{x}_t = w_1 x_{t-4} + w_2 x_{t-3} + w_3 x_{t-2} + w_4 x_{t-1} + b$ bằng cách cực tiểu hóa sai số bình phương trung bình 1 bước qua 5 epoch SGD theo minibatch ($\eta = 0.01$, kích thước batch là $16$):

<!--en:3a05e635-->
**Quy trình đánh giá một bước:** Trong `onestep_preds = model(features)`, mọi dự đoán $\hat{x}_t$, kể cả trong vùng kiểm định $t > 604$, đều được đặt điều kiện trên bốn giá trị **quan sát thực** $(x_{t-4}, x_{t-3}, x_{t-2}, x_{t-1})$ từ tập dữ liệu.

<!--en:91b01761-->
::: {.slide title="Dự báo trước một bước bám sát giá trị thực"}

<!--en:2677fb3c-->
[Kết quả dự báo trước một bước]{.kicker}

<!--en:39032e4e-->
Được đặt điều kiện trên bốn phép đo thực đứng trước tại mỗi bước, mô hình tuyến tính bám sát sóng sin gốc trên cả tập huấn luyện lẫn tập kiểm định:

<!--en:a8a43f4c-->
- **Khử nhiễu 1 bước gần tối ưu:** Dọc toàn bộ quỹ đạo $t \in [5, 1000]$, các dự đoán 1 bước (đường nét đứt màu hồng sẫm) làm mượt các dao động nhiễu Gauss $\sigma = 0.2$ và bám đúng pha sóng thực.

<!--en:f92da609-->
- **Khái quát hóa vượt quá $t = 604$:** Vì động lực chuyển trạng thái của sóng sin có tính dừng, quy tắc tuyến tính khớp trên 600 bước đầu tiên chuyển giao trơn tru sang các bước $605\text{--}1000$ bất cứ khi nào được cung cấp cửa sổ trễ thực.

<!--en:77ea5e75-->
::: {.slide title="Cuộn nhiều bước: đưa dự đoán quay lại làm đầu vào"}

<!--en:07de0500-->
[Cơ chế cuộn tự hồi quy]{.kicker}

<!--en:220bbe27-->
Khi các quan sát thực dừng ở $t = 604$, việc dự báo $\hat{x}_{605}, \ldots, \hat{x}_{1000}$ đòi hỏi quá trình **cuộn** tự hồi quy thay thế từng giá trị dự đoán $\hat{x}_{t+k}$ vào cửa sổ đầu vào cho mọi bước tiếp theo:

<!--en:af5894b8-->
- **Tầm dự báo tự đặt điều kiện:** Tới bước $t + m + 1$ ($k = 5$ với $m = 4$), không còn quan sát thực nào trong cửa sổ; mô hình chạy hoàn toàn dựa trên đầu ra của chính nó.

<!--en:2bcd2a8d-->
::: {.slide title="Sụp đổ nghiêm trọng khi cuộn vượt quá bước 604"}

<!--en:075d484e-->
[Kết quả cuộn nhiều bước]{.kicker}

<!--en:9fbe045a-->
Mặc dù có sai số kiểm định 1 bước thấp, việc cuộn chính mô hình tuyến tính đó tiến lên từ $t = 604$ mà không có quan sát mới hoàn toàn thất bại trong việc tái tạo sóng sin:

<!--en:0651c91c-->
- **Không còn dao động:** Xuất phát từ mức của cửa sổ quan sát cuối cùng $(x_{601}, x_{602}, x_{603}, x_{604})$, đường cong cuộn (màu hồng sẫm) không bao giờ uốn lên hay xuống theo sóng.

<!--en:cef9d610-->
- **Suy giảm hàm mũ chậm về điểm bất động:** Thay vì dao động với chu kỳ $628$, quỹ đạo lập tức phẳng ra và trôi đơn điệu về một đường tiệm cận hằng số trong khi chuỗi thực hoàn tất thêm nửa chu kỳ nữa.

<!--en:c02ec21d-->
::: {.slide title="Vì sao MSE một bước lại học trung bình trượt"}

<!--en:af04a726-->
[Chẩn đoán thống kê về nguyên nhân thất bại]{.kicker}

<!--en:dccbba4f-->
- **MSE 1 bước tưởng thưởng cho việc lấy trung bình nhiễu:** Các trọng số $w_i \approx 0.25$ cắt giảm phương sai nhiễu trắng đi bốn lần ($\sigma^2/4 = 0.01$) với độ chệch pha 1 bước không đáng kể ($\sim 10^{-4}$).

<!--en:4781faeb-->
- **Vì sao MSE 1 bước bác bỏ bộ dao động thực:** Hệ thức truy hồi không nhiễu chính xác $x_t = 2\cos(0.01)x_{t-1} - x_{t-2}$ khuếch đại phương sai nhiễu lên gấp $5\times$ ($5\sigma^2 = 0.20$).

<!--en:552b06d7-->
- **Sụp đổ về điểm bất động khi cuộn:** Khi nhận chính đầu ra của mình, bộ trung bình trượt không thể dao động và suy giảm về $x^* = b / (1 - \sum w_i)$.

<!--en:193ff8de-->
::: {.slide title="Cuộn dự báo trước k bước vector hóa trên mọi điểm xuất phát"}

<!--en:2e30c887-->
[Đo lường mức suy giảm qua các tầm dự báo]{.kicker}

<!--en:b7c339bf-->
Để đo chất lượng dự báo như một hàm của tầm nhìn xa $k \in \{1, 4, 16, 64\}$, `k_step_pred` cuộn mô hình tiến lên $k$ bước đồng thời từ mọi chỉ số bắt đầu hợp lệ trong chuỗi:

<!--en:618dd095-->
- **Trễ pha và suy giảm biên độ:** Tại $k = 1$ và $k = 4$, dự báo bám sát sóng; tới $k = 16$ và $k = 64$, dự báo trở thành bản sao suy giảm biên độ rõ rệt của chuỗi và bị trễ khoảng $\approx k$ bước thời gian.

<!--en:5197faa4-->
::: {.slide title="Phân tích giải tích sự gia tăng sai số trễ pha theo tầm dự báo k"}

<!--en:a6dd649e-->
[Phân tích định lượng theo tầm dự báo]{.kicker}

<!--en:735308f8-->
Vì trung bình trượt 4 độ trễ dự đoán xấp xỉ mức của chuỗi ở $k$ bước trước đó ($\hat{x}_{t+k} \approx \sin(0.01\,t)$), MSE $k$ bước của nó bằng mức sàn nhiễu 1 bước cơ sở ($0.05$) cộng với bình phương khoảng cách trung bình mà sóng sin đi được qua $k$ bước:

<!--en:9f022884-->
**Hai kiểu hỏng hóc khác biệt khi cuộn:**

<!--en:039a7e74-->
1. **Lệch mục tiêu tầm ngắn (thấy ở đây):** Mô hình lấy trung bình *làm tắt* các nhiễu loạn ($\sum w_i < 1$), nên sai số không bùng nổ; đúng hơn là huấn luyện 1 bước chưa từng tưởng thưởng cho việc học độ cong cần thiết ở $k = 64$.

<!--en:8d6e4f7c-->
2. **Trôi dạt tích lũy khi cuộn (thiên kiến phơi nhiễm):** Ở các mô hình *khuếch đại* nhiễu loạn (như bộ sinh văn bản tự hồi quy hoặc bộ mô phỏng vật lý), sai số dự đoán ở mỗi bước làm dịch chuyển phân phối đầu vào tại bước $t+1$, khiến sai số tích lũy nhanh chóng trên các lượt cuộn dài.

<!--en:823b1d97-->
::: {.slide title="Kiểm tra khái niệm: tự hồi quy và động lực cuộn"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:e2b5af37-->
Hãy thực hiện ba phép tính sau để kiểm chứng mức độ nắm vững phân rã tự hồi quy và hành vi cuộn:

<!--en:e3b85cfc-->
1. **Quy tắc dây chuyền so với phân rã Markov:** Hãy viết dạng phân rã 4 bước chính xác của $P(x_1, x_2, x_3, x_4)$ theo (a) quy tắc dây chuyền tổng quát và (b) mô hình Markov bậc $2^\textrm{nd}$ ($m = 2$). Thừa số nào thay đổi?

<!--en:5d5545be-->
2. **Giới hạn cuộn chính xác của trung bình trượt:** Giả sử mô hình tuyến tính 4 độ trễ có trọng số chính xác $w_1 = w_2 = w_3 = w_4 = 1/4$ và hệ số điều chỉnh $b = 0$, và 4 giá trị quan sát cuối cùng là $(0.2, 0.4, 0.6, 0.8)$. Dự đoán 1 bước $\hat{x}_{t+1}$ bằng bao nhiêu, và quá trình cuộn vô hạn hội tụ về hằng số chính xác nào?

<!--en:b0efc6ac-->
3. **Đánh đổi giữa nhiễu và độ cong:** Nếu giảm độ lệch chuẩn của nhiễu từ $\sigma = 0.2$ xuống $\sigma = 0$ và khớp $m = 2$ độ trễ, hồi quy tuyến tính sẽ học các trọng số $(w_1, w_2)$ nào trên $(x_{t-2}, x_{t-1})$, và lượt cuộn 400 bước của nó sẽ hành xử ra sao?

<!--en:557b98b6-->
**Đáp án:**

<!--en:fbcd49f1-->
1. **(a)** $P(x_1)\,P(x_2 \mid x_1)\,P(x_3 \mid x_1, x_2)\,P(x_4 \mid x_1, x_2, x_3)$. **(b)** Chỉ thừa số thứ tư thay đổi, bỏ $x_1$ để trở thành $P(x_4 \mid x_2, x_3)$.

<!--en:4a1b7476-->
2. **$\hat{x}_{t+1} = 0.5$** (đảo ngược ngay xu hướng tăng). Vì $x_{t-3} + 2x_{t-2} + 3x_{t-1} + 4\hat{x}_t$ là bất biến bảo toàn dưới quy tắc $\hat{x}_t = \frac{1}{4}\sum_{i=1}^4 x_{t-i}$, quá trình cuộn hội tụ về $(1(0.2) + 2(0.4) + 3(0.6) + 4(0.8)) / 10 = 6.0 / 10 = 0.60$.

<!--en:2c0b1dc6-->
3. **Trọng số bộ dao động chính xác:** Với $\sigma = 0$, $w_1 = -1$ (trên $x_{t-2}$) và $w_2 = 2\cos(0.01) \approx 1.9999$ (trên $x_{t-1}$), đạt sai số 1 bước bằng không và dao động hoàn hảo mãi mãi khi cuộn.

<!--en:292a1eaf-->
::: {.slide title="Tóm tắt: các khái niệm chính trong mô hình hóa chuỗi"}

<!--en:408fcbdb-->
[Các ý chính của mục]{.kicker}

<!--en:aab36ff3-->
| Khái niệm | Dạng toán học | Tính chất chính / độ phức tạp | Cạm bẫy thực tế |

<!--en:42240681-->
| **Phân rã theo quy tắc dây chuyền** | $P(x_{1:T}) = \prod_{t=1}^T P(x_t \mid x_{<t})$ | Chính xác với mọi phân phối đồng thời; chấm điểm qua $\sum_t \log P(x_t \mid x_{<t})$ | Tích trực tiếp $\prod_t P(x_t \mid x_{<t})$ bị tràn dưới `float32` trên chuỗi dài |

<!--en:6d50482b-->
| **Tự hồi quy Markov cửa sổ cố định** | $P(x_t \mid x_{<t}) = P(x_t \mid x_{t-m:t-1})$ | Độ rộng đầu vào cố định $m$; song song hóa được trên mọi $T - m$ cửa sổ | Mù hoàn toàn trước mọi phụ thuộc xa hơn $m$ bước trong quá khứ |

<!--en:7d934a30-->
| **Trạng thái tự hồi quy tiềm ẩn** | $\mathbf{h}_t = g(\mathbf{h}_{t-1}, x_t)$, $\hat{x}_{t+1} = f(\mathbf{h}_t)$ | Chiều trạng thái $h$ cỡ $O(1)$ tóm tắt tiền tố không bị chặn $x_{\le t}$ | Phụ thuộc cập nhật tuần tự theo $t$; nút thắt cổ chai trạng thái gây mất mát thông tin |

<!--en:de4e056b-->
| **Tính dừng (thuần nhất thời gian)** | $P(x_t \mid x_{t-m:t-1})$ độc lập với $t$ | Cho phép gộp các cửa sổ trượt từ mọi $t$ vào chung một tập dữ liệu | Thất bại khi chuyển chế độ nếu động lực chuyển trạng thái trôi dạt theo thời gian |

<!--en:db60c7d2-->
| **Dự đoán 1 bước so với cuộn $k$ bước** | $\hat{x}_{t+k} = f(\hat{x}_{t+k-m}, \ldots, \hat{x}_{t+k-1})$ | Sau $k > m$ bước, bộ dự đoán chạy thuần túy trên đầu vào tự sinh | Mất mát 1 bước thấp tưởng thưởng làm mượt nhiễu cục bộ thay vì động lực tầm xa |
