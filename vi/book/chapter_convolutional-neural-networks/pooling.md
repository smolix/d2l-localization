<!--en:b363e5df-->
# Gộp

<!--en:310052b4-->
Các tầng tích chập trả lời những câu hỏi cục bộ (liệu có một đường biên nằm tại điểm ảnh $(i, j)$ hay không), trong khi một bộ phân loại phải trả lời câu hỏi toàn cục về toàn bộ bức ảnh. Việc bắc cầu từ các bản đồ đặc trưng cục bộ tới một dự đoán toàn cục đòi hỏi cả tầm bao quát không gian rộng (:numref:`subsec_stride_rf`) lẫn tính bền vững trước những dịch chuyển không gian rất nhỏ để một rung lắc máy ảnh cỡ một điểm ảnh không làm thay đổi dự đoán.

<!--en:35e7fd65-->
Một *tầng gộp* (pooling layer) phục vụ đồng thời cả hai mục tiêu mà không thêm bất kỳ tham số học được nào: nó trượt một cửa sổ độc lập trên từng kênh và tóm tắt mỗi mảnh bằng *giá trị cực đại* hoặc *giá trị trung bình* của mảnh đó. Vì giá trị cực đại trên một khối nhỏ giữ nguyên không đổi chừng nào phản ứng đỉnh còn nằm bên trong khối ấy, phép gộp cục bộ mang lại *khả năng chịu đựng* trước các dịch chuyển nhỏ, trong khi *gộp toàn cục* trên toàn bộ bản đồ đặc trưng thu gọn các tọa độ không gian thành một vector duy nhất theo kênh.

<!--en:70a2ce9e-->
## Gộp cực đại và gộp trung bình

<!--en:96f50ea3-->
Giống như tầng tích chập, toán tử gộp trượt một cửa sổ có kích thước cố định (*cửa sổ gộp*) qua đầu vào và tính một đầu ra vô hướng duy nhất tại mỗi vị trí. Tuy nhiên, khác với phép tích chập, tầng gộp không có các trọng số hạt nhân học được: nó áp dụng một phép rút gọn tất định cố định lên các phần tử bên trong cửa sổ. *Gộp cực đại* (maximum pooling, gọi tắt là *max-pooling*) trả về phần tử lớn nhất trong cửa sổ, còn *gộp trung bình* (average pooling) trả về trung bình cộng của chúng.

<!--en:aacb14ad-->
![Gộp cực đại với cửa sổ gộp có kích thước $2\times 2$. Các phần tô bóng là phần tử đầu ra đầu tiên cùng các phần tử tensor đầu vào được dùng để tính đầu ra đó: $\max(0, 1, 3, 4)=4$.](../img/pooling.svg)

<!--en:e1debe05-->
Trong :numref:`fig_pooling`, một cửa sổ cỡ $2\times2$ trượt qua đầu vào cỡ $3\times3$ với sải bước 1, đi từ trái sang phải và từ trên xuống dưới. Vì cửa sổ vừa với hai vị trí dọc theo mỗi trục, đầu ra có kích thước $2\times2$, với các phần tử bằng giá trị cực đại của từng cửa sổ:

<!--en:0b6c9c44-->
Lưu ý rằng năm trong số chín phần tử đầu vào (0, 1, 2, 3 và 6) không bao giờ là giá trị cực đại của bất kỳ cửa sổ nào. Việc làm nhiễu nhẹ các phần tử này hoàn toàn không làm thay đổi đầu ra, bởi gộp cực đại chỉ phụ thuộc vào phần tử chiến thắng trong mỗi cửa sổ. Cùng cách dựng cửa sổ trượt này tổng quát hóa ngay cho mọi cửa sổ gộp cỡ $k_\textrm{h} \times k_\textrm{w}$.

<!--en:a0a332c0-->
Dưới đây chúng ta lập trình lan truyền xuôi cho phép gộp hai chiều trong hàm `pool2d`. Vòng lặp lồng nhau của nó mô phỏng hàm `corr2d` từ :numref:`sec_conv_layer`, thay tích vô hướng có trọng số bằng `max` hoặc `mean`. Ta cũng đưa thêm đối số `stride` để có thể khảo sát việc giảm độ phân giải ngay tiếp theo.

<!--en:1969ade8-->
Thử nghiệm `pool2d` trên tensor cỡ $3\times3$ từ :numref:`fig_pooling` xác nhận rằng phép gộp cực đại cho kết quả 4, 5, 7 và 8.

<!--en:37f39316-->
Chuyển sang gộp trung bình trên cùng đầu vào đó sẽ trả về bốn giá trị trung bình của các cửa sổ: 2, 3, 5 và 6.

<!--en:058c2abb-->
## Khả năng chịu dịch chuyển nhỏ

<!--en:f35d56eb-->
Phép gộp có thể hấp thụ được mức dịch chuyển không gian lớn đến đâu? Hãy kiểm tra bối cảnh đơn giản nhất có thể. Một tầng gộp cỡ $2\times2$ với sải bước 2 phân hoạch đầu vào thành các khối cỡ $2\times2$ không chồng lấp và tóm tắt mỗi khối bằng một giá trị duy nhất. Hãy hình dung một bản đồ đặc trưng cỡ $4\times4$ chứa một phản ứng khác không duy nhất bằng 1 (chẳng hạn bộ phát hiện biên kích hoạt tại một biên cô lập), rồi trượt phản ứng đó từng điểm ảnh một qua hàng 1. Dưới đây chúng ta so sánh đầu ra gộp cực đại và gộp trung bình qua ba vị trí cột liên tiếp.

<!--en:09dd1ba4-->
Việc dịch phản ứng từ cột 0 sang cột 1 giữ cho cả hai đầu ra gộp hoàn toàn không đổi vì cả hai vị trí đều rơi vào cùng một khối cỡ $2\times2$. Dịch thêm một điểm ảnh nữa sang cột 2 sẽ vượt qua ranh giới khối, khiến phản ứng sau gộp nhảy sang ô đầu ra kế bên. Như vậy, một dịch chuyển ngang cỡ một điểm ảnh được hấp thụ bất cứ khi nào phản ứng còn nằm gọn trong khối của nó (chiếm một nửa tổng số cột xuất phát) và làm dịch đầu ra đi một vị trí trong trường hợp ngược lại. Do đó, phép gộp cục bộ giúp biểu diễn có *khả năng chịu đựng* trước một số dịch chuyển nhỏ chứ không bất biến nghiêm ngặt với chúng. :numref:`fig_pooling_shift` minh họa đầu ra gộp cực đại qua cả bốn vị trí cột.

<!--en:2d8be369-->
![Một phản ứng đơn lẻ di chuyển qua bốn cột của bản đồ đặc trưng cỡ $4\times4$ (trên), bản đồ gộp cực đại cỡ $2\times2$ với sải bước 2 của nó (giữa) và cực đại toàn cục của nó (dưới). Các đường kẻ đậm đánh dấu các khối gộp. Phản ứng sau gộp đứng yên chừng nào phản ứng còn nằm trong khối của nó và nhảy vị trí khi vượt sang khối kế tiếp; cực đại toàn cục không bao giờ dịch chuyển.](../img/pooling-shift.svg)

<!--en:40e6884e-->
Cũng hãy lưu ý cách gộp cực đại và gộp trung bình tóm tắt khối theo hai hướng khác nhau. Gộp cực đại bảo toàn nguyên vẹn cường độ kích hoạt (1) ở bất kỳ đâu bên trong khối, về bản chất là đặt câu hỏi liệu đặc trưng có xuất hiện ở đâu đó trong vùng lân cận ấy hay không. Gộp trung bình xuất ra 0.25 vì đặc trưng chỉ chiếm một trong bốn ô, đo mức độ bao phủ không gian của đặc trưng và làm loãng một phản ứng cô lập mạnh bởi các ô lân cận bằng số không.

<!--en:7df4381e-->
Việc lấy mẫu con với sải bước 2 cũng đưa vào một nguy cơ tinh tế trong xử lý tín hiệu mỗi khi đặc trưng băng qua ranh giới lấy mẫu. Trong trường hợp cực đoan, việc lấy cách mẫu một tín hiệu tần số cao luân phiên $1, 0, 1, 0, \ldots$ sẽ tạo ra toàn số một hoặc toàn số không chỉ tùy thuộc vào độ dịch chuyển một điểm ảnh. Sự biến dạng này, xảy ra bất cứ khi nào tín hiệu biến thiên nhanh hơn mức tốc độ lấy mẫu có thể phân giải, được gọi là *chồng phổ* (aliasing), và nó ảnh hưởng tới mọi bộ giảm mẫu có sải bước 2, dù bằng phép gộp hay tích chập. Áp dụng một bộ lọc làm trơn nhỏ trước khi lấy mẫu con sẽ giảm thiểu hiện tượng chồng phổ :cite:`zhang2019making`, một kỹ thuật được khám phá trong phần bài tập bên dưới.

<!--en:42aa14cd-->
Xét về mặt lịch sử, khả năng chịu dịch chuyển chính là động lực hàng đầu đằng sau phép gộp. Mạng Neocognitron của Fukushima :cite:`Fukushima.1980` ghép cặp mỗi tầng tế bào phát hiện đặc trưng với các tế bào kiểu gộp sẽ kích hoạt bất cứ khi nào đặc trưng xuất hiện ở đâu đó trong vùng lân cận cục bộ. Một phiên bản sớm của gộp cực đại đã xuất hiện trong nhận dạng tiếng nói :cite:`Yamaguchi.Sakamoto.Akabane.ea.1990`, và gộp cực đại sau đó được đề xuất trong khoa học thần kinh tính toán như một mô hình tổng hợp bằng chứng phân cấp ở vỏ não thị giác :cite:`Riesenhuber.Poggio.1999`.

<!--en:0c7ed5da-->
## Gộp toàn cục

<!--en:81a09bc1-->
Vậy còn tính bất biến tịnh tiến trọn vẹn mà chúng ta mong muốn trong :numref:`sec_why-conv` khi hỏi liệu Waldo có xuất hiện ở *bất kỳ đâu* trong bức ảnh hay không thì sao? Như vừa thấy, một cửa sổ cố định kích thước nhỏ không thể đảm bảo điều đó. Nhưng mở rộng cửa sổ gộp ra bao phủ *toàn bộ* phạm vi không gian của mỗi bản đồ đặc trưng thì có thể: giá trị cực đại hoặc trung bình trên tất cả các vị trí không gian đều cho cùng một số vô hướng hệt nhau bất kể phản ứng nằm ở đâu (hàng dưới cùng của :numref:`fig_pooling_shift`). Phép toán này được gọi là *gộp toàn cục* (global pooling), và nó thu gọn mỗi kênh thành một con số duy nhất.

<!--en:b33d7dbc-->
Tuy nhiên, bên trong một mạng CNN đầy đủ, tầng gộp toàn cục đặt phía trên các tầng tích chập có đệm số không, vốn chỉ đẳng biến dịch chuyển nghiêm ngặt khi ở xa các viền ảnh (:numref:`sec_why-conv`). Như đã thấy trong :numref:`subsec_padding_values`, một điểm ảnh bên trong tham gia vào cả chín cửa sổ của hạt nhân cỡ $3 \times 3$ trong khi một điểm ảnh ở viền chỉ tham gia vào sáu cửa sổ (và điểm ảnh ở góc chỉ bốn cửa sổ), nên dù cực đại toàn cục trên một phản ứng cô lập giữ nguyên không đổi qua các cột, trung bình toàn cục lại giảm xuống khi đặc trưng di chuyển ra sát viền được đệm. Do đó, các chồng tích chập có sải bước 1 kết thúc bằng gộp toàn cục chỉ bất biến nghiêm ngặt với những dịch chuyển giữ nội dung nổi bật nằm cách xa viền ảnh, và xấp xỉ bất biến trong các trường hợp còn lại. Các tầng có sải bước làm suy yếu thêm đảm bảo này: do hiện tượng chồng phổ đã gặp ở trên, tính bất biến khi đó chỉ còn chính xác đối với các dịch chuyển bằng bội số của tích các sải bước.

<!--en:89e11729-->
Trong các kiến trúc hiện đại ở :numref:`chap_modern_cnn`, hai vai trò của phép gộp thường được tách bạch. Việc giảm độ phân giải không gian ở các tầng trung gian thường do các phép tích chập có sải bước 2 đảm nhiệm, giúp mạng tự học cách đánh trọng số cho từng cửa sổ thay vì cam kết cố định vào cực đại hay trung bình, trong khi mạng kết thúc bằng *gộp trung bình toàn cục* (global average pooling) :cite:`Lin.Chen.Yan.2013` ngay trước bộ phân loại tuyến tính cuối cùng. LeNet, kiến trúc kinh điển mà chúng ta sẽ xây dựng ở mục tiếp theo, ra đời trước cả hai quy ước này.

<!--en:c93fd141-->
## Đệm và sải bước

<!--en:033a3b60-->
Vì phép gộp trượt một cửa sổ qua các lưới không gian theo đúng cách của phép tích chập, các framework học sâu tham số hóa các tầng gộp bằng cùng các đối số kích thước cửa sổ, lượng đệm và sải bước, đồng thời kích thước đầu ra tuân theo đúng công thức từ :numref:`sec_padding`: đệm $p$ điểm ảnh ở mỗi phía của một trục có độ dài $n$ với kích thước cửa sổ $k$ và sải bước $s$ tạo ra $\lfloor(n+2p-k)/s\rfloor+1$ phần tử đầu ra dọc theo trục đó. Điểm khác biệt tinh tế duy nhất nằm ở *giá trị* nào được điền vào phần viền đệm. Để minh họa các hành vi này bằng những tầng gộp có sẵn, trước tiên chúng ta dựng một tensor bốn chiều chứa một bản đồ đặc trưng duy nhất cỡ $4\times4$ với các phần tử từ 0 đến 15.

<!--en:7f76be93-->
Vì phép gộp thường được dùng để tóm tắt các vùng không chồng lấp, hầu hết các framework mặc định đặt sải bước bằng đúng kích thước cửa sổ gộp để các cửa sổ lát kín đầu vào mà không chồng lên nhau. Trên đầu vào cỡ $4\times4$ của chúng ta, một cửa sổ cỡ $3\times3$ với sải bước 3 chỉ đặt vừa đúng một lần, trả về giá trị cực đại của khối cỡ $3\times3$ ở góc trên bên trái (10). Do phép gộp không có trọng số học được, tầng này không cần khởi tạo tham số.

<!--en:0a4a16a1-->
Tuy nhiên, hàm `nnx.max_pool` mặc định dùng sải bước 1, nên chúng ta truyền `strides` một cách tường minh.

<!--en:adf5335d-->
Chúng ta có thể ghi đè các giá trị mặc định này bất cứ khi nào muốn dùng các cửa sổ chồng lấp hoặc đệm tường minh. Đặt lượng đệm bằng 1 và sải bước bằng 2 sẽ tạo ra đầu ra có kích thước $\lfloor(4+2-3)/2\rfloor+1 = 2$ dọc theo cả chiều cao lẫn chiều rộng.

<!--en:0bb2fdd0-->
Giá trị nào nên được điền vào phần viền đệm của một tầng gộp? Trong phép tích chập, số không là phần tử trung hòa tự nhiên vì nhân với số không không đóng góp gì vào tổng có trọng số. Tuy nhiên, đối với gộp cực đại, phần tử trung hòa là $-\infty$: các ô đệm không bao giờ vượt qua được một giá trị kích hoạt thực, đảm bảo mọi đầu ra đều bằng giá trị cực đại trên các phần tử đầu vào thực sự nằm trong cửa sổ của nó. Trong ví dụ trên, các cửa sổ bao phủ các hàng và cột thực $\{0, 1\}$ và $\{1, 2, 3\}$, cho kết quả 5, 7, 13 và 15. Việc đệm bằng $-\infty$ cũng bảo toàn tính đẳng biến dịch chuyển về *giá trị*: cộng thêm một hằng số vào mọi phần tử đầu vào sẽ làm dịch mọi đầu ra sau gộp đi đúng hằng số đó. Chúng ta có thể kiểm chứng điều này trên `X - 16`, nơi mọi phần tử đều âm nghiêm ngặt.

<!--en:728b7c1d-->
Mọi phần tử đầu ra đều giảm đi đúng 16 như kỳ vọng. Nếu tầng này đệm bằng các số không, ba cửa sổ chạm viền hẳn đã trả về 0, làm sai lệch kết quả chỉ vì 0 tình cờ lớn hơn tất cả các đầu vào âm.

<!--en:c490c62c-->
Phép gộp trung bình không có hằng số trung hòa tương tự như vậy. Việc tính cả các số không được đệm vào mẫu số sẽ làm thiên lệch trung bình ở vùng viền về phía 0; phương án gọn gàng hơn là chỉ chia cho số lượng phần tử đầu vào thực nằm bên trong mỗi cửa sổ.

<!--en:4a3217eb-->
Phép gộp trung bình ở đây mặc định đếm cả các số không được đệm (`count_include_pad=True`); đặt `count_include_pad=False` sẽ chỉ lấy trung bình trên các phần tử thực.

<!--en:70d6b165-->
`tf.keras.layers.AvgPool2D` với `padding='same'` chỉ lấy trung bình trên các phần tử thực nằm dưới mỗi cửa sổ.

<!--en:ec7f4e81-->
## Đa kênh

<!--en:f45817df-->
Trong khi tầng tích chập trộn thông tin xuyên qua mọi kênh đầu vào bằng cách lấy tổng trên chúng (:numref:`sec_channels`), tầng gộp hoạt động độc lập trên từng kênh. Hệ quả là đầu ra luôn có số lượng kênh bằng chính xác số lượng kênh của đầu vào. Để kiểm chứng hành vi này, chúng ta ghép nối `X` và `X + 1` dọc theo trục kênh để tạo ra một tensor hai kênh.

<!--en:179c9726-->
Áp dụng phép gộp trước đó (đệm 1, sải bước 2) mang lại hai kênh đầu ra: kênh thứ nhất tái hiện 5, 7, 13 và 15, còn kênh thứ hai trả về đúng các giá trị đó cộng thêm 1.

<!--en:1fddc623-->
Kết quả tuân theo bố cục kênh đặt cuối, nên hai kênh xuất hiện cạnh nhau ở trục cuối cùng.

<!--en:ef68dcb8-->
Vì phép gộp không có trọng số học được, bản thân nó không tự khám phá ra mẫu nào; nó chỉ có thể tóm tắt các đặc trưng do những tầng tích chập đi trước phát hiện. Khi đã nắm đủ tích chập, đệm, sải bước, độ giãn, bản đồ đặc trưng đa kênh và phép gộp trong tay, giờ đây chúng ta có mọi khối xây dựng cần thiết để lắp ghép, huấn luyện một mạng nơ-ron tích chập hoàn chỉnh và so sánh trực tiếp với các mô hình MLP trước đó.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:dd1d2041-->
Các tầng gộp tóm tắt mỗi cửa sổ không gian của bản đồ đặc trưng đầu vào bằng giá trị cực đại hoặc giá trị trung bình của nó. Chúng không đưa thêm bất kỳ tham số học được nào, xử lý độc lập từng kênh và tuân theo đúng các quy tắc tính kích thước đầu ra theo đệm và sải bước như phép tích chập; gộp cực đại đệm viền bằng $-\infty$ để các vị trí đệm không bao giờ ảnh hưởng tới giá trị cực đại. Một tầng gộp cỡ $2\times2$ với sải bước 2 chia đôi độ phân giải không gian dọc theo mỗi trục và hấp thụ các dịch chuyển nhỏ còn nằm gọn trong một khối, nhưng vẫn nhảy vị trí khi phản ứng vượt qua ranh giới khối. Gộp cực đại bảo toàn đỉnh kích hoạt trong vùng lân cận, trong khi gộp trung bình làm loãng các đỉnh cô lập trên toàn cửa sổ. Cuối cùng, gộp toàn cục thu gọn toàn bộ mỗi bản đồ đặc trưng thành một số vô hướng duy nhất. Đặt phía trên các tầng có sải bước 1, phép toán này mang lại tính bất biến tịnh tiến trọn vẹn cho các mẫu ở vùng trong (và xấp xỉ bất biến gần viền được đệm); còn khi có các tầng sải bước lớn hơn 1, tính bất biến chỉ chính xác đối với những dịch chuyển bằng bội số của tích các sải bước.

<!--en:2294243a-->
## Bài tập

<!--en:2a8148cd-->
1. **Các phương án gộp thay thế.**
    1. Chúng ta có cần một tầng gộp cực tiểu riêng biệt không, hay có thể biểu diễn nó thông qua một phép toán đã có sẵn trong mục này?
    1. *Gộp softmax* với nhiệt độ $\tau > 0$ thay các phần tử trong cửa sổ $x_1, \ldots, x_m$ bằng trung bình có trọng số softmax của chúng
       $$\sum_{i=1}^m x_i \frac{\exp(x_i / \tau)}{\sum_{j=1}^m \exp(x_j / \tau)}.$$
       Hãy tìm giới hạn của biểu thức này khi $\tau \to 0$ và khi $\tau \to \infty$. Hãy nêu một chi phí mà gộp softmax làm phát sinh thêm so với gộp cực đại.

<!--en:726decd1-->
2. **Chồng phổ và gộp làm mờ.** Giảm độ phân giải ngây thơ với sải bước 2 chỉ giữ lại mỗi phần tử thứ hai của đầu vào. Hãy đo tần số theo số chu kỳ trên mỗi mẫu đầu vào, sao cho các tín hiệu một chiều $(1, 0, 1, 0, 1, 0)$ và $(0, 1, 0, 1, 0, 1)$ đều có tần số $\tfrac{1}{2}$.
    1. Hãy áp dụng giảm độ phân giải ngây thơ với sải bước 2 lên cả hai tín hiệu vốn chỉ lệch nhau một vị trí dịch chuyển, rồi so sánh hai đầu ra. Vì sao hành vi này được gọi là *chồng phổ*?
    1. Một bộ lấy mẫu con có sải bước 2 có thể biểu diễn trung thực những tần số đầu vào nào?
    1. Gộp làm mờ :cite:`zhang2019making` chống lại hiện tượng chồng phổ bằng cách áp dụng một bộ lọc lấy trung bình nhỏ trước khi lấy mẫu con. Hãy tính xem gộp làm mờ dùng bộ lọc hộp hai điểm $(\tfrac{1}{2}, \tfrac{1}{2})$ cho kết quả gì trên hai tín hiệu ở trên. Nó trùng khớp với phép gộp nào trong mục này?

<!--en:786ccf6e-->
3. [code] **Lan truyền ngược của gộp cực đại.** Hãy suy dẫn gradient của phép gộp cực đại hai chiều theo đầu vào của nó đối với cửa sổ cỡ $k_\textrm{h} \times k_\textrm{w}$ và sải bước bằng đúng kích thước cửa sổ, rồi lập trình nó mà không dùng vi phân tự động. Hãy kiểm chứng kết quả so với gradient do vi phân tự động tính qua phép gộp cực đại có sẵn trong mục này trên một tensor ngẫu nhiên nhỏ, với sai số tương đối dưới $10^{-4}$.

    *Phỏng theo Stanford CS231n,
    [Assignment 2](https://cs231n.github.io/assignments2024/assignment2/),
    ConvolutionalNetworks, lan truyền ngược gộp cực đại ngây thơ.*

<!--en:aa5dc1e5-->
4. **Biểu diễn gộp cực đại qua ReLU.** ● Phép tích chập có tính tuyến tính nên bản thân nó không thể tự tính giá trị cực đại.
    1. Hãy biểu diễn $\max(a, b)$ chỉ bằng các phép toán affine và $\textrm{ReLU}(x) = \max(0, x)$.
    1. Hãy dùng kết quả này để lập trình phép gộp cực đại dưới dạng một chồng các tầng tích chập và tầng ReLU.
    1. Hãy đếm số kênh mỗi tầng và số tầng ReLU mà cách dựng của bạn sử dụng cho cửa sổ cỡ $2 \times 2$ và cho cửa sổ cỡ $3 \times 3$. Số tầng ReLU tăng như thế nào theo số phần tử trong cửa sổ?

<!--en:ca3b0d45-->
[Thảo luận](https://d2l.discourse.group/t/71)

<!--en:a34e1b18-->
[Thảo luận](https://d2l.discourse.group/t/72)

<!--en:886c76c6-->
[Thảo luận](https://d2l.discourse.group/t/274)

<!--en:427755e2-->
[Thảo luận](https://d2l.discourse.group/t/17999)

<!--en:a8baa677-->
Các tầng gộp<br>**gộp cực đại và trung bình · khả năng chịu dịch chuyển cục bộ · chồng phổ · gộp toàn cục · đệm bằng −∞**

<!--en:a65bc89b-->
::: {.slide title="Vì sao bản đồ đặc trưng đẳng biến cần tổng hợp không gian"}

<!--en:3c60aaa5-->
[Động lực và bài toán nhạy cảm với dịch chuyển]{.kicker}

<!--en:e1508917-->
- **Tính đẳng biến nhạy với từng điểm ảnh:** Dịch ảnh đầu vào đi 1 điểm ảnh sẽ làm dịch mọi kích hoạt biên trên mọi bản đồ đặc trưng đi 1 điểm ảnh.

<!--en:b71ac0b2-->
- **Khả năng chịu dịch chuyển và giảm độ phân giải:** Các bộ phân loại cần độ ổn định trước dịch chuyển cục bộ và làm thô không gian lũy tiến.

<!--en:222e735f-->
- **Phép gộp không tham số:** Tóm tắt mỗi mảnh cỡ $k \times k$ trên từng kênh bằng **giá trị cực đại** hoặc **trung bình** ($0$ trọng số học được).

<!--en:471a5a3b-->
::: {.slide title="Gộp cực đại và gộp trung bình"}

<!--en:9a9125e4-->
[Các phép rút gọn tất định trên cửa sổ trượt]{.kicker}

<!--en:9387a0db-->
Một cửa sổ gộp cỡ $k_\textrm{h} \times k_\textrm{w}$ trượt qua lưới đầu vào giống hệt như `corr2d`, nhưng áp dụng phép rút gọn cố định (`max` hoặc `mean`) thay vì tích vô hướng có trọng số:

<!--en:97bd32d4-->
- **Gộp cực đại cỡ $2 \times 2$ ($s=1$) trên đầu vào cỡ $3 \times 3$:**
  $\max(0,1,3,4) = 4$, $\max(1,2,4,5) = 5$, $\max(3,4,6,7) = 7$, $\max(4,5,7,8) = 8$.

<!--en:cc6074fe-->
- **Định tuyến gradient trong lan truyền ngược:** Gộp cực đại chuyển 100% gradient từ tầng trên về phần tử chiến thắng duy nhất trong mỗi cửa sổ; gộp trung bình chia đều gradient đó ($1 / (k_\textrm{h} k_\textrm{w})$).

<!--en:2869a7aa-->
::: {.slide title="Lập trình phép gộp 2D từ đầu"}

<!--en:819c2547-->
[Thay tích vô hướng hạt nhân bằng cực đại hoặc trung bình]{.kicker}

<!--en:cffee92f-->
Hàm `pool2d` mô phỏng `corr2d`, dịch góc trên-trái theo bước `stride` và rút gọn mỗi cửa sổ cỡ $k_\textrm{h} \times k_\textrm{w}$ bằng `.max()` hoặc `.mean()`:

<!--en:ef77fef7-->
::: {.slide title="So sánh đầu ra gộp cực đại và gộp trung bình"}

<!--en:44bb56d5-->
[Bảo toàn đỉnh kích hoạt so với lấy trung bình không gian]{.kicker}

<!--en:6861c156-->
::: {.slide title="Kiểm tra khả năng chịu dịch chuyển trên một xung di động"}

<!--en:97844879-->
[Cách tầng gộp 2×2 có sải bước 2 phản ứng với dịch chuyển 1 điểm ảnh]{.kicker}

<!--en:dc8e9cf4-->
- **Hấp thụ bên trong khối ($j=0 \to 1$):** Đầu ra giữ nguyên $100\%$ không đổi.

<!--en:91f16320-->
- **Nhảy qua ranh giới ($j=1 \to 2$):** Đỉnh bước sang khối cỡ $2 \times 2$ bên phải.

<!--en:3f1cb0f0-->
::: {.slide title="Khả năng chịu dịch chuyển cục bộ so với tính bất biến toàn cục"}

<!--en:8531bc94-->
[Vì sao gộp cục bộ hấp thụ một nửa số dịch chuyển 1 điểm ảnh]{.kicker}

<!--en:f5e5c8dc-->
Theo dõi xung di chuyển qua cả bốn cột của lưới cỡ $4 \times 4$ giúp đối chiếu phép gộp cục bộ cỡ $2 \times 2$ có sải bước 2 (giữa) với phép gộp toàn cục trên toàn bộ lưới (dưới):

<!--en:bb265c92-->
- **Gộp cục bộ (cỡ $k \times k$, sải bước $k$):** Hấp thụ dịch chuyển ngang 1 điểm ảnh bất cứ khi nào đỉnh không nằm ở cột ngoài cùng bên phải của khối, tức tỷ lệ $(k - 1)/k$ số cột xuất phát ($50\%$ với $k = 2$, $67\%$ với $k = 3$).

<!--en:2aaeb04a-->
- **Cường độ tín hiệu cực đại so với trung bình:** Gộp cực đại bảo toàn nguyên biên độ xung ($1.0$) ở bất kỳ đâu trong khối (*"Đặc trưng có xuất hiện không?"*), trong khi gộp trung bình làm loãng phản ứng cô lập theo tỷ lệ $1/k^2 = 0.25$ (*"Nó bao phủ bao nhiêu phần của khối?"*).

<!--en:e0e8ce9f-->
::: {.slide title="Cạm bẫy xử lý tín hiệu: lấy mẫu con và hiện tượng chồng phổ"}

<!--en:59b20ed5-->
[Vì sao giảm độ phân giải sải bước 2 có thể lật ngược tín hiệu tần số cao]{.kicker}

<!--en:39119cd4-->
- **Chồng phổ Nyquist:** Trên $\mathbf{x} = (1,0,1,0,1,0)$, lấy mẫu con ngây thơ với sải bước 2 xuất ra $(1,1,1)$, trong khi dịch 1 điểm ảnh $T_1 \mathbf{x} = (0,1,0,1,0,1)$ lật ngược đầu ra thành $(0,0,0)$.

<!--en:083ee9ea-->
- **Khắc phục bằng BlurPool (Zhang, 2019):** Lọc thông thấp dạng hộp $[\tfrac{1}{2}, \tfrac{1}{2}]$ trước khi lấy mẫu con sải bước 2 (tức AvgPool cỡ $2 \times 2$) ánh xạ cả hai về $(0.5, 0.5, 0.5)$.

<!--en:dbe2f66d-->
::: {.slide title="Gộp toàn cục và lưu ý ở viền ảnh"}

<!--en:818eee33-->
[Thu gọn mỗi bản đồ đặc trưng thành một số vô hướng duy nhất]{.kicker}

<!--en:97f0696b-->
- **Gộp toàn cục ($H \times W \to 1 \times 1$):** Thu gọn mỗi kênh thành một số vô hướng duy nhất (vector $c_\textrm{o}$ chiều), loại bỏ các trọng số không gian của đầu kết nối đầy đủ.

<!--en:6ec45b91-->
- **Bất biến chính xác ở vùng trong:** Cực đại toàn cục luôn bằng $1$ bất kể tọa độ của xung.

<!--en:94f337bf-->
- **Lưu ý về viền đệm số không:** Các tầng tích chập có đệm phía trước lấy mẫu điểm ảnh bên trong ở 9 cửa sổ so với 6 ở cạnh viền (trung bình $9/16$ so với $6/16$).

<!--en:27c279ca-->
::: {.slide title="Tầng gộp tích hợp sẵn: sải bước không chồng lấp mặc định"}

<!--en:beb0ee8b-->
[Giá trị mặc định của framework và tensor đầu vào 4D]{.kicker}

<!--en:f5e29b7a-->
::: {.slide title="Tùy chỉnh đệm và sải bước trong các tầng gộp"}

<!--en:643e4e39-->
[Sử dụng đúng công thức tính kích thước đầu ra như phép tích chập]{.kicker}

<!--en:fd1bd384-->
Ghi đè giá trị mặc định bằng `padding=1` và `stride=2` trên cửa sổ cỡ $3 \times 3$ sẽ tạo ra đầu ra có kích thước $\lfloor (n + 2p - k)/s \rfloor + 1 = \lfloor (4 + 2 - 3)/2 \rfloor + 1 = 2 \times 2$:

<!--en:c1c9ad15-->
::: {.slide title="Cạm bẫy hệ thống: vì sao gộp cực đại đệm viền bằng −∞"}

<!--en:07d6c6b2-->
[Phần tử trung hòa và tính đẳng biến dịch chuyển theo giá trị kích hoạt]{.kicker}

<!--en:5d00534b-->
- **Phần tử trung hòa $-\infty$:** Đảm bảo các ô viền được đệm không bao giờ vượt qua các giá trị kích hoạt thực mang dấu âm ($\max(\mathbf{X}-16) = \max(\mathbf{X})-16$).

<!--en:0daf6482-->
- **Tùy chọn cho AvgPool:** Dùng `count_include_pad=False` để chỉ chia cho số điểm ảnh thực.

<!--en:9dcbe32a-->
::: {.slide title="Tính độc lập theo kênh trong các tầng gộp"}

<!--en:bd620028-->
[Mỗi kênh một phép rút gọn không gian, không trộn chéo giữa các kênh]{.kicker}

<!--en:61d8fd10-->
::: {.slide title="Tiến hóa hiện đại: tích chập có sải bước và gộp trung bình toàn cục"}

<!--en:603d9a1a-->
[Cách các kiến trúc đương đại tách bạch giảm độ phân giải khỏi tính bất biến]{.kicker}

<!--en:29ac716d-->
- **Giảm độ phân giải trung gian:** Các CNN hiện đại (ResNet, ConvNeXt) thay phép gộp cục bộ cố định giữa các giai đoạn bằng **tích chập có sải bước 2** có khả năng tự học trọng số giảm mẫu.

<!--en:e4d95220-->
- **Tổng hợp ở đầu phân loại:** **Gộp trung bình toàn cục** ($c \times h \times w \to c$) cộng với một tầng tuyến tính duy nhất thay thế các đầu kết nối đầy đủ nhiều tầng trải phẳng, cắt giảm $>75\%$ số tham số.

<!--en:0e2f10cd-->
::: {.slide title="Kiểm tra khái niệm: cơ chế gộp và tính bất biến"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:ec87df8e-->
Kiểm tra mức độ hiểu về kích thước gộp, chi phí tính toán và khả năng chịu dịch chuyển:

<!--en:a593fc8c-->
1. **Tầng gộp đầu tiên của LeNet:** Nhận bản đồ đặc trưng có kích thước $6 \times 28 \times 28$ và áp dụng phép gộp cỡ $2 \times 2$ với sải bước $2$ và đệm $0$. Kích thước đầu ra, số lượng tham số và tổng số phép so sánh cặp (đối với gộp cực đại) là bao nhiêu?

<!--en:e74475df-->
2. **Xác suất hấp thụ dịch chuyển:** Một đỉnh kích hoạt cô lập nằm tại điểm ảnh ngẫu nhiên đều $(i, j)$ trên bản đồ đặc trưng lớn rồi dịch chuyển thêm $+1$ hàng và $+1$ cột (theo đường chéo). Bao nhiêu phần các vị trí xuất phát giữ nguyên không đổi đầu ra của tầng gộp cực đại cỡ $3 \times 3$ có sải bước 3?

<!--en:62ca5ac3-->
3. **Biểu diễn gộp cực tiểu và gộp softmax:** Làm thế nào để tính gộp cực tiểu $\min_{x \in W} x$ chỉ bằng gộp cực đại, và hai giới hạn nhiệt độ $\tau \to 0^+$ cùng $\tau \to \infty$ của gộp softmax $\sum_i x_i e^{x_i/\tau} / \sum_j e^{x_j/\tau}$ thu lại phép toán nào?

<!--en:942b6cee-->
**Đáp án:**
(1) Kích thước đầu ra: $6 \times 14 \times 14$ ($1{,}176$ giá trị). Số tham số: **$0$**. Số phép so sánh: mỗi cửa sổ cỡ $2 \times 2$ gồm 4 số cần $3$ phép so sánh, tổng cộng $1{,}176 \times 3 = 3{,}528$ phép so sánh (so với $117{,}600$ MAC ở tầng tích chập ngay trước đó).
(2) Đỉnh vẫn nằm trong khối cỡ $3 \times 3$ của nó khi và chỉ khi chỉ số hàng thuộc $\{0, 1\} \pmod 3$ và chỉ số cột thuộc $\{0, 1\} \pmod 3$, xảy ra ở $(2/3) \times (2/3) = 4/9 \approx 44.4\%$ số vị trí.
(3) $\min(\mathbf{X}) = -\max(-\mathbf{X})$. Khi $\tau \to 0^+$, trọng số softmax tập trung vào phần tử lớn nhất (**gộp cực đại**); khi $\tau \to \infty$, mọi trọng số tiến về $1/m$ (**gộp trung bình**).

<!--en:ba43a2dd-->
::: {.slide title="Tóm tắt và các ý chính"}

<!--en:ce12e85f-->
[Tổng hợp mục]{.kicker}

<!--en:1df0d637-->
| Biến thể gộp | Phép rút gọn trên cửa sổ | Quy tắc đệm | Tham số và quy tắc kênh | Vai trò kiến trúc |

<!--en:284410c6-->
| **Gộp cực đại ($k \times k$)** | $\max_{(a,b) \in W} X_{i\cdot s+a, j\cdot s+b}$ | Đệm bằng $-\infty$ | $0$ tham số; $c_\textrm{o} = c_\textrm{i}$ (theo từng kênh) | Bảo toàn đỉnh kích hoạt đặc trưng; định tuyến gradient về phần tử chiến thắng |

<!--en:8aaeb1a1-->
| **Gộp trung bình ($k \times k$)** | $\frac{1}{|W|}\sum_{(a,b) \in W} X_{i\cdot s+a, j\cdot s+b}$ | Chia cho số phần tử thực (`count_include_pad=False`) | $0$ tham số; $c_\textrm{o} = c_\textrm{i}$ (theo từng kênh) | Làm trơn chồng phổ tần số cao; đo mức độ bao phủ diện tích |

<!--en:9cfcc27f-->
| **Gộp cục bộ sải bước $k$** | Các ô lát cỡ $k \times k$ không chồng lấp | Kích thước đầu ra $\lfloor (n+2p-k)/k \rfloor + 1$ | Giảm số vị trí không gian đi $k^2$ lần | Hấp thụ $(k-1)/k$ số dịch chuyển 1 điểm ảnh mỗi trục (chịu dịch chuyển cục bộ) |

<!--en:090b3f84-->
| **Gộp toàn cục ($H \times W$)** | $\max$ hoặc $\textrm{mean}$ trên mọi $(i,j)$ | Không cần đệm | Kích thước đầu ra $(c_\textrm{i}, 1, 1) \to \mathbb{R}^{c_\textrm{i}}$ | Thay đầu trải phẳng kết nối đầy đủ; bất biến với dịch chuyển vùng trong |

<!--en:fd8eb11c-->
**Tiếp theo (§{sec_lenet}):** Lắp ghép các phép tích chập, đệm, bản đồ đặc trưng đa kênh và phép gộp thành một mạng CNN đầu-cuối hoàn chỉnh là **LeNet**, rồi đặt nó đối đầu với MLP trên các ảnh Fashion-MNIST có thứ tự và bị xáo trộn điểm ảnh.
