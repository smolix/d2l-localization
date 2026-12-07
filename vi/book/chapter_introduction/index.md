<!--en:1cfabb9f-->
# Giới thiệu

<!--en:e76b887f-->
Cho đến cách đây không lâu, hầu như mọi chương trình máy tính mà bạn tương tác trong một ngày bình thường đều được lập trình dưới dạng một tập hợp cứng nhắc các quy tắc chỉ định chính xác cách nó phải vận hành. Giả sử ta muốn viết một ứng dụng vận hành cửa hàng trực tuyến. Sau vài giờ quây quần thảo luận bên bảng trắng, ta có thể chốt được những nét chính của một thiết kế khả thi: người dùng tương tác với cửa hàng qua trình duyệt hoặc ứng dụng di động; cơ sở dữ liệu theo dõi hàng tồn kho, giỏ hàng của khách và các đơn hàng trước đó; còn ở trung tâm hệ thống, *nghiệp vụ logic* quy định rõ các luật ánh xạ từng sự kiện dự kiến sang hành động tương ứng. Khi khách hàng nhấp chuột thêm một món hàng vào giỏ, chương trình chèn một dòng liên kết định danh của người dùng đó với định danh của sản phẩm. Ta lần lượt rà soát các trường hợp biên (chuyện gì xảy ra nếu ai đó thanh toán khi giỏ hàng đang trống?), sửa vài lỗi trong quá trình kiểm thử rồi đưa hệ thống vào vận hành *trước cả khi* gặp vị khách hàng thực tế đầu tiên. Khi bạn có thể vạch ra những quy tắc tường minh hoạt động đúng $100\%$ thời gian, bạn chưa cần bận tâm tới học máy.

<!--en:55cc3f8d-->
May mắn cho cộng đồng học máy là rất nhiều tác vụ mà ta mong muốn tự động hóa lại không dễ khuất phục trước sự khéo léo thủ công của con người như vậy. Hãy hình dung bạn quay lại tấm bảng trắng đó cùng những lập trình viên xuất sắc nhất mà bạn quen biết để giải quyết bất kỳ bài toán nào dưới đây:

<!--en:3ec5ac63-->
* Viết một chương trình dự báo thời tiết ngày mai từ thông tin địa lý, ảnh vệ tinh và một cửa sổ quan sát trong quá khứ gần nhất.

<!--en:5996621b-->
* Viết một chương trình nhận một câu hỏi ở dạng văn bản tự do và trả lời chính xác, tự viết rồi chạy mã khi câu trả lời đòi hỏi tính toán.

<!--en:9f64000b-->
* Viết một chương trình nhận diện mọi người đi đường và phương tiện giao thông trong một khung cảnh đường phố rồi vẽ đường viền quanh từng đối tượng.

<!--en:733eb713-->
* Viết một chương trình gợi ý những cuốn sách hoặc bản nhạc mà người dùng sẽ yêu thích, được tuyển chọn từ hàng triệu ứng viên mà tự họ sẽ không bao giờ bắt gặp.

<!--en:6f5db7ca-->
* Viết một chương trình dự đoán cấu trúc ba chiều mà một phân tử protein cuộn gập thành chỉ từ chuỗi axit amin của nó.

<!--en:f002efdf-->
Đối với từng tác vụ kể trên, ngay cả những lập trình viên tinh hoa cũng sẽ chật vật nếu phải tự viết các quy tắc tường minh từ con số không. Đôi khi quy luật ẩn bên dưới dịch chuyển theo thời gian, nên bất kỳ hệ thống thành công nào cũng phải thích nghi liên tục. Phổ biến hơn cả là mối quan hệ giữa đầu vào và đầu ra, dù là giữa các điểm ảnh thô với đường biên vật thể hay giữa chuỗi axit amin với hình học cuộn gập, phụ thuộc vào hàng triệu tương tác tinh vi mà ta không tài nào phát biểu thành luật một cách có ý thức, ngay cả khi mắt và tai của chính chúng ta giải quyết tác vụ ấy một cách nhẹ nhàng.

<!--en:6691fdac-->
*Học máy* là ngành nghiên cứu các thuật toán tự cải thiện hiệu năng trên một tác vụ thông qua kinh nghiệm, thường ở dạng dữ liệu quan sát hoặc tương tác với môi trường. Trong khi một cửa hàng dựa trên tập luật cư xử với vị khách thứ một triệu giống hệt như với vị khách đầu tiên cho đến khi lập trình viên viết lại mã nguồn, một hệ thống học máy tinh chỉnh hành vi của nó từ dữ liệu. Cuốn sách này giảng dạy nền tảng và thực hành của *học sâu*: họ các phương pháp học nhiều tầng đang thúc đẩy những bước tiến hiện đại trên khắp các lĩnh vực ngôn ngữ, thị giác, tiếng nói, khoa học tự nhiên và ra quyết định.

<!--en:c49056db-->
## Ví dụ tạo động lực

<!--en:b6eafc55-->
Giả sử bạn bước lên xe hơi, gọi *"Hey Siri"* và hỏi đường tới quán cà phê gần nhất. Chỉ trong một hoặc hai giây, chiếc điện thoại thức giấc, phiên âm yêu cầu của bạn, chọn lộ trình và ước tính thời gian đến nơi. Cuộc trao đổi ngắn ngủi ấy đã huy động tới vài mô hình học máy.

<!--en:212742dd-->
Hãy xét riêng bước đầu tiên: phản hồi lại một *từ đánh thức* chẳng hạn như *"Alexa"*, *"OK Google"* hay *"Hey Siri"* (:numref:`fig_wake_word`). Hãy tưởng tượng bạn ngồi trong một căn phòng yên tĩnh chỉ với chiếc máy tính và trình soạn thảo mã để tự viết bộ nhận dạng từ đánh thức từ những nguyên lý cơ bản. Mỗi giây, micro điện thoại ghi lại xấp xỉ $16{,}000$ con số (hoặc $44{,}100$ trên âm thanh đĩa CD), mỗi con số đo biên độ áp suất không khí tại một thời điểm tức thời. Quy tắc tường minh nào có thể ánh xạ đáng tin cậy một mảng dài một giây gồm $16{,}000$ con số thô sang $\{\textrm{yes}, \textrm{no}\}$ bất chấp sự khác biệt về giọng nói, âm sắc vùng miền, độ vang phòng ốc và tiếng ồn giao thông nền? Nếu bạn thấy bế tắc thì cũng đừng lo lắng. Chẳng ai biết cách viết tay quy tắc đó cả.

<!--en:67d44c1b-->
![Hai mô hình đứng sau một yêu cầu bằng giọng nói. Một mô hình nhận dạng từ đánh thức nhỏ gọn trên điện thoại lắng nghe liên tục và trả lời có hoặc không. Ngay khi nó kích hoạt, một mô hình trợ lý kích thước lớn đặt tại trung tâm dữ liệu sẽ xử lý chính yêu cầu đó. Cả hai đều được huấn luyện theo cùng một công thức.](../img/wake-word.svg)

<!--en:75046faf-->
Mấu chốt nằm ở đây. Mặc dù không thể viết ra quy tắc ánh xạ sóng âm thành từ ngữ, bản thân chúng ta lại có thể gán nhãn các ví dụ một cách dễ dàng. Nhờ vậy, ta có thể thu thập một *tập dữ liệu* gồm hàng nghìn đoạn âm thanh ngắn đi kèm nhãn cho biết mỗi đoạn có chứa từ đánh thức hay không. Thay vì lập trình cứng bộ nhận dạng, ta viết một chương trình linh hoạt mà hành vi đầu vào–đầu ra của nó được điều khiển bởi các *tham số* số học có thể điều chỉnh, đóng vai trò như những núm vặn mà ta xoay được. Khi các tham số đã được cố định, ta gọi chương trình đó là một *mô hình*; tập hợp tất cả các ánh xạ đạt tới được bằng cách xoay các núm vặn gọi là *họ mô hình*; còn siêu chương trình dùng dữ liệu để điều chỉnh các núm vặn được gọi là *thuật toán học*.

<!--en:8a6ee67e-->
Nếu được lựa chọn khéo léo, cùng một họ mô hình có thể nhận dạng *"Alexa"* dưới một cấu hình núm vặn và nhận dạng *"Apricot"* dưới một cấu hình khác. Tất nhiên, với cấu hình núm vặn ngẫu nhiên thì nó chẳng nhận ra từ nào cả. *Huấn luyện* là vòng lặp từng bước mà qua đó dữ liệu dẫn dắt các núm vặn tiến tới những giá trị hữu ích (:numref:`fig_ml_loop`):

<!--en:00ab0fb7-->
1. Khởi tạo ngẫu nhiên các tham số của mô hình để nó bắt đầu từ trạng thái chưa biết gì.

<!--en:af8386a3-->
1. Lấy mẫu các ví dụ từ tập dữ liệu (những đoạn âm thanh đi kèm nhãn $\{\textrm{yes}, \textrm{no}\}$).

<!--en:3d939e9d-->
1. Điều chỉnh nhẹ các tham số sao cho dự đoán của mô hình khớp hơn với nhãn trên những ví dụ đó.

<!--en:89b61ac8-->
1. Lặp lại Bước 2 và Bước 3 cho đến khi hiệu năng ngừng cải thiện.

<!--en:3d381678-->
![Một quy trình huấn luyện điển hình.](../img/ml-loop.svg)

<!--en:cb8cdf62-->
Bạn có thể hình dung mô thức này là *lập trình bằng dữ liệu*. Đáng chú ý thay, nhìn lại :numref:`fig_wake_word`, chính công thức ấy vận hành cả hai đầu của yêu cầu bằng giọng nói: bộ phát hiện từ đánh thức tí hon chạy liên tục với công suất cỡ miliwatt trên điện thoại (khoảng một trăm nghìn tham số) lẫn trợ lý hội thoại tại trung tâm dữ liệu (hàng trăm tỷ tham số) có khả năng trả lời câu hỏi mở, dịch thuật ngôn ngữ hoặc gỡ lỗi phần mềm.

<!--en:a48d4684-->
## Thành phần cốt lõi

<!--en:d1d8ad46-->
Dự đoán các nhãn đã biết từ đầu vào, như trong bài toán phát hiện từ đánh thức, được gọi là *học có giám sát*. Xuyên suốt học có giám sát cũng như mọi mô thức khác trong cuốn sách này, bốn thành phần cốt lõi luôn xuất hiện lặp lại:

<!--en:d284bd84-->
1. **Dữ liệu** để mô hình học từ đó.

<!--en:afe3a480-->
1. Một **mô hình** quy định cách biến đổi đầu vào thành đầu ra.

<!--en:51479f24-->
1. Một **hàm mục tiêu** định lượng mức độ hoạt động tốt của mô hình.

<!--en:12867292-->
1. Một **thuật toán tối ưu hóa** điều chỉnh các tham số của mô hình nhằm cải thiện hàm mục tiêu.

<!--en:3e600d96-->
### Dữ liệu

<!--en:3140127f-->
Tập dữ liệu là một tập hợp các *ví dụ* (còn gọi là *điểm dữ liệu*, *thể hiện* hoặc *mẫu*). Mỗi ví dụ mang các thuộc tính số gọi là *đặc trưng* (hay *đầu vào* / *hiệp biến*), và trong các bài toán có giám sát còn có thêm một đại lượng đích được chỉ định gọi là *nhãn*.

<!--en:29b09686-->
Đôi khi mọi ví dụ đều có cùng số lượng đặc trưng, tạo thành một vector có độ dài cố định mà độ dài đó chính là *số chiều* của đầu vào. Một bức ảnh màu cỡ $200 \times 200$ chứa $200 \times 200 \times 3 = 120{,}000$ giá trị độ sáng trên ba kênh đỏ, lục và lam; hồ sơ nhập viện của một bệnh nhân có thể tập hợp một vector cố định gồm các chỉ số sinh tồn, kết quả xét nghiệm và chẩn đoán nhằm dự đoán khả năng sống sót sau 30 ngày. Vector độ dài cố định rất tiện lợi, nhưng phần lớn thế giới thực lại không chịu nằm gọn trong một chiếc hộp cố định như thế. Ảnh chụp trên mạng có đủ mọi độ phân giải và tỷ lệ khung hình, còn nhận xét của khách hàng trải dài từ hai chữ (*"tệ thật!"*) cho tới vài trang giấy. Trong thực tế, ta tách văn bản thành các *token* rời rạc (từ hoặc mảnh từ con) và biểu diễn mỗi tài liệu dưới dạng một chuỗi mã định danh token có độ dài thay đổi. Một thế mạnh tiêu biểu của học sâu là các kiến trúc hiện đại xử lý trực tiếp hình ảnh, âm thanh và văn bản có độ dài thay đổi một cách hết sức tự nhiên.

<!--en:499e4aaa-->
Cả số lượng lẫn chất lượng dữ liệu đều quan trọng. Những mạng sâu giàu sức biểu diễn phát huy sức mạnh nhờ quy mô lớn: các mô hình ngôn ngữ hiện đại được huấn luyện trên kho ngữ liệu cỡ mười nghìn tỷ ($10^{13}$) token, nơi các giả định đơn giản hóa cứng nhắc có thể nhường chỗ cho cấu trúc phong phú học được từ dữ liệu. Thế nhưng khối lượng lớn không bao giờ cứu vãn nổi dữ liệu sai hỏng hoặc thiếu tính đại diện (*rác đầu vào thì rác đầu ra*). Một bộ phân loại tổn thương da chỉ được huấn luyện trên làn da sáng màu sẽ thất bại nguy hiểm trên làn da sẫm màu, và một công cụ sàng lọc hồ sơ xin việc được huấn luyện trên các quyết định tuyển dụng lịch sử mang định kiến sẽ vô tình tự động hóa những thiên kiến trong quá khứ dù không một kỹ sư nào chủ ý làm vậy. Đặt câu hỏi tập dữ liệu bao phủ những gì và bỏ sót những ai là một phần tất yếu của quá trình thiết kế hệ thống chứ không phải chuyện nghĩ sau.

<!--en:768d2c33-->
### Mô hình

<!--en:e6dd3c3e-->
*Mô hình* là ánh xạ tính toán có tham số dùng để biến đổi đầu vào thuộc kiểu này thành dự đoán thuộc kiểu khác. Các mô hình học sâu nối tiếp nhiều tầng phép biến đổi tuyến tính và phi tuyến có tham số từ dưới lên trên, tạo nên tên gọi học *sâu*, với quy mô trải rộng từ hai con số xác định một đường thẳng cho tới hàng trăm tỷ *trọng số* trong một mô hình ngôn ngữ tiên phong.

<!--en:b87496fa-->
### Hàm mục tiêu

<!--en:98becc78-->
Để bàn luận một cách toán học về chuyện "cải thiện qua kinh nghiệm", ta cần một thước đo lỗi vô hướng gọi là *hàm mục tiêu* (hoặc *hàm mất mát*, vì theo quy ước giá trị càng thấp càng tốt). Đối với các biến đích số liên tục, hàm mất mát chủ lực là *sai số bình phương*, tức bình phương độ lệch giữa dự đoán và giá trị thực. Đối với bài toán phân loại, mối quan tâm sau cùng của ta thường là tỷ lệ lỗi (tỷ lệ ví dụ bị phân loại sai), nhưng đại lượng này thay đổi gián đoạn khi tham số dịch chuyển nên không tạo ra độ dốc trơn nào để lần theo. Thay vào đó, ta cực tiểu hóa một hàm mất mát *đại diện* trơn, phổ biến nhất là *entropy chéo*, phạt mô hình bất cứ khi nào nó gán xác suất thấp cho lớp đúng (:numref:`chap_mdl-information-theory`).

<!--en:c7585c80-->
Điều cốt yếu là việc ép mất mát về không trên những ví dụ được dùng để tinh chỉnh các núm vặn không hề đảm bảo độ chính xác trên đầu vào mới. Thứ ta thực sự quan tâm là *khả năng khái quát hóa* sang các ví dụ chưa từng gặp. Cũng như một học sinh học thuộc lòng đề thi thử năm ngoái vẫn có thể trượt bài thi cuối kỳ gồm những câu hỏi mới, một mô hình có dung lượng lớn có thể ghi nhớ các chi tiết ngẫu nhiên của tập ví dụ huấn luyện, một dạng thất bại được gọi là *quá khớp*. Vì vậy, ta chia dữ liệu thành *tập huấn luyện* dùng để khớp tham số và *tập kiểm tra* tách riêng (cộng thêm *tập kiểm định* dùng cho việc lựa chọn mô hình trong thực tế) chỉ dùng để đo lường mức độ khái quát hóa của mô hình đã học.

<!--en:3167aa86-->
### Thuật toán tối ưu hóa

<!--en:12a2d45d-->
Khi đã có dữ liệu, họ mô hình và hàm mất mát, ta cần một thuật toán tìm kiếm những giá trị tham số tốt. Hầu như mọi mô hình trong cuốn sách này đều được huấn luyện bằng các biến thể của *hạ gradient*: tại mỗi bước, ta tính xem một thay đổi nhỏ ở từng tham số sẽ làm hàm mất mát biến thiên ra sao rồi bước theo hướng đi xuống dốc. Vì việc lấy trung bình phép tính đó trên hàng triệu hay hàng nghìn tỷ ví dụ huấn luyện ở mỗi bước sẽ quá chậm không thể thực hiện nổi, ta ước lượng nó trên một *minibatch* nhỏ gồm các ví dụ được lấy mẫu ngẫu nhiên trong mỗi lần cập nhật. Thuật toán này chính là *hạ gradient ngẫu nhiên* (SGD), mà những biến thể thích nghi hiện đại của nó (:numref:`chap_optimization`) huấn luyện mọi mạng sâu ta sẽ gặp. Khi quá trình huấn luyện kết thúc và các trọng số được đóng băng, việc chạy xuôi mô hình trên đầu vào mới được gọi là *suy luận*.

<!--en:0670d7f4-->
## Phân loại các bài toán học máy

<!--en:9ea154fa-->
Với bốn thành phần này trong tay, hãy cùng điểm qua những dạng phát biểu bài toán chính mà bạn sẽ bắt gặp xuyên suốt cuốn sách.

<!--en:5866c371-->
### Học có giám sát

<!--en:aa1746c8-->
Trong học có giám sát, một tập dữ liệu gồm các cặp đặc trưng–nhãn dạy cho thuật toán học cách xuất ra một mô hình ánh xạ đầu vào mới sang nhãn dự đoán (:numref:`fig_supervised_learning`), hoặc dưới góc nhìn xác suất là ước lượng phân phối có điều kiện của nhãn khi biết các đặc trưng. Một phạm vi đáng kinh ngạc các quyết định thực tiễn đều khớp với khuôn mẫu này, từ chẩn đoán khối u trên ảnh chụp CT cho tới dự báo nhu cầu tiêu thụ điện trong giờ kế tiếp.

<!--en:3ff881f1-->
![Học có giám sát.](../img/supervised-learning.svg)

<!--en:03dbe744-->
#### Hồi quy

<!--en:be771d9b-->
Bất cứ khi nào biến đích là một con số liên tục nhằm trả lời câu hỏi *bao nhiêu?*, tác vụ đó là *hồi quy*. Hãy xét bài toán ước lượng giá bán của một căn nhà từ `[square footage, bedrooms, bathrooms, walk-minutes to downtown]`: chẳng hạn `[600, 1, 1, 60]` ở Manhattan so với `[3000, 4, 3, 10]` ở Pittsburgh. Dự đoán thời gian nằm viện, thời lượng ca phẫu thuật hay lượng mưa trong sáu giờ tới cũng tuân theo cùng khuôn mẫu ấy. Vì các yếu tố không đo được luôn gây ra biến thiên, dự đoán hiếm khi trùng khít tuyệt đối với giá trị đích; như ta sẽ thấy, việc cực tiểu hóa sai số bình phương tương ứng với mô hình hóa các phần dư đó bằng nhiễu Gauss.

<!--en:d01a300d-->
#### Phân loại

<!--en:09a4e4fd-->
Bất cứ khi nào biến đích chọn từ một tập rời rạc các hạng mục nhằm trả lời câu hỏi *loại nào?*, tác vụ đó là *phân loại*: *nhị phân* khi có hai lớp (`{cat, dog}` hoặc `{benign, malignant}`) và *đa lớp* khi có nhiều hơn (chẳng hạn các chữ số `{0, ..., 9}`). Thay vì xuất ra một nhãn cứng nhắc dễ gãy vỡ, các bộ phân loại trả về phân phối xác suất trên toàn bộ các lớp, thể hiện mức độ tự tin đã hiệu chuẩn ($90\%$ mèo, $10\%$ chó) để có thể huấn luyện trơn tru thông qua entropy chéo.

<!--en:6064a337-->
Tuy nhiên, xác suất chưa phải là quyết định, bởi những sai lầm khác nhau mang chi phí chênh lệch nhau một trời một vực. Giả sử bạn bắt gặp một cây nấm mọc ngoài sân (:numref:`fig_death_cap`) và bộ phân loại ảnh ước tính xác suất $0.2$ đó là nấm độc tử thần ($80\%$ khả năng an toàn).

<!--en:5d69aee3-->
![Nấm độc tử thần – tuyệt đối không ăn!](../img/death-cap.jpg)

<!--en:9eaef2d4-->
Chọn lớp có xác suất cao nhất sẽ khuyên *"cứ ăn đi"*, và bạn sẽ thật dại dột nếu làm theo. Một bữa tối ngon miệng không đáng để đánh đổi lấy $20\%$ nguy cơ suy gan: mất mát kỳ vọng của việc ăn nấm ($0.2 \times \infty + 0.8 \times 0 = \infty$) lấn át hoàn toàn nỗi tiếc nuối nhỏ nhoi khi vứt bỏ một cây nấm ăn được ($0.8$). Những quyết định hợp lý luôn cân nhắc các xác suất dự đoán theo chi phí hành động bất đối xứng. Ở đây sự thận trọng ấy cứu mạng bạn, bởi cây nấm trong :numref:`fig_death_cap` thực sự là nấm độc tử thần.

<!--en:3987a4fa-->
Phân loại đa lớp cũng mở rộng quy mô lên những tập nhãn khổng lồ. Về bản chất, một *mô hình ngôn ngữ* hiện đại chính là bộ phân loại đa lớp trên bộ từ vựng khoảng $100{,}000$ token, liên tục trả lời một câu hỏi duy nhất: *khi biết đoạn văn bản tính đến hiện tại, token nào sẽ xuất hiện tiếp theo?* (:numref:`fig_next_token`). Lấy mẫu một token từ phân phối đó, nối nó vào cuối prompt rồi lặp lại quy trình sẽ sinh ra văn xuôi, phương trình toán học hoặc mã nguồn mạch lạc theo từng token một.

<!--en:5d3e8610-->
![Dự đoán token tiếp theo dưới góc nhìn phân loại. Khi biết văn bản tính đến hiện tại, mô hình gán một xác suất cho mọi token trong bộ từ vựng của nó. Trong số khoảng 100 000 lớp của từ vựng, năm lớp có xác suất cao nhất được hiển thị.](../img/intro-next-token.svg)

<!--en:04d35b6f-->
#### Phát hiện, phân vùng và gán thẻ

<!--en:453454ed-->
Phân loại đơn nhãn giả định rằng một hạng mục duy nhất mô tả toàn bộ đầu vào. Ngay cả một bộ phân loại mèo và chó gần như hoàn hảo cũng lâm vào thế bí khi nhận bức tranh minh họa truyện *Nhạc công thành Bremen* (:numref:`fig_stackedanimals`), vẽ một chú gà trống đậu trên lưng mèo đang đứng trên lưng chó còn chú chó lại đứng trên lưng lừa.

<!--en:a502972b-->
![Một chú lừa, một chú chó, một chú mèo và một chú gà trống.](../img/stackedanimals.png)

<!--en:330dde0a-->
Đầu ra mà ta thực sự mong muốn trên một khung cảnh phức tạp là gì? Nếu chỉ quan tâm *những* hạng mục nào xuất hiện mà không xét vị trí, *phân loại đa nhãn* (hay *gán thẻ*) dự đoán một xác suất nhị phân độc lập cho từng nhãn ứng viên (`donkey`, `dog`, `cat`, `rooster`). Tuy nhiên, trong thị giác máy tính (:numref:`chap_cv`), ta thường cần cả cấu trúc không gian: *phát hiện vật thể* dự đoán khung bao cùng hạng mục cho từng con vật riêng lẻ, *phân vùng thực thể* vạch ra mặt nạ chính xác tới từng điểm ảnh ngay cả tại vùng con vật này che khuất con vật kia, còn các mô hình đa phương thức thị giác–ngôn ngữ mô tả trực tiếp bố cục của chúng bằng ngôn ngữ tự nhiên.

<!--en:ab022012-->
#### Tìm kiếm, xếp hạng và gợi ý

<!--en:d6f582f0-->
Trong tìm kiếm và truy hồi, mục tiêu là chấm điểm các ứng viên đối chiếu với câu truy vấn rồi trả về những mục liên quan nhất ở đầu danh sách, dù là xếp hạng trang web hay truy hồi các đoạn tham khảo từ kho tài liệu để mô hình ngôn ngữ có cơ sở xác thực câu trả lời[\ (:numref:`chap_lm_encoders`)]{.content-visible when-profile="staging"}. *Hệ thống gợi ý* bổ sung thêm yếu tố *cá nhân hóa*: ghép nối hàng triệu bộ phim, bài hát hoặc sản phẩm với thị hiếu riêng của từng người bằng cả phản hồi tường minh (điểm đánh giá sao) lẫn tín hiệu ngầm (lượt nhấp chuột, thời lượng xem, bài hát bị bỏ qua).

<!--en:addcbf98-->
Những hệ thống gợi ý dự đoán ngây thơ ẩn chứa nhiều cạm bẫy tinh vi. Phản hồi bị *kiểm duyệt thiếu*, bởi người dùng chấm điểm những bộ phim họ cực kỳ yêu thích hoặc cực kỳ ghét thường xuyên hơn hẳn những bộ phim tầm thường. Tệ hơn nữa, các gợi ý sau khi triển khai lại làm thay đổi chính những gì người dùng nhìn thấy tiếp theo, tạo ra *vòng lặp phản hồi* trong đó các mặt hàng phổ biến tích lũy thêm lượt nhấp đơn giản vì chúng được hiển thị, rồi chính điều ấy lại khiến mô hình tái huấn luyện đẩy mạnh chúng hơn nữa.

<!--en:ba4ada25-->
#### Học chuỗi

<!--en:13f22608-->
Hồi quy và phân loại ảnh xem các đầu vào liên tiếp là độc lập với nhau: chấm điểm xong một ví dụ là mô hình quên ngay ví dụ đó. Thế nhưng tiếng nói, văn bản, video và luồng chỉ số sinh tồn tại khoa hồi sức tích cực lại là *các chuỗi có độ dài thay đổi* mà ý nghĩa nằm ở trật tự thời gian và ngữ cảnh tầm xa. Các bài toán *chuỗi sang chuỗi* ánh xạ một chuỗi đầu vào thành một chuỗi đầu ra có độ dài và cách gióng hàng có thể khác biệt sâu sắc:

<!--en:6ca186f5-->
* **Nhận dạng và tổng hợp tiếng nói tự động.** Một câu nói (:numref:`fig_speech`) trải dài hàng chục nghìn mẫu âm thanh mỗi giây chỉ để biểu đạt vài ký tự văn bản, hoàn toàn không có sự tương ứng một–một giữa mẫu âm thanh và chữ cái; bài toán chuyển văn bản thành tiếng nói thực hiện ánh xạ theo chiều ngược lại.

<!--en:154c83e4-->
![Một bản ghi âm và phần lời phiên âm của nó, được lấy mẫu 44 100 lần mỗi giây giống như trên đĩa CD. Mỗi từ được nói ra trải dài qua hàng nghìn mẫu biên độ, do đó không có sự tương ứng một–một giữa đầu vào và đầu ra.](../img/intro-speech.svg)

<!--en:68973f62-->
* **Dịch máy và các tác vụ ngôn ngữ.** Dịch thuật giữa các ngôn ngữ sắp xếp lại mệnh đề một cách phi đơn điệu. Chẳng hạn, tiếng Đức nổi tiếng với quy tắc đặt động từ ở cuối mệnh đề:

<!--en:fcf027e4-->
Trong khi một thập kỷ trước phiên âm tiếng nói, dịch máy, tóm tắt văn bản và hội thoại mỗi bài toán đều đòi hỏi một dây chuyền thiết kế riêng, thì các kiến trúc chuỗi hiện đại (:numref:`chap_rnn` đến :numref:`chap_modern_rnn`) cho phép một mô hình tiền huấn luyện duy nhất đảm nhận tất cả các tác vụ đó.

<!--en:ea7fbd91-->
### Học không giám sát và tự giám sát

<!--en:2eca5a1a-->
Nhãn do con người chú thích vừa đắt đỏ vừa gắn chặt với từng tác vụ cụ thể; ngược lại, văn bản thô, hình ảnh, âm thanh và số liệu đo đạc khoa học lại vô cùng dồi dào. *Học không giám sát* đặt câu hỏi ta có thể trích xuất cấu trúc gì chỉ từ dữ liệu không nhãn:

<!--en:cd243ed4-->
* **Phân cụm và ước lượng không gian con:** gom nhóm ảnh chụp hoặc hành vi khách hàng thành các cụm gắn kết mà không cần danh mục định sẵn, hoặc tìm các tọa độ ít chiều (*phân tích thành phần chính* và đa tạp phi tuyến) nắm bắt những bậc tự do cốt yếu của quan sát nhiều chiều.

<!--en:42c30caf-->
* **Học biểu diễn:** nhúng các ký hiệu rời rạc hoặc đối tượng đa phương thức vào không gian Euclid sao cho các quan hệ ngữ nghĩa trở thành quan hệ hình học, được minh họa kinh điển qua phép loại suy vector như `"Rome"` $-$ `"Italy"` $+$ `"France"` $\approx$ `"Paris"`.

<!--en:0a544d15-->
* **Mô hình hóa sinh:** trong khi mô hình *phân biệt* ánh xạ dữ liệu nhiều chiều sang một nhãn (đưa ảnh vào, xuất `"cat"` ra), mô hình *sinh* học phân phối dữ liệu đủ tốt để tổng hợp nên những mẫu mới chân thực (:numref:`fig_discriminative_generative`). Tiếp nối các đột phá ban đầu với *bộ tự mã hóa biến phân* :cite:`Kingma.Welling.2014,rezende2014stochastic`, *mạng đối kháng sinh* :cite:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` và *dòng chuẩn hóa* :cite:`dinh2014nice,dinh2017density`, các mô hình *khuếch tán* và khớp dòng :cite:`sohl2015deep,song2019generative,ho2020denoising,song2021score` ngày nay tạo ra hình ảnh, âm thanh, video độ phân giải cao cùng cấu trúc phân tử bằng cách học biến đổi nhiễu ngẫu nhiên từng bước một thành dữ liệu có cấu trúc.

<!--en:012ecf64-->
![Mô hình phân biệt ánh xạ dữ liệu sang nhãn; mô hình sinh ánh xạ bản mô tả sang dữ liệu.](../img/intro-generative.svg)

<!--en:33fede0b-->
Có tầm ảnh hưởng sâu rộng hơn cả là *học tự giám sát*, phương pháp tự tạo ra mục tiêu giám sát trực tiếp từ dữ liệu không nhãn: dự đoán token tiếp theo trong văn bản web, điền vào các từ bị che :cite:`Devlin.Chang.Lee.ea.2018` hoặc tái tạo các mảnh ảnh bị che khuất :cite:`he2022masked`. Dự đoán mọi token kế tiếp trên hàng nghìn tỷ từ buộc một mạng duy nhất phải nội tâm hóa cú pháp, tri thức thế giới, cấu trúc mã nguồn và các khuôn mẫu suy luận mà không cần lấy một nhãn thủ công nào. Huấn luyện một *mô hình nền* đa dụng như vậy một lần được gọi là *tiền huấn luyện*; thích nghi nó sau đó thông qua *tinh chỉnh* có giám sát, gióng hàng theo thị hiếu con người và cấp quyền truy cập công cụ sẽ biến một mạng khung xương tiền huấn luyện thành bộ phân loại, trợ lý ảo hoặc tác nhân lập trình tự chủ (:numref:`fig_pretrain_adapt`).

<!--en:ed1bdfea-->
![Tiền huấn luyện một lần, thích nghi nhiều lần. Một mô hình duy nhất được tiền huấn luyện trên văn bản web bằng cách dự đoán token tiếp theo mà không cần nhãn. Tinh chỉnh trên các ví dụ có nhãn, học từ thị hiếu con người và quyền sử dụng công cụ sẽ biến mô hình nền thu được thành bộ phân loại, trợ lý hoặc tác nhân.](../img/intro-pretrain-adapt.svg)

<!--en:000d2863-->
### Tương tác với môi trường

<!--en:d74bea3c-->
Tiền huấn luyện có giám sát và tự giám sát vận hành *ngoại tuyến*: dữ liệu được thu thập một lần từ thế giới bên ngoài rồi quá trình học diễn ra bên trong một căn phòng khép kín (:numref:`fig_data_collection`).

<!--en:93f15e40-->
![Thu thập dữ liệu từ môi trường cho bài toán học có giám sát.](../img/data-collection.svg)

<!--en:7f91dc0a-->
Thế nhưng một khi mô hình được triển khai ra thế giới thực, sự tách biệt gọn gàng ấy lập tức sụp đổ. Môi trường tự nhiên biến đổi theo thời gian, đồng thời đối thủ hoặc người dùng cũng phản ứng lại với chính mô hình. Kẻ phát tán thư rác cố tình soạn thông điệp để lách qua bộ lọc thư rác của ngày hôm qua, tạo ra *dịch chuyển phân phối* giữa dữ liệu huấn luyện và dữ liệu lúc triển khai.

<!--en:9debc782-->
### Học tăng cường và tác nhân

<!--en:7f5906fd-->
Khi hệ thống phải lựa chọn các *hành động* mà hệ quả của chúng làm thay đổi trạng thái tương lai của thế giới, ta bước vào lãnh địa *học tăng cường* (:numref:`fig_rl-environment`). Tại mỗi bước, một *tác nhân* nhận một *quan sát*, chọn một *hành động* theo *chính sách* của mình và nhận về một *phần thưởng* vô hướng trong lúc môi trường chuyển sang trạng thái mới.

<!--en:0ead0ea0-->
![Sự tương tác giữa học tăng cường và môi trường.](../img/rl-environment.svg)

<!--en:a32a08ed-->
Học tăng cường sâu lần đầu chinh phục trí tưởng tượng của công chúng khi làm chủ các trò chơi Atari trực tiếp từ điểm ảnh :cite:`mnih2015human` và đánh bại nhà vô địch cờ vây thế giới của loài người :cite:`Silver.Huang.Maddison.ea.2016`. Ngày nay nó còn nằm ở trung tâm của giai đoạn hậu huấn luyện các mô hình ngôn ngữ: những câu trả lời ứng viên được chấm điểm bởi các mô hình thị hiếu con người học được :cite:`Christiano.Leike.Brown.ea.2017,ouyang2022training` hoặc bởi các bộ kiểm chứng tự động chạy kiểm thử đơn vị hay kiểm tra lời giải chứng minh toán học :cite:`DeepSeekAI.2025`. Khi được trang bị thêm các *công cụ* bên ngoài (chạy lệnh hệ thống, đọc tệp tin, truy vấn máy tìm kiếm) trong vòng lặp quan sát–hành động nhiều lượt, mô hình ngôn ngữ trở thành một *tác nhân* tự chủ[\ (:numref:`chap_lm_agents`)]{.content-visible when-profile="staging"}.

<!--en:00bf9ce3-->
Học tăng cường đối mặt với ba thách thức không xuất hiện trong học có giám sát tiêu chuẩn: *phân bổ công trạng* (khi một ván cờ vua kết thúc bằng thắng hoặc thua sau 60 nước đi, nước đi nào trước đó xứng đáng được ghi công hay chịu trách nhiệm?), *quan sát từng phần* (các quan sát có thể che khuất nhiều khía cạnh của trạng thái thế giới thực) và sự giằng co giữa *khai thác* (thu phần thưởng từ chiến lược tốt nhất đã biết) với *khám phá* (thử những hành động lạ có khả năng mang lại kết quả tốt hơn). Các trường hợp riêng hữu ích xuất hiện khi quan sát được toàn bộ trạng thái (*quá trình quyết định Markov*), khi hành động không làm thay đổi trạng thái tương lai (*bài toán tay máy đánh bạc theo ngữ cảnh*) hoặc khi hoàn toàn không có trạng thái nào (*bài toán tay máy đánh bạc nhiều tay*).

<!--en:44c050db-->
## Con đường dẫn tới học sâu

<!--en:ddfa0db6-->
Dù các kiến trúc hiện đại mới ra đời gần đây, khát vọng toán học muốn học từ dữ liệu nhiễu đã ăn sâu trong lịch sử khoa học: giải tích xác suất của Bernoulli, phương pháp bình phương tối thiểu của Legendre và Gauss :cite:`Legendre.1805`, lý thuyết thông tin của Shannon, cách đặt vấn đề năm 1950 của Turing về trí tuệ máy :cite:`Turing.1950` và giả thuyết của Hebb về củng cố khớp thần kinh :cite:`Hebb.1949`. Lấy cảm hứng khái quát từ các mạch sinh học :cite:`McCulloch.Pitts.1943`, những *mạng nơ-ron* sơ khai đã đặt nền móng cho hai trụ cột bền vững: xen kẽ các phép biến đổi tuyến tính với các hàm phi tuyến theo từng phần tử qua nhiều *tầng* xếp chồng, và lấy vi phân toàn bộ chồng tầng đó đầu cuối bằng quy tắc dây chuyền, được gọi là *lan truyền ngược* :cite:`Rumelhart.Hinton.Williams.ea.1988`.

<!--en:cf1c96dc-->
Thế nhưng trong khoảng từ năm 1995 đến năm 2005, mạng nơ-ron phần lớn đã thất thế trước các phương pháp hạt nhân, cây quyết định và mô hình đồ thị, vốn cung cấp các đảm bảo lý thuyết chặt chẽ hơn và huấn luyện đáng tin cậy trên các tập dữ liệu nhỏ (bộ dữ liệu 150 bông hoa diên vĩ Iris năm 1936 của Fisher vẫn xuất hiện đều đặn trong các bài báo, còn 60 000 chữ số MNIST đã được xem là "lớn"). Điều đảo ngược phán quyết ấy là sự bùng nổ dữ liệu số kéo dài nhiều thập kỷ từ mạng Web cùng các cảm biến giá rẻ, song hành với năng lực tính toán song song trên các bộ xử lý đồ họa GPU vốn được chế tạo cho trò chơi điện tử (:numref:`tab_intro_decade`). Vì tốc độ tính toán tăng nhanh hơn rất nhiều so với băng thông hay dung lượng bộ nhớ, các mạng nơ-ron giàu tham số được huấn luyện qua nhiều lượt duyệt SGD theo minibatch đã khớp đúng điểm tối ưu của phần cứng, làm hồi sinh những ý tưởng cốt lõi từ mạng tích chập :cite:`LeCun.Bottou.Bengio.ea.1998`, mạng hồi tiếp có cổng :cite:`Hochreiter.Schmidhuber.1997` và học Q :cite:`Watkins.Dayan.1992` ở quy mô lớn hơn gấp bội.

<!--en:f067db93-->
:Các tập dữ liệu, những mô hình lớn nhất được huấn luyện trên chúng và lượng tính toán tiêu tốn cho một lần chạy huấn luyện theo bậc độ lớn. Kích thước tập dữ liệu được tính theo số mẫu (bông hoa, chữ số, bức ảnh) hoặc số token.

<!--en:fcb90698-->
|Năm|Tập dữ liệu|Mô hình lớn nhất được huấn luyện (tham số)|Lượng tính toán mỗi lần huấn luyện (phép toán dấu phẩy động)|

<!--en:08c499e6-->
|1970|Iris, $10^2$ bông hoa|$10^1$|$10^5$|

<!--en:5c703224-->
|1998|MNIST, $10^5$ chữ số viết tay|$10^5$|$10^{13}$|

<!--en:f280313d-->
|2012|ImageNet, $10^6$ ảnh có nhãn|$10^8$|$10^{18}$|

<!--en:f9bbba85-->
|2020|Văn bản web, $10^{11}$ token|$10^{11}$|$10^{23}$|

<!--en:6470e9b6-->
|2025|Văn bản web, $10^{13}$ token|$10^{12}$|$10^{26}$|

<!--en:e62ce758-->
Chỉ riêng quy mô thô thôi là chưa đủ; hàng loạt đột phá về thuật toán và hệ thống đã mở khóa học sâu hiện đại:

<!--en:b8f6c47f-->
* **Phân cấp thị giác đầu cuối.** Năm 2012 chứng kiến AlexNet, một mạng tích chập tám tầng được huấn luyện trên hai GPU chơi game, kéo tỷ lệ lỗi top-5 trên ImageNet từ khoảng $26\%$ xuống còn $15\%$ :cite:`Krizhevsky.Sutskever.Hinton.2012` (và chẳng bao lâu sau được đẩy xuống dưới $3\%$ :cite:`Hu.Shen.Sun.2018`). Các bộ lọc học trực tiếp trên điểm ảnh đã vượt qua hàng thập kỷ dây chuyền thị giác chế tác thủ công, nhờ sự hỗ trợ của những kỹ thuật điều chuẩn như *dropout* :cite:`Bishop.1995,Srivastava.Hinton.Krizhevsky.ea.2014`.

<!--en:35007a73-->
* **Cơ chế chú ý và Transformer.** *Cơ chế chú ý* :cite:`Bahdanau.Cho.Bengio.2014` giải phóng các mô hình chuỗi khỏi việc phải nhồi nhét đầu vào dài tùy ý vào một vector kích thước cố định duy nhất, thay vào đó hoạt động như phép tra cứu theo nội dung có thể học được. Được xây dựng thuần túy xoay quanh cơ chế chú ý, kiến trúc *Transformer* :cite:`Vaswani.Shazeer.Parmar.ea.2017` đã thống nhất việc mô hình hóa trên khắp ngôn ngữ :cite:`Devlin.Chang.Lee.ea.2018,brown2020language`, thị giác :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021,liu2021swin`, tiếng nói :cite:`gulati2020conformer` và ra quyết định :cite:`chen2021decision`.

<!--en:883d4d1b-->
* **Mô hình nền tảng, gióng hàng và suy luận.** Tiền huấn luyện dự đoán token tiếp theo trên các kho ngữ liệu quy mô web :cite:`brown2020language,hoffmann2022training`, nối tiếp bởi bước gióng hàng theo thị hiếu :cite:`Christiano.Leike.Brown.ea.2017,ouyang2022training` cùng học tăng cường đối chiếu với các bộ kiểm chứng mã nguồn và toán học :cite:`DeepSeekAI.2025`, đã biến các mô hình ngôn ngữ thành trợ lý đa dụng và tác nhân suy luận nhiều bước.

<!--en:bad8b7bc-->
* **Tổng hợp sinh sâu.** Huấn luyện đối kháng :cite:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` và khử nhiễu lặp thông qua *các mô hình khuếch tán* :cite:`sohl2015deep,ho2020denoising,song2021score` đã biến việc tổng hợp hình ảnh, âm thanh và video chân thực như ảnh chụp từ mô tả văn bản thành công việc thường nhật :cite:`Rombach.Blattmann.Lorenz.ea.2022,ramesh2022hierarchical,saharia2022photorealistic`.

<!--en:d90bc2f3-->
* **Hệ thống phân tán và framework mở.** Các thuật toán huấn luyện phân tán ngày nay điều phối hàng nghìn bộ tăng tốc trong cùng một lần chạy, trong khi những framework mệnh lệnh mang phong cách NumPy tích hợp vi phân tự động và biên dịch tối ưu (PyTorch, JAX và TensorFlow) đã rút gọn một bài tập nghiên cứu sinh tiến sĩ kéo dài cả tuần tại Đại học Carnegie Mellon vào năm 2014 xuống chỉ còn khoảng nửa tá dòng mã Python dễ đọc.

<!--en:1aadffc1-->
## Bản chất của học sâu

<!--en:c71bd424-->
Điều suy cho cùng tách biệt học sâu khỏi các dây chuyền cổ điển chính là *học biểu diễn đầu cuối*. Trước năm 2012 thì học máy ứng dụng trong thị giác hay tiếng nói đồng nghĩa với việc dành hàng năm trời chế tác thủ công các bộ trích xuất đặc trưng chuyên biệt cho từng miền, chẳng hạn bộ phát hiện biên Canny :cite:`Canny.1987` hay bộ mô tả SIFT :cite:`Lowe.2004`, rồi đưa đầu ra cố định của chúng vào một bộ phân loại nông. Học sâu thay thế toàn bộ dây chuyền ấy bằng các tầng khả vi được tinh chỉnh đồng thời hướng tới mục tiêu cuối cùng. Việc loại bỏ khâu thiết kế đặc trưng gắn chặt với miền bài toán cũng xóa nhòa những bức tường ngăn cách giữa các lĩnh vực: các biến thể của cùng những kiến trúc cốt lõi nay vừa dịch tiếng nói :cite:`Xiong.Wu.Alleva.ea.2018`, vừa dự báo thời tiết toàn cầu mười ngày chỉ trong vài giây, vừa dự đoán cấu trúc ba chiều cho hơn hai trăm triệu phân tử protein đã được lập danh mục, một đột phá được vinh danh bằng một nửa Giải Nobel Hóa học năm 2024.

<!--en:95e8fd9f-->
Ấn tượng không kém là *quy luật mở rộng quy mô có thể dự đoán* (:numref:`fig_scaling_schematic`). Khi kích thước mô hình, kích thước tập dữ liệu và lượng tính toán huấn luyện cùng tăng lên đồng bộ, mất mát entropy chéo bám theo một đường biên hàm lũy thừa trơn tru trên hệ trục logarit :cite:`kaplan2020scaling,hoffmann2022training`. Việc mở rộng quy mô đã trở thành một ngành kỹ thuật định lượng thay vì mò mẫm trong bóng tối, minh họa rõ nét điều mà Rich Sutton (2019) gọi là *bài học cay đắng*: các phương pháp học và tìm kiếm tổng quát mở rộng tốt theo năng lực tính toán luôn vượt qua những hướng tiếp cận xây dựng dựa trên quy tắc kinh nghiệm viết tay của con người. Dĩ nhiên quy mô không tự thiết kế chính nó; việc kiến tạo những kiến trúc sử dụng hiệu quả bộ nhớ cùng năng lực tính toán, cũng như các hàm mục tiêu khơi gợi được hành vi đáng tin cậy, chính là động lực cho các phần Chủ đề nâng cao và Mô hình ngôn ngữ của cuốn sách này.

<!--en:93f9240c-->
![Sơ đồ minh họa quy luật mở rộng quy mô. Đồ thị mất mát theo lượng tính toán huấn luyện trên hệ trục logarit đối với các mô hình có kích thước tăng dần; mỗi mô hình đều đi ngang dần khi bão hòa, còn đường bao của cả họ, tức mô hình tốt nhất ứng với từng mức ngân sách, tạo thành một đường thẳng. Hai trục chỉ ghi các lũy thừa của mười vì đây là hình phác thảo; các đường cong đo thực tế nằm trong :numref:`sec_scaling-laws`.](../img/intro-scaling.svg)

<!--en:b1396687-->
Dẫu vậy, triển khai trong thế giới thực vẫn luôn đòi hỏi sự khiêm nhường. Ngay cả khi xe tự hành đã vận hành thương mại tại một số thành phố, khả năng tự hành hoàn toàn ở mọi nơi vẫn rất gian nan vì *phần đuôi dài*: những tình huống giao thông hiếm gặp cỡ một phần triệu không hề có tiền lệ gần gũi trong nhật ký huấn luyện. Rộng hơn, các hệ thống AI không phải phép màu và cũng chẳng phải thực thể chớm có tri giác; chúng là những mô hình thống kê tối ưu hóa các hàm mục tiêu do con người lựa chọn trên tập dữ liệu hữu hạn do con người thu thập. Khi mô hình xét duyệt khoản vay, hỗ trợ bác sĩ lâm sàng hay tự động hóa công việc trí óc thường ngày, những câu hỏi thực sự quan trọng đều rất cụ thể: *ai là người chọn hàm mục tiêu, dữ liệu huấn luyện đã bao phủ những gì, và hệ thống ứng xử ra sao khi nhận một đầu vào nằm ngoài kinh nghiệm của nó?*

<!--en:00317141-->
Ngay từ thuở ban đầu, tiến bộ trong học sâu đã được thúc đẩy mạnh mẽ bởi văn hóa chia sẻ mở: công bố kiến trúc, phát hành thư viện mã nguồn mở cùng trọng số mô hình, và giúp mã nguồn tái lập kết quả dễ dàng tiếp cận xuyên qua ranh giới giữa học thuật và công nghiệp. Chính trên tinh thần ấy, mọi chương của cuốn sách này đều kết hợp trực tiếp nền tảng toán học với các notebook chạy được ngay. Hãy cùng bắt đầu.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:0fb64fe8-->
Học máy xây dựng những chương trình có hành vi tự cải thiện thông qua dữ liệu và sự tương tác thay vì dựa trên các quy tắc viết tay. Mọi cách phát biểu bài toán đều kết hợp bốn thành phần: dữ liệu, mô hình có tham số, hàm mục tiêu (mất mát) và thuật toán tối ưu hóa (hầu như luôn là một biến thể theo minibatch của hạ gradient ngẫu nhiên), được đánh giá trên dữ liệu tách riêng nhằm kiểm tra khả năng khái quát hóa. Trải khắp học có giám sát (hồi quy, phân loại, nhận thức không gian có cấu trúc, xếp hạng và biến đổi chuỗi), tiền huấn luyện không giám sát và tự giám sát, mô hình hóa sinh cùng học tăng cường, học sâu nổi bật nhờ khả năng học các biểu diễn nhiều tầng *đầu cuối* trực tiếp từ đầu vào thô. Được tiếp sức bởi các tập dữ liệu quy mô web, tính toán song song trên GPU, quy luật mở rộng quy mô có thể dự đoán và các framework vi phân tự động mã nguồn mở, một tập kiến trúc thống nhất ngày nay đang vận hành AI hiện đại trên khắp ngôn ngữ, thị giác, khoa học và tác nhân tự chủ.

<!--en:2294243a-->
## Bài tập

<!--en:f0b0f7cd-->
1. **Quy tắc so với học từ dữ liệu.** Những đoạn mã nào bạn đang viết hiện nay có thể được "học", tức là được cải thiện bằng cách học và tự động xác định các lựa chọn thiết kế bên trong mã nguồn của bạn? Mã nguồn của bạn có chứa các lựa chọn thiết kế theo quy tắc kinh nghiệm (chẳng hạn một ngưỡng tinh chỉnh tay hoặc quy tắc ưu tiên) hay không?
    1. Hãy phát biểu một quyết định như vậy dưới dạng ánh xạ từ đầu vào sang đầu ra, đồng thời mô tả một đầu vào khiến quy tắc kinh nghiệm đó thất bại.
    1. Bạn có thể thu thập dữ liệu và nhãn nào để học hành vi mong muốn thay cho quy tắc ấy, bạn sẽ cực tiểu hóa hàm mục tiêu nào trong lúc huấn luyện, và bạn sẽ đánh giá mô hình học được so với quy tắc kinh nghiệm bằng cách nào?

<!--en:65eafc15-->
1. **Phát biểu bài toán.** Hãy xếp mỗi tác vụ dưới đây vào một trong các dạng bài toán của chương này (*hồi quy*, *phân loại*, *phân loại đa nhãn*, *phát hiện vật thể*, *học chuỗi sang chuỗi*, *phân cụm* hoặc *học tăng cường*), đồng thời cho biết mô hình học từ nhãn, từ phần thưởng hay không từ cái nào trong hai:
    1. Ước lượng giá bán lại của một chiếc ô tô cũ dựa trên tuổi xe, số quãng đường đã đi và dòng xe.
    1. Vẽ khung bao và nhãn hạng mục quanh mọi biển báo giao thông trong một khung hình camera hành trình.
    1. Gán cho mỗi email hỗ trợ gửi đến tất cả các mảng sản phẩm liên quan lấy từ một danh sách cố định.
    1. Viết bản tóm tắt dài một đoạn văn cho một bài báo tin tức.
    1. Gom nhóm các gen theo khuôn mẫu biểu hiện của chúng qua nhiều thí nghiệm khi chưa có nhóm nào được định nghĩa trước.
    1. Điều chỉnh hệ thống sưởi của tòa nhà cứ mỗi mười phút một lần nhằm giảm tiêu thụ năng lượng mà vẫn giữ phòng ốc dễ chịu, chỉ học từ số đo điện năng và phản ánh về mức độ thoải mái xuất hiện sau mỗi lần điều chỉnh.

<!--en:b8824945-->
1. **Ngưỡng quyết định.** Một bộ phân loại xuất ra xác suất $p$ cho biết cây nấm là nấm độc tử thần. Ăn phải nấm độc tử thần chịu mức mất mát $L > 0$, còn vứt bỏ một cây nấm ăn được chịu mức mất mát $1$. Ăn nấm ăn được và vứt bỏ nấm độc tử thần không chịu mất mát nào.
    1. Hãy suy dẫn ngưỡng của $p$ theo hàm của $L$ mà khi vượt trên ngưỡng đó thì việc vứt bỏ cây nấm có mất mát kỳ vọng thấp hơn việc ăn nó.
    1. Hãy tính ngưỡng này khi $L = 1$ và khi $L = 1000$, rồi so sánh từng ngưỡng với quy tắc chỉ đơn thuần chọn lớp có xác suất cao hơn.

<!--en:2ae58ead-->
1. **Thuật toán, dữ liệu và tính toán.** Sử dụng :numref:`tab_intro_decade`, trong đó $n$ là kích thước tập dữ liệu (số mẫu hoặc số token), $p$ là số lượng tham số của mô hình lớn nhất và $c$ là lượng tính toán của một lần chạy huấn luyện tính bằng số phép toán dấu phẩy động:
    1. Với mỗi hàng, hãy tính số tham số trên mỗi điểm dữ liệu $p/n$ cùng lượng tính toán trên mỗi tham số $c/p$, rồi mô tả cách các tỷ số này tiến hóa từ năm 1970 đến năm 2025.
    1. Một mô hình transformer kết nối đầy đủ xử lý mỗi token một lần tiêu tốn xấp xỉ $6p$ phép toán cho mỗi token ($2p$ ở lượt lan truyền xuôi và $4p$ ở lượt lan truyền ngược), tức khoảng $6pn$ phép toán cho mỗi lượt duyệt qua tập dữ liệu. Hãy đối chiếu ước tính này với hai hàng năm 2020 và năm 2025, đồng thời giải thích vì sao nó ước tính thấp hơn thực tế tới vài bậc độ lớn ở hàng ImageNet năm 2012 (một mạng tích chập được huấn luyện qua khoảng 90 lượt duyệt ảnh).
    1. Một phương pháp so sánh mọi cặp ví dụ huấn luyện (như các phương pháp hạt nhân chính xác vẫn làm) phải lưu trữ ma trận cỡ $n \times n$ và đòi hỏi số phép toán cỡ $n^2$. Với mỗi hàng, hãy tính dung lượng bộ nhớ cần thiết để lưu trữ ma trận cỡ $n \times n$ ở mức 4 byte cho mỗi phần tử, tìm hàng đầu tiên mà ma trận đó không còn chứa vừa trong một terabyte ($10^{12}$ byte), và giải thích vì sao những xu hướng này lại ưu ái mạng nơ-ron sâu.

<!--en:e37e9ae4-->
1. **Huấn luyện đầu cuối.** Xét một hệ thống hỗ trợ lái xe gồm ba chặng: một mạng nhận thức được huấn luyện để gán nhãn từng điểm ảnh camera là phương tiện, người đi bộ hoặc nền (được chấm điểm bằng tỷ lệ điểm ảnh gán nhãn sai), theo sau là bộ lập kế hoạch chuyển động và bộ điều khiển tinh chỉnh thủ công.
    1. Hãy mô tả một lỗi gán nhãn điểm ảnh của mạng nhận thức hầu như không làm thay đổi tổng tỷ lệ điểm ảnh bị gán nhãn sai nhưng lại khiến bộ lập kế hoạch chọn một quỹ đạo nguy hiểm.
    1. Nếu bộ lập kế hoạch và bộ điều khiển cũng là các mạng nơ-ron được huấn luyện đồng thời đầu cuối cùng với mạng nhận thức, ta sẽ cần dữ liệu cùng hàm mục tiêu đơn lẻ nào, và vì sao các kỹ sư vẫn có thể ưu tiên giữ lại các chặng phân tách theo mô-đun?

<!--en:5d56df07-->
1. **Dự đoán token tiếp theo và tiền huấn luyện.** Xét một mô hình ngôn ngữ có bộ từ vựng gồm $100{,}000$ token được tiền huấn luyện trên văn bản web.
    1. Hãy nêu dạng bài toán, đầu vào, đầu ra và hàm mất mát theo thuật ngữ của chương này, đồng thời giải thích vì sao quá trình đó không cần gán nhãn thủ công.
    1. Hãy nêu một tác vụ mà mô hình có thể thực hiện ngay sau bước tiền huấn luyện, và một tác vụ đòi hỏi phải tinh chỉnh hoặc gióng hàng theo thị hiếu về sau.

<!--en:7a69672a-->
1. **Vòng lặp phản hồi trong hệ thống gợi ý.** Giả sử một hệ thống gợi ý được huấn luyện trên dữ liệu lượt nhấp của năm ngoái, triển khai trong một năm rồi được tái huấn luyện trên các lượt nhấp thu thập được suốt năm triển khai đó.
    1. Hãy giải thích dữ liệu huấn luyện mới khác với một mẫu không chệch phản ánh thị hiếu người dùng ở điểm nào, đồng thời cho một ví dụ về mặt hàng sẽ bị dữ liệu phóng đại quá mức và một mặt hàng sẽ bị đánh giá thấp dưới mức thực tế.
    1. Hãy đề xuất một thí nghiệm trực tuyến trong năm triển khai để phát hiện và đo lường vòng lặp phản hồi này.

<!--en:50fa08d5-->
[Thảo luận](https://d2l.discourse.group/t/22)
