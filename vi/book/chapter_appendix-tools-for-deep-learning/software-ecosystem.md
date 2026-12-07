<!--en:8265ce9c-->
# Hệ sinh thái

<!--en:e4002bc3-->
Phần lớn các mô hình từ đầu cuốn sách tới giờ đều được huấn luyện từ đầu trên Fashion-MNIST hoặc trên *The Time Machine* để mọi bước đi đều hiện rõ trước mắt bạn. Tuy nhiên, một dự án thực tế hiếm khi bắt đầu như vậy. Nó luôn kế thừa thành quả của người đi trước: một checkpoint tiền huấn luyện, một tập dữ liệu công cộng, hay kho mã nguồn công bố kèm bài báo. Giả sử bạn cần xây dựng mô hình phân loại phiếu yêu cầu hỗ trợ khách hàng cho một công ty nhỏ. Tìm kiếm bộ phân loại văn bản trên Hugging Face Hub trả về hơn một trăm nghìn ứng viên, mỗi mô hình đều có lượt tải về và rất nhiều mô hình đính kèm thẻ mô hình cùng điểm đo chuẩn. Bạn nên thử ứng viên nào trước tiên? Điểm số công bố trên mạng liệu có còn giữ vững trên tập phiếu hỗ trợ của công ty bạn? Và liệu mô hình bạn nạp vào năm sau có còn đúng là mô hình bạn vừa đánh giá hôm nay?

<!--en:8afbf452-->
Đó là những câu hỏi về bằng chứng thực nghiệm và định danh tài nguyên chứ không phải về thuật toán huấn luyện. Để trả lời chúng, ta cần đối xử với các sản phẩm đầu ra bên ngoài theo đúng cách một kỹ sư phần mềm quản lý gói phụ thuộc: tìm chúng ở những kho lưu trữ chuẩn của cộng đồng, đánh giá bằng phép đo trực tiếp trên tác vụ đích thay vì chỉ tin vào bảng xếp hạng, đồng thời ghi chép rõ phiên bản cụ thể đã dùng cùng điều khoản giấy phép đi kèm. Thiếu hồ sơ đó thì không kết quả nào có thể tái lập được. Hơn nữa, một checkpoint tải về với thiện chí hoàn toàn có thể âm thầm thực thi mã độc trên máy bạn nếu không kiểm tra định dạng tệp trước khi nạp. Mục này nối tiếp ngay sau các mục phần cứng bởi việc chọn mô hình và việc chọn cỗ máy luôn ràng buộc chặt chẽ lẫn nhau. Trước hết ta điểm qua nơi tìm kiếm mô hình, tập dữ liệu và bài báo, tiếp đến là cách đọc hiểu các bộ đo chuẩn cùng bảng xếp hạng, một vài kênh thông tin giúp người làm nghề cập nhật thực tiễn, và cuối cùng là cách ghim phiên bản, kiểm tra an toàn và rà soát giấy phép cho mọi tài nguyên tải về.

<!--en:ab206d43-->
## Nguồn mô hình, dữ liệu và bài báo

<!--en:768d2c33-->
### Mô hình

<!--en:fe38dc73-->
Tính đến tháng 11 năm 2026, [Hugging Face Hub](https://huggingface.co/models) lưu trữ hơn ba triệu mô hình công khai. Mỗi mô hình nằm trong một kho Git riêng kèm thẻ mô hình và tích hợp trực tiếp với các thư viện sử dụng xuyên suốt cuốn sách này. Lượt tải cao không đồng nghĩa với độ phù hợp cho bài toán của bạn, vì vậy hãy lọc theo tác vụ, kiểm tra ngày cập nhật cùng số lượt tải và đọc kỹ thẻ mô hình. Bên cạnh Hub còn có một số nguồn bổ trợ quan trọng:

<!--en:b11284eb-->
* [ModelScope](https://modelscope.cn/) – nền tảng lưu trữ của Alibaba – quy tụ mảng lớn hệ sinh thái mô hình mở tiếng Trung với hơn 280 000 mô hình tính đến tháng 11 năm 2026.

<!--en:50c40048-->
* [Kaggle Models](https://www.kaggle.com/models) lưu trữ các bộ trọng số đã tuyển chọn, kết nối thẳng vào hạ tầng thi đấu và notebook của Kaggle (:numref:`sec_hosted_notebooks`).

<!--en:30e9ead0-->
* [Thư viện Ollama](https://ollama.com/library) là danh mục tinh gọn các mô hình đã đóng gói sẵn sàng chạy ngay trên môi trường cục bộ (:numref:`sec_model_serving`).

<!--en:d3a7b0b8-->
* [`timm`](https://huggingface.co/timm) cung cấp bộ sưu tập phong phú các mạng khung sườn thị giác máy tính, còn [Civitai](https://civitai.com/) lưu trữ các checkpoint sinh ảnh và bộ thích nghi LoRA do cộng đồng đóng góp.

<!--en:0194f28a-->
### Tập dữ liệu

<!--en:a63e5321-->
[Hugging Face Datasets](https://huggingface.co/datasets) (hơn một triệu tập dữ liệu công khai tính đến tháng 11 năm 2026) và [Kaggle](https://www.kaggle.com/datasets) đáp ứng hầu hết nhu cầu học có giám sát. Ở quy mô văn bản tiền huấn luyện, phả hệ dữ liệu đi từ kho thu thập thô [Common Crawl](https://commoncrawl.org/) qua nhiều thế hệ lọc tinh chế. [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) chứa 15 nghìn tỷ token ở bản phát hành năm 2024 và vượt 18.5 nghìn tỷ token sau khi các bản cập nhật bổ sung thêm dữ liệu thu thập mới, còn FineWeb2 đa ngữ áp dụng cùng đường ống lọc đó cho hơn 1000 ngôn ngữ. Hiện nay FineWeb đóng vai trò tập cơ sở mở thông dụng cho tiền huấn luyện, kế nhiệm vị trí mà C4 từng nắm giữ sau khi ra mắt cùng mô hình T5 vào năm 2019. Đối với dữ liệu cặp ảnh–văn bản, [DataComp](https://www.datacomp.ai/) cung cấp lựa chọn thay thế cho LAION với trọng tâm đặt vào quy trình xây dựng và đánh giá tập dữ liệu có kiểm soát. Những kho ngữ liệu cũ hoặc dung lượng cực lớn đôi khi chỉ còn phân phối qua [Academic Torrents](https://academictorrents.com/). Dù lấy từ nguồn nào, tập dữ liệu cũng luôn có phiên bản, giấy phép sử dụng và các hạn chế đã ghi nhận không khác gì mô hình. Hãy đọc kỹ tài liệu đi kèm trước khi đưa một tập dữ liệu vào dự án.

<!--en:8e2f2fc8-->
### Bài báo và mã nguồn

<!--en:e2a51fef-->
Các công trình nghiên cứu mới xuất hiện đầu tiên trên [arXiv](https://arxiv.org/list/cs.LG/recent). [Hugging Face Papers](https://huggingface.co/papers) tuyển chọn trang nhất hằng ngày và liên kết trực tiếp bài báo với kho mã nguồn tương ứng. Trang này tiếp quản vai trò đó sau khi Papers with Code – danh mục tra cứu bài báo kèm mã nguồn và bảng đo chuẩn suốt nhiều năm – đóng cửa vào tháng 7 năm 2025; tên miền cũ nay chuyển hướng về Hugging Face Papers, còn dữ liệu lịch sử được bảo toàn dưới dạng [kho lưu trữ đóng băng](https://github.com/paperswithcode/paperswithcode-data). Sự kiện này là lời nhắc nhở rõ ràng rằng không nên để dự án phụ thuộc cứng vào bất kỳ một trang danh mục bên ngoài duy nhất nào. [Semantic Scholar](https://www.semanticscholar.org/) và [alphaXiv](https://www.alphaxiv.org/) hỗ trợ rất tốt cho việc tìm kiếm tài liệu trích dẫn và thảo luận học thuật. Mã nguồn công bố thường đặt trên GitHub, nơi lịch sử báo lỗi (issue), các commit gần đây và báo cáo tái lập độc lập từ cộng đồng là những bằng chứng thực tế quý giá nằm ngoài bản thân bài báo.

<!--en:6e3024d2-->
## Bộ đo chuẩn và bảng xếp hạng

<!--en:91ca44af-->
Một bảng xếp hạng sắp thứ tự các mô hình theo một phép đo nhất định, trong khi dự án của bạn lại cần mô hình làm tốt trên một phép đo khác – chính là tác vụ thực tế của bạn. Hơn nữa, mọi bộ đo chuẩn tĩnh đều già cỗi dần theo thời gian: hoặc các mô hình chạm trần bão hòa, hoặc câu hỏi kiểm tra bị rò rỉ vào tập dữ liệu huấn luyện. Hai sự kiện khai tử bộ đo chuẩn gần đây minh chứng rõ cho cả hai hiện tượng đó. Bảng xếp hạng Open LLM Leaderboard – từng chấm các bộ đo cố định trên hơn mười nghìn mô hình mở – đã phải thay toàn bộ bài đo vào năm 2024 sau khi các mô hình chạm trần bão hòa rồi chính thức ngừng hoạt động vào năm 2025. Đến tháng 2 năm 2026, OpenAI ngừng báo cáo điểm trên SWE-bench Verified (tập các vấn đề GitHub có thật dành cho tác nhân lập trình) với lý do ô nhiễm dữ liệu và nhiều bài kiểm thử bác bỏ cả những bản sửa lỗi đúng, đồng thời khuyến nghị chuyển sang bộ [SWE-bench Pro](https://labs.scale.com/leaderboard/swe_bench_pro) khó hơn. Bởi vậy, việc lựa chọn mô hình cần phối hợp nhiều nguồn bằng chứng bổ trợ lẫn nhau:

<!--en:d3bacae0-->
* [Arena](https://arena.ai/) – trước đây là LMArena và Chatbot Arena – xếp hạng mô hình qua bình chọn mù từng cặp của người dùng thật. Bảng này đo thị hiếu trung bình của người truy cập trang web, điều có thể khác xa yêu cầu khắt khe của tác vụ đích.

<!--en:42dca9b9-->
* [LiveBench](https://livebench.ai/) hạn chế ô nhiễm dữ liệu bằng cách phát hành câu hỏi mới định kỳ và giữ kín bộ đề mới nhất.

<!--en:d1744061-->
* Các bộ đo theo từng năng lực chuyên biệt như [SWE-bench](https://www.swebench.com/) cho tác nhân lập trình đi theo mô thức mỗi năng lực một thước đo riêng; toán học, ngữ cảnh dài và độ an toàn đều có bộ đo chuyên trách.

<!--en:9c20ed5c-->
* [Artificial Analysis](https://artificialanalysis.ai/) đo lường đồng thời chất lượng, giá thành và độ trễ xuyên suốt các mô hình cùng nhà cung cấp API.

<!--en:6a48e4e7-->
* [Bảng xếp hạng OpenRouter](https://openrouter.ai/rankings) sắp thứ tự mô hình theo tổng lượng token thực tế mà khách hàng trả tiền gửi tới – một thước đo sở thích bộc lộ qua hành vi thực dùng, đặc biệt giàu thông tin ở những chỗ nó đi ngược lại thứ hạng trên các bảng đo chất lượng thuần túy.

<!--en:84a5c2af-->
Sau khi lọc ra một danh sách rút gọn, hãy tự xây dựng một tập đánh giá nhỏ trích từ đúng tác vụ đích rồi chạy thử từng ứng viên trên đó. Trên tác vụ riêng biệt, hai mô hình đứng sát nhau trên bảng xếp hạng công cộng thường cho kết quả chênh lệch lớn hơn nhiều so với khoảng cách điểm chuẩn, thậm chí đảo ngược hẳn thứ tự. Kỷ luật đánh giá rèn luyện xuyên suốt cuốn sách này (tách dữ liệu kiểm tra độc lập, xây dựng đường cơ sở có ý nghĩa, phân tích lỗi chi tiết) áp dụng cho khâu *lựa chọn* mô hình có sẵn cũng nghiêm ngặt hệt như khi tự huấn luyện mô hình mới.

<!--en:461bb693-->
## Kênh cập nhật thông tin

<!--en:6ec61dba-->
Mô hình, bài báo và công cụ mới ra đời mỗi ngày, không ai có thể đọc xuể mọi thông báo. Duy trì một tập nguồn tin nhỏ được chọn lọc kỹ dễ thẩm định hơn nhiều so với thả mình theo dòng tin tức bất tận. Dưới đây là một bộ nguồn thiết thực tính đến tháng 11 năm 2026:

<!--en:c6cd78cc-->
* [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/): cộng đồng chuyên cập nhật các đợt phát hành mô hình trọng số mở, bản lượng tử hóa, số đo phần cứng thực tế và báo cáo kiểm chứng độc lập.

<!--en:66bd6769-->
* Danh sách tuyển chọn hằng ngày trên Hugging Face Papers thay vì bơi trong hàng trăm bản thảo đổ lên arXiv mỗi ngày.

<!--en:288c3869-->
* Theo dõi đều đặn một bản tin chuyên môn như [*The Batch*](https://www.deeplearning.ai/the-batch/) của Andrew Ng, [*Import AI*](https://importai.substack.com/) của Jack Clark hoặc [*Ahead of AI*](https://magazine.sebastianraschka.com/) của Sebastian Raschka.

<!--en:8772f5e3-->
* Chuỗi bài giảng cùng cộng đồng [GPU MODE](https://github.com/gpu-mode/lectures) cho mảng hệ thống và kernel tăng tốc, bên cạnh [cộng đồng EleutherAI](https://www.eleuther.ai/community) cho mảng nghiên cứu mở.

<!--en:2dce62e7-->
Mạng xã hội là nơi các phòng thí nghiệm tung thông báo kết quả mới. Hãy dùng nó như kênh phát hiện tin tức, nhưng khi trích dẫn thì luôn tìm về bài báo gốc hoặc thẻ mô hình chính thức. Phần mở đầu chương này (:numref:`chap_appendix_tools`) đã liệt kê các tài liệu tham khảo chuyên sâu dài hơi.

<!--en:c3787fe1-->
## Quản lý tài nguyên bên ngoài

<!--en:42c34af9-->
### Ghim phiên bản cố định

<!--en:5dde2c97-->
Một mô hình không chỉ có bộ trọng số. Bộ tách token, khâu tiền xử lý, tệp cấu hình, giấy phép và mã phiên bản đều góp phần quyết định liệu kết quả có thể tái lập được hay không (:numref:`fig_tools_model_artifact`).

<!--en:a375b7c0-->
![Một gói tài nguyên mô hình tái sử dụng được kết hợp cấu hình, trọng số, tiền xử lý, tài liệu hướng dẫn và mã phiên bản bất biến.](../img/tools-ecosystem-artifact.svg)

<!--en:45b964ab-->
Mỗi kho trên Hub thực chất là một kho Git, và nhánh `main` sẽ dịch chuyển mỗi khi chủ kho đẩy commit mới lên. Để ngày mai vẫn nạp lại đúng từng tệp của hôm nay, hãy tải theo một mã commit cụ thể:

<!--en:8b3d1c8c-->
Một bản kê khai (manifest) nhỏ gọn giúp ghi nhận tường minh định danh của mô hình. Trong môi trường vận hành thực tế, hãy bổ sung thêm mã băm tệp, phiên bản thư viện và biên bản kết quả đánh giá:

<!--en:72f399f3-->
Nguyên tắc ghim phiên bản này áp dụng y hệt cho các tài nguyên *dẫn xuất*. Một bộ thích nghi LoRA mà thiếu mã phiên bản của mô hình gốc thì chưa hoàn chỉnh, còn một bản chuyển đổi lượng tử hóa (GGUF hoặc AWQ, xem :numref:`sec_model_serving`) thực chất là một tài nguyên mới cần kiểm tra lại độ trung thực số học so với bản gốc. Trường `parent` trong lớp `Artifact` dùng để lưu lại định danh tài nguyên gốc đã sinh ra bản dẫn xuất đó.

<!--en:3800e5b4-->
### Bảo mật và giấy phép

<!--en:0adddbdb-->
Một mô hình tải từ mạng về là đầu vào đi thẳng vào chuỗi cung ứng phần mềm của bạn, kéo theo đầy đủ các vấn đề bảo mật và cấp phép hệt như bất kỳ thư viện bên thứ ba nào:

<!--en:cdae7bcc-->
* Ưu tiên định dạng **safetensors** – khuôn dạng thùng chứa chỉ lưu dữ liệu tensor thuần túy. Các checkpoint kiểu cũ dựa trên pickle có thể thực thi mã tùy ý ngay trong lúc nạp tệp. Dù Hub có quét các mẫu mã độc đã biết trên những tệp này, rủi ro chỉ giảm bớt chứ không biến mất hoàn toàn.

<!--en:99d287cc-->
* Cờ `trust_remote_code=True` cho phép chạy trực tiếp mã Python tải từ kho lưu trữ trên máy của bạn. Hãy đọc kỹ và ghim chặt phiên bản đoạn mã đó, đồng thời chỉ bật cờ này khi kiến trúc mô hình thực sự bắt buộc.

<!--en:22d9c135-->
* Nhãn "mở" bao trùm một phổ giấy phép rất rộng: trọng số cấp phép thoáng theo Apache hoặc MIT, giấy phép giới hạn mục đích sử dụng kèm ngưỡng doanh thu/người dùng thương mại, bản phát hành chỉ dành cho nghiên cứu, và các mô hình có cổng kiểm duyệt yêu cầu từng tài khoản bấm chấp thuận điều khoản. Hãy ghi lại giấy phép tại đúng phiên bản đã ghim, bởi chủ kho hoàn toàn có thể đổi giấy phép giữa các phiên bản.

<!--en:79328723-->
* Trình khách của Hub lưu đệm mọi tệp từng tải về nên thư mục `~/.cache/huggingface` phình lên hàng chục tới hàng trăm gigabyte là chuyện rất thường gặp. Dùng `hf cache ls` để liệt kê bộ nhớ đệm, `hf cache rm` để xóa một kho hoặc phiên bản cụ thể và `hf cache prune` để dọn sạch các phiên bản mồ côi không còn nhánh hay thẻ nào trỏ tới cùng các tệp tải dở dang.

<!--en:cdabafa9-->
Nhờ những thói quen này, một mô hình tìm thấy trên kho công cộng sẽ trở thành gói phụ thuộc mà bạn có thể giải trình, tái lập và kiểm toán rõ ràng. Điều duy nhất chúng chưa giải quyết thay bạn là liệu mô hình đó đã đủ tốt cho bài toán của bạn hay chưa; chỉ phép đo thực nghiệm trên chính dữ liệu của bạn mới trả lời được câu hỏi ấy, và phần bài tập dưới đây sẽ tính cụ thể tập đánh giá phải lớn cỡ nào mới phân định chắc chắn được hai mô hình.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:74114123-->
Mô hình tiền huấn luyện, tập dữ liệu và bài báo nghiên cứu chủ yếu tập trung trên Hugging Face Hub cùng các nền tảng bổ trợ và trên arXiv. Xếp hạng thị hiếu người dùng, bộ đo chuẩn chống ô nhiễm, bộ đo theo từng năng lực chuyên biệt và dữ liệu đối chiếu giá–độ trễ mỗi loại đo một khía cạnh khác nhau, chưa kể các bộ đo chuẩn liên tục bị khai tử khi mô hình bão hòa hoặc học thuộc đề; do đó không một bảng xếp hạng đơn lẻ nào chốt thay quyết định chọn mô hình được. Lựa chọn cuối cùng phải dựa trên tập đánh giá nhỏ trích từ chính tác vụ của bạn kèm thanh sai số thống kê. Hãy đối xử với mọi tài nguyên bên ngoài như một mắt xích trong chuỗi cung ứng: ghim cứng mã phiên bản, ưu tiên safetensors, rà soát mã từ xa và ghi nhận đầy đủ giấy phép cùng nguồn gốc dẫn xuất.

<!--en:2294243a-->
## Bài tập

<!--en:e809b666-->
1. **Khoảng cách điểm trên Arena.** Bảng xếp hạng Arena (trước đây là LMArena) khớp mô hình Bradley–Terry trong :numref:`sec_regularized` trên các lượt bình chọn theo cặp :cite:`Chiang.Zheng.Sheng.ea.2024` rồi quy đổi điểm sang thang Elo. Nếu bỏ qua các lượt hòa, xác suất mô hình A thắng mô hình B là
   $$P(A \succ B) = \frac{1}{1 + 10^{-(R_A - R_B)/400}},$$
   trong đó $R_A$ và $R_B$ là điểm số công bố của hai mô hình.
    1. Hãy tính xác suất thắng này ứng với các mức chênh lệch điểm $R_A - R_B$ lần lượt là 10, 20, 50 và 100 điểm.
    1. Hãy tuyến tính hóa $P(A \succ B)$ quanh điểm $R_A = R_B$ và chứng minh rằng hiệu điểm $R_A - R_B$ ước lượng từ $v$ lượt bình chọn độc lập giữa hai mô hình có sức mạnh ngang ngửa sẽ có sai số chuẩn xấp xỉ $347/\sqrt{v}$ điểm. Cần tối thiểu bao nhiêu lượt bình chọn đối đầu để khoảng cách 20 điểm nằm cách điểm 0 ít nhất hai lần sai số chuẩn?
    1. Giả sử tính gộp trên toàn bộ các lượt bình chọn, mô hình A dẫn trước mô hình B 20 điểm. Tuy nhiên, trên nhóm 10% lượt bình chọn có nội dung prompt giống với tác vụ của bạn, B lại thắng tới 60%. Tỷ lệ thắng của A trên 90% lượt bình chọn còn lại là bao nhiêu? Kết quả này hàm ý điều gì khi bạn phải chọn giữa A và B?
   :exlabel:`ex_software-ecosystem-rating-gaps`

<!--en:9ecaecba-->
1. **Phiên bản ghim thực sự khóa được những gì.** Một kho lưu trữ trên Hugging Face có thể được tham chiếu qua tên nhánh `main`, qua thẻ phiên bản như `v1.0`, qua tham chiếu yêu cầu kéo như `refs/pr/3` hoặc qua mã băm commit dài 40 ký tự.
    1. Những định danh nào trong số trên luôn trỏ tới cùng một bộ tệp bất biến, và những định danh nào ngày mai có thể trỏ sang bộ tệp khác? Những ai có quyền dịch chuyển từng loại định danh đó? Các kho tập dữ liệu cũng đánh địa chỉ theo cùng cơ chế, chẳng hạn `HuggingFaceFW/fineweb` giữ mỗi phiên bản cũ trên một nhánh mang tên phiên bản như `v1.3.0`. Bản kê khai huấn luyện nên ghi lại định danh nào của tập dữ liệu ấy?
    1. Một commit đã ghim chặt của kho mô hình chứa tệp `config.json` có mục `auto_map` ghi `"AutoModelForCausalLM": "other-org/shared-code--modeling.MyModel"`. Khi bật `trust_remote_code=True`, thư viện `transformers` sẽ nhập tệp `modeling.py` từ kho `other-org/shared-code`. Hãy đọc hàm `get_class_from_dynamic_module` trong `transformers/dynamic_module_utils.py`. Khi bạn chỉ truyền tham số `revision` bằng mã commit của kho mô hình, phiên bản nào của `modeling.py` thực sự được chạy, và do đó bản kê khai bắt buộc phải ghi nhận thêm thông tin gì?
    1. Hãy nêu ba yếu tố đầu vào nằm hoàn toàn bên ngoài tất cả các kho lưu trữ liên quan nhưng vẫn có thể làm thay đổi kết quả đầu ra của mô hình đã nạp ngay cả khi mọi kho đều đã ghim cứng vào mã commit.

<!--en:da79bc8c-->
1. [code] **Thực thi mã ngay lúc nạp tệp.** Mô-đun `pickle` của Python khôi phục đối tượng bằng cách gọi bất kỳ đối tượng khả gọi nào do phương thức `__reduce__` trả về cùng bộ đối số đi kèm.
    1. Hãy viết một lớp có phương thức `__reduce__` trả về `(print, ("code ran during load",))`. Lưu một thể hiện của lớp đó bằng `torch.save` bên trong một từ điển chứa kèm một tensor, rồi nạp lại tệp bằng `torch.load` hai lần: một lần giữ đối số mặc định và một lần truyền `weights_only=False`. Chuyện gì xảy ra ở mỗi lần gọi? Trong kho `openai-community/gpt2` – nơi chứa đồng thời `model.safetensors`, `tf_model.h5` và `flax_model.msgpack` – tệp nào nữa trong kho được đọc bằng chính cơ chế giải tuần tự hóa pickle này?
    1. Khi bật `weights_only=True`, `torch.load` vẫn thông dịch luồng mã lệnh của pickle nhưng chỉ cho phép các lớp và hàm nằm trong danh sách trắng. Ở PyTorch 2.5.1 trở về trước, rào chắn này từng bị vượt qua khiến việc nạp một tệp chế tạo đặc biệt vẫn thực thi được mã tùy ý (lỗ hổng CVE-2025-32434). Vì sao bộ nạp safetensors hoàn toàn không cần tới danh sách trắng kiểu đó? Những rủi ro nào vẫn còn tồn tại ngay cả khi bạn nạp tệp safetensors từ một kho không đáng tin cậy?

<!--en:9800612e-->
1. [extended] **Lựa chọn mô hình chuyên biệt cho tác vụ.** ● Hãy chọn một tác vụ thực tế mà bạn am hiểu, chẳng hạn trả lời câu hỏi hỗ trợ kỹ thuật trong lĩnh vực của bạn hoặc trích xuất các trường thông tin có cấu trúc từ tài liệu bạn thường xử lý.
    1. Hãy lập danh sách rút gọn gồm ba mô hình dựa trên Arena hoặc LiveBench, một bộ đo chuẩn đánh giá đúng năng lực tác vụ cần dùng và số liệu từ Artificial Analysis. Thứ hạng trên các bảng này mâu thuẫn nhau ở những điểm nào? Hãy giải thích từng sự bất đồng dựa trên bản chất đại lượng mà mỗi bảng đo lường.
    1. Hãy tự xây dựng một tập đánh giá cho tác vụ đã chọn. Xác định kích thước tập mẫu dựa trên phân tích sai số chuẩn so sánh bắt cặp trong :numref:`subsec_mdl-paired-comparisons` ứng với mức chênh lệch độ chính xác nhỏ nhất đủ làm bạn thay đổi quyết định. Hãy bổ sung một đường cơ sở đoán ngẫu nhiên và một đường cơ sở gợi nghiệm đơn giản (như chọn nhãn phổ biến nhất hoặc khớp từ khóa).
    1. Hãy chạy đánh giá ba ứng viên cùng các đường cơ sở trên tập dữ liệu vừa tạo. Báo cáo điểm của từng mô hình kèm sai số chuẩn và hiệu điểm giữa từng cặp mô hình kèm sai số chuẩn bắt cặp. Những cặp chênh lệch nào đủ độ phân giải thống kê, và thứ hạng thực nghiệm của bạn có trùng với các bảng xếp hạng công cộng không?

    *Phỏng theo Chip Huyen, [Machine Learning Systems Design](https://huyenchip.com/machine-learning-systems-design/design-a-machine-learning-system.html), "Model selection".*
   :exlabel:`ex_software-ecosystem-pick-task-you-care`

<!--en:994bc08b-->
1. [code] **Tự viết thùng chứa tensor từ đầu.** ● Một tệp safetensors gồm một số nguyên không dấu 8-byte thứ tự byte thấp trước $N$, tiếp theo là phần tiêu đề JSON mã hóa UTF-8 dài đúng $N$ byte và cuối cùng là vùng đệm byte dữ liệu thô. Phần tiêu đề ánh xạ tên mỗi tensor tới kiểu dữ liệu `dtype` (như `"F32"` hay `"I64"`), kích thước `shape` và cặp vị trí byte `data_offsets` dạng `[begin, end)` tính từ đầu vùng đệm dữ liệu. Một khóa tùy chọn `__metadata__` ánh xạ chuỗi sang chuỗi. Dữ liệu các tensor được lưu theo thứ tự byte thấp trước và trải theo hàng.
    1. Hãy viết hai hàm `save_tensors(path, tensors, metadata)` và `load_tensors(path)` cho từ điển chứa các mảng NumPy, chỉ sử dụng `json`, `struct` và `numpy`. Hãy kiểm tra rằng ghi ra rồi đọc ngược lại tái tạo chính xác các mảng ban đầu. Nếu máy đã cài đặt gói `safetensors`, hãy kiểm tra thêm rằng `safetensors.numpy.load_file` đọc trơn tru tệp do bạn tạo ra.
    1. Hãy thêm một đối số vào `load_tensors` để chỉ nạp đúng một tensor theo tên thông qua `np.memmap` mà không cần đọc phần còn lại của vùng đệm vào bộ nhớ.
    1. Chỉ dùng đúng hai truy vấn HTTP có giới hạn dải byte, hãy đọc riêng phần tiêu đề của tệp `model.safetensors` tại phiên bản `607a30d783dfa663caf39e06633721c8d4cfcd7e` của kho `openai-community/gpt2`, rồi tính tổng số phần tử lưu trữ từ kích thước của các tensor. Vì sao tổng số phần tử này lớn hơn con số 124 triệu tham số quen thuộc của GPT-2 small?
    1. Hãy liệt kê đầy đủ các bước kiểm tra an toàn mà một bộ nạp bắt buộc phải thực hiện trước khi tin tưởng phần tiêu đề đến từ nguồn chưa xác thực. Hãy tự tạo mỗi loại một tệp sai quy cách vi phạm từng điều kiện kiểm tra trên và xác nhận bộ nạp của bạn từ chối sạch tất cả chúng.

<!--en:22e59a86-->
[Thảo luận](https://d2l.discourse.group/t/36845)

<!--en:76552394-->
Hệ sinh thái: mô hình tiền huấn luyện, tập dữ liệu, bảng xếp hạng và an toàn chuỗi cung ứng<br>**kho lưu trữ mô hình · FineWeb và DataComp · ô nhiễm bộ đo chuẩn · điểm Elo trên Arena · ghim mã commit · safetensors so với pickle · giấy phép sử dụng**

<!--en:5722cf67-->
::: {.slide title="Tài nguyên bên ngoài chính là gói phụ thuộc trong chuỗi cung ứng"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:14a8fba9-->
- **1. Khám phá và chọn lọc theo miền bài toán:** Giữa hơn 3M+ checkpoint công khai, hãy lọc danh sách rút gọn và kiểm chứng xem điểm số trên bảng xếp hạng có giữ vững trên dữ liệu miền của bạn hay không.

<!--en:fccf1f95-->
- **2. Định danh chuẩn từng bit và tính tái lập:** Khóa cứng mã băm commit Git 40 ký tự của trọng số, cấu hình và bộ tách token để sáu tháng sau chạy lại vẫn cho kết quả y hệt.

<!--en:e243832e-->
- **3. Bảo mật và tuân thủ pháp lý:** Dùng `safetensors` để chặn lỗ hổng thực thi mã từ xa qua pickle, đồng thời kiểm tra điều khoản giấy phép tại đúng commit đó trước khi triển khai.

<!--en:4a283476-->
::: {.slide title="Nơi cộng đồng lưu trữ mô hình và bộ trọng số"}

<!--en:a1e47a6f-->
[Kho lưu trữ mô hình]{.kicker}

<!--en:66042de8-->
- **Kho mô hình nền tảng quy mô toàn cầu:** Hugging Face Hub ($3\text{M+}$ kho đặt trên nền Git kèm `safetensors` và thẻ mô hình) và ModelScope ($280\text{K+}$ mô hình).

<!--en:ba0384eb-->
- **Danh mục suy luận trực tuyến và cục bộ:** Kaggle Models gắn thẳng vào `/kaggle/input` không tốn bước tải về, còn Ollama đóng gói sẵn trọng số GGUF lượng tử hóa kèm mẫu hội thoại.

<!--en:42d5fa29-->
- **Bộ sưu tập chuyên ngành:** `timm` chuẩn hóa các mạng khung sườn thị giác trên PyTorch và Civitai lưu trữ các bộ thích nghi cho mô hình khuếch tán.

<!--en:5011ce52-->
::: {.slide title="Tập dữ liệu mở và phả hệ ngữ liệu tiền huấn luyện quy mô web"}

<!--en:0cfcd846-->
[Kho lưu trữ dữ liệu]{.kicker}

<!--en:97d1ae16-->
- **Phả hệ văn bản tiền huấn luyện quy mô web:** Kho lưu trữ WARC thô từ Common Crawl $\to$ bản lọc **C4** (T5, 2019) $\to$ **FineWeb** ($15\text{T}\to 18.5\text{T+}$ token đã khử trùng lặp) và **FineWeb2** ($1{,}000+$ ngôn ngữ).

<!--en:325f6874-->
- **Ngữ liệu có giám sát và đa phương thức:** HF/Kaggle Datasets hỗ trợ truyền luồng định dạng Arrow, **DataComp** tuyển chọn các cặp ảnh–văn bản kiểm toán được và Academic Torrents phân phối các kho dữ liệu nhiều terabyte.

<!--en:a8bd8adf-->
::: {.slide title="Theo dõi bài báo, mã nguồn và các bản tái lập"}

<!--en:dc34dc41-->
[Khám phá nghiên cứu]{.kicker}

<!--en:f5cd3ea0-->
- **Kênh khám phá sơ cấp:** **arXiv** (`cs.LG`, `cs.CL`, `cs.CV`), **Hugging Face Papers** (nối trực tiếp bản thảo với trọng số, tập dữ liệu và mã GitHub) cùng **Semantic Scholar / alphaXiv**.

<!--en:77cfe49d-->
- **Bài học từ Papers with Code (đóng cửa tháng 7 năm 2025):** Các trang danh mục đo chuẩn tập trung hoàn toàn có thể ngừng hoạt động – tuyệt đối không để quy trình dựng hay đánh giá phụ thuộc vào việc một trang web bên ngoài luôn trực tuyến.

<!--en:e37abf3d-->
::: {.slide title="Vì sao các bảng xếp hạng tĩnh nhanh già cỗi và bão hòa"}

<!--en:594ccb1e-->
[Sự thoái hóa của bộ đo chuẩn]{.kicker}

<!--en:70a153c2-->
- **Ba cơ chế thoái hóa (định luật Goodhart):** Tập kiểm tra bị rò rỉ vào dữ liệu thu thập trên web, quá khớp do chọn lọc qua hàng nghìn phép trộn checkpoint, và chạm trần ảo trên các bài kiểm thử đơn vị có lỗi.

<!--en:c6e0f98e-->
- **Những cuộc chia tay tiêu biểu:** Bảng tĩnh **Open LLM Leaderboard** dừng hoạt động năm 2025 sau khi các tác vụ bão hòa, còn **SWE-bench Verified** được thay thế bằng **SWE-bench Pro** chống ô nhiễm tốt hơn (tháng 2 năm 2026).

<!--en:25e20a8e-->
::: {.slide title="Năm nguồn bằng chứng bổ trợ nhau khi đánh giá mô hình"}

<!--en:0db7f655-->
[Đánh giá ứng viên]{.kicker}

<!--en:4a924f3b-->
- **Thị hiếu con người và đề kiểm tra động:** **Arena** (`arena.ai`) đo bình chọn mù theo cặp của người dùng (điểm Elo), trong khi **LiveBench** xoay vòng bộ câu hỏi khách quan giữ kín để chống học thuộc lòng.

<!--en:1bd88520-->
- **Năng lực chuyên sâu, chi phí và lưu lượng thực dùng:** Kết hợp các bộ đo năng lực chuyên ngành (SWE-bench Pro), **Artificial Analysis** (chất lượng so với tok/s và $\$/\text{M}$ token) cùng lưu lượng token thực tế trên **OpenRouter**.

<!--en:7d746d8f-->
::: {.slide title="Độ phân giải thống kê của điểm xếp hạng cặp trên Arena"}

<!--en:562533ca-->
[Toán học Elo Bradley-Terry]{.kicker}

<!--en:4e0e18dd-->
- **Yêu cầu kích thước mẫu:** Khoảng cách $+20$ điểm Elo ($52.9\%$ tỷ lệ thắng) đòi hỏi tới **$v \ge (347/10)^2 \approx 1{,}204$ lượt đối đầu trực tiếp** mới đạt ngưỡng ý nghĩa $2\,\text{SE}$.

<!--en:0d249d00-->
- **Đảo chiều trên hỗn hợp miền bài toán:** Một mô hình dẫn trước $+20$ Elo trên tổng thể vẫn có thể thua **$40\%\text{--}60\%$** trên đúng nhóm $10\%$ prompt thuộc miền tác vụ của bạn.

<!--en:5c9dca94-->
::: {.slide title="Kỷ luật đánh giá bám sát tác vụ đích"}

<!--en:0275ea91-->
[Chọn mô hình cho miền bài toán riêng]{.kicker}

<!--en:142e625a-->
- **1. Rút gọn còn 3–4 ứng viên:** Lọc từ bảng xếp hạng công cộng theo giấy phép, số lượng tham số và mức trần VRAM/độ trễ.

<!--en:9ec971e6-->
- **2. Định cỡ tập đánh giá miền theo cặp:** Lấy mẫu đầu vào từ luồng công việc thực tế, chọn cỡ mẫu $n$ qua sai số chuẩn bắt cặp $\text{SE} = \sqrt{(p_{10} + p_{01})/n}$ và luôn kèm đường cơ sở tầm thường + quy tắc gợi nghiệm nhanh.

<!--en:5e6e3436-->
- **3. Soi kỹ các cặp bất đồng:** Trực tiếp kiểm tra những mẫu mà Mô hình A $\neq$ Mô hình B trước khi đưa vào vận hành.

<!--en:68c1aca9-->
::: {.slide title="Giải phẫu một gói mô hình có khả năng tái lập"}

<!--en:e92caa5b-->
[Định danh sản phẩm mô hình]{.kicker}

<!--en:178563f0-->
Một "mô hình" không bao giờ chỉ là tệp tensor trọng số – muốn tái lập chính xác dự đoán của nó, ta phải khóa chặt năm thành phần gắn kết sau tại một phiên bản bất biến:

<!--en:490035e7-->
- **1. Cấu hình (`config.json`, `generation_config.json`):** Siêu tham số kiến trúc, hệ số giãn RoPE cùng tham số lấy mẫu/token dừng mặc định.

<!--en:33d6d0b8-->
- **2. Trọng số (`*.safetensors`):** Các tham số tensor ở đúng kiểu dữ liệu số học hoặc định dạng lượng tử hóa.

<!--en:da602b6f-->
- **3. Tiền xử lý và bộ tách token (`tokenizer.json`, mẫu hội thoại):** Quy tắc gộp từ vựng, ID các token đặc biệt và khuôn dạng vai hệ thống/người dùng.

<!--en:e544f7a4-->
- **4. Tài liệu và giấy phép (`README.md`, `LICENSE`):** Mục đích sử dụng dự kiến, kết quả kiểm định và điều khoản pháp lý tại đúng phiên bản đó.

<!--en:ab1c100a-->
- **5. Phiên bản bất biến (mã SHA Git 40 ký tự):** Khóa đồng thời cả bốn thành phần trên tại một thời điểm duy nhất.

<!--en:08d7f53a-->
::: {.slide title="Ghim phiên bản bất biến và lập bản kê khai" layout="tight"}

<!--en:f61edcd4-->
[Khóa chặt gói phụ thuộc]{.kicker}

<!--en:23dce963-->
Kho lưu trữ trên Hub là kho Git: nhánh `main`, thẻ phiên bản (`v1.0`) hay tham chiếu yêu cầu kéo (`refs/pr/3`) đều có thể bị chủ kho dịch chuyển hoặc ghi đè cưỡng bức ngay ngày mai.

<!--en:6f9f2502-->
- **Ghim mã băm commit SHA dài 40 ký tự:**

<!--en:918d9582-->
- **Truy vết phả hệ qua trường `parent`:** Một bộ thích nghi LoRA hay bản xuất lượng tử hóa GGUF/AWQ sẽ khuyết thông tin nếu không ghi kèm mã commit SHA `parent` chính xác của mô hình gốc đã sinh ra nó.

<!--en:9c7befea-->
::: {.slide title="Ghim phiên bản bất biến và lập bản kê khai (mã nguồn)" layout="tight"}

<!--en:f61edcd4-2-->
[Khóa chặt gói phụ thuộc]{.kicker}

<!--en:f80d8a47-->
::: {.slide title="Bảo mật checkpoint: lỗ hổng pickle so với safetensors"}

<!--en:ad78bed4-->
[Giải tuần tự hóa an toàn]{.kicker}

<!--en:10ed3fea-->
- **Vì sao checkpoint `pickle` cũ (`.bin` / `.pt`) nguy hiểm:** `pickle` là một máy ảo ngăn xếp mà mã lệnh `__reduce__` cho phép gọi hàm Python tùy ý ngay lúc nạp, nên việc nạp tệp (ví dụ `torch.load(..., weights_only=False)`) sẽ chạy mã bất kỳ; ngay cả danh sách trắng của `weights_only=True` cũng từng bị qua mặt (**CVE-2025-32434**).

<!--en:46655f28-->
- **Vì sao `safetensors` an toàn ngay từ cấu trúc:** Chỉ lưu độ dài tiêu đề 8-byte, tiêu đề JSON UTF-8 thuần túy (`dtype`, `shape`, độ lệch `[begin, end)`) và dãy byte tensor phẳng – hoàn toàn không có mã lệnh thực thi và hỗ trợ ánh xạ bộ nhớ `mmap` không cần sao chép tức thì.

<!--en:d67db5d6-->
::: {.slide title="Kiểm toán mã từ xa, giấy phép và dọn dẹp bộ nhớ đệm cục bộ"}

<!--en:16511db8-->
[Vận hành chuỗi cung ứng]{.kicker}

<!--en:226c3219-->
- **1. `trust_remote_code=True` và `auto_map`:** Thực thi trực tiếp các tệp `.py` trong kho; nếu `config.json` trỏ sang một kho mã bên ngoài khác, bắt buộc phải ghim mã SHA của **cả hai** kho.

<!--en:61463762-->
- **2. Giấy phép tại đúng mã SHA đã ghim:** Phân biệt rõ giấy phép thoáng Apache-2.0/MIT với các điều khoản giới hạn ngưỡng người dùng thương mại (trần MAU) hoặc trọng số phi thương mại CC-BY-NC.

<!--en:bd5b8c10-->
- **3. Vệ sinh ổ đĩa lưu đệm:** Kiểm tra và dọn các tệp cũ trong `~/.cache/huggingface` bằng `hf cache ls`, `hf cache rm` và `hf cache prune`.

<!--en:d116609d-->
::: {.slide title="Chắt lọc chế độ tiếp nhận thông tin có tỷ số tín hiệu cao"}

<!--en:36b7e254-->
[Cập nhật thực tiễn]{.kicker}

<!--en:17dcb972-->
Trước hàng trăm bản thảo và mô hình tải lên mỗi ngày, hãy thay thói quen lướt mạng xã hội liên miên bằng một tập nhỏ các nguồn sơ cấp kiểm chứng được:

<!--en:8f84d772-->
- **Tuyển chọn nghiên cứu hằng ngày và hằng tuần:**
  - **Hugging Face Papers:** Bản thảo tuyển chọn mỗi ngày bởi cộng đồng, gắn thẳng tới kho mã và trọng số.
  - **Một bản tin kỹ thuật chuyên sâu:** chẳng hạn *Ahead of AI* của Sebastian Raschka, *Import AI* của Jack Clark hoặc *The Batch* của Andrew Ng.

<!--en:6a63e0dc-->
- **Hệ thống, kernel và kiểm chứng thực nghiệm:**
  - **`r/LocalLLaMA` và thảo luận `llama.cpp`:** Kết quả kiểm thử lượng tử hóa thực tế, số đo thông lượng và báo cáo tái lập độc lập.
  - **GPU MODE và EleutherAI:** Bài giảng chuyên sâu về kernel GPU, phân tích sự cố huấn luyện phân tán và nghiên cứu tiền huấn luyện mở.

<!--en:43c8a806-->
- **Quy tắc trích dẫn:** Dùng thông báo mạng xã hội để phát hiện tin mới, nhưng luôn tự kiểm chứng và trích dẫn bài báo gốc, bảng thông số hoặc thẻ mô hình.

<!--en:c041d63c-->
::: {.slide title="Kiểm tra khái niệm: bảng xếp hạng, ghim phiên bản và an toàn"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:e05a9405-->
Hãy kiểm tra phán đoán về chuỗi cung ứng và đánh giá mô hình qua ba câu hỏi sau:

<!--en:d9f19391-->
1. Hai mô hình cách nhau $15$ điểm Elo trên bảng xếp hạng Arena sau $v = 400$ lượt bình chọn đối đầu trực tiếp. Khoảng cách này có ý nghĩa thống kê không?

<!--en:b7e96963-->
2. Mọi kho lưu trữ trong đường ống của bạn đều đã ghim vào mã commit SHA 40 ký tự và nạp tệp `model.safetensors`. Hãy kể ba yếu tố nằm *bên ngoài* các kho trên Hub vẫn có thể làm thay đổi đầu ra của mô hình giữa các máy khác nhau.

<!--en:19f62a62-->
3. Bạn đọc phần tiêu đề `safetensors` của `openai-community/gpt2` (GPT-2 small, $124\text{M}$ tham số) rồi cộng kích thước các tensor trong tệp lại và thu được $\sim 137\text{M}$ giá trị. Vì sao tổng số phần tử trong tiêu đề tệp lại vượt quá $124\text{M}$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:5f20bca3-->
1. **Không.** Với $v = 400$ lượt bình chọn, sai số chuẩn là $\text{SE} \approx 347 / \sqrt{400} = 17.35$ điểm Elo. Khoảng cách $15$ điểm còn chưa tới $1\,\text{SE}$ tính từ 0 (nằm trọn trong nhiễu lấy mẫu).

<!--en:8e32f93a-->
2. (i) **Phiên bản động cơ suy luận / kernel và tính không kết hợp của số thực dấu phẩy động trên phần cứng** (phiên bản CUDA/cuBLAS/vLLM, kiến trúc GPU, kích thước batch làm đổi thứ tự cộng gộp); (ii) **khung bọc prompt hệ thống / mẫu hội thoại hoặc đồng hồ thời gian thực / kết quả công cụ bên ngoài**; (iii) **lấy mẫu PRNG chưa cố định hạt giống hoặc phụ thuộc thiết bị** (`temperature > 0`).

<!--en:18602965-->
3. Tệp còn lưu kèm các vùng đệm không phải tham số học: mặt nạ chú ý nhân quả `attn.bias` có kích thước $1 \times 1 \times 1024 \times 1024$ ở từng tầng trong 12 tầng ($12 \times 1024^2 \approx 12.6\text{M}$ giá trị). Cộng phần này với 124.4M tham số sẽ ra đúng tổng số phần tử ghi trong tiêu đề.

<!--en:72fb60e6-->
::: {.slide title="Tóm tắt: làm chủ hệ sinh thái mã nguồn mở"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:997bdde2-->
| Tầng hệ sinh thái | Sai lầm phổ biến | Thực hành kỹ thuật chuẩn mực |

<!--en:dacb4f13-->
| **Tìm kiếm mô hình và dữ liệu** | Chọn theo tổng lượt tải hoặc trào lưu trên mạng xã hội | Lọc theo tác vụ, giấy phép, độ mới và độ khớp kiến trúc; đọc kỹ thẻ mô hình cùng thẻ dữ liệu |

<!--en:c705f39c-->
| **Diễn giải bảng xếp hạng** | Coi một bảng xếp hạng tĩnh duy nhất là chân lý tuyệt đối | Đối chiếu chéo Arena, LiveBench, bộ đo năng lực, Artificial Analysis và lưu lượng OpenRouter |

<!--en:3565369e-->
| **Chốt chọn mô hình** | Đưa thẳng quán quân bảng xếp hạng vào chạy mà không thử trên miền đích | Xây tập đánh giá riêng cho tác vụ được định cỡ qua sai số chuẩn bắt cặp và so với đường cơ sở đơn giản |

<!--en:185c98b6-->
| **Tái lập phiên bản** | Nạp `revision="main"` hoặc các thẻ phiên bản trôi nổi | Ghim cứng mã commit SHA Git 40 ký tự bất biến và ghi phả hệ `parent` trong bản kê khai đóng băng |

<!--en:b316cb0c-->
| **Bảo mật checkpoint** | Nạp tệp pickle `.bin` / `.pt` chưa tin cậy hoặc mã từ xa chưa rà soát | Bắt buộc dùng `safetensors`, kiểm toán và ghim mọi mô-đun `trust_remote_code=True` trên tất cả các kho tham chiếu |

<!--en:aca7f132-->
| **Giấy phép và vệ sinh ổ đĩa** | Ngộ nhận "trọng số mở" đồng nghĩa Apache-2.0; để tệp đệm lấp đầy ổ cứng | Lưu lại giấy phép tại đúng commit đã ghim và dọn `~/.cache/huggingface` bằng `hf cache prune` |
