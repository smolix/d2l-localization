<!--en:7d2738dd-->
# Giải mã và sinh văn bản

<!--en:08fb384c-->
Từ đầu chương tới giờ, chúng ta mới đánh giá các mô hình ngôn ngữ thuần túy dựa trên mức độ chuẩn xác khi chúng gán xác suất cho token kế tiếp. Tuy nhiên, để thực sự *sinh* văn bản, mô hình còn phải chọn ra một token cụ thể tại mỗi bước từ phân phối dự đoán của mình, và quyết định này quan trọng hơn nhiều so với hình dung ban đầu, bởi những quy tắc chọn khác nhau sẽ khiến cùng một mô hình tạo ra những đoạn văn hoàn toàn trái ngược về chất lượng. Trong :numref:`sec_rnn-scratch`, ta đã thấy quy tắc đơn giản nhất thất bại ra sao: việc tham lam chọn token có xác suất cao nhất tại mọi bước nhanh chóng nhốt bộ sinh văn bản vào các vòng lặp vô tận. Vậy làm thế nào để chuyển hóa các phân phối token kế tiếp thành văn bản trôi chảy, tự nhiên?

<!--en:783cf422-->
Thuật toán chuyển đổi một chuỗi các phân phối token kế tiếp thành dãy token đầu ra được gọi là *giải mã* (decoding) :cite:`Graves.2013,Holtzman.Buys.Du.ea.2020`, và các chiến lược giải mã chia thành hai họ lớn. Các thuật toán *cực đại hóa* tìm kiếm một chuỗi đầu ra có xác suất đồng thời cao dưới mô hình, trong khi các thuật toán *lấy mẫu* rút ngẫu nhiên từng token sau khi đã nắn lại hình dạng hoặc cắt tỉa phần đuôi kém tin cậy của phân phối. Dưới đây, chúng ta lần lượt xây dựng và đối chiếu cả hai họ thuật toán này. Điểm mấu chốt là mọi quy tắc giải mã đều chỉ tương tác với mô hình ngôn ngữ thông qua phân phối dự đoán token kế tiếp, nên các thuật toán xây dựng tại đây áp dụng nguyên vẹn cho bất kỳ mô hình ngôn ngữ tự hồi quy nào, dù là RNN, mô hình không gian trạng thái hay Transformer.

<!--en:bb75ee22-->
## Bài toán giải mã

<!--en:e8bcff04-->
Một mô hình ngôn ngữ sau huấn luyện cung cấp các phân phối có điều kiện cho token kế tiếp: với bất kỳ tiền tố nào $x_{<t} = x_1, \ldots, x_{t-1}$, nó xuất ra $P(x_t \mid x_{<t})$, và theo quy tắc dây chuyền của xác suất (:numref:`sec_sequence`), các xác suất có điều kiện này xác định xác suất đồng thời của mọi chuỗi hoàn chỉnh qua công thức $P(x_1, \ldots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_{<t})$.

<!--en:1d6d7b00-->
Giải mã đặt ra bài toán ngược lại: khi đã có các phân phối có điều kiện đó, chúng ta nên phát ra chuỗi nào? Thoạt nhìn, việc tìm chuỗi *có xác suất cao nhất* có vẻ là mục tiêu hiển nhiên, thế nhưng bài toán cực đại hóa chính xác lại hoàn toàn bất khả thi về mặt tính toán. Trên bộ từ vựng $\mathcal{V}$ và độ dài sinh $T$, có tới $|\mathcal{V}|^T$ cách viết tiếp khả dĩ: chỉ với bộ từ vựng 1027 token ở đây và đoạn viết tiếp dài 50 token, đã có $1027^{50} > 10^{150}$ ứng viên, vượt xa mọi khả năng liệt kê. Vì vậy, mọi bộ giải mã thực tế đều chỉ có thể khám phá một lát cắt cực nhỏ của cây tìm kiếm, quyết định ở từng bước xem nên giữ lại những tiền tố nào.

<!--en:2c25784d-->
Ngay cả khi phép tìm kiếm chính xác có khả thi đi chăng nữa, bản thân chuỗi duy nhất đạt xác suất cao nhất thường cũng *không phải* là thứ chúng ta mong muốn. Khi một tác vụ chỉ chấp nhận một dải hẹp các đầu ra đúng, chẳng hạn chép lời tiếng nói hay dịch một câu kỹ thuật, việc tìm chuỗi xác suất cao hoạt động rất tốt. Ngược lại, khi có vô số cách viết tiếp đều hợp lý ngang nhau, như trong hội thoại hay viết sáng tạo, mỗi phương án viết tiếp riêng lẻ tất yếu chỉ mang một khối lượng xác suất rất nhỏ, bởi một mô hình được hiệu chỉnh tốt phải dàn trải xác suất ra khắp nhiều quỹ đạo hợp lý. Ép mô hình luôn chọn con đường có xác suất cao nhất sẽ bóp nghẹt sự đa dạng tự nhiên đó, trong khi phép lấy mẫu bảo toàn được nó bằng cách rút trực tiếp từ phân phối đã học.

<!--en:020919dc-->
:numref:`fig_decoding-taskmap` phân loại các chiến lược giải mã dọc theo ranh giới này. Các phương pháp cực đại hóa (giải mã tham lam và tìm kiếm chùm) vẫn là lựa chọn tiêu chuẩn cho những tác vụ bị ràng buộc chặt chỉ có ít đầu ra hợp lệ, còn các phương pháp lấy mẫu kết hợp co giãn nhiệt độ hoặc cắt ngưỡng đuôi là lựa chọn mặc định cho sinh văn bản mở.

<!--en:9442431c-->
![Hai họ quy tắc giải mã. Tìm kiếm các chuỗi có xác suất cao phù hợp với những tác vụ chỉ có ít đầu ra chấp nhận được; lấy mẫu giúp bảo toàn tính đa dạng trong sinh văn bản mở.](../img/mdl-rnn-decoding-taskmap.svg)

<!--en:2dec320f-->
### Mô hình dùng để giải mã

<!--en:2949d534-->
Trong các thí nghiệm dưới đây, chúng ta sử dụng mô hình ngôn ngữ RNN súc tích từ :numref:`sec_rnn-concise`: vector nhúng 512 chiều, 128 nút ẩn, dropout trên cả tầng nhúng lẫn trạng thái ẩn, và tầng đầu ra trên 1027 token BPE của tác phẩm *The Time Machine*. Ta bắt đầu bằng việc nạp các cửa sổ huấn luyện và kiểm định dài 32 token từ `d2l.TimeMachine`.

<!--en:534b9908-->
Tiếp theo, ta khởi tạo ô hồi tiếp súc tích `d2l.RNN` và mô hình ngôn ngữ `d2l.RNNLM` với $d = 512$, $h = 128$, dropout cùng tốc độ học `lr=4`.

<!--en:411f46c6-->
Huấn luyện `model` trong 10 epoch kèm gọt gradient ở mức `gradient_clip_val=1` tái tạo mức perplexity kiểm định gần 60 trên *The Time Machine*.

<!--en:366c915e-->
Mọi thuật toán giải mã trong mục này đều truy cập mô hình ngôn ngữ thông qua một giao diện độc lập mô hình duy nhất là `step_fn(ids)`, nhận vào danh sách chỉ số token của tiền tố tính tới hiện tại và trả về vector NumPy 1-D chứa các logit của token kế tiếp. Trả về mảng NumPy thuần túy cho phép ta viết mỗi bộ giải mã đúng một lần dùng chung cho cả bốn framework, và việc chủ ý lược bỏ trạng thái ẩn tường minh giúp bất kỳ mô hình tự hồi quy nào, dù là mạng hồi tiếp hay Transformer, cũng khớp trọn vẹn với chữ ký hàm này.

<!--en:24cee4d5-->
`tf.function` với `jit_compile=True` biên dịch lượt truyền xuôi bằng XLA mỗi kích thước đầu vào một lần, nên ta đệm thêm các số không vào mỗi tiền tố tới bội số của 32 token để chỉ phải biên dịch một vài kích thước. Mạng đọc chuỗi từ trái sang phải, nên phần đệm không làm thay đổi các logit tại vị trí thực cuối cùng là nơi ta trích kết quả.

<!--en:780a38f6-->
`nnx.jit` biên dịch lượt truyền xuôi mỗi kích thước đầu vào một lần, nên ta đệm thêm các số không vào mỗi tiền tố tới bội số của 32 token để chỉ phải biên dịch một vài kích thước. Mạng đọc chuỗi từ trái sang phải, nên phần đệm không làm thay đổi các logit tại vị trí thực cuối cùng là nơi ta trích kết quả.

<!--en:d0f0069b-->
Sự đánh đổi ở đây nằm ở hiệu năng thực thi: mỗi lời gọi đều tính lại mạng trên *toàn bộ* tiền tố chỉ để trích ra một vector logit duy nhất. Đối với mạng RNN, phần tính toán dư thừa đó hoàn toàn có thể tránh được, và chúng ta sẽ quay lại phân tích chi phí tính toán này ở cuối mục.

<!--en:820462cc-->
## Giải mã tham lam

<!--en:9b9bef28-->
Bộ giải mã đơn giản nhất cam kết ngay tại mỗi bước vào token duy nhất có xác suất có điều kiện cao nhất:

<!--en:b61727ba-->
Chấm điểm tiền tố, chọn argmax, nối thêm vào đuôi rồi lặp lại. Giải mã tham lam chỉ cần đúng một lần chạy mô hình cho mỗi token sinh ra và hoàn toàn tất định: cùng một tiền tố luôn tạo ra đúng một đoạn viết tiếp y hệt nhau. Hàm trợ giúp `show` bên dưới giải mã dãy chỉ số token thành chuỗi đặt trong dấu ngoặc kép, hiển thị ký tự xuống dòng dưới dạng `\n` và thay thế mọi byte không in được bằng `U+FFFD`.

<!--en:6afb7af1-->
Giống hệt như trong :numref:`sec_rnn-scratch`, cả hai đoạn viết tiếp đều nhanh chóng sụp vào các vòng lặp từ ngữ. Có hai điểm yếu cấu trúc gắn liền với giải mã tham lam. Điểm yếu thứ nhất là *tính thiển cận* (myopia): việc nối chuỗi các lựa chọn tối ưu cục bộ không nhất thiết tạo ra chuỗi tối ưu toàn cục. Giả sử mô hình gán xác suất cho token đầu tiên là $P(A) = 0.5$ và $P(B) = 0.4$, theo sau là một bước thứ hai rất phân tán sau $A$ (xác suất nối tiếp cao nhất chỉ đạt $0.3$) nhưng lại có một bước cực kỳ chắc chắn sau $B$ (xác suất cao nhất đạt $0.9$). Giải mã tham lam lập tức chốt chọn $A$ và kết thúc với xác suất đồng thời $0.5 \times 0.3 = 0.15$, bỏ lỡ chuỗi có xác suất cao hơn hẳn bắt đầu bằng $B$ đạt $0.4 \times 0.9 = 0.36$ (:numref:`fig_greedy-myopia`).

<!--en:fb320ca7-->
![Tính thiển cận của giải mã tham lam trên ví dụ hai bước. Giải mã tham lam chọn token đầu tiên có xác suất cao hơn là $A$ và kết thúc ở chuỗi $AC$ với xác suất đồng thời $0.5 \times 0.3 = 0.15$. Nhánh đi qua $B$ không bao giờ được khám phá dù đạt tới $0.4 \times 0.9 = 0.36$.](../img/mdl-rnn-greedy-myopia.svg)

<!--en:3cd4f59e-->
Điểm yếu thứ hai chính là hiện tượng lặp lại. Vì giải mã tham lam đưa chính kết quả argmax tất định của mình quay ngược vào hệ thức truy hồi ở mọi bước, trạng thái ẩn kế tiếp là một hàm tất định của trạng thái hiện tại; một khi quỹ đạo rơi vào một chu trình hút, không hề có yếu tố ngẫu nhiên nào đẩy nó thoát ra được. Đây cũng chẳng phải là tật riêng của mạng RNN nhỏ bé của chúng ta: :citet:`Holtzman.Buys.Du.ea.2020` đã chứng minh đúng hiện tượng *thoái hóa văn bản nơ-ron* (neural text degeneration) ấy trên những mô hình ngôn ngữ lớn gấp hàng nghìn lần, chỉ ra rằng việc cực đại hóa hợp lý trên văn bản mở luôn dẫn tới lối hành văn lặp đi lặp lại, nhạt nhẽo và khác hẳn văn phong con người.

<!--en:38fbc93f-->
## Tìm kiếm chùm

<!--en:fefe0f47-->
Trong khi giải mã tham lam chốt cứng ngay lập tức vào một đường đi duy nhất còn tìm kiếm vét cạn giữ lại tất cả mọi đường đi khả dĩ, *tìm kiếm chùm* (beam search) tạo ra điểm cân bằng có kiểm soát thông qua một siêu tham số duy nhất là *độ rộng chùm* (beam width) $w$. Tại mỗi bước, tìm kiếm chùm giữ lại $w$ tiền tố có điểm số cao nhất. Xuất phát từ $w$ token đầu tiên có xác suất lớn nhất, mỗi bước tiếp theo mở rộng từng tiền tố còn sống sót ra toàn bộ từ vựng, chấm điểm tất cả $w \cdot |\mathcal{V}|$ phương án nối tiếp theo log-xác suất tích lũy của chúng rồi cắt tỉa ngược về đúng $w$ chuỗi đứng đầu. Đặt $w = 1$ thu lại giải mã tham lam, trong khi cho $w$ đủ lớn tới mức không có ứng viên nào bị tỉa bỏ sẽ thu lại tìm kiếm vét cạn.

<!--en:831a3bd7-->
![Tìm kiếm chùm với độ rộng chùm bằng 2 trên bộ từ vựng gồm năm token. Ở mỗi bước, từng tiền tố còn sống sót được mở rộng ra toàn bộ từ vựng và chỉ hai tiền tố có điểm cao nhất được giữ lại; các nhánh sống sót ở đây lần lượt là $A$ và $C$, tiếp theo là $AB$ và $CE$, rồi đến $ABD$ và $CED$.](../img/mdl-rnn-beam-tree.svg)

<!--en:eaf1d5c2-->
:numref:`fig_beam-search` minh họa tìm kiếm chùm với $w = 2$ trên bộ từ vựng năm token $\mathcal{V} = \{A, B, C, D, E\}$ qua ba bước (lược bỏ phần prompt chung khỏi ký hiệu). Giả sử $A$ và $C$ là hai token đầu tiên có xác suất cao nhất. Sang bước 2, ta chấm điểm cả mười phương án mở rộng $x' \in \mathcal{V}$,

<!--en:da32bd52-->
rồi giữ lại hai nhánh cao nhất là $AB$ và $CE$, lặp lại đúng phép mở rộng đó ở bước 3 để giữ $ABD$ và $CED$. Thay vì phải chấm toàn bộ $5^3 = 125$ chuỗi, tìm kiếm chùm chỉ đánh giá $5 + 10 + 10 = 25$ nhánh. Trong trường hợp tổng quát, sinh $T$ token tốn chi phí $O(w |\mathcal{V}| T)$, chỉ gấp $w$ lần giải mã tham lam và nhỏ hơn theo hàm mũ so với tìm kiếm vét cạn.

<!--en:9ad4f8c0-->
Khi các chuỗi được phép kết thúc sớm bằng cách phát ra token kết thúc chuỗi, việc so sánh những ứng viên có độ dài khác nhau đòi hỏi một phép hiệu chỉnh độ dài. Vì log-xác suất của mọi token đều không dương, tổng log-xác suất tích lũy thô luôn giảm đơn điệu khi chuỗi dài thêm, gây thiên vị bất công cho các giả thuyết ngắn. Biện pháp khắc phục tiêu chuẩn là *chuẩn hóa độ dài* (length normalization) :cite:`Wu.Schuster.Chen.ea.2016`, chấm điểm một ứng viên nối thêm $T$ token vào sau tiền tố độ dài $t_0$ bằng công thức

<!--en:3726c695-->
trong đó số mũ $\beta$ (thường chọn quanh mức $0.75$) nội suy giữa log-xác suất chưa chuẩn hóa ($\beta = 0$) và log-xác suất trung bình trên mỗi token ($\beta = 1$); trong mã nguồn bên dưới, ta đặt tên đối số này là `alpha` theo đúng ký hiệu của :citet:`Wu.Schuster.Chen.ea.2016`.

<!--en:d1f9e36b-->
Bản lập trình `beam_search` dưới đây giữ nguyên các giả thuyết đã hoàn tất (những chuỗi kết thúc bằng `eos_id`) đưa thẳng sang bước sau và chỉ mở rộng các nhánh còn đang hoạt động. Hãy lưu ý một tối ưu hóa gọn gàng: vì top $w$ ứng viên dẫn đầu toàn cục chỉ có thể chứa tối đa $w$ nhánh mở rộng xuất phát từ cùng một tiền tố đơn lẻ, ta chỉ cần lấy top $w$ token kế tiếp từ mỗi nhánh đang hoạt động thay vì phải sắp xếp toàn bộ $|\mathcal{V}|$ phương án mở rộng.

<!--en:854ff1b2-->
Hãy giải mã cùng hai prompt trước đó với $w = 1$ (tái tạo giải mã tham lam) và $w = 4$, in kèm điểm số đã chuẩn hóa độ dài :eqref:`eq_beam-search-score` của giả thuyết đứng đầu. Do kho ngữ liệu của chúng ta không có token kết thúc chuỗi, mọi ứng viên đều chạy tới độ dài 30 và mẫu số hằng $30^{0.75} \approx 12.8$ giữ nguyên thứ hạng tương đối giữa chúng.

<!--en:c38b9477-->
Mở rộng chùm nhìn chung tìm ra các đoạn viết tiếp có xác suất cao hơn so với giải mã tham lam, dù không đảm bảo chắc chắn tuyệt đối vì phép cắt tỉa xấp xỉ vẫn có thể loại nhầm một tiền tố sẽ bứt phá ở các bước muộn hơn. Thế nhưng xác suất cao hơn không tự động đồng nghĩa với văn phong *hay hơn*: trong bài toán sinh văn bản mở, tìm kiếm chùm trên các mô hình ngôn ngữ lớn vẫn tạo ra văn bản lặp lại nhiều hơn hẳn so với con người viết :cite:`Holtzman.Buys.Du.ea.2020`, một sự tương phản mà ta sẽ định lượng ngay sau đây. Ngược lại, trên những tác vụ có ràng buộc chặt chẽ như nhận dạng tiếng nói và dịch máy, tìm kiếm chùm với độ rộng vừa phải (thường từ 4 đến 10) vẫn là bộ giải mã tiêu chuẩn :cite:`Sutskever.Vinyals.Le.2014,Wu.Schuster.Chen.ea.2016`.

<!--en:21d45b56-->
## Lấy mẫu

<!--en:247e3da9-->
Nếu mô hình đã học được một phân phối hợp lý trên các hướng viết tiếp, phương án thay thế tự nhiên nhất cho cực đại hóa là *lấy mẫu tổ tiên* (ancestral sampling) trực tiếp: rút ngẫu nhiên $x_t \sim P(x_t \mid x_{<t})$, nối vào chuỗi rồi lặp lại. Lấy mẫu khôi phục sự phong phú đa dạng vốn bị cực đại hóa triệt tiêu, nhưng lấy mẫu thô lập tức vấp thẳng vào bài toán đuôi phân phối. Vì hàm softmax gán xác suất khác không cho mọi mục từ trong bộ từ vựng (một nghìn token ở đây, và hơn một trăm nghìn token trong các LLM hiện đại), những xác suất cực nhỏ rải trên hàng nghìn token vô lý cộng dồn lại thành một khối lượng xác suất đáng kể ở mỗi bước. Hệ quả là lấy mẫu thuần túy thường xuyên bốc phải một token hết sức vô lý, và việc đưa ngược token đó vào làm ngữ cảnh sẽ kéo trệch hướng toàn bộ đoạn văn phía sau, đúng hiện tượng chồng chất lỗi tự hồi quy đã bàn trong :numref:`sec_sequence`. :citet:`Holtzman.Buys.Du.ea.2020` gọi đây là *phần đuôi không đáng tin cậy* (unreliable tail): xác suất của mô hình ngôn ngữ được hiệu chỉnh tốt ở vùng đầu phân phối, nhưng lại nhiễu loạn ở tít sâu dưới đuôi. Giải pháp thực tế là nắn lại hình dạng hoặc cắt cụt phần đuôi phân phối trước khi rút mẫu, và bốn cơ chế điều khiển thông dụng thực hiện việc này theo những cách khác nhau.

<!--en:69a3e2c4-->
**Co giãn nhiệt độ** (temperature scaling) chia mọi logit $o_x$ cho một số vô hướng dương $\tau > 0$ trước khi đưa qua hàm softmax:

<!--en:45022ec3-->
Hạ $\tau$ xuống dưới 1 làm nhọn phân phối (hội tụ về giải mã tham lam khi $\tau \to 0$), còn nâng $\tau$ lên trên 1 làm phẳng phân phối tiến dần về phân phối đều. Tuy nhiên, vì nhiệt độ co giãn đồng loạt toàn bộ phân phối như nhau, đây là một công cụ khá thô: làm lạnh hàm softmax đủ sâu để dập tắt phần đuôi kém tin cậy sẽ đồng thời bóp nghẹt luôn sự đa dạng chính đáng giữa các token hợp lý ở vùng đầu phân phối.

<!--en:26068160-->
**Lấy mẫu top-$k$** cắt ngưỡng theo thứ hạng, chỉ giữ lại $k$ token có xác suất cao nhất, chuẩn hóa lại tổng về một rồi lấy mẫu :cite:`Fan.Lewis.Dauphin.2018,Radford.Wu.Child.ea.2019`. **Lấy mẫu top-$p$** (hay lấy mẫu *hạt nhân*, nucleus sampling) lại cắt ngưỡng theo khối lượng xác suất tích lũy, giữ lại tập đầu nhỏ nhất gồm các token có tổng xác suất đạt ít nhất $p$ (thường chọn $p = 0.9$) :cite:`Holtzman.Buys.Du.ea.2020`. Sự khác biệt này rất quan trọng vì entropy của mô hình biến động mạnh từ token này sang token kế tiếp: khi từ tiếp theo gần như đã chắc chắn, việc giữ cố định $k = 20$ mở cửa cho mười chín ứng viên kém chất lượng lọt vào; ngược lại, khi có hàng chục từ đều tự nhiên ngang nhau, ngưỡng $k = 20$ lại cắt mất sự đa dạng thực sự. Top-$p$ thích nghi linh hoạt bằng cách thu hẹp tập ứng viên trên các phân phối nhọn và mở rộng tập đó trên các phân phối phẳng, dù đôi khi nó vẫn hành xử quá tham lam nếu chỉ riêng một token dẫn đầu đã vượt quá $p$ (chẳng hạn đạt xác suất $0.95$ dưới ngưỡng $p = 0.9$, loại bỏ luôn một phương án về nhì rất hợp lý).

<!--en:acb0f461-->
**Lấy mẫu min-$p$** đặt ngưỡng cắt tương đối theo xác suất cao nhất của mô hình :cite:`Nguyen.Baker.Neo.ea.2025`, giữ lại mọi token có xác suất đạt ít nhất $p_{\min}$ lần xác suất của token đứng đầu (ví dụ $p_{\min} = 0.05$). Khi mô hình tự tin, ngưỡng cắt tự động nâng cao lên và chỉ nhận những ứng viên thực sự mạnh; khi mô hình phân vân, ngưỡng cắt hạ thấp xuống để cho phép khám phá rộng hơn. :citet:`Nguyen.Baker.Neo.ea.2025` chỉ ra rằng ngưỡng tương đối này suy giảm êm ả hơn nhiều so với top-$p$ ở các mức nhiệt độ cao, nơi một ngưỡng khối lượng tuyệt đối sẽ vơ vào phần lớn cái đuôi phân phối đã bị làm phẳng.

<!--en:7fba9ca8-->
### Bộ lấy mẫu hợp nhất

<!--en:32830180-->
Vì nhiệt độ, top-$k$, top-$p$ và min-$p$ đều thao tác trên đúng cùng một phân phối token kế tiếp, chỉ cần một hàm nhỏ gọn duy nhất là xử lý được mọi tổ hợp giữa chúng. Bên dưới, hàm `sample_next` trả về argmax tham lam khi `temperature == 0`; trong các trường hợp còn lại, hàm lập phân phối $P_\tau$ theo :eqref:`eq_temperature`, sắp xếp các token theo thứ tự xác suất giảm dần, tính số lượng token dẫn đầu mà mỗi quy tắc cắt đang bật cho phép, giữ lại cận chặt nhất, chuẩn hóa lại rồi rút một token bằng bộ sinh số ngẫu nhiên NumPy `rng`.

<!--en:6ffea234-->
Hàm bọc `generate` đóng gói vòng lặp giải mã tự hồi quy: gọi `step_fn`, rút token kế tiếp bằng `sample_next` (chuyển tiếp mọi đối số từ khóa chọn chiến lược), nối vào chuỗi và dừng sớm nếu phát ra `eos_id`. Vì văn bản xuôi mở trong *The Time Machine* không có token kết thúc chuỗi, các ví dụ của chúng ta sẽ sinh một số lượng token cố định.

<!--en:02e37da8-->
Một phân phối minh họa năm token có các xác suất $0.45, 0.25, 0.15, 0.10$ và $0.05$ cho phép ta kiểm chứng trực tiếp từng ngưỡng cắt: top-$k$ với $k = 2$ chỉ giữ lại các token 0 và 1; top-$p$ với $p = 0.8$ giữ lại các token 0, 1 và 2 (có khối lượng tích lũy đạt $0.85$); còn min-$p$ với $p_{\min} = 0.5$ giữ lại các token có xác suất ít nhất bằng $0.5 \times 0.45 = 0.225$, tức cũng chính là hai token 0 và 1. Rút 1000 mẫu dưới từng quy tắc xác nhận chính xác miền giá trị hỗ trợ này.

<!--en:f4ee7f40-->
Đúng như kỳ vọng, mỗi quy tắc chỉ lấy mẫu nghiêm ngặt trên tập hỗ trợ còn sống sót của nó: các token 0 và 1 đối với top-$k$ và min-$p$, và các token từ 0 đến 2 đối với top-$p$.

<!--en:f8bd92cc-->
### Ngưỡng cắt trên mô hình đã huấn luyện

<!--en:4c4c2c5a-->
Để thấy ba quy tắc này vận hành ra sao trên một mô hình ngôn ngữ thực tế, hãy vẽ phân phối token kế tiếp đã sắp xếp của mạng RNN ngay sau tiền tố `"The Time Traveller"` trên hệ trục log–log. Nhìn theo cách này, mỗi quy tắc cắt tỉa đều mang một ý nghĩa hình học hết sức sáng sủa: top-$k$ kẻ một đường thẳng đứng cố định tại hạng $k$ bất kể hình dạng đường cong; top-$p$ kẻ đường thẳng đứng tại thứ hạng vừa đủ tích lũy khối lượng xác suất $p$; còn min-$p$ kẻ một đường *nằm ngang* ở mức $p_{\min}$ nhân với xác suất đỉnh, tự động nâng lên hay hạ xuống theo độ tự tin của mô hình. Mọi token nằm bên phải đường cắt dọc hoặc nằm bên dưới đường cắt ngang đều bị tỉa bỏ.

<!--en:c1bb947f-->
Trên hệ trục log–log, các xác suất đã sắp xếp giảm đều đặn từ khoảng giữa $0.1$ và $0.25$ tại hạng 1 xuống khoảng $10^{-3}$ gần hạng 100 trước khi lao dốc đứng hơn trên hàng trăm token còn lại, chính là phần đuôi xác suất thấp mênh mông mà phép cắt ngưỡng loại bỏ. Để quan sát mức độ thích nghi của từng quy tắc trước độ tự tin của mô hình, ta so sánh `"The Time Traveller"` với tiền tố ngắn hơn là `"The Time"`, vốn được nối tiếp ngay bởi `" Traveller"` trong 11 trên 13 lần xuất hiện khắp cuốn tiểu thuyết và do đó tạo ra một phân phối nhọn vọt.

<!--en:f5f10d10-->
Trong khi top-$k$ cứng nhắc giữ đúng 20 token bất kể ngữ cảnh, cả hai quy tắc thích nghi đều co hẹp mạnh ngay khi mô hình tự tin: sau `"The Time"`, nơi token dẫn đầu chiếm ưu thế áp đảo, cả hai đều cắt tỉa quyết liệt, với min-$p$ chỉ giữ lại vỏn vẹn vài ứng viên. Tuy nhiên, khi mô hình phân vân sau `"The Time Traveller"`, hai quy tắc bắt đầu tách biệt nhau: top-$p$ buộc phải vươn sâu xuống phần đuôi mới gom đủ 90% khối lượng xác suất, chấp nhận tới hơn một trăm token mà phần lớn từng token lẻ chưa nổi 1%, trong khi min-$p$ chỉ neo trực tiếp vào ứng viên dẫn đầu nên giữ tối đa vài chục token nằm trong phạm vi một phần hai mươi xác suất đỉnh.

<!--en:62eec77a-->
### So sánh các chiến lược trên cùng một tiền tố

<!--en:50395db5-->
Hãy kiểm tra những đoạn viết tiếp thực tế do từng chiến lược sinh ra, bắt đầu với co giãn nhiệt độ thuần túy tại $\tau = 0.5$, $1.0$ và $2.0$.

<!--en:d6bd7bf6-->
Tại $\tau = 0.5$, bộ lấy mẫu thận trọng bám sát các token xác suất cao; tại $\tau = 1.0$, đầu ra trở nên đa dạng hơn rõ rệt và đôi lúc trượt sang những từ ghép vụng về; còn tại $\tau = 2.0$, việc làm phẳng phân phối để mặc các token ở đuôi tràn ngập luồng sinh, phá vỡ tiếng Anh và thậm chí phát ra những chuỗi byte không tạo thành ký tự UTF-8 hợp lệ. Tiếp theo, ta đối chiếu trực diện các chiến lược giải mã chính trên cùng một prompt ở thiết lập thông dụng của chúng.

<!--en:18aaf663-->
Lẽ tự nhiên, một mạng RNN một tầng nhỏ bé chỉ huấn luyện trên một cuốn tiểu thuyết ngắn không thể viết ra văn xuôi hoàn mỹ dưới bất kỳ bộ giải mã nào, và một mẫu đơn lẻ cho mỗi quy tắc cũng là bằng chứng còn nhiều nhiễu. Dù vậy, sự tương phản định tính là không thể nhầm lẫn: giải mã tham lam hoàn toàn tất định và rơi ngay vào chu trình lặp lại, trong khi mọi bộ lấy mẫu đều sinh ra văn bản mới mẻ, không lặp vòng ở mỗi lần gọi. Trong thực tế, việc kết hợp mức nhiệt độ vừa phải với cắt ngưỡng top-$p$ hoặc min-$p$ giúp cân bằng tốt độ trôi chảy với tính đa dạng và đóng vai trò cấu hình mặc định cho bài toán sinh văn bản mở.

<!--en:0e60f4c1-->
## Đánh giá và chi phí

<!--en:9b628c08-->
### Chất lượng văn bản sinh ra

<!--en:9abb864c-->
Ngoài việc đọc lướt từng đoạn văn bằng mắt thường, làm thế nào để ta so sánh các chiến lược giải mã một cách có hệ thống? Perplexity không thể trả lời câu hỏi này: perplexity đánh giá bản thân *mô hình* trên văn bản tách riêng do con người viết chứ không đánh giá một quy tắc giải mã cụ thể, và việc chấm điểm các mẫu văn bản tự sinh bằng chính hàm hợp lý của mô hình sẽ mặc nhiên trao ngôi thắng cuộc cho các phương pháp cực đại hóa một cách luẩn quẩn, mặc dù phương pháp lấy mẫu vốn chủ đích đánh đổi xác suất đỉnh để đổi lấy sự đa dạng.

<!--en:dd3e4cc7-->
Dẫu vậy, các phép chẩn đoán tự động vẫn có thể chỉ đích danh những chế độ thất bại cụ thể. Để định lượng hiện tượng lặp từ, ta sử dụng chỉ số *distinct-3* – tỷ số giữa số lượng cụm 3-gram phân biệt trên tổng số cụm 3-gram trong đoạn văn tiếp nối được sinh ra; chỉ số này bằng 1 khi không có chuỗi ba token nào lặp lại và tiến về 0 khi văn bản bị khóa cứng vào một vòng lặp chu kỳ. Dưới đây, ta sinh các đoạn tiếp nối dài 100 token từ 20 tiền tố kiểm định ngẫu nhiên dài sáu token bằng giải mã tham lam, tìm kiếm chùm ($w = 4$) và từng bộ lấy mẫu, đồng thời báo cáo cả log-xác suất trung bình trên mỗi token theo mô hình lẫn giá trị distinct-3 trung bình.

<!--en:853abca4-->
Hai thước đo kéo rõ rệt về hai chiều trái ngược nhau. Cả hai chiến lược cực đại hóa đều đạt log-xác suất trên mỗi token cao hơn hẳn mọi bộ lấy mẫu (trong đó tìm kiếm chùm thường nhỉnh hơn đôi chút so với giải mã tham lam), thế nhưng điểm distinct-3 của chúng lại lao dốc vì lặp lại phần lớn các cụm 3-gram. Cả bốn bộ lấy mẫu đều đạt distinct-3 xấp xỉ 1, tái hiện ở quy mô thu nhỏ chính sự đánh đổi giữa độ hợp lý và độ đa dạng mà :citet:`Holtzman.Buys.Du.ea.2020` đã ghi nhận.

<!--en:7dceee42-->
Bên trong họ các phương pháp lấy mẫu, độ đa dạng gần như đạt ngưỡng bão hòa ở cả bốn quy tắc, trong khi log-xác suất trung bình mỗi token phân tách chúng rất rạch ròi. Lấy mẫu tổ tiên thuần túy ($\tau = 1$) chịu log-xác suất trung bình thấp nhất (khoảng $-4$ nat mỗi token), trong khi cả ba bộ lấy mẫu cắt cụt đuôi đều nâng cao độ hợp lý đáng kể mà không phải hy sinh distinct-3. Thống nhất với số lượng token giữ lại ở phần trước, top-$p$ ($0.9$) nằm gần lấy mẫu thuần túy nhất vì giữ lại miền giá đỡ rộng nhất, còn top-$k$ ($20$) và min-$p$ ($0.05$) tỉa mạnh tay hơn nên nâng log-xác suất mỗi token lên xấp xỉ trọn một nat – minh chứng trực tiếp rằng cơ chế cắt cụt phần đuôi vận hành đúng như thiết kế.

<!--en:b390c2f2-->
Các thước đo tự động như distinct-3 rất hữu ích để bắt những lỗi suy biến cụ thể, nhưng chúng không thể đo được tính mạch lạc, độ xác thực thông tin hay văn phong. Suy cho cùng, sinh văn bản mở vẫn phải do người đọc thực sự (hoặc các bộ đánh giá đại diện đã hiệu chuẩn) thẩm định, còn những tác vụ có ràng buộc kèm đáp án tham chiếu như dịch máy có thể đo đối chiếu với đầu ra chuẩn. Tóm lại, perplexity dẫn dắt việc lựa chọn *mô hình*, còn thị hiếu con người hoặc các bộ dữ liệu chuẩn chuyên biệt cho từng tác vụ dẫn dắt việc lựa chọn *bộ giải mã*.

<!--en:caeb89ac-->
### Chi phí sinh chuỗi

<!--en:4b9d2b19-->
Vì ta giữ `step_fn` ở dạng phi trạng thái để nó có thể bọc bất kỳ mô hình tự hồi quy nào, mỗi token mới sinh ra đều buộc mạng RNN chạy lại trên *toàn bộ* tiền tố từ đầu, khiến việc sinh đoạn tiếp nối dài $T$ token tiêu tốn $O(T^2)$ lần cập nhật ô nhớ. Quá trình sinh tự hồi quy tự bản chất cũng mang tính *tuần tự*: khác với lúc huấn luyện theo teacher forcing vốn biết trước toàn bộ các vị trí, token thứ $t + 1$ không thể được chấm điểm khi token thứ $t$ chưa được chọn xong. Dù sự phụ thuộc tuần tự đó là bất khả kháng, phần tính toán lại bậc hai kia hoàn toàn không cần thiết đối với RNN: bởi trạng thái ẩn vốn đã tóm lược toàn bộ tiền tố, việc truyền tiếp trạng thái đó từ bước này sang bước kế tiếp (như hàm `predict` đã làm trong :numref:`sec_rnn-scratch`) giúp hạ chi phí xuống đúng một lần cập nhật ô nhớ cho mỗi token, độc lập với chiều dài chuỗi. Những mô hình không có trạng thái hồi tiếp tránh việc tính lại tương tự bằng cách lưu đệm các đại lượng đã tính cho từng token quá khứ, đổi lại bằng chi phí bộ nhớ tăng dần theo độ dài tiền tố (:numref:`chap_attention`).

<!--en:6b36e163-->
Chi phí tính toán hằng số và bộ nhớ hằng số trên mỗi token sinh ra là lợi thế hiệu năng đặc trưng của các mô hình ngôn ngữ hồi tiếp. Thế nhưng chính trạng thái kích thước cố định đó cũng là nút thắt cổ chai của mô hình, ép mọi thông tin cần ghi nhớ từ tiền tố phải chui qua vỏn vẹn 128 con số dấu phẩy động (:numref:`subsec_rnn-constant-memory`). Không một thủ thuật giải mã nào có thể vắt ra sự tinh tế từ một mô hình mà bản thân phân phối token kế tiếp đã thất bại trong việc nắm bắt cấu trúc tầm xa – tuy nhiên, nhờ các bộ giải mã của ta đối xử với mô hình thuần túy như một hộp đen, mọi thuật toán xây dựng tại đây đều chuyển giao nguyên vẹn sang những mô hình mạnh hơn rất nhiều.

<!--en:b8e3a8a0-->
Đến đây, Phần *Cơ bản* khép lại ngay tại một ranh giới kiến trúc sắc nét. Mạng RNN của chúng ta dự đoán văn bản từng token một với chi phí hằng số, nhưng trên thực tế nó chỉ khai thác hiệu quả hai hoặc ba token lịch sử gần nhất (:numref:`sec_rnn-scratch`), và với các gradient bị triệt tiêu chỉ sau vài bước (:numref:`sec_bptt`) thì nó hầu như không có cơ hội học cách tận dụng xa hơn thế. Từ đây mở ra hai hướng đi tiếp. Hướng thứ nhất giữ lại trạng thái kích thước cố định nhưng thiết kế lại phép hồi tiếp để gradient sống sót qua những chân trời dài (:numref:`chap_modern_rnn`). Hướng thứ hai từ bỏ hoàn toàn phép nén kích thước cố định, giữ lại biểu diễn của mọi token quá khứ và thực hiện chú ý trực tiếp trên toàn bộ chúng với chi phí tăng theo độ dài chuỗi – chính là cơ chế *chú ý* (:numref:`chap_attention`) nằm ở trái tim của các mô hình ngôn ngữ lớn hiện đại. Dù bên dưới là kiến trúc nào đi nữa, các bộ tách token từ con, cách đánh giá theo số bit trên mỗi byte và các thuật toán giải mã của chương này đều được kế thừa trực tiếp.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:afbbd661-->
Giải mã chuyển hóa các phân phối dự đoán token kế tiếp của mô hình ngôn ngữ thành những chuỗi token cụ thể. Các phương pháp cực đại hóa tìm kiếm đầu ra có xác suất cao: giải mã tham lam chốt lựa chọn cục bộ ở từng bước nên mắc cả tính thiển cận lẫn vòng lặp lặp từ, trong khi tìm kiếm chùm theo dõi $w$ giả thuyết đứng đầu với chi phí gấp $w$ lần (kết hợp chuẩn hóa độ dài khi ứng viên có thể kết thúc sớm) và phát huy thế mạnh trên những tác vụ có ràng buộc với không gian đầu ra hẹp. Đối với bài toán sinh mở, việc lấy mẫu bảo toàn độ đa dạng tự nhiên, còn phép co giãn theo nhiệt độ (:eqref:`eq_temperature`) cùng kỹ thuật cắt cụt đuôi qua top-$k$, top-$p$ hoặc min-$p$ ngăn các token xác suất thấp ở phần đuôi làm chệch hướng chuỗi sinh – tạo ra văn bản đạt độ đa dạng distinct-3 ngang với lấy mẫu thuần túy nhưng có xác suất hợp lý cao hơn hẳn. Cuối cùng, perplexity đánh giá mô hình chứ không đánh giá bộ giải mã, và việc truyền tiếp trạng thái ẩn hồi tiếp giúp loại bỏ chi phí tính lại $O(T^2)$ của lối giải mã phi trạng thái ngây thơ.

<!--en:2294243a-->
## Bài tập

<!--en:7ab29bc8-->
1. **Các tính chất của tìm kiếm chùm.**
    1. Xét độ rộng chùm bằng 2, bộ từ vựng năm token của :numref:`fig_beam-search` và quá trình sinh ba bước. Hãy gán các xác suất có điều kiện sao cho tìm kiếm chùm không trả về chuỗi ba token có xác suất cao nhất, rồi tính xác suất của cả hai chuỗi. Cách dựng của bạn cho thấy điều gì về cơ chế khiến tìm kiếm chùm bỏ lỡ chuỗi có xác suất lớn nhất?
    1. Độ rộng chùm nhỏ nhất bằng bao nhiêu để bảo đảm tìm kiếm chùm qua $T$ bước luôn trả về chuỗi có xác suất cao nhất trong toàn bộ $|\mathcal{V}|^T$ chuỗi, bất kể mô hình có phân phối ra sao?
    1. Giả sử $w \leq |\mathcal{V}|$ và không có token kết thúc chuỗi nào xuất hiện. Hãy đếm số lần gọi `step_fn` mà `beam_search` thực hiện trong $T$ bước. Đồng thời hãy đếm số lần gọi mà thuật toán tìm kiếm vét cạn thực hiện khi đánh giá mỗi tiền tố đúng một lần. Tính giá trị cụ thể của cả hai số đếm khi $|\mathcal{V}| = 1{,}027$, $T = 50$ và $w = 4$.

<!--en:48af1f40-->
1. [code] **Chuẩn hóa độ dài.** Hãy chạy `beam_search` với $w = 4$ để sinh tối đa 40 token nối tiếp sau `'The Time Traveller'` và `'It seemed to me that'`. Truyền định danh của ký tự xuống dòng `data.tokenizer.encode('\n')[0]` vào `eos_id` và cho $\beta$ (đối số `alpha`) thay đổi qua $\{0, 0.75, 1.5\}$. Hãy so sánh độ dài cùng tổng log-xác suất của các ứng viên chiến thắng và giải thích xu hướng thu được bằng :eqref:`eq_beam-search-score`.

<!--en:253af518-->
1. **Cắt cụt đuôi dưới tác động của nhiệt độ.** Hàm `sample_next` áp dụng mọi ngưỡng cắt lên phân phối đã co giãn nhiệt độ $P_\tau$ của :eqref:`eq_temperature`. Hãy viết lại điều kiện min-$p$ là $P_\tau(x \mid x_{<t}) \geq p_{\min} \max_{x'} P_\tau(x' \mid x_{<t})$ thành một điều kiện trên các xác suất gốc chưa qua nhiệt độ. Với phân phối năm token gồm 0.45, 0.25, 0.15, 0.10, 0.05, hãy tìm tập các token được giữ lại bởi top-$k$ với $k = 2$, top-$p$ với $p = 0.85$ và min-$p$ với $p_{\min} = 0.5$ tại nhiệt độ $\tau = 2$. Quy tắc nào trong ba quy tắc luôn giữ lại cùng một tập token ở mọi mức nhiệt độ?

<!--en:12cbddb1-->
1. [code] **So sánh top-$p$ và min-$p$.** ● Tại $\tau = 1.5$, hãy quét tham số $p$ của top-$p$ và $p_{\min}$ của min-$p$ trên một lưới giá trị. Ứng với mỗi cấu hình, hãy sinh các đoạn tiếp nối dài 50 token cho năm tiền tố tự chọn và ghi lại hai giá trị trung bình trên các token sinh ra: số lượng token mà quy tắc giữ lại và log-xác suất của token được rút theo mô hình gốc chưa co giãn nhiệt độ. Hãy vẽ giá trị trung bình thứ hai theo giá trị trung bình thứ nhất, mỗi quy tắc một đường cong. Ở cùng số lượng token giữ lại trung bình, quy tắc nào rút ra những token có xác suất cao hơn? Hãy đối chiếu kết quả của bạn với phát hiện của :citet:`Nguyen.Baker.Neo.ea.2025`.

<!--en:059c475b-->
1. [code] **Chi phí hằng số trên mỗi token.** ● Hàm `step_fn` chạy lại mạng trên toàn bộ tiền tố cho mỗi token sinh ra, khiến đoạn tiếp nối dài $T$ token tốn $O(T^2)$ lần cập nhật ô nhớ (:numref:`subsec_cost-of-generation`).
    1. Hãy viết một hàm có trạng thái thay thế cho `step_fn` biết lưu giữ trạng thái ẩn của `model.rnn` và chỉ nhận vào token mới nhất, sao cho mỗi lời gọi chỉ thực hiện đúng một lần cập nhật ô nhớ. Hãy kiểm chứng rằng `generate` sinh ra cùng một đoạn tiếp nối tham lam ở cả hai phiên bản.
    1. Hãy đo thời gian chạy của `generate` khi sinh 50, 200 và 800 token ở cả hai phiên bản. Từ tỷ số thời gian, hãy ước tính quy luật tăng thời gian theo số lượng token của từng phiên bản và giải thích bất kỳ độ lệch nào so với tốc độ tăng bậc hai và tuyến tính mà số lần cập nhật ô nhớ dự báo.
    1. Vì sao không thể áp dụng trực tiếp ngay hàm thay thế đó vào `beam_search`, và cần bổ sung cơ chế quản lý trạng thái như thế nào để nó hoạt động được?

<!--en:53a0047d-->
[Thảo luận](https://d2l.discourse.group/t/338)

<!--en:e51f0e77-->
Giải mã và sinh văn bản<br>**tìm kiếm tham lam · tìm kiếm chùm và chuẩn hóa độ dài · co giãn nhiệt độ · lấy mẫu top-k, hạt nhân (top-p) và min-p · distinct-n và độ phức tạp**

<!--en:382a8777-->
::: {.slide title="Bài toán giải mã: 10¹⁵⁰ phần viết tiếp ứng viên"}

<!--en:6a8b1bbc-->
[Động lực và không gian tìm kiếm tổ hợp]{.kicker}

<!--en:733a6174-->
- **Cực đại hóa toàn cục chính xác là bất khả thi:** Trên từ vựng BPE 1027 token và tầm nhìn 50 token, tồn tại tới $1027^{50} > 10^{150}$ cách viết tiếp, không bộ giải mã nào có thể duyệt hết cây tìm kiếm.

<!--en:487ca1bd-->
- **Thế lưỡng nan giữa cực đại hóa và lấy mẫu:** Chọn argmax tham lam nhanh chóng nhốt bộ sinh vào vòng lặp tất định, trong khi lấy mẫu không cắt tỉa lại rút phải các token đuôi xác suất thấp làm trệch hướng cả đoạn văn.

<!--en:e8e02fea-->
::: {.slide title="Hai họ bộ giải mã: cực đại hóa so với lấy mẫu"}

<!--en:84ed5415-->
[Lựa chọn bộ giải mã theo đặc thù tác vụ]{.kicker}

<!--en:425a8216-->
Việc nên tìm kiếm chuỗi có xác suất cao hay lấy mẫu ngẫu nhiên phụ thuộc căn bản vào **entropy của tác vụ đích**:

<!--en:f3c1f84e-->
- **Các bộ giải mã cực đại hóa (tham lam và tìm kiếm chùm):** Xấp xỉ $\operatorname*{argmax}_{x_{1:T}} P(x_{1:T})$. Tốt nhất cho **các tác vụ có ràng buộc chặt, entropy thấp** (nhận dạng tiếng nói, dịch máy, OCR) nơi đầu vào chỉ chấp nhận một dải hẹp các đầu ra đúng.

<!--en:c3b39c67-->
- **Các bộ giải mã lấy mẫu có cắt ngưỡng (nhiệt độ, top-$k$, top-$p$, min-$p$):** Nắn lại hoặc cắt bỏ phần đuôi xác suất thấp kém tin cậy của $P(x_t \mid x_{<t})$ rồi rút mẫu ngẫu nhiên. Là tiêu chuẩn cho **sinh văn bản mở** (hội thoại, viết sáng tạo) nơi mô hình hiệu chỉnh tốt dàn trải xác suất trên nhiều hướng viết tiếp hợp lệ.

<!--en:06a3d771-->
::: {.slide title="Giao diện logit token kế tiếp độc lập với kiến trúc mô hình"}

<!--en:a4cfca2d-->
[Ranh giới bộ giải mã thống nhất]{.kicker}

<!--en:fec58a6a-->
Mọi thuật toán giải mã trong mục này tương tác với mô hình ngôn ngữ RNN đã huấn luyện (`RNNLM`, $d = 512, h = 128$, perplexity kiểm định $\approx 60$) chỉ thông qua hàm hộp đen `step_fn(ids) -> logits` trả về vector NumPy 1D có độ dài $|\mathcal{V}| = 1{,}027$:

<!--en:b9eb8441-->
- **Bất biến theo kiến trúc và framework:** Vì `step_fn` nhận danh sách số nguyên chỉ số token và trả về các logit của token kế tiếp dưới dạng mảng NumPy, đúng cùng mã nguồn giải mã đó điều khiển được cả RNN, mô hình không gian trạng thái lẫn Transformer trên mọi framework.

<!--en:6d5809a0-->
::: {.slide title="Giải mã tham lam và cái bẫy thiển cận"}

<!--en:7e9b065b-->
[Họ cực đại hóa I: tìm kiếm tham lam]{.kicker}

<!--en:bf9249cd-->
- **Một lần gọi mô hình cho mỗi token:** Tất định và nhanh chóng, cam kết không thể đảo ngược vào token đứng đầu ở từng bước.

<!--en:86283f26-->
- **Vì sao argmax cục bộ lại thiển cận:** Chốt chọn $A$ ở bước 1 ($0.50 > 0.40$) dẫn tới bước 2 phân tán ($0.50 \times 0.30 = 0.15$), cắt mất nhánh $B$ vốn có phần nối tiếp chắc chắn đạt $0.40 \times 0.90 = 0.36$ (cao gấp $2.4\times$).

<!--en:1840bcec-->
::: {.slide title="Thoái hóa văn bản nơ-ron: các chu trình giới hạn tất định"}

<!--en:b898b6fc-->
[Vì sao các chuỗi sinh tham lam bị lặp vòng]{.kicker}

<!--en:6dff4cdc-->
Chạy giải mã tham lam 50 token nối tiếp sau `'The Time Traveller'` và `'It seemed to me that'` bộc lộ chế độ lỗi thứ hai còn nghiêm trọng hơn của nó là **lặp vòng bất tận**:

<!--en:0beb3d70-->
- **Các điểm hút không gian trạng thái tất định:** Trong mạng RNN tự hồi quy dưới giải mã tham lam, cả $\mathbf{H}_t = g(\mathbf{H}_{t-1}, x_t)$ lẫn $x_t = \operatorname*{argmax} \mathbf{O}_{t-1}$ đều là các ánh xạ tất định. Một khi quỹ đạo đáp xuống gần một trạng thái ẩn mà nó từng đi qua vài token trước đó, nó bị khóa chặt về mặt toán học vào chu trình giới hạn tuần hoàn mãi mãi.

<!--en:86dc4ffd-->
- **Không chỉ là nhược điểm của RNN nhỏ:** Holtzman và cộng sự (2020) đã chỉ ra đúng hiện tượng **thoái hóa văn bản nơ-ron** này trên GPT-2 Large (774M tham số) mỗi khi văn bản mở được giải mã bằng cực đại hóa hợp lý.

<!--en:c195cb3a-->
::: {.slide title="Tìm kiếm chùm: giữ lại top-w giả thuyết từng phần"}

<!--en:c03324e3-->
[Họ cực đại hóa II: tìm kiếm chùm]{.kicker}

<!--en:086e105d-->
**Tìm kiếm chùm** giảm nhẹ tính thiển cận của giải mã tham lam bằng cách duy trì một chùm gồm $w$ tiền tố từng phần có điểm cao nhất tại mọi bước (với **độ rộng chùm** $w = 1$ thu lại tìm kiếm tham lam và $w \to \infty$ tiến tới tìm kiếm vét cạn):

<!--en:b8a8db5a-->
- **Vòng lặp mở rộng và cắt tỉa (độ rộng $w = 2$, $|\mathcal{V}| = 5$):**
  1. **Bước 1:** Giữ lại $w = 2$ token đầu tiên có xác suất cao nhất ($A$ và $C$).
  2. **Bước 2:** Mở rộng mỗi nhánh đang hoạt động ra toàn bộ $|\mathcal{V}|$ token ($w|\mathcal{V}| = 10$ ứng viên), chấm điểm bằng tổng log-xác suất tích lũy $\log P(x_1) + \log P(x_2 \mid x_1)$, rồi tỉa gọn về top $w = 2$ ($AB$ và $CE$).
  3. **Bước $T$:** Tổng số lần tính điểm co giãn tuyến tính theo $O(w|\mathcal{V}|T)$ ($5 + 10 + 10 = 25$ thay vì $|\mathcal{V}|^3 = 125$).

<!--en:552f8d43-->
::: {.slide title="Chuẩn hóa độ dài cho các nhánh dừng sớm"}

<!--en:67f853f9-->
[So sánh các giả thuyết có độ dài khác nhau]{.kicker}

<!--en:157714a7-->
- **Vì sao log hợp lý thô ($\beta = 0$) thiên vị chuỗi ngắn:** Mọi số hạng $\log P \le 0$ đều không dương, nên thêm token luôn làm giảm đơn điệu log-xác suất tích lũy và ưu ái việc phát `<eos>` quá sớm.

<!--en:9943224d-->
- **Số mũ nội suy $\beta \in [0, 1]$ (Wu và cộng sự, 2016):** $\beta \approx 0.75$ cân bằng giữa hợp lý tích lũy và trung bình trên mỗi token ($\beta = 1$).

<!--en:2645036f-->
::: {.slide title="Lập trình tìm kiếm chùm có chuẩn hóa độ dài"}

<!--en:98121462-->
[Lập trình từ đầu và đánh giá]{.kicker}

<!--en:ea32d07b-->
Mỗi nhánh chỉ có tối đa $w$ phương án mở rộng có thể sống sót, nên từng nhánh chỉ cần giữ lại top $w$ token của riêng nó:

<!--en:6a78f7c7-->
::: {.slide title="Lập trình tìm kiếm chùm có chuẩn hóa độ dài (tiếp)"}

<!--en:98121462-2-->
[Lập trình từ đầu và đánh giá]{.kicker}

<!--en:68b42c71-->
- **Hợp lý mô hình cao hơn nhưng vẫn lặp từ:** Mở rộng chùm từ $w = 1 \to 4$ tìm được các đoạn viết tiếp có tổng điểm log-xác suất cao hơn (điểm chuẩn hóa độ dài ít âm hơn), nhưng văn xuôi mở vẫn sụp vào các mệnh đề lặp lại.

<!--en:3fdbf6ef-->
::: {.slide title="Lấy mẫu tổ tiên và bài toán phần đuôi kém tin cậy"}

<!--en:43fe5c69-->
[Họ lấy mẫu: động lực]{.kicker}

<!--en:27761e91-->
- **Vì sao lấy mẫu thuần túy bị trệch hướng (Holtzman và cộng sự, 2020):** Hàm softmax gán xác suất dương cho toàn bộ $|\mathcal{V}| = 1{,}027$ token. Ngay sau `'The Time Traveller'`, 140–174 token có xác suất cao nhất nắm giữ $90\%$ khối lượng; khoảng $\sim 850$–890 token đuôi vô lý còn lại chia nhau **tới $10\%$ xác suất ở mọi bước**.

<!--en:9d242715-->
- **Lỗi tích lũy qua 50 bước:** Với tỷ lệ bốc trúng đuôi $10\%$ mỗi bước, chỉ $(1 - 0.1)^{50} \approx 0.005$ số lượt sinh 50 token tránh được việc rút phải một token đuôi làm hỏng ngữ cảnh phía sau.

<!--en:a50fdd45-->
::: {.slide title="Co giãn nhiệt độ: điều chỉnh entropy của softmax"}

<!--en:deed951b-->
[Điều khiển lấy mẫu I: nhiệt độ]{.kicker}

<!--en:4ddd5f76-->
**Co giãn nhiệt độ** chia vector logit $\mathbf{o} \in \mathbb{R}^{|\mathcal{V}|}$ cho $\tau > 0$ trước khi đưa qua softmax:

<!--en:09de5c76-->
- **Ba chế độ:** $\tau \to 0^+$ hội tụ về argmax tham lam tất định; $\tau = 1$ thu lại lấy mẫu tổ tiên nguyên bản; $\tau > 1$ làm phẳng phân phối về phía phân phối đều (tại $\tau = 2.0$, các byte ở đuôi phá vỡ tiếng Anh và cả chuẩn UTF-8 hợp lệ).

<!--en:bfc1116f-->
- **Vì sao chỉ dùng nhiệt độ là công cụ quá thô:** Hạ thấp $\tau$ (ví dụ $\tau = 0.5$) chỉ dập được phần đuôi kém tin cậy bằng cái giá đè bẹp luôn tính đa dạng giữa 3–5 token hợp lý đứng đầu.

<!--en:01ad918e-->
::: {.slide title="Ba quy tắc cắt cụt phần đuôi: top-k, top-p và min-p"}

<!--en:d439d5db-->
[Điều khiển lấy mẫu II: cắt tỉa đuôi]{.kicker}

<!--en:e83c25f2-->
Thay vì làm biến dạng vùng đầu phân phối, **các bộ lấy mẫu có cắt ngưỡng** sắp xếp token theo thứ tự giảm dần $P(x_{(1)}) \ge P(x_{(2)}) \ge \cdots \ge P(x_{(|\mathcal{V}|)})$, gán bằng không cho mọi phần tử vượt quá hạng cắt $K$, chuẩn hóa lại vùng đầu còn giữ rồi lấy mẫu:

<!--en:c37bbcaf-->
| Quy tắc cắt ngưỡng | Tập hỗ trợ sống sót $\mathcal{S}$ | Phân phối minh họa $(0.45, 0.25, 0.15, 0.10, 0.05)$ | Khả năng thích nghi với entropy mô hình |

<!--en:ac77fc54-->
| **Top-$k$** (Fan và cộng sự, 2018) | Số hạng cố định: $\{x_{(1)}, \ldots, x_{(k)}\}$ | $k = 2 \implies \{0, 1\}$ (khối lượng $0.70$) | **Không (cứng nhắc):** Luôn giữ $k$ token dù entropy gần $0$ hay rất cao |

<!--en:28486a6e-->
| **Top-$p$ / hạt nhân** (Holtzman và cộng sự, 2020) | Tập đầu nhỏ nhất thỏa $\sum_{i=1}^K P(x_{(i)}) \ge p$ | $p = 0.80 \implies \{0, 1, 2\}$ (tích lũy $0.85 \ge 0.80$) | **Theo khối lượng tích lũy:** Thu hẹp khi nhọn, mở rộng khi phẳng |

<!--en:3e64fabe-->
| **Min-$p$** (Nguyen và cộng sự, 2025) | Sàn tương đối: $\{x : P(x) \ge p_{\min}\,P(x_{(1)})\}$ | $p_{\min} = 0.50 \implies P(x) \ge 0.225 \implies \{0, 1\}$ | **Tương đối theo đỉnh:** Co giãn ngưỡng trực tiếp theo độ tự tin đỉnh $P(x_{(1)})$ |

<!--en:f65aa0b3-->
::: {.slide title="Bộ lấy mẫu hợp nhất có thể ghép nối trong mười lăm dòng mã"}

<!--en:c8bf2621-->
[Lập trình từ đầu]{.kicker}

<!--en:bc8537c5-->
Mỗi quy tắc đều quy về việc chọn số lượng token đầu bảng đã sắp xếp `keep` còn sống sót trước bước chuẩn hóa lại:

<!--en:76185249-->
::: {.slide title="Bộ lấy mẫu hợp nhất có thể ghép nối trong mười lăm dòng mã (tiếp)"}

<!--en:c8bf2621-2-->
[Lập trình từ đầu]{.kicker}

<!--en:0d683c4f-->
::: {.slide title="Góc nhìn hình học của các ngưỡng cắt trên mô hình đã huấn luyện"}

<!--en:15f6d797-->
[Trực quan hóa phép cắt ngưỡng trên hệ trục log–log]{.kicker}

<!--en:2d78347d-->
Vẽ các xác suất token kế tiếp đã sắp xếp của mạng RNN sau `'The Time Traveller'` trên hệ trục log–log mang lại ý nghĩa hình học trực quan cho từng quy tắc cắt:

<!--en:3ce6ad75-->
- **Cấu trúc vùng đầu so với phần đuôi:** Xác suất giảm thoai thoải qua các hạng $1\text{--}100$ ($\approx 0.1 \to 10^{-3}$) trước khi lao dốc xuống cái đuôi nhiễu dài 900 token.

<!--en:00c3c71b-->
- **Đường cắt dọc so với đường cắt ngang:**
  - **Top-$k$ ($k = 20$, nét đứt màu hồng sẫm):** Bức tường thẳng đứng cố định tại hạng 20.
  - **Top-$p$ ($p = 0.9$, màu lục):** Bức tường thẳng đứng đặt linh hoạt tại nơi diện tích tích lũy chạm mức $90\%$.
  - **Min-$p$ ($p_{\min} = 0.05$, màu đỏ):** Sàn nằm ngang ở mức $5\%$ đỉnh hạng 1 ($0.05\,P(x_{(1)})$); mọi điểm nằm dưới thanh ngang này đều bị cắt bỏ.

<!--en:ccb91191-->
::: {.slide title="Cách các ngưỡng cắt thích nghi phản ứng với độ tự tin của mô hình"}

<!--en:a769b164-->
[Ngữ cảnh nhọn chắc chắn so với ngữ cảnh phân vân]{.kicker}

<!--en:03b551d9-->
Đối chiếu tiền tố phân vân `'The Time Traveller'` với tiền tố rất dễ đoán `'The Time'` (vốn được nối tiếp bởi `' Traveller'` trong 11 trên 13 lần xuất hiện trong truyện) làm nổi bật hành vi của ba ngưỡng cắt qua các chế độ entropy:

<!--en:4d43d74a-->
- **Khi mô hình tự tin (`'The Time'`, $P_{\max}$ cao):** Top-$k = 20$ ngây thơ cho phép 19 token khó xảy ra lọt vào, trong khi cả top-$p$ lẫn min-$p$ đều co mạnh xuống chỉ còn vài ứng viên.

<!--en:ade848a3-->
- **Khi mô hình phân vân (`'The Time Traveller'`, vùng đầu phẳng):** Để gom đủ $90\%$ khối lượng xác suất, **top-$p = 0.9$ phải giữ khoảng 140–175 token, vươn sâu vào phần đuôi**, trong khi **min-$p = 0.05$ chỉ giữ những token nằm trong phạm vi kém đỉnh tối đa $20\times$** (khoảng từ 10 đến 30 lựa chọn hợp lý).

<!--en:5bd961bb-->
::: {.slide title="Đối chiếu trực diện văn bản sinh qua các chiến lược giải mã" layout="tall-output"}

<!--en:3661dca8-->
[So sánh định tính các chuỗi sinh]{.kicker}

<!--en:ad606adc-->
Sinh các đoạn nối tiếp dài 50 token từ `'The Time Traveller'` dưới giải mã tham lam, lấy mẫu thuần túy ($\tau = 1$) và ba bộ lấy mẫu có cắt ngưỡng cho thấy ngay sự cải thiện rõ rệt về mặt định tính:

<!--en:16aa8159-->
- **Phá vỡ chu trình lặp mà không sinh rác từ phần đuôi:** Giải mã tham lam khóa cứng vào vòng lặp tất định, lấy mẫu thuần túy ở $\tau = 1$ đôi lúc vấp phải các mảnh ghép từ con vô nghĩa, còn `top-k=20`, `top-p=0.9` và `min-p=0.05` đều tạo ra các đoạn nối tiếp đa dạng và không lặp vòng.

<!--en:4978ff99-->
::: {.slide title="Định lượng sự đánh đổi giữa độ hợp lý và độ đa dạng (distinct-3)"}

<!--en:dee4a510-->
[Đánh giá chuẩn có hệ thống trên 20 prompt]{.kicker}

<!--en:2be1a899-->
Để định lượng sự đánh đổi giữa **độ hợp lý theo mô hình** (log-xác suất trung bình trên mỗi token sinh ra) và **độ đa dạng từ vựng**, ta đo **$\textrm{distinct-}3$** (tỷ số cụm 3-gram phân biệt trên tổng số 3-gram, trong đó $1.00$ nghĩa là không lặp lại) qua 20 chuỗi sinh ngẫu nhiên dài 100 token:

<!--en:ff1fb113-->
- **Sự suy biến của cực đại hóa:** Giải mã tham lam và tìm kiếm chùm ($w = 4$) đạt log-xác suất mỗi token cao nhất ($\approx -1.5$ đến $-2.2$ nat, chùm cao hơn tham lam), nhưng điểm `distinct-3` lại sụp đổ ($\approx 0.15\text{--}0.30$) vì hơn $70\%$ đầu ra là các cụm 3-gram lặp đi lặp lại.

<!--en:81167cad-->
- **Điểm cân bằng của lấy mẫu cắt cụt đuôi:** Lấy mẫu thuần túy ($\tau = 1$) đạt `distinct-3` $\approx 0.99$ nhưng chịu độ hợp lý thấp ($\approx -4.0$ nat); `top-k=20` và `min-p=0.05` giữ độ đa dạng gần như y hệt (`distinct-3` $\approx 0.97\text{--}0.99$) đồng thời nâng log-xác suất mỗi token thêm trọn một nat ($\approx -2.9$ nat).

<!--en:632b4a2f-->
::: {.slide title="Vì sao perplexity đánh giá mô hình chứ không đánh giá bộ giải mã"}

<!--en:943cfd09-->
[Tách bạch chất lượng mô hình khỏi lựa chọn bộ giải mã]{.kicker}

<!--en:9f904d20-->
Một sai lầm phổ biến trong mô hình hóa ngôn ngữ là dùng perplexity (hoặc log hợp lý của mô hình trên văn bản tự sinh) để xếp hạng các thuật toán giải mã:

<!--en:87baffb2-->
- **Perplexity chấm điểm mô hình trên văn bản của con người:** $\textrm{PPL} = \exp(-\frac{1}{T}\sum_t \log P(x_t \mid x_{<t}))$ đánh giá lượng xác suất mà phân phối của mô hình gán cho **các đoạn văn chuẩn tách riêng** trước khi bất kỳ bộ giải mã nào được gọi tới.

<!--en:59ed3865-->
- **Vì sao độ hợp lý trên văn bản tự sinh mang tính luẩn quẩn:** Chấm điểm đầu ra tự sinh bằng $\frac{1}{T}\sum_t \log P(\hat{x}_t \mid \hat{x}_{<t})$ sẽ luôn tôn vinh giải mã tham lam hoặc tìm kiếm chùm là "người chiến thắng", ngay cả khi văn bản thu được chỉ là vòng lặp suy biến (`"and the time traveller and the time traveller..."`).

<!--en:72463ab3-->
- **Đánh giá bộ giải mã đúng cách:** Dùng chẩn đoán bề mặt (`distinct-n`, tỷ lệ lặp) để bắt lỗi suy biến, dùng thước đo có tham chiếu (BLEU, COMET, WER) cho tác vụ có ràng buộc, và dùng đánh giá mù của con người (hoặc giám khảo đã hiệu chuẩn) cho bài toán sinh mở.

<!--en:28fc4d68-->
::: {.slide title="Độ phức tạp suy luận: phi trạng thái O(T²) so với lưu trạng thái O(T)"}

<!--en:372b3dfb-->
[Chi phí hệ thống của quá trình sinh tự hồi quy]{.kicker}

<!--en:c61c7b41-->
- **Tính lại tiền tố phi trạng thái (`step_fn(ids)`):** Chạy lại mạng trên toàn bộ $x_{1:t}$ ở bước $t$ tốn $\sum_{t=1}^T t = O(T^2)$ lần cập nhật ô nhớ.

<!--en:88289b0e-->
- **Truyền tiếp trạng thái hồi tiếp (`predict`):** Đưa $\mathbf{H}_{t-1} \in \mathbb{R}^h$ sang bước kế tiếp chỉ tốn **1 lần cập nhật ô nhớ mỗi token** (tổng $O(T)$) cùng bộ nhớ trạng thái cố định $512$ byte ở mọi độ dài chuỗi.

<!--en:1e1e25d2-->
- **Chân trời tiếp theo (các chương từ §{num:chap_attention} đến §{num:chap_modern_rnn}):** Nâng cấp $\mathbf{H}_t$ bằng cổng/SSM để gradient sống sót trong không gian $O(1)$ (§{chap_modern_rnn}), hoặc giữ lại toàn bộ vector K/V quá khứ qua cơ chế tự chú ý với chi phí bộ nhớ $O(T)$ (§{chap_attention}–§{num:chap_transformers}).

<!--en:c7f49bfa-->
::: {.slide title="Kiểm tra khái niệm: tìm kiếm chùm, ngưỡng cắt và độ phức tạp"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:0cb208d9-->
Hãy kiểm tra mức độ nắm vững các thuật toán giải mã và đặc tính tính toán của chúng:

<!--en:a02a797a-->
1. **Số lần gọi hàm trong tìm kiếm chùm:** Với kích thước từ vựng $|\mathcal{V}| = 1{,}027$, độ dài sinh $T = 50$ và độ rộng chùm $w = 4$ (giả sử không gặp `<eos>` sớm), `beam_search` gọi `step_fn` bao nhiêu lần qua 50 bước, so với tìm kiếm vét cạn trên toàn bộ $|\mathcal{V}|^T$ chuỗi?

<!--en:b0675967-->
2. **Top-$p$ so với min-$p$ trên phân phối nhọn:** Giả sử tại bước $t$, token đứng đầu có xác suất $P(x_{(1)}) = 0.95$, token đứng thứ nhì có $P(x_{(2)}) = 0.04$ và 1025 token còn lại chia nhau $0.01$. Chính xác những token nào được giữ lại dưới (a) top-$p$ với $p = 0.90$ so với (b) min-$p$ với $p_{\min} = 0.05$?

<!--en:bdbca0f0-->
3. **Tính bất biến theo nhiệt độ của ngưỡng cắt:** `sample_next` áp dụng top-$k$, top-$p$ và min-$p$ *sau* bước co giãn nhiệt độ $P_\tau(x) \propto P(x)^{1/\tau}$. Quy tắc nào trong ba quy tắc giữ lại **chính xác cùng một tập giá đỡ các token** ở mọi mức nhiệt độ $\tau > 0$?

<!--en:ff395747-->
::: {.slide title="Kiểm tra khái niệm: tìm kiếm chùm, ngưỡng cắt và độ phức tạp (đáp án)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:3491b2b0-->
1. **`beam_search` thực hiện $1 + 49 \times 4 = 197$ lời gọi `step_fn`** (1 lời gọi trên prompt ban đầu ở bước 1, sau đó $w = 4$ lời gọi mỗi bước cho các bước $2, \ldots, 50$, chấm điểm $1027 + 49 \times 4 \times 1027 = 202{,}319$ phương án mở rộng), so với $> 10^{150}$ chuỗi của tìm kiếm vét cạn.

<!--en:3ed3a13a-->
2. **(a) Top-$p$ ($p = 0.90$) chỉ giữ lại đúng $1$ token ($x_{(1)}$)** vì riêng $0.95 \ge 0.90$ đã vượt ngưỡng, hành xử thuần túy tham lam và loại luôn ứng viên về nhì có xác suất $4\%$. **(b) Min-$p$ ($p_{\min} = 0.05$) giữ lại $1$ token ($x_{(1)}$)** vì ngưỡng cắt là $0.05 \times 0.95 = 0.0475 > 0.04$ (và sẽ giữ thêm cả $x_{(2)}$ bất cứ khi nào $P(x_{(2)}) \ge 0.0475$).

<!--en:d384d9c4-->
3. **Top-$k$ bất biến với mọi $\tau > 0$:** Vì ánh xạ $p \mapsto p^{1/\tau}$ đồng biến ngặt với mọi $\tau > 0$ nên nó bảo toàn thứ tự xếp hạng của toàn bộ token, do đó $k$ token dẫn đầu không bao giờ thay đổi (ngược lại, top-$p$ và min-$p$ thay đổi kích thước miền giá đỡ khi $\tau$ làm phẳng hoặc làm nhọn phân phối).

<!--en:6f976ef6-->
::: {.slide title="Tóm tắt: so sánh các chiến lược giải mã"}

<!--en:408fcbdb-->
[Các ý chính của mục]{.kicker}

<!--en:a28594fa-->
| Chiến lược | Quy tắc chọn / cắt cụt | Siêu tham số chính | Mức thích nghi với hình dạng phân phối | Số lần gọi mô hình mỗi bước | Ứng dụng chính và chế độ thất bại |

<!--en:88b79d39-->
| **Giải mã tham lam** | $x_t = \operatorname*{argmax}_{x} P(x \mid x_{<t})$ | Không có ($\tau = 0$) | Tất định tại một đỉnh duy nhất | $1$ | Đường cơ sở nhanh; thiển cận và dễ kẹt vào vòng lặp tất định |

<!--en:92908a68-->
| **Tìm kiếm chùm** | Giữ $w$ tiền tố đầu theo $\frac{1}{T^\beta}\sum \log P$ | Độ rộng $w$, số mũ độ dài $\beta \approx 0.75$ | Theo dõi song song $w$ nhánh | $w$ | Chuẩn mực cho tác vụ có ràng buộc (dịch máy, nhận dạng tiếng nói); vẫn lặp trên văn bản mở |

<!--en:891be1ca-->
| **Lấy mẫu có nhiệt độ** | Lấy mẫu từ $P_\tau(x) \propto \exp(o_x / \tau)$ | Nhiệt độ $\tau > 0$ | Làm nhọn ($\tau < 1$) hoặc làm phẳng ($\tau > 1$) đồng đều | $1$ | Điều chỉnh entropy toàn cục; hạ nhiệt phần đuôi cũng triệt tiêu luôn độ đa dạng phần đầu |

<!--en:d211dd93-->
::: {.slide title="Tóm tắt: so sánh các chiến lược giải mã (tiếp)"}

<!--en:408fcbdb-2-->
[Các ý chính của mục]{.kicker}

<!--en:a28594fa-2-->
| Chiến lược | Quy tắc chọn / cắt cụt | Siêu tham số chính | Mức thích nghi với hình dạng phân phối | Số lần gọi mô hình mỗi bước | Ứng dụng chính và chế độ thất bại |

<!--en:de4e8616-->
| **Lấy mẫu top-$k$** | Lấy mẫu trong $k$ hạng đầu của $P_\tau$ | Số lượng $k \in \{1, \ldots, \lvert\mathcal{V}\rvert\}$ | **Cỡ cố định $k$** bất kể độ tự tin của mô hình | $1$ | Cắt phần đuôi sau hạng $k$; để lọt $k-1$ token xấu khi phân phối nhọn |

<!--en:f6e50e7f-->
| **Top-$p$ (lấy mẫu hạt nhân)** | Phần đầu nhỏ nhất thỏa $\sum_{i=1}^K P_\tau(x_{(i)}) \ge p$ | Khối lượng tích lũy $p \in (0, 1)$ (ví dụ $0.9$) | **Thích nghi theo khối lượng** (co lại khi nhọn, mở rộng khi phẳng) | $1$ | Thích nghi với entropy; có thể vươn sâu tới hàng trăm token ở đuôi phẳng khi $\tau$ cao |

<!--en:34b4d761-->
| **Lấy mẫu min-$p$** | Giữ $\{x : P_\tau(x) \ge p_{\min} P_\tau(x_{(1)})\}$ | Sàn tương đối $p_{\min}$ (ví dụ $0.05$) | **Thích nghi theo độ tự tin** (tỷ lệ trực tiếp với đỉnh dẫn đầu $P_{\max}$) | $1$ | Bền vững qua các mức nhiệt độ; ngăn phân phối phẳng cuốn theo phần đuôi nhiễu |
