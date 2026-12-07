<!--en:6fe17d03-->
# Học chuỗi sang chuỗi

<!--en:58851b82-->
Các mô hình ngôn ngữ ở những chương trước viết tiếp một chuỗi đơn lẻ: chúng đọc văn bản và dự đoán token kế tiếp. Tuy nhiên, nhiều tác vụ ánh xạ một chuỗi sang một chuỗi khác có độ dài khác hẳn, nơi các vị trí không căn thẳng một-đối-một với nhau: một hệ thống dịch máy đọc câu tiếng Anh rồi viết ra câu tiếng Pháp, hay bộ nhận dạng tiếng nói chép lại đoạn âm thanh thành dãy từ ngữ. Dịch máy chính là chuẩn đánh giá nơi mạng nơ-ron lần đầu sánh ngang các hệ thống thống kê dựa trên cụm từ vào năm 2014 :cite:`Sutskever.Vinyals.Le.2014,Cho.Van-Merrienboer.Gulcehre.ea.2014`. Kiến trúc của chúng rất giản dị: một mạng hồi tiếp đọc chuỗi nguồn, mạng thứ hai viết chuỗi đích và chỉ một vector trạng thái có độ rộng cố định duy nhất được truyền giữa hai mạng.

<!--en:2f5fea8f-->
Bạn đã gặp các kiến trúc kế nhiệm thiết kế này là chú ý chéo (:numref:`chap_attention`) và bộ mã hóa–giải mã Transformer (:numref:`sec_transformer`), vốn được phát minh để vượt qua nút thắt cổ chai một vector đơn lẻ đó. Vì sao chúng ta lại quay lại thiết kế năm 2014 tại đây? Bởi chính nút thắt cổ chai ấy là chủ đề trung tâm của chương này: mọi mô hình hồi tiếp trong các mục tiếp theo đều nén quá khứ của nó vào một trạng thái có kích thước cố định. Tại đây, ta xây dựng cấu trúc trừu tượng bộ mã hóa–giải mã cùng các độ đo dịch thuật từ vựng thông dụng (`chrF` và `BLEU`), rồi đo trực tiếp trên chuẩn đánh giá đảo ngược chuỗi xem một vector trạng thái cố định đơn lẻ mang được bao nhiêu thông tin khi đầu vào dài dần ra.

<!--en:1ba44304-->
## Trừu tượng hóa bộ mã hóa–giải mã

<!--en:5eab12a7-->
Việc ánh xạ một chuỗi sang một chuỗi khác có độ dài thay đổi (*học chuỗi sang chuỗi* hay *chuyển đổi chuỗi*) tách một cách tự nhiên thành hai mô-đun (:numref:`fig_encoder_decoder`): *bộ mã hóa* (encoder) tiếp nhận chuỗi nguồn và tóm tắt nó thành một trạng thái, còn *bộ giải mã* (decoder) tiếp nhận trạng thái đó rồi lần lượt sinh ra chuỗi đích từng token một. Mọi điều bộ giải mã biết được về chuỗi nguồn đều bắt buộc phải đi qua trạng thái ấy.

<!--en:1e283721-->
![Kiến trúc bộ mã hóa–giải mã: bộ mã hóa đọc chuỗi nguồn vào một trạng thái, và bộ giải mã sinh chuỗi đích từ trạng thái đó.](../img/mdl-modernrnn-encoder-decoder.svg)

<!--en:8a81b761-->
Cho chuỗi nguồn $x_1, \ldots, x_T$ và chuỗi đích $y_1, \ldots, y_{T'}$ (trong đó $T'$ không nhất thiết bằng $T$), bộ giải mã phân tích xác suất có điều kiện theo lối tự hồi quy giống hệt mô hình ngôn ngữ (:numref:`sec_language-model`), ngoại trừ việc mọi nhân tử đều được lấy điều kiện trên trạng thái bộ mã hóa $\mathbf{c}$:

<!--en:ade5b45d-->
Lưu ý rằng chuỗi nguồn biến mất hoàn toàn ở vế phải, chỉ còn lại $\mathbf{c}$: đẳng thức này chỉ nghiệm đúng nếu $\mathbf{c}$ giữ lại trọn vẹn mọi thông tin về chuỗi nguồn mà bộ giải mã sẽ cần tới. Trong quá trình huấn luyện, ta cực tiểu hóa entropy chéo dự đoán token kế tiếp dưới cơ chế cưỡng bức theo nhãn đúng (:numref:`subsec_teacher-forcing`), tức đưa các token đích thực tế ở bước trước vào làm đầu vào; ở thời điểm suy luận, bộ giải mã tự đưa ngược các token do chính nó phát ra vào bước sau cho tới khi sinh ra token kết thúc chuỗi.

<!--en:4f6adba9-->
Hai nhóm nghiên cứu đã độc lập giới thiệu thiết kế hồi tiếp này vào năm 2014. :citet:`Cho.Van-Merrienboer.Gulcehre.ea.2014` dùng bộ mã hóa–giải mã GRU (:numref:`sec_gru`) để chấm điểm các cặp cụm từ bên trong hệ thống dịch thống kê, trong khi :citet:`Sutskever.Vinyals.Le.2014` dịch đầu-cuối từ tiếng Anh sang tiếng Pháp bằng các mạng LSTM sâu nối với nhau qua một vector duy nhất. Đáng chú ý là Sutskever và cộng sự đã đưa câu nguồn vào bộ mã hóa *theo thứ tự ngược lại* để những từ đầu tiên của bản dịch chỉ nằm cách các từ nguồn tương ứng vài bước hồi tiếp, giúp rút ngắn đường truyền gradient mà không làm thay đổi tổng lượng thông tin mà trạng thái phải lưu giữ.

<!--en:428a8be0-->
Mặc dù Transformer về sau đã thay thế các bộ mã hóa và giải mã hồi tiếp (chẳng hạn Whisper cho nhận dạng tiếng nói :cite:`radford2023whisper` hay các mô hình sinh chú thích thị giác–ngôn ngữ), cấu trúc trừu tượng bộ mã hóa–giải mã vẫn trường tồn. Điều thay đổi trong :numref:`sec_transformer` là trạng thái truyền sang bộ giải mã trở thành một dãy gồm mỗi token nguồn một vector thay vì chỉ một vector đơn lẻ cho toàn bộ câu nguồn. Tại đây chúng ta giữ nguyên trạng thái một vector của năm 2014 vì giới hạn dung lượng của nó chính là đại lượng mà ta muốn đo đạc.

<!--en:fdb729d2-->
## Chấm điểm bản dịch

<!--en:86beb8d3-->
Vì đánh giá bằng con người quá chậm để đặt bên trong vòng lặp huấn luyện, các mô hình dịch máy được chấm điểm bằng độ chồng lấp $n$-gram từ vựng so với bản dịch tham chiếu. Các bài báo năm 2014 báo cáo điểm BLEU; các bộ chuẩn đánh giá hiện đại khuyến nghị dùng chrF cấp độ ký tự để thay thế :cite:`Popovic.2015,Kocmi.Federmann.Grundkiewicz.ea.2021`. Chúng ta lập trình cả hai độ đo tại đây[\ và tái sử dụng chúng trong :numref:`sec_lm_scoring`]{.content-visible when-profile="staging"}.

<!--en:555b3daa-->
**chrF** so sánh các $n$-gram ký tự (đã lược bỏ khoảng trắng) ở các bậc $n = 1, \ldots, 6$, tránh được sự nhạy cảm với bộ tách token và ghi nhận điểm từng phần khi hai từ có chung gốc từ hoặc chỉ lệch nhẹ biến tố. Ở mỗi bậc $n$, precision là tỷ lệ các $n$-gram của bản dịch ứng viên có mặt trong bản tham chiếu, còn recall là tỷ lệ các $n$-gram của bản tham chiếu có mặt trong bản ứng viên (sử dụng phép giao đa tập hợp `p & r` để các $n$-gram lặp lại bị chặn trên theo đúng số lần xuất hiện trong bản tham chiếu). Lấy trung bình cộng precision và recall qua sáu bậc để thu được $P$ và $R$, chrF tính điểm $F_\beta$:

<!--en:861b7ddb-->
Với $\beta = 2$, recall được đánh trọng số nặng hơn precision.

<!--en:59397f27-->
**BLEU** :cite:`Papineni.Roukos.Ward.ea.2002` đo các giá trị precision có cắt ngưỡng trên $n$-gram mức từ $p_n$ ($n = 1, \ldots, k$) rồi nhân trung bình nhân có trọng số của chúng với một *hệ số phạt độ ngắn* (brevity penalty) để những mảnh câu quá ngắn nhưng có precision cao không thể trục lợi điểm số:

<!--en:881910e8-->
Vì biểu thức là một phép nhân, chỉ cần một bậc bất kỳ $n \le k$ có precision bằng không ($p_n = 0$) cũng kéo điểm BLEU cấp độ câu sụp về $0$. (Điểm BLEU tiêu chuẩn ở cấp độ toàn kho ngữ liệu đánh trọng số đều $1/4$ cho các bậc $n \le 4$ và gộp số đếm trên toàn bộ tập kiểm tra, nơi trường hợp đếm bằng không hiếm khi xảy ra.)

<!--en:71b3c80a-->
Để thấy hai độ đo này phân kỳ ra sao trên một câu đơn lẻ, ta chấm điểm một bản sao y hệt, một bản dịch gần đúng chỉ chia sai biến tố ở từ thứ ba trong câu sáu từ và một câu diễn đạt tương đương hoàn toàn hợp lệ. Vì mọi 4-gram trong một câu sáu từ đều đi qua từ thứ ba, $p_4 = 0$ trên bản dịch gần đúng khiến BLEU với $k = 4$ sụp về không, trong khi chrF chỉ mất điểm ở những $n$-gram ký tự đè lên chữ cái *s* thừa ra đó.

<!--en:ee3269c5-->
Bản dịch gần đúng đạt 0.91 điểm chrF và 0.00 điểm BLEU, còn câu diễn đạt tương đương giữ nguyên nghĩa đạt 0.67 điểm chrF và 0.00 điểm BLEU. Vì cả hai độ đo đều chỉ đếm độ trùng khớp bề mặt chứ không hiểu ngữ nghĩa, quy trình đánh giá hiện đại luôn kết hợp chrF (hoặc sacreBLEU cấp kho ngữ liệu :cite:`Post.2018` khi cần đối chiếu lịch sử) với các bộ đánh giá nơ-ron học được như COMET :cite:`Rei.Stewart.Farinha.ea.2020` hoặc giám khảo LLM.

<!--en:ae313e6e-->
## Nút thắt cổ chai trạng thái cố định

<!--en:80e94f5f-->
Bao nhiêu phần của chuỗi đầu vào có thể lọt qua một vector trạng thái duy nhất? Ngôn ngữ tự nhiên làm lẫn lộn độ dài câu với độ hiếm cú pháp, nên ta cô lập dung lượng trạng thái bằng chuẩn đánh giá đảo ngược chuỗi tổng hợp của :numref:`subsec_reversal-task`: đảo ngược một chuỗi ngẫu nhiên gồm $T$ chữ cái độc lập rút đều từ bảng chữ cái gồm 16 ký hiệu. Vì các chữ cái hoàn toàn độc lập, những chữ cái đã giải mã trước đó không cung cấp chút thông tin nào về chữ cái tiếp theo, buộc mọi chữ cái đều phải đi xuyên qua trạng thái cuối cùng $\mathbf{c}$ của bộ mã hóa. Phép đảo ngược cũng tự nhiên đưa token cuối cùng của bộ mã hóa ra đầu tiên ở bộ giải mã, khớp với thủ thuật đảo ngược đầu vào của Sutskever và cộng sự.

<!--en:614c9d24-->
Mỗi minibatch rút các chuỗi ngẫu nhiên hoàn toàn mới. Lớp `Reversal` đóng gói chuỗi nguồn cùng chuỗi đích đảo ngược đã dịch phải (có gắn token bắt đầu `V` ở đầu) vào chung một tensor `X` cho `d2l.train_steps`.

<!--en:8dca99f6-->
Tính theo số bit thô, mỗi chữ cái trong 16 chữ cái đồng xác suất mang $\log_2 16 = 4$ bit, nên một chuỗi dài $T$ mang $4T$ bit (32 bit tại $T = 8$; 256 bit tại $T = 64$). Về nguyên lý, 64 số dấu phẩy động độ chính xác đơn chiếm 2048 bit, đủ chỗ chứa 512 chữ cái. Vậy trên thực tế một mạng GRU đã huấn luyện có thể nén và giải nén được bao nhiêu chữ cái qua 64 hoặc 256 số thực dấu phẩy động?

<!--en:1ed9d7eb-->
Theo đúng :numref:`fig_seq2seq_details` và :citet:`Cho.Van-Merrienboer.Gulcehre.ea.2014`, trạng thái cuối cùng $\mathbf{c}$ của bộ mã hóa GRU vừa khởi tạo trạng thái đầu cho bộ giải mã GRU ($\mathbf{s}_0 = \mathbf{c}$) vừa được ghép nối vào vector nhúng đầu vào tại mọi bước giải mã:

<!--en:a152926a-->
![Bộ mã hóa–giải mã GRU trên bài toán đảo ngược chuỗi khi khai triển theo thời gian. Bộ mã hóa đọc chuỗi nguồn; trạng thái cuối cùng $\mathbf{c}$ của nó khởi động bộ giải mã đồng thời đi vào mọi bước giải mã. Bộ giải mã đọc chuỗi đảo ngược đã dịch phải sau token bắt đầu và dự đoán chuỗi đảo ngược.](../img/mdl-modernrnn-seq2seq.svg)

<!--en:a4ba1544-->
Chúng ta huấn luyện mỗi mô hình trong 1000 bước trên các minibatch gồm 128 chuỗi mới bằng AdamW với lịch suy giảm cosin từ $3 \times 10^{-3}$ về không (`d2l.LMOptimizer` và `d2l.train_steps`), khớp với thiết lập ở :numref:`sec_transformer`. Ta đánh giá độ chính xác trên từng chữ cái qua 1000 chuỗi mới dưới chế độ cưỡng bức theo nhãn đúng: vì các chữ cái độc lập với nhau, việc nạp các token đích đúng của bước trước hoàn toàn không làm rò rỉ thông tin gì về chữ cái đích tiếp theo, đồng thời ngăn các lỗi giải mã sớm làm nhiễu phép đo dung lượng trạng thái.

<!--en:b890c9bd-->
Ta chạy hai hạt giống ngẫu nhiên cho các độ rộng trạng thái 64 và 256 qua những độ dài $T \in \{8, 16, 32, 64\}$ (độ chính xác đoán ngẫu nhiên là $1/16 \approx 0.06$).

<!--en:e7fbab9a-->
Ở độ rộng 64, độ chính xác sụt từ 0.99 tại $T = 8$ xuống khoảng 0.73 tại $T = 16$ và chỉ còn 0.26–0.27 tại $T = 64$. Tăng gấp bốn độ rộng trạng thái lên 256 giữ được độ chính xác 0.99 tới hết $T = 16$ và khôi phục được khoảng một nửa số chữ cái tại $T = 64$. Dù vậy, dung lượng hiệu dụng vẫn chỉ bằng một phần rất nhỏ so với tổng số bit dấu phẩy động thô: tại $T = 16$, cả chuỗi mới mang 64 bit (tức chỉ 1 bit trên mỗi số thực trạng thái ở độ rộng 64), thế mà một phần tư số chữ cái đã bị thất thoát. Hơn nữa, ngay cả khi tăng độ rộng trạng thái tỷ lệ thuận với độ dài chuỗi, mô hình vẫn suy giảm hiệu năng ($T = 8$ ở độ rộng 64 đạt 0.99, trong khi $T = 32$ ở độ rộng 256 chỉ đạt ~0.80), bởi mạng còn phải lan truyền những chữ cái đầu tiên vượt qua một chuỗi cập nhật hồi tiếp phi tuyến dài hơn nhiều.

<!--en:0cca73db-->
Dịch máy nơ-ron đã đụng phải đúng nút thắt cổ chai này vào năm 2014 :cite:`Cho.Van-Merrienboer.Bahdanau.ea.2014`, thúc đẩy :citet:`Bahdanau.Cho.Bengio.2014` giới thiệu cơ chế chú ý chéo để bộ giải mã có thể ngoái nhìn lại mọi trạng thái của bộ mã hóa (:numref:`sec_attention-scoring-functions`, :numref:`sec_transformer`), giải trọn vẹn bài toán đảo ngược chuỗi độ dài 12 chỉ trong 300 bước với cái giá là bộ nhớ đệm tăng tuyến tính theo độ dài đầu vào. Phần còn lại của chương này khám phá con đường bổ trợ: giữ nguyên trạng thái kích thước cố định, biến nó thành huấn luyện song song được, mở rộng nó từ vector thành bộ nhớ ma trận khóa–giá trị và cuối cùng kết hợp nó với một tỷ lệ nhỏ các tầng chú ý.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:57460646-->
Kiến trúc bộ mã hóa–giải mã ánh xạ một chuỗi nguồn có độ dài thay đổi sang một chuỗi đích có độ dài thay đổi bằng cách tóm tắt chuỗi nguồn vào trạng thái mã hóa $\mathbf{c}$ rồi đặt điều kiện cho bộ giải mã tự hồi quy dựa trên $\mathbf{c}$. Chất lượng dịch máy thường được đo bằng độ chồng lấp $n$-gram ký tự (chrF) hoặc precision trên $n$-gram từ kèm hệ số phạt độ ngắn (BLEU), kết hợp bổ trợ cùng các độ đo ngữ nghĩa học được. Trên bài toán đảo ngược chuỗi tổng hợp, một vector trạng thái GRU độ rộng cố định đơn lẻ suy giảm nhanh chóng khi độ dài chuỗi tăng lên, lưu được thấp hơn nhiều so với mức một bit hiệu dụng trên mỗi tọa độ trạng thái, qua đó tạo động lực cho cả cơ chế chú ý lẫn những trạng thái hồi tiếp có cấu trúc dung lượng cao hơn được phát triển trong phần còn lại của chương này.

<!--en:2294243a-->
## Bài tập

<!--en:f2ca1f07-->
1. **Đối chiếu BLEU với chrF.** Hãy chấm điểm bản dịch gần đúng và câu diễn đạt tương đương bằng hàm `bleu` với $k = 1, 2, 3, 4$, rồi giải thích từng con số dựa trên số đếm các $n$-gram. Tiếp đó, hãy tự dựng một câu ứng viên khiến chrF và BLEU bất đồng mạnh nhất có thể theo một trong hai chiều, đồng thời giải thích câu ứng viên đó đã khai thác đặc tính nào của từng độ đo.

<!--en:7eaba032-->
1. **Số bit đi qua trạng thái.** Lập luận đếm trong mục này cho biết một trạng thái gồm $N$ con số mà mỗi số dài $b$ bit chỉ nhận tối đa $2^{Nb}$ giá trị khác nhau.
    1. Hãy chứng minh rằng để đảo ngược không sai sót mọi chuỗi dài $T$ chữ cái trên bảng chữ cái 16 ký tự thì bắt buộc phải có $Nb \ge 4T$.
    1. Gọi $p$ là độ chính xác trên từng chữ cái của bộ giải mã, được đo giống như trong mục này khi nạp các chữ cái đúng ở phía trước làm đầu vào. Hãy áp dụng bất đẳng thức Fano (:numref:`subsec_mdl-fano`) và quy tắc dây chuyền của thông tin tương hỗ để chứng minh rằng có ít nhất $T\,(4 - H_\textrm{b}(1 - p) - (1 - p)\log_2 15)$ bit thông tin về chuỗi nguồn đã truyền qua $\mathbf{c}$, trong đó $H_\textrm{b}$ là hàm entropy nhị phân tính theo bit.
    1. Hãy tính giá trị cận dưới này cho từng ô trong bảng thực nghiệm và so sánh với $32N$. Bộ mã hóa sau huấn luyện thực tế sử dụng bao nhiêu bit trên mỗi con số, và con số đó có phụ thuộc vào $T$ không?
    1. Hãy huấn luyện mô hình độ rộng 64 lâu gấp bốn lần ở từng độ dài. Những độ dài nào cải thiện nhiều nhất, và sự sụt giảm theo độ dài có biến mất không? Kết quả đó cho biết giới hạn đang nằm ở bản thân kích thước trạng thái hay ở quá trình huấn luyện?

<!--en:37702c16-->
1. **Gỡ bỏ thủ thuật của Sutskever.** Bản thân tác vụ đảo ngược chuỗi của chúng ta vốn đã mang sẵn bố cục mà thủ thuật đảo ngược câu nguồn đem lại cho Sutskever và cộng sự: chữ cái đầu tiên cần viết ra chính là chữ cái cuối cùng vừa đọc vào. Hãy gỡ bỏ lợi thế đó bằng cách nạp chuỗi nguồn vào bộ mã hóa theo thứ tự ngược lại, sao cho bộ giải mã phải sao chép chuỗi theo đúng thứ tự mà bộ mã hóa đã đọc.
    1. Với từng chữ cái, hãy đếm số bước nằm giữa thời điểm đọc nó và thời điểm viết nó ra trong bài toán đảo ngược và trong bài toán sao chép thuận. Tác vụ nào có khoảng cách phụ thuộc trung bình ngắn hơn, và tác vụ nào có khoảng cách phụ thuộc ngắn nhất nhỏ hơn?
    1. Hãy huấn luyện cả hai tác vụ ở độ rộng 64 và $T = 16$, rồi đo độ chính xác tổng thể cũng như tại từng vị trí đầu ra. Tác vụ nào dễ học hơn? Kết quả thu được có thống nhất với lập luận đảo ngược câu nguồn của :citet:`Sutskever.Vinyals.Le.2014` không?

<!--en:220d0aa1-->
1. **Đưa ngữ cảnh vào mọi bước.** Hãy chỉ truyền ngữ cảnh $\mathbf{c}$ cho bộ giải mã làm trạng thái khởi tạo ban đầu giống như Sutskever và cộng sự đã làm, chứ không ghép nối vào đầu vào ở mỗi bước giải mã. Thay đổi đó làm độ chính xác ở từng độ dài biến đổi ra sao, và vì sao việc nhắc lại vector ngữ cảnh ở mọi bước lại giúp ích cho một mô hình nhỏ?

<!--en:b9b75206-->
[Thảo luận](https://d2l.discourse.group/t/1062)

<!--en:28d28eff-->
[Thảo luận](https://d2l.discourse.group/t/18022)

<!--en:8a96e8a4-->
Học chuỗi sang chuỗi và nút thắt cổ chai trạng thái cố định<br>**trừu tượng hóa bộ mã hóa–giải mã · chấm điểm chrF và BLEU · đảo ngược chuỗi · dung lượng bit hiệu dụng**

<!--en:3b0ea163-->
::: {.slide title="Từ dự đoán một luồng đơn lẻ đến chuyển đổi chuỗi"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:1069d597-->
- **Chuyển đổi chuỗi không căn gióng:** Dịch thuật, nhận dạng tiếng nói và tóm tắt ánh xạ chuỗi nguồn $x_{1:T}$ sang chuỗi đích $y_{1:T'}$ với $T' \neq T$ cùng thứ tự sắp xếp lại không đơn điệu.

<!--en:a3f0445e-->
- **Thiết kế nút thắt năm 2014:** Một mạng RNN mã hóa nén $x_{1:T}$ vào một vector cố định duy nhất $\mathbf{c} \in \mathbb{R}^d$, từ đó mạng RNN giải mã sinh ra $y_{1:T'}$.

<!--en:45b4a084-->
- **Vì sao cần đo đạc:** Định lượng chính xác dung lượng bit của một vector hồi tiếp đơn lẻ.

<!--en:fe6d59cb-->
::: {.slide title="Kiến trúc bộ mã hóa–giải mã"}

<!--en:a44094ec-->
[Trừu tượng hóa kiến trúc]{.kicker}

<!--en:0859368c-->
- **Mô-đun mã hóa:** Tiếp nhận các token nguồn $x_1, \ldots, x_T$ có độ dài tùy ý $T$ và tạo ra trạng thái tóm tắt số chiều cố định $\mathbf{c}$.

<!--en:e9bede1f-->
- **Mô-đun giải mã:** Tiếp nhận $\mathbf{c}$ và lần lượt sinh các token đích $y_1, \ldots, y_{T'}$ từng bước một cho tới khi phát ra token kết thúc chuỗi.

<!--en:09099778-->
**Bất biến nút thắt thông tin:** Mọi điều bộ giải mã biết về chuỗi nguồn đều bắt buộc phải đi qua trạng thái $\mathbf{c}$.

<!--en:453e60b0-->
::: {.slide title="Bộ giải mã dưới dạng mô hình tự hồi quy có điều kiện"}

<!--en:8ce8ef8f-->
[Công thức xác suất]{.kicker}

<!--en:fa83f982-->
- **Giả thiết thống kê đủ:** Chỉ nghiệm đúng nếu $\mathbf{c}$ giữ trọn mọi chi tiết của chuỗi nguồn cần thiết cho $y_{1:T'}$.

<!--en:d5d63c30-->
- **Huấn luyện so với suy luận:** Huấn luyện song song qua **cưỡng bức theo nhãn đúng** trên các tiền tố đích thật; giải mã tự hồi quy cho tới khi gặp `<eos>`.

<!--en:739a7c01-->
::: {.slide title="Bước đột phá dịch máy nơ-ron năm 2014"}

<!--en:589b5289-->
[Bối cảnh lịch sử]{.kicker}

<!--en:6f509bf6-->
- **Cho và cộng sự cùng Sutskever và cộng sự (2014):** Giới thiệu chấm điểm cụm từ bằng GRU và dịch Anh$\to$Pháp bằng LSTM 4 tầng thông qua một vector đơn lẻ $\mathbf{c}$.

<!--en:a32e041f-->
- **Thủ thuật đảo ngược câu nguồn:** Đưa đầu vào theo thứ tự $x_T, \ldots, x_1$ giúp đặt $x_1$ nằm ngay sát $y_1$, cắt giảm độ trễ bước đầu từ $T+1$ xuống chỉ còn $2$ bước.

<!--en:e89313f7-->
- **Bức tường 20 từ:** Chất lượng dịch vẫn sụp giảm mạnh ngay khi câu dài quá $20$–$30$ từ.

<!--en:e6ac03a7-->
::: {.slide title="Đánh giá từ vựng: điểm F trên n-gram ký tự (chrF)"}

<!--en:7802915d-->
[Các độ đo dịch thuật]{.kicker}

<!--en:5e5aaf70-->
- **Các $1\ldots 6$-gram ký tự:** Xóa khoảng trắng và đếm các chuỗi con ký tự, thưởng điểm cho gốc từ chung mà không nhạy cảm với cách tách token.

<!--en:6541414b-->
- **Ưu tiên recall ($\beta = 2$):** Cắt ngưỡng số đếm ứng viên theo số đếm tham chiếu (`p & r`) và đánh trọng số recall gấp $4\times$ so với precision.

<!--en:2a44d986-->
::: {.slide title="Precision trên n-gram từ và hệ số phạt độ ngắn (BLEU)"}

<!--en:7802915d-2-->
[Các độ đo dịch thuật]{.kicker}

<!--en:8df5a05b-->
- **Hệ số phạt độ ngắn (BP):** Phạt theo hàm mũ những câu ứng viên quá ngắn nhằm chống trục lợi điểm precision 1-gram.

<!--en:b871abac-->
- **Mong manh trước điểm khớp bằng 0:** Chỉ cần một $p_n = 0$ duy nhất sẽ kéo toàn bộ tích BLEU cấp độ câu sụp về $0$.

<!--en:31a6cb4f-->
::: {.slide title="Cạm bẫy: điểm 0 của BLEU cấp câu và câu diễn đạt tương đương"}

<!--en:0096d524-->
[Các chế độ lỗi của độ đo]{.kicker}

<!--en:3663512c-->
So sánh `chrF` và `BLEU` cấp độ câu ($k = 4$) trên câu tham chiếu 6 từ `'we will visit our grandparents tomorrow'`:

<!--en:8df77fa6-->
- **Bản dịch gần đúng (`'visits'` ở từ thứ 3):** Trong một câu 6 từ chỉ có đúng ba 4-gram từ (`1..4`, `2..5`, `3..6`) và *cả ba* đều chứa từ thứ 3, nên $p_4 = 0$ đánh sập BLEU về **$0.00$**, trong khi `chrF` chấm hợp lý ở mức **$0.91$**.

<!--en:c6a4c725-->
- **Diễn đạt tương đương ngữ nghĩa (`'are going to see'`):** Đạt **$0.00$** trên BLEU và **$0.67$** trên `chrF`, thấp hơn cả câu sai ngữ pháp ở trên.

<!--en:31a4b1ae-->
Hãy kết hợp `chrF` cấp ký tự (hoặc `sacreBLEU` toàn kho ngữ liệu) với các bộ đánh giá ngữ nghĩa học được như COMET hoặc giám khảo LLM.

<!--en:95cfadfa-->
::: {.slide title="Cô lập dung lượng trạng thái bằng bài toán đảo ngược chuỗi ngẫu nhiên"}

<!--en:da06fac8-->
[Thí nghiệm nút thắt cổ chai]{.kicker}

<!--en:5a780f3c-->
- **Chuỗi độc lập cùng phân phối đều ($V = 16$):** Đảo ngược $T$ chữ cái ngẫu nhiên ($4\text{ bits/letter}$) ép toàn bộ $4T$ bit phải lọt qua $\mathbf{c} \in \mathbb{R}^d$.

<!--en:90b7eff0-->
- **Không có đường tắt mô hình ngôn ngữ:** Các chữ cái đã giải mã trước đó $y_{<t'}$ mang thông tin tương hỗ bằng không về $y_{t'}$.

<!--en:aca19258-->
- **Thứ tự ban đầu tối ưu:** Đầu vào cuối cùng $x_T$ được phát ra đầu tiên ($y_1 = x_T$), còn $x_1$ phải sống sót qua $2T$ bước.

<!--en:1fd21ff3-->
::: {.slide title="Bộ mã hóa–giải mã GRU khai triển trên bài toán đảo ngược chuỗi"}

<!--en:1201dc49-->
[Kiến trúc mô hình]{.kicker}

<!--en:a0c915d1-->
- Theo Cho và cộng sự (2014), trạng thái cuối của bộ mã hóa $\mathbf{c} \in \mathbb{R}^d$ vừa khởi tạo bộ giải mã GRU ($\mathbf{s}_0 = \mathbf{c}$) vừa được ghép nối với embedding token tại mọi bước giải mã $t'$ để bộ giải mã không phải tốn dung lượng trạng thái chỉ để nhớ lại $\mathbf{c}$.

<!--en:fd2a4ffc-->
::: {.slide title="Dung lượng theo lý thuyết thông tin so với khả năng nén học được"}

<!--en:a8009656-->
[Phân tích đếm bit]{.kicker}

<!--en:cbb7359d-->
- **Số bit phần cứng thô so với entropy chuỗi:** Một vector `float32` chiều $d = 64$ chứa tới $2{,}048$ bit thô, trong khi $T \in \{8, 16, 64\}$ chữ cái chỉ cần $32, 64, 256$ bit ($0.5$ đến $4.0$ bit/số thực).

<!--en:73cd036c-->
- **Thăm dò cưỡng bức theo nhãn đúng:** Đo số bit mà hạ gradient thực sự nén được vào $\mathbf{c}$ mà không bị chồng chất lỗi tự hồi quy.

<!--en:28518481-->
::: {.slide title="Dung lượng trạng thái thực nghiệm qua các độ dài và độ rộng"}

<!--en:51ab32f2-->
[Kết quả chuẩn đánh giá đảo ngược]{.kicker}

<!--en:ed030305-->
Độ chính xác từng chữ cái dưới cưỡng bức nhãn đúng trên $1{,}000$ chuỗi mới sau $1{,}000$ bước AdamW (kích thước batch $128$, hai hạt giống mỗi ô; đoán ngẫu nhiên $= 1/16 \approx 0.06$):

<!--en:55e06ecb-->
::: {.slide title="Vì sao trạng thái hồi tiếp đã huấn luyện nén chưa tới 1 bit mỗi số thực"}

<!--en:bc40f265-->
[Diễn giải nút thắt cổ chai]{.kicker}

<!--en:8773da3c-->
Ba kết quả định lượng nổi bật từ bảng dung lượng đảo ngược chuỗi:

<!--en:ab86072d-->
- **Suy giảm mạnh ngay sau ngưỡng 0.5 bit/số thực:** Ở độ rộng $d = 64$, độ chính xác rơi từ **$0.99$** tại $T = 8$ ($0.5\text{ bits/float}$) xuống **$0.72\text{--}0.74$** tại $T = 16$ ($1\text{ bit/float}$) và chỉ còn **$0.26\text{--}0.27$** tại $T = 64$ ($4\text{ bits/float}$).

<!--en:9cb80a0d-->
- **Trạng thái rộng hơn dịch đường cong sang phải:** Tăng gấp bốn độ rộng trạng thái lên $d = 256$ duy trì được độ chính xác **$0.99$** tại $T = 16$ và khôi phục khoảng một nửa số chữ cái ($0.50$–$0.51$) tại $T = 64$.

<!--en:87372511-->
- **Mở rộng độ rộng theo đúng tỷ lệ vẫn bị hụt hơi:** Giữ nguyên số chữ cái trên mỗi số thực trạng thái ($T/d = 1/8$), $T = 8$ tại $d = 64$ đạt $0.99$, nhưng $T = 32$ tại $d = 256$ giảm xuống $\sim 0.80$ vì các ký tự đầu chuỗi phải sống sót qua số phép chuyển tiếp GRU phi tuyến nhiều gấp $4\times$.

<!--en:1742d396-->
::: {.slide title="Hai lối thoát khỏi nút thắt cổ chai một vector đơn lẻ"}

<!--en:b55f05af-->
[Ngã rẽ kiến trúc]{.kicker}

<!--en:4dd601f2-->
- **Lối 1 – chú ý chéo (§{num:chap_transformers}):** Giữ lại toàn bộ $T$ trạng thái mã hóa $[\mathbf{h}_1, \ldots, \mathbf{h}_T]$ để tra cứu động chính xác với chi phí bộ nhớ $O(T)$.

<!--en:4d4d8d7b-->
- **Lối 2 – trạng thái có cấu trúc và ma trận (§§{sec_linear-recurrence}–§{num:sec_hybrids}):** Giữ trạng thái suy luận bậc $O(1)$ bằng cách nâng cấp lên phép quét tuyến tính song song, ma trận khóa–giá trị tích ngoài cỡ $d_v \times d_k$, xóa bằng quy tắc delta và mô hình lai chú ý thưa tỷ lệ 3:1.

<!--en:1d07be5f-->
::: {.slide title="Kiểm tra khái niệm: độ đo n-gram và ngân sách bit của trạng thái"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:d3534d8c-->
Kiểm tra mức độ hiểu bài qua ba câu hỏi sau:

<!--en:eaae61c9-->
1. Vì sao BLEU cấp độ câu với $k = 4$ lại chấm đúng $0.0$ cho câu gần đúng dài sáu từ *we will visits our grandparents tomorrow*, mặc dù năm trên sáu từ của nó hoàn toàn chính xác?

<!--en:0786d398-->
2. Vì sao ta đánh giá độ chính xác đảo ngược chuỗi dưới chế độ cưỡng bức theo nhãn đúng khi đo dung lượng trạng thái bộ mã hóa $\mathbf{c}$?

<!--en:465ff839-->
3. Nếu một bộ mã hóa có độ rộng $64$ đạt độ chính xác đảo ngược $100\%$ trên các chuỗi ngẫu nhiên độ dài $T = 8$ từ bảng chữ cái $16$ ký tự, nó đang truyền bao nhiêu bit hiệu dụng trên mỗi tọa độ trạng thái?

<!--en:557b98b6-->
**Đáp án:**

<!--en:a282c88f-->
1. Mọi 4-gram từ của một câu sáu từ đều chứa từ thứ 3, nên từ chia sai *visits* làm không còn 4-gram nào khớp và kéo $p_4 = 0$, khiến cả tích bằng không.

<!--en:3a57eec0-->
2. Khi giải mã tự do, chỉ một token sai ở bước $t'=1$ cũng làm lệch quỹ đạo hồi tiếp của bộ giải mã và làm hỏng các bước phía sau; vì các chữ cái ngẫu nhiên độc lập nhau, cưỡng bức theo nhãn đúng không làm rò rỉ thông tin nào về $y_{t'}$ đồng thời cô lập chính xác lượng thông tin chứa trong $\mathbf{c}$.

<!--en:93f8978d-->
3. Mỗi chữ cái mang $\log_2 16 = 4$ bit, nên $8$ chữ cái mang $32$ bit phân bổ trên $64$ số thực: **$0.5\text{ effective bits per float}$** (trên tổng số $32$ bit thô).

<!--en:67fc34a4-->
::: {.slide title="Tóm tắt: học chuỗi sang chuỗi và dung lượng trạng thái"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:48b1e2c3-->
| Thành phần / khái niệm | Dạng toán học | Đặc tính cốt lõi / hạn chế |

<!--en:b6e62c2c-->
| **Bộ mã hóa** | $\mathbf{c} = f_{\text{enc}}(x_1, \ldots, x_T) \in \mathbb{R}^d$ | Nén chuỗi nguồn độ dài thay đổi thành vector kích thước cố định $\mathbf{c}$ |

<!--en:7e20f4e1-->
| **Bộ giải mã tự hồi quy** | $\prod_{t'=1}^{T'} P(y_{t'} \mid y_{<t'}, \mathbf{c})$ | Giả định $\mathbf{c}$ giữ đủ mọi thông tin nguồn cần thiết cho chuỗi đích |

<!--en:9188f53d-->
| **Độ đo chrF** | $F_2 = \frac{5PR}{4P + R}$ trên các $1\ldots 6$-gram ký tự | Bền vững trước biến tố và cách tách token; ghi nhận trùng khớp một phần gốc từ |

<!--en:9b9ab70b-->
| **Độ đo BLEU** | $\exp(\min(0, 1 - \ell_{\text{ref}}/\ell_{\text{cand}})) \prod_{n=1}^k p_n^{w_n}$ | Tích hình học sụp về $0$ ở cấp độ câu ngay khi bất kỳ $p_n = 0$ |

<!--en:f9a6bfdb-->
| **Nút thắt vector cố định** | $4T$ bit chuỗi ngẫu nhiên lưu trong $d$ số thực | GRU đã huấn luyện chỉ nén $< 1\text{ bit/float}$ ($0.99 \to 0.26$ khi $T=8 \to 64$ ở $d=64$) |

<!--en:9bd260f2-->
| **Giải pháp kiến trúc** | Chú ý chéo (bộ đệm $O(T)$) so với trạng thái ma trận ($O(1)$) | Chú ý lưu mọi token; §{sec_linear-recurrence}–§{num:sec_hybrids} xây dựng trạng thái nhanh, dung lượng lớn |
