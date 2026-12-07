<!--en:b65ef9b9-->
# Mô hình ngôn ngữ

<!--en:ea0d00aa-->
Bàn phím điện thoại thông minh gợi ý từ tiếp theo và hệ thống nhận dạng tiếng nói phân định xem người nói vừa phát âm "to recognize speech" hay "to wreck a nice beach" đều dựa trên cùng một năng lực cốt lõi: gán một điểm số định lượng phản ánh mức độ hợp lý của một đoạn văn bản. Vì hai cụm từ tiếng Anh kia có âm thanh gần như giống hệt nhau, riêng tín hiệu âm học không thể phân biệt được chúng; chìa khóa hóa giải sự nhập nhằng nằm ở chỗ biết rằng cụm thứ nhất là cách diễn đạt tự nhiên còn cụm thứ hai vô nghĩa một cách kỳ quặc. Một *mô hình ngôn ngữ* cung cấp chính phán đoán đó: cho chuỗi các token $x_1, \ldots, x_T$ lấy từ bộ từ vựng $\mathcal{V}$, chẳng hạn các token BPE đã dựng trong :numref:`sec_text-sequence`, mô hình ước lượng xác suất đồng thời $P(x_1, \ldots, x_T)$.

<!--en:cf629f3b-->
Thoạt nhìn, việc gán xác suất cho mọi chuỗi khả dĩ tưởng chừng vô vọng: ngay cả với bộ từ vựng khiêm tốn gồm 1024 token của ta, đã có tới $1024^{10} \approx 10^{30}$ chuỗi có độ dài mười. May mắn thay, quy tắc dây chuyền của xác suất (:numref:`sec_sequence`) biến phân phối đồng thời bất khả trị này thành tích các xác suất có điều kiện của token kế tiếp mà không hề cần xấp xỉ, mỗi thừa số lấy điều kiện trên tiền tố đứng trước $x_{<t} = x_1, \ldots, x_{t-1}$:

<!--en:941cbeb7-->
Vì thế, về bản chất, mô hình ngôn ngữ là một bộ dự đoán token kế tiếp. Chính các phân phối có điều kiện đó cho phép ta vừa *chấm điểm* một chuỗi có sẵn (bằng cách nhân chúng lại, hoặc cộng các logarit của chúng) vừa *sinh* văn bản mới (bằng cách lấy mẫu $x_1$, rồi lấy mẫu $x_2$ khi biết $x_1$, cứ thế tiếp diễn từng bước một). Đáng chú ý thay, hàng loạt tác vụ đa dạng đều có thể phát biểu trực tiếp dưới dạng viết tiếp văn bản: hoàn thành câu mồi "The novella The Time Machine was written by" chính là trả lời một câu hỏi tri thức thực tế, và đó cũng là mô thức cốt lõi đằng sau các mô hình ngôn ngữ lớn hiện đại (:numref:`sec_gpt`).

<!--en:1bba1592-->
Chúng ta khởi đầu bằng bộ ước lượng đơn giản nhất có thể dành cho các xác suất có điều kiện này – đếm số lần xuất hiện trong kho ngữ liệu – rồi tìm hiểu vì sao cách làm đó sụp đổ. Để đánh giá các cải tiến một cách khách quan, ta giới thiệu thước đo perplexity, so sánh hai phương pháp làm trơn kinh điển, sau đó định nghĩa số bit trên mỗi byte để so sánh công bằng các mô hình dùng bộ tách token khác nhau. Cuối cùng, ta xây dựng bộ nạp dữ liệu minibatch để cấp các chuỗi token cho những mô hình ngôn ngữ nơ-ron ở các mục kế tiếp.

<!--en:39db4a36-->
## Mô hình ngôn ngữ $n$-gram

<!--en:a76b6357-->
### Mô hình Markov và phép đếm

<!--en:60ddaf47-->
Vì mỗi thừa số trong :eqref:`eq_lm_factorization` lấy điều kiện trên toàn bộ tiền tố $x_{<t}$, số lượng ngữ cảnh phân biệt tăng không giới hạn khi $t$ lớn dần. Áp dụng điều kiện Markov (:numref:`subsec_markov-models`) giúp cắt ngắn ngữ cảnh về đúng $n-1$ token gần nhất:

<!--en:c737b2b1-->
Dù giả định này rõ ràng rất thô sơ (một câu văn khó lòng quên mất chủ ngữ chỉ sau hai từ), nó rút tập các ngữ cảnh khả dĩ về một số lượng hữu hạn. Mô hình không dùng ngữ cảnh ($n=1$) được gọi là mô hình *unigram*, mô hình lấy điều kiện trên một token liền trước ($n=2$) gọi là mô hình *bigram*, và mô hình lấy điều kiện trên hai token liền trước ($n=3$) gọi là mô hình *trigram*. Dưới ước lượng hợp lý cực đại, mỗi xác suất có điều kiện đơn giản là tỷ số giữa các số đếm trong kho ngữ liệu. Ký hiệu $N(\cdot)$ là số lần một bộ token xuất hiện trong kho ngữ liệu huấn luyện, ta thu được

<!--en:546f719e-->
tức tỷ lệ thực nghiệm số lần ngữ cảnh $(x_{t-n+1}, \ldots, x_{t-1})$ được nối tiếp bởi $x_t$. Một mô hình ngôn ngữ $n$-gram chẳng qua chỉ là một bảng tra cứu các tần suất tương đối có điều kiện này.

<!--en:b9080919-->
Ta hãy ước lượng các bảng unigram, bigram và trigram trên tác phẩm *The Time Machine*. Dù các mô hình ngôn ngữ nơ-ron ở phần sau của chương làm việc trên token BPE, tại đây ta tách tiểu thuyết thành từng từ để dễ kiểm tra trực tiếp các đoạn văn sinh ra bằng mắt thường. Tái sử dụng bước chuẩn hóa chữ cái thường đơn giản từ :numref:`sec_text-sequence`, ta tách từ theo khoảng trắng và giữ lại 10% văn bản cuối cùng làm tập đánh giá. Bộ từ vựng bao gồm mọi từ xuất hiện trong tập huấn luyện; bất kỳ từ nào ở tập tách riêng chưa từng có mặt lúc huấn luyện đều được ánh xạ về token chưa biết `<unk>`.

<!--en:933be907-->
Lớp `NGramLM` dưới đây lưu giữ, ứng với mỗi ngữ cảnh dài $(n-1)$ token quan sát được, một bộ đếm các token nối tiếp nó trong tập huấn luyện – đầy đủ mọi thông tin cần thiết để tính :eqref:`eq_ngram_mle` (thuộc tính `alpha` sẽ được dùng ngay sau đây khi ta giới thiệu kỹ thuật làm trơn). Phương thức `sample` mở rộng một tiền tố cho trước bằng cách lặp đi lặp lại việc rút token kế tiếp theo xác suất tỷ lệ thuận với số đếm của nó khi biết $n-1$ token gần nhất.

<!--en:489e2b04-->
Để xem các bảng đếm này thực sự nắm bắt được điều gì, ta hãy truy vấn mô hình trigram tại ngữ cảnh `"the time"`, cụm từ xuất hiện dày đặc xuyên suốt cuốn tiểu thuyết viết về du hành thời gian.

<!--en:188a391a-->
Trong tập huấn luyện, `"the time"` xuất hiện 87 lần, được theo sau bởi `"traveller"` khoảng một nửa số lần và bởi `"machine"` khoảng một phần ba số lần – cho thấy bảng đếm dễ dàng nắm bắt các cụm từ trung tâm của cuốn tiểu thuyết. Thế nhưng những ngữ cảnh dồi dào như vậy lại là ngoại lệ hiếm hoi: ở hơn bốn trên năm cặp từ quan sát được, bảng huấn luyện chỉ ghi nhận duy nhất một phương án tiếp nối.

<!--en:4732c6df-->
### Lấy mẫu từ mô hình $n$-gram

<!--en:174fadf5-->
Quá trình sinh văn bản áp dụng trực tiếp :eqref:`eq_lm_factorization`: rút token kế tiếp từ phân phối có điều kiện theo tiền tố hiện tại, nối nó vào cuối chuỗi rồi lặp lại. Vì những đoạn đầu ra trông trôi chảy rất dễ che đậy hành vi chép thuộc lòng nguyên văn, ta đi kèm các mẫu sinh ra với một hàm chẩn đoán là `longest_copy`, đo độ dài chuỗi từ liên tiếp dài nhất trong văn bản sinh xuất hiện nguyên văn trong tập huấn luyện.

<!--en:85013ca3-->
Ta mồi từng mô hình bằng tiền tố `"the time"` và sinh tiếp 25 từ, để bộ sinh số ngẫu nhiên không cố định hạt giống hầu mỗi lần chạy đều tạo ra các mẫu mới.

<!--en:37b1df53-->
Mô hình unigram phát ra các từ theo tần suất kho ngữ liệu mà không hề có sự gắn kết ngữ pháp; mô hình bigram xâu chuỗi các cặp từ hợp lý cục bộ nhưng lang thang vô định vì mỗi từ chỉ phụ thuộc vào từ đứng sát trước nó; còn mẫu sinh từ trigram nghe đã giống văn phong H. G. Wells một cách đáng kinh ngạc.

<!--en:816a4a7f-->
Tuy nhiên, trên một kho ngữ liệu chỉ gồm 30 000 từ, mẫu trigram nghe giống Wells chủ yếu bởi phần lớn nội dung của nó *chính là* văn của Wells. Độ dài đoạn sao chép dài nhất phơi bày ngay hành vi này: tăng từ hai hoặc ba từ ở unigram lên dăm từ ở bigram, và thường lên tới bảy đến mười hai từ liên tiếp ở trigram. Bất cứ khi nào bộ lấy mẫu rơi vào một cặp từ chỉ có đúng một từ nối tiếp trong tập huấn luyện, nó bị ép đi vào một đường ray tất định duy nhất, phát lại nguyên văn cả mệnh đề của cuốn tiểu thuyết. Thay vì khái quát hóa, mô hình chỉ đang khâu vá các mảnh ghi nhớ lại với nhau. (Khi được ước lượng trên hàng tỷ từ, các bảng $n$-gram quả thực nắm bắt được cú pháp tiếng Anh cục bộ khá phong phú, đó là lý do chúng từng vận hành nhận dạng tiếng nói và dịch máy thống kê suốt nhiều thập niên.)

<!--en:301e40d4-->
### Tính thưa của số đếm

<!--en:7f06e922-->
Hiện tượng học thuộc lòng này là triệu chứng bề nổi của một nút thắt thống kê sâu xa hơn. Số lượng cụm $n$-gram *khả dĩ* là $|\mathcal{V}|^n$, tăng theo hàm mũ với $n$, trong khi số lượng cụm $n$-gram thực sự xuất hiện trong kho ngữ liệu chỉ tăng tuyến tính theo độ dài kho ngữ liệu. Ta có thể đo trực tiếp mức độ thưa kéo theo bằng cách kiểm tra xem bao nhiêu phần trăm các cụm $n$-gram trên tập tách riêng chưa từng xuất hiện dù chỉ một lần trong tập huấn luyện.

<!--en:2abafb50-->
Khoảng một phần mười hai số từ trong tập tách riêng chưa từng xuất hiện lúc huấn luyện, một nửa số cặp từ chưa từng gặp và gần chín trên mười bộ ba từ có số đếm bằng không. Dưới ước lượng hợp lý cực đại :eqref:`eq_ngram_mle`, mọi $n$-gram chưa từng gặp đều nhận xác suất bằng không – và chỉ một thừa số bằng không duy nhất trong :eqref:`eq_lm_factorization` cũng đủ gán xác suất bằng không cho toàn bộ một đoạn văn tiếng Anh hoàn toàn hợp lệ.

<!--en:d49ea02e-->
### Tần suất từ và định luật Zipf

<!--en:597eb530-->
Vì sao các bảng đếm lại trở nên thưa nhanh chóng đến vậy? Nguyên nhân gốc rễ nằm ở phân phối tần suất từ bị lệch cực mạnh trong ngôn ngữ tự nhiên. Sử dụng lớp `Vocab` từ :numref:`sec_text-sequence` vốn xếp hạng token theo tần suất giảm dần, ta hãy kiểm tra mười từ phổ biến nhất trong *The Time Machine*.

<!--en:3b9c2559-->
Mười từ xuất hiện nhiều nhất này chẳng hé lộ điều gì về du hành thời gian: chúng toàn là mạo từ, đại từ và giới từ (thường gọi là *từ dừng*), và hầu như bất kỳ tiểu thuyết thời Victoria nào cũng cho ra danh sách gần như y hệt. Điều đáng kinh ngạc nằm ở độ dốc suy giảm tần suất: ngay từ phổ biến thứ mười đã có tần suất chưa bằng một phần năm từ đứng đầu. Khi vẽ trên hệ trục log–log, tần suất theo thứ hạng bám rất sát một đường thẳng kể từ sau vài thứ hạng đầu tiên – dấu hiệu đặc trưng của một quy luật lũy thừa. Cụ thể, tần suất $n_i$ của từ phổ biến $i^\textrm{th}$ tuân theo *định luật Zipf*:

<!--en:7713d3dc-->
với số mũ $s$ và hằng số $c$. Hàm trợ giúp `zipf_fit` dưới đây ước lượng $s$ và $c$ bằng cách khớp một đường thẳng trong không gian log–log trên dải hạng từ 10 đến 1000.

<!--en:ee26fdd4-->
Áp dụng `zipf_fit` lên dãy tần suất từ `freqs` lấy từ `vocab.token_freqs`, ta in ra số mũ khớp được $s$ và vẽ chồng đường quy luật lũy thừa lên biểu đồ số đếm thực nghiệm.

<!--en:1d29f40e-->
Số mũ khớp được nằm sát giá trị 1, trùng với quan sát kinh điển của Zipf trên các ngôn ngữ tự nhiên. Các phân phối lũy thừa đều có đuôi nặng: mặc dù từng từ hiếm riêng lẻ rất ít khi xuất hiện, có nhiều từ hiếm phân biệt đến mức gộp chung lại chúng chiếm một tỷ trọng đáng kể trong bất kỳ văn bản nào. Để xem các cụm bigram và trigram có hành xử tương tự hay không, ta tính đường cong tần suất của chúng, khớp số mũ Zipf, đo tỷ lệ các $n$-gram phân biệt chỉ xuất hiện đúng một lần rồi vẽ cả ba đường cong trên cùng đồ thị.

<!--en:1e359bbf-->
Các cặp từ và bộ ba từ cũng tuân theo quy luật lũy thừa, dù với số mũ nhỏ hơn (xấp xỉ 0.7 và 0.5). Điểm sống còn đối với các mô hình dựa trên đếm là phần đuôi trở nên nặng hơn dữ dội khi $n$ tăng: trong khi một nửa số từ đơn phân biệt chỉ xuất hiện một lần, có tới hơn chín phần mười số trigram phân biệt là các phần tử đơn độc mà ước lượng xác suất chỉ dựa vào vỏn vẹn một lần quan sát duy nhất. Chính chiếc đuôi nặng này gây ra cơn lũ trigram chưa từng gặp trên văn bản tách riêng: mọi mô hình ước lượng độc lập từng ngữ cảnh đều đòi hỏi lượng dữ liệu tăng theo hàm mũ mỗi khi kéo dài thêm ngữ cảnh.

<!--en:452c1ec1-->
## Perplexity và kỹ thuật làm trơn

<!--en:0d595c81-->
### Perplexity

<!--en:4780f5ab-->
Việc kiểm tra trực tiếp các bảng đếm đã phơi bày mức độ thưa nghiêm trọng mà những đoạn văn bản lấy mẫu trước đó che khuất. Trước khi tìm cách sửa chữa các bảng đếm này, ta cần một thước đo định lượng bài bản để phân định xem một cải tiến có thực sự nâng cao khả năng khái quát hóa hay không. Đánh giá xác suất đồng thời trên văn bản tách riêng là điểm xuất phát tự nhiên, nhưng xác suất thô của cả chuỗi lại co nhỏ theo hàm mũ cùng độ dài văn bản: mọi mô hình đều gán cho *War and Peace* của Tolstoy xác suất nhỏ hơn vô số lần so với *The Little Prince* của Saint-Exupéry, bất kể chất lượng mô hình tốt xấu ra sao. Thứ ta cần là một giá trị trung bình tính trên mỗi token.

<!--en:1192a422-->
Lý thuyết thông tin cung cấp đúng đại lượng đó. Trong :numref:`subsec_info_theory_basics`, ta đã biết mất mát entropy chéo của một bộ phân loại xác suất bằng *độ bất ngờ* của nhãn thực – tức đối logarit của xác suất được gán cho nhãn ấy. Vì mô hình ngôn ngữ đóng vai trò bộ phân loại token kế tiếp tại mọi vị trí, ta đánh giá nó thông qua độ bất ngờ trung bình trên toàn bộ $T$ token của chuỗi:

<!--en:3af94cfa-->
trong đó $P$ là phân phối dự báo của mô hình và $x_t$ là token thực tế tại bước $t$. Nhờ phép lấy trung bình chuẩn hóa theo độ dài, các văn bản dài ngắn khác nhau có thể đem so sánh trực tiếp với nhau. Trong xử lý ngôn ngữ tự nhiên, theo thông lệ người ta báo cáo lũy thừa cơ số tự nhiên của :eqref:`eq_avg_ce_for_lm`, được gọi là *perplexity* :cite:`Jelinek.Mercer.Bahl.ea.1977`:

<!--en:0bcc4e89-->
Nói một cách tương đương, perplexity là trung bình nhân của nghịch đảo xác suất mà mô hình gán cho từng token quan sát được. Một mô hình luôn gán xác suất $1/4$ cho mọi token mục tiêu sẽ đạt perplexity bằng 4, khớp đúng với mức bất định khi chọn ngẫu nhiên đều giữa bốn ứng viên đồng khả năng. Vì thế, perplexity có cách diễn giải hết sức tự nhiên là *hệ số phân nhánh hiệu dụng* của mô hình trên mỗi token. Ba trường hợp giới hạn sau giúp định vị thang đo này:

<!--en:c12f668a-->
* Một mô hình luôn dự đoán đúng token thực với xác suất bằng 1 đạt mức perplexity nhỏ nhất có thể là 1.

<!--en:d7d203d9-->
* Một mô hình gán xác suất bằng 0 cho dù chỉ một token quan sát được duy nhất sẽ chịu perplexity vô hạn.

<!--en:f8024e04-->
* Một mô hình cơ sở luôn dự đoán phân phối đều trên toàn bộ từ vựng đạt perplexity bằng $|\mathcal{V}|$, xác lập cận trên mà bất kỳ mô hình hữu ích nào cũng phải vượt qua.

<!--en:b37ad5bc-->
Các mô hình $n$-gram hợp lý cực đại chưa làm trơn của chúng ta vấp ngay vào trường hợp thứ hai: vì chúng gán xác suất bằng không cho mọi cụm $n$-gram chưa từng gặp, chỉ một bộ ba từ mới trong văn bản tách riêng cũng đẩy perplexity ra vô cực. Muốn đánh giá và so sánh các mô hình đếm một cách có ý nghĩa, trước hết ta phải *làm trơn* các số đếm để triệt tiêu những điểm không.

<!--en:07b230ca-->
### Làm trơn Laplace

<!--en:731a7653-->
Giải pháp kinh điển là *làm trơn Laplace* (còn gọi là làm trơn cộng $\alpha$), cộng thêm một hằng số dương $\alpha > 0$ vào mọi số đếm ở tử số và cộng $\alpha |\mathcal{V}|$ vào mẫu số để phân phối thu được vẫn đảm bảo chuẩn hóa:

<!--en:77add483-->
Giờ đây mọi cụm $n$-gram chưa từng gặp đều nhận một xác suất dương nhỏ, và bất kỳ ngữ cảnh hoàn toàn mới nào cũng mặc định lùi về phân phối đều $1/|\mathcal{V}|$. Ý tưởng này đã ra đời trước mô hình hóa ngôn ngữ tới hai thế kỷ: Laplace từng giới thiệu nó với $\alpha = 1$ nhằm ước lượng xác suất mặt trời sẽ mọc vào ngày mai khi biết mặt trời đã mọc đều đặn mỗi ngày từ trước đến nay.

<!--en:9e5c7f0e-->
Trước tiên ta gắn thêm phương thức `prob` có làm trơn Laplace vào `NGramLM` để lập trình :eqref:`eq_laplace_smoothing` dựa trên hằng số làm trơn `alpha` lưu trong mô hình.

<!--en:b62afb89-->
Sau khi đã có `prob`, hàm `eval_nll` cộng tổng đối log hợp lý dọc theo một chuỗi token để ta tính perplexity trên tập tách riêng `words_val` ứng với từng bậc $n$-gram.

<!--en:b397eda4-->
Dưới phép làm trơn Laplace, mô hình trigram – vốn sinh ra những đoạn mẫu trông thuyết phục nhất – rốt cuộc lại chịu perplexity kiểm định *tệ nhất* với khoảng cách rất xa, trong khi bigram chỉ nhỉnh hơn unigram chút ít. Tính thưa của số đếm lý giải trọn vẹn cả hai kết quả: khi 87% số trigram trên tập kiểm định là chưa từng gặp, đại đa số dự đoán của trigram đều sụp về những phỏng đoán làm trơn gần như phân phối đều. Tinh chỉnh $\alpha$ cũng không cứu vãn nổi tình thế: ngay cả giá trị $\alpha$ tối ưu trong Bài tập :exref:`ex_language-model-smoothing-constant` vẫn để perplexity của trigram nằm trên mức 2400. Những mẫu sinh trôi chảy hóa ra lại là kim chỉ nam đầy sai lệch khi đánh giá năng lực khái quát hóa.

<!--en:a909f686-->
Các con số trên phơi bày hai khiếm khuyết cốt lõi của làm trơn Laplace. Thứ nhất, nó rải đều khối lượng xác suất cho mọi từ nối tiếp chưa gặp, phớt lờ mức độ phổ biến tự nhiên của từng từ nói chung. Thứ hai, nó không biết lùi về các ngữ cảnh ngắn hơn: một trigram chưa gặp luôn nhận cùng một ước lượng phẳng lì cho dù hai từ cuối của nó tạo thành một bigram quen thuộc hay một cặp từ phi lý.

<!--en:a56a15c9-->
### Làm trơn Kneser–Ney

<!--en:e612c040-->
Kỹ thuật làm trơn Kneser–Ney :cite:`Kneser.Ney.1995`, dưới dạng nội suy của :citet:`Chen.Goodman.1999`, khắc phục đồng thời cả hai khiếm khuyết và thống trị ngôi vị mô hình ngôn ngữ dựa trên đếm mạnh nhất suốt hai thập niên. Ký hiệu $u$ là ngữ cảnh gồm $n-1$ token, $w$ là token kế tiếp và $u'$ là ngữ cảnh ngắn hơn thu được khi bỏ bớt token cũ nhất ở đầu $u$. Phương pháp kết hợp chặt chẽ ba ý tưởng ăn khớp với nhau.

<!--en:69ac1cd8-->
Ý tưởng đầu tiên là *chiết khấu tuyệt đối*. Số đếm thực nghiệm luôn đánh giá cao một cách có hệ thống tần suất thực của các biến cố hiếm: một cụm $n$-gram xuất hiện đúng một lần khi huấn luyện thì tính trung bình sẽ xuất hiện ít hơn một lần trong một mẫu mới có cùng kích thước, do độ chệch chọn lọc giữa bể chứa khổng lồ các $n$-gram hiếm. Trừ đi một mức chiết khấu cố định $0 < D < 1$ khỏi mọi số đếm khác không sẽ hiệu chỉnh độ chệch dương này – tác động mạnh nhất ở những số đếm nhỏ nơi độ méo lớn nhất – đồng thời giải phóng tổng khối lượng xác suất bằng $D\,S(u)/N(u)$ tại ngữ cảnh $u$, trong đó $S(u)$ là số loại token phân biệt xuất hiện ngay sau $u$ trong tập huấn luyện.

<!--en:ff6c7e41-->
Ý tưởng thứ hai là *nội suy*: thay vì dàn đều phần khối lượng xác suất vừa chiết khấu, ta phân bổ nó cho ước lượng ở bậc thấp hơn kế tiếp $P_\textrm{KN}(w \mid u')$, được định nghĩa đệ quy theo đúng quy tắc đó cho tới tận mức sàn phân phối đều $1/|\mathcal{V}|$:

<!--en:507c0a9a-->
Theo công thức đệ quy này, một ngữ cảnh xuất hiện nhiều lần chủ yếu dựa vào số đếm thực nghiệm của riêng nó, trong khi một ngữ cảnh từng đi kèm nhiều từ nối tiếp đa dạng sẽ chuyển nhiều trọng số hơn xuống ngữ cảnh ngắn hơn – phản ánh trực giác rằng ngữ cảnh nào từng mở ra nhiều lối đi tiếp trong quá khứ thì cũng dễ đón nhận thêm những từ tiếp nối mới. Nếu ngữ cảnh $u$ hoàn toàn chưa từng xuất hiện khi huấn luyện, toàn bộ khối lượng xác suất được chuyển thẳng xuống bậc dưới: $P_\textrm{KN}(w \mid u) = P_\textrm{KN}(w \mid u')$.

<!--en:01548614-->
Ý tưởng thứ ba thay đổi *đại lượng* mà các bậc thấp hơn thực hiện đếm. Bởi phân phối bậc thấp chủ yếu được gọi tới để chấm điểm những từ chưa xuất hiện trong ngữ cảnh dài hơn, nó cần đo mức độ sẵn sàng bước vào *các ngữ cảnh mới* của một từ thay vì tần suất thô của từ đó trong kho ngữ liệu. Trong văn bản huấn luyện của ta, từ `"traveller"` xuất hiện 49 lần nhưng chỉ đứng sau đúng hai từ phân biệt (`"time"` 48 lần và `"real"` một lần), trong khi `"said"` xuất hiện 76 lần sau 48 từ đứng trước khác nhau. Tần suất unigram thô sẽ lầm lẫn dự đoán `"traveller"` hăng hái gần ngang `"said"` trong một ngữ cảnh lạ, trái lại phép đếm số từ đứng trước phân biệt nhận ra ngay rằng `"traveller"` hiếm khi xuất hiện mà thiếu `"time"`. (Ví dụ kinh điển của xử lý ngôn ngữ tự nhiên là từ `"Francisco"`, xuất hiện rất nhiều trên báo chí nhưng hầu như chỉ đi ngay sau `"San"`.) Vì lẽ đó, tại mọi bậc thấp hơn bậc cao nhất, Kneser–Ney thay $N(u, w)$ bằng *số đếm tiếp nối* – tức số lượng token phân biệt đứng ngay trước $(u, w)$ trong tập huấn luyện – còn $N(u)$ và $S(u)$ cũng được tính tương tự từ chính các số đếm tiếp nối đó.

<!--en:6bda739e-->
Tuyệt vời hơn nữa, tham số chiết khấu $D$ có sẵn công thức ước lượng dạng đóng gọn sạch do :citet:`Ney.Essen.Kneser.1994` thiết lập: $D = c_1 / (c_1 + 2 c_2)$ ở từng bậc, trong đó $c_1$ và $c_2$ lần lượt là số lượng cụm $n$-gram phân biệt ở bậc đó xuất hiện đúng một lần và đúng hai lần (sử dụng số đếm tiếp nối đối với các bậc dưới bậc cao nhất).

<!--en:ee9a8339-->
Hàm `kneser_ney` dưới đây lập trình đầy đủ :eqref:`eq_kneser_ney`: nó kiểm đếm các cụm $n$-gram ở bậc cao nhất, suy ra số đếm tiếp nối cho mọi bậc thấp hơn từ các bộ phân biệt của bậc ngay trên, tính $N(u)$, $S(u)$ cùng $D$, rồi tính đệ quy dọc theo chuỗi token để trả về log-xác suất (theo đơn vị nat) của từng token khi biết tiền tố hiện có.

<!--en:4de59dac-->
Trước khi chấm điểm toàn bộ tập kiểm định, ta hãy quan sát Kneser–Ney vận hành trên ngữ cảnh quen thuộc `"the time"`. Đoạn mã dưới đây in ra hệ số chiết khấu trigram $D$ và so sánh xác suất mà Kneser–Ney cùng làm trơn Laplace gán cho ba ứng viên nối tiếp: `"traveller"` (từ theo sau `"the time"` trong 47 trên 87 lần xuất hiện lúc huấn luyện) cùng hai từ chưa từng theo sau ngữ cảnh này lúc huấn luyện là `"was"` và `"filby"`.

<!--en:2a2d8957-->
Hệ số chiết khấu trigram xấp xỉ $0.9$, trừ đi gần trọn một đơn vị khỏi mọi trigram quan sát được – phản ánh sống động mức độ nhiễu lớn của những quan sát chỉ có số đếm bằng một. Đối với một trigram phổ biến có số đếm 47, việc trừ đi $0.9$ hầu như không đáng kể, giữ xác suất của `"traveller"` nằm sát tần suất thực nghiệm $47/87$, trong khi làm trơn Laplace phung phí gần một phần ba khối lượng xác suất đó rải ra khắp từ vựng. Sự đối lập trên các từ tiếp nối chưa gặp còn sắc nét hơn: làm trơn Laplace đối xử với `"was"` và `"filby"` y hệt nhau, trong khi Kneser–Ney nhận biết `"was"` đi sau hàng loạt ngữ cảnh đa dạng còn `"filby"` chỉ xuất hiện ở rất ít ngữ cảnh, từ đó tách xác suất của chúng cách nhau hơn một bậc độ lớn. Ta hãy đo xem cơ chế này mang lại cải thiện bao nhiêu trên văn bản tách riêng.

<!--en:de24ffdd-->
Kneser–Ney đảo ngược hoàn toàn bảng xếp hạng. Ngay cả mô hình unigram của nó cũng đánh bại mô hình Laplace, bigram cắt giảm gần một nửa perplexity, và trigram vượt lên dẫn đầu toàn bộ các mô hình đếm vì những trigram chưa gặp được lùi trơn tru về các ước lượng tiếp nối bigram và unigram đã hiệu chuẩn tốt thay vì sụp về phỏng đoán đều. Dù vậy, hãy lưu ý rằng trigram chỉ cải thiện khiêm tốn so với bigram: bởi phần lớn trigram trên tập kiểm định vẫn chưa từng gặp, mô hình trigram buộc phải lùi về bigram ở đa số vị trí. Đạt perplexity thấp trên văn bản *chưa từng gặp* là phép thử định danh của một mô hình ngôn ngữ, và perplexity sẽ đóng vai trò mốc chuẩn chính cho các mô hình nơ-ron tiếp theo.

<!--en:902dd94e-->
Tuy nhiên, Kneser–Ney vẫn chia sẻ một giới hạn căn bản với mọi phương pháp dựa trên đếm: dù việc làm trơn phân phối lại khối lượng xác suất để tránh các điểm không, nó không thể suy luận được tổ hợp chưa gặp nào là hợp lý về mặt ngữ nghĩa. Vì bảng đếm đối xử với mỗi token như một ký hiệu nguyên tử tách biệt hoàn toàn, nó không có cách nào biết rằng `"cat"` và `"feline"` chia sẻ vai trò cú pháp lẫn ngữ nghĩa, hay câu `"I want to eat, grandma"` thì vô hại còn `"I want to eat grandma"` thì đáng báo động. Muốn chia sẻ sức mạnh thống kê giữa các từ và ngữ cảnh có liên hệ với nhau, ta cần tới những biểu diễn liên tục học được – chính là động lực để chuyển sang mạng nơ-ron trong :numref:`sec_rnn`.

<!--en:61bb8a82-->
### Số bit trên mỗi byte

<!--en:2734e2e1-->
Perplexity mang một hạn chế chí mạng: giá trị của nó gắn chặt với cách tách token. Vì mô hình mức ký tự chỉ chọn giữa 27 ký hiệu ở mỗi bước trong khi mô hình mức từ phải chọn giữa hàng nghìn từ, perplexity thô của chúng nằm trên hai thang đo hoàn toàn khác biệt và không thể đem so sánh trực tiếp. Thế nhưng cách tách token chỉ là một lựa chọn thiết kế nội bộ (:numref:`sec_text-sequence`), còn một thước đo đánh giá công bằng phải bất biến với lựa chọn đó. May mắn là cách khắc phục rất đơn giản: chỉ cần thay mẫu số. Thay vì chia tổng độ bất ngờ cho số lượng token, ta chia cho số *byte* của văn bản được đánh giá – một đại lượng chỉ phụ thuộc duy nhất vào bản thân văn bản. Đo độ bất ngờ theo đơn vị bit (logarit cơ số 2) cho ta *số bit trên mỗi byte* (bpb):

<!--en:32a6a3d4-->
trong đó $B$ là độ dài tính bằng byte UTF-8 của văn bản đánh giá. Số bit trên mỗi byte mang ý nghĩa vận hành trực tiếp là tỷ suất nén không mất dữ liệu: khi ghép cặp với bộ mã hóa số học, một mô hình đạt $\textrm{bpb}$ bit trên mỗi byte sẽ nén văn bản về tỷ lệ $\textrm{bpb}/8$ so với dung lượng byte gốc.

<!--en:577da165-->
Để đối chiếu trực tiếp perplexity với số bit trên mỗi byte, ta khớp các mô hình trigram – trước hết bằng làm trơn Laplace rồi bằng Kneser–Ney – trên cùng văn bản huấn luyện đã chuẩn hóa dưới ba chế độ tách token: ký tự, từ và bộ từ vựng BPE 1024 token (huấn luyện trên tập huấn luyện đã chuẩn hóa bằng bộ tách token từ :numref:`sec_text-sequence`). Cần lưu ý một chi tiết tinh tế để phép so sánh hoàn toàn trung thực: bất cứ khi nào mô hình mức từ dự đoán `<unk>`, nó vẫn chưa chỉ rõ cụ thể từ ngoài từ vựng *nào* đã xuất hiện. Muốn mã hóa không mất dữ liệu văn bản tách riêng, mô hình từ vẫn phải đánh vần từng ký tự của từ lạ đó ra, vì vậy ta cộng thêm $\log_2 27$ bit cho mỗi chữ cái cộng với dấu cách theo sau – tức chi phí mã hóa đều từng ký tự từ bộ 27 ký hiệu chuẩn hóa.

<!--en:70815cf7-->
Nếu đo bằng perplexity thô, ba mô hình làm trơn Laplace trông như cách xa nhau hơn hai bậc độ lớn; nhưng khi đo bằng số bit trên mỗi byte, chúng lại nằm sát nhau trong khoảng một phần ba bit, và mô hình ký tự tưởng như bỏ xa về perplexity hóa ra không còn giữ ngôi đầu. Ở một bậc Markov cố định $n$, token càng thô thì càng bao phủ quãng văn bản dài hơn: ngữ cảnh hai từ vươn ngược lại khoảng mười ký tự, trong khi hai ký tự thậm chí chưa phủ hết một âm tiết. Mô hình mức từ lẽ ra đã dẫn đầu nếu không bị phạt bởi các từ ngoài từ vựng – phần chi phí đánh vần cộng thêm khoảng $0.6$ bit mỗi byte đẩy nó tụt xuống vị trí cuối cùng dưới làm trơn Laplace. BPE mức byte hoàn toàn không chịu khoản phạt từ ngoài từ vựng nào, đạt mức nén tốt nhất và cung cấp thêm một lý do thuyết phục nữa giải thích vì sao các mô hình ngôn ngữ hiện đại đều chọn tách token từ con.

<!--en:9cbe8956-->
Ở cột cuối cùng, Kneser–Ney gọt giảm hơn nửa bit mỗi byte cho cả hai mô hình trigram BPE và từ, trong khi giữ trigram ký tự gần như không đổi bởi chỉ với 27 ký hiệu thì rất ít trigram ký tự bị khuyết nên phép làm trơn không có nhiều việc để làm. Ở mức xấp xỉ $1.9$ bit trên mỗi byte, mô hình trigram BPE làm trơn Kneser–Ney là đường cơ sở dựa trên đếm mạnh nhất của chúng ta.

<!--en:426b3e15-->
Vì vậy, số bit trên mỗi byte là thước đo tiêu chuẩn khi so sánh các mô hình ngôn ngữ hiện đại xây dựng trên những bộ từ vựng khác nhau (chẳng hạn so mô hình 50 000 token với mô hình 200 000 token). Ba cột mốc sau giúp định vị thang đo này: các thí nghiệm con người đoán chữ kinh điển của Shannon ước lượng entropy của tiếng Anh in ấn ở mức khoảng 1 bit mỗi ký tự :cite:`Shannon.1951`; các mô hình ngôn ngữ nơ-ron hiện đại nén văn bản web đa dạng xuống thấp hơn nhiều so với mốc 1 bit mỗi byte; còn các mô hình dựa trên đếm trong mục này nằm trong khoảng từ $1.9$ đến $2.8$ bit mỗi byte.

<!--en:5a5d5b73-->
## Phân hoạch chuỗi

<!--en:ee371335-->
Các mô hình ngôn ngữ nơ-ron ở những mục kế tiếp nhận đầu vào là các minibatch gồm những chuỗi con token BPE có độ dài cố định do bộ tách token từ :numref:`sec_text-sequence` tạo ra. Bây giờ ta hãy lắp ráp luồng dữ liệu đó.

<!--en:004ac7b6-->
Hãy hình dung kho ngữ liệu đã tách token như một dòng liên tiếp duy nhất gồm các định danh token $x_1, x_2, x_3, \ldots$. Một cửa sổ đầu vào dài $T$ bắt đầu tại vị trí $t$ chứa $x_t, \ldots, x_{t+T-1}$, còn chuỗi mục tiêu ghép cặp với nó chính là cửa sổ ấy dịch sang phải một token, tức $x_{t+1}, \ldots, x_{t+T}$. Khi mô hình bước dọc qua cửa sổ đầu vào, nó dự đoán token tiếp theo tại mọi vị trí, nên mỗi cửa sổ cung cấp $T$ nhãn mục tiêu dự đoán token kế tiếp có giám sát. Mọi vị trí bắt đầu trong kho ngữ liệu trừ $T$ token cuối cùng đều xác định một cửa sổ hợp lệ, trong đó hai cửa sổ kề nhau chồng lấn trên toàn bộ trừ đúng một token (:numref:`fig_lang_model_data`). Trong quá trình huấn luyện, ta lấy mẫu ngẫu nhiên các minibatch gồm những cửa sổ này nhằm đảm bảo tính xáo trộn mà hạ gradient ngẫu nhiên đòi hỏi.

<!--en:ba53549f-->
![Hai cửa sổ đầu vào đầu tiên có độ dài $T = 5$ trên các token BPE mở đầu *The Time Machine* (ký hiệu ␣ đánh dấu khoảng trắng đứng đầu). Mỗi mục tiêu là chuỗi đầu vào tương ứng dịch về phía trước một token, và hai cửa sổ liên tiếp chồng lấn nhau ở tất cả trừ một token; mỗi minibatch gom các cửa sổ được rút ngẫu nhiên.](../img/mdl-rnn-partitioning.svg)

<!--en:1025ad20-->
Hàm khởi tạo `TimeMachine` bên dưới kết nối hoàn chỉnh luồng xử lý: tải cuốn tiểu thuyết về, huấn luyện bộ tách token BPE từ :numref:`sec_text-sequence`, mã hóa văn bản thành dãy định danh số nguyên rồi xếp chồng toàn bộ các cửa sổ chồng lấn có độ dài `num_steps` thành hai mảng gióng hàng đầu vào (`X`) và mục tiêu (`Y`). Bộ tách token sau huấn luyện được lưu đồng thời trên `data.tokenizer` và `data.vocab` để ta có thể giải mã định danh ngược về văn bản cũng như truy vấn `len(data.vocab)` một cách thống nhất qua mọi chế độ tách token.

<!--en:0013d7d6-->
Các mảng MXNet mặc định lưu số thực float32 nếu không chỉ định rõ, do đó hàm khởi tạo trên MXNet yêu cầu tường minh kiểu số nguyên cho các định danh token.

<!--en:c72f1753-->
Ta dành `num_train` cửa sổ đầu tiên cho huấn luyện và `num_val` cửa sổ tiếp theo cho kiểm định. Vì các cửa sổ liền kề chồng lấn rất mạnh, những cửa sổ nằm ngay sát sau tập huấn luyện sẽ chứa các token vốn đã xuất hiện làm nhãn mục tiêu lúc huấn luyện; bỏ qua một vùng đệm gồm `num_steps` cửa sổ tại ranh giới giúp ngăn chặn triệt để rò rỉ dữ liệu giữa tập huấn luyện và tập kiểm định. Trong lúc kiểm định, các minibatch được duyệt tuần tự mà không xáo trộn.

<!--en:cdd0d6f8-->
Mỗi minibatch gồm hai tensor số nguyên có kích thước (`batch_size`, `num_steps`). Giải mã thử một hàng mẫu xác nhận rằng `X` chứa văn xuôi của Wells còn `Y` được dịch về trước đúng một token.

<!--en:11e057a8-->
Một cửa sổ gồm các token BPE cung cấp lượng ngữ cảnh phong phú hơn xa bất kỳ bảng đếm nào có thể khai thác – các bảng đếm mức từ của ta đã cạn kiệt dữ liệu ngay khi mới lùi lại lịch sử hai từ. Trong mục tiếp theo, ta sẽ thay thế các bảng tra cứu bằng một mạng nơ-ron biết nén tiền tố dài tùy ý vào một trạng thái ẩn học được.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:12388241-->
Một mô hình ngôn ngữ gán xác suất cho các chuỗi token, và quy tắc dây chuyền của xác suất đưa bài toán này về dự đoán token kế tiếp, cho phép cùng một mô hình vừa chấm điểm vừa sinh văn bản. Dưới giả định Markov, các mô hình $n$-gram ước lượng xác suất token kế tiếp trực tiếp từ số đếm trong kho ngữ liệu; dù đơn giản khi xây dựng và có thể sinh các đoạn mẫu trôi chảy cục bộ, chúng vấp phải không gian ngữ cảnh bùng nổ hàm mũ cùng phân phối đuôi nặng kiểu Zipf, khiến đa số cụm $n$-gram quan sát được chỉ xuất hiện một lần và làm mô hình học thuộc lòng thay vì khái quát hóa. Perplexity – lũy thừa của entropy chéo trung bình mỗi token – đo hệ số phân nhánh hiệu dụng của mô hình và vạch rõ vì sao trigram làm trơn Laplace hoạt động kém cỏi trên văn bản tách riêng. Làm trơn Kneser–Ney nội suy chiết khấu các số đếm quan sát được rồi phân phối lại phần khối lượng xác suất giải phóng xuống số đếm tiếp nối ở bậc thấp hơn, tạo nên những mô hình dựa trên đếm mạnh nhất nhưng vẫn không thể khái quát hóa giữa các token gần gũi về ngữ nghĩa. Vì perplexity phụ thuộc vào độ mịn từ vựng, số bit trên mỗi byte cung cấp tỷ suất nén bất biến với cách tách token để so sánh công bằng giữa các mô hình. Cuối cùng, để cấp dữ liệu cho các mô hình ngôn ngữ nơ-ron ở những mục tới, ta biến đổi kho ngữ liệu đã tách token BPE thành các cửa sổ đầu vào–mục tiêu độ dài cố định có chồng lấn kèm một khoảng đệm sạch ngăn rò rỉ sang tập kiểm định.

<!--en:2294243a-->
## Bài tập

<!--en:30a1fcba-->
1. **Lưu trữ dày đặc so với lưu trữ thưa.** Xét một mô hình 5-gram trên bộ từ vựng gồm $|\mathcal{V}| = 50{,}000$ token mức từ.
    1. Một bảng dày đặc lưu đầy đủ các xác suất có điều kiện :eqref:`eq_ngram_mle` chứa bao nhiêu phần tử?
    1. Giả sử ngược lại rằng ta chỉ lưu những cụm 5-gram thực sự quan sát được trong kho ngữ liệu một nghìn tỷ token, mỗi phần tử tốn 16 byte. Cần tối đa bao nhiêu bộ nhớ, và tỷ lệ bao phủ trên toàn bộ các cụm 5-gram khả dĩ là bao nhiêu?
    1. Bộ từ vựng mức từ trong :numref:`subsec_markov-models-and-n-grams` có $|\mathcal{V}| = 4{,}316$ mục từ, và đoạn mã ở đó đã in ra số lượng trigram từ phân biệt trong văn bản huấn luyện. Tỷ lệ bao nhiêu trong toàn bộ các trigram khả dĩ xuất hiện khi huấn luyện? Tỷ lệ bao nhiêu các trigram của tập tách riêng có mặt trong tập huấn luyện? Từ đó, tỷ lệ bao phủ tính ở câu (b) có phải là ước lượng tốt cho tần suất một truy vấn trên văn bản mới tìm thấy cụm 5-gram của nó trong bảng hay không?

<!--en:fcd0f1f2-->
1. [code] **Hằng số làm trơn.** Hãy quét $\alpha$ trong :eqref:`eq_laplace_smoothing` qua 19 giá trị $\alpha = 10^{k/4}$ với $k = -16, -15, \ldots, 2$ cho ba mô hình từ unigram, bigram và trigram, rồi vẽ perplexity trên tập tách riêng theo $\alpha$ trên trục logarit.
    1. Giá trị $\alpha$ tốt nhất thay đổi như thế nào theo $n$, và vì sao?
    1. Hãy xếp hạng ba mô hình – mỗi mô hình lấy tại giá trị $\alpha$ tối ưu của riêng nó – theo perplexity kiểm định. Thứ hạng này khác gì so với thứ hạng đã in trong :numref:`subsec_perplexity` ở mức mặc định $\alpha = 0.01$ của `NGramLM`?
   :exlabel:`ex_language-model-smoothing-constant`

<!--en:1e5fc863-->
1. **Perplexity trên phân phối lệch.** Một kho ngữ liệu huấn luyện trên mười ký hiệu bao gồm một ký hiệu chiếm 91% số lần xuất hiện và chín ký hiệu còn lại mỗi ký hiệu chiếm 1%.
    1. Hãy tính perplexity của mô hình unigram ước lượng từ kho ngữ liệu này trên một văn bản kiểm tra dài rút từ cùng phân phối. Con số đó so với kích thước từ vựng bằng mười như thế nào?
    1. Mô hình unigram mức từ trong :numref:`subsec_perplexity` lựa chọn giữa hàng nghìn loại từ khác nhau. Hãy đọc giá trị perplexity kiểm định của nó như số lượng lựa chọn đồng khả năng hiệu dụng, và dùng định luật Zipf :eqref:`eq_zipf_law` giải thích vì sao con số này nhỏ hơn $|\mathcal{V}|$ rất nhiều.

    *Phỏng theo Daniel Jurafsky và James H. Martin, [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/), bản thảo ấn bản lần 3, Bài tập 3.12.*

<!--en:ab398937-->
1. **Các cửa sổ chồng lấn.** Lớp `d2l.TimeMachine` dựng một hàng gồm `num_steps + 1` token liên tiếp cho mọi vị trí bắt đầu khả dĩ trong kho ngữ liệu. `num_steps` token đầu tiên của hàng tạo thành một hàng của `X`, còn `num_steps` token cuối tạo thành hàng tương ứng của `Y`. `num_train` hàng đầu tiên đưa vào tập huấn luyện, `num_steps` hàng kế tiếp bị loại bỏ và `num_val` hàng tiếp sau đưa vào tập kiểm định (:numref:`subsec_partitioning-seqs`). Xét `num_steps=32`, `num_train=10000` và `num_val=5000`.
    1. Nếu tính gộp cả token đầu vào lẫn token mục tiêu, các hàng huấn luyện chạm tới những vị trí nào trong kho ngữ liệu, và các hàng kiểm định chạm tới những vị trí nào? Sẽ có bao nhiêu vị trí bị cả hai tập cùng chạm tới nếu ta không bỏ hàng đệm nào, và vì sao điều đó lại thổi phồng điểm số kiểm định?
    1. Trong mỗi epoch, một token nằm ở phần bên trong của miền huấn luyện đóng vai trò làm nhãn mục tiêu bao nhiêu lần?
    1. Nếu chia toàn bộ kho ngữ liệu dài khoảng 66 000 token thành các cửa sổ dài 32 token không chồng lấn nhau thì thu được bao nhiêu cửa sổ? Hãy so sánh cách chia này với 10 000 hàng huấn luyện chồng lấn về số lượng cửa sổ cũng như số lượng vị trí kho ngữ liệu phân biệt được bao phủ.

<!--en:79f73761-->
1. [code] **Chuẩn hóa xác suất qua các độ dài chuỗi.** ● Lớp `NGramLM` không có token kết thúc chuỗi. Hãy huấn luyện một mô hình bigram `NGramLM` với $\alpha = 1$ và `vocab_size=3` trên một chuỗi ngắn viết bằng bộ từ vựng ba ký hiệu. Dùng `prob` và quy tắc dây chuyền :eqref:`eq_lm_factorization` để tính tổng xác suất của toàn bộ các chuỗi có độ dài 2, và tính riêng tổng xác suất của toàn bộ các chuỗi có độ dài 3.
    1. Mỗi tổng bằng bao nhiêu, và hai tổng đó nói lên điều gì về mô hình khi xét như một phân phối xác suất trên tập các chuỗi không ấn định trước độ dài?
    1. Hãy thêm một token kết thúc chuỗi vào từ vựng sao cho `vocab_size=4`, đồng thời nối token này vào cuối chuỗi huấn luyện. Coi một chuỗi là hoàn chỉnh ngay khi nó phát ra token này. Hãy chứng minh rằng tổng xác suất của mọi chuỗi hoàn chỉnh lúc này bằng đúng một. Tính chất nào của mô hình loại trừ khả năng tồn tại khối lượng xác suất dương trên những chuỗi kéo dài vô tận không bao giờ kết thúc?

    *Phỏng theo Daniel Jurafsky và James H. Martin, [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/), bản thảo ấn bản lần 3, Bài tập 3.5.*

<!--en:8242db42-->
1. [code] **Trigram đã gặp và chưa gặp.** ● Hãy chia các vị trí trên tập tách riêng kể từ từ thứ ba trở đi thành hai nhóm tùy theo việc cụm trigram từ kết thúc tại vị trí đó đã từng xuất hiện trong tập huấn luyện hay chưa. Lấy hai mô hình từ bigram và trigram, mỗi mô hình đặt tại giá trị $\alpha$ tốt nhất từ lượt quét ở Bài tập :exref:`ex_language-model-smoothing-constant`, rồi tính đối log hợp lý trung bình của từng mô hình trên từng nhóm. Trên nhóm nào thì trigram là mô hình tốt hơn, và Kneser–Ney :eqref:`eq_kneser_ney` khai thác đặc điểm này như thế nào?

<!--en:d7dcec1c-->
[Thảo luận](https://d2l.discourse.group/t/117)

<!--en:7c88790f-->
[Thảo luận](https://d2l.discourse.group/t/118)

<!--en:561d9376-->
[Thảo luận](https://d2l.discourse.group/t/1049)

<!--en:08430c7a-->
[Thảo luận](https://d2l.discourse.group/t/18012)

<!--en:80d3c89f-->
Mô hình ngôn ngữ, perplexity và số bit trên mỗi byte<br>**phân tích theo quy tắc dây chuyền · MLE cho n-gram · định luật Zipf · perplexity · làm trơn Laplace so với Kneser–Ney · số bit trên mỗi byte · cửa sổ trượt**

<!--en:eddb29b8-->
::: {.slide title="Bài toán cốt lõi của mô hình hóa ngôn ngữ thống kê"}

<!--en:412fafa0-->
[Động lực và công thức quy tắc dây chuyền]{.kicker}

<!--en:06fe742c-->
- **Vượt qua sự bùng nổ $10^{30}$ chuỗi:** Trên bộ từ vựng 1024 token có tới $1024^{10} \approx 10^{30}$ chuỗi độ dài 10, nhưng quy tắc dây chuyền đưa bài toán ước lượng mật độ đồng thời về bài toán phân loại token kế tiếp ở từng bước $t$.

<!--en:3a388259-->
- **Một phân phối, hai thao tác:** Các xác suất có điều kiện $P(x_t \mid x_{<t})$ vừa dùng để **chấm điểm** các đoạn văn ứng viên (ví dụ khử nhập nhằng đồng âm trong nhận dạng tiếng nói) vừa dùng để **sinh** văn bản mới qua phép lấy mẫu tổ tiên từ trái sang phải.

<!--en:1a7782c6-->
::: {.slide title="Cắt ngắn Markov và hợp lý cực đại cho n-gram"}

<!--en:52a1f49e-->
[Mô hình ngôn ngữ dựa trên đếm]{.kicker}

<!--en:4068f894-->
Vì tiền tố đầy đủ $x_{<t}$ dài ra không giới hạn, **mô hình ngôn ngữ $n$-gram** áp dụng phép xấp xỉ Markov bậc $(n - 1)^\textrm{th}$ và ước lượng mỗi xác suất có điều kiện bằng tỷ số thực nghiệm giữa các số đếm $N(\cdot)$ trong kho ngữ liệu huấn luyện:

<!--en:f991a26f-->
- **Các bậc $n = 1, 2, 3$:** Unigram ($n = 1$, không có ngữ cảnh), bigram ($n = 2$, 1 token đứng trước) và trigram ($n = 3$, 2 token đứng trước).

<!--en:083c66bf-->
- **Bắt cụm từ cục bộ so với tính tất định cứng nhắc:** Ngay sau `"the time"` ($N = 87$), mô hình trigram từ gán $0.54$ cho `"traveller"` và $0.31$ cho `"machine"`, thế nhưng **$84\%$ số cặp từ quan sát được khi huấn luyện chỉ có duy nhất một phương án tiếp nối**.

<!--en:72b9e203-->
::: {.slide title="Xây dựng và lấy mẫu từ mô hình n-gram dựa trên đếm"}

<!--en:c8bf2621-->
[Lập trình từ đầu]{.kicker}

<!--en:f6ad2b70-->
`NGramLM` ánh xạ mỗi ngữ cảnh dài $(n - 1)$ token quan sát được sang một đối tượng `Counter` đếm các token nối tiếp nó:

<!--en:8a28df16-->
::: {.slide title="Ảo giác học thuộc lòng ở các mô hình n-gram bậc cao"}

<!--en:d03584e4-->
[Lấy mẫu định tính so với khái quát hóa thực sự]{.kicker}

<!--en:5a8f9715-->
Để kiểm tra xem những mẫu sinh trôi chảy phản ánh khả năng khái quát hóa hay chỉ là sao chép nguyên văn, `longest_copy` đo độ dài chuỗi từ liên tiếp dài nhất được chép trực tiếp từ văn bản huấn luyện:

<!--en:dfa57feb-->
**Vì sao đọc mẫu sinh dễ gây ngộ nhận:** Unigram phát ra mớ từ rời rạc; bigram nối các cặp hợp lệ cục bộ; còn trigram nghe giống H. G. Wells đến kinh ngạc – **bởi nó chép nguyên văn từ 7 đến 12 từ liên tiếp** bất cứ khi nào bộ lấy mẫu chạm phải một trong $84\%$ số cặp từ chỉ có đúng một lối đi tiếp trong tập huấn luyện.

<!--en:53e06b39-->
::: {.slide title="Bức tường tính thưa: sự bùng nổ hàm mũ của ngữ cảnh"}

<!--en:160996a8-->
[Nút thắt thống kê của bảng đếm]{.kicker}

<!--en:8ad9398e-->
Vì sao $n$-gram bậc cao suy biến thành học thuộc lòng trên tập huấn luyện và thất bại trên văn bản tách riêng? Số lượng cụm $n$-gram *khả dĩ* tăng theo hàm mũ $|\mathcal{V}|^n$, trong khi kích thước kho ngữ liệu chỉ tăng tuyến tính:

<!--en:57bbbada-->
- **Số đếm bằng không thảm khốc trên văn bản tách riêng:** Trên $10\%$ cuối của *The Time Machine*, có $8.4\%$ số unigram (ánh xạ về `<unk>`), $51.5\%$ số bigram từ và **$87.0\%$ số trigram từ** chưa từng xuất hiện trong tập huấn luyện.

<!--en:ed4c65be-->
- **Độ phức tạp lưu trữ:** Thay vì cấp phát mảng dày đặc cỡ $|\mathcal{V}|^n$ ($4316^3 \approx 8 \times 10^{10}$ ô), bảng băm lồng nhau `self.cont[ctx][token]` chỉ lưu những cụm $n$-gram thực sự xuất hiện với số đếm khác không khi huấn luyện.

<!--en:1370743d-->
- **Sụp đổ về xác suất bằng không:** Dưới ước lượng hợp lý cực đại ($\hat{P} = N(\text{trigram}) / N(\text{bigram})$), mọi cụm $n$-gram chưa gặp đều nhận xác suất $0$, khiến chỉ một bộ ba từ mới cũng làm $\prod_{t=1}^T \hat{P}(x_t \mid x_{<t}) = 0$ trên toàn bộ đoạn văn kiểm định.

<!--en:4357e78e-->
::: {.slide title="Định luật lũy thừa Zipf trong tần suất ngôn ngữ tự nhiên"}

<!--en:05986183-->
[Thống kê ngôn ngữ tự nhiên]{.kicker}

<!--en:5e5f833c-->
Các bảng đếm nhanh chóng trở nên thưa thớt vì tần suất từ trong ngôn ngữ tự nhiên bị lệch cực mạnh, tuân theo **định luật lũy thừa Zipf** qua các thứ hạng $i = 1, 2, \ldots, |\mathcal{V}|$:

<!--en:d5fef681-->
- **Sự thống trị của từ dừng:** Top 10 từ dẫn đầu (*the, I, and, of, a, to, was, in, that, my*) đều là hư từ; hạng 10 (`'my'`, $440$) đã hiếm hơn hạng 1 (`'the'`, $2{,}261$) gấp $5\times$.

<!--en:8c864e35-->
- **Độ dốc tuyến tính trên thang log–log:** Khớp trên dải hạng $10\text{--}1000$ cho số mũ Zipf $s = 1.04 \approx 1$.

<!--en:a218c335-->
::: {.slide title="Đuôi nặng gồm các cụm xuất hiện một lần từ unigram đến trigram"}

<!--en:6fff9261-->
[Quy luật tăng độ thưa theo Zipf]{.kicker}

<!--en:4fc832a4-->
Vẽ các đường cong hạng–tần suất cho unigram, bigram và trigram mức từ trên cùng hệ trục log–log cho thấy phần đuôi hàm lũy thừa ngày càng thoải và bị áp đảo bởi các cụm chỉ xuất hiện đúng một lần ($N = 1$) khi $n$ tăng:

<!--en:172bddaa-->
- **Số mũ Zipf thoải dần:** Độ dốc hàm lũy thừa giảm từ $s = 1.04$ (unigram) xuống $s = 0.69$ (bigram) và $s = 0.47$ (trigram).

<!--en:272dd8a1-->
- **Bùng nổ các cụm đơn độc:** Có tới **$52\%$ số từ phân biệt**, **$82\%$ số bigram phân biệt** và **$95\%$ số trigram phân biệt** trong *The Time Machine* chỉ xuất hiện *đúng một lần* trong toàn bộ kho ngữ liệu.

<!--en:10bd0129-->
- **Hệ quả:** Việc ước lượng độc lập từng bộ ngữ cảnh đòi hỏi kho ngữ liệu lớn hơn theo cấp số nhân cho mỗi token ngữ cảnh cộng thêm.

<!--en:97d19d6b-->
::: {.slide title="Perplexity: hệ số phân nhánh hiệu dụng trên mỗi token"}

<!--en:d2d03114-->
[Thước đo đánh giá định lượng]{.kicker}

<!--en:97c865eb-->
- **Hệ số phân nhánh hiệu dụng:** Gán xác suất $1/k$ cho mọi token mục tiêu dẫn đến $\textrm{PPL} = k$ – tương đương mức bất định khi tung một con xúc xắc đồng chất $k$ mặt ở mỗi bước.

<!--en:66f0631d-->
- **Thang hiệu chuẩn:** Trải từ $\textrm{PPL} = 1$ (bộ tiên tri tất định) đến $|\mathcal{V}|$ (đoán ngẫu nhiên đều) và tiến ra $\infty$ bất cứ khi nào có một token kiểm tra nhận xác suất $0$.

<!--en:8d42b5a7-->
::: {.slide title="Làm trơn Laplace (cộng α) và các chế độ thất bại"}

<!--en:7a28ba67-->
[Làm trơn số đếm cổ điển]{.kicker}

<!--en:379af587-->
**Làm trơn Laplace (cộng $\alpha$)** loại bỏ xác suất bằng không bằng cách cộng số đếm giả $\alpha > 0$ vào tử số của mọi cụm $n$-gram và cộng $\alpha|\mathcal{V}|$ vào mẫu số ngữ cảnh:

<!--en:b3eb89a2-->
- **Nghịch lý giữa độ trôi chảy và perplexity:** Dưới làm trơn Laplace ($\alpha = 0.01$), mô hình trigram có mẫu sinh giống văn Wells nhất lại chịu **perplexity kiểm định tệ nhất ($2{,}481.4$ so với $753.6$ của bigram)**.

<!--en:df1412c7-->
- **Vì sao làm trơn Laplace thất bại tại $n = 3$:** Vì $87\%$ số trigram kiểm định chưa từng gặp, làm trơn Laplace trả về phỏng đoán gần như đều ở đa số vị trí kiểm tra (bằng đúng $1/|\mathcal{V}|$ tại mọi nơi bản thân ngữ cảnh hai từ chưa từng xuất hiện, chiếm khoảng một nửa), phớt lờ cả tần suất từ chung lẫn ngữ cảnh bigram đã quan sát $(x_{t-1})$.

<!--en:f4873a7b-->
::: {.slide title="Kneser–Ney nội suy: chiết khấu và lùi bậc"}

<!--en:7a929a77-->
[Làm trơn số đếm tiên tiến nhất]{.kicker}

<!--en:1cbf0dc6-->
- **Chiết khấu tuyệt đối ($D \approx 0.93$):** Trừ $D = c_1 / (c_1 + 2c_2)$ khỏi mọi số đếm khác không để sửa độ chệch chọn lọc ở các cụm đơn độc, giải phóng khối lượng xác suất $D\,S(u)/N(u)$.

<!--en:9f5c2584-->
- **Nội suy đệ quy:** Phân bổ khối lượng xác suất được giải phóng cho ngữ cảnh hậu tố lùi bậc $u' = u_{2:}$ xuống tới sàn phân phối đều $1/|\mathcal{V}|$.

<!--en:89be6617-->
- **Số đếm tiếp nối ở các bậc thấp:** Các bậc thấp đếm số lượng *từ đứng trước phân biệt* đi trước $w$ (ưu tiên từ linh hoạt `"said"` hơn từ bị trói chặt vào ngữ cảnh như `"traveller"`).

<!--en:0ce350cf-->
::: {.slide title="Lập trình Kneser–Ney nội suy trong Python"}

<!--en:c8bf2621-2-->
[Lập trình từ đầu]{.kicker}

<!--en:08f97d4a-->
`kneser_ney` suy ra số đếm tiếp nối, ước lượng $D_k = c_1 / (c_1 + 2c_2)$ và tính công thức đệ quy:

<!--en:e3eb5f91-->
::: {.slide title="Kneser–Ney so với Laplace trên từ đã gặp và từ chưa gặp"}

<!--en:18c4776a-->
[So sánh thực nghiệm các phép làm trơn]{.kicker}

<!--en:de8dbc27-->
So sánh Kneser–Ney với Laplace ($\alpha = 0.01$) ngay sau ngữ cảnh `"the time"` ($N = 87$) và trên toàn bộ tập kiểm định minh chứng vì sao Kneser–Ney thống trị xử lý ngôn ngữ tự nhiên thống kê suốt hai thập niên:

<!--en:e6e980b2-->
- **Bảo toàn các cụm $n$-gram phổ biến:** Với từ đã gặp `"traveller"` ($N = 47$), trừ đi $D \approx 0.93$ vẫn giữ $P_{\textrm{KN}} = 0.53 \approx 47/87$, trong khi Laplace phung phí một phần ba khối lượng xác suất ($\hat{P}_\alpha = 0.36$) vào $4{,}316 \times 0.01 = 43.16$ số đếm ảo.

<!--en:c4fab331-->
- **Phân biệt các từ nối tiếp chưa gặp:** Laplace gán cho hai từ chưa gặp `"was"` và `"filby"` cùng một xác suất hệt nhau ($7.7 \times 10^{-5}$), trong khi Kneser–Ney chấm từ đa dụng `"was"` **cao gấp $16\times$** từ hẹp ngữ cảnh `"filby"`, kéo giảm perplexity trigram kiểm định đi $8\times$ ($2{,}481.4 \to 300.1$).

<!--en:36491e05-->
::: {.slide title="Vì sao perplexity không thể so sánh các bộ tách token khác nhau"}

<!--en:fdbd278b-->
[Đánh giá bất biến với bộ tách token]{.kicker}

<!--en:d3c5cfe4-->
- **Lệch thang đo:** Perplexity chia cho số lượng token $T$, nên mô hình ký tự ($\textrm{PPL} \approx 6.4$), mô hình BPE-1024 ($\textrm{PPL} \approx 63$) và mô hình từ ($\textrm{PPL} \approx 300$) nằm trên các thang đo không tương thích.

<!--en:6cebe169-->
- **Số bit trên mỗi byte ($\textrm{bpb}$):** Chuẩn hóa tổng độ bất ngờ cơ số 2 theo độ dài byte UTF-8 bất biến $B$ đo trực tiếp tỷ suất nén không mất dữ liệu ($\textrm{bpb}/8$).

<!--en:96e41484-->
::: {.slide title="So sánh ký tự, BPE và từ theo số bit/byte"}

<!--en:48f83f93-->
[Đánh giá chuẩn xuyên độ mịn]{.kicker}

<!--en:9c05b93b-->
Đánh giá các mô hình trigram theo ba cách tách token ký tự, BPE-1024 và từ trên cùng văn bản tách riêng (cộng thêm $\log_2 27$ bit/chữ cái để đánh vần từng token `<unk>` ở mô hình từ) đặt cả ba lên chung một thước đo:

<!--en:284cbfea-->
- **Từ khoảng cách PPL $400\times$ về chênh lệch $0.2$ bpb:** Dù perplexity Laplace trải rộng từ $6.4$ đến $2{,}481.4$, số bit trên mỗi byte theo Laplace chỉ nằm gói gọn trong $2.58\text{--}2.81$ bpb.

<!--en:7515a26d-->
- **Vì sao BPE-1024 chiến thắng ($1.90$ bpb với KN):** Hai token BPE bao phủ $\sim 6$ ký tự (so với 2 ký tự ở trigram ký tự) đồng thời **không chịu phạt đánh vần `<unk>`** (khoản phạt làm trigram từ mất thêm $\approx 0.6$ bpb).

<!--en:3b75e339-->
::: {.slide title="Cửa sổ trượt đầu vào–mục tiêu cho huấn luyện mạng nơ-ron"}

<!--en:67c7b5cb-->
[Phân hoạch dữ liệu chuỗi]{.kicker}

<!--en:53e7a41d-->
Để huấn luyện các mô hình ngôn ngữ nơ-ron từ §{sec_rnn} đến §{sec_decoding} bằng SGD theo minibatch, ta cắt kho ngữ liệu đã mã hóa BPE $x_1, x_2, \ldots$ thành những cửa sổ chồng lấn có độ dài $T = \texttt{num\_steps}$:

<!--en:db8bb7a7-->
- **Đầu vào gióng hàng với mục tiêu dịch sang phải 1 bước:** Một cửa sổ bắt đầu tại chỉ số $i$ tạo nên hàng đầu vào $\mathbf{X}_{i,:} = (x_i, \ldots, x_{i+T-1})$ và hàng mục tiêu $\mathbf{Y}_{i,:} = (x_{i+1}, \ldots, x_{i+T})$.

<!--en:67ddad03-->
- **Giám sát dày đặc ($T$ mục tiêu mỗi hàng):** Mọi bước $t \in \{1, \ldots, T\}$ bên trong cửa sổ đều dự đoán token kế tiếp $x_{i+t}$ từ tiền tố $(x_i, \ldots, x_{i+t-1})$.

<!--en:451aa98f-->
- **Lấy mẫu minibatch ngẫu nhiên:** Xáo trộn các chỉ số đầu cửa sổ vào những minibatch kích thước `(batch_size, num_steps)` giúp khử tương quan giữa các gradient qua từng bước cập nhật SGD.

<!--en:e3911ef1-->
::: {.slide title="Ngăn rò rỉ huấn luyện–kiểm định giữa các cửa sổ"}

<!--en:dee0267b-->
[Lập trình luồng dữ liệu và chốt chặn rò rỉ]{.kicker}

<!--en:3e70d648-->
::: {.slide title="Ngăn rò rỉ huấn luyện–kiểm định giữa các cửa sổ (tiếp)"}

<!--en:dee0267b-2-->
[Lập trình luồng dữ liệu và chốt chặn rò rỉ]{.kicker}

<!--en:2e8c089b-->
- **Vì sao phải bỏ `num_steps` cửa sổ ranh giới:** Hai cửa sổ liền kề độ dài $T$ chồng lấn nhau tới $T - 1$ token; bỏ qua `windows[num_train : num_train + num_steps]` bảo đảm không có token kiểm định nào từng xuất hiện làm nhãn mục tiêu lúc huấn luyện.

<!--en:4f346b10-->
::: {.slide title="Kiểm tra các minibatch từ bộ nạp TimeMachine"}

<!--en:80c2718c-->
[Kiểm chứng kích thước tensor và sự gióng hàng]{.kicker}

<!--en:e5e99b0c-->
Mỗi minibatch từ `data.train_dataloader()` trả về hai tensor định danh nguyên `(X, Y)` có kích thước `(batch_size, num_steps)`, trong đó mỗi phần tử của `Y` là `X` dịch sang trái một cột:

<!--en:154381af-->
::: {.slide title="Kiểm tra khái niệm: làm trơn, perplexity và rò rỉ dữ liệu"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:b5401de3-->
Hãy giải ba câu hỏi định lượng sau về làm trơn, số bit trên mỗi byte và phân hoạch cửa sổ:

<!--en:507a57ec-->
1. **Sự pha loãng của số đếm giả Laplace:** Trong *The Time Machine*, `"the time"` xuất hiện $N(u) = 87$ lần và được theo sau bởi `"traveller"` $N(u, w) = 47$ lần ($|\mathcal{V}| = 4{,}316$). Hãy tính xác suất làm trơn Laplace $\hat{P}_\alpha(\textrm{traveller} \mid \textrm{the time})$ tại $\alpha = 0.01$ và tại $\alpha = 1.0$. Vì sao trường hợp $\alpha = 1.0$ bị sụp đổ?

<!--en:1cbdf2ab-->
2. **Chuyển đổi từ perplexity sang số bit trên mỗi byte:** Một mô hình ngôn ngữ BPE nơ-ron đạt perplexity kiểm định $\textrm{PPL} = 64.0$ trên văn bản mà mỗi token BPE dài trung bình $2.80$ byte UTF-8. Số bit trên mỗi byte ($\textrm{bpb}$) của mô hình bằng bao nhiêu, và bộ mã hóa số học có thể nén văn bản về bao nhiêu phần trăm so với dung lượng byte UTF-8 ban đầu?

<!--en:b4347abb-->
3. **Số đếm tiếp nối trong Kneser–Ney:** Từ `"Francisco"` có tần suất thô rất cao trong kho ngữ liệu tin tức nhưng hầu như chỉ xuất hiện ngay sau `"San"`. Hãy so sánh xác suất MLE unigram với xác suất tiếp nối unigram Kneser–Ney của từ này đứng sau một ngữ cảnh bigram chưa từng gặp như `"ate ___"`.

<!--en:b845d8e2-->
::: {.slide title="Kiểm tra khái niệm: làm trơn, perplexity và rò rỉ dữ liệu (đáp án)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:34b62cec-->
1. **$\alpha = 0.01$:** $(47 + 0.01) / (87 + 43.16) = 47.01 / 130.16 \approx 0.361$. **$\alpha = 1.0$:** $(47 + 1) / (87 + 4316) = 48 / 4403 \approx 0.0109$ – $4{,}316$ số đếm giả phân phối đều nhấn chìm $87$ quan sát thực tế gấp $50\times$.

<!--en:35caf3b6-->
2. **$\textrm{bpb} = \log_2(64.0) / 2.80 = 6.00 / 2.80 \approx 2.14\text{ bits/byte}$**, tương ứng với tỷ lệ nén không mất dữ liệu bằng $2.14 / 8 \approx 26.8\%$ dung lượng byte gốc.

<!--en:6b05e7e2-->
3. **MLE unigram so với số đếm tiếp nối:** MLE unigram thô chấm điểm `"Francisco"` rất cao dựa trên tổng số lần xuất hiện, trong khi số đếm tiếp nối Kneser–Ney đếm số *từ đứng trước phân biệt* đi trước `"Francisco"` ($\approx 1$, chỉ có `"San"`), nên gán cho nó xác suất gần bằng không sau `"ate"`.

<!--en:9f7c66ab-->
::: {.slide title="Tóm tắt: mô hình hóa ngôn ngữ và các thước đo đánh giá"}

<!--en:408fcbdb-->
[Các ý chính của mục]{.kicker}

<!--en:846a9ff4-->
| Mô hình / thước đo | Định nghĩa toán học | Thế mạnh cốt lõi | Hạn chế căn bản |

<!--en:37da18ea-->
| **MLE cho $n$-gram** | $\hat{P}(x_t \mid u) = \frac{N(u, x_t)}{N(u)}$ với $\|u\| = n - 1$ | Đếm một lượt cực nhanh; bắt tốt các cụm từ cục bộ phổ biến | $87\%$ số trigram từ kiểm định có $N = 0 \implies \textrm{PPL} = \infty$ |

<!--en:fddeee29-->
| **Làm trơn Laplace (cộng $\alpha$)** | $\hat{P}_\alpha(x_t \mid u) = \frac{N(u, x_t) + \alpha}{N(u) + \alpha \lvert\mathcal{V}\rvert}$ | Bảo đảm $\hat{P}_\alpha > 0$ ở mọi nơi | Pha loãng số đếm đã gặp; lùi về phân phối đều phẳng $1/\lvert\mathcal{V}\rvert$ ở ngữ cảnh mới |

<!--en:e19b430c-->
| **Kneser–Ney nội suy** | $\frac{\max(N(u,w)-D, 0)}{N(u)} + \frac{D\,S(u)}{N(u)} P_{\textrm{KN}}(w \mid u')$ | Chiết khấu các cụm đơn độc ($D \approx 0.9$); lùi về số đếm tiếp nối | Coi các token là những ký hiệu rời rạc trực giao (`"cat"` $\perp$ `"feline"`) |

<!--en:fa707bc4-->
| **Perplexity ($\textrm{PPL}$)** | $\exp\bigl(-\frac{1}{T}\sum_{t=1}^T \log P(x_t \mid x_{<t})\bigr)$ | Hệ số phân nhánh hiệu dụng mỗi token đã chuẩn hóa độ dài | Thang đo phụ thuộc vào cỡ từ vựng $\lvert\mathcal{V}\rvert$ và độ mịn của bộ tách token |

<!--en:2924c471-->
| **Số bit trên mỗi byte ($\textrm{bpb}$)** | $\frac{1}{B}\sum_{t=1}^T -\log_2 P(x_t \mid x_{<t}) = \frac{T}{B}\log_2 \textrm{PPL}$ | Tỷ suất nén không mất dữ liệu bất biến với bộ tách token ($\textrm{bpb}/8$) | Cần cộng rõ chi phí đánh vần ký tự cho từ ngoài từ vựng nếu có `<unk>` |
