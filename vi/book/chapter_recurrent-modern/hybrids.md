<!--en:1581b396-->
# Kiến trúc lai

<!--en:533910c4-->
Mọi mô hình trong chương này đều cải thiện *cách* cập nhật một trạng thái kích thước cố định, từ các cổng, động lực học có chọn lọc cho tới quy tắc delta sửa lỗi, nhưng không mô hình nào lưu trữ được lượng thông tin vượt quá kích thước trạng thái cho phép. Khi người dùng dán một bảng gồm 64 mã sản phẩm kèm giá bán vào prompt rồi hỏi về 20 mặt hàng trong số đó, Transformer nhìn ngược lại toàn bộ bộ nhớ đệm KV và truy xuất chính xác các token, trong khi một mô hình thuần hồi tiếp chỉ có những gì nó đã nén vào trạng thái cố định trước khi biết mặt hàng nào sẽ được hỏi. Truy xuất trong ngữ cảnh (ở kỹ thuật đặt prompt vài mẫu, sinh văn bản tăng cường truy xuất và chỉnh sửa mã nguồn) chính là nơi các mô hình chuỗi trạng thái cố định đụng phải trần giới hạn cứng.

<!--en:0346fd25-->
Giải pháp được các mô hình ngôn ngữ hồi tiếp triển khai trong thực tế lựa chọn rất thực dụng: xen kẽ một tỷ lệ nhỏ các tầng chú ý đầy đủ vào giữa các khối hồi tiếp. Dưới đây chúng ta thiết lập hai giới hạn cơ bản đối với khả năng truy hồi từ trạng thái cố định (cận đếm bit theo lý thuyết thông tin và cận dưới hình học Welch về độ chồng lấp khóa), so sánh `GatedDeltaNet` thuần túy, chú ý thuần túy và mô hình lai `GA` trên bài toán truy hồi liên kết đa truy vấn cùng WikiText-103 mức byte, khảo sát cắt bỏ tầng tích chập theo chiều sâu ngắn có vai trò ghép cặp token khóa và giá trị liền kề, định lượng mức tiết kiệm bộ nhớ đệm KV lúc suy luận ở độ dài ngữ cảnh 256K, đồng thời tổng kết toàn bộ các cơ chế bộ nhớ chuỗi trong chương này.

<!--en:ddc7e40e-->
## Giới hạn của trạng thái kích thước cố định

<!--en:91d6275e-->
### Đếm số bit

<!--en:d2b37c26-->
Theo nguyên lý chuồng bồ câu, một trạng thái gồm $M$ con số mà mỗi số lưu bằng $b$ bit chỉ có tối đa $2^{Mb}$ cấu hình phân biệt. Để phân biệt và tái tạo toàn bộ $V^k$ chuỗi khả dĩ gồm $k$ token rút từ từ vựng kích thước $V$, trạng thái phải thỏa mãn :cite:`Jelassi.Brandfonbrener.Kakade.ea.2024`:

<!--en:b2c5104b-->
Do đó, số lượng token tối đa mà một trạng thái cố định có thể truy hồi tăng tuyến tính theo kích thước trạng thái $M$ và hoàn toàn độc lập với độ dài ngữ cảnh $T$, trong khi bộ nhớ đệm KV của Transformer tăng tuyến tính theo $T$ và không bao giờ bão hòa.

<!--en:515f812f-->
Trong thực tế, các bộ nhớ ma trận tuyến tính chạm phải giới hạn hình học rất lâu trước khi dùng hết tổng số bit thô. Trong chuẩn đánh giá truy hồi liên kết bên dưới, mỗi chuỗi lưu tối đa 64 cặp với khóa rút từ 128 ký hiệu và giá trị từ 4 ký hiệu (tối đa $128 \times 2 = 256$ bit thông tin bảng, hay $64 \times 2 = 128$ bit cho 64 giá trị), trong khi hai tầng `GatedDeltaNet` với 8 đầu trạng thái float32 cỡ $4 \times 4$ nắm giữ tới $256 \times 32 = 8{,}192$ bit, gấp hơn $30\times$ số bit cần thiết. Vì sao bộ nhớ ma trận lại đánh mất các cặp dù còn cách rất xa tổng số bit thô của nó?

<!--en:30455f5b-->
### Khóa chồng lấp

<!--en:f3d79c22-->
Cho dù một đầu ma trận $\mathbf{S} \in \mathbb{R}^{d_v \times d_k}$ được cập nhật theo lối cộng (:numref:`sec_matrix-state`) hay qua quy tắc delta hướng tới nghiệm bình phương tối thiểu (:numref:`sec_deltanet`), phép đọc tuyến tính chính xác $\mathbf{S}\mathbf{k}_j = \mathbf{v}_j$ cho các giá trị tùy ý đều đòi hỏi các khóa đã lưu phải độc lập tuyến tính, mà không gian $\mathbb{R}^{d_k}$ chỉ chứa được tối đa $d_k$ vector độc lập tuyến tính. Một khi số lượng khóa lưu trữ $m$ vượt quá chiều của đầu $d_k$, các khóa *bắt buộc* phải chồng lấp nhau bất kể quá trình huấn luyện chọn chúng như thế nào.

<!--en:7ccf6cc0-->
**Mệnh đề (cận Welch).** Giả sử $\mathbf{k}_1, \ldots, \mathbf{k}_m$ là các vector đơn vị trong $\mathbb{R}^{d_k}$ với $m > d_k$. Khi đó trung bình bình phương tích vô hướng trên mọi cặp phân biệt $i \neq j$ ít nhất bằng :cite:`Welch.1974`:

<!--en:3abeca33-->
**Chứng minh.** Đặt $\mathbf{G} = \sum_{i=1}^m \mathbf{k}_i \mathbf{k}_i^\top \in \mathbb{R}^{d_k \times d_k}$. Vết của ma trận này bằng $\sum_{i=1}^m \|\mathbf{k}_i\|^2 = m$, nên tổng của $d_k$ trị riêng của nó bằng $m$. Theo bất đẳng thức Cauchy–Schwarz, tổng bình phương các trị riêng, vốn bằng $\|\mathbf{G}\|_F^2 = \sum_{i,j} (\mathbf{k}_i^\top \mathbf{k}_j)^2$, ít nhất bằng $m^2 / d_k$. Trừ đi $m$ số hạng trên đường chéo $(\mathbf{k}_i^\top \mathbf{k}_i)^2 = 1$ sẽ còn lại ít nhất $m^2 / d_k - m = m(m - d_k)/d_k$ phân bổ trên $m(m - 1)$ cặp ngoài đường chéo. $\blacksquare$

<!--en:832c8baa-->
Trong một đầu có số chiều $d_k = 4$, $m = 64$ khóa đơn vị buộc phải có độ chồng lấp bình phương trung bình ít nhất bằng $60 / (4 \times 63) \approx 0.24$, hầu như không thể phân biệt với các vector đơn vị ngẫu nhiên ($1/d_k = 0.25$). Mở rộng đầu lên $d_k = 16$ giúp hạ sàn Welch xuống còn $48 / (16 \times 63) \approx 0.05$.

<!--en:77e4b707-->
Kết quả này dự đoán hai dấu hiệu thực nghiệm rõ rệt trên bài toán truy hồi liên kết đa truy vấn:

<!--en:26dc9108-->
1. Một chồng `GatedDeltaNet` thuần túy sẽ suy giảm hiệu năng khi số cặp lưu trữ $n$ vượt quá dung lượng trạng thái của nó, trong khi việc tăng gấp bốn lần số phần tử trạng thái mỗi tầng (từ $8 \times 4^2 = 128$ lên $2 \times 16^2 = 512$ ở cùng độ rộng cố định $d = 32$) sẽ đẩy ngưỡng suy giảm sang mức tải số cặp cao hơn khoảng $4\times$.

<!--en:58a79148-->
2. Thay chỉ một trong hai khối hồi tiếp bằng chú ý nhân quả đầy đủ (`GA`) sẽ xóa bỏ hoàn toàn sự sụt giảm dung lượng này, vì tầng chú ý giữ lại mọi token trong bộ nhớ đệm của nó.

<!--en:cd1044c9-->
## Truy hồi với một tầng chú ý

<!--en:df9a25d5-->
### Bốn mô hình

<!--en:4d445b3a-->
Chúng ta kiểm tra bốn mô hình `d2l.SeqLM` hai khối ($d = 32$) trên bài toán truy hồi liên kết đa truy vấn (`num_keys=128`, `num_values=4`, các mức tải $n \in \{4, 8, 16, 32, 64\}$):

<!--en:f339b3bb-->
- **`Gated DeltaNet` (`GG`):** 8 đầu kích thước 4 ($128$ phần tử trạng thái/tầng);

<!--en:16ef808a-->
- **`Gated DeltaNet, 4x state` (`GG, num_heads=2`):** 2 đầu kích thước 16 ($512$ phần tử trạng thái/tầng, cùng số lượng tham số);

<!--en:febf868e-->
- **`attention` (`AA`):** chú ý nhân quả 2 đầu (`d2l.AttentionMixer`) có cùng tầng tích chập nhân quả theo chiều sâu độ rộng 4 trên $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ và không dùng mã hóa vị trí (`rope=False`);

<!--en:5c822ac4-->
- **`hybrid` (`GA`):** `GatedDeltaNet` ở khối 1 theo sau là `AttentionMixer` ở khối 2.

<!--en:214b301b-->
### Quét qua các mức tải truy hồi

<!--en:dfe57736-->
Ta huấn luyện hai hạt giống ngẫu nhiên cho mỗi kiến trúc trong 2000 bước cập nhật bằng `d2l.train_recall` và đánh giá độ chính xác qua các mức tải số cặp.

<!--en:04afeb82-->
Bây giờ ta lấy trung bình các đường cong truy hồi qua hai lần chạy của mỗi nhánh và vẽ độ chính xác theo hàm của số cặp được lưu trữ $n \in \{4, 8, 16, 32, 64\}$:

<!--en:a5d956ab-->
Cả hai dự đoán đều nghiệm đúng:

<!--en:aa25a4c0-->
1. **Quy luật co giãn dung lượng trạng thái trong `GatedDeltaNet`:** Với 128 phần tử trạng thái/tầng (`GG`), tỷ lệ truy hồi giảm từ khoảng $1.00$ ở 4 cặp xuống khoảng giữa $0.6$ và $0.7$ ở 32 cặp và còn khoảng $0.5$ ở 64 cặp. Tăng gấp bốn trạng thái lên 512 phần tử/tầng (`Gated DeltaNet, 4x state`) giữ tỷ lệ truy hồi sát mức $1.00$ suốt tới 32 cặp. Ở mức 64 cặp, mô hình vẫn truy hồi được phần lớn các cặp, đạt từ khoảng $0.8$ đến $1.0$ tùy lần chạy.

<!--en:30b597ae-->
2. **Một tầng chú ý khôi phục khả năng truy hồi chính xác:** Cả `attention` (`AA`) lẫn mô hình lai `hybrid` (`GA`) đều đạt tỷ lệ truy hồi $1.00$ trên mọi mức tải lên tới 64 cặp trong mọi lần chạy, phản ánh đúng các kết quả quy mô lớn của :citet:`Waleffe.Byeon.Riach.ea.2024`.

<!--en:564d270c-->
### Phép tích chập ngắn

<!--en:b22823a2-->
Vì sao chúng ta đặt một tầng tích chập nhân quả theo chiều sâu độ rộng 4 ngay phía trước các bộ trộn hồi tiếp và chú ý? Trong bài toán truy hồi liên kết, mỗi giá trị đến tại token $t$ ngay *sau* khóa của nó tại token $t - 1$. Nếu không có bước trộn token cục bộ (`conv_width=1`), một tầng trạng thái ma trận đơn lẻ tại bước $t$ chỉ nhìn thấy token giá trị nên không thể gắn kết nó với token khóa đứng liền trước. Hãy khảo sát việc cắt bỏ phép tích chập này bằng cách đặt `conv_width=1` trong `GG`:

<!--en:667dd67d-->
Việc bỏ tầng tích chập nhân quả độ rộng 4 làm suy giảm tỷ lệ truy hồi ở tất cả mọi mức tải (giảm khoảng từ $10$ đến $35$ điểm phần trăm, kéo ngay cả mức truy hồi 4 cặp xuống chỉ còn khoảng giữa $0.8$ và $0.9$).

<!--en:a2021b28-->
## Mô hình hóa ngôn ngữ ở cùng kích thước

<!--en:13387905-->
Mô hình `GatedDeltaNet` thuần túy (`GGGG`), mô hình lai tỷ lệ 3:1 (`GGGA`) và mô hình `attention` nhân quả thuần túy (`AAAA`) so sánh với nhau ra sao trên chuẩn đánh giá WikiText-103 mức byte (`d2l.SeqLM`, 4 khối ở độ rộng $d = 256$)? Chúng ta đặt câu hỏi này hai lần: lần đầu trên các cửa sổ 128 byte được dùng xuyên suốt chương, và lần thứ hai trên các cửa sổ 1024 byte nhằm kiểm tra xem ngữ cảnh dài hơn có phân tách trạng thái cố định khỏi bộ nhớ đệm tăng dần hay không. Cả hai lần ta đều huấn luyện trong 8000 bước thay vì 1000 bước như các mục trước, bởi mô hình chỉ học được cách khai thác ngữ cảnh ở xa vào giai đoạn muộn của quá trình huấn luyện. Do đó, các giá trị mất mát dưới đây thấp hơn so với các bảng văn bản trước đó và không thể đem so sánh trực tiếp với chúng.

<!--en:ce088511-->
### Cửa sổ ngắn

<!--en:48587b4d-->
Trước hết chúng ta nạp tập dữ liệu `WikiText103` với cửa sổ 128 byte:

<!--en:e4be558e-->
Phép so sánh cần thêm một nhánh nữa để đảm bảo công bằng. Mamba, chú ý tuyến tính có cổng và Gated DeltaNet đều trộn các token lân cận bằng tích chập nhân quả độ rộng 4 trước bước truy hồi, trong khi bộ trộn chú ý trong các chuẩn đánh giá văn bản của chúng ta từ trước tới giờ chưa có tầng này. Vì vậy, bất kỳ ưu thế nào của `GatedDeltaNet` trước `attention` đều có thể xuất phát từ tầng tích chập chứ không phải từ bản thân bộ nhớ. Ta trang bị cùng tầng tích chập đó cho cơ chế chú ý ở nhánh thứ tư, giống như đã làm trong thí nghiệm truy hồi.

<!--en:52d2eb8f-->
Để thực hiện điều này, hàm `text_model(layout, d)` khởi tạo mô hình `d2l.SeqLM` 4 khối có các bộ trộn tuân theo chuỗi bốn ký tự `layout` gồm `'G'` (`GatedDeltaNet`, 4 đầu), `'A'` (`AttentionMixer`, 8 đầu), `'C'` (cùng cơ chế chú ý đó đặt sau tầng tích chập nhân quả độ rộng 4) và `'R'` (`GRU`, dùng cho thí nghiệm cửa sổ dài bên dưới):

<!--en:d3490b2b-->
Ta huấn luyện hai lần chạy cho mỗi cấu hình `'GGGG'`, `'GGGA'`, `'AAAA'` và `'CCCC'` ở độ rộng $d = 256$ trong 8000 bước qua `d2l.text_table`:

<!--en:83039a31-->
Trên các cửa sổ 128 byte, ba trong bốn nhánh về đích sát nhau: `Gated DeltaNet` đạt khoảng $1.16$ nat mỗi byte, còn mô hình lai `GGGA` và chú ý kèm tích chập cùng đạt khoảng $1.15$. Chỉ có `attention` không kèm tích chập bị tách riêng ra phía sau khoảng $0.03$, ở mức $1.18$. Ở độ dài này, hàm mất mát bị chi phối bởi cú pháp cục bộ: nó hầu như không thay đổi sau 16 byte đầu tiên của cửa sổ (:numref:`subsec_deep-rnn`), nên bảng kết quả chủ yếu đo mức độ hiệu quả khi một bộ trộn kết hợp các byte lân cận.

<!--en:43b6a5d3-->
Như vậy, tầng tích chập giải thích toàn bộ mức thua kém của chú ý thuần túy. Khi có thêm tầng này, cơ chế chú ý ngang ngửa với mô hình lai. Cả hai chỉ dẫn trước `Gated DeltaNet` tối đa $0.01$, xấp xỉ độ chênh lệch giữa hai lần chạy của cùng một nhánh, nên ta không rút ra thứ hạng hơn kém nào từ đó. Trên các cửa sổ ngắn, cả bộ nhớ ma trận lẫn bộ nhớ đệm đều không có lợi thế nào nằm ngoài khả năng giải thích của bước trộn cục bộ, và tầng chú ý đơn lẻ của mô hình lai chưa đóng góp thêm lợi ích đo đếm được nào. Tầng đó chỉ phát huy vai trò ở nơi cần tra cứu chính xác tầm xa (Bài tập :exref:`ex_hybrids-recall-in-text`). Vậy liệu nó có tạo ra khác biệt trên văn bản thực một khi cửa sổ đủ dài hay không?

<!--en:d343be28-->
### Cửa sổ dài

<!--en:ebd23841-->
Các cửa sổ 128 byte không thể bộc lộ những gì trạng thái cố định đánh mất so với bộ nhớ đệm tăng dần, cũng như những gì trạng thái vector đánh mất so với bộ nhớ ma trận. Do đó, chúng ta huấn luyện bốn bộ trộn trên các cửa sổ dài 1024 byte: một chồng `GRU` (`'RRRR'`), `Gated DeltaNet`, mô hình lai `GGGA` và chú ý kèm tích chập. Kích thước batch giảm từ 64 xuống 8 để mỗi bước vẫn xử lý cùng một số lượng byte và 8000 bước vẫn đi qua cùng một khối lượng văn bản.

<!--en:70047655-->
Giá trị trung bình trên toàn cửa sổ che khuất vị trí cụ thể trong cửa sổ mà mỗi mô hình thu được lợi thế. Một mô hình khai thác toàn bộ ngữ cảnh sẽ tiếp tục cải thiện khi chỉ số vị trí tăng lên, trong khi một mô hình chỉ tóm tắt các byte gần đây sẽ sớm chững lại. Để phân biệt hai hành vi này, ta lấy trung bình mất mát kiểm định của hai lần chạy trên các dải vị trí $[a, 2a)$ có độ dài nhân đôi dần, từ các byte 16–31 cho tới các byte 512–1023:

<!--en:1ca8c683-->
Cửa sổ dài hơn giúp ích cho mọi mô hình được huấn luyện ở cả hai độ dài. `Gated DeltaNet` kết thúc ở mức giữa $1.11$ và $1.12$, còn mô hình lai đạt giữa $1.07$ và $1.08$, so với $1.16$ và $1.15$ trên cửa sổ 128 byte. Chú ý kèm tích chập về đích ở khoảng $1.07$ trong đa số lần chạy. Tuy nhiên, cứ khoảng năm lần chạy lại có một lần dừng gần mức $1.12$ vì một nguyên nhân mà chúng ta sẽ chỉ rõ ngay dưới đây. `GRU` đạt $1.09$. Đây là nhánh chậm nhất với cách biệt rất lớn, tốn thời gian mỗi bước gấp khoảng hai lần hoặc hơn so với nhánh chậm kế tiếp, bởi chỉ riêng nó phải xử lý cửa sổ tuần tự từng bước một.

<!--en:481c9327-->
Ba nhánh từng ngang ngửa trên cửa sổ ngắn giờ đây không còn ngang nhau nữa, và các cột của bảng chỉ rõ điểm chúng bắt đầu tách nhau. Từ 128 byte đầu tiên của cửa sổ tới 512 byte cuối cùng, mất mát của `GRU` giảm khoảng $0.07$ và của `Gated DeltaNet` giảm khoảng $0.08$. Mô hình lai giảm được khoảng $0.13$, còn chú ý trong phần lớn các lần chạy giảm khoảng $0.16$. Đồ thị định vị mức cải thiện này rõ nét hơn nữa. Cho tới byte 127, các mô hình trạng thái cố định vẫn giữ vững phong độ: `GRU` đạt mất mát thấp nhất ở mọi dải, chú ý cao nhất ở các dải đầu và mô hình lai chưa phân biệt được với `Gated DeltaNet` thuần túy. Vượt qua byte 128, `GRU` và `Gated DeltaNet` hầu như không giảm thêm được bao nhiêu, chỉ khoảng $0.03$ tính tới dải cuối cùng. Ngược lại, đường cong của mô hình lai tiếp tục đi xuống. Nó bỏ lại `Gated DeltaNet` phía sau ngay từ byte 128, và từ byte 256 trở đi nó xuống thấp hơn cả `GRU`. Tại dải byte 512–1023, mô hình lai dẫn trước `Gated DeltaNet` khoảng $0.05$ và dẫn trước `GRU` khoảng $0.02$. Toàn bộ ưu thế này đến từ tầng chú ý duy nhất đặt ở khối thứ tư của nó.

<!--en:7de36247-->
Cơ chế chú ý giảm sâu nhất, dù không phải ở mọi lần chạy. Trong đa số lần chạy, nó kết thúc ở mức từ $1.03$ đến $1.04$ trên các byte 512–1023, dẫn trước mô hình lai khoảng $0.02$ và đứng đầu trong bốn mô hình. Khoảng một trên năm lần chạy bị hụt hơi. Lần chạy như vậy kết thúc quanh mức $1.12$ tính chung và khoảng $1.10$ ở dải cuối, không tốt hơn `Gated DeltaNet`. Đồ thị vẽ trung bình cộng của hai lần chạy trong bảng, nên khi một trong hai rơi vào trường hợp hụt hơi đó, đường cong trung bình của chú ý nằm cao hơn chứ không thấp hơn đường cong của mô hình lai.

<!--en:4d86a6c5-->
Hai kiểu lần chạy này khác nhau ở đúng một sự kiện duy nhất. Trong khoảng một nghìn bước đầu tiên, mọi lần chạy đều bám theo cùng một quỹ đạo mất mát huấn luyện. Sau đó, ở phần lớn các lần chạy, hàm mất mát đột ngột sụt mạnh khoảng $0.05$ tại một bước nào đó giữa bước 1000 và bước 5000. Một lần chạy hụt hơi chỉ giảm đều đặn và không bao giờ xuất hiện cú sụt này. Khoảnh khắc sụt giảm đó chính là lúc cơ chế chú ý học được cách sao chép. Văn bản tự nhiên thường lặp lại chính nó: một cái tên, một ngày tháng hay một cụm từ rất hay xuất hiện trở lại trong phạm vi một kilobyte. Mô hình nào tìm lại được lần xuất hiện trước đó của chuỗi byte vừa đọc rồi dự đoán byte từng theo sau chúng ở lần trước sẽ thu được lợi ích tại mọi điểm lặp lại như vậy. :citet:`Olsson.Elhage.Nanda.ea.2022` gọi mạch tính toán này là *đầu quy nạp* (induction head), khái niệm mà ta đã gặp trong :numref:`sec_what-attention-computes`. Chúng ta có thể kiểm tra trực tiếp mạch này. Trên các cửa sổ chứa cùng một đoạn văn dài 512 byte lặp lại hai lần, một lần chạy đã trải qua cú sụt dự đoán bản sao thứ hai với mất mát chỉ bằng từ $0.6$ đến $0.8$ lần so với bản sao đầu tiên. Ngược lại, một lần chạy hụt hơi dự đoán cả hai bản sao với mức mất mát gần như bằng nhau suốt cả 8000 bước. Trên 128 byte đầu tiên của cửa sổ, nơi hầu như chưa có gì để sao chép, hai kiểu lần chạy hoàn toàn không thể phân biệt được với nhau.

<!--en:4ae70aed-->
Một lần chạy hụt hơi không hề bị mất ổn định. Hàm mất mát của nó không phân kỳ, và độ lớn gradient vẫn ngang bằng các lần chạy khác. Đơn giản là nó hình thành mạch muộn. Bước mà tại đó mạch sao chép hình thành dao động tùy theo hạt giống ngẫu nhiên, trong khi lịch tốc độ học dạng cosin chỉ còn để lại tốc độ học rất nhỏ sau khoảng bước 6000, nên lần chạy nào chưa kịp hình thành mạch trước thời điểm đó sẽ không bao giờ hình thành được nữa. Tầng tích chập ngắn cũng giúp ích đáng kể tại đây giống như trong tác vụ truy hồi: nếu bỏ nó đi, đa số các lần chạy vẫn chưa có cú sụt nào tính tới bước 5000. Ta cũng đã thử các tốc độ học khác, tắt suy giảm trọng số và thay đổi số lượng đầu chú ý. Trường hợp bỏ lỡ mạch trở nên hiếm hơn ở một cấu hình nhưng không biến mất hoàn toàn ở bất kỳ cấu hình nào. Những cú sụt đột ngột kiểu này rất điển hình khi mạng phải lắp ghép một mạch chức năng từ nhiều thành phần mà nếu đứng riêng lẻ thì hầu như chưa mang lại ích lợi gì, đồng thời đó cũng là lý do xác đáng để huấn luyện nhiều hơn một hạt giống ngẫu nhiên trước khi xếp hạng hai kiến trúc.

<!--en:eafdd120-->
Tóm lại, khi có ngữ cảnh đủ dài và thời gian huấn luyện đủ lâu, dữ liệu văn bản thể hiện một dạng nhẹ hơn của đúng quy luật từng thấy trên tác vụ truy hồi. Bộ nhớ đệm tăng dần thu lợi nhiều nhất từ các byte ở xa, chỉ một tầng chú ý xen giữa ba tầng hồi tiếp đã khôi phục được phần lớn khoản lợi đó, còn trạng thái cố định đứng một mình thu lợi ít nhất. Trên các cửa sổ 128 byte vốn chẳng có byte nào ở xa để khai thác, bảng kết quả cửa sổ ngắn tự nhiên không thể phản ánh hiện tượng này.

<!--en:2f913eb3-->
## Bộ nhớ suy luận

<!--en:e1f1db72-->
Trong quá trình sinh tự hồi quy, bộ nhớ trên mỗi chuỗi quyết định cả kích thước batch phục vụ tối đa lẫn tốc độ giải mã vốn bị giới hạn bởi băng thông bộ nhớ:

<!--en:15134214-->
- **Tầng chú ý truy vấn theo nhóm** ($n_\textrm{kv} = 8$ đầu khóa–giá trị có chiều $d_\textrm{head} = 128$ ở định dạng số thực 16-bit): lưu trữ $2 \times n_\textrm{kv} \times d_\textrm{head} \times 2 = 4\textrm{ KB}$ *trên mỗi token*, chạm mức $512\textrm{ MB}$ mỗi tầng tại $T = 128\textrm{K}$ token.

<!--en:430070c6-->
- **Tầng hồi tiếp / trạng thái ma trận** (ví dụ Mamba-2 ở độ rộng $4{,}096$ với $8{,}192$ kênh và chiều trạng thái $128$ ở số thực 16-bit): lưu trữ cố định $8{,}192 \times 128 \times 2 = 2\textrm{ MB}$ *bất kể độ dài ngữ cảnh* (bị bộ nhớ đệm KV của tầng chú ý vượt qua chỉ sau $512$ token).

<!--en:b79cac3d-->
Trong kiến trúc lai, chỉ các tầng chú ý mới tích lũy bộ nhớ đệm KV tăng dần (:numref:`fig_hy-cache`). Một mô hình 32 tầng có 4 tầng chú ý (tỷ lệ 1 trên 8, như trong Jamba :cite:`Lieber.Lenz.Bata.ea.2024`) cắt giảm bộ nhớ đệm ở 256K token từ $32\textrm{ GB}$ xuống còn $4\textrm{ GB}$, trong khi các mô hình lai Gated DeltaNet tỷ lệ 3:1 như Qwen3-Next :cite:`Qwen.Team.2025` và Kimi Linear :cite:`Kimi.Team.2025b` giảm bộ nhớ đệm KV đi $4\times$.

<!--en:13c29e5e-->
![Bộ nhớ lưu giữ trên mỗi chuỗi trong quá trình sinh văn bản theo độ dài ngữ cảnh, đối với mô hình 32 tầng dùng chú ý truy vấn theo nhóm (8 đầu khóa–giá trị chiều 128) và trạng thái hồi tiếp kích thước Mamba-2, biểu diễn bằng số 16-bit. Bộ nhớ đệm của Transformer chạm mức 32 GB tại 256K token; mô hình thuần hồi tiếp giữ nguyên 64 MB ở mọi độ dài; mô hình lai có 4 tầng chú ý chỉ chiếm một phần tám bộ nhớ đệm của Transformer.](../img/mdl-modernrnn-hybrid-cache.svg)

<!--en:a459749c-->
## So sánh các cơ chế bộ nhớ trong chương

<!--en:26f760e5-->
:numref:`tab_hy-memories` đối chiếu mọi bộ trộn chuỗi được xây dựng trong chương này cùng với chú ý nhân quả và mô hình lai (trong đó $d$ ký hiệu độ rộng mô hình, $N$ là chiều trạng thái, $H = 2d$ là số kênh mở rộng trong Mamba, $h$ là số đầu và $T$ là độ dài chuỗi).

<!--en:2a9162ec-->
:Các cơ chế bộ nhớ của chương này. Cột văn bản: mất mát kiểm định tính bằng nat mỗi byte trên WikiText-103 mức byte, cửa sổ 128 byte, hai lần chạy mỗi mô hình; số tham số đặt trong ngoặc đơn. Các mô hình ở mục này được huấn luyện trong 8000 bước còn các mô hình khác trong 1000 bước, nên chỉ có thể so sánh trực tiếp những mức mất mát có cùng số bước huấn luyện. Trên cửa sổ 1024 byte sau 8000 bước, chú ý kèm tích chập dẫn đầu trong phần lớn lần chạy, xếp trên mô hình lai, GRU và Gated DeltaNet.

<!--en:a5ea812f-->
| Bộ nhớ | Trạng thái mỗi tầng khi sinh | Huấn luyện | Tác vụ tổng hợp | Văn bản |

<!--en:88b2912a-->
| LSTM, GRU | $2d$, $d$ | tuần tự từng bước một | cổng khởi tạo gần 1 giữ được ký hiệu qua 200 bước; khởi tạo ở 0.5 làm mất ký hiệu trước bước 50 | 1.29 đến 1.30 (4.3 M, 3.8 M) |

<!--en:0ae789be-->
| minGRU | $d$ | quét song song | rơi về mức ngẫu nhiên sau 100 bước; với thang thời gian của S4D, truy hồi được sau 1000 bước | 1.34 đến 1.35 (2.8 M) |

<!--en:25e70d9e-->
| S4D | $dN$ | tích chập hoặc quét | truy hồi sau 1000 bước; đạt tối đa một phần năm trên sao chép chọn lọc | không huấn luyện |

<!--en:9a79917b-->
| Mamba | $HN$ | quét song song | từ 0.98 trở lên trên sao chép chọn lọc | 1.30 (4.0 M) |

<!--en:c50f8233-->
| chú ý tuyến tính có cổng | $d^2/h$ | theo khối | nhớ khoảng một nửa trong 64 cặp với 128 phần tử, nhớ nhiều hơn với 512 phần tử | không huấn luyện |

<!--en:b595eddd-->
| Gated DeltaNet | $d^2/h$ | theo khối kèm giải hệ tam giác | từ 0.95 trở lên trên khóa bị ghi đè, so với khoảng 0.9 của chú ý tuyến tính có cổng | 1.16 sau 8000 bước (3.6 M) |

<!--en:d7787a68-->
| chú ý | $2dT$ | chú ý hợp nhất trên mọi vị trí | nhớ đúng mọi cặp ở mọi mức tải | 1.38 đến 1.39; sau 8000 bước đạt 1.18, và đạt 1.15 khi có tích chập độ rộng 4 (3.3 M) |

<!--en:932de43b-->
| mô hình lai | trạng thái hồi tiếp cộng $2dT$ cho mỗi tầng chú ý | kết hợp cả hai | nhớ đúng mọi cặp khi đặt chú ý ở một trong hai khối | 1.15 sau 8000 bước (3.5 M) |

<!--en:4dd42c83-->
Đọc ngang qua các cột giúp tóm lược rõ những đánh đổi trong thiết kế:

<!--en:bf16ff18-->
- Đối với **xử lý luồng tiết kiệm năng lượng hoặc luồng cảm biến/âm thanh liên tục** nơi không đòi hỏi tra cứu chính xác các token quá khứ tùy ý, các mạng hồi tiếp có cổng cổ điển hoặc các mô hình SSM chọn lọc cung cấp cơ chế xử lý gọn nhẹ với trạng thái $O(1)$.

<!--en:b787eadd-->
- Đối với **các mô hình nền tảng ngữ cảnh dài**, việc xen kẽ các hệ thức truy hồi ma trận quy tắc delta song song theo khối (`GatedDeltaNet`) hoặc SSM chọn lọc (`Mamba-2`) với một tỷ lệ nhỏ các tầng chú ý đầy đủ ($1{:}3$ đến $1{:}7$) kết hợp được huấn luyện song song thời gian tuyến tính, bộ nhớ đệm KV lúc suy luận nhỏ hơn $4\times$–$8\times$ và khả năng truy hồi chính xác theo địa chỉ nội dung.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:ca8a0f99-->
Một trạng thái kích thước cố định gồm $M$ con số mà mỗi số dài $b$ bit chỉ phân biệt được tối đa $2^{Mb}$ lịch sử ($Mb \ge k \log_2 V$ để truy hồi $k$ token từ từ vựng kích thước $V$). Trong các tầng trạng thái ma trận, dung lượng còn bị ràng buộc sớm hơn nữa bởi hình học: theo cận Welch, $m > d_k$ khóa đơn vị trong $\mathbb{R}^{d_k}$ buộc phải có độ chồng lấp bình phương trung bình ít nhất bằng $(m - d_k)/(d_k(m - 1))$, gây nhiễu xuyên khóa dưới cả phép cập nhật cộng lẫn quy tắc delta. Trên bài toán truy hồi liên kết đa truy vấn, mô hình `GatedDeltaNet` thuần túy suy giảm ngay khi số cặp vượt quá số phần tử trạng thái, trong khi tăng gấp bốn số phần tử trạng thái giúp mở rộng dung lượng tương ứng và chỉ cần thay một khối hồi tiếp bằng chú ý đầy đủ (`GA`) là khôi phục được tỷ lệ truy hồi $100\%$ ở mọi mức tải. Tầng tích chập nhân quả độ rộng 4 đặt trước bộ trộn đóng vai trò thiết yếu để hai token khóa và giá trị liền kề có thể gắn kết ngay trong một tầng đơn lẻ. Trên dữ liệu văn bản mức byte, sự khác biệt nhỏ hơn và phụ thuộc vào độ dài cửa sổ. Trên các cửa sổ 128 byte, `Gated DeltaNet`, mô hình lai và chú ý kèm tích chập về đích cách nhau trong khoảng $0.01$ nat mỗi byte sau 8000 bước, còn khoản thua kém khoảng $0.03$ của chú ý thuần túy biến mất ngay khi được trang bị cùng tầng tích chập đó. Trên các cửa sổ 1024 byte, các mô hình tách nhau ra sau byte 128: chú ý thu lợi nhiều nhất từ ngữ cảnh ở xa trong đa số lần chạy, tiếp theo là mô hình lai, và `Gated DeltaNet` thuần túy thu lợi ít nhất. Khi sinh văn bản, chỉ các tầng chú ý của mô hình lai mới cần bộ nhớ đệm KV tăng dần, giúp cắt giảm bộ nhớ đệm suy luận tương ứng với tỷ lệ các tầng chú ý.

<!--en:2294243a-->
## Bài tập

<!--en:4cd5dd58-->
1. **Cận đếm bit.** Một mô hình đọc chuỗi gồm $k$ token từ bộ từ vựng kích thước $V$ rồi phải tái tạo lại đúng chuỗi đó.
    1. Hãy chứng minh :eqref:`eq_hy-counting` cho mô hình có trạng thái nằm giữa pha đọc và pha ghi gồm $M$ con số dài $b$ bit và có đầu ra là một hàm tất định của trạng thái đó.
    1. Thay vào đó, giả sử mô hình được phép xuất ra chuỗi sai với xác suất tối đa $\epsilon$ khi chuỗi đầu vào được rút theo phân phối đều. Hãy chứng minh rằng $Mb \ge k \log_2 V + \log_2(1 - \epsilon)$. (Gợi ý: hãy đếm số chuỗi mà mỗi trạng thái có thể giải mã chính xác.)
    1. Với bộ từ vựng gồm 50 000 token, một mô hình có 48 tầng trạng thái Mamba-2, mỗi tầng nặng 2 MB ở định dạng số 16-bit, có thể sao chép tối đa bao nhiêu token? Vì sao trên thực tế không một mô hình nào ở kích thước này tiến gần được tới con số đó?

<!--en:5b29ceba-->
1. **Bộ nhớ phục vụ nhiều người dùng.** Một GPU có bộ nhớ 80 GB phục vụ mô hình 32 tầng với kích thước bộ nhớ đệm như trong :numref:`fig_hy-cache`, sau khi 16 GB bộ nhớ GPU đã được dùng để lưu trọng số.
    1. GPU này có thể phục vụ đồng thời bao nhiêu chuỗi dài 128K token đối với Transformer, đối với mô hình lai có 4 tầng chú ý và đối với mô hình thuần hồi tiếp?
    1. Chú ý truy vấn theo nhóm dùng ít đầu khóa–giá trị hơn và việc lượng tử hóa bộ nhớ đệm xuống số 8-bit mỗi giải pháp đều cắt giảm một nửa bộ nhớ đệm. Hãy áp dụng đồng thời cả hai giải pháp cho Transformer và cho mô hình lai, rồi tính lại số chuỗi phục vụ được. Thay đổi nào trong hai thay đổi trên cũng có thể thu nhỏ cả các trạng thái hồi tiếp của mô hình lai, và các trạng thái hồi tiếp đó chiếm bao nhiêu phần bộ nhớ của mô hình lai sau khi áp dụng cả hai thay đổi?

<!--en:f1e0b0a0-->
1. **Độ chồng lấp và quá trình huấn luyện.**
    1. Quá trình huấn luyện có thể tạo ra các khóa của một đầu tốt hơn mức nào so với các khóa ngẫu nhiên? Hãy chia cận :eqref:`eq_hy-welch` cho $1/d_k$, tức độ chồng lấp bình phương trung bình của các khóa đơn vị ngẫu nhiên, rồi tính tỷ số này cho 64 khóa trong các không gian có số chiều 4, 8, 16 và 32. Ở những đầu nào trong số này các khóa đã huấn luyện có thể vượt trội rõ rệt so với khóa ngẫu nhiên?
    1. [code] Hãy huấn luyện mô hình Gated DeltaNet nhỏ trong thí nghiệm quét mức tải với 4000 và 8000 bước cập nhật (`num_updates` của `d2l.train_recall`). Tỷ lệ truy hồi ở mức 32 và 64 cặp của nó có tiến sát tới mô hình lai không? Kết quả đó cho biết mô hình nhỏ đang thiếu thời gian huấn luyện hay thiếu dung lượng trạng thái?
    1. [code] Hãy rút các khóa từ tập 64 khóa và từ tập 512 khóa khả dĩ (`num_keys`, đồng thời điều chỉnh kích thước từ vựng của `recall_model` cho khớp). Mỗi chuỗi vẫn lưu tối đa 64 cặp. Vì sao tổng số khóa khả dĩ lại có thể làm thay đổi tỷ lệ truy hồi?

<!--en:98942848-->
1. [code] **Đặt chú ý ở đâu và bao nhiêu là đủ?**
    1. Hãy huấn luyện mô hình lai `AG`, với tầng chú ý đặt ở khối đầu tiên, và so sánh tỷ lệ truy hồi của nó với `GA`. Vị trí đặt tầng chú ý có quan trọng không? Hãy xét xem tầng nào có khả năng ghép từng khóa lại với giá trị đi ngay sau nó.
    1. Hãy huấn luyện các mô hình bốn khối `GGGG`, `GGGA` và `GAGA` có cùng độ rộng. Việc thêm hai tầng hồi tiếp nữa có dịch chuyển đường cong truy hồi đi xa bằng việc tăng gấp bốn kích thước trạng thái mỗi tầng hay không, và liệu chỉ một tầng chú ý trong bốn tầng có vẫn truy hồi đúng mọi cặp hay không?

<!--en:4eaa1cad-->
1. [code] **Truy hồi trong văn bản.** Trong các cửa sổ kiểm định của WikiText-103 mức byte, hãy đánh dấu những vị trí mà byte tại đó hoàn tất một chuỗi dài ít nhất tám byte từng xuất hiện trước đó trong cùng cửa sổ.
   :exlabel:`ex_hybrids-recall-in-text`
    1. Hãy so sánh mất mát của các mô hình Gated DeltaNet, mô hình lai và chú ý đã huấn luyện (`trained`) tại các vị trí được đánh dấu và tại tất cả các vị trí còn lại. Lợi thế truy hồi của cơ chế chú ý có bộc lộ rõ tại những nơi văn bản tự lặp lại hay không?
    1. Hãy lặp lại thí nghiệm với các cửa sổ dài 512 byte (`num_steps=512`, giảm số cửa sổ mỗi bước). Tỷ trọng các vị trí được đánh dấu thay đổi như thế nào, và kéo theo đó sự chênh lệch giữa các mô hình thay đổi ra sao?

<!--en:4e181a9c-->
1. [code] **Quan sát mạch sao chép hình thành.** Hãy dựng các cửa sổ kiểm định dài 1024 byte có nửa sau lặp lại nguyên vẹn nửa đầu. Hãy huấn luyện mô hình chú ý kèm tích chập (`'CCCC'`) trên các cửa sổ văn bản thông thường dài 1024 byte, và cứ sau mỗi 250 bước lại ghi nhận mất mát huấn luyện cùng tỷ số giữa mất mát trên nửa sau và mất mát trên nửa đầu của các cửa sổ lặp lại.
    1. Tại bước nào thì tỷ số này rơi xuống dưới 1, và liệu mất mát huấn luyện có sụt giảm đột ngột ở đúng bước đó không?
    1. Hãy lặp lại với vài hạt giống ngẫu nhiên khác nhau. Thời điểm xảy ra cú sụt dao động mạnh đến mức nào, và một lần chạy không hề xuất hiện cú sụt nào trong suốt 8000 bước có hình dạng đường cong ra sao?

<!--en:8eef31cf-->
[Thảo luận](https://d2l.discourse.group/t/36785)

<!--en:f2eef1a1-->
Kiến trúc lai: kết hợp truy hồi với chú ý toàn cục<br>**cận dung lượng thông tin và Welch · mô hình lai Gated DeltaNet + chú ý · gắn kết bằng tích chập cục bộ · quy mô bộ nhớ đệm KV**

<!--en:2ecef890-->
::: {.slide title="Vì sao mọi trạng thái kích thước cố định đều chạm trần trong ngữ cảnh"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:72330d61-->
- **Giới hạn nén trước truy vấn:** Trạng thái hồi tiếp cố định $\mathbf{S}_t$ buộc phải nén toàn bộ $64$ cặp trong prompt *trước* khi biết $20$ khóa nào sẽ được truy vấn.

<!--en:f385eadb-->
- **Tra cứu chú ý sau truy vấn:** Chú ý đầy đủ giữ nguyên bảng KV thô để truy cập ngẫu nhiên chính xác với chi phí bộ nhớ $O(T)$.

<!--en:64d6b809-->
- **Nguyên lý lai:** Xen kẽ 1 tầng chú ý thưa sau mỗi 3–7 tầng hồi tiếp.

<!--en:477dfd88-->
::: {.slide title="Giới hạn 1: cận đếm bit theo lý thuyết thông tin"}

<!--en:9225a70c-->
[Giới hạn dung lượng theo nguyên lý chuồng bồ câu]{.kicker}

<!--en:84e1b112-->
- **Dư dả số bit thô:** Mô hình `GG` 2 tầng ($8$ đầu cỡ $4 \times 4$) chứa tới **$8{,}192$ bit kiểu `float32`**, trong khi $64$ câu trả lời bốn giá trị chỉ mang **$128$ bit** (nhỏ hơn tới $>30\times$).

<!--en:81f3e58b-->
- **Nút thắt đại số tuyến tính:** Bộ nhớ ma trận bão hòa hạng $d_k$ rất lâu trước khi cạn số bit dấu phẩy động thô.

<!--en:af9ab242-->
::: {.slide title="Giới hạn 2: tính độc lập tuyến tính và cận chồng lấp Welch"}

<!--en:67ff6741-->
[Giới hạn dung lượng hình học]{.kicker}

<!--en:43fc1db2-->
- **Thiếu hụt hạng $d_k$ của ma trận Gram:** $\mathbf{G} = \sum_{i=1}^m \mathbf{k}_i \mathbf{k}_i^\top \in \mathbb{R}^{d_k \times d_k}$ có vết bằng $m$ và hạng $\le d_k$, nên bất đẳng thức Cauchy–Schwarz buộc $\|\mathbf{G}\|_F^2 \ge m^2 / d_k$.

<!--en:ed7abb7a-->
- **Sàn tuyến tính phổ quát:** Áp dụng cho *mọi* phép đọc ma trận tuyến tính $\mathbf{y} = \mathbf{S}\mathbf{q}$ (`GLA`, `DeltaNet`, `Longhorn`).

<!--en:50d16e95-->
::: {.slide title="Dự đoán của cận Welch đối với các embedding khóa đã huấn luyện"}

<!--en:76f3550d-->
[Từ lý thuyết tới thực nghiệm]{.kicker}

<!--en:4e528ce1-->
- **Tại $d_k = 4, m = 64$:** Cận dưới Welch ($0.2381$) bằng tới **$95.2\%$** mức chồng lấp ngẫu nhiên ($1/4 = 0.2500$), hầu như không chừa dư địa nào cho hạ gradient giảm nhiễu xuyên kênh.

<!--en:9f7dd6d6-->
- **Tại $d_k = 16, m = 64$:** Cận Welch giảm $5\times$ xuống **$0.0476$**, dự báo bước nhảy dung lượng gấp $4\times$ khi độ rộng đầu tăng bốn lần ở cùng độ rộng mô hình cố định $d = 32$.

<!--en:f2fe10a9-->
::: {.slide title="Bốn kiến trúc 2 khối trên bài toán truy hồi liên kết"}

<!--en:9e700cb8-->
[Thiết kế thực nghiệm có đối chứng]{.kicker}

<!--en:e9d725ef-->
- **Bốn chồng mạng 2 khối tương đương kích thước ($d = 32$):**
  1. `GG` ($8$ đầu cỡ $4 \times 4 = 128$ số thực/tầng).
  2. `GG, 4x state` ($2$ đầu cỡ $16 \times 16 = 512$ số thực/tầng, cùng số tham số).
  3. `AA` ($2$ tầng chú ý nhân quả đầy đủ).
  4. Mô hình lai `GA` (`GatedDeltaNet` $\to$ `Attention`, dùng $50\%$ bộ nhớ đệm KV).

<!--en:de42743a-->
::: {.slide title="Truy hồi liên kết đa truy vấn: từ 4 đến 64 cặp khóa–giá trị"}

<!--en:64d6cfe8-->
[Kết quả quét mức tải truy hồi]{.kicker}

<!--en:a2c88975-->
Tỷ lệ truy hồi trung bình qua hai lần huấn luyện ($2{,}000$ bước cập nhật AdamW luân phiên qua các mức tải $n \in \{4, 8, 16, 32, 64\}$; mức đoán ngẫu nhiên $= 0.25$):

<!--en:6b690235-->
::: {.slide title="1 tầng chú ý gỡ bỏ trần giới hạn; trạng thái gấp 4x đẩy lùi trần đó"}

<!--en:c77cc3d1-->
[Diễn giải kết quả quét truy hồi]{.kicker}

<!--en:82085b9d-->
- **Mở rộng trạng thái 4× (`GG` so với `GG, 4x state`):** Tăng gấp bốn số phần tử trạng thái từ $128$ lên $512$ số thực/tầng nâng tỷ lệ truy hồi 64 cặp từ **$\approx 0.5$ lên khoảng giữa $0.8$ và $1.0$** ở cùng số tham số.

<!--en:402264f7-->
- **Vì sao tích chập ngắn quan trọng:** Các token liền kề $(k_i, v_i)$ cần tích chập nhân quả độ rộng 4 để tích ngoài $\mathbf{v}_t \mathbf{k}_t^\top$ tại bước $t$ gắn kết được cả hai token với nhau.

<!--en:7a04e18f-->
::: {.slide title="Vì sao tích chập nhân quả độ rộng 4 là thành phần thiết yếu"}

<!--en:6a14c4c2-->
[Khảo sát cắt bỏ gắn kết token cục bộ]{.kicker}

<!--en:72ec7701-->
Điều gì xảy ra nếu ta loại bỏ tầng tích chập nhân quả theo chiều sâu độ rộng $4$ phía trước `GatedDeltaNet` bằng cách đặt `conv_width=1`?

<!--en:f7fcc268-->
- **Vì sao `conv_width=1` thất bại ngay cả ở $4$ cặp:** Theo định dạng chuỗi của bài toán, token khóa $k_i$ đến ở bước $t - 1$ và token giá trị $v_i$ đến ở bước $t$. Khi không có bước trộn vùng tiếp nhận cục bộ (`conv_width=1`), các phép chiếu tuyến tính $(\mathbf{k}_t, \mathbf{v}_t)$ tại bước $t$ chỉ nhìn thấy token giá trị $v_i$ nên không thể gắn kết nó với token khóa đứng trước $k_i$ bên trong một tầng đơn lẻ.

<!--en:fd076d67-->
- **Tích chập nhân quả độ rộng 4 bắc cầu qua các token liền kề:** Trộn $4$ bước liên tiếp vào $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ giúp bước $t$ trích xuất $\mathbf{k}_t$ từ vị trí $t-1$ và $\mathbf{v}_t$ từ vị trí $t$ ngay trong một lượt ghi tích ngoài duy nhất.

<!--en:cf8d94f5-->
::: {.slide title="Dữ liệu byte WikiText-103: GGGG, mô hình lai GGGA và chú ý"}

<!--en:a94e4287-->
[Chuẩn đánh giá mô hình hóa ngôn ngữ]{.kicker}

<!--en:29631af3-->
So sánh các mô hình 4 khối độ rộng 256 gồm `Gated DeltaNet` (`GGGG`), mô hình lai `hybrid` tỷ lệ 3:1 (`GGGA`, đặt chú ý ở khối 4), `attention` nhân quả thuần túy (`AAAA`) và chú ý đặt sau cùng tầng tích chập nhân quả độ rộng 4 (`CCCC`) trên cửa sổ WikiText-103 dài 128 byte, huấn luyện trong $8{,}000$ bước:

<!--en:9802655d-->
::: {.slide title="Mất mát theo vị trí trên các cửa sổ 1024 byte"}

<!--en:57295c4b-->
[Ngữ cảnh dài hơn phân tách rõ các cơ chế bộ nhớ]{.kicker}

<!--en:d236f68a-->
- **Thiết lập:** Batch gồm $8 \times 1{,}024$ byte mỗi cửa sổ trong $8{,}000$ bước (cùng tổng số byte/bước), lấy trung bình qua hai lần chạy theo từng dải vị trí $[a, 2a)$.

<!--en:5929cb61-->
- **Trạng thái cố định đi ngang sớm:** `GRU` dẫn đầu cho tới byte $127$, trong khi cả `GRU` lẫn `GGGG` chỉ giảm thêm $\approx 0.03$ sau byte $128$.

<!--en:c923c49f-->
- **Mô hình lai tiếp tục giảm sâu:** Khớp với `GGGG` ở đoạn đầu, sau đó dẫn trước nó $\approx 0.05$ và dẫn trước `GRU` $\approx 0.02$ tại dải byte $512$–$1{,}023$.

<!--en:ad38d092-->
- **Chú ý:** Đạt $1.03$–$1.04$ ở dải cuối một khi đầu quy nạp hình thành (khoảng 1 trên 5 lần chạy chững lại gần $1.10$, kéo giá trị trung bình lên).

<!--en:f1f12e79-->
::: {.slide title="Cạm bẫy: mất mát trên cửa sổ ngắn che khuất thiếu hụt truy xuất"}

<!--en:18254037-->
[Nhận định về chuẩn đánh giá]{.kicker}

<!--en:7f1ade24-->
- **Mất mát trên cửa sổ ngắn (`T = 128`, $8{,}000$ bước):** `GGGG` ($\approx 1.16$ nat/byte), `GGGA` và chú ý kèm tích chập (cùng đạt $\approx 1.15$) về đích sát nhau; `AAAA` thuần túy tụt lại ở mức $1.18$ chỉ vì thiếu trộn cục bộ. Mất mát hầu như không đổi sau byte 16 và không phản ánh gì về năng lực truy hồi.

<!--en:f8393b56-->
- **Truy hồi tầm xa (`m = 64` cặp, 2 khối):** `GG` ($d_k = 4$) bão hòa ở mức $\approx 50\%$, trong khi mô hình lai `GA` đạt **tỷ lệ truy hồi $100\%$**. Trên các cửa sổ $1{,}024$ byte, mô hình lai 3:1 `GGGA` (**$1.07$–$1.08$ nat/byte**) dẫn trước `GGGG` ($1.11$–$1.12$) chỉ với $25\%$ bộ nhớ đệm KV.

<!--en:0b21d20b-->
::: {.slide title="Quy mô bộ nhớ suy luận: bộ nhớ đệm GQA so với trạng thái cố định"}

<!--en:b3ae404e-->
[Dung lượng phục vụ và sinh chuỗi]{.kicker}

<!--en:a571b209-->
Trong quá trình giải mã tự hồi quy ở quy mô lớn (số thực $16$-bit `float16` / `bfloat16`), bộ nhớ trên mỗi chuỗi quyết định kích thước batch tối đa và độ trễ bị giới hạn bởi băng thông bộ nhớ:

<!--en:7970f877-->
| Loại tầng (độ rộng $d = 4{,}096$, số thực $16$-bit) | Công thức bộ nhớ mỗi tầng | Tại $T = 512$ | Tại $T = 128\text{K}$ | Tại $T = 256\text{K}$ |

<!--en:325f8875-->
| **Chú ý truy vấn theo nhóm ($8$ đầu KV $\times 128$)** | $2 \times 8 \times 128 \times 2\text{ B} \times T = 4\text{ KB} \times T$ | $2\text{ MB}$ | **$512\text{ MB}$** | **$1{,}024\text{ MB}$** |

<!--en:8a85ab9d-->
| **Mamba-2 / Gated DeltaNet (trạng thái cỡ $8{,}192 \times 128$)** | $8{,}192 \times 128 \times 2\text{ B} = \mathbf{2\text{ MB}}$ | $2\text{ MB}$ | **$2\text{ MB}$** | **$2\text{ MB}$** |

<!--en:3011f202-->
- **Điểm giao cắt tại 512 token:** Tới ngưỡng $T = 128\text{K}$ token, bộ nhớ đệm KV của một tầng GQA đơn lẻ **lớn gấp $256\times$** so với trạng thái ma trận hồi tiếp ($512\text{ MB}$ so với $2\text{ MB}$).

<!--en:78405c97-->
::: {.slide title="Tiết kiệm bộ nhớ đệm KV trong các kiến trúc lai tiên tiến"}

<!--en:63291912-->
[Quy mô bộ nhớ trên mạng 32 tầng]{.kicker}

<!--en:98786d71-->
- **Transformer 32 tầng tại $256\text{K}$ token:** $32 \times 1\text{ GB} = \mathbf{32\text{ GB}}$ bộ nhớ đệm KV *cho mỗi chuỗi*.

<!--en:ef94f472-->
- **Mô hình lai 1-trên-8 (Jamba, $4$ tầng chú ý + $28$ tầng Mamba):** $4 \times 1\text{ GB} + 28 \times 2\text{ MB} \approx \mathbf{4.06\text{ GB}}$ (**giảm $8\times$**).

<!--en:66a9717b-->
- **Mô hình lai 1-trên-4 (Qwen3-Next và Kimi Linear, tỷ lệ 3:1 Gated DeltaNet + chú ý):** Cắt giảm bộ nhớ đệm KV đi **$4\times$** trong khi vẫn giữ trọn khả năng truy xuất trong ngữ cảnh.

<!--en:2f3fd5d4-->
::: {.slide title="So sánh tổng thể các bộ trộn chuỗi của §{num:chap_modern_rnn} (1/2)"}

<!--en:9f67ec88-->
[Tổng hợp kiến trúc]{.kicker}

<!--en:3a4b938d-->
| Bộ trộn chuỗi | Trạng thái sinh / tầng | Phương pháp huấn luyện song song | Kết quả chuẩn tổng hợp tiêu biểu | WikiText-103 ($d=256$) |

<!--en:9e15ea00-->
| **LSTM / GRU (§{sec_lstm})** | $2d$ / $d$ | Tuần tự ($T$ bước) | $1.00$ ở truy hồi $T=200$ với hệ số điều chỉnh cổng giữ $+5$ | **$1.29$–$1.30$** ($4.3\text{M}$ / $3.8\text{M}$) |

<!--en:234f6699-->
| **minGRU (§{sec_linear-recurrence})** | $d$ | Quét kết hợp | $1.00$ ở truy hồi $T=1000$ với thang thời gian S4D | $1.34$–$1.35$ ($2.8\text{M}$) |

<!--en:8d6f322e-->
| **S4D (§{sec_ssm})** | $dN$ | Tích chập FFT hoặc quét | $1.00$ ở độ trễ cố định $T=1000$; $\le 0.20$ trên sao chép chọn lọc | – |

<!--en:b8959ea8-->
| **Mamba (§{sec_mamba})** | $HN$ ($H=2d$) | Quét + quét liên hợp | **$0.98+$** trên sao chép chọn lọc $1{,}024$ bước | **$1.30$** ($4.0\text{M}$) |

<!--en:7b2a412f-->
::: {.slide title="So sánh tổng thể các bộ trộn chuỗi của §{num:chap_modern_rnn} (2/2)"}

<!--en:9f67ec88-2-->
[Tổng hợp kiến trúc]{.kicker}

<!--en:3a4b938d-2-->
| Bộ trộn chuỗi | Trạng thái sinh / tầng | Phương pháp huấn luyện song song | Kết quả chuẩn tổng hợp tiêu biểu | WikiText-103 ($d=256$) |

<!--en:70bdef49-->
| **Chú ý tuyến tính có cổng (§{sec_matrix-state})** | $d^2 / h$ | GEMM theo khối + quét | Dung lượng truy hồi tỷ lệ $\propto d^2/h$; chồng chập khóa gắn kết lại | – |

<!--en:c68b89c5-->
| **Gated DeltaNet (§{sec_deltanet})** | $d^2 / h$ | Giải hệ theo khối + quét | **$0.96+$** trên khóa gắn kết lại khoảng cách ngắn; bão hòa khi $n \gg d_k$ | $1.16$ sau $8{,}000$ bước ($3.6\text{M}$) |

<!--en:b23b6c83-->
| **Chú ý nhân quả** | $2dT$ | Flash / GEMM hợp nhất | **$1.00$** ở mọi mức tải cặp; tính toán $O(T^2)$ và bộ nhớ đệm $O(T)$ | $1.38$–$1.39$; sau $8{,}000$ bước đạt $1.18$, kèm tích chập đạt $1.15$ ($3.3\text{M}$) |

<!--en:bb3f09ac-->
| **Mô hình lai (`GA` / `GGGA`, §{sec_hybrids})** | Trạng thái cố định + $2dT$ thưa | Theo khối + chú ý | **$1.00$** ở mọi mức tải cặp với bộ nhớ đệm nhỏ hơn $4\times$–$8\times$ | $1.15$ sau $8{,}000$ bước ($3.5\text{M}$) |

<!--en:3d44b09b-->
::: {.slide title="Khi nào nên chọn kiến trúc chuỗi nào"}

<!--en:da2e254b-->
[Hướng dẫn thiết kế]{.kicker}

<!--en:91c3daab-->
- **Xử lý luồng vô hạn và thiết bị biên (`Mamba` / `S4D` / `GRU`):** Phù hợp nhất cho âm thanh, robot và luồng cảm biến đòi hỏi bộ nhớ và độ trễ mỗi bước hằng số $O(1)$ nghiêm ngặt.

<!--en:827315dd-->
- **Mô hình nền tảng ngữ cảnh dài (lai 3:1 hoặc 7:1):** Xen kẽ `GatedDeltaNet` / `Mamba-2` theo khối với các tầng GQA thưa mang lại bước tiền nạp nhanh, bộ nhớ đệm KV nhỏ hơn $4\times$–$8\times$ và truy xuất chính xác $100\%$.

<!--en:448e0ba9-->
::: {.slide title="Kiểm tra khái niệm: cận Welch và bộ nhớ lai"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:8bf0cb0e-->
Hãy thực hiện ba phép tính tổng kết sau:

<!--en:57e6de21-->
1. Theo cận Welch, trung bình bình phương tích vô hướng nhỏ nhất có thể giữa $m = 33$ khóa đơn vị trong một đầu có số chiều $d_k = 8$ là bao nhiêu khi so với các khóa đơn vị ngẫu nhiên?

<!--en:b94f69bc-->
2. Một GPU $80\text{ GB}$ chứa $16\text{ GB}$ trọng số mô hình, còn lại $64\text{ GB}$ cho bộ nhớ đệm suy luận. Tại $T = 128\text{K}$ token ($512\text{ MB}$ mỗi tầng GQA, $2\text{ MB}$ mỗi tầng hồi tiếp), một Transformer 32 tầng phục vụ đồng thời được bao nhiêu chuỗi $128\text{K}$ token so với một mô hình lai 32 tầng có $4$ tầng chú ý?

<!--en:001c263c-->
3. Vì sao bộ nhớ ma trận 1 tầng với `conv_width=1` thất bại khi khóa và giá trị lần lượt đến ở hai token liên tiếp $(t-1, t)$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:02cabb8f-->
1. Sàn Welch: $\frac{33 - 8}{8 \times (33 - 1)} = \frac{25}{256} \approx \mathbf{0.0977}$ (so với $1/8 = \mathbf{0.1250}$ đối với các khóa đơn vị ngẫu nhiên).

<!--en:28816659-->
2. **Transformer 32 tầng:** $32 \times 0.5\text{ GB} = 16\text{ GB/seq} \implies 64 / 16 = \mathbf{4\text{ sequences}}$. **Mô hình lai 32 tầng ($4$ tầng chú ý + $28$ tầng hồi tiếp):** $4 \times 512\text{ MB} + 28 \times 2\text{ MB} \approx 2.10\text{ GB/seq} \implies \lfloor 64 / 2.10 \rfloor = \mathbf{30\text{ sequences}}$ (số luồng phục vụ đồng thời cao gấp $7.5\times$).

<!--en:519d77a9-->
3. Với `conv_width=1`, $\mathbf{k}_t$ và $\mathbf{v}_t$ tại bước $t$ chỉ là hàm của riêng $x_t$ (token giá trị), nên tích ngoài $\mathbf{v}_t \mathbf{k}_t^\top$ không bao giờ nhìn thấy token khóa $x_{t-1}$; tích chập nhân quả độ rộng 4 trộn $(x_{t-1}, x_t)$ vào chung một bước.

<!--en:dee6e157-->
::: {.slide title="Tóm tắt: kiến trúc lai và các giới hạn của trạng thái cố định"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:4b65ddb8-->
| Nguyên lý / thành phần | Kết quả toán học / kiến trúc | Ý nghĩa thực tiễn |

<!--en:dd6ef74c-->
| **Cận đếm bit** | $M b \ge k \log_2 V \implies k_{\max} = O(M)$ | Dung lượng truy hồi của trạng thái cố định độc lập với độ dài ngữ cảnh $T$ |

<!--en:02bb44ae-->
| **Cận chồng lấp Welch** | $\operatorname{mean}_{i \neq j}(\mathbf{k}_i^\top \mathbf{k}_j)^2 \ge \frac{m - d_k}{d_k(m - 1)}$ với $m > d_k$ | Phép đọc ma trận tuyến tính suy giảm ngay khi số khóa lưu trữ vượt độ rộng đầu $d_k$ |

<!--en:dbca6bfa-->
| **Co giãn độ rộng trạng thái** | $h$ đầu cỡ $d_h \times d_h$ giữ $d \cdot d_h$ phần tử | Tăng gấp bốn chiều mỗi đầu $d_h$ ở độ rộng $d$ cố định giúp tăng gấp bốn dung lượng truy hồi cặp |

<!--en:1f9b5645-->
| **Tích chập nhân quả ngắn** | `Conv1d` nhân quả theo chiều sâu độ rộng 4 trước QKV | Thiết yếu để gắn kết hai token khóa và giá trị liền kề trong một lượt ghi ma trận duy nhất |

<!--en:ec37e5bd-->
| **Mô hình lai hồi tiếp–chú ý** | Tỷ lệ 3:1 hoặc 7:1 `GatedDeltaNet` / `Mamba-2` + GQA | Khôi phục truy hồi liên kết $100\%$ đồng thời cắt giảm bộ nhớ đệm KV ở $128\text{K}$–$256\text{K}$ đi $4\times$–$8\times$ |
