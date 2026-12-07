<!--en:e207b0fd-->
# Đệm, sải bước và độ giãn

<!--en:2a517bb8-->
Một phép tích chập cỡ $k \times k$ không đệm làm co đầu vào đi $k - 1$ điểm ảnh dọc theo mỗi trục (:numref:`sec_conv_layer`). Qua mười tầng cỡ $5 \times 5$, một bức ảnh cỡ $240 \times 240$ bị thu nhỏ xuống còn $200 \times 200$, làm mất đi 30% diện tích dọc theo các viền. Thế nhưng việc giữ mọi tầng ở nguyên độ phân giải đầy đủ với sải bước 1 lại gặp vấn đề ngược lại: mỗi tầng cỡ $3 \times 3$ chỉ mở rộng vùng tiếp nhận của một đơn vị thêm hai điểm ảnh, đòi hỏi hơn một trăm tầng mới bao quát hết ảnh cỡ $224 \times 224$. Và trong các tác vụ dự đoán dày đặc như phân vùng ngữ nghĩa, chúng ta muốn *cả* tầm nhìn rộng lẫn độ phân giải không gian đầy đủ mà không phải gánh chi phí bậc hai của những hạt nhân khổng lồ.

<!--en:d0e92128-->
Ba cơ chế điều khiển hình học giúp dung hòa những đánh đổi này: *đệm* (padding) bao quanh đầu vào bằng một đường viền để các hạt nhân có thể đặt tâm tại các điểm ảnh mép và bảo toàn kích thước không gian; *sải bước* (stride) dịch chuyển cửa sổ đi nhiều hơn một điểm ảnh để giảm độ phân giải bản đồ đặc trưng và tăng tốc độ mở rộng vùng tiếp nhận; còn *độ giãn* (dilation) giãn cách các trọng số hạt nhân ra xa nhau để một hạt nhân nhỏ bao phủ được phạm vi rộng hơn ngay ở độ phân giải đầy đủ.

<!--en:d305fe05-->
## Đệm

<!--en:4924faaf-->
### Điểm ảnh ở viền

<!--en:b78ebdc5-->
Ngay cả trước khi các tầng liên tiếp xén bớt chu vi bức ảnh, các điểm ảnh gần viền cũng đã bị khai thác dưới mức rất nhiều. :numref:`img_conv_reuse` đếm số cửa sổ trượt phủ lên từng điểm ảnh đối với một phép tích chập không đệm. Với hạt nhân cỡ $k\times k$, bất kỳ điểm ảnh bên trong nào cách mọi viền ít nhất $k-1$ bước đều tham gia vào $k^2$ cửa sổ, trong khi một điểm ảnh ở cạnh viền xuất hiện tối đa trong $k$ cửa sổ và một điểm ảnh ở góc chỉ xuất hiện trong đúng một cửa sổ. Đối với hạt nhân cỡ $5\times 5$, một điểm ảnh bên trong đóng góp vào 25 vị trí đầu ra trong khi một điểm ảnh ở góc chỉ đóng góp vào đúng một vị trí, nghĩa là một vật thể nằm gần góc hầu như không được ghi nhận ở tầng tiếp theo. Nếu không can thiệp, mỗi tầng sẽ lấy thông tin thiên lệch hẳn về vùng trung tâm của đầu vào.

<!--en:ab749495-->
![Số cửa sổ chứa từng điểm ảnh khi một hạt nhân cỡ $1\times 1$, $2\times 2$ hoặc $3\times 3$ trượt qua đầu vào lớn mà không có đệm. Các điểm ảnh bên trong được phủ $k^2$ lần, còn các điểm ảnh ở góc chỉ một lần. Mỗi ô kéo dài đại diện cho toàn bộ các điểm ảnh nằm ở khoảng cách đó tính từ viền, bất kể có bao nhiêu điểm ảnh như vậy.](../img/conv-reuse.svg)

<!--en:1bcae6d2-->
### Đệm số không

<!--en:c54c2692-->
Biện pháp khắc phục đơn giản nhất là bao quanh đầu vào bằng một đường viền gồm các điểm ảnh lấp đầy bổ sung (thường là các số không) trước khi trượt hạt nhân qua nó, một kỹ thuật được gọi là *đệm*. Trong :numref:`img_conv_pad`, việc thêm một hàng số không vào phía trên và phía dưới cùng một cột vào bên trái và bên phải sẽ mở rộng đầu vào cỡ $3\times 3$ thành lưới cỡ $5\times 5$, cho phép một hạt nhân cỡ $2\times 2$ tạo ra đầu ra cỡ $4\times 4$ thay vì cỡ $2\times 2$. Phần tử đầu ra tô bóng ở góc trên bên trái kết hợp ba số không được đệm với góc của đầu vào gốc: $0\times0+0\times1+0\times2+0\times3=0$.

<!--en:b2d4bab4-->
![Phép tương quan chéo hai chiều với một điểm ảnh đệm số không ở mỗi phía.](../img/conv-pad.svg)

<!--en:9bddf95d-->
Theo quy ước được dùng trong các framework học sâu, chúng ta đếm lượng đệm cho từng phía: $p_\textrm{h}$ hàng được thêm vào phía trên và $p_\textrm{h}$ hàng vào phía dưới đầu vào, cùng $p_\textrm{w}$ cột được thêm vào bên trái và bên phải. Khi đó đầu vào đã đệm có kích thước $(n_\textrm{h}+2p_\textrm{h})\times(n_\textrm{w}+2p_\textrm{w})$, mang lại đầu ra có kích thước

<!--en:22b35f8b-->
Mỗi hàng đệm ở một phía sẽ cộng thêm một hàng vào đầu ra, và mỗi cột đệm sẽ cộng thêm một cột. Vì hạt nhân loại bỏ $k_\textrm{h}-1$ hàng và $k_\textrm{w}-1$ cột, việc đặt $p_\textrm{h}=(k_\textrm{h}-1)/2$ và $p_\textrm{w}=(k_\textrm{w}-1)/2$ sẽ bảo toàn chính xác chiều cao và chiều rộng đầu vào. Đây là lựa chọn phổ biến nhất trong thực tế: một chồng các tầng bảo toàn kích thước giúp duy trì cùng độ phân giải không gian ở mọi độ sâu, khiến việc thiết kế và suy luận về kiến trúc mạng trở nên dễ dàng hơn nhiều.

<!--en:ca96b71a-->
Lưu ý rằng phép chia $k-1$ cho hai giải thích vì sao các mạng CNN hầu như luôn dùng kích thước hạt nhân lẻ như 1, 3, 5 hoặc 7, đi kèm với lượng đệm 0, 1, 2 hoặc 3. Một hạt nhân lẻ có điểm ảnh tâm xác định rõ ràng, nên phép đệm đối xứng đặt cửa sổ tính đầu ra `Y[i, j]` nằm ngay chính giữa điểm ảnh đầu vào `X[i, j]`, giữ cho lưới đầu vào và lưới đầu ra thẳng hàng với nhau. Đối với hạt nhân chẵn, $k_\textrm{h}-1$ là số lẻ, do đó để bảo toàn kích thước không gian cần phải đệm bất đối xứng (thêm một hàng ở một phía so với phía kia) và làm dịch lưới đầu ra đi nửa điểm ảnh so với đầu vào.

<!--en:e1dd1834-->
Để kiểm chứng các công thức tính kích thước đầu ra này bằng mã nguồn, trước tiên chúng ta định nghĩa một hàm trợ giúp nhỏ. Vì các tầng tích chập có sẵn yêu cầu đầu vào bốn chiều mang cả trục batch lẫn trục kênh, `comp_conv2d` chèn hai chiều đơn vị bao quanh đầu vào 2D, áp dụng tầng tích chập rồi loại bỏ các chiều phụ đó khỏi kết quả.

<!--en:d7eff6ba-->
Đối với hạt nhân cỡ $3\times 3$, phép đệm bảo toàn kích thước đòi hỏi $p = (3-1)/2 = 1$ (`padding=1` trong mã nguồn). Khi áp dụng tầng này lên đầu vào cỡ $8\times 8$, kích thước không gian sẽ giữ nguyên không đổi ở mức $8\times 8$.

<!--en:12bf77dd-->
`Conv2D` của Keras nhận `padding='valid'` (không đệm) hoặc `padding='same'` (kích thước đầu ra $\lceil n/s \rceil$, bằng với đệm đối xứng $(k-1)/2$ tại sải bước 1 đối với $k$ lẻ); độ rộng đệm tùy chỉnh sử dụng `ZeroPadding2D` trước `padding='valid'`. Đầu vào theo thứ tự kênh đặt cuối: `(batch, height, width, channel)`.

<!--en:8b11f2c1-->
`nnx.Conv` mặc định dùng `padding='SAME'` và cũng chấp nhận `'VALID'`, một số nguyên (hoặc bộ giá trị theo từng trục), `'REFLECT'` hoặc `'CIRCULAR'`. Đầu vào theo thứ tự kênh đặt cuối: `(batch, height, width, channel)`.

<!--en:093e8cb5-->
### Giá trị đệm

<!--en:8a2b4aa3-->
Đệm số không ngầm giả định rằng bức ảnh được bao quanh bởi các điểm ảnh màu đen bên ngoài khung hình. Nói một cách hình thức hơn, phép đệm quy định một *điều kiện biên* (boundary condition): quy tắc cung cấp giá trị bên ngoài viền ảnh nơi không tồn tại phép đo nào. Để thấy đệm số không ảnh hưởng thế nào đến đầu ra, hãy đệm một bức ảnh đồng nhất cỡ $5\times 5$ gồm toàn số 1 bằng một điểm ảnh số không ở mỗi phía rồi lấy tương quan chéo với hạt nhân cỡ $3\times 3$ gồm toàn số 1 bằng hàm `corr2d` từ :numref:`sec_conv_layer`. Khi đó, mỗi phần tử đầu ra sẽ đếm số điểm ảnh thực sự của bức ảnh nằm trong cửa sổ của nó.

<!--en:ea31b813-->
Các đầu ra bên trong bằng 9, các đầu ra ở cạnh viền giảm xuống 6 và các đầu ra ở góc giảm xuống còn 4: dù bức ảnh gốc hoàn toàn đồng nhất, tầng tích chập vẫn nhìn thấy một khung tối bao quanh nó. Khung nhân tạo đó lan dần vào bên trong qua các tầng kế tiếp, vốn có thể học cách tận dụng nó như một dấu hiệu vị trí ngầm; đồng thời, các nhiễu tạo tác ở viền có thể tạo ra những điểm mù gần mép ảnh nơi mạng phản ứng yếu :cite:`Alsallakh.Kokhlikyan.Miglani.ea.2020`. Hai phương án thay thế phổ biến giúp tránh đưa thêm số không: *đệm phản chiếu* (reflect padding) lấy đối xứng các điểm ảnh qua viền, trong khi *đệm lặp viền* (replicate padding) lặp lại các giá trị ngay tại viền ra phía ngoài. Cả hai đều ánh xạ một bức ảnh hằng thành một đầu ra hằng, khiến chúng được ưa chuộng trong các mạng sinh ảnh và phục hồi ảnh, nơi hiện tượng tối viền sẽ lộ trực tiếp trên các điểm ảnh được sinh ra. Tuy nhiên, trong các mạng phân loại, đệm số không vẫn là lựa chọn tiêu chuẩn vì tính đơn giản và vì các kernel tính toán nhanh có thể áp dụng ngầm mà không cần cấp phát một tensor đã đệm lớn hơn.

<!--en:d3ceace8-->
## Sải bước

<!--en:03c515ae-->
### Tích chập có sải bước

<!--en:27f9c895-->
Việc giữ một bức ảnh cỡ $224\times 224$ ở nguyên độ phân giải đầy đủ xuyên suốt toàn mạng vừa tốn kém vừa chậm tổng hợp ngữ cảnh toàn cục: mỗi kênh chứa tới 50 176 vị trí không gian ở mỗi tầng, và vì mỗi phép tích chập cỡ $3\times 3$ chỉ mở rộng tầm nhìn của một đơn vị thêm hai điểm ảnh, sẽ cần hơn 100 tầng trước khi một đơn vị đơn lẻ có thể nhìn thấy toàn bộ bức ảnh. Việc dịch chuyển cửa sổ tích chập qua đầu vào theo những bước nhảy lớn hơn sẽ giải quyết đồng thời cả hai vấn đề, vừa giảm độ phân giải không gian vừa thu gọn độ sâu cần thiết để nắm bắt ngữ cảnh toàn cục.

<!--en:e072585d-->
Cho đến nay, cửa sổ trượt của chúng ta mới chỉ tiến từng điểm ảnh một qua mỗi hàng và xuống mỗi cột. Ta gọi kích thước bước nhảy dọc theo chiều cao và chiều rộng là *sải bước*. Với sải bước dọc $s_\textrm{h}$ và sải bước ngang $s_\textrm{w}$, tầng tích chập chỉ tính hạt nhân tại mỗi hàng thứ $s_\textrm{h}$ và mỗi cột thứ $s_\textrm{w}$, cắt giảm số phần tử đầu ra đi xấp xỉ $s_\textrm{h} s_\textrm{w}$ lần. :numref:`img_conv_stride` minh họa sải bước dọc bằng 3 và sải bước ngang bằng 2 trên đầu vào đã đệm từ :numref:`img_conv_pad` (một lựa chọn bất đối xứng giúp dễ phân biệt hai trục). Mỗi ô đầu ra tô bóng có màu trùng với màu cửa sổ đã tạo ra nó: phần tử màu xanh dương bằng $0\times0+0\times1+1\times2+2\times3=8$ từ cửa sổ dịch sang phải hai cột so với cửa sổ đầu tiên, còn phần tử màu cam bằng $0\times0+6\times1+0\times2+0\times3=6$ từ cửa sổ dịch xuống dưới ba hàng. Nếu bước thêm hai cột nữa sang phải, cửa sổ sẽ vượt ra ngoài mép phải của đầu vào đã đệm, nên mỗi hàng chỉ còn lại hai đầu ra.

<!--en:cc8e31e5-->
![Phép tương quan chéo với sải bước lần lượt là 3 và 2 cho chiều cao và chiều rộng. Mỗi đầu ra tô bóng mang màu của cửa sổ tạo ra nó.](../img/conv-stride.svg)

<!--en:fa2e28db-->
Để xác định chiều cao đầu ra trong trường hợp tổng quát, lưu ý rằng cửa sổ bắt đầu tại hàng 0 của đầu vào đã đệm và phải nằm trọn trong $n_\textrm{h}+2p_\textrm{h}$ hàng đã đệm đó. Các hàng xuất phát hợp lệ của nó là $0, s_\textrm{h}, 2s_\textrm{h}, \ldots$ cho tới $n_\textrm{h}+2p_\textrm{h}-k_\textrm{h}$. Áp dụng cùng lập luận cho chiều rộng ta thu được kích thước đầu ra là

<!--en:e7574d4d-->
Ở đây số hạng lấy phần nguyên dưới đếm số bước nhảy trọn vẹn mà cửa sổ có thể thực hiện sau vị trí đặt ban đầu, còn số hạng $+1$ tính cho chính vị trí xuất phát đó. Kiểm tra trên :numref:`img_conv_stride` cho kết quả $\lfloor 3/3\rfloor+1=2$ hàng và $\lfloor 3/2\rfloor+1=2$ cột, đồng thời đặt $s_\textrm{h}=s_\textrm{w}=1$ sẽ thu lại công thức có đệm trước đó. Khi ghép cặp sải bước với phép đệm bảo toàn kích thước ($2p_\textrm{h}=k_\textrm{h}-1$), chiều cao đầu ra rút gọn thành $\lfloor (n_\textrm{h}-1)/s_\textrm{h}\rfloor+1=\lceil n_\textrm{h}/s_\textrm{h}\rceil$: sải bước $s$ chia độ phân giải không gian cho $s$ và làm tròn lên.

<!--en:c84b7c96-->
Một tầng giảm độ phân giải rất phổ biến, được dùng xuyên suốt họ mạng ResNet (:numref:`sec_resnet`), là phép tích chập cỡ $3\times 3$ với đệm 1 và sải bước 2. Khi áp dụng lên đầu vào cỡ $8\times 8$ của chúng ta, tầng này chia đôi cả hai chiều không gian xuống còn $4\times 4$.

<!--en:b8c52bcd-->
Ở sải bước 2 trên đầu vào có kích thước chẵn, `padding='same'` đệm một hàng và một cột ở phía dưới và bên phải nhưng không đệm ở phía trên và bên trái, nên đầu ra thứ $i$ đặt tâm tại điểm ảnh đầu vào thứ $2i+1$ thay vì $2i$. Dùng `ZeroPadding2D(1)` theo sau là `padding='valid'` sẽ đệm đều cả hai phía thêm 1.

<!--en:1fa12c06-->
Chiều cao và chiều rộng không nhất thiết phải dùng chung kích thước hạt nhân, lượng đệm hay sải bước; công thức tính kích thước đầu ra áp dụng độc lập cho từng trục.

<!--en:1efa53f7-->
Một trường hợp đặc biệt quan trọng xảy ra khi sải bước bằng đúng kích thước hạt nhân và lượng đệm bằng không: khi đó các cửa sổ phân hoạch đầu vào thành những ô lát không chồng lấp. Chẳng hạn, phép tích chập cỡ $16\times 16$ với sải bước 16 chia một bức ảnh cỡ $224\times 224$ thành lưới các mảnh cỡ $14\times 14$ và chiếu mỗi mảnh thành một vector các kênh đầu ra. Tầng gốc *chia mảnh* (patchify) này chính là cách các mô hình Vision Transformer chuyển đổi ảnh thành chuỗi token, và nhiều mạng CNN hiện đại cũng mở đầu bằng đúng phép toán đó.

<!--en:3615417b-->
Khi chiều cao và chiều rộng dùng chung thiết lập, chúng ta lược bỏ chỉ số dưới và chỉ viết đơn giản là $p$ và $s$. Trừ khi được nêu khác đi, một tầng tích chập mặc định có sải bước 1 và không đệm ($p=0$).

<!--en:0dd739bf-->
Tuy nhiên, trong `nnx.Conv`, giá trị mặc định là `padding='SAME'`.

<!--en:1754b416-->
### Sải bước và vùng tiếp nhận

<!--en:f1d9d49c-->
Trong :numref:`sec_conv_layer`, chúng ta đã thấy rằng ở sải bước 1, mỗi tầng cỡ $k\times k$ mở rộng vùng tiếp nhận thêm $k-1$ điểm ảnh trên mỗi trục, chỉ tạo ra mức tăng tuyến tính theo độ sâu. Sải bước đẩy nhanh tốc độ mở rộng này một cách rõ rệt. Sau một tầng có sải bước 2, các phần tử kề nhau ở đầu ra tương ứng với những vị trí cách nhau hai điểm ảnh trên ảnh gốc; hệ quả là một hạt nhân cỡ $3\times 3$ kế tiếp sẽ mở rộng vùng tiếp nhận thêm $(3-1)\cdot 2=4$ điểm ảnh đầu vào thay vì

<!--en:ed79abf2-->
2. Tổng quát hơn, một bước đơn ở đầu vào của tầng thứ $i$ trải rộng $\prod_{j<i} s_j$ điểm ảnh trên ảnh gốc, nên một đơn vị ở đỉnh của chồng $L$ tầng với kích thước hạt nhân $k_i$ và sải bước $s_i$ có vùng tiếp nhận rộng

<!--en:0575ddb9-->
trong đó tích rỗng với $i = 1$ được quy ước bằng 1. Mỗi tầng đóng góp độ trải của hạt nhân tại tầng đó tính theo đơn vị điểm ảnh của ảnh gốc; khi đặt mọi sải bước bằng 1, mỗi số hạng đều rút gọn về $k_i-1$, thu lại công thức đếm tuyến tính từ :numref:`sec_conv_layer`. Lưu ý rằng lượng đệm không xuất hiện trong công thức: phép đệm quyết định những vị trí đầu ra nào tồn tại, chứ không quyết định mỗi đơn vị quan sát một mảnh rộng bao nhiêu. Khi so sánh hai chồng ba tầng tích chập cỡ $3\times 3$, sải bước $(1, 1, 1)$ cho $r = 1+2+2+2 = 7$, trong khi sải bước $(2, 2, 1)$ tăng tầm bao quát lên hơn gấp đôi tới $r = 1+2+4+8 = 15$.

<!--en:a1f9471a-->
Vì mỗi sải bước nhân tầm bao quát hiệu dụng của toàn bộ các tầng phía trên nó, vùng tiếp nhận tăng theo cấp số nhân mỗi khi tiếp tục giảm độ phân giải. Sau năm giai đoạn sải bước 2 (điển hình trong các bộ phân loại ảnh hoạt động trên đầu vào cỡ $224\times 224$), một bước đơn trên bản đồ đặc trưng trải rộng tới 32 điểm ảnh đầu vào, cho phép các đơn vị ở tầng cao nhất bao quát toàn bộ bức ảnh chỉ sau một số ít tầng.

<!--en:551ff1e1-->
## Độ giãn

<!--en:6059ce21-->
### Tích chập giãn

<!--en:8bcefe89-->
Tích chập có sải bước đổi độ phân giải không gian để lấy vùng tiếp nhận rộng. Tuy nhiên, ở một số tác vụ, chúng ta muốn vừa có ngữ cảnh rộng vừa có đầu ra tại mọi điểm ảnh đầu vào. Việc đơn thuần phóng to hạt nhân sẽ cho tầm nhìn rộng hơn, nhưng số lượng tham số và chi phí tính toán lại tăng bậc hai theo kích thước hạt nhân. Trong khi đệm và sải bước điều khiển *vị trí* đặt hạt nhân, độ giãn điều chỉnh *khoảng cách bên trong chính hạt nhân đó*: một phép *tích chập giãn* (dilated convolution) :cite:`yu2016dilated` chèn các khoảng trống giữa những trọng số kề nhau sao cho chúng được tính tại các vị trí cách nhau $d$ điểm ảnh, với $d$ là hệ số *độ giãn*. Một hạt nhân cỡ $k\times k$ có độ giãn $d$ vẫn chỉ chứa $k^2$ trọng số học được, nhưng trải rộng trên một *kích thước hạt nhân hiệu dụng* bằng

<!--en:74641642-->
điểm ảnh dọc theo mỗi trục, bỏ qua $d-1$ điểm ảnh giữa hai điểm lấy mẫu liên tiếp. Đặt $d=1$ sẽ thu lại phép tích chập đặc thông thường. :numref:`fig_conv_dilation` đối chiếu hạt nhân cỡ $3\times 3$ tại $d=1$ và $d=2$: ở độ giãn 2, cùng chín trọng số đó bao phủ phạm vi cỡ $5\times 5$ bằng cách lấy mẫu cách điểm ảnh, trong khi vẫn chỉ cần chín phép nhân tại mỗi vị trí đầu ra.

<!--en:23b2b719-->
![Một hạt nhân cỡ $3\times 3$ ở độ giãn 1 và độ giãn 2. Ở độ giãn 2, chín trọng số của nó trải rộng trên phạm vi cỡ $5\times 5$.](../img/arch-conv-dilation.svg)

<!--en:51ef77b5-->
Xét riêng về mặt kích thước đầu ra, một hạt nhân giãn hoạt động hệt như một hạt nhân đặc có kích thước $k'$. Thay $k$ bằng $k' = d(k-1)+1$ vào công thức có sải bước sẽ cho một biểu thức thống nhất duy nhất tính kích thước đầu ra dọc theo một trục với lượng đệm, sải bước và độ giãn tùy ý:

<!--en:86ea3af7-->
biểu thức này áp dụng độc lập cho chiều cao và chiều rộng với các tham số $n$, $k$, $p$, $s$ và $d$ tương ứng. Đặt $d=1$ tái hiện công thức có sải bước, và đặt thêm $s=1$ cùng $p=0$ đưa chúng ta quay về công thức ban đầu $n-k+1$. Do đó, trên đầu vào cỡ $8\times 8$, một hạt nhân cỡ $3\times 3$ với độ giãn 2 sẽ tạo ra cùng kích thước đầu ra cỡ $4\times 4$ như một hạt nhân đặc cỡ $5\times 5$.

<!--en:91f42d5c-->
### Độ giãn và vùng tiếp nhận

<!--en:b3e58ac7-->
Ở sải bước 1, một tầng giãn mở rộng vùng tiếp nhận thêm $k'-1 = d(k-1)$ điểm ảnh, nên :eqref:`eq_receptive_field` vẫn đúng khi thay mỗi $k_i$ bằng kích thước hiệu dụng $k'_i$ của nó. Nếu nhân đôi hệ số độ giãn ở mỗi tầng, $d_i = 1, 2, 4, \ldots, 2^{L-1}$, thì một chồng $L$ tầng dùng hạt nhân cỡ $3\times 3$ sẽ đạt vùng tiếp nhận có bề rộng $1 + 2(1 + 2 + \cdots + 2^{L-1}) = 2^{L+1}-1$. Giống hệt như chồng tầng có sải bước, vùng tiếp nhận của nó tăng theo hàm mũ theo độ sâu, nhưng mọi tầng vẫn giữ nguyên độ phân giải không gian đầy đủ của đầu vào.

<!--en:f861b4b8-->
:numref:`fig_conv_rf_towers` minh họa song song hai chiến lược này. Phần (a) biểu diễn chồng tầng có sải bước $(2, 2, 1)$: ba tầng lần lượt cộng thêm $2$, $4$ và $8$ điểm ảnh vào tầm nhìn của đơn vị trên cùng, đạt tổng cộng 15 điểm ảnh đầu vào. Phần (b) đạt được vùng tiếp nhận đúng 15 điểm ảnh đó bằng sải bước 1 và các độ giãn $(1, 2, 4)$, nối đơn vị trên cùng tới đầu vào qua kiểu kết nối hoàn toàn giống hệt. Điểm khác biệt duy nhất nằm ở mật độ không gian: chồng tầng có sải bước chỉ giữ lại cứ bốn vị trí không gian thì lấy một, trong khi chồng tầng giãn tính tại tất cả các vị trí. Thật vậy, khi không dùng đệm và dùng chung trọng số, đầu ra của chồng tầng có sải bước đơn giản chính là mỗi phần tử thứ tư trong đầu ra của chồng tầng giãn, ngay cả khi áp dụng hàm phi tuyến theo từng phần tử sau mỗi tầng. Điều đó khiến tích chập giãn đặc biệt hữu ích cho các tác vụ *dự đoán dày đặc* (dense prediction) như phân vùng ngữ nghĩa, nơi ta phải gán nhãn lớp cho từng điểm ảnh trong khi vẫn huy động được ngữ cảnh bao quanh rộng lớn :cite:`yu2016dilated`. Đánh đổi ở đây là chi phí tính toán và bộ nhớ, bởi mọi tầng đều phải xử lý bản đồ đặc trưng ở độ phân giải đầy đủ; một hướng thay thế là giảm độ phân giải bằng sải bước rồi sau đó khôi phục độ phân giải không gian bằng các tầng tăng mẫu học được như tích chập chuyển vị ở :numref:`sec_transposed_conv`.

<!--en:5f14ab5c-->
![Vùng tiếp nhận của đơn vị trên cùng trong ba tầng xếp chồng có kích thước hạt nhân bằng 3 trên không gian một chiều. Các ô là những vị trí mà mỗi tầng tính toán, các ô tô bóng là những vị trí mà đơn vị trên cùng phụ thuộc vào, và các đường kẻ là những điểm lấy mẫu của hạt nhân. (a) Sải bước 2, 2, 1: tầng 1 giữ lại mỗi vị trí thứ hai, các tầng 2 và 3 giữ lại mỗi vị trí thứ tư. (b) Sải bước 1 với độ giãn 1, 2, 4: mọi tầng đều giữ lại toàn bộ các vị trí. Cả hai đơn vị trên cùng đều nhìn thấy cùng 15 điểm ảnh đầu vào.](../img/conv-rf-towers.svg)

<!--en:282a444e-->
Cho đến nay, mọi ví dụ trong mục này đều thao tác trên đầu vào một kênh với một hạt nhân duy nhất. Ảnh trong thực tế chứa nhiều kênh màu, và các tầng ẩn hữu ích cần phát hiện hàng chục hoặc hàng trăm mẫu khác nhau cùng lúc. Chúng ta sẽ gỡ bỏ cả hai hạn chế này trong :numref:`sec_channels`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:68ea0e27-->
Khi không có đệm, phép tích chập làm co đầu vào đi $k-1$ điểm ảnh dọc theo mỗi trục và lấy mẫu các điểm ảnh ở viền trong ít cửa sổ hơn nhiều so với các điểm ảnh bên trong. Thêm $(k-1)/2$ điểm ảnh đệm vào mỗi phía của một hạt nhân lẻ giúp bảo toàn kích thước đầu vào và giữ cho mỗi đầu ra nằm ngay tâm điểm ảnh đầu vào tương ứng, dù đệm số không đưa vào một điều kiện biên mà các tầng sâu có thể phát hiện được. Sử dụng sải bước $s > 1$ chỉ tính toán tại mỗi vị trí cửa sổ thứ $s$, làm giảm độ phân giải không gian và khối lượng tính toán đi xấp xỉ $s$ lần trên mỗi trục trong khi khiến vùng tiếp nhận của các tầng cao hơn tăng theo cấp số nhân. Cuối cùng, độ giãn $d$ giãn cách các trọng số hạt nhân trên một phạm vi hiệu dụng rộng $d(k-1)+1$, mở rộng vùng tiếp nhận theo hàm mũ ngay ở độ phân giải đầy đủ mà không thêm tham số. Cả ba cơ chế đều được gói gọn trong một công thức tính kích thước đầu ra duy nhất là :eqref:`eq_conv_output_shape`.

<!--en:2294243a-->
## Bài tập

<!--en:a4611816-->
1. [code] **Đệm gương.** Đệm gương, còn gọi là đệm phản chiếu, mở rộng một tensor bằng cách lấy đối xứng các phần tử của nó qua đường viền mà không lặp lại chính phần tử nằm trên viền: đệm thêm một phần tử ở mỗi phía cho vector $(1, 2, 3)$ sẽ cho $(2, 1, 2, 3, 2)$.
    1. Hãy lập trình phép đệm gương thêm một phần tử ở mọi phía của một tensor hai chiều, rồi kiểm tra lại kết quả bằng tính tay trên một tensor cỡ $3 \times 3$ có các phần tử phân biệt.
    1. Hãy lặp lại phép tính của :numref:`subsec_padding_values` với đệm gương thay cho đệm số không và giải thích kết quả.
    1. Hãy xét mặt dốc cỡ $5\times 5$ với $x_{ij} = j$ và hạt nhân cỡ $3\times 3$ có mọi phần tử đều bằng $\frac{1}{9}$. Hãy chỉ ra rằng ở vùng bên trong, đầu ra bằng đúng đầu vào. Hãy tính các đầu ra ở cột đầu tiên và cột cuối cùng dưới phép đệm số không và phép đệm gương, đồng thời tìm một cách đệm giúp tái tạo chính xác mặt dốc đó.

<!--en:5b3a3c91-->
2. **Độ giãn và hiện tượng mắt lưới.** Một mạng xếp chồng bốn tầng tích chập cỡ $3 \times 3$ với sải bước 1. Lịch độ giãn nhân đôi $(1, 2, 4, 8)$ mang lại cho một phần tử đầu ra vùng tiếp nhận có cạnh bằng $31$. Hãy so sánh nó với lịch độ giãn không đổi $(4, 4, 4, 4)$.
    1. Hãy sử dụng :eqref:`eq_receptive_field`, trong đó thay mỗi hạt nhân bằng kích thước hiệu dụng của nó, để tính vùng tiếp nhận của lịch không đổi.
    1. Với mỗi lịch, hãy xác định những điểm ảnh nào bên trong vùng tiếp nhận mà đầu ra thực sự phụ thuộc vào và đếm số lượng chúng. Một lịch mà đầu ra chỉ phụ thuộc vào một mạng điểm thưa bên trong vùng tiếp nhận được gọi là gặp hiện tượng *mắt lưới*.
    1. Hãy nêu một lý do vì sao hiện tượng mắt lưới gây hại cho các tác vụ dự đoán dày đặc như phân vùng ảnh.
    1. ● Hãy phát biểu một điều kiện trên các độ giãn $d_1, \ldots, d_L$ của chồng các tầng tích chập cỡ $3 \times 3$ với sải bước 1 nhằm đảm bảo đầu ra phụ thuộc vào mọi điểm ảnh trong vùng tiếp nhận của nó, và chứng minh rằng điều kiện đó là đủ.

<!--en:47f1579b-->
3. **Sải bước so với độ giãn.** Hãy xét hai chồng tầng một chiều trong :numref:`fig_conv_rf_towers`, không dùng đệm, với các hạt nhân $\mathbf{w}_1, \mathbf{w}_2, \mathbf{w}_3$ có kích thước 3 dùng chung cho cả hai chồng và một hàm phi tuyến theo từng phần tử đặt sau mỗi tầng.
    1. Hãy viết đầu ra của mỗi chồng tại vị trí $i$ dưới dạng hàm của đầu vào, và chứng minh rằng đầu ra của chồng có sải bước tại vị trí $i$ bằng đầu ra của chồng giãn tại vị trí $4i$.
    1. Với đầu vào có độ dài $n$, hãy đếm số phép nhân mà mỗi chồng thực hiện nếu bỏ qua hiệu ứng viền.
    1. Hãy tổng quát hóa ý đầu tiên: những độ giãn nào sẽ tái hiện một chồng tầng có các sải bước $s_1, \ldots, s_L$?

<!--en:f87c6e0f-->
4. **Kích thước qua tầng gốc.** Một bức ảnh cỡ $224\times 224$ đi qua bốn tầng: một phép tích chập cỡ $7\times 7$ với đệm 3 và sải bước 2, một phép tích chập cỡ $3\times 3$ với đệm 1 và sải bước 2, cùng hai phép tích chập cỡ $3\times 3$ với đệm 1 và sải bước 1.
    1. Hãy cho biết chiều cao đầu ra của từng tầng.
    1. Hãy sử dụng :eqref:`eq_receptive_field` để tính vùng tiếp nhận của một đơn vị ở tầng cuối cùng. Đơn vị này nhìn thấy bao nhiêu phần chiều rộng của bức ảnh?
    1. Hãy thay hai tầng đầu tiên bằng một tầng tích chập duy nhất cỡ $4\times 4$ với sải bước 4 và không đệm, tức tầng chia mảnh trong mục này. Hãy tính lại chiều cao đầu ra và vùng tiếp nhận. Các cửa sổ lân cận của tầng đầu tiên có còn chồng lấp nhau không?

<!--en:9c565944-->
[Thảo luận](https://d2l.discourse.group/t/67)

<!--en:da98f5a3-->
[Thảo luận](https://d2l.discourse.group/t/68)

<!--en:5f479630-->
[Thảo luận](https://d2l.discourse.group/t/272)

<!--en:3dee25a1-->
[Thảo luận](https://d2l.discourse.group/t/17997)

<!--en:6d38b3e3-->
Đệm, sải bước và độ giãn<br>**kiểm soát viền ảnh · giảm độ phân giải không gian · phạm vi giãn · mở rộng vùng tiếp nhận**

<!--en:3dea6ae0-->
::: {.slide title="Ba bài toán hình học nan giải của phép tích chập cơ bản"}

<!--en:bf18c1e6-->
[Động lực và các đánh đổi không gian]{.kicker}

<!--en:3bb2a0d7-->
- **Xói mòn viền $\to$ Đệm ($p$):** Mười tầng cỡ $5 \times 5$ không đệm làm co ảnh cỡ $240 \times 240$ xuống $200 \times 200$ (mất 30% diện tích); đệm $p = (k-1)/2$ giúp bảo toàn độ phân giải.

<!--en:70fb56da-->
- **Vùng tiếp nhận tăng tuyến tính chậm $\to$ Sải bước ($s$):** Các tầng cỡ $3 \times 3$ có sải bước 1 cần $>110$ tầng để bao phủ lưới $224 \times 224$; sải bước $s > 1$ mở rộng tầm nhìn theo cấp số nhân.

<!--en:bc39ba1f-->
- **Ngữ cảnh ở độ phân giải đầy đủ $\to$ Độ giãn ($d$):** Giãn cách các điểm lấy mẫu của hạt nhân ra $d$ điểm ảnh mà không thêm tham số.

<!--en:f589c777-->
::: {.slide title="Vì sao tích chập không đệm lấy mẫu thiếu các điểm ảnh ở viền"}

<!--en:9339a7d9-->
[Mức độ sử dụng điểm ảnh ở viền]{.kicker}

<!--en:06442400-->
Ngay cả trong một tầng đơn lẻ cỡ $k \times k$ không đệm, các điểm ảnh gần mép khung hình tham gia vào ít cửa sổ trượt hơn nhiều so với các điểm ảnh bên trong:

<!--en:4eb9a971-->
- **Chênh lệch giữa vùng trong và góc:** Mọi điểm ảnh bên trong cách viền một khoảng $\ge k-1$ đều tham gia vào $k^2$ cửa sổ ($25$ cửa sổ với hạt nhân cỡ $5 \times 5$), điểm ảnh cạnh viền xuất hiện tối đa trong $k$ cửa sổ, còn điểm ảnh ở góc chỉ xuất hiện trong **đúng 1 cửa sổ**.

<!--en:6d4d3d27-->
- **Thiên lệch trung tâm tích lũy:** Qua nhiều tầng xếp chồng, tích chập không đệm làm suy giảm trọng số của thông tin nằm gần chu vi ảnh theo hàm mũ.

<!--en:f3365d64-->
::: {.slide title="Đệm số không khôi phục viền và kích thước đầu ra"}

<!--en:0d99853e-->
[Đệm đối xứng theo từng phía]{.kicker}

<!--en:117a0d0a-->
Bao quanh đầu vào bằng $p_\textrm{h}$ hàng số không ở cả trên lẫn dưới và $p_\textrm{w}$ cột ở cả trái lẫn phải sẽ mở rộng lưới đầu vào hiệu dụng thành $(n_\textrm{h} + 2p_\textrm{h}) \times (n_\textrm{w} + 2p_\textrm{w})$:

<!--en:977dd02e-->
- **Đệm bảo toàn kích thước ("same"):** Đặt $p_\textrm{h} = (k_\textrm{h}-1)/2$ và $p_\textrm{w} = (k_\textrm{w}-1)/2$ triệt tiêu mức co $k - 1$ để đầu ra khớp với $n_\textrm{h} \times n_\textrm{w}$.

<!--en:5646658d-->
- **Ví dụ (đầu vào cỡ $3 \times 3$, $p=1$, hạt nhân cỡ $2 \times 2$):** Phép đệm mở rộng $3 \times 3 \to 5 \times 5$, tạo ra đầu ra cỡ $4 \times 4$ thay vì cỡ $2 \times 2$.

<!--en:93818bda-->
::: {.slide title="Vì sao kích thước hạt nhân hầu như luôn là số lẻ"}

<!--en:bb86dc3f-->
[Căn chỉnh lưới dưới phép đệm đối xứng]{.kicker}

<!--en:7b285dec-->
- **Số lẻ $k \in \{1, 3, 5, 7\}$:** $k - 1$ là số chẵn, nên $p = (k-1)/2$ đệm đều hai phía và đặt tâm mọi cửa sổ ngay tại điểm ảnh đầu vào $(i, j)$.

<!--en:6e568516-->
- **Vì sao $k$ chẵn bất tiện:** $k - 1$ là số lẻ, buộc phải đệm bất đối xứng ($p_{\textrm{left}} \ne p_{\textrm{right}}$) và gây lệch tọa độ nửa điểm ảnh giữa các tầng.

<!--en:557484f9-->
::: {.slide title="Kiểm chứng phép đệm bảo toàn kích thước trong mã nguồn"}

<!--en:5c731266-->
[Hàm trợ giúp bọc chiều batch và kênh]{.kicker}

<!--en:62ed7b52-->
Các tầng tích chập 2D có sẵn yêu cầu tensor 4D mang trục batch và kênh. Hàm trợ giúp `comp_conv2d` bọc ma trận 2D cỡ $(H, W)$ bằng các chiều batch/kênh đơn vị rồi trả về đầu ra không gian 2D:

<!--en:ced56228-->
::: {.slide title="Cạm bẫy ở viền ảnh: đệm số không tạo thành khung tối"}

<!--en:7fd77227-->
[Rò rỉ vị trí ngầm so với đệm phản chiếu và đệm lặp viền]{.kicker}

<!--en:aac66a79-->
- **Tối viền ($9 \to 6 \to 4$):** Đệm số không tạo ra một khung tối nhân tạo làm rò rỉ vị trí không gian tuyệt đối cho các tầng sâu.

<!--en:35f2275d-->
- **Khắc phục trong mô hình sinh:** Đệm phản chiếu hoặc đệm lặp viền giữ nguyên cường độ hằng cho tới sát viền.

<!--en:df9ca757-->
::: {.slide title="Tích chập có sải bước: giảm độ phân giải lưới"}

<!--en:29df5332-->
[Dịch chuyển cửa sổ trượt theo bước s > 1 điểm ảnh]{.kicker}

<!--en:b707d505-->
Thay vì tính hạt nhân tại mọi điểm ảnh ($s = 1$), sải bước dọc $s_\textrm{h}$ và sải bước ngang $s_\textrm{w}$ dịch cửa sổ đi $s_\textrm{h}$ hàng và $s_\textrm{w}$ cột mỗi bước:

<!--en:1a429866-->
- **Ví dụ ($s_\textrm{h} = 3$, $s_\textrm{w} = 2$ trên đầu vào cỡ $3 \times 3$ đã đệm):**
  - Cửa sổ trên-trái (xám): $0\cdot 0 + 0\cdot 1 + 0\cdot 2 + 0\cdot 3 = 0$.
  - Dịch sang phải 2 cột (xanh dương): $0\cdot 0 + 0\cdot 1 + 1\cdot 2 + 2\cdot 3 = 8$.
  - Dịch xuống dưới 3 hàng (cam): $0\cdot 0 + 6\cdot 1 + 0\cdot 2 + 0\cdot 3 = 6$.

<!--en:e66b8254-->
- **Tiết kiệm tính toán:** Chỉ tính tại mỗi hàng và cột thứ $s$ giúp cắt giảm số giá trị kích hoạt đầu ra và số phép nhân-cộng đi $s_\textrm{h} s_\textrm{w}$ lần.

<!--en:9dd2c78f-->
::: {.slide title="Thiết lập công thức kích thước đầu ra khi có sải bước"}

<!--en:03440481-->
[Đếm số bước hợp lệ cộng với vị trí xuất phát]{.kicker}

<!--en:aaa04f58-->
- **Đếm số bước:** Sau khi đặt cửa sổ đầu tiên cỡ $k$ tại chỉ số $0$, phần $n + 2p - k$ điểm ảnh còn lại chứa được $\lfloor (n+2p-k)/s \rfloor$ bước có độ dài $s$.

<!--en:1319c338-->
- **Với đệm "same" ($2p = k - 1$):** Rút gọn thành $h_\textrm{o} = \lceil n / s \rceil$, chia gọn độ phân giải cho $s$.

<!--en:b3420b9f-->
::: {.slide title="Giảm độ phân giải bằng sải bước trong mã nguồn và các mẫu thiết kế"}

<!--en:1987095f-->
[Ba chế độ đệm và sải bước kinh điển]{.kicker}

<!--en:c6bd4b18-->
- **Ba chế độ tiêu chuẩn:** Bảo toàn độ phân giải ($k=3, p=1, s=1$), chia đôi độ phân giải tại ranh giới giai đoạn ($k=3, p=1, s=2$), hoặc phân hoạch thành các token không chồng lấp ($p=0, s=k$).

<!--en:02004b37-->
::: {.slide title="Tăng trưởng vùng tiếp nhận theo cấp số nhân nhờ sải bước"}

<!--en:648e90dc-->
[Cách các sải bước ở tầng đầu nhân tầm bao quát của mọi hạt nhân phía sau]{.kicker}

<!--en:67c223c5-->
- **Hệ số nhân tích lũy $\prod_{j < i} s_j$:** Mỗi sải bước ở tầng sớm đều nhân tầm bao quát không gian của toàn bộ các tầng phía trên nó (và độc lập với lượng đệm $p$).

<!--en:438b240d-->
- **Tầm nhìn tuyến tính so với cấp số nhân:** Ba tầng cỡ $3 \times 3$ bao phủ $r = 7$ ở $s=(1,1,1)$ so với $r = 15$ ở $s=(2,2,1)$.

<!--en:305a4fe8-->
::: {.slide title="Tích chập giãn: mở rộng phạm vi bao phủ ở sải bước 1"}

<!--en:bb3c4876-->
[Giãn cách các điểm lấy mẫu của hạt nhân theo hệ số độ giãn d]{.kicker}

<!--en:1b40ed45-->
Khi một tác vụ đòi hỏi vùng tiếp nhận rộng mà *không* làm mất độ phân giải không gian (ví dụ phân vùng ngữ nghĩa theo từng điểm ảnh), **độ giãn** chèn các khoảng trống gồm $d - 1$ điểm ảnh giữa các điểm lấy mẫu kề nhau của hạt nhân:

<!--en:512b62ba-->
- **Kích thước hạt nhân hiệu dụng $k'$:** Một hạt nhân cỡ $k \times k$ với hệ số độ giãn $d$ trải rộng trên:
  $$k' = k + (k - 1)(d - 1) = d(k - 1) + 1$$

<!--en:f173637d-->
- **Không tốn thêm tham số hay FLOP:** Tại $d = 2$, hạt nhân cỡ $3 \times 3$ bao phủ phạm vi cỡ $5 \times 5$ ($k' = 2(2)+1 = 5$) nhưng chỉ dùng **$9$ trọng số và $9$ phép nhân-cộng** mỗi điểm ảnh thay vì $25$.

<!--en:85bc43f9-->
::: {.slide title="Công thức kích thước thống nhất: đệm, sải bước và độ giãn"}

<!--en:4618cf50-->
[Thay kích thước hạt nhân hiệu dụng k' = d(k - 1) + 1]{.kicker}

<!--en:e0579832-->
Thay $k$ bằng $k' = d(k - 1) + 1$ vào công thức kích thước đầu ra có sải bước sẽ cho một phương trình tổng quát duy nhất chi phối mọi tầng tích chập dọc theo một trục:

<!--en:fc33cfa0-->
- **Kiểm tra nhanh:** Trên đầu vào cỡ $8 \times 8$ không đệm ($p=0, s=1$), hạt nhân cỡ $3 \times 3$ ở độ giãn $d=2$ có kích thước hiệu dụng $k' = 5$ và tạo ra đúng kích thước đầu ra cỡ $4 \times 4$ như một hạt nhân đặc cỡ $5 \times 5$.

<!--en:4d83de10-->
::: {.slide title="Tháp có sải bước so với tháp giãn: tầm nhìn và mật độ"}

<!--en:beaa7f85-->
[So sánh sải bước (2, 2, 1) với độ giãn (1, 2, 4)]{.kicker}

<!--en:d81317fb-->
Thay $k_i - 1$ bằng $k'_i - 1 = d_i(k_i - 1)$ trong công thức vùng tiếp nhận cho thấy việc nhân đôi hệ số độ giãn $d_i = 2^{i-1}$ ở sải bước 1 giúp vùng tiếp nhận tăng **theo hàm mũ** ($r = 2^{L+1} - 1$ đối với hạt nhân cỡ $3 \times 3$):

<!--en:3e852a96-->
- **(a) Tháp có sải bước ($s = 2, 2, 1$, $d = 1, 1, 1$):** Bao quát $r = 1 + 2 + 4 + 8 = 15$ điểm ảnh đầu vào, giảm mẫu xuống mỗi vị trí không gian thứ 4 (rẻ hơn $16\times$ trong không gian 2D).

<!--en:36154d31-->
- **(b) Tháp giãn ($s = 1, 1, 1$, $d = 1, 2, 4$):** Bao quát đúng $r = 1 + 2(1) + 2(2) + 2(4) = 15$ điểm ảnh đầu vào qua sơ đồ kết nối hệt nhau, đồng thời tính toán tại **mọi vị trí không gian** ở độ phân giải đầy đủ.

<!--en:652eda86-->
::: {.slide title="Cạm bẫy hệ thống: hiện tượng mắt lưới do độ giãn"}

<!--en:9567807f-->
[Vì sao lịch độ giãn không đổi tạo ra các mạng lưới mù]{.kicker}

<!--en:c8829717-->
- **Nguy cơ mắt lưới:** Độ giãn không đổi $d = (4, 4, 4, 4)$ chỉ lấy mẫu tại các độ lệch $(i+4a, j+4b)$, đọc vỏn vẹn $81$ trên tổng số $1{,}089$ điểm ảnh ($7.4\%$) bên trong ô cỡ $33 \times 33$ của nó.

<!--en:1f0f86cf-->
- **Mù trước các cấu trúc mảnh:** Những vật thể nhỏ lọt vào giữa các đường lưới cách nhau $4$ điểm ảnh không bao giờ chạm tới trọng số nào.

<!--en:b7405c20-->
- **Khắc phục bằng lịch hàm mũ:** Lịch nhân đôi $d = (1, 2, 4, 8)$ lấp kín mọi khoảng trống để đạt độ phủ đặc $100\%$ ($r = 31$).

<!--en:8c9c2da1-->
::: {.slide title="Kiểm tra khái niệm: kích thước và vùng tiếp nhận"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:a52334f7-->
Kiểm tra mức độ nắm vững các phương trình thống nhất về kích thước và vùng tiếp nhận:

<!--en:93bcee8a-->
1. **Chồng tầng không đệm so với có đệm:** Kích thước đầu ra bằng bao nhiêu khi một ảnh cỡ $28 \times 28$ đi qua ba tầng cỡ $5 \times 5$ không đệm ở sải bước 1? Lượng đệm mỗi phía $p$ bằng bao nhiêu để giữ nguyên cỡ $28 \times 28$ qua cả ba tầng?

<!--en:7a44956c-->
2. **Tầng gốc kiểu ResNet:** Một ảnh cỡ $224 \times 224$ đi qua tầng tích chập cỡ $7 \times 7$ ($p=3, s=2$) theo sau bởi tầng tích chập cỡ $3 \times 3$ ($p=1, s=2$). Kích thước không gian đầu ra sau mỗi tầng là bao nhiêu, và vùng tiếp nhận $r$ của một đơn vị sau tầng thứ hai bằng bao nhiêu?

<!--en:06207387-->
3. **Đệm bảo toàn kích thước cho tích chập giãn:** Với hạt nhân cỡ $3 \times 3$ có độ giãn $d = 4$ và sải bước $s = 1$, lượng đệm mỗi phía $p$ bằng bao nhiêu để bảo toàn chiều cao và chiều rộng đầu vào?

<!--en:d7036035-->
**Đáp án:**
(1) Mỗi tầng cỡ $5 \times 5$ không đệm trừ đi $4$ điểm ảnh: $28 \to 24 \to 20 \to 16$ ($16 \times 16$). Đệm $p = (5-1)/2 = 2$ ở mỗi phía giữ nguyên kích thước $28 \times 28$.
(2) Đầu ra tầng 1: $\lfloor(224+6-7)/2\rfloor + 1 = 112 \times 112$. Đầu ra tầng 2: $\lfloor(112+2-3)/2\rfloor + 1 = 56 \times 56$. Vùng tiếp nhận sau tầng 2: $r = 1 + (7-1)(1) + (3-1)(2) = 1 + 6 + 4 = 11$ điểm ảnh.
(3) Kích thước hạt nhân hiệu dụng là $k' = 4(3-1)+1 = 9$, nên đệm bảo toàn kích thước cần $p = (k'-1)/2 = 4$ điểm ảnh mỗi phía.

<!--en:ba43a2dd-->
::: {.slide title="Tóm tắt và các ý chính"}

<!--en:ce12e85f-->
[Tổng hợp mục]{.kicker}

<!--en:5c38ee2c-->
| Siêu tham số | Tác động lên kích thước đầu ra $n_\textrm{out}$ | Tác động lên vùng tiếp nhận $r$ | Vai trò hệ thống và kiến trúc |

<!--en:b8c6b292-->
| **Đệm ($p$ mỗi phía)** | Cộng thêm $2p$ vào độ dài đầu vào hiệu dụng | Không có ($r$ độc lập với $p$) | Ngăn co viền; $p = (k-1)/2$ bảo toàn $H \times W$ ở $s=1$ |

<!--en:b8219f6e-->
| **Sải bước ($s$)** | Chia độ dài đầu ra cho $s$ ($\approx \lceil n/s \rceil$) | Nhân tầm bao quát của mọi tầng sau lên $s$ lần | Cắt giảm giá trị kích hoạt và MAC đi $s^2$ lần; tăng vùng tiếp nhận theo cấp số nhân |

<!--en:53776224-->
| **Độ giãn ($d$)** | Mở rộng hạt nhân $k \to k' = d(k-1)+1$ | Cộng thêm $d(k-1) \prod_{j<i} s_j$ vào $r$ | Tăng vùng tiếp nhận theo hàm mũ ở độ phân giải đầy đủ ($0$ tham số phụ) |

<!--en:5c6bc7dd-->
| **Công thức tổng quát** | $\lfloor (n + 2p - d(k-1) - 1)/s \rfloor + 1$ | $1 + \sum_{i=1}^L d_i(k_i - 1)\prod_{j<i} s_j$ | Chi phối mọi tầng tích chập và tầng gộp 1D, 2D và 3D |

<!--en:5ec9d0bc-->
**Tiếp theo (§{sec_channels}):** Mở rộng phép tích chập từ lưới 2D một kênh sang các chồng kênh đầu vào và đầu ra 3D, hạch toán chi phí tính toán/bộ nhớ theo $c_\textrm{i} c_\textrm{o}$ và xây dựng các tầng cổ chai cỡ $1 \times 1$.
