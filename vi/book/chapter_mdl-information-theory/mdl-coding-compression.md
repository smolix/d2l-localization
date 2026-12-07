<!--en:955d8db8-->
# Mã hóa, nén dữ liệu và perplexity

<!--en:b529caba-->
Trong :numref:`sec_mdl-information_theory`, chúng ta đã diễn giải entropy và entropy chéo như độ dài từ mã trung bình, gợi ý rằng một mô hình đạt mức mất mát $x$ bit trên mỗi ký hiệu sẽ nén được văn bản xuống xấp xỉ $x$ bit trên mỗi ký hiệu. Tuy nhiên, ta mới chỉ kiểm chứng khẳng định đó cho một nguồn thuận tiện có độ bất ngờ tình cờ đều là số nguyên bit, chứ chưa từng xây dựng bộ mã cho bất kỳ phân phối nào khác. Chừng nào chưa thực sự dựng được một bộ mã như thế, mối liên hệ giữa mất mát log và kích thước tệp vẫn chỉ là phép loại suy. Mục này lấp đầy khoảng trống đó bằng cách đặt hai câu hỏi: liệu ta có thể xây dựng bộ mã có độ dài khớp với mất mát log của mô hình không, và các bộ nén thực tế tiến sát giới hạn ấy đến mức nào?

<!--en:ba75c91c-->
Những công cụ nén quen thuộc hằng ngày đã hé lộ câu trả lời. Xét cuốn tiểu thuyết *The Time Machine* từ :numref:`sec_text-sequence`, sau khi làm sạch còn 173 428 ký tự trên bảng chữ cái 27 ký hiệu (gồm 26 chữ cái thường và dấu cách). Bộ nén đa dụng `zlib`, vốn thay các chuỗi lặp bằng tham chiếu ngược rồi mã hóa từng ký hiệu riêng lẻ, lưu văn bản này với $2.84$ bit mỗi ký tự. Ngược lại, một mô hình đếm nhỏ gọn dự đoán từng ký tự từ ba ký tự liền trước và cập nhật số đếm ngay khi đọc lại nén cùng văn bản ấy xuống chỉ còn $2.55$ bit mỗi ký tự. Dự đoán tốt hơn tạo ra tệp ngắn hơn, và mục này giải thích lý do vì sao. Một khi bộ mã biến mất mát log thành kích thước tệp, con số như $1.2$ nat mỗi ký tự ở đầu chương trở thành tốc độ lưu trữ cụ thể, và việc so sánh hai mô hình cũng trực tiếp như so sánh độ dài hai tệp nén mà chúng tạo ra.

<!--en:a6359cbd-->
Chúng ta đi tới kết quả đó qua bốn bước. Thứ nhất, ta hỏi từ mã có thể ngắn đến đâu khi bên nhận phải tách một luồng nhị phân không hề có dấu phân cách giữa các ký hiệu. Thứ hai, ta đo phần hao phí do buộc mỗi từ mã phải dùng một số nguyên bit, đồng thời xây dựng một bộ mã luồng tránh phải trả khoản hao phí đó trên từng ký hiệu. Thứ ba, ta chuyển sang văn bản thực, nơi mỗi ký tự phụ thuộc vào quá khứ, để xem một tệp có thể nén ngắn tối đa tới mức nào và chi phí học mô hình đi vào tổng độ dài ra sao. Cuối cùng, ta kết nối các độ dài mã này với perplexity – thước đo mà các mô hình ngôn ngữ báo cáo trên văn bản kiểm định. Xuyên suốt mục này, ta làm việc theo đơn vị bit thay vì nat vì từ mã là chuỗi nhị phân; hãy nhớ rằng $x$ bit tương đương $x \ln 2$ nat.

<!--en:6ef38913-->
Bên cạnh các thư viện nhập tiêu chuẩn của cuốn sách, ta cần thêm `re` để tiền xử lý văn bản và `zlib` làm bộ nén cơ sở đối chiếu.

<!--en:d5e24735-->
## Mã ký hiệu

<!--en:64cdf60f-->
Hãy bắt đầu từ bài toán truyền tin đơn giản nhất. Bên gửi quan sát một luồng ký hiệu rút độc lập từ phân phối $P$ trên $k$ kết quả và phải truyền chúng dưới dạng một chuỗi nhị phân duy nhất không có ký tự ngăn cách, sao cho bên nhận khôi phục được chính xác dãy ban đầu mà không nhập nhằng.

<!--en:bf141446-->
### Mã tiền tố và bất đẳng thức Kraft

<!--en:4691b3f7-->
Trong một bộ mã ký hiệu, mỗi kết quả $i$ được gán một chuỗi nhị phân gọi là *từ mã* (codeword) có độ dài $\ell_i$. Làm thế nào bên nhận biết được từ mã này kết thúc ở đâu và từ mã kế tiếp bắt đầu ở đâu khi không có dấu phân tách? Bảo đảm đơn giản nhất là không có từ mã nào là tiền tố của từ mã khác; bộ mã như vậy gọi là *mã không tiền tố* (prefix-free code), hay gọi gọn là *mã tiền tố*. Số điện thoại tuân theo đúng quy tắc này: một khi các chữ số bạn bấm đã khớp một số hợp lệ thì không còn số dài hơn nào bắt đầu bằng cùng chuỗi đó, nên tổng đài lập tức biết cuộc gọi đã đủ số. Với bốn ký hiệu, bộ mã $0, 10, 110, 111$ là mã không tiền tố, và luồng bit đi tới `110010111` chỉ có đúng một cách tách duy nhất là `110|0|10|111`.

<!--en:5f326970-->
![Bộ mã không tiền tố $0, 10, 110, 111$ biểu diễn dưới dạng cây nhị phân. Mỗi từ mã là đường đi từ gốc tới một nút lá (nhánh trái là $0$, nhánh phải là $1$), và không từ mã nào đi xuyên qua từ mã khác. Một nút lá ở độ sâu $\ell$ chiếm tỷ lệ $2^{-\ell}$ của cây; ở đây bốn nút lá dùng hết toàn bộ ngân sách, $2^{-1} + 2^{-2} + 2^{-3} + 2^{-3} = 1$. Các ký hiệu $a, b, c, d$ cùng xác suất của chúng thuộc nguồn lũy thừa nhị phân ở mục trước.](../img/mdl-it-kraft-tree.svg)

<!--en:e86777f8-->
Hình dung mã tiền tố dưới dạng cây nhị phân (:numref:`fig_mdl-kraft-tree`) lập tức cho thấy ràng buộc lên độ dài các từ mã. Một từ mã độ dài $\ell$ kết thúc tại nút lá ở độ sâu $\ell$ và loại bỏ mọi nút con cháu bên dưới nó, chiếm một phần tỷ lệ $2^{-\ell}$ của toàn cây. Vì các từ mã khác nhau không được chồng lấp, tổng các phần tỷ lệ mà chúng chiếm phải nằm gọn trong một cây duy nhất, tức tổng ngân sách bằng $1$, khiến từ mã ngắn trở nên đắt đỏ. Bộ độ dài $(1, 2, 3, 3)$ trên hình tiêu tốn $\tfrac12 + \tfrac14 + \tfrac18 + \tfrac18 = 1$, dùng hết sạch cả cây. Ngược lại, bốn từ mã cùng có độ dài $1$ sẽ đòi hỏi ngân sách bằng $2$, điều bất khả thi vì chỉ tồn tại hai chuỗi nhị phân độ dài $1$. Bộ độ dài $(1, 2, 4)$ tiêu tốn $\tfrac12 + \tfrac14 + \tfrac1{16} = 0.8125$, vừa vặn thoải mái và vẫn còn dư chỗ, chẳng hạn chọn $0, 10, 1100$.

<!--en:7f131411-->
Cây nhị phân ấy cũng mô tả chiến lược cho trò chơi hỏi đáp có/không ở :numref:`sec_mdl-information_theory`. Mỗi nút trong đặt ra một câu hỏi nhị phân, và mỗi từ mã ghi lại chuỗi câu trả lời dẫn tới ký hiệu cần tìm. Nếu quy ước $0$ là "có", bộ mã $0, 10, 110, 111$ lần lượt hỏi "Đó có phải ký hiệu thứ nhất không?", rồi "Có phải ký hiệu thứ hai không?", rồi "Có phải ký hiệu thứ ba không?". Mục trước quy ước $1$ là "có" nên thu được ảnh phản chiếu gương là $1, 01, 001, 000$.

<!--en:c86975af-->
**Mệnh đề (bất đẳng thức Kraft).** *Tồn tại một bộ mã nhị phân không tiền tố với các độ dài từ mã $\ell_1, \ldots, \ell_k$ khi và chỉ khi*

<!--en:b2696b2c-->
**Chứng minh.** Tương ứng mỗi từ mã nhị phân $c$ độ dài $\ell$ với khoảng nửa mở $[0.c,\, 0.c + 2^{-\ell})$, gồm mọi số thực trong $[0, 1)$ có khai triển nhị phân bắt đầu bằng $c$. Chẳng hạn, từ mã $10$ ứng với khoảng $[0.10_2, 0.11_2) = [\tfrac{1}{2},
\tfrac{3}{4})$ có bề rộng $2^{-2}$. Trong :numref:`fig_mdl-kraft-tree`, khoảng này biểu diễn nút lá của $b$ cùng toàn bộ cây con bị cắt bỏ phía dưới nó. Hai khoảng *lũy thừa nhị phân* (dyadic intervals) bất kỳ như vậy hoặc lồng nhau hoặc rời nhau: nếu $c$ là tiền tố của $c'$, mọi số bắt đầu bằng $c'$ cũng bắt đầu bằng $c$ nên hai khoảng lồng nhau; ngược lại, $c$ và $c'$ khác nhau tại một vị trí nào đó trong phạm vi độ dài ngắn hơn, nên không số nào có thể bắt đầu bằng cả hai và hai khoảng rời nhau. Do đó, một bộ mã không tiền tố tương ứng với các khoảng đôi một rời nhau nằm trong $[0, 1)$, có tổng bề rộng $\sum_i 2^{-\ell_i}$ tối đa bằng $1$.

<!--en:4f90e716-->
Chiều ngược lại, giả sử các độ dài thỏa mãn :eqref:`eq_mdl-kraft`. Sắp xếp chúng theo thứ tự không giảm $\ell_1 \leq \cdots \leq \ell_k$, rồi đặt các khoảng có bề rộng $2^{-\ell_i}$ nối tiếp nhau bắt đầu từ $0$. Khoảng thứ $i$ bắt đầu tại $s_i = \sum_{m < i} 2^{-\ell_m}$ và kết thúc tại $s_i + 2^{-\ell_i} \leq 1$. Vì mọi độ dài đứng trước đều thỏa mãn $\ell_m \leq \ell_i$, mỗi số hạng $2^{-\ell_m}$ trong $s_i$ đều là bội nguyên của $2^{-\ell_i}$, kéo theo bản thân $s_i$ cũng là bội nguyên của $2^{-\ell_i}$. Vậy khoảng thứ $i$ chính là khoảng lũy thừa nhị phân của từ mã tạo bởi $\ell_i$ chữ số nhị phân đầu tiên của $s_i$. Vì các khoảng này đôi một rời nhau, phần đầu của chứng minh bảo đảm không có từ mã nào là tiền tố của từ mã khác. $\blacksquare$

<!--en:d699db34-->
Đáng chú ý là ngân sách Kraft không phải hệ quả riêng của việc đòi hỏi tính không tiền tố. Một bộ mã được gọi là *giải mã duy nhất* (uniquely decodable) nếu mọi chuỗi ghép nối các từ mã chỉ có đúng một cách phân tách, ngay cả khi có từ mã là tiền tố của từ mã khác. McMillan chứng minh rằng mọi bộ mã giải mã duy nhất vẫn buộc phải thỏa mãn :eqref:`eq_mdl-kraft` :cite:`McMillan.1956` (Bài tập :exref:`ex_mdl-coding-compression-mcmillan`). Như vậy, bất kỳ bộ độ dài từ mã nào đạt được bằng mã giải mã duy nhất cũng đều đạt được bằng mã tiền tố, nên việc chỉ xét mã tiền tố không làm mất đi khả năng nén nào.

<!--en:d56e45b1-->
### Độ dài Shannon và cận entropy

<!--en:d4dd8c9a-->
Khi đã biết ràng buộc ngân sách, giờ ta hỏi bộ độ dài từ mã nào cực tiểu hóa độ dài kỳ vọng $\mathbb{E}[\ell] = \sum_i p_i \ell_i$. Ký hiệu xuất hiện thường xuyên rõ ràng xứng đáng được gán từ mã ngắn hơn, song việc cấp một từ mã độ dài $1$ đã ngốn mất một nửa toàn bộ ngân sách Kraft.

<!--en:dd4cb698-->
Để tìm điểm cân bằng lý tưởng, ta tạm nới lỏng ràng buộc số nguyên và coi các độ dài $\ell_i$ là số thực. Để dư ngân sách không bao giờ có lợi, bởi rút ngắn bất kỳ từ mã nào cũng làm giảm ngặt $\mathbb{E}[\ell]$, nên nghiệm tối ưu phải thỏa mãn $\sum_i 2^{-\ell_i} = 1$. Theo phương pháp nhân tử Lagrange cho bài toán tối ưu có ràng buộc đẳng thức (:numref:`subsec_mdl-lagrange`), tại điểm cực tiểu, gradient của hàm mục tiêu phải tỷ lệ với gradient của hàm ràng buộc. Đạo hàm riêng của $\mathbb{E}[\ell]$ theo $\ell_i$ bằng $p_i$, còn đạo hàm riêng của $\sum_i 2^{-\ell_i}$ bằng $-2^{-\ell_i}\ln 2$. Do đó $2^{-\ell_i} = c\, p_i$ với cùng một hằng số $c$ cho mọi $i$. Lấy tổng hai vế theo $i$ buộc $c = 1$, cho ta độ dài thực tối ưu cùng độ dài kỳ vọng tương ứng:

<!--en:459e951b-->
Độ dài lý tưởng của mỗi ký hiệu đơn giản chính là *lượng tin bất ngờ* (surprisal) $\log_2(1/p_i)$, tức lượng tin riêng ở :numref:`sec_mdl-information_theory` đo bằng bit, và độ dài kỳ vọng thu được là entropy nhị phân $H_2(P)$. Dĩ nhiên, từ mã thực tế phải có độ dài nguyên. Với nguồn lũy thừa nhị phân $P = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$, các lượng tin bất ngờ $1, 2, 3, 3$ vốn đã nguyên, nên bộ mã ở :numref:`fig_mdl-kraft-tree` đạt $\mathbb{E}[\ell] = 1.75$ bit $= H_2(P)$ mà không lãng phí chút nào. Với $P = (0.6, 0.3, 0.1)$, phân phối đầu tiên trong cặp phân phối xuyên suốt chương này, các lượng tin bất ngờ lần lượt là $0.74$, $1.74$ và $3.32$ bit. Làm tròn lên số nguyên kế tiếp cho ta *độ dài Shannon* $1, 2, 4$ – chính là cấu hình vừa vặn trên cây nhị phân lúc trước và vẫn còn dư nhánh. Tổng Kraft của nó bằng $0.8125$, còn độ dài kỳ vọng bằng $\mathbb{E}[\ell] = 0.6 + 0.6 + 0.4 = 1.6$ bit, so với $H_2(P) = 1.295$.

<!--en:05aed058-->
Ngay cả khi chọn độ dài nguyên khéo léo đến đâu, không bộ mã tiền tố nào vượt qua được ngưỡng entropy, đồng thời độ dài Shannon không bao giờ vượt quá entropy tới một bit. Cả hai cận đều suy ra từ một đồng nhất thức duy nhất ở :numref:`sec_mdl-information_theory` – phép phân rã entropy chéo, viết lại dưới đây theo đơn vị bit (với chỉ số dưới $2$ và chỉ số trên $(2)$ ký hiệu logarit cơ số $2$). Mất mát log kỳ vọng của mô hình $Q$ trên dữ liệu sinh từ $P$ tách thành entropy của $P$ cộng với phân kỳ Kullback–Leibler từ $P$ tới $Q$:

<!--en:ede2f048-->
Ở đây tính không âm của phân kỳ KL chính là bất đẳng thức Gibbs: không mô hình nào đạt mất mát log kỳ vọng thấp hơn entropy thực của nguồn, và dấu bằng chỉ xảy ra khi $Q = P$. Với cặp phân phối xuyên suốt $P = (0.6, 0.3,
0.1)$ và $Q = (0.2, 0.5, 0.3)$, ba đại lượng lần lượt là $1.867 = 1.295 + 0.571$ bit (sai khác làm tròn ở chữ số thập phân cuối).

<!--en:e8739e72-->
**Mệnh đề (entropy chặn độ dài mã).** *Cho phân phối $P$ có $p_i > 0$ với mọi $i$ (các ký hiệu có xác suất bằng không không cần từ mã). Mọi bộ mã nhị phân không tiền tố đều thỏa mãn $\mathbb{E}[\ell] \geq H_2(P)$, dấu bằng xảy ra khi và chỉ khi $p_i = 2^{-\ell_i}$ với mọi $i$. Ngược lại,* mã Shannon *với các độ dài $\ell_i = \lceil \log_2 (1/p_i) \rceil$ là mã không tiền tố và thỏa mãn $\mathbb{E}[\ell] < H_2(P) + 1$.*

<!--en:80da588d-->
**Chứng minh.** Để chứng minh cận dưới, ta so sánh bộ mã với phân phối xác suất mà nó ngầm định nghĩa. Đặt $Z = \sum_i 2^{-\ell_i}$, thỏa mãn $Z \leq 1$ theo bất đẳng thức Kraft, và định nghĩa phân phối chuẩn hóa $q_i = 2^{-\ell_i}/Z$. Rút $\ell_i$ ta có $\ell_i = -\log_2 q_i - \log_2 Z$; lấy kỳ vọng theo $P$ thu được

<!--en:d9cab754-->
Cả hai số hạng dôi ra đều không âm: $D_{\textrm{KL}}^{(2)}(P \| Q) \geq 0$ theo bất đẳng thức Gibbs, và $-\log_2 Z \geq 0$ vì $Z \leq 1$. Dấu bằng đòi hỏi cả hai cùng bằng không, nghĩa là $Q = P$ và $Z = 1$, tương đương $p_i = 2^{-\ell_i}$ với mọi $i$. Với cận trên, các độ dài Shannon thỏa mãn $2^{-\ell_i} \leq p_i$, nên $\sum_i 2^{-\ell_i} \leq \sum_i p_i = 1$; do đó chúng vượt qua phép thử Kraft và xác định một mã tiền tố hợp lệ. Vì phép làm tròn lên cộng thêm ngặt dưới một bit nên $\ell_i < \log_2(1/p_i) + 1$, lấy trung bình theo $P$ cho $\mathbb{E}[\ell] < H_2(P) + 1$. $\blacksquare$

<!--en:48a72520-->
Đồng nhất thức :eqref:`eq_mdl-code-length-decomp` còn giàu thông tin hơn cả cận mà nó thiết lập: nó chỉ ra rằng một bộ mã tiền tố chỉ có thể lãng phí bit theo hai cách – hoặc ngầm định một phân phối $Q$ lệch khỏi $P$, hoặc bỏ phí một phần ngân sách Kraft ($Z < 1$). Với phân phối $P$ đang xét, mã Shannon lãng phí $1.6 - 1.295 = 0.305$ bit mỗi ký hiệu, trong đó chỉ $0.005$ bit đến từ lệch phân phối còn tới $0.300$ bit đến từ ngân sách chưa dùng hết.

<!--en:0c4d7300-->
Gộp hai nửa của mệnh đề lại, độ dài kỳ vọng tối ưu của bất kỳ bộ mã ký hiệu nào cũng bị kẹp giữa $H_2(P)$ và $H_2(P) + 1$ bit. Đây chính xác là cận cho số câu hỏi có/không kỳ vọng đã hứa ở :numref:`sec_mdl-information_theory`. Sàn entropy chỉ đạt được khi mọi xác suất đều là lũy thừa nguyên của $\tfrac12$.

<!--en:8ff84aed-->
Một bộ mã ký hiệu khôn ngoan hơn có thể thu hồi được bao nhiêu trong khoản phụ trội một bit ấy? Thuật toán Huffman :cite:`Huffman.1952` dựng bộ mã tiền tố tối ưu bằng cách lặp lại thao tác gộp hai ký hiệu có xác suất nhỏ nhất thành một ký hiệu gộp chung (Bài tập :exref:`ex_mdl-coding-compression-huffman`), và đây chính là bộ mã hóa ký hiệu bên trong `zlib`. Trên phân phối $P$ đang xét, thuật toán Huffman chọn bộ độ dài $1, 2, 2$ và đạt trung bình $1.4$ bit, chỉ cao hơn entropy $0.1$ bit, xóa bỏ hai phần ba mức lãng phí của mã Shannon. Thế nhưng ngay cả bộ mã ký hiệu tối ưu cũng vấp phải bức tường không thể tránh: không từ mã nào ngắn hơn $1$ bit, và trên một nguồn lệch mạnh, sàn một bit đó nuốt trọn gần như toàn bộ mức tiết kiệm tiềm năng.

<!--en:2f06cde1-->
Xét một nguồn phát ký hiệu `a` với xác suất $0.9$ và `b` với xác suất $0.1$. Entropy của nguồn là $0.47$ bit mỗi ký hiệu, và mỗi chữ `a` chỉ mang $\log_2(1/0.9) = 0.15$ bit độ bất ngờ. Ấy vậy mà mọi bộ mã ký hiệu đều buộc phải tốn ít nhất trọn một bit cho mỗi chữ `a`, gấp hơn sáu lần lượng thông tin thực của nó. Nếu `a` xuất hiện với xác suất $0.999$, entropy giảm xuống còn $0.011$ bit mỗi ký hiệu, nhưng bất kỳ bộ mã ký hiệu nào vẫn phải chi ra $1$ bit. Khoản phạt "$+1$" đó là cái giá của việc làm tròn lên mỗi ký hiệu một lần. Mã hóa theo từng khối $n$ ký hiệu giúp khấu hao khoản phạt này: coi cả khối $n$ ký hiệu như một ký hiệu đơn rút từ bảng chữ cái lớn hơn chỉ làm tròn một lần cho cả khối, kéo chi phí phụ trội trên mỗi ký hiệu xuống dưới $1/n$. Chỉ cần gộp *từng cặp* ký hiệu `a`/`b` rồi chạy thuật toán Huffman đã lập tức hạ tốc độ từ $1$ bit xuống còn $0.645$ bit trên mỗi ký hiệu gốc.

<!--en:aca22a85-->
### Mã lệch phân phối và entropy chéo

<!--en:4b029850-->
Trong thực tế, ta hiếm khi biết phân phối dữ liệu thực $P$ mà phải xây dựng bộ mã từ một mô hình $Q$. Mã Shannon thiết kế cho $Q$ gán độ dài $\ell_i = \lceil \log_2 (1/q_i) \rceil$, đòi hỏi $q_i > 0$ với mọi ký hiệu mà $P$ có thể phát ra. Khi đem bộ mã này dùng trên dữ liệu thực sự sinh bởi $P$, độ dài kỳ vọng của nó thỏa mãn

<!--en:9583aa69-->
bởi $\log_2(1/q_i) \leq \ell_i < \log_2(1/q_i) + 1$ đúng với mọi ký hiệu $i$, và phép lấy trung bình theo $P$ bảo toàn cả hai bất đẳng thức. Vậy entropy chéo chính là độ dài kỳ vọng của bộ mã thiết kế cho mô hình $Q$ sai khác chưa tới một bit làm tròn, và theo :eqref:`eq_mdl-ce2-decomp`, phân kỳ KL là khoản phạt chính xác phải trả do dùng $Q$ thay cho phân phối thực $P$.

<!--en:73c6da0b-->
Hãy kiểm chứng bằng số các cận này. Ô mã dưới đây dựng mã Shannon cho mô hình `q`, tính độ dài kỳ vọng dưới phân phối dữ liệu `p`, rồi in tổng Kraft bên cạnh entropy chéo. Ta thử nghiệm cả hai nguồn trong mục này dưới bộ mã khớp và lệch phân phối: nguồn lũy thừa nhị phân ghép với mô hình đều, và phân phối $P$ xuyên suốt ghép với $Q = (0.2, 0.5, 0.3)$.

<!--en:cafef30b-->
Hai dòng khớp phân phối tái hiện đúng phép tính tay của chúng ta: tại đây `CE2` bằng đúng entropy, còn độ dài kỳ vọng lần lượt là $1.75$ và $1.6$ bit. Hai dòng lệch phân phối cho thấy cái giá của việc dùng sai mô hình. Dựng mã Shannon từ $Q$ cho bộ độ dài $3, 1, 2$, vô tình gán từ mã dài nhất cho ký hiệu xuất hiện nhiều nhất của $P$. Trên dữ liệu sinh từ $P$, bộ mã tốn trung bình $2.3$ bit mỗi ký hiệu, nằm gọn trong khoảng $1.867 \leq 2.3 < 2.867$ mà :eqref:`eq_mdl-wrong-code-length` dự đoán. Bộ mã đều gán hai bit cho mọi ký hiệu của nguồn lũy thừa nhị phân; không có phép làm tròn nào xảy ra nên cận dưới đạt dấu bằng, và $2.0 = 1.75 + 0.25$ bit tách bạch rõ thành entropy cộng với phân kỳ KL bằng $0.25$ bit. Cuối cùng, cột Kraft cho biết phần ngân sách mỗi bộ mã bỏ trống: bằng không ở nguồn lũy thừa nhị phân, $0.1875$ ở mã Shannon của $P$, và $0.125$ ở bộ mã dựng từ $Q$.

<!--en:9a10ed87-->
Lưu ý một điểm tinh tế: cận :eqref:`eq_mdl-wrong-code-length` áp dụng riêng cho mã Shannon của $Q$, chứ không phải cho mọi bộ mã xây từ $Q$. Mã Huffman dựng cho $Q$ có bộ độ dài $2, 1, 2$, tiêu hết trọn ngân sách Kraft và chỉ tốn trung bình $1.2 + 0.3 + 0.2 = 1.7 < 1.867$ bit trên dữ liệu từ $P$. Ở đây không hề có mâu thuẫn: phân phối ngầm định của bộ mã đó là $(\tfrac14, \tfrac12, \tfrac14)$ chứ không phải $Q$, và phân phối lũy thừa nhị phân kia tình cờ nằm gần $P$ hơn. Như :eqref:`eq_mdl-code-length-decomp` đã chỉ ra, độ dài dôi ra của một bộ mã chỉ phụ thuộc vào phân phối mà nó ngầm định cùng phần ngân sách chưa chi hết; $Q$ chỉ tác động thông qua bộ độ dài từ mã mà nó tạo ra.

<!--en:28b96ce2-->
## Mã luồng và độ dài mô tả

<!--en:7242c1d1-->
Mã ký hiệu phải chịu sai số làm tròn trên từng ký hiệu. Tiếp theo, chúng ta sẽ xây dựng một loại mã chỉ làm tròn đúng một lần cho toàn bộ thông điệp, kết nối trực tiếp nó với mô hình ngôn ngữ, rồi đặt câu hỏi làm thế nào để tính cả chi phí mô tả bản thân mô hình đó.

<!--en:12d7fa0c-->
### Mã hóa số học

<!--en:5949bb80-->
Mã hóa theo khối ký hiệu giúp loại bỏ tổn hao làm tròn trên từng ký hiệu, nhưng lại vấp ngay phải bức tường tổ hợp: bảng mã cho các khối gồm $100$ ký hiệu nhị phân sẽ đòi hỏi $2^{100}$ mục, quá lớn để lưu trữ. Thứ chúng ta thực sự mong muốn là hiệu suất của mã khối mà không cần bảng tra cứu: một từ mã duy nhất cho toàn bộ thông điệp, được tính trực tiếp ngay trong lúc xử lý thông điệp đó. Các mã thuộc loại này được gọi là *mã luồng*, và *mã hóa số học* :cite:`Rissanen.1976,Witten.Neal.Cleary.1987` là cách xây dựng kinh điển. Thay vì tra cứu từ mã, mã hóa số học biểu diễn thông điệp dưới dạng một khoảng con của $[0, 1)$. :numref:`fig_mdl-arith-intervals` minh họa ý tưởng này trên thông điệp mười ký hiệu `aaaaaaaaba`, sinh từ nguồn lệch của chúng ta với $q(\texttt{a}) = 0.9$ và được mã hóa dưới mô hình thực.

<!--en:2c139e91-->
![Mã hóa số học cho thông điệp aaaaaaaaba dưới mô hình $q(\texttt{a}) = 0.9$. (a) Mỗi ký hiệu thu hẹp khoảng hiện tại thành khoảng con được mô hình cấp phát cho ký hiệu đó; sau mười ký hiệu, độ rộng còn lại là $w = 0.9^9 \cdot 0.1 = 0.0387$, chính là xác suất của thông điệp. (b) Khoảng cuối cùng được mã hóa bằng một khoảng lũy thừa nhị phân nằm trọn bên trong nó. Cả hai khoảng lũy thừa nhị phân có độ dài $2^{-5}$ giao với khoảng cuối đều không nằm trọn bên trong, trong khi khoảng có độ dài $2^{-6}$ từ $0.390625$ đến $0.40625$ thì thỏa mãn. Địa chỉ nhị phân 011001 của nó là từ mã: sáu bit cho một thông điệp có lượng tin bất ngờ là $4.69$ bit.](../img/mdl-it-arith-intervals.svg)

<!--en:cd063fac-->
Bộ mã hóa duy trì một khoảng hiện tại, ban đầu là $[0, 1)$. Để mã hóa ký hiệu tiếp theo $x_i$, nó chia khoảng hiện tại thành các lát, mỗi lát ứng với một ký hiệu khả dĩ với độ rộng tỷ lệ thuận với xác suất có điều kiện $q(\cdot \mid x_{<i})$ của mô hình, rồi chỉ giữ lại lát tương ứng với ký hiệu thực sự xuất hiện. Mỗi bước nhân độ rộng khoảng với xác suất của ký hiệu quan sát được, nên sau khi xử lý $x_1, \ldots, x_n$, khoảng cuối cùng có độ rộng

<!--en:b3446d4e-->
đúng bằng xác suất mà mô hình gán cho toàn bộ thông điệp. Vì các thông điệp phân biệt có độ dài $n$ rơi vào các khoảng rời nhau, bất kỳ điểm nào bên trong khoảng cuối cùng cũng xác định duy nhất thông điệp đó: một bộ giải mã chạy lại cùng mô hình sẽ kiểm tra xem con số truyền tới nằm trong lát nào, xuất ra ký hiệu tương ứng và thu hẹp khoảng của riêng nó hoàn toàn đồng bộ. Bộ giải mã cũng cần biết khi nào phải dừng, hoặc nhờ biết trước $n$, hoặc nhờ đưa thêm một ký hiệu kết thúc thông điệp chuyên biệt; ở đây ta tạm gác chi phí đóng khung đó sang một bên. Phần việc còn lại chỉ là chỉ định một điểm bên trong khoảng cuối cùng ở dạng nhị phân, và các khoảng lũy thừa nhị phân trong chứng minh bất đẳng thức Kraft giải quyết gọn gàng việc này.

<!--en:883afea4-->
Mọi khoảng có độ rộng $w$ đều chắc chắn chứa một khoảng lũy thừa nhị phân có độ dài $2^{-\ell}$ một khi ta chọn $\ell = \lceil \log_2(1/w) \rceil + 1$. Vì sao? Bởi cách chọn này đảm bảo $2^{-\ell} \leq w/2$, nên bội số đầu tiên của $2^{-\ell}$ lớn hơn hoặc bằng đầu mút bên trái của khoảng sẽ rơi vào nửa trái của khoảng đó, và khoảng lũy thừa nhị phân độ dài $2^{-\ell}$ bắt đầu từ điểm ấy không thể vượt quá đầu mút bên phải. Phần (b) của :numref:`fig_mdl-arith-intervals` cho thấy cả hai trường hợp: các khoảng lũy thừa nhị phân độ dài $2^{-5}$ thò ra ngoài biên của khoảng cuối cùng, trong khi một khoảng độ dài $2^{-6}$ nằm trọn bên trong. Vì $\ell < \log_2(1/w) + 2$, độ dài từ mã thu được thỏa mãn

<!--en:0189a65d-->
nghĩa là thông điệp được mã hóa với độ dài bằng tổng lượng tin bất ngờ của nó dưới mô hình cộng thêm tối đa hai bit phụ trội (với độ dài thông điệp $n$ đã biết). Giờ đây việc làm tròn chỉ diễn ra một lần cho toàn bộ thông điệp thay vì một lần trên mỗi ký hiệu. Hơn nữa, từ mã của các thông điệp độ dài $n$ khác nhau xác định các khoảng lũy thừa nhị phân nằm trong các khoảng thông điệp rời nhau, nên theo nửa đầu của chứng minh Kraft, chúng tạo thành một mã tiền tố trên tập thông điệp. Do đó, cận dưới entropy áp dụng cho toàn bộ thông điệp giống hệt như cho từng ký hiệu đơn lẻ: dù chọn mô hình nào, độ dài mã kỳ vọng cũng không bao giờ thấp hơn entropy của thông điệp.

<!--en:1078c72e-->
Ta hãy chạy quy trình thu hẹp khoảng này trên `aaaaaaaaba` và so sánh độ dài của nó với mã Shannon theo từng ký hiệu. Ô mã dưới đây theo dõi khoảng giá trị, trích xuất từ mã nhị phân, kiểm chứng rằng khoảng lũy thừa nhị phân của nó nằm gọn trong khoảng cuối cùng và in ra số bit của cả hai phương pháp.

<!--en:ffb39522-->
Độ rộng cuối cùng $0.0387$ khớp với tích $0.9^9 \cdot 0.1$ đúng như dự kiến. Thông điệp có lượng tin bất ngờ là $4.69$ bit và mã hóa số học lưu nó trong $6$ bit (`011001`), trong khi mã Shannon theo từng ký hiệu cần tới $13$ bit vì phải tốn trọn một bit cho mỗi ký tự trong chín ký tự `a` có chi phí thấp. Vì chuỗi cụ thể này mang đúng thành phần trung bình của nguồn (chín ký tự `a` và một ký tự `b`), lượng tin bất ngờ của nó bằng $10\, H_2(0.9, 0.1) = 4.69$ bit; một thông điệp có hai ký tự `b` sẽ đòi hỏi nhiều bit hơn.

<!--en:954162c2-->
Cách thu hẹp khoảng ngây thơ bằng số dấu phẩy động chỉ hoạt động cho các thông điệp ngắn. Vì độ rộng co lại theo thừa số $q$ ở mỗi bước, chỉ sau khoảng một trăm ký hiệu, hai đầu mút sẽ không thể phân biệt được nữa trong phần định trị $53$ bit của số dấu phẩy động độ chính xác kép (Bài tập :exref:`ex_mdl-information-theory-exact-arithmetic-coding`). Các bộ mã hóa số học thực tế giải quyết vấn đề này bằng số học số nguyên độ rộng cố định và phát ra các bit đầu ngay khi hai đầu mút thống nhất trên các bit đó, giữ cho khoảng làm việc luôn được co giãn lại ở độ chính xác tối đa :cite:`Witten.Neal.Cleary.1987`. Nhờ phép co giãn lại, thông điệp có thể dài tùy ý và chi phí phụ trội hai bit tính trên mỗi ký hiệu sẽ triệt tiêu: một văn bản gồm $n$ ký hiệu được lưu trữ với số bit bằng $n$ nhân với mất mát log trung bình của mô hình tính theo bit.

<!--en:6df165bd-->
### Mô hình ngôn ngữ dưới góc nhìn bộ nén

<!--en:9fd24f67-->
Không có giả thiết nào trong mã hóa số học đòi hỏi các ký hiệu phải độc lập. Bất kỳ mô hình có điều kiện $q(\cdot \mid x_{<i})$ nào cũng có thể điều khiển quá trình thu hẹp khoảng, miễn là bộ mã hóa và bộ giải mã tính ra cùng xác suất ký hiệu kế tiếp khớp từng bit một ở độ chính xác hữu hạn. Ghép một mô hình ngôn ngữ tự hồi quy với một bộ mã hóa số học, ta thu được một bộ nén không mất mát: khi dùng chung bộ tách token, mô hình và bộ mã hóa, mọi tài liệu đều nén được về tổng lượng tin bất ngờ của nó dưới mô hình cộng tối đa hai bit. (Một định dạng tệp thực tế sẽ cộng thêm chi phí đóng khung nhỏ, và nếu bản thân mô hình được cố định trước thì cả hai phía đều phải sở hữu sẵn mô hình đó.)

<!--en:4008e618-->
Mô hình đơn giản nhất học trực tiếp trong lúc chạy là mô hình đếm. Một *mô hình thích nghi bậc $m$* dự đoán từng ký tự từ $m$ ký tự đứng ngay trước nó, tức *ngữ cảnh* $s$, bằng công thức

<!--en:e394b247-->
trong đó $c(s, x)$ đếm số lần $x$ xuất hiện theo sau $s$ tính đến thời điểm hiện tại, $c(s) = \sum_x c(s, x)$ là tổng số lượt đếm của ngữ cảnh $s$ và $k$ là kích thước bảng chữ cái. Cộng thêm $\tfrac12$ vào mọi số đếm đảm bảo không có ký tự nào nhận xác suất bằng 0 (điều sẽ tiêu tốn vô hạn bit). Điểm mấu chốt là mô hình cập nhật số đếm *sau* khi mã hóa từng ký tự. Vì bộ giải mã thực hiện đúng các cập nhật tương tự trên những ký tự mà nó đã khôi phục, bộ mã hóa và bộ giải mã luôn vận hành đồng bộ và không bao giờ cần truyền bất kỳ tham số mô hình nào.

<!--en:2bab3136-->
Ta hãy kiểm nghiệm bộ nén này trên cuốn *The Time Machine*. Ô mã đầu tiên tải xuống và làm sạch văn bản về chữ cái thường cùng dấu cách, sau đó định nghĩa hàm tính độ dài mã thích nghi theo đơn vị bit trên mỗi ký tự.

<!--en:aed24899-->
Tiếp theo, chúng ta đánh giá các ngữ cảnh có độ dài từ không đến bốn và so sánh chúng với `zlib` ở mức nén cao nhất. Ngữ cảnh dài hơn sẽ dự đoán tốt hơn một khi bảng đếm đã đủ dày, nhưng đồng thời cũng có số lượng mục đếm cần học lớn hơn rất nhiều; kết quả đầu ra cho thấy điểm đảo chiều của sự đánh đổi đó.

<!--en:a03802d4-->
Bổ sung ngữ cảnh giúp giảm độ dài mã từ $4.08$ bit trên mỗi ký tự khi không có ngữ cảnh xuống còn $2.55$ bit trên mỗi ký tự với ngữ cảnh ba ký tự, vượt qua mức $2.84$ của `zlib`. Tuy nhiên, thêm ký tự thứ tư lại làm đảo ngược lợi ích: mô hình bậc $4$ tăng ngược lên $2.78$ bit trên mỗi ký tự. Phần lớn trong số $27^4 \approx 530{,}000$ ngữ cảnh khả dĩ xuất hiện quá hiếm trong cuốn tiểu thuyết để mô hình kịp học xác suất ký tự kế tiếp của chúng, và từng bit phụ trội tiêu tốn trong giai đoạn khởi động các bộ đếm đó đều đi thẳng vào kích thước tệp nén.

<!--en:3ac9df46-->
Ngược lại, khi hoàn toàn không dùng ngữ cảnh thì có rất ít thứ phải học. Dòng kết quả đầu tiên báo cáo entropy của tần suất chữ cái thực nghiệm trong tiểu thuyết là $4.078$ bit trên mỗi ký tự; đây là tốc độ bit mà một bộ mã hóa phi ngữ cảnh đạt được nếu biết trước các tần suất ấy. Mô hình bậc $0$ xuất phát từ con số không, và dòng cuối cùng đo chính xác chi phí để học các tần suất đó: chỉ $0.0011$ bit trên mỗi ký tự, hay $183$ bit trên toàn bộ cuốn sách. Học $26$ tần suất chữ cái thì rất rẻ; học nửa triệu ngữ cảnh thì không hề rẻ. (Chúng ta sẽ quay lại các cột nat và perplexity trong :numref:`subsec_mdl-perplexity`.)

<!--en:a0cf9fba-->
Mô hình thích nghi tránh được việc gửi tham số nhưng phải trả giá bằng khả năng dự đoán kém ở phần đầu tệp trong lúc đang học. Mô hình tiền huấn luyện chọn hướng đánh đổi ngược lại: nó nén tốt mọi tệp ngay từ byte đầu tiên, miễn là bộ trọng số của nó đã được chia sẻ sẵn một lần. :citet:`Deletang.Ruoss.Duquenne.ea.2023` minh họa sự đánh đổi này bằng một mô hình ngôn ngữ 70 tỷ tham số. Khi điều khiển bộ mã hóa số học bằng xác suất token kế tiếp của mô hình, các mảnh ảnh ImageNet được nén xuống còn $43.4\%$ kích thước thô (so với $58.5\%$ của PNG) và âm thanh LibriSpeech xuống còn $16.4\%$ (so với $30.3\%$ của FLAC). Những con số đó chưa tính bản thân mô hình: với hai byte cho mỗi tham số, bộ trọng số chiếm tới $140$ GB so với $1$ GB của mỗi tập dữ liệu, và một khi tính gộp cả kích thước mô hình thì nó không còn vượt qua các bộ mã hóa tiêu chuẩn nữa.

<!--en:ee707b01-->
### Độ dài mô tả tối thiểu

<!--en:a2db1bd7-->
Trong thí nghiệm với *The Time Machine*, mỗi mô hình thích nghi đều phải trả chi phí học các số đếm ngay trong quá trình mã hóa. Nếu bỏ khoản phí đó đi, thứ hạng sẽ đảo ngược hoàn toàn: nếu trước tiên ta thu thập số đếm trên toàn bộ cuốn tiểu thuyết rồi mới chấm điểm lại chính cuốn tiểu thuyết đó bằng các số đếm ấy, bậc $4$ thắng bậc $3$, bậc $5$ thắng bậc $4$, cứ thế tiếp tục, bởi bảng tra cứu lớn hơn có thể đơn giản ghi nhớ văn bản (Bài tập :exref:`ex_mdl-information-theory-adaptive-compression`). Nếu chỉ đánh giá dựa trên mức độ khớp dữ liệu sau khi đã nhìn thấy toàn bộ dữ liệu, mô hình phức tạp hơn không bao giờ thua. Thế nhưng bên nhận chưa có sẵn mô hình bắt buộc phải được gửi bản mô tả mô hình trước tiên. Nguyên lý *độ dài mô tả tối thiểu* (MDL) giải quyết mâu thuẫn này bằng cách chọn mô hình $\mathcal{M}$ cực tiểu hóa tổng độ dài mã của cả mô hình lẫn dữ liệu:

<!--en:024a6e2e-->
trong đó $L(\mathcal{M})$ là số bit cần thiết để chỉ định mô hình và $L(\mathcal{D}\mid\mathcal{M})$ là mất mát log của dữ liệu $\mathcal{D}$ dưới mô hình đó, cũng chính là độ dài mã tính theo bit theo các tiểu mục trước. Theo MDL, một mô hình tinh vi hơn chỉ được ưu tiên nếu số bit nó tiết kiệm được trên dữ liệu lớn hơn số bit tiêu tốn để mô tả nó. Theo nghĩa này, MDL chính là dao cạo Occam được lượng hóa bằng bit. Hơn nữa, khi mô tả mô hình xuất phát từ một phân phối tiên nghiệm qua $L(\mathcal{M}) = -\log_2 P(\mathcal{M})$, việc cực tiểu hóa tổng trên tương đương với cực tiểu hóa âm log tiên nghiệm trừ đi log hợp lý, nên MDL trùng khớp với ước lượng hậu nghiệm cực đại (:numref:`subsec_mdl-map`).

<!--en:766e626a-->
Một ví dụ tung đồng xu đơn giản sẽ làm rõ cả hai số hạng này. Giả sử $n = 1{,}000$ lần tung cho ra $600$ mặt ngửa. Giả thuyết đồng xu cân bằng $\mathcal{M}_0$ không có tham số nào cần truyền và mã hóa mỗi lần tung bằng $1$ bit, cho $L(\mathcal{D} \mid \mathcal{M}_0) = 1{,}000$ bit. Giả thuyết đồng xu lệch $\mathcal{M}_1$ trước hết phải truyền độ lệch $\theta$, đòi hỏi phải chọn một độ chính xác hữu hạn. Vì tỷ lệ mẫu của mặt ngửa trong $n$ lần tung dao động ở cỡ $1/\sqrt{n}$, việc gửi các chữ số của $\theta$ mịn hơn $1/\sqrt{n}$ chỉ gây lãng phí bit để mô tả nhiễu lấy mẫu (Bài tập :exref:`ex_mdl-information-theory-two-part-coin`). Một lưới có bước chia $1/\sqrt{n}$ trên $(0, 1)$ gồm $\sqrt{n}$ điểm, nên chỉ định điểm lưới gần nhất tiêu tốn $L(\mathcal{M}_1) = \log_2 \sqrt{n} = \tfrac12 \log_2 1{,}000 \approx 5$ bit. Khi đã biết $\theta$, dữ liệu cần $L(\mathcal{D} \mid \mathcal{M}_1) \approx 1{,}000\, H_2(0.6, 0.4) = 971$ bit, cho tổng cộng $976 < 1{,}000$ bit. Vì vậy MDL chọn đồng xu lệch: bỏ ra $5$ bit cho tham số giúp tiết kiệm $29$ bit trên dữ liệu. Nếu ta chỉ quan sát được $520$ mặt ngửa, phần tiết kiệm trên dữ liệu chỉ là $1.2$ bit, nhỏ hơn chi phí tham số $5$ bit, và MDL sẽ giữ lại giả thuyết đồng xu cân bằng. Cách tính phí $\tfrac12 \log_2 n$ bit cho mỗi tham số thực theo kiểu này được gọi là *tiêu chuẩn thông tin Bayes*.

<!--en:62628466-->
Thực ra, thí nghiệm trên *The Time Machine* của chúng ta đã ngầm áp dụng MDL. Độ dài mã thích nghi là một bản mô tả đầy đủ và hợp lệ của dữ liệu, trong đó chi phí học mô hình được gộp thẳng vào luồng bit. Đối với mô hình bậc $0$, chi phí học này rất nhỏ: tính phí $\tfrac12 \log_2 n \approx 8.7$ bit cho mỗi tần suất trong $26$ tần suất chữ cái tự do sẽ dự đoán khoảng $226$ bit, khá gần với con số $183$ bit quan sát được trên thực tế (tiêu chuẩn này chỉ giữ lại số hạng tiệm cận bậc cao nhất). Đối với mô hình bậc $4$, việc học một phân phối riêng cho từng ngữ cảnh xuất hiện tốn nhiều bit hơn lượng tiết kiệm được nhờ ký tự ngữ cảnh thứ tư, nên độ dài mã thích nghi tự động nghiêng về bậc $3$.

<!--en:df77b7eb-->
Lưu ý rằng cách đếm số tham số ngây thơ sẽ dẫn tới kết quả sai lệch nghiêm trọng ở đây. Về mặt hình thức, mô hình bậc $4$ có $27^4 \cdot 26 \approx 14$ triệu tần suất tự do; với mức $8.7$ bit cho mỗi tham số, tiêu chuẩn thông tin Bayes sẽ áp mức phạt lên tới $120$ triệu bit cho một cuốn tiểu thuyết vốn chỉ tốn $1.4$ triệu bit khi chưa nén ở mức tám bit mỗi ký tự. Các công thức tiệm cận dựa trên đếm tham số giả định lượng dữ liệu lớn hơn số tham số rất nhiều. Trong thực tế, phần lớn các ngữ cảnh bốn ký tự đó không bao giờ xuất hiện và mã thích nghi không tính phí cho chúng. Bất cứ khi nào mô hình có nhiều tham số hơn dữ liệu, bao gồm các mạng nơ-ron hiện đại, độ dài mã thích nghi mới là độ dài mô tả còn giữ được ý nghĩa.

<!--en:10ecbb25-->
## Tốc độ entropy và chuỗi điển hình

<!--en:f8fc4d86-->
Cho đến nay, chúng ta luôn coi mô hình là đã cho trước và đo độ dài mã của nó. Giờ ta lật ngược câu hỏi: đối với một nguồn có nhớ, mã của mô hình *tốt nhất có thể* sẽ ngắn đến mức nào?

<!--en:07d8aed1-->
### Tốc độ entropy

<!--en:b2290da5-->
Đối với các ký hiệu độc lập, ngưỡng sàn nén cơ bản là entropy của từng ký hiệu đơn lẻ. Tuy nhiên, văn bản thực tế chứa đầy sự phụ thuộc: sau `q` là `u`, và sau `th` là `e` hoặc `a` thường xuyên hơn nhiều so với `z`. Để phân tích các nguồn có nhớ, giả sử chuỗi $X_1, X_2, \ldots$ là *dừng*, nghĩa là phân phối đồng thời của bất kỳ khối ký hiệu nào cũng không đổi khi dịch chuyển theo thời gian.

<!--en:3470695a-->
Chúng ta sử dụng entropy đồng thời và entropy có điều kiện đã giới thiệu trong :numref:`subsec_mdl-joint-conditional-entropy`. Trong phần còn lại của mục này, $H$ ký hiệu entropy tính bằng bit cho các biến ngẫu nhiên, còn $H_2(p_1, \ldots, p_k)$ tiếp tục ký hiệu entropy nhị phân của một vector xác suất tường minh. Entropy đồng thời $H(X_1, \ldots, X_n)$ xem toàn bộ khối $n$ ký hiệu như một biến ngẫu nhiên duy nhất, trong khi entropy có điều kiện $H(X_n \mid X_{<n}) = \mathbb{E}\big[-\log_2 p(X_n \mid X_{<n})\big]$ đo mất mát log kỳ vọng của bộ dự đoán ký hiệu kế tiếp tốt nhất có thể, tức chính nguồn thực. Áp dụng lặp lại quy tắc dây chuyền $H(X, Y) = H(X) + H(Y \mid X)$ sẽ tách entropy khối thành tổng các entropy có điều kiện, $H(X_1, \ldots, X_n) = \sum_{i=1}^n H(X_i \mid X_{<i})$. *Tốc độ entropy* của nguồn là giới hạn của entropy có điều kiện, hoặc tương đương là giới hạn của entropy trên mỗi ký hiệu của các khối dài:

<!--en:26d85e27-->
Vì entropy khối là tổng của $n$ entropy có điều kiện, biểu thức thứ nhất chính là trung bình tích lũy của các số hạng mà giới hạn của chúng xuất hiện ở biểu thức thứ hai. Với mọi nguồn dừng, cả hai giới hạn đều tồn tại và trùng nhau, đồng thời $\tfrac1n H(X_1, \ldots, X_n)$ giảm đơn điệu về $H_{\textrm{rate}}$ :cite:`Cover.Thomas.1999`; ta công nhận các kết quả này. Trực giác ở đây rất rõ ràng: việc lấy điều kiện không bao giờ làm tăng entropy (:numref:`sec_mdl-information_theory`), nên mỗi ký hiệu ngữ cảnh bổ sung chỉ có thể làm giảm độ bất định của ký hiệu kế tiếp, và trung bình tích lũy của một dãy không tăng thì bản thân nó cũng không tăng. Khi các ký hiệu độc lập và cùng phân phối, cả hai giới hạn lập tức rút gọn về $H(X_1)$.

<!--en:110a8af0-->
Một chuỗi Markov hai trạng thái cho thấy tính có nhớ hạ thấp ngưỡng sàn mạnh mẽ đến mức nào. Giả sử chuỗi phát ra `a` hoặc `b`, giữ nguyên ký hiệu hiện tại với xác suất $0.9$ và chuyển đổi với xác suất $0.1$. Do tính đối xứng, cả hai ký hiệu xuất hiện với tần suất ngang nhau, nên một ký hiệu đơn lẻ xét tách biệt có entropy $H(X_1) = 1$ bit. Tuy nhiên, khi biết ký hiệu ngay trước đó, ký hiệu kế tiếp hoạt động như một đồng xu lệch với xác suất đổi trạng thái là $0.1$, nên $H(X_n \mid X_{n-1}) = H_2(0.9, 0.1) = 0.47$ bit, và nhìn lùi xa hơn về trước cũng không mang lại thêm thông tin mới. Riêng bộ nhớ đã cắt giảm ngưỡng sàn cơ bản từ $1$ bit mỗi ký hiệu xuống còn $0.47$ (Bài tập :exref:`ex_mdl-coding-compression-markov-entropy-rate` phân tích chuỗi hai trạng thái bất đối xứng tổng quát).

<!--en:40b24564-->
Đối với bất kỳ nguồn dừng nào, không một mã giải mã duy nhất nào có thể đạt trung bình ít hơn $H_{\textrm{rate}}$ bit trên mỗi ký hiệu. Thật vậy, mọi mã cho các khối gồm $n$ ký hiệu đều là một mã ký hiệu trên bảng chữ cái gồm các khối $n$ ký hiệu; theo cận entropy (được mở rộng cho các mã giải mã duy nhất thông qua định lý McMillan), nó phải tiêu tốn ít nhất $H(X_1, \ldots, X_n)$ bit cho mỗi khối, và tính đơn điệu đảm bảo $H(X_1, \ldots, X_n) \geq n H_{\textrm{rate}}$.

<!--en:43464c11-->
Quan trọng không kém, ngưỡng sàn này hoàn toàn có thể đạt tới. Một bộ mã hóa số học chạy theo các xác suất có điều kiện thực của nguồn sẽ tiêu tốn ít hơn ngặt so với lượng tin bất ngờ của thông điệp cộng thêm hai bit theo :eqref:`eq_mdl-arith-bound`. Vì lượng tin bất ngờ kỳ vọng của một khối $n$ ký hiệu dưới chính phân phối của nó là $H(X_1, \ldots, X_n)$, bộ mã hóa đạt trung bình nhỏ hơn $\tfrac1n H(X_1, \ldots, X_n) + \tfrac2n$ bit mỗi ký hiệu, hội tụ về $H_{\textrm{rate}}$ khi $n$ tăng lên.

<!--en:185fc9ad-->
Trong một thí nghiệm kinh điển, Shannon yêu cầu người tham gia đoán chữ cái tiếp theo của văn bản tiếng Anh in sẵn và kết luận rằng tốc độ entropy của tiếng Anh nằm trong khoảng từ $0.6$ đến $1.3$ bit trên mỗi ký tự :cite:`Shannon.1951`, thấp hơn rất nhiều so với mức $\log_2 27 = 4.75$ bit cần thiết cho các chữ cái và dấu cách ngẫu nhiên đều. Lưu ý rằng bất kỳ bộ nén hoạt động thực tế nào cũng thiết lập một cận *trên* cho tốc độ entropy: mức $2.55$ bit mỗi ký tự của mô hình đếm bậc $3$ là một cận trên như vậy, trong khi không bộ nén nào có thể chứng minh được cận dưới. Quay lại phần mở đầu chương, một mô hình ngôn ngữ có mất mát $1.2$ nat mỗi ký tự sẽ đạt $1.73$ bit mỗi ký tự, thấp hơn nhiều so với mức $2.55$ của mô hình đếm, nhưng vẫn cao hơn ngưỡng trên trong khoảng ước lượng của Shannon.

<!--en:15c6674d-->
Những cận trên tốt nhất hiện nay đến từ các mô hình ngôn ngữ lớn. Khi điều khiển bộ mã hóa số học, mô hình của :citet:`Deletang.Ruoss.Duquenne.ea.2023` nén văn bản Wikipedia xuống dưới một bit trên mỗi byte, nằm bên trong khoảng của Shannon. Tuy nhiên cần lưu ý ba điểm trước khi coi đây là tốc độ entropy của tiếng Anh: kích thước của bản thân mô hình chưa được tính vào, một phần văn bản kiểm tra có thể đã xuất hiện trong dữ liệu huấn luyện và một byte mã đánh dấu Wikipedia không phải là một ký hiệu trong bảng chữ cái $27$ ký tự của Shannon. Tốc độ thực sự nằm ở đâu bên dưới các cận này thì đến nay vẫn chưa ai biết.

<!--en:58e85772-->
### Chuỗi điển hình

<!--en:294b934f-->
Cho đến giờ chúng ta mới chặn độ dài mã *trung bình*. Vậy một thông điệp dài đơn lẻ trông như thế nào, và thực sự có bao nhiêu thông điệp có khả năng xuất hiện cao? Trả lời câu hỏi này sẽ soi sáng entropy từ một góc nhìn thứ hai: như số mũ đếm kích thước tập các thông điệp dễ xảy ra. Không có nội dung nào ở các mục còn lại phụ thuộc vào tiểu mục này, nên bạn có thể bỏ qua trong lần đọc đầu tiên. Để các con số cụ thể, ta xét các ký hiệu nhị phân độc lập nhận giá trị $1$ với xác suất $0.3$ trong các thông điệp có độ dài $n = 200$.

<!--en:20a6fea0-->
Thông điệp đơn lẻ có xác suất cao nhất là chuỗi toàn số không, với xác suất $0.7^{200} = 2^{-103}$. Một thông điệp chứa $60$ số một, tức số lượng kỳ vọng, có xác suất $0.3^{60}\, 0.7^{140} = 2^{-176.3}$, đúng bằng $2^{-nH}$ với $H = H_2(0.3, 0.7) = 0.881$ bit; có $\binom{200}{60} = 2^{172.2}$ thông điệp như vậy. Trong khi đó, tổng số chuỗi đạt đỉnh tại $100$ số một với $2^{195.9}$ chuỗi, nhưng mỗi chuỗi chỉ có xác suất $2^{-225}$, nên tất cả chúng gộp lại chỉ mang $2^{-29}$ tổng khối lượng xác suất. Hầu hết các thông điệp đều khó xảy ra, còn thông điệp dễ xảy ra nhất lại không mang tính đại diện.

<!--en:63c5375f-->
Ta viết $x_{1:n}$ cho chuỗi $x_1, \ldots, x_n$. Vì các ký hiệu độc lập với nhau, lượng tin bất ngờ trên mỗi ký hiệu là trung bình mẫu của các biến ngẫu nhiên độc lập cùng phân phối, mỗi biến có kỳ vọng $H = H_2(P)$. Theo luật số lớn, trung bình mẫu đó hội tụ theo xác suất về kỳ vọng của nó:

<!--en:eae91cc4-->
Do đó, với mọi dung sai cố định $\delta > 0$, một thông điệp dài sẽ có lượng tin bất ngờ sai khác không quá $n\delta$ so với $nH$ bit với xác suất tiến tới một. Hiện tượng này là *tính chất phân hoạch đều tiệm cận* (AEP), và các thông điệp mà nó bao hàm tạo thành *tập điển hình* tại dung sai $\delta$:

<!--en:0b29f1d0-->
**Mệnh đề (AEP).** *Giả sử $X_1, \ldots, X_n$ là các mẫu độc lập rút từ phân phối $P$ trên một bảng chữ cái hữu hạn có entropy nhị phân $H$, và cho $\delta > 0$. Khi đó: (i) $P(A_\delta) \to 1$ khi $n \to \infty$; (ii) mọi $x_{1:n} \in A_\delta$ thỏa mãn $2^{-n(H+\delta)} < P(x_{1:n}) < 2^{-n(H-\delta)}$; và (iii) $|A_\delta| \leq 2^{n(H+\delta)}$, đồng thời $|A_\delta| \geq (1-\eta)\,2^{n(H-\delta)}$ bất cứ khi nào $P(A_\delta) \geq 1-\eta$.*

<!--en:ab5df52d-->
**Chứng minh.** Phần (i) suy ra trực tiếp từ :eqref:`eq_mdl-aep`, còn phần (ii) chỉ đơn giản lấy lũy thừa bất đẳng thức định nghĩa của $A_\delta$. Với phần (iii), lấy tổng các cận trong (ii) trên mọi phần tử của $A_\delta$ cho ta $1 \geq P(A_\delta) > |A_\delta|\, 2^{-n(H+\delta)}$ và $1 - \eta \leq P(A_\delta) < |A_\delta|\, 2^{-n(H-\delta)}$, từ đó suy ra trực tiếp cả hai cận kích thước. $\blacksquare$

<!--en:59f217fc-->
Như vậy, xét trên thang hàm mũ, hầu như toàn bộ khối lượng xác suất tập trung vào xấp xỉ $2^{nH}$ chuỗi điển hình, mỗi chuỗi xuất hiện với xác suất xấp xỉ $2^{-nH}$. Hãy nhớ rằng chữ "xấp xỉ" ở đây ẩn chứa một thừa số $2^{\pm n\delta}$, vốn rất đáng kể ở độ dài hữu hạn: với $n = 200$ và $\delta = 0.1$, độ co giãn đó là $2^{20}$.

<!--en:76eec4c5-->
AEP dẫn thẳng tới định lý mã hóa nguồn của Shannon :cite:`Shannon.1948,Cover.Thomas.1999`. Để nén, ta gán cho mỗi chuỗi thuộc $A_\delta$ một chỉ số độ dài cố định gồm $\lceil n(H+\delta) \rceil$ bit và báo lỗi trên mọi thông điệp không điển hình. Số bit tiêu tốn trên mỗi ký hiệu nguồn được gọi là *tốc độ* của mã; ở đây tốc độ là $H + \delta$ (sai khác không quá phần làm tròn) và xác suất thất bại $P(A_\delta^c) \to 0$. Vì có thể chọn $\delta > 0$ nhỏ tùy ý, mọi tốc độ lớn hơn $H$ đều đạt được. (Việc gắn thêm một bit cờ ở đầu và quay về bản sao không nén cho các thông điệp không điển hình sẽ biến mã này thành không mất mát hoàn toàn với cùng tốc độ tiệm cận.) Ngược lại, bất kỳ mã độ dài cố định nào có tốc độ $R < H$ chỉ có $2^{nR}$ từ mã, nên chỉ biểu diễn được một tập $B$ gồm tối đa $2^{nR}$ thông điệp. Chọn $\delta < H - R$, ta thu được

<!--en:49e4c855-->
Như vậy mọi mã độ dài cố định hoạt động ở tốc độ thấp hơn $H$ đều thất bại với xác suất tiến tới một. Định lý tương tự vẫn đúng cho các nguồn dừng ergodic khi thay $H$ bằng $H_{\textrm{rate}}$, một mở rộng mà ta công nhận không chứng minh :cite:`Cover.Thomas.1999`.

<!--en:e4a77ede-->
Đối với nguồn Bernoulli đang xét, ta có thể đếm tập điển hình một cách *chính xác*, vì mọi thông điệp có cùng số lượng $j$ bit một đều có cùng xác suất. Ô mã dưới đây gom nhóm toàn bộ $2^{200}$ chuỗi nhị phân theo $j$, tính tổng số lượng và xác suất của các nhóm thỏa mãn điều kiện điển hình tại $\delta = 0.1$, rồi so sánh kích thước thu được với mốc chuẩn $2^{nH} = 2^{176.3}$.

<!--en:09a50fc0-->
Có $2^{188.8}$ chuỗi điển hình, tức những chuỗi chứa từ $44$ đến $76$ bit một; chúng chỉ chiếm tỷ lệ một phần $2^{11}$ trong tổng số chuỗi nhị phân nhưng gộp lại mang xác suất tới $0.989$. Số lượng của chúng vượt $2^{nH}$ hàng nghìn lần vì $\delta = 0.1$ chấp nhận cả các chuỗi có tới $76$ bit một, vốn đông đảo hơn nhiều so với các chuỗi quanh mốc $60$; dẫu vậy, kích thước này vẫn nằm gọn trong hai cận của mệnh đề là $0.989 \cdot 2^{156.3}$ và $2^{196.3}$. Ta hãy vẽ đồ thị cả xác suất lẫn tỷ phần số chuỗi theo hàm của $j$ để thấy chúng tách biệt rõ rệt như thế nào.

<!--en:9416aadf-->
Hai đường cong đạt đỉnh cách xa nhau. Khối lượng xác suất đạt đỉnh tại $j = 60$, nơi các chuỗi chỉ chiếm tỷ phần $2^{-28}$ trong mọi khả năng; số lượng chuỗi đạt đỉnh tại $j = 100$, nơi xác suất gộp của chúng chỉ vỏn vẹn $2^{-29}$. Chuỗi đơn lẻ có xác suất lớn nhất ($j = 0$, toàn số không) có xác suất $2^{-103}$ và nằm tụt hẳn ra ngoài biểu đồ. Các chuỗi điển hình không phải là những chuỗi có xác suất cao nhất mà cũng chẳng phải những chuỗi đông đảo nhất; chúng cư trú trong dải hẹp nơi tích giữa số lượng chuỗi và xác suất từng chuỗi đạt cực đại.

<!--en:d41f6833-->
Tập điển hình là công cụ đắc lực để chứng minh định lý, dù lại là một bộ mã hóa thực tế vụng về. Đánh chỉ số trực tiếp tập này tốn $189$ bit cho mọi chuỗi điển hình, cao hơn $13$ bit so với $nH = 176.3$, và thất bại trên khoảng một trong mỗi một trăm thông điệp. Ngược lại, mã hóa số học với mô hình thực hoàn toàn không mất mát và chỉ tốn trung bình dưới $nH + 2 = 178.3$ bit theo :eqref:`eq_mdl-arith-bound`. Điều tập điển hình mang lại cho chúng ta là trực giác hình học: một thông điệp dài hầu như chắc chắn phản ánh đúng thành phần thực của nguồn, và có xấp xỉ $2^{nH}$ thông điệp cùng chia sẻ thành phần đó.

<!--en:3d4f72a2-->
## Perplexity

<!--en:afae362e-->
Trong thực tế, các mô hình ngôn ngữ hiếm khi báo cáo hiệu năng dưới dạng kích thước tệp nén. Thay vào đó, chúng báo cáo một con số duy nhất trên văn bản giữ lại là *perplexity*, thực chất chỉ là độ dài mã trong mục này được biểu diễn ở một đơn vị khác.

<!--en:85ed9a5a-->
### Perplexity dưới góc nhìn hệ số rẽ nhánh

<!--en:a9e52b6f-->
Cho một văn bản gồm $n$ token và một mô hình gán xác suất token kế tiếp $q(\cdot \mid x_{<i})$, mất mát log trung bình trên mỗi token tính theo nat và hàm mũ của nó, tức *perplexity* :cite:`Jelinek.Mercer.Bahl.ea.1977`, được định nghĩa là

<!--en:74789041-->
Khi viết không kèm đối số phân phối, $\textrm{CE}$ ký hiệu mất mát thực nghiệm của mô hình trên văn bản cụ thể này; kỳ vọng của nó trên các văn bản sinh từ nguồn chính là entropy chéo giữa nguồn và mô hình. Biểu thức thứ hai cho thấy perplexity là nghịch đảo trung bình nhân của các xác suất được gán cho những token quan sát được. Như đã giới thiệu trong :numref:`subsec_perplexity`, perplexity có cách diễn giải trực tiếp như một *hệ số rẽ nhánh hiệu dụng*: một mô hình trải đều xác suất trên $k$ token ở mọi bước sẽ có perplexity bằng $k$, trong khi bộ dự đoán hoàn hảo trên một chuỗi tất định có perplexity bằng $1$.

<!--en:360635d7-->
Các kết quả trên *The Time Machine* trong :numref:`subsec_mdl-lm-compressor` làm rõ ý nghĩa này trên văn bản cấp độ ký tự. Một mô hình hoàn toàn không có thông tin sẽ đoán đều giữa tất cả $27$ ký hiệu, cho perplexity bằng $27$. Chỉ riêng việc học tần suất chữ cái đã cắt giảm perplexity xuống $16.91$ (xấp xỉ $17$ lựa chọn đồng khả năng cho mỗi ký tự), và sử dụng ba ký tự ngữ cảnh kéo con số này xuống còn $5.84$: tính trung bình, mức độ bất định của mô hình về ký tự kế tiếp chỉ tương đương mức độ bất định của bạn khi gieo một con xúc xắc sáu mặt. Lưu ý rằng mã lệnh của chúng ta tính perplexity bằng $2$ lũy thừa số bit trên mỗi ký tự, trong khi :eqref:`eq_mdl-perplexity-def` dùng $e$ lũy thừa số nat trên mỗi ký tự; cả hai đều cho cùng một kết quả vì $\textrm{PPL} = b^{\textrm{CE}_b}$ với mọi cơ số logarit $b$ (Bài tập :exref:`ex_mdl-information-theory-show-that-perplexity-does`).

<!--en:fd31f853-->
### Ngưỡng sàn perplexity

<!--en:8315cbe8-->
Cũng giống như độ dài mã không thể giảm xuống dưới tốc độ entropy, perplexity có một ngưỡng sàn cơ bản: đối với nguồn dừng, perplexity kỳ vọng tối thiểu bằng $2^{H_{\textrm{rate}}}$. Vì $\textrm{CE}$ được đo bằng nat trong khi $H_{\textrm{rate}}$ ở :eqref:`eq_mdl-entropy_rate` được đo bằng bit, thừa số $\ln 2$ dùng để quy đổi giữa hai đơn vị.

<!--en:d2952965-->
**Mệnh đề (ngưỡng sàn perplexity).** *Giả sử $X_1, \ldots, X_n$ được rút từ một nguồn dừng, $q$ là mô hình bất kỳ, còn $\textrm{CE}$ và $\textrm{PPL}$ là mất mát thực nghiệm và perplexity theo :eqref:`eq_mdl-perplexity-def` trên văn bản này dưới mô hình $q$. Khi đó*

<!--en:66160501-->
**Chứng minh.** Cố định một tiền tố $x_{<i}$ bất kỳ. Mất mát token kế tiếp kỳ vọng của mô hình khi biết $x_{<i}$ là entropy chéo giữa phân phối có điều kiện thực $p(\cdot \mid x_{<i})$ và $q(\cdot \mid x_{<i})$, mà theo bất đẳng thức Gibbs thì đại lượng này lớn hơn hoặc bằng entropy có điều kiện của nguồn. Lấy trung bình qua các tiền tố cho $\mathbb{E}[-\log q(X_i \mid X_{<i})] \geq \mathbb{E}[-\log p(X_i \mid
X_{<i})]$. Vì log xác suất của cả chuỗi phân rã thành $\log p(x_{1:n}) = \sum_i \log p(x_i \mid x_{<i})$, lấy tổng theo $i$ rồi chia cho $n$ sẽ dẫn tới $\mathbb{E}[\textrm{CE}] \geq \tfrac{\ln 2}{n} H(X_1, \ldots, X_n) \geq
H_{\textrm{rate}} \ln 2$, trong đó bất đẳng thức thứ hai suy ra từ tính giảm đơn điệu của entropy khối trên mỗi ký hiệu. Cuối cùng, vì $e^x$ là hàm lồi, bất đẳng thức Jensen cho $\mathbb{E}[e^{\textrm{CE}}] \geq e^{\mathbb{E}[\textrm{CE}]}
\geq 2^{H_{\textrm{rate}}}$. $\blacksquare$

<!--en:57618e65-->
Nói ngắn gọn, xét trung bình không mô hình nào có thể đạt perplexity thấp hơn mức mà tính ngẫu nhiên nội tại của nguồn cho phép. Để hình dung quy mô, giả sử một văn bản có tốc độ entropy là một bit trên mỗi ký tự, một giá trị nằm trong khoảng ước lượng của Shannon cho tiếng Anh. Khi đó không một mô hình cấp độ ký tự nào có thể vượt qua ngưỡng perplexity kỳ vọng bằng $2$, tức tương đương một lần tung đồng xu cân bằng cho mỗi chữ cái, và mức $5.84$ của mô hình đếm bậc $3$ vẫn còn nằm cao hơn rất xa so với ngưỡng sàn. Đối với văn bản thực, ngưỡng sàn này cũng bất định như chính tốc độ entropy mà ta chỉ biết thông qua các cận trên.

<!--en:278754d0-->
Cần đặc biệt lưu ý rằng mệnh đề trên chặn *kỳ vọng*; perplexity của một văn bản ngắn đơn lẻ hoàn toàn có thể tụt xuống dưới ngưỡng sàn. Hãy xét lại nguồn phát ký tự `a` với xác suất $0.9$, có ngưỡng sàn là $2^H = 1.38$. Ngay cả dưới mô hình thực, một chuỗi mười ký hiệu vẫn có điểm thấp hơn $1.38$ bất cứ khi nào nó không chứa ký tự `b` nào, điều xảy ra với xác suất $0.9^{10} = 35\%$. Thậm chí với một văn bản dài sinh từ nguồn này, perplexity vẫn rơi xuống dưới $2^H$ trong gần một nửa số trường hợp, dù biên độ chênh lệch sẽ triệt tiêu dần khi độ dài tăng lên. Tổng quát hơn, với một nguồn ergodic chấm điểm dưới mô hình thực, perplexity của một văn bản dài đơn lẻ hội tụ về $2^{H_{\textrm{rate}}}$ khi $n \to \infty$, một kết quả ta công nhận.

<!--en:9b221863-->
### Perplexity giữa các bộ tách token

<!--en:d878f4b9-->
Vì perplexity được lấy trung bình trên mỗi token, giá trị của nó phụ thuộc trực tiếp vào bộ tách token, nên hai mô hình chỉ có thể được so sánh bằng perplexity thô khi dùng chung một bộ tách token. :numref:`subsec_bits-per-byte` minh họa cạm bẫy này trên ba bộ tách token và khắc phục bằng cách chia tổng lượng tin bất ngờ cho số byte của văn bản. Theo ngôn ngữ của mục này, cách khắc phục ấy đơn giản là quy đổi perplexity ngược trở lại thành độ dài mã trên mỗi đơn vị văn bản thô. Một văn bản gồm $n_{\textrm{char}}$ ký tự được tách thành $n_{\textrm{tok}}$ token có tổng độ dài mã là $n_{\textrm{tok}} \log_2 \textrm{PPL}$ bit, suy ra

<!--en:917b7ae8-->
trong đó mẫu số chỉ phụ thuộc vào bản thân văn bản. Khi mỗi ký tự chiếm đúng một byte, như trong văn bản 27 ký hiệu của chúng ta, số bit trên mỗi ký tự trùng khít với số bit trên mỗi byte được sử dụng trong phần chính của sách.

<!--en:ff43d975-->
Mọi đại lượng trong mục này, từ độ dài mã đến perplexity, đều dựa trên một yêu cầu sống còn: cả bộ mã hóa lẫn bộ giải mã đều phải tính được xác suất $q(x_i \mid x_{<i})$ của mô hình cho từng ký hiệu. Khi hai phân phối chỉ có thể tiếp cận thông qua các mẫu dữ liệu, chẳng hạn khi so sánh đầu ra của mô hình sinh với dữ liệu thực, không tồn tại mã nào như vậy. :numref:`sec_mdl-divergences-distances` và :numref:`sec_mdl-test-functions-transport` sẽ phát triển các phương pháp so sánh phân phối khi chúng ta chỉ có các mẫu dữ liệu trong tay.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:b533a5e5-->
Mất mát log của mô hình chính là kích thước tệp một khi ta ghép nó với bộ mã thích hợp. Mọi mã tiền tố theo từng ký hiệu đều phải làm tròn mỗi từ mã thành một số nguyên bit, đặt độ dài kỳ vọng tối ưu của nó nằm giữa $H_2(P)$ và $H_2(P) + 1$ bit. Mã hóa số học loại bỏ khoản phạt trên từng ký hiệu đó bằng cách chỉ làm tròn đúng một lần cho mỗi thông điệp: khi chạy theo bất kỳ mô hình ký hiệu kế tiếp nào, kể cả mô hình ngôn ngữ tự hồi quy, nó nén một chuỗi về tổng lượng tin bất ngờ cộng tối đa hai bit. Dưới một mô hình lệch $Q$, độ dài mã kỳ vọng là entropy chéo $\textrm{CE}_2(P, Q)$ và phân kỳ KL đo chi phí phụ trội do dùng $Q$ thay vì $P$. Trên cuốn *The Time Machine*, mô hình đếm thích nghi bậc $3$ nén văn bản xuống $2.55$ bit mỗi ký tự và vượt qua `zlib`, trong khi bậc $4$ cho kết quả kém hơn vì số bit tiêu tốn để học các ngữ cảnh hiếm lớn hơn phần tiết kiệm được nhờ ký tự bổ sung, qua đó minh họa nguyên lý độ dài mô tả tối thiểu. Đối với các nguồn dừng có nhớ, không một mã giải mã duy nhất nào đạt trung bình ít bit trên mỗi ký hiệu hơn tốc độ entropy $H_{\textrm{rate}}$. Cuối cùng, perplexity đơn giản là độ dài mã này lấy hàm mũ: nó đóng vai trò hệ số rẽ nhánh hiệu dụng, tuân theo cận dưới kỳ vọng $2^{H_{\textrm{rate}}}$ và chỉ có thể so sánh giữa các bộ tách token khác nhau sau khi quy đổi ngược về số bit trên mỗi ký tự hoặc số bit trên mỗi byte.

<!--en:2294243a-->
## Bài tập

<!--en:20e68d49-->
1. **Định lý McMillan.** Một bộ mã là giải mã duy nhất nếu mọi chuỗi ghép nối các từ mã chỉ phân tích được theo một cách duy nhất.
    1. Hãy chỉ ra rằng bộ mã $\{0, 01, 011\}$ là giải mã duy nhất nhưng không phải mã tiền tố, và kiểm tra rằng nó thỏa mãn bất đẳng thức Kraft.
    1. Hãy chứng minh rằng mọi mã giải mã duy nhất đều thỏa mãn bất đẳng thức Kraft :eqref:`eq_mdl-kraft`. Gợi ý: khai triển $\big(\sum_i 2^{-\ell_i}\big)^m$ thành tổng trên mọi chuỗi gồm $m$ từ mã của đại lượng $2^{-(\textrm{total length})}$, rồi gom nhóm các chuỗi theo tổng độ dài $L$, với $m \leq L \leq m \ell_{\max}$. Tính giải mã duy nhất cho phép tối đa $2^L$ chuỗi có tổng độ dài $L$, nên tổng trên không vượt quá $m \ell_{\max}$. Hãy lấy căn bậc $m$ rồi cho $m \to \infty$.
   :exlabel:`ex_mdl-coding-compression-mcmillan`

<!--en:87c2f9b7-->
1. **Mã Huffman.** Thuật toán Huffman :cite:`Huffman.1952` xây dựng mã tiền tố bằng cách lặp lại việc gộp hai ký hiệu có xác suất nhỏ nhất thành một ký hiệu mới có xác suất bằng tổng của chúng, rồi gán $0$ và $1$ cho hai phần tử trong mỗi lần gộp.
    1. Hãy chạy thuật toán trên $P = (0.6, 0.3, 0.1)$ và trên $(0.4, 0.3, 0.2, 0.1)$. Hãy báo cáo độ dài các từ mã và độ dài kỳ vọng của từng bộ mã bên cạnh mã Shannon và $H_2$.
    1. Hãy chứng minh rằng mã Huffman có độ dài kỳ vọng nhỏ nhất trong tất cả các mã tiền tố. Trước hết hãy chỉ ra rằng trong một mã tối ưu, $p_i > p_j$ kéo theo $\ell_i \leq \ell_j$, và hai từ mã dài nhất có cùng độ dài đồng thời có thể chọn làm hai nút anh em trên cây. Tiếp theo hãy chỉ ra rằng việc gộp hai ký hiệu có xác suất nhỏ nhất $i, j$ giúp giảm bài toán đi một ký hiệu với $\mathbb{E}[\ell] = \mathbb{E}[\ell'] + p_i + p_j$, trong đó $\ell'$ là độ dài của mã sau khi gộp. Hãy kết luận bằng quy nạp. Gợi ý: tráo đổi hai từ mã và so sánh độ dài kỳ vọng.
    1. Đối với nguồn phát ký hiệu `a` với xác suất $0.9$, hãy chỉ ra rằng mọi mã ký hiệu đều tốn ít nhất một bit cho mỗi ký hiệu. Sau đó hãy mã hóa *cặp* ký hiệu như một nguồn bốn ký hiệu bằng thuật toán Huffman và kiểm tra con số $0.645$ bit trên mỗi ký hiệu gốc đã nêu trong bài. Hãy thực hiện tương tự cho bộ ba ký hiệu. Phần dư so với entropy so sánh thế nào với cận $1/n$ trong từng trường hợp?
    1. Xét mã đoán tuyến tính có các độ dài $1, 2, \ldots, k-1, k-1$. Hãy sắp xếp các xác suất $p_1 \geq \cdots \geq p_k$ và chỉ ra rằng thuật toán Huffman có thể trả về đúng bộ độ dài này bất cứ khi nào $p_i \geq \sum_{j > i} p_j$ với mọi $i$, tức khi đó đoán tuyến tính là mã tiền tố tối ưu. Nguồn $(0.4, 0.3, 0.2, 0.1)$ vi phạm điều kiện trên. Đoán tuyến tính có còn tối ưu cho nguồn này không?
   :exlabel:`ex_mdl-coding-compression-huffman`

<!--en:8fbfa6d4-->
1. [code] **Mã hóa số học chính xác.** ● Quy trình thu hẹp khoảng trong :numref:`subsec_mdl-arithmetic-coding` lưu `lo` và `hi` dưới dạng số dấu phẩy động. Hãy sinh một thông điệp gồm $n = 1000$ ký hiệu, mỗi ký hiệu là `a` với xác suất $0.9$ và là `b` trong trường hợp ngược lại.
    1. Hãy chạy phép thu hẹp khoảng dấu phẩy động trên thông điệp này với mô hình $q(\texttt{a}) = 0.9$. Sau bao nhiêu ký hiệu thì `hi - lo` lần đầu tiên sai khác so với tích các xác suất quá $0.1\%$, và sau bao nhiêu ký hiệu thì nó bằng 0? Hãy liên hệ cả hai câu trả lời với phần định trị $53$ bit của số thực độ chính xác kép.
    1. Hãy lặp lại phép thu hẹp khoảng bằng phân số chính xác (`fractions.Fraction`). Hãy chọn một điểm trong khoảng cuối cùng giống như ô mã trong bài, viết bộ giải mã chạy lại mô hình để khôi phục thông điệp, rồi so sánh độ dài mã với lượng tin bất ngờ của thông điệp và với $n H_2(0.9, 0.1)$.
    1. Hãy mã hóa cùng thông điệp đó bằng mô hình lệch $q(\texttt{a}) = 0.7$. Hãy so sánh mức tăng độ dài mã với $n D_{\textrm{KL}}^{(2)}(P \| Q)$. Vì sao hai con số này lại khác nhau trên một thông điệp đơn lẻ?
   :exlabel:`ex_mdl-information-theory-exact-arithmetic-coding`

<!--en:79ac6bd0-->
1. [extended] **Nén bằng mô hình ngữ cảnh thích nghi.** ●● Hàm `adaptive_bits` trong bài là một độ dài mô tả hoàn chỉnh theo nghĩa của :eqref:`eq_mdl-mdl`, đã bao hàm chi phí học mô hình bên trong nó. Theo :eqref:`eq_mdl-arith-bound`, bộ mã hóa số học chạy theo các dự đoán của nó chỉ tốn thêm tối đa hai bit. :citet:`Blier.Ollivier.2018` sử dụng các mã tiền tuần tự như vậy để đo độ dài mô tả của mạng học sâu.
    1. Hãy mở rộng thí nghiệm trong bài cho $m = 0, 1, \ldots, 8$. Với mỗi $m$, hãy so sánh độ dài mã thích nghi với entropy chéo trên mỗi ký tự của mô hình bậc $m$ có bảng đếm thu thập từ toàn bộ văn bản, cũng như với `zlib`.
    1. Hãy giải thích vì sao độ dài mã thích nghi đạt cực tiểu theo $m$ trong khi entropy chéo của mô hình đã khớp trên toàn bộ dữ liệu lại tiếp tục giảm. MDL chọn bậc nào? Entropy chéo của mô hình đã khớp bỏ sót số hạng nào của :eqref:`eq_mdl-mdl`?
    1. Hãy thiết kế một mô hình thích nghi kết hợp ngữ cảnh ở nhiều bậc, chẳng hạn bằng cách lùi về ngữ cảnh ngắn hơn khi ngữ cảnh dài có quá ít số đếm. Hãy báo cáo bảng số bit trên mỗi ký tự cho mọi mô hình bạn đã thử cùng với `zlib`, kèm một đoạn văn nhận xét về lựa chọn thiết kế tạo ra khác biệt lớn nhất.
   :exlabel:`ex_mdl-information-theory-adaptive-compression`

<!--en:47d4aee8-->
1. **Mã hai phần cho đồng xu.** ● Một chuỗi $\mathcal{D}$ gồm $n$ lần tung đồng xu có $j$ mặt ngửa và $\hat\theta = j/n$. Giả thuyết $\mathcal{M}_0$ là đồng xu cân bằng: không có tham số nào cần mô tả và $L(\mathcal{D} \mid \mathcal{M}_0) = n$ bit. Giả thuyết $\mathcal{M}_1$ là đồng xu có độ lệch $\theta$. Bộ mã hóa gửi điểm $\theta_q$ gần $\hat\theta$ nhất trên lưới có bước chia $\Delta$ trong $(0, 1)$, tiêu tốn $L(\mathcal{M}_1) = \log_2(1/\Delta)$ bit, và bộ giải mã biết trước $n$ cùng $\Delta$.
    1. Hãy dùng phân rã :eqref:`eq_mdl-ce2-decomp` để chỉ ra rằng $L(\mathcal{D} \mid \mathcal{M}_1) = n H_2(\hat\theta, 1 - \hat\theta)
       + n D_{\textrm{KL}}^{(2)}(\hat\theta \,\|\, \theta_q)$, trong đó phân kỳ KL là phân kỳ giữa hai phân phối Bernoulli có các tham số tương ứng. Tính theo nat, phân kỳ KL này xấp xỉ $(\theta_q - \hat\theta)^2 / \big(2\hat\theta(1 - \hat\theta)\big)$ đến bậc hai. Hãy suy ra khai triển đó và chỉ ra rằng tổng độ dài :eqref:`eq_mdl-mdl` của $\mathcal{M}_1$ vượt quá $n H_2(\hat\theta, 1 - \hat\theta)$ tối đa xấp xỉ $\log_2(1/\Delta) + n\Delta^2 /
       \big(8\hat\theta(1 - \hat\theta) \ln 2\big)$ bit.
    1. Bước chia $\Delta$ nào cực tiểu hóa cận trên này? Bộ giải mã phải biết $\Delta$ trước khi giải mã $\theta_q$. Vì sao bộ mã không thể sử dụng giá trị cực tiểu hóa đó? Hãy chỉ ra rằng bước chia $\Delta = 1/\sqrt{n}$, vốn chỉ phụ thuộc vào $n$, cho phần dư $\tfrac{1}{2}\log_2 n + O(1)$ bit bất cứ khi nào $\hat\theta$ được chặn cách xa $0$ và $1$.
    1. Lấy $n = 1000$ và xấp xỉ $L(\mathcal{M}_1) + L(\mathcal{D} \mid \mathcal{M}_1) \approx
       n H_2(\hat\theta, 1 - \hat\theta) + \tfrac{1}{2}\log_2 n$ bit. Nội dung bài đã chỉ ra rằng $\mathcal{M}_1$ thắng tại $j = 600$ với cách biệt $24$ bit. Giả thuyết nào thắng tại $j = 520$? Giá trị $j$ phải nằm cách $n/2$ xấp xỉ bao xa để $\mathcal{M}_1$ giành chiến thắng, và khoảng cách đó tương ứng bao nhiêu lần độ lệch chuẩn $\sqrt{n}/2$ của $j$ dưới giả thuyết đồng xu cân bằng?
   :exlabel:`ex_mdl-information-theory-two-part-coin`

<!--en:729de451-->
1. **Tốc độ entropy của chuỗi hai trạng thái.** Một chuỗi trên $\{\texttt{a},
   \texttt{b}\}$ chuyển từ `a` sang `b` với xác suất $0.1$ và từ `b` sang `a` với xác suất $0.3$, đồng thời xuất phát từ phân phối dừng của nó.
    1. Hãy tìm phân phối dừng và $H(X_1)$ tính theo bit.
    1. Hãy chỉ ra rằng $H(X_n \mid X_{n-1}) = \sum_s \pi_s H_2(r_s, 1 - r_s)$ bit, trong đó $\pi$ là phân phối dừng và $r_s$ là xác suất rời khỏi trạng thái $s$, đồng thời chứng minh tốc độ entropy đúng bằng giá trị này. Hãy tính giá trị đó.
    1. Hãy chỉ ra rằng $\tfrac1n H(X_1, \ldots, X_n) = \tfrac1n\big(H(X_1) +
       (n-1) H_{\textrm{rate}}\big)$ và đại lượng này giảm dần về $H_{\textrm{rate}}$.
    1. Xét hai giới hạn. Khi cả hai xác suất rời trạng thái đều bằng $\tfrac12$, chuỗi là độc lập cùng phân phối và tốc độ entropy bằng $1$ bit. Khi cả hai xác suất rời trạng thái đều bằng $r$, tốc độ entropy tiến về $0$ khi $r \to 0$, trong khi $H(X_1)$ vẫn giữ nguyên ở mức $1$ bit. Đại lượng $H(X_1)$ nói lên điều gì về khả năng nén của chuỗi?
    1. [code] Hãy mô phỏng $10^5$ bước của chuỗi đầu tiên và mã hóa chúng bằng hàm `adaptive_bits` trong bài ở các bậc $0$, $1$ và $2$. Những bậc nào đạt tới tốc độ entropy, và độ dài mã bậc $0$ hội tụ về giá trị nào?
   :exlabel:`ex_mdl-coding-compression-markov-entropy-rate`

<!--en:5273ed94-->
1. [code] **Tập điển hình và tập xác suất cao.** ● Đoạn mã trong :numref:`subsec_mdl-aep` coi một chuỗi nhị phân độ dài $n = 200$ từ nguồn Bernoulli với $p = 0.3$ là điển hình khi lượng tin bất ngờ trên mỗi ký hiệu của nó sai khác không quá $\delta = 0.1$ bit so với entropy $H$ tính bằng bit. Đoạn mã tìm được $2^{188.8}$ chuỗi điển hình, nằm trong hai cận $0.989 \cdot 2^{156.3} \leq |A_\delta| \leq 2^{196.3}$ của mệnh đề AEP và cao hơn nhiều so với $2^{nH} = 2^{176.3}$.
    1. Chuỗi nào có xác suất lớn nhất? Hãy tính lượng tin bất ngờ trên mỗi ký hiệu của nó và kết luận xem nó có điển hình hay không. Vì sao chuỗi này không quan trọng đối với bài toán nén?
    1. Gọi $A$ là tập điển hình và $B$ là tập chuỗi bất kỳ có $P(B) \geq 1 - \eta$. Hãy chỉ ra rằng $P(A \cap B) \geq 1 - \eta - P(A^c)$, từ đó kết luận $|B| \geq \big(1 - \eta - P(A^c)\big)\, 2^{n(H - \delta)}$.
    1. Tập nhỏ nhất có xác suất ít nhất $0.9$ thu thập các chuỗi theo thứ tự xác suất giảm dần. Hãy gom nhóm các chuỗi theo số lượng $j$ bit một giống như đoạn mã đã làm, rồi tính $\tfrac{1}{n}\log_2$ kích thước của tập này tại $n = 200$, $1000$, $5000$ và $20000$. Hãy so sánh kết quả với $H$ và với $\tfrac{1}{n}\log_2 |A_\delta|$ tại cùng giá trị $n$. Tập nào trong hai tập tăng trưởng theo cỡ $2^{nH}$, và vì sao tập điển hình với $\delta$ cố định lại không như vậy?

   *Phỏng theo David Tse, [EE376A/Stats376A: Information Theory, Homework 2](https://web.stanford.edu/~kedart/ee376a_winter1617/hw2.pdf), Bài 6.*
   :exlabel:`ex_mdl-information-theory-typical-sets`

<!--en:066c53fb-->
1. **Perplexity giữa các bộ tách token.** Perplexity được tính trên mỗi token, nên nó phụ thuộc vào cách văn bản được tách thành token.
    1. Hãy chỉ ra rằng $b^{\textrm{CE}_b}$ cho cùng một giá trị với mọi cơ số logarit $b$, trong đó $\textrm{CE}_b$ là entropy chéo trên mỗi token tính theo đơn vị cơ số $b$.
    1. Hai mô hình ngôn ngữ được đánh giá trên cùng một văn bản gồm $10^6$ ký tự. Bộ tách token của mô hình A tách văn bản thành $2.5 \times 10^5$ token và A đạt perplexity theo token là $20$. Bộ tách token của mô hình B tách văn bản thành $6.7 \times 10^5$ token và B đạt perplexity theo token là $8$. Hãy quy đổi cả hai kết quả sang số bit trên mỗi ký tự bằng :eqref:`eq_mdl-bpc`. Mô hình nào dự đoán văn bản tốt hơn?
    1. Giả sử tốc độ entropy của văn bản là một bit trên mỗi ký tự, một giá trị nằm trong khoảng mà :citet:`Shannon.1951` đã ước lượng cho tiếng Anh. Theo :eqref:`eq_mdl-ppl-floor`, perplexity kỳ vọng trên mỗi token tối thiểu bằng $2^{H}$, trong đó $H$ là tốc độ entropy trên mỗi *token* tính theo bit. Mức perplexity thấp nhất mà bất kỳ mô hình nào có thể đạt được theo kỳ vọng với bộ tách token của A và của B là bao nhiêu? Mỗi mô hình còn cách ngưỡng sàn của nó bao xa?
    1. Hãy giải thích trong hai câu vì sao không thể so sánh trực tiếp hai giá trị perplexity nhưng lại có thể so sánh hai giá trị số bit trên mỗi ký tự.
   :exlabel:`ex_mdl-information-theory-show-that-perplexity-does`

<!--en:b609883f-->
[Thảo luận](https://d2l.discourse.group/t/36865)

<!--en:4f6d93c6-->
Mã hóa, nén dữ liệu và perplexity<br>**mã tiền tố · bất đẳng thức Kraft · mã hóa số học · MDL · tốc độ entropy · AEP · perplexity**

<!--en:df5ebabc-->
::: {.slide title="Vì sao dự đoán tốt hơn lại cho tệp nén ngắn hơn?"}

<!--en:d0ab186a-->
[Động lực và câu hỏi cốt lõi]{.kicker}

<!--en:689f618c-->
- **Nén *The Time Machine* ($173{,}428$ ký tự, $27$ ký hiệu):** Mã ASCII thô tốn $8.00\text{ bpc}$, mã cố định 27 ký hiệu tốn $4.75\text{ bpc}$, `zlib -9` tốn $2.84\text{ bpc}$, còn mô hình ký tự bậc 3 thích nghi nhỏ gọn đạt **$2.55\text{ bpc}$**.

<!--en:b174d907-->
- **Dự đoán = Nén:** Mọi mô hình nhân quả $q(x_i \mid x_{<i})$ kết hợp với bộ mã hóa số học đều lưu $n$ ký hiệu trong $-\sum_{i=1}^n \log_2 q(x_i \mid x_{<i}) + 2$ bit.

<!--en:4d3f989f-->
::: {.slide title="Mã không tiền tố và cây mã hóa nhị phân"}

<!--en:4082f2e0-->
[Phân tách không nhập nhằng]{.kicker}

<!--en:762adc7f-->
Làm sao bên nhận tách được một luồng bit nối liền mà không cần ký tự phân cách giữa các ký hiệu?

<!--en:7e11e393-->
- **Bảo đảm không tiền tố:** Bộ mã ký hiệu là *không tiền tố* nếu không từ mã nào là tiền tố của từ mã khác. Luồng `110010111` dưới $\{0, 10, 110, 111\}$ được tách duy nhất và tức thì thành `110|0|10|111`.

<!--en:51955d5f-->
- **Hình học cây nhị phân:** Mỗi từ mã độ dài $\ell_i$ nằm tại nút lá độ sâu $\ell_i$ và cắt bỏ mọi nút con cháu bên dưới, tiêu thụ tỷ lệ $2^{-\ell_i}$ của cây nhị phân đầy đủ.

<!--en:a2687b4e-->
- **Dùng kín cây:** Bộ độ dài $(1, 2, 3, 3)$ tiêu tốn $\tfrac12 + \tfrac14 + \tfrac18 + \tfrac18 = 1$, không để thừa nút lá nào.

<!--en:096af2be-->
::: {.slide title="Bất đẳng thức Kraft: chứng minh bằng khoảng lũy thừa nhị phân"}

<!--en:85a58c15-->
[Điều kiện tồn tại mã tiền tố]{.kicker}

<!--en:7c474ad8-->
Tồn tại bộ mã nhị phân không tiền tố với các độ dài nguyên $\ell_1, \ldots, \ell_k$ khi và chỉ khi:

<!--en:efb0a4e8-->
- **Điều kiện cần ($\Rightarrow$):** Từ mã $c$ độ dài $\ell$ ánh xạ tới khoảng lũy thừa nhị phân $[0.c, 0.c + 2^{-\ell}) \subset [0, 1)$. Không tiền tố $\iff$ các khoảng rời nhau $\implies$ tổng bề rộng $\le 1$.

<!--en:ce01114c-->
- **Điều kiện đủ ($\Leftarrow$):** Sắp xếp $\ell_1 \le \cdots \le \ell_k$ rồi xếp nối tiếp các bề rộng $2^{-\ell_i}$ từ trái sang phải; mỗi đầu mút $s_i$ là bội nguyên của $2^{-\ell_i}$.

<!--en:47480ced-->
::: {.slide title="Độ dài từ mã tối ưu khớp với lượng tin bất ngờ"}

<!--en:8f19752f-->
[Biến đổi bằng nhân tử Lagrange]{.kicker}

<!--en:2d4b40a7-->
Cho phân phối xác suất ký hiệu $P = (p_1, \ldots, p_k)$, bộ độ dài từ mã nào cực tiểu hóa độ dài kỳ vọng $\mathbb{E}[\ell] = \sum_{i=1}^k p_i \ell_i$ dưới ràng buộc ngân sách Kraft $\sum_{i=1}^k 2^{-\ell_i} = 1$?

<!--en:b0b1fca3-->
- **Nới lỏng liên tục bằng nhân tử Lagrange:** Đạo hàm hàm Lagrange $\sum_i p_i \ell_i + \lambda(\sum_i 2^{-\ell_i} - 1)$ theo $\ell_i$ cho $p_i - \lambda (\ln 2) 2^{-\ell_i} = 0$, nên $2^{-\ell_i} \propto p_i$. Lấy tổng theo $i$ buộc $2^{-\ell_i} = p_i$:
  $$\ell_i^* = \log_2 \frac{1}{p_i}, \qquad \mathbb{E}[\ell^*] = \sum_{i=1}^k p_i \log_2 \frac{1}{p_i} = H_2(P)$$

<!--en:40fd5b07-->
- **Làm tròn nguyên (mã Shannon):** Từ mã thực tế cần độ dài nguyên. Làm tròn lên từng độ dài lý tưởng cho **độ dài Shannon** $\ell_i = \lceil \log_2(1/p_i) \rceil$, tự động thỏa mãn $2^{-\ell_i} \le p_i$ và vượt qua phép thử Kraft ($\sum_i 2^{-\ell_i} \le \sum_i p_i = 1$).

<!--en:c27ed736-->
::: {.slide title="Bất đẳng thức kẹp entropy cơ bản cho mã tiền tố"}

<!--en:a472bb1d-->
[Các cận mã hóa nguồn của Shannon]{.kicker}

<!--en:1d4dbac1-->
Với ngân sách Kraft đã chi $Z = \sum_i 2^{-\ell_i} \le 1$ và phân phối ngầm định $q_i = 2^{-\ell_i}/Z$, độ dài kỳ vọng tách thành ba số hạng:

<!--en:62fad30a-->
- **Cặp cận kẹp Shannon:** Chọn $\ell_i = \lceil \log_2(1/p_i) \rceil < \log_2(1/p_i) + 1$ bảo đảm $H_2(P) \le \mathbb{E}_P[\ell] < H_2(P) + 1$.

<!--en:a328b4e4-->
::: {.slide title="Mã Shannon so với mã Huffman và ngưỡng sàn 1 bit"}

<!--en:2f633b76-->
[Mã ký hiệu tối ưu]{.kicker}

<!--en:1d6955b0-->
- **Gộp tham lam Huffman:** Lặp lại việc gộp hai ký hiệu hiếm nhất để đạt $Z = 1$, giảm độ dài kỳ vọng trên $P = (0.6, 0.3, 0.1)$ từ $1.60$ bit của mã Shannon xuống $1.40$ bit ($H_2 = 1.295$).

<!--en:a0afcaaa-->
- **Bức tường 1 bit mỗi ký hiệu:** Vì mọi từ mã ký hiệu đều có $\ell_i \ge 1$, *không bộ mã ký hiệu nào* xuống thấp hơn $1.00$ bit/ký hiệu – ngay cả khi $P(\texttt{a}) = 0.9$ chỉ có $H_2(P) = 0.469$ bit.

<!--en:9f056d36-->
::: {.slide title="Mã lệch phân phối: entropy chéo chính là độ dài tệp"}

<!--en:21aa5e6d-->
[Mã hóa dưới mô hình Q]{.kicker}

<!--en:809fc5c0-->
Khi dựng mã Shannon $\ell_i = \lceil \log_2(1/q_i) \rceil$ từ mô hình $Q$ rồi áp dụng cho dữ liệu rút từ $P$, độ dài mã kỳ vọng nằm trong khoảng kẹp của entropy chéo $\textrm{CE}_2(P, Q) = H_2(P) + D_{\textrm{KL}}^{(2)}(P \| Q)$:

<!--en:0fe7bec0-->
::: {.slide title="Mã hóa số học: một khoảng cho cả thông điệp"}

<!--en:76c9b6ec-->
[Mã luồng]{.kicker}

<!--en:90fe86e4-->
**Mã hóa số học** đạt hiệu suất của mã khối mà không cần bảng tra bằng cách ánh xạ trực tiếp toàn bộ thông điệp $n$ ký hiệu $x_{1:n}$ vào một khoảng con của $[0, 1)$ có bề rộng $w = \prod_{i=1}^n q(x_i \mid x_{<i})$:

<!--en:398c375a-->
- Tại bước $i$, bộ mã hóa chia nhỏ khoảng hiện tại $[lo, hi)$ theo tỷ lệ $q(\cdot \mid x_{<i})$ và giữ lại lát cắt ứng với ký hiệu quan sát được $x_i$.

<!--en:e07c8192-->
::: {.slide title="Cận phụ trội hai bit của mã hóa số học"}

<!--en:ad3980ce-->
[Chọn khoảng lũy thừa nhị phân]{.kicker}

<!--en:be3a9948-->
Để xác định một khoảng lũy thừa nhị phân $[m 2^{-\ell}, (m+1)2^{-\ell})$ nằm trọn trong $[lo, hi)$ có bề rộng $w = \prod_{i=1}^n q(x_i \mid x_{<i})$, ta đặt $\ell = \lceil\log_2(1/w)\rceil + 1$ ($2^{-\ell} \le w/2$):

<!--en:5b3e0420-->
- **Làm tròn được khấu hao:** Phép làm tròn chỉ diễn ra *một lần* cho toàn bộ thông điệp, nên phần phụ trội trên mỗi ký hiệu $2/n \to 0$ khi $n \to \infty$.

<!--en:b6ea2d63-->
::: {.slide title="Mã hóa số học bằng mã lệnh: 6 bit so với 13 bit"}

<!--en:c8d0d138-->
[Minh họa trực tiếp]{.kicker}

<!--en:d18a834c-->
Trên thông điệp 10 ký hiệu `aaaaaaaaba` (lượng tin bất ngờ $4.69$ bit dưới $q(\texttt{a}) = 0.9$), mã hóa số học xuất ra từ mã 6 bit `011001`, trong khi mã Shannon theo từng ký hiệu tiêu tốn 13 bit:

<!--en:ee2c364b-->
**Bẫy hệ thống (tràn dưới dấu phẩy động 53 bit):** Số thực độ chính xác kép IEEE-754 ngây thơ (`float64`) làm `hi - lo` tràn dưới về không sau $\sim 100$ ký hiệu. Các bộ mã hóa thực tế dùng thanh ghi số nguyên độ rộng cố định và phát luồng bit đầu ra ngay khi `lo` và `hi` khớp bit cao nhất.

<!--en:8929d7fa-->
::: {.slide title="Mọi mô hình ngôn ngữ tự hồi quy đều là một bộ nén"}

<!--en:12794386-->
[Mô hình thích nghi và tiền huấn luyện]{.kicker}

<!--en:0002b5ce-->
Vì mã hóa số học chỉ đòi hỏi xác suất ký hiệu kế tiếp $q(\cdot \mid x_{<i})$, *bất kỳ* bộ dự đoán nhân quả nào (từ bảng n-gram đến LLM Transformer) đều trở thành bộ nén không mất mát:

<!--en:a8a09d86-->
- **Mô hình đếm thích nghi bậc $m$:** Dự đoán ký tự $x_i$ từ ngữ cảnh $m$ ký tự đứng trước $s = x_{i-m:i}$ bằng số đếm tích lũy làm trơn cộng $\tfrac12$ (Krichevsky–Trofimov) ($k = 27$):
  $$q(x \mid s) = \frac{c(s, x) + 1/2}{c(s) + k/2}$$

<!--en:da253bdd-->
- **Không tốn chi phí truyền tham số:** Số đếm được cập nhật *sau* khi mã hóa từng ký tự, nên bộ giải mã cập nhật bộ đếm giống hệt một cách đồng bộ mà không cần nhận bảng tiêu đề.

<!--en:9243f885-->
::: {.slide title="Mọi mô hình ngôn ngữ tự hồi quy đều là một bộ nén (tiếp)"}

<!--en:12794386-2-->
[Mô hình thích nghi và tiền huấn luyện]{.kicker}

<!--en:288fbc5c-->
::: {.slide title="Nén The Time Machine: đánh đổi độ dài ngữ cảnh"}

<!--en:34ccdfa8-->
[Đo kiểm nén thực nghiệm]{.kicker}

<!--en:1e616775-->
Đánh giá các độ dài ngữ cảnh thích nghi $m \in \{0, 1, 2, 3, 4\}$ trên *The Time Machine* ($173{,}428$ ký tự) cho thấy sự đánh đổi giữa độ chệch–phương sai và chi phí khởi động:

<!--en:5b055b1d-->
- **Vì sao bậc 3 thắng ($2.55$ bpc so với mức $2.84$ bpc của `zlib`):** Ba ký tự nắm bắt được các hình vị tiếng Anh mà vẫn xuất hiện đủ thường xuyên để nhanh chóng làm đầy bảng đếm; bậc 4 ($27^4 \approx 530{,}000$ ngữ cảnh) lãng phí nhiều bit khởi động các ngữ cảnh hiếm hơn số bit mà ký tự thứ 4 tiết kiệm được.

<!--en:29e69773-->
::: {.slide title="LLM tiền huấn luyện trong vai trò bộ nén vạn năng"}

<!--en:991563eb-->
[Đánh đổi tham số và thích nghi]{.kicker}

<!--en:f3e3782d-->
- **LLM 70B đóng băng + bộ mã hóa số học (Delétang và cộng sự, 2023):** Nén các mảnh ảnh thô ImageNet xuống **$43.4\%$** (vượt mức $58.5\%$ của PNG) và âm thanh LibriSpeech xuống **$16.4\%$** (vượt mức $30.3\%$ của FLAC).

<!--en:ae9fa077-->
- **Điểm ràng buộc MDL hai phần:** Nếu bên nhận chưa có sẵn bộ trọng số $140\text{ GB}$ ($2$ byte/tham số), việc truyền mô hình sẽ làm phình tập dữ liệu $1\text{ GB}$ lên $>14{,}000\%$.

<!--en:9fa1a219-->
::: {.slide title="Độ dài mô tả tối thiểu (MDL) và BIC"}

<!--en:b190758a-->
[Dao cạo Occam tính bằng bit]{.kicker}

<!--en:780a8e39-->
**Độ dài mô tả tối thiểu (MDL)** chọn mô hình $\mathcal{M}$ cực tiểu hóa tổng kích thước tệp hai phần:

<!--en:0952e315-->
- **Quy tắc BIC ($\tfrac12\log_2 n$ bit/tham số):** Độ bất định tham số thực nghiệm co giãn theo $1/\sqrt{n}$, nên lưới $\sqrt{n}$ điểm tốn $\approx 5$ bit tại $n = 1{,}000$.

<!--en:8d8779eb-->
- **Ưu thế tiền kiểm thích nghi:** Chỉ trả chi phí cho những ngữ cảnh thực sự xuất hiện trong luồng văn bản.

<!--en:dbed82b7-->
::: {.slide title="Tốc độ entropy của nguồn dừng có nhớ"}

<!--en:1b5f9ef6-->
[Giới hạn cơ bản cho chuỗi]{.kicker}

<!--en:2858e40b-->
Đối với quá trình ngẫu nhiên dừng $X_1, X_2, \ldots$ có nhớ, ngưỡng sàn nén cơ bản trên mỗi ký hiệu là **tốc độ entropy**:

<!--en:daacc86c-->
- **Giảm đơn điệu theo ngữ cảnh:** Theo quy tắc dây chuyền $H(X_{1:n}) = \sum_{i=1}^n H(X_i \mid X_{<i})$ và tính chất lấy điều kiện không bao giờ làm tăng entropy, $H(X_n \mid X_{<n})$ cùng trung bình Cesàro $\frac{1}{n}H(X_{1:n})$ giảm đơn điệu về $H_{\textrm{rate}}$.

<!--en:1072edcf-->
- **Ví dụ chuỗi Markov bám trạng thái:** Cho $X_n \in \{\texttt{a}, \texttt{b}\}$ giữ nguyên trạng thái hiện tại với xác suất $0.9$ và đổi trạng thái với xác suất $0.1$. Do tính đối xứng, phân phối biên là đều ($H(X_1) = 1\text{ bit}$), nhưng khi biết $X_{n-1}$, entropy chuyển trạng thái là $H_{\textrm{rate}} = H(X_n \mid X_{n-1}) = H_2(0.9, 0.1) = 0.469\text{ bits/symbol}$.

<!--en:c1efbf3f-->
::: {.slide title="Đạt tới và chặn tốc độ entropy"}

<!--en:df413568-->
[Thang nén tiếng Anh]{.kicker}

<!--en:da818ec5-->
- **Ngưỡng sàn cơ bản:** Không mã khối giải mã duy nhất nào có thể đạt trung bình ít hơn $H_{\textrm{rate}}$ bit/ký hiệu, trong khi mã hóa số học dưới mô hình có điều kiện thực đạt $\frac{1}{n}H(X_{1:n}) + \frac{2}{n} \to H_{\textrm{rate}}$.

<!--en:5d175a70-->
- **Tiến trình nén tiếng Anh ($\textrm{PPL} = 2^{\textrm{bpc}}$):** Giảm từ phân phối đều $4.75\text{ bpc}$ ($\textrm{PPL} = 27$) xuống unigram $4.08\text{ bpc}$, `zlib` ở mức $2.84\text{ bpc}$, mô hình bậc 3 ở mức $2.55\text{ bpc}$ ($\textrm{PPL} = 5.84$), mô hình ngôn ngữ nơ-ron $1.73\text{ bpc}$ và khoảng cận con người của Shannon là $0.6\text{–}1.3\text{ bpc}$ ($\textrm{PPL} \approx 1.5\text{–}2.5$).

<!--en:2b047ccb-->
::: {.slide title="Tính chất phân hoạch đều tiệm cận (AEP)"}

<!--en:e40900fb-->
[Chuỗi điển hình]{.kicker}

<!--en:e5ccdfce-->
Với các mẫu độc lập cùng phân phối $X_1, \ldots, X_n \sim P$ có entropy nhị phân $H = H_2(P)$, luật số lớn yếu suy ra $-\frac{1}{n}\log_2 P(X_{1:n}) = -\frac{1}{n}\sum_{i=1}^n \log_2 P(X_i) \xrightarrow{P} H$. **Tập điển hình** tại dung sai $\delta > 0$ là:

<!--en:bdf53575-->
- **1. Tập trung xác suất ($P(A_\delta) \to 1$):** Hầu như toàn bộ khối lượng xác suất tập trung bên trong $A_\delta$ khi $n \to \infty$.

<!--en:bb0eafb6-->
- **2. Phân hoạch đều xác suất:** Mọi chuỗi điển hình $x_{1:n} \in A_\delta$ đều có xác suất $2^{-n(H+\delta)} < P(x_{1:n}) < 2^{-n(H-\delta)}$.

<!--en:76f57354-->
- **3. Lực lượng hàm mũ ($|A_\delta| \approx 2^{nH}$):** Lấy tổng các cận xác suất trên $A_\delta$ cho $(1-\eta)2^{n(H-\delta)} \le |A_\delta| \le 2^{n(H+\delta)}$, chứng minh rằng đánh chỉ số $A_\delta$ cần $n(H+\delta)$ bit trong khi mọi mã độ dài cố định có tốc độ $R < H$ đều thất bại với xác suất $\to 1$.

<!--en:4278d2c7-->
::: {.slide title="Chuỗi điển hình không phải là chuỗi có xác suất cao nhất"}

<!--en:8753fe86-->
[Hình học của tập điển hình]{.kicker}

<!--en:2d164132-->
Với $n = 200$ bit $\textrm{Bernoulli}(0.3)$ độc lập cùng phân phối ($H = 0.881\text{ bits}$, $nH = 176.3\text{ bits}$, $\delta = 0.1$), phép lấy tổng nhị thức chính xác đếm được tập điển hình ($44 \le j \le 76$ số một):

<!--en:1e5a55c1-->
::: {.slide title="Tách biệt khối lượng xác suất với số lượng chuỗi"}

<!--en:f2c792d9-->
[Trực quan hóa sự tập trung AEP]{.kicker}

<!--en:2501cbeb-->
Vì sao tập điển hình nằm quanh $j = np = 60$ số một thay vì tại $j = 0$ hay $j = 100$?

<!--en:69b2c525-->
- **Chuỗi có xác suất cao nhất ($j = 0$, toàn số không):** Có xác suất cá thể $0.7^{200} = 2^{-103}$, nhưng chỉ có $\binom{200}{0} = 1$ chuỗi như vậy nên hoàn toàn không điển hình ($0.515\text{ bits/symbol} \notin H \pm \delta$).

<!--en:8c6494e7-->
- **Nhóm chuỗi đông nhất ($j = 100$ số một):** Tồn tại $\binom{200}{100} = 2^{195.9}$ chuỗi, nhưng mỗi chuỗi có xác suất cực nhỏ $2^{-225}$, tổng cộng chỉ đạt $2^{-29}$.

<!--en:8b53fb2f-->
- **Dải điển hình ($j \approx 60$):** Tích $\binom{n}{j} p^j (1-p)^{n-j}$ đạt đỉnh tại vùng mà $2^{172.2}$ chuỗi có xác suất mỗi chuỗi $\approx 2^{-176.3}$.

<!--en:00b96ff0-->
::: {.slide title="Perplexity là độ dài mã lấy hàm mũ"}

<!--en:577fed3b-->
[Đánh giá mô hình ngôn ngữ]{.kicker}

<!--en:4828e5e6-->
Các mô hình ngôn ngữ báo cáo mất mát entropy chéo trên tập giữ lại $\textrm{CE} = -\frac{1}{n}\sum_{i=1}^n \log q(x_i \mid x_{<i})$ thông qua hàm mũ của nó là **perplexity**:

<!--en:ac23732f-->
- **Bất biến theo cơ số:** Vì $e^{\textrm{CE}} = 2^{\textrm{CE}/\ln 2} = b^{\textrm{CE}_b}$, perplexity hoàn toàn như nhau bất kể mất mát được tính theo nat hay bit.

<!--en:9f63982f-->
- **Hệ số rẽ nhánh hiệu dụng:** Một mô hình trải đều xác suất lên $k$ token kế tiếp hợp lý ở mỗi bước có $\textrm{CE}_2 = \log_2 k$ bit và $\textrm{PPL} = k$; bộ dự đoán tất định hoàn hảo có $\textrm{PPL} = 1$.

<!--en:f398a658-->
- **Khả năng diễn giải trên *The Time Machine*:** Ngữ cảnh bậc 3 giảm độ bất định ký tự kế tiếp từ $27$ khả năng xuống hệ số rẽ nhánh hiệu dụng là $5.84$ (tương đương độ bất định khi gieo một con xúc xắc sáu mặt cho mỗi ký tự).

<!--en:d33fea00-->
::: {.slide title="Ngưỡng sàn kỳ vọng của perplexity: 2 mũ tốc độ entropy"}

<!--en:40fb7551-->
[Chứng minh bằng Gibbs và Jensen]{.kicker}

<!--en:f9390466-->
Perplexity kỳ vọng có thể xuống thấp đến mức nào trên các chuỗi rút ra từ một nguồn dừng có tốc độ entropy $H_{\textrm{rate}}$ bit/token?

<!--en:0096fb46-->
**Mệnh đề (Ngưỡng sàn perplexity):** Với mọi nguồn dừng $P$ và mọi mô hình tự hồi quy $q$, $\mathbb{E}[\textrm{CE}] \ge H_{\textrm{rate}} \ln 2$ và $\mathbb{E}[\textrm{PPL}] = \mathbb{E}[e^{\textrm{CE}}] \ge 2^{H_{\textrm{rate}}}$.

<!--en:43fbbe6b-->
- **Bước 1 (Bất đẳng thức Gibbs tại từng điểm):** Khi lấy điều kiện theo tiền tố $x_{<i}$, mất mát kỳ vọng của mô hình lớn hơn hoặc bằng entropy có điều kiện thực: $\mathbb{E}[-\log q(X_i \mid X_{<i})] \ge \mathbb{E}[-\log p(X_i \mid X_{<i})]$.

<!--en:72cc6028-->
- **Bước 2 (Quy tắc dây chuyền và tính dừng):** Lấy trung bình theo $i = 1, \ldots, n$ cho $\mathbb{E}[\textrm{CE}] \ge \frac{\ln 2}{n}H(X_{1:n}) \ge H_{\textrm{rate}} \ln 2$.

<!--en:4276a7d9-->
- **Bước 3 (Bất đẳng thức Jensen cho hàm lồi $e^x$):** $\mathbb{E}[\textrm{PPL}] = \mathbb{E}[e^{\textrm{CE}}] \ge e^{\mathbb{E}[\textrm{CE}]} \ge e^{H_{\textrm{rate}}\ln 2} = 2^{H_{\textrm{rate}}}$. $\blacksquare$
  *(Lưu ý: Cận này áp dụng cho kỳ vọng $\mathbb{E}[\textrm{PPL}]$; một chuỗi may mắn 10 ký tự toàn $\texttt{a}$ dưới $P(\texttt{a})=0.9$ vẫn đạt điểm thấp hơn $2^H = 1.38$ với xác suất $0.9^{10} = 35\%$.)*

<!--en:6fb1241a-->
::: {.slide title="So sánh perplexity giữa các bộ tách token khác nhau"}

<!--en:e07cd0b7-->
[Bẫy hệ thống: độ mịn của token]{.kicker}

<!--en:0f533f6e-->
Vì perplexity được định nghĩa *trên mỗi token*, các mô hình có từ vựng khác nhau phải được so sánh thông qua **số bit trên mỗi ký tự (bpc)** hoặc **số bit trên mỗi byte (bpb)**:

<!--en:0c22ecff-->
- **Từ con thô so với ký tự mịn ($10^6$ ký tự):** Mô hình A ($2 \times 10^5$ token, $\textrm{PPL} = 32$) đạt **$1.00\text{ bpc}$**, đánh bại Mô hình B ($5 \times 10^5$ token, $\textrm{PPL} = 8$, **$1.50\text{ bpc}$**) tới $33\%$ dù PPL theo token cao gấp $4\times$.

<!--en:f8bc10e9-->
::: {.slide title="Kiểm tra khái niệm: mã tiền tố, AEP và perplexity"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:2c6482d1-->
Kiểm tra mức độ nắm vững mã hóa nguồn và đánh giá mô hình ngôn ngữ:

<!--en:926f8480-->
1. **Độ dài mã Shannon so với Huffman:** Với $P = (0.6, 0.3, 0.1)$ ($H_2(P) = 1.295$ bit), quy tắc Shannon tạo ra độ dài từ mã và độ dài mã kỳ vọng bằng bao nhiêu so với thuật toán Huffman?

<!--en:08481864-->
2. **Đánh chỉ số tập điển hình so với mã hóa số học:** Với $n = 200$ mẫu rút từ $\textrm{Bernoulli}(0.3)$ ($nH = 176.3$ bit), đánh chỉ số tập điển hình ứng với $\delta = 0.1$ ($2^{188.8}$ chuỗi) tốn $189$ bit. Mã hóa số học so sánh thế nào về độ dài kỳ vọng và tỷ lệ thất bại?

<!--en:c24a41ca-->
3. **Đường cơ sở từ vựng đều:** Một LLM vừa khởi tạo gán xác suất đều $1/50{,}000$ cho mọi token trong từ vựng. Perplexity cùng mất mát tính theo bit/token và nat/token của nó bằng bao nhiêu?

<!--en:557b98b6-->
**Đáp án:**

<!--en:2ab0d8b7-->
1. **Mã ký hiệu:** Shannon làm tròn lên các lượng tin bất ngờ $(0.74, 1.74, 3.32)$ thành $(1, 2, 4)$ cho $\mathbb{E}[\ell] = 1.60\text{ bits}$ ($Z = 0.8125$). Huffman gộp hai ký hiệu hiếm nhất để thu được $(1, 2, 2)$ với $\mathbb{E}[\ell] = 1.40\text{ bits}$ ($Z = 1$).

<!--en:a976e473-->
2. **AEP so với mã hóa số học:** Đánh chỉ số $A_{0.1}$ tiêu tốn $189\text{ bits}$ (cao hơn $12.7$ bit so với $nH$) và thất bại trên $1.1\%$ thông điệp nằm ngoài $A_{0.1}$; mã hóa số học hoàn toàn không mất mát trên *mọi* thông điệp và đạt trung bình dưới $nH + 2 = 178.3\text{ bits}$.

<!--en:1859996f-->
3. **LLM phân phối đều:** $\textrm{PPL} = 50{,}000$ (hệ số rẽ nhánh); mất mát là $\log_2 50{,}000 \approx 15.61\text{ bits/token}$ hay $\ln 50{,}000 \approx 10.82\text{ nats/token}$.

<!--en:fa34cf5b-->
::: {.slide title="Tóm tắt: mã hóa nguồn và các thước đo nén"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:8dfa436a-->
| Khái niệm / phương pháp | Công thức toán học / cận | Chi phí phụ trội mỗi ký hiệu | Vai trò trong học sâu / nén dữ liệu |

<!--en:afb4b1b8-->
| **Bất đẳng thức Kraft** | $\sum_{i=1}^k 2^{-\ell_i} \le 1$ | Ngân sách cây / khoảng nhị phân chính xác | Điều kiện cần và đủ cho mã tiền tố / mã giải mã duy nhất |

<!--en:e49b6b9d-->
| **Mã ký hiệu Shannon** | $\ell_i = \lceil \log_2(1/q_i) \rceil$ | $\textrm{CE}_2(P, Q) \le \mathbb{E}_P[\ell] < \textrm{CE}_2 + 1$ | Liên kết entropy chéo và phân kỳ KL với độ dài từ mã |

<!--en:ee889380-->
| **Mã hóa số học** | Khoảng con có độ rộng $w = \prod_i q(x_i \mid x_{<i})$ | $< \frac{2}{n}$ bit/ký hiệu (tổng $\le 2$ bit) | Biến mọi LLM tự hồi quy thành bộ nén vạn năng |

<!--en:4be452fc-->
| **Nguyên lý MDL** | $\min_{\mathcal{M}}[L(\mathcal{M}) + L(\mathcal{D} \mid \mathcal{M})]$ | $\approx \frac{1}{2}\log_2 n$ bit mỗi tham số (BIC) | Phạt trực tiếp hiện tượng quá khớp ngữ cảnh/tham số bằng số bit |

<!--en:3d1e9406-->
| **Tốc độ entropy** | $H_{\textrm{rate}} = \lim_{n\to\infty} H(X_n \mid X_{<n})$ | Ngưỡng sàn bất khả quy cho chuỗi dừng | Giới hạn nén cơ bản của ngôn ngữ ($\approx 1$ bpc) |

<!--en:d05d501a-->
| **Perplexity và BPC** | $\textrm{PPL} = e^{\textrm{CE}} = 2^{\textrm{CE}_2}$, $\textrm{bpc} = \frac{n_{\textrm{tok}}}{n_{\textrm{char}}}\log_2 \textrm{PPL}$ | $\mathbb{E}[\textrm{PPL}] \ge 2^{H_{\textrm{rate}}}$ | Đánh giá LLM; $\textrm{bpc}$ chuẩn hóa giữa các bộ tách token |
