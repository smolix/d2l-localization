<!--en:e1e173bc-->
# Phổ trong thực tế

<!--en:3780cc39-->
Trong :numref:`sec_mdl-eigendecompositions`, các ma trận của chúng ta đủ nhỏ để phân tích nhân tử bằng tay và các trị riêng của chúng đã thực hiện đúng mọi cam kết: sai số của người lướt web giảm đi $1/4$ sau mỗi cú nhấp chuột, đúng như trị riêng thứ hai dự đoán. Bước ra khỏi các ví dụ sách giáo khoa, cả hai thuận lợi ấy đều biến mất. Ma trận liên kết của mạng web có hàng tỷ hàng, nên không ai viết ra đa thức đặc trưng hay tính phân rã trị riêng đầy đủ của nó. Ngay cả khi biết các trị riêng, chúng cũng đảm bảo ít hơn vẻ bề ngoài. Một khối Jordan có hai trị riêng đều bằng $0.99$ vẫn tăng đến chuẩn 37 trước khi suy giảm (:numref:`subsec_mdl-jordan`), còn lan truyền ngược qua mạng hồi tiếp lại nhân gradient với năm mươi ma trận *khác nhau* chứ không áp dụng một ma trận năm mươi lần.

<!--en:195de91f-->
Mục này lần lượt giải quyết hai bài toán đó. Thứ nhất, ta có thể biết được gì về các trị riêng của một ma trận quá lớn không thể phân tích nhân tử? Đáng ngạc nhiên là rất nhiều: chỉ riêng các phần tử đã giam toàn bộ trị riêng vào một vài đĩa tròn trên mặt phẳng phức, và phép nhân ma trận–vector lặp đi lặp lại, phép toán duy nhất vẫn rẻ ở quy mô lớn, sẽ tìm ra trị riêng lớn nhất cùng vector riêng của nó. Đó chính là cách PageRank ban đầu được tính. Thứ hai, các trị riêng còn bỏ ngỏ điều gì về một số hữu hạn bước, hay về tích của các ma trận thay đổi? Ở đây câu trả lời khá tỉnh táo. Trị riêng chi phối hành vi dài hạn của các lũy thừa của một ma trận duy nhất; với mọi trường hợp khác, ta cần chuẩn ma trận và sau cùng là các giá trị suy biến trong :numref:`sec_mdl-svd-low-rank`.

<!--en:4ef0bfe2-->
Không phải chủ đề nào dưới đây cũng có tầm quan trọng như nhau trong học sâu, và việc biết cần tập trung vào đâu sẽ rất hữu ích. Ba ý tưởng xuất hiện lặp lại xuyên suốt cuốn sách. Phép lặp lũy thừa (:numref:`subsec_mdl-power-iteration`) ước lượng độ kéo giãn lớn nhất của một tầng, đây là công cụ chủ lực đứng sau chuẩn hóa phổ (:numref:`subsec_mdl-spectrum-control`). Tăng trưởng quá độ và tích các ma trận Jacobi (:numref:`subsec_mdl-transient-growth`, :numref:`subsec_mdl-jacobian-products`) cung cấp nền tảng toán học cho hiện tượng bùng nổ và tiêu biến gradient trong :numref:`sec_bptt`. Và các ma trận ngẫu nhiên trong :numref:`subsec_mdl-random-matrices` mô hình hóa các ma trận trọng số của :numref:`sec_numerical_stability` tại thời điểm khởi tạo. Định lý Gershgorin và PageRank là những điểm nhấn kinh điển ít xuất hiện hơn trong học sâu, nên bạn đọc đang vội có thể đọc lướt cả hai; giả phổ (:numref:`subsec_mdl-pseudospectra`) là một công cụ chẩn đoán chuyên biệt cũng có thể bỏ qua trong lần đọc đầu tiên. Tất cả các ví dụ số dưới đây đều dùng NumPy.

<!--en:cfbcdcaf-->
## Định vị và tính toán trị riêng

<!--en:97d3f7a4-->
### Đĩa Gershgorin

<!--en:58f1ed31-->
Liệu ta có thể biết sơ bộ các trị riêng của một ma trận nằm ở đâu mà không cần tính chúng không? Với ma trận đường chéo, các trị riêng đơn giản là các phần tử trên đường chéo. Trực giác gợi ý rằng nếu các phần tử ngoài đường chéo nhỏ, các trị riêng sẽ nằm gần những phần tử đường chéo đó. Định lý sau đây làm chính xác hóa trực giác ấy, và chứng minh của nó chỉ mất ba dòng.

<!--en:13b558b5-->
**Định lý (Gershgorin** :cite:`Gershgorin.1931`**).** *Cho $\mathbf{A}=(a_{ij})$ là ma trận bất kỳ cỡ $n\times n$, và với mỗi hàng $i$, đặt $r_i=\sum_{j\neq i}|a_{ij}|$ là tổng giá trị tuyệt đối của các phần tử ngoài đường chéo trên hàng đó. Gọi $\mathcal{D}_i$ là đĩa đóng trong mặt phẳng phức có tâm $a_{ii}$ và bán kính $r_i$. Khi đó mọi trị riêng của $\mathbf{A}$ đều nằm trong hợp $\bigcup_i\mathcal{D}_i$.*

<!--en:f0b641ba-->
**Chứng minh.** Giả sử $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ với $\mathbf{v}\neq\mathbf 0$, và chọn một chỉ số $i$ tại đó $\mathbf{v}$ có phần tử đạt độ lớn cực đại, sao cho $|v_i|\ge|v_j|$ với mọi $j$ và $v_i\neq0$. Đọc hàng thứ $i$ của $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ ta được

<!--en:49a45144-->
Chia cả hai vế cho $v_i$ và lấy mô-đun, ta sử dụng tính chất $|v_j/v_i|\le 1$ với mọi $j$:

<!--en:b20da78d-->
điều này có nghĩa là $\lambda\in\mathcal{D}_i$. $\blacksquare$

<!--en:79e0d74d-->
Hãy để ý điều mà phép chứng minh thực sự cho ta biết: mỗi trị riêng rơi vào đĩa của hàng nơi vector riêng tương ứng có phần tử lớn nhất. Vì không biết trước hàng đó, định lý chỉ đảm bảo rằng mọi trị riêng nằm đâu đó trong hợp của tất cả $n$ đĩa. Để thấy kết quả này hoạt động ra sao, hãy xét ma trận không đối xứng

<!--en:871f4793-->
Ba đĩa của nó có tâm lần lượt là $4$, $4$ và $1$, với bán kính $1$, $1.5$ và $0.5$. Hai đĩa tâm tại $4$ chồng lấp lên nhau (thực tế là đĩa này nằm bên trong đĩa kia), trong khi đĩa tâm tại $1$ tách biệt hoàn toàn khỏi chúng vì $|4-1|=3>1.5+0.5$. Các trị riêng thực sự là $3.99\pm0.96i$ và $1.03$: cặp liên hợp phức nằm bên trong hai đĩa tâm tại $4$, còn trị riêng thực nằm bên trong đĩa cô lập tâm tại $1$. :numref:`fig_mdl-la-gershgorin` biểu diễn các đĩa này cùng với các trị riêng.

<!--en:70ab8624-->
![Các đĩa Gershgorin của ma trận cỡ $3\times3$ trong bài (tâm tại các phần tử đường chéo, bán kính bằng tổng giá trị tuyệt đối các phần tử ngoài đường chéo trên từng hàng) và các trị riêng của nó (dấu nhân). Hai đĩa chồng lấp có tâm tại 4 chứa hai trị riêng là cặp nghiệm phức; đĩa rời có tâm tại 1 chứa trị riêng thứ ba.](../img/mdl-la-gershgorin.svg)

<!--en:f5d358d4-->
Sự phân tách đó, với hai trị riêng trong cặp đĩa chồng lấp và một trị riêng trong đĩa cô lập, không phải là ngẫu nhiên. *Nếu hợp của $m$ đĩa là liên thông và rời với tất cả các đĩa còn lại, thì hợp đó chứa đúng $m$ trị riêng*, tính cả bội. Lý do nằm ở tính liên tục: khi ta co giãn các phần tử ngoài đường chéo từ số không lên giá trị thực của chúng, các trị riêng xuất phát từ các phần tử đường chéo và dịch chuyển liên tục, nên chúng không bao giờ có thể nhảy qua khoảng trống giữa các nhóm đĩa tách rời :cite:`Horn.Johnson.2012`. Hãy kiểm chứng các tâm, bán kính và trị riêng bằng tính toán số.

<!--en:6df61825-->
Ở đây cặp nghiệm phức nằm cách tâm $4$ một khoảng $0.96$, ngay sát vành của đĩa trong có bán kính $1$, cho thấy cận Gershgorin có thể gần như chặt.

<!--en:89731b45-->
Một hệ quả trực tiếp không đòi hỏi bất kỳ tính toán nào. Nếu $\mathbf{A}$ là ma trận *trội đường chéo nghiêm ngặt* với các phần tử đường chéo dương, nghĩa là $a_{ii}>r_i$ với mọi $i$, thì mọi đĩa đều nằm hẳn trong nửa mặt phẳng phải mở. Số không không thể là trị riêng, nên $\mathbf{A}$ đương nhiên khả nghịch. Nếu $\mathbf{A}$ còn đối xứng thì các trị riêng của nó đều thực và dương nghiêm ngặt, khiến nó xác định dương.

<!--en:b5c7190c-->
### Phép lặp lũy thừa

<!--en:12cb0c67-->
Các đĩa Gershgorin chỉ định vị trị riêng một cách ước chừng. Điều gì xảy ra nếu ta muốn tìm chính xác một trị riêng của ma trận có một tỷ hàng? Phân tích nhân tử một ma trận như vậy là điều bất khả thi, nhưng nếu nó thưa thì ta vẫn có thể nhân nó với một vector một cách ít tốn kém. Chuyện gì sẽ xảy ra nếu ta bắt đầu từ một vector $\mathbf{v}_0$ rồi cứ nhân đi nhân lại với $\mathbf{A}$?

<!--en:0fec5fef-->
Khai triển lũy thừa $\mathbf{A}^k\mathbf{x} = \sum_i c_i\lambda_i^k\mathbf{v}_i$ trong :numref:`subsec_mdl-diagonalization` mang lại câu trả lời. Giả sử $\mathbf{A}$ chéo hóa được với các vector riêng $\mathbf{v}_i$, được sắp thứ tự theo mô-đun của trị riêng, và giả sử trị riêng lớn nhất là *trội nghiêm ngặt*, nghĩa là $|\lambda_1|>|\lambda_2|\ge\cdots\ge|\lambda_n|$. (Khi $\mathbf{A}$ là ma trận thực, tính trội nghiêm ngặt buộc $\lambda_1$ cũng phải thực, bởi một trị riêng phức sẽ có cùng mô-đun với số phức liên hợp của nó.) Khai triển $\mathbf{v}_0=\sum_i c_i\mathbf{v}_i$ và đặt $\lambda_1^k$ làm nhân tử chung cho ta

<!--en:5a0cda42-->
Mọi tỷ số $|\lambda_i/\lambda_1|$ với $i\ge 2$ đều nhỏ hơn $1$ nghiêm ngặt, nên mọi số hạng phía sau đều triệt tiêu khi $k$ tăng lên. Miễn là $c_1\neq 0$, biểu thức trong ngoặc hội tụ về $c_1\mathbf{v}_1$. Do đó, hướng của $\mathbf{A}^k\mathbf{v}_0$ tiến dần tới vector riêng trội $\mathbf{v}_1$ với sai số suy giảm theo $|\lambda_2/\lambda_1|^k$, trong khi độ dài của nó co giãn theo hệ số tiến tới $|\lambda_1|$ ở mỗi bước. Để giữ cho các phần tử không bị tràn trên hay tràn dưới, ta chuẩn hóa vector về độ dài đơn vị sau mỗi phép nhân; vòng lặp đơn giản này là *phép lặp lũy thừa* :cite:`Golub.Van-Loan.1996`. Khi $\mathbf{A}$ đối xứng, ta còn làm được tốt hơn nữa cho bản thân trị riêng: thương Rayleigh của vector lặp hiện tại hội tụ về $\lambda_1$ với tốc độ bình phương $|\lambda_2/\lambda_1|^{2k}$. Vì các vector riêng của ma trận đối xứng trực giao với nhau, độ lệch hướng cỡ $\delta$ chỉ làm thương Rayleigh dịch chuyển cỡ $O(\delta^2)$ (Bài tập :exref:`ex_mdl-eigendecomposition-power-iteration-rates`).

<!--en:358f4c83-->
Ta có thể quan sát cả hai tốc độ hội tụ này qua một ví dụ cụ thể cỡ $2\times 2$. Trong :numref:`sec_linear-algebra`, ta đã tính các vector lặp của $\mathbf{S}=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ xuất phát từ $\mathbf{e}_1$: $(2,1)$, $(5,4)$, $(14,13)$, và tổng quát là $\bigl((3^k+1)/2,\,(3^k-1)/2\bigr)$. Biểu diễn theo các vector riêng đơn vị $\mathbf{v}_1=(1,1)/\sqrt2$ và $\mathbf{v}_2=(1,-1)/\sqrt2$, ta có $\mathbf{e}_1=(\mathbf{v}_1+\mathbf{v}_2)/\sqrt2$, do đó

<!--en:89e04bde-->
Với $|\lambda_2/\lambda_1|=1/3$, sai số hướng giảm đi $3$ lần sau mỗi bước: sin của góc hợp với $\mathbf{v}_1$ lần lượt là $0.316$, $0.110$ và $0.037$ tại $k=1,2,3$. Trong khi đó sai số của thương Rayleigh giảm đi $9$ lần mỗi bước: $0.2$, $0.024$ và $0.0027$. :numref:`fig_mdl-la-power-iter` vẽ cả hai đường cong trên thang logarit.

<!--en:d5557aff-->
![Phép lặp lũy thừa trên $\mathbf S=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ xuất phát từ $\mathbf e_1$. Sai số hướng giảm đi 3 lần mỗi bước, trong khi ước lượng trị riêng cải thiện gấp 9 lần mỗi bước, tức tốc độ bình phương đến từ các vector riêng trực giao. Các đường nét đứt biểu diễn $3^{-k}$ và $2\cdot9^{-k}$.](../img/mdl-la-power-iter.svg)

<!--en:60bc8016-->
Khi nào phép lặp lũy thừa có thể thất bại? Hai giả thiết trong :eqref:`eq_mdl-power-iter` đóng vai trò quyết định. Thứ nhất, vector khởi tạo cần có thành phần khác không dọc theo $\mathbf{v}_1$ ($c_1\neq 0$); chọn $\mathbf{v}_0$ ngẫu nhiên sẽ đảm bảo điều này với xác suất bằng một. Thứ hai, trị riêng lớn nhất phải trội nghiêm ngặt. Nếu một cặp liên hợp phức có chung mô-đun lớn nhất, thành phần trội của vector lặp sẽ quay vô tận thay vì ổn định trên một đường thẳng duy nhất. Tỷ số giữa hai chuẩn liên tiếp khi đó dao động mãi mãi, giống hệt như với ma trận xuyên suốt của :numref:`subsec_mdl-complex-rotation`. Tuy nhiên, ngay cả trong trường hợp đó, trung bình nhân $\|\mathbf A^k\mathbf v_0\|^{1/k}$ vẫn hội tụ về mô-đun lớn nhất.

<!--en:57f7afb6-->
Các ma trận có các phần tử dương nghiêm ngặt hoàn toàn tránh được rắc rối này: như ta sẽ thấy trong :numref:`subsec_mdl-pagerank`, định lý Perron–Frobenius đảm bảo tồn tại một trị riêng thực, đơn và trội nghiêm ngặt. Hãy kiểm tra điều này bằng cách chạy 200 bước lặp lũy thừa trên một ma trận ngẫu nhiên cỡ $5\times 5$ có các phần tử lấy mẫu đều từ $[0,1]$, xuất phát từ một vector ngẫu nhiên, rồi so sánh tỷ số chuẩn cuối cùng với mô-đun trị riêng lớn nhất thực sự.

<!--en:aa1feedf-->
Trong mọi lần lấy mẫu, tỷ số chuẩn khớp với mô-đun trị riêng lớn nhất tới tất cả các chữ số được in ra. Để xem sự hội tụ nhanh này điển hình đến mức nào, hãy tính tỷ số khoảng cách phổ $|\lambda_2/\lambda_1|$ trên 10 000 ma trận dương như vậy. Để đối chiếu, ta cũng lấy mẫu 10 000 ma trận có các phần tử tuân theo phân phối Gauss chuẩn tắc, vốn không có đảm bảo dương tính, và đo tần suất các trị riêng trội của chúng tạo thành một cặp liên hợp phức.

<!--en:28a95d0e-->
Với các phần tử dương phân phối đều, tỷ số này rơi vào khoảng từ $0.14$ đến $0.37$ trong chín trên mười lần lấy mẫu, nên 200 vòng lặp đủ đẩy sai số hướng xuống thấp hơn nhiều so với độ chính xác dấu phẩy động. Ngược lại, với các phần tử Gauss, khoảng bốn trên mười lần lấy mẫu có cặp trị riêng trội phức, và trên những ma trận đó tỷ số chuẩn không bao giờ hội tụ.

<!--en:cd04626c-->
### PageRank

<!--en:bdcc93ad-->
Đối với các ma trận có phần tử không âm, vector riêng trội thường chính là đối tượng ta quan tâm, và phép lặp lũy thừa là cách ta tính nó. Để phát biểu điều kiện giúp vector riêng đó là duy nhất và có tính chất tốt, ta gọi một ma trận không âm là *bất khả quy* nếu trong đồ thị có hướng đặt cung $j\to i$ bất cứ khi nào $a_{ij}>0$, mọi đỉnh đều có thể đi tới mọi đỉnh khác. *Định lý Perron–Frobenius* :cite:`Horn.Johnson.2012` đảm bảo rằng mọi ma trận không âm bất khả quy đều có một trị riêng thực, dương bằng đúng mô-đun lớn nhất trong tất cả các trị riêng của nó, trị riêng này là nghiệm đơn, và vector riêng tương ứng có thể chọn sao cho mọi phần tử đều dương nghiêm ngặt. Nếu mọi phần tử của ma trận đều dương nghiêm ngặt, trị riêng này còn trội nghiêm ngặt, nghĩa là mọi trị riêng khác đều có mô-đun nhỏ hơn nghiêm ngặt.

<!--en:e70e0e8c-->
Thuật toán PageRank nguyên bản của Google :cite:`Brin.Page.1998` biến bài toán xếp hạng trang web thành đúng một bài toán vector riêng như vậy. Xét một mạng web thu nhỏ gồm ba trang với các liên kết $1\to2$, $2\to1$ và $2\to3$. Một người lướt web ngẫu nhiên đi theo một liên kết đi ra được chọn đều ngẫu nhiên. Trang $3$ không có liên kết đi ra, nên ta khắc phục ngõ cụt đó bằng cách cho người lướt web nhảy từ trang $3$ tới bất kỳ trang nào với xác suất bằng nhau. Ma trận chuyển trạng thái đã hiệu chỉnh $\mathbf{P}$ là ma trận ngẫu nhiên theo cột, trong đó cột $j$ chứa các xác suất nhấp chuột đi ra từ trang $j$:

<!--en:97973814-->
Về lâu dài, tỷ lệ thời gian người lướt web dừng lại ở mỗi trang là phân phối dừng $\boldsymbol{\pi}$ thỏa mãn $\mathbf{P}\boldsymbol{\pi}=\boldsymbol{\pi}$. Ta có thể giải hệ này bằng tay: hàng $1$ và hàng $3$ đều cho $\pi_1=\tfrac12\pi_2+\tfrac13\pi_3=\pi_3$, và thay $\pi_1=\pi_3$ ngược lại vào hàng $1$ cho $\pi_2=\tfrac43\pi_3$. Chuẩn hóa để tổng các phần tử bằng $1$ ta thu được $\boldsymbol{\pi}=(0.3,0.4,0.3)$. Trang $2$ xếp hạng nhất vì trang $1$ chuyển toàn bộ lượt nhấp cho nó, trong khi trang $2$ chia đều lượt nhấp giữa trang $1$ và trang $3$. Các trị riêng của $\mathbf{P}$ là $1$, $-\tfrac23$ và $0$, nên phép lặp lũy thừa từ bất kỳ phân phối khởi tạo nào cũng hội tụ với tốc độ $2/3$ mỗi bước.

<!--en:4dedcb62-->
Thực tế, *mọi* ma trận ngẫu nhiên theo cột đều nhận $1$ làm một trị riêng có mô-đun lớn nhất. Thứ nhất, vì mỗi cột có tổng bằng $1$, ta có $\mathbf{1}^\top\mathbf{P}=\mathbf{1}^\top$, nghĩa là $1$ là trị riêng của $\mathbf{P}^\top$, và do đó cũng là trị riêng của $\mathbf{P}$ (một ma trận và chuyển vị của nó có cùng đa thức đặc trưng vì $\det\mathbf{X}^\top=\det\mathbf{X}$). Thứ hai, áp dụng định lý Gershgorin cho $\mathbf{P}^\top$, ma trận có các hàng chính là các cột của $\mathbf{P}$, sẽ đặt mọi trị riêng vào bên trong một đĩa có tâm $p_{ii}\ge 0$ và bán kính $1-p_{ii}$; mọi đĩa như vậy đều nằm trong đĩa đơn vị.

<!--en:5a014a71-->
Tuy nhiên, mạng web thực tế phức tạp hơn ví dụ ba trang của chúng ta: nó chứa các chu trình liên kết và những cụm trang cô lập mà từ đó người lướt web không thể thoát ra. Khi đó ma trận đã hiệu chỉnh $\mathbf{P}$ có thể không còn bất khả quy hoặc có nhiều trị riêng cùng có mô-đun bằng $1$. Chẳng hạn, một chu trình đơn gồm bốn trang có các trị riêng $\pm 1$ và $\pm i$, nên phép lặp lũy thừa không giảm chấn trên đó sẽ không bao giờ hội tụ (Bài tập :exref:`ex_mdl-eigendecomposition-pagerank-damping`). PageRank giải quyết đồng thời cả hai vấn đề bằng cách lặp trên ma trận *có giảm chấn*

<!--en:59a39ac2-->
mô tả một người lướt web đi theo liên kết ngẫu nhiên với xác suất $0.85$ và dịch chuyển tức thời tới một trang ngẫu nhiên đều với xác suất $0.15$. Vì mọi phần tử của $\mathbf{G}$ đều dương nghiêm ngặt, định lý Perron–Frobenius đương nhiên áp dụng được theo cách xây dựng. Tuyệt vời hơn nữa, :citet:`Haveliwala.Kamvar.2003` chứng minh rằng $|\lambda_2(\mathbf{G})|\le\alpha$, nên sai số của phép lặp lũy thừa co lại ít nhất theo hệ số $0.85$ ở mỗi bước, bất kể đồ thị liên kết rối rắm đến đâu. Chỉ riêng cận đó đã giúp PageRank khả thi ở quy mô toàn mạng web: năm mươi lượt quét cắt giảm sai số hơn $3000$ lần ($0.85^{50}\approx 3\times 10^{-4}$), bất kể đồ thị có bao nhiêu tỷ trang.

<!--en:3df2dfa3-->
Ở quy mô mạng web, $\mathbf{P}$ được lưu trữ thưa với mỗi liên kết là một phần tử, còn ma trận đặc $\mathbf{G}$ không bao giờ được tạo tường minh. Với bất kỳ vector xác suất $\mathbf{p}$ nào (thỏa mãn $\mathbf{1}^\top\mathbf{p}=1$), ta có thể tính $\mathbf{G}\mathbf{p}=\alpha\mathbf{P}\mathbf{p}+(1-\alpha)\tfrac1n\mathbf{1}$ chỉ bằng một phép nhân ma trận thưa–vector cộng với một độ dịch hằng số. Phép hiệu chỉnh ngõ cụt cho các trang không có liên kết đi ra là một số hạng hạng một và cũng được xử lý theo đúng cách đó.

<!--en:e6957210-->
## Phép lặp và tính ổn định

<!--en:833db468-->
### Bán kính phổ

<!--en:bb43f978-->
Phép lặp lũy thừa đã làm nổi bật một con số duy nhất: mô-đun trị riêng lớn nhất. Con số đó được gọi là *bán kính phổ*, $\rho(\mathbf{A})=\max_i|\lambda_i|$, và nó chi phối tốc độ tăng trưởng dài hạn của các lũy thừa của một ma trận cố định. Công thức Gelfand phát biểu chính xác điều này: với mọi ma trận vuông $\mathbf{A}$ và mọi chuẩn ma trận,

<!--en:039e84e6-->
Nửa dễ hơn của mệnh đề này, $\rho(\mathbf{A})\le\|\mathbf{A}^k\|^{1/k}$ với mọi $k\ge 1$, là Bài tập :exref:`ex_mdl-eigendecomposition-spectral-radius-norms`.

<!--en:b72bdc5c-->
Điều mà công thức Gelfand *không* cho ta biết là chuyện gì xảy ra tại một bước hữu hạn, cố định $k$, và ta đã gặp hai ma trận mà khoảng trống đó rất đáng kể. Phép trượt $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ có $\rho(\mathbf{T})=1$, nhưng các lũy thừa của nó là $\mathbf{T}^k=\left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ lại tăng không bị chặn, nên $\rho\le 1$ thậm chí không giữ cho dãy lặp bị chặn. Khối Jordan $\mathbf{J}_2(0.99)$ có $\rho<1$ nên rốt cuộc phải suy giảm về không, nhưng các lũy thừa của nó lại vọt lên tới chuẩn $37$ trước khi quay đầu giảm xuống, do đó $\rho<1$ không loại trừ khả năng tăng trưởng quá độ lớn. Vậy khi nào các trị riêng kiểm soát được *mọi* bước chứ không chỉ giới hạn ở vô cực?

<!--en:30ac121b-->
### Ma trận chuẩn tắc

<!--en:709d24c4-->
Cả hai phản ví dụ của chúng ta, phép trượt và khối Jordan, đều khiếm khuyết: chúng không có đủ vector riêng để lập thành một cơ sở. Hãy đi thẳng sang thái cực đối diện và xét những ma trận thừa nhận một cơ sở *trực chuẩn* gồm các vector riêng. Một ma trận như vậy tác động độc lập dọc theo các hướng vuông góc đôi một, nên các trị riêng của nó hẳn phải quyết định trọn vẹn hành vi ở mọi bước.

<!--en:f288ab87-->
Một ma trận thực được gọi là *chuẩn tắc* nếu nó giao hoán với chuyển vị của chính nó, $\mathbf{A}^\top\mathbf{A}=\mathbf{A}\mathbf{A}^\top$ (với ma trận phức, ta thay chuyển vị bằng chuyển vị liên hợp $\mathbf{A}^*$, đòi hỏi $\mathbf{A}^*\mathbf{A}=\mathbf{A}\mathbf{A}^*$). Ma trận đối xứng, ma trận trực giao và các khối quay–co giãn $r\mathbf{R}_\theta$ trong :numref:`subsec_mdl-complex-rotation` đều là ma trận chuẩn tắc. Ngược lại, ví dụ xuyên suốt của chúng ta $\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ không chuẩn tắc: $\mathbf{A}\mathbf{A}^\top=\left(\begin{smallmatrix}5&5\\5&10\end{smallmatrix}\right)$, trong khi $\mathbf{A}^\top\mathbf{A}=\left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$. Sự mất tính giao hoán đó chính là lý do khiến các vector lặp của nó xoắn ốc dọc theo các đường elip thay vì đường tròn.

<!--en:8c40641f-->
*Định lý phổ phức* :cite:`Horn.Johnson.2012` đặc trưng hoàn toàn lớp ma trận này: một ma trận là chuẩn tắc khi và chỉ khi nó có một cơ sở riêng trực chuẩn trên $\mathbb{C}$, nghĩa là $\mathbf{A}=\mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^*$ với $\mathbf{U}$ là ma trận unita ($\mathbf{U}^*\mathbf{U}=\mathbf{I}$). Phép chứng minh đi theo đúng lập luận quy nạp như định lý phổ thực trong :numref:`subsec_mdl-spectral-theorem`.

<!--en:fc5aaf26-->
Để đo mức khuếch đại tệ nhất trong một bước đơn lẻ, ta viết $\|\mathbf{X}\|_2=\max_{\|\mathbf{x}\|=1}\|\mathbf{X}\mathbf{x}\|$ cho *chuẩn phổ* của $\mathbf{X}$, hệ số lớn nhất mà $\mathbf{X}$ có thể kéo giãn một vector. Vì phép đổi cơ sở unita bảo toàn độ dài Euclid, mọi lũy thừa của một ma trận chuẩn tắc đều thỏa mãn

<!--en:da05fbcc-->
Đối với ma trận chuẩn tắc, các trị riêng kiểm soát mức khuếch đại trong trường hợp xấu nhất tại từng bước $k$, chứ không chỉ về mặt tiệm cận.

<!--en:f7227730-->
Điều gì xảy ra khi $\mathbf{A}$ chéo hóa được, $\mathbf{A}=\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$, nhưng không chuẩn tắc? Lúc này ma trận vector riêng $\mathbf{V}$ không còn trực giao nữa, và tính dưới nhân của chuẩn phổ chỉ cho ta cận trên

<!--en:01376cd7-->
Hệ số đứng trước $\kappa_2(\mathbf{V})$ là số điều kiện (:numref:`subsec_mdl-condition-number`) của ma trận vector riêng. Nó bằng $1$ khi các vector riêng trực giao, và tăng lớn tùy ý khi hai vector riêng chỉ gần như cùng một hướng. Hiện tượng tăng trưởng quá độ mà nó cho phép có một nguyên nhân hình học rất sáng rõ: sự triệt tiêu. Khi các vector riêng gần song song, một vector đơn vị thông thường chỉ có thể biểu diễn thành tổ hợp của những thành phần riêng khổng lồ gần như triệt tiêu lẫn nhau. Khi ta áp dụng $\mathbf{A}$ lặp đi lặp lại, các thành phần đó suy giảm với tốc độ khác nhau, sự triệt tiêu tinh tế bị phá vỡ và vector lặp phình to về độ dài trước khi sự suy giảm hàm mũ chung cuối cùng chiếm ưu thế.

<!--en:dd19c715-->
### Tăng trưởng quá độ

<!--en:ae2ff35d-->
Ma trận đơn giản nhất bộc lộ hiện tượng tăng trưởng quá độ này là ma trận tam giác trên cỡ $2\times 2$

<!--en:ece013d5-->
Các trị riêng của nó chính là hai phần tử đường chéo $0.9$ và $0.8$. Cả hai đều nằm an toàn bên trong đường tròn đơn vị, và vì chúng phân biệt nên $\mathbf{M}$ chéo hóa được. Hãy tính các vector riêng bằng tay và khai triển vector đơn vị $\mathbf{e}_2=(0,1)$ theo chúng. Với $\lambda=0.9$, hàng thứ hai của $\mathbf{M}-0.9\mathbf{I}$ cho $-0.1v_2=0$, suy ra $\mathbf{v}_1=(1,0)$. Với $\lambda=0.8$, hàng thứ nhất của $\mathbf{M}-0.8\mathbf{I}$ cho $0.1v_1+4v_2=0$, suy ra $\mathbf{v}_2=(-40,1)$. Hãy chú ý hai hướng này gần nhau đến mức nào: góc giữa chúng chỉ là $\arctan(1/40)\approx 1.4^\circ$. Khai triển $\mathbf{e}_2$ trong cơ sở gần song song này cho $\mathbf{e}_2=40\mathbf{v}_1+\mathbf{v}_2$, và áp dụng khai triển lũy thừa theo vector riêng (:numref:`subsec_mdl-diagonalization`) ta thu được

<!--en:8a4b4d40-->
Tại $k=0$, một vector có độ dài $1$ được tạo thành từ hiệu của hai thành phần riêng có độ dài xấp xỉ $40$. Cả hai thành phần đều suy giảm sau mỗi bước, nhưng vì $0.8^k$ giảm nhanh hơn $0.9^k$ nên sự triệt tiêu giữa chúng bị tháo gỡ và tổng ban đầu tăng lên. Tọa độ thứ nhất $40(0.9^k-0.8^k)$ đạt đỉnh tại nơi đạo hàm theo $k$ bằng không, cụ thể là khi $(9/8)^k=\ln 0.8/\ln 0.9$, xảy ra tại $k\approx 6.4$ với độ cao khoảng $10.8$. :numref:`fig_mdl-la-transient-cancel` minh họa hai thành phần này tại $k=0$ và tại $k=6$. Để so sánh, cận tổng quát :eqref:`eq_mdl-nonnormal-power-bound` với các vector riêng đơn vị có $\kappa_2(\mathbf{V})=80$ và dự đoán $\|\mathbf{M}^6\|_2\le 80\cdot 0.9^6\approx 42.5$. Cận này đúng, dù khá dè dặt khi lớn gấp bốn lần so với đỉnh thực tế là $10.8$.

<!--en:6a84b1a9-->
![Sự tăng trưởng của $\mathbf M^k\mathbf e_2$ trước khi suy giảm. Bên trái: tại $k=0$, vector đơn vị $\mathbf e_2$ là hiệu của hai thành phần riêng có độ dài khoảng 40 gần như triệt tiêu nhau. Bên phải: sáu bước sau, hai thành phần đã suy giảm theo $0.9^6$ và $0.8^6$, phá vỡ sự triệt tiêu và tạo ra một vector dài gấp hơn mười lần. Trục tung được kéo giãn khoảng 30 lần; nếu vẽ đúng tỷ lệ, $\mathbf v_1$ và $\mathbf v_2$ chỉ lệch nhau $1.4^\circ$.](../img/mdl-la-transient-cancel.svg)

<!--en:1e27a491-->
Hãy kiểm tra tính toán này bằng phương pháp số và so sánh $\mathbf{M}$ với ma trận đường chéo $\boldsymbol{\Lambda}=\operatorname{diag}(0.9,0.8)$, ma trận có cùng các trị riêng nhưng là ma trận chuẩn tắc.

<!--en:aadf0122-->
Khi biểu diễn theo các vector riêng đơn vị, $\mathbf{e}_2$ mang hai hệ số có độ lớn khoảng $40$, khớp với độ dài của $40\mathbf{v}_1$ và $\mathbf{v}_2$. Chuẩn phổ $\|\mathbf{M}^k\|_2$ vọt lên tới $10.8$ tại $k=6$, trong khi $\|\boldsymbol{\Lambda}^k\|_2$ không bao giờ vượt quá giá trị khởi đầu là $1$. Dù hai ma trận có cùng các trị riêng, ma trận chuẩn tắc co lại ngay từ bước đầu tiên còn ma trận phi chuẩn tắc tăng gấp hơn mười lần trước khi suy giảm. Phần bên trái của :numref:`fig_mdl-la-transient-growth` vẽ cả hai quỹ đạo trên thang logarit; sau khi qua đỉnh, cả hai đường cong rốt cuộc đều đi xuống với cùng hệ số góc $\log 0.9$, đúng như công thức Gelfand đảm bảo.

<!--en:9b516838-->
![Bên trái: $\|\mathbf M^k\|_2$ và $\|\boldsymbol\Lambda^k\|_2$ ứng với cùng các trị riêng 0.9 và 0.8; ma trận $\mathbf M$ vọt lên 10.8 tại $k=6$ trước khi cả hai đường cong suy giảm với hệ số góc $\log 0.9$. Bên phải: các giả phổ mức $\varepsilon$ với $\varepsilon=0.05,0.1,0.2,0.4$; quanh ma trận chuẩn tắc $\boldsymbol\Lambda$ chúng chỉ là các đĩa bán kính $\varepsilon$, trong khi quanh $\mathbf M$ chúng phình vượt xa đường tròn đơn vị.](../img/mdl-la-transient-growth.svg)

<!--en:25473ad4-->
### Giả phổ

<!--en:57f5db21-->
Tiểu mục này bổ sung một công cụ chẩn đoán tính phi chuẩn tắc chứ không đưa ra hiện tượng mới, nên có thể bỏ qua trong lần đọc đầu. Ngoài tăng trưởng quá độ, triệu chứng thứ hai của tính phi chuẩn tắc là độ nhạy cực lớn của các trị riêng trước những nhiễu nhỏ. Để làm lộ rõ độ nhạy đó, *giả phổ mức $\varepsilon$* thu thập mọi số phức trở thành trị riêng của $\mathbf{A}+\mathbf{E}$ ứng với một nhiễu $\mathbf{E}$ nào đó có chuẩn phổ không quá $\varepsilon$. Thuận tiện thay, cùng tập hợp đó có thể được tính trực tiếp từ *toán tử giải* $(z\mathbf{I}-\mathbf{A})^{-1}$:

<!--en:dd534921-->
trong đó chuẩn của toán tử giải được quy ước bằng vô cùng tại chính các trị riêng của $\mathbf{A}$. Chứng minh sự tương đương giữa hai mô tả này là nội dung của Bài tập :exref:`ex_mdl-eigendecomposition-pseudospectra-transient-growth`. Với ma trận chuẩn tắc, chuẩn của toán tử giải tại $z$ đơn giản là nghịch đảo khoảng cách từ $z$ tới trị riêng gần nhất, nên $\Lambda_\varepsilon(\mathbf{A})$ chỉ là hợp của các đĩa bán kính $\varepsilon$ quanh các trị riêng. Với ma trận phi chuẩn tắc như $\mathbf{M}$, chuẩn của toán tử giải có thể lớn hơn rất nhiều, như ta có thể kiểm tra tại $z=1$ trên đường tròn đơn vị.

<!--en:d13b722a-->
Đối với $\boldsymbol{\Lambda}$, chuẩn của toán tử giải bằng $10$, tức nghịch đảo của khoảng cách $0.1$ từ $1$ tới trị riêng $0.9$. Đối với $\mathbf{M}$, nó vọt lên tới $200.3$: chỉ một nhiễu rất nhỏ cỡ $1/200.3\approx 0.005$ đã đẩy một trị riêng của $\mathbf{M}$ ra tới đường tròn đơn vị, trong khi $\boldsymbol{\Lambda}$ đòi hỏi một nhiễu lớn gấp hai mươi lần, cỡ $0.1$ (phần bên phải của :numref:`fig_mdl-la-transient-growth`). Vì sai số làm tròn dấu phẩy động đóng vai trò như một nhiễu nhỏ lên các phần tử ma trận, các trị riêng tính bằng phương pháp số của một ma trận phi chuẩn tắc mạnh có thể thiếu chính xác đến bất ngờ. :numref:`sec_mdl-linear-algebra-further-reading` tiếp tục mạch nội dung này với định lý ma trận Kreiss.

<!--en:430b18b7-->
### Tích các ma trận Jacobi

<!--en:0f25ecc4-->
Cho tới đây ta mới chỉ nhân lặp đi lặp lại một vector với *cùng* một ma trận. Mạng nơ-ron hồi tiếp (:numref:`sec_bptt`) phá vỡ ngay cả giả thiết đó. Một tầng hồi tiếp cập nhật trạng thái ẩn theo công thức $\mathbf{h}_t=\phi(\mathbf{W}\mathbf{h}_{t-1}+\cdots)$, sử dụng cùng ma trận trọng số $\mathbf{W}$ ở mọi bước, thế nhưng lan truyền ngược theo thời gian lại nhân gradient với dãy ma trận Jacobi theo từng bước $\mathbf{D}_t=\partial\mathbf{h}_t/\partial\mathbf{h}_{t-1}$:

<!--en:374b355b-->
Vì hàm phi tuyến $\phi$ được tính tại một trạng thái ẩn khác nhau ở mỗi bước thời gian, các ma trận Jacobi $\mathbf{D}_1,\ldots,\mathbf{D}_T$ là những ma trận khác nhau, và lý thuyết về lũy thừa của một ma trận đơn lẻ không còn áp dụng được nữa.

<!--en:959ff8d5-->
Thực vậy, bán kính phổ của từng nhân tử riêng lẻ hoàn toàn không cho ta biết điều gì về tích của chúng. Hãy xét hai ma trận cỡ $2\times 2$

<!--en:c04b4aa4-->
Cả $\mathbf{D}_1$ lẫn $\mathbf{D}_2$ đều lũy linh với $\rho=0$, nên mọi lũy thừa của từng ma trận đều triệt tiêu ngay ở bước thứ hai. Thế nhưng tích của chúng lại có $\rho=4$: $\mathbf{D}_1$ sao chép tọa độ thứ hai sang tọa độ thứ nhất đồng thời nhân đôi nó, rồi $\mathbf{D}_2$ sao chép ngược trở lại và nhân đôi thêm lần nữa.

<!--en:a8f2515a-->
Vì thế, sẽ rất hữu ích nếu phân biệt rạch ròi ba đại lượng khác nhau khi nghiên cứu các ánh xạ tuyến tính lặp. *Bán kính phổ* cho biết tốc độ tăng trưởng tiệm cận của các lũy thừa của một ma trận cố định. *Chuẩn phổ* chặn mọi tích hữu hạn của các ma trận thay đổi, bởi tính dưới nhân cho $\|\mathbf{D}_T\cdots\mathbf{D}_1\|_2\le\prod_t\|\mathbf{D}_t\|_2$ (trong ví dụ của chúng ta, $4\le 2\cdot 2$). Cuối cùng, *số mũ Lyapunov lớn nhất*

<!--en:f2ae87c8-->
đo tốc độ tăng trưởng logarit trung bình trên mỗi bước dọc theo một tích dài gồm các ma trận thay đổi. Khi các nhân tử là các ma trận ngẫu nhiên độc lập và có cùng phân phối, giới hạn này tồn tại với xác suất bằng một dưới những điều kiện nhẹ :cite:`Furstenberg.Kesten.1960`.

<!--en:fbe5d67d-->
Khi một gradient truyền ngược qua dãy ma trận Jacobi có $\mu>0$, nó tăng theo hàm mũ và bùng nổ; khi $\mu<0$, nó co lại theo hàm mũ và tiêu biến :cite:`bengio1994learning,Pascanu.Mikolov.Bengio.2013`. Hãy để ý rằng các biện pháp khắc phục tiêu chuẩn trong học sâu đều nhắm vào chuẩn và ma trận Jacobi thay vì trị riêng. Khởi tạo trực giao :cite:`Saxe.McClelland.Ganguli.2014` chọn ma trận trọng số trực giao để hệ truy hồi tuyến tính bảo toàn độ dài Euclid của mọi vector tại mọi bước, một đảm bảo mạnh hơn nhiều so với $\rho=1$. Gọt gradient giới hạn trực tiếp chuẩn của gradient ngay sau lan truyền ngược. Các kiến trúc có cổng như LSTM và GRU biến đổi chính các ma trận Jacobi, tạo ra những đường truyền mà dọc theo đó các hướng được chọn đi qua với hệ số xấp xỉ $1$ (:numref:`subsec_bptt-gradient-pathologies`).

<!--en:3f1f985e-->
### Ma trận ngẫu nhiên khi khởi tạo

<!--en:8c5e8c7e-->
Bán kính phổ và chuẩn phổ của các ma trận trọng số ngẫu nhiên trong một mạng nơ-ron vừa mới khởi tạo có độ lớn ra sao? Xét một ma trận $\mathbf{A}$ cỡ $n\times n$ gồm các phần tử Gauss chuẩn tắc độc lập, được gọi là *họ Ginibre* thực :cite:`Ginibre.1965`. Khi $n\to\infty$, các trị riêng sau khi co giãn theo hệ số $1/\sqrt{n}$ trải đều trên đĩa đơn vị trong mặt phẳng phức. Đây là *luật hình tròn*, được :citet:`Tao.Vu.2010` chứng minh tổng quát cho các phần tử độc lập, cùng phân phối có kỳ vọng bằng $0$ và phương sai bằng $1$. Luật hình tròn cho biết hầu hết các trị riêng nằm ở đâu, dù bản thân nó chưa loại trừ một vài điểm ngoại lai đi lạc. Một định lý riêng biệt khẳng định rằng không có điểm ngoại lai nào thoát ra ngoài đường tròn đơn vị, nên $\rho(\mathbf{A})/\sqrt{n}\to 1$ với xác suất bằng một :cite:`Geman.1986`.

<!--en:7a366850-->
Chuẩn phổ lại hành xử hoàn toàn khác: $\|\mathbf{A}\|_2/\sqrt{n}\to 2$ :cite:`Yin.Bai.Krishnaiah.1988`. Đây là trường hợp đặc biệt của luật Marchenko–Pastur (:numref:`subsec_mdl-sample-covariance-mp`) tại tỷ lệ khung $c=1$: trị riêng lớn nhất của $\tfrac1n\mathbf{A}^\top\mathbf{A}$ hội tụ về biên trên $(1+\sqrt{c})^2=4$, còn $\|\mathbf{A}\|_2^2$ đơn giản là $n$ lần trị riêng đó. Ngay ở $n=1000$, chỉ một lần lấy mẫu ngẫu nhiên đã nằm sát cạnh cả hai giới hạn tiệm cận.

<!--en:aac88fc8-->
Khi $n$ lớn, bán kính phổ rơi vào phạm vi vài phần trăm quanh $\sqrt{n}$ trong khi độ kéo giãn lớn nhất nằm sát $2\sqrt{n}$: một ma trận Gauss ngẫu nhiên kéo giãn một số vector xa gấp đôi so với những gì các trị riêng của nó khiến ta kỳ vọng. Các lược đồ khởi tạo tiêu chuẩn chia trọng số ngẫu nhiên cho $\sqrt{\textrm{fan-in}}$ vì một lý do hoàn toàn khác. Với các phần tử có phương sai $1/n$, ta thu được $\mathbb{E}\|\mathbf{A}\mathbf{x}\|^2=\|\mathbf{x}\|^2$ với mọi vector cố định $\mathbf{x}$, nên bình phương độ dài được bảo toàn theo trung bình. Bán kính phổ nằm gần $1$ chỉ là hệ quả phụ, và như :numref:`subsec_mdl-jacobian-products` đã chỉ ra, nó không kiểm soát được tích của các ma trận khác nhau. Đáng ngạc nhiên là một tích dài gồm các ma trận độc lập với đúng tỷ lệ co giãn này lại *làm co* một vector điển hình, dẫn đến $\mu<0$, mặc dù từng nhân tử riêng lẻ đều bảo toàn bình phương độ dài theo trung bình. Nguyên nhân nằm ở tính lõm của hàm logarit: với vector đơn vị $\mathbf{x}$, kỳ vọng của $\log\|\mathbf{A}\mathbf{x}\|^2$ nhỏ hơn nghiêm ngặt so với logarit của kỳ vọng của $\|\mathbf{A}\mathbf{x}\|^2$ (vốn bằng $\log 1 = 0$), mà chính các giá trị logarit mới cộng dồn dọc theo một tích sâu (Bài tập :exref:`ex_mdl-eigendecomposition-lyapunov-random-products`).

<!--en:167805fb-->
Cả ma trận phi chuẩn tắc $\mathbf{M}$ lẫn ma trận Gauss ngẫu nhiên đều dẫn tới cùng một kết luận: trị riêng cho biết rất ít về mức độ một ma trận kéo giãn các vector qua một số hữu hạn bước, và với ma trận chữ nhật thì trị riêng thậm chí còn không tồn tại. Để đo trực tiếp độ kéo giãn cho bất kỳ ma trận nào với hình dạng bất kỳ, tiếp theo ta chuyển sang các giá trị suy biến trong :numref:`sec_mdl-svd-low-rank`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:3e86da7d-->
Ngay cả khi không phân tích nhân tử ma trận, các đĩa Gershgorin vẫn định vị được các trị riêng trực tiếp từ các phần tử của nó, và phép lặp lũy thừa trích xuất cặp trị riêng–vector riêng trội với tốc độ cấp số nhân $|\lambda_2/\lambda_1|$, chính là cơ chế đứng sau PageRank. Bán kính phổ $\rho(\mathbf{A})$ chỉ chi phối tốc độ dài hạn của các lũy thừa của một ma trận cố định chứ không hơn: một ma trận phi chuẩn tắc có thể tăng vọt đáng kể trước khi suy giảm, và các trị riêng của từng nhân tử riêng lẻ không tiết lộ điều gì về tích của các ma trận thay đổi. Đối với tích của các ánh xạ thay đổi, chuẩn phổ chặn các bước hữu hạn còn số mũ Lyapunov lớn nhất cho biết tốc độ dài hạn trung bình. Một ma trận Gauss ngẫu nhiên cỡ $n\times n$ tại thời điểm khởi tạo làm cho khoảng cách giữa trị riêng và độ kéo giãn trở nên cụ thể: bán kính phổ của nó xấp xỉ $\sqrt{n}$, trong khi chuẩn phổ của nó xấp xỉ $2\sqrt{n}$.

<!--en:2294243a-->
## Bài tập

<!--en:360736b9-->
1. **Bán kính phổ và chuẩn ma trận.** Bán kính phổ chặn dưới mọi lũy thừa của một ma trận, và với ma trận chuẩn tắc thì nó đồng thời chặn trên các lũy thừa đó.
    1. Hãy chứng minh rằng $\rho(\mathbf{A})\le\|\mathbf{A}^k\|_2^{1/k}$ với mọi ma trận vuông $\mathbf{A}$ và mọi $k\ge1$.
    1. Chuỗi đẳng thức :eqref:`eq_mdl-normal-power-norm` sử dụng hai tính chất mà chưa chứng minh. Hãy chứng minh rằng $\|\mathbf{U}\mathbf{X}\mathbf{U}^*\|_2=\|\mathbf{X}\|_2$ với mọi ma trận unita $\mathbf{U}$ và mọi ma trận vuông $\mathbf{X}$, đồng thời chuẩn phổ của một ma trận đường chéo bằng mô-đun lớn nhất của các phần tử trên đường chéo.
    1. Hãy chứng minh chiều đảo của :eqref:`eq_mdl-normal-power-norm` không đúng: tìm một ma trận cỡ $3\times3$ không chuẩn tắc nhưng thỏa mãn $\|\mathbf{A}^k\|_2=\rho(\mathbf{A})^k$ với mọi $k\ge1$.
    1. Cho trước $t>0$, hãy dựng một ma trận chéo hóa được cỡ $2\times2$ có bán kính phổ bằng $1/2$ và $\|\mathbf{A}\|_2>t$.
   :exlabel:`ex_mdl-eigendecomposition-spectral-radius-norms`

<!--en:97b33b61-->
1. [code] **Tốc độ hội tụ của phép lặp lũy thừa.** Gọi $\mathbf{S}$ là ma trận trong :numref:`fig_mdl-la-power-iter`.
    1. Theo :eqref:`eq_mdl-power-iter`, độ lệch hướng giữa vector lặp và $\mathbf{v}_1$ suy giảm với tốc độ $|\lambda_2/\lambda_1|=1/3$. Cần bao nhiêu bước lặp để giảm độ lệch đó đi $100$ lần?
    1. Cho $\mathbf{A}$ là ma trận đối xứng với vector riêng đơn vị $\mathbf{v}_1$ ứng với $\lambda_1$, và đặt $\mathbf{x}=\mathbf{v}_1+\delta\mathbf{u}$ với vector đơn vị $\mathbf{u}$ trực giao với $\mathbf{v}_1$. Hãy chứng minh rằng thương Rayleigh trong :numref:`subsec_mdl-rayleigh` thỏa mãn $R(\mathbf{x})-\lambda_1=O(\delta^2)$, không có số hạng bậc nhất theo $\delta$. Từ đó suy ra thương Rayleigh của các vector lặp lũy thừa tiến tới $\lambda_1$ với tốc độ nào? Lập luận trên đã sử dụng giả thiết $\mathbf A$ đối xứng ở bước nào?
    1. Hãy lặp lại thí nghiệm trong :numref:`fig_mdl-la-power-iter` cho ma trận $\left(\begin{smallmatrix}1&0.1\\0.1&1\end{smallmatrix}\right)$, vốn có cùng các vector riêng như $\mathbf S$ và có các trị riêng 1.1 và 0.9, xuất phát từ một vector ngẫu nhiên. Hãy vẽ sin của góc hợp với $\mathbf v_1$ và sai số của thương Rayleigh trên thang logarit trong 30 bước. Hãy dự đoán cả hai hệ số góc cũng như số bước mà mỗi sai số cần để co lại 100 lần, và giải thích vì sao ma trận này hội tụ chậm hơn $\mathbf S$ rất nhiều.
   :exlabel:`ex_mdl-eigendecomposition-power-iteration-rates`

<!--en:0a32180b-->
1. [code] **Giả phổ và tăng trưởng quá độ.** ● Gọi $\mathbf{M}$ là ma trận phi chuẩn tắc :eqref:`eq_mdl-nonnormal-example` và $\boldsymbol\Lambda=\operatorname{diag}(0.9,0.8)$ là ma trận chuẩn tắc có cùng các trị riêng như trong :numref:`subsec_mdl-transient-growth`.
    1. Hãy chứng minh hai tập hợp trong :eqref:`eq_mdl-pseudospectrum` bằng nhau. Trước hết hãy chỉ ra rằng $\|(z\mathbf I-\mathbf A)^{-1}\|_2=1/\sigma_{\min}(z\mathbf I-\mathbf A)$, trong đó $\sigma_{\min}(\mathbf X)=\min_{\|\mathbf x\|=1}\|\mathbf X\mathbf x\|$. Với chiều bao hàm thứ nhất, lấy hai vector đơn vị $\mathbf u$, $\mathbf v$ sao cho $(z\mathbf{I}-\mathbf{A})\mathbf{v}=\sigma\mathbf{u}$ với $\sigma=\sigma_{\min}(z\mathbf I-\mathbf A)$, rồi chứng minh $z$ là trị riêng của $\mathbf{A}+\sigma\mathbf{u}\mathbf{v}^*$. Với chiều ngược lại, hãy áp dụng $(z\mathbf I-\mathbf A)\mathbf x=\mathbf E\mathbf x$ cho một vector riêng $\mathbf x$ của $\mathbf A+\mathbf E$. Dựa vào các chuẩn toán tử giải đã in trong :numref:`subsec_mdl-pseudospectra`, cần một nhiễu lớn bao nhiêu để biến $z=1$ thành trị riêng của ma trận nhiễu từ $\mathbf{M}$, và lớn bao nhiêu đối với $\boldsymbol\Lambda$?
    1. Giả sử $\|\mathbf{A}^k\|_2\le K_0$ với mọi $k\ge0$. Hãy chứng minh rằng khi $|z|>1$, chuỗi $\sum_{k\ge0}\mathbf{A}^k/z^{k+1}$ hội tụ về $(z\mathbf{I}-\mathbf{A})^{-1}$, từ đó suy ra rằng

       $$
       \sup_{k\ge0}\|\mathbf{A}^k\|_2\;\ge\;K(\mathbf{A})=\sup_{|z|>1}\,(|z|-1)\,\|(z\mathbf{I}-\mathbf{A})^{-1}\|_2 .
       $$

       Đại lượng $K(\mathbf{A})$ được gọi là hằng số Kreiss. Hãy phát biểu lại cận trên theo ngôn ngữ giả phổ: nếu $\Lambda_\varepsilon(\mathbf{A})$ chứa một điểm nằm cách đường tròn đơn vị một khoảng $\delta$ về phía ngoài, thì một lũy thừa nào đó của $\mathbf{A}$ phải có chuẩn lớn ít nhất bằng bao nhiêu?
    1. Hãy tính số trị $K(\mathbf{M})$ trên một lưới điểm $z$ thỏa mãn $|z|>1$, rồi so sánh nó với giá trị lớn nhất của $\|\mathbf{M}^k\|_2$ được in trong :numref:`subsec_mdl-transient-growth`. Hãy tìm $K(\boldsymbol\Lambda)$ bằng tay.
   :exlabel:`ex_mdl-eigendecomposition-pseudospectra-transient-growth`

<!--en:3196912e-->
1. [code] **Giảm chấn trong PageRank.** ● Cho $\mathbf{P}$ là ma trận ngẫu nhiên theo cột cỡ $n\times n$ và $\mathbf{G}=\alpha\mathbf{P}+(1-\alpha)\tfrac1n\mathbf{1}\mathbf{1}^\top$ với $0<\alpha<1$ là ma trận có giảm chấn trong :numref:`subsec_mdl-pagerank`.
    1. Giả sử $\mathbf{P}\mathbf{x}=\lambda\mathbf{x}$. Hãy chứng minh rằng $\mathbf{1}^\top\mathbf{x}=0$ bất cứ khi nào $\lambda\neq1$, và $\mathbf{G}\mathbf{x}=\alpha\lambda\mathbf{x}$ bất cứ khi nào $\mathbf{1}^\top\mathbf{x}=0$.
    1. Trị riêng $1$ của $\mathbf{P}$ có thể là nghiệm bội, chẳng hạn khi các liên kết tách thành những cụm rời nhau. Bạn có thể sử dụng tính chất rằng mọi ma trận ngẫu nhiên theo cột $\mathbf P$ đều có một vector riêng không âm ứng với trị riêng 1 (một phân phối dừng). Hãy chứng minh rằng các vector $\mathbf{x}$ thuộc không gian riêng này thỏa mãn $\mathbf{1}^\top\mathbf{x}=0$ tạo thành một không gian con có số chiều nhỏ hơn số chiều của không gian riêng đúng một đơn vị. Từ đó kết luận rằng với $\mathbf{P}$ chéo hóa được, các trị riêng của $\mathbf{G}$ là $1$ và $\alpha\lambda_2(\mathbf{P}),\ldots,\alpha\lambda_n(\mathbf{P})$, qua đó thu được cận $|\lambda_2(\mathbf{G})|\le\alpha$ của :citet:`Haveliwala.Kamvar.2003`.
    1. Bốn trang liên kết thành một chu trình $1\to2\to3\to4\to1$. Hãy tìm các trị riêng của ma trận liên kết $\mathbf{P}$ tương ứng. Vì sao phép lặp lũy thừa không giảm chấn bắt đầu từ trang $1$ không bao giờ hội tụ?
    1. Với $\alpha=0.85$ và chu trình ở câu (c), hãy chạy phép lặp lũy thừa trên $\mathbf{G}$ bắt đầu từ trang $1$, và đếm số bước lặp cho tới khi khoảng cách $\ell_1$ tới phân phối dừng giảm xuống dưới $10^{-8}$. Hãy so sánh kết quả với dự đoán $0.85^k\le10^{-8}$ từ câu (b).
    1. Hãy kiểm tra bằng tính toán số trên ví dụ ba trang trong :numref:`subsec_mdl-pagerank` rằng các trị riêng của $\mathbf G$ bằng $\alpha$ nhân với các trị riêng của $\mathbf P$, ngoại trừ trị riêng 1, và phân phối dừng dịch chuyển từ $(0.3,0.4,0.3)$ sang khoảng $(0.303,0.394,0.303)$. Vì sao giảm chấn lại kéo phân phối dừng về phía phân phối đều?
   :exlabel:`ex_mdl-eigendecomposition-pagerank-damping`

<!--en:693ae722-->
1. [code] **Số mũ Lyapunov của các tích ngẫu nhiên.** ●● Cho $\mathbf{D}_1,\mathbf{D}_2,\ldots$ là các ma trận độc lập cỡ $n\times n$ có các phần tử độc lập tuân theo $\mathcal{N}(0,1/n)$, một mô hình tuyến tính cho các ma trận Jacobi của mạng sâu khi khởi tạo theo số đầu vào, và gọi $\mathbf{x}_0$ là một vector đơn vị. Theo :numref:`subsec_mdl-random-matrices`, mỗi nhân tử có bán kính phổ xấp xỉ $1$ khi $n$ lớn. :numref:`subsec_mdl-jacobian-products` tóm tắt mức tăng trưởng của tích bằng số mũ Lyapunov lớn nhất

   $$
   \mu=\lim_{T\to\infty}\frac1T\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|,
   $$

   giới hạn này tồn tại với xác suất bằng một theo định lý Furstenberg và Kesten.
    1. Hãy chứng minh rằng $\mathbb{E}\|\mathbf{D}\mathbf{x}\|^2=\|\mathbf{x}\|^2$ với mọi vector cố định $\mathbf{x}$, nghĩa là cách co giãn này bảo toàn chuẩn bình phương theo trung bình.
    1. Đặt $\mathbf{u}_0=\mathbf{x}_0$ và $\mathbf{u}_t=\mathbf{x}_t/\|\mathbf{x}_t\|$ cho dãy lặp $\mathbf{x}_t=\mathbf{D}_t\cdots\mathbf{D}_1\mathbf{x}_0$. Khi biết trước $\mathbf{D}_1,\ldots,\mathbf{D}_{t-1}$, đại lượng $n\|\mathbf{D}_t\mathbf{u}_{t-1}\|^2$ tuân theo phân phối gì? Hãy dùng câu trả lời đó để biểu diễn $\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|$ thành tổng các số hạng độc lập. Với $\mathbb{E}\log\chi^2_n=\psi(n/2)+\log2$, trong đó $\psi$ là hàm digamma, hãy suy ra công thức dạng đóng của :citet:`Cohen.Newman.1984`

       $$
       \mu=\tfrac12\bigl(\psi(n/2)+\log2-\log n\bigr).
       $$

    1. Hãy chứng minh rằng $\mu<0$ với mọi $n$, mặc dù câu (a) đúng. Hãy tính $\mu$ ở dạng đóng khi $n=1$, sử dụng $\psi(1/2)=-\gamma_{\textrm{E}}-2\log2$ với hằng số Euler $\gamma_{\textrm{E}}\approx0.5772$. Sử dụng khai triển $\psi(x)=\log x-\tfrac1{2x}+O(x^{-2})$, hãy chứng minh rằng $\mu\approx-1/(2n)$ khi $n$ lớn.
    1. Hãy mô phỏng $T=10^4$ bước kèm tái chuẩn hóa cho $n\in\{1,2,5,50\}$, rồi so sánh số mũ đo được với câu (b) cũng như với logarit của bán kính phổ và của giá trị suy biến lớn nhất của từng nhân tử đơn lẻ. Một đầu vào điển hình sẽ co lại theo hệ số bao nhiêu khi đi qua mạng tuyến tính có độ rộng $50$ và độ sâu $100$ với cách khởi tạo này? Phép so sánh đó nói lên điều gì về ba đại lượng trong :numref:`subsec_mdl-jacobian-products`?
   :exlabel:`ex_mdl-eigendecomposition-lyapunov-random-products`

<!--en:fb71d175-->
[Thảo luận](https://d2l.discourse.group/t/36876)

<!--en:6a644630-->
Phổ trong thực tế<br>**đĩa Gershgorin · phép lặp lũy thừa và PageRank · tăng trưởng quá độ phi chuẩn tắc · tích ma trận Jacobi · ma trận ngẫu nhiên**

<!--en:363792c5-->
::: {.slide title="Ma trận hàng tỷ hàng và những trị riêng gây hiểu nhầm"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:02f75663-->
- **Quy mô lớn ngăn cản phân tích nhân tử $O(n^3)$:** Ở quy mô web hoặc LLM, chỉ các tích ma trận–vector $\mathbf{A}\mathbf{v}$ mới đủ khả thi về chi phí.

<!--en:faea6a4b-->
- **Tăng trưởng quá độ ở số bước hữu hạn:** Ngay cả khi mọi $|\lambda_i| < 1$, lũy thừa phi chuẩn tắc $\|\mathbf{M}^k\|_2$ vẫn có thể phình gấp mười lần trước khi suy giảm.

<!--en:5518b10c-->
- **Ma trận Jacobi thay đổi trong BPTT:** Lan truyền ngược qua mạng hồi tiếp nhân $T$ ma trận khác nhau $\mathbf{D}_1^\top\cdots\mathbf{D}_T^\top$, nơi từng trị riêng riêng lẻ không đảm bảo điều gì.

<!--en:75657658-->
::: {.slide title="Đĩa Gershgorin chặn các trị riêng ngay từ phần tử ma trận"}

<!--en:f76e120b-->
[Định vị trị riêng]{.kicker}

<!--en:debe8bad-->
- **Đĩa tổng hàng:** Với mỗi hàng $i$ của $\mathbf{A}$, xác định đĩa $\mathcal{D}_i$ có tâm $a_{ii}$ và bán kính $r_i = \sum_{j \neq i} |a_{ij}|$.

<!--en:3b253ada-->
- **Chứng minh ba dòng:** Nếu $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ và $|v_i| = \max_j |v_j| > 0$, hàng $i$ cho $(\lambda - a_{ii})v_i = \sum_{j \neq i} a_{ij}v_j$, suy ra:
  $$|\lambda - a_{ii}| \le \sum_{j \neq i} |a_{ij}|\,\frac{|v_j|}{|v_i|} \le r_i$$

<!--en:4068d52a-->
- **Thành phần liên thông và tính trội đường chéo:** Một hợp tách rời gồm $m$ đĩa nhốt đúng $m$ trị riêng; nếu $a_{ii} > r_i$ với mọi $i$ thì $0 \notin \bigcup_i \mathcal{D}_i$, nên $\mathbf{A}$ khả nghịch (và xác định dương nếu đối xứng).

<!--en:6b25c62d-->
::: {.slide title="Kiểm chứng đĩa Gershgorin trên ma trận 3×3"}

<!--en:f76e120b-2-->
[Định vị trị riêng]{.kicker}

<!--en:2d7278cd-->
Với $\mathbf{A} = \left(\begin{smallmatrix}4&1&0\\-1&4&0.5\\0.5&0&1\end{smallmatrix}\right)$, hai đĩa chồng lấp quanh tâm $4$ nhốt cặp nghiệm phức $3.99 \pm 0.96i$, còn đĩa cô lập quanh tâm $1$ nhốt trị riêng $1.03$:

<!--en:21d294f6-->
**Độ gần chặt:** Cặp trị riêng phức nằm cách tâm $4$ một khoảng $0.96$, gần như chạm tới biên bán kính $1$ của đĩa thứ nhất.

<!--en:94379014-->
::: {.slide title="Phép lặp lũy thừa trích xuất cặp trị riêng–vector riêng trội"}

<!--en:69eb0e75-->
[Tính trị riêng ở quy mô lớn]{.kicker}

<!--en:6d55e295-->
- **Nhân lặp và chuẩn hóa:** Khi $|\lambda_1| > |\lambda_2| \ge \cdots \ge |\lambda_n|$ và $\mathbf{v}_0 = \sum_i c_i\mathbf{v}_i$ có $c_1 \neq 0$, đặt $\lambda_1^k$ làm nhân tử chung cho:
  $$\mathbf{A}^k\mathbf{v}_0 = \lambda_1^k\Bigl(c_1\mathbf{v}_1 + \sum_{i \ge 2} c_i\Bigl(\frac{\lambda_i}{\lambda_1}\Bigr)^k \mathbf{v}_i\Bigr)$$

<!--en:905f40ba-->
- **Tốc độ hội tụ hướng tuyến tính ($|\lambda_2/\lambda_1|^k$):** Chuẩn hóa $\mathbf{v}_{k+1} = \mathbf{A}\mathbf{v}_k / \|\mathbf{A}\mathbf{v}_k\|$ giúp gióng $\mathbf{v}_k$ theo $\mathbf{v}_1$ với tốc độ cấp số nhân $|\lambda_2/\lambda_1|$ ($1/3$ mỗi bước trên ma trận $\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$).

<!--en:9d267347-->
- **Tốc độ Rayleigh bình phương ($|\lambda_2/\lambda_1|^{2k}$):** Với ma trận đối xứng $\mathbf{A}$, các vector riêng trực giao khiến sai số góc $\delta$ chỉ làm lệch $R(\mathbf{v}_k)$ một lượng $O(\delta^2)$ ($1/9$ mỗi bước trên $\mathbf{S}$).

<!--en:d9168e09-->
::: {.slide title="Phép lặp lũy thừa trong mã nguồn và khi nào thất bại"}

<!--en:9a5869a5-->
[Phép lặp lũy thừa]{.kicker}

<!--en:0617b8d9-->
Trên một ma trận dương cỡ $5 \times 5$, 200 bước lặp lũy thừa khôi phục $|\lambda_1|$ chính xác tới 10 chữ số thập phân, trong khi các ma trận có cặp trị riêng lớn nhất liên hợp phức không bao giờ hội tụ về hướng:

<!--en:2c28ae53-->
**Ma trận dương so với ma trận Gauss:** Qua $10{,}000$ lần lấy mẫu ngẫu nhiên cỡ $5 \times 5$, các ma trận dương phân phối đều có trị riêng thực trội nghiêm ngặt trong $100\%$ số trường hợp (tỷ số khoảng cách phổ trong khoảng $0.14$–$0.37$), trong khi các ma trận Gauss chuẩn tắc có cặp trị riêng trội phức trong khoảng $\sim 40\%$ số trường hợp, khiến tỷ số chuẩn dao động mãi mãi.

<!--en:27aac536-->
::: {.slide title="PageRank và định lý Perron–Frobenius"}

<!--en:4c92166b-->
[Vector riêng quy mô web]{.kicker}

<!--en:e579a3e5-->
- **Perron–Frobenius:** Mọi ma trận dương nghiêm ngặt đều có một trị riêng thực, duy nhất và trội nghiêm ngặt $\lambda_1 = \rho(\mathbf{A})$ đi kèm một vector riêng dương.

<!--en:00a3ec43-->
- **Ma trận Google có giảm chấn ($\alpha = 0.85$):** Pha trộn ma trận ngẫu nhiên theo cột $\mathbf{P}$ với phép dịch chuyển tức thời đều theo công thức $\mathbf{G} = \alpha\mathbf{P} + (1-\alpha)\tfrac{1}{n}\mathbf{1}\mathbf{1}^\top$ giúp phá vỡ ngõ cụt và chu trình, chặn $|\lambda_2(\mathbf{G})| \le 0.85$.

<!--en:a0b7fd87-->
- **Lượt quét thưa:** Tính $\mathbf{G}\mathbf{p} = \alpha\mathbf{P}\mathbf{p} + \tfrac{1-\alpha}{n}\mathbf{1}$ với chi phí $O(\text{edges})$.

<!--en:a9f1a7cf-->
::: {.slide title="Bán kính phổ chỉ chi phối giới hạn xa"}

<!--en:9248b6ab-->
[Phép lặp và tính ổn định]{.kicker}

<!--en:4888cdff-->
- **Công thức Gelfand:** $\rho(\mathbf{A}) = \max_i |\lambda_i| = \lim_{k\to\infty} \|\mathbf{A}^k\|^{1/k}$ chỉ ấn định tốc độ tiệm cận khi $k \to \infty$.

<!--en:235ccd88-->
- **Vì sao $\rho \le 1$ thất bại ở bước hữu hạn $k$:** Phép trượt $\mathbf{T}$ có $\rho = 1$ nhưng $\|\mathbf{T}^k\|_2 \sim k \to \infty$, còn khối $\mathbf{J}_2(0.99)$ có $\rho = 0.99 < 1$ nhưng vẫn vọt lên $37$ tại $k = 100$.

<!--en:614a4031-->
::: {.slide title="Ma trận chuẩn tắc so với khuếch đại phi chuẩn tắc"}

<!--en:77049e3b-->
[Ánh xạ chuẩn tắc và phi chuẩn tắc]{.kicker}

<!--en:1f9bb4bd-->
- **Chuẩn tắc ($\mathbf{A}^\top\mathbf{A} = \mathbf{A}\mathbf{A}^\top$):** Cơ sở riêng unita $\mathbf{A} = \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^*$ đảm bảo $\|\mathbf{A}^k\|_2 = \rho(\mathbf{A})^k$ tại mọi bước $k$.

<!--en:9f12ec49-->
- **Cận phi chuẩn tắc:** Khi các vector riêng không trực giao, $\|\mathbf{A}^k\|_2 \le \kappa_2(\mathbf{V})\rho(\mathbf{A})^k$.

<!--en:35e37ed0-->
- **Sự triệt tiêu bị tháo gỡ:** Các vector riêng gần song song ($\kappa_2(\mathbf{V}) \gg 1$) khiến các thành phần khổng lồ vốn triệt tiêu nhau tại $k = 0$ lệch nhịp dần ở bước hữu hạn $k$.

<!--en:6118cb1f-->
::: {.slide title="Tăng trưởng quá độ từ các vector riêng gần song song"}

<!--en:dbba610a-->
[Động lực học phi chuẩn tắc]{.kicker}

<!--en:ee57fef8-->
- **Các trị riêng phân biệt bên trong đĩa đơn vị:** $\mathbf{M} = \left(\begin{smallmatrix}0.9&4\\0&0.8\end{smallmatrix}\right)$ có $\lambda_1 = 0.9$ và $\lambda_2 = 0.8$, với hai vector riêng $\mathbf{v}_1 = (1, 0)$ và $\mathbf{v}_2 = (-40, 1)$ chỉ lệch nhau một góc $1.4^\circ$.

<!--en:8e39f269-->
- **Sự triệt tiêu bị tháo gỡ:** Viết $\mathbf{e}_2 = (0, 1) = 40\mathbf{v}_1 + \mathbf{v}_2$ cho ta:
  $$\mathbf{M}^k\mathbf{e}_2 = \begin{bmatrix}40(0.9^k - 0.8^k) \\ 0.8^k\end{bmatrix}$$

<!--en:47f4a7ef-->
- **Đỉnh gấp mười lần tại $k = 6$:** Vì $0.8^k$ suy giảm nhanh hơn $0.9^k$, hiệu số đạt đỉnh tại $\|\mathbf{M}^6\|_2 \approx 10.8$ trước khi suy giảm.

<!--en:8a6d6298-->
::: {.slide title="So sánh ma trận phi chuẩn tắc M với ma trận chuẩn tắc Λ bằng mã nguồn"}

<!--en:dbba610a-2-->
[Động lực học phi chuẩn tắc]{.kicker}

<!--en:5172015d-->
Dù $\mathbf{M} = \left(\begin{smallmatrix}0.9&4\\0&0.8\end{smallmatrix}\right)$ và $\boldsymbol{\Lambda} = \operatorname{diag}(0.9, 0.8)$ có chung chính xác các trị riêng, $\boldsymbol{\Lambda}^k$ co lại đơn điệu ngay từ bước 1 trong khi $\mathbf{M}^k$ khuếch đại gấp mười lần:

<!--en:5b4b919d-->
::: {.slide title="Giả phổ và độ nhạy của trị riêng"}

<!--en:f3abd0d1-->
[Chẩn đoán phi chuẩn tắc]{.kicker}

<!--en:39d21b5e-->
- **Giả phổ mức $\varepsilon$ ký hiệu $\Lambda_\varepsilon(\mathbf{A})$:** Tập hợp mọi $z \in \mathbb{C}$ là trị riêng của $\mathbf{A} + \mathbf{E}$ với một nhiễu nào đó thỏa mãn $\|\mathbf{E}\|_2 \le \varepsilon$, tương đương với nơi chuẩn của toán tử giải thỏa mãn:
  $$\|(z\mathbf{I} - \mathbf{A})^{-1}\|_2 \ge \frac{1}{\varepsilon}$$

<!--en:cb394462-->
- **Đĩa chuẩn tắc so với vùng phình phi chuẩn tắc:** Tại $z = 1$, $\|(\mathbf{I} - \boldsymbol{\Lambda})^{-1}\|_2 = 1/(1 - 0.9) = 10$, trong khi $\|(\mathbf{I} - \mathbf{M})^{-1}\|_2 = 200.3$: một nhiễu rất nhỏ cỡ $\varepsilon \approx 0.005$ đã đẩy một trị riêng của $\mathbf{M}$ ra đường tròn đơn vị.

<!--en:0c305e28-->
::: {.slide title="Tích các ma trận Jacobi thay đổi trong mạng hồi tiếp"}

<!--en:6e8ced2d-->
[Lan truyền ngược theo thời gian]{.kicker}

<!--en:c6bc1682-->
- **Ma trận Jacobi thay đổi trong BPTT:** Lan truyền ngược nhân $T$ ma trận theo từng bước khác nhau $\nabla_{\mathbf{h}_0}\mathcal{L} = \mathbf{D}_1^\top\mathbf{D}_2^\top\cdots\mathbf{D}_T^\top\nabla_{\mathbf{h}_T}\mathcal{L}$.

<!--en:51a52ce8-->
- **Bán kính phổ bằng không vẫn có thể bùng nổ:** Hai ma trận lũy linh $\mathbf{D}_1 = \left(\begin{smallmatrix}0&2\\0&0\end{smallmatrix}\right)$ và $\mathbf{D}_2 = \left(\begin{smallmatrix}0&0\\2&0\end{smallmatrix}\right)$ đều có $\rho = 0$, nhưng $\mathbf{D}_2\mathbf{D}_1 = \operatorname{diag}(0, 4)$ lại có $\rho = 4$ và bùng nổ theo $4^{T/2}$.

<!--en:2a03068a-->
::: {.slide title="Ba đại lượng cho ánh xạ tuyến tính lặp"}

<!--en:b054dd38-->
[Phân cấp tính ổn định]{.kicker}

<!--en:0dd4b945-->
- **Bán kính phổ $\rho(\mathbf{A})$:** Tốc độ tăng trưởng tiệm cận khi $k \to \infty$ của các lũy thừa của *một ma trận cố định*.

<!--en:f330e47e-->
- **Chuẩn phổ $\|\mathbf{A}\|_2 = \sigma_1$:** Độ kéo giãn lớn nhất trong 1 bước; chặn các tích hữu hạn $\|\mathbf{D}_T\cdots\mathbf{D}_1\|_2 \le \prod_t \|\mathbf{D}_t\|_2$.

<!--en:362b268a-->
- **Số mũ Lyapunov lớn nhất $\mu$:** Tốc độ mũ dài hạn $\lim_{T\to\infty}\frac{1}{T}\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|$ của các ma trận thay đổi.

<!--en:5fd65042-->
::: {.slide title="Ma trận trọng số ngẫu nhiên khi khởi tạo"}

<!--en:35911c1c-->
[Lý thuyết ma trận ngẫu nhiên]{.kicker}

<!--en:40ce8d1d-->
- **Luật hình tròn so với độ kéo giãn $2\times$:** Ma trận Gauss cỡ $n \times n$ có $\rho(\mathbf{A}) \approx \sqrt{n}$ nhưng độ kéo giãn cực đại đạt $\|\mathbf{A}\|_2 \approx 2\sqrt{n}$.

<!--en:bcc5f510-->
- **Nghịch lý tích sâu ($\mu < 0$):** Tỷ lệ khởi tạo theo số đầu vào $\mathcal{N}(0, 1/n)$ bảo toàn $\mathbb{E}\|\mathbf{D}\mathbf{x}\|^2 = \|\mathbf{x}\|^2$, nhưng tính lõm của hàm $\log$ khiến các tích sâu co lại với tốc độ $\mu \approx -1/(2n)$.

<!--en:7f1e7b86-->
::: {.slide title="Vì sao học sâu cần đến giá trị suy biến ở bước tiếp theo"}

<!--en:fc9c4e1c-->
[Cầu nối sang SVD]{.kicker}

<!--en:5718d64b-->
- **Bốn khoảng trống mà trị riêng không thể lấp đầy:** Các tầng chữ nhật ($m \neq n$), các phép trượt khiếm khuyết, tăng trưởng quá độ phi chuẩn tắc và khoảng chênh kéo giãn $2\times$ trong trọng số Gauss ngẫu nhiên.

<!--en:1a3806a6-->
- **Giải pháp từ SVD (§{sec_mdl-svd-low-rank}):** Hai cơ sở trực chuẩn riêng biệt cho đầu vào ($\mathbf{V}$) và đầu ra ($\mathbf{U}$) phân rã *mọi* ma trận thành các hệ số kéo giãn không âm $\sigma_1 \ge \sigma_2 \ge \cdots \ge 0$.

<!--en:c1b2f971-->
::: {.slide title="Kiểm tra khái niệm: đĩa Gershgorin, phép lặp lũy thừa và tính ổn định"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:548ea2c8-->
1. **Tính khả nghịch qua Gershgorin:** Dùng các đĩa Gershgorin để giải thích ngay vì sao $\mathbf{A} = \left(\begin{smallmatrix}5&-1&1\\2&6&-1\\0&1&4\end{smallmatrix}\right)$ chắc chắn khả nghịch mà không cần tính định thức.

<!--en:492f2992-->
2. **Tốc độ lặp lũy thừa:** Với ma trận đối xứng $\mathbf{S}$ có hai trị riêng $\lambda_1 = 3$ và $\lambda_2 = 1$, sai số thương Rayleigh $3 - R(\mathbf{v}_k)$ co lại theo hệ số bao nhiêu sau mỗi bước lặp lũy thừa?

<!--en:a6dbd879-->
3. **Bán kính phổ so với chuẩn phổ:** Điều kiện $\rho(\mathbf{A}) \le 1$ có đảm bảo rằng $\|\mathbf{A}^k\|_2$ luôn bị chặn với mọi $k \ge 1$ không? Hãy nêu một phản ví dụ cỡ $2 \times 2$.

<!--en:32f0878e-->
**Đáp án:**
**1.** Ba đĩa theo hàng có tâm lần lượt là $5, 6, 4$ và bán kính $2, 3, 1$; vì $a_{ii} > r_i$ ở mọi hàng nên tất cả các đĩa đều nằm hẳn trong miền $\operatorname{Re}(z) \ge 3 > 0$, do đó $0$ không thể là trị riêng và $\mathbf{A}$ khả nghịch.
**2.** Sai số hướng co lại theo hệ số $|\lambda_2/\lambda_1| = 1/3$ mỗi bước, còn sai số thương Rayleigh co lại với tốc độ bình phương $(1/3)^2 = 1/9$ mỗi bước.
**3.** Không: phép trượt khiếm khuyết $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ có $\rho(\mathbf{T}) = 1$, nhưng $\mathbf{T}^k = \left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ lại có $\|\mathbf{T}^k\|_2 \sim k \to \infty$.

<!--en:00ace665-->
::: {.slide title="Tóm tắt: phổ trong thực tế"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:e125323f-->
- **Định vị và trích xuất trị riêng:** Các đĩa Gershgorin chặn phổ trong thời gian $O(n^2)$, phép lặp lũy thừa hội tụ theo $|\lambda_2/\lambda_1|^k$, và hệ số giảm chấn PageRank khống chế $|\lambda_2(\mathbf{G})| \le 0.85$.

<!--en:abed2638-->
- **Tính ổn định vượt ra ngoài trị riêng:** Ma trận phi chuẩn tắc có thể tăng tới $\kappa_2(\mathbf{V})\rho(\mathbf{A})^k$, các ma trận Jacobi thay đổi trong BPTT đòi hỏi chuẩn phổ và cơ chế cổng, còn ma trận Gauss kéo giãn theo hệ số $2\sqrt{n}$.
