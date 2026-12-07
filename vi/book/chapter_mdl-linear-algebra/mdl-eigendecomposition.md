<!--en:57266ae0-->
# Phân rã trị riêng

<!--en:f32cc06a-->
Ở :numref:`sec_mdl-linear-maps`, ta đã hỏi một ma trận tác động lên không gian như thế nào khi được áp dụng một lần. Tuy nhiên, nhiều phép tính trong học máy lại áp dụng lặp đi lặp lại cùng một ma trận. Một mạng tuyến tính sâu với các tầng giống hệt nhau tính $\mathbf A^{50}\mathbf x$ sau 50 tầng, còn thuật toán hạ gradient trên hàm mục tiêu bậc hai nhân sai số của nó với cùng một ma trận cố định ở mỗi bước. Trong từng trường hợp, ta đều muốn biết tín hiệu sẽ tăng vọt, tắt dần hay ổn định lại, và quá trình đó diễn ra nhanh đến mức nào. Nhân trực tiếp các lũy thừa ma trận cho ta những con số, nhưng không giải thích được chúng.

<!--en:0639cfe4-->
Một bước đi ngẫu nhiên giữa hai trang web là phiên bản nhỏ nhất của câu hỏi này. Giả sử một người lướt web đang ở trang 1 sẽ ở lại trang 1 hoặc nhấp sang trang 2 với xác suất mỗi bên là $1/2$; từ trang 2, người đó ở lại với xác suất $3/4$ và quay về trang 1 với xác suất $1/4$. Gọi $\mathbf p_k$ là vector lưu xác suất có mặt ở mỗi trang sau $k$ lần nhấp chuột. Mỗi lần nhấp sẽ nhân vector này với một ma trận cố định,

<!--en:2c3b1c80-->
có các cột ghi lại xác suất nhấp chuột xuất phát từ từng trang nên mỗi cột có tổng bằng một. Bắt đầu tại trang 1 với $\mathbf p_0=(1,0)$, vài phân phối đầu tiên lần lượt là $(0.5,0.5)$, $(0.375,0.625)$, $(0.344,0.656)$ và $(0.336,0.664)$. Mức thay đổi co nhỏ lại sau mỗi lần nhấp, như thể bước đi ngẫu nhiên đang hội tụ dần về một phân phối cố định. Người lướt web sẽ ở đâu sau 50 lần nhấp, và phân phối hội tụ nhanh đến mức nào? Thuật toán PageRank đặt đúng câu hỏi đó cho toàn bộ mạng web.

<!--en:7d044185-->
Chìa khóa nằm ở việc viết lại vector ban đầu theo tọa độ của một vài hướng đặc biệt, gọi là các vector riêng, dọc theo đó ma trận chỉ tác động đơn giản như phép nhân với một con số. Trong hệ tọa độ đó, từng thành phần tiến triển độc lập theo một lũy thừa vô hướng $\lambda^k$.

<!--en:b70522ee-->
Ở :numref:`sec_linear-algebra`, ta đã gặp các vector riêng như những hướng mà ma trận chỉ kéo giãn: ma trận đối xứng $\mathbf S=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ kéo giãn $(1,1)$ theo hệ số 3 và $(1,-1)$ theo hệ số 1, đồng thời với mọi ma trận đối xứng ta đã có $\mathbf A^k\mathbf x=\sum_i c_i\lambda_i^k\mathbf v_i$. Tại đây ta bỏ yêu cầu đối xứng đi. Ta sẽ học cách tìm các trị riêng của một ma trận vuông bất kỳ, xem khi nào tồn tại đủ một bộ vector riêng và cấu trúc nào thay thế khi không đủ, rồi chứng minh vì sao tính đối xứng lại đảm bảo được nhiều tính chất mạnh mẽ đến vậy.

<!--en:7eca0eaa-->
Ba kết quả mang sức nặng lớn nhất: khai triển theo vector riêng :eqref:`eq_mdl-eig-power-expansion` của $\mathbf A^k\mathbf x$, định lý phổ và dạng toàn phương viết thành tổng có trọng số của các bình phương :eqref:`eq_mdl-quadform`. Người đọc đang vội có thể chuyển thẳng từ :numref:`subsec_mdl-diagonalization` sang :numref:`subsec_mdl-spectral-theorem`. Hai câu hỏi thực hành được để dành cho :numref:`sec_mdl-spectra-in-practice`: làm thế nào để định vị và tính các trị riêng khi ma trận có kích thước lớn, cùng những tình huống mà các trị riêng có thể đánh lừa ta. Xuyên suốt mục này ta tính toán bằng NumPy, với hàm `eig` tự động trả về các trị riêng phức bất cứ khi nào một ma trận thực có nghiệm phức.

<!--en:9e830aa9-->
## Trị riêng và chéo hóa

<!--en:bbd9d45a-->
### Vector riêng và trị riêng

<!--en:3fb5db39-->
Có những vector đầu vào chỉ bị co giãn bởi $\mathbf P$, hệt như thể cả ma trận chỉ là một con số duy nhất. Tác động $\mathbf P$ lên $(1,2)$ cho $\mathbf P(1,2)=(\tfrac12+\tfrac12,\ \tfrac12+\tfrac32)=(1,2)$, giữ nguyên hoàn toàn vector đó, trong khi tác động $\mathbf P$ lên $(1,-1)$ cho $(\tfrac12-\tfrac14,\ \tfrac12-\tfrac34)=\tfrac14(1,-1)$. Dọc theo hướng thứ nhất, $\mathbf P$ nhân với $1$; dọc theo hướng thứ hai, nó nhân với $1/4$.

<!--en:7547fdec-->
Tổng quát, một vector khác không $\mathbf v$ được gọi là *vector riêng* của ma trận vuông $\mathbf A$, ứng với *trị riêng* $\lambda$, nếu

<!--en:8f490631-->
Về mặt hình học, $\mathbf A$ chỉ kéo giãn một vector riêng theo hệ số $\lambda$, và đảo ngược chiều của nó khi $\lambda<0$. Đối với ma trận người lướt web $\mathbf P$, các cặp riêng $(\lambda,\mathbf v)$ là $(1,(1,2))$ và $(\tfrac14,(1,-1))$. Ta loại trừ vector không khỏi định nghĩa vector riêng vì nó thỏa mãn tầm thường :eqref:`eq_mdl-eigpair` với mọi $\lambda$. Tuy nhiên, tất cả các nghiệm của $\mathbf A\mathbf v=\lambda\mathbf v$ ứng với một $\lambda$ cố định, gộp thêm vector $\mathbf 0$, tạo thành một không gian con tuyến tính gọi là *không gian riêng* của $\lambda$.

<!--en:1ad31c5d-->
Ngược lại, trị riêng $\lambda=0$ hoàn toàn hợp lệ. Điều đó có nghĩa là $\mathbf A\mathbf v=\mathbf 0$ với một vector khác không $\mathbf v$ nào đó, nên một ma trận vuông suy biến khi và chỉ khi $0$ là một trong các trị riêng của nó. Cũng cần lưu ý rằng một ma trận thực không nhất thiết phải có vector riêng thực nào: phép quay góc $90^\circ$ làm xoay mọi hướng khác không trên mặt phẳng. Các trị riêng của nó hóa ra là số phức, trường hợp mà ta sẽ xét ở :numref:`subsec_mdl-complex-rotation`.

<!--en:21f79e0e-->
Rất dễ nhầm các vector riêng với các trục của hình elip thu được khi một ma trận khả nghịch kích thước $2\times2$ tác động lên đường tròn đơn vị. :numref:`fig_mdl-la-eig-ellipse` cho thấy vì sao hai khái niệm này khác nhau. Đối với ma trận đối xứng $\mathbf S$, các vector riêng quả thực nằm dọc theo các trục của hình elip. Tuy nhiên, đối với ma trận tam giác trên $\left(\begin{smallmatrix}1&1\\0&2\end{smallmatrix}\right)$ thì không: các vector riêng của nó là $(1,0)$ ứng với $\lambda=1$ và $(1,1)$ ứng với $\lambda=2$, trong khi các trục của hình elip lại hướng theo góc $58^\circ$ và $-32^\circ$ (:numref:`sec_mdl-svd-low-rank` chỉ ra cách tính chúng). Các trục hình elip đánh dấu những hướng bị kéo giãn mạnh nhất và yếu nhất, còn các vector riêng đánh dấu những hướng hoàn toàn không bị xoay. Đối với các ma trận đối xứng, hai họ hướng này luôn trùng nhau như định lý phổ ở :numref:`subsec_mdl-spectral-theorem` chứng minh; còn đối với ma trận tổng quát thì không nhất thiết.

<!--en:a18eae54-->
![Đường tròn đơn vị (nét đứt) và ảnh của nó (màu lam). Bên trái: đối với ma trận đối xứng $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$, các vector riêng đơn vị (màu lục) nằm dọc theo các trục hình elip, và ảnh của chúng (màu đỏ) được co giãn theo hệ số 3 và 1 (với $\lambda=1$ hai mũi tên trùng khít lên nhau). Bên phải: đối với ma trận tam giác trên $\left(\begin{smallmatrix}1&1\\0&2\end{smallmatrix}\right)$, các vector riêng $(1,0)$ và $(1,1)$ không thẳng hàng với các trục hình elip (màu xám).](../img/mdl-la-eig-ellipse.svg)

<!--en:be5929af-->
### Đa thức đặc trưng

<!--en:a3f12851-->
Ta vừa nhận ra các vector riêng của $\mathbf P$ bằng cách quan sát nhẩm, cách làm không thể đi xa trên các ma trận lớn hơn. Để tìm các trị riêng của một ma trận vuông bất kỳ một cách hệ thống, hãy chuyển $\lambda\mathbf v$ sang vế trái của :eqref:`eq_mdl-eigpair` rồi đặt $\mathbf v$ làm nhân tử chung:

<!--en:187a344a-->
Một nghiệm khác không $\mathbf v$ tồn tại khi và chỉ khi $\mathbf A-\lambda\mathbf I$ có không gian hạt nhân không tầm thường, nghĩa là khi và chỉ khi ma trận đó suy biến, sao cho $\det(\mathbf A-\lambda\mathbf I)=0$. Khai triển định thức này cho ta một đa thức bậc $n$ theo $\lambda$, gọi là *đa thức đặc trưng* $p(\lambda)=\det(\mathbf A-\lambda\mathbf I)$. Các nghiệm của nó chính xác là các trị riêng của $\mathbf A$. Một khi đã biết nghiệm $\lambda$, việc giải hệ phương trình tuyến tính thuần nhất :eqref:`eq_mdl-eigvalue_der` sẽ cho không gian riêng tương ứng.

<!--en:7ae7175b-->
Hãy áp dụng quy trình này cho ma trận người lướt web:

<!--en:4c5c9a7c-->
Hai nghiệm tìm được là $1$ và $1/4$, khớp với hai hệ số co giãn mà ta nhận thấy lúc trước. Vì $\mathbf P-\lambda\mathbf I$ suy biến tại mỗi nghiệm, chỉ cần một hàng là đủ để tìm vector riêng. Với $\lambda=1$, hàng thứ nhất của $\mathbf P-\mathbf I$ cho $-\tfrac12v_1+\tfrac14v_2=0$, suy ra $v_2=2v_1$ nên ta có thể chọn $\mathbf v=(1,2)$. Với $\lambda=\tfrac14$, hàng thứ nhất của $\mathbf P-\tfrac14\mathbf I$ cho $\tfrac14v_1+\tfrac14v_2=0$, dẫn đến $\mathbf v=(1,-1)$. Hãy ghi nhớ rằng mỗi vector riêng chỉ được xác định sai khác một thừa số vô hướng khác không: nếu $\mathbf v$ là vector riêng thì $c\mathbf v$ cũng là vector riêng với mọi $c\neq0$, vì cả hai vế của :eqref:`eq_mdl-eigpair` đều co giãn theo $c$.

<!--en:73bc5548-->
Trong thực hành, ta giao phần biến đổi đại số này cho thư viện tính toán số. Hàm `eig` của NumPy trả về các trị riêng cùng một ma trận có các cột là các vector riêng tương ứng; dòng cuối cùng dưới đây kiểm tra :eqref:`eq_mdl-eigpair` cho toàn bộ các cặp cùng lúc.

<!--en:df74775f-->
Thứ tự, độ lớn và dấu đều do thư viện tự quy ước: ở đây `eig` trả về các trị riêng theo thứ tự $1/4$ và $1$, còn các cột là các vector độ dài đơn vị song song với $(1,-1)$ và $(1,2)$.

<!--en:af6b5808-->
Các thư viện tính toán số thực chất không lập rồi giải đa thức đặc trưng. Khi $n\ge5$, không tồn tại công thức dạng đóng tổng quát theo căn thức cho nghiệm đa thức, và ngay cả với $n$ vừa phải thì các nghiệm cũng khét tiếng là nhạy cảm với những sai số làm tròn cực nhỏ ở các hệ số đa thức. Thay vào đó, `eig` áp dụng một chuỗi các phép đổi cơ sở trực giao nhằm đưa dần ma trận về dạng tam giác mà không làm thay đổi các trị riêng của nó. Một ma trận tam giác bày sẵn các trị riêng ngay trên đường chéo chính: trừ đi $\lambda\mathbf I$ vẫn giữ nguyên dạng tam giác, còn định thức của ma trận tam giác đơn giản là tích các phần tử trên đường chéo (:numref:`subsec_mdl-determinant-general`). Đối với những ma trận quá lớn đến mức không thể phân tích nhân tử, phép lặp lũy thừa (:numref:`subsec_mdl-power-iteration`) trích xuất các trị riêng trội chỉ bằng các tích ma trận–vector.

<!--en:29539ed5-->
### Chéo hóa

<!--en:194a2070-->
Giờ ta đã có thể trả lời câu hỏi mở đầu về $\mathbf P^{50}\mathbf p_0$. Gom hai vector riêng của $\mathbf P$ thành các cột của ma trận $\mathbf V$, và đặt các trị riêng tương ứng lên đường chéo của $\boldsymbol\Lambda$:

<!--en:5af99181-->
Khi xếp cạnh nhau theo từng cột, hai phương trình vector riêng $\mathbf P\mathbf v_i=\lambda_i\mathbf v_i$ được viết gọn thành $\mathbf P\mathbf V=\mathbf V\boldsymbol\Lambda$. Vì $\det\mathbf V=-1-2=-3\neq0$, ma trận $\mathbf V$ khả nghịch với $\mathbf V^{-1}=\tfrac13\left(\begin{smallmatrix}1&1\\2&-1\end{smallmatrix}\right)$. Nhân bên phải với $\mathbf V^{-1}$ cho ta

<!--en:c013e877-->
Hãy đọc phân tích nhân tử này từ phải sang trái như ba bước liên tiếp: đổi sang tọa độ theo cơ sở vector riêng ($\mathbf V^{-1}$), co giãn độc lập từng tọa độ theo trị riêng tương ứng ($\boldsymbol\Lambda$), rồi đổi ngược về hệ tọa độ ban đầu ($\mathbf V$). Một ma trận vuông $\mathbf A$ viết được dưới dạng $\mathbf A=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$ với $\mathbf V$ khả nghịch và $\boldsymbol\Lambda$ là ma trận đường chéo được gọi là *chéo hóa được*, và bản thân phép phân tích nhân tử đó là *phân rã trị riêng* của nó. Phân tích nhân tử này tồn tại khi và chỉ khi $\mathbf A$ có đủ $n$ vector riêng độc lập tuyến tính để lấp đầy các cột của $\mathbf V$.

<!--en:9c027785-->
Nâng một ma trận chéo hóa được lên lũy thừa giờ trở nên hết sức nhẹ nhàng. Trong tích gồm $k$ bản sao của $\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$, mọi cặp kề nhau $\mathbf V^{-1}\mathbf V$ đều tự triệt tiêu:

<!--en:f1a41cf9-->
Nhờ đó, lũy thừa của một ma trận chéo hóa được quy về lũy thừa của các số vô hướng. Tác động $\mathbf A^k$ lên vector $\mathbf x$, và viết $\mathbf c=\mathbf V^{-1}\mathbf x$ cho tọa độ của $\mathbf x$ trong cơ sở riêng (sao cho $\mathbf x=\sum_i c_i\mathbf v_i$), ta thu được

<!--en:062341cf-->
Từng tọa độ riêng tiến triển độc lập theo cấp số nhân $c_i\lambda_i^k$. Đối với người lướt web xuất phát từ trang 1, ta có $\mathbf c=\mathbf V^{-1}\mathbf p_0=\tfrac13(1,2)=(\tfrac13,\tfrac23)$, cho phân phối dạng đóng sau bất kỳ số lần nhấp $k$ nào:

<!--en:15192317-->
Kết quả này giải quyết trọn vẹn câu hỏi mở đầu. Khi $k$ tăng lên, số hạng thứ hai triệt tiêu dần và phân phối tiến về $\boldsymbol\pi=(1/3,2/3)$: về lâu dài, người lướt web dành thời gian ở trang 2 nhiều gấp đôi so với trang 1. Phần sai số còn lại bằng $\tfrac23\,4^{-k}$ ở mỗi thành phần và luôn hướng dọc theo vector riêng $(1,-1)$. Mỗi lần nhấp chia sai số đó cho $4$, nên sau 10 lần nhấp nó đã giảm xuống $6\times10^{-7}$, và sau 50 lần nhấp thì nhỏ hơn $10^{-30}$. Để kiểm tra nhanh, đặt $k=3$ cho $(\tfrac13+\tfrac1{96},\ \tfrac23-\tfrac1{96})=(0.34375,0.65625)$, khớp với bước lặp thứ ba ta đã tính ở đầu bài. :numref:`fig_mdl-la-markov-iterates` minh họa bức tranh hình học: vì tổng các phần tử của mọi $\mathbf p_k$ luôn bằng một, các điểm lặp trượt dọc theo đường thẳng $x+y=1$ về phía giao điểm giữa đường thẳng này với vector riêng của $\lambda=1$.

<!--en:2bf48901-->
![Các phân phối $\mathbf p_k$ của người lướt web trượt dọc theo đường $x+y=1$ về phía $\boldsymbol\pi=(1/3,2/3)$, nơi vector riêng $(1,2)$ của $\lambda=1$ cắt đường thẳng. Sai số hướng dọc theo vector riêng $(1,-1)$ của $\lambda=1/4$ và co nhỏ theo hệ số 4 sau mỗi lần nhấp.](../img/mdl-la-markov-iterates.svg)

<!--en:85118567-->
Hãy kiểm chứng rằng năm mươi phép nhân ma trận và khai triển riêng gồm hai số hạng cho ra cùng một vector $\mathbf p_{50}$, đồng thời kiểm tra tỷ số giữa các sai số liên tiếp.

<!--en:2c5b619d-->
Hai phép tính trùng khớp hoàn toàn, và mọi tỷ số sai số liên tiếp đều bằng $0.25$. Trị riêng $1$ chi phối phần của $\mathbf p_0$ còn tồn tại lâu dài, trong khi trị riêng $1/4$ chi phối phần tắt dần.

<!--en:27981af0-->
Cùng công thức này áp dụng được cho các hàm khác của ma trận chéo hóa được. Khi không có trị riêng nào bằng không, $\mathbf A^{-1}=\mathbf V\boldsymbol\Lambda^{-1}\mathbf V^{-1}$: chỉ cần nghịch đảo từng trị riêng trên đường chéo. Tương tự, hàm mũ ma trận $e^{\mathbf A t}=\mathbf V e^{\boldsymbol\Lambda t}\mathbf V^{-1}$, nghiệm của hệ phương trình vi phân tuyến tính $\dot{\mathbf x}=\mathbf A\mathbf x$, được tạo bằng cách lấy hàm mũ từng trị riêng; :numref:`sec_mdl-odes-solvers` phát triển chi tiết chủ đề này.

<!--en:c69ce60d-->
**Tính đồng dạng.** Phân rã trị riêng cho biết $\mathbf P$ và $\boldsymbol\Lambda$ biểu diễn cùng một ánh xạ tuyến tính duy nhất nhưng được viết trong hai cơ sở khác nhau. Tổng quát, hai ma trận liên hệ với nhau bởi $\mathbf A'=\mathbf B\mathbf A\mathbf B^{-1}$ với một ma trận khả nghịch $\mathbf B$ nào đó được gọi là *đồng dạng*. Mệnh đề tiếp theo xác nhận rằng việc đổi cơ sở không thể làm thay đổi các trị riêng của ma trận. Phép chứng minh dựa trên tính nhân tính của định thức từ :numref:`sec_mdl-linear-maps`,

<!--en:cb744fdd-->
mà nói riêng kéo theo $\det(\mathbf B^{-1})=1/\det\mathbf B$ từ đẳng thức $\mathbf B\mathbf B^{-1}=\mathbf I$.

<!--en:1b5c7c3c-->
**Mệnh đề (các ma trận đồng dạng có cùng đa thức đặc trưng).** *Với mọi ma trận vuông $\mathbf A$ và mọi ma trận khả nghịch $\mathbf B$,*

<!--en:8d49e44c-->
**Chứng minh.** Viết lại $\lambda\mathbf I=\mathbf B(\lambda\mathbf I)\mathbf B^{-1}$ rồi đặt $\mathbf B$ và $\mathbf B^{-1}$ ra ngoài: $\det(\mathbf B\mathbf A\mathbf B^{-1}-\lambda\mathbf I)
=\det\bigl(\mathbf B(\mathbf A-\lambda\mathbf I)\mathbf B^{-1}\bigr)
=\det\mathbf B\,\det(\mathbf A-\lambda\mathbf I)\,\det\mathbf B^{-1}
=\det(\mathbf A-\lambda\mathbf I)$. $\blacksquare$

<!--en:e4ad40da-->
Do đó, các ma trận đồng dạng có cùng các trị riêng với cùng bội nghiệm, và mọi đại lượng do đa thức đặc trưng xác định đều là một *bất biến đồng dạng*. Hai bất biến hữu ích nhất là định thức và vết. Đối với bất kỳ ma trận chéo hóa được nào,

<!--en:a2aa7212-->
Như vậy định thức bằng tích các trị riêng: mọi biến dạng thể tích mà $\mathbf V$ gây ra đều được $\mathbf V^{-1}$ hoàn tác, chỉ còn để lại phép co giãn dọc các trục của $\boldsymbol\Lambda$. Đối với vết, ta dùng tính chất hoán vị vòng (:numref:`subsec_mdl-einsum`),

<!--en:fd940d24-->
đúng với mọi ma trận $\mathbf X$ và $\mathbf Y$ sao cho các tích của chúng là ma trận vuông. Đặt $\mathbf X=\mathbf V$ và $\mathbf Y=\boldsymbol\Lambda\mathbf V^{-1}$ cho ta

<!--en:743470f9-->
Như vậy vết bằng tổng các trị riêng. Trên ma trận người lướt web, ta có thể kiểm tra ngay cả hai đồng nhất thức: $\operatorname{tr}\mathbf P=\tfrac12+\tfrac34=\tfrac54=1+\tfrac14$ và $\det\mathbf P=\tfrac38-\tfrac18=\tfrac14=1\cdot\tfrac14$. Đối với mọi ma trận kích thước $2\times2$, hai con số này ấn định trực tiếp cả hai trị riêng như hai nghiệm của đa thức $\lambda^2-(\operatorname{tr})\lambda+\det$.

<!--en:7ffdcb0d-->
Thực ra, cả hai đồng nhất thức này đều đúng cho *mọi* ma trận vuông, dù chéo hóa được hay không, miễn là ta đếm các trị riêng trên trường số phức $\mathbb C$ kèm theo bội nghiệm của chúng. Theo *định lý cơ bản của đại số* (được ta công nhận), mọi đa thức bậc $n$ đều phân tích được hoàn toàn thành nhân tử trên $\mathbb C$:

<!--en:d37bb527-->
Đặt $\lambda=0$ lập tức cho $\det\mathbf A=\prod_i\lambda_i$. Đối với vết, hãy so sánh hệ số của $\lambda^{n-1}$ ở hai vế. Ở vế phải, hệ số đó bằng $(-1)^{n-1}\sum_i\lambda_i$. Ở vế trái, chỉ tích các phần tử trên đường chéo của $\mathbf A-\lambda\mathbf I$ mới đạt tới bậc $n-1$, cho hệ số $(-1)^{n-1}\sum_i a_{ii}$. Suy ra $\operatorname{tr}\mathbf A=\sum_i\lambda_i$. Vì mọi trị riêng không thực của một ma trận thực đều xuất hiện theo từng cặp phức liên hợp, cả tổng lẫn tích của chúng đều luôn là số thực.

<!--en:a27d3c47-->
Cuối cùng, hạng của một ma trận chéo hóa được đúng bằng số trị riêng khác không của nó tính cả bội: phép nhân với các ma trận khả nghịch $\mathbf V$ và $\mathbf V^{-1}$ bảo toàn số chiều, nên $\operatorname{rank}\mathbf A=\operatorname{rank}\boldsymbol\Lambda$. Bài tập :exref:`ex_mdl-eigendecomposition-rank-zero-eigenvalues` khảo sát điều gì xảy ra khi ma trận không chéo hóa được.

<!--en:446c9fb2-->
### Bội đại số và bội hình học

<!--en:6bea9831-->
Ma trận người lướt web có hai trị riêng phân biệt và cho ra hai vector riêng độc lập tuyến tính. Điều đó không phải ngẫu nhiên: các trị riêng phân biệt luôn sinh ra các vector riêng độc lập tuyến tính.

<!--en:eee4e989-->
**Mệnh đề (các trị riêng phân biệt cho các vector riêng độc lập).** *Các vector riêng ứng với các trị riêng phân biệt thì độc lập tuyến tính. Nói riêng, mọi ma trận kích thước $n\times n$ có $n$ trị riêng phân biệt đều chéo hóa được.*

<!--en:9d7aed42-->
**Chứng minh.** Giả sử phản chứng rằng một số vector riêng $\mathbf{v}_1,\ldots,\mathbf{v}_m$ ứng với các trị riêng phân biệt $\lambda_1,\ldots,\lambda_m$ phụ thuộc tuyến tính. Trong tất cả các hệ thức phụ thuộc tuyến tính không tầm thường, hãy chọn một hệ thức có số hệ số khác không ít nhất là $\sum_{i=1}^{m} c_i\mathbf{v}_i = \mathbf 0$, và đánh số lại nếu cần để $c_m\neq0$. Một hệ thức như vậy bắt buộc phải có ít nhất hai hệ số khác không, bởi nếu chỉ có riêng $c_m\mathbf{v}_m=\mathbf 0$ thì sẽ kéo theo $\mathbf{v}_m=\mathbf 0$. Bây giờ tác động $\mathbf{A}$ lên hệ thức đó rồi trừ đi $\lambda_m$ lần hệ thức ban đầu:

<!--en:19e8c82c-->
Số hạng chứa $\mathbf{v}_m$ bị triệt tiêu, để lại một hệ thức ngắn hơn. Thế nhưng hệ thức mới vẫn không tầm thường: bất kỳ hệ số khác không nào khác $c_i$ ($i<m$) vẫn còn lại dưới dạng $c_i(\lambda_i-\lambda_m)\neq0$ vì các trị riêng đôi một phân biệt. Điều này mâu thuẫn với tính cực tiểu của hệ thức đã chọn. Khi $\mathbf A$ có $n$ trị riêng phân biệt, $n$ vector riêng độc lập tuyến tính của nó lập thành một cơ sở của $\mathbb C^n$ (hoặc của $\mathbb R^n$ khi mọi trị riêng đều thực), nên $\mathbf{V}$ khả nghịch. $\blacksquare$

<!--en:678684c9-->
Khi có trị riêng lặp lại, ta phải theo dõi hai con số đếm khác nhau. Số lần $\lambda$ xuất hiện như nghiệm của đa thức đặc trưng là *bội đại số* $a(\lambda)$. Số chiều không gian riêng của nó – tức số vector riêng độc lập tuyến tính mà nó đóng góp – là *bội hình học* $g(\lambda)$.

<!--en:d92953d6-->
**Mệnh đề.** *Với mọi trị riêng $\lambda$ của một ma trận vuông, ta luôn có $1\le g(\lambda)\le a(\lambda)$.*

<!--en:39d7ac7d-->
**Chứng minh.** Vì $\mathbf A-\lambda\mathbf I$ suy biến nên không gian hạt nhân của nó không tầm thường, suy ra $g\ge1$. Để chứng minh cận trên, chọn một cơ sở $\mathbf v_1,\ldots,\mathbf v_g$ của không gian riêng, bổ sung thành một cơ sở của $\mathbb C^n$ rồi xếp các vector cơ sở này làm các cột của ma trận $\mathbf B$. Khi đó $g$ cột đầu tiên của $\mathbf A\mathbf B$ đơn giản là $\lambda\mathbf v_1,\ldots,\lambda\mathbf v_g$, nên trong cơ sở mới này ma trận có dạng tam giác trên theo khối:

<!--en:e8b175ab-->
Theo :eqref:`eq_mdl-similar-charpoly`, ma trận khối này có cùng đa thức đặc trưng $p$ với $\mathbf A$. Hãy ký hiệu biến của đa thức là $t$, vì $\lambda$ lúc này đang chỉ trị riêng cố định của ta. Trừ đi $t\mathbf I$ vẫn bảo toàn cấu trúc tam giác trên theo khối, với hai khối trên đường chéo là $(\lambda-t)\mathbf I_g$ và $\mathbf Y-t\mathbf I$. Vì định thức của ma trận tam giác trên theo khối bằng tích định thức của các khối đường chéo (:numref:`subsec_mdl-determinant-general`), ta thu được $p(t)=(\lambda-t)^g\det(\mathbf Y-t\mathbf I)$. Như vậy $(\lambda-t)^g$ là ước của đa thức đặc trưng, nghĩa là $a\ge g$. $\blacksquare$

<!--en:3832abe5-->
Một trị riêng không bao giờ cung cấp số vector riêng độc lập tuyến tính vượt quá bội nghiệm của nó, nhưng có thể cung cấp ít hơn. Bây giờ hãy chọn một cơ sở cho từng không gian riêng rồi gộp tất cả các vector đã chọn lại với nhau. Toàn bộ hệ vector gộp đó độc lập tuyến tính: nếu một tổ hợp tuyến tính của chúng bằng không, hãy nhóm các số hạng theo từng trị riêng; mỗi nhóm hoặc bằng không hoặc là một vector riêng, và mệnh đề về các trị riêng phân biệt buộc mọi nhóm đều phải triệt tiêu. Vì thế, một ma trận có tối đa $\sum_\lambda g(\lambda)$ vector riêng độc lập tuyến tính. Trên $\mathbb C$, tổng các bội đại số bằng $n$ và $g(\lambda)\le a(\lambda)$ với mọi $\lambda$, dẫn đến một tiêu chuẩn sắc gọn: *các vector riêng của $\mathbf A$ sinh ra toàn bộ $\mathbb C^n$ khi và chỉ khi $g(\lambda)=a(\lambda)$ với mọi trị riêng phức $\lambda$*.

<!--en:510fa46a-->
Để một ma trận thực có một cơ sở gồm các vector riêng *thực*, tất cả các trị riêng của nó cũng phải là số thực. Phép quay góc $90^\circ$ là $\mathbf R_{90}=\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ cho thấy vì sao điều kiện bổ sung đó là thiết yếu: hai trị riêng $\pm i$ của nó đều thỏa $g=a=1$, nên ma trận có cơ sở riêng phức đầy đủ nhưng lại không có bất kỳ vector riêng thực nào.

<!--en:8eec5fab-->
Khi các trị riêng lặp lại, tính chéo hóa được có thể đổ vỡ hoàn toàn. Phản ví dụ đơn giản nhất là phép *trượt ngang* từ :numref:`subsec_mdl-composition`:

<!--en:414e3129-->
Đa thức đặc trưng của nó là $(1-\lambda)^2$, nên $\lambda=1$ có bội đại số bằng $2$. Thế nhưng phương trình $(\mathbf{T}-\mathbf{I})\mathbf{v}=\mathbf 0$ trở thành $\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)\mathbf v=\mathbf 0$, buộc $v_2=0$. Không gian riêng chỉ là đường thẳng sinh bởi $(1,0)$, nên bội hình học bằng $1$. Không tồn tại cơ sở riêng nào và phép trượt ngang không chéo hóa được. Bất kỳ ma trận nào có $g(\lambda)<a(\lambda)$ tại một trị riêng nào đó đều được gọi là *khiếm khuyết* (defective). :numref:`fig_mdl-la-defective-shear` làm sự thiếu hụt này hiện rõ bằng hình ảnh: phép trượt ngang đẩy mọi đường nằm ngang dịch sang bên theo tỷ lệ với độ cao của nó, chỉ để lại trục hoành là đường thẳng duy nhất đi qua gốc tọa độ còn giữ nguyên phương. (Trái lại, một ma trận kích thước $2\times2$ chéo hóa được có trị riêng kép $\lambda$ bắt buộc phải là $\lambda\mathbf I$, vốn bảo toàn mọi phương.)

<!--en:abf8defe-->
![Phép trượt ngang khiếm khuyết tác động lên mặt phẳng. Mọi đường nằm ngang trượt sang phải một lượng tỷ lệ với độ cao của nó làm nghiêng lưới ô vuông, trong khi trục $x$ (màu lục) ánh xạ vào chính nó: $\mathbf{T}\mathbf{e}_1=\mathbf{e}_1$ là phương riêng duy nhất ứng với $\lambda=1$. Vector cơ sở còn lại nhận thêm thành phần nằm ngang $\mathbf{T}\mathbf{e}_2=(1,1)$, nên không còn phương thứ hai nào được bảo toàn: bội hình học bằng 1 so với bội đại số bằng 2.](../img/mdl-la-defective-shear.svg)

<!--en:70272054-->
Lặp lại liên tiếp phép trượt ngang cho thấy tính khiếm khuyết làm thay đổi hành vi của lũy thừa ma trận ra sao: $\mathbf T^k=\left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$, nên $\mathbf T^k\mathbf e_2=(k,1)$ tăng không giới hạn dù trị riêng duy nhất bằng $1$. Không một khai triển thuần túy theo vector riêng nào có thể tạo ra thừa số tuyến tính $k$ đó. Tiểu mục tiếp theo sẽ giải thích thừa số này xuất phát từ đâu.

<!--en:1d90e9b8-->
### Dạng chuẩn Jordan

<!--en:9a1af67d-->
Khi bội hình học bị hụt, không tồn tại cơ sở riêng. Cấu trúc nào sẽ thay thế vị trí của nó? Đối với những phần tiếp theo của cuốn sách, hệ quả quan trọng nhất là: một trị riêng khiếm khuyết sẽ nhân $\lambda^k$ với một đa thức theo $k$. Trên trường số phức, mọi ma trận vuông đều đồng dạng với một ma trận đường chéo theo khối được ghép từ các *khối Jordan*

<!--en:3066d4b8-->
là các khối kích thước $m\times m$ mang cùng một trị riêng $\lambda$ dọc theo đường chéo chính và các số $1$ trên đường chéo phụ ngay phía trên nó. Phân tích nhân tử này là *dạng chuẩn Jordan* :cite:`Horn.Johnson.2012`, được ta sử dụng không chứng minh. Theo :eqref:`eq_mdl-similar-charpoly`, nó có cùng các trị riêng với ma trận ban đầu.

<!--en:a1e2deb3-->
Mỗi khối Jordan đóng góp đúng một vector riêng, cụ thể là vector cơ sở đầu tiên của khối đó. Do đó, bội hình học của $\lambda$ chính là số khối mang giá trị $\lambda$, còn bội đại số của nó là tổng kích thước các khối đó. Nói riêng, một ma trận chéo hóa được khi và chỉ khi mọi khối Jordan đều có kích thước $1\times1$. Ma trận trượt ngang $\mathbf T$ trong :eqref:`eq_mdl-defective-shear` chính là khối đơn lẻ $\mathbf{J}_2(1)$.

<!--en:0f68a56c-->
Khi tác động lặp lại nhiều lần, một khối Jordan không chỉ co giãn đơn thuần. Hãy viết $\mathbf{J}_m(\lambda)=\lambda\mathbf{I}+\mathbf{N}$, trong đó $\mathbf{N}$ có các số $1$ ngay phía trên đường chéo chính và bằng không ở mọi vị trí còn lại. Về mặt hình học, $\mathbf N$ hoạt động như một toán tử dịch chuyển, đưa mỗi vector cơ sở về vector đứng ngay trước nó, nên $\mathbf N^m=\mathbf 0$ (mọi ma trận có một lũy thừa nào đó triệt tiêu đều được gọi là *lũy linh*). Vì $\mathbf{I}$ và $\mathbf{N}$ giao hoán với nhau, ta có thể khai triển lũy thừa bằng nhị thức Newton. Với $m=2$, mọi số hạng từ vị trí thứ ba trở đi đều chứa $\mathbf{N}^2=\mathbf 0$, chỉ còn lại

<!--en:3222bd81-->
Về lâu dài, trị riêng vẫn là yếu tố phân định giữa tăng trưởng và suy giảm, nhưng nay nó bị nhân thêm với một đa thức theo $k$ (bậc $m-1$ đối với khối kích thước $m\times m$). Khi $|\lambda|=1$, như ở phép trượt ngang, các bước lặp trôi đi một cách tuyến tính. Khi $|\lambda|$ nhỏ hơn $1$ một chút, một hiện tượng còn bất ngờ hơn xuất hiện: phần tử góc trên bên phải $k\lambda^{k-1}$ ban đầu tăng lên, đạt đỉnh gần $k\approx-1/\log|\lambda|$, rồi sau đó mới suy giảm dần về không. Với $\lambda=0.99$, đỉnh này nằm gần $k\approx100$, nơi phần tử đó vọt lên tới $100\cdot0.99^{99}\approx37$. Hãy kiểm chứng dự đoán này bằng tính toán số.

<!--en:3cd4939b-->
Mọi trị riêng của $\mathbf{J}$ đều bằng $0.99$, thế nhưng chuẩn của các lũy thừa của nó vẫn leo lên tới khoảng $37$ tại $k=100$ và vẫn còn ở mức $27$ tại $k=200$ trước khi thừa số mũ $0.99^k$ cuối cùng chiếm ưu thế. Chỉ nhìn vào các trị riêng sẽ không cảnh báo được cho ta về sự tăng trưởng quá độ này, hiện tượng mà ta sẽ quay lại ở :numref:`subsec_mdl-transient-growth`.

<!--en:fc74a323-->
Các khối Jordan đại diện cho nguyên nhân thứ nhất khiến một ma trận thực thiếu cơ sở riêng thực: đơn giản là nó có quá ít vector riêng. Nguyên nhân thứ hai lại mang bản chất hoàn toàn khác. Một ma trận thực có thể không có bất kỳ vector riêng thực nào trong một mặt phẳng vì nó *xoay* mặt phẳng đó.

<!--en:d56e2042-->
### Trị riêng phức

<!--en:61406e46-->
Xét phép quay phẳng theo góc $\theta$ (:numref:`subsec_mdl-orthogonal-matrices`),

<!--en:2218bb3a-->
Bất cứ khi nào $\theta$ không phải bội nguyên của $\pi$, ma trận $\mathbf{R}_\theta$ đều làm xoay mọi vector thực khác không, không chừa lại vector riêng thực nào. Đa thức đặc trưng $\lambda^2-2\cos\theta\,\lambda+1$ có cặp nghiệm phức liên hợp $\lambda=\cos\theta\pm i\sin\theta=e^{\pm i\theta}$. Ở đây mô-đun $|\lambda|=1$ phản ánh việc $\mathbf{R}_\theta$ bảo toàn độ dài, trong khi acgumen $\pm\theta$ ghi lại góc quay.

<!--en:12b2c821-->
Bây giờ hãy nhìn vào ma trận xuyên suốt kích thước $2\times2$ của chương, vốn không bộc lộ phép quay rõ ràng nào trong các phần tử của nó:

<!--en:4c1e32b4-->
Đa thức đặc trưng của nó là $\lambda^2-4\lambda+5$, có các nghiệm $\lambda=2\pm i=\sqrt5\,e^{\pm i\theta}$ với $\theta=\arctan\tfrac12\approx26.6^\circ$. Để tìm vector riêng ứng với $2+i$, đọc ngay hàng thứ hai của $\mathbf A-(2+i)\mathbf I$, cho $-w_1+(1-i)w_2=0$. Đặt $w_2=1$ ta được

<!--en:4709f305-->
Phép quay đang ẩn ở đâu? Lấy một ma trận thực $\mathbf{A}$ bất kỳ có cặp riêng phức $\mathbf{A}\mathbf{w}=\lambda\mathbf{w}$, trong đó $\lambda=a+ib$ với $b\neq0$, rồi tách vector riêng thành phần thực và phần ảo $\mathbf{w}=\mathbf{u}+i\mathbf{v}$. Khai triển $\mathbf{A}(\mathbf{u}+i\mathbf{v})=(a+ib)(\mathbf{u}+i\mathbf{v})$ và cân bằng phần thực với phần ảo ở hai vế cho ta

<!--en:28826672-->
Cả hai ảnh đều nằm trọn trong $\operatorname{span}\{\mathbf{u},\mathbf{v}\}$, nên không gian con này bất biến dưới $\mathbf{A}$. Hơn nữa, đây thực sự là một mặt phẳng hai chiều. Nếu $\mathbf u$ và $\mathbf v$ phụ thuộc tuyến tính thì bao tuyến tính của chúng chỉ là một đường thẳng (không thể bằng không vì $\mathbf w\neq\mathbf 0$) được ánh xạ vào chính nó, trên đó $\mathbf A$ sẽ tác động như phép nhân với một vô hướng thực $\mu$ nào đó. Điều ấy buộc $\mathbf A\mathbf w=\mu\mathbf w$, biến $\lambda=\mu$ thành số thực và mâu thuẫn với giả thiết $b\neq0$. Đặt $\mathbf{v}$ và $\mathbf{u}$ làm hai cột của $\mathbf{B}=[\mathbf{v}\;\;\mathbf{u}]$ sẽ chuyển hai đẳng thức trên thành $\mathbf{A}\mathbf{B}=\mathbf{B}\left(\begin{smallmatrix}a & -b\\ b & \phantom{-}a\end{smallmatrix}\right)$, hay tương đương,

<!--en:d6afe2c1-->
Trong cơ sở $(\mathbf v,\mathbf u)$ của mặt phẳng bất biến đó, $\mathbf{A}$ tác động như một khối quay–co giãn $r\mathbf R_\theta$: nó co giãn theo mô-đun $r$ và quay một góc bằng acgumen $\theta$. Vì phép suy dẫn chỉ sử dụng $\mathbf A\mathbf w=\lambda\mathbf w$, khối này không phụ thuộc vào cách co giãn hay xoay pha của $\mathbf w$. Mối liên hệ này cũng đúng theo chiều ngược lại: nếu đồng nhất $(x,y)\in\mathbb{R}^2$ với số phức $x+iy$, thì khối trên ánh xạ $(x,y)$ sang $(ax-by,\,bx+ay)$, vốn chính là phép nhân số phức với $a+ib$.

<!--en:292387ad-->
Đối với ma trận xuyên suốt $\mathbf A$ của ta, ta có $\mathbf B=\left(\begin{smallmatrix}-1&1\\0&1\end{smallmatrix}\right)$ và $\mathbf B^{-1}\mathbf A\mathbf B=\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$, thực hiện co giãn theo hệ số $\sqrt5$ và quay góc $26.6^\circ$. Người ta dễ nghĩ rằng mỗi bước sẽ kéo dài vector đều đặn theo hệ số $\sqrt5\approx2.24$. Hãy tính khối này từ vector riêng do `eig` trả về và theo dõi độ dài thực tế của dãy điểm lặp $\mathbf A^k(1,0)$.

<!--en:4d4942de-->
Bất kể `eig` chọn vector riêng nào, khối thu được vẫn luôn là $\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$. Thế nhưng độ dài vector *không* tăng đều đặn theo hệ số $2.24$ ở mỗi bước. Dọc theo quỹ đạo $(1,0)\to(1,-1)\to(-1,-4)\to(-9,-11)\to(-31,-24)$, tỷ số chuẩn qua từng bước dao động từ khoảng $1.4$ đến $3.5$. Nguyên nhân là phép co giãn chỉ đồng đều trong hệ tọa độ $(\mathbf v,\mathbf u)$, vốn không trực chuẩn. Khi quay về hệ tọa độ chuẩn, các điểm lặp xoắn ốc ra ngoài dọc theo những hình elip bị kéo dẹt, hoàn tất một vòng quay sau khoảng $2\pi/\theta\approx13.6$ bước. Chỉ có trung bình nhân dài hạn $\|\mathbf A^k\mathbf x\|^{1/k}$ mới hội tụ về $\sqrt5$ (đạt $2.25$ ở $k=20$). Chuyển động chỉ trở thành phép quay cứng kèm co giãn đồng đều ngay trong hệ tọa độ chuẩn khi ma trận là *chuẩn tắc*, tính chất mà ta sẽ định nghĩa ở :numref:`subsec_mdl-normal-matrices`.

<!--en:43b636e4-->
Sai khác một phép đổi cơ sở thực, mọi ma trận vuông thực đều được lắp ghép từ ba hành vi sơ cấp mà ta vừa bóc tách, đứng riêng lẻ hoặc kết hợp với nhau: kéo giãn dọc theo một đường thẳng, trượt ngang bên trong một khối Jordan và quay kèm co giãn trên một mặt phẳng. Phân rã này được gọi là *dạng chuẩn Jordan thực* :cite:`Horn.Johnson.2012`.

<!--en:0c27975a-->
## Ma trận đối xứng và dạng toàn phương

<!--en:e72e701b-->
### Định lý phổ

<!--en:17238fe8-->
Những ma trận nào đảm bảo tồn tại một cơ sở riêng trực chuẩn thực? Tính đối xứng loại bỏ trọn vẹn cả hai trở ngại ta vừa gặp: nó loại trừ các trị riêng phức cũng như tình trạng thiếu hụt vector riêng. Ma trận đối xứng $\mathbf S$ từ :numref:`sec_linear-algebra` cho thấy rõ điều gì xảy ra. Hai vector riêng đơn vị của nó là $(1,1)/\sqrt2$ và $(1,-1)/\sqrt2$ vuông góc với nhau, cho ta

<!--en:f42cda1b-->
Vì ma trận các vector riêng $\mathbf V$ trực giao ($\mathbf V^\top\mathbf V=\mathbf I$), nghịch đảo của nó đơn giản chính là chuyển vị của nó. Định lý phổ đảm bảo tính chất này nghiệm đúng cho *mọi* ma trận đối xứng thực. Đây là định lý trung tâm của chương: tính xác định dương, thương Rayleigh và toàn bộ :numref:`sec_mdl-svd-low-rank` đều đặt nền tảng trên nó.

<!--en:87c242cf-->
**Định lý (định lý phổ).** *Mọi ma trận đối xứng thực $\mathbf{A}$ đều có các trị riêng thực và một cơ sở trực chuẩn gồm các vector riêng thực. Tương đương,*

<!--en:aa852b09-->
*trong đó $\boldsymbol{\Lambda}=\operatorname{diag}(\lambda_1,\ldots,\lambda_n)$ là ma trận thực và $\mathbf{V}$ là ma trận trực giao.*

<!--en:29312ef2-->
Ta chứng minh định lý qua ba bước: thứ nhất, mọi trị riêng đều là số thực; thứ hai, các vector riêng ứng với những trị riêng phân biệt thì trực giao; thứ ba, luôn tồn tại đầy đủ một cơ sở riêng trực chuẩn. Với các vector phức, ta dùng tích vô hướng Hermite $\langle\mathbf x,\mathbf y\rangle=\mathbf x^*\mathbf y$, trong đó $\mathbf x^*$ là chuyển vị liên hợp phức (thu về tích vô hướng thông thường trên vector thực). Kiến thức bên ngoài duy nhất ta mượn là đa thức đặc trưng có ít nhất một nghiệm phức (định lý cơ bản của đại số), đảm bảo tồn tại ít nhất một cặp trị riêng – vector riêng trên $\mathbb{C}$. Hai bước (i) và (ii) mỗi bước chỉ mất hai dòng; phần việc thực chất nằm ở bước (iii).

<!--en:2231843f-->
**Chứng minh, phần (i): các trị riêng đều là số thực.** Giả sử $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ với $\mathbf{v}\neq\mathbf 0$, tạm thời cho phép các phần tử nhận giá trị phức. Vì $\mathbf{A}$ thực và đối xứng nên $\mathbf A^*=\mathbf A^\top=\mathbf A$, và do đó

<!--en:55fb82c3-->
Vì $\mathbf{v}^*\mathbf{v}=\|\mathbf v\|^2>0$, ta chia cả hai vế cho đại lượng này để thu được $\lambda=\bar\lambda$: trị riêng bắt buộc phải là số thực. Khi đó vector riêng tương ứng cũng chọn được dưới dạng vector thực vì nó là nghiệm của hệ thuần nhất thực $(\mathbf A-\lambda\mathbf I)\mathbf v=\mathbf 0$. $\blacksquare$

<!--en:7a35d955-->
**Chứng minh, phần (ii): các vector riêng ứng với hai trị riêng phân biệt thì trực giao.** Giả sử $\mathbf{A}\mathbf{u}=\lambda\mathbf{u}$ và $\mathbf{A}\mathbf{v}=\mu\mathbf{v}$ với $\lambda\neq\mu$, trong đó cả hai trị riêng và hai vector riêng đều thực theo phần (i). Dùng $\mathbf{A}=\mathbf{A}^\top$ để chuyển $\mathbf{A}$ qua tích vô hướng, ta có

<!--en:ef744ba9-->
Suy ra $(\lambda-\mu)\langle\mathbf{u},\mathbf{v}\rangle=0$. Vì $\lambda\neq\mu$ nên bắt buộc $\langle\mathbf{u},\mathbf{v}\rangle=0$. $\blacksquare$

<!--en:4ca5174c-->
**Chứng minh, phần (iii): sự tồn tại cơ sở riêng trực chuẩn.** Ta lập luận bằng quy nạp theo $n$; với $n=1$ khẳng định hiển nhiên đúng. Với $n>1$, phần (i) cung cấp một cặp trị riêng – vector riêng thực $(\lambda_1,\mathbf{v}_1)$ có $\|\mathbf{v}_1\|=1$. Xét phần bù trực giao $(n-1)$ chiều $U=\mathbf{v}_1^{\perp}$. Tính đối xứng đảm bảo rằng $\mathbf{A}$ ánh xạ $U$ vào lại chính nó: với mọi $\mathbf{x}\in U$,

<!--en:d5425b69-->
Chọn một cơ sở trực chuẩn của $U$ và xếp các vector của nó làm các cột của ma trận $\mathbf Q\in\mathbb R^{n\times(n-1)}$. Vì mọi cột của $\mathbf A\mathbf Q$ đều nằm trong $U$, ta có thể viết $\mathbf A\mathbf Q=\mathbf Q\mathbf C$, trong đó $\mathbf C=\mathbf Q^\top\mathbf A\mathbf Q$ biểu diễn thu hẹp của $\mathbf A$ lên $U$. Hãy để ý rằng $\mathbf C$ đối xứng vì $\mathbf C^\top=\mathbf Q^\top\mathbf A^\top\mathbf Q=\mathbf C$, đồng thời có kích thước $(n-1)\times(n-1)$. Theo giả thiết quy nạp, $\mathbf C=\mathbf V'\boldsymbol\Lambda'\mathbf V'^\top$ với ma trận trực giao $\mathbf V'$. Bây giờ hãy xét các cột của $\mathbf Q\mathbf V'$: chúng trực chuẩn vì $(\mathbf Q\mathbf V')^\top\mathbf Q\mathbf V'=\mathbf V'^\top\mathbf V'=\mathbf I$; chúng nằm trong $U$ nên trực giao với $\mathbf v_1$; và chúng là các vector riêng của $\mathbf A$ vì $\mathbf A\mathbf Q\mathbf V'=\mathbf Q\mathbf C\mathbf V'=\mathbf Q\mathbf V'\boldsymbol\Lambda'$. Ghép chúng vào sau $\mathbf v_1$ cho ma trận trực giao $\mathbf V=[\mathbf v_1\;\mathbf Q\mathbf V']$ thỏa mãn $\mathbf A\mathbf V=\mathbf V\boldsymbol\Lambda$. $\blacksquare$

<!--en:6d6fb659-->
Về mặt hình học, :eqref:`eq_mdl-spectral` tách mọi ánh xạ tuyến tính đối xứng thành ba thao tác rành mạch. Trước hết, $\mathbf V^\top$ xoay các vector riêng trực chuẩn trùng vào các trục tọa độ: một phép quay thuần túy, có thể kèm theo phép đối xứng gương (với $\mathbf S$ ở trên thì $\det\mathbf V=-1$). Tiếp theo, $\boldsymbol\Lambda$ co giãn từng trục tọa độ theo trị riêng tương ứng. Cuối cùng, $\mathbf V$ xoay hệ trục trở lại vị trí cũ. Kết quả này chứng minh trọn vẹn cho mọi ma trận đối xứng điều mà phần bên trái của :numref:`fig_mdl-la-eig-ellipse` đã minh họa trên ma trận $\mathbf S$.

<!--en:ae3d4ae4-->
Mọi ma trận $\mathbf A$, dù chữ nhật hay vuông, đều sinh ra một ma trận đối xứng $\mathbf A^\top\mathbf A$. Dạng toàn phương $\mathbf x^\top\mathbf A^\top\mathbf A\mathbf x=\|\mathbf A\mathbf x\|^2$ của nó không bao giờ nhận giá trị âm, một tính chất mà ta sẽ đặt tên, kiểm định và khai thác ngay dưới đây.

<!--en:8a59a4a6-->
### Tính xác định dương

<!--en:f45197f6-->
Liệu dạng toàn phương $\mathbf{x}^\top\mathbf{A}\mathbf{x}$ có bao giờ đổi sang giá trị âm hay không? Chỉ riêng câu hỏi này đã quyết định một điểm tới hạn trên mặt mất mát có phải cực tiểu hay không, một ma trận có phải ma trận hiệp phương sai hợp lệ hay không và một bài toán bình phương tối thiểu có nghiệm duy nhất hay không. Ma trận đối xứng $\mathbf{A}$ được gọi là *bán xác định dương* (PSD), ký hiệu $\mathbf{A}\succeq0$, nếu

<!--en:3cbccb37-->
và *xác định dương* (PD), ký hiệu $\mathbf{A}\succ0$, nếu bất đẳng thức xảy ra nghiêm ngặt với mọi $\mathbf{x}$ khác không. Chẳng hạn, $\mathbf x^\top\mathbf S\mathbf x=2x_1^2+2x_1x_2+2x_2^2=x_1^2+x_2^2+(x_1+x_2)^2$ dương nghiêm ngặt mỗi khi $\mathbf x\neq\mathbf 0$ nên $\mathbf S\succ0$, trong khi $\left(\begin{smallmatrix}1&0\\0&-1\end{smallmatrix}\right)$ không xác định dương cũng không bán xác định dương vì tại $\mathbf e_2$ biểu thức nhận giá trị $-1$. Tách bình phương đủ bằng tay nhanh chóng trở nên bất khả thi ở số chiều cao, nhưng các trị riêng giải quyết câu hỏi này thật gọn gàng cho mọi ma trận đối xứng.

<!--en:159f020a-->
**Mệnh đề (tính xác định dương qua trị riêng).** *Với ma trận đối xứng $\mathbf{A}$,*

<!--en:0dbf8bc1-->
**Chứng minh.** Áp dụng định lý phổ để viết $\mathbf{A}=\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$, rồi đổi sang tọa độ theo cơ sở vector riêng $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$, một phép đổi cơ sở trực giao bảo toàn độ dài. Khi đó

<!--en:fa60b274-->
Trong tọa độ vector riêng, dạng toàn phương đơn giản là tổng có trọng số của các bình phương với trọng số chính là những trị riêng. Nếu mọi $\lambda_i\ge0$ thì tổng này hiển nhiên không âm. Chiều ngược lại, thay $\mathbf{x}=\mathbf{v}_j$ cho $\mathbf y=\mathbf e_j$ và $\mathbf{v}_j^\top\mathbf{A}\mathbf{v}_j=\lambda_j$, buộc $\lambda_j\ge0$. Trường hợp xác định dương suy ra bằng cùng lập luận ấy với các bất đẳng thức nghiêm ngặt, bởi $\mathbf y\neq\mathbf 0$ mỗi khi $\mathbf x\neq\mathbf 0$. $\blacksquare$

<!--en:a8965fb8-->
Hãy kiểm tra :eqref:`eq_mdl-quadform` trên $\mathbf S$ với $\mathbf x=\mathbf e_1$: tọa độ trong cơ sở riêng là $\mathbf y=\mathbf V^\top\mathbf e_1=(1/\sqrt2,1/\sqrt2)$, và tổng có trọng số cho $3\cdot\tfrac12+1\cdot\tfrac12=2$, khớp với $\mathbf e_1^\top\mathbf S\mathbf e_1=s_{11}$. Ba hệ quả sau giải thích phần lớn sự xuất hiện của tính xác định dương trong học sâu:

<!--en:bfdc9812-->
* **Xác định dương kéo theo khả nghịch.** Nếu $\mathbf{A}\succ0$ và $\mathbf{A}\mathbf{x}=\mathbf 0$ thì $\mathbf{x}^\top\mathbf{A}\mathbf{x}=0$, buộc $\mathbf{x}=\mathbf 0$.

<!--en:68167778-->
* **Ma trận Gram và ma trận hiệp phương sai luôn bán xác định dương.** Với mọi ma trận $\mathbf{X}$, ta có $\mathbf{x}^\top\mathbf{X}^\top\mathbf{X}\mathbf{x}=\|\mathbf{X}\mathbf{x}\|^2\ge0$, nên $\mathbf X^\top\mathbf X\succeq0$. Nó xác định dương nghiêm ngặt khi và chỉ khi $\mathbf{X}$ đủ hạng cột (để $\mathbf{X}\mathbf{x}=\mathbf 0$ kéo theo $\mathbf{x}=\mathbf 0$). Vì hiệp phương sai mẫu của dữ liệu đã quy tâm là ma trận Gram chia cho số mẫu nên nó luôn bán xác định dương.

<!--en:0919117f-->
* **Ma trận Hesse xác định dương đảm bảo cực tiểu địa phương chặt.** Giả sử $f$ khả vi liên tục cấp hai với $\nabla f(\mathbf x^*)=\mathbf 0$ và ma trận Hesse $\nabla^2 f(\mathbf x^*)$ (ma trận đối xứng gồm các đạo hàm riêng cấp hai) xác định dương. Với mọi bước nhỏ $\boldsymbol\delta$, khai triển Taylor bậc hai (:numref:`subsec_mdl-second-order-taylor`) có dạng $f(\mathbf x^*+\boldsymbol\delta)=f(\mathbf x^*)+\tfrac12\boldsymbol\delta^\top\nabla^2 f(\mathbf x^*)\boldsymbol\delta+o(\|\boldsymbol\delta\|^2)$. Theo :eqref:`eq_mdl-quadform`, số hạng bậc hai lớn hơn hoặc bằng $\tfrac12\lambda_{\min}\|\boldsymbol\delta\|^2>0$, nên $\mathbf x^*$ là điểm cực tiểu địa phương chặt. Lưu ý đây là điều kiện đủ chứ không phải điều kiện cần: hàm $f(x)=x^4$ đạt cực tiểu chặt tại $0$ dù đạo hàm bậc hai tại đó bằng $0$.

<!--en:c565d01d-->
Tính xác định dương còn có một phép kiểm tra thuật toán rất nhanh là *phân rã Cholesky*: $\mathbf{A}\succ0$ khi và chỉ khi $\mathbf{A}=\mathbf{L}\mathbf{L}^\top$ với ma trận tam giác dưới $\mathbf{L}$ có các phần tử đường chéo dương. Một chiều suy ra ngay lập tức: ma trận $\mathbf{L}$ như thế khả nghịch, nên $\mathbf{x}^\top\mathbf{A}\mathbf{x}=\|\mathbf{L}^\top\mathbf{x}\|^2>0$ với mọi $\mathbf{x}$ khác không. Thử chạy phân rã Cholesky là cách số học tiêu chuẩn để kiểm tra tính xác định dương và rẻ hơn đáng kể so với việc tính toàn bộ trị riêng. Thêm một lợi ích nữa, chính nhân tử $\mathbf{L}$ đó biến các mẫu Gauss chuẩn tắc độc lập $\mathbf z$ thành các mẫu $\mathbf L\mathbf z$ có hiệp phương sai $\mathbf L\mathbf L^\top=\mathbf A$.

<!--en:11c70960-->
Về mặt hình học, dấu của các trị riêng quyết định hình dáng mặt cong $z=\mathbf{x}^\top\mathbf{A}\mathbf{x}$ (:numref:`fig_mdl-la-psd`): hình lòng chảo khi mọi trị riêng đều dương, hình máng phẳng dọc theo mọi phương ứng với trị riêng bằng 0 và hình yên ngựa khi các trị riêng trái dấu.

<!--en:0c0093ad-->
![Mặt cong dạng toàn phương $z=\mathbf{x}^\top\mathbf{A}\mathbf{x}$ ứng với ba ma trận đường chéo nhận hình dáng từ dấu của các trị riêng: lòng chảo khi mọi $\lambda_i>0$ (xác định dương), máng phẳng khi có một $\lambda_i=0$ (bán xác định dương) và yên ngựa khi các trị riêng trái dấu (không xác định dấu).](../img/mdl-la-psd.svg)

<!--en:25f08722-->
Ta có thể thấy trực tiếp điều kiện hạng của ma trận Gram thông qua các trị riêng của nó. Dưới đây chúng ta so sánh một ma trận cao $\mathbf{X}$ có các cột độc lập tuyến tính, khi đó $\mathbf X^\top\mathbf X$ phải xác định dương, với một ma trận có cột thứ hai gấp đôi cột thứ nhất, khi đó tích thu được bán xác định dương và có một trị riêng bằng không.

<!--en:c1ef47ea-->
Cả hai trị riêng đều dương nghiêm ngặt trong trường hợp đủ hạng. Ở trường hợp phụ thuộc tuyến tính, một trị riêng tụt về không: dạng toàn phương triệt tiêu dọc theo $(2,-1)$, đúng phương mà $\mathbf X$ ánh xạ về vector không.

<!--en:9b214841-->
### Thương Rayleigh

<!--en:9880eb1d-->
Đồng nhất thức :eqref:`eq_mdl-quadform` làm được nhiều hơn việc kiểm tra dấu: nó biến trị riêng lớn nhất và nhỏ nhất thành nghiệm của hai bài toán tối ưu hóa. Với ma trận đối xứng $\mathbf{A}$, ta định nghĩa *thương Rayleigh* (Rayleigh quotient)

<!--en:e0393cc2-->
Đại lượng này đo giá trị dạng toàn phương trên mỗi đơn vị bình phương độ dài, và bất cứ khi nào $\mathbf{x}$ là vector riêng thì $R(\mathbf{x})$ bằng đúng trị riêng tương ứng. Xuyên suốt tiểu mục này, ta sắp thứ tự các trị riêng theo giá trị đại số có dấu $\lambda_1\ge\cdots\ge\lambda_n$ thay vì theo trị tuyệt đối.

<!--en:b3fc5281-->
**Mệnh đề (Rayleigh).** *Với ma trận đối xứng $\mathbf{A}$ có các trị riêng $\lambda_1\ge\cdots\ge\lambda_n$,*

<!--en:5bc1af9b-->
*trong đó giá trị lớn nhất và nhỏ nhất đạt được tại các vector riêng tương ứng.*

<!--en:0b420877-->
**Chứng minh.** Nhân co giãn $\mathbf{x}$ không làm đổi $R(\mathbf{x})$, nên ta chỉ cần xét các vector đơn vị. Đặt $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$ bảo toàn chuẩn ($\|\mathbf y\|=\|\mathbf x\|=1$) và biến :eqref:`eq_mdl-quadform` thành $R(\mathbf x)=\sum_i\lambda_i y_i^2$. Đây là trung bình có trọng số của các trị riêng với bộ trọng số không âm $y_i^2$ có tổng bằng $1$. Mọi trung bình có trọng số đều nằm giữa giá trị nhỏ nhất và giá trị lớn nhất, nên $\lambda_n\le R(\mathbf x)\le\lambda_1$. Dồn toàn bộ trọng số vào một tọa độ duy nhất, tại $\mathbf x=\mathbf v_1$ hoặc $\mathbf x=\mathbf v_n$, sẽ đạt được hai cận trên và dưới. $\blacksquare$

<!--en:34f6061a-->
Với ma trận đối xứng xuyên suốt $\mathbf S$, mệnh đề cho biết $R(\mathbf x)$ biến thiên trên đoạn $[1,3]$, đạt đỉnh dọc theo vector riêng ở góc $45^\circ$ và chạm đáy dọc theo vector riêng ở góc $135^\circ$. Mọi hướng trung gian đều pha trộn hai trị riêng $1$ và $3$ theo tỷ lệ bình phương các tọa độ riêng của nó.

<!--en:9fcb735f-->
Cực đại hóa trên các không gian con cũng khôi phục toàn bộ những trị riêng nằm giữa: *định lý Courant–Fischer* khẳng định $\lambda_j=\max_{\dim U=j}\ \min_{\mathbf 0\neq\mathbf x\in U}R(\mathbf x)$, tức mức thương Rayleigh bảo đảm cao nhất khi xét trên mọi không gian con $j$ chiều $U$ (bài tập :exref:`ex_mdl-eigendecomposition-computed-eigenvalue-accuracy` ý (d) dẫn dắt chi tiết chứng minh).

<!--en:77548198-->
Hai ứng dụng của cặp trị riêng cực trị lặp đi lặp lại xuyên suốt cuốn sách này. Thứ nhất, với ma trận $\mathbf A$ bất kỳ, thương Rayleigh lớn nhất của $\mathbf A^\top\mathbf A$ là $\max_{\mathbf x\neq\mathbf 0}\|\mathbf A\mathbf x\|^2/\|\mathbf x\|^2$, bằng bình phương hệ số kéo giãn lớn nhất mà $\mathbf A$ có thể tác động lên một vector. Thứ hai, hãy xét hạ gradient trên hàm bậc hai lồi $f(\mathbf x)=\tfrac12\mathbf x^\top\mathbf A\mathbf x$ với $\mathbf A\succ0$, có bước cập nhật $\mathbf x\leftarrow(\mathbf I-\eta\mathbf A)\mathbf x$. Theo :eqref:`eq_mdl-eig-power-expansion`, mỗi tọa độ riêng được nhân với $1-\eta\lambda_i$ sau mỗi bước, nên dãy lặp hội tụ từ mọi điểm xuất phát khi và chỉ khi $|1-\eta\lambda_i|<1$ với mọi $i$, tức là $0<\eta<2/\lambda_{\max}$. Như vậy trị riêng lớn nhất đóng vai trò trần giới hạn cỡ bước (chính là hằng số trơn $L$ trong :numref:`sec_mdl-gradient-based-optimization`), còn khi cỡ bước thỏa mãn $\eta\le1/\lambda_{\max}$ thì trị riêng nhỏ nhất quy định tốc độ co chậm nhất $1-\eta\lambda_{\min}$. Tỷ số $\lambda_{\max}/\lambda_{\min}$ giữa chúng là số điều kiện của $\mathbf A$, khái niệm sẽ được :numref:`subsec_mdl-condition-number` tổng quát hóa cho ma trận tùy ý.

<!--en:5f778ebe-->
### Hiệp phương sai mẫu và luật Marchenko–Pastur

<!--en:1a59b3bd-->
Khi tìm kiếm cấu trúc trong dữ liệu nhiều chiều, ta thường quan sát các trị riêng lớn nhất của ma trận hiệp phương sai mẫu. Tuy nhiên, để phán đoán trị riêng nào thực sự lớn, trước tiên ta cần một chuẩn cơ sở: phổ trị riêng trông ra sao khi dữ liệu hoàn toàn không chứa cấu trúc nào cả? Giả sử ta rút $n$ mẫu nhiễu thuần túy trong không gian $d$ chiều, với các tọa độ độc lập có kỳ vọng $0$ và phương sai $1$ (nên hiệp phương sai thực là $\mathbf I$), rồi xếp chúng thành các hàng của $\mathbf X\in\mathbb R^{n\times d}$. Liệu các trị riêng của ma trận hiệp phương sai mẫu $\mathbf C=\tfrac1n\mathbf X^\top\mathbf X$ có co cụm quanh giá trị $1$ không? Với mọi vector đơn vị $\mathbf w$, thương Rayleigh $\mathbf w^\top\mathbf C\mathbf w$ là phương sai mẫu của dữ liệu sau khi chiếu lên phương $\mathbf w$. Do đó hai trị riêng cực trị của $\mathbf C$ chính là phương sai mẫu dọc theo hướng biến thiên mạnh nhất và yếu nhất, đúng những đại lượng mà phép phân tích thành phần chính diễn giải là cấu trúc dữ liệu (:numref:`subsec_mdl-pca`).

<!--en:7d4bb3e7-->
Đáng ngạc nhiên là chúng *không* hề co cụm quanh $1$. Cho $d,n\to\infty$ trong khi giữ cố định *tỷ lệ khung* $c=d/n\le1$. Khi đó biểu đồ tần suất các trị riêng của $\mathbf C$ hội tụ về một hàm mật độ tất định có miền giá nằm trên đoạn

<!--en:76069afe-->
được gọi là *phổ khối Marchenko–Pastur* :cite:`Marchenko.Pastur.1967`, và miễn là nhiễu có mômen bậc bốn hữu hạn, hai trị riêng cực trị sẽ hội tụ ngay tới hai mép biên của đoạn này. Khi $c>1$, ma trận $\mathbf C$ có hạng tối đa là $n<d$, nên ngoài phần phổ khối còn có ít nhất $d-n$ trị riêng bằng không đồng nhất. Ngay cả khi có bốn mẫu trên mỗi chiều ($c=1/4$), các trị riêng của nhiễu thuần túy vẫn trải rộng khắp đoạn $[0.25,2.25]$: phương sai mẫu dọc theo hướng ngẫu nhiên ồn nhất lớn hơn gấp đôi phương sai thực, còn dọc theo hướng tĩnh nhất lại chỉ bằng một phần tư. Tại $n=4000$ và $d=1000$, giới hạn tiệm cận này đã chính xác đến kinh ngạc. Hãy kiểm nghiệm trực tiếp.

<!--en:96dd23cd-->
Ở mọi lần chạy, trị riêng nhỏ nhất và lớn nhất đều rơi cách hai mép biên lý thuyết $0.25$ và $2.25$ chỉ vài phần trăm đơn vị. Bất kỳ trị riêng nào nằm lọt trong phổ khối này đều không thể phân biệt với nhiễu thuần túy; chỉ trị riêng nào vượt hẳn lên trên mép biên trên mới cung cấp bằng chứng về cấu trúc thực sự. Bài tập :exref:`ex_mdl-eigendecomposition-spiked-covariance` khảo sát xem tín hiệu phải mạnh đến mức nào thì trị riêng của nó mới tách khỏi phổ khối.

<!--en:293d28b6-->
Xuyên suốt mục này, chúng ta đã mặc nhiên công nhận hai điều: rằng ta thực sự tính được các trị riêng của một ma trận, và rằng những trị riêng ấy mô tả hành vi lũy thừa ma trận sau vài bước đầu cũng tốt như sau rất nhiều bước. Đối với ma trận kích thước lớn và ma trận lệch xa tính đối xứng, cả hai giả định đều không an toàn. :numref:`sec_mdl-spectra-in-practice` sẽ giải quyết trọn vẹn cả hai vấn đề.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:fbf997b0-->
Trong hệ tọa độ theo cơ sở vector riêng, một ma trận chéo hóa được tác động hệt như danh sách các hệ số vô hướng, $\mathbf A^k\mathbf x=\sum_i c_i\lambda_i^k\mathbf v_i$, giúp giải thích phép tác động lặp trong chuỗi Markov, mạng tuyến tính sâu và hạ gradient trên hàm bậc hai. Một cơ sở riêng đầy đủ tồn tại trên $\mathbb C$ khi và chỉ khi bội hình học của mọi trị riêng đều bằng bội đại số của nó; nếu không, các khối Jordan đưa thêm nhân tử đa thức theo $k$ có thể gây tăng trưởng quá độ, trong khi các cặp nghiệm phức liên hợp tương ứng với phép quay kèm co giãn trên một mặt phẳng bất biến. Các ma trận đối xứng thực tránh được cả hai cạm bẫy đó: chúng luôn có trị riêng thực và cơ sở riêng trực chuẩn. Dạng toàn phương của chúng trở thành tổng có trọng số của các bình phương, nhờ vậy dấu của trị riêng quyết định tính xác định dương còn hai trị riêng cực trị chính là cực đại và cực tiểu của thương Rayleigh. Cuối cùng, các trị riêng của ma trận hiệp phương sai mẫu từ nhiễu thuần túy trải rộng trên đoạn Marchenko–Pastur, nghĩa là chỉ những trị riêng vượt lên trên mép trên của phổ khối mới báo hiệu cấu trúc thực sự.

<!--en:2294243a-->
## Bài tập

<!--en:bd59a684-->
1. **Vết, định thức và tính xác định dương.** Hai đồng nhất thức :eqref:`eq_mdl-det-eig` và :eqref:`eq_mdl-tr-eig` xác định hoàn toàn hai trị riêng của ma trận cỡ $2\times2$ thông qua tổng và tích của chúng.
    1. Hãy tìm các trị riêng của $\left(\begin{smallmatrix}4&1\\1&4\end{smallmatrix}\right)$ chỉ từ vết và định thức mà không lập đa thức đặc trưng. Sau đó hãy tìm các vector riêng tương ứng. Hãy thực hiện tương tự cho ma trận người lướt web $\mathbf P$, có vết bằng $5/4$ và định thức bằng $1/4$.
    1. Hãy chứng minh một ma trận đối xứng kích thước $2\times2$ xác định dương khi và chỉ khi vết và định thức của nó đều dương. Điều kiện dấu nào trên vết và định thức đặc trưng cho tính bán xác định dương?
    1. Mỗi ma trận $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$, $\left(\begin{smallmatrix}1&2\\2&1\end{smallmatrix}\right)$ và $\left(\begin{smallmatrix}1&1\\1&1\end{smallmatrix}\right)$ là ma trận Hesse của hàm bậc hai $f(\mathbf{x})=\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ tại điểm tới hạn $\mathbf{0}$. Hãy dùng kết quả ý (b) để kết luận với từng hàm $f$ xem gốc tọa độ là cực tiểu chặt, cực tiểu không chặt hay điểm yên ngựa. Với trường hợp điểm yên ngựa, hãy chỉ ra một hướng mà dọc theo đó $f$ giảm.
    1. Hãy chứng minh nhân tử Cholesky $\mathbf{L}$ của $\left(\begin{smallmatrix}a&b\\b&c\end{smallmatrix}\right)$ có hai phần tử trên đường chéo là $\sqrt a$ và $\sqrt{(ac-b^2)/a}$. Vì sao điều kiện tồn tại nhân tử có đường chéo dương lại trùng khít với tiêu chuẩn ở ý (b)?
   :exlabel:`ex_mdl-eigendecomposition-trace-determinant`

<!--en:3db8ce94-->
1. **Hạng ma trận và trị riêng bằng không.** Nội dung mục đã chỉ ra rằng hạng của một ma trận chéo hóa được bằng số lượng trị riêng khác không của nó tính cả bội.
    1. Hãy tìm hạng và các trị riêng của $\mathbf{N}=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$. Bước nào trong lập luận dành cho ma trận chéo hóa được không còn đúng đối với $\mathbf{N}$?
    1. Gọi $g_0$ là bội hình học của trị riêng $0$ của ma trận $\mathbf{A}$ kích thước $n\times n$, với quy ước $g_0=0$ khi $0$ không phải trị riêng. Hãy chứng minh $\operatorname{rank}\mathbf{A}=n-g_0$ cho mọi ma trận vuông. Từ đó hãy suy ra hạng luôn lớn hơn hoặc bằng số trị riêng khác không tính theo bội đại số, và dấu bằng xảy ra khi và chỉ khi trị riêng $0$ không bị khiếm khuyết.
    1. Các *giá trị suy biến* của một ma trận là $\sigma_i=\sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$, tức căn bậc hai các trị riêng của ma trận bán xác định dương $\mathbf A^\top\mathbf A$. Hãy tìm các giá trị suy biến của $\mathbf{N}$ và của khối Jordan $\mathbf{J}_m(0)$ trong :numref:`subsec_mdl-jordan`. Hãy so sánh số lượng giá trị suy biến khác không với hạng ma trận và với số lượng trị riêng khác không.
   :exlabel:`ex_mdl-eigendecomposition-rank-zero-eigenvalues`

<!--en:5aa1e4c1-->
1. **Ma trận quy tâm.** Gọi $\mathbf{1}\in\mathbb{R}^n$ là vector toàn số một và đặt $\mathbf{H}=\mathbf{I}-\tfrac1n\mathbf{1}\mathbf{1}^\top$.
    1. Hãy chứng minh $n\mathbf{I}-\mathbf{1}\mathbf{1}^\top$ bán xác định dương bằng cách viết $\mathbf{x}^\top(n\mathbf{I}-\mathbf{1}\mathbf{1}^\top)\mathbf{x}$ thành tổng bình phương các hiệu $x_i-x_j$. Sau đó hãy tìm toàn bộ các trị riêng và vector riêng của $n\mathbf{I}-\mathbf{1}\mathbf{1}^\top$.
    1. Hãy chứng minh $\mathbf{H}$ đối xứng và thỏa mãn $\mathbf{H}^2=\mathbf{H}$, rồi từ ý (a) suy ra các trị riêng cùng hạng của nó.
    1. Giả sử các hàng của $\mathbf{X}\in\mathbb{R}^{n\times d}$ là $n$ mẫu dữ liệu. Trừ trung bình mẫu khỏi từng hàng cho ta $\mathbf{H}\mathbf{X}$, nên ma trận hiệp phương sai mẫu là $\mathbf{C}=\tfrac1n\mathbf{X}^\top\mathbf{H}\mathbf{X}$. Hãy chứng minh $\mathbf{C}\succeq0$ và $\operatorname{rank}\mathbf{C}\le n-1$. Ma trận hiệp phương sai mẫu của các vector embedding $512$ chiều tính từ một minibatch gồm $256$ mẫu có ít nhất bao nhiêu trị riêng bằng không? Đây chính là trường hợp $c=d/n>1$ của :numref:`subsec_mdl-sample-covariance-mp`. Tính chất này loại trừ những phép toán nào trên $\mathbf{C}$?

   *Phỏng theo Gilbert Strang, [MIT 18.065 Problem Sets](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/cd4c57b7e61b8ca9fdd3511a30aca052_MIT18_065S18PSets.pdf), Bài tập cho Bài giảng 13, Bài toán 4.*
   :exlabel:`ex_mdl-eigendecomposition-centering-matrix`

<!--en:be95b9c1-->
1. [code] **Độ chính xác của trị riêng tính bằng máy.** ● Thuật toán đứng sau `np.linalg.eigvals` ổn định ngược: nó trả về trị riêng chính xác của một ma trận nhiễu $\mathbf{A}+\mathbf{E}$ với $\|\mathbf{E}\|_2$ cỡ $\epsilon_{\textrm{mach}}\|\mathbf{A}\|_2$, trong đó $\epsilon_{\textrm{mach}}\approx2.2\times10^{-16}$ ở độ chính xác kép :cite:`Golub.Van-Loan.1996`. Chỉ một nhiễu loạn nhỏ cũng có thể làm dịch một trị riêng khiếm khuyết theo lũy thừa phân số của $\varepsilon$.
    1. Gọi $\mathbf{e}_1,\ldots,\mathbf{e}_m$ là các vector cơ sở chuẩn. Hãy chứng minh ma trận $\mathbf{J}_m(\lambda)+\varepsilon\,\mathbf{e}_m\mathbf{e}_1^\top$, tức đặt $\varepsilon$ vào góc dưới bên trái của khối Jordan, có các trị riêng $\lambda+\varepsilon^{1/m}\omega$, với $\omega$ chạy qua các căn bậc $m$ của đơn vị.
    1. Với $m=1,\ldots,4$, hãy lập $\mathbf{Q}\mathbf{J}_m(2)\mathbf{Q}^\top$ sử dụng ma trận trực giao $\mathbf{Q}$ lấy từ phân rã QR của một ma trận Gauss, rồi ghi lại trung vị qua $20$ lần rút ngẫu nhiên của $\max_i|\hat\lambda_i-2|$ đối với các trị riêng máy tính ra $\hat\lambda_i$. Hãy đối chiếu với $\epsilon_{\textrm{mach}}^{1/m}$. Sau đó lặp lại thí nghiệm với ma trận đối xứng $\mathbf{Q}(2\mathbf{I})\mathbf{Q}^\top$.
    1. Giả sử $\mathbf{A}$ và $\mathbf{E}$ cùng đối xứng. Hãy dùng mệnh đề Rayleigh ở :numref:`subsec_mdl-rayleigh` để chứng minh $\lambda_{\max}(\mathbf{A}+\mathbf{E})\le\lambda_{\max}(\mathbf{A})+\|\mathbf{E}\|_2$ và $\lambda_{\min}(\mathbf{A}+\mathbf{E})\ge\lambda_{\min}(\mathbf{A})-\|\mathbf{E}\|_2$. Kết quả này giải thích hiện tượng đối xứng ở ý (b) ra sao?
    1. Hãy chứng minh định lý Courant–Fischer $\lambda_j=\max_{\dim U=j}\ \min_{\mathbf 0\neq\mathbf x\in U}R(\mathbf x)$ cho ma trận đối xứng $\mathbf A$ có các trị riêng $\lambda_1\ge\cdots\ge\lambda_n$. Để chứng minh cận trên, hãy lấy giao của $U$ với $\operatorname{span}(\mathbf v_j,\ldots,\mathbf v_n)$ có số chiều $n-j+1$, nhờ đó phần giao chứa ít nhất một đường thẳng; để chứng minh cận dưới, hãy chọn $U=\operatorname{span}(\mathbf v_1,\ldots,\mathbf v_j)$. Từ đó hãy suy ra bất đẳng thức Weyl $|\lambda_j(\mathbf A+\mathbf E)-\lambda_j(\mathbf A)|\le\|\mathbf E\|_2$ với mọi $j$, mở rộng ý (c) cho toàn bộ các trị riêng.
   :exlabel:`ex_mdl-eigendecomposition-computed-eigenvalue-accuracy`

<!--en:cb98fd12-->
1. [code] **Đỉnh tín hiệu tách khỏi phổ khối.** ● :numref:`subsec_mdl-sample-covariance-mp` xem phổ khối Marchenko–Pastur là miền trải của các trị riêng nhiễu thuần túy. Giả sử dữ liệu chứa một hướng tín hiệu thực sự: $n$ mẫu có các tọa độ Gauss độc lập phương sai $1$, riêng tọa độ đầu tiên có phương sai $1+\beta$. Khi $n\to\infty$ với $c=d/n$ cố định, :citet:`Baik.Silverstein.2006` chứng minh rằng trị riêng lớn nhất của $\mathbf{C}=\tfrac1n\mathbf{X}^\top\mathbf{X}$ hội tụ về

   $$
   \lambda_{\max}\to\begin{cases}(1+\sqrt c)^2, & \beta\le\sqrt c,\\
   (1+\beta)\left(1+c/\beta\right), & \beta>\sqrt c.\end{cases}
   $$

    1. Với $n=2000$ và $d=500$, hãy tính trị riêng lớn nhất của $\mathbf{C}$ ứng với $\beta\in\{0,0.3,0.5,0.7,1,2\}$, lấy trung bình qua năm lần sinh mẫu, rồi so sánh với công thức dự đoán.
    1. Cố định $d=500$ và $\beta=0.4$. Hãy dùng công thức trên để tìm cỡ mẫu $n$ mà vượt qua ngưỡng đó trị riêng lớn nhất sẽ tách khỏi phổ khối. Sau đó tăng số lượng mẫu lần lượt qua $n\in\{500,1000,2000,4000,8000\}$, rồi đối chiếu trị riêng lớn nhất với mép phổ khối, với giá trị dự đoán lý thuyết và với trị riêng lớn nhất khi $\beta=0$ ở cùng cỡ mẫu $n$. Vì sao sự tách biệt lại khó nhận ra ở $n=4000$?
    1. Một người thực hành chỉ giữ lại những thành phần chính có trị riêng vượt quá mép trên của phổ khối. Ở tỷ lệ $c=1/4$, phương sai của một hướng phải lớn ít nhất bao nhiêu thì hướng đó mới được giữ lại? Cần bao nhiêu mẫu trên mỗi chiều để phát hiện được một hướng có phương sai cao hơn các hướng còn lại đúng $10\%$?
   :exlabel:`ex_mdl-eigendecomposition-spiked-covariance`

<!--en:74216e99-->
[Thảo luận](https://d2l.discourse.group/t/411)

<!--en:91071da4-->
[Thảo luận](https://d2l.discourse.group/t/1086)

<!--en:d25e7816-->
[Thảo luận](https://d2l.discourse.group/t/1087)

<!--en:d25e7816-2-->
[Thảo luận](https://d2l.discourse.group/t/1087)

<!--en:0ad021f7-->
Phân rã trị riêng<br>**vector riêng · chéo hóa và lũy thừa ma trận · phổ khiếm khuyết và phổ phức · định lý phổ · dạng toàn phương**

<!--en:07e092c7-->
::: {.slide title="Tác động ma trận lặp lại: P⁵⁰ hội tụ về đâu?"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:51515f10-->
- **Ánh xạ tuyến tính lặp trong học máy:** Mạng tuyến tính sâu áp dụng $\mathbf{W}^{50}\mathbf{x}$, hạ gradient trên hàm bậc hai cập nhật sai số theo $(\mathbf{I} - \eta\mathbf{H})^k$, còn chuỗi Markov lặp ma trận chuyển trạng thái $\mathbf{p}_{k+1} = \mathbf{P}\mathbf{p}_k$.

<!--en:b931c8b8-->
- **Người lướt web ngẫu nhiên trên hai trang:** Từ trang 1, nhấp sang trang 1 hoặc 2 với xác suất mỗi bên bằng $1/2$; từ trang 2, quay về 1 với xác suất $1/4$ hoặc ở lại với xác suất $3/4$:
  $$\mathbf{P} = \begin{bmatrix}1/2 & 1/4 \\ 1/2 & 3/4\end{bmatrix}$$

<!--en:a5bc4ceb-->
- **Ổn định nhanh chóng:** Xuất phát từ $\mathbf{p}_0 = (1, 0)$, các bước lặp tiến triển $(0.5, 0.5)$ $\to$ $(0.375, 0.625)$ $\to$ $(0.344, 0.656)$. Các vector riêng giải thích cả giới hạn lẫn tốc độ hội tụ chính xác.

<!--en:d1b9821f-->
::: {.slide title="Vector riêng: những hướng mà ma trận chỉ kéo giãn"}

<!--en:55623f5d-->
[Định nghĩa cốt lõi]{.kicker}

<!--en:16d1c86a-->
- **Phương trình cặp riêng ($\mathbf{v} \neq \mathbf{0}$):** Vector khác không $\mathbf{v}$ là *vector riêng* của $\mathbf{A}$ với *trị riêng* $\lambda$ nếu $\mathbf{A}$ tác động lên $\mathbf{v}$ thuần túy như phép nhân vô hướng:
  $$\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$$

<!--en:5700a82a-->
- **Các cặp riêng của ma trận lướt web:** $\mathbf{P}(1, 2) = 1\cdot(1, 2)$ (hướng dừng, $\lambda_1 = 1$) và $\mathbf{P}(1, -1) = \tfrac{1}{4}(1, -1)$ (hướng sai số suy giảm, $\lambda_2 = 1/4$).

<!--en:66b1f7ef-->
- **Hướng không bị xoay so với trục kéo giãn cực đại:** Vector riêng đánh dấu các hướng *không bị xoay*; chúng trùng với các trục hình elip của đường tròn đơn vị biến đổi đối với ma trận đối xứng, nhưng không trùng đối với ma trận tổng quát.

<!--en:fc67d781-->
::: {.slide title="Tìm trị riêng qua phương trình det(A − λI) = 0"}

<!--en:a7d96a6e-->
[Đa thức đặc trưng]{.kicker}

<!--en:9220199f-->
- **Điều kiện suy biến:** Viết lại $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ thành $(\mathbf{A} - \lambda\mathbf{I})\mathbf{v} = \mathbf{0}$ cho thấy vector riêng khác không $\mathbf{v}$ tồn tại khi và chỉ khi $\mathbf{A} - \lambda\mathbf{I}$ suy biến:
  $$p(\lambda) = \det(\mathbf{A} - \lambda\mathbf{I}) = 0$$

<!--en:9ed3f91b-->
- **Giải chi tiết ma trận lướt web cỡ $2 \times 2$:** $\det(\mathbf{P} - \lambda\mathbf{I}) = (\tfrac{1}{2}-\lambda)(\tfrac{3}{4}-\lambda) - \tfrac{1}{8} = \lambda^2 - \tfrac{5}{4}\lambda + \tfrac{1}{4} = (\lambda - 1)(\lambda - \tfrac{1}{4})$, cho hai nghiệm $\lambda_1 = 1$ và $\lambda_2 = 1/4$.

<!--en:7a873051-->
- **Giải tìm không gian riêng:** Thay $\lambda_1 = 1$ vào $(\mathbf{P} - \mathbf{I})\mathbf{v} = \mathbf{0}$ cho $-\tfrac{1}{2}v_1 + \tfrac{1}{4}v_2 = 0 \implies \mathbf{v}_1 = (1, 2)$; thay $\lambda_2 = 1/4$ cho $\tfrac{1}{4}v_1 + \tfrac{1}{4}v_2 = 0 \implies \mathbf{v}_2 = (1, -1)$.

<!--en:5c8470bc-->
::: {.slide title="Cách các thư viện tính trị riêng trong thực tế"}

<!--en:6b28b2b8-->
[Bộ giải trị riêng bằng phương pháp số]{.kicker}

<!--en:dc9d14ac-->
- **Không bao giờ giải trực tiếp $p(\lambda) = 0$:** Với $n \ge 5$, không có công thức nghiệm căn thức dạng đóng, và nghiệm đa thức cực kỳ nhạy cảm với sai số làm tròn hệ số.

<!--en:827cdce7-->
- **Biến đổi đồng dạng trực giao lặp (QR / Schur):** Các bộ giải áp dụng $\mathbf{A}_{k+1} = \mathbf{Q}_k^\top\mathbf{A}_k\mathbf{Q}_k$ nhằm triệt tiêu dần phần ngoài đường chéo mà vẫn bảo toàn các trị riêng.

<!--en:b023b24c-->
- **Đọc trực tiếp từ dạng tam giác:** Khi đã về dạng tam giác trên, $\det(\mathbf{U} - \lambda\mathbf{I}) = \prod_i (u_{ii} - \lambda)$ hiển thị toàn bộ các trị riêng ngay trên đường chéo.

<!--en:91f67ff8-->
::: {.slide title="Chéo hóa biến lũy thừa ma trận thành lũy thừa vô hướng"}

<!--en:68039e91-->
[Chéo hóa]{.kicker}

<!--en:75bae96a-->
- **Phân tích nhân tử theo cơ sở riêng ($\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$):** Xếp $n$ vector riêng độc lập tuyến tính vào các cột của $\mathbf{V}$ cho $\mathbf{A}\mathbf{V} = \mathbf{V}\boldsymbol{\Lambda}$.

<!--en:b4aabba2-->
- **Lũy thừa rút gọn liên tiếp:** Các cặp bên trong $\mathbf{V}^{-1}\mathbf{V} = \mathbf{I}$ tự triệt tiêu trong $\mathbf{A}^k = \mathbf{V}\boldsymbol{\Lambda}^k\mathbf{V}^{-1}$, nên $\mathbf{A}^k\mathbf{x} = \sum_{i=1}^n c_i\lambda_i^k\mathbf{v}_i$ ($\mathbf{c} = \mathbf{V}^{-1}\mathbf{x}$).

<!--en:c67927b8-->
- **Dạng đóng cho bài toán lướt web:** $\mathbf{p}_k = \tfrac{1}{3}(1, 2) + \tfrac{2}{3}(\tfrac{1}{4})^k(1, -1) \to (1/3, 2/3)$ với sai số chia cho $4$ sau mỗi lần nhấp.

<!--en:dd43fd2c-->
::: {.slide title="Kiểm chứng khai triển riêng dạng đóng"}

<!--en:5efedb90-->
[Chéo hóa bằng mã lệnh]{.kicker}

<!--en:4b09123a-->
Năm mươi phép nhân ma trận $\mathbf{P}^{50}\mathbf{p}_0$ và công thức lũy thừa vô hướng $\sum_i c_i \lambda_i^{50}\mathbf{v}_i$ khớp nhau tới độ chính xác máy, với sai số liên tiếp chia cho $4$ ở mỗi bước:

<!--en:e940118e-->
**Hàm ma trận tổng quát:** Cùng công thức cơ sở riêng đó xác định ma trận nghịch đảo $\mathbf{A}^{-1} = \mathbf{V}\boldsymbol{\Lambda}^{-1}\mathbf{V}^{-1}$ (khi mọi $\lambda_i \neq 0$) và hàm mũ ma trận $e^{\mathbf{A}t} = \mathbf{V}e^{\boldsymbol{\Lambda}t}\mathbf{V}^{-1}$ cho hệ phương trình vi phân thời gian liên tục $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$.

<!--en:e9430aeb-->
::: {.slide title="Bất biến đồng dạng: vết và định thức"}

<!--en:4aaadf4b-->
[Tính đồng dạng và bất biến]{.kicker}

<!--en:df7b6c5b-->
- **Độc lập với cơ sở:** Các ma trận đồng dạng $\mathbf{A}' = \mathbf{B}\mathbf{A}\mathbf{B}^{-1}$ có cùng đa thức đặc trưng $\det(\mathbf{A} - \lambda\mathbf{I}) = \prod_{i=1}^n (\lambda_i - \lambda)$.

<!--en:a9366444-->
- **Đồng nhất thức cho vết và định thức:** $\operatorname{tr}\mathbf{A} = \sum_{i=1}^n \lambda_i$ và $\det\mathbf{A} = \prod_{i=1}^n \lambda_i$ đúng với mọi ma trận vuông.

<!--en:4ec40e25-->
- **Công thức nhanh cỡ $2 \times 2$:** $p(\lambda) = \lambda^2 - (\operatorname{tr}\mathbf{A})\lambda + \det\mathbf{A} = 0$.

<!--en:57c0eb7c-->
::: {.slide title="Trị riêng phân biệt đảm bảo tính độc lập tuyến tính"}

<!--en:9852fda4-->
[Bội nghiệm và tính chéo hóa được]{.kicker}

<!--en:7aac4cfe-->
- **Trị riêng phân biệt $\implies$ vector riêng độc lập:** Chứng minh bằng hệ thức phụ thuộc ngắn nhất qua phép tác động $\mathbf{A} - \lambda_m\mathbf{I}$ cho thấy $n$ trị riêng phân biệt luôn chéo hóa được $\mathbf{A}$.

<!--en:76573358-->
- **Cận bội nghiệm ($1 \le g(\lambda) \le a(\lambda)$):** Bội hình học $g(\lambda) = \dim\ker(\mathbf{A} - \lambda\mathbf{I})$ không bao giờ vượt quá bội nghiệm đại số $a(\lambda)$.

<!--en:989bd8ce-->
- **Tiêu chuẩn chéo hóa được:** $\mathbf{A}$ chéo hóa được trên $\mathbb{C}$ khi và chỉ khi $g(\lambda) = a(\lambda)$ với mọi trị riêng $\lambda$.

<!--en:6da75ed7-->
::: {.slide title="Ma trận khiếm khuyết: phép trượt ngang thiếu cơ sở riêng"}

<!--en:230650df-->
[Khi phép chéo hóa thất bại]{.kicker}

<!--en:4f08bac6-->
- **Nghiệm kép ($\lambda = 1$ lặp hai lần):** Với phép trượt ngang $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$, ta có $\det(\mathbf{T} - \lambda\mathbf{I}) = (1 - \lambda)^2 = 0$, nên bội đại số là $a(1) = 2$.

<!--en:78bf7c71-->
- **Phương riêng duy nhất ($g(1) = 1$):** Giải $(\mathbf{T} - \mathbf{I})\mathbf{v} = \left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)\mathbf{v} = \mathbf{0}$ buộc $v_2 = 0$, chỉ còn lại trục hoành $\operatorname{span}\{(1, 0)\}$.

<!--en:d8a2e493-->
- **Trôi tuyến tính dưới lũy thừa:** Vì $g(1) < a(1)$, ma trận $\mathbf{T}$ *khiếm khuyết*; lũy thừa $\mathbf{T}^k = \left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ tăng tuyến tính theo $k$ dù $\lambda = 1$.

<!--en:227feb56-->
::: {.slide title="Khối Jordan nhân λᵏ với một đa thức theo k"}

<!--en:0f2d91f9-->
[Dạng chuẩn Jordan]{.kicker}

<!--en:abd93422-->
- **Khối Jordan ($\mathbf{J}_m(\lambda) = \lambda\mathbf{I} + \mathbf{N}$):** Toán tử dịch chuyển lũy linh $\mathbf{N}^m = \mathbf{0}$ cho $\mathbf{J}_2(\lambda)^k = \lambda^k\mathbf{I} + k\lambda^{k-1}\mathbf{N}$.

<!--en:cd5fe572-->
- **Khuếch đại quá độ:** Tại $\lambda = 0.99$, đại lượng $k(0.99)^{k-1}$ tăng lên tới $37.0$ ở $k = 100$ trước khi suy giảm.

<!--en:123cc1fe-->
::: {.slide title="Khối Jordan nhân λᵏ với một đa thức theo k (tiếp)"}

<!--en:0f2d91f9-2-->
[Dạng chuẩn Jordan]{.kicker}

<!--en:b8d52b9d-->
::: {.slide title="Trị riêng phức mã hóa phép quay kết hợp co giãn"}

<!--en:7a8e3bc2-->
[Phổ phức trong ma trận thực]{.kicker}

<!--en:98e9804b-->
- **Mặt phẳng bất biến thực:** Tách $\mathbf{A}(\mathbf{u} + i\mathbf{v}) = (a + ib)(\mathbf{u} + i\mathbf{v})$ thành phần thực và phần ảo cho $\mathbf{B}^{-1}\mathbf{A}\mathbf{B} = r\mathbf{R}_\theta$ trong cơ sở $\mathbf{B} = [\mathbf{v}\;\;\mathbf{u}]$.

<!--en:7ad9bf2b-->
- **Mô-đun và góc quay:** Co giãn theo hệ số $r = \sqrt{a^2 + b^2}$ và quay một góc $\theta = \arg(a + ib)$.

<!--en:c1f34002-->
- **Ma trận xuyên suốt $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$:** $\lambda = 2 \pm i = \sqrt{5}\,e^{\pm i\,26.6^\circ}$.

<!--en:1da9503e-->
::: {.slide title="Quỹ đạo xoắn ốc elip của ma trận xuyên suốt A"}

<!--en:241031c3-->
[Phổ phức bằng mã lệnh]{.kicker}

<!--en:001bb5f3-->
Trích xuất phần thực và phần ảo của vector riêng phức biến đổi $\mathbf{A}$ về đúng khối $\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$, trong khi hệ tọa độ chuẩn cho thấy tỷ số chuẩn qua từng bước không đồng đều:

<!--en:a23ab865-->
::: {.slide title="Quỹ đạo xoắn ốc elip của ma trận xuyên suốt A (tiếp)"}

<!--en:241031c3-2-->
[Phổ phức bằng mã lệnh]{.kicker}

<!--en:23094045-->
**Vì sao tỷ số qua từng bước dao động giữa $1.4$ và $3.5$:** Phép quay–co giãn chỉ đồng đều trong cơ sở không trực giao $(\mathbf{v}, \mathbf{u})$; trong hệ tọa độ chuẩn, các điểm lặp xoắn ốc dọc theo những hình elip nghiêng có tốc độ tăng trưởng trung bình nhân hội tụ về $\sqrt{5} \approx 2.236$.

<!--en:ae095b18-->
::: {.slide title="Ba hành vi sơ cấp của ma trận vuông thực"}

<!--en:52fed4ce-->
[Tổng hợp dạng chuẩn Jordan thực]{.kicker}

<!--en:a5f7d86b-->
- **1. Các trị riêng thực phân biệt:** Co giãn hàm mũ thuần túy $\lambda_i^k$ dọc theo các trục thực (ma trận lướt web $\mathbf{P}$, ma trận đối xứng $\mathbf{S}$).

<!--en:8d9b3577-->
- **2. Khối Jordan khiếm khuyết:** Đa thức nhân hàm mũ $k\lambda^{k-1}$ gây trôi tuyến tính hoặc tăng trưởng quá độ (phép trượt ngang $\mathbf{T}$, khối $\mathbf{J}_2(0.99)$).

<!--en:366a9ee5-->
- **3. Cặp nghiệm phức liên hợp:** Quay–co giãn $r^k\mathbf{R}_{k\theta}$ trên một mặt phẳng bất biến 2D (ma trận xuyên suốt $\mathbf{A}$).

<!--en:31c29a8e-->
::: {.slide title="Định lý phổ cho ma trận thực đối xứng"}

<!--en:c572779f-->
[Ma trận đối xứng]{.kicker}

<!--en:934f22cc-->
- **Định lý phổ ($\mathbf{A} = \mathbf{A}^\top \implies \mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$):** Các trị riêng thực $\boldsymbol{\Lambda}$ và các vector riêng trực chuẩn $\mathbf{V}^\top\mathbf{V} = \mathbf{I}$.

<!--en:2831ea0a-->
- **Phần (i) $\lambda$ là số thực:** $\lambda\|\mathbf{v}\|^2 = \mathbf{v}^*\mathbf{A}\mathbf{v} = \bar{\lambda}\|\mathbf{v}\|^2 \implies \lambda \in \mathbb{R}$.

<!--en:c65b9c45-->
- **Phần (ii) các vector $\mathbf{v}_i$ trực giao:** $(\lambda - \mu)\mathbf{u}^\top\mathbf{v} = 0 \implies \mathbf{u} \perp \mathbf{v}$ khi $\lambda \neq \mu$.

<!--en:15632d1d-->
::: {.slide title="Chứng minh quy nạp và hình học của định lý phổ"}

<!--en:c572779f-2-->
[Ma trận đối xứng]{.kicker}

<!--en:061efea5-->
- **Chứng minh phần (iii) – quy nạp trên phần bù trực giao:** Cho vector riêng đơn vị $\mathbf{v}_1$ của $\mathbf{A}$, tính đối xứng giữ cho không gian con $(n-1)$ chiều $U = \mathbf{v}_1^\perp$ bất biến vì $\mathbf{x} \perp \mathbf{v}_1 \implies (\mathbf{A}\mathbf{x})^\top\mathbf{v}_1 = \mathbf{x}^\top(\mathbf{A}\mathbf{v}_1) = \lambda_1(\mathbf{x}^\top\mathbf{v}_1) = 0$.

<!--en:dc98e144-->
- **Thu hẹp lên $U$:** Chọn cơ sở trực chuẩn $\mathbf{Q} \in \mathbb{R}^{n \times (n-1)}$ của $U$ tạo ra ma trận đối xứng nhỏ hơn kích thước $(n-1) \times (n-1)$ là $\mathbf{C} = \mathbf{Q}^\top\mathbf{A}\mathbf{Q}$, có cơ sở riêng trực chuẩn hoàn thiện $\mathbf{V} = [\mathbf{v}_1\;\;\mathbf{Q}\mathbf{V}']$.

<!--en:3a880094-->
- **Hình học quay–co giãn–quay:** Vì $\mathbf{V}^{-1} = \mathbf{V}^\top$, tác động một ma trận đối xứng $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ đơn giản là quay hệ trục riêng trực chuẩn trùng vào hệ trục chuẩn ($\mathbf{V}^\top$), kéo giãn từng trục theo $\lambda_i$ ($\boldsymbol{\Lambda}$), rồi quay ngược lại ($\mathbf{V}$).

<!--en:de6b2b71-->
- **Ví dụ ma trận đối xứng $\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$:** Hai vector riêng đơn vị $(1, 1)/\sqrt{2}$ ($\lambda_1 = 3$) và $(1, -1)/\sqrt{2}$ ($\lambda_2 = 1$) vuông góc với nhau, nằm thẳng hàng với các bán trục của hình elip đầu ra.

<!--en:328c3b8e-->
::: {.slide title="Dạng toàn phương và tính xác định dương"}

<!--en:12555027-->
[Dạng toàn phương]{.kicker}

<!--en:38094e0a-->
- **Tổng các bình phương trong hệ tọa độ riêng:** Thay $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ và $\mathbf{y} = \mathbf{V}^\top\mathbf{x}$ giúp tách rời mọi dạng toàn phương đối xứng:
  $$\mathbf{x}^\top\mathbf{A}\mathbf{x} = \mathbf{y}^\top\boldsymbol{\Lambda}\mathbf{y} = \sum_{i=1}^n \lambda_i\,y_i^2 = \sum_{i=1}^n \lambda_i (\mathbf{v}_i^\top\mathbf{x})^2$$

<!--en:472b6319-->
- **Tính xác định dấu từ dấu của các trị riêng:**
  - *Xác định dương* ($\mathbf{A} \succ 0$, hình bát): $\mathbf{x}^\top\mathbf{A}\mathbf{x} > 0$ với mọi $\mathbf{x} \neq \mathbf{0} \iff$ mọi $\lambda_i > 0$.
  - *Bán xác định dương* ($\mathbf{A} \succeq 0$, hình máng): $\mathbf{x}^\top\mathbf{A}\mathbf{x} \ge 0$ với mọi $\mathbf{x} \iff$ mọi $\lambda_i \ge 0$.
  - *Không xác định dấu* (yên ngựa): các trị riêng $\lambda_i$ trái dấu nhau.

<!--en:bb2fce15-->
::: {.slide title="Ma trận Gram, ma trận Hesse và kiểm định Cholesky"}

<!--en:1e9896d3-->
[Tính xác định dương trong học máy]{.kicker}

<!--en:1337be84-->
- **Nơi xuất hiện ma trận PD và PSD trong học sâu:**
  - *Ma trận Gram và hiệp phương sai:* Với mọi $\mathbf{X}$, ta có $\mathbf{x}^\top(\mathbf{X}^\top\mathbf{X})\mathbf{x} = \|\mathbf{X}\mathbf{x}\|^2 \ge 0$, nên $\mathbf{X}^\top\mathbf{X} \succeq 0$, và $\mathbf{X}^\top\mathbf{X} \succ 0 \iff \mathbf{X}$ đủ hạng cột.
  - *Cực tiểu địa phương chặt:* Tại điểm tới hạn $\nabla f(\mathbf{x}^\star) = \mathbf{0}$, ma trận Hesse xác định dương $\nabla^2 f(\mathbf{x}^\star) \succ 0$ chặn dưới số hạng Taylor bậc hai bởi $\tfrac{1}{2}\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$.
  - *Phân rã Cholesky ($\mathbf{A} = \mathbf{L}\mathbf{L}^\top$):* Kiểm tra sự tồn tại của nhân tử Cholesky tam giác dưới $\mathbf{L}$ có đường chéo dương là phép thử số học nhanh nhất cho $\mathbf{A} \succ 0$, đồng thời giúp sinh các vector Gauss tương quan $\mathbf{L}\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{A})$.

<!--en:ba99387b-->
::: {.slide title="Thương Rayleigh chặn độ co giãn bậc hai"}

<!--en:d2aaf5d0-->
[Đặc trưng biến phân]{.kicker}

<!--en:89916bcc-->
- **Trung bình lồi của các trị riêng:** Với vector đơn vị $\mathbf{x}$ ($\mathbf{y} = \mathbf{V}^\top\mathbf{x}$), ta có $R(\mathbf{x}) = \frac{\mathbf{x}^\top\mathbf{A}\mathbf{x}}{\mathbf{x}^\top\mathbf{x}} = \sum_{i=1}^n \lambda_i y_i^2 \in [\lambda_{\min}, \lambda_{\max}]$.

<!--en:16caa032-->
- **Độ kéo giãn cực đại:** Trên $\mathbf{A}^\top\mathbf{A}$, ta có $\max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\|^2 = \lambda_{\max}(\mathbf{A}^\top\mathbf{A}) = \|\mathbf{A}\|_2^2$.

<!--en:5a86c1fe-->
- **Giới hạn cỡ bước hạ gradient:** Trên $\tfrac{1}{2}\mathbf{x}^\top\mathbf{A}\mathbf{x}$, điều kiện $|1 - \eta\lambda_i| < 1$ đòi hỏi $0 < \eta < 2/\lambda_{\max}$.

<!--en:8604b65e-->
::: {.slide title="Nhiễu trong hiệp phương sai mẫu: luật Marchenko–Pastur"}

<!--en:05948379-->
[Thống kê nhiều chiều]{.kicker}

<!--en:23b0ae88-->
- **Phổ khối Marchenko–Pastur:** Với $n$ mẫu nhiễu thuần túy trong $\mathbb{R}^d$ ($c = d/n$), các trị riêng của $\mathbf{C} = \tfrac{1}{n}\mathbf{X}^\top\mathbf{X}$ trải trên đoạn $[(1 - \sqrt{c})^2, (1 + \sqrt{c})^2]$ (bằng $[0.25, 2.25]$ khi $c = 1/4$).

<!--en:96172acd-->
- **Phát hiện tín hiệu:** Chỉ những trị riêng tách vượt lên trên $(1 + \sqrt{c})^2$ mới phản ánh cấu trúc dữ liệu thực sự.

<!--en:ccc614e8-->
::: {.slide title="Kiểm tra khái niệm: trị riêng, lũy thừa và tính xác định dương"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:097cb772-->
1. **Tìm trị riêng từ vết và định thức:** Một ma trận kích thước $2 \times 2$ có $\operatorname{tr}\mathbf{A} = 8$ và $\det\mathbf{A} = 15$. Hai trị riêng của nó bằng bao nhiêu?

<!--en:2ec0b02b-->
2. **Hai cách kiểm tra tính xác định dương:** Không giải nghiệm đa thức $p(\lambda)$, hãy nêu hai chứng minh độc lập rằng $\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ xác định dương nghiêm ngặt.

<!--en:0e8baef2-->
3. **Thiếu hụt hạng khi $d > n$:** Nếu bạn tính ma trận hiệp phương sai mẫu $\mathbf{C}$ kích thước $512 \times 512$ từ một minibatch gồm $n = 256$ vector embedding đã quy tâm, $\mathbf{C}$ bắt buộc có ít nhất bao nhiêu trị riêng bằng không?

<!--en:349c6fac-->
**Đáp án:**
**1.** Nghiệm của $\lambda^2 - 8\lambda + 15 = (\lambda - 3)(\lambda - 5) = 0$, nên $\lambda_1 = 5$ và $\lambda_2 = 3$.
**2.** (i) $\operatorname{tr}\mathbf{S} = 4 > 0$ và $\det\mathbf{S} = 3 > 0$, nên cả hai trị riêng thực đều dương; (ii) tách bình phương đủ cho $\mathbf{x}^\top\mathbf{S}\mathbf{x} = x_1^2 + x_2^2 + (x_1 + x_2)^2 > 0$ với mọi $\mathbf{x} \neq \mathbf{0}$.
**3.** Quy tâm $256$ hàng làm hạng còn tối đa $n - 1 = 255$, nên $\mathbf{C}$ có ít nhất $512 - 255 = 257$ trị riêng bằng không và không thể nghịch đảo nếu không điều chuẩn.

<!--en:b878817b-->
::: {.slide title="Tóm tắt: phân rã trị riêng"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:4617f689-->
| Khái niệm | Dạng toán học | Tính chất chính / vai trò trong học sâu |

<!--en:b33c887e-->
| **Cặp trị riêng và đa thức** | $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$, $\det(\mathbf{A} - \lambda\mathbf{I}) = 0$ | Phương bất biến co giãn theo $\lambda$; $\operatorname{tr}\mathbf{A} = \sum_i \lambda_i$ và $\det\mathbf{A} = \prod_i \lambda_i$ |

<!--en:bbd9fc94-->
| **Chéo hóa và lũy thừa** | $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$, $\mathbf{A}^k\mathbf{x} = \sum_i c_i \lambda_i^k \mathbf{v}_i$ | Tồn tại khi và chỉ khi $g(\lambda) = a(\lambda)$ với mọi $\lambda$; tách động lực $k$ bước thành các lũy thừa vô hướng |

<!--en:69f87fcb-->
| **Trường hợp khiếm khuyết và phức** | $\mathbf{J}_2(\lambda)^k = \lambda^k\mathbf{I} + k\lambda^{k-1}\mathbf{N}$, $\lambda = r e^{\pm i\theta}$ | Thiếu vector riêng gây tăng trưởng quá độ $k\lambda^{k-1}$; cặp nghiệm phức quay và co giãn mặt phẳng 2 chiều |

<!--en:ce6541e9-->
| **Định lý phổ** | $\mathbf{A} = \mathbf{A}^\top \implies \mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ | Mọi ma trận đối xứng thực có trị riêng thực và cơ sở riêng trực chuẩn ($\mathbf{V}^{-1} = \mathbf{V}^\top$) |

<!--en:4ce070cf-->
| **Dạng toàn phương và Rayleigh** | $\mathbf{x}^\top\mathbf{A}\mathbf{x} = \sum_i \lambda_i y_i^2$, $R(\mathbf{x}) \in [\lambda_{\min}, \lambda_{\max}]$ | $\mathbf{A} \succ 0 \iff$ mọi $\lambda_i > 0$; chặn trên cỡ bước hạ gradient tại $\eta < 2/\lambda_{\max}$ |

<!--en:f8d35536-->
| **Phổ khối Marchenko–Pastur** | $\lambda(\tfrac{1}{n}\mathbf{X}^\top\mathbf{X}) \in [(1-\sqrt{c})^2, (1+\sqrt{c})^2]$ | Trị riêng mẫu nhiễu thuần túy trải rộng theo $c = d/n$; chỉ đỉnh nhọn vượt $(1+\sqrt{c})^2$ mới là tín hiệu |
