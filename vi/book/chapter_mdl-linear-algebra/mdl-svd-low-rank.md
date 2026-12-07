<!--en:7def598f-->
# Phân tích giá trị suy biến và xấp xỉ hạng thấp

<!--en:215fd002-->
Trong :numref:`sec_mdl-eigendecompositions`, ta đã thấy phân rã trị riêng mô tả một ma trận vuông thông qua những hướng mà nó chỉ kéo giãn đơn thuần, biến lũy thừa của ma trận thành lũy thừa đơn giản của các con số. Tuy nhiên, hầu hết các ma trận trong học sâu không giống như vậy. Một ma trận trọng số ánh xạ đầu vào có độ rộng này sang đầu ra có độ rộng khác, còn một ma trận dữ liệu có mỗi hàng là một mẫu và mỗi cột là một đặc trưng. Cả hai đều không được áp dụng lặp đi lặp lại lên chính đầu ra của mình, và cả hai đều không nhất thiết phải vuông. Ngay cả khi một ma trận *là* ma trận vuông, các trị riêng vẫn có thể làm ta thất vọng. Phép trượt $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ là ma trận *khiếm khuyết*, chỉ có duy nhất một hướng vector riêng trong khi mặt phẳng cần tới hai hướng, và trong :numref:`sec_mdl-spectra-in-practice` ta đã gặp một ma trận có lũy thừa bậc sáu kéo giãn một vector gấp mười lần dù cả hai trị riêng của nó đều nhỏ hơn 1. Ta cần một phép phân tích nhân tử tồn tại cho *mọi* ma trận, đo trực tiếp độ kéo giãn và cho biết cần tối thiểu bao nhiêu con số để xấp xỉ tốt một ma trận lớn.

<!--en:20b036c5-->
Một bức ảnh cụ thể giúp ta dễ dàng hình dung yêu cầu cuối cùng đó. Một bức ảnh mèo đa cấp xám kích thước $400\times500$ điểm ảnh đơn giản là một ma trận gồm 200 000 con số. Giống như mọi ma trận khác, nó có thể được viết thành tổng của các thành phần hạng một, mỗi thành phần tạo thành từ tích ngoài của một cột đơn lẻ và một hàng đơn lẻ. Đáng chú ý thay, chỉ hai mươi thành phần được chọn khéo léo (18 020 con số, tức 9% dữ liệu gốc) đã tái tạo bức ảnh với sai số tương đối chỉ 8% (:numref:`fig_mdl-la-eckart-young`). Hai mươi thành phần nào làm được điều này, và liệu có bộ hai mươi thành phần nào khác làm tốt hơn không? Cùng câu hỏi đó nảy sinh khắp nơi trong học sâu: nó cho biết một bộ thích nghi tinh chỉnh cho mô hình lớn cần bao nhiêu tham số, và những hướng nào trong tập dữ liệu thực sự đáng giữ lại.

<!--en:ed208837-->
Ý tưởng then chốt là ngừng đòi hỏi một cơ sở duy nhất phục vụ cho cả đầu vào lẫn đầu ra. Nếu cho phép một cơ sở trực chuẩn cho không gian đầu vào và một cơ sở trực chuẩn riêng cho không gian đầu ra, thì *mọi* ma trận đều rút gọn về một danh sách các hệ số kéo giãn không âm độc lập $\sigma_1\ge\sigma_2\ge\cdots\ge0$. Chỉ từ một danh sách duy nhất đó, ta có thể đọc ra hạng của ma trận, xấp xỉ hạng thấp tốt nhất của nó, phép phân tích thành phần chính, nghiệm bình phương tối thiểu và mức độ nhạy cảm của một hệ tuyến tính trước sai số đo đạc. Nhắc lại rằng :numref:`sec_linear-algebra` đã giới thiệu hai cách đo độ lớn của một ma trận: chuẩn Frobenius $\|\mathbf{A}\|_F$ (căn bậc hai của tổng bình phương các phần tử) và chuẩn phổ $\|\mathbf{A}\|_2$ (hệ số lớn nhất mà $\mathbf{A}$ có thể kéo giãn một vector đơn vị). Trong mục này, cả hai chuẩn đều trở thành những hàm đơn giản của các giá trị suy biến $\sigma_i$.

<!--en:e200037c-->
Hai kết quả chính làm điểm tựa cho toàn bộ phần sau: sự tồn tại của phân tích giá trị suy biến cho mọi ma trận, và định lý Eckart–Young đảm bảo rằng việc cắt cụt phân rã này mang lại xấp xỉ tốt nhất ở mọi hạng. Từ đó, nghịch đảo giả và số điều kiện suy ra chỉ sau vài dòng. Tiểu mục cuối cùng kết nối những công cụ này với học sâu hiện đại và có thể bỏ qua trong lần đọc đầu. Tất cả các thí nghiệm số dưới đây đều dùng NumPy; xuyên suốt bài, $\mathbf{T}$ ký hiệu ma trận trượt và $\mathbf{A}$ ký hiệu một ma trận tổng quát trừ khi có ghi chú khác.

<!--en:606d4afb-->
## Phân tích giá trị suy biến

<!--en:77b308ce-->
### Phép phân tích nhân tử và ý nghĩa hình học

<!--en:cbeef8ae-->
Trong :numref:`sec_linear-algebra`, ta đã thấy ma trận đối xứng $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ ánh xạ đường tròn đơn vị thành một hình elip có các bán trục nằm dọc theo hai vector riêng $(1,1)$ và $(-1,1)$, với độ dài nửa trục lần lượt bằng 3 và 1. Đáng chú ý là một ma trận *không đối xứng* cũng ánh xạ đường tròn đơn vị thành một hình elip (hoặc ép bẹt nó thành một đoạn thẳng nếu ma trận suy biến), như ta sẽ chứng minh ngay sau đây. Điểm khác biệt nằm ở chỗ các hướng đầu vào trực giao rơi đúng lên các trục của hình elip này không còn trùng với chính các trục đó nữa. Thay vào đó có tới hai hệ cơ sở trực chuẩn, một cho không gian đầu vào và một cho không gian đầu ra, và phân tích giá trị suy biến gọi tên cả hai.

<!--en:58ba3010-->
**Định lý (phân tích giá trị suy biến).** *Mọi ma trận thực $\mathbf{A}$ cỡ $m\times n$ đều viết được dưới dạng*

<!--en:065d86f6-->
*trong đó $\mathbf{U}\in\mathbb{R}^{m\times m}$ và $\mathbf{V}\in\mathbb{R}^{n\times n}$ là các ma trận trực giao ($\mathbf{U}^\top\mathbf{U}=\mathbf{I}$, $\mathbf{V}^\top\mathbf{V}=\mathbf{I}$) còn $\boldsymbol{\Sigma}\in\mathbb{R}^{m\times n}$ bằng không ở mọi vị trí ngoại trừ các phần tử không âm $\sigma_1\ge\sigma_2\ge\cdots\ge\sigma_{\min(m,n)}\ge0$ trên đường chéo chính.* Các cột $\mathbf{v}_i$ của $\mathbf{V}$ là các *vector suy biến phải*, các cột $\mathbf{u}_i$ của $\mathbf{U}$ là các *vector suy biến trái*, và các phần tử đường chéo $\sigma_i$ là các *giá trị suy biến*.

<!--en:5901abc9-->
Theo ngôn ngữ hình học, *mọi* ma trận bất kể hình dạng đều đơn giản là một phép biến đổi trực giao, nối tiếp bởi một phép kéo giãn theo đường chéo, rồi nối tiếp bởi một phép biến đổi trực giao thứ hai. Viết $\mathbf{A}\mathbf{V}=\mathbf{U}\boldsymbol{\Sigma}$ và đọc từng cột thứ $i$ sẽ làm lộ rõ tác động lên từng hướng một:

<!--en:c94a78ec-->
Mỗi hướng đầu vào $\mathbf{v}_i$ được đưa tới hướng đầu ra tương ứng $\mathbf{u}_i$ và kéo giãn theo hệ số $\sigma_i$; khi $n>m$, các hướng đầu vào dư ra $\mathbf{v}_{m+1},\ldots,\mathbf{v}_n$ bị ép về không. Đọc :eqref:`eq_mdl-svd` từ phải sang trái, việc tác động $\mathbf{A}$ lên một vector $\mathbf{x}$ diễn ra qua ba giai đoạn:

<!--en:63fa7c68-->
1. $\mathbf{V}^\top$ quay đầu vào sao cho mỗi vector suy biến phải $\mathbf{v}_i$ trùng với trục tọa độ $\mathbf{e}_i$;

<!--en:5db33b8b-->
2. $\boldsymbol{\Sigma}$ kéo giãn trục thứ $i$ theo hệ số $\sigma_i$ và khi $m\ne n$, nối thêm các tọa độ bằng không hoặc lược bỏ các tọa độ dư thừa để khớp với số chiều đầu ra;

<!--en:82aeabb5-->
3. $\mathbf{U}$ quay các trục đã kéo giãn sao cho trục thứ $i$ hướng dọc theo $\mathbf{u}_i$.

<!--en:5d3fac5f-->
Ở đây "phép quay" là cách gọi tắt thuận tiện cho một ánh xạ trực giao, vốn cũng có thể bao gồm cả phép đối xứng gương.

<!--en:ab918194-->
:numref:`fig_mdl-la-svd-action` minh họa ba giai đoạn này đối với phép trượt $\mathbf{T}$. Các giá trị suy biến của nó là $\sigma_1=1.618$ và $\sigma_2=0.618$; vector suy biến phải thứ nhất $\mathbf{v}_1$ hướng lên một góc $58.3^\circ$ phía trên trục $x$, trong khi hướng ảnh của nó là $\mathbf{u}_1$ hướng ở góc $31.7^\circ$. Vì hệ quy chiếu đầu vào và đầu ra khác nhau nên $\mathbf{U}\ne\mathbf{V}$. Ta sẽ suy ra chính xác các con số này trong :numref:`subsec_mdl-svd-via-ata`.

<!--en:a0bb0486-->
![Phép trượt $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ tác động lên đường tròn đơn vị, đọc từ trái sang phải: $\mathbf{V}^\top$ quay một góc $-58.3^\circ$, $\boldsymbol{\Sigma}$ kéo giãn theo hệ số $\varphi=1.618$ dọc theo trục $x$ và theo hệ số $1/\varphi=0.618$ dọc theo trục $y$, rồi $\mathbf{U}$ quay một góc $31.7^\circ$. Hệ cơ sở đầu vào $\{\mathbf{v}_i\}$ và hệ cơ sở đầu ra $\{\mathbf{u}_i\}$ khác nhau.](../img/mdl-la-svd-action.svg)

<!--en:23e082e8-->
Trong không gian $n$ chiều, cùng ba giai đoạn đó biến dạng mặt cầu đơn vị thành một hình elipsoid có các bán trục là các vector $\sigma_i\mathbf{u}_i$. Nếu chỉ có $r<n$ hướng đầu vào mang giá trị suy biến dương, thì $n-r$ hướng còn lại bị ép về không, và ảnh thu được là một hình elipsoid phẳng $r$ chiều nằm trong bao tuyến tính của $\mathbf{u}_1,\ldots,\mathbf{u}_r$.

<!--en:7671f562-->
**Dạng gọn và dạng mảnh.** Gọi $r$ là số giá trị suy biến dương (trong :numref:`subsec_mdl-svd-subspaces` ta sẽ kiểm chứng rằng $r$ chính là hạng của $\mathbf{A}$). Mọi hàng và cột của $\boldsymbol{\Sigma}$ nằm ngoài $r$ vị trí đầu tiên đều bằng không, nên các vector suy biến ghép cặp với chúng không đóng góp gì vào tích. Lược bỏ những phần tử bằng không đó cho ta *SVD gọn*, $\mathbf{A}=\mathbf{U}_r\boldsymbol{\Sigma}_r\mathbf{V}_r^\top$, trong đó $\mathbf{U}_r\in\mathbb{R}^{m\times r}$ và $\mathbf{V}_r\in\mathbb{R}^{n\times r}$ chứa $r$ vector suy biến đầu tiên còn $\boldsymbol{\Sigma}_r=\operatorname{diag}(\sigma_1,\ldots,\sigma_r)$. Nằm giữa dạng đầy đủ và dạng gọn là *SVD mảnh*, dạng rút gọn mặc định mà các thư viện tính toán số trả về khi được yêu cầu; dạng này giữ lại $\min(m,n)$ cột trong $\mathbf{U}$ và $\mathbf{V}$ đồng thời vẫn ghi nhận các giá trị suy biến bằng không khi $r<\min(m,n)$. Với một ma trận cỡ $3\times2$ có hạng bằng 2, các nhân tử dạng đầy đủ có kích thước $3\times3$, $3\times2$ và $2\times2$, trong khi các nhân tử dạng mảnh có kích thước $3\times2$, $2\times2$ và $2\times2$ (trùng với SVD gọn ở đây vì ma trận có hạng cột đầy đủ). Dạng đầy đủ và dạng mảnh khác nhau bất cứ khi nào ma trận không vuông, còn dạng mảnh và dạng gọn khác nhau bất cứ khi nào ma trận khuyết hạng. :numref:`fig_mdl-la-svd-forms` vẽ một ma trận cỡ $6\times4$ có hạng bằng 3, trường hợp mà cả ba dạng đều khác nhau.

<!--en:3e459e71-->
![Kích thước các nhân tử SVD của một ma trận cỡ $m\times n$ có hạng $r$, vẽ đúng tỷ lệ với $m=6$, $n=4$ và $r=3$: (a) dạng đầy đủ, (b) dạng mảnh, (c) dạng gọn và (d) tổng nhị nguyên gồm $r$ số hạng hạng một. Các ô vuông tô đặc trên đường chéo của $\boldsymbol{\Sigma}$ là các giá trị suy biến dương, còn ô vuông nét đứt là giá trị suy biến bằng không. Các phần nét đứt của $\mathbf{U}$ và $\mathbf{V}^\top$ chỉ nhân với các phần tử bằng 0 của $\boldsymbol{\Sigma}$, nên mỗi dạng nhỏ hơn lược bỏ bớt một số phần trong đó mà không làm thay đổi tích.](../img/mdl-la-svd-forms.svg)

<!--en:d0680536-->
**Tổng nhị nguyên.** Nhân khai triển SVD gọn theo quy tắc cột nhân hàng giúp biểu diễn $\mathbf{A}$ thành tổng có trọng số của các ma trận hạng một, thường được gọi là các *dyad*:

<!--en:2ecf1d3f-->
Mỗi số hạng $\mathbf{u}_i\mathbf{v}_i^\top$ là tích ngoài của một hướng đầu ra với một hướng đầu vào, được nhân tỷ lệ với giá trị suy biến tương ứng, và các số hạng đã được sắp sẵn từ nặng nhất đến nhẹ nhất. Đối với phép trượt, $\mathbf{T}=\varphi\,\mathbf{u}_1\mathbf{v}_1^\top+\varphi^{-1}\,\mathbf{u}_2\mathbf{v}_2^\top$, tách ma trận thành một phần có trọng số $1.618$ và phần thứ hai có trọng số $0.618$. Chỉ giữ lại những phần nặng nhất chính là ý tưởng cốt lõi của xấp xỉ hạng thấp trong :numref:`subsec_mdl-eckart-young`.

<!--en:6c4b9b93-->
### Tính tồn tại

<!--en:4670fa6f-->
Các đại lượng $\sigma_i$, $\mathbf{v}_i$ và $\mathbf{u}_i$ từ đâu mà có, và vì sao các hướng đầu ra lại tự động trực chuẩn? Định lý phổ trong :numref:`subsec_mdl-spectral-theorem` đảm bảo rằng mọi ma trận đối xứng đều có một cơ sở trực chuẩn gồm các vector riêng đi kèm các trị riêng thực. Ta có thể áp dụng định lý đó cho *ma trận Gram* $\mathbf{A}^\top\mathbf{A}$, tức ma trận cỡ $n\times n$ chứa tích vô hướng giữa các cột của $\mathbf{A}$. Ma trận này đối xứng và bán xác định dương (:numref:`subsec_mdl-psd`) vì $\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}=\|\mathbf{A}\mathbf{x}\|^2\ge0$ với mọi vector $\mathbf{x}$.

<!--en:7a0e69fe-->
**Chứng minh :eqref:`eq_mdl-svd` (sự tồn tại).** Theo định lý phổ, $\mathbf{A}^\top\mathbf{A}$ có một cơ sở trực chuẩn gồm các vector riêng $\mathbf{v}_1,\ldots,\mathbf{v}_n$ với các trị riêng $\lambda_1\ge\cdots\ge\lambda_n$. Mọi trị riêng đều không âm vì $\lambda_i=\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}\mathbf{v}_i=\|\mathbf{A}\mathbf{v}_i\|^2$. Đặt

<!--en:41a4e115-->
Như vậy các giá trị suy biến là căn bậc hai của các trị riêng của ma trận Gram, và $r$ đếm số giá trị dương trong đó. Với mỗi $i\le r$, đặt $\mathbf{u}_i = \mathbf{A}\mathbf{v}_i/\sigma_i$. Bước kiểm tra mấu chốt là các vector được đẩy qua ánh xạ này tự động trực chuẩn với nhau, điều suy ra ngay từ việc $\mathbf{v}_j$ là vector riêng của $\mathbf{A}^\top\mathbf{A}$ và họ $\mathbf{v}_i$ trực chuẩn:

<!--en:0ec35a98-->
Do đó, tính trực chuẩn của hệ cơ sở đầu vào truyền thẳng qua $\mathbf{A}^\top\mathbf{A}$ sang hệ cơ sở đầu ra. Tiếp theo ta kiểm tra số chiều. Vì $r$ vector trực chuẩn $\mathbf{u}_1,\ldots,\mathbf{u}_r$ nằm trong $\mathbb{R}^m$ nên $r\le m$, và vì tổng cộng có $n$ trị riêng nên $r\le n$; suy ra $r\le\min(m,n)$ và $\lambda_i=0$ với mọi $i>r$. Hãy bổ sung $\mathbf{u}_1,\ldots,\mathbf{u}_r$ thành một cơ sở trực chuẩn $\mathbf{u}_1,\ldots,\mathbf{u}_m$ của $\mathbb{R}^m$ (chẳng hạn bằng cách áp dụng quá trình Gram–Schmidt cho một hệ bổ sung bất kỳ). Với $r<i\le n$, ta có $\|\mathbf{A}\mathbf{v}_i\|^2=\lambda_i=0$, nên $\mathbf{A}\mathbf{v}_i=\mathbf{0}$. So sánh $\mathbf{A}\mathbf{V}$ với $\mathbf{U}\boldsymbol{\Sigma}$ theo từng cột, cột thứ $i$ của $\mathbf{U}\boldsymbol{\Sigma}$ là $\sigma_i\mathbf{u}_i$ khi $i\le\min(m,n)$ (triệt tiêu khi $i>r$) và bằng $\mathbf{0}$ khi $i>m$ (nơi $\boldsymbol{\Sigma}$ không còn phần tử đường chéo). Trong mọi trường hợp, cột thứ $i$ của $\mathbf{A}\mathbf{V}$ trùng khớp với cột thứ $i$ của $\mathbf{U}\boldsymbol{\Sigma}$. Vậy $\mathbf{A}\mathbf{V}=\mathbf{U}\boldsymbol{\Sigma}$, và nhân bên phải với $\mathbf{V}^\top=\mathbf{V}^{-1}$ cho ta $\mathbf{A}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$. $\blacksquare$

<!--en:9d92fdeb-->
Phép chứng minh này đồng thời là một quy trình tính toán: chéo hóa ma trận đối xứng $\mathbf{A}^\top\mathbf{A}$, lấy căn bậc hai để thu được các giá trị suy biến, rồi ánh xạ các vector riêng qua $\mathbf{A}$ để nhận được các vector suy biến trái.

<!--en:44f04639-->
Hãy giải tay cho phép trượt để thấy rõ từng bước vận hành. Với $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$, ma trận Gram là $\mathbf{T}^\top\mathbf{T}=\left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)$. Nó có vết bằng 3 và định thức bằng 1, nên đa thức đặc trưng là $\lambda^2-3\lambda+1$, cho các trị riêng $(3\pm\sqrt5)/2$. Đưa vào tỷ lệ vàng $\varphi=(1+\sqrt5)/2$ thỏa mãn $\varphi^2=\varphi+1$, hai trị riêng này rút gọn đẹp mắt thành $\varphi^2$ và $\varphi^{-2}$. Do đó các giá trị suy biến là $\sigma_1=\varphi\approx1.618$ và $\sigma_2=1/\varphi\approx0.618$, có tích bằng $1=|\det\mathbf{T}|$.

<!--en:d8f7618b-->
Bây giờ ta tìm các vector suy biến. Với vector suy biến phải thứ nhất $(x,y)$, hàng đầu của $(\mathbf{T}^\top\mathbf{T}-\varphi^2\mathbf{I})(x,y)=\mathbf{0}$ có dạng $(1-\varphi^2)x+y=0$; dùng $\varphi^2-1=\varphi$ cho $y=\varphi x$, nên $\mathbf{v}_1\propto(1,\varphi)$. Áp dụng $\mathbf{T}$ ta được $\mathbf{T}(1,\varphi)=(1+\varphi,\varphi)=\varphi\,(\varphi,1)$, suy ra $\mathbf{u}_1\propto(\varphi,1)$. Cả hai vector đều có độ dài $\sqrt{1+\varphi^2}=\sqrt{\varphi+2}$, cho $\mathbf{v}_1\approx(0.526,0.851)$ ở góc $\arctan\varphi=58.3^\circ$ và $\mathbf{u}_1\approx(0.851,0.526)$ ở góc $31.7^\circ$. Cặp thứ hai suy ra từ tính trực giao: $\mathbf{v}_2=(-\varphi,1)/\sqrt{\varphi+2}$ và $\mathbf{u}_2=(-1,\varphi)/\sqrt{\varphi+2}$, và quả thực $\mathbf{T}\mathbf{v}_2=(1-\varphi,1)/\sqrt{\varphi+2}=\varphi^{-1}\mathbf{u}_2$ vì $(1-\varphi)\varphi=-1$. Cả $\mathbf{V}$ lẫn $\mathbf{U}$ đều là các phép quay $\mathbf{R}_\theta=\left(\begin{smallmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{smallmatrix}\right)$, nên phép trượt phân tích thành

<!--en:47393a35-->
Về mặt hình học, phép trượt quay mặt phẳng một góc $-58.3^\circ$, kéo giãn theo hệ số $1.618$ dọc trục $x$ và $0.618$ dọc trục $y$, rồi chỉ quay ngược lại một góc $31.7^\circ$. Hai góc này có tổng bằng $90^\circ$ vì $\mathbf{u}_1$ đơn giản là $\mathbf{v}_1$ sau khi hoán đổi hai tọa độ, phản ánh tính đối xứng $\mathbf{T}^\top=\mathbf{J}\mathbf{T}\mathbf{J}$ ứng với ma trận hoán vị $\mathbf{J}=\left(\begin{smallmatrix}0&1\\1&0\end{smallmatrix}\right)$.

<!--en:36678fdf-->
Hàm `np.linalg.svd` của NumPy có khớp với phép tính tay của chúng ta không? Vì các vector suy biến chỉ được xác định sai khác một dấu (:numref:`subsec_mdl-svd-uniqueness`), ô mã dưới đây lưu phép trượt vào biến `A` và trước tiên cố định dấu sao cho $\mathbf{u}_1$ nằm trong góc phần tư thứ nhất còn $\mathbf{U}$ là một phép quay thuận.

<!--en:1e2c6b65-->
Kết quả hoàn toàn trùng khớp: thư viện trả về $\varphi$ và $1/\varphi$ cùng với hai phép quay trong :eqref:`eq_mdl-shear-svd`.

<!--en:88c7593a-->
Cùng cách dựng đó áp dụng nguyên vẹn cho ma trận chữ nhật. Xét ma trận cỡ $3\times2$ có các hàng $(3,1)$, $(1,3)$ và $(0,2)$. Ma trận Gram của nó là $\left(\begin{smallmatrix}10&6\\6&14\end{smallmatrix}\right)$, với các trị riêng $12\pm\sqrt{40}$. Ô mã tiếp theo thực hiện trực tiếp ba bước của phép chứng minh (tìm vector riêng của $\mathbf{A}^\top\mathbf{A}$, lấy căn bậc hai và tính $\mathbf{u}_i=\mathbf{A}\mathbf{v}_i/\sigma_i$) rồi đối chiếu kết quả với `np.linalg.svd`.

<!--en:7c62d6a9-->
Cả hai con đường đều cho $\sigma_1=\sqrt{12+\sqrt{40}}\approx4.281$ và $\sigma_2=\sqrt{12-\sqrt{40}}\approx2.382$. Đúng như phép chứng minh cam kết, các vector đẩy qua ánh xạ là $\mathbf{u}_i$ tự động trực chuẩn, và cả $\mathbf{U}$ lẫn $\mathbf{V}$ đều khớp với kết quả của thư viện sai khác dấu.

<!--en:a244dc02-->
### Tính duy nhất và độ kéo giãn lớn nhất

<!--en:a52a07e5-->
Phân rã SVD của một ma trận có duy nhất không? Các *giá trị* suy biến luôn là duy nhất, bởi chúng là căn bậc hai của các trị riêng của $\mathbf{A}^\top\mathbf{A}$, vốn được $\mathbf{A}$ xác định hoàn toàn. Ngược lại, các *vector* suy biến có ba bậc tự do:

<!--en:ceb306e0-->
* Với một giá trị suy biến đơn (không lặp) $\sigma_i>0$, lựa chọn duy nhất là đổi dấu đồng thời $(\mathbf{u}_i,\mathbf{v}_i)\to(-\mathbf{u}_i,-\mathbf{v}_i)$. Cả hai vector phải cùng đổi dấu, bởi chỉ đổi dấu một phía sẽ vi phạm đẳng thức $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$.

<!--en:9390dce3-->
* Với một giá trị suy biến bội $\sigma>0$ ứng với tập chỉ số $\mathcal{I}$, các cột $\mathbf{V}_{\mathcal I}$ có thể được quay bởi bất kỳ ma trận trực giao $\mathbf{Q}$ nào có kích thước tương ứng để trở thành $\mathbf{V}_{\mathcal I}\mathbf{Q}$, miễn là $\mathbf{U}_{\mathcal I}$ cũng được quay bởi *cùng* ma trận $\mathbf{Q}$ đó nhằm bảo toàn $\mathbf{U}_{\mathcal I}=\mathbf{A}\mathbf{V}_{\mathcal I}/\sigma$.

<!--en:e4ef4b12-->
* Với $\sigma=0$, các vector thuộc không gian hạt nhân $\mathbf{v}_{r+1},\ldots,\mathbf{v}_n$ và các vector thuộc không gian hạt nhân trái $\mathbf{u}_{r+1},\ldots,\mathbf{u}_m$ có thể được quay hoàn toàn độc lập với nhau, vì chúng không xuất hiện trong tổng nhị nguyên :eqref:`eq_mdl-svd-dyadic`.

<!--en:c52651fe-->
Sự tự do này giải thích vì sao hai thư viện tính toán số, hoặc thậm chí cùng một thư viện chạy trên hai máy khác nhau, có thể trả về dấu ngược nhau cho các vector suy biến, và vì sao các ô mã của chúng ta cố định quy ước dấu trước khi in vector.

<!--en:96cb4a17-->
Ngoài việc phân tích nhân tử $\mathbf{A}$, giá trị suy biến lớn nhất còn mang một ý nghĩa hình học trực tiếp: đó là hệ số lớn nhất mà $\mathbf{A}$ có thể kéo giãn một vector đơn vị bất kỳ,

<!--en:544416cb-->
Điều này suy ra ngay từ mệnh đề Rayleigh trong :numref:`subsec_mdl-rayleigh`, phát biểu rằng trên tập các vector đơn vị $\mathbf{x}$, dạng toàn phương $\mathbf{x}^\top\mathbf{S}\mathbf{x}$ của ma trận đối xứng $\mathbf{S}$ đạt cực đại tại vector riêng lớn nhất với giá trị bằng đúng trị riêng lớn nhất của nó. Chọn $\mathbf{S}=\mathbf{A}^\top\mathbf{A}$, ta thấy $\|\mathbf{A}\mathbf{x}\|^2=\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}$ đạt cực đại tại $\mathbf{x}=\mathbf{v}_1$ với giá trị $\lambda_1=\sigma_1^2$. Do đó $\sigma_1$ chính là chuẩn phổ $\|\mathbf{A}\|_2$ từ :numref:`sec_linear-algebra`: đối với phép trượt, không có vector đơn vị nào bị kéo giãn quá $\varphi=1.618$, và $\mathbf{v}_1$ đạt tới mức kéo giãn đó. Các giá trị suy biến còn lại giải cùng bài toán cực đại hóa một khi các vector suy biến phải đứng trước đã bị loại ra, thủ tục này được gọi là *khử bậc*: $\sigma_k=\max\{\|\mathbf{A}\mathbf{x}\| : \|\mathbf{x}\|=1,\ \mathbf{x}\perp\mathbf{v}_1,\ldots,\mathbf{v}_{k-1}\}$. Thậm chí, Bài tập :exref:`ex_mdl-svd-low-rank-norms-singular-values`a đảo ngược mạch suy luận này và dựng toàn bộ SVD chỉ từ độ kéo giãn cực đại mà không cần viện đến định lý phổ.

<!--en:f6f86406-->
### Giá trị suy biến và trị riêng

<!--en:4d90fcfb-->
Các giá trị suy biến liên hệ với các trị riêng như thế nào? Thay :eqref:`eq_mdl-svd` vào hai ma trận Gram và sử dụng $\mathbf{U}^\top\mathbf{U}=\mathbf{I}$ cùng $\mathbf{V}^\top\mathbf{V}=\mathbf{I}$ cho ta

<!--en:d41030c0-->
Cả hai biểu thức đều là các phân rã trị riêng đối xứng: các vector suy biến phải là các vector riêng của $\mathbf{A}^\top\mathbf{A}$, các vector suy biến trái là các vector riêng của $\mathbf{A}\mathbf{A}^\top$, còn các bình phương $\sigma_i^2$ là những trị riêng khác không mà hai ma trận Gram dùng chung. Khi $\mathbf{A}$ đối xứng bán xác định dương, SVD và phân rã trị riêng của nó trùng nhau với $\mathbf{U}=\mathbf{V}$.

<!--en:e2f37a27-->
Tuy nhiên, với mọi ma trận khác, hai phân rã này khác nhau, và một sai lầm phổ biến là ngỡ rằng các giá trị suy biến bằng mô-đun của các trị riêng. Hãy xét ma trận xuyên suốt chương $\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$, có các trị riêng $2\pm i$ cùng có mô-đun $\sqrt5\approx2.236$ (:numref:`sec_mdl-eigendecompositions`). Ma trận Gram của nó là $\mathbf{A}^\top\mathbf{A}=\left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$ có vết bằng 15 và định thức bằng 25, cho $\sigma_{1,2}^2=(15\pm5\sqrt5)/2$ và do đó $\sigma_{1,2}=(5\pm\sqrt5)/2\approx3.618,\,1.382$, cách rất xa $2.236$. Dù vậy, vẫn có một đồng nhất thức gọn gàng gắn kết hai danh sách này cho mọi ma trận vuông:

<!--en:ed9397d1-->
Đẳng thức thứ nhất đúng vì các ma trận trực giao có định thức $\pm1$, còn đẳng thức thứ hai đúng vì định thức bằng tích của tất cả các trị riêng. Với ma trận cỡ $2\times2$ có một cặp trị riêng phức liên hợp cùng mô-đun $|\lambda|$, hệ thức này buộc $|\lambda|=\sqrt{\sigma_1\sigma_2}$; ở đây quả thực $\sqrt{3.618\cdot1.382}=\sqrt5$. Đồng nhất thức này cũng khôi phục lại cách diễn giải thể tích của định thức trong :numref:`sec_mdl-linear-maps`: các phép quay bảo toàn diện tích, nên phép kéo giãn đường chéo $\boldsymbol{\Sigma}$ chịu trách nhiệm cho toàn bộ phần thay đổi diện tích, và ma trận xuyên suốt của chúng ta ánh xạ hình vuông đơn vị thành một hình bình hành có diện tích $3.618\cdot1.382=5$.

<!--en:94ab5a4e-->
**Tính SVD trong thực tế.** Mặc dù phép chứng minh sự tồn tại của chúng ta dựng SVD từ $\mathbf{A}^\top\mathbf{A}$, các thư viện tính toán số không bao giờ nhân tạo ra tích đó. Lập tích $\mathbf{A}^\top\mathbf{A}$ sẽ làm bình phương số điều kiện (:numref:`subsec_mdl-condition-number`), có thể xóa sổ các giá trị suy biến nhỏ trong số học dấu phẩy động. Thay vào đó, các thư viện áp dụng trực tiếp các phép biến đổi trực giao lên $\mathbf{A}$ để đưa nó về dạng song đường chéo (phép song đường chéo hóa Golub–Kahan), sau đó mới chéo hóa ma trận song đường chéo ấy :cite:`Golub.Van-Loan.1996`.

<!--en:a148c0ea-->
### Bốn không gian con cơ bản

<!--en:739aeb42-->
Những đầu vào nào bị $\mathbf{A}$ ép về không, và những đầu ra nào nó có thể vươn tới? Trong :numref:`sec_mdl-linear-maps`, ta đã gọi tên hai tập hợp này là không gian hạt nhân và không gian cột, đồng thời định nghĩa hạng là số cột độc lập tuyến tính. Vì $\mathbf{U}$ và $\mathbf{V}$ khả nghịch nên việc nhân với chúng giữ nguyên mọi số chiều, do đó $\operatorname{rank}\mathbf{A}=\operatorname{rank}\boldsymbol{\Sigma}$, đơn giản là số lượng phần tử khác không trên đường chéo:

<!--en:37dfcf75-->
Nói cách khác, hạng đếm số hướng sống sót mà không bị ép bẹt. Khi kết hợp với một ngưỡng dung sai làm tròn (ở dưới), đếm các giá trị suy biến là cách đáng tin cậy nhất về mặt tính toán số để xác định hạng. Cách này tốn chi phí hơn khử Gauss nhưng ổn định hơn hẳn: một nhiễu $\mathbf{E}$, chẳng hạn sai số làm tròn dấu phẩy động, không làm dịch chuyển bất kỳ giá trị suy biến nào quá $\|\mathbf{E}\|_2$ (bất đẳng thức Weyl trong :numref:`subsec_mdl-eckart-young`). Do đó, một khoảng cách rõ rệt giữa các giá trị suy biến lớn và các giá trị suy biến rất nhỏ hoàn toàn có thể tin cậy được.

<!--en:8c328207-->
Tuyệt vời hơn nữa, việc tách các vector suy biến tại chỉ số $r$ cung cấp ngay các cơ sở trực chuẩn tường minh cho cả bốn không gian con cơ bản của $\mathbf{A}$ trực tiếp từ tổng nhị nguyên :eqref:`eq_mdl-svd-dyadic`:

<!--en:b076611e-->
* **Không gian cột** (miền giá trị) của $\mathbf{A}$ là $\operatorname{span}\{\mathbf{u}_1,\ldots,\mathbf{u}_r\}$, bởi mọi đầu ra $\mathbf{A}\mathbf{x}=\sum_{i\le r}\sigma_i(\mathbf{v}_i^\top\mathbf{x})\mathbf{u}_i$ đều là tổ hợp tuyến tính của các vector này, và từng vector đều đạt được qua $\mathbf{u}_i=\mathbf{A}(\mathbf{v}_i/\sigma_i)$.

<!--en:0e5550ad-->
* **Không gian hạt nhân** của $\mathbf{A}$ là $\operatorname{span}\{\mathbf{v}_{r+1},\ldots,\mathbf{v}_n\}$, bởi theo cùng công thức đó, $\mathbf{A}\mathbf{x}=\mathbf{0}$ xảy ra khi và chỉ khi $\mathbf{v}_i^\top\mathbf{x}=0$ với mọi $i\le r$ (các $\mathbf{u}_i$ độc lập tuyến tính và các $\sigma_i$ dương), nghĩa là $\mathbf{x}$ trực giao với $\mathbf{v}_1,\ldots,\mathbf{v}_r$.

<!--en:fa36ab35-->
* **Không gian hàng** (không gian cột của $\mathbf{A}^\top$) là $\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_r\}$ còn **không gian hạt nhân trái** (không gian hạt nhân của $\mathbf{A}^\top$) là $\operatorname{span}\{\mathbf{u}_{r+1},\ldots,\mathbf{u}_m\}$, bằng cách áp dụng cùng hai lập luận trên cho $\mathbf{A}^\top=\mathbf{V}\boldsymbol{\Sigma}^\top\mathbf{U}^\top$, phép toán chỉ đơn thuần hoán đổi vai trò của $\mathbf{u}_i$ và $\mathbf{v}_i$.

<!--en:d299833e-->
Kết quả này mang lại một bức tranh vô cùng sáng rõ về mọi ánh xạ tuyến tính. Không gian đầu vào tách thành hai phần trực giao: không gian hàng $r$ chiều và không gian hạt nhân $(n-r)$ chiều. Tương tự, không gian đầu ra tách thành không gian cột $r$ chiều và không gian hạt nhân trái $(m-r)$ chiều. Trên không gian hàng, $\mathbf{A}$ ánh xạ mỗi $\mathbf{v}_i$ thành $\sigma_i\mathbf{u}_i$, tạo nên một song ánh một–một lên không gian cột; mọi phần tử trong không gian hạt nhân đều bị đưa về không.

<!--en:cfd22fc9-->
Để thấy rõ điều này trong trường hợp không tầm thường đơn giản nhất, hãy xét ma trận suy biến $\mathbf{B}=\left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$ từ :numref:`sec_mdl-linear-maps`. Ma trận Gram của nó là $\left(\begin{smallmatrix}20&10\\10&5\end{smallmatrix}\right)$ có hai trị riêng 25 và 0, nên $\sigma_1=5$, $\sigma_2=0$ và $r=1$. Bốn không gian con là các đường thẳng sinh bởi

<!--en:32931c56-->
Ở đây không gian cột là đường thẳng $y=2x$ dọc theo $\mathbf{u}_1$, còn không gian hạt nhân trái là đường thẳng vuông góc dọc theo $\mathbf{u}_2$. Trong mặt phẳng đầu vào, không gian hạt nhân là đường thẳng dọc theo $(1,-2)$, vuông góc với hàng $(2,1)$ sinh ra không gian hàng. :numref:`fig_mdl-la-svd-subspaces` minh họa hình học tổng quát; như ta sẽ thấy trong :numref:`subsec_mdl-pseudoinverse`, nghịch đảo giả chỉ đơn giản vận hành song ánh từ không gian hàng lên không gian cột theo chiều ngược lại.

<!--en:5f330662-->
![Bốn không gian con cơ bản. Ma trận $\mathbf{A}$ ánh xạ một–một không gian hàng $\operatorname{span}\{\mathbf{v}_1,\dots,\mathbf{v}_r\}$ lên không gian cột $\operatorname{span}\{\mathbf{u}_1,\dots,\mathbf{u}_r\}$ theo quy tắc $\mathbf{v}_i\mapsto\sigma_i\mathbf{u}_i$, đồng thời ánh xạ không gian hạt nhân về không. Nghịch đảo giả $\mathbf{A}^{+}$ (nét đứt) chạy ánh xạ theo chiều ngược lại, $\sigma_i\mathbf{u}_i\mapsto\mathbf{v}_i$, và đưa không gian hạt nhân trái về không.](../img/mdl-la-svd-subspaces.svg)

<!--en:4cc5fccf-->
**Hạng số.** Trong số học dấu phẩy động, một ma trận khuyết hạng về mặt toán học không thể được trông đợi sẽ có các giá trị suy biến bằng không tuyệt đối; sai số làm tròn thường để lại những giá trị rất nhỏ cỡ $\epsilon_{\text{mach}}\sigma_1$. Vì vậy trong thực tế, hạng được quyết định thông qua một ngưỡng cắt. Hàm `np.linalg.matrix_rank` của NumPy đếm các giá trị suy biến vượt quá $\sigma_1\max(m,n)\,\epsilon_{\text{mach}}$, một dung sai tự động co giãn theo cả giá trị suy biến lớn nhất lẫn kích thước ma trận. Hãy xem các giá trị suy biến "bằng không" của một ma trận cỡ $4\times4$ có hạng bằng 2 thực sự trông như thế nào.

<!--en:f4dd954c-->
Hai giá trị suy biến có bậc độ lớn bằng một, trong khi hai giá trị còn lại thuần túy là nhiễu làm tròn: từ $10^{-15}$ trở xuống, thấp hơn nhiều so với ngưỡng dung sai. Sai số làm tròn đôi khi tình cờ để lại một giá trị bằng không chính xác, nhưng hiếm khi xảy ra cho cả hai. Do đó nếu đếm các số không tuyệt đối thì sẽ báo sai hạng, còn dùng ngưỡng cắt sẽ khôi phục đúng hạng thực bằng 2.

<!--en:0074b762-->
## Xấp xỉ hạng thấp

<!--en:a314113a-->
### Xấp xỉ hạng thấp tốt nhất

<!--en:d86b51f8-->
Giờ ta có thể quay lại bức ảnh mèo ở đầu mục này: nên giữ lại hai mươi thành phần hạng một nào? Tổng nhị nguyên :eqref:`eq_mdl-svd-dyadic` đã sắp xếp sẵn các thành phần của $\mathbf{A}$ từ nặng nhất đến nhẹ nhất, nên ứng viên tự nhiên chính là giữ lại $k$ số hạng đầu tiên. Cách này cho ta *SVD cắt cụt*,

<!--en:aa89522a-->
Ma trận $\mathbf{A}_k$ có hạng tối đa bằng $k$, và để lưu trữ nó chỉ cần $k$ giá trị suy biến, $k$ cột có độ dài $m$ cùng $k$ cột có độ dài $n$, tổng cộng là $k(m+n+1)$ con số thay vì $mn$. Với bức ảnh cỡ $400\times500$ của chúng ta tại $k=20$, đó là 18 020 con số trên tổng số 200 000. Hai câu hỏi lập tức nảy sinh: sai số xấp xỉ lớn bao nhiêu, và liệu có ma trận hạng $k$ nào khéo léo hơn còn làm tốt hơn nữa không?

<!--en:93f91be8-->
**Biểu diễn chuẩn ma trận qua giá trị suy biến.** Để đo sai số xấp xỉ, ta cần một chuẩn ma trận. Chuẩn Frobenius từ :numref:`sec_linear-algebra`, $\|\mathbf{A}\|_F^2=\sum_{ij}a_{ij}^2$, lấy tổng bình phương độ dài các cột của $\mathbf{A}$, vốn chính là các phần tử trên đường chéo của $\mathbf{A}^\top\mathbf{A}$; do đó $\|\mathbf{A}\|_F^2=\operatorname{tr}(\mathbf{A}^\top\mathbf{A})$. Thay SVD vào và dùng tính chất hoán vị vòng quanh của vết (:numref:`sec_mdl-linear-maps`) để chuyển $\mathbf{V}$ sang phía bên kia, ta tìm được

<!--en:66067072-->
Như vậy chuẩn Frobenius là căn bậc hai của tổng bình phương các giá trị suy biến, điều này lập tức cho biết rằng việc nhân ở bất kỳ phía nào với một ma trận trực giao không bao giờ làm thay đổi chuẩn này. Đối với phép trượt, $1+1+0+1=3=\varphi^2+\varphi^{-2}$. Trong khi đó, chuẩn phổ đơn giản là giá trị suy biến lớn nhất, $\|\mathbf{A}\|_2=\sigma_1$, theo :eqref:`eq_mdl-sigma1-variational`.

<!--en:c18b13f4-->
Khi cả hai chuẩn đều đã được biểu diễn theo các giá trị suy biến, ta có thể phát biểu định lý xấp xỉ trung tâm của đại số tuyến tính.

<!--en:93d32511-->
**Định lý (Eckart–Young–Mirsky).** *Quy ước $\sigma_i=0$ với $i>r$. Với mọi $k\ge0$, sai số chuẩn phổ nhỏ nhất có thể đạt được bởi một ma trận có hạng không quá $k$ là*

<!--en:2208ecb1-->
*và bình phương sai số Frobenius nhỏ nhất là $\min_{\operatorname{rank}\mathbf{B}\le k}\|\mathbf{A}-\mathbf{B}\|_F^2=\sum_{i>k}\sigma_i^2$. Cả hai giá trị cực tiểu đều đạt được tại SVD cắt cụt $\mathbf{B}=\mathbf{A}_k$.*

<!--en:d4bf4831-->
Nói ngắn gọn, không có ma trận hạng $k$ nào vượt qua được SVD cắt cụt ở cả hai chuẩn: xấp xỉ hạng $k$ tốt nhất sai khác đúng bằng giá trị suy biến đầu tiên bị bỏ qua (theo chuẩn phổ), hoặc bằng tổng năng lượng của tất cả các giá trị suy biến bị bỏ qua (theo chuẩn Frobenius). Eckart và Young đã chứng minh trường hợp chuẩn Frobenius :cite:`Eckart.Young.1936`, và sau đó Mirsky mở rộng định lý cho mọi chuẩn bất biến dưới phép nhân trực giao ở cả hai phía :cite:`Mirsky.1960`. Ta chứng minh cận chuẩn phổ trước; cận chuẩn Frobenius sau đó suy ra gọn gàng chỉ từ một mảnh ghép bổ sung là bất đẳng thức Weyl, vốn bước ra ngay từ chính lập luận ấy.

<!--en:fcfbd92f-->
Trước khi viết phép chứng minh tổng quát, hãy hình dung trường hợp $n=3$ và $k=1$. Mọi ma trận $\mathbf{B}$ hạng một đều ép bẹt toàn bộ một mặt phẳng đầu vào về không, trong khi hai vector suy biến phải đứng đầu của $\mathbf{A}$ sinh ra một mặt phẳng khác. Trong $\mathbb{R}^3$, hai mặt phẳng cùng đi qua gốc tọa độ bắt buộc phải cắt nhau ít nhất theo một đường thẳng. Dọc theo đường thẳng đó, $\mathbf{B}$ cho đầu ra bằng không trong khi $\mathbf{A}$ kéo giãn mọi vector ít nhất theo hệ số $\sigma_2$, nên $\mathbf{A}-\mathbf{B}$ buộc phải kéo giãn một vector đơn vị nào đó ít nhất $\sigma_2$ lần (:numref:`fig_mdl-la-svd-dimension-count`). Phép chứng minh dưới đây chỉ đơn thuần đưa phép đếm số chiều này lên không gian $n$ chiều.

<!--en:c04b9e2f-->
![Phép đếm số chiều đứng sau định lý Eckart–Young với $n=3$, $k=1$: mặt phẳng $\ker\mathbf{B}$ và mặt phẳng sinh bởi hai vector suy biến phải đầu tiên bắt buộc phải cắt nhau theo một đường thẳng. Trên đường thẳng đó $\mathbf{B}$ triệt tiêu trong khi $\mathbf{A}$ vẫn kéo giãn ít nhất theo hệ số $\sigma_2$.](../img/mdl-la-svd-dimension-count.svg)

<!--en:900e34e7-->
**Chứng minh (chuẩn phổ).** *Thứ nhất, phép cắt cụt đạt đúng mức sai số $\sigma_{k+1}$.* Phần dư $\mathbf{A}-\mathbf{A}_k=\sum_{i>k}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ đã ở sẵn dạng SVD gọn với giá trị suy biến lớn nhất là $\sigma_{k+1}$, nên $\|\mathbf{A}-\mathbf{A}_k\|_2=\sigma_{k+1}$ theo :eqref:`eq_mdl-sigma1-variational`. Tương tự, :eqref:`eq_mdl-frobenius-singular` cho $\|\mathbf{A}-\mathbf{A}_k\|_F^2=\sum_{i>k}\sigma_i^2$.

<!--en:7357527d-->
*Thứ hai, không có ma trận nào có hạng tối đa $k$ làm tốt hơn được.* Nếu $k\ge r$ thì sai số bằng không và không còn gì phải chứng minh, nên giả sử $k<r$ và xét $\operatorname{rank}\mathbf{B}\le k$. Theo định lý hạng–độ hụt (:numref:`sec_mdl-linear-maps`), không gian hạt nhân $\mathcal{K}=\ker\mathbf{B}$ có số chiều ít nhất bằng $n-k$. Trong khi đó, bao tuyến tính $\mathcal{V}=\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_{k+1}\}$ của $k+1$ vector suy biến phải đứng đầu có số chiều $k+1$. Vì tổng hai số chiều này lớn hơn $n$, hai không gian con buộc phải có chung một vector khác không:

<!--en:adafd794-->
trong đó dấu bằng là công thức số chiều cho hai không gian con và bất đẳng thức sử dụng $\dim(\mathcal{K}+\mathcal{V})\le n$. (Để kiểm chứng công thức số chiều, hãy mở rộng một cơ sở của $\mathcal{K}\cap\mathcal{V}$ riêng rẽ thành cơ sở của $\mathcal{K}$ và cơ sở của $\mathcal{V}$; hệ vector gộp lại độc lập tuyến tính, sinh ra $\mathcal{K}+\mathcal{V}$ và có số lượng phần tử bằng $\dim\mathcal{K}+\dim\mathcal{V}-\dim(\mathcal{K}\cap\mathcal{V})$.) Chọn một vector đơn vị $\mathbf{x}\in\mathcal{K}\cap\mathcal{V}$ và khai triển nó thành $\mathbf{x}=\sum_{i\le k+1}c_i\mathbf{v}_i$ với $\sum_i c_i^2=1$. Khi đó $\mathbf{B}\mathbf{x}=\mathbf{0}$, và dùng $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$ cùng tính trực chuẩn của các $\mathbf{u}_i$,

<!--en:45c3494d-->
Suy ra $\|\mathbf{A}-\mathbf{B}\|_2\ge\|(\mathbf{A}-\mathbf{B})\mathbf{x}\|=\|\mathbf{A}\mathbf{x}\|\ge\sigma_{k+1}$. $\blacksquare$

<!--en:f49f1112-->
Ý nghĩa hình học đáng được nhắc lại trong một câu: bất kỳ đối thủ hạng $k$ nào là $\mathbf{B}$ cũng phải triệt tiêu ít nhất một hướng nằm trong bao tuyến tính của $k+1$ vector suy biến phải đầu tiên, mà $\mathbf{A}$ lại kéo giãn mọi hướng trong bao tuyến tính đó ít nhất theo hệ số $\sigma_{k+1}$. Đối với phép trượt $\mathbf{T}$ khi $k=1$, xấp xỉ cắt cụt $\mathbf{T}_1=\varphi\,\mathbf{u}_1\mathbf{v}_1^\top=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}\varphi&\varphi^2\\1&\varphi\end{smallmatrix}\right)\approx\left(\begin{smallmatrix}0.724&1.171\\0.447&0.724\end{smallmatrix}\right)$ có sai số $1/\varphi=0.618$ ở cả hai chuẩn (phần dư có hạng bằng một nên chuẩn phổ và chuẩn Frobenius của nó trùng nhau), và không có ma trận hạng một nào tiến gần hơn được.

<!--en:6c64e862-->
Để hoàn tất định lý cho chuẩn Frobenius, trước hết ta thu hoạch một bất đẳng thức nhiễu tổng quát từ cận chuẩn phổ vừa chứng minh.

<!--en:0f64085d-->
**Bổ đề (bất đẳng thức Weyl cho giá trị suy biến).** *Với hai ma trận bất kỳ $\mathbf{X},\mathbf{Y}$ có cùng kích thước và các chỉ số $i,j\ge1$ thỏa mãn $i+j-1\le\min(m,n)$,*

<!--en:f2c571f5-->
**Chứng minh.** Gọi $\mathbf{X}_{i-1}$ và $\mathbf{Y}_{j-1}$ là các SVD cắt cụt :eqref:`eq_mdl-truncated-svd` (quy ước $\mathbf{X}_0=\mathbf{0}$). Tổng của chúng là $\mathbf{X}_{i-1}+\mathbf{Y}_{j-1}$ có hạng không quá $i+j-2$, nên áp dụng cận dưới chuẩn phổ cho $\mathbf{X}+\mathbf{Y}$ với $k=i+j-2$ cho ta $\sigma_{i+j-1}(\mathbf{X}+\mathbf{Y})\le\|\mathbf{X}+\mathbf{Y}-\mathbf{X}_{i-1}-\mathbf{Y}_{j-1}\|_2$. Theo bất đẳng thức tam giác và nửa đạt được của định lý Eckart–Young, vế phải không vượt quá $\|\mathbf{X}-\mathbf{X}_{i-1}\|_2+\|\mathbf{Y}-\mathbf{Y}_{j-1}\|_2=\sigma_i(\mathbf{X})+\sigma_j(\mathbf{Y})$. $\blacksquare$

<!--en:b4337401-->
Diễn đạt bằng lời, việc cộng $\mathbf{Y}$ vào $\mathbf{X}$ chỉ có thể nâng giá trị suy biến thứ $(i+j-1)$ vượt lên trên giá trị suy biến thứ $i$ của $\mathbf{X}$ tối đa một lượng $\sigma_j(\mathbf{Y})$. Đặt $j=1$ và áp dụng bất đẳng thức theo cả hai chiều cho thấy việc làm nhiễu một ma trận bởi $\mathbf{Y}$ không làm dịch chuyển bất kỳ giá trị suy biến nào quá $\|\mathbf{Y}\|_2$ :cite:`Horn.Johnson.2012`; Bài tập :exref:`ex_mdl-svd-low-rank-weyl-perturbation` trình bày chi tiết kết quả này.

<!--en:d75344c7-->
**Chứng minh (chuẩn Frobenius).** Áp dụng bổ đề Weyl với $\mathbf{X}=\mathbf{A}-\mathbf{B}$, $\mathbf{Y}=\mathbf{B}$ và $j=k+1$. Vì $\operatorname{rank}\mathbf{B}\le k$ nên $\sigma_{k+1}(\mathbf{B})=0$, từ đó thu được $\sigma_{k+i}(\mathbf{A})\le\sigma_i(\mathbf{A}-\mathbf{B})$ với mọi $i\ge1$. Bình phương và lấy tổng theo $i$, sau đó áp dụng :eqref:`eq_mdl-frobenius-singular`,

<!--en:5abcff95-->
cận dưới này đạt được tại phép cắt cụt $\mathbf{A}_k$. $\blacksquare$

<!--en:1cadbd57-->
**Tính duy nhất của nghiệm cực tiểu.** Có một điểm khác biệt tinh tế tách biệt hai chuẩn. Theo chuẩn phổ, xấp xỉ hạng $k$ tốt nhất không bao giờ là duy nhất khi $k\ge1$ và $\sigma_{k+1}>0$: với $\mathbf{A}=\operatorname{diag}(3,2,1)$ và $k=1$, mọi ma trận $\mathbf{B}=\operatorname{diag}(3+t,0,0)$ thỏa mãn $|t|\le1$ đều cho $\|\mathbf{A}-\mathbf{B}\|_2=\max(|t|,2,1)=2=\sigma_2$. Ngược lại, theo chuẩn Frobenius, $\mathbf{A}_k$ là nghiệm cực tiểu *duy nhất* bất cứ khi nào $\sigma_k>\sigma_{k+1}$ hoặc $\sigma_{k+1}=0$ (khi đó $\mathbf{A}_k=\mathbf{A}$) :cite:`Golub.Van-Loan.1996`. Tính duy nhất này là một lý do khiến phép phân tích thành phần chính mà ta sắp gặp ngay sau đây được phát biểu trong chuẩn Frobenius.

<!--en:c4480424-->
Giờ hãy kiểm nghiệm định lý trên bức ảnh mèo kích thước $400\times500$. Định lý Eckart–Young ấn định sai số phổ của mọi phép cắt cụt bằng $\sigma_{k+1}$, nhưng không cho biết các giá trị suy biến của một bức ảnh thực suy giảm nhanh đến đâu, cũng như một đối thủ hạng $k$ tự nhiên sẽ kém hơn bao nhiêu. Ô mã dưới đây tải `img/cat1.jpg`, chuyển sang ảnh đa cấp xám bằng các trọng số độ chói tiêu chuẩn cho ba kênh đỏ, lục và lam, rồi dựng các xấp xỉ cắt cụt bằng `np.einsum` (hàm nhân các đầu vào và lấy tổng theo mọi chỉ số bị lược bỏ sau dấu mũi tên; vì hàng thứ $i$ của `Vt` là $\mathbf{v}_i^\top$, chuỗi `'i,mi,in->mn'` tính đúng tổng nhị nguyên).

<!--en:ae5b5bb0-->
Sai số phổ khớp với $\sigma_{k+1}$ ở mọi hạng đúng như đảm bảo, và hạng 20 chỉ lưu 9% số phần tử với sai số tương đối 8%. Trong :numref:`fig_mdl-la-eckart-young`, chú mèo hiện ra như một vệt sáng mờ ở hạng 1, một bóng dáng nhận diện được với bốn bàn chân ở hạng 5, và rõ ràng không lẫn vào đâu được là một chú mèo nằm ngửa khi đến hạng 20. Phần bên trái lý giải vì sao chỉ cần ít thành phần đến vậy: trên một trăm chỉ số đầu tiên, các giá trị suy biến suy giảm xấp xỉ theo luật lũy thừa $\sigma_i\propto i^{-1.1}$.

<!--en:af0703e5-->
![Định lý Eckart–Young trên bức ảnh cỡ $400\times500$. Bên trái: các giá trị suy biến giảm xấp xỉ theo luật lũy thừa (trục log–log; dải tô bóng đánh dấu hai mươi giá trị được giữ lại ở ô hạng 20). Bên phải: các xấp xỉ cắt cụt $\mathbf{A}_k$ cùng sai số Frobenius tương đối và tỷ lệ $k(m+n+1)/mn$ số phần tử gốc mà chúng lưu trữ.](../img/mdl-la-eckart-young.svg)

<!--en:b59687a6-->
**Tỷ số năng lượng.** Công thức sai số Frobenius cung cấp một quy tắc thực tế để chọn $k$. Tỷ lệ trên tổng "năng lượng" bình phương $\sum_i\sigma_i^2$ được giữ lại bởi phép cắt cụt hạng $k$ là

<!--en:89a75956-->
nghĩa là sai số Frobenius tương đối bằng căn bậc hai của một trừ đi tỷ số năng lượng. Do đó giữ lại 95% năng lượng tương ứng với sai số tương đối $\sqrt{0.05}\approx22\%$, trong khi giữ lại 99% đưa sai số xuống còn 10%. Tuy nhiên cần đọc tỷ số này một cách cẩn trọng. Trên bức ảnh, chỉ riêng $\sigma_1^2$ đã chiếm tới 89% năng lượng bởi một bức ảnh hằng có hạng bằng một (tất cả các hàng giống hệt nhau) và độ sáng trung bình của ảnh khá lớn, nên dyad đầu tiên chủ yếu nắm giữ giá trị trung bình đó. Hạng 4 đã giữ lại 95% năng lượng (với sai số tương đối 21%), trong khi một khi trừ đi giá trị điểm ảnh trung bình, để đạt ngưỡng 95% cần tới hạng 8 thay vì 4 (như ta kiểm chứng trong :numref:`subsec_mdl-spectrum-control`). Hãy luôn kiểm tra xem $\sigma_1$ có bị chi phối bởi giá trị trung bình khác không hay không, hoặc trừ bỏ trung bình trước tiên, giống hệt cách phân tích thành phần chính thực hiện.

<!--en:36b18338-->
Để thấy định lý Eckart–Young tiết kiệm được bao nhiêu so với một lược đồ hạng 20 ngây thơ, những dòng cuối của ô mã chọn ra 20 cột thực sự của bức ảnh có chuẩn lớn nhất rồi chiếu mọi cột lên bao tuyến tính của chúng (ý tưởng đứng sau phân rã CUR, xấp xỉ một ma trận bằng tập con các hàng và cột của chính nó). Sai số tương đối của cách này là 0.31, tệ hơn gần gấp bốn lần so với mức 0.08 của SVD cắt cụt.

<!--en:d2716bb4-->
**Cắt cụt như một phép khử nhiễu.** Nén dữ liệu không phải là lý do duy nhất để cắt cụt SVD; khử nhiễu là một lý do khác. Giả sử một ma trận quan sát được cỡ $m\times n$ (với $m\le n$) bao gồm tín hiệu hạng thấp cộng với nhiễu ngẫu nhiên, $\mathbf{A}=\mathbf{B}+\mathbf{N}$, trong đó các phần tử của $\mathbf{N}$ độc lập, có kỳ vọng bằng không và độ lệch chuẩn $\sigma_{\text{noise}}$. Theo luật Marchenko–Pastur trong :numref:`subsec_mdl-sample-covariance-mp` áp dụng cho $\mathbf{N}\mathbf{N}^\top/n$, các giá trị suy biến của một ma trận nhiễu kích thước lớn tập trung trong đoạn $[(\sqrt n-\sqrt m)\sigma_{\text{noise}},(\sqrt n+\sqrt m)\sigma_{\text{noise}}]$. Các thành phần tín hiệu có giá trị suy biến vượt cao hẳn lên trên biên trên sẽ tách biệt rõ rệt khỏi khối nhiễu, trong khi những thành phần yếu hơn bị chìm khuất vào trong đó. Đối với các ma trận vuông có mức nhiễu đã biết, Gavish và Donoho đã chứng minh rằng ngưỡng cắt cứng tối ưu tiệm cận là $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}\approx2.309\sqrt n\,\sigma_{\text{noise}}$, nằm nhỉnh hơn một chút so với biên nhiễu $2\sqrt n\,\sigma_{\text{noise}}$ :cite:`Gavish.Donoho.2014`. Bài tập :exref:`ex_mdl-svd-low-rank-optimal-hard-threshold` suy ra hằng số $4/\sqrt3$ này.

<!--en:d5af3c15-->
### Phân tích thành phần chính

<!--en:713127de-->
Giả sử ta được cho một tập dữ liệu mà các mẫu là các hàng của ma trận $\mathbf{X}\in\mathbb{R}^{n\times d}$, gồm $n$ điểm dữ liệu và $d$ đặc trưng. Thông thường phần lớn biến thiên của dữ liệu chỉ nằm dọc theo một vài hướng. Hai câu hỏi tự nhiên đặt ra: hướng đơn vị nào thu giữ phương sai lớn nhất của dữ liệu, và không gian con affine $k$ chiều nào xấp xỉ các điểm dữ liệu với tổng bình phương sai số nhỏ nhất? Đáng ngạc nhiên là cả hai câu hỏi có chung một đáp án duy nhất, và đó đơn giản là SVD cắt cụt của dữ liệu đã quy tâm.

<!--en:b9629589-->
**Quy tâm dữ liệu.** Trước hết hãy cố định một không gian con $k$ chiều bất kỳ có phép chiếu trực giao $\mathbf{P}$, và hỏi xem vector tịnh tiến $\mathbf{c}$ nào cực tiểu hóa tổng bình phương sai số tái tạo $\sum_i\|(\mathbf{I}-\mathbf{P})(\mathbf{x}_i-\mathbf{c})\|^2$. Hàm mục tiêu này là một hàm bậc hai lồi theo $\mathbf{c}$, và gradient của nó là $-2(\mathbf{I}-\mathbf{P})\sum_i(\mathbf{x}_i-\mathbf{c})$ triệt tiêu tại trung bình mẫu $\mathbf{c}=\bar{\mathbf{x}}$, bất kể $\mathbf{P}$ là gì. Do đó không gian con affine tốt nhất luôn đi qua điểm trung bình, nên ta bắt đầu bằng bước *quy tâm* dữ liệu: $\tilde{\mathbf{X}}=\mathbf{X}-\mathbf{1}\bar{\mathbf{x}}^\top$. Hiệp phương sai thực nghiệm của nó là ma trận đối xứng bán xác định dương $\mathbf{C}=\tfrac1n\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$. (Việc dùng hệ số không chệch $\tfrac1{n-1}$ chỉ nhân mọi trị riêng với cùng một hằng số nên không làm thay đổi các hướng chính cũng như tỷ lệ phương sai mà chúng giải thích.)

<!--en:8c725c8f-->
**Mệnh đề (PCA qua thương Rayleigh).** *Trên mọi vector đơn vị $\mathbf{w}$, phương sai sau phép chiếu $\tfrac1n\|\tilde{\mathbf{X}}\mathbf{w}\|^2=\mathbf{w}^\top\mathbf{C}\mathbf{w}$ đạt cực đại tại vector riêng lớn nhất của $\mathbf{C}$, chính là vector suy biến phải đứng đầu $\mathbf{v}_1$ của $\tilde{\mathbf{X}}$, với phương sai cực đại bằng $\sigma_1^2/n$.*

<!--en:bb618499-->
**Chứng minh.** Chiếu một điểm dữ liệu đã quy tâm lên $\mathbf{w}$ cho ta tọa độ vô hướng $\tilde{\mathbf{x}}^\top\mathbf{w}$, có phương sai thực nghiệm là $\tfrac1n\sum_i(\tilde{\mathbf{x}}_i^\top\mathbf{w})^2=\tfrac1n\|\tilde{\mathbf{X}}\mathbf{w}\|^2=\mathbf{w}^\top\mathbf{C}\mathbf{w}$. Theo mệnh đề Rayleigh trong :numref:`subsec_mdl-rayleigh`, dạng toàn phương này đạt cực đại tại vector riêng lớn nhất của $\mathbf{C}$ với giá trị $\lambda_1(\mathbf{C})$. Theo :eqref:`eq_mdl-svd-gram`, $\mathbf{C}=\tfrac1n\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top$, nên các vector riêng của $\mathbf{C}$ chính là các vector suy biến phải $\mathbf{v}_i$ của $\tilde{\mathbf{X}}$ và các trị riêng tương ứng là $\sigma_i^2/n$. $\blacksquare$

<!--en:f94c8024-->
Trong số các vector đơn vị trực giao với $\mathbf{v}_1$, phương sai đạt cực đại tại $\mathbf{v}_2$, và tiếp tục bằng quy nạp cho ta $k$ *hướng chính* đầu tiên $\mathbf{v}_1,\ldots,\mathbf{v}_k$, trong đó thành phần thứ $i$ giải thích lượng phương sai $\sigma_i^2/n$. Giờ hãy kiểm tra sai số tái tạo. Phép chiếu mọi điểm đã quy tâm lên $\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_k\}$ tương ứng với phép nhân bên phải $\tilde{\mathbf{X}}$ với $\mathbf{V}_k\mathbf{V}_k^\top$. Vì $\mathbf{V}^\top\mathbf{V}_k$ trích ra $k$ cột đầu tiên của ma trận đơn vị,

<!--en:e55917e2-->
Như vậy, phép chiếu lên $k$ hướng chính đầu tiên hoàn toàn đồng nhất với việc lấy SVD cắt cụt hạng $k$ của dữ liệu đã quy tâm. Theo định lý Eckart–Young trong chuẩn Frobenius, không một phép chiếu nào khác, và thực chất không một ma trận hạng $k$ nào khác, có thể tái tạo các điểm đã quy tâm với sai số bình phương nhỏ hơn. Phần phương sai bị lược bỏ $\sum_{i>k}\sigma_i^2/n$ bằng đúng trung bình bình phương sai số tái tạo, còn tỷ lệ phương sai giải thích được đơn giản là tỷ số năng lượng :eqref:`eq_mdl-energy-ratio` của $\tilde{\mathbf{X}}$.

<!--en:ace4706c-->
:numref:`fig_mdl-la-pca` biểu diễn một đám mây gồm 300 điểm có độ lệch chuẩn bằng 3 và 0.8 dọc theo hai trục được quay một góc $\pi/5=36^\circ$, cùng với hai trục chính của nó. Trong tổng thể, hướng thứ nhất nắm giữ $9/9.64\approx93.4\%$ phương sai và nằm dọc theo trục dài. Ô mã dưới đây kiểm tra mức độ chính xác mà một mẫu hữu hạn gồm 300 điểm khôi phục lại các giá trị này.

<!--en:45926ed7-->
![Một đám mây gồm 300 điểm có tâm tại $(1,0.6)$ với độ lệch chuẩn 3 và 0.8 dọc theo các trục quay góc $36^\circ$, cùng hai trục chính vẽ xuất phát từ điểm trung bình, mỗi trục có độ dài bằng hai lần độ lệch chuẩn $2\sigma_i/\sqrt{n}$. Trục thứ nhất hướng dọc theo chiều có phương sai lớn nhất.](../img/mdl-la-pca.svg)

<!--en:eb56a887-->
Qua các lần lấy mẫu ngẫu nhiên, hướng chính thứ nhất giải thích khoảng từ 91% đến 95% phương sai và chỉ lệch vài độ so với trục dài thực sự. Tuy nhiên, nếu ta quên quy tâm dữ liệu, vector suy biến thứ nhất sẽ xoay lệch về phía điểm trung bình của đám mây ngay khi độ lệch tâm vượt quá độ trải rộng của các điểm; lúc ấy nó mô tả đám mây *nằm ở đâu* chứ không phải đám mây *biến thiên như thế nào*. Bài tập :exref:`ex_mdl-svd-low-rank-centering-pca` định lượng hiệu ứng này.

<!--en:cb16e640-->
## Giải hệ phương trình tuyến tính bằng SVD

<!--en:a8b1ed70-->
### Nghịch đảo giả và bình phương tối thiểu

<!--en:4e9c3e4a-->
Một hệ phương trình tuyến tính $\mathbf{A}\mathbf{x}=\mathbf{b}$ có nhiều phương trình hơn ẩn số nhìn chung không có nghiệm đúng, trong khi một hệ có ít phương trình hơn ẩn số lại có vô số nghiệm. Trong cả hai tình huống, ta đều tìm nghiệm bình phương tối thiểu đã giới thiệu ở :numref:`sec_mdl-geometry-linear-algebraic-ops` (viết vector đích là $\mathbf{b}$ thay vì $\mathbf{y}$),

<!--en:95b8d1f1-->
và bất cứ khi nào có nhiều vector $\mathbf{x}$ cùng đạt mức phần dư cực tiểu như nhau, ta chọn nghiệm có chuẩn nhỏ nhất.

<!--en:5f298f1e-->
Trước tiên hãy xét ví dụ dưới xác định đơn giản nhất: một phương trình với hai ẩn số, $x_1+x_2=2$. Tập nghiệm của nó tạo thành cả một đường thẳng và phần dư bằng không tại mọi điểm trên đó. Ta nên chọn điểm nào trên đường thẳng này? Ở đây $\mathbf{A}=(1\;\;1)$ có duy nhất một giá trị suy biến khác không là $\sigma_1=\sqrt2$, vector suy biến phải $\mathbf{v}_1=(1,1)/\sqrt2$ và $u_1=1$. Phương trình ấn định tọa độ của $\mathbf{x}$ dọc theo $\mathbf{v}_1$ bằng $\sqrt2$, trong khi tọa độ dọc theo hướng không gian hạt nhân $\mathbf{v}_2=(1,-1)/\sqrt2$ hoàn toàn không ảnh hưởng đến phần dư. Đặt tọa độ tự do đó bằng không cho ta điểm $(1,1)$, tức chân đường vuông góc hạ từ gốc tọa độ xuống đường thẳng, có chuẩn bằng $\sqrt2$; mọi nghiệm khác $(1+t,1-t)$ đều có bình phương chuẩn lớn hơn nghiêm ngặt là $2+2t^2$ (:numref:`fig_mdl-la-min-norm`).

<!--en:b8a0c51e-->
![Bình phương tối thiểu với một phương trình và hai ẩn số. Mọi điểm trên đường thẳng đều là nghiệm của $x_1+x_2=2$; nghịch đảo giả trả về điểm gần gốc tọa độ nhất, chính là chân đường vuông góc.](../img/mdl-la-min-norm.svg)

<!--en:1f796974-->
Quy tắc tổng quát chỉ đơn giản là lấy nghịch đảo mọi giá trị suy biến khác không và chuyển vị các nhân tử trực giao. *Nghịch đảo giả Moore–Penrose* của $\mathbf{A}$ là

<!--en:63f78361-->
trong đó $\boldsymbol{\Sigma}^{+}$ có kích thước $n\times m$, tức kích thước chuyển vị của $\boldsymbol{\Sigma}$. Về mặt hình học, $\mathbf{A}^{+}$ đảo ngược mọi phép kéo giãn có thể đảo ngược được và đưa không gian hạt nhân trái về không. Đối với phép trượt, $\mathbf{T}^{+}=\mathbf{T}^{-1}=\left(\begin{smallmatrix}1&-1\\0&1\end{smallmatrix}\right)$; đối với $\mathbf{A}=(1\;\;1)$, ta có $\mathbf{A}^{+}=\mathbf{v}_1\sigma_1^{-1}u_1=(\tfrac12,\tfrac12)^\top$, nên $\mathbf{A}^{+}\cdot2=(1,1)$.

<!--en:81e3b766-->
**Mệnh đề (bình phương tối thiểu chuẩn nhỏ nhất).** *Trong tất cả các điểm cực tiểu hóa $\|\mathbf{A}\mathbf{x}-\mathbf{b}\|$, nghiệm duy nhất có chuẩn nhỏ nhất là $\hat{\mathbf{x}}=\mathbf{A}^{+}\mathbf{b}$.*

<!--en:e0de77af-->
**Chứng minh.** Đổi biến sang các cơ sở suy biến bằng cách đặt $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$ và $\mathbf{c}=\mathbf{U}^\top\mathbf{b}$. Vì $\mathbf{U}$ trực giao nên nó bảo toàn chuẩn Euclid, do đó

<!--en:0e7f86a1-->
Phép quay sang các cơ sở suy biến tách hệ thành những phương trình vô hướng độc lập. Tổng thứ nhất đạt cực tiểu theo từng số hạng bằng cách đặt $y_i=c_i/\sigma_i$ với $i\le r$. Tổng thứ hai là một hằng số cố định, chính là thành phần của $\mathbf{b}$ nằm ngoài không gian cột mà không cách chọn $\mathbf{x}$ nào giảm bớt được. Trong khi đó, các tọa độ $y_i$ với $i>r$ hoàn toàn không xuất hiện trong phần dư, và vì $\|\mathbf{x}\|=\|\mathbf{y}\|$ nên việc đặt chúng bằng không cho ta nghiệm cực tiểu duy nhất có chuẩn nhỏ nhất. Lựa chọn đó là $\mathbf{y}=\boldsymbol{\Sigma}^{+}\mathbf{c}$, khi đổi ngược về biến cũ cho $\hat{\mathbf{x}}=\mathbf{V}\boldsymbol{\Sigma}^{+}\mathbf{U}^\top\mathbf{b}=\mathbf{A}^{+}\mathbf{b}$. $\blacksquare$

<!--en:35587565-->
Trong các cơ sở suy biến, việc cực tiểu hóa phần dư và cực tiểu hóa chuẩn chi phối hai tập tọa độ hoàn toàn tách rời nhau ($i\le r$ so với $i>r$), nên cả hai mục tiêu đạt được đồng thời. Khi $\mathbf{A}$ vuông và khả nghịch, mọi $\sigma_i$ đều dương và $\mathbf{A}^{+}=\mathbf{V}\boldsymbol{\Sigma}^{-1}\mathbf{U}^\top=\mathbf{A}^{-1}$. Tuy nhiên, chính công thức đó cũng phơi bày mối nguy lớn nhất của bình phương tối thiểu: chia cho một $\sigma_i$ rất nhỏ sẽ nhân mọi nhiễu trong $\mathbf{b}$ dọc theo hướng $\mathbf{u}_i$ lên gấp $1/\sigma_i$ lần.

<!--en:a18ef6a0-->
Hai biện pháp khắc phục tiêu chuẩn giúp chế ngự những hướng kém ổn định này. *Hồi quy ridge* cực tiểu hóa $\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2+\lambda\|\mathbf{x}\|^2$ với $\lambda>0$, cho nghiệm $\mathbf{x}_\lambda=(\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I})^{-1}\mathbf{A}^\top\mathbf{b}$. Ngược lại, *nghịch đảo giả cắt cụt* $\mathbf{x}_k$ chỉ giữ lại $k$ số hạng suy biến đầu tiên của $\mathbf{A}^{+}\mathbf{b}$. Thay SVD vào và lưu ý rằng $\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I}=\mathbf{V}(\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}+\lambda\mathbf{I})\mathbf{V}^\top$, cả hai nghiệm đều mang dạng bộ lọc rất tường minh:

<!--en:3b731726-->
Cả hai đều xuất phát từ các số hạng nghịch đảo giả chưa điều chuẩn $\mathbf{u}_i^\top\mathbf{b}/\sigma_i$. Hồi quy ridge nhân thành phần thứ $i$ với hệ số lọc trơn $\sigma_i^2/(\sigma_i^2+\lambda)$, hệ số này xấp xỉ 1 khi $\sigma_i^2\gg\lambda$ và co dần về 0 khi $\sigma_i^2\ll\lambda$; trong khi phép cắt cụt áp dụng một hàm bậc thang sắc nét nhận giá trị 1 hoặc 0. Với $\lambda=1$, các giá trị suy biến $3$, $1$ và $0.3$ lần lượt nhận các hệ số lọc $0.9$, $0.5$ và $0.083$. Đối với mô hình tuyến tính huấn luyện bằng mất mát bình phương, suy giảm trọng số (:numref:`sec_weight_decay`) chính là hồi quy ridge, và các hệ số lọc này chỉ ra chính xác những hướng nào bị nó làm suy giảm.

<!--en:52285a07-->
**Hệ phương trình chuẩn.** Con đường sách giáo khoa cổ điển dẫn tới bình phương tối thiểu là giải hệ phương trình chuẩn $\mathbf{A}^\top\mathbf{A}\mathbf{x}=\mathbf{A}^\top\mathbf{b}$. Với mọi $\mathbf{A}$, tập nghiệm của hệ này chính là các nghiệm cực tiểu bình phương tối thiểu (vì $\mathbf{A}^\top(\mathbf{A}\mathbf{x}-\mathbf{b})=\mathbf{0}$ phát biểu rằng phần dư trực giao với không gian cột), và nghiệm là duy nhất bất cứ khi nào $\mathbf{A}$ có hạng cột đầy đủ. Tuy nhiên về mặt tính toán số, việc lập tích $\mathbf{A}^\top\mathbf{A}$ là một ý tưởng tồi vì nó làm bình phương số điều kiện (:numref:`subsec_mdl-condition-number`). Do đó các thư viện hiện đại giải bài toán bình phương tối thiểu thông qua SVD hoặc phân tích nhân tử QR.

<!--en:e3b138d3-->
Hãy thử nghiệm nghịch đảo giả trên một hệ quá xác định và một hệ dưới xác định. Hệ thứ nhất khớp đường thẳng $b\approx x_1+x_2 t$ qua bốn quan sát $\mathbf{b}=(6,5,7,10)$ tại $t=1,2,3,4$; hệ thứ hai là phương trình đơn $x_1+x_2=2$ của chúng ta.

<!--en:b54fea9d-->
Nghịch đảo giả và `np.linalg.lstsq` cho cùng đường thẳng khớp $3.5+1.4t$ với chuẩn phần dư $\sqrt{4.2}\approx2.049$, còn với phương trình đơn thì nghịch đảo giả trả về đúng chân đường vuông góc $(1,1)$.

<!--en:57bea96c-->
### Số điều kiện

<!--en:c66e5bf6-->
Trong thực tế, các phần tử của một hệ tuyến tính đến từ những phép đo có nhiễu hoặc từ việc làm tròn với độ chính xác hữu hạn. Trước khi tin tưởng một nghiệm tính ra được, ta cần biết một thay đổi rất nhỏ trong dữ liệu có thể làm biến đổi đáp số đến mức nào. Một hệ đơn giản cỡ $2\times2$ cho thấy mức khuếch đại ấy có thể kịch tính ra sao. Xét hệ $\mathbf{K}\mathbf{x}=\mathbf{b}$ với $\mathbf{K}=\left(\begin{smallmatrix}1&1\\1&1.0001\end{smallmatrix}\right)$ và $\mathbf{b}=(2,2.0001)$. Nghiệm đúng của hệ là $\mathbf{x}=(1,1)$. Bây giờ chỉ dịch nhẹ $b_2$ một lượng $10^{-4}$ thành $2.0002$: nghiệm lập tức nhảy vọt sang tận $(0,2)$. Một nhiễu chỉ khoảng ba phần trên $10^5$ trong dữ liệu đã làm thay đổi hoàn toàn kết quả. Hai giá trị suy biến của $\mathbf{K}$, xấp xỉ $2.00005$ và $5\times10^{-5}$, giải thích rõ nguyên nhân.

<!--en:086baca6-->
*Số điều kiện* của một ma trận $\mathbf{A}$ có hạng $r$ là tỷ số giữa giá trị suy biến lớn nhất và giá trị suy biến khác không nhỏ nhất của nó,

<!--en:7179f882-->
Về mặt hình học, $\kappa(\mathbf{A})$ đo mức độ không đồng đều khi $\mathbf{A}$ kéo giãn các hướng khác nhau: với $\mathbf{K}$ con số này vào khoảng $4\times10^4$, trong khi với phép trượt nó chỉ bằng $\varphi^2\approx2.618$. Khi $\mathbf{A}$ đối xứng xác định dương, các giá trị suy biến trùng với các trị riêng nên $\kappa=\lambda_{\max}/\lambda_{\min}$, khôi phục lại số điều kiện của mặt bát bậc hai trong :numref:`subsec_mdl-rayleigh`. Mệnh đề tiếp theo chỉ ra rằng $\kappa(\mathbf{A})$ chính là hệ số khuếch đại tệ nhất đối với sai số tương đối khi giải hệ tuyến tính.

<!--en:eccb035e-->
**Mệnh đề (khuếch đại sai số).** *Cho $\mathbf{A}$ vuông và khả nghịch, $\mathbf{A}\mathbf{x}=\mathbf{b}$ với $\mathbf{b}\ne\mathbf{0}$, và giả sử một nhiễu $\delta\mathbf{b}$ làm nghiệm dịch chuyển thành $\mathbf{x}+\delta\mathbf{x}$. Khi đó*

<!--en:1622e42d-->
*và với mọi $\mathbf{A}$, luôn tồn tại $\mathbf{b}$ và $\delta\mathbf{b}$ để bất đẳng thức đạt dấu bằng.*

<!--en:798f848f-->
**Chứng minh.** Từ $\mathbf{A}\,\delta\mathbf{x}=\delta\mathbf{b}$ ta có $\delta\mathbf{x}=\mathbf{A}^{-1}\delta\mathbf{b}$. Giá trị suy biến lớn nhất của $\mathbf{A}^{-1}=\mathbf{V}\boldsymbol{\Sigma}^{-1}\mathbf{U}^\top$ là $1/\sigma_n$, nên :eqref:`eq_mdl-sigma1-variational` cho $\|\delta\mathbf{x}\|\le\sigma_n^{-1}\|\delta\mathbf{b}\|$. Tương tự, $\mathbf{b}=\mathbf{A}\mathbf{x}$ cho $\|\mathbf{b}\|\le\sigma_1\|\mathbf{x}\|$. Kết hợp hai bất đẳng thức ta thu được

<!--en:37472fe0-->
Dấu bằng xảy ra đồng thời ở cả hai đánh giá khi $\mathbf{b}=\mathbf{u}_1$ (khiến $\mathbf{x}=\sigma_1^{-1}\mathbf{v}_1$ ngắn nhất có thể ứng với vế phải có độ dài đơn vị) và $\delta\mathbf{b}=\varepsilon\mathbf{u}_n$ (khiến $\delta\mathbf{x}=\varepsilon\sigma_n^{-1}\mathbf{v}_n$ lớn nhất có thể ứng với một nhiễu có độ lớn $\varepsilon$). $\blacksquare$

<!--en:d0aa2913-->
Như vậy, sai số tương đối trong dữ liệu bị khuếch đại tối đa $\kappa$ lần. Với $\kappa=10^4$, một sai số tương đối cỡ $10^{-8}$ trong $\mathbf{b}$ có thể phình lên thành $10^{-4}$ trong $\mathbf{x}$, làm mất đi bốn chữ số chính xác. Trong ví dụ cỡ $2\times2$ của chúng ta, biến thiên tương đối của $\mathbf{b}$ là $10^{-4}/\|\mathbf{b}\|\approx3.5\times10^{-5}$, nên cận trên cho phép biến thiên tương đối tới $1.41$ trong $\mathbf{x}$, và mức biến thiên thực tế là $1.0$. Nhiễu $(0,10^{-4})$ đặt $1/\sqrt2$ độ dài của nó dọc theo hướng bị khuếch đại mạnh nhất $\mathbf{u}_2\approx(1,-1)/\sqrt2$, trong khi $\mathbf{b}$ gần như hướng thẳng dọc theo $\mathbf{u}_1$.

<!--en:e21deea8-->
Ở thái cực lý tưởng, ma trận trực giao có mọi giá trị suy biến đều bằng 1, nên $\kappa=1$: các phép quay và đối xứng gương không bao giờ khuếch đại sai số. Đó là lý do vì sao tính toán với các nhân tử trực giao $\mathbf{U}$ và $\mathbf{V}$ luôn an toàn về mặt số học, và vì sao ma trận trọng số khởi tạo trực giao bảo toàn chuẩn của mọi vector đầu vào. Ở thái cực ngược lại, việc lập ma trận Gram làm bình phương số điều kiện,

<!--en:37296b6e-->
bởi :eqref:`eq_mdl-svd-gram` chính là SVD của $\mathbf{A}^\top\mathbf{A}$ với các giá trị suy biến $\sigma_i^2$ (đúng cho mọi ma trận $\mathbf{A}$ với hạng bất kỳ). Đối với phép trượt, $\kappa$ tăng vọt từ $\varphi^2\approx2.62$ lên $\varphi^4\approx6.85$. Ô mã dưới đây kiểm chứng ví dụ cỡ $2\times2$ và so sánh $\kappa(\mathbf{A})$ với $\kappa(\mathbf{A}^\top\mathbf{A})$ cho ma trận khớp đường thẳng ở trên.

<!--en:7cd5297c-->
Kết quả đầu ra xác nhận phép tính tay của chúng ta: nghiệm nhảy từ $(1,1)$ sang $(0,2)$ với $\kappa(\mathbf{K})\approx40{,}002$. Ngay cả với ma trận khớp đường thẳng cỡ $4\times2$ khá khiêm tốn, $\kappa=7.47$, nên nếu lập hệ phương trình chuẩn thì số điều kiện cũng đã phình lên thành $\kappa^2=55.8$.

<!--en:482971da-->
**Tính điều kiện và hình dạng mặt bát.** Số điều kiện lớn còn hiện diện trực tiếp trong tối ưu hóa dưới dạng các đường mức kéo dài. Với hàm mục tiêu bình phương tối thiểu có hạng cột đầy đủ $\tfrac12\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2$, ma trận Hesse là $\mathbf{H}=\mathbf{A}^\top\mathbf{A}$, có các tập mức là những hình elipsoid với bán trục tỷ lệ với $1/\sigma_i$ dọc theo các hướng $\mathbf{v}_i$. Do đó các đường đồng mức có tỷ số trục bằng $\kappa(\mathbf{A})$, trong khi bản thân ma trận Hesse có số điều kiện bằng $\kappa(\mathbf{A})^2$. Trên một thung lũng hẹp như vậy, thuật toán hạ gradient đi dích dắc qua lại giữa hai vách dựng đứng và tiến rất chậm dọc theo đáy thung lũng (:numref:`fig_mdl-la-condition`), với tốc độ hội tụ bị chi phối bởi $\kappa(\mathbf{H})$ mà ta sẽ thiết lập trong :numref:`sec_mdl-gradient-based-optimization`.

<!--en:4ca3db05-->
![Thuật toán hạ gradient trên mặt bát bậc hai có điều kiện tốt ($\kappa(\mathbf{H})=1.3$, các đường đồng mức gần tròn, quỹ đạo gần như thẳng) so với mặt bát có điều kiện xấu ($\kappa(\mathbf{H})=18$, quỹ đạo dích dắc vắt ngang thung lũng hẹp). Tiêu đề mỗi phần ghi số điều kiện $\kappa(\mathbf{H})$ của ma trận Hesse; các đường đồng mức bị kéo dài theo căn bậc hai của nó, tức khoảng $4.2$ lần ở phần thứ hai.](../img/mdl-la-condition.svg)

<!--en:9fe4db5b-->
## Phân rã SVD trong học sâu

<!--en:cd0c9c2a-->
Ba câu hỏi lặp đi lặp lại trong huấn luyện các mô hình lớn hiện đại đều quy trực tiếp về các giá trị suy biến của ma trận trọng số: một bộ thích nghi tinh chỉnh cần bao nhiêu tham số, làm thế nào để xây dựng bước cập nhật đối xử bình đẳng với mọi phương trong không gian trọng số, và một tầng đơn lẻ có thể kéo giãn đầu vào của nó tối đa bao nhiêu lần.

<!--en:ee942c44-->
### Cập nhật hạng thấp

<!--en:c3626c51-->
Cập nhật toàn bộ tham số của một mô hình tiền huấn luyện cỡ lớn trong giai đoạn tinh chỉnh tiêu tốn rất nhiều bộ nhớ và chi phí tính toán. LoRA :cite:`Hu.Shen.Wallis.ea.2021` tránh điều này bằng cách đóng băng từng ma trận trọng số tiền huấn luyện $\mathbf{W}\in\mathbb{R}^{m\times n}$ và chỉ học một lượng hiệu chỉnh hạng $k$ là $\Delta\mathbf{W}=\mathbf{B}\mathbf{A}$, trong đó $\mathbf{B}\in\mathbb{R}^{m\times k}$ và $\mathbf{A}\in\mathbb{R}^{k\times n}$ (ở đây $\mathbf{A}$ tuân theo ký hiệu của bài báo gốc cho phép chiếu giảm chiều cỡ $k\times n$, chứ không phải ma trận tổng quát ở các tiểu mục trước). Bộ thích nghi chỉ dùng $k(m+n)$ tham số huấn luyện được thay vì $mn$. Với một tầng cỡ $4096\times4096$ và $k=8$, số lượng tham số giảm từ $16{,}777{,}216$ xuống còn $8\cdot8192=65{,}536$, tức chỉ 0.39%. Như :numref:`fig_mdl-la-lora` minh họa, trọng số đóng băng và nhánh rẽ hạng thấp tác động song song lên cùng một đầu vào rồi cộng hai đầu ra lại với nhau.

<!--en:f61d605c-->
![Kiến trúc LoRA cho một tầng. Ma trận tiền huấn luyện $\mathbf{W}$ (toàn bộ $mn = 16.8$M tham số với $m=n=4096$) được giữ đóng băng; một nhánh rẽ song song trước hết nén đầu vào xuống $k=8$ chiều bằng $\mathbf{A}$ rồi mở rộng trở lại bằng $\mathbf{B}$, nên chỉ cần huấn luyện $k(m+n) \approx 65.5$K tham số (khoảng $0.39\%$). Hai nhánh cộng lại: $\mathbf{h} = \mathbf{W}\mathbf{x} + \mathbf{B}\mathbf{A}\mathbf{x}$. Sau khi huấn luyện, $\mathbf{B}\mathbf{A}$ có thể gộp thẳng vào $\mathbf{W}$, nên khi triển khai không tốn thêm chi phí nào.](../img/mdl-la-lora.svg)

<!--en:dcbb3191-->
Định lý Eckart–Young cho ta biết điều gì ở đây, và *không* cho biết điều gì? Nếu tinh chỉnh toàn phần tạo ra một ma trận cập nhật có các giá trị suy biến $\sigma_1\ge\sigma_2\ge\cdots$, thì Eckart–Young đảm bảo không một bộ thích nghi hạng $k$ nào có thể xấp xỉ ma trận cập nhật cụ thể đó gần hơn $\sigma_{k+1}$ theo chuẩn phổ hoặc $(\sum_{i>k}\sigma_i^2)^{1/2}$ theo chuẩn Frobenius. Tuy nhiên, định lý *không* quy định hạ gradient thực tế sẽ học ra bộ thích nghi nào. LoRA thành công bất cứ khi nào *tồn tại một* cập nhật hạng thấp đạt mất mát nhỏ, ngay cả khi nó không phải là xấp xỉ hạng $k$ gần nhất của cập nhật tinh chỉnh toàn phần. Sự tồn tại của những nghiệm hạng thấp như vậy cho nhiều tác vụ hạ nguồn chính là phát hiện thực nghiệm đứng sau LoRA. Bài tập :exref:`ex_mdl-svd-low-rank-weyl-perturbation` chặn mức độ mà một bộ thích nghi hạng $k$ có thể làm nhiễu các giá trị suy biến của $\mathbf{W}$.

<!--en:5b3d41ca-->
### Cập nhật trực giao hóa

<!--en:035c65b5-->
Bộ tối ưu Muon :cite:`Jordan.Jin.Boza.ea.2024` không cập nhật ma trận trọng số dọc theo ma trận động lượng thô $\mathbf{M}$, mà dọc theo *nhân tử cực* của $\mathbf{M}$, tức ma trận giữ nguyên các vector suy biến của $\mathbf{M}$ đồng thời đưa mọi giá trị suy biến khác không về 1. :numref:`sec_muon` trình bày động lực và phát triển đầy đủ bộ tối ưu này; ở đây chúng ta cung cấp hai công cụ đại số tuyến tính làm nền tảng cho nó: nhân tử cực là gì và làm thế nào để tính nó chỉ bằng các phép nhân ma trận.

<!--en:72c06407-->
**Phân rã cực.** Với ma trận vuông $\mathbf{A}$, việc chèn $\mathbf{V}^\top\mathbf{V}=\mathbf{I}$ vào phân rã SVD sẽ tách nó thành tích của một nhân tử trực giao với một phép co giãn đối xứng:

<!--en:2fea36e8-->
Ở đây $\mathbf{Q}=\mathbf{U}\mathbf{V}^\top$ là ma trận trực giao (vì là tích của các ma trận trực giao) và $\mathbf{P}=\mathbf{V}\boldsymbol{\Sigma}\mathbf{V}^\top$ là ma trận đối xứng bán xác định dương có các trị riêng $\sigma_i$. Như vậy mọi ma trận vuông đều phân rã thành một phép co giãn đối xứng nối tiếp bởi một ánh xạ trực giao, tương tự dạng cực $z=e^{i\theta}|z|$ của số phức trong giải tích. Lưu ý rằng $\mathbf{Q}$ không nhất thiết là phép quay thuần túy: khi $\mathbf{A}$ khả nghịch, $\det\mathbf{Q}=\operatorname{sign}\det\mathbf{A}$, nên $\mathbf{Q}$ bao hàm một phép đối xứng gương bất cứ khi nào $\det\mathbf{A}<0$. Đối với ma trận trượt $\mathbf{T}$, :eqref:`eq_mdl-shear-svd` cho $\mathbf{Q}=\mathbf{R}_{31.7^\circ}\mathbf{R}_{58.3^\circ}^\top=\mathbf{R}_{-26.6^\circ}=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}2&1\\-1&2\end{smallmatrix}\right)$ (vì $\tan26.6^\circ=\tfrac12$) và $\mathbf{P}=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}2&1\\1&3\end{smallmatrix}\right)$. Kiểm tra lại tích xác nhận $\mathbf{Q}\mathbf{P}=\tfrac15\left(\begin{smallmatrix}5&5\\0&5\end{smallmatrix}\right)=\mathbf{T}$ và $\mathbf{P}^2=\left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)=\mathbf{T}^\top\mathbf{T}$.

<!--en:fadf1e59-->
Với ma trận chữ nhật $\mathbf{M}$ có SVD mảnh $\mathbf{M}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$, nhân tử cực vẫn là $\mathbf{U}\mathbf{V}^\top$: nó có cùng các vector suy biến với $\mathbf{M}$ và có mọi giá trị suy biến bằng 1, nên các cột của nó (khi $m\ge n$) hoặc các hàng của nó (khi $m\le n$) trực chuẩn với nhau. Khi $\mathbf{M}$ thiếu hạng ($r<\min(m,n)$), nhân tử cực không còn duy nhất và lựa chọn chính tắc tự nhiên là $\mathbf{U}_r\mathbf{V}_r^\top$ từ SVD thu gọn. Bài tập :exref:`ex_mdl-svd-low-rank-polar-procrustes` chỉ ra rằng với ma trận vuông, $\mathbf{U}\mathbf{V}^\top$ cũng là ma trận trực giao gần $\mathbf{A}$ nhất theo chuẩn Frobenius.

<!--en:5b1191e1-->
**Đa thức lẻ của ma trận.** Tính SVD đầy đủ cho mọi ma trận trọng số ở từng bước huấn luyện sẽ chậm đến mức không thể chấp nhận. May mắn là ta có thể biến đổi các giá trị suy biến mà không chạm tới các vector suy biến chỉ bằng các phép nhân ma trận.

<!--en:1356a816-->
**Mệnh đề (đa thức lẻ tác động lên các giá trị suy biến).** *Cho $\mathbf{X}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ là một phân rã SVD mảnh và $p(\sigma)=\sum_j c_j\sigma^{2j+1}$ là một đa thức lẻ. Khi đó*

<!--en:7310fd38-->
**Chứng minh.** Vì $\mathbf{X}^\top\mathbf{X}=\mathbf{V}\boldsymbol{\Sigma}^2\mathbf{V}^\top$, lấy lũy thừa cho $(\mathbf{X}^\top\mathbf{X})^j=\mathbf{V}\boldsymbol{\Sigma}^{2j}\mathbf{V}^\top$, rồi nhân trái với $\mathbf{X}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ cho $\mathbf{X}(\mathbf{X}^\top\mathbf{X})^j=\mathbf{U}\boldsymbol{\Sigma}^{2j+1}\mathbf{V}^\top$. Lấy tổng theo $j$ hoàn tất chứng minh. $\blacksquare$

<!--en:9301d807-->
Do đó mọi đa thức ma trận bậc lẻ đều giữ nguyên $\mathbf{U}$ và $\mathbf{V}$ trong khi tác động hàm vô hướng $p$ độc lập lên từng giá trị suy biến. Để đi tới nhân tử cực $\mathbf{U}\mathbf{V}^\top$, ta chỉ cần một đa thức lẻ $p$ mà khi lặp nhiều lần sẽ đẩy mọi giá trị suy biến dương về 1.

<!--en:daa8383c-->
**Phép lặp Newton–Schulz.** *Phép lặp Newton–Schulz* kinh điển $\mathbf{X}\leftarrow\tfrac12(3\mathbf{X}-\mathbf{X}\mathbf{X}^\top\mathbf{X})$ áp dụng đa thức bậc ba $p(\sigma)=\tfrac12(3\sigma-\sigma^3)$ lên từng giá trị suy biến. Các điểm bất động của nó là $0$ và $\pm1$. Trên $(0,1]$, $p$ đẩy mọi giá trị đi lên mà không bao giờ vượt quá 1, vì $p(\sigma)-\sigma=\tfrac12\sigma(1-\sigma^2)\ge0$ và $p$ đạt cực đại $p(1)=1$. Thực tế, $p$ ánh xạ toàn bộ khoảng $(0,\sqrt3)$ vào $(0,1]$, nên mọi giá trị xuất phát nằm trong *vùng hút trực tiếp* này của 1 đều hội tụ về 1, trong khi các giá trị xuất phát lớn hơn có thể cư xử thất thường (Bài tập :exref:`ex_mdl-svd-low-rank-newton-schulz-basin`). Chuẩn hóa ma trận ban đầu thành $\mathbf{X}_0=\mathbf{M}/\|\mathbf{M}\|_F$ đảm bảo mọi giá trị suy biến đều xuất phát bên trong $(0,1]$, vì $\|\mathbf{M}\|_F\ge\sigma_1(\mathbf{M})$. Mọi giá trị suy biến bằng không vẫn giữ nguyên bằng không (do $p(0)=0$), nên ma trận thiếu hạng $\mathbf{M}$ vẫn hội tụ gọn gàng về $\mathbf{U}_r\mathbf{V}_r^\top$.

<!--en:9fbfab92-->
Cần bao nhiêu bước lặp để hội tụ? Ở gần 0, $p(\sigma)\approx\tfrac32\sigma$, nên một giá trị suy biến nhỏ $s$ tăng theo thừa số $3/2$ sau mỗi bước và cần xấp xỉ $\log_{3/2}(1/s)$ bước để vươn tới cỡ đơn vị. Ở gần 1, khai triển cho $p(1-e)=1-\tfrac32e^2+\tfrac12e^3$: sai số xấp xỉ bình phương sau mỗi bước, co từ cỡ đơn vị xuống $10^{-6}$ chỉ sau khoảng bốn bước bổ sung. Ghép hai giai đoạn lại dự đoán khoảng $\log_{3/2}(1/s_{\min})+4$ bước, bị chi phối bởi giá trị suy biến chuẩn hóa nhỏ nhất $s_{\min}=\sigma_{\min}(\mathbf{M})/\|\mathbf{M}\|_F$. Hãy kiểm nghiệm ước lượng sơ bộ này trên một ma trận ngẫu nhiên cỡ $6\times4$ đóng vai trò ma trận động lượng.

<!--en:099bde0f-->
Số bước thực tế khớp với dự đoán trong phạm vi đúng một vòng lặp, và nghiệm lặp tiến sát nhân tử cực chính xác tính từ SVD đầy đủ trong sai số $10^{-5}$. Vì $s_{\min}$ biến thiên qua các lần sinh ngẫu nhiên nên số bước lặp cũng thay đổi theo; một ma trận $\mathbf{M}$ gần thiếu hạng sẽ cần nhiều bước hơn. Trong thực tế, Muon thay đa thức bậc ba bằng một đa thức bậc năm đã tinh chỉnh nhằm đánh đổi sự hội tụ tuyệt đối về 1 lấy tốc độ tính toán (:numref:`subsec_muon-newton-schulz`).

<!--en:e28da1fa-->
### Đo lường và kiểm soát phổ suy biến

<!--en:09391158-->
Câu hỏi thứ ba hỏi một tầng tuyến tính có thể kéo giãn đầu vào tối đa bao nhiêu lần, và giá trị suy biến lớn nhất trả lời trực tiếp câu hỏi đó. Rộng hơn, toàn bộ phổ suy biến cho biết liệu một ma trận có thực sự gần với hạng thấp hay không. Vì vậy các quy trình huấn luyện hiện đại chặn, kiểm tra và xấp xỉ các giá trị suy biến mà không bao giờ phải trả chi phí cho một phân rã SVD đầy đủ.

<!--en:87012e6f-->
**Chuẩn hóa phổ.** Theo :eqref:`eq_mdl-sigma1-variational`, một tầng tuyến tính $\mathbf{x}\mapsto\mathbf{W}\mathbf{x}$ thỏa mãn $\|\mathbf{W}\mathbf{x}-\mathbf{W}\mathbf{x}'\|\le\sigma_1\|\mathbf{x}-\mathbf{x}'\|$, đạt dấu bằng bất cứ khi nào $\mathbf{x}-\mathbf{x}'$ cùng phương với $\mathbf{v}_1$. Hằng số nhỏ nhất chặn mức khuếch đại chênh lệch đầu vào của một ánh xạ được gọi là *hằng số Lipschitz* của nó, nên ở đây hằng số Lipschitz đơn giản là $\sigma_1=\|\mathbf{W}\|_2$. Chia $\mathbf{W}$ cho $\sigma_1$ sẽ khóa độ kéo giãn tối đa của tầng ở mức 1, một kỹ thuật giúp ổn định quá trình huấn luyện mạng phân biệt GAN :cite:`Miyato.Kataoka.Koyama.ea.2018`. Thay vì tính SVD đầy đủ, $\sigma_1$ được ước lượng bằng phép lặp lũy thừa trên $\mathbf{W}^\top\mathbf{W}$ (:numref:`subsec_mdl-power-iteration`). Trong thực tế, ta luân phiên $\mathbf{u}\leftarrow\mathbf{W}\mathbf{v}$ và $\mathbf{v}\leftarrow\mathbf{W}^\top\mathbf{u}$, chuẩn hóa vector ở mỗi nửa bước; gộp lại chúng thực hiện đúng một phép nhân với $\mathbf{W}^\top\mathbf{W}$ và dùng $\|\mathbf{W}\mathbf{v}\|$ làm ước lượng cho $\sigma_1$. Mỗi vòng kéo $\mathbf{v}$ lại gần $\mathbf{v}_1$ hơn, làm co sai số xấp xỉ theo thừa số $(\sigma_2/\sigma_1)^2$. :citet:`Miyato.Kataoka.Koyama.ea.2018` nhận thấy bằng thực nghiệm rằng chỉ cần một vòng lặp cho mỗi bước huấn luyện là đủ khi khởi động ấm từ vector của bước ngay trước đó. (Đối với tầng tích chập, việc đổi kích thước hạt nhân thành ma trận 2D cho một xấp xỉ của chuẩn phổ phép tích chập, dù không phải giá trị chính xác tuyệt đối.)

<!--en:c7346e11-->
**Đo lường phổ suy biến.** Con số 0.39% tham số của LoRA ở trên dựa trên giả định rằng hạng 8 là đủ. Một ma trận có thực sự gần hạng thấp hay không phụ thuộc hoàn toàn vào tốc độ suy giảm của các giá trị suy biến, nên cần đo phổ trước khi cắt cụt. Ô mã dưới đây so sánh hai ma trận cỡ $400\times500$: một ma trận Gauss ngẫu nhiên hoàn toàn không có cấu trúc và bức ảnh chú mèo của chúng ta sau khi đã trừ giá trị điểm ảnh trung bình.

<!--en:894bccc4-->
Sự tương phản thật rõ rệt. Các giá trị suy biến của ma trận Gauss trải khắp khoảng Marchenko–Pastur $[\sqrt n-\sqrt m,\sqrt n+\sqrt m]\approx[2.4,42.4]$ từ :numref:`subsec_mdl-eckart-young` mà không hề suy giảm nhanh: để giữ được 95% năng lượng cần hạng khoảng 270 trên 400, nên một bộ thích nghi hạng thấp thậm chí còn tốn *nhiều* tham số hơn cả ma trận gốc. Ngược lại, bức ảnh đã quy tâm đạt 95% năng lượng ngay tại hạng 8, tương ứng với bộ thích nghi dùng chưa tới 4% số tham số. Không ma trận nào trong hai ma trận này là trọng số mạng nơ-ron đã huấn luyện, nên cặp ví dụ chỉ minh họa hai thái cực; đối với LoRA, ma trận thực sự quyết định là ma trận cập nhật đặc thù theo tác vụ, mà phổ của nó phải được đo thực nghiệm chứ không thể mặc định trước.

<!--en:7bff6add-->
**SVD ngẫu nhiên hóa.** Khi ma trận quá lớn để phân tích trực tiếp, *SVD ngẫu nhiên hóa* :cite:`Halko.Martinsson.Tropp.2011` tính một xấp xỉ hạng $k$ chính xác chỉ bằng một số ít phép nhân ma trận–vector với $\mathbf{A}$. Thành phần cốt lõi của nó là *bộ tìm miền giá trị*: nhân $\mathbf{A}$ với một ma trận Gauss ngẫu nhiên $\boldsymbol{\Omega}$ có nhiều hơn $k$ cột một chút, trực chuẩn hóa các cột của $\mathbf{A}\boldsymbol{\Omega}$ thành $\mathbf{Q}$, rồi tính SVD của ma trận nhỏ hơn rất nhiều là $\mathbf{Q}^\top\mathbf{A}$. Bất cứ khi nào các giá trị suy biến suy giảm, những phương suy biến hàng đầu đều chi phối mọi tổ hợp tuyến tính ngẫu nhiên của các cột trong $\mathbf{A}$, nên $\mathbf{Q}$ thu giữ được chúng với xác suất cao. Bài tập :exref:`ex_mdl-svd-low-rank-randomized-range-finder` lập trình thuật toán này cùng bước tinh chỉnh bằng phép lặp lũy thừa cho các phổ suy giảm chậm, và :numref:`sec_mdl-linear-algebra-further-reading` đặt nó trong bối cảnh rộng hơn của kỹ thuật phác thảo ngẫu nhiên hóa.

<!--en:023afb51-->
Cuối cùng, hãy ghi nhớ ba giới hạn của SVD. Thứ nhất, phân rã SVD đầy đủ tiêu tốn $O(mn\min(m,n))$ phép toán (xấp xỉ $4096^3\approx7\times10^{10}$ chỉ cho một ma trận trọng số cỡ $4096\times4096$), đó là lý do các thuật toán thực tế như Newton–Schulz và bộ tìm miền giá trị ngẫu nhiên hóa chỉ dựa vào phép nhân ma trận. Thứ hai, hạng thấp là tính chất của dữ liệu chứ không bao giờ là sự đảm bảo miễn phí, như ma trận Gauss vừa chứng minh. Thứ ba, SVD chỉ nắm bắt cấu trúc *tuyến tính*: các điểm nằm trên một đường tròn trong mặt phẳng tạo thành ma trận dữ liệu hạng 2 dù bản thân đường tròn về bản chất chỉ có một chiều. Để hiểu các hàm cong và cấu trúc phi tuyến cần đến đạo hàm, chủ đề mà chúng ta sẽ chuyển sang ở chương tiếp theo.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:4eca3bac-->
Mọi ma trận thực $\mathbf{A}$, bất kể kích thước ra sao, đều có một cơ sở đầu vào trực chuẩn $\{\mathbf{v}_i\}$ và một cơ sở đầu ra trực chuẩn $\{\mathbf{u}_i\}$ mà giữa hai cơ sở đó nó hoạt động đơn giản như một danh sách các hệ số kéo giãn không âm, $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$ với $\sigma_1\ge\sigma_2\ge\cdots\ge0$. Phân tích này suy ra từ việc áp dụng định lý phổ cho ma trận Gram $\mathbf{A}^\top\mathbf{A}$, với $\sigma_i=\sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$.

<!--en:4d7b1626-->
Chỉ từ danh sách giá trị suy biến đã sắp thứ tự ấy, năm đại lượng cốt lõi xuất hiện ngay lập tức: hạng (số lượng $\sigma_i$ dương), chuẩn phổ và chuẩn Frobenius ($\|\mathbf{A}\|_2=\sigma_1$ và $\|\mathbf{A}\|_F^2=\sum_i\sigma_i^2$), xấp xỉ hạng $k$ tối ưu cho bởi SVD cắt cụt $\mathbf{A}_k$ (định lý Eckart–Young, trở thành phân tích thành phần chính trên dữ liệu đã quy tâm), nghịch đảo giả Moore–Penrose $\mathbf{A}^{+}$ trả về nghiệm bình phương tối thiểu có chuẩn nhỏ nhất, và số điều kiện $\kappa=\sigma_1/\sigma_r$ chặn hệ số khuếch đại sai số tương đối. Trong học sâu, cùng phổ suy biến này định cỡ các bộ thích nghi tinh chỉnh hạng thấp, xác định nhân tử cực dùng trong Muon và cho hằng số Lipschitz do chuẩn hóa phổ kiểm soát.

<!--en:2294243a-->
## Bài tập

<!--en:632be335-->
1. **Các chuẩn và độ kéo giãn cực đại.** Nội dung bài đã suy ra :eqref:`eq_mdl-sigma1-variational` từ định lý phổ. Bản thân độ kéo giãn cực đại cũng có thể tự xây dựng nên phân rã SVD.
    1. Đặt $\sigma_1=\max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\|$, giả sử $\sigma_1>0$, và hãy xây dựng SVD mà không dùng định lý phổ. (i) Chỉ ra rằng giá trị cực đại đạt được tại một vector đơn vị $\mathbf{v}_1$ nào đó, và đặt $\mathbf{u}_1=\mathbf{A}\mathbf{v}_1/\sigma_1$. (ii) Với vector đơn vị $\mathbf{w}\perp\mathbf{v}_1$, hàm $t\mapsto\|\mathbf{A}(\mathbf{v}_1+t\mathbf{w})\|^2/(1+t^2)$ đạt cực đại tại $t=0$ nên đạo hàm tại đó triệt tiêu. Từ đó suy ra $\mathbf{u}_1^\top\mathbf{A}\mathbf{w}=0$: $\mathbf{A}$ ánh xạ $\mathbf{v}_1^\perp$ vào $\mathbf{u}_1^\perp$. (iii) Lặp đệ quy trên thu hẹp của $\mathbf{A}$ xuống $\mathbf{v}_1^\perp$. Tính compact của mặt cầu đơn vị đã được sử dụng ở đâu?
    1. Hãy chỉ ra rằng $\|\mathbf{A}\|_2 \le \|\mathbf{A}\|_F \le \sqrt{r}\,\|\mathbf{A}\|_2$ với $r = \operatorname{rank}\mathbf{A}$. Những ma trận nào đạt dấu bằng ở từng vế?
    1. Tỷ số $\|\mathbf{A}\|_F^2/\|\mathbf{A}\|_2^2$ được gọi là *hạng ổn định* của $\mathbf{A}$; theo câu (b), nó nằm giữa 1 và $\operatorname{rank}\mathbf{A}$. Hãy tính nó dưới dạng đóng cho phổ suy giảm $\sigma_i=e^{-i/12}$, $i=0,\ldots,255$ (một cấp số nhân), và chỉ ra rằng cần hạng 18 để giữ được 95% năng lượng của phổ này. Tiếp theo hãy ước lượng hạng ổn định của ma trận Gauss cỡ $400\times500$ trong :numref:`subsec_mdl-spectrum-control` từ $\|\mathbf{G}\|_F^2\approx mn$ và $\sigma_1\approx\sqrt m+\sqrt n$, rồi so sánh với mức hạng khoảng 270 cần thiết để giữ 95% năng lượng của nó. Vì sao hạng ổn định có thể nhỏ hơn rất nhiều so với hạng thực?
   :exlabel:`ex_mdl-svd-low-rank-norms-singular-values`

<!--en:acf48602-->
1. **Cận nhiễu loạn Weyl.** Một lượng cập nhật $\boldsymbol{\Delta}$, chẳng hạn cập nhật LoRA hạng $k$ là $\mathbf{B}\mathbf{A}$ (theo ký hiệu bài báo gốc), làm thay đổi các giá trị suy biến của ma trận trọng số $\mathbf{W}$. Bất đẳng thức Weyl :eqref:`eq_mdl-weyl-singular`, đã chứng minh trong :numref:`subsec_mdl-eckart-young`, giới hạn phạm vi dịch chuyển của chúng.
    1. Đặt $j = 1$ trong :eqref:`eq_mdl-weyl-singular` và áp dụng bất đẳng thức theo cả hai chiều để suy ra $|\sigma_i(\mathbf{W}+\boldsymbol{\Delta})-\sigma_i(\mathbf{W})|\le\sigma_1(\boldsymbol{\Delta})$ với mọi $i$.
    1. Lấy $\mathbf{W} = \operatorname{diag}(1, 2)$ và $\boldsymbol{\Delta} = 0.1\,\mathbf{1}\mathbf{1}^\top$. Hãy tính các giá trị suy biến của $\mathbf{W}+\boldsymbol{\Delta}$ và so sánh từng lượng thay đổi với $\sigma_1(\boldsymbol{\Delta})$.
    1. Bây giờ giả sử $\operatorname{rank}\boldsymbol{\Delta}\le k$. Chứng minh cho chuẩn Frobenius trong :numref:`subsec_mdl-eckart-young` đã áp dụng :eqref:`eq_mdl-weyl-singular` với $j = k+1$ cho ma trận có hạng tối đa $k$. Hãy áp dụng bước tương tự cho $\boldsymbol{\Delta}$ để thu được các bất đẳng thức đan xen $\sigma_{i+k}(\mathbf{W})\le\sigma_i(\mathbf{W}+\boldsymbol{\Delta})$ và $\sigma_{i+k}(\mathbf{W}+\boldsymbol{\Delta})\le\sigma_i(\mathbf{W})$. Dùng chúng để chỉ ra rằng hạng của $\mathbf{W}+\boldsymbol{\Delta}$ và $\mathbf{W}$ chênh nhau tối đa $k$, đồng thời có tối đa $k$ giá trị suy biến của $\mathbf{W}+\boldsymbol{\Delta}$ vượt quá $\sigma_1(\mathbf{W})$, bất kể $\sigma_1(\boldsymbol{\Delta})$ lớn đến đâu. Vì sao cận ở câu (a) không dẫn ra được các kết luận này?
   :exlabel:`ex_mdl-svd-low-rank-weyl-perturbation`

<!--en:e054d0e4-->
1. [code] **Quy tâm trong PCA và Fashion-MNIST.** Giả sử các hàng của $\mathbf{X}\in\mathbb{R}^{n\times d}$ là các điểm dữ liệu có hàng trung bình $\bar{\mathbf{x}}$ và ma trận hiệp phương sai $\mathbf{C}$ như trong phân tích thành phần chính ở :numref:`subsec_mdl-pca`.
    1. Hãy chỉ ra rằng $\tfrac1n\mathbf{X}^\top\mathbf{X} = \mathbf{C}+\bar{\mathbf{x}}\bar{\mathbf{x}}^\top$.
    1. Hãy sinh một đám mây điểm giống như trong :numref:`subsec_mdl-pca` (300 điểm có độ lệch chuẩn 3 và 0.8 dọc theo hai trục quay góc $\pi/5$) rồi tịnh tiến mọi điểm thêm một lượng $c\,(1,-1)/\sqrt2$ với $c\in\{0, 1, 3, 10, 30\}$. Với mỗi $c$, hãy tính vector suy biến phải hàng đầu của dữ liệu *chưa quy tâm*, góc của nó so với trục chính $(\cos\frac\pi5, \sin\frac\pi5)$ và tỷ số $\sigma_1^2/\sum_i\sigma_i^2$.
    1. Hãy dùng câu (a) để dự đoán, từ các trị riêng của $\mathbf{C}$, độ dịch mà tại đó vector suy biến hàng đầu xoay khỏi trục chính để hướng về vector trung bình.
    1. Hãy dùng lại câu (a) để xấp xỉ tỷ số $\sigma_1^2/\sum_i\sigma_i^2$ khi $c$ lớn và tìm giới hạn của nó khi $c\to\infty$. Tại $c = 10$, tỷ số này khá gần với tỷ lệ phương sai giải thích được trên dữ liệu đã quy tâm. Sự trùng hợp ấy phản ánh bản chất dữ liệu hay bắt nguồn từ độ dịch đã chọn?
    1. Hãy tải các ảnh kiểm tra thuộc hai lớp áo phông và quần dài của Fashion-MNIST qua `d2l.FashionMNIST` giống như trong :numref:`sec_mdl-geometry-linear-algebraic-ops`, trải phẳng chúng thành các vector độ dài 784, quy tâm dữ liệu và tính hai vector suy biến phải hàng đầu. Hãy vẽ hai lớp trên mặt phẳng của hai thành phần chính đầu tiên. Hai phương này nắm giữ bao nhiêu phần phương sai? Hãy tính góc giữa $\mathbf{v}_1$ và hiệu hai trung bình lớp $\bar{\mathbf{x}}_{\text{trouser}}-\bar{\mathbf{x}}_{\text{t-shirt}}$, đồng thời giải thích vì sao hai phương này gần nhau nhưng không trùng nhau. Cuối cùng, hãy khôi phục một ảnh áo phông từ 5, 20 và 50 thành phần đầu tiên và báo cáo sai số tương đối của từng trường hợp.
   :exlabel:`ex_mdl-svd-low-rank-centering-pca`

<!--en:81a78a47-->
1. [code] **Giới hạn phi điều chuẩn ridge và hạ gradient.** Một mô hình tuyến tính quá tham số có nhiều tham số hơn số phương trình, nên bài toán bình phương tối thiểu có vô số điểm cực tiểu. Câu (a) đúng cho mọi kích thước và hạng; câu (b) và câu (c) xét $\mathbf{A}\in\mathbb{R}^{m\times n}$ với $m < n$.
    1. Hãy dùng dạng bộ lọc :eqref:`eq_mdl-ridge-filter` để chỉ ra rằng $(\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I})^{-1}\mathbf{A}^\top\to\mathbf{A}^{+}$ khi $\lambda\to0^{+}$ đối với ma trận $\mathbf{A}$ có kích thước và hạng tùy ý. Vì sao $(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top$ không tồn tại khi $m<n$?
    1. Hạ gradient trên $\tfrac12\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2$ với cỡ bước $0 < \eta < 2/\sigma_1^2$ cập nhật $\mathbf{x}_{t+1} = \mathbf{x}_t-\eta\,\mathbf{A}^\top(\mathbf{A}\mathbf{x}_t-\mathbf{b})$. Hãy chỉ ra rằng $\mathbf{x}_t-\mathbf{x}_0$ luôn nằm trong không gian hàng của $\mathbf{A}$ và $\mathbf{x}_t$ hội tụ về $\mathbf{A}^{+}\mathbf{b}+(\mathbf{I}-\mathbf{A}^{+}\mathbf{A})\mathbf{x}_0$. Khởi tạo $\mathbf{x}_0 = \mathbf{0}$ chọn ra nghiệm nào?
    1. Hãy kiểm tra câu (a) và câu (b) trên một ma trận Gauss $\mathbf{A}$ cỡ $20\times50$ và vector Gauss $\mathbf{b}$: chạy hạ gradient từ $\mathbf{x}_0 = \mathbf{0}$ và từ một $\mathbf{x}_0$ ngẫu nhiên, rồi so sánh cả hai giới hạn cùng chuẩn của chúng với $\mathbf{A}^{+}\mathbf{b}$.
   :exlabel:`ex_mdl-svd-low-rank-ridgeless-gradient-descent`

<!--en:e3255a09-->
1. [code] **Vùng hút Newton–Schulz.** Phép lặp Newton–Schulz $\mathbf{X}\leftarrow\tfrac12(3\mathbf{X}-\mathbf{X}\mathbf{X}^\top\mathbf{X})$ trong :numref:`subsec_mdl-orthogonalized-updates` xuất phát từ $\mathbf{X} = \mathbf{M}/\|\mathbf{M}\|_F$.
    1. Cho $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ là một SVD mảnh. Hãy chỉ ra trực tiếp, không dùng :eqref:`eq_mdl-odd-polynomial`, rằng một bước lặp sinh ra $\mathbf{U}\,p(\boldsymbol{\Sigma})\,\mathbf{V}^\top$ với $p(\sigma) = \tfrac12(3\sigma-\sigma^3)$ tác động lên từng phần tử trên đường chéo.
    1. Hãy chỉ ra rằng $(0,\sqrt3)$ là vùng hút trực tiếp của 1: $p$ ánh xạ khoảng này vào $(0, 1]$, và dãy lặp $p(p(\cdots p(\sigma_0)))$ hội tụ về 1 với mọi $\sigma_0\in(0,\sqrt3)$. Hãy chỉ ra rằng một số giá trị khởi tạo nằm ngoài $\sqrt3$ vẫn tiến về 1 (thử $2.15$) trong khi một số giá trị khác thì không (thử 2). Hãy khai triển $p(1-e)$ theo lũy thừa của $e$. Khoảng cách tới 1 co lại nhanh đến mức nào một khi nó đã nhỏ?
    1. Với ma trận Gauss $\mathbf{M}$ cỡ $6\times4$, hãy đếm số bước lặp cho tới khi $\|\mathbf{X}-\mathbf{U}\mathbf{V}^\top\|_F < 10^{-6}$ khi khởi tạo từ $\mathbf{M}/c$ với $c = \|\mathbf{M}\|_F$ và với $c = \sigma_1(\mathbf{M})$. So sánh hai số đếm với $\log_{3/2}(1/s_{\min})+4$, trong đó $s_{\min}$ là giá trị suy biến nhỏ nhất sau khi chia tỷ lệ. Vì sao Muon chia cho $\|\mathbf{M}\|_F$ dù chia cho $\sigma_1(\mathbf{M})$ tiết kiệm được một bước?
    1. Hãy bắt đầu phép lặp từ $\mathbf{M}/c$ với $c = \sigma_1(\mathbf{M})/2$ và với $c = \sigma_1(\mathbf{M})/2.5$. Dãy lặp hội tụ về đâu trong từng trường hợp? Hãy giải thích cả hai kết quả dựa vào đa thức $p$ ở câu (b).
   :exlabel:`ex_mdl-svd-low-rank-newton-schulz-basin`

<!--en:62944835-->
1. [code] **Nhân tử cực và bài toán Procrustes.** ● Phân rã cực :eqref:`eq_mdl-polar` biểu diễn một ma trận vuông thành $\mathbf{A} = \mathbf{Q}\mathbf{P}$ với $\mathbf{Q}$ trực giao và $\mathbf{P}$ đối xứng bán xác định dương.
    1. Hãy chỉ ra rằng $\mathbf{P} = (\mathbf{A}^\top\mathbf{A})^{1/2}$ được xác định duy nhất theo $\mathbf{A}$, và $\mathbf{Q}$ cũng được xác định duy nhất theo $\mathbf{A}$ khi $\mathbf{A}$ khả nghịch. Hãy nêu hai phân rã cực khác nhau của $\operatorname{diag}(1, 0)$.
    1. Hãy chỉ ra rằng $\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$ là một ma trận trực giao gần $\mathbf{A}$ nhất theo chuẩn Frobenius. Quy bài toán về việc cực đại hóa $\operatorname{tr}(\mathbf{R}^\top\mathbf{A})$ trên các ma trận trực giao $\mathbf{R}$.
    1. Hai không gian embedding sai khác nhau một phép quay có thể được căn chỉnh từ các điểm ghép cặp $\mathbf{X},\mathbf{Y}\in\mathbb{R}^{d\times N}$ bằng cách cực tiểu hóa $\|\mathbf{R}\mathbf{X}-\mathbf{Y}\|_F$ trên ma trận trực giao $\mathbf{R}$. Hãy dùng câu (b) để chỉ ra rằng nghiệm cực tiểu chính là nhân tử cực của $\mathbf{Y}\mathbf{X}^\top$. Kiểm nghiệm kết quả với $d = 50$, $N = 1000$, ma trận trực giao ngẫu nhiên $\mathbf{R}$ (nhân tử $\mathbf{Q}$ trong phân rã QR của một ma trận Gauss), ma trận Gauss $\mathbf{X}$ và $\mathbf{Y} = \mathbf{R}\mathbf{X}+\mathbf{E}$, trong đó $\mathbf{E}$ có các phần tử độc lập cùng phân phối $\mathcal{N}(0, s^2)$ ứng với $s\in\{0, 0.1, 1, 3\}$. Hãy so sánh $\|\hat{\mathbf{R}}-\mathbf{R}\|_F/\sqrt d$ của ước lượng này với ước lượng bình phương tối thiểu không ràng buộc $\mathbf{Y}\mathbf{X}^{+}$.
   :exlabel:`ex_mdl-svd-low-rank-polar-procrustes`

<!--en:e4bbc2a2-->
1. [code] **Bộ tìm miền giá trị ngẫu nhiên hóa.** ● SVD ngẫu nhiên hóa trong :numref:`subsec_mdl-spectrum-control` nhân $\mathbf{A}$ với ma trận Gauss $\boldsymbol\Omega\in\mathbb{R}^{n\times(k+p)}$, trực chuẩn hóa $\mathbf{Y} = \mathbf{A}\boldsymbol\Omega$ thành $\mathbf{Q}$, rồi cắt cụt SVD của $\mathbf{Q}^\top\mathbf{A}$ về hạng $k$.
    1. Hãy lập trình thuật toán này. Xây dựng $\mathbf{A}\in\mathbb{R}^{1000\times500}$ dưới dạng $\mathbf{U}\operatorname{diag}(\sigma_1,\ldots,\sigma_{500})\mathbf{V}^\top$ với $\mathbf{U}$ và $\mathbf{V}$ trực chuẩn ngẫu nhiên, một lần với phổ suy giảm nhanh $\sigma_i = e^{-i/5}$ và một lần với phổ suy giảm chậm $\sigma_i = 1/i$. Với $k = 20$ và $p\in\{0, 5, 10\}$, hãy chia sai số chuẩn phổ của kết quả hạng $k$ cho $\sigma_{k+1}$, tức giá trị cực tiểu trong :eqref:`eq_mdl-eckart-young`, rồi lấy trung bình qua 10 lần sinh $\boldsymbol\Omega$. Vì sao riêng việc lấy dư mẫu đã đủ tốt cho phổ này nhưng lại chưa đủ cho phổ kia?
    1. Hãy thay $\mathbf{Y}$ bằng $(\mathbf{A}\mathbf{A}^\top)^q\mathbf{A}\boldsymbol\Omega$ với $q\in\{1, 2\}$. Các tỷ số sai số thay đổi thế nào trên từng phổ? Hãy giải thích tác động của $q$ thông qua các giá trị suy biến của $(\mathbf{A}\mathbf{A}^\top)^q\mathbf{A}$. Mỗi biến thể tốn bao nhiêu phép nhân với $\mathbf{A}$ hoặc $\mathbf{A}^\top$?
   :exlabel:`ex_mdl-svd-low-rank-randomized-range-finder`

<!--en:0cd07d81-->
1. [code] **Ngưỡng cắt cứng tối ưu.** ●● Ngưỡng $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}$ của :citet:`Gavish.Donoho.2014` bắt nguồn từ hành vi của một thành phần tín hiệu đơn lẻ. Giả sử $\mathbf{A} = \theta\,\mathbf{u}\mathbf{v}^\top+\mathbf{N}$ có kích thước $n\times n$, với hai vector đơn vị $\mathbf{u},\mathbf{v}$, $\theta > 0$ và ma trận $\mathbf{N}$ gồm các phần tử Gauss độc lập cùng phân phối $\mathcal{N}(0, \sigma_{\text{noise}}^2)$. Đặt $x = \theta/(\sqrt n\,\sigma_{\text{noise}})$ và gọi $(\sigma_1, \hat{\mathbf{u}}, \hat{\mathbf{v}})$ là bộ ba suy biến hàng đầu của $\mathbf{A}$, với dấu của cặp vector được chọn sao cho $\mathbf{u}^\top\hat{\mathbf{u}}\ge0$. Khi $n\to\infty$, :citet:`Benaych-Georges.Nadakuditi.2012` chứng minh rằng $\sigma_1$ tiến về biên phổ nhiễu $2\sqrt n\,\sigma_{\text{noise}}$ và các vector suy biến trở nên trực giao với $\mathbf{u}$ cùng $\mathbf{v}$ khi $x\le1$, còn khi $x > 1$ thì

   $$\frac{\sigma_1}{\sqrt n\,\sigma_{\text{noise}}}\to x+\frac1x,\qquad
   (\mathbf{u}^\top\hat{\mathbf{u}})^2\to1-\frac1{x^2},\qquad
   (\mathbf{v}^\top\hat{\mathbf{v}})^2\to1-\frac1{x^2}.$$

   Chuyển pha tại $x = 1$ chính là phiên bản giá trị suy biến đối ứng với chuyển pha trị riêng tại $\beta = \sqrt c$ trong bài tập :exref:`ex_mdl-eigendecomposition-spiked-covariance` của :numref:`sec_mdl-eigendecompositions`.

    1. Hai ước lượng cho tín hiệu $\theta\,\mathbf{u}\mathbf{v}^\top$ là phép cắt cụt hạng một $\sigma_1\hat{\mathbf{u}}\hat{\mathbf{v}}^\top$ và ma trận không. Hãy biểu diễn bình phương sai số chuẩn Frobenius của mỗi ước lượng theo $\theta$, $\sigma_1$, $\mathbf{u}^\top\hat{\mathbf{u}}$ và $\mathbf{v}^\top\hat{\mathbf{v}}$.
    1. Hãy dùng các giới hạn trên để chỉ ra rằng phép cắt cụt hạng một có sai số tiệm cận nhỏ hơn đúng khi $x > \sqrt3$, và giá trị suy biến tại $x = \sqrt3$ bằng $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}$. Những cường độ tín hiệu nào sinh ra giá trị suy biến nằm cao hơn biên nhiễu nhưng vẫn nên bị loại bỏ?
    1. Hãy kiểm tra câu (a) và câu (b) với $n = 500$ và $\sigma_{\text{noise}} = 1/\sqrt n$, tại $x\in\{0.5, 1.2, 1.5, \sqrt3, 2, 3\}$ với 10 lần sinh ngẫu nhiên cho mỗi giá trị: đối chiếu $\sigma_1$, bình phương cosin góc và cả hai sai số với giá trị giới hạn lý thuyết của chúng.
   :exlabel:`ex_mdl-svd-low-rank-optimal-hard-threshold`

<!--en:a4371b20-->
[Thảo luận](https://d2l.discourse.group/t/36826)

<!--en:534fc39e-->
Phân tích giá trị suy biến và xấp xỉ hạng thấp<br>**hai cơ sở trực chuẩn · bốn không gian con · Eckart–Young và PCA · nghịch đảo giả và tính điều kiện · LoRA và Muon**

<!--en:6349d81d-->
::: {.slide title="Vì sao một cơ sở duy nhất là chưa đủ cho học sâu"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:c1455a7b-->
- **Các tầng chữ nhật và bảng dữ liệu:** Ma trận trọng số $\mathbf{W} \in \mathbb{R}^{m \times n}$ và bảng dữ liệu $\mathbf{X} \in \mathbb{R}^{n \times d}$ không vuông, nên trị riêng không tồn tại.

<!--en:6cda47d3-->
- **Hai cơ sở trực chuẩn ($\mathbf{V}$ và $\mathbf{U}$):** Ghép cặp cơ sở đầu vào $\mathbf{V}$ với cơ sở đầu ra $\mathbf{U}$ biến *mọi* ma trận thành các phép kéo giãn không âm $\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$.

<!--en:e9c0303f-->
- **Nén hạng thấp:** Giữ lại $k = 20$ thành phần hạng 1 của bức ảnh mèo cỡ $400 \times 500$ chỉ dùng $9\%$ dung lượng lưu trữ với $8\%$ sai số tương đối.

<!--en:5b7ae00f-->
::: {.slide title="SVD: quay, kéo giãn dọc các trục rồi quay"}

<!--en:c638361f-->
[Phép phân tích nhân tử]{.kicker}

<!--en:5c02b670-->
- **Định lý ($\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$):** Mọi ma trận thực cỡ $m \times n$ đều phân tích được thành ma trận trực giao $\mathbf{U} \in \mathbb{R}^{m \times m}$ (các vector suy biến trái $\mathbf{u}_i$), ma trận đường chéo $\boldsymbol{\Sigma} \in \mathbb{R}^{m \times n}$ với $\sigma_1 \ge \sigma_2 \ge \cdots \ge 0$ và ma trận trực giao $\mathbf{V} \in \mathbb{R}^{n \times n}$ (các vector suy biến phải $\mathbf{v}_i$).

<!--en:ef55f139-->
- **Tác động theo hướng ($\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$):** Đọc $\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top\mathbf{x}$ từ phải sang trái sẽ quay hệ cơ sở đầu vào $\{\mathbf{v}_i\}$ trùng lên các trục tọa độ (qua $\mathbf{V}^\top$), kéo giãn trục thứ $i$ theo hệ số $\sigma_i$ (qua $\boldsymbol{\Sigma}$) rồi quay sang hệ cơ sở đầu ra $\{\mathbf{u}_i\}$ (qua $\mathbf{U}$).

<!--en:2721299c-->
::: {.slide title="Dạng đầy đủ, mảnh, gọn và tổng nhị nguyên của SVD"}

<!--en:c5c8a7c2-->
[Các biểu diễn SVD]{.kicker}

<!--en:0279e1f4-->
- **SVD đầy đủ so với SVD mảnh:** SVD đầy đủ giữ hai ma trận trực giao vuông $\mathbf{U}_{m\times m}, \mathbf{V}_{n\times n}$; SVD mảnh giữ $p = \min(m, n)$ cột (`full_matrices=False`).

<!--en:a8c3cac7-->
- **SVD gọn ($r = \operatorname{rank}\mathbf{A}$):** Chỉ giữ lại các hệ số kéo giãn dương $\sigma_1 \ge \cdots \ge \sigma_r > 0$.

<!--en:fb35f186-->
- **Tổng nhị nguyên:** $\mathbf{A} = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ sắp xếp các tích ngoài hạng 1 từ nặng nhất đến nhẹ nhất.

<!--en:33106fe2-->
::: {.slide title="Chứng minh sự tồn tại: áp dụng định lý phổ lên AᵀA"}

<!--en:04d85825-->
[Vì sao SVD luôn tồn tại]{.kicker}

<!--en:1fbc43da-->
- **1. Chéo hóa ma trận Gram bán xác định dương $\mathbf{A}^\top\mathbf{A}$:** Các vector riêng trực chuẩn $\mathbf{v}_1, \ldots, \mathbf{v}_n$ có các trị riêng $\lambda_1 \ge \cdots \ge \lambda_n \ge 0$.

<!--en:0a5b5b14-->
- **2. Đẩy qua ánh xạ ($\sigma_i = \sqrt{\lambda_i}$):** Với $i \le r$, đặt $\mathbf{u}_i = \mathbf{A}\mathbf{v}_i/\sigma_i$; với $i > r$, $\|\mathbf{A}\mathbf{v}_i\|^2 = 0 \implies \mathbf{A}\mathbf{v}_i = \mathbf{0}$.

<!--en:3ebde1a3-->
- **3. Tự động trực chuẩn:** $\mathbf{u}_i^\top\mathbf{u}_j = \frac{\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}\mathbf{v}_j}{\sigma_i\sigma_j} = \delta_{ij}$.

<!--en:ac5ce1c0-->
::: {.slide title="Ví dụ giải chi tiết: SVD của phép trượt khiếm khuyết T"}

<!--en:3edeee5b-->
[Tính SVD bằng tay và bằng máy]{.kicker}

<!--en:1d57f2ef-->
- **Độ kéo giãn theo tỷ lệ vàng:** Với $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$, ma trận $\mathbf{T}^\top\mathbf{T} = \left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)$ có $\operatorname{tr} = 3, \det = 1$ và các trị riêng $\lambda = (3 \pm \sqrt{5})/2 = \varphi^2, \varphi^{-2}$ trong đó $\varphi = (1+\sqrt{5})/2 \approx 1.618$, suy ra $\sigma_1 = \varphi \approx 1.618$ và $\sigma_2 = 1/\varphi \approx 0.618$.

<!--en:ae7a0261-->
- **Góc đầu vào và đầu ra:** Giải $(\mathbf{T}^\top\mathbf{T} - \varphi^2\mathbf{I})\mathbf{v}_1 = \mathbf{0}$ thu được $\mathbf{v}_1 \propto (1, \varphi)$ ở góc $58.3^\circ$ và $\mathbf{u}_1 = \mathbf{T}\mathbf{v}_1/\varphi \propto (\varphi, 1)$ ở góc $31.7^\circ$, do đó $\mathbf{T} = \mathbf{R}_{31.7^\circ}\operatorname{diag}(\varphi, 1/\varphi)\mathbf{R}_{58.3^\circ}^\top$:

<!--en:23abfc76-->
::: {.slide title="Ví dụ giải chi tiết: SVD của phép trượt khiếm khuyết T (tiếp)"}

<!--en:3edeee5b-2-->
[Tính SVD bằng tay và bằng máy]{.kicker}

<!--en:5f55c37e-->
::: {.slide title="Dựng SVD chữ nhật từ AᵀA bằng mã nguồn"}

<!--en:3edeee5b-3-->
[Tính SVD bằng tay và bằng máy]{.kicker}

<!--en:d138db82-->
Thực hiện quy trình trong phép chứng minh trên một ma trận cỡ $3 \times 2$ ($\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}10&6\\6&14\end{smallmatrix}\right)$, với $\lambda = 12 \pm \sqrt{40}$) tái tạo đúng kết quả của `np.linalg.svd` sai khác phép đổi dấu đồng thời $(\mathbf{u}_i, \mathbf{v}_i) \mapsto (-\mathbf{u}_i, -\mathbf{v}_i)$:

<!--en:43def4c0-->
**Vì sao các thư viện dùng song đường chéo hóa Golub–Kahan:** Dù $\mathbf{A}^\top\mathbf{A}$ giúp chứng minh sự tồn tại, việc nhân tạo ra $\mathbf{A}^\top\mathbf{A}$ trong số học dấu phẩy động làm bình phương số điều kiện thành $\kappa(\mathbf{A})^2$ và xóa mất các giá trị suy biến nhỏ. Các bộ giải SVD thực tế áp dụng các phép biến đổi trực giao trực tiếp lên $\mathbf{A}$.

<!--en:6786d638-->
::: {.slide title="Độ kéo giãn cực đại, các chuẩn và mối liên hệ với trị riêng"}

<!--en:1d0451bf-->
[Giá trị suy biến so với trị riêng]{.kicker}

<!--en:895624a0-->
- **Các chuẩn tính từ giá trị suy biến:** $\|\mathbf{A}\|_2 = \max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\| = \sigma_1$ (đạt được tại $\mathbf{v}_1$) và $\|\mathbf{A}\|_F^2 = \sum_{i=1}^r \sigma_i^2$.

<!--en:87b68b3b-->
- **Giá trị suy biến $\neq$ mô-đun trị riêng:** Ma trận xuyên suốt $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ có $|\lambda_{1,2}| = \sqrt{5} \approx 2.236$, trong khi $\sigma_1 \approx 3.618, \sigma_2 \approx 1.382$.

<!--en:8800d6ef-->
- **Đồng nhất thức thể tích:** $|\det\mathbf{A}| = \prod_i \sigma_i = \prod_i |\lambda_i| = 5$.

<!--en:e5633e34-->
::: {.slide title="Bốn không gian con cơ bản từ SVD"}

<!--en:8d124865-->
[Hình học không gian con]{.kicker}

<!--en:e24b019b-->
- **Hạng chính xác ($r = \#\{\sigma_i > 0\}$):** Các ma trận trực giao bảo toàn số chiều, nên $\operatorname{rank}\mathbf{A} = \operatorname{rank}\boldsymbol{\Sigma} = r$.

<!--en:65b49f33-->
- **Cơ sở trực chuẩn cho cả bốn không gian con:**
  - *Không gian hàng* $\operatorname{col}(\mathbf{A}^\top) = \operatorname{span}\{\mathbf{v}_1, \ldots, \mathbf{v}_r\} \subseteq \mathbb{R}^n$
  - *Không gian hạt nhân* $\ker(\mathbf{A}) = \operatorname{span}\{\mathbf{v}_{r+1}, \ldots, \mathbf{v}_n\} \subseteq \mathbb{R}^n$
  - *Không gian cột* $\operatorname{col}(\mathbf{A}) = \operatorname{span}\{\mathbf{u}_1, \ldots, \mathbf{u}_r\} \subseteq \mathbb{R}^m$
  - *Không gian hạt nhân trái* $\ker(\mathbf{A}^\top) = \operatorname{span}\{\mathbf{u}_{r+1}, \ldots, \mathbf{u}_m\} \subseteq \mathbb{R}^m$

<!--en:bcdaf05a-->
- **Song ánh trên không gian hàng:** $\mathbf{A}$ ánh xạ một–một $\mathbf{v}_i \mapsto \sigma_i\mathbf{u}_i$ (với $i \le r$) và ép $\ker\mathbf{A}$ về không.

<!--en:ab12972a-->
::: {.slide title="Hạng số và lấy ngưỡng trong dấu phẩy động"}

<!--en:af221f3a-->
[Hình học không gian con trong thực tế]{.kicker}

<!--en:32f43893-->
- **Số không tuyệt đối không đáng tin cậy:** Sai số làm tròn làm nhiễu các giá trị suy biến tối đa cỡ $\|\mathbf{E}\|_2 \sim \epsilon_{\text{mach}}\sigma_1$ (bất đẳng thức Weyl), nên một số không toán học thường hiện ra thành một số rất nhỏ quanh $10^{-15}\sigma_1$ và chỉ đôi khi mới bằng đúng $0$.

<!--en:bafa107f-->
- **Dung sai hạng tiêu chuẩn:** `np.linalg.matrix_rank` đếm các giá trị suy biến vượt quá $\text{tol} = \sigma_1 \max(m, n)\,\epsilon_{\text{mach}}$:

<!--en:0de1e335-->
::: {.slide title="SVD cắt cụt và định lý Eckart–Young"}

<!--en:b543f5a2-->
[Xấp xỉ hạng thấp tốt nhất]{.kicker}

<!--en:ffd7cb7c-->
- **SVD cắt cụt hạng $k$:** $\mathbf{A}_k = \sum_{i=1}^k \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ lưu $k(m + n + 1)$ con số thay vì $mn$.

<!--en:2abd922f-->
- **Định lý Eckart–Young–Mirsky:** $\mathbf{A}_k$ cực tiểu hóa $\|\mathbf{A} - \mathbf{B}\|$ trên mọi $\operatorname{rank}\mathbf{B} \le k$ theo cả chuẩn phổ ($\sigma_{k+1}$) lẫn chuẩn Frobenius ($\sqrt{\sum_{i>k}\sigma_i^2}$).

<!--en:ff4cebcb-->
- **Tính duy nhất:** Duy nhất theo chuẩn Frobenius bất cứ khi nào $\sigma_k > \sigma_{k+1}$.

<!--en:08e958b3-->
::: {.slide title="Chứng minh Eckart–Young bằng giao của hai không gian con"}

<!--en:446a2f57-->
[Chứng minh Eckart–Young]{.kicker}

<!--en:1c08f8b4-->
- **Đếm số chiều ($\dim\mathcal{K} + \dim\mathcal{V} > n$):** Mọi đối thủ $\mathbf{B}$ thỏa mãn $\operatorname{rank}\mathbf{B} \le k$ đều có không gian hạt nhân $\mathcal{K} = \ker\mathbf{B}$ với số chiều ít nhất $n - k$, trong khi $\mathcal{V} = \operatorname{span}\{\mathbf{v}_1, \ldots, \mathbf{v}_{k+1}\}$ có số chiều $k + 1$.

<!--en:8aa8500f-->
- **Phần giao không tầm thường:** Vì $(n - k) + (k + 1) = n + 1 > n$, giao $\mathcal{K} \cap \mathcal{V}$ chứa một vector đơn vị $\mathbf{x} = \sum_{i=1}^{k+1} c_i\mathbf{v}_i$ (với $\sum c_i^2 = 1$) sao cho $\mathbf{B}\mathbf{x} = \mathbf{0}$.

<!--en:af7cdcdc-->
- **Cận dưới:** Trên vector $\mathbf{x}$ này, $\mathbf{A}$ vẫn kéo giãn ít nhất theo hệ số $\sigma_{k+1}$:
  $$\|\mathbf{A} - \mathbf{B}\|_2^2 \ge \|\mathbf{A}\mathbf{x}\|^2 = \sum_{i=1}^{k+1} c_i^2\sigma_i^2 \ge \sigma_{k+1}^2$$

<!--en:d2fe36ab-->
::: {.slide title="Bất đẳng thức Weyl và chứng minh cho chuẩn Frobenius"}

<!--en:bbe6e269-->
[Nhiễu và cận Frobenius]{.kicker}

<!--en:c675117a-->
- **Bổ đề Weyl:** $\sigma_{i+j-1}(\mathbf{X} + \mathbf{Y}) \le \sigma_i(\mathbf{X}) + \sigma_j(\mathbf{Y})$ bằng cách so sánh $\mathbf{X} + \mathbf{Y}$ với tổng cắt cụt hạng $(i+j-2)$ là $\mathbf{X}_{i-1} + \mathbf{Y}_{j-1}$.

<!--en:301f86d1-->
- **Tính ổn định 1-Lipschitz ($j = 1$):** $|\sigma_i(\mathbf{A} + \mathbf{E}) - \sigma_i(\mathbf{A})| \le \|\mathbf{E}\|_2$.

<!--en:b02dc226-->
- **Chứng minh Frobenius ($j = k + 1$):** $\sigma_i(\mathbf{A} - \mathbf{B}) \ge \sigma_{k+i}(\mathbf{A}) \implies \|\mathbf{A} - \mathbf{B}\|_F^2 \ge \sum_{i>k}\sigma_i^2$.

<!--en:8325b921-->
::: {.slide title="Định lý Eckart–Young trên bức ảnh 400×500"}

<!--en:f4d7a406-->
[Nén hạng thấp]{.kicker}

<!--en:0401e6b4-->
- **Suy giảm theo luật lũy thừa ($\sigma_i \propto i^{-1.1}$):** Vì ảnh tự nhiên có các giá trị suy biến giảm rất nhanh, $k = 20$ dyad đã thu giữ $99.4\%$ năng lượng Frobenius ($8\%$ sai số tương đối) chỉ với $9\%$ số tham số, vượt trội gần $4\times$ so với phép chiếu lên 20 cột ảnh có chuẩn lớn nhất ($31\%$ sai số).

<!--en:ee83e44a-->
::: {.slide title="Tỷ số năng lượng, quy tâm dữ liệu và khử nhiễu bằng SVD"}

<!--en:ac2363f5-->
[Chọn hạng k]{.kicker}

<!--en:fc7bc863-->
- **Tỷ số năng lượng Frobenius:** Tỷ lệ tổng năng lượng bình phương giữ lại ở hạng $k$ quyết định trực tiếp sai số Frobenius tương đối:
  $$\text{Energy}(k) = \frac{\sum_{i \le k} \sigma_i^2}{\sum_{i=1}^r \sigma_i^2} = 1 - \frac{\|\mathbf{A} - \mathbf{A}_k\|_F^2}{\|\mathbf{A}\|_F^2}$$

<!--en:6bc9b36e-->
- **Sự lấn át của trung bình và khử nhiễu Gavish–Donoho:** Trên bức ảnh chưa quy tâm, $\sigma_1^2$ chiếm tới $89\%$ năng lượng chỉ riêng từ độ sáng trung bình; dưới nhiễu cộng $\mathbf{A} = \mathbf{B} + \mathbf{N}$ (độ lệch chuẩn $\sigma_{\text{noise}}$), phép cắt ngưỡng cứng tối ưu loại bỏ các giá trị suy biến thấp hơn $\tfrac{4}{\sqrt{3}}\sqrt{n}\,\sigma_{\text{noise}} \approx 2.309\sqrt{n}\,\sigma_{\text{noise}}$.

<!--en:e8285937-->
::: {.slide title="Tỷ số năng lượng, quy tâm dữ liệu và khử nhiễu bằng SVD (tiếp)"}

<!--en:ac2363f5-2-->
[Chọn hạng k]{.kicker}

<!--en:12883fff-->
::: {.slide title="Phân tích thành phần chính thông qua SVD đã quy tâm"}

<!--en:01a7963e-->
[Giảm chiều dữ liệu]{.kicker}

<!--en:71672a77-->
- **Quy tâm trước tiên ($\tilde{\mathbf{X}} = \mathbf{X} - \mathbf{1}\bar{\mathbf{x}}^\top$):** Phẳng affine $k$ chiều tối ưu luôn đi qua trung bình mẫu $\bar{\mathbf{x}}$, với ma trận hiệp phương sai $\mathbf{C} = \tfrac{1}{n}\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}} = \tfrac{1}{n}\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top$.

<!--en:870e8729-->
- **Phương sai cực đại = sai số cực tiểu:** Theo Rayleigh và Eckart–Young, các vector suy biến phải đứng đầu $\mathbf{v}_1, \ldots, \mathbf{v}_k$ của $\tilde{\mathbf{X}}$ đồng thời cực đại hóa phương sai chiếu ($\sigma_i^2/n$) và cực tiểu hóa sai số tái tạo:
  $$\tilde{\mathbf{X}}\mathbf{V}_k\mathbf{V}_k^\top = \mathbf{U}_k\boldsymbol{\Sigma}_k\mathbf{V}_k^\top = \tilde{\mathbf{X}}_k$$

<!--en:1ea42704-->
::: {.slide title="Phương sai PCA và sai số tái tạo trong mã nguồn"}

<!--en:653250e1-->
[PCA trong thực tế]{.kicker}

<!--en:e8327347-->
Trên đám mây 300 điểm quay góc $36^\circ$ có độ lệch chuẩn tổng thể bằng $3.0$ và $0.8$, phân rã SVD của dữ liệu đã quy tâm khôi phục trục chính và khớp trung bình bình phương sai số hạng 1 với $\sigma_2^2/n$:

<!--en:e463bb22-->
**Điều gì xảy ra nếu quên quy tâm?** Nếu không trừ đi `X.mean(0)`, vector $\mathbf{v}_1$ sẽ hướng từ gốc tọa độ về phía khối tâm $\bar{\mathbf{x}}$ của đám mây thay vì dọc theo trục có độ trải rộng lớn nhất.

<!--en:aa02b9ce-->
::: {.slide title="Nghịch đảo giả Moore–Penrose A⁺"}

<!--en:c3ab6d89-->
[Giải hệ phương trình tuyến tính]{.kicker}

<!--en:6941a537-->
- **Nghịch đảo các hệ số kéo giãn khác không:** Với mọi $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top \in \mathbb{R}^{m \times n}$, *nghịch đảo giả Moore–Penrose* $\mathbf{A}^+ \in \mathbb{R}^{n \times m}$ được định nghĩa là:
  $$\mathbf{A}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^\top$$
  trong đó $\boldsymbol{\Sigma}^+_{ii} = 1/\sigma_i$ khi $\sigma_i > 0$ và bằng $0$ trong trường hợp ngược lại.

<!--en:584dadfc-->
- **Bình phương tối thiểu chuẩn nhỏ nhất ($\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$):** Trong hệ tọa độ suy biến $\mathbf{y} = \mathbf{V}^\top\mathbf{x}$ và $\mathbf{c} = \mathbf{U}^\top\mathbf{b}$, ta có $\|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2 = \sum_{i \le r}(\sigma_i y_i - c_i)^2 + \sum_{i > r} c_i^2$.

<!--en:5a3a695e-->
- **Vai trò tách rời:** Đặt $y_i = c_i/\sigma_i$ (với $i \le r$) giúp cực tiểu hóa phần dư, trong khi đặt các tọa độ thuộc không gian hạt nhân $y_i = 0$ (với $i > r$) giúp cực tiểu hóa $\|\mathbf{x}\| = \|\mathbf{y}\|$.

<!--en:b89786e5-->
::: {.slide title="Hồi quy ridge dưới góc nhìn bộ lọc phổ"}

<!--en:e5951b8f-->
[Bình phương tối thiểu có điều chuẩn]{.kicker}

<!--en:88887837-->
- **Vì sao các giá trị suy biến nhỏ lại nguy hiểm:** Trong $\mathbf{A}^+\mathbf{b} = \sum_{i \le r} \frac{\mathbf{u}_i^\top\mathbf{b}}{\sigma_i}\mathbf{v}_i$, phép chia cho $\sigma_i$ rất nhỏ sẽ khuếch đại nhiễu đo đạc dọc theo $\mathbf{u}_i$ lên gấp $1/\sigma_i$ lần.

<!--en:dce07e2d-->
- **Hệ số lọc của hồi quy ridge so với SVD cắt cụt:** Hồi quy ridge $\min_{\mathbf{x}} \|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2 + \lambda\|\mathbf{x}\|^2$ (suy giảm trọng số) làm suy giảm trơn tru các hướng có $\sigma_i^2 \ll \lambda$ thay vì cắt cụt đột ngột:
  $$\mathbf{x}_\lambda = (\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})^{-1}\mathbf{A}^\top\mathbf{b} = \sum_{i=1}^r \underbrace{\frac{\sigma_i^2}{\sigma_i^2 + \lambda}}_{\text{ridge filter}} \frac{\mathbf{u}_i^\top\mathbf{b}}{\sigma_i}\,\mathbf{v}_i$$

<!--en:476fa6b8-->
::: {.slide title="Hồi quy ridge dưới góc nhìn bộ lọc phổ (tiếp)"}

<!--en:e5951b8f-2-->
[Bình phương tối thiểu có điều chuẩn]{.kicker}

<!--en:dd6280ee-->
::: {.slide title="Số điều kiện κ(A) = σ₁ / σᵣ"}

<!--en:7fee687a-->
[Độ nhạy và tính điều kiện]{.kicker}

<!--en:951dbff6-->
- **Tỷ số giữa hai mức kéo giãn cực trị:** $\kappa(\mathbf{A}) = \sigma_1/\sigma_r \ge 1$ ($\kappa = 1$ với ma trận trực giao $\mathbf{Q}$; $\kappa = \infty$ với ma trận suy biến).

<!--en:8952f9ff-->
- **Khuếch đại sai số tương đối:** Làm nhiễu hệ $\mathbf{A}\mathbf{x} = \mathbf{b}$ một lượng $\delta\mathbf{b}$ sẽ khuếch đại sai số tương đối của nghiệm tối đa $\kappa(\mathbf{A})$ lần: $\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|} \le \kappa(\mathbf{A})\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}$.

<!--en:334a9eb7-->
- **Bình phương qua ma trận Gram:** $\kappa(\mathbf{A}^\top\mathbf{A}) = (\sigma_1/\sigma_r)^2 = \kappa(\mathbf{A})^2$.

<!--en:532e26c1-->
::: {.slide title="Khuếch đại theo số điều kiện và các thung lũng hẹp"}

<!--en:8ac50f08-->
[Tính điều kiện trong mã nguồn và tối ưu hóa]{.kicker}

<!--en:1a3f826c-->
- **Hiện tượng dích dắc trong hạ gradient:** Trên hàm $\tfrac{1}{2}\|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2$, các tập mức có tỷ số trục $\kappa(\mathbf{A})$ trong khi ma trận Hesse $\mathbf{H} = \mathbf{A}^\top\mathbf{A}$ có số điều kiện $\kappa(\mathbf{A})^2$, khiến thuật toán hạ gradient nảy qua lại giữa hai vách thung lũng dốc.

<!--en:1a4f4500-->
::: {.slide title="LoRA: thích nghi hạng thấp cho trọng số tiền huấn luyện"}

<!--en:c282af95-->
[SVD trong học sâu hiện đại]{.kicker}

<!--en:66c5e62b-->
- **Nhánh rẽ hạng $k$ song song:** LoRA đóng băng ma trận trọng số tiền huấn luyện $\mathbf{W} \in \mathbb{R}^{m \times n}$ và học một lượng cập nhật hạng $k$ có dạng $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$ (với $\mathbf{B} \in \mathbb{R}^{m \times k}$ và $\mathbf{A} \in \mathbb{R}^{k \times n}$):
  $$\mathbf{h} = \mathbf{W}\mathbf{x} + \mathbf{B}\mathbf{A}\mathbf{x}$$

<!--en:d88c4699-->
- **Nén tham số gấp $256\times$:** Với một tầng Transformer cỡ $4096 \times 4096$ (gồm $16.8\text{M}$ trọng số), hạng $k = 8$ chỉ huấn luyện $k(m+n) = 65{,}536$ tham số ($0.39\%$) và gộp thẳng vào $\mathbf{W}$ mà không phát sinh chi phí suy luận.

<!--en:e7632779-->
- **Định lý Eckart–Young cho biết điều gì:** Mọi cập nhật đầy đủ $\Delta\mathbf{W}_{\text{full}}$ đều có thể được khớp trong phạm vi sai số $\sigma_{k+1}(\Delta\mathbf{W}_{\text{full}})$ bởi một bộ thích nghi hạng $k$; LoRA hoạt động hiệu quả khi *tồn tại một* cập nhật hạng thấp đạt mức mất mát thấp, đây là một phát hiện thực nghiệm chứ không phải hệ quả trực tiếp của định lý Eckart–Young.

<!--en:bb7116ae-->
::: {.slide title="Phân rã cực và vòng lặp Newton–Schulz của Muon"}

<!--en:3404bb3f-->
[Cập nhật ma trận trực giao hóa]{.kicker}

<!--en:848c8ee2-->
- **Nhân tử cực ($\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$):** Ma trận trực giao gần nhất (đưa mọi $\sigma_i \to 1$), được Muon sử dụng để cập nhật mọi hướng hoạt động ở cùng thang đo đơn vị.

<!--en:16ebe4d9-->
- **Vòng lặp nhân ma trận Newton–Schulz:** Lặp công thức $\mathbf{X}_{t+1} = \tfrac{1}{2}(3\mathbf{X}_t - \mathbf{X}_t\mathbf{X}_t^\top\mathbf{X}_t)$ xuất phát từ $\mathbf{M}/\|\mathbf{M}\|_F$ tương đương với áp dụng đa thức $p(\sigma) = \tfrac{1}{2}(3\sigma - \sigma^3) \to 1$.

<!--en:01874494-->
::: {.slide title="Phân rã cực và vòng lặp Newton–Schulz của Muon (tiếp)"}

<!--en:3404bb3f-2-->
[Cập nhật ma trận trực giao hóa]{.kicker}

<!--en:caa05cc5-->
::: {.slide title="Chuẩn hóa phổ và đo tốc độ suy giảm"}

<!--en:12a018c4-->
[Kiểm soát và kiểm định phổ suy biến]{.kicker}

<!--en:4324e5b6-->
- **Kiểm soát Lipschitz qua $\sigma_1 = \|\mathbf{W}\|_2$:** Vì $\|\mathbf{W}\mathbf{x} - \mathbf{W}\mathbf{x}'\| \le \sigma_1\|\mathbf{x} - \mathbf{x}'\|$, chuẩn hóa phổ chia $\mathbf{W}$ cho ước lượng của $\sigma_1$ được theo dõi bằng 1 bước lặp lũy thừa luân phiên ($\mathbf{u} \leftarrow \mathbf{W}\mathbf{v}$, $\mathbf{v} \leftarrow \mathbf{W}^\top\mathbf{u}$) ở mỗi lần cập nhật.

<!--en:0cf125e8-->
- **Hạng thấp phải được đo chứ không mặc định:** So sánh ma trận nhiễu Gauss cỡ $400 \times 500$ với bức ảnh chú mèo đã quy tâm cho thấy nén hạng thấp đòi hỏi phổ suy biến phải suy giảm nhanh:

<!--en:77589ef0-->
::: {.slide title="Kiểm tra khái niệm: SVD, Eckart–Young và số điều kiện"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:f2fddd7e-->
1. **Giá trị suy biến so với trị riêng:** Với $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ có các trị riêng $2 \pm i$ ($|\lambda| = \sqrt{5}$), các giá trị suy biến của nó có bằng $\sqrt{5}$ không? Hai giá trị $\sigma_1, \sigma_2$ liên hệ thế nào với $\det\mathbf{A} = 5$?

<!--en:e4ee50ac-->
2. **Số điều kiện của phép trượt:** Ma trận trượt $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ có các giá trị suy biến $\sigma_1 = \varphi$ và $\sigma_2 = 1/\varphi$ ($\varphi \approx 1.618$). Hãy tính $\kappa(\mathbf{T})$ và $\kappa(\mathbf{T}^\top\mathbf{T})$?

<!--en:56eaab30-->
3. **Nghịch đảo giả cho hệ dưới xác định:** Nghiệm $\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$ mà nghịch đảo giả trả về cho phương trình đơn lẻ $x_1 + x_2 = 2$ là gì, và vì sao?

<!--en:51647851-->
**Đáp án:**
**1.** Không: $\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$ có các trị riêng $\sigma_{1,2}^2 = (15 \pm 5\sqrt{5})/2$, cho $\sigma_1 \approx 3.618$ và $\sigma_2 \approx 1.382$; tích của chúng là $\sigma_1\sigma_2 = 5 = |\det\mathbf{A}| = |\lambda_1\lambda_2|$.
**2.** $\kappa(\mathbf{T}) = \sigma_1/\sigma_2 = \varphi / (1/\varphi) = \varphi^2 \approx 2.618$, và việc lập ma trận Gram bình phương số điều kiện lên $\kappa(\mathbf{T}^\top\mathbf{T}) = \varphi^4 \approx 6.854$.
**3.** $\hat{\mathbf{x}} = (1, 1)$, điểm duy nhất trên đường thẳng $x_1 + x_2 = 2$ nằm gần gốc tọa độ nhất (thành phần dọc theo vector không gian hạt nhân $(1, -1)$ bằng không).

<!--en:bdfd89ce-->
::: {.slide title="Tóm tắt: phân tích giá trị suy biến"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:90899ac6-->
| Khái niệm / công cụ | Biểu thức toán học | Tính chất cốt lõi và vai trò trong học sâu |

<!--en:7e10e6bb-->
| **SVD và tổng tích ngoài hạng một** | $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ | Tồn tại cho mọi ma trận cỡ $m \times n$; $\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$ với $\sigma_i = \sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$ |

<!--en:a31b6905-->
| **Bốn không gian con và chuẩn** | $r = \#\{\sigma_i > 0\}$, $\|\mathbf{A}\|_2 = \sigma_1$, $\|\mathbf{A}\|_F^2 = \sum \sigma_i^2$ | $\mathbf{v}_{1..r}$ sinh không gian hàng, $\mathbf{v}_{r+1..n}$ không gian hạt nhân, $\mathbf{u}_{1..r}$ không gian cột, $\mathbf{u}_{r+1..m}$ không gian hạt nhân trái |

<!--en:6dcfc3e0-->
| **Eckart–Young và PCA** | $\|\mathbf{A} - \mathbf{A}_k\|_2 = \sigma_{k+1}$, $\|\mathbf{A} - \mathbf{A}_k\|_F^2 = \sum_{i>k} \sigma_i^2$ | SVD cắt cụt $\mathbf{A}_k$ là xấp xỉ hạng $k$ tối ưu; trên dữ liệu đã quy tâm $\tilde{\mathbf{X}}_k$ cho kết quả PCA |

<!--en:46013541-->
| **Nghịch đảo giả và hồi quy ridge** | $\mathbf{A}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^\top$, bộ lọc $\frac{\sigma_i^2}{\sigma_i^2 + \lambda}$ | $\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$ là nghiệm bình phương tối thiểu có chuẩn nhỏ nhất; ridge kìm hãm nhiễu ứng với $\sigma_i$ nhỏ |

<!--en:507f86d3-->
| **Số điều kiện $\kappa(\mathbf{A})$** | $\kappa(\mathbf{A}) = \sigma_1/\sigma_r$, $\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|} \le \kappa\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}$ | Chặn độ khuếch đại sai số và độ dẹt thung lũng; $\kappa(\mathbf{A}^\top\mathbf{A}) = \kappa(\mathbf{A})^2$ |

<!--en:a15e9770-->
| **LoRA, Muon và Lipschitz** | $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$, $\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$, $\mathbf{W}/\sigma_1$ | LoRA nén bộ thích nghi; Newton–Schulz tính $\mathbf{U}\mathbf{V}^\top$ cho Muon; $\sigma_1$ chặn độ kéo giãn của tầng |
