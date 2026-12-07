<!--en:f389f79e-->
# Khối Transformer

<!--en:243267c5-->
Tự chú ý (:numref:`chap_attention`) trộn thông tin qua các vị trí trong chuỗi: đầu ra của mỗi token là trung bình có trọng số của các vector giá trị tại những vị trí mà nó chú ý tới. Tuy nhiên, nếu đứng riêng lẻ, một tầng chú ý chỉ áp dụng các phép chiếu tuyến tính ($W_Q, W_K, W_V, W_O$) xung quanh tổng có trọng số đó. Nếu thiếu tính phi tuyến theo từng vị trí, kết nối phần dư và phép chuẩn hóa, việc xếp chồng nhiều tầng chú ý không thể xây dựng được các đặc trưng phân cấp trên từng token hay lan truyền tín hiệu tin cậy qua hàng chục tầng.

<!--en:dd0fd990-->
**Khối Transformer** :cite:`Vaswani.Shazeer.Parmar.ea.2017` ghép cặp chú ý đa đầu với một **mạng truyền xuôi (FFN)** theo từng vị trí, bao mỗi tầng con bằng một **kết nối phần dư** cộng tính :cite:`He.Zhang.Ren.ea.2016`, đồng thời ổn định các giá trị kích hoạt nhờ **chuẩn hóa theo tầng** (:numref:`fig_transformer-block`). Ba nâng cấp thiết kế tạo nên sự khác biệt giữa các khối hiện đại và mô hình Transformer năm 2017 ban đầu:

<!--en:b735c7dc-->
1. **Vị trí chuẩn hóa:** Chuyển phép chuẩn hóa từ chính luồng phần dư (**chuẩn hóa sau**) sang đầu vào của mỗi tầng con (**chuẩn hóa trước**) giúp bảo toàn một đường đồng nhất không suy hao xuyên suốt chiều sâu.

<!--en:e85f95c2-->
2. **Dạng chuẩn hóa:** Thay `LayerNorm` trừ trung bình bằng chuẩn hóa căn trung bình bình phương (**`RMSNorm`**) cùng tùy chọn **chuẩn hóa truy vấn–khóa (`QK-Norm`)** trên từng đầu giúp chặn biên các giá trị kích hoạt và logit chú ý với chi phí băng thông bộ nhớ thấp hơn.

<!--en:9135e9ae-->
3. **Mạng truyền xuôi có cổng:** Thay MLP hai ma trận dùng ReLU/GELU ($d_{\textrm{ff}} = 4d$) bằng mạng có cổng **`SwiGLU`** ($d_{\textrm{ff}} \approx \frac{8}{3}d$) giúp nâng cao chất lượng biểu diễn ở cùng chính xác ngân sách $8d^2$ tham số và FLOP.

<!--en:36d515b2-->
## Thành phần của một khối Transformer

<!--en:4f960f94-->
Một khối Transformer vận hành trên một **luồng phần dư** dùng chung $\mathbf{X} \in \mathbb{R}^{B \times n \times d}$ (:numref:`sec_what-attention-computes`). Thay vì ghi đè lên $\mathbf{X}$, hai tầng con liên tiếp đọc từ luồng này, tính lượng cập nhật rồi cộng kết quả trở lại:

<!--en:dcd98a4b-->
- **Chú ý đa đầu (trộn token)** là nơi duy nhất các vị trí trong chuỗi tương tác với nhau: mỗi token truy vấn toàn chuỗi (:numref:`sec_multihead-attention`) và cộng vector ngữ cảnh thu được vào luồng của mình.

<!--en:76a8fffb-->
- **Mạng truyền xuôi theo từng vị trí (trộn kênh)** áp dụng cùng một MLP một cách độc lập lên từng vector token $\mathbf{x}_i \in \mathbb{R}^d$, biến đổi các đặc trưng đã được cơ chế chú ý tích lũy. Khoảng hai phần ba số tham số của một khối đặc nằm trong mạng FFN.

<!--en:dcf28fc1-->
Trong cách bố trí **chuẩn hóa trước** được các mô hình Transformer hiện đại sử dụng (:numref:`fig_transformer-block`), mỗi tầng con chuẩn hóa đầu vào của chính nó trước khi tính lượng cập nhật:

<!--en:dc8e315a-->
![Khối Transformer: cơ chế chú ý và mạng FFN theo từng vị trí đọc từ luồng phần dư rồi cộng kết quả trở lại. Bên trái là cách bố trí năm 2017: phép chuẩn hóa nằm ngay trên luồng chính, sau mỗi phép cộng. Bên phải là cách bố trí hiện đại: phép chuẩn hóa chuyển sang từng nhánh con, còn luồng chính chạy liền mạch từ đầu vào tới đầu ra.](../img/mdl-transformers-block-anatomy.svg)

<!--en:3e8d0762-->
## Chuẩn hóa

<!--en:b8348ffb-->
### Chuẩn hóa trước so với chuẩn hóa sau

<!--en:4e2ee620-->
Mô hình Transformer năm 2017 gốc :cite:`Vaswani.Shazeer.Parmar.ea.2017` và BERT :cite:`Devlin.Chang.Lee.ea.2018` sử dụng **chuẩn hóa sau**, đặt phép chuẩn hóa *ngay trên luồng phần dư* sau mỗi phép cộng:

<!--en:a76eb4ef-->
Vì sao các kiến trúc hiện đại lại chuyển từ :eqref:`eq_postln-block` sang :eqref:`eq_preln-block`? Ta có thể thấy rõ sự khác biệt ngay tại thời điểm khởi tạo mà chưa cần huấn luyện một bước nào, thông qua một khối tối giản `MiniBlock` với cờ `pre_norm` để chuyển đổi giữa hai cách bố trí:

<!--en:bc2135a5-->
### Lan truyền tín hiệu và sụp đổ token tại thời điểm khởi tạo

<!--en:11e790d5-->
Xét việc truyền một batch các vector token ngẫu nhiên có phương sai đơn vị $\mathbf{X}^{(0)} \in \mathbb{R}^{B \times n \times d}$ qua $L = 32$ khối vừa khởi tạo. Hàm `signal_stats` dưới đây sinh mới toàn bộ các ma trận trọng số của chồng khối theo khởi tạo Xavier như trong Transformer năm 2017, hoặc theo phân phối $\mathcal{N}(0, \textrm{std}^2)$ nếu truyền vào `std`. Tại mỗi khối $\ell \in \{1, \dots, L\}$, ta theo dõi ba đại lượng:

<!--en:bdc8c7f7-->
1. **Độ lệch chuẩn của luồng** trên toàn bộ các phần tử của $\mathbf{X}^{(\ell)}$;

<!--en:57f46e3e-->
2. **Độ trải token**, đo bằng độ lệch chuẩn qua $n$ vị trí chuỗi (đại lượng này triệt tiêu nếu cả $n$ token sụp đổ về cùng một vector); và

<!--en:50534d1d-->
3. **Chuẩn gradient truy vấn** $\|\partial \mathcal{L} / \partial W_q^{(\ell)}\|_F$ truyền ngược từ một hàm mất mát vô hướng đơn vị ở đỉnh chồng khối:

<!--en:c29f371c-->
Vì sao chuẩn hóa sau lại đánh mất sự đa dạng giữa các token theo chiều sâu? Hãy tách mỗi token thành phần chung mà mọi token đều chia sẻ và phần riêng của chính nó, $\mathbf{x}_i = \boldsymbol{\mu} + \boldsymbol{\delta}_i$, trong đó $\boldsymbol{\mu} = \frac{1}{n}\sum_j \mathbf{x}_j$ là trung bình trên $n$ vị trí (:numref:`fig_mdl-transformers-token-collapse`). Tại thời điểm khởi tạo, các trọng số chú ý gần như đồng đều, nên mọi token nhận lượng cập nhật gần giống hệt nhau $\mathbf{u} \approx \mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$: các độ lệch riêng triệt tiêu lẫn nhau khi lấy trung bình và chỉ còn phần trung bình chung được truyền đi. Mỗi phép chiếu trong hai phép chiếu trên nhân bình phương độ dài đầu vào của nó với $g^2 = d\sigma^2$, trong đó $\sigma^2$ là phương sai của một phần tử trọng số, và vector ngẫu nhiên $\mathbf{u}$ gần như trực giao với $\boldsymbol{\mu}$. Do đó năng lượng của phần chung tăng lên theo thừa số $1 + g^4$, trong khi các độ lệch riêng giữ nguyên. Phép chuẩn hóa ngay sau đó không thể khắc phục điều này: nó co tỷ lệ mọi token theo cùng một thừa số, qua đó khôi phục độ dài của luồng nhưng không khôi phục được tỷ lệ cân bằng giữa phần trung bình và các độ lệch riêng.

<!--en:9a6bb650-->
![Sụp đổ token trong một khối chuẩn hóa sau. Mỗi token tách thành trung bình chung $\boldsymbol{\mu}$ và độ lệch riêng $\boldsymbol{\delta}_i$. Chú ý gần đồng đều cộng cùng một lượng cập nhật $\mathbf{u} \approx \mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$ vào mọi token, nên chỉ phần trung bình lớn lên. Phép chuẩn hóa tiếp theo co mọi token theo cùng một hệ số, làm các độ lệch riêng bị thu nhỏ. Hình vẽ ứng với khởi tạo Xavier ($g = 1$), khi $\mathbf{u}$ dài ngang $\boldsymbol{\mu}$ và hệ số co là $1/\sqrt{2}$.](../img/mdl-transformers-token-collapse.svg)

<!--en:1e4e7366-->
Gọi $\rho = n\|\boldsymbol{\mu}\|^2 / \sum_i \|\boldsymbol{\delta}_i\|^2$ là tỷ số giữa năng lượng chung và năng lượng riêng của từng token. Mỗi khối nhân $\rho$ với $1 + g^4$. Độ trải token – tức tỷ phần chuẩn của luồng nằm ở các độ lệch riêng – bằng $s = (1 + \rho)^{-1/2}$, và $n$ token ngẫu nhiên độc lập khởi đầu tại $\rho_0 = 1/(n-1)$. Sau $k$ khối, ta kỳ vọng

<!--en:f7e9a4c4-->
Một khi phần trung bình chiếm ưu thế, độ trải co lại theo thừa số $1/\sqrt{1 + g^4}$ sau mỗi khối, tức bằng $1/\sqrt{2}$ dưới khởi tạo Xavier ($g = 1$). Lưu ý rằng mạng FFN không xuất hiện trong :eqref:`eq_collapse-rate`. Nó tác động riêng rẽ lên từng token và không phân biệt được phần trung bình với các độ lệch riêng, nên làm thay đổi tỷ số giữa chúng rất ít (Bài tập :exref:`ex_transformer-block-ffn-width-rounding`).

<!--en:6e39a545-->
Dưới chuẩn hóa trước (:eqref:`eq_preln-block`), luồng phần dư không bao giờ bị chia cho mẫu số chuẩn hóa: trải phẳng $L$ khối cho ra tổng trực tiếp $\mathbf{X}^{(L)} = \mathbf{X}^{(0)} + \sum_{\ell=1}^{2L} \mathbf{U}^{(\ell)}$. Vì $2L$ đầu ra tầng con độc lập cộng dồn phương sai vào luồng, giá trị RMS của luồng chuẩn hóa trước khi chưa co tỷ lệ sẽ tăng theo chiều sâu cỡ $\sqrt{1 + 2\ell\sigma^2}$ (để giữ tổng phương sai do cả $2L$ tầng con đóng góp ở mức $O(1)$ với mọi chiều sâu $L$, GPT-2 :cite:`Radford.Wu.Child.ea.2019` nhân độ lệch chuẩn khởi tạo của các phép chiếu đầu ra phần dư `W_o` và `W_2` ở mỗi khối với $1/\sqrt{2L}$, như ta sẽ lập trình trong :numref:`sec_gpt` và kiểm nghiệm ở Bài tập :exref:`ex_transformer-block-stream-variance`). Trong khi đó, với chuẩn hóa sau, BERT :cite:`Devlin.Chang.Lee.ea.2018` làm chậm tốc độ sụp đổ :eqref:`eq_collapse-rate` bằng cách khởi tạo mọi trọng số tuyến tính với độ lệch chuẩn nhỏ hơn là $\sigma = 0.02$ (nhờ vậy $g^2 \approx 0.10$ và $g^4 \approx 0.01$ tại $d = 256$). Hãy so sánh ba cấu hình này (`post-norm`, `pre-norm` và `post-norm, std 0.02`) qua 32 khối:

<!--en:66cc7b98-->
Ta vẽ độ trải token đo được qua các khối $k = 1, \ldots, 32$ bên cạnh đường dự đoán :eqref:`eq_collapse-rate` cho hai nhánh chuẩn hóa sau (đường chấm chấm, với $n = 64$):

<!--en:93166c88-->
Dưới chuẩn hóa sau dùng Xavier tiêu chuẩn (`post-norm`), độ trải token sụp đổ về gần không ($\sim 10^{-4}$) ở khối 32, bám sát dự đoán :eqref:`eq_collapse-rate`: mọi token trong chuỗi đều bị ép thành những vector gần như giống hệt nhau. Đường đo thực tế nằm hơi thấp hơn đường chấm chấm do phần đóng góp nhỏ của mạng FFN. Thu nhỏ độ lệch chuẩn khởi tạo của chuẩn hóa sau (`post-norm, std 0.02`) làm chậm mức co trên mỗi khối đủ để bảo toàn độ trải token qua 32 khối. Chuẩn hóa trước (`pre-norm`) cũng không hoàn toàn miễn nhiễm vì các tầng con chú ý của nó vẫn cộng thêm vào phần trung bình chung. Tuy nhiên, luồng của nó lớn dần theo chiều sâu nên mỗi lượng cập nhật có tỷ trọng nhỏ hơn lượng cập nhật trước đó, khiến độ trải suy giảm chậm: hơn một phần ba độ trải vẫn còn lại sau 32 khối ngay cả ở thang Xavier (trong khi đó RMS của luồng tăng theo $\sqrt{L}$ nếu không đi kèm quy tắc co tỷ lệ phép chiếu đầu ra $1/\sqrt{2L}$; Bài tập :exref:`ex_transformer-block-stream-variance`).

<!--en:f45fd701-->
### Gradient tại thời điểm khởi tạo

<!--en:f7555db1-->
Sụp đổ token là tính chất của lượt truyền xuôi, nhưng nó cũng quyết định những trọng số nào có thể học được. Ta vẽ chuẩn gradient $\|\partial \mathcal{L} / \partial W_q^{(\ell)}\|_F$ của phép chiếu truy vấn theo chỉ số khối $\ell \in \{1, \dots, 32\}$:

<!--en:32430eb0-->
Ở `post-norm`, gradient truy vấn lớn nhất tại khối 1 (khoảng $10^{-2}$) và tụt xuống còn khoảng $10^{-9}$ tại khối 32. Hiện tượng này ngược hẳn với sự tiêu biến gradient của một MLP sâu, nơi các tầng xa hàm mất mát nhất nhận được gradient nhỏ nhất. Gradient ở đây không bị thất thoát trên đường truyền ngược, mà bị mất bởi những gì các khối sâu nhìn thấy trên đường truyền xuôi: một khi các token đi vào một khối gần như trùng khít nhau, mọi khóa đều nhận cùng một điểm số và mọi giá trị đều giống nhau, nên dịch chuyển vector truy vấn không làm đầu ra thay đổi gì cả. Theo đó, gradient truy vấn co lại tỷ lệ với bình phương độ trải token – một thừa số vì điểm số chỉ khác nhau qua các độ lệch $\boldsymbol{\delta}_i$, và thừa số thứ hai vì các giá trị cũng vậy – kéo theo gradient khóa co lại cùng tốc độ. Các trọng số khác không bị ảnh hưởng: tại khối 32, gradient của `W_v` và `W_o` có cùng bậc độ lớn ở cả `post-norm` lẫn `pre-norm` (dòng cuối cùng in ra cho mỗi nhánh ở trên).

<!--en:8351bfcd-->
Ở `pre-norm`, số hạng đồng nhất $I$ trong $\partial \mathbf{X}^{(L)} / \partial \mathbf{X}^{(\ell)} = I + \cdots$ mang gradient từ hàm mất mát về mọi khối. Gradient truy vấn của nó cũng không hoàn toàn đồng đều: nó giảm đi khoảng 30 lần dọc chồng khối khi độ trải token suy giảm chậm. Nhưng nó vẫn giữ trên mức $10^{-3}$ ở nơi mà chuẩn hóa sau đánh mất hơn sáu bậc độ lớn. :citet:`xiong2020layer` phân tích một sự mất cân bằng khác của Transformer chuẩn hóa sau tại thời điểm khởi tạo – cụ thể là gradient quá lớn ở các tham số gần đầu ra – và chỉ ra rằng đây là lý do huấn luyện chuẩn hóa sau phụ thuộc vào giai đoạn khởi động tốc độ học trong khi chuẩn hóa trước có thể huấn luyện mà không cần nó.

<!--en:bb93ce31-->
### RMSNorm

<!--en:032a9029-->
LayerNorm tiêu chuẩn (:numref:`sec_batch_norm`) quy tâm mỗi vector token $\mathbf{x} \in \mathbb{R}^d$ theo trung bình $\mu = \frac{1}{d}\sum_j x_j$, co tỷ lệ theo độ lệch chuẩn, rồi áp dụng hệ số khuếch đại học được $\boldsymbol{\gamma}$ và hệ số điều chỉnh $\boldsymbol{\beta}$. :citet:`Zhang.Sennrich.2019` chỉ ra rằng bước quy tâm theo trung bình và hệ số điều chỉnh cộng tính đóng góp rất ít cho sự ổn định huấn luyện: điều cốt yếu là chuẩn hóa độ lớn căn trung bình bình phương. Lược bỏ $\mu$ và $\boldsymbol{\beta}$ ta thu được **RMSNorm**:

<!--en:d9879676-->
trong đó $\boldsymbol{\gamma} \in \mathbb{R}^d$ được khởi tạo bằng một và $\epsilon = 10^{-5}$. Vì RMSNorm chỉ tính một phép rút gọn trung bình bình phương duy nhất $\frac{1}{d}\sum_j x_j^2$ trên mỗi token thay vì cả trung bình lẫn phương sai, nó thực hiện ít lượt rút gọn bộ nhớ hơn mà vẫn đạt độ chính xác ngang với LayerNorm:

<!--en:cbbe1c47-->
### Chuẩn hóa truy vấn–khóa (QK-Norm)

<!--en:beb09a8e-->
Chuẩn hóa trước chuẩn hóa đầu vào $\mathbf{X}$ đi vào tầng con chú ý, nhưng bên trong cơ chế chú ý, các truy vấn $\mathbf{Q} = \textrm{Norm}(\mathbf{X})\mathbf{W}_q$ và khóa $\mathbf{K} = \textrm{Norm}(\mathbf{X})\mathbf{W}_k$ lại được nhân với các ma trận chiếu học được $\mathbf{W}_q, \mathbf{W}_k$. Nếu các giá trị kỳ dị của $\mathbf{W}_q$ và $\mathbf{W}_k$ lớn lên trong quá trình huấn luyện, các logit tích vô hướng có chuẩn hóa tỷ lệ $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ sẽ tăng bậc hai theo thang trọng số, đẩy hàm softmax vào trạng thái bão hòa one-hot nơi gradient của nó triệt tiêu :cite:`Henry.Dachapally.Pawar.ea.2020,Dehghani.Djolonga.Mustafa.ea.2023`.

<!--en:37339a69-->
**QK-Norm** áp dụng `RMSNorm` độ rộng $d_h$ theo từng đầu lên $\mathbf{Q}$ và $\mathbf{K}$ ngay trước khi tính điểm chú ý. Theo bất đẳng thức Cauchy–Schwarz, hai vector có RMS đơn vị có tích vô hướng bị chặn bởi $d_h$, nên logit đã co tỷ lệ $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ bị chặn về độ lớn bởi $\sqrt{d_h}$ (và có phương sai đơn vị đối với các hướng ngẫu nhiên) bất kể $\|\mathbf{W}_q\|$ và $\|\mathbf{W}_k\|$ tăng lớn đến đâu:

<!--en:3cc4f5fd-->
Khi $Q$ và $K$ được nhân tỷ lệ lên $\lambda = 4\times$ và $\lambda = 16\times$ mà không có QK-Norm, độ lệch chuẩn của logit tăng vọt theo hàm bậc hai ($\approx 16$ và $\approx 256$) và entropy softmax sụp đổ về gần không; khi áp dụng `rms_norm` lên $Q$ và $K$, độ trải logit cùng entropy chú ý hoàn toàn bất biến trước thang độ lớn của trọng số.

<!--en:ca6d3eb0-->
## Mạng truyền xuôi: từ GELU đến SwiGLU

<!--en:d639a04d-->
Mạng truyền xuôi của Transformer nguyên bản là một MLP hai tầng mở rộng độ rộng kênh từ $d$ lên $d_{\textrm{ff}} = 4d$, áp dụng hàm kích hoạt theo từng phần tử ($\textrm{ReLU}$ trong :citet:`Vaswani.Shazeer.Parmar.ea.2017`, $\textrm{GELU}$ trong GPT-2 và BERT), rồi chiếu ngược về $d$:

<!--en:b0fa6e7c-->
sử dụng $2 \cdot d \cdot 4d = 8d^2$ tham số trọng số.

<!--en:f916b73a-->
Theo :citet:`Dauphin.Fan.Auli.ea.2017` và :citet:`Shazeer.2020`, các mô hình Transformer hiện đại thay :eqref:`eq_ffn` bằng đơn vị tuyến tính có cổng **SwiGLU** không dùng hệ số điều chỉnh, lấy tích theo từng phần tử giữa phép chiếu cổng kích hoạt bằng $\textrm{SiLU}$ là $\mathbf{x}\mathbf{W}_g$ ($\textrm{SiLU}(z) = z \sigma(z)$) và phép chiếu tuyến tính nâng chiều $\mathbf{x}\mathbf{W}_1$ trước khi chiếu hạ chiều về lại $\mathbb{R}^d$ bằng $\mathbf{W}_2$:

<!--en:618dc43c-->
Vì `SwiGLU` dùng *ba* ma trận kích thước $d \times d_{\textrm{ff}}$ ($\mathbf{W}_g, \mathbf{W}_1$) và $d_{\textrm{ff}} \times d$ ($\mathbf{W}_2$), việc đặt $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$ cho $3 d d_{\textrm{ff}} \approx 8d^2$, khớp cả số lượng tham số lẫn số lượng FLOP với MLP GELU độ rộng $4d$:

<!--en:68a0e4ca-->
## Khối `TransformerBlock` khả cấu hình

<!--en:8df01549-->
Bây giờ ta lắp ráp `TransformerBlock` kết hợp vị trí chuẩn hóa trước hoặc chuẩn hóa sau (`pre_norm`), `RMSNorm` hoặc `LayerNorm` (`norm`), mạng FFN `SwiGLU` hoặc `GELU` (`act`), tùy chọn bật tắt hệ số điều chỉnh (`bias`), cùng các hook khả ghép nối `attn_factory` và `ffn_factory` (cho phép các mục tiếp theo lắp trực tiếp chú ý nhân quả RoPE ở :numref:`sec_gpt` hoặc các tầng hỗn hợp chuyên gia ở :numref:`sec_moe` mà không phải viết lại khối):

<!--en:bb6567af-->
### Đếm số tham số

<!--en:e774321e-->
So sánh khối hiện đại mặc định (`RMSNorm`, `SwiGLU`, `bias=False`) với các biến thể năm 2017/GPT-2 (`GELU`, `LayerNorm`, `bias=True`) tại $d = 256, H = 8$ xác nhận rằng mọi cấu hình đều chứa $\approx 12 d^2 = 786{,}432$ tham số ($4d^2$ ở chú ý và $8d^2$ ở FFN):

<!--en:30ac03ff-->
## Tóm tắt

<!--en:d646c5ec-->
Một **khối Transformer** tách bạch **trộn token** (chú ý đa đầu qua các vị trí trong chuỗi) khỏi **trộn kênh** (mạng truyền xuôi theo từng vị trí trên $d$ đặc trưng), rồi cộng cả hai lượng cập nhật vào một luồng phần dư dùng chung. **Chuẩn hóa trước** (:eqref:`eq_preln-block`) chỉ chuẩn hóa đầu vào của từng tầng con và giữ cho luồng phần dư là một đường đồng nhất không ngắt quãng, trong khi **chuẩn hóa sau** (:eqref:`eq_postln-block`) chuẩn hóa chính luồng phần dư; ở thang khởi tạo Xavier, một chồng khối chuẩn hóa sau sâu đánh mất sự khác biệt liên token nhanh theo hàm mũ (:eqref:`eq_collapse-rate`) và làm đói gradient truy vấn cũng như khóa ở các khối phía trên, trong khi việc nhân các phép chiếu đầu ra phần dư của mỗi khối (`W_o` và `W_2`) với $1/\sqrt{2L}$ giữ cho phương sai luồng chuẩn hóa trước ở mức $O(1)$ qua chiều sâu $L$ tùy ý. Các khối hiện đại kết hợp **RMSNorm** (:eqref:`eq_rmsnorm`) – vốn lược bỏ bước trừ trung bình và hệ số điều chỉnh cộng tính của LayerNorm – với **QK-Norm** theo từng đầu để chặn biên các logit chú ý nhờ bất đẳng thức Cauchy–Schwarz bất kể sự gia tăng độ lớn trọng số chiếu. Cuối cùng, **SwiGLU** (:eqref:`eq_swiglu`) thay mạng truyền xuôi hai ma trận độ rộng $4d$ bằng tích có cổng ba ma trận tại độ rộng $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$, khớp đúng ngân sách $8d^2$ tham số và FLOP của mạng FFN tiêu chuẩn.

<!--en:2294243a-->
## Bài tập

<!--en:ede77121-->
1. **Tính bất biến co tỷ lệ của RMSNorm và ma trận Jacobi của nó.** Xét $\mathbf{y} = \textrm{RMSNorm}(\mathbf{x})$ tác động như trong :eqref:`eq_rmsnorm` với $\epsilon = 0$ và $\boldsymbol{\gamma} = \mathbf{1}$.
   1. Hãy chứng minh rằng $\textrm{RMSNorm}(c\mathbf{x}) = \textrm{RMSNorm}(\mathbf{x})$ với mọi số vô hướng $c > 0$.
   2. Hãy lấy vi phân của $\mathbf{y} = \sqrt{d}\, \mathbf{x} / \|\mathbf{x}\|_2$ để chứng minh rằng ma trận Jacobi bằng $J(\mathbf{x}) = \frac{\sqrt{d}}{\|\mathbf{x}\|_2}\bigl(\mathbf{I} - \frac{\mathbf{x}\mathbf{x}^\top}{\|\mathbf{x}\|_2^2}\bigr)$, rồi kiểm tra $J(\mathbf{x})\mathbf{x} = \mathbf{0}$. Vì sao mọi nhiễu xuyên tâm song song với $\mathbf{x}$ đều phải nằm trong không gian hạt nhân của $J(\mathbf{x})$?

<!--en:c581ee64-->
2. **Luồng phần dư trải phẳng và đường đồng nhất của gradient.** Đánh số $2L$ tầng con của một chồng khối chuẩn hóa trước $L$ khối là $f_1, f_2, \dots, f_{2L}$, trong đó chỉ số lẻ là tầng con chú ý và chỉ số chẵn là tầng con FFN.
   1. Hãy trải phẳng :eqref:`eq_preln-block` để biểu diễn tường minh $\mathbf{X}^{(L)}$ dưới dạng $\mathbf{X}^{(0)} + \sum_{m=1}^{2L} f_m(\textrm{Norm}(\mathbf{X}^{(m-1)/2}))$.
   2. Hãy áp dụng quy tắc dây chuyền để viết $\partial \mathbf{X}^{(L)} / \partial \mathbf{X}^{(0)}$ thành tích của $2L$ ma trận Jacobi, khai triển các số hạng bậc đầu, rồi đối chiếu số hạng đồng nhất $\mathbf{I}$ thu được với tích trong chuẩn hóa sau nơi mọi nhân tử đều bị nhân trái bởi $J_{\textrm{Norm}}$.

<!--en:a9c38797-->
3. **QK-Norm bên trong `TransformerBlock`.** Hãy viết một `attn_factory` bọc quanh `d2l.MultiHeadAttention` và áp dụng RMSNorm có độ rộng `d // h` lên truy vấn cùng khóa theo từng đầu trước khi tính điểm chú ý. Hãy kiểm chứng trên một chồng 16 khối với trọng số chiếu được nhân lên $4\times$ (hoặc $16\times$) rằng entropy chú ý vẫn được chặn cách xa không.

<!--en:9cad4238-->
4. **Ngân sách phương sai luồng theo chiều sâu.** Trong cách bố trí chuẩn hóa trước, mỗi tầng con cộng thêm một lượng cập nhật vào luồng phần dư. Hãy sửa `signal_stats` sao cho `W_o` và `W_2` được rút ngẫu nhiên với độ lệch chuẩn $0.02/\sqrt{2L}$ còn mọi ma trận khác có độ lệch chuẩn $0.02$, rồi so sánh với trường hợp tất cả ma trận đều có độ lệch chuẩn $0.02$ với $L \in \{8, 16, 32, 64\}$. Hãy kiểm chứng rằng RMS cuối cùng của luồng tăng theo $L$ khi không co tỷ lệ nhưng duy trì quanh một hằng số dưới quy tắc $1/\sqrt{2L}$.
   :exlabel:`ex_transformer-block-stream-variance`

<!--en:b6f90639-->
5. **Tốc độ sụp đổ token.** Công thức dự đoán :eqref:`eq_collapse-rate` không chứa thừa số nào của FFN dựa trên lập luận rằng chỉ tầng con chú ý mới trộn thông tin giữa các token còn FFN tác động độc lập theo từng vị trí.
   1. Hãy sửa `MiniBlock` để bỏ qua tầng con chú ý ($\mathbf{H} = \textrm{Norm}(\mathbf{X})$) và chỉ chạy FFN chuẩn hóa sau, rồi chạy lại `signal_stats(pre_norm=False)` (hãy xóa các dòng tính gradient của nó vì không còn trọng số chú ý nào được sử dụng nữa). Sau 32 khối còn lại bao nhiêu độ trải token?
   2. Bây giờ hãy bỏ qua FFN và chỉ giữ tầng con chú ý. Độ trải đo được sát với :eqref:`eq_collapse-rate` đến mức nào tại $k = 8, 16, 32$?
   3. Chồng chỉ gồm FFN vẫn co lại đôi chút. Tính chất nào của hàm GELU cho phép một mạng theo từng vị trí cộng thêm một vector nhỏ mà mọi token cùng chia sẻ?
   :exlabel:`ex_transformer-block-ffn-width-rounding`

<!--en:3cce5cba-->
[Thảo luận](https://d2l.discourse.group/t/36774)

<!--en:26de144d-->
Khối Transformer: chuẩn hóa trước, SwiGLU và lan truyền tín hiệu<br>**luồng phần dư · chuẩn hóa trước và chuẩn hóa sau · sụp đổ token · RMSNorm và QK-Norm · SwiGLU · kiểm kê 12d²**

<!--en:ddf34141-->
::: {.slide title="Vì sao chỉ xếp chồng các tầng chú ý sẽ thất bại ở chiều sâu lớn"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:3bca3ab5-->
- **Không có tính phi tuyến trên từng token:** Nếu không có mạng FFN theo từng vị trí xen giữa các tầng chú ý, các phép chiếu tuyến tính sẽ suy biến thành một ánh xạ hạng thấp duy nhất trên các kênh của mỗi token.

<!--en:e7849f3e-->
- **Sụp đổ token và đói gradient:** Xếp chồng $L = 32$ khối chuẩn hóa sau với khởi tạo Xavier làm độ trải token sụp xuống $\sim 10^{-4}$ và kéo gradient truy vấn của khối 32 là $\|\partial \mathcal{L} / \partial \mathbf{W}_q^{(32)}\|_F$ tụt xuống $\sim 10^{-9}$.

<!--en:fd196e07-->
::: {.slide title="Trộn token và trộn kênh trên luồng phần dư"}

<!--en:37774c41-->
[Giải phẫu khối]{.kicker}

<!--en:a9005933-->
- **Luồng phần dư dùng chung $\mathbf{X} \in \mathbb{R}^{B \times n \times d}$:** Thay vì ghi đè biểu diễn, mỗi tầng con đọc từ luồng, tính một lượng cập nhật trong $\mathbb{R}^{B \times n \times d}$ rồi cộng trở lại.

<!--en:b15b71b1-->
- **Chú ý đa đầu (trộn token):** Toán tử *duy nhất* nơi các vị trí chuỗi $1, \dots, n$ giao tiếp với nhau ($4d^2$ tham số).

<!--en:87e27c8f-->
- **Mạng FFN theo từng vị trí (trộn kênh):** Áp dụng cùng một MLP lên từng vector token $\mathbf{x}_i \in \mathbb{R}^d$ một cách độc lập, biến đổi ngữ cảnh mà cơ chế chú ý thu thập được ($8d^2$ tham số, tức hai phần ba khối).

<!--en:03cf153e-->
::: {.slide title="Vị trí chuẩn hóa: chuẩn hóa sau so với chuẩn hóa trước"}

<!--en:c0dae5ea-->
[Vị trí chuẩn hóa]{.kicker}

<!--en:ba828e07-->
- **Chuẩn hóa sau (2017 / BERT):** Đặt phép chuẩn hóa ngay trên luồng phần dư chính:
  $$\mathbf{H} = \mathrm{Norm}_1(\mathbf{X} + \mathrm{Attn}(\mathbf{X})), \quad \mathbf{Y} = \mathrm{Norm}_2(\mathbf{H} + \mathrm{FFN}(\mathbf{H}))$$

<!--en:62335f5d-->
- **Chuẩn hóa trước (GPT-2 / Llama / Qwen):** Chuyển phép chuẩn hóa sang nhánh đầu vào của từng tầng con để luồng chính chạy liền mạch không bị ngắt quãng:
  $$\mathbf{H} = \mathbf{X} + \mathrm{Attn}(\mathrm{Norm}_1(\mathbf{X})), \quad \mathbf{Y} = \mathbf{H} + \mathrm{FFN}(\mathrm{Norm}_2(\mathbf{H}))$$

<!--en:755cfb88-->
::: {.slide title="Chuẩn hóa sau và chuẩn hóa trước chỉ khác nhau hai dòng mã"}

<!--en:ce0f4436-->
[Lập trình]{.kicker}

<!--en:5d873470-->
Khối chẩn đoán `MiniBlock` dùng trọng số giống hệt nhau cho cả hai cách bố trí, chỉ đổi việc `norm1` và `norm2` bao quanh tổng phần dư hay đầu vào nhánh:

<!--en:45f2a54f-->
Vì một chồng $L$ khối chưa huấn luyện là một hàm ngẫu nhiên tất định, ta có thể đo trực tiếp cách hai cách bố trí lan truyền phương sai tín hiệu, độ đa dạng liên token và gradient ngay tại thời điểm khởi tạo ($t = 0$).

<!--en:8041dbf5-->
::: {.slide title="Vì sao chuẩn hóa sau ép các token xích lại gần nhau theo chiều sâu"}

<!--en:7b76940e-->
[Cơ chế sụp đổ token]{.kicker}

<!--en:6d16f412-->
- Phân tách mỗi vector token $\mathbf{x}_i = \boldsymbol{\mu} + \boldsymbol{\delta}_i$ thành trung bình chuỗi $\boldsymbol{\mu} = \frac{1}{n}\sum_j \mathbf{x}_j$ và độ lệch riêng của từng token $\boldsymbol{\delta}_i$.

<!--en:b1fd1ba4-->
- **Chú ý ngẫu nhiên củng cố $\boldsymbol{\mu}$:** Trọng số khởi tạo đồng đều cộng $\mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$ vào mọi token trong khi các độ lệch $\boldsymbol{\delta}_i$ triệt tiêu nhau.

<!--en:517d8b6d-->
- **Chuẩn hóa sau co tỷ lệ xuống:** Chia mọi token cho cùng một hệ số giúp khôi phục độ dài luồng nhưng làm $\boldsymbol{\delta}_i$ co nhỏ tương đối so với $\boldsymbol{\mu}$ ở mỗi tầng (`LayerNorm` quy tâm theo *kênh*, không phải theo token).

<!--en:c5b14f15-->
::: {.slide title="Dự đoán tốc độ sụp đổ token theo hàm mũ"}

<!--en:de057a66-->
[Thiết lập toán học]{.kicker}

<!--en:ee777553-->
- Gọi $\rho = n\|\boldsymbol{\mu}\|^2 / \sum_{i=1}^n \|\boldsymbol{\delta}_i\|^2$ là tỷ số năng lượng chung trên năng lượng riêng của token, khi đó độ trải token tương đối là $s = (1 + \rho)^{-1/2}$.

<!--en:8ba6b756-->
- Với hệ số khuếch đại phương sai mỗi phép chiếu $g^2 = d\sigma^2$, mỗi khối chuẩn hóa sau khuếch đại $\rho \mapsto (1 + g^4)\rho$:
  $$s_k \approx \left(1 + \frac{(1 + g^4)^k}{63}\right)^{-1/2}$$

<!--en:f722f38b-->
::: {.slide title="Độ trải token đo được khớp với quy luật giải tích"}

<!--en:63718f6d-->
[Kiểm chứng thực nghiệm]{.kicker}

<!--en:0a5054d9-->
- **Chuẩn hóa sau + Xavier (`C0`):** Độ trải token suy giảm theo hàm mũ dọc chiều sâu, tụt xuống $\sim 10^{-4}$ ở khối 32 (hơi thấp hơn đường chấm chấm chỉ tính chú ý vì trung bình dương của `GELU` cũng cộng thêm một vector chung nhỏ trong FFN).

<!--en:c1be2f73-->
- **Chuẩn hóa sau + $\mathcal{N}(0, 0.02^2)$ (`C2`):** Trọng số nhỏ giữ $g^4 \approx 0.01$, neo độ trải token ở mức $0.97$ qua 32 tầng tại độ rộng $d = 256$.

<!--en:f14628e7-->
- **Chuẩn hóa trước + Xavier (`C1`):** Ngay cả với trọng số Xavier lớn ($g = 1$), chuẩn hóa trước vẫn duy trì độ đa dạng token đáng kể ($s_{32} \approx 0.37$) mà không bị sụp đổ hàm mũ.

<!--en:0c156638-->
::: {.slide title="Cạm bẫy: thang trọng số cố định 0.02 tăng theo độ rộng mô hình"}

<!--en:af5b852a-->
[Cạm bẫy mở rộng độ rộng]{.kicker}

<!--en:131ee3a1-->
- Với $\mathbf{W} \in \mathbb{R}^{d \times d}$ có phương sai phần tử cố định $\sigma^2 = 0.02^2$, hệ số khuếch đại phương sai của mỗi phép chiếu tăng tuyến tính theo độ rộng $d$:
  $$g^2 = d \sigma^2 = 0.0004\,d$$

<!--en:42e34be6-->
- Mức $\sigma = 0.02$ cố định chỉ nhỏ khi $d \ll 2{,}500$; ở độ rộng mô hình tiên phong ($d = 4{,}096$), $g^2 = 1.64 > 1$ làm chồng khối chuẩn hóa sau sụp đổ còn nhanh hơn cả Xavier.

<!--en:ab1747ed-->
::: {.slide title="Sụp đổ token làm đói gradient của truy vấn và khóa"}

<!--en:f410a91e-->
[Lan truyền tín hiệu ngược]{.kicker}

<!--en:a02928ae-->
- **Tiêu biến gradient $\mathbf{W}_q, \mathbf{W}_k$ ở các khối trên:** Khi các token đi vào $\mathbf{x}_1, \dots, \mathbf{x}_n$ tại khối 32 gần như giống hệt nhau, nhiễu nhỏ trên $\mathbf{W}_q$ hoặc $\mathbf{W}_k$ làm dịch mọi điểm chú ý như nhau và giữ nguyên trung bình có trọng số softmax ($\|\nabla_{\mathbf{W}_q^{(32)}} \mathcal{L}\|_F \sim 10^{-9}$).

<!--en:96c2d2a6-->
- **Không phải suy hao truyền ngược:** Gradient $\mathbf{W}_q$ của chuẩn hóa sau lớn nhất ở khối 1 ($\sim 10^{-2}$) và co lại theo bình phương độ trải token; gradient $\mathbf{W}_v$ và $\mathbf{W}_o$ ở khối 32 có cùng bậc độ lớn với chuẩn hóa trước. **Chuẩn hóa trước** (`C1`) chỉ giảm khoảng 30 lần qua 32 khối chứ không mất hơn sáu bậc độ lớn.

<!--en:887544c3-->
::: {.slide title="Luồng chuẩn hóa trước trải phẳng và quy tắc co phần dư 1/√(2L)"}

<!--en:ee2de8be-->
[Kiểm soát phương sai chuẩn hóa trước]{.kicker}

<!--en:88fa45c7-->
- Trải phẳng $L$ khối chuẩn hóa trước làm lộ rõ đường cao tốc đồng nhất không ngắt quãng:
  $$\mathbf{X}^{(L)} = \mathbf{X}^{(0)} + \sum_{\ell=1}^{L} \bigl(\mathrm{Attn}_\ell(\mathrm{Norm}(\mathbf{X}^{(\ell-1)})) + \mathrm{FFN}_\ell(\mathrm{Norm}(\mathbf{H}^{(\ell)}))\bigr)$$

<!--en:d265f579-->
- **Quy tắc co tỷ lệ $1/\sqrt{2L}$ của GPT-2:** Nhân độ lệch chuẩn khởi tạo của hai ma trận ghi vào luồng phần dư mỗi khối (`W_o` và `W_2`) với $1/\sqrt{2L}$ giữ phương sai tích lũy của luồng $\sum_{m=1}^{2L} \frac{\sigma^2}{2L} = \sigma^2 = O(1)$ ở mọi chiều sâu $L$.

<!--en:6bdb215e-->
::: {.slide title="RMSNorm: bỏ bước quy tâm theo trung bình để tăng tốc"}

<!--en:d25cce71-->
[Dạng chuẩn hóa]{.kicker}

<!--en:2925b450-->
Zhang và Sennrich (2019) chỉ ra rằng độ ổn định của `LayerNorm` đến từ việc chặn độ lớn căn trung bình bình phương chứ không phải từ việc quy tâm trung bình kênh $\mu = \frac{1}{d}\sum_j x_j$:

<!--en:10844088-->
**Bất biến co tỷ lệ so với bất biến tịnh tiến:** Cả hai phép chuẩn hóa đều bất biến với phép nhân tỷ lệ dương ($\mathbf{x} \mapsto 3\mathbf{x}$), trong khi cộng một độ dịch hằng số ($\mathbf{x} \mapsto \mathbf{x} + 10$) làm thay đổi `RMSNorm` nhưng giữ nguyên `LayerNorm`. Bỏ $\mu$ và $\boldsymbol{\beta}$ giúp tiết kiệm một lượt quét rút gọn qua HBM trên mỗi token.

<!--en:36fa3566-->
::: {.slide title="Chuẩn hóa truy vấn–khóa (QK-Norm) chặn biên các logit"}

<!--en:0821ecab-->
[Độ ổn định chú ý]{.kicker}

<!--en:f7c75717-->
- **Bùng nổ logit bậc hai:** Nếu chuẩn phổ của $\mathbf{W}_q$ và $\mathbf{W}_k$ tăng lên $\lambda$ lần trong quá trình huấn luyện, các logit chú ý $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ sẽ tăng theo **$\lambda^2$**, làm bão hòa hàm softmax.

<!--en:0d385a2e-->
- **`QK-Norm` theo từng đầu:** Áp dụng `RMSNorm` độ rộng $d_h$ lên truy vấn và khóa sẽ áp đặt $\|\hat{\mathbf{q}}_i\|_2 = \|\hat{\mathbf{k}}_j\|_2 = \sqrt{d_h}$, tạo cận cứng theo bất đẳng thức Cauchy–Schwarz:
  $$\frac{|\hat{\mathbf{q}}_i^\top \hat{\mathbf{k}}_j|}{\sqrt{d_h}} \le \sqrt{d_h}$$

<!--en:71030f11-->
::: {.slide title="Tính bất biến thực nghiệm của logit và entropy dưới QK-Norm"}

<!--en:7a0e5db5-->
[Kiểm chứng QK-Norm]{.kicker}

<!--en:18b06421-->
Nhân tỷ lệ $\mathbf{W}_q$ và $\mathbf{W}_k$ với $\lambda \in \{1, 4, 16\}$ trên $n = 64$ token ngẫu nhiên ($d_h = 64$, entropy đồng đều $\ln 64 \approx 4.16$ nat) minh họa hiện tượng sụp đổ softmax và sự phục hồi nhờ `QK-Norm`:

<!--en:1175030b-->
::: {.slide title="QK-Norm giữ cố định độ trải logit và entropy"}

<!--en:7a0e5db5-2-->
[Kiểm chứng QK-Norm]{.kicker}

<!--en:df5cff3c-->
Khi không có `QK-Norm`, trọng số tăng $16\times$ sẽ thổi phồng độ lệch chuẩn của logit lên $16^2 = 256\times$ và làm sụp entropy chú ý xuống $\approx 0.01\text{--}0.03$ nat (one-hot); khi có `QK-Norm`, độ trải logit ($\approx 1.0$) và entropy ($\approx 3.7$) hoàn toàn bất biến.

<!--en:ef75e1ef-->
::: {.slide title="Mạng truyền xuôi dưới góc nhìn bộ nhớ khóa–giá trị"}

<!--en:d1fa7d93-->
[Trộn kênh]{.kicker}

<!--en:30ec0071-->
- Viết mạng FFN hai tầng theo các cột $\mathbf{w}_{1,j} \in \mathbb{R}^d$ của $\mathbf{W}_1$ và các hàng $\mathbf{w}_{2,j} \in \mathbb{R}^d$ của $\mathbf{W}_2$ làm lộ ra một ngân hàng bộ nhớ truy cập theo nội dung (Geva và cộng sự, 2021):
  $$\mathrm{FFN}_{\mathrm{GELU}}(\mathbf{x}) = \sum_{j=1}^{4d} \mathrm{GELU}(\mathbf{x}^\top \mathbf{w}_{1,j})\, \mathbf{w}_{2,j}$$

<!--en:62aa7037-->
- **Tỷ phần tham số áp đảo:** Hai ma trận $d \times 4d$ nắm giữ $8d^2$ tham số ($3{,}072$ khe dò mẫu mỗi khối trong GPT-2 Small).

<!--en:c3d7788e-->
::: {.slide title="Từ MLP GELU đến mạng SwiGLU có cổng"}

<!--en:05e292cd-->
[Mạng truyền xuôi có cổng]{.kicker}

<!--en:0e6886c9-->
- Các mô hình Transformer hiện đại thay MLP `GELU` hai ma trận bằng mạng có cổng không dùng hệ số điều chỉnh **`SwiGLU`** (Shazeer, 2020):
  $$\mathrm{FFN}_{\mathrm{SwiGLU}}(\mathbf{x}) = \bigl(\mathrm{SiLU}(\mathbf{x}\mathbf{W}_g) \odot (\mathbf{x}\mathbf{W}_1)\bigr)\mathbf{W}_2$$

<!--en:091bf24c-->
- **Khớp ngân sách $8d^2$:** Thu hẹp độ rộng ẩn từ $4d$ xuống $d_{\text{ff}} = \operatorname{round}(\frac{8}{3}d)$ giữ nguyên số tham số của 3 ma trận ở mức $3 \times d \times \frac{8}{3}d = 8d^2$.

<!--en:37fb06bc-->
::: {.slide title="Cả hai biến thể FFN trong một lớp khớp số tham số"}

<!--en:12e5b97f-->
[Lập trình FeedForward]{.kicker}

<!--en:aea5dd9f-->
Mô-đun `FeedForward` chuyển đổi gọn gàng giữa MLP `GELU` độ rộng $4d$ và mạng `SwiGLU` độ rộng $\frac{8}{3}d$ ở cùng chính xác ngân sách $8d^2$ tham số và FLOP:

<!--en:9ff50588-->
Tại $d = 256$, `act='gelu'` dùng $2 \times 256 \times 1024 = 524{,}288$ tham số, còn `act='swiglu'` dùng $3 \times 256 \times 683 = 524{,}544$ tham số ($8.004\,d^2$ do làm tròn $\frac{8}{3}\cdot 256 = 682.67 \to 683$).

<!--en:61b15b2f-->
::: {.slide title="Khối TransformerBlock khả cấu hình thống nhất và kiểm kê tham số"}

<!--en:3deca60b-->
[Khối thống nhất và kiểm kê]{.kicker}

<!--en:a4a7966c-->
`TransformerBlock` hợp nhất `norm` (`'rms'` hoặc `'layer'`), `act` (`'swiglu'` hoặc `'gelu'`), `pre_norm`, `bias` cùng các hook khả ghép nối `attn_factory` / `ffn_factory`, luôn giữ $\approx 12d^2$ tham số:

<!--en:c0bba112-->
**Quy tắc kinh nghiệm $12d^2$:** Trong mọi khối đặc có $H_{\text{kv}} = H$, chú ý đa đầu giữ **$4d^2$** tham số ($\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v, \mathbf{W}_o$) và mạng FFN giữ **$8d^2$** tham số, tổng cộng **$12d^2$** mỗi tầng ($7.08\text{M}$ mỗi khối tại $d = 768$ của GPT-2).

<!--en:f4f3c16f-->
::: {.slide title="Kiểm tra khái niệm: thiết kế một khối Transformer"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:38a668a3-->
Hãy giải ba câu hỏi thiết kế sau:

<!--en:361209a4-->
1. **Bẫy nghiên cứu cắt bỏ không công bằng:** Một nhà nghiên cứu thay mạng FFN `GELU` độ rộng $4d$ tại $d = 768$ bằng mạng FFN `SwiGLU` nhưng quên đổi độ rộng ẩn từ $4d = 3{,}072$ sang $\frac{8}{3}d = 2{,}048$. Họ đã vô tình cộng thêm bao nhiêu tham số trên mỗi khối?

<!--en:7a60198c-->
2. **Co tỷ lệ với `QK-Norm`:** Khi không có `QK-Norm`, nhân $\mathbf{W}_q$ và $\mathbf{W}_k$ với $\lambda = 8$ sẽ làm độ lệch chuẩn của logit chú ý tăng lên bao nhiêu lần? Hệ số đó bằng bao nhiêu khi có `QK-Norm`?

<!--en:77c416a9-->
3. **Co tỷ lệ theo chiều sâu:** Trong mô hình chuẩn hóa trước 32 khối, GPT-2 nhân độ lệch chuẩn khởi tạo của $\mathbf{W}_o$ và $\mathbf{W}_2$ với hệ số nào?

<!--en:557b98b6-->
**Đáp án:**

<!--en:ca381658-->
1. **Thêm $+4d^2 \approx 2.36\text{M}$ tham số mỗi khối** ($12d^2 = 7.08\text{M}$ so với $8d^2 = 4.72\text{M}$, tăng $50\%$ kích thước FFN), làm lẫn lộn chất lượng kiến trúc với dung lượng mô hình.

<!--en:fb855a40-->
2. **$\lambda^2 = 64\times$** khi không có `QK-Norm` (đẩy softmax về one-hot); **$1\times$ (bất biến)** khi có `QK-Norm`.

<!--en:8bcfa971-->
3. **$1 / \sqrt{2L} = 1 / \sqrt{64} = 1/8 = 0.125$**, giữ tổng phương sai của toàn bộ $2L = 64$ nhánh phần dư ở mức $O(1)$.

<!--en:94e38d41-->
::: {.slide title="Tóm tắt: cấu trúc và độ ổn định của khối Transformer"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:315df129-->
- **Trộn token ($4d^2$) + trộn kênh ($8d^2$):** Chú ý đa đầu và mạng FFN `SwiGLU` ($d_{\text{ff}} = \frac{8}{3}d$) có tổng cộng $12d^2$ tham số mỗi khối.

<!--en:ad760aa0-->
- **Chuẩn hóa trước + co đầu ra $1/\sqrt{2L}$:** Bảo toàn đường cao tốc đồng nhất cho gradient đồng thời giữ phương sai tích lũy của luồng ở mức $O(1)$ qua chiều sâu $L$.

<!--en:19742837-->
- **`RMSNorm` và `QK-Norm`:** Chuẩn hóa thang độ lớn tốc độ cao và chặn cận logit theo bất đẳng thức Cauchy–Schwarz ($\le \sqrt{d_h}$).
