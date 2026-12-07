<!--en:0962c676-->
# Lấy mẫu bằng tích phân

<!--en:86042f8f-->
Một mạng được huấn luyện dọc theo đường đi Gauss dự đoán tại mọi mức nhiễu $t \in [0, 1]$ vận tốc biên $\mathbf{u}_t(\mathbf{x})$ (hoặc tương đương là hàm điểm $\nabla \log p_t(\mathbf{x})$). Vì sao tích phân trường vector tất định này ngược thời gian từ $\mathbf{x}_1 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ tại $t = 1$ về $t = 0$ lại tạo ra các mẫu tuân theo phân phối $p_0$, với đúng các trọng số mode là $0.5, 0.3, 0.2$ mà các chuỗi Langevin cố định mức nhiễu đã bỏ lỡ?

<!--en:a7f344f8-->
Sự đảm bảo này đến từ *phương trình liên tục* (continuity equation) của bài toán vận chuyển xác suất. Bởi mỗi đám mây Gauss có điều kiện $p_t(\mathbf{x} \mid \mathbf{x}_0)$ đều bảo toàn khối lượng dưới vận tốc có điều kiện của riêng nó, việc lấy trung bình theo $p(\mathbf{x}_0)$ cho thấy mật độ biên $p_t$ được vận chuyển bởi vận tốc kỳ vọng hậu nghiệm $\mathbf{u}_t(\mathbf{x})$. :citet:`song2021score` phát biểu phép lấy mẫu tất định thông qua *ODE dòng xác suất* (probability-flow ODE) này, trong khi :citet:`ho2020denoising` lấy mẫu qua một chuỗi Markov ngược ngẫu nhiên; như ta sẽ chứng minh, mỗi bước tổ tiên của DDPM khi khai triển đến bậc nhất đều tách thành một bước Euler của ODE dòng xác suất cộng với một bước Langevin tại mức nhiễu hiện tại. Trong mục này, ta suy ra cả hai bộ lấy mẫu, biểu diễn ODE trong hệ tọa độ bất biến theo đường đi là $(\bar{\mathbf{x}}, \bar\sigma)$ và so sánh các mạng đã huấn luyện với bộ tiên tri chính xác trên mô hình hỗn hợp ba mode.

<!--en:ee3537de-->
Mỗi mục đều chạy như một notebook độc lập, nên ô mã bên dưới dựng lại những gì ta cần từ :numref:`sec_diffusion-gaussian-paths`: mô hình hỗn hợp ba mode cùng hai đường đi của nó là đường đi bảo toàn phương sai (VP) và đường đi tuyến tính. Ô mã cũng định nghĩa cặp kỳ vọng hậu nghiệm chính xác $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ của hỗn hợp tại bất kỳ điểm và mức nhiễu nào, được đặt tên trong mã là `oracle` giống như ở mục trước. Tiếp đó, nó huấn luyện lại hai mạng – mỗi mạng phục vụ một bộ lấy mẫu của mục này: một mô hình vận tốc trên đường đi tuyến tính cho dòng xác suất và một mô hình nhiễu trên đường đi VP cho chuỗi của DDPM. Công thức huấn luyện giống hệt mục trước nhưng chỉ dùng một nửa số bước, và hai mươi nghìn bước là đủ. Để kiểm chứng, ô mã in ra giá trị mất mát huấn luyện trung bình trên một nghìn bước cuối nhằm đối chiếu với mức sàn của mục trước – khoảng $4.9$ đối với vận tốc và $0.54$ đối với nhiễu. Cả hai quá trình huấn luyện cộng lại chỉ mất khoảng một phút trên một GPU.

<!--en:3322648f-->
Cả hai hàm mất mát đều đã chạm sàn: không mạng nào còn nhiều điều để học thêm từ bài toán hồi quy. Việc chúng tiến gần tới bộ tiên tri đến mức nào ở nơi thực sự quan trọng – tức trên các mẫu sinh ra – là chủ đề của phần cuối mục này.

<!--en:f4c9350a-->
## Vận chuyển khối lượng xác suất

<!--en:c111e835-->
Ta hãy bắt đầu từ tác động của một trường vận tốc lên mật độ. Xét một đám mây các điểm có phân phối $p_t$ và cho mọi điểm di chuyển trong một khoảng thời gian ngắn với vận tốc $\mathbf{u}_t(\mathbf{x})$ tại vị trí của nó. Không có điểm nào sinh thêm hay mất đi, nên mật độ tại $\mathbf{x}$ chỉ có thể biến thiên bằng lượng khối lượng chảy vào trừ đi lượng khối lượng chảy ra. Khối lượng đi qua một cửa sổ nhỏ trên mỗi đơn vị thời gian bằng mật độ nhân với vận tốc, $p_t \mathbf{u}_t$. Lượng khối lượng ròng trên một đơn vị thể tích mà dòng chảy này mang ra khỏi một hình hộp nhỏ quanh $\mathbf{x}$ chính là độ phân kỳ $\nabla \cdot (p_t \mathbf{u}_t) = \sum_i \partial (p_t u_{t,i}) / \partial x_i$, và mật độ tại đó giảm xuống với đúng tốc độ ấy. Đây là *phương trình liên tục* của cơ học chất lưu:

<!--en:43d1a915-->
Khi một mật độ và một trường vận tốc thỏa mãn phương trình này, các điểm di chuyển theo trường sẽ giữ nguyên mật độ của đường đi tại mọi thời điểm, dù đi xuôi hay đi ngược thời gian. Vậy vận tốc biên của :numref:`sec_diffusion-gaussian-paths` cùng với $p_t$ có thỏa mãn phương trình này không?

<!--en:6d8a6d00-->
Trước hết hãy xét một điểm sạch $\mathbf{x}_0$. Các phiên bản nhiễu hóa của nó tạo thành đám mây Gauss $\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$, và mỗi điểm trong đám mây di chuyển với vận tốc có điều kiện $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$, trong đó $\boldsymbol\epsilon = (\mathbf{x} - \alpha_t \mathbf{x}_0)/\sigma_t$ là nhiễu đã đặt điểm đó tới vị trí $\mathbf{x}$. Trường này – gọi là $\mathbf{u}_t(\mathbf{x} \mid \mathbf{x}_0)$ – di chuyển đúng đám mây riêng lẻ ấy: một điểm giữ nguyên nhiễu $\boldsymbol\epsilon$ của mình sẽ nằm tại $\alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ ở mọi thời điểm, tức là một mẫu rút ra từ đám mây, nên đám mây và trường của nó thỏa mãn phương trình liên tục. Mật độ biên $p_t$ là trung bình của các đám mây trên phân phối dữ liệu, mà phương trình lại tuyến tính theo mật độ, nên lấy trung bình phương trình của từng đám mây sẽ cho phương trình của $p_t$ với dòng khối lượng trung bình ở vế phải. Theo quy tắc Bayes, $p(\mathbf{x}_0)\, p_t(\mathbf{x} \mid \mathbf{x}_0) = p_t(\mathbf{x})\, p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$, nên dòng khối lượng này bằng

<!--en:bc73525b-->
Trung bình hậu nghiệm ở giữa chính là định nghĩa của vận tốc biên. Như vậy, lượng khối lượng mà tất cả các đám mây cùng nhau mang qua $\mathbf{x}$ bằng mật độ tại đó nhân với vận tốc biên, nên $p_t$ và $\mathbf{u}_t$ thỏa mãn phương trình liên tục. Các bộ lấy mẫu của những mục tiếp theo đều dựa trên kết quả này. :numref:`sec_mdl-flow-matching-transport` chứng minh định lý kèm các điều kiện cần thiết.

<!--en:3115aed0-->
Bạn đọc có thể phản biện rằng trung bình các vận tốc không tạo ra trung bình các quỹ đạo, và phản biện ấy hoàn toàn đúng. Các đường đi có điều kiện (là những đường thẳng trên đường đi tuyến tính) đi qua mọi điểm tại mọi thời điểm và cắt nhau ở khắp nơi, trong khi hai quỹ đạo của cùng một trường vector không bao giờ gặp nhau tại cùng một thời điểm bởi mỗi vị trí chỉ có duy nhất một vận tốc tại thời điểm đã cho. Một mẫu đi theo $\mathbf{u}_t$ hoàn toàn không bám theo bất kỳ đường đi có điều kiện nào cả. :numref:`fig_diffusion-crossing-paths` vẽ cả hai loại đường cong cho hỗn hợp hai phân phối Gauss trong không gian một chiều: điểm nhiễu màu cam vốn sinh ra từ một điểm sạch thuộc mode bên phải, nhưng quỹ đạo của nó lại kết thúc ở mode bên trái. Lập luận ở trên không khẳng định điều gì về từng quỹ đạo đơn lẻ; nó khẳng định rằng trường vận tốc tái tạo đúng *mật độ* tại mọi thời điểm, và mật độ là tất cả những gì một bộ lấy mẫu cần.

<!--en:90fccf45-->
![Các đường đi có điều kiện và quỹ đạo trên đường đi tuyến tính cho hỗn hợp hai phân phối Gauss trong không gian một chiều. Thời gian chạy từ dữ liệu tại $t = 0$ (dưới) lên nhiễu tại $t = 1$ (trên), và phần tô bóng biểu diễn mật độ $p_t$. (a) Các đường đi có điều kiện của chín cặp gồm một điểm sạch $\mathbf{x}_0$ (dấu nhân) và một nhiễu $\boldsymbol\epsilon$ (dấu chấm) là những đường thẳng cắt nhau. (b) Các quỹ đạo của trường biên $\mathbf{u}_t$ xuất phát từ cùng chín điểm nhiễu đó không bao giờ gặp nhau. Điểm nhiễu màu cam đi về mode bên phải dọc theo đường đi có điều kiện của nó, nhưng lại kết thúc ở mode bên trái dọc theo quỹ đạo.](../img/mdl-diffusion-crossing-paths.svg)

<!--en:d2dd39ce-->
Điều này trả lời câu hỏi ban đầu của ta. Khi được giải chính xác, dòng xác suất không thể làm sai lệch trọng số các mode vì nó bảo toàn khối lượng tại mọi thời điểm: một nửa lượng nhiễu bắt buộc phải đổ về mode có trọng số một phần hai. Các chuỗi Langevin có thể giữ nguyên phân phối dữ liệu một khi đã chạm tới nó, nhưng không có gì đưa chúng vượt qua các thung lũng để tới đó. Thang tôi luyện vượt qua được các thung lũng ở những bậc nhiễu thô – nơi nhiễu lấp đầy thung lũng – nhưng cần bao nhiêu bậc và bao nhiêu bước thì ta phải tự đoán. Ngược lại, dòng xác suất xuất phát từ một mật độ đã biết là phân phối Gauss chuẩn tắc và chuyển nó thành phân phối dữ liệu kèm sự bảo đảm toán học. Chỉ còn hai nguồn sai số có thể xảy ra: các bước tính của ta chỉ xấp xỉ nghiệm của ODE, và mạng nơ-ron chỉ xấp xỉ trường vận tốc. Phần còn lại của mục này đo đạc cả hai nguồn sai số đó.

<!--en:86fa4127-->
Theo đó, bộ lấy mẫu rút $\mathbf{x}$ từ $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ rồi giải phương trình vi phân thường

<!--en:62728969-->
Tại mọi thời điểm, nghiệm của phương trình là một mẫu rút từ $p_t$, và tại $t = 0$ là một mẫu rút từ dữ liệu. :citet:`song2021score` gọi đây là *ODE dòng xác suất* (:numref:`sec_mdl-probability-flow-ode`). Không còn yếu tố ngẫu nhiên nào xảy ra sau thời điểm xuất phát: toàn bộ tính ngẫu nhiên của một mẫu nằm trọn ở điểm khởi đầu của nó.

<!--en:8090c07d-->
## Phương pháp Euler trên ODE dòng xác suất

<!--en:5d08d962-->
Một phương trình ODE được giải số bằng nhiều bước thẳng nhỏ. *Phương pháp Euler* (:numref:`sec_mdl-euler-runge-kutta`) chia khoảng thời gian từ $1$ về $0$ thành $K$ bước đều nhau và tại mỗi bước dịch chuyển điểm ngược chiều vận tốc theo công thức $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/K$ tại $t = 1, 1 - 1/K, \ldots, 1/K$. Dòng ODE cần bao nhiêu bước như vậy? Dữ liệu tổng quát rất khó suy luận trực tiếp, nên ta bắt đầu từ trường hợp dữ liệu khiến câu trả lời trở nên hiển nhiên rồi mở rộng dần, theo cách trình bày của :citet:`Nakkiran.Bradley.Zhou.ea.2025`.

<!--en:95c35aa1-->
### Từ một điểm dữ liệu đến kỳ vọng dữ liệu

<!--en:4e3536d0-->
Giả sử dữ liệu chỉ gồm một điểm duy nhất $\mathbf{x}_0$. Trên đường đi tuyến tính ($\alpha_t = 1 - t$, $\sigma_t = t$), một điểm $\mathbf{x}$ tại thời điểm $t$ mang nhiễu $\boldsymbol\epsilon = (\mathbf{x} - (1 - t)\mathbf{x}_0)/t$ và di chuyển với vận tốc $\boldsymbol\epsilon - \mathbf{x}_0 = (\mathbf{x} - \mathbf{x}_0)/t$. Mọi quỹ đạo đều là đường thẳng đi về $\mathbf{x}_0$ với tốc độ không đổi, và một bước Euler duy nhất có độ dài bằng một, $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_1(\mathbf{x}) = \mathbf{x}_0$, cho kết quả chính xác tuyệt đối. Khi có hai điểm dữ liệu, trường vận tốc là trung bình có trọng số hậu nghiệm của hai trường thẳng như vậy, và các quỹ đạo uốn cong ở vùng mà xác suất hậu nghiệm chuyển từ điểm này sang điểm kia (:numref:`subsec_mdl-fm-two-point`).

<!--en:9efebc2a-->
Mọi phân phối đều có thể xem là hỗn hợp của các khối lượng điểm, và các quỹ đạo của nó uốn cong ở bất cứ nơi nào phân phối hậu nghiệm còn do dự. Tại $t = 1$, phân phối hậu nghiệm hoàn toàn chưa nghiêng về đâu cả. Một điểm nhiễu thuần túy không tiết lộ chút thông tin nào về điểm sạch đã sinh ra nó, nên phân phối hậu nghiệm trùng với phân phối tiên nghiệm và

<!--en:bfa66923-->
Do đó, một bước Euler độ dài bằng một sẽ đưa mọi điểm khởi đầu về đúng kỳ vọng của dữ liệu. Với mô hình hỗn hợp của ta, có thể tính nhẩm ngay kết quả trước khi chạy mã: $0.5\,(-2.5, -1.5) + 0.3\,(2.5, -1.5) + 0.2\,(0, 2.5) = (-0.5, -0.7)$, một điểm nằm lọt giữa các mode và cách mode gần nhất hơn bốn lần độ lệch chuẩn. Để xem việc tăng số bước thay đổi điều gì, ta chạy phương pháp Euler trên trường chính xác của mô hình hỗn hợp dọc theo đường đi tuyến tính (`mix.velocity`) từ năm điểm khởi đầu cố định – gốc tọa độ cùng bốn điểm cách gốc một khoảng $1.5$ – với lần lượt một, mười và một trăm bước.

<!--en:29bfa2e1-->
Cột một bước khớp hệt dự đoán: cả năm điểm khởi đầu đều đáp xuống $(-0.50, -0.70)$, nơi hoàn toàn không có dữ liệu. Mười bước đã đưa mọi điểm khởi đầu vào bên trong một mode, chỉ lệch khoảng $0.2$ so với điểm cuối của một trăm bước và luôn nằm lệch về phía gần kỳ vọng dữ liệu hơn; các bước thô vẫn còn giữ lại một chút sai số của trường hợp một bước. Bây giờ hãy nhìn xem mỗi điểm khởi đầu đi tới *mode nào*. Gốc tọa độ, điểm phía dưới gốc và điểm bên trái gốc đều kết thúc ở mode nặng nhất; điểm bên phải đi vào mode bên phải; còn điểm phía trên đi vào mode phía trên. Đây chính là định luật bảo toàn khối lượng đang vận hành: một nửa phân phối Gauss chuẩn tắc phải đổ vào mode có trọng số một phần hai, nên mode đó thu hút miền điểm khởi đầu rộng nhất, bao gồm cả tâm của phân phối Gauss ở đây. Các điểm cuối cũng không nằm chết tại tâm mode: gốc tọa độ kết thúc tại $(-1.98, -1.30)$, cách tâm mode khoảng một độ lệch chuẩn nội mode. Dòng xác suất là một ánh xạ từ nhiễu sang dữ liệu, và mỗi điểm khởi đầu đều có một mẫu đích của riêng mình.

<!--en:b4103b81-->
### Hệ tọa độ chung cho mọi đường đi

<!--en:8f2bb8b1-->
Các bước Euler theo biến thời gian $t$ phụ thuộc mạnh vào đường đi. Trên đường đi VP, mức nhiễu vẫn còn ở $\sigma_t = 0.96$ tại $t = 0.5$ rồi tụt xuống $0.32$ tại $t = 0.1$ (:numref:`sec_diffusion-gaussian-paths`): nửa đầu thời gian hầu như chưa gỡ bỏ được chút nhiễu nào, trong khi hai phần ba lượng nhiễu biến mất chỉ trong hai phần năm thời gian kế tiếp. Một bước tính theo $t$ di chuyển theo tốc độ mà nó đo được ở đầu bước, nên trên đường cong gắt như vậy một bước dài sẽ chệch hướng nặng nề (Bài tập :exref:`ex_integration-coordinates`). Vì thế, bộ lấy mẫu của thư viện thực hiện các bước tính trong một hệ tọa độ mà ở đó mọi đường đi Gauss đều có cùng một dạng. Hãy chia đường đi cho $\alpha_t$:

<!--en:d911a327-->
Trong hệ tọa độ này, dữ liệu giữ nguyên thang đo của mình và chỉ có nhiễu tăng dần, từ $\bar\sigma = 0$ tại dữ liệu lên $\bar\sigma = \infty$ tại nhiễu thuần túy. Mọi đường đi đều trở thành đường đi bùng nổ phương sai (VE) của :numref:`sec_diffusion-gaussian-paths` – chính là đường đi mà thang tôi luyện đã bước xuống – còn $\bar\sigma$ là mức nhiễu của nó. :citet:`Karras.Aittala.Aila.ea.2022` lấy mẫu trên mọi đường đi theo cách này. Lưu ý rằng dấu gạch ngang trên đầu ở đây ký hiệu phép chia cho $\alpha_t$, chứ không phải phép bình phương như trong ký hiệu $\bar\alpha_t = \alpha_t^2$ của DDPM (:numref:`tab_diffusion-notation`). Dọc theo một đường đi có điều kiện, $\bar{\mathbf{x}}$ di chuyển trên một đường thẳng theo biến $\bar\sigma$ với hệ số góc $\boldsymbol\epsilon$. Trường biên là trung bình hậu nghiệm của các hệ số góc đó, tức chính là dự đoán nhiễu:

<!--en:c97c14fa-->
Lấy kỳ vọng hậu nghiệm của phương trình thứ nhất cho ta $\bar{\mathbf{x}}_t = \hat{\mathbf{x}}_0 + \bar\sigma_t \hat{\boldsymbol\epsilon}$, nên một bước Euler từ $\bar\sigma_t$ xuống $\bar\sigma_s$ có dạng $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon} = \hat{\mathbf{x}}_0 + \bar\sigma_s \hat{\boldsymbol\epsilon}$, và khi nhân lại với $\alpha_s$ ta được

<!--en:15fd5d90-->
Như vậy, mỗi bước dự đoán điểm sạch và nhiễu rồi đặt chúng vào mức nhiễu kế tiếp. :numref:`sec_diffusion-samplers` sẽ gặp lại công thức cập nhật này dưới tên gọi DDIM. Trên đường đi tuyến tính, nó trùng khít với bước Euler theo chính biến $t$, như có thể kiểm tra bằng cách thay $\mathbf{x}_t = (1 - t)\hat{\mathbf{x}}_0 + t\hat{\boldsymbol\epsilon}$ vào biểu thức $\mathbf{x}_t - (t - s)(\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0)$. Trên các đường đi khác, đây là một phương pháp số khác hẳn: với dữ liệu chỉ gồm một điểm duy nhất, nó chính xác ở mọi độ dài bước, trong khi bước Euler theo $t$ trên bước nhảy VP nêu trên lại sai lệch rất xa (Bài tập :exref:`ex_integration-coordinates`).

<!--en:df5a835b-->
Hàm `ode_sample` thực hiện các bước cập nhật này qua một danh sách các mức $\bar\sigma$ do `sigma_bars` tính từ lưới thời gian $t$ của đường đi. Tại trạng thái nhiễu thuần túy, $\bar\sigma$ bằng vô cùng và $\bar{\mathbf{x}}$ không xác định, nhưng công thức bước nhảy chỉ cần $\hat{\mathbf{x}}_0$ và $\hat{\boldsymbol\epsilon}$ – hai đại lượng được bộ dự đoán tính trực tiếp từ chính điểm nhiễu – nên bước đầu tiên vẫn xuất phát trơn tru từ $\mathbf{x}$.

<!--en:e100c2ed-->
Bộ lấy mẫu cần cặp $\hat{\mathbf{x}}_0$ và $\hat{\boldsymbol\epsilon}$ tại bất kỳ $(\alpha, \sigma)$ nào, và hàm `make_pred` biến một mạng đã huấn luyện thuộc bất kỳ loại mục tiêu nào thành bộ dự đoán như thế. Trong mục này, mỗi mạng chạy trên chính đường đi huấn luyện của nó nên `make_pred` chỉ việc quy đổi dự đoán sang cặp giá trị trên. Các mục sau sẽ chạy mạng trên lưới của một đường đi khác; khi ấy `make_pred` trước hết tìm thời điểm trên đường đi riêng của mạng có cùng giá trị log-SNR (bằng phép chia đôi trong `time_at`) rồi co giãn tọa độ điểm sang đường đi đó. Riêng mô hình dự đoán nhiễu có một điểm mù: tại trạng thái nhiễu thuần túy $\alpha = 0$, điểm sạch $\hat{\mathbf{x}}_0 = (\mathbf{x} - \sigma\hat{\boldsymbol\epsilon})/\alpha$ không xác định nên mô hình nhiễu không thể khởi động bộ lấy mẫu trên đường đi tuyến tính; trên đường đi VP thì $\alpha$ luôn dương (khoảng $0.007$ tại $t = 1$), và đó là nơi ta sử dụng nó.

<!--en:fcd347d3-->
### Trường vận tốc học được

<!--en:7d579c3a-->
Liệu mạng vận tốc đã huấn luyện có hành xử giống hệt trường chính xác – đáp xuống kỳ vọng dữ liệu sau một bước và đi vào các mode sau mười bước – hay không? Ta chạy mạng từ $2{,}000$ điểm khởi đầu Gauss chuẩn tắc với lần lượt một, mười và một trăm bước của `ode_sample`. Hai hàng bổ sung giúp các con số dễ đối chiếu hơn: $2{,}000$ mẫu rút trực tiếp từ dữ liệu thật (các điểm màu xám trên hình) và bộ tiên tri thực hiện đúng mười bước đó từ cùng các điểm khởi đầu. Cuối cùng, ô mã đối chiếu `ode_sample` dùng bộ tiên tri với vòng lặp Euler thuần túy gọi `mix.velocity`. Trên đường đi tuyến tính, hai cách tính thực hiện đúng cùng một chuỗi bước nên kết quả phải khớp nhau tới sai số làm tròn.

<!--en:19ba1928-->
Một bước duy nhất ép mọi điểm khởi đầu co sập về kỳ vọng dữ liệu $\approx (-0.5, -0.7)$ (sai khác một sai số xấp xỉ nhỏ của mạng cỡ vài phần trăm tại $t = 1$). Mười bước Euler tách được ba mode với trọng số xấp xỉ $0.5, 0.3, 0.2$, nhưng vẫn để sót $\approx 3\%$ điểm lạc (so với $1.1\%$–$1.5\%$ ở dữ liệu thật) và hơi thu hẹp độ trải nội mode ($0.45$ so với $0.48$–$0.49$). Chạy 10 bước Euler với `oracle` chính xác cho cùng trọng số mode (sai khác trong vòng $0.003$) và độ trải $0.46$. Trường chính xác cũng làm thu hẹp các mode gần ngang mạng nơ-ron, chứng tỏ hiện tượng thu hẹp đến từ bộ giải số. Riêng các điểm lạc có hai nguồn gốc: bộ tiên tri để lại $2\%$–$3\%$ điểm lạc, cao hơn dữ liệu thật nhưng thấp hơn mạng, nên cả bộ giải lẫn mạng đều góp phần. Khi tăng lên 100 bước Euler, mạng đã học khớp với tỷ lệ điểm lạc ($\approx 1.3\%$), độ trải và trọng số mode của dữ liệu thật trong phạm vi sai số Monte Carlo, đồng thời `ode_sample` trên bộ tiên tri chính xác khớp với vòng lặp Euler tường minh tới độ chính xác dấu phẩy động đơn ($10^{-4}$).

<!--en:0dd21ccd-->
## Chuỗi tổ tiên và SDE ngược

<!--en:134342a1-->
DDPM lấy mẫu theo một cách khác. Nó chạy chuỗi ngược của :numref:`fig_diffusion-forward-reverse`, từng bước nhiễu một, từ $t = 1$ về $t = 0$. Vì sao một chuỗi gồm toàn các bước cộng nhiễu như vậy lại hoạt động được, và nó liên hệ thế nào với dòng tất định?

<!--en:1292cc6b-->
### Bước tổ tiên

<!--en:6cde4c64-->
Đảo ngược của một bước thuận nhỏ có phân phối xấp xỉ Gauss :cite:`sohl2015deep`, và khi biết điểm sạch thì nó chính xác là phân phối Gauss. Với $s < t$, quy tắc Bayes làm cho $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ tỷ lệ với tích của hai mật độ Gauss theo biến $\mathbf{x}_s$ – bước thuận $q(\mathbf{x}_t \mid \mathbf{x}_s)$ và phép nhiễu hóa $q(\mathbf{x}_s \mid \mathbf{x}_0)$ – nên nó là một phân phối Gauss có kỳ vọng tuyến tính theo $\mathbf{x}_t$ và $\mathbf{x}_0$. Bước cập nhật của Ho và cộng sự thay $\hat{\mathbf{x}}_0$ cho $\mathbf{x}_0$ trong kỳ vọng đó rồi cộng thêm nhiễu mới có phương sai $\beta = 1 - \alpha_t^2/\alpha_s^2$, đúng bằng lượng phương sai mà bước thuận từ $s$ lên $t$ cộng thêm. Phép lấy mẫu này được gọi là *lấy mẫu tổ tiên* (ancestral) vì mỗi $\mathbf{x}_s$ được rút khi biết nút cha $\mathbf{x}_t$ của nó, giống như lấy mẫu tổ tiên trên mô hình đồ thị. Trên đường đi VP, thay $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ cùng hàm điểm $\nabla \log p_t = -\hat{\boldsymbol\epsilon}/\sigma_t$ vào kỳ vọng rồi rút gọn, bước cập nhật có dạng

<!--en:24bff9d3-->
Đây là một bộ lấy mẫu hoàn toàn mới hay chỉ là bộ lấy mẫu cũ được cộng thêm nhiễu? Sẽ rất sáng tỏ nếu ta khai triển $1/\sqrt{1 - \beta} \approx 1 + \beta/2$ và giữ lại các số hạng bậc nhất theo $\beta$ cùng với nhiễu $\sqrt\beta\, \mathbf{z}$. Khi đó bước cập nhật tách làm hai phần:

<!--en:5444b49e-->
Biểu thức trong ngoặc vuông chính là bước Langevin $\mathbf{x} \leftarrow \mathbf{x} + \frac{h}{2} \nabla \log p + \sqrt{h}\, \boldsymbol\xi$ của :numref:`sec_diffusion-denoising` với kích thước bước $h = \beta$ trên mật độ $p_t$: nó giữ nguyên phân phối đó và kéo các điểm đi lạc quay trở lại $p_t$. Số hạng thứ hai là một bước Euler của ODE dòng xác suất lùi từ $t$ về $s$. Thật vậy, trên đường đi VP vận tốc biên bằng $\mathbf{u}_t = -\tfrac12 \beta(t)\, (\mathbf{x} + \nabla \log p_t)$: đây là đồng nhất thức hàm điểm – vận tốc của :numref:`sec_diffusion-gaussian-paths` với $\dot\alpha_t/\alpha_t = -\beta(t)/2$ và $\alpha_t^2 + \sigma_t^2 = 1$. Ở đây $\beta(t) = 0.1 + 19.9\, t$ là tốc độ của lịch VP, nên một bước ngắn có $\beta \approx \beta(t)\, (t - s)$. Bước Euler từ $t$ lùi về $s$ dịch chuyển điểm một đoạn $-(t - s)\, \mathbf{u}_t = \tfrac12 \beta(t)\, (t - s)\, (\mathbf{x}_t + \nabla \log p_t) \approx \tfrac{\beta}{2} (\mathbf{x}_t + \nabla \log p_t)$, chính là số hạng thứ hai. Như vậy, một bước tổ tiên bằng một bước dòng cộng với một bước hiệu chỉnh Langevin tại mức nhiễu hiện tại. Chuỗi làm đúng công việc mà ODE làm, đồng thời nửa Langevin của nó kéo các điểm quay lại $p_t$, nhờ đó có thể xóa bớt một phần sai số tích lũy từ các bước trước; việc hiệu ứng này có mang lại lợi ích thực tế hay không sẽ được đo trong :numref:`sec_diffusion-samplers`, nơi :numref:`fig_diffusion-two-samplers` vẽ cả quỹ đạo tất định lẫn quỹ đạo ngẫu nhiên từ cùng các điểm khởi đầu.

<!--en:12dbc865-->
### SDE ngược

<!--en:46c430fc-->
Trong giới hạn thời gian liên tục, phép đảo ngược trở nên chính xác tuyệt đối. Không có đoạn mã nào trong mục này cần tới giới hạn đó, nhưng các bài báo thường viết bộ lấy mẫu bằng ký hiệu thời gian liên tục nên rất đáng làm quen với ký hiệu này. Một *phương trình vi phân ngẫu nhiên* (SDE) $d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\, dt + g(t)\, d\mathbf{W}$ là cách viết gọn cho giới hạn khi $\Delta t \to 0$ của các bước cập nhật

<!--en:65baf2b6-->
gồm một số hạng *trôi* (drift) tất định $\mathbf{f}$ cộng với nhiễu Gauss có phương sai tăng tỷ lệ thuận với bước thời gian. Chuỗi thuận của DDPM chính là bước cập nhật dạng này với $\Delta t = 1/T$, $\mathbf{f} = -\tfrac12 \beta(t)\, \mathbf{x}$ và $g^2 = \beta(t)$, bởi $\sqrt{1 - \beta_k} \approx 1 - \beta_k/2$ và $\beta_k \approx \beta(t)\, \Delta t$. :citet:`Anderson.1982` đã chứng minh rằng một quá trình như vậy được đảo ngược từ $t = 1$ về $t = 0$ bởi các bước $\mathbf{x} \leftarrow \mathbf{x} - [\mathbf{f} - g^2 \nabla \log p_t(\mathbf{x})]\, \Delta t + g \sqrt{\Delta t}\, \mathbf{z}$ khi $\Delta t \to 0$: ở giới hạn đó, quá trình ngược có cùng phân phối biên $p_t$ tại mọi thời điểm như quá trình thuận. Các bài báo viết quá trình đảo ngược dưới dạng một SDE chạy ngược thời gian,

<!--en:82da04d9-->
trong đó $d\bar{\mathbf{W}}$ biểu thị lượng nhiễu mới được bơm vào ở mỗi bước lùi. Vì sao hai phương trình này lại có cùng phân phối biên? Hai bước lùi của chúng chênh nhau một lượng $\tfrac12 g^2 \nabla \log p_t\, \Delta t + g \sqrt{\Delta t}\, \mathbf{z}$ – chính là một bước Langevin kích thước $h = g^2 \Delta t$ trên $p_t$, mà bước Langevin thì giữ nguyên phân phối $p_t$: đó lại là phép tách bước tổ tiên nhưng ở chế độ thời gian liên tục. Với đường đi VP, phương trình ODE ở bên phải có $\mathbf{u}_t = -\tfrac12 \beta(t)\, (\mathbf{x} + \nabla \log p_t)$, tức chính là ODE dòng xác suất :eqref:`eq_diffusion-flow-ode` của đường đi đó. Khi ấy các bước đảo ngược viết thành $\mathbf{x} + \tfrac12 \beta(t) \Delta t\, \mathbf{x} + \beta(t) \Delta t\, \nabla \log p_t + \sqrt{\beta(t) \Delta t}\, \mathbf{z}$, trùng với bước tổ tiên đã khai triển khi đặt $\beta = \beta(t)\, \Delta t$: đến bậc nhất, chuỗi tổ tiên chính là phép rời rạc hóa đơn giản nhất của SDE ngược – phương pháp Euler–Maruyama (:numref:`sec_mdl-euler-maruyama`). Nằm giữa ODE (không bơm thêm nhiễu) và SDE là cả một họ bộ lấy mẫu có cùng phân phối biên: bộ lấy mẫu bơm càng nhiều nhiễu thì số hạng hàm điểm trong thành phần trôi càng mạnh để kéo phần phương sai dôi thêm quay trở lại (:numref:`sec_mdl-time-reversal`, :numref:`fig_mdl-dyn-lambda-family`).

<!--en:7cf3032f-->
Hàm `ancestral_sample` thực hiện bước cập nhật chính xác chứ không dùng dạng xấp xỉ bậc nhất, áp dụng được trên bất kỳ đường đi nào và với bất kỳ bộ dự đoán `pred(x, alpha, sigma) -> (x0, eps)` nào. Nó di chuyển tới kỳ vọng của $\mathbf{x}_s$ khi biết $\mathbf{x}_t$ và $\hat{\mathbf{x}}_0$, rồi cộng nhiễu có phương sai $\sigma_t^2 - (\alpha_t/\alpha_s)^2 \sigma_s^2$ của bước thuận từ $s$ lên $t$ (chính là $\beta$ trên đường đi VP).

<!--en:77c5d3dd-->
Ta chạy hai trăm bước của chuỗi với mô hình nhiễu từ cùng $2{,}000$ điểm khởi đầu như dòng ODE. Ho và cộng sự dùng tới một nghìn bước cho ảnh, nhưng trên mặt phẳng thì hai trăm bước đã là quá đủ.

<!--en:a12f50ed-->
Chuỗi khôi phục cả ba mode với đúng trọng số trong phạm vi sai số lấy mẫu của $2{,}000$ điểm, đồng thời tỷ lệ điểm lạc giữ ở mức khoảng một phần trăm hoặc thấp hơn, tương đương kết quả của dòng ODE ở mức một trăm bước.

<!--en:05668a05-->
## Mẫu sinh từ hai bộ lấy mẫu

<!--en:33d87545-->
Cho tới nay mỗi bộ lấy mẫu mới chỉ chạy một lần trên $2{,}000$ điểm – quá ít để phân biệt sai số của mạng với biến động ngẫu nhiên của lần rút mẫu. Bây giờ ta so sánh mạng với bộ tiên tri dưới những điều kiện hệt nhau: $20{,}000$ điểm khởi đầu, hai trăm bước tổ tiên của mô hình nhiễu và một trăm bước Euler của mô hình vận tốc, mỗi phép chạy được lặp lại với `oracle` thay cho mạng từ đúng các điểm khởi đầu đó và (đối với chuỗi tổ tiên) dùng đúng dãy nhiễu bơm vào ở từng bước. Khi ấy mọi khác biệt giữa hàng của mạng và hàng của bộ tiên tri đều hoàn toàn do mạng gây ra. Ở kích thước mẫu này, mỗi trọng số mode có sai số chuẩn khoảng $0.0035$. Ô mã đồng thời đếm số điểm khởi đầu mà mạng và bộ tiên tri đưa tới hai mode khác nhau.

<!--en:294cc471-->
Ở cả hai bộ lấy mẫu, mạng đã huấn luyện và bộ tiên tri chính xác chỉ đưa $0.2\%$ đến $0.5\%$ trong tổng số 20 000 điểm khởi tạo về khác mode nhau, và mọi trọng số mode của mạng đều nằm trong phạm vi $0.004$ quanh phép chạy bộ tiên tri ghép cặp (tương đương sai số chuẩn nhị thức $\approx 0.0035$). Cả hai bộ lấy mẫu cũng khớp độ trải của dữ liệu thật (trong phạm vi $0.01$) và tỷ lệ điểm lạc ($\approx 1.1\%$, tức phần đuôi Gauss nằm ngoài $3s$).

<!--en:04b63e24-->
Ở mức 100–200 bước trên mô hình hỗn hợp, ODE tất định và chuỗi tổ tiên ngẫu nhiên đạt độ chính xác phân phối gần như hệt nhau. Chúng khác nhau ở các tính chất cấu trúc: ODE dòng xác suất xác định một song ánh tất định, khả nghịch giữa nhiễu $\mathbf{x}_1$ và dữ liệu $\mathbf{x}_0$, cho phép nội suy tiềm ẩn và tính hợp lý chính xác, trong khi chuỗi tổ tiên bơm nhiễu Langevin có khả năng làm dịu sai số rời rạc hóa hoặc sai số hàm điểm dọc quỹ đạo (:numref:`sec_diffusion-samplers`). :numref:`tab_diffusion_models` tóm tắt cách các mô hình sinh tiêu biểu của chương này kết hợp một đường đi, một mục tiêu hồi quy và một bộ lấy mẫu.

<!--en:7f7788bc-->
:Các mô hình trong chương này: mục tiêu và đường đi dùng để huấn luyện mạng, cùng bộ lấy mẫu dùng để sinh dữ liệu.

<!--en:49e62904-->
| mô hình | mục tiêu và đường đi | bộ lấy mẫu | vị trí |

<!--en:ba306d9b-->
| mô hình hàm điểm khử nhiễu | hàm điểm $-\boldsymbol\epsilon/\sigma$ tại một mức nhiễu | động lực học Langevin | :numref:`sec_diffusion-denoising` |

<!--en:10c9ea6d-->
| mạng hàm điểm có điều kiện theo nhiễu | hàm điểm tại từng bậc của thang trên đường đi VE, nhân trọng số $\tilde\sigma^2$ | động lực học Langevin tôi luyện | :numref:`sec_diffusion-gaussian-paths` |

<!--en:722fa829-->
| DDPM | $\boldsymbol\epsilon$ trên đường đi VP | chuỗi tổ tiên hoặc ODE dòng xác suất | :numref:`sec_diffusion-gaussian-paths`, tại đây |

<!--en:b4f11a93-->
| khớp dòng, dòng chỉnh lưu | $\boldsymbol\epsilon - \mathbf{x}_0$ trên đường đi tuyến tính | các bước Euler trên ODE dòng xác suất | :numref:`sec_diffusion-gaussian-paths`, tại đây |

<!--en:23f12ad9-->
| dự đoán $\mathbf{v}$ | $\mathbf{v}$ trên đường đi cosin | một trong hai bộ lấy mẫu trên | :numref:`sec_diffusion-gaussian-paths`, :numref:`sec_diffusion-design-space` |

<!--en:7a36f1cc-->
| EDM | điểm sạch trên đường đi VE, co giãn theo từng mức nhiễu | bộ giải bậc hai cho ODE dòng xác suất | :numref:`sec_diffusion-samplers`, :numref:`sec_diffusion-design-space` |

<!--en:c622172e-->
Trong :numref:`sec_diffusion-images`, ta chuyển từ không gian hai chiều sang ảnh cỡ $28 \times 28$, nơi không còn bộ tiên tri chính xác nào và mỗi lần đánh giá hàm đều đòi hỏi một lượt truyền xuôi qua mạng U-Net tích chập.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:5d8ea303-->
Vận tốc biên $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon \mid \mathbf{x}_t = \mathbf{x}]$ thỏa mãn phương trình liên tục $\partial_t p_t + \nabla \cdot (p_t \mathbf{u}_t) = 0$ cùng với mật độ biên $p_t$, nên việc tích phân ODE dòng xác suất $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ từ $t = 1$ về $t = 0$ sẽ vận chuyển $\mathcal{N}(\mathbf{0}, \mathbf{I})$ sang $p_0$ đồng thời bảo toàn trọng số của các mode. Mặc dù một bước Euler duy nhất từ $t = 1$ về $t = 0$ ép mọi điểm khởi đầu co sập về kỳ vọng dữ liệu $\mathbb{E}[\mathbf{x}_0]$, việc chuyển sang hệ tọa độ co giãn $\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$ và $\bar\sigma = \sigma_t/\alpha_t$ đưa mọi đường đi Gauss về chung một phương trình ODE $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$ có bước cập nhật Euler là $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \hat{\boldsymbol\epsilon}$. Xấp xỉ đến bậc nhất theo phương sai bước $\beta$, bước tổ tiên ngẫu nhiên của DDPM phân rã thành bước Euler của dòng xác suất này cộng với một bước Langevin trên $p_t$, tương ứng với phép rời rạc hóa Euler–Maruyama của SDE ngược thời gian của Anderson.

<!--en:2294243a-->
## Bài tập

<!--en:0c014eac-->
1. **Một bước tính trong hai hệ tọa độ.**
    1. Trên đường đi tuyến tính, hãy chứng minh rằng bước cập nhật $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \hat{\boldsymbol\epsilon}$ trùng với bước Euler $\mathbf{x}_t - (t - s)\, \mathbf{u}_t(\mathbf{x}_t)$ theo biến $t$.
    1. Giả sử dữ liệu chỉ gồm một điểm duy nhất $\mathbf{x}_0 = \mathbf{0}$ trên đường đi Gauss bất kỳ. Hãy chứng minh rằng $\hat{\boldsymbol\epsilon} = \mathbf{x}/\sigma_t$, quỹ đạo chính xác đi qua $\mathbf{x}_t$ là $\mathbf{x}_s = (\sigma_s/\sigma_t)\, \mathbf{x}_t$, và bước cập nhật ở câu trên bám chính xác quỹ đạo đó với mọi $s < t$.
    1. Trên đường đi VP, vận tốc biên của dữ liệu này là $\mathbf{u}_t(\mathbf{x}) = (\dot\sigma_t/\sigma_t)\, \mathbf{x}$, với $d\sigma_t^2/dt = \beta(t)\, \alpha_t^2$ và $\beta(t) = 0.1 + 19.9\, t$. Hãy thực hiện một bước từ $t = 0.5$ (nơi $\alpha_t \approx 0.28$ và $\sigma_t \approx 0.96$) về $s = 0.1$ (nơi $\sigma_s \approx 0.32$). Bước Euler theo $t$ nhân $\mathbf{x}$ với hệ số bao nhiêu, trong khi hệ số đúng phải là bao nhiêu? Kết quả này gợi ý điều gì về hệ tọa độ mà một bộ lấy mẫu ít bước nên làm việc?
   :exlabel:`ex_integration-coordinates`

<!--en:ef6c7b02-->
1. **Bước tổ tiên đến bậc nhất cho dữ liệu Gauss.** ● Giả sử dữ liệu có phân phối $\mathcal{N}(\mathbf{0}, v_0 \mathbf{I})$, sao cho trên đường đi VP ta có $p_t = \mathcal{N}(\mathbf{0}, v_t \mathbf{I})$ với $v_t = \alpha_t^2 v_0 + \sigma_t^2$.
    1. Hãy chứng minh rằng một bước tổ tiên :eqref:`eq_diffusion-ancestral-score` từ $t$ về $s$ dùng hàm điểm chính xác và $\beta = 1 - \alpha_t^2/\alpha_s^2$ sẽ ánh xạ $p_t$ thành $\mathcal{N}\big(\mathbf{0}, (v_s + \delta)\mathbf{I}\big)$ với $\delta = \beta^2 (1/v_t - 1)/(1 - \beta)$.
    1. Với dữ liệu nào thì bước cập nhật này chính xác tuyệt đối? Phương sai thu được là quá lớn hay quá nhỏ đối với dữ liệu hẹp hơn phân phối Gauss chuẩn tắc, chẳng hạn một thành phần của mô hình hỗn hợp với $v_0 = 0.25$?
    1. Sai số tích lũy dọc theo toàn bộ chuỗi thay đổi thế nào khi lưới thời gian được làm mịn gấp đôi số bước, mỗi bước có $\beta$ giảm đi khoảng một nửa?
   :exlabel:`ex_gaussian-paths-ancestral-first-order`

<!--en:62048611-->
1. **Kích thước bước và tính Gauss của quá trình đảo ngược.** ● Chuỗi tổ tiên sử dụng các phép chuyển tiếp Gauss, vốn chỉ có cơ sở khi bước nhảy đủ nhỏ. Bài toán này định lượng xem nhỏ tới mức nào. Ký hiệu $\sigma_{t|s}^2 = \sigma_t^2 - (\alpha_t/\alpha_s)^2 \sigma_s^2$ là phương sai của bước thuận từ $s$ lên $t > s$.
    1. Hãy chứng minh rằng phép đảo ngược chính xác là phân phối hỗn hợp $q(\mathbf{x}_s \mid \mathbf{x}_t) = \mathbb{E}_{\mathbf{x}_0 \mid \mathbf{x}_t}\big[q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)\big]$ có ma trận hiệp phương sai $\tau^2 \mathbf{I} + c^2\, \textrm{Cov}[\mathbf{x}_0 \mid \mathbf{x}_t]$, trong đó $\tau^2 = \sigma_{t|s}^2 \sigma_s^2/\sigma_t^2$ là phương sai của $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ và $c = \alpha_s \sigma_{t|s}^2/\sigma_t^2$ là hệ số của $\mathbf{x}_0$ trong kỳ vọng của nó.
    1. Xét dữ liệu nhận hai giá trị $\pm 1$ với xác suất bằng nhau trong không gian một chiều và xét $x_t = 0$. Hãy chứng minh rằng phân phối đảo ngược là hỗn hợp đều của $\mathcal{N}(\pm c, \tau^2)$, có hai mode khi và chỉ khi $\zeta^2 = c^2/\tau^2$ lớn hơn một, đồng thời $\zeta^2 = \alpha_s^2 \sigma_{t|s}^2 / (\sigma_t^2 \sigma_s^2)$. Đại lượng $\zeta$ co nhỏ ra sao khi bước thời gian $t - s$ được chia mịn dần?
    1. Hãy tính $\zeta$ trên đường đi VP từ $t = 0.5$ về $s = 0.495$, $0.45$ và $0.3$, cũng như cho một bước duy nhất từ $t = 0.3$ về $s = 0$. Những phép đảo ngược nào có hai mode? Trong trường hợp cuối cùng, một phép chuyển tiếp Gauss với kỳ vọng tối ưu sẽ sinh ra phân phối gì tại $x_t = 0$, trong khi phân phối đúng cần sinh ra là gì?
   :exlabel:`ex_gaussian-paths-gaussian-reversal`

<!--en:b637d11e-->
1. [code] **Thời điểm cam kết mode.** ● Mẫu sinh quyết định mode của nó vào thời điểm nào dọc theo đường đi? :citet:`Biroli.Bonnaire.deBortoli.ea.2024` đo thời điểm này bằng kỹ thuật nhân bản: xuất phát từ một điểm thuộc $p_t$, chạy hai bản sao của chuỗi ngược với nhiễu độc lập rồi ghi nhận xem chúng có kết thúc ở cùng một mode hay không.
    1. Hãy rút $2{,}000$ điểm sạch, nhiễu hóa chúng tới $\mathbf{x}_t$ trên đường đi VP tại $t = 0.9, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1$, rồi từ mỗi điểm chạy hai bản sao của `ancestral_sample(pred_eps, x_t, vp, steps, t_start=t)` với khoảng $200\, t$ bước. Hãy vẽ đồ thị tỷ lệ $\varphi(t)$ các cặp có điểm cuối cùng gần một tâm mode nhất. Khi $t \to 1$, $\varphi$ tiến về giá trị nào, và vì sao?
    1. Gọi $\Lambda$ là trị riêng lớn nhất của ma trận hiệp phương sai dữ liệu. Biroli và cộng sự định nghĩa thời điểm phân nhánh bằng điều kiện $\alpha_t^2 \Lambda = 1$, nơi tín hiệu dọc theo phương chính hàng đầu không còn áp đảo nhiễu nữa. Hãy tính thời điểm này cho mô hình hỗn hợp rồi đối chiếu với đường cong thu được cũng như với thang tôi luyện trong :numref:`sec_diffusion-gaussian-paths` – nơi các mức nhiễu thô quyết định trọng số các mode. Bài tập :exref:`ex_mdl-flow-matching-transport-late-decisions` của :numref:`sec_mdl-flow-matching-transport` và Bài tập :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging` của :numref:`sec_mdl-fokker-planck-probability-flow` giải quyết cùng câu hỏi đó cho hai mode trong không gian một chiều.
   :exlabel:`ex_gaussian-paths-commitment-time`

<!--en:f35e681c-->
1. **Cùng tỷ số, cùng dòng.** ● Xét hai đường đi Gauss có các hệ số liên hệ bởi $\alpha^B_t = c_t\, \alpha^A_t$ và $\sigma^B_t = c_t\, \sigma^A_t$ với một hàm dương trơn $c_t$, sao cho chúng có cùng log-SNR tại mọi thời điểm.
    1. Hãy chứng minh rằng $p^B_t(\mathbf{y}) = c_t^{-d}\, p^A_t(\mathbf{y}/c_t)$. Hãy dùng đồng nhất thức hàm điểm – vận tốc của :numref:`sec_diffusion-gaussian-paths`, $\mathbf{u}_t(\mathbf{x}) = (\dot\alpha_t/\alpha_t)\, \mathbf{x} - \big(\sigma_t \dot\sigma_t - \sigma_t^2 \dot\alpha_t/\alpha_t\big) \nabla \log p_t(\mathbf{x})$, để suy ra $\mathbf{u}^B_t(\mathbf{y}) = (\dot c_t / c_t)\, \mathbf{y} + c_t\, \mathbf{u}^A_t(\mathbf{y}/c_t)$. Từ đó kết luận rằng các quỹ đạo của ODE dòng xác suất liên hệ với nhau qua $\mathbf{y}_t = c_t\, \mathbf{x}_t$.
    1. Giả sử $\tau(t)$ là hàm đồng biến tăng. Hãy chứng minh rằng đường đi $p_{\tau(t)}$ được sinh bởi trường vận tốc $\dot\tau(t)\, \mathbf{u}_{\tau(t)}$ với cùng tập quỹ đạo như $\mathbf{u}$.
    1. Hãy tìm phép đổi biến thời gian $\tau(t)$ sao cho đường đi cosin $(\cos\frac{\pi\tau}{2}, \sin\frac{\pi\tau}{2})$ tại thời điểm $\tau(t)$ có cùng log-SNR với đường đi tuyến tính tại thời điểm $t$, đồng thời chỉ ra rằng $c_t = 1/\sqrt{(1 - t)^2 + t^2}$. Phép co giãn này đạt cực đại ở đâu dọc theo đường đi?
    1. ODE dòng xác suất của đường đi cosin tác động thế nào lên dữ liệu có phân phối $\mathcal{N}(\mathbf{0}, \mathbf{I})$, và vì sao? Còn ODE của đường đi tuyến tính tác động thế nào lên cùng dữ liệu đó?
   :exlabel:`ex_gaussian-paths-same-ratio-same-flow`

<!--en:709ed053-->
[Thảo luận](https://d2l.discourse.group/t/36889)

<!--en:b17891ec-->
Tích phân ngược thời gian: ODE và chuỗi tổ tiên<br>**phương trình liên tục · ODE dòng xác suất · bước Euler và kỳ vọng dữ liệu · tọa độ bất biến đường đi · chuỗi tổ tiên và SDE ngược**

<!--en:acdd0d69-->
::: {.slide title="Vì sao đi theo trường vận tốc khôi phục đúng trọng số mode"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:28a851ed-->
- **Thất bại của Langevin cố định mức nhiễu:** Hàm điểm cục bộ $\nabla\log p(\mathbf{x})$ giữ $p$ làm phân phối dừng một khi đã đạt tới, nhưng không tạo được thông lượng toàn cục vượt qua các thung lũng sâu $10\text{--}12$ nat ngăn cách giữa các mode.

<!--en:e9eb191e-->
- **Vận chuyển liên tục từ tiên nghiệm đã biết:** Tích phân ngược thời gian vận chuyển phân phối tiên nghiệm đã biết $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ một cách liên tục dọc theo $p_t$ về tới $p_0$.

<!--en:d51d7799-->
- **Bảo toàn khối lượng xác suất:** Vì không có quỹ đạo nào sinh thêm hay mất đi, tỷ lệ điểm khởi đầu Gauss rơi vào mode $k$ bằng đúng $\pi_k$.

<!--en:98b92a54-->
::: {.slide title="Hai bộ dự đoán đã huấn luyện và bộ tiên tri chính xác"}

<!--en:5e7332f1-->
[Thiết lập thực nghiệm]{.kicker}

<!--en:29220287-->
Để tách bạch sai số rời rạc hóa với sai số xấp xỉ của mạng nơ-ron, ta đối chiếu hai mô hình `TimeMLP(256, 3)` đã huấn luyện với `oracle` chính xác của mô hình hỗn hợp:

<!--en:78aeab7a-->
- **Mạng vận tốc đường đi tuyến tính (`ema_v`):** Huấn luyện trên $\boldsymbol\epsilon - \mathbf{x}_0$ dọc theo $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$; chạm sàn vận tốc lý thuyết ($\approx 4.91$).

<!--en:e7103092-->
- **Mạng nhiễu đường đi VP (`ema_eps`):** Huấn luyện trên $\boldsymbol\epsilon$ dọc theo lịch bảo toàn phương sai; chạm sàn nhiễu lý thuyết ($\approx 0.54$).

<!--en:578bde99-->
- **Bộ tiên tri hậu nghiệm chính xác (`oracle`):** Tính kỳ vọng hậu nghiệm hỗn hợp dạng đóng $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ tại mọi $(\mathbf{x}, \alpha_t, \sigma_t)$.

<!--en:81bee7cd-->
::: {.slide title="Bảo toàn khối lượng và phương trình liên tục"}

<!--en:5ebecffe-->
[Vận chuyển xác suất]{.kicker}

<!--en:18c20a3a-->
- **Vector thông lượng khối $\mathbf{J}_t = p_t(\mathbf{x})\mathbf{u}_t(\mathbf{x})$:** Đo khối lượng xác suất đi qua một đơn vị diện tích trong một đơn vị thời gian; đối của độ phân kỳ là tốc độ tăng mật độ.

<!--en:8cd80059-->
- **Định lý vận chuyển biên chính xác:** Nếu $(p_t, \mathbf{u}_t)$ thỏa mãn phương trình liên tục thì các hạt xuất phát từ $\mathbf{x}_1 \sim p_1$ và tiến hóa theo $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ có mật độ biên chính xác $\mathbf{x}_t \sim p_t$ với mọi $t \in [0, 1]$.

<!--en:5a7e8b25-->
::: {.slide title="Chứng minh: vận tốc biên thỏa mãn phương trình liên tục"}

<!--en:bd547dcc-->
[Từ các đám mây có điều kiện đến mật độ biên]{.kicker}

<!--en:5476d0df-->
- **Bước 1: Bảo toàn có điều kiện:** Với mỗi $\mathbf{x}_0$ cố định, đám mây Gauss $p_t(\mathbf{x} \mid \mathbf{x}_0)$ thỏa mãn $\partial_t p_t(\mathbf{x} \mid \mathbf{x}_0) = -\nabla \cdot \big(p_t(\mathbf{x} \mid \mathbf{x}_0)\mathbf{u}_t(\mathbf{x} \mid \mathbf{x}_0)\big)$.

<!--en:12a5ca55-->
- **Bước 2: Lấy trung bình bằng quy tắc Bayes:** Áp dụng $p(\mathbf{x}_0)p_t(\mathbf{x} \mid \mathbf{x}_0) = p_t(\mathbf{x})p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$ để đặt $p_t(\mathbf{x})$ ra ngoài kỳ vọng, thu được $\partial_t p_t = -\nabla \cdot (p_t\mathbf{u}_t)$ nhờ tính tuyến tính.

<!--en:c0ff42dd-->
::: {.slide title="Vì sao quỹ đạo ODE không cắt nhau như các đường thẳng có điều kiện"}

<!--en:239731d1-->
[Hình học của ODE dòng xác suất]{.kicker}

<!--en:d7717dce-->
- **Các đường thẳng có điều kiện cắt nhau khắp nơi:** Các dây cung thẳng $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol\epsilon$ xuất phát từ các mode khác nhau giao cắt khắp $\mathbb{R}^d \times (0, 1)$.

<!--en:9da3e09a-->
- **Các quỹ đạo ODE biên không bao giờ giao nhau:** Vì $\mathbf{u}_t(\mathbf{x})$ gán duy nhất một vector vận tốc cho mỗi $(\mathbf{x}, t)$, tính duy nhất nghiệm Picard–Lindelöf uốn các quỹ đạo tránh mọi giao điểm, tạo nên một song ánh trơn $\mathcal{N}(\mathbf{0}, \mathbf{I}) \leftrightarrow p_0$.

<!--en:fc540905-->
::: {.slide title="Phương pháp Euler và hiện tượng suy sập về kỳ vọng khi chỉ đi một bước"}

<!--en:f8432f18-->
[Rời rạc hóa ODE dòng xác suất]{.kicker}

<!--en:183fe896-->
- **Rời rạc hóa Euler:** $\mathbf{x}_{t_{k-1}} = \mathbf{x}_{t_k} - \frac{1}{K}\mathbf{u}_{t_k}(\mathbf{x}_{t_k})$ qua $K$ bước.

<!--en:c60ce480-->
- **Vì sao $K = 1$ suy sập trên dữ liệu tổng quát:** Tại $t = 1$, biến $\mathbf{x}_1 = \boldsymbol\epsilon$ độc lập với $\mathbf{x}_0$, nên kỳ vọng hậu nghiệm bằng kỳ vọng dữ liệu toàn cục $\mathbb{E}[\mathbf{x}_0]$ và một bước nhảy Euler duy nhất đưa **mọi điểm khởi đầu** về $\mathbb{E}[\mathbf{x}_0] = (-0.50, -0.70)$.

<!--en:ab9a783f-->
::: {.slide title="Lần theo năm điểm khởi đầu qua 1, 10 và 100 bước Euler"}

<!--en:c3906c83-->
[Quỹ đạo của trường vận tốc chính xác]{.kicker}

<!--en:fc7bd0f5-->
Tích phân trường hỗn hợp chính xác `mix.velocity` từ năm điểm khởi đầu cố định gồm gốc tọa độ $(0, 0)$ cùng $(\pm 1.5, 0), (0, \pm 1.5)$ minh họa cách độ cong nhiều bước phân hoạch phân phối tiên nghiệm:

<!--en:5ffa2c6d-->
- **1 bước:** Cả năm điểm khởi đầu cùng suy sập về $\mathbb{E}[\mathbf{x}_0] = (-0.50, -0.70)$ nằm giữa thung lũng trống không có dữ liệu.

<!--en:cc9c734c-->
- **10 so với 100 bước:** Ở mức 10 bước, mọi quỹ đạo đều đã cam kết vào một mode (cách điểm cuối của 100 bước trong khoảng $\approx 0.2$, hơi lệch nhẹ về phía kỳ vọng toàn cục).

<!--en:8f664d33-->
- **Các miền hút bảo toàn khối lượng:** Ba trong năm điểm khởi đầu (gồm cả gốc tọa độ) chảy vào mode nặng nhất ($\pi_1 = 0.5$ tại $(-2.5, -1.5)$), trong khi $(1.5, 0)$ chảy về mode 2 và $(0, 1.5)$ chảy về mode 3.

<!--en:d7075b8c-->
::: {.slide title="Tọa độ bất biến theo đường đi: co giãn theo α_t"}

<!--en:8278fb79-->
[Thống nhất tích phân ODE qua các lịch nhiễu]{.kicker}

<!--en:ba7a3e65-->
- **Tọa độ VE vạn năng (Karras và cộng sự, 2022):** Chia $\mathbf{x}_t$ cho $\alpha_t$ kèm tỷ số nhiễu $\bar\sigma_t = \sigma_t/\alpha_t = e^{-\lambda_t/2}$ giúp triệt tiêu thành phần trôi tuyến tính để mọi đường đi đều tuân theo $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$.

<!--en:23682afb-->
- **Bước cập nhật Euler bất biến đường đi (= DDIM tại $\eta = 0$):** Bước từ $\bar\sigma_t$ sang $\bar\sigma_s$ rồi nhân với $\alpha_s$ cho công thức $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$.

<!--en:beb70719-->
::: {.slide title="Lập trình lấy mẫu ODE bất biến theo đường đi"}

<!--en:9e22d402-->
[Bộ dự đoán vạn năng và vòng lặp Euler]{.kicker}

<!--en:f9e034f5-->
Kết hợp `make_pred` (ánh xạ đầu ra của bất kỳ mạng nào sang $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ tại mức log-SNR tương ứng) với `ode_sample` cho phép mọi bộ giải tích phân mọi mô hình đã huấn luyện trên bất kỳ lịch nhiễu nào:

<!--en:e33a1273-->
- **Xử lý nhiễu thuần túy ($\alpha_1 = 0, \bar\sigma_1 = \infty$):** Tại $t = 1$ trên đường đi tuyến tính, $\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$ tiến ra vô cùng, nhưng công thức cập nhật $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ chỉ cần $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ tính tại $(\mathbf{x}_1, \alpha_1 = 0, \sigma_1 = 1)$.

<!--en:9ba36eb3-->
- **Vì sao mô hình nhiễu cần $\alpha_1 > 0$:** Do mục tiêu `'eps'` khôi phục $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t\hat{\boldsymbol\epsilon})/\alpha_t$ nên không thể xuất phát tại $\alpha_1 = 0$; trên đường đi VP, $\alpha_1 \approx 0.007 > 0$.

<!--en:0f6ba40c-->
- **Tương đương trên đường đi tuyến tính:** Thay $\alpha_s = 1 - s$ và $\sigma_s = s$ cho ta $\mathbf{x}_s = (1 - s)\hat{\mathbf{x}}_0 + s\hat{\boldsymbol\epsilon} = \mathbf{x}_t - (t - s)(\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0)$, trùng khít với bước Euler tường minh theo $t$.

<!--en:434a9f80-->
- **Chính xác tuyệt đối trên dữ liệu 1 điểm:** Khác với Euler theo $t$ trên đường đi VP, công thức $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ tích phân dữ liệu một điểm với sai số rời rạc hóa bằng không ở mọi kích thước bước.

<!--en:0cf4e516-->
::: {.slide title="Lấy mẫu từ trường vận tốc đã học với 1, 10, 100 bước"}

<!--en:4c78025d-->
[Hội tụ ODE thực nghiệm]{.kicker}

<!--en:2ca2669f-->
Chạy `ode_sample` trên mạng vận tốc tuyến tính đã huấn luyện `ema_v` từ $2{,}000$ điểm khởi đầu Gauss cho thấy sai số rời rạc hóa tiêu biến dần khi $K$ tăng:

<!--en:31673eb0-->
::: {.slide title="Tách bạch sai số rời rạc hóa với sai số mạng"}

<!--en:a90dec1f-->
[Phân tích phép chạy 10 bước so với 100 bước]{.kicker}

<!--en:07c50e5b-->
- **10 bước Euler (MLP đã huấn luyện so với bộ tiên tri chính xác):** Cả hai đều thu hẹp độ trải nội mode ($0.45$ và $0.46$ so với $0.48\text{--}0.49$ của dữ liệu thật), chứng tỏ hiện tượng thu hẹp đến từ rời rạc hóa của bộ giải chứ không phải lỗi mạng. Tỷ lệ điểm lạc tăng lên $\approx 3\%$ (mạng) và $2\text{--}3\%$ (bộ tiên tri) so với mức $1.1\text{--}1.5\%$ của dữ liệu.

<!--en:47e7cf2d-->
- **100 bước Euler:** Khớp trọng số mode của dữ liệu thật trong phạm vi sai số lấy mẫu, khớp cả độ trải ($0.48$) lẫn tỷ lệ điểm lạc ($\approx 1.3\%$).

<!--en:9d392751-->
::: {.slide title="Lấy mẫu tổ tiên DDPM: phân rã bậc nhất"}

<!--en:29f6544b-->
[Chuỗi Markov ngược ngẫu nhiên]{.kicker}

<!--en:bd265ff0-->
- **Khai triển bậc nhất ($1/\sqrt{1-\beta} \approx 1 + \beta/2$):** Tách số hạng trôi trong bước ngược của DDPM làm lộ ra hai phép cập nhật diễn ra đồng thời.

<!--en:32226540-->
- **Bản chất cấu trúc:** Mỗi bước tổ tiên bằng **1 bước Euler của ODE dòng xác suất** (vận chuyển $p_t \to p_s$) cộng với **1 bước MCMC Langevin** (dập tắt các sai số trôi lạc hướng).

<!--en:72ff9031-->
::: {.slide title="Thời gian liên tục: SDE ngược so với ODE dòng xác suất"}

<!--en:858e602e-->
[Định lý đảo ngược thời gian của Anderson (1982)]{.kicker}

<!--en:a36fd7ae-->
- **SDE ngược thời gian (ngẫu nhiên):** Được rời rạc hóa bởi chuỗi tổ tiên của DDPM; nhiễu Brown mới $g(t)\,d\bar{\mathbf{W}}$ liên tục pha trộn các quỹ đạo và làm dịu sai số hàm điểm.

<!--en:70b7777f-->
- **ODE dòng xác suất (tất định):** Bỏ số hạng $g\,d\bar{\mathbf{W}}$ và giảm một nửa hệ số hàm điểm ($g^2 \to \frac{1}{2}g^2$) để xác định một song ánh khả nghịch $\mathbf{x}_1 \leftrightarrow \mathbf{x}_0$ có cùng chính xác các phân phối biên $p_t(\mathbf{x})$.

<!--en:98e69a0e-->
::: {.slide title="Đối chuẩn ghép cặp: 20 000 điểm khởi đầu so với bộ tiên tri chính xác"}

<!--en:f8a88645-->
[Chuỗi tổ tiên so với ODE dòng xác suất]{.kicker}

<!--en:d2bf15aa-->
Ta chạy $200$ bước tổ tiên (`ema_eps` trên VP) và $100$ bước ODE Euler (`ema_v` trên đường đi tuyến tính) từ $20{,}000$ điểm khởi đầu Gauss dùng chung $\mathbf{x}_1$, ghép cặp với các lượt chạy `oracle` chính xác dùng cùng điểm khởi đầu và cùng nhiễu bơm vào:

<!--en:bf6d6c11-->
::: {.slide title="So sánh bộ lấy mẫu ODE và bộ lấy mẫu tổ tiên trên mô hình hỗn hợp"}

<!--en:5c0bad45-->
[Diễn giải thí nghiệm 20 000 mẫu]{.kicker}

<!--en:fbc777c4-->
Với $N = 20{,}000$ mẫu, sai số chuẩn nhị thức trên mỗi trọng số mode là $\sqrt{w(1-w)/N} \approx 0.0035$, cho phép kiểm định sắc bén độ chính xác phân phối:

<!--en:61dff380-->
- **Bất đồng mode dưới 1% so với bộ tiên tri chính xác:** Trên $99.5\%$ đến $99.8\%$ trong số $20{,}000$ điểm khởi đầu, mạng nơ-ron đã huấn luyện và kỳ vọng hậu nghiệm giải tích chính xác đưa quỹ đạo tới **cùng một mode**.

<!--en:bfbca854-->
- **Trọng số mode nằm trong biên nhiễu lấy mẫu:** Cả chuỗi tổ tiên 200 bước lẫn ODE Euler 100 bước đều khớp trọng số mode của bộ tiên tri trong phạm vi $\le 0.004$ ($\approx 1\,\mathrm{SE}$), khớp độ trải nội mode trong phạm vi $0.01$ và khớp tỷ lệ điểm lạc ($\approx 1.1\%$).

<!--en:37500ae2-->
- **Ánh xạ tất định so với hiệu chỉnh ngẫu nhiên:** ODE ánh xạ tất định mỗi $\mathbf{x}_1$ ban đầu tới duy nhất một $\mathbf{x}_0$ (cho phép nghịch đảo và nội suy tiềm ẩn ở §{sec_diffusion-samplers}), trong khi chuỗi tổ tiên bơm nhiễu Langevin ở mọi bước.

<!--en:aef88098-->
::: {.slide title="Tổng hợp: các mô hình sinh trong §{num:chap_diffusion}"}

<!--en:52fa418b-->
[Thống nhất đường đi, mục tiêu và bộ lấy mẫu]{.kicker}

<!--en:0d4afdef-->
Mọi mô hình khuếch tán và khớp dòng trong tài liệu đều được xác định bởi ba lựa chọn mô-đun: đường đi thuận, mục tiêu hồi quy và bộ tích phân ngược:

<!--en:ffcd8459-->
| Họ mô hình | Đường đi thuận | Mục tiêu huấn luyện | Bộ lấy mẫu ngược | Mục tương ứng |

<!--en:aad6e6bc-->
| **DSM một mức nhiễu** | Làm mờ cố định $\mathbf{x}_0 + \sigma\boldsymbol\epsilon$ | Hàm điểm $-\boldsymbol\epsilon/\sigma$ | MCMC Langevin với $\sigma$ cố định | §{sec_diffusion-denoising} |

<!--en:93922094-->
| **NCSN** (Song và Ermon, 2019) | Thang hình học VE $\tilde\sigma_i$ | Hàm điểm $-\boldsymbol\epsilon/\tilde\sigma_i$ (trọng số $\tilde\sigma_i^2$) | Thang Langevin tôi luyện | §{sec_diffusion-gaussian-paths} |

<!--en:b77bb6a7-->
| **DDPM** (Ho và cộng sự, 2020) | VP với $\beta$ tuyến tính ($\alpha_t^2 + \sigma_t^2 = 1$) | Nhiễu $\boldsymbol\epsilon$ | Chuỗi tổ tiên (SDE ngược) | §{sec_diffusion-gaussian-paths}–§{num:sec_diffusion-integration} |

<!--en:8c841b56-->
| **Khớp dòng / dòng chỉnh lưu** | Tuyến tính $(1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ | Vận tốc $\boldsymbol\epsilon - \mathbf{x}_0$ | Euler / Heun trên ODE dòng | §{sec_diffusion-gaussian-paths}–§{num:sec_diffusion-samplers} |

<!--en:e0f5b193-->
| **Dự đoán $\mathbf{v}$** (Salimans và Ho) | VP cosin ($\cos\frac{\pi t}{2}, \sin\frac{\pi t}{2}$) | Vận tốc góc $\mathbf{v} = \alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ | Bộ lấy mẫu ODE hoặc tổ tiên | §{sec_diffusion-gaussian-paths}, §{sec_diffusion-design-space} |

<!--en:9174e2c5-->
| **EDM** (Karras và cộng sự, 2022) | Tọa độ VE $\bar{\mathbf{x}} = \mathbf{x}_0 + \bar\sigma\boldsymbol\epsilon$ | Điểm sạch có tiền điều kiện $\hat{\mathbf{x}}_0$ | Heun bậc 2 trên lưới $\bar\sigma^{1/\rho}$ | §{sec_diffusion-samplers}–§{num:sec_diffusion-design-space} |

<!--en:c2d81b72-->
::: {.slide title="Kiểm tra khái niệm: vận chuyển, bước Euler và phép tách SDE"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:99f18c36-->
Hãy kiểm tra mức độ hiểu bài về tích phân ngược thời gian và cơ chế của các bộ lấy mẫu:

<!--en:763156f3-->
1. **Một bước Euler duy nhất từ nhiễu thuần túy:** Trên mô hình hỗn hợp ba mode với kỳ vọng $(-2.5, -1.5)$, $(2.5, -1.5)$, $(0, 2.5)$ và trọng số $(0.5, 0.3, 0.2)$, một bước Euler $\mathbf{x}_0 = \mathbf{x}_1 - \mathbf{u}_1(\mathbf{x}_1)$ đưa điểm khởi đầu $\mathbf{x}_1$ bất kỳ đi về đâu?

<!--en:277552ed-->
2. **Khuếch đại sai số gần nhiễu thuần túy:** Trên đường đi tuyến tính, $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - t\hat{\boldsymbol\epsilon})/(1 - t)$. Nếu bộ dự đoán nhiễu $\hat{\boldsymbol\epsilon}$ mắc sai số $\boldsymbol\delta$ tại $t = 0.95$, sai số kéo theo ở vận tốc $\mathbf{u}_t = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$ lớn gấp bao nhiêu lần?

<!--en:e37075dc-->
3. **Vì sao SDE ngược và ODE dòng có cùng phân phối biên:** Hai bước lùi của SDE ngược và ODE dòng xác suất khác nhau ở số hạng nào, và vì sao số hạng ấy giữ nguyên $p_t$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:a0401291-->
1. Vì $\mathbf{u}_1(\mathbf{x}_1) = \mathbf{x}_1 - \mathbb{E}[\mathbf{x}_0]$, mọi điểm khởi đầu $\mathbf{x}_1$ đều suy sập về kỳ vọng dữ liệu toàn cục $\mathbb{E}[\mathbf{x}_0] = 0.5(-2.5, -1.5) + 0.3(2.5, -1.5) + 0.2(0, 2.5) = \mathbf{(-0.50, -0.70)}$.

<!--en:1cd57152-->
2. Vì $\mathbf{u}_t = (\hat{\boldsymbol\epsilon} - \mathbf{x}_t)/(1 - t)$, sai số $\boldsymbol\delta$ trong $\hat{\boldsymbol\epsilon}$ bị phóng đại lên $1/(1 - t) = 1/0.05 = \mathbf{20\times}$ ($\mathbf{20\,\boldsymbol\delta}$) và phân kỳ tại $t = 1$ ($\alpha_1 = 0$).

<!--en:e3350239-->
3. Hai bước lùi chênh nhau số hạng $\frac{1}{2}g(t)^2\nabla \log p_t(\mathbf{x})\,\Delta t + g(t)\sqrt{\Delta t}\,\mathbf{z}$, chính là một **bước Langevin** vô cùng bé với kích thước bước $h = g(t)^2\Delta t$ nhận $p_t$ làm phân phối dừng.

<!--en:4ef7ab1b-->
::: {.slide title="Tóm tắt: cơ chế tích phân ngược thời gian"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:90706fd0-->
| Khái niệm / bộ lấy mẫu | Phương trình toán học | Đảm bảo cấu trúc | Hành vi thực tiễn |

<!--en:1768ccc8-->
| **Phương trình liên tục** | $\partial_t p_t = -\nabla \cdot (p_t \mathbf{u}_t)$ | Bảo toàn tổng khối lượng xác suất | Đảm bảo $\mathbf{u}_t = \mathbb{E}[\dot{\mathbf{x}}_t \mid \mathbf{x}_t]$ khôi phục đúng trọng số mode |

<!--en:b5b44c7a-->
| **ODE dòng xác suất** | $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ ($t: 1 \to 0$) | Song ánh tất định trơn $\mathbf{x}_1 \leftrightarrow \mathbf{x}_0$ | Mẫu tái lập được, mã tiềm ẩn, tính hợp lý chính xác |

<!--en:c9604a8b-->
| **Suy sập Euler 1 bước** | $\mathbf{x}_1 - \mathbf{u}_1(\mathbf{x}_1) = \mathbb{E}[\mathbf{x}_0]$ | Tiếp tuyến tại $t = 1$ hướng về kỳ vọng tiên nghiệm | Ép mọi điểm khởi đầu về $\mathbb{E}[\mathbf{x}_0]$; quỹ đạo cong cần $\ge 10$ bước |

<!--en:2733e331-->
| **Tọa độ VE co giãn** | $\bar{\mathbf{x}} = \mathbf{x}/\alpha_t, \;\bar\sigma = \sigma_t/\alpha_t$ | $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$ trên mọi đường đi | Bước Euler $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ (= DDIM tại $\eta = 0$) |

<!--en:e223fbf7-->
| **Bước tổ tiên DDPM** | $\frac{\mathbf{x}_t + \beta\nabla \log p_t}{\sqrt{1-\beta}} + \sqrt{\beta}\mathbf{z}$ | $= \text{Flow ODE Euler step} + \text{Langevin step}$ | Rời rạc hóa SDE ngược của Anderson; làm dịu sai số trôi |
