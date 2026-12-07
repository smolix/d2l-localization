<!--en:641953e1-->
# Khái quát hóa trong học sâu

<!--en:d6e3203f-->
Trong :numref:`sec_generalization_basics`, một đa thức bậc 19 gồm $20$ tham số đã nội suy khít $20$ điểm dữ liệu nhiễu rồi bùng nổ sai số trên dữ liệu kiểm tra. Theo trực giác cổ điển ấy, mạng MLP Fashion-MNIST của ta trong :numref:`sec_mlp-implementation` với $203{,}530$ tham số cho $60{,}000$ ảnh huấn luyện ($3.4$ tham số trên mỗi bức ảnh) đáng lẽ phải quá khớp trầm trọng, nhất là nếu huấn luyện cho tới khi nó nội suy từng bức ảnh huấn luyện một. Thế nhưng mạng ấy lại đạt độ chính xác $\sim 87\%$ trên ảnh chưa từng gặp. Và như ta sẽ thấy ngay dưới đây, chính kiến trúc đó khi chỉ được cấp $1{,}000$ ảnh huấn luyện và bị đẩy tới độ chính xác huấn luyện $100\%$ vẫn phân loại đúng khoảng $80\%$ số ảnh mới.

<!--en:9eb3bf99-->
Hiểu được vì sao các mạng dư tham số mạnh lại khái quát hóa tốt là một trong những bài toán mở trung tâm của học máy hiện đại. Trong mục này, ta kết hợp các thí nghiệm có kiểm soát với những kết quả chính xác trên các mô hình khả giải để hé lộ bốn mảnh ghép cốt lõi của câu đố:

<!--en:252d352b-->
1. **Ghi nhớ nhãn ngẫu nhiên:** Các mạng MLP tiêu chuẩn dễ dàng đạt độ chính xác huấn luyện $100\%$ trên nhãn hoàn toàn ngẫu nhiên :cite:`zhang2021understanding`, chứng tỏ các cận dung lượng cổ điển không phụ thuộc phân phối (như số chiều VC) không thể giải thích khả năng khái quát hóa của chúng trên nhãn thật.

<!--en:2960a683-->
2. **Hiện tượng hạ kép** (double descent): Quét độ rộng mô hình vượt qua ngưỡng nội suy $h = n$ làm lộ ra một đỉnh nhọn lỗi kiểm tra tại $h = n$ (nơi ma trận đặc trưng gần suy biến), theo sau là *đợt hạ thứ hai* khi các tham số dư thêm mở đường cho những hàm nội suy có chuẩn nhỏ hơn :cite:`Belkin.Hsu.Ma.ea.2019`.

<!--en:749683d0-->
3. **Thiên kiến ẩn của hạ gradient** (implicit bias): Giữa vô hạn nghiệm có mất mát bằng không, hạ gradient tự động chọn hàm nội suy chuẩn cực tiểu dưới mất mát bình phương và siêu phẳng phân tách lề cực đại dưới mất mát logistic :cite:`Soudry.Hoffer.Nacson.ea.2018`.

<!--en:847ab152-->
4. **Học tín hiệu sạch trước và dừng sớm:** Trên các tập dữ liệu nhiễu, hạ gradient khớp các khuôn mẫu có cấu trúc sạch rất lâu trước khi học thuộc lòng các nhãn bị hỏng :cite:`Arpit.Jastrzebski.Ballas.ea.2017`, biến *dừng sớm* (early stopping) thành một cơ chế điều chuẩn (regularization) sắc bén.

<!--en:0083e8bb-->
## Ghi nhớ và dung lượng

<!--en:3ed959a8-->
### Nhãn ngẫu nhiên

<!--en:ff98899d-->
Để kiểm tra dung lượng ghi nhớ thô theo :citet:`zhang2021understanding`, ta rút $2{,}000$ ảnh huấn luyện Fashion-MNIST ($1{,}000$ ảnh cho huấn luyện, $1{,}000$ ảnh cho kiểm định) cùng $2{,}000$ ảnh kiểm tra, định nghĩa hai lớp trợ giúp `ArrayData` và `Tracker` đi kèm mô hình `MLP` 256 đơn vị khởi tạo He, rồi huấn luyện trong 200 epoch một lần trên nhãn thật (`fraction=0`) và một lần trên nhãn hoàn toàn ngẫu nhiên (`fraction=1`):

<!--en:6639dbaf-->
Hai công cụ trợ giúp gọn nhẹ giúp tinh giản các thí nghiệm phía trước: `ArrayData` gói các mảng NumPy thành các minibatch có xáo trộn, còn `Tracker` kế thừa `Trainer` để ghi nhật ký độ chính xác theo từng epoch trên một từ điển tùy ý gồm các tập dữ liệu được đặt tên.

<!--en:bee31f7e-->
Mô hình của ta vẫn là mạng MLP dùng ReLU 256 đơn vị từ :numref:`sec_mlp-implementation`, được nâng cấp bằng khởi tạo He (:numref:`subsec_he_init`) thay cho `std=0.01` để quá trình huấn luyện bứt tốc ngay từ epoch 1 (với các hệ số điều chỉnh bằng không và đầu vào đã trải phẳng sẵn).

<!--en:48189174-->
Bây giờ ta định nghĩa hàm `corrupt(y, fraction, rng)` để thay từng nhãn huấn luyện bằng một lớp ngẫu nhiên đều trong $\{0, \ldots, 9\}$ với xác suất `fraction`, huấn luyện `MLP(num_hiddens=256, lr=0.1)` trong $200$ epoch tại `fraction = 0` (nhãn thật) và `fraction = 1` (nhãn ngẫu nhiên thuần túy), rồi vẽ quỹ đạo độ chính xác huấn luyện và kiểm tra của cả hai:

<!--en:03e58df0-->
Hãy xem hai lần chạy này chứng minh điều gì:

<!--en:18ad0d53-->
- Trên **nhãn thật**, độ chính xác huấn luyện chạm $100\%$ trong khoảng 60–90 epoch trong khi độ chính xác kiểm tra ổn định trên mức $80\%$ (dù chỉ học từ $1{,}000$ ảnh huấn luyện).

<!--en:fd3c32cc-->
- Trên **nhãn hoàn toàn ngẫu nhiên**, đúng cùng kiến trúc và bộ tối ưu hóa ấy vẫn đạt tới độ chính xác huấn luyện $100\%$ (mất nhiều thời gian hơn đôi chút, $\sim 120$–$150$ epoch) trong khi độ chính xác kiểm tra đứng yên ở mức đoán ngẫu nhiên $10\%$.

<!--en:43366802-->
### Giới hạn của các cận dung lượng và thiên kiến quy nạp

<!--en:a90b446d-->
Vì mạng MLP của ta đạt lỗi huấn luyện bằng không ($\epsilon_{\mathcal{S}}(f) = 0$) trên nhãn ngẫu nhiên nơi lỗi quần thể thực bằng $\epsilon(f) = 0.90$, nên *bất kỳ* cận phi phân phối nào có dạng $\epsilon(f) \leq \epsilon_{\mathcal{S}}(f) + B(\mathcal{F}, n, \delta)$ chỉ phụ thuộc vào lớp giả thuyết $\mathcal{F}$ đều buộc phải có $B(\mathcal{F}, n, \delta) \geq 0.90$, khiến cận đó trở nên hoàn toàn rỗng ngay cả trên nhãn thật (Bài tập :exref:`ex_generalization-deep-complexity`).

<!--en:f8ea95b9-->
Theo *định lý không có bữa trưa miễn phí* :cite:`Wolpert.1996`, không một thuật toán học nào có thể khái quát hóa tốt trên mọi phân phối; khả năng khái quát hóa phụ thuộc vào việc *thiên kiến quy nạp* của thuật toán học (nó ưu tiên hàm nội suy nào giữa vô hạn hàm khả dĩ) có ăn khớp với cấu trúc của dữ liệu thực hay không, giống hệt cách bộ phân loại 1 láng giềng gần nhất nội suy $100\%$ dữ liệu huấn luyện nhưng vẫn khái quát hóa tốt bất cứ khi nào các đầu vào lân cận có chung nhãn :cite:`Cover.Hart.1967`.

<!--en:60598fcf-->
## Hiện tượng hạ kép

<!--en:2b6cd1b4-->
### Ngưỡng nội suy và tính điều kiện

<!--en:c79c8e74-->
Chuyện gì xảy ra khi ta tăng độ rộng mô hình $h$ vượt ngay qua cỡ mẫu $n$? Hãy kiểm thử một mô hình *đặc trưng ngẫu nhiên* khả giải :cite:`Rahimi.Recht.2007`: ta đóng băng tầng thứ nhất khởi tạo He $\mathbf{W}^{(1)} \in \mathbb{R}^{784 \times 10000}$ trên $n = 1{,}000$ ảnh huấn luyện đã quy tâm để tính sẵn $10{,}000$ đặc trưng ReLU ngẫu nhiên `H` và `H_test`, mã hóa nhãn thành ma trận one-hot `Y`, rồi định nghĩa hàm `error(H, W2, y)`:

<!--en:63bf0de5-->
Bây giờ ta quét độ rộng ẩn `h` qua 15 giá trị từ $50$ đến $10{,}000$, khớp ma trận trọng số đầu ra $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times 10}$ trên `h` cột đặc trưng đầu tiên `H[:, :h]` bằng phương pháp bình phương tối thiểu chuẩn cực tiểu (`np.linalg.lstsq`), đồng thời ghi lại giá trị kỳ dị nhỏ nhất `s_min[h]` và chuẩn Frobenius `norm[h]`:

<!--en:d3163073-->
Đây chính là đường cong *hạ kép* nổi tiếng :cite:`Belkin.Hsu.Ma.ea.2019`:

<!--en:693834c8-->
1. **Đường chữ U cổ điển ($h < n$):** Lỗi kiểm tra giảm từ $\sim 30\%$ tại $h = 50$ xuống $\sim 23\%$ quanh $h = 200$, rồi vọt thẳng lên $\sim 90\%$ ngay tại *ngưỡng nội suy* $h = n = 1{,}000$.

<!--en:702d0898-->
2. **Đợt hạ thứ hai ($h > n$):** Khi $h$ vượt qua $n = 1{,}000$ tiến lên $10{,}000$, mọi mô hình đều nội suy khít tập huấn luyện, thế nhưng lỗi kiểm tra lại lao ngược xuống tới $\sim 20\%$, vượt qua cả mô hình thiếu tham số tốt nhất.

<!--en:806231fe-->
Vì sao lỗi kiểm tra lại tăng vọt dữ dội tại $h = n$ rồi tự lành lại khi $h \gg n$? Hãy kiểm tra giá trị kỳ dị nhỏ nhất $s_{\min}$ của $\mathbf{H}_{:, :h}$ cùng chuẩn Frobenius $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$:

<!--en:f2d17f43-->
Tại $h = n = 1{,}000$, $\mathbf{H}$ là ma trận vuông cỡ $1000 \times 1000$ có giá trị kỳ dị nhỏ nhất $s_{\min}$ cực bé, nên ma trận nghịch đảo chính xác duy nhất $\mathbf{H}^{-1}\mathbf{Y}$ chia nhiễu nhãn cho $s_{\min}$ làm bùng nổ $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ lên tới hàng trăm hoặc hơn nữa. Khi $h \gg n$, các cột đặc trưng bổ sung mở ra một không gian con $(h - n)$ chiều gồm các hàm nội suy chính xác, cho phép nghiệm *chuẩn cực tiểu* né tránh các hướng có điều kiện xấu và kéo $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ co nhỏ xuống chỉ còn $\sim 2$. Thậm chí, nếu giữ cố định $h = 1{,}000$, việc tăng gấp đôi tập huấn luyện từ $n = 500$ lên $n = 1{,}000$ lại đẩy phép khớp không điều chuẩn rơi trúng vách đá $h = n$ và làm lỗi kiểm tra *tăng vọt* từ $\sim 30\%$ lên $85\text{--}90\%$:

<!--en:4cab65f5-->
## Thiên kiến ẩn của hạ gradient

<!--en:407a21a4-->
Đợt hạ thứ hai ở trên dựa vào việc `lstsq` chọn nghiệm nội suy *chuẩn cực tiểu* giữa vô hạn nghiệm có mất mát bằng không. Đáng kinh ngạc thay, hạ gradient vốn đã tích hợp sẵn đúng thiên hướng lựa chọn đó: một *thiên kiến ẩn* (hay *điều chuẩn ẩn*) tự động vận hành ngay cả khi không hề có số hạng phạt tường minh nào.

<!--en:e6918419-->
### Nội suy chuẩn cực tiểu dưới mất mát bình phương

<!--en:f0ff2f79-->
Đối với hệ tuyến tính dư tham số $\mathbf{H}\mathbf{w} = \mathbf{y}$ ($h > n$, đủ hạng hàng), nghiệm nội suy có chuẩn cực tiểu duy nhất là $\mathbf{w}^\star = \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$.

<!--en:6f79f12a-->
**Mệnh đề.** Hạ gradient trên hàm $L(\mathbf{w}) = \frac{1}{2}\|\mathbf{H}\mathbf{w} - \mathbf{y}\|_2^2$ được khởi tạo tại $\mathbf{w}_0 = \mathbf{0}$ (với cỡ bước bảo đảm hội tụ) sẽ hội tụ về đúng nghiệm nội suy chuẩn cực tiểu $\mathbf{w}^\star$.

<!--en:62e29c84-->
**Chứng minh.** Mọi gradient $\nabla L(\mathbf{w}) = \mathbf{H}^\top(\mathbf{H}\mathbf{w} - \mathbf{y})$ đều nằm trong không gian hàng của $\mathbf{H}$. Xuất phát từ $\mathbf{w}_0 = \mathbf{0}$, mọi điểm lặp $\mathbf{w}_t$, và do đó cả giới hạn $\mathbf{w}_{\infty} = \mathbf{H}^\top\mathbf{a}$, đều nằm lại trong không gian hàng của $\mathbf{H}$ (:numref:`fig_mdl-mlp-min-norm`). Vì $\mathbf{H}\mathbf{w}_{\infty} = \mathbf{H}\mathbf{H}^\top\mathbf{a} = \mathbf{y}$, ta suy ra $\mathbf{a} = (\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$ và $\mathbf{w}_{\infty} = \mathbf{w}^\star$. Bất kỳ nghiệm nội suy nào khác $\mathbf{w}^\star + \mathbf{v}$ đều thỏa mãn $\mathbf{H}\mathbf{v} = \mathbf{0}$ (nên $\mathbf{v} \perp \mathbf{w}^\star$) và có bình phương chuẩn lớn hơn ngặt $\|\mathbf{w}^\star\|_2^2 + \|\mathbf{v}\|_2^2$. $\blacksquare$

<!--en:3127daa2-->
![Hạ gradient trên phương trình tuyến tính thiếu xác định $\mathbf{h}^\top\mathbf{w} = y$ luôn di chuyển vuông góc với siêu phẳng nghiệm, nên xuất phát từ $\mathbf{0}$ (màu lam) sẽ đáp xuống đúng nghiệm chuẩn cực tiểu $\mathbf{w}^\star$, trong khi xuất phát từ $\mathbf{w}_0 \neq \mathbf{0}$ (màu cam) giữ nguyên thành phần không gian hạt nhân của $\mathbf{w}_0$.](../img/mdl-mlp-min-norm.svg)

<!--en:b74f1d51-->
Hãy kiểm chứng bằng số mệnh đề này trên hệ gồm $20$ phương trình với $100$ ẩn số, đối chiếu điểm khởi tạo $\mathbf{w}_0 = \mathbf{0}$ với khởi tạo ngẫu nhiên:

<!--en:f71ad080-->
### Phân loại lề cực đại dưới mất mát logistic

<!--en:13a028a2-->
Trên dữ liệu phân loại nhị phân tách được tuyến tính ($y_i \in \{-1, +1\}$) dưới mất mát logistic (cross-entropy) $\sum_i \log(1 + \exp(-y_i \mathbf{w}^\top\mathbf{x}_i))$, chuẩn $\|\mathbf{w}_t\|_2 \to \infty$ khi $t \to \infty$, và :citet:`Soudry.Hoffer.Nacson.ea.2018` đã chứng minh rằng *hướng* $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ hội tụ (với tốc độ $1/\log t$) về *siêu phẳng phân tách lề cực đại* của SVM lề cứng (:numref:`fig_mdl-mlp-max-margin`), bởi các vector hỗ trợ có lề nhỏ nhất thống trị phần đuôi suy giảm mũ của $\log(1 + e^{-m})$ (xem Bài tập :exref:`ex_generalization-deep-implicit-bias` để biết cách phép co giãn lại giữa các tầng làm phức tạp hóa khái niệm lề theo chuẩn tham số trong mạng ReLU nhiều tầng).

<!--en:15bbbbb2-->
![Hạ gradient trên hồi quy logistic tách được tuyến tính xoay hướng $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ dần về siêu phẳng lề cực đại (trái) với tốc độ logarit tiếp diễn rất lâu sau khi độ chính xác huấn luyện đã chạm $100\%$ (phải).](../img/mdl-mlp-max-margin.svg)

<!--en:99fdd486-->
## Dừng sớm

<!--en:fcf4a76f-->
Ngay cả khi một mạng MLP có đủ dung lượng để học thuộc các nhãn bị hỏng, hạ gradient vẫn học *các khuôn mẫu có cấu trúc sạch trước* và chỉ ghi nhớ *nhiễu nhãn muộn hơn rất nhiều* :cite:`Arpit.Jastrzebski.Ballas.ea.2017`. Hãy làm hỏng $20\%$ số nhãn trong tập huấn luyện $1{,}000$ ảnh và theo dõi riêng độ chính xác trên nhóm ví dụ huấn luyện sạch, nhóm ví dụ huấn luyện bị gán sai nhãn (chấm điểm so với nhãn bị hỏng của chúng) và $1{,}000$ ảnh kiểm định sạch suốt 200 epoch:

<!--en:e81d015c-->
Tới epoch 20, mạng MLP đã phân loại đúng trên $80\%$ số ảnh huấn luyện sạch trong khi mới chỉ ghi nhớ chưa tới $20\%$ số nhãn bị hỏng, và độ chính xác kiểm định đạt đỉnh ngay trong cửa sổ đầu này trước khi sự ghi nhớ nhiễu ở các epoch cuối kéo nó tụt xuống. *Dừng sớm*, tức ngắt huấn luyện ngay khi hiệu năng kiểm định không còn cải thiện sau một khoảng *kiên nhẫn* xác định (Bài tập :exref:`ex_generalization-deep-patience`) rồi khôi phục lại mốc lưu có kết quả kiểm định tốt nhất, giúp thu hồi vài điểm phần trăm độ chính xác kiểm tra đồng thời tiết kiệm chi phí tính toán (và trong bài toán bình phương tối thiểu tuyến tính, nó tác động tương tự như suy giảm trọng số $\ell_2$; xem Bài tập :exref:`ex_generalization-deep-early-stopping-ridge`):

<!--en:bb6d2653-->
Một ngoại lệ nổi tiếng của dừng sớm là hiện tượng *grokking* :cite:`Power.Burda.Edwards.ea.2022` (:numref:`fig_grokking`, Bài tập :exref:`ex_generalization-deep-grokking`), nơi các mạng được huấn luyện kèm suy giảm trọng số trên những tác vụ thuật toán nhỏ (chẳng hạn phép cộng theo mô-đun) học thuộc bảng huấn luyện rất nhanh trong khi độ chính xác kiểm định dậm chân ở mức đoán ngẫu nhiên lâu gấp $100\times$ rồi bất ngờ nhảy vọt lên $100\%$.

<!--en:e316326b-->
![Hiện tượng grokking (:citet:`Power.Burda.Edwards.ea.2022`): trên bài toán số học mô-đun, độ chính xác huấn luyện bão hòa chỉ trong $\sim 10^3$ bước trong khi độ chính xác kiểm định chỉ nhảy vọt tới khái quát hóa sau $\sim 10^5$ bước.](../img/mdl-mlp-grokking.svg)

<!--en:30ac03ff-->
## Tóm tắt

<!--en:65b03958-->
Các mạng nơ-ron dư tham số có thể ghi nhớ nhãn hoàn toàn ngẫu nhiên nhưng vẫn khái quát hóa tốt trên dữ liệu có cấu trúc, khiến các cận dung lượng phi phân phối trở nên rỗng và đặt trọng tâm lý giải lên thiên kiến quy nạp. Trong bình phương tối thiểu đặc trưng ngẫu nhiên, lỗi kiểm tra tăng vọt tại ngưỡng nội suy $h = n$, nơi giá trị kỳ dị nhỏ nhất rất bé $s_{\min}(\mathbf{H})$ làm phình to $\|\mathbf{W}^{(2)}\|$, rồi hạ xuống lần thứ hai khi $h \gg n$ nhờ phép nội suy chuẩn cực tiểu dàn trải trọng số trên các đặc trưng dư thừa. Đáng chú ý là hạ gradient xuất phát từ điểm không tự động tìm ra nghiệm nội suy chuẩn cực tiểu này dưới mất mát bình phương và hội tụ về hướng siêu phẳng phân tách lề cực đại dưới mất mát logistic. Vì hạ gradient cũng khớp các khuôn mẫu mạch lạc trước khi ghi nhớ nhãn sai, dừng sớm dựa trên tập kiểm định đóng vai trò là một phương pháp điều chuẩn vừa đơn giản vừa hiệu quả.

<!--en:2294243a-->
## Bài tập

<!--en:6e0d4f0a-->
1. **Giới hạn của các độ đo độ phức tạp.** Xét một cận khái quát hóa nghiệm đúng cho mọi phân phối dữ liệu: với xác suất ít nhất $1 - \delta$ theo phép rút mẫu $n$ ví dụ huấn luyện, mọi bộ phân loại $f$ trong lớp hàm $\mathcal{F}$ đều thỏa mãn

    $$\epsilon(f) \leq \epsilon_\mathcal{S}(f) + B(\mathcal{F}, n, \delta).$$

    Ở đây $\epsilon(f)$ là lỗi quần thể, $\epsilon_\mathcal{S}(f)$ là lỗi huấn luyện, còn số hạng $B$ chỉ phụ thuộc vào $\mathcal{F}$, $n$ và $\delta$, giống như số hạng $c\sqrt{(v + \log(1/\delta))/n}$ của cận VC. Bài học đã áp dụng lập luận nhãn ngẫu nhiên lên một cận như vậy với 1000 bức ảnh.
    1. Giả sử quá trình huấn luyện cũng tìm ra một phần tử thuộc $\mathcal{F}$ đạt lỗi huấn luyện bằng không trên toàn bộ 60 000 ảnh huấn luyện Fashion-MNIST khi nhãn của chúng được rút ngẫu nhiên đều, đúng như quan sát của :citet:`zhang2021understanding` đối với các bộ phân loại ảnh. Từ đó suy ra cận dưới nào cho $B(\mathcal{F}, 60{,}000, \delta)$, và khi ấy cận khái quát hóa đảm bảo được điều gì cho mạng được huấn luyện trên nhãn thật?
    1. Nhiều cận hiện đại hơn cho phép số hạng thứ hai phụ thuộc vào chính bộ phân loại mà thuật toán huấn luyện trả về, chẳng hạn thông qua chuẩn trọng số hoặc qua lề phân loại trên tập ví dụ huấn luyện. Bước nào của lập luận trên không còn áp dụng được nữa? Đại lượng đó buộc phải ứng xử ra sao ở lần chạy nhãn ngẫu nhiên nếu muốn cận khái quát hóa mang lại kết luận có ích trên nhãn thật?
   :exlabel:`ex_generalization-deep-complexity`

<!--en:6c2fa552-->
1. [code] **Dừng sớm dựa trên độ kiên nhẫn.** Lớp `FashionMNIST` dùng tập kiểm tra Fashion-MNIST làm dữ liệu kiểm định, nên hãy tách riêng 10 000 ảnh huấn luyện làm tập kiểm định để thay thế. Hãy huấn luyện một mạng MLP có một tầng ẩn gồm 256 đơn vị như trong :numref:`sec_mlp-implementation` trên các ảnh còn lại với số epoch cố định đủ lớn để gây quá khớp, đồng thời ghi lại mất mát kiểm định và độ chính xác kiểm tra sau mỗi epoch. Một quy tắc kiên nhẫn với dung sai $\theta$ và độ kiên nhẫn $k$ sẽ dừng lại ngay khi mất mát kiểm định không cải thiện vượt mức tốt nhất hiện có quá một lượng $\theta$ suốt $k$ epoch liên tiếp. Khi đó quy tắc giữ lại bộ tham số tại epoch có mất mát kiểm định thấp nhất tính đến thời điểm ấy.
    1. Cố định $\theta$ và áp dụng quy tắc trên lên các đường cong đã ghi nhận ứng với $k \in \{1, 5, 20\}$. Với mỗi $k$, hãy báo cáo epoch dừng, epoch được giữ lại và độ chính xác kiểm tra tại cả hai mốc đó.
    1. Độ chính xác kiểm tra tại epoch được giữ lại phụ thuộc như thế nào vào $k$? Hãy liên hệ sự phụ thuộc ấy với biên độ dao động giữa các epoch của mất mát kiểm định.

    *Phỏng theo Michael Nielsen, [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap3.html), Chương 3.*
   :exlabel:`ex_generalization-deep-patience`

<!--en:31c4eb74-->
1. [code] **Suy giảm trọng số tại ngưỡng nội suy.** Hãy thay nghiệm khớp chuẩn cực tiểu trong thí nghiệm hạ kép bằng nghiệm hồi quy ridge $\mathbf{W}^{(2)} = (\frac{1}{n}\mathbf{H}^\top\mathbf{H} + \lambda
   \mathbf{I})^{-1}\frac{1}{n}\mathbf{H}^\top\mathbf{Y}$ của :numref:`sec_weight_decay`, vốn lấy trung bình sai số bình phương trên $n$ ví dụ tương tự như ở mục đó.
    1. Hãy vẽ đồ thị lỗi kiểm tra theo độ rộng ứng với $\lambda \in \{10^{-5},
       10^{-3}, 10^{-1}\}$. Đỉnh nhọn tại $h = n$ biến đổi ra sao?
    1. Hãy chứng minh rằng nghiệm ridge tiến về nghiệm chuẩn cực tiểu khi $\lambda \to 0$ trong miền $h > n$. Gợi ý: viết $(\frac{1}{n}\mathbf{H}^\top\mathbf{H} + \lambda
       \mathbf{I})^{-1}\frac{1}{n}\mathbf{H}^\top =
       \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top + n\lambda \mathbf{I})^{-1}$.
    1. Ở mỗi độ rộng, hãy chọn $\lambda$ tối ưu dựa trên 1000 ảnh kiểm định. Đường cong của mô hình đã tinh chỉnh có còn hạ hai lần nữa không?

<!--en:2d7b934c-->
1. **Dừng sớm và suy giảm trọng số.** ● Dừng sớm giới hạn số lượng epoch huấn luyện trong khi suy giảm trọng số giới hạn độ lớn trọng số. Bài toán bình phương tối thiểu tuyến tính làm rõ mối liên hệ chính xác này. Giả sử $\mathbf{X}^\top\mathbf{X}/n$ có các trị riêng $\mu_i > 0$, gọi $\mathbf{w}^*$ là điểm cực tiểu hóa $L(\mathbf{w}) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$, và chạy hạ gradient trên $L$ xuất phát từ $\mathbf{w}_0 = \mathbf{0}$ với tốc độ học $\eta < 1/\max_i \mu_i$.
    1. Hãy chứng minh rằng sau $t$ bước, tọa độ của $\mathbf{w}_t$ dọc theo vector riêng thứ $i$ bằng $1 - (1 - \eta\mu_i)^t$ nhân với tọa độ tương ứng của $\mathbf{w}^*$.
    1. Nghiệm cực tiểu của $L(\mathbf{w}) + \frac{\lambda}{2}\|\mathbf{w}\|^2$ co cùng tọa độ đó theo hệ số $\mu_i/(\mu_i + \lambda)$ (:numref:`subsec_wd-shrinkage`). Với giá trị $\lambda$ nào biểu diễn theo $\eta$ và $t$ thì hai hệ số co xấp xỉ trùng nhau ở cả những hướng có $\eta\mu_i t \ll 1$ lẫn những hướng có $\eta\mu_i t \gg 1$?

    *Phỏng theo Ian Goodfellow, Yoshua Bengio và Aaron Courville, [Deep Learning](https://www.deeplearningbook.org/contents/regularization.html), Mục 7.8.*
   :exlabel:`ex_generalization-deep-early-stopping-ridge`

<!--en:f73ebc79-->
1. **Thiên kiến ẩn của mất mát logistic.** ● Trên dữ liệu tách được tuyến tính, hạ gradient đối với mất mát logistic hội tụ theo hướng về siêu phẳng phân tách lề cực đại :cite:`Soudry.Hoffer.Nacson.ea.2018`. Xét các nhãn $y_i \in \{-1, +1\}$.
    1. Đối với bộ dự đoán tuyến tính $f(\mathbf{x}) = \mathbf{w}^\top\mathbf{x}$, hãy chứng minh rằng trên dữ liệu tách được thì hàm mất mát $\sum_i \log\left(1 + \exp(-y_i \mathbf{w}^\top\mathbf{x}_i)\right)$ dương ngặt với mọi $\mathbf{w}$ nhưng có cận dưới đúng bằng không. Từ đó kết luận rằng $\|\mathbf{w}_t\|$ tăng không bị chặn khi hạ gradient kéo mất mát tiến về không, nên chỉ có hướng $\mathbf{w}_t/\|\mathbf{w}_t\|$ mới có thể hội tụ.
    1. Đối với mạng ReLU hai tầng $f(\mathbf{x}) = \sum_j v_j \max(0, \mathbf{w}_j^\top\mathbf{x})$, hãy chứng minh rằng việc thay $(\mathbf{w}_j, v_j)$ bằng $(c_j\mathbf{w}_j, v_j/c_j)$ với $c_j > 0$ giữ nguyên hàm $f$. Hãy tìm giá trị nhỏ nhất của $\sum_j (\|\mathbf{w}_j\|^2 + v_j^2)$ trên họ các phép co giãn lại đó. Hãy giải thích vì sao một độ đo lề tính theo chuẩn tham số của mạng này, khác với lề tính theo $\|\mathbf{w}\|$ của bộ dự đoán tuyến tính, không phải là thuộc tính của riêng bản thân hàm số $f$.
   :exlabel:`ex_generalization-deep-implicit-bias`

<!--en:17eab2c6-->
1. [extended] **Hiện tượng grokking.** ●● Hãy tái lập thiết lập thí nghiệm của :citet:`Power.Burda.Edwards.ea.2022`: huấn luyện một mạng nhỏ (nhóm tác giả dùng mô hình transformer hai tầng, nhưng một mạng MLP rộng trên các cặp mã hóa one-hot cũng hoạt động tốt) để dự đoán $c = (a + b) \bmod 97$ từ cặp $(a, b)$, lấy ngẫu nhiên 50% tổng số cặp làm tập huấn luyện, bật suy giảm trọng số và chạy trong $10^5$ bước hoặc nhiều hơn. Hãy vẽ độ chính xác huấn luyện và kiểm định theo logarit của số bước cập nhật rồi đối chiếu với :numref:`fig_grokking`. Độ trễ trước khi xuất hiện khái quát hóa thay đổi thế nào theo tỷ phần dữ liệu huấn luyện và theo cường độ suy giảm trọng số?
   :exlabel:`ex_generalization-deep-grokking`

<!--en:d3ba6d68-->
[Thảo luận](https://d2l.discourse.group/t/7473)

<!--en:9329a875-->
Khái quát hóa trong học sâu<br>**ghi nhớ nhãn ngẫu nhiên · hiện tượng hạ kép · thiên kiến ẩn chuẩn cực tiểu và lề cực đại · dừng sớm và grokking**

<!--en:55236420-->
::: {.slide title="Nghịch lý dư tham số trong học sâu"}

<!--en:553a1a5a-->
[Trực giác cổ điển so với hiện đại]{.kicker}

<!--en:ee76a4d4-->
- **Ngưỡng cổ điển ($p / n = 1.0$):** Đa thức bậc 19 ($p = 20$) nội suy $n = 20$ điểm nhiễu dao động dữ dội (MSE kiểm tra $\geq 10^5$, so với $0.01$ của hàm bậc ba thực).

<!--en:a290b741-->
- **Mạng MLP dư tham số ($p \gg n$):** Mạng MLP 256 đơn vị ($p = 203{,}530$) đạt độ chính xác kiểm tra $\sim 87\%$ trên $n = 60{,}000$ ảnh ($p/n = 3.4$) và $\approx 80\%$ trên $n = 1{,}000$ ảnh ($p/n = 203.5$) ngay tại mức độ chính xác huấn luyện $100\%$.

<!--en:4194577f-->
- **Câu đố đặt ra:** Muốn lý giải vì sao tỷ số $p/n = 203.5$ vẫn khái quát hóa tốt, ta cần kiểm tra dung lượng, tính điều kiện tại $h = n$ và thiên kiến ẩn của SGD.

<!--en:15f29f2f-->
::: {.slide title="Thí nghiệm 1: ghi nhớ nhãn ngẫu nhiên so với nhãn thật"}

<!--en:7c5e26a4-->
[Ghi nhớ và dung lượng]{.kicker}

<!--en:38a596cb-->
Theo Zhang và cộng sự (2017), ta huấn luyện mạng MLP 256 đơn vị khởi tạo He ($203{,}530$ tham số) trong $200$ epoch trên $n = 1{,}000$ ảnh Fashion-MNIST, một lần với nhãn thật và một lần với nhãn ngẫu nhiên đều:

<!--en:45396116-->
- **Nhãn thật (`fraction = 0`):** Đạt độ chính xác huấn luyện $100\%$ trong khoảng 60–90 epoch trong khi độ chính xác kiểm tra ổn định trên $80\%$.

<!--en:d944e4ea-->
- **Nhãn ngẫu nhiên (`fraction = 1`):** Đúng cùng mạng và tốc độ học SGD ấy vẫn chạm **độ chính xác huấn luyện $100\%$** (sau $\sim 120$–$150$ epoch), với độ chính xác kiểm tra ở mức đoán ngẫu nhiên $10\%$.

<!--en:3bc6fc35-->
::: {.slide title="Vì sao các cận dung lượng phi phân phối trở nên rỗng"}

<!--en:d950441c-->
[Ghi nhớ và dung lượng · lý thuyết]{.kicker}

<!--en:551d9ac6-->
- **Đếm tham số ngây thơ thất bại:** Xấp xỉ số chiều VC $v \approx p = 203{,}530$ trên $n = 60{,}000$ cho $\sqrt{p/n} \approx 1.84 > 1$.

<!--en:ca0aa3db-->
- **Nhãn ngẫu nhiên vô hiệu hóa *mọi* cận lớp hàm không xét nhãn:** Vì $B(\mathcal{F}, n, \delta)$ chỉ phụ thuộc vào lớp hàm $\mathcal{F}$ và cỡ mẫu $n$, việc đạt $\epsilon_{\mathcal{S}}(f) = 0$ trên nhãn ngẫu nhiên ($\epsilon(f) = 0.90$) buộc $B(\mathcal{F}, n, \delta) \ge 0.90$ ngay cả trên nhãn thật.

<!--en:0c3fa671-->
::: {.slide title="Không có bữa trưa miễn phí và vai trò của thiên kiến quy nạp"}

<!--en:b7e2d2c7-->
[Thiên kiến quy nạp]{.kicker}

<!--en:16b4b38c-->
- **Không có bữa trưa miễn phí (Wolpert, 1996):** Lấy trung bình đều trên mọi cách gán nhãn khả dĩ cho các đầu vào chưa gặp, mọi thuật toán học đều có lỗi kiểm tra kỳ vọng bằng hệt nhau.

<!--en:3fc66d3e-->
- **Nội suy $\neq$ quá khớp:** Bộ phân loại 1 láng giềng gần nhất đạt độ chính xác huấn luyện $100\%$ nhưng vẫn có lỗi kiểm tra tiệm cận $\le 2\epsilon^\star$ nhờ tính trơn Voronoi cục bộ.

<!--en:0c91e187-->
- **Thiên kiến quy nạp của học sâu:** Mạng MLP dư tham số + SGD tự chọn các nghiệm nội suy chuẩn cực tiểu / lề cực đại và khớp tín hiệu mạch lạc trước khi khớp nhiễu.

<!--en:7d6c645e-->
::: {.slide title="Đường chữ U độ chệch–phương sai cổ điển so với dư tham số"}

<!--en:3103dfad-->
[Từ chế độ cổ điển sang chế độ hiện đại]{.kicker}

<!--en:5b849fbd-->
Trong chế độ thiếu tham số cổ điển ($h < n$), tăng dung lượng làm giảm lỗi huấn luyện trong khi lỗi kiểm tra vạch nên đường chữ U:

<!--en:05bb43c4-->
- **Dưới khớp (nhánh trái chữ U):** Quá ít đặc trưng để nắm bắt tín hiệu thực.

<!--en:0424cf8d-->
- **Quá khớp khi tiến tới $h = n$ (nhánh phải chữ U):** Có vừa đủ số tham số để nội suy khít cả $n$ điểm nhiễu buộc hàm phải dao động dữ dội ở khoảng giữa các ví dụ huấn luyện.

<!--en:3a5469f7-->
- **Câu hỏi vượt ra ngoài biểu đồ cổ điển:** Chuyện gì xảy ra khi độ rộng $h$ tăng *vượt qua* $n$ ($h \gg n$), nơi tồn tại vô hạn hàm nội suy có lỗi bằng không và ta chọn nghiệm **chuẩn cực tiểu**?

<!--en:dee8e5b3-->
::: {.slide title="Hiện tượng hạ kép trong bình phương tối thiểu đặc trưng ngẫu nhiên"}

<!--en:b009b6bf-->
[Hiện tượng hạ kép · thí nghiệm]{.kicker}

<!--en:c567aad3-->
Ta đóng băng tầng ReLU ngẫu nhiên khởi tạo He $\mathbf{H} = \mathrm{ReLU}((\mathbf{X} - \bar{\mathbf{x}})\mathbf{W}^{(1)}) \in \mathbb{R}^{n \times h}$ trên $n = 1{,}000$ ảnh và khớp $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times 10}$ bằng bình phương tối thiểu chuẩn cực tiểu (`np.linalg.lstsq`) qua các độ rộng $h \in [50, 10{,}000]$:

<!--en:ca5a9411-->
- **Đường chữ U cổ điển ($h < 1{,}000$):** Lỗi kiểm tra giảm xuống $\sim 23\%$ tại $h = 200$, rồi vọt lên $\sim 90\%$ ngay tại **ngưỡng nội suy** $h = n = 1{,}000$.

<!--en:2bd65166-->
- **Đợt hạ thứ hai ($h > 1{,}000$):** Vượt qua $h = n$, lỗi huấn luyện giữ ở mức $0$, nhưng lỗi kiểm tra lại lao xuống tới $\sim 20\%$ tại $h = 10{,}000$, tốt hơn cả mô hình $h < n$ tối ưu nhất.

<!--en:b8facbfc-->
::: {.slide title="Vì sao lỗi kiểm tra tăng vọt tại h = n: suy biến điều kiện"}

<!--en:80d3b2cd-->
[Hiện tượng hạ kép · tính điều kiện]{.kicker}

<!--en:0f3bdc78-->
Khảo sát giá trị kỳ dị nhỏ nhất $s_{\min}(\mathbf{H})$ và chuẩn trọng số $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ giải thích đồng thời cả đỉnh nhọn tại $h = n$ lẫn sự hồi phục khi $h \gg n$:

<!--en:bb639f5f-->
- **Tại $h = n = 1{,}000$:** $\mathbf{H}$ là ma trận vuông cỡ $1000 \times 1000$ chỉ có một nghịch đảo chính xác duy nhất $\mathbf{W}^{(2)} = \mathbf{H}^{-1}\mathbf{Y}$. Vì các đặc trưng ngẫu nhiên chứa những hướng gần cộng tuyến ($s_{\min} \sim 10^{-4}\text{--}10^{-2}$), phép nghịch đảo $\mathbf{H}$ chia nhiễu nhãn cho $s_{\min}$ làm bùng nổ $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$.

<!--en:9aeadd02-->
- **Tại $h = 10{,}000 \gg n$:** Các đặc trưng dư thêm mở ra không gian con $9{,}000$ chiều gồm các hàm nội suy chính xác, cho phép nghiệm chuẩn cực tiểu dàn trải trọng số sang những hướng có điều kiện tốt ($\|\mathbf{W}^{(2)}\|_{\textrm{F}} \approx 2.2\text{--}2.4$).

<!--en:29673f34-->
::: {.slide title="Khi thêm dữ liệu huấn luyện lại làm giảm độ chính xác kiểm tra"}

<!--en:7b7a8540-->
[Hiện tượng hạ kép · theo cỡ mẫu]{.kicker}

<!--en:3d8e85c3-->
Vì vách đá điều kiện xấu nằm dọc theo đường chéo $h = n$, việc tăng cỡ mẫu $n$ tại một độ rộng mô hình *cố định* $h = 1{,}000$ có thể đẩy một mô hình đang dư tham số rơi đúng vào ngưỡng nội suy:

<!--en:c6b4cb7e-->
Khi cố định độ rộng $h = 1{,}000$, huấn luyện trên $n = 500$ ảnh nằm an toàn trong vùng dư tham số ($h = 2n$, lỗi kiểm tra $\sim 28\text{--}30\%$), trong khi nhân đôi tập dữ liệu lên $n = 1{,}000$ lại đáp trúng $h = n$ và làm lỗi kiểm tra xấu đi tới $85\text{--}89\%$. Điều chuẩn (lượng phạt ridge $\ell_2$) kìm hãm $1/s_{\min}$ và xóa bỏ hoàn toàn đỉnh nhọn này.

<!--en:dc0cbaec-->
::: {.slide title="Thiên kiến ẩn 1: nghiệm khớp chuẩn cực tiểu trong bình phương tối thiểu"}

<!--en:66eaebe6-->
[Thiên kiến ẩn · mất mát bình phương]{.kicker}

<!--en:aa3f1bc5-->
Vì sao thiên hướng chuẩn cực tiểu của `lstsq` lại giúp mô hình khái quát hóa khi $h \gg n$? Bởi vì **hạ gradient xuất phát từ $\mathbf{w}_0 = \mathbf{0}$ tự động tìm ra nghiệm nội suy chuẩn cực tiểu** mà không cần bộ điều chuẩn tường minh nào:

<!--en:6b37eda1-->
- **Tính bất biến không gian hàng:** Mọi bước cập nhật gradient đều là tổ hợp tuyến tính các hàng của $\mathbf{H}$. Xuất phát từ $\mathbf{w}_0 = \mathbf{0}$, mọi điểm lặp $\mathbf{w}_t = \mathbf{H}^\top\mathbf{a}_t$ đều trực giao với $\mathrm{null}(\mathbf{H})$.

<!--en:f32160e9-->
- **Tính tối ưu theo định lý Pythagoras:** Khi hội tụ ($\mathbf{H}\mathbf{w}^\star = \mathbf{y}$), ta có $\mathbf{w}^\star = \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$. Mọi nghiệm nội suy khác $\mathbf{w}^\star + \mathbf{v}$ ($\mathbf{H}\mathbf{v} = \mathbf{0}$) đều có chuẩn lớn hơn ngặt $\|\mathbf{w}^\star\|_2^2 + \|\mathbf{v}\|_2^2$.

<!--en:fd37da4b-->
::: {.slide title="Kiểm chứng số học thiên kiến ẩn chuẩn cực tiểu"}

<!--en:8b4ea807-->
[Thiên kiến ẩn · kiểm chứng]{.kicker}

<!--en:159f438f-->
Chạy $2{,}000$ bước hạ gradient không điều chuẩn trên một hệ thiếu xác định cỡ $20 \times 100$ xác nhận vai trò quyết định của điểm khởi tạo $\mathbf{w}_0$:

<!--en:bc89d438-->
- **Khởi tạo tại $\mathbf{w}_0 = \mathbf{0}$:** Hội tụ về đúng nghiệm chuẩn cực tiểu $\mathbf{w}^\star$ (`distance to w* = 0.0`, chuẩn nhỏ hơn $1$).

<!--en:e8a032cd-->
- **Khởi tạo ngẫu nhiên $\mathbf{w}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$:** Vẫn nội suy khít dữ liệu (`residual` ở mức sai số làm tròn), nhưng giữ nguyên thành phần không gian hạt nhân ban đầu $\mathbf{v}_0 \in \mathrm{null}(\mathbf{H})$, kết thúc với chuẩn trọng số lớn hơn gấp trên $10\times$.

<!--en:cf945634-->
::: {.slide title="Thiên kiến ẩn 2: hướng lề cực đại trong phân loại"}

<!--en:71c999ed-->
[Thiên kiến ẩn · phân loại]{.kicker}

<!--en:5c3129a8-->
Thiên kiến ẩn của hạ gradient trên bài toán phân loại tách được tuyến tính ($y_i \in \{-1, +1\}$) dưới mất mát logistic (cross-entropy) $\sum_i \log(1 + e^{-y_i \mathbf{w}^\top\mathbf{x}_i})$ là gì?

<!--en:04fe0a0e-->
- **Chuẩn phân kỳ nhưng hướng hội tụ:** Vì $\log(1 + e^{-m}) > 0$ với mọi lề hữu hạn nên $\|\mathbf{w}_t\|_2 \to \infty$, trong khi $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ xoay về **siêu phẳng phân tách lề cực đại** của SVM lề cứng (Soudry và cộng sự, 2018).

<!--en:29a93567-->
- **Vì sao lề tiếp tục tốt lên sau khi đạt $100\%$ độ chính xác huấn luyện:** Các ví dụ sát biên có lề nhỏ nhất chi phối gradient theo tỷ lệ $\propto e^{-y_i\mathbf{w}^\top\mathbf{x}_i}$, tiếp tục kéo lỗi kiểm tra giảm xuống rất lâu sau khi lỗi huấn luyện đã chạm $0$.

<!--en:9db6eafb-->
::: {.slide title="Thiên kiến thời gian: SGD khớp cấu trúc sạch trước khi khớp nhiễu"}

<!--en:a79ae95a-->
[Dừng sớm · động lực học]{.kicker}

<!--en:8444ac05-->
Trên các tập dữ liệu nhiễu, hạ gradient bộc lộ một trật tự thời gian rất rõ nét (Arpit và cộng sự, 2017). Làm hỏng $20\%$ trong $1{,}000$ nhãn Fashion-MNIST ($\sim 18\%$ nhãn sai), ta theo dõi độ chính xác trên các ví dụ huấn luyện sạch, các ví dụ huấn luyện sai nhãn và các ảnh kiểm định sạch:

<!--en:8d9a2fe5-->
- **Các epoch 1–20 (cửa sổ học sạch trước):** Gradient đồng thuận trên nhóm ảnh sạch kéo độ chính xác huấn luyện sạch vượt $80\%$ trong khi chưa tới $20\%$ nhãn sai bị học thuộc; độ chính xác kiểm định đạt đỉnh ngay tại đây.

<!--en:77032a5d-->
- **Các epoch 20–200 (pha ghi nhớ):** Khi phần dư trên dữ liệu sạch co nhỏ lại, SGD chuyển sang khớp các nhãn sai xung đột lên tới $\sim 100\%$, kéo độ chính xác kiểm định giảm mất vài điểm.

<!--en:f4790bfe-->
::: {.slide title="Dừng sớm và ngoại lệ của nó: grokking"}

<!--en:33b8ba30-->
[Dừng sớm so với grokking]{.kicker}

<!--en:aecaebc9-->
Ngắt huấn luyện tại mốc kiểm định tốt nhất (*dừng sớm*) giúp ngăn chặn sự ghi nhớ nhiễu ở các epoch muộn, tuy nhiên những tác vụ thuật toán có suy giảm trọng số có thể bộc lộ hiện tượng ngược lại (*grokking*, Power và cộng sự, 2022):

<!--en:12d0dddf-->
- **Dừng sớm như hồi quy ridge ngầm:** Trong bình phương tối thiểu tuyến tính, dừng lại sau $t$ bước với tốc độ học $\eta$ hoạt động tương đương suy giảm trọng số $\ell_2$ có $\lambda \approx 1/(\eta t)$.

<!--en:682d8142-->
- **Ngoại lệ grokking (bên phải):** Trên bài toán cộng mô-đun $(a + b) \bmod 97$ kèm suy giảm trọng số, độ chính xác huấn luyện chạm $100\%$ ngay ở $10^3$ bước trong khi độ chính xác kiểm định giữ ở mức ngẫu nhiên cho tới khi nhảy vọt lên $100\%$ ở $10^5$ bước.

<!--en:54ad670e-->
::: {.slide title="Kiểm tra khái niệm: dung lượng, tính điều kiện và thiên kiến ẩn"}

<!--en:ffcb46a8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:aad3af10-->
Hãy kiểm tra mức độ hiểu bài của bạn về các hiện tượng khái quát hóa hiện đại:

<!--en:7244ade2-->
1. **Số học trên nhãn bị hỏng:** Khi $20\%$ trong $1{,}000$ nhãn thuộc $10$ lớp được rút lại ngẫu nhiên đều và mạng học thuộc lòng $100\%$ tập huấn luyện đã làm hỏng tại epoch 200, độ chính xác của nó khi chấm điểm theo các nhãn huấn luyện *thật* chưa bị hỏng bằng bao nhiêu?

<!--en:5316a23b-->
2. **Hạ gradient từ điểm khởi tạo khác không:** Đối với phương trình tuyến tính đơn $w_1 + 2w_2 = 4$ ($\mathbf{h} = (1, 2)^\top$), hạ gradient hội tụ về điểm nào khi khởi tạo tại $\mathbf{w}_0 = (0, 0)$ so với khi khởi tạo tại $\mathbf{w}_0 = (1, 1)$?

<!--en:0a9321f8-->
3. **Loại bỏ đỉnh nhọn hạ kép:** Vì sao việc cộng lượng phạt ridge $\ell_2$ dạng $\lambda\mathbf{I}$ lại xóa bỏ được đỉnh nhọn lỗi kiểm tra tại ngưỡng nội suy $h = n$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:343e5323-->
1. **Độ chính xác $82\%$ theo nhãn thật:** Một nhãn rút lại ngẫu nhiên vẫn tình cờ trùng với lớp thật trong $1/10$ số trường hợp, nên có $0.20 \times (9/10) = 18\%$ tổng số nhãn huấn luyện thực sự bị sai và bị ghi nhớ.

<!--en:955deb99-->
2. **Phép chiếu lên $w_1 + 2w_2 = 4$:** Từ $(0, 0)$, quỹ đạo đáp xuống điểm chuẩn cực tiểu $\mathbf{w}^\star = \frac{4}{5}(1, 2) = (0.8, 1.6)$ (chuẩn $1.79$). Từ $(1, 1)$, nó bước dọc theo $\mathbf{h}$ tới $(1, 1) + \frac{4 - 3}{5}(1, 2) = (1.2, 1.4)$ (chuẩn $1.84$).

<!--en:6ef97a64-->
3. **Kìm hãm $s_{\min}$:** Hồi quy ridge thay phép nghịch đảo giá trị kỳ dị $1/s_i$ bằng $s_i / (s_i^2 + n\lambda)$, chặn đứng sự khuếch đại của các giá trị kỳ dị tí hon $s_{\min} \approx 0$ tại $h = n$.

<!--en:30c7ea67-->
::: {.slide title="Tóm tắt: khái quát hóa trong học sâu"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:a9db3c5f-->
- **Dung lượng và hiện tượng hạ kép:** Khả năng ghi nhớ nhãn ngẫu nhiên làm các cận VC không xét nhãn trở nên rỗng; lỗi kiểm tra tăng vọt tại $h = n$ ($s_{\min}(\mathbf{H}) \approx 0$) rồi hạ xuống khi $h \gg n$.

<!--en:b350eb56-->
- **Thiên kiến ẩn theo không gian:** Hạ gradient từ $\mathbf{w}_0 = \mathbf{0}$ tìm ra nghiệm nội suy có chuẩn $\ell_2$ cực tiểu dưới mất mát bình phương và xoay về siêu phẳng SVM lề cực đại dưới mất mát logistic.

<!--en:bfa7a552-->
- **Thiên kiến ẩn theo thời gian:** SGD khớp các nhãn sạch mạch lạc chỉ trong $\sim 20$ epoch trước khi ghi nhớ nhiễu, khiến dừng sớm hoạt động tương tự điều chuẩn ridge với $\lambda \approx 1/(\eta t)$.
