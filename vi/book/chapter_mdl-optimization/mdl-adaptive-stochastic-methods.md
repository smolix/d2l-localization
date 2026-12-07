<!--en:f28333bc-->
# Các phương pháp thích nghi

<!--en:b4d32036-->
Các mô hình Transformer trong cuốn sách này, giống như phần lớn mạng nơ-ron cỡ lớn hiện nay, được huấn luyện bằng Adam hoặc biến thể AdamW của nó (:numref:`sec_adamw`) chứ không phải bằng hạ gradient ngẫu nhiên thuần túy. Một lý do hàng đầu nằm ở cỡ bước. Các phương pháp trong :numref:`sec_mdl-stochastic-gradient-methods` áp dụng một cỡ bước duy nhất cho mọi tọa độ và chỉ điều chỉnh nó theo thời gian. Thế nhưng một mạng hiện đại có từ $10^7$ đến $10^{11}$ tham số mà độ cong chênh lệch nhau hàng bậc độ lớn và không thể biết trước. Khi mọi tọa độ dùng chung một cỡ bước, phương dốc nhất kìm chặt cỡ bước khiến các phương thoải hầu như không dịch chuyển. Mục này đặt câu hỏi làm thế nào bộ tối ưu có thể chọn cỡ bước riêng cho từng tọa độ chỉ dựa vào các gradient quan sát được, và chiến lược ấy thất bại ở đâu.

<!--en:6cd120e1-->
Ví dụ xuyên suốt của chúng ta cho thấy mức độ chênh lệch lớn đến nhường nào. Xét thung lũng hẹp $f(\mathbf{x}) = \tfrac12\bigl(x_1^2 + 1000\, x_2^2\bigr)$ xuất phát từ $(1, 1)$. Hạ gradient với cỡ bước đơn tối ưu $\eta = 2/1001$ cần tới 6160 bước để kéo $f$ xuống dưới $10^{-8}$, bởi cỡ bước đủ nhỏ để giữ $x_2$ ổn định lại quá nhỏ gấp một nghìn lần đối với $x_1$. Phương pháp quả cầu nặng của :numref:`sec_mdl-gradient-based-optimization`, cộng thêm một phần của bước trước vào mỗi bước mới, rút con số này xuống 296 bước. (Cả hai số đếm đều thấp hơn đôi chút so với mức $6{,}908$ và $315$ bước nêu ở mục đó, vì mục trước dừng theo khoảng cách tới điểm cực tiểu còn mục này dừng theo giá trị của $f$.) Một bộ tối ưu cấp cho từng tọa độ cỡ bước riêng được ước lượng thuần túy từ các gradient đã quan sát chỉ cần vài chục bước. Đáng kinh ngạc hơn cả là điều mà số bước ấy không phụ thuộc vào: dù làm thung lũng hẹp thêm gấp một trăm lần nữa, tổng số vòng lặp cũng chỉ tăng thêm đúng sáu bước.

<!--en:3879fea3-->
Những con số ấn tượng kiểu này rất dễ tạo ra và cũng rất dễ bị hiểu lầm, nên phần lớn mục này dành cho việc thiết lập phép so sánh thật công bằng. Chúng ta sẽ chạy quả cầu nặng ở cấu hình tối ưu lý thuyết của nó, quét một lưới cỡ bước đơn giản cho Adam và đồng thời xoay thung lũng đi góc $45^\circ$. Dưới bài kiểm tra công bằng hơn ấy, lợi thế của Adam hiện ra rất khác so với những gì con số đầu tiên gợi ý.

<!--en:bf050975-->
Cơ chế nền tảng rất đơn giản: chia bước đi của từng tọa độ cho căn trung bình bình phương của các gradient quá khứ của nó, đúng như AdaGrad, RMSProp và Adam thực hiện. Trước tiên ta chứng minh rằng phép chuẩn hóa này khiến Adam mù trước thang đo của từng tọa độ, rồi lần theo tính đối xứng đó tới những ranh giới nơi nó bị phá vỡ: phép quay thung lũng, một chuỗi tuần hoàn các hàm mất mát lồi, suy giảm trọng số, những bước mở đầu quá trình huấn luyện và cấu trúc ma trận của một tầng mạng. Hai kết quả giữ sức nặng lớn nhất là mệnh đề bất biến theo thang đo và phân tích điểm bất động của AdamW. Bạn có thể bỏ qua các cận hối tiếc của AdaGrad và phần bộ tiền điều kiện có cấu trúc ở cuối mục trong lần đọc đầu tiên. Xuyên suốt mục, $t$ đánh chỉ số bước tối ưu, $h_i$ ký hiệu độ cong của tọa độ $i$ và $\lambda$ là hệ số suy giảm trọng số.

<!--en:b8cb0084-->
## Cỡ bước theo từng tọa độ

<!--en:048b9652-->
### Hàm bậc hai chéo

<!--en:9f17ce41-->
Hạ gradient trên hàm bậc hai đòi hỏi số bước tỷ lệ thuận với số điều kiện $\kappa = h_{\max}/h_{\min}$, vì cỡ bước chung duy nhất phải nằm dưới $2/h_{\max}$ (:numref:`sec_mdl-gradient-based-optimization`). Bối cảnh đơn giản nhất làm lộ rõ giải pháp khắc phục là hàm bậc hai chéo hai biến:

<!--en:40c33980-->
Vì mỗi đạo hàm riêng chỉ phụ thuộc vào tọa độ của chính nó, không có gì bắt buộc hai tọa độ phải dùng chung một cỡ bước. Với cỡ bước riêng $\eta_i$ cho từng tọa độ, $x_i$ cập nhật thành $x_i - \eta_i h_i x_i = (1 - \eta_i h_i)\, x_i$, và chọn $\eta_i = 1/h_i$ sẽ đưa mọi tọa độ về không chỉ sau một bước duy nhất. Với $h = (1, 1000)$, hai cỡ bước lý tưởng là $1$ và $10^{-3}$. Đây chính là phương pháp Newton cho ma trận Hesse chéo, và số điều kiện hoàn toàn biến mất khỏi số bước lặp.

<!--en:9c090f49-->
Hai rào cản ngăn cách lý tưởng này với một bộ tối ưu thực tế: các độ cong $h_i$ chưa biết trước và dịch chuyển trong suốt quá trình huấn luyện, còn các gradient ta quan sát được chỉ là ước lượng minibatch có nhiễu. Vì vậy ta phải suy ra cỡ bước của từng tọa độ chỉ từ gradient bằng cách dùng độ lớn gradient làm đại lượng đại diện. Trên hàm bậc hai chéo, thành phần gradient $g_i = h_i x_i$ có độ lớn $h_i |x_i|$. Bất cứ khi nào các tọa độ có cỡ độ lớn tương đương nhau, tọa độ nào có gradient lớn cũng có độ cong cao, nên chia cho độ lớn gradient về thực chất chính là chia cho độ cong. Tuy nhiên, khi các tọa độ chênh lệch mạnh về quy mô, tỷ số $g_i/|g_i|$ vẫn có độ lớn bằng đơn vị: phép chuẩn hóa ấn định quãng đường đi được mỗi bước bằng $\eta$, thay vì thực hiện đúng bước Newton $x_i$.

<!--en:6bfb8f01-->
### AdaGrad

<!--en:e90d9fc2-->
Độ cong khác nhau là lý do thứ nhất để cấp cho mỗi tọa độ cỡ bước riêng. Lý do thứ hai, hoàn toàn độc lập, là các tọa độ được cập nhật với tần suất rất khác nhau. Một cỡ bước giảm dần toàn cục như $\eta/\sqrt{t}$ – lựa chọn kinh điển trong tối ưu lồi trực tuyến và không trơn – đối xử giống hệt nhau với mọi tọa độ. Giả sử tọa độ 1 nhận gradient $\pm 1$ ở mọi bước trong khi tọa độ 2 cứ $10^4$ bước mới nhận một lần, giống như trọng số của một từ hiếm trong mô hình túi từ. Đến bước $t = 10^4$, lịch giảm toàn cục kéo cả hai cỡ bước xuống $\eta/100$, nên mẩu thông tin duy nhất về tọa độ hiếm chỉ dịch chuyển nó được một phần trăm của $\eta$. Ngược lại, nếu mỗi tọa độ tự tích lũy bình phương gradient của riêng mình, tổng tích lũy của hai tọa độ lần lượt là $10^4$ và $1$; chia $\eta$ cho căn bậc hai của chúng sẽ cấp cho tọa độ bận rộn cỡ bước $\eta/100$ trong khi vẫn giữ nguyên cỡ bước $\eta$ cho tọa độ hiếm.

<!--en:521c1141-->
Đó chính là **AdaGrad** :cite:`Duchi.Hazan.Singer.2011`. Ký hiệu $\mathbf{g}_t \odot \mathbf{g}_t$ cho vector gồm bình phương các thành phần gradient (từ đây viết tắt là $\mathbf{g}_t^2$), với căn bậc hai và phép chia vector cũng hiểu là thực hiện theo từng phần tử. AdaGrad duy trì tổng tích lũy $\mathbf{s}_t$ của bình phương gradient và chia bước cập nhật cho căn bậc hai của nó:

<!--en:04ee4944-->
bắt đầu từ $\mathbf{s}_0 = \mathbf{0}$, trong đó hằng số nhỏ $\epsilon$ ngăn phép chia cho không (:numref:`sec_adam` trong phần chính đặt $\epsilon$ bên trong dấu căn, không tạo khác biệt định tính nào ở đây). Giờ đây cỡ bước của mỗi tọa độ suy giảm theo lịch sử gradient của chính nó chứ không theo tổng số bước toàn cục.

<!--en:a5e0521d-->
*Góc nhìn metric.* Hạ dốc nhanh nhất phụ thuộc vào cách ta đo độ dài bước đi. Dưới chuẩn có trọng số $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\, \mathbf{d}}$ ứng với ma trận xác định dương $\mathbf{P}$, phương giảm nhanh nhất là $-\mathbf{P}^{-1}\nabla f$ (Bài tập :exref:`ex_mdl-gradient-based-optimization-show-that-is-de` của :numref:`sec_mdl-gradient-based-optimization`). AdaGrad chính là phương pháp giảm nhanh nhất trong metric chéo $\mathbf{P}_t = \mathrm{diag}(\sqrt{\mathbf{s}_t})$: chuyển động dọc theo tọa độ $i$ bị phạt tỷ lệ thuận với bằng chứng tích lũy $\sqrt{\sum_{\tau \le t} g_{\tau,i}^2}$ cho thấy gradient của nó từng lớn. Một ma trận như $\mathbf{P}_t$ dùng để đổi thang gradient trước khi thực hiện bước đi được gọi là **ma trận tiền điều kiện**. Trong khi phương pháp Newton dùng độ cong thực $\mathrm{diag}(h_i)$, AdaGrad thay bằng lịch sử gradient (Bài tập :exref:`ex_mdl-adaptive-stochastic-methods-adagrad-metric-view`).

<!--en:4309c785-->
*Góc nhìn hối tiếc.* AdaGrad ban đầu được thiết kế cho **tối ưu lồi trực tuyến**, nơi các hàm mất mát lồi $f_1, f_2, \ldots$ lần lượt xuất hiện từng hàm một và thuật toán học phải chọn $\mathbf{x}_t$ trước khi nhìn thấy $f_t$. Hiệu năng qua $T$ vòng được đo bằng **hối tiếc**, $\sum_{t=1}^T f_t(\mathbf{x}_t) - \min_{\mathbf{x}} \sum_{t=1}^T f_t(\mathbf{x})$: tổng mất mát dư tích lũy so với điểm cố định tốt nhất chọn được khi nhìn lại từ cuối quá trình. Một thuật toán học thành công trong khuôn khổ này khi hối tiếc trung bình (hối tiếc chia cho $T$) tiến về không.

<!--en:69eba129-->
Trên một tập lồi có đường kính Euclid $D_2$ với gradient bị chặn $\|\mathbf{g}_t\| \le G$, hạ gradient trực tuyến với cỡ bước toàn cục được tinh chỉnh đạt mức hối tiếc cỡ $D_2 G \sqrt{T}$ (chứng minh trong Bài tập :exref:`ex_mdl-adaptive-stochastic-methods-regret-ogd`). Ngược lại, AdaGrad đạt mức hối tiếc cỡ :cite:`Duchi.Hazan.Singer.2011`

<!--en:500e447f-->
trong đó $D_\infty$ là đường kính của tập theo chuẩn $\ell_\infty$. Mỗi tọa độ trong $d$ tọa độ chỉ phải trả chi phí cho lịch sử gradient của riêng nó thay vì chịu chuẩn gradient xấu nhất trên toàn bộ tọa độ.

<!--en:d259a5e5-->
Trên hình hộp $[-1, 1]^d$, ta có $D_2 = \sqrt{d}\, D_\infty$. Khi khối lượng gradient tập trung vào một tập con nhỏ các tọa độ, cận của AdaGrad nhỏ hơn tới thừa số $\sqrt{d}$; khi khối lượng trải đều trên mọi tọa độ, hai cận khớp nhau. Với các gradient one-hot rơi vào tọa độ $i$ với xác suất $p_i$, tỷ số kỳ vọng giữa hai cận tối đa bằng $\sum_i \sqrt{p_i}/\sqrt{d}$ (Bài tập :exref:`ex_mdl-adaptive-stochastic-methods-concentrated-gradients`). Với $p_i$ đều, tỷ số này bằng $1.00$ ngay cả khi từng gradient riêng lẻ đều thưa, trong khi với tần suất từ tuân theo định luật Zipf số mũ $1$ tại $d = 10^4$, nó giảm xuống $0.63$. Lợi thế của AdaGrad do đó đến từ *sự tập trung* khối lượng gradient vào một số tọa độ nhất định chứ không phải từ bản thân tính thưa.

<!--en:150aae49-->
Căn bậc hai trong :eqref:`eq_mdl-opt-adagrad` không phải là lựa chọn tùy tiện: đó là số mũ chính xác giúp cân bằng hai số hạng đối nghịch trong chứng minh cận hối tiếc (Bài tập :exref:`ex_mdl-adaptive-stochastic-methods-regret-ogd`c).

<!--en:3820097b-->
Tuy nhiên, bên ngoài bài toán tối ưu lồi trực tuyến, sự tích lũy không chặn lại trở thành điểm yếu chính của AdaGrad. Dưới nhiễu gradient dai dẳng có phương sai $\sigma^2$, tổng tích lũy tăng theo $s_{t,i} \approx \sigma^2 t$, khiến cỡ bước hiệu dụng co lại theo $\eta/(\sigma\sqrt{t})$. Như vậy AdaGrad mang sẵn một lịch suy giảm gắn cứng với số bước lặp chứ không gắn với tiến độ tối ưu. Tốc độ $1/\sqrt{t}$ ấy là tối ưu cho hối tiếc lồi, nhưng trên các quá trình huấn luyện phi lồi kéo dài, nó buộc cỡ bước suy giảm không ngừng bất kể hàm mất mát còn đang cải thiện hay không, để lại cỡ bước gần như bằng không vào lúc bộ tối ưu đi tới vùng đi ngang cuối quá trình.

<!--en:edc5ebc3-->
### RMSProp

<!--en:5ed10ad8-->
**RMSProp** :cite:`Tieleman.Hinton.2012` khắc phục sự suy giảm này bằng cách thay tổng toàn thời gian bằng trung bình trượt hàm mũ, giữ cho ước lượng thang đo luôn nhạy bén với các gradient gần đây:

<!--en:b940d53b-->
Khai triển công thức truy hồi cho thấy $\mathbf{v}_t$ gán cho bình phương gradient từ $k$ bước trước trọng số $(1 - \beta_2)\beta_2^k$, nên các gradient cũ giảm một nửa trọng số sau mỗi khoảng $\log 2/(1 - \beta_2)$ bước: cứ 7 bước một lần với mức quen dùng $\beta_2 = 0.9$ của RMSProp, và cứ 693 bước một lần tại $\beta_2 = 0.999$. Cỡ bước không còn tự triệt tiêu do cách thiết kế nữa. Đổi lại, bất kỳ một gradient lớn đơn lẻ nào cũng sẽ bị lãng quên trên đúng thang thời gian ấy, một điểm dễ tổn thương mà ta sẽ khai thác trong phản ví dụ bên dưới.

<!--en:2f22123d-->
### Adam và phép hiệu chỉnh độ chệch

<!--en:7c73fcf4-->
**Adam** :cite:`Kingma.Ba.2014` kết hợp ước lượng mômen bậc hai của RMSProp với trung bình trượt hàm mũ của chính gradient, đồng thời hiệu chỉnh cả hai trung bình này để bù cho việc khởi tạo tại không. Theo ký hiệu của :numref:`sec_adam`, quy tắc cập nhật có dạng

<!--en:533062a7-->
với $\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$ và bộ tham số mặc định tiêu chuẩn $\beta_1 = 0.9$, $\beta_2 = 0.999$ cùng $\epsilon = 10^{-8}$. Mômen bậc nhất $\mathbf{m}_t$ chính là vận tốc quả cầu nặng trong :numref:`subsec_mdl-momentum-acceleration` được nhân tỷ lệ với $1 - \beta_1$, biến tổng tích lũy thành trung bình có trọng số và làm trơn nhiễu minibatch mà RMSProp thuần túy bước thẳng theo.

<!--en:37466fe4-->
Phép chia cho $1 - \beta_2^t$ bù lại việc xuất phát từ $\mathbf{v}_0 = \mathbf{0}$. Khai triển công thức truy hồi cho $\mathbf{v}_t = (1 - \beta_2) \sum_{\tau \le t} \beta_2^{\,t-\tau}\, \mathbf{g}_\tau^2$. Nếu thang bình phương gradient có tính dừng với $\mathbb{E}[\mathbf{g}_\tau^2] = \overline{\mathbf{g}^2}$ tại mọi $\tau$, lấy tổng cấp số nhân cho ta

<!--en:7dfcc360-->
Do đó $\hat{\mathbf{v}}_t$ là ước lượng không chệch của $\overline{\mathbf{g}^2}$ ở mọi bước $t$ dưới giả thiết dừng, và phép tính tương tự với $\beta_1$ cho thấy $\hat{\mathbf{m}}_t$ là ước lượng không chệch cho kỳ vọng gradient.

<!--en:7e2584b3-->
Nếu bỏ phép hiệu chỉnh này, sự thiếu hụt do khởi tạo vừa lớn vừa kéo dài dai dẳng: ở mức mặc định $\beta_2 = 0.999$, $\mathbf{v}_{10}$ chỉ thu nhận khoảng $1\%$ giá trị đích dừng, và ngay cả tại $t = 1000$ nó cũng mới đạt $63\%$ (:numref:`sec_adam`). Đáng chú ý hơn nữa là cách sai số này diễn biến theo thời gian. Việc bỏ cả hai phép hiệu chỉnh độ chệch làm sai lệch tỷ lệ của bước cập nhật $\mathbf{m}_t/\sqrt{\mathbf{v}_t}$ đi một thừa số $(1 - \beta_1^t)/\sqrt{1 - \beta_2^t}$, bắt đầu ở mức $3.16$ tại $t = 1$ và đáng ngạc nhiên là leo lên đỉnh $6.6$ tại $t = 12$. Trung bình mômen bậc nhất được lấp đầy sau khoảng mười bước, trong khi trung bình mômen bậc hai cần tới khoảng một nghìn bước. :numref:`fig_mdl-opt-bias-correction` vẽ cả mức thiếu hụt lẫn hệ số phình bước đi hệ quả.

<!--en:fcba4800-->
![Hiệu chỉnh độ chệch trong Adam. Trái: xuất phát từ không, trung bình trượt $\mathbf{v}_t$ chỉ thu giữ được tỷ phần $1-\beta_2^t$ của thang bình phương gradient ($63\%$ tại $t=1000$ với $\beta_2=0.999$); chia cho $1-\beta_2^t$ khôi phục đúng thang đo đầy đủ ở mọi bước. Phải: nếu không hiệu chỉnh độ chệch, lượng cập nhật $\mathbf{m}_t/\sqrt{\mathbf{v}_t}$ bị thổi phồng theo hệ số $(1-\beta_1^t)/\sqrt{1-\beta_2^t}$, xuất phát ở $3.16$ tại $t=1$, đạt đỉnh $6.6$ tại $t=12$ vì tử số đầy sau mười bước trong khi mẫu số mất một nghìn bước, rồi chỉ quay về $1$ trên thang thời gian $1/(1-\beta_2)$. Adam không hiệu chỉnh vì thế lại đi những bước lớn nhất đúng vào lúc bộ tiền điều kiện của nó dựa trên ít gradient nhất.](../img/mdl-opt-bias-correction.svg)

<!--en:c1db5e82-->
Ngay cả khi $\hat{\mathbf{v}}_t$ không chệch thì bản thân cỡ bước vẫn chưa phải không chệch. Vì Adam chia cho $\sqrt{\hat{\mathbf{v}}_t}$ chứ không chia cho $\hat{\mathbf{v}}_t$, tính lõm của hàm căn bậc hai làm mẫu số bị chệch xuống dưới: theo bất đẳng thức Jensen, $\mathbb{E}\sqrt{\hat{v}_t} < \sqrt{\mathbb{E}[\hat{v}_t]}$ trừ khi $\hat{v}_t$ là hằng số. Bước đầu tiên là trường hợp cực đoan nhất. Tại $t = 1$, $\hat{m}_1 = g_1$ và $\sqrt{\hat{v}_1} = |g_1|$, nên tỷ số bằng $\mathrm{sign}(g_1)$ và bước cập nhật có độ lớn đúng bằng $\eta$ trên mọi tọa độ bất kể gradient bằng bao nhiêu, thay vì $\eta\,|g_1|/\sigma$ đối với gradient có thang độ lớn $\sigma$. Ta sẽ xem xét hiện tượng này quan trọng đến mức nào trong :numref:`subsec_mdl-schedules-warmup`.

<!--en:b651f2b7-->
### Tính bất biến theo thang đo

<!--en:a4db9f9c-->
Trong ví dụ mở đầu, $h_2 = 1000\, h_1$, thế nhưng Adam vẫn băng qua thung lũng như thể tỷ số gấp một nghìn lần ấy không hề tồn tại. Nguyên nhân nằm ở một tính đối xứng chính xác của quy tắc cập nhật, và đây là kết quả trung tâm của mục này.

<!--en:cc559ffa-->
**Mệnh đề (Adam phớt lờ thang đo của từng tọa độ).** *Cho $\epsilon = 0$ và $\mathbf{C} = \mathrm{diag}(c_1, \ldots, c_d)$ với mọi $c_i > 0$. Giả sử hai bài toán có gradient liên hệ bởi $\nabla \tilde{f}(\mathbf{x}) = \mathbf{C}\, \nabla f(\mathbf{x})$ tại mọi $\mathbf{x}$. Khi đó Adam với cùng $\beta_1$, $\beta_2$, lịch cỡ bước và điểm khởi tạo sẽ tạo ra dãy điểm lặp trùng khít trên cả hai bài toán, chừng nào các phép cập nhật còn xác định.*

<!--en:2fc71354-->
Nói cách khác, bài toán thứ hai chính là bài toán thứ nhất khi gradient ở tọa độ $i$ được nhân tỷ lệ bởi hằng số dương $c_i$. Ta ký hiệu các đại lượng của nó bằng dấu ngã ở trên.

<!--en:e02a93e7-->
**Chứng minh.** Ta chứng minh bằng quy nạp theo $t$. Giả sử hai dãy điểm lặp trùng nhau cho tới $\mathbf{x}_t$. Khi đó $\tilde{\mathbf{g}}_\tau = \mathbf{C}\mathbf{g}_\tau$ với mọi $\tau \le t$. Vì công thức truy hồi của $\mathbf{m}$ và $\mathbf{v}$ tuyến tính theo $\mathbf{g}_\tau$ và $\mathbf{g}_\tau^2$, ta thu được $\tilde{m}_{t,i} = c_i m_{t,i}$ và $\tilde{v}_{t,i} = c_i^2 v_{t,i}$. Mẫu số hiệu chỉnh độ chệch là các vô hướng giống hệt nhau ở hai bài toán, nên tỷ số đã hiệu chỉnh $\hat{m}_{t,i}/\sqrt{\hat{v}_{t,i}}$ của bài toán thứ hai bằng $c_i \hat{m}_{t,i}/(c_i \sqrt{\hat{v}_{t,i}}) = \hat{m}_{t,i}/\sqrt{\hat{v}_{t,i}}$. Các lượng cập nhật do đó trùng nhau, suy ra $\tilde{\mathbf{x}}_{t+1} = \mathbf{x}_{t+1}$. $\blacksquare$

<!--en:8b8b3462-->
Trên hàm bậc hai chéo, $\nabla f(\mathbf{x}) = \mathrm{diag}(h)\,\mathbf{x}$ đơn giản là gradient của mặt bát tròn $\tfrac12\|\mathbf{x}\|^2$ nhân với $\mathbf{C} = \mathrm{diag}(h)$. Hệ quả là Adam trên thung lũng tỷ lệ $1000{:}1$ đi theo đúng từng bước một trên cùng quỹ đạo như Adam trên mặt bát tròn, mà trên mặt bát tròn thì hai tọa độ xuất phát bằng nhau sẽ giữ nguyên giá trị bằng nhau mãi mãi. Mỗi tọa độ tuân theo cùng một phép lặp một chiều trên $\tfrac12 x^2$:

<!--en:b56dc9eb-->
trong đó $\hat{v}_t$ lấy trung bình các bình phương quá khứ $x_\tau^2$ với $\tau \le t$. Vì các điểm lặp trước đó lớn hơn, $\sqrt{\hat{v}_t}$ vượt quá $|x_t|$ kể từ bước thứ hai trở đi, nên mỗi cập nhật dịch chuyển ít hơn $\eta$ và co theo cấp số nhân với thừa số $1 - \eta/\sqrt{\hat{v}_t}$. Tại $\eta = 0.1$, thừa số co này siết chặt dần từ $0.9$ ở $t = 1$ xuống $0.67$ ở $t = 48$ khi $\hat{v}_t$ bắt kịp các điểm lặp đang nhỏ dần. Bản thân các điểm lặp hoàn toàn độc lập với $h_2/h_1$. Chỉ duy nhất điều kiện dừng phụ thuộc vào tỷ số độ cong, bởi $f(\mathbf{x}_t) = \tfrac12(h_1 + h_2)\, x_t^2$ đánh trọng số điểm lặp chung theo các độ cong. Vì thế việc làm thung lũng hẹp đi rất nhiều lần chỉ cộng thêm vài bước co cấp số nhân chứ không bao giờ nhân số bước với $\kappa$.

<!--en:1e4bfbe8-->
Đại lượng mà số bước lặp *thực sự* phụ thuộc là khoảng cách xuất phát đo theo đơn vị $\eta$, vì các bước đầu tiên có độ dài xấp xỉ $\eta$ trên mỗi tọa độ bất kể độ cong. Một thí nghiệm ở tiểu mục kế tiếp sẽ kiểm tra trực tiếp cả hai dự đoán này.

<!--en:b77b3ded-->
Tóm lại, Adam đo mỗi tọa độ theo đơn vị kích thước gradient của chính tọa độ đó, khiến phép đổi thang theo từng tọa độ trở nên vô hình đối với nó. Ba lưu ý giới hạn phạm vi tính bất biến này. Thứ nhất, $\epsilon > 0$ phá vỡ tính đối xứng một khi gradient của tọa độ co xuống cỡ $\epsilon$. Thứ hai, mệnh đề không khẳng định gì về phép đổi cơ sở làm pha trộn các tọa độ, điều ta sẽ kiểm nghiệm ngay tiếp theo trên thung lũng bị xoay. Thứ ba, nhìn chung Adam không phải là hạ gradient theo dấu: cập nhật của nó chỉ rút gọn về **bước lấy dấu** $\eta\,\mathrm{sign}(\mathbf{g}_t)$ trong ba trường hợp đặc biệt: tại $t = 1$; khi $\beta_1 = \beta_2 = 0$ (Bài tập :exref:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity`d); và, với $\beta_1 = 0$, bất cứ khi nào độ lớn gradient của mỗi tọa độ không đổi trong suốt vùng nhớ của $\hat{\mathbf{v}}$.

<!--en:599b401d-->
## Co giãn tọa độ và giới hạn của nó

<!--en:19e92af2-->
### Thung lũng căn chỉnh trục và thung lũng xoay

<!--en:5b375ea8-->
Riêng phép co giãn tọa độ cắt giảm được bao nhiêu trong tổng số 6160 bước của hạ gradient, và lợi ích đó có còn giữ được khi xoay thung lũng đi không? Để tách biệt co giãn theo từng tọa độ với động lượng, ta so sánh bốn phương pháp: hạ gradient ở cỡ bước đơn tối ưu; quả cầu nặng ở cỡ bước và hệ số động lượng tối ưu; Adam với $\beta_1 = 0$ chỉ thực hiện đổi thang; và Adam với động lượng mặc định $\beta_1 = 0.9$. Để xoay bài toán đi một góc $\theta$, ta thay $\mathrm{diag}(h)$ bằng $\mathbf{A}_\theta = \mathbf{R}_\theta\, \mathrm{diag}(h)\, \mathbf{R}_\theta^\top$, trong đó $\mathbf{R}_\theta$ là ma trận quay cỡ $2 \times 2$, đồng thời xoay điểm khởi tạo theo cùng góc đó thành $\mathbf{x}_0 = \mathbf{R}_\theta (1, 1)^\top$ để điểm xuất phát giữ nguyên hình chiếu dọc theo cả hai trục độ cong. Tại $\theta = \pi/4$, phép quay cho $\mathbf{A} = \left(\begin{smallmatrix}500.5 & -499.5\\ -499.5 & 500.5\end{smallmatrix}\right)$. Đoạn mã dưới đây định nghĩa thung lũng, vòng lặp đếm số bước để chạm ngưỡng dung sai mục tiêu và ba quy tắc cập nhật tối ưu.

<!--en:4908b919-->
Trước khi đọc số bước lặp, hãy chú ý xem mỗi phương pháp được cung cấp sẵn những thông tin gì. Hạ gradient và quả cầu nặng chạy ở cấu hình tối ưu lý thuyết tính dưới dạng đóng từ hai độ cong thực $1$ và $1000$. Đó là một ưu thế rất hào phóng, bởi trong thực tế không ai biết trước các độ cong cực trị của mạng nơ-ron. Adam không có công thức dạng đóng như vậy, nên ta cấp cho nó đúng cách mà người làm thực nghiệm sẽ dùng: quét một lưới bảy cỡ bước chia đều trên thang log từ $0.002$ đến $2$ (cách nhau theo thừa số khoảng ba lần) và đọc kết quả tốt nhất trên từng hàng. Lưới này chủ ý bỏ qua $\eta = 1$: vì bước đầu tiên của Adam có độ dài $\eta$ trên mọi tọa độ (:numref:`subsec_mdl-schedules-warmup`), xuất phát tại $(1, 1)$ với $\eta = 1$ sẽ nhảy trúng gốc tọa độ ngay sau một bước. Đó chỉ là sự trùng hợp của điểm khởi tạo chứ không phải thước đo công bằng cho tốc độ của bộ tối ưu.

<!--en:3e6314ec-->
Trước tiên xét thung lũng căn chỉnh trục. Chỉ riêng co giãn theo từng tọa độ ($\beta_1 = 0$) đã chỉ cần 22 bước tại cỡ bước tốt nhất, so với 6160 bước của hạ gradient và 296 bước của quả cầu nặng: ít hơn mười ba lần số bước so với phương pháp quả cầu nặng vốn được cho biết trước cả hai độ cong thực, dù bản thân nó không được biết độ cong nào. Hàng kết quả đó cũng làm rõ việc tinh chỉnh Adam thực chất đang điều chỉnh đại lượng gì. Số bước lặp co giãn xấp xỉ theo $1/\eta$, bởi những bước đầu có độ dài khoảng $\eta$ và tổng số bước chủ yếu phản ánh khoảng cách tới điểm cực tiểu tính theo đơn vị độ dài bước. Tuy nhiên, tại hai cỡ bước lớn nhất, riêng phép co giãn không bao giờ hội tụ: điểm lặp vọt lố qua điểm cực tiểu và kẹt vào chu trình nảy qua lại giữa $+\eta/2$ và $-\eta/2$ trên mỗi tọa độ. Như vậy Adam đã đánh đổi một đại lượng chưa biết (độ cong) lấy một đại lượng chưa biết khác: khoảng cách tới điểm cực tiểu đo theo đơn vị $\eta$.

<!--en:65d8a2e1-->
Đưa thêm động lượng mặc định của Adam ($\beta_1 = 0.9$) đưa số bước lặp về khoảng từ 165 đến 205 bước trên toàn bộ dải cỡ bước từ $0.02$ đến $2$. Có hai đặc điểm nổi bật. Thứ nhất là tính bền vững: thay đổi $\eta$ gấp một trăm lần chỉ làm dịch số bước lặp khoảng một phần tư, và hai cỡ bước lớn nhất từng dao động tuần hoàn vô tận khi không có động lượng nay hội tụ gọn gàng nhờ trung bình động lượng dập tắt dấu đan xen. Quả cầu nặng không hề có biên an toàn như vậy: cỡ bước tối ưu của nó nằm sát giới hạn ổn định $(2 + 2\beta)/\lambda_{\max}$ trong phạm vi $0.1\%$ (Bài tập :exref:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum`a của :numref:`sec_mdl-gradient-based-optimization`), nên kết quả 296 bước đòi hỏi phải biết gần như chính xác độ cong lớn nhất. Đặc điểm thứ hai là cái giá của sự bền vững đó: động lượng làm Adam chậm đi khoảng bảy lần so với chỉ dùng co giãn tọa độ. Nguyên nhân là giới hạn co $\sqrt\beta$ từ :numref:`subsec_mdl-momentum-acceleration`: một phép lặp có động lượng $\beta$ làm co mọi mode có nghiệm phức với tốc độ tối đa $\sqrt\beta$ mỗi bước chứ không thể nhanh hơn. Sau khi đổi thang theo từng tọa độ, cả hai tọa độ thực chất cùng chạy trên một mặt bát tròn có số điều kiện bằng một, nơi động lượng tối ưu bằng không. Với $\beta_1 = 0.9$, hệ số co là $\sqrt{0.9} \approx 0.95$ mỗi bước, dự đoán khoảng 230 bước để chạm ngưỡng dung sai, khớp sát với các số đếm quan sát được. Động lượng vốn giúp tăng tốc dọc theo thung lũng có điều kiện xấu lại đóng vai trò lực phanh trên mặt bát tròn, thế nhưng cấu hình mặc định của Adam vẫn áp dụng nó vô điều kiện.

<!--en:7bd57a4e-->
Bây giờ hãy chuyển sang thung lũng xoay. Hạ gradient và quả cầu nặng cần đúng số bước y hệt như trước, vì phép cập nhật của chúng bất biến với phép quay và chỉ đơn giản quay theo bài toán. Phép cập nhật của Adam thì không. Chỉ dùng co giãn tọa độ hoàn toàn thất bại, không chạm tới dung sai ở bất kỳ cỡ bước nào trên lưới. Adam có động lượng vẫn hội tụ, nhưng chỉ ở đầu trên của lưới cỡ bước: số bước tốt nhất của nó là 559 tại $\eta = 2$, gần gấp đôi con số 296 của quả cầu nặng, còn ở cỡ bước nhỏ nhất nó cần tới 12 862 bước, gấp đôi cả hạ gradient thuần túy. Tính bền vững theo cỡ bước cũng tan biến khi số bước lặp giờ trải rộng gấp hơn hai mươi lần trên lưới.

<!--en:6ef861f0-->
Nhận định công bằng vì thế gồm hai nửa rõ rệt. Khi các trục tọa độ thẳng hàng với các phương độ cong chính, co giãn theo từng tọa độ đánh bại quả cầu nặng đã tinh chỉnh hoàn hảo tới một bậc độ lớn mà lại cần ít tri thức tiên nghiệm hơn hẳn. Khi thung lũng bị xoay đi, lợi ích của phép co giãn chéo biến mất hoàn toàn; phần hội tụ còn lại đều nhờ động lượng, và quả cầu nặng được tinh chỉnh tốt thực hiện công việc ấy nhanh gấp đôi. Hãy phân tích kỹ hơn cả hai nửa này.

<!--en:acd76d3c-->
Trên thung lũng căn chỉnh trục, mệnh đề bất biến thang đo dự đoán cả hai tọa độ đi theo dãy điểm lặp giống hệt nhau trong khi tọa độ cứng nhận cỡ bước hiệu dụng nhỏ hơn một nghìn lần. Dưới đây, ta in ra các điểm lặp và cỡ bước hiệu dụng $\eta/\sqrt{\hat{\mathbf{v}}_t}$ của Adam chỉ co giãn ($\epsilon = 0$, $\eta = 0.1$). Hai dòng cuối kiểm nghiệm yếu tố thực sự chi phối số bước lặp bằng cách thay đổi tỷ số độ cong qua năm bậc độ lớn và dời điểm khởi tạo ra xa gốc tọa độ gấp một trăm lần.

<!--en:99fcdd29-->
Ngay từ bước đầu tiên, hai cỡ bước hiệu dụng đã đứng đúng theo tỷ lệ $1000{:}1$, tức tỷ số độ cong thực được khôi phục chỉ từ độ lớn gradient mà không bao giờ lập ma trận Hesse. Hai tọa độ trùng nhau tới giới hạn độ chính xác dấu phẩy động trong suốt quá trình, và cỡ bước hiệu dụng trên tọa độ thoải tăng dần từ $0.1$ lên $0.33$ khi $\hat{v}_t$ thích nghi với các gradient đang co nhỏ. Nâng tỷ số độ cong từ $1$ lên $10^3$ rồi $10^5$ chỉ làm số bước tăng nhẹ từ 40 lên 48 rồi 54: điều kiện bài toán xấu đi một trăm nghìn lần chỉ tốn thêm mười bốn bước. Ngược lại, dời điểm khởi tạo ra xa gấp một trăm lần đẩy số bước vọt lên 4145. Số vòng lặp thực chất đo khoảng cách xuất phát theo đơn vị $\eta$ và hầu như không cảm nhận độ cong.

<!--en:41e7682b-->
Vì sao phép quay $45^\circ$ lại chí mạng đối với toàn bộ cơ chế này? Ma trận sau khi xoay có các phần tử đường chéo xấp xỉ $500$, và phương dốc $(-1, 1)/\sqrt{2}$ chiếu với độ lớn bằng nhau lên cả hai trục tọa độ. Do đó gradient ở mọi tọa độ đều bị chi phối bởi mode dốc, khiến cả hai tọa độ tích lũy ước lượng thang đo gần như giống hệt nhau (trên các lần chạy, giá trị $\hat{v}$ của chúng chênh nhau chưa tới một phần trăm). Vì bộ tiền điều kiện theo từng tọa độ chỉ gán một vô hướng duy nhất cho mỗi tọa độ, nó không thể co nhỏ thành phần dốc trong gradient của một tọa độ mà không co nhỏ thành phần thoải đi đúng bấy nhiêu. Khi hai tọa độ có cùng thang đo, ma trận tiền điều kiện suy biến thành bội vô hướng của ma trận đơn vị. Adam chỉ co giãn ($\beta_1 = 0$) vì thế quay về thành hạ gradient có cỡ bước bị áp đặt bởi mode dốc, bỏ mặc mode thoải bò chậm chạp. Adam với $\beta_1 = 0.9$ quay về thành quả cầu nặng: hệ số động lượng của nó khá gần mức tối ưu $0.88$, nhưng cỡ bước hiệu dụng $\eta/\sqrt{\hat{v}_t}$ lại bị điều khiển bởi lịch sử gradient thay vì độ cong, khiến ngay cả điểm lưới tốt nhất cũng chậm gấp đôi quả cầu nặng đã tinh chỉnh.

<!--en:311747ef-->
Khi không có động lượng, quá trình chạy trên thung lũng xoay kết thúc trong dao động. Khi thành phần dốc ban đầu co lại, $\hat{\mathbf{v}}$ giảm xuống làm cỡ bước hiệu dụng tăng lên cho tới khi vượt qua giới hạn ổn định $2/h_{\max}$ của mode dốc. Tại $\eta = 0.2$ – cỡ bước tối ưu trên thung lũng căn chỉnh trục – mất mát giảm xuống khoảng $10^{-3}$ quanh bước $t = 1{,}700$, ngay thời điểm mode dốc bắt đầu dao động. Dao động ổn định ấy khóa cứng độ lớn gradient, kéo $\hat{\mathbf{v}}_t \to \mathbf{g}_t^2$ khiến bước cập nhật sụp về bước lấy dấu $\eta\,\mathrm{sign}(\mathbf{g}_t)$ có độ dài $\eta\sqrt{2}$ vắt ngang thung lũng. Điểm lặp bị kẹt vĩnh viễn trong một chu trình bậc hai có biên độ $\eta/\sqrt{2}$ với mức mất mát $f = 250\,\eta^2 = 10$ (Bài tập :exref:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity` kiểm chứng công thức này trên toàn lưới cỡ bước). Động lượng lấy trung bình triệt tiêu các bước đan dấu đó, giải thích vì sao các lượt chạy với $\beta_1 = 0.9$ cuối cùng vẫn chạm tới dung sai mục tiêu. :numref:`fig_mdl-opt-per-coordinate` minh họa cả ba hành vi trên một thung lũng đủ nông để vẽ rõ đường mức.

<!--en:2ce1db85-->
![So sánh trên một thung lũng hai chiều ($\kappa=20$; các lượt chạy trong bài dùng $\kappa=10^3$ có đường mức quá hẹp để vẽ) từ cùng một điểm khởi tạo. (a) Hạ gradient với một cỡ bước duy nhất gần giới hạn ổn định dao động ngang qua phương dốc trong khi bò dọc theo phương thoải. (b) Chuẩn hóa theo từng tọa độ (Adam với $\beta_1=0$) đưa cả hai tọa độ dịch chuyển cùng tốc độ và uốn cong mượt mà vào điểm cực tiểu. (c) Xoay thung lũng và điểm khởi tạo đi góc $45^\circ$ làm lệch các trục tọa độ khỏi các phương độ cong, khiến điểm lặp nhích từng chút dọc đáy thung lũng ($f=0.19$ sau 40 bước, so với $4\times10^{-7}$ ở (b)).](../img/mdl-opt-per-coordinate.svg)

<!--en:310c0576-->
**Co giãn theo từng tọa độ triệt tiêu tính điều kiện xấu khi và chỉ khi các trục tọa độ thẳng hàng với các vector riêng của độ cong.** Phép co giãn này chỉ thay đổi metric bằng một ma trận đường chéo, mà không ma trận đường chéo nào nắm bắt được độ cong dọc theo những phương pha trộn nhiều tọa độ. Một ma trận đầy đủ xây dựng từ các tích ngoài $\mathbf{g}_\tau\mathbf{g}_\tau^\top$ sẽ quay theo bài toán và tránh được khuyết điểm ấy, nhưng lưu trữ và nghịch đảo nó quá đắt đỏ đối với mạng nơ-ron lớn. Các bộ tiền điều kiện có cấu trúc ở cuối mục này khắc phục hạn chế đó cho ma trận trọng số bằng cách dùng các nhân tử gọn nhẹ có khả năng pha trộn tọa độ.

<!--en:2a362872-->
### Một phản ví dụ lồi cho Adam

<!--en:26a8ad8c-->
RMSProp và Adam quên dần các gradient quá khứ, trong khi AdaGrad ghi nhớ chúng vô thời hạn. Liệu sự lãng quên ấy có thể khiến ngay cả một bài toán lồi đơn giản trở nên bất khả giải không? :citet:`Reddi.Kale.Kumar.2019` đã chứng minh là có thể, chỉ bằng một dãy tuần hoàn một chiều các hàm mất mát lồi.

<!--en:7ab5b8c6-->
**Mệnh đề (Adam không nhất thiết hội tụ).** *Cho $C > 2$ và xét bài toán tối ưu trực tuyến trên $x \in [-1, 1]$ với dãy hàm mất mát tuần hoàn*

<!--en:218e7b84-->
*Chạy Adam không hiệu chỉnh độ chệch với $\beta_1 = 0$, $\beta_2 = 1/(1 + C^2)$, cỡ bước $\eta_t = \eta/\sqrt{t}$ thỏa mãn $\eta < \sqrt{1 - \beta_2}$, kèm phép chiếu mỗi điểm lặp quay lại đoạn $[-1, 1]$, xuất phát từ $x_1 = 1$. Khi đó $x_t > 0$ với mọi $t$ và $x_{3k+1} = 1$ với mọi $k \ge 0$. Mỗi chu kỳ ba bước cộng thêm ít nhất $2C - 4 > 0$ vào hối tiếc, nên hối tiếc trung bình không bao giờ tiến về không.* :cite:`Reddi.Kale.Kumar.2019`

<!--en:0e799958-->
Ở đây phép chiếu lên $[-1, 1]$ đơn giản là phép cắt ngưỡng (:numref:`sec_mdl-constrained-optimization-duality` trình bày phép chiếu trong trường hợp tổng quát). Vì tổng các gradient trên mỗi chu kỳ ba bước bằng $C - 2 > 0$, điểm cố định tốt nhất khi nhìn lại toàn cục là $x^\star = -1$. Thế nhưng Adam cứ quay trở lại $x = +1$, điểm tệ nhất trên đoạn, vào đầu mỗi chu kỳ. Mỗi chu kỳ tiêu tốn của Adam ít nhất $C - 2$ (chịu mất mát $C$ ở bước đầu tiên tại $x = 1$ và ít nhất $-1$ ở mỗi bước trong hai bước còn lại), trong khi $x^\star = -1$ chịu $-(C - 2)$, tạo ra lượng tăng hối tiếc tối thiểu $2C - 4$ sau mỗi chu kỳ. Chứng minh tiến hành bằng quy nạp qua các chu kỳ; Bài tập :exref:`ex_mdl-adaptive-stochastic-methods-reddi-by-hand` giải chi tiết bước then chốt, trong đó điều kiện $\eta < \sqrt{1 - \beta_2}$ đảm bảo bước lùi xuống vẫn nằm gọn trong $(0, 1]$. Thất bại này cũng không phải hệ quả giả tạo của việc đặt $\beta_1 = 0$: cùng bài báo đó xây dựng được, ứng với mọi cặp tham số cố định thỏa mãn $\beta_1 < \sqrt{\beta_2}$, cả một dãy lồi trực tuyến lẫn một bài toán lồi ngẫu nhiên khiến Adam không hội tụ.

<!--en:cfeb61e0-->
Ta có thể thấy trực tiếp cơ chế này ngay trong một chu kỳ đơn lẻ với $C = 4$ và $\beta_2 = 1/17$, sau khi $v$ đã đi vào chu trình tuần hoàn ổn định. Lần theo các gradient $+4, -1, -1$, ước lượng mômen bậc hai $v$ nhận các giá trị $15.12$, $1.83$ và $1.05$, nên $\sqrt{v}$ lần lượt bằng $3.89$, $1.35$ và $1.02$. Ba độ dịch chuyển hệ quả $-\eta g_t/\sqrt{v_t}$ là

<!--en:e2f22645-->
tạo ra độ trôi ròng $+0.69\,\eta$ mỗi chu kỳ hướng về $+1$. Phép chuẩn hóa kìm hãm gradient lớn nhưng hiếm $+C$ thành một bước dịch xấp xỉ $\eta$ – hầu như không lớn hơn bước dịch sinh bởi một gradient cỡ $1$ – rồi $v$ lại quên sạch đỉnh nhọn $C^2$ chỉ sau hai bước. Gộp lại, hai gradient $-1$ đẩy $x$ đi lên xa hơn quãng đường mà một gradient $+C$ kéo nó đi xuống. Ngược lại, SGD thuần túy với bước $\eta g_t/C$ dịch chuyển các lượng $-\eta$, $+0.25\,\eta$ và $+0.25\,\eta$, đạt độ dịch ròng $-0.5\,\eta$ hướng về điểm tối ưu. Khác với sàn nhiễu của SGD cỡ bước hằng (:numref:`sec_mdl-stochastic-gradient-methods`), độ trôi ngược hướng của Adam không hề biến mất khi thu nhỏ cỡ bước: nó luôn chỉ về $+1$ ở mọi cỡ bước.

<!--en:c89fcc42-->
Để khắc phục khiếm khuyết này, :citet:`Reddi.Kale.Kumar.2019` đề xuất **AMSGrad**, thay $\mathbf{v}_t$ dưới mẫu số bằng giá trị lớn nhất tích lũy $\tilde{\mathbf{v}}_t = \max(\tilde{\mathbf{v}}_{t-1}, \mathbf{v}_t)$ của trung bình chưa hiệu chỉnh. Cỡ bước hiệu dụng $\eta_t/\sqrt{\tilde{v}_t}$ khi đó là dãy không tăng, nên một gradient lớn không bao giờ bị lãng quên. Trong ví dụ tuần hoàn của chúng ta, $\tilde{v}$ luôn được neo cố định ở $15.12$, biến ba độ dịch chuyển thành $-1.03\,\eta$, $+0.26\,\eta$ và $+0.26\,\eta$, cho độ dịch ròng $-0.51\,\eta$ hướng về điểm tối ưu. Như vậy Adam sẽ hội tụ về $+1$, còn AMSGrad và SGD hội tụ về $-1$. Ô mã dưới đây kiểm nghiệm cả ba thuật toán với cùng lịch giảm $1/\sqrt{t}$ xuất phát từ $x = 0$, trung điểm của đoạn, để Adam thậm chí không bị khởi tạo sẵn ở đầu mút xấu.

<!--en:9b327bb1-->
Ở đây `alpha` đóng vai trò của $\eta$ trong mệnh đề, và $\eta = 0.5 < \sqrt{16/17}$ nên giả thiết về cỡ bước được thỏa mãn. Ngay cả khi xuất phát từ trung điểm của đoạn, Adam vẫn tiến thẳng tới $+1$: từ bước $t \approx 300$ trở đi, nó quay lại $+1$ ở mọi chu kỳ và không bao giờ tụt xuống dưới $0.97$. Trong khi đó, AMSGrad và SGD tiến đều đặn tới điểm tối ưu $-1$ và khớp nhau tới hai chữ số thập phân. Phản ví dụ này chứng minh rằng Adam không có đảm bảo hội tụ lồi tổng quát, dù nên đọc nó như một kết quả về sự tồn tại hơn là lời dự báo thất bại trên các bài toán học sâu điển hình.

<!--en:23148934-->
## Suy giảm trọng số tách rời

<!--en:b3edf4e9-->
### Suy giảm ghép chung và suy giảm tách rời

<!--en:724c667f-->
Hầu như mọi công thức huấn luyện hiện đại đều có suy giảm trọng số, buộc bộ tối ưu thích nghi phải đưa ra một lựa chọn thiết kế: có nên đưa số hạng suy giảm đi qua bộ tiền điều kiện hay không? Dưới SGD, sự phân biệt này không tồn tại. Cộng số hạng phạt $\ell_2$ là $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ vào hàm mất mát sẽ cộng thêm $\lambda \mathbf{w}$ vào gradient, và phép cập nhật thu được $\mathbf{w}_t - \eta\,(\mathbf{g}_t + \lambda \mathbf{w}_t) = (1 - \eta\lambda)\, \mathbf{w}_t - \eta\, \mathbf{g}_t$ vừa đồng thời là một bước gradient trên hàm mất mát vừa là phép co đồng đều các trọng số (:numref:`sec_adamw`, nơi ký hiệu trọng số là $\mathbf{x}$). Tuy nhiên bên trong Adam, hai cơ chế ấy lại tách rời nhau. Đưa gradient đã cộng phạt vào :eqref:`eq_mdl-opt-adam` rồi tách riêng số hạng suy giảm (đặt $\beta_1 = 0$ cho rõ ràng, để lượng cập nhật là $-\eta\,(\mathbf{g}_t + \lambda\mathbf{w}_t)/(\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$), mức co rút mỗi bước của tọa độ $i$ trở thành

<!--en:de0b11f2-->
Trong Adam ghép chung, bộ tiền điều kiện chia cả gradient mất mát lẫn gradient số hạng phạt, nên tốc độ co rút của một tọa độ tỷ lệ nghịch với thang độ lớn gradient của nó: những trọng số có gradient lớn hầu như không bị suy giảm, trong khi các trọng số yên ắng lại bị co rút rất mạnh. **AdamW** :cite:`Loshchilov.Hutter.2019` tách rời hai phép toán để chỉ gradient mất mát đi qua bộ tiền điều kiện, còn suy giảm trọng số tác động trực tiếp lên tham số:

<!--en:302a6c6f-->
Giờ đây mọi tọa độ đều co lại theo cùng thừa số $1 - \eta\lambda$ ở mỗi bước giống hệt như trong SGD, còn các trung bình mômen chỉ theo dõi gradient của hàm mất mát.

<!--en:56064a30-->
`torch.optim.Adam(weight_decay=...)` cộng $\lambda\mathbf{w}$ vào gradient: nó thực thi quy tắc ghép chung. `torch.optim.AdamW` thực thi quy tắc tách rời :eqref:`eq_mdl-opt-adamw-decoupled`.

<!--en:12fe1b77-->
`mx.optimizer.Adam(wd=...)` cộng $\lambda\mathbf{w}$ vào gradient: nó thực thi quy tắc ghép chung. `mx.optimizer.AdamW` áp dụng suy giảm trọng số bên ngoài bộ tiền điều kiện.

<!--en:dcfaee23-->
Trong Keras, `weight_decay` là tham số của mọi bộ tối ưu và được áp dụng lên trọng số bên ngoài bộ tiền điều kiện, nên cả `keras.optimizers.Adam(weight_decay=...)` lẫn `keras.optimizers.AdamW` đều thực thi quy tắc tách rời. Muốn dùng quy tắc ghép chung cần cộng tường minh số hạng phạt $\ell_2$ vào hàm mất mát.

<!--en:b8ef462e-->
`optax.adam` không có đối số suy giảm trọng số; `optax.adamw` thực thi quy tắc tách rời. Quy tắc ghép chung đòi hỏi cộng tường minh số hạng phạt vào hàm mất mát, hoặc dùng `optax.chain(optax.add_decayed_weights(lam), optax.adam(eta))` để cộng $\lambda\mathbf{w}$ vào gradient trước khi chuyển vào Adam.

<!--en:20363763-->
Phép kiểm tra sắc bén nhất cho :eqref:`eq_mdl-opt-adamw` là xét một trọng số có gradient mất mát thuần túy là nhiễu kỳ vọng không, khiến suy giảm trọng số trở thành lực trôi có hệ thống duy nhất. Nếu nhiễu có độ lệch chuẩn $\sigma$, thì $\sqrt{\hat{v}} \approx \sigma$, nên ta kỳ vọng Adam ghép chung làm co trọng số về xấp xỉ $e^{-\eta\lambda T/\sigma}$ sau $T$ bước, trong khi AdamW làm co mọi trọng số về $(1 - \eta\lambda)^T$ bất kể $\sigma$. Dưới đây, ta khởi tạo $10^4$ trọng số có thang nhiễu $\sigma = 10$ và $10^4$ trọng số có $\sigma = 0.1$, tất cả đều đặt tại $w = 1$, chạy 4000 bước cho mỗi phương pháp với $\eta = 10^{-3}$ cùng $\lambda = 0.1$, rồi so sánh trung bình từng nhóm với các dự đoán trên.

<!--en:d367a808-->
Chỉ một giá trị $\lambda$ duy nhất lại tạo ra cho hai nhóm tốc độ suy giảm ghép chung lần lượt là $10^{-5}$ và $10^{-3}$ mỗi bước, chênh nhau gấp một trăm lần. Các trọng số nhiều nhiễu giữ lại $0.96$ độ lớn ban đầu đúng như dự đoán, trong khi các trọng số yên ắng tụt xuống khoảng $0.03$, hơi cao hơn một chút so với ước lượng $0.018$. Khoảng chênh nhỏ ấy có nguyên nhân rất dễ hiểu: ở gần $w = 1$, gradient phạt $\lambda w = 0.1$ trên trọng số yên ắng có độ lớn ngang ngửa mức nhiễu và tự thổi phồng $\hat{v}$ của chính nó, làm chậm tốc độ suy giảm lúc ban đầu. Ngược lại, dưới AdamW, cả hai nhóm đều kết thúc ngay tại $0.67 = (1 - \eta\lambda)^{4000}$. Đối với AdamW, dự đoán này chính xác tuyệt đối theo kỳ vọng, vì các bước nhiễu đã chuẩn hóa có kỳ vọng bằng không và hệ số suy giảm nhân giống hệt nhau ở mọi bước.

<!--en:fffcc2e8-->
### Điểm bất động

<!--en:31a51a35-->
Thí nghiệm nhiễu thuần túy không có điểm dừng vì gradient không bao giờ lắng xuống. Tuy nhiên, dưới gradient chính xác, bộ tối ưu có thể dừng hẳn, và tại điểm bất động tham số $\lambda$ lại mang một ý nghĩa khác hẳn đầy bất ngờ.

<!--en:a83d47ae-->
**Mệnh đề (điểm bất động của suy giảm ghép chung và suy giảm tách rời).** *Giả sử gradient $\mathbf{g}(\mathbf{w}) = \nabla\ell(\mathbf{w})$ của hàm mất mát $\ell$ là chính xác (không có nhiễu), cho $\epsilon > 0$, và gọi $\mathbf{w}$ là điểm bất động của một quy tắc cập nhật nếu lượng cập nhật triệt tiêu tại đó sau khi các ước lượng mômen đã ổn định. (a) Adam trên $\ell + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$ có điểm bất động tại $\mathbf{w}$ khi và chỉ khi $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$, trùng với điểm dừng của SGD trên hàm mất mát có phạt. (b) AdamW có điểm bất động tại $\mathbf{w}$ khi và chỉ khi, với mọi tọa độ $i$,*

<!--en:b4d018d0-->
*Do đó mọi điểm bất động của AdamW đều nằm hẳn bên trong hình hộp $|w_i| < 1/\lambda$, và khi $\epsilon \to 0$ điều kiện rút gọn về một lưỡng phân: hoặc $g_i = 0$, hoặc $|w_i| = 1/\lambda$ với $w_i$ trái dấu với $g_i$.*

<!--en:0dbecf85-->
**Chứng minh.** Tại điểm bất động, vector $\mathbf{u}$ đưa vào các trung bình mômen là hằng số, nên $\hat{\mathbf{m}}_t \to \mathbf{u}$ và $\hat{\mathbf{v}}_t \to \mathbf{u}^2$. (a) Với Adam ghép chung, $\mathbf{u} = \mathbf{g} + \lambda\mathbf{w}$, và lượng cập nhật ở tọa độ $i$ tiến tới $-\eta\, u_i/(|u_i| + \epsilon)$, chỉ triệt tiêu khi và chỉ khi $u_i = 0$. (b) Với AdamW, $\mathbf{u} = \mathbf{g}$, nên lượng cập nhật ở tọa độ $i$ tiến tới $-\eta\lambda w_i - \eta\, g_i/(|g_i| + \epsilon)$; cho biểu thức này bằng không rồi nhân hai vế với $(|g_i| + \epsilon)/\eta$ sẽ thu được :eqref:`eq_mdl-opt-adamw-fixed-point`. Lấy giá trị tuyệt đối cho $|w_i| = |g_i|/\bigl(\lambda(|g_i| + \epsilon)\bigr) < 1/\lambda$. Cho $\epsilon \to 0$ biến điều kiện thành $\lambda w_i |g_i| = -g_i$, xảy ra đúng khi $g_i = 0$ hoặc $\lambda w_i = -\mathrm{sign}(g_i)$. $\blacksquare$

<!--en:05dcd101-->
Mệnh đề này đặc trưng hóa các điểm bất động; nó không khẳng định điểm bất động luôn tồn tại hay dãy điểm lặp hội tụ về đó. Lưỡng phân trên cũng không chỉ là hiện tượng kỳ lạ ở giới hạn: vì $1 - \lambda|w_i| = \epsilon/(|g_i| + \epsilon)$, tại $\epsilon = 10^{-8}$ mọi tọa độ hoặc nằm sát biên hình hộp trong tỷ phần $\epsilon/|g_i|$, hoặc có gradient ở cỡ $\epsilon$.

<!--en:f4d7c4be-->
Một ví dụ một chiều giúp thấy rõ sự đối lập. Xét $\ell(w) = \tfrac12 (w - 3)^2$, có điểm cực tiểu không ràng buộc tại $w = 3$. Với $\lambda = \tfrac14$, Adam ghép chung dừng tại điểm cực tiểu có phạt $3/(1 + \lambda) = 2.4$, trong khi AdamW dừng tại $3.0$: hình hộp $|w| \le 4$ chưa chạm biên hoạt động nên suy giảm tách rời giữ nguyên điểm cực tiểu. Với $\lambda = 1$, Adam ghép chung dừng tại $1.5$, còn AdamW bị ghim tại $1.0$, ngay trên biên của hình hộp.

<!--en:097017df-->
Như vậy hai cách diễn giải của $\lambda$ khác biệt hoàn toàn. Trong chế độ bị nhiễu chi phối của quá trình huấn luyện, AdamW áp dụng độ co rút mỗi bước đồng đều trên mọi tọa độ, trong khi Adam ghép chung làm méo độ co rút theo thang độ lớn gradient. Tại các điểm bất động dưới gradient chính xác, vai trò lại đảo ngược: Adam ghép chung bảo toàn nghiệm hậu nghiệm cực đại (MAP) của tiên nghiệm Gauss trên trọng số (:numref:`sec_mdl-maximum_likelihood`), còn AdamW biến $\lambda$ thành bán kính $1/\lambda$ của một hộp ràng buộc $\ell_\infty$ :cite:`Xie.Li.2024`. Bài tập :exref:`ex_mdl-adaptive-stochastic-methods-adamw-linf` kết nối trực tiếp hình hộp này với bài toán tối ưu có ràng buộc.

<!--en:8ba51c39-->
## Khởi động ấm

<!--en:662df56c-->
Tại bước $t = 1$, hai mômen đã hiệu chỉnh độ chệch của Adam là $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ và $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$, nên lượng cập nhật đơn giản là $\eta\,\mathrm{sign}(\mathbf{g}_1)$, một bước có kích thước trọn $\eta$ trên mọi tọa độ. Một tọa độ có gradient $10^{-6}$ dịch chuyển xa ngang với tọa độ có gradient $10^3$, chỉ dựa trên bằng chứng từ một minibatch duy nhất. **Khởi động ấm** tăng dần cỡ bước từ mức gần không trong những bước mở đầu quá trình huấn luyện :cite:`Goyal.Dollar.Girshick.ea.2017`, giữ cho các cập nhật sớm này đủ nhỏ. Người ta rất dễ đổ lỗi sự mất ổn định ban đầu này cho bộ tiền điều kiện $\hat{\mathbf{v}}_t$, vốn chỉ dựa trên một mẫu duy nhất tại $t = 1$. Thế nhưng một thí nghiệm đơn giản cho thấy nguyên nhân thực sự nằm ở chỗ khác.

<!--en:91368d6f-->
Một bước có kích thước $\eta$ có thực sự quá lớn không? Không hề quá lớn đối với tọa độ có gradient nhất quán, vì bước đi ở trạng thái dừng của nó cũng bằng $\eta$. Tuy nhiên, đối với tọa độ có gradient thuần túy là nhiễu, đó là chuyển động lãng phí. Để đo độ lớn của chuyển động lãng phí ấy, ta rút $2 \times 10^4$ tọa độ gradient độc lập từ $\mathcal{N}(0, 1)$ ở mỗi bước, chạy Adam mặc định và theo dõi căn trung bình bình phương của lượng cập nhật theo đơn vị $\eta$. Ta so sánh bốn đường cong: Adam tiêu chuẩn; Adam khi thay $\hat{\mathbf{v}}_t$ bằng phương sai chính xác $\sigma^2 = 1$ (loại bỏ hoàn toàn sai số ước lượng bộ tiền điều kiện); Adam bỏ cả hai hiệu chỉnh độ chệch; và Adam nhân với lịch khởi động ấm tuyến tính trong $20$ bước đầu tiên.

<!--en:8f93d401-->
Adam tiêu chuẩn bắt đầu với lượng cập nhật RMS bằng $1.00\,\eta$, giảm xuống $0.33\,\eta$ ở $t = 10$, rồi ổn định sau khoảng năm mươi bước tại $\sqrt{(1 - \beta_1)/(1 + \beta_1)}\,\eta = 0.23\,\eta$, đúng bằng kích thước trạng thái dừng của trung bình trượt hàm mũ trên nhiễu đơn vị độc lập. Như vậy trên một tọa độ thuần nhiễu, những bước mở đầu của Adam lớn gấp khoảng bốn lần kích thước trạng thái dừng và giai đoạn quá độ này kéo dài khoảng mười bước.

<!--en:1f64076c-->
Bộ tiền điều kiện nhiễu có phải thủ phạm không? Đường cong thứ hai trả lời là không. Thay $\hat{\mathbf{v}}_t$ bằng phương sai chính xác giữ nguyên cập nhật RMS trong phạm vi $0.01$ ở mọi bước (chỉ là nhiễu lấy mẫu của $2 \times 10^4$ tọa độ). Hệ số phình gấp bốn lần thực chất đến từ trung bình *động lượng*, vốn cần xấp xỉ $1/(1 - \beta_1) = 10$ bước để làm trơn nhiễu độc lập. Tác dụng thực sự của bộ tiền điều kiện tại $t = 1$ là san bằng các tọa độ có thang đo khác nhau, một hiệu ứng bị ẩn đi khi mọi tọa độ đều có chung $\sigma = 1$.

<!--en:0a3d43a1-->
Hiệu chỉnh độ chệch quan trọng hơn rất nhiều. Nếu bỏ nó, cập nhật mở đầu vọt lên $3.16\,\eta$ – khớp với hệ số $(1 - \beta_1)/\sqrt{1 - \beta_2}$ trong :numref:`fig_mdl-opt-bias-correction` – và giai đoạn quá độ kéo dài từ mười bước thành hàng trăm bước: lượng cập nhật vẫn quanh mức $0.75\,\eta$ tại $t = 100$ và $0.29\,\eta$ tại $t = 1000$, bởi $\mathbf{v}_t$ chưa hiệu chỉnh được lấp đầy theo thang thời gian chậm $1/(1 - \beta_2) = 1000$. Một bộ tối ưu không hiệu chỉnh độ chệch sẽ cần tới một nghìn bước khởi động ấm chỉ để triệt tiêu hệ lụy từ chính phép khởi tạo bằng không của nó. Khi đã có hiệu chỉnh độ chệch, một đường dốc tuyến tính chỉ dài $20$ bước là đủ chế ngự phần quá độ còn lại, giữ đường cong khởi động ấm luôn nằm dưới $0.26\,\eta$.

<!--en:03533d22-->
Điều đó giải thích cho các lịch khởi động ấm dài vài chục bước, chứ chưa giải thích các lịch dài hàng nghìn bước thường gặp trong huấn luyện quy mô lớn. Những lịch khởi động ấm dài hơn đáp ứng một cơ chế thứ hai không xuất hiện trong mô hình nhiễu trên: độ cong. Một cỡ bước chỉ ổn định khi nằm dưới mức trần $2/\lambda_{\max}$ do phương có độ cong dốc nhất áp đặt (:numref:`subsec_mdl-quadratic-model`). Ngay sau khi khởi tạo ngẫu nhiên, độ cong đó có thể lớn bất thường và dịch chuyển rất nhanh, nên một cỡ bước an toàn ở giai đoạn sau của quá trình huấn luyện có thể mất ổn định lúc ban đầu. :numref:`subsec_scheduler-warmup` xem xét lại cả hai cơ chế trên mạng nơ-ron thực tế và đo trực tiếp cỡ bước ở những vòng lặp đầu tiên.

<!--en:88072fff-->
## Các bộ tiền điều kiện có cấu trúc

<!--en:60b912af-->
### Các nhân tử Kronecker

<!--en:ddb91a09-->
Thung lũng xoay của chúng ta đã đánh bại mọi bộ tiền điều kiện đường chéo. Tất cả các phương pháp trong mục này đều mang chung dạng có tiền điều kiện $\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\, \mathbf{P}_t^{-1} \mathbf{g}_t$ ứng với một ma trận xác định dương $\mathbf{P}_t$: hạ gradient dùng $\mathbf{P} = \mathbf{I}$, phương pháp Newton dùng ma trận Hesse $\nabla^2 f$, còn Adam dùng ma trận đường chéo ước lượng từ các gradient quá khứ. Một ma trận độ cong đầy đủ nắm bắt được độ dốc theo mọi phương – dù có thẳng hàng với trục tọa độ hay không – nhưng lại quá khổng lồ để lưu trữ. Riêng một ma trận trọng số cỡ $4096 \times 4096$ đã có $1.7 \times 10^7$ tham số; ma trận độ cong đầy đủ của nó sẽ chứa $2.8 \times 10^{14}$ phần tử, đòi hỏi khoảng hai petabyte ở độ chính xác kép.

<!--en:5459c0b2-->
Yếu tố mở ra giải pháp dung hòa là các tham số mạng nơ-ron được tổ chức thành từng ma trận. Xét một tầng tuyến tính $\mathbf{y} = \mathbf{W}\mathbf{a}$ có ma trận trọng số $\mathbf{W} \in \mathbb{R}^{m \times n}$, đầu vào $\mathbf{a} \in \mathbb{R}^n$ và gradient đầu ra $\boldsymbol{\delta} = \partial\ell/\partial\mathbf{y} \in \mathbb{R}^m$. Gradient theo $\mathbf{W}$ là tích ngoài hạng một $\boldsymbol{\delta}\mathbf{a}^\top$. Ký hiệu $\mathrm{vec}(\mathbf{V})$ cho vector thu được bằng cách xếp chồng các cột của ma trận $\mathbf{V}$, ta có $\mathrm{vec}(\boldsymbol{\delta}\mathbf{a}^\top) = \mathbf{a} \otimes \boldsymbol{\delta}$, trong đó **tích Kronecker** $\mathbf{B} \otimes \mathbf{D}$ là ma trận khối mà khối thứ $(i, j)$ bằng $b_{ij}\mathbf{D}$.

<!--en:142468bc-->
Độ cong tích ngoài của tầng này – tức khối của ma trận thông tin Fisher $\mathbb{E}[\nabla\log p\,\nabla\log p^\top]$ (sẽ nghiên cứu trong :numref:`sec_mdl-maximum_likelihood`) ứng với $\mathbf{W}$ – do đó bằng $\mathbb{E}\bigl[(\mathbf{a}\mathbf{a}^\top) \otimes (\boldsymbol{\delta}\boldsymbol{\delta}^\top)\bigr]$. **K-FAC** :cite:`Martens.Grosse.2015` xấp xỉ kỳ vọng này bằng tích Kronecker $\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}$, trong đó $\mathbf{S}_{\mathrm{in}} = \mathbb{E}[\mathbf{a}\mathbf{a}^\top]$ có cỡ $n \times n$ và $\mathbf{S}_{\mathrm{out}} = \mathbb{E}[\boldsymbol{\delta}\boldsymbol{\delta}^\top]$ có cỡ $m \times m$. Phân tích nhân tử này sẽ chính xác nếu đầu vào và gradient đầu ra độc lập thống kê; không ai kỳ vọng điều đó đúng trong một mạng đã huấn luyện, nhưng xấp xỉ này vẫn được chọn vì có thể nghịch đảo với chi phí rất rẻ.

<!--en:886d89a0-->
Cụ thể, nghịch đảo của một tích Kronecker tác động trực tiếp lên ma trận gradient chưa xếp chồng. Với các nhân tử đối xứng khả nghịch:

<!--en:bdd447e3-->
Để kiểm chứng đồng nhất thức này, hãy viết cột $j$ của tích $\mathbf{D}\mathbf{V}\mathbf{B}$ thành $\sum_k b_{kj}\, \mathbf{D}\mathbf{v}_k$, trong đó $\mathbf{v}_k$ là cột $k$ của $\mathbf{V}$. Xếp chồng các cột ấy lại tạo ra tích khối $(\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$, nên $\mathrm{vec}(\mathbf{D}\mathbf{V}\mathbf{B}) = (\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$. Kết hợp $(\mathbf{B} \otimes \mathbf{D})^{-1} = \mathbf{B}^{-1} \otimes \mathbf{D}^{-1}$ với tính đối xứng của các nhân tử, đặt $\mathbf{B} = \mathbf{S}_{\mathrm{in}}^{-1}$ và $\mathbf{D} = \mathbf{S}_{\mathrm{out}}^{-1}$ sẽ suy ra :eqref:`eq_mdl-opt-kronecker`. Bằng cách đó, một ma trận độ cong có $(mn)^2$ phần tử được nghịch đảo và áp dụng thông qua hai phép nghịch đảo nhỏ gọn cỡ $n$ và $m$. Ô mã dưới đây đối chiếu dung lượng lưu trữ và số phép toán cho tầng cỡ $4096 \times 4096$.

<!--en:65faa8c8-->
Phép phân tích nhân tử cắt giảm lượng lưu trữ từ $2.8 \times 10^{14}$ phần tử xuống còn $3.4 \times 10^7$, và cắt giảm chi phí nghịch đảo từ $4.7 \times 10^{21}$ phép toán xuống xấp xỉ $1.4 \times 10^{11}$.

<!--en:fa8c223c-->
### K-FAC, Shampoo và Muon

<!--en:39747b8b-->
Đồng nhất thức Kronecker để mở hai lựa chọn: phân tích nhân tử cho những ma trận nào và lấy số mũ bằng bao nhiêu. Các bộ tối ưu có cấu trúc hiện đại đều mang chung dạng tiền điều kiện hai phía $\mathbf{G} \mapsto \mathbf{P}_{\mathrm{l}}^{-a}\mathbf{G}\,\mathbf{P}_{\mathrm{r}}^{-a}$ tác động lên ma trận gradient $\mathbf{G}$ của tầng (in đậm để phân biệt với cận gradient vô hướng $G$ trong phân tích hối tiếc). Gộp lại, chúng tạo nên bước tiến tự nhiên từ co giãn chéo của Adam lên chuẩn hóa cấp độ ma trận.

<!--en:0d6c4c71-->
K-FAC xây dựng hai nhân tử từ mômen bậc hai của đầu vào tầng và gradient đầu ra với số mũ $a = 1$. Nó xấp xỉ phép tiền điều kiện bằng ma trận thông tin Fisher – tức **gradient tự nhiên** :cite:`Amari.1998`, chính là góc nhìn metric của AdaGrad khi dùng ma trận Fisher làm metric. Đối với entropy chéo softmax và mất mát bình phương, ma trận Fisher (với nhãn lấy mẫu từ mô hình) trùng với ma trận Gauss–Newton, một xấp xỉ xác định nửa dương của ma trận Hesse thu được khi lược bỏ số hạng chứa đạo hàm bậc hai của mạng. Do đó trên các hàm mất mát này, K-FAC thực sự xấp xỉ độ cong.

<!--en:0cf51a1e-->
Thay vào đó, **Shampoo** :cite:`Gupta.Koren.Singer.2018` xây dựng nhân tử trái và nhân tử phải trực tiếp từ các ma trận gradient tích lũy theo tinh thần AdaGrad, đặt $\mathbf{P}_{\mathrm{l}} = \sum_t \mathbf{G}_t\mathbf{G}_t^\top$ và $\mathbf{P}_{\mathrm{r}} = \sum_t \mathbf{G}_t^\top\mathbf{G}_t$ với $a = \tfrac14$. **Muon** :cite:`Jordan.Jin.Boza.ea.2024` có thể được xem là Shampoo không nhớ: chỉ dùng ma trận hiện tại $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ (giả sử vuông và khả nghịch),

<!--en:5f530062-->
chính là nhân tử cực của $\mathbf{G}$. Nó giữ nguyên các vector suy biến của $\mathbf{G}$ đồng thời đưa mọi giá trị suy biến về một. Nếu Adam san bằng các tọa độ của bước cập nhật thì Muon san bằng các phương suy biến của nó, và khác với chuẩn hóa theo từng tọa độ, ánh xạ này giao hoán với mọi phép quay trực giao trên hàng và cột (Bài tập :exref:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity`d). Muon trong vai trò bộ tối ưu thực tế – áp dụng phép trực giao hóa này lên ma trận động lượng – được trình bày ở phần chính (:numref:`sec_muon`), còn phép lặp Newton–Schulz tính nhân tử cực thuần túy bằng phép nhân ma trận được phân tích trong :numref:`subsec_mdl-orthogonalized-updates`.

<!--en:3bb1f9b7-->
Không phương pháp nào trong ba phương pháp trên tái tạo toàn bộ phương pháp Newton. Muon không lưu các ma trận mômen bậc hai và chỉ cần vài phép nhân ma trận mỗi bước, trong khi K-FAC và Shampoo phải nghịch đảo hoặc khai căn ma trận trên hai nhân tử và thường khấu hao chi phí đó qua nhiều bước lặp. Hơn nữa, mọi kết quả tích cực trong mục này đều giả định độ cong thẳng hàng hoặc với các trục tọa độ, hoặc với cấu trúc Kronecker của từng tầng riêng lẻ. Vì độ cong thực sự của mạng nơ-ron sâu vừa không chéo vừa không cố định, việc giải thích vì sao các phương pháp thích nghi này lại đạt hiệu quả cao đến thế trong thực tế vẫn là một câu hỏi mở đang được nghiên cứu sôi nổi.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:ab35c525-->
Chia lượng cập nhật của mỗi tọa độ cho căn trung bình bình phương của các gradient quá khứ – sợi dây chung liên kết AdaGrad, RMSProp và Adam – giúp loại bỏ hoàn toàn số điều kiện bất cứ khi nào độ cong thẳng hàng với các trục tọa độ. Với $\epsilon = 0$, dãy điểm lặp của Adam bất biến ngặt trước phép đổi thang từng tọa độ, cho phép riêng phép đổi thang đánh bại phương pháp quả cầu nặng đã tinh chỉnh tối ưu tới một bậc độ lớn trên thung lũng căn chỉnh trục. Thế nhưng chỉ cần xoay thung lũng đi $45^\circ$, lợi thế ấy tan biến: chỉ dùng co giãn không bao giờ hội tụ, còn Adam có động lượng mất số bước gấp khoảng hai lần quả cầu nặng.

<!--en:ca71d1bd-->
Quên dần các gradient quá khứ làm nảy sinh thêm nhiều điểm tinh tế. Trên một dãy tuần hoàn các hàm mất mát lồi, bộ nhớ mômen bậc hai ngắn của Adam có thể đẩy nó tới điểm tệ nhất của miền xác định, một lỗi được khắc phục bằng cực đại tích lũy của AMSGrad. Với suy giảm trọng số, đưa số hạng phạt $\ell_2$ đi qua Adam làm mức co rút của mỗi tọa độ tỷ lệ nghịch với độ lớn gradient trong khi vẫn bảo toàn điểm bất động MAP; AdamW tách rời suy giảm trọng số để mọi tọa độ co đồng đều ở mỗi bước, qua đó biến $\lambda$ thành bán kính $1/\lambda$ của một hộp $\ell_\infty$ tại các điểm bất động dưới gradient chính xác.

<!--en:9896e968-->
Cuối cùng, những bước cập nhật mở đầu của Adam trên các tọa độ thuần nhiễu lớn gấp khoảng bốn lần kích thước trạng thái dừng do trung bình động lượng chứ không phải do bộ tiền điều kiện, và việc bỏ hiệu chỉnh độ chệch còn thổi phồng chúng mạnh hơn nhiều trong hàng trăm bước; các lịch khởi động ấm dài hơn trong thực hành lại nhằm xử lý độ cong lớn lúc đầu huấn luyện. Vượt ra ngoài co giãn chéo, các bộ tiền điều kiện phân tích Kronecker như K-FAC, Shampoo và Muon nắm bắt cấu trúc tương quan chéo tọa độ bên trong ma trận trọng số thông qua hai nhân tử gọn nhẹ, trong đó Muon san bằng mọi phương suy biến trong bước cập nhật của tầng.

<!--en:2294243a-->
## Bài tập

<!--en:915d4364-->
1. **AdaGrad dưới góc nhìn metric.** Bài tập :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`b của :numref:`sec_mdl-gradient-based-optimization` đã chỉ ra rằng hướng hạ dốc nhanh nhất dưới chuẩn $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P} \mathbf{d}}$ tỷ lệ với $-\mathbf{P}^{-1}\nabla f$.
    1. Đặt $\mathbf{P}_t = \mathrm{diag}\bigl(\sqrt{\mathbf{s}_t}\bigr) + \epsilon \mathbf{I}$ với $\mathbf{s}_t = \sum_{\tau \le t} \mathbf{g}_\tau^2$ và hãy khôi phục :eqref:`eq_mdl-opt-adagrad`.
    1. Thay hàm mục tiêu $f$ bằng $cf$ với hằng số $c > 0$ và đặt $\epsilon = 0$. Phép cập nhật AdaGrad thay đổi như thế nào? Nó sẽ thay đổi ra sao nếu $\mathbf{P}_t$ được dựng từ $\mathbf{s}_t$ thay vì $\sqrt{\mathbf{s}_t}$? Hãy so sánh cả hai trường hợp với hạ gradient và với phương pháp Newton.
    1. Giả sử gradient của một tọa độ độc lập cùng phân phối với $\mathbb{E}[g_{t,i}^2] = \sigma^2$. Cỡ bước hiệu dụng của tọa độ đó suy giảm theo $t$ nhanh thế nào dưới mỗi cách chọn trong hai cách trên, và phụ thuộc vào $\sigma$ ra sao?
   :exlabel:`ex_mdl-adaptive-stochastic-methods-adagrad-metric-view`

<!--en:ddefe05e-->
1. **Gradient tập trung và cận của AdaGrad.** Sai khác các thừa số hằng, hạ gradient trực tuyến có chiếu với cỡ bước toàn cục đã tinh chỉnh đạt hối tiếc $D_2 G \sqrt{T}$ trên tập lồi có đường kính Euclid $D_2$ khi $\|\mathbf{g}_t\| \le G$ (Bài tập :exref:`ex_mdl-adaptive-stochastic-methods-regret-ogd`). AdaGrad chéo có hối tiếc $D_\infty \sum_{i=1}^{d} \sqrt{\sum_{t=1}^{T} g_{t,i}^2}$, trong đó $D_\infty$ là đường kính của tập theo chuẩn $\ell_\infty$ :cite:`Duchi.Hazan.Singer.2011`. Xét hình hộp $[-1, 1]^d$ và các gradient one-hot: ở mỗi bước có đúng một tọa độ $i$, được rút độc lập với xác suất $p_i$, nhận gradient $+1$ hoặc $-1$, còn mọi tọa độ khác nhận $0$.
    1. Hãy tính cả hai cận. Với AdaGrad, hãy chặn kỳ vọng của từng căn bậc hai bằng bất đẳng thức Jensen và chỉ ra rằng tỷ số giữa cận của AdaGrad và cận của hạ gradient tối đa bằng $\sum_i \sqrt{p_i}/\sqrt{d}$.
    1. Hãy tính giá trị tỷ số đó cho $p_i$ phân phối đều và cho tần suất Zipf $p_i \propto i^{-\alpha}$ với $d = 10^4$ và $\alpha \in \{1, 2, 3\}$.
    1. Tần suất từ trong văn bản tự nhiên tuân theo định luật Zipf với $\alpha \approx 1$, nơi tỷ số bạn tìm được vào khoảng $0.63$. Một mô hình túi từ thu nhận được bao nhiêu phần của thừa số $\sqrt{d}$ nêu trong :numref:`subsec_mdl-per-coordinate`? Phân phối khối lượng gradient nào sẽ đạt trọn vẹn toàn bộ thừa số đó?
   :exlabel:`ex_mdl-adaptive-stochastic-methods-concentrated-gradients`

<!--en:d7f40a1b-->
1. **Giải tay phản ví dụ Reddi.** Lấy $C = 4$, $\beta_1 = 0$, $\beta_2 = 1/(1 + C^2) = 1/17$ như trong mệnh đề và bỏ hiệu chỉnh độ chệch giống hàm `online`.
    1. Giả sử cỡ bước cố định $\eta$, điểm lặp nằm ở phần trong của $[-1, 1]$ và $v_t$ đã đi vào quy luật tuần hoàn ổn định. Ký hiệu $v_a$ là giá trị của $v$ ngay sau bước $+C$, hãy giải hệ truy hồi ba bước tìm $v_a$ dưới dạng đóng, từ đó suy ra ba giá trị tuần hoàn $15.12$, $1.83$, $1.05$ cùng ba độ dịch chuyển nêu trong bài. Hãy tính ba bước $\eta g_t/C$ của SGD. Adam phóng đại những bước nào so với SGD, và vì sao?
    1. AMSGrad thay $v_t$ bằng $\tilde{v}_t = \max(\tilde{v}_{t-1}, v_t)$. Hãy chỉ ra rằng cỡ bước hiệu dụng $\eta_t/\sqrt{\tilde{v}_t}$ là dãy không tăng theo $t$ bất cứ khi nào $\eta_t$ không tăng. Hãy tính ba độ dịch chuyển của nó trong chế độ tuần hoàn và chứng minh độ dịch ròng bằng $-0.51\,\eta$.
    1. Mệnh đề đòi hỏi $\eta < \sqrt{1 - \beta_2}$ đối với dãy cỡ bước $\eta_t = \eta/\sqrt{t}$. Hãy chỉ rõ điều kiện này được dùng ở đâu: xuất phát một chu kỳ tại $x = 1$, hãy dùng $v \ge (1-\beta_2)C^2$ sau gradient $+C$ để chỉ ra rằng bước đầu tiên của chu kỳ rơi vào $(0, 1)$, nhờ đó phép chiếu không tác động lên bước này.
   :exlabel:`ex_mdl-adaptive-stochastic-methods-reddi-by-hand`

<!--en:2e9f42d0-->
1. **Hối tiếc của hạ gradient trực tuyến.** ● Hạ gradient trực tuyến có chiếu thực hiện $\mathbf{x}_{t+1} = \Pi_{\mathcal{C}}(\mathbf{x}_t - \eta_t \mathbf{g}_t)$ với $\mathbf{g}_t = \nabla f_t(\mathbf{x}_t)$, trong đó $\Pi_{\mathcal{C}}$ là phép chiếu Euclid lên tập lồi đóng $\mathcal{C}$ có đường kính $D$, $\|\mathbf{g}_t\| \le G$ và dãy cỡ bước $\eta_t$ không tăng :cite:`Zinkevich.2003`.
    1. Hãy chứng minh hối tiếc thỏa mãn

       $$\sum_{t=1}^{T} f_t(\mathbf{x}_t) - \min_{\mathbf{x} \in \mathcal{C}} \sum_{t=1}^{T} f_t(\mathbf{x}) \;\le\; \frac{D^2}{2\eta_T} + \frac{G^2}{2} \sum_{t=1}^{T} \eta_t.$$

       Hãy xuất phát từ $f_t(\mathbf{x}_t) - f_t(\mathbf{x}) \le \mathbf{g}_t^\top(\mathbf{x}_t - \mathbf{x})$ và sử dụng tính chất phép chiếu không làm tăng khoảng cách tới các điểm thuộc $\mathcal{C}$.
    1. Hãy chỉ ra rằng $\eta_t = D/(G\sqrt{t})$ cho mức hối tiếc tối đa $\tfrac32 DG\sqrt{T}$, còn với $\eta_t = c/t$ thì cận tăng tuyến tính theo $T$ với mọi $c > 0$.
    1. Hãy kết hợp hai cận trên với tốc độ suy giảm ở Bài tập :exref:`ex_mdl-adaptive-stochastic-methods-adagrad-metric-view`c để giải thích vì sao AdaGrad chia cho $\sqrt{\mathbf{s}_t}$ chứ không chia cho $\mathbf{s}_t$.
   :exlabel:`ex_mdl-adaptive-stochastic-methods-regret-ogd`

<!--en:235dcc95-->
1. [code] **Độ nhạy với phép quay.** ● Hãy sử dụng `rotated`, `run` và các hàm tạo bộ cập nhật trong ô mã `#adaptive-stochastic-methods-adam-vs-gd`.
    1. Hãy chỉ ra rằng các điểm lặp của hạ gradient và của quả cầu nặng trên $\mathbf{A}_\theta$ xuất phát từ $\mathbf{R}_\theta(1, 1)^\top$ đúng bằng $\mathbf{R}_\theta$ nhân với các điểm lặp của chúng trên thung lũng căn chỉnh trục, suy ra số bước lặp của chúng không phụ thuộc vào $\theta$.
    1. Với $\beta_1 = 0$ tại $\theta = \pi/4$, hãy in giá trị $f$ sau $40{,}000$ bước ứng với từng $\eta$ trên lưới của bảng và so sánh với công thức $250\,\eta^2$ trong bài. Thành phần nào của Adam mang lại phần lợi thế còn sót lại so với hạ gradient?
    1. Hãy in các cỡ bước hiệu dụng theo từng tọa độ của Adam tại $\theta = \pi/16$. Vì sao ngay cả một góc quay nhỏ như vậy cũng xóa bỏ phần lớn tỷ số cỡ bước mà Adam xây dựng được trên thung lũng căn chỉnh trục?
    1. Bài tập :exref:`ex_mdl-gradient-based-optimization-steepest-other-norms` của :numref:`sec_mdl-gradient-based-optimization` xác định $-\mathrm{sign}(\mathbf{g})$ là phương giảm nhanh nhất dưới chuẩn $\ell_\infty$ và $-\mathbf{U}\mathbf{V}^\top$ là phương giảm nhanh nhất dưới chuẩn phổ, với $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$. Hãy chỉ ra rằng Adam với $\beta_1 = \beta_2 = 0$ và $\epsilon = 0$ bước dọc theo $-\mathrm{sign}(\mathbf{g}_t)$. Tiếp theo, cho $\mathbf{Q}_1$ và $\mathbf{Q}_2$ là hai ma trận trực giao, hãy chứng minh ánh xạ $\mathbf{G} \mapsto \mathbf{U}\mathbf{V}^\top$ giao hoán với $\mathbf{G} \mapsto \mathbf{Q}_1 \mathbf{G} \mathbf{Q}_2$, và tìm một ví dụ cỡ $2 \times 2$ mà ánh xạ lấy dấu không giao hoán. Kết quả này gợi ý gì về độ nhạy phép quay của Muon so với Adam?
   :exlabel:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity`

<!--en:990611fd-->
1. [extended] **Ràng buộc $\ell_\infty$ ngầm của AdamW.** ●● Mệnh đề trong :numref:`subsec_mdl-decoupled-weight-decay` cho thấy các điểm bất động của AdamW nằm trong hình hộp $|w_i| < 1/\lambda$, và khi $\epsilon \to 0$ thì nằm ngay trên biên của hộp tại mọi nơi gradient khác không. :citet:`Xie.Li.2024` chứng minh rằng nếu AdamW toàn batch với $\beta_1 \le \beta_2$ và lịch cỡ bước không tăng có tổng phân kỳ hội tụ, thì giới hạn của nó là một điểm KKT của bài toán $\min_{\mathbf{w}} \ell(\mathbf{w})$ thỏa mãn $\|\mathbf{w}\|_\infty \le 1/\lambda$.
    1. Một điểm chấp nhận được $\mathbf{w}$ là điểm KKT của bài toán này (:numref:`sec_mdl-constrained-optimization-duality` thiết lập điều kiện tổng quát) khi mọi tọa độ thỏa mãn $\partial_i \ell(\mathbf{w}) = 0$ nếu $|w_i| < 1/\lambda$ và $w_i\, \partial_i \ell(\mathbf{w}) \le 0$ nếu $|w_i| = 1/\lambda$. Hãy chỉ ra rằng tại một điểm như vậy, không có phương chấp nhận được nào làm giảm $\ell$ đến bậc nhất.
    1. Đặt $\epsilon = 0$, tức bối cảnh của định lý, vào điều kiện AdamW :eqref:`eq_mdl-opt-adamw-fixed-point`. Hãy chỉ ra rằng mọi tọa độ có $\partial_i \ell \ne 0$ đều thỏa mãn điều kiện KKT. Vì sao riêng phương trình điều kiện đó chưa đủ để suy ra $|w_i| \le 1/\lambda$ cho tọa độ có gradient triệt tiêu?
    1. Hãy sinh dữ liệu hồi quy logistic tách được tuyến tính với $n = 100$, $d = 5$, các đặc trưng phân phối chuẩn tắc và nhãn $y_i = \mathrm{sign}(\mathbf{x}_i^\top \mathbf{w}_{\mathrm{true}})$, sao cho hàm mất mát chưa điều chuẩn không có điểm cực tiểu hữu hạn. Chạy AdamW toàn batch với $\epsilon = 10^{-16}$ trong $5 \times 10^4$ bước, cho $\eta$ giảm từ $10^{-2}$ về $0$ theo lịch cosin, ứng với $\lambda \in \{0.05, 0.1, 0.2\}$. Hãy đối chiếu kết quả với nghiệm của bài toán ràng buộc hộp tính bằng hạ gradient có chiếu (ở đây cắt từng tọa độ vào $[-1/\lambda, 1/\lambda]$ sau mỗi bước gradient), cũng như với Adam chạy trên $\ell + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$.
    1. Hãy lặp lại các lượt chạy AdamW với gradient minibatch cỡ $10$ và $50$. Điểm lặp dừng ở đâu so với hình hộp, và vì sao?
    1. Theo các kết quả trên, tham số $\lambda$ kiểm soát điều gì trong AdamW, và điều đó khác gì so với cách hiểu $\lambda$ từ tiên nghiệm Gauss trong :numref:`sec_mdl-maximum_likelihood`?
   :exlabel:`ex_mdl-adaptive-stochastic-methods-adamw-linf`

<!--en:a60e1f77-->
1. **Đồng nhất thức Kronecker và chi phí tính toán.** Sử dụng quy ước xếp chồng theo cột cho $\mathrm{vec}$.
    1. Hãy chứng minh $\mathrm{vec}(\mathbf{D}\mathbf{V}\mathbf{B}) = (\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$ bằng cách viết tường minh cột $j$ của tích, và chứng minh $(\mathbf{B} \otimes \mathbf{D})(\mathbf{B}' \otimes \mathbf{D}') = (\mathbf{B}\mathbf{B}') \otimes (\mathbf{D}\mathbf{D}')$.
    1. Hãy suy ra :eqref:`eq_mdl-opt-kronecker` cho các nhân tử đối xứng khả nghịch. Công thức nào thay thế nó khi các nhân tử không đối xứng, và công thức nào dùng khi xếp chồng theo hàng?
    1. Với một tầng cỡ $m \times n$, hãy đếm số phép toán cần thiết để nghịch đảo ma trận đầy đủ cỡ $mn \times mn$ rồi áp dụng nó, so với nghịch đảo hai nhân tử rồi áp dụng chúng qua :eqref:`eq_mdl-opt-kronecker` ($O(m^3 + n^3 + mn(m + n))$). Hãy tính giá trị cả hai biểu thức tại $m = n = 4096$ và tại $m = 4096$, $n = 16384$.
    1. Với một gradient đơn lẻ $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$, đặt $\mathbf{P}_{\mathrm{l}} = \mathbf{G}\mathbf{G}^\top$ và $\mathbf{P}_{\mathrm{r}} = \mathbf{G}^\top\mathbf{G}$. Hãy chỉ ra rằng bước cập nhật Shampoo $\mathbf{P}_{\mathrm{l}}^{-1/4}\mathbf{G}\,\mathbf{P}_{\mathrm{r}}^{-1/4}$ đúng bằng $\mathbf{U}\mathbf{V}^\top$. Nghịch đảo căn bậc bốn phải được hiểu thế nào khi $\mathbf{G}$ không vuông, và kết quả thu được giữ lại những vector suy biến nào?

<!--en:f53f2a34-->
[Thảo luận](https://d2l.discourse.group/t/36829)

<!--en:b694fbe2-->
Các phương pháp thích nghi<br>**AdaGrad · RMSProp · Adam và hiệu chỉnh độ chệch · bất biến thang đo · độ nhạy phép quay · AdamW · khởi động ấm · K-FAC và Muon**

<!--en:9654e43b-->
::: {.slide title="Vì sao một tốc độ học toàn cục gây nghẽn mạng nơ-ron"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:25d8c212-->
Các mạng nơ-ron hiện đại có từ $10^7$ đến $10^{11}$ tham số với độ cong chênh lệch hàng bậc độ lớn giữa các tầng và tọa độ. Trên hàm $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ đi từ $(1, 1)$ tới $f(\mathbf{x}) < 10^{-8}$:

<!--en:250c7aad-->
- **GD cỡ bước đơn tối ưu ($\eta = 2/1001$):** $6{,}160$ bước.

<!--en:c790cd3d-->
- **Động lượng quả cầu nặng đã tinh chỉnh:** $296$ bước.

<!--en:2382bcd5-->
- **Co giãn RMS theo từng tọa độ (căn chỉnh trục):** **$22$ bước**, và tăng $\kappa$ từ $10^3$ lên $10^5$ chỉ cộng thêm $6$ bước.

<!--en:dfb2be84-->
- **Khi xoay đi $45^\circ$:** Riêng phép co giãn **không bao giờ** chạm tới $10^{-8}$.

<!--en:1b295193-->
::: {.slide title="Tiền điều kiện chéo lý tưởng so với xấp xỉ từ gradient"}

<!--en:a292733c-->
[Co giãn theo từng tọa độ]{.kicker}

<!--en:c764f46d-->
Trên mặt bát chéo $f(\mathbf{x}) = \tfrac12\sum_i h_i x_i^2$, mỗi tọa độ cập nhật theo $x_{t+1,i} = (1 - \eta_i h_i)x_{t,i}$:

<!--en:65f5dfc6-->
- **Lý tưởng Newton chéo:** Chọn $\eta_i = 1/h_i$ đưa nghiệm về không sau 1 bước và triệt tiêu $\kappa = h_{\max}/h_{\min}$.

<!--en:19092a99-->
- **Độ cong chưa biết và có nhiễu:** Trong học sâu, $h_i$ chưa biết và bị che lấp bởi nhiễu minibatch.

<!--en:090e1d6e-->
- **Đại diện bằng RMS gradient:** Vì $|g_i| = h_i|x_i|$, chia mỗi bước cho RMS trượt của các gradient quá khứ $\sqrt{v_{t,i}}$ tự động gán bước nhỏ hơn cho các trục dốc hơn.

<!--en:b1927b21-->
::: {.slide title="AdaGrad: chuẩn hóa tích lũy theo từng tọa độ"}

<!--en:260a9800-->
[AdaGrad]{.kicker}

<!--en:25a4f19e-->
**AdaGrad** tích lũy tổng bình phương gradient $\mathbf{s}_t$ theo từng phần tử và chia mỗi bước cho $\sqrt{s_{t,i}}$:

<!--en:a57928d1-->
- **Đặc trưng hiếm so với đặc trưng thường xuyên:** Sau $10^4$ bước, một đặc trưng xuất hiện liên tục ($g_{t,1} = \pm 1$) nhận cỡ bước $\eta/100$, trong khi một embedding của token hiếm chỉ kích hoạt một lần vẫn nhận trọn cỡ bước $\eta$.

<!--en:46b4d4ab-->
- **Metric chéo:** Hạ dốc nhanh nhất dưới ma trận $\mathbf{P}_t = \mathrm{diag}(\sqrt{\mathbf{s}_t})$.

<!--en:fa9992cb-->
::: {.slide title="Hối tiếc lồi trực tuyến và sự suy giảm gắn sẵn của AdaGrad"}

<!--en:260a9800-2-->
[AdaGrad]{.kicker}

<!--en:20310b10-->
AdaGrad được thiết kế cho **tối ưu lồi trực tuyến**, cực tiểu hóa hối tiếc tích lũy $\sum_{t=1}^T f_t(\mathbf{x}_t) - \min_{\mathbf{x}} \sum_{t=1}^T f_t(\mathbf{x})$:

<!--en:b5ac5605-->
- **Cận hối tiếc thích nghi theo tọa độ:** Trên hình hộp có đường kính $\ell_\infty$ là $D_\infty$ ($D_2 = \sqrt{d}\,D_\infty$), hạ gradient trực tuyến đạt hối tiếc $O(D_2 G\sqrt{T})$, trong khi AdaGrad đạt:
  $$\text{Regret}_T(\text{AdaGrad}) = O\!\left(D_\infty \sum_{i=1}^d \sqrt{\sum_{t=1}^T g_{t,i}^2}\right)$$
  Khi khối lượng gradient tập trung vào một tập con nhỏ các tọa độ (chẳng hạn tần suất từ theo luật Zipf), cận của AdaGrad nhỏ hơn tới thừa số $\sqrt{d}$.

<!--en:97e879f1-->
- **Vì sao AdaGrad chững lại trên mạng học sâu:** Dưới nhiễu minibatch dai dẳng có phương sai $\sigma^2$, tổng tích lũy tăng tuyến tính ($s_{t,i} \approx \sigma^2 t$), ép cỡ bước hiệu dụng $\eta/(\sigma\sqrt{t})$ suy giảm không ngừng về không ngay cả khi bộ tối ưu còn ở rất xa điểm cực tiểu.

<!--en:92b46ebf-->
::: {.slide title="RMSProp: trung bình trượt hàm mũ của bình phương gradient"}

<!--en:574f0b23-->
[RMSProp]{.kicker}

<!--en:347d2c90-->
**RMSProp** thay tổng toàn thời gian của AdaGrad bằng trung bình trượt hàm mũ (EMA) của bình phương gradient:

<!--en:226fb179-->
- **Cửa sổ nhớ hữu hạn:** Các bình phương gradient cũ giảm một nửa trọng số sau mỗi $k_{1/2} = \frac{\log 2}{1 - \beta_2}$ bước ($\approx 7$ bước tại $\beta_2 = 0.9$, $\approx 693$ bước tại $\beta_2 = 0.999$).

<!--en:e128daba-->
- **Cỡ bước không triệt tiêu:** Cỡ bước hiệu dụng luôn được chặn cách xa không dưới nhiễu dừng và bám theo độ cong thay đổi.

<!--en:b7ef2396-->
::: {.slide title="Adam: kết hợp động lượng với chuẩn hóa RMS"}

<!--en:4fdf6ec1-->
[Adam]{.kicker}

<!--en:fc28ac09-->
**Adam** ghép cặp EMA mômen bậc hai $\mathbf{v}_t$ của RMSProp với EMA động lượng mômen bậc nhất $\mathbf{m}_t$, hiệu chỉnh cả hai cho việc khởi tạo tại không:

<!--en:e75da66f-->
- **Mặc định tiêu chuẩn:** $\beta_1 = 0.9$ (chu kỳ bán rã $\approx 7$ bước), $\beta_2 = 0.999$ (chu kỳ bán rã $\approx 693$ bước), $\epsilon = 10^{-8}$.

<!--en:31d19444-->
- **Tác động kép:** $\hat{\mathbf{m}}_t$ làm trơn các dao động tần số cao trước khi đổi thang theo $\sqrt{\hat{\mathbf{v}}_t}$.

<!--en:e318e5f1-->
::: {.slide title="Vì sao khởi tạo bằng không đòi hỏi hiệu chỉnh độ chệch"}

<!--en:4fdf6ec1-2-->
[Adam]{.kicker}

<!--en:d0e9eca6-->
Nếu thang bình phương gradient dừng ($\mathbb{E}[\mathbf{g}_\tau^2] = \overline{\mathbf{g}^2}$), lấy tổng cấp số nhân cho:

<!--en:b13cf763-->
- Tại $\beta_2 = 0.999$, $\mathbf{v}_{10}$ chỉ nắm giữ $1\%$ của $\overline{\mathbf{g}^2}$, và $\mathbf{v}_{1000}$ mới đạt $63\%$.

<!--en:8fdff086-->
- **Phình bước đi khi thiếu hiệu chỉnh:** Bỏ cả hai phép hiệu chỉnh sẽ nhân lượng cập nhật với $\frac{1 - \beta_1^t}{\sqrt{1 - \beta_2^t}}$, bắt đầu ở $3.16\times$ ($t=1$) và đạt đỉnh **$6.6\times$** ($t=12$) vì $\mathbf{m}_t$ đầy nhanh gấp $100\times$ so với $\mathbf{v}_t$.

<!--en:4cada730-->
::: {.slide title="Tính bất biến thang đo tọa độ chính xác của Adam"}

<!--en:3142969a-->
[Bất biến thang đo]{.kicker}

<!--en:02aab5fa-->
Khi $\epsilon = 0$ và $\nabla\tilde{f}(\mathbf{x}) = \mathrm{diag}(c_1, \ldots, c_d)\nabla f(\mathbf{x})$ ($c_i > 0$), tính tuyến tính của các EMA cho $\tilde{m}_{t,i} = c_i m_{t,i}$ và $\tilde{v}_{t,i} = c_i^2 v_{t,i}$:

<!--en:1a77bd6b-->
- **Quỹ đạo trùng khít:** Adam trên $\tfrac12(x_1^2 + 1000\,x_2^2)$ từ $(1, 1)$ đi theo đúng quỹ đạo $x_{t,1} = x_{t,2}$ giống hệt như trên mặt cầu tròn $\tfrac12(x_1^2 + x_2^2)$.

<!--en:54c5cecd-->
::: {.slide title="Hệ quả và giới hạn của tính bất biến thang đo"}

<!--en:3142969a-2-->
[Bất biến thang đo]{.kicker}

<!--en:7a7a8004-->
Áp dụng định lý bất biến thang đo cho $f(\mathbf{x}) = \tfrac12\sum_{i=1}^d h_i x_i^2$ giải thích cả sức mạnh của Adam trên thung lũng căn chỉnh trục lẫn những ranh giới cấu trúc của nó:

<!--en:cb22dd60-->
- **Mọi thung lũng căn chỉnh trục đều là mặt bát tròn:** Vì $\nabla f(\mathbf{x}) = \mathrm{diag}(h)\,\mathbf{x}$ là gradient của mặt cầu đẳng hướng $\tfrac12\|\mathbf{x}\|^2$ được nhân tỷ lệ bởi $c_i = h_i$, Adam trên $\tfrac12(x_1^2 + 1000\,x_2^2)$ từ $(1, 1)$ đi theo *đúng quỹ đạo* $x_{t,1} = x_{t,2}$ như Adam trên $\tfrac12(x_1^2 + x_2^2)$.

<!--en:c0ace18b-->
- **Khoảng cách thay thế độ cong:** Vì các bước đầu dịch chuyển mỗi tọa độ xấp xỉ $\pm\eta$ bất kể $h_i$, số vòng lặp tỷ lệ với khoảng cách ban đầu $\|\mathbf{x}_0\|_\infty / \eta$ thay vì $\kappa = h_{\max}/h_{\min}$.

<!--en:a5b0c075-->
- **Ba ranh giới của tính bất biến:**
  1. $\epsilon > 0$ phá vỡ tính bất biến một khi $|g_{t,i}| \lesssim \epsilon$.
  2. Nhìn chung Adam *không phải* hạ gradient theo dấu: nó chỉ rút gọn về $-\eta\,\mathrm{sign}(\mathbf{g}_t)$ tại $t=1$, khi $\beta_1 = \beta_2 = 0$, hoặc khi $|g_{t,i}|$ không đổi trong vùng nhớ của $\hat{v}_t$.
  3. Tính bất biến chỉ đúng cho phép đổi thang tọa độ *chéo* và thất bại dưới các phép quay trực giao.

<!--en:d49581f7-->
::: {.slide title="Đo kiểm công bằng: thung lũng căn chỉnh trục so với xoay 45°"}

<!--en:61096002-->
[Độ nhạy với phép quay]{.kicker}

<!--en:069f4ab7-->
Ta so sánh GD và quả cầu nặng đã tinh chỉnh tối ưu (được cho biết các trị riêng chính xác $\mu = 1, L = 1000$) với phép quét 7 tốc độ học của Adam ($\beta_1 = 0$ chỉ đổi thang so với $\beta_1 = 0.9$) trên thung lũng căn chỉnh trục và thung lũng xoay góc $\theta = 45^\circ$:

<!--en:3e8670ce-->
::: {.slide title="Mổ xẻ kết quả đo kiểm: tính bền vững so với phép quay"}

<!--en:61096002-2-->
[Độ nhạy với phép quay]{.kicker}

<!--en:d4c5362d-->
- **Căn chỉnh trục ($\theta = 0^\circ$):** Adam chỉ co giãn ($\beta_1 = 0$) hoàn tất sau **$22$ bước**, còn Adam mặc định ($\beta_1 = 0.9$) hoàn tất sau $165$–$205$ bước trên toàn dải $\eta$ rộng gấp $100\times$.

<!--en:e5f02348-->
- **Xoay trục ($\theta = 45^\circ$):** GD ($6{,}160$ bước) và quả cầu nặng ($296$ bước) bất biến với phép quay, trong khi Adam chỉ co giãn bị khóa vào chu trình 2 bước còn Adam mặc định chậm lại còn $559$–$12{,}862$ bước.

<!--en:2264e929-->
- **Vì sao góc $45^\circ$ phá vỡ co giãn chéo:** Mode dốc $(-1, 1)/\sqrt{2}$ chiếu đều lên cả hai trục, khiến $\hat{v}_{t,1} \approx \hat{v}_{t,2}$ làm bộ tiền điều kiện chéo suy biến thành một vô hướng.

<!--en:0440115c-->
::: {.slide title="Cỡ bước hiệu dụng qua các tỷ số độ cong"}

<!--en:61096002-3-->
[Độ nhạy với phép quay]{.kicker}

<!--en:0107200e-->
Trên thung lũng căn chỉnh trục ($\beta_1 = 0, \eta = 0.1, \epsilon = 0$), Adam phát hiện tỷ số độ cong $1000{:}1$ ngay ở bước 1 chỉ từ độ lớn gradient:

<!--en:eac28b69-->
- Tăng $\kappa$ gấp $10^5\times$ ($1$ $\to$ $10^3$ $\to$ $10^5$) chỉ cộng thêm $14$ bước ($40$ $\to$ $48$ $\to$ $54$), trong khi dời $\mathbf{x}_0$ ra xa gấp $100\times$ ($1$ $\to$ $100$) nhân số bước lên $\approx 86\times$ ($48$ $\to$ $4{,}145$).

<!--en:31d4da85-->
::: {.slide title="Phản ví dụ lồi của Reddi: khi Adam phân kỳ"}

<!--en:b72f7060-->
[Giới hạn hội tụ]{.kicker}

<!--en:5e7d86f7-->
Trên $x \in [-1, 1]$, xét dãy mất mát lồi tuần hoàn chu kỳ 3 là $(+4x, -x, -x)$, có tổng hệ số góc bằng $+2$ trên mỗi chu kỳ và điểm tối ưu duy nhất $x^\star = -1$:

<!--en:a75ecaf2-->
- **Bộ nhớ EMA ngắn ($\beta_2 = 1/17, \beta_1 = 0$):** Qua $(+4, -1, -1)$, $\sqrt{v_t}$ ổn định ở $(3.89, 1.35, 1.02)$, tạo ra các bước chuẩn hóa $-1.03\eta, +0.74\eta, +0.98\eta$ (độ trôi ròng **$+0.69\eta > 0$** hướng về điểm tệ nhất $x = +1$).

<!--en:57a5cb31-->
- **Khắc phục bằng AMSGrad:** Dùng cực đại tích lũy $\tilde{v}_t = \max(\tilde{v}_{t-1}, v_t)$ neo giữ $\sqrt{\tilde{v}_t} = 3.89$, khôi phục độ trôi ròng $-0.51\eta$ về $x^\star = -1$.

<!--en:43db8fef-->
::: {.slide title="AMSGrad khôi phục sự hội tụ nhờ cực đại tích lũy"}

<!--en:b72f7060-2-->
[Giới hạn hội tụ]{.kicker}

<!--en:de40e535-->
**AMSGrad** sửa chữa phản ví dụ Reddi bằng cách thay $\mathbf{v}_t$ dưới mẫu số bằng cực đại tích lũy $\tilde{\mathbf{v}}_t = \max(\tilde{\mathbf{v}}_{t-1}, \mathbf{v}_t)$, đảm bảo cỡ bước hiệu dụng $\eta_t / \sqrt{\tilde{\mathbf{v}}_t}$ không tăng:

<!--en:0fa73d66-->
- Khi $\tilde{v}_t$ được neo ở $15.12$, ba bước đi trở thành $-1.03\eta, +0.26\eta, +0.26\eta$ (độ trôi ròng $-0.51\eta$ hướng về $x^\star = -1$), khớp với SGD trong khi Adam tiêu chuẩn bị khóa chặt tại $x = +1$.

<!--en:1cb52370-->
::: {.slide title="Suy giảm trọng số trong phương pháp thích nghi: ghép chung so với AdamW"}

<!--en:1fdef517-->
[Suy giảm trọng số tách rời]{.kicker}

<!--en:de06a05d-->
Trong SGD thuần túy, cộng số hạng phạt $\ell_2$ là $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ vào mất mát ($\mathbf{g}_t \leftarrow \mathbf{g}_t + \lambda\mathbf{w}_t$) hoàn toàn tương đương với nhân trọng số với $(1 - \eta\lambda)$ ở mỗi bước. Trong Adam, việc đưa $\lambda\mathbf{w}_t$ đi qua bộ tiền điều kiện $\sqrt{\hat{\mathbf{v}}_t}$ lại gắn chặt mức suy giảm vào thang độ lớn của gradient:

<!--en:8073ff85-->
- **Khiếm khuyết của suy giảm $\ell_2$ ghép chung:** Các tọa độ có gradient lịch sử lớn ($\sqrt{\hat{v}_{t,i}} \gg 1$) gần như không chịu suy giảm trọng số, trong khi các tọa độ yên ắng ($\sqrt{\hat{v}_{t,i}} \ll 1$) lại bị co rút rất mạnh.

<!--en:c0526a26-->
- **Cập nhật AdamW (Loshchilov và Hutter, 2019):**
  $$\mathbf{w}_{t+1} = (1 - \eta\lambda)\,\mathbf{w}_t - \eta\,\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$$
  Chỉ gradient của mất mát dữ liệu mới đi vào $\mathbf{m}_t$ và $\mathbf{v}_t$, còn phép co nhân $(1 - \eta\lambda)$ tác động đồng đều lên mọi tham số.

<!--en:339f1e6f-->
::: {.slide title="Suy giảm ghép chung làm méo mức co rút dưới nhiễu ra sao"}

<!--en:1fdef517-2-->
[Suy giảm trọng số tách rời]{.kicker}

<!--en:096e57bb-->
Mô phỏng hai nhóm gồm $10^4$ trọng số khởi tạo tại $w_0 = 1$ chỉ nhận nhiễu gradient Gauss trung bình không ở hai thang $\sigma_1 = 10$ và $\sigma_2 = 0.1$ qua $T = 4{,}000$ bước ($\eta = 10^{-3}, \lambda = 0.1$):

<!--en:c86a3eec-->
- Adam ghép chung làm suy giảm các trọng số yên ắng nhanh gấp $100\times$ ($10^{-3}$ so với $10^{-5}$ mỗi bước, kết thúc quanh $0.03$ so với $0.96$), trong khi AdamW làm co đồng đều cả hai nhóm về $(1 - \eta\lambda)^T \approx \exp(-0.4) \approx 0.670$.

<!--en:b5ab4f4f-->
::: {.slide title="Điểm bất động dưới gradient chính xác: MAP so với hộp ℓ∞"}

<!--en:1fdef517-3-->
[Suy giảm trọng số tách rời]{.kicker}

<!--en:fed116f0-->
Khi gradient chính xác lắng xuống ổn định ($\hat{\mathbf{m}}_t \to \mathbf{u}, \hat{\mathbf{v}}_t \to \mathbf{u}^2$), Adam ghép chung và AdamW hội tụ về hai điểm dừng khác nhau:

<!--en:2b28feef-->
- **Adam ghép chung:** Triệt tiêu khi và chỉ khi $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$ (nghiệm MAP Gauss).

<!--en:01558ae1-->
- **AdamW tách rời ($\epsilon \to 0$):** Cưỡng chế điều kiện KKT cho ràng buộc hộp $\ell_\infty$ ngầm $\min_{\|\mathbf{w}\|_\infty \le 1/\lambda} \ell(\mathbf{w})$.

<!--en:050a06db-->
::: {.slide title="Giải phẫu những bước mở đầu và khởi động ấm tốc độ học"}

<!--en:88464b8d-->
[Động lực học khởi động ấm]{.kicker}

<!--en:fae3482b-->
Ở bước $t = 1$, hiệu chỉnh độ chệch cho $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ và $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$, nên cập nhật đầu tiên của Adam là một bước lấy dấu trọn cỡ trên mọi tọa độ:

<!--en:ba615cc3-->
- **Vì sao tọa độ thuần nhiễu nhảy xa gấp $4\times$ ở $t = 1$:** Trên một tọa độ có gradient là nhiễu trung bình không độc lập $g_t \sim \mathcal{N}(0, \sigma^2)$, bước tại $t = 1$ có độ lớn RMS bằng $1.00\,\eta$.

<!--en:b389e874-->
- **Phương sai trạng thái dừng của EMA động lượng:** Một khi $\mathbf{m}_t = (1 - \beta_1)\sum_{\tau \le t}\beta_1^{t-\tau}g_\tau$ đã lấy trung bình qua $\sim \frac{1}{1-\beta_1} = 10$ mẫu độc lập, phương sai của nó giảm xuống $\frac{1 - \beta_1}{1 + \beta_1}\sigma^2$, nên độ lớn cập nhật RMS ở trạng thái dừng chỉ còn:
  $$\text{RMS}\!\left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t}}\right) \to \sqrt{\frac{1 - \beta_1}{1 + \beta_1}} = \sqrt{\frac{0.1}{1.9}} \approx 0.23$$

<!--en:0f7f8b3e-->
::: {.slide title="Phân tách bất ổn định đầu quá trình: động lượng so với độ chệch"}

<!--en:88464b8d-2-->
[Động lực học khởi động ấm]{.kicker}

<!--en:aca4ddae-->
Theo dõi cập nhật RMS (theo đơn vị $\eta$) trên $20{,}000$ tọa độ nhiễu độc lập giúp tách bạch vai trò của cửa sổ động lượng, hiệu chỉnh độ chệch và khởi động ấm tuyến tính:

<!--en:e787d57a-->
::: {.slide title="Phân tách bất ổn định đầu quá trình: động lượng so với độ chệch (tiếp)"}

<!--en:88464b8d-3-->
[Động lực học khởi động ấm]{.kicker}

<!--en:dbfd61e5-->
- Thay $\hat{\mathbf{v}}_t$ bằng phương sai chính xác $\sigma^2 = 1$ giữ nguyên đường cong $1.00 \to 0.23$: hiện tượng phình bước sớm trên các tọa độ nhiễu đến từ cửa sổ động lượng $10$ bước (khởi động ấm $20$ bước đã chế ngự được), trong khi các lịch khởi động ấm dài hơn trong mạng sâu nhằm bảo vệ trước độ sắc nhọn ban đầu cao $\lambda_{\max}$ của ma trận Hesse.

<!--en:e154f377-->
::: {.slide title="Vượt qua co giãn chéo: các metric phân tích Kronecker"}

<!--en:03593d93-->
[Bộ tiền điều kiện có cấu trúc]{.kicker}

<!--en:603ac64b-->
Để xử lý các thung lũng xoay nơi độ cong pha trộn các tọa độ mà không tốn bộ nhớ $O(d^2)$ cho ma trận tiền điều kiện đầy đủ cỡ $d \times d$, các phương pháp có cấu trúc khai thác **hình dạng ma trận** của các tầng mạng nơ-ron:

<!--en:78c115b8-->
- **Gradient tầng hạng một:** Với tầng tuyến tính $\mathbf{y} = \mathbf{W}\mathbf{a}$ có $\mathbf{W} \in \mathbb{R}^{m \times n}$, đầu vào $\mathbf{a} \in \mathbb{R}^n$ và gradient đầu ra $\boldsymbol{\delta} = \partial\ell/\partial\mathbf{y} \in \mathbb{R}^m$, gradient theo trọng số là $\mathbf{G} = \boldsymbol{\delta}\mathbf{a}^\top$, hay ở dạng vector xếp chồng là $\mathrm{vec}(\mathbf{G}) = \mathbf{a} \otimes \boldsymbol{\delta}$.

<!--en:27c59ab3-->
- **Phân tích nhân tử Kronecker:** Xấp xỉ ma trận độ cong tích ngoài cỡ $(mn) \times (mn)$ là $\mathbb{E}[(\mathbf{a}\mathbf{a}^\top) \otimes (\boldsymbol{\delta}\boldsymbol{\delta}^\top)]$ bằng $\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}$ (với $\mathbf{S}_{\mathrm{in}} = \mathbb{E}[\mathbf{a}\mathbf{a}^\top] \in \mathbb{R}^{n \times n}$ và $\mathbf{S}_{\mathrm{out}} = \mathbb{E}[\boldsymbol{\delta}\boldsymbol{\delta}^\top] \in \mathbb{R}^{m \times m}$) cho phép nghịch đảo và áp dụng bộ tiền điều kiện qua hai phép nhân ma trận nhỏ:
  $$\big(\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}\big)^{-1}\mathrm{vec}(\mathbf{V}) = \mathrm{vec}\big(\mathbf{S}_{\mathrm{out}}^{-1}\,\mathbf{V}\,\mathbf{S}_{\mathrm{in}}^{-1}\big)$$

<!--en:d1ed3954-->
::: {.slide title="Mức tiết kiệm bộ nhớ và FLOP của phân tích Kronecker"}

<!--en:03593d93-2-->
[Bộ tiền điều kiện có cấu trúc]{.kicker}

<!--en:9822a076-->
Cho một ma trận trọng số Transformer cỡ $4096 \times 4096$ ($d = mn \approx 1.68 \times 10^7$ tham số), hãy so sánh ma trận độ cong đầy đủ cỡ $(mn) \times (mn)$ với hai nhân tử Kronecker cỡ $4096 \times 4096$:

<!--en:6514b2d5-->
- Phân tích Kronecker giảm dung lượng lưu trữ đi **$8.4 \times 10^6\times$** (từ $2.8 \times 10^{14}$ phần tử xuống $3.4 \times 10^7$) và giảm chi phí nghịch đảo đi **$3.4 \times 10^{10}\times$** (từ $4.7 \times 10^{21}$ FLOP xuống $1.4 \times 10^{11}$ FLOP).

<!--en:9548be14-->
::: {.slide title="Thang tiền điều kiện: K-FAC, Shampoo, Muon"}

<!--en:03593d93-3-->
[Bộ tiền điều kiện có cấu trúc]{.kicker}

<!--en:c4bc3293-->
Các bộ tối ưu ma trận hiện đại áp dụng tiền điều kiện hai phía $\mathbf{G} \mapsto \mathbf{P}_{\mathrm{l}}^{-a}\mathbf{G}\mathbf{P}_{\mathrm{r}}^{-a}$ lên ma trận gradient/động lượng cỡ $m \times n$ là $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$:

<!--en:79e6fe78-->
- **K-FAC ($a = 1$) và Shampoo ($a = 1/4$):** Xấp xỉ các nhân tử Fisher / AdaGrad ma trận thông qua hiệp phương sai hàng và cột.

<!--en:14ca6977-->
- **Muon (nhân tử cực $\mathbf{U}\mathbf{V}^\top$):** San bằng mọi giá trị suy biến về $1$ qua phép lặp Newton–Schulz nhanh và giao hoán với mọi phép quay trực giao tùy ý.

<!--en:c798e3a3-->
::: {.slide title="Kiểm tra khái niệm: bất biến thang đo, AdamW và Muon"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:d5f3fdb4-->
Kiểm tra mức độ nắm vững các bộ tối ưu thích nghi và tiền điều kiện ma trận:

<!--en:7e3f3b1c-->
1. Tại bước $t = 1$, Adam có hiệu chỉnh độ chệch ($\epsilon = 10^{-8}$) dịch chuyển một tọa độ có gradient $g_{1,i} = 10^{-6}$ đi bao xa, và sau bao nhiêu bước thì $\beta_2 = 0.999$ làm giảm một nửa trọng số của một bình phương gradient cũ?

<!--en:3b6989ab-->
2. Trên hàm mất mát 1D $\ell(w) = \tfrac12(w - 3)^2$ với gradient chính xác và $\lambda = 1$, điểm bất động dừng của Adam ghép chung (phạt $\ell_2$) so với AdamW tách rời ($\epsilon \to 0$) bằng bao nhiêu?

<!--en:6fce0983-->
3. Vì sao xoay thung lũng $1000{:}1$ đi góc $45^\circ$ đánh bại phép co giãn chéo của Adam nhưng vẫn giữ tính đồng biến cho nhân tử cực $\mathbf{U}\mathbf{V}^\top$ của Muon?

<!--en:399b9ffa-->
**Đáp án:** **(1)** Tại $t = 1$, $\hat{m}_{1,i}/\sqrt{\hat{v}_{1,i}} = \mathrm{sign}(g_{1,i})$, nên độ dài bước là $\eta \frac{10^{-6}}{10^{-6} + 10^{-8}} \approx \mathbf{0.99\,\eta}$. Chu kỳ bán rã ứng với $\beta_2 = 0.999$ là $\frac{\log 2}{1 - 0.999} \approx \mathbf{693\text{ steps}}$. **(2) Adam ghép chung** giải $(w - 3) + \lambda w = 0 \implies w^\star = \frac{3}{1+1} = \mathbf{1.5}$. **AdamW** cắt điểm cực tiểu không ràng buộc $w = 3$ vào hộp $\ell_\infty$ là $|w| \le 1/\lambda = 1$, dừng tại $w^\star = \mathbf{1.0}$. **(3)** Phép quay $45^\circ$ pha trộn tọa độ khiến cả hai trục đều nhìn thấy mode dốc ($\hat{v}_1 \approx \hat{v}_2$), làm bộ tiền điều kiện chéo của Adam suy biến thành vô hướng nhân ma trận đơn vị. Ngược lại, dưới các phép quay trực giao $\mathbf{Q}_1\mathbf{G}\mathbf{Q}_2^\top = (\mathbf{Q}_1\mathbf{U})\boldsymbol{\Sigma}(\mathbf{Q}_2\mathbf{V})^\top$, nhân tử cực ánh xạ thành $\mathbf{Q}_1(\mathbf{U}\mathbf{V}^\top)\mathbf{Q}_2^\top$, quay trọn vẹn theo hệ cơ sở.

<!--en:912429bf-->
::: {.slide title="Tóm tắt: các bộ tiền điều kiện thích nghi và có cấu trúc"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:b5b0979a-->
| Bộ tối ưu | Bộ tiền điều kiện / dạng cập nhật | Tính chất bất biến | Chi phí bộ nhớ phụ | Điểm mạnh và hạn chế chính |

<!--en:96274ca8-->
| **AdaGrad** | $\mathbf{s}_t = \sum_{\tau \le t}\mathbf{g}_\tau^2$, bước $\propto \mathbf{s}_t^{-1/2}\mathbf{g}_t$ | Thang đo tọa độ chéo | $1$ vector ($d$) | Hối tiếc lồi thưa tối ưu; suy giảm $1/\sqrt{t}$ làm chững mạng sâu |

<!--en:b5b66ecb-->
| **RMSProp** | $\mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$ | Thang đo tọa độ chéo | $1$ vector ($d$) | Cỡ bước không triệt tiêu; nhiễu khi thiếu làm trơn động lượng |

<!--en:d7397442-->
| **Adam / AMSGrad** | Hiệu chỉnh độ chệch $\hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ | Thang chéo chính xác ($\epsilon=0$) | $2$ vector ($2d$) | Nhanh và bền vững trên thung lũng căn chỉnh trục; thất bại khi xoay $45^\circ$ |

<!--en:a17d0641-->
| **AdamW** | Tách rời $(1-\eta\lambda)\mathbf{w}_t - \eta\hat{\mathbf{m}}_t/\sqrt{\hat{\mathbf{v}}_t}$ | Suy giảm đồng đều qua mọi thang | $2$ vector ($2d$) | Mặc định cho Transformer; điểm bất động nằm trong hộp $\ell_\infty$ là $\|\mathbf{w}\|_\infty \le 1/\lambda$ |

<!--en:1a64a295-->
| **K-FAC / Shampoo** | Hai phía $\mathbf{P}_{\mathrm{l}}^{-a}\mathbf{G}\mathbf{P}_{\mathrm{r}}^{-a}$ (tầng cỡ $m \times n$) | Biến đổi hàng/cột của tầng | $m^2 + n^2$ mỗi tầng | Nắm bắt tương quan chéo tọa độ; định kỳ khai căn/nghịch đảo ma trận |

<!--en:6fe15f13-->
| **Muon** | Nhân tử cực trực giao $\mathbf{U}\mathbf{V}^\top$ của $\mathbf{M}_t$ | Phép quay trực giao hàng/cột | $1$ ma trận ($mn$) | San bằng các giá trị suy biến nhờ nhân ma trận Newton–Schulz nhanh |
