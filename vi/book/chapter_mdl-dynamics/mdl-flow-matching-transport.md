<!--en:472a0b2c-->
# Khớp dòng và vận chuyển tối ưu

<!--en:45ee1652-->
Các bộ lấy mẫu ở mục trước gọi mạng tính hàm điểm một lần ở mỗi bước: tới hàng nghìn lần cho chuỗi ngược và vài chục lần cho các sải bước tất định của nó. Chúng cần nhiều bước như vậy là bởi các quỹ đạo đi từ nhiễu về dữ liệu bị uốn cong, mà một bộ giải chỉ có thể bám theo đường cong thông qua từng đoạn ngắn. Chẳng ai chủ đích thiết kế những đường cong ấy cả; chúng tự nảy sinh từ quá trình làm nhiễu. Liệu ta có thể tự mình chọn lấy đường đi từ nhiễu tới dữ liệu, sao cho dọc theo đường đó bộ giải có thể sải những bước thật dài hay không?

<!--en:d3cf585e-->
Hãy hình dung hai điểm dữ liệu đặt tại $-2$ và $+2$ cùng một đám mây nhiễu Gauss phải đáp xuống hai điểm đó. Nếu mỗi hạt chuyển động thẳng đều về phía điểm đích của riêng mình, chỉ một bước Euler duy nhất có độ dài bằng một đã đưa hạt tới đích một cách chính xác. Thế nhưng trường vận tốc chỉ là một hàm duy nhất theo vị trí và thời gian. Các hạt hướng về những điểm đích khác nhau vẫn đi ngang qua cùng một vị trí, và tại đó trường vận tốc chỉ có thể chỉ theo một hướng duy nhất.

<!--en:666805ff-->
Khớp dòng (flow matching) :cite:`Lipman.Chen.BenHamu.ea.2022` và dòng chỉnh lưu :cite:`Liu.Gong.Liu.2022` thực hiện đúng quyền lựa chọn ấy: chúng ấn định trước đường đi và chỉ học trường vận tốc vận chuyển khối lượng dọc theo đó. Còn đường đi nào tốn ít chi phí nhất lại là một câu hỏi cổ điển hơn nhiều, tức bài toán *vận chuyển tối ưu*. Gaspard Monge đã đặt ra bài toán này từ năm 1781 khi xét việc san một đống đất lấp vào một hố đào, và dưới hàm chi phí bình phương khoảng cách, chuyển động rẻ nhất hóa ra lại đúng là điều ta vừa mong ước: mọi hạt đều đi trên đường thẳng với tốc độ không đổi :cite:`McCann.1997,Benamou.Brenier.2000`.

<!--en:dbeef422-->
Chỉ một bài toán hồi quy duy nhất đã huấn luyện được vận tốc cho bất kỳ đường đi nào lắp ghép từ các mảnh thành phần đơn giản, bởi vận tốc ấy là trung bình trên các hạt mà bình phương tối thiểu vốn học đúng giá trị trung bình (:numref:`sec_mdl-flow-matching`). Tuy nhiên, ghép các mảnh thẳng vẫn có thể tạo ra một dòng tổng thể bị uốn cong. Ghép cặp lại giữa nhiễu và dữ liệu sẽ nắn thẳng dòng đó (:numref:`sec_mdl-rectified-flow`), còn lý thuyết vận chuyển tối ưu chỉ rõ đích đến của phép ghép cặp lại ấy (:numref:`sec_mdl-ot-connection`). Hai nội dung có thể để dành cho lần đọc thứ hai: bảng quy đổi qua lại giữa hàm điểm, nhiễu và vận tốc ngay sau định nghĩa đường đi Gauss trong :numref:`sec_mdl-score-velocity-dictionary`, cùng phần so sánh các bộ giải ở :numref:`sec_mdl-sampling-learned-dynamics`.

<!--en:bbd7cd40-->
::: {.callout-important title="Một đồng hồ chung"}

<!--en:ea79e332-->
Thời gian chạy giống hệt như ở mục trước: từ dữ liệu tại $t = 0$ đến nhiễu đặt tại $t = 1$. Quy ước này áp dụng thống nhất cho cả hàm điểm lẫn trường vận tốc: quá trình huấn luyện làm nhiễu dữ liệu theo chiều thời gian tăng, còn mọi bộ lấy mẫu đều tích phân ngược từ $t = 1$ về $t = 0$.

<!--en:6040110b-->
Các bài báo về khớp dòng được trích dẫn trong mục này cùng mã nguồn đi kèm của chúng lại cho thời gian chạy theo chiều ngược lại, từ nhiễu tại $0$ tới dữ liệu tại $1$ (:numref:`fig_mdl-dyn-time-conventions`). Để đối chiếu một công thức của ta với công thức của họ, hãy thay $t$ của họ bằng $1 - t$, đọc nhiễu $\mathbf{x}_0$ của họ thành $\boldsymbol{\epsilon}$ của ta, đọc dữ liệu $\mathbf{x}_1$ của họ thành $\mathbf{x}_0$ của ta và đổi dấu mọi trường vận tốc.

<!--en:dda09edd-->
![Đồng hồ chung của sách và đồng hồ trong các bài báo. Cuốn sách này (trên) đặt dữ liệu tại $t = 0$ và nhiễu tại $t = 1$, làm nhiễu dữ liệu theo chiều tiến thời gian, rồi lấy mẫu bằng cách tích phân hàm điểm hoặc trường vận tốc từ $1$ về $0$. Các bài báo về khớp dòng (dưới) đặt nhiễu tại $0$, dữ liệu tại $1$ và lấy mẫu theo chiều tiến. Hai mật độ đầu mút hoàn toàn như nhau; phép đổi biến $t \mapsto 1 - t$ chuyển đổi giữa hai đồng hồ và đảo dấu mọi vận tốc.](../img/mdl-dyn-time-conventions.svg)

<!--en:8ded8d2d-->
Dữ liệu là $\mathbf{x}_0 \sim p_0$, còn $p_t$ là đường đi mật độ nối từ $p_0$ đến nhiễu $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$. Một mẫu lấy ở đầu nhiễu mang hai tên gọi: viết là $\boldsymbol{\epsilon}$ khi nó là nhiễu Gauss như ở mục trước, và viết là $\mathbf{x}_1$ trong các mệnh đề về phép ghép cặp vốn đúng cho hai phân phối đầu mút bất kỳ.

<!--en:88d3a2a1-->
## Khớp dòng

<!--en:151e5647-->
### Đường đi xác suất và trường vận tốc

<!--en:3446f349-->
Mô hình khuếch tán nhận đường đi mật độ từ một quá trình làm nhiễu cho sẵn rồi buộc phải học hàm điểm để chạy ngược quá trình đó. Ở đây ta được tự do lựa chọn đường đi. Một **đường đi xác suất** là một họ mật độ $(p_t)_{t \in [0, 1]}$ nhận $p_0$ làm phân phối dữ liệu và $p_1$ làm phân phối nhiễu. Trường vận tốc $\mathbf{u}_t$ được gọi là *hiện thực hóa* đường đi đó nếu cặp này thỏa mãn phương trình liên tục của :numref:`sec_mdl-continuity-equation`, phát biểu rằng mật độ bị cuốn theo trường vận tốc biến thiên bằng lượng khối lượng ròng chảy vào:

<!--en:3c8c5ff5-->
Khi đó, với một trường Lipschitz, tích phân phương trình $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x})$ xuất phát từ một mẫu của $p_1$ tại $t = 1$ lùi về $t = 0$ sẽ sinh ra một mẫu tuân theo $p_t$ tại mọi thời điểm, và thu được mẫu dữ liệu tại $t = 0$. Hãy lưu ý chiều mũi tên: trường vận tốc hướng theo chiều làm nhiễu từ dữ liệu sang nhiễu, còn bộ lấy mẫu đi ngược lại trường đó. Nếu mạng $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ xấp xỉ cho $\mathbf{u}_t$, việc sinh dữ liệu quy về giải một ODE xuất phát từ nhiễu. Một mô hình như vậy chính là dòng chuẩn hóa liên tục (:numref:`sec_mdl-continuous-normalizing-flows`) chạy ngược thời gian: ánh xạ dòng từ $t = 1$ về $t = 0$ là bộ sinh. Khớp dòng huấn luyện mạng này mà không cần giải ODE dù chỉ một lần. Hàm mục tiêu tự nhiên là **hàm mất mát khớp dòng**

<!--en:0aaf1a93-->
Đây là sai số bình phương trung bình giữa mạng và vận tốc thực, lấy trung bình theo thời gian và trên toàn đám mây hạt. Để nguyên ở dạng này thì hàm mất mát chưa thể dùng được, vì nó hồi quy theo một trường mà ta không có cách nào tính trực tiếp: $\mathbf{u}_t$ phụ thuộc vào toàn bộ phân phối dữ liệu.

<!--en:2b033149-->
Vì vậy ta lắp ghép đường đi mật độ từ những thành phần đơn giản viết ra được tường minh. Gọi biến điều kiện $\mathbf{z}$ lấy mẫu từ phân phối $q$ là một điểm dữ liệu, hoặc một cặp gồm điểm nhiễu và điểm dữ liệu. Ứng với mỗi giá trị của $\mathbf{z}$, ta chọn một đốm mật độ chuyển động nhỏ $p_t(\mathbf{x} \mid \mathbf{z})$ nằm ngay tại điểm dữ liệu khi $t = 0$ và kết thúc ở phía nhiễu khi $t = 1$: trải đều trên toàn phân phối nhiễu nếu $\mathbf{z}$ chỉ là điểm dữ liệu, hoặc đáp đúng xuống điểm nhiễu đi kèm nếu $\mathbf{z}$ là một cặp. Mỗi đốm mật độ đi kèm một trường vận tốc $\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$ đã biết dưới dạng đóng. Đường đi tổng thể là hỗn hợp của các đốm đó, $p_t(\mathbf{x}) = \int p_t(\mathbf{x} \mid \mathbf{z})\, q(\mathbf{z})\, d\mathbf{z}$, và ta viết $\mathbf{x}_t$ cho một hạt thuộc hỗn hợp: rút $\mathbf{z}$ từ $q$, sau đó lấy một điểm thuộc đốm tương ứng tại thời điểm $t$. Trường vận tốc nào vận chuyển hỗn hợp này? Toàn bộ mục này đặt nền móng trên câu trả lời đó.

<!--en:6a93b6e6-->
**Mệnh đề (vận tốc biên là kỳ vọng hậu nghiệm).** *Giả sử với mỗi $\mathbf{z}$, mật độ $p_t(\cdot \mid \mathbf{z})$ dương và khả vi liên tục theo $(\mathbf{x}, t)$, thỏa mãn phương trình liên tục $\partial_t p_t(\mathbf{x} \mid \mathbf{z}) = -\nabla \cdot \left( p_t(\mathbf{x} \mid \mathbf{z})\, \mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \right)$ với trường vận tốc khả vi liên tục, đồng thời các tích phân dưới đây được phép lấy đạo hàm dưới dấu tích phân. Định nghĩa trên miền $\{p_t > 0\}$ đại lượng* **vận tốc biên**

<!--en:61b78b70-->
*Khi đó cặp $(p_t, \mathbf{u}_t)$ thỏa mãn phương trình liên tục.*

<!--en:8201c7b6-->
Vận tốc của đám mây tại điểm $\mathbf{x}$ chính là trung bình có trọng số các vận tốc của mọi đốm thành phần có thể đã đặt một hạt tại $\mathbf{x}$, với trọng số tỷ lệ theo mức độ hợp lý của từng đốm.

<!--en:dd59372e-->
**Chứng minh.** Lấy đạo hàm mật độ hỗn hợp dưới dấu tích phân, thay phương trình liên tục có điều kiện vào rồi đưa toán tử phân kỳ ra ngoài dấu tích phân:

<!--en:3d01c677-->
Bước cuối nhân và chia cho $p_t(\mathbf{x})$ rồi nhận diện định nghĩa :eqref:`eq_mdl-marginal-velocity`. $\blacksquare$

<!--en:56b07787-->
Tại nơi chỉ có một đốm đi qua, vận tốc biên trùng với vận tốc của chính đốm đó. Tại nơi nhiều đốm cùng đi qua, vận tốc biên là trung bình của chúng, và chính phép lấy trung bình này sẽ làm uốn cong dòng tổng thể.

<!--en:f1bbddbd-->
### Định lý khớp dòng có điều kiện

<!--en:2e0b99fc-->
Đích dự đoán của :eqref:`eq_mdl-fm-loss` là kỳ vọng hậu nghiệm :eqref:`eq_mdl-marginal-velocity` của một đại lượng tính được trực tiếp trên từng mẫu. Theo bổ đề hồi quy (:numref:`sec_mdl-denoising-score-matching`), phép bình phương tối thiểu khớp với đích trên từng mẫu sẽ thu được kỳ vọng có điều kiện của đích đó. Do vậy ta có thể hồi quy thẳng vào đại lượng trên từng mẫu, và đó chính là nội dung của hàm mất mát **khớp dòng có điều kiện** (CFM):

<!--en:63905023-->
Hàm mất mát này chỉ cần lấy mẫu bộ ba $(t, \mathbf{z}, \mathbf{x})$ cùng biểu thức vận tốc có điều kiện dạng đóng.

<!--en:49e2a7bf-->
**Định lý (CFM huấn luyện trường vận tốc biên).** *Gọi $\mathbf{u}_t$ là vận tốc biên :eqref:`eq_mdl-marginal-velocity` và giả sử $\mathbb{E}\|\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\|^2 < \infty$. Khi đó*

<!--en:7d3f7fea-->
*với hằng số $C$ không phụ thuộc vào $\boldsymbol{\theta}$. Đặc biệt, hai hàm mục tiêu có cùng gradient và cùng tập điểm cực tiểu* :cite:`Lipman.Chen.BenHamu.ea.2022,Tong.Fatras.Malkin.ea.2023`.

<!--en:9d114d28-->
**Chứng minh.** Áp dụng bổ đề hồi quy với $X = (\mathbf{x}, t)$, trong đó $\mathbf{x} \sim p_t(\cdot \mid \mathbf{z})$, và $Y = \mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$ khả tích bình phương theo giả thiết. Phân phối của $X$ gồm $t \sim \mathcal{U}[0,1]$ và $\mathbf{x} \sim p_t$, còn kỳ vọng có điều kiện của $Y$ khi biết $X$ đúng bằng vận tốc biên theo định nghĩa :eqref:`eq_mdl-marginal-velocity`. Bổ đề tách $\mathcal{L}_{\mathrm{CFM}}$ thành $\mathbb{E}\| \mathbf{u}_{\boldsymbol{\theta}}(X) - \mathbf{u}_t(\mathbf{x}) \|^2 = \mathcal{L}_{\mathrm{FM}}$ cộng với $C = \mathbb{E}\| Y - \mathbf{u}_t(\mathbf{x}) \|^2$ không chứa $\boldsymbol{\theta}$. $\blacksquare$

<!--en:b944b624-->
Phép chứng minh chỉ gói gọn trong một dòng vì bổ đề hồi quy đã gánh toàn bộ phần việc chính, và định lý không đòi hỏi giả thiết nào thêm trên đường đi ngoài tính khả tích bình phương của mục tiêu. Định lý chỉ khẳng định bài toán hồi quy có đúng nghiệm cực tiểu mong muốn. Còn việc nghiệm cực tiểu ấy thực sự vận chuyển $p_1$ về $p_0$ khi tích phân từ $t = 1$ về $t = 0$ là điều đã được mệnh đề ngay trước đó bảo đảm. Hằng số $C$ là phương sai có điều kiện của mục tiêu dự đoán. Nó đo mức độ bất đồng giữa các vận tốc từng mẫu đi qua cùng một điểm, nên mất mát CFM của một trường hoàn hảo bằng $C$ chứ không bằng số không. Ta gọi $C$ là *ngưỡng sàn* của hàm mất mát. Khớp hàm điểm qua khử nhiễu cũng có cấu trúc hệt như vậy, với hàm điểm của hạt nhân làm nhiễu đóng vai trò đại lượng từng mẫu và hàm điểm biên đóng vai trò kỳ vọng hậu nghiệm.

<!--en:ab65d449-->
Không hề có bộ giải nào xuất hiện trong hàm mất mát này, và cũng không có quỹ đạo nào phải tích phân trong lúc huấn luyện. Mô hình ở :numref:`sec_mdl-neural-odes` được huấn luyện xuyên qua mười bước Euler chỉ bắn trúng đích khi chạy đúng mười bước và lại trượt đích khi tích phân mịn hơn: thực chất nó đã khớp một chương trình gồm đúng mười bước. Ngược lại, bài toán hồi quy ở đây khớp trực tiếp bản thân trường vận tốc, còn số bước tích phân được chọn tùy ý về sau.

<!--en:fdbff87d-->
### Hàm điểm, nhiễu và vận tốc

<!--en:e34501f4-->
Mệnh đề vận tốc biên yêu cầu các đốm mật độ phải có vận tốc đã biết tường minh, nhưng đến giờ ta chưa chỉ tên họ cụ thể nào. Họ đầu tiên chính là họ mà ta đã sở hữu sẵn. Các đường đi Gauss ở mục trước đều là những đường đi xác suất thuộc loại này, và trên chúng trường vận tốc không phải là một đối tượng mới mẻ. Giả sử một mạng đã được huấn luyện để dự đoán nhiễu như trong các mô hình khuếch tán. Ta có cần chạy huấn luyện lại lần thứ hai để thu được trường vận tốc hay không? Câu trả lời là không. Hàm điểm, nhiễu, điểm dữ liệu sạch và vận tốc đều là các hàm affine của cùng một kỳ vọng hậu nghiệm duy nhất, nên mạng đã học dự đoán nhiễu thì cũng đã học luôn cả ba đại lượng còn lại.

<!--en:bfb0f5b5-->
Lấy điều kiện theo một điểm dữ liệu $\mathbf{z} = \mathbf{x}_0$ và xét đường đi

<!--en:ab90d30d-->
với các hệ số trơn $(\alpha_t, \sigma_t)$ thỏa mãn $(\alpha_0, \sigma_0) = (1, 0)$ và $(\alpha_1, \sigma_1) = (0, 1)$. Đốm mật độ đặt tâm quanh $\alpha_t \mathbf{x}_0$ có độ rộng $\sigma_t$: tại $t = 0$ nó thu về đúng điểm dữ liệu, còn tại $t = 1$ nó trở thành nhiễu chuẩn tắc. Đây chính là hạt nhân làm nhiễu ở mục trước với đầu mút nhiễu đặt tại $t = 1$.

<!--en:0e8b071d-->
Ta hãy bắt đầu từ trường hợp nhỏ nhất: dữ liệu Gauss một chiều $x_0 \sim \mathcal{N}(0, s_0^2)$ trên đường đi cosin $\alpha_t = \cos\frac{\pi t}{2}$, $\sigma_t = \sin\frac{\pi t}{2}$. Phân phối biên là $\mathcal{N}(0, s_t^2)$ với $s_t^2 = \alpha_t^2 s_0^2 + \sigma_t^2$, hàm điểm là $-x/s_t^2$ và vận tốc là $u_t(x) = (\dot{s}_t/s_t)\, x$: đám mây Gauss chỉ co lại hoặc giãn ra (bài tập :exref:`ex_mdl-flow-matching-transport-kinetic-energy`). Với $s_0 = 2$ tại $t = \tfrac12$, ta tính được $s_t^2 = 2.5$, và một hạt ở vị trí $x$ có vận tốc $-0.94\, x$. Trường vận tốc hướng vào trong vì quá trình làm nhiễu bóp nhỏ đám mây này từ độ rộng $2$ tại $t = 0$ xuống độ rộng $1$ tại $t = 1$. Bộ lấy mẫu chạy ngược chiều trường đó nên kéo giãn đám mây trở lại độ rộng $2$. Riêng khi $s_0 = 1$, mọi $p_t$ đều là phân phối chuẩn tắc nên đám mây đứng yên hoàn toàn: $u \equiv 0$.

<!--en:794b3b72-->
**Mệnh đề (đồng nhất thức hàm điểm–vận tốc).** *Đối với đường đi Gauss :eqref:`eq_mdl-gaussian-path`, tại mọi thời điểm $t$ có $\alpha_t, \sigma_t > 0$ và trên miền $\{p_t > 0\}$, vận tốc biên là một hàm affine của hàm điểm biên:*

<!--en:0c7fccc5-->
Vận tốc bằng một bội số của vị trí cộng với một bội số của hàm điểm, và riêng lịch hệ số đã ấn định hoàn toàn cả hai hệ số nhân đó. Phân phối dữ liệu chỉ tham gia thông qua hàm điểm. Biểu thức trong ngoặc đứng trước hàm điểm bằng $\sigma_t^2\, \frac{d}{dt} \log(\sigma_t/\alpha_t)$, luôn dương bất cứ khi nào tỷ số nhiễu trên tín hiệu tăng theo thời gian – điều luôn đúng trên mọi đường đi mà ta sử dụng. Nhờ vậy ta có thể giải ngược đồng nhất thức để tìm hàm điểm, tức mỗi trường xác định duy nhất trường kia.

<!--en:280ae437-->
**Chứng minh.** Ta chỉ ra rằng cả hai vế đều là hàm affine của cùng một kỳ vọng hậu nghiệm $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$. Lấy đạo hàm đường đi theo thời gian cho vận tốc có điều kiện $\dot{\mathbf{x}}_t = \dot{\alpha}_t \mathbf{x}_0 + \dot{\sigma}_t \boldsymbol{\epsilon}$, trong đó $\boldsymbol{\epsilon} = (\mathbf{x} - \alpha_t \mathbf{x}_0)/\sigma_t$. Lấy kỳ vọng hậu nghiệm theo :eqref:`eq_mdl-marginal-velocity`, ta có

<!--en:060c3062-->
Hàm điểm biên là kỳ vọng hậu nghiệm của hàm điểm các hạt nhân thành phần, tức công thức Tweedie ở mục trước. Hạt nhân $\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$ có hàm điểm $(\alpha_t \mathbf{x}_0 - \mathbf{x})/\sigma_t^2$, suy ra

<!--en:3e784aba-->
Thay biểu thức $\hat{\mathbf{x}}_0$ này vào công thức vận tốc rồi nhóm các số hạng theo $\mathbf{x}$ và $\nabla \log p_t$ sẽ cho ngay :eqref:`eq_mdl-score-velocity`. $\blacksquare$

<!--en:a3a0f932-->
Hai trường hợp đặc biệt rất đáng viết tường minh. Trên đường đi bảo toàn phương sai, $\alpha_t^2 + \sigma_t^2 = 1$, nên $\sigma_t \dot{\sigma}_t = -\alpha_t \dot{\alpha}_t$ và hệ số đứng trước hàm điểm rút gọn thành $\dot{\alpha}_t/\alpha_t$: $\mathbf{u}_t(\mathbf{x}) = \frac{\dot{\alpha}_t}{\alpha_t}\big(\mathbf{x} + \nabla \log p_t(\mathbf{x})\big)$. Đối với SDE bảo toàn phương sai ở mục trước, $\alpha_t = \exp\big(-\tfrac12 \int_0^t \beta(s)\, ds\big)$ nên $\dot{\alpha}_t/\alpha_t = -\tfrac12 \beta(t)$ và vận tốc bằng $-\tfrac12 \beta(t) \big(\mathbf{x} + \nabla \log p_t(\mathbf{x})\big)$. Đây chính là vận tốc dòng xác suất $\mathbf{f} - \tfrac12 g^2 \nabla \log p_t$ (:numref:`sec_mdl-continuity-equation`) ứng với $\mathbf{f} = -\tfrac12 \beta\, \mathbf{x}$ và $g^2 = \beta$. Trên đường đi này, vận tốc khớp dòng và ODE dòng xác suất là cùng một trường vector trên cùng một đồng hồ. Đường đi cosin trong ví dụ Gauss ở trên cũng bảo toàn phương sai nên ta kiểm tra lại được ngay: thay $\nabla \log p_t = -x/s_t^2$ cho $\frac{\dot\alpha_t}{\alpha_t}(1 - 1/s_t^2)\, x = \alpha_t \dot{\alpha}_t (s_0^2 - 1)\, x / s_t^2$, khớp đúng với tốc độ co giãn $\dot{s}_t/s_t$ đã tìm được.

<!--en:e8848e47-->
Trên đường đi thẳng $\alpha_t = 1 - t$, $\sigma_t = t$ được dùng xuyên suốt phần còn lại của mục này, đồng nhất thức có dạng $\mathbf{u}_t(\mathbf{x}) = -\big(\mathbf{x} + t\, \nabla \log p_t(\mathbf{x})\big)/(1 - t)$.

<!--en:20278f14-->
Cùng một kỳ vọng hậu nghiệm ấy làm nền tảng cho mọi mục tiêu dự đoán mà mạng nơ-ron thường được huấn luyện trong thực tế (:numref:`tab_mdl-score-noise-velocity`).

<!--en:12301ce5-->
:Các mục tiêu dự đoán của mạng trên đường đi Gauss. Mỗi hàng liệt kê đại lượng mạng dự đoán, kỳ vọng hậu nghiệm mà nó ước lượng và công thức quy đổi từ hàm điểm. Tên gọi dự đoán $\mathbf{v}$ xuất phát từ tài liệu chuyên ngành; trên đường đi cosin, đích $\alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ bằng $2/\pi$ lần đích vận tốc.

<!--en:ebe37e77-->
| Đại lượng mạng dự đoán | Kỳ vọng hậu nghiệm | Quy đổi từ hàm điểm $\mathbf{s} = \nabla \log p_t$ |

<!--en:bfe51d11-->
| hàm điểm $\mathbf{s}_{\boldsymbol{\theta}}$ | $\nabla \log p_t(\mathbf{x})$ | $\mathbf{s}$ |

<!--en:e69a4837-->
| nhiễu $\hat{\boldsymbol{\epsilon}}$ | $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t = \mathbf{x}]$ | $-\sigma_t\, \mathbf{s}$ |

<!--en:d7f1b1bc-->
| điểm sạch $\hat{\mathbf{x}}_0$ | $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$ | $(\mathbf{x} + \sigma_t^2\, \mathbf{s})/\alpha_t$ |

<!--en:12bf8309-->
| vận tốc $\mathbf{u}_{\boldsymbol{\theta}}$ | $\mathbb{E}[\dot{\mathbf{x}}_t \mid \mathbf{x}_t = \mathbf{x}]$ | đồng nhất thức :eqref:`eq_mdl-score-velocity` |

<!--en:eabd397e-->
| dự đoán $\mathbf{v}$ ký hiệu $\hat{\mathbf{v}}$ | $\mathbb{E}[\alpha_t \boldsymbol{\epsilon} - \sigma_t \mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$ | $-\tfrac{\sigma_t}{\alpha_t}\, \mathbf{x} - \sigma_t\, \tfrac{\alpha_t^2 + \sigma_t^2}{\alpha_t}\, \mathbf{s}$ |

<!--en:213e5aa6-->
Mỗi hàng đều là một biến đổi affine phụ thuộc $t$ của cùng một kỳ vọng hậu nghiệm, nên mạng được huấn luyện theo hàng bất kỳ sẽ xác định toàn bộ các hàng còn lại. Hàng nào dễ học nhất lại là một câu hỏi riêng liên quan tới phương sai của mục tiêu huấn luyện ở hai đầu mút đường đi (bài tập :exref:`ex_mdl-flow-matching-transport-target-conditioning`). Như vậy một mạng dự đoán nhiễu đồng thời cũng xác định một trường vận tốc: các bộ lấy mẫu của mục này áp dụng được ngay cho nó sau bước quy đổi ở :numref:`tab_mdl-score-noise-velocity`.

<!--en:5fa852f0-->
### Ví dụ: hai điểm trong không gian một chiều

<!--en:ad7ffbae-->
Trước khi lựa chọn giữa các đường đi khác nhau, ta hãy giải trọn vẹn một trường hợp cụ thể từ đầu đến cuối. Với tập dữ liệu gồm hai điểm ở đoạn mở đầu, mọi đối tượng từ đầu mục đến nay đều có biểu thức dạng đóng, và nghiệm dạng đóng ấy phơi bày rõ khiếm khuyết mà :numref:`sec_mdl-rectified-flow` sẽ khắc phục. Dữ liệu nhận giá trị $x_0 = \pm a$ với xác suất mỗi bên bằng $\tfrac12$ và $a = 2$: tức hai đỉnh của phân phối hỗn hợp xuyên suốt chương khi đã triệt tiêu bề rộng của từng đỉnh. Nhiễu là $\epsilon \sim \mathcal{N}(0, 1)$, lấy mẫu độc lập với $x_0$. Ta chọn đường đi Gauss với $\alpha_t = 1 - t$ và $\sigma_t = t$, nối mỗi điểm dữ liệu với điểm nhiễu tương ứng bằng một đoạn thẳng đi với tốc độ không đổi: $x_t = (1 - t)\, x_0 + t\, \epsilon$, có vận tốc $\dot{x}_t = \epsilon - x_0$.

<!--en:a7bf46bd-->
Chọn điểm dữ liệu làm biến điều kiện, $\mathbf{z} = x_0$. Khi biết $x_0$, vị trí $x_t$ tuân theo phân phối $\mathcal{N}((1 - t)\, x_0, t^2)$ có mật độ dương với mọi $t > 0$, nên mệnh đề vận tốc biên áp dụng được. Khử $\epsilon = (x - (1 - t)\, x_0)/t$ giúp biểu diễn vận tốc theo vị trí hiện tại dưới dạng $u_t(x \mid x_0) = (x - x_0)/t$. Khi chạy ngược thời gian, hạt hướng thẳng về điểm dữ liệu của nó với tốc độ vừa khít để tới đích đúng lúc $t = 0$.

<!--en:45fa611d-->
Để lấy trung bình vận tốc này, ta cần phân phối hậu nghiệm của $x_0$ tại vị trí $x$. Tỷ số cược hậu nghiệm giữa $+a$ và $-a$ tại $x$ bằng tỷ số của hai mật độ Gauss. Trên số mũ, các số hạng $x^2$ và $(1 - t)^2 a^2$ triệt tiêu nhau, chỉ còn lại số hạng chéo nên tỷ số cược bằng $\exp\big(2 (1 - t)\, a x / t^2\big)$ và kỳ vọng hậu nghiệm là $\mathbb{E}[x_0 \mid x_t = x] = a \tanh\big((1 - t)\, a x / t^2\big)$. Do đó vận tốc biên bằng

<!--en:5107564b-->
Khi chạy ngược thời gian, đám mây tại $x$ hướng về trung bình có trọng số của hai điểm đích theo mức độ hợp lý của từng đích nhìn từ $x$, với tốc độ vừa đủ để về đích đúng hạn. Tại $(t, x) = (0.5, 0.5)$ vận tốc bằng $-2.86$; tại $(0.7, -1)$ vận tốc bằng $0.97$. Có thể đọc ra ngay ba tính chất từ :eqref:`eq_mdl-two-point-velocity`, trong đó :numref:`fig_mdl-dyn-two-point-flow` minh họa hai tính chất đầu.

<!--en:185924fb-->
* **Tại $t = 1$, trường vận tốc là $u_1(x) = x$.** Mẫu nhiễu ban đầu không mang bất kỳ thông tin nào về điểm đích của nó, nên kỳ vọng hậu nghiệm bằng đúng trung bình dữ liệu là $0$. Một bước Euler duy nhất đi từ $t = 1$ về $t = 0$, tức $x \mapsto x - u_1(x)$, gom *mọi* mẫu về điểm $0$. Hiện tượng này xảy ra với mọi phân phối dữ liệu dưới phép ghép cặp độc lập: $\mathbf{u}_1(\mathbf{x}) = \mathbb{E}[\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \boldsymbol{\epsilon} = \mathbf{x}] = \mathbf{x} - \mathbb{E}[\mathbf{x}_0]$, nên một bước duy nhất theo trường chính xác luôn đáp trúng trung bình dữ liệu.

<!--en:c34cdaf6-->
* **Gốc tọa độ thoạt tiên hút vào rồi sau đó mới đẩy ra.** Khi $t$ giảm dần, bộ lấy mẫu đi ngược chiều $u_t$, nên hệ số góc dương tại gốc tọa độ kéo các hạt về phía gốc còn hệ số góc âm đẩy chúng ra xa. Hệ số góc này bằng $\partial_x u_t(0) = \big(1 - (1 - t)\, a^2/t^2\big)/t$: nhận giá trị $+0.56$ tại $t = 0.9$, triệt tiêu tại $t^* = 2\sqrt{2} - 2 \approx 0.83$ (nghiệm của $(1 - t)\, a^2 = t^2$), xuống $-0.31$ tại $t = 0.8$ và đạt $-14$ tại $t = 0.5$. Các hạt quanh điểm $0$ trôi về phía $0$ cho tới khi $t$ giảm xuống $t^*$ rồi sau đó mới tách sang một trong hai đỉnh, nghĩa là dòng đưa ra quyết định chọn đỉnh rất muộn. Khi ở xa gốc tọa độ, hàm $\tanh$ bão hòa và $u_t \approx (x \mp a)/t$, trùng với chính vận tốc có điều kiện.

<!--en:a517602b-->
* **Ngưỡng sàn tích tụ chủ yếu ở gần đầu nhiễu.** Mục tiêu $\epsilon - x_0$ có bình phương trung bình bằng $a^2 + 1 = 5$. Trong tổng đó, phần ngưỡng sàn chiếm $C = \mathbb{E}_t \mathbb{E}_x \textrm{Var}(x_0 \mid x_t)/t^2 \approx 2.0$, với $\textrm{Var}(x_0 \mid x_t = x) = a^2 \operatorname{sech}^2\big((1 - t)\, a x/t^2\big)$, còn $3.0$ còn lại là bình phương trung bình của vận tốc biên. Gần như toàn bộ giá trị $C$ đến từ miền $t > 0.5$, nơi hai đốm mật độ chồng lấn mạnh và vị trí hiện tại chưa cho biết hạt đang hướng về đích nào. Ở miền dưới $t = 0.4$, vị trí đã phân định rõ điểm đích nên chỉ khoảng một phần nghìn ngưỡng sàn phát sinh ở miền này, mặc dù vận tốc có điều kiện $(x - x_0)/t$ tăng không bị chặn (bài tập :exref:`ex_mdl-flow-matching-transport-late-decisions`).

<!--en:36cab35f-->
![Hai điểm dữ liệu tại $\pm 2$ và nhiễu chuẩn tắc Gauss ghép cặp độc lập; quá trình lấy mẫu chạy từ nhiễu tại $t=1$ (bên phải) về dữ liệu tại $t=0$ (bên trái). (a) Các quỹ đạo của dòng biên chính xác vẽ đè lên dải một độ lệch chuẩn của hai đốm có điều kiện: cho đến khi $t$ giảm xuống $t^*=0.83$, mọi quỹ đạo đều đi về phía $0$, và những quỹ đạo xuất phát gần $0$ chỉ tách về một đỉnh khi $t\approx 0.6$ trở xuống. (b) Trường vận tốc $u_t(x)$ bằng $x$ tại $t=1$, có hệ số góc tại gốc tọa độ đổi sang âm và dốc dần khi $t$ giảm, đồng thời tiệm cận $(x\mp 2)/t$ khi ra xa gốc tọa độ.](../img/mdl-dyn-two-point-flow.svg)

<!--en:5ca1050f-->
Đoạn mã dưới đây tính hệ số góc tại gốc tọa độ bằng sai phân hữu hạn ở ba thời điểm nêu trong tính chất thứ hai. Tiếp đó nó kiểm nghiệm tính chất thứ nhất và khảo sát tác dụng khi tăng số bước: tích phân trường vận tốc chính xác từ $t = 1$ về $t = 0$ bằng $1$, $2$, $4$ và $8$ bước Euler đều nhau trên toàn bộ phân phối nhiễu, rồi in ra tỷ lệ khối lượng đáp xuống trong phạm vi $0.1$ quanh điểm dữ liệu cùng kỳ vọng của $|x|$ ở thời điểm cuối. Phân phối nhiễu được rời rạc hóa trên một lưới điểm khởi tạo mịn đánh trọng số bằng mật độ Gauss, nên kết quả in ra hoàn toàn tất định.

<!--en:58c770fb-->
Các hệ số góc đo được khớp đúng với công thức giải tích. Sau một bước Euler duy nhất, không hề có chút khối lượng nào nằm gần điểm dữ liệu và trung bình của $|x|$ bằng $0$: mọi mẫu đều chụm tại trung bình dữ liệu. Như vậy mong ước ở đầu mục đã thất bại ngay trong phép thử đầu tiên. Từng quỹ đạo có điều kiện đều thẳng, thế nhưng dòng vận tốc biên lại cong, khiến bước nhảy dài duy nhất mà ta kỳ vọng gom toàn bộ mẫu về điểm trung bình.

<!--en:dce1163b-->
Tăng thêm số bước sẽ khắc phục sai lệch rất nhanh. Hai bước đã đưa được hơn một phần ba khối lượng tới sát điểm dữ liệu, bốn bước đưa được gần như toàn bộ chỉ trừ khoảng một phần trăm, và tám bước thì hầu như hoàn hảo. Chỉ cần ít bước như vậy là bởi bước cuối cùng trên mọi lưới thời gian đều đáp xuống kỳ vọng hậu nghiệm $a \tanh(\cdot)$, vốn nhận giá trị sát $\pm a$ tại mọi nơi mà các bước trước đó đã đẩy hạt ra đủ xa gốc tọa độ (bài tập :exref:`ex_mdl-flow-matching-transport-late-decisions`). Tuy nhiên, tiết kiệm số bước chính là mục tiêu ban đầu của chúng ta. Làm cách nào ghép cặp nhiễu với dữ liệu để dòng thu được thẳng ngay từ đầu và chỉ một bước là đủ sẽ là chủ đề của :numref:`sec_mdl-rectified-flow`.

<!--en:ff5472b8-->
## Dòng chỉnh lưu

<!--en:f7239a13-->
### Đường đi thẳng và giao điểm của chúng

<!--en:952d2453-->
Ví dụ hai điểm ở trên đã sử dụng các đường đi có điều kiện thẳng. Trong không gian $d$ chiều, cùng cách xây dựng ấy ghép một mẫu dữ liệu $\mathbf{x}_0$ với một mẫu nhiễu $\boldsymbol{\epsilon}$ rút độc lập, rồi nối chúng bằng một đoạn thẳng đi với tốc độ không đổi:

<!--en:da05c4ed-->
Vận tốc có điều kiện không phụ thuộc vào $t$, và hàm mất mát CFM :eqref:`eq_mdl-cfm-loss` trở thành hàm mục tiêu **dòng chỉnh lưu** :cite:`Liu.Gong.Liu.2022,Lipman.Chen.BenHamu.ea.2022`

<!--en:b2c0e0bd-->
Quá trình huấn luyện rút mẫu dữ liệu cùng nhiễu, nội suy tuyến tính giữa hai điểm rồi hồi quy theo hiệu số của chúng. Toàn bộ thuật toán chỉ có vậy. Tên gọi của phương pháp hướng tới bước tiếp theo: *chỉnh lưu* có nghĩa là nắn cho thẳng, và thẳng chính là hình dáng mà dòng đạt được sau khi phép ghép cặp được chỉnh sửa lại. Còn dòng sinh bởi các cặp độc lập, như ta vừa thấy, chưa hề thẳng.

<!--en:48140606-->
Có một chi tiết kỹ thuật cần làm rõ. Với nhiễu Gauss, ta vốn có thể chỉ lấy điều kiện theo $\mathbf{x}_0$ như trong ví dụ hai điểm để áp dụng trực tiếp mệnh đề vận tốc biên. Lấy điều kiện theo cả cặp mới cho phép ta thay đổi phép ghép cặp về sau, nhưng khi biết trước cả hai đầu mút thì một điểm trượt tất định trên đoạn thẳng không có hàm mật độ, nên mệnh đề không áp dụng nguyên văn như đã phát biểu. Tuy vậy kết luận của mệnh đề vẫn đúng nhờ thực hiện cùng phép biến đổi đó trên kỳ vọng $\mathbb{E}\,\varphi(\mathbf{x}_t)$ của hàm thử trơn $\varphi$ (bài tập :exref:`ex_mdl-flow-matching-transport-reflow-fixed-points`).

<!--en:1d8565b0-->
Vì sao dòng lại bị uốn cong? Hai đoạn thẳng cắt nhau tại $(\mathbf{x}, t)$ cung cấp cho kỳ vọng hậu nghiệm :eqref:`eq_mdl-marginal-velocity` hai hướng chuyển động khác nhau (:numref:`fig_mdl-dyn-fm-paths`). Một hàm số chỉ nhận duy nhất một giá trị tại mỗi điểm nên trường vận tốc buộc phải lấy trung bình hai hướng đó. Mặt khác, một ODE có trường vận tốc Lipschitz theo $\mathbf{x}$ chỉ có đúng một quỹ đạo duy nhất đi qua mỗi điểm (:numref:`sec_mdl-ode-existence-uniqueness`), nên hai quỹ đạo của dòng học được không bao giờ gặp nhau. Tại khu vực các đoạn nối cắt nhau, các quỹ đạo của dòng uốn cong né tránh nhau.

<!--en:5b6d87aa-->
![Ba cặp dữ liệu–nhiễu trong không gian một chiều được nối bằng các đoạn thẳng (nét đứt), trong đó có hai cặp cắt nhau (×). Tại giao điểm, vận tốc biên lấy trung bình các hướng đi, khiến các quỹ đạo của dòng (nét liền) khi chạy từ nhiễu tại $t = 1$ về dữ liệu tại $t = 0$ bị uốn cong và không bao giờ chạm nhau. Mỗi quỹ đạo kết thúc ở một điểm dữ liệu khác với đầu mút đoạn thẳng ban đầu của nó, và các quỹ đạo về đích theo đúng thứ tự xuất phát.](../img/mdl-dyn-fm-paths.svg)

<!--en:2ec1e4c0-->
Mục tiêu của ta là một trường có các quỹ đạo là những đường thẳng đi với tốc độ không đổi. Một trường như vậy giữ giá trị hằng dọc theo từng quỹ đạo, nên chỉ một bước Euler với độ dài bất kỳ cũng cho nghiệm chính xác. Phép ghép cặp độc lập còn cách rất xa giới hạn lý tưởng đó. Hàm mất mát vốn đã đạt cực tiểu tại đúng trường biên và từng mảnh thành phần cũng đã thẳng hết mức có thể, nên điều duy nhất còn lại để thay đổi là chọn nối điểm nhiễu nào với điểm dữ liệu nào.

<!--en:2cca61cc-->
### Ví dụ: hai vầng trăng khuyết

<!--en:d38f3796-->
Bài toán hai điểm có công thức giải tích tường minh cho thấy một bước duy nhất thất bại. Vậy trên dữ liệu không có công thức dạng đóng, một mạng đã huấn luyện cần bao nhiêu bước? Ta xét phân phối hai vầng trăng khuyết đan cài vào nhau trên mặt phẳng, huấn luyện một mạng nhỏ trên đó rồi đếm số bước cần thiết. Để định lượng chất lượng mẫu sinh, ta dùng **bình phương khoảng cách năng lượng** :cite:`Szekely.Rizzo.2013` giữa hai phân phối $P$ và $Q$ có mômen bậc nhất hữu hạn:

<!--en:dbff5550-->
trong đó $X, X' \sim P$ và $Y, Y' \sim Q$ độc lập nhau. Đại lượng này so sánh khoảng cách trung bình giữa một điểm thuộc $P$ và một điểm thuộc $Q$ với khoảng cách trung bình nội bộ trong từng phân phối. Székely và Rizzo gọi chính biểu thức này là khoảng cách năng lượng; ở đây ta gọi rõ là bình phương vì căn bậc hai của nó mới lập thành một mêtric thực sự. Đây là một bình phương khoảng cách MMD (:numref:`sec_mdl-ipm-mmd`), chỉ bằng không khi $P = Q$. Ta ước lượng nó từ hai tập mẫu bằng thống kê U không chệch, và mọi điểm số nêu dưới đây đều là bình phương khoảng cách này.

<!--en:c925cdd1-->
Đoạn mã tạo tập dữ liệu đã chuẩn hóa về trung bình bằng số không và phương sai đơn vị trên từng tọa độ, một tập mẫu kiểm định tách riêng gồm $2{,}048$ điểm cùng một mảng nhiễu cố định `z_eval` dùng chung cho mọi phép so sánh về sau. Tiếp đó chương trình chấm điểm hai mốc chuẩn đối chiếu với tập mẫu kiểm định: một tập mẫu mới rút từ chính phân phối dữ liệu và một khối lượng điểm tập trung tại trung bình dữ liệu – tức kết quả mà một bước Euler duy nhất trên trường chính xác tạo ra.

<!--en:b3a1d975-->
Hai tập mẫu rút từ cùng một phân phối có điểm số chỉ cách số không vài phần nghìn, phản ánh ngưỡng phân giải của thước đo ở kích thước mẫu này. Trong khi đó, khối lượng tập trung tại điểm trung bình nhận điểm số khoảng $0.9$.

<!--en:31aa1892-->
Mô hình là một mạng tanh nhỏ nhận $(\mathbf{x}, t)$ và trả về vector vận tốc; hàm `field` dùng để tính giá trị mạng. Hàm `train_rf` nhận đầu vào là một bộ lấy mẫu cặp để lát nữa ta có thể thay đổi chiến lược ghép cặp dễ dàng. Hàm trả về mạng đã huấn luyện kèm giá trị mất mát trung bình trên $500$ batch cuối cùng (do từng batch đơn lẻ dao động mạnh) và chia trung bình cho hai tọa độ, nên con số in ra là $\mathcal{L}_{\mathrm{RF}}/2$.

<!--en:4f1cdea5-->
Lần chạy đầu tiên ghép cặp nhiễu và dữ liệu độc lập nhau. Theo định lý CFM, mất mát của nó không thể giảm về số không, và mức dừng lại đo lường mức độ giao cắt giữa các đoạn thẳng. Ngưỡng sàn $C$ là phương sai có điều kiện của $\boldsymbol{\epsilon} - \mathbf{x}_0$ khi biết $\mathbf{x}_t$, lấy trung bình theo $t$. Liệu ta có thể biết trước giá trị ngưỡng sàn này trước khi huấn luyện mạng hay không? Với tập dữ liệu hữu hạn thì hoàn toàn có thể mà không cần mạng nào cả. Khi biết $\mathbf{x}_t$, phân phối hậu nghiệm của $\mathbf{x}_0$ gán cho mỗi điểm huấn luyện $\mathbf{x}_0'$ trọng số tỷ lệ với $\exp\big(-\|\mathbf{x}_t - (1 - t)\, \mathbf{x}_0'\|^2 / 2t^2\big)$. Vì mục tiêu dự đoán là $\boldsymbol{\epsilon} - \mathbf{x}_0 = (\mathbf{x}_t - \mathbf{x}_0)/t$, phương sai có điều kiện của nó bằng phương sai hậu nghiệm của $\mathbf{x}_0$ chia cho $t^2$. Hàm `pairing_floor` lấy trung bình đại lượng này trên $4{,}000$ mẫu rút $(t, \mathbf{x}_0, \boldsymbol{\epsilon})$ rồi chia đôi để khớp với mức mất mát tính trên mỗi tọa độ của `train_rf`.

<!--en:710c0a25-->
Ngưỡng sàn rơi vào khoảng $1.37$ trên mỗi tọa độ, dao động nhẹ ở chữ số thập phân thứ hai giữa các lần lấy mẫu. Một mạng hoàn hảo sẽ dừng lại đúng ở mức đó. Mạng của ta gồm hai tầng ẩn với $256$ đơn vị mỗi tầng, được huấn luyện qua $10{,}000$ bước với $2{,}048$ cặp mỗi bước để tiến sát ngưỡng này.

<!--en:ec4da3ff-->
Hàm mất mát hội tụ quanh mức $1.4$ trên mỗi tọa độ, chỉ cao hơn ngưỡng sàn vài phần trăm đơn vị. Vì vậy mức mất mát $1.4$ hoàn toàn không có nghĩa là mạng khớp kém. Hầu hết giá trị đó đến từ sự xung đột hướng của các đoạn thẳng cắt nhau mà không mạng nào xóa bỏ nổi. Theo định lý CFM, chỉ phần dôi ra phía trên ngưỡng sàn mới là sai số xấp xỉ của trường vận tốc.

<!--en:e7dbdad2-->
Tuy nhiên vài phần trăm đơn vị ấy không hề nhỏ như vẻ bề ngoài. Mục tiêu dự đoán có bình phương trung bình bằng $2$ trên mỗi tọa độ – một đơn vị từ nhiễu cộng một đơn vị từ dữ liệu đã chuẩn hóa – trong đó ngưỡng sàn đã chiếm mất $1.37$. Bản thân trường vận tốc biên do đó chỉ có bình phương trung bình khoảng $0.6$, nên phần dôi ra kia tương ứng vài phần trăm năng lượng của trường. Ta sẽ gặp lại đúng sai số này trên các mẫu sinh ra.

<!--en:3a8c6386-->
Quá trình lấy mẫu tích phân $\dot{\mathbf{x}} = \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ từ $t = 1$ lùi về $0$ bằng phương pháp Euler (:numref:`sec_mdl-euler-runge-kutta`): gồm $K$ bước có độ dài $1/K$, mỗi bước trừ đi $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)/K$ tại các mốc $t = 1, 1 - 1/K, \ldots, 1/K$. Hàm `euler_path` trả về toàn bộ quỹ đạo có kích thước `(steps + 1, n, 2)`, trong đó hàng cuối cùng là mẫu sinh được.

<!--en:424e78e0-->
Một bước duy nhất trên trường chính xác sẽ gom tất cả về khối lượng điểm có điểm số $0.9$. Với trường đã huấn luyện, đoạn mã tích phân mảng nhiễu `z_eval` qua $K = 1, 2, 4, \ldots, 64$ bước và vẽ bình phương khoảng cách năng lượng tới tập dữ liệu kiểm định trên hệ trục log–log. Vì ước lượng không chệch có thể nhận giá trị âm nhẹ quanh ngưỡng phân giải của thước đo, đồ thị cắt ngưỡng dưới tại $10^{-3}$.

<!--en:619894fe-->
Một bước đạt điểm $0.7$ đến $0.75$, cùng bậc độ lớn với khối lượng điểm tại trung bình ($0.9$): mạng đã học gần đúng hiện tượng suy sụp mà trường chính xác gây ra tại $t = 1$. Hai bước giảm xuống $0.16$ đến $0.19$, bốn bước còn $0.03$ đến $0.04$, tám bước còn khoảng $0.01$ trở xuống, và từ mười sáu bước trở đi điểm số nằm sát số không trong phạm vi vài phần nghìn. Đà giảm đó chính là sự thu nhỏ sai số rời rạc hóa Euler. Phần còn sót lại là sai số của trường vận tốc đã huấn luyện, nhỏ ngang ngưỡng phân giải của thước đo với $2{,}048$ điểm. Tăng số bước giúp cải thiện chất lượng đúng như kỳ vọng đối với một trường được khớp độc lập với bộ giải; trái hẳn với trường huấn luyện xuyên qua mười bước Euler ở :numref:`sec_mdl-neural-odes` vốn tệ đi khi chia mịn bước tích phân.

<!--en:8ca61300-->
Một con số tổng hợp chưa thể kể hết mọi chuyện, nên rất đáng quan sát trực tiếp đám mây mẫu đứng sau điểm số đó. Ô mã tiếp theo vẽ các mẫu sinh ra với $1$, $2$, $8$ và $32$ bước đặt cạnh dữ liệu kiểm định.

<!--en:4ad3186c-->
Một bước tạo ra một đốm tròn quanh tâm trung bình, hai bước kéo thành một dải nghiêng. Tám bước tách đám mây thành hai hình lưỡi liềm nhưng vẫn còn nhiều điểm vương vãi ở khe giữa. Ba mươi hai bước dọn sạch phần lớn các điểm lạc đó và phác họa rõ hai vầng trăng tách biệt giống dữ liệu chuẩn ở ô cuối. Dù vậy, khi đặt sát cạnh dữ liệu thực, hai vầng trăng sinh ra vẫn hơi dày hơn đôi chút kèm vài điểm lẻ tẻ còn sót trong khoảng trống. Tăng thêm bước giải nữa cũng không xóa được chúng, chứng tỏ những khiếm khuyết này thuộc về bản thân trường học được chứ không phải lỗi bộ giải: đó chính là hình ảnh trực quan của vài phần trăm chênh lệch giữa mất mát huấn luyện và ngưỡng sàn.

<!--en:17b2f67b-->
Điểm số khoảng cách năng lượng hầu như không nhận ra những tì vết nhỏ ấy. Vì so sánh khoảng cách trung bình giữa các cặp điểm, thước đo này báo cáo vị trí tập trung khối lượng nhạy hơn nhiều so với độ sắc nét của đường biên, nên một điểm số chạm ngưỡng phân giải chưa đủ chứng nhận mẫu sinh sắc nét y hệt dữ liệu gốc. Thứ mà việc tăng số bước thực sự loại bỏ là sai số của bộ giải, và tính theo thước đo trên thì cần từ mười sáu đến ba mươi hai lần gọi mạng cho mỗi mẫu. Đó là cái giá phải trả cho độ cong mà phép ghép cặp độc lập đã cấy vào dòng.

<!--en:e53c3e6a-->
### Reflow

<!--en:a61f04d2-->
Phép ghép cặp độc lập là thủ phạm làm uốn cong dòng, và chính mô hình đã huấn luyện cung cấp ngay một phép ghép cặp tốt hơn. Hãy chạy ODE của mô hình xuất phát từ nhiễu mới rồi ghép mỗi điểm nhiễu $\boldsymbol{\epsilon}$ với điểm đích $\hat{\mathbf{x}}_0(\boldsymbol{\epsilon})$ mà quỹ đạo đáp xuống. Các quỹ đạo của cùng một dòng không bao giờ cắt nhau, nên những đoạn thẳng nối cặp mới này ít cắt nhau hơn hẳn so với các cặp độc lập. Huấn luyện lại cùng kiến trúc mạng trên các cặp mới đó được gọi là **Reflow** :cite:`Liu.Gong.Liu.2022`.

<!--en:69c5947e-->
Liệu việc ghép cặp lại có gây hại gì không? Chẳng hạn nó có làm hỏng hai phân phối đầu mút, hoặc ghép những điểm còn xa nhau hơn cả ban đầu hay không? Câu trả lời là không xảy ra cả hai điều đó. Quãng đường dịch chuyển của một phép ghép cặp được đo bằng *chi phí vận chuyển* $\mathbb{E}\, c(\mathbf{x}_1 - \mathbf{x}_0)$, tức kỳ vọng trên các cặp của một hàm lồi $c$ theo độ dời, ví dụ bình phương độ dài. Trong mệnh đề dưới đây, chữ in hoa ký hiệu các quỹ đạo ngẫu nhiên: $\mathbf{X}_t$ là đoạn nối thẳng của cặp ban đầu, còn $\mathbf{Z}_t$ là quỹ đạo của dòng xuất phát từ cùng điểm nhiễu đó.

<!--en:22dfd93f-->
**Mệnh đề (Reflow bảo toàn phân phối biên và làm giảm chi phí vận chuyển).** *Giả sử cặp $(\mathbf{X}_0, \mathbf{X}_1)$ gồm điểm dữ liệu và điểm nhiễu có mômen bậc hai hữu hạn, đặt $\mathbf{X}_t = (1 - t) \mathbf{X}_0 + t \mathbf{X}_1$, gọi $\mathbf{u}_t$ là vận tốc biên của đường đi thẳng này và gọi $\mathbf{Z}_t$ là nghiệm giải ngược thời gian của $\dot{\mathbf{Z}}_t = \mathbf{u}_t(\mathbf{Z}_t)$ xuất phát từ đầu nhiễu $\mathbf{Z}_1 = \mathbf{X}_1$. Giả sử $\mathbf{X}_t$ có mật độ dương với mọi $t > 0$, đồng thời $\mathbf{u}_t$ khả vi liên tục và thỏa mãn Lipschitz theo $\mathbf{x}$ với hằng số không phụ thuộc vào $t$ để dòng tồn tại. Khi đó: (i) $\mathbf{Z}_t$ có cùng phân phối với $\mathbf{X}_t$ tại mọi thời điểm $t$, đặc biệt $\mathbf{Z}_0 \sim p_0$; (ii) với mọi hàm lồi $c$,*

<!--en:f59a3811-->
**Chứng minh.** (i) Phân phối của $\mathbf{X}_t$ thỏa mãn phương trình liên tục đi kèm trường $\mathbf{u}_t$ theo mệnh đề vận tốc biên áp dụng cho $\mathbf{z} = (\mathbf{X}_0, \mathbf{X}_1)$ ở dạng yếu bao quát cả khối lượng điểm (bài tập :exref:`ex_mdl-flow-matching-transport-reflow-fixed-points`). Phân phối của $\mathbf{Z}_t$ cũng thỏa mãn cùng phương trình liên tục đó vì $\mathbf{Z}_t$ chuyển động theo đúng trường $\mathbf{u}_t$. Cả hai phân phối đều trùng với $p_1$ tại $t = 1$, mà hai nghiệm của phương trình liên tục với trường vận tốc Lipschitz trùng nhau tại một thời điểm thì trùng nhau tại mọi thời điểm. Tính duy nhất này là bước duy nhất ta không chứng minh đầy đủ ở dạng tổng quát: :numref:`sec_mdl-probability-flow-ode` đã trình bày lập luận cho các mật độ dương trơn, nơi dọc theo mỗi quỹ đạo cả hai logarit mật độ đều biến thiên với tốc độ $-\nabla \cdot \mathbf{u}_t$, và ta sử dụng kết quả đó tại đây mà không chứng minh lại ở dạng yếu. (ii) Viết độ dời dưới dạng tích phân theo thời gian rồi áp dụng bất đẳng thức Jensen hai lần:

<!--en:50702307-->
Bất đẳng thức thứ nhất là bất đẳng thức Jensen cho trung bình theo thời gian. Đẳng thức kế tiếp dùng kết quả (i) để thay $\mathbf{Z}_t$ bằng $\mathbf{X}_t$ rồi áp dụng định nghĩa vận tốc biên. Bất đẳng thức cuối cùng là bất đẳng thức Jensen có điều kiện. $\blacksquare$

<!--en:9f16d6fb-->
Khi chọn $c = \|\cdot\|^2$, bước đánh giá cuối làm hụt đi đúng bằng lượng phương sai có điều kiện, nên chi phí vận chuyển giảm ít nhất một lượng bằng ngưỡng sàn của phép ghép cặp cũ: $\mathbb{E}\|\mathbf{Z}_1 - \mathbf{Z}_0\|^2 \le \mathbb{E}\|\mathbf{X}_1 - \mathbf{X}_0\|^2 - C$. Như vậy ngưỡng sàn $C$ vốn gây phiền toái trong huấn luyện lại chính là mức tiết kiệm chi phí được bảo đảm sau một vòng Reflow. Khi không còn đoạn thẳng nào cắt nhau, ngưỡng sàn bằng không và việc ghép cặp lại không còn gì để cải thiện thêm.

<!--en:716e7bdf-->
Các giả thiết của mệnh đề mạnh hơn điều kiện thực tế trong các ví dụ của ta. Đối với bài toán hai điểm cũng như mọi tập huấn luyện hữu hạn ghép độc lập với nhiễu Gauss, trường vận tốc biên thỏa mãn Lipschitz trên đoạn $[\delta, 1]$ với mỗi $\delta > 0$ nhưng không giữ được tính chất đó tới tận $t = 0$: hệ số góc $-14$ của trường hai điểm tại $t = 0.5$ bùng nổ không bị chặn khi $t \to 0$. Khi ấy phép chứng minh trên áp dụng cho dòng lùi đến thời điểm $\delta$: nó khẳng định (i) với mọi $t \ge \delta$, và (ii) dưới dạng $\mathbb{E}\, c\big((\mathbf{Z}_1 - \mathbf{Z}_\delta)/(1 - \delta)\big) \le \mathbb{E}\, c(\mathbf{X}_1 - \mathbf{X}_0)$. Bước lấy giới hạn $\delta \to 0$ không được ta chứng minh tại đây, và theo nghĩa đó các ví dụ dưới đây vượt ra ngoài phạm vi giả thiết chặt của mệnh đề.

<!--en:6c3d8e88-->
Riêng với bài toán hai điểm, có thể kiểm chứng trực tiếp kết luận trên. Một dòng trên đường thẳng một chiều luôn bảo toàn thứ tự, nên một vòng Reflow sẽ ghép mỗi điểm nhiễu $\epsilon$ với $a \operatorname{sign}(\epsilon)$ (bài tập :exref:`ex_mdl-flow-matching-transport-reflow-two-points`). Phép ghép cặp mới có chi phí $a^2 - 2a\sqrt{2/\pi} + 1 = 1.81$ so với mức $a^2 + 1 = 5$ của ghép cặp độc lập, đồng thời các đoạn nối của nó không bao giờ cắt nhau, nên vòng huấn luyện thứ hai đạt $C = 0$ và trường vận tốc thu được tích phân chính xác chỉ bằng một bước Euler.

<!--en:4ab5f51f-->
Đối với bài toán hai vầng trăng khuyết, đoạn mã rút $8{,}192$ điểm nhiễu mới, tích phân mô hình đã huấn luyện qua $32$ bước để thu các điểm đích tương ứng, rồi dùng `train_rf` huấn luyện một mạng mới trên các cặp cố định đó.

<!--en:d387454c-->
Mất mát của vòng Reflow hạ xuống dưới một phần nghìn – so với mức dừng $1.4$ ở vòng đầu – chứng tỏ các đoạn nối mới gần như không còn cắt nhau. Một trường không có giao cắt sẽ giữ vận tốc gần như hằng dọc theo từng quỹ đạo, nên chỉ cần vài bước Euler là đủ. Ô mã kế tiếp lấy mẫu từ cả hai mô hình với $1$, $2$ và $32$ bước xuất phát từ cùng mảng nhiễu.

<!--en:c1449198-->
Chương trình đồng thời in ra bình phương độ dài trung bình của các cặp cũ và mới, tức đại lượng chi phí mà mệnh đề trên chặn trên. Các cặp độc lập ban đầu có chi phí bằng $4$: nhiễu và dữ liệu chuẩn hóa đều có phương sai đơn vị trên mỗi tọa độ trong hai tọa độ, và do lấy mẫu độc lập nên các phương sai cộng lại. Ngưỡng sàn của phép ghép cặp độc lập cộng gộp trên hai tọa độ gấp đôi giá trị in ra trước đó, tức khoảng $2.75$. Do vậy, đối với dòng biên chính xác, mệnh đề cam kết các cặp mới có chi phí tối đa khoảng $1.25$.

<!--en:c7d30a77-->
Chỉ một bước Euler duy nhất của mô hình sau Reflow đã đạt điểm số ngang bằng ba mươi hai bước của mô hình gốc: tối đa một đến hai phần nghìn, chạm ngưỡng phân giải của thước đo, trong khi một bước của mô hình gốc nhận điểm khoảng $0.7$. Mô hình mới cũng không thể vượt hơn mức đó, bởi mạng Reflow được huấn luyện để tái tạo các điểm đích $32$ bước của mô hình đầu tiên nên thừa hưởng luôn sai số xấp xỉ cùng phân phối mẫu của mô hình đầu.

<!--en:5d8cf2cf-->
Bình phương độ dài trung bình của các cặp giảm mạnh từ $4$ xuống chỉ còn khoảng $0.3$, thấp hơn xa so với cận bảo đảm $1.25$. Độ chùng lớn này nằm ngay ở bước đầu tiên của phép chứng minh: bất đẳng thức Jensen lấy trung bình theo thời gian còn cách rất xa dấu bằng trên những quỹ đạo uốn cong mạnh của dòng đầu tiên.

<!--en:af54696b-->
Độ thẳng của quỹ đạo cũng đo được trực tiếp thông qua khoảng cách trung bình từ mỗi quỹ đạo $32$ bước tới dây cung nối hai đầu mút của nó.

<!--en:56fef9d5-->
Các quỹ đạo ban đầu lệch khỏi dây cung khoảng một phần tư đơn vị: chúng khởi hành hướng về điểm trung bình – nơi một bước Euler đơn lẻ bỏ lại chúng – rồi về sau mới ngoặt ra hai vầng trăng. Ngược lại, các quỹ đạo sau Reflow bám sát dây cung trong phạm vi nửa phần trăm đơn vị, tức thẳng hơn khoảng năm mươi lần, giải thích vì sao chỉ một bước là đủ. Tuy nhiên phép Reflow chỉ làm thẳng dòng chứ không biến nó thành tối ưu. Trong không gian nhiều hơn một chiều, một dòng hoàn toàn có thể vừa thẳng vừa không cắt nhau mà vẫn di chuyển khối lượng đi quãng đường dài hơn mức cần thiết.

<!--en:6380f076-->
## Vận chuyển tối ưu và tính thẳng

<!--en:c7e4097a-->
### Phép ghép cặp và khoảng cách Wasserstein

<!--en:edf38578-->
Phép Reflow đã kéo giảm chi phí vận chuyển. Vậy chi phí ấy có thể giảm thấp đến mức nào, và liệu dòng ứng với phép ghép cặp rẻ nhất có thẳng hay không? Chúng ta nhắc lại các khái niệm của :numref:`sec_mdl-optimal-transport`. Một **phép ghép cặp** $\pi$ giữa $p_0$ và $p_1$ là một phân phối đồng thời của các cặp điểm có hai phân phối biên này, đóng vai trò một kế hoạch quy định lượng khối lượng chuyển từ mỗi điểm nguồn tới mỗi điểm đích. **Khoảng cách 2-Wasserstein** là chi phí của kế hoạch rẻ nhất dưới hàm chi phí bình phương khoảng cách:

<!--en:cd8383e7-->
trong đó $\Pi(p_0, p_1)$ là tập hợp mọi phép ghép cặp. Như vậy $W_2^2$ là bình phương độ dời trung bình nhỏ nhất biến phân phối này thành phân phối kia.

<!--en:8dd3b85e-->
Kế hoạch vận chuyển rẻ nhất có hình dáng ra sao? Khi một trong hai phân phối có hàm mật độ và cả hai đều có mômen bậc hai hữu hạn, kế hoạch tối ưu là duy nhất và không tách lẻ khối lượng: nó được xác định bởi một ánh xạ tất định đi từ phân phối có mật độ. Trong bài toán của ta, phân phối có mật độ chính là nhiễu $p_1$, và ánh xạ từ nhiễu về dữ liệu là gradient của một hàm lồi, gọi là *ánh xạ Brenier*. Đó là nội dung định lý Brenier :cite:`Brenier.1991` mà ta trích dẫn không chứng minh. Phía dữ liệu không hề cần có mật độ: tập hai điểm không có mật độ, và một tập huấn luyện hữu hạn như $8{,}192$ điểm trăng khuyết của ta cũng vậy. Trên đường thẳng một chiều, định lý này rất dễ hình dung: đạo hàm của hàm lồi một biến là hàm không giảm, nên ánh xạ tối ưu giữ nguyên thứ tự các điểm.

<!--en:0b33fa13-->
Trường hợp nhỏ nhất là phân phối Gauss một chiều với dữ liệu $\mathcal{N}(m, s^2)$, $s > 0$ và nhiễu $\mathcal{N}(0, 1)$. Phép ghép cặp theo thứ tự sắp xếp ánh xạ mỗi mức phân vị sang cùng mức phân vị tương ứng, $x_0 = m + s\epsilon$, với chi phí $\mathbb{E}(m + s\epsilon - \epsilon)^2 = m^2 + (s - 1)^2$. Trong khi đó, ghép cặp độc lập tiêu tốn $\mathbb{E}(\epsilon - x_0)^2 = m^2 + 1 + s^2$. Trong không gian một chiều, phép ghép cặp sắp xếp thứ tự là tối ưu cho mọi hàm chi phí lồi: nếu hai cặp cắt nhau thì hoán đổi điểm đích của chúng không bao giờ làm tăng chi phí (bài tập :exref:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`d của :numref:`sec_mdl-test-functions-transport`). Do đó

<!--en:bd729f9e-->
Khoảng cách này tách bạch chi phí dịch chuyển tâm trung bình với chi phí co giãn độ rộng. Giữa $\mathcal{N}(0, 4)$ và $\mathcal{N}(0, 1)$, khoảng cách này bằng $1$, so với $5$ của ghép cặp độc lập (phần (a) và (b) của :numref:`fig_mdl-dyn-couplings-energy`): ghép cặp độc lập lãng phí tới bốn phần năm tổng chi phí chỉ để đẩy các phần khối lượng đi ngang qua nhau.

<!--en:f0bc16ce-->
Điều này giải thích điểm dừng cuối cùng của các quỹ đạo trong :numref:`fig_mdl-dyn-fm-paths`. Trong một chiều, các quỹ đạo của dòng không thể cắt nhau nên dòng luôn bảo toàn thứ tự, mà phép ghép cặp bảo toàn thứ tự lại chính là phép ghép cặp tối ưu. Vì thế trên đường thẳng, chỉ một vòng Reflow duy nhất đã đạt tới vận chuyển tối ưu (bài tập :exref:`ex_mdl-flow-matching-transport-reflow-two-points`).

<!--en:12016509-->
Sang không gian hai chiều, chỉ riêng việc không cắt nhau là chưa đủ. Hãy quay tròn một đám mây chuẩn tắc Gauss quanh gốc tọa độ đi một phần tư vòng trong một đơn vị thời gian bằng trường vận tốc gán cho điểm $(\xi_1, \xi_2)$ vector $\tfrac{\pi}{2}\, (-\xi_2, \xi_1)$. Không có hai quỹ đạo nào cắt nhau, và đám mây kết thúc bằng chính phân phối lúc xuất phát nên $W_2^2(p_0, p_1) = 0$. Thế nhưng mọi hạt đều di chuyển với tốc độ $\tfrac{\pi}{2}\|\mathbf{x}\|$. Giống như một vòng đu quay ngựa gỗ: ai nấy đều chuyển động nhưng toàn thể đám đông chẳng đi tới đâu cả (phần (c) của :numref:`fig_mdl-dyn-couplings-energy`).

<!--en:8580af6b-->
Nắn các cung tròn thành dây cung thẳng cũng không chữa được bệnh này. Hãy ghép mỗi điểm $\mathbf{x}_0$ với ảnh quay một phần tư vòng $\mathbf{R}\mathbf{x}_0$ rồi nối hai điểm bằng một đoạn thẳng. Các đoạn thẳng $\big((1 - t)\mathbf{I} + t\mathbf{R}\big)\mathbf{x}_0$ không bao giờ cắt nhau vì ma trận hệ số khả nghịch tại mọi $t$, và mỗi đoạn đều được đi với tốc độ không đổi. Do đó $C = 0$ và phép Reflow giữ nguyên hoàn toàn phép ghép cặp này, dù nó tiêu tốn $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$ so với mức tối ưu $W_2^2 = 0$. Trên đường thẳng, giao cắt là cách duy nhất gây lãng phí chuyển động. Nhưng trên mặt phẳng, một phép ghép cặp có thể vừa thẳng vừa không cắt nhau mà vẫn sai lệch xa tối ưu. Định lý Brenier chỉ rõ điều nó thiếu: ánh xạ tối ưu phải là gradient của một hàm lồi, còn phép quay một phần tư vòng không phải là gradient của bất kỳ hàm vô hướng nào, bởi đạo hàm của trường gradient là ma trận đối xứng trong khi $\mathbf{R}$ không đối xứng.

<!--en:a1f4e0bf-->
![Ba cách vận chuyển một phân phối Gauss. (a) Ghép cặp độc lập dữ liệu $\mathcal{N}(0,4)$ tại $t=0$ với nhiễu $\mathcal{N}(0,1)$ tại $t=1$, vẽ cho mười mức phân vị cách đều nhau ($0.05, 0.15, \ldots, 0.95$): các đoạn thẳng cắt nhau và bình phương độ dời trung bình bằng $5$. (b) Phép ghép cặp sắp xếp thứ tự $x_0=2\epsilon$ không bao giờ cắt nhau và có chi phí bằng $1$, đúng bằng bình phương khoảng cách Wasserstein. (c) Đám mây chuẩn tắc Gauss trên mặt phẳng quay đi một phần tư vòng. Các cung tròn phép quay (nét đứt) có động năng $\pi^2/2$. Các dây cung nối mỗi điểm với ảnh quay một phần tư vòng của nó (mũi tên) thẳng, không cắt nhau và có chi phí bằng $4$. Đám mây kết thúc đúng như phân phối ban đầu nên $W_2^2=0$: trong không gian hai chiều, phép ghép cặp thẳng không cắt nhau chưa chắc đã tối ưu.](../img/mdl-dyn-couplings-energy.svg)

<!--en:888ad0c6-->
Một phép ghép cặp chỉ ghi nhận điểm đích cuối cùng của mỗi hạt. Vậy quá trình chuyển động ở quãng giữa nên được tính chi phí ra sao? Xét một hạt đi từ $\mathbf{x}_1$ về $\mathbf{x}_0$ trong một đơn vị thời gian dọc theo quỹ đạo $\mathbf{x}_t$ nào đó. Theo bất đẳng thức Jensen cho trung bình thời gian,

<!--en:3655d4a6-->
dấu bằng chỉ xảy ra khi vector vận tốc không đổi theo thời gian. Tích phân của bình phương tốc độ đạt giá trị nhỏ nhất trên đường thẳng đi đều, và phạt thêm mọi quãng đường vòng cũng như mọi sự thay đổi nhịp tốc độ. Giá trị trung bình của đại lượng này trên toàn bộ các hạt được gọi là **động năng** của dòng, $\int_0^1 \mathbb{E}\|\mathbf{u}_t(\mathbf{x}_t)\|^2\, dt$. Vòng xoay phần tư vòng ở trên tiêu tốn động năng $(\pi/2)^2\, \mathbb{E}\|\mathbf{x}\|^2 = \pi^2/2 \approx 4.9$, toàn bộ đều là chuyển động lãng phí.

<!--en:84d234af-->
Động năng cũng giúp xếp hạng các dòng có cùng hai phân phối đầu mút. Hãy so sánh ba dòng nối giữa dữ liệu $\mathcal{N}(0, 4)$ và nhiễu $\mathcal{N}(0, 1)$: dòng thẳng của phép ghép cặp sắp xếp thứ tự, dòng biên tổng hợp từ các đoạn thẳng ghép độc lập và đường đi cosin ở :numref:`sec_mdl-score-velocity-dictionary`. Dòng nào rẻ nhất, và liệu một dòng lắp ghép từ các đoạn thẳng có luôn thắng một dòng không dùng đoạn thẳng hay không? Cả ba đều có phân phối biên Gauss $\mathcal{N}(0, s_t^2)$, nên vận tốc đều có dạng $(\dot{s}_t/s_t)\, x$ và động năng bằng $\int_0^1 \dot{s}_t^2\, dt$ (bài tập :exref:`ex_mdl-flow-matching-transport-kinetic-energy`). Ô mã dưới đây trước hết kiểm tra lại hai mức chi phí ghép cặp là $5$ và $1$ bằng cách sắp xếp mẫu.

<!--en:05e0cd24-->
Dòng thẳng đã sắp xếp có chi phí rẻ nhất với động năng đúng bằng $W_2^2 = 1$. Điều bất ngờ nằm ở thứ tự của hai dòng còn lại: các đoạn thẳng ghép độc lập sinh ra một dòng biên tiêu tốn động năng $1.86$, đắt hơn cả mức $1.23$ của đường đi cosin. Nguyên nhân là phương sai $s_t^2 = 4(1 - t)^2 + t^2$ thoạt tiên co lại khi $t$ giảm từ $1$ xuống $0.8$ rồi sau đó mới phình ra, khiến các hạt phải đi cụp vào trong rồi lại dạt ngược ra ngoài. Những đoạn nối có điều kiện thẳng đi kèm một phép ghép cặp tồi hoàn toàn không tạo ra một dòng thẳng.

<!--en:1fe155e5-->
### Định lý Benamou–Brenier

<!--en:2ad9cd9e-->
Dòng rẻ nhất trong ba dòng trên có động năng đúng bằng $W_2^2$, tức chi phí của phép ghép cặp rẻ nhất. Đây không phải sự trùng hợp riêng của phân phối Gauss. Dòng có động năng nhỏ nhất nối giữa hai phân phối bất kỳ luôn có chi phí bằng đúng phép ghép cặp rẻ nhất, và đó chính là dòng đưa từng cặp của phép ghép tối ưu đi dọc theo đoạn nối thẳng với tốc độ không đổi. Đây là kết quả sâu sắc nhất của mục này: nó kết nối trực tiếp bài toán tĩnh :eqref:`eq_mdl-w2` chỉ ghép cặp hai đầu mút với chính đối tượng động lực mà khớp dòng huấn luyện là các dòng liên tục.

<!--en:2fc42dfc-->
**Định lý (Benamou–Brenier).** *Giả sử $p_0$ và $p_1$ có mômen bậc hai hữu hạn, trong đó một phân phối – ở đây là nhiễu $p_1$ – có hàm mật độ. Gọi một cặp $(p_t, \mathbf{u}_t)$ là chấp nhận được nếu $\mathbf{u}_t$ khả vi liên tục, thỏa mãn Lipschitz theo $\mathbf{x}$ với hằng số không phụ thuộc vào $t$, và cặp đó thỏa mãn phương trình liên tục với hai đầu mút $p_0$, $p_1$. Khi đó: (i) Mọi cặp chấp nhận được đều có động năng tối thiểu bằng $W_2^2(p_0, p_1)$. (ii) Nối các cặp của phép ghép cặp tối ưu bằng các đoạn thẳng; nếu vận tốc biên của đường đi này chấp nhận được thì động năng của nó đúng bằng $W_2^2(p_0, p_1)$, sao cho khi lấy cực tiểu trên tập các cặp chấp nhận được,* :cite:`Benamou.Brenier.2000`

<!--en:8a28541d-->
Điều kiện ở ý (ii) được thỏa mãn chẳng hạn khi ánh xạ Brenier là một vi đồng phôi trơn có đạo hàm và đạo hàm ánh xạ ngược đều bị chặn. Ngay cả khi không có điều kiện trơn đó thì đẳng thức vẫn đúng nếu lấy cực tiểu trên các nghiệm yếu của phương trình liên tục có vận tốc khả tích bình phương. Ta không chứng minh dạng tổng quát này, dù các ví dụ của ta thực sự cần đến nó: trường tối ưu của bài toán hai điểm có hệ số góc $1/t$ nên không thuộc lớp chấp nhận được theo nghĩa trơn ở trên.

<!--en:aa1b2b0f-->
**Chứng minh.** Ta chặn động năng cực tiểu bởi $W_2^2$ từ cả hai phía dưới và trên. Bước II thiết lập cận dưới (i), còn bước III thiết lập cận trên để suy ra (ii).

<!--en:e6608e07-->
I. *Mọi dòng đều xác định một phép ghép cặp.* Gọi $\mathbf{Z}_t$ là nghiệm giải ngược thời gian của $\dot{\mathbf{Z}}_t = \mathbf{u}_t(\mathbf{Z}_t)$ xuất phát từ $\mathbf{Z}_1 \sim p_1$. Theo tính duy nhất nghiệm đã dùng trong mệnh đề Reflow, ta có $\mathbf{Z}_t \sim p_t$ với mọi $t$, nên $(\mathbf{Z}_0, \mathbf{Z}_1)$ là một phép ghép cặp hợp lệ giữa $p_0$ và $p_1$.

<!--en:9d3d2c87-->
II. *Cận dưới.* Chi phí của phép ghép cặp này lớn hơn hoặc bằng $W_2^2$, đồng thời bất đẳng thức Jensen theo trung bình thời gian chặn trên chi phí đó bằng động năng:

<!--en:95e42b41-->
III. *Cận trên.* Chọn phép ghép cặp tối ưu $\pi^\star$ cùng nội suy thẳng $\mathbf{X}_t = (1 - t)\mathbf{X}_0 + t\mathbf{X}_1$ có vận tốc biên $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t = \mathbf{x}]$. Theo mệnh đề vận tốc biên ở dạng yếu, cặp này thỏa mãn phương trình liên tục với đúng hai đầu mút, và theo bất đẳng thức Jensen có điều kiện thì động năng của nó thỏa mãn

<!--en:f57ac540-->
Hai cận dưới và trên trùng khít nhau. $\blacksquare$

<!--en:f402ec81-->
Định lý trên nói lên điều gì đối với mô hình sinh? Nếu huấn luyện dòng chỉnh lưu trên phép ghép cặp tối ưu thì mong ước ở đầu mục trở thành hiện thực trọn vẹn: ngưỡng sàn mất mát bằng không, trường vận tốc chính xác giữ giá trị không đổi dọc theo từng quỹ đạo, và một bước Euler duy nhất độ dài một sẽ tích phân chính xác không sai số. Cả hai tính chất đều ứng với điều kiện dấu bằng trong chứng minh trên – vốn chính là hai bất đẳng thức ta đã gặp ở mệnh đề Reflow. Khi dòng của phép ghép cặp tối ưu thuộc lớp chấp nhận được, nó đạt đúng cận dưới nên bất đẳng thức ở bước III trở thành đẳng thức, kéo theo phương sai có điều kiện bằng không: các đoạn nối của phép ghép cặp tối ưu không bao giờ cắt nhau. Đồng thời bất đẳng thức Jensen ở bước II chỉ đạt dấu bằng khi mỗi hạt chuyển động với vận tốc hằng số, nên mọi dòng cực tiểu hóa động năng đều đưa các hạt đi dọc theo đường thẳng với tốc độ không đổi. Tuy nhiên chiều ngược lại không đúng như phản ví dụ quay một phần tư vòng đã chỉ ra: một dòng có thể thẳng, không cắt nhau và chính xác sau một bước mà vẫn chưa phải dòng rẻ nhất; nó chỉ đạt động năng $W_2^2$ khi bản thân phép ghép cặp cũng là tối ưu (bài tập :exref:`ex_mdl-flow-matching-transport-reflow-fixed-points`).

<!--en:4566db42-->
Như vậy phép ghép cặp tối ưu là đích nhắm lý tưởng, và trong thực hành có hai cách xấp xỉ phổ biến cho nó. Cách thứ nhất là Reflow, dùng chính mô hình đã học để ghép cặp lại. Cách thứ hai là ghép cặp *vận chuyển tối ưu trên minibatch* :cite:`Tong.Fatras.Malkin.ea.2023,Pooladian.BenHamu.DomingoEnrich.ea.2023` không cần mô hình huấn luyện trước: ngay trước mỗi bước cập nhật, thuật toán ghép lại các điểm nhiễu và dữ liệu bên trong batch theo phép gán có tổng bình phương khoảng cách nhỏ nhất. Bài tập :exref:`ex_mdl-flow-matching-transport-minibatch-ot` huấn luyện bài toán hai vầng trăng bằng chiến lược này và đo tác động lên mặt bằng mất mát, điểm số một bước cũng như độ dài các cặp. Không phương pháp nào tìm ra đúng phép ghép cặp tối ưu toàn cục giữa hai phân phối: kế hoạch trên batch bị phụ thuộc vào cỡ batch hữu hạn, còn Reflow dừng lại ở bất kỳ phép ghép nào không cắt nhau dù tối ưu hay chưa (như phép quay phần tư vòng) và còn gánh thêm sai số tích lũy từ mô hình đầu tiên.

<!--en:eba4c8e0-->
## Lấy mẫu với trường đã học

<!--en:b534fa50-->
Nắn thẳng dòng là một cách để tiết kiệm số lần gọi mạng. Cách thứ hai là sử dụng các lần gọi đó hiệu quả hơn: dùng bộ giải bậc cao hơn, hoặc bố trí các bước thời gian tập trung vào nơi quỹ đạo thực sự dịch chuyển. Hướng này mở ra cho cả hàm điểm học được lẫn vận tốc học được, bởi ODE dòng xác suất của :numref:`sec_mdl-score-based-generative-modeling` biến hàm điểm thành một trường vận tốc, và trên đường đi bảo toàn phương sai thì nó biến hàm điểm thành đúng trường vận tốc mà khớp dòng sẽ học. Mỗi mẫu sinh tốn một lần tính trường cho mỗi tầng con của bộ giải, và câu hỏi đặt ra là phân bổ ngân sách số lần gọi đó sao cho khôn ngoan nhất. Chúng ta chạy một thí nghiệm trên trường chính xác không có sai số học để mọi sai số quan sát được hoàn toàn thuộc về bộ giải.

<!--en:cd2ad25d-->
Phương pháp Heun có bậc hai nhưng phải tính trường hai lần trong mỗi bước. Liệu nó có đáng giá gấp đôi số lần tính không? Ta xét ODE dòng xác suất dùng hàm điểm *chính xác* của phân phối hỗn hợp xuyên suốt chương – gồm hai thành phần đặt tại $\pm 2$ với phương sai $0.25$ – dưới lịch bảo toàn phương sai có $\beta(t)$ tăng tuyến tính từ $0.1$ lên $20$. Đoạn mã tích phân từ $t = 1$ về $t = 0$ bằng phương pháp Euler và phương pháp Heun (:numref:`sec_mdl-euler-runge-kutta`), rồi so sánh điểm cuối của $8{,}000$ điểm xuất phát với nghiệm chuẩn Heun chạy $800$ bước. Cả hai phương pháp được cấp cùng ngân sách từ $10$ đến $80$ lần tính trường (hàng NFE trong bảng in ra, viết tắt của số lần tính hàm), phân bổ trên hai loại lưới thời gian: lưới bước đều theo $t$ và lưới *bình phương* $t_k = (1 - k/K)^2$ với $k = 0, \ldots, K$ có bước co nhỏ dần khi tiến về đầu dữ liệu $t = 0$. Sai số của Heun giảm theo bình phương kích thước bước còn Euler chỉ giảm bậc nhất theo kích thước bước, nên khi ngân sách đủ lớn Heun chắc chắn phải thắng. Vậy mười lần tính đã đủ chưa?

<!--en:3df3dc47-->
Trên lưới đều, bậc hội tụ thể hiện rất rõ qua tốc độ giảm sai số: mỗi lần nhân đôi ngân sách giúp chia sai số của Euler đi khoảng hai lần và chia sai số của Heun đi một hệ số tăng dần từ khoảng ba tiến tới bốn. Thế nhưng ở cùng mức chi phí thấp, Heun lại thua tại $10$ lần tính (khoảng $0.08$ so với $0.04$ của Euler) cũng như tại $20$ lần tính (gần $0.03$ so với $0.02$), và chỉ dẫn trước kể từ mốc $40$ trở đi. Ngược lại, trên lưới bình phương, Heun thắng ở mọi mức ngân sách, và ngay tại $10$ lần tính sai số của nó chỉ khoảng $0.03$, thấp hơn Euler trên cả hai loại lưới. Riêng Euler lại diễn biến theo chiều ngược lại: chuyển sang lưới bình phương làm sai số của nó tăng hơn gấp đôi. Trên trường vận tốc này, khi ngân sách nhỏ, chính cách chọn lưới thời gian mới là yếu tố quyết định bộ giải nào thắng cuộc.

<!--en:9faa611e-->
Làm sao một phương pháp bậc nhất lại thắng được phương pháp bậc hai? Lý do là sai số tại điểm đích bằng tổng các sai số từng bước mang dấu, mà các sai số trái dấu có thể triệt tiêu lẫn nhau. Ô mã tiếp theo đo lường trực tiếp mức độ triệt tiêu ấy. Chương trình lấy sai số của bước thô thứ $k$ xuất phát từ một điểm nằm trên quỹ đạo chính xác, rồi nhân với độ nhạy của điểm cuối đối với một độ lệch tại thời điểm đó (đọc từ một quỹ đạo lân cận của dòng chính xác). Tích số $c_k$ chính là đóng góp bậc nhất của bước đó vào sai số điểm cuối. Chương trình in ra hai bảng: tỷ phần $|\sum_k c_k| / \sum_k |c_k|$ còn sống sót sau khi cộng gộp và tổng độ lớn $\sum_k |c_k|$ trước khi triệt tiêu, lấy trung bình trên các điểm khởi tạo. Dòng cuối cùng cho biết bao nhiêu phần chiều dài của mỗi quỹ đạo nằm trong khoảng từ $t = 1$ đến $t = 0.5$.

<!--en:8352b3bd-->
Tính đến mốc $t = 0.5$, các quỹ đạo mới đi được chưa đầy một phần mười tổng chiều dài quãng đường, bởi trong phần lớn khoảng thời gian ấy phân phối đã làm nhiễu nằm rất gần $\mathcal{N}(0, 1)$ nên hàm điểm gần như triệt tiêu trường trôi. Chia bước đều theo $t$ tiêu tốn mất một nửa ngân sách chỉ cho một phần mười quãng đường đó – và đây chính là lý do ta thử nghiệm lưới dồn dày từ đầu.

<!--en:76ee7482-->
Bảng tỷ phần sống sót giải thích hoàn hảo ưu thế bất ngờ của Euler. Trên lưới bước đều, chỉ khoảng một phần tám tổng sai số các bước của Euler còn tồn tại ở điểm cuối tại mọi mức ngân sách, so với hơn một nửa bên phía Heun. Trước khi triệt tiêu, sai số từng bước của Euler thực chất lớn hơn hẳn: tổng độ lớn ở bảng thứ hai của nó cao gấp hơn hai lần Heun ở mọi ngân sách. Giá như tỷ phần sống sót của Euler cũng cao như Heun thì Euler đã thua toàn diện ở mọi nơi. Lợi thế của nó hoàn toàn nhờ sự triệt tiêu dấu – một đặc tính tình cờ của trường cụ thể này trên lưới cụ thể này chứ không phải phẩm chất nội tại của phương pháp. Lưới bình phương xóa bỏ sự ưu ái ấy: trên đó khoảng một phần ba sai số bước của Euler còn sống sót, so với mức từ một phần tư đến hai phần năm của Heun.

<!--en:9d6a2105-->
Đáng ngạc nhiên là đó gần như là thay đổi duy nhất mà lưới bình phương tạo ra. Tổng sai số tuyệt đối hầu như chẳng mấy bận tâm tới việc đổi lưới. Với Heun ở $10$ lần tính, tổng độ lớn là $0.13$ trên lưới đều và $0.125$ trên lưới bình phương, và hai con số bám sát nhau trong phạm vi vài phần trăm ở mọi ngân sách. Tổng độ lớn của Euler thậm chí còn nhỏ hơn trên lưới bình phương – giảm khoảng một phần bảy ở $10$ lần tính và một phần mười ở $80$ lần tính – thế nhưng sai số điểm cuối của nó lại tăng hơn gấp đôi. Như vậy việc dồn dày bước về phía dữ liệu chỉ làm tổng độ lớn sai số từng bước giảm chút ít; điều nó thực sự làm thay đổi là tỷ lệ triệt tiêu dấu giữa các bước, theo hướng có lợi cho Heun và bất lợi cho Euler. Lưới bình phương cũng thô hơn vẻ bề ngoài: kích thước bước tại thời điểm $t$ xấp xỉ $2\sqrt{t}$ lần bước đều, tức chỉ ngắn hơn ở miền dưới $t = 1/4$ và dài hơn ở miền trên.

<!--en:6ab163b0-->
Các bộ lấy mẫu cho mô hình sinh ảnh cũng dồn dày các bước thời gian về phía dữ liệu, và tinh chỉnh mức độ dồn dày thông qua đo đạc thực nghiệm :cite:`Karras.Aittala.Aila.ea.2022` như mô tả trong :numref:`sec_diffusion-samplers`. Hai bảng số liệu của ta cho thấy vì sao bắt buộc phải đo đạc: mọi phép so sánh các bộ giải trên một lưới cố định thực chất đều là nhận định gắn liền với riêng lưới đó.

<!--en:b822572d-->
Hai câu hỏi vẫn còn để ngỏ. Chưa ai biết cách tìm phép ghép cặp tối ưu với chi phí rẻ trong không gian nhiều chiều; Reflow và ghép cặp lại trên từng batch mới chỉ tiến gần tới nó. Và câu hỏi mở đầu của toàn chương – một mô hình có thể lấy mẫu chỉ với ít đến bao nhiêu bước – vẫn phải trả lời bằng thử nghiệm cho từng trường mới: số lượng bước cùng vị trí đặt bước đều được tinh chỉnh thực nghiệm chứ chưa suy ra từ lý thuyết trọn vẹn. :numref:`chap_diffusion` sẽ tiếp tục cả hai câu hỏi này trên bài toán sinh ảnh.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:bf785e3e-->
Đường đi từ nhiễu về dữ liệu hoàn toàn có thể tự chọn trước. Trường vận tốc hiện thực hóa đường đi đó là kỳ vọng hậu nghiệm của vận tốc các quỹ đạo từng mẫu, nên khớp dòng có điều kiện huấn luyện nó bằng bình phương tối thiểu đi kèm ngưỡng sàn mất mát $C$ đo mức độ bất đồng giữa các quỹ đạo mẫu. Mọi mô hình trong mục này và mục trước đều huấn luyện theo cùng nguyên lý ấy: khớp kỳ vọng có điều kiện của một đại lượng từng mẫu đã biết dạng đóng, rồi sinh mẫu bằng một bộ giải vi phân. Trên đường đi Gauss, hàm điểm, nhiễu và vận tốc đều là các biến đổi affine của cùng một kỳ vọng hậu nghiệm nên một mạng duy nhất đọc được theo bất kỳ vai trò nào trong ba vai trò đó. Các quỹ đạo có điều kiện thẳng vẫn sinh ra dòng biên uốn cong tại mọi nơi các đoạn nối cắt nhau; phép Reflow ghép cặp lại nhiễu với chính các điểm đích của dòng, không làm tăng chi phí vận chuyển và giúp một bước Euler đạt chất lượng ngang ba mươi hai bước trên bài toán hai vầng trăng. Chi phí vận chuyển không thể xuống thấp hơn bình phương khoảng cách Wasserstein – tức động năng nhỏ nhất của mọi dòng nối hai đầu mút – và chuyển động thẳng đều chỉ chạm tới ngưỡng đó dưới phép ghép cặp tối ưu. Số bước mà một trường cần dùng còn phụ thuộc vào vị trí đặt bước trên trục thời gian, bởi lưới thời gian quyết định tỷ lệ triệt tiêu giữa các sai số bước. Trên trường chính xác của phân phối hỗn hợp xuyên suốt chương, phương pháp Heun thua Euler ở ngân sách dưới khoảng $40$ lần tính trên lưới đều nhưng thắng ở mọi ngân sách trên lưới dồn dày về đầu dữ liệu.

<!--en:2294243a-->
## Bài tập

<!--en:107a5b9d-->
1. **Nội suy ngẫu nhiên.** ● :citet:`Albergo.Boffi.VandenEijnden.2023` viết các đường đi của mục này và mục trước dưới dạng thống nhất $\mathbf{x}_t = a_t \mathbf{x}_0 + b_t \mathbf{x}_1 + c_t \mathbf{w}$, trong đó $(\mathbf{x}_0, \mathbf{x}_1)$ lấy mẫu từ một phép ghép cặp giữa $p_0$ và $p_1$, biến $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ độc lập với cả hai, còn các lịch hệ số trơn thỏa mãn $a_0 = b_1 = 1$ và $a_1 = b_0 = c_0 = c_1 = 0$. Khi $p_1$ là phân phối Gauss, đường đi khuếch tán và dòng chỉnh lưu ứng với trường hợp một phía $c \equiv 0$; số hạng tiềm ẩn $c_t \mathbf{w}$ phục vụ các đường đi hai phía nối giữa hai phân phối $p_0$ và $p_1$ tùy ý.
    1. Hãy chọn $\mathbf{z} = (\mathbf{x}_0, \mathbf{x}_1, \mathbf{w})$ trong công thức vận tốc biên :eqref:`eq_mdl-marginal-velocity`. Hãy chứng minh rằng vận tốc biên bằng $\mathbb{E}[\dot{a}_t \mathbf{x}_0 + \dot{b}_t \mathbf{x}_1 + \dot{c}_t \mathbf{w} \mid \mathbf{x}_t = \mathbf{x}]$, và viết hàm mất mát CFM tương ứng :eqref:`eq_mdl-cfm-loss`.
    1. Hãy chỉ ra các lịch hệ số khôi phục lại dòng chỉnh lưu :eqref:`eq_mdl-rf-path` và đường đi cosin có hệ số dữ liệu và nhiễu lần lượt là $\cos \tfrac{\pi t}{2}$ và $\sin \tfrac{\pi t}{2}$, cả hai đều ghép đầu mút độc lập với $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$.
    1. Với $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$, hai đầu mút độc lập và $c_t > 0$, hãy chứng minh rằng đường nội suy này có cùng vận tốc biên với đường nội suy đặt $c \equiv 0$ và thay $b_t$ bằng $\sqrt{b_t^2 + c_t^2}$.
    1. Khi $c_t > 0$, hãy chứng minh rằng $\nabla \log p_t(\mathbf{x}) = -\mathbb{E}[\mathbf{w} \mid \mathbf{x}_t = \mathbf{x}] / c_t$. Nhiễu nội tại ở quãng giữa đem lại lợi ích gì khi $p_1$ là một phân phối tùy ý chứ không phải phân phối Gauss?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-stochastic-interpolants`

<!--en:8dd8e4b1-->
1. **Quyết định chọn đỉnh muộn.** Xét ví dụ hai điểm với dữ liệu $\pm a$.
    1. Gán cho điểm $+a$ trọng số $w$ và cho điểm $-a$ trọng số $1 - w$. Hãy lặp lại phép suy diễn :eqref:`eq_mdl-two-point-velocity` và chứng minh rằng kỳ vọng hậu nghiệm trở thành $a \tanh\big((1 - t)\, a x/t^2 + \tfrac12 \log\tfrac{w}{1 - w}\big)$. Khi đó một bước Euler duy nhất từ $t = 1$ về $t = 0$ sẽ đáp xuống đâu?
    1. Với hai trọng số bằng nhau, hãy chứng minh rằng $\partial_x u_t(0) = \big(1 - (1 - t)\, a^2/t^2\big)/t$ và khi $t$ giảm dần, gốc tọa độ chuyển từ hút sang đẩy tại thời điểm $t^* = \tfrac12\big(\sqrt{a^4 + 4a^2} - a^2\big)$, bằng $2\sqrt{2} - 2 \approx 0.83$ khi $a = 2$. Giá trị $t^*$ biến đổi ra sao khi $a \to \infty$ và khi $a \to 0$? Hãy giải thích ý nghĩa của cả hai giới hạn đó.
    1. Hãy chứng minh rằng khi ở xa gốc tọa độ, hệ số góc $\partial_x u_t$ tiến về $1/t$, và một bước Euler đi từ $t = h$ về $t = 0$ sẽ đáp trúng $\pm a$ từ bất kỳ điểm nào mà hàm $\tanh$ đã bão hòa. Vậy vùng nào của dòng và khoảng thời gian nào gây trở ngại chính cho một bộ giải bước cố định?
    1. Ngưỡng sàn bằng $C = \mathbb{E}_t \mathbb{E}_x \textrm{Var}(x_0 \mid x_t)/t^2$ với $\textrm{Var}(x_0 \mid x_t = x) = a^2 \operatorname{sech}^2\big((1 - t)\, a x/t^2\big)$. Hãy chứng minh rằng $C \le a^2 + 1$. Sau đó hãy giải thích vì sao các thời điểm gần $t = 0$ đóng góp hầu như không đáng kể vào $C$ mặc dù vận tốc có điều kiện $(x - x_0)/t$ không bị chặn tại đó. Hãy sử dụng tính chất mật độ của $x_t$ gần điểm $0$ có bậc độ lớn $e^{-(1 - t)^2 a^2/2t^2}/t$.
   :exlabel:`ex_mdl-flow-matching-transport-late-decisions`

<!--en:f06f2ee0-->
1. **Động năng của các đường đi Gauss.**
    1. Hãy chứng minh rằng nếu $p_t = \mathcal{N}(0, s_t^2)$ trong không gian một chiều thì trường vận tốc $u_t(x) = (\dot{s}_t/s_t)\, x$ thỏa mãn phương trình liên tục và có động năng bằng $\int_0^1 \dot{s}_t^2\, dt$. Vì sao một đám mây Gauss không cần tới trường vận tốc nào khác?
    1. Với dữ liệu $\mathcal{N}(0, 4)$ và nhiễu $\mathcal{N}(0, 1)$, hãy viết biểu thức $s_t$ cho ba dòng trong ô mã trước đó: dòng thẳng của phép ghép cặp sắp xếp thứ tự, dòng biên của các đoạn thẳng ghép độc lập và đường đi cosin. Hãy chứng minh rằng hai động năng đầu tiên lần lượt bằng đúng $1$ và $5 - \pi$.
    1. Hãy lặp lại phép ghép cặp độc lập cho dữ liệu $\mathcal{N}(0, 1)$. Hãy chỉ ra rằng dòng biên tương ứng có động năng bằng $2 - \pi/2 \approx 0.43$ mặc dù $W_2^2 = 0$. Phép ghép cặp nào không tốn chút động năng nào, và dòng tương ứng của nó là gì?
   :exlabel:`ex_mdl-flow-matching-transport-kinetic-energy`

<!--en:0f77541c-->
1. [code] **Một vòng Reflow trên bài toán hai điểm.** Xét dữ liệu $\pm a$, nhiễu $\mathcal{N}(0, 1)$, phép ghép cặp độc lập cùng dòng vận tốc biên :eqref:`eq_mdl-two-point-velocity` của ví dụ hai điểm.
    1. Sử dụng mệnh đề bảo toàn thứ tự trong :numref:`subsec_mdl-flow-order` cùng tính đối xứng, hãy chứng minh rằng ánh xạ dòng đi từ $t = 1$ về $t = 0$ là $\epsilon \mapsto a \operatorname{sign}(\epsilon)$, nhờ đó một vòng Reflow tạo ra đúng phép ghép cặp sắp xếp thứ tự.
    1. Hãy chứng minh rằng chi phí của phép ghép cặp mới bằng $a^2 - 2a\sqrt{2/\pi} + 1$, xấp xỉ $1.81$ khi $a = 2$, so với $a^2 + 1 = 5$ của ghép cặp độc lập, và giải thích vì sao chi phí này đúng bằng $W_2^2$.
    1. Hãy chỉ ra rằng các đoạn nối sau Reflow $(1 - t)\, a \operatorname{sign}(\epsilon) + t\, \epsilon$ không bao giờ cắt nhau, nên ngưỡng sàn ở vòng thứ hai bằng $C = 0$, đồng thời viết tường minh trường vận tốc của vòng hai. Một bước Euler trên trường này có chính xác tuyệt đối không?
    1. Hãy tích phân trường dạng đóng bằng RK4 xuất phát từ $20{,}000$ mẫu Gauss tại $t = 1$ lùi xuống $t = 10^{-3}$ (hệ số góc của trường tăng cỡ $1/t$ nên dừng ngay trước $0$), rồi kiểm tra các điểm đích và chi phí vận chuyển.
    1. Ngưỡng sàn của phép ghép cặp độc lập là $C \approx 2.03$ khi $a = 2$. Hãy tính giá trị này bằng cầu phương số từ công thức ở ý (d) của bài tập :exref:`ex_mdl-flow-matching-transport-late-decisions`, và tìm mốc thời gian mà phía trên nó tích tụ tới $99\%$ tổng ngưỡng sàn. Hãy kiểm tra cận $\mathbb{E}\|\mathbf{Z}_1 - \mathbf{Z}_0\|^2 \le \mathbb{E}\|\mathbf{X}_1 - \mathbf{X}_0\|^2 - C$ của mệnh đề Reflow. Độ chùng của bất đẳng thức ở đây lớn bao nhiêu?
   :exlabel:`ex_mdl-flow-matching-transport-reflow-two-points`

<!--en:cd1a4b95-->
1. [code] **Ghép cặp vận chuyển tối ưu trên minibatch.** Hãy thay `independent_pairs` bằng một bộ lấy mẫu rút từng batch theo khối gồm $256$ điểm nhiễu và $256$ điểm dữ liệu, ghép cặp lại từng khối theo phép gán có tổng bình phương khoảng cách nhỏ nhất (`scipy.optimize.linear_sum_assignment` trên ma trận chi phí kích thước $256 \times 256$), rồi huấn luyện bằng `train_rf`.
    1. Hãy báo cáo mặt bằng mất mát hội tụ, bình phương khoảng cách năng lượng tại $1$, $2$, $8$ và $32$ bước, cùng bình phương độ dài cặp trung bình trước và sau khi ghép lại. Hãy so sánh với phép ghép cặp độc lập và với Reflow.
    1. Hãy chứng minh rằng điểm nhiễu sau khi ghép lại trên khối vẫn tuân theo phân phối chuẩn tắc Gauss và điểm dữ liệu sau khi ghép lại vẫn tuân theo phân phối dữ liệu, nên trường vận tốc biên tương ứng vẫn vận chuyển đúng $p_1$ về $p_0$.
    1. Hãy giải thích vì sao phép ghép cặp trên từng batch chưa phải là phép ghép cặp tối ưu toàn cục giữa hai phân phối, và điều gì xảy ra khi kích thước khối tăng dần. Trong hai phương pháp ghép cặp lại, phương pháp nào cần có mô hình huấn luyện trước và phương pháp nào gánh theo sai số của mô hình đó?
   :exlabel:`ex_mdl-flow-matching-transport-minibatch-ot`

<!--en:0d3460ff-->
1. **Tính ổn định điều kiện của các mục tiêu dự đoán.** Xét đường đi Gauss :eqref:`eq_mdl-gaussian-path` với dữ liệu một chiều $x_0 \sim \mathcal{N}(0, 1)$ trên đường đi cosin.
    1. Hãy tính theo hàm của $t$ phương sai của các mục tiêu huấn luyện lấy mẫu trong :numref:`tab_mdl-score-noise-velocity`: hàm điểm có điều kiện $-\epsilon/\sigma_t$, nhiễu $\epsilon$, điểm sạch $x_0$, vận tốc $\dot{\alpha}_t x_0 + \dot{\sigma}_t \epsilon$ và đích dự đoán $\mathbf{v}$ là $\alpha_t \epsilon - \sigma_t x_0$. Những mục tiêu nào bùng nổ ra vô cùng, và bùng nổ ở đầu mút nào của đường đi?
    1. Giả sử một mạng huấn luyện dự đoán nhiễu trả về $\hat{\epsilon}$ với sai số $\delta$. Hãy chứng minh rằng điểm sạch suy ra $(x - \sigma_t \hat{\epsilon})/\alpha_t$ mang sai số $\sigma_t \delta/\alpha_t$, còn nhiễu suy ra từ dự đoán điểm sạch có sai số $\delta$ sẽ mang sai số $\alpha_t \delta/\sigma_t$. Mỗi sai số bị khuếch đại mạnh ở đầu mút nào của đường đi?
    1. Hãy chỉ ra rằng trên đường đi cosin, đích vận tốc bằng $\pi/2$ lần đích $\mathbf{v}$, nên dự đoán $\mathbf{v}$ thực chất là dự đoán vận tốc, và vận tốc suy ra từ dự đoán nhiễu mang sai số $\pi\delta/(2\alpha_t)$. Những cách tham số hóa nào giữ được sai số bị chặn ở cả hai đầu mút?
    1. Các công thức quy đổi trong :numref:`tab_mdl-score-noise-velocity` đúng cho mọi phân phối dữ liệu. Hãy kiểm tra bằng số :eqref:`eq_mdl-score-velocity` trên hỗn hợp $\tfrac12 \mathcal{N}(-2, 0.25) + \tfrac12 \mathcal{N}(2, 0.25)$ dọc theo đường đi cosin tại $t = 0.4$. Trên một lưới điểm $x$, hãy tính vận tốc biên một lần theo kỳ vọng hậu nghiệm của $\dot{\alpha}_t x_0 + \dot{\sigma}_t \epsilon$ có đánh trọng số từng thành phần bằng xác suất hậu nghiệm tương ứng, và một lần quy đổi từ hàm điểm của hỗn hợp đã làm nhiễu. Hai kết quả phải trùng nhau tới ngưỡng sai số làm tròn. Khi trọng số hỗn hợp đổi thành $0.8$ và $0.2$, những đại lượng số nào trong phép tính thay đổi và những đại lượng nào giữ nguyên?
   :exlabel:`ex_mdl-flow-matching-transport-target-conditioning`

<!--en:9d04625d-->
1. **Reflow bảo toàn phân phối biên nhưng có thể kẹt tại điểm dừng.**
    1. Hãy chứng minh chi tiết ý (i) của mệnh đề Reflow cho đường đi thẳng có các phân phối có điều kiện là khối lượng điểm. Với hàm thử trơn $\varphi$ có giá compact, hãy chứng minh rằng $\frac{d}{dt}\mathbb{E}\,\varphi(\mathbf{X}_t) = \mathbb{E}\big[\nabla\varphi(\mathbf{X}_t) \cdot \mathbf{u}_t(\mathbf{X}_t)\big]$, tức phương trình liên tục ở dạng yếu. Tính chất tháp của kỳ vọng có điều kiện được dùng ở đâu, và giả thiết Lipschitz được dùng ở đâu?
    1. Gọi $\pi_k$ là phép ghép cặp sau $k$ vòng Reflow. Hãy chứng minh rằng $\mathbb{E}_{\pi_k}\|\mathbf{x}_1 - \mathbf{x}_0\|^2$ là dãy không tăng và bị chặn dưới bởi $W_2^2$, do đó hội tụ.
    1. Hãy chứng minh rằng nếu một vòng Reflow không làm thay đổi phân phối cặp, tức $\pi_{k+1} = \pi_k$, thì ngưỡng sàn $C = 0$ đối với $\pi_k$. Hãy xác định điểm bất động này trong không gian một chiều.
    1. Trong không gian hai chiều, hãy ghép mỗi điểm $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ với $\mathbf{R}\mathbf{x}_0$, trong đó $\mathbf{R}$ là phép quay một phần tư vòng. Hãy chỉ ra rằng các đoạn nối $\big((1 - t)\mathbf{I} + t\mathbf{R}\big)\mathbf{x}_0$ không bao giờ cắt nhau (ma trận hệ số khả nghịch với mọi $t$ vì có các trị riêng $(1 - t) \pm \mathrm{i}\, t$), nên $C = 0$ và phép Reflow không thay đổi được gì dù chi phí bằng $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$ so với $W_2^2 = 0$. Với những ma trận $\mathbf{A}$ nào thì ánh xạ tuyến tính $\mathbf{x} \mapsto \mathbf{A}\mathbf{x}$ là gradient của một hàm lồi, và do đó lập thành phép ghép cặp tối ưu giữa $\mathcal{N}(\mathbf{0}, \mathbf{I})$ với ảnh của nó?
   :exlabel:`ex_mdl-flow-matching-transport-reflow-fixed-points`

<!--en:c6fa5d85-->
1. [code] **Bộ lấy mẫu ngẫu nhiên cho mô hình khớp dòng.** ●
    1. Trên đường đi thẳng $\alpha_t = 1 - t$, $\sigma_t = t$, hãy giải ngược :eqref:`eq_mdl-score-velocity` để thu được $\nabla \log p_t(\mathbf{x}) = -\big(\mathbf{x} + (1 - t)\, \mathbf{u}_t(\mathbf{x})\big)/t$.
    1. Hãy chứng minh rằng với mọi $g \ge 0$, phương trình SDE $d\mathbf{X} = \big[\mathbf{u}_t(\mathbf{X}) - \tfrac12 g^2 \nabla \log p_t(\mathbf{X})\big] dt + g\, d\bar{\mathbf{W}}$ khi tích phân từ $t = 1$ lùi về $t = 0$ cùng chuyển động Brown ngược thời gian $\bar{\mathbf{W}}$ sẽ có đúng các phân phối biên $p_t$. Hãy đổi biến $\tau = 1 - t$, viết phương trình Fokker–Planck theo $\tau$ và sử dụng đồng nhất thức $\nabla \cdot (p \nabla \log p) = \Delta p$. Vì sao số hạng hàm điểm tại đây lại mang dấu trừ? Như vậy một trường vận tốc đã huấn luyện xác định cả một họ bộ lấy mẫu ngẫu nhiên.
    1. Hãy lập trình bộ lấy mẫu này bằng phương pháp Euler–Maruyama cho trường hai vầng trăng đã huấn luyện, với $g \in \{0, \tfrac12, 1\}$ và $K \in \{8, 32, 128\}$ bước. Chỉ tính hàm điểm tại các mốc $t = 1, 1 - 1/K, \ldots, 1/K$ vì hàm điểm suy biến tại $t = 0$, và hãy báo cáo bình phương khoảng cách năng lượng của từng cấu hình chạy. Giá trị $g$ nào cần ít bước nhất để đạt một mức chất lượng cho trước, và việc bơm thêm nhiễu có giúp ích tại $K = 8$ không?
    1. Hãy lặp lại thí nghiệm cho trường sau Reflow. Dựa vào độ thẳng của các quỹ đạo, hãy giải thích vì sao không một mẫu ngẫu nhiên một bước nào có thể sánh ngang mẫu tất định một bước của trường đó.
   :exlabel:`ex_mdl-flow-matching-transport-stochastic-sampler`

<!--en:8d978bc2-->
[Thảo luận](https://d2l.discourse.group/t/36869)

<!--en:de8e941a-->
Khớp dòng, dòng chỉnh lưu và vận chuyển tối ưu<br>**đường đi xác suất · khớp dòng có điều kiện · từ điển hàm điểm–vận tốc · Reflow · vận chuyển tối ưu Wasserstein**

<!--en:b6ff0af8-->
::: {.slide title="Vì sao bộ lấy mẫu khuếch tán cần nhiều bước đến vậy?"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:4e7e144b-->
- **Quỹ đạo khuếch tán bị cong:** Các quỹ đạo ODE dòng xác suất thừa hưởng từ quá trình làm nhiễu OU / VP-SDE uốn cong theo thời gian. Trên phân phối hỗn hợp của mục này, hơn $90\%$ chiều dài quãng đường diễn ra ở miền $t = 0.5$ trở xuống, buộc bộ giải phải dùng 20–50 bước để bám theo.

<!--en:d758b261-->
- **Lý tưởng chuyển động thẳng đều:** Nếu các hạt đi dọc theo $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\mathbf{x}_1$ mà không cắt nhau ($\dot{\mathbf{x}}_t = \mathbf{x}_1 - \mathbf{x}_0$), chỉ **một** bước Euler duy nhất ($h = 1$) đã chính xác $100\%$.

<!--en:30fadf6b-->
- **Mô thức khớp dòng:** Ấn định trực tiếp $p_t$ rồi hồi quy $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ vào vận tốc trên từng mẫu bằng bình phương tối thiểu.

<!--en:b1b57b59-->
::: {.slide title="Quy ước thời gian: dữ liệu tại t = 0 và nhiễu tại t = 1"}

<!--en:50236848-->
[Đồng hồ thống nhất toàn chương]{.kicker}

<!--en:ccf7df02-->
Để so sánh khuếch tán dựa trên hàm điểm (§{sec_mdl-score-matching-diffusion-flow}) và khớp dòng (§{sec_mdl-flow-matching-transport}) trên cùng một hệ quy chiếu, cuốn sách giữ **một đồng hồ chung** xuyên suốt: dữ liệu $\mathbf{x}_0 \sim p_0$ đặt tại $t = 0$, còn nhiễu chuẩn tắc Gauss $\mathbf{x}_1 = \boldsymbol{\epsilon} \sim p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ đặt tại $t = 1$.

<!--en:230e31fe-->
- **Lấy mẫu tích phân từ $t = 1$ lùi về $t = 0$:** Trường vận tốc $\mathbf{u}_t(\mathbf{x})$ chỉ theo chiều làm nhiễu thuận ($t: 0 \to 1$), nên mỗi bước Euler sinh mẫu trừ đi một lượng $\Delta t\,\mathbf{u}_t(\mathbf{x})$.

<!--en:ea5879c0-->
- **Chuyển đổi công thức từ các bài báo khớp dòng:** Các tài liệu đặt nhiễu tại $t = 0$ và dữ liệu tại $t = 1$ chuyển sang quy ước tại đây bằng cách thay $t \mapsto 1 - t$, hoán đổi $(\mathbf{x}_0, \mathbf{x}_1)$ và đảo dấu vận tốc $\mathbf{u} \mapsto -\mathbf{u}$.

<!--en:46f0cd6c-->
::: {.slide title="Đường đi xác suất và trường vận tốc biên"}

<!--en:49a0efea-->
[Công thức hóa khớp dòng]{.kicker}

<!--en:ead67c6c-->
Một trường vận tốc $\mathbf{u}_t: \mathbb{R}^d \to \mathbb{R}^d$ **hiện thực hóa** đường đi xác suất $(p_t)_{t \in [0, 1]}$ nối giữa $p_0$ và $p_1$ nếu cặp này thỏa mãn phương trình liên tục $\partial_t p_t + \nabla \cdot (p_t\,\mathbf{u}_t) = 0$. Làm thế nào ta xây dựng được $(p_t, \mathbf{u}_t)$ khi chỉ biết $p_0$ thông qua các mẫu dữ liệu?

<!--en:483186a9-->
- **Lắp ghép $p_t$ từ các đốm mật độ có điều kiện:** Gọi $\mathbf{z} \sim q$ là biến điều kiện (một điểm dữ liệu sạch $\mathbf{x}_0$ hoặc một cặp ghép $(\mathbf{x}_0, \mathbf{x}_1)$), rồi chọn mật độ có điều kiện dễ tính $p_t(\mathbf{x} \mid \mathbf{z})$ đi kèm vận tốc đã biết $\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$ thỏa mãn $\partial_t p_t(\mathbf{x} \mid \mathbf{z}) = -\nabla\cdot\big(p_t(\mathbf{x} \mid \mathbf{z})\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\big)$.

<!--en:d5ed02ce-->
- **Mệnh đề (vận tốc biên là kỳ vọng hậu nghiệm):** Mật độ hỗn hợp $p_t(\mathbf{x}) = \int p_t(\mathbf{x} \mid \mathbf{z})q(\mathbf{z})\,d\mathbf{z}$ thỏa mãn phương trình liên tục $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$ với **vận tốc biên**:
  $$\mathbf{u}_t(\mathbf{x}) = \mathbb{E}\!\left[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \,\middle|\, \mathbf{x}_t = \mathbf{x}\right] = \int \mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\,\frac{p_t(\mathbf{x} \mid \mathbf{z})\,q(\mathbf{z})}{p_t(\mathbf{x})}\,d\mathbf{z}$$

<!--en:2b3c177e-->
- **Chứng minh một dòng:** Lấy đạo hàm dưới dấu tích phân cho $\partial_t p_t(\mathbf{x}) = -\nabla\cdot\int p_t(\mathbf{x} \mid \mathbf{z})\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})q(\mathbf{z})\,d\mathbf{z} = -\nabla\cdot\big(p_t(\mathbf{x})\mathbf{u}_t(\mathbf{x})\big)$.

<!--en:c630b1e8-->
::: {.slide title="Định lý khớp dòng có điều kiện (CFM)"}

<!--en:43edd1f9-->
[Huấn luyện không cần mô phỏng]{.kicker}

<!--en:4b266ef8-->
Vì vận tốc biên là kỳ vọng hậu nghiệm $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t = \mathbf{x}]$, bổ đề hồi quy đồng nhất hàm mục tiêu biên và hàm mục tiêu có điều kiện sai khác một hằng số ngưỡng sàn $C$:

<!--en:8576d6b7-->
- **Ngưỡng sàn phương sai giao cắt $C$:** Đại lượng $C = \mathbb{E}[\operatorname{Var}(\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t)]$ triệt tiêu ($C = 0$) khi và chỉ khi các quỹ đạo mẫu khác nhau không bao giờ cắt nhau.

<!--en:09cb8b65-->
::: {.slide title="Từ điển hàm điểm–vận tốc trên đường đi Gauss"}

<!--en:42c84e26-->
[Thống nhất khuếch tán và khớp dòng]{.kicker}

<!--en:e794630f-->
Trên mọi đường đi Gauss $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol{\epsilon}$, hàm điểm $\mathbf{s}$, nhiễu $\hat{\boldsymbol{\epsilon}}$, điểm sạch $\hat{\mathbf{x}}_0$ và vận tốc $\mathbf{u}_t$ đều quy đổi được sang nhau qua các phép biến đổi affine:

<!--en:deb85976-->
- **Một kỳ vọng hậu nghiệm duy nhất:** Học $\mathbf{s}_{\boldsymbol{\theta}}$, $\hat{\boldsymbol{\epsilon}} = -\sigma_t\mathbf{s}$, $\hat{\mathbf{x}}_0 = (\mathbf{x} + \sigma_t^2\mathbf{s})/\alpha_t$ hay $\mathbf{u}_{\boldsymbol{\theta}}$ thực chất đều huấn luyện cùng một kỳ vọng có điều kiện nền tảng.

<!--en:06c1d693-->
::: {.slide title="Ví dụ giải tích dạng đóng: hai điểm dữ liệu tại ±2"}

<!--en:9dc306cb-->
[Khớp dòng giải tích]{.kicker}

<!--en:fc682c88-->
Xét hai điểm dữ liệu $x_0 \in \{-a, +a\}$ ($a = 2$, mỗi điểm có xác suất $\frac{1}{2}$) ghép cặp **độc lập** với nhiễu $\epsilon \sim \mathcal{N}(0, 1)$ dọc theo đường thẳng $x_t = (1 - t)x_0 + t\epsilon$ ($\dot{x}_t = \epsilon - x_0 = \frac{x_t - x_0}{t}$):

<!--en:c37df62b-->
- **Vận tốc biên chính xác:** Theo quy tắc Bayes, $\mathbb{E}[x_0 \mid x_t = x] = a\tanh\!\big(\frac{(1-t)ax}{t^2}\big)$, suy ra:
  $$u_t(x) = \frac{x - a\tanh\!\big(\frac{(1-t)ax}{t^2}\big)}{t}$$

<!--en:7442a4e5-->
- **Quyết định chọn đỉnh muộn ($t^* = 2\sqrt{2} - 2 \approx 0.83$):** Hệ số góc tại gốc tọa độ là $\partial_x u_t(0) = \frac{1}{t}\big(1 - \frac{(1-t)a^2}{t^2}\big)$. Từ $t = 1$ lùi xuống tới $t^* = 0.83$, điều kiện $\partial_x u_t(0) > 0$ kéo các hạt *vào phía* $x = 0$; chỉ khi xuống dưới $t^* = 0.83$, gốc tọa độ mới đẩy các hạt tách về $\pm 2$.

<!--en:974f7053-->
::: {.slide title="Vì sao một bước Euler gom mọi cặp độc lập về 0"}

<!--en:b1785a1c-->
[Suy sụp sau 1 bước]{.kicker}

<!--en:a6025d39-->
Tại $t = 1$, một mẫu nhiễu $\mathbf{x}_1 = \boldsymbol{\epsilon}$ không mang chút thông tin nào về điểm dữ liệu $\mathbf{x}_0$ được lấy mẫu độc lập với nó, nên $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_1 = \mathbf{x}] = \mathbb{E}[\mathbf{x}_0]$ và $\mathbf{u}_1(\mathbf{x}) = \mathbf{x} - \mathbb{E}[\mathbf{x}_0]$. Do đó, một bước Euler duy nhất độ dài $1$ đi từ $t = 1$ về $t = 0$ ánh xạ **mọi** mẫu vào đúng trung bình dữ liệu $\mathbf{x} - \mathbf{u}_1(\mathbf{x}) = \mathbb{E}[\mathbf{x}_0] = \mathbf{0}$:

<!--en:ac4adb7a-->
::: {.slide title="Dòng chỉnh lưu: những đoạn thẳng giao cắt nhau"}

<!--en:3d6d655b-->
[Vì sao dòng biên bị uốn cong]{.kicker}

<!--en:6b62505a-->
**Dòng chỉnh lưu** ghép cặp $\mathbf{x}_0 \sim p_0$ và $\boldsymbol{\epsilon} \sim p_1$ dọc theo các đoạn thẳng chuyển động đều $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol{\epsilon}$, rồi huấn luyện $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$ bằng bình phương tối thiểu khớp với hiệu số không đổi $\boldsymbol{\epsilon} - \mathbf{x}_0$:

<!--en:96f0d904-->
- **Đoạn thẳng cắt nhau so với dòng ODE không cắt nhau:** Khi hai đoạn thẳng $(\mathbf{x}_0, \boldsymbol{\epsilon})$ và $(\mathbf{x}_0', \boldsymbol{\epsilon}')$ cắt nhau tại $(\mathbf{x}, t)$, chúng đòi hỏi hai vận tốc khác nhau tại cùng điểm đó.

<!--en:fc2ebf4f-->
- **Phép lấy trung bình sinh ra độ cong:** Trường vận tốc biên $\mathbf{u}_t(\mathbf{x})$ lấy trung bình các vận tốc giao cắt. Vì một ODE Lipschitz chỉ có duy nhất một quỹ đạo đi qua mỗi điểm, các quỹ đạo tích phân không thể cắt nhau mà **uốn cong tách xa nhau** và hoán đổi điểm đích.

<!--en:3cc041e9-->
::: {.slide title="Bài toán chuẩn hai vầng trăng và bình phương khoảng cách năng lượng"}

<!--en:8c0c25b7-->
[Đánh giá chất lượng mẫu 2D]{.kicker}

<!--en:48748b9e-->
Để kiểm chuẩn khớp dòng trong $\mathbb{R}^2$, ta chuẩn hóa $8{,}192$ điểm huấn luyện từ phân phối hai vầng trăng khuyết và đo khoảng cách phân phối tới $2{,}048$ điểm kiểm định tách riêng bằng **bình phương khoảng cách năng lượng**:

<!--en:4d073528-->
- **Hiệu chuẩn thước đo:** Hai tập mẫu độc lập cỡ $2{,}048$ rút từ phân phối dữ liệu thực đạt điểm chỉ cách số không vài phần nghìn, trong khi gom toàn bộ mẫu về trung bình dữ liệu $\mathbf{0}$ (kết quả của 1 bước Euler trên trường độc lập chính xác) nhận điểm $\approx 0.9$.

<!--en:40f3d9ed-->
::: {.slide title="Dự đoán ngưỡng sàn mất mát CFM trước khi huấn luyện"}

<!--en:59d9b795-->
[Ngưỡng sàn phương sai giao cắt]{.kicker}

<!--en:87bead3e-->
Trước khi huấn luyện bất kỳ mạng nơ-ron nào, ta có thể tính trước ngưỡng sàn mất mát CFM bất khả quy $C = \frac{1}{2}\mathbb{E}_{t, \mathbf{x}_t}\big[\operatorname{Var}(\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \mathbf{x}_t)\big]$ trên mỗi tọa độ bằng cách lấy trung bình phương sai hậu nghiệm của $\mathbf{x}_0$ trên $8{,}192$ điểm huấn luyện:

<!--en:9116056d-->
- **Gần 70% tổng phương sai mục tiêu là ngưỡng sàn:** Vì các đoạn thẳng ghép độc lập cắt nhau dày đặc giữa hai vầng trăng và $\mathcal{N}(\mathbf{0}, \mathbf{I})$, tới $C \approx 1.37$ trong tổng mômen bậc hai $2.00$ trên mỗi tọa độ là độ bất đồng giao cắt không thể triệt tiêu.

<!--en:c6f89555-->
::: {.slide title="Huấn luyện dòng chỉnh lưu trên các cặp độc lập"}

<!--en:7767e746-->
[Chạm mặt bằng ngưỡng sàn giao cắt]{.kicker}

<!--en:e8475b34-->
Huấn luyện mạng MLP `tanh` có 2 tầng ẩn (256 đơn vị mỗi tầng) bằng Adam kèm lịch giảm tốc độ học cosin qua $10{,}000$ minibatch gồm $2{,}048$ cặp độc lập $(\mathbf{x}_0, \boldsymbol{\epsilon})$:

<!--en:bb537e50-->
- **Vì sao mất mát bằng $1.4$ là kết quả khớp tốt:** Theo định lý CFM, $\mathcal{L}_{\text{CFM}}(\boldsymbol{\theta}) = \mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) + C$. Mức mất mát cuối $\approx 1.40$ của mạng chỉ nằm cao hơn ngưỡng sàn quần thể $C \approx 1.37$ vài phần trăm, nghĩa là sai số trường thực sự $\mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) \approx 0.03$ trên mỗi tọa độ.

<!--en:12e273c9-->
::: {.slide title="Chất lượng lấy mẫu theo số bước Euler trên hai vầng trăng"}

<!--en:86481fc6-->
[Sai số rời rạc hóa so với sai số trường]{.kicker}

<!--en:69b78d3c-->
Tích phân ngược trường vận tốc đã huấn luyện $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ từ $t = 1$ về $t = 0$ trên $2{,}048$ điểm nhiễu qua các số bước Euler $K \in \{1, 2, 4, 8, 16, 32, 64\}$:

<!--en:8d70307b-->
- **Suy sụp sau 1 bước ($K = 1$, $\mathcal{E}^2 \approx 0.7$):** Phản ánh đúng hiện tượng suy sụp lý thuyết về trung bình dữ liệu $\mathbf{0}$.

<!--en:03452278-->
- **Chi phí do độ cong ($K = 16\text{–}32$, $\mathcal{E}^2 \le 0.01$):** Bám theo các quỹ đạo cong do phép ghép cặp độc lập gây ra đòi hỏi 16–32 lần tính mạng cho mỗi mẫu.

<!--en:eccfed89-->
::: {.slide title="Trực quan hóa 1, 2, 8 và 32 bước Euler trên hai vầng trăng"}

<!--en:f84d987b-->
[Sai số bộ giải so với sai số mạng]{.kicker}

<!--en:8bc0d1c0-->
Vẽ đám mây điểm sinh ra qua các mức số bước giúp tách biệt rõ sai số rời rạc hóa của bộ giải với sai số xấp xỉ của mạng:

<!--en:370ccd58-->
Tăng số bước từ $K = 1$ lên $K = 8$ mở dần đốm tròn quanh tâm thành hai hình lưỡi liềm, và $K = 32$ dọn sạch phần lớn các điểm vương vãi giữa chúng (khử bỏ sai số cắt cụt Euler). Phần lưỡi liềm hơi dày hơn đôi chút cùng vài điểm lẻ còn sót tại $K = 32$ không biến mất dù tăng thêm bước: chúng bắt nguồn từ phần mất mát hồi quy dư $\approx 0.03$ phía trên ngưỡng sàn $C$.

<!--en:bae04127-->
::: {.slide title="Reflow: làm thẳng dòng bằng cách ghép cặp lại từ mô hình"}

<!--en:8bda1188-->
[Ghép cặp lại cho dòng chỉnh lưu]{.kicker}

<!--en:1788e907-->
**Reflow** tích phân ODE đã huấn luyện từ nhiễu $\mathbf{Z}_1 = \mathbf{X}_1 \sim p_1$ về $t = 0$ để thu các cặp tất định $(\mathbf{Z}_0, \mathbf{Z}_1)$ rồi huấn luyện lại trên các dây cung thẳng nối chúng:

<!--en:8763b38d-->
- **Bảo toàn phân phối biên và giảm chi phí:** Áp dụng bất đẳng thức Jensen theo thời gian và trên phân phối hậu nghiệm $\mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t]$ bảo đảm làm giảm chi phí vận chuyển lồi và triệt tiêu hiện tượng cắt nhau ($C \to 0$).

<!--en:4e998bd2-->
::: {.slide title="Một vòng Reflow kéo mất mát từ 1.4 xuống dưới 0.001"}

<!--en:c2b6acda-->
[Triệt tiêu giao cắt giữa các đoạn nối]{.kicker}

<!--en:2bd0eb15-->
Sinh $8{,}192$ cặp ghép $(\hat{\mathbf{x}}_0(\boldsymbol{\epsilon}), \boldsymbol{\epsilon})$ bằng cách tích phân mạng đầu tiên qua $32$ bước Euler rồi huấn luyện lại đúng kiến trúc đó trên các cặp đầu mút mới:

<!--en:2aa9d14e-->
- **Ngưỡng sàn giao cắt biến mất:** Vì các quỹ đạo của dòng ODE tất định không bao giờ cắt nhau, các dây cung thẳng nối $\boldsymbol{\epsilon}$ với $\hat{\mathbf{x}}_0(\boldsymbol{\epsilon})$ hầu như không cắt nhau trong không–thời gian, kéo ngưỡng sàn mất mát huấn luyện từ $1.37$ sập xuống dưới $0.001$.

<!--en:9ba6ce66-->
::: {.slide title="Sau một vòng Reflow, 1 bước đạt chất lượng ngang 32 bước"}

<!--en:b060e29e-->
[Đo lường Reflow trên bài toán hai vầng trăng]{.kicker}

<!--en:1e5e5c14-->
So sánh mạng gốc và mạng sau Reflow qua $K \in \{1, 2, 32\}$ bước Euler cùng chi phí độ dời của các cặp:

<!--en:1bb33926-->
- **Tăng tốc 32x khi suy luận:** Chỉ **một bước Euler duy nhất** của mạng sau Reflow đã đạt bình phương khoảng cách năng lượng ($\le 0.002$, chạm ngưỡng phân giải thước đo) ngang bằng $32$ bước của mô hình gốc, đồng thời bình phương độ dài cặp trung bình giảm khoảng $13\times$ ($\approx 4.0 \to \approx 0.3$, thấp hơn xa cận lý thuyết $4.00 - 2.75 = 1.25$).

<!--en:d7a8fb2c-->
::: {.slide title="Đo độ thẳng quỹ đạo qua độ lệch khỏi dây cung"}

<!--en:3db9fce9-->
[Nắn thẳng hình học]{.kicker}

<!--en:fb969edc-->
Các quỹ đạo ODE $32$ bước đi lệch bao xa khỏi đoạn thẳng (dây cung) nối trực tiếp điểm nhiễu xuất phát $\mathbf{Z}_1$ với điểm đích sinh ra $\mathbf{Z}_0$?

<!--en:7afeeb92-->
- **Quỹ đạo thẳng hơn khoảng 50x:** Quỹ đạo gốc uốn cong vào phía gốc tọa độ $\mathbf{0}$ rồi mới ngoặt ra hai vầng trăng (độ lệch dây cung trung bình $0.25$), trong khi quỹ đạo sau Reflow đi dọc theo đường gần như thẳng tắp (độ lệch dây cung trung bình $\approx 0.005$).

<!--en:cd92c348-->
::: {.slide title="Vận chuyển tối ưu, khoảng cách Wasserstein và phép quay"}

<!--en:a240bc11-->
[Ghép cặp tĩnh so với dòng động lực]{.kicker}

<!--en:c50b132c-->
Một **phép ghép cặp** $\pi \in \Pi(p_0, p_1)$ là phân phối đồng thời nhận $p_0$ và $p_1$ làm hai phân phối biên, còn bình phương **khoảng cách 2-Wasserstein** là bình phương độ dời trung bình nhỏ nhất trên mọi phép ghép cặp:

<!--en:af709b4f-->
- **Sắp xếp đơn điệu 1D so với vòng xoay phần tư vòng 2D:** Trong không gian 1D, tính không cắt nhau và bảo toàn thứ tự là đủ để đạt tối ưu ($W_2^2(\mathcal{N}(0, 1), \mathcal{N}(m, s^2)) = m^2 + (s - 1)^2 = 1$ với $m=0, s=2$, so với $5$ khi ghép cặp độc lập).

<!--en:88bed06c-->
- **Vì sao không cắt nhau chưa đủ trong $\mathbb{R}^d$ ($d \ge 2$):** Ghép $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ với ảnh quay $90^\circ$ là $\mathbf{R}\mathbf{x}_0$ tạo ra các đoạn thẳng $((1-t)\mathbf{I} + t\mathbf{R})\mathbf{x}_0$ **không bao giờ cắt nhau** ($C = 0$, là điểm bất động của phép Reflow), nhưng vẫn tốn chi phí $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$ trong khi $W_2^2 = 0$. Theo **định lý Brenier**, ánh xạ tối ưu phải là gradient của một hàm lồi $\nabla\psi$ (có ma trận Jacobi đối xứng), trong khi $\mathbf{R} \ne \mathbf{R}^\top$ mang độ xoáy.

<!--en:95acb3f1-->
::: {.slide title="Định lý: vận chuyển tối ưu động lực (Benamou–Brenier)"}

<!--en:1cd6fdda-->
[Cận dưới của động năng]{.kicker}

<!--en:c914b350-->
Khoảng cách Wasserstein tĩnh $W_2^2(p_0, p_1)$ liên hệ như thế nào với các trường vận tốc liên tục $\mathbf{u}_t(\mathbf{x})$ mà khớp dòng học được?

<!--en:d9071ba9-->
**Định lý (Benamou–Brenier, 2000):** Trên tất cả các cặp chấp nhận được $(p_t, \mathbf{u}_t)$ giải phương trình liên tục $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$ nối từ $p_0$ đến $p_1$, giá trị **động năng** nhỏ nhất đúng bằng $W_2^2(p_0, p_1)$:
$$W_2^2(p_0, p_1) = \min_{(p_t, \mathbf{u}_t)} \int_0^1 \int_{\mathbb{R}^d} \|\mathbf{u}_t(\mathbf{x})\|^2\,p_t(\mathbf{x})\,d\mathbf{x}\,dt$$
và đạt được khi di chuyển từng cặp $(\mathbf{x}_0, \mathbf{x}_1)$ thuộc phép ghép cặp tối ưu Brenier $\pi^\star$ dọc theo đường thẳng với tốc độ không đổi ($C = 0$, tích phân chính xác chỉ với $1$ bước Euler).

<!--en:687e3afa-->
::: {.slide title="Bậc bộ giải so với bố trí lưới thời gian ở cùng ngân sách"}

<!--en:f1752f58-->
[Euler so với Heun trên PF-ODE]{.kicker}

<!--en:79c06b55-->
Khi lấy mẫu từ một ODE dòng xác suất uốn cong với ngân sách eo hẹp từ $10$ đến $80$ lần tính hàm (NFE), liệu **Heun** bậc 2 ($2$ NFE/bước) có luôn thắng **Euler** bậc 1 ($1$ NFE/bước) hay không?

<!--en:14aecf94-->
- **Độ nhạy theo lưới thời gian:** Trên **lưới đều**, Euler thắng Heun tại mức 10 và 20 NFE. Trên **lưới bình phương** $t_k = (1 - k/K)^2$ dồn dày về đầu dữ liệu $t = 0$, Heun thắng ở mọi ngân sách và kéo giảm sai số ở mức 10-NFE xuống khoảng $0.034$.

<!--en:773d83c4-->
::: {.slide title="Vì sao Euler dẫn trước trên lưới đều: sự triệt tiêu sai số" layout="tall-output"}

<!--en:d30a4c4f-->
[Chẩn đoán sai số từng bước]{.kicker}

<!--en:e721b421-->
Phân rã sai số điểm cuối thành các đóng góp bước mang dấu $c_k$ truyền về $t = 0$ cho thấy rõ sự tương tác giữa cách đặt lưới và bậc của bộ giải:

<!--en:550e3d76-->
- **Phần lớn chuyển động diễn ra vào giai đoạn muộn:** Quỹ đạo đi hơn $>90\%$ tổng chiều dài ở miền dưới $t = 0.5$; gần $t = 1$ phân phối gần như trùng với $\mathcal{N}(0, 1)$, nên lưới bước đều tiêu phí một nửa ngân sách NFE ở miền trên $t = 0.5$ chỉ cho $<10\%$ quãng đường.

<!--en:264a8207-->
- **Triệt tiêu dấu ngẫu nhiên:** Tổng độ lớn sai số bước $\sum_k |c_k|$ của Euler cao gấp khoảng $2\times$ Heun trở lên trên cả hai lưới, nhưng các dấu trái chiều triệt tiêu tới $88\%$ trên lưới đều (tỷ phần sống sót chỉ còn $0.12$). Dồn dày bước về gần $t = 0$ giúp độ chính xác $O(h^2)$ của Heun phát huy ưu thế áp đảo.

<!--en:774f5804-->
::: {.slide title="Kiểm tra khái niệm: khớp dòng, Reflow và vận chuyển"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:250ced7e-->
Hãy kiểm tra mức độ nắm vững khớp dòng có điều kiện, Reflow và vận chuyển tối ưu qua các câu hỏi sau:

<!--en:20923ef6-->
1. **Một bước Euler dưới phép ghép cặp độc lập:** Với tập dữ liệu trong $\mathbb{R}^d$ có trung bình $\boldsymbol{\mu} = (3, -1)$ ghép độc lập với $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ dọc theo $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol{\epsilon}$, một bước Euler duy nhất đi từ $t = 1$ về $t = 0$ theo vận tốc biên chính xác $\mathbf{u}_1(\mathbf{x})$ sẽ đưa mọi điểm nhiễu tới đâu?

<!--en:10a07107-->
2. **Tính tối ưu của Reflow 1D:** Trên dữ liệu 1D $p_0$ và nhiễu Gauss $p_1$, vì sao chỉ **một** vòng Reflow chính xác luôn đạt tới phép ghép cặp vận chuyển tối ưu $W_2$ chính xác với ngưỡng sàn mất mát $C = 0$?

<!--en:57f423aa-->
3. **Điểm bất động 2D của Reflow:** Hãy nêu ví dụ về một phép ghép cặp 2D giữa $p_0 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ và $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ có các đoạn nối thẳng không bao giờ cắt nhau ($C = 0$, nên phép Reflow không làm thay đổi nó) dù chi phí vận chuyển lớn hơn ngặt so với $W_2^2(p_0, p_1) = 0$.

<!--en:fa6dac62-->
::: {.slide title="Kiểm tra khái niệm: khớp dòng, Reflow và vận chuyển (tiếp)"}

<!--en:26a317d8-2-->
[Kiểm tra khái niệm]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:0c1d6ab0-->
1. Tại $t = 1$, ta có $\mathbf{u}_1(\mathbf{x}) = \mathbb{E}[\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \boldsymbol{\epsilon} = \mathbf{x}] = \mathbf{x} - \mathbb{E}[\mathbf{x}_0] = \mathbf{x} - \boldsymbol{\mu}$. Một bước Euler $\mathbf{x} - 1 \cdot \mathbf{u}_1(\mathbf{x}) = \boldsymbol{\mu} = (3, -1)$ gom mọi điểm về đúng trung bình dữ liệu.

<!--en:daf4f6b1-->
2. Trong không gian 1D, các quỹ đạo của ODE Lipschitz không thể cắt nhau nên ánh xạ dòng $\Phi_{1 \to 0}$ đồng biến ngặt (đơn điệu). Trong không gian 1D, ánh xạ đơn điệu duy nhất là phép ghép cặp sắp xếp theo mức phân vị, vốn là gradient của một hàm lồi và cực tiểu hóa mọi chi phí vận chuyển lồi ($W_2^2$).

<!--en:652cb388-->
3. Phép ghép cặp quay $90^\circ$ là $\mathbf{x}_1 = \mathbf{R}\mathbf{x}_0$ với $\mathbf{R} = \left(\begin{smallmatrix}0 & -1 \\ 1 & 0\end{smallmatrix}\right)$: ma trận $(1-t)\mathbf{I} + t\mathbf{R}$ khả nghịch với mọi $t \in [0, 1]$ (các trị riêng $(1-t) \pm \mathrm{i}t \ne 0$) nên các đoạn nối không bao giờ cắt nhau ($C = 0$), thế nhưng $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4 > W_2^2 = 0$.

<!--en:12176db9-->
::: {.slide title="Tóm tắt: khớp dòng, Reflow và vận chuyển tối ưu"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:f500b488-->
| Khái niệm / định lý | Dạng toán học | Vai trò trong mô hình sinh và hệ thống |

<!--en:2afa6355-->
| **Vận tốc biên** | $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}\big[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t = \mathbf{x}\big]$ | Kỳ vọng hậu nghiệm của vận tốc từng mẫu, thỏa mãn $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$ |

<!--en:8fcff639-->
| **Định lý CFM** | $\mathcal{L}_{\text{CFM}}(\boldsymbol{\theta}) = \mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) + C$ | Huấn luyện $\mathbf{u}_{\boldsymbol{\theta}}$ bằng bình phương tối thiểu không cần mô phỏng; ngưỡng sàn $C$ đo giao cắt quỹ đạo |

<!--en:dc2082bc-->
| **Đồng nhất thức hàm điểm–vận tốc** | $\mathbf{u}_t(\mathbf{x}) = \frac{\dot{\alpha}_t}{\alpha_t}\mathbf{x} - (\sigma_t\dot{\sigma}_t - \sigma_t^2\frac{\dot{\alpha}_t}{\alpha_t})\nabla\log p_t$ | Quy đổi mọi mạng dự đoán nhiễu/hàm điểm khuếch tán sang vận tốc dòng mà không cần huấn luyện lại |

<!--en:249131f9-->
| **Dòng chỉnh lưu và Reflow** | $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol{\epsilon}$, ghép cặp lại $(\mathbf{Z}_0, \mathbf{Z}_1)$ | Triệt tiêu giao cắt ($C \to 0$), hạ chi phí $\mathbb{E}\,c(\mathbf{Z}_1 - \mathbf{Z}_0)$, cho phép sinh mẫu bằng 1 bước Euler |

<!--en:75e8328f-->
| **Định lý Benamou–Brenier** | $W_2^2(p_0, p_1) = \min_{(p_t, \mathbf{u}_t)} \int_0^1 \mathbb{E}_{p_t}\|\mathbf{u}_t\|^2\,dt$ | Động năng cực tiểu bằng $W_2^2$, đạt được bởi các ánh xạ Brenier đi thẳng với tốc độ không đổi |
