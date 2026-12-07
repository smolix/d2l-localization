<!--en:69ea020b-->
# Động lượng

<!--en:8604647f-->
Trong :numref:`sec_gd`, ta đã thấy vì sao hạ gradient thuần túy gặp bế tắc trên một thung lũng kém điều kiện: độ cong dốc nhất $\lambda_{\max}$ áp đặt trần ổn định $\eta < 2/\lambda_{\max}$, buộc phương thoải nhất $\lambda_{\min}$ chỉ co được tối đa cỡ $O(1/\kappa)$ mỗi bước, với $\kappa = \lambda_{\max}/\lambda_{\min}$ là số điều kiện. Hạ gradient thuần túy chậm chạp vì mỗi bước đi chỉ dựa độc nhất vào gradient tức thời $\mathbf{g}_t$. Thế nhưng lịch sử các gradient gần đó lại mang thông tin hình học rất rõ ràng: dọc theo đáy thung lũng, các gradient liên tiếp luôn chỉ bền bỉ về cùng một hướng, trong khi ngang qua hai vách dốc chúng lại đan dấu liên tục do điểm lặp vọt qua lại từ bờ này sang bờ kia.

<!--en:06950f0c-->
:citet:`Polyak.1964` đề xuất bước đi dọc theo tổng có trọng số mũ của các gradient trong quá khứ – gọi là **vận tốc** – để những thành phần bền bỉ dọc theo phương thoải cộng dồn lại, còn những thành phần dao động ngang vách dốc tự triệt tiêu lẫn nhau. Tương tự một quả cầu nặng lăn xuống máng dốc có lực cản ma sát, **động lượng quả cầu nặng** kéo số bước lặp trường hợp xấu nhất trên lòng chảo bậc hai giảm từ $O(\kappa)$ xuống còn $O(\sqrt{\kappa})$, chỉ tốn thêm chi phí lưu một bộ đệm vận tốc duy nhất trên mỗi tham số.

<!--en:36e5beac-->
Trong mục này, chúng ta phân tích hệ thức truy hồi vận tốc, kích thước bước hiệu dụng cùng thang thời gian nhớ của nó, và chứng minh quy luật tăng tốc $\sqrt{\kappa}$ thông qua hiện tượng giảm chấn tới hạn. Tiếp đó ta kiểm nghiệm động lượng trên hồi quy softmax toàn tập và huấn luyện minibatch cho `FashionCNN`, giới thiệu động lượng nhìn trước Nesterov, đồng thời thiết lập các quy tắc thực hành để tinh chỉnh $\beta$ và $\eta$.

<!--en:dfc60fe6-->
## Phương pháp động lượng

<!--en:46752dd1-->
### Vận tốc và kích thước bước hiệu dụng

<!--en:5b5be529-->
Cho gradient $\mathbf{g}_t$ tại bước $t$ (chính xác hoặc tính trên minibatch), động lượng quả cầu nặng duy trì vector vận tốc $\mathbf{v}_t$ khởi tạo tại $\mathbf{v}_0 = \mathbf{0}$ và cập nhật theo quy tắc:

<!--en:e4811ab0-->
trong đó $\beta \in [0, 1)$ là hệ số động lượng ($\beta = 0$ thu hồi hạ gradient thông thường). Khai triển truy hồi biểu diễn vận tốc thành tổng có trọng số mũ của toàn bộ các gradient đã qua:

<!--en:7f63dedf-->
Hãy xem tổng có trọng số này tác động thế nào lên hai tọa độ của thung lũng $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$ ($\lambda_1 = 0.2, \lambda_2 = 4$) tại $\eta = 0.6$ – vượt trên giới hạn ổn định $2/\lambda_2 = 0.5$ của hạ gradient thuần túy, nơi hạ gradient thuần túy phân kỳ dọc $x_2$ theo thừa số $1 - 4(0.6) = -1.4$ mỗi bước. Chỉ cần thêm động lượng $\beta = 0.5$ đã ổn định hóa quỹ đạo và đưa cả hai tọa độ vào trong phạm vi $0.01$ quanh gốc tọa độ sau $20$ bước:

<!--en:ae08f7d7-->
Hai trường hợp giới hạn giải thích rõ vì sao động lượng vừa tăng tốc tọa độ thoải lại vừa ổn định hóa tọa độ dốc cùng một lúc:

<!--en:6c72fa63-->
* **Gradient bền bỉ cùng chiều (đáy thoải):** Khi các gradient liên tiếp gần như không đổi ($\mathbf{g}_{t-k} \approx \mathbf{g}$), vận tốc tích tụ lên tới $\mathbf{v}_t \approx (1 + \beta + \beta^2 + \cdots)\mathbf{g} = \frac{1}{1-\beta}\mathbf{g}$, sinh ra **kích thước bước hiệu dụng**
  $$\eta_\textrm{eff} = \frac{\eta}{1-\beta}.$$

<!--en:cb56143c-->
* **Gradient đan dấu (vách dốc):** Khi các gradient liên tiếp đổi dấu luân phiên ($\mathbf{g}_{t-k} \approx (-1)^k \mathbf{g}$), chuỗi cấp số nhân có tổng bằng $1 - \beta + \beta^2 - \cdots = \frac{1}{1+\beta}$, bị giảm chấn xuống chỉ còn kích thước bước hiệu dụng $\frac{\eta}{1+\beta}$.

<!--en:3436c174-->
:numref:`fig_opt_momentum_gain` minh họa cả hai trường hợp với gradient có độ lớn đơn vị.

<!--en:4da29d1d-->
![Vận tốc $v_t = \beta v_{t-1} + g_t$ (màu lam) ứng với các gradient đơn vị $g_t$ (cột xám) tại $\beta = 0.5$. Trái: các gradient cùng dấu cộng dồn lại khiến $v_t$ tiệm cận $1/(1-\beta) = 2$. Phải: các gradient đan dấu triệt tiêu phần lớn lẫn nhau khiến $v_t$ ổn định thành dao động có biên độ $1/(1+\beta) = 2/3$.](../img/mdl-opt-momentum-gain.svg)

<!--en:e013621c-->
Tại $\eta = 0.6$ và $\beta = 0.5$, động lượng khuếch đại bước tiến dọc đáy thung lũng lên $\eta_{\text{eff}} = 0.6 / 0.5 = 1.2$ đồng thời dập dao động ngang vách dốc xuống còn $0.6 / 1.5 = 0.4 < 0.5$. Hệ quả là trần ổn định ứng với độ cong $\lambda$ được nâng từ $\eta\lambda < 2$ lên $\eta\lambda < 2(1 + \beta)$ (Bài tập :exref:`ex_momentum-stability`).

<!--en:4f710858-->
### Thang thời gian của $\beta$ và nhiễu minibatch

<!--en:97ad41ef-->
Vì tổng các trọng số $1, \beta, \beta^2, \ldots$ bằng $1/(1-\beta)$, vận tốc có cửa sổ nhớ hiệu dụng dài $\tau = 1/(1-\beta)$ bước và chu kỳ bán rã là $\log(1/2)/\log\beta$ bước:

<!--en:cec865dd-->
Tăng $\beta$ từ $0.9$ lên $0.99$ mở rộng cả chân trời nhớ lẫn kích thước bước hiệu dụng $\eta_{\text{eff}} = \eta/(1-\beta)$ lên gấp mười lần (từ $10$ bước lên $100$ bước).

<!--en:756f357f-->
Dưới gradient ngẫu nhiên $\mathbf{g}_t = \nabla f(\mathbf{x}_t) + \boldsymbol{\xi}_t$, liệu việc lấy trung bình qua $1/(1-\beta)$ bước có thu nhỏ quả cầu nhiễu dừng ở :numref:`sec_sgd` hay không? Câu trả lời là không: mỗi nhiễu loạn $\boldsymbol{\xi}_t$ đi vào $\mathbf{v}_t$ với trọng số $1$ rồi tắt dần theo $\beta^k$ qua các bước kế tiếp, đóng góp tổng độ dịch tích lũy bằng $\eta(1 + \beta + \beta^2 + \cdots)\boldsymbol{\xi}_t = \eta_{\text{eff}}\boldsymbol{\xi}_t$. Do đó, khi khớp cùng kích thước bước hiệu dụng $\eta_{\text{eff}} = \eta/(1-\beta)$, SGD có động lượng và không có động lượng đều dừng lại ở quả cầu nhiễu có phương sai gần như y hệt nhau (Bài tập :exref:`ex_momentum-momentum-under-minibatch-noise`). Vì vậy, khi tăng $\beta$ trong một lượt chạy bị giới hạn bởi nhiễu, cần co giãn $\eta$ tỷ lệ thuận với $1 - \beta$ để giữ cố định $\eta_{\text{eff}}$.

<!--en:3834eb8f-->
## Gia tốc hội tụ và giảm chấn tới hạn

<!--en:7ccb4310-->
Cặp tham số $(\eta, \beta)$ nào là tối ưu trên hàm bậc hai có các trị riêng $\lambda_{\min} \le \cdots \le \lambda_{\max}$ và số điều kiện $\kappa = \lambda_{\max}/\lambda_{\min}$? :citet:`Polyak.1964` chứng minh rằng cách chọn

<!--en:e5dcb3f6-->
đạt hệ số co mỗi bước trong trường hợp xấu nhất bằng

<!--en:fa1b1dbe-->
kéo số bước cần để đạt độ chính xác tương đối $\epsilon$ giảm từ $\frac{\kappa}{2}\log(1/\epsilon)$ xuống còn $\frac{\sqrt{\kappa}}{2}\log(1/\epsilon)$ (:numref:`subsec_mdl-momentum-acceleration`).

<!--en:997bd433-->
Để thấy vì sao hệ số co đúng bằng $\sqrt{\beta^\star}$, thay $\eta v_t = x_t - x_{t+1}$ vào công thức cập nhật vận tốc 1D dọc theo một vector riêng có độ cong $\lambda$, ta thu được phương trình truy hồi tuyến tính cấp hai

<!--en:c97db829-->
có đa thức đặc trưng là $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$. Theo định lý Viète, tích hai nghiệm bằng $z_1 z_2 = \beta$. Bất cứ khi nào biệt thức $\Delta = (1 + \beta - \eta\lambda)^2 - 4\beta$ không dương (xảy ra với mọi $\beta \ge \beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$), hai nghiệm tạo thành cặp số phức liên hợp có cùng mô-đun $|z_1| = |z_2| = \sqrt{\beta}$, hoàn toàn độc lập với độ cong $\lambda$ (:numref:`fig_opt_critical_damping`).

<!--en:4b4a7fe1-->
![Hệ số co mỗi bước của động lượng quả cầu nặng dọc theo độ cong $\lambda$ biểu diễn theo $\beta$. Tốc độ hội tụ nhanh nhất đạt tại ngưỡng giảm chấn tới hạn $\beta_\textrm{c} = (1 - \sqrt{\eta\lambda})^2$; dưới $\beta_\textrm{c}$ mode bị quá giảm chấn, còn trên $\beta_\textrm{c}$ nó dao động với mô-đun $\sqrt{\beta}$.](../img/mdl-opt-critical-damping.svg)

<!--en:952b3f5a-->
Bộ tham số tối ưu :eqref:`eq_momentum-optimal` cho hai ngưỡng giảm chấn tới hạn của trị riêng thoải nhất và dốc nhất bằng nhau, $(1 - \sqrt{\eta^\star\lambda_{\min}})^2 = (\sqrt{\eta^\star\lambda_{\max}} - 1)^2 = \beta^\star$, vừa giảm chấn tới hạn cả hai mode đầu mút vừa bảo đảm mọi trị riêng trung gian $\lambda \in [\lambda_{\min}, \lambda_{\max}]$ đều nằm gọn trong miền nghiệm phức dưới giảm chấn và cùng co lại với tốc độ $\sqrt{\beta^\star}$.

<!--en:204174d9-->
Trên thung lũng của ta ($\kappa = 20$), :eqref:`eq_momentum-optimal` cho ra $\eta^\star \approx 0.668, \beta^\star \approx 0.403$, hạ hệ số co tiệm cận từ $0.905$ xuống $\sqrt{\beta^\star} \approx 0.635$ và cắt giảm số bước để đạt sai số tương đối $10^{-6}$ từ $139$ bước xuống chỉ còn $40$ bước:

<!--en:9245e22c-->
Hãy để ý hàng thứ tư ($\eta = 0.3, \beta = 0.8$): chọn $\beta$ vượt cao hẳn lên trên ngưỡng tới hạn $\beta_{\text{c}}$ khiến cả hai tọa độ đều rơi vào trạng thái dưới giảm chấn với mô-đun $\sqrt{0.8} \approx 0.894$, làm quỹ đạo vọt lố và ngân dao động vòng quanh gốc tọa độ:

<!--en:0981e9c1-->
## Động lượng trên dữ liệu thực

<!--en:2c4af4d7-->
Phân tích lý thuyết ở trên dự báo hai chế độ tách biệt khi huấn luyện trên dữ liệu:

<!--en:72ed1371-->
1. **Chế độ bị giới hạn bởi độ cong (gradient chính xác, $\kappa$ lớn):** Động lượng cho phép dùng bước hiệu dụng $\eta_{\text{eff}}$ lớn hơn hẳn và cắt giảm mạnh số bước lặp cần thiết.

<!--en:06afa5d5-->
2. **Chế độ bị giới hạn bởi nhiễu (minibatch nhỏ):** Sàn nhiễu dừng bị chi phối bởi $\eta_{\text{eff}} = \eta/(1-\beta)$, nên bật $\beta = 0.9$ chỉ làm dịch tốc độ học tối ưu giảm đi thừa số $1 - \beta = 0.1$ trong khi đạt tốc độ hội tụ tương đương.

<!--en:d73ceef7-->
Chúng ta kiểm chứng cả hai chế độ trên Fashion-MNIST bằng cách so sánh $\beta = 0$ với $\beta = 0.9$ trên (1) hồi quy softmax toàn tập ($b = 60{,}000$, gradient chính xác, kém điều kiện do cường độ điểm ảnh không âm) và (2) `FashionCNN` (:numref:`subsec_fashioncnn`) với minibatch nhỏ ($b = 32$). Trước tiên ta nạp sẵn các tensor Fashion-MNIST đã chuẩn hóa lên bộ nhớ thiết bị tăng tốc bên trong bộ nạp `Batches`:

<!--en:62d3802f-->
Tiếp theo ta định nghĩa mô hình tuyến tính khởi tạo bằng không `softmax_regression` cùng hàm tạo bộ tối ưu SGD tham số hóa theo động lượng `make_sgd(beta)`:

<!--en:e63032a0-->
Bây giờ ta chạy `d2l.lr_sweep` quét qua `grids` cho cả hai mô hình tại $\beta \in \{0.0, 0.9\}$, ghi lại tốc độ học tốt nhất, số bước cần để chạm ngưỡng mất mát mục tiêu và mất mát cuối cùng của từng cấu hình:

<!--en:6f291a4e-->
Cả hai dự đoán đều khớp định lượng:

<!--en:a42eefb1-->
* Trên **hồi quy softmax** toàn tập, thêm động lượng $\beta = 0.9$ nâng tốc độ học tối ưu từ $\eta = 0.125$ lên $\eta = 0.4$ ($\eta_{\text{eff}} = 4.0$, bước hiệu dụng lớn gấp $32\times$), cắt giảm số bước để chạm mất mát $0.5$ đi hơn $6\times$ ($625 \to 100$ bước) và hạ mất mát cuối từ $0.472$ xuống $0.365$.

<!--en:25d3708d-->
* Trên **`FashionCNN`** với batch nhỏ ($b = 32$), lượt chạy bị giới hạn bởi nhiễu: tốc độ học tối ưu giảm từ $\eta \approx 0.1$–$0.2$ tại $\beta = 0$ xuống $\eta \approx 0.02$–$0.04$ tại $\beta = 0.9$ (giảm từ $5$–$10$ lần, giữ bước hiệu dụng $\eta_{\text{eff}}$ nằm trong vòng một nấc lưới bội số hai so với giá trị khi $\beta = 0$), đồng thời cả hai cấu hình đều chạm mốc mất mát $0.3$ và đạt mất mát cuối $0.26$–$0.30$ nằm trong biên độ dao động một hạt giống của :numref:`sec_test_models`.

<!--en:b493bcd5-->
## Động lượng Nesterov

<!--en:768cf354-->
Ở lượt chạy dưới giảm chấn ($\eta = 0.3, \beta = 0.8$), động lượng quả cầu nặng vọt lố qua điểm cực tiểu vì nó tính gradient ngay tại vị trí hiện tại $\mathbf{x}_t$ thay vì tại vị trí mà quán tính vận tốc sắp sửa mang điểm lặp tới. :citet:`Nesterov.1983` đề xuất tính gradient tại **điểm nhìn trước** $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$ (:numref:`fig_opt_nesterov_lookahead`):

<!--en:65de7c87-->
![Một bước của động lượng quả cầu nặng so với động lượng Nesterov xuất phát từ cùng điểm lặp và cùng vận tốc. Quả cầu nặng tính gradient tại $\mathbf{x}_t$ nên bị vọt lố; Nesterov tính gradient tại điểm nhìn trước $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$, tạo hiệu chỉnh phục hồi tức thời.](../img/mdl-opt-nesterov-lookahead.svg)

<!--en:814d3202-->
Việc tính gradient tại điểm nhìn trước đưa vào lực giảm chấn đón đầu giúp dập tắt sớm các dao động theo phương dốc. Các bảo đảm lý thuyết của nó cũng rộng hơn hẳn động lượng quả cầu nặng. Với hệ số hằng $\beta = (\sqrt{\kappa} - 1)/(\sqrt{\kappa} + 1)$, động lượng Nesterov đạt tốc độ $\sqrt{\kappa}$ trên mọi hàm lồi mạnh và trơn chứ không riêng hàm bậc hai. Với lịch tăng dần $\beta_t = (t-1)/(t+2)$, nó đạt tốc độ hội tụ tối ưu $O(1/t^2)$ trên mọi hàm mục tiêu lồi trơn tổng quát :cite:`Nesterov.2018` (:numref:`subsec_mdl-momentum-acceleration`). Ở đây ta sử dụng hệ số $\beta$ hằng định:

<!--en:db0ef59f-->
Trong thực tế, $\beta = 0.9$ là giá trị mặc định bền vững cho hầu hết các kiến trúc, với tốc độ học được tinh chỉnh thông qua bước hiệu dụng $\eta_{\text{eff}} = \eta/(1-\beta)$. Tuy nhiên, động lượng vẫn áp chung một kích thước bước vô hướng duy nhất lên mọi tọa độ. Khi thang độ lớn gradient chênh nhau hàng bậc độ lớn giữa các tầng như trong Transformer, ta cần tới cơ chế co giãn thích nghi theo từng tọa độ (:numref:`sec_adam`).

<!--en:30ac03ff-->
## Tóm tắt

<!--en:c05f895f-->
Động lượng quả cầu nặng cập nhật tham số dọc theo vector vận tốc suy giảm hàm mũ $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \mathbf{g}_t$ có chân trời nhớ $1/(1-\beta)$, khuếch đại các phương gradient bền bỉ lên bước hiệu dụng $\eta_{\text{eff}} = \eta/(1-\beta)$ trong khi giảm chấn các phương đan dấu xuống $\eta/(1+\beta)$ và nâng trần ổn định lên $\eta\lambda < 2(1+\beta)$. Trên lòng chảo bậc hai có số điều kiện $\kappa$, việc giảm chấn tới hạn hai trị riêng đầu mút tại $(\eta^\star, \beta^\star)$ hạ độ phức tạp số bước từ $O(\kappa)$ xuống $O(\sqrt{\kappa})$. Động lượng Nesterov tính gradient tại điểm nhìn trước $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$, tạo lực hãm đón đầu dập tắt hiện tượng ngân dao động dưới giảm chấn và mở rộng gia tốc hội tụ sang các hàm lồi trơn tổng quát. Dưới nhiễu minibatch, động lượng giữ nguyên quả cầu nhiễu dừng khi khớp cùng bước hiệu dụng $\eta_{\text{eff}} = \eta/(1-\beta)$, đem lại mức tăng tốc lớn trong chế độ do độ cong chi phối nhưng đòi hỏi co giãn $\eta \propto 1 - \beta$ trong chế độ nhiễu chi phối.

<!--en:2294243a-->
## Bài tập

<!--en:7c83754d-->
1. [code] **Lưới động lượng và tốc độ học.** Hãy chạy `momentum_2d` trên `f_valley` qua lưới $\beta \in \{0, 0.25, 0.5, 0.8\}$ và $\eta \in \{0.1, 0.3, 0.6, 1.0\}$ tối đa $1{,}000$ bước. Hãy lập bảng số bước cần để đạt $\|\mathbf{x}_t\| \le 10^{-3}$ (hoặc ghi nhận phân kỳ), rồi đối chiếu giá trị tối ưu thực nghiệm ứng với từng $\eta$ với $\beta^\star$ ở :eqref:`eq_momentum-optimal` cùng $\beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$.
   :exlabel:`ex_momentum-momentum-learning-rate-together`

<!--en:41e3027e-->
1. **Tỷ số nhiễu trên tín hiệu của vận tốc.** Với $\mathbf{g}_t = \mathbf{g} + \boldsymbol{\xi}_t$ có nhiễu độc lập cùng phân phối trung bình không và phương sai $\sigma^2$ trên mỗi tọa độ, hãy chứng minh rằng $\mathbf{v}_t$ trong :eqref:`eq_momentum` có kỳ vọng dừng $\mathbf{g}/(1-\beta)$ và phương sai dừng $\sigma^2/(1-\beta^2)$, giúp giảm tỷ số nhiễu trên tín hiệu của vận tốc đi thừa số $\sqrt{(1-\beta)/(1+\beta)}$.
   :exlabel:`ex_momentum-velocity-noise`

<!--en:1e1a713e-->
1. **Các dạng tương đương của động lượng Nesterov và điều kiện ổn định.**
    1. Hãy chứng minh bằng quy nạp rằng dạng cài sẵn trong thư viện $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \nabla f(\mathbf{y}_t)$, $\mathbf{y}_{t+1} = \mathbf{y}_t - \eta(\nabla f(\mathbf{y}_t) + \beta\mathbf{v}_t)$ tạo ra dãy vận tốc trùng khít với :eqref:`eq_nesterov` khi đặt $\mathbf{y}_t = \mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$.
       :exlabel:`ex_momentum-two-forms-nesterov-momentum`
    1. Từ :eqref:`eq_momentum-recurrence`, hãy chứng minh rằng cả hai nghiệm của $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$ đều nằm ngặt bên trong đường tròn đơn vị với $0 \le \beta < 1$ khi và chỉ khi $0 < \eta\lambda < 2(1+\beta)$.
       :exlabel:`ex_momentum-stability`

<!--en:9dc3878e-->
1. **Dạng động lượng lấy trung bình mũ.** Hãy so sánh :eqref:`eq_momentum` với dạng EMA chuẩn hóa $\mathbf{m}_t = \beta\mathbf{m}_{t-1} + (1-\beta)\mathbf{g}_t$, $\mathbf{x}_{t+1} = \mathbf{x}_t - \alpha\mathbf{m}_t$ dùng trong Adam (:numref:`sec_adam`). Hãy chỉ ra rằng $\mathbf{m}_t = (1-\beta)\mathbf{v}_t$, nên hai quỹ đạo trùng khít nhau khi $\alpha = \eta/(1-\beta) = \eta_{\text{eff}}$.
   :exlabel:`ex_momentum-averaged-form`

<!--en:7487ec2a-->
1. [code] **Động lượng dưới nhiễu minibatch qua các kích thước batch.** ●
    1. Trên hàm $f(x) = \frac{\lambda}{2}x^2$ có gradient nhiễu $g_t = \lambda x_t + \xi_t$, hãy so sánh phương sai điểm lặp ở trạng thái dừng của SGD thuần túy dùng bước $\alpha$ với động lượng ($\beta = 0.9$) dùng $\eta = (1-\beta)\alpha$ cho $\alpha\lambda \in \{0.05, 0.2\}$.
    1. Hãy huấn luyện `d2l.FashionCNN` trong $1{,}000$ bước tại các cỡ batch $b \in \{32, 500, 6000\}$ với $\beta \in \{0, 0.9\}$ khi khớp cùng bước hiệu dụng $\eta/(1-\beta) = 0.2$, sau đó quét tìm $\eta$ tối ưu tại $b = 6000$ để kiểm chứng rằng động lượng thực sự tăng tốc huấn luyện một khi kích thước batch đủ lớn để bước sang chế độ bị giới hạn bởi độ cong.
   :exlabel:`ex_momentum-momentum-under-minibatch-noise`

<!--en:e6b11b68-->
[Thảo luận](https://d2l.discourse.group/t/1070)

<!--en:3183d2d1-->
[Thảo luận](https://d2l.discourse.group/t/1071)

<!--en:93649e9b-->
Động lượng và gradient tăng tốc Nesterov<br>**truy hồi vận tốc · kích thước bước hiệu dụng · thang thời gian nhớ · giảm chấn tới hạn và tăng tốc √κ · nhìn trước Nesterov**

<!--en:67a6068e-->
::: {.slide title="Vì sao hạ gradient không trí nhớ chật vật trên thung lũng"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:f8aa5735-->
- **Nút thắt không trí nhớ $O(\kappa)$:** Trên $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ ($\kappa = 20$), hạ gradient thuần túy mất $47$ bước để đạt sai số $1\%$ ($139$ bước để đạt $10^{-6}$) vì bỏ lỡ sự căn chỉnh gradient theo thời gian:
  - **Dọc đáy thoải ($x_1$):** Các gradient **bền bỉ chỉ về cùng một hướng**.
  - **Ngang vách dốc ($x_2$):** Các gradient **đan dấu** ở mọi bước.

<!--en:f6ba3323-->
- **Ý tưởng quả cầu nặng của Polyak (1964):** Tích lũy tổng vận tốc suy giảm hàm mũ để các gradient dọc đáy cộng hưởng còn dao động ngang vách tự triệt tiêu.

<!--en:cbe9da60-->
::: {.slide title="Động lượng quả cầu nặng: hệ thức truy hồi vận tốc"}

<!--en:90578f94-->
[Phương trình cập nhật]{.kicker}

<!--en:6eb13c6c-->
- **Cập nhật vận tốc ($\beta \in [0, 1)$, $\mathbf{v}_0 = \mathbf{0}$):**
  $$\mathbf{v}_t = \beta\,\mathbf{v}_{t-1} + \mathbf{g}_t, \qquad \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\,\mathbf{v}_t$$

<!--en:e57229d9-->
- **Lịch sử cấp số nhân khi khai triển:**
  $$\mathbf{v}_t = \sum_{k=0}^{t-1} \beta^k \mathbf{g}_{t-k}$$

<!--en:6b6f9187-->
- **Tương tự vật lý:** Quả cầu nặng lăn xuống $f(\mathbf{x})$ với quán tính $\beta$ và ma sát nhớt $1 - \beta$ trên cửa sổ nhớ $\tau = \frac{1}{1-\beta}$.

<!--en:c0c59793-->
::: {.slide title="Động lượng ổn định hóa một tốc độ học vốn phân kỳ (η = 0.6)"}

<!--en:06892055-->
[Quỹ đạo trên thung lũng]{.kicker}

<!--en:2751cbb9-->
- Tại $\eta = 0.6 > 2/\lambda_2 = 0.5$, hạ gradient thuần túy phân kỳ dữ dội ngang vách dốc vì $x_2$ bị nhân với $1 - 4(0.6) = -1.4$ ở mỗi bước ($1.4^{20} \approx 837$).

<!--en:c4df96af-->
- Thêm động lượng quả cầu nặng với **$\beta = 0.5$** tại *đúng cùng* $\eta = 0.6$ dập gọn dao động ngang vách và đưa cả hai tọa độ vào phạm vi $1\%$ quanh gốc tọa độ chỉ trong **$20$ bước**.

<!--en:28f1efb2-->
- **Nghịch lý bề ngoài:** Cộng dồn gradient quá khứ làm tăng tổng độ dài bước dọc đáy thung lũng – vậy bằng cách nào nó lại đồng thời *ổn định hóa* vách dốc?

<!--en:7f9bd9ad-->
::: {.slide title="Khuếch đại hướng bền bỉ so với triệt tiêu hướng đan dấu"}

<!--en:40756f41-->
[Kích thước bước hiệu dụng]{.kicker}

<!--en:3e80f0a4-->
- **Mode đáy bền bỉ ($\mathbf{g}_{t-k} \approx \mathbf{g}$):** Tổng cấp số nhân $\sum_{k \ge 0}\beta^k = \frac{1}{1-\beta}$ tạo bước hiệu dụng **$\eta_{\text{eff}} = \frac{\eta}{1-\beta}$** ($1.2$ tại $\eta=0.6, \beta=0.5$).

<!--en:69850254-->
- **Mode vách đan dấu ($\mathbf{g}_{t-k} \approx (-1)^k\mathbf{g}$):** Tổng đan dấu $\sum_{k \ge 0}(-\beta)^k = \frac{1}{1+\beta}$ hãm bước xuống **$\eta_{\text{alt}} = \frac{\eta}{1+\beta}$** ($0.4 < 0.5$, ổn định).

<!--en:fe9c9156-->
- **Nới rộng trần ổn định:** $\eta\lambda_{\max} < 2(1+\beta)$, mở khóa bước đi dọc đáy lớn gấp $\frac{1+\beta}{1-\beta}$ lần hạ gradient thuần túy.

<!--en:5edae217-->
::: {.slide title="Cách động lượng mở rộng trần ổn định"}

<!--en:d67b5088-->
[Tính ổn định và mức tăng tốc cực đại]{.kicker}

<!--en:b5beaac6-->
Vì một mode đổi dấu $x_t \propto (-1)^t$ chỉ chịu kích thước bước đã giảm chấn $\frac{\eta}{1+\beta}$, ngưỡng ổn định $\frac{\eta}{1+\beta}\lambda < 2$ được nâng lên theo thừa số $1 + \beta$:

<!--en:e9fabbcd-->
| Bộ tối ưu | Kích thước bước đan dấu | Trần ổn định cho độ cong $\lambda$ | Trần trên thung lũng ($\lambda_{\max} = 4$) | Bước dọc đáy ổn định tối đa $\eta_{\text{eff}}$ |

<!--en:5e33461b-->
| **Hạ gradient thuần túy ($\beta = 0$)** | $\eta$ | $\eta\lambda < 2$ | $\eta < 0.50$ | $0.50$ |

<!--en:a3595806-->
| **Động lượng quả cầu nặng ($\beta$)** | $\frac{\eta}{1 + \beta}$ | **$\eta\lambda < 2(1 + \beta)$** | $\eta < 0.75$ (tại $\beta = 0.5$) | **$\frac{2(1+\beta)}{(1-\beta)\lambda_{\max}} = 1.50$** (tại $\beta = 0.5$) |

<!--en:38ec5240-->
- Tại $\beta = 0.5$, động lượng có thể bước một bước hiệu dụng dọc đáy thung lũng lớn gấp $\frac{1+\beta}{1-\beta} = 3\times$ bước ổn định tối đa của hạ gradient thuần túy.

<!--en:eb90c4db-->
::: {.slide title="Thang thời gian nhớ và chu kỳ bán rã của β"}

<!--en:69562191-->
[Chân trời hàm mũ]{.kicker}

<!--en:63e6d8af-->
- Vì các trọng số cấp số nhân $1, \beta, \beta^2, \ldots$ có tổng bằng $\frac{1}{1-\beta}$, vận tốc lấy trung bình gradient trên **cửa sổ nhớ** đặc trưng:
  $$\tau = \frac{1}{1 - \beta} \text{ steps}$$

<!--en:a0ba2b60-->
- **Chu kỳ bán rã:** Trọng số $\beta^k$ của một gradient giảm còn $0.5$ sau $k_{1/2} = \frac{\ln 0.5}{\ln\beta} \approx 0.693\,\tau$ bước, và $\tau$ bước gần nhất luôn chiếm $1 - \beta^{1/(1-\beta)} \approx 1 - e^{-1} \approx 63\text{--}75\%$ tổng trọng số.

<!--en:1aa8dffe-->
- Đẩy $\beta$ từ $0.9 \to 0.99$ làm tăng cả $\tau$ lẫn $\eta_{\text{eff}}$ **gấp mười lần** ($10 \to 100$ bước).

<!--en:02b8cece-->
::: {.slide title="Động lượng dưới nhiễu minibatch: cùng một sàn nhiễu"}

<!--en:9ba355d1-->
[Tương tác với nhiễu ngẫu nhiên]{.kicker}

<!--en:600f704d-->
- **Xung lượng tích phân của một cú hích nhiễu đơn lẻ $\boldsymbol{\xi}_t$:** Lưu lại trong $\mathbf{v}_{t+k}$ với trọng số $\beta^k$, đóng góp tổng độ dời tích lũy:
  $$-\eta\,(1 + \beta + \beta^2 + \cdots)\,\boldsymbol{\xi}_t = -\frac{\eta}{1 - \beta}\,\boldsymbol{\xi}_t = -\eta_{\text{eff}}\,\boldsymbol{\xi}_t$$

<!--en:bd79a7bc-->
- **Không tự thu nhỏ quả cầu nhiễu khi khớp cùng $\eta_{\text{eff}}$:** Động lượng dàn trải mỗi cú hích nhiễu qua $\tau = \frac{1}{1-\beta}$ bước, dừng ở cùng phương sai dừng như SGD thuần túy dùng kích thước bước $\eta_{\text{eff}}$.

<!--en:4b82e2b8-->
- **Quy tắc tinh chỉnh:** Khi bật $\beta = 0.9$ trong lượt chạy bị giới hạn bởi nhiễu, hãy giảm $\eta$ đi thừa số $1 - \beta = 0.1$.

<!--en:f346caa3-->
::: {.slide title="Tăng tốc bậc hai tối ưu: từ O(κ) xuống O(√κ)"}

<!--en:b8b673ae-->
[Quy luật tăng tốc của Polyak]{.kicker}

<!--en:e23f921f-->
- **Cấu hình tối ưu của Polyak (1964):**
  $$\eta^\star = \frac{4}{\left(\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}}\right)^2}, \qquad \beta^\star = \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^2$$

<!--en:f4d030ad-->
- **Từ $O(\kappa)$ xuống $O(\sqrt{\kappa})$ bước:** Hệ số co cải thiện từ $\frac{\kappa-1}{\kappa+1} \approx 1 - \frac{2}{\kappa}$ (hạ gradient thuần túy) lên **$\sqrt{\beta^\star} = \frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1} \approx 1 - \frac{2}{\sqrt{\kappa}}$** (ít hơn $37\times$ số bước khi $\kappa = 1{,}400$).

<!--en:6a7365e2-->
- **Vì sao lại là $\sqrt{\beta}$?** Khi $\beta \ge \beta_{\text{c}}(\lambda) = (1-\sqrt{\eta\lambda})^2$, hai nghiệm đặc trưng $z_1, z_2$ là cặp phức liên hợp có $z_1 z_2 = \beta \implies |z| = \sqrt{\beta}$.

<!--en:235f7ca8-->
::: {.slide title="Truy hồi cấp hai và quy luật nghiệm phức √β"}

<!--en:8a09bacf-->
[Vì sao hệ số co bằng √β]{.kicker}

<!--en:b5780800-->
Vì sao *mọi* mode riêng trung gian đều co với đúng cùng tốc độ $\sqrt{\beta^\star}$ bất kể độ cong $\lambda$ của chúng bằng bao nhiêu?

<!--en:72a44218-->
- Dọc theo vector riêng có độ cong $\lambda$ ($g_t = \lambda x_t$), thay $\eta v_{t-1} = x_{t-1} - x_t$ vào $x_{t+1} = x_t - \eta(\beta v_{t-1} + \lambda x_t)$ thu được truy hồi tuyến tính cấp hai:
  $$x_{t+1} - (1 + \beta - \eta\lambda)\,x_t + \beta\,x_{t-1} = 0$$

<!--en:ca33077d-->
- **Đa thức đặc trưng:** Thử nghiệm $x_t = z^t$ cho $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$, có hai nghiệm thỏa hệ thức tích Viète **$z_1 z_2 = \beta$**.

<!--en:28a82da9-->
- **Miền nghiệm phức liên hợp:** Chừng nào biệt thức $\Delta = (1 + \beta - \eta\lambda)^2 - 4\beta \le 0$ (đúng với mọi $\beta \ge \beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$), hai nghiệm $z_1, z_2 = z_1^*$ là liên hợp phức có cùng mô-đun:
  $$|z_1| = |z_2| = \sqrt{z_1 z_2} = \sqrt{\beta}$$

<!--en:e212d813-->
::: {.slide title="Các mode quá giảm chấn, giảm chấn tới hạn và dưới giảm chấn"}

<!--en:688a5219-->
[Hình học giảm chấn tới hạn]{.kicker}

<!--en:17ef1ef4-->
- **Ba chế độ giảm chấn cho một mode có độ cong $\lambda$:**
  - **Quá giảm chấn ($\beta < \beta_{\text{c}}$):** Hai nghiệm thực phân biệt; nghiệm lớn hơn bò chậm về không mà không dao động.
  - **Giảm chấn tới hạn ($\beta = \beta_{\text{c}} = (1 - \sqrt{\eta\lambda})^2$):** Hai nghiệm chập làm một tại $z_1 = z_2 = \sqrt{\beta_{\text{c}}}$, đạt tốc độ co nhanh nhất có thể cho mode đó.
  - **Dưới giảm chấn ($\beta > \beta_{\text{c}}$):** Nghiệm phức dao động và tắt dần với đường bao $\sqrt{\beta}$.

<!--en:b6822252-->
- **Cấu hình tối ưu của Polyak $(\eta^\star, \beta^\star)$** đặt bằng nhau hai ngưỡng tới hạn của $\lambda_{\min}$ và $\lambda_{\max}$: $(1 - \sqrt{\eta^\star\lambda_{\min}})^2 = (\sqrt{\eta^\star\lambda_{\max}} - 1)^2 = \beta^\star$.

<!--en:6cf99f82-->
::: {.slide title="Kiểm chứng định lượng trên thung lũng κ = 20"}

<!--en:adf60e20-->
[40 bước so với 139 bước]{.kicker}

<!--en:64d83061-->
- Trên thung lũng của ta ($\lambda_1 = 0.2, \lambda_2 = 4.0, \kappa = 20$):
  - Tinh chỉnh tối ưu cho $\eta^\star \approx 0.668$ và $\beta^\star \approx 0.403$.
  - Hệ số co mỗi bước giảm từ $0.905$ (hạ gradient thuần túy) xuống $\sqrt{\beta^\star} \approx 0.635$.
  - Số bước để đạt sai số tương đối $10^{-6}$ giảm **$3.5\times$** từ **$139$ bước xuống còn $40$ bước**.

<!--en:72f9cc3a-->
::: {.slide title="Ngân dao động dưới giảm chấn khi β vượt quá ngưỡng tới hạn"}

<!--en:6c368af7-->
[Rủi ro vọt lố]{.kicker}

<!--en:287e88b7-->
- Chuyện gì xảy ra nếu ta đặt $\beta = 0.8$ tại $\eta = 0.3$ – cao vượt hẳn ngưỡng giảm chấn tới hạn của cả hai tọa độ ($\beta_{\text{c}}(\lambda_1) = 0.57, \beta_{\text{c}}(\lambda_2) = 0.01$)?

<!--en:aec81681-->
- Cả hai tọa độ đều lún sâu vào miền nghiệm phức dưới giảm chấn với mô-đun $\sqrt{0.8} \approx 0.894$ (hầu như không nhanh hơn mức $0.905$ của hạ gradient thuần túy).

<!--en:09ac7d43-->
- Vì vận tốc ghi nhớ $\tau = \frac{1}{1-0.8} = 5$ bước lực đẩy xuôi dốc, điểm lặp lao vọt qua gốc tọa độ và ngân dao động qua lại dọc cả hai trục.

<!--en:8ff6b868-->
::: {.slide title="Hai chế độ trên dữ liệu thực: độ cong so với nhiễu"}

<!--en:eb9c79b3-->
[Kiểm nghiệm thực tế trên Fashion-MNIST]{.kicker}

<!--en:5c602bb3-->
Lý thuyết của ta dự báo hai kết quả đối lập khi so sánh $\beta = 0$ và $\beta = 0.9$ trên Fashion-MNIST:

<!--en:7e278928-->
- **1. Giới hạn bởi độ cong (hồi quy softmax toàn tập, $b = 60{,}000$):** Gradient chính xác, hiệp phương sai điểm ảnh kém điều kiện. Thêm $\beta = 0.9$ nâng bước hiệu dụng tối ưu lên $32\times$ ($\eta_{\text{eff}}: 0.125 \to 4.0$) và cắt số bước chạm mất mát $0.5$ đi **$6.25\times$** ($625 \to 100$ bước).

<!--en:19986031-->
- **2. Giới hạn bởi nhiễu (`FashionCNN`, batch nhỏ $b = 32$):** Giá trị $\eta$ tối ưu hạ xuống $\sim 10\times$ ($0.2 \to 0.02$) để bảo toàn $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$, kết thúc với số bước và mức mất mát tương đương nhau.

<!--en:ead647db-->
::: {.slide title="Gradient tăng tốc Nesterov: hiệu chỉnh nhìn trước"}

<!--en:f3f0260d-->
[Giảm chấn đón đầu]{.kicker}

<!--en:8081036d-->
- Vì sao động lượng quả cầu nặng dưới giảm chấn lại vọt lố? Vì nó tính $\nabla f(\mathbf{x}_t)$ tại vị trí hiện tại thay vì tại nơi mà bước quán tính $-\eta\beta\mathbf{v}_{t-1}$ sắp đưa điểm lặp tới.

<!--en:8ada0986-->
- **Động lượng Nesterov (1983)** tính gradient tại **điểm nhìn trước** $\tilde{\mathbf{x}}_t = \mathbf{x}_t - \eta\beta\,\mathbf{v}_{t-1}$:
  $$\mathbf{v}_t = \beta\,\mathbf{v}_{t-1} + \nabla f(\mathbf{x}_t - \eta\beta\,\mathbf{v}_{t-1})$$

<!--en:3036a06c-->
- Đo độ cong ở điểm nhìn trước giúp hãm vận tốc *trước khi* cú vọt lố xảy ra, đồng thời với lịch $\beta_t = (t-1)/(t+2)$ đạt tốc độ tối ưu $O(1/t^2)$ trên các hàm lồi trơn tổng quát.

<!--en:3af6bc90-->
::: {.slide title="Nhìn trước Nesterov dập tắt ngân dao động dưới giảm chấn"}

<!--en:3f8bb317-->
[Quả cầu nặng so với Nesterov]{.kicker}

<!--en:d454abae-->
- Chạy động lượng Nesterov tại đúng cùng cặp siêu tham số dưới giảm chấn ($\eta = 0.3, \beta = 0.8$) trên thung lũng cho thấy tác dụng giảm chấn đón đầu tức thì:
  - Dao động vách dốc theo $x_2$ tắt xuống dưới $|x_2| < 10^{-4}$ trong vòng $20$ bước (so với $-0.25$ dưới quả cầu nặng).
  - Độ vọt lố dọc theo trục $x_1$ giảm gần một nửa.

<!--en:48251e3d-->
- Trong thực hành, $\beta = 0.9$ (dùng quả cầu nặng hoặc nhìn trước Nesterov) là mặc định tiêu chuẩn, tinh chỉnh qua $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$.

<!--en:60ba1718-->
::: {.slide title="Kiểm tra khái niệm: bước hiệu dụng, thang thời gian và √κ"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:5cce3512-->
Tính đáp án định lượng cho từng tình huống động lượng sau:

<!--en:44281f24-->
1. **Điều chỉnh $\eta$ khi đổi $\beta$:** Một lượt chạy SGD theo minibatch học tốt tại $\eta = 0.02$ với $\beta = 0.9$. Nếu bạn tăng động lượng lên $\beta = 0.98$, tốc độ học $\eta$ nào bảo toàn được kích thước bước hiệu dụng $\eta_{\text{eff}}$ cùng quả cầu nhiễu dừng, và cửa sổ nhớ $\tau$ thay đổi ra sao?

<!--en:0e4a1be0-->
2. **Tăng tốc $\sqrt{\kappa}$:** Với hàm bậc hai có số điều kiện $\kappa = 10{,}000$, hệ số động lượng tối ưu $\beta^\star$ bằng bao nhiêu, và động lượng tối ưu cắt giảm số bước cần để co sai số xuống $10^{-2}$ đi bao nhiêu lần so với hạ gradient thuần túy tối ưu?

<!--en:9b831269-->
3. **Chuyển chế độ theo kích thước batch:** Vì sao bật $\beta = 0.9$ cắt giảm $6\times$ số bước trên hồi quy softmax toàn tập ($b = 60{,}000$) nhưng lại không giảm số bước trên `FashionCNN` ở $b = 32$?

<!--en:a5a47016-->
::: {.slide title="Kiểm tra khái niệm: bước hiệu dụng, thang thời gian và √κ (đáp án)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:50b29342-->
1. Tại $\beta = 0.9$, $\eta_{\text{eff}} = \frac{0.02}{1 - 0.9} = 0.2$ và $\tau = 10$ bước. Sang $\beta = 0.98$ ($1 - \beta = 0.02$), muốn giữ $\eta_{\text{eff}} = 0.2$ cần đặt **$\eta = 0.2 \times 0.02 = 0.004$** (nhỏ hơn $5\times$), trong khi cửa sổ nhớ mở rộng **$5\times$ từ $10 \to 50$ bước**.

<!--en:b4b6c3b9-->
2. Vì $\sqrt{\kappa} = 100$, ta có **$\beta^\star = (99/101)^2 \approx 0.9608$**, giúp giảm số bước cần thiết đi **$\frac{\kappa}{\sqrt{\kappa}} = \sqrt{\kappa} = 100\times$** ($\approx 230$ bước so với $23{,}000$ bước).

<!--en:0dedd414-->
3. Tại $b = 32$, quá trình học **bị giới hạn bởi nhiễu** ($b \ll b_{\text{crit}}$) nên $\eta_{\text{eff}}$ bị khóa trần bởi quả cầu nhiễu; ở chế độ toàn tập ($b = 60{,}000$), nhiễu gradient bằng không và quá trình học **bị giới hạn bởi độ cong**, mở khóa bước $\eta_{\text{eff}}$ lớn gấp $32\times$ của động lượng.

<!--en:5126529b-->
::: {.slide title="Tóm tắt: động lượng quả cầu nặng và Nesterov"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:0382e49d-->
| Khái niệm / quy tắc | Biểu thức toán học | Tính chất chính | Chỉ dẫn thực hành |

<!--en:90440225-->
| **Vận tốc quả cầu nặng** | $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \mathbf{g}_t,\; \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\mathbf{v}_t$ | Khai triển thành $\sum_{k=0}^{t-1} \beta^k \mathbf{g}_{t-k}$ | Mặc định $\beta = 0.9$; tốn thêm 1 bộ đệm trạng thái mỗi tham số |

<!--en:71cf2ec9-->
| **Bước hiệu dụng và cửa sổ nhớ** | $\eta_{\text{eff}} = \frac{\eta}{1-\beta},\quad \tau = \frac{1}{1-\beta}$ | Hãm bước đan dấu xuống $\frac{\eta}{1+\beta}$; trần $\eta\lambda < 2(1+\beta)$ | Co giãn $\eta \propto (1-\beta)$ khi đổi $\beta$ dưới nhiễu |

<!--en:ce449060-->
| **Giảm chấn tới hạn và $\sqrt{\kappa}$** | $\beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2,\; \rho^\star = \frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}$ | Nghiệm phức khi $\beta \ge \beta_{\text{c}}$ có mô-đun $|z| = \sqrt{\beta}$ | Hạ độ phức tạp bước giới hạn bởi độ cong từ $O(\kappa)$ xuống $O(\sqrt{\kappa})$ |

<!--en:fc134325-->
| **Nhìn trước Nesterov** | $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \nabla f(\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1})$ | Đo độ cong ngay tại vị trí dự báo $\tilde{\mathbf{x}}_t$ | Dập tắt ngân dao động dưới giảm chấn; làm nền cho Muon (§{sec_muon}) |
