<!--en:99d95690-->
# Biến tiềm ẩn, EM và ELBO

<!--en:de44f430-->
Mọi hàm hợp lý ta từng gặp trong :numref:`sec_mdl-maximum_likelihood` đều là tích gọn gàng của các nhân tử – mỗi quan sát một nhân tử – nên phép lấy logarit biến nó thành một tổng có thể lấy đạo hàm theo từng số hạng. Sự thuận tiện đó dựa trên một giả định ngầm: ta quan sát được toàn bộ mọi đại lượng mà mô hình sinh ra.

<!--en:86822ac4-->
Trong thực tế, ta thường thiếu mất một mảnh dữ liệu then chốt. Hãy hình dung bạn thu thập $500$ phép đo lấy từ hai quần thể riêng biệt ($300$ từ quần thể thứ nhất và $200$ từ quần thể thứ hai), nhưng rồi phát hiện ra không ai ghi lại phép đo nào đến từ quần thể nào. Nếu những nhãn đó còn lưu lại, việc khớp mô hình chỉ tốn đúng một dòng cho mỗi quần thể: tỷ lệ pha trộn, trung bình và phương sai. Khi thiếu nhãn, xác suất của mỗi phép đo trở thành một tổng trên hai quần thể mà nó có thể xuất phát. Đáng tiếc là logarit của một tổng không tách ra được; mọi tham số bị cuốn chặt vào nhau trong từng số hạng và việc giải phương trình gradient bằng không không còn nghiệm dạng đóng. Đúng trở ngại này xuất hiện bất cứ khi nào một mô hình giải thích dữ liệu quan sát thông qua cấu trúc ẩn: cụm của một khách hàng, chủ đề của một văn bản hay mã ngẫu nhiên mà mạng sinh biến thành bức ảnh. Những đại lượng không quan sát được như vậy được gọi là *biến tiềm ẩn* (latent variable).

<!--en:55750c2b-->
Ý tưởng trung tâm của mục này rất giản dị nhưng hiệu quả đáng ngạc nhiên: đoán phần không nhìn thấy bằng các xác suất thay vì gán nhãn cứng, rồi khớp mô hình như thể những phán đoán mềm đó là dữ liệu thật. Điều làm nên sức mạnh của ý tưởng này là phán đoán của ta thậm chí không cần phải đúng ngay từ đầu. Với *bất kỳ* phán đoán xác suất nào, hàm mục tiêu dễ giải thu được cũng đều nằm bên dưới hàm log hợp lý thực và chạm khít vào hàm log hợp lý khi và chỉ khi phán đoán đó trùng với phân phối hậu nghiệm của các nhãn ẩn. Cận dưới này là kết quả then chốt cần ghi nhớ. Thuật toán cực đại hóa kỳ vọng (EM) leo trực tiếp trên cận dưới đó, trong khi suy luận biến phân và bộ tự mã hóa biến phân leo xấp xỉ trên nó mỗi khi phân phối hậu nghiệm chính xác vượt ngoài tầm tính toán.

<!--en:ba5cfc29-->
Chúng ta sẽ phát triển trọn vẹn ý tưởng duy nhất này từ đầu đến cuối: trước hết thiết lập mô hình hỗn hợp, tiếp đó xây dựng cận dưới và đo khoảng cách thiếu hụt của nó, rồi cuối cùng chạy thuật toán thu được trên $500$ điểm dữ liệu – một lần xuất phát từ điểm khởi tạo giúp khôi phục cả hai quần thể và một lần xuất phát đối xứng khiến thuật toán bị kẹt lại.

<!--en:7861a543-->
## Mô hình hỗn hợp

<!--en:430bb585-->
Ta hãy chuyển bài toán khuyết nhãn này sang ký hiệu toán học. Một mô hình xác suất có biến tiềm ẩn $z$ quy định một phân phối đồng thời trên cả đại lượng ẩn lẫn đại lượng quan sát được,

<!--en:0ea4afaa-->
mà trong đó ta chỉ quan sát được $x$. Để tính độ hợp lý của những gì thực sự nhìn thấy, ta phải lấy tổng khử hết mọi giá trị khả dĩ của biến ẩn (hoặc lấy tích phân khi $z$ liên tục), thu được hàm hợp lý *biên*:

<!--en:5bae3ffe-->
Nói bằng lời, xác suất mà mô hình gán cho $x$ cộng gộp mọi con đường mà mô hình có thể đã đi để sinh ra $x$, mỗi giá trị của biến ẩn ứng với một số hạng.

<!--en:394f126e-->
Ví dụ kinh điển nhất là **mô hình hỗn hợp Gauss** (GMM). Ở đây biến tiềm ẩn $z \in \{1,\ldots,K\}$ chọn thành phần thứ $k$ với xác suất pha trộn $\pi_k$, rồi quan sát được rút ra từ phân phối Gauss của thành phần đó: $x \mid z{=}k \sim \mathcal{N}(\mu_k, \sigma_k^2)$. Gộp cả $n$ quan sát lại, hàm âm log hợp lý (NLL) là

<!--en:53ef384b-->
Mọi rắc rối đều bắt nguồn từ phép lấy tổng nằm *bên trong* hàm logarit. Hàm logarit bị chặn lại ở tầng hỗn hợp và không bao giờ chạm tới từng hàm mật độ Gauss riêng lẻ – nơi lẽ ra nó đã triệt tiêu hàm mũ và để lại một biểu thức bậc hai đơn giản. Hãy đối chiếu với bài toán *dữ liệu đầy đủ*: nếu một nguồn tiên tri trao cho ta toàn bộ các nhãn $z_i$, hàm hợp lý sẽ tách rời hoàn toàn theo từng thành phần và ước lượng hợp lý cực đại sẽ quay về những ước lượng quen thuộc. Mỗi trọng số pha trộn $\pi_k$ đơn giản là tỷ lệ điểm thuộc về thành phần $k$ giống hệt ước lượng xác suất mặt ngửa $\hat\theta = n_H/n$ trong :numref:`sec_mdl-maximum_likelihood`, còn $\mu_k$ và $\sigma_k^2$ là trung bình mẫu và phương sai mẫu thông thường của những điểm đó. Vì bài toán chỉ khó khi thiếu nhãn, một chiến lược tự nhiên lập tức hiện ra: ước lượng các nhãn khuyết dưới dạng xác suất rồi giải bài toán dữ liệu đầy đủ dễ dàng kia.

<!--en:b828adc4-->
Một phán đoán xác suất như thế trông ra sao trên một điểm dữ liệu đơn lẻ? Xét một quan sát tại $x = 0.5$ dưới hai thành phần có trọng số bằng nhau là $\mathcal{N}(-1, 1)$ và $\mathcal{N}(1, 1)$. Mật độ của chúng tại $x = 0.5$ lần lượt tỷ lệ với $e^{-(1.5)^2/2} = e^{-1.125}$ và $e^{-(0.5)^2/2} = e^{-0.125}$, nên quy tắc Bayes gán cho thành phần bên trái xác suất hậu nghiệm

<!--en:8a5b272b-->
Thay vì ép phải chọn cứng một bên, quy tắc Bayes chia điểm dữ liệu theo tỷ lệ $27\%$ và $73\%$ giữa hai thành phần. Nếu dịch quan sát ra xa về bên phải, chẳng hạn tới $x = 3$, xác suất hậu nghiệm chắc chắn tới $99.8\%$ rằng điểm đó thuộc thành phần bên phải; nếu đặt nó ngay chính giữa tại $x = 0$, tỷ lệ chia đều $50\%$–$50\%$. Phán đoán mềm tỏ ra dứt khoát ở nơi dữ liệu rõ ràng và lưỡng lự đúng mức ở vùng hai thành phần chồng lấp nhau (:numref:`fig_mdl-prob-soft-resp`).

<!--en:2570b233-->
![Phép gán mềm dưới dạng tỷ số chiều cao mật độ cho hai thành phần có trọng số bằng nhau $\mathcal{N}(-1,1)$ và $\mathcal{N}(1,1)$. (a) Tại $x=0.5$, hai hàm mật độ có chiều cao $h_1$ và $h_2$, và thành phần bên trái nhận phần chia $r_1=h_1/(h_1+h_2)=0.27$. (b) Hai xác suất hậu nghiệm $r_1(x)$ và $r_2(x)$: chia đều tại $x=0$, chia $0.27$ và $0.73$ tại $x=0.5$, và đạt $0.998$ cho thành phần bên phải tại $x=3$.](../img/mdl-prob-soft-resp.svg)

<!--en:fad3c258-->
## Cận dưới bằng chứng

<!--en:8d71fdf4-->
Để biến chiến lược trực giác trên thành một thuật toán có bảo chứng toán học chặt chẽ, ta dựng một cận dưới cho hàm log hợp lý mà trong đó hàm logarit đi được vào bên trong dấu tổng. Gọi $q(z)$ là *bất kỳ* phân phối xác suất nào trên biến tiềm ẩn biểu diễn phán đoán mềm của ta. Nhân và chia bên trong hàm hợp lý biên cho $q(z)$ rồi áp dụng bất đẳng thức Jensen: vì hàm logarit là hàm lõm nên $\log \mathbb{E}[\cdot] \ge \mathbb{E}[\log(\cdot)]$ (:numref:`subsec_mdl-jensen`). Từ đó ta thu được

<!--en:15a82d7d-->
Ở đây các tổng chạy trên mọi $z$ có $q(z) > 0$. Nếu $q$ gán xác suất bằng không cho một giá trị $z$ nào đó mà tại đó phân phối đồng thời vẫn dương, dấu bằng đầu tiên đơn giản chuyển thành $\ge$ nên cận dưới vẫn hoàn toàn đúng. Để ý rằng xác suất biên $p(x\mid\boldsymbol{\theta})$ đóng cùng vai trò đối với biến tiềm ẩn $z$ giống như bằng chứng $P(X)$ (mẫu số của quy tắc Bayes trong :numref:`subsec_mdl-map`) đối với tham số mô hình: đó là xác suất của dữ liệu quan sát được sau khi đã lấy tổng khử mọi yếu tố không quan sát được. Vì lý do đó nó cũng được gọi là *bằng chứng* (evidence), và vế phải $\mathcal{L}(q, \boldsymbol{\theta})$ được gọi là **cận dưới bằng chứng** (**ELBO**). Tách logarit của thương số sẽ chia ELBO thành hai thành phần minh bạch:

<!--en:b7a8d92b-->
Số hạng thứ nhất là kỳ vọng của hàm log hợp lý *dữ liệu đầy đủ* – tức hàm mục tiêu dễ giải được lấy trung bình theo phán đoán mềm $q$. Số hạng thứ hai là entropy của phán đoán và hoàn toàn không phụ thuộc vào $\boldsymbol{\theta}$. Tuyệt vời hơn nữa, ta đo được chính xác khoảng chênh lệch giữa ELBO và hàm log hợp lý thực: khoảng cách đó chính là một phân kỳ KL, và cả EM lẫn suy luận biến phân đều đặt nền móng trên đồng nhất thức duy nhất này.

<!--en:6d599390-->
**Mệnh đề (độ hụt của ELBO là một phân kỳ KL).** *Với mọi $\boldsymbol{\theta}$ và mọi phân phối $q$ không đặt khối lượng xác suất ra ngoài miền giá trị của phân phối hậu nghiệm $p(z\mid x,\boldsymbol{\theta})$,*

<!--en:1b8e7035-->
*Do đó $\mathcal{L}(q,\boldsymbol{\theta}) \le \log p(x\mid\boldsymbol{\theta})$, và dấu bằng xảy ra khi và chỉ khi $q$ trùng với phân phối hậu nghiệm $p(z\mid x,\boldsymbol{\theta})$.*

<!--en:d52523c1-->
**Chứng minh.** Thay trực tiếp quy tắc Bayes $p(z\mid x,\boldsymbol{\theta}) = p(x,z\mid\boldsymbol{\theta})/p(x\mid\boldsymbol{\theta})$ vào định nghĩa của phân kỳ KL:

<!--en:42c05bfb-->
trong đó $\log p(x\mid\boldsymbol{\theta})$ đưa thẳng ra ngoài kỳ vọng vì không phụ thuộc vào $z$. Chuyển vế ta thu được :eqref:`eq_mdl-elbo-gap`. Theo bất đẳng thức Gibbs (:numref:`subsec_mdl-max-entropy-derivation`), phân kỳ KL luôn không âm và chỉ triệt tiêu khi và chỉ khi hai đối số của nó trùng nhau. $\blacksquare$

<!--en:f9d09604-->
Ta hãy kiểm tra đồng nhất thức này trên ví dụ cụ thể $x = 0.5$ ở tiểu mục trước. Tại đó log bằng chứng thực bằng $\log p(x) = -1.42$. Nếu dùng phán đoán lưỡng lự $q = (\tfrac{1}{2}, \tfrac{1}{2})$, ELBO có giá trị $-1.54$, và phần hụt đi $0.12$ nat chính xác bằng phân kỳ KL từ $(\tfrac{1}{2}, \tfrac{1}{2})$ tới phân phối hậu nghiệm $(0.27, 0.73)$. Nói cách khác, cận dưới thấp hơn log bằng chứng đúng một lượng bằng độ lệch giữa phán đoán của ta với phân phối hậu nghiệm thực chứ không thêm bất cứ thứ gì khác. :numref:`fig_mdl-prob-elbo` minh họa hành vi của cận dưới này khi $\boldsymbol{\theta}$ thay đổi.

<!--en:2d31f30c-->
![Bằng chứng và cận dưới của nó. Với một phán đoán cố định $q$, đường ELBO $\mathcal{L}(q,\theta)$ nằm bên dưới đường bằng chứng $\log p(x\mid\theta)$ tại mọi $\theta$, và khoảng hở theo phương thẳng đứng giữa hai đường cong chính là phân kỳ KL từ $q$ tới phân phối hậu nghiệm $p(z\mid x,\theta)$. Trong EM, bước E đặt $q$ bằng đúng phân phối hậu nghiệm tại nghiệm lặp hiện tại $\theta^{(t)}$, khép kín khoảng hở để cận dưới tiếp xúc với đường bằng chứng tại đó; bước M sau đó leo dọc theo cận dưới lên đỉnh $\theta^{(t+1)}$. Vì cận dưới chạm đường bằng chứng tại $\theta^{(t)}$ và không bao giờ vượt lên trên đường bằng chứng, giá trị bằng chứng tại $\theta^{(t+1)}$ chắc chắn không thấp hơn tại $\theta^{(t)}$.](../img/mdl-prob-elbo.svg)

<!--en:c259d428-->
## Cực đại hóa kỳ vọng

<!--en:896b4d10-->
Đồng nhất thức ELBO biến bài toán tối ưu hóa hóc búa của ta thành **leo đồi theo tọa độ** trên $\mathcal{L}(q, \boldsymbol{\theta})$: cực đại hóa theo một đối số trong khi giữ cố định đối số kia, đổi vai cho nhau rồi lặp lại. Với tập dữ liệu $X = \{x_1,\ldots,x_n\}$ gồm các quan sát độc lập, cận dưới áp dụng riêng cho từng quan sát rồi cộng lại trên toàn tập dữ liệu với một phán đoán $q_i$ cho mỗi điểm dữ liệu. Thuật toán **cực đại hóa kỳ vọng** (EM) luân phiên giữa hai tọa độ này :cite:`Dempster.Laird.Rubin.1977`:

<!--en:787bd987-->
* **Bước E.** Giữ cố định $\boldsymbol{\theta}^{(t)}$ và cực đại hóa theo các phán đoán $q_i$. Theo điều kiện xảy ra dấu bằng trong :eqref:`eq_mdl-elbo-gap`, lựa chọn tối ưu cho từng điểm dữ liệu chính là phân phối hậu nghiệm chính xác của nó, $q_i^{(t)}(z) = p(z \mid x_i, \boldsymbol{\theta}^{(t)})$. Bước này ép mọi độ hụt KL về 0 và làm cho cận dưới *chặt* tại bộ tham số hiện tại: $\sum_i \mathcal{L}(q_i^{(t)}, \boldsymbol{\theta}^{(t)}) = \log P(X\mid\boldsymbol{\theta}^{(t)})$.

<!--en:00938340-->
* **Bước M.** Giữ cố định các phán đoán $q_i^{(t)}$ và cực đại hóa theo bộ tham số $\boldsymbol{\theta}$:

  $$
  \boldsymbol{\theta}^{(t+1)} = \mathop{\mathrm{argmax}}_{\boldsymbol{\theta}} \sum_i \mathbb{E}_{q_i^{(t)}}\big[\log p(x_i, z\mid\boldsymbol{\theta})\big],
  $$

  trong đó các số hạng entropy $H(q_i^{(t)})$ bị lược bỏ vì không phụ thuộc vào $\boldsymbol{\theta}$. Ta quay trở lại đúng hàm mục tiêu dữ liệu đầy đủ dễ giải, với các xác suất mềm đóng thế chỗ cho những nhãn tiên tri bị khuyết.

<!--en:090700c3-->
Vì sao ta có thể tin cậy quy trình luân phiên này? Bởi cấu trúc hình học trong :numref:`fig_mdl-prob-elbo` đảm bảo rằng mỗi bước lặp đều cải thiện (hoặc tệ nhất là giữ nguyên) hàm log hợp lý thực.

<!--en:8be9f0e1-->
**Mệnh đề (EM không bao giờ làm giảm hàm hợp lý).** *Mọi vòng lặp EM đều thỏa mãn $\log P(X\mid\boldsymbol{\theta}^{(t+1)}) \ge \log P(X\mid\boldsymbol{\theta}^{(t)})$.*

<!--en:84ab2315-->
**Chứng minh.** Nối tiếp nhau ba khẳng định một dòng:

<!--en:2c65b5d8-->
Bất đẳng thức thứ nhất là cận dưới ELBO :eqref:`eq_mdl-elbo` tính tại bộ tham số mới, bất đẳng thức thứ hai đúng vì bước M cực đại hóa cận dưới theo $\boldsymbol{\theta}$, và đẳng thức cuối cùng là độ chặt có được từ bước E. $\blacksquare$

<!--en:96bcb481-->
Đối với mô hình hỗn hợp Gauss, cả hai bước đều giải được dưới dạng đóng. Bước E tính các **mức trách nhiệm** (responsibilities) – xác suất hậu nghiệm rằng điểm thứ $i$ được sinh ra bởi thành phần thứ $k$, giống hệt phép tính tay ta đã làm cho $x = 0.5$:

<!--en:b89ce092-->
Bước M sau đó khớp lại từng thành phần bằng phép đếm và lấy trung bình có trọng số trách nhiệm. Ký hiệu $n_k = \sum_i r_{ik}$ là số điểm hiệu dụng được gán cho thành phần $k$, ta thu được

<!--en:5823e2ee-->
Hãy để ý xem những công thức này quen thuộc tới mức nào: chúng chính là các ước lượng dữ liệu đầy đủ thông thường (tỷ lệ pha trộn, trung bình mẫu và phương sai mẫu) nhưng đã được làm mềm. Thay vì bỏ một phiếu bầu cứng cho một thành phần duy nhất, mỗi điểm dữ liệu chia lá phiếu của mình cho các thành phần theo tỷ lệ trách nhiệm. Thậm chí nếu ta buộc mọi thành phần dùng chung một phương sai cố định $\sigma^2$ rồi cho $\sigma^2 \to 0$, các mức trách nhiệm sẽ cứng lại thành phép gán $0/1$ vào tâm gần nhất, đưa EM suy biến thẳng về thuật toán K-means.

<!--en:49ccbd05-->
Toàn bộ thuật toán chỉ gói gọn trong khoảng mười hai dòng mã. Ta hãy sinh $300$ điểm từ $\mathcal{N}(-2, 0.8^2)$ cùng $200$ điểm từ $\mathcal{N}(1.5, 0.6^2)$ và viết hàm ngắn `em` cho hỗn hợp một chiều gồm $K$ phân phối Gauss, lưu lại hàm log hợp lý ở từng bước bên cạnh bộ tham số khớp được cuối cùng.

<!--en:5829deca-->
Mệnh đề của ta đảm bảo hàm log hợp lý không bao giờ giảm, nhưng không nói gì về tốc độ leo đồi của EM. Ta hãy thử nghiệm từ một điểm khởi tạo khá tệ gồm hai thành phần phương sai đơn vị chồng lấp mạnh đặt tâm tại $\pm 0.5$, chạy $30$ vòng lặp và kiểm tra sáu giá trị log hợp lý đầu tiên cùng bước cuối cùng.

<!--en:65eaf735-->
Hàm log hợp lý tăng thêm khoảng $400$ nat, từ xấp xỉ $-1{,}280$ lên xấp xỉ $-860$ (cả hai con số dao động vài chục nat tùy mẫu ngẫu nhiên). Đáng chú ý là hầu như toàn bộ mức tăng diễn ra ngay lập tức: chỉ sau sáu bước, hàm log hợp lý đã nằm cách giá trị cuối cùng khoảng một nat, và các trọng số, trung bình cùng độ lệch chuẩn khôi phục được đều nằm cách bộ tham số sinh dữ liệu thực $(0.6, 0.4)$, $(-2, 1.5)$ và $(0.8, 0.6)$ trong khoảng $0.2$.

<!--en:1e99e125-->
Dù hội tụ gọn gàng như vậy, EM vẫn đi kèm bốn hạn chế đáng lưu tâm. Hạn chế đầu tiên là vô hại: hoán vị nhãn của $K$ thành phần tạo ra $K!$ bản sao y hệt nhau của mỗi điểm cực đại. Hiện tượng *tráo nhãn* này giống hệt tính không nhận dạng được khi ta hoán vị các nút ẩn của một mạng nơ-ron và không làm cho nghiệm nào kém đi so với nghiệm nào.

<!--en:6b398a63-->
Hạn chế thứ hai đáng kể hơn nhiều: EM dừng lại ngay tại điểm dừng đầu tiên mà nó chạm tới, bất kể điểm đó có phải cực đại toàn cục hay không. Một phép khởi tạo đối xứng phơi bày rất rõ điều này. Trước khi chạy ô mã kế tiếp, bạn hãy tạm dừng và đoán xem EM sẽ làm gì nếu cả hai thành phần bắt đầu với cùng một trung bình và cùng một độ lệch chuẩn.

<!--en:9f455298-->
Hai thành phần không bao giờ tách nhau ra. Vì bắt đầu giống hệt nhau nên chúng nhận mức trách nhiệm như nhau trên từng điểm dữ liệu, khiến bước M tiếp tục khóa chặt chúng làm một. EM dừng lại ở nghiệm khớp một phân phối Gauss duy nhất – chỉ gồm trung bình và độ lệch chuẩn chung của toàn bộ tập dữ liệu, thấp hơn nghiệm hai cụm tới hơn $100$ nat. Mọi điểm bất động của EM đều là điểm dừng của hàm hợp lý chứ không nhất thiết là điểm cực đại, đó là lý do người làm thực hành thường chạy lại EM từ nhiều khởi tạo ngẫu nhiên khác nhau. Khởi tạo ngẫu nhiên cũng phá vỡ đúng tính đối xứng tương tự giữa các nút ẩn trong một tầng mạng nơ-ron (:numref:`sec_numerical_stability`): những nút bắt đầu bằng nhau sẽ nhận gradient bằng nhau và giữ nguyên bằng nhau mãi mãi.

<!--en:9f7906c0-->
Hạn chế thứ ba là một nét kỳ dị của các mô hình hỗn hợp liên tục: bản thân hàm hợp lý không bị chặn trên. Hãy đặt thành phần thứ hai đè thẳng lên điểm dữ liệu đầu tiên $\mu_2 = x_1$ với trọng số $\pi_2 = 1/n$ và độ lệch chuẩn $\epsilon$. Mật độ của nó tại $x_1$ bằng $\tfrac{1}{n}(2\pi)^{-1/2}\epsilon^{-1}$, trong khi thành phần thứ nhất tiếp tục bao phủ $n - 1$ điểm còn lại, cho ta

<!--en:a851b98a-->
trong đó hằng số gom toàn bộ đóng góp của $n - 1$ điểm kia. Khi $\epsilon \to 0$, hàm âm log hợp lý lao thẳng xuống $-\infty$: "nghiệm" hợp lý cực đại toàn cục chỉ đơn giản là một gai nhọn cao vô hạn cắm trên một điểm dữ liệu duy nhất (:numref:`fig_mdl-prob-gmm-spikes`). Áp đặt một mức sàn dưới cho phương sai hoặc đặt phân phối tiên nghiệm lên phương sai sẽ loại bỏ các gai suy biến này. Một khi tập các bộ tham số tốt ít nhất bằng điểm khởi đầu là tập compact, mọi điểm giới hạn của EM đều được đảm bảo là điểm dừng của bài toán đã điều chuẩn :cite:`Wu.1983`.

<!--en:3f1be359-->
![Cực đại suy biến của hàm hợp lý hỗn hợp Gauss. Thành phần thứ nhất (màu xanh) bao phủ $n-1$ điểm dữ liệu (các chấm). Thành phần thứ hai (màu cam) đặt ngay trên điểm còn lại $\mu_2=x_1$ với độ lệch chuẩn $\sigma_2=\epsilon$. Khi $\epsilon$ co nhỏ từ $0.3$ xuống $0.1$ rồi $0.03$, mật độ tại $x_1$ tăng theo tỷ lệ $1/\epsilon$ và kéo hàm hợp lý tăng theo không giới hạn.](../img/mdl-prob-gmm-spikes.svg)

<!--en:ec44357c-->
Hạn chế thứ tư chính là động lực mở đường vượt ra ngoài EM. Phép chứng minh tính đơn điệu của ta dựa vào việc thay phân phối hậu nghiệm *chính xác* ở bước E; bất cứ khi nào buộc phải chấp nhận bước E xấp xỉ, bảo chứng đó không còn nữa. Chẳng hạn, *bộ tự mã hóa biến phân* (variational autoencoder) :cite:`Kingma.Welling.2014` giữ nguyên cùng hàm mục tiêu ELBO nhưng thay hậu nghiệm chính xác từng điểm bằng một mạng nơ-ron mã hóa $q_{\boldsymbol{\phi}}(z\mid x)$ huấn luyện đồng thời với bộ giải mã, bởi một mạng sinh sâu phi tuyến không hề có phân phối hậu nghiệm dạng đóng. Thay vì các bước EM chính xác, mô hình leo trên ELBO bằng gradient ngẫu nhiên.

<!--en:8e333f01-->
Tới đây, cận dưới đã vươn xa hơn thuật toán khai sinh ra nó. Không có điều kiện nào trong ELBO bắt buộc biến ẩn $z$ phải là nhãn cụm: nếu ta đặt chính các tham số mô hình vào vị trí của $z$, phân phối hậu nghiệm mà bước E yêu cầu trở thành phân phối hậu nghiệm trên các tham số – đúng đối tượng mà ta còn bỏ ngỏ ở cuối :numref:`sec_mdl-maximum_likelihood`. Phân phối hậu nghiệm đó cũng hiếm khi có dạng đóng, vì vậy :numref:`sec_mdl-bayesian-computation` sẽ chuyển sang các phương pháp thực tiễn dùng để xấp xỉ và lấy mẫu từ nó.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:eeae3131-->
Khi mô hình chứa các biến ẩn, hàm hợp lý biên của nó nhốt phép lấy tổng vào bên trong hàm logarit, biến công việc lẽ ra chỉ là đếm và lấy trung bình đơn giản thành một bài toán tối ưu hóa không có nghiệm dạng đóng. Đưa thêm một phán đoán xác suất $q$ trên các biến ẩn giúp khôi phục lại hàm mục tiêu dữ liệu đầy đủ dễ giải dưới dạng một cận dưới: ELBO thấp hơn log bằng chứng đúng một lượng bằng phân kỳ KL từ $q$ tới phân phối hậu nghiệm tiềm ẩn thực. EM luân phiên giữa việc khép kín khoảng hở đó (bước E) và cực đại hóa cận dưới thu được theo các tham số (bước M). Dù mỗi vòng lặp đều được đảm bảo không bao giờ làm giảm hàm hợp lý, EM vẫn có thể dừng tại các điểm dừng không tối ưu, đòi hỏi sàn phương sai hoặc phân phối tiên nghiệm để ngăn các gai suy biến trong hỗn hợp liên tục, và cần phân phối hậu nghiệm chính xác để giữ được bảo chứng đơn điệu.

<!--en:2294243a-->
## Bài tập

<!--en:567c5f51-->
1. [code] **Tốc độ EM và lượng thông tin khuyết.** ● Xét mô hình hỗn hợp
   $p(x\mid\pi)=\pi f_0(x)+(1-\pi)f_1(x)$ với hai thành phần đã biết
   $f_0=\mathcal N(\cdot\,;0,1)$ và $f_1=\mathcal N(\cdot\,;\Delta,1)$, trong đó
   chỉ có trọng số pha trộn $\pi$ là chưa biết.
    1. Hãy chứng minh rằng EM cập nhật trọng số theo quy tắc $\pi^{(t+1)}=M(\pi^{(t)})$ với
       $M(\pi)=\tfrac1n\sum_i r_i(\pi)$ và mức trách nhiệm
       $r_i(\pi)=\pi f_0(x_i)/p(x_i\mid\pi)$.
    1. Ở gần điểm bất động $\hat\pi=M(\hat\pi)$, mỗi vòng lặp nhân
       sai số với hệ số xấp xỉ $M'(\hat\pi)$. Định nghĩa lượng thông tin quan sát được
       $I_{\textrm{obs}}=-\frac{d^2}{d\pi^2}\sum_i\log p(x_i\mid\pi)$ tại
       $\hat\pi$ và lượng thông tin dữ liệu đầy đủ
       $I_{\textrm{com}}=n/(\hat\pi(1-\hat\pi))$ mà các nhãn sẽ mang lại
       nếu được quan sát trực tiếp (đối chiếu với :numref:`sec_mdl-maximum_likelihood`). Hãy chứng minh
       rằng

       $$M'(\hat\pi)=1-\frac{I_{\textrm{obs}}}{I_{\textrm{com}}}.$$

       Hãy biểu diễn cả hai vế theo các mức trách nhiệm và sử dụng đẳng thức
       $\sum_i r_i(\hat\pi)=n\hat\pi$. :citet:`Dempster.Laird.Rubin.1977`
       chứng minh dạng tổng quát của kết quả này: tốc độ hội tụ của EM được
       quyết định bởi tỷ lệ thông tin bị các biến tiềm ẩn che khuất.
    1. Hãy lấy mẫu $n=10{,}000$ điểm với $\pi=0.3$ ứng với từng giá trị
       $\Delta\in\{0.5,1,2,4\}$, chạy EM từ $\pi^{(0)}=0.5$ và so sánh
       tỷ số sai số liên tiếp đo được với dự đoán ở câu (b).
       Lấy $\hat\pi$ từ một lần chạy dài, mỗi giá trị
       $\Delta$ cần bao nhiêu vòng lặp để đưa sai số xuống dưới $10^{-6}$?
    1. Tỷ số $I_{\textrm{obs}}/I_{\textrm{com}}$ ngụ ý điều gì về
       sai số chuẩn của $\hat\pi$ khi so sánh với một tập dữ liệu có cùng kích thước
       nhưng quan sát được đầy đủ nhãn?
   :exlabel:`ex_mdl-maximum-likelihood-em-missing-information`

<!--en:6e7f89ec-->
1. **Tính tay cận dưới.** Lấy quan sát đơn lẻ $x=0.5$ cùng hai
   thành phần có trọng số bằng nhau $\mathcal N(-1,1)$ và $\mathcal N(1,1)$ trong
   bài học.
    1. Hãy tính $\log p(x)$ cùng giá trị ELBO :eqref:`eq_mdl-elbo` ứng với
       phán đoán đều $q=(\tfrac12,\tfrac12)$ và ứng với phân phối hậu nghiệm
       $q=(0.27,0.73)$, qua đó kiểm chứng các con số nêu trong bài.
    1. Hãy kiểm chứng :eqref:`eq_mdl-elbo-gap` cho phán đoán đều bằng cách tính trực tiếp
       phân kỳ KL.
    1. Một phán đoán cứng dồn toàn bộ xác suất của $q$ vào thành phần bên phải. Hãy tính ELBO
       và độ hụt của nó. Một thuật toán luân phiên giữa phán đoán cứng và bước M
       vẫn không bao giờ làm giảm ELBO; vì sao hàm log hợp lý của nó không còn
       được đảm bảo tăng lên?
   :exlabel:`ex_mdl-latent-elbo-by-hand`

<!--en:141dc39e-->
1. **K-means dưới góc nhìn giới hạn.** Giả sử cả $K$ thành phần của hỗn hợp Gauss đều có
   trọng số bằng nhau và dùng chung một phương sai cố định $\sigma^2$ sao cho chỉ các trung bình
   được khớp từ dữ liệu.
    1. Hãy viết mức trách nhiệm $r_{ik}$ dưới dạng hàm softmax của
       $-(x_i-\mu_k)^2/(2\sigma^2)$ theo chỉ số $k$. Đại lượng nào đóng vai trò
       nhiệt độ? Hãy chứng minh rằng khi $\sigma^2\to0$, trách nhiệm của
       trung bình gần nhất tiến về $1$ bất cứ khi nào trung bình gần nhất đó là duy nhất.
    1. Hãy chứng minh rằng bước M :eqref:`eq_mdl-gmm-mstep` khi đó đặt mỗi trung bình bằng
       trung bình cộng của các điểm được gán cho nó, và hai bước kết hợp lại
       không bao giờ làm tăng $\sum_i (x_i-\mu_{z_i})^2$, với $z_i$ là
       thành phần được gán cho điểm thứ $i$.
    1. Trong phép khởi tạo đối xứng nêu trong bài, hai trung bình bắt đầu tại cùng một
       điểm. Thuật toán K-means làm gì từ điểm xuất phát như vậy, và điều đó gợi ý
       gì về cách một bản lập trình nên phá thế đồng hạng?
   :exlabel:`ex_mdl-latent-kmeans-limit`

<!--en:3bdcae96-->
[Thảo luận](https://d2l.discourse.group/t/36881)

<!--en:188cac3e-->
Mô hình biến tiềm ẩn, EM và ELBO<br>**mô hình hỗn hợp · hàm log hợp lý biên · mức trách nhiệm mềm · cận dưới bằng chứng · leo đồi theo tọa độ · các cạm bẫy**

<!--en:e2108015-->
::: {.slide title="500 điểm từ hai quần thể nhưng bị mất nhãn"}

<!--en:25d9aa8a-->
[Động lực và bài toán cốt lõi]{.kicker}

<!--en:947d039a-->
- **Khi quan sát được nhãn (dữ liệu đầy đủ):** Khớp $K$ quần thể Gauss chỉ cần công thức dạng đóng của tỷ lệ mẫu, trung bình mẫu và phương sai mẫu trên từng cụm.

<!--en:c2a79c8f-->
- **Khi mất nhãn (biến tiềm ẩn):** Xác suất của mỗi quan sát là tổng trên các quần thể ẩn, nhốt phép lấy tổng vào bên trong hàm logarit của độ hợp lý.

<!--en:3063ee5a-->
- **Chiến lược thống nhất:** Thay các nhãn khuyết bằng xác suất hậu nghiệm mềm $q(z)$ và cực đại hóa **cận dưới bằng chứng (ELBO)**.

<!--en:1a8aa33b-->
::: {.slide title="Hàm hợp lý đồng thời và hàm hợp lý biên với biến tiềm ẩn"}

<!--en:2eaee2f0-->
[Cấu trúc sinh dữ liệu]{.kicker}

<!--en:0aea5f6e-->
- **Quy trình sinh ($z \to x$):** Trước hết lấy mẫu nguyên nhân ẩn $z \sim p(z \mid \boldsymbol{\theta})$, sau đó sinh quan sát $x \sim p(x \mid z, \boldsymbol{\theta})$.

<!--en:b1c517f4-->
- **Hàm hợp lý biên (bằng chứng):** Vì chỉ quan sát được $x$, $p(x \mid \boldsymbol{\theta})$ phải lấy tổng hoặc tích phân qua mọi trạng thái tiềm ẩn khả dĩ $z$.

<!--en:9a9fb89b-->
::: {.slide title="Tiên tri dữ liệu đầy đủ so với NLL hỗn hợp trên dữ liệu quan sát"}

<!--en:34af3598-->
[Mô hình hỗn hợp Gauss]{.kicker}

<!--en:e7920b93-->
- **Tiên tri dữ liệu đầy đủ (biết $z_i$):** Hàm logarit tác động thẳng vào $\mathcal{N}(x_i; \mu_{z_i}, \sigma_{z_i}^2)$, tách rời bài toán thành $K$ hàm bậc hai có nghiệm dạng đóng.

<!--en:631cc901-->
- **Hỗn hợp quan sát thực tế ($z_i$ ẩn):** Tổng $\sum_{k=1}^K$ nằm *bên trong* $\log(\cdot)$, ràng buộc chặt cả $3K$ tham số qua từng điểm dữ liệu.

<!--en:3165b219-->
::: {.slide title="Phán đoán xác suất mềm qua quy tắc Bayes"}

<!--en:900d509d-->
[Mức trách nhiệm hậu nghiệm]{.kicker}

<!--en:c9e33f82-->
- **Trách nhiệm phân số:** Dưới hỗn hợp $0.5\,\mathcal{N}(-1, 1) + 0.5\,\mathcal{N}(1, 1)$, quy tắc Bayes phân bổ mềm điểm $x = 0.5$ ($27\%$ cho thành phần $1$, $73\%$ cho thành phần $2$).

<!--en:1cb2d43c-->
- **Độ bất định trơn:** Trách nhiệm chia đều $50/50$ tại $x = 0$ và sắc nét dần thành $0.2\% / 99.8\%$ khi ra tới $x = 3$.

<!--en:99d26885-->
::: {.slide title="Thiết lập cận dưới bằng chứng (ELBO)"}

<!--en:19a1ff5f-->
[Bất đẳng thức Jensen]{.kicker}

<!--en:2183e6e3-->
- **Đưa $\log$ vào trong dấu tổng:** Với *mọi* phân phối $q(z)$ trên các trạng thái tiềm ẩn, tính lõm của hàm $\log$ ($\log \mathbb{E}_q[Y] \ge \mathbb{E}_q[\log Y]$) mang lại một cận dưới toàn cục.

<!--en:2c20e460-->
- **Log mật độ đồng thời dễ tính:** Bên trong $\mathcal{L}(q, \boldsymbol{\theta})$, hàm logarit tác động trực tiếp lên tích dữ liệu đầy đủ $p(x, z \mid \boldsymbol{\theta})$.

<!--en:e76ab7cd-->
::: {.slide title="Cấu trúc của ELBO: năng lượng cộng entropy"}

<!--en:dd6762a2-->
[Phân rã cận dưới]{.kicker}

<!--en:e2820c9c-->
- **Log hợp lý dữ liệu đầy đủ kỳ vọng ($\mathbb{E}_q[\log p(x, z \mid \boldsymbol{\theta})]$):** Hàm mục tiêu tiên tri dễ giải được đánh trọng số bởi các xác suất mềm $q(z)$.

<!--en:0c723a23-->
- **Khoản thưởng entropy Shannon ($H(q) = -\sum_z q(z)\log q(z)$):** Khuyến khích các phán đoán $q(z)$ dàn trải và biến mất khi tối ưu hóa theo $\boldsymbol{\theta}$.

<!--en:53a4db3c-->
::: {.slide title="Phân rã nền tảng ELBO–KL"}

<!--en:521417a9-->
[Đồng nhất thức độ hụt chính xác]{.kicker}

<!--en:ffc068f0-->
- **Đồng nhất thức chính xác cho độ hụt:** Thay $p(x, z \mid \boldsymbol{\theta}) = p(z \mid x, \boldsymbol{\theta})\,p(x \mid \boldsymbol{\theta})$ vào $\mathcal{L}(q, \boldsymbol{\theta})$ chứng minh được:
  $$\log p(x \mid \boldsymbol{\theta}) = \mathcal{L}(q, \boldsymbol{\theta}) + D_{\mathrm{KL}}\bigl(q(z) \,\|\, p(z \mid x, \boldsymbol{\theta})\bigr)$$

<!--en:341d5d53-->
- **Tính không âm và độ chặt:** Vì $D_{\mathrm{KL}} \ge 0$ nên $\mathcal{L}(q, \boldsymbol{\theta}) \le \log p(x \mid \boldsymbol{\theta})$ ở khắp nơi, và dấu bằng ($\mathcal{L} = \log p$) xảy ra khi và chỉ khi $q(z) = p(z \mid x, \boldsymbol{\theta})$.

<!--en:2981fb5f-->
- **Tiếp xúc hình học:** Đặt $q$ bằng phân phối hậu nghiệm tại $\boldsymbol{\theta}^{(t)}$ làm đường cong cận dưới tiếp xúc khít với đường cong log hợp lý thực tại $\boldsymbol{\theta}^{(t)}$.

<!--en:6076c2e7-->
::: {.slide title="Ví dụ chi tiết: tính tay độ hụt ELBO"}

<!--en:32af94d5-->
[Kiểm chứng số tại x = 0.5]{.kicker}

<!--en:056db6a5-->
- **Đồng nhất thức chính xác tại $x = 0.5$ ($\log p(x) = -1.42$):** Với mọi phán đoán $q(z)$, tổng $\mathcal{L}(q) + D_{\mathrm{KL}}(q \,\|\, p(z \mid x)) = -1.42$ nat.

<!--en:fb7e4fa2-->
- **Hậu nghiệm chính xác $q = (0.27, 0.73)$:** Đạt $\mathcal{L} = -1.42$ với độ hụt KL bằng không.

<!--en:9dc1a733-->
- **Vì sao gán cứng $(0, 1)$ hụt hơn gấp đôi so với phân phối đều $(0.5, 0.5)$:** Đặt $q = (0, 1)$ đánh mất toàn bộ khoản thưởng entropy ($H(q) = 0$), chịu độ hụt KL tới $0.31$ nat so với $0.12$ nat của $(0.5, 0.5)$.

<!--en:47d3322a-->
::: {.slide title="Cực đại hóa kỳ vọng dưới góc nhìn leo đồi theo tọa độ"}

<!--en:2c8c2152-->
[Thuật toán EM]{.kicker}

<!--en:d3c9beb3-->
- **Bước E (kỳ vọng):** Giữ cố định $\boldsymbol{\theta}^{(t)}$ và đặt từng $q_i^{(t)}(z) = p(z \mid x_i, \boldsymbol{\theta}^{(t)})$, khép độ hụt KL về 0 để ELBO chạm đúng $\log P(X \mid \boldsymbol{\theta}^{(t)})$.

<!--en:568ce410-->
- **Bước M (cực đại hóa):** Giữ cố định các mức trách nhiệm $q_i^{(t)}$ và cực đại hóa kỳ vọng hàm log hợp lý dữ liệu đầy đủ theo $\boldsymbol{\theta}$:
  $$\boldsymbol{\theta}^{(t+1)} = \mathop{\mathrm{argmax}}_{\boldsymbol{\theta}} \sum_{i=1}^n \mathbb{E}_{q_i^{(t)}(z)}\bigl[\log p(x_i, z \mid \boldsymbol{\theta})\bigr]$$

<!--en:e866e8ac-->
::: {.slide title="Định lý: EM cải thiện đơn điệu hàm hợp lý"}

<!--en:bdad95e5-->
[Bảo chứng hội tụ]{.kicker}

<!--en:0e2652b2-->
Vì sao một bước EM không bao giờ làm giảm hàm log hợp lý dữ liệu quan sát thực $\log P(X \mid \boldsymbol{\theta})$? Nối ba hệ thức dưới đây chứng minh tính đơn điệu chỉ trong một dòng:

<!--en:18313e36-->
1. **Cận dưới toàn cục ($\ge$):** ELBO là cận dưới hợp lệ của $\log P(X \mid \boldsymbol{\theta})$ tại bộ tham số mới $\boldsymbol{\theta}^{(t+1)}$ với mọi $q_i^{(t)}$.

<!--en:ffae6963-->
2. **Tối ưu hóa ở bước M ($\ge$):** Chọn $\boldsymbol{\theta}^{(t+1)}$ cực đại hóa cận dưới đảm bảo $\sum_i \mathcal{L}(q_i^{(t)}, \boldsymbol{\theta}^{(t+1)}) \ge \sum_i \mathcal{L}(q_i^{(t)}, \boldsymbol{\theta}^{(t)})$.

<!--en:8c05bab0-->
3. **Độ chặt ở bước E ($=$):** Vì $q_i^{(t)}$ được đặt bằng đúng phân phối hậu nghiệm tại $\boldsymbol{\theta}^{(t)}$ nên độ hụt KL tại $\boldsymbol{\theta}^{(t)}$ bằng không.

<!--en:d015de11-->
**Vì sao hậu nghiệm chính xác quan trọng:** Nếu một thuật toán thay bước E bằng phép gán cứng $0/1$, nó vẫn leo đơn điệu trên ELBO, nhưng vì bước thứ ba không còn là đẳng thức nên hàm log hợp lý thực $\log P(X \mid \boldsymbol{\theta})$ không còn được đảm bảo tăng lên.

<!--en:b74b414b-->
::: {.slide title="Công thức cập nhật EM dạng đóng cho hỗn hợp Gauss"}

<!--en:2def85f6-->
[Đếm mềm và lấy trung bình mềm]{.kicker}

<!--en:5df931b0-->
Áp dụng bước E và bước M cho mô hình hỗn hợp Gauss $K$ thành phần cho ra các thống kê mẫu có trọng số trách nhiệm hết sức gọn gàng:

<!--en:1bc5666c-->
- **Bước E (trách nhiệm hậu nghiệm $r_{ik} = q_i(z=k)$):**
  $$r_{ik} = \frac{\pi_k\,\mathcal{N}(x_i;\, \mu_k, \sigma_k^2)}{\sum_{j=1}^K \pi_j\,\mathcal{N}(x_i;\, \mu_j, \sigma_j^2)}$$

<!--en:5e80c9b4-->
- **Bước M (số đếm, trung bình và phương sai có trọng số với $n_k = \sum_{i=1}^n r_{ik}$):**
  $$\pi_k \leftarrow \frac{n_k}{n}, \qquad \mu_k \leftarrow \frac{1}{n_k}\sum_{i=1}^n r_{ik}\,x_i, \qquad \sigma_k^2 \leftarrow \frac{1}{n_k}\sum_{i=1}^n r_{ik}(x_i - \mu_k)^2$$

<!--en:6cbd0af5-->
- **K-means là giới hạn khi phương sai tiến về 0:** Khi $\pi_k = 1/K$ và mọi thành phần dùng chung phương sai cố định $\sigma^2 \to 0$, các trách nhiệm softmax $r_{ik} \propto \exp\bigl(-(x_i-\mu_k)^2/(2\sigma^2)\bigr)$ cứng lại thành hàm chỉ báo $0/1$ cho tâm cụm gần nhất.

<!--en:c412c457-->
::: {.slide title="Lập trình EM cho hỗn hợp Gauss một chiều trong NumPy"}

<!--en:a4fbb6b9-->
[Lập trình mã nguồn]{.kicker}

<!--en:d39d141d-->
Trong NumPy vector hóa, toàn bộ vòng lặp EM cho $n = 500$ quan sát từ $0.6\,\mathcal{N}(-2.0, 0.8^2) + 0.4\,\mathcal{N}(1.5, 0.6^2)$ chỉ mất khoảng mười hai dòng mã:

<!--en:8ec3411d-->
::: {.slide title="Lập trình EM cho hỗn hợp Gauss một chiều trong NumPy (tiếp)"}

<!--en:a4fbb6b9-2-->
[Lập trình mã nguồn]{.kicker}

<!--en:045782e9-->
Phát rộng `x[:, None]` có kích thước `(n, 1)` với các mảng tham số có kích thước `(K,)` giúp tính ma trận mật độ đồng thời `joint` cỡ `(n, K)` chỉ trong một bước; chuẩn hóa theo hàng cho `r` (bước E) và lấy tổng theo cột cho `n_k` (bước M).

<!--en:50ac8a6a-->
::: {.slide title="Hội tụ nhanh từ khởi tạo bất đối xứng"}

<!--en:cebd2814-->
[Quỹ đạo thực nghiệm]{.kicker}

<!--en:da7d1025-->
Xuất phát từ hai thành phần phương sai đơn vị chồng lấp mạnh có tâm tại $\mu = (-0.5, 0.5)$ với trọng số bằng nhau $\pi = (0.5, 0.5)$, chạy $30$ vòng lặp EM:

<!--en:7db0e148-->
- **Leo đồi đơn điệu:** Hàm log hợp lý tăng thêm khoảng $400$ nat (từ $\approx -1{,}280$ lên $\approx -860$), với gần như toàn bộ mức tăng đạt được ngay trong $6$ bước đầu.

<!--en:2d60c465-->
- **Lượng thông tin khuyết quyết định tốc độ:** Gần điểm bất động, tốc độ hội tụ tuyến tính của EM bằng $1 - I_{\mathrm{obs}}/I_{\mathrm{com}}$ – tỷ lệ thông tin Fisher bị che khuất bởi các nhãn thiếu. Các cụm tách biệt rõ ($I_{\mathrm{obs}} \approx I_{\mathrm{com}}$) hội tụ chỉ sau vài bước.

<!--en:6eea4939-->
::: {.slide title="Cạm bẫy 1: tráo nhãn và bẫy đối xứng"}

<!--en:be1900bb-->
[Tính không nhận dạng được và điểm yên ngựa]{.kicker}

<!--en:0e9c1716-->
Hoán vị $K$ chỉ số thành phần tạo ra $K!$ cực đại toàn cục y hệt nhau (*tráo nhãn*). Nguy hiểm hơn nhiều là khởi tạo hai thành phần giống hệt nhau tại $\mu = (0, 0)$ và $\sigma = (1, 1)$:

<!--en:1037ad2c-->
- **Trách nhiệm bị khóa chặt:** Vì hai thành phần bắt đầu giống hệt nhau nên chúng nhận trách nhiệm như nhau $r_{i1} = r_{i2} = 0.5$ trên mọi quan sát $x_i$, khiến bước M cập nhật cả hai về đúng cùng trung bình và độ lệch chuẩn chung mãi mãi.

<!--en:f5a5af4d-->
- **Điểm dừng chứ không phải cực đại:** EM bị kẹt tại điểm yên ngựa một Gauss thấp hơn nghiệm khớp hai cụm tới hơn $100$ nat – đúng chiếc bẫy đối xứng xảy ra khi các nút ẩn trong cùng tầng mạng nơ-ron được khởi tạo trọng số giống hệt nhau.

<!--en:7f65d636-->
::: {.slide title="Cạm bẫy 2: hàm hợp lý không bị chặn và gai phương sai"}

<!--en:31bbd596-->
[Cực đại toàn cục suy biến]{.kicker}

<!--en:4726169b-->
- **Cơ chế tạo gai phương sai:** Đặt tâm thành phần $2$ đè lên một điểm duy nhất ($\mu_2 = x_1$) và co $\sigma_2 = \epsilon \to 0$ đẩy mật độ $\frac{1}{\sqrt{2\pi}\epsilon} \to \infty$ (giống hệt NLL hồi quy phương sai thay đổi khi $\hat{y}_i = y_i$ và $\hat{\sigma}_i \to 0$).

<!--en:759883df-->
- **Khắc phục thực tế:** Áp đặt sàn phương sai $\sigma_k^2 \ge \sigma_{\min}^2 > 0$ hoặc đặt phân phối tiên nghiệm gamma ngược lên $\sigma_k^2$.

<!--en:73785b50-->
::: {.slide title="Từ EM chính xác đến bộ tự mã hóa biến phân (VAE)"}

<!--en:b96fafd7-->
[Suy luận biến phân khấu hao]{.kicker}

<!--en:5fbc5ccd-->
- **Hậu nghiệm sâu bất khả tính:** Khi mã tiềm ẩn liên tục $z \in \mathbb{R}^d$ đi qua bộ giải mã sâu phi tuyến $p_{\boldsymbol{\theta}}(x \mid z)$, hậu nghiệm chính xác $p(z \mid x, \boldsymbol{\theta})$ không có dạng đóng.

<!--en:194cc345-->
- **Bộ mã hóa khấu hao $q_{\boldsymbol{\phi}}(z \mid x)$:** Một mạng nơ-ron dự đoán trực tiếp $(\boldsymbol{\mu}_{\boldsymbol{\phi}}(x), \log\boldsymbol{\sigma}_{\boldsymbol{\phi}}(x))$ từ đầu vào $x$.

<!--en:e75730f9-->
- **SGD đồng thời trên ELBO:** Tái tham số hóa $z = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$ giúp huấn luyện đồng thời $(\boldsymbol{\theta}, \boldsymbol{\phi})$ bằng lan truyền ngược qua $\sum_i \mathcal{L}(q_{\boldsymbol{\phi}}(\cdot \mid x_i), \boldsymbol{\theta})$.

<!--en:5357bf55-->
::: {.slide title="Thống nhất EM, VAE và suy luận biến phân theo Bayes"}

<!--en:c7a2ac3a-->
[Ba thể hiện của cùng một cận dưới]{.kicker}

<!--en:39d253d9-->
Phân rã $\log \text{Evidence} = \mathrm{ELBO}(q) + D_{\mathrm{KL}}(q \,\|\, \text{Posterior})$ thống nhất ba thuật toán lớn trải khắp học thống kê và mô hình sinh sâu:

<!--en:045f7bb5-->
| Phương pháp | Biến không quan sát | Phân phối biến phân $q$ | Cách cực đại hóa $\mathrm{ELBO}$ | Độ hụt KL có khép về $0$? |

<!--en:6d6f8fe1-->
| **Thuật toán EM** | Cụm rời rạc từng mẫu $z_i \in \{1,\dots,K\}$ | Phân phối dạng bảng chính xác $q_i(z_i)$ từng điểm | Leo đồi theo tọa độ (bước E và M dạng đóng) | **Có** ($q_i = p(z_i \mid x_i, \boldsymbol{\theta}^{(t)})$ sau mỗi bước E) |

<!--en:edbf40ca-->
| **Bộ tự mã hóa biến phân** | Mã liên tục từng mẫu $\mathbf{z}_i \in \mathbb{R}^d$ | Mạng mã hóa khấu hao $q_{\boldsymbol{\phi}}(\mathbf{z}_i \mid \mathbf{x}_i)$ | SGD đồng thời trên $(\boldsymbol{\theta}, \boldsymbol{\phi})$ nhờ tái tham số hóa | **Không** (bị chặn bởi năng lực họ bộ mã hóa) |

<!--en:b2661f87-->
| **VI theo Bayes (§{sec_mdl-bayesian-computation})** | Tham số mô hình toàn cục $\boldsymbol{\theta} \in \mathbb{R}^p$ | Họ có tham số $q_{\boldsymbol{\psi}}(\boldsymbol{\theta})$ (ví dụ phân phối Gauss) | Tăng gradient trên $\mathcal{L}(\boldsymbol{\psi})$ theo tham số biến phân $\boldsymbol{\psi}$ | **Không** (cực tiểu hóa KL ngược $D_{\mathrm{KL}}(q_{\boldsymbol{\psi}} \,\|\, p(\boldsymbol{\theta}\mid\mathcal{D}))$) |

<!--en:8830c36d-->
::: {.slide title="Kiểm tra khái niệm: biến tiềm ẩn, EM và ELBO"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:7b469893-->
1. **Khoản thưởng entropy trong ELBO:** Tại $x = 0.5$ nơi hậu nghiệm thực là $(0.27, 0.73)$, vì sao phán đoán cứng $q = (0, 1)$ lại có độ hụt ELBO lớn hơn ($0.31$ nat) so với phán đoán lưỡng lự $50/50$ ($0.12$ nat)?

<!--en:e71a0fb5-->
2. **Giới hạn nhiệt độ của EM cho GMM:** Nếu cả $K$ thành phần Gauss có trọng số pha trộn bằng nhau $\pi_k = 1/K$ và dùng chung phương sai cố định $\sigma^2$, điều gì xảy ra với trách nhiệm bước E $r_{ik}$ và trung bình bước M $\mu_k$ khi $\sigma^2 \to 0$?

<!--en:f99b0e5b-->
3. **Vì sao EM gán cứng có thể làm giảm hàm hợp lý:** Nếu một thuật toán thay bước E bằng phép gán cứng $q_i(z) = \mathbf{1}\{z = k^*(x_i)\}$, thuật toán vẫn làm tăng đơn điệu ELBO. Vì sao hàm log hợp lý thực $\log P(X \mid \boldsymbol{\theta})$ lại có thể giảm?

<!--en:557b98b6-->
**Đáp án:**

<!--en:ea5990ad-->
1. Phán đoán cứng gán xác suất bằng không cho thành phần $1$ ($H(q) = 0$) và chịu $D_{\mathrm{KL}} = 1 \cdot \log\frac{1}{0.73} = 0.31$ nat, trong khi phán đoán $50/50$ giữ được $H(q) = \log 2 = 0.69$ nat entropy và nằm gần $(0.27, 0.73)$ hơn theo phân kỳ KL.

<!--en:68a459a1-->
2. Các trách nhiệm $r_{ik} = \frac{\exp(-(x_i-\mu_k)^2/(2\sigma^2))}{\sum_j \exp(-(x_i-\mu_j)^2/(2\sigma^2))}$ tạo thành hàm softmax với nhiệt độ $2\sigma^2$; khi $\sigma^2 \to 0$, $r_{ik} \to 1$ cho tâm cụm gần nhất $\mu_k$, đưa EM suy biến thẳng về **K-means**.

<!--en:3b9017a6-->
3. Vì phân phối cứng $q_i$ không bao giờ bằng hậu nghiệm mềm $p(z \mid x_i, \boldsymbol{\theta}^{(t)})$, độ hụt KL $D_{\mathrm{KL}}(q_i \,\|\, p) > 0$ không triệt tiêu tại $\boldsymbol{\theta}^{(t)}$, làm vỡ đẳng thức tiếp xúc $\mathcal{L}(q^{(t)}, \boldsymbol{\theta}^{(t)}) = \log P(X \mid \boldsymbol{\theta}^{(t)})$.

<!--en:082acb9f-->
::: {.slide title="Tóm tắt: biến tiềm ẩn, EM và ELBO"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:f932efc8-->
| Khái niệm | Biểu thức toán học | Vai trò trong thống kê và học sâu |

<!--en:be05e650-->
| **Log hợp lý biên** | $\log p(x \mid \boldsymbol{\theta}) = \log \sum_z p(z \mid \boldsymbol{\theta})\,p(x \mid z, \boldsymbol{\theta})$ | Dấu tổng bên trong $\log$ ràng buộc mọi tham số và chặn nghiệm MLE dạng đóng |

<!--en:fbed4be2-->
| **Cận dưới bằng chứng** | $\mathcal{L}(q, \boldsymbol{\theta}) = \mathbb{E}_q[\log p(x, z \mid \boldsymbol{\theta})] + H(q)$ | Đưa $\log$ trở lại tác động lên mật độ đồng thời nhờ bất đẳng thức Jensen |

<!--en:db6f7504-->
| **Đồng nhất thức độ hụt KL** | $\log p(x \mid \boldsymbol{\theta}) = \mathcal{L}(q, \boldsymbol{\theta}) + D_{\mathrm{KL}}\bigl(q(z) \,\|\, p(z \mid x, \boldsymbol{\theta})\bigr)$ | Chỉ ra $\mathcal{L} \le \log p$ ở khắp nơi và đạt dấu bằng khi và chỉ khi $q$ là hậu nghiệm thực |

<!--en:9be3cd47-->
| **Leo đồi tọa độ EM** | Bước E: $q_i^{(t)} = p(z \mid x_i, \boldsymbol{\theta}^{(t)})$; bước M: $\operatorname{argmax}_{\boldsymbol{\theta}} \sum_i \mathcal{L}$ | Tăng đơn điệu $\log P(X \mid \boldsymbol{\theta})$ sau mỗi vòng lặp |

<!--en:863db697-->
| **Đếm mềm trong GMM** | $r_{ik} \propto \pi_k \mathcal{N}(x_i; \mu_k, \sigma_k^2)$; $\mu_k = \frac{1}{n_k}\sum_i r_{ik}x_i$ | Làm mềm ước lượng tiên tri; suy biến về K-means khi phương sai chung $\sigma^2 \to 0$ |

<!--en:c0ba73e2-->
| **Cạm bẫy của EM** | Bẫy đối xứng ($\mu_1 = \mu_2$) và gai phương sai ($\sigma_k \to 0$) | Đòi hỏi khởi tạo lại ngẫu nhiên cùng sàn phương sai hoặc tiên nghiệm trên $\sigma_k^2$ |
