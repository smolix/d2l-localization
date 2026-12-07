<!--en:db139de8-->
# Khớp hàm điểm và mô hình khuếch tán

<!--en:9cebfb25-->
Chúng ta đã biết cách biến nhiễu Gauss thành dữ liệu: tích phân SDE ngược thời gian hoặc ODE dòng xác suất. Đổi lại, cả hai đều chỉ đòi hỏi duy nhất một thứ: hàm điểm $\nabla\log p_t$ của dữ liệu đã thêm nhiễu tại mọi điểm mà quỹ đạo đi qua. Với phân phối hỗn hợp hai đỉnh ở mục trước, ta có sẵn công thức giải tích cho hàm điểm đó. Nhưng dữ liệu ảnh thực tế chỉ đi kèm các mẫu chứ không có công thức nào cả. Ở đây tập mẫu gồm 4096 điểm rút từ chính hỗn hợp trên, đóng vai trò thay cho tập ảnh huấn luyện. Ta phải học một trường vector mà bản thân ta không thể tính được giá trị đích của nó dù chỉ tại một điểm duy nhất.

<!--en:fe14b46a-->
Khớp mật độ bằng hợp lý cực đại rồi lấy đạo hàm không giúp ích gì, bởi một mật độ đủ linh hoạt – viết dưới dạng hàm mũ đầu ra của mạng nơ-ron – luôn cần hằng số chuẩn hóa là tích phân trên toàn bộ không gian. Vào năm 2005, Aapo Hyvärinen nhận thấy rằng hàm điểm không hề cần hằng số chuẩn hóa, đồng thời phép tích phân từng phần giúp khử hoàn toàn hàm điểm chưa biết của dữ liệu khỏi hàm mục tiêu :cite:`Hyvarinen.2005`. Pascal Vincent sau đó phát hiện ra một sự thật còn giản dị hơn nữa :cite:`Vincent.2011`: hàm điểm của dữ liệu nhiễu chính là trung bình – tính trên mọi điểm sạch có thể đã sinh ra điểm nhiễu đó – của vector hướng ngược về điểm sạch. Hướng quay về ấy biết rõ cho từng cặp huấn luyện, nên chỉ cần bình phương tối thiểu thông thường là học được hàm điểm thuần túy từ các mẫu.

<!--en:70b63969-->
Các mô hình khuếch tán được huấn luyện theo đúng cách này: hàm mất mát quen thuộc "hãy dự đoán lượng nhiễu vừa cộng vào" thực chất là bài toán hồi quy trên đi kèm một hàm trọng số cụ thể. Hai bộ lấy mẫu nổi tiếng nhất của chúng là DDPM và DDIM cũng không đưa vào phương trình mới nào: mỗi bộ lấy mẫu chỉ rời rạc hóa một phương trình liên tục mà ta đã có sẵn. Trước khi thử nghiệm trên phân phối hỗn hợp, ví dụ Gauss một chiều sẽ biến từng khẳng định thành con số cụ thể kiểm tra được ngay bằng tay.

<!--en:685ac24e-->
Mục này không huấn luyện mạng nơ-ron nào. Chúng ta học hàm điểm ở một mức nhiễu bằng phương pháp bình phương tối thiểu trên mô hình đủ gọn để giải chính xác. Sau đó các bộ lấy mẫu được phân tích trên hàm điểm chính xác của phân phối hỗn hợp để mọi sai số đo được đều thuộc về riêng bộ lấy mẫu: trước tiên ở một mức nhiễu duy nhất – cách làm hóa ra chưa đủ – rồi tiếp đến trên toàn bộ các mức nhiễu cùng lúc. Gần cuối bài, bộ lấy mẫu sẽ chạy một lần trên các hàm điểm khớp bằng bình phương tối thiểu tại mọi mức nhiễu. Kiến trúc mạng nơ-ron và sai số xấp xỉ của chúng là chủ đề của :numref:`chap_diffusion`, chương kế thừa ba kết quả cốt lõi từ đây: định lý Vincent, phép đồng nhất DDPM với SDE bảo toàn phương sai trong :numref:`sec_mdl-sdes`, và phép đồng nhất DDIM với phương pháp Euler. Chứng minh đồng nhất thức Hyvärinen và tiểu mục bàn về dẫn hướng có thể bỏ qua trong lần đọc đầu tiên.

<!--en:10879995-->
## Học hàm điểm

<!--en:dfd823bd-->
Ta cần tìm một trường vector $\mathbf{s}_{\boldsymbol{\theta}}$ – trong thực tế là mạng nơ-ron có $d$ đầu vào và $d$ đầu ra – xấp xỉ hàm điểm của dữ liệu khi chỉ được phép rút các mẫu dữ liệu. Nhiệm vụ đầu tiên là xây dựng một hàm mục tiêu đo độ lệch giữa mô hình với trường thực mà lại ước lượng được trực tiếp từ mẫu.

<!--en:b73880d9-->
### Hàm mục tiêu không cần hằng số chuẩn hóa

<!--en:401c0cfd-->
Cách linh hoạt nhất để mạng nơ-ron xác định một mật độ xác suất là thông qua hàm năng lượng: *mô hình dựa trên năng lượng* có dạng $p_{\boldsymbol{\theta}}(\mathbf{x}) = e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}/Z_{\boldsymbol{\theta}}$ với mạng $E_{\boldsymbol{\theta}}$ và hằng số chuẩn hóa $Z_{\boldsymbol{\theta}} = \int e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\, d\mathbf{x}$ :cite:`LeCun.Chopra.Hadsell.ea.2006`. Phương pháp hợp lý cực đại đòi hỏi $\nabla_{\boldsymbol{\theta}} \log Z_{\boldsymbol{\theta}}$, một tích phân $d$ chiều thay đổi sau mỗi bước cập nhật $\boldsymbol{\theta}$. Ngược lại, hàm điểm theo biến $\mathbf{x}$ hoàn toàn không nhìn thấy hằng số đó: $Z_{\boldsymbol{\theta}}$ là hằng số đối với $\mathbf{x}$, nên $\nabla_{\mathbf{x}} \log p_{\boldsymbol{\theta}} = -\nabla_{\mathbf{x}} E_{\boldsymbol{\theta}}$.

<!--en:f0c1265e-->
Vì vậy ta so sánh các trường vector thay vì so sánh các mật độ. Gọi $\nabla\log p$ là hàm điểm của dữ liệu, trong phương pháp khớp hàm điểm (score matching), hàm mục tiêu **khớp hàm điểm tường minh** là khoảng cách bình phương trung bình giữa hai trường, lấy trọng số theo phân phối của dữ liệu:

<!--en:04c6cab0-->
Hàm mục tiêu này bằng không khi và chỉ khi trường của mô hình trùng với hàm điểm dữ liệu tại mọi nơi dữ liệu có mật độ dương. Khi $\mathbf{s}_{\boldsymbol{\theta}}$ là hàm điểm của một mật độ $q$, đây chính là phân kỳ Fisher trong :numref:`sec_mdl-fisher-divergence` – mục cũng thảo luận rõ những gì phân kỳ này nhận biết được và không nhận biết được. Ở đây $\mathbf{s}_{\boldsymbol{\theta}}$ có thể là trường vector tùy ý vì mạng nơ-ron có $d$ đầu ra không nhất thiết phải là gradient của một hàm vô hướng nào. Hàm mục tiêu đã loại bỏ được hằng số chuẩn hóa, nhưng vẫn chứa $\nabla \log p$ – trường duy nhất ta chưa biết. Phép tích phân từng phần của Hyvärinen sẽ khử nốt đại lượng này.

<!--en:8cf629a0-->
**Mệnh đề (đồng nhất thức Hyvärinen).** *Giả sử $p$ là mật độ dương trơn và $\mathbf{s}_{\boldsymbol{\theta}}$ là trường vector trơn thỏa mãn $p(\mathbf{x})\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \to \mathbf{0}$ khi $\|\mathbf{x}\| \to \infty$ cùng mọi kỳ vọng dưới đây đều hữu hạn. Khi đó*

<!--en:65751b4b-->
*trong đó $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \sum_i \partial s_i / \partial x_i$ là độ phân kỳ và $C = \tfrac12\mathbb{E}_p\|\nabla\log p\|^2$ không phụ thuộc vào $\boldsymbol{\theta}$.*

<!--en:cf5f4716-->
**Chứng minh.** Khai triển bình phương trong :eqref:`eq_mdl-esm-objective`. Số hạng $\tfrac12 \mathbb{E}\|\nabla \log p\|^2$ là hằng số $C$, số hạng $\tfrac12 \mathbb{E}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2$ giữ nguyên trong :eqref:`eq_mdl-hyvarinen`, nên chỉ còn phải biến đổi số hạng chéo. Trong không gian một chiều,

<!--en:e5c63501-->
và lấy tích phân từng phần với số hạng biên $\left[ s_{\boldsymbol{\theta}} \, p \right]_{-\infty}^{\infty} = 0$ chỉ để lại $+\int s_{\boldsymbol{\theta}}'(x)\, p(x)\, dx = \mathbb{E}_p[s_{\boldsymbol{\theta}}']$. Đây chính là đồng nhất thức Stein $\mathbb{E}_p[s_{\boldsymbol{\theta}}' + s_{\boldsymbol{\theta}}\, (\log p)'] = 0$ trong :numref:`sec_mdl-stein-discrepancy`: phép đạo hàm đã chuyển từ mật độ chưa biết sang mô hình. Trong không gian $d$ chiều, áp dụng cùng bước biến đổi cho từng tọa độ $i$ với $s_i$ thay cho $s_{\boldsymbol{\theta}}$ và $\partial_i p$ thay cho $p'$, tích phân theo $x_i$ trước; định lý Fubini bảo đảm tính hợp lệ nhờ giả thiết khả tích đã nêu. Lấy tổng theo $i$, số hạng chéo trở thành $\mathbb{E}_p[\sum_i \partial_i s_i] = \mathbb{E}_p[\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}}]$. $\blacksquare$

<!--en:72ae5495-->
Mọi số hạng ở vế phải của :eqref:`eq_mdl-hyvarinen` đều là kỳ vọng dưới phân phối $p$ của những biểu thức tính được trực tiếp từ mô hình, nên trung bình mẫu ước lượng được ngay mà không cần $Z_{\boldsymbol{\theta}}$ hay $\nabla \log p$. Biểu thức vế phải được gọi là **khớp hàm điểm ẩn**.

<!--en:2ca6f65d-->
Phân phối Gauss cho thấy ngay đồng nhất thức vận hành ra sao. Giả sử dữ liệu tuân theo $x \sim \mathcal{N}(0, v)$ có hàm điểm $-x/v$, và xét mô hình một tham số $s_w(x) = -x/w$. Khi đó $\tfrac12 s_w^2 + s_w' = x^2/(2w^2) - 1/w$, nên hàm mục tiêu ẩn là $J(w) = v/(2w^2) - 1/w$. Đạo hàm của nó $-v/w^3 + 1/w^2$ triệt tiêu tại $w = v$: hàm mục tiêu chưa từng nhìn thấy hàm điểm dữ liệu nhưng vẫn tìm ra đúng phương sai. Hằng số cộng cũng khớp hoàn toàn: tại điểm cực tiểu $J(v) = -1/(2v)$ và $C = \tfrac12\mathbb{E}[x^2/v^2] = 1/(2v)$, nên hàm mục tiêu tường minh đạt $J(v) + C = 0$, đúng như phải có khi mô hình khớp chính xác dữ liệu.

<!--en:6d182166-->
Trong thực tế, kỳ vọng được thay bằng trung bình mẫu. Hãy thay $v$ trong $J$ bằng trung bình của $x^2$ trên 10 000 mẫu rút từ $\mathcal{N}(0, 2)$ rồi cực tiểu hóa trên một lưới giá trị $w$. Điểm cực tiểu khi đó chính là trung bình mẫu ấy, có sai số chuẩn $v\sqrt{2/10^4} \approx 0.03$, nên kết quả thu được phải nằm quanh $2$ sai khác vài phần trăm.

<!--en:cad539c3-->
Kết quả thực nghiệm đúng như vậy. Hai số hạng của :eqref:`eq_mdl-hyvarinen` kéo ngược chiều nhau, và ví dụ Gauss cho thấy rõ cơ chế đó. Số hạng độ phân kỳ $-1/w$ thưởng cho trường vector hướng chụm vào trong tại các mẫu – tạo thành một hố thu tại nơi có dữ liệu – và hố càng dốc thì phần thưởng càng lớn. Ngược lại, số hạng chuẩn bình phương $x^2/(2w^2)$ ngăn không cho độ lớn của trường phình ra vô hạn. Điểm cân bằng giữa hai lực nằm đúng tại phương sai thực.

<!--en:5c2dacbc-->
Khớp hàm điểm ẩn có hai hạn chế. Thứ nhất, chứng minh đòi hỏi số hạng biên phải triệt tiêu; với dữ liệu nằm trên đoạn bị chặn thì điều kiện biên không thỏa mãn, khiến hàm mục tiêu ẩn chọn sai trường vector. Hạn chế thứ hai là chi phí tính toán. Độ phân kỳ chính là vết của ma trận Jacobi, $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \operatorname{tr}\, (\partial \mathbf{s}_{\boldsymbol{\theta}} / \partial \mathbf{x})$. Tính chính xác vết này tốn một lượt truyền chế độ ngược cho mỗi hàng của ma trận Jacobi, tổng cộng $d$ lượt truyền – mà với dữ liệu ảnh thì $d$ lên tới hàng triệu. Bộ ước lượng Hutchinson (:numref:`sec_mdl-continuous-normalizing-flows`) thay vết bằng một tích vector–Jacobi cho mỗi hướng ngẫu nhiên, nhưng lại làm tăng phương sai. Khớp hàm điểm qua khử nhiễu giúp tránh hoàn toàn phép tính vết.

<!--en:18db6ce8-->
### Khớp hàm điểm qua khử nhiễu

<!--en:79f92d90-->
Ta muốn một hàm mục tiêu không chứa vết, đồng thời muốn học hàm điểm tại mọi vùng mà bộ lấy mẫu sẽ ghé qua – bao gồm cả những điểm nằm gần nhưng không nằm ngay trên dữ liệu gốc. Khớp hàm điểm của dữ liệu *đã thêm nhiễu* đáp ứng trọn vẹn cả hai yêu cầu. Hãy làm nhiễu từng mẫu sạch bằng nhiễu Gauss ở thang độ $\sigma$:

<!--en:8659b431-->
Phân phối biên có nhiễu $p_\sigma(\tilde{\mathbf{x}}) = \int p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})\, p(\mathbf{x})\, d\mathbf{x}$ chính là mật độ dữ liệu được làm mờ bởi nhân Gauss, và tiến dần về $p$ khi $\sigma$ co nhỏ. Hàm điểm của phân phối biên này cũng chưa biết giống như hàm điểm dữ liệu gốc. Thế nhưng hàm điểm của phân phối *có điều kiện* lại tính được ngay từ logarit mật độ Gauss:

<!--en:03b7c231-->
Vector này chỉ hướng từ quan sát nhiễu quay ngược về mẫu sạch đã sinh ra nó, và ta biết chính xác giá trị của nó cho mọi cặp mẫu tự sinh ra. **Khớp hàm điểm qua khử nhiễu** (DSM) lấy chính vector đó làm mục tiêu hồi quy:

<!--en:dbdca5c0-->
Hàm mất mát yêu cầu mạng dự đoán – chỉ từ điểm nhiễu – hướng quay về điểm sạch mà mạng không được nhìn thấy. Mục tiêu hồi quy phụ thuộc vào điểm sạch, trong khi hàm điểm ta cần học chỉ phụ thuộc vào điểm nhiễu. Phương pháp bình phương tối thiểu bắc cầu nối hai đại lượng đó, bởi nó khớp kỳ vọng có điều kiện của mục tiêu. Bổ đề sơ cấp dưới đây phát biểu tính chất ấy; cả mục này lẫn mục kế tiếp đều đặt nền móng trên nó (mục kế tiếp áp dụng nó cho trường vận tốc).

<!--en:fa16efec-->
**Bổ đề (hồi quy về kỳ vọng có điều kiện).** *Giả sử $(X, Y)$ có phân phối đồng thời với $\mathbb{E}\|Y\|^2 < \infty$, và đặt $\mathbf{m}(X) = \mathbb{E}[Y \mid X]$. Khi đó với mọi hàm đo được $\mathbf{v}$ thỏa mãn $\mathbb{E}\|\mathbf{v}(X)\|^2 < \infty$,*

<!--en:ce9cbddd-->
*Số hạng thứ hai không chứa $\mathbf{v}$: cực tiểu hóa mất mát bình phương tối thiểu so với mục tiêu nhiễu $Y$ hoàn toàn tương đương với cực tiểu hóa mất mát đó so với kỳ vọng có điều kiện $\mathbf{m}(X)$, chỉ sai khác một hằng số cộng.*

<!--en:5886cf1f-->
**Chứng minh.** Chèn $\pm\mathbf{m}(X)$ rồi khai triển bình phương. Số hạng chéo là $2\, \mathbb{E}\left[ (\mathbf{v}(X) - \mathbf{m}(X))^\top (\mathbf{m}(X) - Y) \right]$. Theo quy tắc kỳ vọng lặp $\mathbb{E}[Z] = \mathbb{E}[\mathbb{E}[Z \mid X]]$ (:numref:`sec_mdl-joint-distributions`), ta lấy kỳ vọng theo $Y$ trước khi cố định $X$; vì $\mathbb{E}[\mathbf{m}(X) - Y \mid X] = \mathbf{0}$ nên số hạng chéo triệt tiêu. $\blacksquare$

<!--en:78250d33-->
**Mệnh đề (định lý Vincent).** *Giả sử hạt nhân gây nhiễu $p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})$ khả vi theo $\tilde{\mathbf{x}}$, đồng thời phép lấy gradient và tích phân theo $\mathbf{x}$ đổi chỗ được cho nhau (cả hai điều kiện đều thỏa mãn đối với hạt nhân Gauss), và giả sử mục tiêu DSM cùng $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}})$ có mômen bậc hai hữu hạn. Khi đó*

<!--en:b4fc0540-->
*với hằng số $C$ không phụ thuộc vào $\boldsymbol{\theta}$. Vế phải chính là hàm mục tiêu tường minh :eqref:`eq_mdl-esm-objective` viết cho $p_\sigma$, nên khớp hàm điểm qua khử nhiễu và khớp hàm điểm tường minh trên dữ liệu nhiễu có cùng tập nghiệm cực tiểu và cùng gradient.*

<!--en:14934b7c-->
**Chứng minh.** Áp dụng bổ đề trên với $X = \tilde{\mathbf{x}}$ và $Y = \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})$. Bước còn lại là xác định kỳ vọng có điều kiện của $Y$, và phép đồng nhất này chính là nội dung cốt lõi của định lý: *hàm điểm biên bằng trung bình hậu nghiệm của các hàm điểm có điều kiện*. Biểu diễn phân phối hậu nghiệm $p(\mathbf{x} \mid \tilde{\mathbf{x}})$ theo quy tắc Bayes rồi đổi chỗ phép lấy gradient với dấu tích phân:

<!--en:54573144-->
Chứng minh trên không dùng tính chất đặc biệt nào của phân phối Gauss ngoài tính khả vi, và cũng không đòi hỏi giả thiết gì về phân phối dữ liệu: với tập huấn luyện hữu hạn thì tích phân biến thành tổng, và định lý trả về hàm điểm của tập huấn luyện đã làm mờ. Điều đó dẫn tới một hệ quả đáng suy ngẫm. Một mạng nơ-ron đạt tới cực tiểu toàn cục ở mọi mức nhiễu, đi kèm bộ lấy mẫu bám theo hàm điểm không sai số, sẽ chỉ trả về nguyên xi các điểm huấn luyện chứ không sinh ra điểm mới nào (bài tập :exref:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor` khảo sát giới hạn $\sigma\to0$). Như vậy, khả năng sinh mẫu mới của mô hình đến từ việc phép hồi quy dừng lại trước khi chạm đáy cực tiểu chứ không đến từ bản thân hàm mục tiêu; :numref:`sec_diffusion-further-reading` tổng hợp những kết quả đã biết về hiện tượng này. Sở dĩ nhiễu Gauss được chọn là vì hàm điểm có điều kiện ở :eqref:`eq_mdl-dsm-target` tỷ lệ trực tiếp với chính vector nhiễu qua hệ số $-1/\sigma$. Dự đoán hàm điểm và dự đoán nhiễu $\boldsymbol{\epsilon}$ do đó là cùng một bài toán, và mạng dự đoán nhiễu $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ xác định ngay mô hình hàm điểm $\mathbf{s}_{\boldsymbol{\theta}} = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}/\sigma$. Dạng *dự đoán nhiễu* này là dạng chuẩn mà các mô hình khuếch tán sử dụng.

<!--en:ada92ade-->
**Ví dụ: phân phối Gauss.** Xét lại dữ liệu $x \sim \mathcal{N}(0, v)$ được thêm nhiễu ở mức $\sigma$. Phân phối biên có nhiễu là $p_\sigma = \mathcal{N}(0, v + \sigma^2)$ với hàm điểm $-\tilde x/(v + \sigma^2)$. Quy tắc Bayes cho hai phân phối Gauss cho ngay phân phối hậu nghiệm của điểm sạch:

<!--en:c8653e1f-->
tức phép co điểm nhiễu về phía trung bình dữ liệu với phương sai không phụ thuộc vào $\tilde x$. Mọi khẳng định trong tiểu mục này đều hiện ra thành công thức tường minh. Kỳ vọng có điều kiện của mục tiêu $Y = (x - \tilde x)/\sigma^2$ bằng $\big(\tfrac{v}{v + \sigma^2} - 1\big)\tilde x/\sigma^2 = -\tilde x/(v + \sigma^2)$, chính là hàm điểm biên đúng như định lý Vincent khẳng định. Sai số bình phương trung bình nhỏ nhất có thể đạt được – số hạng thứ hai trong :eqref:`eq_mdl-regression-lemma` – là phương sai hậu nghiệm của mục tiêu, $\textrm{Var}(x \mid \tilde x)/\sigma^4 = \tfrac{1}{\sigma^2} - \tfrac{1}{v + \sigma^2}$. Với $v = 1$ và $\sigma = 0.5$, mức sàn này bằng $4 - 0.8 = 3.2$, còn trung bình hậu nghiệm của điểm sạch là $0.8\,\tilde x$. Lượt chạy Monte Carlo trên 100 000 cặp mẫu dưới đây kiểm chứng cả hai con số.

<!--en:684af425-->
Hàm hồi quy tối ưu có sai số bình phương trung bình trên các mục tiêu bằng $3.2$ chứ không phải bằng $0$, bởi có nhiều điểm sạch khác nhau cùng giải thích được một điểm nhiễu và hàm hồi quy chỉ có thể trả về trung bình của chúng. Ở đây mức mất mát $3.2$ đã là phép khớp hoàn hảo, còn mất mát bằng không là bất khả thi. Hệ số góc $0.80$ chính là hệ số co $v/(v+\sigma^2)$. Cả hai nhận xét trên đều đúng tổng quát chứ không riêng gì phân phối Gauss.

<!--en:5d6882e7-->
Hệ số góc vừa gặp là trường hợp riêng của *công thức Tweedie*, được Robbins công bố và ghi công cho Tweedie :cite:`Robbins.1956,Efron.2011`. Sắp xếp lại đồng nhất thức Vincent $\mathbb{E}[(\mathbf{x} - \tilde{\mathbf{x}})/\sigma^2 \mid \tilde{\mathbf{x}}] = \nabla \log p_\sigma(\tilde{\mathbf{x}})$ cho ta

<!--en:38b03cfb-->
Bộ khử nhiễu tối ưu theo sai số bình phương dịch chuyển điểm nhiễu đi một bước cỡ $\sigma^2$ theo chiều tăng của hàm điểm dữ liệu nhiễu (:numref:`fig_mdl-dyn-tweedie`). Với phân phối Gauss, công thức cho $\tilde x - \sigma^2 \tilde x/(v + \sigma^2) = 0.8\,\tilde x$, đúng bằng hệ số góc vừa đo.

<!--en:6628d1c0-->
![Công thức Tweedie cho hỗn hợp $\tfrac12\mathcal{N}(-2, 0.5^2) + \tfrac12\mathcal{N}(2, 0.5^2)$ thêm nhiễu ở $\sigma = 0.5$. Quan sát nhiễu $\tilde{x}$ rơi vào thung lũng mật độ thấp của $p_\sigma$. Phân phối hậu nghiệm của điểm sạch có hai đỉnh không đối xứng, và bước nhảy $\tilde{x} + \sigma^2 \nabla \log p_\sigma(\tilde{x})$ đáp xuống đúng kỳ vọng hậu nghiệm $\hat{x}_0 = \mathbb{E}[x \mid \tilde{x}]$, tức bộ khử nhiễu tối ưu.](../img/mdl-dyn-tweedie.svg)

<!--en:d81e5331-->
Mức sàn mất mát cũng mang tính tổng quát. Tại điểm tối ưu, sai số bình phương trung bình $2J_{\mathrm{DSM}}$ bằng $\mathbb{E}\|Y - \mathbf{m}(X)\|^2$, tức phương sai hậu nghiệm trung bình của mục tiêu hay *rủi ro Bayes* của bài toán hồi quy. Để tính đại lượng này, áp dụng bổ đề ở :eqref:`eq_mdl-regression-lemma` cho trường hằng không $\mathbf{v} = \mathbf{0}$ ta được $\mathbb{E}\|Y\|^2 = \mathbb{E}\|\mathbf{m}(X)\|^2 + \mathbb{E}\|Y - \mathbf{m}(X)\|^2$. Mục tiêu $Y = -\boldsymbol{\epsilon}/\sigma$ có $\mathbb{E}\|Y\|^2 = d/\sigma^2$ trong không gian $d$ chiều và có kỳ vọng có điều kiện là hàm điểm, suy ra

<!--en:999664a0-->
Với phân phối Gauss, biểu thức này lại rút về $\tfrac{1}{\sigma^2} - \tfrac{1}{v + \sigma^2}$. Giá trị mất mát quan sát được khi huấn luyện bằng tổng của mức sàn này với sai số khớp của mô hình, nên cần đem so với mức sàn chứ không phải so với số không.

<!--en:1cb8de53-->
Công thức mức sàn cũng chỉ ra rắc rối xảy ra ở mức nhiễu rất nhỏ. Với dữ liệu có mật độ trơn, mức sàn phình lên theo $d/\sigma^2$ khi $\sigma \to 0$. Mục tiêu $-\boldsymbol{\epsilon}/\sigma$ trở nên rất lớn trong khi hàm điểm mà nó hội tụ trung bình về lại giữ nguyên bình phương trung bình hữu hạn. Do đó, huấn luyện tại một mức nhiễu nhỏ đơn lẻ tạo ra bài toán hồi quy kém điều kiện với mục tiêu hầu hết chỉ là nhiễu.

<!--en:69becc2c-->
Công thức Tweedie cho biết bộ khử nhiễu tối ưu đưa điểm nhiễu về đâu. Lấy đạo hàm công thức đó thêm một lần nữa sẽ cho biết câu trả lời ấy thay đổi nhanh thế nào theo điểm nhiễu, và hóa ra điều này áp đặt một giới hạn lên độ cong tối đa của mật độ đã làm nhiễu. Ta chỉ cần cận độ cong này đúng một lần ở tiểu mục cuối cùng khi lái bộ lấy mẫu hướng về một lớp cụ thể, nhưng chứng minh chỉ tốn vài dòng ngay tại đây khi phân phối hậu nghiệm đang ở ngay trước mắt.

<!--en:42709db5-->
**Mệnh đề (độ cong của mật độ đã làm nhiễu).** *Với mọi phân phối dữ liệu và mọi $\sigma > 0$,*

<!--en:586cf582-->
*do đó không có trị riêng nào của $-\nabla^2 \log p_\sigma$ vượt quá $1/\sigma^2$.*

<!--en:17714a0d-->
**Chứng minh.** Theo công thức Tweedie ở :eqref:`eq_mdl-tweedie`, $\nabla \log p_\sigma(\tilde{\mathbf{x}}) = (\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] - \tilde{\mathbf{x}})/\sigma^2$, nên chỉ cần lấy đạo hàm trung bình hậu nghiệm $\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \int \mathbf{x}\, p(\mathbf{x} \mid \tilde{\mathbf{x}})\, d\mathbf{x}$. Phân phối hậu nghiệm phụ thuộc vào $\tilde{\mathbf{x}}$ qua quy tắc Bayes, cho ta $\nabla_{\tilde{\mathbf{x}}} \log p(\mathbf{x} \mid \tilde{\mathbf{x}}) = \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) - \nabla \log p_\sigma(\tilde{\mathbf{x}}) = (\mathbf{x} - \mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}])/\sigma^2$. Đạo hàm dưới dấu tích phân kết hợp $\nabla p = p\, \nabla \log p$, ma trận Jacobi của trung bình hậu nghiệm là

<!--en:f434c58a-->
Trừ đi ma trận Jacobi $\mathbf{I}$ của $\tilde{\mathbf{x}}$ rồi chia cho $\sigma^2$ ta thu được :eqref:`eq_mdl-noised-curvature`. Vì ma trận hiệp phương sai luôn nửa xác định dương nên suy ra ngay bất đẳng thức cận trên. $\blacksquare$

<!--en:345fc9f6-->
Một mật độ đã làm nhiễu không thể uốn cong gắt hơn chính hạt nhân nhiễu của nó: không đỉnh nào của nó hẹp hơn phân phối Gauss đã làm mờ nó. Với dữ liệu Gauss, vế phải của :eqref:`eq_mdl-noised-curvature` bằng $-\tfrac{1}{\sigma^2} + \tfrac{v}{\sigma^2 (v + \sigma^2)} = -\tfrac{1}{v + \sigma^2}$, đúng bằng độ cong của $\log \mathcal{N}(0, v + \sigma^2)$.

<!--en:e4407508-->
### Hàm điểm bình phương tối thiểu trong một chiều

<!--en:a1aa3900-->
Phân phối Gauss có hàm điểm tuyến tính nên mô hình một tham số biểu diễn được ngay. Liệu bình phương tối thiểu trên các cặp nhiễu có khôi phục được hàm điểm uốn cong hay không? Xét lại phân phối hỗn hợp ở mục trước, $p = \tfrac12 \mathcal{N}(-2, 0.5^2) + \tfrac12 \mathcal{N}(2, 0.5^2)$, thêm nhiễu ở mức $\sigma = 0.5$. Phép cộng nhiễu làm tăng phương sai mỗi thành phần thêm $\sigma^2$, nên $p_\sigma$ vẫn là hỗn hợp Gauss với phương sai thành phần $0.25 + 0.25 = 0.5$. Như đã thiết lập trong :numref:`sec_mdl-score-function`, hỗn hợp đối xứng có hai kỳ vọng $\pm\mu$ và chung phương sai thành phần $v$ có hàm điểm là $(\mu \tanh(\mu x/v) - x)/v$. Thay $\mu = 2$ và $v = 0.5$, đường cong đích là

<!--en:048cd611-->
Ở lân cận mỗi đỉnh, đường cong bám sát $-(\tilde x \mp 2)/0.5$, tức hàm điểm tuyến tính của từng thành phần riêng lẻ. Ở vùng giữa hai đỉnh, hàm điểm tăng vọt từ khoảng $-2.9$ tại $\tilde x = -0.45$ lên $+2.9$ tại $\tilde x = 0.45$, đẩy các điểm thoát ra khỏi thung lũng.

<!--en:9499493c-->
Mô hình ta dùng chưa phải mạng nơ-ron mà là tổ hợp tuyến tính của 17 đặc trưng cố định: mười sáu bướu Gauss độ rộng $0.6$ đặt tâm trải trên đoạn $[-4.5, 4.5]$ cộng thêm hàm đồng nhất $x$. Ta chọn mô hình này vì việc cực tiểu hóa mất mát DSM ở :eqref:`eq_mdl-dsm-loss` khi đó quy về bài toán bình phương tối thiểu thông thường trên các cặp $(\tilde x, -\epsilon/\sigma)$ mà `np.linalg.lstsq` giải chính xác tuyệt đối: mọi độ lệch giữa đường khớp được và hàm điểm thực đều thuần túy là sai số lấy mẫu chứ không thể đổ lỗi cho bộ tối ưu. Sinh nhiễu hầu như không tốn chi phí nên mỗi điểm trong 4096 điểm sạch được làm nhiễu bốn lần. Ta khớp mô hình trên 16 384 cặp thu được, đối chiếu với hàm điểm giải tích, đồng thời đánh giá cả hai ở rất xa vùng dữ liệu tại $x = 8$. Các giá trị sai số bình phương trung bình in ra là $2J_{\mathrm{DSM}}$, đúng đại lượng mà bổ đề hồi quy phân tách.

<!--en:11ca79b0-->
Đồ thị hiển thị toàn bộ những gì bài toán hồi quy nhìn thấy: một đám mây mục tiêu $-\epsilon/\sigma$ trải rộng hàng mấy đơn vị theo chiều dọc tại mọi hoành độ $\tilde x$. Xuyên qua chính giữa đám mây là đường trung bình có điều kiện – hàm điểm của $p_\sigma$ – và đường khớp bình phương tối thiểu nằm đè khít lên nó. Các con số in ra tuân theo đúng bổ đề hồi quy. Mức sàn quần thể ở :eqref:`eq_mdl-dsm-floor`, tức $\tfrac{1}{\sigma^2} - \mathbb{E}_{p_\sigma}(\nabla\log p_\sigma)^2$ tính bằng cầu phương số, bằng $2.11$ – chính là độ trải dọc bình phương trung bình của đám mây quanh đường cong. Cả mô hình khớp lẫn hàm điểm chính xác đều cho sai số bình phương trung bình nằm trong khoảng một phần mười quanh mức sàn này, và khớp với nhau tới khoảng một phần trăm. Không giá trị nào bắt buộc phải bằng đúng $2.11$ vì mỗi con số là trung bình trên một mẫu hữu hạn các cặp nên dao động nhẹ giữa các lần rút mẫu. Khoảng cách tách biệt mô hình khớp với hàm điểm thực là *rủi ro dư* – số hạng đầu tiên của bổ đề – chỉ vào khoảng $0.01$, chưa tới một phần trăm mức sàn.

<!--en:7fab15e8-->
Con số in ra cuối cùng phơi bày giới hạn của phương pháp. Không có cặp nhiễu nào rơi ra ngoài $|\tilde x| \approx 5$, nên tại $x = 8$ giá trị của mô hình hoàn toàn phó mặc cho cách hệ hàm cơ sở ngoại suy. Con số in ra ở một lượt chạy đơn lẻ có thể tình cờ gần giá trị thực $-12$ hoặc lệch rất xa mà không cho biết điều gì sẽ xảy ra nói chung. Vì vậy chúng ta lặp lại thí nghiệm hai mươi lần, mỗi lần sinh mới cả dữ liệu lẫn nhiễu. Ta ghi lại sai số bình phương trung bình của hàm điểm chính xác để xem dao động lấy mẫu lớn cỡ nào, cùng giá trị mô hình khớp tại hai vị trí: tại $x = 1$ trên sườn đỉnh bên phải nơi cặp mẫu dày đặc, và tại $x = 8$ nơi hoàn toàn vắng bóng dữ liệu.

<!--en:b3dc2877-->
Qua hai mươi lần lặp, sai số bình phương trung bình của hàm điểm chính xác có độ lệch chuẩn từ $0.03$ đến $0.05$. Như vậy một tập mẫu chỉ ước lượng được mức sàn tới độ chính xác vài phần trăm chứ không hơn (bài tập :exref:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor` cũng thu được con số tương tự chỉ từ một mẫu). Tại $x = 1$, cả hai mươi đường khớp đều nằm trong khoảng hai phần mười quanh giá trị thực $+2.0$. Ngược lại, tại $x = 8$ chúng văng rộng hàng chục đơn vị và nhận cả hai dấu âm dương: ở một số lần chạy, hàm điểm khớp được mang dấu dương và chỉ hướng *ra xa* khỏi dữ liệu. Phép hồi quy không hề có thông tin gì ở vùng chưa từng có cặp mẫu nào rơi tới, nhưng vẫn thản nhiên trả về một con số. Bình phương tối thiểu chỉ neo giữ hàm khớp tại nơi có mẫu rơi xuống, nên một bộ lấy mẫu khởi hành ở xa dữ liệu sẽ bắt gặp một trường vector tùy tiện tại đó.

<!--en:942f660d-->
## Lấy mẫu bằng hàm điểm

<!--en:8428f227-->
Các bộ lấy mẫu ở mục trước cần hàm điểm tại mọi mức nhiễu dọc theo một quá trình thuận. Khi chỉ có hàm điểm ở một mức nhiễu duy nhất – hoặc hàm điểm chính xác của bản thân $p$ – ta vẫn có thể rút mẫu bằng một phương pháp không cần đến quá trình thuận nào. Phương pháp ấy mang tên Paul Langevin, người vào năm 1908 đã mô tả chuyển động của hạt trong chất lưu bằng hợp lực tất định cộng với các cú va chạm ngẫu nhiên.

<!--en:9c98222f-->
### Động lực học Langevin

<!--en:2f47ba16-->
Hãy hình dung một hạt trôi lên dốc trên bề mặt logarit mật độ đồng thời liên tục bị nhiễu xô đẩy. Lực trôi kéo hạt về vùng mật độ cao, còn nhiễu giữ không cho hạt sụp cứng vào một đỉnh cực đại. **Động lực học Langevin** là phương trình SDE

<!--en:e3ebc585-->
có số hạng trôi bằng một nửa hàm điểm và nhiễu là chuyển động Brown chuẩn tắc $\mathbf{W}$. Khẳng định cốt lõi là $p$ chính là phân phối dừng của quá trình này.

<!--en:057214b1-->
Với phân phối Gauss $p = \mathcal{N}(0, v)$ có hàm điểm $-x/v$, ta đã biết sẵn điều đó. Khi ấy :eqref:`eq_mdl-langevin` viết thành $dX = -\tfrac{X}{2v}\, dt + dW$, tức một quá trình Ornstein–Uhlenbeck. Quá trình OU dạng $dX = -\theta X\, dt + g\, dW$ có phân phối dừng $\mathcal{N}(0, g^2/(2\theta))$ (:numref:`sec_mdl-ornstein-uhlenbeck`); thay $\theta = 1/(2v)$ và $g = 1$ ta thu lại đúng phương sai $v$. Mệnh đề dưới đây mở rộng kết quả này cho mọi mật độ đích trơn có hàm điểm tăng tối đa bậc nhất.

<!--en:fb9bc8e8-->
**Mệnh đề (tính dừng).** *Giả sử $p$ là mật độ dương trơn có hàm điểm $\nabla \log p$ liên tục Lipschitz cục bộ và tăng tối đa tuyến tính, sao cho :eqref:`eq_mdl-langevin` có nghiệm duy nhất không bùng nổ và phương trình Fokker–Planck tương ứng có nghiệm duy nhất cho mỗi mật độ đầu. Nếu $\mathbf{X}_0 \sim p$, thì $\mathbf{X}_t \sim p$ với mọi $t \ge 0$.*

<!--en:ecb486c2-->
**Chứng minh.** Với SDE $d\mathbf{X} = \mathbf{b}\, dt + d\mathbf{W}$ có hệ số khuếch tán đơn vị, mật độ $q_t$ của $\mathbf{X}_t$ thỏa mãn phương trình Fokker–Planck $\partial_t q = -\nabla \cdot (q\, \mathbf{b}) + \tfrac12 \Delta q$ (:numref:`sec_mdl-fokker-planck`). Thay $\mathbf{b} = \tfrac12 \nabla \log p$ và $q = p$, kết hợp đồng nhất thức $p\, \nabla \log p = \nabla p$:

<!--en:dfd7d3d9-->
Như vậy $q_t \equiv p$ thỏa mãn phương trình với mật độ đầu là $p$. Tính duy nhất nghiệm biến mệnh đề "$p$ giải phương trình" thành "phân phối của $\mathbf{X}_t$ là $p$". $\blacksquare$

<!--en:d1c0df54-->
Số hạng trôi vận chuyển khối lượng xác suất leo lên bề mặt logarit mật độ với tốc độ cân bằng khít với tốc độ mà nhiễu khuếch tán khối lượng đó ra xung quanh. Tuy nhiên, tính dừng chưa nói lên điều gì về một chuỗi khởi hành từ phân phối khác – mà bộ lấy mẫu thì luôn khởi hành từ phân phối khác. Với các mật độ đích thỏa mãn giả thiết mệnh đề (trơn, dương và có hàm điểm tăng tối đa tuyến tính), phân phối của $\mathbf{X}_t$ quả thực hội tụ về $p$ từ mọi điểm xuất phát :cite:`Roberts.Tweedie.1996`; ta không chứng minh điều này ở đây. Nhưng hội tụ mất bao lâu lại là chuyện hoàn toàn khác, và thí nghiệm dưới đây sẽ đo trực tiếp thời gian đó.

<!--en:0a7df5c6-->
Để lấy mẫu trên máy tính, ta rời rạc hóa phương trình. Bước Euler–Maruyama của :eqref:`eq_mdl-langevin` với kích thước bước $h$ cho ta **bộ lấy mẫu Langevin**

<!--en:4f35355f-->
chỉ đòi hỏi một trường hàm điểm $\mathbf{s}$, dù chính xác hay học được. Chuỗi rời rạc hóa không kế thừa nguyên vẹn phân phối dừng của SDE liên tục. Trên phân phối Gauss, bước cập nhật là hệ thức truy hồi tuyến tính $x \leftarrow (1 - \tfrac{h}{2v})\, x + \sqrt{h}\, \xi$, có phương sai dừng $V$ thỏa mãn $V = (1 - \tfrac{h}{2v})^2 V + h$. Suy ra $V = v/(1 - h/(4v))$, nghĩa là bộ lấy mẫu thổi phồng phương sai thêm một lượng xấp xỉ $h/4$ (bài tập :exref:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity` đo độ chệch này).

<!--en:eeefe5b4-->
Phân phối Gauss chỉ có một đỉnh duy nhất nên che khuất hoàn toàn khó khăn thực sự. Hãy giao cho bộ lấy mẫu phân phối hỗn hợp lệch của :numref:`sec_mdl-time-reversal`, $p = 0.8\, \mathcal{N}(-2, 0.5^2) + 0.2\, \mathcal{N}(2, 0.5^2)$, và cung cấp sẵn hàm điểm chính xác của $p$ chứ không phải hàm xấp xỉ để bất kỳ thất bại nào xảy ra cũng hoàn toàn do lỗi của bộ lấy mẫu. Một phần năm khối lượng xác suất của $p$ nằm bên phải điểm không, và $\mathbb{E}X^2 = 4 + 0.25 = 4.25$ bất kể cặp trọng số bằng bao nhiêu. Ta chạy 10 000 chuỗi qua 2000 bước cỡ $h = 0.01$ theo ba cách khởi tạo: từ phân phối trải rộng $\mathcal{N}(0, 3^2)$, từ tâm đỉnh bên trái và từ tâm đỉnh bên phải. Trước khi đọc kết quả, bạn hãy đoán xem bao nhiêu phần của lượt chạy khởi tạo rộng sẽ kết thúc ở bên phải điểm không, và có bao nhiêu chuỗi xuất phát từ đỉnh này vượt sang được đỉnh kia.

<!--en:e796afd2-->
Trong 10 000 chuỗi xuất phát từ đỉnh nặng, chỉ khoảng một phần hai trăm sang được phía bên kia. Trong số các chuỗi xuất phát từ đỉnh nhẹ, tỷ lệ vượt sang là khoảng một phần bốn mươi đến năm mươi. Ở vùng thung lũng giữa hai đỉnh, mật độ cực nhỏ và lực trôi luôn kéo giật chuỗi quay lại đỉnh cũ. Muốn vượt qua thung lũng phải nhờ một chuỗi các cú hích nhiễu liên tiếp cùng chiều vốn cực kỳ hiếm gặp, nên thời gian chờ tăng theo hàm mũ của chiều cao rào cản trên bề mặt $-\log p$.

<!--en:32ceb6e2-->
Hai tỷ lệ chuyển vùng khác nhau là hoàn toàn hợp lý. Ở trạng thái cân bằng, lượng xác suất chảy từ trái sang phải phải bằng lượng chảy từ phải sang trái, nên đỉnh nhẹ – chỉ chứa một phần tư khối lượng so với đỉnh nặng – phải nhả chuỗi sang phía bên kia dễ gấp bốn lần. Bộ lấy mẫu có tỷ số hai tốc độ chuyển khá chuẩn, chỉ có điều bản thân từng tốc độ lại quá nhỏ. Một hệ hai trạng thái quên tỷ lệ phân bố ban đầu theo tốc độ bằng tổng hai tốc độ chuyển trạng thái, mà hai tỷ lệ in ra cộng lại chỉ đạt khoảng $0.03$ trên toàn bộ lượt chạy. Do đó, sai lệch về tỷ trọng giữa hai đỉnh chỉ giảm được $e$ lần sau mỗi $2{,}000/0.03 \approx 67{,}000$ bước – dài gấp hơn ba mươi lần lượt chạy của chúng ta.

<!--en:e2c48d04-->
Phân tích trên buộc ta phải đọc dòng kết quả đầu tiên theo cách khác. Mômen bậc hai khớp với $4.25$ trong phạm vi vài phần trăm – đúng cỡ sai số lấy mẫu của 10 000 chuỗi (độ chệch rời rạc hóa $h/4 \approx 0.0025$ nhỏ hơn nhiều). Từng chuỗi đã kịp đạt cân bằng cục bộ ngay bên trong đỉnh mà nó rơi vào. Thế nhưng gần một nửa số chuỗi lại kết thúc ở bên phải điểm không, nơi phân phối thực $p$ chỉ đặt một phần năm khối lượng. Do phân phối khởi tạo đối xứng, mỗi chuỗi trượt ngay xuống đỉnh nằm cùng phía với nó qua thung lũng rồi hầu như bị nhốt luôn tại đó. Tỷ trọng thu được phản ánh phân phối khởi tạo chứ không phải phân phối đích $p$ (:numref:`sec_diffusion-denoising` đo đúng hiện tượng mù tỷ trọng này với hàm điểm học được trên ba đỉnh).

<!--en:587a7600-->
Khoảng thời gian một chuỗi cần để quên vị trí xuất phát được gọi là *thời gian trộn*. Trộn chậm là thuộc tính cố hữu của bản thân phương trình SDE liên tục, nên giảm kích thước bước không chữa được nó; bước nhỏ hơn chỉ giúp khử độ chệch rời rạc hóa.

<!--en:9bdd861c-->
### Giới hạn của việc chỉ dùng một mức nhiễu

<!--en:2d4b4db7-->
Tới đây, việc học và dùng hàm điểm tại một mức nhiễu đơn lẻ đã bộc lộ ba điểm thất bại. Ở vùng không có cặp mẫu nhiễu rơi tới, hàm điểm học được nhận giá trị tùy tiện. Ngay cả khi có hàm điểm chính xác, động lực học Langevin hầu như không vượt qua nổi thung lũng ngăn cách các đỉnh. Và tập mẫu sinh ra mang tỷ trọng của phân phối khởi tạo: gần một nửa khối lượng dồn vào chiếc đỉnh vốn chỉ đáng chứa một phần năm. Thất bại thứ ba không chỉ do lỗi của bộ lấy mẫu: tại vùng tập trung khối lượng của một hỗn hợp gồm các đỉnh tách biệt xa nhau, hàm điểm gần như trùng với hàm điểm của riêng đỉnh gần nhất bất kể trọng số pha trộn ra sao (:numref:`sec_mdl-fisher-divergence`) – ở mức nhiễu thấp, bản thân hàm điểm hầu như không lưu giữ thông tin về tỷ trọng giữa các đỉnh.

<!--en:9685c48e-->
Bộ lấy mẫu ngược thời gian trong :numref:`sec_mdl-time-reversal` từng đối mặt với chính hỗn hợp lệch này từ điểm xuất phát đối xứng không kém, vậy mà vẫn trả đúng bốn phần năm khối lượng về phía bên trái. Nó sở hữu thứ mà động lực học Langevin thiếu: hàm điểm tại mọi mức nhiễu. Tỷ trọng giữa hai đỉnh đã được phân định ngay ở vùng nhiễu trung gian, nơi hai thành phần vẫn còn chồng lấp lên nhau trong khi lực kéo của chúng đã chênh lệch, giúp các trọng số pha trộn quyết định hướng đi của hạt.

<!--en:f91203c6-->
Một dãy mức nhiễu giảm dần sẽ giải quyết trọn cả ba hạn chế cùng lúc. Ở mức $\sigma$ lớn, mật độ làm nhiễu không còn thung lũng ngăn cách và các cặp mẫu nhiễu phủ kín toàn bộ miền không gian mà bộ lấy mẫu đi qua. Với hỗn hợp đối xứng, $p_\sigma$ có phương sai thành phần $0.25 + \sigma^2$ và gộp thành phân phối một đỉnh ngay khi độ lệch chuẩn thành phần chạm tới khoảng cách $2$ từ tâm tới mỗi đỉnh (bài tập :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging` của mục trước), tức khi $\sigma \ge 1.94$. Trọng số không đều nhau còn xóa thung lũng sớm hơn nữa. Khi $\sigma$ giảm dần, các chi tiết sắc nét hiện trở lại, và bộ lấy mẫu lúc này vốn đã phân bổ đúng khối lượng qua cả hai đỉnh thì chỉ cần tinh chỉnh cục bộ thêm mà thôi.

<!--en:ab960d69-->
*Động lực học Langevin tôi luyện* :cite:`song2019generative` chạy bộ lấy mẫu lần lượt xuống theo một dãy mức nhiễu như vậy, mỗi mức dùng hàm điểm riêng của mức đó. Bài tập :exref:`ex_mdl-score-matching-diffusion-flow-annealing` giải thoát các chuỗi khỏi cảnh bị giam trong một đỉnh theo đúng cách này, và :numref:`sec_diffusion-gaussian-paths` cho thấy dãy mức nhiễu khôi phục chính xác các trọng số pha trộn không đều. Tuy nhiên, việc chọn rời rạc từng mức một vẫn bỏ ngỏ hai câu hỏi: bố trí khoảng cách giữa các mức ra sao, và chuyển tiếp từ mức này sang mức kế tiếp như thế nào. Một quá trình thuận liên tục sẽ trả lời trọn cả hai: nó cung cấp một dải liên tục các mức nhiễu, và quá trình đảo ngược thời gian của nó chính là bộ lấy mẫu.

<!--en:56a53d9a-->
## Hàm điểm qua các mức nhiễu

<!--en:eeb352c8-->
Từ đây trở đi, mô hình của ta là một trường vector duy nhất $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ nhận thêm mức nhiễu làm đầu vào thứ hai và được huấn luyện đồng thời trên mọi mức nhiễu thông qua hàm mất mát ở tiểu mục kế tiếp. Hai bộ lấy mẫu vẫn là hai phương trình ta nêu ngay từ đầu bài: SDE ngược thời gian của :numref:`sec_mdl-time-reversal` và ODE dòng xác suất của :numref:`sec_mdl-probability-flow-ode`.

<!--en:b561bbb5-->
### Quá trình thuận và hàm mất mát có điều kiện theo nhiễu

<!--en:48334e94-->
Phương pháp DSM cần phân phối có điều kiện của điểm nhiễu khi biết điểm sạch, và cần phân phối đó là phân phối Gauss để mục tiêu hồi quy có dạng tường minh. Mọi phương trình SDE có độ trôi tuyến tính theo $\mathbf{x}$ và biên độ nhiễu không phụ thuộc vào $\mathbf{x}$ đều có hạt nhân chuyển tiếp Gauss, đúng như :numref:`sec_mdl-ornstein-uhlenbeck` đã chứng minh cho quá trình OU. Hai quá trình thuận tiêu chuẩn của :numref:`sec_mdl-sdes` đều thuộc lớp này, và hạt nhân của cả hai viết chung được dưới một dạng duy nhất:

<!--en:6151b804-->
Hệ số $\alpha_t$ làm co tín hiệu còn $\sigma_t$ định thang độ nhiễu. Hai quá trình chỉ khác nhau ở cách chọn cặp số này.

<!--en:b5a1a6b8-->
* SDE **bùng nổ phương sai (VE)** $d\mathbf{X} = \sqrt{\tfrac{d}{dt}\sigma^2(t)}\; d\mathbf{W}$, với $\sigma^2(t)$ là hàm tăng và $\sigma(0) = 0$, chỉ cộng thêm nhiễu mà không làm co dữ liệu: $\alpha_t = 1$ và $\sigma_t = \sigma(t)$. Đây là phiên bản liên tục của dãy mức nhiễu mà động lực học Langevin tôi luyện đi xuống.

<!--en:550938de-->
* SDE **bảo toàn phương sai (VP)** là quá trình Ornstein–Uhlenbeck có tốc độ phụ thuộc thời gian,

  $$
  d\mathbf{X} = -\tfrac12 \beta(t)\, \mathbf{X}\, dt + \sqrt{\beta(t)}\; d\mathbf{W},
  $$

  với $\alpha_t = e^{-\frac12 \int_0^t \beta(r)\, dr}$ và $\sigma_t^2 = 1 - \alpha_t^2$, sao cho dữ liệu có phương sai đơn vị sẽ giữ nguyên phương sai đơn vị tại mọi thời điểm $t$ (:numref:`sec_mdl-sdes`).

<!--en:dacf9567-->
Phần còn lại của mục này làm việc với quá trình VP. Quá trình VE sẽ quay trở lại đúng một lần trong vai trò hệ tọa độ giúp biến đổi của DDIM trở nên thật đơn giản.

<!--en:9328ca53-->
Nhờ có hạt nhân Gauss ở mọi thời điểm $t$, hàm điểm có điều kiện luôn bằng $-\boldsymbol{\epsilon}/\sigma_t$, nên DSM áp dụng được ở từng mức nhiễu. Lấy trung bình trên các mức nhiễu kèm hàm trọng số $w(t) > 0$ cho ta **hàm mất mát DSM có điều kiện theo nhiễu**:

<!--en:6d73fc52-->
với $t$ được lấy mẫu đều trên miền thời gian huấn luyện. Mỗi lần rút bộ ba $(t, \mathbf{x}_0, \boldsymbol{\epsilon})$ cung cấp một cặp mẫu hồi quy. Toàn bộ phần còn lại của mục sử dụng hàm mất mát này. Cách chọn hàm trọng số – chủ đề ta bàn ngay sau đây – chỉ là chi tiết kỹ thuật có thể lướt qua ở lần đọc đầu.

<!--en:449328d0-->
Hàm trọng số quyết định mạng ưu tiên phục vụ những mức nhiễu nào tốt hơn, chứ không làm thay đổi nghiệm đích mà mạng học. Với mọi hàm trọng số dương $w$, nghiệm cực tiểu quần thể vẫn là $\mathbf{s}(\cdot, t) = \nabla \log p_t$ tại mọi $t$ theo định lý Vincent ở từng mức, miễn là mạng đủ khả năng biểu diễn. Thứ mà hàm trọng số làm thay đổi là độ lớn đóng góp của từng mức nhiễu. Theo :eqref:`eq_mdl-dsm-floor`, mức sàn tại thời điểm $t$ bằng $d/\sigma_t^2 - \mathbb{E}\|\nabla \log p_t\|^2$, tăng vọt theo $d/\sigma_t^2$ khi $\sigma_t$ nhỏ. Do đó, nếu không đánh trọng số thì hàm mất mát sẽ bị chi phối hoàn toàn bởi các mức ít nhiễu nhất.

<!--en:6dc1a85b-->
Có hai cách chọn trọng số thông dụng. Mô hình thời gian rời rạc ở tiểu mục kế tiếp chọn $w(t) = \sigma_t^2$ để triệt tiêu đúng tốc độ phình ở trên, giúp mọi mức nhiễu đóng góp một lượng mất mát cùng bậc độ lớn.

<!--en:c84501fa-->
Cách thứ hai là *trọng số hợp lý* $w = g^2$, bằng bình phương hệ số khuếch tán của SDE thuận – đây là trọng số mà dưới đó sai số hàm điểm kiểm soát trực tiếp hàm hợp lý. Sai số bình phương của hàm điểm đánh trọng số này rồi lấy tích phân qua các mức nhiễu sẽ chặn trên phân kỳ KL từ phân phối dữ liệu tới phân phối mô hình do SDE ngược thời gian xác định, chỉ sai khác một số hạng đo độ lệch giữa $p_T$ và phân phối Gauss khởi tạo của bộ lấy mẫu (bài tập :exref:`ex_mdl-score-matching-diffusion-flow-likelihood-bound`). Tuy nhiên, hàm mất mát thực tế ta tính được còn cộng thêm cả mức sàn nằm chồng lên trên sai số hàm điểm, và dưới trọng số hợp lý thì mức sàn này gây rắc rối. Với quá trình VP ta có $g^2 = \beta$, khiến mức sàn sau khi nhân trọng số vẫn phình lên cỡ $d/t$ khi $t \to 0$, làm tích phân xuống tới $t = 0$ phân kỳ ra vô cùng. Vì thế quá trình huấn luyện phải cắt ngưỡng bắt đầu từ một thời điểm nhỏ $\varepsilon > 0$ (bài tập :exref:`ex_mdl-score-matching-diffusion-flow-weightings`).

<!--en:561f34bf-->
Khâu sinh mẫu không cần công cụ nào mới: hai bộ lấy mẫu chạy y hệt trước đây, chỉ thay hàm điểm chính xác bằng trường vector đã học. Với SDE thuận $d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\, dt + g(t)\, d\mathbf{W}$ trên đoạn $[0, T]$, ta khởi hành từ phân phối Gauss xấp xỉ $p_T$ rồi tích phân SDE ngược thời gian (:numref:`sec_mdl-time-reversal`) hoặc ODE dòng xác suất (:numref:`sec_mdl-probability-flow-ode`) lùi từ $t = T$ về $0$:

<!--en:34cb312c-->
trong đó $\bar{\mathbf{W}}$ là chuyển động Brown chạy ngược thời gian. Với quá trình VP, $\mathbf{f} = -\tfrac12 \beta \mathbf{x}$ và $g^2 = \beta$.

<!--en:4a477ee6-->
Tóm lại, một mô hình sinh khuếch tán là một bộ ba: quá trình thuận, hàm điểm học được và bộ lấy mẫu. :numref:`fig_mdl-dyn-noising-denoising` minh họa sự phối hợp của bộ ba này trong không gian hai chiều, song hành cùng bức tranh tiến triển mật độ thuận – nghịch của :numref:`fig_mdl-dyn-forward-reverse`.

<!--en:ea695284-->
![Phân phối hai vầng trăng khuyết dưới quá trình thuận VP tại $t/T = 0$, $0.02$ và $1$ (hàng trên, từ trái sang phải), tiến dần về phân phối Gauss đẳng hướng. Hàng dưới đi ngược lại qua cùng các phân phối biên đó từ phải sang trái; các mũi tên ngắn chỉ hướng của hàm điểm chính xác $\nabla\log p_t$ trên dữ liệu nhiễu. Ở mức nhiễu cao, hàm điểm là lực kéo về gốc tọa độ; ở mức nhiễu thấp, nó hướng thẳng về phía dữ liệu.](../img/mdl-dyn-noising-denoising.svg)

<!--en:02d00894-->
### DDPM và SDE bảo toàn phương sai

<!--en:a5c9afc2-->
Mô hình xác suất khuếch tán khử nhiễu (Denoising Diffusion Probabilistic Model – DDPM) :cite:`ho2020denoising` được phát biểu trong thời gian rời rạc nên thoạt nhìn giống một cách xây dựng tách biệt. Mô hình gồm ba thành phần: chuỗi gây nhiễu, hàm mất mát và bộ lấy mẫu – và hóa ra cả ba đều là những đối tượng ta đã có sẵn. Chuỗi gây nhiễu là một chuỗi Markov gồm $N = 1000$ bước với lịch tham số $\beta_1, \ldots, \beta_N \in (0, 1)$,

<!--en:9bd9454b-->
làm co nhẹ trạng thái và cộng thêm một chút nhiễu ở mỗi bước. Trong tiểu mục này và tiểu mục kế tiếp, chỉ số $t$ đếm các mức rời rạc $t = 0, 1, \ldots, N$, trong đó mức $t$ ứng với thời điểm $t\, \Delta$ của SDE với $\Delta = T/N$.

<!--en:416208ec-->
Chuỗi rời rạc này liên hệ với VP-SDE như thế nào? Đặt $\beta_t = \beta((t-1)\Delta)\, \Delta$, bước chuyển trên khớp tới bậc nhất theo $\beta_t$ với bước Euler–Maruyama $(1 - \tfrac12 \beta_t)\, \mathbf{x}_{t-1} + \sqrt{\beta_t}\, \boldsymbol{\epsilon}_t$ của VP-SDE. Hơn thế nữa – như :numref:`sec_mdl-euler-maruyama` đã chỉ ra khi tốc độ không đổi – bước chuyển này thực chất là phép chuyển tiếp *chính xác* của quá trình VP trên một khoảng thời gian có độ dài xấp xỉ như vậy. Giữa hai thời điểm bất kỳ, hạt nhân VP vẫn giữ nguyên cấu trúc như khi tính từ thời điểm $0$, chỉ thay bằng tích phân của $\beta$ giữa hai thời điểm đó. Xét khoảng thời gian mà trên đó $\int \beta(r)\, dr = -\log(1 - \beta_t)$: hệ số trung bình của hạt nhân là $e^{-\frac12 \int \beta} = \sqrt{1 - \beta_t}$ và phương sai là $1 - (1 - \beta_t) = \beta_t$, trùng khít với phân phối của :eqref:`eq_mdl-ddpm-forward` khi biết $\mathbf{x}_{t-1}$. Ngay cả ở bước lớn nhất của lịch chuẩn là $\beta_t = 0.02$, khoảng thời gian đó có $\int \beta = 0.0202$ thay vì $0.02$. Vì vậy chuỗi DDPM chính là quá trình VP quan sát tại các mốc thời gian rời rạc, và phân phối của $\mathbf{x}_t$ khi biết $\mathbf{x}_0$ là một hạt nhân VP tính từ thời điểm $0$. Đây là kết quả cốt lõi cần ghi nhớ của tiểu mục này; hàm mất mát huấn luyện của DDPM suy ra từ đó chỉ trong hai dòng. Theo ký hiệu riêng của DDPM, ta cũng kiểm chứng trực tiếp được phân phối biên ngay trên chuỗi Markov mà không cần đi qua SDE.

<!--en:e18c61b2-->
**Mệnh đề (phân phối biên theo $\bar{\alpha}$).** *Đặt $\bar{\alpha}_t = \prod_{s=1}^{t} (1 - \beta_s)$. Khi đó với điều kiện biết trước $\mathbf{x}_0$,*

<!--en:1d6a08de-->
**Chứng minh.** Quy nạp theo $t$; trường hợp cơ sở $t = 0$ đúng với $\bar\alpha_0 = 1$. Giả sử :eqref:`eq_mdl-ddpm-marginal` đúng ở mức $t - 1$ rồi thế vào :eqref:`eq_mdl-ddpm-forward`:

<!--en:b15edeeb-->
với $\boldsymbol{\epsilon}'$ và $\boldsymbol{\epsilon}_t$ là hai vector Gauss chuẩn tắc độc lập. Tổng của hai biến Gauss độc lập là biến Gauss có phương sai bằng tổng hai phương sai: $(1 - \beta_t)(1 - \bar{\alpha}_{t-1}) + \beta_t = 1 - (1 - \beta_t)\bar{\alpha}_{t-1} = 1 - \bar{\alpha}_t$, đồng thời $(1 - \beta_t)\bar{\alpha}_{t-1} = \bar{\alpha}_t$. $\blacksquare$

<!--en:69cb532b-->
Chuyển sang ký hiệu hạt nhân của tiểu mục trước, DDPM ứng với $\alpha_t = \sqrt{\bar{\alpha}_t}$ và $\sigma_t = \sqrt{1 - \bar{\alpha}_t}$. Nhờ vậy quá trình huấn luyện không bao giờ phải mô phỏng tuần tự cả chuỗi Markov mà nhảy thẳng tới bất kỳ mức nhiễu nào chỉ trong một bước nhờ :eqref:`eq_mdl-ddpm-marginal`; và vì hạt nhân là Gauss nên DSM áp dụng trực tiếp với hàm điểm có điều kiện $-\boldsymbol{\epsilon}/\sigma_t$. Tham số hóa mô hình hàm điểm thông qua mạng dự đoán nhiễu $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) / \sigma_t$, ta có

<!--en:486594bc-->
suy ra *hàm mất mát đơn giản* của DDPM là $\tfrac12\mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon}} \| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) \|^2$ trùng khít với mất mát DSM có điều kiện theo nhiễu ở :eqref:`eq_mdl-ncsm-loss` khi chọn trọng số $w(t) = \sigma_t^2 = 1 - \bar{\alpha}_t$. Quy tắc "hãy dự đoán nhiễu vừa cộng vào" chính là khớp hàm điểm qua khử nhiễu đi kèm trọng số triệt tiêu tốc độ phình $1/\sigma_t^2$ của mức sàn, giúp mọi mức nhiễu đều đóng góp mất mát cỡ $d$. (Lưu ý nhỏ khi đọc bài báo gốc :cite:`ho2020denoising`: bài báo đó ký hiệu $\alpha_t$ cho $1 - \beta_t$, trong khi $\alpha_t$ của ta là hệ số tín hiệu $\sqrt{\bar\alpha_t}$, và hàm mất mát đơn giản trong bài báo đó không nhân thừa số $\tfrac12$.)

<!--en:ce3bfc89-->
Thành phần thứ ba là bộ lấy mẫu. *Lấy mẫu tổ tiên* đi lùi từng mức một từ $N$ về $1$:

<!--en:f135fc94-->
và bỏ số hạng nhiễu ở bước cuối cùng. Tính tới bậc nhất theo $\beta_t$, biểu thức cập nhật này bằng $\mathbf{x}_t + \tfrac12 \beta_t \mathbf{x}_t + \beta_t \mathbf{s}_{\boldsymbol{\theta}} + \sqrt{\beta_t}\, \boldsymbol{\xi}$, chính là bước Euler–Maruyama của SDE ngược trong :eqref:`eq_mdl-score-samplers` viết cho quá trình VP. Trong lịch sử, DDPM ban đầu được thiết lập theo một con đường khác :cite:`sohl2015deep,ho2020denoising` thông qua cận dưới biến phân cho log hợp lý của mô hình biến tiềm ẩn – con đường mà :numref:`sec_diffusion-design-space` trình bày – và cách đó cũng dẫn về cùng bài toán hồi quy trên chỉ khác trọng số đặt lên từng mức nhiễu.

<!--en:c15f9050-->
Các bộ lấy mẫu dưới đây dùng lịch chuẩn tăng tuyến tính $\beta_t$ từ $10^{-4}$ đến $0.02$ qua $N = 1000$ mức. Quá trình VP được thiết kế cho dữ liệu có phương sai đơn vị, nên từ đây trở đi phân phối hỗn hợp được *chuẩn hóa*: chia cho $\sqrt{4.25}$, đưa hai đỉnh về $\pm 2/\sqrt{4.25} = \pm 0.970$ với độ lệch chuẩn thành phần $0.243$. Trước khi lấy mẫu, chúng ta hãy quan sát bản thân lịch nhiễu này. Ô mã in ra $\bar\alpha_t$ tại ba mức, kèm theo tỷ số nhiễu trên tín hiệu $\sqrt{(1 - \bar\alpha_t)/\bar\alpha_t}$ ở mức đầu tiên và mức cuối cùng – đại lượng sẽ đóng vai trò biến thời gian ở tiểu mục kế tiếp.

<!--en:61faaf07-->
Tín hiệu mờ dần rất chậm ở giai đoạn đầu rồi tắt hẳn ở cuối dải. Tại $t = 100$, $\bar{\alpha} = 0.897$ và phân phối nhiễu vẫn còn rõ hai đỉnh đặt tại $\pm\sqrt{0.897} \cdot 0.970 = \pm 0.92$ với độ lệch chuẩn thành phần $\sqrt{0.897 \cdot 0.243^2 + 0.103} = 0.39$. Tới $t = N$, $\bar\alpha_N \approx 4 \times 10^{-5}$, biến mẫu hoàn toàn thành biến Gauss chuẩn tắc bất kể dữ liệu ban đầu là gì. Đi từ mức đầu tiên tới mức cuối cùng, tỷ số nhiễu trên tín hiệu tăng từ $0.01$ lên $157$, tức trải rộng qua bốn bậc độ lớn.

<!--en:178a0882-->
## Lấy mẫu tất định và dẫn hướng

<!--en:de3cc786-->
Lấy mẫu tổ tiên gọi mạng nơ-ron một lần ở mỗi mức nhiễu, tổng cộng $N = 1000$ lần cho mỗi mẫu sinh ra. Liệu cùng mạng đã huấn luyện đó có thể sinh mẫu chỉ với số lần gọi ít hơn hẳn không? DDIM làm được điều đó, và bí quyết nằm ở một tính chất quen thuộc của bộ giải ODE. Chúng ta sẽ chứng minh kết quả trên hàm điểm chính xác, sau đó chạy DDIM trên các hàm điểm khớp từ dữ liệu, và cuối cùng tìm hiểu xem bộ lấy mẫu thực chất đi theo phân phối nào khi bị lái về phía một lớp cụ thể.

<!--en:b633571d-->
### Mô hình ẩn khuếch tán khử nhiễu

<!--en:92be2562-->
ODE dòng xác suất hoàn toàn tất định và có quỹ đạo trơn, nên một lưới mức nhiễu thưa hơn hẳn đã đủ để tích phân nó. Mô hình ẩn khuếch tán khử nhiễu (denoising diffusion implicit model – DDIM) :cite:`Song.Meng.Ermon.2020` hiện thực hóa ý tưởng này bằng quy tắc cập nhật tái sử dụng nguyên mạng dự đoán nhiễu đã huấn luyện và nhảy cóc qua nhiều mức nhiễu. Tại mức $t$, ước lượng nhiễu của mạng cung cấp ngay dự đoán về mẫu sạch bằng cách giải ngược phương trình phân phối biên ở :eqref:`eq_mdl-ddpm-marginal`:

<!--en:f56f70f6-->
Để nhảy thẳng về một mức sớm hơn bất kỳ $t' < t$, DDIM tái tạo mẫu từ điểm sạch dự đoán này kết hợp với *cùng* vector nhiễu vừa ước lượng, nhưng thay bằng cặp hệ số của mức $t'$:

<!--en:e38095ca-->
Phép cập nhật hoàn toàn tất định: không có nhiễu mới nào được bơm thêm vào. Nếu đọc theo nghĩa đen của công thức, nó di chuyển mẫu dọc theo đường cong thuận $\sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1 - \bar\alpha_t}\,\boldsymbol{\epsilon}$ ứng với cặp $(\hat{\mathbf{x}}_0, \boldsymbol{\epsilon}_{\boldsymbol{\theta}})$. Thế nhưng mạng huấn luyện bằng bình phương tối thiểu trả về kỳ vọng có điều kiện $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$ chứ không phải vector nhiễu riêng lẻ đã sinh ra mẫu ấy, và ước lượng này lại thay đổi từ mức này sang mức khác. Vậy thực chất DDIM đang tích phân phương trình nào, và một sải bước dài gây ra sai số lớn cỡ nào?

<!--en:16aa4b71-->
Một phép đổi tọa độ sẽ giải đáp trọn vẹn cả hai câu hỏi. Hãy chia cho $\sqrt{\bar\alpha_t}$. Điểm đã đổi thang $\bar{\mathbf{x}}_t = \mathbf{x}_t/\sqrt{\bar{\alpha}_t}$ bằng $\mathbf{x}_0 + \bar\sigma_t \boldsymbol{\epsilon}$ với $\bar\sigma_t = \sqrt{(1 - \bar{\alpha}_t)/\bar{\alpha}_t}$ chính là tỷ số nhiễu trên tín hiệu mà ta đã in ra cùng lịch tham số. Trong hệ tọa độ mới này, quá trình VP biến thành quá trình VE: dữ liệu sạch cộng nhiễu ở thang độ $\bar\sigma$ tăng dần từ $0.01$ ở mức đầu tiên lên $157$ ở mức cuối cùng. Lịch tham số chỉ đóng vai trò quyết định xem lưới rời rạc ghé qua những mốc giá trị nào của $\bar\sigma$. Dấu gạch ngang trên đầu $\bar{\mathbf{x}}_t$ và $\bar\sigma_t$ đánh dấu tọa độ đã đổi thang cùng mức nhiễu tương ứng; còn dấu gạch ngang trên $\bar\alpha_t$ là ký hiệu tích lũy truyền thống của DDPM mang ý nghĩa khác.

<!--en:897a729c-->
**Mệnh đề (DDIM là phương pháp Euler).** *Trong hệ tọa độ $(\bar\sigma, \bar{\mathbf{x}})$, phép cập nhật DDIM ở :eqref:`eq_mdl-ddim-update` có dạng*

<!--en:2544ed25-->
*tức đúng một bước Euler của ODE $d\bar{\mathbf{x}}/d\bar\sigma = \boldsymbol{\epsilon}_{\boldsymbol{\theta}}$. Nếu $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ là dự đoán nhiễu chính xác $\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$, thì ODE này chính là ODE dòng xác suất của quá trình VP viết trong hệ tọa độ $(\bar\sigma, \bar{\mathbf{x}})$.*

<!--en:907bf4ea-->
**Chứng minh.** Bước (i) chỉ là biến đổi đại số; nội dung bản chất nằm ở bước (ii) và (iii) nhằm chỉ ra ODE dòng xác suất nhận đúng dạng trên trong hệ tọa độ mới. Ở bước (ii), $t$ ký hiệu thời gian liên tục của SDE.

<!--en:9db20bb9-->
(i) Chia hai vế của :eqref:`eq_mdl-ddim-update` cho $\sqrt{\bar\alpha_{t'}}$ và thay $\hat{\mathbf{x}}_0 = \bar{\mathbf{x}}_t - \bar\sigma_t \boldsymbol{\epsilon}_{\boldsymbol{\theta}}$: $\bar{\mathbf{x}}_{t'} = \hat{\mathbf{x}}_0 + \bar\sigma_{t'}\boldsymbol{\epsilon}_{\boldsymbol{\theta}} = \bar{\mathbf{x}}_t + (\bar\sigma_{t'} - \bar\sigma_t)\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$.

<!--en:5f8a23af-->
(ii) Đổi biến trong ODE dòng xác suất VP $d\mathbf{x}/dt = -\tfrac12\beta\mathbf{x} - \tfrac12\beta\nabla_{\mathbf{x}}\log p_t$ của :eqref:`eq_mdl-score-samplers`, với $\alpha_t = \sqrt{\bar\alpha(t)}$ và $\bar\alpha(t) = e^{-\int_0^t\beta}$. Gọi $\bar p_t$ là mật độ của $\bar{\mathbf{x}}_t$; khi đó $\nabla_{\mathbf{x}}\log p_t = \nabla_{\bar{\mathbf{x}}}\log\bar p_t/\sqrt{\bar\alpha}$. Do $d\sqrt{\bar\alpha}/dt = -\tfrac12\beta\sqrt{\bar\alpha}$, các số hạng co tín hiệu triệt tiêu nhau và để lại $d\bar{\mathbf{x}}/dt = -\tfrac{\beta}{2\bar\alpha}\nabla\log\bar p_t$. Lại vì $\bar\sigma^2 = 1/\bar\alpha - 1$, ta có $d\bar\sigma/dt = \beta/(2\bar\alpha\bar\sigma)$; chia hai đạo hàm cho nhau thu được $d\bar{\mathbf{x}}/d\bar\sigma = -\bar\sigma\, \nabla \log \bar p(\bar{\mathbf{x}})$.

<!--en:a6d8c079-->
(iii) Công thức Tweedie viết cho hạt nhân $\mathcal{N}(\mathbf{x}_0, \bar\sigma^2\mathbf{I})$ là $\mathbb{E}[\mathbf{x}_0 \mid \bar{\mathbf{x}}] = \bar{\mathbf{x}} + \bar\sigma^2\nabla\log\bar p$, suy ra $\mathbb{E}[\boldsymbol{\epsilon} \mid \bar{\mathbf{x}}] = (\bar{\mathbf{x}} - \mathbb{E}[\mathbf{x}_0\mid\bar{\mathbf{x}}])/\bar\sigma = -\bar\sigma\nabla\log\bar p$, trùng với vế phải của bước (ii). Lấy kỳ vọng có điều kiện theo $\bar{\mathbf{x}}_t$ hoàn toàn tương đương với lấy điều kiện theo $\mathbf{x}_t$. $\blacksquare$

<!--en:e4cceada-->
Như vậy DDIM là bộ giải bậc nhất cho ODE dòng xác suất trên chiếc đồng hồ dùng chính mức nhiễu làm biến thời gian. Sai số của nó chính là sai số Euler: một sải bước giữ cố định $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ trong khi giá trị chính xác $\hat{\boldsymbol{\epsilon}}$ biến thiên dọc theo quỹ đạo. Hai hệ quả dưới đây đánh dấu hai thái cực của sai số đó.

<!--en:385f5529-->
**Hệ quả (khối điểm đơn được tích phân không sai số).** *Nếu dữ liệu chỉ gồm một điểm duy nhất $\mathbf{x}_0$, mọi sải bước DDIM dùng $\hat{\boldsymbol{\epsilon}}$ chính xác đều đáp trúng quỹ đạo dòng xác suất bất kể độ dài sải bước.* Thật vậy, khi đó $\hat{\boldsymbol{\epsilon}} = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$, và dọc theo nghiệm của $d\bar{\mathbf{x}}/d\bar\sigma = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$ thì tỷ số $(\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$ là hằng số. Bước Euler áp dụng trên vế phải không đổi thì luôn chính xác tuyệt đối.

<!--en:0c5be765-->
**Hệ quả (dữ liệu Gauss bị co nhỏ).** *Với dữ liệu $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, dòng chính xác là ánh xạ đồng nhất, nhưng một sải bước DDIM dùng dự đoán nhiễu chính xác lại nhân mọi mẫu với hệ số*

<!--en:e9d3fda4-->
*nhỏ hơn $1$ đối với mọi sải bước có độ dài dương.* Quá trình VP giữ nguyên phân phối dữ liệu này: phân phối biên tại mọi mức đều là $\mathcal{N}(\mathbf{0}, \mathbf{I})$, hàm điểm là $-\mathbf{x}$ và vận tốc trôi của dòng xác suất $-\tfrac12 \beta \mathbf{x} - \tfrac12 \beta (-\mathbf{x})$ triệt tiêu, nên trên dòng chính xác không mẫu nào xê dịch. Theo công thức Tweedie, $\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \sqrt{1 - \bar\alpha_t}\, \mathbf{x}_t$, và thế vào :eqref:`eq_mdl-ddim-update` cho ra ngay hệ số nhân ở trên. Đặt $\bar\alpha_t = \cos^2\phi_t$ sẽ biến hệ số đó thành cosin của góc vừa bước qua. Trong hệ tọa độ gạch ngang, nghiệm chính xác tỷ lệ theo $\bar{\mathbf{x}} \propto \sqrt{1 + \bar\sigma^2}$, nên $\hat{\boldsymbol{\epsilon}} = \bar\sigma\bar{\mathbf{x}}/(1 + \bar\sigma^2)$ biến thiên dọc đường đi. Giữ cố định giá trị này suốt cả sải bước làm gọt bớt quá tay phần tín hiệu theo đúng hệ số co trên.

<!--en:b2f47474-->
Hệ quả vừa nêu cho biết hệ số co của một sải bước. Qua toàn bộ lượt lấy mẫu, các hệ số này nhân dồn với nhau; dưới đây ta tính tích đó cho 10, 50 và 999 sải bước chia đều trên lịch DDPM (999 sải bước đi lần lượt qua đủ 1000 mức). Có bao nhiêu phần sai số này còn tồn tại trên dữ liệu phi Gauss? Để kiểm tra, ta chạy DDIM trên phân phối hỗn hợp đã chuẩn hóa cùng dự đoán nhiễu chính xác $\hat{\epsilon} = -\sqrt{1 - \bar\alpha_t}\, \nabla \log p_t$, trong đó phân phối nhiễu ở mức $t$ có hai đỉnh tại $\pm\sqrt{\bar\alpha_t}\, m$ và phương sai thành phần $\bar\alpha_t v_0 + 1 - \bar\alpha_t$, với các tham số sạch $m = 0.970$ và $v_0 = 0.243^2$. Ta đối chiếu lượt chạy 10 và 50 sải bước với mốc chuẩn 999 sải bước xuất phát từ cùng các hạt giống đầu theo hai tiêu chí: khoảng cách trung bình giữa từng cặp điểm cuối tương ứng, và thống kê Kolmogorov–Smirnov (KS) đo độ chênh lớn nhất giữa hai hàm phân phối thực nghiệm.

<!--en:77b278ab-->
Mười sải bước làm co dữ liệu Gauss phương sai đơn vị theo hệ số $0.832$, năm mươi sải bước co theo hệ số $0.964$ và 999 sải bước co theo hệ số $0.998$. Các hệ số này hoàn toàn tất định và đo riêng sai số Euler vì dự đoán nhiễu là chính xác. Tăng số sải bước gấp năm lần giúp cắt độ hụt từ $0.17$ xuống $0.04$, đúng quy luật của phương pháp bậc nhất. Phân phối hỗn hợp cũng hành xử y hệt: mười sải bước lệch trung bình $0.08$ so với kết quả 999 sải bước trên thang đo có hai đỉnh đặt tại $\pm 0.97$, và thống kê KS cũng bằng $0.08$. Năm mươi sải bước kéo cả hai con số xuống còn khoảng $0.02$. :numref:`fig_mdl-dyn-ddim-strides` minh họa cả hai thí nghiệm.

<!--en:1f4cadbb-->
![(a) Mỗi cặp thuận $(x_0,\epsilon)$ của hỗn hợp chuẩn hóa sở hữu một đường cong riêng; cặp màu xanh đã băng qua thung lũng. Xuất phát từ cùng đầu mút nhiễu đó, DDIM với dự đoán nhiễu chính xác bám theo ODE dòng xác suất (10 sải bước: các chấm tròn; 999 sải bước đi từng mức: nét đứt) đi vào đỉnh bên kia: nó không bao giờ nhìn thấy đường cong riêng đã tạo ra mẫu. (b) Với dữ liệu Gauss phương sai đơn vị, dòng chính xác là ánh xạ đồng nhất (nét đứt); mười sải bước DDIM dùng dự đoán nhiễu chính xác làm co mọi mẫu theo hệ số $0.83$, đúng bằng sai số Euler trong hệ quả Gauss.](../img/mdl-dyn-ddim-strides.svg)

<!--en:10554afc-->
Phần (a) giải đáp cách đọc công thức cập nhật theo nghĩa đen lúc nãy: mẫu di chuyển dọc theo quỹ đạo dòng xác suất đi qua đầu mút nhiễu của nó, chứ không đi ngược theo đường cong thuận từng sinh ra nó. DDIM là đầu mút tất định của họ các quá trình ngược (:numref:`sec_mdl-time-reversal`), nơi các thành viên khác bơm lại một lượng nhiễu tùy chọn nhưng đều chia sẻ chung các phân phối biên tại từng thời điểm với quá trình thuận, nhờ đó một mạng đã huấn luyện phục vụ được cho tất cả. :numref:`sec_diffusion-samplers` sẽ bàn cách lựa chọn trong họ bộ lấy mẫu này.

<!--en:39894750-->
### Chạy DDIM trên hàm điểm khớp từ dữ liệu

<!--en:e5d281c8-->
Mọi bộ lấy mẫu từ đầu bài tới giờ đều được trao sẵn hàm điểm chính xác. Bây giờ chúng ta tự học hàm điểm từ mẫu rồi dùng nó để sinh dữ liệu ngay trên bài toán từng đánh bại động lực học Langevin: hỗn hợp chuẩn hóa gồm hai đỉnh tại $-m$ và $+m$, đánh lại trọng số để đỉnh trái giữ $0.8$ khối lượng và đỉnh phải giữ $0.2$.

<!--en:90df1cc6-->
Mô hình vẫn là hệ 17 đặc trưng cố định từng hoạt động tốt ở một mức nhiễu, nay được khớp riêng biệt tại từng mức trong 50 mức nhiễu mà lượt chạy DDIM 50 sải bước ghé qua. Ở mỗi mức, ta làm nhiễu 4096 mẫu sạch bốn lần rồi hồi quy nhiễu $\epsilon$ theo các đặc trưng của điểm nhiễu tính tại tọa độ $\sqrt{4.25}\, x_t$ sao cho các bướu cơ sở phủ lên dữ liệu chuẩn hóa giống hệt như trên dữ liệu gốc. Một lượng suy giảm trọng số nhỏ (:numref:`sec_weight_decay`) xử lý những bướu không có cặp mẫu nào chạm tới ở một mức nhiễu nhất định: bình phương tối thiểu thuần túy sẽ để mặc trọng số của chúng trôi tự do như từng thấy tại $x = 8$, còn số hạng phạt sẽ kéo gọn chúng về không. Sau đó DDIM chạy hai lần từ cùng tập nhiễu đầu của ô mã trước: một lần dùng dự đoán nhiễu chính xác của hỗn hợp lệch và một lần dùng mô hình vừa khớp. Nếu phép hồi quy ở mọi mức nhiễu thực sự học được thông tin mà một mức đơn lẻ bỏ lỡ, cả hai hàng kết quả đều phải tái tạo được đỉnh nhẹ có khối lượng $0.2$.

<!--en:5dc41536-->
Kết quả đúng như kỳ vọng. Cả hai hàng đều đặt một phần năm số mẫu sinh ra vào đỉnh nhẹ, chỉ lệch một hai phần trăm, ở đúng bài toán mà động lực học Langevin dùng hàm điểm chính xác một mức từng bỏ lại gần một nửa số mẫu. Bộ lấy mẫu dùng hàm khớp chưa từng nhìn thấy hàm mật độ, hàm điểm giải tích hay con số $0.2$: tất cả những gì nó thấy chỉ là các điểm nhiễu và vector nhiễu đã tạo ra chúng.

<!--en:30f1d632-->
Hai hàng xuất phát từ cùng các hạt giống nhiễu nên phần sai lệch chung giữa chúng là sai số của bộ lấy mẫu, còn phần khác biệt giữa chúng là sai số của phép khớp. Cả hai cùng cho tâm đỉnh nhẹ thấp hơn mốc $0.97$ vài phần trăm và đỉnh nặng hơi hẹp hơn thực tế – khoảng $0.23$ so với $0.243$. Ở hàng dùng dự đoán nhiễu chính xác thì nguồn sai số duy nhất là sai số Euler, nên đây chính là dấu ấn của năm mươi sải bước: mức co vài phần trăm khớp hoàn toàn với con số $0.964$ mà hệ quả Gauss đã báo trước. Phép khớp từ mẫu chỉ cộng thêm một sai số dễ thấy duy nhất: độ rộng của đỉnh nhẹ nới lên khoảng $0.25$ đến $0.28$ trong khi hàng chính xác cho khoảng $0.24$. Hai đỉnh không khác nhau gì ngoài thị phần dữ liệu nên phần sai số dư này xuất phát chính từ đó: bình phương tối thiểu ưu tiên phân bổ 17 trọng số vào nơi tập trung nhiều cặp mẫu, mà chỉ có một phần năm số cặp rơi vào đỉnh nhẹ. Thống kê KS xác nhận điều này: mỗi hàng chỉ cách một tập mẫu thực rút mới vài phần trăm, và khoảng cách giữa hai hàng với nhau cũng không lớn hơn thế.

<!--en:6a1ccf6a-->
Một mô hình khuếch tán thực thụ không khớp tách rời từng mức nhiễu như vậy: mạng nơ-ron nhận mức nhiễu làm đầu vào và chia sẻ chung bộ trọng số trên toàn bộ các mức (bài tập :exref:`ex_mdl-score-matching-diffusion-flow-learned-noise`). Tuy nhiên, bản chất bài toán hồi quy, cơ chế lấy mẫu và sự tách bạch hai nguồn sai số vẫn giữ nguyên không đổi.

<!--en:52a214ed-->
### Dẫn hướng bằng quy tắc Bayes

<!--en:bf738c32-->
Một bộ lấy mẫu cho phân phối $p$ sẽ trả về đủ mọi chủng loại mẫu mà $p$ chứa đựng. Nhưng trong ứng dụng, ta thường chỉ muốn sinh một loại cụ thể: ảnh thuộc một lớp nhất định hoặc ảnh khớp với một câu mô tả. Kỹ thuật *dẫn hướng* lái bộ lấy mẫu hướng về lớp $y$ bằng cách biến đổi trường hàm điểm mà nó đi theo. :numref:`sec_diffusion-images` xây dựng các bộ lấy mẫu có dẫn hướng và đánh giá chúng trên dữ liệu ảnh. Tại đây, ta rút ra hai sự thật cốt lõi mà ví dụ hỗn hợp một chiều cho phép kiểm tra tận tay: dẫn hướng chính là quy tắc Bayes viết cho hàm điểm, và khi hệ số dẫn hướng lớn hơn một thì bộ lấy mẫu đi theo những mật độ không thể xuất phát từ bất kỳ dữ liệu sạch thêm nhiễu nào.

<!--en:bc1aded3-->
Trên phân phối hỗn hợp chuẩn hóa có hai trọng số bằng nhau, gọi $y$ là biến cố "thuộc đỉnh bên phải", nghĩa là ta chỉ muốn sinh mẫu từ riêng lớp $\mathcal{N}(m, v_0)$ với $m = 0.970$ và $v_0 = 0.243^2$. Quy tắc Bayes ở mức nhiễu $t$, $p_t(\mathbf{x} \mid y) \propto p_t(\mathbf{x})\, p_t(y \mid \mathbf{x})$, chuyển thành phép cộng đối với hàm điểm vì xác suất biên $p(y)$ không phụ thuộc vào $\mathbf{x}$:

<!--en:1cd41e75-->
Hàm điểm có điều kiện bằng hàm điểm không điều kiện cộng với gradient logarit xác suất của một bộ phân loại, và mọi bộ lấy mẫu trong mục này đều chạy được nguyên vẹn khi thay trường mới ấy vào. **Dẫn hướng dùng bộ phân loại** :cite:`Dhariwal.Nichol.2021` lấy số hạng thứ hai từ một bộ phân loại $p_{\boldsymbol{\phi}}(y \mid \mathbf{x}, t)$ huấn luyện trên đầu vào nhiễu rồi nhân nó với **hệ số dẫn hướng** $\gamma$:

<!--en:983d47be-->
Khi $\gamma = 1$, đây đúng là quy tắc Bayes. Khi $\gamma > 1$, trường dẫn hướng là hàm điểm của một mật độ *nghiêng* thu được khi nâng xác suất bộ phân loại lên một lũy thừa. **Dẫn hướng không cần bộ phân loại (CFG)** :cite:`Ho.Salimans.2022` đọc đẳng thức :eqref:`eq_mdl-guidance-bayes` theo chiều từ phải sang trái, $\nabla \log p_t(y \mid \mathbf{x}) = \nabla \log p_t(\mathbf{x} \mid y) - \nabla \log p_t(\mathbf{x})$, nhờ vậy không cần huấn luyện bộ phân loại riêng mà chỉ cần mô hình hàm điểm có điều kiện và không điều kiện $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, y)$ cùng $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, \varnothing)$ do chung một mạng cung cấp (:numref:`subsec_diffusion-images-guided`):

<!--en:0e102b10-->
viết lại tương đương thành $(1 - \gamma)\, \mathbf{s}_\varnothing + \gamma\, \mathbf{s}_y$; khi $\gamma > 1$, tổ hợp này ngoại suy vượt qua cả hàm điểm có điều kiện.

<!--en:f38285fc-->
Có một sự thật toán học giới hạn cách diễn giải trường hợp $\gamma > 1$: mật độ nghiêng $\tilde p_t$ nói chung không phải là phân phối biên có nhiễu của *bất kỳ* phân phối dữ liệu sạch nào. Phân phối biên $p_t$ là phân phối của $\sqrt{\bar\alpha_t}\, \mathbf{x}_0$ cộng nhiễu thang $\sigma_t$, nên theo cận độ cong ở :eqref:`eq_mdl-noised-curvature` không trị riêng nào của $-\nabla^2 \log p_t$ được phép vượt quá $1/\sigma_t^2$ dù dữ liệu gốc là gì đi nữa. Nâng xác suất bộ phân loại lên lũy thừa $\gamma$ sẽ cộng thêm độ cong mới, tập trung mạnh nhất ở vùng ranh giới chính giữa hai lớp. Với hỗn hợp hai đỉnh, cận độ cong bị phá vỡ ngay tại điểm giữa một khi $\gamma > 1 + v_0 v_t/(\sigma_t^2 m^2)$, trong đó $v_t = \bar\alpha_t v_0 + \sigma_t^2$ là phương sai của một lớp đã thêm nhiễu (bài tập :exref:`ex_mdl-score-matching-diffusion-flow-guided-marginals`). Ngưỡng gãy này chỉ bằng $1.0625$ ở các mức nhiều nhiễu nhất và bằng $1.09$ tại $t = 100$. Ở $\gamma = 3$, cận độ cong chỉ còn thỏa mãn trên khoảng mười mức ít nhiễu nhất trong tổng số một nghìn mức, và ở $\gamma = 10$ thì còn ít hơn nữa.

<!--en:084b533d-->
Vì sao ta cần bận tâm tới điều đó? Nếu họ mật độ nghiêng thực sự là các phân phối biên có nhiễu của cùng một phân phối sạch nào đó, thì chuỗi lấy mẫu ngược chạy theo hàm điểm của chúng chắc chắn sẽ đáp xuống đúng phân phối sạch ấy như từng làm với $p$. Đằng này chúng không tương thích với bất kỳ phân phối sạch nào, nên không định lý nào báo trước được chuỗi có dẫn hướng sẽ kết thúc ở đâu. Hãy kiểm tra trực tiếp bằng thực nghiệm. Ta chạy chuỗi lấy mẫu tổ tiên của :numref:`sec_mdl-ddpm-discretized-sde` trên các hàm điểm chính xác – gồm hàm điểm không điều kiện của hỗn hợp và hàm điểm có điều kiện theo lớp của phân phối Gauss đơn $\mathcal{N}(\sqrt{\bar\alpha_t}\, m,\ v_t)$ – tổ hợp theo :eqref:`eq_mdl-cfg` tại $\gamma \in \{1, 3, 10\}$.

<!--en:5350a944-->
Tại $\gamma = 1$, chuỗi tái tạo đúng lớp đích: toàn bộ khối lượng nằm bên phải điểm không (nơi hỗn hợp không điều kiện chỉ đặt một nửa khối lượng), còn trung bình và độ lệch chuẩn khớp trong khoảng $0.01$ quanh giá trị thực $0.970$ và $0.243$. Tại $\gamma = 3$ và $10$, không còn khối lượng nào bên đỉnh trái để chuyển sang nữa, nên lực dẫn hướng đẩy lệch chính vị trí của đỉnh phải ra xa ranh giới giữa hai lớp – dịch sang khoảng $1.03$ rồi lên khoảng $1.07$ đến $1.08$. Độ rộng của đỉnh hầu như giữ nguyên, chỉ biến đổi trong phạm vi $5\%$ quanh mức $0.24$.

<!--en:911bafa3-->
Đây chính là hệ quả trực quan của việc phá vỡ cận độ cong. Ở mức sạch cuối cùng, hai lớp cách xa nhau tám lần độ lệch chuẩn nên bộ phân loại chắc chắn tuyệt đối, khiến mật độ nghiêng tại đó trùng khít với chính lớp đích có kỳ vọng $0.970$ với mọi $\gamma$. Một chuỗi ngược đi theo các phân phối biên nhất quán của cùng một quá trình thuận ắt phải kết thúc đúng trên phân phối ấy. Thế nhưng tại $\gamma = 3$ và $10$, chuỗi của ta lại đáp lệch sang bên phải khoảng $0.06$ và $0.1$, bởi dãy mật độ mà nó lần theo không thuộc về bất kỳ quá trình thuận đơn lẻ nào. Độ dịch này được tích lũy ở các mức nhiễu trung gian nơi hai lớp nhiễu vẫn còn chồng lấp lên nhau (bài tập :exref:`ex_mdl-score-matching-diffusion-flow-guidance-levels`). Như vậy, dẫn hướng với $\gamma > 1$ đẩy các mẫu lùi xa khỏi lớp đối diện, vượt qua cả tâm thực của chính lớp đích. Một lớp chỉ gồm một đỉnh Gauss đơn lẻ thì chẳng có mấy độ đa dạng để đánh mất; nhưng trên dữ liệu ảnh, sự sụt giảm độ đa dạng này đo đếm được rất rõ (:numref:`subsec_diffusion-images-guided`).

<!--en:4baa454f-->
Dù có dẫn hướng hay không, mọi bộ lấy mẫu trong mục này đều phải tính hàm điểm rất nhiều lần vì quỹ đạo của chúng bị uốn cong. Hệ quả Gauss đã chỉ ra rằng ngay cả dữ liệu đơn giản nhất cũng tạo ra đường đi cong trên đồng hồ của DDIM. Trước đó ta chọn quá trình thuận chỉ vì nó cho hạt nhân Gauss tiện lợi chứ chưa từng tự hỏi liệu các đường đi của nó có dễ bám theo hay không. Vậy những đường đi nào nối từ nhiễu tới dữ liệu mới thực sự thẳng?

<!--en:30ac03ff-->
## Tóm tắt

<!--en:de6ef577-->
Hàm điểm không cần hằng số chuẩn hóa, và đối với dữ liệu đã thêm nhiễu, nó chính là kỳ vọng có điều kiện của một mục tiêu mà ta biết rõ cho từng cặp huấn luyện là $-\boldsymbol{\epsilon}/\sigma$. Nhờ vậy phương pháp bình phương tối thiểu trên các cặp nhiễu học được hàm điểm thuần túy từ mẫu, với giá trị mất mát dừng ở mức sàn phương sai hậu nghiệm chứ không phải tại số không. Tuy nhiên chỉ một mức nhiễu đơn lẻ là chưa đủ: ở xa vùng dữ liệu, đường khớp nhận giá trị tùy tiện, còn động lực học Langevin giữ nguyên tỷ trọng của phân phối khởi tạo khi bỏ lại gần một nửa số mẫu trong chiếc đỉnh vốn chỉ chứa một phần năm khối lượng. Khi có hàm điểm tại mọi mức nhiễu dọc theo một quá trình thuận, hai bộ lấy mẫu nổi tiếng nhất chỉ đơn giản là rời rạc hóa những phương trình liên tục đã biết. DDPM là SDE bảo toàn phương sai được quan sát tại các thời điểm rời rạc, đi kèm hàm mất mát khớp hàm điểm qua khử nhiễu đánh trọng số theo $\sigma_t^2$. DDIM là phương pháp Euler cho ODE dòng xác suất trong hệ tọa độ $(\bar\sigma, \bar{\mathbf{x}})$ – chính xác tuyệt đối cho khối điểm đơn và hơi co quá mức trên dữ liệu Gauss. Khi chạy trên các hàm điểm khớp bằng bình phương tối thiểu ở mọi mức nhiễu, DDIM khôi phục đúng cặp trọng số $0.8$ và $0.2$ mà một mức nhiễu đơn lẻ bất lực. Dẫn hướng chính là quy tắc Bayes viết cho hàm điểm, và khi $\gamma > 1$ bộ lấy mẫu đi theo những mật độ uốn cong gắt hơn bất kỳ mật độ dữ liệu thêm nhiễu thực thụ nào.

<!--en:2294243a-->
## Bài tập

<!--en:ca210c8e-->
1. [code] **Độ chệch rời rạc hóa của Langevin.** Với phân phối đích Gauss $p = \mathcal{N}(0, v)$, bộ lấy mẫu Langevin của :eqref:`eq_mdl-langevin` với bước $h$ là hệ thức truy hồi tuyến tính $x \leftarrow (1 - \tfrac{h}{2v})\, x + \sqrt{h}\, \xi$.
    1. Hãy tìm miền kích thước bước để hệ thức truy hồi có phân phối dừng, tính phương sai dừng đó và khai triển độ chệch tới bậc nhất theo $h$.
    1. Hãy xem từng đỉnh của phân phối hỗn hợp trong ô mã định nghĩa `langevin` như một phân phối Gauss tách biệt có $v = 0.25$, từ đó dự đoán giá trị dừng của $\mathbb{E}[X^2]$ tại $h \in \{0.01, 0.1, 0.25, 0.5\}$. Hãy so sánh từng độ chệch dự đoán với sai số chuẩn Monte Carlo của ước lượng từ 10 000 chuỗi. Sau đó hãy chạy `langevin` trong 2000 bước ở từng kích thước bước trên xuất phát từ tập điểm đầu `rng.normal(0.0, 3.0, 10000)` của `warm`. Bắt đầu từ kích thước bước nào trở lên thì thí nghiệm phân giải rõ được độ chệch này?
    1. Thuật toán Langevin có hiệu chỉnh Metropolis :cite:`Roberts.Tweedie.1996` triệt tiêu độ chệch trên bằng một phép kiểm định chấp nhận – bác bỏ đòi hỏi tỷ số mật độ $p(\mathbf{x}') / p(\mathbf{x})$. Vì sao một bộ lấy mẫu chỉ được cung cấp mạng hàm điểm đã huấn luyện $\mathbf{s}_{\boldsymbol{\theta}}$ không thể áp dụng trực tiếp phép kiểm định đó?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity`

<!--en:16a83b42-->
1. [code] **Tôi luyện để thoát khỏi một đỉnh.** Trong ô mã định nghĩa `langevin`, các chuỗi khởi hành trong một đỉnh của $0.8\, \mathcal{N}(-2, 0.5^2) + 0.2\, \mathcal{N}(2, 0.5^2)$ bị kẹt lại luôn ở đó, còn cách khởi tạo trải rộng lại bỏ gần một nửa khối lượng ở phía bên phải. Động lực học Langevin tôi luyện trước tiên chạy bộ lấy mẫu trên các mật độ làm trơn $p_\sigma$ – ở đây là hỗn hợp có phương sai thành phần $0.25 + \sigma^2$ – lần lượt qua dãy mức nhiễu giảm dần $\sigma = 2, 1, 0.5, 0.25, 0.1, 0$.
    1. Khi hai trọng số bằng nhau, $p_\sigma$ không còn thung lũng khi $\sigma \ge 1.94$ như bài học đã tìm ra. Với cặp trọng số $0.8$ và $0.2$, thung lũng khép lại sớm hơn. Hãy đếm số lần đổi dấu của `mixture_score` với `ws=(0.8, 0.2)` trên một lưới mịn để tìm giá trị $\sigma$ nhỏ nhất không còn thung lũng. Những mức nào trong dãy đã cho không có thung lũng?
    1. Hãy chạy $300$ bước `langevin` tại mỗi mức trong dãy (truyền phương sai thành phần $0.25 + \sigma^2$ vào đối số `var`) cho 10 000 chuỗi xuất phát tại $-2$, rồi chạy lại cho 10 000 chuỗi xuất phát tại $+2$. Hãy thực hiện toàn bộ quy trình này hai lần: một lần giữ bước cố định $h = 0.01$ và một lần chọn $h = 0.04\, (0.25 + \sigma^2)$ (bằng $0.01$ tại $\sigma = 0$). Hãy báo cáo tỷ lệ chuỗi có $X > 0$ ở cuối mỗi lượt trong bốn lượt chạy. Quy tắc chọn bước nào giúp chuỗi quên hẳn vị trí xuất phát? Tỷ lệ thu được tiến sát giá trị đích $0.2$ nhưng chưa chạm hẳn tới đó. Hãy tính phần khối lượng của $p_\sigma$ nằm bên phải điểm không ở từng mức nhiễu, và cho biết tỷ trọng giữa hai phía đã bị chốt lại ở mức nhiễu nào.
    1. :citet:`song2019generative` co giãn kích thước bước ở mỗi mức tỷ lệ với $\sigma^2$. Hãy dùng hệ số co của công thức truy hồi tuyến tính trong bài tập :exref:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity` để giải thích vì sao bước nhảy cố định thất bại ở các mức nhiễu lớn.
   :exlabel:`ex_mdl-score-matching-diffusion-flow-annealing`

<!--en:73e4404d-->
1. [code] **Mức sàn rủi ro Bayes.** ● Ô mã khớp `w_ls` in ra sai số bình phương trung bình của mô hình khớp và của hàm điểm chính xác – cả hai đều lấy trung bình trên cùng 16 384 cặp nhiễu – bên cạnh mức sàn quần thể tính bằng cầu phương số.
    1. Bài học đã suy ra mức sàn ở :eqref:`eq_mdl-dsm-floor`, tức rủi ro Bayes của bài toán hồi quy, từ bổ đề hồi quy khi chọn $\mathbf{v} = \mathbf{0}$. Hãy dùng công thức Tweedie ở :eqref:`eq_mdl-tweedie` để chứng minh mức sàn này cũng bằng $\mathbb{E}\, \operatorname{tr} \textrm{Cov}[\mathbf{x} \mid \tilde{\mathbf{x}}] / \sigma^4$, và kiểm tra hai biểu thức khớp nhau khi $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, v \mathbf{I})$. Mức sàn biến đổi thế nào khi $\sigma \to 0$ đối với dữ liệu có mật độ trơn, và đối với tập huấn luyện gồm $n$ điểm rời rạc phân biệt? Ở giới hạn đó, bộ khử nhiễu tối ưu trên tập huấn luyện hữu hạn trả về kết quả gì?
    1. Giá trị trung bình in ra của hàm điểm chính xác không trùng khít với mức sàn quần thể. Hãy tính sai số chuẩn của giá trị trung bình này theo hai cách: từ 16 384 bình phương sai số từng cặp như thể tất cả đều độc lập với nhau, và từ 4096 giá trị trung bình gộp trên bốn bản sao nhiễu của từng điểm sạch. Vì sao hai kết quả khác nhau, và cách nào khớp với `errs.std()` – độ lệch chuẩn qua hai mươi lần rút mẫu mới mà bài học đã in ra? Con số trung bình in ra có nhất quán với mức sàn quần thể không? Cuối cùng, hãy giải thích vì sao mô hình khớp và hàm điểm chính xác khi đánh giá trên cùng tập cặp mẫu lại lệch nhau ít hơn rất nhiều so với sai số chuẩn này.
   :exlabel:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor`

<!--en:f6fde0c2-->
1. **Các hàm trọng số qua các mức nhiễu.** ● Xét phương trình VP-SDE với lịch tuyến tính $\beta(t) = \beta_{\min} + t\, (\beta_{\max} - \beta_{\min})$ trên đoạn $[0, 1]$, với $\beta_{\min} = 0.1$ và $\beta_{\max} = 20$, sao cho $\bar{\alpha}(t) = \exp\big(-\beta_{\min} t - \tfrac12 (\beta_{\max} - \beta_{\min}) t^2\big)$ và $\sigma_t^2 = 1 - \bar{\alpha}(t)$. Giả sử dữ liệu trong $\mathbb{R}^d$ có mật độ trơn và $\mathbb{E} \| \nabla \log p_t \|^2$ bị chặn khi $t \to 0$. Ký hiệu $R(t)$ là rủi ro Bayes của mất mát DSM có điều kiện theo nhiễu ở :eqref:`eq_mdl-ncsm-loss` tại mức $t$, tức mức sàn ở :eqref:`eq_mdl-dsm-floor` khi thay $\sigma$ bằng $\sigma_t$.
    1. Hãy chứng minh $R(t) \approx d / (\beta_{\min} t)$ khi $t \to 0$.
    1. Hãy tìm dáng điệu tiệm cận của $w(t)\, R(t)$ khi $t \to 0$ ứng với $w = 1$, ứng với trọng số DDPM $w = \sigma_t^2$, và ứng với trọng số hợp lý $w = g^2 = \beta(t)$. Với những cách chọn trọng số nào thì tích phân $\int_0^1 w(t)\, R(t)\, dt$ hữu hạn, và mỗi cách chọn nhấn mạnh vùng mức nhiễu nào?
    1. Quá trình huấn luyện lấy mẫu đều $t$ trên đoạn $[\varepsilon, 1]$. Với trọng số hợp lý, hãy chứng minh mômen bậc hai của $w(t)\, R(t)$ dưới phép lấy mẫu này tăng cỡ $1/\varepsilon$. Thay vào đó, :citet:`Song.Durkan.Murray.ea.2021` (Mục 5.1) rút $t$ từ mật độ tỷ lệ với $\beta(t) / \sigma_t^2$ trên $[\varepsilon, 1]$ rồi nhân số hạng DSM tại mức vừa rút với $c\, \sigma_t^2$, trong đó hằng số $c = \tfrac{1}{1 - \varepsilon} \int_\varepsilon^1 \beta(r) / \sigma_r^2\, dr$. Hãy chứng minh ước lượng này không chệch đối với hàm mất mát mang trọng số hợp lý, đồng thời giá trị của nó tại điểm tối ưu là $c\, \sigma_t^2\, R(t)$ luôn bị chặn khi $t \to 0$.
   :exlabel:`ex_mdl-score-matching-diffusion-flow-weightings`

<!--en:5a8efb9c-->
1. [code] **Tác động dẫn hướng theo từng dải mức nhiễu.** ● Trong ô mã định nghĩa `cfg_sample`, nâng $\gamma$ từ $1$ lên $10$ đẩy trung bình mẫu có dẫn hướng từ khoảng $0.97$ sang khoảng $1.07$ đến $1.08$.
    1. Bài học khẳng định rằng tại mức sạch cuối cùng, mật độ nghiêng trùng với chính lớp đích. Hãy kiểm tra điều đó. Tại mức cuối của chuỗi là $t = 0$ trong `cfg_sample`, xác suất hậu nghiệm của lớp ứng với đỉnh phải là một hàm logistic theo $x$. Hãy viết biểu thức hàm đó và dùng cầu phương số tính kỳ vọng của mật độ nghiêng tỷ lệ với $p_t(x)\, p_t(y \mid x)^{\gamma}$ tại mức ấy ứng với $\gamma \in \{1, 3, 10\}$. Mỗi kỳ vọng này lệch khỏi $m$ bao xa, và các kỳ vọng lấy mẫu được in ra lệch bao xa?
    1. Hãy sửa `cfg_sample` để chỉ dùng $\gamma = 10$ trên các bước $t \ge 500$, hoặc chỉ trên $200 \le t < 500$, hoặc chỉ trên $t < 200$, còn các bước ngoài dải giữ $\gamma = 1$. Dải mức nhiễu nào tạo ra độ dịch chuyển đỉnh? Hãy liên hệ câu trả lời với độ tách biệt $\sqrt{\bar{\alpha}_t}\, m / \sqrt{v_t}$ giữa hai lớp đã làm nhiễu, trong đó $m$ và $v_0$ là hai biến `m` và `v0`, còn $v_t = \bar{\alpha}_t\, v_0 + 1 - \bar{\alpha}_t$ là phương sai thành phần có nhiễu (biến `v` trong `cfg_sample`).
    1. :citet:`Kynkaanniemi.Aittala.Karras.ea.2024` nhận thấy trên các mô hình sinh ảnh rằng dẫn hướng gây hại ở mức nhiễu cao, hầu như không cần thiết ở mức nhiễu thấp và phát huy lợi ích ở dải giữa. Ví dụ một chiều tái hiện được những phần nào của quy luật ấy, và không thể bộc lộ phần nào?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-guidance-levels`

<!--en:ca7f414d-->
1. **Mật độ có dẫn hướng và phân phối biên có nhiễu.** ● Trường dẫn hướng ở :eqref:`eq_mdl-cfg` khi $\gamma > 1$ là hàm điểm của mật độ nghiêng $\tilde{p}_t(\mathbf{x}) \propto p_t(\mathbf{x})\, p_t(y \mid \mathbf{x})^{\gamma}$. Ta gọi một mật độ là phân phối biên có nhiễu ở mức $t$ nếu nó là phân phối của $\sqrt{\bar{\alpha}_t}\, \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}$ với $\sigma_t^2 = 1 - \bar{\alpha}_t$ ứng với một phân phối sạch nào đó của $\mathbf{x}_0$.
    1. Hãy áp dụng :eqref:`eq_mdl-noised-curvature` cho biến sạch $\sqrt{\bar{\alpha}_t}\, \mathbf{x}_0$ để chứng minh mọi phân phối biên có nhiễu $p_t$ đều thỏa mãn

       $$\nabla^2 \log p_t(\mathbf{x}) = -\frac{\mathbf{I}}{\sigma_t^2} + \frac{\bar{\alpha}_t}{\sigma_t^4} \textrm{Cov}\left[ \mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x} \right].$$

       Từ đó hãy kết luận không có trị riêng nào của $-\nabla^2 \log p_t$ vượt quá $1 / \sigma_t^2$, bất kể phân phối sạch là gì.
    1. Trong `cfg_sample`, hai lớp đã thêm nhiễu là $\mathcal{N}(\pm \sqrt{\bar{\alpha}_t}\, m, v_t)$, với $m$ và $v_0$ là các biến `m` và `v0`, còn $v_t = \bar{\alpha}_t\, v_0 + \sigma_t^2$ là phương sai thành phần có nhiễu. Nhãn $y$ chỉ lớp bên phải. Hãy chứng minh $-(\log \tilde{p}_t)''(x) = 1/v_t + (\gamma - 1)\, a_t^2\, \varsigma(a_t x)\, (1 - \varsigma(a_t x))$, trong đó $a_t = 2 \sqrt{\bar{\alpha}_t}\, m / v_t$ và $\varsigma(u) = 1 / (1 + e^{-u})$ là hàm logistic.
    1. Hãy tìm giá trị $\gamma$ nhỏ nhất khiến $\tilde{p}_t$ vi phạm cận ở câu (a) tại một điểm $x$ nào đó. Hãy tính ngưỡng này tại các mức $t = 0$, $100$ và $500$ của `alpha_bar`, cũng như giới hạn của nó khi $t \to N$. Các con số tìm được nói lên điều gì về dãy mật độ mà chuỗi trong `cfg_sample` đi theo tại $\gamma = 3$?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-guided-marginals`

<!--en:3eeb069e-->
1. **Sai số hàm điểm và hàm hợp lý.** ●● Dưới trọng số hợp lý $w = g^2$, mất mát hàm điểm quần thể chặn trên phân kỳ Kullback–Leibler từ dữ liệu tới mô hình theo Định lý 1 của :citet:`Song.Durkan.Murray.ea.2021`. Bài báo gốc chứng minh cận này thông qua độ đo trên không gian quỹ đạo; bài tập này suy ra nó từ phương trình Fokker–Planck trong :numref:`sec_mdl-fokker-planck` theo hướng của :citet:`Lu.Zheng.Bao.ea.2022` – nhóm tác giả áp dụng cách này cho cả SDE (Mệnh đề C.1 của họ) lẫn ODE dòng xác suất (Định lý 3.1 của họ). Giả sử SDE thuận $d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\, dt + g(t)\, d\mathbf{W}$ có các phân phối biên $p_t$ trên $[0, T]$. Theo thời gian ngược $\bar t = T - t$, quá trình đảo ngược chính xác và quá trình mô hình lần lượt là

   $$\begin{aligned}d\mathbf{x} &= \left[ -\mathbf{f} + g^2\, \nabla \log p_t \right] d\bar t + g\, d\mathbf{B}_{\bar t}, \\ d\mathbf{x} &= \left[ -\mathbf{f} + g^2\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t) \right] d\bar t + g\, d\mathbf{B}_{\bar t},\end{aligned}$$

   tính tại $t = T - \bar t$. Quá trình đầu có phân phối biên $p_t$; quá trình thứ hai khởi hành từ tiên nghiệm $\pi$ tại $\bar t = 0$ có phân phối biên $q_t$. Giả sử mọi mật độ đều trơn, dương và suy giảm đủ nhanh để thực hiện được mọi phép tích phân từng phần.
    1. Hãy viết cả hai phương trình Fokker–Planck theo biến $\bar t$ dưới dạng phương trình liên tục $\partial_{\bar t} \rho = -\nabla \cdot (\rho\, \mathbf{u})$ và xác định hai trường vận tốc $\mathbf{u}_p$ cùng $\mathbf{u}_q$.
    1. Hãy chứng minh $\frac{d}{d\bar t} D_{\textrm{KL}}(p_t \,\|\, q_t) = \mathbb{E}_{p_t}\left[ (\mathbf{u}_p - \mathbf{u}_q)^\top \nabla \log (p_t / q_t) \right]$.
    1. Hãy chặn trên vế phải bởi $\tfrac12 g^2\, \mathbb{E}_{p_t} \| \mathbf{s}_{\boldsymbol{\theta}} - \nabla \log p_t \|^2$, lấy tích phân theo $\bar t$ để thu được

       $$\begin{aligned}D_{\textrm{KL}}(p_0 \,\|\, q_0) &\le D_{\textrm{KL}}(p_T \,\|\, \pi) \\ &\quad + \frac12 \int_0^T g(t)^2\, \mathbb{E}_{p_t} \left\| \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t) - \nabla \log p_t(\mathbf{x}) \right\|^2 dt.\end{aligned}$$

       Dưới điều kiện nào trên $q_t$ thì bất đẳng thức chặn đạo hàm đạt dấu bằng?
    1. Hãy lặp lại câu (a) và (b) cho ODE dòng xác suất khi thay hàm điểm bằng $\mathbf{s}_{\boldsymbol{\theta}}$. Số hạng nào từng giúp chứng minh được câu (c) nay không còn xuất hiện, và vì sao chỉ riêng sai số hàm điểm không còn chặn trên được $D_{\textrm{KL}}(p_0 \,\|\, q_0)$?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-likelihood-bound`

<!--en:eef13283-->
1. [extended] **Học mạng dự đoán nhiễu dùng chung.** ●● Ô mã định nghĩa `fit_eps` học dự đoán nhiễu bằng 17 đặc trưng cố định với một phép khớp riêng ở từng mức trong $50$ mức nhiễu. Một mô hình khuếch tán thực tế dùng chung một mạng nơ-ron duy nhất cho mọi mức. Hãy xây dựng mạng đó trên cùng bộ dữ liệu – các mẫu `draw(size)` của hỗn hợp lệch đã chuẩn hóa – dưới lịch DDPM `beta` và `alpha_bar`.
    1. Trong framework thuộc thẻ của bạn, hãy huấn luyện mạng dự đoán nhiễu $\epsilon_{\boldsymbol{\theta}}(x_t, t)$ nhận đầu vào $(x_t, t/1000)$ gồm hai tầng ẩn có $64$ đơn vị tanh bằng bộ tối ưu Adam với tốc độ học $3\times10^{-3}$ qua 4000 bước trên các batch gồm $256$ mẫu sinh mới, dùng hàm mất mát đơn giản với $t$ lấy mẫu đều trên 1000 mức. Hãy tính căn bậc hai sai số bình phương trung bình của mạng so với dự đoán nhiễu chính xác `eps_hat(xt, a, ws)` trên các mẫu của $p_t$ tại một số mức $t$, và làm tương tự cho mô hình đặc trưng khớp trong bài tại đúng các mức mà chúng được khớp. Sai số của mỗi mô hình lớn nhất ở đâu?
    1. Hãy lấy mẫu bằng `ddim` từ nhiễu đầu `z` tại $K = 10$ và $K = 50$, đồng thời lấy mẫu bằng bước tổ tiên của :numref:`sec_mdl-ddpm-discretized-sde` (vòng lặp `cfg_sample` khi thay hàm điểm có dẫn hướng bằng hàm điểm từ mạng vừa học). Hãy đối chiếu từng tập mẫu sinh ra với `x_exact`, `x_fit` và `x_true` thông qua khối lượng ở đỉnh nhẹ, độ rộng của hai đỉnh và thống kê `ks`. Bộ lấy mẫu nào nhạy cảm nhất với sai số ở câu (a), và sai số đó xâm nhập mạnh nhất ở bước nào của bộ lấy mẫu?
    1. Hãy huấn luyện lại mạng với trọng số theo từng mức ứng với $w = 1$ và ứng với trọng số hợp lý $w = \beta$ – tức nhân mất mát dự đoán nhiễu ở mức $t$ với tỷ số $w(t) / (1 - \bar{\alpha}_t)$ – rồi lặp lại câu (a) và (b). Bài tập :exref:`ex_mdl-score-matching-diffusion-flow-weightings` đã dự đoán vùng mức nhiễu mà mỗi hàm trọng số ưu tiên phục vụ: kết quả sai số thực nghiệm có khớp với dự đoán đó không?

   Sản phẩm cần nộp là bảng tổng hợp các thống kê ở câu (b) cho từng cách chọn trọng số và từng bộ lấy mẫu, kèm đồ thị biểu diễn sai số ở câu (a) theo $t$.
   :exlabel:`ex_mdl-score-matching-diffusion-flow-learned-noise`

<!--en:796c9793-->
[Thảo luận](https://d2l.discourse.group/t/36840)

<!--en:4c36f03c-->
Khớp hàm điểm qua khử nhiễu và mô hình khuếch tán dựa trên hàm điểm<br>**định lý Hyvärinen và Vincent · công thức Tweedie · trộn Langevin · DDPM và DDIM · dẫn hướng không cần bộ phân loại**

<!--en:85a36436-->
::: {.slide title="Làm sao học được trường hàm điểm mà ta không thể tính giá trị?"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:41e3fbf0-->
Cả hai quá trình ngược sinh dữ liệu – SDE ngược thời gian của Anderson và ODE dòng xác suất – đều chỉ cần duy nhất một đại lượng chưa biết: hàm điểm $\nabla_{\mathbf{x}}\log p_t(\mathbf{x})$ của phân phối dữ liệu đã thêm nhiễu.

<!--en:d193abc5-->
- **Vì sao hợp lý cực đại bế tắc trên mô hình năng lượng:** Tham số hóa mật độ linh hoạt $p_{\boldsymbol{\theta}}(\mathbf{x}) = \frac{e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}}{Z_{\boldsymbol{\theta}}}$ đòi hỏi hằng số chuẩn hóa $Z_{\boldsymbol{\theta}} = \int_{\mathbb{R}^d} e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\,d\mathbf{x}$, bất khả thi trong không gian nhiều chiều.

<!--en:d70a001b-->
- **Hàm điểm triệt tiêu hằng số chuẩn hóa:** Lấy đạo hàm $\log p_{\boldsymbol{\theta}}(\mathbf{x})$ theo **trạng thái $\mathbf{x}$** làm $\log Z_{\boldsymbol{\theta}}$ biến mất:
  $$\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) = \nabla_{\mathbf{x}}\log p_{\boldsymbol{\theta}}(\mathbf{x}) = -\nabla_{\mathbf{x}}E_{\boldsymbol{\theta}}(\mathbf{x})$$

<!--en:7bcc9184-->
- **Nghịch lý huấn luyện:** Ta muốn cực tiểu hóa mục tiêu **khớp hàm điểm tường minh (ESM)** $J_{\text{ESM}}(\boldsymbol{\theta}) = \frac{1}{2}\mathbb{E}_{\mathbf{x}\sim p}\big[\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) - \nabla\log p(\mathbf{x})\|^2\big]$, nhưng trong tay chỉ có $n = 4{,}096$ mẫu dữ liệu $\mathbf{x}_i \sim p$ và không thể tính $\nabla\log p(\mathbf{x}_i)$ dù chỉ tại một điểm.

<!--en:704030a0-->
::: {.slide title="Khớp hàm điểm ẩn: tích phân từng phần"}

<!--en:fefa6f64-->
[Đồng nhất thức Hyvärinen (2005)]{.kicker}

<!--en:c7792de2-->
Khai triển bình phương trong $J_{\text{ESM}}(\boldsymbol{\theta})$ và tích phân từng phần số hạng chéo $-\int \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \cdot (\nabla\log p(\mathbf{x}))\,p(\mathbf{x})\,d\mathbf{x} = -\int \mathbf{s}_{\boldsymbol{\theta}} \cdot \nabla p\,d\mathbf{x}$ giúp chuyển đạo hàm khỏi mật độ dữ liệu chưa biết $p$ sang mạng $\mathbf{s}_{\boldsymbol{\theta}}$:

<!--en:9d533eba-->
- **Cơ chế hình học:** Cực tiểu hóa $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) < 0$ tạo ra **hố thu** hướng vào trong ($\nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}$ âm) tại các mẫu dữ liệu quan sát, trong khi số hạng phạt bậc hai $\frac{1}{2}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2$ ngăn hố thu dốc ra vô hạn.

<!--en:6c9350e5-->
- **Nút thắt tính toán:** Tính độ phân kỳ $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \operatorname{tr}(\partial\mathbf{s}_{\boldsymbol{\theta}}/\partial\mathbf{x})$ đòi hỏi $d$ lượt truyền ngược cho mỗi mẫu huấn luyện (hàng triệu lượt truyền trên mỗi bức ảnh).

<!--en:8770c1e8-->
::: {.slide title="Kiểm chứng khớp hàm điểm ẩn trên phân phối Gauss 1D"}

<!--en:a7f9a231-->
[Kiểm tra cơ bản]{.kicker}

<!--en:702bf32a-->
Với dữ liệu $x \sim \mathcal{N}(0, v)$ và mô hình hàm điểm tuyến tính $s_w(x) = -x/w$, hàm mục tiêu ẩn là $J(w) = \mathbb{E}[\frac{1}{2}s_w^2 + s_w'] = \frac{v}{2w^2} - \frac{1}{w}$, có đạo hàm $-\frac{v}{w^3} + \frac{1}{w^2} = 0$ khôi phục đúng $w = v$ thuần túy từ mẫu:

<!--en:d5c3d4c9-->
::: {.slide title="Bổ đề hồi quy: bình phương tối thiểu khớp E[Y | X]"}

<!--en:509d03bc-->
[Đồng nhất thức nền tảng]{.kicker}

<!--en:08c77b39-->
Với mọi cặp biến ngẫu nhiên $(X, Y)$ có kỳ vọng có điều kiện $\mathbf{m}(X) = \mathbb{E}[Y \mid X]$, quy tắc kỳ vọng lặp làm triệt tiêu số hạng chéo:

<!--en:b989c76b-->
- **Hệ quả không cần tính vết:** Hồi quy $\mathbf{v}(X)$ lên mục tiêu nhiễu theo từng mẫu $Y$ có **cùng gradient và cùng điểm cực tiểu** với hồi quy lên kỳ vọng có điều kiện khó tính $\mathbf{m}(X) = \mathbb{E}[Y \mid X]$.

<!--en:1798ab3b-->
::: {.slide title="Khớp hàm điểm qua khử nhiễu và định lý Vincent"}

<!--en:8efde7a9-->
[Học hàm điểm không cần vết]{.kicker}

<!--en:757be9c9-->
Làm nhiễu mỗi mẫu sạch $\mathbf{x} \sim p$ bằng nhiễu Gauss thang độ $\sigma$: $\tilde{\mathbf{x}} = \mathbf{x} + \sigma\boldsymbol{\epsilon}$ ($\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$), sao cho $p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) = \mathcal{N}(\tilde{\mathbf{x}}; \mathbf{x}, \sigma^2\mathbf{I})$. Dù hàm điểm biên $\nabla\log p_\sigma(\tilde{\mathbf{x}})$ chưa biết, **hàm điểm có điều kiện** lại có dạng đóng cho mọi cặp huấn luyện:

<!--en:48df4255-->
- **Đồng nhất thức Vincent (hàm điểm biên = trung bình hậu nghiệm của hàm điểm có điều kiện):** Theo quy tắc Bayes,
  $$\mathbb{E}\!\left[\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) \,\middle|\, \tilde{\mathbf{x}}\right] = \int \frac{\nabla_{\tilde{\mathbf{x}}}p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})}{p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})}\frac{p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})p(\mathbf{x})}{p_\sigma(\tilde{\mathbf{x}})}\,d\mathbf{x} = \frac{\nabla_{\tilde{\mathbf{x}}}\int p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})p(\mathbf{x})\,d\mathbf{x}}{p_\sigma(\tilde{\mathbf{x}})} = \nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}})$$

<!--en:cfabf417-->
- **Định lý (Vincent, 2011):** Theo bổ đề hồi quy, hàm mất mát **khớp hàm điểm qua khử nhiễu (DSM)**
  $$J_{\text{DSM}}(\boldsymbol{\theta}) = \frac{1}{2}\mathbb{E}_{\mathbf{x}, \boldsymbol{\epsilon}}\!\left[\left\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x} + \sigma\boldsymbol{\epsilon}) + \frac{\boldsymbol{\epsilon}}{\sigma}\right\|^2\right] = \frac{1}{2}\mathbb{E}_{\tilde{\mathbf{x}} \sim p_\sigma}\!\left[\left\|\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) - \nabla\log p_\sigma(\tilde{\mathbf{x}})\right\|^2\right] + C$$
  học trực tiếp $\nabla\log p_\sigma$ bằng bình phương tối thiểu thông thường mà **không cần tính vết Jacobi nào**.

<!--en:8dac1ee7-->
::: {.slide title="Công thức Tweedie và mức sàn mất mát DSM khác không"}

<!--en:45f2af35-->
[Khử nhiễu tối ưu]{.kicker}

<!--en:667f5262-->
Biến đổi lại đồng nhất thức Vincent $\nabla\log p_\sigma(\tilde{\mathbf{x}}) = \mathbb{E}\!\left[\frac{\mathbf{x} - \tilde{\mathbf{x}}}{\sigma^2} \,\middle|\, \tilde{\mathbf{x}}\right]$ cho ta **công thức Tweedie** cho ước lượng điểm sạch MMSE $\hat{\mathbf{x}}_0(\tilde{\mathbf{x}}) = \mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}]$:

<!--en:e817eb86-->
- **Công thức Tweedie:**
  $$\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2\,\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}})$$

<!--en:29737b0b-->
- **Dự đoán nhiễu ($\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$):** Tham số hóa $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}})/\sigma$ biến bài toán khớp hàm điểm thành dự đoán chính lượng nhiễu $\boldsymbol{\epsilon}$ đã cộng vào.

<!--en:868b1f4c-->
- **Mức sàn mất mát DSM bất khả quy ($2J_{\text{DSM}}^\star$):** Thay $\mathbf{v} = \mathbf{0}$ vào bổ đề hồi quy cho ta:
  $$\mathbb{E}\!\left[\left\|-\frac{\boldsymbol{\epsilon}}{\sigma} - \nabla\log p_\sigma(\tilde{\mathbf{x}})\right\|^2\right] = \frac{d}{\sigma^2} - \mathbb{E}_{p_\sigma}\|\nabla\log p_\sigma\|^2$$

<!--en:5b022c88-->
::: {.slide title="Kiểm chứng mức sàn DSM và cận độ cong"}

<!--en:66fbf18e-->
[Kiểm tra Gauss và độ cong]{.kicker}

<!--en:d264d32b-->
Với dữ liệu Gauss $x \sim \mathcal{N}(0, v)$ tại $v = 1$ và nhiễu $\sigma = 0.5$, phân phối biên có nhiễu là $p_\sigma = \mathcal{N}(0, 1.25)$, bộ khử nhiễu tối ưu Tweedie co điểm nhiễu thành $\frac{v}{v+\sigma^2}\tilde{x} = 0.8\,\tilde{x}$, và mức sàn MSE bất khả quy bằng $\frac{1}{\sigma^2} - \frac{1}{v+\sigma^2} = 4 - 0.8 = 3.2 > 0$:

<!--en:b2e6ec1f-->
**Cận độ cong của mọi mật độ đã làm nhiễu:** Đạo hàm công thức Tweedie thêm một lần nữa theo $\tilde{\mathbf{x}}$ chứng minh được:
$$\nabla^2\log p_\sigma(\tilde{\mathbf{x}}) = -\frac{\mathbf{I}}{\sigma^2} + \frac{1}{\sigma^4}\operatorname{Cov}[\mathbf{x} \mid \tilde{\mathbf{x}}] \quad \Longrightarrow \quad -\nabla^2\log p_\sigma(\tilde{\mathbf{x}}) \preceq \frac{1}{\sigma^2}\mathbf{I}$$
Không một đỉnh nào của mật độ đã làm mờ ở thang $\sigma$ có thể cong gắt hơn hạt nhân Gauss $\mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I})$ đã làm mờ nó.

<!--en:952b36b0-->
::: {.slide title="Khớp hàm điểm hai đỉnh cong bằng bình phương tối thiểu"}

<!--en:e18bfdaf-->
[Thí nghiệm hỗn hợp 1D]{.kicker}

<!--en:52594469-->
Trên $4{,}096$ mẫu rút từ $p = \frac{1}{2}\mathcal{N}(-2, 0.5^2) + \frac{1}{2}\mathcal{N}(2, 0.5^2)$, mỗi mẫu làm nhiễu bốn lần tại $\sigma = 0.5$ ($16{,}384$ cặp), khớp 17 hàm cơ sở cố định bằng `np.linalg.lstsq` với mục tiêu $y = -\epsilon/\sigma$ khôi phục sát hàm điểm chính xác $4\tanh(4\tilde{x}) - 2\tilde{x}$:

<!--en:9eb9eec6-->
::: {.slide title="Khớp hàm điểm hai đỉnh cong bằng bình phương tối thiểu (tiếp)"}

<!--en:e18bfdaf-2-->
[Thí nghiệm hỗn hợp 1D]{.kicker}

<!--en:61a64320-->
Mặc dù đám mây mục tiêu $-\epsilon/\sigma$ phân tán theo chiều dọc với phương sai $\approx 2.11$ (mức sàn quần thể), trung bình có điều kiện của nó chính là đường cong hàm điểm thực, và nghiệm bình phương tối thiểu đạt rủi ro dư chỉ $0.01$.

<!--en:1cbd73c5-->
::: {.slide title="Rủi ro ngoại suy ở vùng không có cặp huấn luyện"}

<!--en:ea196aad-->
[Phương sai ngoài miền giá]{.kicker}

<!--en:45131209-->
Lặp lại phép khớp bình phương tối thiểu qua 20 lần sinh độc lập dữ liệu và nhiễu bộc lộ một hạn chế căn bản của khớp hàm điểm một mức nhiễu:

<!--en:90684651-->
- **Chính xác bên trong miền có dữ liệu ($x = 1$):** Nơi các cặp nhiễu dồi dào, cả 20 đường khớp đều nằm gọn trong khoảng $\pm 0.2$ quanh giá trị đúng $+2.0$.

<!--en:4aabbecc-->
- **Tùy tiện ở vùng đuôi xa ($x = 8$):** Vì không có cặp huấn luyện nào rơi quá $|\tilde{x}| \approx 5$, hàm mất mát hồi quy hoàn toàn không kiểm soát được vùng $x = 8$ – hàm điểm khớp được dao động hàng chục đơn vị và thậm chí đổi dấu (trỏ *ra xa* khỏi dữ liệu).

<!--en:0eb40958-->
::: {.slide title="Lấy mẫu chỉ với một hàm điểm: động lực học Langevin"}

<!--en:3d8de7e6-->
[MCMC qua hàm điểm]{.kicker}

<!--en:b9dd1749-->
Khi biết trường hàm điểm $\nabla\log p(\mathbf{x})$ tại một mức nhiễu, **động lực học Langevin** leo lên dốc logarit mật độ đồng thời bơm nhiễu Brown đơn vị để ngăn sụp đổ vào một đỉnh duy nhất:

<!--en:343e4161-->
- **Mệnh đề ($p$ là phân phối dừng):** Thay độ trôi $\mathbf{b} = \frac{1}{2}\nabla\log p$, hệ số khuếch tán đơn vị $g = 1$ và $q_t = p$ vào phương trình Fokker–Planck cho ta:
  $$\partial_t q_t = -\nabla \cdot \left(\frac{1}{2}p\,\nabla\log p\right) + \frac{1}{2}\Delta p = -\frac{1}{2}\nabla\cdot(\nabla p) + \frac{1}{2}\Delta p = 0$$

<!--en:9989a89b-->
- **Độ chệch phương sai do kích thước bước:** Trên $p = \mathcal{N}(0, v)$, công thức truy hồi rời rạc $x_{k+1} = (1 - \frac{h}{2v})x_k + \sqrt{h}\xi_k$ có phương sai dừng $V = \frac{v}{1 - h/(4v)} \approx v + \frac{h}{4}$, ước lượng dư phương sai thực một lượng $O(h)$.

<!--en:77ddc27c-->
::: {.slide title="Vì sao Langevin một mức nhiễu thất bại trên dữ liệu đa đỉnh"}

<!--en:7ea3c2a9-->
[Nút thắt trộn giữa các đỉnh]{.kicker}

<!--en:60f90a36-->
Điều gì xảy ra khi chạy $10{,}000$ chuỗi Langevin qua $2{,}000$ bước ($h = 0.01$) dùng **hàm điểm chính xác** của hỗn hợp lệch $p = 0.8\,\mathcal{N}(-2, 0.5^2) + 0.2\,\mathcal{N}(2, 0.5^2)$?

<!--en:095426d4-->
- **Bị bẫy theo hàm mũ bởi thung lũng:** Muốn vượt qua thung lũng mật độ thấp quanh $x = 0$ ngược lực kéo hồi phục phải có một chuỗi cú hích nhiễu hiếm gặp theo cấp số mũ (tỷ lệ thoát khỏi đỉnh nặng chỉ $0.5\%$, khỏi đỉnh nhẹ là $2$–$2.5\%$; thời gian hồi phục trộn cần $\sim 67{,}000$ bước).

<!--en:8f6c5281-->
- **Sai lệch tỷ trọng các đỉnh ($0.48$ so với $0.20$):** Các chuỗi khởi tạo từ phân phối đối xứng $\mathcal{N}(0, 3^2)$ chỉ trượt xuống đỉnh gần nhất rồi mắc kẹt luôn ở đó, giữ nguyên tỷ lệ $50/50$ lúc khởi tạo thay vì trọng số dữ liệu thực $80/20$.

<!--en:5f9ddf53-->
::: {.slide title="Nhiễu đa thang độ khắc phục cả ba thất bại như thế nào"}

<!--en:2cbc2217-->
[Khớp hàm điểm có điều kiện theo nhiễu]{.kicker}

<!--en:7248639d-->
Huấn luyện một mạng hàm điểm duy nhất phụ thuộc thời gian $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$ trên toàn bộ dải liên tục các mức nhiễu Gauss $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol{\epsilon}$ chữa dứt điểm cả ba khuyết tật của khớp hàm điểm một mức:

<!--en:5b61374d-->
1. **Không còn vùng trống ở mức nhiễu cao:** Khi $\sigma_t$ lớn, mật độ nhiễu phủ kín toàn bộ không gian nơi bộ lấy mẫu khởi hành.

<!--en:77f5f2bb-->
2. **Xóa bỏ rào cản thung lũng ($\sigma \ge 1.94$):** Ngay khi phương sai thành phần $0.25 + \sigma^2 \ge \mu^2 = 4$, thung lũng hai đỉnh biến mất thành một đường cong hình chuông đơn đỉnh duy nhất.

<!--en:65af7374-->
3. **Đúng tỷ trọng giữa các đỉnh:** Khi nhiễu giảm dần trong quá trình lấy mẫu ngược, đường phân thủy của hàm điểm ở mức $\sigma_t$ trung gian phân bổ các hạt theo đúng tỷ lệ trọng số hỗn hợp $(0.8, 0.2)$.

<!--en:295c4ca9-->
::: {.slide title="Hàm mất mát DSM có điều kiện theo nhiễu và trọng số các mức"}

<!--en:c73ccb7c-->
[Huấn luyện trên mọi mức nhiễu]{.kicker}

<!--en:d6533f4c-->
Lấy trung bình hàm mất mát DSM qua các mức nhiễu $t \sim \mathcal{U}[\varepsilon, T]$ với lịch trọng số $w(t) > 0$:

<!--en:9c6ed8c2-->
- **Ba lịch trọng số:** Không trọng số $w(t) = 1$ làm mức sàn bùng nổ theo $d/\sigma_t^2$; **DDPM đơn giản** $w(t) = \sigma_t^2$ cân bằng mức sàn về $d = O(1)$ ở mọi mức ($\tfrac12\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}\|^2$); **Trọng số hợp lý** $w(t) = g(t)^2$ chặn trên phân kỳ KL của SDE ngược.

<!--en:5795d9e0-->
::: {.slide title="DDPM là SDE bảo toàn phương sai trong thời gian rời rạc"}

<!--en:94d4e0b3-->
[Kết nối rời rạc và liên tục]{.kicker}

<!--en:f1fb2243-->
**Mô hình xác suất khuếch tán khử nhiễu (DDPM)** chạy chuỗi Markov $N = 1000$ bước với lịch $\beta_1, \ldots, \beta_N \in [10^{-4}, 0.02]$:

<!--en:00a0dbb3-->
- **Bước chuyển VP-SDE chính xác:** Mỗi bước DDPM là một phép chuyển tiếp *chính xác* của VP-SDE $d\mathbf{X} = -\frac{1}{2}\beta(s)\mathbf{X}\,ds + \sqrt{\beta(s)}\,d\mathbf{W}$ trên khoảng thời gian có $\int \beta(s)\,ds = -\log(1 - \beta_t) \approx \beta_t$.

<!--en:deeeb2d8-->
- **Nhảy thẳng tới mọi mức nhiễu chỉ trong một lần rút:** Khi huấn luyện không bao giờ phải mô phỏng chuỗi 1000 bước – ta lấy mẫu trực tiếp $\mathbf{x}_t$ từ $\mathbf{x}_0$ trong thời gian $O(1)$ khi tỷ số nhiễu trên tín hiệu $\bar{\sigma}_t = \sqrt{(1-\bar{\alpha}_t)/\bar{\alpha}_t}$ tăng từ $0.01$ lên $157$.

<!--en:423f39bb-->
::: {.slide title="Hàm mất mát đơn giản của DDPM và bộ lấy mẫu tổ tiên SDE ngược"}

<!--en:14d08712-->
[Dự đoán nhiễu và lấy mẫu]{.kicker}

<!--en:015aed61-->
Tham số hóa mô hình hàm điểm qua mạng dự đoán nhiễu $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) / \sigma_t$ ($\sigma_t = \sqrt{1 - \bar{\alpha}_t}$) thống nhất trọn vẹn quá trình huấn luyện và lấy mẫu của DDPM với SDE dựa trên hàm điểm:

<!--en:49ce4262-->
- **Hàm mất mát "dự đoán nhiễu" của DDPM:** Thay $\mathbf{s}_{\boldsymbol{\theta}} = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}/\sigma_t$ vào mất mát DSM có điều kiện theo nhiễu với trọng số $w(t) = \sigma_t^2 = 1 - \bar{\alpha}_t$ giúp triệt tiêu thừa số $1/\sigma_t^2$:
  $$\frac{1}{2}\sigma_t^2\left\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) + \frac{\boldsymbol{\epsilon}}{\sigma_t}\right\|^2 = \frac{1}{2}\left\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)\right\|^2$$

<!--en:4b3d0aff-->
- **Lấy mẫu tổ tiên như Euler–Maruyama ngược:** Đi lùi từ $t = N$ về $1$ theo công thức
  $$\mathbf{x}_{t-1} = \frac{\mathbf{x}_t + \beta_t\,\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)}{\sqrt{1 - \beta_t}} + \sqrt{\beta_t}\,\boldsymbol{\xi}_t \approx \mathbf{x}_t + \left(\frac{1}{2}\beta_t\mathbf{x}_t + \beta_t\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)\right) + \sqrt{\beta_t}\,\boldsymbol{\xi}_t$$
  khớp tới bậc nhất theo $\beta_t$ với phép rời rạc hóa Euler–Maruyama của VP-SDE ngược Anderson ($1{,}000$ lần chạy mạng cho mỗi mẫu sinh ra).

<!--en:59523ac5-->
::: {.slide title="DDIM: lấy mẫu tất định nhanh dưới dạng Euler tiến"}

<!--en:cf502968-->
[Nhảy cóc qua các mức nhờ PF-ODE]{.kicker}

<!--en:1466e929-->
**DDIM** dự đoán điểm sạch $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}_{\boldsymbol{\theta}})/\sqrt{\bar{\alpha}_t}$ rồi nhảy thẳng về mức sớm hơn $t' < t$. Trong hệ tọa độ đổi thang $\bar{\mathbf{x}}_t = \mathbf{x}_t/\sqrt{\bar{\alpha}_t}$ và $\bar{\sigma}_t = \sqrt{(1-\bar{\alpha}_t)/\bar{\alpha}_t}$:

<!--en:9e12dd92-->
- **Đúng một bước Euler tiến:** DDIM chính là Euler tiến bậc 1 trên ODE dòng xác suất VP $\frac{d\bar{\mathbf{x}}}{d\bar{\sigma}} = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$, cho phép lấy mẫu tất định chỉ với 20–50 sải bước.

<!--en:822e4d54-->
::: {.slide title="Sai số sải bước DDIM: khối điểm so với độ co trên dữ liệu Gauss"}

<!--en:802972f9-->
[Phân tích sai số cụt của DDIM]{.kicker}

<!--en:6f61b8af-->
Vì DDIM là bộ giải Euler bậc nhất theo đồng hồ $\bar{\sigma}$, sai số trên mỗi sải bước phụ thuộc vào mức độ uốn cong của $\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$ dọc theo quỹ đạo dòng xác suất:

<!--en:ae187f07-->
- **Chính xác tuyệt đối trên phân phối khối điểm đơn:** Khi $p_0 = \delta_{\mathbf{x}_0}$, $\hat{\boldsymbol{\epsilon}} = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar{\sigma}$ giữ giá trị hằng dọc theo tia nghiệm thực, nên **một sải bước DDIM dài tùy ý vẫn hoàn toàn chính xác**.

<!--en:3f9af5c2-->
- **Co biên độ trên dữ liệu $\mathcal{N}(\mathbf{0}, \mathbf{I})$:** Dòng chính xác là ánh xạ đồng nhất, nhưng việc giữ cố định $\hat{\boldsymbol{\epsilon}} = \sqrt{1-\bar{\alpha}_t}\mathbf{x}_t$ suốt một sải bước làm co mọi mẫu đi một hệ số:
  $$\sqrt{\bar{\alpha}_t\bar{\alpha}_{t'}} + \sqrt{(1-\bar{\alpha}_t)(1-\bar{\alpha}_{t'})} = \cos(\phi_t - \phi_{t'}) < 1$$
  với $\bar{\alpha}_t = \cos^2\phi_t$ (còn $0.832\times$ sau 10 sải bước, $0.964\times$ sau 50 sải bước).

<!--en:6af1bc06-->
::: {.slide title="Đo độ co sải bước và tốc độ hội tụ của DDIM"}

<!--en:60ed9f76-->
[10 so với 50 và 999 sải bước]{.kicker}

<!--en:18501b5f-->
So sánh 10, 50 và 999 (mỗi mức một bước) sải bước DDIM cách đều nhau dùng dự đoán nhiễu chính xác $\hat{\epsilon} = -\sqrt{1-\bar{\alpha}_t}\nabla\log p_t$ trên dữ liệu $\mathcal{N}(0, 1)$ và trên hỗn hợp hai đỉnh đã chuẩn hóa:

<!--en:0a53831d-->
- **Hội tụ Euler bậc nhất:** Tăng từ $10$ lên $50$ sải bước (bước mịn gấp $5\times$) giúp giảm sai số co Gauss đi $4.7\times$ ($1 - 0.832 = 0.168 \to 1 - 0.964 = 0.036$) và giảm độ lệch điểm cuối trên hỗn hợp từ khoảng $0.08$ xuống khoảng $0.015$.

<!--en:a6df0def-->
::: {.slide title="DDIM trên hàm điểm bình phương tối thiểu khôi phục đúng trọng số hai đỉnh"}

<!--en:89b09f02-->
[Học đa mức đầu-cuối]{.kicker}

<!--en:f2e9fb3a-->
Khớp mô hình tuyến tính 17 đặc trưng bằng bình phương tối thiểu có điều chuẩn tại từng mức trong $50$ mức nhiễu mà bộ lấy mẫu DDIM 50 sải bước đi qua trên hỗn hợp lệch $0.8 / 0.2$:

<!--en:d7086db5-->
**Hồi quy đa mức giải quyết trọn vẹn bài toán trọng số các đỉnh:** Ở nơi Langevin một mức dùng hàm điểm *chính xác* từng bỏ lại $48\%$ số mẫu trong đỉnh nhẹ, DDIM 50 sải bước chạy trên các hàm điểm *khớp bình phương tối thiểu* khôi phục đúng khối lượng $20\%$ của đỉnh nhẹ tới độ chính xác một hai phần trăm, đồng thời bám sát quỹ đạo DDIM dùng hàm điểm chính xác với khoảng cách KS chỉ vài phần trăm.

<!--en:0f3c9b85-->
::: {.slide title="Dẫn hướng dùng bộ phân loại và không cần bộ phân loại qua quy tắc Bayes"}

<!--en:a4a59926-->
[Lái mẫu có điều kiện]{.kicker}

<!--en:79cc1b91-->
Theo quy tắc Bayes, $\nabla\log p_t(y \mid \mathbf{x}) = \mathbf{s}_y - \mathbf{s}_\varnothing$. **Dẫn hướng không cần bộ phân loại (CFG)** khuếch đại hiệu số hướng lớp này lên theo hệ số dẫn hướng $\gamma \ge 1$:

<!--en:9aea8e3c-->
- **Phá vỡ cận độ cong ($\gamma > 1$):** Khi $\gamma$ đủ lớn, $-\nabla^2\log\tilde{p}_t$ vượt quá cận phổ quát $1/\sigma_t^2$ của mọi mật độ nhiễu thực thụ, làm nhọn và đẩy lệch đỉnh cuối ra phía ngoài.

<!--en:3d9a63eb-->
::: {.slide title="Đo độ dịch chuyển đỉnh dưới hệ số dẫn hướng lớn"}

<!--en:dd02b6e1-->
[Thí nghiệm dẫn hướng]{.kicker}

<!--en:29f62c69-->
Chạy chuỗi ngược tổ tiên 1000 bước hướng về đỉnh bên phải ($y = \mathcal{N}(+0.970, 0.243^2)$) qua các hệ số dẫn hướng $\gamma \in \{1, 3, 10\}$:

<!--en:dc29e42e-->
Tại $\gamma = 1$ (đúng quy tắc Bayes), chuỗi khôi phục chính xác trung bình lớp $0.970$ và độ lệch chuẩn $0.243$. Tại $\gamma = 3$ và $\gamma = 10$, phép ngoại suy tuyến tính đẩy các mẫu *ra xa* khỏi đỉnh đối diện bên trái, làm dịch kỳ vọng cuối ra phía ngoài tới $1.03$ và $1.08$.

<!--en:54fd97ba-->
::: {.slide title="Kiểm tra khái niệm: khớp hàm điểm, DDIM và dẫn hướng"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:00903f92-->
Hãy tự kiểm tra mức độ hiểu bài về khớp hàm điểm và các bộ lấy mẫu khuếch tán:

<!--en:8dfdd261-->
1. **Mất mát DSM khác không:** Bạn huấn luyện mạng hàm điểm dung lượng lớn trên dữ liệu $d = 100$ chiều tại mức nhiễu $\sigma = 0.1$, và thấy mất mát DSM $2J_{\text{DSM}}$ đi ngang quanh mốc $9{,}800$. Giá trị mất mát lớn như vậy có phải dấu hiệu dưới khớp không?

<!--en:c5957d32-->
2. **Bộ khử nhiễu Tweedie:** Cho một quan sát nhiễu $\tilde{\mathbf{x}}$ ở thang nhiễu $\sigma = 0.5$ mà tại đó hàm điểm học được có giá trị $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = (+4, -2)$, ước lượng MMSE $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ bằng bao nhiêu?

<!--en:3a916364-->
3. **Tổ hợp tuyến tính CFG:** Trong dẫn hướng không cần bộ phân loại với hệ số $\gamma = 7.5$, trọng số đặt lên hàm điểm có điều kiện $\mathbf{s}_y$ và hàm điểm không điều kiện $\mathbf{s}_\varnothing$ lần lượt bằng bao nhiêu?

<!--en:557b98b6-->
**Đáp án:**

<!--en:1b79ae84-->
1. **Không.** Theo bổ đề hồi quy, mức sàn rủi ro Bayes bất khả quy bằng $\frac{d}{\sigma^2} - \mathbb{E}\|\nabla\log p_\sigma\|^2 = \frac{100}{0.01} - \mathbb{E}\|\nabla\log p_\sigma\|^2 = 10{,}000 - \mathbb{E}\|\nabla\log p_\sigma\|^2$. Mức mất mát $9{,}800$ hoàn toàn có thể đã là nghiệm khớp tối ưu toàn cục.

<!--en:e7974a6b-->
2. Theo công thức Tweedie, $\hat{\mathbf{x}}_0 = \tilde{\mathbf{x}} + \sigma^2 \mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = \tilde{\mathbf{x}} + 0.25\,(4, -2) = \tilde{\mathbf{x}} + (1, -0.5)$.

<!--en:dee76533-->
3. $\tilde{\mathbf{s}} = (1 - \gamma)\mathbf{s}_\varnothing + \gamma\mathbf{s}_y = -6.5\,\mathbf{s}_\varnothing + 7.5\,\mathbf{s}_y$ (ngoại suy tuyến tính vượt quá $\mathbf{s}_y$ ra xa khỏi $\mathbf{s}_\varnothing$).

<!--en:0e956392-->
::: {.slide title="Tóm tắt: khớp hàm điểm và các bộ lấy mẫu khuếch tán"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:ac413e33-->
| Phương pháp / định lý | Công thức toán học | Vai trò và đặc điểm thực tế |

<!--en:274f0faa-->
| **Đồng nhất thức Hyvärinen (ISM)** | $\mathbb{E}_p\big[\frac{1}{2}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2 + \nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}\big] + C$ | Khử $\nabla\log p$ chưa biết, nhưng tốn $O(d)$ lượt truyền ngược để tính $\nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}$ |

<!--en:a38de083-->
| **Định lý Vincent (DSM)** | $\frac{1}{2}\mathbb{E}_{\mathbf{x}_0, \boldsymbol{\epsilon}}\big\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) + \boldsymbol{\epsilon}/\sigma_t\big\|^2$ | Hồi quy không cần vết lên $-\boldsymbol{\epsilon}/\sigma_t$; mức sàn tối ưu là $\frac{d}{\sigma_t^2} - \mathbb{E}\|\nabla\log p_t\|^2$ |

<!--en:8979db5a-->
| **Công thức Tweedie** | $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2\nabla\log p_\sigma(\tilde{\mathbf{x}})$ | Chuyển mọi bộ dự đoán hàm điểm hoặc nhiễu thành bộ khử nhiễu điểm sạch MMSE |

<!--en:f5b8f8ac-->
| **Quá trình thuận và mất mát DDPM** | $\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}$, $w(t) = \sigma_t^2$ | Bước chuyển VP-SDE rời rạc chính xác; trọng số $\sigma_t^2$ triệt tiêu mức sàn $1/\sigma_t^2$ |

<!--en:47d4fb7d-->
| **Sải bước tất định DDIM** | $\bar{\mathbf{x}}_{t'} = \bar{\mathbf{x}}_t + (\bar{\sigma}_{t'} - \bar{\sigma}_t)\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$ | Euler tiến trên ODE dòng xác suất VP trong hệ tọa độ $(\bar{\sigma}, \bar{\mathbf{x}})$ |

<!--en:31944f5b-->
| **Dẫn hướng không cần bộ phân loại** | $\tilde{\mathbf{s}} = (1 - \gamma)\mathbf{s}_\varnothing + \gamma\mathbf{s}_y$ | Khuếch đại hướng lớp qua quy tắc Bayes; $\gamma > 1$ phá vỡ cận độ cong $1/\sigma_t^2$ |
