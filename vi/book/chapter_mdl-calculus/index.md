<!--en:9cff79a7-->
# Giải tích và vi phân tự động

<!--en:dd6404e4-->
Xuyên suốt cuốn sách này, việc huấn luyện một mạng nơ-ron luôn tuân theo cùng một nhịp điệu: tính giá trị mất mát, yêu cầu framework tính gradient của nó, rồi dịch nhẹ mỗi trọng số một bước nhỏ xuống dốc. Chúng ta đã dựa vào vòng lặp ấy mà chưa dừng lại để đặt hai câu hỏi tự nhiên về cách nó vận hành. Thứ nhất, giả sử một lượt huấn luyện bỗng phân kỳ sau khi ta nhân đôi tốc độ học. Bản thân gradient vẫn đúng, nhưng bước nhảy đã đưa ta vượt quá lân cận nhỏ nơi độ dốc cục bộ dự đoán đáng tin cậy hàm mất mát. Xấp xỉ tuyến tính đó có thể tin cậy được bao xa? Thứ hai, hãy để ý xem gradient rẻ đến mức đáng kinh ngạc như thế nào. Ước lượng từng độ dốc bằng cách làm nhiễu lần lượt một trăm triệu trọng số sẽ đòi hỏi một trăm triệu lượt lan truyền xuôi, thế nhưng chỉ một lời gọi lan truyền ngược duy nhất đã trả về toàn bộ chúng với chi phí xấp xỉ vài lượt lan truyền xuôi. Điều đó khả thi bằng cách nào?

<!--en:5fec5b3b-->
Cả hai câu hỏi đều thuộc về giải tích, ngành học ra đời vào thế kỷ mười bảy khi Newton và Leibniz đặt vấn đề làm sao đo lường biến thiên liên tục và làm sao cộng gộp vô số mảnh nhỏ li ti. Hai công cụ của họ, đạo hàm và tích phân, hóa ra lại là phép toán ngược của nhau. Trong học sâu, đạo hàm cung cấp mô hình tuyến tính tốt nhất của mặt mất mát gần bộ trọng số hiện tại, và ngoài chính giá trị mất mát, đó là thông tin duy nhất mà bộ tối ưu hóa từng nhìn thấy. Tích phân xuất hiện ngay khi dữ liệu hoặc trọng số mang tính ngẫu nhiên: xác suất hay kỳ vọng mất mát là diện tích dưới một đường cong, và các phương pháp như gradient chính sách (:numref:`sec_policygradient`) phải lấy đạo hàm của tích phân đó theo chính phân phối mà chúng lấy mẫu.

<!--en:5fa04170-->
Ở phần trước của cuốn sách, chúng ta đã phát biểu các quy tắc lấy đạo hàm cơ bản (:numref:`sec_calculus`) và sử dụng vi phân tự động như một công cụ có sẵn (:numref:`sec_autograd`). Các chương chính không đòi hỏi gì thêm, nên chương phụ lục này là phần đọc tự chọn dành cho những độc giả muốn hiểu vì sao bộ máy ấy hoạt động và các đảm bảo của nó bắt nguồn từ đâu. Ba kết quả gánh vác phần lớn công việc: bổ đề giảm, giúp chuyển một cận của độ cong thành quy tắc cỡ bước an toàn được trích dẫn ở :numref:`sec_gd`; quy tắc dây chuyền viết dưới dạng tích các ma trận Jacobi, trở nên rẻ hơn hẳn khi nhân ngược từ hàm mất mát về trước để cho thuật toán lan truyền ngược (:numref:`sec_backprop`); và hai bộ ước lượng bổ trợ nhau cho gradient của kỳ vọng, đánh đổi giữa tính tổng quát và phương sai.

<!--en:5d924947-->
Chương này mở ra theo ba phần. Trước hết, chúng ta xây dựng xấp xỉ tuyến tính và xấp xỉ bậc hai của một hàm số, với một biến (:numref:`sec_mdl-single_variable_calculus`) rồi đến nhiều biến (:numref:`sec_mdl-multivariable_calculus`), nhằm chặn cỡ bước an toàn và phân biệt điểm cực tiểu với điểm yên ngựa. Tiếp theo, ta lần theo quy tắc dây chuyền từ tổng trên các đường đi trong đồ thị tính toán (:numref:`sec_mdl-chain-rule-graphs`) đến tích các ma trận Jacobi của từng tầng (:numref:`sec_mdl-matrix-calculus`), và cuối cùng đến các thuật toán tự động nhân chúng (:numref:`sec_mdl-matrix-calculus-autodiff`). Phần khép lại giới thiệu phép lấy tích phân (:numref:`sec_mdl-integral_calculus`) rồi kết hợp lấy mẫu với vi phân để ước lượng gradient của kỳ vọng (:numref:`sec_mdl-expectation-gradients`).

<!--en:7d2d7fbb-->
Nếu bạn đã quen thuộc với giải tích nhập môn, hãy thoải mái đọc lướt các trang khởi động mở đầu một số mục. Chương này lược bỏ giải tích vector vượt ra ngoài gradient (chẳng hạn toán tử phân kỳ và định lý Stokes) cũng như lý thuyết độ đo; về phương trình vi phân, hãy xem :numref:`chap_mdl-dynamics`.

<!--en:fe9487c3-->
Giải tích và vi phân tự động: từ mô hình cục bộ đến lan truyền ngược<br>**xấp xỉ Taylor · bổ đề giảm · gradient và ma trận Hesse · đồ thị tính toán · giải tích ma trận · vi phân tự động · gradient của kỳ vọng**

<!--en:e98fefaa-->
::: {.slide title="Hai câu hỏi cốt lõi đằng sau mỗi bước huấn luyện"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:138c191a-->
- **1. Độ dốc cục bộ đáng tin cậy đến đâu?** Gradient $\nabla\ell(\mathbf{w})$ là mô hình tuyến tính bậc nhất; tốc độ độ cong uốn hàm mất mát lệch khỏi mặt phẳng tiếp tuyến quyết định tốc độ học $\eta$ nào là an toàn.

<!--en:5a2f8c69-->
- **2. Vì sao gradient của $10^8$ trọng số lại rẻ đến vậy?** Làm nhiễu lần lượt $10^8$ trọng số sẽ mất khoảng ~12 ngày, trong khi một lượt lan truyền ngược trả về toàn bộ $10^8$ đạo hàm riêng chính xác chỉ trong ~30 ms.

<!--en:8b9709e9-->
::: {.slide title="Ba trụ cột nâng đỡ giải tích trong học sâu"}

<!--en:445a79e0-->
[Nguyên lý thống nhất]{.kicker}

<!--en:0896dab4-->
- **Trụ cột 1: bổ đề giảm (§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-multivariable_calculus}):** Phần dư Lagrange của khai triển Taylor chuyển cận độ cong $|f''| \le L$ thành khoảng cỡ bước an toàn $0 < \eta < 2/L$ ($\eta^\star = 1/L$).

<!--en:809fe1e1-->
- **Trụ cột 2: tích ma trận Jacobi chế độ ngược (§§{sec_mdl-chain-rule-graphs}–§{num:sec_mdl-matrix-calculus-autodiff}):** Kết hợp $((\mathbf{u}^\top\mathbf{J}_K)\mathbf{J}_{K-1})\cdots\mathbf{J}_1$ ngược từ đầu ra về trước giúp tính mọi gradient trong $O(1)$ lượt quét.

<!--en:3893726c-->
- **Trụ cột 3: lấy vi phân kỳ vọng (§§{sec_mdl-integral_calculus}–§{num:sec_mdl-expectation-gradients}):** Bộ ước lượng hàm điểm (REINFORCE) và tái tham số hóa theo đường đi đánh đổi giữa tính tổng quát và phương sai Monte Carlo.

<!--en:45784cea-->
::: {.slide title="Lộ trình (§{num:chap_mdl-calculus}): từ lát cắt một chiều đến lấy mẫu"}

<!--en:b514d0e1-->
[Tiến trình kiến trúc]{.kicker}

<!--en:e8b513fb-->
- **Phần I: mô hình cục bộ (§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-multivariable_calculus}):** Đa thức Taylor, phần dư Lagrange, bổ đề giảm, gradient $\nabla f \perp$ tập mức và ma trận Hesse đối xứng $\mathbf{H}_f$.

<!--en:acfcff02-->
- **Phần II: quy tắc dây chuyền và vi phân tự động (§§{sec_mdl-chain-rule-graphs}–§{num:sec_mdl-matrix-calculus-autodiff}):** Tổng theo đường đi trên DAG, phương pháp vi phân $df = \langle \nabla f, d\mathbf{X}\rangle$, số kép, băng ghi Wengert, đánh dấu trạng thái $2\sqrt{T}$, tích HVP và vi phân hàm ẩn.

<!--en:dafbee57-->
- **Phần III: tích phân và kỳ vọng (§§{sec_mdl-integral_calculus}–§{num:sec_mdl-expectation-gradients}):** Tổng Riemann, định lý cơ bản của giải tích, Fubini, $|\det\mathbf{J}_{\boldsymbol{\phi}}|$ trong dòng chuẩn hóa, quy tắc Leibniz, REINFORCE và gradient theo đường đi.

<!--en:742191d0-->
::: {.slide title="Bài toán chuẩn xuyên suốt làm điểm tựa cho từng mục"}

<!--en:a077b1cf-->
[Mạch sư phạm cụ thể]{.kicker}

<!--en:7f1efce0-->
- **Mô hình cục bộ và ma trận (§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-matrix-calculus}):** Hàm mất mát logistic $\ell(w) = \log(1+e^{-w})$ ($L = 1/4$), hàm log-sum-exp tại $(0, \log 2)$ ($\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$), đồ thị DAG số nguyên 4 đầu vào ($\bar{w} = 73{,}472$) và MLP ReLU 2-2-1.

<!--en:d70237ab-->
- **Vi phân tự động và giải tích ngẫu nhiên (§§{sec_mdl-matrix-calculus-autodiff}–§{num:sec_mdl-expectation-gradients}):** Bộ máy `Dual`/`Var` tự viết từ đầu ($802$ so với $80{,}200$ phép toán), tích phân Gauss tọa độ cực $\sqrt{2\pi}$ và phương sai của $\mathbb{E}[X^2]$ ($\sigma = 2.0$ so với $7.18$).

<!--en:c74ef8f3-->
::: {.slide title="Cách định hướng nội dung (§{num:chap_mdl-calculus})"}

<!--en:123f19cf-->
[Hướng dẫn học tập]{.kicker}

<!--en:8c69f975-->
- **Nếu bạn đã nắm giải tích nhập môn:** Hãy đọc lướt bảng đạo hàm ở §{sec_mdl-single_variable_calculus} cùng phần ôn tập tổng Riemann / nguyên hàm ở §{sec_mdl-integral_calculus}, rồi chuyển thẳng sang **định lý giá trị trung bình, phần dư Lagrange và bổ đề giảm** (§{sec_mdl-single_variable_calculus}) cùng **phép đổi biến trong $\mathbb{R}^n$** (§{sec_mdl-integral_calculus}).

<!--en:deb5217b-->
- **Thiết yếu cho lý thuyết và biến đổi học sâu:** Hãy nắm vững **phương pháp vi phân** $df = \langle \nabla f, d\mathbf{X}\rangle$ và quy tắc chuyển vế qua vết ở §{sec_mdl-matrix-calculus}: phương pháp này thay thế các bảng đạo hàm ma trận hàng trăm dòng và ngăn ngừa lỗi chuyển vị ngầm trên ma trận vuông.

<!--en:8f5ffabd-->
- **Thiết yếu cho hệ thống và học máy hiện đại:** Hãy nghiên cứu **§{sec_mdl-matrix-calculus-autodiff} (vi phân tự động)** để hiểu vì sao chế độ ngược chỉ tốn xấp xỉ ~3 lượt lan truyền xuôi, cách đánh dấu trạng thái kích hoạt thu gọn bộ nhớ từ $O(T)$ xuống $2\sqrt{T}$, cách kết hợp xuôi-trên-ngược tính $\mathbf{H}\mathbf{v}$ mà không cần ma trận Hesse 4 TB, và **§{sec_mdl-expectation-gradients}** về phương sai gradient Monte Carlo.

<!--en:e680ad79-->
**Tiếp theo (§{sec_mdl-single_variable_calculus} giải tích một biến):** Cách đạo hàm bậc nhất và bậc hai xây dựng mô hình tuyến tính và bậc hai cục bộ, chặn sai số xấp xỉ và chứng nhận cỡ bước an toàn cho hạ gradient.
