<!--en:5a7d784a-->
# Đại số tuyến tính

<!--en:0c6eb0f1-->
Mọi mạng nơ-ron trong cuốn sách này đều được lắp ghép từ các tích ma trận: một tầng tuyến tính nhân đầu vào với ma trận trọng số, cơ chế chú ý nhân các truy vấn với các khóa, còn mạng hồi tiếp nhân trạng thái ẩn với cùng một ma trận ở mỗi bước. Ở :numref:`sec_linear-algebra`, ta đã tính các tích này mà chưa đặt câu hỏi một ma trận thực chất *làm gì* đối với các vector mà nó tác động lên. Chương tự chọn này đi sâu vào câu hỏi hình học đó kèm đầy đủ chứng minh; không phần nào trong mạch chính của sách phụ thuộc vào chương này, nhưng việc nhìn thấy hình học đứng sau các tích ma trận sẽ thay đổi cách bạn đọc hiểu hầu như mọi mô hình trong sách.

<!--en:11da4ad8-->
Hãy xét một ảnh Fashion-MNIST gồm 784 điểm ảnh được ánh xạ sang 256 đặc trưng. Hai bức ảnh giống nhau đến mức nào, tầng đó loại bỏ bao nhiêu thông tin, và chuyện gì sẽ xảy ra nếu ta áp dụng liên tiếp cùng một ánh xạ tuyến tính năm mươi lần? Vì không thể vẽ hình trong không gian 784 chiều, câu trả lời phải đến từ công cụ đại số giúp đưa hình học phẳng sang bất kỳ số chiều nào.

<!--en:cde83739-->
Một ma trận phức tạp sẽ trở nên trong suốt ngay khi được quan sát dọc theo đúng các hướng tự nhiên của nó. Khoảng năm 1810, Gauss đã khớp quỹ đạo của tiểu hành tinh Pallas trên số quan sát nhiều hơn số ẩn bằng phương pháp bình phương tối thiểu, bài toán mà mục đầu tiên của chương sẽ giải quyết và mục cuối cùng sẽ quay lại. Trên hệ trục trực chuẩn, độ dài và góc thu gọn về tích vô hướng; dọc theo các vector riêng, một ma trận vuông chỉ co giãn từng hướng theo một vô hướng duy nhất; và trong một cặp cơ sở suy biến, *bất kỳ* ma trận nào cũng phân rã thành các phép kéo giãn độc lập. Những ý tưởng này giải thích vì sao cơ chế chú ý chia điểm số cho $\sqrt{d}$ (:numref:`sec_attention-scoring-functions`), khi nào gradient hồi tiếp bùng nổ (:numref:`sec_bptt`) và một bộ thích nghi hạng thấp có thể biểu diễn được những gì.

<!--en:f7f9125b-->
Chương này triển khai qua hai chặng. Trước hết, ta tác động một ma trận đúng một lần: :numref:`sec_mdl-geometry-linear-algebraic-ops` mở rộng khái niệm độ dài, góc và phép chiếu trực giao (tìm điểm gần nhất trong một không gian con), trong khi :numref:`sec_mdl-linear-maps` theo dõi những hướng nào bị ép về không và khi nào một ánh xạ khả nghịch. Tiếp theo, ta chọn hệ tọa độ được thiết kế riêng cho ma trận: vector riêng cùng định lý phổ cho ma trận đối xứng (:numref:`sec_mdl-eigendecompositions`), hành vi phi chuẩn tắc mà riêng các trị riêng bỏ sót (:numref:`sec_mdl-spectra-in-practice`), và các vector suy biến cùng phép cắt cụt hạng thấp tối ưu cho ma trận có kích thước bất kỳ (:numref:`sec_mdl-svd-low-rank`). Hai ma trận nhỏ đóng vai trò phép thử xuyên suốt chương: $\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ có các trị riêng phức, và ma trận trượt ngang $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ có các vector riêng không sinh đủ mặt phẳng.

<!--en:3796f690-->
Trong lần đọc đầu tiên, bạn có thể đọc lướt phần định thức $n$ chiều cùng các thảo luận về đĩa Gershgorin, PageRank và giả phổ ở :numref:`sec_mdl-spectra-in-practice`. Các bộ giải trị riêng bằng phương pháp số và bộ giải hệ tuyến tính được tổng quan ở :numref:`sec_mdl-linear-algebra-further-reading`.

<!--en:21595c10-->
Đại số tuyến tính: hình học, phổ và cấu trúc hạng thấp<br>**phép chiếu · ánh xạ tuyến tính · phân rã trị riêng · tính ổn định phổ · phân tích giá trị suy biến**

<!--en:8e674e67-->
::: {.slide title="Vì sao học sâu cần đại số tuyến tính hình học"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:499aa373-->
- **Vượt lên trên phép nhân cơ học:** Nhìn $\mathbf{X}\mathbf{W}$ dưới góc độ hình học giúp thấy rõ một tầng bảo toàn, triệt tiêu hay khuếch đại những gì trong $\mathbb{R}^d$.

<!--en:fe24de8c-->
- **Trực giác nhiều chiều:** Tích vô hướng đưa độ dài, góc và hình chiếu trực giao sang ảnh 784 điểm ảnh hay các vector embedding 4096 chiều.

<!--en:b186d65d-->
- **Chọn hệ trục tự nhiên:** Một ma trận trở nên trong suốt dọc theo các cơ sở không gian con trực chuẩn, các vector riêng hoặc các vector suy biến.

<!--en:e9eba208-->
::: {.slide title="Lộ trình hai chặng: từ ánh xạ đơn lẻ đến hệ trục tự nhiên"}

<!--en:ddfd1d8f-->
[Cấu trúc chương]{.kicker}

<!--en:a8f4aa03-->
- **Chặng 1: hệ tọa độ chuẩn (§§{sec_mdl-geometry-linear-algebraic-ops}–§{num:sec_mdl-linear-maps}):** Đo độ tương đồng, chiếu lên không gian con ($\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$, $\mathbf{A} = \mathbf{Q}\mathbf{R}$) và theo dõi số chiều còn sống sót so với số chiều bị suy biến ($\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$, $\det\mathbf{A}$).

<!--en:39983e36-->
- **Chặng 2: hệ tọa độ gắn với ma trận (§§{sec_mdl-eigendecompositions}–§{num:sec_mdl-svd-low-rank}):** Chéo hóa các ánh xạ vuông lặp lại ($\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$), phân tích phép lặp lũy thừa cùng tăng trưởng phi chuẩn tắc, và phân tích nhân tử mọi ma trận kích thước $m \times n$ bằng SVD ($\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$).

<!--en:632b51b4-->
::: {.slide title="Ba định lý nền tảng (§{num:chap_mdl-linear-algebra})"}

<!--en:2c5478a1-->
[Lý thuyết cốt lõi]{.kicker}

<!--en:af4f3570-->
- **1. Phép chiếu trực giao ($\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$):** Điểm gần nhất trong $S$ để lại phần dư $\mathbf{y} - \mathbf{P}\mathbf{y} \perp S$, biến bài toán bình phương tối thiểu thành một tam giác vuông.

<!--en:5fa31978-->
- **2. Định lý phổ ($\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$):** Mọi ma trận thực đối xứng đều có các trị riêng thực và một cơ sở riêng trực chuẩn.

<!--en:824da38e-->
- **3. Định lý Eckart–Young–Mirsky ($\mathbf{A}_k$):** Cắt cụt SVD ở hạng $k$ cho xấp xỉ hạng $k$ tối ưu theo cả chuẩn phổ lẫn chuẩn Frobenius.

<!--en:f71b0cda-->
::: {.slide title="Ma trận xuyên suốt và bài toán chuẩn thực nghiệm"}

<!--en:05adf916-->
[Mạch sư phạm]{.kicker}

<!--en:3662cffc-->
- **Các ma trận kiểm thử cụ thể cỡ $2 \times 2$:** Ma trận xuyên suốt $\mathbf{A}$ (trị riêng phức $\lambda = 2 \pm i$, $\det = 5$), ma trận trượt khiếm khuyết $\mathbf{T}$ ($g = 1 < a = 2$, trôi tuyến tính) và ma trận suy biến hạng 1 ký hiệu $\mathbf{B}$.

<!--en:14c9a2bf-->
- **Dữ liệu nhiều chiều thực tế:** Fashion-MNIST trong $\mathbb{R}^{784}$ ($92\%$ với siêu phẳng trung bình gần nhất; cosin không đẳng hướng) và ảnh mèo cỡ $400 \times 500$ ($9\%$ dung lượng lưu trữ bằng SVD hạng 20 với sai số $8\%$).

<!--en:15d021a2-->
::: {.slide title="Cách đọc chương này"}

<!--en:123f19cf-->
[Hướng dẫn học tập]{.kicker}

<!--en:8bad973b-->
- **Trọng tâm cho lần đọc đầu:** Tập trung vào phép chiếu trực giao và hệ số co giãn chú ý $1/\sqrt{d}$ (§{sec_mdl-geometry-linear-algebraic-ops}), không gian cột/hạt nhân và định lý hạng–độ hụt (§{sec_mdl-linear-maps}), định lý phổ và tính xác định dương (§{sec_mdl-eigendecompositions}), phép lặp lũy thừa và tăng trưởng quá độ (§{sec_mdl-spectra-in-practice}), cùng quy trình SVD đầy đủ / LoRA / số điều kiện (§{sec_mdl-svd-low-rank}).

<!--en:17f74952-->
- **Phần có thể đọc lướt ở lần đầu:** Định thức hoán vị $n$ chiều theo tiên đề (§{sec_mdl-linear-maps}), đĩa Gershgorin, PageRank và giả phổ mức $\varepsilon$ (§{sec_mdl-spectra-in-practice}) có thể bỏ qua mà không làm đứt mạch chính.

<!--en:fc711756-->
- **Không gian thực so với không gian phức:** Ta làm việc trên không gian vector thực $\mathbb{R}^d$ xuyên suốt chương, chỉ đưa số phức $\mathbb{C}$ vào khi các ma trận thực như phép quay hoặc ma trận $\mathbf{A}$ buộc phải có trị riêng phức.

<!--en:67b05a19-->
- **Tư duy tính toán số:** Mỗi mục đều đặt các định lý chính xác bên cạnh thực tế dấu phẩy động: lý do ta cắt ngưỡng cosin vào đoạn $[-1, 1]$, dùng QR/SVD thay cho hệ phương trình chuẩn, gọi `solve` thay vì `inv` và cắt ngưỡng các giá trị suy biến quá nhỏ.

<!--en:43c83f81-->
**Tiếp theo (§{sec_mdl-geometry-linear-algebraic-ops} Vector, góc và phép chiếu):** Cách tích vô hướng mở rộng độ dài, góc, hình chiếu trực giao và siêu phẳng phân tách trên mặt phẳng sang không gian 784 chiều.
