<!--en:7902ddfd-->
# Đọc thêm

<!--en:c6951c42-->
Mục này tập hợp các giáo trình nền tảng, bài báo tổng quan và những nghiên cứu gần đây mở rộng các phương pháp trong chương này. Các phép chứng minh toán học cho tốc độ hội tụ trích dẫn trong bài được trình bày tại :numref:`chap_mdl-optimization` (kèm tài liệu lý thuyết bổ sung ở :numref:`sec_mdl-optimization-further-reading`), tối ưu hóa siêu tham số tự động được trình bày ở :numref:`chap_hyperopt`, còn các hệ thống huấn luyện phân tán đa thiết bị được trình bày tại :numref:`chap_performance`.

<!--en:7e6a74bc-->
## Giáo trình nền tảng, bài tổng quan và cẩm nang thực hành

<!--en:af678677-->
* **Tối ưu hóa lồi và tối ưu hóa số:** :citet:`Boyd.Vandenberghe.2004` (*[Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/)*) là tài liệu tham chiếu kinh điển về số điều kiện, hạ gradient, phương pháp Newton (:numref:`sec_gd`) và hạ dốc nhất dưới chuẩn tổng quát (:numref:`sec_muon`). :citet:`Nocedal.Wright.2006` (*Numerical Optimization*) trình bày toàn diện các phương pháp Newton, tựa Newton, tìm kiếm trên tia và miền tin cậy.

<!--en:06a2b213-->
* **Tối ưu hóa ngẫu nhiên:** :citet:`Bottou.Curtis.Nocedal.2018` (*[Optimization Methods for Large-Scale Machine Learning](https://arxiv.org/abs/1606.04838)*) tổng quan về quả cầu nhiễu gradient ngẫu nhiên, giảm dần kích thước bước (:numref:`sec_sgd`) và các kỹ thuật giảm phương sai.

<!--en:982305cd-->
* **Hướng dẫn tương tác và cẩm nang thực hành:** Bài viết *[Why Momentum Really Works](https://distill.pub/2017/momentum/)* của Gabriel Goh (Distill, 2017) minh họa tương tác chế độ tắt dần tới hạn và quy luật tăng tốc $\sqrt{\kappa}$ (:numref:`sec_momentum`); bài *[Deriving Muon](https://jeremybernste.in/writing/deriving-muon)* của Jeremy Bernstein cùng :citet:`Bernstein.Newhouse.2024` thống nhất phép hạ dốc nhất trên các quả cầu chuẩn khác nhau (:numref:`sec_muon`); tài liệu *[Practitioner's Guide to Maximal Update Parameterization](https://blog.eleuther.ai/mutransfer/)* của EleutherAI trình bày chi tiết phép kiểm tra tọa độ $\mu\text{P}$ (:numref:`sec_scaling`); và *[Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)* của Google Research :cite:`Godbole.Dahl.Gilmer.ea.2023` hệ thống hóa sự phân biệt giữa siêu tham số khoa học, siêu tham số nhiễu phiền toái và siêu tham số cố định được sử dụng xuyên suốt :numref:`sec_test_models` và :numref:`sec_practice`.

<!--en:efa04b17-->
## Bề mặt hàm mất mát

<!--en:d26423de-->
### Trực quan hóa bề mặt mất mát nhiều chiều và tính liên thông giữa các cực tiểu

<!--en:522ac3f4-->
Các lát cắt ít chiều của bề mặt mất mát mạng nơ-ron rất dễ gây ngộ nhận nếu hướng nhiễu loạn không được chuẩn hóa theo từng bộ lọc để khử tính bất biến thang đo thuần nhất dương ($c\,\mathbf{W}_1$ và $c^{-1}\mathbf{W}_2$ tính ra cùng một mạng ReLU). Dùng các lát cắt đã chuẩn hóa theo bộ lọc, :citet:`Li.Xu.Taylor.ea.2018` chứng minh rằng kết nối tắt (:numref:`sec_resnet`) biến những bề mặt gồ ghề phi lồi thành các lòng chảo trơn nhẵn.

<!--en:2382e906-->
Trong khi nội suy tuyến tính thẳng giữa hai mạng huấn luyện độc lập phải băng qua một hàng rào mất mát cao, :citet:`Garipov.Izmailov.Podoprikhin.ea.2018` và :citet:`Draxler.Veschgini.Salmhofer.ea.2018` phát hiện ra **tính liên thông giữa các cực tiểu**: những đường gấp khúc từng khúc tuyến tính chỉ có một điểm gập nối liền các cực tiểu độc lập dọc theo hành lang có mất mát huấn luyện và kiểm tra thấp đồng đều. :citet:`Entezari.Sedghi.Saukh.ea.2022` cùng :citet:`Ainsworth.Hayase.Srinivasa.2023` chỉ ra thêm rằng sau khi căn chỉnh các nút ẩn theo đối xứng hoán vị (:numref:`sec_gd`), hàng rào tuyến tính giữa các mạng rộng gần như biến mất.

<!--en:47554bb1-->
### Cực tiểu phẳng và cực tiểu hóa nhận biết độ nhọn (SAM)

<!--en:d8f23678-->
Xuất phát từ giả thuyết rằng các cực tiểu phẳng hơn sẽ khái quát hóa tốt hơn, **cực tiểu hóa nhận biết độ nhọn (SAM)** :cite:`Foret.Kleiner.Mobahi.ea.2021` cực tiểu hóa mất mát trường hợp xấu nhất bên trong một quả cầu $\ell_2$ quanh bộ trọng số hiện tại bằng cách bước một bước nhiễu loạn tăng gradient trước khi tính gradient hạ xuống (tốn chi phí tính gradient gấp $2\times$ cho mỗi lượt cập nhật). Dù vậy, lưu ý rằng độ nhọn Hesse thô không bất biến trước phép tái tham số hóa theo từng tầng :cite:`Dinh.Pascanu.Bengio.ea.2017`.

<!--en:afb51542-->
## Phương pháp bậc hai cổ điển và giảm phương sai

<!--en:31c92eb8-->
### Phương pháp tựa Newton, tìm kiếm trên tia và miền tin cậy

<!--en:e5c00a49-->
**Các phương pháp tựa Newton** xấp xỉ nghịch đảo ma trận Hesse $\mathbf{H}^{-1}$ từ các cặp cát tuyến liên tiếp $(\mathbf{x}_{t+1} - \mathbf{x}_t, \mathbf{g}_{t+1} - \mathbf{g}_t)$ chỉ dùng gradient bậc nhất. Thuật toán BFGS giới hạn bộ nhớ (**L-BFGS**, :citet:`Liu.Nocedal.1989`) lưu $m$ cặp gần nhất trong bộ nhớ $O(md)$ và là lựa chọn hàng đầu cho các bài toán trơn tất định (:numref:`subsec_mdl-quasi-newton`), tuy khá nhạy cảm với sai khác nhiễu giữa các minibatch. **Tìm kiếm trên tia** (chọn $\eta_t$ động qua điều kiện giảm đủ Armijo) và **phương pháp miền tin cậy** (:numref:`subsec_mdl-trust-region`; xem thêm phân tích miền tin cậy cho Muon trong :citet:`Kovalev.2025`) cũng phát huy thế mạnh tương tự trong tối ưu hóa tất định.

<!--en:332f8348-->
### Phương pháp không dùng ma trận Hesse tường minh và Newton tránh điểm yên ngựa

<!--en:77d9f5b1-->
Để đưa phương pháp bậc hai vào mạng sâu mà không cần lập ma trận Hesse cỡ $d \times d$, **tối ưu hóa không lập ma trận Hesse** :cite:`Martens.2010` giải xấp xỉ hệ $\mathbf{H}\mathbf{d} = -\mathbf{g}$ bằng thuật toán gradient liên hợp thông qua tích Hesse–vector (:numref:`subsec_mdl-hvp`) trên ma trận Gauss–Newton nửa xác định dương, trong khi **Newton tránh điểm yên ngựa** :cite:`Dauphin.Pascanu.Gulcehre.ea.2014` tiền điều kiện bằng $|\mathbf{H}|^{-1}$ trên không gian con Krylov ít chiều để các phương có độ cong âm đẩy điểm lặp ra xa thay vì hút vào điểm yên ngựa.

<!--en:c6c4d065-->
### Tốc độ hội tụ ngẫu nhiên và giảm phương sai

<!--en:13a971b4-->
Đối với hàm mục tiêu lồi tổng quát, SGD theo minibatch đạt tốc độ tối ưu minimax $O(1/\sqrt{T})$ :cite:`Nemirovski.Yudin.1983` (:numref:`subsec_mdl-fixed-budget-rates`), còn trên hàm mục tiêu trơn phi lồi nó bảo đảm $\min_{t \le T} \mathbb{E}[\|\nabla f(\mathbf{x}_t)\|^2] = O(1/\sqrt{T})$ :cite:`Ghadimi.Lan.2013` (:numref:`subsec_mdl-nonconvex-sgd`). Kỹ thuật lấy trung bình điểm lặp Polyak–Ruppert :cite:`Polyak.Juditsky.1992` đạt ma trận hiệp phương sai tiệm cận tối ưu (:numref:`subsec_practice-weight-averaging`). Trên tập dữ liệu hữu hạn, **SVRG** :cite:`Johnson.Zhang.2013` (:numref:`sec_mdl-variance-reduction`) triệt tiêu quả cầu nhiễu dừng bằng biến đối chứng tính định kỳ trên toàn tập dữ liệu, dù tăng cường dữ liệu và đặc trưng biến đổi nhanh làm hạn chế hiệu quả của nó trong học sâu.

<!--en:50312ace-->
## Bộ tối ưu ma trận và bộ tối ưu có cấu trúc

<!--en:97ac58c1-->
* **Gradient tự nhiên, K-FAC và SOAP:** **Gradient tự nhiên** :cite:`Amari.1998` tiền điều kiện bước cập nhật bằng nghịch đảo ma trận thông tin Fisher để đo độ dài bước trong không gian phân phối đầu ra. **K-FAC** :cite:`Martens.Grosse.2015` xấp xỉ các khối Fisher theo từng tầng bằng tích Kronecker giữa hiệp phương sai đầu vào và hiệp phương sai gradient đầu ra (:numref:`subsec_mdl-preconditioning-ladder`), trong khi **SOAP** :cite:`Vyas.Morwani.Zhao.ea.2024` chạy Adam ngay trong cơ sở vector riêng của hai bộ tiền điều kiện trái và phải từ Shampoo :cite:`Gupta.Koren.Singer.2018`.

<!--en:5efd2c20-->
* **Giải mã và mở rộng quy mô Muon:** :citet:`Wang.Zhang.Li.ea.2025` truy nguyên mức tăng tốc của Muon so với AdamW về các ma trận chiếu bộ nhớ liên kết (ma trận giá trị/đầu ra chú ý và MLP) trên những đặc trưng đuôi hiếm, tương tự ưu thế của Adam trước SGD trên các token hiếm :cite:`Kunstner.Chen.Lavington.ea.2023,Kunstner.Yadav.Milligan.ea.2024`, còn :citet:`Shah.Polloreno.Stratos.ea.2025` nhận thấy Muon duy trì hiệu quả dữ liệu ở kích thước batch lớn hơn AdamW. **Scion** :cite:`Pethick.Xie.Antonakopoulos.ea.2025` mở rộng phép hạ dốc nhất theo chuẩn toán tử ra mọi tầng (kể cả bảng embedding và đầu đọc kết quả) mà không cần lùi về dùng AdamW.

<!--en:88a4ea64-->
* **Trực giao hóa hiệu quả và phân tán:** **Polar Express** :cite:`Amsel.Persson.Musco.ea.2026` và :citet:`Cesista.You.Jordan.2025` tối ưu hóa hệ số đa thức Newton–Schulz riêng cho từng bước lặp (:numref:`fig_opt_ns_maps`), :citet:`Kim.Oh.2026` phân tích sự hội tụ dưới phép trực giao hóa $q$ bước không chính xác, còn **Dion** :cite:`Ahn.Xu.Abreu.ea.2025` trực giao hóa xấp xỉ động lượng hạng thấp để giảm chi phí truyền thông liên thiết bị trong huấn luyện phân mảnh.

<!--en:aa166138-->
## Lịch tốc độ học, lấy trung bình trọng số và bộ chuẩn đánh giá quy mô lớn

<!--en:1080d580-->
* **Khởi động lại ấm, tối ưu hóa không cần lịch và súp mô hình:** Lịch giảm cosin ban đầu được đề xuất kèm cơ chế khởi động lại ấm định kỳ (**SGDR**, :citet:`Loshchilov.Hutter.2016`), mở đường cho **tổ hợp điểm lưu** :cite:`Huang.Li.Pleiss.ea.2017` lấy trung bình dự đoán qua nhiều chu kỳ, trong khi **súp mô hình** :cite:`Wortsman.Ilharco.Gadre.ea.2022` lấy trung bình trực tiếp trọng số của các mô hình tinh chỉnh từ chung một điểm khởi tạo. **SGD và AdamW không cần lịch** :cite:`Defazio.Yang.Mehta.ea.2024` loại bỏ yêu cầu ấn định trước chân trời bước $T$ bằng cách tính gradient tại điểm nội suy giữa điểm lặp tức thời và trung bình tích lũy của điểm lặp.

<!--en:13afdcce-->
* **Tăng dần kích thước batch và quy luật mở rộng quy mô:** :citet:`Malladi.Lyu.Panigrahi.ea.2022` suy ra bộ quy tắc co giãn SDE đầy đủ cho các tham số mômen của Adam $(\beta_1, \beta_2, \epsilon)$ khi tăng kích thước batch; :citet:`Zhang.Morwani.Vyas.ea.2024` và :citet:`Merrill.Arora.Groeneveld.ea.2025` chứng minh rằng kích thước batch tới hạn tăng chủ yếu theo tổng số token đã xử lý chứ không theo kích thước mô hình; còn :citet:`Dey.Gosal.Chen.ea.2023`, :citet:`Bi.Chen.Chen.ea.2024` và :citet:`Meta.2025` ghi nhận chi tiết việc chuyển giao siêu tham số xuyên quy mô trên các mô hình ngôn ngữ vận hành thực tế.

<!--en:44a96548-->
* **Bộ chuẩn đánh giá bộ tối ưu và quy trình thực nghiệm:** Mức cải thiện bề ngoài của nhiều bộ tối ưu mới (chẳng hạn LARS/LAMB :cite:`You.Gitman.Ginsburg.2017` hay NorMuon :cite:`Li.Liu.Liang.ea.2026`) thường thu hẹp hoặc biến mất một khi các siêu tham số nhiễu của đường cơ sở được tinh chỉnh với công sức tương đương :cite:`Nado.Gilmer.Shallue.ea.2021,Schmidt.Schneider.Hennig.2021,Wen.Hall.Ma.ea.2025`. Những bộ chuẩn hóa như **AlgoPerf** :cite:`Dahl.Schneider.Nado.ea.2023,Kasimbeg.Schneider.Eschenhagen.ea.2025`, các bộ đánh giá tối ưu cho mô hình ngôn ngữ :cite:`Semenov.Pagliardini.Jaggi.2025` và đường đua tối ưu hóa **NanoGPT speedrun** :cite:`Jordan.2024,Jordan.2026` áp đặt rõ ngân sách tinh chỉnh và ngưỡng ý nghĩa thống kê. Cuối cùng, **nhật ký huấn luyện OPT-175B** công khai :cite:`zhang2022opt` ghi lại chân thực từng ngày một các đợt vọt mất mát giữa chừng, thao tác tua lùi điểm lưu và quy trình khôi phục sự cố phần cứng ở quy mô lớn.

<!--en:744960d2-->
[Thảo luận](https://d2l.discourse.group/t/36851)
