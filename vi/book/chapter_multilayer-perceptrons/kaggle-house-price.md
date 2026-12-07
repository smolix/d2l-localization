<!--en:8b5b7d76-->
# Dự đoán giá nhà trên Kaggle

<!--en:86972bcd-->
Những bộ kiểm chuẩn ảnh sạch sẽ như Fashion-MNIST có sẵn lưới điểm ảnh đồng nhất trong đoạn $[0, 1]$ và không hề có giá trị khuyết nào. Dữ liệu dạng bảng ngoài đời thực hiếm khi gọn gàng như vậy. Trong mục tổng kết chương này, ta giải bài toán cuộc thi [House Prices: Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) trên Kaggle do :citet:`De-Cock.2011` biên soạn từ dữ liệu giao dịch bất động sản tại thành phố Ames, bang Iowa (giai đoạn 2006–2010): gồm $1{,}460$ căn nhà huấn luyện có nhãn và $1{,}459$ căn nhà kiểm tra không nhãn, mỗi căn gồm $79$ thuộc tính số và hạng mục không đồng nhất có thang đo trải rộng năm bậc độ lớn cùng các ô bị khuyết nằm rải rác trên $19$ cột.

<!--en:143bd6dc-->
Xây dựng trọn vẹn dây chuyền dữ liệu bảng đầu cuối này giúp kết nối các công cụ từ :numref:`chap_preliminaries` đến :numref:`chap_perceptrons`: tiền xử lý bằng `pandas` không gây rò rỉ dữ liệu, biến đổi logarit cho biến đích, kiểm định chéo $K$ khối trên các khối dùng chung, đường cơ sở hồi quy tuyến tính và các mạng MLP khởi tạo He được điều chuẩn bằng suy giảm trọng số.

<!--en:0b0e4c29-->
## Tập dữ liệu và thước đo log-RMSE

<!--en:1ccd247b-->
Ta tải xuống và lưu đệm hai tệp CSV huấn luyện và kiểm tra qua `d2l.download` rồi nạp chúng vào các bảng DataFrame của `pandas` (:numref:`sec_pandas`):

<!--en:ea077454-->
Lời gọi `read_house_prices()` nạp hai bảng vào `raw_train` và `raw_test`, có kích thước xác nhận đúng $1{,}460$ căn nhà huấn luyện trên $81$ cột (bao gồm `SalePrice`) và $1{,}459$ căn nhà kiểm tra trên $80$ cột:

<!--en:7140d33c-->
Kiểm tra bốn hàng đầu tiên trên một vài cột đầu và cuối của `raw_train` cho thấy sự pha trộn đặc trưng giữa các mã số nguyên (`Id`, `MSSubClass`), hạng mục chuỗi ký tự (`MSZoning`, `SaleType`, `SaleCondition`), phép đo liên tục (`LotFrontage`) và biến đích tính bằng đô la `SalePrice`:

<!--en:2f10f892-->
Trong $79$ thuộc tính dự báo (sau khi bỏ cột chỉ số hàng vô thông tin `Id`), có $36$ thuộc tính được lưu dưới dạng số và $43$ thuộc tính dưới dạng chuỗi, trong đó các giá trị bị khuyết thường mã hóa chính sự vắng mặt của một hạng mục tiện ích (chẳng hạn `PoolQC = NaN` đối với những căn nhà không có bể bơi).

<!--en:983b377c-->
Vì giá nhà trải rộng từ $\$34{,}900$ đến $\$755{,}000$, mức sai số $\$50{,}000$ là thảm họa đối với một căn nhà bình dân nhưng lại khá nhỏ đối với một dinh thự. Do đó Kaggle chấm điểm dự đoán theo độ chính xác *tương đối* thông qua căn bậc hai sai số toàn phương trung bình trên *logarit* của giá bán:

<!--en:7d17b4be-->
Khi $\delta = |\log \hat{y} - \log y|$ nhỏ, ta có $\hat{y}/y = e^{\pm \delta} \approx 1 \pm \delta$, nên mức log-RMSE bằng $0.135$ tương ứng với sai số phần trăm điển hình khoảng $13.5\%$. Bằng cách huấn luyện mô hình dự đoán $\log y$ dưới hàm mất mát sai số bình phương, ta trực tiếp tối ưu hóa bình phương của thước đo cuộc thi.

<!--en:89c3dba3-->
## Tiền xử lý không rò rỉ dữ liệu

<!--en:01737d51-->
Biến đổi các bảng DataFrame thô thành các ma trận đặc trưng float32 đòi hỏi bốn bước cẩn trọng được lập trình trong hàm `preprocess(train, *others)` dưới đây:

<!--en:9c8615c1-->
1. **Ép kiểu các mã hạng mục dạng số sang chuỗi:** Cột `MSSubClass` dùng các con số ($20, 60, 90, \ldots$) để đặt tên kiểu nhà ở (nhà 1 tầng, nhà 2 tầng, nhà song lập); ép nó sang kiểu `str` ngăn mô hình hiểu nhầm mã $90$ là bội số tuyến tính của mã $20$.

<!--en:1412fb40-->
2. **Chuẩn hóa các đặc trưng số chỉ bằng thống kê của *tập huấn luyện*:** Chỉ tính trung bình $\mu$ và độ lệch chuẩn $s$ trên riêng `train` rồi áp dụng $(x - \mu)/s$ cho cả bảng huấn luyện lẫn bảng kiểm định/kiểm tra giúp đưa mọi đặc trưng số về cùng thang đo đơn vị cho SGD và suy giảm trọng số, đồng thời ngăn chặn *rò rỉ dữ liệu* từ các hàng kiểm định hoặc kiểm tra.

<!--en:0ec41510-->
3. **Điền khuyết các giá trị số bằng $0$ (tức trung bình tập huấn luyện):** Điền `0` vào các ô `NaN` sau chuẩn hóa chính là thay những số đo bị thiếu bằng trung bình trên tập huấn luyện của cột đó (Bài tập :exref:`ex_kaggle-house-mean-imputation`).

<!--en:a86c491c-->
4. **Mã hóa one-hot cho các biến hạng mục (`pd.get_dummies(..., dummy_na=True)`):** Mở rộng từng cột hạng mục thành các cột chỉ báo nhị phân (bao gồm cả một cột chỉ báo tường minh cho `NaN`) và gióng hàng danh mục cột của tập kiểm định/kiểm tra khớp chính xác với bộ từ vựng cột của tập huấn luyện thông qua `reindex(..., fill_value=0)`:

<!--en:668e94f2-->
Chạy `preprocess(raw_train, raw_test)` trên toàn bộ hai bảng cuộc thi sẽ mở rộng $79$ thuộc tính thô thành hai ma trận thiết kế `float32` đã gióng cột `X_train` và `X_test` với $345$ đặc trưng cho mỗi căn nhà:

<!--en:27200e13-->
Cuối cùng, lớp `KaggleHouse(d2l.DataModule)` kết hợp `preprocess` với bước quy tâm biến đích logarit, trừ đi giá trị log giá trung bình của tập huấn luyện `self.offset` ($\approx 12.02$) khỏi $\log(\textrm{SalePrice})$ để mạng xuất phát đúng mức cơ sở ngay từ bước 1 (Bài tập :exref:`ex_kaggle-house-scaling`):

<!--en:d2c4dcfb-->
## Lựa chọn mô hình qua kiểm định chéo $K$ khối

<!--en:ad827284-->
### Chia 5 khối dùng chung và đường cơ sở tuyến tính

<!--en:cf5af55f-->
Chỉ với $1{,}460$ căn nhà có nhãn, một phép tách kiểm định $20\%$ đơn lẻ ($292$ căn nhà) chịu sai số chuẩn giữa các khối lên tới vài phần trăm trên thang log-RMSE. Hàm trợ giúp `k_fold_data(raw, k)` chia `raw` thành $K$ khối ngẫu nhiên và dựng một mô-đun dữ liệu `KaggleHouse` riêng cho từng vòng để khối kiểm định không bao giờ rò rỉ vào các thống kê đặc trưng huấn luyện:

<!--en:0b94ae91-->
Từ danh sách các khối dựng sẵn `folds` và hàm tạo mô hình `make_model`, hàm `k_fold` huấn luyện một mô hình mới trên từng khối trong `max_epochs` epoch, lấy trung bình mất mát bình phương của năm epoch cuối trước khi khai căn bậc hai nhằm làm mượt nhiễu dao động từng epoch, rồi in ra trung bình log-RMSE huấn luyện và kiểm định qua tất cả các khối:

<!--en:09de5faa-->
Bây giờ ta tạo phân hoạch 5 khối dùng chung `folds` một lần duy nhất để mọi mô hình ứng viên bên dưới đều được đánh giá trên đúng cùng năm phép chia huấn luyện và kiểm định:

<!--en:002090af-->
Trước hết, hãy định nghĩa `make_linear` cho đường cơ sở `d2l.LinearRegression` ($100$ epoch, kích thước batch $64$, tốc độ học $\eta = 0.02$):

<!--en:26abd8a1-->
Chạy `k_fold(folds, make_linear)` huấn luyện đường cơ sở tuyến tính không điều chuẩn qua cả năm khối và lưu hai vector log-RMSE huấn luyện cùng kiểm định vào `linear`:

<!--en:93525c5e-->
Đường cơ sở tuyến tính đạt log-RMSE kiểm định 5 khối ở mức $\sim 0.15$ (sai số giá điển hình $\sim 15\%$) so với $\sim 0.11$ log-RMSE huấn luyện.

<!--en:da553caa-->
### Mạng MLP kèm suy giảm trọng số

<!--en:7d395a05-->
Bây giờ hãy xây dựng `HouseMLP`: một mạng MLP một tầng ẩn gồm $64$ đơn vị ReLU ($\sim 22{,}000$ tham số, tương đương $\sim 19$ tham số trên mỗi căn nhà huấn luyện trong một khối), khởi tạo trọng số theo He, và áp dụng suy giảm trọng số $\ell_2$ với hệ số `wd` chỉ riêng lên các ma trận trọng số (không phạt hệ số điều chỉnh):

<!--en:7d0a3ca9-->
Ta quét `wd` qua danh sách `wds = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]` trên 5 khối dùng chung `folds` và vẽ RMSE huấn luyện cùng kiểm định trung bình đối chiếu với đường cơ sở tuyến tính:

<!--en:8fa8c6bb-->
Chọn hệ số suy giảm trọng số `best` có RMSE kiểm định trung bình 5 khối thấp nhất, ta cũng có thể kiểm tra hiệu số ghép cặp theo từng khối `mlp[best][1] - linear[1]`, nơi nhiễu lấy mẫu giữa các khối triệt tiêu nhau:

<!--en:2889386f-->
Đường cong kiểm định chéo vạch nên hình chữ U điển hình trong sách giáo khoa: suy giảm trọng số quá yếu (`wd = 0.001`) gây quá khớp trên các khối huấn luyện (RMSE huấn luyện $\sim 0.09$, RMSE kiểm định $\sim 0.15$–$0.18$, tệ hơn cả hồi quy tuyến tính), suy giảm trọng số vừa phải (`wd = 0.03` hoặc `0.1`) chạm đúng điểm tối ưu với RMSE kiểm định $\sim 0.13$–$0.14$ (vượt đường cơ sở tuyến tính trên đa số các khối), còn suy giảm quá mạnh (`wd = 0.3`) gây dưới khớp.

<!--en:6de16f63-->
## Nộp kết quả dự đoán

<!--en:9c921ce6-->
Sau khi chọn được hệ số suy giảm trọng số thắng cuộc `best` bằng kiểm định chéo 5 khối, ta huấn luyện lại `HouseMLP` trên toàn bộ $1{,}460$ căn nhà có nhãn (hoặc lấy tổ hợp của 5 mô hình từ các khối; xem Bài tập :exref:`ex_kaggle-house-fold-ensemble`), cộng trả lại log giá trung bình tập huấn luyện `data.offset`, lấy hàm mũ để quay về dự đoán tính bằng đô la rồi lưu tệp `submission.csv`:

<!--en:30ac03ff-->
## Tóm tắt

<!--en:a3455337-->
Hồi quy trên dữ liệu bảng thực tế xoay quanh quy trình tiền xử lý kỷ luật và không rò rỉ dữ liệu: loại bỏ mã định danh hàng tùy ý, ép các mã hạng mục dạng số sang chuỗi ký tự, chuẩn hóa các cột số bằng trung bình và độ lệch chuẩn của riêng phần huấn luyện trước khi điền không cho ô khuyết, mã hóa one-hot cho các biến hạng mục kèm cột chỉ báo khuyết tường minh, và quy tâm biến đích đã lấy logarit quanh trung bình huấn luyện. Đánh giá mọi mô hình ứng viên trên cùng $K = 5$ khối kiểm định chéo, trong đó mỗi vòng tự khớp bộ tiền xử lý riêng trên bốn khối huấn luyện của mình, giúp triệt tiêu nhiễu chọn khối khi so sánh đối đầu trực tiếp giữa các mô hình. Trên bộ dữ liệu Ames Housing, tinh chỉnh suy giảm trọng số $\ell_2$ đưa mạng MLP dùng ReLU gồm 22 000 tham số thoát khỏi vùng quá khớp ($\sim 0.15$–$0.18$ log-RMSE), vượt qua đường cơ sở tuyến tính ($\sim 0.15$) để đạt $\sim 0.13$–$0.14$ log-RMSE, dù các mô hình cây quyết định tăng cường gradient vẫn là đối thủ rất mạnh trên dữ liệu bảng không đồng nhất (Bài tập :exref:`ex_kaggle-house-trees`).

<!--en:2294243a-->
## Bài tập

<!--en:7d839c80-->
1. [code] **Điền khuyết bằng trung bình.** Hàm `preprocess` thay mọi giá trị số bị thiếu bằng giá trị trung bình trên tập huấn luyện của cột tương ứng. Lời gọi `pd.get_dummies` với `dummy_na=True` của nó cũng thêm một cột chỉ báo giá trị khuyết cho mọi đặc trưng hạng mục.
    1. Hãy chỉ ra một đặc trưng số trong tập dữ liệu này có trạng thái khuyết không phải ngẫu nhiên đối với giá bán.
    1. Hãy giải thích xem nếu chỉ điền trung bình đơn thuần thì đặc trưng đó sẽ đưa vào độ chệch gì, và nó làm dịch chuyển dự đoán cho những căn nhà bị ảnh hưởng theo chiều nào. Sau đó hãy xác định xem các cột chỉ báo mà `preprocess` tạo sẵn có giúp một mô hình tuyến tính khử bỏ độ chệch này hay không.
    1. Hãy thay điền trung bình bằng điền trung vị, đồng thời thử thêm riêng một cột chỉ báo khuyết nhị phân cho từng đặc trưng số được điền khuyết. Hãy so sánh sai số kiểm định chéo của ba biến thể.

    *Phỏng theo Kaggle Learn, [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning), Bài tập 2.*
   :exlabel:`ex_kaggle-house-mean-imputation`

<!--en:0395dfd0-->
1. [code] **Co giãn đặc trưng và biến đích.** Hãy bỏ bước chuẩn hóa khỏi `preprocess`. Vì `fillna(0)` chỉ điền đúng trung bình cột đối với các cột đã chuẩn hóa, hãy điền tường minh các giá trị số bị khuyết bằng trung bình cột trên tập huấn luyện để thay thế.
    1. Hãy chạy lại kiểm định chéo cho mô hình tuyến tính tại tốc độ học $0.02$ của mục này và mô tả diễn biến của mất mát huấn luyện.
    1. Hãy tìm (chính xác tới một bậc mười) tốc độ học lớn nhất mà tại đó mô hình tuyến tính không chuẩn hóa huấn luyện được mà không bị phân kỳ. Hãy so sánh sai số kiểm định chéo của nó sau $100$ epoch với quy trình có chuẩn hóa, và giải thích cả hai hiện tượng quan sát được.
    1. Hãy khôi phục bước chuẩn hóa đặc trưng, nhưng huấn luyện trực tiếp trên log giá mà không trừ đi giá trị trung bình của chúng. Hãy so sánh sai số kiểm định chéo sau $100$ epoch với trường hợp biến đích đã quy tâm và giải thích sự khác biệt.
    1. Với quy trình chuẩn của mục này, hãy ghi lại RMSE kiểm định của mô hình tuyến tính cùng trung bình các phần dư của nó trên khối kiểm định sau mỗi epoch. Ở những epoch mà RMSE nhảy vọt lên, đại lượng nào đã bị dịch chuyển? Mỗi căn nhà đều có đúng 44 đặc trưng one-hot bằng 1 (45 đầu vào bằng 1 nếu tính cả hệ số điều chỉnh). Hãy giải thích vì sao một bước cập nhật SGD làm thay đổi dự đoán trung bình mạnh hơn nhiều so với mức thay đổi của bất kỳ trọng số đơn lẻ nào, và kiểm tra xem giảm một nửa tốc độ học có triệt tiêu được các cú nhảy đó không.
   :exlabel:`ex_kaggle-house-scaling`

<!--en:1aea780b-->
1. [code] **Cây quyết định tăng cường gradient.** Trên dữ liệu dạng bảng như bài toán này, các tổ hợp cây quyết định thường dự đoán chính xác hơn mạng nơ-ron :cite:`Grinsztajn.Oyallon.Varoquaux.2022,Shwartz-Ziv.Armon.2022`. Hãy khớp một mô hình cây tăng cường gradient (chẳng hạn `GradientBoostingRegressor` của scikit-learn, hoặc XGBoost hay LightGBM nếu đã cài đặt) trên log giá đã quy tâm của các hàng huấn luyện ở từng khối trong `folds`, rồi tính RMSE kiểm định trên từng khối. Hãy so sánh giá trị trung bình thu được với các mô hình của mục này. Những đặc điểm nào của dữ liệu tạo lợi thế cho mô hình cây?
   :exlabel:`ex_kaggle-house-trees`

<!--en:592d3903-->
1. [code] **Rò rỉ biến đích.** Một đặc trưng chỉ được ghi nhận sau khi, hoặc do hệ quả của, chính sự kiện cần dự đoán sẽ thổi phồng điểm kiểm định mà không giúp ích gì cho mô hình khi triển khai thực tế.
    1. Hãy chỉ ra ít nhất một đặc trưng thô trong tập dữ liệu này nhiều khả năng chỉ được điền sau khi giao dịch bán nhà đã hoàn tất, và giải thích vì sao kiểm định chéo không phát hiện ra vấn đề đó.
    1. Hãy kiểm chứng cơ chế này bằng thực nghiệm: thêm một đặc trưng tổng hợp bằng log giá bán cộng nhiễu Gauss nhỏ, chạy lại kiểm định chéo và báo cáo mức thay đổi của RMSE kiểm định.

    *Phỏng theo Kaggle Learn, [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning), Bài tập 7.*

<!--en:c82b598b-->
1. [code] **Tổ hợp các khối so với tái huấn luyện.** :numref:`subsec_kaggle_submission` huấn luyện lại mạng MLP được chọn trên toàn bộ các căn nhà. Một phương án thay thế là dùng cả năm mô hình đã huấn luyện trong quá trình kiểm định chéo để dự đoán tập nhà kiểm tra (mỗi mô hình đi kèm bộ tiền xử lý của riêng vòng đó), rồi lấy trung bình các dự đoán log giá của chúng.
    1. Hãy lập trình tổ hợp khối này và nộp cả dự đoán của nó lẫn dự đoán của mô hình tái huấn luyện. Hãy so sánh hai điểm số trên bảng xếp hạng với nhau và với mức RMSE kiểm định chéo.
    1. Mỗi mô hình thành viên trong tổ hợp chỉ được huấn luyện trên bốn phần năm tổng số căn nhà. Vì sao tổ hợp này vẫn có thể dự đoán tốt hơn mô hình được tái huấn luyện trên toàn bộ dữ liệu?
    1. Hãy giải thích vì sao lỗi huấn luyện của mô hình tái huấn luyện không thể dùng thay cho ước lượng từ kiểm định chéo.
   :exlabel:`ex_kaggle-house-fold-ensemble`

<!--en:625aa578-->
1. [code] **Mã hóa theo biến đích.** ● *Mã hóa theo biến đích* thay mỗi hạng mục của một cột hạng mục bằng trung bình log giá bán của các hàng huấn luyện thuộc hạng mục đó, nhờ vậy toàn bộ đặc trưng chỉ chiếm một cột duy nhất thay vì mỗi hạng mục một cột như `preprocess` tạo ra.
    1. Hãy mã hóa theo biến đích cho mọi cột hạng mục có trên mười hạng mục thay vì mã hóa one-hot, trong đó trung bình từng hạng mục được tính từ các hàng huấn luyện của mỗi khối. Hãy gán giá trị trung bình chung cho bất kỳ hạng mục nào không xuất hiện trong các hàng huấn luyện đó, rồi chuẩn hóa các cột đã mã hóa giống như đặc trưng số. Hãy so sánh sai số kiểm định chéo với phương pháp mã hóa one-hot.
    1. Cách mã hóa ở trên tính giá trị của mỗi hàng huấn luyện từ một trung bình có chứa chính nhãn của hàng đó. Thay vào đó, hãy mã hóa các hàng huấn luyện theo kiểu ngoài khối: chia các hàng huấn luyện của mỗi khối thành năm khối con, và mã hóa từng khối con bằng trung bình hạng mục tính từ bốn khối con còn lại. Hãy so sánh sai số kiểm định chéo với cách mã hóa nội mẫu và giải thích kích thước của một hạng mục ảnh hưởng ra sao tới độ chênh giữa hai cách mã hóa.

<!--en:8f418750-->
1. **Lấy trung bình nhân.** ● Một tổ hợp gồm $K$ mô hình dự đoán log giá $z_1, \ldots, z_K$ của một căn nhà có thể lấy trung bình cộng của chúng trước khi lấy hàm mũ, tương đương với phép lấy trung bình nhân trong không gian giá bán.
    1. Hãy so sánh $\exp\bigl(\frac{1}{K}\sum_{k=1}^K z_k\bigr)$ với trung bình trong không gian giá $\frac{1}{K}\sum_{k=1}^K e^{z_k}$. Hãy chứng minh đại lượng nào không bao giờ vượt quá đại lượng kia và nêu điều kiện để chúng bằng nhau.
    1. Gọi $\log y$ là log giá thực của căn nhà. Hãy chứng minh rằng trung bình trên không gian logarit luôn thỏa mãn

       $$\Bigl(\log y - \frac{1}{K}\sum_{k=1}^K z_k\Bigr)^2 \leq \frac{1}{K}\sum_{k=1}^K \left(\log y - z_k\right)^2.$$

       Hãy xác định xem logarit của trung bình trên không gian giá bán có thỏa mãn cùng bất đẳng thức này với mọi bộ dự đoán $z_1, \ldots, z_K$ hay không.

<!--en:5c2a5e24-->
[Thảo luận](https://d2l.discourse.group/t/106)

<!--en:cdb2dfd6-->
[Thảo luận](https://d2l.discourse.group/t/107)

<!--en:4deadd74-->
[Thảo luận](https://d2l.discourse.group/t/237)

<!--en:80443f51-->
[Thảo luận](https://d2l.discourse.group/t/17988)

<!--en:4de4134e-->
Dự đoán giá nhà trên Kaggle: học máy dữ liệu bảng đầu cuối<br>**thước đo log-RMSE · tiền xử lý không rò rỉ · kiểm định chéo 5 khối dùng chung · mạng MLP có suy giảm trọng số · nộp bài**

<!--en:9f443437-->
::: {.slide title="Từ lưới điểm ảnh sạch sẽ đến dữ liệu bảng lộn xộn"}

<!--en:f17369c6-->
[Thử thách tổng kết chương]{.kicker}

<!--en:47da4bd0-->
- **Dữ liệu ít ỏi và không đồng nhất:** Chỉ có $1{,}460$ căn nhà có nhãn tại Ames ($+1{,}459$ căn nhà kiểm tra) trên $79$ cột hỗn hợp ($35$ cột số trải rộng $10^0$–$10^5$ và $44$ cột hạng mục sau khi ép kiểu `MSSubClass`, có ô khuyết `NaN` ở $19$ cột).

<!--en:d987567b-->
- **Thước đo đánh giá tương đối:** Giá bán trải dài từ $\$34.9\textrm{k}$–$\$755\textrm{k}$ (chênh nhau $22\times$) và được chấm bằng **log-RMSE**.

<!--en:95acc75a-->
- **Nguy cơ quá khớp ($\sim 19$ tham số/căn nhà):** Với $345$ đặc trưng sau mở rộng one-hot, tiền xử lý không rò rỉ, kiểm định chéo 5 khối và suy giảm trọng số $\ell_2$ là bắt buộc.

<!--en:8d47fe5d-->
::: {.slide title="Khảo sát bảng dữ liệu thô Ames Housing"}

<!--en:7bfee4f9-->
[Giải phẫu dữ liệu thô]{.kicker}

<!--en:607cfb81-->
Nạp các bảng CSV qua `read_house_prices()` thu được bảng huấn luyện cỡ $1{,}460 \times 81$ (`Id`, $79$ đặc trưng, `SalePrice`) và bảng kiểm tra cỡ $1{,}459 \times 80$:

<!--en:69a6a794-->
- **Biến số thực thụ so với mã hạng mục ngụy trang dưới dạng số:** `LotFrontage` là chiều dài mặt tiền vật lý tính bằng foot (có $259$ hàng `NaN`), trong khi `MSSubClass` dùng số nguyên ($20, 60, 90, \ldots$) để mã hóa kiểu nhà ở (1 tầng, 2 tầng, nhà song lập) nên bắt buộc phải ép sang `str`.

<!--en:bafe2bf8-->
- **Sự khuyết giá trị mang thông tin:** Ở nhiều thuộc tính hạng mục (như `PoolQC` hay `Alley`), `NaN` không phải lỗi ghi chép mà biểu thị căn nhà thực sự không có bể bơi hoặc lối hẻm phụ.

<!--en:c2c492a8-->
- **Cạm bẫy mã định danh hàng:** Cột `Id` ($1, 2, \ldots, 1460$) không mang chút tín hiệu dự báo nào và phải được loại bỏ trước khi huấn luyện để mô hình không học vẹt chỉ số hàng.

<!--en:3d1d6b06-->
::: {.slide title="Vì sao Kaggle chấm điểm log-RMSE thay vì RMSE tính theo đô la"}

<!--en:802cbaba-->
[Thước đo cuộc thi]{.kicker}

<!--en:db193024-->
- **Diễn giải theo sai số phần trăm:** Vì $\log(\hat{y}/y) \approx (\hat{y} - y)/y$, mức log-RMSE bằng $0.135$ nghĩa là các dự đoán thường nằm trong phạm vi $e^{\pm 0.135} \approx \pm 14\%$ quanh giá bán thực ở mọi phân khúc giá.

<!--en:b0cc2d46-->
- **Khớp trực tiếp với hàm mất mát:** Dự đoán $z_i = \log y_i$ dưới sai số toàn phương trung bình chính là tối ưu hóa bình phương của thước đo cuộc thi.

<!--en:e396d7cc-->
::: {.slide title="Bước 1 và 2: chuẩn hóa và điền khuyết bằng trung bình"}

<!--en:e60639a6-->
[Tiền xử lý không rò rỉ dữ liệu]{.kicker}

<!--en:66f52119-->
- **Co giãn về phương sai đơn vị:** Chuẩn hóa mọi đặc trưng số về trung bình không và phương sai đơn vị đặt tất cả các trọng số $w_j$ lên mặt bằng bình đẳng dưới lượng phạt $\frac{\lambda}{2}\|\mathbf{W}\|_{\textrm{F}}^2$.

<!--en:6ad23529-->
- **Điền số không tương đương điền trung bình:** Sau khi đã chuẩn hóa theo $\hat{\mu}_j, \hat{s}_j$, thao tác thay các ô khuyết (`fillna(0)`) chính là điền đúng giá trị trung bình trên tập huấn luyện mà không gây rò rỉ.

<!--en:ab0607e1-->
::: {.slide title="Bước 3 và 4: mã hóa one-hot kèm cột chỉ báo khuyết"}

<!--en:e60639a6-2-->
[Tiền xử lý không rò rỉ dữ liệu]{.kicker}

<!--en:a52d5912-->
- **Giữ lại các giá trị `NaN` giàu thông tin:** `pd.get_dummies(df, dummy_na=True)` tạo các cột chỉ báo nhị phân cho mọi hạng mục quan sát được cộng thêm một cột `_nan` tường minh (ví dụ `PoolQC_nan = 1` đối với nhà không có bể bơi).

<!--en:728baa2e-->
- **Gióng hàng từ vựng cột (`reindex`):** Mọi hạng mục ở tập kiểm tra chưa từng xuất hiện trong `train` đều bị lược bỏ, và mọi hạng mục có trong `train` nhưng vắng mặt ở `test` được điền bằng $0$ (`reindex(columns=train_cols, fill_value=0)`).

<!--en:7361cd56-->
::: {.slide title="Toàn bộ quy trình tiền xử lý không rò rỉ dữ liệu"}

<!--en:99e67f6c-->
[Mã nguồn tiền xử lý]{.kicker}

<!--en:0a7f1905-->
Cả bốn bước đều chỉ khớp tham số trên riêng `train` và biến đổi `*others` (`val` hoặc `test`) theo đúng quy tắc đó, mở rộng $79$ thuộc tính thô thành $345$ đặc trưng `float32`:

<!--en:f09674d1-->
::: {.slide title="Quy tâm biến đích trong KaggleHouse"}

<!--en:ce8b981a-->
[Chuẩn hóa biến đích]{.kicker}

<!--en:6aed2a05-->
- **Vì sao cần quy tâm $\log y \approx 12.02$?** Một mạng vừa khởi tạo luôn xuất ra giá trị quanh $0$. Nếu biến đích nằm quanh $12.02$, MSE ban đầu lên tới $12^2 = 144$, làm lãng phí những epoch đầu chỉ để dịch chuyển hệ số điều chỉnh ở đầu ra.

<!--en:e4b119f9-->
- **Biến đích có trung bình bằng không ($y_i - \bar{y}_{\textrm{train}}$):** Trừ đi `self.offset` giúp RMSE ở bước 0 xuất phát ngay tại $\approx 0.40$; khi dự đoán ta cộng lại `self.offset` trước khi lấy mũ `np.exp(pred + data.offset)`.

<!--en:980c3863-->
::: {.slide title="Kiểm định chéo 5 khối dùng chung không rò rỉ dữ liệu"}

<!--en:984980b5-->
[Giao thức lựa chọn mô hình]{.kicker}

<!--en:7b09ca11-->
Chỉ với $1{,}460$ căn nhà có nhãn, một tập kiểm định $20\%$ đơn lẻ ($292$ căn nhà) có sai số chuẩn giữa các khối lên tới vài phần trăm log-RMSE, lớn hơn cả độ chênh giữa các mô hình cạnh tranh.

<!--en:525a5238-->
- **Phân hoạch 5 khối (`k_fold_data`):** Xáo trộn và chia `raw_train` một lần thành $K = 5$ khối, mỗi khối gồm $292$ căn nhà.

<!--en:afc241b9-->
- **Tiền xử lý cục bộ theo từng khối:** Mỗi khối khởi tạo đối tượng `KaggleHouse(train_4_folds, val_1_fold)` riêng, khớp lại $\hat{\mu}, \hat{s}$, danh sách cột giả và `offset` chỉ trên $1{,}168$ căn nhà huấn luyện của vòng đó.

<!--en:91644d16-->
- **Dùng chung khối để so sánh ghép cặp:** Đánh giá mọi mô hình ứng viên trên *đúng cùng 5 khối* giúp triệt tiêu nhiễu chọn khối khi xét hiệu số từng đôi.

<!--en:d2db4767-->
::: {.slide title="Đo kiểm chuẩn đường cơ sở hồi quy tuyến tính"}

<!--en:74421b4b-->
[Mô hình cơ sở]{.kicker}

<!--en:53f34ce9-->
Trước khi tinh chỉnh mạng MLP, ta đo hiệu năng chuẩn của `d2l.LinearRegression` qua $5$ khối ($100$ epoch, kích thước batch $64$, tốc độ học $\eta = 0.02$, lấy trung bình $5$ epoch cuối để làm mượt nhiễu SGD từng epoch):

<!--en:58669af3-->
- **Hiệu năng cơ sở:** Đạt $\sim 0.11$ log-RMSE huấn luyện và **$\sim 0.15$ log-RMSE kiểm định** (sai số giá điển hình $\sim 15\%$), với từng khối riêng lẻ dao động từ $\sim 0.12$ đến $\sim 0.19$ (do vài giao dịch dinh thự ngoại lai nằm trong một khối).

<!--en:f385900e-->
::: {.slide title="Xây dựng HouseMLP: 64 đơn vị ReLU kèm suy giảm trọng số"}

<!--en:8cdff7d2-->
[Kiến trúc MLP có điều chuẩn]{.kicker}

<!--en:aebf22db-->
`HouseMLP` ($345 \to 64 \to 1$, $\sim 22{,}200$ tham số): khởi tạo He, chỉ áp dụng suy giảm trọng số lên ma trận trọng số:

<!--en:8a9eaca4-->
::: {.slide title="Kiểm định chéo suy giảm trọng số: đường chữ U trong thực tế"}

<!--en:cb824272-->
[Quét siêu tham số]{.kicker}

<!--en:a3775e69-->
- Quét `wd` trên tập $\{0.001, \ldots, 0.3\}$ qua $5$ khối dùng chung tạo nên đường chữ U kinh điển:

<!--en:27e0649d-->
- **Điều chuẩn quá yếu (`wd = 0.001`):** Quá khớp trên $1{,}168$ căn nhà huấn luyện (RMSE huấn luyện $\sim 0.09$), đẩy RMSE kiểm định lên $\sim 0.15$–$0.18$, không hơn gì hồi quy tuyến tính.

<!--en:eeeacf0d-->
- **Điểm tối ưu (`wd = 0.03` hoặc `0.1`):** Kiềm chế chuẩn trọng số giúp RMSE kiểm định hạ xuống **$\sim 0.13$–$0.15$**, vượt qua đường cơ sở tuyến tính.

<!--en:1316d320-->
- **Điều chuẩn quá mạnh (`wd = 0.3`):** Ép co trọng số quá gắt, gây dưới khớp trên cả tập huấn luyện lẫn tập kiểm định ($\sim 0.17$).

<!--en:576b81ad-->
::: {.slide title="Kiểm định chéo suy giảm trọng số (tiếp)"}

<!--en:58e1e3ed-->
[Kết quả quét in ra]{.kicker}

<!--en:c349da10-->
Ứng với mỗi hệ số suy giảm trọng số: RMSE huấn luyện và kiểm định trung bình qua $5$ khối, cùng khoảng biến thiên của RMSE kiểm định trên từng khối:

<!--en:f391de69-->
::: {.slide title="So sánh ghép cặp từng khối đối chiếu với đường cơ sở tuyến tính"}

<!--en:db51a481-->
[Kiểm chứng thống kê]{.kicker}

<!--en:b9aa2924-->
Vì cả hai mô hình đều được đánh giá trên đúng cùng $5$ khối, ta có thể kiểm tra trực tiếp hiệu số ghép cặp $\textrm{RMSE}_{\textrm{MLP}} - \textrm{RMSE}_{\textrm{linear}}$ trên từng khối:

<!--en:97193fd9-->
- **Giảm phương sai nhờ ghép cặp:** Mặc dù RMSE kiểm định giữa các khối dao động tới $\pm 0.04$ (tùy khối nào giữ các giao dịch nhà hạng sang bất thường), hiệu số ghép cặp vẫn nghiêng về mạng MLP có điều chuẩn ở gần như mọi khối, kéo RMSE kiểm định trung bình giảm $\sim 0.006$–$0.014$.

<!--en:10a37373-->
- **Thực tế trên dữ liệu bảng:** Dù mạng MLP 64 đơn vị có điều chuẩn vượt hồi quy tuyến tính trung bình $\sim 0.01$ log-RMSE, trên dữ liệu bảng không đồng nhất các mô hình cây quyết định tăng cường gradient (XGBoost / LightGBM) vẫn là những đối thủ cực kỳ đáng gờm (xem phần bài tập).

<!--en:9cdc40e4-->
::: {.slide title="Tái huấn luyện trên toàn bộ 1460 căn nhà và ghi tệp submission.csv"}

<!--en:b4b68a78-->
[Quy trình nộp bài cuối cùng]{.kicker}

<!--en:224293f9-->
Sau khi kiểm định chéo 5 khối chọn ra hệ số suy giảm trọng số tốt nhất `best`, ta khớp một bộ tiền xử lý mới `KaggleHouse(raw_train, raw_test)` và huấn luyện lại `HouseMLP` trên **toàn bộ $1{,}460$ căn nhà có nhãn** trong $100$ epoch:

<!--en:0b4e2d0f-->
- **Hoàn trả độ lệch tâm và lấy hàm mũ:** Cộng lại `data.offset` vào log giá quy tâm dự đoán rồi áp dụng `np.exp(...)` sẽ chuyển đổi dự đoán logarit trở về đơn vị đô la để ghi ra tệp `submission.csv`.

<!--en:6fd28289-->
::: {.slide title="Kiểm tra khái niệm: rò rỉ dữ liệu, log-RMSE và độ chệch chọn lọc"}

<!--en:ffcb46a8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:2859bf3b-->
Hãy kiểm tra mức độ nắm vững quy trình mô hình hóa dữ liệu bảng đầu cuối của bạn:

<!--en:2f8f67a5-->
1. **Bản chất tương đối của log-RMSE:** Căn nhà A bán giá $\$100{,}000$ và được dự đoán là $\$125{,}000$; Căn nhà B bán giá $\$400{,}000$ và được dự đoán là $\$500{,}000$. Hãy so sánh sai số bình phương tính bằng đô la và sai số bình phương trên log giá của hai căn nhà.

<!--en:7d9a3d92-->
2. **Lỗi rò rỉ dữ liệu tinh vi:** Giả sử ai đó chạy `preprocess(raw_train)` một lần trên toàn bộ $1{,}460$ hàng *trước khi* chia thành $5$ khối kiểm định chéo. Hai thống kê nào sẽ bị rò rỉ từ khối kiểm định sang tập huấn luyện?

<!--en:6aa8cfd3-->
3. **Lời nguyền của kẻ thắng cuộc khi chọn mô hình:** Khi ta chọn mức RMSE kiểm định thấp nhất trong số $M$ ứng viên siêu tham số trên 5 khối, điểm số thắng cuộc đó có phải là ước lượng không chệch của RMSE trên tập kiểm tra không?

<!--en:557b98b6-->
**Đáp án:**

<!--en:775ee339-->
1. **Sai số log bằng nhau:** Sai số bình phương theo đô la chênh nhau tới $16\times$ ($\$25\textrm{k}^2$ so với $\$100\textrm{k}^2$), nhưng cả hai đều có tỷ số $\hat{y}/y = 1.25$, nên cho đúng cùng một sai số bình phương logarit $(\log 1.25)^2 \approx 0.223^2 \approx 0.050$.

<!--en:d9ab4df1-->
2. **Các thống kê bị rò rỉ:** Trung bình và độ lệch chuẩn đặc trưng của khối kiểm định ($\hat{\mu}_j, \hat{s}_j$ dùng cho chuẩn hóa và điền trung bình) cùng bộ từ vựng các hạng mục đều rò rỉ sang mọi khối huấn luyện.

<!--en:c8a33cbd-->
3. **Độ chệch chọn lọc thiên thấp:** Không, vì $\mathbb{E}[\min_{m=1\dots M} \hat{R}_m] \le \min_m \mathbb{E}[\hat{R}_m]$. Với $M = 6$ ứng viên trên $5$ khối thì độ chệch lạc quan này rất nhỏ, nhưng nếu thử nghiệm hàng trăm cấu hình siêu tham số thì bắt buộc phải có thêm một tập kiểm tra tách riêng.

<!--en:998426d4-->
::: {.slide title="Tóm tắt: quy trình dữ liệu dạng bảng đầu cuối trên Kaggle"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:1d474969-->
| Công đoạn quy trình | Lựa chọn lập trình | Cơ sở toán học / thống kê | Cạm bẫy được ngăn chặn |

<!--en:a5818245-->
| **Thước đo và biến đích** | Dự đoán $z_i = \log y_i - \bar{z}_{\textrm{train}}$ dưới MSE | $\sqrt{\textrm{MSE}(\log y, \log \hat{y})} = \textrm{log-RMSE}$ (sai số $\approx \%$) | MSE theo đô la quá thiên vị biệt thự; $\log y \approx 12$ chưa quy tâm làm chậm epoch 1 |

<!--en:3f645e4b-->
| **Vệ sinh kiểu dữ liệu** | Bỏ `Id`; ép `MSSubClass` sang `str` | Mã hàng là tùy ý; mã số chỉ là tên hạng mục định danh | Tránh học thuộc thứ tự hàng hoặc xem mã nhà song lập $90 = 4.5 \times 20$ |

<!--en:392784c1-->
| **Co giãn biến số** | $x_{ij} \leftarrow (x_{ij} - \hat{\mu}_{\textrm{train}}) / \hat{s}_{\textrm{train}}$, rồi `fillna(0)` | San bằng thang đo cho SGD và phạt $\ell_2$; $0 =$ trung bình huấn luyện | Tính $\hat{\mu}, \hat{s}$ trên toàn bảng làm rò rỉ phân phối kiểm định/kiểm tra |

<!--en:a15be92c-->
| **Biến hạng mục** | `get_dummies(dummy_na=True)` + `reindex` | Chỉ báo nhị phân mỗi hạng mục + cột `_nan` riêng ($345$ cột) | Bảo toàn thông tin khuyết (ví dụ `PoolQC = NaN` nghĩa là không có bể bơi) |

<!--en:30d66bd0-->
| **Lựa chọn mô hình** | Kiểm định chéo 5 khối dùng chung (`k_fold`) | Trung bình trên $5$ tập kiểm định ($292$ nhà/khối); hiệu số ghép cặp | Một tập lẻ $292$ nhà dao động vài phần trăm; MLP không điều chuẩn bị quá khớp ($0.16$) |

<!--en:390074be-->
| **Nộp kết quả** | Huấn luyện lại với `wd = best` trên đủ $1{,}460$ nhà | $\hat{y} = \exp(\hat{z} + \bar{z}_{\textrm{train}})$ khôi phục thang đô la | Lỗi huấn luyện của mô hình huấn luyện lại không phải ước lượng khái quát hóa hợp lệ |
