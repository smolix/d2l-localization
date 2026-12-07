<!--en:b65ff061-->
# Tiền xử lý dữ liệu

<!--en:ac629468-->
Cho tới lúc này, chúng ta mới chỉ làm việc với dữ liệu giả lập nằm sẵn trong các tensor có đúng kích thước và kiểu dữ liệu theo yêu cầu. Tuy nhiên, để áp dụng học sâu trong thực tế, ta phải trích xuất dữ liệu lộn xộn lưu ở đủ loại định dạng tệp khác nhau rồi tiền xử lý chúng thành các tensor số sạch sẽ. Biến một bảng bản ghi thô thành các tensor sẵn sàng đưa vào mô hình đòi hỏi nhiều phán đoán thống kê hơn hẳn vẻ giản dị của từ *tiền xử lý*.

<!--en:ce41a30d-->
Hãy xét ví dụ xuyên suốt mục này: một bảng dữ liệu nhỏ gồm mười giao dịch bán nhà ở, ghi lại số phòng (`NumRooms`), vật liệu lợp mái (`RoofType`), diện tích sàn tính bằng foot vuông (`Area`) và giá bán tính bằng đô la (`Price`). Tuy nhỏ gọn, bảng này bộc lộ đủ ba rào cản ngăn ta đưa trực tiếp dữ liệu dạng bảng thô vào mạng nơ-ron:

<!--en:aff6de83-->
1. **Giá trị khuyết:** ba trong mười căn nhà bị khuyết số phòng và bốn căn bị khuyết loại mái.

<!--en:c8d5ad2d-->
2. **Trường văn bản hạng mục:** loại mái được ghi bằng chữ (`Slate` hoặc `Tile`), trong khi mạng nơ-ron chỉ tính toán thuần túy trên các con số.

<!--en:aee723ce-->
3. **Thang đo không tương xứng:** giá trị số của diện tích sàn tính bằng foot vuông lớn hơn số lượng phòng xấp xỉ $500$ lần.

<!--en:466b0b25-->
Mỗi rào cản đều đòi hỏi một lựa chọn thống kê rõ ràng: loại bỏ các hàng chưa đầy đủ sẽ vứt đi phần lớn bảng dữ liệu, mã hóa các loại mái không có thứ tự thành `0, 1, 2` sẽ bịa ra một quan hệ thứ tự giả tạo, còn giữ nguyên diện tích không chuẩn hóa sẽ khiến nó lấn át hoàn toàn khoảng cách và gradient. Thư viện [pandas](https://pandas.pydata.org/) :cite:`McKinney.2010` là công cụ tiêu chuẩn của Python cho dữ liệu dạng bảng; dưới đây ta sẽ đi qua toàn bộ quy trình tiền xử lý trong :numref:`fig_pandas_pipeline`, biến một tệp CSV thô thành các tensor đặc trưng và mục tiêu kiểu `float32`.

<!--en:d1256220-->
![Từ tệp dữ liệu đến các tensor. `read_csv` nạp tệp văn bản vào một DataFrame còn chỗ khuyết và các cột chữ; điền khuyết, mã hóa và co giãn thang đo biến mọi ô thành giá trị số; `to_numpy` chuyển kết quả sang framework thành hai tensor `X` và `y`.](../img/pandas-pipeline.svg)

<!--en:0bec74d9-->
Ta bắt đầu bằng cách nhập `pandas` dưới bí danh quen thuộc `pd`, mô-đun `os` của Python để xử lý đường dẫn tệp, cùng framework học sâu của ta (cần dùng ở bước cuối khi chuyển bảng đã làm sạch sang tensor).

<!--en:40c8182f-->
Giống như ở mục trước, mô-đun mảng của MXNet được nhập dưới tên `mnp` để `np` tiếp tục chỉ NumPy tiêu chuẩn.

<!--en:6377cb64-->
## Nạp và kiểm tra dữ liệu

<!--en:8de79155-->
### Tệp CSV

<!--en:85dceda1-->
Các tệp *giá trị phân tách bằng dấu phẩy* (CSV) lưu dữ liệu dạng bảng dưới dạng văn bản thuần túy, với tên các cột ở dòng đầu tiên và mỗi bản ghi phân tách bằng dấu phẩy trên một dòng tiếp theo. Ta ghi tập dữ liệu mười căn nhà của mình vào `../data/house_tiny.csv`, trong đó các trường trống nằm giữa hai dấu phẩy liên tiếp (chẳng hạn `,Tile,2100,290000`) biểu thị những giá trị không được ghi nhận:

<!--en:ac8cad5e-->
Gọi `pd.read_csv` sẽ phân tích cú pháp tệp này thành một *DataFrame* của pandas, tức một bảng hai chiều gồm các cột có tên và có kiểu dữ liệu cùng chỉ số hàng ($0$ đến $9$) dọc theo lề trái:

<!--en:1a5030b3-->
Hãy để ý rằng `pandas` đã tự động thay mọi trường trống (cũng như các ký hiệu chuẩn như `NA`) bằng `NaN` (*not a number* – không phải số), giá trị đánh dấu đặc trưng cho một *giá trị khuyết*.

<!--en:e795d840-->
### Kiểu dữ liệu và thống kê tóm tắt

<!--en:10599656-->
Trước khi chỉnh sửa một tập dữ liệu vừa nạp, hãy kiểm tra số hàng, số cột, số lượng phần tử không khuyết và các kiểu dữ liệu được suy ra bằng `data.info()`:

<!--en:a16d9825-->
Trong số $10$ hàng, `Area` và `Price` đầy đủ hoàn toàn (`int64`), `NumRooms` có $7$ mục quan sát được (`float64`) và `RoofType` có $6$ mục (`str`, hoặc `object` ở các phiên bản pandas cũ hơn). Lưu ý rằng `NumRooms` đếm số phòng nguyên nhưng lại được nâng lên `float64`: theo chuẩn IEEE 754, `NaN` là một mẫu bit dấu phẩy động, nên các mảng số nguyên tiêu chuẩn không thể biểu diễn phần tử khuyết.

<!--en:d878a275-->
Đối với các cột số, `data.describe()` báo cáo số lượng quan sát, trung bình, độ lệch chuẩn mẫu (`std`), giá trị nhỏ nhất, các tứ phân vị và giá trị lớn nhất trên những mục quan sát được:

<!--en:4962ecbc-->
`NumRooms` trải từ $2$ đến $5$ (trung bình $3.29$), trong khi `Area` trải từ $850$ đến $2{,}600$ foot vuông (trung bình $1{,}654$) và `Price` từ $\$127{,}500$ đến $\$375{,}000$.

<!--en:d133bad8-->
### Tách đầu vào và mục tiêu

<!--en:23501e3d-->
Trong học có giám sát, ta dự đoán một cột *mục tiêu* (hay *nhãn*) được chỉ định, ở đây là `Price`, từ các cột *đầu vào* (*đặc trưng*) còn lại (`NumRooms`, `RoofType`, `Area`). Tách riêng đặc trưng khỏi mục tiêu ngay từ đầu giúp ngăn các bước biến đổi đặc trưng về sau chạm tới hoặc làm rò rỉ thông tin mục tiêu. Dùng lát cắt theo vị trí đánh số từ $0$ qua `.iloc`, biểu thức `data.iloc[:, :3]` chọn ba cột đầu tiên và `data.iloc[:, 3]` chọn cột thứ tư:

<!--en:f2898d23-->
Cắt lát theo vị trí tuy ngắn gọn, nhưng trong các quy trình vận hành thực tế, chỉ cần một cột CSV được chèn thêm hoặc đổi thứ tự là `data.iloc[:, 3]` sẽ âm thầm lấy nhầm mục tiêu; chọn theo tên cột (`targets = data['Price']` và `inputs = data.drop(columns='Price')`) sẽ tránh được rủi ro này (Bài tập 1).

<!--en:6f99219b-->
## Làm sạch và mã hóa

<!--en:5e41f017-->
### Giá trị khuyết

<!--en:bfbfb570-->
Giá trị khuyết xuất hiện thường xuyên khi cảm biến mất tín hiệu, người trả lời khảo sát bỏ qua câu hỏi hoặc hồ sơ lịch sử không được ghi chép. Nối chuỗi `.isna()` với `.sum()` giúp đếm số phần tử khuyết trên từng cột (`True` được tính là $1$):

<!--en:46ff9ca1-->
Có ba chiến lược xử lý tiêu chuẩn, mỗi chiến lược mang một sự đánh đổi thống kê riêng (:numref:`fig_pandas_missing`):

<!--en:1512aa37-->
* **Loại bỏ** xóa mọi hàng (hoặc cột) có chứa giá trị khuyết. Cách này rất dễ lập trình nhưng làm mất dữ liệu và gây chệch mẫu còn lại bất cứ khi nào dữ liệu không bị khuyết hoàn toàn ngẫu nhiên (chẳng hạn nếu các căn hộ studio thường bỏ trống thông tin số phòng nhiều hơn mức bình thường).

<!--en:b41df4a5-->
* **Điền khuyết** thay thế mỗi giá trị `NaN` bằng một ước lượng như trung bình hoặc trung vị của cột, giữ lại toàn bộ các hàng nhưng đánh đổi bằng việc đưa vào các giá trị xấp xỉ làm giảm độ phân tán biểu kiến của cột.

<!--en:34d313dd-->
* **Biến chỉ báo khuyết** kết hợp điền khuyết với một cột nhị phân ($0/1$) bổ sung ghi lại *liệu* từng phần tử ban đầu có bị khuyết hay không, cho phép mô hình khai thác tính chất khuyết mang thông tin (ví dụ nếu việc không khai báo số phòng chủ yếu xảy ra ở các dinh thự hạng sang) với chi phí chỉ thêm một đặc trưng cho mỗi cột được điền khuyết.

<!--en:31a6c28a-->
![Ba cách xử lý số phòng bị khuyết trên bốn hàng đầu tiên của `NumRooms`. Loại bỏ sẽ xóa cả hàng. Điền khuyết thay bằng trung bình của bảy giá trị quan sát được, $23/7 \approx 3.29$. Biến chỉ báo khuyết điền cùng giá trị trung bình đó và thêm một cột ghi lại vị trí từng bị trống.](../img/pandas-missing.svg)

<!--en:39da6f9d-->
Trên bảng mười căn nhà của ta, phép xóa hàng (`inputs.dropna()`) để lại rất ít dữ liệu:

<!--en:da798ae3-->
Xóa các hàng chưa đầy đủ làm mất tới $6$ trên $10$ căn nhà ($60\%$ tập dữ liệu), vì vậy ta chọn điền khuyết. Gọi `inputs.fillna(inputs.mean(numeric_only=True))` sẽ thay mỗi giá trị số `NaN` bằng trung bình của các mục quan sát được trên cột đó (nên ưu tiên trung vị khi có điểm ngoại lai làm lệch trung bình), đồng thời giữ nguyên cột văn bản `RoofType` cho bước xử lý hạng mục tiếp theo:

<!--en:70c74629-->
Các hàng $1$, $4$ và $8$ nay nhận giá trị $23/7 \approx 3.285714$, tức trung bình của bảy số phòng quan sát được. Tất nhiên không ngôi nhà thực tế nào có $3.29$ phòng; giá trị trung bình điền vào đóng vai trò như một giá trị giữ chỗ trung tính về mặt thống kê.

<!--en:787d4116-->
### Đặc trưng hạng mục

<!--en:8bb77bde-->
Nếu tính cả các mục bị khuyết như một trạng thái riêng biệt, `RoofType` rơi vào ba hạng mục không có thứ tự: `Slate`, `Tile` hoặc `NaN`. Việc gán các mã số nguyên đơn lẻ như $\textrm{Slate} = 0$, $\textrm{Tile} = 1$ và $\textrm{missing} = 2$ sẽ buộc mọi tổ hợp tuyến tính của các đặc trưng phải xem `Tile` nằm chính giữa `Slate` và mái chưa ghi nhận, áp đặt một khoảng cách và thứ tự giả tạo.

<!--en:8b5673cf-->
*Mã hóa one-hot* (*mã hóa biến giả*) tránh cái bẫy này bằng cách thay một cột gồm $k$ hạng mục bằng $k$ cột chỉ báo nhị phân ($0/1$), đặt phần tử của hạng mục đang kích hoạt bằng $1.0$ và $k - 1$ phần tử còn lại bằng $0.0$. Trong `pandas`, hàm `pd.get_dummies` mã hóa toàn bộ các cột chuỗi/hạng mục trong khi giữ nguyên các cột số; `dummy_na=True` thêm cột chỉ báo khuyết tường minh `RoofType_nan`, còn `dtype=float` lưu các số thực $0.0/1.0$ thay vì kiểu Boole:

<!--en:cc29cb56-->
Ở mọi hàng, tổng của `RoofType_Slate`, `RoofType_Tile` và `RoofType_nan` luôn bằng $1.0$ (khiến một cột trở nên dư thừa khi đi kèm hệ số điều chỉnh chặn; tương tự, một cột hai trạng thái không có giá trị khuyết chỉ cần một biến chỉ báo $0/1$ duy nhất). Mã hóa one-hot phù hợp khi số lượng hạng mục vừa phải, còn những cột có tới hàng chục nghìn hạng mục (như mã bưu chính, định danh người dùng hoặc từ vựng) sẽ được ánh xạ sang các *embedding* gọn nhẹ có thể học được (:numref:`sec_rnn`).

<!--en:17fe6280-->
## Co giãn thang đo và chuyển đổi sang tensor

<!--en:06d1b556-->
### Chuẩn hóa

<!--en:93ec79f7-->
Mặc dù mọi cột trong `inputs` lúc này đều đã là số, `NumRooms` và `Area` vẫn nằm trên hai thang đo không tương thích nhau: ở đơn vị gốc, mức chênh lệch $2$ phòng lại có giá trị số nhỏ hơn $3$ foot vuông. Diện tích chưa co giãn sẽ lấn át hoàn toàn khoảng cách Euclid và các số hạng phạt trọng số; hơn nữa, như ta sẽ thấy trong :numref:`sec_linear_scratch` và :numref:`chap_optimization`, chênh lệch thang đo nhiều bậc độ lớn sẽ kéo bề mặt mất mát thành những thung lũng hẹp làm chậm quá trình hạ gradient.

<!--en:bae88d00-->
*Chuẩn hóa* (*chuẩn hóa điểm z*) đưa các đặc trưng liên tục về chung một thang đo bằng cách ánh xạ mỗi phần tử $x$ sang

<!--en:91bd0bce-->
trong đó $\mu$ là trung bình mẫu của cột và $\sigma = \sqrt{\frac{1}{n-1}\sum_{i=1}^n (x_i - \mu)^2}$ là độ lệch chuẩn mẫu của nó (mẫu số hiệu chỉnh Bessel $n - 1$ sẽ được suy dẫn trong :numref:`sec_prob`). Mọi cột sau khi chuẩn hóa đều có trung bình bằng $0$ và độ lệch chuẩn bằng $1$, đo các quan sát theo đơn vị độ lệch chuẩn phi thứ nguyên bất kể diện tích ban đầu được ghi bằng foot vuông hay mét vuông. Vì các cột chỉ báo one-hot của ta vốn đã nằm trong $\{0, 1\}$, ta chỉ chuẩn hóa `['NumRooms', 'Area']`:

<!--en:6aa7ee4b-->
Hàng $6$ ($5$ phòng, $2{,}600$ foot vuông) nay có giá trị $(1.89, 1.70)$, tức cao hơn mức trung bình khoảng $1.7$ đến $1.9$ độ lệch chuẩn trên cả hai chiều, trong khi ba số phòng được điền bằng trung bình ở các hàng $1$, $4$ và $8$ nằm đúng tại $0.0$. Hãy chú ý hệ quả phụ thể hiện trong :numref:`fig_pandas_imputation_spread`: việc đặt ba hàng điền khuyết tại $\mu$ cộng thêm không vào tử số của $\sigma$ trong khi làm tăng $n$ từ $7$ lên $10$, khiến độ lệch chuẩn của số phòng co lại từ $1.11$ xuống $0.91$ và thổi phồng các điểm $z$ quan sát được (từ $1.54$ lên $1.89$ ở hàng $6$).

<!--en:4b779329-->
![Số phòng trước và sau khi điền khuyết bằng trung bình. Ba giá trị được điền (màu cam) đều rơi đúng vào trung bình $\mu$ của bảy giá trị quan sát được, khiến cột dữ liệu ít phân tán hơn so với dữ liệu gốc: độ lệch chuẩn giảm từ $1.11$ xuống $0.91$.](../img/pandas-imputation-spread.svg)

<!--en:d1b9fb70-->
Có một nguyên tắc phương pháp luận tối quan trọng bất cứ khi nào chia tập dữ liệu thành *tập huấn luyện* và *tập kiểm tra*: **mọi thống kê tiền xử lý, bao gồm trung bình hoặc trung vị dùng để điền khuyết, bộ từ vựng hạng mục và cặp tham số chuẩn hóa $(\mu, \sigma)$, đều phải được ước lượng độc quyền trên tập huấn luyện** rồi áp dụng giữ nguyên sang tập kiểm tra (:numref:`fig_pandas_leakage`). Việc ước lượng thống kê trên toàn bộ dữ liệu gộp sẽ làm rò rỉ thông tin từ phần kiểm tra tách riêng sang quá trình huấn luyện (*rò rỉ dữ liệu*) và thổi phồng điểm đánh giá trên tập kiểm tra; ta sẽ thực thi nghiêm ngặt quy tắc này trên bài toán chuẩn dự đoán giá bất động sản đầy đủ trong :numref:`sec_kaggle_house` (xem thêm Bài tập 4).

<!--en:ade36895-->
![Thứ tự giữa ước lượng thống kê và chia tách dữ liệu. (a) Thống kê ước lượng trên toàn bộ các hàng đã nhìn thấy trước tập kiểm tra, khiến điểm kiểm tra trở nên lạc quan quá mức. (b) Thống kê chỉ ước lượng trên phần huấn luyện rồi áp dụng giữ nguyên cho cả hai phần giúp tập kiểm tra hoàn toàn chưa được nhìn thấy.](../img/pandas-leakage-split.svg)

<!--en:086d9872-->
### Chuyển đổi sang tensor

<!--en:8ece07d9-->
Cuối cùng, `.to_numpy(dtype='float32')` trích xuất các cột đã làm sạch thành mảng NumPy dấu phẩy động 32-bit liên tiếp (hạ kiểu từ `float64` mặc định của pandas), sẵn sàng đưa vào hàm khởi tạo tensor của framework (:numref:`sec_ndarray`):

<!--en:d59833f0-->
Ma trận đặc trưng `X` có kích thước `(10, 5)` ($10$ căn nhà nhân với $2$ đặc trưng số đã chuẩn hóa cộng $3$ biến chỉ báo loại mái) và vector mục tiêu `y` có kích thước `(10,)`, cả hai đều ở kiểu `float32`. Các quy trình dữ liệu thực tế thường phải kết nối nhiều bảng quan hệ và sàng lọc bản ghi lỗi hoặc mã đánh dấu đặc biệt (chẳng hạn `-9999` cho tọa độ chưa biết) trước khi tới bước này; một khi đã lắp ghép xong thành ma trận thiết kế $\mathbf{X}$, dữ liệu sẽ chảy thẳng vào các phép toán đại số tuyến tính của mục kế tiếp.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:ce69806d-->
Các tập dữ liệu dạng bảng trong thực tế hầu như luôn đi kèm giá trị khuyết, trường văn bản hạng mục và các cột số đo trên những thang đo chênh lệch rất lớn, trong khi mạng nơ-ron đòi hỏi các tensor `float32` sạch sẽ. Với `pandas`, ta nạp tệp CSV vào DataFrame bằng `read_csv`, kiểm tra kiểu cột, số lượng giá trị khuyết và phân phối giá trị bằng `info()` cùng `describe()`, đồng thời tách cột mục tiêu khỏi các đặc trưng đầu vào ngay từ đầu. Giá trị khuyết có thể được xử lý bằng cách loại bỏ, điền khuyết (như lấp các khoảng trống số bằng trung bình hoặc trung vị của tập huấn luyện) hoặc thêm các cột chỉ báo khuyết. Các cột hạng mục không có thứ tự được chuyển thành các cột chỉ báo nhị phân ($0/1$) thông qua mã hóa one-hot (`get_dummies`) để tránh bịa ra thứ tự số giả tạo, còn các cột số liên tục được chuẩn hóa về trung bình không và phương sai đơn vị ($x \mapsto (x - \mu)/\sigma$) bằng các thống kê chỉ tính riêng trên phần huấn luyện. Cuối cùng, `.to_numpy(dtype='float32')` bắc cầu trực tiếp từ DataFrame đã làm sạch sang các tensor của framework học sâu.

<!--en:2294243a-->
## Bài tập

<!--en:9dff5489-->
1. [code] **Chọn cột theo tên so với theo vị trí.** Trong mục này, ta đã tách `data` thành đặc trưng và mục tiêu theo vị trí số nguyên bằng `data.iloc[:, :3]` và `data.iloc[:, 3]`. Giả sử một phiên bản cập nhật của `house_tiny.csv` chèn thêm cột mới `YearBuilt` vào giữa `Area` và `Price`.
    1. Cách tách theo vị trí `data.iloc[:, :3]` và `data.iloc[:, 3]` sẽ đưa những cột nào vào `inputs` và `targets` trên tệp đã cập nhật? Liệu có dòng mã nào tiếp theo trong mục này phát sinh ngoại lệ không, hay toàn bộ quy trình sẽ âm thầm huấn luyện mô hình dự đoán sai mục tiêu?
    1. Hãy viết lại bước tách đặc trưng/mục tiêu bằng tên cột (chẳng hạn qua `data['Price']` và `data.drop(...)`) sao cho `targets` luôn trích xuất đúng `Price` còn `inputs` giữ lại tất cả các cột khác, bất kể thứ tự cột hay những đặc trưng mới được thêm vào. Hãy tham khảo tài liệu hướng dẫn người dùng pandas về [đánh chỉ số và chọn dữ liệu](https://pandas.pydata.org/docs/user_guide/indexing.html) để biết chi tiết.

<!--en:cf8fb6ba-->
1. [code] **So sánh các chiến lược điền khuyết.** Hãy điền các mục bị khuyết trong `NumRooms` theo ba phương án khác nhau: (i) điền bằng trung bình, (ii) điền bằng trung vị và (iii) điền bằng trung bình kèm thêm cột chỉ báo nhị phân `NumRooms_isna`.
    1. Đối với cả hai phương án điền trung bình và điền trung vị, hãy tính trung bình mẫu cùng độ lệch chuẩn mẫu của cột `NumRooms` sau khi điền, so sánh chúng với trung bình và độ lệch chuẩn của $7$ giá trị quan sát ban đầu, đồng thời giải thích vì sao độ lệch chuẩn lại biến đổi theo chiều hướng đó.
    1. Giả sử trong một tập dữ liệu bất động sản lớn hơn, `NumRooms` không được khai báo chủ yếu ở các biệt thự hạng sang. Nếu chỉ điền khuyết bằng trung bình, mô hình sẽ nhìn thấy số phòng bằng bao nhiêu cho những biệt thự đó? Hãy giải thích cách một mô hình tuyến tính (dự đoán giá bằng tổng có trọng số của các cột đầu vào cộng với hệ số điều chỉnh) có thể sử dụng cột chỉ báo `NumRooms_isna` bổ sung để bù lại mức đánh giá thấp có hệ thống ấy.
    1. Hãy nêu rõ giả định thống kê mà từng cách xử lý trong ba cách (loại bỏ, chỉ điền trung bình và điền khuyết kèm biến chỉ báo) đặt ra đối với cơ chế gây khuyết dữ liệu.

    *Phỏng theo Kaggle Learn, [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning), Bài tập 2.*

<!--en:ff4bddec-->
1. **Đặc trưng hạng mục có số lượng giá trị lớn.** Mã hóa one-hot mở rộng một cột hạng mục gồm $k$ giá trị phân biệt thành $k$ cột nhị phân (hoặc $k + 1$ khi đặt `dummy_na=True`).
    1. Giả sử một bảng gồm $n = 10^6$ căn nhà có cột `ZipCode` chứa $k = 10^4$ mã bưu chính phân biệt và không có giá trị khuyết. Hãy tính xem ma trận mã hóa one-hot thu được chiếm bao nhiêu gigabyte nếu lưu ở dạng đặc bằng số dấu phẩy động 64-bit (`float64`), và cho biết tỷ lệ phần tử khác không của nó là bao nhiêu.
    1. Giả sử bảng dữ liệu còn có thêm cột `ListingID` chứa một chuỗi định danh duy nhất cho từng hàng một. Hãy so sánh ba cách xử lý `ListingID`: (i) mã hóa one-hot, (ii) ánh xạ mỗi định danh sang một vector embedding học được và (iii) loại bỏ hoàn toàn cột này. Dưới mỗi cách xử lý, mô hình có thể học được điều gì từ `ListingID` mà tổng quát hóa được sang một căn nhà mới đăng bán có `ListingID` chưa từng xuất hiện trong tập huấn luyện? Bạn nên chọn cách nào?

    *Phỏng theo Kaggle Learn, [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning), Bài tập 3.*

<!--en:25e0610d-->
1. [code] **Định lượng hiện tượng rò rỉ dữ liệu.** Trong phần bài học chính, ta đã điền khuyết cột `NumRooms` và chuẩn hóa `NumRooms` cùng `Area` bằng trung bình mẫu và độ lệch chuẩn mẫu tính trên toàn bộ $10$ hàng. Bây giờ hãy chia `data` thành tập huấn luyện gồm $8$ hàng đầu tiên (`data.iloc[:8]`) và tập kiểm tra gồm $2$ hàng cuối cùng (`data.iloc[8:]`).
    1. Hãy chạy lại quy trình tiền xử lý sao cho giá trị trung bình dùng để điền khuyết và cặp tham số chuẩn hóa ($\mu$ và $\sigma$) chỉ được tính *độc quyền trên $8$ hàng huấn luyện*, rồi dùng nguyên các tham số huấn luyện đó để điền khuyết và chuẩn hóa cả phần huấn luyện lẫn phần kiểm tra. Hãy so sánh các hàng kiểm tra đã chuẩn hóa thu được với kết quả khi tính $\mu$ và $\sigma$ từ cả $10$ hàng.
    1. Hãy giải thích chính xác thông tin nào về các căn nhà kiểm tra tách riêng đã bị rò rỉ vào các đặc trưng huấn luyện khi làm theo công thức tính trên toàn bảng.
    1. Giả sử một đặc trưng hạng mục hoặc đặc trưng số tình cờ nhận giá trị không đổi trên toàn bộ các hàng huấn luyện (khiến độ lệch chuẩn huấn luyện của nó bằng $\sigma = 0$), nhưng lại biến thiên trên các hàng kiểm tra. Công thức chuẩn hóa chỉ dựa trên tập huấn luyện $(x - \mu)/\sigma$ sẽ sinh ra kết quả gì trên phần huấn luyện và phần kiểm tra, và một quy trình tiền xử lý bền vững cần xử lý các đặc trưng có phương sai bằng không như thế nào?

<!--en:c257ee4f-->
[Thảo luận](https://d2l.discourse.group/t/28)

<!--en:57ef34d9-->
[Thảo luận](https://d2l.discourse.group/t/29)

<!--en:0803c89b-->
[Thảo luận](https://d2l.discourse.group/t/195)

<!--en:f86cdb85-->
[Thảo luận](https://d2l.discourse.group/t/17967)

<!--en:c5c7fd28-->
Từ dữ liệu bảng thô đến các tensor sạch<br>**kiểm tra lược đồ · cơ chế khuyết dữ liệu · mã hóa one-hot · chuẩn hóa điểm z · rò rỉ dữ liệu**

<!--en:23c7040f-->
::: {.slide title="Vì sao dữ liệu bảng thô không thể đưa thẳng vào mạng nơ-ron"}

<!--en:28312297-->
[Quy trình tiền xử lý]{.kicker}

<!--en:50bae54b-->
- **Kiểu dữ liệu không đồng nhất và ô khuyết:** Các tệp CSV thực tế trộn lẫn các cột số (`int64`, `float64`), chuỗi văn bản hạng mục (`"Slate"`, `"Tile"`) và các ô chưa ghi nhận `NaN`, trong khi các nhân tính toán tensor đòi hỏi vùng đệm dấu phẩy động đặc và đồng nhất.

<!--en:c02a3a12-->
- **Thang đo không tương xứng:** Trong tập dữ liệu giá nhà của ta, `Area` ($\sim 10^3\text{ sq ft}$) lớn hơn `NumRooms` ($\sim 10^0$) khoảng $500\times$, làm méo khoảng cách và gradient nếu không co giãn thang đo.

<!--en:914ad08b-->
- **Phán đoán thống kê chứ không phải thủ tục máy móc:** Mọi lựa chọn tiền xử lý (xóa hay điền khuyết `NaN`, mã hóa số nguyên hay one-hot, chuẩn hóa trên toàn bảng hay chỉ trên tập huấn luyện) đều áp đặt một giả định thống kê tường minh lên những gì mô hình phía sau có thể học được.

<!--en:154cefe4-->
::: {.slide title="Nạp các bản ghi CSV thô vào DataFrame" layout="tall-output"}

<!--en:3f392d64-->
[Nạp dữ liệu dạng bảng]{.kicker}

<!--en:943e21a3-->
- **Lưu trữ bảng bằng văn bản thuần túy:** Tệp giá trị phân tách bằng dấu phẩy (CSV) lưu mỗi bản ghi trên một dòng với các trường ngăn cách bởi dấu phẩy; trường rỗng nằm giữa hai dấu phẩy liên tiếp (ví dụ `,Tile,2100,290000`) biểu thị số đo chưa được ghi nhận.

<!--en:324be320-->
- **Tự động nhận diện giá trị đánh dấu:** `pd.read_csv` phân tích tệp văn bản thành một `DataFrame` 2D gồm các cột có tên, có kiểu và thay các ô trống bằng `NaN` (*Not a Number*).

<!--en:c90e1699-->
- **Tập dữ liệu xuyên suốt (`house_tiny.csv`):** 10 giao dịch bán nhà ở ghi lại `NumRooms`, `RoofType`, diện tích sàn `Area` (sq ft) và giá bán `Price` ($).

<!--en:e8ae1235-->
::: {.slide title="Kiểm tra kiểu lược đồ và thống kê tóm tắt"}

<!--en:7722b2cd-->
[Khảo sát sơ bộ]{.kicker}

<!--en:862ac963-->
- **`data.info()` bộc lộ hiệu ứng IEEE 754:** Dù số phòng là số nguyên, `NumRooms` vẫn bị nâng lên `float64` vì mảng số nguyên tiêu chuẩn không thể biểu diễn mẫu bit dấu phẩy động `NaN`.

<!--en:7125bf5b-->
| Cột | Không rỗng | Kiểu dữ liệu | Vai trò tiền xử lý |

<!--en:39fc4178-->
| `NumRooms` | 7 / 10 | `float64` | Đặc trưng liên tục (3 ô `NaN`) |

<!--en:07564b2a-->
| `RoofType` | 6 / 10 | `str` | Đặc trưng hạng mục (4 ô `NaN`) |

<!--en:a7c3cb0d-->
| `Area` | 10 / 10 | `int64` | Đặc trưng liên tục (đầy đủ) |

<!--en:ec418802-->
| `Price` | 10 / 10 | `int64` | Nhãn mục tiêu có giám sát $y$ |

<!--en:a9351fa4-->
- **`data.describe()` phơi bày sự chênh lệch thang đo** trên các mục quan sát được ($\bar{x}_{\text{Area}} = 1{,}654\text{ sq ft}$ so với $\bar{x}_{\text{Rooms}} = 3.29$):

<!--en:f2899e05-->
::: {.slide title="Tách các đặc trưng đầu vào (X) khỏi nhãn mục tiêu (y) ngay từ đầu"}

<!--en:16837912-->
[Kỷ luật quy trình dữ liệu]{.kicker}

<!--en:1be0cf1d-->
- **Cô lập $y$ trước khi biến đổi $X$:** Hãy tách đặc trưng khỏi mục tiêu `Price` *trước khi* điền khuyết hay co giãn thang đo để thống kê của mục tiêu không bao giờ rò rỉ vào $\mathbf{X}$.

<!--en:1f4bdf0a-->
- **Chọn theo tên cột, không chọn theo vị trí:** `data.drop(columns='Price')` vẫn an toàn khi lược đồ dữ liệu đầu nguồn thay đổi, trong khi `.iloc[:, :3]` sẽ bị hỏng.

<!--en:f6a66b75-->
::: {.slide title="Chẩn đoán giá trị khuyết: vì sao xóa hàng lại nguy hiểm"}

<!--en:029aa6b8-->
[Dữ liệu khuyết]{.kicker}

<!--en:42124db4-->
- **Đếm ô khuyết (`isna().sum()`):** Tính tổng mặt nạ khuyết Boole theo từng cột (`NumRooms`: khuyết 3, `RoofType`: khuyết 4).

<!--en:97a15f12-->
- **Vì sao `dropna()` thất bại trong thực tế:**
  1. **Phá hủy cỡ mẫu:** Xóa các hàng chưa đầy đủ (`inputs.dropna()`) chỉ giữ lại **4 trên 10 căn nhà**, vứt bỏ tới $60\%$ tập dữ liệu.
  2. **Độ chệch chọn mẫu:** Bất cứ khi nào giá trị *không* bị khuyết hoàn toàn ngẫu nhiên (chẳng hạn căn hộ studio hay dinh thự hạng sang thường bỏ trống số phòng nhiều hơn), việc xóa hàng sẽ làm chệch mẫu còn lại.

<!--en:1897840c-->
::: {.slide title="Điền khuyết số và đặc trưng chỉ báo khuyết" layout="tall-output"}

<!--en:4346bc26-->
[Chiến lược điền khuyết]{.kicker}

<!--en:6c7ea474-->
- **Điền trung bình / trung vị:** Thay các ô số `NaN` bằng $\mu_{\text{Rooms}} \approx 3.29$, nhưng việc dồn các hàng điền khuyết vào đúng $\mu$ sẽ làm co độ phân tán mẫu $\sigma$ ($1.11 \to 0.91$).

<!--en:c4fe4c52-->
- **Biến chỉ báo khuyết (`is_na`):** Thêm cờ nhị phân $0/1$ giúp trọng số tuyến tính dịch chuyển dự đoán khi bản thân việc thiếu số liệu cũng mang tín hiệu (ví dụ ở các dinh thự hạng sang).

<!--en:cb211df0-->
::: {.slide title="Mã hóa đặc trưng hạng mục thành các vector one-hot trực giao"}

<!--en:5d81bef2-->
[Biểu diễn hạng mục]{.kicker}

<!--en:66855c8b-->
- **Vì sao mã số nguyên thất bại trên các hạng mục không có thứ tự:** Gán $\textrm{Slate}=0, \textrm{Tile}=1, \textrm{missing}=2$ buộc mọi tầng tuyến tính $\mathbf{x}^\top \mathbf{w}$ phải xem `Tile` nằm chính giữa `Slate` và mái chưa ghi nhận, bịa ra thứ tự và khoảng cách giả tạo.

<!--en:09097672-->
- **Các vector cơ sở one-hot trong $\mathbb{R}^K$:** `pd.get_dummies(..., dummy_na=True, dtype=float)` mở rộng $K$ hạng mục thành $K$ cột $0/1$ trực giao (bao gồm `RoofType_nan` làm kênh báo khuyết riêng), đặt mọi hạng mục cách đều nhau một khoảng cách Euclid bằng $\sqrt{2}$.

<!--en:82d11788-->
::: {.slide title="Bảng one-hot mở rộng và giới hạn khi số lượng hạng mục lớn"}

<!--en:5d81bef2-2-->
[Biểu diễn hạng mục]{.kicker}

<!--en:bbab1b72-->
- **Bất biến tổng hàng:** Trên mọi hàng, `Slate + Tile + nan = 1.0`, đặt các hạng mục tại những đỉnh góc trực giao của $\mathbb{R}^K$.

<!--en:26c8db4b-->
- **Giới hạn khi số hạng mục lớn:** Với $K = 50{,}000$ mã bưu chính hoặc token, các vector one-hot chứa tới $99.99\%$ số không; hãy dùng **embedding** học được $\mathbf{E} \in \mathbb{R}^{K \times d}$ ($d \ll K$) để thay thế.

<!--en:50b159e5-->
::: {.slide title="Bảng one-hot mở rộng (tiếp)"}

<!--en:78544ca5-->
[Mã hóa one-hot trong mã nguồn]{.kicker}

<!--en:812643a6-->
`pd.get_dummies` đi kèm `dummy_na=True` cấp cho mỗi hạng mục của `RoofType`, kể cả `NaN`, một cột $0/1$ riêng:

<!--en:eedb1bec-->
::: {.slide title="Co giãn đặc trưng: vì sao đơn vị chưa chuẩn hóa làm méo bài toán tối ưu"}

<!--en:0cbb6873-->
[Chuẩn hóa]{.kicker}

<!--en:d80d0a60-->
- **Lệch đơn vị đo:** Ở đơn vị gốc, $\Delta\text{Area} = 3\text{ sq ft}$ lại lấn át $\Delta\text{NumRooms} = 2\text{ rooms}$, làm méo khoảng cách Euclid, suy giảm trọng số $L_2$ và gradient.

<!--en:416262fe-->
- **Thung lũng có số điều kiện xấu:** Chênh lệch thang đo $500\times$ kéo giãn ma trận Hesse của hàm mất mát $\nabla^2 \mathcal{L}$, buộc hạ gradient phải đi dích dắc với tốc độ học cực nhỏ.

<!--en:8bdbd096-->
- **Chuẩn hóa điểm z** quy tâm từng cột liên tục về **trung bình $0$** và **phương sai đơn vị ($1$)**:
  $$z_i = \frac{x_i - \mu}{\sigma}, \qquad \sigma = \sqrt{\frac{1}{n-1}\sum_{i=1}^n (x_i - \mu)^2}$$

<!--en:15459e60-->
::: {.slide title="Chuẩn hóa đặc trưng liên tục trong khi giữ nguyên các biến chỉ báo nhị phân"}

<!--en:bb0c84a3-->
[Chuẩn hóa trong mã nguồn]{.kicker}

<!--en:fdf2f195-->
- **Chỉ co giãn các đặc trưng liên tục:** Ta chuẩn hóa `['NumRooms', 'Area']` nhưng giữ nguyên các cột one-hot `RoofType_*` trên $\{0.0, 1.0\}$ để bảo toàn ngữ nghĩa hiện diện/vắng mặt nhị phân.

<!--en:51435f5d-->
- **Diễn giải điểm $z$:** Hàng 6 (5 phòng, $2{,}600\text{ sq ft}$) ánh xạ thành $(+1.89, +1.70)$, cho thấy căn nhà nằm cao hơn mức trung bình $\approx 1.7\text{--}1.9\sigma$ trên cả hai chiều.

<!--en:c9a33a59-->
- **Các mục điền khuyết ánh xạ về $0$:** Các hàng 1, 4 và 8 đã được điền bằng $\mu_{\text{Rooms}}$, nên số phòng chuẩn hóa của chúng bằng đúng $0.0$.

<!--en:2fbd5b98-->
::: {.slide title="Chuẩn hóa đặc trưng liên tục (tiếp)"}

<!--en:e7dff884-->
[Bảng sau khi chuẩn hóa]{.kicker}

<!--en:e427e2e3-->
`NumRooms` và `Area` nay chứa điểm $z$; các biến chỉ báo `RoofType_*` giữ nguyên giá trị $0/1$:

<!--en:74bfef84-->
::: {.slide title="Nguyên tắc vàng của tiền xử lý: ước lượng trên tập huấn luyện, áp dụng sang tập kiểm tra"}

<!--en:f4309661-->
[Bất biến phương pháp luận]{.kicker}

<!--en:f153de7e-->
- **Rò rỉ xảy ra như thế nào:** Tính trung bình điền khuyết, lược đồ hạng mục hoặc $(\mu, \sigma)$ trên toàn bảng trước khi chia tách sẽ làm rò rỉ thống kê phân phối của tập kiểm tra vào đặc trưng huấn luyện.

<!--en:b2a0f2ac-->
- **Chỉ ước lượng trên $\mathcal{D}_{\text{train}}$:** Cố định $(\mu_{\text{train}}, \sigma_{\text{train}})$ rồi áp dụng giữ nguyên cho $\mathcal{D}_{\text{val}}$ và $\mathcal{D}_{\text{test}}$.

<!--en:e553fc66-->
- **Chốt chặn phương sai bằng không:** Nếu $\sigma_{\text{train}} = 0$, hãy kẹp ngưỡng $\sigma \leftarrow \max(\sigma, \epsilon)$ để tránh phép chia cho không.

<!--en:8c492ec8-->
::: {.slide title="Kiểm tra khái niệm: phát hiện rò rỉ dữ liệu và lỗi mã hóa"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:ff3db804-->
Hãy chỉ ra lỗi thống kê hoặc lỗi hệ thống trong từng đoạn mã tiền xử lý sau:

<!--en:8ae1abc8-->
1. **Đoạn mã A:** Chuẩn hóa toàn bộ DataFrame `df[num] = (df[num] - df[num].mean()) / df[num].std()`, rồi mới chia `train, test = df.iloc[:800], df.iloc[800:]`.

<!--en:f41ce3e3-->
2. **Đoạn mã B:** Mã hóa `Neighborhood` (`"Downtown"`, `"Suburb"`, `"Rural"`) thành các số nguyên `0, 1, 2` trước khi đưa vào mô hình hồi quy tuyến tính $\hat{y} = \mathbf{x}^\top \mathbf{w} + b$.

<!--en:ab960894-->
3. **Đoạn mã C:** Gọi độc lập `pd.get_dummies(train_df)` và `pd.get_dummies(test_df)` khi `"Slate"` xuất hiện trong `train_df` nhưng không bao giờ xuất hiện trong `test_df`.

<!--en:557b98b6-->
**Đáp án:**

<!--en:357fefc8-->
1. **Rò rỉ dữ liệu:** Các hàng kiểm tra $800\ldots N$ đã tác động lên $\mu$ và $\sigma$. Phải tính `mu, sigma` chỉ trên `train`, sau đó mới biến đổi cả `train` lẫn `test` bằng bộ tham số huấn luyện đó.

<!--en:449bb554-->
2. **Áp đặt thứ tự khoảng cách sai:** Một trọng số duy nhất $w_{\text{neigh}}$ buộc $\hat{y}(\text{Suburb}) - \hat{y}(\text{Downtown}) = \hat{y}(\text{Rural}) - \hat{y}(\text{Suburb})$. Hãy dùng mã hóa one-hot để thay thế.

<!--en:c6f50498-->
3. **Lệch số chiều đặc trưng:** `test_df` sẽ thiếu cột `RoofType_Slate`, gây lỗi lệch kích thước (hoặc gióng sai trọng số) khi nhân ma trận. Cần gióng lại các cột của `test_df` theo đúng các cột của `train_df`.

<!--en:ee7b98bb-->
::: {.slide title="Bắc cầu từ DataFrame sạch sang các tensor float32 liên tiếp"}

<!--en:c7e41231-->
[Chuyển đổi sang tensor]{.kicker}

<!--en:fe14a989-->
- **Hạ kiểu `float64` $\to$ `float32`:** Pandas mặc định dùng số thực 64-bit (8 B) hoặc các cột trộn `bool`/`object`; `.to_numpy(dtype='float32')` giảm một nửa bộ nhớ (4 B) và khớp với kiểu trọng số của các tầng trên GPU.

<!--en:09027f43-->
::: {.slide title="Tóm tắt: từ bảng dữ liệu lộn xộn đến ma trận thiết kế sẵn sàng cho mô hình"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:54c2f27e-->
| Công đoạn tiền xử lý | Hàm cơ sở trong pandas / framework | Mục đích thống kê | Bất biến vận hành và chống rò rỉ |

<!--en:a8e48da4-->
| **Kiểm tra lược đồ và thang đo** | `df.info()`, `df.describe()` | Phát hiện nâng kiểu do `NaN`, cột chữ, chênh lệch thang đo | Kiểm tra phân phối và mã đánh dấu trước khi mô hình hóa |

<!--en:29abff42-->
| **Cô lập mục tiêu** | `df.drop(columns='Price')`, `df['Price']` | Tách ma trận thiết kế $\mathbf{X}$ khỏi nhãn mục tiêu $\mathbf{y}$ | Chọn theo tên cột, không dùng vị trí `.iloc` dễ vỡ |

<!--en:92d5bde1-->
| **Giá trị số bị khuyết** | `fillna(train_mean)` + cờ `isna()` | Giữ lại hàng không gây chệch chọn mẫu; nắm bắt tín hiệu khuyết | Chỉ ước lượng trung bình/trung vị điền khuyết trên **$\mathcal{D}_{\text{train}}$** |

<!--en:31b2cb67-->
| **Hạng mục không thứ tự** | `pd.get_dummies(..., dummy_na=True)` | Ánh xạ $K$ hạng mục sang các vector cơ sở trực giao trong $\mathbb{R}^K$ | Khóa lược đồ hạng mục trên **$\mathcal{D}_{\text{train}}$**; dùng embedding nếu $K \gg 10^2$ |

<!--en:eba388f1-->
| **Co giãn biến liên tục** | $(x - \mu_{\text{train}}) / \sigma_{\text{train}}$ | Cân bằng đơn vị đặc trưng ($\mu=0, \sigma=1$); cải thiện độ cong mất mát | Chỉ ước lượng $(\mu, \sigma)$ trên **$\mathcal{D}_{\text{train}}$**; giữ nguyên cột one-hot $0/1$ |

<!--en:cdf9598c-->
| **Khởi tạo tensor** | `tensor(df.to_numpy(dtype='float32'))` | Đóng gói các cột không đồng nhất thành vùng đệm `float32` liên tiếp | Kiểm tra kích thước đặc trưng `(N, D)` và mục tiêu `(N,)` |
