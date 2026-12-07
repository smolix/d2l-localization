<!--en:cf0ae197-->
# Notebook

<!--en:4b265849-->
Mọi mục bạn đã đọc từ đầu sách tới giờ đều đặt mã nguồn ngay cạnh lời giảng, với kết quả đầu ra của từng ô mã in ngay bên dưới. Trong lúc đọc, hẳn có lúc bạn muốn thử sửa một trong những ô đó: giảm tốc độ học, mở rộng một tầng mạng hoặc cắt còn một nửa dữ liệu huấn luyện để xem chuyện gì xảy ra. Cuốn sách này được viết ra chính là để phục vụ cách học ấy. Mỗi mục là một notebook Jupyter – một tài liệu duy nhất chứa trọn lời văn, công thức toán học, mã nguồn cùng kết quả thực thi, cho phép bạn chỉnh sửa và chạy thử từng ô một.

<!--en:222e5070-->
Chạy lẻ từng ô đặt ra một câu hỏi mà kịch bản chạy tuần tự không bao giờ gặp phải: đoạn mã nào thực sự đã tạo ra kết quả đang hiển thị trên màn hình? Một notebook ghi nhớ mọi thứ bạn từng chạy theo đúng trình tự bạn bấm chạy, mà trình tự ấy không nhất thiết trùng với thứ tự trình bày trên trang. Bởi vậy, một notebook hoàn toàn có thể hiển thị một kết quả mà không ai – kể cả chính tác giả của nó – tái lập lại được sau khi khởi động lại. Thuốc giải rất dứt khoát: luôn khởi động lại notebook và chạy lại toàn bộ từ đầu trang trước khi tin tưởng hay chia sẻ bất kỳ kết quả nào.

<!--en:67c5ee3e-->
Dưới đây chúng ta sẽ tìm hiểu nơi notebook lưu giữ trạng thái và cách kiểm tra nó, thiết lập bộ notebook của cuốn sách ngay trên máy cá nhân của bạn, cũng như làm việc với chúng từ trình soạn thảo và trên một GPU ở xa. Nếu bạn không muốn cài đặt bất cứ thứ gì, :numref:`sec_hosted_notebooks` hướng dẫn chạy miễn phí chính các notebook đó trên Colab hoặc Kaggle. Còn nếu bạn cần phần cứng mạnh hơn chiếc máy tính xách tay hiện có, hãy xem :numref:`sec_cloud_instances`.

<!--en:223df25a-->
## Mô hình thực thi của notebook

<!--en:ca31af2b-->
Một kịch bản Python thông thường luôn chạy lại từ dòng đầu tiên ở mỗi lần gọi, nên những bước tốn thời gian như nạp và tiền xử lý tập dữ liệu cứ lặp đi lặp lại qua từng thử nghiệm. Ngược lại, notebook duy trì một tiến trình Python sống xuyên suốt giữa các lần chạy ô (gọi là *kernel*): bạn chỉ cần nạp dữ liệu một lần, rồi thoải mái tinh chỉnh mô hình bao nhiêu vòng tùy thích trong khi dữ liệu vẫn nằm sẵn trong bộ nhớ. Khả năng vẽ biểu đồ tại chỗ xen kẽ với lời giải thích khiến mô hình thực thi này đặc biệt hữu hiệu cho cả giảng dạy lẫn nghiên cứu.

<!--en:9b8fb374-->
Tuy nhiên, chính vùng bộ nhớ đó cũng sống dai hơn cả đoạn mã đã ghi dữ liệu vào nó: một biến vẫn giữ nguyên giá trị cũ ngay cả sau khi bạn đã sửa hoặc xóa hẳn ô mã từng gán giá trị cho biến ấy. Vì thế, ta cần nắm rõ *trạng thái* này cư trú ở đâu và tồn tại trong bao lâu.

<!--en:753d0092-->
### Tài liệu và kernel

<!--en:8389c217-->
Một notebook gồm hai phần tách biệt. *Tài liệu* lưu giữ các ô và kết quả đầu ra đã chụp lại: đó là thứ bạn đọc, chia sẻ và commit vào kho mã. *Kernel* nắm giữ trạng thái sống: các mô-đun đã nhập, biến, bộ sinh số ngẫu nhiên, tệp đang mở, chương trình đã biên dịch và vùng bộ nhớ trên bộ tăng tốc. Tài liệu sắp xếp các ô từ trên xuống dưới; còn kernel chỉ biết trình tự mà bạn đã *bấm chạy* chúng. Nhầm lẫn hai trình tự này là căn nguyên của vô số lỗi khó hiểu trong notebook.

<!--en:3fa3a42f-->
![Tài liệu sắp các ô từ trên xuống dưới; kernel tích lũy trạng thái theo trình tự bấm chạy. Thao tác khởi động lại và chạy toàn bộ sẽ phát lại đúng trình tự tài liệu (trình tự duy nhất mà người đọc có thể tái lập) và phơi bày ngay sự lệch pha.](../img/tools-kernel-state.svg)

<!--en:33eb86c8-->
:numref:`fig_tools_kernel_state` minh họa lỗi kinh điển nhất. Trong một phiên chỉnh sửa, ban đầu bạn chạy ô nạp dữ liệu trước, rồi sau đó lại chèn một ô định nghĩa mô hình *lên phía trên* nó; mọi thứ vẫn chạy êm xuôi vì trong kernel đã có sẵn biến `data`. Lúc này tài liệu kể lại một câu chuyện chưa từng diễn ra trên thực tế. Bất kỳ người đọc nào chạy các ô theo đúng thứ tự hiển thị – hoặc chính bạn vào sáng hôm sau sau khi khởi động lại máy – sẽ lập tức vấp phải lỗi `NameError`.

<!--en:2810c168-->
Các bộ đếm lượt chạy (`In [3]`, `In [1]`, …) đánh số thứ tự thực thi ô tính từ lúc kernel khởi động; chúng chỉ là dấu vết lịch sử chứ không phải đồ thị phụ thuộc. Cặp ô dưới đây minh họa trạng thái lành tính tuân theo đúng thứ tự tài liệu: ô thứ hai chạy được là nhờ ô thứ nhất đã chạy trước đó.

<!--en:7e12c6e4-->
Sự phụ thuộc xuôi chiều đó hoàn toàn hợp lệ vì nó đi đúng theo trình tự đọc từ trên xuống. Ngược lại, một ô phụ thuộc vào phép gán nằm *bên dưới* nó hoặc phụ thuộc vào một ô mà bạn đã xóa mất thì không thể chấp nhận được. Hãy giữ cho mỗi ô nhỏ gọn, tách riêng phần định nghĩa hàm khỏi phần chạy thí nghiệm, và truyền dữ liệu tường minh qua đối số thay vì sửa đổi biến toàn cục rải rác qua nhiều ô.

<!--en:27209795-->
### Khởi động lại và chạy toàn bộ

<!--en:2959c439-->
Thao tác **Restart kernel and run all cells** hủy toàn bộ trạng thái tích lũy trong kernel rồi phát lại tài liệu từ trang giấy trắng theo đúng thứ tự đọc. Bước này bắt gọn mọi trạng thái ẩn trong kernel và mọi phụ thuộc ngược thứ tự trước khi notebook được đem chia sẻ. Hãy luôn thực hiện thao tác này trước khi lưu, gửi cho người khác hoặc commit một notebook. Hệ thống dựng của cuốn sách cũng áp dụng chính bài kiểm tra ấy: nó thực thi từng notebook từ đầu đến cuối trong một kernel mới tinh, và mọi kết quả hiển thị trên trang web đều lấy từ những lần chạy sạch đó.

<!--en:7f44237f-->
## Chạy sách trên máy cục bộ

<!--en:70591487-->
### Thiết lập môi trường

<!--en:73dc16fc-->
Kết quả số học và thậm chí cả giao diện API đều có thể thay đổi giữa các phiên bản thư viện, do đó cuốn sách ghim chặt môi trường thực thi của mình. Gói nén notebook của từng framework – đã mô tả trong :numref:`chap_installation` – chứa trọn bộ tệp notebook, gói `d2l` cùng các tệp khóa `uv` cho môi trường CPU và môi trường GPU. Từ thư mục vừa giải nén, bạn chỉ cần tạo môi trường một lần rồi khởi chạy JupyterLab bên trong đó:

<!--en:20a82c89-->
Trên Linux có trang bị GPU NVIDIA, hãy đồng bộ tệp `pylock.gpu.toml` thay thế. Cờ `--no-sync` ngăn uv tự ý thay đổi môi trường mà tệp khóa đã ấn định. Riêng bản sao chép trực tiếp từ [kho lưu trữ GitHub](https://github.com/smolix/d2l-neu) sẽ dựng môi trường thông qua `make` (như ta sẽ thiết lập trong :numref:`sec_developers_guide`).

<!--en:6ffb4182-->
*Kernel* được chọn bên trong một notebook bắt buộc phải thuộc về đúng môi trường nơi các gói thư viện đã được cài đặt. Một máy chủ Jupyter có thể nhìn thấy nhiều kernel khác nhau; bản thân tiến trình Python chạy máy chủ Jupyter không quyết định kernel nào sẽ thực thi notebook của bạn.

<!--en:ff792284-->
### Kiểm tra nhanh định danh môi trường

<!--en:1f8f1679-->
Trước khi bắt tay vào sửa mã, hãy ghi nhận một bước kiểm tra định danh ngắn gọn:

<!--en:57f1fb0a-->
Chỉ một ô nhỏ này bắt được cùng lúc hai lỗi thiết lập phổ biến: chọn nhầm kernel từ môi trường khác (`sys.executable` trỏ tới đường dẫn lạ) và mở notebook từ sai thư mục khiến các đường dẫn dữ liệu tương đối không còn phân giải được. Ô mã viết tắt thư mục người dùng thành `~` và chỉ in thành phần tên cuối cùng của thư mục làm việc, nhờ vậy kết quả đầu ra khi lưu lại không làm lộ đường dẫn cá nhân trên máy bạn.

<!--en:ef26507e-->
## Làm việc trong trình soạn thảo

<!--en:53f4fc5a-->
### JupyterLab

<!--en:479463d2-->
[JupyterLab](https://jupyterlab.readthedocs.io/) kết hợp trình duyệt tệp, trình soạn thảo notebook, cửa sổ dòng lệnh, trình soạn thảo văn bản, công cụ gỡ lỗi và bảng quản lý các kernel đang chạy. Những thao tác cốt lõi luôn giữ ổn định dù giao diện có cập nhật qua các phiên bản:

<!--en:178326f0-->
* Chạy một ô bằng `Shift+Enter`; mở thẻ dòng lệnh (terminal) để dùng `uv`, Git và kiểm tra tệp.

<!--en:f0cc71a4-->
* Chọn kernel theo đúng tên môi trường, rồi xác nhận lại qua `sys.executable`.

<!--en:231e866f-->
* Ngắt (interrupt) phép tính dài trước khi khởi động lại. Thao tác khởi động lại sẽ giải phóng trạng thái Python và thông thường trả lại toàn bộ vùng nhớ bộ tăng tốc mà tiến trình đó đang giữ.

<!--en:e9399101-->
* Dùng **Restart Kernel and Run All Cells** trước khi lưu kết quả gửi cho người khác.

<!--en:fe509628-->
* Kiểm tra bảng **Running** và tắt hẳn các kernel không còn dùng: việc đóng thẻ trình duyệt không hề dừng kernel tương ứng, và một kernel mồ côi bị bỏ quên có thể chiếm giữ hàng gigabyte bộ nhớ GPU.

<!--en:6be69e8a-->
### VS Code

<!--en:b58c4d03-->
[Visual Studio Code](https://code.visualstudio.com/docs/datascience/jupyter-notebooks) cho phép soạn thảo và chạy tệp `.ipynb` kèm chọn kernel, bảng soi biến, gỡ lỗi từng dòng trong ô và xem so sánh khác biệt hiểu cấu trúc notebook. Hãy mở thư mục vừa giải nén dưới dạng một thư mục dự án, chọn trình thông dịch của môi trường vừa tạo ở trên rồi gán chính trình thông dịch đó làm kernel cho notebook.

<!--en:e23b263d-->
Khi một thử nghiệm trên notebook phát triển thành dự án thực thụ, VS Code hỗ trợ nhảy tới định nghĩa hàm, chạy bộ kiểm thử, định dạng mã nguồn và rà soát bản diff Git. Hãy chuyển phần logic cần kiểm thử sang các mô-đun `.py` và dành notebook cho phần diễn giải cùng hồ sơ thí nghiệm. Kho mã này cũng đi kèm một tiện ích mở rộng VS Code phục vụ quy trình biên soạn sách (chuyển đổi góc nhìn framework, xem trước trang chiếu và đồng bộ chỉnh sửa ngược về tệp nguồn), sẽ được mô tả chi tiết trong :numref:`sec_developers_guide`.

<!--en:e6bcea0e-->
### Gỡ lỗi và đo thời gian

<!--en:1b50ae66-->
Một ngoại lệ làm dừng ô mã đang chạy nhưng không giết chết kernel; kernel vẫn giữ nguyên vết ngăn xếp (traceback) cùng mọi biến cục bộ tại thời điểm lỗi. Nhờ vậy, gõ `%debug` ở ngay ô kế tiếp sẽ mở trình gỡ lỗi đúng tại khung ngăn xếp nơi ngoại lệ vừa phát sinh. Bạn cũng có thể dùng trình gỡ lỗi trực quan của notebook nếu kernel hỗ trợ, hoặc tách lời gọi đang lỗi sang một mô-đun nhỏ để gỡ lỗi trong cửa sổ dòng lệnh. Hãy tránh bọc các khối `try/except` quá rộng chỉ để in dòng chữ "failed": làm vậy sẽ vứt bỏ mất kiểu ngoại lệ và vị trí dòng lỗi vốn tối cần thiết cho việc chẩn đoán. Để đo nhanh thời gian thực thi, IPython đã tích hợp sẵn các lệnh magic:

<!--en:39fd9c98-->
Có một lưu ý sống còn khi đo thời gian trên bộ tăng tốc: các phép toán GPU thực thi bất đồng bộ, nên đồng hồ đo phía máy chủ CPU có thể chỉ đo thời gian phát lệnh vào hàng đợi chứ không phải thời gian tính toán hoàn tất. Hãy đồng bộ thiết bị một cách tường minh (hoặc dùng tiện ích đo hiệu năng chuyên dụng của framework), chạy làm nóng các kernel biên dịch trước khi bấm giờ, đồng thời ghi kèm kích thước tensor, độ chính xác số học, tên thiết bị và phiên bản thư viện bên cạnh con số đo được.

<!--en:ae85488c-->
## Làm việc với máy ở xa

<!--en:6d505928-->
Trình soạn thảo, máy chủ notebook, kernel và bộ tăng tốc không nhất thiết phải nằm chung trên một máy. Mô hình phổ biến nhất là chạy JupyterLab sát cạnh GPU ở xa trong khi bạn ngồi gõ mã từ máy tính xách tay.

<!--en:2e3a3795-->
![Trình soạn thảo cục bộ kết nối tới máy chủ Jupyter và kernel ở xa qua đường hầm SSH; bộ tăng tốc vẫn gắn trực tiếp với kernel ở xa.](../img/tools-remote-layers.svg)

<!--en:1502e546-->
Hãy gắn máy chủ từ xa vào giao diện vòng lặp nội bộ (loopback) rồi chuyển tiếp cổng qua SSH:

<!--en:522d12fb-->
Sau đó mở địa chỉ `http://127.0.0.1:8888/...` có đính kèm token ngay trên trình duyệt máy cục bộ. Tuyệt đối không gắn một máy chủ Jupyter không xác thực lên tất cả các giao diện mạng: bất kỳ ai chạm tới cổng đó đều có thể thực thi mã tùy ý dưới danh nghĩa của bạn. Đường hầm SSH cung cấp tầng mã hóa và kiểm soát truy cập, còn token của Jupyter đóng vai trò lớp rào chắn bảo vệ thứ hai hữu ích.

<!--en:3b6fb16e-->
Tiện ích Remote SSH của VS Code cài đặt một thành phần máy chủ nhỏ gọn ở đầu xa để giao diện soạn thảo chạy mượt ngay trên máy bạn, trong khi cửa sổ dòng lệnh, tiện ích mở rộng, hệ thống tệp và kernel đều sống trực tiếp trên máy từ xa. Hãy kiểm tra chắc chắn thanh trạng thái hiển thị **SSH** trước khi chọn môi trường Python, bởi kernel cục bộ không thể chạm tới GPU ở xa. Dù chọn cách kết nối nào, hãy luôn coi máy tính toán từ xa là tài nguyên dùng rồi bỏ: commit mã nguồn và sao chép checkpoint sang kho lưu trữ bền vững trước khi máy bị khởi động lại, thu hồi hoặc xóa bỏ (:numref:`sec_cloud_instances`).

<!--en:a6cf8eac-->
Trước khi chia sẻ hoặc commit một notebook, hãy thực hiện bước rà soát cuối cùng về tính tái lập và quyền riêng tư: khởi động lại kernel và chạy toàn bộ từ đầu; kiểm tra để khâu thiết lập không dựa vào đường dẫn cá nhân hay thao tác tải dữ liệu ngầm chưa ghi lại; xóa sạch khóa bí mật và dữ liệu riêng tư khỏi kết quả đầu ra; chỉ giữ lại những đầu ra có giá trị minh họa hoặc kiểm chứng và dọn bỏ nhật ký tiến trình dài dòng; đồng thời ghi chú rõ môi trường phần mềm cùng cấu hình phần cứng cần thiết để diễn giải mọi số đo hiệu năng.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:9e9aa887-->
Notebook đan xen văn bản, mã nguồn và kết quả thực thi trong khi vẫn giữ nguyên trạng thái tốn kém trong bộ nhớ qua nhiều lượt thử nghiệm, nhờ vậy khuyến khích người học chủ động chỉnh sửa thay vì chỉ đọc thụ động. Bởi tài liệu đã lưu và kernel đang sống ghi nhận trạng thái theo hai trình tự khác nhau, khởi động lại kernel rồi chạy toàn bộ các ô từ đầu trang là phép kiểm tra thiết yếu để xác nhận hai bên khớp nhau. Để giữ các lần chạy cục bộ luôn tái lập được, hãy khởi chạy JupyterLab bên trong môi trường đã đồng bộ từ tệp khóa `uv` của cuốn sách và kiểm tra kernel đang hoạt động qua `sys.executable`. JupyterLab quy tụ notebook, cửa sổ dòng lệnh và trình quản lý kernel vào chung một không gian làm việc trên trình duyệt, trong khi VS Code bổ sung điều hướng mô-đun, chạy kiểm thử, xem bản diff và phát triển từ xa khi dự án lớn dần. Khi làm việc với bộ tăng tốc ở xa, hãy luôn kết nối qua đường hầm SSH hoặc VS Code Remote SSH thay vì phơi một máy chủ notebook không xác thực ra mạng.

<!--en:2294243a-->
## Bài tập

<!--en:de57ff12-->
1. [code] **Thực thi sai thứ tự.** Hãy tái hiện lỗi trong :numref:`fig_tools_kernel_state` trên một notebook mới: chạy một ô định nghĩa `data`, chèn một ô mới lên phía trên nó có sử dụng `data` rồi chạy ô mới đó. Sau đó chọn khởi động lại và chạy toàn bộ để thấy quá trình dừng lại với lỗi `NameError`.
    1. Hãy thiết kế một cặp ô mà việc chạy sai thứ tự làm thay đổi ngầm một giá trị kết quả thay vì quăng lỗi, chẳng hạn một tốc độ học bị ô bên dưới gán lại trước khi bạn quay lên chạy lại ô huấn luyện. Thao tác khởi động lại và chạy toàn bộ báo cáo kết quả gì cho notebook này? Trong hai kiểu lỗi trên, kiểu nào nguy hiểm hơn và vì sao?
    1. Một notebook đã lưu hiển thị bộ đếm lượt chạy $1, 2, \ldots, n$ trên đúng $n$ ô mã theo thứ tự tài liệu. Thông tin này bảo đảm được điều gì về cách các kết quả đầu ra được tạo ra? :citet:`Pimentel.Murta.Braganholo.ea.2019` phân biệt ba dạng trạng thái ẩn: một ô được chạy lại, một ô bị sửa sau khi chạy và một ô đã bị xóa. Một notebook có bộ đếm liên tiếp như trên vẫn có thể chứa những dạng trạng thái ẩn nào trong ba dạng đó? Lưu ý rằng việc khởi động lại kernel sẽ đưa bộ đếm về lại $1$; hãy tính cả yếu tố này trong lập luận.
    1. Một notebook khác hiển thị bộ đếm $3, 8, 9$ trên ba ô mã của nó. Những khoảng nhảy số cho bạn biết điều gì về các lượt thực thi không còn hiển thị trên tài liệu? Chúng có chứng minh rằng kết quả đầu ra chắc chắn phụ thuộc vào trạng thái ẩn hay không?
   :exlabel:`ex_interactive-development-out-of-order`

<!--en:14459144-->
1. **Giới hạn của một lần chạy sạch cục bộ.** Thao tác khởi động lại và chạy toàn bộ phát lại tài liệu trong một kernel mới, nhưng vẫn chạy ngay trên chính chiếc máy cũ của tác giả. Xét năm notebook đều vượt qua bài kiểm tra này trên máy của người viết: (i) một ô nạp tệp `features.npy` nếu tệp đã tồn tại trên đĩa và chỉ tính mới khi chưa có, nhưng nhánh mã tính mới lại chứa lỗi và `features.npy` không được đưa vào kho mã; (ii) một gói thư viện từng được cài từ một ô mã nay đã bị xóa; (iii) một ô đọc tệp `/home/alice/data/train.csv`; (iv) một ô đọc một biến môi trường được đặt trong phiên shell đã khởi chạy JupyterLab; (v) một đoạn văn trích dẫn con số độ chính xác do một ô tính bằng bộ sinh ngẫu nhiên không cố định hạt giống.
    1. Với từng notebook, hãy mô tả điều mà một độc giả tải tệp về máy mình sẽ gặp phải.
    1. Giả sử thay vào đó notebook được thực thi từ đầu đến cuối trên một máy mới hoàn toàn, trong môi trường mới dựng từ tệp khóa và từ một bản sao kho mã mới tinh. Những lỗi nào trong năm lỗi trên sẽ bị bắt gọn? Với những lỗi còn lọt qua, hãy nêu một phép kiểm tra giúp phát hiện chúng.

<!--en:c9659f6a-->
1. [code] **Bộ phát hiện dùng-trước-khi-định-nghĩa.** ● Khởi động lại và chạy toàn bộ chỉ tìm ra phụ thuộc sai thứ tự bằng cách thực sự chạy hết notebook, trong khi một phép kiểm tra tĩnh có thể đọc thẳng tài liệu mà không cần chạy mã.
    1. Hãy viết một hàm đọc tệp `.ipynb` và liệt kê mọi tên biến được một ô mã đọc vào mà chưa từng được bất kỳ ô nào đứng trước hay tên tích hợp sẵn nào gán giá trị, nhưng lại được một ô đứng sau gán. Hãy chuyển đổi các lệnh magic như `%timeit` sang cú pháp Python hợp lệ bằng `IPython.core.inputtransformer2.TransformerManager` trước khi phân tích cú pháp ô bằng `ast`. Hãy kiểm thử hàm vừa viết trên notebook của bài tập :exref:`ex_interactive-development-out-of-order`.
    1. Phần thân của một hàm chỉ chạy khi hàm được gọi chứ không phải lúc hàm được định nghĩa. Hãy dựng một notebook khiến bộ phát hiện của bạn báo động giả vì lý do này, và một notebook khác khiến nó bỏ sót một lỗi có thật. Sau đó hãy sửa để triệt tiêu cảnh báo giả.
    1. Hãy bổ sung thêm hai cảnh báo: một tên biến bị ô phía sau gán đè lại sau khi một ô phía trước đã đọc nó, và một ô vừa đọc vừa gán lại cùng một tên biến (chẳng hạn `pixels = pixels / 255`). Mỗi cảnh báo này nhắm tới lỗi nào trong bài tập :exref:`ex_interactive-development-out-of-order`a và trong hiện tượng bấm chạy lặp lại ô biến đổi tại chỗ? Liệu từng cảnh báo có phân biệt được trường hợp vô hại với trường hợp gây lỗi thực sự không?
   :exlabel:`ex_interactive-development-use-before-define`

<!--en:ca20f1a9-->
1. [code] **Các tiến trình thợ.** ● Mô-đun `multiprocessing` của Python khởi tạo các tiến trình thợ theo một trong ba phương thức: `fork` nhân bản trực tiếp tiến trình cha, `spawn` khởi chạy mỗi tiến trình thợ trong một trình thông dịch Python mới tinh, còn `forkserver` phân nhánh từng tiến trình thợ từ một tiến trình máy chủ vốn được khởi động sạch ngay từ đầu. Ở cả ba phương thức, hồ tiến trình đều gửi tác vụ – bao gồm cả hàm cần gọi – sang các tiến trình thợ thông qua `pickle`. Các bộ nạp dữ liệu đa tiến trình trong học sâu cũng dựa trên chính cơ chế đó.
    1. Hãy định nghĩa hàm `square(i)` trả về `i * i` ngay trong một ô notebook. Ở ô tiếp theo, hãy chạy `p.map(square, range(4))` bên trong khối `with multiprocessing.get_context(method).Pool(2) as p:` lần lượt cho mọi phương thức mà hệ điều hành của bạn hỗ trợ. Nếu một ô bị treo không trả kết quả, hãy ngắt kernel. Hiện tượng gì xảy ra ứng với từng phương thức, và thông báo lỗi xuất hiện ở đâu?
    1. Hãy giải thích hành vi quan sát được dựa trên những gì `pickle` lưu trữ khi tuần tự hóa một hàm và dựa trên tên mô-đun mà notebook dùng để chứa các hàm định nghĩa trực tiếp trong ô.
    1. Python 3.12 – phiên bản dùng trong môi trường chuẩn của sách – khởi tạo tiến trình thợ mặc định bằng `fork` trên Linux và bằng `spawn` trên macOS cùng Windows. Sang Python 3.14, mặc định trên Linux đã đổi thành `forkserver`. Hãy tổ chức lại cấu trúc notebook để hồ tiến trình chạy thành công dưới mọi phương thức khởi tạo.

<!--en:44bf17bf-->
1. [code] **Đo thời gian bộ tăng tốc bất đồng bộ.** ● Xét phép nhân hai ma trận kích thước $8192 \times 8192$ ở định dạng 16-bit trên GPU: dùng bf16 nếu GPU hỗ trợ, hoặc dùng fp16 trên các card T4 và P100 của gói Colab và Kaggle miễn phí (như ta sẽ thiết lập trong :numref:`sec_hosted_notebooks`) vốn không có bộ tính toán bf16. Hãy dùng một trong các GPU miễn phí đó nếu máy cá nhân của bạn không có GPU.
    1. Hãy tính thời gian lý thuyết mà phép nhân ma trận này cần ở mức thông lượng dày đặc ghi trong bảng thông số chính hãng của GPU bạn đang dùng, hoặc tra từ dòng RTX 4090 trong :numref:`tab_gpu_specs`.
    1. Hãy bấm giờ một lời gọi nhân ma trận bằng `time.perf_counter()`, một lần có đồng bộ thiết bị trước khi dừng đồng hồ và một lần không đồng bộ. Trong cả hai phép đo, đều đồng bộ thiết bị trước khi bấm bắt đầu và loại bỏ lời gọi đầu tiên. Kết quả đo nào khớp với tính toán ở câu (a)? Phép đo còn lại sẽ ngụ ý mức thông lượng phi thực tế bằng bao nhiêu?
    1. Hãy bấm giờ riêng lời gọi đầu tiên và giải thích vì sao nó chênh lệch lớn so với các lời gọi tiếp theo.
    1. Hãy đo phép nhân không đồng bộ bằng lệnh `%timeit` (chạy lặp liên tiếp rất nhiều vòng). Con số thu được nằm ở đâu so với hai kết quả đo ở câu (b), và vì sao?

<!--en:6dcd5249-->
1. **Máy chủ GPU dùng chung.** ● Nhiều người dùng trên cùng một máy chủ từ xa đều khởi chạy JupyterLab bằng lệnh `uv run --no-sync jupyter lab --no-browser --ip 127.0.0.1 --port 8888` rồi kết nối từ máy tính xách tay của họ qua `ssh -N -L 8888:127.0.0.1:8888 myserver`.
    1. Những ai có thể kết nối tới một máy chủ lắng nghe trên địa chỉ `127.0.0.1` của cỗ máy đó? Cơ chế nào bảo vệ kernel của bạn khỏi những người dùng cùng máy? Hãy tìm xem máy chủ Jupyter đang chạy lưu token xác thực ở tệp nào trên ổ đĩa và những tài khoản nào có quyền đọc tệp ấy.
    1. Máy chủ của bạn đang giữ cổng 8888 thì người dùng thứ hai gõ y hệt lệnh trên. Theo mặc định, Jupyter sẽ tự động thử tiếp tối đa 50 cổng lân cận. Đường hầm SSH của người thứ hai lúc này dẫn đi đâu và họ nhìn thấy gì trên trình duyệt? Làm sao người thứ hai biết máy chủ của riêng mình thực sự đang lắng nghe ở cổng nào?
    1. Ngay trên máy tính xách tay của bạn cũng đang có sẵn một JupyterLab cục bộ lắng nghe ở cổng 8888 lúc bạn mở đường hầm SSH. Mặc định `ssh` chỉ in dòng cảnh báo khi không chiếm được cổng cục bộ rồi vẫn giữ phiên chạy tiếp. Khi mở `http://127.0.0.1:8888` trên trình duyệt, bạn thực chất đang chạm tới máy nào? Ô mã `#interactive-development-identity` đều in `~` cho thư mục người dùng trên cả máy xách tay lẫn máy chủ từ xa; vậy thông tin kiểm tra nào giúp phân biệt rạch ròi hai máy?
    1. Hãy viết một quy trình kết nối chuẩn biến cả hai tình huống đụng cổng ở câu (b) và câu (c) thành lỗi dừng ngay lập tức để bạn nhận biết được ngay.

<!--en:3fbc7f91-->
[Thảo luận](https://d2l.discourse.group/t/36841)

<!--en:d624b916-->
Notebook: phát triển tương tác cục bộ, trạng thái kernel và GPU từ xa<br>**tài liệu so với kernel · trạng thái sai thứ tự · khởi động lại và chạy toàn bộ · tệp khóa uv · gỡ lỗi và đo thời gian · đường hầm SSH**

<!--en:9c6928f9-->
::: {.slide title="Vì sao notebook tương tác tạo ra một kiểu lỗi hoàn toàn mới"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:4793d92f-->
- **Vì sao trạng thái tương tác giàu sức mạnh:** Giữ tập dữ liệu nhiều gigabyte thường trú sẵn trong RAM hoặc VRAM trong khi thử nghiệm lặp đi lặp lại các tầng mô hình và biểu đồ theo từng ô.

<!--en:410a8926-->
- **Vì sao trạng thái lưu cữu tiềm ẩn rủi ro:** Các phép gán biến sống dai hơn chính ô mã đã tạo ra chúng – sửa hay xóa một ô không hề xóa tác dụng phụ của nó khỏi bộ nhớ.

<!--en:87a3e4df-->
- **Kỷ luật cốt lõi:** Khám phá tương tác từng ô một, nhưng luôn kiểm chứng lại bằng cách phát lại toàn bộ tài liệu trên một kernel mới tinh theo đúng thứ tự đọc.

<!--en:3382e274-->
::: {.slide title="Tài liệu so với kernel: hai trình tự khác nhau"}

<!--en:6c9ecd4b-->
[Mô hình thực thi]{.kicker}

<!--en:8fc8b16e-->
Một notebook bao gồm hai thành phần tách biệt mà trạng thái có thể trôi lệch khỏi nhau trong suốt phiên chỉnh sửa:

<!--en:498e7af9-->
- **Tài liệu (`.ipynb` / `.md`):** Lưu văn bản, các ô mã và kết quả đầu ra sắp theo thứ tự **từ trên xuống dưới** – đây là thứ bạn đọc, chia sẻ và commit lên Git.

<!--en:5ad32b09-->
- **Kernel (tiến trình sống):** Giữ các mô-đun đã nhập, tensor, trạng thái bộ sinh số ngẫu nhiên, tệp đang mở và vùng cấp phát GPU sắp theo **lịch sử bấm chạy** (`In [1]`, `In [2]`, $\dots$).

<!--en:0e3a5fcb-->
- **Lỗi chạy sai thứ tự kinh điển:** Chạy ô nạp dữ liệu trước rồi lát sau chèn ô mô hình *lên phía trên* nó vẫn chạy trót lọt trong kernel đang sống (vì `data` đã tồn tại), nhưng sẽ gãy ngay với lỗi `NameError` khi chạy mới từ đầu đến cuối.

<!--en:acf17bb4-->
::: {.slide title="Trạng thái tuân theo thứ tự tài liệu và bộ đếm lượt chạy"}

<!--en:bc9989fc-->
[Phụ thuộc trạng thái]{.kicker}

<!--en:9cdea087-->
Trạng thái truyền qua các ô là hoàn toàn lành tính khi chiều phụ thuộc chảy nghiêm ngặt từ trên xuống dưới theo thứ tự đọc:

<!--en:92442e92-->
- **Luồng dữ liệu xuôi chiều:** Ô đầu tiên đặt hạt giống cho bộ sinh NumPy và gán biến `samples`; ô thứ hai tính `float(samples.mean())`.

<!--en:0bf927a5-->
- **Bộ đếm lượt chạy (`In [k]`):** Ghi lại số thứ tự thực thi tính từ lúc khởi động kernel – chúng chỉ là dấu vết lịch sử chứ không phải đồ thị phụ thuộc.

<!--en:f0d46a29-->
- **Cấu trúc ô phòng vệ:** Giữ mỗi ô tập trung vào một việc, tách bạch định nghĩa hàm thuần túy khỏi lời gọi thí nghiệm có trạng thái, và truyền tensor tường minh thay vì sửa đổi biến toàn cục qua nhiều ô.

<!--en:b49fb1bb-->
::: {.slide title="Ba nhóm trạng thái ẩn trong kernel"}

<!--en:290c9dfa-->
[Hiểm họa đối với tính tái lập]{.kicker}

<!--en:64d4e4e9-->
- **1. Chạy sai thứ tự / chạy lặp lại ô:** Chạy một ô bên dưới (`lr = 1e-4`) rồi quay lên chạy lại ô huấn luyện bên trên gây lệch kết quả số học âm thầm so với lần chạy sạch từ trên xuống (`lr = 1e-2`).

<!--en:c61bff30-->
- **2. Tự biến đổi tại chỗ:** Bấm chạy `pixels = pixels / 255` hai lần sẽ chia tỷ lệ dữ liệu cho $1/255^2$ khi thao tác tương tác, khác hẳn mức $1/255$ ở lần chạy sạch.

<!--en:935ce5c2-->
- **3. Xóa ô hoặc sửa ô sau khi đã chạy:** Để sót biến cũ trong RAM (gây `NameError` khi phát lại) hoặc làm đoạn mã hiển thị trên trang không còn khớp với kết quả đầu ra đã lưu bên dưới.

<!--en:7845cd24-->
::: {.slide title="Nguyên tắc vàng: khởi động lại kernel và chạy toàn bộ các ô"}

<!--en:7433f6af-->
[Kiểm chứng]{.kicker}

<!--en:7283e7dc-->
- **Những lỗi Restart & Run All bắt được:** Chấm dứt tiến trình Python cũ, giải phóng sạch RAM/VRAM, phát hiện ngay các lỗi `NameError` dùng trước khi gán, lỗi biến đổi tại chỗ lặp kép và các ô vừa sửa nhưng quên chưa chạy lại.

<!--en:6abf2858-->
- **Những lỗi vẫn lọt qua một lần chạy sạch cục bộ:** Tệp đệm cục bộ chưa đưa vào kho mã (`features.npy`), đường dẫn cá nhân viết cứng (`/home/alice/...`) và bộ sinh ngẫu nhiên chưa cố định hạt giống.

<!--en:a73dbafb-->
::: {.slide title="Môi trường cục bộ tất định với tệp khóa uv"}

<!--en:0ddb7167-->
[Thiết lập cục bộ]{.kicker}

<!--en:49d4388a-->
- **Đồng bộ khớp tuyệt đối tệp khóa (`uv pip sync pylock.*.toml`):** Cài đặt đúng các gói phụ thuộc đã ghim phiên bản đồng thời gỡ bỏ các gói lạ có thể che khuất mô-đun nhập vào.

<!--en:7e479eef-->
- **Khởi chạy giữ nguyên khóa (`uv run --no-sync jupyter lab`):** Mở JupyterLab mà không phân giải lại hay làm biến đổi môi trường `.venv` đã khóa.

<!--en:4c286fc6-->
- **Máy chủ khác kernel:** Luôn kiểm tra để chắc chắn kernel đang chọn trong notebook thực sự trỏ tới `.venv/bin/python`.

<!--en:03c5bcd3-->
::: {.slide title="Kiểm tra nhanh định danh kernel và thư mục làm việc"}

<!--en:90254c1f-->
[Kiểm toán môi trường]{.kicker}

<!--en:ae298ce4-->
Trước khi chạy thí nghiệm hoặc gỡ lỗi không nhập được thư viện, hãy chạy một ô kiểm tra định danh gọn nhẹ ngay đầu notebook:

<!--en:f54e5487-->
- **Kiểm tra `sys.executable`:** Xác nhận kernel đang hoạt động thực sự trỏ tới trình thông dịch Python bên trong môi trường ảo đã khóa chứ không phải Python toàn cục của hệ điều hành.

<!--en:c73ad559-->
- **Kiểm tra `os.getcwd()`:** Xác nhận thư mục làm việc hiện hành để các đường dẫn dữ liệu tương đối (`../data`) phân giải chính xác.

<!--en:582a306c-->
- **Đầu ra an toàn quyền riêng tư:** Thay đường dẫn thư mục người dùng bằng `~` và chỉ in `os.path.basename` để tránh làm lộ tên tài khoản cá nhân vào kết quả đầu ra lưu trên Git.

<!--en:288f3c82-->
::: {.slide title="Làm việc hiệu quả trong JupyterLab"}

<!--en:a11c5c4e-->
[Quy trình trên trình soạn thảo]{.kicker}

<!--en:33c1521c-->
- **Ngắt (`I, I`) so với khởi động lại (`0, 0`):** Ngắt giúp dừng vòng lặp bị treo mà vẫn giữ nguyên vết ngăn xếp để soi lỗi; khởi động lại xóa toàn bộ trạng thái Python và giải phóng VRAM trên GPU.

<!--en:2dbe9d9a-->
- **Coi chừng các kernel GPU mồ côi:** Đóng thẻ trình duyệt **không hề tắt tiến trình kernel của nó** – chỉ một thẻ notebook bỏ quên cũng có thể ngâm 10–20 GB VRAM vô thời hạn.

<!--en:f1559be7-->
- **Rà soát bảng Running:** Luôn chủ động tắt các kernel nhàn rỗi trong thanh bên **Running Terminals and Kernels**.

<!--en:004f82f3-->
::: {.slide title="Mở rộng từ notebook sang mô-đun trong VS Code"}

<!--en:4015b11a-->
[Kiến trúc dự án]{.kicker}

<!--en:9b035928-->
- **Tách phần logic tái sử dụng khỏi mạch tường thuật:** Chuyển bộ nạp dữ liệu, lớp mô hình và hàm mất mát đã kiểm thử sang các mô-đun `.py`, giữ notebook gọn gàng cho diễn giải, vẽ biểu đồ và thí nghiệm cắt bỏ.

<!--en:475c1f1e-->
- **Vì sao mô-đun `.py` khắc phục lỗi `DataLoader(num_workers > 0)`:** Các tiến trình thợ dưới cơ chế `spawn` (macOS/Windows) và `forkserver` (Linux dùng Python 3.14+) nhập hàm theo đường dẫn mô-đun nên sẽ báo lỗi với các hàm định nghĩa trực tiếp trong `__main__` của notebook.

<!--en:839ec956-->
::: {.slide title="Gỡ lỗi hậu nghiệm với %debug" only="pytorch"}

<!--en:b529ef09-->
[Chẩn đoán sự cố]{.kicker}

<!--en:0dac5553-->
- **Soi trạng thái hậu nghiệm tức thì:** Khi một ô phát sinh ngoại lệ, chạy `%debug` ở ngay ô kế tiếp sẽ mở `ipdb` đúng tại khung ngăn xếp bị lỗi khi toàn bộ các tensor cục bộ vẫn còn nguyên trong bộ nhớ.

<!--en:72f920ad-->
- **Điểm dừng trực quan:** Đặt điểm dừng theo dòng ngay bên trong ô JupyterLab hoặc VS Code để bước qua từng phép biến đổi kích thước tensor và dò giá trị `NaN`.

<!--en:e839f228-->
- **Tránh bọc `try / except` tràn lan:** Bắt gọn mọi lỗi rồi chỉ in `"failed"` sẽ phá hủy khung ngăn xếp mà `%debug` cần để chẩn đoán.

<!--en:78003298-->
::: {.slide title="Gỡ lỗi hậu nghiệm với %debug" only="jax"}

<!--en:b529ef09-2-->
[Chẩn đoán sự cố]{.kicker}

<!--en:0dac5553-2-->
- **Soi trạng thái hậu nghiệm tức thì:** Khi một ô phát sinh ngoại lệ, chạy `%debug` ở ngay ô kế tiếp sẽ mở `ipdb` đúng tại khung ngăn xếp bị lỗi khi toàn bộ các tensor cục bộ vẫn còn nguyên trong bộ nhớ.

<!--en:72f920ad-2-->
- **Điểm dừng trực quan:** Đặt điểm dừng theo dòng ngay bên trong ô JupyterLab hoặc VS Code để bước qua từng phép biến đổi kích thước tensor và dò giá trị `NaN`.

<!--en:e839f228-2-->
- **Tránh bọc `try / except` tràn lan:** Bắt gọn mọi lỗi rồi chỉ in `"failed"` sẽ phá hủy khung ngăn xếp mà `%debug` cần để chẩn đoán.

<!--en:641a220c-->
::: {.slide title="Gỡ lỗi hậu nghiệm với %debug" only="tensorflow"}

<!--en:b529ef09-3-->
[Chẩn đoán sự cố]{.kicker}

<!--en:0dac5553-3-->
- **Soi trạng thái hậu nghiệm tức thì:** Khi một ô phát sinh ngoại lệ, chạy `%debug` ở ngay ô kế tiếp sẽ mở `ipdb` đúng tại khung ngăn xếp bị lỗi khi toàn bộ các tensor cục bộ vẫn còn nguyên trong bộ nhớ.

<!--en:72f920ad-3-->
- **Điểm dừng trực quan:** Đặt điểm dừng theo dòng ngay bên trong ô JupyterLab hoặc VS Code để bước qua từng phép biến đổi kích thước tensor và dò giá trị `NaN`.

<!--en:e839f228-3-->
- **Tránh bọc `try / except` tràn lan:** Bắt gọn mọi lỗi rồi chỉ in `"failed"` sẽ phá hủy khung ngăn xếp mà `%debug` cần để chẩn đoán.

<!--en:e613a654-->
::: {.slide title="Gỡ lỗi hậu nghiệm với %debug" only="mxnet"}

<!--en:b529ef09-4-->
[Chẩn đoán sự cố]{.kicker}

<!--en:0dac5553-4-->
- **Soi trạng thái hậu nghiệm tức thì:** Khi một ô phát sinh ngoại lệ, chạy `%debug` ở ngay ô kế tiếp sẽ mở `ipdb` đúng tại khung ngăn xếp bị lỗi khi toàn bộ các tensor cục bộ vẫn còn nguyên trong bộ nhớ.

<!--en:72f920ad-4-->
- **Điểm dừng trực quan:** Đặt điểm dừng theo dòng ngay bên trong ô JupyterLab hoặc VS Code để bước qua từng phép biến đổi kích thước tensor và dò giá trị `NaN`.

<!--en:e839f228-4-->
- **Tránh bọc `try / except` tràn lan:** Bắt gọn mọi lỗi rồi chỉ in `"failed"` sẽ phá hủy khung ngăn xếp mà `%debug` cần để chẩn đoán.

<!--en:5223c18c-->
::: {.slide title="Đo vi hiệu năng bằng %timeit và bẫy bất đồng bộ trên GPU"}

<!--en:dd8ecd62-->
[Đo đạc hiệu năng]{.kicker}

<!--en:c465e032-->
Lệnh magic `%timeit` của IPython tự động chạy làm nóng và lặp nhiều vòng để đo đáng tin cậy các phép toán nhanh trên máy chủ:

<!--en:f555b751-->
- **Đo trên máy chủ so với trên bộ tăng tốc:** Với mảng trên CPU (`values @ values`), `%timeit` đo đúng thời gian hoàn tất số học thực tế.

<!--en:f821971a-->
- **Bẫy phát lệnh GPU bất đồng bộ:** Các lời gọi kernel CUDA và XLA trả quyền điều khiển về Python *ngay lập tức* sau khi xếp tác vụ vào luồng thiết bị.

<!--en:37669fd2-->
- **Ba quy tắc bắt buộc khi đo thời gian GPU:**
  1. Chạy làm nóng trước để loại trừ thời gian biên dịch JIT/CUDA lần đầu.
  2. Đồng bộ tường minh (`torch.cuda.synchronize()` hoặc `.block_until_ready()`) trước khi bấm dừng đồng hồ.
  3. Ghi kèm kích thước tensor, kiểu dữ liệu, tên thiết bị và phiên bản thư viện cùng mọi con số đo hiệu năng.

<!--en:db61259f-->
::: {.slide title="Phát triển trên GPU từ xa qua nhiều tầng tiến trình"}

<!--en:5672dacf-->
[Kiến trúc kết nối từ xa]{.kicker}

<!--en:083c8937-->
Giao diện trình duyệt hoặc trình soạn thảo, máy chủ Jupyter, kernel Python và bản thân GPU không nhất thiết phải nằm trên cùng một máy vật lý:

<!--en:e57bc481-->
- **Kiến trúc tách rời:** Máy tính xách tay mỏng nhẹ chạy giao diện trình duyệt hoặc trình khách VS Code, trong khi máy chủ notebook và kernel chạy trực tiếp trên máy trạm từ xa hoặc máy ảo đám mây gắn trực tiếp với GPU.

<!--en:b2f65c4c-->
- **Nơi mã nguồn thực sự chạy:** Các tensor và bộ nhớ GPU thuộc về **tiến trình kernel từ xa**. Trong VS Code Remote SSH, hãy luôn kiểm tra thanh trạng thái hiển thị **SSH** trước khi chọn trình thông dịch Python – kernel cục bộ trên máy xách tay không thể nhìn thấy GPU ở xa.

<!--en:ae36ea61-->
::: {.slide title="Truy cập từ xa an toàn qua chuyển tiếp cổng SSH"}

<!--en:8effa457-->
[An toàn mạng và môi trường nhiều người dùng]{.kicker}

<!--en:c90594e2-->
- **Tuyệt đối không lắng nghe trên `--ip 0.0.0.0`:** Bất kỳ ai chạm tới cổng Jupyter phơi ra mạng đều có thể chạy lệnh hệ thống tùy ý dưới quyền của bạn; hãy luôn gắn `--ip 127.0.0.1` rồi bắc đường hầm qua SSH (`ssh -N -L`).

<!--en:019657af-->
- **Xung đột cổng ở xa và cục bộ:** Trên máy chủ dùng chung, cổng `8888` có thể đã thuộc về đồng nghiệp (gây báo sai token) hoặc trùng với máy chủ Jupyter đang chạy sẵn trên máy xách tay của bạn; hãy chọn cổng riêng biệt và bật cờ `-o ExitOnForwardFailure=yes`.

<!--en:4cec6655-->
::: {.slide title="Kiểm tra khái niệm: trạng thái kernel và đo thời gian từ xa"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:21e8ffa4-->
Hãy suy nghĩ và trả lời ba câu hỏi chẩn đoán sau:

<!--en:93c420ab-->
1. Một notebook đã lưu gồm 3 ô hiển thị bộ đếm lượt chạy `In [3]`, `In [8]`, `In [9]`. Điều này có chứng minh rằng kết quả đầu ra không thể tái lập không, và ngược lại bộ đếm `In [1]`, `In [2]`, `In [3]` có bảo đảm chắc chắn tính tái lập không?

<!--en:6b470755-->
2. Bạn đo thời gian nhân hai ma trận BF16 kích thước $8192 \times 8192$ trên RTX 4090 bằng `time.perf_counter()` mà không đồng bộ thiết bị và thu được $25\,\mu\text{s}$. Vì sao con số này bất khả thi về mặt vật lý?

<!--en:16e703aa-->
3. Trước khi commit một notebook hoàn chỉnh lên Git, năm bước kiểm tra nào cần có mặt trong danh sách rà soát trước khi chia sẻ?

<!--en:557b98b6-->
**Đáp án:**

<!--en:01374477-->
1. Các khoảng nhảy số (`3, 8, 9`) cho thấy có ô đã chạy lại hoặc bị xóa, tức là *cảnh báo* nguy cơ có trạng thái ẩn nhưng chưa chứng minh đầu ra bị sai; ngược lại, `1, 2, 3` **vẫn không đảm bảo tính tái lập** nếu có ô bị sửa mã *sau khi* đã bấm chạy. Chỉ thao tác **Restart and Run All** mới kiểm chứng được sự thống nhất.

<!--en:1941631b-->
2. Phép nhân ma trận cỡ $8192^3$ đòi hỏi $2 \times 8192^3 \approx 1.1 \times 10^{12}\text{ FLOPs}$. Hoàn thành trong $25\,\mu\text{s}$ đồng nghĩa thông lượng đạt $44{,}000\text{ TFLOP/s}$ (gấp $\sim 270\times$ mức đỉnh bf16 $165\text{ TFLOP/s}$ của card 4090) – thực chất bạn chỉ vừa đo **chi phí phát lệnh kernel CUDA phía CPU** chứ không phải thời gian GPU thực thi.

<!--en:fffd59b0-->
3. (i) Khởi động lại kernel và chạy toàn bộ; (ii) không phụ thuộc đường dẫn cá nhân hay tệp tải về không ghi nhận; (iii) xóa sạch khóa bí mật/token khỏi đầu ra; (iv) cắt gọn nhật ký tiến trình nhiễu; (v) ghi rõ thông số môi trường và phần cứng.

<!--en:da08c547-->
::: {.slide title="Tóm tắt: phát triển tương tác có tính tái lập"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:ef880b34-->
- **Tính tái lập và môi trường:** Luôn chạy **Restart Kernel and Run All Cells**, khóa chặt gói phụ thuộc bằng `uv pip sync` và xác nhận `sys.executable` ngay ở ô 1.

<!--en:62e2bb23-->
- **Kỷ luật tài nguyên và đo thời gian:** Tắt các kernel GPU mồ côi trong bảng **Running** của JupyterLab, đồng thời đồng bộ luồng GPU trước khi bấm dừng đồng hồ đo hiệu năng.

<!--en:f90b0e06-->
- **An toàn khi làm việc từ xa:** Chỉ gắn Jupyter vào `127.0.0.1` và bắc đường hầm SSH kèm `ExitOnForwardFailure=yes` hoặc dùng VS Code Remote SSH.
