<!--en:6e00f32f-->
# Colab và Kaggle

<!--en:eab65bb5-->
Mục trước đã thiết lập các notebook của cuốn sách ngay trên máy riêng của bạn. Tuy nhiên, nhiều độc giả không có sẵn một cỗ máy phù hợp trong tay: chỉ có máy tính xách tay không có GPU, máy tính trường học không cho phép cài đặt phần mềm hoặc một chiếc máy tính bảng. [Google Colab](https://colab.research.google.com/) và [Kaggle](https://www.kaggle.com/code) phục vụ nhóm độc giả này. Cả hai đều mở notebook trực tiếp trong trình duyệt trên một máy ảo cho mượn theo phiên làm việc, đã cài đặt sẵn Python cùng các framework chính và – trong giới hạn sử dụng – cấp kèm một GPU miễn phí khi còn tài nguyên.

<!--en:cd3448aa-->
Một cỗ máy đi mượn đặt ra câu hỏi mà máy cục bộ không gặp phải: ngày mai quay lại thì thứ gì còn ở đó? Giả sử bạn cài đặt thêm một gói thư viện, tải tập dữ liệu Fashion-MNIST về và huấn luyện bộ phân loại trong một giờ. Nhà cung cấp khởi tạo máy ảo khi bạn kết nối và sẽ xóa sổ cỗ máy đó ngay khi phiên làm việc kết thúc do treo máy không tương tác hoặc chạm trần thời gian sử dụng. Sáng hôm sau mở lại, tệp notebook vẫn còn đó cùng với những tệp bạn đã chủ động lưu vào kho bền vững. Còn gói thư viện vừa cài, tập dữ liệu đã tải và các checkpoint ghi trên ổ đĩa cục bộ thì đều biến mất.

<!--en:df108e15-->
Cách khắc phục là coi môi trường thực thi (runtime) như một thành phần có thể thay thế bất cứ lúc nào. Một notebook ghi rõ cách dựng lại môi trường của chính nó và lưu giữ cẩn thận những gì cần bảo toàn sẽ chạy ổn định như nhau trên Colab, trên Kaggle lẫn trên kernel cục bộ, ngay cả sau khi nhà cung cấp cập nhật ảnh phần mềm hệ thống. Dưới đây chúng ta sẽ xem các nút khởi chạy của cuốn sách điều hướng tới hai nhà cung cấp như thế nào, hai nền tảng khác nhau ở điểm nào và cách viết các ô thiết lập bền bỉ qua mỗi lần cấp máy mới.

<!--en:5f7e7c77-->
![Môi trường thực thi lưu trữ trực tuyến chỉ tồn tại tạm thời; notebook, dữ liệu và checkpoint chỉ trở nên bền vững khi ta chủ động lưu chúng một cách tường minh.](../img/tools-hosted-lifecycle.svg)

<!--en:70177e12-->
:numref:`fig_tools_hosted_lifecycle` minh họa vòng đời đó. Môi trường thực thi có thể dừng sau một khoảng thời gian không hoạt động, chạm giới hạn độ dài phiên, hoặc quay trở lại với một ảnh phần mềm khác hẳn. Chạy lại ô thiết lập hầu như không tốn mấy công sức khi bản thân notebook đã ghi nhận đầy đủ mọi bước cần thiết để tái tạo môi trường, và các notebook của cuốn sách đều được viết theo nguyên tắc này.

<!--en:59e06a93-->
## Khởi chạy notebook của sách

<!--en:d359e4ab-->
Mọi trang sách có chứa mã nguồn đều hiển thị nút điều khiển **Run notebook** với ba tùy chọn: **Colab**, **Kaggle** và **Download**. Nút này bám theo thẻ framework đang mở để cung cấp đúng notebook PyTorch, TensorFlow hoặc JAX của thẻ đó. Khi thẻ đang chọn không có notebook trực tuyến tương ứng – chẳng hạn MXNet – nút sẽ hiển thị *Notebook unavailable*. Những trang mà mã nguồn không phụ thuộc vào framework học sâu nào sẽ cung cấp một notebook NumPy duy nhất. Các tệp notebook này nằm tại đường dẫn cố định trên một nhánh GitHub công khai và lưu kèm mã phiên bản nguồn đã sinh ra chúng. Mọi notebook có nhập `d2l` đều mở đầu bằng một ô thiết lập sinh tự động: giữ nguyên các gói cài đặt sẵn của nhà cung cấp nếu tương thích, cài đúng phiên bản đã được kiểm thử cùng cuốn sách nếu không tương thích, rồi tải các mô-đun phụ trợ `d2l` đúng phiên bản đó từ GitHub về.

<!--en:f4d0ecee-->
![Trang nguồn, nhánh notebook sinh tự động và thao tác khởi chạy trên nhà cung cấp là ba chặng tách biệt với ánh xạ ổn định từ trang sách sang tệp notebook.](../img/tools-notebook-pipeline.svg)

<!--en:4214432d-->
Hai tùy chọn khởi chạy trực tuyến lưu giữ công việc của bạn ở hai nơi rất khác nhau:

<!--en:4dd002f9-->
* **Colab mở một con trỏ trỏ thẳng tới GitHub.** Địa chỉ URL có dạng `colab.research.google.com/github/<org>/<repo>/blob/<branch>/<path>.ipynb`, và mỗi lần mở Colab lại tải bản notebook mới nhất từ GitHub. Bạn luôn nhìn thấy phiên bản xuất bản hiện hành, nhưng mọi chỉnh sửa bạn gõ thêm đều không được ghi ngược lại. Để giữ lại thay đổi, hãy chọn **File → Save a copy in Drive** hoặc tải tệp `.ipynb` về máy.

<!--en:6be96a56-->
* **Kaggle nhập vào một bản sao riêng.** Cuốn sách truyền URL thô của notebook sang trình nhập của Kaggle (`kaggle.com/kernels/welcome?src=...`), tạo mới một notebook riêng tư bên trong tài khoản Kaggle của bạn (do đó bạn cần đăng nhập tài khoản để sử dụng). Bản sao này hoàn toàn độc lập với cuốn sách: nó không tự cập nhật khi sách cập nhật, và bạn lưu giữ chỉnh sửa của mình bằng cách lưu phiên bản mới trên Kaggle.

<!--en:1f667ff8-->
Trong cả hai trường hợp, nút khởi chạy đều trỏ tới một tệp notebook công khai đọc được ngay để bạn kiểm tra trước khi bấm chạy. Hãy giữ đúng thói quen đó với bất kỳ huy hiệu "Open in Colab" nào gặp trên mạng: kiểm tra kho mã gốc và đọc kỹ ô thiết lập trước khi thực thi mã của người khác dưới quyền tài khoản cá nhân của bạn.

<!--en:823b811b-->
## Colab

<!--en:7d6f27f1-->
### Tài nguyên ở gói miễn phí

<!--en:6c892c0d-->
Gói miễn phí của Colab cung cấp cả GPU lẫn TPU, nhưng trang [FAQ](https://research.google.com/colaboratory/faq.html) của dịch vụ không cam kết cứng về loại phần cứng cũng như hạn mức: tính đến tháng 11 năm 2026, tài liệu nêu rõ chủng loại bộ tăng tốc thay đổi theo thời gian và giới hạn sử dụng biến động linh hoạt. Một phiên notebook chạy tối đa 12 giờ tùy theo tình trạng tài nguyên và mức sử dụng của bạn, còn các phiên bỏ không sẽ tự ngắt kết nối. Người dùng miễn phí thường được cấp GPU T4 có 16 GB bộ nhớ, nhưng đây không phải cam kết dịch vụ bắt buộc.

<!--en:5cb02741-->
Trình đơn giao diện chỉ cho thấy thứ bạn yêu cầu chứ không phải thứ bạn thực sự được cấp, vì vậy ta luôn kiểm tra môi trường thực thi trực tiếp bằng mã lệnh:

<!--en:e87e1244-->
Ô mã trên nhận diện Colab thông qua mô-đun `google.colab` được nạp sẵn lúc khởi động, và nhận diện Kaggle qua thư mục làm việc hiện hành. Đối với bộ tăng tốc, PyTorch báo cáo qua `torch.cuda.is_available()` cùng `torch.cuda.get_device_properties(0)`, TensorFlow qua `tf.config.list_physical_devices("GPU")` và JAX qua `jax.devices()`. Ngay cả khi hệ thống báo đã có bộ tăng tốc, điều đó vẫn không đảm bảo khối lượng công việc của bạn nhét vừa bộ nhớ của thiết bị đó.

<!--en:c365252c-->
Ngoài gói miễn phí, Colab bán *đơn vị tính toán* (compute unit) theo hình thức trả theo mức dùng (Pay As You Go) cũng như qua hai gói thuê bao Pro và Pro+. Có số dư đơn vị tính toán giúp tăng quyền ưu tiên tiếp cận bộ tăng tốc nhưng vẫn không bảo đảm chắc chắn một dòng card cụ thể nào. Đơn giá và tốc độ tiêu hao đơn vị tính toán thay đổi theo thời gian, vì vậy hãy đọc kỹ trang thanh toán trước khi ước tính chi phí.

<!--en:581c7d5d-->
### Phiên bản môi trường thực thi và giao diện dòng lệnh

<!--en:c21c85e7-->
Colab cập nhật ảnh phần mềm hệ thống định kỳ, đôi khi làm hỏng một notebook tháng trước vẫn còn chạy tốt. Từ tháng 9 năm 2025, người dùng có thể ghim cố định một *phiên bản môi trường thực thi* gắn mốc thời gian trong **Runtime → Change runtime type**. Tính đến tháng 11 năm 2026, các phiên bản cũ được duy trì trong vòng một năm kể từ ngày phát hành và mất khoảng hai đến ba phút để kết nối. Google khuyến nghị dùng môi trường mới nhất kèm ghim phiên bản thư viện cho đa số công việc thường ngày, và chỉ ghim cứng phiên bản môi trường cho những notebook chia sẻ rộng rãi cho nhiều người như học liệu của một khóa học.

<!--en:6dc18545-->
Công cụ [Colab CLI](https://github.com/googlecolab/google-colab-cli) – phát hành vào tháng 6 năm 2026 cho Linux và macOS – cho phép điều khiển cùng các môi trường thực thi đó ngay từ cửa sổ dòng lệnh hoặc qua tác nhân lập trình: `colab new` cấp phát môi trường mới, `colab exec` chạy kịch bản hoặc notebook trên đó và `colab stop` giải phóng tài nguyên.

<!--en:aa40fa12-->
### Lưu giữ công việc

<!--en:6d02b4cc-->
Colab lưu trữ lâu dài thông qua Google Drive. Thao tác **Save a copy in Drive** lưu bản thân tệp notebook, còn gắn kết Drive (`drive.mount`) là cách thông dụng để giữ lại tập dữ liệu và checkpoint xuyên suốt nhiều phiên làm việc. Một notebook mở trực tiếp từ GitHub không bao giờ tự động lưu ngược lại kho mã. Colab cũng có thể gắn vào một *môi trường thực thi cục bộ* (local runtime), khi đó trang trình duyệt điều khiển máy chủ Jupyter chạy ngay trên máy tính cá nhân của bạn. Chế độ này dịch chuyển hoàn toàn ranh giới bảo mật: mã trong notebook sẽ thực thi với toàn bộ quyền hạn của tiến trình Jupyter cục bộ và tính năng gắn kết Drive không còn hoạt động. Chỉ kết nối chế độ này với những notebook mà bạn hoàn toàn tin tưởng.

<!--en:5d7dc26f-->
## Kaggle

<!--en:6e2e675e-->
### Đầu vào, đầu ra và quản lý phiên bản

<!--en:0b6ef719-->
Kaggle được xây dựng xoay quanh các tập dữ liệu và cuộc thi, nên cơ chế notebook của nền tảng này cũng phản ánh đúng triết lý đó. Ba vùng thư mục quy định cách một notebook Kaggle xử lý tệp:

<!--en:8c9991fd-->
* `/kaggle/input/` chứa các tập dữ liệu, mô hình đính kèm và kết quả đầu ra của những notebook khác, được gắn ở chế độ **chỉ đọc** và có quản lý phiên bản. Tập dữ liệu đã đính kèm không cần tải lại bên trong notebook.

<!--en:9151f4c8-->
* `/kaggle/working/` là thư mục đầu ra có quyền ghi của bạn, với dung lượng 20 GB tính đến tháng 11 năm 2026. Nội dung trong thư mục này chỉ được lưu giữ lâu dài khi bạn tạo các *phiên bản đã lưu* của notebook.

<!--en:a9283fc2-->
* Mọi đường dẫn khác đều là vùng nháp tạm thời sẽ biến mất ngay khi kết thúc phiên làm việc.

<!--en:e23621f2-->
Đặc trưng định hình thứ hai là cơ chế lưu phiên bản. Nút **Save & Run All** thực thi toàn bộ notebook từ trên xuống dưới trong một phiên mới hoàn toàn rồi lưu kết quả thành một phiên bản bất biến gồm đủ đầu vào, mã nguồn, kết quả đầu ra và nhật ký thực thi. Đây chính là thói quen khởi động lại kernel và chạy toàn bộ các ô (:numref:`sec_interactive_development`) được tích hợp thẳng vào nền tảng.

<!--en:45cd8e7d-->
### Hạn ngạch và phần cứng

<!--en:2d2f0dd9-->
Tính đến tháng 11 năm 2026, mỗi tài khoản nhận hạn ngạch GPU hằng tuần là 30 giờ – đôi khi nhiều hơn khi nhu cầu chung cho phép – trên một card P100 hoặc hai card T4, cùng một hạn ngạch TPU hằng tuần tính riêng. Mỗi phiên chạy tối đa 12 giờ trên CPU hoặc GPU và 9 giờ trên TPU. Giao diện notebook hiển thị rõ hạn mức hiện hành của tài khoản; hãy kiểm tra trước khi lên kế hoạch chạy. Kaggle có thể yêu cầu xác minh số điện thoại trước khi bật quyền dùng bộ tăng tốc hoặc kết nối internet.

<!--en:4a8e21c3-->
Quyền truy cập internet được bật tắt theo từng notebook và bị khóa ở một số cuộc thi, do đó một notebook chuẩn mực luôn đính kèm dữ liệu làm đầu vào thay vì tải dữ liệu giữa lúc đang chạy. Công cụ [Kaggle CLI](https://github.com/Kaggle/kaggle-cli) cho phép đẩy, kích hoạt chạy và kéo kết quả notebook cũng như tập dữ liệu ngay từ dòng lệnh trên máy bạn. Hãy cất token xác thực trong trình quản lý bí mật của nhà cung cấp, tuyệt đối không viết trực tiếp vào ô mã.

<!--en:8dd89d9f-->
## Viết notebook khả chuyển

<!--en:f902eb4f-->
### Lựa chọn nhà cung cấp

<!--en:07f573ad-->
Cả hai nhà cung cấp đều chạy tốt các notebook của cuốn sách. Điểm khác biệt nằm ở nơi lưu giữ tệp và kết quả cũng như mức độ dễ dự đoán của hạn ngạch, như được tóm tắt trong :numref:`tab_hosted_notebook_tradeoffs`.

<!--en:fb2f00a4-->
:Đánh đổi giữa hai nền tảng notebook lưu trữ trực tuyến (tính đến tháng 11 năm 2026)

<!--en:7bcb76ac-->
| Nhu cầu | Colab | Kaggle |

<!--en:311b5e65-->
| Mở trực tiếp notebook từ GitHub | Có, tải lại mỗi lần mở | Thao tác nhập tạo bản sao riêng |

<!--en:2fad06ea-->
| GPU miễn phí | Thường là T4; không công bố hạn mức cứng | P100 hoặc 2×T4; công bố rõ 30 giờ/tuần |

<!--en:64755f83-->
| Hạn ngạch dễ dự đoán | Không | Có |

<!--en:22d2a67f-->
| Lưu trữ tệp bền vững | Google Drive | Tập dữ liệu và đầu ra có quản lý phiên bản |

<!--en:c196088c-->
| Lần chạy tái lập được | Tự khởi động lại và chạy hết; ghim phiên bản môi trường | Tạo phiên bản bằng Save & Run All |

<!--en:aef964cf-->
| Quy trình thi đấu dữ liệu | Bên ngoài | Tích hợp gốc |

<!--en:3ba62188-->
| Nâng cấp trả phí | Đơn vị tính toán (Pay As You Go, Pro, Pro+) | Không cần thiết trong phạm vi hạn ngạch công bố |

<!--en:a8882872-->
Khi muốn chạy nhanh một mục trong sách, cơ chế mở trực tiếp từ GitHub của Colab là con đường ngắn nhất. Còn với thí nghiệm gắn chặt với một tập dữ liệu mà bạn muốn chia sẻ hoặc chạy lại nhiều lần, cơ chế đầu vào và đầu ra có quản lý phiên bản của Kaggle phù hợp hơn.

<!--en:eb270f59-->
### Ô thiết lập môi trường

<!--en:368b59fb-->
Vì môi trường thực thi có thể bị thay mới bất cứ lúc nào, bản thân notebook phải mang theo quy trình thiết lập của riêng mình. Một ô thiết lập tốt cần ngắn gọn, lũy đẳng (chạy lặp lại không gây tác dụng phụ) và tường minh: ghim rõ phiên bản, chỉ cài đặt những gì còn thiếu và không chứa thông tin bí mật.

<!--en:15461d5b-->
Hãy tránh đặt lệnh `pip install --upgrade ...` vô điều kiện ở ngay đầu notebook. Lệnh đó phá hỏng môi trường đã được nhà cung cấp kiểm thử đồng bộ, làm chậm mọi lần khởi động và khiến cùng một notebook hôm qua chạy khác hôm nay do phân giải sang bộ gói mới. Thay vào đó, hãy chỉ cài đúng gói đang thiếu ở một phiên bản đã ghim cụ thể. Ngoài ra, vì ảnh hệ thống của nhà cung cấp có thể âm thầm thay đổi bên dưới một notebook không đổi, việc in ra một dấu vân tay môi trường nhỏ gọn giúp kết quả dễ lý giải và báo cáo lỗi hữu ích hơn nhiều:

<!--en:a4385794-->
### Đường dẫn và thông tin bí mật

<!--en:537dadf4-->
Một notebook khả chuyển cũng tránh viết cứng đường dẫn đặc thù của từng nhà cung cấp. Chỉ cần một đoạn mã thích nghi nhỏ để chọn thư mục làm việc, rồi giao toàn bộ thao tác tệp còn lại cho `pathlib`:

<!--en:c293e7fc-->
Cả hai nhà cung cấp đều trang bị trình quản lý bí mật cho các token API, và notebook chỉ nên đọc token từ đó. Tuyệt đối không in token ra màn hình, không lưu trong kết quả đầu ra của ô mã và không commit vào bản sao đã lưu. Một notebook công khai chính là một ấn phẩm thực thi được, và mọi kết quả đầu ra hiển thị trong đó đều là một phần nội dung bạn xuất bản ra công chúng.

<!--en:37364118-->
Những thói quen trên giúp notebook độc lập với cỗ máy đang chạy nó, nhưng chúng không thể kéo dài thời hạn phiên hay bảo đảm chắc chắn có bộ tăng tốc. Khi cần chạy dài hơi với phần cứng được cam kết, :numref:`sec_cloud_instances` sẽ hướng dẫn thuê một cỗ máy do bạn toàn quyền kiểm soát.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:dbb4a686-->
Colab và Kaggle cho mượn miễn phí các môi trường thực thi notebook tạm thời kèm quyền tiếp cận có giới hạn tới GPU và TPU, dù phần cứng không bao giờ được cam kết cứng và luôn cần kiểm tra lại bằng mã lệnh. Hai nút khởi chạy của cuốn sách lưu giữ công việc theo hai cơ chế khác nhau: Colab mở con trỏ trực tiếp tới GitHub mà không lưu ngược chỉnh sửa trừ khi bạn chép notebook sang Drive, trong khi Kaggle nhập hẳn một bản chụp độc lập vào tài khoản của bạn. Hạn mức miễn phí trên Colab biến động theo nhu cầu, đi kèm đơn vị tính toán trả phí để ưu tiên tài nguyên và tùy chọn ghim phiên bản môi trường để đóng băng ảnh container; còn Kaggle công bố hạn ngạch hằng tuần rõ ràng và ghi nhận mỗi lần chạy Save & Run All thành một phiên bản bất biến. Vì bất kỳ máy ảo lưu trữ trực tuyến nào cũng có thể biến mất khi hết thời gian chờ hoặc chạm trần phiên, các ô thiết lập lũy đẳng, thói quen lưu checkpoint tường minh sang kho lưu trữ bền vững và việc cất thông tin xác thực trong trình quản lý bí mật sẽ giúp notebook của bạn khả chuyển qua nhiều nền tảng và bền vững theo thời gian.

<!--en:2294243a-->
## Bài tập

<!--en:7a49166d-->
1. **Kiểm toán ô thiết lập.** Một notebook mở qua huy hiệu "Open in Colab" bắt đầu bằng một ô thiết lập gồm bốn dòng lệnh: chạy `!pip install git+https://github.com/someone/helpers`, tiếp theo là `!curl -fsSL https://example.org/setup.sh | bash`, rồi `from google.colab import drive`, và cuối cùng là `drive.mount("/content/drive")`.
    1. Với từng dòng lệnh, hãy nêu rõ nó thực thi đoạn mã nào hoặc mở quyền cho notebook đọc được vùng dữ liệu nào của bạn. Những phần mã nào trong số đó có thể kiểm tra trước khi ô mã thực thi?
    1. Hãy viết lại hai dòng đầu tiên sao cho đoạn mã mà chúng thực thi được cố định bất biến ngay tại thời điểm bạn đọc kiểm tra.
    1. Bây giờ bạn kết nối chính notebook đó vào môi trường thực thi cục bộ, để trình duyệt điều khiển máy chủ Jupyter chạy ngay trên máy tính cá nhân của bạn. Dòng lệnh nào thay đổi hệ quả mạnh nhất, và vì sao?

<!--en:7a50909d-->
1. [code] **Khởi động lại sau khi cài đặt.** Hãy chạy thí nghiệm sau trong một notebook trực tuyến hoặc trong kernel Jupyter thuộc một môi trường ảo cục bộ mới tạo. Trước hết hãy kiểm tra rằng `"tabulate" in sys.modules` trả về `False`. Cài đặt phiên bản 0.8.10 của gói thư viện nhỏ `tabulate` rồi nhập nó vào. Ở một ô phía sau trong cùng phiên kernel đó, hãy cài đặt phiên bản 0.9.0 mà không khởi động lại kernel.
    1. Hãy in `tabulate.__version__` và `importlib.metadata.version("tabulate")` sau lần cài thứ hai. Vì sao hai giá trị này khác nhau? Giá trị nào phản ánh đúng đoạn mã thực sự đang chạy?
    1. Ô mã tính danh sách `missing` trong mục này dựa vào `importlib.util.find_spec`. Vì sao phép kiểm tra đó bỏ lọt sự lệch pha phiên bản mà bạn vừa quan sát?
    1. Hãy viết hàm `ensure(dist, module, version)` chỉ cài đặt `dist==version` khi bản phân phối đang cài có phiên bản khác, đồng thời trả về cờ báo liệu kernel có bắt buộc phải khởi động lại do `module` đã được nhập từ trước lúc cài hay không. Hãy gọi hàm này hai lần liên tiếp từ một ô thiết lập và xác nhận rằng lần gọi thứ hai không cài đặt thêm gì cả.
   :exlabel:`ex_hosted-notebooks-restart-after-install`

<!--en:9b6d9414-->
1. [code] **Mở rộng dấu vân tay môi trường.** Ô mã tạo `fingerprint` hiện ghi nhận phiên bản Python, phiên bản NumPy và kiến trúc phần cứng máy.
    1. Ô mã này nên ghi nhận thêm phiên bản của mọi framework học sâu đã cài đặt mà cuốn sách sử dụng. Vì sao việc nhập lần lượt tất cả các framework lại là cách tệ để lấy phiên bản của chúng trong ô này?
    1. Hãy mở rộng ô mã để ghi thêm phiên bản các framework đó, tên cùng dung lượng bộ nhớ của từng GPU NVIDIA hiện diện theo kết quả `nvidia-smi`, và các biến môi trường riêng của nhà cung cấp (những biến có tên bắt đầu bằng `COLAB_` hoặc `KAGGLE_`). Ô mã phải chạy tốt trên môi trường chỉ có CPU và phải đọc phiên bản framework từ siêu dữ liệu gói. Khi một framework đã được nhập sẵn trong phiên, hãy ghi kèm thuộc tính `__version__` của nó; bài tập :exref:`ex_hosted-notebooks-restart-after-install` đã chỉ ra vì sao hai con số này có thể khác nhau. Hãy chạy thử trên một nhà cung cấp. Những biến nào được ghi lại sẽ cho thấy nhà cung cấp vừa cập nhật ảnh phần mềm hệ thống?
    1. Một notebook có ô đầu tiên chạy `pip install --upgrade transformers` vẫn hoạt động trơn tru vào thứ Hai nhưng đến thứ Sáu lại báo lỗi nhập mô-đun bên trong `transformers`. Trong tình huống giả định thứ nhất, dấu vân tay ngày thứ Sáu cho thấy cùng ảnh hệ thống nhà cung cấp và cùng phiên bản NumPy như thứ Hai, còn `transformers` đã nhảy từ 4.56.1 lên 4.57.0. Trong tình huống thứ hai, ảnh hệ thống nhà cung cấp đã đổi, NumPy nhảy từ 2.0.2 lên 2.3.1, còn `transformers` vẫn giữ ở 4.56.1. Thay đổi nào đã gây ra lỗi ở từng tình huống? Cần chỉnh sửa notebook như thế nào để ngăn lỗi tái diễn trong mỗi trường hợp?
   :exlabel:`ex_hosted-notebooks-fingerprint-extension`

<!--en:4c633ee7-->
1. [code] **Đường dẫn bền vững và đường dẫn nháp.** Ô mã thiết lập biến `work` hiện chọn `/kaggle/working` trên Kaggle, `/content` trên Colab và thư mục hiện hành ở các môi trường khác.
    1. Trên những môi trường nào trong ba môi trường trên thì một checkpoint ghi vào `work` sẽ còn tồn tại sau khi phiên làm việc kết thúc, và tồn tại dưới hình thức nào?
    1. Hãy thay ô mã đó bằng hàm `locations(root)` trả về một từ điển gồm ba khóa: `inputs` là thư mục đầu vào chỉ đọc; `durable` là thư mục lưu checkpoint sống sót qua phiên làm việc; và `scratch` là vùng nháp có thể biến mất cùng phiên. Đối số `root` biểu diễn thư mục gốc của hệ thống tệp: notebook trực tuyến gọi `locations(Path("/"))`, và hàm kiểm tra `root / "kaggle" / "working"` thay vì kiểm tra cứng `/kaggle/working`. Hãy trả về `None` cho mọi vị trí mà môi trường không có sẵn, chẳng hạn thư mục đầu vào trên Colab. Riêng trên Colab, thư mục bền vững chỉ tồn tại khi Google Drive đã được gắn tại `/content/drive`; việc trả về `None` khi chưa gắn Drive giúp bộ ghi checkpoint từ chối lưu nhầm vào thư mục sẽ biến mất cuối phiên.
    1. Hãy kiểm thử hàm vừa viết ngay trên máy bạn bằng cách truyền vào `root` bốn thư mục tạm: một thư mục chứa `kaggle/input` và `kaggle/working`, một thư mục chỉ chứa `content`, một thư mục chứa `content/drive` và một thư mục rỗng.
   :exlabel:`ex_hosted-notebooks-durable-paths`

<!--en:4a55d993-->
1. **Tiền huấn luyện trên hạn ngạch miễn phí.** ● BERT-base có khoảng 110 triệu tham số. :citet:`Devlin.Chang.Lee.ea.2018` đã tiền huấn luyện mô hình này trong 1 000 000 bước với kích thước batch 256 chuỗi, trong đó 90% số bước dùng chuỗi dài 128 token và phần còn lại dùng chuỗi dài 512 token. NVIDIA công bố hiệu năng đỉnh FP16 của GPU T4 là 65 TFLOP/s. Giả sử quá trình huấn luyện duy trì được 30% mức đỉnh này trên một card T4.
    1. Huấn luyện một mô hình có $N$ tham số trên $D$ token tiêu tốn xấp xỉ $C \approx 6ND$ phép toán dấu phẩy động: hai phép toán cho mỗi tham số trên từng token ở lượt truyền xuôi và bốn phép toán ở lượt truyền ngược (:numref:`sec_scaling-laws`). Hãy ước lượng chi phí tính toán tiền huấn luyện BERT-base theo công thức đó. Quá trình này cần bao nhiêu giờ T4, tương đương bao nhiêu phiên 12 giờ và bao nhiêu tuần hạn ngạch 30 giờ/tuần?
    1. Công thức $6ND$ đã bỏ sót những chi phí nào của quá trình tiền huấn luyện BERT và đếm thừa những phần nào? Hãy xét chi phí tính điểm chú ý ở cả hai độ dài chuỗi (:numref:`sec_scaling-laws` có nêu số hạng hiệu chỉnh), đầu mô hình ngôn ngữ che từ (vốn chỉ dự đoán trên 15% số vị trí) và bảng embedding. Với từng thành phần, việc hiệu chỉnh sẽ làm tăng hay giảm ước lượng, và xấp xỉ bao nhiêu?
    1. :citet:`hoffmann2022training` tìm ra quy tắc phân bổ tối ưu theo chi phí tính toán ở mức khoảng hai mươi token huấn luyện cho mỗi tham số. Theo tỷ lệ phân bổ này, một phiên T4 kéo dài 12 giờ duy nhất sẽ huấn luyện tối ưu mô hình cỡ bao nhiêu tham số trên bao nhiêu token? Hãy so sánh tỷ số token trên mỗi tham số của BERT-base với con số đó.

<!--en:74ddeed9-->
1. [code] **Chu kỳ lưu checkpoint.** ●● Hãy mô hình hóa các sự cố gián đoạn của một phiên trực tuyến – chẳng hạn ngắt kết nối khi nhàn rỗi hoặc bị thu hồi máy ảo – như một quá trình Poisson với thời gian trung bình $M$ giữa hai lần gián đoạn. Quá trình huấn luyện ghi một checkpoint sau mỗi $\tau$ giây tính toán và mỗi lần ghi mất $\delta$ giây. Sau mỗi sự cố gián đoạn, việc kết nối lại và khôi phục checkpoint mới nhất mất $R$ giây, còn phần tính toán kể từ sau checkpoint đó bị mất trắng. Gián đoạn cũng có thể ập đến ngay trong lúc đang khôi phục.
    1. Giả sử $\delta \ll \tau \ll M$. Hãy chứng minh rằng, tính đến bậc nhất, tỷ trọng thời gian thực kỳ vọng tiêu tốn cho việc ghi checkpoint và phần tính toán bị mất đạt giá trị nhỏ nhất tại

       $$\tau^* = \sqrt{2 \delta M},$$

       tức chu kỳ của :citet:`Young.1974`.
    1. Hãy chứng minh rằng thời gian thực kỳ vọng để hoàn tất trọn vẹn một chặng – gồm $\tau$ giây tính toán nối tiếp bởi thao tác ghi checkpoint của nó – bằng

       $$\mathbb{E}[T] = M e^{R/M} \left(e^{(\tau + \delta)/M} - 1\right).$$

       Hãy cực tiểu hóa bằng phương pháp số tỷ số $\mathbb{E}[T]/\tau$ ứng với $\delta/M \in \{0.01, 0.05, 0.1, 0.25, 0.5\}$. Giá trị xấp xỉ $\tau^*$ lệch khỏi điểm tối ưu chính xác bao nhiêu? Thời gian thực kỳ vọng tại $\tau^*$ vượt quá giá trị cực tiểu bao nhiêu? Hãy giải thích vì sao độ lớn của hai mức chênh lệch này lại khác biệt nhiều đến vậy.
    1. Hãy viết mô phỏng Monte Carlo cho quá trình trên và kiểm chứng công thức $\mathbb{E}[T]$ tại một cặp tham số $\delta/M$ và $R/M$ cụ thể.
    1. Một phiên làm việc trên Kaggle kết thúc tại mốc giới hạn cố định 12 giờ thay vì một thời điểm ngẫu nhiên. Lịch lưu checkpoint nên thay đổi thế nào khi biết trước thời điểm xảy ra gián đoạn? Phần nào của phân tích trên vẫn còn áp dụng được khi các lần ngắt kết nối ngẫu nhiên do nhàn rỗi vẫn có thể xảy ra song song?
   :exlabel:`ex_hosted-notebooks-checkpoint-interval`

<!--en:44e5ebc0-->
[Thảo luận](https://d2l.discourse.group/t/36842)

<!--en:eb6f40db-->
Colab và Kaggle: môi trường thực thi tạm thời, hạn ngạch và thiết lập khả chuyển<br>**máy ảo tạm thời · đường ống khởi chạy từ GitHub · đơn vị tính toán Colab · vào/ra có quản lý phiên bản trên Kaggle · thiết lập lũy đẳng · định luật lưu checkpoint của Young**

<!--en:272dbfa2-->
::: {.slide title="Máy đi mượn và bài toán môi trường thực thi tạm thời"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:7f71e984-->
- **GPU trên trình duyệt không cần cài đặt:** Colab và Kaggle cho mượn container cấu hình sẵn kèm GPU miễn phí, rất lý tưởng để chạy notebook từ bất kỳ máy tính xách tay nào.

<!--en:463aa3fd-->
- **Những gì biến mất khi hết phiên:** Ngắt kết nối do nhàn rỗi hoặc chạm trần phiên 12 giờ sẽ **hủy máy ảo**, xóa sạch ổ đĩa tạm cục bộ (`/content`), các gói vừa cài thêm và dữ liệu trong RAM của kernel.

<!--en:74bbc5d0-->
- **Giải pháp kỹ thuật:** Coi mọi máy ảo lưu trữ trực tuyến là tài nguyên dùng rồi bỏ – tái tạo thiết lập ngay ở ô 1 và ghi checkpoint thẳng sang kho lưu trữ bền vững.

<!--en:78e86430-->
::: {.slide title="Vòng đời của môi trường thực thi lưu trữ trực tuyến"}

<!--en:8bcf8712-->
[Mô hình tư duy]{.kicker}

<!--en:cb6e190b-->
Một quy trình làm việc khả chuyển tách bạch trạng thái thực thi tạm thời khỏi lưu trữ bền vững ở mọi chặng của phiên làm việc:

<!--en:9c6649c7-->
- **1. Cấp phát và tái tạo:** Máy ảo mới khởi động từ ảnh container hiện hành của nhà cung cấp; ô thiết lập lũy đẳng ghim phiên bản và chỉ cài những gói còn thiếu.

<!--en:69cf6d67-->
- **2. Tính toán trên ổ tạm:** Không gian SSD cục bộ tốc độ cao (`/content` hoặc vùng nháp) giữ các tệp trung gian tạm thời trong suốt quá trình huấn luyện.

<!--en:dff2ddb7-->
- **3. Lưu trữ bền vững tường minh:** Checkpoint, số liệu đo và bản notebook đã chỉnh sửa phải được đồng bộ sang kho bền vững *trước khi* hết giờ chờ hoặc bị thu hồi máy ảo.

<!--en:3b51e3e8-->
::: {.slide title="Đường ống khởi chạy “Run notebook” của D2L hoạt động như thế nào"}

<!--en:b90f7152-->
[Hạ tầng cuốn sách]{.kicker}

<!--en:490bbe0d-->
Mọi trang sách có mã nguồn trong D2L đều cung cấp trình đơn **Run notebook** (**Colab**, **Kaggle**, **Download**) đồng bộ với thẻ framework đang mở:

<!--en:39a158ef-->
- **Nhánh `notebooks` sinh tự động:** Hệ thống dựng xuất bản các tệp `.ipynb` khép kín mở đầu bằng ô thiết lập tự động kiểm tra phiên bản framework và tải đúng bộ hàm phụ trợ `d2l` tương ứng.

<!--en:c21665aa-->
- **Colab mở con trỏ trực tiếp tới GitHub:** Tải bản notebook công bố mới nhất từ GitHub ở mỗi lần mở – mọi chỉnh sửa đều **không** tự lưu lại trừ khi bạn chọn **File $\to$ Save a copy in Drive**.

<!--en:994e7dbf-->
- **Kaggle nhập một bản sao độc lập:** Tạo bản chụp riêng tư bên trong tài khoản Kaggle của bạn và lưu giữ xuyên suốt các phiên bản bạn chủ động lưu.

<!--en:fe065575-->
::: {.slide title="Kiểm tra an toàn trước khi bấm chạy bất kỳ huy hiệu trực tuyến nào"}

<!--en:7d3bd5b8-->
[An toàn chuỗi cung ứng]{.kicker}

<!--en:123d0fc7-->
- **Rà soát ô thiết lập trước khi nhấn Run:** Lệnh `pip install git+https://...` không ghim mã băm hay `curl ... | bash` sẽ thực thi mã từ xa tùy ý, còn `drive.mount` cấp toàn quyền đọc/ghi vào Google Drive của bạn.

<!--en:4c193d8e-->
- **Ghim mã băm commit SHA bất biến:** Thay các URL nhánh trôi nổi bằng mã băm commit Git 40 ký tự và đọc kỹ kịch bản trước khi chạy.

<!--en:85a51d4b-->
- **Tuyệt đối không gắn notebook chưa tin cậy vào môi trường thực thi cục bộ:** Chế độ thực thi cục bộ chạy mã với đầy đủ quyền người dùng trên máy tính cá nhân của bạn.

<!--en:2282e6ec-->
::: {.slide title="Google Colab: hạn ngạch biến động và đơn vị tính toán"}

<!--en:497b9cc2-->
[Nền tảng Colab]{.kicker}

<!--en:1b1d4e1c-->
- **Gói miễn phí (tháng 11 năm 2026):** Thường cấp GPU NVIDIA **T4 (16 GB VRAM)** với phiên tối đa 12 giờ và ngắt kết nối khá gắt khi nhàn rỗi; tình trạng sẵn có dao động theo nhu cầu.

<!--en:7c631544-->
- **Các gói trả phí (Pay As You Go, Pro, Pro+):** Bán **đơn vị tính toán** để ưu tiên tiếp cận GPU L4 hoặc A100 và chạy nền, dù việc cấp phát vẫn theo cơ chế nỗ lực tối đa.

<!--en:12722816-->
::: {.slide title="Kiểm tra tài nguyên môi trường thực thi được cấp ngay trong mã"}

<!--en:4d016801-->
[Kiểm tra môi trường thực thi]{.kicker}

<!--en:23b64bd5-->
Vì trình đơn của notebook chỉ hiển thị bộ tăng tốc bạn *yêu cầu* chứ không phải thiết bị bộ lập lịch *thực cấp*, hãy luôn xác nhận môi trường bằng mã lệnh:

<!--en:8ee75cf1-->
- **Nhận diện nền tảng lưu trữ:**
  - Colab nạp sẵn `"google.colab" in sys.modules` ngay lúc khởi động kernel.
  - Kaggle gắn `/kaggle/working` làm thư mục đầu ra có quyền ghi.

<!--en:4d4652a4-->
- **Kiểm tra bộ tăng tốc:** Truy vấn `torch.cuda.get_device_properties(0)`, `tf.config.list_physical_devices("GPU")` hoặc `jax.devices()` để xác nhận tên thiết bị và tổng VRAM trước khi bắt đầu chạy.

<!--en:f93a9a9b-->
::: {.slide title="Ghim phiên bản môi trường Colab và công cụ Colab CLI"}

<!--en:58a833e1-->
[Ổn định ảnh hệ thống và tự động hóa]{.kicker}

<!--en:ff00f8eb-->
- **Phiên bản môi trường gắn mốc ngày:** Ghim một ảnh container theo mốc thời gian trong **Runtime $\to$ Change runtime type** giúp cố định phiên bản Python/CUDA/thư viện suốt một năm – rất hợp cho bài tập môn học.

<!--en:bb884fea-->
- **Tự động hóa từ dòng lệnh (Colab CLI):** Các lệnh `colab new`, `colab exec` và `colab stop` cho phép kịch bản cục bộ cùng tác nhân lập trình điều khiển GPU trực tuyến mà không cần mở thẻ trình duyệt.

<!--en:0d2dda41-->
::: {.slide title="Kaggle Notebooks: ngữ nghĩa thư mục và quản lý phiên bản"}

<!--en:975867cc-->
[Nền tảng Kaggle]{.kicker}

<!--en:3bbccae8-->
- **Ba vùng hệ thống tệp:** `/kaggle/input/` gắn tức thì tập dữ liệu/mô hình ở chế độ chỉ đọc; `/kaggle/working/` (20 GB) được bảo toàn vào các phiên bản đã lưu; mọi đường dẫn khác đều là vùng nháp tạm thời.

<!--en:5712e71b-->
- **Chạy hàng loạt bất biến (`Save & Run All`):** Chạy lại toàn bộ notebook từ đầu đến cuối trong một container nền mới tinh rồi chụp lưu trọn bộ mã nguồn, nhật ký và đầu ra trong `/kaggle/working/`.

<!--en:226fb1cd-->
::: {.slide title="Hạn ngạch Kaggle và bài toán số học tiền huấn luyện gói miễn phí"}

<!--en:8a03f687-->
[Định cỡ hạn ngạch]{.kicker}

<!--en:0179c457-->
- **Vì sao tiền huấn luyện toàn phần vượt quá gói miễn phí:** Ở mức duy trì $30\%$ đỉnh $65\text{ TFLOP/s}$ của một card T4 ($19.5\text{ TFLOP/s}$), huấn luyện BERT-base mất $\sim 400\text{ T4 hours}$ – tức hơn **33 phiên mười hai giờ** hay trên 13 tuần hạn ngạch 30 giờ/tuần của Kaggle.

<!--en:787a777a-->
- **Những tác vụ vừa gọn trong một phiên T4 12 giờ ($8.4 \times 10^{17}\text{ FLOPs}$):** Toàn bộ notebook các chương D2L, tinh chỉnh QLoRA 7B–8B, hoặc huấn luyện từ đầu một mô hình cỡ $\sim 85\text{M}$ tham số.

<!--en:7134f784-->
::: {.slide title="Colab so với Kaggle: đặt lên bàn cân các đánh đổi"}

<!--en:95e075b0-->
[Lựa chọn nhà cung cấp]{.kicker}

<!--en:f334ce9a-->
- **Google Colab:** Mở trực tiếp con trỏ từ GitHub (phải chọn **Save a copy in Drive** mới giữ được chỉnh sửa), lưu tệp lâu dài qua `drive.mount` và bán đơn vị tính toán để tiếp cận L4/A100.

<!--en:48fdfb5c-->
- **Kaggle Notebooks:** Nhập thành bản sao độc lập, công bố rõ hạn ngạch **30 giờ/tuần** ($1\times\text{P100}$ hoặc $2\times\text{T4}$), gắn tập dữ liệu có quản lý phiên bản tại `/kaggle/input` và ghi lại các phiên bản bất biến qua **Save & Run All**.

<!--en:b2cc6a12-->
::: {.slide title="Viết các ô thiết lập lũy đẳng"}

<!--en:47c90781-->
[Notebook khả chuyển]{.kicker}

<!--en:42f3e196-->
Vì máy ảo lưu trữ trực tuyến có thể bị thay thế bất cứ lúc nào, notebook phải tự mang theo phần thiết lập của mình mà không làm hỏng môi trường đã kiểm thử sẵn của nhà cung cấp:

<!--en:094d6163-->
- **Kiểm tra trước khi cài:** Dùng `importlib.util.find_spec` (hoặc `importlib.metadata.version`) để chỉ cài đặt những gói còn thiếu ở **phiên bản đã ghim**.

<!--en:c20bddd4-->
- **Không chạy `pip install --upgrade` vô điều kiện:** Lệnh này ghi đè các gói wheel đã kiểm thử của nhà cung cấp, làm chậm lúc khởi động và khiến lần chạy thứ Sáu phân giải ra bộ phụ thuộc khác hẳn thứ Hai.

<!--en:3ad5aafa-->
- **Khởi động lại sau khi nâng cấp gói đã nhập:** Nếu một mô-đun đã nằm trong `sys.modules`, `pip install` chỉ cập nhật siêu dữ liệu trên đĩa (`importlib.metadata.version`) trong khi kernel đang sống vẫn tiếp tục chạy mã cũ trong RAM (`module.__version__`) cho tới khi khởi động lại kernel.

<!--en:9776b334-->
::: {.slide title="Ghi lại dấu vân tay môi trường"}

<!--en:60ad5100-->
[Chẩn đoán trôi dạt ảnh hệ thống]{.kicker}

<!--en:5ee5af83-->
Khi một notebook tuần trước vẫn chạy tốt bỗng nhiên báo lỗi trên môi trường trực tuyến, dấu vân tay môi trường trong nhật ký sẽ giúp phân biệt lỗi mã nguồn với đợt cập nhật ảnh hệ thống của nhà cung cấp:

<!--en:cc3cd267-->
- **Những thông tin cần ghi vào nhật ký đầu ra:**
  - Phiên bản Python, kiến trúc CPU/máy và phiên bản các thư viện cốt lõi (`numpy`, phiên bản siêu dữ liệu của framework).
  - Dòng GPU và dung lượng VRAM được cấp (`nvidia-smi`) cùng các biến ảnh hệ thống của nhà cung cấp (`COLAB_*`, `KAGGLE_*`).

<!--en:c11ca6a7-->
- **Truy vấn siêu dữ liệu mà không cần nhập mô-đun:** Đọc `importlib.metadata.version("torch")` giúp ghi nhận các framework đã cài mà không tốn nhiều giây khởi tạo hay kích hoạt ngầm GPU của những backend không dùng tới.

<!--en:fd24ea34-->
::: {.slide title="Đường dẫn khả chuyển, thông tin bí mật và lưu checkpoint tối ưu"}

<!--en:15560f06-->
[Tính bền vững và bảo mật]{.kicker}

<!--en:bae53399-->
- **Bộ thích nghi đường dẫn và bí mật:** Tự động định tuyến đầu ra về `/kaggle/working`, `/content/drive` hoặc `Path.cwd()`, đồng thời cất token API trong trình quản lý bí mật của nhà cung cấp.

<!--en:cf7ab39f-->
- **Định luật lưu checkpoint của Young ($\tau^* = \sqrt{2\delta M}$):** Nếu mỗi lần lưu mất $\delta = 30\text{ s}$ và sự cố ngắt kết nối xảy ra trung bình mỗi $M = 3\text{ h}$, hãy lưu checkpoint sau mỗi $\tau^* \approx 13.4\text{ min}$.

<!--en:3b6b8e04-->
::: {.slide title="Kiểm tra khái niệm: môi trường thực thi tạm thời và tính khả chuyển"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:cc705585-->
Hãy kiểm tra trực giác của bạn qua ba tình huống thực tế khi dùng notebook trực tuyến:

<!--en:348705b4-->
1. Bạn mở một notebook D2L trên Colab qua nút khởi chạy của sách, dành hai giờ giải bài tập rồi đóng thẻ trình duyệt. Các chỉnh sửa của bạn nằm ở đâu?

<!--en:652606f7-->
2. Trên Colab, bạn lưu checkpoint mô hình vào `/content/checkpoints/` mỗi 15 phút mà không gắn kết Google Drive. Phiên làm việc chạm giới hạn 12 giờ. Những checkpoint nào còn sống sót?

<!--en:e3fe0977-->
3. Trong một kernel đã chạy `import transformers`, một ô phía sau chạy `!pip install transformers==4.57.0`. Vì sao `transformers.__version__` vẫn in ra `4.56.1`?

<!--en:557b98b6-->
**Đáp án:**

<!--en:6d49edc6-->
1. **Không ở đâu cả – chúng đã mất sạch.** Colab chỉ mở một con trỏ chỉ đọc tới GitHub. Để giữ lại chỉnh sửa, bạn bắt buộc phải chủ động chọn **File $\to$ Save a copy in Drive** hoặc tải tệp `.ipynb` về máy trước khi phiên hết hạn.

<!--en:7e4b77df-->
2. **Không còn bản nào.** `/content` là ổ nháp tạm thời của máy ảo sẽ bị xóa sổ cùng container. Trên Colab, bộ ghi checkpoint cần xác nhận `/content/drive` đã được gắn kết (hoặc đồng bộ ra kho lưu trữ ngoài) trước khi bắt đầu đợt chạy dài.

<!--en:dea726bb-->
3. Python lưu đệm các mô-đun đã nhập trong `sys.modules`; việc thay đổi tệp trong `site-packages` trên ổ đĩa không tự nạp lại các đối tượng đang thường trú trong RAM của kernel. Bắt buộc phải khởi động lại kernel sau khi thay đổi gói thư viện.

<!--en:673b7436-->
::: {.slide title="Tóm tắt: kỹ thuật xây dựng notebook trực tuyến khả chuyển"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:16df24f6-->
- **Lưu bản chỉnh sửa và xác nhận phần cứng:** Chép ngay các notebook Colab mở từ GitHub sang Drive, đồng thời kiểm tra thông số GPU thực tế được cấp bằng mã lệnh.

<!--en:101fef21-->
- **Thiết lập lũy đẳng và nhật ký phát hiện trôi dạt:** Kiểm tra bằng `find_spec` trước khi cài các gói đã ghim phiên bản (khởi động lại kernel nếu gói đã được nhập từ trước) và ghi nhật ký dấu vân tay môi trường dạng JSON.

<!--en:bfe798b4-->
- **Checkpoint bền vững và bảo mật khóa:** Ghi checkpoint vào Drive đã gắn kết hoặc `/kaggle/working` theo chu kỳ $\tau^* = \sqrt{2\delta M}$, và luôn giữ khóa API trong trình quản lý bí mật của nhà cung cấp.
