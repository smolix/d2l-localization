<!--en:a04bc782-->
# Cài đặt

<!--en:8f3faf64-->
Để khai thác tối đa cuốn sách này, bạn nên trực tiếp chạy mã nguồn, chỉnh sửa và tự mình thử nghiệm với chúng. Mọi chương đều có sẵn dưới dạng một notebook Jupyter khả thi. Để việc thiết lập trên máy cá nhân thuận tiện nhất có thể, chúng tôi phân phối một gói `.zip` khép kín cho từng framework được hỗ trợ (tải từ trình đơn **Notebook** ở đầu trang). Mỗi gói đều bao gồm các notebook đã có sẵn kết quả đầu ra và hình vẽ để bạn có thể xem ngay lập tức, đi kèm mã nguồn thư viện `d2l` tương ứng cùng các tệp khóa [uv](https://docs.astral.sh/uv/) đã ghim phiên bản cho cả môi trường CPU lẫn GPU.

<!--en:2e4f21f8-->
Dù bạn có thể đọc các kết quả tính sẵn trong notebook mà không cần cài đặt bất kỳ thư viện học sâu nào, việc thực thi và chỉnh sửa mã nguồn đòi hỏi Python, JupyterLab và framework bạn chọn. Các tệp khóa `uv` đi kèm giúp cài đặt một môi trường hoàn chỉnh đã được kiểm thử chỉ bằng vài câu lệnh.

<!--en:c640e612-->
## Lựa chọn framework

<!--en:f8172ba1-->
Nếu bạn chưa có ưu tiên rõ rệt nào, chúng tôi khuyên bạn nên bắt đầu với **PyTorch**, framework duy nhất bao phủ toàn bộ các chương của cuốn sách. Các phần Cơ bản (:numref:`chap_preliminaries` đến :numref:`chap_rnn`), Mô hình ảnh (:numref:`chap_cv`), Toán cho học sâu (:numref:`chap_mdl-linear-algebra` đến :numref:`chap_mdl-dynamics`) và Công cụ cho học sâu (:numref:`chap_appendix_tools`) đều được lập trình trên cả bốn framework (PyTorch, JAX, TensorFlow và MXNet). Phần Chủ đề nâng cao (:numref:`chap_optimization` đến :numref:`chap_diffusion`) được lập trình bằng PyTorch và JAX[, còn phần Mô hình ngôn ngữ (bắt đầu từ :numref:`chap_lm_pretrained`) được lập trình bằng PyTorch]{.content-visible when-profile="staging"}.

<!--en:654dccbc-->
Bạn không cần phần cứng chuyên dụng để bắt đầu: vài chương đầu tiên chạy mượt mà trên bất kỳ CPU máy tính xách tay hiện đại nào. GPU chỉ trở nên hữu ích ở các chương sau khi ta huấn luyện những mạng tích chập lớn hơn, mô hình transformer và các mô hình sinh.

<!--en:1be28c09-->
Các gói notebook tải về khớp với ấn bản đã xuất bản của cuốn sách trên trang web này. Nếu muốn khám phá các tệp nguồn mới nhất, kịch bản dựng sách hoặc môi trường phát triển, bạn cũng có thể sao chép trực tiếp kho mã nguồn từ [GitHub](https://github.com/smolix/d2l-neu):

<!--en:0d8b8cd0-->
Tuy nhiên, nếu chỉ cần đọc và chạy các notebook thì gói `.zip` riêng cho từng framework gọn nhẹ hơn nhiều và đòi hỏi ít gói phụ thuộc dựng sách hơn hẳn.

<!--en:129dda44-->
## Cài đặt `uv`

<!--en:15759085-->
Chúng tôi sử dụng [uv](https://docs.astral.sh/uv/getting-started/installation/) để quản lý cả trình thông dịch Python lẫn các gói phụ thuộc cho notebook, nên bạn không cần Conda hay bản cài đặt Python có sẵn trên máy. Trên macOS hoặc Linux, hãy cài đặt `uv` bằng bộ cài đặt độc lập của nó (hoặc trình quản lý gói của hệ thống):

<!--en:966ef21a-->
Trên Windows PowerShell, hãy chạy:

<!--en:42b16734-->
Nếu bộ cài đặt cập nhật biến môi trường `PATH` của bạn, hãy mở một cửa sổ dòng lệnh mới và kiểm tra xem `uv` đã sẵn sàng chưa:

<!--en:37e592a4-->
Môi trường notebook của chúng tôi hướng tới Python 3.12; nếu máy của bạn chưa có Python 3.12 thì `uv` sẽ tự động tải xuống và quản lý một trình thông dịch biệt lập.

<!--en:b554221e-->
## Tải xuống và giải nén notebook

<!--en:10e19672-->
Hãy tải gói lưu trữ ứng với framework bạn đã chọn từ trình đơn **Notebook** ở đầu trang rồi giải nén. Chẳng hạn, để giải nén gói PyTorch trên macOS hoặc Linux, hãy chạy các lệnh sau trong thư mục tải xuống của bạn:

<!--en:94faaf8b-->
Trên Windows, bạn có thể giải nén tệp `.zip` bằng File Explorer hoặc PowerShell. Hãy chạy mọi câu lệnh tiếp theo từ bên trong thư mục vừa giải nén, nơi chứa `pyproject.toml`, mã nguồn gói `d2l/` và các tệp khóa `uv`.

<!--en:a6ea99ac-->
## Thiết lập môi trường CPU

<!--en:3f68b305-->
Chúng tôi khuyên bạn nên bắt đầu với môi trường CPU để kiểm tra nhanh thiết lập của mình. Bên trong thư mục notebook đã giải nén, hãy tạo một môi trường ảo Python 3.12 biệt lập và đồng bộ hóa nó với tệp khóa CPU đã ghim phiên bản:

<!--en:0ebc3709-->
Nếu bạn đang chạy MXNet trên máy Mac dùng chip Apple Silicon, hãy đồng bộ hóa với tệp khóa dành riêng cho macOS của nó:

<!--en:ea000e91-->
Đối với MXNet trên Linux, `pylock.cpu.toml` sử dụng gói wheel Linux `x86-64` được phân phối kèm theo [bản phát hành MXNet 2.0 được duy trì](https://github.com/smolix/mxnet/releases/tag/mxnet-2.0.0.zombie.1) của chúng tôi. Lưu ý rằng các bản dựng MXNet chỉ khả dụng cho Linux (`x86-64`) và macOS (Apple Silicon); trên Windows, vui lòng sử dụng PyTorch, JAX hoặc TensorFlow, hay chạy notebook trong môi trường đám mây lưu trữ sẵn. Đối với PyTorch, JAX và TensorFlow, `pylock.cpu.toml` sẽ tự động chọn các gói phù hợp với hệ điều hành và kiến trúc phần cứng của bạn.

<!--en:4d95a546-->
Sau khi môi trường đã được đồng bộ hóa, hãy khởi chạy JupyterLab:

<!--en:28f23ec3-->
Thông thường JupyterLab sẽ tự động mở một thẻ mới trên trình duyệt web mặc định của bạn; nếu không, hãy sao chép và dán địa chỉ cục bộ `http://localhost:...` được in ra trên cửa sổ dòng lệnh. Cờ `--no-sync` báo cho `uv` chạy trực tiếp bên trong đúng môi trường CPU hoặc GPU mà bạn vừa đồng bộ hóa bằng `uv pip sync`.

<!--en:0c4d418d-->
Đối với phần Mô hình ngôn ngữ (:numref:`chap_lm_pretrained` trở đi), gói PyTorch (`d2l-pytorch.zip`) còn đi kèm `pylock.lm-cpu.toml` và `pylock.lm-gpu.toml`, bổ sung thêm Hugging Face `transformers`, `accelerate`, trình khách OpenAI cùng các thư viện truy hồi và tuyển chọn dữ liệu bên trên PyTorch. Hãy giữ những gói phụ thuộc mở rộng này trong một môi trường ảo `.venv-lm` riêng biệt để môi trường chính `.venv` luôn gọn nhẹ:

<!--en:ecf475a5-->
## Thiết lập môi trường GPU

<!--en:48c6eb2f-->
Các tệp khóa GPU đi kèm tái tạo lại đúng những môi trường tăng tốc phần cứng được dùng để thực thi cuốn sách này. Chúng hướng tới các máy Linux (`x86-64`) được trang bị GPU NVIDIA. Trước khi cài đặt môi trường GPU, hãy xác nhận rằng trình điều khiển NVIDIA đang hoạt động và nhận diện được thiết bị:

<!--en:8c2464eb-->
Từ thư mục notebook đã giải nén, hãy tạo môi trường ảo (nếu bạn chưa tạo) và đồng bộ hóa nó với tệp khóa GPU:

<!--en:a65ba9af-->
Bạn không cần tạo môi trường ảo riêng để chuyển từ CPU sang GPU: chạy `uv pip sync pylock.gpu.toml` trong môi trường hiện có sẽ thay thế gọn gàng các gói CPU bằng các gói GPU tương ứng (và tương tự, `VIRTUAL_ENV=.venv-lm uv pip sync pylock.lm-gpu.toml` sẽ nâng cấp môi trường Mô hình ngôn ngữ trong gói PyTorch). Các tệp khóa GPU ghim những ngăn xếp tăng tốc sau:

<!--en:92d52e20-->
* **PyTorch:** các gói wheel CUDA 12.8.

<!--en:17405190-->
* **JAX:** bản phân phối pip CUDA 12.

<!--en:30a2aa80-->
* **TensorFlow:** bản phân phối `and-cuda` kèm các thư viện CUDA đóng gói sẵn.

<!--en:aab96f43-->
* **MXNet:** bản dựng CUDA 13.3 được duy trì từ `smolix/mxnet`.

<!--en:47e45ce5-->
Vì ngăn xếp phần mềm GPU phụ thuộc vào hệ điều hành, trình điều khiển nhân và kiến trúc GPU, tệp khóa ghim sẵn đôi khi có thể khác với cấu hình mà máy cụ thể của bạn yêu cầu. Nếu `pylock.gpu.toml` không tương thích với phần cứng hoặc hệ điều hành của bạn, hãy tham khảo hướng dẫn cài đặt chính thức của [PyTorch](https://pytorch.org/get-started/locally/), [JAX](https://docs.jax.dev/en/latest/installation.html) hoặc [TensorFlow](https://www.tensorflow.org/install/pip). Bạn luôn có thể dùng tệp khóa CPU cho những chương đầu và chuyển sang dịch vụ notebook lưu trữ trực tuyến (:numref:`sec_hosted_notebooks`) hoặc máy ảo GPU trên đám mây (:numref:`sec_cloud_instances`) khi học tới các chương đòi hỏi nhiều năng lực tính toán hơn ở cuối sách.

<!--en:707e075f-->
## Kiểm tra cài đặt

<!--en:6f9cdc79-->
Bạn có thể xác minh rằng framework đã được cài đặt đúng cách và kiểm tra xem nó có nhận diện được bộ tăng tốc GPU hay không bằng một câu lệnh một dòng:

<!--en:a63a46cd-->
Trên bản cài đặt chỉ dùng CPU, dòng thứ hai in ra `False`; khi có sẵn GPU NVIDIA, nó sẽ in ra `True`.

<!--en:0099091a-->
Trên bản cài đặt chỉ dùng CPU, `jax.devices()` liệt kê một thiết bị CPU duy nhất; khi có sẵn GPU NVIDIA, nó sẽ liệt kê các thiết bị GPU của bạn.

<!--en:1bb1e073-->
Trên bản cài đặt chỉ dùng CPU, `list_physical_devices('GPU')` trả về danh sách rỗng `[]`; khi có sẵn GPU NVIDIA, nó sẽ liệt kê các thiết bị GPU của bạn.

<!--en:f897c06d-->
Trên bản cài đặt chỉ dùng CPU, `num_gpus()` in ra `0`; khi có sẵn GPU NVIDIA, nó sẽ in ra số lượng GPU phát hiện được.

<!--en:4f53fce8-->
## Khai báo thư viện chuẩn

<!--en:3befd324-->
Mọi notebook trong cuốn sách này đều mở đầu bằng một ô mã khai báo chuẩn dùng để nhập mô-đun tích hợp sẵn `math` của Python cho các hàm và hằng số vô hướng, thư viện NumPy dưới bí danh tiêu chuẩn `np` cho mảng trên CPU, bản thân framework học sâu đang dùng và nhánh hậu phương tương ứng của thư viện đồng hành dưới tên `d2l`:

<!--en:e45921e3-->
Ở đây `torch` là gói cốt lõi của PyTorch. Mô-đun `nn` của nó cung cấp các tầng mạng nơ-ron và hàm mất mát dưới dạng các lớp có trạng thái, trong khi `F` (`torch.nn.functional`) cung cấp các phép toán tương ứng dưới dạng hàm phi trạng thái như `F.relu` và `F.cross_entropy`.

<!--en:f0b6ed27-->
Ở đây `jax` cung cấp các phép biến đổi hàm (như `jax.grad` và `jax.jit`) cùng cơ chế quản lý khóa PRNG tường minh, trong khi `jnp` cung cấp giao diện mảng tương thích NumPy chạy trên bộ tăng tốc. Ta xây dựng các tầng và mô hình mạng nơ-ron bằng mô-đun `nnx` của Flax rồi huấn luyện chúng bằng các bộ tối ưu hóa và lịch tốc độ học từ `optax`.

<!--en:037884d1-->
Ở đây TensorFlow được nhập dưới bí danh quen thuộc `tf`, với các tầng mạng nơ-ron bậc cao và lớp trừu tượng mô hình nằm trong `tf.keras`.

<!--en:2055c50f-->
Vì mô-đun mảng của MXNet phản chiếu giao diện lập trình của NumPy, ta nhập nó dưới tên `mnp` để `np` luôn chỉ rõ NumPy tiêu chuẩn. Mô-đun `npx` bổ sung các phần mở rộng cho học sâu, `autograd` ghi lại đồ thị tính toán phục vụ vi phân tự động, `gluon` và `nn` cung cấp các tầng mạng nơ-ron, còn `init` cung cấp các bộ khởi tạo tham số. Lời gọi `npx.set_np()` kích hoạt ngữ nghĩa mảng tương thích NumPy của MXNet.

<!--en:db60fd12-->
Lệnh nhập cuối cùng gắn nhánh hậu phương tương ứng trong gói thư viện đồng hành của cuốn sách vào tên thống nhất `d2l`. Bất cứ khi nào một mục định nghĩa và giải thích một hàm hoặc lớp trợ giúp tái sử dụng được đánh dấu bằng `#@save`, đối tượng đó sẽ được xuất vào `d2l` để các chương sau có thể gọi lại gọn gàng mà không cần lặp lại định nghĩa.

<!--en:86174fac-->
Để trình bày cuốn sách gọn gàng, chúng tôi chỉ in ô khai báo thư viện chuẩn này một lần duy nhất ngay tại đây. Các notebook Jupyter tải về và lưu trữ trực tuyến đều chèn sẵn ô này ở đầu mỗi tệp để từng notebook có thể chạy độc lập, trong khi ấn bản web và PDF mở đầu mỗi mục trực tiếp bằng phần mã nguồn đặc thù của chủ đề đó. Bất cứ khi nào một notebook cần thêm thư viện phụ trợ (chẳng hạn Gymnasium trong các chương học tăng cường) hoặc cần cấu hình cờ trình biên dịch trước khi khởi tạo framework, chúng tôi sẽ hiển thị tường minh ô thiết lập bổ sung ấy. Việc vẽ đồ thị không đòi hỏi mã khung rườm rà nào: mặc định Jupyter sẽ hiển thị hình vẽ ngay trong dòng.

<!--en:068ea902-->
## Dữ liệu, mô hình và dung lượng đĩa

<!--en:0663fe11-->
Mặc dù gói lưu trữ `.zip` bao gồm toàn bộ các notebook, kết quả đầu ra tính sẵn và hình minh họa, nó không đóng gói kèm các tập dữ liệu huấn luyện kích thước lớn hay trọng số mô hình tiền huấn luyện. Thay vào đó, các notebook sẽ tự động tải những tài nguyên này trong lần sử dụng đầu tiên và lưu vào thư mục bộ nhớ đệm cục bộ. Nhờ vậy, bạn có thể đọc notebook và xem kết quả lưu sẵn hoàn toàn ngoại tuyến, nhưng khi thực thi các notebook phụ thuộc dữ liệu bạn sẽ cần kết nối internet hoạt động cùng dung lượng đĩa trống bổ sung.

<!--en:a9822b41-->
Cuối cùng, hãy lưu ý rằng một số chương nâng cao ở phần sau của cuốn sách đòi hỏi nhiều bộ nhớ hoặc năng lực tính toán hơn mức một máy tính xách tay thông thường cung cấp. Hãy bắt đầu với môi trường CPU cho các chương nền tảng, rồi chuyển sang GPU cục bộ hoặc máy chủ đám mây khi khối lượng tính toán yêu cầu. Nếu bạn đang cân nhắc mua sắm phần cứng chuyên dụng cho học sâu, :numref:`sec_hardware_buyers` đưa ra những hướng dẫn thực tế về các tiêu chí cần lưu tâm.
