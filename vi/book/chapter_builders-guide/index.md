<!--en:f5b9081b-->
# Tính toán học sâu

<!--en:d5436961-->
Cho tới nay ta vẫn dựa vào các framework để tự động quản lý việc xây dựng mô hình, tham số, khởi tạo và thực thi trên thiết bị ở phía hậu trường. Để bước từ những bản mẫu giáo trình lên các hệ thống quy mô triển khai thực tế, ta buộc phải mở chiếc hộp đen đó ra. Huấn luyện một mô hình ngôn ngữ 8 tỷ tham số ở định dạng dấu phẩy động 32-bit bằng Adam đòi hỏi tới 128 GB bộ nhớ cho tham số, gradient và trạng thái bộ tối ưu trước cả khi lưu bất kỳ một giá trị kích hoạt nào, đồng thời chạy trải rộng trên hàng nghìn GPU nơi các sự cố phần cứng làm gián đoạn quá trình huấn luyện sau mỗi vài giờ. Ở quy mô ấy, việc hiểu thấu cách các framework biểu diễn, khởi tạo, tính toán và lưu trữ bền vững mô hình là điều thiết yếu.

<!--en:6ddf6de1-->
Mọi nội dung trong chương này đều được xây dựng xoay quanh một cấu trúc dữ liệu trung tâm duy nhất: mạng nơ-ron là một *cây mô-đun* có các nút lá nắm giữ *trạng thái* của mạng (bao gồm cả tham số khả huấn lẫn bộ đệm cố định), mỗi thành phần được định danh duy nhất bằng đường dẫn tính từ nút gốc. Nửa đầu chương phát triển lớp trừu tượng cấu trúc đó và chỉ ra cách các phép toán của framework duyệt qua nó. Ta bắt đầu với phân cấp mô-đun, đăng ký bộ chứa, kết nối tắt phần dư, suy luận kích thước trễ và bộ dựng hướng cấu hình (:numref:`sec_model_construction`), sau đó mở cây trạng thái để tách bạch tham số khả huấn khỏi bộ đệm không huấn luyện, suy ra mức sàn bộ nhớ 16 byte trên mỗi tham số khi huấn luyện Adam ở fp32, đếm số lượng tham số mà không cần cấp phát vùng nhớ, cũng như chia sẻ hoặc đóng băng trọng số (:numref:`sec_parameters`). Tiếp theo, ta chuyển từ quy tắc phương sai trên từng tầng đơn lẻ sang khởi tạo trên toàn cây và khởi tạo mạng phần dư, giải thích vì sao các nhánh phần dư chưa co giãn khuếch đại phương sai kích hoạt theo $(1 + g^2)^N$ và cách phép co giãn phép chiếu đầu ra theo $1/\sqrt{N}$ hoặc khởi tạo bằng không giúp ổn định các chồng mạng sâu (:numref:`sec_init_param`), trước khi mở rộng framework bằng các tầng phi trạng thái, tầng có tham số (`RMSNorm`), tầng bộ đệm cố định (`RandomFeatures`) và các quy tắc truyền ngược tùy chỉnh qua ước lượng truyền thẳng (:numref:`sec_custom_layer`).

<!--en:9959aaf9-->
Nửa sau của chương chuyển trọng tâm từ cấu trúc mô hình sang biểu diễn số học, lưu trữ bền vững, thực thi phần cứng và chẩn đoán hệ thống. Ta so sánh fp32, fp16 và bf16, giải thích lý do các trọng số 16-bit làm tròn mất những lượng cập nhật nhỏ cũng như cách huấn luyện độ chính xác hỗn hợp ghép cặp trọng số gốc fp32 với tính toán 16-bit kèm co giãn hàm mất mát cho fp16 (:numref:`sec_numerics`). Tiếp đó, ta đối chiếu các tệp lưu trữ `pickle` thiếu an toàn với định dạng `safetensors` không chứa mã thực thi, xây dựng các bản checkpoint huấn luyện nguyên tử gồm năm thành phần cho phép khôi phục khớp từng bit, đồng thời kiểm tra các khóa bị thiếu hoặc thừa khi nạp những mạng xương sống tiền huấn luyện (:numref:`sec_read_write`). Cuối cùng, ta đặt tensor và mô hình lên GPU, đo thời gian chính xác trên hàng đợi lệnh bất đồng bộ, mổ xẻ bộ nhớ GPU song hành với kỹ thuật checkpoint kích hoạt $O(\sqrt{K})$ (:numref:`sec_use_gpu`), và kết hợp kiểm soát hạt giống giả ngẫu nhiên cùng tính tất định trên GPU với các hook truyền xuôi và truyền ngược không xâm lấn (:numref:`sec_repro`).

<!--en:5dd576ec-->
## Tài liệu và đọc thêm {.unnumbered}

<!--en:a64691d2-->
Các tài nguyên dưới đây đồng hành cùng các mục trong chương này; mỗi tài nguyên đều ghi rõ mục tương ứng. Tất cả đều được truy cập miễn phí trực tuyến trừ những chỗ có ghi chú riêng.

<!--en:f3e47eb0-->
**Sách**

<!--en:d3974bde-->
- [Deep Learning with PyTorch (Stevens, Antiga & Viehmann)](https://web.archive.org/web/20211012030609/https://pytorch.org/assets/deep-learning/Deep-Learning-with-PyTorch.pdf): bản PDF miễn phí từ nhóm phát triển PyTorch (bản lưu trữ); Phần 1 trình bày về tensor, bộ nhớ lưu trữ, autograd và `nn.Module` ở cùng mức độ chi tiết với :numref:`sec_model_construction` và :numref:`sec_parameters`.

<!--en:d790fd9e-->
- [Machine Learning Systems (Vijay Janapa Reddi)](https://mlsysbook.ai/): đọc trực tuyến miễn phí; cung cấp góc nhìn hệ thống bao quanh chương này, bao quát các framework, đường ống dữ liệu, hạ tầng huấn luyện và triển khai hiệu quả (:numref:`sec_use_gpu`, :numref:`sec_repro`).

<!--en:51311a3d-->
**Khóa học và bài giảng video**

<!--en:c7ced7f4-->
- [CMU 10-414/714: Deep Learning Systems (Chen & Kolter)](https://dlsyscourse.org/): chuỗi bài giảng và bài tập miễn phí nơi người học tự xây dựng "needle", một framework thu nhỏ có autograd, mô-đun, khởi tạo và hỗ trợ GPU (:numref:`sec_model_construction`, :numref:`sec_init_param`, :numref:`sec_use_gpu`).

<!--en:7dee2f99-->
- [Neural Networks: Zero to Hero (Andrej Karpathy)](https://karpathy.ai/zero-to-hero.html): chuỗi video miễn phí tự tay xây dựng autograd, mô-đun và vòng lặp huấn luyện từ đầu bằng Python thuần (:numref:`sec_model_construction`, :numref:`sec_custom_layer`).

<!--en:b066c45d-->
- [fast.ai Part 2: Deep Learning Foundations (Howard et al.)](https://course.fast.ai/Lessons/part2.html): khóa học miễn phí tái xây dựng một framework huấn luyện đi lên từ các phép toán tensor, bao gồm mô-đun, khởi tạo và độ chính xác hỗn hợp (:numref:`sec_model_construction`, :numref:`sec_init_param`, :numref:`sec_numerics`).

<!--en:b24c3731-->
**Hướng dẫn, bài viết kỹ thuật và tài liệu tương tác**

<!--en:84cbfaef-->
- [PyTorch internals (Edward Yang)](http://blog.ezyang.com/2019/05/pytorch-internals/): chuyến tham quan có hướng dẫn về tensor, bước nhảy bộ nhớ (stride), cơ chế điều phối và autograd bên trong PyTorch, sâu hơn một tầng bên dưới :numref:`sec_model_construction`.

<!--en:565210e5-->
- [JAX: The Sharp Bits](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html): hàm thuần khiết, khóa PRNG tường minh và các ràng buộc JIT, đúc kết triết lý thiết kế lập trình hàm đằng sau JAX thành danh sách những cạm bẫy thực tế cần lưu ý (:numref:`sec_parameters`, :numref:`sec_repro`).

<!--en:599e8531-->
- [Train With Mixed Precision (NVIDIA)](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html): tài liệu hướng dẫn chính hãng về số học fp16/bf16 và co giãn hàm mất mát được chắt lọc lại trong :numref:`sec_numerics`.

<!--en:57c07d87-->
- [What Every Computer Scientist Should Know About Floating-Point Arithmetic (David Goldberg)](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html): tài liệu tham khảo kinh điển đứng sau mọi vấn đề làm tròn và tràn số trong :numref:`sec_numerics`.

<!--en:3dcc9c62-->
- [Making Deep Learning Go Brrrr From First Principles (Horace He)](https://horace.io/brrr_intro.html): bài phân tích từ những nguyên lý đầu tiên về tính toán, băng thông bộ nhớ và chi phí phụ trợ của framework (:numref:`sec_use_gpu`).

<!--en:d8f41a16-->
- [safetensors (Hugging Face)](https://huggingface.co/docs/safetensors/index): định dạng tệp giúp chia sẻ trọng số mà không thực thi mã khi nạp, cùng lý do nó thay thế các tệp checkpoint dựa trên pickle (:numref:`sec_read_write`).

<!--en:00a668af-->
- [Reproducibility (PyTorch notes)](https://pytorch.org/docs/stable/notes/randomness.html): các cờ đảm bảo tính tất định, chi phí hiệu năng và những giới hạn của chúng, bổ trợ trực tiếp cho :numref:`sec_repro`.

<!--en:d63f4e40-->
**Các bài báo nền tảng**

<!--en:6dad5c08-->
- [Automatic Differentiation in Machine Learning: a Survey (Baydin, Pearlmutter, Radul & Siskind, 2018, *JMLR*)](https://jmlr.org/papers/v18/17-468.html): bài tổng quan chuẩn mực về vi phân tự động chế độ xuôi và chế độ ngược, thuật toán đứng sau mọi gradient tùy chỉnh trong :numref:`sec_custom_layer`.

<!--en:f8791fdd-->
- [Mixed Precision Training (Micikevicius et al., 2018)](https://arxiv.org/abs/1710.03740): công trình khởi nguồn công thức kết hợp fp16 + trọng số gốc + co giãn mất mát trong :numref:`sec_numerics`.

<!--en:303a71d3-->
- [PyTorch: An Imperative Style, High-Performance Deep Learning Library (Paszke et al., 2019)](https://arxiv.org/abs/1912.01703): lý giải thiết kế (thực thi tức thời, autograd, bộ cấp phát lưu đệm) cho phong cách lập trình mệnh lệnh của :numref:`sec_model_construction` và :numref:`sec_use_gpu`.

<!--en:8c19e674-->
Tính toán học sâu: từ mã nguồn thử nghiệm đến hệ thống thực tế<br>**cây mô-đun · trạng thái tham số · khởi tạo · tầng tùy chỉnh · số học · checkpoint · GPU · tính tái lập**

<!--en:7ca5d243-->
::: {.slide title="Mở rộng quy mô từ mạng MLP 4 mảng lên mô hình nền tảng 8B"}

<!--en:961550ab-->
[Thách thức hệ thống]{.kicker}

<!--en:f970f620-->
- **Dung lượng bộ nhớ (mức sàn `128 GB`):** Lưu trọng số 8B chỉ tốn `16 GB` ở `bfloat16`, nhưng huấn luyện bằng Adam ở `float32` đòi hỏi `128 GB` cho tham số, gradient và các moment bộ tối ưu trước cả khi tính một giá trị kích hoạt nào.

<!--en:c3e2c46f-->
- **Độ ổn định và độ chính xác số học:** Các nhánh phần dư chưa co giãn làm phương sai kích hoạt bùng nổ $2^{32}$ lần qua 32 khối, trong khi trọng số 16-bit âm thầm làm tròn mất các lượng cập nhật nhỏ.

<!--en:075308b7-->
- **Khả năng chịu lỗi, bảo mật và GPU bất đồng bộ:** Checkpoint nguyên tử (`96 GB`), `safetensors` chống lỗ hổng thực thi mã từ xa của `pickle`, bộ bấm giờ GPU có đồng bộ hóa và các hook tầng không xâm lấn.

<!--en:798ec937-->
::: {.slide title="Khái niệm trừu tượng thống nhất: mô hình là một cây mô-đun"}

<!--en:fc6976eb-->
[Mô hình tư duy cốt lõi]{.kicker}

<!--en:127806f1-->
- **Định địa chỉ theo đường dẫn có cấu trúc:** Mọi tham số và bộ đệm không huấn luyện đều được định địa chỉ duy nhất bằng đường dẫn đi từ mô-đun gốc (ví dụ: khối 1, tầng 0, trọng số).

<!--en:c82ab8fd-->
- **Duyệt cây thống nhất:** Thiết lập bộ tối ưu, khởi tạo, tuần tự hóa `safetensors`, ép kiểu dữ liệu, đặt lên GPU và gắn hook đều duyệt đệ quy qua các mô-đun con đã đăng ký.

<!--en:d30ce925-->
- **Bất biến đăng ký âm thầm:** Bất kỳ tầng hay tensor nào chỉ lưu trong thuộc tính hoặc danh sách Python thông thường nằm ngoài sổ đăng ký mô-đun đều trở nên vô hình trước bộ tối ưu, checkpoint và GPU.

<!--en:347e847f-->
::: {.slide title="Lộ trình (§{num:chap_computation}): kiến trúc, trạng thái và thực thi"}

<!--en:8b8a96b7-->
[Lộ trình kiến trúc và hệ thống]{.kicker}

<!--en:e20c1d9c-->
- **Cấu trúc và trạng thái mô hình (§§{sec_model_construction}–§{num:sec_custom_layer}):** Cây mô-đun và đăng ký qua `__setattr__`, mức sàn $16\text{ B/param}$ của Adam `fp32`, gắn kết trọng số, co giãn phương sai phần dư $(1+g^2)^N$ ($g = 1/\sqrt{N}$), `RMSNorm`, bộ đệm cố định và ước lượng truyền thẳng.

<!--en:392bb4e2-->
- **Độ chính xác, vào/ra và phần cứng (§§{sec_numerics}–§{num:sec_repro}):** Trọng số gốc `fp32` đi kèm tính toán `bf16`/`fp16`, `safetensors` không sao chép thừa và checkpoint nguyên tử 5 thành phần, hàng đợi GPU bất đồng bộ, checkpoint kích hoạt $O(\sqrt{K})$, gieo hạt giống PRNG và các hook truyền xuôi/ngược.

<!--en:5b6075a6-->
::: {.slide title="Mốc kiểm chuẩn cụ thể xuyên suốt toàn chương"}

<!--en:418d9f93-->
[Các mốc định lượng]{.kicker}

<!--en:84dc51a2-->
- **Quy luật co giãn tham số và bộ nhớ (§§{sec_model_construction}–§{num:sec_parameters}, §{sec_numerics}):** Mạng MLP phần dư 4 khối thử nghiệm ($729{,}866$ tham số) đặt cạnh Llama 3 8B ($291$ tensor, suy luận `bf16` tốn `16 GB`, mức sàn huấn luyện Adam `fp32` tốn `128 GB`).

<!--en:18c93e45-->
- **Ổn định tín hiệu và vào/ra (§{sec_init_param}, §{sec_read_write}):** Hệ số $g = 1/\sqrt{N}$ kìm mức tăng độ lệch chuẩn qua 32 khối ở $\sqrt{e} \approx 1.65\times$ (so với $65{,}536\times$ khi không co giãn); checkpoint 5 thành phần `96 GB` khôi phục khớp từng bit.

<!--en:7b14e43e-->
- **Bộ nhớ kích hoạt (§{sec_use_gpu}):** Chia phân đoạn $K = 16$ khối theo $s = \sqrt{K} = 4$ cắt giảm RAM đỉnh mỗi bước từ $1.1\text{ GiB} \to 0.45\text{ GiB}$.

<!--en:15d021a2-->
::: {.slide title="Cách định hướng học tập trong chương này"}

<!--en:72fdbd10-->
[Hướng dẫn học tập và kỹ thuật]{.kicker}

<!--en:5ba38583-->
Mỗi mục đều kết hợp mã lệnh đa framework chạy được ngay với các phép chẩn đoán hệ thống giúp ngăn ngừa những lỗi huấn luyện âm thầm:

<!--en:93729ff5-->
- **Lộ trình cốt lõi cho mọi bạn đọc:** Hãy đọc **§{sec_model_construction}–§{sec_init_param}** để nắm vững cơ chế đăng ký mô-đun, kiểm kê tham số/bộ đệm và co giãn phương sai phần dư, sau đó đọc **§{sec_numerics}–§{sec_use_gpu}** về độ chính xác hỗn hợp, lưu checkpoint an toàn và quản lý bộ nhớ GPU.

<!--en:39e92d3c-->
- **Đặc thù theo từng framework:** Hãy chú ý kỹ cách framework bạn chọn xử lý bộ chứa dạng danh sách, suy luận kích thước trễ, trạng thái PRNG và biên dịch đồ thị.

<!--en:4b6f6be4-->
- **Thói quen chẩn đoán cần áp dụng ngay:** Đếm số byte tham số và kích hoạt trước khi khởi chạy tác vụ, kiểm chứng độ lệch chuẩn kích hoạt ban đầu chỉ bằng một lượt truyền xuôi, và rà soát các khóa thiếu/thừa mỗi khi nạp trọng số bên ngoài.
