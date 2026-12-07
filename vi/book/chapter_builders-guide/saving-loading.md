<!--en:f44e2bdc-->
# Lưu, nạp và trọng số tiền huấn luyện

<!--en:825598a2-->
Một mạng nơ-ron đã huấn luyện thực chất lại mong manh đáng ngạc nhiên: nó chỉ tồn tại trong bộ nhớ của tiến trình đã huấn luyện ra nó. Ngay khoảnh khắc tiến trình đó kết thúc (dù vì kịch bản đã chạy xong, gặp lỗi, vướng dây nguồn máy chủ hay chạy trên máy ảo đám mây có thể bị thu hồi), mọi trọng số học được đều biến mất trừ khi được lưu xuống đĩa. Với các mô hình đồ chơi ở những chương trước, mất tiến độ chỉ tốn vài phút. Ở quy mô hiện đại, điều đó có thể xóa sổ hàng tuần tính toán, và lỗi phần cứng không phải là ngoại lệ hiếm hoi mà là chuyện thường ngày. Trong suốt khoảng thời gian 54 ngày tiền huấn luyện Llama 3 bản 405B trên tối đa 16 384 GPU, Meta ghi nhận 419 lần gián đoạn ngoài dự kiến, trung bình cứ khoảng ba giờ lại xảy ra một lần :cite:`Grattafiori.Dubey.Jauhri.ea.2024`. Nếu không có cơ chế lưu checkpoint và khôi phục chạy tiếp đáng tin cậy, một quá trình huấn luyện ở quy mô đó không bao giờ có thể hoàn tất.

<!--en:f165cb98-->
Lưu trọng số còn phục vụ mục đích thứ hai phổ biến không kém: chia sẻ các mô hình đã huấn luyện để người khác có thể chạy suy luận hoặc tinh chỉnh mà không phải huấn luyện lại từ đầu (:numref:`sec_fine_tuning`). Cả hai quy trình đều đặt ra chung những câu hỏi thực tiễn: chính xác những gì cần được ghi xuống đĩa, định dạng tệp nào an toàn khi nạp và làm thế nào để kiểm chứng rằng các trọng số khớp với kiến trúc mô hình của ta?

<!--en:d3955fb7-->
Câu trả lời cho việc cần lưu *những gì* suy ra trực tiếp từ :numref:`sec_parameters`. Một mô hình bao gồm mã nguồn cộng với trạng thái: mã nguồn định nghĩa kiến trúc và lượt truyền xuôi, còn *trạng thái* là tập hợp các tensor được đặt tên (gồm cả tham số lẫn bộ đệm) sinh ra từ quá trình huấn luyện. Ta chỉ tuần tự hóa phần trạng thái dưới dạng ánh xạ từ tên sang tensor, rồi tái tạo mô hình bằng cách khởi tạo kiến trúc trong mã nguồn và nạp các tensor đó trở lại. Khôi phục một quá trình huấn luyện bị gián đoạn còn đòi hỏi nhiều hơn thế: ngoài trọng số mô hình, ta phải lưu cả trạng thái bộ tối ưu (như các moment trượt của Adam), trạng thái của các bộ sinh số ngẫu nhiên, bộ đếm bước và cấu hình kiến trúc, khiến một bản checkpoint huấn luyện lớn gấp nhiều lần tệp trọng số dùng cho suy luận.

<!--en:33e33be8-->
Trong mục thực hành này, trước hết chúng ta kiểm tra và tuần tự hóa trạng thái mô hình, sau đó đối chiếu các tệp pickle không an toàn với định dạng `safetensors` an toàn, xây dựng bản lưu checkpoint huấn luyện nguyên tử có khả năng tiếp tục khớp từng bit, và kết thúc bằng việc nạp trọng số ResNet-50 tiền huấn luyện vào một kiến trúc đã chỉnh sửa đồng thời kiểm chứng các khóa bị thiếu và các khóa dư thừa ngoài dự kiến.

<!--en:032e08b7-->
## Trạng thái mô hình

<!--en:3aff9f9c-->
Vì một mô hình chứa hàng chục hoặc hàng trăm tensor, việc lưu nó đòi hỏi lưu trữ một ánh xạ từ tên sang tensor. Mỗi framework tự động sinh ra ánh xạ này bằng cách duyệt cây mô-đun (:numref:`sec_model_construction`), đánh khóa từng tensor theo đường dẫn tính từ nút gốc. Dưới đây ta kiểm tra trạng thái của một mạng MLP đơn giản có một tầng ẩn gồm 256 đơn vị ẩn.

<!--en:13379995-->
`collect_params()` và `state_dict()` ánh xạ các đường dẫn phân tách bằng dấu chấm (`hidden.weight`, `output.bias`) tới các tham số và bộ đệm:

<!--en:28140a0f-->
`net.weights` liệt kê các biến mang theo `path` trên cây tầng (`mlp/hidden/kernel`), sử dụng các đối số `name=` tường minh để giữ cho đường dẫn luôn tất định:

<!--en:7118c8dd-->
`nnx.state` trả về một cây trạng thái lồng nhau được đánh khóa theo đường dẫn thuộc tính mô-đun (`hidden.kernel`, `output.bias`):

<!--en:ab27789a-->
Hãy lưu ý rằng từ điển trạng thái này chỉ ghi nhận tên, kích thước và giá trị số, ngoài ra không còn gì khác. Nó không chứa bất kỳ dấu vết nào của lớp `MLP`, logic truyền xuôi hay hàm kích hoạt của mạng. Do đó, khôi phục mô hình đòi hỏi mã nguồn Python tái tạo chính xác các tên và kích thước tương ứng: chỉ cần đổi tên một thuộc tính từ `output` sang `head` cũng làm gãy ánh xạ dù hai bên tính toán cùng một hàm y hệt nhau. Chúng ta sẽ chỉ ra cách bắt và chẩn đoán những sai lệch như vậy ở đoạn sau của mục này.

<!--en:6bd7119d-->
## Pickle và safetensors

<!--en:bc7c95d4-->
Khi các tệp checkpoint không bao giờ rời khỏi ổ đĩa của riêng bạn, hầu như định dạng tuần tự hóa nào cũng dùng được. Thế nhưng ngay khoảnh khắc bạn tải trọng số tiền huấn luyện từ một kho lưu trữ công cộng hoặc nhận tệp checkpoint từ người khác, một câu hỏi bảo mật lập tức nảy sinh: liệu việc nạp tệp đó có thể thực thi mã tùy ý trên máy của bạn hay không? Đáng tiếc là với định dạng tuần tự hóa mặc định của Python, câu trả lời là có.

<!--en:9eba8659-->
### Thực thi mã khi nạp tệp

<!--en:fe99b532-->
Mô-đun `pickle` dựng sẵn của Python không lưu dữ liệu thụ động: nó lưu một chương trình mã byte dùng để tái tạo các đối tượng Python, và thao tác giải tuần tự pickle sẽ *thực thi* chương trình đó, cho phép nó gọi bất kỳ hàm nào có thể nhập được. Bất kỳ lớp nào cũng có thể tùy biến những gì pickle thực thi thông qua `__reduce__`, trả về một đối tượng khả gọi cùng các đối số của nó. Ví dụ `Tripwire` dưới đây chỉ gọi `print` một cách vô hại; nhưng một tệp checkpoint độc hại cũng có thể dễ dàng gọi `os.system` theo đúng cách đó.

<!--en:b290ae44-->
NumPy sử dụng `pickle` bất cứ khi nào lưu các đối tượng Python không phải kiểu nguyên thủy; nạp tệp với `allow_pickle=True` sẽ thực thi tải trọng mã ngay lập tức:

<!--en:1359154e-->
`torch.save` ghi ra một tệp lưu trữ dạng pickle; nạp với `weights_only=False` (mặc định trước phiên bản PyTorch 2.6) sẽ thực thi tải trọng mã ngay lập tức:

<!--en:4fdaaf4c-->
Theo mặc định, các trình nạp đều từ chối đối tượng Python tùy ý:

<!--en:f11bf97f-->
`np.load` từ chối tệp pickle trừ khi đặt `allow_pickle=True`.

<!--en:9fa910b8-->
`torch.load` mặc định đặt `weights_only=True` kể từ PyTorch 2.6.

<!--en:8c57456f-->
Các bộ giải tuần tự hạn chế chỉ bảo vệ được bạn chừng nào danh sách cho phép của chúng không có lỗi, và trong lịch sử từng có những lỗ hổng vượt qua được cả các trình nạp hạn chế đã gia cố. Một định dạng tệp đơn giản là *không thể* biểu diễn lệnh thực thi sẽ loại bỏ hoàn toàn bề mặt tấn công ngay từ thiết kế.

<!--en:99828c52-->
Chế độ `weights_only` của PyTorch là một trình nạp hạn chế như vậy.

<!--en:a73e64ff-->
Các tệp checkpoint riêng của TensorFlow và tệp `.weights.h5` của Keras không chứa pickle. Một tệp lưu trữ toàn bộ mô hình `.keras` có thể mang theo mã nguồn, chẳng hạn hàm của một tầng `Lambda`, thứ mà Keras từ chối chạy trừ khi ta truyền `safe_mode=False`.

<!--en:c4901f55-->
### Định dạng safetensors

<!--en:792ab894-->
Định dạng *safetensors* chỉ lưu thuần túy dữ liệu tensor thô và siêu dữ liệu, không bao giờ lưu mã thực thi. Bố cục nhị phân của nó chỉ gồm ba phân đoạn liền kề (:numref:`fig_bg_safetensors_layout`): một số nguyên 8 byte thứ tự byte thấp trước cho biết độ dài phần đầu tệp, một phần đầu JSON mã hóa UTF-8 ánh xạ tên mỗi tensor tới kiểu dữ liệu, kích thước và độ lệch byte của nó, tiếp theo là các vùng đệm tensor thô xếp nối tiếp nhau. Quá trình nạp không thực thi bất kỳ dòng mã nào; trình đọc chỉ kiểm tra tính hợp lệ của phần đầu JSON và xác nhận mọi miền byte đều nằm gọn trong phạm vi tệp. Như một lợi thế hệ thống cộng thêm, việc biết trước chính xác các vị trí độ lệch byte ngay từ đầu cho phép ánh xạ bộ nhớ (`mmap`) và truy cập ngẫu nhiên tới từng tensor riêng lẻ mà không cần đọc toàn bộ tệp. Độc lập với framework và có tốc độ cao, safetensors đã trở thành định dạng phân phối trọng số tiêu chuẩn trên Hugging Face Hub.

<!--en:7c502263-->
![Tệp safetensors của mạng MLP bên dưới ở dạng một dải byte liên tục: độ dài 8 byte, phần đầu JSON ghi kiểu dữ liệu, kích thước cùng miền byte của từng tensor và các byte thô của bốn tensor xếp nối tiếp nhau theo thứ tự tên gọi. Các giá trị độ lệch bên dưới vùng dữ liệu chính là những phạm vi mà phần đầu tệp ghi nhận.](../img/bg-safetensors-layout.svg)

<!--en:c4a6ee38-->
Ta lưu trạng thái mạng MLP vào `mlp.safetensors`, nạp nó sang một bản sao mới và kiểm chứng rằng cả hai thực thể đều sinh ra đầu ra giống hệt nhau.

<!--en:7357e40b-->
Chu trình lưu rồi nạp lại chính xác đến từng bit. Tuyệt vời hơn nữa, vì phần đầu tệp là văn bản JSON thuần túy nằm ở độ lệch cố định, ta có thể kiểm tra nội dung tệp mà không cần dùng gì ngoài thư viện chuẩn của Python:

<!--en:6414a2a1-->
Mỗi khoảng byte bằng đúng số phần tử của tensor nhân với 4 byte (`F32` = float32): hệ số điều chỉnh tầng ẩn gồm 256 phần tử chiếm 1024 byte đầu tiên, trọng số tầng ẩn gồm $256 \times 20 = 5{,}120$ phần tử chiếm 20 480 byte tiếp theo, và mỗi khối bắt đầu ngay tại vị trí khối trước đó kết thúc – thuần túy là dữ liệu tensor mà không có bất kỳ đoạn mã ẩn nào.

<!--en:ab229a0a-->
Đối với các tệp checkpoint nháp nội bộ trên máy cá nhân, định dạng gốc của từng framework là hoàn toàn ổn. Nhưng bất cứ khi nào trọng số đi qua ranh giới tin cậy (phát hành cho người dùng hoặc tải về từ mạng), hãy sử dụng định dạng không chứa mã như safetensors kết hợp với mã kiểm tra băm mật mã để người nhận có thể xác minh tính toàn vẹn.

<!--en:60bb8bfd-->
## Checkpoint huấn luyện

<!--en:0f008482-->
Một tệp chỉ chứa trọng số là đủ cho suy luận, nhưng *không đủ* để tiếp tục huấn luyện. Lý do nằm ở tối ưu hóa có trạng thái. Hầu hết các quá trình huấn luyện học sâu hiện đại đều sử dụng *Adam* (:numref:`sec_adam`), thuật toán theo dõi hai trung bình trượt trên mỗi tham số (:numref:`sec_parameters`): $\mathbf{m}$ cho gradient $\mathbf{g}$ và $\mathbf{v}$ cho bình phương theo từng phần tử $\mathbf{g} \odot \mathbf{g}$, cập nhật mỗi tham số ngược chiều với gradient đã làm mượt và thu nhỏ bước nhảy ở những chiều có gradient gần đây lớn:

<!--en:8efaf481-->
Ở đây $\eta$ là tốc độ học, $\epsilon$ là hằng số nhỏ (thường là $10^{-8}$), phép chia và căn bậc hai tác động theo từng phần tử, còn ký hiệu dấu mũ biểu thị các nhân tử hiệu chỉnh độ chệch bù cho việc khởi tạo bằng không (được suy ra trong :numref:`sec_adam`). Điều cốt yếu là $\mathbf{m}$ và $\mathbf{v}$ mã hóa toàn bộ lịch sử tối ưu hóa: vứt bỏ chúng thì Adam sẽ hành xử hệt như vừa mới bắt đầu huấn luyện lại từ đầu.

<!--en:aee1de8b-->
Vì vậy, một bản checkpoint huấn luyện thực sự có thể chạy tiếp phải đóng gói năm thành phần riêng biệt (:numref:`fig_bg_checkpoint_contents`): (1) trạng thái mô hình (tham số và bộ đệm), (2) trạng thái bộ tối ưu ($\mathbf{m}$ và $\mathbf{v}$), (3) trạng thái các bộ sinh số ngẫu nhiên để thứ tự xáo trộn minibatch và dropout nối tiếp liền mạch, (4) bộ đếm bước chi phối hiệu chỉnh độ chệch của Adam cùng mọi lịch điều chỉnh tốc độ học, và (5) cấu hình mô hình cần thiết để dựng lại kiến trúc. Các gradient được lược bỏ vì bước tiếp theo sẽ tính lại chúng ngay lập tức. Như vậy còn lại 12 trong số 16 byte mỗi tham số được giữ trong bộ nhớ khi huấn luyện Adam ở fp32 (:numref:`sec_parameters`), gồm trọng số cộng với hai moment, nên bản checkpoint có thể chạy tiếp của một mô hình 8 tỷ tham số nặng tới 96 GB: gấp ba lần bộ trọng số fp32 nặng 32 GB và gấp sáu lần tệp suy luận bf16 nặng 16 GB của nó (:numref:`sec_numerics`).

<!--en:616348d0-->
![Năm ngăn của một tệp checkpoint, mỗi ngăn nối bằng mũi tên tới phần mà nó khôi phục khi chạy tiếp: trạng thái mô hình khôi phục trọng số, trạng thái bộ tối ưu khôi phục hai trung bình trượt của Adam, trạng thái RNG khôi phục thứ tự dữ liệu và dropout, bước lặp khôi phục vị trí trong lịch huấn luyện và cấu hình khôi phục kiến trúc.](../img/bg-checkpoint-contents.svg)

<!--en:770bd138-->
Thao tác lưu checkpoint cũng phải *an toàn trước sự cố*: ghi đè trực tiếp lên tệp checkpoint đang có sẽ mang rủi ro mất cả bản cũ lẫn bản mới nếu tiến trình chết giữa lúc đang ghi. Thay vào đó, ta ghi ra một tệp tạm rồi đổi tên nguyên tử đè lên tệp đích ngay khi ghi xong, đảm bảo bất kỳ trình đọc nào cũng chỉ nhìn thấy hoặc trọn vẹn bản checkpoint cũ hoặc trọn vẹn bản mới. Phép đổi tên bảo vệ an toàn trước sự cố sập tiến trình. Để sống sót qua cả sự cố mất điện, cần gọi thêm `os.fsync` trên tệp dữ liệu và trên thư mục chứa nó, nội dung sẽ được triển khai trong phần bài tập.

<!--en:0296bfb1-->
Ta ghi `.params` (mô hình), `.states` (bản pickle của Trainer – chỉ nạp từ ổ đĩa tin cậy) và `.json` (bước lặp, cấu hình và trạng thái RNG của NumPy) ra các tệp `.tmp` trước khi thay thế nguyên tử từng tệp bằng `os.replace`. Từng tệp riêng lẻ được thay thế nguyên tử, nhưng cả bộ ba tệp thì không: nếu sập giữa hai lệnh đổi tên, tham số mới sẽ bị ghép cặp với trạng thái bộ tối ưu cũ. Phần bài tập sẽ xây dựng một tệp bản kê giúp khép kín kẽ hở này.

<!--en:48aed0b9-->
Ta đóng gói trạng thái mô hình, trạng thái bộ tối ưu, bước lặp, `asdict(cfg)` cùng các trạng thái RNG của CPU/CUDA/`torch.Generator` vào một từ điển chỉ gồm tensor thuần và kiểu nguyên thủy tương thích với `weights_only=True`, rồi lưu qua tệp `.tmp` và `os.replace`:

<!--en:bc0d1680-->
Để kiểm nghiệm việc tiếp tục từ checkpoint, ta huấn luyện một mạng MLP hồi quy nhỏ có 64 đơn vị ẩn bằng Adam ($\eta = 0.05$) trên 256 mẫu tuyến tính có nhiễu trong không gian 20 chiều, rút các minibatch gồm 64 mẫu bằng một bộ sinh ngẫu nhiên riêng đặt hạt giống tại 0 để thứ tự minibatch trở thành một phần của trạng thái được lưu trong checkpoint. Giống như trong :numref:`sec_model_construction`, một lớp dữ liệu `Config` gom giữ toàn bộ siêu tham số kiến trúc và huấn luyện để chúng đi kèm trực tiếp bên trong checkpoint.

<!--en:e1660af2-->
Ta huấn luyện trong 200 bước, ghi một bản checkpoint, rồi lập tức chạy tiếp luôn cùng lần chạy đó thêm 5 bước nữa để tạo mốc chuẩn 205 bước liên tục không gián đoạn. Mỗi lần gọi `train` đều ghi lại mất mát minibatch trước từng bước cập nhật.

<!--en:09806220-->
`tf.train.Checkpoint` gom mô hình, bộ tối ưu, biến đếm bước và `tf.random.Generator` vào các tệp checkpoint đánh số (`run-tf-1`, ...), đi kèm một tệp cấu hình `.cfg.json`. TensorFlow chạy các phép toán này trên GPU khi phát hiện có GPU, mà trên GPU nó không cộng các số hạng gradient của hệ số điều chỉnh theo một thứ tự cố định; khi đó hai lần chạy có thể lệch nhau ở vài bit cuối, nên `train` được đặt chạy trên CPU:

<!--en:6fbdf3c3-->
Ta đóng gói cây trạng thái mô hình, cây trạng thái bộ tối ưu, mảng khóa PRNG, bước lặp và từ điển cấu hình vào chung một từ điển rồi lưu nguyên tử qua Orbax (`ocp.StandardCheckpointer`):

<!--en:669a91fe-->
Bây giờ ta mô phỏng việc khởi động lại trong một tiến trình mới: `resume` dựng lại mô hình và bộ tối ưu từ cấu hình đã lưu, tùy chọn khôi phục trạng thái bộ tối ưu cùng trạng thái RNG bên cạnh trọng số, rồi chạy nốt các bước còn lại cho tới `num_steps`, trong khi `max_diff` báo cáo độ sai lệch trọng số theo từng phần tử lớn nhất giữa hai mô hình:

<!--en:ee5793df-->
Vì `Adam` của Keras khởi tạo trễ các biến moment ở lần cập nhật đầu tiên, `resume` gọi `opt.build(model.trainable_variables)` trước khi khôi phục dữ liệu vào bộ tối ưu.

<!--en:3341a913-->
Ta so sánh việc khôi phục toàn bộ checkpoint với việc chỉ bỏ qua bộ sinh ngẫu nhiên (`restore_rng=False`, giống như khi một kịch bản đơn thuần đặt lại hạt giống từ `0`) và đo độ lệch trọng số cực đại so với mạng `net` chạy liền mạch 205 bước:

<!--en:bcc1b07f-->
Khôi phục đầy đủ checkpoint tái tạo lại bộ trọng số không gián đoạn với sai số bằng không (khớp từng bit). Bỏ qua trạng thái RNG khiến vòng lặp chạy tiếp phát lại chính những minibatch đầu tiên thay vì rút các minibatch kế tiếp, gây ra sai lệch trọng số cỡ khoảng 0.004 đến 0.02 (lưu ý rằng sự bằng nhau từng bit cũng giả định các phép toán là tất định, nội dung ta sẽ khảo sát trong :numref:`sec_repro`).

<!--en:94f37c91-->
Làm mất trạng thái *bộ tối ưu* còn gây tàn phá nặng nề hơn nhiều. Dưới đây ta chạy tiếp với trọng số và trạng thái RNG đã lưu còn nguyên vẹn, nhưng dùng một bộ tối ưu Adam mới khởi tạo, rồi đặt năm giá trị mất mát minibatch sau khi chạy tiếp nằm cạnh nhau để so sánh:

<!--en:2c8b9088-->
Với trạng thái bộ tối ưu đã lưu, quá trình huấn luyện nối tiếp mượt mà với mất mát dao động quanh mức 0.01 hoặc thấp hơn. Với bộ tối ưu Adam mới, chỉ *một* bước duy nhất đã thổi bùng mất mát lên gấp khoảng một nghìn lần, và ngay cả sau bốn bước tiếp theo nó vẫn cao hơn trước đó trên một trăm lần.

<!--en:33d95eb6-->
Vì sao chỉ một bước của Adam mới khởi tạo lại phá hỏng một mô hình gần hội tụ? :eqref:`eq_saving_adam` cho biết toàn bộ câu chuyện. Xuất phát từ $\mathbf{m} = \mathbf{0}$ và $\mathbf{v} = \mathbf{0}$, phép hiệu chỉnh độ chệch của Adam ở bước 1 chia triệt tiêu đúng hệ số khởi tạo, để lại $\hat{\mathbf{m}} = \mathbf{g}$ và $\hat{\mathbf{v}} = \mathbf{g} \odot \mathbf{g}$. Do đó mọi tham số có gradient khác không đều bước một lượng $\eta\, |g_i| / (|g_i| + \epsilon) \approx \eta = 0.05$: trọn vẹn tốc độ học, bất kể gradient của nó nhỏ đến mức nào. Ngược lại, vector $\mathbf{v}$ đã lưu ghi nhớ các bình phương gradient lớn hơn nhiều từ giai đoạn đầu huấn luyện, giữ cho $\sqrt{\hat{\mathbf{v}}}$ lớn so với những gradient rất nhỏ ở giai đoạn muộn nên các bước cập nhật vẫn êm ái. Mô hình càng tiến gần tới hội tụ, cú khởi động lại bằng một Adam chưa khởi tạo trạng thái càng dữ dội. Chỉ riêng trọng số không bao giờ là đủ để tiếp tục huấn luyện.

<!--en:75916e7f-->
## Trọng số tiền huấn luyện

<!--en:322ecdc8-->
Bây giờ ta chuyển sang ứng dụng lớn thứ hai của trạng thái đã lưu: khởi tạo mô hình từ bộ trọng số do người khác huấn luyện sẵn. Một mạng xương sống được huấn luyện trên ImageNet (1.2 triệu ảnh thuộc 1000 danh mục) học được các biểu diễn thị giác phong phú có thể chuyển giao gọn ghẽ sang những tác vụ mới. Thích nghi nó cho bài toán 10 lớp rất đơn giản: nạp mọi tầng ngoại trừ *đầu* phân loại cuối cùng, rồi thay vào một tầng tuyến tính mới có 10 đầu ra. Dưới đây ta minh họa quy trình này với ResNet-50 (~25 triệu tham số, hoặc 23.5 triệu nếu không tính đầu phân loại 1000 lớp). Ta sẽ nghiên cứu mạng tích chập trong :numref:`chap_cnn` và :numref:`chap_modern_cnn`; còn ở góc độ nạp trọng số, ResNet-50 đơn giản chỉ là một từ điển trạng thái gồm vài trăm tensor được đặt tên.

<!--en:531e0ff2-->
Các tệp trọng số bên ngoài hiếm khi khớp một-đối-một với mô hình đích tùy chỉnh, và việc âm thầm bỏ qua những chỗ lệch nhau là nguồn gây lỗi khét tiếng. Để thấy cách một trình nạp cẩn thận kiểm toán quá trình chuyển giao từng phần, ta lược bỏ hai nhóm tensor khỏi trạng thái ResNet-50 tiền huấn luyện: đầu phân loại (phần ta *chủ định* thay thế) và toàn bộ chặng cuối cùng của mạng xương sống (nhằm mô phỏng một tệp checkpoint bị hỏng hoặc lệch kiến trúc). Nạp các tensor còn lại vào một mạng ResNet-50 10 lớp mới cho phép ta kiểm tra hai tập chẩn đoán: các khóa *bị thiếu* (tham số có trong mô hình nhưng vắng mặt trong tệp, bị giữ nguyên ở trạng thái khởi tạo ngẫu nhiên) và các khóa *ngoài dự kiến* (các mục có trong tệp nhưng mô hình không dùng tới).

<!--en:a3eb0abb-->
`load_state_dict(..., strict=False)` nạp các khóa trùng khớp và trả về trực tiếp cặp `(missing_keys, unexpected_keys)`:

<!--en:7be5dd27-->
Ta tính tập khóa bị thiếu và khóa ngoài dự kiến bằng phép hiệu tập hợp giữa các đường dẫn tham số của mô hình và các khóa trong checkpoint:

<!--en:2a347227-->
Các khóa bị thiếu ứng với trọng số và hệ số điều chỉnh của đầu phân loại 10 lớp mới là hoàn toàn đúng dự kiến, bởi đầu đó bắt đầu từ khởi tạo ngẫu nhiên. Ngược lại, các khóa bị thiếu ở chặng cuối của mạng xương sống là tín hiệu báo động đỏ: nếu ta cứ nạp mù quáng theo kiểu khớp từng phần, một mảng lớn của mạng ResNet-50 mang tiếng "tiền huấn luyện" sẽ âm thầm giữ nguyên là nhiễu ngẫu nhiên. Ở đây tập khóa ngoài dự kiến rỗng; còn khi tập khóa ngoài dự kiến khác rỗng, đó thường là dấu hiệu một mô-đun đã bị đổi tên nên trọng số của nó chưa bao giờ được nạp vào. Trong mã nguồn vận hành thực tế, hãy luôn kiểm định tường minh rằng tập khóa bị thiếu và tập khóa ngoài dự kiến *chỉ* khớp đúng với những tầng bạn chủ định thay thế hoặc loại bỏ, và phát sinh lỗi đối với bất kỳ trường hợp nào khác.

<!--en:49f5938e-->
Sau khi đã kiểm chứng xong, học chuyển giao thường bắt đầu bằng cách *đóng băng* mạng xương sống tiền huấn luyện (:numref:`subsec_freezing`) để các bước cập nhật đầu tiên chỉ huấn luyện đầu phân loại mới, trước khi mở băng có chọn lọc các tầng sâu hơn (:numref:`sec_fine_tuning`).

<!--en:994397f0-->
Mọi thứ trong chương này cho đến đây đều nằm trong bộ nhớ CPU của máy chủ. Trong :numref:`sec_use_gpu`, chúng ta sẽ đưa cả trạng thái lẫn quá trình tính toán lên GPU.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:da6ca64c-->
Lưu trữ bền vững một mô hình là lưu *trạng thái* của nó (một từ điển ánh xạ đường dẫn trên cây mô-đun tới các tensor tham số và bộ đệm), còn bản thân kiến trúc nằm trong mã nguồn. Vì `pickle` của Python thực thi mã tùy ý khi nạp, các trọng số được chia sẻ qua ranh giới tin cậy cần dùng định dạng không chứa mã như `safetensors` (tiền tố độ dài 8 byte, phần đầu JSON và các byte tensor đóng gói liền kề). Các bản checkpoint huấn luyện an toàn trước sự cố thực hiện ghi nguyên tử thông qua tệp tạm và thu giữ đủ năm thành phần: trạng thái mô hình, trạng thái bộ tối ưu, trạng thái RNG, bộ đếm bước và cấu hình. Khôi phục đủ cả năm thành phần giúp tiếp tục huấn luyện khớp từng bit; bỏ trạng thái RNG làm trôi luồng dữ liệu, còn bỏ các moment của Adam khiến bước đầu tiên sau khi chạy tiếp dịch chuyển mọi tham số theo trọn vẹn tốc độ học, làm mất mát vọt lên hàng bậc độ lớn. Khi nạp trọng số tiền huấn luyện vào kiến trúc đã chỉnh sửa, hãy luôn kiểm toán tập khóa bị thiếu và khóa ngoài dự kiến đối chiếu với kỳ vọng thay vì âm thầm bỏ qua sai lệch.

<!--en:2294243a-->
## Bài tập

<!--en:41290a51-->
1. [code] **Phần đầu tệp safetensors.** Độ dài phần đầu của tệp safetensors cho mạng MLP là số nguyên 8 byte thứ tự thấp trước nằm ngay đầu tệp (:numref:`fig_bg_safetensors_layout`).
    1. Hãy dự đoán rồi đo trực tiếp xem độ dài đó thay đổi thế nào khi nhân đôi độ rộng tầng ẩn và khi thêm tầng thứ ba. Hãy giải thích những phần nào trong phần đầu tệp phụ thuộc vào kích thước tensor.
    1. Hãy đọc hệ số điều chỉnh của tầng ẩn từ tệp chỉ bằng phần đầu tệp và các thao tác di chuyển con trỏ tệp mà không dùng thư viện safetensors. Hãy giải mã các byte theo đúng kiểu dữ liệu và kích thước ghi trong phần đầu tệp, rồi kiểm tra rằng kết quả bằng đúng tensor mà `load_file` trả về.
    1. Hãy giải thích vì sao một checkpoint dựa trên pickle không thể hỗ trợ thao tác đọc một tensor đơn lẻ như vậy nếu không giải tuần tự hóa toàn bộ đồ thị đối tượng.

<!--en:48b2b6fe-->
2. [code] **Nạp từng phần.** Hãy định nghĩa `MLP2`, một bản sao của `MLP` có chèn thêm tầng ẩn thứ hai `hidden2` độ rộng 256 ngay trước tầng đầu ra và đổi tên thuộc tính `output` thành `head`.
    1. Hãy nạp `mlp.safetensors` vào `MLP2` bằng `load_dict(..., allow_missing=True, ignore_extra=True)`. Hãy tính tập khóa bị thiếu và tập khóa ngoài dự kiến, đồng thời giải thích từng mục.
    1. Hãy đổi tên các khóa của tệp sang những tên mà `MLP2` sử dụng trước khi nạp. Hãy xác nhận rằng chỉ có `hidden2` giữ giá trị khởi tạo mới, đồng thời làm cho thao tác nạp phát sinh lỗi nếu gặp bất kỳ khóa ngoài dự kiến nào hoặc bất kỳ khóa bị thiếu nào nằm ngoài `hidden2`.

    *Phỏng theo Matthew Inkawhich, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), "Warmstarting Model Using Parameters from a Different Model".*

<!--en:5f64d242-->
2. [code] **Nạp từng phần.** Hãy định nghĩa `MLP2`, một bản sao của `MLP` có chèn thêm tầng ẩn thứ hai `hidden2` độ rộng 256 ngay trước tầng đầu ra và đổi tên thuộc tính `output` thành `head`.
    1. Hãy nạp `mlp.safetensors` vào `MLP2` bằng `load_state_dict(..., strict=False)`. Hãy đọc báo cáo trả về và giải thích từng khóa bị thiếu cũng như từng khóa ngoài dự kiến.
    1. Hãy đổi tên các khóa của tệp sang những tên mà `MLP2` sử dụng trước khi nạp. Hãy xác nhận rằng chỉ có `hidden2` giữ giá trị khởi tạo mới, đồng thời làm cho thao tác nạp phát sinh lỗi nếu gặp bất kỳ khóa ngoài dự kiến nào hoặc bất kỳ khóa bị thiếu nào nằm ngoài `hidden2`.

    *Phỏng theo Matthew Inkawhich, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), "Warmstarting Model Using Parameters from a Different Model".*

<!--en:5512be56-->
2. [code] **Nạp từng phần.** Hãy định nghĩa `MLP2`, một bản sao của `MLP` có chèn thêm tầng ẩn thứ hai mang tên `hidden2` độ rộng 256 ngay trước tầng đầu ra và đặt tên tầng đầu ra là `head` thay vì `output`.
    1. Hãy nạp `mlp.safetensors` vào `MLP2` bằng cách gán giá trị cho từng biến có `path` xuất hiện trong tệp. Hãy liệt kê các biến giữ nguyên khởi tạo mới cùng các mục trong tệp không tìm thấy biến tương ứng, và giải thích từng trường hợp.
    1. Hãy đổi tên các khóa của tệp sang những đường dẫn mà `MLP2` sử dụng trước khi gán. Hãy xác nhận rằng chỉ có `hidden2` giữ giá trị khởi tạo mới, đồng thời làm cho thao tác nạp phát sinh lỗi nếu gặp bất kỳ khóa ngoài dự kiến nào hoặc bất kỳ đường dẫn bị thiếu nào nằm ngoài `hidden2`.

    *Phỏng theo Matthew Inkawhich, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), "Warmstarting Model Using Parameters from a Different Model".*

<!--en:9e06d3d0-->
2. [code] **Nạp từng phần.** Hãy định nghĩa `MLP2`, một bản sao của `MLP` có chèn thêm tầng ẩn thứ hai `hidden2` độ rộng 256 ngay trước tầng đầu ra và đổi tên thuộc tính `output` thành `head`.
    1. Hãy nạp `mlp.safetensors` vào `MLP2` bằng phép gộp theo tập khóa giống như đoạn mã nạp trạng thái ResNet-50 bị khuyết. Hãy báo cáo tập khóa bị thiếu cùng tập khóa ngoài dự kiến, và giải thích từng mục.
    1. Hãy đổi tên các khóa của tệp sang những tên mà `MLP2` sử dụng trước khi gộp. Hãy xác nhận rằng chỉ có `hidden2` giữ giá trị khởi tạo mới, đồng thời làm cho phép gộp phát sinh lỗi nếu gặp bất kỳ khóa ngoài dự kiến nào hoặc bất kỳ khóa bị thiếu nào nằm ngoài `hidden2`.

    *Phỏng theo Matthew Inkawhich, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), "Warmstarting Model Using Parameters from a Different Model".*

<!--en:d67c819b-->
3. [code] **Chu trình chuyển đổi kiểu dữ liệu.** ● Một số `float16` lưu 5 bit số mũ và 10 bit định trị, so với 8 và 23 bit trong `float32` (:numref:`sec_numerics`). Hãy ép kiểu các tham số của một mạng `MLP` sang `float16`, lưu chúng lại rồi nạp ngược vào một mạng `MLP` ở kiểu `float32`.
    1. Hãy dự đoán sai số tương đối lớn nhất của một tham số sau khôi phục dựa trên độ rộng phần định trị. Hãy đo độ lệch tuyệt đối cực đại và, trên các tham số khác không, độ lệch tương đối cực đại giữa giá trị khôi phục với giá trị ban đầu. Hãy giải thích bất kỳ tham số nào có sai số tương đối vượt quá mức dự đoán.
    1. Hãy so sánh đầu ra của mạng `MLP` gốc và mạng đã khôi phục trên `X`, rồi kết luận xem chu trình chuyển đổi này có chấp nhận được cho suy luận hay không.
    1. Adam lưu trung bình trượt của bình phương gradient. Hãy tính giá trị mà `float16` lưu giữ cho bình phương của một phần tử gradient bằng $10^{-4}$, từ đó giải thích vì sao một bản checkpoint có thể chạy tiếp phải giữ trạng thái bộ tối ưu ở `float32`.

<!--en:3b585cd8-->
4. [extended] **Bản kê an toàn trước sự cố.** ●
    1. Hãy xây dựng một tiện ích ghi trạng thái mô hình, trạng thái bộ tối ưu và tệp siêu dữ liệu JSON dưới một tiền tố mới có đánh số bước, sau đó công bố cả ba bằng cách đổi tên nguyên tử đưa vào vị trí đích một tệp bản kê duy nhất ghi lại tên, dung lượng và mã kiểm tra băm của từng tệp.
    1. Hãy mô phỏng hai sự cố: sập ngay sau khi ba tệp đã ghi xong nhưng trước lúc đổi tên tệp bản kê, và một tệp trong bản checkpoint đã công bố bị cắt cụt. Hãy chỉ ra rằng thao tác nạp lại sẽ tiếp tục từ bản checkpoint hoàn chỉnh trước đó ở trường hợp thứ nhất và từ chối bản checkpoint hỏng ở trường hợp thứ hai.
    1. Thao tác đổi tên là nguyên tử nên trình đọc chỉ thấy bản kê cũ hoặc bản kê mới. Tuy nhiên POSIX không bắt buộc dữ liệu của các tệp vừa đổi tên phải xuống tới đĩa cứng trước khi thao tác đổi tên hoàn tất. `os.fsync` ép các dữ liệu ghi còn nằm trong bộ đệm của một tệp hoặc của các mục thư mục phải ghi hẳn xuống đĩa. Hãy nêu rõ tiện ích cần gọi `os.fsync` ở những vị trí nào để khi mất điện vẫn bảo toàn nguyên vẹn bản checkpoint trước đó hoặc bản mới, và giải thích vai trò của từng lời gọi.

<!--en:d451fd99-->
[Thảo luận](https://d2l.discourse.group/t/36757)

<!--en:9571056e-->
Vào/ra tệp, checkpoint và tuần tự hóa<br>**từ điển trạng thái · lỗi RCE của pickle so với safetensors · checkpoint nguyên tử 5 thành phần · kiểm toán khóa tiền huấn luyện**

<!--en:2b23de38-->
::: {.slide title="Vì sao lưu checkpoint và định dạng tệp an toàn mang tính sống còn"}

<!--en:64c35049-->
[Khả năng chịu lỗi và bảo mật]{.kicker}

<!--en:ce2766da-->
- **Lỗi phần cứng là chuyện thường ngày:** Trong 54 ngày tiền huấn luyện Llama 3 bản 405B trên $16{,}384$ GPU, Meta ghi nhận **419 lần gián đoạn ngoài dự kiến** (~1 sự cố mỗi 3 giờ).

<!--en:a84f208e-->
- **Tiếp tục huấn luyện cần nhiều hơn là chỉ trọng số:** Khởi động lại Adam chỉ từ trọng số đã lưu khiến ngay bước cập nhật đầu tiên làm mất mát vọt lên $>100\times$.

<!--en:4ce0a5b0-->
- **Thực thi mã tùy ý khi nạp:** Tải về một checkpoint `pickle` của bên thứ ba có thể thực thi các lệnh hệ thống độc hại ngay khoảnh khắc gọi `load`.

<!--en:d469ca67-->
::: {.slide title="Chỉ tuần tự hóa cây trạng thái, không tuần tự hóa mã lớp Python"}

<!--en:0abf09b3-->
[Trạng thái so với kiến trúc]{.kicker}

<!--en:5b00ad35-->
- Từ điển trạng thái chỉ lưu `(path, shape, dtype, raw_bytes)`, không chứa bất kỳ dấu vết nào của lớp `MLP`:

<!--en:1c2d1117-->
::: {.slide title="Mối nguy bảo mật: pickle của Python thực thi mã khi nạp"}

<!--en:8f5f7a39-->
[Vì sao pickle không an toàn để chia sẻ]{.kicker}

<!--en:beb60584-->
- Định dạng `pickle` của Python là một máy ảo dựa trên ngăn xếp, thực thi các đối tượng khả gọi tùy ý do `__reduce__` trả về:

<!--en:144332c5-->
::: {.slide title="Trình nạp an toàn mặc định từ chối đối tượng tùy ý"}

<!--en:191f1e70-->
[Trình giải pickle theo danh sách cho phép]{.kicker}

<!--en:c74d4c03-->
- Các trình nạp gia cố từ chối đối tượng pickle tùy ý, trong khi `safetensors` loại bỏ hoàn toàn bề mặt tấn công vào bộ phân tích mã lệnh:

<!--en:b0a0df2f-->
::: {.slide title="Định dạng safetensors: không mã thực thi, ánh xạ mmap không sao chép"}

<!--en:0c06a5ad-->
[Trao đổi trọng số an toàn]{.kicker}

<!--en:6bcf0529-->
Một tệp `safetensors` lưu giữ siêu dữ liệu thụ động và các byte tensor thô trong ba phân đoạn phẳng:

<!--en:db1d6a0b-->
1. **Số nguyên không dấu 8 byte thứ tự thấp trước (`<Q`):** Độ dài chính xác $n$ tính bằng byte của phần đầu JSON.

<!--en:9bd849ac-->
2. **Phần đầu JSON mã hóa UTF-8 ($n$ byte):** Ánh xạ tên đường dẫn của mỗi tensor tới `dtype`, `shape` và cặp độ lệch byte `[begin, end]` tính tương đối so với phân đoạn dữ liệu.

<!--en:9ad7e36f-->
3. **Các byte tensor thô đóng gói chặt:** Các vùng đệm mảng liên tục xếp nối tiếp nhau, cho phép **ánh xạ bộ nhớ không sao chép (`mmap`)** tức thì và truy cập ngẫu nhiên từng tensor đơn lẻ mà không cần đọc toàn bộ tệp.

<!--en:47081d2b-->
::: {.slide title="Lưu và kiểm toán tệp safetensors tới từng byte"}

<!--en:71fd7eb3-->
[Chu trình lưu-nạp và kiểm tra phần đầu safetensors]{.kicker}

<!--en:7a24503e-->
- Ta lưu mạng MLP vào `mlp.safetensors`, kiểm chứng khôi phục khớp từng bit và phân tích phần đầu tệp bằng `struct` cùng `json` tiêu chuẩn.

<!--en:87dcc2cb-->
::: {.slide title="Lưu và khôi phục tệp safetensors"}

<!--en:71fd7eb3-2-->
[Chu trình lưu-nạp và kiểm tra phần đầu safetensors]{.kicker}

<!--en:5ac08213-->
::: {.slide title="Tự phân tích phần đầu safetensors"}

<!--en:71fd7eb3-3-->
[Chu trình lưu-nạp và kiểm tra phần đầu safetensors]{.kicker}

<!--en:317f794e-->
::: {.slide title="Vì sao tiếp tục huấn luyện đòi hỏi trạng thái bộ tối ưu"}

<!--en:12634e4f-->
[Tối ưu hóa có trạng thái với Adam]{.kicker}

<!--en:92397b29-->
- **Vì sao Adam mới khởi tạo làm vọt mất mát:** Bỏ đi $\mathbf{m}$ và $\mathbf{v}$ khi chạy tiếp ($\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$) khiến phép hiệu chỉnh độ chệch ở bước 1 đặt $\hat{\mathbf{m}}_1 = \mathbf{g}$ và $\hat{\mathbf{v}}_1 = \mathbf{g} \odot \mathbf{g}$.

<!--en:90cd26db-->
- **Cú sốc bước nhảy tối đa:** Mọi tham số đều nhảy một lượng $\Delta w_i = -\eta \, \frac{g_i}{|g_i| + \epsilon} \approx \pm \eta$, văng ra khỏi vùng trũng hội tụ.

<!--en:fe9530ee-->
::: {.slide title="Năm ngăn thành phần của một checkpoint huấn luyện có thể chạy tiếp"}

<!--en:0b1e8e73-->
[Cấu tạo hoàn chỉnh của checkpoint]{.kicker}

<!--en:df68c80d-->
- **Năm trạng thái bắt buộc:** Trạng thái mô hình (tham số + bộ đệm), trạng thái bộ tối ưu ($\mathbf{m}, \mathbf{v}$), trạng thái PRNG (CPU, GPU, bộ nạp dữ liệu), bộ đếm bước $t$ và cấu hình kiến trúc.

<!--en:247646e6-->
- **Ghi nguyên tử an toàn trước sự cố:** Luôn ghi ra tệp tạm (`path + '.tmp'`) rồi gọi `os.replace(tmp, path)` để nếu sập giữa chừng lúc ghi thì cũng không bao giờ làm hỏng bản checkpoint trước đó.

<!--en:ab17013a-->
::: {.slide title="Tính dung lượng checkpoint cho mô hình 8B tham số: 96 GB trên đĩa"}

<!--en:f68d42c2-->
[Số học dung lượng lưu trữ checkpoint]{.kicker}

<!--en:9226523a-->
- **Tệp suy luận (`16 GB` ở `bf16`):** Chỉ lưu trọng số mô hình $\mathbf{w}$ tốn $2\text{ B/param}$.

<!--en:46971594-->
- **Checkpoint huấn luyện chạy tiếp được (`96 GB` ở `fp32`):** Lưu trọng số $\mathbf{w}$ (`32 GB`) $+$ moment $\mathbf{m}$ của Adam (`32 GB`) $+$ moment $\mathbf{v}$ của Adam (`32 GB`) $= 12\text{ B/param}$ (lớn gấp $6\times$ tệp suy luận; gradient $\mathbf{g}$ không lưu xuống đĩa).

<!--en:e8b40835-->
::: {.slide title="Lập trình hàm trợ giúp lưu và nạp nguyên tử" only="pytorch,mxnet"}

<!--en:b8943190-->
[Lưu checkpoint an toàn trước sự cố trong mã nguồn]{.kicker}

<!--en:007b6414-->
- Hàm trợ giúp `save_checkpoint` gom đủ cả năm ngăn thành phần và ghi nhận nguyên tử thông qua `os.replace`.

<!--en:72fb02b4-->
::: {.slide title="Hàm trợ giúp lưu và nạp nguyên tử trong mã nguồn" only="pytorch,mxnet"}

<!--en:b8943190-2-->
[Lưu checkpoint an toàn trước sự cố trong mã nguồn]{.kicker}

<!--en:8705c017-->
::: {.slide title="Kiểm nghiệm khôi phục khớp từng bit sau 200 bước"}

<!--en:dbb2c465-->
[Kiểm chứng thực nghiệm]{.kicker}

<!--en:2dec6088-->
- Khôi phục đủ cả năm ngăn thành phần giúp tái tạo các bước 201–205 khớp đến tận bit cuối cùng (độ lệch `0.0`), trong khi bỏ qua trạng thái RNG sẽ phát lại các minibatch ban đầu:

<!--en:06532e50-->
::: {.slide title="Bỏ trạng thái bộ tối ưu phá hỏng mô hình gần hội tụ"}

<!--en:0e67dda9-->
[Cú vọt mất mát do Adam mới]{.kicker}

<!--en:bf8f9e15-->
- Tiếp tục từ bước 200 với trọng số và trạng thái RNG đã lưu, nhưng dùng **bộ tối ưu Adam mới khởi tạo**, khiến mất mát nhảy vọt khoảng ba bậc độ lớn ngay sau bước cập nhật đầu tiên:

<!--en:8b6a2f39-->
::: {.slide title="Nạp trọng số mạng xương sống tiền huấn luyện dưới một tầng đầu ra mới"}

<!--en:38ef4284-->
[Thiết lập học chuyển giao]{.kicker}

<!--en:7cd6e837-->
Khi thích nghi mạng ResNet-50 tiền huấn luyện trên ImageNet ($\sim 25\text{M}$ tham số, $1{,}000$ lớp) sang tập dữ liệu 10 lớp, ta giữ lại mạng xương sống tiền huấn luyện và thay tầng đầu ra tuyến tính cuối cùng (`2048 -> 10`):

<!--en:2f8523ea-->
::: {.slide title="Kiểm toán các khóa bị thiếu và ngoài dự kiến khi nạp từng phần"}

<!--en:ad5beb54-->
[Bắt các sai lệch checkpoint âm thầm]{.kicker}

<!--en:988b4ab8-->
- Khi nạp trọng số bên ngoài vào một kiến trúc đã chỉnh sửa ở chế độ không nghiêm ngặt, hãy luôn kiểm tra tập khóa bị thiếu và khóa ngoài dự kiến.

<!--en:1b2fa6cd-->
::: {.slide title="Đọc kết quả kiểm toán khóa của thao tác nạp từng phần"}

<!--en:ad5beb54-2-->
[Bắt các sai lệch checkpoint âm thầm]{.kicker}

<!--en:07c815e9-->
::: {.slide title="Kiểm tra khái niệm: tuần tự hóa và tiếp tục từ checkpoint"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:e8025b20-->
Hãy giải ba câu hỏi về lưu checkpoint sau:

<!--en:72bbc623-->
1. Giả sử một mạng MLP ($20 \to 256 \to 10$, `float32`) lưu vào `mlp.safetensors` có phần đầu JSON dài $n = 296$ byte (độ dài chính xác phụ thuộc vào tên tensor mà framework ghi ra). Tổng dung lượng chính xác của tệp tính bằng byte là bao nhiêu?

<!--en:f2885448-->
2. Mô hình hồi quy $20 \to 64 \to 1$ có $20 \times 64 + 64 + 64 \times 1 + 1 = 1{,}409$ tham số. Nếu ta tiếp tục huấn luyện ở $\eta = 0.05$ với một bộ tối ưu Adam mới ($\mathbf{m}=\mathbf{v}=\mathbf{0}$) và mọi phần tử gradient đều khác không, chuẩn Euclid $\|\Delta \mathbf{w}\|_2$ của ngay bước cập nhật tham số đầu tiên bằng bao nhiêu?

<!--en:b7b4e128-->
3. Bạn đổi tên `self.fc` thành `self.classifier` trong ResNet-50 rồi nạp một checkpoint tiền huấn luyện gốc với `strict=False`. Những gì sẽ xuất hiện trong `missing_keys` và `unexpected_keys`?

<!--en:557b98b6-->
**Đáp án:**

<!--en:31be5ef7-->
1. **$8 + 296 + 4 \times 7{,}946 = 32{,}088$ byte:** Tiền tố độ dài 8 byte $+$ phần đầu JSON 296 byte $+$ $31{,}784$ byte cho $7{,}946$ tham số `float32`.

<!--en:4bd3b3b7-->
2. **$\|\Delta \mathbf{w}\|_2 \approx 0.05 \sqrt{1{,}409} \approx 1.88$:** Mọi tọa độ đều bước một lượng $\pm \eta = \pm 0.05$ bất kể $\|\mathbf{g}\|_2$ nhỏ đến đâu.

<!--en:977ea09b-->
3. **`missing_keys` liệt kê `classifier.weight, classifier.bias` (giữ nguyên ngẫu nhiên); `unexpected_keys` liệt kê `fc.weight, fc.bias` (bị bỏ qua từ tệp).**

<!--en:a83bda2d-->
::: {.slide title="Tóm tắt: lưu, nạp và trọng số tiền huấn luyện"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:0d7345e7-->
- **Từ điển trạng thái và `safetensors`:** Lưu dữ liệu tensor đánh khóa theo đường dẫn cây; dùng `safetensors` (độ dài 8 byte + JSON + các byte thô) để chia sẻ an toàn không lo thực thi mã từ xa và hỗ trợ `mmap` không sao chép.

<!--en:01cde870-->
- **Checkpoint nguyên tử 5 thành phần:** Lưu trạng thái mô hình, moment $\mathbf{m}, \mathbf{v}$ của bộ tối ưu, trạng thái PRNG, bước $t$ và cấu hình ($12\text{ B/param} = 96\text{ GB}$ cho mô hình 8B) qua `.tmp` + `os.replace`.

<!--en:89ede936-->
- **Kiểm toán khóa tiền huấn luyện:** Khẳng định tường minh rằng `missing_keys` và `unexpected_keys` *chỉ* khớp với các tầng chủ định thay thế.
