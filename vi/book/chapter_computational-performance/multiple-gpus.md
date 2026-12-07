<!--en:59c23e2b-->
# Đa GPU từ những nguyên lý đầu tiên

<!--en:05736597-->
Mọi đợt huấn luyện từ đầu sách đến giờ chỉ dùng một GPU, dù máy trạm dựng sách của chúng ta gắn tới bốn chiếc. Cách đơn giản nhất để khai thác cả $k$ GPU là *song song dữ liệu* (data parallelism): cấp cho mỗi GPU một bản sao đầy đủ của mô hình cùng $1/k$ của mỗi minibatch, cộng các gradient thu được qua các GPU bằng một phép *allreduce*, rồi áp dụng cùng một bước cập nhật tham số trên mọi card.

<!--en:a71dde4f-->
Trên máy trạm của ta, truyền thông liên GPU đi qua PCIe 4.0 trung chuyển ở DRAM máy chủ (:numref:`subsec_hw-interconnects`), giới hạn mỗi liên kết ở mức danh định 32 GB/s – chậm hơn khoảng $30\times$ so với bộ nhớ trên card tốc độ 1 TB/s. Gắn thêm GPU thứ hai chỉ rút ngắn được một bước huấn luyện nếu phần tính toán mà nó gánh bớt kéo dài lâu hơn thời gian trao đổi gradient (cùng chi phí phát lệnh từ máy chủ) mà nó cộng thêm. Trong mục này, ta tự tay xây dựng song song dữ liệu, dẫn xuất thuật toán *allreduce dạng vòng* (ring allreduce) được dùng trong các thư viện truyền thông tập thể, và thiết lập mô hình chi phí giúp dự đoán thời gian mỗi bước đa GPU từ các hằng số đo riêng lẻ. Ta kiểm nghiệm mô hình này bằng LeNet trên Fashion-MNIST, nơi các bước tính cực nhỏ phơi bày thật rõ chi phí cố định từ máy chủ và truyền thông.

<!--en:6f57d25f-->
Trong PyTorch, ta cũng bật phép nhân ma trận tf32 và tự động tinh chỉnh tích chập cuDNN để các kernel có kích thước cố định chạy ở tốc độ xác lập:

<!--en:6bd38a5b-->
## Ba cách phân tách

<!--en:abd15161-->
Một mô hình cùng minibatch của nó có thể được phân hoạch qua các thiết bị theo ba cách cơ bản (:numref:`fig_splitting`):

<!--en:80373bdc-->
* **Song song dữ liệu** nhân bản mô hình trên mọi thiết bị, chia nhỏ minibatch qua các thiết bị và cộng gradient một lần mỗi bước. Cách này áp dụng được cho bất kỳ mô hình nào chứa vừa trên một GPU đơn lẻ, dù mỗi thiết bị vẫn phải giữ toàn bộ $16N$ byte trạng thái huấn luyện Adam ở fp32 (:numref:`sec_memory_precision`).

<!--en:b0c529d2-->
* **Song song đường ống** (pipeline parallelism) chia chồng các tầng qua các thiết bị, truyền kích hoạt theo chiều xuôi và gradient theo chiều ngược tại ranh giới giữa các chặng (Bài tập :exref:`ex_mg-pipeline`).

<!--en:81c691df-->
* **Song song tensor** (tensor parallelism) cắt nhỏ từng ma trận trọng số qua các thiết bị (như AlexNet trải trên hai GPU 3 GB vào năm 2012 :cite:`Krizhevsky.Sutskever.Hinton.2012`), phải truyền thông nhiều lần trong mỗi tầng (Bài tập :exref:`ex_mgp-tensor` ở :numref:`sec_sharding`).

<!--en:10cc3507-->
![Ba cách chia một mô hình qua hai thiết bị, với các ô thuộc mỗi thiết bị tô màu riêng: nhân bản mô hình và chia batch (song song dữ liệu); chia chồng tầng (song song đường ống); chia độ rộng của từng tầng (song song tensor).](../img/mdl-perf-splitting.svg)

<!--en:5b69a774-->
## Tự tay lập trình song song dữ liệu

<!--en:3dd20e5e-->
Một bước song song dữ liệu trên $k$ thiết bị gồm bốn giai đoạn (:numref:`fig_data_parallel`): chia minibatch thành $k$ phân mảnh bằng nhau; tính gradient của từng phân mảnh trên thiết bị tương ứng; cộng $k$ gradient qua phép allreduce để mọi thiết bị đều giữ tổng chung; và áp dụng bước cập nhật tham số giống hệt nhau trên mọi thiết bị. Vì tất cả các bản sao xuất phát từ bộ tham số giống hệt nhau và nhận cập nhật giống hệt nhau nên chúng luôn đồng bộ mà không bao giờ phải sao chép lại trọng số.

<!--en:e294a3f3-->
![Một bước song song dữ liệu trên hai GPU. Chia minibatch, chạy lượt truyền xuôi và truyền ngược giống nhau trên từng bản sao, cộng các gradient bằng phép allreduce, rồi áp dụng cùng một cập nhật ở mọi nơi.](../img/mdl-perf-data-parallel.svg)

<!--en:be48cf4e-->
### Mô hình và dữ liệu

<!--en:4cdae828-->
Ta viết LeNet (:numref:`sec_lenet`, dùng hàm kích hoạt ReLU và khởi tạo He) dưới dạng hàm theo một danh sách tường minh các tensor tham số để mọi phép sao chép xuyên thiết bị đều hiện rõ. Bộ 61 706 tham số fp32 của mạng chỉ chiếm 247 KB, còn 60 000 ảnh huấn luyện Fashion-MNIST chiếm 188 MB – đủ nhỏ để giữ sẵn một bản sao tập dữ liệu trên mỗi GPU nhằm loại hẳn khâu nạp dữ liệu từ máy chủ khỏi các phép đo thời gian.

<!--en:707c5cc7-->
Ta kiểm tra có ít nhất hai GPU khả dụng, nhân bản tập huấn luyện Fashion-MNIST lên cả hai thiết bị (`train_data`), rồi sinh một bộ khởi tạo tham số chung `base` cho toàn bộ các thí nghiệm bên dưới:

<!--en:284f4fee-->
Trong JAX, mảng đa thiết bị được đặt lên một *lưới* thiết bị đặt tên thông qua `NamedSharding` và `PartitionSpec` (`P('data')` phân mảnh trục đầu tiên dọc theo trục lưới `'data'`; `P()` nhân bản toàn bộ mảng trên mọi thiết bị).

<!--en:24c16821-->
### Quảng bá và allreduce

<!--en:56eaa878-->
*Quảng bá* (broadcast) sao chép bộ tham số ban đầu tới mọi thiết bị một lần duy nhất; *allreduce* cộng mỗi thiết bị một tensor và để lại tổng chung trên tất cả các thiết bị.

<!--en:e8dd4a50-->
Ta viết một phép allreduce *hình sao* đơn giản (thiết bị 0 thu gom và cộng mọi tensor, rồi sao chép tổng ngược trở lại).

<!--en:ed1ea4a6-->
Ta sử dụng `jax.shard_map` cùng `jax.lax.psum` (ủy quyền thực thi cho NCCL).

<!--en:7b090196-->
Ta có thể kiểm thử `allreduce` bằng cách đặt `[1.0, 1.0]` trên thiết bị 0 và `[2.0, 2.0]` trên thiết bị 1, rồi kiểm tra cả hai thiết bị đều nhận được tổng theo từng phần tử `[3.0, 3.0]`:

<!--en:e6ff71be-->
### Bước song song dữ liệu

<!--en:b61d3f92-->
Với $k$ phân mảnh có kích thước bằng nhau, trung bình cộng của $k$ gradient mất mát trung bình trên từng phân mảnh bằng đúng gradient trên toàn bộ minibatch (Bài tập :exref:`ex_mg-normalization`). Vì mỗi lời gọi allreduce đều chịu một độ trễ cố định bất kể kích thước thông điệp, ta nối 10 tensor gradient của LeNet thành một vector phẳng duy nhất và chỉ thực hiện một phép allreduce mỗi bước. Truyền `communicate=False` sẽ bỏ qua phép allreduce để đo riêng thời gian tính toán thuần trên thiết bị.

<!--en:6b9ff784-->
### Kiểm tra một bước

<!--en:9bca71b5-->
Trước khi đo thời gian bất cứ thứ gì, ta kiểm chứng rằng một bước song song dữ liệu trên hai GPU cho ra bản cập nhật tham số giống hệt một bước trên một GPU đơn lẻ chạy qua cùng 256 mẫu (dùng số học fp32 nghiêm ngặt để khác biệt thuật toán tích chập dưới tf32 không che lấp các lỗi như quên chia cho $k$).

<!--en:429026e7-->
Bản cập nhật trên một GPU và hai GPU khớp nhau tới mức sai số làm tròn của fp32 (khoảng $10^{-7}$).

<!--en:d5c96c4c-->
## Allreduce dạng vòng

<!--en:af82eaaf-->
Phép allreduce hình sao định tuyến toàn bộ lưu lượng qua thiết bị 0, buộc nút trung tâm phải gửi và nhận $(k-1)S$ byte cho khối gradient kích thước $S$. Tải tại nút trung tâm tăng lên theo mỗi thiết bị gắn thêm, trong khi từng thiết bị còn lại chỉ xử lý $S$ byte theo mỗi chiều (:numref:`fig_star_vs_ring`, bên trái).

<!--en:46a1ceb4-->
![Lưu lượng của phép allreduce hình sao và dạng vòng với $k = 4$. Nút trung tâm hình sao gửi và nhận $(k-1)S$ byte; trong cấu trúc vòng, mỗi thiết bị gửi và nhận $2(k-1)S/k$ byte, luôn nhỏ hơn $2S$ với mọi $k$.](../img/mdl-perf-star-vs-ring.svg)

<!--en:8fc151ff-->
*Allreduce dạng vòng* :cite:`Patarasuk.Yuan.2009,Sergeev.Del-Balso.2018` loại bỏ nút trung tâm đó. Thuật toán xếp $k$ thiết bị thành một vòng logic và phân bổ đều lưu lượng giữa chúng, chia khối gradient $S$ byte của mỗi thiết bị thành $k$ khúc cỡ $S/k$ byte rồi chạy hai pha, mỗi pha gồm $k - 1$ bước (:numref:`fig_ring_allreduce`):

<!--en:319ceb4a-->
1. **Reduce-scatter:** Trong mỗi bước của $k - 1$ bước, từng thiết bị gửi một khúc sang thiết bị kế tiếp và cộng khúc nhận được từ thiết bị liền trước vào bản sao cục bộ của mình. Sau $k - 1$ bước, mỗi thiết bị nắm giữ tổng hoàn chỉnh của một khúc riêng biệt.

<!--en:2c314b1d-->
2. **All-gather:** Qua $k - 1$ bước tiếp theo, các khúc đã cộng xong luân chuyển quanh vòng cho đến khi mọi thiết bị đều nắm đủ cả $k$ khúc tổng.

<!--en:58410af4-->
Mỗi thiết bị gửi $(k-1)S/k$ byte trong mỗi pha, tức tổng cộng

<!--en:8d2c9861-->
Lưu lượng mỗi thiết bị bằng $S$ tại $k = 2$ và luôn nhỏ hơn ngặt $2S$ bất kể có bao nhiêu thiết bị tham gia vào vòng. Hơn nữa, hai pha này còn hữu ích một cách độc lập: huấn luyện phân mảnh (:numref:`sec_sharding`) dùng reduce-scatter để phân hoạch gradient đã cộng và dùng all-gather để ghép lại trọng số đã phân mảnh.

<!--en:9c031675-->
![Allreduce dạng vòng trên bốn GPU tính từng bước một. Pha reduce-scatter tích lũy mỗi thiết bị một khúc quanh vòng; sau đó pha all-gather phân phối các khúc đã hoàn tất. Mỗi ô đếm số phần đóng góp trong bốn GPU mà khúc đó đang giữ, nên khúc ghi 4 là đã hoàn chỉnh. Ô có viền đậm là khúc mà một GPU vừa nhận ở bước đó, và sơ đồ vòng ở khung cuối cho biết GPU nào gửi sang GPU nào.](../img/mdl-perf-ring-allreduce.svg)

<!--en:ddb14c22-->
Ta lập trình vòng hai pha này bằng NumPy, theo dõi cả các khúc tích lũy trên từng thiết bị lẫn tổng số byte `sent` mà mỗi thiết bị đã gửi:

<!--en:77aaad12-->
Kiểm thử `ring_allreduce` trên các vector ngẫu nhiên gồm 1024 số thực dấu phẩy động qua $k \in \{2, 4, 8, 16\}$ thiết bị xác nhận rằng mọi thiết bị đều nhận được tổng chính xác trong khi gửi đúng $2(k-1)S/k$ byte:

<!--en:4d58eb34-->
Dù số byte trên mỗi thiết bị bị chặn bởi $2S$, cấu trúc vòng phải thực hiện $2(k-1)$ chặng tuần tự, mỗi chặng đều chịu độ trễ khởi động. Với thông điệp nhỏ trên nhiều GPU, các thư viện tập thể chuyển sang thuật toán cây có độ sâu $\log_2 k$ (Bài tập :exref:`ex_mg-latency`).

<!--en:a0b49ef3-->
## Chi phí truyền thông và độ mở rộng

<!--en:c1c8b928-->
### Mô hình chi phí cho một bước

<!--en:6778fe69-->
Theo mô hình độ trễ–băng thông :cite:`Hockney.1994,Thakur.Rabenseifner.Gropp.2005`, mỗi lời gọi allreduce trả một độ trễ khởi động cố định $\alpha$ cộng với thời gian $\beta_{\textrm{link}}$ cho mỗi byte mà từng thiết bị gửi đi (nghịch đảo của *băng thông bus* allreduce). Khi không chồng lấp, một bước trên $k$ thiết bị với batch toàn cục $B$ và $c$ lời gọi allreduce tiêu tốn

<!--en:373725b9-->
trong đó $c = 0$ tại $k = 1$. Thiết bị thứ hai chỉ rút ngắn được bước tính nếu $t_{\textrm{compute}}(B) - t_{\textrm{compute}}(B/2) > c\alpha + S\,\beta_{\textrm{link}}$.

<!--en:57c2f1e9-->
### Độ trễ và băng thông của allreduce

<!--en:4955fec1-->
Ta đo $\alpha$ bằng một phép allreduce 1 số thực dấu phẩy động và đo $\beta_{\textrm{link}}$ bằng phép allreduce $2^{26}$ số thực dấu phẩy động (268 MB) trên hai GPU:

<!--en:c49eb477-->
Để kiểm tra xem :eqref:`eq_dp_cost` có dự đoán đúng lợi ích của việc gộp gradient hay không, ta chạy allreduce trên 10 tensor gradient của LeNet (tổng $S = 247$ KB) theo hai cách: gọi riêng từng tensor ($c = 10$) so với nối thành một vector phẳng duy nhất ($c = 1$), vốn theo lý thuyết sẽ chênh nhau $9\alpha$:

<!--en:5ebeb0fe-->
Với khối gradient 247 KB, chín phong bì thông điệp phát sinh thêm ($9\alpha$) còn đắt hơn toàn bộ số byte chứa bên trong chúng – đó chính là lý do các thư viện song song dữ liệu cấp sản xuất luôn đóng gói các gradient nhỏ vào những bucket lớn trước khi truyền thông (:numref:`sec_multi_gpu_concise`).

<!--en:7de54855-->
### LeNet trên một và hai GPU

<!--en:1e23d648-->
Trước khi chạy LeNet trên hai GPU, ta hãy đo vết công việc cục bộ của nó trên một GPU với minibatch 256 mẫu:

<!--en:e997b6f6-->
GPU bị bỏ không trong phần lớn bước tính: LeNet ở kích thước batch 256 bị giới hạn bởi chi phí điều phối, nên thời gian bước của nó bằng đúng thời gian phát lệnh từ máy chủ $h_{\textrm{step}}$. Hệ quả là giảm nửa batch từ 256 xuống 128 trên một GPU hầu như không làm đổi thời gian bước, trong khi điều khiển hai GPU từ một luồng máy chủ duy nhất lại tốn xấp xỉ $2 h_{\textrm{step}}$ (:numref:`fig_one_launcher`):

<!--en:c32b8cd2-->
Đưa thêm ngưỡng sàn phát lệnh từ một máy chủ $k\,h_{\textrm{step}}$ vào cạnh thời gian tính toán trên thiết bị $t_{\textrm{dev}}(B/k)$ giúp tinh chỉnh :eqref:`eq_dp_cost` thành

<!--en:3d2e3ee2-->
![Một bước bị giới hạn bởi máy chủ trên hai GPU, minh họa một máy chủ phát lệnh công việc cho GPU 0 rồi mới tới GPU 1. Mỗi GPU phải nằm chờ trong lúc máy chủ phục vụ card kia, nên một bước gồm các kernel ngắn sẽ tốn khoảng $2h_{\textrm{step}}$ thời gian máy chủ cộng thêm phần trao đổi dữ liệu.](../img/mdl-perf-one-launcher.svg)

<!--en:52a3b2b4-->
Để kiểm định cả hai dự đoán từ đầu đến cuối, ta viết vòng lặp huấn luyện `train` chạy mỗi epoch theo một hoán vị mẫu sinh sẵn trong `orders`, trả về thời gian bước trung bình (bỏ qua epoch đầu tiên) cùng độ chính xác tập kiểm định:

<!--en:baaf108c-->
Bây giờ ta chạy `train` trong năm epoch ở kích thước batch toàn cục 256 trên $k \in \{1, 2\}$ GPU rồi đối chiếu thời gian bước hai GPU đo được `t_step[2]` với cả dự đoán ngây thơ :eqref:`eq_dp_cost` lẫn mô hình một bộ phát lệnh :eqref:`eq_dp_one-launcher`:

<!--en:81bfecd0-->
Cả hai lần chạy đều đạt cùng độ chính xác kiểm tra, và :eqref:`eq_dp_one-launcher` dự đoán chính xác mức chậm đi trên hai GPU: ở batch 256, phần trao đổi gradient của LeNet rất nhỏ (khoảng 0.1 ms), còn nút cổ chai thực sự nằm ở việc cấp việc cho hai GPU từ một bộ phát lệnh đơn lẻ trên máy chủ.

<!--en:a925d5e9-->
### Mở rộng mạnh, mở rộng yếu và minibatch lớn hơn

<!--en:3271f9db-->
Các bài đo kiểm đa GPU tuân theo một trong hai quy ước: *mở rộng mạnh* giữ cố định batch toàn cục $B$ khi $k$ tăng (nhằm hoàn thành cùng một bước tính nhanh hơn), trong khi *mở rộng yếu* giữ cố định batch mỗi GPU là $b$ để batch toàn cục tăng theo $kb$ (nhằm đạt thông lượng gấp $k\times$ tính bằng mẫu/giây, dù batch toàn cục lớn hơn sẽ làm thay đổi động lực học tối ưu hóa, :numref:`sec_batch_size`). Mở rộng mạnh thuộc chế độ của *định luật Amdahl* :cite:`Amdahl.1967`: phần không thể song song hóa của bước tính, ở đây là bộ phát lệnh máy chủ và bước trao đổi gradient, đặt trần cho mức tăng tốc dù ta có thêm bao nhiêu GPU đi nữa. Mở rộng yếu thuộc chế độ của *định luật Gustafson* :cite:`Gustafson.1988`: khi khối lượng công việc tăng theo số bộ xử lý, phần tuần tự co lại tương đối so với phần song song, nhờ đó thông lượng có thể tiếp tục tăng.

<!--en:d63a11c9-->
Theo :eqref:`eq_dp_one-launcher`, GPU thứ hai cải thiện thông lượng mở rộng yếu ($2\,t(1)/t(2) > 1$) khi

<!--en:8b28db30-->
GPU thứ hai không bao giờ giúp ích khi $t_{\textrm{dev}}(b) \le h_{\textrm{step}}$; một khi $t_{\textrm{dev}}(b)$ vượt xa $2h_{\textrm{step}}$ cùng thời gian trao đổi gradient, hệ số tăng tốc sẽ tiến dần tới 2. Ta kiểm chứng điều này qua $b \in \{256, 4096, 32768\}$ mẫu mỗi GPU:

<!--en:2a68a27e-->
Tại $b = 256$, GPU thứ hai không mang lại mức tăng tốc nào; tại $b = 32{,}768$, khối lượng tính toán trên thiết bị vượt xa $2h_{\textrm{step}}$ và phần trao đổi gradient 247 KB, giúp thông lượng tăng gần gấp đôi đúng như dự đoán.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:2259d3b8-->
Song song dữ liệu nhân bản mô hình trên $k$ thiết bị, tính gradient trên $1/k$ minibatch ở mỗi thiết bị và cộng các gradient qua phép allreduce trước khi cập nhật. Allreduce dạng vòng phân rã phép cộng thành một pha reduce-scatter nối tiếp bởi một pha all-gather, gửi $2(k-1)S/k < 2S$ byte mỗi thiết bị qua $2(k-1)$ chặng. Mô hình chi phí bước :eqref:`eq_dp_one-launcher` kết hợp thời gian tính toán trên thiết bị, chi phí phát lệnh từ một máy chủ $k\,h_{\textrm{step}}$, độ trễ mỗi lời gọi $c\alpha$ và chi phí băng thông $2(k-1)S\beta_{\textrm{link}}/k$, giải thích vì sao nối các tensor gradient nhỏ giúp tiết kiệm $9\alpha$ và vì sao GPU thứ hai chỉ tăng tốc huấn luyện khi thời gian tính toán trên mỗi GPU vượt qua cả chi phí phát lệnh lẫn truyền thông.

<!--en:2294243a-->
## Bài tập

<!--en:3664279c-->
1. **Song song dữ liệu so với song song đường ống.** Xét một chồng gồm $L$ tầng tuyến tính không có hệ số điều chỉnh, độ rộng $d$ ở fp32 được huấn luyện trên hai GPU với kích thước batch $B$. Song song dữ liệu thực hiện allreduce toàn bộ gradient trọng số; còn song song đường ống hai chặng (:numref:`fig_splitting`) đặt $L/2$ tầng lên mỗi GPU, gửi kích hoạt cỡ $B \times d$ theo chiều xuôi và gradient theo chiều ngược qua lát cắt.
    1. Hãy đếm số byte truyền mỗi bước trong từng sơ đồ, tính giá trị cụ thể cho $L = 32, d = 4096, B = 256$, và tìm điều kiện trên $(B, L, d)$ để song song dữ liệu di chuyển ít byte hơn.
    1. Khi batch được chia thành $m$ micro-batch đường ống :cite:`Huang.Cheng.Bapna.ea.2019`, hãy suy ra tỷ phần bọt trống (nhàn rỗi) của mỗi GPU trong đường ống hai chặng và tính giá trị cho $m = 1$ cùng $m = 8$.
   :exlabel:`ex_mg-pipeline`

<!--en:7d330d70-->
2. **Chuẩn hóa gradient.** Hãy so sánh hai công thức tính gradient song song dữ liệu trên $k$ phân mảnh của một batch gồm $B$ mẫu: Công thức A cộng mất mát từng mẫu trên mỗi thiết bị, cộng gradient qua các thiết bị rồi chia cho $B$; Công thức B lấy trung bình mất mát từng mẫu trên mỗi thiết bị rồi lấy trung bình cộng $k$ gradient thiết bị.
    1. Hãy chứng minh rằng cả hai công thức đều cho đúng gradient trung bình toàn batch khi mọi phân mảnh đều chứa $B/k$ mẫu.
    1. Với một mô hình ngôn ngữ lấy trung bình mất mát theo token, giả sử hai phân mảnh chứa 3000 và 1000 token. Hãy tìm trọng số tương đối mà Công thức B gán cho một token ở từng phân mảnh, và sửa lại Công thức B để nó vẫn chính xác khi số lượng token không bằng nhau.
   :exlabel:`ex_mg-normalization`

<!--en:4a712844-->
3. **Hệ số tăng tốc mở rộng mạnh.** Hãy mô hình hóa thời gian tính toán trên phân mảnh bởi $t_{\textrm{compute}}(s) = t_0 + s\,t_1$ và bỏ qua $\alpha$, sao cho theo :eqref:`eq_dp_cost` với batch toàn cục cố định $B$:
   $$t_{\textrm{step}}(k) = t_0 + \frac{B\,t_1}{k} + \frac{2(k-1)}{k}\,S\,\beta_{\textrm{link}}.$$
    1. Hãy chứng minh rằng hệ số tăng tốc mở rộng mạnh $R(k) = t_{\textrm{step}}(1) /
       t_{\textrm{step}}(k) > 1$ đúng với một giá trị $k > 1$ khi và chỉ khi nó đúng với mọi $k > 1$, đồng thời tìm $\lim_{k \to \infty} R(k)$.
    1. Với $N = 11.2$M tham số fp32, $t_0 = 2$ ms, $t_1 = 0.2$ ms/mẫu và $B = 256$, hãy tính $R(2)$, $R(4)$ và $\lim_{k \to \infty} R(k)$ tại băng thông bus 20 GB/s và 5 GB/s, đồng thời tìm băng thông bus tối thiểu để đạt được tăng tốc.
    1. Hãy tính lại $R(4)$ và $\lim_{k \to \infty} R(k)$ tại 5 GB/s khi gradient được truyền ở bf16 ($S$ giảm một nửa).

<!--en:af35d421-->
4. [code] **Tự lập trình allreduce dạng vòng.** ●
    1. Với $k$ thiết bị mỗi chiếc giữ $S$ byte, hãy so sánh tổng số byte di chuyển và số byte gửi/nhận bởi thiết bị bận nhất giữa allreduce hình sao và allreduce dạng vòng. Hãy dự đoán tỷ số thời gian của chúng khi cả $k$ liên kết hai chiều hoạt động đồng thời so với khi mọi lượt truyền phải chia sẻ tuần tự một bus duy nhất.
    1. Hãy lập trình `ring_allreduce(data)` trong PyTorch bằng `chunk` và các phép sao chép `.to()` tường minh, kiểm chứng với `allreduce` cho $k \in \{2, 3, 4\}$, rồi đo kiểm cả hai trên 64M số thực dấu phẩy động mỗi thiết bị tại $k = 2$ và $k = 4$.

<!--en:62688d4b-->
4. [code] **Tự lập trình allreduce dạng vòng.** ●
    1. Với $k$ thiết bị mỗi chiếc giữ $S$ byte, hãy so sánh tổng số byte di chuyển và số byte gửi/nhận bởi thiết bị bận nhất giữa allreduce hình sao và allreduce dạng vòng. Hãy dự đoán tỷ số thời gian của chúng khi cả $k$ liên kết hai chiều hoạt động đồng thời so với khi mọi lượt truyền phải chia sẻ tuần tự một bus duy nhất.
    1. Hãy lập trình `ring_allreduce` bên trong `jax.shard_map` bằng `jax.lax.ppermute` và `jax.lax.axis_index`, kiểm chứng với `jax.lax.psum` cho $k \in \{2, 4\}$, rồi đo kiểm trên 64M số thực dấu phẩy động mỗi thiết bị.

<!--en:635629a4-->
5. **Độ trễ trong allreduce.** ● Nếu một chặng truyền $n$ byte mất $\alpha_{\textrm{hop}} + n\,\beta_{\textrm{link}}$ thì phép allreduce dạng vòng gồm $2(k-1)$ bước mất
   $$t_{\textrm{ring}} = 2(k-1)\left(\alpha_{\textrm{hop}} + \frac{S}{k}\,\beta_{\textrm{link}}\right),$$
   trong khi phép allreduce cây nhị phân (cộng dồn lên gốc, quảng bá xuống lá trong $2\log_2 k$ bước cỡ $S$ byte) mất
   $$t_{\textrm{tree}} = 2\log_2 k \left(\alpha_{\textrm{hop}} + S\,\beta_{\textrm{link}}\right).$$
    1. Hãy so sánh cách số hạng độ trễ và số hạng băng thông của mỗi thuật toán tăng theo $k$. Với $k = 8$, $\alpha_{\textrm{hop}} = 10$ µs và băng thông bus 20 GB/s, hãy tìm kích thước thông điệp giao cắt $S$ mà dưới ngưỡng đó thuật toán cây nhanh hơn.
    1. Tại $k = 2$, hãy biểu diễn kích thước thông điệp nửa hiệu năng $S_{1/2}$ (nơi độ trễ cố định bằng thời gian truyền) theo $\alpha$ và $\beta_{\textrm{link}}$, tính giá trị từ số đo của bạn ở :numref:`subsec_mg-accounting` rồi đối chiếu với kích thước bucket gradient của :numref:`sec_multi_gpu_concise`.
   :exlabel:`ex_mg-latency`

<!--en:50e76aef-->
[Thảo luận](https://d2l.discourse.group/t/36791)

<!--en:8fa21526-->
Phép toán tập thể phân tán và song song dữ liệu từ đầu<br>**phân loại song song · quảng bá và allreduce · allreduce dạng vòng · mô hình chi phí bước · mở rộng mạnh và yếu**

<!--en:6036df64-->
::: {.slide title="Khi nào GPU thứ hai thực sự rút ngắn một bước huấn luyện?"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:0130dcac-->
- **Lợi tức tính toán:** Chia một minibatch gồm $B$ mẫu qua $k$ GPU giúp giảm khối lượng truyền xuôi và truyền ngược cục bộ của mỗi GPU xuống còn $B/k$ mẫu.

<!--en:a88ab654-->
- **Thuế truyền thông và khởi chạy:** Cả $k$ GPU phải cộng các gradient cỡ $S$ byte qua PCIe ($\le 32\text{ GB/s}$ so với DRAM $1\text{ TB/s}$ trên card), đồng thời vòng lặp máy chủ đơn luồng phải trả $k \cdot h_{\textrm{step}}$.

<!--en:6b7ec50b-->
- **Quy tắc hòa vốn:** GPU thứ hai chỉ tăng tốc bước tính **khi và chỉ khi** thời gian tính toán tiết kiệm được lớn hơn thời gian truyền liên GPU cộng chi phí điều phối tăng thêm.

<!--en:f97bd025-->
::: {.slide title="Ba cách phân hoạch huấn luyện qua các thiết bị"}

<!--en:35e676d9-->
[Phân loại song song]{.kicker}

<!--en:0c46952d-->
- **Song song dữ liệu (DP):** Nhân bản toàn bộ mô hình ($16N$ byte cho Adam `fp32`) trên mọi GPU, phân mảnh minibatch dọc theo trục batch và trao đổi gradient mỗi bước một lần qua **allreduce**.

<!--en:1733e9c3-->
- **Song song đường ống và song song tensor (PP / TP):** Phân hoạch chiều sâu mô hình (các chặng tầng) hoặc chiều rộng (từng ma trận trọng số) qua các GPU khi mô hình quá lớn cho một card, truyền thông kích hoạt tại ranh giới các tầng.

<!--en:b2f1f30a-->
::: {.slide title="Giải phẫu một bước huấn luyện song song dữ liệu"}

<!--en:58145270-->
[Song song dữ liệu]{.kicker}

<!--en:a3376b57-->
- **Bốn giai đoạn mỗi bước:** (1) Chia minibatch gồm $B$ mẫu thành $k$ phân mảnh rời nhau cỡ $B/k$ mẫu; (2) chạy lượt truyền xuôi và truyền ngược độc lập trên từng GPU; (3) cộng $k$ gradient cục bộ qua phép **allreduce**; (4) áp dụng bước cập nhật bộ tối ưu giống hệt nhau trên mọi GPU.

<!--en:e0992976-->
- **Bất biến trọng số đồng bước:** Vì mọi bản sao đều bắt đầu từ cùng bộ tham số đã quảng bá và áp dụng cập nhật gradient giống hệt nhau, trọng số của chúng mãi mãi trùng khớp mà không cần quảng bá lại.

<!--en:5c85d900-->
::: {.slide title="Hai phép nguyên thủy quảng bá và allreduce"}

<!--en:c1bde34a-->
[Nguyên thủy tập thể]{.kicker}

<!--en:e8e87cfb-->
Song song dữ liệu dựa trên hai phép truyền thông tập thể qua $k$ thiết bị:

<!--en:a48921b1-->
- **`broadcast(params, devices)`:** Sao chép tham số mô hình ban đầu từ thiết bị $0$ tới cả $k$ thiết bị một lần duy nhất khi bắt đầu huấn luyện.

<!--en:7fd2e9d9-->
- **`allreduce(grads)`:** Cộng mỗi thiết bị $j \in \{0, \ldots, k-1\}$ một tensor $x_j$ và để lại tổng đầy đủ $\sum_{j=0}^{k-1} x_j$ trên **mọi** thiết bị.

<!--en:c7b24d55-->
::: {.slide title="Lấy trung bình gradient chính xác qua k phân mảnh bằng nhau"}

<!--en:8a5e0542-->
[Bất biến toán học]{.kicker}

<!--en:250ec16c-->
- **Bắt buộc phải chia cho $k$:** Vì mỗi thiết bị tính một gradient mất mát trung bình cục bộ $\mathbf{g}_j$ trên $B/k$ mẫu còn `allreduce` lại tính **tổng** của chúng, phép chia cho $k$ mới khôi phục đúng gradient toàn cục.

<!--en:fcab0862-->
- **Lỗi âm thầm nếu bỏ sót:** Quên nhân $1/k$ sẽ âm thầm nhân tốc độ học lên gấp $k$ lần ($k\eta$), làm suy giảm hội tụ mà không hề báo lỗi dừng chương trình.

<!--en:0f836653-->
::: {.slide title="Kiểm tra gradient một bước: 1 GPU so với 2 GPU"}

<!--en:2796e9c9-->
[Kỷ luật kiểm chứng]{.kicker}

<!--en:44de2b4d-->
Trước khi đo thời gian bất kỳ vòng lặp đa GPU nào, ta chạy một bước SGD trên $B = 256$ ảnh Fashion-MNIST bằng $1$ GPU và bằng $2$ GPU (ở `float32` nghiêm ngặt, tắt làm tròn `tf32`) xuất phát từ cùng một bộ trọng số ban đầu:

<!--en:449a1999-->
Cập nhật tham số trên một GPU và hai GPU khớp nhau tới mức làm tròn dấu phẩy động `float32` ($\sim 10^{-7}$ so với độ lớn cập nhật $\sim 10^{-2}$), chứng tỏ khâu cắt lát phân mảnh, tỷ lệ mất mát, allreduce và phép chia $1/k$ đều chính xác.

<!--en:4265deab-->
::: {.slide title="Vì sao allreduce hình sao nghẽn tại thiết bị trung tâm"}

<!--en:03d92745-->
[Cấu trúc sao so với vòng]{.kicker}

<!--en:26ed6763-->
- **Allreduce hình sao ($O(kS)$ tại nút trung tâm):** Thiết bị $0$ thu gom $(k-1)$ tensor gradient cỡ $S$, cộng chúng lại rồi phát trả $(k-1)$ bản sao ($12\text{ GB}$ gửi/nhận tại $k=4$ với $S=4\text{ GB}$).

<!--en:c1434770-->
- **Allreduce dạng vòng ($< 2S$ mỗi GPU):** Cả $k$ GPU luân chuyển các khúc cỡ $S/k$ quanh vòng logic trong $2(k-1)$ bước, mỗi GPU gửi $\frac{2(k-1)}{k}S$ byte ($6\text{ GB}$ tại $k=4$).

<!--en:c48463af-->
- **Tối ưu băng thông:** Lưu lượng vòng trên mỗi GPU luôn bị chặn dưới $2S$ ngay cả khi $k \to \infty$.

<!--en:c07dd61c-->
::: {.slide title="Allreduce dạng vòng: reduce-scatter nối tiếp bởi all-gather"}

<!--en:fd58ed5e-->
[Allreduce dạng vòng]{.kicker}

<!--en:f45c6ee7-->
- **Hai pha, mỗi pha $k - 1$ bước trên các khúc kích thước $S/k$:**
  1. **Reduce-scatter ($k-1$ chặng):** Mỗi GPU gửi một khúc $S/k$ sang GPU kế cận trên vòng và cộng khúc nhận về vào bộ đệm cục bộ; sau $k-1$ chặng, mỗi GPU nắm giữ **tổng hoàn chỉnh của một phân mảnh $1/k$ duy nhất**.
  2. **All-gather ($k-1$ chặng):** Các phân mảnh $S/k$ đã hoàn tất luân chuyển quanh vòng không cần cộng thêm cho tới khi mọi GPU đều có đủ cả $k$ phân mảnh tổng.

<!--en:4b347960-->
::: {.slide title="Kiểm chứng lưu lượng vòng (< 2S) và số chặng tuần tự"}

<!--en:e400b837-->
[Mô phỏng vòng]{.kicker}

<!--en:c44b87b5-->
Mỗi bước trong $2(k-1)$ bước trên vòng truyền đi một khúc $S/k$ byte mỗi GPU, nên tổng số byte mỗi GPU gửi là $\frac{2(k-1)}{k} S < 2S$:

<!--en:25a8f556-->
- **Đánh đổi băng thông và độ trễ:** Allreduce dạng vòng đạt tối ưu băng thông cho tensor lớn ($S$ không phụ thuộc vào $k$ khi $k$ tăng), nhưng phải đi qua $2(k-1)$ chặng tuần tự (mỗi chặng chịu độ trễ khởi động $\alpha_{\textrm{hop}}$). Với thông điệp nhỏ trên nhiều GPU, NCCL chuyển sang cây sâu $2\log_2 k$ chặng.

<!--en:327b9a1f-->
::: {.slide title="Mô hình chi phí độ trễ–băng thông cho một bước song song"}

<!--en:d5c9f8ce-->
[Mô hình chi phí bước]{.kicker}

<!--en:0399a6cd-->
Theo mô hình độ trễ–băng thông của Hockney, mỗi lời gọi allreduce chịu một độ trễ khởi động cố định $\alpha$ cộng với thời gian truyền $\beta_{\textrm{link}}$ trên mỗi byte mà từng thiết bị gửi đi (nghịch đảo của *băng thông bus* allreduce):

<!--en:d6c28674-->
- **$t_{\textrm{compute}}(B/k)$:** Thời gian truyền xuôi, truyền ngược và cập nhật bộ tối ưu cục bộ trên phân mảnh $B/k$ mẫu.

<!--en:76af33da-->
- **$c\,\alpha$:** Chi phí khởi động cố định qua $c$ lời gọi allreduce riêng rẽ mỗi bước ($c = 0$ khi $k = 1$).

<!--en:50128092-->
- **$\frac{2(k-1)}{k} S \beta_{\textrm{link}}$:** Thời gian truyền byte cho tổng cộng $S$ byte gradient mỗi GPU.

<!--en:0cca0108-->
- **Khi nào $k = 2$ thắng $k = 1$:** GPU thứ hai chỉ rút ngắn bước tính nếu $t_{\textrm{compute}}(B) - t_{\textrm{compute}}(B/2) > c\alpha + S\beta_{\textrm{link}}$.

<!--en:e786ebde-->
::: {.slide title="Đo độ trễ tập thể α và băng thông β_link"}

<!--en:37794ebb-->
[Hiệu chuẩn liên kết]{.kicker}

<!--en:e844cf9e-->
Ta hiệu chuẩn $\alpha$ bằng phép allreduce 1 số thực ($4\text{ B}$) và $\beta_{\textrm{link}}$ bằng phép allreduce $2^{26}$ số thực ($268\text{ MB}$) giữa hai card RTX 4090:

<!--en:df4de7d7-->
- **Vì sao băng thông bus thấp hơn nhiều mức $32\text{ GB/s}$:** Do các card RTX 4090 phổ thông không có NVLink lẫn truy cập ngang hàng PCIe, mọi byte liên GPU đều phải đi qua PCIe vào DRAM máy chủ rồi lại đi ngược qua PCIe tới GPU đích.

<!--en:52d411b4-->
::: {.slide title="Vì sao phải nối các tensor gradient nhỏ lại với nhau"}

<!--en:c132dbe1-->
[Phong bì so với số byte]{.kicker}

<!--en:b7f6d050-->
LeNet có $10$ tensor tham số (5 trọng số, 5 hệ số điều chỉnh) với tổng cộng $61{,}706$ tham số `float32` ($S = 247\text{ KB}$). Gọi allreduce từng tensor một ($c = 10$) so với nối thành một vector phẳng duy nhất ($c = 1$) đều di chuyển đúng $247\text{ KB}$ như nhau:

<!--en:541113b8-->
**Cái giá nằm ở số phong bì ($9\alpha$):** Với khối gradient $247\text{ KB}$, $S\beta_{\textrm{link}} \lesssim 100\,\mu\text{s}$, nên phát thêm $9$ lời gọi allreduce tốn thời gian cho độ trễ khởi động còn nhiều hơn cả thời gian truyền toàn bộ byte gradient. Hãy luôn gộp hoặc đóng bucket các gradient nhỏ trước khi truyền thông.

<!--en:17ac7de7-->
::: {.slide title="Đo vết LeNet: bước một GPU bị giới hạn bởi chi phí điều phối"}

<!--en:fa4587d3-->
[Đo vết bước cục bộ]{.kicker}

<!--en:f803ccc6-->
Trước khi đo thời gian LeNet trên hai GPU ở kích thước batch toàn cục $B = 256$, ta đo vết phần tính toán cục bộ (`communicate=False`) trên một GPU:

<!--en:b8ff765a-->
- **Phát lệnh từ máy chủ chiếm ưu thế:** GPU chỉ bận trong một phần rất nhỏ của bước tính; LeNet tại $B = 256$ **bị giới hạn bởi chi phí điều phối**, nên thời gian bước một GPU do thời gian khởi chạy từ máy chủ $h_{\textrm{step}}$ quyết định chứ không phải số học GPU.

<!--en:803b901b-->
::: {.slide title="Nút cổ chai một bộ phát lệnh: công việc máy chủ tăng gấp đôi"}

<!--en:b30a8bf2-->
[Trần phát lệnh máy chủ]{.kicker}

<!--en:c3e0796f-->
- **Giảm nửa một batch bị giới hạn điều phối không tiết kiệm được gì:** Trên $1$ GPU, $b = 128$ mất thời gian gần như y hệt $h_{\textrm{step}}$ của $b = 256$.

<!--en:1405e196-->
- **Một luồng máy chủ điều khiển $k$ GPU:** Khi một vòng lặp Python duy nhất phát lệnh kernel cho GPU 0 rồi mới đến GPU 1, thời gian phát lệnh từ máy chủ tăng tỷ lệ theo $k \cdot h_{\textrm{step}}$.

<!--en:c67dc654-->
::: {.slide title="Dự đoán và đo mức chậm đi của LeNet trên hai GPU"}

<!--en:a1c34195-->
[Giải trình sự suy giảm tốc độ]{.kicker}

<!--en:f281d737-->
Thay $t_{\textrm{compute}}(B/k)$ bằng $\max(k\,h_{\textrm{step}},\, t_{\textrm{dev}}(B/k))$ giúp tính đủ cả phát lệnh máy chủ đơn luồng lẫn thời gian thực thi trên thiết bị:

<!--en:0fbb5176-->
Ở batch toàn cục $B = 256$, hai GPU chạy **chậm hơn gần $2\times$** so với một GPU – không phải vì trao đổi $247\text{ KB}$ gradient ($\sim 0.1\text{ ms}$), mà vì bộ phát lệnh đơn lẻ trên máy chủ mất $2h_{\textrm{step}}$ để giao việc cho hai card.

<!--en:35e03507-->
::: {.slide title="Quy ước mở rộng mạnh so với mở rộng yếu"}

<!--en:c8157c1f-->
[Các quy luật mở rộng]{.kicker}

<!--en:941bd99a-->
- **Mở rộng mạnh (cố định batch toàn cục $B$, $b = B/k$):** Bảo toàn nguyên vẹn thống kê gradient và nhắm tới cắt giảm thời gian thực mỗi bước đi $k\times$, nhưng làm co nhỏ phần tính toán mỗi GPU so với truyền thông khi $k$ tăng.

<!--en:4b5af0f2-->
- **Mở rộng yếu (cố định batch mỗi GPU $b$, $B = kb$):** Giữ nguyên khối lượng tính toán mỗi GPU để đạt thông lượng gấp $k\times$ ($\text{examples/s}$), chịu ràng buộc bởi kích thước batch tới hạn $b_{\textrm{noise}}$.

<!--en:4d0e9f05-->
::: {.slide title="Vượt ngưỡng mở rộng nhờ minibatch lớn hơn"}

<!--en:215ac1d4-->
[Khấu hao chi phí cố định]{.kicker}

<!--en:389de016-->
Tăng kích thước batch mỗi GPU $b$ từ $256 \to 4{,}096 \to 32{,}768$ đẩy thời gian thực thi thiết bị $t_{\textrm{dev}}(b)$ vượt qua cả $2h_{\textrm{step}}$ lẫn thời gian trao đổi gradient $\alpha + S\beta_{\textrm{link}}$:

<!--en:7d12281b-->
- **Ba chế độ rõ rệt:** Tại $b = 256$, $t_{\textrm{dev}} \ll h_{\textrm{step}}$ (không có lợi); tại $b = 4{,}096$, $t_{\textrm{dev}}$ bắt đầu vượt $h_{\textrm{step}}$; tại $b = 32{,}768$, tính toán trên thiết bị áp đảo cả phát lệnh máy chủ lẫn phép allreduce $247\text{ KB}$, đạt **tăng tốc mở rộng yếu $\sim 2\times$ ($1.97\text{--}1.98\times$)** trên hai GPU.

<!--en:692ecd07-->
::: {.slide title="Kiểm tra khái niệm: lưu lượng allreduce và tăng tốc đa GPU"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:e8e390cf-->
Hãy dùng mô hình chi phí đa GPU để trả lời hai câu hỏi mở rộng cụ thể sau:

<!--en:694faba1-->
1. Một mô hình GPT 1B tham số ($N = 10^9$, gradient `float32` cỡ $S = 4\text{ GB}$) huấn luyện trên $k = 8$ GPU. GPU bận nhất phải gửi bao nhiêu byte mỗi bước trong **allreduce hình sao** so với **allreduce dạng vòng**?

<!--en:3dda73ed-->
2. Giả sử một bước của GPT 1B xử lý tổng cộng $32{,}768$ token toàn cục ($6N\text{ FLOPs/token}$) với tốc độ thực đạt $35\text{ TFLOP/s}$ mỗi GPU ở `bfloat16`. Khi không chồng lấp truyền thông, hệ số tăng tốc mở rộng mạnh của $k = 2$ GPU so với $1$ GPU là bao nhiêu nếu băng thông bus liên GPU đạt (a) $10\text{ GB/s}$ so với (b) $2.5\text{ GB/s}$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:d54608a4-->
1. **Nút trung tâm hình sao gửi $(k-1)S = 7 \times 4 = \mathbf{28\text{ GB}}$** (và nhận $28\text{ GB}$). **Dạng vòng gửi $\frac{2(k-1)}{k}S = \frac{14}{8} \times 4 = \mathbf{7\text{ GB}}$ mỗi GPU** (giảm $4\times$ lưu lượng đỉnh trên một thiết bị, luôn $< 2S = 8\text{ GB}$).

<!--en:c882b4d1-->
2. **Thời gian tính toán 1 GPU:** $\frac{6 \times 10^9 \times 32{,}768}{3.5 \times 10^{13}} \approx \mathbf{5.6\text{ s}}$. **Thời gian tính toán 2 GPU:** $2.8\text{ s}$, cộng thêm $S\beta_{\textrm{link}}$ ($k=2$ gửi $\frac{2(1)}{2}S = 4\text{ GB}$):
   - **(a) Ở $10\text{ GB/s}$:** $t_{\textrm{comm}} = 0.4\text{ s} \implies t_{\textrm{step}}(2) = 3.2\text{ s} \implies \textrm{Speedup} = 5.6 / 3.2 = \mathbf{1.75\times}$.
   - **(b) Ở $2.5\text{ GB/s}$:** $t_{\textrm{comm}} = 1.6\text{ s} \implies t_{\textrm{step}}(2) = 4.4\text{ s} \implies \textrm{Speedup} = 5.6 / 4.4 = \mathbf{1.27\times}$.

<!--en:4e361800-->
::: {.slide title="Tóm tắt: phép toán tập thể, allreduce dạng vòng và mô hình chi phí"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:81b0acd6-->
| Khái niệm / cơ chế | Dạng toán học / quy tắc | Giá trị / hành vi | Vai trò trong huấn luyện đa GPU |

<!--en:64aa1861-->
| **Song song dữ liệu** | $\mathbf{g} = \frac{1}{k}\sum_{j=1}^k \mathbf{g}_j$ | Nhân bản trạng thái $16N$ trên $k$ GPU | Chia batch $B$ thành $k$ phân mảnh $B/k$; cộng gradient mỗi bước một lần |

<!--en:ecbfabea-->
| **Kiểm tra một bước** | $\|\Delta \boldsymbol{\theta}_{k=2} - \Delta \boldsymbol{\theta}_{k=1}\|_\infty$ | $\le 10^{-7}$ ở `fp32` thực | Bắt lỗi thiếu phép chia $1/k$ hoặc cắt lát phân mảnh sai |

<!--en:7db98ac0-->
| **Allreduce dạng vòng** | Reduce-scatter + all-gather | $\frac{2(k-1)}{k}S < 2S$ byte/GPU | Phân phối đều lưu lượng qua $k$ GPU trong $2(k-1)$ chặng |

<!--en:8814ff88-->
| **Mô hình chi phí bước** | $\max(kh_{\textrm{step}}, t_{\textrm{dev}}) + c\alpha + \frac{2(k-1)}{k}S\beta_{\textrm{link}}$ | $\beta_{\textrm{link}} = 1 / \textrm{bus BW}$ | Dự đoán khi nào thêm GPU giúp tăng tốc hay làm chậm bước tính |

<!--en:c4cdbb08-->
| **Gộp gradient** | Nối $c$ tensor $\to 1$ bộ đệm | Tiết kiệm độ trễ $(c - 1)\alpha$ | Xóa bỏ chi phí khởi động trên từng tensor cho gradient nhỏ |

<!--en:934a4b19-->
| **Mạnh so với yếu** | Cố định $B$ so với cố định $b = B/k$ | Tăng tốc $t(1)/t(k)$ so với $k t(1)/t(k)$ | Phân biệt rút ngắn từng bước đơn với nâng tổng thông lượng |
