<!--en:7902ddfd-->
# Đọc thêm

<!--en:7ca3a29b-->
Các mục trước đã phát triển một thiết kế tiêu biểu cho từng thành phần của tầng: tra cứu softmax (:numref:`sec_queries-keys-values`), chấm điểm tích vô hướng có chuẩn hóa tỷ lệ và che mặt nạ (:numref:`sec_attention-scoring-functions`), tự chú ý đa đầu và truy vấn theo nhóm (:numref:`sec_multihead-attention`), mã hóa vị trí (:numref:`sec_positional-information`), softmax trực tuyến chia ô (:numref:`sec_attention-at-scale`), chú ý cửa sổ trượt và chú ý tuyến tính (:numref:`sec_windowed-linear-attention`), cùng các mạch cơ giới (:numref:`sec_what-attention-computes`). Mục này điểm qua các biến thể liên quan mật thiết, những cải tiến kiến trúc trong các mô hình trọng số mở hiện đại và các tài liệu nghiên cứu gốc.

<!--en:f9243964-->
## Phép tra cứu và chuẩn hóa

<!--en:eacf96f0-->
### Chú ý như bộ nhớ liên kết

<!--en:7ac2ec98-->
:citet:`Ramsauer.Schafl.Lehner.ea.2021` kết nối cơ chế chú ý softmax với các bộ nhớ liên kết cổ điển bằng cách chỉ ra rằng một bước chú ý softmax tương ứng với một bước cập nhật đơn lẻ của *mạng Hopfield hiện đại* (modern Hopfield network) liên tục có các mẫu lưu trữ chính là các hàng khóa/giá trị. Nhiệt độ nghịch đảo ($1/\sigma^2$ trong hồi quy hạt nhân, $1/\sqrt{d}$ trong chú ý tích vô hướng) quyết định việc các điểm bất động là từng mẫu lưu trữ riêng lẻ (nhiệt độ nghịch đảo cao) hay các trung bình siêu bền trên nhiều mẫu (nhiệt độ nghịch đảo thấp). Qua lăng kính này, họ nhận thấy các tầng đầu trong những bộ mã hóa tiền huấn luyện như BERT chủ yếu vận hành ở chế độ lấy trung bình diện rộng, trong khi các tầng sâu hơn vận hành ở chế độ truy xuất sắc nhọn. Bề rộng băng thông hạt nhân thích nghi :cite:`Silverman86` tương ứng với nhiệt độ softmax phụ thuộc vào truy vấn hoặc đầu chú ý.

<!--en:43012c03-->
### Căn chỉnh đơn điệu

<!--en:f1a68df5-->
Một năm trước khi :citet:`Bahdanau.Cho.Bengio.2014` giới thiệu phép căn chỉnh dựa trên nội dung không ràng buộc cho dịch máy, :citet:`Graves.2013` đã đề xuất một cơ chế chú ý dựa trên vị trí *đơn điệu* khả vi cho bài toán tổng hợp chữ viết tay, tham số hóa một hỗn hợp các cửa sổ Gauss có vị trí trung bình tiến lên đơn điệu theo từng nét bút; đây là một thiên kiến quy nạp phù hợp với tiếng nói và chữ viết tay (:cite:`rabiner1993fundamentals`) nhưng quá hạn chế đối với các phép đảo trật tự từ trong dịch thuật (:numref:`subsec_learned-alignment`).

<!--en:eeca9527-->
### Trọng số không nhất thiết có tổng bằng một

<!--en:2a2284eb-->
Vì tổng một hàng softmax buộc phải bằng một, một truy vấn không có khóa liên quan nào thường dồn khối lượng xác suất của nó vào token đầu tiên, tức *điểm hút chú ý* ở :numref:`subsec_cross-attention-alignment` và :numref:`sec_what-attention-computes` (xem thêm :numref:`subsec_kv-cache-sinks`). :citet:`Sun.Chen.Kolter.ea.2024` liên hệ các điểm hút chú ý với những giá trị kích hoạt ngoại lai khổng lồ trong luồng phần dư đóng vai trò như các hệ số điều chỉnh ngầm, trong khi :citet:`Barbero.Arroyo.Gu.ea.2025` lập luận rằng các điểm hút giúp ngăn chặn sụp đổ biểu diễn trong các mô hình Transformer sâu có ngữ cảnh dài bằng cách cung cấp một đích rỗng không gây tác động (no-op).

<!--en:ce9a76df-->
Nhiều thiết kế gần đây nới lỏng ràng buộc tổng bằng đơn vị để các đầu chú ý có thể nghỉ mà không cần một token đầu vào làm điểm hút:

<!--en:09c2859d-->
* **Chú ý sigmoid** :cite:`Ramapuram.Danieli.Dhekane.ea.2025` thay thế hàm softmax theo hàng bằng hàm sigmoid logistic theo từng phần tử được dịch đi $-\log n$, khởi tạo các trọng số ở gần $1/(n + 1)$.

<!--en:749a28e7-->
* **Chú ý có cổng** :cite:`Qiu.Wang.Zheng.ea.2025`, được sử dụng trong Qwen3-Next :cite:`Qwen.Team.2025`, nhân đầu ra softmax của mỗi đầu chú ý với một cổng sigmoid phụ thuộc đầu vào.

<!--en:20df9920-->
* **Logit điểm hút học được**, được dùng trong `gpt-oss` :cite:`OpenAI.2025`, nối thêm một điểm số khóa ảo khả huấn vào mẫu số của hàm softmax mà không gắn với vector giá trị nào.

<!--en:8a6f1e90-->
* **Chú ý vi sai** :cite:`Ye.Dong.Xia.ea.2025` lấy hiệu của hai phân phối softmax trên mỗi đầu chú ý nhằm triệt tiêu phần trọng số nền chế độ chung trên các khóa không liên quan.

<!--en:c599fa90-->
## Tự chú ý và các đầu chú ý

<!--en:56792267-->
### Nguồn gốc và sự dư thừa đầu chú ý

<!--en:98988fa9-->
Cơ chế tự chú ý phát triển từ các mô hình hồi tiếp *nội chú ý* (intra-attention) :cite:`Cheng.Dong.Lapata.2016`, cơ chế chú ý phân rã không dùng hồi tiếp cho bài toán suy luận ngôn ngữ tự nhiên :cite:`Parikh.Tackstrom.Das.ea.2016`, và các biểu diễn embedding câu đa hàng có phạt đa dạng hóa :cite:`Lin.Feng.Santos.ea.2017`, trước khi :citet:`Vaswani.Shazeer.Parmar.ea.2017` hợp nhất tự chú ý đa đầu có phép chiếu trong kiến trúc Transformer.

<!--en:c8e64bf8-->
Mặc dù việc dùng nhiều đầu chú ý là thiết yếu để vượt qua nút thắt cổ chai một hỗn hợp đơn lẻ (:numref:`subsec_one-mixture-bottleneck`), các mô hình đã huấn luyện thường bộc lộ mức độ dư thừa đầu chú ý đáng kể khi suy luận: :citet:`Michel.Levy.Neubig.2019` và :citet:`Voita.Talbot.Moiseev.ea.2019` chỉ ra rằng một tỷ lệ lớn các đầu chú ý trong BERT và các mô hình dịch máy nơ-ron có thể bị tỉa bỏ hậu huấn luyện mà độ suy giảm chất lượng là rất nhỏ, chỉ để lại một nhóm cốt lõi gồm các đầu vị trí, cú pháp và từ hiếm. Trong các kiến trúc hiện đại, hiệu quả tham số và bộ nhớ đệm được đảm bảo ngay từ trước khi huấn luyện thông qua chú ý truy vấn theo nhóm (:numref:`subsec_kv-head-sharing`, :numref:`sec_kv-cache-reduction`).

<!--en:d5ac1b26-->
## Vị trí

<!--en:1d6cd3d9-->
### Vị trí tương đối học được

<!--en:b7c78f35-->
Trước RoPE, độ lệch vị trí tương đối được đưa vào thông qua các vector embedding khóa khả huấn theo từng độ lệch :cite:`shaw2018self`, các logit tương đối đánh chỉ số xiên trong Music Transformer :cite:`huang2018music`, hoặc các độ lệch vô hướng chia thùng khoảng cách theo thang logarit trong T5 :cite:`raffel2020exploring`. ALiBi thay các thùng học được bằng những hệ số góc tuyến tính cố định, còn RoPE đạt được sự phụ thuộc điểm số thuần túy vào độ lệch vị trí thông qua các phép quay tọa độ không tốn tham số.

<!--en:fe39c899-->
### RoPE trong các mô hình đã huấn luyện

<!--en:ac7d606f-->
Các mô hình trọng số mở đã liên tục nâng tần số cơ sở $b$ của RoPE để hỗ trợ ngữ cảnh dài hơn: từ $b = 10^4$ trong Llama 2 lên $5 \times 10^5$ trong Llama 2 Long :cite:`Xiong.Liu.Molybog.ea.2024` và Llama 3 :cite:`Grattafiori.Dubey.Jauhri.ea.2024`, rồi đến $10^6$ trong các tầng toàn cục của Gemma 3 :cite:`Gemma.Team.2025`. Việc tăng $b$ chuyển nhiều cặp tọa độ hơn sang chế độ quay chậm có bước sóng vượt quá cửa sổ huấn luyện (:numref:`subsec_pos-context-extension`). :citet:`Barbero.Vitvitskyi.Perivolaropoulos.ea.2025` chỉ ra rằng các mô hình đã huấn luyện sử dụng những cặp RoPE tần số cao cho các đầu chú ý vị trí (chẳng hạn như các đầu chú ý tới token liền trước) và dùng các cặp tần số thấp như những kênh ngữ nghĩa gần như bất biến với vị trí; quan sát này thúc đẩy *p-RoPE*, phương pháp xóa hẳn các tần số thấp nhất về số không để các kênh ngữ nghĩa không bị trôi ở khoảng cách cực xa. Đối với bài toán mở rộng ngữ cảnh hậu huấn luyện vượt ra ngoài YaRN :cite:`Peng.Quesnelle.Fan.ea.2024`, *LongRoPE* :cite:`Ding.Zhang.Zhang.ea.2024` sử dụng tìm kiếm tiến hóa trên các hệ số co giãn theo từng chiều để mở rộng cửa sổ ngữ cảnh lên tới 2M token.

<!--en:7bbb09f7-->
### Khái quát hóa độ dài và khai thác ngữ cảnh dài

<!--en:ad37b40d-->
:citet:`Chi.Fan.Rudnicky.ea.2023` phân tích vùng tiếp nhận hiệu dụng của ALiBi, củng cố kết quả của ta trong :numref:`subsec_pos-experiment` rằng đường ngoại suy perplexity phẳng phản ánh hiệu ứng cửa sổ cục bộ chứ không phải khả năng truy xuất tầm xa. Đối với các mô hình nhân quả không dùng mã hóa vị trí (NoPE, :cite:`Haviv.Ram.Press.ea.2022`), :citet:`Wang.Ji.Wu.ea.2024` chứng minh rằng entropy chú ý tăng theo độ dài chuỗi và có thể được bù lại bằng cách co giãn nhiệt độ theo từng đầu chú ý; cơ chế này được áp dụng ở giai đoạn suy luận trong các tầng toàn cục dùng NoPE của Llama 4 :cite:`Meta.2025`. Cuối cùng, perplexity tổng hợp thấp trên các văn bản dài không đảm bảo khả năng truy xuất hiệu quả trên toàn bộ cửa sổ: :citet:`Liu.Lin.Hewitt.ea.2024` chứng minh hiện tượng *"lạc ở khoảng giữa"* (lost in the middle), trong đó độ chính xác sụt giảm đáng kể khi thông tin liên quan nằm ở giữa ngữ cảnh dài thay vì nằm gần đầu hoặc cuối văn bản[ (xem :numref:`sec_lm_long_context`)]{.content-visible when-profile="staging"}.

<!--en:a4651e26-->
## Chi phí tính toán

<!--en:b1ef82f1-->
### Phép xấp xỉ độ phức tạp tuyến tính đời đầu

<!--en:8871cfcf-->
Trước FlashAttention, nhiều kiến trúc đã xấp xỉ ma trận chú ý kích thước $n \times n$: *Performer* :cite:`Choromanski.Likhosherstov.Dohan.ea.2021` dùng các đặc trưng ngẫu nhiên trực giao dương để xấp xỉ hạt nhân hàm mũ; *Linformer* :cite:`Wang.Li.Khabsa.ea.2020` áp dụng các phép chiếu chuỗi hạng thấp; *Reformer* :cite:`Kitaev.Kaiser.Levskaya.2020` sử dụng băm nhạy cục bộ; còn *Longformer* :cite:`beltagy2020longformer` và *Sparse Transformer* :cite:`child2019generating` kết hợp các cửa sổ cục bộ với các token có sải bước hoặc token toàn cục (được tổng quan bởi :citet:`Tay.Dehghani.Bahri.ea.2020`).

<!--en:d25e4a5d-->
### Cửa sổ cục bộ và tính thưa thích nghi theo nội dung trong các mô hình phát hành

<!--en:b8f5bee0-->
Trong khi Mistral 7B :cite:`Jiang.Sablayrolles.Mensch.ea.2023` áp dụng cửa sổ trượt ở mọi tầng (sau đó được lược bỏ trong :cite:`Mistral.AI.2023`), các kiến trúc kế tiếp đan xen các tầng cửa sổ cục bộ với các tầng toàn cục định kỳ: tỷ lệ 1:1 trong Gemma 2 :cite:`Gemma.Team.2024`, 5:1 trong Gemma 3 ($w = 1{,}024$, :cite:`Gemma.Team.2025`), 1:1 với $w = 128$ trong `gpt-oss` :cite:`OpenAI.2025`, và các tầng cục bộ chia khối đi kèm các tầng toàn cục NoPE trong Llama 4 :cite:`Meta.2025`.

<!--en:baf89503-->
Vượt ra ngoài các cửa sổ vị trí cố định, *chú ý thưa dựa trên nội dung* (content-based sparse attention) căn chỉnh theo phần cứng đã xuất hiện cho cả huấn luyện lẫn giải mã ngữ cảnh dài[\ (:numref:`sec_lm_sparse_attention`)]{.content-visible when-profile="staging"}, bao gồm *Native Sparse Attention* (NSA, :cite:`Yuan.Gao.Dai.ea.2025`), *Mixture of Block Attention* (MoBA, :cite:`Lu.Jiang.Liu.ea.2025`) và *DeepSeek Sparse Attention* :cite:`Liu.Mei.Lin.ea.2025`.

<!--en:97c18b6a-->
### FlashAttention-2, FlashAttention-3 và FlexAttention

<!--en:ab2274d2-->
Tiếp nối FlashAttention :cite:`Dao.Fu.Ermon.ea.2022`, *FlashAttention-2* :cite:`Dao.2024` song song hóa dọc theo chiều chuỗi truy vấn và trì hoãn bước chuẩn hóa cho tới cuối vòng lặp khóa. Trên các GPU kiến trúc Hopper, *FlashAttention-3* :cite:`Shah.Bikshandi.Zhang.ea.2024` gối chồng các phép nhân ma trận Tensor Core bất đồng bộ với phép tính hàm mũ softmax chuyên biệt hóa theo warp, đồng thời hỗ trợ FP8 thông qua các phép tiền quay trực giao phi kết hợp. *FlexAttention* :cite:`Dong.Feng.Guessous.ea.2025` biên dịch các bao đóng biến đổi điểm số tùy ý cùng các mặt nạ theo khối thành những nhân Triton hợp nhất, trong khi các nhân giải mã bộ nhớ đệm KV song song[\ (:numref:`sec_lm_decode_kernels`)]{.content-visible when-profile="staging"} chia tách trục khóa và gộp các trạng thái thành phần $(m_B, s_B, \mathbf{o}_B)$ bằng softmax trực tuyến.

<!--en:9352878e-->
### Cơ chế hồi tiếp có cổng và kiến trúc lai

<!--en:aa39988b-->
Các hậu duệ hiện đại của chú ý tuyến tính giải quyết giới hạn dung lượng bộ nhớ thông qua hai nâng cấp được trình bày trong :numref:`chap_modern_rnn`: (1) các cổng quên phụ thuộc dữ liệu (*Gated Linear Attention*, :cite:`Yang.Wang.Shen.ea.2024`, :numref:`sec_matrix-state`) và (2) quy tắc cập nhật delta tự sửa lỗi (*DeltaNet*, :cite:`Schlag.Irie.Schmidhuber.2021,Yang.Wang.Zhang.ea.2024`, cùng *Gated DeltaNet*, :cite:`Yang.Kautz.Hatamizadeh.2024`, :numref:`sec_deltanet`). Các kiến trúc triển khai thực tế kết hợp những tầng hồi tiếp này với các tầng chú ý softmax đầy đủ định kỳ (thường là 1 trong 4 đến 1 trong 8 tầng) nhằm bảo toàn khả năng hồi tưởng liên kết chính xác :cite:`Qwen.Team.2025,Kimi.Team.2025b,MiniMax.2025` (:numref:`sec_hybrids`).

<!--en:8aefd574-->
## Mạch chú ý trong mô hình lớn

<!--en:8e9f08c5-->
### Vá kích hoạt, chồng chập và giải thích mô hình

<!--en:cc29e811-->
Để tiến xa hơn phép cắt bỏ về số không hoặc về trung bình (:numref:`subsec_head-ablation`), kỹ thuật *vá kích hoạt* (activation patching) thay thế các giá trị kích hoạt từ một lượt chạy sạch sang một lượt chạy bị nhiễu nhằm cô lập các đường truyền nhân quả :cite:`Meng.Bau.Andonian.ea.2022,Wang.Variengien.Conmy.ea.2023`, được tự động hóa thông qua ACDC :cite:`Conmy.MavorParker.Lynch.ea.2023` hoặc kỹ thuật *vá quy kết* (attribution patching) bậc nhất :cite:`Nanda.2023,Kramar.Lieberum.Shah.ea.2024,Zhang.Nanda.2024,Heimersheim.Nanda.2024`. Khi số lượng đặc trưng vượt quá số chiều của luồng phần dư – tức hiện tượng *chồng chập* (superposition) :cite:`Elhage.Hume.Olsson.ea.2022` – *các bộ tự mã hóa thưa* (sparse autoencoders) cùng đồ thị quy kết giúp tách gỡ các hướng đa nghĩa thành những đặc trưng đơn nghĩa [(:numref:`sec_lm_interpretability`)]{.content-visible when-profile="staging"} :cite:`Bricken.Templeton.Batson.ea.2023,Cunningham.Ewart.Riggs.ea.2024,Ameisen.Lindsey.Pearce.ea.2025`. Những công cụ can thiệp này cũng giải quyết cuộc tranh luận kinh điển giữa :citet:`Jain.Wallace.2019` và :citet:`Wiegreffe.Pinter.2019` về việc liệu các trọng số chú ý có cấu thành lời giải thích trung thực cho mô hình hay không.

<!--en:04fc81e2-->
### Học trong ngữ cảnh như một thuật toán

<!--en:6777c59d-->
Bên cạnh cơ chế sao chép của đầu quy nạp :cite:`Olsson.Elhage.Nanda.ea.2022`, các mô hình Transformer được huấn luyện trên các họ bài toán hồi quy trong ngữ cảnh có thể thực thi trực tiếp thuật toán hạ gradient, hồi quy ridge và bộ giải bình phương tối thiểu ngay trong lượt truyền xuôi của chúng :cite:`Garg.Tsipras.Liang.ea.2022,Oswald.Niklasson.Randazzo.ea.2023,Akyurek.Schuurmans.Andreas.ea.2023`, mặc dù mức độ mà quá trình tiền huấn luyện văn bản tổng quát tạo ra phép hạ gradient ngầm vẫn còn đang được tranh luận :cite:`Shen.Mishra.Khashabi.2024`.

<!--en:60b0333c-->
## Tài nguyên tham khảo khuyên dùng

<!--en:e8dd6d7a-->
* **Giới thiệu trực quan:** 3Blue1Brown, [*Attention in Transformers, Step-by-Step*](https://www.3blue1brown.com/lessons/attention) (2024); Jay Alammar, [*The Illustrated Transformer*](https://jalammar.github.io/illustrated-transformer/) (2018); Peter Bloem, [*Transformers from Scratch*](https://peterbloem.nl/blog/transformers) (2019); Lilian Weng, [*The Transformer Family Version 2.0*](https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/) (2023).

<!--en:429e8694-->
* **Chuyên khảo nền tảng và mạch cơ giới:** Elhage và cộng sự, [*A Mathematical Framework for Transformer Circuits*](https://transformer-circuits.pub/2021/framework/index.html) (2021); Olsson và cộng sự, [*In-Context Learning and Induction Heads*](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) (2022); Weiss, Goldberg và Yahav, [*Thinking Like Transformers*](https://arxiv.org/abs/2106.06981) (2021) cùng bộ bài tập đồng hành [*Transformer Puzzles*](https://github.com/srush/Transformer-Puzzles) của Sasha Rush.

<!--en:8beae255-->
[Thảo luận](https://d2l.discourse.group/t/36852)
