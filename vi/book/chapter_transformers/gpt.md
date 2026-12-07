<!--en:e6e75e3c-->
# Mô hình ngôn ngữ chỉ dùng bộ giải mã (GPT)

<!--en:944e72b3-->
Một khối `TransformerBlock` đơn lẻ (:numref:`sec_transformer-block`) ánh xạ một chuỗi biểu diễn token $d$ chiều sang một chuỗi có cùng kích thước $(B, T, d)$. Để biến chồng các khối Transformer nhân quả thành mô hình tự hồi quy **Generative Pre-trained Transformer (GPT)** :cite:`Radford.Narasimhan.Salimans.ea.2018,Radford.Wu.Child.ea.2019,brown2020language`, ta kẹp $L$ khối vào giữa hai tầng biên (:numref:`fig_gpt-stack`):

<!--en:262e4135-->
1. **Embedding đầu vào:** Bảng embedding token $\mathbf{E} \in \mathbb{R}^{V \times d}$ ánh xạ các chỉ số token rời rạc $x_1, \dots, x_T \in \{0, \dots, V-1\}$ sang các vector trong $\mathbb{R}^d$ (tùy chọn cộng thêm embedding vị trí tuyệt đối học được $\mathbf{P} \in \mathbb{R}^{T_{\max} \times d}$ khi không dùng embedding vị trí quay bên trong cơ chế chú ý).

<!--en:d5a9b5f5-->
2. **Chuẩn hóa cuối và tầng đầu ra mô hình hóa ngôn ngữ:** Sau $L$ tầng `TransformerBlock` nhân quả, một tầng chuẩn hóa cuối giúp ổn định luồng phần dư $\mathbf{H}^{(L)}$ rồi một tầng đầu ra tuyến tính chiếu từng vị trí $t$ sang các logit dự đoán token kế tiếp $\mathbf{Z} = \textrm{Norm}(\mathbf{H}^{(L)})\mathbf{E}^\top \in \mathbb{R}^{B \times T \times V}$, **gắn kết** trọng số phép chiếu đầu ra với chính bảng embedding đầu vào $\mathbf{E}$ :cite:`Press.Wolf.2017,Inan.Khosravi.Socher.2017`.

<!--en:81ff1f71-->
## Từ các khối rời tới mô hình ngôn ngữ

<!--en:fd61d568-->
![Một mạng GPT nhìn từ dưới lên trên. Bảng $\mathbf{E}$ nhúng các chỉ số token vào luồng phần dư; $L$ tầng `TransformerBlock` nhân quả lần lượt đọc từ luồng và ghi trả lại vào luồng; một phép chuẩn hóa cuối cùng với bảng chuyển vị $\mathbf{E}^\top$ biến vector ở mỗi vị trí thành các logit trên toàn bộ từ vựng. Cấu hình hiện đại minh họa ở đây quay truy vấn và khóa bên trong từng tầng chú ý thông qua RoPE; còn GPT-2 cộng các vector vị trí học được một lần duy nhất ở đáy mạng.](../img/mdl-transformers-gpt-stack.svg)

<!--en:b237ddab-->
Bên trong mỗi khối, `CausalAttention` gộp chung các phép chiếu truy vấn, khóa và giá trị, hỗ trợ **chú ý truy vấn theo nhóm** (`num_kv_heads` $\le$ `num_heads`, :numref:`sec_multihead-attention`), tùy chọn quay truy vấn và khóa qua **RoPE** (`rope=True`, :numref:`sec_positional-information`), đồng thời áp mặt nạ nhân quả để vị trí $t$ chỉ chú ý tới các vị trí $s \le t$:

<!--en:e7d6e73a-->
Lớp `GPT` của chúng ta xếp chồng `num_blks` mô-đun `TransformerBlock` tùy biến được cấu hình (mặc định dùng `norm='rms'`, `act='swiglu'`, `pos='rope'`, `pre_norm=True`, đồng thời hỗ trợ đầy đủ cấu hình GPT-2 gồm `norm='layer'`, `act='gelu'`, `pos='learned'`, `bias=True`) và gắn kết phép chiếu đầu ra với bảng embedding token `token_emb`:

<!--en:84d78175-->
Theo đúng thiết kế của GPT-2 :cite:`Radford.Wu.Child.ea.2019` và phân tích ở :numref:`subsec_signal-propagation`, `init_weights` rút trọng số tuyến tính và embedding từ phân phối $\mathcal{N}(0, 0.02^2)$, riêng hai phép chiếu đầu ra ghi vào luồng phần dư của mỗi khối (`attention.W_o` và `ffn.W_2`) được co giãn thêm theo hệ số $1 / \sqrt{2L}$:

<!--en:fb50dd93-->
## Huấn luyện GPT cấp độ byte trên WikiText-103

<!--en:9cc86c11-->
Để giữ các thí nghiệm xây dựng từ đầu hoàn toàn khép kín và không bị ảnh hưởng bởi đặc thù của bộ tách token, ta huấn luyện trực tiếp trên các byte UTF-8 thô ($V = 256$) từ **WikiText-103** :cite:`Merity.Xiong.Bradbury.ea.2016` bằng các minibatch gồm $B = 64$ cửa sổ có độ dài $T = 128$ byte ($8{,}192$ token mỗi bước):

<!--en:814b7e8f-->
Ta cũng định nghĩa hàm khởi tạo tiện lợi `gpt(...)` để dựng nhanh một mô hình `GPT` mới khởi tạo sẵn sàng đưa vào huấn luyện:

<!--en:866ed5c7-->
`gpt` chuyển mô hình lên GPU, biên dịch bằng `torch.compile` và cho phép các phép nhân ma trận fp32 tận dụng nhân tensor tf32.

<!--en:5817e1c3-->
`gpt` rút bộ trọng số ngẫu nhiên mới từ `d2l.get_key()` cho mỗi mô hình.

<!--en:733fa8be-->
### Hàm mục tiêu tự hồi quy

<!--en:95a106fa-->
Cho cửa sổ đầu vào $\mathbf{x} = (x_1, \dots, x_T)$ và cửa sổ mục tiêu dịch phải $\mathbf{y} = (x_2, \dots, x_{T+1})$, mặt nạ nhân quả bảo đảm hàng thứ $t$ của ma trận logit đầu ra $\mathbf{z}_t \in \mathbb{R}^V$ chỉ phụ thuộc vào $(x_1, \dots, x_t)$. Quá trình huấn luyện cực tiểu hóa mất mát entropy chéo (cross-entropy) trung bình trên toàn bộ $T$ vị trí một cách song song:

<!--en:c6c365dc-->
Tại thời điểm khởi tạo khi chưa học gì, mô hình gán xác suất xấp xỉ đều $1/V$ cho mọi byte, nên mất mát entropy chéo ban đầu nằm sát mức $\ln V = \ln 256 \approx 5.55$ nat/byte. Trước tiên, ta kiểm tra một cặp cửa sổ đầu vào–mục tiêu dịch chuyển `(X[0], Y[0])` đặt cạnh một mặt nạ nhân quả tam giác dưới kích thước $5 \times 5$:

<!--en:9498ccb7-->
Đánh giá mô hình `GPT` 6 khối mới khởi tạo ($\approx 4.79\textrm{M}$ tham số) trên một minibatch kiểm định xác nhận rằng mất mát entropy chéo khi chưa huấn luyện của nó nằm sát $\ln 256 \approx 5.55$ nat/byte:

<!--en:ce741cf0-->
### Công thức huấn luyện (`LMOptimizer`)

<!--en:e2373fd9-->
Tiền huấn luyện LLM hiện đại kết hợp **AdamW** (:numref:`sec_adam`, mặc định dùng tham số quán tính chuẩn $\beta_1 = 0.9, \beta_2 = 0.999$, hoặc $\beta_2 = 0.95$ khi chạy batch lớn) với **suy giảm trọng số có chọn lọc** (chỉ áp dụng suy giảm trọng số $\lambda = 0.1$ lên các ma trận chiếu tuyến tính 2 chiều trong khi miễn trừ cho bảng embedding, hệ số điều chỉnh và tham số tỷ lệ 1 chiều của tầng chuẩn hóa), **khởi động tốc độ học tăng tuyến tính tiếp nối bởi suy giảm cosin** (:numref:`sec_scheduler`), cùng **gọt chuẩn gradient toàn cục** ($\|\nabla \mathcal{L}\|_2 \le 1.0$):

<!--en:eaaa29d2-->
Huấn luyện mạng `GPT` cấp độ byte 6 khối ($d = 256, H = 8, L = 6$, $\approx 4.8\textrm{M}$ tham số) trong 1000 bước ($\approx 8.2\textrm{M}$ byte) kéo mất mát entropy chéo kiểm định xuống thấp hơn xa cả entropy unigram thực nghiệm ($3.17$ nat/byte) lẫn entropy bigram thực nghiệm ($2.45$ nat/byte) của văn bản Wikipedia tiếng Anh:

<!--en:43e6d2c9-->
Để tiện đối chiếu, ta tính trực tiếp entropy byte unigram và bigram thực nghiệm từ $10\textrm{M}$ byte đầu tiên của kho ngữ liệu huấn luyện nhằm kiểm chứng xem mạng Transformer 6 khối đã tiến xa hơn thống kê ký tự cục bộ đến mức nào:

<!--en:37066329-->
## So sánh có đối chứng

<!--en:4f14bb99-->
### Độ phân tán giữa các lần chạy và hàm kích hoạt FFN (`SwiGLU` so với `GELU`)

<!--en:f68c6a84-->
Để tách bạch cải tiến kiến trúc thực sự khỏi nhiễu hạt giống ngẫu nhiên, ta huấn luyện ba hạt giống độc lập của mô hình `SwiGLU` mặc định và ba hạt giống của mô hình `GELU` có cùng số lượng tham số (`act='gelu'`):

<!--en:34a102dc-->
Độ biến thiên giữa các lần chạy qua những hạt giống ngẫu nhiên chỉ vào khoảng $\sim 0.01$ nat/byte, trong khi `SwiGLU` vượt trội nhất quán so với `GELU` ở cùng ngân sách tham số và FLOP tới $\sim 0.06$ nat/byte.

<!--en:1f5e6636-->
Với `train_lm`, ta cũng có thể kiểm nghiệm lựa chọn thiết kế còn lại của :numref:`sec_transformer-block` là vị trí đặt phép chuẩn hóa. Ngay lúc khởi tạo, :numref:`subsec_signal-propagation` cho thấy chuẩn hóa sau (post-norm) không gặp vấn đề gì ở thang trọng số $0.02$ mà `init_weights` sử dụng: các token vẫn tách biệt nhau và gradient truy vấn vẫn sống sót. Tuy nhiên liệu chuẩn hóa sau có *huấn luyện* tốt tương đương hay không lại là một câu hỏi riêng. Ta huấn luyện cùng mô hình đó nhưng dùng các khối chuẩn hóa sau (`pre_norm=False`) ba lần: với 500 bước khởi động, với 100 bước như lần chạy chính, và không có bước khởi động nào. Tốc độ học đỉnh ở cả ba lần chạy đều giữ nguyên bằng lần chạy chính:

<!--en:538ce59d-->
Câu trả lời phụ thuộc vào giai đoạn khởi động tốc độ học. Với 100 bước khởi động vốn đủ đưa mô hình chuẩn hóa trước đạt khoảng $1.34$ nat trên mỗi byte, mô hình chuẩn hóa sau lại kết thúc ở mức $3.17$, và lần chạy không khởi động cũng dừng đúng ở mức đó. Ta đã gặp con số này ở ngay phía trên: đó chính là entropy unigram vừa tính, nghĩa là hai mô hình này mới chỉ học được tần suất xuất hiện của từng byte riêng lẻ chứ không học được bất cứ điều gì về các byte đứng trước nó. Nguyên nhân là các bước cập nhật đầu tiên quá lớn. Khi tốc độ học vọt nhanh lên đỉnh chỉ sau vài bước, đầu ra của các tầng con chú ý và FFN phình to vượt xa luồng phần dư đã chuẩn hóa mà chúng cộng vào. Sau khi đi qua các phép chuẩn hóa kế tiếp, mọi token rốt cuộc đều kết thúc với gần như cùng một vector cuối giống hệt nhau, mà từ cùng một vector ở mọi vị trí thì mô hình chỉ còn có thể dự đoán tần suất xuất hiện tĩnh của từng byte. Các gradient lẽ ra có thể kéo các token tách xa nhau trở lại thì lại co nhỏ theo chính độ phân tán giữa các token (:numref:`subsec_signal-propagation`), khiến quá trình huấn luyện không bao giờ tự phục hồi được.

<!--en:eae6523d-->
Khi tăng lên 500 bước khởi động, đầu ra của các tầng con giữ được độ lớn nhỏ hơn luồng chính, và mô hình chuẩn hóa sau huấn luyện xuống được khoảng $1.38$ nat trên mỗi byte, chỉ kém mô hình chuẩn hóa trước một chút. Như vậy, độ dài khởi động đủ dùng cho chuẩn hóa trước lại là chưa đủ đối với chuẩn hóa sau. Ranh giới chính xác nằm ở đâu thì không thể chỉ định cứng: nó không sắc nét, và ở những độ dài khởi động trung gian có lần chạy hội tụ được nhưng có lần chạy lại sụp đổ. Đây chính là hiện tượng mà :citet:`xiong2020layer` đã ghi nhận trên kiến trúc Transformer nguyên bản: chuẩn hóa sau đòi hỏi giai đoạn khởi động dài, trong khi chuẩn hóa trước huấn luyện ổn định ngay cả khi không cần khởi động và hội tụ nhanh hơn.

<!--en:64302a93-->
### Đối chiếu với mô hình hồi tiếp cơ sở cùng số tham số

<!--en:b3e05a88-->
Mạng `GPT` 6 khối của chúng ta so tài ra sao trước mô hình ngôn ngữ hồi tiếp (`d2l.RNNLM`, :numref:`sec_rnn-scratch`) khi được cấp **cùng số lượng tham số** ($d_{\textrm{rnn}} = 1920$, $\approx 4.7\textrm{M}$ tham số) và cùng số bước huấn luyện? Ta quét tốc độ học của RNN qua tập $\{10^{-3}, 2\times 10^{-3}, 4\times 10^{-3}\}$ và so sánh mất mát kiểm định theo hàm của vị trí trong cửa sổ $t \in \{0, \dots, 127\}$ (`loss_by_position`):

<!--en:ce65c29b-->
Bây giờ ta huấn luyện hai hạt giống `RNNLM` tại mỗi tốc độ học đỉnh ứng viên $\{10^{-3}, 2\times 10^{-3}, 4\times 10^{-3}\}$ rồi đối chiếu lần chạy hồi tiếp tốt nhất với `GPT` tại các vị trí cửa sổ $t \in \{0, 1, 4, 16, 64, 127\}$:

<!--en:ff339a19-->
Tại vị trí $t = 0$ (nơi chỉ có duy nhất một byte ngữ cảnh), `GPT` và `RNNLM` xuất phát với mức mất mát gần như bằng nhau. Khi ngữ cảnh tiền tố dài dần lên ($t \to 127$), mất mát kiểm định của Transformer hạ xuống dốc hơn hẳn so với RNN bởi cơ chế tự chú ý đọc trực tiếp bất kỳ byte nào trước đó chỉ trong $O(1)$ chặng thay vì phải nén lịch sử đi qua $t$ bước hồi tiếp tuần tự.

<!--en:dd17b6a9-->
## Lấy mẫu từ mô hình

<!--en:0adf0f45-->
Quá trình sinh tự hồi quy (`GPT.generate`) nối thêm từng token một vào chuỗi: ở mỗi bước nó đưa tiền tố hiện tại đi qua mô hình, chia vector logit ở vị trí cuối cùng $\mathbf{z}_t$ cho **nhiệt độ** $\tau > 0$, tùy chọn che toàn bộ các logit ngoại trừ **top-$k$** giá trị cao nhất về $-\infty$ :cite:`Fan.Lewis.Dauphin.2018`, rồi lấy mẫu token kế tiếp từ phân phối $\textrm{softmax}(\mathbf{z}_t / \tau)$ (giải mã tham lam, ứng với giới hạn $\tau \to 0$, chính là trường hợp `top_k=1`):

<!--en:1411ac05-->
Lấy mẫu các đoạn văn bản nối tiếp dài 120 byte cho tiền tố `'The history of the '` dưới ba thiết lập `(temperature, top_k)` cho thấy cách giảm nhiệt độ và lọc top-$k$ đánh đổi độ đa dạng để lấy tính mạch lạc cục bộ:

<!--en:55654c67-->
## Nạp trọng số tiền huấn luyện GPT-2 (`124M`)

<!--en:f0f02b4c-->
Vì lớp `GPT` của chúng ta hỗ trợ `norm='layer'`, `act='gelu'`, `pos='learned'` và `bias=True`, nó có thể khởi tạo chính xác kiến trúc **GPT-2 Small** 124M tham số của OpenAI ($V = 50{,}257, d = 768, H = 12, L = 12, T_{\max} = 1024$), đồng thời nạp trực tiếp bộ trọng số chính thức `model.safetensors` cùng bộ tách token BPE cấp độ byte (`gpt2_tokenizer`):

<!--en:7b9fd19b-->
:Ánh xạ giữa các khóa trong checkpoint `safetensors` của OpenAI GPT-2 và các thuộc tính mô-đun `GPT` của chúng ta (trọng số `Conv1D` có kích thước `(in, out)`).

<!--en:c5fb60ea-->
| Tensor trong checkpoint | Thuộc tính `GPT` | Ghi chú |

<!--en:1ca501b3-->
| `wte.weight` | `token_emb` | Dùng chung với tầng đầu ra (`V x d`) |

<!--en:eb6ceffb-->
| `wpe.weight` | `pos_emb` | 1024 vector vị trí học được |

<!--en:313df5ab-->
| `h.i.ln_1`, `h.i.ln_2` | `blks[i].norm1`, `blks[i].norm2` | Các tầng LayerNorm trước chú ý và trước FFN |

<!--en:e3970ec6-->
| `h.i.attn.c_attn` | `blks[i].attention.W_qkv` | Phép chiếu QKV hợp nhất (`Conv1D`) |

<!--en:69291e63-->
| `h.i.attn.c_proj` | `blks[i].attention.W_o` | Phép chiếu đầu ra (`Conv1D`) |

<!--en:003065c0-->
| `h.i.mlp.c_fc`, `h.i.mlp.c_proj` | `blks[i].ffn.W_1`, `blks[i].ffn.W_2` | Mạng MLP GELU hai tầng (`Conv1D`) |

<!--en:98bf1e30-->
| `ln_f` | `norm` | Tầng LayerNorm cuối trước tầng đầu ra |

<!--en:4824c297-->
`nn.Linear` lưu theo thứ tự `(out, in)`, vì vậy `load_gpt2` chuyển vị mọi ma trận trọng số `Conv1D`.

<!--en:8859f6c7-->
Hạt nhân của `nnx.Linear` có kích thước `(in, out)` trùng với bố cục `Conv1D`, nên `load_gpt2` sao chép nguyên vẹn các trọng số.

<!--en:b438f4fa-->
Ta kiểm chứng bản checkpoint vừa nạp bằng cách tính mất mát entropy chéo của nó trên đoạn mở đầu tác phẩm *The Time Machine* ($\approx 3.9$ nat/token, tương đương perplexity $\approx 49$) rồi sinh các đoạn văn nối tiếp:

<!--en:1c822607-->
Sau khi đã xác nhận trọng số tiền huấn luyện chính xác, ta có thể mồi prompt cho `gpt2.generate` bằng giải mã tham lam (`top_k=1`) để thu được đoạn sinh nối tiếp tất định:

<!--en:b394b9f9-->
Chuyển sang lấy mẫu ngẫu nhiên top-$k$ (`temperature=0.8, top_k=50`) trên 40 token từ con tạo ra đoạn văn hoàn chỉnh trôi chảy và giàu biến hóa hơn:

<!--en:02e337a2-->
## Công thức kiến trúc hiện đại

<!--en:2b297386-->
Đặt cấu hình `load_gpt2()` năm 2019 cạnh cấu hình `GPT` mặc định của chúng ta làm nổi bật bốn nâng cấp cốt lõi định hình nên các mô hình ngôn ngữ trọng số mở chỉ dùng bộ giải mã hiện nay (:numref:`tab_modern-recipe`):

<!--en:1a5e47de-->
1. **Chuẩn hóa:** Dùng `RMSNorm` chuẩn hóa trước không có hệ số điều chỉnh (:numref:`subsec_rmsnorm`) thay cho `LayerNorm`, thường kết hợp thêm **QK-Norm** theo từng đầu chú ý (:numref:`subsec_qk-norm`) hoặc chuẩn hóa đầu ra tầng con (OLMo 2, Gemma 3).

<!--en:db5a8885-->
2. **Vị trí:** Dùng **embedding vị trí quay (RoPE)** (:numref:`sec_positional-information`) ngay bên trong từng tầng chú ý thay cho bảng vị trí học được kích thước cố định `wpe`.

<!--en:14c0d153-->
3. **Mạng truyền xuôi:** Dùng **`SwiGLU`** (hoặc `GeGLU`) có cổng và không hệ số điều chỉnh thay cho mạng MLP hai tầng dùng `GELU`.

<!--en:13a78e81-->
4. **Bộ nhớ đệm suy luận và mở rộng sức chứa:** Dùng **chú ý truy vấn theo nhóm (GQA)**, **chú ý cửa sổ trượt** hoặc **nén tiềm ẩn hạng thấp (MLA)** để thu nhỏ bộ nhớ đệm KV (:numref:`sec_kv-cache`), kết hợp các tầng **hỗn hợp chuyên gia (MoE)** (:numref:`sec_moe`) để tăng tổng số tham số mà không làm tăng số FLOP trên mỗi token.

<!--en:6e007488-->
:Kiến trúc của bảy họ mô hình trọng số mở theo báo cáo kỹ thuật của chúng trong giai đoạn 2023 đến 2025. Cơ chế chú ý và bộ nhớ đệm: :numref:`sec_kv-cache-reduction`. Chuẩn hóa: :numref:`sec_transformer-block`. Vị trí: :numref:`sec_positional-information`. Hỗn hợp chuyên gia: :numref:`sec_moe`.

<!--en:ccbb7ecb-->
| Mô hình | Chú ý và bộ nhớ đệm | Chuẩn hóa | Vị trí | FFN | Đặc hay MoE |

<!--en:bd862735-->
| Mistral 7B (2023) :cite:`Jiang.Sablayrolles.Mensch.ea.2023` | GQA $32{:}8$; cửa sổ trượt 4096 | RMSNorm, trước | RoPE, cơ số $10^4$ | SwiGLU | Đặc |

<!--en:da1f1d7c-->
| Llama 3 (2024) | GQA $32{:}8$ (8B), $64{:}8$ (70B), $128{:}8$ (405B) | RMSNorm, trước | RoPE, cơ số $5 \times 10^5$ | SwiGLU | Đặc |

<!--en:dcc4d5fa-->
| Qwen3 (2025) :cite:`Yang.Li.Yang.ea.2025` | GQA: $64{:}8$ bản đặc (32B), $64{:}4$ bản MoE (235B-A22B) | RMSNorm, trước; QK-norm | RoPE, cơ số $10^6$; YaRN | SwiGLU | Đặc, và MoE: 128 chuyên gia, kích hoạt 8 |

<!--en:b5734b4e-->
| OLMo 2/3 (2024/25) :cite:`OLMo.2025,OLMo3.2025` | MHA (7B), GQA (32B); OLMo 3: cửa sổ 4096 trên 3 trong 4 tầng | RMSNorm ở đầu ra tầng con; QK-norm | RoPE | SwiGLU | Đặc |

<!--en:b51c73e1-->
| DeepSeek-V3 (2024) :cite:`Liu.Feng.Xue.ea.2024` | MLA: nén KV vào vector tiềm ẩn 512 chiều | RMSNorm, trước | RoPE tách rời (khóa chung 64 chiều) | SwiGLU | MoE: 256 chuyên gia + 1 chung, kích hoạt 8 |

<!--en:d498fb36-->
| Gemma 3 (2025) :cite:`Gemma.Team.2025` | GQA; cục bộ:toàn cục $5{:}1$, cửa sổ 1024 | RMSNorm, cả trước và sau; QK-norm | RoPE, cơ số $10^6$ toàn cục, $10^4$ cục bộ | GeGLU | Đặc |

<!--en:d9ddcc60-->
| gpt-oss (2025) :cite:`OpenAI.2025` | GQA $64{:}8$; cửa sổ 128 ở các tầng xen kẽ; điểm hút học được | RMSNorm, trước | RoPE; YaRN | SwiGLU, có kẹp ngưỡng | MoE: 128 hoặc 32 chuyên gia, kích hoạt 4 |

<!--en:30ac03ff-->
## Tóm tắt

<!--en:db030636-->
Một **mạng GPT chỉ dùng bộ giải mã** đặt $L$ tầng `TransformerBlock` nhân quả vào giữa bảng embedding token $\mathbf{E} \in \mathbb{R}^{V \times d}$ và tầng chuẩn hóa cuối kèm phép chiếu đầu ra gắn kết trọng số $\mathbf{E}^\top$, dự đoán các logit token kế tiếp tại toàn bộ $T$ vị trí chuỗi chỉ trong một lượt truyền xuôi song song duy nhất (:eqref:`eq_gpt-loss`). Huấn luyện bằng **AdamW** (áp dụng suy giảm trọng số có chọn lọc cho riêng các ma trận 2 chiều), khởi động tuyến tính, suy giảm cosin và gọt chuẩn gradient (`LMOptimizer`) đưa mô hình `GPT` cấp độ byte 4.8M tham số xuống thấp hơn hẳn entropy bigram của văn bản tiếng Anh chỉ trong 1000 bước. Trong các thí nghiệm đối chứng cùng số tham số và chi phí tính toán, `SwiGLU` vượt qua `GELU` khoảng $0.06$ nat/byte trên nền độ phân tán hạt giống chỉ $0.01$ nat, đồng thời `GPT` tạo ra ưu thế ngày càng nới rộng trước mô hình đối chứng `RNNLM` ở những vị trí ngữ cảnh $t$ sâu hơn. Các LLM trọng số mở đương đại (:numref:`tab_modern-recipe`) đều chia sẻ chung công thức chuẩn hóa trước `RMSNorm` + `RoPE` + `SwiGLU`/`GeGLU` này, khác biệt chủ yếu ở cách chúng nén bộ nhớ đệm KV (:numref:`sec_kv-cache`) và việc chúng có thay mạng FFN đặc bằng tầng hỗn hợp chuyên gia (:numref:`sec_moe`) hay không.

<!--en:2294243a-->
## Bài tập

<!--en:57d0fb9f-->
1. **Khảo sát cắt bỏ công thức huấn luyện (`LMOptimizer`).** `LMOptimizer` kết hợp bốn thành phần: suy giảm trọng số có chọn lọc ($\lambda = 0.1$ chỉ trên các ma trận trọng số 2D), khởi động tuyến tính (100 bước), suy giảm cosin và gọt chuẩn gradient toàn cục ($\|\nabla \mathcal{L}\|_2 \le 1.0$). Hãy huấn luyện mô hình `GPT` cấp độ byte 6 khối trong 1000 bước khi lần lượt tắt từng thành phần một: (a) áp dụng suy giảm trọng số lên *mọi* tham số kể cả bảng embedding và hệ số khuếch đại RMSNorm, (b) bỏ khởi động (`warmup=0`), (c) giữ tốc độ học hằng số (`lr=2e-3` xuyên suốt), và (d) bỏ gọt chuẩn gradient. Thay đổi đơn lẻ nào làm tổn hại mất mát kiểm định nặng nề nhất?
   :exlabel:`ex_gpt-recipe`

<!--en:15ac0867-->
2. **Kiểm toán ánh xạ tensor trong checkpoint GPT-2.** Tệp `model.safetensors` của GPT-2 lưu giữ 148 tensor trọng số/hệ số điều chỉnh (cộng thêm 12 bộ đệm mặt nạ nhân quả cũ `h.i.attn.bias`). Hãy viết một đoạn kiểm tra ngắn xác nhận rằng `d2l.num_params(gpt2)` bằng đúng tổng số phần tử của 148 tensor tham số trong tệp ($124{,}439{,}808$), đồng thời giải thích dựa vào bố cục trọng số tầng tuyến tính trong framework bạn dùng để chỉ rõ liệu `c_attn.weight` có cần chuyển vị khi nạp hay không.
   :exlabel:`ex_gpt-checkpoint-mismatches`

<!--en:99c816e7-->
3. **Mô hình cơ sở không tầng với embedding gắn kết ($L = 0$).** Xét `GPT` với `num_blks=0`: token đầu vào $x_t$ được nhúng thành $\mathbf{e}_{x_t}$, chuẩn hóa qua `RMSNorm`, rồi nhân vô hướng với $\mathbf{E}^\top$ để sinh ra các logit $\mathbf{z}_t \propto \mathbf{e}_{x_t} \mathbf{E}^\top$.
   1. Mô hình 0 khối có thể biểu diễn lớp mô hình ngôn ngữ thống kê nào (bậc $n$-gram bằng bao nhiêu)?
   2. Vì sao việc gắn kết embedding đầu vào và đầu ra ($\mathbf{W}_{\textrm{LM}} = \mathbf{E}^\top$) lại buộc ma trận đối xứng $\mathbf{E}\mathbf{E}^\top$ phải gán phần tử lớn nhất nằm ngay trên đường chéo ứng với $x_{t+1} = x_t$ nếu mọi hàng của $\mathbf{E}$ đều có chuẩn bằng nhau, và mô hình không gắn kết hoặc mô hình có 1 khối phá vỡ tính đối xứng này bằng cách nào?
   :exlabel:`ex_gpt-tied-head`

<!--en:eafdc1b3-->
4. **So sánh số bit trên mỗi byte giữa các bộ tách token (GPT cấp độ byte so với GPT-2 dùng BPE).** Mô hình cấp độ byte báo cáo entropy chéo theo đơn vị nat/byte, trong khi GPT-2 báo cáo entropy chéo theo đơn vị nat/token từ con.
   1. Hãy chứng minh rằng trên bất kỳ đoạn văn bản nào dài $N_B$ byte UTF-8 được `enc.encode` tách thành $N_T$ token từ con, chỉ số **số bit trên mỗi byte (bpb)** chính xác của một mô hình từ con có đối hợp lý logarit âm trung bình trên mỗi token là $\mathcal{L}_{\textrm{tok}}$ (tính theo nat/token) được cho bởi $\textrm{bpb} = \frac{N_T \, \mathcal{L}_{\textrm{tok}}}{N_B \ln 2}$.
   2. Hãy đánh giá cả mô hình cấp độ byte 4.8M tham số `model` của ta lẫn mô hình tiền huấn luyện 124M tham số `gpt2` theo đơn vị số bit trên mỗi byte trên 10 000 byte đầu tiên của tập kiểm định WikiText-103.
   :exlabel:`ex_gpt-bits-per-byte`

<!--en:25995c8e-->
5. **Lấy mẫu top-$p$ (lấy mẫu hạt nhân).** Hãy mở rộng `GPT.generate` thêm đối số tùy chọn `top_p` ($0 < p < 1$) :cite:`Holtzman.Buys.Du.ea.2020`, thực hiện sắp xếp các xác suất đã chia nhiệt độ theo thứ tự giảm dần và che bỏ mọi token nằm ngoài tiền tố ngắn nhất có tổng xác suất tích lũy vượt quá $p$. Hãy so sánh các đoạn văn bản hoàn chỉnh từ `gpt2` với prompt `"Alan Turing theorized that computers would"` khi dùng `top_p=0.9, temperature=0.8` so với khi không lọc ở `temperature=1.2`.

<!--en:637cae41-->
6. **Độ ổn định tốc độ học nhờ QK-Norm.** Hãy huấn luyện mạng `GPT` cấp độ byte 6 khối qua các mức tốc độ học đỉnh $\eta \in \{2\times 10^{-3}, 6\times 10^{-3}, 1.5\times 10^{-2}\}$ với `CausalAttention` tiêu chuẩn so với biến thể có áp dụng `RMSNorm(d_h)` lên `q` và `k` bên trong `CausalAttention.qkv` (:numref:`subsec_qk-norm`). QK-Norm làm dịch chuyển tốc độ học ổn định tối đa như thế nào?
   :exlabel:`ex_gpt-qk-norm-sensitivity`

<!--en:02c69a8b-->
[Thảo luận](https://d2l.discourse.group/t/36775)

<!--en:a300e618-->
Mô hình ngôn ngữ chỉ dùng bộ giải mã (GPT)<br>**chồng nhân quả và gắn kết embedding · tiền huấn luyện cấp độ byte · đối chứng SwiGLU và RNN · lấy mẫu · nạp GPT-2 · công thức hiện đại**

<!--en:d95e6fda-->
::: {.slide title="Một cửa sổ độ dài T huấn luyện đồng thời T bài toán dự đoán"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:c814502d-->
- Mô hình ngôn ngữ tự hồi quy phân tích xác suất chuỗi theo quy tắc dây chuyền $P(x_{1:T+1}) = \prod_{t=1}^T P(x_{t+1} \mid x_{1:t})$.

<!--en:8899f996-->
- **Cưỡng bức giáo viên song song:** Thay vì chạy $T$ lượt truyền xuôi tách biệt cho từng tiền tố độ dài $1, \dots, T$, một **mạng GPT chỉ dùng bộ giải mã** chấm điểm toàn bộ $T$ dự đoán tiền tố chỉ trong **một lượt truyền xuôi song song duy nhất** dưới mặt nạ nhân quả.

<!--en:74e8b455-->
::: {.slide title="Kiến trúc GPT: tầng embedding, chồng nhân quả và đầu ra gắn kết"}

<!--en:c12b0ef7-->
[Tổng quan kiến trúc]{.kicker}

<!--en:aa875cfc-->
- **Embedding đầu vào ($\mathbf{E} \in \mathbb{R}^{V \times d}$):** Ánh xạ các chỉ số token rời rạc $x_1, \dots, x_T$ thành các vector luồng phần dư ban đầu thuộc $\mathbb{R}^{B \times T \times d}$.

<!--en:2505e568-->
- **Chồng Transformer nhân quả ($L$ khối):** Mỗi `TransformerBlock` áp dụng tự chú ý nhân quả và mạng FFN theo từng vị trí lên luồng phần dư.

<!--en:29167e93-->
- **Chuẩn hóa cuối và tầng đầu ra gắn kết trọng số ($\mathbf{E}^\top$):** Chiếu các vector luồng đã chuẩn hóa sang logit từ vựng $\mathbf{Z} = \mathrm{Norm}(\mathbf{H}^{(L)})\mathbf{E}^\top \in \mathbb{R}^{B \times T \times V}$, tái sử dụng $\mathbf{E}$ để tiết kiệm $V d$ tham số ($38.6\text{M}$ trong GPT-2 Small).

<!--en:f6e0f154-->
::: {.slide title="Tự chú ý nhân quả hợp nhất kèm RoPE và GQA"}

<!--en:d731f9ec-->
[Chú ý nhân quả]{.kicker}

<!--en:50e1ad04-->
- **Phép chiếu QKV hợp nhất:** Nhân $\mathbf{X}$ với một ma trận duy nhất $\mathbf{W}_{qkv} \in \mathbb{R}^{d \times (d + 2 H_{\text{kv}} d_h)}$ rồi tách thành $H$ đầu truy vấn và $H_{\text{kv}} \le H$ đầu khóa–giá trị.

<!--en:87cd8898-->
- **RoPE + mặt nạ nhân quả (`is_causal=True`):** Quay các truy vấn và khóa theo góc vị trí rồi che các vị trí $s > t$ về $-\infty$ để $\partial \mathbf{z}_t / \partial \mathbf{x}_s = \mathbf{0}$.

<!--en:05975dd2-->
::: {.slide title="Thông tin vị trí: bảng tra học được so với RoPE"}

<!--en:caa96def-->
[Mã hóa vị trí]{.kicker}

<!--en:55e78ab5-->
- **`pos='learned'` (GPT-2, 2019):** Cộng một hàng tra cứu $\mathbf{p}_t \in \mathbb{R}^d$ từ `pos_emb` ($T_{\max} \times d$) một lần duy nhất ở đáy chồng mạng; bị chặn cứng tại trần $T_{\max} = 1{,}024$.

<!--en:c7ff61d5-->
- **`pos='rope'` (mặc định / Llama / Qwen):** Quay cặp $(\mathbf{q}_t, \mathbf{k}_s)$ bên trong *mọi* tầng chú ý bằng bảng tính sẵn `d2l.rope_tables(T, head_width)`, tạo điểm số tương đối mở rộng được tới $32\text{K}$–$1\text{M}$ token.

<!--en:832273c2-->
::: {.slide title="Trọn vẹn lượt truyền xuôi GPT trong mười dòng mã" only="pytorch"}

<!--en:cb6399b9-->
[Lập trình lượt truyền xuôi]{.kicker}

<!--en:3194b30b-->
Cho các chỉ số token `X` kích thước `(batch, T)`, `GPT.forward` trả về đồng thời các logit dự đoán token kế tiếp kích thước `(batch, T, V)` tại mọi vị trí:

<!--en:d104e599-->
Gắn kết phép chiếu đầu ra vào `self.token_emb.weight` giúp các token hiếm nhận được cập nhật gradient cả khi chúng xuất hiện trong tiền tố đầu vào lẫn khi chúng được đem đối chiếu dưới mẫu số softmax.

<!--en:98568517-->
::: {.slide title="Trọn vẹn lượt truyền xuôi GPT trong mười dòng mã" only="jax"}

<!--en:cb6399b9-2-->
[Lập trình lượt truyền xuôi]{.kicker}

<!--en:4f084454-->
Cho các chỉ số token `X` kích thước `(batch, T)`, `GPT.__call__` trả về đồng thời các logit dự đoán token kế tiếp kích thước `(batch, T, V)` tại mọi vị trí:

<!--en:4b3ce629-->
Gắn kết phép chiếu đầu ra thông qua `self.token_emb.attend` giúp các token hiếm nhận được cập nhật gradient cả khi chúng xuất hiện trong tiền tố đầu vào lẫn khi chúng được đem đối chiếu dưới mẫu số softmax.

<!--en:1dd498d7-->
::: {.slide title="Khởi tạo trọng số co giãn theo chiều sâu (1/√(2L))"}

<!--en:1580e77b-->
[Khởi tạo]{.kicker}

<!--en:ddce39a5-->
- `init_weights` rút embedding và các phép chiếu từ $\mathcal{N}(0, 0.02^2)$, đồng thời nhân hai ma trận ghi vào luồng phần dư (`W_o`, `W_2`) với hệ số $1/\sqrt{2L}$.

<!--en:54bfb32a-->
- Khi có $2L$ tầng con cùng ghi vào luồng chuẩn hóa trước, phép co giãn này giữ phương sai luồng ban đầu nằm gần phương sai embedding ngay từ khối 1 trở đi.

<!--en:63091fa0-->
::: {.slide title="Hàm mục tiêu entropy chéo tự hồi quy"}

<!--en:f6f8a32f-->
[Hàm mục tiêu huấn luyện]{.kicker}

<!--en:b5d924cb-->
Cho cửa sổ đầu vào $\mathbf{x} = (x_1, \dots, x_T)$ và các mục tiêu dịch phải $\mathbf{y} = (x_2, \dots, x_{T+1})$, quá trình huấn luyện cực tiểu hóa trung bình đối hợp lý logarit âm trên toàn bộ $B \times T$ vị trí:

<!--en:d40cd8f4-->
::: {.slide title="Mô hình hóa ngôn ngữ cấp độ byte trên WikiText-103"}

<!--en:327a54bd-->
[Kho ngữ liệu và kiểm tra khởi tạo]{.kicker}

<!--en:5174a181-->
Ta huấn luyện mô hình `GPT` cấp độ byte 6 khối ($V = 256, d = 256, H = 8, L = 6, T = 128$, gồm $4.79\text{M}$ tham số) trên $270\text{M}$ byte UTF-8 thô của **WikiText-103**:

<!--en:279360d5-->
**Kiểm tra hợp lý trước khi huấn luyện:** Ở bước $0$, các logit ngẫu nhiên gán xác suất xấp xỉ đều $1/256$ cho mọi byte, nên mất mát ban đầu ($5.5\text{--}5.7\text{ nats/byte}$) nằm sát mức $\ln 256 \approx 5.55\text{ nats/byte}$.

<!--en:6116d67d-->
::: {.slide title="Bộ tối ưu tiền huấn luyện hiện đại (LMOptimizer)"}

<!--en:821003f6-->
[Công thức tối ưu hóa]{.kicker}

<!--en:63fe4672-->
- `LMOptimizer` kết hợp AdamW ($\eta_{\max} = 2 \times 10^{-3}$), khởi động tuyến tính + suy giảm cosin và gọt chuẩn gradient toàn cục ($\le 1.0$):
  $$\eta_t = \eta_{\max} \cdot \frac{1}{2}\Bigl(1 + \cos\bigl(\pi \tfrac{t - t_w}{S - t_w}\bigr)\Bigr)$$

<!--en:f55885ee-->
- **Suy giảm trọng số có chọn lọc ($\lambda = 0.1$ chỉ áp lên ma trận 2D):** Miễn trừ cho các bảng embedding (`*emb*`), hệ số khuếch đại 1D của `RMSNorm` và các hệ số điều chỉnh.

<!--en:f9117ee3-->
::: {.slide title="Đường cong huấn luyện và các mốc chuẩn entropy thực nghiệm"}

<!--en:cba18bb6-->
[Kết quả huấn luyện]{.kicker}

<!--en:995f03af-->
- **Hội tụ nhanh:** Chỉ trong $1{,}000$ bước ($8.2\text{M}$ byte, $\sim 3\%$ kho ngữ liệu), mất mát entropy chéo kiểm định giảm từ $\approx 5.6$ xuống còn **$1.34\text{ nats/byte}$** ($\approx 1.93\text{ bits/byte}$).

<!--en:40c26715-->
- **Các mốc chuẩn dựa trên phép đếm tần suất trên cùng tập byte:**
  - Đoán đều ($\ln 256$): **$5.55\text{ nats/byte}$**
  - Tần suất unigram thực nghiệm: **$3.17\text{ nats/byte}$**
  - Xác suất chuyển tiếp bigram thực nghiệm: **$2.45\text{ nats/byte}$**

<!--en:fc6f082c-->
::: {.slide title="Đường cong huấn luyện và các mốc chuẩn entropy thực nghiệm (tiếp)"}

<!--en:cba18bb6-2-->
[Kết quả huấn luyện]{.kicker}

<!--en:c9c6f0e7-->
Hai mốc tham chiếu unigram và bigram được tính bằng phép đếm tần suất thuần túy trên $10\text{M}$ byte huấn luyện đầu tiên:

<!--en:02569252-->
::: {.slide title="Khảo sát cắt bỏ có đối chứng: độ phân tán hạt giống so với lợi ích từ SwiGLU"}

<!--en:29a2cbee-->
[Tính chặt chẽ thực nghiệm]{.kicker}

<!--en:7f34a42f-->
Để phân biệt cải tiến kiến trúc thực chất với nhiễu khởi tạo ngẫu nhiên, ta huấn luyện ba hạt giống độc lập với `act='swiglu'` và ba hạt giống với `act='gelu'` có cùng số lượng tham số:

<!--en:3accbf68-->
- **Độ lặp lại rất chặt giữa các lần chạy:** Qua ba hạt giống ngẫu nhiên, mất mát kiểm định dao động **chưa tới $0.01\text{ nats/byte}$**.

<!--en:9c1c50a4-->
- **Chiến thắng rõ rệt về thống kê của `SwiGLU`:** Ở cùng số lượng tham số ($4.79\text{M}$) và cùng thời gian mỗi bước, `SwiGLU` đánh bại `GELU` khoảng **$\sim 0.06\text{ nats/byte}$** (lớn gấp $> 5\times$ độ phân tán giữa các hạt giống).

<!--en:314fd56a-->
- **Nhánh đối chứng chuẩn hóa sau:** Các khối `pre_norm=False` khi dùng cùng 100 bước khởi động, hoặc không khởi động, đều kết thúc ngay ở mức entropy unigram **$3.17\text{ nats/byte}$**: đầu ra tầng con lấn át luồng chuẩn hóa, mọi token hội tụ về cùng một vector và quá trình học không thể phục hồi. Khi tăng lên 500 bước khởi động, chuẩn hóa sau đạt khoảng $1.38$, thấp hơn một chút so với chuẩn hóa trước ($1.34$).

<!--en:cab31162-->
::: {.slide title="So sánh với mô hình hồi tiếp có cùng số lượng tham số"}

<!--en:05a118e8-->
[Transformer so với RNNLM]{.kicker}

<!--en:d5a89296-->
Ta huấn luyện mô hình đối chứng `d2l.RNNLM` ($d_{\text{rnn}} = 1{,}920$, gồm $4.74\text{M}$ tham số) qua ba mức tốc độ học và kiểm tra mất mát kiểm định theo từng vị trí cửa sổ $t \in \{0, 1, 4, 16, 64, 127\}$:

<!--en:2416d618-->
**Vì sao khoảng cách nới rộng dần theo vị trí ngữ cảnh $t$:** Ở $t = 0$ (chỉ có 1 byte ngữ cảnh), cả hai mô hình đều đạt khoảng $2.5\text{ nats}$ (giới hạn bigram là $2.45$). Tới vùng $t = 16 \dots 127$, RNN chững lại quanh mức $1.4\text{ nats}$ vì toàn bộ lịch sử phải ép qua $t$ bước $\tanh$ tuần tự, trong khi `GPT` chú ý trực tiếp tới bất kỳ byte nào trước đó chỉ trong $O(1)$ chặng (đạt khoảng $1.3\text{ nats}$).

<!--en:690e79ce-->
::: {.slide title="Giải mã tự hồi quy: nhiệt độ và lọc top-k"}

<!--en:80006646-->
[Cơ chế lấy mẫu]{.kicker}

<!--en:4a09287d-->
- Tại mỗi bước giải mã, `GPT.generate` chia tỷ lệ các logit $\mathbf{z}_t \in \mathbb{R}^V$ cho **nhiệt độ $\tau > 0$** và cắt giữ lại **top-$k$** ứng viên cao nhất:
  $$p_v = \frac{\exp(z_{t,v} / \tau)}{\sum_{u \in \mathcal{V}_k} \exp(z_{t,u} / \tau)}$$

<!--en:c56ebfd4-->
::: {.slide title="Giải mã tự hồi quy: nhiệt độ và lọc top-k (tiếp)"}

<!--en:80006646-2-->
[Cơ chế lấy mẫu]{.kicker}

<!--en:6e268d0e-->
$\tau = 0.7, k = 8$ tập trung khối lượng xác suất vào các từ tiếng Anh mạch lạc, trong khi $\tau = 2.0$ san phẳng phân phối thành chuỗi ký tự vô nghĩa:

<!--en:64c4534e-->
::: {.slide title="Nạp mô hình tiền huấn luyện OpenAI GPT-2 Small (124M)"}

<!--en:532c94b7-->
[Nạp checkpoint]{.kicker}

<!--en:96082955-->
- Truyền các thiết lập năm 2019 của GPT-2 (`norm='layer'`, `act='gelu'`, `pos='learned'`, `bias=True`) vào `d2l.GPT` sẽ khởi tạo đúng kiến trúc **GPT-2 Small**:

<!--en:a2d4aab0-->
::: {.slide title="Cạm bẫy: chuyển vị trọng số Conv1D trong PyTorch" only="pytorch"}

<!--en:704e16fe-->
[Cạm bẫy bố cục trọng số]{.kicker}

<!--en:3c51e097-->
Mã nguồn GPT-2 bằng TensorFlow ban đầu của OpenAI dùng các tầng `Conv1D` lưu ma trận trọng số theo thứ tự `(in_features, out_features)`, trong khi `nn.Linear` của PyTorch lại lưu theo `(out_features, in_features)`:

<!--en:99cc9585-->
**Nguy cơ lỗi âm thầm:** Vì `c_proj` có kích thước vuông `(768, 768)`, nếu quên gọi `.T` thì mọi phép kiểm định kích thước đều cho qua mà không báo lỗi – chỉ phép kiểm tra perplexity trên văn bản thực mới bắt được ma trận bị ngược chiều này.

<!--en:4b5b80fb-->
::: {.slide title="Sự tương thích bố cục giữa Conv1D và nnx.Linear trong JAX" only="jax"}

<!--en:704e16fe-2-->
[Cạm bẫy bố cục trọng số]{.kicker}

<!--en:0f5cbe6e-->
Mã nguồn GPT-2 bằng TensorFlow ban đầu của OpenAI dùng các tầng `Conv1D` lưu ma trận trọng số theo thứ tự `(in_features, out_features)` – trùng khít với bố cục hạt nhân của `nnx.Linear` trong Flax:

<!--en:bc0819c5-->
**Nguy cơ lỗi âm thầm:** Quên không kiểm tra xem framework lưu trọng số tuyến tính theo `(in, out)` hay `(out, in)` sẽ âm thầm làm xáo trộn các phép chiếu ma trận vuông như `c_proj` `(768, 768)` mà không hề phát sinh lỗi kích thước – hãy luôn kiểm chứng checkpoint vừa nạp thông qua perplexity trên dữ liệu kiểm thử.

<!--en:6ee29397-->
::: {.slide title="Kiểm chứng GPT-2 Small vừa nạp qua perplexity và sinh văn bản"}

<!--en:23e12e5c-->
[Kiểm chứng checkpoint]{.kicker}

<!--en:ed3b2023-->
Đánh giá mô hình `gpt2` gồm `124.4M` tham số vừa nạp trên *The Time Machine* thu được mất mát entropy chéo mỗi token bằng $3.89\text{ nats}$ (perplexity $e^{3.89} \approx 49$, so với mức $50{,}257$ nếu đoán đều) cùng các đoạn văn sinh tham lam/lấy mẫu mạch lạc:

<!--en:520559a1-->
::: {.slide title="Các đoạn sinh nối tiếp tham lam và lấy mẫu từ GPT-2 Small"}

<!--en:23e12e5c-2-->
[Kiểm chứng checkpoint]{.kicker}

<!--en:0a8c9a1a-->
::: {.slide title="Công thức kiến trúc của các LLM trọng số mở hiện đại"}

<!--en:3ec0f888-->
[Đối chiếu các mô hình tiên phong]{.kicker}

<!--en:7901b569-->
- Mọi họ mô hình chỉ dùng bộ giải mã trọng số mở lớn (2023–2025) đều dùng chung khung xương sống `GPT` mặc định của chúng ta (`RMSNorm`, `RoPE`, `SwiGLU`).

<!--en:2320b78c-->
- **Hai trục khác biệt chính ở nhóm mô hình tiên phong:**
  1. **Nén bộ nhớ đệm KV (§{sec_kv-cache}):** GQA ($32{:}8$ hoặc $64{:}8$), cửa sổ cục bộ/toàn cục tỷ lệ $5{:}1$ (Gemma 3) hoặc MLA hạng thấp (DeepSeek-V3).
  2. **Tính thưa của mạng FFN (§{sec_moe}):** `SwiGLU` đặc so với MoE hạt mịn ($128$–$256$ chuyên gia).

<!--en:fa3aece6-->
::: {.slide title="Kiểm tra khái niệm: số tham số, perplexity và tính đối xứng"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:4ef5ca81-->
Hãy kiểm tra mức độ hiểu bài qua ba phép tính cụ thể:

<!--en:63d671b9-->
1. **Ước tính kích thước GPT-2 bản trung:** GPT-2 Medium có $L = 24$ khối, độ rộng $d = 1024$, từ vựng $V = 50{,}257$, $T_{\max} = 1024$ vị trí học được và tầng đầu ra gắn kết trọng số. Hãy ước tính tổng số tham số của mô hình này.

<!--en:eaf8bb5f-->
2. **Perplexity như hệ số rẽ nhánh hiệu dụng:** Mô hình GPT cấp độ byte của ta đạt $1.35\text{ nats/byte}$, trong khi GPT-2 Small đạt $3.89\text{ nats/token}$ trên *The Time Machine*. Mỗi giá trị mất mát đó tương ứng với bao nhiêu lựa chọn đồng khả năng?

<!--en:845adf55-->
3. **Cạm bẫy gắn kết trọng số khi không có tầng ẩn:** Nếu `num_blks=0` và mọi hàng của $\mathbf{E}$ đều có chuẩn đơn vị, token kế tiếp $x_{t+1}$ nào luôn nhận logit cao nhất trong $\mathbf{z}_t = \mathbf{e}_{x_t}\mathbf{E}^\top$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:41a969fa-->
1. **$\approx 355\text{M}$ tham số:** $24 \times 12(1024)^2 \approx 302.0\text{M}$ nằm trong các khối $+ 50{,}257 \times 1024 \approx 51.5\text{M}$ trong `token_emb` $+ 1.0\text{M}$ trong `pos_emb`.

<!--en:6f4822f9-->
2. **$e^{1.35} \approx 3.9$ byte** trên tổng số $256$ byte đối với mô hình byte; **$e^{3.89} \approx 49$ token từ con** trên tổng số $50{,}257$ đối với GPT-2.

<!--en:c7bc7e4a-->
3. **$x_{t+1} = x_t$ (lặp lại chính token hiện tại):** ma trận Gram đối xứng $\mathbf{E}\mathbf{E}^\top$ đạt cực đại tích vô hướng $\mathbf{e}_i^\top \mathbf{e}_j$ ngay trên đường chéo $j = i$. Cơ chế chú ý và các tầng FFN chính là thành phần phá vỡ tính đối xứng này.

<!--en:8312f4f3-->
::: {.slide title="Tóm tắt: xây dựng và huấn luyện mạng GPT chỉ dùng bộ giải mã"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:a933f8f2-->
- **Chồng nhân quả và đầu ra gắn kết:** $\mathbf{W}_{qkv}$ hợp nhất, RoPE, mặt nạ tam giác dưới và bảng $\mathbf{E} \in \mathbb{R}^{V \times d}$ dùng chung giúp huấn luyện toàn bộ $T$ dự đoán tiền tố chỉ trong một lượt.

<!--en:5bf8b1b5-->
- **Khởi tạo `1/√(2L)` và `LMOptimizer`:** AdamW kèm suy giảm trọng số chỉ trên ma trận 2D và khởi động + suy giảm cosin chạm mốc $1.34\text{ nats/byte}$ sau $1{,}000$ bước.

<!--en:9c33501a-->
- **Đối chứng có kiểm soát và nạp GPT-2:** `SwiGLU` vượt `GELU` tới $0.06\text{ nats}$; nạp trực tiếp trọng số chính thức của GPT-2 `124M`.
