<!--en:34366326-->
# Hỗn hợp chuyên gia (MoE)

<!--en:24e56bf8-->
Trong một Transformer đặc (:numref:`sec_scaling-laws`), mọi token đều sử dụng toàn bộ tham số: nhân đôi dung lượng mô hình $N \approx 12 L d^2$ sẽ làm nhân đôi chi phí huấn luyện ($6 N$ FLOP/token) và nhân đôi khối lượng tính toán suy luận ($2 N$ FLOP/token). Liệu ta có thể tăng dung lượng tham số lưu trữ $N_{\textrm{total}}$ của mô hình mà không làm tăng số tham số kích hoạt $N_{\textrm{active}}$ được thực thi trên mỗi token không?

<!--en:bd9da652-->
Nhắc lại từ :numref:`sec_transformer-block` rằng mạng truyền xuôi nắm giữ hai phần ba số tham số của một khối đặc ($8 d^2$ trên $12 d^2$) và tác động **theo từng vị trí** lên mỗi vector token $\mathbf{x} \in \mathbb{R}^d$ một cách độc lập. Tầng **hỗn hợp chuyên gia thưa (MoE)** :cite:`Jacobs.Jordan.Nowlan.ea.1991,Shazeer.Mirhoseini.Maziarz.ea.2017,Lepikhin.Lee.Xu.ea.2021,fedus2022switch` khai thác tính độc lập này (:numref:`fig_moe-layer`): nó thay thế mạng FFN đơn lẻ của khối bằng một dãy gồm $E$ **chuyên gia** FFN song song $\{\textrm{FFN}_1, \dots, \textrm{FFN}_E\}$ và dùng một **bộ định tuyến** tuyến tính gọn nhẹ $\mathbf{W}_r \in \mathbb{R}^{d \times E}$ để điều phối mỗi token $\mathbf{x}$ tới đúng top-$k$ chuyên gia của nó ($1 \le k \ll E$).

<!--en:248a3558-->
## Tính toán có điều kiện: tham số lưu trữ và tham số kích hoạt

<!--en:aa179bba-->
Trong một Transformer MoE $L$ tầng mà mỗi khối có $P_{\textrm{attn}}$ tham số chú ý, $E$ chuyên gia SwiGLU được định tuyến có độ rộng trung gian $w$ ($P_{\textrm{exp}} = 3 d w$ tham số mỗi chuyên gia) và $E_{\textrm{shared}}$ chuyên gia dùng chung luôn kích hoạt :cite:`Dai.Deng.Zhao.ea.2024`, toàn bộ $E + E_{\textrm{shared}}$ chuyên gia đều phải được lưu trong bộ nhớ ($N_{\textrm{total}}$), nhưng mỗi token chỉ thực thi $k + E_{\textrm{shared}}$ chuyên gia ($N_{\textrm{active}}$):

<!--en:85cc1f35-->
Hãy lưu ý cách $N_{\textrm{total}}$ và $N_{\textrm{active}}$ chi phối các tài nguyên hệ thống khác nhau:

<!--en:da877742-->
- **Số FLOP trên mỗi token (huấn luyện và điền trước)** tỷ lệ với **$N_{\textrm{active}}$** ($C_{\textrm{train}} \approx 6 N_{\textrm{active}} D$).

<!--en:ba734586-->
- **Dung lượng VRAM** tỷ lệ với **$N_{\textrm{total}}$**, vì toàn bộ $E$ chuyên gia phải nằm trong bộ nhớ thiết bị.

<!--en:df01466a-->
- **Băng thông giải mã theo batch:** Tại kích thước batch $B = 1$, một token chỉ đọc luồng $k$ chuyên gia từ HBM ($N_{\textrm{active}}$ byte trọng số). Tuy nhiên, trên một batch gồm $B$ token, các token khác nhau lại kích hoạt các chuyên gia khác nhau: một khi $B \gg E / k$, hầu như toàn bộ $E$ chuyên gia đều được ít nhất một token trong batch chạm tới, nên mỗi bước giải mã phải đọc gần **$N_{\textrm{total}}$** byte trọng số từ HBM trong khi chỉ thực hiện $2 B N_{\textrm{active}}$ FLOP.

<!--en:eb75457c-->
## Tầng hỗn hợp chuyên gia

<!--en:3e736b30-->
### Định tuyến top-$k$

<!--en:6534e9aa-->
Với mỗi token $\mathbf{x} \in \mathbb{R}^d$, bộ định tuyến tính các xác suất $\mathbf{p}(\mathbf{x}) = \textrm{softmax}(\mathbf{x}\mathbf{W}_r) \in \Delta^{E-1}$, chọn tập $T(\mathbf{x}) \subset \{1, \dots, E\}$ gồm $k$ chuyên gia có điểm cao nhất, giữ nguyên xác suất thô của chúng làm trọng số $g_e(\mathbf{x}) = p_e(\mathbf{x})$ (chuẩn hóa lại trên $T(\mathbf{x})$ sẽ khiến bộ định tuyến top-1 mất sạch gradient; Bài tập :exref:`ex_moe-router-gradient`), rồi tạo tổng có trọng số:

<!--en:2c19b664-->
![Một tầng hỗn hợp chuyên gia gồm tám chuyên gia, trong đó hai chuyên gia được kích hoạt cho mỗi token. Bộ định tuyến chấm điểm mọi chuyên gia. Hai chuyên gia có xác suất cao nhất sẽ chạy, rồi đầu ra của chúng được nhân trọng số theo xác suất và cộng lại. Sáu chuyên gia còn lại được lưu trữ nhưng không thực hiện tính toán nào cho token này.](../img/mdl-transformers-moe.svg)

<!--en:5ed65233-->
### Điều phối token vào các buffer chuyên gia có sức chứa cố định

<!--en:307a0d85-->
Trong huấn luyện biên dịch sẵn hoặc huấn luyện phân tán, mỗi chuyên gia $e \in \{1, \dots, E\}$ cấp phát trước một buffer cố định có sức chứa $S = \lceil \gamma \cdot n k / E \rceil$ ô cho một batch gồm $n$ token, trong đó $n k / E$ là mức tải cân bằng hoàn hảo trên mỗi chuyên gia và $\gamma \ge 1$ là **hệ số sức chứa** ($\gamma = E$ tắt việc loại bỏ bằng cách đặt $S = n k$). Nếu có nhiều hơn $S$ phép gán token–chuyên gia nhắm tới chuyên gia $e$, các phép gán dôi dư sẽ bị **loại bỏ** (đóng góp bằng không vào :eqref:`eq_moe-layer`, nên các token đó đi qua kết nối tắt phần dư của khối bao ngoài). :numref:`fig_mdl-transformers-moe-capacity` minh họa sáu token đi qua cơ chế điều phối này.

<!--en:2f9ece0f-->
![Điều phối sáu token tới bốn chuyên gia, mỗi token chọn top-2, với hệ số sức chứa $\gamma = 1.25$, nên mỗi chuyên gia có $S = 4$ ô. Các phép gán xếp hàng tại từng chuyên gia theo thứ tự token. Phép gán thứ năm và thứ sáu vào chuyên gia 1 vượt quá $S$ ô nên bị loại bỏ, do đó token 5 và 6 chỉ nhận được chuyên gia thứ hai của mình. Một token bị loại bỏ mọi phép gán sẽ chỉ giữ lại phần dư.](../img/mdl-transformers-moe-capacity.svg)

<!--en:95562f67-->
`MoELayer` lập trình bộ định tuyến, cơ chế điều phối vào các buffer gồm $S$ ô và quy tắc loại bỏ:

<!--en:1c2d7f25-->
Hai hàm tiện ích nhỏ `moe_layers(model)` và `active_params(model)` thu thập tất cả các mô-đun con `MoELayer` trong mạng và kiểm đếm xem có bao nhiêu tham số tham gia vào lượt truyền xuôi của một token đơn lẻ ($k / E$ dãy chuyên gia cộng toàn bộ tham số dùng chung):

<!--en:d1b18641-->
Vì `d2l.TransformerBlock` (:numref:`sec_transformer-block`) nhận hook `ffn_factory`, việc thay mạng FFN đặc bằng một `MoELayer` Top-2 gồm 8 chuyên gia chỉ cần truyền vào một biểu thức lambda duy nhất:

<!--en:25f1d284-->
## Sụp đổ định tuyến và cân bằng tải

<!--en:b9e50d4b-->
### Tải không đều và phản hồi dương

<!--en:93613a2b-->
Ngay từ lúc khởi tạo, trọng số bộ định tuyến ngẫu nhiên đã gửi nhiều token tới một số chuyên gia hơn các chuyên gia khác. Trong quá trình huấn luyện nếu không có cơ chế cân bằng tải, một **vòng lặp phản hồi dương** sẽ khuếch đại sự bất đối xứng này thành **sụp đổ định tuyến** :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017`: chuyên gia nào nhận nhiều token hơn ở bước 1 sẽ nhận các cập nhật gradient lớn hơn, giảm mất mát mô hình hóa ngôn ngữ nhanh hơn ở bước 2, rồi được $\nabla_{\mathbf{W}_r}\mathcal{L}$ thưởng bằng các logit định tuyến cao hơn ở bước 3. Nếu không được kiểm soát, vòng lặp này có thể kết thúc với việc vài chuyên gia chiếm giữ hầu hết các ô top-$k$ trong khi các chuyên gia còn lại nhận quá ít token để học được bất cứ điều gì.

<!--en:d4a80d0c-->
### Hai giải pháp: mất mát cân bằng phụ trợ và bộ điều khiển độ lệch không dùng mất mát

<!--en:7c05ef14-->
1. **Mất mát cân bằng tải phụ trợ Switch** :cite:`fedus2022switch`: Gọi $f_e = \frac{1}{n k} \sum_{t=1}^n \mathbb{I}[e \in T(\mathbf{x}_t)]$ là tỷ phần thực nghiệm các ô định tuyến được điều phối tới chuyên gia $e$ trong một batch gồm $n$ token, và gọi $\bar{p}_e = \frac{1}{n}\sum_{t=1}^n p_e(\mathbf{x}_t)$ là xác suất định tuyến trung bình gán cho chuyên gia $e$. Cộng thêm $\alpha \mathcal{L}_{\textrm{aux}}$ vào mất mát huấn luyện, trong đó

   $$
   \mathcal{L}_{\textrm{aux}} \;=\; E \sum_{e=1}^{E} f_e \, \bar{p}_e,
   $$
   :eqlabel:`eq_moe-aux`

   sẽ phạt xác suất cao $\bar{p}_e$ trên các chuyên gia chịu tải nặng ($f_e$ lớn) và đạt giá trị nhỏ nhất $\mathcal{L}_{\textrm{aux}} = 1$ khi $f_e = 1/E$ với mọi $e$.

<!--en:847f4a3b-->
2. **Điều khiển độ lệch bộ định tuyến động không dùng mất mát** (:citet:`Wang.Gao.Zeng.ea.2024`, được sử dụng trong DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024`): Vì $\nabla \mathcal{L}_{\textrm{aux}}$ đẩy biểu diễn token về phía định tuyến đồng đều ngay cả khi việc chuyên môn hóa sẽ giúp giảm mất mát mô hình hóa ngôn ngữ, phương pháp này cân bằng tải mà không cần gradient phụ trợ (DeepSeek-V3 chỉ giữ thêm một mất mát cân bằng theo chuỗi rất nhỏ bên cạnh đó). Thay vào đó, mỗi chuyên gia duy trì một độ lệch chọn lựa không khả vi $b_e$ *chỉ* được cộng vào bên trong bước chọn top-$k$ ($T(\mathbf{x}) = \textrm{argtop}_k(\mathbf{p}(\mathbf{x}) + \mathbf{b})$, giữ các trọng số cổng $g_e(\mathbf{x})$ không bị chệch), và được cập nhật sau mỗi bước bằng bộ điều khiển dấu với tốc độ $\eta_b$:

   $$
   b_e \;\leftarrow\; b_e \;+\; \eta_b \, \textrm{sign}\!\left(\frac{1}{E} - f_e\right).
   $$
   :eqlabel:`eq_moe-bias`

<!--en:26e114bc-->
### So sánh các phương pháp cân bằng tải

<!--en:3f0fa347-->
Chúng ta bổ sung `balance(rate)` vào `MoELayer` và so sánh năm cấu hình trên mô hình `GPT` mức byte 2 khối ($E = 8, k = 1$, mỗi chuyên gia là một mạng FFN toàn độ rộng sao cho 1 chuyên gia kích hoạt tương đương 1 FFN đặc) qua 800 bước trên WikiText-103: (1) tại thời điểm khởi tạo, (2) không cân bằng, (3) nhánh đối chứng **đóng băng bộ định tuyến** (kiểm tra xem sụp đổ có cần phản hồi giữa bộ định tuyến và chuyên gia hay không), (4) mất mát phụ trợ Switch ($\alpha = 0.01$), và (5) điều khiển độ lệch không dùng mất mát ($\eta_b = 10^{-2}$):

<!--en:3c250a3e-->
Để kiểm tra độ cân bằng định tuyến trên tập kiểm định, `evaluate_moe` ghi lại entropy chéo kiểm định, tỷ phần token của từng chuyên gia đã sắp xếp và tỷ phần các phép gán bị loại bỏ, trong khi `measure` so sánh mất mát kiểm định tại hệ số sức chứa đã cấu hình với một buffer không cắt ngưỡng ($S = n k$, không loại bỏ):

<!--en:f152b65b-->
Tiếp theo, chúng ta nạp `WikiText103` và định nghĩa `small_gpt`, một mô hình `GPT` mức byte 2 khối có độ rộng $d = 128$ dùng mạng FFN đặc khi `capacity_factor=None` và dùng `MoELayer` Top-1 8 chuyên gia trong các trường hợp còn lại, cùng với `freeze_router` cho nhánh đối chứng đóng băng bộ định tuyến:

<!--en:7a6ad75b-->
Hàm điều khiển `balancing_run` huấn luyện một `small_gpt` mới với hệ số sức chứa $\gamma = 1.25$ trong `num_steps=800` dưới chế độ cân bằng được chọn và trả về bản tóm tắt từ `measure`:

<!--en:43f73fe0-->
Chạy hai hạt giống độc lập cho mỗi nhánh trong năm nhánh cân bằng sẽ lập bảng mất mát kiểm định (khi có và không có loại bỏ tại buffer), tải đỉnh của chuyên gia và tỷ lệ loại bỏ:

<!--en:faf6c013-->
Vẽ đồ thị tỷ phần token của các chuyên gia theo thứ hạng lấy trung bình trên cả hai tầng MoE so với đường tham chiếu đồng đều $1/8 = 12.5\%$ giúp trực quan hóa cách cả hai cơ chế cân bằng ngăn chặn hiện tượng sụp đổ định tuyến:

<!--en:178bd4bc-->
Khi không cân bằng (`no balancing`), 3 chuyên gia bận nhất thu hút khoảng $70\%$ tổng số token được định tuyến trong khi chuyên gia nhàn nhất gần như không nhận token nào, và dưới hệ số sức chứa $\gamma = 1.25$ có từ một phần tư đến một phần ba tổng số phép gán bị loại bỏ. Đóng băng bộ định tuyến (`frozen router`) kết thúc ở mức ít lệch hơn đôi chút, nhưng mô hình mới khởi tạo (`initialization`) vốn đã lệch tương đương mô hình không cân bằng, nên ở quy mô này phần lớn độ lệch bắt nguồn từ dữ liệu đầu vào chứ không phải từ phản hồi giữa việc học của chuyên gia và cập nhật bộ định tuyến; hai lần chạy mỗi hàng chưa đủ để tách bạch hai yếu tố đó (Bài tập :exref:`ex_moe-feedback`). Cả mất mát phụ trợ Switch lẫn bộ điều khiển độ lệch không dùng mất mát đều giữ mọi chuyên gia quanh tỷ phần lý tưởng $1/E = 12.5\%$ (chuyên gia bận nhất dưới hai lần mức này, với tối đa vài phần trăm bị loại bỏ tại $\gamma = 1.25$).

<!--en:d9f18bcb-->
## Mô hình ngôn ngữ hỗn hợp chuyên gia

<!--en:dc45bb73-->
### GPT MoE so với GPT đặc có cùng số tham số kích hoạt

<!--en:a5bbc824-->
So sánh mô hình GPT MoE Top-1 gồm 8 chuyên gia đã cân bằng ($N_{\textrm{active}} = 0.43\textrm{M}$, $N_{\textrm{total}} = 2.26\textrm{M}$) với một mô hình GPT đặc có **cùng chính xác số tham số kích hoạt và số FLOP trên mỗi token** ($N_{\textrm{active}} = N_{\textrm{total}} = 0.43\textrm{M}$) qua 6000 bước huấn luyện trên WikiText-103 cho thấy rõ lợi thế IsoFLOP của dung lượng có điều kiện thưa:

<!--en:7cad27bf-->
Huấn luyện hai lần chạy độc lập của cả hai mô hình trong $6{,}000$ bước với mất mát phụ trợ Switch ($\alpha = 0.01$) và đánh giá mất mát kiểm định sau mỗi $250$ bước giúp theo dõi thời điểm mô hình thưa vượt qua mô hình cơ sở đặc:

<!--en:cfcab959-->
Mô hình MoE khởi đầu kém hơn mô hình đặc, vượt lên trong vòng 2000 bước đầu tiên và kết thúc với entropy chéo kiểm định thấp hơn khoảng 0.05 nat ở cùng mức chi phí FLOP trên mỗi token.

<!--en:44ce90f9-->
### Chuyên gia chia mịn và chuyên gia dùng chung trong các mô hình phát hành

<!--en:8ddbd8ab-->
Các họ MoE tiên phong gần đây (:numref:`tab_moe-experts`) tinh chỉnh công thức 8 chuyên gia Top-2 thô của Mixtral 8x7B theo hai hướng (:numref:`fig_moe-fine-grained`):

<!--en:0bb64234-->
1. **Phân đoạn chuyên gia chia mịn:** Tách mỗi chuyên gia trong $E$ chuyên gia toàn độ rộng thành $m$ chuyên gia có độ rộng $w / m$ và định tuyến mỗi token tới $m k$ trong số $m E$ chuyên gia sẽ giữ nguyên cả số tham số lưu trữ lẫn số tham số kích hoạt trong khi mở rộng mạnh số tổ hợp chuyên gia kích hoạt phân biệt, chẳng hạn từ $\binom{16}{2} = 120$ lên $\binom{64}{8} \approx 4.4 \times 10^9$ tại $m = 4$. Các mô hình phát hành còn tiến xa hơn, với $128$–$256$ chuyên gia trong đó $4$–$8$ chuyên gia được kích hoạt, đồng thời làm giảm tỷ phần kích hoạt.

<!--en:173fe92a-->
2. **Chuyên gia dùng chung** :cite:`Dai.Deng.Zhao.ea.2024`: Dành riêng $E_{\textrm{shared}} \ge 1$ chuyên gia hẹp thực thi trên *mọi* token mà không qua định tuyến giúp các chuyên gia dùng chung gánh vác những phép biến đổi ngữ pháp và định dạng phổ biến, để các chuyên gia được định tuyến có thể chuyên môn hóa mà không bị trùng lặp.

<!--en:af320cbc-->
![Ba cách phân bổ cùng một ngân sách tham số chuyên gia. Mỗi ô là một chuyên gia với chiều rộng tỷ lệ với kích thước của nó, và các chuyên gia được tô sáng là những chuyên gia được chọn cho một token. Hàng trên: 16 chuyên gia, mỗi token dùng 2. Hàng giữa: cùng lượng tham số được chia thành 64 chuyên gia có độ rộng bằng một phần tư, mỗi token dùng 8. Hàng dưới: một chuyên gia hẹp trở thành chuyên gia dùng chung mà mọi token đều sử dụng, và mỗi token chọn 7 trong 63 chuyên gia còn lại. Cả ba hàng đều lưu trữ và sử dụng cùng số lượng tham số trên mỗi token.](../img/mdl-transformers-moe-fine.svg)

<!--en:1192adf1-->
:Cấu hình chuyên gia định tuyến của các mô hình ngôn ngữ MoE đã phát hành.

<!--en:09647520-->
| Mô hình | Chuyên gia mỗi tầng ($E$) | Số kích hoạt $k$ | Độ rộng chuyên gia / $d$ | Chuyên gia dùng chung | Tham số lưu trữ / kích hoạt |

<!--en:8775ba36-->
| Mixtral 8x7B :cite:`Jiang.Sablayrolles.Roux.ea.2024` | 8 | 2 | 3.5 | không có | 46.7B / 12.9B = 3.6 |

<!--en:45fd708e-->
| DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` | 256 | 8 | 0.29 | 1 | 671B / 37B = 18 |

<!--en:a43da2b6-->
| Qwen3-235B :cite:`Yang.Li.Yang.ea.2025` | 128 | 8 | 0.38 | không có | 235B / 22B = 11 |

<!--en:477bf832-->
| gpt-oss-120b :cite:`OpenAI.2025` | 128 | 4 | 1.0 | không có | 117B / 5.1B = 23 |

<!--en:30ac03ff-->
## Tóm tắt

<!--en:e431bc08-->
Các tầng **hỗn hợp chuyên gia (MoE)** (:eqref:`eq_moe-layer`) thay một mạng FFN đặc bằng $E$ mạng FFN chuyên gia được định tuyến và chỉ kích hoạt top $k \ll E$ chuyên gia cho mỗi token, qua đó tách rời **tham số lưu trữ $N_{\textrm{total}}$** (dung lượng bộ nhớ) khỏi **tham số kích hoạt $N_{\textrm{active}}$** (số FLOP trên mỗi token). Nếu không cân bằng tải, mức sử dụng chuyên gia bị lệch nặng: phần lớn độ lệch này đã xuất hiện ngay từ lúc khởi tạo, và phản hồi dương giữa bộ định tuyến với các chuyên gia có thể khuếch đại nó thành **sụp đổ định tuyến**, trong khi cả **mất mát phụ trợ Switch** $\mathcal{L}_{\textrm{aux}} = E \sum_e f_e \bar{p}_e$ (:eqref:`eq_moe-aux`) lẫn **độ lệch bộ định tuyến động không dùng mất mát** $b_e \leftarrow b_e + \eta_b \textrm{sign}(1/E - f_e)$ (:eqref:`eq_moe-bias`) đều giữ tải chuyên gia quanh $1/E$. Khi khớp số tham số kích hoạt và số FLOP huấn luyện, mô hình ngôn ngữ MoE đã cân bằng đạt entropy chéo kiểm định thấp hơn GPT đặc. Các kiến trúc MoE trọng số mở gần đây (:numref:`tab_moe-experts`) còn phân đoạn chuyên gia thành các dãy **chia mịn** ($E \in [128, 256], k \in [4, 8]$) để mở rộng khả năng chuyên môn hóa tổ hợp, thường đi kèm một **chuyên gia dùng chung** luôn kích hoạt (:numref:`fig_moe-fine-grained`).

<!--en:2294243a-->
## Bài tập

<!--en:db75659d-->
1. **Gradient bộ định tuyến khi chuẩn hóa lại ở $k = 1$ so với $k > 1$.** Nhiều tầng MoE chuẩn hóa lại các xác suất được chọn bằng tổng của chúng: $g_e(\mathbf{x}) = p_e(\mathbf{x}) / \sum_{j \in T(\mathbf{x})} p_j(\mathbf{x})$.
   1. Hãy chứng minh rằng nếu áp dụng cùng phép chuẩn hóa lại này khi $k = 1$, thì $g_{e^*}(\mathbf{x}) = p_e(\mathbf{x}) / p_e(\mathbf{x}) \equiv 1$ là hằng số, nên $\partial \textrm{MoE}(\mathbf{x}) / \partial \mathbf{W}_r = \mathbf{0}$ và bộ định tuyến không bao giờ nhận được gradient từ mất mát tác vụ.
   2. Hãy kiểm chứng bằng mã nguồn rằng `MoELayer` của chúng ta tránh được vấn đề này nhờ nhân trọng số mỗi chuyên gia được chọn với xác suất thô của nó (tức $g_{e^*}(\mathbf{x}) = p_{e^*}(\mathbf{x})$ như trong Switch Transformer :cite:`fedus2022switch`).
   :exlabel:`ex_moe-router-gradient`

<!--en:e3657d89-->
2. **Giá trị nhỏ nhất và gradient của mất mát phụ trợ Switch.** Xét $\mathcal{L}_{\textrm{aux}} = E \sum_{e=1}^E f_e \bar{p}_e$ (:eqref:`eq_moe-aux`), trong đó $f_e$ được xem là hằng số chặn gradient và $\sum_e \bar{p}_e = 1$.
   1. Hãy tính $\partial \mathcal{L}_{\textrm{aux}} / \partial s_{t,e}$ theo logit định tuyến $s_{t,e} = (\mathbf{x}_t \mathbf{W}_r)_e$ của token $t$, và chứng minh rằng đạo hàm này triệt tiêu khi và chỉ khi mọi tải thực nghiệm bằng nhau ($f_1 = \dots = f_E = 1/E$).
   2. Hãy chứng minh bằng bất đẳng thức Cauchy–Schwarz rằng khi $\bar{p}_e = f_e$ thì $\mathcal{L}_{\textrm{aux}} \ge 1$, dấu bằng xảy ra khi và chỉ khi $f_e = 1/E$, đồng thời tìm giá trị lớn nhất $E$ khi sụp đổ hoàn toàn vào một chuyên gia duy nhất ($f_1 = \bar{p}_1 = 1$).

<!--en:318fbb8d-->
3. **Bóc tách phản hồi dương khỏi độ lệch phân phối đầu vào.** Trong `balancing_run`, hãy so sánh nhánh `frozen router` với `no balancing` tại các bước $100, 200, 400, 800$. Xuất phát từ tỷ phần chuyên gia cao nhất của mô hình mới khởi tạo (vốn đã khoảng một phần ba trong mô hình mức byte của chúng ta), liệu tỷ phần chuyên gia cao nhất của bộ định tuyến khả huấn luyện có dịch xa hơn so với bộ định tuyến đóng băng khi chạy đủ nhiều hạt giống để kết luận hay không, và điều gì sẽ xảy ra nếu khởi tạo toàn bộ các phép chiếu đầu ra `W_2` của chuyên gia bằng không để mọi chuyên gia cho ra kết quả giống hệt nhau ở những bước đầu?
   :exlabel:`ex_moe-feedback`

<!--en:e5a146b3-->
4. **Động lực kích thước bước của bộ điều khiển độ lệch không dùng mất mát.** Hãy chạy `balancing_run` với `bias_rate` $\eta_b \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$ và vẽ đồ thị tỷ phần chuyên gia cao nhất cùng mất mát kiểm định qua các bước huấn luyện. Vì sao kích thước bước điều khiển quá lớn ($\eta_b = 10^{-1}$) lại khiến tải của các chuyên gia dao động từ bước này sang bước khác?
   :exlabel:`ex_moe-bias-controller`

<!--en:41fd2669-->
5. **Hiện tượng quá khớp của MoE trong chế độ dữ liệu siêu nhỏ.** Hãy lặp lại phép so sánh 6000 bước giữa `dense` và `MoE` (:numref:`subsec_moe-gpt`), nhưng giới hạn `data.train` chỉ còn $65{,}536$ byte đầu tiên ($64\textrm{ KB}$) để các mô hình duyệt qua cùng một đoạn văn bản hàng trăm lần. Hãy vẽ cả mất mát huấn luyện lẫn mất mát kiểm định của `dense` và `MoE`: vì sao mô hình MoE $2.26\textrm{M}$ tham số lại ghi nhớ kho ngữ liệu nhỏ nhanh hơn nhiều và bắt đầu quá khớp sớm hơn mô hình đặc $0.43\textrm{M}$ tham số dù cả hai dùng cùng chính xác số FLOP trên mỗi token?
   :exlabel:`ex_moe-data-regime`

<!--en:6fc416a1-->
6. **Chuyên gia dùng chung và độ mịn phân đoạn dưới ngân sách cố định.** Hãy lập trình một `SharedMoELayer` chạy 1 chuyên gia dùng chung luôn kích hoạt có độ rộng $w$ cộng với Top-$k$ trong $E$ chuyên gia định tuyến có độ rộng $w$, rồi so sánh ba cấu hình FFN bên trong `small_gpt` có cùng tổng độ rộng chuyên gia lưu trữ và kích hoạt ($16 \times 170$ lưu trữ, $2 \times 170$ kích hoạt mỗi khối): (a) thô $E = 8, k = 1, w = 340$, (b) trung bình $E = 16, k = 2, w = 170$, và (c) mịn + dùng chung $E_{\textrm{shared}} = 1, E = 15, k = 1, w = 170$. Hãy so sánh mất mát kiểm định của chúng sau 800 bước.
   :exlabel:`ex_moe-granularity`

<!--en:1af279af-->
[Thảo luận](https://d2l.discourse.group/t/36779)

<!--en:273e2ae0-->
Transformer hỗn hợp chuyên gia thưa (MoE)<br>**dung lượng lưu trữ và kích hoạt · định tuyến top-k · buffer sức chứa cố định · mất mát phụ trợ và điều khiển độ lệch · chuyên gia chia mịn và dùng chung**

<!--en:af715f66-->
::: {.slide title="Phá vỡ sự ràng buộc cứng giữa dung lượng và số FLOP"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:27131ec9-->
- **Transformer đặc:** Mọi token đều nhân với mọi ma trận trọng số ($N_{\text{active}} = N_{\text{total}}$).

<!--en:c9350e15-->
- **Hỗn hợp chuyên gia thưa (MoE):** Thay mạng FFN của mỗi khối ($8d^2$ trong $12d^2$ tham số) bằng một dãy gồm $E$ **chuyên gia** FFN song song và chỉ định tuyến mỗi token tới top-$k$ chuyên gia của nó ($1 \le k \ll E$).

<!--en:e552c184-->
- **Quy mô tiên phong:** `DeepSeek-V3` lưu trữ **$671\text{B}$** tham số nhưng chỉ kích hoạt **$37\text{B}$** cho mỗi token.

<!--en:91b963aa-->
::: {.slide title="Định tuyến top-k bên trong tầng hỗn hợp chuyên gia"}

<!--en:77065343-->
[Giải phẫu tầng MoE]{.kicker}

<!--en:2904a6ec-->
- **Bộ định tuyến tuyến tính ($\mathbf{W}_r \in \mathbb{R}^{d \times E}$):** Ánh xạ token $\mathbf{x} \in \mathbb{R}^d$ sang xác suất chuyên gia $\mathbf{p}(\mathbf{x}) = \mathrm{softmax}(\mathbf{x}\mathbf{W}_r) \in \Delta^{E-1}$.

<!--en:9c114451-->
- **Chọn lựa top-$k$ thưa:** Chọn tập chỉ số $\mathcal{T}_k(\mathbf{x}) \subset \{1, \dots, E\}$ gồm $k$ chuyên gia có điểm cao nhất và lập tổng có trọng số:
  $$\mathrm{MoE}(\mathbf{x}) = \sum_{e \in \mathcal{T}_k(\mathbf{x})} p_e(\mathbf{x}) \, \mathrm{FFN}_e(\mathbf{x})$$

<!--en:61921192-->
- **Không tốn tính toán cho chuyên gia không được chọn:** $E - k$ chuyên gia còn lại nằm trong bộ nhớ mà không thực hiện một FLOP nào cho token $\mathbf{x}$.

<!--en:7267810b-->
::: {.slide title="Tham số lưu trữ (N_total) và tham số kích hoạt (N_active)"}

<!--en:90b25bbf-->
[Hạch toán tham số]{.kicker}

<!--en:daa4bf74-->
Trong mô hình MoE $L$ khối có $E$ chuyên gia SwiGLU được định tuyến với độ rộng trung gian $w$ ($3 d w$ trọng số mỗi chuyên gia) và $E_{\text{shared}}$ chuyên gia dùng chung luôn kích hoạt:

<!--en:9636f9fa-->
| Tài nguyên / nút cổ chai | Bị chi phối bởi | Lý do |

<!--en:87c40101-->
| **FLOP huấn luyện và điền trước** | **$N_{\text{active}}$** | Mỗi token chỉ thực thi $k + E_{\text{shared}}$ chuyên gia ($C \approx 6 N_{\text{active}} D$) |

<!--en:778bb19f-->
| **Dung lượng VRAM GPU** | **$N_{\text{total}}$** | Toàn bộ $E + E_{\text{shared}}$ chuyên gia phải nằm trong HBM thiết bị |

<!--en:330811ea-->
| **Băng thông giải mã theo batch** | **$N_{\text{active}} \to N_{\text{total}}$** | Khi kích thước batch $B \gg E/k$, hợp các token chạm tới gần như toàn bộ $E$ chuyên gia |

<!--en:3dc567eb-->
::: {.slide title="Cách bộ định tuyến học qua phép chọn top-k rời rạc"}

<!--en:f575a4a5-->
[Gradient bộ định tuyến]{.kicker}

<!--en:0da5a734-->
- **Cổng khả vi $p_e(\mathbf{x})$:** Với mỗi chuyên gia được chọn $e \in \mathcal{T}_k(\mathbf{x})$, quy tắc dây chuyền lấy đạo hàm qua trọng số vô hướng $p_e(\mathbf{x})$:
  $$\frac{\partial \mathcal{L}}{\partial p_e(\mathbf{x})} = \bigl(\nabla_{\mathrm{MoE}(\mathbf{x})} \mathcal{L}\bigr)^\top \mathrm{FFN}_e(\mathbf{x})$$

<!--en:3ce8554a-->
- **Cạm bẫy chuẩn hóa lại chí mạng khi $k = 1$:** Nếu chuẩn hóa lại khi **$k = 1$**, thì $g_{e^*} = p_{e^*} / p_{e^*} \equiv 1$, làm cho $\partial \mathrm{MoE}(\mathbf{x}) / \partial \mathbf{W}_r = \mathbf{0}$ khiến bộ định tuyến không bao giờ học được.

<!--en:bbbf4e86-->
::: {.slide title="Buffer sức chứa cố định và loại bỏ token"}

<!--en:e69063d2-->
[Điều phối biên dịch tĩnh]{.kicker}

<!--en:83ebf274-->
- **Sức chứa buffer tĩnh $S$ ($\gamma \ge 1$):** Các nhân GPU/TPU biên dịch tĩnh cấp phát một buffer cố định có kích thước $(E, S, d)$ với:
  $$S = \left\lceil \gamma \cdot \frac{n k}{E} \right\rceil$$
  trong đó $\gamma = 1.25$ tạo khoảng đệm dư $25\%$ trên mức tải đồng đều.

<!--en:8af8fa7c-->
- **Tràn buffer và loại bỏ token:** Mọi phép gán có vị trí hàng đợi $\text{rank} \ge S$ đều bị đẩy sang một ô tràn giả và đi nguyên vẹn qua luồng phần dư.

<!--en:672a83d2-->
::: {.slide title="Điều phối vector hóa, SwiGLU theo batch và gom kết quả" only="pytorch"}

<!--en:c6695647-->
[Lập trình MoELayer]{.kicker}

<!--en:43ebfe90-->
`MoELayer.forward` đánh số vị trí hàng đợi của từng token qua tổng tích lũy one-hot, phân tán token vào `buf` (với ô `E * S` làm điểm hút tràn giả), chạy toàn bộ $E$ chuyên gia trong một phép `bmm` theo batch và gom kết quả trở lại:

<!--en:b4d27d1a-->
::: {.slide title="Điều phối vector hóa, SwiGLU theo batch và gom kết quả" only="jax"}

<!--en:c6695647-2-->
[Lập trình MoELayer]{.kicker}

<!--en:ea3ed559-->
`MoELayer.__call__` đánh số vị trí hàng đợi của từng token qua tổng tích lũy one-hot, phân tán token vào `buf` (`mode='drop'` bỏ qua ô ngoài biên `E * S`), chạy song song toàn bộ $E$ chuyên gia và gom kết quả (`mode='fill', fill_value=0`):

<!--en:5088346f-->
::: {.slide title="Gắn MoELayer vào TransformerBlock"}

<!--en:c6695647-3-->
[Lập trình MoELayer]{.kicker}

<!--en:a9080f6a-->
::: {.slide title="Vì sao xảy ra định tuyến mất cân bằng: độ lệch và phản hồi"}

<!--en:cb26526d-->
[Sụp đổ định tuyến]{.kicker}

<!--en:fbf5fe9d-->
- **1. Độ lệch phân phối đầu vào ($t = 0$):** Các byte xuất hiện dày (`' '` chiếm $18.9\%$ WikiText-103, vượt quá $\gamma / E = 15.6\%$) và biểu diễn trung bình chung đẩy các logit ban đầu về phía 1–2 chuyên gia.

<!--en:5ab3ab07-->
- **2. Phản hồi dương kiểu giàu càng giàu thêm:** Các chuyên gia bận nhất nhận nhiều cập nhật gradient hơn, giảm mất mát nhanh hơn và được $\nabla_{\mathbf{W}_r}\mathcal{L}$ thưởng bằng $p_e(\mathbf{x})$ cao hơn, có thể bỏ lại các chuyên gia nhàn rỗi với quá ít token để học.

<!--en:6c9e9e07-->
::: {.slide title="Giải pháp 1: mất mát cân bằng tải phụ trợ Switch"}

<!--en:be4be804-->
[Cân bằng bằng mất mát phụ trợ]{.kicker}

<!--en:2e72ebb6-->
- Switch Transformer (Fedus và cộng sự, 2022) cộng thêm số hạng phạt phụ trợ $\alpha \mathcal{L}_{\text{aux}}$ ($\alpha = 0.01$):
  $$\mathcal{L}_{\mathrm{aux}} = E \sum_{e=1}^{E} f_e \, \bar{p}_e$$

<!--en:269efbe3-->
- Vì $f_e$ chặn gradient còn $\bar{p}_e$ khả vi, $\partial \mathcal{L}_{\text{aux}} / \partial \bar{p}_e = E f_e$ ép giảm các chuyên gia quá tải ($f_e > 1/E$), đạt cực tiểu $\mathcal{L}_{\text{aux}} = 1$ khi định tuyến đồng đều.

<!--en:6e564aec-->
::: {.slide title="Giải pháp 2: điều khiển độ lệch bộ định tuyến động không dùng mất mát"}

<!--en:10321f9c-->
[Cân bằng không dùng mất mát]{.kicker}

<!--en:89ca26c4-->
- **Bộ điều khiển độ lệch không dùng mất mát của DeepSeek-V3 (Wang và cộng sự, 2024):**
  $$\mathcal{T}_k(\mathbf{x}) = \operatorname{argtop}_k\bigl(\mathbf{p}(\mathbf{x}) + \mathbf{b}\bigr), \qquad b_e \leftarrow b_e + \eta_b \, \mathrm{sign}\!\left(\frac{1}{E} - f_e\right)$$

<!--en:5e3ccfba-->
- *Chỉ* dịch ngưỡng chọn của $\operatorname{argtop}_k$ trong khi giữ nguyên các trọng số cổng $p_e(\mathbf{x})$ trong $\sum_{e \in \mathcal{T}_k} p_e(\mathbf{x})\,\mathrm{FFN}_e(\mathbf{x})$ hoàn toàn không chệch (không gây nhiễu gradient).

<!--en:d41c67a5-->
::: {.slide title="So sánh năm chế độ định tuyến trên WikiText-103"}

<!--en:76b1be05-->
[Nghiên cứu cắt bỏ về cân bằng tải]{.kicker}

<!--en:d448e109-->
Huấn luyện mô hình GPT mức byte Top-1 gồm 2 khối, 8 chuyên gia ($d = 128, \gamma = 1.25$) trong $800$ bước trên năm cấu hình định tuyến (mỗi cấu hình hai hạt giống):

<!--en:060e7293-->
- **Không cân bằng và lệch ban đầu:** Cả `initialization` lẫn `no balancing` đều gửi $2.4\text{--}3.9\times$ mức chia đều ($30\%\text{--}49\%$ tổng số token) tới chuyên gia bận nhất và làm rơi **$20\%\text{--}36\%$** số phép gán.

<!--en:acd2e83c-->
- **Cả hai giải pháp đều khắc phục sụp đổ:** Cả `auxiliary loss` ($\alpha = 0.01$) lẫn `bias controller` ($\eta_b = 0.01$) đều giữ chuyên gia bận nhất dưới $2\times$ tỷ phần lý tưởng, chỉ làm rơi tối đa vài phần trăm phép gán và giảm mất mát kiểm định khoảng **$0.1\text{--}0.25\text{ nats/byte}$**.

<!--en:83d09c9d-->
::: {.slide title="Trực quan hóa tỷ phần tải chuyên gia giữa các phương pháp"}

<!--en:b9b5f205-->
[Phân phối tải]{.kicker}

<!--en:f83096b3-->
- **Tỷ phần chuyên gia đã sắp xếp (từ chuyên gia bận nhất số 1 đến nhàn nhất số 8):** Dưới `no balancing` (`C0`), 3 chuyên gia đầu chiếm khoảng $70\%$ số token trong khi chuyên gia nhàn nhất gần như không nhận được gì.

<!--en:1703a36c-->
- **Sử dụng đồng đều ($1/8 = 12.5\%$):** Cả mất mát phụ trợ Switch (`C1`) lẫn bộ điều khiển độ lệch không dùng mất mát (`C2`) đều bám sát đường ngang màu đen của mức sử dụng đồng đều $12.5\%$ trên cả 8 chuyên gia.

<!--en:8142aabb-->
::: {.slide title="Thiết lập IsoFLOP: MoE 8 chuyên gia so với GPT đặc tương đương"}

<!--en:0be646cb-->
[Thiết lập chuẩn đối sánh có kiểm soát]{.kicker}

<!--en:46779968-->
Liệu dung lượng có điều kiện thưa có vượt qua Transformer đặc ở **cùng chính xác số tham số kích hoạt và số FLOP trên mỗi token**? Ta so sánh GPT đặc 2 khối với GPT MoE Top-1 8 chuyên gia ($\gamma = 2$) qua $6{,}000$ bước ($49\text{M}$ byte):

<!--en:3865b339-->
- **Khối lượng tính toán kích hoạt giống hệt ($0.43\text{M}$ tham số kích hoạt/token):** Mỗi token thực thi đúng cùng số phép nhân ma trận chú ý và FFN ở cả hai mô hình.

<!--en:9ebf95a8-->
- **Dung lượng tham số lưu trữ gấp $5.3\times$:** Mô hình MoE lưu trữ $2.26\text{M}$ tham số ($8$ FFN chuyên gia mỗi tầng thay vì $1$) đồng thời dùng hệ số sức chứa $\gamma = 2$ để các đợt bùng phát byte phổ biến lúc đầu không bao giờ làm rơi phép gán.

<!--en:1b75025a-->
::: {.slide title="MoE vượt qua GPT đặc ở cùng số FLOP kích hoạt"}

<!--en:b8b7c7a0-->
[Đường cong học IsoFLOP]{.kicker}

<!--en:e2a002ac-->
- **Độ trễ khởi động ban đầu (bước $0\text{--}1{,}500$):** Mô hình MoE khởi đầu hơi chậm hơn vì mỗi chuyên gia trong $8$ chuyên gia chỉ nhận $\sim 1/8$ số cập nhật gradient mỗi bước và đầu ra của nó bị co tỷ lệ theo $p_e(\mathbf{x}) \approx 1/8$.

<!--en:672714c0-->
- **Điểm giao cắt và mức cải thiện $\sim 0.05\text{-nat}$:** Trong vòng $2{,}000$ bước đầu tiên, các chuyên gia chuyên môn hóa vượt qua FFN đặc và kết thúc **thấp hơn $0.05\text{ nats/byte}$** trên các hạt giống – ngang với mức lợi ích khi tăng gấp ba số FLOP của mô hình đặc.

<!--en:13d5aabe-->
::: {.slide title="Phân đoạn chuyên gia chia mịn và chuyên gia dùng chung"}

<!--en:e7ab229e-->
[Thiết kế MoE hiện đại]{.kicker}

<!--en:96680bd3-->
- **1. Phân đoạn chia mịn (DeepSeekMoE, Dai và cộng sự, 2024):** Tách $E = 16$ chuyên gia toàn độ rộng ($k = 2$) thành $m E = 64$ chuyên gia độ rộng một phần tư ($m k = 8$) giữ nguyên cả tham số lưu trữ lẫn kích hoạt trong khi nâng số tổ hợp kích hoạt từ $\binom{16}{2} = 120$ lên $\binom{64}{8} \approx 4.4 \times 10^9$.

<!--en:9777922c-->
- **2. Chuyên gia dùng chung luôn kích hoạt:** Dành riêng $E_{\text{shared}} \ge 1$ chuyên gia chạy trên *mọi* token giúp hấp thụ các phép biến đổi cú pháp phổ biến để các chuyên gia định tuyến tránh dư thừa.

<!--en:0fb83113-->
::: {.slide title="Cấu hình chuyên gia của các mô hình MoE trọng số mở tiên phong"}

<!--en:3ec0f888-->
[So sánh các mô hình tiên phong]{.kicker}

<!--en:d27b198d-->
- **Định tuyến thô (Mixtral 8x7B, 2024):** $E = 8$ chuyên gia toàn độ rộng, kích hoạt top-$2$ ($47\text{B}$ tổng / $13\text{B}$ kích hoạt, tỷ số dung lượng $3.6\times$).

<!--en:a603e28f-->
- **Chuyên gia chia mịn (Qwen3, DeepSeek-V3, gpt-oss):** $128\text{--}256$ chuyên gia hẹp ($w/d \in [0.29, 1.0]$) với định tuyến top-$4$ hoặc top-$8$ đạt **tỷ số dung lượng lưu trữ trên kích hoạt $11\times\text{--}23\times$**; DeepSeek-V3 bổ sung thêm một chuyên gia dùng chung.

<!--en:ea4ae731-->
::: {.slide title="Kiểm tra khái niệm: dung lượng MoE, mất mát và ngân sách dữ liệu"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:7c4e6378-->
Hãy thực hiện ba phép tính thiết kế MoE sau:

<!--en:0dbfb6ae-->
1. **Tỷ phần chuyên gia kích hoạt:** Một tầng có $E = 64$ chuyên gia định tuyến độ rộng $w$, kích hoạt $k = 6$ chuyên gia mỗi token và bao gồm $E_{\text{shared}} = 2$ chuyên gia dùng chung luôn kích hoạt có cùng độ rộng $w$. Tỷ phần tham số chuyên gia của tầng được thực thi cho một token đơn lẻ là bao nhiêu?

<!--en:01eade3f-->
2. **Tính mất mát phụ trợ Switch:** Trong một tầng $4$ chuyên gia ($E = 4$), một minibatch định tuyến $50\%$ số ô tới chuyên gia 1 ($f_1 = \bar{p}_1 = 1/2$) và $1/6$ tới mỗi chuyên gia trong các chuyên gia 2, 3 và 4 ($f_e = \bar{p}_e = 1/6$). Giá trị $\mathcal{L}_{\text{aux}} = E \sum_{e=1}^4 f_e \bar{p}_e$ bằng bao nhiêu?

<!--en:76c26a90-->
3. **Số token mỗi chuyên gia nhìn thấy:** Trong lượt chạy WikiText-103 gồm $6{,}000$ bước ($64 \times 128 = 8{,}192$ byte/bước), có bao nhiêu byte huấn luyện đi qua mạng FFN đặc so với từng chuyên gia đã cân bằng của tầng MoE Top-1 8 chuyên gia?

<!--en:557b98b6-->
**Đáp án:**

<!--en:0d4880a8-->
1. **$(k + E_{\text{shared}}) / (E + E_{\text{shared}}) = (6 + 2) / (64 + 2) = 8 / 66 \approx \mathbf{12.1\%}$** (cộng thêm ma trận định tuyến gọn nhẹ $d \times 64$).

<!--en:8f149bd5-->
2. **$\mathcal{L}_{\text{aux}} = 4 \times \bigl(\frac{1}{2}\cdot\frac{1}{2} + 3 \cdot \frac{1}{6}\cdot\frac{1}{6}\bigr) = 4 \times \bigl(\frac{1}{4} + \frac{1}{12}\bigr) = 4 \times \frac{1}{3} \approx \mathbf{1.333}$** (cao hơn mức cực tiểu cân bằng $1.000$).

<!--en:8e804441-->
3. **$6{,}000 \times 8{,}192 \approx \mathbf{49.2\text{M}\text{ bytes}}$** đi qua FFN đặc, trong khi mỗi chuyên gia Top-1 chỉ nhìn thấy $49.2\text{M} / 8 \approx \mathbf{6.1\text{M}\text{ bytes}}$ – lý giải vì sao MoE quá khớp rất nhanh trên tập dữ liệu nhỏ và đòi hỏi kho ngữ liệu tiền huấn luyện lớn.

<!--en:98a07d21-->
::: {.slide title="Tóm tắt: Transformer hỗn hợp chuyên gia thưa"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:b3f25dfb-->
- **Tính toán có điều kiện top-$k$:** $\mathrm{MoE}(\mathbf{x}) = \sum_{e \in \mathcal{T}_k(\mathbf{x})} p_e(\mathbf{x})\,\mathrm{FFN}_e(\mathbf{x})$ tách rời dung lượng lưu trữ $N_{\text{total}}$ khỏi số FLOP trên mỗi token $N_{\text{active}}$.

<!--en:c795ea8c-->
- **Buffer tĩnh và cân bằng tải:** Sức chứa cố định $S = \lceil \gamma n k / E \rceil$ kết hợp mất mát phụ trợ Switch hoặc điều khiển độ lệch động không dùng mất mát $b_e$.

<!--en:b0be0b78-->
- **Chuyên gia chia mịn:** Tách $E \to mE, k \to mk$ là khuôn mẫu của các MoE tiên phong; DeepSeek-V3 bổ sung thêm chuyên gia dùng chung.
