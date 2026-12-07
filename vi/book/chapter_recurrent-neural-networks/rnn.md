<!--en:2e3dfeff-->
# Mạng nơ-ron hồi tiếp

<!--en:9010c297-->
Các mô hình ngôn ngữ dựa trên đếm của :numref:`sec_language-model` dự đoán mỗi token chỉ từ một cửa sổ ngắn gồm vài token liền trước. Mô hình trigram chỉ lấy điều kiện trên hai token đứng ngay trước; mọi thông tin xuất hiện sớm hơn trong văn bản đều không có chút ảnh hưởng nào tới dự đoán của nó. Việc đơn thuần nới rộng cửa sổ nhanh chóng đụng phải bức tường giới hạn: một bảng đếm trải qua 20 token BPE sẽ phải theo dõi $1024^{20} \approx
10^{60}$ ngữ cảnh, và ngay cả một mạng nơ-ron đọc cửa sổ cố định gồm $m$ vector embedding token ghép nối :cite:`Bengio.Ducharme.Vincent.ea.2003` cũng hoàn toàn mù trước bất kỳ token nào lùi xa từ $m + 1$ bước trở lên trong khi số lượng tham số tăng tuyến tính theo $m$.

<!--en:c144152d-->
Trong :numref:`sec_sequence`, chúng ta đã giới thiệu một hướng tiếp cận khác biệt về bản chất: mô hình tự hồi quy *tiềm ẩn* nén toàn bộ lịch sử vào một vector *trạng thái ẩn* kích thước cố định $\mathbf{h}_{t-1}$ rồi dự đoán token kế tiếp từ bản tóm lược đó,

<!--en:41496a8b-->
Dưới hệ thức truy hồi này, chi phí tính toán trên mỗi bước luôn không đổi cho dù tiền tố dài tới đâu. Một *mạng nơ-ron hồi tiếp* (RNN) tham số hóa hàm chuyển trạng thái $g$ bằng một tầng mạng nơ-ron chia sẻ chung bộ trọng số qua mọi bước thời gian :cite:`elman1990finding`. (Lưu ý rằng *trạng thái ẩn* được truyền qua các bước thời gian khác với *tầng ẩn* truyền thẳng nằm giữa đầu vào và đầu ra trong phạm vi một bước đơn lẻ.) Trong mục này, ta thiết lập công thức mô hình ngôn ngữ RNN, kiểm đếm số tham số cùng khối lượng tính toán, đồng thời lập trình mô hình cả từ đầu lẫn bằng các tầng bậc cao của framework trên *The Time Machine*.

<!--en:f018dd4c-->
## Mạng nơ-ron hồi tiếp có trạng thái ẩn

<!--en:12c00de7-->
Cách dễ hiểu nhất để tiếp cận RNN là bắt đầu từ mạng MLP một tầng ẩn (:numref:`sec_mlp`) rồi bổ sung thêm một kết nối hồi tiếp. Cho một minibatch gồm $b$ mẫu với $d$ đặc trưng mỗi mẫu, $\mathbf{X} \in \mathbb{R}^{b \times d}$ (ta dùng $b$ cho kích thước batch xuyên suốt chương này vì $n$ đã dùng để chỉ bậc $n$-gram), một tầng ẩn thông thường có hàm kích hoạt $\phi$ tính

<!--en:cf3f1e54-->
với $\mathbf{W}_{\textrm{xh}} \in \mathbb{R}^{d \times h}$ và $\mathbf{b}_\textrm{h} \in \mathbb{R}^{1 \times h}$, nối tiếp bởi phép chiếu đầu ra $\mathbf{O} = \mathbf{H} \mathbf{W}_{\textrm{hq}} +
\mathbf{b}_\textrm{q}$ sang $q$ giá trị logit.

<!--en:84910a69-->
Bây giờ giả sử ta nhận vào một chuỗi các đầu vào minibatch $\mathbf{X}_t \in \mathbb{R}^{b \times d}$ đánh chỉ số theo bước thời gian $t$. Để biểu diễn ẩn ghi nhớ được các bước trước đó, ta đưa trạng thái ẩn của bước trước $\mathbf{H}_{t-1} \in \mathbb{R}^{b \times h}$ quay trở lại tầng thông qua ma trận trọng số hồi tiếp $\mathbf{W}_{\textrm{hh}} \in \mathbb{R}^{h \times h}$:

<!--en:fffc2b34-->
Vì cùng năm tensor tham số ($\mathbf{W}_{\textrm{xh}}$, $\mathbf{W}_{\textrm{hh}}$, $\mathbf{b}_\textrm{h}$ ở tầng hồi tiếp và $\mathbf{W}_{\textrm{hq}}$, $\mathbf{b}_\textrm{q}$ ở tầng đầu ra) được tái sử dụng tại mọi bước (khởi đầu từ $\mathbf{H}_0 = \mathbf{0}$), tổng số tham số hoàn toàn độc lập với độ dài chuỗi (:numref:`fig_rnn`). Khi nhìn ở dạng trải phẳng theo thời gian, một mạng RNN chạy qua $T$ bước chính là một mạng truyền thẳng sâu $T$ tầng mà tất cả các tầng đều chia sẻ chung trọng số.

<!--en:f8fdb8bc-->
![Mạng RNN có trạng thái ẩn được trải ra qua ba bước thời gian liên tiếp. Cùng một bộ trọng số được tái sử dụng ở mọi bước.](../img/mdl-rnn-unfolded.svg)

<!--en:fbe99ae0-->
Hãy lưu ý rằng tổng của hai tích ma trận trong :eqref:`rnn_h_with_state` đúng bằng một tích ma trận duy nhất giữa các đầu vào ghép ngang và các trọng số xếp chồng dọc:

<!--en:cc9a3656-->
Tuy vậy, các thư viện vẫn tách riêng hai tích này bởi trong quá trình huấn luyện toàn bộ đầu vào $\mathbf{X}_1, \ldots, \mathbf{X}_T$ đều đã biết trước, cho phép gom phép nhân $\mathbf{X}_t \mathbf{W}_{\textrm{xh}}$ trên cả $T$ bước ra ngoài vòng lặp thời gian tuần tự (Bài tập :exref:`ex_rnn-input-product`).

<!--en:6077e457-->
Hơn nữa, trạng thái hồi tiếp giải quyết được những tác vụ bất khả thi đối với *mọi* mô hình cửa sổ cố định, chẳng hạn báo cáo ở từng bước xem tổng số bit một đã gặp trong dòng bit là chẵn hay lẻ (bài toán tính chẵn lẻ): đảo một bit nằm xa hơn bất kỳ độ dài cửa sổ cố định $m$ nào sẽ đảo ngược tính chẵn lẻ thực tế mà vẫn giữ nguyên $m$ bit cuối cùng, trong khi một trạng thái hồi tiếp chỉ gồm hai nút theo dõi chính xác tính chẵn lẻ trên độ dài tùy ý.

<!--en:b147e31d-->
### Bộ nhớ hằng số trên mỗi bước

<!--en:429d7ff0-->
Vì việc tính $\mathbf{H}_t$ chỉ đòi hỏi $\mathbf{H}_{t-1}$ và $\mathbf{X}_t$, cả bộ nhớ lẫn khối lượng tính toán trên mỗi bước đều giữ nguyên không đổi bất kể độ dài chuỗi: với $h = 128$ nút ẩn kiểu `float32`, trạng thái của một chuỗi chỉ chiếm vỏn vẹn 512 byte dù mô hình vừa đọc mười token hay một triệu token. Dung lượng hằng số đó đồng thời cũng là một nút thắt cổ chai *có tổn hao* nội tại: mọi chi tiết cần nhớ từ tiền tố đều phải chui lọt qua 512 byte ấy, trái ngược với *cơ chế chú ý* (:numref:`chap_attention`) vốn lưu giữ biểu diễn của từng token quá khứ với chi phí tăng theo độ dài chuỗi.

<!--en:4279b8d5-->
### Mô hình ngôn ngữ RNN và teacher forcing

<!--en:3389c387-->
Một mô hình ngôn ngữ RNN tiêu thụ một định danh token ở mỗi bước và dự đoán phân phối xác suất cho token kế tiếp trên toàn bộ $q = |\mathcal{V}|$ mục từ vựng (:numref:`fig_rnn_train`). Tại bước $t$, $b$ định danh token trong minibatch tra cứu các hàng tương ứng trong bảng embedding khả học $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ để tạo thành $\mathbf{X}_t \in \mathbb{R}^{b \times d}$ (về mặt toán học tương đương hệt với phép nhân ma trận one-hot cỡ $b \times |\mathcal{V}|$ với $\mathbf{E}$, nhưng không cần khởi tạo hay nhân với các số không). Tầng hồi tiếp cập nhật $\mathbf{H}_t$, rồi $\textrm{softmax}(\mathbf{O}_t)$ xác định $P(x_{t+1} \mid x_{\leq t})$ trong phân tích quy tắc dây chuyền $P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t})$ (:numref:`sec_language-model`).

<!--en:b0e9b03b-->
![Mô hình ngôn ngữ RNN được huấn luyện theo teacher forcing trên các token BPE của *The Time Machine*. Chuỗi mục tiêu là chuỗi đầu vào dịch về trước một token, nhờ đó mỗi bước được huấn luyện để dự đoán token kế tiếp.](../img/mdl-rnn-lm-shift.svg)

<!--en:203596c9-->
Các tham số và phép toán dấu phẩy động nằm tập trung ở đâu? Xét bộ từ vựng BPE gồm $|\mathcal{V}| = 1{,}027$ định danh (1024 token BPE cộng ba token đặc biệt), độ rộng embedding $d = 64$ và kích thước ẩn $h = 128$:

<!--en:807410e2-->
| thành phần | kích thước | số tham số |

<!--en:9e14a303-->
| bảng embedding $\mathbf{E}$ | $1{,}027 \times 64$ | 65 728 |

<!--en:d1984a18-->
| trọng số đầu vào $\mathbf{W}_\textrm{xh}$ | $64 \times 128$ | 8192 |

<!--en:85ba896f-->
| trọng số hồi tiếp $\mathbf{W}_\textrm{hh}$ | $128 \times 128$ | 16 384 |

<!--en:2d30135b-->
| hệ số điều chỉnh ẩn $\mathbf{b}_\textrm{h}$ | $128$ | 128 |

<!--en:ce6928fb-->
| trọng số đầu ra $\mathbf{W}_\textrm{hq}$ | $128 \times 1{,}027$ | 131 456 |

<!--en:6f1afec4-->
| hệ số điều chỉnh đầu ra $\mathbf{b}_\textrm{q}$ | $1{,}027$ | 1027 |

<!--en:d15b68cc-->
| tổng cộng | | 222 915 |

<!--en:0b77848c-->
Tầng hồi tiếp chỉ chiếm vỏn vẹn 24 704 tham số (11% mô hình) và $24{,}576$ phép nhân-cộng mỗi token, trong khi tầng embedding và tầng đầu ra cỡ bằng từ vựng nắm giữ tới 89% số tham số và riêng phép chiếu đầu ra đã tốn $128 \cdot 1{,}027 = 131{,}456$ phép nhân-cộng.

<!--en:7d5acca7-->
Trong lúc huấn luyện, đầu vào ở mọi bước luôn là token *thực tế* lấy từ kho ngữ liệu bất kể mô hình đã dự đoán gì ở bước liền trước – chế độ này được gọi là *teacher forcing*. Vì toàn bộ đầu vào thực trong một cửa sổ đều biết trước, mất mát entropy chéo của cả cửa sổ (logarit của perplexity) được tính gọn trong một lượt truyền xuôi duy nhất. Tuy nhiên, khi chuyển sang sinh văn bản, mỗi token được lấy mẫu hoặc chọn tham lam lại được đưa ngược vào làm đầu vào tiếp theo, khiến chuỗi cuộn phải tự gánh lỗi của chính nó hệt như bài toán dự báo sóng sin nhiều bước trong :numref:`sec_sequence`.

<!--en:6e98ae08-->
## Lập trình mô hình ngôn ngữ RNN từ đầu

<!--en:8dfc2025-->
Bây giờ ta lập trình từ đầu ba thành phần của mô hình ngôn ngữ này gồm ô hồi tiếp, phép tra cứu embedding và tầng đầu ra.

<!--en:a5af1e41-->
### Ô hồi tiếp

<!--en:d8506adb-->
Lớp `RNNScratch` lưu giữ các tham số của :eqref:`rnn_h_with_state` với $\phi = \tanh$. Ta rút $\mathbf{W}_{\textrm{xh}}$ và $\mathbf{W}_{\textrm{hh}}$ từ $\mathcal{N}(0, \sigma^2)$ với $\sigma = 0.01$ và khởi tạo $\mathbf{b}_\textrm{h}$ bằng không. Ở thang đo này, bán kính phổ của $\mathbf{W}_{\textrm{hh}}$ xấp xỉ $\sigma\sqrt{h} \approx 0.11$, nên một ô chưa huấn luyện sẽ làm suy giảm nhanh trạng thái quá khứ và nhường cho quá trình huấn luyện nuôi lớn các trọng số hồi tiếp tại những nơi cần thiết.

<!--en:cc37ae95-->
Mỗi trọng số nhận một đối tượng khởi tạo riêng. Một bộ khởi tạo Keras không gắn hạt giống sẽ trả về cùng một dãy giá trị ở mỗi lần gọi, nên nếu dùng chung một bộ khởi tạo thì các hàng đầu của $\mathbf{W}_{\textrm{hh}}$ sẽ trở thành bản sao y hệt của $\mathbf{W}_{\textrm{xh}}$.

<!--en:5dff0e62-->
Lượt truyền xuôi lặp dọc theo trục thời gian đứng đầu của `inputs` có kích thước (`num_steps`, `batch_size`, `num_inputs`), tự khởi tạo trạng thái ẩn bằng toàn số không khi không được truyền vào, rồi trả về danh sách toàn bộ trạng thái ẩn qua từng bước kèm theo trạng thái cuối cùng.

<!--en:243cb09c-->
Phiên bản MXNet đọc giá trị của các tham số thông qua `data()`, cả tại đây lẫn trong mô hình ngôn ngữ bên dưới.

<!--en:e8fdd30b-->
Khi bước huấn luyện được biên dịch, vòng lặp Python bị trải ra thành mỗi bước thời gian một bản sao của ô nhớ, khiến thời gian biên dịch tăng theo số bước. Bản lập trình súc tích ở cuối mục này dùng `nnx.RNN` để chạy ô nhớ bên dưới `jax.lax.scan` và chỉ phải biên dịch đúng một lần.

<!--en:90fb5dcf-->
Để kiểm chứng kích thước của ô hồi tiếp, trước hết ta chạy truyền xuôi `RNNScratch` trên một minibatch giả `X` có kích thước `(num_steps, batch_size, num_inputs)`.

<!--en:0690ee4a-->
Tiếp đó ta định nghĩa hàm trợ giúp `check_shape` (được tái sử dụng xuyên suốt các chương sau) nhằm xác nhận rằng việc xếp chồng `outputs` tạo ra `(num_steps, batch_size, num_hiddens)` còn `state` có kích thước `(batch_size, num_hiddens)`.

<!--en:6cc5196a-->
### Tầng embedding và tầng đầu ra

<!--en:4bf033dd-->
`RNNLMScratch` bọc một ô hồi tiếp `rnn` cùng bảng embedding `E` và phép chiếu đầu ra (`W_hq`, `b_q`), kèm các tỷ lệ dropout tùy chọn trên embedding và trạng thái ẩn. Các hàng embedding được khởi tạo từ $\mathcal{N}(0, 1)$ (tương ứng với đầu vào one-hot thang đo đơn vị), trong khi trọng số đầu ra dùng thang đo $\sigma = 0.01$ cùng hệ số điều chỉnh bằng không để mô hình chưa huấn luyện sinh ra các logit gần bằng không và đạt perplexity ban đầu xấp xỉ $|\mathcal{V}|$. Kế thừa từ `d2l.Classifier` cung cấp sẵn hàm mất mát entropy chéo trung bình, và việc ghi đè `validation_step` ghi lại trực tiếp giá trị mất mát đó để khi lấy hàm mũ ta thu được perplexity kiểm định.

<!--en:3dc8aab1-->
Vì bộ nạp dữ liệu trả về các minibatch có kích thước (`batch_size`, `num_steps`), phương thức `embedding` chuyển vị các định danh token trước khi truy xuất `E`, trả về tensor kích thước (`num_steps`, `batch_size`, `num_inputs`) có trục đứng đầu là thời gian.

<!--en:53e82fb3-->
`output_layer` xếp chồng các trạng thái từng bước thành kích thước (`batch_size`, `num_steps`, `num_hiddens`) rồi áp dụng phép chiếu đầu ra dùng chung chỉ bằng một tích ma trận theo batch duy nhất, còn `forward` nối chuỗi bước tra cứu embedding, dropout, ô hồi tiếp và phép chiếu đầu ra.

<!--en:5a7fd894-->
Truyền một minibatch giả chứa chỉ số token có kích thước `(batch_size, num_steps)` đi qua `RNNLMScratch` xác nhận rằng tensor logit trả về `outputs` mang kích thước `(batch_size, num_steps, vocab_size)`.

<!--en:603cdb6a-->
## Gọt gradient

<!--en:22d48032-->
Vì mạng RNN khi trải ra áp dụng lặp lại cùng một ma trận Jacobi chuyển tiếp qua $T$ bước, gradient có thể co nhỏ hoặc phình to theo hàm mũ cùng $T$ (:numref:`sec_bptt`). Một cú vọt gradient đột ngột sẽ xê dịch tham số đi một khoảng cách Euclid bằng $\eta\|\mathbf{g}\|$, bắn vọt ra khỏi miền cục bộ nơi xấp xỉ Taylor bậc nhất còn hiệu lực và phá hỏng thành quả của hàng chục bước cập nhật chỉ trong một lần nhảy. Thay vì phải ép nhỏ $\eta$ trên toàn quá trình, kỹ thuật *gọt gradient* chặn trần chuẩn gradient toàn cục (tính gộp trên toàn bộ tham số của mô hình) tại ngưỡng $\theta$ bằng cách chiếu $\mathbf{g}$ lên hình cầu bán kính $\theta$:

<!--en:39f3c49c-->
Một vector gradient dài hơn $\theta$ sẽ bị co ngắn lại về đúng độ dài $\theta$ mà không làm đổi hướng, còn vector nào ngắn hơn thì được giữ nguyên (:numref:`fig_grad-clipping`).

<!--en:4b7d5c77-->
![Gọt gradient dưới góc nhìn phép chiếu lên hình cầu bán kính $\theta$. Gradient dài $\mathbf{g}$ được co giãn về độ dài $\theta$ dọc theo chính phương của nó, còn gradient $\mathbf{g}'$ nằm sẵn bên trong hình cầu được giữ nguyên.](../img/mdl-rnn-grad-clipping.svg)

<!--en:456e09f6-->
Bất cứ khi nào `gradient_clip_val` nhận giá trị dương, `d2l.Trainer` (:numref:`sec_oo-design`) đều áp dụng :eqref:`eq_grad_clipping` ngay sau bước lan truyền ngược và trước bước cập nhật của bộ tối ưu hóa.

<!--en:3b9ad0e3-->
Phương thức dưới đây co giãn trực tiếp tại chỗ gradient của từng tham số.

<!--en:e02a2032-->
Phương thức dưới đây trả về các gradient (có thể đã được co giãn) để bước huấn luyện biên dịch chuyển tiếp cho bộ tối ưu hóa.

<!--en:d1945d90-->
Bộ huấn luyện trên JAX cập nhật tham số bằng một phép biến đổi optax bên trong bước huấn luyện đã biên dịch, nên thao tác gọt gradient cũng được đặt ngay tại đó: `prepare_optimizer` biến `clip_gradients` thành một phép biến đổi optax và mắc nối tiếp nó ngay phía trước bộ tối ưu hóa của mô hình.

<!--en:e1f67b84-->
## Huấn luyện và đánh giá

<!--en:cfd7668e-->
`d2l.TimeMachine` (:numref:`sec_language-model`) mã hóa 65 741 token BPE của cuốn tiểu thuyết và sinh ra các minibatch gồm những cửa sổ chồng lấn dài $T = 32$ – gồm 50 000 cửa sổ cho huấn luyện và 5000 cửa sổ cho kiểm định, ngăn cách bởi khoảng đệm 32 cửa sổ để không có token kiểm định nào xuất hiện làm nhãn mục tiêu lúc huấn luyện. Vì mỗi cửa sổ đều xuất phát từ $\mathbf{H}_0 = \mathbf{0}$, quá trình lan truyền ngược bị *cắt xén* ở phạm vi 32 bước (:numref:`sec_bptt`).

<!--en:f721ac6e-->
### Mô hình cơ bản và vai trò của gọt gradient

<!--en:c57174fa-->
Trước tiên ta khởi tạo mô hình cơ sở gồm 222 915 tham số ($d = 64$, $h = 128$, không dùng dropout) với tốc độ học SGD $\eta = 4$.

<!--en:ee526c68-->
Trước khi bắt đầu huấn luyện, ta lưu lại một bản sao NumPy của ma trận embedding khởi tạo ngẫu nhiên `model.E` vào `E_init` để đo xem SGD dịch chuyển nó đi được bao xa.

<!--en:5d567f25-->
Kế tiếp, ta đánh giá perplexity kiểm định ban đầu `ppl_init` của mô hình chưa huấn luyện, rồi huấn luyện `model` trong 10 epoch kèm gọt gradient tại `gradient_clip_val=1`.

<!--en:949ad032-->
Lấy hàm mũ của giá trị mất mát entropy chéo kiểm định cuối cùng `trainer.history['val_loss'][-1]` cho ta perplexity kiểm định `ppl_plain` của mô hình cơ sở sau huấn luyện.

<!--en:24a5e874-->
Perplexity kiểm định ban đầu nằm sát $|\mathcal{V}| = 1{,}027$, và sau mười epoch mô hình có gọt gradient đạt perplexity kiểm định khoảng 85 đến 100, mặc dù mất mát của nó thường vọt cao hơn mức xuất phát trong epoch đầu tiên (trong khi perplexity huấn luyện tụt xuống dưới một nửa con số đó khi 222 915 tham số bắt đầu quá khớp trên 50 000 token huấn luyện).

<!--en:ec1de8a8-->
Để thấy vì sao gọt gradient là không thể thiếu ở tốc độ học $\eta = 4$, ta định nghĩa hàm trợ giúp `unclipped_model()` tạo mới một thực thể cơ sở có cùng kiến trúc và tốc độ học.

<!--en:f550ae6b-->
Bây giờ ta huấn luyện ba thực thể độc lập không cố định hạt giống mà không gọt gradient, ghi lại dãy perplexity kiểm định qua từng epoch của mỗi lượt vào `ppl_runs` đồng thời báo cáo giá trị đỉnh và giá trị cuối cùng.

<!--en:f22ae1c6-->
Vẽ ba quỹ đạo không gọt gradient trong `ppl_runs` đặt cạnh đường cơ sở có gọt gradient `ppl_clipped` trên trục tung logarit làm lộ rõ sự mất ổn định không thể nhầm lẫn.

<!--en:0a3bc933-->
Khi không gọt gradient, các cú vọt gradient hất tung perplexity kiểm định dao động dữ dội, đôi lúc vượt xa mức cơ sở chưa huấn luyện là 1027, và đa số lượt chạy kết thúc với perplexity cao hơn gấp đôi mô hình có gọt gradient. Chuyển đổi perplexity kiểm định đã gọt gradient sang số bit trên mỗi byte (:numref:`subsec_bits-per-byte`) chỉ cần chia $\log_2 \textrm{ppl}$ cho số byte UTF-8 trung bình trên mỗi token BPE ($\approx 2.8$):

<!--en:f07d3772-->
### Bảng embedding dưới SGD và mô hình rộng hơn kèm dropout

<!--en:a1eb4ecc-->
Kiểm tra xem từng hàng của $\mathbf{E}$ đã di chuyển bao xa sau mười epoch chạy SGD sẽ phơi bày nút thắt thứ hai. Trước hết ta trích bảng embedding sau huấn luyện ra mảng NumPy `E_final`.

<!--en:1fa5b557-->
Tính độ dịch chuyển Euclid tương đối `change` giữa `E_final` và `E_init` trên toàn bộ các hàng từ vựng cho thấy mỗi vector token nhích đi ít ỏi đến mức nào.

<!--en:4e7ea808-->
Bởi hàng thứ $i$ chỉ nhận được gradient từ những vị trí nơi token $i$ xuất hiện, trong khi hàm mất mát lại chia trung bình trên toàn bộ $1{,}024 \times 32 = 32{,}768$ token trong một minibatch, các token hiếm hoặc có tần suất trung bình nhận những gradient nhỏ li ti dưới tốc độ học đồng nhất của SGD, khiến $\mathbf{E}$ gần như bị đóng băng. Dù các bộ tối ưu hóa thích nghi như Adam (:numref:`sec_adam`) co giãn cỡ bước theo từng tọa độ để dịch chuyển bảng embedding đi xa hơn nhiều (sẽ khảo sát trong phần bài tập), ta cũng có thể xử lý trực tiếp ngay trong khuôn khổ SGD: mở rộng chiều embedding từ $d = 64$ lên $d = 512$ cung cấp cho ma trận đầu vào được cập nhật dày đặc $\mathbf{W}_{\textrm{xh}}$ một hệ cơ sở đặc trưng ngẫu nhiên giàu có hơn hẳn, kết hợp thêm dropout (0.1 trên embedding, 0.5 trên trạng thái ẩn) để kiềm chế quá khớp.

<!--en:46865f07-->
Ta huấn luyện mô hình rộng hơn có điều chuẩn này trong 10 epoch với cùng tốc độ học `lr=4` và ngưỡng gọt `gradient_clip_val=1`.

<!--en:58e26265-->
Từ mất mát kiểm định cuối cùng, ta tính ra cả perplexity kiểm định `ppl_scratch` lẫn tỷ suất nén tương ứng theo số bit trên mỗi byte.

<!--en:dc7aad2b-->
Perplexity kiểm định hạ từ mức 85–100 xuống còn khoảng 60, kéo số bit trên mỗi byte từ 2.3–2.4 xuống xấp xỉ 2.1.

<!--en:62e01890-->
### So sánh với Kneser–Ney và chân trời ngữ cảnh hiệu dụng

<!--en:a77bfe1a-->
Mức 2.1 bit mỗi byte đứng ở đâu khi đặt cạnh làm trơn Kneser–Ney nội suy (:numref:`subsec_kneser-ney`)? Con số $1.9$ bit mỗi byte mà trigram Kneser–Ney đạt được ở :numref:`sec_language-model` không thể dùng làm thước đo trực tiếp: con số đó đo trên văn bản đã hạ chữ thường và lược bỏ hết mọi ký tự ngoài chữ cái cùng dấu cách, trong khi mục này mô hình hóa văn bản tiểu thuyết nguyên gốc giữ đủ chữ hoa, dấu câu và dấu xuống dòng. Vì vậy, ta khớp mới các mô hình $n$-gram Kneser–Ney ($n = 2, 3, 4$) trên chính 50 000 token huấn luyện BPE này và đánh giá chúng trên `val[32:]`, nơi mỗi token được chấm điểm ở vị trí mục tiêu cuối cùng của cửa sổ kiểm định dài 32 token tương ứng.

<!--en:dff26740-->
Để chấm điểm mạng RNN đã huấn luyện trên đúng tập token tách riêng `val[32:]` đó, ta chọn lát cắt `[start:stop]` gồm các cửa sổ kiểm định có mục tiêu cuối cùng phủ khớp `val[32:]`.

<!--en:576dfbc0-->
Chạy `model` ở chế độ đánh giá trên `data.X[start:stop]` theo từng batch gồm 1024 cửa sổ sẽ thu thập ma trận `logp` chứa log-xác suất của nhãn mục tiêu tại từng vị trí qua đủ 32 bước trong cửa sổ.

<!--en:dedd5c8c-->
Mạng RNN và mô hình trigram về đích với mức trung bình gần như ngang nhau. Nhưng liệu chúng có đưa ra cùng những dự đoán như nhau không? Cột cuối cùng của `logp` chấm điểm chính các token `val[32:]` như `lp_kn`, nên ta có thể đối chiếu hai mô hình trên từng token một. Ta đồng thời chấm điểm cả mô hình trộn đều $0.5\, P_\textrm{RNN} + 0.5\, P_\textrm{KN}$ – phương pháp quen thuộc để kết hợp một mô hình ngôn ngữ nơ-ron với một mô hình dựa trên đếm :cite:`Mikolov.Kombrink.Burget.ea.2011`.

<!--en:5cbd35b8-->
Hai mô hình hòa nhau về điểm trung bình, nhưng hoàn toàn không giống nhau trên từng token. Mạng RNN gán xác suất cao hơn ở khoảng một nửa số token, mô hình trigram thắng ở nửa còn lại, và bản phối trộn đạt mức thấp hơn trigram khoảng 0.06 bit mỗi byte, vượt lên trên cả hai mô hình thành phần.

<!--en:7b751c7f-->
Một mô hình trộn chỉ có thể thu được lợi ích tại những nơi các thành phần của nó bất đồng ý kiến, nghĩa là hai mô hình đã học được những khía cạnh một phần khác nhau về văn bản. Điều đó càng khiến kết quả hòa trở nên đáng suy ngẫm hơn. Vì sao một mạng hồi tiếp được đọc tới 32 token lịch sử lại dừng quanh cùng mức $\approx 2.1$ bit mỗi byte như một trigram Kneser–Ney chỉ nhìn lùi đúng hai token? Để xem mạng RNN đã huấn luyện thực sự khai thác bao nhiêu ngữ cảnh, ta vẽ số bit trên mỗi byte kiểm định trung bình tại từng vị trí trong cửa sổ $1, \ldots, 32$ đối chiếu với đường cơ sở trigram Kneser–Ney.

<!--en:4c72dc90-->
Đường cong chẩn đoán lý giải ngay kết quả hòa. Hầu như toàn bộ mức cải thiện đều đến ngay ở token ngữ cảnh thứ hai – giúp hạ mất mát khoảng 0.15, từ xấp xỉ 2.3 xuống còn khoảng 2.14 bit mỗi byte. Token thứ ba đóng góp thêm chừng một hoặc hai phần trăm, và từ vị trí 4 cho tới tận 32 đường cong phẳng lặng hoàn toàn. Mặc dù về nguyên tắc trạng thái ẩn *có thể* phụ thuộc vào cả 32 token ở lượt truyền xuôi, mô hình sau huấn luyện thực chất chỉ khai thác hai hoặc ba token cuối cùng.

<!--en:d949a1e6-->
Vì sao ít ỏi đến vậy? Cách giải thích thứ nhất nằm ở tối ưu hóa: gradient có nhiệm vụ dạy ô nhớ tận dụng một token ở xa bị co nhỏ dần qua mỗi bước lùi về quá khứ, đúng như ta sẽ đo đạc trong :numref:`sec_bptt`. Cách giải thích thứ hai nằm ở dữ liệu: 50 000 token huấn luyện có lẽ chứa quá ít quy luật có thể học được về một token từ những vị trí cách xa nó quá hai hoặc ba bước. Các mô hình Kneser–Ney vừa in ở trên ủng hộ cách giải thích thứ hai. Chúng được khớp thuần túy bằng phép đếm, chẳng hề có gradient nào để bị triệt tiêu, vậy mà cũng bão hòa tại đúng vị trí đó: trigram cải thiện hơn bigram 0.15 bit mỗi byte, còn 4-gram chỉ nhỉnh hơn trigram vỏn vẹn 0.01. Thí nghiệm hiện tại của ta chưa thể tách bạch hai nguyên nhân này. Một phép thử rõ ràng đòi hỏi một mô hình có gradient sống sót qua những khoảng trễ dài được huấn luyện trên chính tập token này, và :numref:`chap_modern_rnn` sẽ xây dựng những mô hình như thế.

<!--en:6aa8a5c8-->
## Sinh văn bản

<!--en:b410e663-->
Sau khi huấn luyện xong, mô hình ngôn ngữ của chúng ta sinh văn bản theo lối tự hồi quy thông qua phương thức `predict`: trước hết nó làm nóng trạng thái ẩn trên chuỗi token tiền tố do người dùng đưa vào, sau đó sinh tiếp `num_tokens` token nối tiếp bằng cách đưa từng token vừa chọn quay trở lại làm đầu vào cho bước kế tiếp (dùng phép chọn argmax tham lam khi `temperature=0.0`, hoặc lấy mẫu từ hàm softmax đã co giãn nhiệt độ trong trường hợp ngược lại; xem :numref:`sec_decoding`).

<!--en:d510cc22-->
Ta hãy kiểm thử `model.predict` với giải mã tham lam (`temperature=0.0`) bằng cách sinh đoạn tiếp nối dài 50 token từ prompt `'The Time Traveller'`.

<!--en:d85ce0df-->
Vì giải mã tham lam hoàn toàn tất định, ngay khi trạng thái ẩn quay lại một cụm từ vừa đi qua gần đó thì nó sẽ kẹt mãi trong vòng lặp ấy vô thời hạn – một chế độ thất bại mà ta sẽ nghiên cứu và khắc phục trong :numref:`sec_decoding`.

<!--en:d52bb9d8-->
## Lập trình súc tích

<!--en:682f888a-->
Các tầng hồi tiếp do framework cung cấp sẵn gộp bước cập nhật hồi tiếp cùng vòng lặp thời gian vào những hạt nhân bậc thấp đã được tối ưu hóa. Mô-đun `RNN` dưới đây khớp đúng giao diện và cách khởi tạo của `RNNScratch`, còn `RNNLM` kế thừa `RNNLMScratch` bằng cách thay thế bằng tầng embedding và tầng tuyến tính tích hợp sẵn.

<!--en:609d0f40-->
Tầng hồi tiếp của Gluon lưu hai vector hệ số điều chỉnh riêng: một cho số hạng đầu vào và một cho số hạng hồi tiếp. Tổng của chúng đóng vai trò của $\mathbf{b}_\textrm{h}$ và cả hai đều khởi đầu bằng không. Hàm kích hoạt mặc định của Gluon là ReLU nên ta chỉ định rõ hàm tanh.

<!--en:ad602df2-->
`nn.RNN` lưu hai vector hệ số điều chỉnh, một cho số hạng đầu vào và một cho số hạng hồi tiếp. Tổng của chúng đóng vai trò của $\mathbf{b}_\textrm{h}$ và cả hai đều khởi đầu bằng không.

<!--en:db30b25a-->
`SimpleRNN` nhận đầu vào ưu tiên trục batch, do đó `forward` thực hiện chuyển vị ở cả chiều vào lẫn chiều ra. Giống như trong `RNNScratch`, mỗi trọng số đều nhận một đối tượng khởi tạo riêng.

<!--en:33109d39-->
Flax NNX cung cấp `SimpleCell` cho ô hồi tiếp thuần túy. Lớp này tiêu thụ một bước thời gian kèm trạng thái ẩn tường minh, còn `nnx.RNN` quét nó dọc qua chuỗi đầu vào. Phép chiếu đầu vào của ô mang hệ số điều chỉnh trong khi phép chiếu hồi tiếp không mang hệ số điều chỉnh, nên toàn ô có đúng một vector hệ số điều chỉnh giống hệt `RNNScratch`.

<!--en:2a748ce1-->
Mặc định `nn.Embedding` rút các hàng từ $\mathcal{N}(0, 1)$; riêng trọng số của `nn.Linear` được khởi tạo tường minh.

<!--en:0cf1b81e-->
Để kiểm chứng bản lập trình bậc cao, ta khởi tạo `RNN` và `RNNLM` với cùng bộ siêu tham số ($d = 512$, $h = 128$ và dropout).

<!--en:814872c1-->
Bây giờ ta huấn luyện `RNNLM` trong 10 epoch với `gradient_clip_val=1`, thực thi hạt nhân hồi tiếp gộp chỉ trong một phần nhỏ thời gian thực tế so với bản tự viết từ đầu.

<!--en:c5c17e00-->
Cuối cùng, ta báo cáo perplexity kiểm định `ppl_concise` của mô hình súc tích kèm theo đoạn văn tiếp nối tham lam dài 30 token sinh từ `'The Time Traveller'`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:3a785703-->
Một mạng nơ-ron hồi tiếp cập nhật trạng thái ẩn kích thước cố định từ đầu vào hiện tại và trạng thái bước trước bằng bộ trọng số chia sẻ qua mọi bước thời gian, đạt bộ nhớ và khối lượng tính toán hằng số ở mỗi bước với cái giá là phải nén lịch sử vào một vector trạng thái có tổn hao. Mô hình ngôn ngữ RNN ghép một bảng embedding, một ô hồi tiếp $\tanh$ và một phép chiếu đầu ra cỡ bằng từ vựng (nơi tập trung tới 89% số tham số của mô hình cơ sở), được huấn luyện theo teacher forcing nhằm cực tiểu hóa entropy chéo trên từng token. Kỹ thuật gọt gradient toàn cục (:eqref:`eq_grad_clipping`) ngăn các cú vọt gradient bùng nổ làm chệch hướng huấn luyện ở tốc độ học cao. Trên *The Time Machine*, chiều embedding rộng hơn kết hợp với dropout đưa mạng RNN huấn luyện bằng SGD về mức $\approx 2.1$ bit mỗi byte, hòa với mô hình trigram Kneser–Ney nội suy: mạng RNN thuần túy sau huấn luyện thực chất chỉ khai thác hai hoặc ba token ngữ cảnh gần nhất. :numref:`sec_bptt` sẽ đo xem gradient của nó vươn xa được tới đâu.

<!--en:2294243a-->
## Bài tập

<!--en:fe189bae-->
1. **Tách riêng tích ma trận đầu vào.** Gọi $\mathbf{X}_t \in \mathbb{R}^{b \times d}$ và $\mathbf{H}_{t-1} \in \mathbb{R}^{b \times h}$ lần lượt là đầu vào và trạng thái trong :eqref:`rnn_h_with_state`.
    1. Trong lúc huấn luyện, các đầu vào $\mathbf{X}_1, \ldots, \mathbf{X}_T$ của một cửa sổ đều đã biết trước khi tính bước thời gian đầu tiên. Trong hai tích $\mathbf{X}_t \mathbf{W}_{\textrm{xh}}$ và $\mathbf{H}_{t-1} \mathbf{W}_{\textrm{hh}}$, tích nào có thể tính gộp cho cả $T$ bước chỉ bằng một phép nhân ma trận duy nhất, và kích thước các thừa số của phép nhân đó là gì? Tích nào bắt buộc phải nằm lại bên trong vòng lặp tuần tự qua từng bước thời gian, và vì sao?
    1. Hãy so sánh khối lượng tính toán mỗi bước còn lại bên trong vòng lặp với khối lượng tính toán mỗi bước của dạng ghép nối $[\mathbf{X}_t, \mathbf{H}_{t-1}]$. Khi chuyển sang giai đoạn sinh chuỗi, đầu vào tại bước $t$ là token vừa được sinh ở bước $t-1$. Lợi thế của dạng tách riêng có còn giữ được ở giai đoạn này không?
   :exlabel:`ex_rnn-input-product`

<!--en:f74cda98-->
1. **Thiên kiến phơi nhiễm.** Kỹ thuật teacher forcing (:numref:`subsec_teacher-forcing`) lấy điều kiện trên tiền tố thực ở mọi bước huấn luyện, trong khi giai đoạn sinh chuỗi lại lấy điều kiện ở mỗi bước trên chính các đầu ra mà mô hình vừa tự sinh trước đó. Độ lệch phát sinh giữa hai chế độ này được gọi là *thiên kiến phơi nhiễm* :cite:`Ranzato.Chopra.Auli.ea.2016`.
    1. Giả sử quá trình sinh lấy mẫu từng token từ phân phối token kế tiếp của mô hình, và mô hình luôn gán xác suất $1 - \epsilon$ cho token kế tiếp đúng bất cứ khi nào tiền tố đi trước là đúng. Xác suất để $T$ token sinh ra hoàn toàn không mắc lỗi nào bằng bao nhiêu? Hãy tính giá trị cụ thể khi $\epsilon = 0.01$ và $T = 100$.
    1. Kỹ thuật *lấy mẫu có lập lịch* :cite:`Bengio.Vinyals.Jaitly.ea.2015` cho mô hình tiếp xúc với đầu ra của chính nó ngay trong lúc huấn luyện: ở mỗi bước, theo một xác suất nhất định, đầu vào được lấy là một token rút mẫu từ dự đoán của mô hình ở bước liền trước thay vì token thực. Cách làm này phải từ bỏ tính chất nào của teacher forcing mà :numref:`subsec_teacher-forcing` dựa vào, và điều đó làm thay đổi phép tính trên một cửa sổ huấn luyện ra sao?

<!--en:33a7f09f-->
1. **Nhúng cửa sổ cố định vào trong phép hồi tiếp.** Mô hình $n$-gram nơ-ron đọc một cửa sổ cố định gồm $m$ vector embedding đầu vào gần nhất. Hãy lấy $\phi$ là ánh xạ đồng nhất, đặt $\mathbf{b}_\textrm{h} = \mathbf{0}$ trong :eqref:`rnn_h_with_state` và cấp cho trạng thái $h = md$ nút.
    1. Hãy chọn $\mathbf{W}_{\textrm{xh}}$ và $\mathbf{W}_{\textrm{hh}}$ sao cho, xuất phát từ $\mathbf{H}_0 = \mathbf{0}$, trạng thái tại mọi bước $t \geq m$ chính là vector ghép nối $\mathbf{H}_t = [\mathbf{X}_t, \mathbf{X}_{t-1}, \ldots, \mathbf{X}_{t-m+1}]$.
    1. Hãy chứng minh rằng $\mathbf{W}_{\textrm{hh}}^m = \mathbf{0}$, và giải thích vì sao đẳng thức này đồng nghĩa với việc không một đầu vào nào cũ hơn $m$ bước còn ảnh hưởng được tới $\mathbf{H}_t$.
    1. Với $d = 256$ và $m = 20$, cách dựng này cần bao nhiêu nút trạng thái? Hãy giải thích một mạng RNN chỉ có trạng thái gồm 256 nút buộc phải làm gì thay vì lưu nguyên văn cả cửa sổ.

<!--en:39513a7a-->
1. [code] **Tra cứu embedding dưới dạng tích ma trận.** Cho bảng embedding $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ và vector $\mathbf{x}$ chứa định danh token của một minibatch gồm $b$ token.
    1. Hãy tính đầu vào theo hai cách: một lần bằng cách trích các hàng của $\mathbf{E}$ theo chỉ số $\mathbf{x}$ và một lần bằng tích giữa ma trận one-hot kích thước $b \times |\mathcal{V}|$ của $\mathbf{x}$ với $\mathbf{E}$, rồi kiểm tra rằng hai kết quả trùng nhau. Hãy đo thời gian chạy cả hai cách ứng với $|\mathcal{V}| \in \{10^3, 10^4, 10^5\}$ khi $d = b = 256$, và nêu quy luật tăng thời gian chạy của từng cách theo $|\mathcal{V}|$.
    1. Hãy lấy đạo hàm của tổng toàn bộ các phần tử thuộc những hàng được chọn theo $\mathbf{E}$ bằng vi phân tự động. Những hàng nào của ma trận gradient khác không, và một hàng chứa giá trị gì khi token tương ứng xuất hiện nhiều lần trong minibatch? Với $|\mathcal{V}| = 10^4$ và $b = 256$ định danh rút ngẫu nhiên đều, hãy ước tính tỷ lệ số hàng nhận được gradient khác không.

<!--en:4d502de9-->
1. **Tính chẵn lẻ vượt khỏi mọi cửa sổ.** ● Cho $x_1, x_2, \ldots$ là một chuỗi bit và đặt đầu ra mong muốn tại bước $t$ là tính chẵn lẻ của tổng $x_1 + \cdots + x_t$.
    1. Hãy chứng minh rằng không một mô hình nào chỉ đọc $m$ đầu vào gần nhất có thể cho ra đầu ra đúng tại mọi bước của một chuỗi dài hơn $m$, dù $m$ hữu hạn lớn đến đâu.
    1. Gọi $\phi$ là hàm kích hoạt ngưỡng bậc thang. Hãy dựng một mạng RNN có dạng :eqref:`rnn_h_with_state` chỉ gồm hai nút ẩn mà đầu ra bằng đúng tính chẵn lẻ tại mọi bước cho độ dài chuỗi bất kỳ. Hãy chỉ rõ các trọng số và chứng minh rằng một nút ẩn là không đủ.
    1. Trạng thái ẩn phải lưu giữ bao nhiêu bit thông tin về $x_1, \ldots, x_t$ để đầu ra ở toàn bộ các bước về sau đều đúng? Hãy liên hệ con số này với cách mô tả trạng thái ẩn như một bản tóm lược kích thước cố định có tổn hao trong :numref:`subsec_rnn-constant-memory`.

<!--en:b449ffe5-->
1. [code] **Khảo sát cắt bỏ gọt gradient.** `d2l.Trainer` áp dụng phép chiếu :eqref:`eq_grad_clipping` bất cứ khi nào `gradient_clip_val` mang giá trị dương.
    1. Hãy ghi lại chuẩn của gradient ngay trước bước gọt tại mọi lần cập nhật trong epoch đầu tiên và vẽ đồ thị. Phép gọt gradient kích hoạt thường xuyên tới mức nào và vào thời điểm nào?
    1. Hầu hết các lượt chạy không gọt gradient trong mục này đều bị vọt mất mát tại `lr=4`. Hãy giảm một nửa tốc độ học dần cho tới khi có ba lượt chạy liên tiếp không gọt gradient huấn luyện trơn tru mà không xảy ra cú vọt nào ở perplexity kiểm định. Perplexity kiểm định sau mười epoch của chúng so với lượt chạy có gọt tại `lr=4` như thế nào? Vậy gọt gradient đã mở khóa khả năng gì?
    1. Hãy thay $\tanh$ bằng ReLU trong `RNNScratch` rồi huấn luyện lại cả khi có và khi không có gọt gradient. Lúc này phép gọt gradient có còn cần thiết không? Hãy giải thích sự khác biệt so với ô nhớ $\tanh$ dựa trên miền giá trị của trạng thái ẩn.

<!--en:cc145ae6-->
1. [code] **Phạm vi lịch sử sử dụng được.** Mọi cửa sổ huấn luyện đều xuất phát từ trạng thái bằng không, nên mô hình không bao giờ được huấn luyện để sử dụng quá `num_steps` token ngữ cảnh, và đồ thị mất mát theo vị trí còn chỉ ra rằng nó dùng ít hơn thế nhiều. Ngược lại, hàm `predict` truyền tiếp trạng thái qua toàn bộ tiền tố cùng mọi token sinh ra. Hãy đánh giá mô hình đã huấn luyện trên 512 token kiểm định liên tiếp theo hai cách: đặt lại trạng thái về không sau mỗi 32 token hệt như khi huấn luyện, và truyền tiếp trạng thái liền mạch suốt cả 512 token. Hãy so sánh entropy chéo trung bình của hai cách. Việc truyền tiếp trạng thái giúp ích, gây hại hay không tạo ra khác biệt, và kết quả đó nói lên điều gì về những trạng thái mà mô hình đi tới khi vượt ra ngoài chân trời huấn luyện?

<!--en:afee1e6d-->
1. [code] **Bộ tối ưu Adam.** Hãy huấn luyện mô hình có embedding rộng hơn bằng bộ tối ưu hóa Adam của :numref:`sec_adam` thay cho SGD: kế thừa `RNNLMScratch`, ghi đè `configure_optimizers` để trả về Adam với tốc độ học 0.003 và giữ nguyên ngưỡng gọt bằng 1.
    1. Với `emb_dropout=0.2`, hãy chấm điểm các token `val[32:]` như trong phép so sánh ở trên, rồi đối chiếu số bit trên mỗi byte thu được với mô hình SGD, mô hình trigram và 4-gram Kneser–Ney, cũng như mô hình trộn giữa RNN và trigram tại $\lambda = 0.5$.
    1. Hãy ghi lại mất mát kiểm định sau mỗi epoch ứng với `emb_dropout=0.1` và 0.2. Mất mát đạt thấp nhất ở epoch nào, và chuyện gì xảy ra sau epoch đó?
    1. Hãy đo lại xem các hàng embedding di chuyển đi bao xa trong quá trình huấn luyện. Vì sao Adam dịch chuyển chúng đi xa hơn SGD?

<!--en:03c85530-->
1. [code] **Kích thước từ vựng và số bit trên mỗi byte.** ● Hãy huấn luyện lại mô hình có embedding rộng hơn với `vocab_size` lần lượt là 512, 1024, 2048 và 4096 trong `d2l.TimeMachine`. Vì tổng số cửa sổ phụ thuộc vào kích thước từ vựng, hãy chia tập theo tỷ lệ: khởi tạo mỗi tập dữ liệu một lần để đọc `n = len(data.X)`, sau đó khởi tạo lại với `num_train=int(0.8 * n)` và `num_val=n - int(0.8 * n)`. (Nếu gán trực tiếp `data.num_train` về sau thì sẽ bỏ qua mất bước đệm ngăn token kiểm định lọt vào nhãn mục tiêu huấn luyện.) Khi đó mọi mô hình đều huấn luyện và kiểm định trên cùng một quãng văn bản xấp xỉ nhau. Perplexity tính theo token của chúng không thể so sánh trực tiếp, nên hãy so sánh chúng bằng số bit trên mỗi byte.
    1. Kích thước từ vựng nào đạt số bit trên mỗi byte thấp nhất?
    1. Số lượng tham số của bảng embedding cùng tầng đầu ra và tổng độ dài kho ngữ liệu tính bằng token thay đổi ra sao theo kích thước từ vựng? Hiệu ứng nào trong số đó giải thích tốt nhất xu hướng bạn đo được?

<!--en:3b35e499-->
1. [code] **Khái quát hóa sang tác phẩm khác.** ● Hãy kế thừa `d2l.TimeMachine` và ghi đè `_download` để trả về văn bản một cuốn tiểu thuyết khác của H. G. Wells, chẳng hạn *The War of the Worlds* (sách điện tử số 36 trên Project Gutenberg). Hãy huấn luyện bộ tách token cùng mô hình trên cuốn sách đó.
    1. Hãy đánh giá mô hình trên phần văn bản tách riêng của chính cuốn tiểu thuyết đó và trên *The Time Machine*, mã hóa cả hai bằng bộ tách token của cuốn tiểu thuyết mới. Báo cáo perplexity và số bit trên mỗi byte cho cả hai.
    1. Ký hiệu $s = \log_2(\textrm{ppl})$ là độ bất ngờ trên mỗi token và $b$ là số byte trung bình trên mỗi token của văn bản đánh giá, sao cho số bit trên mỗi byte bằng $s / b$. Tỷ số giữa số bit trên mỗi byte trên *The Time Machine* (TM) và số bit trên mỗi byte trên phần văn bản tách riêng của tiểu thuyết mới (own) tách thành tích
       $$\frac{s_\textrm{TM}}{s_\textrm{own}} \cdot \frac{b_\textrm{own}}{b_\textrm{TM}}.$$
       Thừa số thứ nhất phản ánh chất lượng dự đoán của mô hình, còn thừa số thứ hai phản ánh độ nén của bộ tách token. Hãy đo cả hai thừa số. Thừa số nào nằm lệch xa giá trị một hơn?

<!--en:f1f28c08-->
[Thảo luận](https://d2l.discourse.group/t/336)

<!--en:f55f9823-->
[Thảo luận](https://d2l.discourse.group/t/486)

<!--en:a25c74e6-->
[Thảo luận](https://d2l.discourse.group/t/1052)

<!--en:63d2c5d7-->
[Thảo luận](https://d2l.discourse.group/t/18014)

<!--en:6096a66f-->
Mạng nơ-ron hồi tiếp<br>**truy hồi trạng thái ẩn · chia sẻ trọng số · bộ nhớ hằng số · teacher forcing · gọt gradient · so sánh với Kneser–Ney · API của framework**

<!--en:c90cea75-->
::: {.slide title="Vì sao mô hình nơ-ron cửa sổ cố định đụng bức tường chân trời"}

<!--en:726403da-->
[Động lực và trạng thái tự hồi quy tiềm ẩn]{.kicker}

<!--en:9ad13ba0-->
- **Tăng tham số tuyến tính và ngưỡng cắt cứng:** Ghép nối $m$ vector embedding độ rộng $d$ làm tăng thêm $d \times h$ trọng số cho mỗi bước trễ ($+8{,}192$ khi $d=64, h=128$) mà vẫn mù hoàn toàn trước token $t - m - 1$.

<!--en:a79209c3-->
- **Trạng thái hồi tiếp chia sẻ trọng số:** Một mạng **RNN** nén tiền tố vào vector kích thước cố định $\mathbf{h}_t \in \mathbb{R}^h$ được cập nhật bằng bộ trọng số dùng chung ở mọi bước – giữ số tham số và chi phí tính toán mỗi bước ở mức $O(1)$ với mọi độ dài $T$.

<!--en:1a8e05db-->
::: {.slide title="Từ tầng ẩn MLP đến trạng thái hồi tiếp"}

<!--en:bac143a7-->
[Thiết lập tầng hồi tiếp]{.kicker}

<!--en:6cfe2fa3-->
- **Quy ước minibatch:** Kích thước batch $b$, độ rộng embedding $d$, kích thước trạng thái ẩn $h$, cỡ từ vựng $q = |\mathcal{V}|$ và hàm phi tuyến $\phi = \tanh$.

<!--en:53298d65-->
- **Năm tensor tham số dùng chung:** $(\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}}, \mathbf{b}_{\textrm{h}}, \mathbf{W}_{\textrm{hq}}, \mathbf{b}_{\textrm{q}})$ được tái sử dụng ở mọi bước thời gian bắt đầu từ $\mathbf{H}_0 = \mathbf{0}$.

<!--en:c1c8cb39-->
::: {.slide title="Trải mạng RNN theo thời gian với bộ trọng số chia sẻ"}

<!--en:73cb4c60-->
[Trải theo thời gian và lưu giữ trạng thái]{.kicker}

<!--en:6b010e92-->
Khi trải ra qua $T$ bước thời gian, mạng RNN là một mạng truyền thẳng sâu $T$ tầng mà mọi tầng đều dùng chung đúng bộ trọng số $(\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}}, \mathbf{b}_{\textrm{h}})$:

<!--en:4cdc5a39-->
- **Vết đáp ứng xung vô hướng 1D:** Xét $h_t = \tanh(x_t + 0.5\,h_{t-1})$ với $h_0 = 0$ và xung đầu vào $(x_1, x_2, x_3) = (1, 0, 0)$:
  - $t = 1$: $h_1 = \tanh(1 + 0) = 0.76$
  - $t = 2$: $h_2 = \tanh(0 + 0.5 \times 0.76) = 0.36$
  - $t = 3$: $h_3 = \tanh(0 + 0.5 \times 0.36) = 0.18$

<!--en:ab60d366-->
- **Sự lưu giữ ký ức hồi tiếp:** Ngay cả sau khi đầu vào đã quay về $0$, xung ban đầu vẫn tồn lưu qua thời gian và suy giảm với tốc độ do $\mathbf{W}_{\textrm{hh}}$ quyết định.

<!--en:49847cd2-->
::: {.slide title="Ghép nối đầu vào so với gom batch phép chiếu đầu vào"}

<!--en:951915fb-->
[Đại số tuyến tính và tối ưu hóa hệ thống]{.kicker}

<!--en:63e0fdcd-->
- **Vì sao tách riêng hai tích ma trận:** Trong lúc huấn luyện theo teacher forcing, cả $T$ đầu vào trong cửa sổ $\mathbf{X}_1, \ldots, \mathbf{X}_T$ đều đã biết trước.

<!--en:9f36cd84-->
- **Đưa $\mathbf{X}_{1:T}\mathbf{W}_{\textrm{xh}}$ ra ngoài vòng lặp:** Các framework gom toàn bộ $T$ phép chiếu đầu vào thành một phép nhân GEMM duy nhất cỡ $(Tb \times d) \times (d \times h)$ trên GPU, chỉ để lại $\mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}}$ bên trong vòng lặp tuần tự theo $t$.

<!--en:d3a520fb-->
::: {.slide title="Năng lực biểu diễn và nút thắt trạng thái 512 byte"}

<!--en:777f701a-->
[Sức mạnh lý thuyết so với nút thắt hệ thống]{.kicker}

<!--en:9f931c92-->
Thay cửa sổ hữu hạn bằng trạng thái ẩn đệ quy tạo ra sự đánh đổi căn bản giữa **tầm với chân trời không giới hạn** và **băng thông trạng thái hữu hạn**:

<!--en:3843e6a1-->
- **Tác vụ bất khả thi với mọi cửa sổ hữu hạn $m$ (tính chẵn lẻ):** Giả sử tại mỗi bước $t$, mô hình phải cho biết tổng tích lũy các bit $x_1 + \cdots + x_t$ là chẵn hay lẻ. Đảo bit $x_{t-m}$ sẽ đảo ngược tính chẵn lẻ thực tế ở bước $t$ mà không làm thay đổi $m$ bit cuối $(x_{t-m+1}, \ldots, x_t)$, nên *mọi* mô hình cửa sổ $m$ đều thất bại trên chuỗi dài $T > m$. Ngược lại, một mạng RNN hàm ngưỡng chỉ gồm 2 nút giải được bài toán chẵn lẻ với $T$ tùy ý.

<!--en:3e085b58-->
- **Dung lượng bộ nhớ cố định 512 byte:** Vì $\mathbf{H}_t$ chỉ phụ thuộc vào $(\mathbf{H}_{t-1}, \mathbf{X}_t)$ nên các kích hoạt cũ hơn có thể hủy bỏ ngay khi suy luận. Với $h = 128$ nút `float32`, toàn bộ trạng thái của một chuỗi chỉ chiếm **$128 \times 4 = 512$ byte** dù tiền tố dài 10 token hay $10^6$ token.

<!--en:a36e095e-->
- **Nút thắt nén có tổn hao:** Mọi chi tiết cần nhớ từ toàn bộ quá khứ đều phải chui qua 512 byte đó – việc ghi thêm thông tin mới tất yếu ghi đè lên các chiều trạng thái cũ (khác với cơ chế chú ý có bộ đệm KV phình theo $O(T)$).

<!--en:932be8f3-->
::: {.slide title="Kiến trúc mô hình ngôn ngữ RNN và teacher forcing"}

<!--en:0f5dca6b-->
[Luồng mô hình ngôn ngữ đầu-cuối]{.kicker}

<!--en:46e1b6a8-->
Mô hình ngôn ngữ RNN đặt ô hồi tiếp nằm kẹp giữa bảng embedding đầu vào $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ và tầng đầu ra có kích thước bằng từ vựng $(\mathbf{W}_{\textrm{hq}}, \mathbf{b}_{\textrm{q}})$:

<!--en:7b93c8b3-->
- **Luồng truyền xuôi từng bước:**
  1. **Tra cứu embedding:** Các định danh token $\mathbf{x}_t \in \{0, \ldots, |\mathcal{V}|-1\}^b$ trích các hàng $\mathbf{X}_t = \mathbf{E}[\mathbf{x}_t] \in \mathbb{R}^{b \times d}$ (tương đương phép nhân one-hot $\textrm{one\_hot}(\mathbf{x}_t)\mathbf{E}$ trong thời gian $O(1)$ mà không phải nhân với số không).
  2. **Cập nhật trạng thái hồi tiếp:** $\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}}) \in \mathbb{R}^{b \times h}$.
  3. **Phân phối token kế tiếp:** $\hat{\mathbf{P}}_{t+1} = \textrm{softmax}(\mathbf{H}_t\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}) \in \mathbb{R}^{b \times |\mathcal{V}|}$.

<!--en:517d60a2-->
- **Teacher forcing:** Khi huấn luyện, bước $t$ luôn nhận **token chuẩn thực tế** $x_t$ từ kho ngữ liệu, cho phép tính toàn bộ $T$ giá trị mất mát entropy chéo của cửa sổ trong một lượt duyệt.

<!--en:31bbf4e0-->
::: {.slide title="Tham số và khối lượng tính toán FLOP thực sự nằm ở đâu?"}

<!--en:e96758c3-->
[Kiểm toán tham số và tính toán]{.kicker}

<!--en:19362e71-->
- **Mô hình cơ sở ($|\mathcal{V}| = 1{,}027, d = 64, h = 128$):** Tổng cộng $222{,}915$ tham số và $156{,}032$ phép nhân-cộng (MAC) mỗi token.

<!--en:6698858e-->
- **Ô hồi tiếp rất nhỏ gọn ($11.1\%$ tham số):** $\mathbf{W}_{\textrm{xh}}$ ($8{,}192$) và $\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}}$ ($16{,}512$) chỉ chiếm $24{,}704$ tham số và $15.8\%$ khối lượng tính toán.

<!--en:7e7dfc01-->
- **Hai tầng từ vựng áp đảo ($88.9\%$ tham số):** Bảng embedding $\mathbf{E}$ ($65{,}728$ tham số, truy xuất $O(1)$) và phép chiếu đầu ra $\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}$ ($132{,}483$ tham số, $84.2\%$ số phép toán) chiếm phần lớn ngân sách.

<!--en:ffed11ca-->
::: {.slide title="Lập trình ô hồi tiếp từ đầu"}

<!--en:c8bf2621-->
[Lập trình từ đầu]{.kicker}

<!--en:9115e713-->
`RNNScratch` khởi tạo $\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}} \sim \mathcal{N}(0, \sigma^2)$ với $\sigma = 0.01$ (để bán kính phổ ban đầu $\rho(\mathbf{W}_{\textrm{hh}}) \approx \sigma\sqrt{h} \approx 0.11$, đảm bảo suy giảm ổn định lúc khởi đầu) và lặp qua trục thời gian đứng đầu của `inputs` cỡ `(num_steps, batch_size, num_inputs)`:

<!--en:70f8ce36-->
::: {.slide title="Lập trình ô hồi tiếp từ đầu (tiếp)"}

<!--en:c8bf2621-2-->
[Lập trình từ đầu]{.kicker}

<!--en:e10119c5-->
::: {.slide title="Tra cứu embedding và phép chiếu đầu ra gom batch"}

<!--en:e1ca47f7-->
[Lớp bọc mô hình ngôn ngữ từ đầu]{.kicker}

<!--en:d7067204-->
`RNNLMScratch` chuyển vị định danh token ưu tiên batch `X` cỡ `(b, T)` sang ưu tiên thời gian `(T, b)` trước khi tra chỉ số `self.E` ($\mathcal{N}(0, 1)$), chạy `self.rnn`, rồi chiếu toàn bộ trạng thái ẩn đã xếp chồng `(b, T, h)` sang các logit `(b, T, |V|)` trong một tích ma trận theo batch duy nhất:

<!--en:21d77543-->
::: {.slide title="Tra cứu embedding và phép chiếu đầu ra gom batch (tiếp)"}

<!--en:e1ca47f7-2-->
[Lớp bọc mô hình ngôn ngữ từ đầu]{.kicker}

<!--en:c9f625f4-->
**Kiểm tra hợp lý perplexity ban đầu:** Vì $\mathbf{W}_{\textrm{hq}} \sim \mathcal{N}(0, 0.01^2)$ và $\mathbf{b}_{\textrm{q}} = \mathbf{0}$, mô hình chưa huấn luyện xuất ra các logit gần bằng không, sinh phân phối đều $1/|\mathcal{V}|$, entropy chéo $\approx \log(1{,}027) = 6.93$ nat và perplexity ban đầu $\approx 1{,}027$.

<!--en:0b186194-->
::: {.slide title="Gọt chuẩn gradient toàn cục giúp ổn định hóa cập nhật"}

<!--en:757b4dd3-->
[Chốt chặn tối ưu hóa]{.kicker}

<!--en:2d773ca4-->
- **Phép chiếu xuyên tâm lên hình cầu:** Chặn trần chuẩn gradient Euclid toàn cục $\|\mathbf{g}\|$ tại $\theta$ mà không làm méo hướng cập nhật, ngăn những cú vọt ma trận Jacobi hiếm gặp hất văng trọng số ra khỏi vùng trũng hội tụ.

<!--en:5aa28271-->
::: {.slide title="Huấn luyện đường cơ sở RNN thuần với gọt gradient"}

<!--en:8bdc3a27-->
[Huấn luyện cơ sở và đánh giá số bit trên mỗi byte]{.kicker}

<!--en:1acf68fb-->
Ta huấn luyện mô hình cơ sở gồm 222 915 tham số ($d = 64, h = 128$, không dropout) trên $50{,}000$ cửa sổ chồng lấn dài 32 token (`batch_size = 1024`) trong 10 epoch bằng SGD tại $\eta = 4$ kèm gọt gradient toàn cục ở ngưỡng $\theta = 1$:

<!--en:0f733eff-->
- **Trạng thái cửa sổ cắt xén:** Mỗi cửa sổ 32 token đều khởi tạo lại $\mathbf{H}_0 = \mathbf{0}$, giới hạn lan truyền ngược ở mức 32 bước.

<!--en:16056a85-->
- **Hội tụ:** Perplexity kiểm định giảm từ $1{,}027$ xuống khoảng $85$–$100$ sau một epoch đầu gập ghềnh; mức perplexity $95$ tương ứng với $\log_2(95) / 2.78 \approx 2.36$ bit mỗi byte (trong khi mất mát huấn luyện giảm nhanh hơn khi 223k tham số quá khớp trên 50k token).

<!--en:dd764c09-->
::: {.slide title="Khảo sát cắt bỏ: mất ổn định nghiêm trọng khi không gọt gradient"}

<!--en:041e3e39-->
[Vì sao gọt gradient là thiết yếu]{.kicker}

<!--en:fcd810ea-->
Để cô lập tác dụng của gọt gradient, ta huấn luyện ba thực thể mới không gọt gradient của chính mô hình đó tại $\eta = 4$ và vẽ quỹ đạo perplexity kiểm định đối chiếu với đường cơ sở có gọt gradient:

<!--en:7da81cf4-->
- **Những cú vọt dữ dội:** Khi bỏ gọt ngưỡng $\theta = 1$, các bước gradient bùng nổ quăng tham số văng khỏi vùng trũng, ở một số lượt chạy đẩy perplexity kiểm định vọt xa quá cả mức chưa huấn luyện $1{,}027$.

<!--en:da3e44c7-->
- **Hội tụ cuối cùng kém tin cậy:** Hầu hết các lượt chạy không gọt tại $\eta = 4$ đều kết thúc ở mức perplexity cao hơn gấp đôi mô hình có gọt.

<!--en:0d4aa0ef-->
::: {.slide title="Vì sao các hàng embedding thưa hầu như đứng yên dưới SGD"}

<!--en:d4759d1a-->
[Chẩn đoán nút thắt embedding của SGD]{.kicker}

<!--en:03bb7cbf-->
Đo khoảng cách Euclid tương đối $\|\mathbf{E}_{i,\textrm{final}} - \mathbf{E}_{i,\textrm{init}}\| / \|\mathbf{E}_{i,\textrm{init}}\|$ trên toàn bộ 1027 hàng của $\mathbf{E}$ sau 10 epoch chạy SGD làm lộ rõ một nút thắt tối ưu hóa đáng chú ý:

<!--en:988550c2-->
- **Tích lũy gradient thưa so với dày đặc:** Các ma trận trọng số dày đặc $(\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}}, \mathbf{W}_{\textrm{hq}})$ gom đóng góp gradient từ toàn bộ $b \times T = 1{,}024 \times 32 = 32{,}768$ vị trí token trong minibatch, trong khi hàng embedding $\mathbf{E}_i$ *chỉ* nhận gradient từ vài vị trí ít ỏi nơi token $i$ xuất hiện.

<!--en:2d97b70a-->
- **Vì sao SGD cỡ bước đồng nhất trì trệ trên $\mathbf{E}$:** Phép chia trung bình cho $32{,}768$ khiến các hàng của token hiếm và trung bình chỉ nhận cập nhật nhỏ li ti (trung bình mỗi hàng chỉ dịch chuyển khoảng $4\%$ độ dài sau 10 epoch), làm $\mathbf{E}$ hoạt động gần như một phép chiếu ngẫu nhiên đóng băng (các bộ tối ưu thích nghi như Adam co giãn theo phương sai từng tọa độ nên dịch chuyển $\mathbf{E}$ rất nhanh).

<!--en:f86eaf3c-->
- **Giải pháp trong khuôn khổ SGD:** Mở rộng cơ sở embedding ngẫu nhiên từ $d = 64 \to 512$ để $\mathbf{W}_{\textrm{xh}}$ có đặc trưng phong phú gấp $8\times$ để đọc, kết hợp thêm dropout (`emb_dropout = 0.1`, `dropout = 0.5`) nhằm chặn quá khớp.

<!--en:fdbb9a50-->
::: {.slide title="Embedding rộng hơn cộng dropout đạt ~2.1 bit/byte"}

<!--en:7263ceb7-->
[Mô hình mở rộng có điều chuẩn]{.kicker}

<!--en:56062106-->
Huấn luyện `RNNLMScratch` với $d = 512$, $h = 128$, `emb_dropout = 0.1` và `dropout = 0.5` ($740{,}355$ tham số) dưới đúng lịch SGD đó ($\eta = 4, \theta = 1$, 10 epoch) cắt giảm một phần ba perplexity kiểm định:

<!--en:8b74c607-->
- **Kiềm chế quá khớp:** Khác với đường cơ sở $d = 64$ không điều chuẩn, dropout giữ đường huấn luyện và đường kiểm định bám sát nhau: sau 10 epoch hai mức mất mát chỉ chênh nhau khoảng $0.3$ nat thay vì khoảng $1$ nat.

<!--en:6a0ce83a-->
- **Cải thiện trên tập kiểm định:** Perplexity kiểm định hạ từ $85\text{--}100$ xuống $\sim 60$, kéo số bit trên mỗi byte từ $2.3\text{--}2.4$ xuống $\mathbf{\approx 2.1\text{ bpb}}$.

<!--en:f5b49679-->
::: {.slide title="Đo chuẩn mạng RNN đối chiếu với n-gram Kneser–Ney"}

<!--en:eb709ea0-->
[Đường cơ sở nơ-ron so với đếm thống kê cổ điển]{.kicker}

<!--en:7cd6c4d9-->
Mạng RNN đã huấn luyện của ta ($\approx 2.1$ bpb) đứng ở đâu khi so với các mô hình $n$-gram Kneser–Ney nội suy ($n = 2, 3, 4$) được huấn luyện trên cùng 50 000 token BPE và đánh giá trên `val[32:]`?

<!--en:9bbd125c-->
- **Gần như hòa ở mức $\approx 2.1$ bpb:** Mạng RNN đọc cửa sổ 32 token về đích ngang ngửa với trigram ($2.09$ bpb) và 4-gram ($2.08$ bpb) Kneser–Ney vốn chỉ nhìn lùi 2 hoặc 3 token.

<!--en:869ade2a-->
- **Sai số bổ trợ nhau (Mikolov và cộng sự, 2011):** Dù tổng bpb gần bằng nhau, mạng RNN (biểu diễn ngữ nghĩa liên tục) và Kneser–Ney (độ đặc hiệu từ vựng chính xác) mỗi bên thắng bên kia trên $\approx 50\%$ số token kiểm định; mô hình trộn đều $50/50$ dạng $0.5\,P_{\textrm{RNN}} + 0.5\,P_{\textrm{KN}}$ cải thiện thêm $\approx 0.06$ bpb so với trigram đơn lẻ.

<!--en:3429193f-->
::: {.slide title="Chẩn đoán chân trời ngữ cảnh hiệu dụng của RNN"}

<!--en:73a61aa9-->
[Vì sao RNN hòa với trigram]{.kicker}

<!--en:e5c35f8b-->
Để làm rõ vì sao một mạng hồi tiếp được cấp 32 token lịch sử lại không bứt lên khỏi mô hình 3-gram, ta vẽ riêng số bit trên mỗi byte kiểm định tại từng vị trí trong cửa sổ $k \in \{1, \ldots, 32\}$ (trong đó vị trí $k$ lấy điều kiện trên $k$ token ngữ cảnh):

<!--en:583234c1-->
- **Giảm mạnh từ $k = 1 \to 2$, sau đó đi ngang:** Mất mát kiểm định tụt từ $\approx 2.3$ bpb khi có 1 token ngữ cảnh xuống $\approx 2.14$ bpb ở 2 token, thu thêm $0.01$–$0.02$ ở 3 token, rồi **đi ngang phẳng lặng quanh $\approx 2.12$ bpb suốt từ vị trí 4 đến vị trí 32**.

<!--en:f6962e48-->
- **Hai nguyên nhân ứng viên chưa tách rời tại đây:** *Tối ưu hóa*: gradient mờ dần sau mỗi bước lùi (§{sec_bptt}); *dữ liệu*: các bảng đếm Kneser–Ney vốn không dùng gradient cũng bão hòa tại đúng chỗ đó ($2.24 \to 2.09 \to 2.08$ bpb ứng với $n = 2, 3, 4$), nên 50 000 token có thể chứa rất ít tín hiệu tầm xa hơn.

<!--en:16b90f70-->
::: {.slide title="Sinh văn bản tự hồi quy và hiện tượng lặp tham lam"}

<!--en:7ef1b2c5-->
[Hành vi suy luận và cuộn chuỗi]{.kicker}

<!--en:fda9e23c-->
Phương thức `predict` trước tiên chạy **vòng lặp làm nóng tiền tố** đưa lần lượt từng token trong prompt của người dùng vào để dựng $\mathbf{H}_t$, sau đó chạy **vòng lặp sinh tự hồi quy** đưa từng token vừa chọn quay trở lại làm đầu vào của bước kế tiếp:

<!--en:59633459-->
::: {.slide title="Sinh văn bản tự hồi quy và hiện tượng lặp tham lam (tiếp)"}

<!--en:7ef1b2c5-2-->
[Hành vi suy luận và cuộn chuỗi]{.kicker}

<!--en:ed338989-->
**Vì sao giải mã tham lam (`temperature=0.0`) bị lặp:** Bởi cả phép cập nhật hồi tiếp lẫn $\operatorname*{argmax}_i o_i$ đều là các hàm tất định, ngay khi trạng thái ẩn $\mathbf{H}_t$ ghé lại gần trạng thái của một cụm từ trước đó, quỹ đạo sẽ khóa chặt vào một chu trình tuần hoàn vô tận (§{sec_decoding}).

<!--en:1bfd8d04-->
::: {.slide title="Lập trình súc tích với các hạt nhân RNN của framework"}

<!--en:c8e3e606-->
[API bậc cao của framework]{.kicker}

<!--en:951e58f9-->
Tầng RNN tích hợp sẵn của framework thay vòng lặp Python `for X in inputs:` của ta bằng một hạt nhân gộp tốc độ cao:

<!--en:aca3e9b6-->
::: {.slide title="Lập trình súc tích với các hạt nhân RNN của framework (tiếp)"}

<!--en:c8e3e606-2-->
[API bậc cao của framework]{.kicker}

<!--en:6239515a-->
`RNNLM` thay vào đó tầng embedding và tầng kết nối đầy đủ tích hợp sẵn:

<!--en:734a4434-->
::: {.slide title="Kiểm chứng huấn luyện RNNLM súc tích và perplexity"}

<!--en:748522a6-->
[Tính tương đương và mức tăng tốc]{.kicker}

<!--en:c98e6cbc-->
Khớp đúng quy tắc khởi tạo trọng số ($\mathcal{N}(0, 0.01^2)$ cho trọng số ô nhớ và đầu ra, $\mathcal{N}(0, 1)$ cho embedding) giúp tái tạo perplexity kiểm định ($\sim 60$) cùng hành vi cuộn tham lam lặp vòng chỉ trong một phần nhỏ thời gian chạy vòng lặp Python:

<!--en:371888f4-->
::: {.slide title="Kiểm tra khái niệm: kích thước, mở rộng quy mô và chân trời ngữ cảnh"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:4c864519-->
Hãy kiểm tra mức độ nắm vững quy luật tăng tham số RNN, phép chiếu theo batch và kết hợp tổ hợp mô hình:

<!--en:c7ca82ea-->
1. **Nhân đôi số chiều trạng thái ẩn ($h: 128 \to 256$):** Nếu ta nhân đôi $h$ từ $128$ lên $256$ trong khi giữ nguyên $d = 64$ và $|\mathcal{V}| = 1{,}027$, số lượng tham số của (a) $\mathbf{E}$, (b) $\mathbf{W}_{\textrm{xh}}$ và $\mathbf{W}_{\textrm{hq}}$, và (c) $\mathbf{W}_{\textrm{hh}}$ tăng theo đúng hệ số nào ($1\times, 2\times, 4\times$)?

<!--en:c37d0441-->
2. **Gom batch phép chiếu đầu vào khi huấn luyện so với khi suy luận:** Trong quá trình huấn luyện theo teacher forcing trên cửa sổ $T = 32$ bước, ta tính được $\mathbf{X}_{1:T}\mathbf{W}_{\textrm{xh}}$ cho cả 32 bước bằng một tích ma trận duy nhất trước vòng lặp thời gian. Vì sao tối ưu hóa này *không* áp dụng được khi sinh văn bản tự hồi quy qua 32 bước?

<!--en:197be394-->
3. **Vì sao mô hình trộn xác suất 50/50 chặn trên được độ bất ngờ:** Giả sử tại token $A$, $P_{\textrm{RNN}}(A) = 0.50$ và $P_{\textrm{KN}}(A) = 0.02$, còn tại token $B$, $P_{\textrm{RNN}}(B) = 0.02$ và $P_{\textrm{KN}}(B) = 0.50$. Hãy so sánh tổng số bit bất ngờ $-\log_2 P(A) - \log_2 P(B)$ của từng mô hình đơn lẻ với tổ hợp trộn tuyến tính $P_{\textrm{mix}} = \frac{1}{2}P_{\textrm{RNN}} + \frac{1}{2}P_{\textrm{KN}}$.

<!--en:3e03515d-->
::: {.slide title="Kiểm tra khái niệm: kích thước, mở rộng quy mô và chân trời ngữ cảnh (đáp án)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:5d07996c-->
1. **(a) $1\times$** ($\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ độc lập với $h$); **(b) $2\times$** ($\mathbf{W}_{\textrm{xh}} \in \mathbb{R}^{d \times h}$ và $\mathbf{W}_{\textrm{hq}} \in \mathbb{R}^{h \times |\mathcal{V}|}$ tăng tuyến tính theo $h$); **(c) $4\times$** ($\mathbf{W}_{\textrm{hh}} \in \mathbb{R}^{h \times h}$ tăng bậc hai theo $h^2$: $16{,}384 \to 65{,}536$).

<!--en:41ccc705-->
2. **Phụ thuộc nhân quả tuần tự:** Trong lúc sinh văn bản, chưa thể biết token đầu vào $x_{t+1}$ cho đến khi bước $t$ tính xong $\mathbf{H}_t$, chiếu ra $\mathbf{O}_t$ và lấy mẫu được $x_{t+1}$.

<!--en:201bf774-->
3. **Mô hình đơn lẻ:** $-\log_2(0.50) - \log_2(0.02) \approx 1.00 + 5.64 = 6.64\text{ bits}$ cho mỗi mô hình. **Mô hình trộn:** $P_{\textrm{mix}}(A) = P_{\textrm{mix}}(B) = 0.26$, chỉ tốn $2 \times (-\log_2 0.26) \approx 3.89\text{ bits}$ (tiết kiệm $2.75$ bit, bởi $\frac{1}{2}(p+q) \ge \frac{1}{2}\max(p,q)$ không bao giờ tốn quá $1$ bit so với chuyên gia tốt hơn).

<!--en:a7226355-->
::: {.slide title="Tóm tắt: toàn cảnh về mô hình ngôn ngữ RNN"}

<!--en:408fcbdb-->
[Các ý chính của mục]{.kicker}

<!--en:85e4e35f-->
| Thành phần / cơ chế | Dạng toán học | Kích thước ($b, T, d, h, \lvert\mathcal{V}\rvert$) | Ý chính về hệ thống và thống kê |

<!--en:6420688d-->
| **Tra cứu embedding** | $\mathbf{X}_t = \mathbf{E}[\mathbf{x}_t] = \textrm{one\_hot}(\mathbf{x}_t)\mathbf{E}$ | $\mathbf{E}: (\lvert\mathcal{V}\rvert, d)$, $\mathbf{X}: (T, b, d)$ | Truy xuất hàng $O(1)$; gradient thưa dưới SGD làm các hàng hiếm nhích rất chậm |

<!--en:a53d8398-->
| **Cập nhật trạng thái hồi tiếp** | $\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}})$ | $\mathbf{W}_{\textrm{xh}}: (d, h)$, $\mathbf{W}_{\textrm{hh}}: (h, h)$, $\mathbf{H}_t: (b, h)$ | Chiếm $11\%$ tham số cơ sở; trạng thái $512$ byte mỗi chuỗi ở mọi độ dài $T$ |

<!--en:d2353111-->
| **Phép chiếu đầu ra** | $\mathbf{O}_t = \mathbf{H}_t\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}$, $\hat{\mathbf{P}}_{t+1} = \textrm{softmax}(\mathbf{O}_t)$ | $\mathbf{W}_{\textrm{hq}}: (h, \lvert\mathcal{V}\rvert)$, $\mathbf{O}: (b, T, \lvert\mathcal{V}\rvert)$ | $59\%$ tham số cơ sở và $84\%$ phép toán MAC mỗi token tăng theo $\lvert\mathcal{V}\rvert$ |

<!--en:fc9ff7c6-->
| **Gọt gradient toàn cục** | $\mathbf{g} \leftarrow \min(1, \theta / \|\mathbf{g}\|)\mathbf{g}$ | Chuẩn toàn cục $\|\mathbf{g}\|$ trên toàn bộ $\Theta$ | Ngăn các cú vọt Jacobi bùng nổ phá hỏng trọng số tại $\eta = 4$ |

<!--en:89b1cd36-->
| **Chân trời ngữ cảnh hiệu dụng** | Mất mát tại vị trí cửa sổ $k \in \{1, \ldots, 32\}$ | Đi ngang quanh $\approx 2.12$ bpb khi $k \ge 4$ | RNN $\tanh$ thuần hòa với 3-gram Kneser–Ney: chỉ tận dụng 2–3 token cuối (gradient mờ dần, dữ liệu hạn chế hoặc cả hai) |
