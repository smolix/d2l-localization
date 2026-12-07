<!--en:dde63904-->
# Hai mô hình thử nghiệm

<!--en:c7ed911c-->
Các mô hình giải tích như thung lũng bậc hai hai chiều giải thích cách độ cong và nhiễu gradient chi phối những quy tắc cập nhật đơn giản, nhưng để đánh giá các bộ tối ưu hiện đại thì cần phải đo đạc thực nghiệm trên mạng nơ-ron thực tế. Vì sao AdamW bỏ xa SGD trên Transformer nhưng lại chỉ nhỉnh hơn đôi chút trên mạng tích chập? Muốn trả lời những câu hỏi như vậy, ta phải huấn luyện các mô hình thực thụ dưới một quy trình thực nghiệm có kiểm soát chặt chẽ.

<!--en:520d4aa5-->
Vì các lượt huấn luyện ngẫu nhiên luôn biến thiên qua những lần khởi tạo trọng số và rút minibatch khác nhau, sự chênh lệch giữa hai cấu hình bộ tối ưu chỉ thực sự có ý nghĩa khi nó vượt qua biên độ dao động giữa các lần chạy của cùng một cấu hình. Mục này định nghĩa hai kiến trúc chuẩn được sử dụng xuyên suốt phần còn lại của chương: mô hình ngôn ngữ Transformer cấp độ byte `TinyLM` ($470{,}784$ tham số) và bộ phân loại tích chập `FashionCNN` ($421{,}642$ tham số), đi kèm vòng lặp huấn luyện dùng chung, khung quét tốc độ học, các phép đo cơ sở với SGD và ngưỡng ý nghĩa thống kê.

<!--en:4bfce7ff-->
## Mô hình ngôn ngữ TinyLM

<!--en:92b2a721-->
`TinyLM` là một mô hình ngôn ngữ cấp độ byte tự hồi quy chuyên dự đoán byte UTF-8 kế tiếp ($V = 256$) khi biết cửa sổ ngữ cảnh gồm $64$ byte liên tiếp (:numref:`sec_text-sequence`). Một lượt chạy tiêu chuẩn gồm $2{,}000$ bước với minibatch $64$ cửa sổ sẽ xử lý $2{,}000 \times 64 \times 64 \approx 8.2 \times 10^6$ byte đích. Để tránh lặp lại các mẫu huấn luyện (vốn sẽ làm nhập nhằng giữa tốc độ tối ưu hóa và sự ghi nhớ dữ liệu), ta huấn luyện trên phân mảnh đầu tiên của tập WikiText-103 :cite:`Merity.Xiong.Bradbury.ea.2016` ($\sim 2.7 \times 10^8$ byte UTF-8 từ các bài viết Wikipedia). Mỗi minibatch huấn luyện lấy mẫu $64$ cửa sổ tại các vị trí dịch byte ngẫu nhiên, nhờ vậy một lượt chạy $2{,}000$ bước chỉ đi qua $\sim 3\%$ kho ngữ liệu và mỗi bước huấn luyện đều đánh giá văn bản mới. Perplexity trên tập kiểm định được đo trên các cửa sổ liên tiếp không chồng lấn của tập kiểm định cỡ $1.1 \times 10^6$ byte.

<!--en:85b3351e-->
Khởi tạo `WikiText103(batch_size=64, num_steps=64)` sẽ tải các phân mảnh huấn luyện và kiểm định, đồng thời giải mã $300$ byte mở đầu của kho ngữ liệu:

<!--en:82de5a9a-->
### Kiến trúc và các nhóm tham số

<!--en:0e93031e-->
`TinyLM` là mạng Transformer chỉ gồm bộ giải mã hai khối (:numref:`chap_transformers`) với bề rộng embedding $d_{\text{model}} = 128$, $2$ đầu chú ý nhân quả và một mạng MLP GELU hai tầng có bề rộng ẩn $4 d_{\text{model}} = 512$ trong mỗi khối. Mỗi tầng con đều đặt LayerNorm ở phía trước (:numref:`subsec_layer-normalization-in-bn`) và bọc trong kết nối phần dư, theo sau là một LayerNorm cuối cùng và đầu ra tuyến tính chiếu sang $256$ logit byte. Các hàng của bảng embedding được khởi tạo từ $\mathcal{N}(0, 1)$, còn toàn bộ trọng số và hệ số điều chỉnh tuyến tính được rút theo phân phối đều trên $[-1/\sqrt{\text{fan-in}}, 1/\sqrt{\text{fan-in}}]$.

<!--en:1577e145-->
Dưới góc nhìn của bộ tối ưu, $470{,}784$ tham số của `TinyLM` chia thành ba nhóm cấu trúc rõ rệt mà các mục sau sẽ xử lý khác nhau (chẳng hạn khi áp dụng suy giảm trọng số tách rời ở :numref:`sec_adamw` và trực giao hóa ma trận ở :numref:`sec_muon`):

<!--en:aea00d9d-->
* **Bảng embedding ($9\%$):** các bảng tra cứu (`token_emb`, `pos_emb`) có từng hàng nhận gradient thưa tỷ lệ với tần suất xuất hiện của token.

<!--en:f8920a74-->
* **Ma trận trọng số ($90\%$):** các ma trận chiếu 2D đặc (`qkv`, `proj`, hai tầng MLP trong mỗi khối và `head`).

<!--en:ab5bee45-->
* **Vector 1D ($<1\%$):** các hệ số điều chỉnh tuyến tính cùng vector co giãn và dịch chuyển của LayerNorm.

<!--en:db57fa92-->
## Bộ phân loại ảnh FashionCNN

<!--en:7a6b8dd0-->
Vì thứ hạng các bộ tối ưu trên Transformer khác rất xa thứ hạng trên mạng tích chập, bài toán chuẩn thứ hai của ta là `FashionCNN` – bộ phân loại cho ảnh Fashion-MNIST cỡ $28 \times 28$ (:numref:`sec_fashion_mnist`). Hai chặng gồm tích chập $3 \times 3$ + ReLU + gộp cực đại $2 \times 2$ ($32$ và $64$ kênh) giảm độ phân giải không gian xuống $64 \times 7 \times 7$, theo sau là hai tầng tuyến tính ($3{,}136 \to 128 \to 10$). Toàn bộ các tầng đều khởi tạo đều trên $\pm 1/\sqrt{\text{fan-in}}$, tổng cộng gồm $421{,}642$ tham số.

<!--en:3108b759-->
Ta kiểm tra bằng `d2l.num_params` để xác nhận `FashionCNN` có $421{,}642$ tham số huấn luyện được:

<!--en:a1705428-->
Với kích thước batch $256$, một lượt chạy $2{,}000$ bước đi qua $\sim 8.5$ lượt trên $60{,}000$ ảnh huấn luyện của Fashion-MNIST, vì vậy ta báo cáo thêm độ chính xác trên tập kiểm tra giữ lại bên cạnh mất mát huấn luyện thông qua hàm `evaluate_accuracy`:

<!--en:b1886d7f-->
## Khung huấn luyện và các hàm hỗ trợ đánh giá

<!--en:022079bf-->
Cả hai mô hình đều ánh xạ một minibatch sang logit và cực tiểu hóa mất mát entropy chéo trung bình trong một ngân sách bước cố định. :numref:`tab_test-models-helpers` tóm tắt vòng lặp huấn luyện và các hàm tiện ích đánh giá được lưu trong `d2l`.

<!--en:0088b011-->
:Các hàm huấn luyện và đánh giá dùng chung được lưu trong `d2l`.

<!--en:ef8bc5c6-->
| Hàm | Chức năng |

<!--en:5b24ab20-->
| `train_steps` | Huấn luyện trong `num_steps` bước (hoặc cho tới khi `stop(step)` thỏa mãn) và trả về dãy mất mát entropy chéo ở từng bước |

<!--en:0ef63dc5-->
| `lm_perplexity` | Tính perplexity theo token $\exp(\text{mean cross-entropy})$ qua một bộ lặp các batch (:numref:`sec_language-model`) |

<!--en:6b82c432-->
| `evaluate_accuracy` | Tính độ chính xác phân loại qua một bộ lặp các batch |

<!--en:bee000c7-->
| `final_loss` | Trung bình của $k=100$ giá trị mất mát ở các bước cuối (`inf` nếu phân kỳ) |

<!--en:45cbf257-->
| `smooth` | Trung bình khối trên các cửa sổ liên tiếp gồm $k=25$ giá trị mất mát để vẽ đồ thị |

<!--en:ac7179ca-->
| `steps_to_reach` | Bước đầu tiên mà tại đó mất mát làm trơn $25$ bước giảm chạm ngưỡng `target` (hoặc `None`) |

<!--en:f3b83a5f-->
| `lr_sweep` | Huấn luyện từ cùng bộ trọng số khởi tạo qua một danh sách tốc độ học, trả về các đường cong mất mát và điểm đánh giá |

<!--en:13fddbea-->
Trước hết ta lập trình `train_steps`, hàm cực tiểu hóa entropy chéo trung bình qua `num_steps` minibatch (bỏ qua nhãn đệm `-100`) hoặc dừng sớm khi điều kiện tùy chọn `stop(step)` thỏa mãn:

<!--en:040ec40d-->
Tiếp theo, `lm_perplexity` đánh giá mô hình ngôn ngữ ở chế độ suy luận qua một bộ lặp minibatch và trả về $\exp(\text{mean cross-entropy})$ trên mỗi token:

<!--en:e22848ec-->
Để tóm tắt và vẽ đồ thị chuỗi mất mát theo bước vốn nhiều nhiễu, `final_loss` tính trung bình $k = 100$ bước cuối, `smooth` tính trung bình theo từng khối $25$ bước và `steps_to_reach` tìm bước đầu tiên mà đường mất mát đã làm trơn chạm tới `target`:

<!--en:c563d9f3-->
Cuối cùng, `lr_sweep` huấn luyện một mô hình mới từ cùng hạt giống ngẫu nhiên `seed` ứng với từng tốc độ học trong `lrs`, tùy chọn gọi `evaluate(model)` sau mỗi `every` bước:

<!--en:9c701936-->
## Lượt chạy SGD minibatch cơ sở và quy trình thực nghiệm

<!--en:259b797c-->
Bây giờ ta thiết lập đường cơ sở bằng SGD minibatch tốc độ học hằng ($2{,}000$ bước, không động lượng và không suy giảm trọng số). Trên `TinyLM`, mô hình chưa huấn luyện xuất phát nhỉnh hơn một chút so với entropy chéo của phân phối đều $\ln 256 \approx 5.55$ nat/byte (ở mức $\sim 5.71$ nat/byte do phương sai logit ban đầu; Bài tập :exref:`ex_test-models-initial-loss`). Xét các mốc tham chiếu trên WikiText-103, bảng tần suất byte đơn (unigram) đạt $\sim 3.2$ nat/byte còn bảng cặp byte liên tiếp (bigram) đạt $\sim 2.5$ nat/byte (Bài tập :exref:`ex_test-models-landmarks`). :numref:`fig_opt_loss_landmarks` đặt tất cả các cột mốc này lên chung một thang đo; mọi giá trị mất mát trong chương này đều có thể đọc và đối chiếu trực tiếp trên thang đó.

<!--en:78c7f4d1-->
![Các mốc mất mát cho bài toán mô hình hóa ngôn ngữ cấp độ byte trên WikiText-103. Màu xám: `TinyLM` chưa huấn luyện và phép đoán đều. Màu xanh dương: bảng tần suất byte unigram và bigram. Màu cam: `TinyLM` sau $2{,}000$ bước SGD được đo bên dưới, và sau các lượt chạy đã tinh chỉnh tốt nhất ở phần sau của chương.](../img/mdl-opt-loss-landmarks.svg)

<!--en:494e346f-->
Trước tiên ta định nghĩa các bao đóng khởi tạo mô hình và SGD thuần túy gồm `make_lm`, `sgd` và `new_seed`:

<!--en:8eabc941-->
Chạy `lr_sweep` trên `TinyLM` qua $\eta \in \{0.1, 0.5, 2.5\}$ và vẽ mất mát theo bước đối chiếu với đường cơ sở đoán đều $\ln 256$ làm hiện rõ ba chế độ tốc độ học kinh điển:

<!--en:6d311fc4-->
* **Quá cao ($\eta = 2.5$):** Vượt quá ngưỡng ổn định cục bộ $2/L$ ngay sau bước đầu tiên và phân kỳ ra `inf` chỉ trong vòng mười bước.

<!--en:181111b7-->
* **Quá thấp ($\eta = 0.1$):** Hạ trơn tru nhưng ì ạch, chỉ đạt $\sim 2.5$ nat/byte (ngang mức bigram) tại bước $2{,}000$.

<!--en:82af186b-->
* **Tinh chỉnh tốt ($\eta = 0.5$):** Xuất hiện vài gai nhọn quá độ ngắn ở giai đoạn đầu khi mạng đi qua các vùng có độ cong lớn, sau đó nhanh chóng hồi phục và hạ xuống khoảng $2.1$ nat/byte.

<!--en:36867443-->
Trên `FashionCNN`, SGD thuần túy tại $\eta = 0.3$ đạt mất mát huấn luyện $\sim 0.22$ và độ chính xác kiểm tra giữ lại $\sim 90\%$:

<!--en:1853090e-->
### Quy trình so sánh và ngưỡng ý nghĩa thống kê

<!--en:6343c31a-->
Tuân theo tài liệu *Deep Learning Tuning Playbook* :cite:`Godbole.Dahl.Gilmer.ea.2023`, muốn so sánh công bằng hai bộ tối ưu thì bắt buộc phải coi tốc độ học $\eta$ là một **siêu tham số nhiễu** (nuisance hyperparameter) cần được quét độc lập cho từng phương pháp (`lr_sweep` trên lưới chia đều theo thang log từ cùng bộ trọng số khởi tạo), thay vì đem so hai bộ tối ưu tại một tốc độ học dùng chung tùy tiện :cite:`Schmidt.Schneider.Hennig.2021`. Song song với mức mất mát thấp nhất đạt được tại tốc độ học tối ưu của từng bộ tối ưu, ta còn theo dõi **miền tốc độ học khả dụng** của nó (các điểm lưới kết thúc trong phạm vi $0.15$ nat tính từ giá trị tối ưu).

<!--en:30e270a5-->
Qua $5$ hạt giống ngẫu nhiên độc lập tại một tốc độ học đã tinh chỉnh tốt, mất mát huấn luyện trung bình $100$ bước cuối (`final_loss`) và mất mát kiểm định của `TinyLM` dao động $\sim 0.01\text{--}0.015$ nat, trong khi `FashionCNN` dao động $\sim 0.02$ ở mất mát huấn luyện và $\sim 1\%$ ở độ chính xác kiểm tra. Chọn biên an toàn thận trọng gấp $3\times$ khoảng biến thiên đó, ta chỉ xem sự khác biệt giữa hai lượt chạy đơn lẻ là có ý nghĩa thống kê khi nó vượt quá **$0.05$ nat** trên `TinyLM` hoặc **$0.06$ mất mát huấn luyện ($3\%$ độ chính xác kiểm tra)** trên `FashionCNN`; những chênh lệch nhỏ hơn được xem là hòa nhau trừ phi được xác nhận qua trung bình nhiều hạt giống.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:470421c0-->
Các phép đối sánh thực nghiệm của chúng ta kết hợp hai bài toán chuẩn mạng nơ-ron bổ trợ nhau: `TinyLM` ($470{,}784$ tham số gồm $90\%$ ma trận chiếu 2D, $9\%$ bảng embedding và $<1\%$ vector 1D) được huấn luyện theo chế độ dòng dữ liệu một lượt trên các cửa sổ $64$ byte ngẫu nhiên của WikiText-103 để mỗi bước trong $2{,}000$ bước đều đánh giá văn bản mới; và `FashionCNN` ($421{,}642$ tham số) được huấn luyện $\sim 8.5$ epoch trên các minibatch $256$ ảnh của Fashion-MNIST, đánh giá qua cả mất mát huấn luyện lẫn độ chính xác kiểm tra giữ lại. Các mức entropy byte dạng đóng và đếm tần suất (đều, unigram và bigram) định chuẩn thang đo mất mát cho `TinyLM` trước cả khi quá trình huấn luyện bắt đầu. Để tách bạch cải tiến thuật toán thực chất khỏi độ nhạy theo siêu tham số và hạt giống, mọi phép so sánh đều quét tốc độ học $\eta$ độc lập cho từng bộ tối ưu từ cùng bộ trọng số khởi tạo, báo cáo đồng thời mức mất mát tối ưu và miền tốc độ học khả dụng đối chiếu với ngưỡng ý nghĩa thống kê đa hạt giống là $0.05$ nat trên `TinyLM` ($0.06$ mất mát hoặc $3\%$ độ chính xác trên `FashionCNN`).

<!--en:2294243a-->
## Bài tập

<!--en:2ba63d7a-->
1. **Mất mát ban đầu trước khi huấn luyện.**
   :exlabel:`ex_test-models-initial-loss`
    1. Nếu các logit $z_1, \ldots, z_V$ được rút độc lập cùng phân phối từ $\mathcal{N}(0, s^2)$ và độc lập với nhãn đích, hãy dùng xấp xỉ $\sum_{i=1}^V e^{z_i} \approx V \mathbb{E}[e^{z_i}] = V e^{s^2/2}$ để chứng minh rằng kỳ vọng entropy chéo ban đầu xấp xỉ $\ln V + s^2 / 2$.
    1. Biết đầu ra của LayerNorm có kỳ vọng $0$, phương sai $1$ và trọng số cùng hệ số điều chỉnh của tầng đầu ra được rút từ $\mathcal{U}(-1/\sqrt{128}, 1/\sqrt{128})$, hãy chứng minh rằng $s^2 = 129/384 \approx 1/3$ và $\ln 256 + 1/6 \approx 5.71$ nat, khớp với mất mát ở bước $1$ của `TinyLM`. Mất mát ban đầu sẽ bằng bao nhiêu nếu trọng số và hệ số điều chỉnh của tầng đầu ra được khởi tạo bằng không?

<!--en:b5b43baf-->
1. [code] **Chẩn đoán đường cong mất mát trên `FashionCNN`.** Hãy huấn luyện `FashionCNN` bằng SGD thuần túy qua $\eta \in \{0.003, 0.03, 0.3, 1.0\}$ và vẽ mất mát theo bước trên trục bước logarit đối chiếu với đường cơ sở đoán đều $\ln 10 \approx 2.3026$. Với lượt chạy bị kẹt đứng gần $\ln 10$, hãy kiểm tra tỷ lệ kích hoạt ReLU chết trên một minibatch để giải thích vì sao gradient triệt tiêu.
   :exlabel:`ex_test-models-diagnosis`

<!--en:055aec60-->
1. [code] **Rìa phân kỳ trên `TinyLM`.** Hãy quét SGD thuần túy trên `TinyLM` qua $\eta \in \{0.7, 1.0, 1.4, 2.0\}$ trên $5$ hạt giống (`lr_sweep(..., verbose=False)`). Hãy ghi lại tỷ lệ sống sót, bước mà các lượt phân kỳ bị sụp đổ và mức mất mát thấp nhất trong các lượt sống sót.
   :exlabel:`ex_test-models-edge`

<!--en:f4f8c6ab-->
1. [code] **Độ trải đa hạt giống và sai số chuẩn.** ● Hãy chạy $20$ hạt giống của `TinyLM` với AdamW (:numref:`sec_adam`) tại $\eta = 3 \times 10^{-3}$ (`weight_decay=0`), so sánh độ lệch chuẩn mẫu $\sigma$ của `final_loss` với ước lượng từ khoảng biến thiên chuẩn $\text{range}/3.7$, và tính xem cần bao nhiêu hạt giống $k$ để phát hiện mức chênh lệch $0.005$ nat ở ngưỡng hai lần sai số chuẩn ($\sigma\sqrt{2/k}$).
   :exlabel:`ex_test-models-range`

<!--en:1ba2a463-->
1. [code] **Mất mát huấn luyện so với mất mát kiểm định và hiện tượng quá khớp trên ngữ liệu nhỏ.**
   :exlabel:`ex_test-models-held-out`
    1. Hãy giải thích vì sao `final_loss` (trung bình trên $100$ bước huấn luyện cuối) lại hơi cao hơn ($0.02\text{--}0.03$ nat) so với mất mát kiểm định sau bước $2000$ trên `TinyLM`, đồng thời kiểm chứng bằng cách đánh giá mô hình cuối cùng trên các cửa sổ huấn luyện giữ lại.
    1. Hãy giới hạn kho ngữ liệu xuống còn $100{,}000$ byte qua `WikiText103(batch_size=64, num_steps=64, num_train=100000)` ($\sim 80$ epoch trong $2{,}000$ bước) và vẽ đường cong mất mát huấn luyện so với kiểm định sau mỗi $250$ bước (`every=250`).

<!--en:e0b83862-->
1. [code] **Các cột mốc $n$-gram dựa trên đếm tần suất.** Hãy tính entropy byte unigram thực nghiệm ($\sim 3.2$ nat) cùng entropy chéo của bigram ($\sim 2.5$ nat) và trigram có làm trơn cộng một từ $10^7$ byte huấn luyện đầu tiên của `WikiText103` khi đánh giá trên tập kiểm định, rồi so sánh chúng với mất mát sau $2{,}000$ bước của SGD (khoảng $2.1$ nat) và của AdamW ($1.59$ nat, :numref:`sec_adam`) trên `TinyLM`.
   :exlabel:`ex_test-models-landmarks`

<!--en:700b0975-->
[Thảo luận](https://d2l.discourse.group/t/36884)

<!--en:220a2215-->
Hai mô hình thử nghiệm: TinyLM và FashionCNN<br>**Transformer cấp độ byte · bộ phân loại tích chập · các mốc mất mát dựa trên đếm tần suất · quy trình quét tốc độ học · ngưỡng ý nghĩa đa hạt giống**

<!--en:c4792d67-->
::: {.slide title="Từ hàm bậc hai giải được đến các bài toán chuẩn mạng nơ-ron"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:f31c97d2-->
- **Vì sao hàm bậc hai là chưa đủ:** Mạng nơ-ron có độ nhọn $\lambda_{\max}(\mathbf{x}_t)$ biến thiên liên tục, độ chênh lệch gradient tới $40\times$ giữa các tầng và phương sai ngẫu nhiên theo hạt giống.

<!--en:3c69060d-->
- **Ba trụ cột thực nghiệm:**
  1. **Hai mô hình bổ trợ nhau:** `TinyLM` (Transformer cấp byte duyệt một lượt) và `FashionCNN` (CNN ảnh huấn luyện nhiều epoch).
  2. **Các mốc mất mát không cần huấn luyện:** Entropy byte dạng đóng của dự đoán đều, unigram và bigram.
  3. **Quy trình tinh chỉnh công bằng:** Quét tốc độ học độc lập cho từng nhánh từ cùng hạt giống kèm ngưỡng ý nghĩa thống kê $3\times$ độ trải đa hạt giống.

<!--en:dc37875f-->
::: {.slide title="Bài toán chuẩn 1: TinyLM trên dòng byte WikiText-103 duyệt một lượt"}

<!--en:a94e4287-->
[Bài toán chuẩn mô hình hóa ngôn ngữ]{.kicker}

<!--en:758186fe-->
- **Dự đoán byte tự hồi quy ($V = 256$):** Dự đoán byte UTF-8 tiếp theo từ cửa sổ ngữ cảnh gồm $64$ byte liên tiếp.

<!--en:1228b174-->
- **Chế độ dòng dữ liệu một lượt:**
  - Kho ngữ liệu: Phân mảnh đầu tiên của WikiText-103 ($\sim 2.7 \times 10^8$ byte UTF-8 từ các bài viết Wikipedia).
  - Minibatch: $b = 64$ cửa sổ dài $64$ byte ($4{,}096$ byte đích/bước) lấy mẫu tại các vị trí dịch byte ngẫu nhiên.
  - Một lượt chạy $2{,}000$ bước xử lý $8.2 \times 10^6$ byte ($\sim 3\%$ kho ngữ liệu), nên mọi bước huấn luyện đều gặp văn bản mới chưa từng thấy mà không có hiện tượng học thuộc lòng.

<!--en:6785d680-->
::: {.slide title="Bên trong TinyLM: kiến trúc Transformer chỉ gồm bộ giải mã"}

<!--en:e2318e9f-->
[Cấu trúc Transformer]{.kicker}

<!--en:12d364fc-->
- **Embedding:** $\mathbf{H}_0 = \mathbf{E}_{\text{tok}}(\mathbf{X}) + \mathbf{E}_{\text{pos}}(0..63) \in \mathbb{R}^{B \times 64 \times 128}$, khởi tạo từ $\mathcal{N}(\mathbf{0}, \mathbf{I})$.

<!--en:12fc287a-->
- **Hai khối phần dư chuẩn hóa trước ($d_{\text{model}} = 128, 2\text{ heads}$):**
  $$\mathbf{H} \leftarrow \mathbf{H} + \text{CausalMHA}(\text{LN}_1(\mathbf{H}))$$
  $$\mathbf{H} \leftarrow \mathbf{H} + \text{MLP}_{\text{GELU}}(\text{LN}_2(\mathbf{H}))$$

<!--en:ba0680d6-->
- **Đầu đọc ra:** $\text{Linear}_{128 \to 256}(\text{LN}(\mathbf{H}))$ khởi tạo từ $\mathcal{U}(-1/\sqrt{\text{fan-in}}, 1/\sqrt{\text{fan-in}})$.

<!--en:b988fbac-->
::: {.slide title="Kiểm kê tham số của TinyLM: ba nhóm cấu trúc"}

<!--en:02b290ea-->
[Tham số nằm ở đâu]{.kicker}

<!--en:ee465477-->
Đối với một bộ tối ưu, $470{,}784$ tham số của `TinyLM` chia thành ba nhóm cấu trúc tách biệt:

<!--en:162a45a9-->
- **1. Ma trận trọng số 2D đặc ($425{,}984$ tham số, $90.5\%$):** Bốn ma trận khối mỗi tầng (`qkv` cỡ $128 \to 384$, `proj` cỡ $128 \to 128$, `mlp` cỡ $128 \to 512 \to 128$) cùng đầu ra `head` ($128 \to 256$). Chịu suy giảm trọng số trong AdamW (§{sec_adam}); các ma trận nội bộ được trực giao hóa trong Muon (§{sec_muon}).

<!--en:c23d8e09-->
- **2. Bảng tra cứu embedding ($40{,}960$ tham số, $8.7\%$):** `token_emb` ($256 \times 128$) và `pos_emb` ($64 \times 128$); nhận gradient thưa theo hàng tỷ lệ thuận với tần suất byte.

<!--en:841fe259-->
- **3. Vector 1D ($3{,}840$ tham số, $0.8\%$):** Hệ số điều chỉnh tuyến tính và tham số co giãn / dịch chuyển của LayerNorm.

<!--en:7629fbcb-->
::: {.slide title="Kiểm kê tham số của TinyLM: ba nhóm cấu trúc (tiếp)" layout="tall-output"}

<!--en:02b290ea-2-->
[Tham số nằm ở đâu]{.kicker}

<!--en:a3cf562e-->
Bảng kiểm kê liệt kê từng tensor tham số kèm kích thước và số lượng phần tử, sau đó tổng hợp theo ba nhóm:

<!--en:7ae2af0e-->
::: {.slide title="Bài toán chuẩn 2: FashionCNN trên ảnh Fashion-MNIST"}

<!--en:8958999d-->
[Bộ phân loại tích chập]{.kicker}

<!--en:beb410b2-->
- **Vì sao cần kiến trúc thứ hai?** Khoảng cách hiệu năng rất lớn giữa các bộ tối ưu trên Transformer thường thu hẹp đáng kể trên mạng tích chập.

<!--en:d5aa8d00-->
- **Kiến trúc ($421{,}642$ tham số):**
  - `conv1` ($1 \to 32$, $3 \times 3$, ReLU, cửa sổ $2 \times 2$ gộp cực đại $\to 32 \times 14 \times 14$): $320$ tham số.
  - `conv2` ($32 \to 64$, $3 \times 3$, ReLU, cửa sổ $2 \times 2$ gộp cực đại $\to 64 \times 7 \times 7$): $18{,}496$ tham số.
  - `fc1` ($3{,}136 \to 128$, ReLU): $401{,}536$ tham số (**chiếm $95\%$ tổng số**).
  - `fc2` ($128 \to 10$ logit): $1{,}290$ tham số.

<!--en:7dad6f1f-->
::: {.slide title="Đặt hai bài toán chuẩn mạng nơ-ron cạnh nhau"}

<!--en:fdeedfc1-->
[Hai chế độ bổ trợ]{.kicker}

<!--en:1d5a9879-->
- **Duyệt một lượt so với lặp nhiều epoch ($2{,}000$ bước):**
  - `TinyLM` chỉ đi qua $0.03$ epoch ($3\%$ của $270\text{M}$ byte) – gặp văn bản mới ở mọi bước và không học thuộc lòng.
  - `FashionCNN` đi qua $8.5$ epoch ($512\text{K}$ lượt đánh giá trên $60\text{K}$ ảnh) nên cần độ chính xác kiểm tra giữ lại để theo dõi hiện tượng quá khớp.

<!--en:c1da6721-->
- **Hình học tham số bổ trợ:**
  - `TinyLM` trải $90.5\%$ trọng số qua $9$ ma trận Transformer kèm các bảng embedding thưa; `FashionCNN` dồn $95\%$ trọng số vào riêng tầng `fc1`.

<!--en:69e4e941-->
::: {.slide title="Khung huấn luyện dùng chung và các hàm tiện ích đánh giá"}

<!--en:f3b6b203-->
[Hạ tầng thực nghiệm]{.kicker}

<!--en:4713b686-->
- **Quét và vòng lặp có kiểm soát (`lr_sweep`, `train_steps`):** Sao chép cùng một bộ trọng số khởi tạo ngẫu nhiên trên khắp lưới $\eta$ chia đều theo thang log và chạy $T = 2{,}000$ minibatch.

<!--en:366e23cb-->
- **Thước đo quỹ đạo làm trơn (`final_loss`, `steps_to_reach`):** Lấy trung bình $k = 100$ bước mất mát cuối cùng và tìm khối $25$ bước đầu tiên chạm ngưỡng mục tiêu.

<!--en:2f8bb849-->
- **Đánh giá trên tập giữ lại (`lm_perplexity`, `evaluate_accuracy`):** Chấm điểm trên $1.1\text{M}$ byte kiểm định hoặc $10{,}000$ ảnh kiểm tra ở chế độ suy luận.

<!--en:04419847-->
::: {.slide title="Các mốc lý thuyết thông tin trước khi huấn luyện"}

<!--en:897bf9d4-->
[Hiệu chuẩn thang đo mất mát]{.kicker}

<!--en:2a46ed1d-->
- **Bước 1 chưa huấn luyện ($\approx 5.71$ nat):** Các logit đầu ra ngẫu nhiên $z_i \sim \mathcal{N}(0, s^2)$ với $s^2 \approx 1/3$ cộng thêm lượng phạt phương sai $s^2/2 \approx 0.17$ cao hơn phân phối đều.

<!--en:18a5a3ee-->
- **Đoán ngẫu nhiên đều ($5.55$ nat):** $\ln 256$ (trên `FashionCNN` là $\ln 10 \approx 2.30$).

<!--en:5e0ace5b-->
- **Tần suất byte unigram ($\approx 3.18$ nat):** Phân phối đếm byte UTF-8 biên không dùng ngữ cảnh.

<!--en:99b50ddd-->
- **Bảng bigram ($\approx 2.50$ nat):** Phân phối có điều kiện $p(b_t \mid b_{t-1})$; vượt mốc $2.50$ nat chứng tỏ mô hình đã học được ngữ cảnh nhiều byte.

<!--en:36fd5241-->
::: {.slide title="Đường cơ sở SGD minibatch trên TinyLM qua ba tốc độ học"}

<!--en:72836ade-->
[Ba chế độ kinh điển]{.kicker}

<!--en:d89bfaad-->
- Quét SGD minibatch thuần túy (không động lượng, không suy giảm trọng số, $2{,}000$ bước) qua $\eta \in \{0.1, 0.5, 2.5\}$ từ cùng trọng số khởi tạo cho thấy ba quỹ đạo tách biệt:
  - **$\eta = 0.1$ (xanh dương):** Giảm đơn điệu, trơn tru nhưng kết thúc ở **khoảng $2.5$ nat** – vừa vặn chạm mốc bảng bigram ($2.5$).
  - **$\eta = 0.5$ (cam):** Vọt lên $>1$ nat trong $30$ bước đầu, sau đó hồi phục và hạ xuống **khoảng $2.1$ nat**.
  - **$\eta = 2.5$ (xanh lá):** Giảm ở bước 1, bùng nổ vượt $6$ nat ở bước 2 và phân kỳ ra **`inf`** trong vòng $10$ bước.

<!--en:03a3bafa-->
::: {.slide title="Chẩn đoán các dạng thất bại tốc độ học từ đường cong mất mát"}

<!--en:b6ed3036-->
[Đọc nhật ký huấn luyện]{.kicker}

<!--en:f7919ea4-->
- **$\eta = 0.1$ (Thiếu ngân sách quãng đường đi):** Đường giảm trơn vẫn đang đi xuống tại bước $2{,}000$; tổng quãng đường tích lũy $B_T = \eta T = 200$ quá ngắn $\to$ **tăng $\eta$**.

<!--en:4e0effa8-->
- **$\eta = 0.5$ (Sát ngưỡng độ nhọn ban đầu $2/L$):** Vọt gai $>1$ nat ở các bước $1\text{--}30$ rồi hạ nhanh xuống khoảng $2.1$ nat $\to$ **thêm khởi động tốc độ học (§{sec_scheduler}) hoặc gọt gradient (§{sec_practice})**.

<!--en:4dfe1837-->
- **$\eta = 2.5$ (Vượt quá $2/\lambda_{\max}$):** Bước 1 vọt lố sang vùng hố dốc hơn và phân kỳ ra `inf` $\to$ **giảm $\eta$**.

<!--en:9f254e8b-->
::: {.slide title="Đường cơ sở SGD minibatch trên FashionCNN"}

<!--en:97e37b0e-->
[Đường cơ sở phân loại]{.kicker}

<!--en:c1318232-->
- Chạy đúng vòng lặp `train_steps` $2{,}000$ bước đó trên `FashionCNN` ($b = 256$ ảnh) với SGD thuần túy tại $\eta = 0.3$ thiết lập đường cơ sở phân loại ảnh:
  - **Mất mát huấn luyện cuối:** $\approx 0.22\text{--}0.23$ nat (giảm từ mức đoán đều $\ln 10 \approx 2.30$).
  - **Độ chính xác kiểm tra giữ lại:** $\approx 89.5\%\text{--}90.5\%$.

<!--en:4db63b4c-->
- Kết hợp lại, **`TinyLM` (khoảng $2.1$ nat với SGD thuần túy)** và **`FashionCNN` (mất mát $0.22$ / độ chính xác kiểm tra $90\%$)** đóng vai trò mốc cơ sở tham chiếu cho §{sec_momentum}–§{sec_practice}.

<!--en:9ff6b5fc-->
::: {.slide title="So sánh công bằng: quy trình xử lý siêu tham số nhiễu"}

<!--en:0663da23-->
[Thiết kế thực nghiệm]{.kicker}

<!--en:48de5ec1-->
- **Vì sao so sánh cố định $\eta$ thất bại:** SGD thuần túy nhân trực tiếp với gradient thô ($\eta^\star \approx 0.5$), trong khi AdamW chuẩn hóa độ dài bước cập nhật ($\eta^\star \approx 3 \times 10^{-3}$).

<!--en:4f06b001-->
- **Tinh chỉnh siêu tham số nhiễu (Godbole và cộng sự, 2023):** Quét $\eta$ độc lập trên lưới thang log cho từng nhánh bộ tối ưu từ cùng bộ trọng số khởi tạo.

<!--en:00643857-->
- **Báo cáo cả đỉnh hiệu năng lẫn bề rộng miền ổn định:** Trích xuất điểm số tối ưu tại $\eta^\star$ *cùng với* miền tốc độ học khả dụng kết thúc trong phạm vi $+0.15$ nat quanh $\eta^\star$.

<!--en:344a5c0f-->
::: {.slide title="Báo cáo đồng thời hiệu năng đỉnh và miền tốc độ học khả dụng"}

<!--en:83d1b931-->
[Độ bền vững so với điểm số đỉnh]{.kicker}

<!--en:b9a56cf1-->
Khi đánh giá phép quét tốc độ học `lr_sweep` trên lưới chia theo thang log (ví dụ bước nhảy hệ số $\sim 3\times$), ta trích xuất hai thước đo riêng biệt cho mỗi bộ tối ưu:

<!--en:665eaf1a-->
- **1. Điểm số đã tinh chỉnh tại điểm tối ưu trên lưới $\eta^\star$:** Giá trị `final_loss` (hoặc mất mát kiểm định) thấp nhất đạt được qua các điểm lưới đã thử khi xuất phát từ cùng trọng số khởi tạo.

<!--en:c28894b8-->
- **2. Miền tốc độ học khả dụng:** Khoảng trải của các tốc độ học trên lưới kết thúc trong phạm vi **$+0.15$ nat** so với mức tối ưu ($>10\times$ độ trải đa hạt giống).
  - *Ví dụ trên `TinyLM`:* Với SGD thuần túy trên $\{0.1, 0.5, 2.5\}$, chỉ có duy nhất một điểm lưới ($\eta = 0.5$ ở mức khoảng $2.1$ nat) là khả dụng ($\eta = 0.1$ kém hơn khoảng $0.35$ nat; $\eta = 2.5$ phân kỳ ra `inf`).
  - Như ta sẽ thấy ở §{sec_adam}–§{sec_muon}, các bộ tối ưu thích nghi và trực giao hóa mở rộng cửa sổ khả dụng này trải rộng suốt một bậc độ lớn ($10^{-3}$ đến $10^{-2}$ hoặc $3 \times 10^{-2}$).

<!--en:afa251ce-->
::: {.slide title="Độ trải đa hạt giống và ngưỡng ý nghĩa thống kê 3×"}

<!--en:cc684e1e-->
[Tính chặt chẽ thống kê]{.kicker}

<!--en:bce57f3d-->
- **Biến thiên giữa các hạt giống:** Thay đổi trọng số khởi tạo và thứ tự rút minibatch làm khoảng biến thiên qua 5 hạt giống xê dịch $0.010\text{--}0.015$ nat trên `TinyLM` và $0.8\%\text{--}1.0\%$ độ chính xác trên `FashionCNN`.

<!--en:c6f0da15-->
- **Ngưỡng quyết định $3\times$ cho lượt chạy đơn:**
  - **`TinyLM`:** Đòi hỏi mức cải thiện **$\ge 0.05$ nat/byte**.
  - **`FashionCNN`:** Đòi hỏi mức cải thiện **$\ge 0.06$ mất mát** hoặc **$\ge 3.0\%$ độ chính xác**.

<!--en:557db4b6-->
- Những khoảng cách nhỏ hơn trong một lượt chạy đơn được xem là **hòa về mặt thống kê** trừ phi lấy trung bình qua nhiều hạt giống.

<!--en:07bfd2db-->
::: {.slide title="Kiểm tra khái niệm: cột mốc mất mát, chẩn đoán đường cong và hạt giống"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:8a74d102-->
Hãy vận dụng quy trình thực nghiệm của mục này cho ba câu hỏi cụ thể:

<!--en:be732bd0-->
1. **Đầu ra khởi tạo bằng không:** Trong Bài tập 1, mạng `TinyLM` chưa huấn luyện với trọng số đầu ra ngẫu nhiên mặc định ($s^2 \approx 1/3$) xuất phát tại $\ln 256 + s^2/2 \approx 5.71$ nat. Mất mát ở bước 1 của mạng bằng bao nhiêu nếu trọng số và hệ số điều chỉnh của tầng đầu ra được khởi tạo bằng không tuyệt đối?

<!--en:88ea756d-->
2. **Khác biệt thực sự hay hòa thống kê?** Trong một lượt chạy đơn $2{,}000$ bước từ cùng trọng số khởi tạo, Bộ tối ưu A kết thúc ở $1.57$ nat trên `TinyLM` và độ chính xác $90.4\%$ trên `FashionCNN`, trong khi Bộ tối ưu B kết thúc ở $1.59$ nat và độ chính xác $89.6\%$. Bộ tối ưu nào thắng?

<!--en:525fd026-->
3. **Mất mát huấn luyện so với kiểm định trên `TinyLM`:** Vì sao mất mát kiểm định ngay sau bước $2{,}000$ của `TinyLM` thường *thấp hơn* `final_loss` khoảng $0.02\text{--}0.03$ nat?

<!--en:6fe2cdb5-->
::: {.slide title="Kiểm tra khái niệm: cột mốc mất mát, chẩn đoán đường cong và hạt giống (đáp án)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:055c1cea-->
1. Trọng số và hệ số điều chỉnh đầu ra bằng không sinh ra các logit bằng không ($\mathbf{z} = \mathbf{0}$), cho phân phối đều chính xác $p_i = 1/256$ và mất mát ban đầu **$\ln 256 \approx 5.545$ nat** (thấp hơn $0.17$ nat ngay từ bước 1).

<!--en:4bb73f1f-->
2. **Cả hai bài toán đều hòa.** Trên `TinyLM`, $|1.57 - 1.59| = 0.02 < 0.05$ nat; trên `FashionCNN`, $|90.4\% - 89.6\%| = 0.8\% < 3.0\%$. Muốn phân định khoảng chênh $0.02$ nat thì phải lấy trung bình qua nhiều hạt giống.

<!--en:dab91ca2-->
3. Vì `TinyLM` gặp văn bản mới ở mọi bước (không bị quá khớp) và vẫn đang tiếp tục cải thiện từ bước $1{,}900$ đến bước $2{,}000$, nên `final_loss` lấy trung bình các bước $1{,}901\text{--}2{,}000$ trong khi tập kiểm định đánh giá bộ trọng số tại đúng bước cuối $2{,}000$.

<!--en:92bbb21b-->
::: {.slide title="Tóm tắt: mô hình thử nghiệm, cột mốc và quy trình tinh chỉnh"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:346214f9-->
| Thành phần | Đặc tả kỹ thuật | Con số chính cần nhớ | Vai trò sư phạm |

<!--en:744a2a8b-->
| **`TinyLM` trên WikiText-103** | Transformer 2 khối, $d=128$, $2$ đầu, batch $64 \times 64$ byte | $470{,}784$ tham số ($90\%$ ma trận, $9\%$ emb, $1\%$ vector); duyệt $3\%$ kho trong $2{,}000$ bước | Bài toán chuẩn tiền huấn luyện một lượt không học thuộc lòng |

<!--en:1a782340-->
| **`FashionCNN` trên Fashion-MNIST** | 2 chặng Conv-ReLU-Pool + 2 tầng FC, $b = 256$ ảnh | $421{,}642$ tham số ($95\%$ ở `fc1`); $8.5$ epoch trong $2{,}000$ bước | Bài toán chuẩn phân loại nhiều epoch kèm độ chính xác giữ lại |

<!--en:54410060-->
| **Các mốc mất mát chưa huấn luyện** | Bộ dự đoán byte dạng đóng / đếm tần suất | Chưa học $5.71 \to$ đều $5.55 \to$ unigram $3.2 \to$ bigram $2.5$ nat | Neo ý nghĩa ngữ nghĩa cho từng mức giá trị nat/byte |

<!--en:8dd29da3-->
| **Đường cơ sở SGD thuần túy** | $2{,}000$ bước, $\eta$ hằng, tinh chỉnh trên lưới | `TinyLM` tại $\eta=0.5$: **$\approx 2.1$ nat**; `FashionCNN` tại $\eta=0.3$: **mất mát $0.22$ / độ chính xác $90\%$** | Cột mốc tham chiếu mà Momentum, AdamW và Muon phải vượt qua |

<!--en:845f8f4b-->
| **So sánh và ngưỡng ý nghĩa** | Quét tốc độ học độc lập từng nhánh từ cùng hạt giống | Ngưỡng lượt chạy đơn: **$0.05$ nat** (`TinyLM`), **$0.06$ mất mát / $3\%$ độ chính xác** (`FashionCNN`) | Tách lợi ích thuật toán khỏi tinh chỉnh siêu tham số nhiễu và nhiễu hạt giống |
