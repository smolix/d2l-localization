<!--en:8e3f998d-->
# Thực hành tối ưu hóa

<!--en:060e9ca8-->
Trong các thí nghiệm nhỏ từ đầu chương tới giờ, mỗi lượt huấn luyện chỉ mất vài giây, cho phép ta thoải mái quét lưới tốc độ học và chạy lại bất cứ khi nào một bước cập nhật bị phân kỳ. Các đợt huấn luyện vận hành thực tế lại hoàn toàn khác: khi một lượt chạy đơn lẻ kéo dài hàng ngày hoặc hàng tuần, phần lớn cấu hình phải được chốt cứng ngay từ trước, chỉ một cú vọt gradient không được che chắn cũng đủ phá hỏng thành quả của hàng giờ tính toán, và chất lượng điểm lưu cuối cùng không được phép phó mặc cho sự may rủi của minibatch cuối.

<!--en:39b19ec8-->
Ngay cả ở quy mô cực lớn (chẳng hạn mô hình PaLM $540$ tỷ tham số huấn luyện trên $6{,}144$ chip TPU vẫn gặp khoảng $20$ đợt vọt mất mát đột ngột bất chấp đã bật sẵn gọt gradient :cite:`chowdhery2022palm`), một quy trình huấn luyện tin cậy luôn dựa trên ba trụ cột vận hành:

<!--en:01e4dbf6-->
1. **Chốt chặn các bất ổn thoáng qua:** **Gọt gradient** theo chuẩn toàn cục (:numref:`sec_rnn-scratch`) kẹp trần các bước nhảy dị thường dưới SGD và bảo vệ bộ tích lũy mômen bậc hai $\mathbf{v}_t$ của AdamW khỏi các cú vọt gradient đột xuất, đi kèm cơ chế lưu điểm lưu và tua lùi khôi phục.

<!--en:9253ca9b-->
2. **Làm trơn chuỗi điểm lặp:** Duy trì **trung bình trượt hàm mũ (EMA)** của bộ trọng số mô hình giúp triệt tiêu các dao động tần số cao trong quả cầu nhiễu mà không nhất thiết phải kéo tốc độ học giảm hẳn về không.

<!--en:c96c8651-->
3. **Hiệu chuẩn có hệ thống từ các lượt chạy đại diện ngắn:** Chọn kích thước batch dựa trên thông lượng thiết bị và $b_{\text{noise}}$ (:numref:`sec_batch_size`), áp dụng các giá trị mặc định đã qua thử thách của bộ tối ưu, rồi hiệu chuẩn tốc độ học đỉnh trên một lượt chạy ngắn ($10\%$ tổng chân trời) trước khi khởi chạy trọn vẹn lịch khởi động và suy giảm (:numref:`sec_scheduler`).

<!--en:b4c5e360-->
Trong mục này, chúng ta khảo sát lần lượt từng trụ cột trong ba trụ cột trên rồi lắp ghép chúng thành một cấu hình đầu–cuối hoàn chỉnh cho mô hình `TinyLM` $4$ khối gồm $3.3$ triệu tham số chưa từng tinh chỉnh trước đó.

<!--en:87bd8eb7-->
## Gọt gradient và khôi phục sau cú vọt mất mát

<!--en:36d967f9-->
Như đã giới thiệu cho mạng hồi tiếp ở :numref:`sec_rnn-scratch`, kỹ thuật **gọt gradient** theo chuẩn toàn cục ghép toàn bộ gradient của mọi tham số thành một vector duy nhất $\mathbf{g}$ và co nó lại bất cứ khi nào chuẩn Euclid $\|\mathbf{g}\|_2$ vượt quá ngưỡng $\theta$:

<!--en:2fab7803-->
Vì thừa số co giãn $\theta / \|\mathbf{g}\|_2$ áp dụng chung trên toàn mô hình, phép gọt bảo toàn nguyên vẹn hướng tương đối giữa tất cả các tầng trong khi khóa trần chuẩn Euclid của gradient đi vào bộ tối ưu không vượt quá $\theta$.

<!--en:349acad3-->
### Gọt gradient như chốt bảo vệ so với phanh hãm liên tục

<!--en:dae9801e-->
Ở :numref:`sec_adam`, SGD kèm động lượng $0.9$ trên `TinyLM` đã phân kỳ ra `inf` tại $\eta = 1.0$ ngay trong vòng $20$ bước đầu tiên. Liệu $\eta = 1.0$ là quá lớn trên toàn bộ bề mặt mất mát, hay chỉ quá lớn trong vài bước quá độ mở đầu khi bộ trọng số mới khởi tạo sinh ra gradient lớn? Trước hết ta nạp luồng dữ liệu `WikiText103` ($b = 64$, độ dài cửa sổ $64$):

<!--en:fee13756-->
Tiếp theo, hàm `run(seed, lr, max_norm)` huấn luyện `TinyLM` trong $2{,}000$ bước bằng SGD kèm động lượng $0.9$ có gọt chuẩn tại `max_norm`, trả về cả chuỗi mất mát từng bước lẫn chuẩn gradient trước khi gọt:

<!--en:743056b6-->
Bây giờ ta thử nghiệm $(\eta, \theta) \in \{(1.0, \infty), (1.0, 1.0), (0.3, \infty), (3.0, 1.0)\}$ qua hai hạt giống, ghi lại số bước kích hoạt phép gọt ($\|\mathbf{g}_t\|_2 > \theta$), bước cuối cùng mà phép gọt còn kích hoạt và trung vị chuẩn gradient:

<!--en:4e44306d-->
Tại $\eta = 1.0$, phép gọt ở ngưỡng $\theta = 1.0$ chỉ kích hoạt trong vài chục bước đầu tiên (tất cả đều trước bước $50$) và không bao giờ kích hoạt lại suốt $1{,}950$ bước còn lại (nơi trung vị chuẩn gradient chỉ quanh $\sim 0.25$), cứu lượt chạy thoát khỏi `inf` để hạ xuống tới $\sim 1.61\text{--}1.64$ nat. Ở đây gọt gradient vận hành đúng như một **chốt bảo vệ**: chỉ can thiệp trên $<2\%$ số bước để ngăn sự bùng nổ quá độ lúc mở màn (đồng thời xử lý nhiễu gradient đuôi nặng :cite:`Zhang.Karimireddy.Veit.ea.2020`). Trái lại, tại $\eta = 3.0$, phép gọt kích hoạt ở mọi bước chừng nào chuẩn gradient còn hữu hạn, mà lượt chạy vẫn thất bại (mất mát kẹt ở $100\text{--}200$ nat hoặc tràn số ra `inf`): khi phép gọt bị kích hoạt thường trực như một chiếc **phanh hãm**, đơn giản là bản thân tốc độ học $\eta$ đã đặt quá cao :cite:`Godbole.Dahl.Gilmer.ea.2023`. Trong thực hành, hãy đặt $\theta$ cao gấp khoảng $3\text{--}5\times$ mức trung vị chuẩn gradient ở trạng thái ổn định (thường chọn $\theta = 1.0$) và theo dõi chặt tỷ lệ bước bị gọt.

<!--en:261fb223-->
### Gọt gradient dưới AdamW và quy trình khôi phục vận hành

<!--en:b20c82c5-->
Dưới AdamW (:numref:`sec_adam`), bản thân một gradient dị thường đơn lẻ $g \gg \sqrt{v_{t-1}}$ vốn đã chỉ tạo ra bước nhảy bị chặn tối đa ở mức $\eta(1-\beta_1)/\sqrt{1-\beta_2}$ ($\approx 3.2\,\eta$ tại $\beta_2 = 0.999$, hoặc $0.45\,\eta$ tại $\beta_2 = 0.95$). Thay vì chặn bước đi tức thời đó, **gọt gradient dưới AdamW làm nhiệm vụ bảo vệ trạng thái mômen bậc hai $\mathbf{v}_t$**: một cú vọt gradient gấp $100\times$ nếu không bị gọt sẽ bơm lượng bình phương gradient lớn gấp $(1-\beta_2) \times 10^4$ lần bình thường vào $v_t$, thổi phồng mẫu số $\sqrt{\hat{v}_t}$ và làm tê liệt quá trình học suốt $\sim 1/(1-\beta_2)$ bước tiếp theo ($1{,}000$ bước nếu $\beta_2 = 0.999$; rút xuống $20$ bước nếu $\beta_2 = 0.95$).

<!--en:a9c6171a-->
Khi một cú vọt mất mát đột ngột vẫn nổ ra bất chấp đã bật gọt gradient (cùng các số hạng điều chuẩn logit phụ trợ như mất mát $z$-loss $10^{-4}\log^2(\sum_j e^{o_j})$ của PaLM; Bài tập :exref:`ex_practice-logit-drift`), biện pháp vận hành tiêu chuẩn :cite:`chowdhery2022palm,zhang2022opt` là **tua lùi về điểm lưu đã ghi trước thời điểm vọt $\sim 100$ bước và bỏ qua $200\text{--}500$ minibatch nằm quanh điểm kích phát**, đòi hỏi hệ thống phải lưu định kỳ đầy đủ trọng số mô hình, hai mômen bộ tối ưu $(\mathbf{m}_t, \mathbf{v}_t)$, bộ đếm bước của lịch tốc độ học và con trỏ vị trí trên luồng dữ liệu.

<!--en:d7a7e8d2-->
## Lấy trung bình trọng số (EMA)

<!--en:6ff92b20-->
Ở tốc độ học hằng định hoặc khác không, các điểm lặp ngẫu nhiên luôn dao động không ngừng quanh điểm tối ưu bên trong quả cầu nhiễu (:numref:`sec_sgd`), nơi một mode có độ cong $\lambda_{\text{curv}}$ mang thời gian tự tương quan cỡ $\sim 1/(\eta\lambda_{\text{curv}})$ bước. Việc duy trì **trung bình trượt hàm mũ (EMA)** $\bar{\mathbf{x}}_t$ của bộ tham số đang huấn luyện $\mathbf{x}_t$ với hệ số suy giảm $\alpha \in [0.99, 0.9999]$ :cite:`Polyak.Juditsky.1992`,

<!--en:c4f42261-->
sẽ lấy trung bình trên cửa sổ trượt gồm $1/(1-\alpha)$ bước gần nhất nhằm triệt tiêu dao động của quả cầu nhiễu vào lúc đánh giá mô hình mà hoàn toàn không làm xáo trộn quỹ đạo huấn luyện trực tiếp.

<!--en:4696c73e-->
Ta đối chiếu SGD tốc độ hằng ($\eta = 0.3$) khi có và không có EMA trọng số ($\alpha = 0.999$, cửa sổ $1{,}000$ bước $\approx 4.2$ epoch, bắt đầu tính sau epoch $5$ để tránh độ trễ đầu kỳ) với lịch suy giảm tốc độ học cosin qua $15$ epoch ($3{,}525$ bước) trên `FashionCNN`. Trước tiên ta nạp `FashionMNIST` ($b = 256$) và định nghĩa hàm đo độ chính xác `test_acc`:

<!--en:6b98a3f9-->
Tiếp theo ta định nghĩa hàm lịch `warmup_cosine` cùng bộ tính EMA trọng số:

<!--en:a5506f4b-->
Lớp `torch.optim.swa_utils.AveragedModel` của PyTorch đã quản lý sẵn EMA nên ở đây chỉ cần định nghĩa hàm lịch tốc độ học.

<!--en:1e8688a2-->
`ema_of_weights` là phép biến đổi của optax giúp lưu EMA ngay trong trạng thái bộ tối ưu, còn `averaged` nhân bản mô hình với bộ trọng số lấy trung bình đó.

<!--en:f6379990-->
Vòng lặp huấn luyện `train_fashion` chạy SGD thuần túy dưới lịch `schedule(t)` trong `num_epochs=15` epoch, ghi lại độ chính xác trên tập kiểm tra ở cuối mỗi epoch cho cả bộ trọng số trực tiếp lẫn bản EMA của nó (bắt đầu tích lũy từ epoch `start=5`):

<!--en:5b76685d-->
Ta chạy `train_fashion` qua hai hạt giống cho cả tốc độ học hằng số ($\eta = 0.3$) lẫn suy giảm cosin ($\eta: 0.3 \to 0$), so sánh dải biến thiên độ chính xác của trọng số trực tiếp trong năm epoch cuối với độ chính xác cuối kỳ của EMA:

<!--en:5d7c9265-->
Vẽ quỹ đạo độ chính xác kiểm tra theo từng epoch của hạt giống thứ nhất giúp thấy trực quan cách EMA ở tốc độ hằng xóa sạch nhiễu rung lắc quả cầu nhiễu của trọng số trực tiếp:

<!--en:abd3eb0a-->
Ở tốc độ học hằng số, trọng số trực tiếp rung lắc trên một dải độ chính xác kiểm tra rộng vài điểm phần trăm suốt năm epoch cuối – thậm chí thỉnh thoảng tụt sâu hơn nhiều khi gặp một epoch bất lợi – trong khi đường EMA của nó leo mượt mà dọc theo mép trên của dải lên tới khoảng $91\%$, sánh ngang độ chính xác cuối cùng của lượt chạy suy giảm cosin mà không hề phải hạ tốc độ học. Vì vậy, suốt giai đoạn đi ngang tốc độ hằng của lịch WSD, EMA trọng số là phép xấp xỉ chi phí thấp cho một nhánh hạ nhiệt (:numref:`subsec_scheduler-branching`): nó không tốn thêm bất kỳ bước huấn luyện nào. Tất nhiên nó không thay thế hoàn toàn được pha hạ nhiệt. Trên các mô hình ngôn ngữ, lấy trung bình dọc vùng đi ngang thu hồi được một phần chứ chưa phải toàn bộ mức cải thiện của nhánh hạ nhiệt :cite:`Hagele.Bakouch.Kosson.ea.2024`.

<!--en:4458ad3a-->
## Ví dụ cấu hình đầu–cuối hoàn chỉnh

<!--en:a5efbb5a-->
Bây giờ chúng ta tổng hợp toàn bộ kiến thức trong chương để thiết lập cấu hình cho lượt huấn luyện $3{,}000$ bước của mô hình `TinyLM` $4$ khối, độ rộng $256$, $4$ đầu chú ý ($3.3$ triệu tham số) chưa từng tinh chỉnh trước đó. :numref:`tab_practice_recipes` tóm tắt cấu hình bộ tối ưu đã công bố của bốn đợt tiền huấn luyện hàng đầu, còn :numref:`tab_practice_symptoms` cung cấp bảng tra cứu chẩn đoán ánh xạ từng triệu chứng trong nhật ký huấn luyện sang biện pháp khắc phục tương ứng.

<!--en:d46501c2-->
:Cấu hình bộ tối ưu đã công bố của bốn đợt tiền huấn luyện mô hình ngôn ngữ lớn.

<!--en:34906255-->
| Mô hình | Bộ tối ưu | $\beta_1, \beta_2$ | Tốc độ học đỉnh và lịch | Khởi động | Ngưỡng gọt $\theta$ | Suy giảm trọng số $\lambda$ | Kích thước batch |

<!--en:f972e312-->
| Llama 3 (405B) :cite:`Grattafiori.Dubey.Jauhri.ea.2024` | AdamW | – | $8{\times}10^{-5}$, cosin về $8{\times}10^{-7}$ | 8k bước | – | – | tăng dần 4M $\to$ 16M token |

<!--en:6db75bf6-->
| DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` | AdamW | 0.9, 0.95 | $2.2{\times}10^{-4}$, WSD cosin về $2.2{\times}10^{-5}$ | 2k bước | 1.0 | 0.1 | tăng dần 3072 $\to$ 15 360 chuỗi |

<!--en:00aefb2f-->
| OLMo 2 7B :cite:`OLMo.2025` | AdamW | 0.9, 0.95 | $3{\times}10^{-4}$, cosin về $3{\times}10^{-5}$ | 2k bước | 1.0 | 0.1 (miễn emb) | 1024 chuỗi |

<!--en:747ef2b9-->
| Kimi K2 :cite:`Kimi.Team.2025` | MuonClip | – | $2{\times}10^{-4}$, WSD cosin về $2{\times}10^{-5}$ | 500 bước | – | 0.1 | 67M token |

<!--en:0d0dc48b-->
:Chẩn đoán sự cố tối ưu hóa từ các chỉ số nhật ký (mất mát, chuẩn gradient trước khi gọt, tỷ lệ bước bị gọt và kích thước bước tương đối $\|\Delta\mathbf{W}\|_{\text{RMS}}/\|\mathbf{W}\|_{\text{RMS}}$).

<!--en:4e72506d-->
| Triệu chứng ghi nhận | Chẩn đoán | Biện pháp xử lý chính |

<!--en:46cd5967-->
| Mất mát phân kỳ ngay vài bước đầu kèm chuẩn gradient bùng nổ | Kích thước bước vượt độ nhọn cục bộ ban đầu $2/L$ | Thêm khởi động tuyến tính hoặc gọt chuẩn toàn cục |

<!--en:8cb1edae-->
| Mất mát kẹt ở mức cao dưới Adam; cập nhật trọng số tương đối đầu kỳ $>10\%$ | Bước nhảy khởi động lạnh làm hỏng khởi tạo | Thêm khởi động tuyến tính ($1\%\text{--}5\%$ tổng số bước) |

<!--en:485f3061-->
| Mất mát vẫn kẹt cao dưới Adam dù đã có khởi động | Tốc độ học đỉnh $\eta_0$ quá lớn | Hạ thấp $\eta_0$ đi $2\text{--}3\times$ |

<!--en:9be8f6a7-->
| Phép gọt kích hoạt ở $>20\%\text{--}50\%$ số bước xuyên suốt quá trình học | Gọt gradient đang trở thành phanh hãm liên tục | Hạ thấp $\eta_0$ trước khi điều chỉnh $\theta$ |

<!--en:770325ae-->
| Mất mát đi ngang sớm kèm phương sai dao động lớn giữa các bước | Quả cầu nhiễu dừng ứng với tỷ số $\eta / b$ hiện tại | Hạ $\eta_t \to 0$, đánh giá trên EMA trọng số hoặc tăng $b$ |

<!--en:0d0cd917-->
| Mất mát giảm trơn tru với độ dốc không đổi cho tới tận bước cuối | Thiếu ngân sách di chuyển tích lũy $B_T$ | Tăng tốc độ đỉnh $\eta_0$ hoặc tăng tổng số bước $T$ |

<!--en:e983568b-->
Dựa theo :numref:`tab_practice_recipes`, ta cấu hình mô hình `TinyLM` $3.3\text{M}$ tham số như sau:

<!--en:3669c16f-->
1. **Kích thước batch:** $b = 256$ chuỗi (điểm bão hòa thông lượng phần cứng và tương đương thang nhiễu gradient sau khởi động $b_{\text{noise}} \sim 100\text{--}200$).

<!--en:7c87a104-->
2. **Bộ tối ưu và chốt bảo vệ:** AdamW với $(\beta_1, \beta_2) = (0.9, 0.95)$, suy giảm trọng số tách rời $\lambda = 0.1$ chỉ áp lên các ma trận ẩn 2D (:numref:`subsec_adamw-what-not-to-decay`), gọt gradient chuẩn toàn cục tại $\theta = 1.0$ và EMA trọng số cửa sổ ngắn ($\alpha = 0.995$).

<!--en:c44b9075-->
3. **Hiệu chuẩn tốc độ học đỉnh:** Ba lượt chạy thử dài $300$ bước ($10\%$ chân trời) qua $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ chọn ra $\eta_0 = 3 \times 10^{-3}$ là tối ưu (chỉ $<5\%$ số bước bị gọt, xác nhận $\theta = 1.0$ đóng vai trò thuần túy là chốt bảo vệ).

<!--en:7c368a3b-->
4. **Lịch tốc độ học:** Khởi động tuyến tính $60$ bước ($2\%$ của $T = 3{,}000$) nối tiếp bởi suy giảm cosin về không, giúp hạ mất mát kiểm định thấp hơn đường cơ sở tốc độ hằng từ $0.05\text{--}0.06$ nat (độ lệch giữa các hạt giống $<0.01$ nat).

<!--en:aa305fa2-->
Trước hết ta định nghĩa `tiny_lm(seed)` để khởi tạo `TinyLM` $4$ khối, độ rộng $256$, $4$ đầu chú ý cùng `sample_lm(b)` để bốc các cửa sổ huấn luyện ngẫu nhiên phục vụ ước lượng thang nhiễu:

<!--en:46534a27-->
Khung huấn luyện `train(seed, schedule, num_steps)` cấu hình AdamW với $(\beta_1, \beta_2) = (0.9, 0.95)$ và suy giảm trọng số $0.1$ giới hạn trên các ma trận 2D không phải bảng embedding, bọc thêm gọt chuẩn toàn cục (`max_norm=1.0`) cùng EMA trọng số (`alpha=0.995`), rồi trả về chuỗi mất mát, mô hình trực tiếp, mô hình EMA và tỷ lệ bước bị gọt:

<!--en:1ed556d6-->
Tại $b = 256$, ta đo `d2l.noise_scale` lúc khởi tạo, chạy ba lượt thử đại diện dài $300$ bước ($10\%$ chân trời) trên $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ để chọn tốc độ học đỉnh `peak`, rồi ước lượng lại `noise_scale` sau $300$ bước:

<!--en:b2f61dd7-->
Cuối cùng, ta thực thi trọn vẹn lượt chạy $3{,}000$ bước qua hai hạt giống để đối chiếu lịch đã cấu hình (`warmup_cosine(peak, 60, 3000)`) cùng bản EMA trọng số của nó với đường cơ sở giữ tốc độ hằng tại `peak`:

<!--en:30ac03ff-->
## Tóm tắt

<!--en:9fcc0871-->
**Gọt gradient chuẩn toàn cục** ($\mathbf{g} \leftarrow \min(1, \theta/\|\mathbf{g}\|_2)\mathbf{g}$) đóng vai trò **chốt bảo vệ** khi chỉ kích hoạt trên một tỷ lệ nhỏ ($<5\%$) các bước đầu kỳ hoặc bước dị thường, giúp ngăn sự bùng nổ ban đầu dưới SGD và bảo vệ bộ đệm mômen bậc hai $\mathbf{v}_t$ của AdamW khỏi các cú vọt gradient; ngược lại, việc kích hoạt liên tục báo hiệu $\eta$ quá lớn và phép gọt đã biến thành **phanh hãm**. **Trung bình trượt hàm mũ (EMA)** của bộ trọng số mô hình ($\bar{\mathbf{x}}_t = \alpha\bar{\mathbf{x}}_{t-1} + (1-\alpha)\mathbf{x}_t$) làm trơn các dao động của quả cầu nhiễu dừng mà không làm thay đổi quỹ đạo đang học, đạt độ chính xác ngang ngửa suy giảm cosin trọn vẹn ngay trên các lượt chạy tốc độ hằng. Một quy trình huấn luyện quy mô lớn tin cậy kết hợp kích thước batch bão hòa phần cứng đặt gần $b_{\text{noise}}$, AdamW với $(\beta_1, \beta_2) = (0.9, 0.95)$ kèm suy giảm trọng số tách rời $\lambda = 0.1$ chỉ áp trên ma trận trọng số 2D, gọt chuẩn toàn cục ở $\theta = 1.0$, hiệu chuẩn tốc độ học đỉnh trên chân trời ngắn và khởi động tuyến tính nối tiếp bởi hạ nhiệt cosin hoặc WSD.

<!--en:2294243a-->
## Bài tập

<!--en:235de320-->
1. [code] **Các chế độ gọt gradient: chốt bảo vệ so với phanh hãm.** Hãy quét $\theta \in \{0.01, 0.1, 0.5, 1.0, 4.0, \infty\}$ tại $\eta = 1.0$ bằng hàm `run` trên `TinyLM`, ghi lại mất mát cuối cùng và tỷ lệ bước bị gọt, rồi so sánh phương án gọt gradient với phương án bỏ gọt nhưng thay bằng khởi động tuyến tính $20$ bước hoặc $100$ bước.
   :exlabel:`ex_practice-clipping-regimes`

<!--en:49367563-->
1. **Hiện tượng trôi logit softmax và mất mát $z$-loss của PaLM.** Với vector logit đầu ra $\mathbf{o} \in \mathbb{R}^V$ và tổng phân hoạch $Z = \sum_{j=1}^V e^{o_j}$, hãy chứng minh rằng gradient của mất mát entropy chéo có tổng các thành phần bằng không ($\mathbf{1}^\top \nabla_{\mathbf{o}}\ell_{\text{CE}} = 0$), trong khi việc cộng thêm số hạng phạt phụ trợ $10^{-4}\log^2 Z$ :cite:`chowdhery2022palm` tạo ra gradient phục hồi $2 \times 10^{-4}(\log Z)\,\mathbf{p}$ kéo $\log Z$ về $0$ mà không làm mất tính bất biến dịch đồng đều của $\mathbf{p} = \operatorname{softmax}(\mathbf{o})$.
   :exlabel:`ex_practice-logit-drift`

<!--en:d24be433-->
1. [code] **Cửa sổ EMA trọng số và thời điểm bắt đầu.** Hãy quét hệ số suy giảm EMA $\alpha \in \{0.9, 0.99, 0.999, 0.9999\}$ cùng epoch bắt đầu `start` $\in \{0, 5, 10\}$ trên `train_fashion` tại tốc độ học hằng $\eta = 0.3$, và liên hệ quỹ đạo độ chính xác thu được với độ rộng cửa sổ hiệu dụng $1/(1-\alpha)$ quy đổi ra số epoch.
   :exlabel:`ex_practice-averaging-window`

<!--en:c5909aa5-->
1. [code] **Nghiên cứu cắt bỏ thành phần trên cấu hình hoàn chỉnh.** ● Trên mô hình `TinyLM` $4$ khối độ rộng $256$ trong `train`, hãy chạy thí nghiệm cắt bỏ qua hai hạt giống để kiểm tra: (a) suy giảm tuyến tính muộn WSD so với suy giảm cosin, (b) bỏ khởi động tốc độ học hoặc bỏ gọt gradient, (c) dịch tốc độ học đỉnh sang $10^{-3}$ hoặc $10^{-2}$, và (d) đánh giá EMA trọng số của đường cơ sở tốc độ hằng tại $\alpha \in \{0.995, 0.999\}$.
   :exlabel:`ex_practice-worked-configuration`

<!--en:aafc6861-->
[Thảo luận](https://d2l.discourse.group/t/36767)

<!--en:3d62da30-->
Chẩn đoán và công thức tối ưu hóa thực hành<br>**gọt gradient chuẩn toàn cục · chốt bảo vệ so với phanh hãm · khôi phục vọt mất mát dưới AdamW · EMA trọng số · cấu hình đầu–cuối**

<!--en:3fe1acab-->
::: {.slide title="Ba trụ cột của một đợt tiền huấn luyện vận hành thực tế"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:81ff8147-->
- **1. Chốt chặn bất ổn thoáng qua:** Gọt chuẩn toàn cục ($\theta = 1.0$) ngăn bùng nổ độ cong cao đầu kỳ dưới SGD và bảo vệ mômen bậc hai $\mathbf{v}_t$ của AdamW trước các cú vọt, đi kèm $\beta_2 = 0.95$ cùng cơ chế tua lùi điểm lưu.

<!--en:ce8b0df6-->
- **2. Làm trơn điểm lặp (EMA trọng số):** Lấy trung bình mũ trọng số trực tiếp giúp triệt tiêu rung lắc quả cầu nhiễu cuối kỳ mà không cần kéo $\eta_t \to 0$.

<!--en:01eae6e3-->
- **3. Hiệu chuẩn đại diện chân trời ngắn:** Hiệu chuẩn $\eta_0$ đỉnh và $b_{\text{noise}}$ chỉ trên $10\%$ tổng số bước ($300$ trên $3{,}000$ bước) trước khi phóng lượt chạy đầy đủ.

<!--en:c92723d8-->
::: {.slide title="Gọt gradient chuẩn toàn cục: khóa trần nhưng giữ nguyên hướng"}

<!--en:8f9cfca1-->
[Cơ chế gọt gradient]{.kicker}

<!--en:096e6590-->
Gọt gradient chuẩn toàn cục xem toàn bộ gradient ghép nối của mọi tham số như một vector duy nhất $\mathbf{g} \in \mathbb{R}^d$ và co nó lại mỗi khi chuẩn Euclid $\|\mathbf{g}\|_2$ vượt ngưỡng $\theta > 0$:

<!--en:48e67730-->
- **Bảo toàn tỷ lệ độ lớn giữa các tầng:** Khác với gọt theo từng phần tử (làm méo hướng của mỗi tầng thành vector dấu), gọt chuẩn toàn cục nhân gradient của mọi tham số với cùng một số vô hướng $\theta / \|\mathbf{g}\|_2 < 1$.

<!--en:f618c7fc-->
- **Chặn độ dài bước SGD:** Dưới SGD thuần túy, không bước cập nhật tham số nào vượt quá độ dài Euclid $\eta\theta$.

<!--en:f72a19f7-->
::: {.slide title="Kiểm định hai giả thuyết cho sự phân kỳ của SGD tại η = 1.0"}

<!--en:4bc3ab9a-->
[Thí nghiệm chốt bảo vệ so với phanh hãm]{.kicker}

<!--en:be0ef14f-->
- Vì sao SGD kèm động lượng ($\beta = 0.9$) trên `TinyLM` huấn luyện tốt ở $\eta = 0.3$ nhưng lại phân kỳ ngay trong $20$ bước đầu tại $\eta = 1.0$?

<!--en:87fb9e83-->
- **Giả thuyết A – Độ nhọn ban đầu thoáng qua:** $\eta = 1.0$ chỉ quá lớn ở những bước mở đầu; phép gọt ở $\theta = 1.0$ chỉ kích hoạt trong **vài chục bước đầu** rồi nằm im (**chốt bảo vệ**).

<!--en:62dc0546-->
- **Giả thuyết B – Tốc độ học quá cao trên toàn cục:** $\eta$ vượt quá $2/L$ ở khắp nơi; phép gọt kích hoạt ở **hầu như mọi bước** ($>50\text{--}100\%$, **phanh hãm liên tục**).

<!--en:ec703f37-->
::: {.slide title="Phép gọt chỉ kích hoạt ở <2% số bước và cứu sống η = 1.0"}

<!--en:10b5deac-->
[Chẩn đoán gọt gradient thực nghiệm trên TinyLM]{.kicker}

<!--en:3a478c34-->
- Chạy $2{,}000$ bước qua $(\eta, \theta) \in \{(1.0, \infty), (1.0, 1.0), (0.3, \infty), (3.0, 1.0)\}$ trên hai hạt giống xác nhận **Giả thuyết A** tại $\eta = 1.0$:
  - **Tại $\eta = 1.0, \theta = \infty$:** Phân kỳ ra `inf` trong vòng $20$ bước.
  - **Tại $\eta = 1.0, \theta = 1.0$ (chốt bảo vệ):** Phép gọt chỉ kích hoạt đúng **$14\text{--}17$ bước (đều trước bước $30$)**, im lặng hoàn toàn suốt $1{,}970$ bước còn lại (trung vị $\|\mathbf{g}_t\|_2 \approx 0.25$) và đạt **$1.61\text{--}1.63$ nat** (thắng cả $\eta = 0.3$ không gọt).
  - **Tại $\eta = 3.0, \theta = 1.0$ (phanh hãm):** Kích hoạt ở **từng bước một** cho tới khi tràn số hoặc kẹt cứng trên $100$ nat.

<!--en:302a8528-->
::: {.slide title="Phân biệt chốt bảo vệ với phanh hãm trong nhật ký huấn luyện"}

<!--en:9d552a1e-->
[Cách đặt ngưỡng gọt θ]{.kicker}

<!--en:9e916c15-->
- **Chốt bảo vệ lành mạnh ($\eta = 1.0, \theta = 1.0$):**
  - Kích hoạt trên **$<2\%\text{--}5\%$ số bước** (quá độ đầu kỳ hoặc cú vọt hiếm); trung vị ổn định $\|\mathbf{g}_t\|_2 \approx 0.25 \approx \theta/4$.

<!--en:65914da3-->
- **Phanh hãm liên tục ($\eta = 3.0, \theta = 1.0$):**
  - Kích hoạt trên **$>50\%\text{--}100\%$ số bước**, biến bộ tối ưu thành hạ chuẩn hóa bước cố định.

<!--en:bcd57174-->
- **Quy tắc kỹ thuật:** Khi phép gọt kích hoạt ở $>20\%\text{--}50\%$ số bước, hãy **hạ tốc độ học $\eta$ trước tiên** thay vì chỉnh $\theta$.

<!--en:ea97656f-->
::: {.slide title="Vì sao gọt gradient dưới AdamW bảo vệ mômen bậc hai v_t"}

<!--en:6f43d5c0-->
[Động lực cú vọt dưới AdamW]{.kicker}

<!--en:75cdb908-->
- **Bước đi tức thời vốn đã bị chặn:** Trong AdamW, cú vọt $g_t \gg \sqrt{v_{t-1}}$ đi vào cả $\mathbf{m}_t$ lẫn $\sqrt{\mathbf{v}_t}$, chặn $|\Delta x_t| \approx \eta\frac{1-\beta_1}{\sqrt{1-\beta_2}} \le 3.16\eta$.

<!--en:8b30696d-->
- **Phép gọt bảo vệ trạng thái mẫu số $\mathbf{v}_t$:**
  - Cú vọt $100\times$ không gọt bơm $(1-\beta_2)10^4$ vào $v_t$: tại $\beta_2 = 0.999$, $v_t$ nhảy vọt $11\times$, bóp nghẹt tốc độ học hiệu dụng xuống còn $30\%$ suốt **$2{,}300$ bước**.
  - Gọt ở ngưỡng $\theta = 4\times$ chuẩn trung vị kìm lượng bơm dưới $2\%$, đồng thời **$\beta_2 = 0.95$** rút ngắn thời gian hồi phục đi $20\times$ (chỉ còn $\sim 120$ bước).

<!--en:a3db385c-->
::: {.slide title="Khôi phục sự cố vọt mất mát và mất mát phụ trợ z-loss"}

<!--en:661cfd78-->
[Vượt qua bất ổn giữa chừng]{.kicker}

<!--en:d77d8557-->
- **Vì sao xảy ra vọt mất mát giữa chừng (PaLM, Chowdhery và cộng sự, 2022):** Bùng phát khi một trạng thái tham số cận biên tình cờ chạm đúng một batch dữ liệu dị thường.

<!--en:837bfb9f-->
- **Quy trình khôi phục vận hành:**
  1. **Tua lùi** về điểm lưu trước cú vọt $\sim 100$ bước (khôi phục trọng số, $\mathbf{m}_t, \mathbf{v}_t$ và chỉ số bước $t$).
  2. **Bỏ qua** $200\text{--}500$ minibatch bao quanh thời điểm xảy ra cú vọt.

<!--en:d11d8b7f-->
- **Mất mát $z$-loss cho softmax ($10^{-4}\log^2 Z$):** Kéo $\log Z \to 0$ nhờ gradient phục hồi $2{\times}10^{-4}(\log Z)\mathbf{p}$ mà không làm thay đổi phân phối $\mathbf{p}$.

<!--en:1fbb1496-->
::: {.slide title="Lấy trung bình trọng số (EMA): làm trơn quả cầu nhiễu"}

<!--en:adb5b7fb-->
[Lấy trung bình điểm lặp Polyak–Ruppert]{.kicker}

<!--en:676ebd52-->
- Ở mọi tốc độ học $\eta$ khác không, trọng số trực tiếp $\mathbf{x}_t$ chỉ là một mẫu bốc ngẫu nhiên đơn lẻ từ quả cầu nhiễu dừng (§{sec_sgd}).

<!--en:044b8a13-->
- Duy trì **trung bình trượt hàm mũ (EMA)** $\bar{\mathbf{x}}_t$ của tham số trực tiếp với hệ số $\alpha \in [0.99, 0.9999]$ (Polyak và Juditsky, 1992):
  $$\bar{\mathbf{x}}_t = \alpha\,\bar{\mathbf{x}}_{t-1} + (1 - \alpha)\,\mathbf{x}_t$$
  lấy trung bình trên cửa sổ trượt dài **$\tau_{\text{EMA}} = \frac{1}{1 - \alpha}$ bước** mà không can thiệp vào quỹ đạo đang huấn luyện.

<!--en:405079fa-->
- **Chọn $\alpha$ và bước bắt đầu:** $\tau_{\text{EMA}}$ phải lớn hơn thời gian tự tương quan của quả cầu nhiễu $\frac{1}{\eta\lambda_{\text{curv}}}$ (ví dụ $\alpha = 0.999 \implies 1{,}000$ bước), và chỉ nên bắt đầu lấy trung bình sau pha hạ nhanh đầu kỳ để trọng số mất mát cao lúc đầu không kéo tụt trung bình.

<!--en:6c9f392d-->
::: {.slide title="EMA trọng số tốc độ hằng so với trọng số trực tiếp trên FashionCNN"}

<!--en:5d926074-->
[Xóa bỏ rung lắc giữa các epoch]{.kicker}

<!--en:683d83ae-->
- Huấn luyện `FashionCNN` trong $15$ epoch ($235$ bước/epoch $= 3{,}525$ bước) bằng SGD thuần túy với tốc độ học hằng $\eta = 0.3$:
  - **Trọng số trực tiếp (màu lam):** Nảy bên trong quả cầu nhiễu, rung lắc trên **dải độ chính xác kiểm tra rộng vài điểm phần trăm** bên dưới ngưỡng $\approx 91\%$ suốt năm epoch cuối, thỉnh thoảng tụt sâu ở một epoch đơn lẻ.
  - **EMA trọng số ($\alpha = 0.999$, bật từ epoch 5, màu cam):** Leo mượt dọc mép trên của dải lên tới **độ chính xác kiểm tra khoảng $91\%$**, ngang ngửa quỹ đạo suy giảm cosin trọn vẹn (màu lục).

<!--en:542af48b-->
::: {.slide title="EMA trọng số đạt ngang suy giảm cosin mà không cần hạ η"}

<!--en:dea8463b-->
[Đối chiếu định lượng qua hai hạt giống]{.kicker}

<!--en:66fec9d0-->
- So sánh SGD tốc độ hằng ($\eta = 0.3$) với suy giảm cosin ($\eta: 0.3 \to 0$) qua hai hạt giống trên `FashionCNN`:
  - **Ở tốc độ học hằng số:** EMA nâng độ chính xác kiểm tra cuối kỳ thêm khoảng $0.5\text{--}2$ điểm phần trăm so với điểm lưu trực tiếp còn nhiễu, sánh ngang mức **$\approx 91\%$** của suy giảm cosin đầy đủ.
  - **Sau khi đã suy giảm cosin về không:** Trọng số trực tiếp vốn đã lắng vào tâm quả cầu nhiễu ($\eta_T = 0$), nên lấy thêm EMA chồng lên lượt chạy đã hạ nhiệt hết không mang lại lợi ích thêm (hoặc trễ nhẹ vài phần mười điểm).

<!--en:7d3a7ff8-->
- **Khi nào nên dùng EMA trọng số:** Trong quá trình chạy tốc độ hằng hoặc vùng phẳng WSD để có ngay mô hình dùng tốt ở bất kỳ bước nào mà không phải chờ nhánh hạ nhiệt (trên mô hình ngôn ngữ nó thu hồi được một phần chứ chưa phải toàn bộ lợi ích của nhánh hạ nhiệt; Hägele và cộng sự, 2024).

<!--en:a081d708-->
::: {.slide title="Điểm chung của các công thức tiền huấn luyện tiên phong"}

<!--en:e4fdd2d1-->
[Các cấu hình tham chiếu trong công nghiệp]{.kicker}

<!--en:0b1217c4-->
- **DeepSeek-V3 (671B), OLMo 2 (7B) và Kimi K2 (1T) thống nhất cao ở mọi thông số được công bố (Llama 3 (405B) không công bố $\beta$, $\theta$ hay $\lambda$):**
  - **Các hệ số mômen:** $(\beta_1, \beta_2) = (0.9, 0.95)$ để hồi phục nhanh sau cú vọt.
  - **Suy giảm trọng số tách rời:** $\lambda = 0.1$ chỉ áp trên ma trận 2D (miễn cho hệ số điều chỉnh và chuẩn hóa 1D; OLMo 2 miễn thêm cả bảng embedding).
  - **Gọt chuẩn toàn cục:** $\theta = 1.0$.
  - **Chính sách lịch và kích thước batch:** Khởi động $500\text{--}8{,}000$ bước + hạ nhiệt cosin hoặc WSD về $0.01\text{--}0.1\eta_0$, đi kèm tăng dần cỡ batch lên hàng triệu token.

<!--en:50f2ec01-->
::: {.slide title="Cẩm nang chẩn đoán: đọc dấu hiệu lỗi từ nhật ký huấn luyện"}

<!--en:4046c42d-->
[Từ số liệu đo đạc tới hành động xử lý]{.kicker}

<!--en:40ae6857-->
- **Luôn ghi nhật ký 4 đường cong:** Mất mát, chuẩn trước khi gọt $\|\mathbf{g}_t\|_2$, cờ báo gọt ($\|\mathbf{g}_t\|_2 > \theta$) và bước tương đối $\|\Delta\mathbf{W}\|_{\text{RMS}}/\|\mathbf{W}\|_{\text{RMS}}$:
  - **Nổ tung ở bước 1–20 / bước 1 nhảy $>10\%$:** Bật khởi động tuyến tính ($1\text{--}5\%$) và gọt chuẩn ($\theta = 1.0$).
  - **Kẹt ở mức cao sau khởi động hoặc bị gọt $>20\%$:** Tốc độ đỉnh $\eta_0$ quá lớn $\to$ **hạ $\eta_0$ xuống $2\text{--}3\times$**.
  - **Đi ngang kèm rung lắc mạnh:** Hạ $\eta_t \to 0$, dùng EMA trọng số hoặc tăng cỡ batch $b$.
  - **Đang giảm đều với độ dốc hằng tại bước $T$:** Thiếu ngân sách $B_T \to$ nâng $\eta_0$ hoặc kéo dài $T$.

<!--en:6ccd0c1c-->
::: {.slide title="Nghiên cứu tình huống: cấu hình TinyLM 3.3M tham số"}

<!--en:a43d38d8-->
[Kết hợp trọn vẹn cả 10 mục]{.kicker}

<!--en:abde942d-->
Thiết lập lượt huấn luyện $3{,}000$ bước cho mạng `TinyLM` mới gồm $4$ khối, độ rộng $256$, $4$ đầu chú ý ($3.3\text{M}$ tham số, lớn gấp $7\times$ mô hình $2$ khối trước đó) mà không cần lặp lại toàn bộ lượt chạy $3{,}000$ bước trên lưới siêu tham số:

<!--en:b9b8eaca-->
1. **Kích thước batch ($b = 256$ chuỗi):** Chọn tại điểm bão hòa thông lượng GPU và tương đương $b_{\text{noise}} \sim 100$ sau khởi động.

<!--en:3d6fc6b5-->
2. **Bộ tối ưu và chốt bảo vệ:** AdamW với $(\beta_1, \beta_2) = (0.9, 0.95)$, suy giảm trọng số tách rời $\lambda = 0.1$ chỉ cho ma trận 2D, gọt chuẩn toàn cục $\theta = 1.0$ và EMA trọng số ($\alpha = 0.995$).

<!--en:a90f6af5-->
3. **Hiệu chuẩn tốc độ đỉnh chân trời ngắn ($10\%$ ngân sách):** Quét $\eta \in \{10^{-3}, 3{\times}10^{-3}, 10^{-2}\}$ trong $300$ bước.

<!--en:39bc6a07-->
4. **Lịch tốc độ học:** Khởi động tuyến tính $60$ bước ($2\%$) + suy giảm cosin về không.

<!--en:2c5be643-->
::: {.slide title="Hiệu chuẩn đại diện 300 bước cho tốc độ đỉnh và thang nhiễu"}

<!--en:d3df39b0-->
[Hiệu chuẩn trên 10% chân trời]{.kicker}

<!--en:e567b1b3-->
- Trước khi phóng lượt chạy $3{,}000$ bước, ta chạy ba lượt thử $300$ bước (tổng cộng $900$ bước, chỉ bằng $30\%$ một lượt chạy đầy đủ) qua $\eta \in \{10^{-3}, 3{\times}10^{-3}, 10^{-2}\}$:
  - **$\eta = 10^{-3}$:** Chậm ($\approx 1.88$ nat, bị gọt $2\text{--}3\%$).
  - **$\eta = 3 \times 10^{-3}$:** **Tối ưu ($\approx 1.75$ nat, $3\%$ số bước bị gọt – đúng vai trò chốt bảo vệ lành mạnh)**.
  - **$\eta = 10^{-2}$:** Chững lại ở $\approx 2.5$ nat ($6\%$ bị gọt).

<!--en:f770ecc5-->
- **Kiểm tra thang nhiễu:** $b_{\text{noise}}$ tăng từ $\approx 2$ chuỗi ở bước 0 lên $\sim 150$ chuỗi ở bước 300, xác nhận $b = 256$ nằm sát điểm gối kích thước batch tới hạn.

<!--en:f849cf79-->
::: {.slide title="Kiểm chứng trọn 3000 bước qua các hạt giống"}

<!--en:08781ffc-->
[Công thức đã cấu hình so với đường cơ sở tốc độ hằng]{.kicker}

<!--en:f17a0e1d-->
- Chạy trọn lịch $3{,}000$ bước gồm khởi động + suy giảm cosin tại tốc độ đỉnh đã hiệu chuẩn $\eta_0 = 3 \times 10^{-3}$ qua hai hạt giống độc lập:
  - **Công thức đã cấu hình:** Đạt **mất mát kiểm định $\approx 1.25$ nat**, vượt đường cơ sở tốc độ hằng ($\approx 1.30$) từ **$0.05\text{--}0.06$ nat** (gấp nhiều lần độ lệch $<0.01$ nat giữa các hạt giống).
  - **Xác nhận vai trò chốt bảo vệ:** Phép gọt chỉ kích hoạt trên **$0.5\text{--}0.6\%$ số bước** ($\sim 15\text{--}18$ bước trên tổng $3{,}000$ bước).
  - **EMA sau suy giảm:** Khớp với trọng số trực tiếp trong phạm vi $0.001$ nat vì suy giảm cosin đã kéo $\eta_T \to 0$.

<!--en:17efe40a-->
::: {.slide title="Kiểm tra khái niệm: gọt gradient, khôi phục vọt và EMA trọng số"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:a2e0fcc8-->
Chẩn đoán và giải quyết từng tình huống huấn luyện thực tế sau:

<!--en:16a1e25d-->
1. **Chẩn đoán lượt chạy AdamW bị kẹt:** Trên mô hình `TinyLM` $3.3\text{M}$ tham số tại $\eta = 10^{-2}$ kèm gọt chuẩn ở $\theta = 1.0$, mất mát bị kẹt quanh $2.5$ nat và phép gọt kích hoạt ở $6\%$ số bước – cao gấp đôi so với các tốc độ học nhỏ hơn. Một đồng nghiệp đề xuất hạ ngưỡng gọt xuống $\theta = 0.2$ để rút ngắn bước đi. Biện pháp đó có gỡ được tình trạng kẹt không?

<!--en:83fc1f30-->
2. **Thời gian hồi phục mômen bậc hai của AdamW:** Giả sử một cú vọt gradient lớn gấp $100\times$ mức bình thường không bị gọt đánh trúng AdamW và nhân $v_t$ lên thừa số $1 + (1-\beta_2)10^4$. Mất bao nhiêu bước để lượng đóng góp dư thừa đó trong $v_t$ suy giảm còn $e^{-3} \approx 5\%$ khi dùng $\beta_2 = 0.999$ so với khi dùng $\beta_2 = 0.95$?

<!--en:19c807f0-->
3. **Khi nào EMA trọng số không đem lại cải thiện thêm?** Trong bảng kiểm chứng $3{,}000$ bước cuối cùng, vì sao bộ trọng số trực tiếp của lượt chạy đã cấu hình và bản EMA trọng số của nó lại đạt cùng mức mất mát kiểm định sai khác chưa tới $0.001$ nat?

<!--en:71dd5bec-->
::: {.slide title="Kiểm tra khái niệm: gọt gradient, khôi phục vọt và EMA trọng số (đáp án)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:54002266-->
1. **Không.** Vì AdamW lấy $\hat{\mathbf{m}}_t$ chia cho $\sqrt{\hat{\mathbf{v}}_t}$, việc co $\mathbf{g}_t$ bằng một ngưỡng gọt toàn cục chặt hơn $\theta = 0.2$ sẽ co đồng thời cả tử số lẫn mẫu số và giữ nguyên độ dài bước tọa độ ở trạng thái dừng $\approx \eta$. Bạn bắt buộc phải **hạ thấp tốc độ học $\eta$** (ví dụ xuống $3 \times 10^{-3}$).

<!--en:983b6fdf-->
2. Để suy giảm đi thừa số $e^{-3}$ cần $3\,\tau_2 = \frac{3}{1 - \beta_2}$ bước: mất tới **$3{,}000$ bước ở $\beta_2 = 0.999$** so với chỉ **$60$ bước ở $\beta_2 = 0.95$** (hồi phục nhanh gấp $50\times$).

<!--en:4be3e303-->
3. Vì lượt chạy đã cấu hình kết thúc bằng **suy giảm cosin về $\eta_T = 0$**, quả cầu nhiễu vốn đã tự co về không ở những bước cuối; EMA trọng số phát huy giá trị rõ nhất khi đánh giá **các điểm lưu tốc độ hằng hoặc trên vùng phẳng WSD chưa qua hạ nhiệt**.

<!--en:61e3245e-->
::: {.slide title="Tóm tắt: chẩn đoán và công thức tối ưu hóa thực hành"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:7918086e-->
| Trụ cột vận hành | Quy tắc toán học / cơ chế | Mục tiêu số liệu lành mạnh | Vai trò vận hành thực tế |

<!--en:b68fc8b2-->
| **Gọt chuẩn toàn cục** | $\mathbf{g} \leftarrow \min\!\left(1, \frac{\theta}{\|\mathbf{g}\|_2}\right)\mathbf{g}$ ($\theta = 1.0$) | Kích hoạt $<2\%\text{--}5\%$ số bước (chốt bảo vệ); nếu $>20\%$, hạ $\eta$ | Chặn bước SGD đầu kỳ; bảo vệ $\mathbf{v}_t$ của AdamW khỏi cú vọt |

<!--en:671d0021-->
| **$\beta_2 = 0.95$ và tua lùi** | $\tau_2 = \frac{1}{1-\beta_2} = 20$ bước (so với $1{,}000$ ở $0.999$) | Tua lùi $\sim 100$ bước và bỏ qua $200\text{--}500$ batch khi vọt | Ngăn một cú vọt đơn lẻ làm tê liệt $\sqrt{\hat{\mathbf{v}}_t}$ suốt $2{,}300$ bước |

<!--en:e3fe1f97-->
| **EMA trọng số** | $\bar{\mathbf{x}}_t = \alpha\bar{\mathbf{x}}_{t-1} + (1-\alpha)\mathbf{x}_t$ ($\alpha \in [0.995, 0.9999]$) | Cửa sổ $\frac{1}{1-\alpha} > \frac{1}{\eta\lambda_{\text{curv}}}$; bật sau pha giảm đầu | Đạt độ chính xác ngang suy giảm cosin trên quỹ đạo tốc độ hằng |

<!--en:298f512f-->
| **Hiệu chuẩn chạy ngắn** | Quét $\eta_0$ trên $10\%$ chân trời ($300$ trên $3{,}000$ bước) | Chọn $\eta_0$ thấp hơn ngưỡng kẹt $3\times$; kiểm tra $b_{\text{noise}}$ | Hiệu chuẩn tốc độ học đỉnh chỉ với chi phí $30\%$ một lượt chạy đầy đủ |

<!--en:c2525580-->
| **Công thức mặc định hiện đại** | AdamW $(0.9, 0.95)$, chỉ suy giảm ma trận $\lambda = 0.1$, gọt $1.0$ | Khởi động tuyến tính $1\text{--}5\%$ + hạ nhiệt cosin/WSD về $\le 0.1\eta_0$ | Đường cơ sở tin cậy cho Transformer và các mạng sâu hiện đại |
