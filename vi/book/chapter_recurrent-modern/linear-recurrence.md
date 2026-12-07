<!--en:075ae896-->
# Truy hồi tuyến tính và phép quét song song

<!--en:4ac014eb-->
Các mạng có cổng của :numref:`sec_lstm` có thể lưu giữ thông tin qua hàng trăm bước, nhưng chúng vẫn phải xử lý chuỗi lần lượt từng token một vì các cổng và ứng viên tại mỗi bước đều phụ thuộc vào trạng thái trước đó $\mathbf{h}_{t-1}$. Trên một chuỗi dài $4{,}096$ token, mạng GRU thực thi $4{,}096$ bước cập nhật tuần tự, bỏ không phần lớn năng lực GPU lúc huấn luyện trong khi Transformer xử lý song song mọi vị trí thông qua các phép nhân ma trận lớn. Liệu một mạng hồi tiếp có thể vừa giữ được bước sinh tự hồi quy trạng thái $O(1)$ vừa huấn luyện song song trên toàn bộ các vị trí hay không?

<!--en:67051a91-->
Câu trả lời là có, ngay khi các cổng và ứng viên chỉ phụ thuộc vào đầu vào hiện tại $\mathbf{x}_t$, biến hệ thức truy hồi thành *tuyến tính* (hay chính xác hơn là *affine*) theo $\mathbf{h}_{t-1}$. Các phép cập nhật affine có thể hợp thành theo luật kết hợp giống hệt như bài toán tổng tiền tố :cite:`Hillis.Steele.1986`, giúp tính toàn bộ $T$ trạng thái chỉ trong $\lceil \log_2 T \rceil$ vòng song song. Dưới đây chúng ta đi từ mô hình suy giảm vô hướng tới kiến trúc GRU tối giản (`MinGRU`) của :citet:`Feng.Tung.Ahmed.ea.2024`, lập trình phép quét kết hợp song song, đánh giá `MinGRU` trên WikiText-103 mức byte và đo thời gian chạy thực tế đối chiếu với cả GRU tuần tự lẫn chú ý nhân quả lên tới $16{,}384$ token.

<!--en:553186e2-->
## Truy hồi tuyến tính

<!--en:2cb474b8-->
### Con số suy giảm đơn lẻ

<!--en:eb03fda8-->
Hãy bắt đầu với trạng thái vô hướng $h_t$ giữ lại một tỷ lệ cố định $a \in (0, 1)$ giá trị trước đó của nó rồi cộng thêm đầu vào $x_t$:

<!--en:2b4858d8-->
Khai triển :eqref:`eq_lr-scalar` giúp biểu diễn trực tiếp $h_t$ theo các đầu vào trong quá khứ:

<!--en:734ee400-->
Mỗi $h_t$ là một trung bình trượt có trọng số mũ của các đầu vào quá khứ với chu kỳ bán rã $\ln 2 / \ln(1/a)$ bước ($\approx 7$ bước tại $a = 0.9$; $\approx 693$ bước tại $a = 0.999$), đồng thời đạo hàm $\partial h_t / \partial x_s = a^{t-s}$ cũng suy giảm theo đúng tốc độ đó.

<!--en:c91506e0-->
### Suy giảm phụ thuộc đầu vào

<!--en:3f17df55-->
Tổng quát hóa lên trạng thái vector $\mathbf{h}_t \in \mathbb{R}^d$ với hệ số suy giảm theo từng phần tử phụ thuộc đầu vào $\mathbf{a}_t \in (0, 1)^d$ và vector *ghi* $\mathbf{b}_t \in \mathbb{R}^d$ dẫn tới hệ thức truy hồi affine:

<!--en:46afd3b3-->
Khai triển :eqref:`eq_affine_recurrence` thay lũy thừa $a^{t-s}$ bằng tích lũy tiến của các hệ số suy giảm trung gian:

<!--en:87427059-->
Vì $\mathbf{a}_t$ và $\mathbf{b}_t$ chỉ phụ thuộc vào $\mathbf{x}_t$, toàn bộ $T$ vector suy giảm và vector ghi đều có thể tính song song trên khắp chuỗi trước khi chạy hệ thức truy hồi. Và vì mỗi $\mathbf{a}_r \in (0, 1)^d$, các lượt ghi trong quá khứ có thể được bảo toàn có chọn lọc ($\mathbf{a}_r \approx \mathbf{1}$) hoặc xóa sạch ($\mathbf{a}_r \approx \mathbf{0}$) mà không bao giờ gây bùng nổ giá trị.

<!--en:f9fd904b-->
### Mô hình GRU tối giản

<!--en:e67efe9d-->
Hãy quan sát ba vị trí mà trạng thái trước đó $\mathbf{h}_{t-1}$ đi vào mô hình GRU tiêu chuẩn của :numref:`sec_gru`:

<!--en:4f6d73de-->
theo sau là $\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$. Lược bỏ ba mối phụ thuộc hồi tiếp được đánh dấu đó (qua đó loại bỏ hoàn toàn cổng đặt lại $\mathbf{r}_t$) sẽ cho *GRU tối giản* (minimal GRU – minGRU) của :citet:`Feng.Tung.Ahmed.ea.2024`:

<!--en:cd1cdd19-->
Đây là một hệ thức truy hồi affine dạng :eqref:`eq_affine_recurrence` với hệ số suy giảm $\mathbf{a}_t = \mathbf{z}_t$ và lượng ghi $\mathbf{b}_t = (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$, cắt giảm số tham số của tầng từ $6d^2$ xuống còn $2d^2$. Dù một tầng minGRU đơn lẻ không thể đặt điều kiện cho cổng của nó dựa trên nội dung đang có trong $\mathbf{h}_{t-1}$, việc xếp chồng nhiều khối minGRU xen kẽ các MLP theo từng vị trí giúp khôi phục một phần khả năng đó mà không phải hy sinh tính toán song song theo thời gian: các cổng của mỗi tầng đều nhìn thấy trạng thái của tầng ngay bên dưới. Nhờ vậy mỗi tầng có thêm một vòng đóng mở cổng phụ thuộc trạng thái, trong khi GRU cổ điển có một vòng như vậy tại mỗi bước thời gian. :numref:`subsec_dn-state-tracking` sẽ đo lường những tác vụ mà một số vòng cố định vẫn không thể giải quyết.

<!--en:ab53b684-->
## Phép quét song song

<!--en:faccc20b-->
### Hợp thành các bước affine

<!--en:527f381a-->
Nếu tính tổng khai triển :eqref:`eq_lr-unrolled-gated` một cách ngây thơ cho mọi $t = 1, \ldots, T$, ta sẽ tốn $O(T^2)$ phép toán. Thay vào đó, chúng ta khai thác tính kết hợp của phép hợp thành hàm số. Hãy biểu diễn ánh xạ affine tại bước $t$ là $\mathbf{h} \mapsto \mathbf{a}_t \odot \mathbf{h} + \mathbf{b}_t$ bằng cặp $(\mathbf{a}_t, \mathbf{b}_t)$. Áp dụng bước 1 rồi đến bước 2 cho $\mathbf{a}_2 \odot (\mathbf{a}_1 \odot \mathbf{h} + \mathbf{b}_1) + \mathbf{b}_2$, lại là một ánh xạ affine khác có các hệ số:

<!--en:9b2f721a-->
Vì phép hợp thành hàm có tính kết hợp và hợp thành của bất kỳ khối bước liên tiếp nào vẫn chỉ là một cặp $(\mathbf{a}, \mathbf{b})$ duy nhất có cùng kích thước, việc tính $\mathbf{h}_1, \ldots, \mathbf{h}_T$ từ $\mathbf{h}_0 = \mathbf{0}$ quy về một *phép quét* tiền tố kết hợp (associative scan) dưới toán tử $\bullet$ (với $\mathbf{h}_t$ được đọc trực tiếp từ thành phần thứ hai của tiền tố thứ $t$).

<!--en:048b650e-->
### Lịch nhân đôi bước nhảy

<!--en:9edab3e0-->
:numref:`fig_scan_tree` minh họa lịch nhân đôi song song của :citet:`Hillis.Steele.1986` trên $T = 8$ bước. Ở vòng $r = 0, 1, \ldots, \lceil \log_2 T \rceil - 1$, mỗi vị trí kết hợp với vị trí nằm lùi về phía trước nó một sải bước $2^r$. Sau $\lceil \log_2 T \rceil$ vòng, mọi vị trí đều nắm giữ tiền tố hoàn chỉnh của mình.

<!--en:ea68843a-->
![Một phép quét song song trên tám bước. Mỗi ô cho biết giá trị của nó gộp những bước nào, với $(1{:}4)$ nghĩa là từ bước 1 đến bước 4. Trong mỗi vòng, từng vị trí kết hợp với vị trí nằm lùi về trước một sải bước cố định (mũi tên xanh dương), và sải bước nhân đôi qua từng vòng; các mũi tên nét đứt sao chép nguyên giá trị không đổi. Các ô màu xanh cổ vịt chứa các tiền tố đã hoàn chỉnh. Sau $\log_2 8 = 3$ vòng, mọi vị trí đều hoàn tất.](../img/mdl-modernrnn-scan-tree.svg)

<!--en:c677c2e4-->
Lịch nhân đôi Hillis–Steele thực hiện $O(T \log_2 T)$ phép kết hợp qua $\lceil \log_2 T \rceil$ vòng song song, trong khi lịch cây quét lên/quét xuống *hiệu quả khối lượng* của :citet:`Blelloch.1990` chỉ thực hiện $\sim 2T$ phép kết hợp qua $2\lceil \log_2 T \rceil$ vòng thu hẹp dần.

<!--en:507bf689-->
Ta viết lịch nhân đôi súc tích dưới tên hàm `associative_scan`.

<!--en:e4af7dfc-->
Ta gọi hàm hiệu quả khối lượng tích hợp sẵn của XLA là `jax.lax.associative_scan`.

<!--en:869d223f-->
### Lập trình

<!--en:f2035749-->
Hàm `linear_scan` tính toàn bộ các trạng thái $\mathbf{h}_1, \ldots, \mathbf{h}_T$ của :eqref:`eq_affine_recurrence` dọc theo trục thời gian (trục 1), gộp trạng thái khởi đầu tùy chọn $\mathbf{h}_0$ vào lượt ghi đầu tiên theo công thức $\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$.

<!--en:5701493e-->
Hãy kiểm chứng `linear_scan` so với vòng lặp tuần tự từng bước trên độ dài $T = 100$ (một số không phải lũy thừa của hai).

<!--en:1ecba678-->
Phép quét song song và vòng lặp tuần tự khớp nhau trong phạm vi dung sai làm tròn float32 ($< 10^{-6}$).

<!--en:f8151318-->
## Mô hình ngôn ngữ hồi tiếp tuyến tính

<!--en:ac4e0e12-->
### Mô hình minGRU trên dữ liệu văn bản

<!--en:f66dc32e-->
Bọc `linear_scan` xung quanh hai phép chiếu tuyến tính ($\mathbf{W}_\textrm{z}$ và $\mathbf{W}_\textrm{h}$) giúp lập trình `MinGRU` :eqref:`eq_mingru` như một bộ trộn chuỗi thay thế trực tiếp bên trong `d2l.SeqLM`.

<!--en:c39b4c56-->
Việc lược bỏ $\mathbf{h}_{t-1}$ khỏi các cổng làm mất bao nhiêu chất lượng mô hình hóa trên WikiText-103 mức byte? Sử dụng đúng thiết lập của :numref:`subsec_deep-rnn` (4 khối `d2l.SeqLM`, cửa sổ 128 byte, 1000 bước), trước tiên ta định nghĩa `text_model` cùng ba nhánh đối chiếu `arms`: `GRU` ($d = 256$, có $3.81\textrm{M}$ tham số), `minGRU` ở cùng độ rộng ($d = 256$, có $2.76\textrm{M}$ tham số) và `minGRU` mở rộng cho bằng số lượng tham số (`minGRU, d=302`, có $3.81\textrm{M}$ tham số):

<!--en:516497af-->
Ta nạp tập dữ liệu `WikiText103` cửa sổ 128 byte, chạy `d2l.text_table` trên cả ba nhánh và giữ lại mô hình `minGRU` đã huấn luyện đầu tiên để kiểm tra bên trong:

<!--en:78a5f29d-->
Ở cùng độ rộng ($d = 256$), `minGRU` về đích kém `GRU` $\sim 0.05$ nat/byte ($1.35$ so với $1.30$), còn khi cân bằng số lượng tham số (`minGRU, d=302`), nó thu hẹp khoảng hai phần năm cách biệt đó ($\sim 1.33$), ngang bằng với mạng RNN dùng $\tanh$ thuần túy của :numref:`subsec_deep-rnn` đồng thời vượt qua mô hình cơ sở dùng chú ý ($1.38$) và huấn luyện bằng phép quét song song thay vì vòng lặp tuần tự.

<!--en:6f13ac1c-->
### Bên trong mô hình đã huấn luyện

<!--en:cd6d0c1b-->
Để kiểm tra mức độ `minGRU` dựa vào trạng thái hồi tiếp của nó, ta đánh giá mô hình đã huấn luyện ở độ rộng $d = 256$ khi đặt trạng thái về 0 trước mỗi bước (`StateReset`, khiến $\mathbf{h}_t = \mathbf{b}_t$ chỉ phụ thuộc vào byte hiện tại).

<!--en:83eff573-->
Đặt trạng thái về 0 làm mất mát kiểm định tăng vọt từ $1.35$ lên $2.48$ nat/byte (về bản chất trùng với đường cơ sở bigram mức byte thực nghiệm $2.45$ nat/byte của :numref:`sec_gpt`), xác nhận rằng hơn $1.1$ nat/byte đến từ ngữ cảnh được mang theo trong trạng thái.

<!--en:5bfe6149-->
Ta cũng có thể kiểm tra phân phối các hệ số suy giảm của cổng cập nhật $\mathbf{z}_t$ ở khối đầu tiên trước và sau huấn luyện. Bổ sung phương thức `first_mixer_input` vào `d2l.SeqLM` cho phép trích xuất các embedding token đã chuẩn hóa đưa vào bộ trộn đầu tiên.

<!--en:4eaa1a18-->
Truyền một minibatch kiểm định qua `first_gates` trên cả mô hình `minGRU` chưa huấn luyện lẫn mô hình `model` đã huấn luyện giúp lập bảng tỷ trọng các cổng cập nhật vượt ngưỡng $0.5$, $0.9$ và $0.99$:

<!--en:09683d25-->
Quá trình huấn luyện làm tăng tỷ trọng các cổng có chu kỳ bán rã $\ge 7$ byte ($g > 0.9$) lên hơn mười lần (từ $\sim 1\%$ lên khoảng $18\%$), khớp với thang thời gian cấp độ từ vựng cần thiết trên các cửa sổ 128 byte, trong khi hầu như không có cổng nào chạm tới vùng $g > 0.99$ (chu kỳ bán rã 69 byte) khi xuất phát từ khởi tạo hệ số điều chỉnh bằng số không.

<!--en:bb396fe5-->
## Chi phí tính toán so với chú ý

<!--en:3ea1e294-->
### Khối lượng tính toán, độ sâu và bộ nhớ

<!--en:7a20e199-->
:numref:`tab_linear-recurrence-cost` đối chiếu khối lượng tính toán huấn luyện tiệm cận, độ sâu tuần tự và kích thước trạng thái sinh tự hồi quy của một tầng có độ rộng $d$ trên chuỗi dài $T$ token.

<!--en:c098b47f-->
:Chi phí của một tầng có độ rộng $d$ trên $T$ token, bỏ qua các thừa số hằng.

<!--en:ab2e7ff7-->
| Tầng | Khối lượng huấn luyện | Số bước nối tiếp | Bộ nhớ khi sinh |

<!--en:6c6b5287-->
| GRU, chạy từng bước một | $T d^2$ | $T$ | $d$ |

<!--en:bdf03237-->
| minGRU, quét nhân đôi | $T d^2 + T d \log_2 T$ | $\log_2 T$ | $d$ |

<!--en:9229226f-->
| minGRU, quét hiệu quả khối lượng | $T d^2 + T d$ | $2 \log_2 T$ | $d$ |

<!--en:884ea703-->
| Chú ý nhân quả | $T d^2 + T^2 d$ | một vài phép nhân ma trận | $2 T d$ |

<!--en:65d996a9-->
Cả `GRU` lẫn `minGRU` đều thực hiện khối lượng phép chiếu bậc $O(Td^2)$ và mang theo vector trạng thái bậc $O(d)$ khi giải mã, nhưng `minGRU` rút gọn độ sâu huấn luyện tuần tự từ $T$ bước nhân ma trận–vector xuống chỉ còn $O(\log_2 T)$ vòng quét theo từng phần tử. Chú ý nhân quả có độ sâu tuần tự bậc $O(1)$ lúc huấn luyện, nhưng khối lượng tính điểm chú ý và trộn giá trị của nó tăng bậc hai theo $O(T^2 d)$ (vượt qua mức $8Td^2$ FLOP phép chiếu quanh ngưỡng $T \approx 4d$) và bộ nhớ đệm KV lúc suy luận tăng tuyến tính theo $2Td$.

<!--en:709e074b-->
### Chi phí đo thực nghiệm

<!--en:388695b3-->
Để thấy nơi các quy luật co giãn này cắt nhau trên phần cứng thực tế, chúng ta đo thời gian chạy một lượt lan truyền xuôi cộng lan truyền ngược ở định dạng float16 với độ rộng $d = 256$, giữ cố định tổng số token mỗi batch ở mức $B \times T = 65{,}536$ khi quét độ dài chuỗi $T$ từ $512$ lên $16{,}384$. Khi tổng số token được giữ cố định, bất kỳ tầng nào có chi phí tuyến tính nghiêm ngặt theo $T$ sẽ cho đường cong nằm ngang, trong khi tầng nào bị chi phối bởi $O(T)$ bước tuần tự hoặc chi phí cặp bậc hai $O(T^2)$ sẽ nhân đôi thời gian chạy mỗi khi $T$ tăng gấp đôi.

<!--en:83efca2c-->
Quét `time_call` qua các độ dài chuỗi $T \in \{512, 1024, 2048, 4096, 8192, 16384\}$ giúp so sánh thời gian chạy thực tế của `GRU`, `minGRU` và `attention` trên hệ trục log–log:

<!--en:3024f70d-->
Các đường cong thực nghiệm khớp chặt chẽ với :numref:`tab_linear-recurrence-cost`:

<!--en:d00847cc-->
- **`GRU`:** chậm nhất ở mọi độ dài, tăng hơn $15\times$ khi đi từ $T = 512$ lên $16{,}384$ vì $T$ bước tuần tự của nó không thể song song hóa theo trục thời gian.

<!--en:a2601424-->
- **`minGRU`:** gần như đi ngang xuyên suốt mức tăng 32 lần của độ dài chuỗi.

<!--en:9779167c-->
- **`attention`:** gần như đi ngang cho tới $T \approx 2{,}048$ khi các phép chiếu bậc $O(Td^2)$ và lưu lượng bộ nhớ còn chi phối, sau đó uốn cong đi lên theo tỷ lệ tăng $2\times$ sau mỗi lần nhân đôi độ dài một khi số hạng chú ý bậc $O(T^2 d)$ chiếm ưu thế.

<!--en:76e47856-->
Phép quét nhân đôi của `minGRU` chỉ tăng chưa đầy $50\%$; `attention` nhanh hơn ở các độ dài ngắn, cắt qua đường của nó gần $T = 4{,}096$ rồi tụt lại phía sau khoảng $2.5\times$ tại $T = 16{,}384$.

<!--en:96784ed1-->
Phép quét hiệu quả khối lượng của `minGRU` giữ nguyên đường nằm ngang và nhanh hơn `attention` ở mọi độ dài, nhanh gấp khoảng $14\times$ tại $T = 16{,}384$.

<!--en:cff0613c-->
Thứ mà `minGRU` vẫn còn thiếu là một phương pháp có cấu trúc để khởi tạo và điều khiển các bộ nhớ đa thang thời gian, câu hỏi mà :numref:`sec_ssm` sẽ giải quyết thông qua các mô hình không gian trạng thái thời gian liên tục.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:2cde00c0-->
Loại bỏ trạng thái trước đó $\mathbf{h}_{t-1}$ khỏi các cổng của tầng hồi tiếp mang lại hệ thức truy hồi affine $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$, có các bước hợp thành được theo luật kết hợp qua công thức $(\mathbf{a}_1, \mathbf{b}_1) \bullet (\mathbf{a}_2, \mathbf{b}_2) = (\mathbf{a}_1 \odot \mathbf{a}_2, \mathbf{a}_2 \odot \mathbf{b}_1 + \mathbf{b}_2)$. Một phép quét kết hợp tính toàn bộ $T$ trạng thái chỉ trong $O(\log_2 T)$ vòng song song lúc huấn luyện mà vẫn bảo toàn bước cập nhật tuần tự trạng thái $O(1)$ lúc giải mã. Khi áp dụng cho GRU, phép giản lược này tạo ra `MinGRU`, đạt hiệu năng ngang ngửa mạng RNN thuần túy có cùng số tham số trên WikiText-103 mức byte (chỉ kém GRU đầy đủ khoảng $0.03$ nat/byte) trong khi huấn luyện với thời gian trên mỗi token gần như không đổi lên tới $16{,}384$ token, nhanh hơn trên một bậc độ lớn so với GRU tuần tự và nhanh hơn nhiều lần so với chú ý bậc hai ở ngữ cảnh dài.

<!--en:2294243a-->
## Bài tập

<!--en:c6872e78-->
1. **Tính đóng dưới phép hợp thành.** Một phép quét song song đòi hỏi nhiều hơn tính kết hợp đơn thuần: hợp thành của bất kỳ dãy bước liên tiếp nào cũng phải biểu diễn được bằng đúng bấy nhiêu con số như một bước đơn lẻ để mọi phép kết hợp đều có chi phí như nhau.
    1. Hãy tổng quát hóa :eqref:`eq_scan_combine` cho hệ thức truy hồi $\mathbf{h}_t = \mathbf{A}_t \mathbf{h}_{t-1} + \mathbf{b}_t$ với các ma trận dày đặc $\mathbf{A}_t \in \mathbb{R}^{d \times d}$, chú ý giữ đúng thứ tự các nhân tử trong mỗi tích. Hãy đếm số phép nhân-cộng của một phép kết hợp và của một bước tuần tự. Hãy so sánh tổng khối lượng tính toán của phép quét nhân đôi (khoảng $T \log_2 T$ phép kết hợp) với vòng lặp tuần tự tại $T = 4096$ và $d = 64$. Phép so sánh này gợi ý điều gì về các ma trận chuyển tiếp dày đặc?
    1. Đối với bước vô hướng $h \mapsto \tanh(w_t h + c_t)$, hãy chứng minh rằng hợp thành của hai bước với $w_1, w_2 \neq 0$ không có dạng $h \mapsto \tanh(w h + c)$ với bất kỳ $w$ và $c$ nào. Một phép quét sẽ phải lưu trữ những gì để biểu diễn hợp thành của $k$ bước?

<!--en:2ffdb390-->
1. [code] **Con đường tính trực tiếp.** Đối với hệ số suy giảm vô hướng, tổng khai triển :eqref:`eq_lr-unrolled-gated` có thể tính mà không cần phép quét, thông qua các tích lũy tiến $P_t = a_1 a_2 \cdots a_t$ và một tổng lũy tiến duy nhất.
    1. Hãy chỉ ra rằng $h_t = P_t \sum_{s=1}^{t} b_s / P_s$. Hãy lập trình công thức này bằng hai hàm thư viện `cumprod` và `cumsum` rồi so sánh với `linear_scan` ở định dạng số thực 32-bit trên các hệ số suy giảm rút gần mức 0.9. Công thức này thất bại ở độ dài nào, và vì sao phép quét lại không gặp lỗi ở độ dài đó?
    1. :citet:`Feng.Tung.Ahmed.ea.2024` khắc phục công thức trên bằng cách làm việc với logarit của các hệ số suy giảm và lượng ghi, thay tổng thông thường bằng phép tính log-sum-exp lũy tiến. Hãy lập trình bản khắc phục đó. Cách làm này đòi hỏi điều kiện gì về dấu của các lượng ghi, và các tác giả đã xử lý điều kiện ấy như thế nào?

<!--en:98fa5295-->
1. [code] **Hàm phi tuyến trên ứng viên.** `MinGRU` giữ lại hàm $\tanh$ trên ứng viên $\tilde{\mathbf{h}}_t$, trong khi :citet:`Feng.Tung.Ahmed.ea.2024` sử dụng ứng viên tuyến tính.
    1. Xuất phát từ $\mathbf{h}_0 = \mathbf{0}$, hãy viết từng tọa độ của $\mathbf{h}_t$ dưới dạng tổng có trọng số của các ứng viên $\tilde{\mathbf{h}}_1, \ldots, \tilde{\mathbf{h}}_t$. Hãy chứng minh rằng các trọng số đều không âm và có tổng không vượt quá một, từ đó suy ra một cận trên cho $|\mathbf{h}_t|$ đúng ở mọi độ dài chuỗi, trong cả hai trường hợp có và không có $\tanh$.
    1. Hãy bỏ hàm $\tanh$, huấn luyện mô hình ngôn ngữ trong mục này hai lần bằng `d2l.train_text` và so sánh mất mát kiểm định với hai lần chạy của `MinGRU`. Mức chênh lệch có lớn hơn độ phân tán giữa các lần chạy không? Hãy liên hệ điều bạn quan sát được với cận trên vừa tìm.

<!--en:8351519d-->
1. [code] **Truyền trạng thái qua các đoạn.** Hàm `linear_scan` chấp nhận trạng thái khởi đầu, nên một chuỗi dài có thể được xử lý thành từng đoạn nối tiếp nhau.
    1. Hãy chia một chuỗi có độ dài $T$ thành các khối có độ dài $\tau$, chạy phép quét trên từng khối xuất phát từ trạng thái cuối cùng của khối ngay trước, rồi kiểm tra rằng các trạng thái ghép nối lại khớp với một lần gọi hàm duy nhất trên toàn bộ chuỗi.
    1. Bây giờ hãy chặn gradient đi qua trạng thái mang sang tại mọi ranh giới khối. Giá trị các trạng thái không hề thay đổi. Những đóng góp nào vào gradient của hàm mất mát tại bước $t$ bị biến mất, và mô hình sau huấn luyện vẫn có thể khai thác những mối phụ thuộc nào khi sinh văn bản? Hãy so sánh với phương pháp lan truyền ngược qua thời gian bị cắt ngắn (:numref:`sec_bptt`).

<!--en:23b396e6-->
1. [code] **Phép quét hiệu quả khối lượng.** ● Một lịch đệ quy thực hiện ít phép toán hơn lịch nhân đôi: trước hết kết hợp các cặp liền kề để giảm nửa độ dài chuỗi; quét đệ quy trên chuỗi nửa độ dài đó để thu được mọi tiền tố ở vị trí chẵn; sau đó tính nốt từng tiền tố còn lại chỉ bằng thêm một phép kết hợp nữa.
    1. Với $T = 2^k$, hãy đếm tổng số phép kết hợp và số vòng kết hợp của mỗi lịch, rồi so sánh cả hai với $T - 1$ bước của vòng lặp tuần tự tại $T = 16384$.
    1. Hãy lập trình cả hai lịch bằng thao tác cắt lát mảng, kiểm chứng cả hai với `sequential_scan` và đo thời gian chạy ở các độ dài trong thí nghiệm của :numref:`subsec_linear-recurrence-cost`. Tỷ số thời gian chạy có bám theo tỷ số số lượng phép kết hợp không? Hãy giải thích vì sao hai tỷ số này có thể khác nhau ở các độ dài chuỗi ngắn.

<!--en:7b3a7b51-->
[Thảo luận](https://d2l.discourse.group/t/36885)

<!--en:7ec304cd-->
Truy hồi tuyến tính và phép quét kết hợp song song<br>**chuyển tiếp trạng thái affine · GRU tối giản (minGRU) · quét tiền tố kết hợp · độ phức tạp so với chú ý**

<!--en:1a0384ee-->
::: {.slide title="Nút thắt song song hóa trên GPU của truy hồi phi tuyến"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:b0232b52-->
- **Nút thắt tuần tự:** Trên $T = 4{,}096$ token, một GRU phi tuyến phải chạy nối tiếp $4{,}096$ bước vì bước $t$ phải chờ $\mathbf{h}_{t-1}$ nằm bên trong hàm $\tanh(\cdot)$.

<!--en:807e44a0-->
- **Bước đột phá tuyến tính hóa:** Loại bỏ $\mathbf{h}_{t-1}$ khỏi các cổng biến phép chuyển tiếp thành dạng affine ($\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$).

<!--en:9055e57b-->
- **Độ sâu logarit:** Các phép chuyển tiếp affine hợp thành theo luật kết hợp chỉ trong $\log_2 4{,}096 = 12$ vòng song song.

<!--en:81c26246-->
::: {.slide title="Truy hồi tuyến tính vô hướng dưới dạng tổng trượt hàm mũ"}

<!--en:1fc1aaf9-->
[Cơ sở truy hồi tuyến tính]{.kicker}

<!--en:c805daee-->
- **Đáp ứng xung:** Một xung đơn vị tại $s=1$ suy giảm theo cấp số nhân $a^{t-1}$ với chu kỳ bán rã $\tau_{1/2} = \ln 2 / \ln(1/a)$.

<!--en:37c7dca9-->
- **Đối xứng xuôi–ngược:** Độ nhạy lan truyền ngược $\partial h_t / \partial x_s = a^{t-s}$ khớp y hệt với trọng số lưu giữ ở chiều lan truyền xuôi.

<!--en:da9ffc0e-->
::: {.slide title="Truy hồi vector affine phụ thuộc đầu vào"}

<!--en:ea2761b6-->
[Hệ số suy giảm biến thiên theo thời gian]{.kicker}

<!--en:1c2fa51f-->
- **Tiền tính toán song song:** Vì $\mathbf{a}_t, \mathbf{b}_t$ chỉ phụ thuộc vào $\mathbf{x}_t$, toàn bộ $T$ cổng và vector ghi được tính gọn trong một phép GEMM theo batch duy nhất.

<!--en:0ad40049-->
- **Đóng mở xung nhịp có chọn lọc:** Các token quan trọng đặt $a_{t,i} \approx 0$ để ghi dữ kiện mới; các token đệm đặt $a_{t,i} \approx 1$ để đóng băng bộ nhớ mà không bị suy giảm.

<!--en:c6648962-->
::: {.slide title="Suy dẫn GRU tối giản (minGRU) từ GRU tiêu chuẩn"}

<!--en:aa03a86b-->
[Kiến trúc minGRU]{.kicker}

<!--en:3e07d0a3-->
- **Lược bỏ đầu vào hồi tiếp ở cổng:** Bỏ $\mathbf{W}_{\textrm{hz}}\mathbf{h}_{t-1}$, $\mathbf{W}_{\textrm{hr}}\mathbf{h}_{t-1}$ và $\mathbf{W}_{\textrm{hh}}(\mathbf{r}_t \odot \mathbf{h}_{t-1})$ khỏi GRU tiêu chuẩn (Feng và cộng sự, 2024).

<!--en:6d936477-->
- **Gọn nhẹ và sẵn sàng cho phép quét:** Giảm số tham số đi $3\times$ ($6d^2 \to 2d^2$) và khớp trực tiếp với dạng $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$.

<!--en:e46e2bbc-->
::: {.slide title="Một tầng tuyến tính đánh mất điều gì và chiều sâu khôi phục được gì"}

<!--en:141be7ae-->
[Đánh đổi năng lực biểu diễn]{.kicker}

<!--en:049372e0-->
- **Điểm mù của một tầng đơn lẻ:** Vì $\mathbf{z}_t = \sigma(\mathbf{W}_\textrm{z}\mathbf{x}_t + \mathbf{b}_\textrm{z})$ không nhìn thấy $\mathbf{h}_{t-1}$, một mô hình `minGRU` 1 tầng không biết liệu ô nhớ đã đầy hay chưa nên sẽ ghi đè khi gặp các chữ số sau.

<!--en:db3a8eda-->
- **Chiều sâu bổ sung một vòng đặt điều kiện trạng thái mỗi tầng:** Trong chồng 2 khối, trạng thái $\mathbf{h}_t^{(1)}$ của Tầng 1 tóm tắt lịch sử để cổng $\mathbf{z}_t^{(2)}$ của Tầng 2 khóa ô nhớ lại mà vẫn giữ nguyên khả năng huấn luyện quét song song.

<!--en:090aa603-->
::: {.slide title="Hợp thành kết hợp của các phép chuyển tiếp trạng thái affine"}

<!--en:a33813a5-->
[Đại số của phép quét song song]{.kicker}

<!--en:0cdb1536-->
- **Tính đóng dưới phép hợp thành:** Hợp thành hai bước affine $f_2(f_1(\mathbf{h}))$ tạo ra một cặp affine duy nhất $(\mathbf{A}, \mathbf{B})$ có độ rộng $d$ chỉ với khối lượng tính toán theo từng phần tử bậc $O(d)$.

<!--en:802bff53-->
- **Có tính kết hợp (nhưng không giao hoán):** Thứ tự nhóm ngoặc không làm thay đổi kết quả, mở khóa các phép rút gọn cây song song theo trục thời gian.

<!--en:62fe75bb-->
::: {.slide title="Lịch quét nhân đôi song song Hillis–Steele"}

<!--en:20cd62bf-->
[Quét tiền tố song song]{.kicker}

<!--en:bfe69a5b-->
- **Lịch nhân đôi sải bước (Hillis và Steele, 1986):** Trong vòng $r = 0, 1, \ldots, \lceil \log_2 T \rceil - 1$, mọi vị trí $t > 2^r$ kết hợp song song với vị trí $t - 2^r$:
  $$\text{stride } s = 1 \to 2 \to 4 \to \cdots \to 2^{\lceil\log_2 T\rceil - 1}$$

<!--en:d4230553-->
- **Cây nhân đôi so với cây hiệu quả khối lượng:** Hillis–Steele thực hiện $O(T \log_2 T)$ phép kết hợp qua $\lceil \log_2 T \rceil$ vòng, trong khi cây quét lên/quét xuống của Blelloch (Blelloch, 1990) thực hiện $\sim 2T$ phép kết hợp qua $2\lceil \log_2 T \rceil$ vòng.

<!--en:5f503ad5-->
::: {.slide title="Lập trình associative_scan và linear_scan" only="pytorch"}

<!--en:48bd9be4-->
[Kiến trúc mã nguồn phép quét]{.kicker}

<!--en:6c06d3df-->
Hàm `associative_scan` cắt lát `earlier = x[:, :-s]` và `later = x[:, s:]` theo các sải bước nhân đôi $s = 1, 2, 4, \ldots$:

<!--en:4dcbf897-->
- **Xử lý trạng thái đầu (`h0`):** `linear_scan(a, b, h0)` gộp trạng thái đầu khác không $\mathbf{h}_0$ vào lượt ghi của bước đầu tiên ($\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$) trước khi chạy quét tiền tố, cho phép truyền trạng thái nối tiếp qua từng khối.

<!--en:858f2de0-->
::: {.slide title="Lập trình linear_scan bằng jax.lax.associative_scan" only="jax"}

<!--en:48bd9be4-2-->
[Kiến trúc mã nguồn phép quét]{.kicker}

<!--en:9f7af8cc-->
Hàm `linear_scan` chuyển phép kết hợp affine `combine` cho hàm hiệu quả khối lượng `jax.lax.associative_scan` của XLA:

<!--en:4dcbf897-2-->
- **Xử lý trạng thái đầu (`h0`):** `linear_scan(a, b, h0)` gộp trạng thái đầu khác không $\mathbf{h}_0$ vào lượt ghi của bước đầu tiên ($\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$) trước khi chạy quét tiền tố, cho phép truyền trạng thái nối tiếp qua từng khối.

<!--en:cb638701-->
::: {.slide title="Kiểm chứng phép quét song song so với chạy tuần tự từng bước"}

<!--en:eb538359-->
[Lập trình phép quét]{.kicker}

<!--en:c7a6206d-->
`linear_scan(a, b, h0)` gộp trạng thái đầu tùy chọn $\mathbf{h}_0$ vào lượt ghi đầu tiên ($\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$) rồi chạy phép quét tiền tố kết hợp dọc theo trục thời gian:

<!--en:acd7ca6f-->
Ngay cả trên độ dài không phải lũy thừa của hai ($T = 100$), phép quét song song và vòng lặp tuần tự vẫn khớp nhau tới mức sai số làm tròn `float32` ($\sim 10^{-7}$).

<!--en:4f904f63-->
::: {.slide title="Đánh giá minGRU trên WikiText-103 mức byte"}

<!--en:a94e4287-->
[Chuẩn đánh giá mô hình hóa ngôn ngữ]{.kicker}

<!--en:794a17d9-->
Sử dụng chuẩn đánh giá `SeqLM` 4 khối (cửa sổ $128$ byte, $1{,}000$ bước AdamW), ta so sánh `GRU` ($d = 256$), `minGRU` ($d = 256$) và cấu hình cân bằng số tham số `minGRU, d=302` ($3.81\text{M}$ tham số):

<!--en:0b15c636-->
Ở cùng độ rộng ($2.76\text{M}$ so với $3.81\text{M}$ tham số), `minGRU` kém `GRU` $\sim 0.05$ nat/byte ($1.35$ so với $1.30$); khi cân bằng số tham số (`minGRU, d=302`), khoảng cách thu hẹp xuống còn $\sim 0.03$ nat/byte đồng thời vượt qua đường cơ sở dùng chú ý ($1.38$).

<!--en:a0640efe-->
::: {.slide title="Thăm dò vai trò của trạng thái: thí nghiệm đặt lại trạng thái"}

<!--en:96625095-->
[Bên trong mô hình đã huấn luyện]{.kicker}

<!--en:161af61f-->
Bao nhiêu phần chất lượng dự đoán của `minGRU` đến từ ngữ cảnh lưu trong $\mathbf{h}_{t-1}$ so với đặc trưng của token hiện tại trên luồng phần dư? Ta đánh giá mô hình đã huấn luyện khi cưỡng bức $\mathbf{h}_{t-1} = \mathbf{0}$ tại mọi bước (`StateReset`, sao cho $\mathbf{h}_t = \mathbf{b}_t$):

<!--en:6f59a5a9-->
- **Hơn 1.1 nat/byte đến từ bộ nhớ hồi tiếp:** Đặt trạng thái về 0 làm mất mát kiểm định xấu đi từ **$1.35$** lên **$2.48$ nat/byte**, rơi thẳng về mức cơ sở bigram byte thực nghiệm ($2.45$ nat/byte).

<!--en:5a21db35-->
::: {.slide title="Cách quá trình huấn luyện dịch chuyển phân phối chu kỳ bán rã của cổng"}

<!--en:600183bc-->
[Phân tích thang thời gian của cổng]{.kicker}

<!--en:7744a306-->
Kiểm tra các cổng cập nhật $\mathbf{z}_t \in (0, 1)^d$ của khối `minGRU` đầu tiên trên một batch kiểm định trước và sau $1{,}000$ bước huấn luyện:

<!--en:52dd5563-->
- **Hình thành bộ nhớ cỡ từ vựng:** Lúc mới khởi tạo ($\mathbf{b}_\textrm{z} = \mathbf{0}$), chỉ $1\%$–$2\%$ số cổng vượt ngưỡng $0.9$ (chu kỳ bán rã $\ge 7$ byte); quá trình huấn luyện mở rộng tỷ trọng này lên hơn mười lần tới mức $\sim 18\%$.

<!--en:e22d508e-->
- **Vì sao hầu như không có cổng nào vượt $0.99$ (chu kỳ bán rã $69$ byte):** Trên cửa sổ 128 byte, ngữ cảnh từ và cụm từ cục bộ chi phối hàm mất mát, đồng thời khởi tạo hệ số điều chỉnh bằng không nằm rất xa vùng $0.99$–$0.999$, một hạn chế mà §{sec_ssm} sẽ giải quyết trực tiếp.

<!--en:2eadb055-->
::: {.slide title="Độ phức tạp tiệm cận: GRU so với phép quét so với chú ý"}

<!--en:5c137d8c-->
[Khối lượng tính toán, độ sâu và bộ nhớ]{.kicker}

<!--en:dbe2df99-->
- **`GRU` tuần tự:** $\Theta(T d^2)$ FLOP trải qua $\Theta(T)$ bước nối tiếp với trạng thái sinh bậc $\Theta(d)$.

<!--en:3a2801f0-->
- **Phép quét `minGRU` song song:** $\Theta(T d^2)$ FLOP cho các phép chiếu với độ sâu chỉ $\Theta(\log_2 T)$ trong khi vẫn giữ trạng thái suy luận bậc $\Theta(d)$.

<!--en:3e5f4fff-->
- **Điểm giao cắt của chú ý nhân quả:** Chi phí tính điểm chú ý theo cặp ($2T^2 d$) vượt qua chi phí phép chiếu ($8Td^2$) ngay khi $\mathbf{T > 4d}$.

<!--en:587b593e-->
::: {.slide title="Thời gian chạy thực tế theo độ dài chuỗi lên tới 16 384"}

<!--en:0240f3fd-->
[Chuẩn đánh giá phần cứng]{.kicker}

<!--en:22e1273b-->
Thời gian chạy xuôi + ngược (ms) ở định dạng `float16` tại độ rộng $d = 256$ khi giữ cố định tổng số token mỗi batch ở mức $B \times T = 65{,}536$ khi quét $T$ từ $512$ lên $16{,}384$:

<!--en:65e987c8-->
::: {.slide title="Lưu lượng bộ nhớ của quét nhân đôi so với chú ý bậc hai" only="pytorch"}

<!--en:430cb597-->
[Phân tích quy mô trên PyTorch]{.kicker}

<!--en:01a6b062-->
Khi giữ cố định tổng số token trong batch ở mức $B \times T = 65{,}536$, một tầng thời gian tuyến tính lý tưởng có đường cong hoàn toàn nằm ngang:

<!--en:437c2a0c-->
- **`GRU` tuần tự (độ sâu $O(T)$):** Chậm nhất ở mọi độ dài, tăng $>15\times$ từ $T = 512$ lên $16{,}384$ vì nhân đôi $T$ làm nhân đôi số bước hạt nhân phụ thuộc nối tiếp đồng thời chia đôi mức song song theo batch $B$.

<!--en:b207bae8-->
- **`minGRU` biên dịch (quét nhân đôi):** Thực hiện $\lceil \log_2 T \rceil$ lượt duyệt bộ nhớ ($9$ vòng tại $T = 512$ lên $14$ vòng tại $T = 16{,}384$), chỉ tăng chưa đầy $50\%$ khi độ dài chuỗi tăng gấp $32\times$.

<!--en:8820fb37-->
- **`attention` nhân quả (khối lượng $O(T^2 d)$):** Đi ngang cho tới $T = 2{,}048$ khi các phép chiếu và chi phí cố định còn chi phối, cắt qua đường quét nhân đôi gần $T = 4{,}096$ rồi leo lên theo tỷ lệ $2\times$ mỗi lần nhân đôi độ dài, chậm hơn `minGRU` tới **$2.5\times$ tại $T = 16{,}384$**.

<!--en:aa6883e8-->
::: {.slide title="Phép quét XLA hiệu quả khối lượng so với chú ý cuDNN hợp nhất" only="jax"}

<!--en:bb24bb81-->
[Phân tích quy mô trên JAX]{.kicker}

<!--en:01a6b062-2-->
Khi giữ cố định tổng số token trong batch ở mức $B \times T = 65{,}536$, một tầng thời gian tuyến tính lý tưởng có đường cong hoàn toàn nằm ngang:

<!--en:054a52bf-->
- **`GRU` tuần tự (độ sâu $O(T)$):** Chậm nhất ở mọi độ dài, tăng $>15\times$ từ $T = 512$ lên $16{,}384$ vì nhân đôi $T$ làm nhân đôi số bước quét tuần tự đồng thời chia đôi kích thước batch $B$.

<!--en:4fa8a54c-->
- **`minGRU` hiệu quả khối lượng (`jax.lax.associative_scan`):** Thực hiện $\sim 2T$ phép kết hợp theo từng phần tử bất kể $T$, giữ đường cong **hoàn toàn nằm ngang ($\sim 1.2\text{ ms}$) qua mức tăng $32\times$ về độ dài chuỗi** và vượt qua cơ chế chú ý ở mọi độ dài.

<!--en:facb1f20-->
- **`FusedAttention` của cuDNN (khối lượng $O(T^2 d)$):** Đi ngang cho tới $T = 2{,}048$, sau đó uốn cong đi lên theo mức $2\times$ mỗi lần nhân đôi độ dài ngay khi phép trộn cặp bậc hai chiếm ưu thế, chậm hơn `minGRU` **khoảng $14\times$ tại $T = 16{,}384$**.

<!--en:54e3744e-->
::: {.slide title="Kiểm tra khái niệm: độ sâu phép quét, tính đóng và điểm giao cắt"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:bac06233-->
Hãy trả lời ba câu hỏi sau về truy hồi tuyến tính và phép quét song song:

<!--en:403d9a05-->
1. Đối với chuỗi có độ dài $T = 16{,}384$, phép quét nhân đôi Hillis–Steele cần bao nhiêu vòng song song so với vòng lặp tuần tự, và kết quả kết hợp nhị phân $(0.5, 1) \bullet (0.5, 2)$ bằng bao nhiêu?

<!--en:dfa67805-->
2. Vì sao phép chuyển tiếp ma trận dày đặc $\mathbf{h}_t = \mathbf{A}_t \mathbf{h}_{t-1} + \mathbf{b}_t$ ($\mathbf{A}_t \in \mathbb{R}^{d \times d}$) trở nên quá đắt đỏ khi chạy quét ở độ rộng $d = 256$, mặc dù phép hợp thành ma trận vẫn có tính kết hợp?

<!--en:5918dffe-->
3. Trong chuẩn đánh giá giữ cố định tổng số token ($B \times T = 65{,}536$, $d = 256$), vì sao thời gian chạy của `GRU` lại tăng gấp đôi mỗi khi $T$ tăng gấp đôi dù tổng số phép tính $B T d^2$ FLOP là hằng số?

<!--en:557b98b6-->
**Đáp án:**

<!--en:efc0d2c6-->
1. $\log_2 16{,}384 = \mathbf{14\text{ rounds}}$ (so với $16{,}383$ bước tuần tự); $(0.5, 1) \bullet (0.5, 2) = (0.5 \times 0.5,\; 0.5 \times 1 + 2) = \mathbf{(0.25, 2.5)}$.

<!--en:42982fcb-->
2. Hợp thành hai phép chuyển tiếp dày đặc đòi hỏi phép nhân ma trận–ma trận $\mathbf{A}_2 \mathbf{A}_1$ tốn $O(d^3)$ FLOP thay vì $O(d)$ phép nhân theo từng phần tử (khối lượng mỗi phép kết hợp nặng hơn $d^2 = 65{,}536\times$).

<!--en:86ea1fb2-->
3. Mỗi bước của `GRU` đều phải chờ $\mathbf{h}_{t-1}$ và chịu một độ trễ khởi chạy hạt nhân/đồng bộ hóa cố định, nên nhân đôi $T$ làm nhân đôi độ trễ trên đường găng tuần tự.

<!--en:a87e6336-->
::: {.slide title="Tóm tắt: truy hồi tuyến tính và phép quét kết hợp"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:635ac7f1-->
| Cơ chế / mô hình | Định nghĩa toán học | Đặc tính quy mô và mô hình hóa cốt lõi |

<!--en:6918e6c9-->
| **Truy hồi vector affine** | $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$ | Khai triển thành $\sum_{s \le t} (\prod_{r=s+1}^t \mathbf{a}_r) \odot \mathbf{b}_s$; tín hiệu xuôi và gradient suy giảm cùng tốc độ |

<!--en:4c1e8020-->
| **GRU tối giản (`MinGRU`)** | $\mathbf{z}_t = \sigma(\mathbf{W}_\textrm{z}\mathbf{x}_t + \mathbf{b}_\textrm{z})$, $\mathbf{b}_t = (1-\mathbf{z}_t)\odot\tilde{\mathbf{h}}_t$ | Bỏ $\mathbf{h}_{t-1}$ khỏi các cổng ($2d^2$ tham số); chỉ kém GRU $0.03$ nat/byte ở cùng kích thước |

<!--en:36fa3d1f-->
| **Phép kết hợp ($\bullet$)** | $(\mathbf{a}_1, \mathbf{b}_1) \bullet (\mathbf{a}_2, \mathbf{b}_2) = (\mathbf{a}_1 \odot \mathbf{a}_2, \mathbf{a}_2 \odot \mathbf{b}_1 + \mathbf{b}_2)$ | Nén mọi khối bước liên tiếp thành một cặp duy nhất có độ rộng $d$ với chi phí $O(d)$ |

<!--en:031dfb5f-->
| **Quét nhân đôi so với quét cây** | $\lceil \log_2 T \rceil$ so với $2\lceil \log_2 T \rceil$ vòng song song | $O(T \log T)$ so với $O(T)$ phép kết hợp; thời gian chạy thực tế đi ngang tới $T = 16{,}384$ |

<!--en:d24f1f6b-->
| **Điểm giao cắt chú ý** | $8Td^2$ cho phép chiếu so với $2T^2 d$ cho điểm chú ý | Chi phí chú ý bậc hai chiếm ưu thế ngay khi $T \gtrsim 4d$ và tăng tuyến tính theo $T$ trên mỗi token |
