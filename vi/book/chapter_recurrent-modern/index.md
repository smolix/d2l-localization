<!--en:e79c11de-->
# Mô hình không gian trạng thái

<!--en:392d9d59-->
Các mạng hồi tiếp của :numref:`chap_rnn` đọc văn bản lần lượt từng token một và mang theo những gì đã đọc trong một *trạng thái* có kích thước cố định. Vì vậy, việc sinh ra token thứ một triệu cũng chỉ tốn chi phí ngang với việc sinh ra token thứ mười. Ngược lại, các mô hình Transformer của :numref:`chap_transformers` giữ lại tất cả mọi token: để trả lời câu hỏi về một bản báo cáo dài, mô hình phải lưu một khóa và một giá trị cho từng token của bản báo cáo đó (:numref:`sec_kv-cache`), khiến cả dung lượng bộ nhớ lẫn khối lượng tính toán trên mỗi token đều tăng theo độ dài ngữ cảnh. Thế nhưng trong :numref:`sec_gpt`, một mạng hồi tiếp thuần túy có cùng quy mô với mô hình GPT của chúng ta lại bị tụt lại ngay sau vài byte ngữ cảnh đầu tiên và không bao giờ bắt kịp. Liệu một mạng hồi tiếp ưu việt hơn có thể khép lại khoảng cách đó không, và ở độ dài nào thì chi phí ngày càng phình to của cơ chế chú ý bắt đầu trở thành gánh nặng thực sự?

<!--en:3f113345-->
Có hai rào cản ngáng đường. Các mạng hồi tiếp cổ điển cập nhật trạng thái một cách phi tuyến, buộc quá trình huấn luyện phải tiến hành tuần tự từng bước một và bỏ không phần lớn năng lực tính toán của GPU. Hơn nữa, một trạng thái kích thước cố định buộc phải quên bớt thông tin, nên nó phải biết chọn lọc thứ gì cần giữ lại. Lời giải hội tụ từ ba hướng nghiên cứu: cơ chế cổng từ thập niên 1990 :cite:`Hochreiter.Schmidhuber.1997,Gers.Schmidhuber.Cummins.2000`, các hệ động lực tuyến tính của lý thuyết điều khiển :cite:`Kalman.1960` được đưa vào học sâu dưới dạng những tầng khả huấn luyện :cite:`Gu.Dao.Ermon.ea.2020,Gu.Goel.Re.2022`, và cơ chế chú ý lược bỏ hàm softmax :cite:`Katharopoulos.Vyas.Pappas.ea.2020`. Cả ba gặp nhau ở những tầng hồi tiếp vừa huấn luyện song song được vừa tính một dạng chú ý tuyến tính. Mọi tầng hồi tiếp trong chương này đều gồm một trạng thái, một *phép cập nhật* để tích hợp từng token mới và một *phép đọc ra* để tính đầu ra. Các kỹ sư điều khiển gọi một hệ thống như vậy là *mô hình không gian trạng thái* (state space model); nhan đề của chương sử dụng tên gọi này theo nghĩa rộng đó, còn :numref:`sec_ssm` sử dụng nó theo nghĩa hẹp của một hệ tuyến tính trong thời gian liên tục.

<!--en:f74c7bba-->
Chúng ta khởi đầu bằng các cổng giúp mạng tự học cách chọn thông tin cần lưu giữ, cùng kiến trúc bộ mã hóa–giải mã năm 2014 nơi vector trạng thái đơn lẻ tạo ra một nút thắt cổ chai có thể đo lường trực tiếp. Ba cải tiến tiếp theo giúp trạng thái vừa tính nhanh vừa có tính chọn lọc: phép cập nhật tuyến tính có thể tính song song trên mọi vị trí và đo tốc độ đối chiếu trực tiếp với chú ý (:numref:`subsec_linear-recurrence-cost`); các tốc độ suy giảm đa thang thời gian được rời rạc hóa từ thời gian liên tục; và các cỡ bước phụ thuộc đầu vào cho phép từng token tự quyết định mức độ ghi thêm và xóa bớt. Mở rộng trạng thái từ một vector thành một ma trận sẽ biến nó thành bộ nhớ liên kết lưu các cặp khóa–giá trị mà ta có thể tính toán dung lượng và mài sắc quy tắc ghi bằng quy tắc delta. Cuối cùng, việc xen kẽ một vài tầng chú ý đầy đủ giúp khôi phục khả năng truy hồi chính xác mà không trạng thái cố định nào có được, tạo nên mô thức kiến trúc lai được nhiều mô hình ngôn ngữ thương mại áp dụng :cite:`Lieber.Lenz.Bata.ea.2024,Qwen.Team.2025`.

<!--en:dfa95979-->
Trong lần đọc đầu tiên, bạn có thể tạm gác lại :numref:`sec_seq2seq`, phép suy dẫn thời gian liên tục trong :numref:`sec_ssm` cũng như các thuật toán tính theo khối của :numref:`sec_matrix-state` và :numref:`sec_deltanet`. Những tác vụ tổng hợp nhỏ, mỗi tác vụ được thiết kế để cô lập một năng lực ghi nhớ riêng biệt, sẽ kiểm nghiệm từng cơ chế, còn bộ chuẩn đánh giá văn bản mức byte của :numref:`sec_gpt` kiểm tra hiệu năng thực tế của từng bộ trộn trên ngôn ngữ tự nhiên.

<!--en:23491531-->
Mô hình không gian trạng thái và các kiến trúc hồi tiếp hiện đại<br>**truy hồi có cổng · quét kết hợp song song · SSM có cấu trúc và có chọn lọc · bộ nhớ ma trận · quy tắc delta · kiến trúc lai**

<!--en:6c404a39-->
::: {.slide title="Bài toán nan giải với ngữ cảnh dài: bộ nhớ đệm KV so với trạng thái cố định"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:083abb07-->
- **Chú ý nhân quả (bộ nhớ đệm KV bậc $O(T)$):** Lưu 4 KB/token ($8$ đầu KV $\times 128$ ở fp16), phình lên tới **$512\text{ MB}$/tầng** tại $T = 128\text{K}$ kèm chi phí tính điểm chú ý bậc $O(T^2 d)$ FLOP.

<!--en:c82e955b-->
- **Trạng thái hồi tiếp (bộ nhớ bậc $O(1)$):** Nén lịch sử vào trạng thái cố định **$2\text{ MB}$** (Mamba-2 ở $d=4{,}096$), giao cắt với bộ nhớ đệm KV ngay tại ngưỡng $T = 512$ token.

<!--en:89f54574-->
- **Câu hỏi trung tâm:** Liệu một trạng thái bậc $O(1)$ có thể huấn luyện song song trên GPU và bắt kịp năng lực truy hồi của Transformer hay không?

<!--en:3e921c00-->
::: {.slide title="Hai rào cản khi hiện đại hóa các mạng hồi tiếp"}

<!--en:c93f079a-->
[Các thách thức cốt lõi]{.kicker}

<!--en:7a0f3109-->
- **Rào cản 1 – độ sâu tuần tự bậc $O(T)$:** Hàm phi tuyến $\tanh(\mathbf{W}_{\textrm{hh}}\mathbf{h}_{t-1})$ chặn khả năng song song hóa trên GPU; các phép chuyển tiếp affine (§{sec_linear-recurrence}–§{num:sec_mamba}) chạy chỉ trong $O(\log_2 T)$ vòng quét song song.

<!--en:d6715935-->
- **Rào cản 2 – suy giảm trên vector cố định:** Trạng thái 1D $\mathbf{h}_t \in \mathbb{R}^d$ làm nhòe các dữ kiện; bước thời gian đa thang $\Delta_t$, trạng thái ma trận $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ và quy tắc delta (§{sec_ssm}–§{num:sec_deltanet}) bổ sung cơ chế đánh địa chỉ khóa–giá trị.

<!--en:3508a84f-->
- **Góc nhìn không gian trạng thái thống nhất:** Mọi bộ trộn đều gồm một **trạng thái**, một **cập nhật ghi** và một **phép đọc ra**.

<!--en:ae20dcc7-->
::: {.slide title="Tiến trình phát triển kiến trúc xuyên suốt §{num:chap_modern_rnn}"}

<!--en:99e0030a-->
[Lộ trình chương]{.kicker}

<!--en:11633585-->
- **Từ cơ chế cổng đến phép quét tuyến tính (§{sec_lstm}–§{num:sec_mamba}):** Đi từ các cổng tuần tự LSTM/GRU và nút thắt cổ chai Seq2Seq tới phép quét song song `minGRU`, `S4D` đa thang thời gian và `Mamba` có chọn lọc.

<!--en:2157051e-->
- **Từ vector đến bộ nhớ ma trận (§{sec_matrix-state}–§{num:sec_deltanet}):** Mở rộng trạng thái thành ma trận khóa–giá trị tích ngoài (`GLA`) được mài sắc nhờ hiệu chỉnh sai số đọc-trước-khi-ghi trực tuyến (`GatedDeltaNet`).

<!--en:be69c8fa-->
- **Kiến trúc lai chú ý thưa (§{sec_hybrids}):** Xen kẽ 1 tầng chú ý đầy đủ sau mỗi 3 tầng hồi tiếp để phá vỡ trần chồng lấp Welch.

<!--en:08af958d-->
::: {.slide title="Các bài kiểm tra áp lực tổng hợp và chuẩn đánh giá ngôn ngữ"}

<!--en:48261854-->
[Phương pháp luận thực nghiệm]{.kicker}

<!--en:37e19683-->
- **Năm phép thăm dò năng lực có mục tiêu:** Truy hồi có trễ (tầm xa chu kỳ bán rã), đảo ngược chuỗi (dung lượng bit/số thực), sao chép có chọn lọc ($\Delta_t$ phụ thuộc token), truy hồi liên kết (giới hạn hạng Welch) và gắn kết lại khóa (xóa bằng quy tắc delta).

<!--en:d775306c-->
- **Chuẩn đánh giá ngôn ngữ thống nhất (`SeqLM`):** Mọi bộ trộn chuỗi đều được đánh giá bên trong đúng cùng một chồng phần dư tiền chuẩn hóa 4 khối trên dữ liệu WikiText-103 mức byte.

<!--en:5d26d31c-->
::: {.slide title="Hướng dẫn theo dõi §{num:chap_modern_rnn}"}

<!--en:123f19cf-->
[Hướng dẫn học tập]{.kicker}

<!--en:778f6c8d-->
- **Trục kiến trúc cốt lõi:** Đi theo **§{sec_lstm} (Cổng)** $\to$ **§{sec_linear-recurrence} (Truy hồi tuyến tính và quét song song)** $\to$ **§{sec_mamba} (SSM chọn lọc / Mamba)** $\to$ **§{sec_matrix-state}–§{num:sec_deltanet} (Bộ nhớ ma trận và DeltaNet)** $\to$ **§{sec_hybrids} (Kiến trúc lai)**.

<!--en:09476881-->
- **Nền tảng lịch sử và lý thuyết thông tin (§{sec_seq2seq}):** Nhìn lại mô hình bộ mã hóa–giải mã năm 2014 cùng các độ đo dịch máy (`chrF`, `BLEU`) để đo tốc độ bão hòa nhanh chóng của một vector trạng thái đơn lẻ khi độ dài đầu vào tăng lên.

<!--en:303c4c1a-->
- **Các suy dẫn toán học có thể tạm hoãn ở lần đọc đầu:** Phép rời rạc hóa giữ bậc không từ thời gian liên tục trong **§{sec_ssm}** và các thuật toán theo khối nửa tách được trong **§{sec_matrix-state}–§{num:sec_deltanet}**.

<!--en:8560637e-->
- **So sánh mã nguồn có đối chứng:** Mọi bộ trộn đều cắm vào cùng khung xương sống phần dư tiền chuẩn hóa `SeqLM` với khởi tạo LeCun để mọi khác biệt chỉ phản ánh bản thân bộ trộn chuỗi.

<!--en:8f6fc707-->
**Tiếp theo (§{sec_lstm} Mạng hồi tiếp có cổng):** Cách các cổng sigmoid tạo ra đường suy giảm theo từng phần tử học được, và vì sao khởi tạo hệ số điều chỉnh của cổng quyết định liệu quá trình huấn luyện có khám phá được bộ nhớ tầm xa hay không.
