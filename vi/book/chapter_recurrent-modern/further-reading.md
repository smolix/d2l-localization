<!--en:7902ddfd-->
# Đọc thêm

<!--en:73a3f808-->
Xuyên suốt chương này, bạn đã xây dựng các tầng hồi tiếp mà những mô hình ngữ cảnh dài hiện đại ghép cặp cùng cơ chế chú ý, lần ngược nguồn gốc của chúng về mạng LSTM và đo lường ngưỡng mà tại đó một trạng thái kích thước cố định chạm trần dung lượng. Phần lớn các công trình trong mảng này mới ra đời chưa đầy năm năm và không phải hướng nào cũng sẽ trụ lại lâu dài. Mục này điểm qua những hướng mở rộng và các câu hỏi mở mà chương chưa đề cập tới, kèm theo các bản lập trình tham chiếu và tài liệu hướng dẫn.

<!--en:612fedb7-->
## Kết hợp truy hồi và chú ý

<!--en:1ef2b51a-->
### Mô hình lai trong thực tế

<!--en:aa35300a-->
Phần bài tập của :numref:`sec_hybrids` đã đặt câu hỏi một mô hình lai cần bao nhiêu tầng chú ý và nên đặt chúng ở đâu trong chồng tầng; câu hỏi thứ ba là liệu chú ý cửa sổ trượt có thể thay thế hoàn toàn chú ý toàn cục hay không. Phép so sánh đối xứng ở quy mô 8B tham số của :citet:`Waleffe.Byeon.Riach.ea.2024` pha trộn 24 tầng Mamba-2 với 4 tầng chú ý (chiếm khoảng 8% tổng số tầng nếu tính cả MLP), đặt một tầng Mamba-2 ở đầu cùng để không cần embedding vị trí và bố trí các tầng chú ý cách đều nhau. Ở tỷ lệ đó, mô hình lai bắt kịp hoặc vượt Transformer trên cả mười hai bộ chuẩn đánh giá thông dụng, trong khi các mô hình Mamba thuần túy bị tụt lại trên MMLU năm mẫu và tác vụ tra cứu danh bạ điện thoại.

<!--en:4989e43e-->
Các mô hình triển khai thực tế có tỷ lệ pha trộn khác nhau: Qwen3-Next :cite:`Qwen.Team.2025` và Kimi Linear :cite:`Kimi.Team.2025b` dùng cứ bốn tầng thì có một tầng chú ý xen quanh các tầng truy hồi quy tắc delta (:numref:`sec_deltanet`), Jamba :cite:`Lieber.Lenz.Bata.ea.2024,Jamba.Team.2024` dùng tỷ lệ một trên tám, còn Nemotron-H :cite:`NVIDIA.2025` giữ lại các tầng Mamba-2. Griffin :cite:`De.Smith.Fernando.ea.2024` bỏ hẳn chú ý toàn cục, xen kẽ hai tầng truy hồi đường chéo có cổng với một tầng chú ý cửa sổ trượt (:numref:`sec_windowed-linear-attention`); vì mỗi cửa sổ chỉ giữ $w$ token gần nhất, khả năng tra cứu chính xác suy giảm ngay khi ngữ cảnh vượt quá độ rộng cửa sổ.

<!--en:7c7b05c9-->
### Chưng cất từ Transformer

<!--en:0d2fecc1-->
Thay vì tiền huấn luyện một mô hình hồi tiếp hoặc mô hình lai từ đầu, ta có thể chuyển đổi một mô hình Transformer đã tiền huấn luyện bằng cách khởi tạo các tầng trạng thái ma trận trực tiếp từ những phép chiếu chú ý của nó (:numref:`sec_matrix-state`) rồi thực hiện chưng cất tri thức. :citet:`Wang.Paliotta.May.ea.2024` giữ lại một tập con các tầng chú ý để tạo thành mô hình lai, trong khi :citet:`Bick.Li.Xing.ea.2024` căn chỉnh lũy tiến các bản đồ chú ý, trạng thái ẩn và đầu ra cuối cùng chỉ bằng 3B–5B token, tức chưa đầy 1% ngân sách tiền huấn luyện ban đầu.

<!--en:c931a33c-->
### Khoảng giữa trạng thái cố định và bộ nhớ đệm đầy đủ

<!--en:b73440ae-->
Hai thiết kế nội suy giữa trạng thái kích thước cố định và bộ nhớ đệm KV đầy đủ. Based :cite:`Arora.Eyuboglu.Zhang.ea.2024` kết hợp xấp xỉ Taylor bậc hai cho $\exp(\mathbf{q}^\top\mathbf{k})$ với chú ý cửa sổ trượt chính xác, đánh đổi trực tiếp kích thước trạng thái lấy năng lực truy hồi. Chú ý log-tuyến tính :cite:`Guo.Yang.Goel.ea.2025` duy trì một trạng thái ma trận cho mỗi khối lịch sử nhị phân (nhân đôi độ dài khi lùi xa dần về quá khứ), nhờ đó bộ nhớ chỉ tăng theo bậc $O(\log T)$ và áp dụng trực tiếp được cho cả Mamba-2 lẫn Gated DeltaNet.

<!--en:7cbafdb7-->
## Ghi vào bộ nhớ ma trận

<!--en:94200efd-->
### Năng lực biểu diễn của các mô hình trạng thái cố định

<!--en:2546ce6c-->
Một số tác vụ tuần tự vẫn nằm ngoài tầm với của các hệ thức truy hồi tuyến tính chéo hoặc bất biến theo thời gian, bất kể kích thước trạng thái lớn đến đâu. Hãy xét bài toán theo dõi một quả bóng nằm dưới năm chiếc cốc qua một chuỗi các lần tráo đổi, tức hợp thành các phép hoán vị trong nhóm đối xứng $S_5$. :citet:`Merrill.Petty.Sabharwal.2024` chứng minh rằng các mô hình không gian trạng thái có phép chuyển tiếp chéo hoặc cố định (bao gồm S4 và Mamba), giống như Transformer, chỉ tính được các hàm thuộc lớp mạch ngưỡng có độ sâu hằng số $\mathsf{TC}^0$. Việc hợp thành các hoán vị trên năm phần tử trở lên là bài toán đầy đủ cho lớp $\mathsf{NC}^1$ (các mạch có độ sâu logarit) và do đó nằm ngoài $\mathsf{TC}^0$ trừ phi $\mathsf{TC}^0 = \mathsf{NC}^1$. (Với ba hoặc bốn chiếc cốc, nhóm đối xứng là nhóm giải được nên vẫn nằm trong $\mathsf{TC}^0$.)

<!--en:f8e23517-->
Vì phép chuyển tiếp $\mathbf{I} - \beta_t \mathbf{k}_t\mathbf{k}_t^\top$ của quy tắc delta phụ thuộc đầu vào và không chéo, rào cản $\mathsf{TC}^0$ không loại trừ nó. Tuy nhiên, :citet:`Grazzi.Siems.Franke.ea.2025` chỉ ra rằng với độ chính xác hữu hạn, bất kỳ hệ thức truy hồi tuyến tính nào có các trị riêng chuyển tiếp nằm chặt trong đoạn $[0, 1]$ đều không thể tính được tính chẵn lẻ, và vì thế không thể theo dõi các phép tráo đổi ở độ dài tùy ý. `GatedDeltaNet` tiêu chuẩn dùng $\beta_t \in (0, 1)$ từ hàm sigmoid nên chịu đúng ràng buộc này. Cho phép $\beta_t \in (0, 2)$ giúp ma trận chuyển tiếp đạt tới các trị riêng âm: tại $\beta_t = 2$ với khóa $(\mathbf{e}_i - \mathbf{e}_j)/\sqrt{2}$, ma trận $\mathbf{I} - 2\mathbf{k}_t\mathbf{k}_t^\top$ là một phép phản xạ hoán đổi hai tọa độ $i$ và $j$. :numref:`subsec_dn-state-tracking` đã huấn luyện biến thể này trên bài toán chẵn lẻ.

<!--en:3f6b1545-->
### Quy tắc delta tổng quát hóa, cổng hàm mũ và bộ nhớ bằng mạng nơ-ron

<!--en:c04474bb-->
- **Quy tắc delta tổng quát hóa.** RWKV-7 :cite:`Peng.Zhang.Goldstein.ea.2025` gỡ bỏ sự ràng buộc trong phép chiếu hạng một của quy tắc delta bằng cách cho mỗi tọa độ suy giảm theo tốc độ riêng, xóa dọc theo một vector khóa và ghi dọc theo một vector khóa khác, tạo ra phép chuyển tiếp bất đối xứng có khả năng nhận dạng mọi ngôn ngữ chính quy. DeltaProduct :cite:`Siems.Carstensen.Zela.ea.2025` hợp thành nhiều phép phản xạ $\prod_i (\mathbf{I} - \beta_i\mathbf{k}_i\mathbf{k}_i^\top)$ trên mỗi token để một bước đơn lẻ có thể biểu diễn các phép hoán vị hạng cao hơn.

<!--en:bb0b5dc5-->
- **Cổng hàm mũ.** Một cổng đầu vào dùng hàm sigmoid chặn trên trọng số ghi của mọi token đơn lẻ ở mức $1$. Kiến trúc mLSTM thuộc họ xLSTM :cite:`Beck.Poppel.Spanring.ea.2024,Beck.Poppel.Lippe.ea.2025` sử dụng các cổng đầu vào hàm mũ đi kèm một trạng thái chuẩn hóa tích lũy và kỹ thuật ổn định log-max trực tuyến của :numref:`sec_attention-at-scale`.

<!--en:2ccd6ad0-->
- **Bộ nhớ bằng mạng nơ-ron.** TTT :cite:`Sun.Li.Dalal.ea.2024` và Titans :cite:`Behrouz.Zhong.Mirrokni.2025` tổng quát hóa góc nhìn hạ gradient trực tuyến của :numref:`sec_deltanet` bằng cách thay ma trận $\mathbf{S}_t$ bằng một tầng tuyến tính hoặc một MLP nhỏ được cập nhật qua các bước gradient theo từng token (kèm động lượng và suy giảm trọng số trong Titans). Liệu các trọng số nhanh phi tuyến có truy hồi được nhiều liên kết hơn trên mỗi byte trạng thái so với một ma trận có cùng số lượng tham số hay không vẫn là một câu hỏi mở.

<!--en:4a2e0640-->
## Mô hình không gian trạng thái và tích chập dài

<!--en:39f0ce63-->
### Bộ nhớ bằng phép chiếu đa thức

<!--en:7f7109f7-->
:numref:`sec_ssm` đã khởi tạo các tốc độ của S4D theo công thức $\lambda_n = -n$. Lựa chọn đó bắt nguồn từ HiPPO :cite:`Gu.Dao.Ermon.ea.2020`, phương pháp duy trì các hệ số của xấp xỉ đa thức trực giao bậc $(N-1)$ tốt nhất cho lịch sử đầu vào $x(s)$ ($s \le t$). Các hệ số đó thỏa mãn một ODE tuyến tính với ma trận HiPPO tam giác dưới cố định $\mathbf{A}$. S4 :cite:`Gu.Goel.Re.2022` biến hệ thống thành bất biến theo thời gian (tương ứng với các đa thức Legendre trên lịch sử bị co giãn theo hàm mũ :cite:`Gu.Johnson.Timalsina.ea.2023`) và phân rã $\mathbf{A}$ thành tổng của một ma trận chuẩn tắc với một số hạng hiệu chỉnh hạng thấp nhằm tính nhanh hạt nhân. S4D :cite:`Gu.Gupta.Goel.Re.2022` chỉ ra rằng việc chỉ giữ lại các phần tử trên đường chéo (các trị riêng phức hoặc đường chéo thực $-1, \ldots, -N$) vẫn khôi phục được gần như trọn vẹn hiệu năng với bộ máy đơn giản hơn rất nhiều. S5 :cite:`Smith.Warrington.Linderman.2023` thay thế các mô hình SSM vô hướng trên từng kênh bằng một mô hình SSM đường chéo đa đầu vào, đa đầu ra duy nhất được tính bằng phép quét song song (:numref:`subsec_parallel-scans`), và luận án tiến sĩ của Gu :cite:`Gu.2023` tổng hợp toàn bộ hướng nghiên cứu này.

<!--en:b85a1f39-->
### Thế hệ kế nhiệm Mamba, truy hồi tuyến tính trực tiếp và tích chập dài

<!--en:663c5fb6-->
- **Mamba-2 và Mamba-3.** Mamba-2 :cite:`Dao.Gu.2024` dùng chung một hệ số suy giảm vô hướng trên mỗi đầu để đưa quá trình huấn luyện về dạng nhân ma trận theo khối của :numref:`sec_matrix-state`. Mamba-3 :cite:`Lahoti.Li.Chen.ea.2026` đưa vào phép rời rạc hóa hình thang, trạng thái phức để theo dõi phép quay và cập nhật đa đầu vào giúp nâng cao cường độ số học trong quá trình giải mã tự hồi quy.

<!--en:41f26e23-->
- **Nút hồi tiếp tuyến tính (LRU).** :citet:`Orvieto.Smith.Gu.ea.2023` tham số hóa trực tiếp một hệ thức truy hồi chéo rời rạc bằng các trị riêng phức nằm bên trong đĩa đơn vị kèm hệ số chuẩn hóa đầu vào $\sqrt{1 - |\lambda|^2}$, đạt hiệu năng ngang ngửa các mô hình SSM thời gian liên tục trên bộ chuẩn Long Range Arena và tạo tiền đề cho đơn vị RG-LRU giá trị thực dùng trong Griffin.

<!--en:f884f3ad-->
- **Tích chập dài.** H3 :cite:`Fu.Dao.Saab.ea.2023` nối chuỗi một SSM dịch chuyển với một SSM liên kết nhân tính, còn Hyena :cite:`Poli.Massaroli.Nguyen.ea.2023` thay thế hoàn toàn hạt nhân SSM bằng một bộ lọc toàn chiều dài được tham số hóa ngầm và tính trong thời gian $O(T \log T)$ qua biến đổi FFT. Vì các phép tích chập dài tổng quát không có trạng thái hồi tiếp gọn nhẹ để giải mã với chi phí $O(1)$, các mô hình ngôn ngữ phần lớn nghiêng về SSM dạng hồi tiếp, trong khi tích chập dài vẫn rất phổ biến trong tin sinh học hệ gen.

<!--en:0a293908-->
## Vượt ra ngoài ngôn ngữ

<!--en:93ad1fb9-->
Bên ngoài bài toán mô hình hóa ngôn ngữ, các phép quét hai chiều trên mảnh ảnh là nền tảng cho Vision Mamba :cite:`Zhu.Liao.Zhang.ea.2024` và VMamba :cite:`Liu.Tian.Zhao.ea.2024`; các chồng S4 đa tỷ lệ mô hình hóa dạng sóng âm thanh thô trong SaShiMi :cite:`Goel.Gu.Donahue.ea.2022`; còn các ngữ cảnh hệ gen dài hàng triệu nucleotide được mô hình hóa bằng tích chập dài trong HyenaDNA :cite:`Nguyen.Poli.Faizi.ea.2023` hoặc bằng các tầng Mamba hai chiều đẳng biến bù đảo ngược trong Caduceus :cite:`Schiff.Kao.Gokaslan.ea.2024`.

<!--en:30616fcb-->
## Bản lập trình tham chiếu và tài liệu hướng dẫn

<!--en:471ed40c-->
- **Bản lập trình:** [The Annotated S4](https://srush.github.io/annotated-s4/) (Rush và Karamcheti, 2022) xây dựng mô hình S4 đầy đủ từng dòng mã một; [state-spaces/mamba](https://github.com/state-spaces/mamba) (Gu và Dao) cung cấp bản lập trình tham chiếu cho Mamba và `ssd_minimal` của Mamba-2, trong khi [mamba-minimal](https://github.com/johnma2006/mamba-minimal) mang lại bản Mamba bằng PyTorch gói gọn trong một tệp duy nhất (:numref:`sec_mamba`); [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) cung cấp các hạt nhân Triton cho GLA, DeltaNet và Gated DeltaNet (:numref:`sec_matrix-state` và :numref:`sec_deltanet`); [Gated DeltaNet for Linear Attention](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/08_deltanet) (Raschka, 2025) cung cấp bài hướng dẫn lập trình từ đầu về các mô hình lai Gated DeltaNet; và [zoology](https://github.com/HazyResearch/zoology) cung cấp bộ bài toán truy hồi liên kết tổng hợp được dùng trong :numref:`sec_matrix-state` và :numref:`sec_hybrids`.

<!--en:46cc938d-->
- **Bài giảng giải và tổng quan:** [On the Tradeoffs of SSMs and Transformers](https://goombalab.github.io/blog/2025/tradeoffs/) cùng [State Space Duality (Mamba-2), parts I–IV](https://goombalab.github.io/blog/2024/mamba2-part1-model/) (Gu và Dao, 2024–2025); [A Visual Guide to Mamba and State Space Models](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mamba-and-state) (Grootendorst, 2024); [DeltaNet Explained, parts I–III](https://sustcsonglin.github.io/blog/2024/deltanet-1/) (Yang, 2024); và [Test-Time Regression](https://arxiv.org/abs/2501.12352) (Wang, Shi và Fox, 2025) trình bày góc nhìn hồi quy thống nhất về bộ nhớ ở cuối :numref:`sec_deltanet`.

<!--en:3ed01eb7-->
[Thảo luận](https://d2l.discourse.group/t/36786)
