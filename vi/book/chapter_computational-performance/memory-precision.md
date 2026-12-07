<!--en:9804346c-->
# Bộ nhớ và độ chính xác

<!--en:1b1b676a-->
Các mục trước đã hỏi một bước huấn luyện chạy nhanh đến đâu; còn một bước không vừa bộ nhớ GPU thì thậm chí không thể chạy. Mô hình GPT 1 tỷ tham số của chúng ta khi huấn luyện bằng Adam ở fp32 phải lưu bốn giá trị fp32 cho mỗi tham số (trọng số, gradient của nó và hai ước lượng mômen của Adam), tiêu tốn $16N \approx 15.1$ GiB trên card RTX 4090 dung lượng 24 GiB trước khi đọc bất kỳ token nào. Khoảng 9 GiB còn lại phải chứa các *kích hoạt* được lượt truyền xuôi lưu lại cho lan truyền ngược, vốn tốn vài megabyte mỗi token. Hệ quả là chỉ hai hoặc ba chuỗi dài 1024 token vừa bộ nhớ card, trong khi các mô hình ngôn ngữ lớn được huấn luyện trên những batch toàn cục từ nửa triệu đến vài triệu token :cite:`brown2020language`.

<!--en:08d5b1b3-->
Bộ nhớ của một bước huấn luyện gồm số hạng tham số cố định tỷ lệ với $N$ và số hạng kích hoạt tỷ lệ với số lượng token $n$. Trong mục này, chúng ta đếm cả hai thành phần cho mô hình GPT, kiểm chứng phép đếm với mức bộ nhớ đỉnh đo được, rồi khảo sát ba kỹ thuật tác động lên số hạng kích hoạt hoặc kích thước micro-batch: *độ chính xác hỗn hợp* (tính toán ở 16 bit), *lưu checkpoint kích hoạt* (tính lại kích hoạt trong lượt truyền ngược thay vì lưu trữ) và *tích lũy gradient* (chia một batch toàn cục lớn thành các micro-batch tuần tự). Không kỹ thuật nào trong ba kỹ thuật này thu nhỏ được $16N$ byte trạng thái tham số; chia nhỏ trạng thái đó qua nhiều GPU là chủ đề của :numref:`sec_sharding`.

<!--en:4706dd73-->
## Bộ nhớ của một bước huấn luyện

<!--en:85e21b5b-->
### Bộ nhớ trên mỗi tham số

<!--en:0858951e-->
Bộ nhớ tham số phụ thuộc vào bộ tối ưu: SGD thuần túy ở fp32 lưu trọng số và gradient (8 byte/tham số), SGD có động lượng cộng thêm vận tốc (12 byte), còn Adam lưu hai ước lượng mômen (**16 byte/tham số**, :numref:`subsec_memory_during_training`). Huấn luyện độ chính xác hỗn hợp giữ cả bốn đại lượng ở fp32 và giữ thêm một bản sao trọng số 16-bit trong suốt bước tính (**18 byte/tham số**).

<!--en:b0871f33-->
Mô hình tham chiếu của ta là `d2l.GPT` (:numref:`sec_gpt`) với độ rộng $d = 2048$, 16 đầu chú ý, $L = 18$ khối SwiGLU chuẩn hóa trước, từ vựng $V = 50{,}257$ và embedding vị trí học được. Mỗi khối chứa khoảng $12d^2 \approx 50$M tham số (khoảng 0.9B qua 18 khối, cộng khoảng 0.1B ở tầng embedding token gắn chung). Kiểm tra mô hình trên thiết bị meta chỉ lưu kích thước sẽ xác nhận $N$ mà không cần cấp phát 4 GB trọng số (:numref:`subsec_count_without_alloc`):

<!--en:f27a828b-->
### Bộ nhớ trên mỗi token

<!--en:aa99f4a4-->
Trong lượt truyền xuôi, các tầng lưu lại kích hoạt trung gian cần cho lượt truyền ngược; sang lượt truyền ngược, các kích hoạt này được giải phóng dần theo từng tầng khi gradient tham số được sinh ra (:numref:`fig_memory_anatomy`). Vì vậy, bộ nhớ đạt đỉnh ngay khi bắt đầu lượt truyền ngược.

<!--en:eb40a02d-->
![Bộ nhớ của một bước huấn luyện với Adam, tính theo đơn vị $4N$ byte. Trọng số ($4N$) và các ước lượng mômen của Adam ($8N$) tồn tại xuyên suốt bước tính. Kích hoạt tích lũy trong lượt truyền xuôi và được giải phóng trong lượt truyền ngược, đồng thời gradient ($4N$) xuất hiện. Bộ nhớ đạt đỉnh ngay đầu lượt truyền ngược.](../img/mdl-perf-memory-anatomy.svg)

<!--en:88d1591a-->
Ba quy tắc quyết định những gì một khối Transformer phải lưu cho lan truyền ngược:

<!--en:106d41ae-->
1. Một tầng tuyến tính $\mathbf{y} = \mathbf{W}\mathbf{x}$ lưu đầu vào $\mathbf{x}$ của nó (vì $\nabla_{\mathbf{W}} = (\nabla_{\mathbf{y}})\mathbf{x}^\top$).

<!--en:ef0dbfb3-->
2. Một phép phi tuyến theo từng phần tử $f$ lưu đầu vào hoặc đầu ra của nó.

<!--en:fd2cd25b-->
3. Một phép nhân theo từng phần tử $\mathbf{p} \odot \mathbf{q}$ lưu cả hai thừa số.

<!--en:1a34f87a-->
Đếm theo từng token tính bằng đơn vị độ rộng $d = 2048$:

<!--en:6a22f190-->
* **Tầng con chú ý:** RMSNorm trước chú ý lưu đầu vào của nó ($d$); phép chiếu QKV lưu đầu ra đã chuẩn hóa ($d$); phép chú ý nhân quả hợp nhất lưu $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ ($3d$) cùng đầu ra của nó ($d$, cộng thêm duy nhất một hệ số chuẩn hóa log vô hướng trên mỗi đầu và mỗi token thay vì ma trận điểm số cỡ $T \times T$); phép chiếu đầu ra lưu đầu ra chú ý ($0$ nếu dùng chung vùng nhớ, hoặc $d$ nếu sao chép khi gộp các đầu). Tổng cộng: $6d\text{--}7d$.

<!--en:618cc827-->
* **Tầng con FFN SwiGLU:** RMSNorm trước FFN lưu đầu vào của nó ($d$); phép chiếu cổng và phép chiếu nâng dùng chung đầu ra đã chuẩn hóa ($d$); biểu thức $\textrm{SiLU}(\mathbf{g})
  \odot \mathbf{u}$ cùng phép chiếu hạ lưu cổng $\mathbf{g}$, cổng đã kích hoạt $\textrm{SiLU}(\mathbf{g})$, phép chiếu nâng $\mathbf{u}$ và tích của chúng – bốn vector có độ rộng $\tfrac{8}{3}d \approx 10.7d$. Tổng cộng: khoảng $12.7d$.

<!--en:0a944e88-->
Tổng hợp lại, một khối hợp nhất lưu $18.7d\text{--}19.7d \approx \mathbf{20d}$ giá trị trên mỗi token (**160 KiB** ở fp32 với $d = 2048$; so sánh với mức $16d$ của khối GPT-3 không có cổng trong :citet:`Korthikanti.Casper.Lym.ea.2022`). Vì phép chú ý hợp nhất tính lại ma trận trọng số cỡ $T \times T$ ngay trên chip trong lượt truyền ngược nên không có thành phần nào trong phép đếm này tăng theo độ dài chuỗi $T$. Cuối cùng, hàm mất mát entropy chéo lưu $V = 50{,}257$ log-xác suất fp32 mỗi token (**196 KiB**), nhiều hơn cả một khối Transformer hoàn chỉnh.

<!--en:8e38d508-->
Để kiểm chứng thực nghiệm phép đếm này, trước hết ta định nghĩa `saved_bytes` nhằm tính tổng số byte tensor được giữ lại cho lượt truyền ngược của `gpt_loss`:

<!--en:af24509a-->
Bằng cách tính `saved_bytes` trên mô hình GPT 1 khối và 2 khối qua các kích thước batch $b \in \{1, 2\}$, hàm `bytes_per_token` tách riêng bộ nhớ kích hoạt biên trên mỗi token của một khối Transformer (`block`) khỏi phần của tầng embedding, đầu ra và hàm mất mát (`head`):

<!--en:411b2c65-->
Vì `scaled_dot_product_attention`, RMSNorm và SiLU chạy dưới dạng các kernel hợp nhất đơn lẻ, PyTorch lưu đúng mức tối thiểu lý thuyết: $18.7d$ giá trị (149 KiB) mỗi khối và 212 KiB cho tầng embedding, phép chiếu đầu ra và hàm mất mát.

<!--en:be07bff6-->
Trước khi XLA biên dịch, `jax.vjp` ghi nhận $29.0d$ giá trị (232 KiB) mỗi khối vì `nnx.RMSNorm` và `jax.nn.silu` được viết dưới dạng biểu thức tổ hợp theo từng phần tử mà các mảng trung gian vẫn nằm trong phần dư VJP thô. Chương trình sau biên dịch có giữ lại toàn bộ chúng hay không là câu hỏi dành cho kế hoạch bộ nhớ của XLA, mà ta sẽ đọc ngay dưới đây.

<!--en:0b255017-->
### Ngân sách bộ nhớ

<!--en:7a2b720e-->
Kết hợp trạng thái tham số ($16N$ byte khi gradient được giữ lại qua các micro-batch) với $a$ byte mỗi token mỗi khối và $a_\textrm{out}$ byte mỗi token cho embedding, đầu ra cùng hàm mất mát, ta thu được ngân sách bộ nhớ một bước cho $n$ token:

<!--en:a6e49bce-->
Với mô hình GPT 18 khối trên card 24 GiB ($16N = 15.1$ GiB, còn 8.9 GiB cho kích hoạt), phép đếm thô dự đoán:

<!--en:da210c66-->
$La + a_\textrm{out} \approx 2.8$ MiB/token (khoảng 3200 token, hay 3 chuỗi dài 1024).

<!--en:0ce8986b-->
$La + a_\textrm{out} \approx 4.3$ MiB/token (khoảng 2100 token, hay 2 chuỗi dài 1024).

<!--en:61553658-->
### Bộ nhớ đỉnh đo được

<!--en:fe8cd518-->
Để thấy lượt truyền ngược cấp phát tạm thời thêm gì bên trên các kích hoạt đã lưu, ta đo bộ nhớ đỉnh vượt trên phần trọng số của phiên bản GPT 2 khối từ 1024 đến 8192 token.

<!--en:bc769094-->
Ở kích thước nhỏ, chi phí cố định vẫn còn lộ rõ. Khi chi phí này trở nên không đáng kể, mức đỉnh tăng tỷ lệ thuận với số lượng token, và mức tăng trên mỗi token chính là con số dùng để đối chiếu với phép đếm của ta.

<!--en:ba423f7c-->
Mức đỉnh đo được tăng khoảng 905 KiB mỗi token, cao hơn 393 KiB so với 511 KiB mà ta đã đếm. Phần dôi ra này phát sinh ngay đầu lượt truyền ngược, khi toàn bộ kích hoạt truyền xuôi vẫn còn sống: lượt truyền ngược của hàm mất mát entropy chéo khởi tạo tường minh gradient theo log-xác suất và gradient theo logit – hai vùng nhớ tạm gồm $V = 50{,}257$ giá trị fp32 mỗi token ($8V \approx 393$ KiB/token vượt trên số đếm tensor đã lưu).

<!--en:6bbad403-->
Từ 4096 đến 8192 token, mức đỉnh theo kế hoạch của XLA tăng khoảng 690 KiB mỗi token, trùng khớp với 692 KiB của phép đếm VJP thô. Như vậy, chương trình biên dịch cần đúng lượng bộ nhớ mỗi token mà `jax.vjp` đã ghi nhận, không phát sinh phần dôi đo được nào tại hàm mất mát, nên phép đếm này có thể dùng trực tiếp làm ngân sách bộ nhớ.

<!--en:aa013246-->
Ta có thể trực quan hóa toàn bộ dòng thời gian cấp phát của một bước Adam trên 4096 token bằng API lịch sử bộ cấp phát của PyTorch:

<!--en:c11a5f45-->
Cộng dồn các biến thiên byte có dấu (`alloc` trừ `free_completed`) dọc theo `trace` và chia đoạn theo `forward_end` cùng `backward_end` sẽ vẽ ra quỹ đạo bộ nhớ đang sống qua ba pha của bước huấn luyện:

<!--en:9e9f3465-->
Vết bộ nhớ bắt đầu ở $12N$ (trọng số và hai mômen Adam), tăng tuyến tính qua các khối trong lượt truyền xuôi, vọt lên tại logit và đầu lượt truyền ngược, rồi hạ xuống theo từng bậc khi kích hoạt được giải phóng và gradient được cấp phát.

<!--en:79bbe576-->
## Độ chính xác hỗn hợp

<!--en:cd8e49be-->
Huấn luyện độ chính xác hỗn hợp (:numref:`sec_numerics`) giữ trọng số chính, gradient, mômen bộ tối ưu, các phép chuẩn hóa, luồng phần dư và hàm mất mát ở fp32, trong khi chạy các phép nhân ma trận cùng kích hoạt trung gian ở dấu phẩy động 16-bit (bf16 vốn chia sẻ dải số mũ 8-bit của fp32 nên không cần co giãn mất mát, hoặc fp16 kèm co giãn mất mát, :numref:`subsec_loss_scaling`).

<!--en:a4c55054-->
Vì hai đầu vào luồng phần dư đi vào các tầng chuẩn hóa của một khối vẫn giữ ở fp32 (4 byte) trong khi 18 trong số khoảng $20d$ giá trị lưu lại mỗi khối giảm xuống bf16 (2 byte), lượng kích hoạt lưu trữ của một khối co lại còn xấp xỉ $(2 \cdot 4 + 18 \cdot 2) / (20 \cdot 4) = 0.55$ kích thước ở fp32:

<!--en:1b9e8559-->
Mỗi khối giảm còn $0.58\text{--}0.60$ số byte kích hoạt fp32 của nó. Tuy nhiên, giữ thêm bản sao trọng số bf16 trong bước tính làm bộ nhớ tham số cố định tăng từ $16N = 15.1$ GiB lên $18N = 17.0$ GiB, chỉ để lại 7.0 GiB cho kích hoạt. Phần tiết kiệm kích hoạt và phần bản sao trọng số tăng thêm phần lớn triệt tiêu lẫn nhau, khiến sức chứa token tối đa trên card 24 GiB chỉ mở rộng thêm 15–27%.

<!--en:e4019812-->
Lợi ích chính của độ chính xác hỗn hợp bf16 nằm ở tốc độ chứ không phải sức chứa: trên RTX 4090, các Tensor Core bf16 chạy ở mức 165 TFLOP/s, gấp đôi mức 82.6 TFLOP/s của tf32 và fp32. Để tách bạch hiệu ứng của Tensor Core (tf32 so với fp32 vô hướng) khỏi hiệu ứng của toán hạng 16-bit (bf16 so với tf32), ta đo kiểm một bước SGD của mạng MLP ba tầng bị giới hạn bởi tính toán có độ rộng 8192 trên batch gồm 2048 mẫu ($1.1 \times 10^{12}$ FLOP/bước: sàn roofline là 13.3 ms ở 82.6 TFLOP/s và 6.7 ms ở 165 TFLOP/s, cộng khoảng 1.3 ms cho bước cập nhật SGD bị giới hạn bởi băng thông).

<!--en:e44d74d0-->
Tiếp theo, ta đếm chính xác số phép nhân-cộng tích lũy (`macs`) cùng tổng `flops` cho các phép nhân ma trận chiều xuôi và chiều ngược của MLP, đồng thời định nghĩa `report` để đo kiểm từng định dạng độ chính xác theo mili-giây và TFLOP/s:

<!--en:c8b05511-->
Bây giờ ta chạy `report` lần lượt trên `'fp32'` vô hướng thuần túy, `'tf32'` dùng Tensor Core và `'bf16'` độ chính xác hỗn hợp:

<!--en:6f1afe07-->
Định dạng fp32 thực trên các khối vô hướng đạt khoảng 60% mức đỉnh 82.6 TFLOP/s vì mỗi phép nhân-cộng và phép tính địa chỉ phải cạnh tranh khe phát lệnh; tf32 trên Tensor Core đạt khoảng 90% cùng mức đỉnh đó, cắt giảm một phần ba thời gian mỗi bước mà không đổi kiểu dữ liệu lưu trữ. Chuyển từ tf32 sang bf16 giúp tăng tốc bước tính thêm $1.5\text{--}1.75\times$ nữa (tiệm cận ngưỡng sàn cộng cập nhật $6.7 + 1.3 = 8.0$ ms, bởi bước cập nhật SGD ở fp32 và phép ép kiểu trọng số không co lại).

<!--en:bbf3745d-->
## Lưu checkpoint kích hoạt

<!--en:ad36e6e4-->
Để nhân số lượng token chứa vừa trên một card lên nhiều lần, một bước huấn luyện buộc phải lưu ít kích hoạt hơn. Kỹ thuật *lưu checkpoint kích hoạt* (:numref:`subsec_activation_checkpointing`, :cite:`Chen.Xu.Zhang.ea.2016`) chỉ lưu đầu vào của mỗi khối Transformer ($d$ giá trị fp32, tức $4d$ byte mỗi token) trong lượt truyền xuôi rồi tính lại các kích hoạt nội bộ từng khối một trong lượt truyền ngược. Cách này đánh đổi thêm một lượt truyền xuôi (tăng khoảng 33% khối lượng tính toán, tức $8N$ FLOP/token thay vì $6N$) để hạ bộ nhớ đỉnh trên mỗi token qua $L$ khối từ $L a + a_\textrm{out} + \Delta$ xuống tối đa còn

<!--en:7bc14ba6-->
trong đó $a$ là khối duy nhất đang được tính lại tại thời điểm đó và $\Delta$ là phần dôi của mức đỉnh đo được so với phép đếm (:numref:`subsec_mp-measuring`).

<!--en:02e06fd9-->
Khi lưu checkpoint theo từng khối, cả 18 khối cộng lại chỉ lưu $18 \times 8 = 144$ KiB/token (ít hơn cả riêng tầng đầu ra và hàm mất mát), nâng ngân sách token lên hơn gấp ba lần (đạt 10 000–15 000 token). Lưu ý rằng khi bật lưu checkpoint, bf16 thực tế lại chứa được *ít* token hơn fp32: $2N$ byte bản sao trọng số bf16 tăng thêm, cộng với tầng đầu ra và hàm mất mát bf16 lớn hơn (trong PyTorch), vượt quá phần tiết kiệm kích hoạt trên khối đơn lẻ đang tính lại. Tại điểm đó, logit đầu ra và hàm mất mát entropy chéo chiếm phần lớn bộ nhớ trên mỗi token; tính phép chiếu đầu ra và hàm mất mát theo từng khúc token bên trong một checkpoint riêng sẽ xóa bỏ nút cổ chai ấy chỉ với $2dV / (6N) \approx 3\%$ FLOP tăng thêm (Bài tập :exref:`ex_mp-chunked-loss`).

<!--en:3c1a4739-->
Ta hãy đo lưu checkpoint theo từng khối trên chồng 4 khối với hai chuỗi dài 1024 token (theo lý thuyết chỉ lưu $5 \times 4d = 40$ KiB/token qua bốn đầu vào khối và đầu ra cuối cùng):

<!--en:05212c61-->
Lưu checkpoint giảm lượng tensor đã lưu xuống đúng mức 40 KiB/token như dự đoán, cắt giảm đáng kể bộ nhớ kích hoạt đỉnh và chỉ kéo dài thời gian mỗi bước khoảng 25% (nằm trong cận 33% của một lượt truyền xuôi tăng thêm). Thay vì tính lại toàn bộ khối, *tái tính toán có chọn lọc* (selective recomputation) :cite:`Korthikanti.Casper.Lym.ea.2022` giữ lại đầu ra đắt đỏ của các phép nhân ma trận và chỉ tính lại những kích hoạt rẻ theo từng phần tử như tích cổng SwiGLU (Bài tập :exref:`ex_mp-selective`).

<!--en:5e8834c9-->
## Tích lũy gradient

<!--en:1f014ea7-->
Để đạt tới batch toàn cục $B_\textrm{global} = m \, B_\textrm{micro}$ hàng trăm nghìn token mà không phải lưu thêm kích hoạt, *tích lũy gradient* (gradient accumulation) chia batch toàn cục thành $m$ micro-batch tuần tự, cộng dồn gradient của chúng (chia mất mát trung bình của mỗi micro-batch cho $m$) rồi mới chạy bộ tối ưu một lần ở cuối.

<!--en:4cb30a07-->
Dù tích lũy gradient thực hiện cùng khối lượng phép tính số học như một batch lớn duy nhất, mỗi micro-batch sau lượt đầu tiên đều phải đọc bộ tích lũy gradient hiện hành cùng gradient mới rồi ghi tổng của chúng ($12N$ byte lưu lượng bộ nhớ), trong khi bản thân micro-batch đó thực hiện $6Nn$ FLOP trên $n$ token. So với thời gian tính toán ở tốc độ đỉnh, lưu lượng bộ tích lũy này tiêu tốn

<!--en:45e40acb-->
trong đó $I^* = P/\beta$ là điểm gờ (:numref:`sec_perf_model`). Với tf32 ($I^* = 82$) và micro-batch gồm $n = 1{,}024$ token, chi phí phụ trội đó vào khoảng 16% trên mỗi micro-batch trong $m - 1$ micro-batch cộng dồn; ở mức $n = 4{,}096$ token, con số này giảm xuống còn 4%.

<!--en:bf3c5453-->
Ta kiểm chứng cả tính tương đương số học lẫn chi phí bộ nhớ/thời gian trên mô hình GPT 2 khối cho 4096 token khi xử lý thành 1 batch so với $m = 4$ micro-batch cỡ 1024 token:

<!--en:31bd2f6f-->
Bộ nhớ đỉnh vượt trên phần trọng số giảm khoảng một nửa (vì $4N = 0.77$ GiB gradient duy trì vẫn được cấp phát xuyên suốt các micro-batch trong khi bộ nhớ kích hoạt giảm bốn lần), còn thời gian mỗi bước tăng 10–20% do các phép cộng vào bộ tích lũy và hiệu suất Tensor Core thấp hơn đôi chút trên micro-batch nhỏ. Do đó, micro-batch tối ưu luôn là micro-batch lớn nhất còn vừa bộ nhớ.

<!--en:e9e15d84-->
## Lựa chọn kỹ thuật bộ nhớ

<!--en:f6230ec4-->
:numref:`tab_mp-techniques` tóm tắt các kỹ thuật bộ nhớ theo triệu chứng đòi hỏi từng kỹ thuật.

<!--en:f18fdde4-->
:Các kỹ thuật bộ nhớ theo triệu chứng, cùng tác động của chúng lên :eqref:`eq_mp-budget` và chi phí đi kèm.

<!--en:1f1ef127-->
| triệu chứng | kỹ thuật | tác động lên bộ nhớ | chi phí |

<!--en:7dea8a7f-->
| nhân ma trận chi phối thời gian bước | độ chính xác hỗn hợp bf16 | kích hoạt $\times 0.6$, trạng thái cố định $+2N$ cho bản sao trọng số | làm tròn phần định trị 8-bit (fp16 cần thêm co giãn mất mát) |

<!--en:e53d652a-->
| micro-batch hữu ích không vừa bộ nhớ | lưu checkpoint kích hoạt | kích hoạt lưu mỗi khối giảm từ $a$ xuống $4d$ byte/token | thêm một lượt truyền xuôi (tốn thêm ~25–33% thời gian) |

<!--en:bb4dd239-->
| tầng đầu ra và mất mát chiếm ưu thế | mất mát entropy chéo chia khúc | chỉ tốn $a_\textrm{out}$ và $\Delta$ cho từng khúc token tại một thời điểm | thêm một lượt qua phép chiếu đầu ra (~3% FLOP) |

<!--en:a1b222f3-->
| batch toàn cục vượt sức chứa micro-batch | tích lũy gradient | không giảm; batch toàn cục tăng gấp $m$ lần | lưu lượng bộ tích lũy $2I^*/n$; đọc lại trọng số ở mỗi micro-batch |

<!--en:c352707d-->
| riêng trạng thái tham số $16N$ đã đầy card | phân mảnh trọng số, gradient và trạng thái bộ tối ưu (:numref:`sec_sharding`) | còn $16N/k$ trên mỗi GPU trong $k$ GPU | truyền thông tập thể liên GPU |

<!--en:f5931152-->
Đối với mô hình GPT 1 tỷ tham số trên một card RTX 4090 đơn lẻ, độ chính xác hỗn hợp bf16 chứa vừa hai hoặc ba chuỗi dài 1024 token khi không lưu checkpoint, và tích lũy 256 micro-batch sẽ đạt tới batch toàn cục 524 288 token. Tuy nhiên, ở mức $6N$ FLOP/token, một bước toàn cục đòi hỏi $3.2 \times 10^{15}$ FLOP – tức ít nhất 19 giây mỗi bước trên một card, hay hơn ba tuần cho 100 000 bước (52 tỷ token). Một GPU đơn lẻ có thể chứa vừa một bước của mô hình GPT, nhưng để hoàn tất quá trình huấn luyện thì bắt buộc phải dùng nhiều GPU (:numref:`sec_multi_gpu`).

<!--en:30ac03ff-->
## Tóm tắt

<!--en:6d3927bb-->
Bộ nhớ của một bước huấn luyện tách thành số hạng tham số cố định ($16N$ byte cho Adam ở fp32, $18N$ khi có bản sao trọng số bf16) và số hạng kích hoạt theo từng token. Theo ba quy tắc vi phân (tầng tuyến tính giữ đầu vào, hàm theo từng phần tử giữ đầu vào hoặc đầu ra, phép nhân giữ cả hai thừa số), một khối Transformer SwiGLU hợp nhất lưu khoảng $20d$ giá trị mỗi token, và hàm mất mát entropy chéo lưu $V$ log-xác suất; bộ nhớ đỉnh có thể vượt phép đếm này do các vùng nhớ tạm chiều ngược tại hàm mất mát, đó là lý do ta phải đo thực tế. Độ chính xác hỗn hợp tăng tốc các phép nhân ma trận trên Tensor Core trong khi giữ tổng sức chứa bộ nhớ gần như không đổi; lưu checkpoint kích hoạt chỉ lưu đầu vào khối ($4d$ byte/token) với cái giá tăng khoảng 25% thời gian; còn tích lũy gradient ghép các micro-batch vừa bộ nhớ thành batch toàn cục lớn, cộng thêm tỷ phần lưu lượng bộ tích lũy bằng $2I^*/n$.

<!--en:2294243a-->
## Bài tập

<!--en:6a9ac8d8-->
1. **Vị trí đạt đỉnh bộ nhớ.** :numref:`fig_memory_anatomy` đặt đỉnh bộ nhớ của một bước huấn luyện ở ngay đầu lượt truyền ngược. Xét một chồng gồm $n$ tầng giống hệt nhau, trong đó tham số mỗi tầng chiếm $w$ byte và lượt truyền xuôi của nó lưu $a$ byte kích hoạt. Giả sử chưa có gradient nào tồn tại khi lượt truyền ngược bắt đầu, và lượt truyền ngược của mỗi tầng giải phóng $a$ byte kích hoạt của nó đồng thời cấp phát $w$ byte gradient tham số.
    1. Hãy viết biểu thức số byte đang giữ bởi kích hoạt và gradient sau khi lượt truyền ngược xử lý xong $j$ trên $n$ tầng. Hãy chứng minh rằng đỉnh nằm ở đầu lượt truyền ngược khi $a > w$ và nằm ở cuối lượt truyền ngược khi $a < w$.
    1. Một khối trong mô hình GPT của ta chứa khoảng $12d^2$ tham số và lưu khoảng $20d$ giá trị fp32 trên mỗi token. Vượt quá số lượng token mỗi bước là bao nhiêu thì bộ nhớ đỉnh nằm ở đầu lượt truyền ngược?
    1. Khi tích lũy gradient qua $m$ micro-batch, gradient của micro-batch đầu tiên vẫn được giữ cấp phát trong lúc các micro-batch sau chạy. Hãy tìm mức bộ nhớ đỉnh khi có tích lũy và các giá trị của $m$ giúp tích lũy hạ mức đỉnh xuống thấp hơn một bước toàn batch duy nhất.
   :exlabel:`ex_mp-peak`

<!--en:39dc01fc-->
2. [code] **Bộ nhớ ở bước cập nhật bộ tối ưu.** Hãy dựng mô hình GPT hai khối ở :numref:`subsec_mp-measuring` với ba cấu hình `torch.optim.Adam`: `foreach=False`, cấu hình mặc định và `fused=True`.
    1. Hãy chạy hai bước với từng bộ tối ưu. Ở bước thứ hai, hãy đo số byte phụ trội đạt đỉnh được cấp phát trong `opt.step()` theo đơn vị kích thước gradient $4N$.
    1. Hãy giải thích ba số đo dựa trên cách mỗi phương án cập nhật các tensor tham số (từng tensor một, phép toán theo từng phần tử gom nhiều tensor, hay một kernel hợp nhất duy nhất). Khi nào bước cập nhật bộ tối ưu có thể quyết định đỉnh bộ nhớ chung của cả bước huấn luyện?

<!--en:7183ce76-->
2. [code] **Bộ nhớ ở bước cập nhật bộ tối ưu.** Hãy mở rộng hàm tính gradient đã biên dịch ở :numref:`subsec_mp-measuring` thành bước cập nhật Adam đầy đủ bằng `optax.adam`.
    1. Hãy biên dịch bước tính cho 512 token và báo cáo `argument_size_in_bytes`, `output_size_in_bytes` cùng `temp_size_in_bytes` từ `memory_analysis()` theo đơn vị $4N$.
    1. Hãy biên dịch lại với `donate_argnums` bao phủ cả tham số lẫn trạng thái bộ tối ưu, báo cáo `alias_size_in_bytes` và giải thích việc hiến bộ đệm làm thay đổi bộ nhớ đỉnh như thế nào.

<!--en:c12d2ed9-->
3. **Gọt gradient khi tích lũy.** Phép gọt gradient về chuẩn $\tau$ thay thế $\mathbf{g}$ bằng $\mathbf{g} \min(1, \tau / \|\mathbf{g}\|)$. Gọi $\mathbf{g}_1, \ldots, \mathbf{g}_m$ là các gradient micro-batch đã chia tỷ lệ $1/m$ sao cho tổng $\mathbf{g}$ của chúng là gradient của batch toàn cục.
    1. Nếu vòng lặp gọt từng $\mathbf{g}_i$ trước khi cộng vào bộ tích lũy, chuẩn cực đại mà gradient tích lũy có thể đạt tới là bao nhiêu, và khi nào gọt theo từng micro-batch trùng khớp với gọt toàn cục?
    1. Khi co giãn mất mát fp16 với hệ số $S$, bộ tích lũy giữ giá trị $S \mathbf{g}$ sau micro-batch cuối cùng. Vòng lặp phải bỏ co giãn theo $S$, gọt gradient và cập nhật tham số theo thứ tự nào? Điều gì sẽ sai lệch nếu $S$ thay đổi giữa các micro-batch?

<!--en:f0c6f35e-->
4. [code] **Cửa sổ gradient fp16.** ● Phần mũ 5-bit của fp16 cho phép biểu diễn các số chuẩn từ $2^{-14}$ đến 65 504 và các số dưới chuẩn xuống tới $2^{-24}$. Kỹ thuật co giãn mất mát :cite:`Micikevicius.Narang.Alben.ea.2018` nhân mất mát với $S$ trước `backward()` và chia gradient cho $S$ sau đó. Sử dụng `mlp`, `X_mlp` và `y_mlp` từ :numref:`subsec_mp-mixed` cùng gradient tham chiếu fp32 thực:
    1. Hãy vẽ biểu đồ tần suất của $\log_2 |g|$ trên mọi phần tử gradient tham chiếu khác 0 và tìm các hệ số tỷ lệ $S$ đưa được 99.9% phần tử đã nhân tỷ lệ $Sg$ vào trong dải số chuẩn của fp16.
    1. Với $S = 2^0, 2^2, \ldots, 2^{24}$, hãy tính gradient dưới `torch.autocast('cuda', dtype=torch.float16)`, bỏ co giãn theo $S$ và vẽ sai số tương đối $\|\hat{\mathbf{g}} - \mathbf{g}\| / \|\mathbf{g}\|$. Hãy lặp lại với `torch.bfloat16`. Trong cửa sổ nào của $S$ thì fp16 chính xác hơn bf16, và vì sao?
    1. Cửa sổ hợp lệ của $S$ dịch chuyển thế nào nếu kích thước batch tăng từ 2048 lên 32 768?

<!--en:3a0107f7-->
4. [code] **Cửa sổ gradient fp16.** ● Phần mũ 5-bit của fp16 cho phép biểu diễn các số chuẩn từ $2^{-14}$ đến 65 504 và các số dưới chuẩn xuống tới $2^{-24}$. Kỹ thuật co giãn mất mát :cite:`Micikevicius.Narang.Alben.ea.2018` nhân mất mát với $S$ trước khi lấy vi phân và chia gradient cho $S$ sau đó. Sử dụng `mlp_params`, `X_mlp`, `y_mlp` và `loss_fn` từ :numref:`subsec_mp-mixed` cùng gradient tham chiếu fp32 thực:
    1. Hãy vẽ biểu đồ tần suất của $\log_2 |g|$ trên mọi phần tử gradient tham chiếu khác 0 và tìm các hệ số tỷ lệ $S$ đưa được 99.9% phần tử đã nhân tỷ lệ $Sg$ vào trong dải số chuẩn của fp16.
    1. Với $S = 2^0, 2^2, \ldots, 2^{24}$, hãy tính gradient bằng `jnp.float16`, bỏ co giãn theo $S$ và vẽ sai số tương đối $\|\hat{\mathbf{g}} - \mathbf{g}\| / \|\mathbf{g}\|$. Hãy lặp lại với `jnp.bfloat16`. Trong cửa sổ nào của $S$ thì fp16 chính xác hơn bf16, và vì sao?
    1. Cửa sổ hợp lệ của $S$ dịch chuyển thế nào nếu kích thước batch tăng từ 2048 lên 32 768?

<!--en:32a07fbf-->
5. [code] **Tái tính toán có chọn lọc.** ● Lưu checkpoint theo từng khối chỉ giữ lại đầu vào của mỗi khối. Truyền `torch.utils.checkpoint.create_selective_checkpoint_contexts` qua đối số `context_fn` của `checkpoint` sẽ lưu đệm đầu ra của các phép toán được chọn (chẳng hạn `torch.ops.aten.mm.default`) và tính lại phần còn lại.
    1. Với một khối của mô hình GPT, hãy liệt kê các tensor được lưu và các phép nhân ma trận phải tính lại dưới ba chính sách: lưu checkpoint toàn khối, lưu đệm mọi đầu ra `mm`, và lưu đệm mọi đầu ra `mm` ngoại trừ phép chiếu cổng và phép chiếu nâng của FFN.
    1. Hãy lập trình hai chính sách sau trên chồng 4 khối của :numref:`subsec_mp-checkpointing` rồi so sánh số byte lưu/token, bộ nhớ đỉnh và thời gian mỗi bước.
   :exlabel:`ex_mp-selective`

<!--en:44364a75-->
5. [code] **Tái tính toán có chọn lọc.** ● `jax.checkpoint` nhận đối số `policy` như `jax.checkpoint_policies.dots_with_no_batch_dims_saveable`, giúp lưu lại đầu ra của các phép nhân ma trận trọng số và tính lại các phép toán theo từng phần tử.
    1. Với một khối của mô hình GPT, hãy liệt kê các phần dư được lưu và các phép nhân ma trận phải tính lại khi không lưu checkpoint, khi dùng `jax.checkpoint` mặc định và khi dùng `dots_with_no_batch_dims_saveable`, kiểm chứng bằng `jax.ad_checkpoint.print_saved_residuals`.
    1. Hãy thêm chính sách này vào bài đo kiểm 4 khối ở :numref:`subsec_mp-checkpointing` rồi so sánh số byte lưu/token, bộ nhớ đỉnh dự kiến và thời gian mỗi bước.
   :exlabel:`ex_mp-selective`

<!--en:46a8d21a-->
6. [extended] **Chia khúc hàm mất mát.** ●● Khi lưu checkpoint theo từng khối, tầng đầu ra và hàm mất mát entropy chéo của mô hình GPT tốn nhiều bộ nhớ trên mỗi token hơn cả 18 khối cộng lại, bởi hàm mất mát khởi tạo tường minh $V = 50{,}257$ log-xác suất cùng gradient của chúng cho mỗi token.
    1. Hãy viết phép chiếu đầu ra và hàm mất mát entropy chéo để xử lý token theo từng khúc kích thước $n_c = 1024$, bọc mỗi khúc trong một checkpoint sao cho logit và log-xác suất chỉ tồn tại cho đúng một khúc tại mỗi thời điểm. Hãy kiểm chứng rằng giá trị mất mát và gradient khớp với phiên bản không chia khúc.
    1. Hãy dự đoán kích thước micro-batch tối đa của GPT 18 khối trên card 24 GiB khi kết hợp lưu checkpoint theo khối với hàm mất mát chia khúc, rồi đo hệ số góc bộ nhớ theo token và thời gian bước trên GPT 2 khối.
   :exlabel:`ex_mp-chunked-loss`

<!--en:3ec681b7-->
[Thảo luận](https://d2l.discourse.group/t/36790)

<!--en:8963bac5-->
Phân cấp bộ nhớ, độ chính xác và lưu checkpoint<br>**ngân sách tham số và kích hoạt · độ chính xác hỗn hợp (`bf16`/`tf32`) · lưu checkpoint kích hoạt · tích lũy gradient**

<!--en:5ada6313-->
::: {.slide title="Mô hình GPT 1B tham số chiếm 15 trên 24 GiB trước khi có dữ liệu"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:b2e03f3d-->
- **Trạng thái tham số cố định ($16N = 15.1\text{ GiB}$):** Trên GPT 1B gồm 18 khối, trọng số `fp32` ($4N$), gradient ($4N$) và mômen Adam ($8N$) chỉ chừa lại $8.9\text{ GiB}$ trên card RTX 4090 dung lượng $24\text{ GiB}$.

<!--en:f2c10b3e-->
- **Kích hoạt trên mỗi token ($\sim 3\text{--}4\text{ MiB/tok}$):** Giữ lại kích hoạt truyền xuôi của 18 khối chỉ chứa vừa **2–3 chuỗi** dài $1{,}024$ token mỗi micro-batch.

<!--en:e1cca555-->
- **Thu hẹp khoảng cách batch:** Để đạt các batch toàn cục từ $0.5\text{M+}$ token trở lên, cần kết hợp độ chính xác hỗn hợp, lưu checkpoint kích hoạt và tích lũy gradient.

<!--en:b4948744-->
::: {.slide title="Trạng thái huấn luyện cố định: 16 byte mỗi tham số trong Adam"}

<!--en:689800b4-->
[Bộ nhớ tham số]{.kicker}

<!--en:296a64c2-->
Bộ nhớ do tham số mô hình, gradient và trạng thái bộ tối ưu chiếm giữ chỉ phụ thuộc vào số lượng tham số $N$, lựa chọn bộ tối ưu và độ chính xác, hoàn toàn không phụ thuộc vào kích thước batch:

<!--en:35341447-->
| Cấu hình bộ tối ưu và độ chính xác | Các mảng lưu trên mỗi tham số | Byte / tham số | Trạng thái GPT 1.01B |

<!--en:d1c7b31e-->
| **SGD thuần (`float32`)** | Trọng số ($4\text{ B}$) + gradient ($4\text{ B}$) | $8\text{ B}$ | $7.5\text{ GiB}$ |

<!--en:6effbed1-->
| **SGD + động lượng (`float32`)** | Trọng số + gradient + vận tốc ($4\text{ B}$) | $12\text{ B}$ | $11.3\text{ GiB}$ |

<!--en:2329f2cf-->
| **Adam / AdamW (`float32`)** | Trọng số + gradient + mômen bậc 1 và bậc 2 ($8\text{ B}$) | **$16\text{ B}$** | **$15.1\text{ GiB}$** |

<!--en:fa514dd9-->
| **Adam, độ chính xác hỗn hợp (`bf16`)** | Cả bốn ở `fp32` ($16\text{ B}$) + bản sao trọng số `bf16` ($2\text{ B}$) | **$18\text{ B}$** | **$17.0\text{ GiB}$** |

<!--en:d32982ca-->
::: {.slide title="Vòng đời kích hoạt: đạt đỉnh khi bắt đầu lượt truyền ngược"}

<!--en:e4fb8700-->
[Bộ nhớ kích hoạt]{.kicker}

<!--en:ebadfbc5-->
- **Tích lũy chiều xuôi, giải phóng chiều ngược:** Mỗi tầng truyền xuôi cất giữ các kích hoạt cần cho phép VJP truyền ngược của nó; trong lan truyền ngược, mỗi tầng dùng xong sẽ giải phóng kích hoạt đã lưu ngay khi sinh ra gradient tham số.

<!--en:4310cb60-->
- **Thời điểm bộ nhớ đạt đỉnh:** Tổng bộ nhớ đã cấp phát đạt cực đại ngay tại **điểm chuyển tiếp từ hàm mất mát truyền xuôi sang đầu lượt truyền ngược**.

<!--en:6e9ca554-->
::: {.slide title="Ba quy tắc vi phân chi phối các kích hoạt được lưu"}

<!--en:1bce2285-->
[Lưu trữ cho lan truyền ngược]{.kicker}

<!--en:dfccf841-->
- **Tầng tuyến tính ($\mathbf{Y} = \mathbf{X}\mathbf{W}$):** Phải lưu đầu vào $\mathbf{X}$ vì gradient trọng số $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$ nhân với $\mathbf{X}$.

<!--en:104f3254-->
- **Phi tuyến theo từng phần tử ($\mathbf{y} = f(\mathbf{x})$):** Lưu $\mathbf{x}$ (hoặc $\mathbf{y}$) để tính đạo hàm $f'(\mathbf{x})$.

<!--en:30c8a8bb-->
- **Tích Hadamard ($\mathbf{z} = \mathbf{p} \odot \mathbf{q}$):** Lưu **cả hai** $\mathbf{p}$ và $\mathbf{q}$, đó là lý do riêng SwiGLU đã lưu bốn vector ẩn ($\approx 10.7d$ giá trị/token).

<!--en:114f4d96-->
::: {.slide title="Kiểm đếm một khối Transformer: ~20d giá trị mỗi token"}

<!--en:87933759-->
[Kiểm đếm theo token]{.kicker}

<!--en:e4ccda04-->
- **Chuẩn hóa và chú ý ($8d\text{--}9d$):** Hai tầng RMSNorm + đầu vào phần dư lưu $4d$, trong khi FlashAttention hợp nhất lưu $\mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{O}$ ($4d\text{--}5d$, tránh ma trận cỡ $T \times T$).

<!--en:48502b17-->
- **FFN SwiGLU ($\approx 10.7d$):** Lưu cổng $\mathbf{g}$, $\textrm{SiLU}(\mathbf{g})$, nhánh nâng $\mathbf{u}$ và tích của chúng ở độ rộng $\frac{8}{3}d$, nâng tổng mỗi khối lên **$a \approx 18.7d\text{--}20d$** ($149\text{--}160\text{ KiB/tok}$ ở `fp32`).

<!--en:637359c8-->
- **Đầu ra ($a_{\textrm{out}} + \Delta$):** Tầng chuẩn hóa cuối, $V$ log-xác suất `fp32` ($212\text{ KiB/tok}$), cộng phần dôi $\Delta$ mà mức đỉnh thực đo vượt trên con số này.

<!--en:a3355120-->
::: {.slide title="Kiểm chứng số byte đã lưu: 18.7d mỗi khối hợp nhất" only="pytorch"}

<!--en:d876201b-->
[Hook lưu trữ autograd]{.kicker}

<!--en:13b32ee9-->
Bằng cách gắn `torch.autograd.graph.saved_tensors_hooks` rồi lấy hiệu giữa 1 và 2 chuỗi cũng như giữa 1 và 2 khối, ta tách riêng chính xác số byte lưu trên mỗi token của một khối ($a$) và của phần đầu ra ($a_{\textrm{out}}$):

<!--en:7d0ef0b7-->
- **Khớp tuyệt đối với lý thuyết:** Vì PyTorch chạy `scaled_dot_product_attention`, `RMSNorm` và `F.silu` dưới dạng các kernel hợp nhất đơn lẻ, mỗi khối lưu đúng mức tối thiểu lý thuyết là **$18.7d = 149\text{ KiB/token}$**.

<!--en:637865ed-->
::: {.slide title="Kiểm chứng số byte đã lưu: phần dư chưa hợp nhất so với XLA" only="jax"}

<!--en:89a2d393-->
[Kiểm đếm phần dư VJP]{.kicker}

<!--en:517e7e7f-->
Kiểm tra các phần dư VJP thô do `jax.vjp` trả về trước khi biên dịch XLA và lấy hiệu qua 1 và 2 chuỗi cùng 1 và 2 khối sẽ đo được dung lượng phần dư khi chưa biên dịch:

<!--en:65ebe162-->
- **Vì sao `jax.vjp` thô ghi nhận $29.0d$ ($232\text{ KiB/token}$):** Do `nnx.RMSNorm` và `jax.nn.silu` được viết trong Python dưới dạng các biểu thức tổ hợp theo từng phần tử, các mảng trung gian nội bộ của chúng xuất hiện trong cây VJP chưa biên dịch (về sau XLA sẽ hợp nhất và tính lại nhiều mảng trong số đó khi chạy `jax.jit`).

<!--en:33097bb3-->
::: {.slide title="Ngân sách bộ nhớ một bước trên GPU 24 GiB"}

<!--en:0531592f-->
[Ngân sách bộ nhớ]{.kicker}

<!--en:fab1402d-->
Kết hợp trạng thái tham số cố định ($16N$ byte khi gradient duy trì qua các micro-batch) với $L$ khối cỡ $a$ byte/token và phần đầu ra $a_{\textrm{out}}$ byte/token sẽ cho tổng ngân sách bộ nhớ cho $n$ token:

<!--en:082055f1-->
- **Sàn tham số cố định ($N = 1.01 \times 10^9$):** $16N = 15.1\text{ GiB}$, chỉ còn lại $M_{\textrm{GPU}} - 16N = \mathbf{8.9\text{ GiB}}$ cho kích hoạt và vùng nhớ tạm truyền ngược trên card RTX 4090 dung lượng $24\text{ GiB}$.

<!--en:2f073487-->
- **Số token tối đa mỗi micro-batch ($L = 18$ khối):** Ở mức $La + a_{\textrm{out}} \approx 2.8\text{--}4.3\text{ MiB/token}$, tối đa chỉ **$2{,}000\text{--}3{,}200$ token** (2 hoặc 3 chuỗi độ dài $1{,}024$) vừa trong một micro-batch.

<!--en:2a7f20b3-->
- **Nhân đôi độ sâu lên 36 khối ($N = 1.92\text{B}$):** Ấn định $16N = 28.6\text{ GiB} > 24\text{ GiB}$, tức không một token nào có thể vừa nếu không phân mảnh trạng thái $16N$ qua nhiều GPU (§{sec_sharding}).

<!--en:6b60deb1-->
::: {.slide title="Bộ nhớ đỉnh đo được: phần dôi entropy chéo 8V" only="pytorch"}

<!--en:b0470c61-->
[Bộ nhớ đỉnh so với phép đếm]{.kicker}

<!--en:45ae52a1-->
Đo bộ nhớ đỉnh thực tế (`torch.cuda.max_memory_allocated`) từ $1{,}024$ đến $8{,}192$ token trên GPT 2 khối cho thấy phần dôi $\Delta \approx 393\text{ KiB/token}$ vượt trên tổng kích hoạt đã lưu:

<!--en:71f36b1e-->
- **Nguồn gốc của $393\text{ KiB/token}$ dôi thêm:** Ngay khi bắt đầu `backward()`, trong lúc mọi kích hoạt truyền xuôi và $V$ log-xác suất đã lưu vẫn còn sống, lượt truyền ngược của entropy chéo khởi tạo hai tensor gradient `float32` có độ rộng $V = 50{,}257$ (cho log-xác suất và logit: $2 \times 4V = 8V \approx 393\text{ KiB/token}$).

<!--en:7de684d1-->
::: {.slide title="Bộ nhớ đỉnh dự kiến qua XLA memory_analysis()" only="jax"}

<!--en:b0470c61-2-->
[Bộ nhớ đỉnh so với phép đếm]{.kicker}

<!--en:733cae82-->
Trong JAX, XLA lập kế hoạch gán bộ đệm tĩnh từ trước; truy vấn `compile().memory_analysis()` trên các phần giữ chỗ `ShapeDtypeStruct` giúp dự đoán bộ nhớ đỉnh mà không cần cấp phát một tensor GPU nào:

<!--en:2d7f2cfb-->
- **Kế hoạch khớp với phép đếm:** Từ $4{,}096$ đến $8{,}192$ token, mức đỉnh dự kiến tăng khoảng $690\text{ KiB/token}$, bằng đúng mức $692\text{ KiB}$ của phép đếm VJP thô ($2 \times 29d$ cộng phần đầu ra), do đó $\Delta \approx 0$ và phép đếm có thể dùng làm ngân sách.

<!--en:113f4caf-->
::: {.slide title="Dòng thời gian cấp phát qua truyền xuôi, truyền ngược và cập nhật" only="pytorch"}

<!--en:53e9a906-->
[Vết bộ cấp phát]{.kicker}

<!--en:2a61ecbb-->
Ghi lại mọi sự kiện của bộ cấp phát đệm CUDA qua một bước Adam trên $4{,}096$ token giúp trực quan hóa vòng đời dạng răng cưa của kích hoạt và gradient:

<!--en:b969d80e-->
- **Ba pha rõ rệt:** Bộ nhớ khởi đầu ở $12N$ (trọng số + hai mômen Adam), leo dần theo bậc thang qua các khối trong **lượt truyền xuôi**, vọt lên ở logit và gradient mất mát đầu **lượt truyền ngược**, hạ xuống từng bậc khi kích hoạt được giải phóng, rồi cấp phát ngắn hạn các vùng nhớ tạm trong **bước cập nhật bộ tối ưu**.

<!--en:ea73696e-->
::: {.slide title="Độ chính xác hỗn hợp: trạng thái chính fp32 với tính toán bf16"}

<!--en:ecb40386-->
[Độ chính xác hỗn hợp]{.kicker}

<!--en:51338541-->
- **Nhân ma trận tuyến tính và chú ý ở `bfloat16` ($2\text{ B}$):** Nhân đôi thông lượng Tensor Core lên $165\text{ TFLOP/s}$ và cắt giảm lưu trữ kích hoạt mỗi khối khoảng $\sim 40\%$.

<!--en:abc82dc4-->
- **Trạng thái chính và phép rút gọn ở `float32` ($4\text{ B}$):** Ngăn các cập nhật nhỏ ($\eta g \sim 10^{-5}w$) bị làm tròn về 0 và bảo toàn độ chính xác cho RMSNorm, luồng phần dư cùng entropy chéo.

<!--en:cbb7eb5b-->
- **Không cần co giãn mất mát:** `bfloat16` dùng chung phần mũ 8-bit với `float32` (dải giá trị $\sim 10^{\pm 38}$).

<!--en:701a8a6a-->
::: {.slide title="bf16 giảm 40% kích hoạt khối nhưng cộng thêm trạng thái 2N"}

<!--en:77e24226-->
[Độ chính xác và dung lượng]{.kicker}

<!--en:d75918ce-->
Trong độ chính xác hỗn hợp `bfloat16`, hai đầu vào luồng phần dư mỗi khối vẫn giữ ở `float32` ($4\text{ B}$) trong khi $18$ trong số $\sim 20d$ vector lưu trữ còn lại giảm xuống `bfloat16` ($2\text{ B}$), dự đoán mức kích hoạt khối chỉ bằng $(2 \cdot 4 + 18 \cdot 2) / (20 \cdot 4) = 0.55$ so với `float32`:

<!--en:3bad8630-->
- **Vì sao tổng sức chứa token tăng rất ít ($\sim 15\text{--}27\%$):** Lưu đệm bản sao trọng số `bfloat16` trong bước tính làm bộ nhớ tham số cố định tăng từ $16N = 15.1\text{ GiB}$ lên $18N = 17.0\text{ GiB}$ (thu hẹp khoảng trống dành cho kích hoạt từ $8.9 \to 7.0\text{ GiB}$), đồng thời lượng log-xác suất `float32` lớn của hàm mất mát ($a_{\textrm{out}}$) không hề giảm.

<!--en:58b27eb4-->
::: {.slide title="Tăng tốc nhờ Tensor Core: fp32 vô hướng so với tf32 và bf16"}

<!--en:3f095723-->
[Độ chính xác và thông lượng]{.kicker}

<!--en:c78cfbc1-->
Độ chính xác hỗn hợp trước hết là phép tối ưu **tốc độ**. Đo kiểm một bước SGD của mạng MLP 3 tầng độ rộng 8192 bị giới hạn bởi tính toán ($1.1 \times 10^{12}\text{ FLOPs/step}$; sàn tính toán $13.3\text{ ms}$ ở $82.6\text{ TFLOP/s}$ và $6.7\text{ ms}$ ở $165.2\text{ TFLOP/s}$, cộng $1.3\text{ ms}$ cho cập nhật SGD `fp32`) giúp tách riêng hiệu quả thực thi Tensor Core khỏi toán hạng 16-bit:

<!--en:46c13e10-->
- **`fp32` vô hướng $\to$ `tf32` Tensor Core ($\sim 1.5\times$):** Cùng trần lý thuyết $82.6\text{ TFLOP/s}$ và lưu trữ 32-bit, nhưng các lệnh ô Tensor Core đạt hiệu suất sử dụng $\sim 90\%$ so với $\sim 60\%$ trên các ALU vô hướng.

<!--en:7b5ae469-->
- **`tf32` Tensor Core $\to$ `bf16` ($1.5\text{--}1.75\times$):** Thời gian nhân ma trận giảm một nửa xuống $\sim 6.7\text{ ms}$, trong khi phần cập nhật SGD `fp32` bị giới hạn băng thông ($1.3\text{ ms}$) và ép kiểu trọng số giữ nguyên.

<!--en:8a4c6133-->
::: {.slide title="Lưu checkpoint kích hoạt: O(L) đầu vào, một khối đang sống"}

<!--en:777658c7-->
[Lưu checkpoint kích hoạt]{.kicker}

<!--en:4bb996ef-->
- **Lượt truyền xuôi:** Chỉ lưu đầu vào `fp32` tại ranh giới của mỗi khối trong $L = 18$ khối ($18 \times 8\text{ KiB} = \mathbf{144\text{ KiB/tok}}$, giảm từ $2.7\text{ MiB/tok}$).

<!--en:014cd40b-->
- **Lượt truyền ngược:** Chạy lại lượt truyền xuôi của khối $\ell$ ngay trước khi lan truyền ngược qua khối $\ell$, nhờ đó chỉ giữ kích hoạt nội bộ ($a$) của **1 khối** sống tại mỗi thời điểm với chi phí tăng thêm $\le 33\%$ FLOP.

<!--en:2fbd2f14-->
::: {.slide title="Sức chứa token theo độ chính xác và lưu checkpoint"}

<!--en:c78a0932-->
[So sánh sức chứa]{.kicker}

<!--en:d94f017b-->
Đánh giá bất đẳng thức $M(n) \le 24\text{ GiB}$ cho mô hình GPT 18 khối, 1B tham số cho thấy lưu checkpoint làm thay đổi hẳn sức chứa kích hoạt:

<!--en:fc2624b9-->
- **Micro-batch lớn hơn gấp trên $3\times$:** Lưu checkpoint theo từng khối mở rộng sức chứa từ $\sim 2{,}800$ token lên **$\sim 10{,}000\text{--}15{,}000$ token**.

<!--en:77c1f35c-->
- **Tương tác đáng chú ý:** Khi lưu checkpoint toàn bộ theo từng khối, `bf16` lại chứa được *ít* token hơn `fp32` vì phần $2N = 1.9\text{ GiB}$ bản sao trọng số `bf16` tăng thêm (cùng tầng đầu ra và hàm mất mát lớn hơn trong PyTorch) lấn át lượng tiết kiệm được trên khối đơn lẻ đang tính lại.

<!--en:74dda592-->
::: {.slide title="Đo lưu checkpoint: 40 KiB/token và +25% thời gian"}

<!--en:38d4e3d0-->
[Đo kiểm lưu checkpoint]{.kicker}

<!--en:da563da9-->
Trên chồng 4 khối ($d = 2048$ ở `float32`), lưu checkpoint chỉ giữ lại $4$ đầu vào khối cộng với đầu ra cuối cùng ($5 \times 4d = 40\text{ KiB/token}$):

<!--en:d9957b97-->
- **Dung lượng khớp tuyệt đối và chi phí vừa phải:** Số byte đã lưu giảm xuống đúng mức dự đoán $40\text{ KiB/token}$, bộ nhớ đỉnh hạ mạnh, còn thời gian bước chỉ tăng **$\sim 25\%$** (thấp hơn cận $33\%$ FLOP vì các kernel chiều ngược hợp nhất hấp thụ phần tính lại theo từng phần tử).

<!--en:c9c4191c-->
::: {.slide title="Tái tính toán có chọn lọc và mất mát entropy chéo chia khúc"}

<!--en:7c61c4c7-->
[Tái tính toán có mục tiêu]{.kicker}

<!--en:1d050890-->
Một khi lưu checkpoint theo khối đã rút cả 18 khối xuống còn $144\text{ KiB/token}$, hai cải tiến tiếp theo nhắm vào các nút cổ chai còn lại:

<!--en:ab201ab3-->
- **Tái tính toán có chọn lọc (Korthikanti và cộng sự, 2022):** Các phép nhân ma trận chiếm phần lớn FLOP của khối, trong khi các phép toán theo từng phần tử (cổng đã kích hoạt và tích cỡ $\sim 5d$ của SwiGLU, hoặc điểm chú ý cỡ $T \times T$ chưa hợp nhất) lại chiếm phần lớn byte kích hoạt. Lưu đệm đầu ra `mm` và chỉ tính lại các phép theo từng phần tử rẻ tiền giúp tiết kiệm đáng kể bộ nhớ với chi phí FLOP tăng thêm gần như bằng 0.

<!--en:5e1bf855-->
- **Chia khúc phép chiếu đầu ra và mất mát entropy chéo:** Vì logit đầu ra và hàm mất mát ($a_{\textrm{out}} + \Delta \approx 605\text{ KiB/token}$) lúc này tiêu tốn **nhiều hơn $4\times$ bộ nhớ mỗi token so với cả 18 khối đã lưu checkpoint cộng lại**, việc tính phép chiếu đầu ra và entropy chéo trên từng khúc $1{,}024$ token bên trong một checkpoint sẽ triệt tiêu đỉnh nhọn rộng $V$ chỉ với $2dV / (6N) \approx 3\%$ FLOP tăng thêm.

<!--en:8a2795f9-->
::: {.slide title="Tích lũy gradient và chi phí lưu lượng 2I*/n"}

<!--en:21a8cff2-->
[Tích lũy gradient]{.kicker}

<!--en:81c1314d-->
- **Đạt tới các batch toàn cục lớn ($B_{\textrm{global}} = m\,B_{\textrm{micro}}$):** Cộng dồn $\frac{1}{m}\nabla\mathcal{L}_i$ qua $m$ micro-batch tuần tự gồm $n$ token trước khi cập nhật Adam một lần.

<!--en:22c48356-->
- **Thuế lưu lượng $2I^*/n$:** Mỗi micro-batch đọc gradient cũ ($4N$), gradient mới ($4N$) và ghi tổng của chúng ($4N$); hãy luôn chọn micro-batch $n$ lớn nhất vừa bộ nhớ mà không phải bật thêm lưu checkpoint.

<!--en:daa4fdef-->
::: {.slide title="Đo tích lũy gradient: giảm một nửa đỉnh nhớ, gradient khớp chính xác"}

<!--en:0f3f0df9-->
[Đo kiểm tích lũy gradient]{.kicker}

<!--en:e15ef5d1-->
Chia $4{,}096$ token trên GPT 2 khối thành $m = 4$ micro-batch cỡ $1{,}024$ token tái tạo chính xác gradient toàn batch đồng thời cắt giảm bốn lần bộ nhớ kích hoạt:

<!--en:b4997332-->
- **Bộ nhớ đỉnh và thời gian bước:** Bộ nhớ đỉnh vượt trên phần trọng số giảm khoảng một nửa (xuống còn bộ đệm gradient duy trì $4N = 0.77\text{ GiB}$ cộng kích hoạt của $1{,}024$ token), và thời gian bước tăng $\sim 10\text{--}18\%$ đúng như dự đoán từ $2I^*/n$.

<!--en:e7c89f71-->
::: {.slide title="Kiểm tra khái niệm: ngân sách bộ nhớ, tái tính toán và tích lũy"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:8ad5e826-->
Hãy áp dụng các công thức bộ nhớ và thời gian của mục này cho hai câu hỏi thiết kế trên mô hình GPT 18 khối, 1B tham số ($d = 2048$, điểm gờ `bf16` là $I^* = 164\text{ FLOP/byte}$):

<!--en:65729c2b-->
1. Giả sử ta muốn chạy batch toàn cục gồm $524{,}288$ token trên một card RTX 4090 dung lượng $24\text{ GiB}$ ở `bfloat16`. Micro-batch gồm **2 chuỗi** ($n = 2{,}048$ token, $m = 256$) vừa bộ nhớ *không cần* lưu checkpoint, trong khi **4 chuỗi** ($n = 4{,}096$ token, $m = 128$) đòi hỏi lưu checkpoint theo từng khối (chi phí tính lại $\sim 25\%$). Phương án nào hoàn thành bước toàn cục nhanh hơn?

<!--en:d974a683-->
2. Ở mức $6N\text{ FLOPs/token}$ và tốc độ đỉnh $165\text{ TFLOP/s}$, thời gian tính toán tối thiểu của một bước toàn cục $524{,}288$ token trên một card RTX 4090 là bao nhiêu?

<!--en:557b98b6-->
**Đáp án:**

<!--en:e453d95f-->
1. **2 chuỗi không lưu checkpoint ($m = 256$) nhanh hơn:** Chi phí bộ tích lũy của nó là $\frac{2 I^*}{n} = \frac{2 \times 164}{2048} \approx \mathbf{16\%}$, trong khi 4 chuỗi có lưu checkpoint phải trả $8\%$ chi phí bộ tích lũy cộng thêm $\sim 25\%$ tính lại (tổng phụ trội $\approx \mathbf{33\%}$). Đừng bao giờ bật lưu checkpoint nếu một micro-batch đủ lớn đã vừa bộ nhớ.

<!--en:7b26f5c7-->
2. **$6 \times (1.01 \times 10^9) \times 524{,}288 \approx 3.18 \times 10^{15}\text{ FLOPs/step}$**, mất ít nhất **$\ge 19.2\text{ s/step}$** ở $100\%$ tốc độ đỉnh ($\sim 22\text{ s}$ khi tính cả tích lũy), tức hơn 25 ngày cho $100{,}000$ bước. Một GPU có thể chứa vừa bước tính, nhưng để chạy xong đợt huấn luyện thì bắt buộc phải có nhiều GPU.

<!--en:1dfabcaf-->
::: {.slide title="Tóm tắt: phân rã bộ nhớ và các kỹ thuật tối ưu"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:72bbff5b-->
| Kỹ thuật / thành phần | Tác động lên bộ nhớ bước $M(n)$ | Chi phí thời gian / tính toán | Khi nào sử dụng |

<!--en:902599cc-->
| **Trạng thái Adam cố định** | $16N\text{ B}$ (`fp32`), $18N\text{ B}$ (`bf16`) | Cố định mỗi bước | Tham số cơ sở + gradient + 2 bộ đệm mômen |

<!--en:588f79c8-->
| **Kích hoạt khối ($a$)** | $\approx 20d$ giá trị/token ($160\text{ KiB}$ `fp32`) | Truyền xuôi/ngược cơ sở | Đầu vào tuyến tính ($4d$) + chú ý ($4d$) + SwiGLU ($11d$) |

<!--en:2615a70a-->
| **Độ chính xác hỗn hợp `bf16`** | Kích hoạt khối $\times 0.6$, trạng thái $+2N$ | **Nhanh hơn $1.5\text{--}1.75\times$** | Luôn dùng trên GPU có Tensor Core (không cần co giãn mất mát) |

<!--en:d473abf8-->
| **Lưu checkpoint khối** | Lưu trữ khối $La \to L \cdot 4d + a$ | $+25\text{--}33\%$ thời gian bước | Khi micro-batch hữu ích $n$ không vừa $M_{\textrm{GPU}}$ |

<!--en:a178e4a6-->
| **Entropy chéo chia khúc** | Triệt tiêu đỉnh $a_{\textrm{out}} + 8V$ rộng $V$ | $+3\%$ FLOP ($2dV$) | Khi từ vựng $V$ áp đảo bộ nhớ sau lưu checkpoint |

<!--en:a3500e18-->
| **Tích lũy gradient** | Chạy $B_{\textrm{global}} = m \, B_{\textrm{micro}}$ trong $M(B_{\textrm{micro}})$ | $+\frac{2I^*}{n}$ lưu lượng bộ tích lũy | Để đạt batch toàn cục lớn khi số GPU hạn chế |
