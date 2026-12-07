<!--en:21ed8922-->
# Chi phí tính toán của cơ chế chú ý

<!--en:16f930dc-->
Các mô hình ngôn ngữ ngữ cảnh dài xử lý hàng chục tới hàng trăm nghìn token chỉ trong một lượt truyền duy nhất. Vì tự chú ý dày đặc phải tính điểm tương đồng cho mọi cặp vị trí trong chuỗi, cả khối lượng phép toán số học lẫn mức tiêu thụ bộ nhớ theo cách làm ngây thơ đều tăng bậc hai theo độ dài chuỗi $n$. Tại $n = 8{,}192$, chỉ riêng một đầu chú ý đã phải tính $6.7 \times 10^7$ cặp truy vấn–khóa (chiếm 256 MiB ở định dạng float32).

<!--en:c0082157-->
Suốt nhiều năm liền, mức bộ nhớ $O(n^2)$ từng bị coi là cái giá tất yếu không thể tránh khỏi của cơ chế chú ý chính xác. Thế rồi :citet:`Rabe.Staats.2021` – kế thừa thuật toán *softmax trực tuyến* (online softmax) của :citet:`Milakov.Gimelshein.2018` – đã chứng minh rằng phép chú ý chính xác tuyệt đối không bao giờ cần cấp phát tường minh toàn bộ ma trận điểm số cỡ $n \times n$, và tiếp đó *FlashAttention* :cite:`Dao.Fu.Ermon.ea.2022` đã biến thuật toán softmax trực tuyến chia ô thành một nhân GPU tối ưu lưu lượng vào/ra vừa chạy nhanh hơn hẳn chú ý ngây thơ vừa chỉ tốn bộ nhớ tuyến tính.

<!--en:48391ea4-->
Mục này kiểm đếm số FLOP và dung lượng bộ nhớ của chú ý dày đặc, đo hiệu năng thực nghiệm trên GPU, xây dựng công thức softmax trực tuyến theo từng khối, rồi đặt bản lập trình chia khúc cùng các nhân FlashAttention gộp phép toán lên bàn cân so với cách cấp phát tường minh toàn bộ ma trận.

<!--en:7029e66f-->
## Thời gian và bộ nhớ bậc hai

<!--en:6450278a-->
### Đếm số phép toán FLOP

<!--en:dfc24cb3-->
Đối với một tầng tự chú ý đa đầu có độ rộng $d$ gồm $H$ đầu chú ý độ rộng $d_h = d/H$ hoạt động trên chuỗi dài $n$ token, phép đếm độ phức tạp đa đầu (:numref:`sec_multihead-attention`) cộng với phép tính softmax theo từng hàng cho ta

<!--en:9cb0e42f-->
Số hạng bậc hai $4n^2 d$ (gồm $2n^2 d_h$ cho tích $\mathbf{Q}\mathbf{K}^\top$ và $2n^2 d_h$ cho tích $\mathbf{A}\mathbf{V}$ tính tổng qua $H$ đầu) bắt đầu vượt mặt số hạng chiếu tuyến tính $8nd^2$ ngay khi $n > 2d$. Với GPT-2 small ($d = 768$, $n =
1{,}024$), các phép chiếu tuyến tính vẫn chiếm phần hơn; nhưng với một mô hình có $d = 4{,}096$ chạy ở độ dài chuỗi $n = 131{,}072$, tỷ số $n / (2d) = 16$ khiến khâu chấm điểm và trộn giá trị tiêu tốn số FLOP gấp $16\times$ toàn bộ các phép chiếu chú ý cộng lại (và gấp khoảng $5\times$ toàn bộ khối transformer khi tính gộp cả mạng truyền xuôi của :numref:`chap_transformers` – thành phần đẩy ngưỡng giao cắt của toàn khối lên mốc $n \approx 6d$).

<!--en:48a706c9-->
### Đếm dung lượng bộ nhớ

<!--en:edae7f4e-->
Ở ngữ cảnh dài, bộ nhớ thường chạm nút thắt cổ chai trước cả năng lực tính toán số học. Cách lập trình ngây thơ cấp phát tường minh cả ma trận điểm số cỡ $n \times n$ lẫn ma trận trọng số softmax cỡ $n \times n$, ngốn $8n^2$ byte trên mỗi đầu chú ý cho từng chuỗi ở định dạng float32 (so với chỉ $O(nd)$ của các phép chiếu). Với một đầu chú ý có độ rộng $d_h = 64$ tại $n = 8{,}192$, ba tensor $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ gộp lại chỉ chiếm vẻn vẹn 6 MiB trong khi hai vùng đệm cỡ $n \times n$ tiêu tốn tới 512 MiB; lên tới $n =
131{,}072$, chỉ riêng một ma trận chú ý float32 đã đòi tới 64 GiB. Trong quá trình huấn luyện, việc lưu giữ trọng số chú ý qua đủ 12 tầng và 12 đầu của GPT-2 small tại $n = 8{,}192$ sẽ đòi hỏi $144 \times 256\textrm{ MiB} = 36\textrm{
GiB}$ cho mỗi chuỗi.

<!--en:d44239df-->
Ta kiểm chứng thực nghiệm mức bộ nhớ tạm $8n^2$ byte trên một đầu chú ý float32 ($d_h = 64$) bằng tiện ích `d2l.peak_memory` (:numref:`sec_use_gpu`):

<!--en:2eb22e82-->
Đo `d2l.peak_memory(attention, Q, Q, Q)` qua các độ dài chuỗi $n \in \{2048, 4096, 8192, 16384\}$ xác nhận rằng mỗi lần nhân đôi $n$ đều làm lượng bộ nhớ tạm cấp phát tăng gấp bốn lần, khớp khít quy luật $8n^2$ byte:

<!--en:5a6686fd-->
### Đo thời gian chạy

<!--en:ade9406e-->
Bấm giờ cùng lượt truyền xuôi đó bằng `d2l.Benchmark` (:numref:`sec_use_gpu`) xác nhận thời gian thực thi tăng đúng bậc hai một khi $n$ đủ lớn để khấu hao độ trễ khởi chạy nhân GPU ($n \ge 8{,}192$):

<!--en:046ed865-->
## Chú ý chính xác không cần dựng toàn bộ ma trận

<!--en:58795325-->
### Softmax trực tuyến theo khối

<!--en:9e4ecd91-->
Thoạt nhìn, mẫu số chuẩn hóa của softmax $\sum_{j'} \exp(a_{j'})$ cùng giá trị cực đại hàng phục vụ ổn định số học $\max_{j'} a_{j'}$ (:numref:`subsec_softmax-implementation-revisited`) dường như bắt buộc ta phải có đủ cả $n$ điểm số trước khi có thể nhân trọng số cho bất kỳ vector giá trị nào. Thuật toán *softmax trực tuyến* :cite:`Milakov.Gimelshein.2018` tháo bỏ yêu cầu duyệt hai lượt đó bằng cách xử lý các khóa theo từng khối kích thước $c$ và chỉ duy trì ba đại lượng thống kê cuốn chiếu cho mỗi truy vấn: giá trị điểm cực đại tạm thời $m$, tổng mẫu số tạm thời $s =
\sum_j e^{a_j - m}$ và bộ tích lũy đầu ra chưa chuẩn hóa $\mathbf{o} =
\sum_j e^{a_j - m} \mathbf{v}_j$.

<!--en:020f3bc1-->
Mỗi khi có một khối điểm số mới $\{a_j\}$ cùng các vector giá trị $\{\mathbf{v}_j\}$ đưa vào, việc cập nhật cực đại tạm thời lên $m' = \max(m, \max_j a_j)$ chỉ đòi hỏi nhân co giãn lại tổng $s$ và đầu ra tích lũy $\mathbf{o}$ trước đó với thừa số $e^{m - m'}$:

<!--en:fad3f39b-->
Ví dụ, nếu khối 1 có cặp điểm số $(1, 3)$ thì $m = 3$ và $s = e^{-2} +
e^0 \approx 1.135$. Khi khối 2 tới với cặp điểm số $(5, 2)$, cực đại mới tăng lên $m' =
5$, nên tổng của khối 1 được nhân co giãn với $e^{3 - 5} = e^{-2}$ rồi cộng thêm $e^{5 - 5} + e^{2 - 5}$, thu được $s' = e^{-4} + e^{-2} + e^0 + e^{-3}
\approx 1.203$ – trùng khít với mẫu số softmax tiêu chuẩn tính khi đã biết trước cực đại toàn cục bằng $5$. Sau khi duyệt xong khối cuối cùng, tỷ số $\mathbf{o} / s$ bằng đúng $\mathrm{softmax}(\mathbf{a})\mathbf{V}$ sai khác không quá sai số làm tròn dấu phẩy động, trong khi tại mỗi thời điểm chỉ phải giữ duy nhất một dải điểm số cỡ $n \times c$ trong bộ nhớ (:numref:`fig_online-softmax`, :cite:`Rabe.Staats.2021`).

<!--en:0bf51322-->
![Softmax trực tuyến xử lý ma trận điểm số theo từng khối khóa một. Trong toàn bộ điểm số, chỉ có dải hiện tại cỡ $n \times c$ nằm trong bộ nhớ bên cạnh các giá trị cực đại, tổng và đầu ra cuốn chiếu $\mathbf{m}, \mathbf{s}, \mathbf{O}$ của mọi truy vấn; ma trận đầy đủ cỡ $n \times n$ không bao giờ được lưu trữ.](../img/mdl-attention-online-softmax.svg)

<!--en:c31639d0-->
### Bản lập trình chia khúc

<!--en:9d2dadf5-->
Ta đối chiếu hàm `causal_attention` dựng đủ ma trận với `chunked_attention` – hàm bước qua từng khối khóa–giá trị có độ rộng `chunk_size=512` theo :eqref:`eq_online-softmax` (khởi tạo $m$ và che các vị trí tương lai bằng `finfo(dtype).min` nhằm tránh phép trừ $-\infty - (-\infty) = \mathrm{NaN}$ khi toàn bộ một khối bị mặt nạ nhân quả che kín; xem Bài tập :exref:`ex_attention-at-scale-running-maximum`d).

<!--en:06220664-->
Hàm `chunked_attention` cho kết quả khớp với `causal_attention` tới ngưỡng chính xác float32 ($\sim
10^{-6}$) đồng thời kéo bộ nhớ đỉnh từ $O(n^2)$ xuống chỉ còn $O(nc)$:

<!--en:2275195b-->
So sánh `d2l.peak_memory` qua các mốc $n \in \{2048, 4096, 8192, 16384\}$ xác nhận rằng `chunked_attention` đã thay đường cong bộ nhớ bậc hai $O(n^2)$ của `causal_attention` bằng tốc độ tăng tuyến tính $O(nc)$:

<!--en:764ff8bd-->
### Lưu lượng bộ nhớ và nhân hợp nhất

<!--en:d72194f6-->
Các khối tính toán trên GPU thực hiện phép nhân ma trận nhanh hơn cả bậc độ lớn so với tốc độ truyền dữ liệu của bộ nhớ thiết bị ngoài chip (chẳng hạn trên RTX 4090, thông lượng số học float16 đạt $\sim 165$ TFLOP/s trong khi băng thông bộ nhớ chỉ khoảng $\sim 1$ TB/s; xem :numref:`chap_performance`). Các dòng card trung tâm dữ liệu chế tạo vùng nhớ này từ bộ nhớ băng thông cao (HBM), còn RTX 4090 dùng GDDR6X. Theo quy ước của bài báo FlashAttention, ta gọi chung bộ nhớ thiết bị thuộc cả hai loại này là HBM. Phép chú ý ngây thơ bị *giới hạn bởi băng thông bộ nhớ*: nó ghi ma trận điểm số cỡ $n \times n$ xuống HBM, đọc ngược lại để tính softmax, ghi tiếp ma trận trọng số cỡ $n \times n$ xuống HBM rồi lại đọc lên lần nữa để nhân với $\mathbf{V}$ – di chuyển tổng cộng $4n^2$ số thực qua HBM với cường độ số học rất thấp (xem Bài tập :exref:`ex_attention-at-scale-arithmetic-intensity` và :exref:`ex_attention-at-scale-tiled-traffic`). Vì vòng lặp viết ở tầng Python như `chunked_attention` vẫn phát từng nhân GPU rời rạc phải đọc và ghi mọi dải cỡ $n \times c$ ra vào HBM, cách đó chỉ giảm lượng bộ nhớ cấp phát đỉnh chứ chưa hề giảm tổng lưu lượng trao đổi qua HBM.

<!--en:ed6b492c-->
*FlashAttention* :cite:`Dao.Fu.Ermon.ea.2022` chia ô (tiling) đồng thời cả truy vấn lẫn khóa để mỗi khối điểm số cùng bộ thống kê cuốn chiếu $(m, s, \mathbf{o})$ nằm trọn bên trong bộ nhớ SRAM siêu nhanh ngay trên chip xuyên suốt vòng lặp, tuyệt đối không chạm xuống HBM. Phục vụ cho lượt truyền ngược, thay vì lưu lại toàn bộ trọng số chú ý cỡ $n \times n$, lượt truyền xuôi chỉ lưu thêm một số vô hướng log-chuẩn-hóa $\ell = m + \log s$ cho mỗi truy vấn (tốn bộ nhớ $O(n)$) rồi tính lại các ô điểm số ngay trên chip trong lúc lan truyền ngược.

<!--en:2713da21-->
Ta đo hiệu năng nhân FlashAttention hợp nhất có sẵn của framework đối chiếu với `causal_attention` trên $B = 2$ chuỗi, $H = 8$ đầu, $d_h = 64$ và $n = 8{,}192$ ở định dạng float16. Việc đưa thêm một lượt chạy nhân hợp nhất không che mặt nạ giúp tách bạch phần tăng tốc nhờ cắt giảm lưu lượng HBM bậc $O(n^2)$ với phần tăng tốc $\sim 1.5\times$ nhờ bỏ qua trọn các ô tam giác trên bị che nhân quả:

<!--en:65dda751-->
Nhân hợp nhất ở đây là `F.scaled_dot_product_attention`.

<!--en:2eb60036-->
Nhân hợp nhất ở đây là `jax.nn.dot_product_attention` với tùy chọn `implementation='cudnn'`.

<!--en:68692f2e-->
Nhân hợp nhất kéo bộ nhớ tạm từ $\sim 4$ GiB ($16 \cdot 4n^2$ byte) xuống chỉ còn một bội số nhỏ của tensor đầu ra 16 MiB, đồng thời chạy nhanh gấp nhiều lần ở mức tiệm cận thông lượng nhân ma trận đỉnh của GPU. Tuy nhiên, ngay cả khi dùng nhân hợp nhất, cơ chế chú ý chính xác vẫn phải thực hiện $\Theta(n^2 d)$ phép toán số học; muốn hạ độ phức tạp thời gian xuống tuyến tính, ta bắt buộc phải thay đổi bản thân cơ chế chú ý (:numref:`sec_windowed-linear-attention`).

<!--en:30ac03ff-->
## Tóm tắt

<!--en:4277568f-->
Tự chú ý dày đặc tiêu tốn $8nd^2 + 4n^2d$ FLOP trên mỗi tầng, nên phần tính điểm và trộn giá trị bậc hai vượt qua các phép chiếu tuyến tính ngay khi $n > 2d$. Nghiêm trọng hơn, việc dựng tường minh hai ma trận điểm số và trọng số cỡ $n \times n$ ngốn $8n^2$ byte trên mỗi đầu ở định dạng float32, đẩy phép chú ý ngây thơ vào thế bị giới hạn bởi băng thông bộ nhớ trên các GPU hiện đại. Thuật toán softmax trực tuyến loại bỏ hoàn toàn cả hai vùng đệm cỡ $n \times n$ mà không hề xấp xỉ bằng cách duyệt khóa theo từng khối, duy trì cực đại cuốn chiếu $m$, tổng chuẩn hóa $s$ và bộ tích lũy giá trị $\mathbf{o}$ được nhân co giãn theo $e^{m - m'}$ mỗi khi $m$ tăng lên. FlashAttention gộp hệ thức truy hồi chia ô này vào trọn bên trong bộ nhớ SRAM tốc độ cao trên chip, kéo bộ nhớ ngoài chip xuống $O(n)$ và tăng tốc thời gian chạy thực tế gấp nhiều lần mà vẫn bảo toàn kết quả chú ý chính xác cùng số lượng phép toán số học $\Theta(n^2 d)$.

<!--en:2294243a-->
## Bài tập

<!--en:bb716442-->
1. **Tính tay softmax trực tuyến.** Một truy vấn lần lượt gặp bốn khóa chia làm hai khối, mỗi khối hai khóa. Điểm số chú ý là $(0, 2)$ ở khối thứ nhất và $(1, 3)$ ở khối thứ hai, còn giá trị tương ứng là các số $1, 2$ ở khối thứ nhất và $3, 4$ ở khối thứ hai.
    1. Hãy áp dụng :eqref:`eq_online-softmax` qua từng khối, xuất phát từ $m = -\infty$, $s = 0$ và $o = 0$. Ghi lại giá trị $m$, $s$ và $o$ sau mỗi khối rồi thực hiện phép chia cuối cùng để thu được đầu ra.
    1. Hãy tính trực tiếp bốn trọng số softmax theo công thức chuẩn và kiểm tra rằng chúng cho ra đúng cùng giá trị đầu ra đó.
    1. Sau khối cuối cùng, hãy lập $\ell = m + \log s$ rồi tính lại từng trọng số trong bốn trọng số theo công thức $e^{a_j - \ell}$ chỉ từ điểm số riêng của nó. Kiểm tra rằng kết quả khớp với bốn trọng số ở câu trước và có tổng bằng một, từ đó giải thích vì sao lượt truyền ngược của một nhân hợp nhất chỉ cần giữ $\ell$ thay vì giữ cả $m$ và $s$.

<!--en:c6f562c4-->
1. [code] **Vai trò của cực đại cuốn chiếu.** Hãy bỏ biến cực đại cuốn chiếu khỏi hàm `chunked_attention` để trạng thái chỉ còn cộng dồn trực tiếp các số hạng $e^{a_j}$. Chạy hàm vừa sửa với $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$ cùng trạng thái $s$, $\mathbf{O}$ ở định dạng float16 trên các vector truy vấn đã được nhân phóng đại lên gấp $10$ lần.
    1. Trước khi bấm chạy, hãy tính số mũ $x$ lớn nhất mà tại đó $e^x$ còn nhận giá trị hữu hạn trong kiểu float16, rồi ước lượng tỷ lệ điểm số sau chia tỷ lệ vượt quá ngưỡng này khi truy vấn và khóa có độ rộng $64$ gồm các phần tử tuân theo phân phối chuẩn tắc độc lập.
    1. Hãy chạy hàm đã sửa và cho biết giá trị vô cực hoặc bất định đầu tiên xuất hiện tại phép toán nào.
    1. Hãy giải thích vì sao việc duy trì $m$ luôn chặn trên mọi số mũ bởi số không. Một số hạng $e^{a_j - m'}$ nhỏ hơn số dương nhỏ nhất biểu diễn được trong float16 sẽ bị làm tròn về số không. Với một hàng gồm $n$ khóa, hãy chặn trên tổng đóng góp bị mất của toàn bộ các số hạng như vậy vào $s$, đặt trong tỷ lệ so với số hạng ứng với điểm số lớn nhất.
    1. Hàm `chunked_attention` khởi tạo $m$ bằng giá trị hữu hạn âm nhất của kiểu dữ liệu và cũng dùng chính giá trị đó để gán mặt nạ cho các điểm bị che. Xét $n = 2c$ với mỗi khối chứa $c$ khóa, và giả sử vòng lặp duyệt hai khối khóa theo thứ tự ngược lại sao cho đối với một truy vấn nằm ở khối đầu, mọi điểm số trong khối khóa được duyệt đầu tiên đều bị che mặt nạ. Hãy lần theo giá trị của $m$, $s$ và $\mathbf{O}$ của truy vấn đó qua cả hai vòng lặp và chứng minh rằng đầu ra cuối cùng vẫn chính xác tuyệt đối.
   :exlabel:`ex_attention-at-scale-running-maximum`

<!--en:e5f155a7-->
1. **Gộp các trạng thái bộ phận.** Cố định một truy vấn có các điểm số $a_j$ và các vector giá trị $\mathbf{v}_j$. Với một tập khóa $B$ bất kỳ, gọi bộ ba $(m_B, s_B,
   \mathbf{o}_B)$ do :eqref:`eq_online-softmax` sinh ra khi chỉ chạy trên các khóa thuộc $B$ là trạng thái bộ phận của $B$, sao cho $\mathbf{o}_B / s_B$ chính là đầu ra chú ý khi thu hẹp miền về $B$.
    1. Hãy xây dựng công thức tính trạng thái bộ phận của hợp $B \cup B'$ cho hai tập rời nhau $B$ và $B'$ từ hai trạng thái bộ phận thành phần, đồng thời chỉ ra rằng :eqref:`eq_online-softmax` là trường hợp riêng khi $B'$ là một khối đơn lẻ.
    1. Hãy chứng minh phép gộp này có cả tính kết hợp lẫn tính giao hoán. Từ đó suy ra rằng các khối khóa có thể được xử lý theo bất kỳ thứ tự nào – hoặc tính song song rồi gộp lại theo cây nhị phân có độ sâu $\lceil \log_2 (n/c) \rceil$ cho các khối cỡ $c$ khóa – và giải thích vì sao tính chất này đặc biệt quan trọng khi một truy vấn đơn lẻ cần chú ý lên bộ nhớ đệm KV rất dài trong lúc sinh văn bản.
    1. Hãy thay cặp $(m_B, s_B)$ bằng một số duy nhất $\ell_B = m_B +
       \log s_B$ và thay bộ ba bằng cặp $(\ell_B, \bar{\mathbf{o}}_B)$ với $\bar{\mathbf{o}}_B = \mathbf{o}_B / s_B$. Hãy biểu diễn $\ell$ và $\bar{\mathbf{o}}$ sau khi gộp theo cách tham số hóa mới này, và chứng minh rằng $\bar{\mathbf{o}}$ là một tổ hợp lồi của $\bar{\mathbf{o}}_B$ và $\bar{\mathbf{o}}_{B'}$ với các trọng số chỉ phụ thuộc vào $\ell_B$ và $\ell_{B'}$.

<!--en:98279925-->
1. **Cường độ số học của phép chú ý.** Xét một đầu chú ý gồm $n$ truy vấn và khóa có độ rộng $d_h$ cùng các giá trị có độ rộng $d_v$. Hai phép nhân ma trận của nó – gồm $\mathbf{Q}\mathbf{K}^\top$ và phép nhân ma trận trọng số với $\mathbf{V}$ – tiêu tốn lần lượt $2n^2 d_h$ và $2n^2 d_v$ phép toán dấu phẩy động, còn bản thân hàm softmax chỉ tốn thêm vài phép toán trên mỗi điểm số.
    1. Giả sử ma trận điểm số được ghi xuống bộ nhớ một lần rồi đọc lên một lần để tính softmax, sau đó đầu ra của softmax lại được ghi xuống một lần rồi đọc lên một lần cho phép nhân với giá trị, tất cả đều ở độ chính xác đơn. Hãy đếm tổng số byte di chuyển qua bốn lượt đó cộng với phần đọc $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$ và ghi kết quả đầu ra.
    1. Bỏ qua các phép toán số học bên trong softmax, hãy lập tỷ số giữa số phép toán trên số byte di chuyển rồi cho $n \to \infty$ khi giữ cố định $d_h$ và $d_v$. Hãy chứng minh giới hạn thu được bằng $(d_h + d_v)/8$, và cho biết việc tính thêm số phép toán của softmax làm thay đổi giới hạn đó ra sao.
    1. Hãy tính lại giới hạn trên khi dữ liệu đầu vào và điểm số lưu ở định dạng 16-bit. Tra thông lượng 16-bit cùng băng thông bộ nhớ của GPU H100 hoặc B200 từ :numref:`tab_gpu_specs`, tính tỷ số phép toán trên mỗi byte tại điểm cân bằng của phần cứng, từ đó kết luận phép chú ý với $d_h = d_v = 64$ bị giới hạn bởi tính toán số học hay bởi lưu lượng bộ nhớ trên dòng GPU đó.
   :exlabel:`ex_attention-at-scale-arithmetic-intensity`

<!--en:54636535-->
1. **Lưu lượng bộ nhớ của lịch tính toán chia ô.** ● Theo kết quả Bài tập :exref:`ex_attention-at-scale-arithmetic-intensity`a, tầng chú ý ngây thơ di chuyển $4n^2$ số thực ra vào bộ nhớ chính ngoài các số hạng bậc nhất theo $n$, bởi ma trận điểm số và ma trận trọng số mỗi ma trận đều bị ghi một lần và đọc một lần. Trong bài này ta bỏ qua toàn bộ lưu lượng bậc tuyến tính theo $n$.
    1. Giả sử hàm `chunked_attention` thực thi tuần tự từng phép toán rời rạc, mỗi phép toán đều đọc đầu vào từ bộ nhớ chính và ghi kết quả trả về bộ nhớ chính. Hãy đếm theo hàm của $n$, $c$ và $d_h$: số lượng số thực di chuyển cho các dải điểm số, số lượng số thực di chuyển cho $\mathbf{Q}$ cùng bộ tích lũy $\mathbf{O}$, và tổng số nhân phép toán được phát lệnh. Trong các đại lượng đó, kỹ thuật chia khúc ở tầng Python thực sự cắt giảm được đại lượng nào so với tầng chú ý ngây thơ?
    1. Ngược lại, một nhân hợp nhất giữ trọn một ô gồm $b$ truy vấn, bộ tích lũy đầu ra của chúng, cùng một ô $b$ khóa và một ô $b$ giá trị bên trong vùng nhớ nhanh dung lượng $M$ số thực sao cho $4bd_h \leq M$; các điểm số bên trong ô cùng hai thống kê cuốn chiếu $m$ và $s$ cũng nằm trọn trong vùng nhớ nhanh này. Nhân nạp mỗi ô truy vấn đúng một lần, kéo luồng toàn bộ các ô khóa và giá trị lướt qua nó rồi ghi mỗi ô đầu ra xuống bộ nhớ chính đúng một lần. Hãy chứng minh rằng lưu lượng bộ nhớ ngoài các số hạng tuyến tính của nhân hợp nhất bằng $2n^2 d_h / b$ số thực, và khi chọn kích thước ô hợp lệ lớn nhất ta thu được cận $\Theta(n^2 d_h^2 / M)$ – chính là cận mà :citet:`Dao.Fu.Ermon.ea.2022` đã chứng minh cho FlashAttention.
    1. Hãy tính tỷ số giữa lưu lượng của nhân hợp nhất và lưu lượng của chú ý ngây thơ ứng với $d_h \in \{64, 128, 256\}$ khi $M = 2^{16}$, từ đó nhận xét độ rộng đầu chú ý giới hạn lợi ích của kỹ thuật chia ô như thế nào.
   :exlabel:`ex_attention-at-scale-tiled-traffic`

<!--en:57c95bb8-->
[Thảo luận](https://d2l.discourse.group/t/36772)

<!--en:68620334-->
Cơ chế chú ý ở quy mô lớn: băng thông bộ nhớ, softmax trực tuyến và FlashAttention<br>**mở rộng FLOP và bộ nhớ bậc hai · cường độ số học · softmax trực tuyến theo khối · chia ô trên SRAM · FlashAttention**

<!--en:c754923b-->
::: {.slide title="Vì sao chú ý ngữ cảnh dài đụng bức tường bộ nhớ"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:bcbffd69-->
- **Bộ nhớ nháp bậc hai ($8n^2$ byte/đầu ở FP32):** Cấp phát tường minh hai ma trận điểm số và trọng số softmax cỡ $n \times n$ tiêu tốn $8\text{ MiB}$ tại $n = 1{,}024$, $512\text{ MiB}$ tại $n = 8{,}192$ và vọt lên **$128\text{ GiB}$ trên mỗi đầu** tại $n = 131{,}072$.

<!--en:c300a3a8-->
- **Hệ số nhân khi huấn luyện:** Lưu trọng số qua toàn bộ $144$ đầu của GPT-2 small tại $n = 8{,}192$ ngốn tới $36\text{ GiB}$ cho mỗi chuỗi.

<!--en:f28faad3-->
- **Bước đột phá:** Softmax trực tuyến (Milakov và Gimelshein, 2018; Rabe và Staats, 2021) cùng **FlashAttention** (Dao và cộng sự, 2022) tính chú ý *chính xác* chỉ với **bộ nhớ $O(n)$**.

<!--en:b965d9fe-->
::: {.slide title="Đếm FLOP: khi nào khâu chấm điểm vượt mặt phép chiếu"}

<!--en:a6091560-->
[Quy luật tăng số học]{.kicker}

<!--en:2c16ea03-->
- **Phân rã số FLOP trên mỗi tầng:**
  $$\textrm{FLOPs} = 8 n d^2 + 4 n^2 d + O(H n^2)$$

<!--en:117c16eb-->
- **Tỷ số điểm giao cắt:** Lấy khối lượng chấm điểm và trộn bậc hai ($4n^2d$) chia cho khối lượng chiếu tuyến tính ($8nd^2$) cho ra tỷ số $n / (2d)$.

<!--en:d13ad3d5-->
- **Ngữ cảnh ngắn so với ngữ cảnh dài:** Tại $d = 768, n = 1{,}024$, các phép chiếu chiếm ưu thế ($n/2d = 0.67$); tại $d = 4{,}096, n = 131{,}072$, riêng phần chấm điểm và trộn chú ý tiêu tốn số FLOP gấp **$16\times$** toàn bộ các phép chiếu cộng lại.

<!--en:09b52f6b-->
::: {.slide title="Đếm bộ nhớ: dung lượng nháp 8n² byte"}

<!--en:4c20aac5-->
[Cấp phát bộ nhớ]{.kicker}

<!--en:743f1884-->
Vì sao chú ý ngây thơ phải cấp phát $8n^2$ byte bộ nhớ tạm trên mỗi đầu ở định dạng `float32`?

<!--en:ae373635-->
- **Hai lần dựng ma trận cỡ $n \times n$:** Dòng `scores = Q @ K.T / sqrt(d_h)` cấp phát $4n^2$ byte, rồi `softmax(scores)` cấp phát tiếp vùng đệm $4n^2$ byte thứ hai cho trọng số trước khi nhân với `V`.

<!--en:14e5ccac-->
- **Đầu vào nhỏ bé hơn hẳn khi đặt cạnh:** Tại $n = 8{,}192, d_h = 64$, ba tensor đầu vào $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ chỉ chiếm $3 \times 8{,}192 \times 64 \times 4\text{ B} = 6\text{ MiB}$, trong khi hai vùng đệm cỡ $n \times n$ ngốn tới **$512\text{ MiB}$** (lớn gấp $85\times$).

<!--en:fc378388-->
::: {.slide title="Đo bộ nhớ và thời gian chạy bậc hai thực tế trên GPU"}

<!--en:05c5a477-->
[Đo hiệu năng thực nghiệm]{.kicker}

<!--en:25e85e8e-->
Đo bộ nhớ tạm đỉnh (`d2l.peak_memory`) cùng thời gian thực thi thực tế (`d2l.Benchmark`) trên một đầu `float32` ($d_h = 64$) xác nhận mức tiêu thụ khớp đúng $8n^2$ byte và thời gian chạy nhảy vọt gấp $4\times$ sau mỗi lần nhân đôi $n$ kể từ mốc $n \ge 8{,}192$:

<!--en:8f6533fb-->
::: {.slide title="Vì sao softmax ngây thơ tưởng như bắt buộc phải duyệt hai lượt"}

<!--en:04fd6f49-->
[Nút thắt duyệt hai lượt]{.kicker}

<!--en:28225dbf-->
- **Cần biết trước hai thống kê toàn cục:** Softmax ổn định số học tiêu chuẩn đòi hỏi cực đại toàn hàng $m = \max_j a_j$ và mẫu số $s = \sum_j \exp(a_j - m)$ trước khi có thể nhân trọng số với bất kỳ giá trị $\mathbf{v}_j$ nào.

<!--en:6042461a-->
- **Vì sao bắt buộc phải trừ $m$?** Nếu không trừ đi $m$, hàm $\exp(a_j)$ tràn số ở `float16` ngay khi $a_j \approx 11.09$ và tràn ở `float32` khi $a_j \approx 88.7$.

<!--en:51bfce1e-->
- **Ý tưởng cốt lõi của thuật toán trực tuyến:** Duyệt khóa theo từng khối và *nhân co giãn lại* các tổng tích lũy mỗi khi khối mới xuất hiện cực đại lớn hơn $m' > m$.

<!--en:61aea113-->
::: {.slide title="Xây dựng công thức softmax trực tuyến theo khối"}

<!--en:3fefa837-->
[Hệ thức truy hồi softmax trực tuyến]{.kicker}

<!--en:1080ebdb-->
- **Ba thống kê cuốn chiếu cho mỗi truy vấn:** Cực đại tạm thời $m$, tổng chưa chuẩn hóa $s = \sum_j e^{a_j - m}$ và đầu ra chưa chuẩn hóa $\mathbf{o} = \sum_j e^{a_j - m}\mathbf{v}_j$.

<!--en:fd64fed4-->
- **Quy tắc cập nhật khi thêm khối mới:**
  $$m' = \max\!\big(m, \max_j a_j\big), \quad s' = s\,e^{m - m'} + \sum_j e^{a_j - m'}$$
  $$\mathbf{o}' = \mathbf{o}\,e^{m - m'} + \sum_j e^{a_j - m'}\mathbf{v}_j$$

<!--en:3c47feb3-->
- **Đầu ra chính xác tuyệt đối:** Sau khi đi hết mọi khối, $\mathbf{o} / s = \mathrm{softmax}(\mathbf{a})\mathbf{V}$.

<!--en:93cef56d-->
::: {.slide title="Ví dụ tính từng bước: softmax trực tuyến qua hai khối"}

<!--en:2d3436d4-->
[Vết tính số học từng bước]{.kicker}

<!--en:01f5d34b-->
- **Khối 1 (điểm số $1, 3$):** Đặt $m_1 = 3$ và $s_1 = e^{-2} + e^0 \approx 1.1353$.

<!--en:e9ce6919-->
- **Khối 2 (điểm số $5, 2$):** Cập nhật cực đại lên $m_2 = \max(3, 5) = 5$, co giãn $s_1$ với hệ số $e^{3-5} = e^{-2}$ rồi cộng thêm $e^0 + e^{-3}$ để đạt $s_2 \approx 1.2034$.

<!--en:cc2c9131-->
- **Tính kết hợp và giao hoán:** Đổi sang xử lý khối 2 trước khối 1 sẽ giữ nguyên $m = 5$ ($e^{m-m'} = 1$) và thu về chính xác cùng giá trị tổng $1.2034$.

<!--en:2e6d6ac2-->
::: {.slide title="Hình dung bộ nhớ quét theo dải của softmax trực tuyến"}

<!--en:3e8c1625-->
[Bộ nhớ làm việc tuyến tính]{.kicker}

<!--en:484eb9dd-->
- **Mỗi lúc chỉ giữ một dải:** Thay vì dựng ma trận điểm số cỡ $n \times n$, ta chỉ cấp phát một dải điểm số cỡ $n \times c$ ứng với khối $c$ khóa đang xét.

<!--en:928ee460-->
- **Trạng thái cuốn chiếu phía truy vấn:** Đi kèm dải đó, ta lưu $\mathbf{m} \in \mathbb{R}^{n \times 1}$, $\mathbf{s} \in \mathbb{R}^{n \times 1}$ và $\mathbf{O} \in \mathbb{R}^{n \times d_v}$ (tổng cộng chỉ $O(n d_v)$ số thực).

<!--en:3b03e140-->
- **Cắt giảm bộ nhớ:** Bộ nhớ điểm số đỉnh hạ từ $O(n^2)$ xuống $O(nc)$, tức **tuyến tính theo $n$** khi kích thước khối $c$ cố định.

<!--en:aa244c06-->
![Softmax trực tuyến quét một dải n × c qua các khối khóa trong khi cập nhật m, s và O.](../img/mdl-attention-online-softmax.svg){.nostretch width=100%}

<!--en:4bd9c37f-->
::: {.slide title="Lập trình chú ý nhân quả chia khúc"}

<!--en:a4fbb6b9-->
[Lập trình mã nguồn]{.kicker}

<!--en:4a8689ba-->
Hàm tham chiếu `causal_attention` dựng đầy đủ ma trận điểm số cỡ $n \times n$; đây là đường cơ sở chuẩn mà mọi nhân tăng tốc đều phải khớp kết quả:

<!--en:0fd25624-->
::: {.slide title="Lập trình chú ý nhân quả chia khúc (tiếp)"}

<!--en:a4fbb6b9-2-->
[Lập trình mã nguồn]{.kicker}

<!--en:f976b9ab-->
Che mặt nạ bằng `finfo(dtype).min` thay vì $-\infty$ giúp các khối bị che kín hoàn toàn không rơi vào phép tính vô định $-\infty - (-\infty) = \mathrm{NaN}$:

<!--en:aead7d3a-->
::: {.slide title="Kiểm chứng tính chính xác và mức tăng bộ nhớ tuyến tính"}

<!--en:478ce0c3-->
[Đo đối chiếu chia khúc so với ma trận đầy đủ]{.kicker}

<!--en:261bbdbb-->
- **Chính xác tới ngưỡng sai số máy:** Tại $n = 2{,}048, d_h = 64$, `chunked_attention` khớp với `causal_attention` trong phạm vi $\sim 10^{-7}$ (sai số làm tròn `float32`):

<!--en:78fb2402-->
- **Bộ nhớ bậc hai $\to$ tuyến tính:** Tại $n = 16{,}384$, chú ý dựng đủ ma trận tiêu tốn $2{,}048\text{--}2{,}308\text{ MiB}$ ($>2\text{ GiB}$), trong khi `chunked_attention` ($c = 512$) chỉ dùng $\approx 36\text{--}132\text{ MiB}$ (giảm $>17\times$).

<!--en:dd7ffd54-->
::: {.slide title="Nút thắt phần cứng: HBM ngoài chip so với SRAM trên chip GPU"}

<!--en:8b98d8a8-->
[Phân cấp bộ nhớ GPU]{.kicker}

<!--en:f8d7fed5-->
- **Nhân Tensor so với HBM:** Một GPU thực thi $\sim 165$–$1{,}000\text{ TFLOP/s}$ số học ma trận 16-bit, trong khi bộ nhớ thiết bị ngoài chip chỉ truyền được $\sim 1.0\text{ TB/s}$ (GDDR6X trên RTX 4090) đến $3.35\text{ TB/s}$ (HBM trên H100): tương đương cần $\sim 164$ FLOP trên mỗi byte truyền qua bộ nhớ trên RTX 4090. Ta gọi chung cả hai loại là HBM.

<!--en:c858d87b-->
- **SRAM ngay trên chip (hàng chục $\text{TB/s}$):** Các thanh ghi và bộ nhớ L1/dùng chung nhanh hơn bộ nhớ ngoài chip cả bậc độ lớn nhưng tổng dung lượng chỉ vỏn vẹn $\sim 0.1\text{ GB}$.

<!--en:f69776af-->
- **Vì sao chia khúc bằng vòng lặp Python vẫn chậm:** Phát các nhân rời rạc khiến mỗi dải cỡ $n \times c$ vẫn bị đọc ghi qua lại xuống HBM tốc độ thấp.

<!--en:2cffb5e2-->
::: {.slide title="Cường độ số học của phép chú ý ngây thơ"}

<!--en:7a3f7d8a-->
[Phân tích mô hình roofline]{.kicker}

<!--en:2ed823a4-->
- **Bốn lượt truy cập HBM trên $n^2$ số thực:** Chú ý ngây thơ ghi $\mathbf{S}$ xuống HBM, đọc $\mathbf{S}$ lên tính softmax, ghi $\mathbf{A}$ xuống HBM rồi lại đọc $\mathbf{A}$ lên nhân với $\mathbf{V}$.

<!--en:4b5e2b29-->
- **Cường độ số học thấp:**
  $$\textrm{Intensity} \;\xrightarrow{n \to \infty}\; \frac{d_h + d_v}{4}\;\textrm{FLOPs/byte (fp16)}$$

<!--en:89f5080f-->
- **Rơi sâu vào vùng giới hạn bởi bộ nhớ:** Với $d_h = d_v = 64$ ở định dạng FP16, cường độ số học chỉ đạt $32\text{ FLOPs/byte}$ – thấp xa so với điểm gờ $\sim 164\text{ FLOPs/byte}$ của RTX 4090.

<!--en:35fa42c4-->
::: {.slide title="FlashAttention: chia ô truy vấn và khóa ngay trong SRAM"}

<!--en:fbf0f657-->
[Gộp nhân có nhận biết vào/ra]{.kicker}

<!--en:fb37b88c-->
- **Triệt tiêu hoàn toàn lưu lượng điểm số qua HBM:** FlashAttention nạp một ô truy vấn $\mathbf{Q}_i$ cùng $(m_i, s_i, \mathbf{O}_i)$ vào SRAM trên chip, lần lượt kéo luồng các ô $(\mathbf{K}_j, \mathbf{V}_j)$ từ HBM đi qua và chỉ ghi kết quả chuẩn hóa $\mathbf{O}_i / s_i$ xuống HBM đúng một lần.

<!--en:60b5f14f-->
- **Cận lưu lượng HBM:** Chọn kích thước ô tối đa $b \propto M / d_h$ cắt giảm lưu lượng HBM bậc hai từ $4n^2$ xuống còn $\Theta(n^2 d_h^2 / M)$ số thực.

<!--en:38412659-->
- **Tính lại lượt truyền ngược với bộ nhớ $O(n)$:** Chỉ lưu $\ell_i = m_i + \log s_i$ ($1$ số thực/truy vấn) rồi tính lại $\alpha_{ij} = \exp(a_{ij} - \ell_i)$ ngay trên chip trong lúc lan truyền ngược.

<!--en:e59d5454-->
::: {.slide title="Đo hiệu năng nhân hợp nhất FlashAttention so với chú ý ngây thơ" except="jax"}

<!--en:9e2a9d20-->
[Mã nguồn và tăng tốc thời gian thực]{.kicker}

<!--en:4bd9411a-->
Ta đo đối chiếu `causal_attention` với nhân FlashAttention gộp sẵn của framework trên $B = 2$ chuỗi, $H = 8$ đầu, $d_h = 64$ và $n = 8{,}192$ ở định dạng `float16`:

<!--en:28347c77-->
::: {.slide title="Đo hiệu năng nhân hợp nhất FlashAttention so với chú ý ngây thơ" only="jax"}

<!--en:9e2a9d20-2-->
[Mã nguồn và tăng tốc thời gian thực]{.kicker}

<!--en:5d907989-->
Ta đo đối chiếu `causal_attention` với nhân FlashAttention gộp sẵn của framework. Vì nhân cuDNN gộp yêu cầu thứ tự trục (batch, độ dài, số đầu, độ rộng) nên hàm bọc hoán đổi trục ở chiều vào và chiều ra:

<!--en:d293a506-->
::: {.slide title="Đo hiệu năng nhân hợp nhất FlashAttention so với chú ý ngây thơ (tiếp)" only="jax"}

<!--en:9e2a9d20-3-->
[Mã nguồn và tăng tốc thời gian thực]{.kicker}

<!--en:3bba3560-->
Bấm giờ cả ba phương án trên $B = 2$ chuỗi, $H = 8$ đầu, $d_h = 64$ và $n = 8{,}192$ ở định dạng `float16`:

<!--en:e2db3b81-->
::: {.slide title="Phân tích nguồn gốc tăng tốc của nhân hợp nhất và bỏ qua ô nhân quả"}

<!--en:68dd96c9-->
[Mổ xẻ kết quả đo hiệu năng]{.kicker}

<!--en:19d334b2-->
Đặt cạnh nhau ba cấu hình `naive`, `fused` (có mặt nạ nhân quả) và `fused, no mask` giúp tách bạch hai nguồn tăng tốc hoàn toàn khác nhau:

<!--en:6d83682e-->
- **1. Xóa bỏ lưu lượng điểm số qua HBM (`naive` $\to$ `fused, no mask`):** Cắt bộ nhớ tạm đỉnh từ $\sim 4{,}096\text{ MiB}$ ($16 \times 4n^2$ byte) xuống chỉ còn một bội số nhỏ của tensor đầu ra $16\text{ MiB}$ (giảm bộ nhớ $> 80\times$), đồng thời tăng tốc thời gian chạy gấp nhiều lần nhờ vận hành sát đỉnh thông lượng nhân Tensor ($2.7 \times 10^{11}\text{ FLOPs}$).

<!--en:b50ce8b4-->
- **2. Bỏ qua các ô mặt nạ nhân quả (`fused, no mask` $\to$ `fused`):** Vì mặt nạ nhân quả triệt tiêu mọi phần tử nằm phía trên đường chéo chính ($j > i$), nhân chia ô bỏ qua hoàn toàn nửa tam giác trên gồm toàn ô rỗng mà không tốn công tính chúng.

<!--en:7a45ae72-->
- **Vì sao bỏ qua ô nhân quả tăng tốc $\sim 1.5\times$ thay vì đúng $2\times$:** Các ô nằm vắt ngang đường chéo $j = i$ vẫn phải áp mặt nạ theo từng phần tử, cộng thêm chi phí cân bằng tải nhỏ khi lập lịch các khối luồng qua những hàng nhân quả có độ dài khác nhau.

<!--en:25efbe7f-->
::: {.slide title="Nhân hợp nhất giải quyết được gì – và phần nào vẫn còn O(n²)"}

<!--en:ad5ae2a9-->
[Góc nhìn kiến trúc]{.kicker}

<!--en:a3855349-->
- **Những gì FlashAttention giải quyết triệt để:** Xóa bỏ hai ma trận điểm số và trọng số bậc $\Theta(n^2)$ trên HBM, kéo bộ nhớ nháp đỉnh về $\Theta(n d_h)$ và hạ lưu lượng HBM xuống $\Theta(n^2 d_h^2 / M)$.

<!--en:7eb39658-->
- **Những gì vẫn giữ bậc $\Theta(n^2)$:** Tổng số phép toán số học FLOP vẫn tăng theo $\Theta(n^2 d)$, và bộ nhớ đệm KV lúc giải mã tự hồi quy vẫn phình theo $O(n d)$ – tạo động lực ra đời **cửa sổ trượt** và **chú ý tuyến tính** (§{sec_windowed-linear-attention}).

<!--en:142a7c07-->
::: {.slide title="Kiểm tra khái niệm: softmax trực tuyến và lưu lượng bộ nhớ"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:e0943ca8-->
Hãy giải ba câu hỏi về hệ thống và thuật toán dưới đây:

<!--en:b7e59a4f-->
1. **Khôi phục trọng số bằng log-tổng-mũ ở lượt truyền ngược:** Sau khi khối cuối cùng của softmax trực tuyến cho ra $(m, s, \mathbf{o})$, làm thế nào lượt truyền ngược khôi phục chính xác trọng số softmax $\alpha_j$ của khóa thứ $j$ chỉ từ điểm số $a_j$ và một số vô hướng duy nhất đã lưu $\ell = m + \log s$?

<!--en:a32b4380-->
2. **Tràn số float16 khi bỏ cực đại cuốn chiếu:** Trong kiểu `float16` (giá trị hữu hạn lớn nhất $65{,}504 \approx e^{11.09}$), chuyện gì xảy ra nếu bạn cộng dồn trực tiếp $\sum_j e^{a_j}$ mà không trừ cực đại tạm thời $m$ khi gặp một điểm số sau chia tỷ lệ đạt $a_j = 12$?

<!--en:c41e15d9-->
3. **Kích thước ô so với độ rộng đầu chú ý:** Dựa theo cận lưu lượng HBM $\Theta(n^2 d_h^2 / M)$ của FlashAttention với dung lượng SRAM trên chip là $M$, việc nhân đôi độ rộng mỗi đầu từ $d_h = 64$ lên $d_h = 128$ (giữ cố định tổng độ rộng $d$) tác động ra sao tới kích thước ô tối đa $b$ và tổng lưu lượng HBM?

<!--en:7d30ecd2-->
::: {.slide title="Kiểm tra khái niệm: softmax trực tuyến và lưu lượng bộ nhớ (đáp án)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:152111f6-->
1. **$\alpha_j = \exp(a_j - \ell)$**, bởi $\exp(a_j - m - \log s) = \exp(a_j - m) / s = \alpha_j$, chỉ tốn đúng $1$ số thực cho mỗi truy vấn thay vì phải lưu cặp $(m, s)$ hay toàn bộ $n$ trọng số.

<!--en:ac9cb8c1-->
2. **Tràn số ngay lập tức thành `inf`**, kéo theo phép chia chuẩn hóa đầu ra thành `inf / inf = NaN`. Duy trì $m$ đảm bảo $a_j - m' \le 0$ nên mọi lũy thừa đều nằm gọn trong nửa khoảng $(0, 1]$.

<!--en:d023f6f7-->
3. **Kích thước ô $b \le M / (4d_h)$ giảm đi một nửa**, buộc phải duyệt qua $\mathbf{K}, \mathbf{V}$ gấp đôi số lượt khiến lưu lượng HBM bậc hai trên mỗi đầu tăng gấp $4\times$; vì tổng độ rộng $d$ cố định nên số lượng đầu giảm một nửa, dẫn tới tổng lưu lượng HBM toàn tầng tăng gấp đôi.

<!--en:9ef04be0-->
::: {.slide title="Tóm tắt: chi phí tính toán của cơ chế chú ý"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:4f2a98da-->
- **Bức tường HBM bậc $O(n^2)$:** Chú ý ngây thơ cấp phát $8n^2$ byte mỗi đầu ($128\text{ GiB}$ tại $n = 128\text{K}$) và bị nghẽn nặng ở băng thông HBM.

<!--en:2d71fd16-->
- **Truy hồi softmax trực tuyến:** Cập nhật cuốn chiếu $(m, s, \mathbf{o})$ chỉ trong một lượt duyệt luồng nhờ phép nhân co giãn $e^{m - m'}$.

<!--en:c71d304e-->
- **Chia ô trong FlashAttention:** Gộp liền mạch $\mathbf{Q}\mathbf{K}^\top$, softmax và $\mathbf{P}\mathbf{V}$ ngay trong SRAM trên chip với bộ nhớ HBM bậc $\Theta(n)$ đồng thời bỏ qua các ô nhân quả tam giác trên rỗng.
