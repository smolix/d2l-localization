<!--en:e79c11de-->
# Mô hình không gian trạng thái

<!--en:2ee9485f-->
Một ký ức nên tồn tại trong bao lâu? Chủ ngữ của một câu chỉ cần thiết trong vài từ, chủ đề của một đoạn văn kéo dài vài trăm từ, còn danh tính một nhân vật tiểu thuyết phải xuyên suốt cả cuốn sách. Về nguyên lý, mô hình minGRU của :numref:`sec_linear-recurrence` có thể học bất kỳ thang thời gian nào trong số đó, nhưng các cổng của nó lại xuất phát gần $\sigma(0) = 1/2$ (chu kỳ bán rã chỉ một bước). Việc giữ một ký hiệu qua 1000 bước đòi hỏi hệ số suy giảm gần $0.999$ (chu kỳ bán rã 693 bước), trong khi gradient truyền ngược 1000 bước qua các mức suy giảm khởi đầu bằng $1/2$ sẽ co nhỏ đi $2^{-1000}$ lần, tràn dưới về đúng số không ở độ chính xác đơn. Hơn nữa, khởi tạo cổng đồng đều cũng không cung cấp sẵn cho mỗi kênh một ngân hàng đa dạng các thang thời gian ngay từ đầu.

<!--en:74f4035f-->
Các hệ động lực thời gian liên tục mang lại cách tham số hóa tự nhiên cho sự suy giảm đa thang thời gian. Một *mô hình không gian trạng thái* (state space model – SSM) coi bộ nhớ của mỗi kênh là một ngân hàng gồm các phương trình vi phân tuyến tính thời gian liên tục mang những tốc độ suy giảm khác nhau, được lấy mẫu ở cỡ bước rời rạc $\Delta$. Phép rời rạc hóa hệ thống tạo ra một hệ thức truy hồi tuyến tính với mức suy giảm mỗi bước bằng tích giữa tốc độ trạng thái và cỡ bước của kênh, cho phép ta khởi tạo một phổ chu kỳ bán rã trải rộng trước khi bắt đầu huấn luyện, trang bị đồng thời $N$ thang thời gian cho mỗi kênh và tính song song động lực học bất biến thời gian dưới dạng tích chập nhân quả thông qua biến đổi FFT. Dưới đây chúng ta suy dẫn phép rời rạc hóa giữ bậc không chính xác, lập trình tầng đường chéo S4D của :citet:`Gu.Gupta.Goel.Re.2022` và kiểm nghiệm trên bài toán truy hồi có trễ 1000 bước xem liệu khởi tạo đa thang thời gian có phải là thành phần then chốt quyết định bộ nhớ tầm xa hay không.

<!--en:3e48283b-->
## Từ thời gian liên tục đến hệ thức truy hồi

<!--en:527c09ea-->
### Động lực học thời gian liên tục

<!--en:e642048b-->
Hãy bắt đầu với một trạng thái vô hướng $h(t)$ suy giảm ở tốc độ $\lambda$ dưới tác động của tín hiệu đầu vào $x(t)$:

<!--en:6c79490d-->
Khi $x(t) = 0$, nghiệm của phương trình là $h(t) = e^{\lambda t} h(0)$. Tính ổn định đòi hỏi $\lambda < 0$ để $h(t)$ suy giảm theo hàm mũ (tại $\lambda = -1$, còn lại tỷ lệ $e^{-1} \approx 0.37$ sau một đơn vị thời gian liên tục), ngược lại nếu $\lambda > 0$ nghiệm sẽ tăng không giới hạn. Điểm mấu chốt là $\lambda$ biểu thị tốc độ suy giảm *trên một đơn vị thời gian liên tục*, chứ không phải trên một bước token.

<!--en:99e10c8a-->
Một *mô hình không gian trạng thái* (SSM) tổng quát hóa :eqref:`eq_ssm_scalar` lên vector trạng thái $N$ chiều $\mathbf{h}(t) \in \mathbb{R}^N$ nhận đầu vào dẫn động vô hướng $x(t)$ và chiếu ra đầu ra vô hướng $y(t)$:

<!--en:f3fe1487-->
trong đó $\mathbf{B} \in \mathbb{R}^N$ chiếu đầu vào vào không gian trạng thái, *ma trận trạng thái* $\mathbf{A} \in \mathbb{R}^{N \times N}$ chi phối sự tiến hóa của trạng thái, $\mathbf{C} \in \mathbb{R}^{1 \times N}$ đọc trạng thái ra đầu ra và $D \in \mathbb{R}$ là kết nối tắt trực tiếp.

<!--en:2ff4dddd-->
Ta giới hạn $\mathbf{A} = \textrm{diag}(\lambda_1, \ldots, \lambda_N)$ là ma trận đường chéo, đưa :eqref:`eq_ssm_cont` về $N$ bản sao độc lập của :eqref:`eq_ssm_scalar` tiến hóa ở các tốc độ $\lambda_1, \ldots, \lambda_N$ rồi được tổ hợp tuyến tính qua $\mathbf{C}$. Trong khi ma trận $\mathbf{A}$ dày đặc tốn $O(N^2)$ mỗi bước và $O(N^3)$ cho mỗi phép kết hợp trong quét song song, ma trận $\mathbf{A}$ đường chéo chỉ tốn $O(N)$ phép toán vô hướng. Trên trường số phức, hầu hết mọi ma trận đều chéo hóa được và hai phép chiếu $\mathbf{B}, \mathbf{C}$ tự hấp thụ phép đổi cơ sở theo vector riêng, nên cấu trúc đường chéo hầu như không hy sinh chút năng lực biểu diễn nào :cite:`Gu.Gupta.Goel.Re.2022`. Việc dùng các tốc độ *thực* $\lambda_n < 0$ đánh đổi các mode dao động tuần hoàn ($\lambda = -\alpha + i\omega$, sẽ khám phá trong phần bài tập) để lấy số học hoàn toàn trên số thực.

<!--en:53018e88-->
Một tầng SSM xử lý chuỗi đầu vào $d$ chiều bằng cách chạy độc lập một hệ $N$ trạng thái như vậy trên từng tọa độ (*kênh*), tạo ra tổng trạng thái toàn tầng gồm $d \times N$ con số, lớn gấp $N$ lần so với mô hình minGRU có độ rộng $d$.

<!--en:4dd71554-->
### Rời rạc hóa

<!--en:964492d5-->
Để áp dụng :eqref:`eq_ssm_cont` lên chuỗi token rời rạc, ta lấy mẫu hệ thống theo từng khoảng có cỡ bước $\Delta$, sao cho bước thứ $t$ ứng với thời điểm liên tục $t\Delta$. Giữ đầu vào không đổi ở giá trị $x_t$ suốt trên nửa khoảng $((t-1)\Delta, t\Delta]$ (giả thiết *giữ bậc không*, hay ZOH) cho phép lấy tích phân chính xác :eqref:`eq_ssm_scalar`. Vì $\frac{\textrm{d}}{\textrm{d}t}(h + x_t/\lambda) = \lambda(h + x_t/\lambda)$, trạng thái tịnh tiến $h + x_t/\lambda$ suy giảm đi một thừa số $e^{\Delta\lambda}$ qua một bước: $h_t + x_t/\lambda = e^{\Delta\lambda}(h_{t-1} + x_t/\lambda)$. Biến đổi lại ta thu được hệ thức truy hồi tuyến tính rời rạc chính xác:

<!--en:7e0658bd-->
Khi $\lambda = -1$, ta có $\bar{b} = 1 - \bar{a}$, nên :eqref:`eq_zoh` trở thành tổ hợp lồi $h_t = \bar{a}\, h_{t-1} + (1 - \bar{a})\, x_t$, trùng khít với công thức cập nhật của GRU tối giản (:numref:`subsec_mingru`) với $\bar{a} = e^{-\Delta}$ đóng vai trò cổng cập nhật. Cỡ bước $\Delta$ trực tiếp điều khiển độ dài bộ nhớ: tại $\lambda = -1$, $\Delta = 0.01$ cho $\bar{a} = 0.990$ (chu kỳ bán rã 69 bước), $\Delta = 0.1$ cho $\bar{a} = 0.905$ (chu kỳ bán rã 7 bước) và $\Delta = 1$ cho $\bar{a} = 0.37$.

<!--en:3b561892-->
Tham số hóa $\lambda = -e^\theta < 0$ và $\Delta > 0$ đảm bảo $\bar{a} = e^{\Delta\lambda} \in (0, 1)$, giống hệt như một cổng sigmoid. Điểm mới nằm ở cấu trúc phân tích nhân tử của chu kỳ bán rã $\ln 2 / (\Delta|\lambda|)$ (:numref:`fig_ssm_discretization`): $N$ tốc độ $\lambda_1, \ldots, \lambda_N$ trải các trạng thái của một kênh ra nhiều thang thời gian tương đối khác nhau, trong khi cỡ bước kênh duy nhất $\Delta$ co hoặc giãn đồng thời cả $N$ thang thời gian đó cùng lúc.

<!--en:ef08f5bb-->
![Phép giữ bậc không biến tốc độ thực $\lambda < 0$ thành hệ số suy giảm mỗi bước $\bar{a} = e^{-\Delta|\lambda|}$, chỉ phụ thuộc vào tích $\Delta|\lambda|$. Các nhãn ghi chu kỳ bán rã tính theo số bước, $\ln 2 / (\Delta|\lambda|)$. Dải tô bóng là miền mà phép khởi tạo S4D bao phủ, với $\Delta$ nằm giữa 0.001 và 0.1 còn $|\lambda|$ nằm giữa 1 và 16.](../img/mdl-modernrnn-discretization.svg)

<!--en:a8e4daf6-->
Đối với ma trận đường chéo $\mathbf{A}$, phép ZOH áp dụng theo từng phần tử: $\bar{a}_n = e^{\Delta \lambda_n}$ và $\bar{b}_n = (e^{\Delta \lambda_n} - 1) b_n / \lambda_n$ (được tính qua hàm `expm1` nhằm tránh triệt tiêu số học thảm khốc khi $\Delta\lambda_n$ rất nhỏ; về hàm mũ ma trận dày đặc $\bar{\mathbf{A}} = e^{\Delta\mathbf{A}}$, xem :numref:`subsec_mdl-ode-driven-linear`).

<!--en:775ff312-->
Mô hình S4D giá trị thực khởi tạo $\lambda_n = -n$ với $n = 1, \ldots, N$ (đường chéo của ma trận chiếu HiPPO Legendre :cite:`Gu.Dao.Ermon.ea.2020`) và rút cỡ bước $\Delta$ của từng kênh theo phân phối log-đều từ đoạn $[0.001, 0.1]$. Với $N = 16$, các chu kỳ bán rã ban đầu trải rộng từ dưới nửa bước ($\Delta = 0.1, \lambda = -16$) tới tận 693 bước ($\Delta = 0.001, \lambda = -1$), phủ kín dải tô bóng trong :numref:`fig_ssm_discretization` ngay trước khi thực hiện bước cập nhật gradient đầu tiên.

<!--en:cce5006f-->
### Dạng tích chập

<!--en:b85c3a7c-->
Khi $\bar{a}_n$, $\bar{b}_n$ và $\mathbf{C}$ không thay đổi theo vị trí token $t$, hệ thống là *tuyến tính bất biến theo thời gian* (linear time-invariant – LTI). Khai triển :eqref:`eq_zoh` từ $\mathbf{h}_0 = \mathbf{0}$ cho thấy trạng thái thứ $n$ tích lũy tổng $\sum_{k \ge 0} \bar{a}_n^k \bar{b}_n x_{t-k}$, rồi phép đọc ra $\mathbf{C}$ cộng gộp cả $N$ trạng thái thành một phép *tích chập nhân quả* duy nhất:

<!--en:119e6caa-->
Đáp ứng xung của mỗi kênh $\mathbf{K} = (K_0, K_1, \ldots)$ là tổ hợp tuyến tính của $N$ hàm mũ suy giảm. Vì thế, một mô hình SSM bất biến thời gian có ba góc nhìn hoàn toàn tương đương (:numref:`fig_ssm_views`):

<!--en:bed05dd0-->
1. **Phương trình vi phân thường (ODE) thời gian liên tục**, nơi các tham số quy định tốc độ suy giảm và cỡ bước;

<!--en:1fc07a07-->
2. **Hệ thức truy hồi rời rạc**, được dùng lúc sinh tự hồi quy với thời gian và trạng thái bậc $O(1)$ trên mỗi token;

<!--en:51f52739-->
3. **Phép tích chập nhân quả**, được tính song song trên toàn bộ $T$ vị trí lúc huấn luyện chỉ với khối lượng $O(T \log T)$ nhờ biến đổi Fourier nhanh (FFT). S4 :cite:`Gu.Goel.Re.2022` chính là mô hình đã dùng góc nhìn tích chập này để giải quyết chuẩn đánh giá Path-X dài 16 384 bước. Lưu ý rằng góc nhìn tích chập đòi hỏi động lực học bất biến theo thời gian, trong khi phép quét song song của :numref:`sec_linear-recurrence` vẫn hoạt động ngay cả khi hệ số suy giảm biến thiên theo từng token.

<!--en:615bdadf-->
![Ba dạng biểu diễn của cùng một mô hình không gian trạng thái. Trái: trạng thái thời gian liên tục phản ứng trước một xung đầu vào. Giữa: hệ rời rạc hóa là một hệ thức truy hồi tuyến tính chạy mỗi token một bước. Phải: khi khai triển ra, chính hệ thống đó là một phép tích chập nhân quả có hạt nhân bằng đáp ứng trước một xung đơn lẻ.](../img/mdl-modernrnn-ssm-views.svg)

<!--en:fce48777-->
### Thang thời gian và các hạt nhân học được

<!--en:f87a2adf-->
Một mô hình SSM đường chéo đa trạng thái bổ sung thêm được điều gì vượt lên trên việc đơn thuần đặt hệ số điều chỉnh cổng ban đầu của minGRU khớp với tốc độ suy giảm của S4D? Thứ nhất, cỡ bước đơn lẻ $\Delta$ trên mỗi kênh co giãn đồng thời cả $N$ thang thời gian cùng nhau, cơ chế mà :numref:`sec_mamba` sẽ biến thành phụ thuộc đầu vào. Thứ hai, việc tổ hợp $N$ trạng thái qua phép đọc $\mathbf{C}$ cho phép mỗi kênh nhào nặn một hạt nhân $K_k = \sum_{n=1}^N c_n \bar{a}_n^k \bar{b}_n$ là tổng của $N$ hàm mũ thay vì chỉ một đường suy giảm đơn điệu duy nhất.

<!--en:cb864c26-->
Tổng của $N$ hàm mũ thực có thể xấp xỉ sát đến mức nào một hạt nhân trễ không đơn điệu? Giả sử một kênh cần đọc đầu vào từ cách đó 20 bước: hoặc dưới dạng một gai nhọn ($K_{20} = 1$, bằng không ở mọi vị trí khác) hoặc dưới dạng một gò Gauss trơn quanh độ trễ 20. Một trạng thái đơn lẻ ($N = 1$) luôn đạt đỉnh ngay tại độ trễ $0$. Dưới đây ta khớp trọng số đọc ra $\mathbf{c}$ của $N \in \{1, 4, 16\}$ trạng thái (tại các tốc độ S4D $\lambda_n = -n$ và cố định $\Delta = 0.05$) bằng bình phương tối thiểu, đồng thời kiểm tra cả sai số dư tương đối $\|\mathbf{K} - \textrm{target}\| / \|\textrm{target}\|$ lẫn biên độ trọng số đọc cần thiết $|\mathbf{c}|_\infty$.

<!--en:6c5e8e17-->
Với $N = 1$, hạt nhân đạt đỉnh ngay tại độ trễ 0 nên bỏ lỡ cả hai mục tiêu. Với $N = 16$, đỉnh dịch sang đúng độ trễ 20 và khớp được gò trơn tới sai số tương đối 0.03, trong khi gai nhọn vẫn bị xấp xỉ rất kém (sai số 0.89). Thế nhưng hãy nhìn cột `|c|`: để đạt được nghiệm khớp đó bằng các hàm mũ thực, trọng số đọc ra phải phình lên cỡ $10^{11}$ với dấu đan xen triệt tiêu lẫn nhau sát sao, bởi hệ các hàm mũ thực $e^{-n\Delta k}$ có số điều kiện cực kỳ xấu khi làm cơ sở biểu diễn. Hạ gradient xuất phát từ các trọng số cỡ đơn vị không thể nào vươn tới sự triệt tiêu tinh vi như vậy, nên hạt nhân của các SSM giá trị thực trên thực tế vẫn là những phép lấy trung bình rộng trên các cửa sổ thời gian (ngược lại, các tốc độ phức có dao động $\lambda = -\alpha + i\omega$ cung cấp một hệ cơ sở trực giao kiểu Fourier; xem Bài tập 3).

<!--en:8b3a515e-->
## Tầng không gian trạng thái đường chéo

<!--en:8533ca20-->
### Tầng S4D

<!--en:68f9d1f9-->
Tầng `S4D` duy trì $N$ trạng thái thực cho mỗi kênh trong số $d$ kênh của nó. Tầng này tham số hóa các tốc độ dưới dạng $\lambda_n = -e^{\theta_n} < 0$ (`log_neg_rate`) và cỡ bước thông qua `log_dt`, cố định $\mathbf{B} = \mathbf{1}$ (vì chỉ tích $b_n c_n$ mới đi vào :eqref:`eq_ssm_kernel` trong khi $\mathbf{C}$ là tham số học được), rồi tính $(\bar{\mathbf{a}}, \bar{\mathbf{b}})$ trong phương thức `discretize` theo :eqref:`eq_zoh`.

<!--en:25cd3c62-->
Trong quá trình huấn luyện, lượt lan truyền xuôi tạo hạt nhân độ dài $T$ theo :eqref:`eq_ssm_kernel` cho mọi kênh và thực hiện phép tích chập nhân quả thông qua biến đổi FFT độ dài $2T$ có đệm số không (ngăn hiện tượng cuộn vòng tuần hoàn).

<!--en:e7479483-->
Trong quá trình sinh tự hồi quy, phương thức `step` đẩy trạng thái hồi tiếp cỡ $d \times N$ tiến lên từng token một trong thời gian $O(dN)$ và bộ nhớ hằng số.

<!--en:457429a8-->
Hãy kiểm chứng rằng tích chập FFT, phép quét song song `linear_scan` và phép tính tuần tự từng bước `step` khớp nhau trong phạm vi dung sai dấu phẩy động độ chính xác đơn.

<!--en:452fa502-->
Cả ba góc nhìn đều khớp nhau tới sai số $\sim 10^{-7}$. Đối với các tầng LTI, tích chập FFT tránh được việc phải cấp phát tensor trạng thái trung gian bốn chiều cỡ $(B, T, d, N)$ trên toàn batch, mà chỉ cần lưu tensor lũy thừa hạt nhân cỡ $(d, N, T)$.

<!--en:9ba405fa-->
### Truy hồi tầm xa

<!--en:f96efe62-->
Để kiểm tra xem các thang thời gian khởi đầu có chi phối bộ nhớ tầm xa hay không, chúng ta quay lại chuẩn đánh giá truy hồi có trễ của :numref:`sec_lstm` tại các độ trễ $T = 100$ và $T = 1{,}000$ bước, sử dụng các token đệm trống giống hệt nhau (`blank_fillers=True`) để tác vụ kiểm tra thuần túy thời lượng lưu giữ thay vì khả năng lọc theo nội dung (:numref:`sec_mamba`).

<!--en:574f60f4-->
Ta đối chiếu bốn cấu hình tổ hợp chéo giữa kiến trúc tầng và thang thời gian khởi tạo của nó (:numref:`fig_ssm-recall-design`):

<!--en:d46724b2-->
1. **`minGRU` mặc định**, có các cổng xuất phát gần mức $1/2$;

<!--en:f95d7602-->
2. **`S4D` mặc định** ($d = 64, N = 16$, $\Delta \in [0.001, 0.1]$, chu kỳ bán rã lên tới 693 bước);

<!--en:7a3b1b74-->
3. **`S4D, short timescales`**, được khởi tạo với $\Delta \in [0.1, 1.0]$ sao cho không có chu kỳ bán rã ban đầu nào vượt quá 7 bước;

<!--en:eecfeee3-->
4. **`minGRU, S4D timescales`**, có hệ số điều chỉnh cổng cập nhật được khởi tạo qua `init_timescales` sao cho $\sigma(b) = e^{-\Delta}$ với $\Delta \in [0.001, 0.1]$ ($b = -\log(e^\Delta - 1)$), khớp với trạng thái chậm nhất của từng kênh S4D.

<!--en:5fe7d3d1-->
![Bốn cấu hình của thí nghiệm truy hồi tầm xa: hai loại tầng (minGRU và S4D), mỗi loại thử với thang thời gian khởi đầu ngắn và dài. Mỗi ô ghi chu kỳ bán rã chậm nhất lúc mới khởi tạo cùng tỷ lệ giá trị lưu trữ mà trạng thái chậm nhất đó còn giữ được sau độ trễ 1000 bước. Nếu thang thời gian quyết định kết quả thì hai cột sẽ khác nhau; nếu bản thân kiến trúc tầng quyết định thì hai hàng sẽ khác nhau.](../img/mdl-modernrnn-recall-grid.svg)

<!--en:0ccbeca0-->
Ta huấn luyện hai hạt giống ngẫu nhiên cho mỗi mô hình bằng `d2l.train_delayed_recall` (1500 bước Adam với tốc độ học $3 \times 10^{-3}$), đồng thời in ra chu kỳ bán rã chậm nhất $\ln 2 / \min_{d,n}(\Delta|\lambda_n|)$ sau huấn luyện của hai biến thể S4D.

<!--en:c35c7df7-->
Kết quả bám hoàn toàn theo thang thời gian khởi tạo chứ không theo họ kiến trúc tầng: tại $T = 1{,}000$, cả `S4D` lẫn `minGRU, S4D timescales` đều đạt độ chính xác 100% ở mọi lần chạy, trong khi `minGRU` mặc định và `S4D, short timescales` vẫn mắc kẹt ở mức đoán ngẫu nhiên ($0.12$). Hãy chú ý lý do `S4D, short timescales` vẫn thành công tại $T = 100$: dù chu kỳ bán rã ban đầu chậm nhất của nó chỉ là 7 bước, hệ số suy giảm qua 99 bước bằng $e^{-0.1 \times 99} \approx 5 \times 10^{-5}$, vẫn nằm trên ngưỡng chính xác của float32 và cung cấp đủ tín hiệu gradient để Adam kéo giãn chu kỳ bán rã chậm nhất lên mức 100–200 bước. Tuy nhiên, qua 999 bước, $e^{-100} \approx 10^{-44}$ tiêu biến xuống thấp hơn độ chính xác máy, khiến chu kỳ bán rã chậm nhất bị đóng băng mãi gần mức 7 bước.

<!--en:d5817aad-->
Dẫu vậy, động lực học bất biến thời gian mang một điểm mù căn bản: mọi token nằm ở cùng độ trễ $k$ đều nhận đúng một trọng số $K_k$ như nhau, bất kể token đó là ký hiệu then chốt hay chỉ là từ đệm không mang thông tin. Trong :numref:`sec_mamba`, chúng ta kết hợp ngân hàng trạng thái đa thang thời gian của S4D với khả năng chọn lọc phụ thuộc đầu vào bằng cách cho mỗi token tự chọn cỡ bước $\Delta_t$ của riêng mình.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:d59e130a-->
Việc rời rạc hóa mô hình không gian trạng thái đường chéo thời gian liên tục $\mathbf{h}'(t) = \mathbf{A}\mathbf{h}(t) + \mathbf{B}x(t)$ có các tốc độ $\lambda_n < 0$ dưới phép giữ bậc không ở cỡ bước $\Delta$ tạo ra hệ thức truy hồi tuyến tính mang hệ số suy giảm $\bar{a}_n = e^{\Delta\lambda_n}$ và chu kỳ bán rã $\ln 2 / (\Delta|\lambda_n|)$. Khởi tạo $\lambda_n = -n$ và rút $\Delta$ theo phân phối log-đều trên $[0.001, 0.1]$ giúp trang bị cho mỗi kênh của `S4D` một dãy gồm $N$ trạng thái suy giảm hàm mũ có chu kỳ bán rã trải rộng từ dưới 1 bước tới gần 700 bước. Vì các tham số bất biến theo thời gian, `S4D` có thể tính tương đương dưới dạng truy hồi trạng thái $O(1)$ lúc suy luận hoặc dưới dạng tích chập nhân quả thông qua biến đổi FFT lúc huấn luyện. Trên bài toán truy hồi có trễ 1000 bước, việc xuất phát với các hệ số suy giảm thang thời gian dài (dù nằm trong `S4D` hay được chuyển sang hệ số điều chỉnh cổng của `minGRU`) là nhân tố quyết định mở khóa quá trình học, tuy rằng động lực học cố định vẫn chưa thể chủ động phớt lờ các đầu vào không liên quan.

<!--en:2294243a-->
## Bài tập

<!--en:92b9e130-->
1. [code] **Các quy tắc rời rạc hóa.** Phép giữ bậc không chỉ là một trong nhiều cách chuyển :eqref:`eq_ssm_scalar` thành hệ thức truy hồi. Quy tắc Euler tiến dùng $\bar{a} = 1 + \Delta\lambda$, quy tắc Euler lùi dùng $\bar{a} = 1/(1 - \Delta\lambda)$, còn quy tắc song tuyến tính dùng $\bar{a} = (1 +
   \Delta\lambda/2)/(1 - \Delta\lambda/2)$ (:numref:`sec_mdl-stiffness-implicit` khảo sát hai quy tắc Euler dưới góc nhìn bộ giải phương trình vi phân).
    1. Với mỗi quy tắc, hãy tìm miền cỡ bước $\Delta$ sao cho mọi $\lambda < 0$ đều cho $|\bar{a}| < 1$. Quy tắc nào có thể biến một hệ liên tục ổn định thành mất ổn định?
    1. Hãy chứng minh rằng Euler lùi với $\lambda = -1$ cho công thức cập nhật $h_t =
       z h_{t-1} + (1 - z) x_t$ với $z = \sigma(-\log\Delta)$, tức đúng phép pha trộn của một đơn vị GRU có tiền kích hoạt cổng cập nhật bằng âm logarit của cỡ bước.
    1. Hãy mô phỏng đáp ứng của từng quy tắc trước tín hiệu đầu vào hàm nấc đơn vị tại $\lambda = -1$ và $\Delta \in \{0.1, 1, 3\}$, rồi đối chiếu với nghiệm chính xác $1 - e^{-t}$.

<!--en:215647ef-->
1. [code] **Độ trễ và hạt nhân.** Hãy sử dụng `fit_kernel` để nghiên cứu những dạng bộ nhớ nào có thể biểu diễn bằng tổng của $N$ hàm mũ thực.
    1. Hãy khớp một gai đơn vị tại các độ trễ 5, 20 và 50 với $N = 16$ trạng thái và $\Delta = 0.05$. Sai số thay đổi thế nào khi độ trễ tăng lên? Hãy liên hệ câu trả lời của bạn với chu kỳ bán rã của trạng thái chậm nhất và trạng thái nhanh nhất.
    1. Hãy khớp gai tại độ trễ 20 với các cỡ bước $\Delta$ nằm giữa 0.01 và 0.2. Giá trị $\Delta$ nào cho nghiệm khớp tốt nhất? Điều này gợi ý gì về cách một tầng S4D sau huấn luyện nên chọn cỡ bước cho kênh cần lưu bộ nhớ ở một độ dài cụ thể?
    1. Hãy khớp $\mathbf{c}$ bằng hạ gradient xuất phát từ không (dùng Adam trong vài nghìn bước) thay vì giải bình phương tối thiểu trực tiếp. Bạn tiến gần được tới mức nào so với sai số bình phương tối thiểu đối với mục tiêu dạng gò trơn và đối với mục tiêu dạng gai nhọn? Độ lớn trọng số của nghiệm bình phương tối thiểu dự báo trước điều gì?

<!--en:f62ddc7b-->
1. [code] **Các tốc độ phức.** Một trạng thái mang tốc độ phức $\lambda =
   -\alpha + i\omega$ với $\alpha > 0$ vừa suy giảm biên độ vừa quay pha.
    1. Hãy chứng minh rằng phép giữ bậc không cho $\bar{a} = e^{-\alpha\Delta}
       e^{i\omega\Delta}$, và hai trạng thái có tốc độ, trọng số đầu vào cùng trọng số đọc ra liên hợp phức với nhau sẽ đóng góp một hạt nhân giá trị thực $K_k = r\,
       e^{-\alpha\Delta k} \cos(\omega\Delta k + \varphi)$ với $r \ge 0$ và $\varphi$ nào đó. Một cặp trạng thái phức liên hợp như vậy có bao nhiêu tham số thực, và một cặp trạng thái thực có bao nhiêu tham số thực?
    1. Những cặp trạng thái phức như vậy biểu diễn được loại hạt nhân nào mà tốc độ thực không thể biểu diễn? Hãy nghĩ tới một tín hiệu đầu vào lặp lại theo chu kỳ cố định.
    1. Hãy sửa `fit_kernel` để dùng các tốc độ phức $\lambda_m = -1/2 + i\pi
       m$ với $m = 0, \ldots, N-1$ (cách khởi tạo S4D-Lin của :citet:`Gu.Gupta.Goel.Re.2022`) và khớp phần thực của hạt nhân. Đối với gai nhọn tại độ trễ 20, hãy so sánh sai số cùng độ lớn các trọng số với nghiệm khớp dùng tốc độ thực và giải thích sự khác biệt.

<!--en:f23f14ba-->
1. [code] **Tính tích chập bằng biến đổi FFT.** Lượt lan truyền xuôi của `S4D` đệm cả chuỗi đầu vào lẫn hạt nhân lên độ dài $2T$ trước khi biến đổi FFT.
    1. Hãy bỏ bước đệm để phép biến đổi FFT chỉ có độ dài $T$, rồi so sánh đầu ra thu được với kết quả của `step`. Những phần tử đầu ra nào bị sai, và lượng bị cộng lẫn vào chúng là gì?
    1. Độ dài sau đệm ngắn nhất vẫn đảm bảo tính chính xác phép tích chập nhân quả là bao nhiêu? Vì sao các bản lập trình thực tế thường làm tròn độ dài đó lên lũy thừa gần nhất của hai?

<!--en:bb1cffb5-->
[Thảo luận](https://d2l.discourse.group/t/36781)

<!--en:7e974109-->
Mô hình không gian trạng thái có cấu trúc (S4D)<br>**động lực học thời gian liên tục · rời rạc hóa giữ bậc không · bộ ba ODE–truy hồi–tích chập · khởi tạo đa thang thời gian**

<!--en:7707b282-->
::: {.slide title="Vì sao bộ nhớ đa thang thời gian cần các tốc độ suy giảm có cấu trúc"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:c5811638-->
- **Trải rộng ba bậc độ lớn:** Ngôn ngữ bao trùm cú pháp 10 token, chủ đề đoạn văn 200 token và sự tồn tại thực thể qua 1000+ token.

<!--en:a8b45d49-->
- **Tràn dưới khi hệ số điều chỉnh bằng 0:** Các cổng ở $\sigma(0) = 0.5$ làm suy giảm tín hiệu qua 1000 bước đi $2^{-1000} = 0$ trong `float32`.

<!--en:2b72389f-->
- **Ngân hàng trạng thái có cấu trúc:** SSM thời gian liên tục trang bị cho mỗi kênh $N$ tốc độ suy giảm $\lambda_n = -n$, co giãn theo cỡ bước phân bố log-đều $\Delta$.

<!--en:18322994-->
::: {.slide title="Mô hình không gian trạng thái tuyến tính thời gian liên tục (góc nhìn ODE)"}

<!--en:921fe6a0-->
[Động lực học thời gian liên tục]{.kicker}

<!--en:99303edb-->
- **Ổn định hàm mũ:** Phần thực âm $\textrm{Re}(\lambda_n) < 0$ đảm bảo các nghiệm thuần nhất $e^{\lambda_n t}$ suy giảm trơn tru mà không bùng nổ.

<!--en:a4bb8231-->
- **Bốn toán tử:** Vector ghi $\mathbf{B}$, ma trận tiến hóa trạng thái $\mathbf{A} \in \mathbb{C}^{N \times N}$, vector đọc ra $\mathbf{C}$ và hệ số nối tắt $D$.

<!--en:6b9a2f12-->
::: {.slide title="Ma trận trạng thái đường chéo: N bộ tích phân rò rỉ trên mỗi kênh"}

<!--en:c7674127-->
[Cấu trúc đường chéo]{.kicker}

<!--en:2bdd717c-->
- **Ngân hàng tách rời bậc $O(N)$:** Ma trận chéo $\mathbf{A} = \textrm{diag}(\lambda_1, \ldots, \lambda_N)$ biến hệ ODE ma trận bậc $O(N^2)$ thành $N$ bộ tích phân rò rỉ vô hướng song song trên mỗi kênh (tổng trạng thái cỡ $d \times N$).

<!--en:3eecd81a-->
- **Đường chéo thực so với phức:** Tốc độ thực $\lambda_n = -e^{\theta_n}$ tạo các cửa sổ suy giảm trơn; tốc độ phức bổ sung thêm dao động tuần hoàn.

<!--en:6d2b3497-->
::: {.slide title="Rời rạc hóa chính xác bằng phép giữ bậc không (ZOH)"}

<!--en:9fe1a3e7-->
[Từ liên tục sang rời rạc]{.kicker}

<!--en:18a871ee-->
- **Giữ bậc không:** Giữ $x(\tau) \equiv x_t$ cố định trên $((t-1)\Delta, t\Delta]$ cho phép lấy tích phân phương trình ODE tuyến tính dưới dạng công thức đóng.

<!--en:dfa42e42-->
- **Ổn định số học:** Tính $\bar{b}$ qua `expm1(dt * rate) / rate` để tránh mất chữ số có nghĩa khi $\Delta|\lambda| \ll 1$.

<!--en:d66403c7-->
::: {.slide title="Cỡ bước Δ đóng vai trò cổng co giãn thang thời gian"}

<!--en:ab5225f7-->
[Cỡ bước so với cổng cập nhật]{.kicker}

<!--en:6daaceda-->
- **Tổ hợp lồi chính xác ($\lambda = -1$):** Công thức ZOH rời rạc hóa khớp với bước cập nhật GRU/`minGRU` mang cổng giữ $\bar{a} = e^{-\Delta}$.

<!--en:5fbf05a1-->
- **Quy luật nghịch đảo thang thời gian:** Thu nhỏ $\Delta$ từ $1.0$ xuống $0.001$ kéo giãn chu kỳ bán rã bộ nhớ rời rạc từ $0.7$ lên $693$ bước.

<!--en:ec27d088-->
::: {.slide title="Chu kỳ bán rã phân tích nhân tử và dải khởi tạo S4D"}

<!--en:0fbf111a-->
[Khởi tạo đa thang thời gian]{.kicker}

<!--en:974aec87-->
- **Chu kỳ bán rã dạng tích:** Với $\lambda_n < 0$ và cỡ bước kênh $\Delta_c > 0$, trạng thái $(c, n)$ có chu kỳ bán rã:
  $$\tau_{1/2}(c, n) = \frac{\ln 2}{\Delta_c\, |\lambda_n|}$$

<!--en:881bea9d-->
- **Khởi tạo S4D thực:** Đặt $\lambda_n = -n$ cho $n = 1, \ldots, 16$ (đường chéo của ma trận HiPPO Legendre, Gu và cộng sự, 2020) và rút $\Delta_c$ theo phân bố log-đều trên $[0.001, 0.1]$.

<!--en:46988ad1-->
- **Phổ ngay tại bước 0:** Các chu kỳ bán rã ban đầu trải rộng từ $\ln 2 / (0.1 \times 16) = \mathbf{0.43\text{ steps}}$ lên tới $\ln 2 / (0.001 \times 1) = \mathbf{693\text{ steps}}$.

<!--en:ad169f10-->
::: {.slide title="Góc nhìn tích chập của các mô hình SSM bất biến thời gian"}

<!--en:78aa2b6e-->
[Tính đối ngẫu LTI]{.kicker}

<!--en:affc721a-->
- **Bộ lọc đáp ứng xung:** Khi $(\bar{a}_n, \bar{b}_n, c_n)$ bất biến theo thời gian, khai triển hệ thức truy hồi cho ra bộ lọc nhân quả độ dài $T$ là $\mathbf{K}$.

<!--en:c821ec5e-->
- **Huấn luyện FFT bậc $O(T \log T)$:** Đệm số không cho $\mathbf{X}$ và $\mathbf{K}$ lên độ dài $2T$ giúp tính song song toàn bộ $T$ đầu ra qua `rfft` / `irfft`.

<!--en:a616463a-->
::: {.slide title="Một hệ thống, ba góc nhìn: ODE, truy hồi và tích chập"}

<!--en:44822927-->
[Bộ ba SSM]{.kicker}

<!--en:3511b1ee-->
| Dạng biểu diễn | Dạng toán học | Vai trò chính trong học sâu |

<!--en:411a20aa-->
| **1. ODE thời gian liên tục** | $\mathbf{h}'(t) = \mathbf{A}\mathbf{h}(t) + \mathbf{B}x(t)$ | Khởi tạo đa thang thời gian có nguyên lý ($\lambda_n, \Delta$) và bất biến độ phân giải |

<!--en:07755cb0-->
| **2. Truy hồi rời rạc** | $\mathbf{h}_t = \bar{\mathbf{a}} \odot \mathbf{h}_{t-1} + \bar{\mathbf{b}} x_t$ | Sinh token tự hồi quy nhanh với trạng thái $O(1)$ và khối lượng $O(dN)$ (`step`) |

<!--en:b43be6a6-->
| **3. Tích chập nhân quả** | $y = \mathbf{K} * x + D x$ | Huấn luyện song song LTI nhanh bậc $O(Td\log T)$ qua FFT độ dài $2T$ có đệm số không |

<!--en:15d1b09d-->
::: {.slide title="Những gì N hàm mũ thực xấp xỉ được và không xấp xỉ được"}

<!--en:3f6a346f-->
[Năng lực biểu diễn hạt nhân và số điều kiện]{.kicker}

<!--en:baa5f505-->
Liệu tổng của $N$ hàm mũ thực đơn điệu $K_k = \sum_{n=1}^N c_n \bar{a}_n^k \bar{b}_n$ ($\lambda_n = -n, \Delta = 0.05$) có thể đạt đỉnh tại độ trễ $k = 20$ để đọc lại một token quá khứ không? Ta khớp $\mathbf{c} \in \mathbb{R}^N$ bằng bình phương tối thiểu với một **gai nhọn** ở trễ 20 và một **gò Gauss** trơn ở trễ 20:

<!--en:45106644-->
**Hãy nhìn giá trị `bump |c|` ($\mathbf{8 \times 10^{10}}$):** Dù $N = 16$ hàm mũ thực khớp được gò trơn ở trễ 20 theo bình phương tối thiểu (sai số $0.03$), nghiệm đó đòi hỏi các trọng số đọc có độ lớn tới $\sim 10^{11}$ đan dấu nhau để triệt tiêu chính xác tới $10$ chữ số thập phân.

<!--en:43f24a52-->
::: {.slide title="Cạm bẫy: tính kém điều kiện của hệ cơ sở hàm mũ thực"}

<!--en:482d49ef-->
[Vì sao SSM thực chỉ lấy trung bình trên cửa sổ]{.kicker}

<!--en:7a421645-->
- **Tính kém điều kiện kiểu Vandermonde:** Các mode thực $e^{-n\Delta k}$ đều suy giảm đơn điệu; để tạo một gò trễ tại $k^*=20$ phải lấy hiệu những đường cong gần như cộng tuyến với $\|\mathbf{c}\|_\infty \sim 10^{11}$.

<!--en:24d6c5c2-->
- **Các tốc độ phức liên hợp (`S4D-Lin`):** Thêm phần ảo $\lambda_m = -1/2 \pm i\pi m$ tạo ra các hàm cosin tắt dần trực giao $e^{-\Delta k/2}\cos(\omega_m \Delta k)$ khớp được gai trễ chỉ với trọng số cỡ $O(1)$.

<!--en:e3432875-->
::: {.slide title="Lập trình S4D: rời rạc hóa, FFT và bước sinh tuần tự"}

<!--en:4b336367-->
[Kiến trúc mã nguồn S4D]{.kicker}

<!--en:1745f88b-->
`S4D` tham số hóa `log_neg_rate` ($\lambda_n = -e^{\theta_n} < 0$) cùng `log_dt` ($\Delta = e^\phi > 0$), cố định $\mathbf{B} = \mathbf{1}$ (vì chỉ tích $b_n c_n$ đi vào $K_k$), hỗ trợ đồng thời huấn luyện bằng FFT và sinh chuỗi với trạng thái $O(1)$:

<!--en:24c722e9-->
- **Lợi thế bộ nhớ khi huấn luyện LTI:** Nhánh FFT chỉ dựng tensor lũy thừa cỡ $(d, N, T)$ một lần cho cả batch thay vì cấp phát trạng thái 4D cỡ $(B, T, d, N)$ trên toàn bộ các chuỗi.

<!--en:1e976f6f-->
::: {.slide title="Sự tương đương số học giữa tích chập, phép quét và bước tuần tự"}

<!--en:76eb996f-->
[Kiểm chứng tầng S4D]{.kicker}

<!--en:15c10c38-->
Mô-đun `S4D` lưu `log_neg_rate` ($\lambda_n = -e^{\theta_n} < 0$), `log_dt` ($\Delta = e^{\phi} > 0$), vector đọc `C` và hệ số nối tắt `D` (cố định $\mathbf{B} = \mathbf{1}$ vì chỉ $b_n c_n$ đi vào $K_k$). Đối chiếu `forward` dùng FFT, `linear_scan` và `step` từng token trên $T = 50$:

<!--en:7342022b-->
Cả ba thuật toán đều tính đúng cùng một hàm toán học tới mức sai số làm tròn `float32` ($\sim 10^{-7}$).

<!--en:15881a62-->
::: {.slide title="Tách bạch thang thời gian khỏi kiến trúc trên bài toán truy hồi"}

<!--en:5fc3bff8-->
[Thiết kế khảo sát cắt bỏ có đối chứng]{.kicker}

<!--en:04ba46d0-->
- **Ma trận thực nghiệm 2×2:** Tổ hợp chéo kiến trúc (`minGRU` có $N=1$ so với `S4D` có $N=16$) với phổ chu kỳ bán rã ban đầu ($\le 7$ bước so với $693$ bước) trên bài toán truy hồi có trễ ($T \in \{100, 1{,}000\}$).

<!--en:bda7ebd7-->
- **Chuyển thang thời gian S4D sang cổng:** Đặt $b_c = -\log(e^{\Delta_c} - 1)$ giúp căn cổng ban đầu của `minGRU` là $\sigma(b_c) = e^{-\Delta_c}$ khớp với tầm nhìn log-đều của S4D.

<!--en:27b81d22-->
::: {.slide title="Truy hồi có trễ 1000 bước: thang thời gian ban đầu quyết định"}

<!--en:935fbeb2-->
[Kết quả truy hồi tầm xa]{.kicker}

<!--en:1b486384-->
Độ chính xác kiểm tra (ngẫu nhiên $= 0.125$) và chu kỳ bán rã chậm nhất sau huấn luyện ($\ln 2 / \min(\Delta|\lambda_n|)$) qua hai hạt giống tại $T = 100$ và $T = 1{,}000$:

<!--en:7ec9d66c-->
**Hai nhánh đối chứng đổi chỗ cho nhau:** Tại $T = 1{,}000$, `minGRU` được khởi tạo theo thang thời gian của S4D đạt **độ chính xác $1.00$**, trong khi `S4D` khởi tạo ở thang thời gian ngắn ($\le 7$ bước) sụp về **$0.12$ (mức ngẫu nhiên)**.

<!--en:a5233211-->
::: {.slide title="Vì sao chu kỳ bán rã ban đầu 7 bước thành công ở 100 nhưng thất bại ở 1000"}

<!--en:48906f30-->
[Chân trời gradient trong dấu phẩy động]{.kicker}

<!--en:56026645-->
Hãy quan sát kỹ các hàng cuối của bảng đầu ra (`slowest half-life after training`):

<!--en:f90ef5bc-->
- **Tại $T = 100$ (`S4D, short timescales` thành công):** Với tốc độ ban đầu chậm nhất $\Delta|\lambda_1| = 0.1$, mức suy giảm tín hiệu qua $99$ bước đệm là $e^{-0.1 \times 99} = e^{-9.9} \approx \mathbf{5 \times 10^{-5}}$. Vì $5 \times 10^{-5}$ vẫn cao hơn hẳn ngưỡng chính xác `float32` ($\sim 10^{-7}$), Adam nhận được gradient khác không và kéo giãn chu kỳ bán rã chậm nhất từ **$7$ bước lên khoảng $100$–$200$ bước**.

<!--en:20ffc36d-->
- **Tại $T = 1{,}000$ (`S4D, short timescales` đóng băng):** Qua $999$ bước, mức suy giảm ban đầu là $e^{-0.1 \times 999} \approx \mathbf{4 \times 10^{-44}}$, tràn dưới hoàn toàn khi cộng tích lũy gradient `float32`, khiến chu kỳ bán rã chậm nhất đóng băng nguyên ở **$7$ bước**.

<!--en:f270d9d8-->
::: {.slide title="Điểm mù của các mô hình LTI: mù nội dung"}

<!--en:3ad8870e-->
[Từ LTI đến tính chọn lọc]{.kicker}

<!--en:2a010b17-->
Vì sao chúng ta dùng *các token đệm trống giống hệt nhau* (`blank_fillers=True`) trong bài kiểm tra truy hồi S4D dài $1{,}000$ bước?

<!--en:1d3ffda7-->
- **Trọng số độ trễ cố định:** Trong phép tích chập bất biến thời gian $y_t = \sum_{k=0}^{t-1} K_k x_{t-k} + D x_t$, trọng số $K_k$ **chỉ phụ thuộc vào khoảng cách $k$**, không bao giờ phụ thuộc vào bản thân token $x_{t-k}$.

<!--en:1fa20c86-->
- **Không thể bỏ qua nhiễu đệm hay độ trễ biến thiên:** Nếu các token quan trọng xuất hiện ở vị trí không đoán trước giữa các token đệm thay đổi liên tục, mọi bộ lọc cố định $K_k$ đều trộn lẫn token mục tiêu với nhiễu đệm theo những trọng số cứng nhắc.

<!--en:45663d15-->
**Tiếp theo (§{sec_mamba} Mô hình không gian trạng thái có chọn lọc):** Biến cỡ bước $\boldsymbol{\Delta}_t$, vector ghi $\mathbf{B}_t$ và vector đọc $\mathbf{C}_t$ thành hàm của token đầu vào $\mathbf{x}_t$, kết hợp ngân hàng trạng thái đa thang thời gian của S4D với cơ chế cổng phụ thuộc nội dung của `minGRU`.

<!--en:c0622270-->
::: {.slide title="Kiểm tra khái niệm: rời rạc hóa ZOH và đệm trong FFT"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:a3845fe0-->
Kiểm tra mức độ nắm vững mô hình không gian trạng thái thời gian liên tục qua ba câu hỏi sau:

<!--en:a5c7c573-->
1. Đối với một trạng thái thời gian liên tục có tốc độ $\lambda = -2$, cỡ bước $\Delta$ bằng bao nhiêu sẽ cho chu kỳ bán rã rời rạc đúng bằng $500$ bước token dưới phép giữ bậc không?

<!--en:7a7bd16f-->
2. Vì sao `S4D.forward` phải đệm cả chuỗi đầu vào $\mathbf{X}$ lẫn hạt nhân $\mathbf{K}$ từ độ dài $T$ lên độ dài $2T$ trước khi gọi `rfft` và `irfft`?

<!--en:f044c02b-->
3. Làm thế nào để chuyển phổ suy giảm khởi đầu $\bar{a} = e^{-\Delta}$ ($\Delta \in [0.001, 0.1]$) của S4D sang hệ số điều chỉnh cổng cập nhật $b$ của một cổng sigmoid tiêu chuẩn $\sigma(b)$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:975df078-->
2. Phép nhân trong miền tần số DFT tính **tích chập vòng** có chu kỳ $N_{\text{FFT}}$; nếu không đệm số không lên ít nhất $2T - 1$ (làm tròn thành $2T$), các token ở cuối chuỗi gần $t \approx T$ sẽ cuộn vòng lại làm sai lệch các đầu ra ở đầu chuỗi gần $t \approx 0$ (vi phạm tính nhân quả).

<!--en:a66f8a13-->
3. Giải phương trình $\sigma(b) = 1/(1 + e^{-b}) = e^{-\Delta} \implies e^{-b} = e^\Delta - 1 \implies \mathbf{b = -\log(e^\Delta - 1)}$ (tính bằng `-log(expm1(dt))`).

<!--en:835f3573-->
::: {.slide title="Tóm tắt: mô hình không gian trạng thái có cấu trúc (S4D)"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:3d797bd1-->
| Khái niệm / thành phần | Dạng toán học | Vai trò thực tiễn và hệ thống |

<!--en:52257ad4-->
| **Ngân hàng ODE đường chéo** | $h_n'(t) = \lambda_n h_n(t) + x(t)$, $\lambda_n = -e^{\theta_n} < 0$ | $N$ tốc độ độc lập trên mỗi kênh; trạng thái và tính toán mỗi bước bậc $O(dN)$ |

<!--en:bf8440a8-->
| **Giữ bậc không (ZOH)** | $\bar{a}_n = e^{\Delta \lambda_n}$, $\bar{b}_n = (e^{\Delta \lambda_n} - 1)/\lambda_n$ | Truy hồi rời rạc chính xác cho đầu vào hằng từng khúc trên cỡ bước $\Delta$ |

<!--en:e71670cb-->
| **Chu kỳ bán rã dạng tích** | $\tau_{1/2} = \ln 2 / (\Delta|\lambda_n|)$ | Tốc độ $\lambda_n = -n$ tách các trạng thái; $\Delta \in [10^{-3}, 10^{-1}]$ giãn chu kỳ bán rã tới $693$ bước |

<!--en:3370971e-->
| **Đối ngẫu tích chập** | $K_k = \sum_{n=1}^N c_n \bar{a}_n^k \bar{b}_n$, $y = \mathbf{K} * x + D x$ | FFT độ dài $2T$ đệm số không giúp tính lượt huấn luyện LTI trong $O(Td\log T)$ |

<!--en:2cfab0d0-->
| **Tốc độ thực so với phức** | $\lambda_n \in \mathbb{R}_-$ so với $\lambda_n = -\alpha + i\omega$ | Tốc độ thực tạo trung bình trơn trên cửa sổ; tốc độ phức khớp được gai trễ sắc nét |

<!--en:6c4ee562-->
| **Hạn chế của LTI** | Trọng số trễ cố định $K_k$ độc lập với $x_{t-k}$ | Giải được truy hồi trễ cố định $1{,}000$ bước, nhưng thất bại khi vị trí mục tiêu thay đổi (§{sec_mamba}) |
