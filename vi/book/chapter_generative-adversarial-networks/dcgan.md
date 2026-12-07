<!--en:49b70a11-->
# Sinh ảnh đối kháng

<!--en:0ce6b095-->
Perceptron đa tầng trong :numref:`sec_basic_gan` đã sinh ra được những hình bóng Fashion-MNIST kích thước $28 \times 28$ có thể nhận diện, nhưng kết cấu ảnh còn nhiễu hạt vì các tầng kết nối đầy đủ bỏ qua tính cục bộ không gian. Để sinh một ảnh RGB kích thước $64 \times 64$, mô hình phải tạo ra $12{,}288$ giá trị điểm ảnh từ một vector tiềm ẩn 100 chiều. Hai câu hỏi đặt ra là:

<!--en:c7caa376-->
1. Những kiến trúc tích chập nào có thể huấn luyện ổn định cho bài toán sinh ảnh đối kháng?

<!--en:a86b90d2-->
2. Làm thế nào để đánh giá và so sánh định lượng các bộ sinh ảnh khi không có hàm hợp lý?

<!--en:dda3900e-->
Các bộ sinh và bộ phân biệt tích chập lần đầu tiên mở rộng quy mô GAN sang ảnh tự nhiên thông qua mạng GAN tích chập sâu (DCGAN) của :citet:`Radford.Metz.Chintala.2015`. Dù các mô hình khuếch tán (:numref:`chap_diffusion`) về sau đã trở thành phương pháp chủ đạo cho tổng hợp ảnh đa dụng, các bộ phân biệt tích chập cùng các thước đo đánh giá trên không gian đặc trưng vẫn giữ vai trò trung tâm trong các bộ tách token ảnh hiện đại và các bộ sinh chưng cất một bước (:numref:`sec_gan_beyond`).

<!--en:223f61a6-->
Trong mục này, ta huấn luyện mô hình trên tập dữ liệu gồm 40 597 ảnh sprite Pokémon kích thước $64 \times 64$. Trước hết, ta lập trình kiến trúc DCGAN kinh điển năm 2015, sau đó xây dựng một mạng khung tích chập tối giản không dùng chuẩn hóa lấy cảm hứng từ R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024`. Khi huấn luyện mạng khung không chuẩn hóa này dưới ba hàm mục tiêu (mất mát logistic cổ điển không phạt, mất mát logistic cổ điển kèm lượng phạt $R_1 + R_2$ và mất mát ghép cặp tương đối tính kèm lượng phạt $R_1 + R_2$), ta kiểm chứng liệu các lượng phạt gradient tâm không (:numref:`sec_gan_convergence`) có thể thay thế chuẩn hóa theo batch cùng các mẹo kiến trúc khác hay không. Tiếp đó, ta lập trình các thước đo đánh giá tiêu chuẩn trên không gian đặc trưng gồm khoảng cách Fréchet (FID), khoảng cách hạt nhân Inception (KID), cùng precision và recall dựa trên $k$-NN, rồi khảo sát phép nội suy trên không gian tiềm ẩn và hiện tượng quá khớp của bộ phân biệt.

<!--en:f34a8962-->
## Kiến trúc DCGAN

<!--en:9a2ac32a-->
DCGAN :cite:`Radford.Metz.Chintala.2015` giữ nguyên hàm mục tiêu logistic không bão hòa cổ điển của :numref:`sec_basic_gan` và làm ổn định quá trình huấn luyện tích chập nhờ một tập quy ước kiến trúc:

<!--en:5de4940a-->
- Phép tăng mẫu không gian trong bộ sinh sử dụng *tích chập chuyển vị* (tích chập có sải bước phân số), trong khi phép giảm mẫu ở bộ phân biệt sử dụng tích chập có sải bước thay cho các tầng gộp.

<!--en:1f14b42f-->
- *Chuẩn hóa theo batch* được áp dụng sau mọi phép tích chập, ngoại trừ tầng đầu ra của bộ sinh và tầng đầu vào của bộ phân biệt.

<!--en:fcfb6174-->
- Bộ sinh dùng hàm kích hoạt ẩn ReLU và hàm kích hoạt đầu ra $\tanh$ (khớp với giá trị điểm ảnh trong đoạn $[-1, 1]$), trong khi bộ phân biệt dùng ReLU rò rỉ ($\text{slope} = 0.2$) xuyên suốt để tránh các vùng chết có gradient bằng không.

<!--en:416195ca-->
- Trọng số được khởi tạo từ $\mathcal{N}(0, 0.02^2)$ và bộ tối ưu Adam dùng hệ số quán tính giảm xuống $\beta_1 = 0.5$.

<!--en:2c3850f5-->
### Tập dữ liệu ảnh sprite Pokémon

<!--en:1f2c9537-->
Tập dữ liệu của ta gồm 40 597 ảnh sprite RGB của 721 loài Pokémon lấy từ [pokemondb.net](https://pokemondb.net/sprites), được đổi cỡ về $64 \times 64$ và co giãn về đoạn $[-1, 1]$. Vì toàn bộ tập dữ liệu nằm gọn trong bộ nhớ, hàm `load_pokemon` giải mã tất cả thành một tensor duy nhất.

<!--en:5e89459f-->
Một phép hoán vị cố định tách riêng một phần mười số ảnh và không bao giờ dùng chúng để huấn luyện. Đây là mẫu ảnh thật dùng để chấm điểm các ảnh sinh ra, đồng thời cho thấy liệu bộ phê bình có chấm điểm ảnh huấn luyện cao hơn ảnh chưa từng gặp hay không. Phép chia được thực hiện theo từng ảnh chứ không theo loài, nên các biến thể của cùng một loài có thể nằm ở cả hai phía, và một bộ sinh sao chép ảnh huấn luyện có thể rơi gần một biến thể thuộc tập kiểm định của loài đó.

<!--en:53d12cd4-->
### Tích chập chuyển vị và chuẩn hóa theo batch

<!--en:7944a414-->
Để tăng mẫu một bản đồ đặc trưng kích thước $1 \times 1$ với 100 kênh lên ảnh $64 \times 64$, DCGAN sử dụng *tích chập chuyển vị* (:numref:`sec_transposed_conv`). Một phép tích chập chuyển vị với kích thước hạt nhân $k$, sải bước $s$ và đệm $p$ ánh xạ lưới không gian cỡ $n \times n$ sang đầu ra có cạnh

<!--en:699a7d9e-->
Với $k = 4, s = 2, p = 1$, mỗi tầng nhân đôi độ phân giải không gian ($n \to 2n$); ở tầng đầu tiên ($k = 4, s = 1, p = 0$), đầu vào cỡ $1 \times 1$ mở rộng thành $4 \times 4$. Ngược lại, phép tích chập có sải bước với $k = 4, s = 2, p = 1$ giảm một nửa độ phân giải không gian.

<!--en:4f1346b0-->
Như minh họa trong :numref:`fig_gan_dcgan`, bộ sinh DCGAN nối tiếp năm tầng tích chập chuyển vị qua các độ phân giải $1 \to 4 \to 8 \to 16 \to 32 \to 64$, giảm một nửa số kênh ở mỗi chặng trước khi xuất ra 3 kênh RGB. Bộ phân biệt phản chiếu cấu trúc phân cấp này bằng các phép tích chập có sải bước xuống còn một logit duy nhất cỡ $1 \times 1$.

<!--en:f3bfbf48-->
![Kiến trúc DCGAN :cite:`Radford.Metz.Chintala.2015` (với độ rộng kênh cơ sở 512 và các hạt nhân $4 \times 4$). Bộ sinh ánh xạ vector tiềm ẩn 100D qua các tầng tích chập chuyển vị thành ảnh RGB cỡ $64 \times 64$; bộ phê bình đảo ngược hệ phân cấp này bằng các phép tích chập có sải bước. Chuẩn hóa theo batch được dùng trong mọi khối, trừ tầng đầu ra của bộ sinh và khối đầu vào của bộ phê bình.](../img/mdl-gan-dcgan.svg)

<!--en:261594fc-->
Xếp chồng bốn chặng `G_block` cùng một tầng tích chập chuyển vị cuối và hàm `tanh` tạo thành `net_G`, trong khi bốn chặng `D_block` (bỏ chuẩn hóa theo batch ở khối đầu tiên) cùng một tầng tích chập $4 \times 4$ tạo thành `net_D`; một lượt truyền xuôi trên hai vector tiềm ẩn 100 chiều xác nhận kích thước đầu ra của chúng:

<!--en:d589dd62-->
### Huấn luyện với hàm mất mát cổ điển

<!--en:6065b2da-->
Vòng lặp `d2l.train_gan` ở :numref:`sec_basic_gan`, vốn luân phiên một bước hồi quy logistic của bộ phê bình với một bước không bão hòa của bộ sinh, áp dụng nguyên vẹn cho dữ liệu ảnh. Ta dùng cấu hình DCGAN với cỡ minibatch lớn hơn, 256 ảnh thay vì 128 như trong bài báo gốc: tốc độ học $2 \cdot 10^{-4}$, $\beta_1 = 0.5$ và các hạt nhân lấy mẫu từ $\mathcal{N}(0, 0.02^2)$. Hệ số tỷ lệ của chuẩn hóa theo batch được khởi tạo từ $\mathcal{N}(1, 0.02^2)$ và hệ số dịch bằng không, đúng theo mã nguồn do nhóm tác giả công bố.

<!--en:46765edb-->
Ta lấy mẫu từ trung bình các trọng số gần nhất của bộ sinh thay vì dùng trọng số ở bước cuối cùng. `EMA` duy trì trung bình trượt hàm mũ của các tham số, được cập nhật sau mỗi bước theo công thức

<!--en:df4704de-->
sao cho trọng số của một bước trong quá khứ giảm đi một nửa sau mỗi $n_{1/2}$ bước, gọi là *chu kỳ bán rã*. Các điểm lặp của trò chơi xoay quanh điểm cân bằng (:numref:`sec_gan_convergence`), nên trung bình của chúng nằm gần điểm cân bằng hơn từng điểm lặp riêng lẻ. Các thống kê chuẩn hóa theo batch không phải tham số nên bản trung bình sao chép chúng từ mạng đang huấn luyện. Vì các giá trị sao chép này khớp với trọng số tức thời chứ không khớp với trọng số trung bình, ta ước lượng lại chúng sau khi huấn luyện xong.

<!--en:55993539-->
Các lượt chạy tiếp theo trong mục này lấy trung bình trên 32 000 ảnh, tương ứng chu kỳ bán rã 500 bước ở cỡ batch 64. Với cỡ batch 256, cùng 32 000 ảnh đó ứng với 125 bước, chưa đến một phần hai mươi trong tổng số 2840 bước của lượt chạy này (20 epoch, mỗi epoch 142 bước).

<!--en:fb1ae5b0-->
Giá trị mất mát của bộ phê bình được in ra là tổng hai trung bình theo batch của :numref:`sec_basic_gan`, bằng $2 \log 2 \approx 1.39$ tại điểm cân bằng; khi đó mất mát của bộ sinh bằng $\log 2 \approx 0.69$.

<!--en:1b036a95-->
Ô mã tiếp theo ước lượng lại thống kê chuẩn hóa theo batch của mô hình trung bình bằng cách chạy bộ sinh trung bình ở chế độ huấn luyện trên 100 batch mã tiềm ẩn mới. Trung bình trượt quên dần với tốc độ 0.1 mỗi batch, nên các giá trị sao chép ban đầu chỉ còn trọng số $0.9^{100} \approx 3 \cdot 10^{-5}$, tức hầu như bằng không.

<!--en:058a2619-->
Ta sinh mẫu ở chế độ đánh giá để mỗi ảnh chỉ phụ thuộc vào mã tiềm ẩn của riêng nó.

<!--en:29851e2c-->
Các ảnh sprite sinh ra có hình dáng và bảng màu đa dạng trên nền trắng, dù kết cấu vẫn hơi loang lổ. Lưu ý rằng mất mát của bộ phân biệt ($\sim 0.25\text{--}0.45$) duy trì thấp hơn nhiều so với mức $2\log 2 \approx 1.39$ mà không gây sụp đổ mode.

<!--en:b69ac394-->
## Mạng khung không chuẩn hóa

<!--en:e7113128-->
Trong những năm sau DCGAN, các mô hình GAN sinh ảnh quy mô lớn tích lũy hàng loạt cơ chế ổn định kiến trúc (StyleGAN2 :cite:`Karras.Laine.Aittala.ea.2020` kết hợp tới mười kỹ thuật khác nhau). R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024` chứng minh rằng một khi hàm mục tiêu được điều chuẩn bằng các lượng phạt gradient $R_1 + R_2$ cùng hàm mất mát ghép cặp tương đối tính, ta có thể loại bỏ những chi tiết kiến trúc tình thế đó. Đặc biệt, việc bỏ chuẩn hóa theo batch khỏi bộ phân biệt là điều bắt buộc khi dùng $R_1$ và $R_2$, bởi chuẩn hóa theo batch làm các mẫu trong cùng minibatch phụ thuộc lẫn nhau và làm hỏng phép tính gradient theo đầu vào trên từng mẫu riêng lẻ.

<!--en:bdd2d929-->
### Kiến trúc và khởi tạo theo số chiều vào

<!--en:075c9db5-->
Ta xây dựng một mạng khung tích chập tối giản (:numref:`fig_gan_backbone`) không có các tầng chuẩn hóa cũng như không có hàm đầu ra $\tanh$:

<!--en:9d929955-->
- Bộ sinh ghép nối một tensor hằng học được cỡ $4 \times 4 \times 128$ với phép chiếu tuyến tính của $z$ ($4 \times 4 \times 100$, cộng thêm các kênh tùy chọn dùng cho điều kiện hóa theo lớp trong :numref:`sec_gan_conditional`), rồi tăng mẫu bốn lần ($4 \to 8 \to 16 \to 32 \to 64$) qua nội suy song tuyến tính theo sau bởi tích chập $3 \times 3$ và ReLU rò rỉ ($\text{slope} = 0.2$). Tăng mẫu song tuyến tính kết hợp tích chập $3 \times 3$ giúp tránh hiện tượng nhiễu bàn cờ do chồng lấp không đều của tích chập chuyển vị (:numref:`fig_gan_transposed_overlap`) :cite:`Odena.Dumoulin.Olah.2016`.

<!--en:5fc2d4d5-->
- Bộ phê bình phản chiếu cấu trúc này bằng các phép tích chập $3 \times 3$, ReLU rò rỉ và giảm mẫu song tuyến tính xuống bản đồ đặc trưng $\phi(x)$ kích thước $4 \times 4$, theo sau là một đầu tuyến tính.

<!--en:cfc66be1-->
- Để bảo toàn phương sai kích hoạt qua các tầng khi không có chuẩn hóa theo batch, toàn bộ trọng số dùng khởi tạo He theo số chiều vào :cite:`He.Zhang.Ren.ea.2015` đã hiệu chỉnh cho ReLU rò rỉ có độ dốc $0.2$: phương sai bằng $2 / ((1 + 0.2^2)\,n_{\mathrm{in}})$.

<!--en:871cea05-->
![Mạng khung tích chập không chuẩn hóa. Bộ sinh kết hợp một hằng số học được cỡ $4 \times 4 \times 128$ với vector tiềm ẩn đã chiếu, sau đó áp dụng bốn chặng tăng mẫu song tuyến tính, tích chập $3 \times 3$ và ReLU rò rỉ. Bộ phê bình phản chiếu hệ phân cấp này bằng giảm mẫu song tuyến tính tới một đầu tuyến tính.](../img/mdl-gan-backbone.svg)

<!--en:d0e859ce-->
![Số lần chồng lấp của tích chập chuyển vị có sải bước 2. Mỗi điểm ảnh đầu vào đóng một bản sao của hạt nhân lên đầu ra, và mỗi con số đếm số lần đóng dấu phủ lên điểm ảnh đầu ra đó khi ở xa viền ảnh. Hai vùng đóng dấu kề nhau được khoanh viền. Với hạt nhân $3 \times 3$ (trái), số lần phủ luân phiên giữa 4, 2 và 1, nên ngay cả trọng số hằng cũng vẽ ra họa tiết bàn cờ. Với hạt nhân $4 \times 4$ (phải), có kích thước là bội số của sải bước, mọi điểm ảnh đều được phủ đúng bốn lần.](../img/mdl-gan-transposed-overlap.svg)

<!--en:16d92ecf-->
Bộ phê bình đối xứng với bộ sinh. Bốn chặng tích chập, ReLU rò rỉ và giảm mẫu song tuyến tính đưa ảnh cỡ $64 \times 64$ về $4 \times 4$, rồi một tầng tích chập trộn kênh cùng một đầu tuyến tính trả về một điểm số duy nhất.

<!--en:7267de97-->
Bộ sinh có $\sim 2.8\text{M}$ tham số và bộ phê bình có $\sim 1.6\text{M}$ tham số.

<!--en:33e620a8-->
## So sánh hàm mất mát có kiểm soát

<!--en:ec05deb8-->
### Ba nhánh thực nghiệm

<!--en:f7aa79a4-->
Ta huấn luyện mạng khung không chuẩn hóa ba lần từ cùng trọng số khởi tạo bằng Adam ($\beta_1 = 0, \beta_2 = 0.99, \text{lr} = 2 \times 10^{-4}$), cỡ batch 64, lật ngang ngẫu nhiên và EMA ($\text{half-life} = 500$ bước), chỉ thay đổi hàm mục tiêu huấn luyện:

<!--en:07a5188f-->
trong đó $L(D)$ là hàm mất mát logistic cổ điển (`d2l.gan_loss_D`) hoặc hàm mất mát ghép cặp tương đối tính (`d2l.rpgan_loss_D`), còn bộ sinh sử dụng hàm mất mát không bão hòa tương ứng:

<!--en:8e72bae3-->
| nhánh | mất mát bộ phê bình | lượng phạt gradient | số bước |

<!--en:c298424f-->
| `NS` | logistic cổ điển | $\gamma = 0$ (không dùng) | 6000 |

<!--en:1896ad0d-->
| `NS + R1 + R2` | logistic cổ điển | $\gamma = 10$ | 12 000 |

<!--en:5e99d714-->
| `RpGAN + R1 + R2` | ghép cặp tương đối tính | $\gamma = 10$ | 12 000 |

<!--en:61fe43a0-->
So sánh hai nhánh đầu giúp tách riêng tác động của lượng phạt gradient $R_1 + R_2$ (nhánh không phạt dừng ở 6000 bước vì đã sụp đổ từ rất sớm trước mốc đó); so sánh nhánh thứ hai và thứ ba giúp tách riêng tác động của xếp hạng theo cặp (Bài tập :exref:`ex_dcgan-penalty-weight-resolution` phân tích quy luật co giãn của $\gamma$ theo độ phân giải ảnh). Hai hàm phụ trợ lưu sẵn hỗ trợ vòng lặp huấn luyện: `sample_real` lấy minibatch ngẫu nhiên kèm lật ngang, còn `pair_stats` tính độ chính xác xếp hạng theo cặp $\hat P(D(x) > D(x'))$ và trọng số hạng tương đối tính trung bình $w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$.

<!--en:1360b763-->
Trong JAX, trước tiên ta biên dịch `r3gan_step` để gộp `d2l.critic_step` và `d2l.generator_step` thành một lời gọi JIT duy nhất cho mỗi bước lặp huấn luyện:

<!--en:5ac5a855-->
Vòng lặp lưu sẵn `train_r3gan` luân phiên `d2l.critic_step` và `d2l.generator_step` của :numref:`sec_gan_convergence` trên các batch ảnh thật đã lật và cập nhật bộ sinh EMA sau mỗi bước. Bước cập nhật bộ phê bình trả về trung bình batch của $R_1$ và $R_2$, nhờ đó độ dốc của bộ phê bình trên ảnh thật là $\mathbb{E}_x\|\nabla_x D(x)\|^2$ được ghi nhận ở mọi nhánh (với trọng số $\gamma = 0$ ở nhánh đầu tiên). Cứ mỗi 250 bước, vòng lặp cũng áp dụng `pair_stats` trên 256 cặp mẫu mới:

<!--en:38e55f80-->
`train_arm` khởi tạo hai mạng từ cùng một hạt giống ngẫu nhiên ở mọi nhánh, huấn luyện chúng và trả về độ chênh huấn luyện–kiểm định của bộ phê bình: hiệu giữa điểm trung bình trên 1024 ảnh huấn luyện và trên 1024 ảnh kiểm định tách biệt.

<!--en:31fa408d-->
Một bước có phạt tốn nhiều chi phí tính toán hơn bước không phạt, vì lượng phạt phải lấy đạo hàm lần thứ hai trên gradient đầu vào của bộ phê bình. Sau mỗi lượt chạy, ta in ra mất mát và lượng phạt của bộ phê bình tính trung bình trên tám lần kiểm tra trong 2000 bước cuối, cùng với độ chênh huấn luyện–kiểm định.

<!--en:5c279c0f-->
Cả hai bộ phê bình có phạt đều ổn định ở mức thấp hơn vừa phải so với giá trị cân bằng ($1.04$ so với $2\log 2 \approx 1.39$ cho logistic cổ điển; $0.47\text{--}0.51$ so với $\log 2 \approx 0.69$ cho ghép cặp), trong khi bộ phê bình không phạt tụt xuống $0.57\text{--}0.58$.

<!--en:690cf827-->
### Đường vết huấn luyện và mẫu sinh ra

<!--en:72bd2f80-->
Vẽ đồ thị bình phương chuẩn gradient đầu vào của bộ phê bình $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$, độ chính xác xếp hạng theo cặp $\hat P(D(x) > D(x'))$ và trọng số hạng tương đối tính $w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$ sau mỗi 250 bước cho thấy cách lượng phạt gradient làm ổn định quá trình huấn luyện:

<!--en:2c9526bf-->
Khi không có $R_1 + R_2$, bình phương chuẩn gradient của bộ phê bình tăng vọt thêm hai bậc độ lớn (đạt $1\text{--}8$ so với $\sim 0.01$ ở các bộ phê bình có phạt). Tuy cả ba bộ phê bình đều xếp thứ tự đúng cho $> 90\%$ số cặp, các bộ phê bình có phạt duy trì biên điểm số nhỏ ($w_{\mathrm{Rp}} \in [0.25, 0.40]$, ứng với trung vị hiệu logit khoảng $0.7$), còn bộ phê bình không phạt đẩy $w_{\mathrm{Rp}}$ xuống dưới $0.15$.

<!--en:a759f42e-->
Để so sánh trực quan chất lượng mẫu, trước hết ta định nghĩa hàm phụ trợ `tile_images` sắp xếp một batch ảnh trong đoạn $[-1, 1]$ thành một lưới ảnh duy nhất trong $[0, 1]$:

<!--en:a9dec851-->
Bây giờ ta đánh giá cả bốn bộ sinh EMA – gồm DCGAN và ba nhánh không chuẩn hóa – trên cùng 64 vector tiềm ẩn `z_show` rồi ghép đầu ra thành các lưới cỡ $8 \times 8$:

<!--en:ee7a24ce-->
Khi không có chuẩn hóa theo batch hay lượng phạt gradient, nhánh `NS` chịu sụp đổ mode hoàn toàn (chỉ sinh ra một kết cấu xám đồng nhất cho cả 64 mã tiềm ẩn; xem Bài tập :exref:`ex_dcgan-rerun-arm-classic-loss`). Việc bổ sung $R_1 + R_2$ (`NS + R1 + R2` và `RpGAN + R1 + R2`) ngăn chặn sụp đổ và tạo ra các hình ảnh sprite đa dạng, căn giữa trên nền trắng sạch.

<!--en:ae892e27-->
## Thước đo đánh giá định lượng

<!--en:c70106dc-->
Quan sát trực quan dễ dàng phát hiện sự sụp đổ nghiêm trọng, nhưng để so sánh hai bộ sinh đều đang hoạt động tốt thì cần đến các thước đo định lượng. Quy trình đánh giá GAN tiêu chuẩn nhúng $n$ ảnh thật và $n$ ảnh sinh qua một bộ trích xuất đặc trưng tiền huấn luyện $\phi(x) \in \mathbb{R}^d$, rồi đo độ sai khác giữa hai phân phối đặc trưng thực nghiệm bằng các khoảng cách dạng đóng trong :numref:`sec_gan_objectives`.

<!--en:cbb2d481-->
### FID và KID

<!--en:81b55e3e-->
1. **Khoảng cách Fréchet Inception (FID)** :cite:`Heusel.Ramsauer.Unterthiner.ea.2017` khớp hai phân phối Gauss nhiều chiều $\mathcal{N}(\mu_p, \Sigma_p)$ và $\mathcal{N}(\mu_q, \Sigma_q)$ vào đám mây đặc trưng thật và sinh, rồi tính bình phương khoảng cách Wasserstein-2 giữa chúng :cite:`Dowson.Landau.1982,Givens.Shortt.1984`:

   $$
   \begin{aligned}
   \mathrm{FID}
   &= \big\| \mu_p - \mu_q \big\|^2 \\
   &\quad + \operatorname{tr}\!\Big( \Sigma_p + \Sigma_q
   - 2 \big( \Sigma_p^{1/2}\, \Sigma_q\, \Sigma_p^{1/2} \big)^{1/2} \Big).
   \end{aligned}
   $$
   :eqlabel:`eq_gan_fid`

   FID chỉ phụ thuộc vào hai mômen đầu của phân phối đặc trưng, và ước lượng hiệp phương sai mẫu thay thế trực tiếp của nó có độ chệch dương cỡ $O(1/n)$ khi kích thước mẫu hữu hạn (Bài tập :exref:`ex_dcgan-measure-finite-sample-bias`).

<!--en:1143fbfe-->
2. **Khoảng cách hạt nhân Inception (KID)** :cite:`Binkowski.Sutherland.Arbel.ea.2018` tính bình phương độ lệch trung bình cực đại không chệch (`d2l.mmd2_unbiased`, :numref:`sec_gan_objectives`) với hàm hạt nhân đa thức bậc ba $k(u, v) = (u^\top v / d + 1)^3$, qua đó so sánh các mômen đặc trưng đến bậc ba (Bài tập :exref:`ex_dcgan-moments-fid-kid`):

   $$
   \begin{aligned}
   \widehat{\mathrm{MMD}}^2
   &= \frac{1}{n_p(n_p-1)} \sum_{i \neq i'} k\big(\phi(x_i), \phi(x_{i'})\big) \\
   &\quad + \frac{1}{n_q(n_q-1)} \sum_{j \neq j'} k\big(\phi(x'_j), \phi(x'_{j'})\big) \\
   &\quad - \frac{2}{n_p n_q} \sum_{i,j} k\big(\phi(x_i), \phi(x'_j)\big).
   \end{aligned}
   $$
   :eqlabel:`eq_gan_kid`

<!--en:cd64a997-->
### Mạng trích xuất đặc trưng

<!--en:ccb9c3b6-->
Các bộ benchmark tiêu chuẩn tính FID và KID bằng đặc trưng 2048 chiều từ mạng Inception-v3 tiền huấn luyện trên ImageNet hoặc đặc trưng tự giám sát DINOv2 :cite:`Stein.Cresswell.Hosseinzadeh.ea.2023,Oquab.Darcet.Moutakanni.ea.2024`. Để giữ cho notebook này tự trọn vẹn, ta huấn luyện bộ phân loại CIFAR-10 gọn nhẹ gồm 3 khối `d2l.FeatureCNN` (:numref:`subsec_utils_feature_cnn`) ở độ phân giải $32 \times 32$ trong 15 epoch và dùng tầng áp chót 128 chiều của nó làm $\phi$ (giảm mẫu các ảnh sprite cỡ $64 \times 64$ xuống $32 \times 32$ bằng gộp trung bình $2 \times 2$).

<!--en:450419b5-->
Sử dụng `batched` để đánh giá an toàn bộ nhớ, ta nạp CIFAR-10, huấn luyện `d2l.FeatureCNN` ở độ phân giải $32 \times 32$ với phép dịch ngẫu nhiên 4 điểm ảnh và kiểm tra độ chính xác phân loại trên tập kiểm tra:

<!--en:49a641c9-->
### Precision và recall

<!--en:64be1072-->
Một khoảng cách đơn lẻ như FID hay KID gộp chung hai kiểu lỗi khác hẳn nhau: *độ trung thực kém* (sinh ảnh phi thực tế nằm ngoài miền giá của $p$) và *độ phủ kém* (bỏ sót mode, không bao phủ hết các vùng của $p$). :citet:`Kynkaanniemi.Karras.Laine.ea.2019` tách biệt hai khía cạnh này bằng các hình cầu $K$ láng giềng gần nhất trong không gian đặc trưng. Quanh mỗi đặc trưng thật $\phi(x_i)$, gọi $B(\phi(x_i), r_i)$ là hình cầu Euclid vươn tới láng giềng thật gần thứ $K$ của nó; định nghĩa $B(\phi(x'_j), r'_j)$ tương tự trên tập đặc trưng sinh (ta dùng $K = 3$). Khi đó:

<!--en:fe8ec8eb-->
*Precision* là tỷ lệ mẫu sinh rơi vào trong miền giá đặc trưng thật ước lượng được, còn *recall* là tỷ lệ mẫu thật được bao phủ bởi miền giá đặc trưng sinh ước lượng được. Khi bộ sinh sụp đổ về một đầu ra duy nhất, các bán kính $K$-NN là $r'_j$ co về không, kéo recall về $0$.

<!--en:a6739e5e-->
### Chấm điểm các lượt chạy

<!--en:7ed020bf-->
Ta chấm điểm $n = 4{,}059$ mẫu của mỗi bộ sinh, lấy từ mô hình trung bình trượt, đối chiếu với toàn bộ 4059 ảnh sprite kiểm định. Mỗi bộ sinh được chấm trên hai lần lấy mẫu mã tiềm ẩn để hàng thứ hai cho thấy mức dao động của điểm số khi chỉ thay đổi mẫu ngẫu nhiên. Để xác lập mức sàn, ta chấm hai tập con rời nhau gồm 4059 ảnh huấn luyện với nhau: mọi khoảng cách khác không giữa chúng đều là nhiễu ước lượng và, riêng với FD, là độ chệch mẫu hữu hạn. Vì mạng đặc trưng do ta tự huấn luyện, ta gọi các điểm số này là FD và $\mathrm{MMD}^2$ thay vì FID và KID; không thể so sánh trực tiếp chúng với các con số công bố trong các tài liệu nghiên cứu vốn còn dùng số mẫu lớn gấp mười hai lần. Mạng khung không có hàm tanh ở đầu ra nên ta kẹp giá trị đầu ra trước khi chấm điểm; hai cột cuối báo cáo tỷ lệ giá trị điểm ảnh thô vượt quá $+1$ và thấp hơn $-1$.

<!--en:d3c3cc72-->
Mỗi tập đặc trưng được so sánh với tập đặc trưng của các ảnh sprite kiểm định; hàng đầu tiên là mức sàn.

<!--en:97919362-->
Bảng kết quả làm nổi bật một số bài học quan trọng:

<!--en:4e846ab4-->
1. **Mức sàn cơ sở thật đối chiếu thật:** Hai tập rời nhau gồm $4{,}059$ ảnh sprite thật đạt $\text{FD} \approx 0.2$ (do độ chệch hiệp phương sai mẫu hữu hạn), $\widehat{\mathrm{MMD}}^2 \approx 0.000$ và precision/recall bằng $0.95$. Đánh giá lần lấy mẫu mã tiềm ẩn thứ hai chỉ làm FD thay đổi trong khoảng $\leq 0.2$.

<!--en:2caff9c3-->
2. **Sụp đổ so với huấn luyện có phạt:** Nhánh `NS` không phạt bị sụp đổ có điểm $\text{FD} \approx 64\text{--}72$ cùng $\text{recall} = 0.00$ và $\text{precision} \leq 0.07$. Bổ sung $R_1 + R_2$ giúp giảm FD đi một bậc độ lớn ($\sim 3.5\text{--}5.5$), đồng thời nâng precision lên $\sim 0.35\text{--}0.4$ và recall lên $\sim 0.4$.

<!--en:9afe1c5e-->
3. **Độ nhạy theo không gian đặc trưng (DCGAN so với mạng khung có phạt):** Mặc dù mạng khung có phạt tạo đường nét trực quan sắc sảo hơn và nền trắng sạch hơn ở độ phân giải $64 \times 64$, mô hình DCGAN năm 2015 lại đạt FD thấp hơn ($\sim 2$) và $\widehat{\mathrm{MMD}}^2$ thấp hơn trên không gian đặc trưng bộ phân loại CIFAR-10 cỡ $32 \times 32$, nơi phép giảm mẫu $2 \times 2$ đã làm mượt các vết loang tần số cao của DCGAN. Mọi thước đo trên không gian đặc trưng đều phản ánh tính bất biến và độ phân giải của mạng đặc trưng nền bên dưới.

<!--en:ee96e2fa-->
## Nội suy tiềm ẩn và quá khớp bộ phê bình

<!--en:33782492-->
### Nội suy trên không gian tiềm ẩn

<!--en:b788f25a-->
Để kiểm tra xem bộ sinh đã học được ánh xạ trơn từ mã tiềm ẩn sang ảnh chứ không chỉ học thuộc lòng các mẫu rời rạc, ta nội suy tuyến tính giữa 64 cặp vector tiềm ẩn theo $z_t = (1 - t)z_0 + t z_1$ với $t \in [0, 1]$, rồi so sánh ảnh sinh $G(z_t)$ với phép trộn mờ từng điểm ảnh $(1 - t)G(z_0) + t G(z_1)$.

<!--en:2955f868-->
Các ảnh nội suy tiềm ẩn trung gian giữ nguyên mức precision đặc trưng ($\sim 0.35\text{--}0.38$) như các mẫu sinh ngẫu nhiên và chuyển đổi mượt mà cả về hình dáng lẫn màu sắc, trong khi phép trộn mờ từng điểm ảnh tạo ra hiện tượng chồng ảnh bóng ma khiến precision giảm đi một nửa ($\sim 0.18\text{--}0.21$).

<!--en:603b81a4-->
### Quá khớp bộ phê bình và tăng cường dữ liệu không rò rỉ

<!--en:42f4e159-->
Với $1.6\text{M}$ tham số và $36{,}538$ ảnh sprite huấn luyện, bộ phê bình nhìn thấy mỗi ảnh huấn luyện khoảng 20 lần trong suốt 12 000 bước. Các bộ phê bình có phạt chỉ bộc lộ độ chênh điểm huấn luyện–kiểm định rất nhỏ ($+0.02$ đến $+0.05$ so với biên điểm thật–giả khoảng $\sim 0.7$; xem Bài tập :exref:`ex_dcgan-scale-free-overfitting-statistic`). Tuy nhiên, trên các tập dữ liệu nhỏ hơn hoặc các lượt huấn luyện dài hơn, việc bộ phân biệt ghi nhớ mẫu có thể làm suy giảm FID :cite:`Karras.Aittala.Hellsten.ea.2020`. Biện pháp khắc phục tiêu chuẩn là tăng cường bộ phân biệt thích ứng (ADA, :citet:`Karras.Aittala.Hellsten.ea.2020`) và DiffAugment :cite:`Zhao.Liu.Lin.ea.2020`: áp dụng các phép biến đổi tăng cường khả nghịch, *không rò rỉ* lên cả ảnh thật lẫn ảnh sinh ngay bên trong đường truyền gradient (ngược lại, nếu chỉ tăng cường ảnh thật như phép lật ngang ở trên thì bộ sinh sẽ học khớp với phân phối đã tăng cường; xem Bài tập :exref:`ex_dcgan-augmentation-leaks`).

<!--en:30ac03ff-->
## Tóm tắt

<!--en:c913f398-->
DCGAN làm ổn định huấn luyện đối kháng tích chập dưới hàm mất mát logistic cổ điển thông qua tích chập chuyển vị và tích chập có sải bước, chuẩn hóa theo batch, khởi tạo trọng số nhỏ ($\sigma = 0.02$) và Adam với $\beta_1 = 0.5$. Khi bỏ chuẩn hóa theo batch và các cơ chế ổn định kiến trúc, hàm mất mát logistic không phạt sụp đổ hoàn toàn; ngược lại, bổ sung các lượng phạt gradient tâm không ($R_1 + R_2$) kìm hãm gradient của bộ phê bình xuống hai bậc độ lớn và cho phép mạng khung lấy mẫu lại song tuyến tính tối giản huấn luyện ổn định. Lấy trung bình trượt hàm mũ trên trọng số bộ sinh tiếp tục giảm chấn dao động minimax, với điều kiện thống kê trượt của chuẩn hóa theo batch (nếu có) phải được hiệu chỉnh lại. Cuối cùng, đánh giá định lượng ảnh sinh đối chiếu đám mây đặc trưng thật và sinh bằng khoảng cách Fréchet (:eqref:`eq_gan_fid`), khoảng cách hạt nhân Inception (:eqref:`eq_gan_kid`), cùng precision và recall dựa trên $K$-NN, luôn đặt trong tương quan với mức sàn mẫu hữu hạn thật đối chiếu thật.

<!--en:2294243a-->
## Bài tập

<!--en:079b218a-->
1. **Trọng số phạt gradient và độ phân giải ảnh.** Vì $\nabla_x D(x)$ có thứ nguyên nghịch đảo độ dài, trọng số phạt $\gamma$ phụ thuộc vào độ phân giải ảnh và thang giá trị điểm ảnh.
    1. Giả sử toán tử $U$ tăng mẫu ảnh $x$ cỡ $64 \times 64$ lên $128 \times 128$ bằng cách nhân bản mỗi điểm ảnh thành khối $2 \times 2$, còn $A$ lấy trung bình mỗi khối $2 \times 2$ sao cho $D' = D \circ A$ thỏa mãn $D'(Ux) = D(x)$. Hãy biểu diễn $\|\nabla D'(Ux)\|^2$ theo $\|\nabla D(x)\|^2$ và tìm trọng số phạt $\gamma'$ giúp lượng phạt ở độ phân giải $128 \times 128$ bằng đúng lượng phạt ở $64 \times 64$.
    1. Trọng số $\gamma$ phải được co giãn lại như thế nào nếu giá trị điểm ảnh được chuẩn hóa về $[0, 1]$ thay vì $[-1, 1]$?
    1. Hãy liên hệ kết quả ở câu (a) với quy tắc thực nghiệm $\gamma \propto r^2 / B$ (theo độ phân giải $r$ và cỡ batch $B$) dùng trong StyleGAN2-ADA :cite:`Karras.Aittala.Hellsten.ea.2020`.
   :exlabel:`ex_dcgan-penalty-weight-resolution`

<!--en:25d1f16f-->
1. [code] **Thống kê quá khớp bộ phê bình bất biến tỷ lệ.** Để so sánh mức ghi nhớ của bộ phê bình giữa các hàm mục tiêu có thang điểm khác nhau, :citet:`Karras.Aittala.Hellsten.ea.2020` định nghĩa

   $$
   \begin{aligned}
   r_v &= \frac{\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{holdout}}]}{\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{generated}}]}, \\
   r_t &= \mathbb{E}\big[\operatorname{sign}(D_{\textrm{train}})\big].
   \end{aligned}
   $$

    1. Hãy chứng minh rằng $r_v$ bất biến đối với mọi phép biến đổi affine dương $D \mapsto aD + c$ ($a > 0$), trong khi độ chênh thô $\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{holdout}}]$ co giãn theo $a$ còn $r_t$ phụ thuộc vào hằng số dịch $c$.
    1. Đối với bộ phê bình ghép cặp bất biến dịch chuyển, đại lượng $\mathbb{E}[\operatorname{sign}(D_{\textrm{train}} - D_{\textrm{holdout}})]$ bất biến dưới những phép biến đổi nào của $D$, và nhận giá trị bao nhiêu khi điểm số trên tập huấn luyện và tập kiểm định có cùng phân phối?
    1. Hãy sửa `train_arm` để trả về `net_D`, rồi tính $r_v$ và $\mathbb{E}[\operatorname{sign}(D_{\textrm{train}} - D_{\textrm{holdout}})]$ trên 1024 ảnh cho từng nhánh trong ba nhánh thực nghiệm.
   :exlabel:`ex_dcgan-scale-free-overfitting-statistic`

<!--en:9cc0a1eb-->
1. [code] **Độ chệch mẫu hữu hạn của FID so với KID.**
    1. Hãy tính FD và $\widehat{\mathrm{MMD}}^2$ thật đối chiếu thật giữa hai tập con rời nhau gồm $n$ ảnh sprite huấn luyện với $n \in \{250, 500, 1000, 2000, 4059\}$ qua năm phép chia ngẫu nhiên cho mỗi cỡ mẫu.
    1. Hãy khớp hồi quy tuyến tính của FD theo $1/n$ và ngoại suy tới $1/n \to 0$ (:citet:`Chong.Forsyth.2020`). Độ chệch mẫu hữu hạn tại $n = 500$ và $n = 4{,}059$ lớn cỡ nào?
    1. Hãy lặp lại phép khớp tuyến tính theo $1/n$ cho bộ sinh `RpGAN + R1 + R2` đối chiếu với tập ảnh sprite kiểm định. Vì hệ số góc theo $1/n$ phụ thuộc vào hiệp phương sai đặc trưng của bộ sinh, hãy giải thích vì sao độ chệch mẫu hữu hạn ở $n$ nhỏ có thể đảo ngược thứ hạng giữa hai bộ sinh.
   :exlabel:`ex_dcgan-measure-finite-sample-bias`

<!--en:8021cfc2-->
1. [code] **Khởi tạo trọng số và sụp đổ mode.** ● Định nghĩa độ đa dạng mẫu bằng khoảng cách đặc trưng từng đôi trung bình của các ảnh sinh trên `z_show` chia cho khoảng cách đặc trưng từng đôi trung bình của 64 ảnh sprite kiểm định.
    1. Hãy ghi lại độ đa dạng mẫu và $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$ mỗi 500 bước trong suốt 5000 bước đối với nhánh `NS` không phạt dưới khởi tạo He theo số chiều vào và dưới khởi tạo $\mathcal{N}(0, \sigma^2)$ với $\sigma \in \{0.01, 0.02, 0.05\}$. Liệu cú vọt lên của chuẩn gradient bộ phê bình có diễn ra trước sự sụt giảm độ đa dạng không?
    1. Hãy lặp lại lượt chạy khởi tạo theo số chiều vào qua ba hạt giống ngẫu nhiên và đo mức biến thiên của thời điểm sụp đổ giữa các hạt giống.
   :exlabel:`ex_dcgan-rerun-arm-classic-loss`

<!--en:abbb7a5b-->
1. **Các mômen được FID và KID nắm bắt.** ●
    1. Hãy khai triển hàm hạt nhân bậc ba của KID là $k(u, v) = (u^\top v / d + 1)^3$ bằng nhị thức Newton để chứng minh rằng đại lượng quần thể $\mathrm{MMD}^2(p, q)$ bằng

       $$\sum_{j=1}^{3} \binom{3}{j} d^{-j}\, \big\| \mathbb{E}_p[u^{\otimes j}] - \mathbb{E}_q[u^{\otimes j}] \big\|_F^2,$$

       và do đó so sánh ba mômen đầu tiên của phân phối đặc trưng.
    1. Trong không gian 1D ($d = 1$), hãy tính FID quần thể và $\mathrm{MMD}^2$ hạt nhân bậc ba giữa $p = \mathcal{N}(0, 1)$ và (i) phân phối mũ dịch chuyển $X - 1$ với $X \sim \textrm{Exp}(1)$ (kỳ vọng $0$, phương sai $1$, độ bất đối xứng $2$), cùng (ii) phân phối hỗn hợp đối xứng $\tfrac12\mathcal{N}(-a, 1 - a^2) + \tfrac12\mathcal{N}(a, 1 - a^2)$ ($0 < a < 1$).
   :exlabel:`ex_dcgan-moments-fid-kid`

<!--en:bce0717a-->
1. **Tăng cường dữ liệu không rò rỉ.** ● Gọi $F$ là toán tử lật ngang và $T_\rho r = (1 - \rho)r + \rho\,F_\# r$ là phân phối thu được khi lật mẫu từ $r$ với xác suất $\rho$.
    1. Khi chỉ lật ảnh thật với $\rho = \tfrac12$ (như trong `sample_real`), bộ sinh được huấn luyện hướng tới $T_{1/2} p$. Nếu một tỷ lệ $\alpha$ số ảnh sprite thật quay sang trái mà không có bản đối ứng quay sang phải, thì bao nhiêu phần mẫu từ bộ sinh tối ưu sẽ quay sang phải?
    1. Khi áp dụng $T_\rho$ cho cả ảnh thật lẫn ảnh sinh bên trong bộ phê bình, hãy dùng $F^2 = I$ để chứng minh $T_\rho q = T_\rho p \implies q = p$ với mọi $\rho \neq \tfrac12$ (*không rò rỉ*, :citet:`Karras.Aittala.Hellsten.ea.2020`), trong khi tại $\rho = \tfrac12$ mọi phân phối có cùng mật độ đã đối xứng hóa qua phép lật với $p$ đều không thể phân biệt được với $p$.
   :exlabel:`ex_dcgan-augmentation-leaks`

<!--en:0168d7f7-->
[Thảo luận](https://d2l.discourse.group/t/36812)

<!--en:2f3e9583-->
Mạng GAN tích chập sâu và ổn định hóa kiến trúc<br>**tích chập chuyển vị · quy ước DCGAN · EMA và hiệu chỉnh lại BatchNorm · mạng khung R3GAN không chuẩn hóa · FID, KID và precision/recall**

<!--en:35b9cdb9-->
::: {.slide title="Mở rộng từ vector phẳng lên ảnh RGB 64×64"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:a3111a77-->
Các bộ sinh MLP kết nối đầy đủ (§{sec_basic_gan}) bỏ qua tính cục bộ 2D nên chỉ tạo được hình bóng $28 \times 28$ nhiễu hạt; ảnh RGB cỡ $64 \times 64$ khó hơn nhiều:

<!--en:e10682ad-->
- **Tổng hợp không gian số chiều cao:** Một ảnh RGB cỡ $64 \times 64$ chứa $3 \times 64 \times 64 = 12{,}288$ giá trị điểm ảnh tương quan được sinh từ một mẫu tiềm ẩn $100$ chiều là $z \sim \mathcal{N}(0, I_{100})$.

<!--en:53247227-->
- **Tập dữ liệu chuẩn ($40{,}597$ ảnh sprite Pokémon):** Đổi cỡ về $64 \times 64$ và co giãn vào $[-1, 1]$, chia thành $36{,}538$ ảnh huấn luyện và $4{,}059$ ảnh kiểm tra tách biệt để đánh giá định lượng.

<!--en:fc02691c-->
- **Hai câu hỏi định hướng:** (1) Liệu các lượng phạt gradient tâm không ($R_1 + R_2$) có thay thế được BatchNorm và các thủ thuật ổn định kiến trúc? (2) Làm sao chấm điểm độ trung thực của ảnh và độ phủ mode khi không có hàm hợp lý?

<!--en:a24e26c4-->
::: {.slide title="Tăng mẫu không gian bằng tích chập chuyển vị"}

<!--en:b6eae6dc-->
[Nhân đôi độ phân giải]{.kicker}

<!--en:ad1ec1ba-->
- **Hệ phân cấp nhân đôi độ phân giải:** Chặng 1 ($k = 4, s = 1, p = 0$) chiếu $1 \times 1 \to 4 \times 4$; các chặng 2–5 ($k = 4, s = 2, p = 1$) nhân đôi kích thước không gian lần lượt qua $4 \to 8 \to 16 \to 32 \to 64$.

<!--en:b76a100f-->
- **Cạm bẫy chồng lấp kiểu bàn cờ (Odena và cộng sự, 2016):** Khi kích thước hạt nhân $k$ không chia hết cho sải bước $s$ (ví dụ $k = 3, s = 2$), các điểm ảnh đầu ra kề nhau nhận số lần chồng lấp luân phiên ($2, 1, 2, 1$), tạo ra nhiễu giả hình bàn cờ.

<!--en:e453b079-->
::: {.slide title="Kiến trúc DCGAN 2015 và các cơ chế làm ổn định"}

<!--en:fc0cea51-->
[Quy ước kiến trúc]{.kicker}

<!--en:9fa67d90-->
Radford, Metz và Chintala (2015) đã làm ổn định hàm mất mát logistic không bão hòa chưa phạt bằng năm quy ước kiến trúc:

<!--en:2bac0b35-->
1. **Hệ phân cấp thuần tích chập:** Thay toàn bộ các tầng gộp và tầng kết nối đầy đủ bằng tích chập chuyển vị trong $G$ ($512 \to 256 \to 128 \to 64 \to 3$) và tích chập có sải bước trong $D$.

<!--en:1a348546-->
2. **Chuẩn hóa theo batch:** Chuẩn hóa kích hoạt sau mọi phép tích chập, *ngoại trừ* tầng đầu ra của bộ sinh và khối đầu vào của bộ phân biệt.

<!--en:fc065211-->
3. **Hàm kích hoạt, khởi tạo và Adam:** Dùng ReLU + đầu ra $\tanh$ trong $G$; ReLU rò rỉ ($\text{slope} = 0.2$) xuyên suốt trong $D$; trọng số lấy từ $\mathcal{N}(0, 0.02^2)$; bộ tối ưu Adam với quán tính giảm $\beta_1 = 0.5$.

<!--en:e8e90be1-->
::: {.slide title="Lập trình các khối bộ sinh và bộ phê bình DCGAN" only="pytorch"}

<!--en:5a2cf839-->
[Xây dựng mã nguồn]{.kicker}

<!--en:bcce77dd-->
::: {.slide title="Lập trình các khối bộ sinh và bộ phê bình DCGAN" only="jax"}

<!--en:5a2cf839-2-->
[Xây dựng mã nguồn]{.kicker}

<!--en:2b40cbf8-->
Khởi tạo của DCGAN: hạt nhân lấy từ $\mathcal{N}(0, 0.02^2)$, hệ số tỷ lệ BatchNorm lấy từ $\mathcal{N}(1, 0.02^2)$ và trung bình trượt suy giảm với hệ số $0.9$:

<!--en:0a270180-->
::: {.slide title="Lập trình các khối bộ sinh và bộ phê bình DCGAN (tiếp)" only="jax"}

<!--en:5a2cf839-3-->
[Xây dựng mã nguồn]{.kicker}

<!--en:53de967e-->
Khối bộ sinh tăng mẫu bằng tích chập chuyển vị; khối bộ phê bình giảm mẫu bằng tích chập có sải bước:

<!--en:6859f9b8-->
::: {.slide title="Lập trình các khối bộ sinh và bộ phê bình DCGAN (mạng hoàn chỉnh)" only="jax"}

<!--en:5a2cf839-4-->
[Xây dựng mã nguồn]{.kicker}

<!--en:ad26929f-->
Xếp chồng các khối giúp ánh xạ vector tiềm ẩn 100 chiều thành ảnh RGB cỡ $64 \times 64$ rồi thu về một điểm số duy nhất:

<!--en:19d942e0-->
::: {.slide title="Trung bình trọng số EMA và hiệu chỉnh lại BatchNorm" only="pytorch"}

<!--en:b5f00f5b-->
[Giảm chấn quỹ đạo xoay]{.kicker}

<!--en:2bc5bedd-->
Vì các điểm lặp gradient minimax xoay quanh điểm cân bằng (§{sec_gan_convergence}), khối tâm của chúng nằm gần nghiệm hơn điểm lặp cuối cùng. Do đó, ta sinh mẫu từ **trung bình trượt hàm mũ (EMA)** của các tham số bộ sinh:

<!--en:c4f2d78e-->
- **Tham số hóa theo chu kỳ bán rã ($n_{1/2}$ bước, $\beta = 2^{-1/n_{1/2}}$):**
  $$\bar{\theta} \leftarrow \beta\,\bar{\theta} + (1 - \beta)\,\theta$$
  Ta đặt chu kỳ bán rã bằng $32{,}000$ ảnh ($n_{1/2} = 125$ bước với cỡ batch $256$; $500$ bước với cỡ batch $64$).

<!--en:9d2a1a2b-->
- **Cạm bẫy: Thống kê BatchNorm cũ:** Bộ đệm trung bình/phương sai trượt sao chép từ mạng đang huấn luyện không khớp với trọng số trung bình $\bar{\theta}$. Sau khi huấn luyện, ta chạy truyền xuôi $100$ batch mới ở chế độ `train()` ($0.9^{100} \approx 3 \times 10^{-5}$) để hiệu chỉnh lại bộ đệm BatchNorm cho $\bar{\theta}$.

<!--en:a2c4041d-->
::: {.slide title="Trung bình trọng số EMA và hiệu chỉnh lại BatchNorm" only="jax"}

<!--en:b5f00f5b-2-->
[Giảm chấn quỹ đạo xoay]{.kicker}

<!--en:2bc5bedd-2-->
Vì các điểm lặp gradient minimax xoay quanh điểm cân bằng (§{sec_gan_convergence}), khối tâm của chúng nằm gần nghiệm hơn điểm lặp cuối cùng. Do đó, ta sinh mẫu từ **trung bình trượt hàm mũ (EMA)** của các tham số bộ sinh:

<!--en:c4f2d78e-2-->
- **Tham số hóa theo chu kỳ bán rã ($n_{1/2}$ bước, $\beta = 2^{-1/n_{1/2}}$):**
  $$\bar{\theta} \leftarrow \beta\,\bar{\theta} + (1 - \beta)\,\theta$$
  Ta đặt chu kỳ bán rã bằng $32{,}000$ ảnh ($n_{1/2} = 125$ bước với cỡ batch $256$; $500$ bước với cỡ batch $64$).

<!--en:9d2a1a2b-2-->
- **Cạm bẫy: Thống kê BatchNorm cũ:** Bộ đệm trung bình/phương sai trượt sao chép từ mạng đang huấn luyện không khớp với trọng số trung bình $\bar{\theta}$. Sau khi huấn luyện, ta chạy truyền xuôi $100$ batch mới ở chế độ `train()` ($0.9^{100} \approx 3 \times 10^{-5}$) để hiệu chỉnh lại bộ đệm BatchNorm cho $\bar{\theta}$.

<!--en:b432368a-->
::: {.slide title="Trung bình trọng số EMA và hiệu chỉnh lại BatchNorm (tiếp)" only="jax"}

<!--en:b5f00f5b-3-->
[Giảm chấn quỹ đạo xoay]{.kicker}

<!--en:d80c2dfa-->
`average` là một bước cập nhật đã biên dịch: hàm dịch chuyển mọi tham số của bản sao về phía mô hình tức thời và sao chép các trạng thái còn lại như thống kê BatchNorm:

<!--en:93e63b94-->
::: {.slide title="Kết quả huấn luyện DCGAN trên ảnh sprite Pokémon"}

<!--en:14bf9eab-->
[Mô hình cơ sở 20 epoch]{.kicker}

<!--en:7beed333-->
Huấn luyện DCGAN trong $20$ epoch ($2{,}840$ bước ở cỡ batch $256$, $\text{lr} = 2 \times 10^{-4}, \beta_1 = 0.5$) với hàm mất mát logistic không bão hòa cổ điển tạo ra các ảnh sprite đa dạng và dễ nhận diện:

<!--en:3169b1fd-->
- **Quan sát trực quan:** Ảnh sprite sinh ra có hình dáng và bảng màu phong phú trên nền trắng, tuy vẫn còn kết cấu loang lổ ở tần số cao.

<!--en:d0193b27-->
- **Mất mát bộ phê bình dưới mức cân bằng:** Dù `loss_D` ($\sim 0.25\text{--}0.45$) luôn thấp hơn nhiều so với mức đoán ngẫu nhiên $2\log 2 \approx 1.39$, chuẩn hóa theo batch và khởi tạo $\mathcal{N}(0, 0.02^2)$ vẫn ngăn được hiện tượng sụp đổ mode.

<!--en:ae811728-->
::: {.slide title="Vì sao loại bỏ BatchNorm? Mạng khung tối giản R3GAN"}

<!--en:9ca574c2-->
[Từ mẹo thực nghiệm đến hàm mục tiêu có phạt]{.kicker}

<!--en:3f445209-->
- **Vì sao phải bỏ BatchNorm khi dùng $R_1 + R_2$?** Chuẩn hóa theo batch liên kết tất cả các mẫu trong cùng minibatch, làm sai lệch các gradient đầu vào độc lập theo từng mẫu $\nabla_{x_i} D(x_i)$ vốn bị phạt bởi $R_1$ và $R_2$.

<!--en:c1c99b0b-->
- **Kiến trúc tối giản không chuẩn hóa (lấy cảm hứng từ R3GAN, Huang và cộng sự, 2024):**
  - **Lấy mẫu lại song tuyến tính + tích chập $3 \times 3$:** Thay thế tích chập chuyển vị và tích chập có sải bước cỡ $4 \times 4$ nhằm tránh nhiễu bàn cờ.
  - **Không dùng tầng chuẩn hóa và không dùng đầu ra $\tanh$:** Cả $G$ ($2.8\text{M}$ tham số, bắt đầu từ hằng số học được cỡ $4 \times 4 \times 128$ ghép với hình chiếu của $z$) lẫn $D$ ($1.6\text{M}$ tham số) đều dùng ReLU rò rỉ ($\text{slope} = 0.2$) cùng khởi tạo He theo số chiều vào $\mathrm{Var}(w) = \frac{2}{(1 + 0.2^2)\,n_{\mathrm{in}}}$.

<!--en:b461d260-->
::: {.slide title="Lập trình bộ sinh không chuẩn hóa" layout="tight"}

<!--en:ccb020e5-->
[Kiến trúc mã nguồn]{.kicker}

<!--en:49cc584e-->
- **Gốc 4×4 + 4 chặng song tuyến tính:** Ghép một tensor hằng học được cỡ $4 \times 4 \times 128$ với vector tiềm ẩn đã chiếu, rồi tăng mẫu bằng phép lấy mẫu lại song tuyến tính + tích chập $3 \times 3$ + ReLU rò rỉ:

<!--en:dc0074ae-->
::: {.slide title="Lập trình bộ sinh không chuẩn hóa (mã nguồn)" layout="tight"}

<!--en:ccb020e5-2-->
[Kiến trúc mã nguồn]{.kicker}

<!--en:2940236e-->
::: {.slide title="Lập trình bộ phê bình không chuẩn hóa" layout="tight"}

<!--en:ccb020e5-3-->
[Kiến trúc mã nguồn]{.kicker}

<!--en:66aaa1ab-->
- **Các hàng trong batch độc lập nhau:** Đối xứng với $G$ qua bốn chặng tích chập $3 \times 3$, ReLU rò rỉ và giảm mẫu song tuyến tính xuống bản đồ đặc trưng $\phi(x)$ kích thước $4 \times 4$ mà không dùng BatchNorm:

<!--en:6259aa2e-->
::: {.slide title="Lập trình bộ phê bình không chuẩn hóa (mã nguồn)" layout="tight"}

<!--en:ccb020e5-4-->
[Kiến trúc mã nguồn]{.kicker}

<!--en:5fcdb130-->
::: {.slide title="Nghiên cứu cắt bỏ hàm mục tiêu ba nhánh có kiểm soát"}

<!--en:0663da23-->
[Thiết kế thực nghiệm]{.kicker}

<!--en:32e84cac-->
Ta huấn luyện mạng khung không chuẩn hóa ba lần từ cùng trọng số khởi tạo (Adam $\beta_1 = 0$, $\beta_2 = 0.99$, $\text{lr} = 2 \times 10^{-4}$, cỡ batch $64$, lật ngang, chu kỳ bán rã EMA $500$ bước), mỗi lần chỉ thay đổi một thành phần của hàm mục tiêu:

<!--en:8162d4c0-->
| Nhánh thực nghiệm | Mất mát bộ phê bình $L(D)$ | Lượng phạt gradient $\frac{\gamma}{2}(R_1 + R_2)$ | Số bước huấn luyện | Giả thuyết kiểm chứng |

<!--en:fa0fcd32-->
| **`NS`** | Logistic cổ điển (`gan_loss_D`) | $\gamma = 0$ (không dùng) | $6{,}000$ | Mạng khung thuần túy có huấn luyện được khi không có BatchNorm hay lượng phạt? |

<!--en:fdf2ee61-->
| **`NS + R1 + R2`** | Logistic cổ điển (`gan_loss_D`) | $\gamma = 10$ | $12{,}000$ | Lượng phạt tâm không $R_1 + R_2$ có thay thế được BatchNorm? |

<!--en:35dbe314-->
| **`RpGAN + R1 + R2`** | Ghép cặp tương đối tính (`rpgan_loss_D`) | $\gamma = 10$ | $12{,}000$ | Xếp hạng theo cặp có cải thiện so với mất mát log cổ điển có phạt? |

<!--en:01dba6a4-->
::: {.slide title="Độ dốc bộ phê bình, độ chính xác cặp và trọng số hạng" layout="tight"}

<!--en:2b547e79-->
[Đường vết động lực huấn luyện]{.kicker}

<!--en:b0b9dd59-->
Ghi nhật ký $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$, độ chính xác xếp hạng theo cặp $\hat{P}(D(x) > D(x'))$ và trọng số hạng tương đối tính $w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$ mỗi $250$ bước giải thích vì sao lượt chạy không phạt bị sụp đổ:

<!--en:dd7363ec-->
- **Độ dốc bộ phê bình ($\mathbb{E}_x\|\nabla_x D\|^2$, trái):** Không có $R_1 + R_2$, chuẩn gradient của bộ phê bình leo cao gấp $100\times$ ($1\text{--}8$ so với $\sim 0.01$ ở hai nhánh có phạt).

<!--en:273f7849-->
- **Độ chính xác so với trọng số hạng (giữa và phải):** Cả ba bộ phê bình đều xếp đúng thứ tự $> 90\%$ số cặp, nên chỉ nhìn độ chính xác xếp hạng sẽ không cảnh báo được sự sụp đổ. Tuy nhiên, bộ phê bình không phạt đẩy $w_{\mathrm{Rp}}$ xuống dưới $0.15$, trong khi các bộ phê bình có phạt giữ biên logit nhỏ ($w_{\mathrm{Rp}} \in [0.25, 0.40]$, hiệu trung vị $\approx 0.7$).

<!--en:b8b95539-->
::: {.slide title="So sánh trực quan: lượng phạt ngăn sụp đổ mode"}

<!--en:2112c738-->
[Lưới ảnh sprite sinh ra]{.kicker}

<!--en:21457778-->
Đánh giá cả bốn bộ sinh EMA trên cùng $64$ vector tiềm ẩn `z_show`:

<!--en:89c9a9fc-->
- Không có BatchNorm hay $R_1 + R_2$, nhánh `NS` không phạt sụp đổ hoàn toàn thành một bề mặt xám đồng nhất, trong khi hai nhánh có phạt (`NS + R1 + R2` và `RpGAN + R1 + R2`) tạo ra các hình ảnh sprite sắc nét, đa dạng trên nền trắng sạch.

<!--en:c6e73c89-->
::: {.slide title="Đánh giá trên không gian đặc trưng: FID và KID" layout="tight"}

<!--en:f0159241-->
[Thước đo chất lượng định lượng]{.kicker}

<!--en:54199155-->
Để so sánh định lượng các bộ sinh, ta nhúng ảnh thật và ảnh sinh qua một bộ trích xuất đặc trưng tiền huấn luyện $\phi(x) \in \mathbb{R}^d$ rồi tính khoảng cách dạng đóng giữa hai phân phối đặc trưng:

<!--en:24f70f07-->
- **Khoảng cách Fréchet Inception (FID; Heusel và cộng sự, 2017):** Khớp hai phân phối Gauss $\mathcal{N}(\mu_p, \Sigma_p)$ và $\mathcal{N}(\mu_q, \Sigma_q)$ cho đặc trưng ảnh thật và ảnh sinh, rồi tính bình phương khoảng cách $W_2$:
  $$\mathrm{FID} = \|\mu_p - \mu_q\|^2 + \operatorname{tr}\!\Big(\Sigma_p + \Sigma_q - 2\big(\Sigma_p^{1/2}\Sigma_q\Sigma_p^{1/2}\big)^{1/2}\Big)$$
  Nắm bắt hai mômen đầu tiên; chịu độ chệch hiệp phương sai mẫu hữu hạn dương cỡ $O(1/n)$.

<!--en:cd71c20c-->
- **Khoảng cách hạt nhân Inception (KID; Bińkowski và cộng sự, 2018):** Ước lượng không chệch $\widehat{\mathrm{MMD}}^2$ dùng hàm hạt nhân đa thức bậc ba $k(u, v) = (u^\top v / d + 1)^3$ (so sánh đến mômen bậc 3; không chệch với mọi cỡ mẫu $n$).

<!--en:1b1c670f-->
::: {.slide title="Đánh giá trên không gian đặc trưng: FID và KID (mã nguồn)" layout="tight"}

<!--en:f0159241-2-->
[Thước đo chất lượng định lượng]{.kicker}

<!--en:787c5433-->
::: {.slide title="Độ trung thực so với độ phủ: precision và recall k-NN" layout="tight"}

<!--en:20d5e8e3-->
[Ước lượng miền giá bằng k-NN]{.kicker}

<!--en:bd718e29-->
Một khoảng cách đơn lẻ như FID hay KID gộp lẫn **độ trung thực mẫu kém** (nhiễu giả phi thực tế) với **độ phủ mode kém** (bỏ sót mode). Kynkäänniemi và cộng sự (2019) tách riêng hai khía cạnh này bằng các hình cầu $K$ láng giềng gần nhất ($K = 3$) trong không gian đặc trưng:

<!--en:0b363998-->
- Quanh mỗi đặc trưng thật $\phi(x_i)$, dựng hình cầu Euclid $B(\phi(x_i), r_i)$ chạm tới láng giềng thật gần thứ $K$; định nghĩa $B(\phi(x'_j), r'_j)$ tương tự trên các đặc trưng sinh:
  $$\mathrm{precision} = \frac{1}{n_q}\sum_{j=1}^{n_q}\mathbb{1}\!\left[\phi(x'_j) \in \bigcup_i B\big(\phi(x_i), r_i\big)\right]$$
  $$\mathrm{recall} = \frac{1}{n_p}\sum_{i=1}^{n_p}\mathbb{1}\!\left[\phi(x_i) \in \bigcup_j B\big(\phi(x'_j), r'_j\big)\right]$$

<!--en:9b53153e-->
- Khi bộ sinh sụp đổ về một đầu ra duy nhất, bán kính $r'_j \to 0$, kéo **$\mathrm{recall} \to 0$**.

<!--en:b718d984-->
::: {.slide title="Độ trung thực so với độ phủ: precision và recall k-NN (mã nguồn)" layout="tight"}

<!--en:20d5e8e3-2-->
[Ước lượng miền giá bằng k-NN]{.kicker}

<!--en:e5215078-->
::: {.slide title="Chấm điểm các lượt chạy so với mức sàn thật đối chiếu thật" layout="tall-output"}

<!--en:8ac029fe-->
[Chấm điểm 4059 ảnh sprite]{.kicker}

<!--en:5bed6823-->
Dùng đặc trưng 128 chiều từ bộ phân loại CIFAR-10 gồm 3 khối `FeatureCNN` (ảnh sprite cỡ $64 \times 64$ được gộp trung bình xuống $32 \times 32$), ta chấm điểm $n = 4{,}059$ mẫu sinh so với $4{,}059$ ảnh sprite kiểm định qua hai lần lấy mẫu tiềm ẩn độc lập:

<!--en:03af1577-->
- **1. Mức sàn thật đối chiếu thật:** Hai tập ảnh thật rời nhau đạt $\mathrm{FD} \approx 0.18$ (độ chệch hiệp phương sai mẫu hữu hạn), $\widehat{\mathrm{MMD}}^2 \approx 0.000$ và precision/recall đạt $0.95$.

<!--en:b563e641-->
::: {.slide title="Chấm điểm các lượt chạy so với mức sàn thật đối chiếu thật (tiếp)"}

<!--en:8ac029fe-2-->
[Chấm điểm 4059 ảnh sprite]{.kicker}

<!--en:335de6ba-->
- **2. Nhánh sụp đổ so với nhánh có phạt:** Nhánh `NS` không phạt đạt $\mathrm{FD} \approx 64\text{--}72$ với $\mathrm{recall} = 0.00$; bổ sung $R_1 + R_2$ giảm FD đi mười lần ($\sim 3.5\text{--}5.5$) và khôi phục precision lên $\sim 0.35\text{--}0.4$ cùng recall lên $\sim 0.4$.

<!--en:2da0588a-->
- **3. Tính bất biến của mạng đặc trưng:** Vì phép gộp $2 \times 2$ trước khi đưa vào mạng `FeatureCNN` cỡ $32 \times 32$ làm mượt các vết loang tần số cao của DCGAN, DCGAN đạt FD thấp nhất ($\sim 2.0$) dù nhìn loang lổ hơn ở độ phân giải $64 \times 64$.

<!--en:db5473ce-->
::: {.slide title="Nội suy không gian tiềm ẩn so với trộn mờ điểm ảnh"}

<!--en:76209c44-->
[Kiểm tra độ trơn của đa tạp]{.kicker}

<!--en:59b3813b-->
Để kiểm tra xem `RpGAN + R1 + R2` có học được đa tạp ảnh trơn thay vì học thuộc các mẫu rời rạc hay không, ta nội suy tuyến tính giữa $64$ cặp mã tiềm ẩn theo $z_t = (1 - t)z_0 + t z_1$ ($t \in [0, 1]$) và so sánh $G(z_t)$ với phép trộn mờ từng điểm ảnh $(1 - t)G(z_0) + t G(z_1)$:

<!--en:97326296-->
- **Chuyển tiếp nằm trên đa tạp:** Các bước tiềm ẩn trung gian duy trì trọn vẹn precision đặc trưng 3-NN của bộ sinh ($\sim 0.35\text{--}0.38$) và chuyển đổi mượt mà về hình dạng lẫn màu sắc mà không nhảy bậc rời rạc.

<!--en:542afbe6-->
- **Trộn mờ lệch khỏi đa tạp:** Phép pha trộn trực tiếp từng điểm ảnh tạo ra ảnh chồng bóng ma khiến precision đặc trưng sụt giảm một nửa ($\sim 0.18\text{--}0.21$).

<!--en:f14e1a83-->
::: {.slide title="Quá khớp bộ phê bình và tăng cường dữ liệu không rò rỉ"}

<!--en:3573544c-->
[Cạm bẫy khái quát hóa trên dữ liệu nhỏ]{.kicker}

<!--en:d16ea3fa-->
- **Nguy cơ quá khớp trên tập dữ liệu nhỏ:** Dưới $R_1 + R_2$, độ chênh điểm huấn luyện–kiểm định của bộ phê bình rất nhỏ ($+0.02\text{--}0.05$) trên $36{,}538$ ảnh sprite, nhưng các tập dữ liệu nhỏ hơn đòi hỏi tăng cường dữ liệu để ngăn bộ phê bình học thuộc lòng.

<!--en:d5350e55-->
- **Vì sao chỉ tăng cường ảnh thật lại gây rò rỉ:** Áp dụng phép lật ngẫu nhiên $T_\rho$ chỉ cho ảnh thật sẽ huấn luyện $G$ khớp với $T_\rho p$ (sinh ra cả bản sao quay mặt sang phải của những loài sprite vốn chỉ quay mặt sang trái).

<!--en:791eb4be-->
- **Tăng cường không rò rỉ (ADA / DiffAugment):** Áp dụng phép biến đổi khả nghịch $T_\rho$ ($\rho \neq \frac{1}{2}$) cho **cả** ảnh thật lẫn ảnh sinh bên trong $D$ để $T_\rho q = T_\rho p \implies q = p$.

<!--en:1d3250fe-->
::: {.slide title="Kiểm tra khái niệm: tích chập, thước đo và phép lật ảnh"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:8bc0297f-->
Hãy kiểm tra mức độ nắm vững kiến trúc GAN tích chập và các thước đo đánh giá:

<!--en:9738d455-->
1. **Quy luật co giãn $\gamma$ theo độ phân giải:** Giả sử ảnh $x$ cỡ $64 \times 64$ được tăng mẫu lên $128 \times 128$ bằng cách nhân bản mỗi điểm ảnh thành một khối $2 \times 2$ ($Ux$), còn bộ phê bình $D'(Ux) = D(x)$ ở độ phân giải $128 \times 128$ lấy trung bình từng khối $2 \times 2$ ngược trở lại. Đại lượng $\|\nabla D'(Ux)\|^2$ quan hệ thế nào với $\|\nabla D(x)\|^2$, và $\gamma'$ phải co giãn ra sao theo độ phân giải $r$ để lượng phạt giữ nguyên bất biến?

<!--en:1fc8339e-->
2. **Chẩn đoán kiểu lỗi từ precision và recall:** Bộ sinh A đạt $(\text{precision}, \text{recall}) = (0.78, 0.01)$, còn Bộ sinh B đạt $(\text{precision}, \text{recall}) = (0.12, 0.68)$. Mỗi bộ sinh mắc phải kiểu lỗi nào?

<!--en:557b98b6-->
**Đáp án:**

<!--en:b2c4dafe-->
1. Vì mỗi điểm ảnh của $x$ được chia đều cho $4$ điểm ảnh của $Ux$ với trọng số $\frac{1}{4}$ mỗi điểm, ta có $\|\nabla D'(Ux)\|^2 = 4 \cdot \frac{1}{16}\|\nabla D(x)\|^2$ $= \mathbf{\frac{1}{4}\|\nabla D(x)\|^2}$. Để giữ lượng phạt bất biến khi độ phân giải tăng gấp đôi, trọng số phạt phải tăng gấp bốn: **$\gamma' = 4\gamma \propto r^2$**.

<!--en:8e071ade-->
2. **Bộ sinh A** có precision cao nhưng recall gần bằng không: mô hình bị **sụp đổ mode** (chỉ phát ra các mẫu chân thực từ một hoặc vài mode). **Bộ sinh B** có precision thấp nhưng recall cao: mô hình bao phủ rộng miền giá dữ liệu nhưng sinh ra nhiều **ảnh ngoại lai nhiễu / độ trung thực thấp**.

<!--en:ffd482b1-->
::: {.slide title="Kiểm tra khái niệm: tích chập, thước đo và phép lật ảnh (tiếp)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:1d3a1a7c-->
3. **Rò rỉ phép lật ngang:** Giả sử tỷ lệ $\alpha$ số ảnh sprite thật quay sang trái mà không có bản đối ứng quay sang phải, trong khi mọi ảnh sprite còn lại đều đối xứng gương. Nếu chỉ ảnh huấn luyện thật được lật với xác suất $\frac{1}{2}$, thì tỷ lệ mẫu sinh ra từ bộ sinh tối ưu quay mặt sang phải là bao nhiêu?

<!--en:23db34b8-->
**Đáp án:**

<!--en:9731ed3c-->
3. Bộ sinh sẽ khớp với phân phối đã đối xứng hóa qua phép lật $T_{1/2}p$, trong đó một nửa khối lượng bất đối xứng quay sang trái $\alpha$ bị lật sang phải – vì vậy một tỷ lệ **$\alpha / 2$** số mẫu sinh ra sẽ quay sang phải.

<!--en:4ae564a6-->
::: {.slide title="Tóm tắt: GAN tích chập và đánh giá ảnh sinh"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:c1d616dd-->
- **Từ các quy ước DCGAN đến R3GAN:** Lấy mẫu lại song tuyến tính + tích chập $3 \times 3$ loại bỏ nhiễu bàn cờ của tích chập chuyển vị, đồng thời việc bỏ BatchNorm giữ cho các hàng trong batch độc lập nhau để tính chính xác lượng phạt gradient $R_1 + R_2$ trên từng mẫu.

<!--en:98821b57-->
- **Trung bình trọng số EMA:** Làm mượt các quỹ đạo xoay minimax ($\bar{\theta} \leftarrow \beta\bar{\theta} + (1-\beta)\theta$); cần chạy $100$ lượt `train()` mới để hiệu chỉnh lại bộ đệm BatchNorm khi mạng có dùng BatchNorm.

<!--en:abe10f69-->
- **Các thước đo đặc trưng bổ trợ nhau:** Hiệu chuẩn **FID** theo mức sàn $+O(1/n)$ thật đối chiếu thật, dùng **KID** để so sánh không chệch ở cỡ mẫu $n$ hữu hạn, và báo cáo **precision cùng recall dựa trên $K$-NN** nhằm tách bạch độ trung thực với độ phủ mode.
