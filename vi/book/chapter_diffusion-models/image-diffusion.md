<!--en:27f116f9-->
# Khuếch tán cho ảnh

<!--en:9cb27159-->
Phép hồi quy vận tốc, ODE dòng xác suất và chuỗi tổ tiên trong :numref:`sec_diffusion-gaussian-paths` và :numref:`sec_diffusion-integration` đều áp dụng được ở bất kỳ số chiều $d$ nào. Mở rộng quy mô từ mặt phẳng ($d = 2$) lên ảnh Fashion-MNIST cỡ $28 \times 28$ ($d = 784$) đòi hỏi bốn thành phần thực tiễn:

<!--en:25684d19-->
1. **Kiến trúc:** Mạng U-Net đa độ phân giải :cite:`Ronneberger.Fischer.Brox.2015,ho2020denoising` kết hợp cổ chai thô cỡ $7 \times 7$ cho cấu trúc toàn cục của ảnh với các kết nối tắt ở độ phân giải đầy đủ cho chi tiết không gian tinh mịn, được điều kiện hóa theo vector embedding thời gian và lớp trong mọi khối phần dư.

<!--en:1503cba9-->
2. **Công thức huấn luyện:** Trung bình trượt mũ (EMA) của các tham số mô hình và kỹ thuật *dropout nhãn* (label dropout) ngẫu nhiên trong lúc huấn luyện để một mạng duy nhất học đồng thời trường vận tốc có điều kiện và không điều kiện.

<!--en:b70055c9-->
3. **Đánh giá:** Khoảng cách Fréchet (FD) :cite:`Heusel.Ramsauer.Unterthiner.ea.2017` giữa phân phối đặc trưng của ảnh thật và ảnh sinh được trích xuất bởi một bộ phân loại chuyên biệt, có hiệu chuẩn theo sàn tham chiếu mẫu hữu hạn.

<!--en:579cb42d-->
4. **Dẫn hướng:** *Dẫn hướng không cần bộ phân loại* (classifier-free guidance – CFG) :cite:`Dhariwal.Nichol.2021,Ho.Salimans.2022`, ngoại suy dọc theo hiệu giữa dự đoán có điều kiện và không điều kiện nhằm đánh đổi độ đa dạng của mẫu lấy tính điển hình của lớp.

<!--en:4b6d1696-->
Ta lập trình và đo đạc cả bốn thành phần trên Fashion-MNIST bằng một mạng U-Net quy mô 1.2M tham số có thể huấn luyện trên một GPU đơn lẻ.

<!--en:eaad75ed-->
## Mạng U-Net khử nhiễu

<!--en:bddf861d-->
### Kết nối tắt, đa độ phân giải và embedding thời gian

<!--en:d786d18b-->
Mạng `TimeMLP` trong :numref:`sec_diffusion-gaussian-paths` nhận vào một điểm cùng một thời điểm rồi trả về một điểm có cùng cỡ. Mạng xử lý ảnh cũng giữ nguyên giao ước đó: đầu vào là ảnh nhiễu $\mathbf{x}_t$ và thời gian $t$, đầu ra là một dự đoán có cùng kích thước – ở đây là vận tốc. Phép tích chập rất hợp với ảnh, nhưng nếu chỉ xếp chồng các tầng tích chập $3 \times 3$ ở độ phân giải đầy đủ thì mỗi điểm ảnh đầu ra chỉ phụ thuộc vào một cửa sổ nhỏ của đầu vào, trong khi ở mức nhiễu cao mạng phải nhìn toàn bộ bức ảnh mới quyết định được một vệt mờ là chiếc giày hay chiếc túi.

<!--en:ad467f8a-->
U-Net hoạt động đồng thời ở nhiều độ phân giải. Bộ mã hóa giảm một nửa độ phân giải hai lần, từ $28 \times 28$ xuống $14 \times 14$ rồi $7 \times 7$, đồng thời nhân đôi số kênh một lần từ 64 lên 128 để một phép tích chập $3 \times 3$ ở đáy mạng bao quát phần lớn bức ảnh; sau đó bộ giải mã lấy mẫu lên trở lại $28 \times 28$. Nếu chỉ có tầng cổ chai thì chi tiết mảnh như đường biên ống tay áo hay các sọc trên giày thể thao sẽ bị mất, vì vậy tại mỗi độ phân giải bộ giải mã còn nhận thêm đặc trưng của bộ mã hóa ở cùng độ phân giải đó ghép nối vào đặc trưng của chính nó. Những *kết nối tắt* (skip connection) này tạo nên hình chữ U đặc trưng của mạng (:numref:`fig_diffusion-unet`). Ronneberger và cộng sự thiết kế kiến trúc này để phân vùng các cấu trúc trong ảnh hiển vi – bài toán đòi hỏi gán một nhãn cho từng điểm ảnh: đầu ra có cùng cỡ với đầu vào và phụ thuộc vào cả toàn cảnh bức ảnh lẫn chi tiết tại từng điểm ảnh. Một bộ khử nhiễu cũng đòi hỏi đúng điều đó.

<!--en:74a12e60-->
![Mạng U-Net của mục này. Hai chặng giảm mẫu, một cổ chai ở $7 \times 7$ và hai chặng tăng mẫu, kèm các kết nối tắt ghép nối đặc trưng của bộ mã hóa với đặc trưng của bộ giải mã ở cùng độ phân giải. Thời gian và nhãn lớp được nhúng thành embedding, đưa qua một MLP nhỏ rồi cộng vào bên trong mọi khối.](../img/mdl-diffusion-unet.svg)

<!--en:ffc3e4b4-->
Một mạng duy nhất đảm nhiệm khử nhiễu ở mọi mức nhiễu, trong khi dự đoán tối ưu lại thay đổi theo mức nhiễu: gần $t = 0$ ảnh sạch gần như chính là đầu vào, còn tại $t = 1$ ta chỉ có thể đoán bằng trung bình trên nhiều ảnh. Do đó thông tin thời gian được đưa vào mọi khối. Hàm `d2l.time_embedding` của :numref:`sec_diffusion-denoising` ánh xạ $t$ sang các hàm sin và cosin ở 64 tần số cách đều theo cấp số nhân từ 1 đến 64 radian trên mỗi đơn vị thời gian. Đây chính là cách xây dựng mã hóa vị trí trong :numref:`sec_positional-information`, nhưng chọn tần số cho thời gian trong đoạn từ 0 đến 1 thay vì vị trí lên tới hàng nghìn, nhờ vậy các mức nhiễu gần nhau vẫn có đặc trưng khác biệt rõ rệt. Một MLP hai tầng biến chúng thành một vector duy nhất, rồi mỗi khối cộng một phép chiếu học được của vector đó vào bản đồ đặc trưng của mình, mỗi kênh một hệ số điều chỉnh.

<!--en:02724180-->
Mỗi khối áp dụng hai phép tích chập $3 \times 3$ kèm chuẩn hóa theo nhóm (group normalization), cộng phép chiếu của vector embedding điều kiện vào giữa hai phép tích chập đó và giữ một kết nối phần dư bao ngoài cả hai. Chuẩn hóa theo nhóm tính các thống kê trên từng nhóm kênh trong phạm vi một ảnh duy nhất, nên không giống chuẩn hóa theo batch, nó không trộn lẫn thống kê của các ảnh đang ở những mức nhiễu khác nhau.

<!--en:eb29fac0-->
`d2l.Conv` là `nnx.Conv` với trọng số và hệ số điều chỉnh lấy từ $U(-a, a)$, $a = 1/\sqrt{\textrm{fan-in}}$, giống như cách `d2l.Linear` khởi tạo cho các tầng kết nối đầy đủ, thay vì mặc định của Flax là trọng số chuẩn LeCun và hệ số điều chỉnh bằng 0.

<!--en:bf715ecd-->
Mạng U-Net giảm kích thước xuống $7 \times 7$ bằng hai phép tích chập có sải bước 2 rồi tăng kích thước ngược lên bằng phép lấy mẫu lên láng giềng gần nhất cho khớp với cỡ của từng kết nối tắt.

<!--en:e36c3e4b-->
Một mạng như vậy lưu trữ tham số ở đâu và tiêu tốn phép tính ở đâu? Một phép tích chập $3 \times 3$ có cùng số trọng số ở mọi độ phân giải nhưng chạy một lần trên mỗi điểm ảnh, nên cùng một tầng ấy tại $28 \times 28$ tốn chi phí tính toán gấp mười sáu lần so với tại $7 \times 7$. Ta xây dựng mạng với 64 kênh ở độ phân giải đầy đủ cho mười lớp, rồi đếm cả số tham số lẫn số phép tính tại từng độ phân giải.

<!--en:5f11c1a9-->
Hai mức độ phân giải thấp hơn nắm giữ bốn phần năm tổng số tham số nhưng chỉ tốn hai phần năm khối lượng số học; mức độ phân giải đầy đủ chỉ giữ một phần sáu số tham số nhưng ngốn hơn một nửa số phép tính. Tại $7 \times 7$, cổ chai chứa 38% số trọng số nhưng chỉ chiếm 8% số phép nhân-cộng. Tăng chiều sâu ở độ phân giải thấp rất rẻ, và đó là lý do U-Net đặt các tầng rộng nhất ở đáy mạng. Mỗi lần đánh giá mạng tiêu tốn khoảng một phần tư tỷ phép nhân-cộng – con số đáng ghi nhớ khi ta đếm xem sinh một mẫu cần bao nhiêu lần gọi mạng.

<!--en:7d6a41f2-->
Đây là một mạng U-Net được tối giản có chủ đích. Quy mô 1.2 triệu tham số của nó chỉ bằng một phần ba mươi so với 35.7 triệu tham số của mô hình CIFAR-10 trong :citet:`ho2020denoising`. Mô hình kia hoạt động ở bốn độ phân giải với hai khối phần dư tại mỗi mức, bổ sung tự chú ý ở $16 \times 16$ cùng dropout; mã nguồn công bố của họ còn khởi tạo phép tích chập cuối cùng của mọi khối bằng 0 để ban đầu mỗi khối hoạt động đúng như nhánh kết nối tắt. Ta không dùng chi tiết nào trong số đó mà các mẫu sinh bên dưới vẫn nhận diện rõ từng món trang phục. Từ năm 2024, hầu hết các mô hình sinh ảnh cỡ lớn mới đã thay U-Net bằng kiến trúc transformer hoạt động trên các mảnh của ảnh nén, đặt điều kiện theo prompt văn bản thay vì theo lớp (:numref:`sec_diffusion-latent`); toàn bộ phần còn lại của mục này vẫn giữ nguyên không đổi.

<!--en:8dbecdbc-->
### Đặt điều kiện theo lớp

<!--en:bdc05c46-->
Nhãn lớp chỉ là thêm một đầu vào nữa, và U-Net đã có sẵn chỗ cho những đầu vào như thế: vector embedding mà mọi khối đều cộng vào đặc trưng của mình. Một bảng tra gồm một vector học được cho mỗi lớp sẽ cung cấp vector của nhãn, rồi cộng nó vào đặc trưng thời gian trước khi đi qua MLP. Bảng này có thêm một hàng phụ cho *nhãn rỗng* $\varnothing$ (ở đây ứng với chỉ số 10), biểu thị trạng thái "không cho biết lớp".

<!--en:c6f1203e-->
Trong quá trình huấn luyện, ta thay thế ngẫu nhiên mỗi nhãn bằng nhãn rỗng với xác suất $0.1$, bước này gọi là *dropout nhãn*. Khi đó cùng một mạng sẽ học hai dự đoán: $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t, c)$ là vận tốc của các ảnh thuộc lớp $c$, và $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t, \varnothing)$ là vận tốc của toàn bộ tập Fashion-MNIST được huấn luyện trên cứ mười mẫu thì có một mẫu. Vì sao lại dạy mạng phớt lờ nhãn được cung cấp? Kỹ thuật dẫn hướng ở cuối mục này (:numref:`subsec_diffusion-images-guided`) cần dự đoán không nhãn làm mốc cơ sở cho dự đoán có nhãn, và dropout nhãn cung cấp ngay dự đoán ấy trong cùng một mạng với chi phí gần như bằng không. :citet:`Ho.Salimans.2022` nhận thấy tỷ lệ dropout $0.1$ và $0.2$ hiệu quả hơn $0.5$: đường cơ sở cần ít dữ liệu hơn so với các dự đoán có điều kiện mà nó phục vụ.

<!--en:a9246ac1-->
Bộ lấy mẫu chỉ tích phân một trường theo $(\mathbf{x}, t)$. Hàm `conditional` cố định nhãn $c$ của cả batch và biến mạng thành trường $(\mathbf{x}, t) \mapsto \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t, c)$.

<!--en:da03adbc-->
## Huấn luyện và lấy mẫu

<!--en:d3627ede-->
### Hàm mất mát và chi phí tính toán

<!--en:675be86d-->
Hàm mất mát ở đây chính là hàm mất mát trong :numref:`sec_diffusion-gaussian-paths` nhưng thay điểm bằng ảnh. Ta lấy một ảnh sạch $\mathbf{x}_0$ trong đoạn $[-1, 1]$ cùng nhãn của nó, một thời điểm $t$ phân phối đều trên $[0, 1]$ và nhiễu $\boldsymbol{\epsilon}$, rồi tạo $\mathbf{x}_t = (1 - t)\, \mathbf{x}_0 + t\, \boldsymbol{\epsilon}$ trên đường đi tuyến tính. Đầu ra của mạng được hồi quy lên vận tốc có điều kiện $\boldsymbol{\epsilon} - \mathbf{x}_0$ với sai số bình phương lấy trung bình trên toàn bộ các điểm ảnh. Điểm bổ sung duy nhất là dropout nhãn do `batch_fn` áp dụng cho mỗi batch gồm 128 ảnh.

<!--en:3a912870-->
Hàm `d2l.train_regression` của :numref:`sec_diffusion-denoising` chạy bộ tối ưu Adam trên hàm mất mát này và trả về mạng đã huấn luyện, trung bình trượt của bộ trọng số cùng chuỗi giá trị mất mát. Ta dùng tốc độ học hằng $10^{-3}$ trong 15 000 bước cập nhật; :citet:`ho2020denoising` huấn luyện với tốc độ học $2 \cdot 10^{-4}$ trong 800 000 bước cập nhật, nhiều hơn gấp hơn năm mươi lần.

<!--en:cc23ff34-->
Huấn luyện lại là phần rẻ hơn trong mục này. Toàn bộ quá trình huấn luyện đưa $15{,}000 \times 128
\approx 1.9$ triệu lượt ảnh đi xuôi và đi ngược qua mạng. Trong khi đó, các tập mẫu ta sinh bên dưới – một số dùng tới một nghìn bước mỗi ảnh – cần khoảng 20 triệu lần đánh giá mạng: gấp ba rưỡi khối lượng số học của quá trình huấn luyện nếu tính một lượt lan truyền ngược tương đương hai lượt truyền xuôi. Sinh mẫu từ mô hình khuếch tán có thể đắt đỏ hơn cả việc dạy mô hình sinh mẫu, và phần lớn nội dung còn lại của chương này xoay quanh việc cắt giảm chi phí ấy. Trên một GPU RTX 4090, toàn bộ mục này chạy chưa đầy một giờ; trên CPU sẽ mất nhiều giờ liền. Bạn đọc không có GPU có thể chấm điểm trên 1000 mẫu thay vì 5000 mẫu rồi đối chiếu kết quả với giá trị tham chiếu ở mức 1000 ảnh được ta tính bên dưới.

<!--en:b3078e83-->
Mất mát trên mỗi điểm ảnh, lấy trung bình theo từng cụm 100 bước cập nhật, giảm từ khoảng 0.5 xuống khoảng 0.2, phần lớn mức giảm diễn ra ngay trong một nghìn bước cập nhật đầu tiên. Đường cong đi ngang cao hơn hẳn 0 vì sàn của nó là phương sai có điều kiện của mục tiêu vận tốc (:numref:`sec_diffusion-gaussian-paths`): khi $t$ lớn, có rất nhiều ảnh sạch cùng tương thích với một ảnh nhiễu.

<!--en:04def3e0-->
### Mẫu sinh và dự đoán dọc đường đi

<!--en:5662be3d-->
Để lấy mẫu, hàm `d2l.make_pred` của :numref:`sec_diffusion-integration` biến một trường thành bộ dự đoán ảnh sạch và nhiễu, còn `d2l.ode_sample` tích phân ODE dòng xác suất từ $t = 1$ về $t = 0$, ở đây dùng 50 bước Euler. Hàm `generate` nhận trường làm đối số, mặc định là `conditional`; phần dẫn hướng sau này sẽ truyền vào một trường khác. Hàm sinh $n$ ảnh theo từng cụm, trong đó ảnh thứ $i$ thuộc lớp $i \bmod 10$. Nhiễu khởi tạo được sinh từ một hạt giống ngẫu nhiên (mặc định bằng 0 nếu không nói khác), nên hai lời gọi có cùng hạt giống chỉ khác nhau đúng ở thành phần mà ta chủ động thay đổi.

<!--en:124974fe-->
Mỗi cột biểu diễn bốn mẫu sinh của cùng một lớp. Phần lớn đều nhận ra rõ đúng món đồ của lớp được yêu cầu với phom dáng, họa tiết và sắc độ đa dạng; một vài mẫu còn biến dạng, và áo sơ mi, áo len chui đầu cùng áo khoác khá khó phân biệt với nhau – điều vốn cũng xảy ra ngay trên ảnh thật.

<!--en:2edc7e6d-->
Ở mọi mức nhiễu, bộ lấy mẫu đều đặt cho mạng cùng một câu hỏi: bức ảnh sạch nào nằm ẩn phía sau ảnh nhiễu này? Để xem mạng còn trả lời được tới đâu ở từng mức nhiễu, hàng đầu tiên bên dưới làm nhiễu một ảnh kiểm tra – một đôi bốt cổ ngắn – tại sáu thời điểm trên đường đi tuyến tính. Hàng thứ hai hiển thị ảnh sạch $\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\, \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t, c)$ mà mạng suy ra tại từng thời điểm đó khi biết nhãn. Ta có thể đoán trước cả hai đầu của hàng thứ hai. Tại $t = 0$, đầu vào chính là bức ảnh gốc. Tại $t = 1$, đầu vào chỉ còn nhiễu thuần túy, nên một mạng huấn luyện bằng sai số bình phương sẽ dự đoán kỳ vọng hậu nghiệm (:numref:`sec_diffusion-denoising`) dựa trên thông tin duy nhất còn sót lại là nhãn: ảnh huấn luyện trung bình của lớp đó. Hai dòng in đầu tiên cho biết khoảng cách căn trung bình bình phương trên mỗi điểm ảnh từ từng $\hat{\mathbf{x}}_0$ tới ảnh gốc và tới ảnh trung bình của lớp.

<!--en:b00d9f06-->
Hàng thứ ba chuyển sang chính bộ lấy mẫu. Nó xuất phát từ nhiễu mới rồi đi 50 bước Euler của `euler50` hướng tới một đôi bốt cổ ngắn, đồng thời tại $t = 1, 0.8, \ldots, 0.2$ ghi lại bức ảnh sạch mà mạng ngầm dự đoán dọc đường. Cột $t = 0$ chứa mẫu hoàn chỉnh cuối cùng, và dòng in cuối cho biết khoảng cách từ mỗi dự đoán dọc đường tới mẫu hoàn chỉnh đó.

<!--en:ada20c17-->
Cả hai đầu mút đều khớp với dự đoán lý thuyết: tại $t = 1$, ảnh dự đoán cách đôi bốt trung bình chưa tới 0.07 nhưng cách ảnh gốc hơn 0.4. Ở khoảng giữa, mạng nhìn tốt hơn mắt thường của chúng ta. Tại $t = 0.6$, mắt thường rất khó tìm thấy đôi bốt trong đám nhiễu, thế nhưng dự đoán của mạng vẫn giữ được đường bao của nó và cách chiếc bốt cụ thể này chưa tới 0.2, trong khi cách chiếc bốt trung bình hơn 0.4. Chi tiết biến mất trước, đường bao biến mất sau cùng.

<!--en:0232c0a7-->
Bộ lấy mẫu đi qua các mức nhiễu theo chiều ngược lại, và hàng thứ ba cho thấy trình tự ấy diễn ra như thế nào. Tại $t = 1$, dự đoán là chiếc bốt trung bình mờ nhòe, cách mẫu cuối cùng sẽ hình thành từ 0.3 đến 0.4. Đến $t = 0.6$, dự đoán đã nằm trong khoảng 0.12 đến 0.14 quanh mẫu cuối và định hình xong đường bao cuối cùng, dù trạng thái đang dùng để tính nó vẫn gồm sáu phần nhiễu và bốn phần bốt. Các bước còn lại làm sắc nét các đường biên rồi bổ sung độ đổ bóng và kết cấu bề mặt. Một mẫu sinh chốt hình dáng từ sớm và hoàn thiện bề mặt về cuối; Bài tập :exref:`ex_image-diffusion-guidance-interval` sẽ khai thác tính chất này.

<!--en:16751782-->
### Trung bình trượt trọng số

<!--en:79b7a0c8-->
Ta vừa lấy mẫu từ `ema` – trung bình trượt của bộ trọng số – chứ không phải từ trọng số ở bước cập nhật cuối cùng. Với tốc độ học hằng, các điểm lặp của Adam không hội tụ đứng yên một chỗ: mỗi bước cập nhật mang theo nhiễu của minibatch hiện tại nên quỹ đạo lặp lang thang thành một đám mây quanh vùng nghiệm tốt, và trung bình của các điểm lặp gần nhất sẽ nằm gần tâm đám mây đó hơn :cite:`Polyak.Juditsky.1992`. Lớp `d2l.EMA` của :numref:`sec_dcgan` duy trì trung bình trượt mũ: sau mỗi lần cập nhật, nó nhích bộ trọng số trung bình một bước nhỏ về phía trọng số hiện tại,

<!--en:7b84e9b9-->
sao cho trọng số cách đó $n_{1/2}$ bước cập nhật có trọng số đóng góp bằng một nửa trọng số hiện tại; $n_{1/2}$ được gọi là *chu kỳ bán rã* (half-life). Ta chọn $n_{1/2} = 1000$, tương ứng với việc thu hẹp 0.07% khoảng cách ở mỗi bước cập nhật. Các bài báo và thư viện thường khai báo *hệ số suy giảm* $2^{-1/n_{1/2}}$ – ở đây bằng 0.9993 – nên việc quy đổi qua lại rất hữu ích.

<!--en:cae34e39-->
Chu kỳ bán rã phải tương xứng với độ dài lượt chạy. Ngắn quá thì trung bình vẫn giữ nguyên nhiễu của vài bước cuối; dài quá thì nó kéo lê cả những trọng số thuở đầu còn cách xa vùng nghiệm tốt. :citet:`ho2020denoising` dùng hệ số suy giảm 0.9999, tức chu kỳ bán rã khoảng 7000 bước cập nhật trong tổng số 800 000 bước. Trung bình trượt giúp ích bao nhiêu chính là phép đo đầu tiên ta thực hiện ngay khi có thước đo chất lượng.

<!--en:9492db63-->
## Đo lường chất lượng mẫu sinh

<!--en:d4afab61-->
### Khoảng cách Fréchet trong không gian đặc trưng học được

<!--en:7f521943-->
Một lưới gồm bốn mươi mẫu cho ta thấy các ảnh sinh trông có hợp lý hay không. Nhưng nó không thể cho biết 5000 mẫu có đủ độ đa dạng cần thiết hay không, có sinh quá nhiều túi xách mà quá ít xăng-đan hay không, hoặc giữa hai mô hình cùng cho ảnh đẹp thì mô hình nào tốt hơn. Muốn vậy, ta cần một con số so sánh phân phối của các mẫu sinh với phân phối của ảnh thật.

<!--en:ea00bf76-->
Không gian điểm ảnh không phải nơi phù hợp cho phép so sánh đó: chỉ cần dịch một chiếc giày thể thao đi hai điểm ảnh là bức ảnh đã rời đi rất xa theo khoảng cách Euclid dù nội dung hiển thị không hề đổi. Vì vậy ta so sánh ảnh trong không gian đặc trưng của một bộ phân loại, nơi những bức ảnh có nội dung tương đồng nằm gần nhau. *Khoảng cách Fréchet* (FD) của :citet:`Heusel.Ramsauer.Unterthiner.ea.2017` khớp hai phân phối Gauss $\mathcal{N}(\boldsymbol{\mu}_p, \boldsymbol{\Sigma}_p)$ và $\mathcal{N}(\boldsymbol{\mu}_q, \boldsymbol{\Sigma}_q)$ lần lượt lên đặc trưng của ảnh thật và ảnh sinh, rồi báo cáo bình phương khoảng cách Wasserstein-2 giữa chúng như đã nêu trong :numref:`sec_dcgan`:

<!--en:21a52f9e-->
Số hạng thứ nhất tăng lên khi mẫu trung bình khác với ảnh thật trung bình – chẳng hạn khi một lớp nào đó được sinh quá thường xuyên; số hạng thứ hai tăng lên khi độ trải khác nhau – chẳng hạn khi mọi chiếc áo khoác sinh ra đều trông na ná nhau. Cả hai chỉ đồng thời triệt tiêu khi hai phân phối Gauss trùng khít nhau.

<!--en:1fdd92fe-->
Các điểm số công bố trong các tài liệu nghiên cứu, thường gọi là FID, sử dụng đặc trưng của mạng Inception huấn luyện trên ImageNet. Giống như trong :numref:`sec_dcgan`, ở đây ta tự huấn luyện mạng đặc trưng riêng: `d2l.FeatureCNN` (:numref:`subsec_utils_feature_cnn`), một bộ phân loại tích chập nhỏ gồm 128 đặc trưng được huấn luyện trên Fashion-MNIST trong 15 epoch với kênh xám lặp lại ba lần. Vì mạng đặc trưng là do ta tự huấn luyện nên ta gọi chỉ số này là FD và không bao giờ đem so trực tiếp với các con số FID công bố. Hàm `fashion_feature_cnn` huấn luyện mạng này, còn `fd_features` trích xuất đặc trưng cho từng đợt 1000 ảnh; đầu ra phân loại của mạng cũng gán một lớp cho mỗi bức ảnh.

<!--en:97bde827-->
Mạng đặc trưng phân loại đúng khoảng 93% ảnh kiểm tra, chứng tỏ không gian đặc trưng của nó tách bạch tốt các lớp. Hàm `fd_and_agreement` tính FD của một tập mẫu sinh so với các đặc trưng tham chiếu, kèm theo *độ khớp lớp* (class agreement) – tỷ lệ mẫu sinh được mạng đặc trưng gán đúng vào lớp đã yêu cầu. Ta chấm điểm 5000 mẫu sinh đối chiếu với 5000 ảnh kiểm tra đầu tiên.

<!--en:ee36f89d-->
Các mẫu sinh đạt FD khoảng 0.8 và được mạng đặc trưng gán đúng lớp yêu cầu tới gần 90%. Mức FD bằng 0.8 như vậy đã tốt chưa? Con số này phụ thuộc vào mạng đặc trưng cũng như số lượng ảnh đánh giá, nên đứng một mình nó chưa nói lên điều gì; tiểu mục tiếp theo sẽ thiết lập thang tham chiếu cho nó.

<!--en:826428ab-->
### Giá trị tham chiếu cho khoảng cách Fréchet

<!--en:b9b4ebcb-->
Ngay cả hai tập ảnh thật rời nhau cũng cho giá trị FD dương. Kỳ vọng mẫu và hiệp phương sai mẫu của chúng lệch nhau do ngẫu nhiên, khiến ước lượng thay thế trực tiếp của :eqref:`eq_diffusion-fd` bị chệch lên trên – chủ yếu ở số hạng vết – một lượng xấp xỉ tỷ lệ thuận với $1/n$ khi mỗi tập có $n$ ảnh. Để xem độ chệch này lớn tới đâu, ta chấm điểm năm tập ảnh huấn luyện thật rời nhau đối chiếu với $n$ ảnh kiểm tra đầu tiên (chính là tập tham chiếu dùng cho mẫu sinh) tại $n = 1{,}000$ và $n = 5{,}000$. Kết quả thu được gọi là *giá trị tham chiếu* của FD ở kích thước mẫu đó. Nếu độ chệch giảm theo $1/n$, giá trị tại 5000 ảnh sẽ chỉ bằng khoảng một phần năm giá trị tại 1000 ảnh. Ngay bên cạnh, ta in thêm khoảng cách Inception hạt nhân (KID) của :citet:`Binkowski.Sutherland.Arbel.ea.2018` – một ước lượng không chệch của bình phương độ lệch trung bình cực đại dùng hàm hạt nhân bậc ba trên cùng không gian đặc trưng (:numref:`sec_dcgan`), có kỳ vọng bằng 0 ở mọi $n$ đối với hai tập ảnh thật.

<!--en:cecc3788-->
Dự đoán hoàn toàn chính xác: giá trị tham chiếu ở mức 1000 ảnh thấp hơn 0.9 một chút và giảm xuống khoảng 0.17 ở mức 5000, tức nhỏ hơn năm lần. KID không mắc độ chệch như vậy nhưng lại nhiễu: ở mức 1000 ảnh, năm giá trị của nó trải rộng vài phần trăm quanh cả hai phía của số không nên một con số đơn lẻ chẳng nói lên được bao nhiêu, còn ở mức 5000 ảnh biên độ dao động là vài phần nghìn. Các bài báo thường báo cáo FD nên chương này cũng dùng FD, và hiệu chỉnh độ chệch bằng phép đối chiếu thực nghiệm thay vì bằng công thức.

<!--en:3a84d934-->
Toàn bộ phần còn lại của chương chỉ so sánh các giá trị FD được tính trên cùng số lượng ảnh và cùng một mạng đặc trưng. Hai giá trị FD trên 5000 ảnh chênh nhau dưới khoảng 0.05 – độ trải giữa năm tập ảnh thật – được xem là ngang nhau; ở mức 1000 ảnh, độ trải này là từ 0.15 đến 0.2. Các mục sau sẽ in kèm giá trị tham chiếu bên cạnh điểm số dưới tên gọi *sàn* (floor), tức mức điểm trung bình mà một bộ sinh hoàn hảo sẽ đạt tới.

<!--en:3fba772a-->
Các mẫu sinh của ta, ở mức khoảng 0.8, cao gấp khoảng năm lần giá trị tham chiếu tại 5000 ảnh; khoảng cách ấy chính là sai số của mô hình. Thế nhưng hai tập gồm 1000 ảnh thật khi đem so với nhau cũng cho điểm số xấp xỉ mức đó. Một con số khoảng cách Fréchet mà không đi kèm số lượng ảnh thì hoàn toàn vô nghĩa.

<!--en:21555037-->
Khi đã có thang đo trong tay, ta có thể hỏi trung bình trượt giúp ích bao nhiêu và liệu bộ lấy mẫu một nghìn bước có vượt qua năm mươi bước Euler hay không. Bộ lấy mẫu một nghìn bước là chuỗi tổ tiên của :numref:`sec_diffusion-integration` chạy trên đường đi bảo toàn phương sai của :citet:`ho2020denoising`. Mạng của ta vốn được huấn luyện trên đường đi tuyến tính, nhưng điều đó không thành vấn đề: `make_pred` tự tìm thời điểm trên đường đi riêng của mạng có cùng tỷ số tín hiệu trên nhiễu rồi co giãn tương ứng, nên mạng huấn luyện trên đường đi nào cũng phục vụ được mọi đường đi khác. Phép so sánh được ghép cặp: cả ba bộ lấy mẫu cùng xuất phát từ một mẫu nhiễu ban đầu như nhau để loại bỏ biến động giữa các lần lấy nhiễu, và ta lặp lại phép thử trên ba lần gieo nhiễu.

<!--en:54aab2c8-->
Trên ba hạt giống nhiễu khởi tạo dùng chung, bây giờ ta sinh 5000 ảnh từ bộ trọng số EMA với `euler50`, từ bộ trọng số cuối cùng chưa làm mượt `net` với `euler50` và từ bộ trọng số EMA với `ancestral1000`, rồi so sánh khoảng cách Fréchet của chúng đối với `f_test[:5000]`:

<!--en:942f7279-->
Trên mạng này, trọng số của bước cập nhật cuối cùng kém hơn trung bình trượt trong cả ba lần thử một lượng từ 0.4 đến 0.6, trong khi FD của bộ trọng số trung bình chỉ xê dịch vài phần trăm giữa các lần gieo nhiễu. Kém hơn nhiều hay ít tùy thuộc bước cập nhật cuối cùng tình cờ rơi vào đâu trong đám mây quanh vùng nghiệm, và một lượt huấn luyện khác sẽ rơi vào vị trí khác. Lấy trung bình trên vài nghìn bước cập nhật cuối ít phụ thuộc vào may rủi ấy hơn hẳn, và đó chính là lý do ta lấy mẫu từ EMA. Chuỗi một nghìn bước đạt FD thấp hơn năm mươi bước Euler từ 0.1 đến 0.2 trong cả ba lần thử. Vì phép thử này đổi đồng thời đường đi, thuật toán lấy mẫu và số bước nên nó đo hiệu ứng gộp của cả tổ hợp chứ không riêng thành phần nào. Đổi hai mươi lần số lượt đánh giá mạng chỉ để lấy một mức cải thiện khiêm tốn như vậy là khá đắt, nên từ đây trở đi ta đo đạc bằng năm mươi bước Euler.

<!--en:07cf17f8-->
## Dẫn hướng

<!--en:0dcbe776-->
### Quy tắc Bayes trên hàm điểm

<!--en:67bec9f5-->
Các mẫu có điều kiện của ta vốn đã thuộc đúng lớp được yêu cầu trong gần 90% trường hợp. Một số mẫu thì chưa: áo sơ mi, áo len chui đầu và áo khoác ngoài rất khó phân biệt với nhau. Thanh trượt ở phần mở đầu đòi hỏi nhiều hơn thế: một bộ lấy mẫu bám sát nhãn chặt hơn cả mạng đã huấn luyện. Để thấy bộ lấy mẫu như vậy có thể xuất phát từ đâu, ta hãy xem nhãn tác động thế nào lên hàm điểm. Quy tắc Bayes tại thời điểm $t$ viết là $p_t(\mathbf{x} \mid c) = p_t(\mathbf{x})\, p_t(c \mid \mathbf{x})
/ p(c)$, trong đó $p_t(c \mid \mathbf{x})$ là xác suất để ảnh nhiễu $\mathbf{x}$ tại thời điểm $t$ bắt nguồn từ một ảnh sạch thuộc lớp $c$, còn $p(c)$ triệt tiêu khi lấy gradient của logarit:

<!--en:ca5f46d7-->
Hàm điểm của lớp bằng hàm điểm của toàn bộ dữ liệu cộng với gradient log-xác suất của một bộ phân loại. *Dẫn hướng bằng bộ phân loại* (classifier guidance) :cite:`Dhariwal.Nichol.2021` cung cấp số hạng thứ hai nhờ một bộ phân loại riêng biệt $p_{\boldsymbol{\phi}}(c \mid \mathbf{x}, t)$ và nhân nó với một *hệ số dẫn hướng* (guidance scale) $\gamma$:

<!--en:32135e85-->
Khi $\gamma = 1$, đây chính là quy tắc Bayes; :citet:`Dhariwal.Nichol.2021` nhận thấy các mẫu sinh khớp với lớp tốt hơn hẳn khi $\gamma > 1$. Bộ phân loại này bắt buộc phải được huấn luyện trên ảnh nhiễu, bởi bộ lấy mẫu tính gradient của nó tại $\mathbf{x}_t$, nơi một bộ phân loại chỉ quen ảnh sạch sẽ cho gradient vô nghĩa. Phần phụ lục khảo sát quy tắc này trên mô hình hỗn hợp một chiều (:numref:`sec_mdl-ddim-guidance`); Bài tập :exref:`ex_image-diffusion-clean-classifier-guide` chạy thử nghiệm trên tập ảnh của ta.

<!--en:22de41d2-->
### Dẫn hướng không cần bộ phân loại

<!--en:89b3fdea-->
Dẫn hướng bằng bộ phân loại đòi hỏi một mạng thứ hai được huấn luyện trên ảnh nhiễu kèm theo sai số riêng của nó. Thay vào đó, :citet:`Ho.Salimans.2022` đọc :eqref:`eq_diffusion-bayes-score` từ phải sang trái:

<!--en:b62c7d66-->
Gradient của bộ phân loại chính là hiệu giữa hàm điểm có điều kiện và hàm điểm không điều kiện, mà một mạng được huấn luyện với dropout nhãn lại cung cấp đồng thời cả hai. Thay hai hàm điểm $\mathbf{s}_c$ và $\mathbf{s}_\varnothing$ của mạng vào :eqref:`eq_diffusion-classifier-guidance`, ta thu được hàm điểm có dẫn hướng $\tilde{\mathbf{s}} = \mathbf{s}_\varnothing + \gamma(\mathbf{s}_c -
\mathbf{s}_\varnothing)$: đây là dẫn hướng bằng bộ phân loại nhưng bộ phân loại đã nằm ngầm ngay trong mạng.

<!--en:32b2b65f-->
Mạng của ta dự đoán vận tốc chứ không dự đoán hàm điểm, nhưng tại một điểm cố định $(\mathbf{x}, t)$, vận tốc là một hàm affine của hàm điểm. Trên đường đi tuyến tính, từ điển ở :numref:`sec_diffusion-gaussian-paths` cho ta

<!--en:e4a1fedd-->
Số hạng $-\mathbf{x}/(1-t)$ không phụ thuộc vào nhãn, đồng thời hai trọng số $1 - \gamma$ và $\gamma$ có tổng bằng một nên số hạng này đi qua tổ hợp tuyến tính mà không đổi, kéo theo vận tốc có dẫn hướng cũng là đúng tổ hợp đó của hai vận tốc:

<!--en:c3eb457a-->
Hàm `cfg` tính quy tắc này. Nó đánh giá mạng trên một batch nhân đôi kích thước – mỗi ảnh xuất hiện một lần kèm nhãn thật và một lần kèm nhãn rỗng – nên mỗi mẫu có dẫn hướng tốn hai lần đánh giá mạng cho mỗi bước. Tại $\gamma = 1$, quy tắc rút gọn về trường có điều kiện và `cfg` trả về `conditional(net, c)` mà không cần nửa sau của batch.

<!--en:6434549f-->
Lập luận hàm affine này đúng với mọi mục tiêu trong từ điển (Bài tập :exref:`ex_image-diffusion-equivalent-guidance`). :citet:`Ho.Salimans.2022` viết quy tắc dưới dạng $(1 + w)\, \mathbf{u}_c - w\, \mathbf{u}_\varnothing$, nên tham số $w$ của họ ứng với $\gamma - 1$ của ta. :numref:`fig_diffusion-guidance` minh họa quy tắc này trên ví dụ xuyên suốt: với $\gamma > 1$, dự đoán có dẫn hướng nằm trên đường thẳng nối dự đoán không điều kiện với dự đoán có điều kiện, và vượt ra phía ngoài dự đoán có điều kiện.

<!--en:9d8b1dd2-->
![Dẫn hướng không cần bộ phân loại trên mô hình hỗn hợp ba mode tại một mức nhiễu. Từ một điểm nhiễu $\mathbf{x}_t$, các mũi tên lần lượt chỉ tới kỳ vọng hậu nghiệm $\hat{\mathbf{x}}_0^{\varnothing}$ của toàn bộ dữ liệu, kỳ vọng hậu nghiệm $\hat{\mathbf{x}}_0^{c}$ khi biết mode phía trên và dự đoán có dẫn hướng $\hat{\mathbf{x}}_0^{\varnothing} + \gamma(\hat{\mathbf{x}}_0^{c} - \hat{\mathbf{x}}_0^{\varnothing})$ tại $\gamma = 2$, nằm vượt quá $\hat{\mathbf{x}}_0^{c}$. Các đường đồng mức biểu diễn mật độ đã nhiễu hóa của toàn bộ dữ liệu và của riêng mode phía trên.](../img/mdl-diffusion-guidance.svg)

<!--en:2677961d-->
Để thấy $\gamma$ tác động thế nào lên mẫu sinh, ta sinh 5000 mẫu tại mỗi giá trị trong bảy hệ số dẫn hướng từ cùng một nhiễu khởi tạo. FD đo mức độ bao phủ phân phối ảnh thật, còn độ khớp lớp đo mức độ mẫu sinh tuân thủ nhãn của mình.

<!--en:a6f3d16a-->
Khi không điều kiện hóa theo lớp ($\gamma = 0$), độ khớp lớp chỉ đạt $10\%$ (ngang đoán ngẫu nhiên) và FD vọt lên mức $2.7$–$2.8$, cao gấp hơn ba lần FD có điều kiện tại $\gamma = 1$ ($\approx 0.8$, với độ khớp lớp gần $90\%$). Để tách bạch xem mức tăng FD tại $\gamma = 0$ đến bao nhiêu phần từ sự lệch tỷ lệ lớp và bao nhiêu phần từ sự suy giảm chất lượng ảnh trong từng lớp, ô mã tiếp theo so sánh số hạng kỳ vọng $\|\boldsymbol{\mu}_p - \boldsymbol{\mu}_q\|^2$ của :eqref:`eq_diffusion-fd`, kiểm tra biểu đồ tần suất lớp của ảnh sinh và tính FD của 5000 ảnh huấn luyện thật được lấy mẫu lại theo đúng tỷ lệ lớp của $\gamma = 0$.

<!--en:9db787f1-->
Mặc dù bộ lấy mẫu không điều kiện sinh thừa áo len chui đầu ($13\%$–$14\%$) và sinh thiếu xăng-đan ($6\%$–$7\%$), việc áp đặt đúng độ lệch tỷ lệ lớp này lên ảnh thật chỉ làm FD tăng thêm $0.2$–$0.3$ (từ $0.19$ lên $0.4$–$0.5$), chiếm chưa tới một phần sáu khoảng chênh lệch FD $1.9$ giữa $\gamma = 1$ và $\gamma = 0$. Phần chênh lệch còn lại phát sinh vì trường không điều kiện $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, \varnothing)$ – vốn chỉ được huấn luyện trên $10\%$ số minibatch trải chung trên cả mười lớp cùng lúc – tạo ra nhiều trang phục biến dạng hoặc nhập nhằng hơn. Do :eqref:`eq_diffusion-cfg` có thể viết lại thành $\mathbf{u}_c + (\gamma - 1)(\mathbf{u}_c - \mathbf{u}_\varnothing)$, mọi sai số ở đường cơ sở không điều kiện $\mathbf{u}_\varnothing$ đều đi vào mẫu có dẫn hướng với trọng số $1 - \gamma$.

<!--en:547a8e94-->
Tăng $\gamma$ vượt quá $1$ làm lộ rõ sự đánh đổi giữa độ đa dạng và tính điển hình. Dẫn hướng nhẹ ($\gamma = 1.25$) nâng độ khớp lớp thêm khoảng năm điểm phần trăm (lên $93\%$–$94\%$) mà không làm FD tăng vượt quá biên độ nhiễu giữa các lần chạy. Với $\gamma \ge 1.5$, độ khớp lớp vượt mốc $96\%$ (vượt $99\%$ tại $\gamma = 3$ và $4$, cao hơn cả độ chính xác của bộ phân loại trên ảnh kiểm tra thật), trong khi FD tăng đều lên $5.5$–$6$ khi độ đa dạng nội lớp co sập về các nguyên mẫu chính tắc có độ tương phản cao:

<!--en:42aa12da-->
Trong thực tế, các hệ thống sinh ảnh từ văn bản dùng hệ số dẫn hướng mạnh bởi người dùng đánh giá từng bức ảnh riêng lẻ dựa trên mức độ bám sát prompt và độ rõ nét thị giác, chứ không đánh giá ma trận hiệp phương sai của một batch 5000 mẫu.

<!--en:776ca69c-->
### Phân phối mà bộ lấy mẫu có dẫn hướng tuân theo

<!--en:005395f5-->
Tại $\gamma = 1$, bộ lấy mẫu rút mẫu từ lớp được chọn, còn tại $\gamma = 0$ thì rút từ toàn bộ tập ảnh; ở mọi hệ số khác, quy tắc :eqref:`eq_diffusion-cfg` chưa từng được suy ra từ một phân phối xác suất nào. Dù vậy, ta hãy thử tìm xem phân phối ấy là gì. Hàm điểm có dẫn hướng $\nabla \log p_t(\mathbf{x}) + \gamma\, \nabla \log p_t(c \mid \mathbf{x})$ chính là gradient logarit của *mật độ nghiêng* (tilted density)

<!--en:cc8fa6e1-->
Khi $\gamma > 1$, xác suất của bộ phân loại được nâng lên một lũy thừa, đẩy khối lượng xác suất về phía những bức ảnh mà bộ phân loại chắc chắn nhất; tương đương với đó, một phần mật độ không điều kiện bị chia bớt đi, đẩy các mẫu rời xa những vùng mà lớp đang xét chồng lấn với các lớp khác.

<!--en:1a3ce173-->
Hiệu ứng này lớn đến mức nào? Trường hợp nhỏ nhất sẽ trả lời câu hỏi đó dưới dạng đóng. Giả sử các ảnh thuộc lớp $c$ tuân theo phân phối $\mathcal{N}(\boldsymbol{\mu}_c, s^2\mathbf{I})$, và mô phỏng giản lược toàn bộ tập ảnh gộp chung bằng một phân phối Gauss rộng hơn là $\mathcal{N}(\mathbf{0}, S^2\mathbf{I})$ với $S^2 > s^2$. Đây là giả định táo bạo nhất trong mục này vì hỗn hợp của mười lớp không phải là phân phối Gauss, nhưng cũng chính giả định ấy giúp mọi kết quả đều tính được chính xác. Logarit của mật độ Gauss là một dạng toàn phương, nên phép nghiêng trên ảnh sạch $\gamma \log p(\mathbf{x} \mid c) + (1 - \gamma) \log
p(\mathbf{x})$ sai khác một hằng số lại tiếp tục là logarit của một mật độ Gauss. Gom các số hạng bậc hai và bậc nhất cho ta phương sai nghịch đảo $1/v$ và kỳ vọng:

<!--en:2cdbfb4e-->
Phương sai nghịch đảo của lớp được tính $\gamma$ lần và phương sai nghịch đảo của toàn bộ ảnh bị trừ đi $\gamma - 1$ lần. Khi $\gamma > 1$, kết quả lớn hơn $1/s^2$ một lượng $(\gamma - 1)(1/s^2 - 1/S^2) > 0$, đồng thời hệ số đứng trước $\boldsymbol{\mu}_c$ lớn hơn một: dẫn hướng thu hẹp lớp lại và đẩy lớp đó ra xa kỳ vọng của toàn bộ tập ảnh. Trong không gian một chiều với $\mu_c = 1$, $s = 0.5$ và $S^2 = 2$, hệ số $\gamma = 4$ thu hẹp độ lệch chuẩn của lớp từ 0.5 xuống 0.26 và dịch kỳ vọng từ 1 lên 1.10. Đây chính là sự đánh đổi độ đa dạng lấy tính điển hình được viết thành công thức.

<!--en:0fe954d4-->
Vậy bộ lấy mẫu có dẫn hướng chí ít có dừng lại ở phân phối Gauss hẹp hơn này không? Không, và mức chênh lệch là rất lớn. Trong không gian một chiều, vận tốc có dẫn hướng của ví dụ này là hàm affine theo $x$ tại mọi $t$, nên ODE dòng xác suất biến phân phối Gauss thành phân phối Gauss, cho phép tích phân chính xác kỳ vọng và phương sai của nó. Hóa ra bộ lấy mẫu còn vượt quá cả mật độ nghiêng: xuất phát từ nhiễu thuần túy tại $\gamma = 4$, nó kết thúc với kỳ vọng 1.23 và độ lệch chuẩn 0.02 – tức lớp đã bị co nhỏ hơn hai mươi lần, xuống chưa đầy một phần mười bề rộng của phân phối Gauss nghiêng.

<!--en:01b6eb13-->
Mật độ nghiêng tại $t = 0$ không phải là phân phối mà bộ lấy mẫu tuân theo, bởi các mật độ nghiêng tại $t > 0$ không phải là phiên bản nhiễu hóa của nó hay của bất kỳ phân phối sạch nào khác. Một mật độ thu được bằng cách cộng nhiễu Gauss có phương sai $\sigma_t^2$ không thể uốn cong sắc hơn chính nhiễu đó: không trị riêng nào của $-\nabla^2 \log p_t$ vượt quá $1/\sigma_t^2$ (:numref:`sec_mdl-denoising-score-matching` trình bày chứng minh). Trên đường đi tuyến tính, $\sigma_t = t$ và hai phân phối Gauss vẫn giữ dạng Gauss với phương sai $(1 - t)^2 s^2 + t^2$ và $(1 - t)^2 S^2 + t^2$. Phép tính giống hệt như tại $t = 0$ cho thấy mật độ nghiêng phá vỡ cận trên này ở gần $t = 1$ bất cứ khi nào $\gamma > S^2/(S^2 - s^2)$, tức $8/7$ trong ví dụ của ta. Tại $\gamma = 1.5$, cận bị phá vỡ với mọi $t$ trên 0.47, và tại $\gamma = 4$ là với mọi $t$ trên 0.24 (Bài tập :exref:`ex_image-diffusion-gaussian-guidance`). Trên phần lớn chặng đường, bộ lấy mẫu có dẫn hướng đi theo những trường kéo mạnh hơn bất kỳ phân phối nhiễu hóa nào có thể tạo ra, và lực kéo ấy tích lũy qua từng bước một. Phần phụ lục cũng thu được kết quả tương tự cho hai lớp trong không gian một chiều (:numref:`sec_mdl-ddim-guidance`).

<!--en:c4e169c6-->
Vì rắc rối nằm ở vùng nhiễu cao, :citet:`Kynkaanniemi.Aittala.Karras.ea.2024` tắt dẫn hướng ở vùng đó và chỉ dẫn hướng trong một khoảng mức nhiễu trung gian, giữ lại phần lớn mức tăng độ khớp lớp với cái giá mất độ đa dạng nhỏ hơn nhiều; Bài tập :exref:`ex_image-diffusion-guidance-interval` thử nghiệm cách này trên mô hình của ta. :citet:`Karras.Aittala.Kynkaanniemi.ea.2024` thì thay đổi mốc cơ sở: họ thay dự đoán không điều kiện bằng một phiên bản nhỏ hơn hoặc huấn luyện ít hơn của chính mô hình có điều kiện, vốn mắc những lỗi tương tự mô hình đang được dẫn hướng, nhờ vậy phép ngoại suy rời xa mốc cơ sở sẽ loại bỏ lỗi thay vì loại bỏ độ đa dạng.

<!--en:6c1f8028-->
Tất cả những kỹ thuật trên đều đắt đỏ. Mỗi mẫu có dẫn hướng ở trên tiêu tốn một trăm lần đánh giá mạng – năm mươi bước với batch nhân đôi – trong khi chuỗi một nghìn bước cũng chỉ nhỉnh hơn năm mươi bước đôi chút. Cần tối thiểu bao nhiêu lần đánh giá mạng là câu hỏi của :numref:`sec_diffusion-samplers`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:50d58468-->
Mạng U-Net khử nhiễu kết hợp các tầng cổ chai độ phân giải thấp – nơi nắm bắt ngữ cảnh toàn cục với phần lớn số tham số nhưng chỉ tốn một phần nhỏ khối lượng tính toán số học – với các kết nối tắt ở độ phân giải gốc giúp giữ sắc nét các biên không gian, đồng thời đưa embedding thời gian và lớp vào mọi khối phần dư. Lấy mẫu từ trung bình trượt mũ (EMA) của bộ trọng số giúp giảm đáng kể khoảng cách Fréchet so với dùng điểm lặp Adam cuối cùng, trong khi bản thân khoảng cách Fréchet mang độ chệch mẫu hữu hạn dương cỡ $O(1/n)$ nên luôn phải được đối chiếu với mức sàn tham chiếu giữa hai tập ảnh thật rời nhau có cùng kích thước $n$. Cuối cùng, dropout nhãn ngẫu nhiên huấn luyện cả trường có điều kiện lẫn trường không điều kiện bên trong một mạng duy nhất để dẫn hướng không cần bộ phân loại $\tilde{\mathbf{u}} = \mathbf{u}_\varnothing + \gamma(\mathbf{u}_c - \mathbf{u}_\varnothing)$ điều khiển quá trình sinh mẫu: hệ số nhẹ ($\gamma \approx 1.25$) nâng độ khớp lớp mà không làm xấu FD, còn các hệ số lớn hơn ($\gamma > 1.5$) đánh đổi độ đa dạng mẫu lấy tính điển hình bởi hàm điểm nghiêng ở vùng nhiễu cao co hẹp phương sai gắt hơn bất kỳ mật độ tích chập Gauss nào.

<!--en:2294243a-->
## Bài tập

<!--en:09f1c585-->
1. **Các quy tắc dẫn hướng tương đương.** Giả sử hai vận tốc của mạng là chính xác, sao cho theo từ điển của :numref:`sec_diffusion-gaussian-paths`, chúng là các hàm affine của hai hàm điểm $\nabla \log p_t(\mathbf{x} \mid c)$ và $\nabla \log p_t(\mathbf{x})$, đồng thời bộ phân loại là xác suất hậu nghiệm lớp chính xác $p_t(c \mid \mathbf{x})$ của ảnh nhiễu.
    1. Hãy chứng minh rằng dẫn hướng bằng bộ phân loại :eqref:`eq_diffusion-classifier-guidance` ở hệ số $\gamma$ và dẫn hướng không cần bộ phân loại :eqref:`eq_diffusion-cfg` ở cùng hệ số $\gamma$ tạo ra cùng một vận tốc có dẫn hướng.
    1. Mọi mục tiêu trong từ điển (nhiễu, ảnh sạch, hàm điểm, $\mathbf{v}$ và vận tốc), tại $(\mathbf{x}, t)$ cố định, đều là một hàm affine $a(\mathbf{x}, t) + b(t)\, \hat{\mathbf{x}}_0$ của kỳ vọng hậu nghiệm $\hat{\mathbf{x}}_0$. Hãy chứng minh rằng áp dụng quy tắc dẫn hướng cho bất kỳ mục tiêu nào rồi quy đổi cũng cho cùng một dự đoán có dẫn hướng như khi áp dụng cho mục tiêu khác. Lập luận này sử dụng tính chất nào của hai trọng số $1 - \gamma$ và $\gamma$?
    1. Quy tắc có còn như nhau cho mọi mục tiêu nữa không nếu mạng dự đoán $\hat{\mathbf{x}}_0$ bị cắt ngưỡng về đoạn $[-1, 1]$?
   :exlabel:`ex_image-diffusion-equivalent-guidance`

<!--en:a99b47e4-->
1. [code] **Dùng bộ phân loại ảnh sạch để dẫn hướng.** ● Dẫn hướng bằng bộ phân loại đòi hỏi một bộ phân loại trên ảnh nhiễu, nhưng ta cũng có thể điều khiển quá trình sinh bằng một bộ phân loại ảnh sạch đặt lên ước lượng ảnh sạch của mạng.
    1. Hãy báo cáo độ chính xác của mạng đặc trưng `cnn` trên các ảnh kiểm tra được nhiễu hóa tới $\mathbf{x}_t$ tại $t \in \{0.25, 0.5, 0.75\}$ trên đường đi tuyến tính. Các mức độ chính xác này giải thích thế nào cho yêu cầu trong bài là bộ phân loại phải được huấn luyện trên ảnh nhiễu?
    1. Thay vào đó, hãy dùng kỳ vọng hậu nghiệm $\hat{\mathbf{x}}_0(\mathbf{x}_t)$ của dự đoán không điều kiện (`cfg(ema, c, 0.0)`) làm đầu vào cho bộ phân loại, rồi cộng $\gamma\, \nabla_{\mathbf{x}_t} \log p_{\textrm{cnn}}(c \mid \hat{\mathbf{x}}_0(\mathbf{x}_t))$ vào hàm điểm không điều kiện và quy đổi sang vận tốc nhờ từ điển. Hãy lấy mẫu 1000 ảnh tại $\gamma \in \{1, 3, 10\}$ bằng 50 bước Euler.
    1. Hãy chấm điểm các mẫu bằng `fd_and_agreement`. Lúc này độ khớp lớp đang được đo bởi chính mạng đã dẫn hướng bộ lấy mẫu. Hãy huấn luyện một mạng `d2l.FeatureCNN` thứ hai với hạt giống ngẫu nhiên khác và dùng nó chấm điểm lại các mẫu đó. Phép so sánh này nói lên điều gì về việc dùng cùng một bộ phân loại cho cả dẫn hướng lẫn đánh giá?
   :exlabel:`ex_image-diffusion-clean-classifier-guide`

<!--en:5d8c457d-->
1. [code] **Dẫn hướng trong một khoảng giới hạn.** :citet:`Kynkaanniemi.Aittala.Karras.ea.2024` chỉ áp dụng dẫn hướng bên trong một khoảng mức nhiễu và đặt $\gamma = 1$ ở ngoài khoảng đó. Họ đo mức nhiễu qua $\bar\sigma_t = \sigma_t / \alpha_t$ và thấy khoảng $0.28 < \bar\sigma_t \leq 2.9$ cho kết quả tốt nhất trên một mô hình ImageNet của mình.
    1. Hãy tìm các thời điểm $t$ trên đường đi tuyến tính mà tại đó $\bar\sigma_t$ bằng $0.28$ và $2.9$.
    1. Hãy viết một phiên bản của `cfg` chỉ áp dụng hệ số $\gamma$ khi $t$ nằm trong một khoảng cho trước. Tại $\gamma = 4$, hãy tính FD và độ khớp lớp của 5000 mẫu khi dẫn hướng trong khoảng nhiễu cao, khoảng trung gian và khoảng nhiễu thấp, rồi so sánh với dẫn hướng ở mọi bước cũng như với $\gamma = 1$.
    1. Khoảng nào đóng góp phần lớn mức tăng độ khớp lớp, và khoảng nào gây ra phần lớn mức tăng FD? Hãy liên hệ câu trả lời với thời điểm mẫu sinh cam kết vào lớp của nó trong Bài tập :exref:`ex_gaussian-paths-commitment-time` của :numref:`sec_diffusion-integration`, cũng như với hàng thứ ba của dải ảnh dự đoán trong mục này. Bài tập :exref:`ex_mdl-score-matching-diffusion-flow-guidance-levels` của :numref:`sec_mdl-score-matching-diffusion-flow` đặt cùng câu hỏi đó cho bài toán hai lớp trong không gian một chiều.
   :exlabel:`ex_image-diffusion-guidance-interval`

<!--en:b2ffc7b5-->
1. [code] **Kết nối tắt.** Hãy viết một biến thể của `UNet` bỏ đi hai kết nối tắt, trong đó `up1` và `up0` chỉ nhận các đặc trưng đã tăng mẫu sao cho số kênh đầu vào của chúng thu hẹp còn `2 * ch` và `ch`.
    1. Trước khi huấn luyện, hãy dự đoán xem ở những thời điểm $t$ nào kết nối tắt quan trọng nhất và ở những thời điểm nào chúng hầu như không ảnh hưởng.
    1. Hãy huấn luyện cả hai mạng trong 5000 bước cập nhật. Trên 1000 ảnh kiểm tra, hãy tính sai số bình phương của ảnh sạch suy ra từ vận tốc của mỗi mạng, $\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\, \hat{\mathbf{u}}$, tại $t \in \{0.1, 0.3, 0.5, 0.7, 0.9\}$, rồi vẽ cả hai đường cong.
    1. Hãy so sánh FD của 5000 mẫu sinh từ mỗi mạng. Đường cong sai số ở câu (b) có dự đoán đúng sự khác biệt này không?
   :exlabel:`ex_image-diffusion-skip-connections`

<!--en:556a8987-->
1. [code] **Cắt ngưỡng ảnh dự đoán.** ● Vận tốc có dẫn hướng hàm ý một ảnh sạch $\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\, \tilde{\mathbf{u}}$ trên đường đi tuyến tính. :citet:`saharia2022photorealistic` truy nguyên hiện tượng mẫu bị bão hòa ở các hệ số dẫn hướng lớn về việc dự đoán $\hat{\mathbf{x}}_0$ văng ra ngoài miền giá trị của dữ liệu.
    1. Với $\gamma \in \{1, 4, 16\}$, hãy ghi lại ở mỗi bước Euler tỷ lệ điểm ảnh của $\hat{\mathbf{x}}_0$ nằm ngoài đoạn $[-1, 1]$ và vẽ đồ thị theo $t$. Dự đoán rời khỏi miền giá trị ở vị trí nào trên đường đi, và $\gamma$ làm thay đổi điều này ra sao?
    1. *Cắt ngưỡng tĩnh* kẹp $\hat{\mathbf{x}}_0$ vào đoạn $[-1, 1]$ trước mỗi bước; *cắt ngưỡng động* đặt $m$ trên từng ảnh bằng giá trị lớn hơn giữa $1$ và phân vị thứ 99.5 (tức trên 99%) của $|\hat{\mathbf{x}}_0|$, kẹp vào $[-m, m]$ rồi chia cho $m$. Hãy viết lại bước Euler để tính vận tốc từ $\hat{\mathbf{x}}_0$ đã qua cắt ngưỡng và lập trình cả hai phương pháp.
    1. Hãy định nghĩa *độ bão hòa* của một tập ảnh là tỷ lệ điểm ảnh có giá trị tuyệt đối bằng $1$ sau bước kẹp cuối cùng. Hãy so sánh độ bão hòa, FD và độ khớp lớp của ba bộ lấy mẫu tại $\gamma \in \{4, 8, 16\}$.
   :exlabel:`ex_image-diffusion-thresholding`

<!--en:0281106a-->
1. **Dẫn hướng trên các lớp Gauss.** ● Xét các lớp Gauss trong mục này: lớp $c$ có phân phối $\mathcal{N}(\boldsymbol{\mu}_c, s^2 \mathbf{I})$ và toàn bộ tập ảnh có phân phối $\mathcal{N}(\mathbf{0}, S^2 \mathbf{I})$ với $S^2 > s^2$, được nhiễu hóa trên đường đi tuyến tính.
    1. Hãy suy ra phương sai nghịch đảo và kỳ vọng của phân phối Gauss nghiêng tại $t = 0$ nêu trong bài. Sau đó chứng minh rằng tại mọi $t$, hàm điểm có dẫn hướng $\gamma \nabla \log p_t(\mathbf{x} \mid c) + (1 - \gamma) \nabla \log p_t(\mathbf{x})$ là hàm điểm của một phân phối Gauss, tìm phương sai của nó và chỉ ra rằng phương sai này tụt xuống dưới $t^2$ ở gần $t = 1$ khi và chỉ khi $\gamma > S^2/(S^2 - s^2)$.
    1. Trong không gian một chiều với $\mu_c = 1$, $s^2 = 0.25$ và $S^2 = 2$, vận tốc có dẫn hướng là hàm affine theo $x$ tại mọi $t$. Hãy viết hệ ODE cho kỳ vọng và phương sai, tích phân chúng từ $\mathcal{N}(0, 1)$ tại $t = 0.999$ về $t = 0$ với $\gamma \in \{1, 2, 4\}$ và kiểm tra lại điểm cuối nêu trong bài tại $\gamma = 4$ (kỳ vọng 1.23, độ lệch chuẩn 0.02). Hãy so sánh từng điểm cuối với phân phối Gauss nghiêng tại $t = 0$ và giải thích sự khác biệt dựa vào cận độ cong trong bài.
    1. Thủ thuật cắt cụt ở Bài tập :exref:`ex_conditional-biggan-s-truncation-trick` của :numref:`sec_gan_conditional` khi áp dụng cho bộ sinh $\boldsymbol{\mu}_c + s \mathbf{z}$, cũng như việc lấy mẫu từ $p(\mathbf{x} \mid c)^{1/T}$ ở nhiệt độ $T < 1$, đều làm thu hẹp lớp. Trong ba phương pháp, phương pháp nào đồng thời làm dịch chuyển cả kỳ vọng của lớp, và vì sao?
   :exlabel:`ex_image-diffusion-gaussian-guidance`

<!--en:9040a6a3-->
[Thảo luận](https://d2l.discourse.group/t/36822)

<!--en:9e3bef89-->
Kiến trúc, đánh giá và dẫn hướng cho khuếch tán ảnh<br>**U-Net đa tỷ lệ · điều kiện hóa theo thời gian và lớp · trọng số EMA · khoảng cách Fréchet và sàn 1/n · dẫn hướng không cần bộ phân loại (CFG)**

<!--en:25e570af-->
::: {.slide title="Mở rộng khuếch tán từ mặt phẳng 2D lên ảnh 784 chiều"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:22e08607-->
- **1. U-Net đa độ phân giải:** Vùng tiếp nhận toàn cục $28 \times 28$ ở mức nhiễu cao ($t \to 1$) và các kết nối tắt độ phân giải đầy đủ ở mức nhiễu thấp ($t \to 0$).

<!--en:7427e074-->
- **2. EMA trọng số và dropout nhãn:** EMA làm dịu nhiễu SGD theo minibatch; $10\%$ dropout nhãn ngẫu nhiên huấn luyện cả trường có điều kiện lẫn không điều kiện trong cùng một mạng.

<!--en:1c29789e-->
- **3. FD có hiệu chuẩn và dẫn hướng không cần bộ phân loại (CFG):** Đối chiếu $5{,}000$ mẫu sinh với sàn ảnh thật so với ảnh thật tỷ lệ cỡ $1/n$, đồng thời ngoại suy từ $\mathbf{u}_\varnothing$ sang $\mathbf{u}_c$ theo hệ số $\gamma$.

<!--en:36c69910-->
::: {.slide title="Mạng U-Net khử nhiễu có điều kiện theo thời gian và lớp"}

<!--en:09abd9eb-->
[Mạng khung đa độ phân giải]{.kicker}

<!--en:86b2dd18-->
Nếu chỉ xếp chồng các tầng tích chập $3 \times 3$ ở độ phân giải đầy đủ thì cần tới $14$ tầng mới giúp vùng tiếp nhận của một điểm ảnh trải rộng đủ $28$ điểm ảnh. **U-Net** (Ronneberger và cộng sự, 2015; Ho và cộng sự, 2020) kết hợp ngữ cảnh toàn cục thô với các kết nối tắt không gian tinh mịn:

<!--en:bb4570c4-->
- **Phân cấp mã hóa–giải mã:** Hai phép tích chập sải bước 2 giảm một nửa độ phân giải hai lần ($28 \times 28 \to 14 \times 14 \to 7 \times 7$) đồng thời nhân đôi số kênh ($64 \to 128$), nhờ đó một hạt nhân $3 \times 3$ ở cổ chai bao quát phần lớn bức ảnh.

<!--en:38d191d7-->
- **Kết nối tắt ở độ phân giải đầy đủ:** Ghép nối bản đồ đặc trưng của bộ mã hóa sang các chặng giải mã giúp giữ lại những đường biên sắc nét mà cổ chai $7 \times 7$ sẽ làm nhòe.

<!--en:55215043-->
- **Điều kiện hóa trong từng khối (`UNetBlock`):** GroupNorm (8 nhóm, tránh trộn thống kê giữa các mức nhiễu khác nhau trong batch) + SiLU + tích chập $3 \times 3$, cộng phép chiếu tuyến tính của embedding thời gian và nhãn làm hệ số điều chỉnh theo từng kênh.

<!--en:98d1d8d2-->
::: {.slide title="Nơi lưu trữ tham số so với nơi tiêu tốn FLOPs" layout="tight"}

<!--en:4c8ebbdd-->
[Hồ sơ hệ thống của U-Net]{.kicker}

<!--en:10657333-->
- **Độ phân giải thấp nắm giữ dung lượng:** Hai chặng $14 \times 14$ và $7 \times 7$ chứa **$80\%$ trong tổng số $1.20\text{M}$ tham số** ($38\%$ nằm ở cổ chai $7 \times 7$ nhưng chỉ tốn $8\%$ chi phí tính toán).

<!--en:0fe553bc-->
- **Độ phân giải đầy đủ chi phối khối lượng số học:** Các khối $28 \times 28$ chỉ giữ $18\%$ trọng số nhưng tiêu thụ **$57\%$ trong tổng số $266\text{M}$ phép MAC** (tốn tính toán trên mỗi trọng số gấp khoảng $15\times$ so với mức $7 \times 7$).

<!--en:5df76a3a-->
::: {.slide title="Nơi lưu trữ tham số so với nơi tiêu tốn FLOPs (mã nguồn)" layout="tight"}

<!--en:4c8ebbdd-2-->
[Hồ sơ hệ thống của U-Net]{.kicker}

<!--en:98dd7f3c-->
::: {.slide title="Điều kiện hóa đồng thời nhờ dropout nhãn ngẫu nhiên"}

<!--en:0c4b2635-->
[Một mạng, hai trường vector]{.kicker}

<!--en:25d3f0c2-->
- **Token nhãn rỗng ($\varnothing = 10$):** Trong mỗi minibatch gồm $128$ ảnh, $10\%$ nhãn lớp được thay ngẫu nhiên bằng $\varnothing = 10$, ứng với hàng thứ 11 của bảng embedding nhãn kích thước $11 \times$ `emb_dim`.

<!--en:f9592cff-->
- **Biểu diễn dùng chung:** Một mạng U-Net duy nhất học cả vận tốc có điều kiện theo lớp $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, c)$ ($90\%$) lẫn vận tốc không điều kiện $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, \varnothing)$ ($10\%$) mà không tốn thêm tham số nào.

<!--en:6b50668d-->
::: {.slide title="Chi phí huấn luyện so với chi phí lấy mẫu trong khuếch tán ảnh"}

<!--en:7d5862c2-->
[Động lực học huấn luyện và ngân sách tính toán]{.kicker}

<!--en:fe621354-->
Ta huấn luyện mạng U-Net $1.2\text{M}$ tham số bằng Adam ($\text{lr} = 10^{-3}$, kích thước batch $128$, chu kỳ bán rã EMA $1{,}000$) trong $15{,}000$ bước cập nhật:

<!--en:7e73cb0f-->
- **Hội tụ nhanh về sàn vận tốc:** MSE vận tốc trên mỗi điểm ảnh giảm từ $\approx 0.50$ xuống $\approx 0.20$ ngay trong $1{,}000$ bước đầu rồi đi ngang tại sàn phương sai có điều kiện.

<!--en:24926406-->
- **Vì sao lấy mẫu có thể đắt hơn huấn luyện:** $15{,}000$ bước cập nhật xử lý $1.92\text{M}$ ảnh huấn luyện ($\approx 5.8\text{M}$ lượt truyền xuôi quy đổi), trong khi sinh các bộ đánh giá $5{,}000$ ảnh trong mục này tốn **$\approx 20\text{M}$ lần gọi U-Net** (gấp $3.5\times$ khối lượng số học huấn luyện).

<!--en:25db1b55-->
::: {.slide title="Sinh ảnh trang phục có điều kiện theo lớp trong 50 bước"}

<!--en:9f10895f-->
[Mẫu sinh từ ODE Euler]{.kicker}

<!--en:bf08903e-->
Tích phân trường vận tốc của U-Net EMA với $50$ bước Euler (`ode_sample` trên đường đi tuyến tính) sinh ra $40$ mẫu trang phục có điều kiện theo lớp (mỗi cột một lớp):

<!--en:70b9faee-->
::: {.slide title="Quỹ đạo từ thô đến tinh: hình dáng sớm, chi tiết muộn"}

<!--en:8ab5eb2b-->
[Quan sát ảnh sạch ngầm định theo thời gian]{.kicker}

<!--en:365fdf67-->
Trường vận tốc ngầm xác định kỳ vọng hậu nghiệm ảnh sạch $\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbf{x}_t - t\,\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, c)$; đối chiếu quá trình thêm nhiễu thuận (hàng 1–2) với quỹ đạo sinh ngược 50 bước (hàng 3) cho thấy thời điểm cấu trúc hình thành:

<!--en:cb3268f5-->
- **Tại nhiễu thuần túy ($t = 1.0$):** Khi chỉ biết nhãn *"Ankle boot"*, dự đoán tối ưu MSE $\hat{\mathbf{x}}_0$ là chiếc bốt trung bình mờ của cả lớp ($\textrm{RMS} = 0.07$ so với trung bình lớp).

<!--en:e64aeea2-->
- **Đường bao định hình trước $t = 0.6$:** Ngay cả khi trạng thái $\mathbf{x}_{0.6}$ vẫn chứa $60\%$ nhiễu Gauss, $\hat{\mathbf{x}}_0$ đã khóa chặt vào phom bóng của mẫu cuối cùng ($\textrm{RMS} \le 0.14$ so với mẫu hoàn chỉnh tại $t = 0$).

<!--en:f8ee7c61-->
- **Các bước cuối ($t < 0.4$):** Tinh chỉnh các biên tần số cao, độ đổ bóng và kết cấu bề mặt.

<!--en:5de347cc-->
::: {.slide title="Trung bình trượt mũ (EMA) của trọng số mô hình"}

<!--en:98c991a7-->
[Ổn định chuỗi điểm lặp gradient ngẫu nhiên]{.kicker}

<!--en:e5f7e7a0-->
- **Tham số hóa theo chu kỳ bán rã ($n_{1/2} = 1{,}000$):** Trọng số cách đó $1{,}000$ bước cập nhật có trọng số bằng một nửa điểm lặp hiện tại ($\beta_{\textrm{EMA}} \approx 0.9993$), giúp triệt tiêu dao động ngẫu nhiên theo $(t, \boldsymbol\epsilon)$ của từng minibatch.

<!--en:18509400-->
- **Chọn cỡ $n_{1/2}$ theo ngân sách huấn luyện:** Quá ngắn sẽ giữ lại nhiễu SGD; quá dài sẽ kéo theo các trọng số dưới khớp ở giai đoạn đầu.

<!--en:31317eb0-->
::: {.slide title="Đánh giá phân phối mẫu sinh: khoảng cách Fréchet"}

<!--en:41fe8f78-->
[Khoảng cách Wasserstein-2 trong không gian đặc trưng phân loại]{.kicker}

<!--en:2fbbd520-->
Khoảng cách Euclid trong không gian điểm ảnh không đo được chất lượng thị giác (chỉ dịch chiếc giày thể thao đi 2 điểm ảnh đã gây sai số $L_2$ khổng lồ). **Khoảng cách Fréchet (FD)** (Heusel và cộng sự, 2017) khớp hai phân phối Gauss $\mathcal{N}(\boldsymbol\mu_p, \boldsymbol\Sigma_p)$ và $\mathcal{N}(\boldsymbol\mu_q, \boldsymbol\Sigma_q)$ lên các đặc trưng $128$ chiều trích xuất từ một bộ phân loại miền (`FeatureCNN`, độ chính xác kiểm tra khoảng $93\%$):

<!--en:75b2886b-->
::: {.slide title="Hiệu chuẩn FD: sàn mẫu hữu hạn tỷ lệ 1/n" layout="tight"}

<!--en:3d3b2cd3-->
[Vì sao con số FD thô cần một thang tham chiếu]{.kicker}

<!--en:041cac57-->
- **Vì sao hai tập ảnh thật rời nhau vẫn có điểm $> 0$:** Hiệp phương sai mẫu dao động cỡ $O(1/\sqrt{n})$, tạo ra độ chệch dương $+O(1/n)$ qua biểu thức $(\boldsymbol\Sigma_p^{1/2}\boldsymbol\Sigma_q\boldsymbol\Sigma_p^{1/2})^{1/2}$.

<!--en:32be8d4e-->
- **Hai quy tắc bất di bất dịch:** (1) Không bao giờ so sánh FD ở các cỡ mẫu $n$ khác nhau (sàn ảnh thật giảm $5\times$ từ $0.87$ tại $n = 1{,}000$ xuống $0.17$ tại $n = 5{,}000$); (2) bỏ qua mọi chênh lệch nhỏ hơn biên độ nhiễu giữa các hạt giống ($\pm 0.05$ tại $n = 5{,}000$).

<!--en:e3c3ff6f-->
::: {.slide title="Hiệu chuẩn FD: sàn mẫu hữu hạn tỷ lệ 1/n (mã nguồn)" layout="tight"}

<!--en:3d3b2cd3-2-->
[Vì sao con số FD thô cần một thang tham chiếu]{.kicker}

<!--en:06e62637-->
::: {.slide title="Khảo sát ghép cặp: trọng số EMA so với chuỗi 1000 bước"}

<!--en:998be979-->
[Đo tác động của EMA và số bước trên cùng nhiễu khởi tạo]{.kicker}

<!--en:233c1a32-->
Trên ba tập dùng chung gồm $5{,}000$ tensor nhiễu: 50 bước Euler với trọng số EMA (`ema`) và với điểm lặp cuối thô (`net`), cùng 1000 bước VP tổ tiên (qua `make_pred`):

<!--en:1b1b39f0-->
- **EMA mang lại mức cải thiện lớn $\approx +0.5$ FD:** Trong mọi lần thử, trọng số cuối thô đạt $\approx 1.3$–$1.5$ so với $\approx 0.8$ của EMA, đồng thời EMA chỉ dao động $\pm 0.02$ giữa các hạt giống nhiễu.

<!--en:5cb91fc9-->
- **Chuỗi tổ tiên 1000 bước giảm thêm $\approx 0.15$ FD:** Đạt $\approx 0.65$ FD nhưng tốn **chi phí tính toán gấp $20\times$** so với 50 bước Euler (tạo động lực cho các bộ giải bậc cao tốc độ nhanh ở §{sec_diffusion-samplers}).

<!--en:f51c25ee-->
::: {.slide title="Quy tắc Bayes trên hàm điểm và dẫn hướng bằng bộ phân loại"}

<!--en:1d6f8365-->
[Lái quá trình sinh mẫu về phía một lớp]{.kicker}

<!--en:e2747968-->
Làm thế nào để đẩy các mẫu sinh hướng mạnh về lớp $c$ hơn cả phân phối có điều kiện thông thường $p_t(\mathbf{x} \mid c)$? Viết quy tắc Bayes tại mức nhiễu $t$, $p_t(\mathbf{x} \mid c) = p_t(\mathbf{x})\,p_t(c \mid \mathbf{x}) / p(c)$, rồi lấy $\nabla_{\mathbf{x}} \log(\cdot)$ sẽ khử mất phân phối tiên nghiệm $p(c)$:

<!--en:1a255709-->
- **Dẫn hướng bằng bộ phân loại (Dhariwal và Nichol, 2021):** Khuếch đại gradient log-hợp lý của một bộ phân loại ngoài nhận biết mức nhiễu $p_{\boldsymbol\phi}(c \mid \mathbf{x}, t)$ theo **hệ số dẫn hướng** $\gamma \ge 0$:
  $$\tilde{\mathbf{s}}(\mathbf{x}, t, c) = \nabla_{\mathbf{x}} \log p_t(\mathbf{x}) + \gamma\,\nabla_{\mathbf{x}} \log p_{\boldsymbol\phi}(c \mid \mathbf{x}, t)$$

<!--en:63c46422-->
- **Nhược điểm của bộ phân loại ngoài:** Phải huấn luyện riêng một bộ phân loại có điều kiện theo nhiễu $p_{\boldsymbol\phi}(c \mid \mathbf{x}_t, t)$ trên mọi $t \in [0, 1]$, và việc leo dốc theo $\nabla_{\mathbf{x}} \log p_{\boldsymbol\phi}$ dễ khai thác các hướng đối kháng của bộ phân loại.

<!--en:4d6090d8-->
::: {.slide title="Dẫn hướng không cần bộ phân loại (CFG): điều hướng ngầm"}

<!--en:bc98af52-->
[Loại bỏ bộ phân loại bên ngoài]{.kicker}

<!--en:d5b0bfed-->
- **Gradient bộ phân loại Bayes ngầm (Ho và Salimans, 2022):** Đảo ngược quy tắc Bayes để thu được $\nabla_{\mathbf{x}}\log p_t(c \mid \mathbf{x}) = \mathbf{s}_c(\mathbf{x}, t) - \mathbf{s}_\varnothing(\mathbf{x}, t)$.

<!--en:e3a4437b-->
- **Tính bất biến phổ quát qua từ điển:** Vì $(1 - \gamma) + \gamma = 1$, cùng một phép ngoại suy tuyến tính ấy áp dụng y hệt cho các dự đoán $\hat{\mathbf{x}}_0$, $\hat{\boldsymbol\epsilon}$, $\hat{\mathbf{v}}$, hàm điểm và vận tốc.

<!--en:4726b46f-->
::: {.slide title="Hình học và lập trình theo batch của CFG"}

<!--en:ae0c2513-->
[Ngoại suy vượt quá kỳ vọng có điều kiện]{.kicker}

<!--en:0cb15296-->
Với $\gamma > 1$, biểu thức $\hat{\mathbf{x}}_0^\gamma = \hat{\mathbf{x}}_0^\varnothing + \gamma(\hat{\mathbf{x}}_0^c - \hat{\mathbf{x}}_0^\varnothing)$ ngoại suy vượt qua kỳ vọng hậu nghiệm của lớp:

<!--en:bf8f983a-->
- **Batch nhân đôi mỗi bước:** Với $\gamma \neq 1$, `cfg` ghép nối $[\mathbf{x}, \mathbf{x}]$ kèm nhãn $[c, \varnothing]$, làm tăng gấp đôi chi phí tính toán mỗi bước ($100$ lượt chạy U-Net cho $50$ bước Euler).

<!--en:175d3d29-->
::: {.slide title="Đánh đổi trong dẫn hướng: độ đa dạng so với tính điển hình"}

<!--en:960e6173-->
[5000 mẫu cho mỗi hệ số dẫn hướng γ, dùng chung nhiễu]{.kicker}

<!--en:31495441-->
Dẫn hướng đánh đổi độ bao phủ phân phối (FD) lấy mức độ bám sát lớp:

<!--en:d678f042-->
- **$\gamma = 0$:** độ khớp lớp ở mức ngẫu nhiên (10%), FD gần $2.7$.

<!--en:1f1e380d-->
- **$\gamma \approx 1$:** FD thấp nhất (khoảng $0.8$); độ khớp lớp gần $90\%$, sát mức $93\%$ của mạng đặc trưng trên ảnh kiểm tra thật.

<!--en:96589553-->
- **$\gamma \ge 3$:** độ khớp lớp trên $99\%$, nhưng FD tăng lên $4$–$6$ khi mẫu sinh co sập về các nguyên mẫu của lớp.

<!--en:084d5e4a-->
::: {.slide title="Trực quan hóa không điều kiện (γ = 0) so với có dẫn hướng (γ = 4)" layout="tight"}

<!--en:41a539e2-->
[Nguyên mẫu chính tắc so với mẫu nhập nhằng]{.kicker}

<!--en:96ef21b9-->
Cùng $40$ nhiễu khởi tạo tại $\gamma = 0$ (trái) và $\gamma = 4$ (phải) lý giải vì sao người dùng thường ưa chuộng $\gamma$ cao bất chấp FD tệ hơn:

<!--en:b5cc4ca2-->
::: {.slide title="Chẩn đoán suy giảm FD ở chế độ không điều kiện (γ = 0)" layout="code"}

<!--en:f267ca21-->
[Lệch tỷ lệ lớp so với chất lượng mẫu nội lớp]{.kicker}

<!--en:6ba71050-->
Vì sao FD không điều kiện ($\gamma = 0$, $\mathrm{FD} \approx 2.75$) cao gấp hơn ba lần FD có điều kiện ($\gamma = 1$, $\mathrm{FD} \approx 0.82$)? Ta kiểm tra xem sự lệch tỷ lệ lớp giải thích được bao nhiêu phần của khoảng cách này:

<!--en:c773f584-->
- **Lệch tỷ lệ lớp chiếm chưa tới một phần sáu khoảng cách:** Tuy $\gamma = 0$ sinh thừa áo len chui đầu ($13\%$–$14\%$) và sinh thiếu xăng-đan ($6\%$–$7\%$), việc lấy mẫu lại $5{,}000$ ảnh thật theo đúng biểu đồ tần suất lệch đó chỉ làm FD ảnh thật tăng thêm $0.2$–$0.3$ (từ $0.19$ lên $0.4$–$0.5$).

<!--en:4d2c2f69-->
- **Nguyên nhân thực sự (hơn năm phần sáu khoảng cách):** Do chỉ được huấn luyện trên $10\%$ số minibatch không có gợi ý lớp, $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, \varnothing)$ sinh nhiều trang phục pha trộn, nhập nhằng hơn – và sai số của nó đi vào mọi bước có dẫn hướng với trọng số $(1 - \gamma)$.

<!--en:e7b6226a-->
::: {.slide title="Lý thuyết: vì sao quỹ đạo ODE có dẫn hướng vượt quá mật độ nghiêng"}

<!--en:5394b5a0-->
[Phân tích chính xác trên các lớp Gauss]{.kicker}

<!--en:18771401-->
- **Mật độ nghiêng tĩnh so với hiện tượng vượt mức động của ODE ($\mu_c = 1, s = 0.5, S^2 = 2, \gamma = 4$):**
  - Mật độ nghiêng tĩnh tại $t = 0$ là $\tilde{p}_0 \propto p_0^{1-\gamma}p_0(\cdot \mid c)^\gamma$ làm bề rộng thu hẹp $2\times$ ($0.50 \to 0.26$) và dịch kỳ vọng tới $1.10$.
  - Tích phân ODE có dẫn hướng từ $t = 1 \to 0$ làm bề rộng co lại **khoảng $23\times$ xuống $0.02$** và dịch kỳ vọng tới $1.23$.

<!--en:14115144-->
::: {.slide title="Vì sao dẫn hướng ở mức nhiễu cao phá vỡ cận độ cong"}

<!--en:b9009d37-->
[Bất nhất quán trên đường đi và các biện pháp khắc phục hiện đại]{.kicker}

<!--en:7561e99f-->
- **Trần độ cong của tích chập Gauss:** Mọi mật độ biên hợp lệ $p_t = p_0 * \mathcal{N}(\mathbf{0}, \sigma_t^2\mathbf{I})$ đều thỏa mãn $-\nabla^2\log p_t(\mathbf{x}) \preceq (1/\sigma_t^2)\mathbf{I}$.

<!--en:6dc208c6-->
- **Vi phạm ở mức nhiễu cao:** Với $\gamma > S^2/(S^2 - s^2) = 8/7$, độ chính xác có dẫn hướng $1/v_t$ vượt quá $1/t^2$ ở gần $t = 1$ (vi phạm cận trên toàn miền $t \in (0.24, 1]$ tại $\gamma = 4$).

<!--en:3920e360-->
- **Các biện pháp khắc phục hiện đại:** Chỉ áp dụng $\gamma > 1$ trong một **khoảng dẫn hướng** trung gian (Kynkäänniemi và cộng sự, 2024) hoặc dùng **tự dẫn hướng** đối chiếu với một mô hình có điều kiện yếu hơn (Karras và cộng sự, 2024).

<!--en:7ce32aa6-->
::: {.slide title="Kiểm tra khái niệm: vùng tiếp nhận, sàn FD và CFG"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:31f6717f-->
Hãy kiểm tra mức độ nắm vững thiết kế U-Net, hiệu chuẩn khoảng cách Fréchet và dẫn hướng không cần bộ phân loại:

<!--en:4574e17f-->
1. **Giảm mẫu trong U-Net so với vùng tiếp nhận:** Mỗi phép tích chập $3 \times 3$ mở rộng vùng tiếp nhận của một điểm ảnh thêm $2$ điểm ảnh ($1 + 2k$ sau $k$ tầng). Cần bao nhiêu tầng $k$ để bao phủ $28$ điểm ảnh ở độ phân giải gốc so với cổ chai cỡ $7 \times 7$?

<!--en:f1e25516-->
2. **So sánh FD giữa các kích thước mẫu khác nhau:** Mô hình A đạt $\mathrm{FD} = 0.85$ khi đánh giá trên $n = 1{,}000$ ảnh; Mô hình B đạt $\mathrm{FD} = 0.80$ khi đánh giá trên $n = 5{,}000$ ảnh (dùng cùng `FeatureCNN`). Mô hình nào gần phân phối thật hơn?

<!--en:f5d5ea52-->
3. **Tính toán dẫn hướng Gauss:** Với lớp $\mathcal{N}(1, 0.5^2)$ nằm trong $\mathcal{N}(0, 2)$ tại hệ số dẫn hướng $\gamma = 2$, phương sai nghiêng tĩnh $v$, độ lệch chuẩn $\sqrt{v}$ và kỳ vọng bằng bao nhiêu?

<!--en:557b98b6-->
**Đáp án:**

<!--en:164913dd-->
1. Ở kích thước $28 \times 28$, $1 + 2k \ge 28 \implies \mathbf{k = 14}$ tầng. Ở kích thước $7 \times 7$ (nơi mỗi vị trí bao phủ một mảnh $4 \times 4$), $1 + 2k \ge 7 \implies \mathbf{k = 3}$ tầng.

<!--en:86297328-->
2. **Mô hình A tốt hơn nhiều:** Tại $n = 1{,}000$, sàn tham chiếu ảnh thật so với ảnh thật là $\approx 0.87$, nên Mô hình A ($0.85$) không thể phân biệt với dữ liệu thật. Tại $n = 5{,}000$, sàn ảnh thật là $\approx 0.17$, nên Mô hình B ($0.80$) cao gấp gần $5\times$ mức sàn.

<!--en:5ca8b4f9-->
3. $1/v = \gamma/s^2 - (\gamma - 1)/S^2 = 2/0.25 - 1/2 = 7.5 \implies v = 2/15 \approx 0.133$ (**bề rộng $\sqrt{v} \approx \mathbf{0.37} < 0.5$**), và **$\text{mean} = \gamma v / s^2 = 2(2/15)/0.25 \approx \mathbf{1.07} > 1$**.

<!--en:3da1e225-->
::: {.slide title="Tóm tắt: khuếch tán ảnh, đánh giá và dẫn hướng"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:70902993-->
| Thành phần | Cơ chế / công thức | Kết quả định lượng trên Fashion-MNIST | Khuyến nghị thực hành |

<!--en:335f1564-->
| **U-Net khử nhiễu** | Bộ mã hóa–giải mã $28 \to 14 \to 7$ + kết nối tắt | $80\%$ tham số ở độ phân giải thấp; $57\%$ MAC ở cỡ $28 \times 28$ | Đặt dung lượng kênh ở độ phân giải thấp; dùng GroupNorm |

<!--en:01ea7032-->
| **EMA trọng số** | $\bar{\boldsymbol\theta} \leftarrow \bar{\boldsymbol\theta} + (1 - 2^{-1/n_{1/2}})(\boldsymbol\theta - \bar{\boldsymbol\theta})$ | Giảm FD đi **$0.4$–$0.6$** so với điểm lặp cuối | Luôn lấy mẫu từ trọng số EMA ($n_{1/2} \approx 10^3$–$10^4$) |

<!--en:b4ea6e86-->
| **Khoảng cách Fréchet (FD)** | $\|\boldsymbol\mu_p - \boldsymbol\mu_q\|^2 + \operatorname{tr}(\boldsymbol\Sigma_p + \boldsymbol\Sigma_q - 2(\boldsymbol\Sigma_p^{1/2}\boldsymbol\Sigma_q\boldsymbol\Sigma_p^{1/2})^{1/2})$ | Sàn ảnh thật giảm $5\times$ từ $0.87$ ($1\text{k}$) xuống $0.17$ ($5\text{k}$) | Luôn báo cáo kích thước mẫu $n$ cùng sàn ảnh thật so với ảnh thật |

<!--en:6cf6f186-->
| **Dropout nhãn** | Thay nhãn $c \leftarrow \varnothing$ với xác suất $p_{\textrm{drop}} = 0.1$ | Huấn luyện đồng thời $\mathbf{u}_c$ ($90\%$) và $\mathbf{u}_\varnothing$ ($10\%$) | $p_{\textrm{drop}} \in [0.1, 0.2]$ là đủ cho đường cơ sở không điều kiện |

<!--en:917d3a02-->
| **Dẫn hướng không cần bộ phân loại** | $\tilde{\mathbf{u}} = \mathbf{u}_\varnothing + \gamma(\mathbf{u}_c - \mathbf{u}_\varnothing)$ | $\gamma = 1.25$ nâng độ khớp lớp $89\% \to 94\%$ với FD giữ nguyên | Chọn $\gamma \approx 1.25$ nhẹ để tối ưu FD phân phối; $\gamma > 2$ cho tính điển hình |
