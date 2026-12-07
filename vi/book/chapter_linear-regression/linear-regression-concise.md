<!--en:216c2dac-->
# Lập trình súc tích hồi quy tuyến tính

<!--en:3cb13709-->
Trong :numref:`sec_linear_scratch`, chúng ta đã tự xây dựng mọi mảnh ghép của hồi quy tuyến tính từ các tensor thô: cấp phát tham số, lượt truyền xuôi affine, hàm mất mát bình phương, vi phân chế độ ngược, bộ sinh minibatch và bước cập nhật SGD. Sang :numref:`sec_oo-design`, ta tổ chức các thành phần đó thành những lớp cơ sở tái sử dụng (`d2l.Module`, `d2l.DataModule` và `d2l.Trainer`), đồng thời kiểm chứng rằng `LinearRegressionScratch` khi huấn luyện qua `trainer.fit(model, data)` tái tạo đúng kết quả chuẩn.

<!--en:491c2121-->
Tự tay viết và kiểm thử các tensor tham số thô cùng quy tắc cập nhật rất dễ dàng đối với mô hình tuyến tính 3 tham số, nhưng các kiến trúc hiện đại như ResNet-50 (:numref:`sec_resnet`) hay GPT (:numref:`sec_gpt`) quản lý từ hàng triệu đến hàng tỷ tham số trải qua hàng chục tầng và huấn luyện bằng các bộ tối ưu hóa thích nghi có trạng thái. Vì vậy, các framework học sâu gồm PyTorch :cite:`Paszke.Gross.Massa.ea.2019`, JAX :cite:`Frostig.Johnson.Leary.2018` (cùng Flax và Optax), TensorFlow :cite:`Abadi.Barham.Chen.ea.2016` và MXNet :cite:`Chen.Li.Li.ea.2015` đều cung cấp sẵn các tầng đã tối ưu hóa phần cứng, các hàm mất mát cơ sở đã kiểm định số học và những bộ tối ưu hóa tiêu chuẩn. Trong mục này, ta sẽ xem có thể biểu diễn hồi quy tuyến tính súc tích đến mức nào khi lắp ghép các khối xây dựng bậc cao đó vào `d2l.Module` và `d2l.Trainer`.

<!--en:4d13c0fd-->
## Tầng kết nối đầy đủ

<!--en:64f7f409-->
Trong bản lập trình súc tích, lớp con `LinearRegression(d2l.Module)` bọc một tầng kết nối đầy đủ tích hợp sẵn duy nhất có một nút đầu ra, khởi tạo trọng số từ $\mathcal{N}(0, 0.01^2)$ và hệ số điều chỉnh bằng không.

<!--en:a8c98ebc-->
Lớp `nn.LazyLinear(1)` của PyTorch chỉ yêu cầu số chiều đầu ra tại thời điểm khởi tạo và tự động suy ra số đặc trưng đầu vào $d$ ngay ở lượt truyền xuôi đầu tiên.

<!--en:e7a2cb3c-->
Lớp `nn.Dense(1)` của Gluon cũng suy ra số chiều đầu vào theo cơ chế trễ khi minibatch đầu tiên đi qua nó.

<!--en:39b2baee-->
Tầng `layers.Dense(1)` của Keras tương tự cũng suy ra độ rộng đầu vào theo cơ chế trễ ở lời gọi đầu tiên.

<!--en:510d8f4e-->
Các tầng Flax NNX cấp phát tham số ngay lập tức khi khởi tạo, do đó `nnx.Linear` nhận cả số chiều đầu vào (`num_inputs`, ở đây ta đặt bằng `2`) lẫn số chiều đầu ra (`1`).

<!--en:0877220c-->
Lưu ý rằng `LinearRegression` thậm chí không cần định nghĩa `forward`: nó kế thừa `Module.forward` từ :numref:`sec_oo-design`, vốn ủy quyền trực tiếp cho `self.net(X)`.

<!--en:6f5e4337-->
## Hàm mất mát

<!--en:94bd9db2-->
Thay vì viết thủ công $(\hat{y} - y)^2 / 2$, ta ủy quyền `loss` cho hàm sai số bình phương trung bình tích hợp sẵn của framework. Sai số bình phương trung bình tiêu chuẩn lược bỏ thừa số $\frac{1}{2}$ so với hàm mất mát tự viết từ đầu, nên giá trị của nó gấp đôi bản tự viết và đi ngang ở mức $\sigma^2 = 10^{-4}$ thay vì $\sigma^2 / 2$.

<!--en:0d66f2a1-->
Hàm `gluon.loss.L2Loss` của MXNet đã bao gồm sẵn thừa số $\frac{1}{2}$, nên ta nhân nó với $2$ để khớp với sai số bình phương trung bình tiêu chuẩn.

<!--en:8aa0af9a-->
## Bộ tối ưu hóa

<!--en:73e27925-->
Tương tự, `configure_optimizers` trả về bộ tối ưu hóa SGD theo minibatch tích hợp sẵn của framework, kết nối với các tham số đã đăng ký của mô-đun cùng tốc độ học `self.lr`:

<!--en:ae027837-->
## Huấn luyện với các thành phần của framework

<!--en:a5c1ad1c-->
Sau khi định nghĩa xong `LinearRegression`, việc huấn luyện rút gọn lại chỉ còn khởi tạo mô-đun dữ liệu, mô hình (với tốc độ học $\eta = 0.015$, giảm một nửa so với mức $\eta = 0.03$ của bản lập trình từ đầu để bù lại gradient MSE tăng gấp đôi) và `d2l.Trainer(max_epochs=10)`, rồi gọi `trainer.fit(model, data)`:

<!--en:0e49b824-->
Mất mát kiểm định cuối cùng rơi vào khoảng sai lệch $3\%$ quanh sàn nhiễu lý thuyết $\sigma^2 = 10^{-4}$, phản chiếu đúng kết quả của bản lập trình từ đầu. Ta hãy thêm một phương thức trợ giúp nhỏ `get_w_b` để trích xuất tensor trọng số và hệ số điều chỉnh học được từ tầng của framework rồi đem đối chiếu với $(\mathbf{w}^*, b^*)$:

<!--en:89073002-->
Một lần nữa, sai số của $\hat{\mathbf{w}}$ và $\hat{b}$ vẫn nằm gọn trong phạm vi khoảng một phần nghìn, khớp với lượt chạy tự lập trình vì các nguồn sai số chi phối (nhiễu nhãn trên $1{,}000$ mẫu và khoảng cách còn lại sau $10$ epoch) đều hệt nhau bất kể ai là người viết mã cho tầng mạng.

<!--en:632d52e1-->
Mọi phép kiểm tra trong ba mục vừa qua đều dựa vào việc biết trước các tham số thực – một điều xa xỉ không bao giờ có trên các tập dữ liệu thực tế; sang :numref:`sec_generalization_basics`, ta sẽ giải quyết bài toán đánh giá mô hình chỉ dựa thuần túy vào dữ liệu tách riêng.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:5350d0e0-->
Khi sử dụng các API bậc cao của framework, hồi quy tuyến tính thu gọn thành một tầng kết nối đầy đủ duy nhất nằm trong lớp con của `d2l.Module`, ủy quyền `loss` cho hàm sai số bình phương trung bình tích hợp sẵn và `configure_optimizers` cho SGD tích hợp sẵn. Vì sai số bình phương trung bình tiêu chuẩn lược bỏ thừa số $\frac{1}{2}$ so với hàm mục tiêu tự viết từ đầu, cả giá trị mất mát (chạm sàn tại $\sigma^2 = 10^{-4}$) lẫn gradient của nó đều tăng gấp đôi, nên việc giảm một nửa tốc độ học xuống $\eta = 0.015$ sẽ tái tạo chính xác các bước cập nhật tham số của bản lập trình từ đầu. Vì `LinearRegression` tuân thủ giao ước của `d2l.Module`, `d2l.Trainer` khớp mô hình mà không cần thay đổi một dòng nào ở luồng dữ liệu hay vòng lặp huấn luyện.

<!--en:2294243a-->
## Bài tập

<!--en:762c1537-->
1. [code] **Tầng không có hệ số điều chỉnh.** Hãy xây dựng `LinearRegression` với một tầng không có hệ số điều chỉnh (tầng kết nối đầy đủ của mọi framework đều có đối số tắt hệ số điều chỉnh) và huấn luyện nó như trong mục này.
    1. Trước khi huấn luyện, hãy dự đoán giá trị mà tại đó mất mát kiểm định đi ngang bằng cách dùng công thức sai số bình phương kỳ vọng từ :numref:`sec_linear_scratch` (có tính đến thừa số $2$ trong sai số bình phương trung bình). Sau đó hãy kiểm chứng dự đoán của bạn.
    1. Hãy dự đoán các trọng số hội tụ về đâu và kết thúc cách $\mathbf{w}^*$ bao xa. Vì các đặc trưng có trung bình bằng không, hệ số điều chỉnh bị thiếu tác động lên trọng số giống như nhiễu nhãn có độ lệch chuẩn $b^* = 4.2$; đại lượng này đi vào cả sai số ước lượng của :numref:`subsec_synthetic-regression-data-recovery` lẫn hình cầu nhiễu của SGD theo minibatch (:numref:`sec_linear_regression`). Hãy so sánh dự đoán của bạn với sai số thực tế của các trọng số sau huấn luyện.
   :exlabel:`ex_linear-regression-concise-no-bias`

<!--en:ca87da4a-->
1. [code] **Nhiều đầu ra.** Hãy đổi độ rộng đầu ra của tầng trong `LinearRegression` từ 1 sang 2. Sau khi khởi tạo `data`, hãy nối thêm vào `data.y` cột nhãn thứ hai $y_2 = \mathbf{x}^\top \mathbf{w}_2^* + b_2^* + \epsilon_2$, được tính từ `data.X` với bộ tham số sinh tùy chọn và nhiễu có cùng độ lớn.
    1. Hãy chứng minh rằng tổng mất mát bình phương trên hai đầu ra tách thành hai bài toán hồi quy tuyến tính độc lập, mỗi đầu ra một bài toán. Từ đó kết luận rằng các tham số học được của đầu ra này không phụ thuộc vào nhãn của đầu ra kia.
    1. Các hàm mất mát của framework lấy trung bình trên toàn bộ mọi phần tử của ma trận sai số kích thước $|\mathcal{B}| \times 2$ trên một minibatch $\mathcal{B}$, chứ không chỉ lấy trung bình theo số mẫu. Hãy cho biết gradient theo tham số của từng đầu ra co lại theo hệ số nào so với mô hình một đầu ra, và tốc độ học nào sẽ tái tạo lại lượt chạy huấn luyện một đầu ra. Hãy xác nhận điều này bằng cách huấn luyện cả hai mô hình từ cùng bộ tham số khởi tạo trên cùng các minibatch.

<!--en:7929096a-->
1. [code] **Thang đo đặc trưng và cỡ bước.** Hãy nhân cột đầu tiên của `data.X` với 100 sau khi tạo `data`, giữ nguyên `data.y`, sao cho trọng số sinh dữ liệu của đặc trưng đó trở thành $0.02$. Hãy nhớ lại từ Bài tập :exref:`ex_linear-regression-scratch-stability` rằng thuật toán hạ gradient sẽ phân kỳ một khi $\eta$ vượt quá $2/\mu_{\max}$, trong đó $\mu_{\max}$ là trị riêng lớn nhất của ma trận Hesse $\mathbf{H}$ của hàm mất mát.
    1. Hãy tính $\mathbf{H}$ cho `LinearRegression.loss` và ước lượng các trị riêng của nó trước và sau khi đổi thang đo.
    1. Hãy dự đoán tốc độ học lớn nhất mà quá trình huấn luyện chưa bị phân kỳ trước và sau khi đổi thang đo, rồi kiểm chứng cả hai dự đoán bằng cách huấn luyện với các tốc độ học lân cận.
    1. Tại một tốc độ học ngay sát dưới ngưỡng giới hạn mới, hãy dự đoán trọng số thứ hai cần bao nhiêu bước cập nhật để giảm sai số của nó đi 100 lần, rồi so sánh dự đoán với kết quả đo thực tế. Sau đó hãy chuẩn hóa đặc trưng đã đổi thang đo như trong :numref:`sec_pandas` và chỉ ra rằng `lr=0.015` hoạt động hiệu quả trở lại.

<!--en:532140ec-->
1. [code] **Sai số tối ưu hóa so với sai số ước lượng.** ● Hãy huấn luyện `LinearRegression` với `lr=0.015` và `max_epochs=10` trên `SyntheticRegressionData` khi đặt `num_train` lần lượt nhận từng giá trị trong $5, 50, 500, 5{,}000$ và `batch_size=min(32, num_train)`. Ở mỗi lượt chạy, hãy so sánh khoảng cách $\|\hat{\mathbf{w}} - \mathbf{w}^*\|_2$ từ trọng số sau huấn luyện tới trọng số sinh dữ liệu $\mathbf{w}^*$ lưu trong `data.w` với chính khoảng cách đó của nghiệm bình phương tối thiểu trên cùng dữ liệu huấn luyện, được tính như ở tiểu mục khôi phục tham số (:numref:`subsec_synthetic-regression-data-recovery`).
    1. Hãy đếm số bước cập nhật tham số trong mỗi lượt chạy và giải thích tỷ số giữa hai sai số ứng với từng giá trị `num_train`.
    1. Hãy tìm số epoch mà sau đó lượt chạy với `num_train=5` tiến vào phạm vi gấp không quá hai lần sai số bình phương tối thiểu tương ứng.

<!--en:0b6a5df3-->
[Thảo luận](https://d2l.discourse.group/t/44)

<!--en:7b39ab9d-->
[Thảo luận](https://d2l.discourse.group/t/45)

<!--en:08464b8d-->
[Thảo luận](https://d2l.discourse.group/t/204)

<!--en:f95ef81b-->
[Thảo luận](https://d2l.discourse.group/t/17977)

<!--en:cbdf3032-->
Lập trình súc tích hồi quy tuyến tính<br>
**tầng của framework · suy luận kích thước trễ · hệ số tỷ lệ mất mát MSE · bộ tối ưu tích hợp sẵn · tái sử dụng Trainer**

<!--en:94d766df-->
::: {.slide title="Vì sao chuyển từ mã lập trình từ đầu sang API súc tích của framework?"}

<!--en:7b7950ad-->
[Mở rộng lên các mạng học sâu]{.kicker}

<!--en:63979fb0-->
- **Các tầng tối ưu phần cứng:** Thay thế việc cấp phát thủ công `w, b` cùng `matmul(X, w) + b` bằng một tầng kết nối đầy đủ duy nhất của framework.

<!--en:58ce7236-->
- **Hàm mất mát và bộ tối ưu đã kiểm thử:** Thay hàm `squared_loss` thủ công và vòng lặp cập nhật tham số bằng MSE cùng `SGD` tích hợp sẵn của framework.

<!--en:ec52a503-->
- **Không cần sửa đổi Trainer:** Tái sử dụng nguyên vẹn `SyntheticRegressionData` và `d2l.Trainer` từ mục thiết kế hướng đối tượng.

<!--en:e139fa15-->
::: {.slide title="Mô hình súc tích: một tầng kết nối đầy đủ duy nhất" except="jax"}

<!--en:352e813a-->
[API tầng của framework]{.kicker}

<!--en:eb94e965-->
- **Kế thừa `forward` và suy luận kích thước trễ:** `d2l.Module.forward(X)` ủy quyền trực tiếp cho `self.net(X)`; tầng kết nối đầy đủ của framework tự động suy ra số chiều đầu vào $d = 2$ ở minibatch đầu tiên.

<!--en:8eac08be-->
::: {.slide title="Mô hình súc tích: một tầng kết nối đầy đủ duy nhất" only="jax"}

<!--en:352e813a-2-->
[API tầng của framework]{.kicker}

<!--en:ea7a10ee-->
- **Kế thừa `forward` và cấp phát kích thước tức thời:** `d2l.Module.forward(X)` ủy quyền trực tiếp cho `self.net(X)`; `nnx.Linear` cấp phát tham số ngay lúc khởi tạo nên ta truyền tường minh số chiều đầu vào $d = 2$.

<!--en:1b8d75bb-->
::: {.slide title="Khởi tạo tham số: trọng số Gauss nhỏ, hệ số điều chỉnh bằng không" only="pytorch"}

<!--en:eb1bfb15-->
[Khởi tạo trọng số và hệ số điều chỉnh]{.kicker}

<!--en:ba3aa3e2-->
- **Tầng khởi tạo trễ (`LazyLinear`):** Cấp phát kích thước thực bằng lời gọi giả `model(data.X[:1])`, sau đó áp dụng `normal_(0, 0.01)` lên trọng số và `zeros_` lên hệ số điều chỉnh.

<!--en:e2c9a444-->
::: {.slide title="Khởi tạo tham số: trọng số Gauss nhỏ, hệ số điều chỉnh bằng không" only="tensorflow"}

<!--en:eb1bfb15-2-->
[Khởi tạo trọng số và hệ số điều chỉnh]{.kicker}

<!--en:003ab0e4-->
- **Bộ khởi tạo trì hoãn (`Dense`):** Gắn `RandomNormal(stddev=0.01)` lúc khởi tạo; trọng số được cấp phát ở minibatch đầu tiên và hệ số điều chỉnh bắt đầu bằng không.

<!--en:3c42279e-->
::: {.slide title="Khởi tạo tham số: trọng số Gauss nhỏ, hệ số điều chỉnh bằng không" only="mxnet"}

<!--en:eb1bfb15-3-->
[Khởi tạo trọng số và hệ số điều chỉnh]{.kicker}

<!--en:f11542b9-->
- **Bộ khởi tạo trì hoãn (`Dense`):** Gắn `init.Normal(0.01)` lúc khởi tạo; trọng số được cấp phát ở minibatch đầu tiên và hệ số điều chỉnh bắt đầu bằng không.

<!--en:58574123-->
::: {.slide title="Khởi tạo tham số: trọng số Gauss nhỏ, hệ số điều chỉnh bằng không" only="jax"}

<!--en:eb1bfb15-4-->
[Khởi tạo trọng số và hệ số điều chỉnh]{.kicker}

<!--en:b35203da-->
- **Tầng cấp phát tức thời (`nnx.Linear`):** Cấp phát các mảng ngay lúc khởi tạo với `num_inputs=2`, `kernel_init=normal(0.01)` và `rngs`; hệ số điều chỉnh bắt đầu bằng không.

<!--en:3ea06a6a-->
::: {.slide title="Hàm mất mát MSE của framework và việc giảm một nửa tốc độ học"}

<!--en:1f879c30-->
[Co giãn mất mát và sự gắn kết siêu tham số]{.kicker}

<!--en:131b0402-->
- **Vì sao giảm một nửa $\eta$ từ $0.03$ xuống $0.015$:** Hàm MSE tiêu chuẩn của framework bỏ qua thừa số $\frac{1}{2}$, làm tăng gấp đôi cả giá trị mất mát (sàn $\sigma^2 = 10^{-4}$) lẫn gradient ($2\mathbf{g}$); giảm một nửa $\eta = 0.015$ giúp bước cập nhật $-\eta(2\mathbf{g}) = -0.03\mathbf{g}$ trùng khít với bản lập trình từ đầu.

<!--en:bae01c36-->
::: {.slide title="Cấu hình bộ tối ưu hóa tích hợp sẵn của framework"}

<!--en:291636bc-->
[Trừu tượng hóa bộ tối ưu hóa]{.kicker}

<!--en:02937ffb-->
- **Tự động thu thập tham số:** Framework gom mọi tham số đã đăng ký bằng cách duyệt cây mô-đun, nên bộ tối ưu hóa không cần danh sách tensor truyền thủ công.

<!--en:aa09aa3b-->
::: {.slide title="Huấn luyện và khôi phục tham số bằng các thành phần framework"}

<!--en:ad59a9d8-->
[Thực thi súc tích đầu cuối]{.kicker}

<!--en:1ec8b0dd-->
Khớp `LinearRegression(lr=0.015)` bằng `d2l.Trainer(max_epochs=10)` tái tạo đúng tốc độ hội tụ giảm $7\times$ mỗi epoch và khôi phục tham số với sai số trong khoảng $10^{-3}$:

<!--en:32f65357-->
- **Chạm sàn tại $\sigma^2 = 10^{-4}$:** Vì MSE của framework bỏ thừa số $\frac{1}{2}$, mất mát ổn định ở $\sigma^2 = 10^{-4}$ (có căn bậc hai $\sqrt{10^{-4}} = 0.01 = \sigma$ chính là sai số dự đoán trung bình bình phương gốc theo đơn vị của nhãn).

<!--en:e16d0b29-->
::: {.slide title="Trích xuất và kiểm chứng tham số học được của tầng"}

<!--en:7d61e8cc-->
[Kiểm tra trọng số tầng trong framework]{.kicker}

<!--en:5f696322-->
- **Khớp với giá trị thực:** Cả trọng số lẫn hệ số điều chỉnh đều khớp với $(\mathbf{w}^*, b^*)$ trong phạm vi vài lần $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$.

<!--en:482f8a71-->
::: {.slide title="Ba mức độ trừu tượng hóa: từ đầu → hướng đối tượng từ đầu → súc tích"}

<!--en:8ec5c9f8-->
[Tiến trình sư phạm của chương]{.kicker}

<!--en:431354f0-->
- **Các hàm thuần túy:** Tensor thô `w, b`, hàm `linreg` và `squared_loss` tự viết, lượt truyền ngược thủ công và bộ sinh một lượt `minibatches`.

<!--en:34d4069e-->
- **Hướng đối tượng từ đầu (`LinearRegressionScratch`):** Đóng gói các tensor thô và `SGD(lr=0.03)` tự viết vào trong `d2l.Module`, huấn luyện qua `SyntheticRegressionData` và `d2l.Trainer`.

<!--en:8e0b237b-->
- **Súc tích (`LinearRegression`):** Thay bằng tầng kết nối đầy đủ của framework, MSE tích hợp sẵn và `SGD(lr=0.015)` tích hợp sẵn trong khi giữ nguyên `DataModule` và `Trainer`.

<!--en:f0188e78-->
::: {.slide title="Kiểm tra khái niệm: co giãn mất mát, thiếu hệ số điều chỉnh và đa đầu ra"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:8a6cd163-->
Hãy kiểm tra mức độ nắm vững các quy ước về tầng và hàm mất mát của framework qua ba câu hỏi sau:

<!--en:8873dcbc-->
1. **Vì sao mất mát ở bản súc tích đi ngang cao gấp đôi:** Vì sao lượt chạy súc tích đi ngang quanh $10^{-4}$ trong khi lượt chạy từ đầu đi ngang quanh $5 \times 10^{-5}$ trên chính cùng một bộ sinh dữ liệu tổng hợp?

<!--en:3086bcab-->
2. **Lược bỏ hệ số điều chỉnh (`bias=False`):** Nếu bạn tắt hệ số điều chỉnh trong `LinearRegression` trên tập dữ liệu của chúng ta ($b^* = 4.2$, đặc trưng có kỳ vọng bằng không $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$), MSE kiểm định sẽ đi ngang ở giá trị nào?

<!--en:4fd74cfa-->
3. **Co giãn MSE hai đầu ra:** Nếu `LinearRegression` dự đoán $2$ đầu ra thay vì $1$, MSE của framework lấy trung bình trên toàn bộ $2|\mathcal{B}|$ phần tử của ma trận phần dư. Điều đó ảnh hưởng ra sao tới gradient của từng đầu ra và tốc độ học tương đương?

<!--en:557b98b6-->
**Đáp án:**

<!--en:468759fe-->
1. MSE của framework tính $\frac{1}{|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ mà không có thừa số $\frac{1}{2}$, nên tại bộ tham số thực kỳ vọng của nó là $\mathbb{E}[\epsilon^2] = \sigma^2 = (0.01)^2 = 10^{-4}$ thay vì $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$.

<!--en:11312eaf-->
2. Vì $\mathbb{E}[\mathbf{x}] = \mathbf{0}$, các trọng số vẫn hội tụ về gần $\mathbf{w}^* = (2, -3.4)^\top$, trong khi hằng số chặn chưa được mô hình hóa $b^* = 4.2$ vẫn nằm lại trong mọi phần dư, nâng sàn MSE lên $(b^*)^2 + \sigma^2 = 4.2^2 + 10^{-4} \approx 17.64$.

<!--en:83067e78-->
3. Việc chia cho $2|\mathcal{B}|$ thay vì $|\mathcal{B}|$ làm giảm một nửa gradient theo tham số của mỗi đầu ra, do đó nhân đôi tốc độ học lên $\eta = 0.03$ sẽ khôi phục đúng cỡ bước của mô hình một đầu ra.

<!--en:ba43a2dd-->
::: {.slide title="Tóm tắt và các ý chính"}

<!--en:d018528e-->
[Tóm tắt]{.kicker}

<!--en:f6e8f2c0-->
| Thành phần | Lập trình từ đầu | Lập trình súc tích với framework | Bất biến / ý chính cần nhớ |

<!--en:a6b92315-->
| **Mô hình và tham số** | `LinearRegressionScratch` (`self.w`, `self.b`) | `LinearRegression` (tầng kết nối đầy đủ của framework) | Kế thừa `Module.forward(X) -> self.net(X)` |

<!--en:ddcf88cc-->
| **Hàm mất mát** | $\frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ | MSE tích hợp sẵn | Bỏ thừa số $1/2 \implies$ mất mát và gradient lớn gấp $2\times$ |

<!--en:8b6518eb-->
| **Bộ tối ưu và cỡ bước** | `SGD` tự viết với $\eta = 0.03$ | `SGD` tích hợp sẵn với $\eta = 0.015$ | Giảm một nửa $\eta$ giữ nguyên bước cập nhật tham số $-\eta\nabla L$ |

<!--en:91431fa0-->
| **Sàn nhiễu và khôi phục** | Sàn $\sigma^2/2 = 5 \times 10^{-5}$ | Sàn $\sigma^2 = 10^{-4}$ ($\sqrt{\text{MSE}} = \sigma = 0.01$) | Cả hai đều khôi phục $(\mathbf{w}^*, b^*)$ trong khoảng $\sim 3\sigma/\sqrt{n} \approx 10^{-3}$ |
