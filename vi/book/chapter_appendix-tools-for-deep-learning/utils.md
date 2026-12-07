<!--en:b3547dfe-->
# Hàm và lớp tiện ích

<!--en:716ee7e7-->
Mục này chứa mã nguồn lập trình các hàm và lớp tiện ích sử dụng xuyên suốt cuốn sách. Mọi ô mã đánh dấu `#@save` đều được trích chép vào gói `d2l`, nhờ vậy bất kỳ mục nào cũng có thể gọi trực tiếp các hàm đó dưới dạng `d2l.plot`, `d2l.set_figsize`, v.v.

<!--en:d31c7403-->
## Tiện ích siêu tham số

<!--en:2152a294-->
## Theo dõi tiến độ và vẽ đồ thị

<!--en:b4b4870b-->
Phần lớn đồ thị trong cuốn sách này được vẽ bằng `d2l.plot`, hàm vẽ một hoặc nhiều đường cong trên cùng một hệ trục tọa độ. Ô mã đầu tiên thiết lập định dạng hiển thị và kích thước hình vẽ (`use_svg_display`, `set_figsize`) cùng nhãn, miền giá trị và thang đo cho các trục (`set_axes`). Trên trục logarit, hàm `set_log_ticks` gắn nhãn cho toàn bộ các vạch chia chính theo cùng một quy cách thống nhất.

<!--en:eecf68ce-->
Phần lớn mã nguồn bên trong `plot` làm nhiệm vụ chuẩn hóa các dạng đầu vào khác nhau về chung một danh sách các đường cong.

<!--en:99808721-->
Lớp `ProgressBoard` của :numref:`sec_oo-design` thực hiện vẽ ngay trên luồng gọi hàm. Phương thức `show` kết xuất toàn bộ các đường cong ra một hình mới rồi thay thế khung hình trước đó của cùng bảng theo dõi ngay trong vùng đầu ra của notebook. Khi chạy hệ thống dựng sách không giao diện, chỉ lời gọi cuối cùng mới thực sự kết xuất hình, nhờ vậy mỗi notebook sau khi thực thi chỉ lưu gọn đúng một hình cho mỗi bảng theo dõi. Các đường mất mát nằm bên trục tung trái còn các đường độ chính xác nằm trên trục tung thứ hai bên phải; trong trường hợp có hai trục như vậy, hộp chú giải sẽ dời lên phía trên đồ thị để không che khuất nhóm đường nào. Các điểm kiểm định – cũng như bất kỳ đường cong nào chỉ có đúng một điểm – đều được đánh dấu chấm tròn để lần chạy chỉ một epoch vẫn hiển thị rõ ràng.

<!--en:f857136c-->
Hàm `show_trace_2d` vẽ quỹ đạo các điểm lặp của quy tắc cập nhật hai chiều – do `d2l.train_2d` của :numref:`sec_gd` trả về – đè lên các đường đồng mức của hàm mục tiêu `f`. Cửa sổ hiển thị bao phủ điểm xuất phát $(-5, -2)$ cùng điểm cực tiểu tại gốc tọa độ, đồng thời tự động mở rộng để ôm trọn quỹ đạo. Hai trục dùng chung một tỷ lệ đơn vị trừ khi quỹ đạo bị phân kỳ dọc theo một trong hai trục.

<!--en:5d93bf09-->
Hàm `plot_intervals` vẽ các ước lượng điểm kèm khoảng bất định của chúng, chẳng hạn độ chính xác kèm thanh sai số bootstrap. Tham số `series` ánh xạ mỗi nhãn chuỗi tới ba dãy có cùng độ dài với `x` gồm giá trị ước lượng cùng cận dưới và cận trên của khoảng; giá trị `nan` dùng để bỏ trống một điểm. Với `kind='errorbar'`, mỗi ước lượng hiển thị thành một dấu điểm kèm thanh chắn dọc và các chuỗi được dịch sang hai bên tại mỗi mốc `x` để các thanh không đè khuất nhau; với `kind='band'`, mỗi chuỗi là một đường liền đi kèm dải băng tô mờ bao quanh. Mảng `x` chứa các con số hoặc tên phân loại. Tham số `reference` vẽ thêm một đường ngang nét đứt như mức đoán mò ngẫu nhiên hoặc mức 0, còn `xscale` nhận `'linear'`, `'log'` hoặc `'log2'`. Chuỗi thứ $i$ được tô màu `Ci` và hàm trả về đối tượng hệ trục để mã gọi hàm có thể vẽ chồng thêm các đường đồng màu. Tham số `marks` đính thêm các bộ điểm phụ vào từng chuỗi (ví dụ bộ ước lượng thứ hai): nó ánh xạ tên bộ điểm tới mã định dạng matplotlib (`'--'`, `'D'`) cùng tọa độ `(xs, ys)` theo từng nhãn chuỗi, được vẽ bằng chính màu của chuỗi đó nhưng chỉ liệt kê một lần màu đen trong hộp chú giải.

<!--en:8c7c700c-->
## Tiện ích học tăng cường

<!--en:699fc9ea-->
Hàm `run_seeds` chạy một hàm sinh huấn luyện mỗi hạt giống một lần rồi xếp chồng các đường cong thu được thành một mảng có kích thước (hạt giống, bước, ...) – đúng khuôn dạng đầu vào mà `plot_curves` yêu cầu. Các tác nhân chệch chính sách (off-policy) báo cáo kết quả theo từng tập (episode) và mỗi hạt giống lại hoàn thành số lượng tập khác nhau; hàm `on_grid` nội suy các bản ghi theo tập đó về chung một lưới bước môi trường thống nhất để có thể xếp chồng và vẽ đồ thị.

<!--en:896c846c-->
Các bản lập trình bằng JAX của tác nhân học tăng cường chọn hành động trên từng trạng thái đơn lẻ và cập nhật trên những batch có độ dài biến thiên từ batch này sang batch kế tiếp. Vì mã biên dịch của XLA được đánh khóa theo cấu trúc mạng, kích thước mảng đầu vào và bộ tối ưu, ba hàm phụ trợ dưới đây giúp giữ số lần biên dịch lại ở mức tối thiểu. `forward_np` chỉ biên dịch đúng một lượt truyền xuôi cho mỗi cấu trúc mạng và đọc trực tiếp tham số hiện hành của mạng ở từng lần gọi, nên các bước cập nhật bộ tối ưu không kích hoạt biên dịch lại. `_pad` và `_bucket` đệm kích thước batch lên lũy thừa của hai gần nhất (tối thiểu 64 hàng) để tái sử dụng cùng một hàm cập nhật đã biên dịch cho nhiều độ dài batch khác nhau; `padded` đệm đồng bộ nhiều mảng thuộc cùng một batch và đính kèm mặt nạ đánh dấu các hàng dữ liệu thật để phép cập nhật loại phần đệm ra khỏi các phép tính trung bình. `shared_adam` giữ duy nhất một thể hiện `optax.adam` cho mỗi mức tốc độ học để các tác nhân cùng tốc độ học dùng chung hàm cập nhật biên dịch, và `plain_sgd` làm điều tương tự cho SGD thuần túy vốn được một số thí nghiệm dùng thay cho Adam.

<!--en:5c6c9a8f-->
## Mạng trích xuất đặc trưng để chấm điểm ảnh

<!--en:614c641d-->
Các chương mô hình sinh đánh giá chất lượng ảnh sinh ra trong không gian đặc trưng của một bộ phân loại CIFAR-10 nhỏ gọn (:numref:`sec_dcgan`). Hàm `load_cifar10_arrays` trả về mảng ảnh huấn luyện và kiểm tra của CIFAR-10 đã co giãn về đoạn $[-1, 1]$ kèm nhãn tương ứng. `FeatureCNN` là mạng phân loại gồm ba khối tích chập – mỗi khối kết hợp chuẩn hóa theo batch, ReLU và gộp cực đại cỡ $2 \times 2$ – nối tiếp bởi gộp trung bình toàn cục và một đầu tuyến tính; phương thức `features` của lớp trả về vector đặc trưng sau gộp, còn đối số `resolution` ấn định kích thước ảnh đầu vào được co giãn về trước tiên (kèm lọc thông thấp khi thu nhỏ ảnh). Hàm `train_feature_cnn` huấn luyện mạng này bằng Adam theo lịch tốc độ học một chu kỳ trên dữ liệu lật ngang ngẫu nhiên và tùy chọn dịch chuyển ngẫu nhiên.

<!--en:65ea0bc6-->
## Tiện ích huấn luyện

<!--en:5cefc575-->
Các hàm phụ trợ đời cũ dưới đây được giữ lại để bảo toàn tính tương thích ngược:

<!--en:6d02b03e-->
Hàm `show_heatmaps` vẽ các ma trận dưới dạng lưới ô màu, mỗi ma trận nằm trong một ô đồ thị con. Đối số đầu vào của hàm có kích thước (số hàng ô con, số cột ô con, chiều cao, chiều rộng). Theo mặc định, toàn bộ các ô con dùng chung một thang màu và một thanh chú giải màu duy nhất; truyền `cbar='each'` sẽ cấp riêng thang màu và thanh màu cho từng ô con, còn `cbar=False` ẩn hẳn thanh màu. Các vạch chia đánh dấu chỉ số nguyên của hàng và cột, có thể gắn nhãn chữ cụ thể (chẳng hạn từng token) thông qua `xticklabels` và `yticklabels`. Hàm này được dùng để hiển thị ma trận nhầm lẫn trong :numref:`sec_softmax_scratch` và trọng số chú ý trong :numref:`chap_attention`.

<!--en:8ef60936-->
## Tiện ích xử lý chuỗi và cơ chế chú ý

<!--en:d129838e-->
### Gradient tầng embedding cho từ vựng nhỏ

<!--en:1ef3045b-->
Gradient của phép tra cứu embedding cộng dồn vector gradient tại mỗi vị trí trong chuỗi vào hàng tương ứng với token ở vị trí đó, và XLA thực hiện các phép cộng dồn này bằng phép toán nguyên tử (atomic). Trong một minibatch văn bản, hàng nghìn vị trí cùng chứa lặp đi lặp lại một vài token xuất hiện dày đặc như byte dấu cách hay chữ cái `e`. Các phép cộng nguyên tử vào chung một hàng buộc phải xếp hàng chờ nhau, khiến trên GPU phép cộng dồn này có thể chậm hơn hàng chục lần so với khi các token phân bố ngẫu nhiên. Đối với các bộ từ vựng tối đa 1024 token, lớp `Embed` tính chính tổng đó thông qua một phép nhân ma trận duy nhất giữa các hàng mã hóa one-hot của token với ma trận gradient. Ở mọi khía cạnh khác, nó hoạt động hệt như `nnx.Embed` và được các mô hình JAX trong sách sử dụng cho bảng tra cứu token của mình.

<!--en:d06b6a5e-->
## Ghi chú về mức độ bao phủ các framework

<!--en:f2d42956-->
Các hàm phụ trợ đời cũ trong mục này (`train_ch6`, `train_seq2seq`, `predict_seq2seq`, `MaskedSoftmaxCELoss`) được giữ lại nhằm đồng bộ với bản lập trình D2L gốc ra đời trước lớp `d2l.Trainer` hợp nhất của ấn bản hiện tại. Chúng không được cung cấp cho JAX. Nếu bạn đang đọc thẻ JAX, các chương tương ứng đều dùng xuyên suốt `d2l.Trainer.fit(model, data)`; phần xử lý theo từng batch tương ứng được lập trình bên trong `Trainer.fit_epoch` cùng các phần mở rộng `@d2l.add_to_class` định nghĩa ngay tại chương đó. Riêng hàm `evaluate_accuracy` có mặt trên đủ cả bốn framework: PyTorch và JAX định nghĩa `evaluate_accuracy(model, batches)` trong :numref:`sec_test_models`, còn hai thẻ MXNet và TensorFlow giữ nguyên hàm `evaluate_accuracy(net, data_iter)` đời cũ ở trên.

<!--en:756f8ff0-->
[Thảo luận](https://d2l.discourse.group/t/36849)

<!--en:7d8a4697-->
Hàm và lớp tiện ích: hệ thống đường ống nội bộ của gói `d2l`<br>**HyperParameters · plot và ProgressBoard · dải bất định · gộp đa hạt giống RL và gom bucket JIT trong JAX · FeatureCNN · Embed dùng custom_vjp**

<!--en:ac41e0bf-->
::: {.slide title="Vì sao thư viện d2l ra đời và cách nó được dựng tự động"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:ec2b78d6-->
- **Không có phép màu ẩn:** Mọi thành phần phụ trợ trong `d2l` (`plot`, `ProgressBoard`, `Trainer`, `FeatureCNN`, `Embed`) đều được định nghĩa tường minh trong một ô mã notebook chạy được có gắn nhãn `#@save`.

<!--en:12f8cbb3-->
- **Trích xuất tự động (`make lib`):** Sinh trực tiếp `d2l/torch.py`, `d2l/jax.py`, `d2l/tensorflow.py` và `d2l/mxnet.py` từ mã nguồn các chương.

<!--en:b8f09b09-->
- **Tiện ích hiện hành so với tương thích cũ:** §{sec_utils} quy tụ các tiện ích vẽ đồ thị, học tăng cường và thị giác cốt lõi cho PyTorch/JAX bên cạnh các vòng lặp MXNet/TF đời cũ (`train_ch6`).

<!--en:5b76091b-->
::: {.slide title="Tự động nội soi hàm khởi tạo: lớp HyperParameters"}

<!--en:c834f204-->
[Cơ chế lớp cơ sở]{.kicker}

<!--en:ba9c4cc4-->
Mọi lớp `d2l.Module`, `d2l.DataModule` và `d2l.Trainer` đều kế thừa từ `d2l.HyperParameters` để các lớp con tự động gắn đối số hàm khởi tạo mà không phải gõ lặp đi lặp lại các dòng `self.x = x`:

<!--en:82a4415a-->
- **Soi khung ngăn xếp (`inspect.currentframe().f_back`):**
  - Đọc từ điển biến cục bộ trong `__init__` của hàm gọi qua `inspect.getargvalues(frame)`.
  - Loại bỏ `'self'`, các tên riêng tư bắt đầu bằng `'_'` và mọi tên liệt kê trong danh sách `ignore`.
  - Lưu từ điển đã lọc sạch vào `self.hparams` đồng thời gắn từng khóa thành thuộc tính đối tượng qua `setattr(self, k, v)`.

<!--en:229da384-->
::: {.slide title="Vẽ đồ thị chuẩn xuất bản: d2l.plot và định dạng trục logarit"}

<!--en:d365bbe0-->
[Nguyên hàm trực quan hóa]{.kicker}

<!--en:e38d1696-->
- **Chuẩn hóa đường cong linh hoạt (`d2l.plot`):** Tự động phát rộng một mảng `X` dùng chung qua nhiều đường `Y`, tự suy ra trục hoành theo chỉ số khi `Y is None` và tự mở rộng 4 kiểu nét vẽ mặc định qua bảng màu `C0`–`C9` khi vẽ từ 5 đường trở lên.

<!--en:8da75a69-->
- **Vạch chia logarit cho miền hẹp (`set_log_ticks`):** Đặt vạch chia chính tại các mốc **$1, 2, 5$ trên mỗi bậc mười** bất cứ khi nào $\text{hi} < 100 \cdot \text{lo}$ để trục logarit miền hẹp không bao giờ bị co lại chỉ còn độc một nhãn số.

<!--en:5a8c1cba-->
::: {.slide title="Đường cong cập nhật trực tiếp: ProgressBoard.show và _plot"}

<!--en:df56dac6-->
[Theo dõi quá trình huấn luyện]{.kicker}

<!--en:f7e294a5-->
- **Trục kép cho mất mát và độ chính xác (`_plot`):** Vẽ các đường mất mát bên trục trái (`ax`) và mọi chuỗi có tên kết thúc bằng `'acc'` trên trục phụ bên phải (`ax.twinx()`) kèm hộp chú giải gộp đặt phía trên.

<!--en:b2003c72-->
- **Đánh dấu chuỗi đơn điểm và cổng chặn lúc dựng sách (`show`):** Vẽ `marker='o'` cho chuỗi chỉ có 1 điểm hoặc chuỗi `val_*`, đồng thời bỏ qua các lượt vẽ trung gian khi `D2L_NB_CAPTURE=1` để bản dựng sách chỉ lưu khung hình hoàn chỉnh cuối cùng.

<!--en:1143ae47-->
::: {.slide title="Quỹ đạo tối ưu hóa 2D và lưới ảnh / bản đồ nhiệt" only="pytorch,jax"}

<!--en:e3a4d4a8-->
[Trực quan hóa không gian]{.kicker}

<!--en:2f14ccf6-->
- **`show_trace_2d(f, results)`:** Tính giá trị `f` trên lưới đường đồng mức $100 \times 100$ tự mở rộng với tỷ lệ khung hình bằng nhau (`set_aspect('equal')`) để vector gradient hiển thị đúng góc vuông với các đường mức.

<!--en:f7f0b5bd-->
- **`show_images` và `show_heatmaps`:** Chuyển đổi tensor qua `d2l.numpy`, khóa các lưới bản đồ nhiệt 4D `(rows, cols, H, W)` vào **chung một thang màu `Normalize(min, max)`** cùng một thanh màu duy nhất (`cbar=True`).

<!--en:c6e3e1d3-->
::: {.slide title="Đồ thị biểu diễn độ bất định thống kê: plot_intervals" only="pytorch"}

<!--en:23d58a44-->
[Thanh sai số và dải tin cậy]{.kicker}

<!--en:77b9e6e4-->
- **Kiểm tra bao hàm và hai chế độ vẽ (`kind`):** Kiểm tra điều kiện $\text{lo} \le \text{mean} \le \text{hi}$; vẽ dải băng bán trong suốt bằng `fill_between` (`kind='band'`) hoặc các thanh sai số dịch ngang không chồng lấp trên thang tuyến tính/logarit (`kind='errorbar'`).

<!--en:c44b361c-->
- **Đường cơ sở và bộ ước lượng phụ:** Hỗ trợ đường ngang nét đứt `reference`, tự xoay nhãn trục hoành phân loại và vẽ đè các dấu `marks` thứ cấp.

<!--en:1b576db0-->
::: {.slide title="Trực quan hóa học tăng cường và tổng hợp đa hạt giống" only="pytorch,jax"}

<!--en:53350ec9-->
[Tiện ích chương RL]{.kicker}

<!--en:f17039da-->
- **Đường ống đa hạt giống (`run_seeds` $\to$ `on_grid` $\to$ `plot_curves`):** Thực thi $K$ lượt chạy gieo hạt giống khác nhau, nội suy các tập có độ dài biến thiên lên chung một lưới bước kèm làm trơn nhân quả, rồi vẽ **trung vị qua các hạt giống** kèm dải **IQR (25–75%)** hoặc **cực tiểu–cực đại**.

<!--en:6dab85d5-->
- **Phân phối và thế giới lưới:** `plot_hist` vẽ chồng biểu đồ tần suất lợi tức còn `show_grid` kết xuất bản đồ nhiệt hàm giá trị $V(s)$ kèm mũi tên hành động tham lam $\pi(s)$.

<!--en:160241a2-->
::: {.slide title="Tránh bão biên dịch lại XLA trong học tăng cường bằng JAX" only="jax"}

<!--en:9626b84e-->
[Kỹ thuật JIT cho JAX]{.kicker}

<!--en:2b0f28ac-->
- **Suy luận NumPy không biên dịch lại (`forward_np`):** Tách `nnx.Module` thành `(graph, tree)` một lần duy nhất rồi đọc trực tiếp các nút lá `get_raw_value()` mới nhất ở mỗi bước.

<!--en:393009bd-->
- **Gom bucket kích thước batch theo lũy thừa của hai (`_bucket`, `padded`):** Đệm số không cho các batch tập có độ dài biến thiên lên các mốc $\{64, 128, 256, 512, 1024\}$ kèm mảng nhị phân `mask` kiểu float32, nhờ vậy **tối đa 5 kernel XLA** phục vụ trọn mọi độ dài batch từ $1\dots 1{,}024$.

<!--en:0280ddcc-->
::: {.slide title="FeatureCNN: chấm điểm cảm nhận ảnh trên CIFAR-10" only="pytorch,jax"}

<!--en:c4160b29-->
[Đánh giá mô hình sinh]{.kicker}

<!--en:870baa3f-->
- **Tập dữ liệu GPU có kiểm chứng (`load_cifar10_arrays`):** Đối chiếu mã kiểm tra SHA-1, co giãn điểm ảnh về $[-1, 1]$ và đặt thẳng CIFAR-10 lên GPU theo đúng bố cục trục ảnh gốc của từng framework.

<!--en:331fb100-->
- **Đặc trưng cảm nhận 128-D (`FeatureCNN`):** Đổi kích thước đầu vào về $32 \times 32$ qua 3 khối Conv-BN-ReLU-MaxPool ($[32, 64, 128]$) và huấn luyện trong 15 epoch bằng Adam một chu kỳ với luồng PRNG cục bộ cô lập.

<!--en:f3935fd8-->
::: {.slide title="Tùy biến VJP cho gradient embedding trên từ vựng nhỏ" only="jax"}

<!--en:7b6efe39-->
[Khắc phục tranh chấp kernel GPU]{.kicker}

<!--en:2b8f960b-->
- **Nút thắt cộng rải nguyên tử:** Trong mô hình cấp byte/ký tự ($V \le 1{,}024$), hàng nghìn token `' '` hoặc `'e'` cùng tranh chấp nguyên tử trên một hàng embedding duy nhất lúc gọi `backward()`, làm chậm tính gradient tới $10\text{--}50\times$.

<!--en:02a0f8cf-->
- **VJP tùy biến bằng GEMM one-hot (`d2l.Embed`):** Khi $V \le 1{,}024$, thay phép cộng rải nguyên tử bằng phép co rút ma trận dày đặc song song trên Tensor Core (`einsum`), và tự chuyển về `nnx.Embed` chuẩn khi $V > 1{,}024$.

<!--en:243bd110-->
::: {.slide title="Lưu đệm dữ liệu, che mặt nạ chuỗi và tương thích ngược"}

<!--en:d4ed1d1e-->
[Vào/ra và độ phủ framework]{.kicker}

<!--en:bd9e0394-->
- **Bộ đệm tập dữ liệu nguyên tử có kiểm tra SHA-1 (`download_extract`):** Tải luồng dữ liệu vào `tempfile.mkstemp`, kiểm chứng SHA-1 theo từng khúc 1 MB đối chiếu với `DATA_HUB`, hoán đổi nguyên tử qua `os.replace` rồi ghi tệp đánh dấu `.extracted`.

<!--en:9a0bc8f2-->
- **Che mặt nạ và vòng lặp tương thích cũ:** `sequence_mask` và `MaskedSoftmaxCELoss` triệt tiêu đóng góp của các token đệm, trong khi nhóm hàm cũ (`train_ch6`, `train_seq2seq`) duy trì tương thích cho các thẻ MXNet/TF trước đây.

<!--en:5e0c30b8-->
::: {.slide title="Kiểm tra khái niệm: cơ chế nội bộ các tiện ích d2l" only="jax"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:c15f1f46-->
Hãy kiểm tra mức độ hiểu rõ các thủ thuật hệ thống và số học bên trong `d2l`:

<!--en:0c2f1323-->
1. Trong `d2l.ProgressBoard.show()`, vì sao phương thức phải kiểm tra `os.environ.get('D2L_NB_CAPTURE') == '1'` và bỏ qua kết xuất hình mỗi khi `final=False`?

<!--en:7a4580ad-->
2. Trong học tăng cường bằng JAX, một tác nhân gọi `d2l.padded(states, actions, rewards)` trên ba batch tập liên tiếp có độ dài $n = 19$, $n = 47$ và $n = 58$. Có bao nhiêu kích thước mảng sau đệm phân biệt được tạo ra, và vì sao bắt buộc phải truyền `mask` trả về vào hàm mất mát?

<!--en:d0f6a0a6-->
3. Vì sao `d2l.Embed` chuyển từ phép nhân ma trận one-hot quay về `nnx.Embed` cộng rải chuẩn ngay khi kích thước từ vựng vượt quá $1{,}024$?

<!--en:034be31e-->
::: {.slide title="Kiểm tra khái niệm: cơ chế nội bộ các tiện ích d2l (tiếp)" only="jax"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:80b52324-->
1. Khi chạy tương tác trong notebook, `show(final=False)` cập nhật hình SVG trực tiếp sau mỗi vài minibatch. Còn trong quá trình dựng sách tự động (`D2L_NB_CAPTURE=1`), bỏ qua các bước vẽ lại trung gian giúp tránh gọi matplotlib hàng trăm lần mỗi epoch và đảm bảo kết quả lưu trong notebook chỉ giữ đúng **một hình hoàn chỉnh cuối cùng cho mỗi bảng**.

<!--en:b4e1bc19-->
2. **Chỉ 1 kích thước duy nhất (`size = 64`).** Vì `_bucket(n) = 1 << max(6, (n - 1).bit_length())` làm tròn mọi $n \in [1, 64]$ lên $64$, XLA chỉ phải biên dịch bước cập nhật **đúng một lần**. Mặt nạ nhị phân `mask` (bằng 1 cho các hàng thật $0 \dots n-1$, bằng 0 cho các hàng đệm $n \dots 63$) đảm bảo các hàng giả đệm giá trị 0 không làm sai lệch trung bình batch hay mất mát TD.

<!--en:3fc327ed-->
3. Cấp phát tường minh tensor one-hot $\mathbf{O}$ kích thước `(B, T, V)` tiêu tốn bộ nhớ $O(BTV)$ và chi phí tính toán $O(BTVd)$ FLOP: rất rẻ ở $V = 256\text{--}1024$ (nơi tranh chấp nguyên tử xảy ra gay gắt nhất), nhưng trở nên đắt đỏ không chịu nổi ở $V = 32{,}000\text{--}128{,}000$ (nơi tần suất xuất hiện các token cũng phân tán đều hơn qua nhiều hàng).

<!--en:6d3f6571-->
::: {.slide title="Kiểm tra khái niệm: cơ chế nội bộ các tiện ích d2l" except="jax"}

<!--en:929b7671-3-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:c15f1f46-2-->
Hãy kiểm tra mức độ hiểu rõ các thủ thuật hệ thống và số học bên trong `d2l`:

<!--en:ea8bb0fd-->
Trong `d2l.ProgressBoard.show()`, vì sao phương thức phải kiểm tra `os.environ.get('D2L_NB_CAPTURE') == '1'` và bỏ qua kết xuất hình mỗi khi `final=False`?

<!--en:b09bdd3e-->
**Đáp án:** Khi chạy tương tác trong notebook, `show(final=False)` cập nhật hình SVG trực tiếp sau mỗi vài minibatch. Còn trong quá trình dựng sách tự động (`D2L_NB_CAPTURE=1`), bỏ qua các bước vẽ lại trung gian giúp tránh gọi matplotlib hàng trăm lần mỗi epoch và đảm bảo kết quả lưu trong notebook chỉ giữ đúng **một hình hoàn chỉnh cuối cùng cho mỗi bảng**.

<!--en:9bf3fd5a-->
::: {.slide title="Tóm tắt: các tiện ích cốt lõi trong §{num:sec_utils}"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:14d9315f-->
| Nhóm chức năng | Các ký hiệu chính (`d2l.*`) | Cơ chế kỹ thuật cốt lõi |

<!--en:292e2397-->
| **Nội soi đối số** | `HyperParameters.save_hyperparameters` | Soi khung ngăn xếp hàm gọi `f_back` để tự gắn đối số `__init__` vào `self.hparams` |

<!--en:e830811c-->
| **Vẽ đồ thị và trục** | `plot`, `set_axes`, `set_log_ticks`, `ProgressBoard` | Xuất SVG, vạch chia logarit miền hẹp $1,2,5$, bố cục trục kép mất mát/độ chính xác, cổng chặn khung hình lúc dựng |

<!--en:e3cb32ee-->
| **Không gian và khoảng tin cậy** | `show_trace_2d`, `show_images`, `show_heatmaps`, `plot_intervals` | Chuẩn hóa chung thang màu bản đồ nhiệt, lưới đồng mức thích nghi, thanh sai số và dải băng tuyến tính/logarit |

<!--en:7c6a2c5d-->
| **RL và JIT trong JAX** | `run_seeds`, `on_grid`, `plot_curves`, `show_grid`, `forward_np`, `padded` | Dải trung vị/IQR đa hạt giống, mũi tên chính sách thế giới lưới, gom bucket batch lũy thừa hai để tái sử dụng XLA |

<!--en:c6bbed7a-->
| **Thị giác và xử lý ngôn ngữ** | `FeatureCNN`, `Embed`, `sequence_mask`, `download_extract` | Đặc trưng cảm nhận CIFAR-10, truyền ngược embedding one-hot qua `@jax.custom_vjp`, lưu đệm nguyên tử kiểm tra SHA-1 |
