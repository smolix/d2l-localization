<!--en:b7e57356-->
# Dữ liệu phân loại ảnh

<!--en:58c1a818-->
Để huấn luyện và kiểm nghiệm hồi quy softmax, chúng ta cần một bộ dữ liệu chuẩn cho bài toán phân loại ảnh đủ phong phú để phân biệt mô hình yếu với mô hình mạnh, nhưng vẫn đủ gọn để huấn luyện trong vài giây ngay trong một notebook tương tác. Bộ chữ số viết tay kinh điển [MNIST](https://en.wikipedia.org/wiki/MNIST_database) :cite:`LeCun.Bottou.Bengio.ea.1998` ($70{,}000$ ảnh đa cấp xám kích thước $28 \times 28$ thuộc 10 lớp chữ số) từng là thước đo mang tính cột mốc vào những năm 1990, nhưng ngày nay ngay cả các mô hình tầm thường cũng vượt mức độ chính xác $97\%$ và mạng tích chập vượt $99\%$, hầu như không còn dư địa để thấy rõ tác dụng của các cải tiến kiến trúc. Ở thái cực ngược lại, ImageNet :cite:`Deng.Dong.Socher.ea.2009` ($1.2$ triệu ảnh màu thuộc $1{,}000$ hạng mục) đòi hỏi hàng giờ tính toán trên GPU cho mỗi lần chạy.

<!--en:8e26b233-->
*Fashion-MNIST* :cite:`Xiao.Rasul.Vollgraf.2017` đạt đúng điểm cân bằng hợp lý: bộ dữ liệu này giữ nguyên quy mô của MNIST ($60{,}000$ ảnh huấn luyện và $10{,}000$ ảnh kiểm tra đa cấp xám có kích thước $28 \times 28$ trên $10$ lớp cân bằng) nhưng thay các chữ số bằng các mặt hàng trang phục (áo phông, quần dài, áo len chui đầu, váy liền, áo khoác, xăng-đan, áo sơ mi, giày thể thao, túi xách và bốt cổ thấp). Trên Fashion-MNIST, hồi quy softmax tuyến tính đạt độ chính xác khoảng $83\%$, trong khi các mạng tích chập vượt mốc $90\%$. Trong mục này, ta xây dựng lớp `FashionMNIST(d2l.DataModule)` để cấp dữ liệu cho các bộ phân loại ảnh xuyên suốt nhiều chương tiếp theo.

<!--en:b17ecc77-->
## Nạp tập dữ liệu

<!--en:176884aa-->
Fashion-MNIST chứa $6{,}000$ ảnh huấn luyện và $1{,}000$ ảnh kiểm tra cho mỗi hạng mục trong $10$ hạng mục trang phục (tổng cộng $60{,}000$ và $10{,}000$ ảnh), được lưu dưới dạng số nguyên không dấu 8 bit trong đoạn $[0, 255]$ ($0$ là nền tối). Tuân theo thiết kế hướng đối tượng của chúng ta (:numref:`sec_oo-design`), `FashionMNIST` kế thừa `d2l.DataModule`, nhận `batch_size` cùng một bộ `resize` không gian tùy chọn (mặc định là $(28, 28)$):

<!--en:87d23308-->
`torchvision.datasets.FashionMNIST` tải tập dữ liệu về và giữ toàn bộ ảnh của một tập chia trong một tensor `uint8` duy nhất. Bộ nạp dữ liệu mà ta định nghĩa bên dưới đọc tensor này và chuyển đổi nguyên từng minibatch mỗi lần. Luồng xử lý `transforms.Compose` thay đổi kích thước của một ảnh và co giãn cường độ điểm ảnh sang tensor float32 trong đoạn $[0, 1]$. Luồng này được áp dụng bất cứ khi nào ta truy cập chỉ số trực tiếp trên tập dữ liệu như `data.train[i]`, hoặc truyền `data.train` vào một bộ nạp tự định nghĩa.

<!--en:ec960caa-->
Vì tiện ích Fashion-MNIST tích hợp sẵn của Gluon sử dụng cách chia tập huấn luyện/kiểm tra không chuẩn, `FashionMNIST.read` tải và phân tích cú pháp trực tiếp các tệp byte IDX nén gzip chính thức (bỏ qua phần đầu tệp ảnh 16 byte và phần đầu tệp nhãn 8 byte), còn `to_dataset` co giãn giá trị điểm ảnh sang float32 trong đoạn $[0, 1]$.

<!--en:39dafe97-->
`tf.keras.datasets.fashion_mnist.load_data()` trả về các tập huấn luyện và kiểm tra chính thức dưới dạng các mảng NumPy `(images, labels)`.

<!--en:34e29cd6-->
Ta hãy khởi tạo tập dữ liệu và kiểm tra kích thước của từng tập chia.

<!--en:6bf891a9-->
Vì Fashion-MNIST chỉ đi kèm hai tập chia, chúng ta dùng tập kiểm tra gồm $10{,}000$ ảnh làm tập kiểm định trong quá trình huấn luyện (ta sẽ phân tích hệ quả thống kê của việc đánh giá lặp lại nhiều lần trên tập kiểm tra trong :numref:`chap_classification_generalization`). Ta cũng gắn thêm phương thức `text_labels` để ánh xạ các chỉ số lớp nguyên $0, \ldots, 9$ sang tên trang phục dễ đọc:

<!--en:c7bbce38-->
## Đọc minibatch

<!--en:246f68c9-->
Trong các framework học sâu, mỗi ảnh trong một minibatch cỡ $n$ với $c$ kênh ($c = 1$ cho ảnh đa cấp xám, $c = 3$ cho ảnh màu RGB), chiều cao $h$ và chiều rộng $w$ được lưu theo bố cục *kênh trước* $(n, c, h, w)$ hoặc bố cục *kênh sau* $(n, h, w, c)$, tùy thuộc vào từng framework.

<!--en:78e754d8-->
MXNet lưu ảnh theo bố cục kênh trước $(n, c, h, w)$.

<!--en:81fbd3bc-->
PyTorch lưu ảnh theo bố cục kênh trước $(n, c, h, w)$.

<!--en:2becfc30-->
TensorFlow lưu ảnh theo bố cục kênh sau $(n, h, w, c)$.

<!--en:3977e682-->
JAX lưu ảnh theo bố cục kênh sau $(n, h, w, c)$. Ta bọc `tf.data.Dataset` trong một lớp trợ giúp gọn nhẹ `TensorFlowDataLoader` cung cấp `.as_numpy_iterator()` và `__len__` để mỗi epoch sinh trực tiếp các minibatch NumPy:

<!--en:8b8388c8-->
Bây giờ ta gắn `get_dataloader(self, train)` vào `FashionMNIST`, bọc bộ nạp dữ liệu gốc của framework sao cho tập huấn luyện được xáo trộn lại ở mỗi epoch và giữ lại minibatch cuối cùng chưa đầy ($60{,}000 = 937 \times 64 + 32$) để mọi ảnh đều được duyệt qua đúng một lần trong mỗi epoch:

<!--en:14da29fe-->
Hàm trợ giúp `batchify` thay đổi kích thước từng minibatch ngay khi bộ nạp đọc dữ liệu.

<!--en:c7d69d37-->
Hàm trợ giúp `batchify` co giãn từng minibatch sang kiểu float32 trong đoạn $[0, 1]$ và thay đổi kích thước ngay khi bộ nạp đọc dữ liệu. Thực hiện một phép toán trên toàn bộ minibatch tốn ít chi phí hơn nhiều so với thực hiện riêng lẻ trên từng ảnh, đó là lý do bộ nạp không đi qua phép biến đổi theo từng ảnh.

<!--en:bf3b82c3-->
Ta hãy lấy một minibatch `(X, y)` từ `train_dataloader()` và kiểm tra cả bố cục của một ảnh đơn lẻ lẫn kích thước và kiểu dữ liệu của toàn bộ tensor minibatch:

<!--en:e7d36e8d-->
Xếp chồng các mẫu thành một minibatch sẽ chèn thêm một trục batch vào đầu tensor ảnh, trong khi các nhãn được trả về dưới dạng một vector một chiều với mỗi phần tử tương ứng một ảnh.

<!--en:c4629ba6-->
Với dung lượng $64 \times 28 \times 28 \times 4 \approx 200\textrm{ KB}$ cho mỗi minibatch (và $\sim 190\textrm{ MB}$ cho toàn bộ $60{,}000$ ảnh huấn luyện kiểu float32), toàn bộ tập dữ liệu nằm gọn trong RAM. Tuy vậy, việc đo tốc độ riêng bộ nạp dữ liệu – đo thời gian duyệt hết một lượt `train_dataloader()` khi chưa gắn mô hình – vẫn là một thói quen thiết yếu, bởi không một epoch huấn luyện nào có thể chạy nhanh hơn luồng cấp dữ liệu của nó.

<!--en:2683844a-->
## Kiểm tra trực quan ảnh

<!--en:60b66265-->
Hãy luôn kiểm tra bằng mắt thường một mẫu các ảnh kèm nhãn trước khi huấn luyện bất kỳ mô hình nào: nhãn bị lệch, cường độ sáng bị đảo ngược hoặc phép đổi kích thước làm xáo trộn điểm ảnh sẽ phá hỏng quá trình huấn luyện mà không hề báo lỗi thực thi. Ta gắn phương thức `visualize` vào `FashionMNIST` để loại bỏ trục kênh có độ dài đơn vị và vẽ một lưới ảnh đa cấp xám kèm tiêu đề là nhãn văn bản tương ứng:

<!--en:a6c48d84-->
Ta hãy hiển thị ba ảnh kiểm định đầu tiên của mỗi lớp, mỗi hạng mục một cột, tận dụng tính chất bộ nạp kiểm định luôn trả ảnh về theo thứ tự tất định:

<!--en:1dc92377-->
Chỉ cần lướt nhìn nhanh cũng đủ thấy trước thách thức mà bộ phân loại tuyến tính phải đối mặt: quần dài và túi xách có hình dáng đường bao không thể nhầm lẫn, xăng-đan/giày thể thao/bốt cổ thấp tạo thành một cụm giày dép riêng biệt, còn bốn loại áo thân trên (áo phông, áo len chui đầu, áo khoác và áo sơ mi) có đường bao thân áo hình hộp gần như giống hệt nhau, chỉ khác ở những chi tiết nhỏ nơi cổ áo, tay áo và hàng cúc mà độ phân giải $28 \times 28$ khó lòng phân giải rõ.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:4ff99acb-->
Fashion-MNIST cung cấp $60{,}000$ ảnh huấn luyện và $10{,}000$ ảnh kiểm tra đa cấp xám kích thước $28 \times 28$ trên $10$ hạng mục trang phục cân bằng, đủ phong phú để phân tách mô hình tuyến tính ($\sim 83\%$) với mạng tích chập ($>90\%$) nhưng vẫn đủ nhỏ để huấn luyện trong vài giây. Luồng xử lý `FashionMNIST(d2l.DataModule)` của chúng ta co giãn điểm ảnh thô kiểu `uint8` sang `float32` trong đoạn $[0, 1]$, hỗ trợ thay đổi kích thước không gian tùy chọn, đồng thời cung cấp các minibatch đã xáo trộn lại kèm nhãn số nguyên theo đúng bố cục kênh gốc của từng framework. Đo hiệu năng bộ nạp độc lập giúp xác lập cận dưới cho thời gian chạy mỗi epoch, còn quan sát lưới ảnh có nhãn giúp phát hiện sớm các lỗi lệch kích thước hoặc lệch nhãn âm thầm trước khi bắt đầu huấn luyện.

<!--en:2294243a-->
## Bài tập

<!--en:1e747f1f-->
1. [code] **Trung bình lớp.** Hãy tính ảnh trung bình của từng lớp trên tập huấn luyện và hiển thị mười ảnh trung bình đó dưới dạng một lưới ảnh.
    1. Hãy tính khoảng cách Euclid giữa mọi cặp trung bình lớp và trình bày các khoảng cách này thành một bảng kích thước $10 \times 10$. Những cặp nào gần nhau nhất và lớp nào nằm xa tất cả các lớp còn lại nhất?
    1. Từ bảng trên, hãy dự đoán xem bộ phân loại tuyến tính sẽ nhầm lẫn những lớp nào thường xuyên nhất và hầu như không bao giờ nhầm lẫn những lớp nào. Hãy giữ lại dự đoán của bạn; :numref:`sec_softmax_scratch` sẽ tính ra câu trả lời.
    1. Hãy nêu tên một cặp lớp mà con người phân biệt dễ dàng dù ảnh trung bình của chúng rất gần nhau, và chỉ ra những điểm ảnh nào mang sự khác biệt đó.

<!--en:b30b2618-->
2. [code] **Thông lượng bộ nạp.** Thời gian duyệt một lượt qua tập huấn luyện phụ thuộc vào kích thước minibatch và mức độ song song hóa của luồng dữ liệu.
    1. Hãy đo thời gian một lượt duyệt đầy đủ của `train_dataloader` cho `FashionMNIST` được khởi tạo với `batch_size` lần lượt bằng 1, 16, 64, 256 và 1024, rồi vẽ đồ thị thông lượng tính theo số ảnh mỗi giây theo `batch_size`. Hãy giải thích hình dạng đường cong dựa trên chi phí điều phối mỗi batch và khối lượng xử lý trên từng ảnh.
    1. Luồng `tf.data` trong `get_dataloader` không dùng thuộc tính `num_workers` của `DataModule`; mức độ song song của nó được thiết lập theo từng chặng. Hãy đo thời gian một lượt duyệt như mã gốc, sau đó đo lại khi thêm `num_parallel_calls=tf.data.AUTOTUNE` vào lời gọi `map` cùng `.prefetch(tf.data.AUTOTUNE)` ở cuối. Hãy nêu điều kiện mà tại đó việc tăng mức độ song song không còn mang lại lợi ích.

<!--en:b30b2618-2-->
2. [code] **Thông lượng bộ nạp.** Thời gian duyệt một lượt qua tập huấn luyện phụ thuộc vào kích thước minibatch và mức độ song song hóa của luồng dữ liệu.
    1. Hãy đo thời gian một lượt duyệt đầy đủ của `train_dataloader` cho `FashionMNIST` được khởi tạo với `batch_size` lần lượt bằng 1, 16, 64, 256 và 1024, rồi vẽ đồ thị thông lượng tính theo số ảnh mỗi giây theo `batch_size`. Hãy giải thích hình dạng đường cong dựa trên chi phí điều phối mỗi batch và khối lượng xử lý trên từng ảnh.
    1. Luồng `tf.data` trong `get_dataloader` không dùng thuộc tính `num_workers` của `DataModule`; mức độ song song của nó được thiết lập theo từng chặng. Hãy đo thời gian một lượt duyệt như mã gốc, sau đó đo lại khi thêm `num_parallel_calls=tf.data.AUTOTUNE` vào lời gọi `map` cùng `.prefetch(tf.data.AUTOTUNE)` ở cuối. Hãy nêu điều kiện mà tại đó việc tăng mức độ song song không còn mang lại lợi ích.

<!--en:2c202c24-->
2. [code] **Thông lượng bộ nạp.** Thời gian duyệt một lượt qua tập huấn luyện phụ thuộc vào kích thước minibatch và kích thước ảnh mà bộ nạp trả về.
    1. Hãy đo thời gian một lượt duyệt đầy đủ của `train_dataloader` cho `FashionMNIST` được khởi tạo với `batch_size` lần lượt bằng 1, 16, 64, 256 và 1024, rồi vẽ đồ thị thông lượng tính theo số ảnh mỗi giây theo `batch_size`. Hãy giải thích hình dạng đường cong dựa trên chi phí điều phối mỗi batch và khối lượng xử lý trên từng ảnh.
    1. Hàm `batchify` thay đổi kích thước từng minibatch khi bộ nạp đọc dữ liệu. Hãy đo thời gian một lượt duyệt của `train_dataloader` cho `FashionMNIST(resize=(s, s))` với $s$ lần lượt bằng 28, 56, 112 và 224, rồi vẽ đồ thị thời gian theo số điểm ảnh mỗi ảnh. Phần thời gian nào tăng theo số điểm ảnh và phần nào không tăng?

<!--en:834d5fa5-->
3. [code] **Lấy mẫu lên và mô hình tuyến tính.** ● Hãy xem phép thay đổi kích thước từ $28 \times 28$ lên $32 \times 32$ như một ánh xạ tuyến tính $\mathbf{x}' = \mathbf{A}\mathbf{x}$ từ 784 điểm ảnh gốc sang 1024 điểm ảnh sau khi đổi cỡ, trong đó các cột của $\mathbf{A} \in \mathbb{R}^{1024 \times 784}$ độc lập tuyến tính.
    1. Hãy chứng minh rằng hồi quy softmax trên $\mathbf{x}'$ biểu diễn được chính xác tập các bộ phân loại mà hồi quy softmax trên $\mathbf{x}$ biểu diễn được.
    1. Sau khi học xong :numref:`sec_softmax_scratch`, hãy huấn luyện `SoftmaxRegressionScratch` trên dữ liệu từ `FashionMNIST()` và từ `FashionMNIST(resize=(32, 32))`, với `num_inputs` đặt bằng số điểm ảnh trên mỗi ảnh. Hãy so sánh độ chính xác kiểm định và giải thích mọi sự khác biệt dựa trên kết quả ở ý trước.

<!--en:303e9696-->
[Thảo luận](https://d2l.discourse.group/t/48)

<!--en:8ea5b6a1-->
[Thảo luận](https://d2l.discourse.group/t/49)

<!--en:e3e1e385-->
[Thảo luận](https://d2l.discourse.group/t/224)

<!--en:2445e033-->
[Thảo luận](https://d2l.discourse.group/t/17980)

<!--en:654df33f-->
Tập dữ liệu phân loại ảnh: Fashion-MNIST và luồng dữ liệu<br>**bộ dữ liệu chuẩn Fashion-MNIST · API `DataModule` · bố cục tensor · bộ nạp minibatch · thông lượng luồng dữ liệu · gỡ lỗi trực quan**

<!--en:242af7f7-->
::: {.slide title="Vì sao Fashion-MNIST là bộ dữ liệu chuẩn thị giác xuyên suốt"}

<!--en:fb220909-->
[Lựa chọn bộ dữ liệu chuẩn]{.kicker}

<!--en:6bcee1fe-->
Một bộ dữ liệu chuẩn phục vụ phát triển hiệu quả phải phân tách được mô hình yếu với kiến trúc mạnh, đồng thời nằm gọn trong bộ nhớ và huấn luyện xong trong vài giây:

<!--en:a5a1209d-->
- **MNIST (1998) quá dễ:** Mô hình tuyến tính đạt $\approx 92\%$ và các mạng CNN nhỏ vượt $99\%$, hầu như không còn dư địa để kiểm nghiệm ý tưởng mới.

<!--en:5ee54d1d-->
- **ImageNet-1K (ILSVRC-2012) quá nặng:** $1.2\text{M}$ ảnh màu thuộc $1{,}000$ lớp đòi hỏi hàng giờ tính toán đa GPU cho mỗi thử nghiệm.

<!--en:95042594-->
- **Fashion-MNIST (2017) đạt điểm cân bằng lý tưởng:** Giữ nguyên quy mô $70{,}000$ ảnh ($28\times 28$) thay thế trực tiếp cho MNIST, nơi softmax tuyến tính đạt $\sim 83\%$ còn CNN vượt $90\%$.

<!--en:1f31cb57-->
::: {.slide title="Mười hạng mục trang phục cân bằng"}

<!--en:bf1f79d1-->
[Phân loại các lớp]{.kicker}

<!--en:4365e2e5-->
Fashion-MNIST chứa $6{,}000$ ảnh huấn luyện và $1{,}000$ ảnh kiểm tra cho mỗi lớp trong $q = 10$ hạng mục trang phục (chỉ số tính từ $0$ là $0, \ldots, 9$):

<!--en:28263c77-->
- **Các cụm hình dáng đường bao:** $4$ mẫu áo thân trên dáng hộp (`0, 2, 4, 6`), $3$ mẫu giày dép (`5, 7, 9`) và $3$ hình dáng tách biệt (`1` quần dài, `3` váy liền, `8` túi xách).

<!--en:eebb18ff-->
::: {.slide title="Đóng gói Fashion-MNIST trong một DataModule"}

<!--en:ab1af787-->
[Luồng dữ liệu hướng đối tượng]{.kicker}

<!--en:c905e05f-->
`FashionMNIST` kế thừa `d2l.DataModule`; tham số `resize=(h, w)` thay đổi độ phân giải mà không cần viết lại mã huấn luyện:

<!--en:daa6aa4a-->
::: {.slide title="Co giãn giá trị điểm ảnh trong mô-đun dữ liệu"}

<!--en:ab1af787-2-->
[Luồng dữ liệu hướng đối tượng]{.kicker}

<!--en:5e2e9ef9-->
- **Chuẩn hóa trước khi vào mô hình:** Điểm ảnh 8 bit thô (`uint8` trong $[0, 255]$, nền tối $= 0$) được co giãn sang `float32` trong $[0, 1]$ trước khi minibatch rời khỏi bộ nạp.

<!--en:a3dc4c9b-->
- **Một nơi duy nhất để thay đổi:** Vì bước co giãn nằm trong `DataModule`, mọi mô hình nạp Fashion-MNIST đều nhận cùng đầu vào trên đoạn $[0, 1]$.

<!--en:5d22d1a4-->
::: {.slide title="Kiểm chứng tập huấn luyện và tập kiểm định chính thức"}

<!--en:7b706305-->
[Các tập chia dữ liệu và cạm bẫy]{.kicker}

<!--en:b7b0ad97-->
Khởi tạo `FashionMNIST()` sẽ nạp tập huấn luyện chính thức gồm $60{,}000$ ảnh và tập đánh giá gồm $10{,}000$ ảnh vào bộ nhớ:

<!--en:aa5474af-->
- **Dung lượng bộ nhớ gọn nhẹ:** Với $784$ điểm ảnh/ảnh, $60{,}000$ ảnh huấn luyện chỉ chiếm $\approx 47\text{ MB}$ ở dạng `uint8` hoặc $\approx 188\text{ MB}$ ở dạng `float32`.

<!--en:d75004c7-->
- **Lưu ý về tái sử dụng tập kiểm tra:** Vì Fashion-MNIST chỉ phát hành hai tập chia, `data.val` dùng chính tập kiểm tra $10\text{k}$ ảnh (§{chap_classification_generalization} sẽ định lượng độ lệch tăng ảo do tái sử dụng).

<!--en:0c406a0a-->
::: {.slide title="Vì sao MXNet đọc trực tiếp các tệp byte IDX thô" only="mxnet"}

<!--en:2e837f54-->
[Tính tái lập giữa các framework]{.kicker}

<!--en:8ca07960-->
Vì sao MXNet phân tích trực tiếp các tệp `*-ubyte.gz` chính thức thay vì gọi `gluon.data.vision.FashionMNIST`?

<!--en:2b5cce62-->
- **Cách chia không chuẩn trong tiện ích của Gluon:** Tiện ích tích hợp sẵn của Gluon lấy khoảng $80\%$ trong số $10{,}000$ ảnh "kiểm tra" từ chính tập **huấn luyện** đã công bố.

<!--en:392e5ab8-->
- **Khả năng so sánh xuyên framework:** Phân tích trực tiếp các tệp nhị phân IDX chính thức (bỏ qua phần đầu ảnh $16$ byte và phần đầu nhãn $8$ byte) đảm bảo hai tập chia $60\text{k} + 10\text{k}$ đồng nhất trên mọi framework.

<!--en:75dae6bc-->
::: {.slide title="Xây dựng bộ nạp minibatch"}

<!--en:072b7a25-->
[Xáo trộn và gom batch]{.kicker}

<!--en:03c4cfa2-->
Phương thức `get_dataloader(train)` bọc tập dữ liệu thành một bộ nạp minibatch khả lặp:

<!--en:4e70ebd1-->
::: {.slide title="Xáo trộn lại mỗi epoch và batch cuối chưa đầy"}

<!--en:072b7a25-2-->
[Xáo trộn và gom batch]{.kicker}

<!--en:b613bdf8-->
- **Xáo trộn lại mỗi epoch (`shuffle=train`):** Quá trình huấn luyện xáo trộn lại toàn bộ $60{,}000$ chỉ số ở mỗi epoch; quá trình kiểm định duyệt theo thứ tự tất định.

<!--en:c61d2324-->
- **Giữ lại minibatch cuối ngắn hơn:** Với `batch_size=64`, phép chia $60{,}000 = 937 \times 64 + 32$ sinh ra $938$ batch mỗi epoch mà không bỏ sót mẫu nào.

<!--en:3ab9e463-->
::: {.slide title="Bố cục một ảnh: kênh trước so với kênh sau" only="pytorch,mxnet"}

<!--en:89169841-->
[Quy ước tensor của framework]{.kicker}

<!--en:c59b6981-->
Một ảnh đa cấp xám đơn lẻ ($c = 1$, $h = 28$, $w = 28$) được lưu dưới dạng tensor 3D mà vị trí trục kênh phụ thuộc vào từng framework:

<!--en:2017e56d-->
- **Kênh trước $(c, h, w) = (1, 28, 28)$:** Framework này đặt trục kênh lên đầu (`NCHW` đối với một minibatch).

<!--en:5f8d4a20-->
- **Quy ước còn lại:** Bố cục kênh sau $(h, w, c)$ (`NHWC`) lưu các kênh của từng điểm ảnh cạnh nhau; cả hai đều trải phẳng thành cùng $784$ đặc trưng.

<!--en:79ff072e-->
::: {.slide title="Bố cục một ảnh: kênh trước so với kênh sau" only="tensorflow,jax"}

<!--en:89169841-2-->
[Quy ước tensor của framework]{.kicker}

<!--en:c59b6981-2-->
Một ảnh đa cấp xám đơn lẻ ($c = 1$, $h = 28$, $w = 28$) được lưu dưới dạng tensor 3D mà vị trí trục kênh phụ thuộc vào từng framework:

<!--en:5297f67f-->
- **Kênh sau $(h, w, c) = (28, 28, 1)$:** Framework này đặt trục kênh ở cuối (`NHWC` đối với một minibatch).

<!--en:ee88cca1-->
- **Quy ước còn lại:** Bố cục kênh trước $(c, h, w)$ (`NCHW`) lưu mỗi kênh thành một mặt phẳng liên tiếp; cả hai đều trải phẳng thành cùng $784$ đặc trưng.

<!--en:45502e6e-->
::: {.slide title="Kiểm tra một minibatch đầy đủ gồm ảnh và nhãn"}

<!--en:250b91a1-->
[Tensor ảnh 4D và vector nhãn 1D]{.kicker}

<!--en:dfc87e63-->
Xếp chồng $n = 64$ ảnh sẽ chèn thêm một trục batch lên đầu `X` và ghép cặp với một vector số nguyên 1D `y`:

<!--en:ec5ae56b-->
- **Dung lượng minibatch:** $64 \times 1 \times 28 \times 28 \times 4\text{ B} \approx 200\text{ KB}$ ($\approx 803\text{ KB}$ khi $n = 256$).

<!--en:76a108cb-->
- **Trải phẳng cho mô hình tuyến tính:** Đổi kích thước `X` về `(-1, 784)` cho ra $\mathbf{X} \in \mathbb{R}^{n \times 784}$ ở cả hai bố cục `NCHW` và `NHWC`.

<!--en:6778a1a6-->
::: {.slide title="Đo chuẩn thông lượng bộ nạp một cách độc lập"}

<!--en:be6df23a-->
[Phân tích điểm nghẽn hệ thống]{.kicker}

<!--en:0e92e41a-->
Trước khi gắn bất kỳ mạng nơ-ron nào, hãy luôn đo thời gian duyệt trọn một lượt qua `train_dataloader()` một mình:

<!--en:88677add-->
- **Cận dưới cứng cho thời gian mỗi epoch:** Vì việc nạp dữ liệu và thực thi mô hình tạo thành luồng nhà sản xuất–người tiêu dùng, không epoch huấn luyện nào có thể chạy nhanh hơn bản thân bộ nạp dữ liệu.

<!--en:531fcaa9-->
::: {.slide title="Chẩn đoán điểm nghẽn trong luồng dữ liệu"}

<!--en:4449fc1d-->
[Gối đầu nhà sản xuất–người tiêu dùng]{.kicker}

<!--en:ade3b69c-->
Khi các tiến trình CPU chạy nền nạp trước batch $b + 1$ trong lúc GPU tính toán trên batch $b$, thời gian thực tế mỗi epoch tuân theo:

<!--en:432b519e-->
- **Kích thước batch nhỏ ($n = 1$ hoặc $16$):** Chi phí điều phối Python trên từng batch chiếm ưu thế (`T_load >> T_compute`), khiến GPU phải chờ dữ liệu.

<!--en:953472f5-->
- **Mở rộng số tiến trình nạp:** `num_workers=0` chặn tuần tự giữa các bước; một khi $T_{\text{load}} < T_{\text{compute}}$, tăng thêm tiến trình nạp không giúp tăng tốc thêm.

<!--en:55577406-->
::: {.slide title="Trực quan hóa các minibatch có nhãn trước khi huấn luyện"}

<!--en:ed2a54a4-->
[Kiểm tra dữ liệu phòng thủ]{.kicker}

<!--en:0ed0c665-->
Các lỗi dữ liệu âm thầm – ánh xạ nhãn bị lệch, các trục không gian bị chuyển vị hoặc các kênh bị xáo trộn – không bao giờ báo lỗi cú pháp. Hãy luôn vẽ một lưới ảnh kèm nhãn trước tiên:

<!--en:c9708f00-->
- **Loại bỏ trục kênh đơn vị:** Đổi kích thước `X` về `(-1, *self.resize)` sẽ gỡ bỏ trục kênh độ dài $1$ khỏi cả `(n, 1, h, w)` lẫn `(n, h, w, 1)`.

<!--en:b3690aa4-->
::: {.slide title="Hình dáng đường bao trang phục dự báo gì về lỗi mô hình"}

<!--en:a2cb3498-->
[Xem trước lỗi qua trực quan]{.kicker}

<!--en:b1db23f1-->
Hiển thị ba ảnh kiểm định đầu tiên của mỗi hạng mục (mỗi lớp một cột) cho thấy ngay nơi mà bộ phân loại khuôn mẫu tuyến tính sẽ gặp khó khăn:

<!--en:6550ae41-->
**Các cụm hình dáng đường bao:** Quần dài (`1`) và túi xách (`8`) có đường viền không thể nhầm lẫn; xăng-đan (`5`), giày thể thao (`7`) và bốt cổ thấp (`9`) tạo thành cụm giày dép; còn bốn loại áo thân trên (**áo phông `0`, áo len chui đầu `2`, áo khoác `4`, áo sơ mi `6`**) có hình dáng hộp gần như trùng khít ở độ phân giải $28 \times 28$.

<!--en:12288d86-->
::: {.slide title="Kiểm tra khái niệm: kích thước, batch và gỡ lỗi trực quan"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:33f6c107-->
Hãy kiểm tra mức độ hiểu luồng dữ liệu `FashionMNIST` của bạn qua ba câu hỏi thực hành:

<!--en:b16f38c9-->
1. **Số lượng minibatch:** Khi ta chuyển sang `batch_size=256` trong §{sec_softmax_scratch}, một epoch huấn luyện ($60{,}000$ ảnh) sinh ra bao nhiêu minibatch và minibatch cuối cùng chứa bao nhiêu ảnh?

<!--en:0d67d6d5-->
2. **Lỗi trực quan so với lỗi số học:** Trong bốn lỗi sau, lỗi nào sẽ bị lưới ảnh `data.visualize` phơi bày ngay bằng mắt thường và lỗi nào sẽ bị bỏ lọt: *(a)* nhãn bị dịch đi $+1$, *(b)* ảnh bị chuyển vị $(h \leftrightarrow w)$, *(c)* điểm ảnh chưa chuẩn hóa vẫn nằm trong $[0, 255.0]$, *(d)* mỗi ảnh bị nhân đôi hai lần trong mỗi epoch?

<!--en:1602c854-->
3. **Bất biến khi lấy mẫu lên:** Nếu ta đặt `resize=(32, 32)` ($1{,}024$ điểm ảnh thông qua nội suy song tuyến tính $\mathbf{x}' = \mathbf{A}\mathbf{x}$), bộ phân loại softmax tuyến tính có thu thêm được năng lực biểu diễn mới nào không?

<!--en:074c68ab-->
**Đáp án:** **(1)** $60{,}000 = 234 \times 256 + 96$, nên có $235$ minibatch mỗi epoch với $96$ ảnh ở batch cuối (tập kiểm định có $39 \times 256 + 16 \to 40$ batch). **(2)** *(a)* và *(b)* lộ rõ ngay bằng mắt thường (sai tiêu đề, quần áo nằm ngang); *(c)* bị ẩn đi vì `imshow` tự động co giãn theo `[vmin, vmax]`; *(d)* đòi hỏi phải kiểm tra `len(dataloader)`. **(3)** Không: mọi điểm số tuyến tính $\mathbf{w}'^\top(\mathbf{A}\mathbf{x}) + b = (\mathbf{A}^\top\mathbf{w}')^\top\mathbf{x} + b$ vốn đã là một điểm số tuyến tính trên $784$ điểm ảnh ban đầu.

<!--en:604fe64c-->
::: {.slide title="Tóm tắt: luồng dữ liệu Fashion-MNIST"}

<!--en:27de615d-->
[Tóm tắt mục]{.kicker}

<!--en:a132a410-->
| Giai đoạn luồng dữ liệu | Đặc tả / kích thước | Ý nghĩa hệ thống và mô hình hóa |

<!--en:29bb5206-->
| **Các tập chia dữ liệu** | $60{,}000$ huấn luyện / $10{,}000$ kiểm định ($6\text{k} / 1\text{k}$ mỗi lớp) | Cân bằng hoàn hảo trên $10$ hạng mục trang phục; $\approx 188\text{ MB}$ ở kiểu `float32` |

<!--en:530280f7-->
| **Mã hóa điểm ảnh** | `uint8` thô $\in [0, 255]$ $\to$ `float32` $\in [0, 1]$ | Nền tối $= 0$; bước co giãn giữ các logit tuyến tính ban đầu $\mathbf{W}^\top\mathbf{x}$ gần $0$ |

<!--en:afbfee75-->
| **Tensor minibatch `X`** | `(n, 1, 28, 28)` (kênh trước) hoặc `(n, 28, 28, 1)` (kênh sau), tùy theo framework | $n = 64 \to 200\text{ KB}$; $n = 256 \to 803\text{ KB}$; trải phẳng thành `(n, 784)` cho các tầng tuyến tính |

<!--en:9b179642-->
| **Vector nhãn `y`** | Tensor nguyên 1D `(n,)` nhận giá trị trong $\{0, \ldots, 9\}$ | Lưu trực tiếp chỉ số lớp tính từ $0$; `text_labels` ánh xạ chỉ số sang tên trang phục |

<!--en:9467e747-->
| **Lặp theo epoch** | $938$ batch khi $n=64$ ($235$ khi $n=256$) | Xáo trộn tập huấn luyện mỗi epoch; giữ lại batch cuối chưa đầy để không bỏ sót dữ liệu |

<!--en:afc26c27-->
| **Cận thông lượng** | $T_{\text{epoch}} \ge \max(T_{\text{load}}, T_{\text{compute}})$ | Luôn đo chuẩn bộ nạp độc lập; tinh chỉnh `batch_size` và độ song song của tiến trình nạp |
