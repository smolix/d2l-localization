<!--en:24d92728-->
# Tham số, trạng thái và bộ nhớ

<!--en:7cb5c687-->
Ở mục trước, chúng ta đã tổ chức các mô hình thành những cây mô-đun để framework có thể tự động tìm thấy mọi tham số. Cho đến nay, ta vẫn để mặc framework quản lý các tensor đó ở hậu trường mà không cần hỏi mô hình còn nắm giữ những gì khác hay quá trình huấn luyện tiêu tốn bao nhiêu bộ nhớ. Ở quy mô nhỏ, các chi tiết ấy hiếm khi gây rắc rối. Nhưng ở quy mô lớn, chúng chi phối mọi quyết định kỹ thuật. Hãy xét một mô hình 8 tỷ tham số như mô hình Llama 3 trong :numref:`sec_model_construction`. Lưu trữ trọng số của nó ở dạng dấu phẩy động 32-bit tốn 32 GB, thế nhưng *huấn luyện* nó lại đòi hỏi gấp bốn lần con số đó (128 GB) ngay trước cả khi xử lý mẫu dữ liệu đầu tiên: mỗi tham số cần một gradient tương ứng, và bộ tối ưu Adam (:numref:`sec_adam`) duy trì thêm hai tensor cùng kích thước cho trung bình trượt của gradient và bình phương gradient. Riêng lượng đó đã vượt quá bộ nhớ của một GPU 80 GB.

<!--en:dbc26eb2-->
Để tính toán chính xác những ngân sách bộ nhớ như vậy, ta cần biết mọi tensor mà mô hình sở hữu cùng vai trò của từng tensor. Các quy trình làm việc hằng ngày cũng phụ thuộc vào chính danh mục kiểm kê đó: các bản lưu checkpoint phải ghi lại đầy đủ mọi tensor bền vững mà lượt truyền xuôi phụ thuộc vào, thao tác chuyển sang GPU phải di chuyển tất cả chúng cùng nhau, và quá trình tinh chỉnh phải chỉ định rạch ròi những tensor nào bộ tối ưu được phép cập nhật.

<!--en:34b9b7d8-->
Các framework thống nhất tất cả những thao tác này thông qua cơ chế *đăng ký* (registration) (:numref:`sec_model_construction`): mỗi tầng đăng ký các tensor của mình vào cây mô-đun dưới những tên có cấu trúc, cho phép bộ tối ưu, trình lưu checkpoint và các hàm chuyển thiết bị duyệt qua cùng một cây duy nhất đó. Mục này khảo sát cây trạng thái ấy qua ba phần. Thứ nhất, ta phân biệt *tham số* (parameters) huấn luyện được với *bộ đệm* (buffers) không huấn luyện. Thứ hai, ta hạch toán bộ nhớ huấn luyện theo số byte trên mỗi tham số và chỉ ra cách đếm tham số mà không cần cấp phát vùng lưu trữ cho chúng. Thứ ba, ta trình bày hai khuôn mẫu tham số xuất hiện lặp đi lặp lại trong mô hình hóa ngôn ngữ và học chuyển giao là gắn kết trọng số và đóng băng tham số.

<!--en:330a3214-->
## Cây trạng thái

<!--en:311b5f0f-->
### Truy cập theo đường dẫn

<!--en:02979e9b-->
Ví dụ xuyên suốt của chúng ta là một mạng MLP phần dư nhỏ gọn: một tầng đầu vào chiếu 20 đặc trưng lên 64 đơn vị ẩn, hai khối phần dư có độ rộng 64 và một tầng đầu ra 10 đơn vị. Ta định nghĩa lại `ResidualBlock` từ :numref:`sec_model_construction` tại đây để notebook này hoạt động độc lập: mỗi khối cộng trực tiếp đầu ra của *phần thân* hai tầng vào đầu vào của chính nó.

<!--en:3564ac78-->
Các tham số nằm ở những nút lá của cây mô-đun. Đường dẫn phân tách bằng dấu chấm tới bất kỳ nút lá nào (:numref:`fig_blocks`) phản ánh đúng cách ta truy xuất chỉ số của nó trong Python, rất tiện khi cần kiểm tra một tầng đơn lẻ lúc gỡ lỗi. Tuy nhiên, bộ tối ưu và trình ghi checkpoint lại cần *mọi* nút lá cùng một lúc, nên mỗi framework đều cung cấp phép duyệt toàn bộ cây để thu về tất cả tham số kèm theo đường dẫn của chúng.

<!--en:bf2c2cc9-->
Trong Gluon, đó là `collect_params()`, một từ điển được đánh khóa theo đường dẫn. Mỗi giá trị là một `Parameter`, đối tượng gói chung mảng dữ liệu `.data()` với gradient `.grad()` của nó, vốn giữ các giá trị không cho đến khi lan truyền ngược ghi vào.

<!--en:97108842-->
Trong PyTorch, đó là `named_parameters()`. Mỗi tham số là một `nn.Parameter`, một tensor tự đăng ký với hệ thống mô-đun là có thể huấn luyện, và gradient `.grad` của nó giữ giá trị `None` cho đến khi lan truyền ngược điền vào.

<!--en:e34e1123-->
Trong Keras, đó là `net.weights`, một danh sách các biến mà mỗi biến đều mang theo đường dẫn của mình. Các biến không tự lưu gradient: `tf.GradientTape` trả về gradient dưới dạng một danh sách thứ hai song song với danh sách biến.

<!--en:9bc10387-->
Trong NNX, đó là `nnx.state(net, nnx.Param)`, mà chế độ xem phẳng của nó trả về từng mảng kèm theo đường dẫn. Các tham số không tự lưu gradient: `nnx.grad` trả về chúng dưới dạng một cây trạng thái thứ hai có cùng các đường dẫn.

<!--en:86982b1a-->
Mạng MLP phần dư này chứa tổng cộng 12 tensor tham số. Dưới đây ta kiểm tra tổng số lượng cùng với bốn tensor thuộc về khối phần dư đầu tiên:

<!--en:43c38c68-->
Một tên như `1.body.0.weight` lần theo đường dẫn từ mô-đun con `1` của `net` (khối phần dư đầu tiên) qua `body` và tầng đầu tiên `0` của nó tới `weight` (`net[1].body[0].weight`). Trong Gluon, `grad_req == 'write'` đánh dấu các tham số huấn luyện được; trong PyTorch, các khóa của `state_dict()` trùng khớp với `named_parameters()` bất cứ khi nào mô hình không có bộ đệm:

<!--en:cfd24575-->
Một đường dẫn như `sequential_2/residual_block/sequential/dense_1/kernel` lần theo tên các tầng xuống tới `kernel` (`net.layers[1].body.layers[0].kernel`). Vì tên tầng mặc định có kèm bộ đếm thứ tự khởi tạo, hãy truyền tường minh đối số `name=` khi cần các đường dẫn khớp nhau giữa nhiều kịch bản mã. Khi không có bộ đệm nào, `net.weights` bằng đúng `net.trainable_weights`:

<!--en:5b687299-->
Một bộ đường dẫn như `('layers', 1, 'body', 'layers', 0, 'kernel')` phản ánh `net.layers[1].body.layers[0].kernel`. Khi chỉ có các tham số huấn luyện được, `nnx.state(net)` trùng khớp với `nnx.state(net, nnx.Param)`:

<!--en:1e3501e8-->
Mọi tiện ích của framework đều duyệt qua cùng cây trạng thái này theo các đường dẫn đó. Đẳng thức ở trên chỉ đúng vì mọi tensor trong mạng MLP phần dư của ta tình cờ đều là tham số huấn luyện được, điều không phải lúc nào cũng đúng với mọi loại tầng.

<!--en:3cef9221-->
### Tham số và bộ đệm

<!--en:d6a5287e-->
Giả sử một mô hình chuẩn hóa đầu vào bằng trung bình và độ lệch chuẩn theo từng đặc trưng được tính một lần duy nhất từ tập huấn luyện. Các thống kê đó bắt buộc phải được lưu vào trong checkpoint (thiếu chúng, dự đoán lúc suy luận sẽ sai lệch) và được chuyển lên GPU cùng với trọng số, thế nhưng bộ tối ưu *không bao giờ* được phép cập nhật chúng qua hạ gradient, bởi chúng là thống kê dữ liệu chứ không phải trọng số học được. Lưu chúng làm thuộc tính Python thông thường sẽ thất bại, vì các phép duyệt mô-đun bỏ qua thuộc tính thông thường (:numref:`sec_model_construction`). Chuẩn hóa theo batch (:numref:`sec_batch_norm`, :cite:`Ioffe.Szegedy.2015`) dựa trên chính loại trạng thái này: trung bình trượt và phương sai trượt được cập nhật trong các lượt truyền xuôi lúc huấn luyện rồi đem áp dụng lúc suy luận.

<!--en:506c29b7-->
Những tensor bền vững nhưng không huấn luyện như vậy thường được gọi là *bộ đệm*, và mọi framework đều cho phép đăng ký chúng để thao tác lưu checkpoint và chuyển thiết bị bao gồm chúng trong khi bộ tối ưu bỏ qua chúng. Từ đây ta có quy tắc phân loại ba hướng đơn giản cho mọi tensor bên trong một tầng: đăng ký làm *tham số* nếu bộ tối ưu cần cập nhật nó, đăng ký làm *bộ đệm* nếu checkpoint và chuyển thiết bị cần nó mà không tính gradient, và giữ làm biến cục bộ thông thường nếu nó chỉ tồn tại trong một lượt truyền xuôi/truyền ngược (chẳng hạn các kích hoạt trung gian được lưu tạm phục vụ lan truyền ngược trong :numref:`sec_backprop`). Các hằng số kiến trúc như độ rộng tầng vẫn là thuộc tính Python thông thường. :numref:`tab_bg_tensor_kinds` tập hợp các quy tắc này để tiện tra cứu về sau.

<!--en:b2e86ac2-->
:Bốn loại giá trị trong một tầng cùng cách bộ tối ưu, bản lưu checkpoint và thao tác chuyển thiết bị xử lý từng loại.

<!--en:60ea31b7-->
| Loại | Ví dụ | Được bộ tối ưu cập nhật | Được lưu trong checkpoint | Được chuyển cùng mô hình |

<!--en:4fbfdd09-->
| tham số | trọng số, hệ số điều chỉnh | có | có | có |

<!--en:0459e847-->
| bộ đệm | thống kê đầu vào, trung bình trượt BatchNorm | không | có | có |

<!--en:47a5e7b8-->
| thuộc tính thông thường | độ rộng tầng | không | không | không |

<!--en:cc581807-->
| biến cục bộ | kích hoạt trung gian | không | không | không |

<!--en:c8a72812-->
Để minh họa, ta xây dựng mô-đun `Standardizer` giúp chuẩn hóa đầu vào bằng trung bình và độ lệch chuẩn theo từng đặc trưng được tính sẵn trước khi áp dụng một tầng tuyến tính.

<!--en:406e90ea-->
`gluon.Constant` đăng ký một `Parameter` với `grad_req='null'`.

<!--en:e22e9762-->
`self.register_buffer(name, tensor)` đăng ký một bộ đệm không huấn luyện.

<!--en:0341451a-->
`self.add_weight(..., trainable=False)` đăng ký một biến không huấn luyện.

<!--en:e716533b-->
Kế thừa `nnx.Variable` (ở đây là `class Buffer(nnx.Variable)`) giúp phân biệt bộ đệm với `nnx.Param`.

<!--en:a1f62349-->
Kiểm tra trạng thái huấn luyện được so với trạng thái không huấn luyện xác nhận rằng checkpoint nhìn thấy cả bốn tensor trong khi bộ tối ưu chỉ nhìn thấy trọng số và hệ số điều chỉnh của tầng tuyến tính:

<!--en:6a84e3c8-->
Cơ chế đăng ký chi phối nhiều hơn là chỉ lưu checkpoint và tối ưu hóa: các thao tác trên toàn mô hình như ép kiểu dữ liệu (:numref:`sec_numerics`) và chuyển sang GPU (:numref:`sec_use_gpu`) cũng duyệt qua chính cây trạng thái đó, di chuyển cả tham số lẫn bộ đệm trong khi bỏ lại các thuộc tính thông thường chưa đăng ký.

<!--en:bb77a0cb-->
## Bộ nhớ huấn luyện

<!--en:bfae2228-->
### Số byte trên mỗi tham số

<!--en:d092542b-->
Huấn luyện mạng MLP phần dư của chúng ta tiêu tốn bao nhiêu bộ nhớ? Nếu chỉ xét riêng trạng thái mô hình và bộ tối ưu, bộ nhớ tỷ lệ với ba thành phần trên mỗi tham số: bản thân tham số đó, gradient của nó và mọi trạng thái tối ưu hóa gắn với từng tham số. SGD theo minibatch thuần túy không lưu trạng thái nào, nên ở dấu phẩy động 32-bit (fp32, 4 byte mỗi số) nó tiêu thụ 8 byte trên mỗi tham số. Adam bổ sung thêm hai tensor fp32 cho mỗi tham số: trung bình trượt hàm mũ của gradient và của bình phương gradient. Vì hầu như mọi quá trình huấn luyện quy mô lớn đều dùng Adam hoặc một biến thể gần gũi của nó, con số 16 byte này chính là mức cơ sở thực tế:

<!--en:86093fbf-->
| Trạng thái huấn luyện | Độ chính xác | Số byte trên mỗi tham số |

<!--en:39040850-->
| Trọng số | fp32 | 4 |

<!--en:70fae526-->
| Gradient | fp32 | 4 |

<!--en:409651a0-->
| Trung bình gradient của Adam | fp32 | 4 |

<!--en:f1717012-->
| Trung bình bình phương gradient của Adam | fp32 | 4 |

<!--en:21a418b7-->
| Tổng cộng | | 16 |

<!--en:aaf2653c-->
Mức 16 byte trên mỗi tham số này là một cận dưới chặt. Nó chưa tính các *kích hoạt* trung gian được lưu lại trong lượt truyền xuôi để phục vụ lan truyền ngược (vốn tăng theo kích thước batch và chiều dài chuỗi), vùng nhớ đệm tạm thời của các kernel tính toán và hiện tượng phân mảnh của bộ cấp phát, tất cả những yếu tố mà ta sẽ đo trực tiếp trên GPU trong :numref:`sec_use_gpu`. Đối với mạng MLP phần dư của chúng ta, mức cơ sở đó tính ra bằng:

<!--en:e83de5d8-->
Ta có thể kiểm tra lại phép đếm đó bằng tay: tầng đầu vào đóng góp $20 \times 64 + 64 = 1344$ tham số, mỗi khối phần dư đóng góp $2 \times (64 \times 64 + 64) = 8320$ và tầng đầu ra cộng thêm $64 \times 10 + 10 = 650$, tổng cộng là 18 634 tham số. Trạng thái tối ưu hóa của Adam không chỉ là một dòng lý thuyết trên bảng: đó là bộ nhớ thực sự được cấp phát theo từng tensor, cộng thêm hai bản sao đầy đủ của mô hình:

<!--en:496fc5b7-->
`Trainer` của Gluon nắm giữ trạng thái này và không cung cấp phép duyệt công khai nào cho nó: ở lần cập nhật đầu tiên của mỗi tham số, bộ cập nhật sẽ tạo hai mảng toàn không có cùng kích thước với trọng số. Tuy nhiên nó có cung cấp `save_states` để tuần tự hóa trạng thái đó, nên ngoại trừ một chút thông tin đóng gói thì tệp lưu giữ đúng hai trung bình trượt của Adam: 8 byte trên mỗi tham số, tức thêm hai bản sao nữa của mô hình.

<!--en:e77e1c59-->
`Adam` cấp phát hai moment của mỗi tham số ngay ở lần gọi `step()` đầu tiên.

<!--en:94e00082-->
`Adam` của Keras cấp phát hai moment của mỗi trọng số ở lần gọi `apply_gradients` đầu tiên.

<!--en:9772a5b2-->
`nnx.Optimizer` cấp phát cả hai moment ngay khi được khởi tạo, trước bất kỳ bước cập nhật nào.

<!--en:9d83423d-->
Đối với mạng MLP tí hon của ta, mức cơ sở đó chỉ là 0.28 MiB không đáng kể, đó là lý do bộ nhớ hầu như chưa bao giờ khiến ta bận tâm ở các chương trước. Thế nhưng khi nhân chính phép tính số học đó lên một mô hình 8 tỷ tham số, bạn sẽ lập tức chạm mốc 128 GB bất kể kích thước batch. Có thể bạn hy vọng rằng huấn luyện *độ chính xác hỗn hợp* 16-bit (:numref:`sec_numerics`) sẽ cắt giảm một nửa mức sàn tĩnh này. Đáng ngạc nhiên là không phải vậy: độ chính xác hỗn hợp vẫn giữ các bản sao gốc fp32 của trọng số cùng các moment Adam ở fp32 để những cập nhật rất nhỏ không bị biến mất do làm tròn :cite:`Micikevicius.Narang.Alben.ea.2018`, còn các giá trị 16-bit dùng trong lượt truyền xuôi được ép kiểu ra từ chúng.

<!--en:fcc3daab-->
### Đếm không cần cấp phát

<!--en:1d1d7bd4-->
Mọi phép đếm tham số ở trên đều kiểm tra những tensor đã được cấp phát sẵn. Với một mô hình 8B, cách làm đó bị ngược trình tự: kiểm tra xem 32 GB trọng số có vừa trong RAM hay không lẽ ra không nên đòi hỏi phải cấp phát 32 GB trước. May mắn thay, việc đếm tham số chỉ cần kích thước và kiểu dữ liệu, mà cả hai thông tin này đều được xác định hoàn toàn bởi các đối số của hàm khởi tạo. Hãy xét phép chiếu đầu ra của Llama 3 8B, ánh xạ trạng thái ẩn 4096 chiều sang các logit trên 128 256 *token* từ vựng. Ma trận trọng số của nó có $4096 \times 128{,}256 = 525{,}336{,}576$ phần tử (2.1 GB ở fp32). Dưới đây, chúng ta khởi tạo và đếm tầng này mà không cấp phát vùng lưu trữ của nó.

<!--en:d8fe077c-->
Một tầng `Dense` được khởi tạo kèm `in_units` sẽ ghi nhận kích thước tham số ngay lập tức nhưng không cấp phát bộ nhớ cho đến khi `initialize()` chạy:

<!--en:0a21df63-->
Khởi tạo một mô-đun bên trong khối `with torch.device('meta'):` sẽ tạo ra các tensor *meta* mang kích thước và kiểu dữ liệu mà không cấp phát bộ nhớ lưu trữ:

<!--en:32b688e3-->
Một tầng `Dense` chưa được dựng sẽ không cấp phát biến nào; kích thước hạt nhân `(inputs, units)` của nó suy ra trực tiếp từ độ rộng đầu vào và `head.units`:

<!--en:c7b5488b-->
`nnx.eval_shape` truy vết hàm khởi tạo một cách trừu tượng, trả về các nút lá `jax.ShapeDtypeStruct` chứa kích thước và kiểu dữ liệu nhưng không có mảng nào được cấp phát:

<!--en:fe93aee7-->
Để hiện thực hóa một mô hình trên thiết bị meta mà không lãng phí thời gian khởi tạo ngẫu nhiên trước khi nạp checkpoint, hãy gọi `to_empty(device=...)` rồi sau đó gọi `load_state_dict`:

<!--en:ee1b0f35-->
Chạy cùng phép kiểm tra trừu tượng này qua mọi tầng của một mô hình 8B sẽ cho ra con số 8 tỷ tham số chính xác cùng mức sàn huấn luyện 128 GB mà không tốn lấy một byte bộ nhớ tensor nào.

<!--en:a842436e-->
## Tham số dùng chung và tham số đóng băng

<!--en:e7b27be3-->
### Tham số gắn kết

<!--en:e080ed5f-->
Một tensor tham số duy nhất có thể đảm nhiệm nhiều vai trò bên trong một mạng. Ví dụ kinh điển đến từ mô hình hóa ngôn ngữ (:numref:`sec_language-model`), nơi mô hình đọc các token từ bộ từ vựng $V$ và dự đoán token tiếp theo. Tầng *embedding* đầu vào của nó là một bảng tra cứu kích thước $|V| \times d$ có hàng $v^\textrm{th}$ là biểu diễn $d$ chiều của token $v$, trong khi đầu ra của nó chiếu trạng thái ẩn $d$ chiều ngược về $|V|$ logit của token: một bảng kích thước $|V| \times d$ khác có cùng cấu trúc hình học và ý nghĩa ngữ nghĩa. *Gắn kết* (tying) cả hai tầng vào chung một ma trận trọng số giúp loại bỏ $|V| \times d$ tham số và thường cải thiện khả năng khái quát hóa :cite:`Press.Wolf.2017,Inan.Khosravi.Socher.2017`: các token hoạt động tương đương nhau ở đầu vào tự nhiên cũng xứng đáng nhận điểm số tương tự ở đầu ra, và gắn kết trọng số áp đặt một hình học token thống nhất duy nhất. Lượng bộ nhớ tiết kiệm được có thể rất lớn: trong GPT-2 bản nhỏ :cite:`Radford.Wu.Child.ea.2019`, bảng gắn kết kích thước $50257 \times 768$ chiếm khoảng 38.6 triệu trong tổng số 124 triệu tham số của mô hình, tức gần một phần ba toàn bộ mạng.

<!--en:28cd6960-->
![Một ma trận trọng số W, hai vị trí gọi: tầng embedding tra cứu một hàng theo chỉ số token, còn tầng đầu ra nhân với chuyển vị của nó để tạo các logit. Gắn kết có nghĩa cả hai cùng trỏ tới một tensor duy nhất, nên gradient từ cả hai lần sử dụng được cộng dồn về một nơi.](../img/bg-weight-tying.svg)

<!--en:cb8eb939-->
:numref:`fig_bg_weight-tying` minh họa hai vị trí gọi này. Chúng ta kiểm chứng cơ chế hoạt động trên một mô hình ngôn ngữ thu nhỏ là `ToyLM` với bộ từ vựng 100 token và độ rộng ẩn $d = 16$.

<!--en:0e2a3b98-->
Vì Gluon lưu trọng số `Dense` theo kích thước `(outputs, inputs)`, nên `head` và `emb` có chung kích thước chính xác $(|V|, d)$, và `share_parameters` tạo bí danh cho chúng cùng trỏ về một `Parameter`:

<!--en:75eb7faf-->
Phép gán `self.head.weight = self.emb.weight` cho cả hai tầng cùng trỏ tới một tensor `nn.Parameter` duy nhất:

<!--en:40bf8159-->
Một tầng `TiedHead` gọn nhẹ nhân các trạng thái ẩn với `tf.transpose(self.emb.embeddings)` mà không tạo thêm biến thứ hai:

<!--en:b702d691-->
`nnx.Embed.attend(h)` chiếu các trạng thái ẩn bằng cách sử dụng trực tiếp chuyển vị của bảng embedding trong `self.emb`:

<!--en:52edd459-->
Ma trận dùng chung được đếm một lần hay hai lần? Ta so sánh mô hình gắn kết với phiên bản đối ứng không gắn kết.

<!--en:48908716-->
`collect_params()` liệt kê cả hai tên cùng trỏ tới một đối tượng `Parameter`, nên việc khử trùng lặp theo `id(p)` (như `Trainer` thực hiện nội bộ) sẽ chỉ đếm bảng này một lần:

<!--en:fdb45b9a-->
Mô hình gắn kết chứa $1600 + 272 = 1872$ tham số (một bảng embedding cộng với tầng thân), trong khi phiên bản không gắn kết thêm một bảng kích thước $100 \times 16$ thứ hai nâng tổng số lên 3472 tham số.

<!--en:e6c3ce55-->
Cả `collect_params()` lẫn `state_dict()` đều giữ lại cả hai khóa (`emb.weight` và `head.weight`) cùng trỏ tới vùng lưu trữ chung (còn `named_parameters()` của PyTorch được in bên dưới chỉ liệt kê tensor dùng chung một lần duy nhất):

<!--en:be63bf18-->
Điều gì xảy ra trong quá trình lan truyền ngược khi một tensor được sử dụng hai lần? Theo quy tắc dây chuyền nhiều biến, mỗi vị trí gọi đóng góp một số hạng gradient riêng, và cả hai đóng góp được cộng dồn vào gradient của tensor dùng chung. Viết $\mathbf{W}_\textrm{emb}$ và $\mathbf{W}_\textrm{head}$ cho hai bảng của mô hình không gắn kết được khởi tạo bằng đúng giá trị của ma trận gắn kết $\mathbf{W}$, hai mô hình tính toán chính xác cùng một hàm và thỏa mãn

<!--en:e69cbd33-->
Ta kiểm chứng đẳng thức này bằng số học qua việc sao chép trọng số gắn kết sang mô hình không gắn kết rồi so sánh gradient trên cùng một batch:

<!--en:47020512-->
### Tham số đóng băng

<!--en:98d5332c-->
Khi tinh chỉnh một mạng đã tiền huấn luyện trên tác vụ mới (:numref:`sec_fine_tuning`), một chiến lược phổ biến là giữ cố định mạng xương sống đã tiền huấn luyện và chỉ huấn luyện một tầng đầu ra mới, giúp cắt giảm mạnh cả nhu cầu dữ liệu lẫn bộ nhớ của bộ tối ưu. Khóa các tham số không cho cập nhật theo gradient được gọi là *đóng băng* (freezing). Dưới đây, ta đóng băng mọi tầng ngoại trừ tầng đầu ra của một mạng MLP phần dư mới, chỉ để lại đúng 650 trên tổng số 18 634 tham số ở trạng thái huấn luyện được.

<!--en:e6889522-->
`finetune[:-1].setattr('grad_req', 'null')` tắt tính toán gradient trên toàn bộ cây con của mạng xương sống:

<!--en:9c44c289-->
Đặt `p.requires_grad = False` trên các tham số mạng xương sống sẽ loại chúng khỏi quá trình tích lũy gradient:

<!--en:75c4e510-->
Đặt `layer.trainable = False` sẽ chuyển các biến của tầng đó từ `trainable_weights` sang `non_trainable_weights`:

<!--en:6c733ce8-->
Trong NNX, bộ lọc `trainable` chọn riêng tầng đầu ra (`layers[3]`) và được truyền cho cả `nnx.grad` lẫn `nnx.Optimizer(..., wrt=trainable)`:

<!--en:bcc5d4e7-->
Thực hiện một bước Adam lúc này sẽ chỉ cập nhật tầng đầu ra trong khi giữ nguyên tất cả các tầng phía trước. Ta kiểm tra từng tham số trước và sau bước cập nhật.

<!--en:155034f3-->
Chỉ trọng số và hệ số điều chỉnh của tầng đầu ra thay đổi, đồng thời bộ tối ưu chỉ cấp phát các moment Adam cho đúng 650 tham số huấn luyện được đó. Đóng băng đi kèm hai cạm bẫy tinh vi mà không cạm bẫy nào phát sinh thông báo lỗi. Thứ nhất, đóng băng một tham số *không* thu hồi lại trạng thái bộ tối ưu đã được cấp phát từ trước. Nếu bộ tối ưu Adam đã được khởi tạo trên toàn bộ tham số và đã chạy bước cập nhật, nó vẫn tiếp tục giữ 8 byte mỗi tham số cho các moment trượt ngay cả đối với những tầng bị đóng băng về sau: vô hại với 18 634 tham số, nhưng rất tốn kém ở quy mô 8 tỷ tham số (như sẽ khảo sát trong phần bài tập).

<!--en:91a3b37f-->
Cạm bẫy thứ hai còn dễ bị bỏ sót hơn: đóng băng chặn đứng gradient, nhưng một số trạng thái của tầng vẫn biến đổi mà *không cần* gradient. Cụ thể, chuẩn hóa theo batch (:numref:`sec_batch_norm`) cập nhật trung bình trượt và phương sai trượt của nó ngay trong *lượt truyền xuôi* bất cứ khi nào tầng chạy ở chế độ huấn luyện, hoàn toàn đi vòng qua bộ tối ưu. Do đó, việc đóng băng trọng số huấn luyện của tầng BatchNorm có khóa luôn các thống kê trượt của nó hay không phụ thuộc vào từng framework. Dưới đây ta truyền một batch bị dịch chuyển qua tầng BatchNorm đã đóng băng đang ở chế độ huấn luyện mà không hề chạy bước tối ưu hóa nào, rồi kiểm tra xem trung bình trượt của nó có bị trôi đi hay không.

<!--en:a5d3cf4b-->
Trung bình trượt đã thay đổi. Đóng băng gradient tham số (`grad_req='null'`) tách biệt với việc chuyển tầng sang chế độ đánh giá (`use_global_stats=True`). Để khóa hoàn toàn một tầng BatchNorm trong lúc tinh chỉnh, cần thiết lập cả hai.

<!--en:3635bd34-->
Trung bình trượt đã thay đổi. Đóng băng gradient tham số (`requires_grad=False`) tách biệt với việc chuyển tầng sang chế độ đánh giá (`bn.eval()`). Để khóa hoàn toàn một tầng BatchNorm trong lúc tinh chỉnh, cần thiết lập cả hai.

<!--en:e9f18f51-->
Trung bình trượt đã thay đổi. Đóng băng gradient tham số (bằng bộ lọc `nnx.Param`) tách biệt với việc chuyển tầng sang chế độ đánh giá (`use_running_average=True`). Để khóa hoàn toàn một tầng BatchNorm trong lúc tinh chỉnh, cần thiết lập cả hai.

<!--en:b8eb9763-->
Keras coi `BatchNormalization` là một trường hợp đặc biệt mà khi đặt `bn.trainable = False` thì cũng ép các thống kê trượt sang chế độ suy luận, mặc dù với các tầng có trạng thái khác (như dropout) thì `trainable` và `training=False` vẫn là hai công tắc độc lập.

<!--en:45cd7ff3-->
Mọi tham số ta kiểm tra trong mục này (dù được gắn kết, đóng băng hay lấy trung bình) đều bắt đầu từ các giá trị khởi tạo do framework cung cấp. Trong mục tiếp theo, chúng ta sẽ xem xét cách các giá trị ban đầu đó được lựa chọn và cách kiểm soát quá trình khởi tạo trên toàn bộ cây mô-đun.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:3f7df26c-->
Trạng thái bền vững của mô hình tạo thành một cây gồm các tensor được đặt tên, và cơ chế đăng ký quyết định thao tác nào của framework sẽ nhìn thấy từng tensor: bộ tối ưu cập nhật các *tham số*, trong khi checkpoint và thao tác chuyển thiết bị bao gồm thêm cả các *bộ đệm* (những tensor bền vững không có gradient, chẳng hạn các thống kê trượt), còn các thuộc tính chưa đăng ký sẽ âm thầm bị bỏ qua. Huấn luyện ở fp32 với Adam đòi hỏi mức sàn cơ sở 16 byte trên mỗi tham số trước khi tính đến các kích hoạt (gồm trọng số, gradient và hai moment của Adam, tương đương 128 GB cho mô hình 8B), và phép kiểm tra kích thước trừu tượng cho phép tính toán những ngân sách như vậy mà không cần cấp phát bộ nhớ. Gắn kết trọng số cho một tensor đảm nhiệm nhiều vai trò thông qua bí danh để nó chỉ được đếm một lần và nhận tổng gradient từ mọi vị trí gọi; đóng băng dừng việc cập nhật theo gradient nhưng không giải phóng trạng thái bộ tối ưu đã tồn tại, đồng thời không mặc định ngăn các cập nhật ở lượt truyền xuôi đối với thống kê trượt của BatchNorm.

<!--en:2294243a-->
## Bài tập

<!--en:9935faae-->
1. [code] **Thống kê trượt.** Bài toán này chỉ cần duy nhất một tính chất của tầng chuẩn hóa theo batch ở :numref:`sec_batch_norm`, chính là công thức cập nhật dưới đây. Ở chế độ huấn luyện, tầng chuẩn hóa bằng trung bình minibatch $\hat{\boldsymbol{\mu}}_\mathcal{B}$ cùng phương sai, và mỗi bước huấn luyện cập nhật trung bình trượt $\bar{\boldsymbol{\mu}}$ theo

   $$\bar{\boldsymbol{\mu}} \leftarrow \rho\, \bar{\boldsymbol{\mu}} + (1 - \rho)\, \hat{\boldsymbol{\mu}}_\mathcal{B}.$$

    1. Một tầng mới khởi tạo bắt đầu từ $\bar{\boldsymbol{\mu}} = \mathbf{0}$. Hãy dự đoán $\bar{\boldsymbol{\mu}}$ sau khi tầng xử lý $k$ batch ở chế độ huấn luyện, mỗi batch có trung bình minibatch bằng 3 ở mọi đặc trưng. Hãy kiểm tra dự đoán đó với $k = 1, 5, 20$ trên một tầng mới gồm 4 đặc trưng mà không thực hiện bước tối ưu hóa nào, rồi đọc ra giá trị mặc định của $\rho$ mà tầng sử dụng.
    1. Giả sử bạn đăng ký $\bar{\boldsymbol{\mu}}$ làm tham số huấn luyện được và bỏ quy tắc cập nhật ở trên. Hàm mất mát huấn luyện sẽ truyền gradient bằng bao nhiêu tới $\bar{\boldsymbol{\mu}}$? Khi đó mất mát huấn luyện và độ chính xác đánh giá so với mô hình nguyên bản sẽ như thế nào?
    1. Hãy tìm một hàm mất mát chỉ phụ thuộc vào $\bar{\boldsymbol{\mu}}$ sao cho một bước hạ gradient với tốc độ học $\eta$ trên mỗi minibatch tái tạo đúng công thức cập nhật đã bỏ, và nêu giá trị $\eta$ tương ứng với $\rho$.

<!--en:525b1351-->
2. [code] **Dung lượng bộ nhớ.** Hãy viết một hàm trợ giúp báo cáo số mục trạng thái và số byte của từng khối cấp cao nhất trong `net` khi huấn luyện bằng Adam ở fp32 với mọi tham số đều được huấn luyện.
    1. Khối nào chiếm ưu thế? Ở độ rộng đầu ra bằng bao nhiêu thì tầng đầu ra sẽ vượt qua một khối phần dư?
    1. Hãy chèn một tầng chuẩn hóa theo batch trên 64 đặc trưng ẩn vào giữa hai khối phần dư. Hãy mở rộng hàm trợ giúp để tính đúng chi phí bộ nhớ cho các thống kê trượt của tầng này và báo cáo số byte trung bình trên mỗi mục của từng khối. Ở những khối nào thì tỷ phần trong tổng số byte lớn hơn tỷ phần trong tổng số mục, và ở những khối nào thì nhỏ hơn? Hãy giải thích cả hai chiều.

<!--en:31348f9f-->
3. [code] **Gắn kết và đóng băng.** Xét mô hình `ToyLM` gắn kết trọng số trong mục này.
    1. Hãy đặt `lm.emb.weight.grad_req = 'null'`. Điều gì đã xảy ra với tầng đầu ra, và còn lại bao nhiêu tham số huấn luyện được? Điều này cho thấy gì về sự tương tác giữa gắn kết và đóng băng?
    1. Xuất phát từ các giá trị của `lm`, hãy xây dựng một mô hình mà bảng embedding giữ cố định trong khi tầng đầu ra vẫn thích nghi được, rồi kiểm chứng cả hai tính chất sau một bước tối ưu hóa. Mô hình đó lưu trữ bao nhiêu tham số và huấn luyện bao nhiêu tham số khi so với một mô hình `lm` huấn luyện toàn phần?

<!--en:17323102-->
3. [code] **Gắn kết và đóng băng.** Xét mô hình `ToyLM` gắn kết trọng số trong mục này.
    1. Hãy đóng băng `lm.emb.weight` nhưng giữ nguyên `lm.head`. Còn lại bao nhiêu tham số huấn luyện được, và điều này cho thấy gì về sự tương tác giữa gắn kết và đóng băng?
    1. Xuất phát từ các giá trị của `lm`, hãy xây dựng một mô hình mà bảng embedding giữ cố định trong khi tầng đầu ra vẫn thích nghi được, rồi kiểm chứng cả hai tính chất sau một bước tối ưu hóa. Mô hình đó lưu trữ bao nhiêu tham số và huấn luyện bao nhiêu tham số khi so với một mô hình `lm` huấn luyện toàn phần?

<!--en:8a32b50c-->
3. [code] **Gắn kết và đóng băng.** Xét mô hình `ToyLM` gắn kết trọng số trong mục này.
    1. Hãy đặt `lm.emb.trainable = False` nhưng giữ nguyên `lm.head`. Còn lại bao nhiêu tham số huấn luyện được, và tầng đầu ra có còn thích nghi được không? Điều này cho thấy gì về sự tương tác giữa gắn kết và đóng băng?
    1. Xuất phát từ các giá trị của `lm`, hãy xây dựng một mô hình mà bảng embedding giữ cố định trong khi tầng đầu ra vẫn thích nghi được, rồi kiểm chứng cả hai tính chất sau một bước tối ưu hóa. Mô hình đó lưu trữ bao nhiêu tham số và huấn luyện bao nhiêu tham số khi so với một mô hình `lm` huấn luyện toàn phần?

<!--en:e0ec51bf-->
3. [code] **Gắn kết và đóng băng.** Xét mô hình `ToyLM` gắn kết trọng số trong mục này.
    1. Hãy loại bảng embedding khỏi bộ lọc tham số huấn luyện, chẳng hạn bằng `nnx.All(nnx.Param, nnx.Not(nnx.PathContains('emb')))`, rồi truyền bộ lọc đó vào `nnx.grad` và `nnx.Optimizer`. Có bao nhiêu tham số được huấn luyện, và tầng đầu ra có còn thích nghi được không? Điều này cho thấy gì về sự tương tác giữa gắn kết và đóng băng?
    1. Xuất phát từ các giá trị của `lm`, hãy xây dựng một mô hình mà bảng embedding giữ cố định trong khi tầng đầu ra vẫn thích nghi được, rồi kiểm chứng cả hai tính chất sau một lần cập nhật. Mô hình đó lưu trữ bao nhiêu tham số và huấn luyện bao nhiêu tham số khi so với một mô hình `lm` huấn luyện toàn phần?

<!--en:10da8964-->
4. **Bộ nhớ tinh chỉnh.** Một mô hình ngôn ngữ có 8 tỷ tham số. Tầng đầu ra của nó là ma trận kích thước $4096 \times 128{,}256$, không gắn kết với bảng embedding. Toàn bộ trạng thái đều ở fp32 và bộ tối ưu là Adam.
    1. Trọng số, gradient và các trung bình trượt của Adam chiếm bao nhiêu byte khi mọi tham số đều được huấn luyện? Riêng trạng thái đó đã lấp đầy bao nhiêu GPU 80 GB?
    1. Hãy đóng băng mọi thứ ngoại trừ tầng đầu ra và khởi tạo bộ tối ưu chỉ trên riêng tầng đầu ra. Lúc này trạng thái bền vững chiếm bao nhiêu byte và có vừa trên một GPU 80 GB hay không?
    1. Giả sử thay vào đó một bộ tối ưu được khởi tạo trên toàn bộ tham số đã chạy một bước trước khi đóng băng rồi vẫn được giữ lại dùng tiếp. Có bao nhiêu byte vẫn còn được cấp phát và trạng thái đó có còn vừa bộ nhớ hay không?

<!--en:933ea121-->
[Thảo luận](https://d2l.discourse.group/t/36753)

<!--en:05d8b31f-->
Tham số, trạng thái và bộ nhớ<br>**cây trạng thái · tham số huấn luyện so với bộ đệm · mức sàn Adam 16 B/tham số · gắn kết trọng số · đóng băng**

<!--en:eed1a964-->
::: {.slide title="Vì sao mô hình 8B cần 128 GB ngay trước khi nạp batch cỡ 1"}

<!--en:bb0d7688-->
[Ngân sách bộ nhớ hệ thống]{.kicker}

<!--en:131071cd-->
- **Bốn bản sao độ chính xác đầy đủ ($16\text{ B/param}$):** Adam ở `fp32` lưu trữ trọng số $\mathbf{w}$ ($4\text{ B}$), gradient $\mathbf{g}$ ($4\text{ B}$), moment bậc nhất $\mathbf{m}$ ($4\text{ B}$) và moment bậc hai $\mathbf{v}$ ($4\text{ B}$).

<!--en:9050b697-->
- **Mức sàn tĩnh cho 8B tham số:** $8 \times 10^9 \times 16\text{ B} = 128\text{ GB}$, vượt quá một GPU `80 GB` trước cả khi nạp một batch đầu vào đơn lẻ.

<!--en:1412900b-->
- **Vì sao cần nắm vững cây trạng thái:** Dự toán bộ nhớ, lưu checkpoint và đóng băng tầng đều đòi hỏi theo dõi mọi tensor trong cây trạng thái.

<!--en:878e63b4-->
::: {.slide title="Ví dụ xuyên suốt: mạng MLP phần dư hai khối"}

<!--en:3332c652-->
[Xây dựng cây trạng thái]{.kicker}

<!--en:fc97bf03-->
- Ta kiểm tra phép duyệt trạng thái trên một mạng MLP phần dư nhỏ gọn ($20 \to 64 \to \text{ two } 64\text{-wide residual blocks } \to 10$) gồm 6 tầng tuyến tính và 12 tensor tham số:

<!--en:6b8d577e-->
::: {.slide title="Truy cập tham số theo đường dẫn trong cây trạng thái" except="tensorflow"}

<!--en:6a04f6f8-->
[Duyệt cây]{.kicker}

<!--en:a0b8cca7-->
- Bộ lặp toàn cây trả về từng nút lá cùng đường dẫn của nó trong cây:

<!--en:4b5543d5-->
::: {.slide title="Truy cập tham số theo đường dẫn trong cây trạng thái" only="tensorflow"}

<!--en:6a04f6f8-2-->
[Duyệt cây]{.kicker}

<!--en:a0b8cca7-2-->
- Bộ lặp toàn cây trả về từng nút lá cùng đường dẫn của nó trong cây:

<!--en:0fe480ac-->
::: {.slide title="Phân loại ba nhóm tensor trong một tầng"}

<!--en:a7113e9f-->
[Tham số so với bộ đệm]{.kicker}

<!--en:5f95cc59-->
- **Tham số:** Được bộ tối ưu cập nhật, lưu trong checkpoint và chuyển lên GPU ($\mathbf{W}, \mathbf{b}, \mathbf{g}$).

<!--en:352f0bd8-->
- **Bộ đệm đã đăng ký:** Được bộ tối ưu bỏ qua, nhưng vẫn lưu trong checkpoint và được chuyển thiết bị/ép kiểu cùng mô hình (thống kê đặc trưng $\boldsymbol{\mu}, \boldsymbol{\sigma}$, thống kê trượt của BatchNorm).

<!--en:6fcd6476-->
- **Thuộc tính thông thường:** Vô hình đối với checkpoint và thao tác chuyển thiết bị; đừng bao giờ lưu các tensor bền vững dưới dạng thuộc tính Python thông thường.

<!--en:58e03158-->
::: {.slide title="Đăng ký bộ đệm không huấn luyện trong bộ chuẩn hóa Standardizer"}

<!--en:02fa69c4-->
[Bộ đệm trong mã nguồn]{.kicker}

<!--en:b898cd1a-->
- Tầng `Standardizer` đăng ký các thống kê tập huấn luyện $\boldsymbol{\mu}$ và $\boldsymbol{\sigma}$ làm bộ đệm không huấn luyện.

<!--en:01fa7488-->
::: {.slide title="Tầng Standardizer với hai bộ đệm"}

<!--en:02fa69c4-2-->
[Bộ đệm trong mã nguồn]{.kicker}

<!--en:75c2624b-->
::: {.slide title="Checkpoint bao gồm bộ đệm; bộ tối ưu bỏ qua chúng"}

<!--en:45954bfc-->
[Lọc cây trạng thái]{.kicker}

<!--en:b6a4ccbc-->
- So sánh toàn bộ cây trạng thái với các tham số huấn luyện được xác nhận rằng `mean` và `std` đi cùng mô hình ra đĩa và lên GPU trong khi bộ tối ưu chỉ cập nhật `weight` và `bias`:

<!--en:accf2b96-->
::: {.slide title="Hạch toán số tham số và số byte trong mạng MLP phần dư"}

<!--en:692a63b4-->
[Số học bộ nhớ]{.kicker}

<!--en:ee8c291c-->
Ta có thể kiểm chứng số lượng tham số của mạng MLP phần dư bằng giải tích và quy đổi sang byte theo quy tắc 16 byte mỗi tham số của Adam ở `fp32`:

<!--en:07c7fb3a-->
| Nhóm tầng | Công thức tham số ($W + b$) | Số lượng tham số | Trạng thái Adam ở `fp32` ($16\text{ B/param}$) |

<!--en:50543dff-->
| **Tầng đầu vào (`0`)** | $20 \times 64 + 64$ | $1{,}344$ | $21{,}504\text{ B}$ |

<!--en:3411905a-->
| **Khối phần dư (`1`, `2`)** | $2 \times [2 \times (64 \times 64 + 64)]$ | $16{,}640$ | $266{,}240\text{ B}$ |

<!--en:efe3eef9-->
| **Đầu ra (`3`)** | $64 \times 10 + 10$ | $650$ | $10{,}400\text{ B}$ |

<!--en:b3fdb72e-->
| **Toàn mạng** | **12 tensor tham số** | **$18{,}634$** | **$298{,}144\text{ B}$ ($0.28\text{ MiB}$)** |

<!--en:4415c3c7-->
::: {.slide title="Kiểm chứng rằng Adam cấp phát thêm hai bản sao đầy đủ của mô hình" except="jax"}

<!--en:fb200a8b-->
[Cấp phát trạng thái bộ tối ưu]{.kicker}

<!--en:b95f62bf-->
- Adam duy trì moment trượt bậc nhất và bậc hai ($\mathbf{m}$ và $\mathbf{v}$) cho mọi tham số, cộng thêm $2 \times 18{,}634 = 37{,}268$ số thực dấu phẩy động ($8\text{ B/param}$):

<!--en:815a4e91-->
::: {.slide title="Kiểm chứng rằng Adam cấp phát thêm hai bản sao đầy đủ của mô hình" only="jax"}

<!--en:fb200a8b-2-->
[Cấp phát trạng thái bộ tối ưu]{.kicker}

<!--en:b95f62bf-2-->
- Adam duy trì moment trượt bậc nhất và bậc hai ($\mathbf{m}$ và $\mathbf{v}$) cho mọi tham số, cộng thêm $2 \times 18{,}634 = 37{,}268$ số thực dấu phẩy động ($8\text{ B/param}$):

<!--en:72fd9a33-->
::: {.slide title="Đếm tham số trừu tượng mà không cần cấp phát RAM"}

<!--en:73057fa5-->
[Thiết bị meta và truy vết kích thước]{.kicker}

<!--en:b2739b17-->
- Các framework truy vết hàm khởi tạo một cách trừu tượng chỉ dựa vào kích thước và kiểu dữ liệu – kiểm toán tầng đầu ra $525.3\text{M}$ tham số (`2.1 GB`) của Llama 3 8B với **không byte** nào được cấp phát:

<!--en:c08dfb44-->
::: {.slide title="Hiện thực hóa mô hình trên thiết bị meta sang phần cứng đích" only="pytorch"}

<!--en:b570816f-->
[Nạp checkpoint không lãng phí]{.kicker}

<!--en:3c50e318-->
- Khởi tạo trên `torch.device('meta')` rồi gọi `to_empty(device=...)` trước `load_state_dict` giúp bỏ qua bước khởi tạo ngẫu nhiên lãng phí trên CPU:

<!--en:d92628dd-->
::: {.slide title="Gắn kết trọng số: một tensor tham số trong nhiều vai trò"}

<!--en:9b492fef-->
[Tham số dùng chung]{.kicker}

<!--en:46d7d2f9-->
Các mô hình ngôn ngữ ánh xạ chỉ số token đầu vào sang vector $d$ chiều qua bảng embedding kích thước $|V| \times d$ và chiếu các vector $d$ chiều cuối cùng ngược về $|V|$ logit của token qua tầng đầu ra kích thước $|V| \times d$:

<!--en:905abeda-->
- **Hình học ngữ nghĩa dùng chung:** Gắn kết cả hai tầng vào **cùng một** tensor kích thước $|V| \times d$ giúp áp đặt biểu diễn token thống nhất và loại bỏ $|V| \times d$ tham số.

<!--en:aa609e04-->
- **Tiết kiệm bộ nhớ khổng lồ:** Trong GPT-2 bản nhỏ ($|V|=50{,}257, d=768$), bảng gắn kết chiếm $38.6\text{M}$ trên tổng số $124\text{M}$ tham số ($31\%$ toàn bộ mạng).

<!--en:63509aeb-->
::: {.slide title="Lập trình gắn kết trọng số trong mô hình ngôn ngữ thu nhỏ"}

<!--en:bd586db3-->
[Gắn kết trong mã nguồn]{.kicker}

<!--en:b4f21f95-->
- Trong `ToyLM` ($|V| = 100, d = 16$), phép chiếu đầu ra là bí danh của bảng embedding đầu vào, nên bảng chỉ được lưu trữ một lần:

<!--en:8c5021cd-->
::: {.slide title="Tensor gắn kết được khử trùng lặp và chỉ đếm một lần"}

<!--en:9616e62c-->
[Khử trùng lặp tham số]{.kicker}

<!--en:7645d4f3-->
- Trình duyệt cây khử trùng lặp vùng lưu trữ dùng chung nên bảng embedding kích thước $100 \times 16 = 1{,}600$ chỉ được đếm một lần ($1{,}872$ khi gắn kết so với $3{,}472$ khi không gắn kết):

<!--en:888bb8e1-->
::: {.slide title="Gradient từ mọi vị trí gọi cộng dồn vào tensor gắn kết"}

<!--en:27498137-->
[Quy tắc dây chuyền nhiều biến]{.kicker}

<!--en:0d6bafee-->
::: {.slide title="Đóng băng tham số cho học chuyển giao"}

<!--en:17c30c21-->
[Tối ưu hóa có chọn lọc]{.kicker}

<!--en:b0151c57-->
Khi tinh chỉnh một mạng xương sống tiền huấn luyện trên tập dữ liệu nhỏ, ta **đóng băng** trọng số mạng xương sống và chỉ huấn luyện tầng đầu ra ($650$ trong số $18{,}634$ tham số ở mạng MLP phần dư):

<!--en:7176889a-->
::: {.slide title="Sau khi đóng băng, chỉ riêng tầng đầu ra được huấn luyện" layout="tall-output"}

<!--en:17c30c21-2-->
[Tối ưu hóa có chọn lọc]{.kicker}

<!--en:5e42eb37-->
::: {.slide title="Hai cạm bẫy âm thầm khi đóng băng tham số"}

<!--en:b6d8e59a-->
[Rủi ro hệ thống khi đóng băng]{.kicker}

<!--en:40c60b82-->
- **Cạm bẫy 1:** Các moment của Adam ($8\text{ B/param}$) vẫn nằm lại trong bộ nhớ trừ khi bộ tối ưu chỉ bao phủ các tham số không bị đóng băng.

<!--en:0f1e1ab1-->
- **Cạm bẫy 2:** Ở chế độ huấn luyện, các tầng BatchNorm vẫn có thể cập nhật bộ đệm trung bình/phương sai trượt trong lượt truyền xuôi trừ khi được chuyển sang chế độ đánh giá.

<!--en:788c7409-->
::: {.slide title="Kiểm tra khái niệm: ngân sách bộ nhớ và dùng chung tham số"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:a10993aa-->
Hãy kiểm tra mức độ hiểu bài trên mô hình ngôn ngữ 8 tỷ tham số (`fp32`, Adam, tầng đầu ra kích thước $4096 \times 128{,}256 \approx 525\text{M}$ tham số):

<!--en:b616b0f0-->
1. Giả sử bạn đóng băng toàn bộ mạng xương sống 8B ngoại trừ tầng đầu ra $525\text{M}$ tham số và khởi tạo Adam chỉ trên riêng tầng đầu ra đó. Cần bao nhiêu bộ nhớ trạng thái bền vững ở `fp32`, và nó có vừa trên một GPU `80 GB` duy nhất không?

<!--en:11313ecb-->
2. Điều gì xảy ra nếu thay vào đó bạn khởi tạo Adam trên toàn bộ 8B tham số, chạy 1 bước khởi động, rồi *sau đó* mới đóng băng mạng xương sống mà không tạo lại bộ tối ưu?

<!--en:60d141fa-->
3. Nếu hai tầng dùng chung một ma trận trọng số $\mathbf{W}$ và bạn đóng băng $\mathbf{W}$ thông qua tầng embedding, liệu `self.head` có còn thích nghi được không?

<!--en:557b98b6-->
**Đáp án:**

<!--en:a4f3296c-->
1. **$\approx 38.3\text{ GB}$ (vừa trên một GPU 80 GB):** Toàn bộ 8B trọng số cần $32\text{ GB}$, trong khi gradient và các moment Adam cho tầng đầu ra $525\text{M}$ tham số chỉ cần $12 \times 0.525\text{B} = 6.3\text{ GB}$.

<!--en:3779bc16-->
2. **$\approx 98.1\text{ GB}$ (tràn bộ nhớ trên GPU 80 GB):** Adam vẫn giữ nguyên $64\text{ GB}$ bộ nhớ moment đã cấp phát ở bước 1 ($32\text{ GB weights} + 64\text{ GB moments} + 2.1\text{ GB head grad}$).

<!--en:51587e2b-->
3. **Không:** Vì `self.emb.weight` và `self.head.weight` cùng trỏ tới chính một tensor tham số duy nhất nên đóng băng một phía sẽ đóng băng cả hai vai trò.

<!--en:d2ab6585-->
::: {.slide title="Tóm tắt: tham số, trạng thái và bộ nhớ"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:a9ff9a0d-->
- **Tham số so với bộ đệm:** Cả hai đều được đưa vào checkpoint và lên GPU, trong khi bộ tối ưu chỉ cập nhật các tham số huấn luyện được.

<!--en:3d7d486a-->
- **Bộ nhớ tĩnh và đếm trên thiết bị meta:** Adam ở `fp32` tốn $16\text{ B/param}$ (`128 GB` cho mô hình 8B); thiết bị meta kiểm toán chính xác ngân sách byte mà không cần cấp phát vật lý.

<!--en:52a1af7b-->
- **Gắn kết trọng số và đóng băng:** Các tensor dùng chung chỉ được đếm một lần và cộng dồn gradient qua mọi vị trí gọi; việc đóng băng đòi hỏi lọc lại bộ tối ưu và chuyển BatchNorm sang chế độ đánh giá.
