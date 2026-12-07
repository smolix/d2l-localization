<!--en:e2043a49-->
# Định dạng số học

<!--en:ccc19a83-->
Mọi tensor trong các mô hình của chúng ta từ đầu đến giờ đều dùng số dấu phẩy động 32-bit (fp32) mà chưa đặt câu hỏi liệu mạng nơ-ron có thực sự cần nhiều bit đến thế hay không. Cắt giảm một nửa độ rộng bit mang lại lợi ích tức thì cả về bộ nhớ lẫn thông lượng: mô hình 8 tỷ tham số xuyên suốt chương này tốn 32 GB cho trọng số ở độ chính xác 32-bit nhưng chỉ tốn 16 GB ở 16-bit, đồng thời các GPU hiện đại thực hiện phép nhân ma trận 16-bit nhanh gấp ít nhất hai lần so với 32-bit. Liệu ta có thể huấn luyện ở 16 bit mà vẫn thu được cùng chất lượng mô hình không?

<!--en:389dab82-->
Không thể làm theo cách ngây thơ. Các định dạng mười sáu bit thô hơn đáng kể, mở đường cho hai kiểu lỗi âm thầm không hề ném ngoại lệ lúc chạy. Trong fp16, chỉ riêng $300^2$ đã tràn lên `inf`, làm ngập quá trình huấn luyện bằng các giá trị `inf` và NaN. Trong bf16, cộng $0.001$ vào trọng số bằng $1$ lại bị làm tròn ngược về đúng $1$, âm thầm làm đình trệ việc học ngay cả khi gradient trông hoàn toàn bình thường.

<!--en:facb2fdc-->
Mục này trình bày cách huấn luyện tin cậy ở 16 bit mà tránh được cả hai cạm bẫy trên. Mỗi tensor mang một *dtype* (định dạng số của nó), và mỗi định dạng đều đánh đổi giữa *dải động* (độ lớn cực đại và cực tiểu của các số biểu diễn được) với *độ chính xác* (khoảng cách mịn hay thô giữa hai số liền kề). *Huấn luyện độ chính xác hỗn hợp* (mixed-precision training) giữ một bản sao gốc fp32 của trọng số để các bước cập nhật gradient nhỏ li ti được tích lũy trung thực, trong khi thực hiện các phép nhân ma trận đắt đỏ và lưu trữ kích hoạt ở 16 bit, kết hợp với *thu phóng mất mát* (loss scaling) khi dùng fp16 để các gradient nhỏ không bị tràn dưới về không. Nếu như :numref:`sec_parameters` đếm số byte trên mỗi tham số thì ở đây ta kiểm soát số byte trên mỗi con số. Tiểu mục thứ hai (nâng kiểu dữ liệu và ép kiểu mô hình) là tài liệu tra cứu thực hành mà bạn có thể đọc lướt nhanh. Mọi ví dụ đều chạy được trên CPU hoặc GPU; mức tăng tốc 16-bit thực tế đòi hỏi các khối tính toán ma trận chuyên dụng trên GPU, sẽ được ta đo đạc trong :numref:`sec_use_gpu`.

<!--en:a88f1a64-->
## Định dạng dấu phẩy động

<!--en:86cc19a8-->
### Dải động và độ chính xác

<!--en:cadfff4a-->
Chỉ cần bình phương số 300 trong cả hai định dạng 16-bit cũng đủ bộc lộ hai cách rất khác nhau mà độ chính xác thấp có thể gây hại (con số 300 chẳng hề hiếm lạ bên trong mạng nơ-ron, nơi một logit chưa chuẩn hóa hoặc tổng phương sai trung gian dễ dàng đạt tới cỡ đó):

<!--en:1b3a70ab-->
MXNet chỉ hỗ trợ một phần bf16 và không thể huấn luyện trọng số bf16, nên ở đây ta làm việc với fp16 và chỉ bình phương 300 trong fp16. Nếu tính trong bf16, kết quả sẽ là 90112.

<!--en:03799ea0-->
Trong fp16 (*độ chính xác một nửa*, half precision), $300^2$ tràn thẳng lên `inf` vì giá trị hữu hạn lớn nhất của nó chỉ là 65504. Trong bf16 (brain floating point), kết quả vẫn hữu hạn (90112 thay vì 90000), nhưng đã mắc sai số làm tròn ngay từ chữ số có nghĩa thứ ba. Cả hai định dạng đều gói gọn trong 16 bit; chúng chỉ chia quỹ bit đó theo hai cách khác nhau. Mọi số dấu phẩy động chuẩn đều lưu một bit dấu $s$, phần mũ $e$ và phần định trị $t$ bit mã hóa phân số $f \in [0, 1)$, biểu diễn giá trị

<!--en:1bde83c0-->
Số bit mũ quyết định dải động (độ lớn $|x|$ lớn nhất và nhỏ nhất mà định dạng biểu diễn được), trong khi số bit định trị quyết định độ chính xác tương đối: hai số liền kề nằm giữa $1$ và $2$ cách nhau $2^{-t}$, còn giữa $2^e$ và $2^{e+1}$ cách nhau $2^{e-t}$, duy trì khoảng cách tương đối đồng đều qua mọi thang đo. Ba định dạng mà ta làm việc phân bổ quỹ bit như sau:

<!--en:1aa87e21-->
| định dạng | dấu | số mũ | phần định trị |

<!--en:c0692661-->
| fp32   | 1    | 8        | 23       |

<!--en:43191e09-->
| bf16   | 1    | 8        | 7        |

<!--en:3201724b-->
| fp16   | 1    | 5        | 10       |

<!--en:d29aceba-->
Ta thấy ngay sự đánh đổi ở đây. bf16 giữ nguyên cả 8 bit mũ của fp32 nhưng cắt phần định trị xuống còn 7 bit, mang lại trọn vẹn dải động của fp32 với độ phân giải thô hơn. fp16 làm ngược lại, giữ 10 bit định trị nhưng chỉ còn 5 bit mũ: bước chia cục bộ mịn hơn nhưng dải biểu diễn hẹp hơn nhiều. Ta có thể kiểm tra tay cả hai kết quả ở trên: với 5 bit mũ, $e$ trải trên đoạn $[-14, 15]$, giới hạn trần của fp16 ở $2^{15}(2 - 2^{-10}) = 65504$. Với 7 bit định trị, các giá trị bf16 nằm giữa $2^{16}$ và $2^{17}$ cách đều nhau một khoảng $2^9 = 512$, nên 90000 rơi vào giữa $175 \cdot 512 = 89600$ và $176 \cdot 512 = 90112$, rồi làm tròn về giá trị gần hơn là 90112.

<!--en:149abb7b-->
:numref:`fig_bg_float-formats` trực quan hóa các quỹ bit này đặt cạnh nhau (xem :numref:`sec_mdl-numerical-stability-conditioning` để tìm hiểu sâu hơn về số học dấu phẩy động chuẩn IEEE).

<!--en:69f19240-->
![Bố cục bit của các định dạng trong bảng, căn thẳng hàng tại bit dấu để thanh dài hơn biểu thị nhiều bit hơn: bf16 giữ nguyên phần mũ 8-bit của fp32, còn fp16 và bf16 chia cùng 16 bit theo hai hướng trái ngược nhau.](../img/bg-float-formats.svg)

<!--en:0b37d631-->
Ta có thể truy vấn giới hạn số học chính xác của từng định dạng qua `finfo`, tập trung vào ba trường: `max` (giá trị hữu hạn lớn nhất), `tiny` (giá trị dương *chuẩn* nhỏ nhất) và `eps` (khoảng cách $2^{-t}$ ngay phía trên 1). Dưới ngưỡng `tiny`, khi số mũ chạm đáy, định dạng giảm dần độ chính xác một cách êm ái qua các số *dưới chuẩn* (subnormal) cách đều nhau xuống tới không: trong fp16, chúng là các bội số của $2^{-24}$, nên một giá trị cỡ $3 \times 10^{-5}$ vẫn giữ được 9 bit có nghĩa, trong khi giá trị cỡ $10^{-7}$ chỉ còn giữ được đúng một bit.

<!--en:8f3901aa-->
`mnp.finfo` gọi giá trị chuẩn nhỏ nhất là `smallest_normal` thay vì `tiny`. Với bf16 (không xuất hiện trong ô mã), ba thông số lần lượt là `max` bằng $3.39 \times 10^{38}$, `tiny` bằng $1.18 \times 10^{-38}$ và `eps` bằng $2^{-7} \approx 0.0078$.

<!--en:b1df3d91-->
TensorFlow không có hàm `finfo` riêng cho bf16. Các con số này được lấy từ `ml_dtypes`, gói thư viện nhỏ định nghĩa kiểu bf16 mà TensorFlow sử dụng.

<!--en:41b1e754-->
Vì bf16 dùng chung phần mũ 8-bit với fp32, nó có cùng ngưỡng `tiny` và gần như cùng ngưỡng `max` với fp32, trong khi `eps` ở mức $0.0078$ cung cấp độ chính xác khoảng hai đến ba chữ số thập phân. fp16 phân giải được ba đến bốn chữ số thập phân, nhưng tràn số ngay trên 65504, rơi vào vùng dưới chuẩn dưới $6.1 \times 10^{-5}$ và không thể biểu diễn bất kỳ số dương nào nhỏ hơn $2^{-24} \approx 6.0 \times 10^{-8}$. Sự thiếu hụt nào gây hại cho học sâu nhiều hơn? Kích hoạt và gradient thường xuyên trải rộng qua nhiều bậc độ lớn; việc cạn dải động sẽ biến các con số thành `inf` hoặc số không một cách thảm khốc, trong khi độ chính xác hơi thô hơn chỉ đưa thêm nhiễu làm tròn nhẹ. Đó là lý do bf16 đã trở thành định dạng huấn luyện 16-bit mặc định trên phần cứng hiện đại, nhường fp16 chủ yếu cho các thế hệ GPU cũ hơn và tác vụ suy luận.

<!--en:b1be5b05-->
### Làm tròn các bước cập nhật nhỏ

<!--en:89914b9b-->
Nơi mà lưới chia thô của bf16 *thực sự* gây hại chính là bước cập nhật tham số. Một bước hạ gradient đơn lẻ dịch chuyển trọng số đi $\eta g$, thường chỉ bằng $10^{-3}$ hoặc nhỏ hơn so với độ lớn của chính trọng số đó. Theo quy tắc làm tròn tới số gần nhất, mọi bước nhảy nhỏ hơn một nửa khoảng cách lưới cục bộ đều biến mất hoàn toàn. Dưới đây ta cộng $10^{-3}$ và $10^{-4}$ vào trọng số bằng $1$ trong từng định dạng:

<!--en:a6e8a227-->
Với bf16 (không có trong ô mã), cả hai tổng đều cho kết quả `1.0000000`.

<!--en:cfd77475-->
Trong fp32, cả hai lượng tăng đều được ghi nhận trọn vẹn. Trong bf16, có khoảng cách lưới quanh 1 là $2^{-7} \approx 0.0078$, cả hai phép cộng đều làm tròn ngược về đúng 1, khiến trọng số bị đóng băng hoàn toàn. Trong fp16 (khoảng cách lưới $2^{-10} \approx 0.00098$), bước nhảy $10^{-3}$ còn sống sót (được làm tròn thành một nấc lưới) trong khi $10^{-4}$ biến mất. :numref:`fig_bg_update-swamping` vẽ cả hai lưới trên cùng một tỷ lệ: một bước cập nhật chỉ được ghi nhận nếu nó đẩy trọng số đi xa hơn nửa khoảng cách lưới. Do đó, lưu trữ trọng số trực tiếp ở 16 bit có thể làm quá trình tối ưu dậm chân tại chỗ ngay cả khi mọi gradient đều chính xác; đó là lý do huấn luyện luôn giữ bản sao trọng số gốc ở fp32.

<!--en:4b821142-->
![Lưới bf16 (trên) và lưới fp16 (dưới) quanh trọng số bằng 1, vẽ trên cùng một thang đo. Vùng tô đậm chứa các giá trị bị làm tròn ngược về 1; vùng này vươn ra nửa khoảng cách lưới về mỗi phía, và khoảng cách lưới phía dưới 1 bằng một nửa khoảng cách lưới phía trên 1. Trong bf16, giá trị cập nhật $1 + 10^{-3}$ nằm trọn trong vùng tô đậm nên bị triệt tiêu. Trong fp16, nó vượt ra ngoài và làm tròn lên điểm lưới kế tiếp là $1 + 2^{-10}$.](../img/bg-update-swamping.svg)

<!--en:5ed0c3f8-->
## Nâng kiểu dữ liệu và ép kiểu mô hình

<!--en:e2b34395-->
### Nâng kiểu dữ liệu

<!--en:c3d1eb2d-->
Kiểu dữ liệu nào sẽ thu được khi một biểu thức kết hợp các toán hạng không cùng kiểu? Chúng ta thử cộng một tensor fp16 với một tensor fp32, một số thực dấu phẩy động của Python và một tensor số nguyên:

<!--en:631308e1-->
Kết hợp hai tensor dấu phẩy động sẽ nâng kiểu lên định dạng rộng hơn (và fp16 + bf16 được nâng lên fp32), vì vậy chỉ một tensor fp32 lạc vào cũng âm thầm nâng toàn bộ phép tính 16-bit phía sau lên fp32. Các hằng số thực của Python và tensor số nguyên không làm nâng kiểu của tensor dấu phẩy động.

<!--en:1653e4aa-->
TensorFlow không bao giờ tự động nâng kiểu giữa các dtype khác nhau của tensor: việc kết hợp fp16 và fp32 sẽ phát sinh lỗi `InvalidArgumentError` trừ khi được chuyển đổi tường minh bằng `tf.cast`.

<!--en:cb7a9569-->
### Ép kiểu mô hình

<!--en:67db367f-->
Vì các tham số chỉ là những tensor, chúng ta có thể ép kiểu toàn bộ mô hình sang 16 bit. Xuyên suốt mục này, ta sử dụng mạng MLP trên Fashion-MNIST từ :numref:`sec_mlp-implementation`: 784 đầu vào, một tầng ẩn ReLU 256 đơn vị và 10 đầu ra, với trọng số khởi tạo theo $\mathcal{N}(0, 0.01^2)$ và hệ số điều chỉnh bằng không (203 530 tham số chiếm 814 120 byte ở định dạng fp32).

<!--en:78dbf419-->
`net.cast('float16')` ép kiểu tất cả tham số trong cây khối; dữ liệu đầu vào cũng phải được ép kiểu cho khớp.

<!--en:b5cae599-->
`net.to(dtype)` (hoặc `net.bfloat16()`) ép kiểu toàn bộ tham số và bộ đệm; các tầng sẽ từ chối đầu vào có kiểu dữ liệu không khớp với trọng số của chúng.

<!--en:746729d6-->
Truyền `dtype='bfloat16'` lúc khởi tạo sẽ đặt cả `variable_dtype` lẫn `compute_dtype` trên từng tầng Keras, tự động ép kiểu đầu vào khi gọi hàm.

<!--en:0ffd0454-->
Các tầng Flax NNX tách biệt kiểu lưu trữ (`param_dtype`, mặc định là fp32) với kiểu tính toán (`dtype`). Ánh xạ `.astype(jnp.bfloat16)` lên `nnx.Param` sẽ ép kiểu các trọng số được lưu trữ.

<!--en:2712a7d2-->
Ép kiểu giúp giảm một nửa bộ nhớ tham số ngay lập tức, dù các framework xử lý khác nhau ở việc mô hình 16-bit sẽ tự động ép kiểu đầu vào fp32 hay từ chối do lệch kiểu dữ liệu.

<!--en:1e386f60-->
Khi *suy luận*, ép kiểu một mô hình đã huấn luyện sang 16 bit lập tức giảm một nửa dung lượng trọng số (với điều kiện đã kiểm chứng rằng độ chính xác trên tác vụ vẫn được đảm bảo). Tuy nhiên, khi *huấn luyện*, trọng số thuần 16-bit sẽ rơi thẳng vào bẫy làm tròn các cập nhật nhỏ mà ta vừa thấy, điều sẽ được xác nhận bằng thực nghiệm ngay dưới đây.

<!--en:cc92e612-->
## Huấn luyện độ chính xác hỗn hợp

<!--en:edcc5a6f-->
### Trọng số gốc và tính toán 16-bit

<!--en:b73cffcb-->
Dường như chúng ta đang đứng trước một thế tiến thoái lưỡng nan: cập nhật trọng số đáng tin cậy đòi hỏi lưu trữ 32-bit, nhưng tăng tốc phần cứng lại nằm ở số học 16-bit. *Huấn luyện độ chính xác hỗn hợp* :cite:`Micikevicius.Narang.Alben.ea.2018` giải quyết mâu thuẫn này bằng cách tách rời lưu trữ tham số khỏi tính toán. Ta giữ *trọng số gốc* (master weights) ở fp32 để mọi lượng cập nhật nhỏ đều được tích lũy chính xác, ép kiểu chúng sang 16 bit cho các phép nhân ma trận nặng về tính toán cùng các kích hoạt ở lượt truyền xuôi và truyền ngược, đồng thời giữ các phép thu gọn nhạy cảm như hàm mất mát ở fp32. :numref:`fig_bg_amp-loop` tóm tắt một bước huấn luyện đơn lẻ.

<!--en:5dd1d066-->
![Một bước huấn luyện độ chính xác hỗn hợp: trọng số gốc fp32 được ép kiểu sang bf16 cho lượt truyền xuôi để tạo ra các kích hoạt bf16; mất mát được tính ở fp32; lượt truyền ngược sinh ra các gradient, và bộ tối ưu áp dụng chúng lên trọng số gốc fp32. Với fp16, mất mát còn được nhân phóng đại trước lượt truyền ngược và gradient được chia thu nhỏ trở lại trước khi cập nhật.](../img/bg-amp-loop.svg)

<!--en:b02a9f42-->
Ta ép kiểu mạng sang fp16 (`net.cast('float16')`) và truyền `multi_precision=True` cho bộ tối ưu để nó duy trì nội bộ các trọng số gốc fp32.

<!--en:d7722fe6-->
`torch.autocast` giữ nguyên tham số ở fp32 và tự động ép kiểu các phép toán phù hợp (nhân ma trận, tích chập) sang 16 bit trong khi vẫn giữ các phép thu gọn và hàm mất mát ở fp32.

<!--en:26e4ff12-->
Khởi tạo mô hình dưới chính sách toàn cục `'mixed_bfloat16'` sẽ cấp cho mọi tầng `variable_dtype` ở fp32 và `compute_dtype` ở bf16.

<!--en:36fb72b5-->
Khởi tạo các tầng NNX với `dtype=jnp.bfloat16` (để `param_dtype` ở mặc định fp32) sẽ lưu trữ trọng số gốc ở fp32 và tính toán các lượt truyền xuôi ở bf16.

<!--en:14102884-->
### Huấn luyện ở fp32 và ở 16 bit

<!--en:2e2724c9-->
Số học 16-bit ảnh hưởng đến quá trình tối ưu hóa đến mức nào, và chuyện gì sẽ xảy ra khi ta bỏ bản sao gốc fp32? Dưới đây, chúng ta huấn luyện mạng MLP ba lần bằng SGD thuần túy trên các minibatch Fashion-MNIST gồm 256 ảnh: fp32 toàn phần, trọng số thuần bf16 (không có bản sao gốc fp32) và độ chính xác hỗn hợp. Cả ba lần chạy đều xuất phát từ cùng trọng số ngẫu nhiên và tiêu thụ chính xác cùng các minibatch theo đúng một thứ tự.

<!--en:0f6313cc-->
Hãy lưu ý tốc độ học: ta đặt $\eta = 0.01$ (bằng một phần mười tốc độ dùng trong :numref:`sec_mlp-implementation`) và chạy trong 1000 bước (khoảng bốn epoch). Phân tích làm tròn trước đó giải thích vì sao $\eta$ lại ảnh hưởng mạnh đến vậy: một lượng cập nhật $\eta g$ sẽ biến mất bất cứ khi nào nó nhỏ hơn một nửa khoảng cách lưới bf16 cục bộ, nên tốc độ học càng nhỏ thì càng đánh mất nhiều cập nhật. Tốc độ học nhỏ không phải là thiết lập giả tạo. Mọi quá trình huấn luyện thực tế đều tiến tới vùng này một khi tốc độ học suy giảm. Ngay trước khi huấn luyện, ta sẽ đo xem bao nhiêu phần bị đánh mất ở từng mức trong hai tốc độ học đó.

<!--en:15c4aa5e-->
Với các minibatch huấn luyện và một lát cắt kiểm định gồm 1024 ảnh được nạp sẵn vào bộ nhớ, hàm `train` chạy $1{,}000$ bước SGD ở $\eta = 0.01$ rồi trả về mất mát theo từng bước cùng độ chính xác kiểm định cuối cùng:

<!--en:630d971c-->
Một chi tiết lập trình trong `train` là thói quen hệ thống rất tốt bất kể độ chính xác số học nào: ta giữ các tensor mất mát của từng bước nằm trên thiết bị suốt vòng lặp và chỉ chuyển chúng sang số thực Python một lần ở cuối, nhờ đó tránh được việc nghẽn đồng bộ hóa CPU–GPU ở mọi bước đơn lẻ (:numref:`sec_use_gpu`).

<!--en:826ab51d-->
Vì MXNet không thể huấn luyện trực tiếp trọng số bf16, hàm `bf16_round` làm tròn trọng số fp32 về phần định trị 7-bit của bf16 sau mỗi bước, trong khi lần chạy độ chính xác hỗn hợp sử dụng fp16 với `multi_precision=True`.

<!--en:3c56a48e-->
Trước khi huấn luyện, chúng ta kiểm tra lập luận làm tròn trên minibatch đầu tiên. Trong số các lượng cập nhật khác không $\eta g$ ở tầng đầu tiên tại thời điểm khởi tạo, tỷ lệ bao nhiêu sẽ bị lưu trữ bf16 làm tròn mất ở $\eta = 0.01$ và ở $\eta = 0.1$, đồng thời các cập nhật bị mất đó chiếm bao nhiêu phần trong tổng độ lớn cập nhật?

<!--en:e3227b36-->
Ở $\eta = 0.01$, khoảng chín phần mười số cập nhật bị làm tròn mất, và chúng mang khoảng bốn phần năm tổng độ lớn cập nhật (phần "mass" trong kết quả in ra): phần lớn bước cập nhật gradient không bao giờ chạm tới trọng số. Ở $\eta = 0.1$, khoảng một nửa số cập nhật vẫn bị mất, nhưng đó là những cập nhật nhỏ và chỉ chiếm khoảng 15% tổng độ lớn. Khi ấy phần lớn bước cập nhật vẫn được ghi nhận, khiến lỗi này ẩn mình cho đến khi tốc độ học suy giảm. Bây giờ ta huấn luyện cả ba biến thể ở $\eta = 0.01$.

<!--en:a0e135f0-->
Đường cong mất mát của fp32 và độ chính xác hỗn hợp hầu như nằm chồng khít lên nhau, với độ chính xác kiểm định khớp nhau trong khoảng một điểm phần trăm. Ngược lại, trọng số thuần bf16 tụt lại phía sau ngay trong trăm bước đầu tiên: sau 1000 bước, mất mát của nó chỉ đạt khoảng 1.15 so với 0.85, và độ chính xác kiểm định theo sau ở mức khoảng 64% so với 68%. Đúng như thí nghiệm vô hướng đã dự đoán, việc lưu trữ trọng số trực tiếp ở bf16 đã làm tròn mất hầu hết các cập nhật ở tầng đầu tiên, trong khi độ chính xác hỗn hợp áp dụng chúng nguyên vẹn lên trọng số gốc fp32. Không lần chạy nào trong ba lần được huấn luyện đến khi hội tụ; điều quan trọng là phép so sánh công bằng trên dữ liệu và số bước hoàn toàn giống nhau.

<!--en:24829a89-->
Lưu ý hai điểm quan trọng về những gì độ chính xác hỗn hợp mang lại và không mang lại. Thứ nhất, ta không thấy sự tăng tốc thời gian thực trên một mạng MLP nhỏ chạy bằng CPU; khả năng tăng tốc 16-bit đến từ các nhân tensor chuyên dụng trên GPU khi xử lý những phép nhân ma trận lớn, điều ta sẽ đo kiểm trong :numref:`subsec_async_dispatch`. Thứ hai, độ chính xác hỗn hợp *không* thu nhỏ mức sàn bộ nhớ tĩnh trên mỗi tham số ở :numref:`sec_parameters`, bởi trọng số gốc và các moment của bộ tối ưu vẫn nằm ở fp32. Mức dung lượng 16 GB ở phần mở đầu áp dụng cho mô hình 8B được ép kiểu để *suy luận*; còn trong quá trình *huấn luyện*, độ chính xác hỗn hợp tiết kiệm bộ nhớ kích hoạt (giảm một nửa lượng kích hoạt 16-bit phải lưu) và thời gian nhân ma trận.

<!--en:734dcac4-->
Trong MXNet, lần chạy độ chính xác hỗn hợp ở trên tính toán bằng fp16 thay vì bf16 và huấn luyện mà không có co giãn mất mát. Tiểu mục tiếp theo sẽ đo lường tác động của fp16 lên gradient của mạng này và giải thích khi nào cần co giãn mất mát.

<!--en:f22f8c6a-->
### Co giãn mất mát cho fp16

<!--en:d25bafc9-->
Với bf16, chỉ cần trọng số gốc là công thức đã hoàn chỉnh. Tuy nhiên với fp16, dải số mũ hẹp của nó tạo ra mối nguy thứ hai ở đầu dưới: các gradient nhỏ bị *tràn dưới* (underflow). Các độ lớn nhỏ hơn $2^{-14} \approx 6.1 \times 10^{-5}$ rơi vào vùng số dưới chuẩn và đánh mất các bit có nghĩa, còn bất kỳ giá trị nào nhỏ hơn một nửa số dưới chuẩn nhỏ nhất ($\approx 3 \times 10^{-8}$) đều bị làm tròn thẳng về không. Một gradient có độ lớn $10^{-8}$ sẽ biến mất trong fp16, nhưng nhân nó với $2^{16}$ sẽ nâng nó lên vùng số chuẩn một cách an toàn:

<!--en:ca471153-->
Trong thực tế, các gradient cực nhỏ phổ biến đến mức nào? Dưới đây ta tính gradient fp32 ở tầng đầu tiên của mạng MLP trên minibatch thứ nhất và đo xem bao nhiêu phần của các phần tử khác không rơi vào vùng dưới chuẩn hoặc bằng không của fp16, cả khi chưa co giãn lẫn khi được nhân với hệ số $2^{16}$:

<!--en:216f4fab-->
Khoảng một phần ba số gradient khác không ở tầng đầu tiên rơi vào dải dưới chuẩn của fp16, và khoảng hai phần nghìn bị tràn dưới thẳng về không. Trên mạng MLP nhỏ này tác động khá nhẹ vì chỉ những phần tử nhỏ nhất mới biến mất; thực tế rất khó dựng một mô hình đồ chơi mà fp16 thất bại hoàn toàn còn co giãn mất mát cứu được nó. Hiện tượng tràn dưới nghiêm trọng đánh vào các mô hình lớn và sâu, nơi mất mát được lấy trung bình qua nhiều token hoặc điểm ảnh và gradient suy yếu dần qua hàng chục tầng: :citet:`Micikevicius.Narang.Alben.ea.2018` nhận thấy rằng dù một số bộ phân loại ImageNet huấn luyện ổn thỏa với fp16 không co giãn, một bộ phát hiện vật thể đã phân kỳ và một mô hình ngôn ngữ hồi tiếp cỡ lớn chỉ đạt được độ chính xác ngang fp32 sau khi bật co giãn mất mát.

<!--en:b7601f70-->
Nhân các gradient với $2^{16}$ giúp loại bỏ toàn bộ phần tử dưới chuẩn mà vẫn nằm thấp hơn nhiều so với trần tràn số 65 504 của fp16. Đó chính là bản chất của *co giãn mất mát*: trước lượt truyền ngược, nhân giá trị mất mát vô hướng với một hằng số lớn $S$. Nhờ tính tuyến tính của phép lấy đạo hàm, mọi gradient trung gian đều được dịch lên theo hệ số $S$ trong suốt quá trình lan truyền ngược. Trước khi bộ tối ưu thực hiện bước cập nhật, ta chia các gradient ngược lại cho $S$ ở fp32, nơi các giá trị cực nhỏ được biểu diễn trung thực, giữ cho bước cập nhật tham số về mặt toán học hoàn toàn không đổi trong khi vẫn đưa các gradient fp16 trung gian thoát khỏi vùng tràn dưới.

<!--en:03953dc7-->
Chọn $S$ cố định rất dễ gãy đổ: quá nhỏ thì gradient bị tràn dưới, quá lớn thì các gradient lớn bị tràn trên thành `inf`. *Co giãn mất mát động* (dynamic loss scaling) tự động hóa lựa chọn này: bắt đầu với $S$ lớn, kiểm tra gradient ở mọi bước, và bất cứ khi nào xuất hiện `inf` hoặc NaN thì bỏ qua bước cập nhật của bộ tối ưu rồi giảm một nửa $S$; sau một chuỗi các bước sạch liên tiếp, nhân đôi $S$ để bám sát đỉnh dải biểu diễn của fp16. :numref:`fig_bg_loss-scaling` minh họa một bước của vòng lặp này.

<!--en:a1d50e83-->
![Một bước co giãn mất mát động. Mất mát được nhân với $S$, lượt truyền ngược chạy ở fp16, rồi các gradient được chia cho $S$ ở fp32. Nếu tất cả đều hữu hạn, bộ tối ưu thực hiện bước cập nhật, và $S$ được nhân đôi sau một chuỗi các bước như vậy. Nếu có bất kỳ phần tử nào là `inf` hoặc NaN, bước cập nhật bị bỏ qua và $S$ giảm đi một nửa.](../img/bg-loss-scaling.svg)

<!--en:ecadaad3-->
`Trainer` của Gluon không cung cấp bộ co giãn mất mát tự động; nếu huấn luyện ở fp16, hãy nhân mất mát với $S$ trước lượt truyền ngược và chia gradient cho $S$ trước khi bộ tối ưu cập nhật.

<!--en:e7b1f7ed-->
Optax không cung cấp bộ co giãn mất mát tự động (JAX chủ yếu nhắm tới TPU và các GPU hiện đại hỗ trợ bf16 nguyên bản); nếu huấn luyện ở fp16, hãy nhân mất mát với $S$ trước lượt truyền ngược và chia gradient cho $S$ trước khi bộ tối ưu cập nhật.

<!--en:06e204d0-->
`torch.amp.GradScaler` tự động hóa co giãn mất mát động cùng `autocast` ở fp16:

<!--en:47632e7d-->
`tf.keras.mixed_precision.LossScaleOptimizer` bọc quanh một bộ tối ưu để nhân tỷ lệ mất mát cũng như hoàn nguyên tỷ lệ và kiểm tra gradient dưới chính sách `'mixed_float16'`:

<!--en:e2449b05-->
Hệ quả là trên phần cứng hiện đại hỗ trợ bf16 nguyên bản (các GPU đời mới, TPU và CPU máy chủ), độ chính xác hỗn hợp bf16 không cần co giãn mất mát là công thức tiêu chuẩn; còn fp16 kèm co giãn mất mát động vẫn giữ vai trò thiết yếu trên các GPU đời cũ.

<!--en:b84ad983-->
Một tính năng phần cứng cuối cùng giúp tăng tốc các mô hình fp32 mà không hề thay đổi dtype của bất kỳ tensor nào. Bắt đầu từ kiến trúc Ampere của NVIDIA, các phép nhân ma trận fp32 có thể chạy trên nhân tensor ở chế độ *tf32*: đầu vào được cắt gọn về phần định trị 10-bit của fp16 trong khi vẫn giữ số mũ 8-bit của fp32, còn các tích vô hướng được tích lũy ở fp32 đầy đủ, mang lại mức tăng tốc đáng kể trong khi vẫn khớp với fp32 nghiêm ngặt tới ba hoặc bốn chữ số có nghĩa.

<!--en:28a4867a-->
MXNet bật sẵn tf32 theo mặc định trên các GPU được hỗ trợ (điều khiển qua `NVIDIA_TF32_OVERRIDE=0`).

<!--en:94513602-->
TensorFlow bật sẵn tf32 theo mặc định trên các GPU được hỗ trợ (điều khiển qua `tf.config.experimental.enable_tensor_float_32_execution(False)`).

<!--en:19618544-->
JAX bật sẵn tf32 theo mặc định trên các GPU được hỗ trợ (điều khiển qua `jax.default_matmul_precision('float32')`).

<!--en:c220008e-->
PyTorch mặc định dùng phép nhân ma trận fp32 nghiêm ngặt; `torch.set_float32_matmul_precision('high')` (:numref:`sec_use_gpu`) sẽ bật tf32.

<!--en:c276086f-->
## Dạng lỗi số học

<!--en:eee5ba43-->
Ba mối nguy cụ thể giải thích cho đại đa số lỗi số học trong mã nguồn 16-bit: một phép tràn số trên ở phía trước phát lộ thành NaN ở phía sau, một hàm mũ chưa dịch chuyển bị bùng nổ trước khi hàm logarit cuối cùng kịp thu nhỏ nó lại, và một phép thu gọn dài ngừng tăng trưởng một khi từng số hạng riêng lẻ rơi xuống dưới ngưỡng làm tròn của biến tích lũy.

<!--en:36f7cf6d-->
### Từ tràn số trên đến NaN

<!--en:53cc5294-->
Mất mát mang giá trị NaN hiếm khi là nguyên nhân gốc rễ: nó thường là hệ lụy của một lần tràn số trên thành `inf` trước đó, bởi các phép toán vô định như `inf - inf` hay `inf / inf` sẽ sinh ra NaN:

<!--en:2bc98b26-->
Lần tràn số ban đầu đó có thể xảy ra từ nhiều tầng phía trước, trước khi NaN chạm tới hàm mất mát, và một khi chỉ một lần cập nhật tham số mang giá trị NaN thì mọi bước kế tiếp đều bị nhiễm độc. Bất cứ khi nào mất mát biến thành NaN, hãy kiểm tra miền giá trị trước tiên (có phép toán nào đang chạy ở fp16 gần chạm trần 65 504 của nó hay không?) trước khi đổ lỗi cho tốc độ học hay kiến trúc mạng.

<!--en:226bcd8d-->
Để dừng ngay lập tức tại phép toán đầu tiên sinh ra `inf` hoặc NaN trong lúc gỡ lỗi, hãy bật `tf.debugging.enable_check_numerics()`.

<!--en:df7541ec-->
Để dừng ngay lập tức tại phép toán đầu tiên sinh ra `inf` hoặc NaN trong lúc gỡ lỗi, hãy bật `jax.config.update('jax_debug_nans', True)`.

<!--en:d01706d3-->
### Log-sum-exp

<!--en:16493783-->
Entropy chéo kèm softmax đòi hỏi tính $\log \sum_i \exp(x_i)$. Tính trực tiếp biểu thức đó theo đúng nghĩa đen sẽ gây tràn số trên ở fp16 ngay cả khi đáp số cuối cùng rất nhỏ:

<!--en:69bb28de-->
Mặc dù đáp số thực sự chỉ ở mức khiêm tốn 12.4, số hạng trung gian $e^{12} \approx 163{,}000$ dễ dàng vượt quá giới hạn 65 504 của fp16. Cách khắc phục chính là phép dịch chuyển chính xác mà ta đã giới thiệu trong :numref:`subsec_softmax-implementation-revisited`: trừ đi phần tử lớn nhất $m = \max_i x_i$ trước khi lấy hàm mũ rồi cộng trả lại $m$ sau đó,

<!--en:4e5bdd13-->
Mọi số mũ ở vế phải đều không dương nên không thể xảy ra tràn số trên, đồng thời số hạng lớn nhất bằng đúng $e^0 = 1$, ngăn được hiện tượng tràn dưới về $\log 0$. Trong thực tế, bạn hiếm khi phải tự lập trình phép dịch chuyển này: các hàm log-softmax và entropy chéo có sẵn đều tự động áp dụng nó.

<!--en:a770a33b-->
### Tích lũy ở fp32

<!--en:00adeb21-->
Các tổng dài được tích lũy ở 16 bit sẽ âm thầm chững lại: một khi tổng chạy lớn đến mức nhất định, mỗi số hạng nhỏ cộng thêm sẽ rơi xuống dưới một nửa bước lưới cục bộ và bị làm tròn về không. Dưới đây ta cộng $2^{-10}$ (được biểu diễn *chính xác* trong fp16) 4096 lần vào một biến tích lũy fp16 so với một biến tích lũy fp32:

<!--en:4a20d599-->
Tổng chính xác là 4, giá trị mà biến tích lũy fp32 tính trúng phóc. Biến tích lũy fp16 lại đóng băng ở mức 2 sau 2048 bước: giữa 2 và 4, các giá trị fp16 liền kề cách nhau $2^{-9}$, nên $2 + 2^{-10}$ rơi đúng vào trung điểm và quy tắc làm tròn về số chẵn gần nhất kéo nó ngược về 2 mãi mãi. Trung bình theo batch, tổng mất mát cả epoch và phép tính phương sai trong các tầng chuẩn hóa đều chung mối nguy này, đó là lý do các chính sách độ chính xác hỗn hợp luôn giữ phép thu gọn và chuẩn hóa ở fp32, và bất kỳ phép thu gọn tùy chỉnh nào trên các tensor 16-bit cũng nên tích lũy ở fp32.

<!--en:d7f562b9-->
Cả ba dạng lỗi đều bắt nguồn từ cùng một gốc rễ: một đại lượng trung gian vượt quá dải biểu diễn hoặc độ chính xác của định dạng 16-bit ngay cả khi kết quả cuối cùng nằm gọn trong phạm vi cho phép. Cũng cần nhớ rằng độ chính xác hỗn hợp và tf32 vốn được thiết kế để thay đổi các bit thấp nhất của phép toán số học, nên chúng sẽ không bao giờ khớp từng bit với fp32 thuần túy. Khi nào các lần chạy *có thể* lặp lại khớp từng bit và làm thế nào để đạt được điều đó chính là trọng tâm của :numref:`sec_repro`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:1306b986-->
Các định dạng dấu phẩy động đánh đổi giữa dải động (số bit mũ) và độ chính xác (số bit định trị): fp16 cho bước chia cục bộ mịn hơn nhưng dải biểu diễn hẹp (tràn trên khi vượt quá 65 504 và tràn dưới với các gradient cực nhỏ), trong khi bf16 giữ trọn số mũ 8-bit của fp32 với độ chính xác chỉ khoảng hai đến ba chữ số thập phân. Lưu trữ trọng số trực tiếp ở 16 bit làm tròn mất các cập nhật gradient nhỏ và khiến quá trình huấn luyện chững lại; vì thế huấn luyện độ chính xác hỗn hợp giữ trọng số gốc ở fp32 trong khi chạy phép nhân ma trận và lưu kích hoạt ở 16 bit, đạt độ chính xác ngang fp32 trên mạng MLP Fashion-MNIST nơi trọng số thuần bf16 bị tụt lại. Với fp16, co giãn mất mát động nâng các gradient thoát khỏi vùng dưới chuẩn và tràn dưới trong quá trình lan truyền ngược; bf16 hoàn toàn không cần bước này. Cuối cùng, hãy bảo vệ mã nguồn độ chính xác thấp khỏi lỗi NaN do tràn số bằng cách sử dụng phép tính log-sum-exp có dịch chuyển và biến tích lũy fp32 cho các phép thu gọn dài cùng các tầng chuẩn hóa.

<!--en:2294243a-->
## Bài tập

<!--en:cbbfb276-->
1. **Bộ nhớ độ chính xác hỗn hợp.** Huấn luyện với Adam ở fp32 lưu trữ 16 byte trên mỗi tham số (:numref:`sec_parameters`). Giả sử hàm `train` dùng Adam thay cho SGD.
    1. Công thức độ chính xác hỗn hợp trong framework của bạn lưu trữ trọng số, gradient và các trung bình trượt của Adam giữa các bước ở kiểu dữ liệu nào? Độ chính xác hỗn hợp có làm giảm số byte trên mỗi tham số hay không?
    1. Hãy tính các kích hoạt được lưu bao gồm đầu vào của mỗi tầng tuyến tính và các logit. Đối với mạng MLP của `train`, hãy quy đổi số lượng trên mỗi mẫu sang số byte ở fp32 và ở định dạng 16-bit mà `train` sử dụng. Tại kích thước batch bằng bao nhiêu thì lượng bộ nhớ kích hoạt tiết kiệm được bằng đúng trạng thái huấn luyện bền vững của mạng MLP này?

<!--en:1619a51c-->
2. **Co giãn mất mát khi tràn số.** Dưới cơ chế co giãn mất mát động (:numref:`subsec_loss_scaling`), một bước có gradient sau khi hoàn nguyên tỷ lệ chứa `inf` hoặc NaN sẽ bị bỏ qua và hệ số tỷ lệ bị chia đôi. Sau $N$ bước sạch liên tiếp, hệ số tỷ lệ được nhân đôi.
    1. Một bước bị bỏ qua phải giữ nguyên không chạm tới các trung bình trượt của Adam. Hãy giải thích chuyện gì sẽ xảy ra nếu bước đó vẫn cập nhật chúng bằng gradient không hữu hạn, và chuyện gì sẽ xảy ra nếu nó cập nhật chúng sau khi thay các phần tử không hữu hạn bằng số không.
    1. Hãy giải thích vì sao hệ số tỷ lệ phải tăng trở lại sau một chuỗi bước sạch thay vì chỉ giảm dần.
    1. Giả sử mọi bước đều bị tràn số khi hệ số tỷ lệ vượt quá một ngưỡng cố định và không bước nào bị tràn số khi nằm dưới ngưỡng đó. Một khi hệ số tỷ lệ đã ổn định, tỷ lệ số bước bị bỏ qua theo hàm của $N$ là bao nhiêu? Nếu bỏ giả định ngưỡng cố định, việc chọn $N$ lớn hơn sẽ phải trả giá bằng điều gì?

<!--en:75c0bf01-->
3. [code] **Chuẩn hóa ở fp16.** Các công thức độ chính xác hỗn hợp luôn chạy tầng chuẩn hóa ở fp32. Để hiểu vì sao, hãy xét RMSNorm với hệ số khuếch đại đặt bằng một (:numref:`sec_custom_layer` lập trình tầng này dưới dạng một mô-đun). Tầng này co giãn lại một hàng đầu vào $\mathbf{x}$ có độ rộng $d$ theo căn trung bình bình phương của nó,

   $$\frac{\mathbf{x}}{\sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}},$$

   trong đó hằng số nhỏ $\epsilon$ giúp tránh phép chia cho không. Hãy tính biểu thức này hoàn toàn ở fp16 cho một batch gồm 64 hàng có độ rộng $d = 1024$ mà các phần tử có độ lệch chuẩn khoảng 100.
    1. Đại lượng trung gian nào trở thành `inf` đầu tiên, và tầng này trả về giá trị gì cho các hàng bị ảnh hưởng?
    1. Giả sử các bình phương được tính chính xác. Tại độ lệch chuẩn đầu vào bằng bao nhiêu thì trung bình của chúng vượt quá giá trị cực đại của fp16, và tại độ lệch chuẩn bằng bao nhiêu thì tổng của chúng trên $d$ phần tử vượt quá giới hạn đó?

<!--en:d15472d0-->
4. **Định dạng e4m3fn.** ● Định dạng fp8 `float8_e4m3fn` có một bit dấu, 4 bit số mũ với độ lệch 7 và 3 bit định trị. Hãy suy ra `tiny` và `eps` của nó rồi so sánh với các giá trị tương ứng của fp16 và bf16. Hãy giải thích tên gọi `e4m3fn`. Một định dạng có cùng bố cục bit nhưng tuân theo quy ước IEEE sẽ dành riêng số mũ toàn bit một cho `inf` và NaN. Hãy tính giá trị hữu hạn lớn nhất của định dạng đó, đồng thời giải thích làm thế nào `float8_e4m3fn` đạt được giá trị hữu hạn lớn nhất là 448.

<!--en:1cacf75c-->
4. [code] **Định dạng e4m3fn.** ● Hãy in `torch.finfo(torch.float8_e4m3fn)` và so sánh `max`, `tiny` cùng `eps` của nó với các giá trị tương ứng của fp16 và bf16. Hãy giải thích tên gọi `e4m3fn`. Một định dạng có số mũ 4-bit và phần định trị 3-bit tuân theo quy ước IEEE sẽ dành riêng số mũ toàn bit một cho `inf` và NaN. Hãy tính giá trị hữu hạn lớn nhất của định dạng đó, đồng thời giải thích làm thế nào `e4m3fn` đạt được `max` bằng 448.

<!--en:7cbee749-->
4. [code] **Định dạng e4m3fn.** ● Hãy in `ml_dtypes.finfo(ml_dtypes.float8_e4m3fn)` và so sánh `max`, `tiny` cùng `eps` của nó với các giá trị tương ứng của fp16 và bf16. Hãy giải thích tên gọi `e4m3fn`. Một định dạng có số mũ 4-bit và phần định trị 3-bit tuân theo quy ước IEEE sẽ dành riêng số mũ toàn bit một cho `inf` và NaN. Hãy tính giá trị hữu hạn lớn nhất của định dạng đó, đồng thời giải thích làm thế nào `e4m3fn` đạt được `max` bằng 448.

<!--en:3e379431-->
4. [code] **Định dạng e4m3fn.** ● Hãy in `jnp.finfo(jnp.float8_e4m3fn)` và so sánh `max`, `tiny` cùng `eps` của nó với các giá trị tương ứng của fp16 và bf16. Hãy giải thích tên gọi `e4m3fn`. Một định dạng có số mũ 4-bit và phần định trị 3-bit tuân theo quy ước IEEE sẽ dành riêng số mũ toàn bit một cho `inf` và NaN. Hãy tính giá trị hữu hạn lớn nhất của định dạng đó, đồng thời giải thích làm thế nào `e4m3fn` đạt được `max` bằng 448.

<!--en:09740702-->
[Thảo luận](https://d2l.discourse.group/t/36756)

<!--en:f531cb1a-->
Độ chính xác số học và huấn luyện độ chính xác hỗn hợp<br>**fp32 so với bf16 và fp16 · làm tròn bước cập nhật · trọng số gốc fp32 · thu phóng mất mát động · hiểm họa số học**

<!--en:0fac2724-->
::: {.slide title="Định dạng 16-bit giảm nửa bộ nhớ nhưng kéo theo hai hiểm họa"}

<!--en:41974952-->
[Sự đánh đổi ở độ chính xác thấp]{.kicker}

<!--en:8711c691-->
- **Tràn dải động trong `fp16`:** Bình phương $300.0$ bị tràn lên `inf` ($\max = 65{,}504$).

<!--en:7016a4d2-->
- **Làm tròn mất chính xác trong `bf16`:** `bf16` giữ cho $300^2$ hữu hạn ($90{,}112$), nhưng $1.0 + 10^{-3}$ lại làm tròn ngược về $1.0$, làm đóng băng cập nhật trọng số 16-bit trực tiếp.

<!--en:df2e5164-->
::: {.slide title="Giải phẫu số dấu phẩy động: dải động so với độ chính xác"}

<!--en:ffea472c-->
[Bit mũ so với bit định trị]{.kicker}

<!--en:8542ff32-->
- **Bit mũ quyết định dải động:** 8 bit mũ mang lại cho `fp32` và `bf16` cùng dải biểu diễn $\sim 10^{\pm 38}$, trong khi 5 bit mũ khóa trần `fp16` ở $65{,}504$.

<!--en:8bd06156-->
- **Bit định trị ($t$) quyết định độ chính xác tương đối:** Trong mỗi quãng tám $[2^e, 2^{e+1})$, hai số liền kề cách nhau $2^{e-t}$ ($\text{eps} = 2^{-t}$).

<!--en:d4e43903-->
::: {.slide title="So sánh bố cục bit của fp32, bf16 và fp16"}

<!--en:8b8d45c5-->
[Hai cách chia 16-bit trái ngược]{.kicker}

<!--en:e282682a-->
- **`bf16` cắt ngắn `fp32`:** Giữ trọn 8 bit mũ giúp `bf16` có đúng dải động của `fp32`, khiến hiện tượng tràn trên và tràn dưới hiếm không kém huấn luyện 32-bit.

<!--en:3c2484d6-->
- **`fp16` ưu tiên định trị hơn dải động:** 10 bit định trị phân giải mịn gấp $8\times$ so với `bf16`, nhưng phần mũ 5-bit bị tràn trên $65{,}504$ và rơi vào vùng dưới chuẩn dưới $6.1 \times 10^{-5}$.

<!--en:8b809e20-->
::: {.slide title="Truy vấn giới hạn biểu diễn bằng finfo"}

<!--en:4f57abfc-->
[Ranh giới chính xác của từng định dạng]{.kicker}

<!--en:f2f6d721-->
Ta có thể kiểm tra trực tiếp trong mã các thông số `max` (giá trị hữu hạn lớn nhất), `tiny` (số chuẩn dương nhỏ nhất) và `eps` (bước nhảy $2^{-t}$ tại $1.0$):

<!--en:553ffcb8-->
- **Vì sao dải động quan trọng hơn độ chính xác trong học sâu:** Kích hoạt và gradient trải rộng qua nhiều bậc độ lớn giữa các tầng; vượt khỏi dải động biến số liệu thành `inf` hoặc $0$, trong khi phần định trị thô hơn chỉ cộng thêm nhiễu lượng tử hóa nhẹ.

<!--en:da9caba3-->
::: {.slide title="Vì sao trọng số 16-bit làm ngưng trệ huấn luyện: làm tròn bước cập nhật nhỏ"}

<!--en:1500c236-->
[Bẫy nuốt chửng cập nhật tham số]{.kicker}

<!--en:8ed7d580-->
- **Quy tắc trọng số gốc:** Quanh $w = 1.0$, khoảng cách lưới của `bf16` là $2^{-7} \approx 0.0078$ ở phía trên 1 (và bằng một nửa ở phía dưới 1), nên mọi lượng tăng dưới $0.0039$ (hoặc lượng giảm dưới $0.0020$) đều bật ngược về $1.0$ nếu không được tích lũy trong `fp32`.

<!--en:1f640abd-->
::: {.slide title="Quy tắc nâng kiểu dữ liệu cho các toán hạng hỗn hợp" except="tensorflow"}

<!--en:c7c4bdbe-->
[Số học toán hạng hỗn hợp]{.kicker}

<!--en:afcbf4d4-->
- Kết hợp các độ rộng dấu phẩy động khác nhau sẽ nâng kiểu lên định dạng rộng hơn (`fp16 + fp32 -> fp32`, `fp16 + bf16 -> fp32`), nên chỉ một bộ đệm `fp32` lạc vào cũng làm nhiễm toàn bộ lượt tính toán 16-bit:

<!--en:5fcfa4be-->
::: {.slide title="Kiểm tra kiểu dữ liệu tường minh trong TensorFlow" only="tensorflow"}

<!--en:c7c4bdbe-2-->
[Số học toán hạng hỗn hợp]{.kicker}

<!--en:a4aab688-->
- TensorFlow từ chối nâng kiểu ngầm định giữa các dtype khác nhau (`InvalidArgumentError`), đòi hỏi gọi `tf.cast` tường minh:

<!--en:12bf018f-->
::: {.slide title="Ép kiểu mô hình sang 16 bit giúp giảm một nửa bộ nhớ suy luận"}

<!--en:3189d5d0-->
[Ép kiểu dữ liệu toàn mô hình]{.kicker}

<!--en:6d9a7fc1-->
- Duyệt cây trạng thái để ép kiểu tham số sang 16 bit giúp cắt giảm một nửa bộ nhớ trọng số (`814,120 B -> 407,060 B`).

<!--en:2925cdc0-->
::: {.slide title="Ép kiểu mọi tham số sang 16 bit"}

<!--en:3189d5d0-2-->
[Ép kiểu dữ liệu toàn mô hình]{.kicker}

<!--en:a0480104-->
::: {.slide title="Độ chính xác hỗn hợp: trọng số gốc fp32 + tính toán 16-bit"}

<!--en:5effde73-->
[Vòng lặp huấn luyện AMP]{.kicker}

<!--en:ebbff779-->
**Huấn luyện độ chính xác hỗn hợp** (Micikevicius và cộng sự, 2018) tách rời độ chính xác tính toán khỏi độ chính xác lưu trữ:

<!--en:3d0aa97c-->
1. **Ép kiểu để tính toán:** Ép kiểu trọng số gốc `fp32` sang `bf16` (hoặc `fp16`) cho các phép nhân ma trận lượt truyền xuôi, truyền ngược và lưu trữ kích hoạt.

<!--en:825ea479-->
2. **Thu gọn ở `fp32`:** Tính các hàm mất mát, softmax và chuẩn hóa theo tầng ở `fp32`.

<!--en:aa571651-->
3. **Cập nhật ở `fp32`:** Áp dụng gradient (cùng các moment $\mathbf{m}, \mathbf{v}$ ở `fp32` của Adam) trực tiếp lên trọng số gốc `fp32`.

<!--en:4a26b7c3-->
::: {.slide title="Bật độ chính xác hỗn hợp chỉ với bốn dòng mã"}

<!--en:c5230a82-->
[Autocast và chính sách trong framework]{.kicker}

<!--en:7bfb304a-->
Một chính sách độ chính xác hoặc trình quản lý ngữ cảnh sẽ giữ trọng số ở `fp32` trong khi xuất ra các kích hoạt 16-bit:

<!--en:cc2647a3-->
::: {.slide title="Trọng số thuần bf16 bị chững lại; độ chính xác hỗn hợp khớp với fp32"}

<!--en:80ef6c1b-->
[So sánh huấn luyện trên Fashion-MNIST]{.kicker}

<!--en:a56529a7-->
Huấn luyện các mạng MLP Fashion-MNIST giống hệt nhau trong $1{,}000$ bước SGD với $\eta = 0.01$ trên ba chế độ chính xác cho thấy vì sao trọng số gốc `fp32` là bắt buộc:

<!--en:491c1167-->
- **90% cập nhật `bf16` biến mất:** Với trọng số thuần `bf16`, xấp xỉ $90\%$ lượng cập nhật ở tầng đầu tiên rơi xuống dưới một nửa bước lưới `bf16` cục bộ, khiến mất mát dừng quanh mức $\sim 1.15$ sau $1{,}000$ bước trong khi độ chính xác hỗn hợp bám sát `fp32` ($\sim 0.85$) gần như chồng khít lên nhau.

<!--en:aa5d80c8-->
::: {.slide title="Vì sao độ chính xác hỗn hợp vẫn giữ mức sàn tĩnh 128 GB"}

<!--en:a8221560-->
[Bộ nhớ huấn luyện so với suy luận]{.kicker}

<!--en:d5d18fe7-->
- **Mức sàn huấn luyện tĩnh giữ nguyên ở `128 GB`:** Độ chính xác hỗn hợp phải giữ lại trọng số gốc `fp32` (`32 GB`), gradient `fp32` (`32 GB`) và các moment Adam $\mathbf{m}, \mathbf{v}$ ở `fp32` (`64 GB`); các giá trị 16-bit của lượt truyền xuôi được ép kiểu từ đó.

<!--en:9ee3131d-->
- **Điểm thắng lợi của độ chính xác hỗn hợp:** Giảm một nửa **bộ nhớ kích hoạt truyền xuôi** động và nhân đôi thông lượng nhân ma trận trên Tensor Core.

<!--en:5123d8cd-->
::: {.slide title="Đo lường hiện tượng tràn dưới của gradient ở fp16"}

<!--en:b7a98ba1-->
[Vì sao fp16 cần co giãn mất mát]{.kicker}

<!--en:c6973b6f-->
::: {.slide title="Tràn dưới gradient ở fp16 và co giãn mất mát động"}

<!--en:b7a98ba1-2-->
[Vì sao fp16 cần co giãn mất mát]{.kicker}

<!--en:cce47e23-->
- **Một phần ba gradient rơi vào vùng dưới chuẩn:** Khi không co giãn (`scale 1`), khoảng một phần ba số gradient khác không ở tầng đầu tiên rơi xuống dưới $2^{-14}$ và $\sim 0.1\text{--}0.2\%$ bị làm tròn về không.

<!--en:8fe130bd-->
- **Co giãn mất mát ($S = 2^{16}$):** Nhân mất mát với $S$ trước khi lan truyền ngược sẽ nâng tất cả chúng lên dải số chuẩn của `fp16` một cách an toàn.

<!--en:fae3259d-->
::: {.slide title="Co giãn mất mát động tự động trong thực tế" only="pytorch,tensorflow"}

<!--en:fa9956b9-->
[GradScaler và LossScaleOptimizer]{.kicker}

<!--en:f35fd1f7-->
- **Co giãn mất mát động** bắt đầu với hệ số tỷ lệ $S$ lớn, bỏ qua bước cập nhật tối ưu hóa và chia đôi $S$ mỗi khi xuất hiện gradient `inf`/`NaN`, rồi nhân đôi $S$ sau một chuỗi bước sạch:

<!--en:a10ccbab-->
::: {.slide title="Khi nào dùng bf16 so với fp16 so với TF32"}

<!--en:3a5b3b6f-->
[Hướng dẫn chọn độ chính xác theo phần cứng]{.kicker}

<!--en:cd9709ea-->
- **Độ chính xác hỗn hợp `bfloat16` (mặc định trên Ampere/Hopper/TPU):** Trọng số gốc `fp32` + tính toán `bf16` mà **không cần co giãn mất mát**.

<!--en:6061c698-->
- **Độ chính xác hỗn hợp `float16` + `GradScaler` (GPU Volta/Turing):** Ngăn chặn tràn dưới gradient do số mũ 5-bit.

<!--en:297bb0cd-->
- **Chế độ toán học TensorFloat-32 (`TF32`):** Vận hành trên các tensor `fp32` trong khi làm tròn đầu vào nhân ma trận nội bộ về 10 bit định trị.

<!--en:0492b1a7-->
::: {.slide title="Mối nguy số học: tràn số trên thành NaN và log-sum-exp"}

<!--en:e0801be8-->
[Bảo vệ miền giá trị 16-bit]{.kicker}

<!--en:cbb4411b-->
- **Log-sum-exp có dịch chuyển:** Trừ đi $m = \max_i x_i$ trước khi lấy hàm mũ giúp ngăn $e^{12} \approx 163{,}000 > 65{,}504$ bị tràn số thành `inf` và `NaN`.

<!--en:cf57fcb3-->
::: {.slide title="Mối nguy số học: tổng chạy bị chững lại ở 16 bit"}

<!--en:e5c2ed8c-->
[Tích lũy các phép thu gọn ở fp32]{.kicker}

<!--en:60c4ba08-->
- Giữa $2$ và $4$, các số `fp16` liền kề cách nhau $2^{-9}$, nên $2 + 2^{-10}$ bị làm tròn ngược về $2.0$ mãi mãi; hãy luôn tích lũy các tổng và phép chuẩn hóa ở `fp32`.

<!--en:07f63548-->
::: {.slide title="Kiểm tra khái niệm: định dạng dấu phẩy động và độ chính xác hỗn hợp"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:01f25877-->
Hãy tự tính bằng tay ba câu hỏi về độ chính xác số học sau:

<!--en:27d0c9af-->
1. Trong `bfloat16` (7 bit định trị), khoảng cách lưới giữa hai số biểu diễn được liền kề trên nửa khoảng $[512, 1024)$ là bao nhiêu, và biểu thức `bf16(1000.0) + bf16(1.0)` cho kết quả bằng bao nhiêu?

<!--en:961ae03f-->
2. Một phần tử gradient có độ lớn $g = 2 \times 10^{-6}$. Trong `fp16` chưa co giãn (ngưỡng `tiny` $= 6.1 \times 10^{-5}$, số dưới chuẩn nhỏ nhất $= 6.0 \times 10^{-8}$), $g$ là số chuẩn, số dưới chuẩn hay bằng không? Điều gì xảy ra khi nhân tỷ lệ với $S = 2^{16}$?

<!--en:7ef24957-->
3. Khi co giãn mất mát động gặp một gradient `inf` ở bước $t$, vì sao nó phải bỏ qua việc cập nhật các moment $\mathbf{m}$ và $\mathbf{v}$ của Adam thay vì gán phần tử `inf` đó bằng không?

<!--en:557b98b6-->
**Đáp án:**

<!--en:c4dd3a33-->
1. **Khoảng cách lưới là $2^{9 - 7} = 4.0$, do đó $1000.0 + 1.0 = 1000.0$:** Vì $512 = 2^9$, các giá trị `bf16` liền kề cách nhau $4$ đơn vị; lượng tăng thêm $1$ nhỏ hơn một nửa bước lưới ($2.0$) nên biến mất.

<!--en:fc70e501-->
2. **Là số dưới chuẩn khi chưa co giãn (còn lại $\sim 5$ bit chính xác); trở thành số chuẩn khi được co giãn:** $S \cdot g = 65{,}536 \times 2 \times 10^{-6} \approx 0.131$, khôi phục trọn vẹn độ chính xác 10-bit của `fp16`.

<!--en:97f83244-->
3. **Cập nhật $\mathbf{m}, \mathbf{v}$ với `inf` sẽ làm nhiễm độc vĩnh viễn Adam bằng các giá trị `NaN`**, còn thay `inf` bằng $0$ sẽ làm sai lệch lịch sử moment trượt của chính những tham số có gradient lớn nhất.

<!--en:8ca49a5e-->
::: {.slide title="Tóm tắt: định dạng số học và độ chính xác hỗn hợp"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:a2e07a05-->
- **Đánh đổi giữa các định dạng:** `fp32` ($1+8+23$) lưu giữ trọng số gốc, các moment Adam và phép thu gọn; `bf16` ($1+8+7$) khớp dải biểu diễn của `fp32` mà không cần co giãn mất mát; `fp16` ($1+5+10$) đòi hỏi co giãn mất mát động $S \cdot L$.

<!--en:bcd05c66-->
- **Độ chính xác hỗn hợp (AMP):** Ép kiểu trọng số gốc `fp32` sang 16 bit cho phép nhân ma trận và lưu kích hoạt, đạt tốc độ hội tụ như `fp32` trong khi giảm một nửa bộ nhớ kích hoạt.

<!--en:d0162d32-->
- **Thu gọn ổn định:** Dùng `logsumexp` có dịch chuyển và biến tích lũy `fp32` để ngăn tràn số trên và tình trạng tổng chạy bị chững lại.
