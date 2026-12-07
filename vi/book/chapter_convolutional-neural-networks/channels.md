<!--en:d4c58907-->
# Nhiều kênh đầu vào và nhiều kênh đầu ra

<!--en:7ff92f27-->
Cho đến nay các phép tích chập của chúng ta mới ánh xạ từ một lưới 2D duy nhất sang một lưới 2D duy nhất. Ảnh thực tế và các biểu diễn ẩn lại có nhiều *kênh* (channel) ở cả hai phía: một bức ảnh màu RGB là một tensor kích thước $3 \times h \times w$ (đòi hỏi phải so sánh chéo giữa các kênh mới phát hiện được biên đỏ giáp xanh lá có cùng độ chói), còn một tầng ẩn trích xuất song song hàng chục hay hàng trăm bản đồ đặc trưng riêng biệt.

<!--en:117785bc-->
Như đã suy ra trong :numref:`sec_why-conv`, một tầng có $c_\textrm{i}$ kênh đầu vào và $c_\textrm{o}$ kênh đầu ra duy trì một hạt nhân kích thước $c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}$ cho mỗi kênh đầu ra, lấy tương quan chéo qua toàn bộ các kênh đầu vào rồi cộng gộp kết quả lại. Trong mục này, chúng ta lập trình tích chập đa kênh, kiểm kê chi phí tham số, số FLOP và bộ nhớ kích hoạt của chúng (đều bị chi phối bởi tích $c_\textrm{i} c_\textrm{o}$), đồng thời giới thiệu các phép tích chập cổ chai cỡ $1 \times 1$.

<!--en:c36b8301-->
## Nhiều kênh đầu vào

<!--en:df7b8e0b-->
Ta hãy bắt đầu từ phía đầu vào. Khi đầu vào chứa $c_\textrm{i}$ kênh, hạt nhân phải cung cấp một bộ lọc cỡ $k_\textrm{h}\times k_\textrm{w}$ cho từng kênh đầu vào, tạo thành một tensor hạt nhân bậc ba có kích thước $c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$. Ta lấy tương quan chéo của mỗi kênh đầu vào $\mathbf{X}_c$ với lát cắt hạt nhân tương ứng $\mathbf{K}_c$ bằng phép tương quan chéo hai chiều (:numref:`sec_conv_layer`, được tính bởi `corr2d`), rồi cộng $c_\textrm{i}$ lưới trung gian lại:

<!--en:acfd3e45-->
Do đó, mỗi phần tử của đầu ra hai chiều thu được là tổng có trọng số trên cùng một cửa sổ không gian xuyên suốt mọi kênh đầu vào, kết hợp $c_\textrm{i} k_\textrm{h} k_\textrm{w}$ tích vô hướng. :numref:`fig_conv_multi_in` minh họa phép tính này cho hai kênh đầu vào, trong đó phần tử đầu ra tô đậm ở góc trên bên trái bằng $(1\times1+2\times2+4\times3+5\times4)+(0\times0+1\times1+3\times2+4\times3)=56$.

<!--en:9bf57c84-->
![Tương quan chéo với hai kênh đầu vào: tính một phép tương quan chéo cho mỗi kênh rồi cộng lại.](../img/conv-multi-in.svg)

<!--en:2cb504fd-->
Chính phép cộng qua các kênh cho phép một hạt nhân so sánh thông tin do các kênh khác nhau mang theo, chẳng hạn như màu sắc. Hãy xét một hạt nhân $1\times 1$ có trọng số $+1$ ở kênh đỏ và $-1$ ở kênh xanh lá: tại mỗi điểm ảnh, nó tính hiệu đỏ trừ xanh lá, cho giá trị dương ở vùng đỏ, âm ở vùng xanh lá và bằng 0 ở vùng xám trung tính bất kể độ sáng. Bất cứ nơi nào dấu của nó đảo chiều giữa hai điểm ảnh kề nhau, vùng đỏ gặp vùng xanh lá, ngay cả khi hai vùng có độ chói hệt nhau – trường hợp mà một bộ lọc độ sáng đa cấp xám sẽ không nhìn thấy bất kỳ biên nào.

<!--en:28706580-->
Lập trình tương quan chéo nhiều kênh đầu vào chỉ là chuyển trực tiếp công thức trên sang Python: ta gọi `corr2d` một lần cho mỗi kênh rồi cộng các kết quả lại.

<!--en:c6e41198-->
Ta hãy kiểm chứng bản lập trình trên tensor đầu vào và tensor hạt nhân từ :numref:`fig_conv_multi_in`; phần tử đầu ra ở góc trên bên trái phải bằng 56.

<!--en:cbcc9b57-->
## Nhiều kênh đầu ra

<!--en:f137bf78-->
Bất kể đọc bao nhiêu kênh đầu vào, một hạt nhân đa kênh đầu vào đơn lẻ cũng chỉ sinh ra đúng một *bản đồ đặc trưng* hai chiều (:numref:`subsec_why-conv-channels`). Để trích xuất đồng thời $c_\textrm{o}$ bản đồ đặc trưng khác nhau, một tầng tích chập duy trì $c_\textrm{o}$ hạt nhân như vậy, mỗi hạt nhân có kích thước $c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$. Xếp chồng chúng dọc theo một trục mới tạo thành tensor hạt nhân bậc bốn kích thước $c_\textrm{o}\times c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$, trong đó kênh đầu ra $o$ được cho bởi

<!--en:2c0b4ddd-->
Lưu ý rằng mỗi kênh đầu ra kết nối tới *mọi* kênh đầu vào qua lát cắt cỡ $k_\textrm{h}\times k_\textrm{w}$ riêng của nó là $\mathbf{K}_{o,c}$; kiểu nối dây kênh toàn phần dày đặc này là nguyên nhân chính chi phối chi phí tính toán của tầng. Cộng thêm một hệ số điều chỉnh vô hướng $u_o$ cho mỗi kênh đầu ra sẽ thu lại tầng tích chập đa kênh đã xây dựng trong :numref:`sec_why-conv`. Trong các kiến trúc CNN điển hình, số lượng kênh tăng dần khi độ phân giải không gian thu nhỏ qua sải bước hoặc phép gộp, đánh đổi bố cục không gian chi tiết lấy các mô tả đặc trưng phong phú hơn được học đồng thời tại mỗi vị trí.

<!--en:7cadb75c-->
Gluon lưu hạt nhân theo thứ tự kênh đứng trước dạng $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$.

<!--en:c92f279b-->
PyTorch lưu hạt nhân theo thứ tự kênh đứng trước dạng $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$.

<!--en:eda768f2-->
Keras lưu hạt nhân theo thứ tự kênh đứng cuối dạng $(k_\textrm{h}, k_\textrm{w}, c_\textrm{i}, c_\textrm{o})$.

<!--en:034fcca0-->
Flax lưu hạt nhân theo thứ tự kênh đứng cuối dạng $(k_\textrm{h}, k_\textrm{w}, c_\textrm{i}, c_\textrm{o})$.

<!--en:95ef245a-->
Để lập trình tương quan chéo nhiều kênh đầu ra, ta duyệt qua từng hạt nhân đầu ra, áp dụng `corr2d_multi_in` cho mỗi hạt nhân rồi xếp chồng các bản đồ đặc trưng thu được dọc theo trục 0.

<!--en:09d93357-->
Ta hãy kiểm thử hàm này bằng cách xếp chồng `K`, `K + 1` và `K + 2` thành một tensor hạt nhân có ba kênh đầu ra.

<!--en:560c5457-->
Áp dụng `corr2d_multi_in_out` lên đầu vào hai kênh `X` và hạt nhân đã xếp chồng `K` cỡ $3 \times 2 \times 2 \times 2$ sinh ra tensor đầu ra ba kênh có kích thước $(3, 2, 2)$.

<!--en:51ee9067-->
Kênh đầu ra đầu tiên khớp với kết quả lúc trước vì hạt nhân của nó chính là `K` ban đầu. Ta có thể kiểm tra nhẩm kênh thứ hai: cộng thêm 1 vào mọi trọng số hạt nhân sẽ làm mỗi phần tử đầu ra tăng thêm đúng bằng tổng mọi phần tử nằm trong cửa sổ tiếp nhận trên cả hai kênh đầu vào. Với cửa sổ góc trên bên trái, tổng đó bằng 20, nên kênh thứ hai bắt đầu bằng $56 + 20 = 76$.

<!--en:b34f2951-->
### Tham số và chi phí

<!--en:0c564b8d-->
Tăng số kênh mang lại sức mạnh biểu diễn cho mạng, nhưng cũng làm bộ nhớ và khối lượng tính toán phình lên nhanh chóng. Tính cả một hệ số điều chỉnh vô hướng cho mỗi kênh đầu ra, một tầng tích chập chứa

<!--en:8d9a71a1-->
tham số học được. Ở gần đầu vào của mạng, con số này khá khiêm tốn: tầng $3\times 3$ ánh xạ từ 3 kênh RGB sang 64 kênh trong :numref:`sec_why-conv` chỉ có 1792 tham số. Tuy nhiên, càng đi sâu vào trong mạng, số kênh càng lớn: một tầng $3\times 3$ ánh xạ từ 256 kênh sang 256 kênh đòi hỏi tới 589 824 trọng số cộng thêm 256 hệ số điều chỉnh.

<!--en:2827b201-->
Xét sang chi phí tính toán, mỗi phần tử đầu ra cần một phép nhân-cộng cho mỗi trọng số trong kênh đầu ra của nó (tổng cộng $c_\textrm{i} k_\textrm{h} k_\textrm{w}$ phép tính). Trên toàn bộ bản đồ đặc trưng đầu ra có kích thước không gian $h_\textrm{o}\times w_\textrm{o}$ và $c_\textrm{o}$ kênh đầu ra, tầng thực hiện

<!--en:4acec263-->
phép nhân-cộng. Khi áp dụng lên bản đồ đặc trưng cỡ $56\times 56$, tầng 256-sang-256 của ta thực hiện $56^2\cdot 589{,}824 \approx 1.8\times 10^9$ phép nhân-cộng chỉ cho một bức ảnh duy nhất. Cả số lượng tham số lẫn chi phí số học đều tỷ lệ với tích $c_\textrm{i} c_\textrm{o}$, nghĩa là nhân đôi độ rộng của mọi tầng sẽ nhân bốn cả hai chi phí này. Vì cùng bộ trọng số được tái sử dụng tại mọi vị trí không gian, chi phí số học còn tỷ lệ thuận trực tiếp với diện tích đầu ra $h_\textrm{o} w_\textrm{o}$.

<!--en:25258d98-->
Một loại chi phí tài nguyên thứ ba cũng quan trọng không kém trong quá trình huấn luyện nhưng lại dễ bị bỏ qua: *bộ nhớ kích hoạt* (activation memory). Để tính gradient ở lượt truyền ngược, framework buộc phải giữ lại các giá trị kích hoạt đầu ra của từng tầng, lưu $h_\textrm{o} w_\textrm{o} c_\textrm{o}$ con số cho mỗi mẫu huấn luyện (:numref:`subsec_memory_during_training`). Khác với bộ nhớ tham số, bộ nhớ kích hoạt đạt mức lớn nhất ở ngay các tầng *đầu tiên*, nơi độ phân giải không gian cao nhất dù số lượng tham số rất nhỏ. Chẳng hạn, một tầng 3-sang-64 tạo ra đầu ra $224\times 224$ phải lưu đệm $224^2\cdot 64 \approx 3.2\times 10^6$ giá trị kích hoạt trên mỗi mẫu – nhiều gấp gần hai nghìn lần so với 1792 tham số của chính nó.

<!--en:b8045b4b-->
## Phép tích chập $1\times 1$

<!--en:f9996044-->
Thoạt nhìn, phép tích chập $1\times 1$ ($k_\textrm{h} = k_\textrm{w} = 1$) có vẻ vô nghĩa: vì cửa sổ không gian của nó chỉ bao phủ đúng một điểm ảnh duy nhất, nó không thể phát hiện biên, góc hay bất kỳ mẫu hình nào trải qua các vị trí lân cận. Thế nhưng khi có nhiều kênh, nó lại thực hiện một phép toán cực kỳ hữu ích, giống như bộ lọc màu đỏ-trừ-xanh lá lúc trước. Tại mỗi tọa độ không gian $(i, j)$, phép tích chập $1\times 1$ nhân vector kênh $c_\textrm{i}$ chiều với một ma trận trọng số dùng chung kích thước $c_\textrm{o}\times c_\textrm{i}$ để tạo ra vector đầu ra $c_\textrm{o}$ chiều. Nói cách khác, nó hoạt động như một tầng kết nối đầy đủ áp dụng độc lập tại từng điểm ảnh với bộ trọng số gắn chung trên mọi vị trí không gian. :numref:`fig_conv_1x1` minh họa phép tích chập $1\times 1$ ánh xạ từ 3 kênh đầu vào sang 2 kênh đầu ra trong khi giữ nguyên chiều cao và chiều rộng.

<!--en:331016e1-->
![Phép tích chập $1\times 1$ với ba kênh đầu vào và hai kênh đầu ra. Mỗi phần tử đầu ra là một tổ hợp tuyến tính của các phần tử đầu vào tại cùng vị trí không gian.](../img/conv-1x1.svg)

<!--en:18b53dd9-->
Vì đúng cùng một ánh xạ tuyến tính được áp dụng tại mọi điểm ảnh, ta có thể tính toàn bộ phép tích chập $1\times 1$ chỉ bằng một phép nhân ma trận duy nhất: đổi kích thước đầu vào thành ma trận cỡ $c_\textrm{i}\times hw$, nhân trái với ma trận hạt nhân cỡ $c_\textrm{o}\times c_\textrm{i}$, rồi đổi kích thước đầu ra trở lại $(c_\textrm{o}, h, w)$.

<!--en:acf19fca-->
Ta hãy kiểm chứng trên dữ liệu ngẫu nhiên rằng cách biểu diễn bằng phép nhân ma trận này cho kết quả trùng khít với `corr2d_multi_in_out`.

<!--en:cb5fbe75-->
Đúng như kỳ vọng, hai kết quả khớp nhau tới mức sai số làm tròn dấu phẩy động.

<!--en:3bc0704b-->
Vì sao tích chập $1\times 1$ lại xuất hiện dày đặc đến thế trong các kiến trúc hiện đại? Thế mạnh chính của chúng là điều chỉnh số chiều kênh với chi phí thấp để các phép tích chập không gian đắt đỏ có thể vận hành trên biểu diễn hẹp hơn. Hãy quay lại tầng $3\times 3$ ánh xạ 256-sang-256 ở trên. Thay vì áp dụng trực tiếp hạt nhân $3\times 3$ lên cả 256 kênh, ta có thể dùng một tích chập $1\times 1$ chiếu 256 kênh xuống 64 kênh, áp dụng tích chập $3\times 3$ trên 64 kênh đó, rồi dùng tích chập $1\times 1$ thứ hai mở rộng trở lại 256 kênh. Cộng gộp lại, ba tầng chỉ dùng $16{,}384 + 36{,}864 + 16{,}384 = 69{,}632$ trọng số thay vì $589{,}824$ – giảm khoảng $8.5\times$ cả số tham số lẫn số phép nhân-cộng. Một *khối cổ chai* (bottleneck) như vậy giới hạn bước trộn không gian trung gian trong một không gian con 64 kênh, sự đánh đổi mà những kiến trúc như ResNet (:numref:`sec_resnet`) sẵn lòng chấp nhận để đổi lấy độ sâu lớn hơn nhiều. Đặt thêm hàm kích hoạt sau tích chập $1\times 1$ sẽ biến nó thành một MLP phi tuyến tí hon được tính tại từng điểm ảnh :cite:`Lin.Chen.Yan.2013`; nếu thiếu phép phi tuyến, các phép tích chập tuyến tính liên tiếp sẽ đơn giản chập lại thành một ánh xạ tuyến tính duy nhất.

<!--en:83ff5562-->
Hai cơ chế kiến trúc khác cũng cắt giảm thừa số $c_\textrm{i} c_\textrm{o}$ bằng cách hạn chế tập kênh đầu vào nối tới mỗi kênh đầu ra: *tích chập theo nhóm*, được ResNeXt phổ biến (:numref:`subsec_resnext`), và *tích chập tách biệt chiều sâu*, nền tảng của các mô hình di động gọn nhẹ (:numref:`sec_depthwise_separable`). Ta sẽ lần lượt giới thiệu từng cơ chế ở chương tiếp theo khi xây dựng các kiến trúc dựa trên chúng.

<!--en:83bd0b3f-->
Lưu ý rằng bản thân việc tăng số kênh vẫn giữ nguyên một tính chất cơ bản: đầu ra tích chập vẫn dịch chuyển từng điểm ảnh một mỗi khi đầu vào dịch chuyển. Trong :numref:`sec_pooling`, chúng ta giới thiệu các tầng gộp để tóm tắt lân cận cục bộ và tạo sức chịu đựng trước những độ lệch không gian nhỏ.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:ecfa5438-->
Để xử lý đầu vào đa kênh, một tầng tích chập lấy tương quan chéo của từng kênh đầu vào với hạt nhân không gian riêng của kênh đó rồi cộng các kết quả lại, cho phép một bộ lọc duy nhất tích hợp tín hiệu xuyên qua các kênh như màu sắc. Để sinh ra $c_\textrm{o}$ bản đồ đặc trưng đầu ra, tầng xếp chồng $c_\textrm{o}$ hạt nhân đa đầu vào như vậy thành một tensor kích thước $c_\textrm{o}\times c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$, tiêu tốn $c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$ tham số và $h_\textrm{o} w_\textrm{o} c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$ phép nhân-cộng (cả hai đều tỷ lệ thuận với $c_\textrm{i} c_\textrm{o}$), trong khi quá trình huấn luyện còn phải lưu $h_\textrm{o} w_\textrm{o} c_\textrm{o}$ giá trị kích hoạt cho mỗi mẫu. Một phép tích chập $1\times 1$ hoạt động như một tầng kết nối đầy đủ dùng chung tại từng điểm ảnh, giúp các kiến trúc trộn kênh và xây dựng những khối cổ chai tiết kiệm cả tham số lẫn tính toán.

<!--en:2294243a-->
## Bài tập

<!--en:4c55fece-->
1. **Hợp thành các phép tích chập.** Hai tầng tích chập có sải bước 1, không đệm và không có phép phi tuyến ở giữa có các hạt nhân mang kích thước $c_\textrm{m} \times c_\textrm{i} \times k_1 \times k_1$ và $c_\textrm{o} \times c_\textrm{m} \times k_2 \times k_2$.
    1. Hãy chứng minh rằng hợp thành của chúng là một phép tích chập duy nhất và nêu kích thước hạt nhân của phép tích chập đó.
    1. Hãy so sánh số lượng trọng số của cặp hai tầng với phép tích chập gộp duy nhất. Với độ rộng trung gian $c_\textrm{m}$ nào thì cặp hai tầng rẻ hơn?
    1. Như :numref:`sec_conv_layer` đã chỉ ra, ba hạt nhân đơn kênh $3 \times 3$ xếp chồng có vùng tiếp nhận $7 \times 7$. Hãy xác định xem liệu mọi hạt nhân đơn kênh $7 \times 7$ có biểu diễn được dưới dạng hợp thành của ba hạt nhân $3 \times 3$ hay không, và giải thích câu trả lời.

<!--en:47dc79e1-->
1. **Ba loại chi phí, ba tầng khác nhau.** Một mạng cho ảnh RGB cỡ $224\times 224$ mở đầu bằng bốn phép tích chập $3\times 3$ có đệm 1: từ 3 sang 64 kênh với sải bước 1, từ 64 sang 128 kênh với sải bước 2, từ 128 sang 128 kênh với sải bước 1 và từ 128 sang 256 kênh với sải bước 2.
    1. Với mỗi tầng, hãy cho biết kích thước đầu ra, số lượng trọng số, số phép nhân-cộng trên mỗi ảnh và số lượng giá trị đầu ra mà quá trình huấn luyện phải lưu giữ cho lượt truyền ngược.
    1. Tầng nào có nhiều trọng số nhất, tầng nào thực hiện nhiều phép nhân-cộng nhất và tầng nào lưu giữ nhiều giá trị đầu ra nhất? Hãy giải thích vì sao đó lại là ba tầng khác nhau.
    1. Các ảnh đầu vào được thay bằng ảnh cỡ $448\times 448$. Những loại chi phí nào trong ba loại trên thay đổi, và thay đổi theo hệ số bao nhiêu?

<!--en:4917601d-->
1. [code] **Biến đổi im2col đa kênh.** Hãy mở rộng ma trận mảnh của :numref:`subsec_conv_matmul` cho trường hợp có nhiều kênh đầu vào và nhiều kênh đầu ra. Hãy dựng lại tensor hai kênh `X` của :numref:`fig_conv_multi_in` và tensor ba kênh đầu ra `K` của :numref:`subsec_multi-output-channels`, vì các ô mã phía sau trong mục này đã ghi đè cả hai biến đó. Hãy xây dựng ma trận mảnh có các hàng là những mảnh đầu vào kích thước $c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}$ được trải phẳng theo đúng thứ tự đó, đồng thời sắp xếp `K` thành ma trận hạt nhân kích thước $c_\textrm{i} k_\textrm{h} k_\textrm{w} \times c_\textrm{o}$ có các hàng tuân theo cùng thứ tự. Hãy xác nhận rằng tích của hai ma trận này, sau khi đổi kích thước về kích thước đầu ra, tái tạo đúng `corr2d_multi_in_out(X, K)`.

    *Phỏng theo Simon Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), Bài 10.6 và 10.7.*

<!--en:23645f35-->
[Thảo luận](https://d2l.discourse.group/t/69)

<!--en:b7d28c4f-->
[Thảo luận](https://d2l.discourse.group/t/70)

<!--en:3df6a369-->
[Thảo luận](https://d2l.discourse.group/t/273)

<!--en:d46791c7-->
[Thảo luận](https://d2l.discourse.group/t/17998)

<!--en:adcd2a94-->
Nhiều kênh đầu vào và nhiều kênh đầu ra<br>**hạt nhân đa kênh · bản đồ đặc trưng · quy luật tăng tính toán và bộ nhớ · cổ chai 1×1**

<!--en:eb89328a-->
::: {.slide title="Vì sao mạng thị giác cần tensor đa kênh"}

<!--en:0f618e37-->
[Động lực và bức tường chi phí bậc hai theo kênh]{.kicker}

<!--en:483bd06e-->
- **Đầu vào đa kênh ($c_\textrm{i}$):** Ảnh RGB mang 3 kênh trên mỗi điểm ảnh; các giai đoạn ẩn mang $64\text{--}512$ bản đồ đặc trưng song song ($c_\textrm{o}$).

<!--en:a3b9493c-->
- **Bức tường mở rộng $c_\textrm{i} c_\textrm{o}$:** Vì mọi kênh đầu ra đều nối với mọi kênh đầu vào, chỉ một tầng ánh xạ $256 \to 256$ cỡ $3 \times 3$ đã đòi hỏi **$590{,}080$ tham số** và **$1.85 \times 10^9$ MAC** ở độ phân giải $56 \times 56$.

<!--en:6263b39a-->
- **Hé lộ giải pháp:** Các phép chiếu cổ chai $1 \times 1$ cắt giảm cả hai chi phí đi $8.5\times$.

<!--en:c449b1cb-->
::: {.slide title="Tương quan chéo với nhiều kênh đầu vào"}

<!--en:ffdeab82-->
[Mỗi kênh đầu vào một lát cắt bộ lọc không gian, sau đó cộng gộp]{.kicker}

<!--en:cafb904b-->
Khi đầu vào $\mathsf{X}$ có $c_\textrm{i}$ kênh với kích thước $(c_\textrm{i}, n_\textrm{h}, n_\textrm{w})$, hạt nhân $\mathsf{K}$ của một kênh đầu ra đơn lẻ phải có kích thước $(c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$. Ta lấy tương quan chéo của từng kênh $\mathbf{X}_c$ với lát cắt bộ lọc $\mathbf{K}_c$ rồi cộng qua tất cả $c_\textrm{i}$ kênh:

<!--en:d23a6827-->
- **Số tích vô hướng trên mỗi điểm ảnh đầu ra:** Mỗi phần tử $[\mathbf{Y}]_{i,j}$ cộng gộp $c_\textrm{i} k_\textrm{h} k_\textrm{w}$ tích qua cả không gian lẫn kênh.

<!--en:c4a50dc7-->
- **Phần tử đầu ra tô đậm góc trên trái $(0,0)$ (với $c_\textrm{i}=2$):**
  - Kênh 0: $0{\cdot}0 + 1{\cdot}1 + 3{\cdot}2 + 4{\cdot}3 = 19$.
  - Kênh 1: $1{\cdot}1 + 2{\cdot}2 + 4{\cdot}3 + 5{\cdot}4 = 37$.
  - Tổng: $19 + 37 = 56$.

<!--en:3fe01a6f-->
::: {.slide title="Tổng qua các kênh phát hiện tính đối kháng màu sắc như thế nào"}

<!--en:aba6d6f4-->
[Vì sao chỉ lọc không gian không thể thấy biên đồng độ chói]{.kicker}

<!--en:0e97af97-->
- **Đánh trọng số màu đối kháng:** Ghép $+1$ ở kênh đỏ với $-1$ ở kênh xanh lá cho đầu ra $+1$ trên vùng đỏ, $-1$ trên vùng xanh lá và $0$ trên vùng xám trung tính ở mọi mức sáng.

<!--en:f30c84ce-->
- **Biên đồng độ chói:** Phát hiện ranh giới đỏ giáp xanh lá nơi độ chói đa cấp xám hoàn toàn phẳng.

<!--en:c84b01ea-->
::: {.slide title="Lập trình tương quan chéo nhiều kênh đầu vào"}

<!--en:486329f7-->
[Cộng các phép tương quan chéo 2D dọc theo trục kênh]{.kicker}

<!--en:723cfe5e-->
Trong Python, `corr2d_multi_in` ghép cặp các lát cắt kênh của `X` và `K`, gọi `d2l.corr2d(x, k)` trên từng cặp rồi cộng các lưới 2D thu được:

<!--en:599bb492-->
::: {.slide title="Nhiều kênh đầu ra: tensor hạt nhân 4D"}

<!--en:ff61ad3f-->
[Trích xuất song song c_o bản đồ đặc trưng]{.kicker}

<!--en:b4e99e35-->
- **Ngân hàng bộ lọc 4D ký hiệu $\mathsf{K} \in \mathbb{R}^{c_\textrm{o} \times c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}}$:** Xếp chồng $c_\textrm{o}$ hạt nhân 3D độc lập để sinh ra $c_\textrm{o}$ bản đồ đặc trưng đầu ra.

<!--en:cd7c35c1-->
- **Bố cục bộ nhớ:** Tùy framework, trục kênh đứng đầu $(B, C, H, W)$ hoặc đứng cuối $(B, H, W, C)$; phép tính số học hoàn toàn giống nhau.

<!--en:f35c6f53-->
::: {.slide title="Lập trình tích chập nhiều đầu vào, nhiều đầu ra"}

<!--en:fe4131c7-->
[Xếp chồng các bản đồ đặc trưng đầu ra dọc theo trục 0]{.kicker}

<!--en:f63ff0cd-->
Lặp `corr2d_multi_in(X, k)` qua từng hạt nhân 3D `k` trong tensor 4D `K` rồi xếp chồng dọc theo trục 0 sẽ tạo ra tensor đầu ra 3D kích thước $(c_\textrm{o}, h_\textrm{o}, w_\textrm{o})$:

<!--en:392772ee-->
::: {.slide title="Kiểm chứng tính nhẩm cho đầu ra đa kênh"}

<!--en:46657185-->
[Vì sao cộng +1 vào mọi trọng số hạt nhân lại cộng thêm 20 tại vị trí (0,0)]{.kicker}

<!--en:01da81d9-->
- **Tính tuyến tính theo hạt nhân:** Dịch mọi trọng số trong $\mathsf{K}$ thêm $+c$ sẽ cộng thêm $c$ lần tổng mọi phần tử đầu vào nằm trong cửa sổ.

<!--en:f1b73f6a-->
- **Tổng cửa sổ $2 \times 2$ góc trên trái:** $(0+1+3+4) + (1+2+4+5) = 20$.

<!--en:b84b2e43-->
- **Đầu ra chính xác tại $(0,0)$:** Kênh 0 cho $56$, kênh 1 ($\mathsf{K}+1$) cho $56 + 20 = 76$ và kênh 2 ($\mathsf{K}+2$) cho $56 + 40 = 96$.

<!--en:a17c1d9b-->
::: {.slide title="Ba loại chi phí tài nguyên riêng biệt của tầng tích chập"}

<!--en:d11dd2d7-->
[Tham số, phép nhân-cộng (MAC) và bộ nhớ kích hoạt]{.kicker}

<!--en:f000c0f0-->
- **1. Tham số:** $c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$ (không phụ thuộc vào $H \times W$).

<!--en:884729d6-->
- **2. Phép nhân-cộng (MAC):** $h_\textrm{o} w_\textrm{o} \cdot c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$ (tỷ lệ với diện tích đầu ra $\times$ số trọng số).

<!--en:505e0f46-->
- **3. RAM kích hoạt:** $B \cdot h_\textrm{o} w_\textrm{o} c_\textrm{o}$ được lưu đệm ở lượt truyền xuôi để phục vụ lan truyền ngược.

<!--en:c9d0b865-->
::: {.slide title="Cạm bẫy hệ thống: bộ nhớ và tính toán thực chất nằm ở đâu"}

<!--en:a1fec68d-->
[Các tầng khối gốc đầu mạng so với các tầng sâu nhiều kênh]{.kicker}

<!--en:eca5f817-->
- **Khối gốc đầu mạng ($3 \to 64$ ở cỡ $224^2$):** Trọng số nhỏ xíu ($1{,}792$ tham số = $7\textrm{ KB}$), kích hoạt lưu đệm khổng lồ ($3.21\textrm{M}$ = **$12.8\textrm{ MB/image}**).

<!--en:93b55dbe-->
- **Giai đoạn sâu ($256 \to 256$ ở cỡ $56^2$):** Trọng số rất lớn ($590\textrm{K}$ tham số = **$2.36\textrm{ MB}**), kích hoạt nhỏ hơn $4\times$ ($3.2\textrm{ MB/image}$).

<!--en:0e5dca4e-->
- **Quy tắc tràn bộ nhớ khi huấn luyện:** VRAM của GPU bị chi phối bởi **kích thước batch $\times$ các bản đồ đặc trưng độ phân giải cao ở đầu mạng**.

<!--en:e1143667-->
::: {.slide title="Tích chập 1×1: một MLP theo kênh trên từng điểm ảnh"}

<!--en:e3fcb98d-->
[Trộn kênh không kèm gom tụ không gian]{.kicker}

<!--en:cfb5d8de-->
Khi $k_\textrm{h} = k_\textrm{w} = 1$, cửa sổ không gian chỉ phủ đúng một điểm ảnh $(i, j)$ – vậy phép tích chập $1 \times 1$ thực chất tính gì?

<!--en:cdce3af1-->
- **Tầng kết nối đầy đủ dùng chung trên toàn không gian:** Tại mỗi điểm ảnh $(i, j)$, nó nhân vector $c_\textrm{i}$ chiều của các kênh đầu vào với cùng một ma trận trọng số $\mathbf{K}$ cỡ $c_\textrm{o} \times c_\textrm{i}$.

<!--en:d96a2a05-->
- **Vai trò:** Trộn đặc trưng chéo kênh, chiếu tăng hoặc giảm số kênh ($c_\textrm{i} \to c_\textrm{o}$) và đưa thêm tính phi tuyến trên từng điểm ảnh (khi đi kèm ReLU).

<!--en:519a917e-->
::: {.slide title="Lập trình tích chập 1×1 thành một phép nhân ma trận"}

<!--en:dd506663-->
[Đổi kích thước (c_i, H, W) sang (c_i, H*W) không cần nhân bản kiểu im2col]{.kicker}

<!--en:7073f7c0-->
::: {.slide title="Cổ chai 1×1: giảm 8.5× số tham số và MAC"}

<!--en:8243e380-->
[Phá vỡ chi phí c_i * c_o của các phép tích chập 3×3 rộng]{.kicker}

<!--en:458f4642-->
- **Tầng $3 \times 3$ trực tiếp ($256 \to 256$):** Tốn $589{,}824$ trọng số và $1.85 \times 10^9$ MAC ở độ phân giải $56 \times 56$.

<!--en:fa0351f2-->
- **Cổ chai ($256 \xrightarrow{1\times 1} 64 \xrightarrow{3\times 3} 64 \xrightarrow{1\times 1} 256$):** Chỉ dùng $16{,}384 + 36{,}864 + 16{,}384 = 69{,}632$ trọng số (**giảm $8.5\times$**).

<!--en:f6ba3d9c-->
- **Phép phi tuyến bắt buộc:** Xen kẽ ReLU ngăn 3 tầng tuyến tính chập lại thành một ma trận hạng 64 duy nhất.

<!--en:ec1d20c1-->
::: {.slide title="Vượt ra ngoài cổ chai 1×1: tích chập theo nhóm và theo chiều sâu"}

<!--en:7f00cbed-->
[Phân tách kết nối kênh toàn phần trong các CNN hiện đại]{.kicker}

<!--en:73317876-->
- **Tích chập theo nhóm ($g$ nhóm):** Chia kênh thành $g$ nhóm độc lập, giảm số trọng số và MAC đi $g\times$ (ResNeXt, RegNet).

<!--en:7ff32900-->
- **Tách biệt chiều sâu ($g = c_\textrm{i}$ kèm tầng $1 \times 1$):** Tách lọc không gian ($c_\textrm{i} k^2$) khỏi trộn kênh ($c_\textrm{o} c_\textrm{i}$), tiết kiệm $\approx 8\text{--}9\times$ trên các tầng $3 \times 3$ (MobileNet, ConvNeXt).

<!--en:fa526291-->
::: {.slide title="Kiểm tra khái niệm: số học đa kênh và quy luật mở rộng"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:fe04b7e4-->
Hãy thực hiện ba phép tính sau:

<!--en:911e1641-->
1. **Tương quan chéo bằng tay:** Với đầu vào hai kênh cỡ $3 \times 3$ và hạt nhân cỡ $2 \times 2$ trong ví dụ giải tay trước đó, ta đã tìm được $[\mathbf{Y}]_{0,0} = 19 + 37 = 56$. Hãy tính phần tử hàng một, cột hai $[\mathbf{Y}]_{0,1}$.

<!--en:b55b74ef-->
2. **Tầng tích chập thứ hai của LeNet:** Ánh xạ từ $c_\textrm{i} = 6$ sang $c_\textrm{o} = 16$ kênh bằng các hạt nhân không đệm cỡ $5 \times 5$ trên đầu vào cỡ $14 \times 14$. Kích thước đầu ra, số lượng tham số và số phép nhân-cộng là bao nhiêu?

<!--en:020b07fd-->
3. **Phép thử nhân đôi độ phân giải:** Nếu bạn nhân đôi độ phân giải ảnh đầu vào từ $224 \times 224$ lên $448 \times 448$, thì (a) số tham số, (b) số phép nhân-cộng và (c) bộ nhớ kích hoạt của một tầng tích chập thay đổi chính xác bao nhiêu lần?

<!--en:2bc32333-->
**Đáp án:**
(1) Cửa sổ góc trên phải của kênh 0: $1{\cdot}0 + 2{\cdot}1 + 4{\cdot}2 + 5{\cdot}3 = 25$. Cửa sổ góc trên phải của kênh 1: $2{\cdot}1 + 3{\cdot}2 + 5{\cdot}3 + 6{\cdot}4 = 47$. Tổng: $25 + 47 = 72$.
(2) Kích thước đầu ra: $16 \times 10 \times 10$. Số tham số: $16 \times 6 \times 25 + 16 = 2{,}416$. Số MAC: $10^2 \times 2{,}400 = 240{,}000$.
(3) (a) Tham số: **$1\times$** (không đổi); (b) Phép nhân-cộng: **$4\times$** ($h_\textrm{o} w_\textrm{o}$ tăng bốn lần); (c) Bộ nhớ kích hoạt: **$4\times$**.

<!--en:ba43a2dd-->
::: {.slide title="Tóm tắt và các ý chính"}

<!--en:ce12e85f-->
[Tổng hợp mục]{.kicker}

<!--en:ec7742dc-->
| Khái niệm / cơ chế | Dạng toán học / tensor | Chi phí mở rộng | Vai trò kiến trúc |

<!--en:e0bc0b35-->
| **Tích chập đa đầu vào** | $\mathbf{Y} = \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_c$ | $\mathsf{K} \in \mathbb{R}^{c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}}$ | Hợp nhất tín hiệu màu sắc hoặc đa đặc trưng qua các kênh |

<!--en:54409a32-->
| **Tích chập đa đầu ra** | $\mathbf{Y}_o = u_o + \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_{o,c}$ | $c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$ tham số | Trích xuất $c_\textrm{o}$ bản đồ đặc trưng song song; tăng lên khi $H, W$ co lại |

<!--en:e86127d9-->
| **Tính toán và bộ nhớ** | $\textrm{MACs} = h_\textrm{o} w_\textrm{o} c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$ | $\textrm{Activations} = h_\textrm{o} w_\textrm{o} c_\textrm{o}$ | Các tầng đầu thống trị RAM; các tầng sâu và rộng thống trị số tham số |

<!--en:fab47780-->
| **Tích chập $1 \times 1$** | $\mathbf{Y} = \textrm{reshape}(\mathbf{K}\,\textrm{reshape}(\mathsf{X}))$ | $c_\textrm{o} c_\textrm{i} + c_\textrm{o}$ tham số | MLP theo kênh trên từng điểm ảnh; phép chiếu cổ chai giảm $8.5\times$ chi phí |

<!--en:59564370-->
**Tiếp theo (§{sec_pooling}):** Cách tóm tắt các lân cận cục bộ, hấp thụ những rung lắc không gian nhỏ và thu gọn bản đồ đặc trưng không gian thành vector bất biến tịnh tiến thông qua **các tầng gộp**.
