<!--en:33d3b96b-->
# Tích chập cho ảnh

<!--en:852f5868-->
Trong :numref:`sec_why-conv`, chúng ta đã suy ra tầng tích chập trên giấy từ hai nguyên lý hình học: tính đẳng biến tịnh tiến và tính cục bộ. Giờ đây ta sẽ xem công thức ấy thực sự tính toán điều gì trên một bức ảnh, và liệu hạ gradient có thể tự động khám phá ra các hạt nhân hữu ích từ dữ liệu hay không.

<!--en:55f0a41b-->
Hãy xét bài toán xác định các biên dọc nơi một vùng sáng tiếp giáp một vùng tối. Trừ đi điểm ảnh lân cận ngay bên phải của mỗi điểm ảnh ($[\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$) sẽ cho kết quả bằng 0 bên trong các vùng đồng nhất, bằng $+1$ nơi màu trắng chuyển sang màu đen và bằng $-1$ nơi màu đen chuyển lại sang màu trắng. Quét bộ phát hiện hai trọng số $(1, -1)$ qua mọi vị trí hợp lệ trên ảnh sẽ tạo ra một *bản đồ biên* (edge map). Trong mục này, ta lập trình phép tương quan chéo hai chiều, kiểm thử bộ phát hiện biên thiết kế thủ công, để hạ gradient tự *học* $(1, -1)$ trực tiếp từ dữ liệu, chỉ ra cách biến phép tích chập thành một phép nhân ma trận duy nhất (*im2col*), rồi suy ra quy luật xếp chồng các tầng làm mở rộng vùng tiếp nhận của một đơn vị như thế nào.

<!--en:47958ed8-->
## Tương quan chéo

<!--en:5e4296fe-->
### Phép toán

<!--en:ae7e906d-->
Tạm gác các kênh sang một bên, giả sử đầu vào $\mathbf{X}$ là ma trận cỡ $n_\textrm{h} \times n_\textrm{w}$ và hạt nhân $\mathbf{K}$ là ma trận cỡ $k_\textrm{h} \times k_\textrm{w}$. Hạt nhân xác định một *cửa sổ* trượt có kích thước $k_\textrm{h} \times k_\textrm{w}$. Đặt góc trên bên trái của cửa sổ tại $(i, j)$, ta nhân từng phần tử của mảnh đầu vào nằm dưới cửa sổ với $\mathbf{K}$ rồi cộng các tích lại để thu được phần tử đầu ra tại $(i, j)$:

<!--en:3688b38b-->
Đây là phép *tương quan chéo hai chiều* (two-dimensional cross-correlation) của $\mathbf{X}$ với $\mathbf{K}$, ký hiệu là $\mathbf{Y} = \mathbf{X} \star \mathbf{K}$ với chỉ số đánh từ 0 khớp với mã nguồn. Trong khi :numref:`sec_why-conv` đặt tâm độ lệch đối xứng từ $-\Delta$ đến $\Delta$, cách neo tại góc trên bên trái chỉ sai khác một độ dịch cố định $\Delta$ mà lại xử lý rất tự nhiên các hạt nhân kích thước chẵn (như hạt nhân $2 \times 2$ hay bộ phát hiện biên $1 \times 2$ của ta) vốn không có điểm ảnh chính tâm.

<!--en:fa1b7da9-->
![Tương quan chéo hai chiều. Các ô tô đậm là phần tử đầu ra đầu tiên cùng các phần tử đầu vào và hạt nhân dùng để tính ra nó: $0\times0+1\times1+3\times2+4\times3=19$.](../img/correlation.svg)

<!--en:2f8e5deb-->
Trong :numref:`fig_correlation`, ta trượt hạt nhân cỡ $2 \times 2$ qua đầu vào cỡ $3 \times 3$ từng điểm ảnh một, từ trái sang phải và từ trên xuống dưới. Cửa sổ nằm lọt vừa vặn ở bốn vị trí, sinh ra đầu ra kích thước $2 \times 2$:

<!--en:4741e012-->
Lưu ý rằng đầu ra co ngắn đi đôi chút dọc theo mỗi trục vì hạt nhân phải nằm trọn bên trong đầu vào. Đặt một cửa sổ rộng $k$ vào chiều dài $n$ để lại $n - k + 1$ vị trí hợp lệ, nên kích thước đầu ra là

<!--en:12d81c14-->
Vì thế, đầu vào cỡ $3 \times 3$ đi với hạt nhân cỡ $2 \times 2$ cho đầu ra cỡ $2 \times 2$, ảnh cỡ $6 \times 8$ đi với hạt nhân cỡ $1 \times 2$ cho đầu ra cỡ $6 \times 7$, và ảnh Fashion-MNIST cỡ $28 \times 28$ đi với hạt nhân cỡ $5 \times 5$ cho đầu ra cỡ $24 \times 24$. Bất cứ khi nào muốn bảo toàn kích thước không gian, ta bao quanh đầu vào bằng một viền số không (*đệm*), kỹ thuật sẽ được khảo sát cùng với sải bước và độ giãn trong :numref:`sec_padding`.

<!--en:869d223f-->
### Lập trình

<!--en:6a869f7c-->
Ta lập trình trực tiếp :eqref:`eq_corr2d` trong hàm `corr2d` bằng hai vòng lặp lồng nhau duyệt qua mọi tọa độ đầu ra.

<!--en:81e1f383-->
Để kiểm chứng `corr2d` đối chiếu với phép tính tay trong :numref:`fig_correlation`, ta tạo tensor đầu vào `X` cỡ $3 \times 3$ cùng hạt nhân `K` cỡ $2 \times 2$ rồi tính `corr2d(X, K)`.

<!--en:f567e1b2-->
Đầu ra tái tạo khớp từng phần tử với :numref:`fig_correlation` (và như đã chỉ ra trong :numref:`sec_why-conv`, phép tích chập toán học chặt chẽ với hạt nhân lật ngược $\mathbf{K}'$ cũng học ra chính xác cùng một họ tầng, nên ta theo đúng thuật ngữ thông dụng của học sâu và gọi tương quan chéo là "tích chập").

<!--en:bfe11c62-->
## Tầng tích chập

<!--en:2cdc020d-->
### Cấu trúc tầng

<!--en:c6371ece-->
Một tầng tích chập hai chiều lấy tương quan chéo giữa đầu vào với một hạt nhân học được rồi cộng thêm một hệ số điều chỉnh vô hướng. Giống hệt trọng số MLP trong :numref:`chap_perceptrons`, ta khởi tạo hạt nhân từ phân phối $\mathcal{N}(0, 0.01^2)$ và hệ số điều chỉnh bằng 0. Dưới đây, lớp `Conv2D` đăng ký cả hai tham số và gọi `corr2d` trong lượt truyền xuôi; một tầng có hạt nhân cao $h$ và rộng $w$ được gọi là tầng tích chập $h \times w$.

<!--en:29cd9061-->
Khác với tầng kết nối đầy đủ, tầng tích chập không bị khóa cứng vào một độ phân giải đầu vào cố định vì tham số của nó chỉ phụ thuộc kích thước hạt nhân. Chính cùng một tầng $2 \times 2$ ấy (tổng cộng 5 tham số) xử lý được cả tensor `X` cỡ $3 \times 3$ lẫn một bức ảnh cỡ $6 \times 8$, trả về các đầu ra có kích thước lần lượt là $2 \times 2$ và $5 \times 7$:

<!--en:c9e5aa07-->
### Phát hiện biên

<!--en:3d9a357b-->
Bây giờ ta kiểm thử bộ phát hiện biên dọc ở phần mở đầu trên một bức ảnh tổng hợp cỡ $6 \times 8$ có bốn cột giữa màu đen (`0`) và các cột ngoài màu trắng (`1`).

<!--en:68513ff0-->
Ta định nghĩa hạt nhân $1 \times 2$

<!--en:eb45803b-->
Tại mỗi vị trí $(i, j)$, hạt nhân này tính *sai phân hữu hạn* theo phương ngang $[\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$, một xấp xỉ rời rạc (sai khác dấu) cho đạo hàm theo phương ngang của độ sáng, vốn triệt tiêu trên các vùng phẳng và vọt lên tại bất kỳ nơi nào cường độ sáng nhảy bậc.

<!--en:e810b3a9-->
Lấy tương quan chéo giữa ảnh sọc dọc `X` cỡ $6 \times 8$ với hạt nhân sai phân ngang `K` cỡ $1 \times 2$ qua `corr2d(X, K)` sinh ra bản đồ biên `Y` cỡ $6 \times 7$:

<!--en:568358e4-->
Đúng như dự đoán, `Y` phát tín hiệu `+1` dọc theo ranh giới trắng-sang-đen, `-1` dọc theo ranh giới đen-sang-trắng và bằng `0` ở mọi nơi khác. Áp dụng chính hạt nhân đó lên bức ảnh đã chuyển vị (biến sọc dọc thành sọc ngang) trả về toàn số không:

<!--en:71c591a4-->
Rõ ràng `[1, -1]` chỉ phản ứng với các biên dọc. Muốn phát hiện biên ngang, biên chéo, góc hay kết cấu bề mặt, ta cần những hạt nhân hoàn toàn khác.

<!--en:f0af4887-->
### Học một hạt nhân

<!--en:61cacfaf-->
Thiết kế thủ công `[1, -1]` rất dễ khi ta đã biết đích xác đặc trưng mình cần, nhưng không kỹ sư nào có thể tự tay chỉ định hàng nghìn bộ lọc trung gian xuyên suốt một mạng sâu. Liệu hạ gradient có thể khôi phục lại hạt nhân `[1, -1]` chỉ từ cặp đầu vào–đầu ra `(X, Y)` hay không? Ta kiểm chứng điều này bằng tầng tích chập 2D tích hợp sẵn của từng framework (bỏ hệ số điều chỉnh và khởi tạo trọng số từ $\mathcal{N}(0, 0.01^2)$), cực tiểu hóa tổng sai số bình phương trên tất cả 42 phần tử đầu ra qua 10 bước cập nhật gradient ở tốc độ học $0.03$. Vì các tầng tích hợp sẵn yêu cầu tensor 4D có cả trục batch và trục kênh (:numref:`sec_channels`), ta đổi kích thước `X` và `Y` cho phù hợp.

<!--en:c29c5d61-->
Ban đầu mất mát nằm gần mức 12 (hạt nhân ngẫu nhiên gần bằng 0 đoán lệch cả 12 điểm ảnh biên mang giá trị $\pm 1$ một lượng xấp xỉ 1), và chỉ sau 9 bước nó đã tụt xuống dưới 0.01. Kiểm tra hạt nhân học được xác nhận kết quả mạng đã tìm ra:

<!--en:67d25b0b-->
Cả hai phần tử đều rơi vào phạm vi khoảng 0.02 quanh `[1, -1]`. Không dòng nào trong vòng lặp này được lập trình sẵn khái niệm về biên: chỉ từ tín hiệu mất mát, hạ gradient đã tự mình khám phá ra bộ lọc. Ở đây ta giám sát trực tiếp một tầng đơn lẻ bằng `Y`; trong một mạng CNN sâu, lan truyền ngược học đồng thời hạt nhân của mọi tầng theo kiểu đầu-cuối chỉ từ hàm mất mát của tác vụ cuối cùng.

<!--en:0b85caf9-->
## Tích chập dưới dạng phép nhân ma trận

<!--en:5bdffcd7-->
Mặc dù các vòng lặp lồng nhau trong `corr2d` làm toán học trở nên minh bạch, việc duyệt từng điểm ảnh đầu ra một trong Python lại quá chậm đối với các tác vụ thực tế. Một cách khắc phục kinh điển – và đến nay vẫn là một trong những thuật toán được các thư viện lựa chọn – là viết lại phép tương quan chéo thành một phép nhân ma trận lớn duy nhất, đúng phép toán mà GPU thực thi ở tốc độ đỉnh. Hãy để ý rằng mỗi phần tử đầu ra trong :numref:`fig_correlation` đơn giản là tích vô hướng giữa hạt nhân đã trải phẳng gồm $k_\textrm{h} k_\textrm{w}$ phần tử với cửa sổ đầu vào đã trải phẳng tương ứng. Trích xuất toàn bộ $(n_\textrm{h}-k_\textrm{h}+1)(n_\textrm{w}-k_\textrm{w}+1)$ cửa sổ rồi xếp chồng chúng thành các hàng sẽ tạo nên một ma trận mảnh (patch matrix); nhân ma trận này với hạt nhân đã trải phẳng sẽ tính ra toàn bộ phép tương quan chéo chỉ trong một bước. Phép biến đổi bố cục dữ liệu tiêu chuẩn này được gọi là *im2col* ("image to columns", hay thành các hàng trong cách viết ở đây). :numref:`fig_conv_im2col` thực hiện phép biến đổi đó trên ví dụ của :numref:`fig_correlation`.

<!--en:107554a5-->
![Biểu diễn phép tương quan chéo của :numref:`fig_correlation` thành một phép nhân ma trận duy nhất. Mỗi cửa sổ trong bốn cửa sổ $2 \times 2$ của đầu vào trở thành một hàng của ma trận mảnh, và nhân với hạt nhân đã trải phẳng cho ra đầu ra đã trải phẳng. Các ô tô đậm lần theo cửa sổ đầu tiên sang hàng của nó rồi tới giá trị đầu ra 19. Điểm ảnh trung tâm 4 nằm trong cả bốn cửa sổ nên xuất hiện ở mọi hàng.](../img/conv-im2col.svg)

<!--en:76713479-->
Sự đánh đổi ở đây là tốn thêm bộ nhớ đệm làm việc, bởi mỗi điểm ảnh bên trong bị nhân bản vào tối đa $k_\textrm{h} k_\textrm{w}$ mảnh. Dưới đây ta kiểm chứng trên ví dụ của :numref:`fig_correlation` rằng phép nhân ma trận đơn lẻ này khớp hoàn toàn với `corr2d`:

<!--en:3bcd7d8a-->
Sai khác bằng 0 tuyệt đối: chỉ một phép nhân ma trận đã tái tạo hoàn hảo `corr2d`.

<!--en:c30f2dea-->
Một cách tương đương, ta có thể trải *hạt nhân* thay vì đầu vào thành một ma trận dải thưa $\mathbf{W}$ nhân với ảnh đã trải phẳng – đúng là phiên bản tương tự trong không gian 2D của phần (c) của :numref:`fig_why_conv_weight_sharing`, nơi mọi hàng đều lặp lại cùng một nhóm nhỏ trọng số hạt nhân. Góc nhìn xem tích chập như một tầng kết nối đầy đủ có cấu trúc đưa ta khép kín vòng tròn quay về phép suy dẫn trong :numref:`sec_why-conv` (và phần bài tập sẽ dựng tường minh ma trận $\mathbf{W}$).

<!--en:ad4fc956-->
## Bản đồ đặc trưng và vùng tiếp nhận

<!--en:e7983df8-->
Một tầng tích chập đơn lẻ chỉ nhìn thấy một mảnh có kích thước bằng hạt nhân của nó, trong khi nhận diện trọn vẹn vật thể đòi hỏi phải tích hợp ngữ cảnh trên những vùng rộng hơn nhiều. Hãy nhớ lại từ :numref:`subsec_why-conv-channels` rằng đầu ra của tầng tích chập được gọi là *bản đồ đặc trưng* (feature map, chẳng hạn bản đồ biên dọc `Y` của ta). Với bất kỳ phần tử $x$ nào trên bản đồ đặc trưng, *vùng tiếp nhận* (receptive field) của nó là vùng trên ảnh đầu vào (hoặc ở một tầng đứng trước) mà các giá trị trong đó có thể ảnh hưởng tới $x$ trong quá trình truyền xuôi – mượn thuật ngữ sinh lý thần kinh từ :numref:`field_visual`.

<!--en:b36f221e-->
### Xếp chồng các tầng

<!--en:24a25ec4-->
Trong :numref:`fig_correlation`, phần tử đầu ra tô đậm `19` có vùng tiếp nhận $2 \times 2$ bao phủ bốn điểm ảnh góc trên bên trái của $\mathbf{X}$. Bây giờ hãy xếp chồng thêm tầng tích chập $2 \times 2$ *thứ hai* lên trên đầu ra $\mathbf{Y}$ cỡ $2 \times 2$ để sinh ra một số vô hướng duy nhất $z$: giá trị $z$ phụ thuộc vào cả bốn phần tử của $\mathbf{Y}$, mà bốn phần tử này hợp lại phụ thuộc vào toàn bộ chín phần tử của $\mathbf{X}$. Việc xếp chồng các tầng giúp mở rộng đều đặn vùng tiếp nhận theo độ sâu.

<!--en:f95c9394-->
Vùng tiếp nhận lớn nhanh tới mức nào? Mỗi tầng tích chập $k \times k$ vươn xa hơn $k - 1$ điểm ảnh so với một phần tử đơn lẻ ở đầu vào của nó, nên xếp chồng $L$ tầng có kích thước hạt nhân $k_1, \ldots, k_L$ tạo ra vùng tiếp nhận có chiều dài cạnh bằng

<!--en:b302e3ef-->
Với một chồng gồm $L$ tầng $3 \times 3$ liên tiếp, mỗi tầng cộng thêm 2 điểm ảnh, bao phủ vùng đầu vào cỡ $(2L + 1) \times (2L + 1)$: đạt $5 \times 5$ sau hai tầng và $7 \times 7$ sau ba tầng (:numref:`fig_conv_receptive_field`). Tốc độ tăng tuyến tính này thực chất là một lợi thế lớn chứ không phải lý do để tìm đến những hạt nhân khổng lồ: ba tầng $3 \times 3$ xếp chồng đạt cùng vùng tiếp nhận $7 \times 7$ như một tầng $7 \times 7$ duy nhất nhưng dùng ít tham số hơn hẳn ($3 \times 9 = 27$ trọng số so với 49 trên mỗi cặp kênh) đồng thời xen kẽ được ba phép phi tuyến thay vì chỉ một.

<!--en:39917513-->
![Vùng tiếp nhận của một đơn vị sau ba tầng một chiều có kích thước hạt nhân bằng 3. Các ô tô đậm là những đơn vị mà đơn vị trên cùng phụ thuộc vào, và các đoạn thẳng nối từng đơn vị với các đầu vào của nó. Mỗi tầng mở rộng vùng tiếp nhận thêm 2 đơn vị, đạt tới 7 đầu vào.](../img/conv-receptive-field.svg)

<!--en:48e4c9cc-->
### Vùng tiếp nhận hiệu dụng

<!--en:77d044db-->
Cần nhớ rằng $r$ đo vùng tiếp nhận *lý thuyết* (mọi điểm ảnh đầu vào có *bất kỳ* đường đi nào dẫn tới đơn vị đầu ra) mà chưa nói lên mức đóng góp thực sự mạnh yếu của từng điểm ảnh. Đo trực tiếp gradient theo đầu vào, :citet:`Luo.Li.Urtasun.ea.2016` đã chứng minh rằng vùng tiếp nhận *hiệu dụng* suy giảm rất nhanh khi rời xa tâm theo đường cong hình chuông xấp xỉ phân phối Gauss, ở cả mạng chưa huấn luyện lẫn mạng đã huấn luyện. Về lý thuyết, các đơn vị ở tầng sâu có thể nhìn rất xa trên ảnh, nhưng độ nhạy của chúng tập trung đậm đặc quanh vùng tâm.

<!--en:eed4e2a0-->
Đếm số đường đi sẽ giải thích ngay hình chuông đó. Một đầu vào nằm ở rìa vùng tiếp nhận chỉ nối tới đơn vị đầu ra qua đúng một chuỗi liên kết duy nhất, trong khi đầu vào ở chính tâm có thể đi theo rất nhiều lộ trình khác nhau qua các tầng trung gian. :numref:`fig_conv_rf_paths` đếm số đường đi cho tháp tầng trong :numref:`fig_conv_receptive_field`: đầu vào ở tâm có 7 đường đi tới đơn vị đỉnh trong khi mỗi đầu vào ở rìa chỉ có 1. Nếu mọi trọng số có độ lớn xấp xỉ nhau, tầm ảnh hưởng của một đầu vào sẽ tăng theo số lượng đường đi của nó.

<!--en:b92775ee-->
![Số lượng đường đi từ mỗi đơn vị tới đơn vị đỉnh của :numref:`fig_conv_receptive_field` (ba tầng một chiều có kích thước hạt nhân bằng 3). Mỗi con số bằng tổng số đường đi của các đơn vị mà ô đó truyền tới. Ô càng sẫm có càng nhiều đường đi so với các ô khác cùng tầng, và biểu đồ cột lặp lại số đếm của hàng đầu vào: 1, 3, 6, 7, 6, 3, 1.](../img/conv-rf-paths.svg)

<!--en:405695e8-->
Tầng cơ bản của ta vẫn còn hai khoảng trống thực tế: mọi phép tích chập không đệm đều làm co kích thước không gian đồng thời lấy mẫu quá ít ở các điểm ảnh sát viền, và một hạt nhân đơn lẻ chỉ phát hiện được một mẫu hình duy nhất. Ta sẽ giải quyết bài toán kích thước không gian cùng xử lý viền ngay tiếp theo trong :numref:`sec_padding`, rồi chuyển sang bản đồ đặc trưng đa kênh trong :numref:`sec_channels`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:92688a0c-->
Một tầng tích chập áp dụng phép tương quan chéo hai chiều với một hạt nhân học được cộng thêm hệ số điều chỉnh vô hướng, trượt hạt nhân qua mọi cửa sổ hợp lệ của đầu vào. Một hạt nhân sai phân hữu hạn đơn giản cỡ $1 \times 2$ là `[1, -1]` phát hiện được biên dọc ở bất kỳ đâu trên ảnh, và hạ gradient khôi phục lại đúng các trọng số đó chỉ từ dữ liệu đầu vào–đầu ra, hệt như cách các mạng CNN sâu học toàn bộ hệ thống phân cấp bộ lọc theo kiểu đầu-cuối. Phép tích chập toán học chỉ lật ngược hạt nhân nên không tạo ra khác biệt một khi hạt nhân được học từ dữ liệu. Tích chập có thể được tính bằng một phép nhân ma trận duy nhất (*im2col*), và việc xếp chồng $L$ tầng tích chập giúp mở rộng tuyến tính vùng tiếp nhận của mỗi đơn vị thêm $k_i - 1$ trên mỗi tầng.

<!--en:2294243a-->
## Bài tập

<!--en:6f4ddec6-->
1. [code] **Các hạt nhân thiết kế thủ công.** Hãy tự tay thiết kế một số hạt nhân.
    1. Cho vector chỉ phương $\mathbf{v} = (v_1, v_2)$, hãy xây dựng một hạt nhân phát hiện các biên vuông góc với $\mathbf{v}$, tức là các biên chạy theo hướng $(v_2, -v_1)$.
    1. Hãy suy ra toán tử sai phân hữu hạn cho đạo hàm bậc hai. Những cấu trúc nào trong ảnh phản ứng mạnh nhất với toán tử này?
    1. Kích thước tối thiểu của một hạt nhân để xấp xỉ được đạo hàm bậc $d$ là bao nhiêu?
    1. Bạn sẽ thiết kế hạt nhân làm mờ như thế nào? Vì sao ta lại muốn sử dụng một hạt nhân như vậy?
    1. Hãy nạp một bức ảnh chụp, chuyển sang đơn kênh và giảm mẫu xuống khoảng $100 \times 100$ điểm ảnh (`corr2d` chạy bằng vòng lặp trong Python). Hãy áp dụng bộ phát hiện biên, hạt nhân làm mờ và hạt nhân làm sắc nét "hai lần ánh xạ đồng nhất trừ đi bản làm mờ", rồi hiển thị từng kết quả bên cạnh ảnh gốc. Bản đồ biên của ảnh chụp thực tế cho thấy điều gì mà bản đồ biên của dải sọc đen không thể hiện được?

    *Phỏng theo Stanford CS231n, [Assignment 2](https://cs231n.github.io/assignments2024/assignment2/), notebook ConvolutionalNetworks.*

<!--en:ec8621f8-->
2. [code] **Biểu diễn tích chập bằng ma trận dải.** Ma trận mảnh trong :numref:`subsec_conv_matmul` trải đầu vào ra. Cách dựng ngược lại sẽ trải hạt nhân ra. Giả sử $\mathbf{X}$ là đầu vào cỡ $4 \times 4$, $\mathbf{K}$ là hạt nhân cỡ $3 \times 3$ và $\textrm{vec}(\cdot)$ là phép trải phẳng theo từng hàng.
    1. Hãy dựng ma trận $\mathbf{W}$ cỡ $4 \times 16$ thỏa mãn $\mathbf{W}\,\textrm{vec}(\mathbf{X}) = \textrm{vec}(\mathbf{Y})$, trong đó $\mathbf{Y}$ là tương quan chéo của $\mathbf{X}$ với $\mathbf{K}$. Mỗi hàng có bao nhiêu phần tử khác không, và có bao nhiêu giá trị phân biệt xuất hiện trong $\mathbf{W}$?
    1. Hãy lập trình dựng $\mathbf{W}$ từ `K` và xác nhận rằng tích ma trận tái tạo đúng `corr2d(X, K)`.
    1. Với đầu vào cỡ $n \times n$ và hạt nhân cỡ $k \times k$, hãy đếm tổng số phần tử của $\mathbf{W}$ khi lưu dưới dạng mảng dày đặc, số phần tử khác không của $\mathbf{W}$ và số phần tử của ma trận mảnh. Mỗi đại lượng này tăng theo $n$ như thế nào?
    1. Hãy giữ nguyên khuôn mẫu thưa của $\mathbf{W}$ nhưng cho mỗi hàng bộ $k^2$ giá trị riêng của nó. Kết quả thu được là một tầng kết nối cục bộ: chính là tensor bậc bốn $\mathsf{V}$ của :numref:`sec_why-conv` trong $[\mathbf{H}]_{i,j} = [\mathbf{U}]_{i,j} + \sum_{a,b} [\mathsf{V}]_{i,j,a,b}[\mathbf{X}]_{i+a,j+b}$, giới hạn trong cửa sổ độ lệch $(a, b)$ cỡ $k \times k$ trước khi tính đẳng biến tịnh tiến buộc các trọng số phải dùng chung. Với đầu vào cỡ $n \times n$, hãy đếm số tham số của tầng này, của tầng kết nối đầy đủ có cùng kích thước đầu vào và đầu ra, và của tầng tích chập.

    *Phỏng theo CMU 11-785, [Homework 2 Part 1](https://deeplearning.cs.cmu.edu/S21/index.html).*

<!--en:54bcee26-->
3. [code] **Vùng tiếp nhận hiệu dụng.** ● Vùng tiếp nhận lý thuyết $r$ trong mục này giới hạn những đầu vào nào *có thể* ảnh hưởng đến một đầu ra; vùng tiếp nhận hiệu dụng đo lường mức ảnh hưởng thực sự của chúng :cite:`Luo.Li.Urtasun.ea.2016`. Hãy dựng một chồng gồm $L$ tầng tích chập đơn kênh $3 \times 3$ không đệm, không hệ số điều chỉnh và không có phép phi tuyến trên đầu vào cỡ $32 \times 32$, sử dụng tầng tích hợp sẵn trong :numref:`subsec_learning_kernel`. Hãy rút ngẫu nhiên độc lập mọi phần tử hạt nhân từ phân phối chuẩn tắc.
    1. Với $L = 3$ và một lần rút ngẫu nhiên các hạt nhân, hãy lan truyền ngược một gradient đơn vị từ một đơn vị đầu ra gần tâm của tầng cuối cùng về đầu vào rồi vẽ độ lớn của gradient đầu vào. Hãy so sánh miền giá trị khác không của nó với vùng tiếp nhận lý thuyết $7 \times 7$, và cho biết độ lớn đạt cực đại ở đâu.
    1. Hãy lấy trung bình bình phương gradient đầu vào qua 500 lần rút hạt nhân, ứng với $L = 3$ và ứng với $L = 10$. Hãy cộng gộp mỗi bản đồ trung bình theo các hàng rồi chuẩn hóa biên dạng theo cột thu được sao cho tổng bằng 1. Tỷ số giữa độ lệch chuẩn của biên dạng đó với độ dài cạnh lý thuyết $2L + 1$ thay đổi như thế nào theo độ sâu?
    1. :numref:`fig_conv_rf_paths` đếm số đường đi cho $L = 3$ trong không gian một chiều. Hãy chứng minh rằng với $L$ tổng quát, kỳ vọng của bình phương gradient đầu vào sau khi cộng theo hàng tỷ lệ thuận với phép tích chập của $L$ bản sao vector $(1, 1, 1)$. Hãy suy ra quy luật tăng của độ lệch chuẩn biên dạng đã chuẩn hóa theo $L$.

<!--en:6ab5b67c-->
4. [code] **Lượt truyền ngược của phép tích chập.** ● Gọi $\mathbf{Y}$ là tương quan chéo đơn kênh giữa đầu vào $\mathbf{X}$ và hạt nhân $\mathbf{K}$ được tính bởi `corr2d`, và gọi $\ell$ là hàm mất mát vô hướng chỉ phụ thuộc vào $\mathbf{X}$ và $\mathbf{K}$ thông qua $\mathbf{Y}$.
    1. Hãy suy ra biểu thức của $\partial \ell/\partial \mathbf{K}$ và $\partial \ell/\partial \mathbf{X}$ theo $\partial \ell/\partial \mathbf{Y}$, theo phong cách các phương trình lan truyền ngược trong :numref:`sec_backprop`.
    1. Hãy lập trình biểu thức $\partial \ell/\partial \mathbf{K}$ của bạn mà không dùng vi phân tự động cho hàm mất mát $\ell = \sum_{i,j} G_{ij} Y_{ij}$, trong đó $\mathbf{G}$ là một ma trận ngẫu nhiên cố định có cùng kích thước với $\mathbf{Y}$. Hãy so sánh kết quả với gradient sai phân hữu hạn trung tâm có cỡ bước $10^{-2}$ trên cặp `X` và `K` ngẫu nhiên nhỏ, và báo cáo sai số tương đối lớn nhất.
    1. Hãy đối chiếu biểu thức $\partial \ell/\partial \mathbf{K}$ của bạn với gradient hạt nhân do vi phân tự động tính ra trong thí nghiệm ở :numref:`subsec_learning_kernel`.

    *Phỏng theo Michael Nielsen, [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap6.html), Chương 6, và Stanford CS231n, [Assignment 2](https://cs231n.github.io/assignments2024/assignment2/), notebook ConvolutionalNetworks.*

<!--en:657a396a-->
[Thảo luận](https://d2l.discourse.group/t/65)

<!--en:63c44b48-->
[Thảo luận](https://d2l.discourse.group/t/66)

<!--en:00b73d0b-->
[Thảo luận](https://d2l.discourse.group/t/271)

<!--en:b79af65b-->
[Thảo luận](https://d2l.discourse.group/t/17996)

<!--en:91b0010d-->
Tích chập cho ảnh<br>**tương quan chéo 2D · phát hiện biên · hạt nhân học từ dữ liệu · im2col · vùng tiếp nhận**

<!--en:1d94295a-->
::: {.slide title="Phát hiện biên cục bộ trên toàn ảnh"}

<!--en:687ed302-->
[Động lực và mô hình tư duy cốt lõi]{.kicker}

<!--en:05fceed0-->
- **Ảnh kiểm thử tổng hợp $6 \times 8$:** Các cột ngoài màu trắng (`1`) bao quanh một dải dọc màu đen gồm 4 cột (`0`).

<!--en:71e700b3-->
- **Sai phân hữu hạn ngang:** Quét $\mathbf{K} = [1, -1]$ sẽ tính $[\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$, phát tín hiệu `+1` ở biên trắng-sang-đen và `-1` ở biên đen-sang-trắng.

<!--en:957dc033-->
- **Học từ dữ liệu so với thiết kế thủ công:** Các mạng CNN sâu tự động khám phá hàng nghìn hạt nhân như vậy thông qua hạ gradient.

<!--en:cb1045e1-->
::: {.slide title="Phép tương quan chéo 2D"}

<!--en:17bcece5-->
[Tích trong trên cửa sổ trượt]{.kicker}

<!--en:8d45aae8-->
Cho ma trận đầu vào $\mathbf{X}$ cỡ $n_\textrm{h} \times n_\textrm{w}$ và hạt nhân $\mathbf{K}$ cỡ $k_\textrm{h} \times k_\textrm{w}$, phép tương quan chéo 2D ký hiệu $\mathbf{Y} = \mathbf{X} \star \mathbf{K}$ đặt góc trên bên trái của cửa sổ tại $(i, j)$ rồi cộng các tích từng phần tử:

<!--en:e484380c-->
- **Neo ở góc trên trái:** Chỉ số đánh từ 0 với $a, b \ge 0$ khớp với cách đánh chỉ số mảng trong mã nguồn và xử lý gọn các hạt nhân cỡ chẵn (như $2 \times 2$ hay $1 \times 2$).

<!--en:137c0980-->
- **Phần tử đầu ra tô đậm góc trên trái $(0,0)$:**
  $0\cdot 0 + 1\cdot 1 + 3\cdot 2 + 4\cdot 3 = 19$.

<!--en:575c4aea-->
::: {.slide title="Vị trí cửa sổ hợp lệ và kích thước không gian đầu ra"}

<!--en:7eda4531-->
[Vì sao tích chập không đệm làm co nhỏ lưới điểm ảnh]{.kicker}

<!--en:891243ae-->
- **Số vị trí đặt cửa sổ hợp lệ:** Một cửa sổ cỡ $k_\textrm{h} \times k_\textrm{w}$ đặt lọt vào lưới cỡ $n_\textrm{h} \times n_\textrm{w}$ tại đúng $n - k + 1$ vị trí trên mỗi trục.

<!--en:55cc8c32-->
- **Ví dụ kích thước:** $3 \times 3 \star 2 \times 2 \to 2 \times 2$ ($19, 25, 37, 43$); $28 \times 28 \star 5 \times 5 \to 24 \times 24$.

<!--en:1e3463da-->
::: {.slide title="Lập trình tương quan chéo 2D bằng mã nguồn"}

<!--en:07566992-->
[Lập trình trực tiếp bằng vòng lặp lồng nhau]{.kicker}

<!--en:202aa5d3-->
Hàm `corr2d` cấp phát tensor đầu ra cỡ $(n_\textrm{h} - k_\textrm{h} + 1) \times (n_\textrm{w} - k_\textrm{w} + 1)$ và tính mỗi phần tử bằng tổng của `X[i:i+h, j:j+w] * K`:

<!--en:bef130ba-->
Mỗi bước lặp cắt một cửa sổ con cỡ $k_\textrm{h} \times k_\textrm{w}$ từ `X`, nhân từng phần tử với `K` rồi gom lại bằng `sum`.

<!--en:4ee9f6b1-->
::: {.slide title="Kiểm chứng corr2d và sự tương đương khi lật hạt nhân"}

<!--en:2b0be423-->
[Tương quan chéo so với tích chập toán học]{.kicker}

<!--en:74b9b745-->
- **Hạt nhân xoay 180° ký hiệu $\mathbf{K}'$:** Tương quan chéo với $\mathbf{K}$ bằng đúng tích chập với $[\mathbf{K}']_{a,b} = [\mathbf{K}]_{-a,-b}$.

<!--en:5c8af7cd-->
- **Lớp hàm học được đồng nhất:** Các framework tính tương quan chéo và gọi luôn là tích chập.

<!--en:a69e29b5-->
::: {.slide title="Xây dựng mô-đun tầng tích chập 2D"}

<!--en:55763603-->
[Trọng số hạt nhân học được cộng hệ số điều chỉnh vô hướng]{.kicker}

<!--en:5b8bad24-->
Một tầng tích chập bọc quanh `corr2d` bằng tham số trọng số học được cỡ $k_\textrm{h} \times k_\textrm{w}$ (khởi tạo từ $\mathcal{N}(0, 0.01^2)$) và một hệ số điều chỉnh vô hướng (khởi tạo bằng $0$):

<!--en:c16d97d6-->
::: {.slide title="Tính độc lập độ phân giải của tầng tích chập"}

<!--en:a7d1e48f-->
[Số tham số cố định trên mọi kích thước đầu vào tùy ý]{.kicker}

<!--en:53a2bce7-->
- **Tách rời khỏi $H \times W$:** Đúng 5 tham số ấy (hạt nhân $2 \times 2$ + 1 hệ số điều chỉnh) xử lý được đầu vào $3 \times 3$, cỡ $6 \times 8$ hay ảnh hàng triệu điểm ảnh mà không cần đổi kích thước trọng số.

<!--en:017fec24-->
::: {.slide title="Dựng ảnh tổng hợp chứa biên dọc"}

<!--en:896e641c-->
[Mẫu kiểm thử nhị phân 6×8]{.kicker}

<!--en:0a4b456b-->
Ta tạo ảnh kiểm thử `X` cỡ $6 \times 8$ mang giá trị 1 ở viền trái và phải cùng các số không trên bốn cột giữa (`X[:, 2:6] = 0`):

<!--en:dfc7e3e3-->
- **Các cột hằng từng khúc:** Cường độ sáng không đổi (`1` hoặc `0`) bên trong các cột $0\text{--}1$, cột $2\text{--}5$ và cột $6\text{--}7$, chỉ nhảy bậc tại ranh giới cột $1 \to 2$ và $5 \to 6$.

<!--en:3ce31cbe-->
::: {.slide title="Áp dụng hạt nhân sai phân hữu hạn ngang"}

<!--en:b37a1029-->
[Phát hiện biên dọc với K = [1, -1]]{.kicker}

<!--en:9be85019-->
Tương quan chéo giữa `X` và hạt nhân cỡ $1 \times 2$ là $\mathbf{K} = \begin{bmatrix} 1 & -1 \end{bmatrix}$ tính $[\mathbf{Y}]_{i,j} = [\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$ trên mọi cặp điểm ảnh kề ngang:

<!--en:f649cfae-->
- **Bản đồ biên có dấu:** Cột 1 phát tín hiệu `+1` (chuyển từ trắng sang đen), cột 5 phát tín hiệu `-1` (chuyển từ đen sang trắng) và mọi cột đồng nhất bên trong đều bằng `0`.

<!--en:e6d155be-->
::: {.slide title="Tính chọn lọc hướng của các hạt nhân phát hiện biên"}

<!--en:b525cde4-->
[Vì sao một hạt nhân đơn lẻ không thể phát hiện mọi hướng biên]{.kicker}

<!--en:38159de6-->
- **Mù trước biên ngang:** Chuyển vị `X` (`X.T`) làm các điểm lân cận theo chiều ngang giống hệt nhau, nên $[1, -1]$ xuất ra toàn số không.

<!--en:f0f30f76-->
- **Ngân hàng bộ lọc (§{sec_channels}):** Các tầng thị giác học nhiều kênh song song cho các hướng ngang, dọc và chéo.

<!--en:b755e31b-->
::: {.slide title="Học bộ phát hiện biên bằng hạ gradient"}

<!--en:86bbeea7-->
[Giám sát tầng tích chập tích hợp sẵn trên cặp (X, Y)]{.kicker}

<!--en:a569780c-->
- **Tensor 4D của framework:** Đổi kích thước `X` và `Y` thành tensor 4D (1 mẫu, 1 kênh) rồi cực tiểu hóa $\mathcal{L} = \|\hat{\mathbf{Y}} - \mathbf{Y}\|_2^2$ với $\eta = 0.03$.

<!--en:2489ce6e-->
::: {.slide title="Kiểm tra trọng số hạt nhân học được"}

<!--en:e49eaf11-->
[Vì sao mất mát ban đầu bằng 12 và hạt nhân hội tụ về [1, -1]]{.kicker}

<!--en:9cd1c645-->
- **Vì sao mất mát bắt đầu ở $12.0$:** Trọng số gần 0 dự đoán $\hat{Y} \approx 0$, đoán lệch mười hai điểm ảnh biên $\pm 1$ trong `Y` ($12 \times 1^2 = 12$).

<!--en:04d69b68-->
- **Hội tụ sau 10 bước:** Hạ gradient tự động khôi phục $[0.99, -0.99]$ từ dữ liệu.

<!--en:3ba929d2-->
::: {.slide title="Thực thi nhanh: tích chập bằng phép nhân ma trận"}

<!--en:1711f812-->
[Phép biến đổi im2col (từ ảnh sang cột)]{.kicker}

<!--en:a040f3d7-->
- **Một phép GEMM dày đặc duy nhất:** Trải phẳng mỗi cửa sổ $k_\textrm{h} \times k_\textrm{w}$ thành một hàng của ma trận `patches` $\in \mathbb{R}^{(h_\textrm{o} w_\textrm{o}) \times (k_\textrm{h} k_\textrm{w})}$ rồi nhân với $\textrm{vec}(\mathbf{K})$.

<!--en:1fb18ec4-->
- **Sự đánh đổi:** Đạt tốc độ đỉnh trên Tensor Core của GPU đổi lấy việc nhân bản bộ nhớ đệm mảnh lên $k_\textrm{h} k_\textrm{w}\times$.

<!--en:0d757cf6-->
::: {.slide title="Góc nhìn đối ngẫu: trải hạt nhân thành ma trận dải"}

<!--en:7f0defaa-->
[Phép nhân ma trận trọng số Toeplitz]{.kicker}

<!--en:5898ba57-->
Thay vì trải ảnh đầu vào thành các mảnh nhân bản, ta có thể trải *hạt nhân* thành một ma trận dải thưa $\mathbf{W}$ nhân với vector đầu vào đã trải phẳng $\textrm{vec}(\mathbf{X})$:

<!--en:dae51741-->
- **Dạng ma trận–vector:** $\textrm{vec}(\mathbf{Y}) = \mathbf{W}\,\textrm{vec}(\mathbf{X})$, trong đó $\mathbf{W}$ có $(n_\textrm{h}-k_\textrm{h}+1)(n_\textrm{w}-k_\textrm{w}+1)$ hàng và $n_\textrm{h} n_\textrm{w}$ cột.

<!--en:f0e86ee3-->
- **Liên hệ với §{sec_why-conv} và lan truyền ngược:** Mỗi hàng của $\mathbf{W}$ chứa cùng $k_\textrm{h} k_\textrm{w}$ phần tử hạt nhân dịch dần qua các cột (phần c), nhờ đó lượt truyền ngược theo $\mathbf{X}$ chỉ đơn giản là phép nhân với $\mathbf{W}^\top$ (tích chập chuyển vị).

<!--en:af8cf19a-->
::: {.slide title="Bản đồ đặc trưng và vùng tiếp nhận qua chiều sâu"}

<!--en:4eb965f3-->
[Tăng trưởng tuyến tính vùng tiếp nhận trong các tầng xếp chồng]{.kicker}

<!--en:5599a6e9-->
**Vùng tiếp nhận** của một đơn vị là vùng trên ảnh đầu vào gốc mà các điểm ảnh trong đó có thể ảnh hưởng tới giá trị kích hoạt của đơn vị ấy trong lượt truyền xuôi:

<!--en:eba74f75-->
- **Một tầng đơn ($L=1$):** Hạt nhân cỡ $k_1 \times k_1$ nhìn thấy một mảnh đầu vào cỡ $k_1 \times k_1$.

<!--en:01c175bf-->
- **Xếp chồng $L$ tầng sải bước 1:** Tầng thứ $i$ có kích thước hạt nhân $k_i$ vươn xa hơn $k_i - 1$ điểm ảnh dọc theo mỗi trục so với một phần tử của tầng $i-1$:
  $$r = 1 + \sum_{i=1}^{L} (k_i - 1)$$

<!--en:2bde5822-->
- **Xếp chồng $L$ tầng cỡ $3 \times 3$:** Mỗi tầng cộng thêm $3 - 1 = 2$ điểm ảnh, cho chiều dài cạnh $r = 2L + 1$ ($3 \to 5 \to 7$).

<!--en:cbb9e97a-->
::: {.slide title="Vì sao chồng sâu các hạt nhân 3×3 thắng một hạt nhân lớn"}

<!--en:95e46e70-->
[Hiệu quả tham số và sức biểu diễn phi tuyến]{.kicker}

<!--en:bd1d7cc0-->
- **Cùng vùng tiếp nhận $7 \times 7$:** Ba tầng $3 \times 3$ xếp chồng ($r = 1 + 2 + 2 + 2 = 7$) nhìn thấy đúng mảnh $7 \times 7$ như một tầng $7 \times 7$ duy nhất.

<!--en:755ac11a-->
- **Ít hơn 45% tham số:** Chỉ tốn $3 \times 9 c^2 = 27 c^2$ trọng số thay vì $49 c^2$ trên $c$ kênh.

<!--en:e3aa1086-->
- **Sức biểu diễn giàu hơn:** Hợp thành **3 hàm kích hoạt phi tuyến** thay vì 1 (quy tắc thiết kế cốt lõi của VGG trong §{sec_blocks}).

<!--en:9ec83bf6-->
::: {.slide title="Vùng tiếp nhận lý thuyết so với vùng tiếp nhận hiệu dụng"}

<!--en:72a52c3b-->
[Sự suy giảm độ nhạy dạng Gauss khi rời xa tâm]{.kicker}

<!--en:33bb377d-->
- **Vùng tiếp nhận lý thuyết ($r = 2L+1$):** Khung bao toàn bộ các điểm ảnh có *ít nhất một* đường đi tới đơn vị đầu ra.

<!--en:293436eb-->
- **Định lý giới hạn trung tâm:** Điểm ảnh ở tâm nối tới đầu ra qua số lượng đường đi tăng theo hàm mũ, còn điểm ảnh ở góc chỉ nối qua **1 đường đi duy nhất**.

<!--en:f47d181e-->
- **Vùng tiếp nhận hiệu dụng (Luo và cộng sự, 2016):** Độ lớn gradient theo đầu vào $\partial y / \partial \mathbf{X}$ suy giảm theo đường cong hình chuông Gauss với độ lệch chuẩn $\sigma \propto \sqrt{L}$.

<!--en:fac792d0-->
::: {.slide title="Kiểm tra khái niệm: tương quan chéo và vùng tiếp nhận"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:8fe554e5-->
Hãy kiểm tra mức nắm vững về kích thước đầu ra, `im2col` và số học vùng tiếp nhận:

<!--en:281c7c78-->
1. **Kích thước ma trận im2col:** Bạn áp dụng một hạt nhân đơn kênh không đệm cỡ $3 \times 3$ lên ảnh cỡ $10 \times 10$ qua `im2col`. Kích thước không gian của đầu ra là bao nhiêu, và kích thước chính xác của ma trận `patches` cùng vector hạt nhân đã trải phẳng là bao nhiêu?

<!--en:16976d18-->
2. **Độ sâu để bao trùm Fashion-MNIST:** Ở sải bước 1, cần xếp chồng bao nhiêu tầng $3 \times 3$ để vùng tiếp nhận lý thuyết của một đơn vị bao trùm trọn bức ảnh $28 \times 28$? Nếu dùng các tầng $5 \times 5$ thì cần bao nhiêu tầng?

<!--en:ab2e0d6a-->
3. **Dịch viền trong bài toán học biên:** Trong thí nghiệm học biên dọc trên ảnh $6 \times 8$, vì sao mất mát bắt đầu ở mức $\approx 12$, và mất mát ban đầu sẽ bằng bao nhiêu nếu dải đen kéo dài tới tận mép phải (`X[:, 2:8] = 0`)?

<!--en:250d6877-->
**Đáp án:**
(1) Kích thước đầu ra là $(10-3+1) \times (10-3+1) = 8 \times 8$ ($64$ phần tử đầu ra). Ma trận `patches` có kích thước $(64, 9)$ nhân với vector hạt nhân cỡ $(9, 1)$.
(2) Với tầng $3 \times 3$: $2L + 1 \ge 28 \implies L = 14$ tầng. Với tầng $5 \times 5$: $4L + 1 \ge 28 \implies L = 7$ tầng.
(3) Mỗi hàng trong 6 hàng đều có hai vị trí biên $\pm 1$ ($6 \times 2 \times 1^2 = 12$). Kéo dài dải đen tới tận viền phải sẽ xóa bỏ biên đen-sang-trắng bên phải, chỉ còn 1 biên mỗi hàng nên giảm một nửa mất mát ban đầu xuống $\approx 6$.

<!--en:ba43a2dd-->
::: {.slide title="Tóm tắt và các ý chính"}

<!--en:ce12e85f-->
[Tổng hợp mục]{.kicker}

<!--en:ebc1b04f-->
- **Tương quan chéo 2D và học biên:** Trượt $\mathbf{K}$ qua các cửa sổ hợp lệ ($(n_\textrm{h}-k_\textrm{h}+1)\times(n_\textrm{w}-k_\textrm{w}+1)$); hạ gradient học được $[1, -1]$ sau 10 bước.

<!--en:09efe4f0-->
- **Nhân ma trận im2col:** Đánh đổi mức nhân bản mảnh $k_\textrm{h} k_\textrm{w}\times$ để đạt thông lượng GEMM tối đa trên GPU.

<!--en:3af8acd0-->
- **Vùng tiếp nhận xếp chồng:** $r = 1 + \sum (k_i - 1) = 2L+1$ cho chồng tầng $3 \times 3$, với độ nhạy tập trung ở tâm theo phân phối Gauss.
