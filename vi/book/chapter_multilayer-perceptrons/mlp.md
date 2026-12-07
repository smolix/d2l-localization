<!--en:daab1405-->
# Perceptron đa tầng

<!--en:b74a442d-->
Trong :numref:`chap_classification`, hồi quy softmax chấm điểm từng hạng mục trang phục bằng cách lấy tổng có trọng số affine của các điểm ảnh đầu vào, $o_j = \sum_{i=1}^d x_i w_{ij} + b_j$. Dạng tuyến tính đó áp đặt sẵn hai hạn chế nghiêm trọng:

<!--en:f0655a23-->
1. **Tính đơn điệu:** Tăng đặc trưng $x_i$ luôn đẩy $o_j$ theo cùng một chiều (tăng nếu $w_{ij} > 0$, giảm nếu $w_{ij} < 0$). Thế nhưng nhiều quan hệ thực tế lại không đơn điệu: rủi ro sức khỏe của con người tăng lên bất cứ khi nào thân nhiệt lệch khỏi $37^\circ\textrm{C}$ theo *cả hai* chiều.

<!--en:e544564f-->
2. **Không có tương tác đặc trưng:** Tăng $x_i$ thêm một đơn vị làm thay đổi $o_j$ một lượng $w_{ij}$ bất kể giá trị của mọi tọa độ khác. Tuy nhiên, trong một bức ảnh, một điểm ảnh sáng tại $(13, 17)$ mang ý nghĩa hoàn toàn khác nhau tùy thuộc vào việc các điểm ảnh lân cận tạo thành cổ áo, tay áo hay quai túi xách.

<!--en:165d6340-->
:numref:`fig_mdl-mlp-temperature-risk` vẽ đồ thị cho ví dụ về thân nhiệt. Điểm số tuyến tính tốt nhất tăng dần theo nhiệt độ trên toàn miền, nên nó đánh giá bệnh nhân bị hạ thân nhiệt là an toàn nhất.

<!--en:8b60c68f-->
![Rủi ro sức khỏe theo thân nhiệt. Rủi ro thấp nhất ở gần $37^\circ\textrm{C}$ và tăng lên ở cả hai phía, trong khi điểm số tuyến tính chỉ có thể tăng hoặc giảm. Đường nét đứt là đường khớp tuyến tính bình phương tối thiểu trên miền được vẽ.](../img/mdl-mlp-temperature-risk.svg)

<!--en:15108105-->
*Perceptron đa tầng* (MLP) khắc phục cả hai hạn chế trên bằng cách chèn một hoặc nhiều *tầng ẩn* để biến đổi đầu vào thô thành các biểu diễn trung gian học được, áp dụng một ánh xạ affine nối tiếp một *hàm kích hoạt* phi tuyến trước khi tầng đầu ra tuyến tính đưa ra dự đoán cuối cùng. Trong mục này, chúng ta chứng minh rằng không mô hình tuyến tính nào giải được bài toán XOR bốn điểm, giải tường minh bài toán XOR bằng hai đơn vị ẩn ReLU, khảo sát lớp hàm mà mạng nông và mạng sâu có thể biểu diễn, đồng thời so sánh các hàm kích hoạt được sử dụng trong học sâu hiện đại.

<!--en:4ea3043f-->
## Giới hạn của mô hình tuyến tính: bài toán XOR

<!--en:bc5dfcbc-->
Minh họa rõ nét nhất cho tương tác đặc trưng chỉ dùng bốn điểm dữ liệu: bốn đỉnh của hình vuông đơn vị $\{0, 1\}^2$ được gán nhãn theo phép *hoặc loại trừ* (XOR), trong đó $y = 1$ khi và chỉ khi *đúng một* tọa độ bằng $1$:

<!--en:72e5ed0e-->
Hãy để ý sự tương tác: lật $x_1$ từ $0$ sang $1$ làm tăng $y$ khi $x_2 = 0$, nhưng lại làm giảm $y$ khi $x_2 = 1$.

<!--en:d2974410-->
**Mệnh đề.** Với mọi $w_1, w_2, b \in \mathbb{R}$, quy tắc quyết định tuyến tính "dự đoán lớp 1 nếu $w_1 x_1 + w_2 x_2 + b > 0$" phân loại sai ít nhất một trong bốn điểm XOR.

<!--en:da2de205-->
**Chứng minh.** Giả sử phản chứng rằng tồn tại $w_1, w_2, b$ phân loại đúng cả bốn đỉnh. Hai điểm thuộc lớp 1 là $(0, 1)$ và $(1, 0)$ đòi hỏi $w_2 + b > 0$ và $w_1 + b > 0$, cộng lại cho ta $w_1 + w_2 + 2b > 0$. Trong khi đó, hai điểm thuộc lớp 0 là $(0, 0)$ và $(1, 1)$ đòi hỏi $b \leq 0$ và $w_1 + w_2 + b \leq 0$, cộng lại cho ta $w_1 + w_2 + 2b \leq 0$, dẫn đến mâu thuẫn trực tiếp. $\blacksquare$

<!--en:a68fed3e-->
Về mặt hình học, hai đường chéo của hình vuông đơn vị có chung trung điểm $(1/2, 1/2)$ (:numref:`fig_mdl-mlp-xor-diagonals`), nơi mọi hàm affine đều bằng trung bình cộng giá trị của nó tại hai đầu mút của mỗi đường chéo, do đó không đường thẳng nào có thể tách rời hai đường chéo này.

<!--en:615b49f2-->
![Bốn điểm XOR được gán nhãn theo lớp. Mỗi đường chéo nối hai điểm thuộc cùng một lớp và hai đường chéo cắt nhau tại $(1/2, 1/2)$, nên không có đường thẳng nào tách được hai lớp.](../img/mdl-mlp-xor-diagonals.svg)

<!--en:042165d3-->
## Tầng ẩn

<!--en:61903b5f-->
### Mô hình

<!--en:11de8134-->
Để thoát khỏi tính tuyến tính, mạng MLP chèn một hoặc nhiều *tầng ẩn* vào giữa các đặc trưng đầu vào và tầng đầu ra (:numref:`fig_mlp`). Với ma trận thiết kế theo minibatch $\mathbf{X} \in \mathbb{R}^{n \times d}$ ($n$ mẫu, $d$ đặc trưng đầu vào), một tầng ẩn đơn có độ rộng $h$ lưu giữ ma trận trọng số $\mathbf{W}^{(1)} \in \mathbb{R}^{d \times h}$ và hệ số điều chỉnh (bias) $\mathbf{b}^{(1)} \in \mathbb{R}^h$, còn tầng đầu ra lưu giữ ma trận trọng số $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$ và hệ số điều chỉnh $\mathbf{b}^{(2)} \in \mathbb{R}^q$. Mạng MLP hai tầng (một tầng ẩn) tính

<!--en:10a4ad8a-->
trong đó các hệ số điều chỉnh được phát rộng theo từng hàng và *hàm kích hoạt* phi tuyến $\phi$ tác động theo từng phần tử lên *tiền kích hoạt* $\mathbf{Z} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}$ để tạo ra *giá trị kích hoạt* ẩn $\mathbf{H} \in \mathbb{R}^{n \times h}$. Hãy lưu ý số lượng tham số: $(d + 1)h + (h + 1)q$. Trên Fashion-MNIST ($d = 784, q = 10$), một tầng ẩn gồm $h = 256$ đơn vị có $785 \times 256 + 257 \times 10 = 203{,}530$ tham số, gấp 26 lần con số $7{,}850$ của hồi quy softmax.

<!--en:016af59b-->
![Mạng MLP có 4 đầu vào, 1 tầng ẩn gồm 5 đơn vị ẩn và 3 đầu ra. Cả hai tầng có tham số đều là tầng kết nối đầy đủ.](../img/mlp.svg)

<!--en:b9cb8e41-->
### Vai trò của tính phi tuyến

<!--en:92f084c4-->
Vì sao hàm kích hoạt phi tuyến $\phi$ lại thiết yếu? Giả sử ta bỏ qua $\phi$ (đặt $\phi(z) = z$), khi đó $\mathbf{H} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}$. Thay $\mathbf{H}$ vào phương trình đầu ra làm hai tầng suy biến trở lại thành một phép biến đổi affine duy nhất:

<!--en:3dba74a7-->
Nếu không có tính phi tuyến, xếp chồng bao nhiêu tầng kết nối đầy đủ cũng không bao giờ mở rộng họ hàm vượt quá một tầng tuyến tính duy nhất (thậm chí nếu một tầng ẩn hẹp hơn $\min(d, q)$, nó còn thu hẹp $\mathbf{W}$ xuống hạng thấp; xem Bài tập :exref:`ex_mlp-linear-networks`). Chèn một phép phi tuyến theo từng phần tử như *đơn vị tuyến tính chỉnh lưu* (ReLU),

<!--en:627baa15-->
sẽ ngăn chặn sự suy biến đại số này.

<!--en:a8ea99a7-->
### Giải bài toán XOR bằng hai đơn vị ReLU

<!--en:4329186c-->
Với hàm kích hoạt ReLU, một tầng ẩn chỉ gồm $h = 2$ đơn vị đã giải được bài toán XOR một cách gọn gàng :cite:`Goodfellow.Bengio.Courville.2016`. Ta đặt

<!--en:4ed0c703-->
Cả hai đơn vị ẩn đều phụ thuộc vào tổng tọa độ $s = x_1 + x_2$: đơn vị 1 tính $h_1 = \mathrm{ReLU}(s) = s$, trong khi đơn vị 2 tính $h_2 = \mathrm{ReLU}(s - 1)$, *chỉ* bật khi $s = 2$ (tại $(1, 1)$) sao cho $o = h_1 - 2h_2$ trừ đi $2$ và gấp đầu ra quay về $0$:

<!--en:89b7f5f3-->
Hãy quan sát hình học trong :numref:`fig_mdl-mlp-xor`: tầng ẩn ánh xạ *cả hai* đỉnh thuộc lớp 1 là $(0, 1)$ và $(1, 0)$ vào đúng cùng một điểm ẩn $(1, 0)$, cho phép đường thẳng $h_1 - 2h_2 = 1/2$ trong không gian ẩn (bên phải) cắt ra dải chéo không phải nửa không gian $1/2 < x_1 + x_2 < 3/2$ trong không gian đầu vào (bên trái).

<!--en:6615ddbc-->
![Giải bài toán XOR bằng hai đơn vị ẩn ReLU. Bên trái: trong không gian đầu vào $(x_1, x_2)$, mạng dự đoán lớp 1 bên trong dải chéo $1/2 < x_1 + x_2 < 3/2$. Bên phải: trong không gian ẩn $(h_1, h_2)$, hai điểm thuộc lớp 1 chập vào $(1, 0)$, nơi một đường thẳng duy nhất $h_1 - 2h_2 = 1/2$ phân tách hai lớp.](../img/mdl-mlp-xor.svg)

<!--en:1495041a-->
### Mạng sâu hơn

<!--en:f87c329f-->
Tổng quát hơn, một mạng MLP $K$ tầng xếp chồng $K - 1$ tầng ẩn lên trên $\mathbf{H}^{(0)} = \mathbf{X}$,

<!--en:940dfe47-->
xây dựng nên một hệ phân cấp biểu diễn hợp thành từ đầu vào thô đến các logit phân lớp.

<!--en:44232d7e-->
## Năng lực biểu diễn

<!--en:11613b98-->
### Xấp xỉ phổ quát

<!--en:5bdd0f99-->
Lớp các hàm mà một tầng ẩn duy nhất ($K = 2$) biểu diễn được phong phú đến mức nào? Trên trục số thực ($d = 1$), mỗi đơn vị ẩn ReLU $a_j\,\mathrm{ReLU}(x - t_j)$ đóng góp một *khớp bản lề* nằm ngang ở bên trái nút $t_j$ và thay đổi độ dốc một lượng $a_j$ ở bên phải (:numref:`fig_mdl-mlp-uat-hinges`). Cộng $h$ khớp bản lề cùng một hằng số tạo ra bất kỳ đường gấp khúc tuyến tính từng khúc liên tục nào có $h$ nút trong; vì mọi hàm liên tục trên đoạn đóng bị chặn $[a, b]$ đều xấp xỉ đều được trong phạm vi $\epsilon > 0$ bất kỳ bằng một đường gấp khúc đủ mịn, nên một tầng ẩn ReLU đơn đủ rộng có thể xấp xỉ mọi hàm liên tục 1D với độ chính xác tùy ý.

<!--en:ec348c07-->
![Xấp xỉ một đường cong trơn trên một đoạn bằng tổng các khớp bản lề ReLU $a_j\,\mathrm{ReLU}(x - t_j)$, mỗi đơn vị ẩn ứng với một điểm đổi độ dốc.](../img/mdl-mlp-uat-hinges.svg)

<!--en:95678bcc-->
*Định lý xấp xỉ phổ quát* tổng quát hóa kết quả này cho số chiều đầu vào $d$ bất kỳ: một mạng MLP một tầng ẩn có thể xấp xỉ *mọi* hàm liên tục trên bất kỳ tập con compact nào của $\mathbb{R}^d$ với độ chính xác đều tùy ý khi dùng *bất kỳ* hàm kích hoạt liên tục phi đa thức $\phi$ nào :cite:`Cybenko.1989,Leshno.Lin.Pinkus.ea.1993` (xem Bài tập :exref:`ex_mlp-one-hidden-layer` để biết chứng minh trong không gian 2D qua các hàm gờ và định lý Stone–Weierstrass).

<!--en:ea3212a1-->
### Độ sâu và cơ chế gấp không gian

<!--en:85c8124e-->
Nếu một tầng ẩn đã có thể xấp xỉ mọi hàm, vì sao ta còn xây dựng các mạng *sâu*? Lý do là định lý xấp xỉ phổ quát không hề cho biết một tầng đơn cần *bao nhiêu đơn vị* (con số có thể tăng theo hàm mũ theo $d$), cũng không bảo đảm rằng hạ gradient có thể học hay khái quát hóa từ dữ liệu hữu hạn.

<!--en:8e740a37-->
Độ sâu mang lại hiệu quả tham số theo hàm mũ nhờ *hợp thành* các ánh xạ gấp không gian :cite:`Telgarsky.2016`. Xét hàm hình lều 1D trên đoạn $[0, 1]$ do hai đơn vị ReLU tạo nên:

<!--en:851128a6-->
hàm này tăng từ $0$ lên $1$ trên $[0, 1/2]$ rồi giảm về $0$ trên $[1/2, 1]$ (:numref:`fig_mdl-mlp-depth-folding`). Hợp thành $g$ với chính nó sẽ gấp đôi đoạn $[0, 1]$ qua mỗi tầng: $g \circ g$ có $4$ mảnh tuyến tính, $g \circ g \circ g$ có $8$ mảnh, và phép hợp thành $m$ lần $g^{\circ m}$, do $m$ tầng ẩn (mỗi tầng gồm $2$ đơn vị ReLU) tính ra (tổng cộng $2m$ đơn vị), tạo ra sóng răng cưa gồm $2^m$ mảnh tuyến tính. Để biểu diễn cùng sóng răng cưa $2^m$ mảnh đó bằng một tầng ẩn *duy nhất*, ta cần ít nhất $2^m - 1$ đơn vị ẩn ($1{,}023$ đơn vị trong một tầng so với $20$ đơn vị trải qua $10$ tầng khi $m = 10$).

<!--en:76aa9b96-->
![Hợp thành hàm hình lều hai ReLU $g$ với chính nó $m$ lần làm nhân đôi số đoạn tuyến tính sau mỗi tầng, tạo ra $2^m$ đoạn chỉ với $2m$ đơn vị ẩn.](../img/mdl-mlp-depth-folding.svg)

<!--en:675c3560-->
## Hàm kích hoạt

<!--en:9cf309ab-->
Dù hầu như bất kỳ hàm phi đa thức $\phi$ nào cũng đủ cho xấp xỉ phổ quát, việc tối ưu hóa bằng hạ gradient lại phụ thuộc sống còn vào đạo hàm $\phi'(z)$. Xét đơn vị ẩn $j$ có tiền kích hoạt $z_j = \sum_i x_i w^{(1)}_{ij} + b^{(1)}_j$ và giá trị kích hoạt $h_j = \phi(z_j)$, quy tắc dây chuyền nhân co giãn mọi gradient trọng số đi vào theo độ dốc cục bộ $\phi'(z_j)$:

<!--en:c0464431-->
Ở bất cứ nơi nào $\phi'(z_j) \approx 0$, dòng chảy gradient sẽ bị đình trệ. :numref:`fig_mdl-mlp-activations` so sánh bốn hàm kích hoạt chủ đạo cùng đạo hàm của chúng.

<!--en:9eff52d6-->
![Bốn hàm kích hoạt $\phi(z)$ (bên trái) và đạo hàm $\phi'(z)$ của chúng (bên phải): ReLU và GELU (hàng trên), sigmoid và $\tanh$ (hàng dưới).](../img/mdl-mlp-activations.svg)

<!--en:9ac318dd-->
- **ReLU và Leaky ReLU:** Hàm $\mathrm{ReLU}(z) = \max(z, 0)$ có đạo hàm bằng $1$ khi $z > 0$ và bằng $0$ khi $z < 0$ (theo quy ước bằng $0$ tại $z = 0$). Vì độ dốc của nó đồng nhất bằng $1$ trên toàn bộ nửa trục dương, các đơn vị ReLU đang hoạt động không bao giờ làm suy giảm gradient khi $z$ lớn lên :cite:`Nair.Hinton.2010,Glorot.Bordes.Bengio.2011`. Tuy nhiên, nếu trọng số của một đơn vị dịch chuyển khiến $z < 0$ trên mọi đầu vào huấn luyện, gradient của nó sẽ triệt tiêu vĩnh viễn (hiện tượng *ReLU chết*); *Leaky ReLU*, $\max(z, \alpha z)$ với $\alpha \approx 0.01$, giữ lại một độ dốc dương nhỏ cho miền $z < 0$ để các đơn vị bị chết có thể phục hồi.

<!--en:1a5fba5c-->
- **GELU và SiLU (Swish):** *Đơn vị tuyến tính sai số Gauss* $\mathrm{GELU}(z) = z\,\Phi(z)$ (trong đó $\Phi$ là hàm phân phối tích lũy chuẩn tắc) cùng họ hàng của nó là $\mathrm{SiLU}(z) = z\,\sigma(z)$ làm trơn điểm gãy của ReLU tại gốc tọa độ (đi qua $z = 0$ với độ dốc $1/2$ và có một vùng lõm âm nhẹ gần $z \approx -0.75$), đồng thời là các hàm kích hoạt mặc định trong các kiến trúc Transformer hiện đại :cite:`Hendrycks.Gimpel.2016`.

<!--en:841d5af1-->
- **Sigmoid và tanh:** Hàm sigmoid logistic $\sigma(z) = 1/(1 + e^{-z}) \in (0, 1)$ có đạo hàm $\sigma'(z) = \sigma(z)(1 - \sigma(z)) \leq 1/4$, trong khi hàm tang hyperbolic có tâm tại không $\tanh(z) = (1 - e^{-2z})/(1 + e^{-2z}) = 2\sigma(2z) - 1 \in (-1, 1)$ (Bài tập :exref:`ex_mlp-sigmoid-tanh`) có đạo hàm $1 - \tanh^2(z) \leq 1$. Cả hai đều bão hòa về các tiệm cận ngang phẳng ($\phi'(z) \to 0$) khi $|z|$ vượt quá khoảng $\sim 3$, và việc nhân liên tiếp $\sigma'(z) \leq 1/4$ qua $K$ tầng làm co nhỏ gradient ít nhất $4^{-K}$ lần (*tiêu biến gradient*, được phân tích trong :numref:`sec_numerical_stability`). Ngày nay, sigmoid và $\tanh$ chủ yếu được dùng làm các *cổng* bị chặn và bộ nén trạng thái trong các kiến trúc hồi quy (:numref:`chap_modern_rnn`).

<!--en:30ac03ff-->
## Tóm tắt

<!--en:901c964b-->
Các mô hình tuyến tính đơn điệu theo từng tọa độ và không thể nắm bắt các tương tác đặc trưng như XOR. Perceptron đa tầng khắc phục cả hai hạn chế bằng cách chèn các tầng ẩn $\mathbf{H}^{(k)} = \phi(\mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)})$ trước tầng đầu ra tuyến tính; nếu không có hàm kích hoạt phi tuyến $\phi$, các phép biến đổi affine xếp chồng sẽ suy biến thành một ánh xạ tuyến tính duy nhất. Một tầng ẩn đơn đủ rộng với bất kỳ hàm kích hoạt liên tục phi đa thức nào có thể xấp xỉ mọi hàm liên tục trên một tập compact, trong khi việc hợp thành $m$ tầng ẩn sẽ gấp không gian lặp đi lặp lại để tạo ra $2^m$ miền tuyến tính chỉ với $O(m)$ đơn vị. Trong số các hàm kích hoạt, các bộ chỉnh lưu như ReLU ($\max(z, 0)$) và GELU ($z\Phi(z)$) duy trì độ dốc bằng hoặc xấp xỉ đơn vị trên miền đầu vào dương, tránh được hiện tượng bão hòa đuôi vốn làm suy giảm gradient khi đi qua các khối xếp chồng sâu gồm các đơn vị sigmoid hoặc $\tanh$.

<!--en:2294243a-->
## Bài tập

<!--en:6d21cc54-->
1. **Mạng tuyến tính.** Khi không có hàm kích hoạt, việc xếp chồng các tầng
   chỉ hợp thành các ánh xạ affine thành một ánh xạ affine khác. Xét một mạng
   như vậy với số chiều đầu vào $d$, số chiều đầu ra $q$ và độ rộng các tầng ẩn
   $h_1, \ldots, h_{K-1}$. Hãy chứng minh rằng mạng này biểu diễn chính xác các ánh xạ affine
   $\mathbf{X}\mathbf{W} + \mathbf{b}$ có ma trận trọng số $\mathbf{W}$ mang
   hạng tối đa là $\min(h_1, \ldots, h_{K-1})$. Hãy dùng kết quả này để chỉ ra một
   ví dụ trong đó việc thêm một tầng ẩn vào mô hình tuyến tính thực sự làm thu hẹp
   lớp hàm của nó.
   :exlabel:`ex_mlp-linear-networks`

<!--en:4e88943e-->
1. **Giải XOR thủ công.** :numref:`fig_mdl-mlp-xor` minh họa một mạng ReLU hai đơn vị
   tính hàm XOR bằng cách ánh xạ hai đầu vào của lớp 1 vào cùng một điểm
   ẩn.
    1. Hãy tìm trọng số cho một mạng ReLU hai đơn vị cũng tính được hàm XOR nhưng
       ánh xạ hai đầu vào của lớp 1 vào hai điểm ẩn *phân biệt*, rồi kiểm chứng
       trên cả bốn đầu vào.
    1. Hãy chứng minh rằng không có mạng nào chỉ dùng một đơn vị ẩn ReLU duy nhất cùng một đầu ra
       tuyến tính có thể phân loại đúng bài toán XOR, với bất kỳ ngưỡng nào áp lên
       đầu ra của nó.

<!--en:593b0620-->
1. **Sigmoid và tanh.** Hai hàm nén này có mối liên hệ mật thiết với nhau.
    1. Hãy chứng minh rằng $\tanh(z) = 2\sigma(2z) - 1$.
    1. Hãy chứng minh rằng với mọi mạng MLP dùng hàm kích hoạt ẩn tanh đều tồn tại một mạng MLP
       cùng kiến trúc dùng hàm kích hoạt ẩn sigmoid tính
       cùng một hàm số, và ngược lại. Hãy nêu rõ cách các trọng số và
       hệ số điều chỉnh thay đổi.
   :exlabel:`ex_mlp-sigmoid-tanh`

<!--en:14d854db-->
1. **Độ sâu và số mảnh tuyến tính.** ● Một mạng ReLU một tầng ẩn gồm $h$
   đơn vị ẩn trên trục số thực có tối đa $h + 1$ mảnh tuyến tính, trong khi
   mỗi lần hợp thành với hàm hình lều hai đơn vị trong
   :numref:`fig_mdl-mlp-depth-folding` làm nhân đôi số mảnh. Bài toán
   này tính chính xác lợi ích từ độ sâu cho một mạng có ba đơn vị
   ở mỗi tầng.
    1. Hãy lấy ba đơn vị ẩn $\mathrm{ReLU}(w_j x + b_j)$ có trọng số đầu vào
       $w_1 = w_2 = 1$ và $w_3 = -1$ cùng các khớp nối $-b_j/w_j$ đặt tại
       $1/6$, $2/6$ và $4/6$. Hãy chọn các trọng số đầu ra và một hệ số điều chỉnh đầu ra sao cho
       đầu ra $f$ của mạng nhận các giá trị $0, 1, 0, 1, 0$ tại
       $x = 0, 1/6, 2/6, 4/6, 1$.
    1. Hãy đếm số mảnh tuyến tính của $f \circ f$ trên $[0, 1]$ và của phép
       hợp thành $m$ lần $f \circ \cdots \circ f$. Dựa trên cách phép hợp thành với $f$ gấp đồ thị, hãy giải thích vì sao mỗi lần hợp thành
       lại nhân bội số lượng mảnh thay vì cộng thêm.
    1. Phép hợp thành $m$ lần trên do một mạng gồm $m$ tầng
       ẩn, mỗi tầng ba đơn vị, tính ra. Một mạng chỉ có một tầng ẩn duy nhất sẽ cần bao nhiêu đơn vị ẩn để biểu diễn cùng hàm số đó?
       Hãy so sánh số lượng tham số của hai mạng.

    *Phỏng theo Simon Prince,
    [Understanding Deep Learning](https://udlbook.github.io/udlbook/),
    Bài toán 4.8.*

<!--en:796303ed-->
1. **Một tầng ẩn là đủ.** ● Trên trục số thực, một tầng ẩn duy nhất
   xấp xỉ hàm liên tục bằng một đường gấp khúc, mỗi khớp bản lề ứng với một điểm nối.
   Trong mặt phẳng không có các điểm nối như vậy để đặt, nên phép chứng minh cần một ý tưởng
   khác: sử dụng các hàm chỉ biến thiên dọc theo một hướng duy nhất.
    1. Giả sử $\psi$ liên tục trên $\mathbb{R}$ và cho
       $\mathbf{w} \in \mathbb{R}^2$. Hãy chứng minh rằng một tầng ẩn duy nhất
       xấp xỉ được *hàm gờ* $\psi(\mathbf{w}^\top \mathbf{x})$,
       vốn không đổi dọc theo mọi đường thẳng trực giao với $\mathbf{w}$,
       một cách đều trên bất kỳ tập con compact nào của mặt phẳng.
    1. Định lý Stone–Weierstrass phát biểu như sau. Giả sử một tập các
       hàm liên tục trên một tập compact đóng dưới phép cộng, phép nhân
       và phép nhân vô hướng, chứa các hàm hằng, đồng thời với hai điểm phân biệt
       bất kỳ đều chứa một hàm nhận giá trị khác nhau tại hai điểm đó. Khi ấy
       mọi hàm liên tục trên tập compact đều là giới hạn đều của các
       hàm trong tập đã cho. Hãy chứng minh rằng các tổ hợp tuyến tính hữu hạn của
       $\cos(\boldsymbol{\omega}^\top \mathbf{x})$ và
       $\sin(\boldsymbol{\omega}^\top \mathbf{x})$, với
       $\boldsymbol{\omega} \in \mathbb{R}^2$, lập thành một tập như vậy.
    1. Hãy kết luận rằng một tầng ẩn duy nhất xấp xỉ được mọi hàm
       liên tục trên một tập con compact của mặt phẳng.
   :exlabel:`ex_mlp-one-hidden-layer`

    *Phỏng theo Michael Nielsen,
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap4.html),
    Chương 4.*

<!--en:5eb13fea-->
[Thảo luận](https://d2l.discourse.group/t/90)

<!--en:28d2bc2f-->
[Thảo luận](https://d2l.discourse.group/t/91)

<!--en:efa9eb92-->
[Thảo luận](https://d2l.discourse.group/t/226)

<!--en:69a8331d-->
[Thảo luận](https://d2l.discourse.group/t/17984)

<!--en:f744bb21-->
Perceptron đa tầng: tầng ẩn và tính phi tuyến<br>**XOR và tương tác đặc trưng · biểu diễn ẩn · xấp xỉ phổ quát · gấp không gian theo độ sâu · đạo hàm hàm kích hoạt**

<!--en:a72d7daf-->
::: {.slide title="Hai giới hạn cấu trúc của mô hình tuyến tính"}

<!--en:777ade46-->
[Vì sao tính tuyến tính thất bại]{.kicker}

<!--en:5cf723dc-->
- **Tính đơn điệu theo từng tọa độ:** Tăng đặc trưng $x_i$ luôn đẩy $o_j = \sum_i x_i w_{ij} + b_j$ theo cùng một chiều, trong khi các đại lượng thực tế như rủi ro sức khỏe theo thân nhiệt lại tăng ở *cả hai* phía của $37^\circ\textrm{C}$.

<!--en:1530da0d-->
- **Không có tương tác đặc trưng:** Tăng $x_i$ thêm $1$ làm dịch chuyển $o_j$ một lượng $w_{ij}$ bất kể giá trị của mọi đặc trưng khác, trong khi ý nghĩa của một điểm ảnh sáng phụ thuộc vào việc các điểm lân cận tạo thành cổ áo hay tay áo.

<!--en:40147df7-->
- **Đặc trưng trung gian học được:** Liệt kê thủ công các tương tác đa điểm ảnh trên $d = 784$ điểm ảnh là bất khả thi – các tầng ẩn tự học chúng trực tiếp từ dữ liệu.

<!--en:6df5945f-->
::: {.slide title="Bài toán XOR: bốn điểm không đường thẳng nào phân tách được"}

<!--en:76b62535-->
[Tương tác đặc trưng]{.kicker}

<!--en:1a53cc02-->
- **Đảo chiều trên $\{0, 1\}^2$:** Lật $x_1$ từ $0$ sang $1$ làm *tăng* $y = x_1 \oplus x_2$ khi $x_2 = 0$, nhưng lại làm *giảm* $y$ khi $x_2 = 1$.

<!--en:55d8e2ec-->
- **Chứng minh đại số tính bất khả thi:** Lớp $1$ tại $(0, 1), (1, 0)$ đòi hỏi $w_1 + w_2 + 2b > 0$, trong khi lớp $0$ tại $(0, 0), (1, 1)$ đòi hỏi $w_1 + w_2 + 2b \le 0$ – mâu thuẫn. $\blacksquare$

<!--en:17e81d52-->
- **Chung trung điểm đường chéo:** Hai đường chéo cắt nhau tại $(1/2, 1/2)$, nên mọi bộ phân loại tuyến tính đều phân loại sai ít nhất một đỉnh.

<!--en:45b028ee-->
::: {.slide title="Tầng ẩn: ánh xạ affine theo sau bởi tính phi tuyến"}

<!--en:ee7c2c3b-->
[Kiến trúc MLP]{.kicker}

<!--en:b55afcd2-->
Mạng MLP vượt qua tính tuyến tính bằng cách chèn một hoặc nhiều *tầng ẩn* biến đổi minibatch $\mathbf{X} \in \mathbb{R}^{n \times d}$ thành các biểu diễn học được $\mathbf{H} \in \mathbb{R}^{n \times h}$ trước tầng đầu ra:

<!--en:f3394ccd-->
- **Tham số tầng thứ nhất:** Ma trận $\mathbf{W}^{(1)} \in \mathbb{R}^{d \times h}$ và hệ số điều chỉnh phát rộng theo hàng $\mathbf{b}^{(1)} \in \mathbb{R}^h$ tính tiền kích hoạt $\mathbf{Z} \in \mathbb{R}^{n \times h}$.

<!--en:2975f9f5-->
- **Hàm kích hoạt theo từng phần tử $\phi$:** Áp dụng một hàm phi tuyến vô hướng (chẳng hạn $\mathrm{ReLU}(z) = \max(z, 0)$) lên từng phần tử một.

<!--en:892ac331-->
- **Tầng đầu ra:** Ma trận $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$ và hệ số điều chỉnh $\mathbf{b}^{(2)} \in \mathbb{R}^q$ ánh xạ đặc trưng ẩn $\mathbf{H}$ sang các logit phân lớp $\mathbf{O} \in \mathbb{R}^{n \times q}$.

<!--en:d4744a44-->
::: {.slide title="Vì sao xếp chồng các tầng tuyến tính không có φ lại suy biến"}

<!--en:592b0463-->
[Vai trò của tính phi tuyến]{.kicker}

<!--en:519ca1dc-->
- **Không tăng năng lực biểu diễn:** Không có $\phi$, mọi khối xếp chồng các tầng tuyến tính đều nhân gộp lại thành một ánh xạ affine cỡ $d \times q$ duy nhất và vẫn thất bại trên XOR.

<!--en:0c358352-->
- **Thắt cổ chai hạng thấp:** Nếu $h_k < \min(d, q)$ thì $\mathrm{rank}(\mathbf{W}) \le h_k$, thực sự *thu hẹp* lớp mô hình tuyến tính.

<!--en:2c1b984d-->
- **Tính phi tuyến chặn tính kết hợp:** Phép toán theo từng phần tử $\mathrm{ReLU}(z) = \max(z, 0)$ ngăn không cho $\mathrm{ReLU}(\mathbf{X}\mathbf{W}^{(1)})\mathbf{W}^{(2)}$ phân tích thành $\mathbf{X}(\mathbf{W}^{(1)}\mathbf{W}^{(2)})$.

<!--en:37bf730c-->
::: {.slide title="Giải tường minh bài toán XOR bằng hai đơn vị ẩn ReLU"}

<!--en:d9f29e36-->
[Ví dụ kiến thiết]{.kicker}

<!--en:3ca8bbe7-->
Với $h = 2$ đơn vị ẩn ReLU, ta giải được bài toán XOR ở dạng đóng bằng cách cho cả hai đơn vị cùng đọc tổng tọa độ $s = x_1 + x_2$ với các ngưỡng tại $0$ và $1$:

<!--en:00930b57-->
- **Đơn vị 1 ($h_1 = \mathrm{ReLU}(x_1 + x_2)$):** Theo dõi tổng $s \in \{0, 1, 2\}$ trên cả bốn đỉnh.

<!--en:0c635cba-->
- **Đơn vị 2 ($h_2 = \mathrm{ReLU}(x_1 + x_2 - 1)$):** Giữ giá trị $0$ tại $(0, 0), (0, 1), (1, 0)$ và *chỉ* bật ($h_2 = 1$) tại $(1, 1)$, nhờ đó $o = h_1 - 2h_2$ trừ đi $2$ và gấp $(1, 1)$ quay về $0$.

<!--en:bb3c51a6-->
::: {.slide title="Bộ trọng số XOR thay thế và giới hạn của một đơn vị"}

<!--en:eab2b661-->
[Ví dụ kiến thiết · tính duy nhất]{.kicker}

<!--en:32fd6f9a-->
- **Các điểm ẩn phân biệt:** Đặt $h_1 = \mathrm{ReLU}(x_1 - x_2)$ và $h_2 = \mathrm{ReLU}(x_2 - x_1)$ sẽ ánh xạ $(1, 0) \mapsto (1, 0)$ và $(0, 1) \mapsto (0, 1)$, đồng thời chập cả hai đỉnh thuộc lớp 0 là $(0, 0)$ và $(1, 1)$ về $(0, 0)$, nhờ đó $o = h_1 + h_2$ giải gọn bài toán XOR.

<!--en:a0d650b2-->
- **Vì sao 1 đơn vị ẩn ReLU không giải được XOR:** Một đơn vị duy nhất $h_1 = \mathrm{ReLU}(w_1 x_1 + w_2 x_2 + b)$ đơn điệu dọc theo $(w_1, w_2)$ và chỉ cắt ra được một nửa không gian duy nhất, nên $h \ge 2$ là tối thiểu.

<!--en:c1a071b6-->
::: {.slide title="Hình học của XOR: gấp không gian cho đến khi khả tách"}

<!--en:5630e7d3-->
[Học biểu diễn]{.kicker}

<!--en:3caa76ff-->
Trực quan hóa không gian đầu vào $(x_1, x_2)$ bên cạnh không gian ẩn học được $(h_1, h_2)$ cho thấy cách các tầng ẩn phân loại những tập không khả tách tuyến tính:

<!--en:7691ec0c-->
- **Không gian đầu vào (bên trái):** Mạng cắt ra dải chéo $1/2 < x_1 + x_2 < 3/2$ bằng phần giao của hai nửa không gian.

<!--en:b5591653-->
- **Không gian ẩn (bên phải):** Ánh xạ $(x_1, x_2) \mapsto (h_1, h_2)$ gấp hình vuông đơn vị dọc theo đường $x_1 + x_2 = 1$, chập *cả hai* đỉnh lớp 1 là $(0, 1)$ và $(1, 0)$ vào cùng một điểm ẩn $(1, 0)$.

<!--en:3ece3ca8-->
- **Đọc ra tuyến tính:** Trong không gian ẩn, một đường thẳng duy nhất $h_1 - 2h_2 = 1/2$ tách bạch hoàn toàn lớp $1$ khỏi lớp $0$.

<!--en:5838a916-->
::: {.slide title="Quy mô tham số và hệ phân cấp hợp thành sâu"}

<!--en:fafe39f2-->
[Từ 2 tầng lên K tầng]{.kicker}

<!--en:1558fef5-->
- **Số tham số tổng quát của mạng 1 tầng ẩn:** $(d + 1)h + (h + 1)q = dh + h + hq + q$ tham số và $dh + hq$ phép nhân–cộng cho mỗi mẫu.

<!--en:c306c86e-->
- **Tầng đầu tiên chiếm ưu thế trên Fashion-MNIST ($d = 784, h = 256, q = 10$):** Cặp $\mathbf{W}^{(1)}, \mathbf{b}^{(1)}$ nắm giữ $785 \times 256 = 200{,}960$ trên tổng số $203{,}530$ tham số, chiếm gần $99\%$ mô hình.

<!--en:bfd7bde0-->
- **Thêm tầng ẩn thứ hai ($256 \to 256$):** Cộng thêm $257 \times 256 = 65{,}792$ tham số (tổng cộng $269{,}322$).

<!--en:75d00da2-->
::: {.slide title="Xấp xỉ phổ quát 1D: tổng các khớp bản lề ReLU"}

<!--en:6f77220b-->
[Năng lực biểu diễn · độ rộng]{.kicker}

<!--en:6ba146f7-->
Một tầng ẩn duy nhất ($K = 2$) có thể biểu diễn những hàm nào? Trên trục số thực ($d = 1$), mỗi đơn vị ReLU $a_j\,\mathrm{ReLU}(x - t_j)$ đóng vai trò một *khớp bản lề* tại nút $t_j$:

<!--en:7a38b314-->
- **Đường gấp khúc tuyến tính từng khúc:** Đơn vị $j$ bằng $0$ với $x \le t_j$ và làm thay đổi tổng độ dốc một lượng $a_j$ với $x > t_j$. Cộng $h$ khớp bản lề cùng hệ số điều chỉnh đầu ra tạo được *mọi* đường gấp khúc liên tục có $h$ nút trong ($h + 1$ đoạn tuyến tính).

<!--en:a63f14d0-->
- **Xấp xỉ đều trên $[a, b]$:** Vì mọi hàm liên tục trên một đoạn đóng bị chặn đều xấp xỉ được trong phạm vi sai số $\epsilon > 0$ bất kỳ bằng một đường gấp khúc đủ mịn, một tầng ReLU đơn đủ rộng xấp xỉ được mọi hàm liên tục 1D.

<!--en:1d80d496-->
::: {.slide title="Định lý xấp xỉ phổ quát và những giới hạn của nó"}

<!--en:f067cafb-->
[Năng lực biểu diễn · bảo đảm lý thuyết so với thực tế]{.kicker}

<!--en:5d6319af-->
- **Xấp xỉ phổ quát (Cybenko, 1989; Leshno và cộng sự, 1993):** Với mọi hàm liên tục phi đa thức $\phi$ và hàm liên tục $f$ trên tập compact $K \subset \mathbb{R}^d$, tồn tại mạng MLP 1 tầng ẩn $g(\mathbf{x}) = \sum_{j=1}^h v_j\phi(\mathbf{w}_j^\top\mathbf{x} + b_j) + b^{(2)}$ thỏa mãn $\sup_{\mathbf{x} \in K}|f(\mathbf{x}) - g(\mathbf{x})| < \epsilon$.

<!--en:14428f82-->
- **Lời nguyền độ rộng mũ:** Xấp xỉ các hàm dao động mạnh trong $\mathbb{R}^d$ bằng một tầng ẩn duy nhất có thể đòi hỏi tới $h = \Omega(\epsilon^{-d})$ đơn vị.

<!--en:ef37f232-->
- **Không bảo đảm khả năng học:** Định lý chỉ chứng minh bộ trọng số tốt *tồn tại*, chứ không bảo đảm SGD tìm ra chúng hay khái quát hóa được từ mẫu hữu hạn.

<!--en:99e8375d-->
::: {.slide title="Vì sao độ sâu quan trọng: hợp thành các nếp gấp làm nhân bội số mảnh"}

<!--en:4cf6aebb-->
[Năng lực biểu diễn · hiệu quả theo độ sâu]{.kicker}

<!--en:4dbd856f-->
Trong khi thêm đơn vị vào một tầng ẩn *duy nhất* chỉ cộng thêm từng khớp bản lề một ($h + 1$ mảnh tuyến tính), việc xếp chồng nhiều tầng sẽ *hợp thành* các ánh xạ gấp không gian và **nhân bội** số mảnh tuyến tính (Telgarsky, 2016):

<!--en:9e3085d6-->
- **Ánh xạ lều 2-ReLU:** Trên $[0, 1]$, hai đơn vị ReLU tính hàm hình lều đối xứng:
  $$g(z) = 2\,\mathrm{ReLU}(z) - 4\,\mathrm{ReLU}(z - 1/2)$$

<!--en:34bd0548-->
- **Gấp theo hàm mũ qua độ sâu:** Mỗi lần hợp thành với $g$ gấp đôi đoạn $[0, 1]$, làm nhân đôi số đoạn tuyến tính: hàm $g^{\circ m}$ có $2^m$ mảnh tuyến tính mà chỉ dùng $m$ tầng ẩn gồm $2$ đơn vị (tổng cộng $2m$ đơn vị).

<!--en:811c3435-->
- **10 tầng so với 1 tầng:** Tại $m = 10$, một mạng sâu gồm $20$ đơn vị ReLU tạo ra $2^{10} = 1{,}024$ mảnh; để đạt cùng số mảnh đó bằng một tầng ẩn duy nhất cần tới $2^{10} - 1 = 1{,}023$ đơn vị.

<!--en:46b23265-->
::: {.slide title="Hàm kích hoạt và dòng chảy gradient"}

<!--en:59a66cec-->
[Hàm kích hoạt · tổng quan]{.kicker}

<!--en:8c5f46ca-->
Mặc dù bất kỳ hàm phi đa thức $\phi$ nào cũng đủ cho xấp xỉ phổ quát, việc huấn luyện bằng hạ gradient phụ thuộc chặt chẽ vào đạo hàm $\phi'(z)$, đại lượng đóng vai trò cổng điều tiết mọi gradient trọng số đi vào theo quy tắc dây chuyền:

<!--en:83ad9e2c-->
- **Hàm kích hoạt chỉnh lưu (hàng trên):** ReLU giữ độ dốc bằng $1$ với các tiền kích hoạt dương và GELU giữ độ dốc xấp xỉ $1$ khi $z \gtrsim 1$, cho phép gradient truyền qua các mạng sâu mà không bị suy giảm.

<!--en:0eb4ee53-->
- **Hàm kích hoạt nén (hàng dưới):** Sigmoid và $\tanh$ nén $\mathbb{R}$ vào các khoảng bị chặn, khiến đạo hàm $\phi'(z) \to 0$ bị bão hòa ở cả hai đuôi ($|z| \gtrsim 3$).

<!--en:c948752f-->
::: {.slide title="Hàm kích hoạt chỉnh lưu: ReLU, Leaky ReLU và GELU"}

<!--en:51bfab6e-->
[Hàm kích hoạt · không bão hòa]{.kicker}

<!--en:0eb29c6f-->
Các mạng sâu hiện đại mặc định dùng các hàm phi tuyến chỉnh lưu ở tầng ẩn vì chúng không bao giờ bão hòa trên miền đầu vào dương:

<!--en:4c46b30a-->
- **ReLU ($\mathrm{ReLU}(z) = \max(z, 0)$):** Đạo hàm bằng $1$ khi $z > 0$ và bằng $0$ khi $z < 0$ (quy ước bằng $0$ tại $z = 0$). Chỉ tốn một phép so sánh duy nhất và truyền nguyên vẹn gradient qua các đơn vị đang hoạt động.

<!--en:a3affb0c-->
- **Cạm bẫy ReLU chết và Leaky ReLU:** Nếu một bước cập nhật gradient lớn đẩy trọng số của đơn vị khiến $z_j < 0$ trên *mọi* mẫu huấn luyện, $\phi'(z_j) = 0$ sẽ triệt tiêu vĩnh viễn gradient trọng số của đơn vị đó. *Leaky ReLU*, $\max(z, \alpha z)$ với $\alpha \approx 0.01$, giữ lại một độ dốc nhỏ ở nửa âm để các đơn vị bất hoạt có thể phục hồi.

<!--en:f2e3aa81-->
- **GELU ($z\,\Phi(z)$) và SiLU ($z\,\sigma(z)$):** Đánh trọng số $z$ bằng hàm phân phối tích lũy chuẩn tắc $\Phi(z)$ (hoặc hàm sigmoid logistic $\sigma(z)$), làm trơn điểm gãy của ReLU tại $z = 0$ (nơi $\mathrm{GELU}'(0) = 1/2$) kèm một vùng lõm âm nhẹ gần $z \approx -0.75$. Đây là lựa chọn tiêu chuẩn trong các mạng Transformer hiện đại.

<!--en:78491279-->
::: {.slide title="Hàm kích hoạt nén: sigmoid, tanh và hiện tượng bão hòa"}

<!--en:2555b79b-->
[Hàm kích hoạt · cổng bị chặn]{.kicker}

<!--en:00deba3d-->
Các mạng nơ-ron cổ điển sử dụng những đường cong chữ S trơn để nén $\mathbb{R}$ vào $(0, 1)$ hoặc $(-1, 1)$, nhưng lại chịu sự suy giảm gradient nghiêm trọng theo độ sâu:

<!--en:b3822f9b-->
- **Hàm sigmoid logistic:** Hàm $\sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1)$ có đạo hàm $\sigma'(z) = \sigma(z)(1 - \sigma(z)) \le 1/4$ (đạt đỉnh tại $z = 0$). Ngay cả ở gần $z = 0$, xếp chồng $K = 10$ tầng sigmoid cũng làm co nhỏ gradient ít nhất $4^{-10} \approx 10^{-6}$ lần.

<!--en:88fc9e3c-->
- **Hàm tang hyperbolic:** Hàm $\tanh(z) = \frac{1 - e^{-2z}}{1 + e^{-2z}} = 2\sigma(2z) - 1 \in (-1, 1)$ có tâm tại không với đạo hàm $1 - \tanh^2(z) \le 1$ đạt cực đại tại $z = 0$, tránh được hệ số phạt $1/4$ ở gần gốc tọa độ.

<!--en:c1458931-->
- **Bão hòa đuôi tại $|z| = 4$:** Tại $z = \pm 4$, ta có $\sigma'(\pm 4) \approx 0.018$ và $\tanh'(\pm 4) \approx 0.0013$ – cả hai đều bóp nghẹt hơn $>98\%$ gradient. Ngày nay, $\sigma$ và $\tanh$ đóng vai trò đầu ra xác suất hoặc các *cổng* nhân trong LSTM/GRU thay vì hàm kích hoạt ẩn cho mạng sâu.

<!--en:5f9e5edd-->
::: {.slide title="So sánh định lượng đạo hàm các hàm kích hoạt"}

<!--en:3962e33b-->
[Hàm kích hoạt · đối chiếu trực tiếp]{.kicker}

<!--en:c1c560ad-->
- **Đuôi dương ($z = +4$):** ReLU, Leaky ReLU và GELU đều duy trì độ dốc đơn vị ($\phi'(+4) = 1.000$), trong khi sigmoid ($0.018$) và $\tanh$ ($0.0013$) làm suy giảm gradient tới $>98\%$.

<!--en:0a999595-->
- **Gốc tọa độ ($z = 0$):** Sigmoid đạt đỉnh tại $\sigma'(0) = 0.25$ (co rút $4\times$ mỗi tầng ngay cả khi chưa bão hòa); $\tanh'(0) = 1.00$ và $\mathrm{GELU}'(0) = 0.50$.

<!--en:675eeaad-->
- **Đuôi âm ($z = -4$):** ReLU bằng $0$ (bị chết nếu $z < 0$ trên mọi đầu vào); Leaky ReLU giữ lại độ dốc $0.01$ để phục hồi.

<!--en:a448b9bb-->
::: {.slide title="Kiểm tra khái niệm: số tham số, số mảnh và tỷ lệ sống sót của gradient"}

<!--en:ffcb46a8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:cb0b984a-->
Hãy kiểm tra mức độ nắm vững cơ chế hoạt động của MLP qua ba phép tính nhanh:

<!--en:e9dbe500-->
1. **Số tham số của mạng hai tầng ẩn:** Trên Fashion-MNIST ($d = 784, q = 10$), mạng MLP có hai tầng ẩn độ rộng $256$ ($784 \to 256 \to 256 \to 10$, kèm hệ số điều chỉnh) có tổng cộng bao nhiêu tham số? Chuyện gì xảy ra nếu bỏ toàn bộ $\phi$?

<!--en:ea5b00c8-->
2. **Số mảnh theo độ sâu so với độ rộng:** Với đầu vào và đầu ra 1D, $12$ đơn vị ReLU tạo được tối đa bao nhiêu mảnh tuyến tính khi xếp vào $1$ tầng ẩn gồm $12$ đơn vị so với $6$ tầng ẩn mỗi tầng $2$ đơn vị?

<!--en:1a9521bd-->
3. **Tích độ dốc qua 5 tầng:** Qua một chuỗi gồm $5$ đơn vị ẩn có trọng số đơn vị ($w = 1$), bao nhiêu phần của gradient từ tầng trên còn sống sót nếu mọi đơn vị đều nằm tại $z = 0$ dưới hàm sigmoid so với tại $z = 4$ dưới hàm ReLU?

<!--en:557b98b6-->
**Đáp án:**

<!--en:a352614e-->
1. **Số tham số:** $785 \times 256 + 257 \times 256 + 257 \times 10 = 200{,}960 + 65{,}792 + 2{,}570 = 269{,}322$. Khi không có $\phi$, toàn bộ mạng suy biến thành một ánh xạ affine cỡ $784 \times 10$ duy nhất ($7{,}850$ tham số hiệu dụng).

<!--en:b14b19c9-->
2. **Số mảnh:** Một tầng gồm $12$ đơn vị tạo ra tối đa $12 + 1 = 13$ mảnh; $6$ tầng mỗi tầng $2$ đơn vị ($g^{\circ 6}$) tạo ra $2^6 = 64$ mảnh.

<!--en:3625fc60-->
3. **Tỷ lệ sống sót của gradient:** Sigmoid tại $z = 0$ giữ lại $(1/4)^5 = 1/1024 \approx 0.1\%$; ReLU tại $z = 4$ giữ lại $1^5 = 100\%$.

<!--en:c8be603c-->
::: {.slide title="Tóm tắt: perceptron đa tầng và hàm kích hoạt"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:e933cf29-->
| Khái niệm / phép toán | Dạng toán học | Tính chất chính / độ phức tạp | Vai trò trong học sâu |

<!--en:04c2e87e-->
| **MLP 1 tầng ẩn** | $\mathbf{H} = \phi(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)})$, $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$ | $(d + 1)h + (h + 1)q$ tham số | Học các tương tác đặc trưng phi tuyến (ví dụ: XOR, các bộ phận ảnh) |

<!--en:34ab9199-->
| **Suy biến tuyến tính ($\phi = \mathrm{id}$)** | $\mathbf{O} = \mathbf{X}(\mathbf{W}^{(1)}\mathbf{W}^{(2)}) + \mathbf{b}$ | Hạng $\le \min(d, h, q)$ | Chứng minh hàm phi tuyến $\phi$ là bắt buộc ở mọi tầng ẩn |

<!--en:a6318691-->
| **Xấp xỉ phổ quát** | $\sum_{j=1}^h v_j\,\phi(\mathbf{w}_j^\top\mathbf{x} + b_j) + b^{(2)}$ | Xấp xỉ mọi hàm liên tục $f$ trên tập compact $K \subset \mathbb{R}^d$ | Bảo đảm sự tồn tại với $K = 2$, nhưng độ rộng $h$ có thể tăng theo $\Omega(\epsilon^{-d})$ |

<!--en:bc7e9144-->
| **Gấp không gian theo độ sâu** | $g^{\circ m}(z)$ với hàm lều 2-ReLU $g$ | $2^m$ mảnh với $2m$ đơn vị ($O(m)$ so với $O(2^m)$) | Giải thích vì sao phép hợp thành sâu đạt hiệu quả tham số theo hàm mũ |

<!--en:6e74a524-->
| **ReLU / GELU** | $\max(z, 0)$ / $z\,\Phi(z)$ | $\phi'(z) = 1$ với $z \gg 0$; $\phi'(z) = 0$ với $z \ll 0$ | Hàm kích hoạt mặc định cho tầng ẩn; ngăn bão hòa gradient ở vùng đuôi |

<!--en:45b6af7f-->
| **Sigmoid / tanh** | $\frac{1}{1+e^{-z}}$ / $2\sigma(2z) - 1$ | $\sigma'(0) = 1/4$, $\tanh'(0) = 1$; $\phi'(\pm 4) < 0.02$ | Các cổng bị chặn, xác suất nhị phân và hàm nén trạng thái hồi quy |
