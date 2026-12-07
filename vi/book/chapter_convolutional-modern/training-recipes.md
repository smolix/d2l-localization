<!--en:c4c997a5-->
# Công thức huấn luyện hiện đại cho mạng tích chập

<!--en:ab7bab8c-->
Xuyên suốt chương này, chúng ta đã cố gắng giữ cố định quy trình huấn luyện trong từng mục để mọi chênh lệch về độ chính xác có thể quy cho kiến trúc. Ngay cả dưới những điều kiện kiểm soát chặt chẽ ấy, chỉ riêng việc thay đổi tốc độ học đỉnh đã làm độ chính xác của VGG dịch chuyển tới 1.5 điểm phần trăm (:numref:`sec_blocks`). Các bảng kết quả công bố ngoài thực tế thường ít được kiểm soát hơn nhiều: một mạng mới đề xuất được huấn luyện bằng những thủ thuật tối ưu hóa và điều chuẩn tân tiến nhất, rồi đem so với một mô hình cơ sở cổ điển mà độ chính xác được chép lại từ bài báo viết trước đó nhiều năm. Có bao nhiêu phần trong một bước đột phá được công bố thực chất đến từ *công thức huấn luyện* (bộ tối ưu, lịch tốc độ học, tăng cường dữ liệu, điều chuẩn và thời lượng huấn luyện) thay vì từ chính bản thân kiến trúc?

<!--en:ef4de680-->
ResNet-50, người anh em sâu hơn của ResNet-18 mà ta đã xây dựng trong :numref:`sec_resnet`, mang đến một câu trả lời đầy sức nặng. Không sửa đổi một tầng nào của kiến trúc năm 2015, :citet:`wightman2021resnet` đã huấn luyện lại ResNet-50 bằng các kỹ thuật huấn luyện đầu thập niên 2020 và nâng độ chính xác top-1 trên ImageNet từ 76.1% lên 80.4% – bước nhảy 4.3 điểm thuần túy nhờ công thức huấn luyện. Mức tăng ấy sánh ngang hoặc vượt qua cải tiến mà nhiều kiến trúc mới công bố suốt những năm ở giữa từng tuyên bố. Hệ quả là, bất cứ khi nào một bài báo tuyên bố thắng 2 điểm trước một mô hình cơ sở huấn luyện bằng công thức lỗi thời, ta không thể biết công trạng thuộc về kiến trúc hay thuộc về công thức huấn luyện.

<!--en:a50801f9-->
Trong mục này, chúng ta xem xét những gì đã thay đổi từ năm 2015 đến năm 2022, lập trình từng thành phần cốt lõi chỉ trong vài dòng mã, rồi huấn luyện cùng một mạng ResNet-18 dưới cả công thức cổ điển lẫn công thức hiện đại để quan sát trực tiếp sự khác biệt. Không kỹ thuật nào trong số này bị trói buộc riêng vào phép tích chập: chính bộ công cụ này cũng vận hành quá trình huấn luyện Transformer hiện đại, tạo thành nền tảng chung cho thực hành học sâu ngày nay.

<!--en:b7d3f81b-->
## Công thức huấn luyện từ năm 2015 đến năm 2022

<!--en:8981fbca-->
Công thức huấn luyện ResNet gốc năm 2015 vốn đã được tinh chỉnh rất kỹ lưỡng: SGD có động lượng (:numref:`sec_efficient_cnns`), suy giảm trọng số, giảm tốc độ học bậc thang (chia cho 10 hai lần) và cắt ngẫu nhiên kèm lật ngang :cite:`He.Zhang.Ren.ea.2016`. Trong vài năm tiếp theo, các nhà nghiên cứu đã rà soát lại từng mắt xích của quy trình ấy – ban đầu là riêng lẻ và sau đó là trong những tổ hợp có hệ thống quy mô lớn :cite:`He.Zhang.Zhang.ea.2019,wightman2021resnet`. :numref:`tab_recipe_2015_2022` đối chiếu mô hình cơ sở năm 2015 với một công thức tiêu biểu đầu thập niên 2020; ta sẽ mổ xẻ và lập trình từng thành phần mới ngay bên dưới.

<!--en:a9e73cbd-->
:Công thức huấn luyện ImageNet năm 2015 và một công thức độ chính xác cao tiêu biểu đầu thập niên 2020. Cột sau không phải chuẩn mực duy nhất cho mọi trường hợp; các công thức mạnh vẫn thay đổi tùy theo mô hình và ngân sách tính toán.

<!--en:5025cb3a-->
| Thành phần | Công thức năm 2015 | Công thức năm 2022 |

<!--en:7bd86666-->
| Bộ tối ưu | SGD có động lượng | AdamW hoặc LAMB; SGD tinh chỉnh kỹ vẫn cạnh tranh tốt |

<!--en:f5c33644-->
| Lịch tốc độ học | giảm bậc thang (chia cho 10 hai lần) | suy giảm cosin kèm khởi động tuyến tính |

<!--en:87e49180-->
| Tăng cường dữ liệu | cắt ngẫu nhiên, lật ngang | RandAugment, Mixup, CutMix, xóa vùng ngẫu nhiên |

<!--en:8548bff3-->
| Điều chuẩn | suy giảm trọng số | + làm mượt nhãn, độ sâu ngẫu nhiên |

<!--en:0db7158c-->
| Thời lượng | 90 epoch | 300 đến 600 epoch |

<!--en:d1275538-->
| Trọng số đánh giá | trọng số cuối cùng | trung bình trượt mũ của các trọng số |

<!--en:bbf1305c-->
Có hai nhận xét thiết yếu khi đọc :numref:`tab_recipe_2015_2022`. Thứ nhất, các dòng trong bảng tương tác chặt chẽ với nhau chứ không hoạt động tách rời. Tăng cường dữ liệu và điều chuẩn mạnh hơn làm hàm mục tiêu huấn luyện khó khớp hơn, từ đó đòi hỏi số epoch huấn luyện nhiều hơn hẳn – giải thích vì sao lịch huấn luyện kéo dài từ 90 epoch lên 300–600 epoch. Cường độ điều chuẩn và thời lượng huấn luyện phải tăng song hành: chồng chất tăng cường dữ liệu nặng lên một lượt chạy ngắn thường *làm giảm* độ chính xác so với một công thức nhẹ nhàng hơn.

<!--en:ace742e2-->
Thứ hai, dòng bộ tối ưu phản ánh một tập lựa chọn phong phú hơn chứ không phải mệnh lệnh áp đặt cho mọi bài toán. Các bộ tối ưu thích nghi như Adam (được trình bày trọn vẹn trong :numref:`chap_optimization`) chuẩn hóa gradient của từng tham số theo ước lượng trượt về độ lớn của nó để mọi tọa độ đều cập nhật xấp xỉ ở thang độ của tốc độ học. Các bản lập trình cổ điển gộp suy giảm trọng số vào gradient trước bước co giãn này, vô tình làm biến dạng lượng phạt. *AdamW* :cite:`Loshchilov.Hutter.2019` tách rời suy giảm trọng số khỏi bước cập nhật gradient thích nghi, co trực tiếp mọi trọng số đi một tỷ phần bằng tốc độ học nhân hệ số suy giảm – một sửa đổi gọn gàng giúp các bộ tối ưu thích nghi cạnh tranh sòng phẳng với SGD tinh chỉnh kỹ trên các bộ chuẩn thị giác. (LAMB là họ hàng batch lớn của AdamW. Kết quả 80.4% của ResNet-50 nêu trên được huấn luyện bằng LAMB trong 600 epoch, dùng hàm mất mát entropy chéo nhị phân và không lấy trung bình trọng số. Ở đây ta sẽ không cần đến LAMB.)

<!--en:fd526baf-->
## Lập trình từng thành phần

<!--en:98edfcd0-->
Mỗi thành phần hiện đại chỉ tốn vài dòng mã. Dưới đây ta lập trình làm mượt nhãn, lịch khởi động cosin, Mixup, độ sâu ngẫu nhiên và trung bình trượt mũ trọng số. (Ta bỏ qua RandAugment :cite:`cubuk2020randaugment`, kỹ thuật áp dụng các chuỗi biến đổi ảnh tiêu chuẩn ngẫu nhiên ở cường độ đã tinh chỉnh, vì trong thực tế nó được gọi trực tiếp từ thư viện tiền xử lý và giá trị cốt lõi nằm ở khâu chọn siêu tham số hơn là lập trình.)

<!--en:b3b9e624-->
### Làm mượt nhãn

<!--en:c65e6b69-->
Dưới hàm mất mát entropy chéo tiêu chuẩn với nhãn đích one-hot, mất mát trên một mẫu đã phân loại đúng vẫn tiếp tục giảm không giới hạn khi logit của lớp đúng tiến ra $+\infty$. Vì không có bộ logit hữu hạn nào đạt cực tiểu của hàm mục tiêu, mạng liên tục bị thúc ép tới mức tự tin cực đoan và hiệu chuẩn xác suất kém. *Làm mượt nhãn* (label smoothing) :cite:`Szegedy.Vanhoucke.Ioffe.ea.2016` kiềm chế hiện tượng này bằng cách thay nhãn đích one-hot cứng bằng một phân phối mềm đặt trọng số $1-\epsilon$ vào lớp đúng $y$ và rải đều $\epsilon$ lên tất cả $K$ lớp. Ký hiệu $p_k$ là các xác suất dự đoán sau softmax, mất mát trên mỗi mẫu trở thành

<!--en:5e7af1ed-->
Số hạng đầu là entropy chéo thông thường nhân với $1-\epsilon$, còn số hạng thứ hai phạt việc đẩy xác suất của bất kỳ lớp nào về sát 0. Hàm mất mát đạt cực tiểu tại $p_y = 1-\epsilon+\epsilon/K$ và $p_k = \epsilon/K$ với mọi $k \neq y$, tương ứng với một biên độ chênh lệch hữu hạn, gọn gàng giữa các logit. Hãy xem điều gì xảy ra với một dự đoán đã đúng và rất tự tin dưới entropy chéo chưa làm mượt so với đã làm mượt:

<!--en:5c2a9cce-->
Với $\epsilon = 0.1$, mất mát tăng vọt từ 0.0001 lên 0.67. Trong bài toán ba lớp, mức mất mát làm mượt nhỏ nhất có thể đạt được là khoảng 0.29, xảy ra khi logit chiến thắng dẫn trước các logit còn lại khoảng 3.3. Do đó, khoảng cách bằng 10 bị phạt vì quá tự tin, đảo chiều gradient để kéo các logit cực đoan lùi về mức chênh lệch vừa phải thay vì tiếp tục đẩy chúng ra xa nhau.

<!--en:67ba5751-->
### Lịch cosin có giai đoạn khởi động

<!--en:8df91990-->
Các lịch bậc thang truyền thống giữ tốc độ học không đổi suốt hàng chục epoch rồi đột ngột giảm đi 10 lần – làm phát sinh thêm các siêu tham số chỉ định thời điểm giảm cần phải tinh chỉnh. Lựa chọn mặc định hiện đại :cite:`Loshchilov.Hutter.2016` vốn đã quen thuộc từ phần AlexNet trở đi (:numref:`sec_alexnet`): *khởi động* tuyến tính từ 0 lên tốc độ đỉnh $\eta_0$ qua $t_\textrm{w}$ bước, nối tiếp bởi đường *suy giảm* nửa chu kỳ cosin trơn tru về 0 tại bước $T$. Không chỉ ngăn phân kỳ sớm, giai đoạn khởi động còn cho thống kê trượt của chuẩn hóa theo batch và các mômen của bộ tối ưu thích nghi đủ thời gian ổn định trước khi những bước cập nhật kích thước đầy đủ bắt đầu, trong khi suy giảm cosin loại bỏ hẳn các ngưỡng giảm đột ngột. Dưới đây ta vẽ đồ thị `step_decay` (30 epoch, có 2 epoch khởi động) bên cạnh `d2l.cosine_warmup` (45 epoch, có 3 epoch khởi động) ở mức 79 minibatch mỗi epoch, khớp đúng với độ dài huấn luyện dùng trong thí nghiệm ở đoạn sau của mục này.

<!--en:1c567062-->
### Mixup

<!--en:d8821c75-->
*Mixup* :cite:`zhang2018mixup` điều chuẩn bộ phân loại bằng cách huấn luyện trên các tổ hợp lồi của những cặp mẫu huấn luyện. Với mỗi minibatch, phương pháp này lấy mẫu hệ số trộn $\lambda \sim \mathrm{Beta}(\alpha, \alpha)$ rồi ghép mỗi mẫu $i$ với một mẫu đối ứng $j$ từ bản xáo trộn ngẫu nhiên, tạo ra

<!--en:b675a511-->
trong đó $\mathbf{y}_i$ và $\mathbf{y}_j$ là các vector lớp one-hot nên $\tilde{\mathbf{y}}$ là một phân phối đích mềm. Vì entropy chéo tuyến tính theo phân phối đích, mất mát tính trên $\tilde{\mathbf{y}}$ đúng bằng tổng có trọng số $\lambda$ của hai giá trị entropy chéo đối với $y_i$ và $y_j$, vừa đơn giản hơn vừa tính nhanh hơn. Việc khuyến khích dự đoán nội suy tuyến tính giữa các cặp mẫu huấn luyện giúp hạn chế hiện tượng ghi nhớ gắt quanh từng điểm dữ liệu riêng lẻ. Với các giá trị nhỏ thường dùng ($\alpha \in [0.1, 0.2]$), phân phối Beta tập trung sát 0 và 1, khiến phần lớn minibatch chỉ bị nhiễu nhẹ trong khi một số ít được pha trộn mạnh. Dưới đây ta lập trình `mixup` dùng chung một giá trị $\lambda$ cho mỗi minibatch và lưu vào `d2l` để tái sử dụng trong :numref:`sec_convnext`.

<!--en:5a3a29de-->
Để quan sát trực quan hiệu ứng thật rõ, ta trộn một minibatch ảnh quần áo Fashion-MNIST với $\alpha = 2$, giá trị làm $\lambda$ tập trung quanh 0.5 (khi huấn luyện thực tế ta dùng $\alpha$ nhỏ hơn nhiều). Hàng trên hiển thị ảnh gốc và hàng dưới hiển thị ảnh pha trộn chồng lên nhau.

<!--en:0ac1df1d-->
Vì Mixup tạo ra những bức ảnh chồng hình mờ ảo không bao giờ xuất hiện trong ảnh chụp thực tế, *CutMix* :cite:`yun2019cutmix` chuyển sang pha trộn theo không gian: cắt một mảnh chữ nhật từ ảnh này, dán đè lên ảnh kia rồi trộn nhãn theo tỷ lệ diện tích của mảnh cắt, nhờ đó giữ cho mọi điểm ảnh đều chân thực ở phạm vi cục bộ. Nhiều công thức thị giác hiện đại luân phiên ngẫu nhiên giữa Mixup và CutMix qua từng minibatch (xem phần bài tập bên dưới).

<!--en:8d5fe393-->
### Độ sâu ngẫu nhiên

<!--en:4faa31ef-->
Trong khi dropout (:numref:`sec_dropout`) triệt tiêu ngẫu nhiên từng giá trị kích hoạt riêng lẻ lúc huấn luyện, *độ sâu ngẫu nhiên* (stochastic depth) :cite:`huang2016stochasticdepth` loại bỏ ngẫu nhiên toàn bộ nhánh phần dư: với xác suất $p$, nhánh phần dư của một khối bị bỏ qua để khối truyền thẳng đầu vào sang đầu ra, qua đó huấn luyện ngầm một tổ hợp các mạng con nông hơn. Kết nối phần dư giúp thao tác này an toàn vì nhánh tắt đồng nhất luôn duy trì dòng tín hiệu. Với một khối tính $\mathbf{x} + f(\mathbf{x})$, độ sâu ngẫu nhiên thay nhánh phần dư bằng

<!--en:81025784-->
Giống hệt như trong dropout nghịch đảo, phép nhân tỷ lệ $1/(1-p)$ giữ nguyên kỳ vọng đầu ra của nhánh trong lúc huấn luyện nên không cần co giãn lại khi đánh giá. Các bản lập trình hiện đại lấy mẫu $b$ độc lập cho từng mẫu trong minibatch (hàm `drop_path` bên dưới, được lưu vào `d2l` để dùng cho ConvNeXt). Kế thừa lớp `d2l.Residual` (:numref:`sec_resnet`), ta bỏ nhánh phần dư ngay trước bước cộng nhánh tắt; khi cho 1000 đầu vào ngẫu nhiên đi qua khối ở chế độ huấn luyện với $p = 0.5$, xấp xỉ một nửa số đầu ra sẽ trùng khít hoàn toàn với $\mathrm{ReLU}(\mathbf{x})$.

<!--en:245ba973-->
MXNet lưu chế độ huấn luyện trong một cờ toàn cục và `npx.dropout` tự đọc cờ này khi mạng chạy, kể cả bên trong mạng đã lai hóa. Hàm `drop_path` bản MXNet chính là dropout lấy mẫu một lần cho mỗi mẫu dữ liệu nên không nhận đối số `training`.

<!--en:e3bef312-->
Trong các kiến trúc sâu, xác suất rơi $p$ thường tăng tuyến tính từ 0 ở khối đầu tiên lên mức đỉnh 0.1–0.5 ở khối sâu nhất. Lưu ý rằng việc che mặt nạ theo từng mẫu vẫn tính toán mọi nhánh trước khi xóa về 0 các mẫu bị rơi, nên nó có tác dụng điều chuẩn chứ không tăng tốc huấn luyện; công thức gốc theo từng minibatch chỉ rút một biến $b$ duy nhất cho cả khối nên có thể bỏ qua hoàn toàn việc tính nhánh bị rơi để tiết kiệm chi phí tính toán.

<!--en:51464ebd-->
### Lấy trung bình trọng số

<!--en:1f45044f-->
Dòng cuối cùng của :numref:`tab_recipe_2015_2022` mang lại khả năng khái quát hóa tốt hơn với chi phí phụ trội gần như bằng 0. Vào cuối quá trình huấn luyện, nhiễu minibatch khiến các tham số nảy quanh đáy của một thung lũng mất mát thấp, nên lấy trung bình các điểm lặp gần nhất sẽ rơi vào gần tâm thung lũng hơn bất kỳ điểm lưu đơn lẻ nào. Trong khi *lấy trung bình trọng số ngẫu nhiên* (stochastic weight averaging, SWA) :cite:`Izmailov.Podoprikhin.Garipov.ea.2018` lấy trung bình đều các bản chụp ở giai đoạn cuối huấn luyện, các công thức thị giác hiện đại thường duy trì một *trung bình trượt mũ* (exponential moving average, EMA), đúng công thức truy hồi mà chuẩn hóa theo batch dùng cho thống kê trượt của nó (:numref:`sec_batch_norm`). Sau mỗi bước của bộ tối ưu, một *bản sao bóng* $\bar{\theta}$ của các tham số huấn luyện được sẽ pha trộn thêm bộ trọng số mới nhất $\theta$ theo hệ số suy giảm $\rho$:

<!--en:707dbcc2-->
Tham số từ $k$ bước trước mang trọng số $(1-\rho)\rho^k$, tạo ra tầm nhìn lấy trung bình hiệu dụng vào khoảng $1/(1-\rho)$ bước (bằng 100 bước khi $\rho = 0.99$). Quá trình tối ưu vẫn tiếp tục cập nhật $\theta$ như bình thường, còn khi đánh giá ta hoán đổi sang dùng $\bar{\theta}$. (Vì các thống kê trượt của chuẩn hóa theo batch là bộ đệm chứ không phải trọng số huấn luyện được, một bài tập bên dưới sẽ khảo sát cách kết hợp chúng tốt nhất với trọng số EMA.) Để thấy rõ sự đánh đổi khi chọn $\rho$, ta hãy theo dõi một trọng số giả lập tăng tuyến tính từ 0 lên 1 trong 50 bước đầu rồi dao động có nhiễu quanh mức 1.

<!--en:18a8712b-->
Tại $\rho = 0.9$ (tầm nhìn ~10 bước), trọng số bóng bám trễ sau đoạn dốc tăng khoảng 10 bước rồi dập tắt nhiễu rất hiệu quả. Tại $\rho = 0.99$ (tầm nhìn ~100 bước), đường cong còn mượt hơn nữa nhưng lại tụt hậu quá xa đến mức sau 200 bước vẫn nằm thấp hơn mức 1 khoảng 20%. Ví dụ đó minh họa cạm bẫy chính của EMA: bất cứ khi nào $1/(1-\rho)$ lớn so với tổng số bước chạy, bản sao bóng sẽ bám không kịp đà cải thiện của trọng số và cho kết quả kém hơn cả điểm lưu cuối cùng. Vì vậy, những hệ số suy giảm rất lớn như 0.999 hay 0.9999 chỉ thuộc về các lượt huấn luyện dài hơi.

<!--en:c75ec7c4-->
## Hai công thức trên cùng một mạng

<!--en:2887d925-->
Bây giờ chúng ta hãy ghép các mảnh lại và chạy một phép thử đối đầu trực tiếp trên một kiến trúc cố định duy nhất: mạng ResNet-18 của :numref:`sec_resnet`, được dựng lại từ `d2l.Residual` với khởi tạo He (:numref:`sec_numerical_stability`). Ta huấn luyện trên một tập con ngẫu nhiên gồm 10 000 ảnh Fashion-MNIST đã đổi kích thước thành $96 \times 96$ (dùng chung cho cả hai công thức trong từng lượt chạy): việc dùng ít mẫu huấn luyện hơn sẽ làm nổi bật vai trò của điều chuẩn đồng thời giữ cho các thí nghiệm lặp lại chạy nhanh. Cả hai công thức đều tính lịch tốc độ học theo từng bước trực tiếp từ `lr` và `num_steps`.

<!--en:fea68a3a-->
Cả hai mô hình dùng chung y hệt một kiến trúc và một tập chia dữ liệu huấn luyện nhưng thay đổi toàn diện công thức tối ưu hóa và điều chuẩn. *Công thức A* phản chiếu thực hành năm 2015: SGD với động lượng 0.9, suy giảm trọng số gắn kèm $5 \times 10^{-4}$, tốc độ học đỉnh 0.05 kèm 2 epoch khởi động tuyến tính rồi giảm 10 lần tại mốc 60% và 85% quá trình huấn luyện, mất mát entropy chéo thuần túy và 30 epoch. (Giai đoạn khởi động ngắn 2 epoch là một bước ổn định hiện đại nhỏ, được :citet:`Goyal.Dollar.Girshick.ea.2017` đưa vào cho SGD với minibatch lớn: nếu thiếu nó, SGD có chuẩn hóa theo batch ở tốc độ học 0.05 bị phân kỳ ngay ở epoch 1 trong khoảng một phần ba số lượt chạy của ta.) *Công thức hiện đại thu gọn* của ta dùng AdamW với suy giảm trọng số 0.05, tốc độ học đỉnh 0.002 kèm 3 epoch khởi động và suy giảm cosin, làm mượt nhãn ($\epsilon = 0.1$), Mixup ($\alpha = 0.2$) và 45 epoch (phản ánh thời lượng dài hơn mà điều chuẩn hiện đại đòi hỏi). Để thời gian chạy vừa phải, công thức này lược bỏ RandAugment, CutMix, độ sâu ngẫu nhiên và EMA, chỉ kiểm nghiệm một tập con tinh gọn của toàn bộ thực đơn.

<!--en:f5fb9f2a-->
Đừng để mức chênh lệch gấp 100 lần giữa hai con số suy giảm trọng số (0.05 so với $5 \times 10^{-4}$) đánh lừa. Tỷ phần co thực sự trên mỗi bước cập nhật bằng tốc độ học nhân với hệ số suy giảm trọng số: tại tốc độ học đỉnh, giá trị đó bằng $0.002 \times 0.05 = 10^{-4}$ đối với AdamW so với $0.05 \times 5 \times 10^{-4} = 2.5 \times 10^{-5}$ đối với SGD – vốn còn được động lượng khuếch đại lên tới 10 lần, khiến mức suy giảm hiệu dụng của SGD thực chất còn mạnh hơn. Cuối cùng, cả hai công thức đều đánh giá mất mát kiểm định bằng entropy chéo thuần túy trên các ảnh kiểm định không pha trộn; làm mượt nhãn và Mixup chỉ sửa đổi hàm mục tiêu lúc huấn luyện.

<!--en:78e3dda8-->
Trước tiên, ta huấn luyện Công thức A trong 30 epoch và đánh giá trên toàn bộ tập kiểm định gồm 10 000 ảnh.

<!--en:325c0fac-->
Tiếp theo, ta huấn luyện chính kiến trúc ấy trên đúng tập con huấn luyện ấy trong 45 epoch bằng công thức hiện đại thu gọn.

<!--en:8a5de035-->
:numref:`tab_recipe_results` báo cáo khoảng độ chính xác kiểm định qua nhiều lượt chạy lặp lại (mỗi lượt rút mới một tập con 10 000 ảnh, bộ trọng số khởi tạo và thứ tự minibatch).

<!--en:8c39c630-->
:Cùng mạng ResNet-18 dưới cả hai công thức (10 000 ảnh huấn luyện Fashion-MNIST ở độ phân giải $96 \times 96$; khoảng độ chính xác kiểm định qua các lượt chạy lặp lại).

<!--en:156e6023-->
| Công thức | Số epoch | Độ chính xác kiểm định |

<!--en:ce822964-->
| A (2015): SGD, khởi động, giảm bậc thang | 30 | 89–90.5% |

<!--en:55920dc8-->
| Hiện đại thu gọn: AdamW, cosin, làm mượt, Mixup | 45 | 90.5–91% |

<!--en:3710cf17-->
Trong mọi cặp chạy trên cùng tập con 10 000 ảnh, `ModernRecipe` đều vượt `ClassicRecipe` từ 0.5 đến 1.5 điểm phần trăm (ngay cả khi đã lược bỏ RandAugment, CutMix, độ sâu ngẫu nhiên và EMA). Ba bài học thực tế đi kèm phép so sánh này:

<!--en:f3391242-->
1. **So sánh trọn gói so với khảo sát cắt bỏ:** Vì bộ tối ưu, lịch tốc độ học, hàm mất mát, tăng cường dữ liệu và ngân sách epoch thay đổi cùng lúc, chỉ có khảo sát cắt bỏ từng yếu tố một (Bài tập :exref:`ex_training-recipes-ablation`) mới cô lập được thành phần nào đóng góp nhiều nhất – và vì tốc độ học tối ưu chênh nhau tới $25\times$ giữa AdamW ($0.002$) và SGD ($0.05$), mọi phép hoán đổi bộ tối ưu đều buộc phải tinh chỉnh lại tốc độ học.

<!--en:6ca54307-->
2. **Không bao giờ so sánh trực tiếp mất mát huấn luyện thô giữa các công thức:** Dưới `ClassicRecipe`, mất mát huấn luyện lao thẳng về 0 trong khi mất mát kiểm định bật ngược lên mức 0.4–0.5 do các logit trở nên quá tự tin; dưới `ModernRecipe`, mất mát kiểm định hạ xuống dưới 0.4 trong khi mất mát huấn luyện lại giữ ở mức *cao hơn* mất mát kiểm định vì Mixup và làm mượt nhãn đánh giá một hàm mục tiêu huấn luyện mềm đã pha trộn.

<!--en:fc4d6290-->
3. **Đọc các bảng xếp hạng đã công bố:** Vì chỉ riêng công thức huấn luyện đã dịch chuyển một mạng ResNet-50 cố định tới $>4$ điểm trên ImageNet :cite:`wightman2021resnet`, tuyên bố thắng 1 điểm trước một mô hình cơ sở chép lại từ bài báo cũ sẽ trộn lẫn công thức với kiến trúc. Ngay cả dưới cùng công thức huấn luyện, nhiễu nhãn trong tập kiểm tra và sự nhập nhằng đa vật thể trên ImageNet :cite:`Recht.Roelofs.Schmidt.ea.2019,beyer2020imagenetreal` đồng nghĩa với việc chuyển giao sang phát hiện vật thể hoặc phân vùng ảnh thường là phép thử sắc bén hơn về chất lượng mạng xương sống so với những chênh lệch dưới 1 điểm ở chỉ số top-1 trên ImageNet.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:9f75b629-->
Từ năm 2015 đến đầu thập niên 2020, công thức huấn luyện mạng tích chập đã tiến hóa trên mọi trục: bộ tối ưu thích nghi với suy giảm trọng số tách rời (AdamW, LAMB), lịch khởi động cosin, RandAugment/Mixup/CutMix, làm mượt nhãn, độ sâu ngẫu nhiên, thời lượng huấn luyện dài hơn và lấy trung bình trọng số EMA. Một công thức như vậy (LAMB, lịch cosin, RandAugment kèm Mixup và CutMix, độ sâu ngẫu nhiên, 600 epoch và không lấy trung bình trọng số) đã nâng một ResNet-50 giữ nguyên kiến trúc từ 76.1% lên 80.4% trên ImageNet. Mỗi thành phần chỉ cần vài dòng mã, và một tập con gọn nhẹ đã cải thiện ổn định ResNet-18 trên `FashionMNIST10k`. Tiếp theo, :numref:`sec_convnext` giữ cố định công thức hiện đại này và hiện đại hóa chính kiến trúc ResNet từng bước một.

<!--en:2294243a-->
## Bài tập

<!--en:73308c8d-->
1. **Entropy chéo nhị phân và Mixup.** :citet:`wightman2021resnet` huấn luyện các bộ phân loại ImageNet bằng hàm mất mát entropy chéo nhị phân (xem mỗi lớp trong số $K$ lớp là một bài toán phân loại nhị phân độc lập dùng hàm sigmoid) thay vì entropy chéo với softmax $K$ lớp. Hãy giải thích vì sao các đầu ra sigmoid độc lập lại kết hợp tự nhiên với Mixup và CutMix khi một bức ảnh pha trộn chứa đồng thời vật thể của hai lớp khác nhau.

<!--en:266b1851-->
1. [code] **CutMix.** CutMix :cite:`yun2019cutmix` lấy mẫu $\lambda \sim \mathrm{Beta}(1, 1) = \mathrm{Uniform}(0, 1)$ rồi dán một mảnh chữ nhật ngẫu nhiên từ ảnh ghép cặp đã xáo trộn sao cho bao phủ tỷ phần diện tích mục tiêu $1 - \lambda$. Hãy lập trình `cutmix` thành một biến thể thay thế trực tiếp cho `mixup`, trộn các nhãn one-hot theo đúng tỷ phần điểm ảnh *chính xác* được giữ lại sau khi cắt khung chữ nhật theo viền ảnh. Hãy huấn luyện `ModernRecipe` trên `FashionMNIST10k` một lần dùng CutMix thay cho Mixup và một lần luân phiên ngẫu nhiên giữa Mixup và CutMix ở mỗi minibatch, rồi so sánh độ chính xác kiểm định với :numref:`tab_recipe_results`.

<!--en:7be79003-->
1. [code] **Tầm nhìn lấy trung bình trọng số (EMA).** Hãy tích hợp lớp `EMA` vào `ModernRecipe` bằng cách cập nhật bộ trọng số bóng sau mỗi bước của bộ tối ưu và đánh giá độ chính xác kiểm định bằng các tham số bóng đó. Hãy quét hệ số suy giảm $\rho \in \{0.9, 0.99, 0.999\}$ trong :eqref:`eq_ema`. Hãy liên hệ giá trị $\rho$ đạt kết quả tốt nhất với tầm nhìn hiệu dụng $1/(1-\rho)$ cùng tổng số bước huấn luyện ($45 \times 79 = 3{,}555$), đồng thời giải thích nên xử lý các thống kê trượt của chuẩn hóa theo batch như thế nào khi đánh giá bằng trọng số EMA.

<!--en:26db2a61-->
1. [code] **Khảo sát cắt bỏ công thức từng thành phần một.** ● Trong :numref:`tab_recipe_results`, `ModernRecipe` vượt `ClassicRecipe` từ 0.5 đến 1.5 điểm phần trăm khi cả 5 thành phần thay đổi cùng lúc.
    1. Hãy chạy cả `ClassicRecipe` lẫn `ModernRecipe` 5 lần trên `FashionMNIST10k` để ước lượng độ lệch chuẩn giữa các lượt chạy của độ chính xác kiểm định.
    1. Xuất phát từ `ModernRecipe`, hãy lần lượt quay lui từng thành phần một về lựa chọn tương ứng trong `ClassicRecipe`: (i) bỏ Mixup, (ii) bỏ làm mượt nhãn, (iii) thay khởi động cosin bằng `step_decay`, (iv) thay AdamW bằng SGD có động lượng (tinh chỉnh lại tốc độ học đỉnh về $0.05$) và (v) rút ngắn thời lượng huấn luyện từ 45 xuống 30 epoch. Những thay đổi đơn lẻ nào vượt lên trên ngưỡng nhiễu giữa các lượt chạy?
    1. Hãy hoàn thiện bảng $2 \times 2$ kết hợp bộ tối ưu (SGD so với AdamW) $\times$ lịch tốc độ học (`step_decay` so với `cosine_warmup`) khi bật cả Mixup và làm mượt nhãn. Bộ tối ưu và lịch tốc độ học có tương tác với nhau không?
   :exlabel:`ex_training-recipes-ablation`

<!--en:b10df53f-->
1. [code] **Độ sâu ngẫu nhiên trong công thức huấn luyện.** ● Công thức hiện đại thu gọn của ta đã lược bỏ độ sâu ngẫu nhiên. Hãy đưa kỹ thuật này trở lại vào `ResNet18`:
    1. Hãy mở rộng `StochasticResidual` để hỗ trợ các khối giảm mẫu sải bước 2 có nhánh tắt $1 \times 1$, rồi dựng `ResNet18` với xác suất rơi tăng tuyến tính từ $0$ ở khối 1 đến $p_{\max}$ ở khối 8. Số lượng kỳ vọng các nhánh phần dư hoạt động trong mỗi lượt truyền xuôi là bao nhiêu theo hàm của $p_{\max}$?
    1. Hãy quét $p_{\max} \in \{0.1, 0.2, 0.5\}$ dưới `ModernRecipe` trên `FashionMNIST10k` (đối chiếu với $p_{\max} = 0$). Vì sao một mạng nông chỉ có 8 khối lại hưởng lợi ít hơn từ $p_{\max}$ lớn so với mạng sâu 50 hay 100 khối?
    1. Hãy lập trình biến thể theo từng minibatch của :citet:`huang2016stochasticdepth`, chỉ rút một biến Bernoulli $b$ duy nhất cho mỗi khối và bỏ qua hoàn toàn việc tính nhánh phần dư khi $b = 0$. Tại $p_{\max} = 0.5$, hãy so sánh tỷ phần nhánh được bỏ qua theo lý thuyết với mức giảm thời gian huấn luyện thực tế đo được.

<!--en:1bf530dd-->
[Thảo luận](https://d2l.discourse.group/t/36761)

<!--en:8e1d1a79-->
Công thức huấn luyện hiện đại cho mạng tích chập<br>**AdamW · khởi động cosin · làm mượt nhãn · Mixup và CutMix · độ sâu ngẫu nhiên · lấy trung bình trọng số EMA**

<!--en:967ae85e-->
::: {.slide title="Vì sao cải tiến kiến trúc được báo cáo thường là cải tiến công thức"}

<!--en:41a9af55-->
[Động lực và nhiễu trộn lẫn trên bảng xếp hạng]{.kicker}

<!--en:38eafcaf-->
- **Sự trở lại của ResNet-50 (Wightman và cộng sự, 2021):** Nâng cấp công thức huấn luyện đưa một ResNet-50 năm 2015 *giữ nguyên kiến trúc* từ **$76.1\%$ lên $80.4\%$** (+4.3 điểm) trên ImageNet nhờ dùng LAMB, mất mát BCE, RandAugment/Mixup/CutMix và 600 epoch.

<!--en:ea9cc06f-->
- **Quy tắc khoa học:** Luôn so sánh các kiến trúc dưới cùng công thức huấn luyện; mức thắng 1–2 điểm trước một mô hình cơ sở không được huấn luyện lại sẽ trộn lẫn công thức với kiến trúc.

<!--en:47d63efd-->
::: {.slide title="Tiến hóa của công thức huấn luyện thị giác (2015 so với 2022)"}

<!--en:12640fed-->
[Thực đơn công thức hiện đại]{.kicker}

<!--en:620a13b1-->
- **Dữ liệu và lượt truyền xuôi:** RandAugment + Mixup + CutMix + độ sâu ngẫu nhiên (`drop_path`).

<!--en:c48ef72c-->
- **Hàm mục tiêu và bộ tối ưu:** Làm mượt nhãn ($\epsilon = 0.1$) + AdamW hoặc LAMB (suy giảm trọng số tách rời) + khởi động tuyến tính và suy giảm nửa cosin qua 300–600 epoch.

<!--en:eff40975-->
- **Điểm lưu đánh giá:** Thường dùng bản sao bóng trung bình trượt mũ (EMA) $\bar{\boldsymbol{\theta}}_T$; riêng lần chạy ResNet-50 đạt $80.4\%$ không dùng EMA.

<!--en:b09bebf5-->
::: {.slide title="Suy giảm trọng số tách rời trong AdamW so với gắn kèm trong SGD"}

<!--en:9d99e476-->
[Cơ chế của bộ tối ưu]{.kicker}

<!--en:cf6dabdc-->
- **Vì sao phạt L2 thất bại trong Adam:** Chia $\lambda \boldsymbol{\theta}_t$ cho $\sqrt{\hat{\mathbf{v}}_t}$ làm các trọng số có gradient lớn lại bị co nhỏ *ít hơn*.

<!--en:e1d8c97f-->
- **So sánh giữa các bộ tối ưu:** Hãy so sánh tỷ phần co mỗi bước $\eta_0 \lambda$ ($0.002 \times 0.05 = 10^{-4}$ đối với AdamW).

<!--en:ae58226a-->
::: {.slide title="Làm mượt nhãn: chặn hữu hạn biên độ logit tối ưu"}

<!--en:f2895473-->
[Điều chuẩn hàm mất mát]{.kicker}

<!--en:4066a510-->
Dưới entropy chéo one-hot tiêu chuẩn ($-\log p_y$), việc ép mất mát tiến về 0 buộc logit lớp đúng $z_y \to +\infty$, sinh ra các dự đoán quá tự tin và hiệu chuẩn kém:

<!--en:0c324d55-->
- **Phân phối đích làm mềm:** *Làm mượt nhãn* (Szegedy và cộng sự, 2016) đặt xác suất $1 - \epsilon$ vào lớp đúng $y$ và chia đều $\epsilon$ cho cả $K$ lớp ($\epsilon / K$ mỗi lớp):
  $$l_\epsilon(\mathbf{p}, y) = -(1 - \epsilon)\log p_y - \frac{\epsilon}{K} \sum_{k=1}^K \log p_k$$

<!--en:c63fe72c-->
- **Khoảng cách logit tối ưu hữu hạn:** Đạt cực tiểu khi $p_y^* = 1 - \epsilon + \epsilon/K$ và $p_k^* = \epsilon/K$ ($k \neq y$), xảy ra tại đúng biên độ logit hữu hạn $z_y^* - z_k^* = \log\bigl(1 + \frac{K(1-\epsilon)}{\epsilon}\bigr)$ (ví dụ $\approx 3.33$ khi $K=3, \epsilon=0.1$).

<!--en:20733a37-->
- **Phạt sự tự tin thái quá:** Trên bộ logit $(10, 0, 0)$, $\epsilon=0.1$ nâng mất mát từ $0.0001$ lên $0.67$, kéo các logit cực đoan lùi lại:

<!--en:a4e33015-->
::: {.slide title="Giảm bậc thang so với suy giảm cosin kèm khởi động tuyến tính"}

<!--en:3f8bdcbc-->
[Lịch tốc độ học]{.kicker}

<!--en:f56fcb4e-->
Vẽ lịch bậc thang 30 epoch cạnh lịch khởi động cosin 45 epoch cho thấy vì sao các công thức hiện đại đã từ bỏ các bước sụt rời rạc:

<!--en:cda8041a-->
- **Khởi động ($0 \le t < t_{\textrm{w}}$):** Tăng tuyến tính $\eta_t = \eta_0 \cdot (t / t_{\textrm{w}})$, giúp thống kê trượt của BatchNorm và mômen bậc hai $\hat{\mathbf{v}}_t$ của AdamW cân bằng trước khi bước cập nhật đầy đủ diễn ra.

<!--en:c2642ee2-->
- **Suy giảm nửa chu kỳ cosin ($t_{\textrm{w}} \le t \le T$):**
  $$\eta_t = \frac{\eta_0}{2}\left(1 + \cos\frac{\pi(t - t_{\textrm{w}})}{T - t_{\textrm{w}}}\right)$$
  Loại bỏ việc tinh chỉnh epoch hạ bậc và giảm mượt về $0$ tại bước $T$.

<!--en:dc7cd99a-->
::: {.slide title="Mixup và CutMix: pha trộn cả mẫu dữ liệu lẫn nhãn"}

<!--en:3593950d-->
[Tăng cường dữ liệu]{.kicker}

<!--en:f5eb25af-->
- **Tổ hợp lồi ($\lambda \sim \mathrm{Beta}(\alpha, \alpha)$):** Mixup pha trộn toàn ảnh; CutMix dán một mảnh chữ nhật diện tích $1-\lambda$ và trộn nhãn theo diện tích.

<!--en:f8066232-->
::: {.slide title="Trực quan hóa Mixup và đối chiếu với CutMix"}

<!--en:71b43dec-->
[Hình học tăng cường dữ liệu]{.kicker}

<!--en:e1585c10-->
Trong lúc huấn luyện, $\alpha = 0.2$ làm $\lambda$ tập trung gần $0$ và $1$; dưới đây ta vẽ với $\alpha = 2.0$ ($\lambda \approx 0.5$) để nhìn rõ các ảnh quần áo pha trộn chồng lên nhau:

<!--en:61e293f8-->
- **Biên quyết định tuyến tính:** Buộc dự đoán của mạng chuyển tiếp tuyến tính giữa các lớp thay vì dao động gắt bên ngoài đa tạp huấn luyện.

<!--en:5bb91583-->
- **CutMix (Yun và cộng sự, 2019):** Vì trộn alpha toàn cục tạo ra ảnh chồng mờ ảo, CutMix dán một mảnh chữ nhật có tỷ phần diện tích $1 - \lambda$ từ $\mathbf{x}_j$ sang $\mathbf{x}_i$ rồi trộn nhãn theo đúng diện tích mảnh, bảo toàn thống kê điểm ảnh cục bộ.

<!--en:67a18c6f-->
::: {.slide title="Độ sâu ngẫu nhiên: loại bỏ trọn nhánh phần dư"}

<!--en:f8bf7148-->
[Điều chuẩn cấu trúc]{.kicker}

<!--en:a5b18102-->
- **Tổ hợp ngầm các độ sâu:** Loại bỏ toàn bộ nhánh phần dư trên từng mẫu theo lịch tuyến tính $p_\ell = (\ell/L)p_{\max}$.

<!--en:5cbb04ea-->
- **Bảo toàn kỳ vọng:** Nhân tỷ lệ với $1/(1-p_\ell)$ giúp giữ $\mathbb{E}[\mathbf{x}_{\ell+1}] = \mathbf{x}_\ell + f(\mathbf{x}_\ell)$ để khi đánh giá chỉ cần đặt $b \equiv 1$.

<!--en:b313c488-->
::: {.slide title="Lập trình và kiểm chứng `drop_path`"}

<!--en:122bdc92-->
[Mã nguồn độ sâu ngẫu nhiên]{.kicker}

<!--en:0e46f917-->
::: {.slide title="Lập trình và kiểm chứng `drop_path` (tiếp)"}

<!--en:122bdc92-2-->
[Mã nguồn độ sâu ngẫu nhiên]{.kicker}

<!--en:596e3671-->
Lấy mẫu một mặt nạ Bernoulli cho mỗi mẫu dữ liệu (`shape = (B, 1, 1, 1)`) và cho 1000 đầu vào đi qua `StochasticResidual(p=0.5)` xác nhận rằng một nửa số mẫu đi vòng qua nhánh phần dư và bằng hệt $\textrm{ReLU}(\mathbf{X})$:

<!--en:5de347cc-->
::: {.slide title="Trung bình trượt mũ (EMA) của trọng số mô hình"}

<!--en:9570a38b-->
[Lấy trung bình điểm lặp]{.kicker}

<!--en:5bd29606-->
Khi gần hội tụ, nhiễu minibatch làm các điểm lặp $\boldsymbol{\theta}_t$ của SGD/AdamW nảy qua lại trên vách của thung lũng mất mát phẳng. Duy trì một bản sao bóng không huấn luyện $\bar{\boldsymbol{\theta}}_t$ sẽ san phẳng dao động này:

<!--en:b95c5816-->
- **Cập nhật EMA sau mỗi bước của bộ tối ưu:**
  $$\bar{\boldsymbol{\theta}}_t \leftarrow \rho\,\bar{\boldsymbol{\theta}}_{t-1} + (1 - \rho)\,\boldsymbol{\theta}_t$$

<!--en:d2c9e65f-->
- **Tầm nhìn nhớ hiệu dụng $1/(1-\rho)$:** Điểm lặp $\boldsymbol{\theta}_{t-k}$ mang trọng số $(1-\rho)\rho^k$.

<!--en:c8a46f64-->
- **Cạm bẫy (tầm nhìn so với độ dài lượt chạy):** Tại $\rho = 0.99$ (tầm nhìn $100$ bước), quỹ đạo bóng vẫn tụt $20\%$ dưới đoạn dốc 50 bước ngay cả ở bước 200. Hãy luôn chọn $1/(1-\rho) \ll T$ (ví dụ chỉ dùng $\rho = 0.9999$ cho các lượt chạy $>50{,}000$ bước).

<!--en:9b9ffadb-->
::: {.slide title="Thí nghiệm có kiểm soát: một mạng ResNet-18 dưới hai công thức"}

<!--en:b2dd487e-->
[Đối đầu trực tiếp]{.kicker}

<!--en:5ff67b96-->
- **Cùng mạng ResNet-18 11.2M trên `FashionMNIST10k`:** So sánh `ClassicRecipe` (30 epoch, SGD $\eta_0=0.05$, giảm bậc thang, CE 1-hot) với `ModernRecipe` (45 epoch, AdamW $\eta_0=0.002$, khởi động cosin, Mixup $0.2$, làm mượt nhãn $0.1$).

<!--en:a31b360e-->
- **Kết quả:** `ModernRecipe` thắng trong mọi cặp chạy từ **+0.5 đến +1.5 điểm phần trăm** ($90.5\text{--}91.0\%$ so với $89.0\text{--}90.5\%$).

<!--en:c4ffaa83-->
::: {.slide title="Lập trình bước huấn luyện cổ điển so với hiện đại" except="tensorflow"}

<!--en:bf90e49c-->
[Lập trình công thức]{.kicker}

<!--en:1d35e97e-->
`ClassicRecipe` và `ModernRecipe` dùng chung `ResNet18`, chỉ khác nhau ở hai phương thức:

<!--en:34f62700-->
::: {.slide title="Lập trình công thức: lịch tốc độ học và suy giảm trọng số gắn kèm" only="tensorflow"}

<!--en:bf90e49c-2-->
[Lập trình công thức]{.kicker}

<!--en:1d35e97e-2-->
`ClassicRecipe` và `ModernRecipe` dùng chung `ResNet18`, chỉ khác nhau ở hai phương thức:

<!--en:399c317b-->
::: {.slide title="Lập trình bước huấn luyện cổ điển so với hiện đại" only="tensorflow"}

<!--en:9d4a1416-->
::: {.slide title="Quỹ đạo cơ sở: 30 epoch của công thức cổ điển A"}

<!--en:187bcb15-->
[Đường cong huấn luyện công thức cổ điển]{.kicker}

<!--en:6636b2c2-->
Dưới `ClassicRecipe` (30 epoch, entropy chéo không làm mượt và không có Mixup), mất mát huấn luyện lao về 0 trong khi mất mát kiểm định bật ngược lên $0.4\text{--}0.5$ khi các logit trở nên quá tự tin:

<!--en:7fc5bb6f-->
::: {.slide title="Cạm bẫy chẩn đoán: đừng bao giờ so sánh mất mát huấn luyện thô"}

<!--en:7d41d3bb-->
[Đọc đường cong công thức huấn luyện]{.kicker}

<!--en:596a47ef-->
Quan sát đường cong huấn luyện và kiểm định của `ModernRecipe` cho thấy một cái bẫy chẩn đoán mà nhiều người thực hành hay mắc phải:

<!--en:cf9543d0-->
- **Vì sao `train_loss > val_loss` dưới `ModernRecipe`:** `train_loss` được tính trên ảnh đã trộn Mixup với nhãn đích đã làm mượt (có cực tiểu lý thuyết bị chặn cao hẳn trên mức $0$), trong khi `val_loss` là entropy chéo thuần túy trên ảnh kiểm định sạch không pha trộn.

<!--en:26cbd97e-->
- **Hiệu chuẩn xác suất tốt hơn:** Dưới `ClassicRecipe`, mất mát huấn luyện chạm $\approx 0$ trong khi mất mát kiểm định quá tự tin bật ngược lên $0.4\text{--}0.5$; `ModernRecipe` giữ mất mát kiểm định dưới mức $0.4$.

<!--en:7dbd1c20-->
::: {.slide title="Đọc bảng xếp hạng: khảo sát cắt bỏ và dịch chuyển phân phối"}

<!--en:ca3f2751-->
[Phương pháp luận đo kiểm]{.kicker}

<!--en:4178ac9b-->
- **1. Luôn tinh chỉnh lại tốc độ học khi đổi bộ tối ưu:** AdamW ($\eta_0 = 0.002$) và SGD ($\eta_0 = 0.05$) chênh nhau tới $25\times$.

<!--en:6dcbe7d2-->
- **2. Dịch chuyển phân phối trên ImageNet-V2 (Recht và cộng sự, 2019):** Làm mọi mô hình sụt $11\text{--}14\%$ nhưng vẫn bảo toàn tuyến tính thứ hạng tương đối giữa các mô hình.

<!--en:d3cba3a4-->
- **3. Chuyển giao sang tác vụ đích:** Khi độ chính xác top-1 trên ImageNet tiến sát ngưỡng trần đa nhãn, hãy kiểm thử mạng xương sống trên phát hiện và phân vùng COCO.

<!--en:c5697f19-->
::: {.slide title="Kiểm tra khái niệm: logit làm mượt, EMA và suy giảm trọng số"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:e2a1fdec-->
Hãy kiểm tra mức nắm vững cơ chế công thức hiện đại qua ba phép tính sau:

<!--en:e442ab94-->
1. **Khoảng cách logit tối ưu dưới làm mượt nhãn:** Với $K = 10$ lớp và $\epsilon = 0.1$, làm mượt nhãn gán xác suất $p_y^*$ bằng bao nhiêu cho lớp đúng, xác suất $p_k^*$ bằng bao nhiêu cho mỗi lớp trong 9 lớp sai, và hiệu logit tối ưu $z_y^* - z_k^* = \log(p_y^* / p_k^*)$ bằng bao nhiêu?

<!--en:ffe9ea88-->
2. **Tầm nhìn EMA so với số epoch:** Trong lượt chạy 45 epoch trên `FashionMNIST10k` ($79$ bước/epoch, tổng cộng $T = 3{,}555$ bước), EMA với $\rho = 0.999$ lấy trung bình trên bao nhiêu epoch, và vì sao điều đó có thể làm giảm độ chính xác kiểm định cuối cùng?

<!--en:d6f3adc5-->
3. **Cạm bẫy kết hợp EMA + BatchNorm:** Khi bạn thay bộ trọng số bóng EMA $\bar{\boldsymbol{\theta}}$ vào lúc đánh giá, vì sao thống kê trượt $(\hat{\mu}, \hat{\sigma}^2)$ của BatchNorm có thể bị lệch nhẹ, và cách khắc phục là gì?

<!--en:557b98b6-->
**Đáp án:**

<!--en:fa7dfd6c-->
1. $p_y^* = 1 - 0.1 + 0.1/10 = 0.91$, và $p_k^* = 0.1/10 = 0.01$ cho mỗi lớp trong 9 lớp còn lại. Khoảng cách logit tối ưu là $\log(0.91 / 0.01) = \log(91) \approx \mathbf{4.51}$ (so với $\infty$ khi không làm mượt).

<!--en:7e314645-->
2. Cửa sổ hiệu dụng dài $1/(1 - 0.999) = 1{,}000$ bước $\approx \mathbf{12.7\text{ epochs}}$ (hơn một phần ba toàn bộ lượt chạy 45 epoch), kéo trung bình lùi về các trọng số non ở giai đoạn đầu chưa huấn luyện kỹ.

<!--en:3b92e61b-->
3. Hai bộ đệm `moving_mean` và `moving_var` của BatchNorm được tích lũy bằng trọng số trực tiếp $\boldsymbol{\theta}_t$ với $\rho_{\text{BN}} = 0.9$ (cửa sổ 10 bước), chứ không phải bằng trọng số đã làm trơn $\bar{\boldsymbol{\theta}}_t$. Có thể duy trì thêm bản sao bóng EMA cho các bộ đệm BN, hoặc đóng băng $\bar{\boldsymbol{\theta}}$ rồi chạy một lượt truyền xuôi qua các batch huấn luyện để tính lại thống kê BN mới.

<!--en:489f0ab3-->
::: {.slide title="Tóm tắt: các ý chính về công thức huấn luyện hiện đại"}

<!--en:d018528e-->
[Tóm tắt]{.kicker}

<!--en:08d2d255-->
| Thành phần | Công thức toán học | Vai trò thực tế và quy tắc tinh chỉnh |

<!--en:39bd2fd3-->
| **AdamW** | $\boldsymbol{\theta}_{t+1} = (1 - \eta_t \lambda)\boldsymbol{\theta}_t - \eta_t \hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ | Tách co trọng số $\eta_t \lambda$ khỏi chuẩn hóa gradient thích nghi; tốc độ học cơ sở nhỏ hơn SGD khoảng $\sim 25\times$ |

<!--en:d9fa35ad-->
| **Khởi động cosin** | Tăng tuyến tính $0 \to \eta_0$ qua $t_{\textrm{w}}$, rồi $\frac{\eta_0}{2}(1 + \cos\frac{\pi(t-t_{\textrm{w}})}{T-t_{\textrm{w}}})$ | Ngăn BN/Adam phân kỳ sớm và loại bỏ việc chọn ngưỡng hạ tốc độ học bậc thang |

<!--en:8b1ff5e7-->
| **Làm mượt nhãn** | $l_\epsilon = -(1-\epsilon)\log p_y - \frac{\epsilon}{K}\sum_k \log p_k$ | Chặn khoảng cách logit tối ưu ở mức $\log(1 + K(1-\epsilon)/\epsilon)$, cải thiện hiệu chuẩn xác suất |

<!--en:82cac13a-->
| **Mixup / CutMix** | $\tilde{\mathbf{x}} = \lambda \mathbf{x}_i + (1-\lambda)\mathbf{x}_j$, $\tilde{\mathbf{y}} = \lambda \mathbf{y}_i + (1-\lambda)\mathbf{y}_j$ | Điều chuẩn đường nối giữa các lớp; đòi hỏi thời lượng huấn luyện dài hơn (300–600 epoch trên ImageNet) |

<!--en:6fb2a641-->
| **Độ sâu ngẫu nhiên** | $\mathbf{x} + \frac{b}{1-p}f(\mathbf{x})$ với $b \sim \mathrm{Bernoulli}(1-p)$ cho mỗi mẫu | Bỏ trọn nhánh phần dư khi huấn luyện; $p_\ell$ tăng tuyến tính từ $0$ đến $p_{\max}$ theo độ sâu |

<!--en:23b98033-->
| **EMA trọng số** | $\bar{\boldsymbol{\theta}}_t \leftarrow \rho \bar{\boldsymbol{\theta}}_{t-1} + (1-\rho)\boldsymbol{\theta}_t$ | Dập dao động cuối quá trình huấn luyện với chi phí suy luận bằng 0; giữ tầm nhìn $1/(1-\rho) \ll T$ |
