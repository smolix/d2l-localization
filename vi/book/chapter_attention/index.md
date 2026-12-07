<!--en:837bd13b-->
# Cơ chế chú ý

<!--en:86a1bc05-->
Các mô hình hồi tiếp ở :numref:`chap_rnn` đọc chuỗi lần lượt từng token một và nén mọi thứ chúng đã gặp vào một trạng thái ẩn có kích thước cố định. Nếu một dự đoán ở gần cuối văn bản dài phụ thuộc vào một chi tiết từ đoạn đầu tiên, mạng hồi tiếp buộc phải ghi chi tiết đó vào trạng thái ẩn của nó từ rất lâu trước khi biết rằng thông tin ấy sẽ cần dùng đến. Thay vì nén toàn bộ lịch sử vào một vector duy nhất, liệu mạng có thể giữ lại một biểu diễn tại mọi vị trí và chỉ truy xuất đúng những gì dự đoán hiện tại đòi hỏi hay không?

<!--en:07ae40d2-->
*Cơ chế chú ý* (attention) thực hiện chính xác điều này. Tại mỗi phép tra cứu, một vector *truy vấn* (query) biểu diễn thông tin mà vị trí hiện tại đang tìm kiếm được chấm điểm đối chiếu với một vector *khóa* (key) tại từng vị trí ứng viên. Hàm softmax chuyển các điểm số đó thành những trọng số không âm có tổng bằng một, rồi tầng trả về trung bình có trọng số của các vector *giá trị* (value) được lưu tại các vị trí ấy. Vì trung bình có trọng số là một phép toán trơn, phương pháp hạ gradient có thể huấn luyện đầu cuối các phép chiếu sinh ra truy vấn, khóa và giá trị. Thực hiện song song nhiều phép tra cứu như vậy cho ta *chú ý đa đầu* (multi-head attention). Được giới thiệu ban đầu cho dịch máy nơ-ron nhằm giúp bộ giải mã tham khảo trực tiếp mọi từ nguồn :cite:`Bahdanau.Cho.Bengio.2014`, chú ý đã trở thành phép toán trộn thông tin giữa các vị trí duy nhất trong kiến trúc Transformer :cite:`Vaswani.Shazeer.Parmar.ea.2017`.

<!--en:ffdd19f3-->
Thay thế cơ chế hồi tiếp bằng phép tra cứu mọi cặp đặt ra ba thách thức mới:

<!--en:1cf1e970-->
1. **Mù trật tự:** Một tổng có trọng số bất biến với mọi phép hoán vị của đầu vào, nên thông tin vị trí phải được đưa vào một cách tường minh.

<!--en:b0f30b52-->
2. **Độ phức tạp bậc hai:** Chấm điểm toàn bộ các cặp của $n$ token đòi hỏi $O(n^2)$ phép toán và bộ nhớ, tạo động lực cho cả các nhân tính toán chính xác nhận biết vào-ra (IO-aware) lẫn các phép xấp xỉ dưới bậc hai.

<!--en:4e253e03-->
3. **Diễn giải cơ giới:** Trọng số chú ý chỉ cho thấy một đầu chú ý đọc *ở đâu*, chứ không cho biết nó tính toán *hàm gì* qua nhiều tầng.

<!--en:4bce203b-->
Ba mục đầu tiên xây dựng tầng chú ý: tra cứu khóa–giá trị khả vi (:numref:`sec_queries-keys-values`), chấm điểm tích vô hướng có chuẩn hóa tỷ lệ và che mặt nạ boolean (:numref:`sec_attention-scoring-functions`), cùng tự chú ý đa đầu (:numref:`sec_multihead-attention`). :numref:`sec_positional-information` giải quyết bài toán trật tự chuỗi thông qua các phép mã hóa vị trí tuyệt đối, quay (RoPE) và tương đối (ALiBi). Hai mục kế tiếp giải quyết bài toán quy mô tính toán: :numref:`sec_attention-at-scale` xây dựng các nhân softmax trực tuyến chia ô (FlashAttention) tránh việc phải cấp phát ma trận điểm số $n \times n$, còn :numref:`sec_windowed-linear-attention` khảo sát các biến thể chú ý cửa sổ trượt và chú ý tuyến tính. Cuối cùng, :numref:`sec_what-attention-computes` phân tích mạch chú ý đã huấn luyện thông qua luồng phần dư, phân rã QK/OV và các đầu quy nạp hai tầng, còn :numref:`sec_attention-further-reading` tổng quan các hướng mở rộng và tài liệu nghiên cứu gốc.

<!--en:41cabfbb-->
Bạn đọc muốn chuyển thẳng tới :numref:`chap_transformers` chỉ cần đọc bốn mục đầu tiên cùng công thức luồng phần dư ở đầu :numref:`sec_what-attention-computes`; các mục về chi phí tính toán có thể đọc song hành với :numref:`sec_kv-cache` và :numref:`chap_modern_rnn`.

<!--en:bb504911-->
Cơ chế chú ý: truy xuất khả vi dựa trên nội dung<br>**truy vấn, khóa và giá trị · tích vô hướng có chuẩn hóa tỷ lệ · đa đầu và GQA · RoPE và ALiBi · FlashAttention · chú ý tuyến tính · mạch chú ý**

<!--en:359d614e-->
::: {.slide title="Từ nút thắt trạng thái kích thước cố định đến tra cứu trực tiếp"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:451a4c71-->
- **Nút thắt cổ chai hồi tiếp:** Một mô hình có bề rộng $d = 768$ (GPT-2 small) đọc $n = 1{,}024$ token phải ép $1{,}024 \times 768 \approx 786{,}000$ con số lịch sử vào $768$ số thực dấu phẩy động qua một chuỗi truyền gradient dài $O(n)$ bước.

<!--en:4aaa32a2-->
- **Truy xuất dựa trên nội dung:** Giữ lại một biểu diễn tại mọi vị trí và truy xuất ngữ cảnh liên quan theo yêu cầu.

<!--en:68e80f47-->
- **Tra cứu mềm khả vi:** Thay phép khớp cơ sở dữ liệu gián đoạn bằng trung bình có trọng số softmax của các giá trị được lưu trữ, huấn luyện đầu cuối bằng lan truyền ngược.

<!--en:91807bca-->
::: {.slide title="Phép toán cốt lõi: truy vấn, khóa và giá trị"}

<!--en:053f73b8-->
[Cơ chế cốt lõi]{.kicker}

<!--en:8abcaa58-->
- **Ba vai trò tách biệt:** Mỗi phép tra cứu so sánh một **truy vấn** $\mathbf{q} \in \mathbb{R}^d$ (thông tin vị trí hiện tại tìm kiếm) với $m$ **khóa** $\mathbf{k}_i \in \mathbb{R}^d$ (thông tin mỗi vị trí ứng viên cung cấp).

<!--en:79df554e-->
- **Tổ hợp lồi các giá trị:** Các điểm số tương thích $a(\mathbf{q}, \mathbf{k}_i)$ đi qua hàm softmax để tạo thành các trọng số không âm $\alpha_i$ có tổng bằng $1$:
  $$\textrm{Attention}(\mathbf{q}, \mathcal{D}) = \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\,\mathbf{v}_i$$

<!--en:92664e51-->
- **Các đầu chú ý song song:** Một phép tra cứu tạo thành một **đầu** chú ý; chạy song song $H$ đầu cho phép một token truy xuất nhiều đối số cùng lúc.

<!--en:058f7782-->
![Phép tra cứu mềm chấm điểm truy vấn đối chiếu với các khóa và trả về một tổ hợp lồi của các giá trị.](../img/mdl-attention-soft-lookup.svg){.nostretch width=100%}

<!--en:04721d10-->
::: {.slide title="Ba thách thức nảy sinh từ phép tra cứu mọi cặp"}

<!--en:a83731ae-->
[Đánh đổi kiến trúc]{.kicker}

<!--en:1763c6c1-->
- **1. Mù trật tự:** Tổng có trọng số $\sum_i \alpha_i \mathbf{v}_i$ bất biến với phép hoán vị và bỏ qua trật tự từ, do đó đòi hỏi bảng vị trí tuyệt đối, **RoPE** hoặc **ALiBi** (**§{sec_positional-information}**).

<!--en:d74f2d0e-->
- **2. Chi phí bậc hai:** Chấm điểm mọi cặp trong $n$ token tốn $\Theta(n^2 d)$ FLOP và $O(n^2)$ bộ nhớ theo cách ngây thơ ($64\text{ GiB}$ tại $n=128\text{K}$), thúc đẩy **FlashAttention** (**§{sec_attention-at-scale}**), cửa sổ trượt và **chú ý tuyến tính** (**§{sec_windowed-linear-attention}**).

<!--en:022fa63b-->
- **3. Độ mờ đục cơ giới:** Trọng số chú ý chỉ cho biết một đầu chú ý nhìn *vào đâu*, chứ không cho biết nó tính *hàm gì* trên luồng phần dư thông qua **các mạch QK/OV** (**§{sec_what-attention-computes}**).

<!--en:0ff6467b-->
::: {.slide title="Kiến trúc và lộ trình của chương số §{num:chap_attention}"}

<!--en:99e0030a-->
[Lộ trình chương]{.kicker}

<!--en:c19c3523-->
- **Phần 1: Xây dựng tầng chú ý (§§{sec_queries-keys-values}–§{num:sec_multihead-attention}):** Tra cứu mềm khóa–giá trị, gộp hạt nhân Nadaraya–Watson, chấm điểm tích vô hướng có chuẩn hóa tỷ lệ $1/\sqrt{d}$, đại số mặt nạ boolean, cùng chú ý đa đầu và chú ý truy vấn theo nhóm.

<!--en:6adc4d8f-->
- **Phần 2: Trật tự chuỗi (§{sec_positional-information}):** Tính đẳng biến hoán vị, phép quay dạng sin, **RoPE**, **ALiBi** và mở rộng ngữ cảnh không cần huấn luyện lại.

<!--en:7bce3df4-->
- **Phần 3 và Phần 4: Quy mô và mạch chú ý (§§{sec_attention-at-scale}–§{num:sec_what-attention-computes}):** Softmax trực tuyến theo khối (**FlashAttention**), cửa sổ trượt, truy hồi chú ý tuyến tính và **các đầu quy nạp** hai tầng.

<!--en:72b72fbb-->
::: {.slide title="Các bài kiểm chuẩn xuyên suốt và hướng dẫn học tập"}

<!--en:05adf916-->
[Mạch sư phạm]{.kicker}

<!--en:5bb5449d-->
Mỗi mục đều kiểm nghiệm các khẳng định của mình trên một bài kiểm chuẩn thực thi được, đồng thời đếm chính xác số FLOP và số byte trên một đầu chú ý tham chiếu của GPT-2 small ($d = 768, H = 12, d_h = 64$):

<!--en:d79273b6-->
| Mục | Mô hình / bài kiểm chuẩn thực thi | Kết luận định lượng chính |

<!--en:ba5609c8-->
| **§{sec_queries-keys-values}–§{num:sec_attention-scoring-functions}** | Hồi quy 1D Nadaraya–Watson; tác vụ hoán vị `ToyAligner` | Bề rộng băng thông $\sigma$ và hệ số $1/\sqrt{d}$ đóng vai trò nhiệt độ softmax ngăn bão hòa gradient |

<!--en:2e74e22e-->
| **§{sec_multihead-attention}** | Câu *"Alice gave Bob the book"*; tác vụ **sao chép cả hai** với dữ liệu Gauss | Một đầu chịu sai số bình phương trung bình tương đối $\ge 1/2$; hai đầu đạt $\sim 10^{-7}$ với cùng số tham số $4d^2$ |

<!--en:d443cbff-->
| **§{sec_positional-information}** | `TinyCharLM` trên dữ liệu byte WikiText-103 ($n = 128$ $\to$ $512$) | RoPE cho perplexity trong miền thấp nhất ($7.3$); nội suy cặp chậm khôi phục ngữ cảnh gấp $4\times$ |

<!--en:446d11f9-->
| **§{sec_attention-at-scale}–§{num:sec_windowed-linear-attention}** | Softmax trực tuyến chia khúc; Flash/FlexAttention hợp nhất tới $n = 32\text{K}$ | Softmax trực tuyến giảm bộ nhớ từ $O(n^2)$ xuống $O(n)$; cửa sổ $w = 128$ tăng tốc $> 30\times$ |

<!--en:e6b7ec00-->
| **§{sec_what-attention-computes}** | `TinyCharLM` trên các mẫu ngẫu nhiên lặp lại có chu kỳ thay đổi | Hai khối học được quy nạp trong ngữ cảnh (độ chính xác $\sim 90\%$); một khối chững lại ở $\sim 10\%$ |

<!--en:fd9600fe-->
**Lộ trình nhanh tới chương số §{num:chap_transformers} (Kiến trúc Transformer):** Hãy đọc **§{sec_queries-keys-values}–§{num:sec_positional-information}** và phần mở đầu về luồng phần dư của **§{sec_what-attention-computes}**; nghiên cứu **§{sec_attention-at-scale}–§{num:sec_windowed-linear-attention}** song hành với bộ nhớ đệm KV và các mạng RNN hiện đại.
