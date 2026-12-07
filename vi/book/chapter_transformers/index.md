<!--en:325423f8-->
# Kiến trúc Transformer

<!--en:e785897f-->
:numref:`chap_attention` đã xây dựng tầng chú ý đa đầu, các phương pháp mã hóa vị trí cùng những biến thể chú ý mở rộng được sang ngữ cảnh dài. Tuy nhiên nếu đứng một mình, cơ chế chú ý chỉ là một toán tử trộn thông tin giữa các token: thiếu đi các phép biến đổi phi tuyến trên từng token, kết nối phần dư và phép chuẩn hóa, việc xếp chồng các tầng chú ý không tạo ra được một mạng sâu có thể huấn luyện ổn định. Chương này lắp ghép cơ chế chú ý thành những kiến trúc **Transformer** hoàn chỉnh :cite:`Vaswani.Shazeer.Parmar.ea.2017`, đồng thời nghiên cứu cách huấn luyện, phục vụ suy luận và mở rộng quy mô cho chúng.

<!--en:2bb20a08-->
Chúng ta bắt đầu bằng việc xây dựng và huấn luyện chồng mạng nhân quả ngay từ nền móng. :numref:`sec_transformer-block` ghép cặp cơ chế chú ý đa đầu với mạng truyền xuôi theo từng vị trí bên trong luồng phần dư chuẩn hóa trước (`RMSNorm` và `SwiGLU`), chỉ rõ vì sao phép co giãn chiếu đầu ra phần dư ($1/\sqrt{2L}$) và chuẩn hóa truy vấn–khóa giữ cho chuẩn tín hiệu cùng các logit chú ý luôn bị chặn dọc theo chiều sâu. :numref:`sec_gpt` xếp chồng các khối nhân quả này vào giữa tầng embedding token và tầng đầu ra mô hình hóa ngôn ngữ gắn kết trọng số, huấn luyện một mạng GPT cấp độ byte trên WikiText-103 đối chiếu với mô hình hồi tiếp cùng số tham số, nạp trọng số tiền huấn luyện GPT-2 (`124M`) để khảo sát lấy mẫu theo nhiệt độ và top-$k$, rồi đúc kết công thức kiến trúc chung của các LLM trọng số mở hiện đại (:numref:`sec_modern-recipe`). Vì quá trình sinh tự hồi quy ngây thơ tính lại toàn bộ tiền tố ở mọi bước, :numref:`sec_kv-cache` giới thiệu bộ nhớ đệm khóa–giá trị, đối chiếu giai đoạn điền trước giới hạn bởi tính toán với giai đoạn giải mã giới hạn bởi băng thông bộ nhớ trên mô hình roofline phần cứng, và nén bộ nhớ đệm dọc theo ba trục: số đầu chú ý (chú ý truy vấn theo nhóm và đa truy vấn), độ rộng kênh (phép chiếu khóa–giá trị hạng thấp) và độ dài chuỗi (cửa sổ trượt kèm điểm hút chú ý).

<!--en:77ccb35a-->
Không phải tác vụ nào cũng là sinh văn bản nhân quả. :numref:`sec_transformer` đối chiếu các bộ giải mã nhân quả với bộ mã hóa hai chiều được huấn luyện qua mô hình hóa ngôn ngữ có che mặt nạ :cite:`Devlin.Chang.Lee.ea.2018` cùng kiến trúc bộ mã hóa–giải mã chuỗi-sang-chuỗi ghép nối qua chú ý chéo, bao gồm cả các nút thắt tiềm ẩn kích thước cố định :cite:`Jaegle.Gimeno.Brock.ea.2021`. Tiếp đó, :numref:`sec_vision-transformer` áp dụng trực tiếp bộ mã hóa hai chiều lên hình ảnh bằng cách chiếu các mảnh điểm ảnh không chồng lấp thành các vector embedding token :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`, so sánh cấu trúc vị trí 2D học được và hiệu quả sử dụng dữ liệu với mạng ResNet có cùng số lượng tham số.

<!--en:fe1fa0b4-->
Cuối cùng, chúng ta chuyển sang quy luật mở rộng quy mô và tính toán có điều kiện. :numref:`sec_scaling-laws` đếm số lượng tham số ($N \approx 12 L d^2$) và số FLOP huấn luyện ($C \approx 6 N D$), huấn luyện một lưới gồm 15 mô hình, sử dụng các hàm khớp lũy thừa Chinchilla đã công bố :cite:`kaplan2020scaling,hoffmann2022training` để dựng đường cong IsoFLOP cùng tỷ lệ phân bổ tối ưu tính toán, đồng thời giải thích vì sao chi phí suy luận suốt vòng đời vận hành lại thúc đẩy tiền huấn luyện hiện đại hướng tới những mô hình nhỏ hơn được huấn luyện vượt xa tỷ số token trên mỗi tham số của Chinchilla. :numref:`sec_moe` tách rời sức chứa tham số lưu trữ khỏi số FLOP trên từng token bằng cách thay mạng truyền xuôi đặc bằng một ngân hàng các chuyên gia có định tuyến :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017,fedus2022switch`, so sánh phương pháp cân bằng tải dùng mất mát phụ trợ với phương pháp điều khiển độ lệch bộ định tuyến không dùng mất mát :cite:`Wang.Gao.Zeng.ea.2024`, và :numref:`sec_transformers-further-reading` điểm qua các hướng mở rộng xoay quanh vị trí chuẩn hóa, chú ý tiềm ẩn và giải mã suy đoán.

<!--en:e6c857bf-->
Kiến trúc Transformer: từ một khối đơn tới những kiến trúc tiên phong<br>**luồng phần dư · chuẩn hóa trước và SwiGLU · GPT · bộ đệm KV và mái nhà phần cứng · bộ mã hóa và ViT · quy luật mở rộng · hỗn hợp chuyên gia**

<!--en:296b0aa1-->
::: {.slide title="Vì sao chỉ riêng cơ chế chú ý là chưa đủ"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:8fb6c38e-->
- **Thiếu tính phi tuyến trên từng token:** Nếu không có mạng FFN theo từng vị trí, các tầng chú ý xếp chồng không thể tổng hợp những đặc trưng phi tuyến phân cấp bên trong từng vector token.

<!--en:5b46cad7-->
- **Mất ổn định theo chiều sâu và bức tường băng thông:** Các chồng mạng sâu đòi hỏi luồng phần dư chuẩn hóa trước, còn quá trình sinh văn bản phải luân chuyển toàn bộ $12 L d^2$ trọng số khối cùng bộ nhớ đệm KV từ HBM.

<!--en:4068a1dd-->
::: {.slide title="Bốn trụ cột kiến trúc của chương số §{num:chap_transformers}"}

<!--en:c7d201c1-->
[Lộ trình kiến trúc]{.kicker}

<!--en:253ff008-->
- **1. Xây dựng và huấn luyện (§§{sec_transformer-block}–§{num:sec_gpt}):** Chuẩn hóa trước, `RMSNorm`, `QK-Norm`, co giãn $1/\sqrt{2L}$, `SwiGLU` và tiền huấn luyện GPT chỉ dùng bộ giải mã.

<!--en:af465b30-->
- **2. Phục vụ và nén đệm (§{sec_kv-cache}):** Lưu đệm KV, phân tích mô hình roofline, GQA, MLA hạng thấp và điểm hút chú ý.

<!--en:a69656bd-->
- **3. Đấu nối lại và mở rộng quy mô (§§{sec_transformer}–§{num:sec_moe}):** Bộ mã hóa, chú ý chéo, mảnh ảnh ViT, quy luật mở rộng Chinchilla và hỗn hợp chuyên gia thưa (MoE).

<!--en:bf119ab2-->
::: {.slide title="Các bài đo chuẩn cụ thể trên một GPU xuyên suốt chương số §{num:chap_transformers}"}

<!--en:ff9e6bb1-->
[Ví dụ xuyên suốt]{.kicker}

<!--en:b30403f7-->
- Mọi cơ chế kiến trúc trong chương này đều được kiểm chứng trên những mô hình tái lập được, huấn luyện hoặc đo hồ sơ trên một GPU đơn chỉ trong vài phút:

<!--en:f8ebc089-->
- **Kiểm chứng đầu-cuối:** Từ kiểm toán khởi tạo 32 tầng và tiền huấn luyện WikiText-103 cấp độ byte cho tới đo hồ sơ mái nhà trên RTX 4090, lưới mở rộng 15 mô hình và định tuyến MoE 8 chuyên gia.

<!--en:9913bfa1-->
::: {.slide title="Từ Transformer năm 2017 đến công thức hiện đại"}

<!--en:688e3215-->
[Công thức hiện đại]{.kicker}

<!--en:aeced3fa-->
- Mọi mô hình trong chương này đều là thực thể của một hàm khởi tạo tham số hóa duy nhất mà các giá trị mặc định khớp với những LLM trọng số mở tiên phong (`RMSNorm`, `RoPE`, `SwiGLU`, GQA/MLA, MoE).

<!--en:b3f79a21-->
- **Tiếp theo (§{sec_transformer-block} Khối Transformer):** Cách đặt chuẩn hóa trước, `RMSNorm`, `QK-Norm` và `SwiGLU` ngăn chặn hiện tượng sụp đổ token và giữ cho gradient hành xử ổn định qua chiều sâu.
