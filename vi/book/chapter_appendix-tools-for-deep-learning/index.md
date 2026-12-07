<!--en:8fb4d2dc-->
# Công cụ cho học sâu

<!--en:52543bfb-->
Phần lớn độc giả lần đầu chạy mã nguồn của cuốn sách này trên máy tính xách tay hoặc ngay trong một thẻ trình duyệt: mở notebook, chạy các ô mã, đổi tốc độ học rồi chạy lại. Sớm hay muộn sẽ có thứ không còn vừa nữa. Mô hình đòi hỏi nhiều bộ nhớ hơn mức máy tính xách tay hiện có, một đợt huấn luyện kéo dài tới cả tuần, hoặc một mô hình ngôn ngữ mở tải về cho dự án cuối tuần chỉ nhả ra được ba từ mỗi giây. Bề ngoài, mỗi tình huống trông như một câu hỏi nên chọn sản phẩm công nghệ nào. Nhưng ẩn phía dưới, chỉ có bấy nhiêu câu hỏi cốt lõi lặp đi lặp lại: tác vụ có nhét vừa bộ nhớ không, yếu tố nào giới hạn tốc độ của nó và một kết quả hoàn chỉnh sẽ tốn bao nhiêu chi phí?

<!--en:35dc7d83-->
Sản phẩm công nghệ thay đổi chỉ sau vài tháng, nhưng câu trả lời luôn tựa trên một vài quy luật bền vững hơn nhiều. Bộ nhớ quyết định tác vụ có chạy được hay không, nên ta luôn kiểm tra xem bài toán có nhét vừa bộ nhớ không trước khi tìm cách tăng tốc. Khi một mô hình ngôn ngữ sinh văn bản, nó phải đọc từ bộ nhớ toàn bộ các trọng số cần dùng một lần cho mỗi token mới, nên băng thông bộ nhớ ấn định tốc độ sinh. Cỗ máy có giá thuê mỗi giờ rẻ nhất chưa chắc mang lại thí nghiệm rẻ nhất nếu nó chạy quá chậm hoặc gãy gánh giữa đường, do đó ta luôn so sánh tổng chi phí cho mỗi kết quả hoàn thành. Và một kết quả không thể chạy tái lập lại từ những gì đã ghi chép thì không thể kiểm chứng hay kế thừa, nên tính tái lập phải nằm ngay trong quy trình làm việc từ ô mã đầu tiên. Ở :numref:`chap_performance`, một chương trình bị giới hạn bởi số học, bởi băng thông bộ nhớ hoặc bởi chi phí điều phối phát lệnh. Những quy tắc trong chương này vận dụng chính mô hình đó vào các quyết định thực tế: nên chạy gì, thuê gì, mua gì và triển khai ra sao.

<!--en:f8af5c3c-->
Chương này đi từ một notebook tương tác đơn lẻ tới huấn luyện đa máy và phục vụ mô hình trong môi trường thực tế. Chúng ta bắt đầu từ nơi mã nguồn chạy hằng ngày: quản lý trạng thái kernel Jupyter và môi trường `uv` cục bộ để kết quả không phụ thuộc vào lịch sử chạy ô ngầm (:numref:`sec_interactive_development`), chạy notebook không cần thiết lập máy cục bộ trên Colab và Kaggle (:numref:`sec_hosted_notebooks`), rồi định giá các bộ tăng tốc đám mây đi thuê theo tổng chi phí của một kết quả hoàn thành (:numref:`sec_cloud_instances`). Tiếp đó, ta chuyển sang phần cứng và các tài nguyên bên ngoài: chọn mua máy dựa trên dung lượng bộ nhớ, băng thông cùng cận tính toán (:numref:`sec_hardware_buyers`), cũng như tìm kiếm, đánh giá, ghim phiên bản và rà soát giấy phép của các mô hình tiền huấn luyện cùng tập dữ liệu trên các kho công cộng (:numref:`sec_software_ecosystem`). Cuối cùng, ta mở rộng quy mô qua nhiều máy và nhiều người cộng tác: phân hoạch quá trình huấn luyện trên nhiều bộ tăng tốc (:numref:`sec_training_systems`), phục vụ đồng thời nhiều người dùng dưới các mục tiêu độ trễ (:numref:`sec_model_serving`), và tìm hiểu cách chính cuốn sách này được dựng và duy trì từ các tệp nguồn Markdown duy nhất (:numref:`sec_developers_guide`).

<!--en:7da7f1cb-->
Giá cả, tên sản phẩm, hạn ngạch và phiên bản thư viện thay đổi rất nhanh. Các mục trích dẫn số liệu đều ghi kèm thời điểm khảo sát; hãy luôn kiểm tra lại trước khi áp dụng.

<!--en:604fe18a-->
Các trang tài liệu tiện ích và tham chiếu API `d2l` sinh tự động vẫn được giữ dưới dạng trang tra cứu HTML có thể tìm kiếm, nhưng không nằm trong mạch giảng dạy tuần tự hay trong ấn bản PDF.

<!--en:5dd576ec-->
## Tài liệu và đọc thêm {.unnumbered}

<!--en:71077584-->
Các nguồn tài liệu dưới đây đồng hành cùng từng mục của chương này, trải từ kỹ năng làm việc trên một máy đơn lẻ cho tới huấn luyện và phục vụ mô hình ở quy mô lớn. Tất cả đều mở miễn phí trực tuyến.

<!--en:1a925603-->
**Hệ thống và mở rộng quy mô**

<!--en:3474c6d3-->
- [How to Scale Your Model – Austin et al., Google DeepMind (2025)](https://jax-ml.github.io/scaling-book/): cuốn sách trực tuyến về cách dự đoán hiệu năng trước khi đo đạc, trình bày mô hình roofline, cấu trúc giải phẫu TPU và GPU, các chiến lược song song và số học suy luận kèm bài tính cụ thể bổ trợ cho :numref:`sec_hardware_buyers`, :numref:`sec_training_systems` và :numref:`sec_model_serving`.

<!--en:783b25e3-->
- [The Ultra-Scale Playbook – Hugging Face (2025)](https://huggingface.co/spaces/nanotron/ultrascale-playbook): cẩm nang huấn luyện trên cụm GPU đúc kết từ hơn 4000 lần chạy thực đo trên quy mô tới 512 GPU; mở rộng :numref:`sec_training_systems` với bảng phân tích ngân sách bộ nhớ chi tiết và các đánh đổi khi kết hợp nhiều chiều song song.

<!--en:1cb373fe-->
- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/): chuỗi bài giảng trên YouTube và bài tập lớn trên GitHub xây dựng một mô hình ngôn ngữ trọn vẹn từ đầu đến cuối, đi từ tách token qua huấn luyện phân tán tới suy luận; học phần đồng hành rất tốt với :numref:`sec_training_systems` và :numref:`sec_model_serving`.

<!--en:98115f0f-->
- [GPU MODE lectures](https://github.com/gpu-mode/lectures): kho video, trang chiếu và notebook đi từ nền tảng CUDA đến FlashAttention và lượng tử hóa, dành cho độc giả muốn trực tiếp viết các kernel mà :numref:`sec_hardware_buyers` đã ước lượng giới hạn vật lý.

<!--en:38908ea7-->
**Tư duy hiệu năng**

<!--en:a4fc976e-->
- [Making Deep Learning Go Brrrr From First Principles – Horace He (2022)](https://horace.io/brrr_intro.html): bài luận ngắn gọn chia thời gian chạy của chương trình thành ba phần gồm tính toán, băng thông bộ nhớ và chi phí điều phối – chính là phép phân chia đứng sau :numref:`sec_hardware_buyers`.

<!--en:46a39da1-->
- [Transformer Inference Arithmetic – kipply (2022)](https://kipp.ly/p/transformer-inference-arithmetic): tính tay chi tiết kích thước bộ nhớ đệm KV và giới hạn băng thông của khâu giải mã, nền tảng của các ước lượng trong :numref:`sec_hardware_buyers` và :numref:`sec_model_serving`.

<!--en:c18a5abb-->
- [Accelerating Generative AI with PyTorch II: GPT, Fast – PyTorch team (2023)](https://pytorch.org/blog/accelerating-generative-ai-2/): đi kèm mã nguồn [gpt-fast](https://github.com/meta-pytorch/gpt-fast); trình bày từng bước cách tăng tốc suy luận lên gần 10× trong chưa đầy 1000 dòng mã PyTorch nhờ biên dịch, lượng tử hóa, giải mã suy đoán và song song tensor.

<!--en:e6855df9-->
- [Which GPU for Deep Learning? – Tim Dettmers (2023)](https://timdettmers.com/2023/01/30/which-gpu-for-deep-learning/): cập nhật lần cuối vào tháng 1 năm 2023 nên các ví dụ linh kiện đã cũ, nhưng phương pháp chọn GPU xuất phát từ khối lượng công việc vẫn bổ trợ rất tốt cho :numref:`sec_hardware_buyers`.

<!--en:5d8b025f-->
**Bài tổng quan**

<!--en:5f8b0eff-->
- [A Survey on Efficient Inference for Large Language Models – Zhou et al. (2024)](https://arxiv.org/abs/2404.14294): hệ thống phân loại các kỹ thuật tối ưu suy luận ở cấp dữ liệu, mô hình và hệ thống kèm thực nghiệm đối chiếu trên những phương pháp tiêu biểu; tài liệu nền cho :numref:`sec_model_serving`.

<!--en:774f6e59-->
- [A Survey on Large Language Model Acceleration Based on KV Cache Management – Li et al. (2024)](https://arxiv.org/abs/2412.19442): tổng hợp các phương pháp lưu trữ, nén và trục xuất bộ nhớ đệm KV được giới thiệu trong :numref:`sec_model_serving`, kèm danh mục bài báo chọn lọc.

<!--en:eeeb051a-->
**Cập nhật thực tiễn**

<!--en:bd3915f4-->
- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/) và [llama.cpp discussions](https://github.com/ggml-org/llama.cpp/discussions): báo cáo phát hành mô hình mới, kết quả lượng tử hóa, số đo phần cứng thực tế và các nỗ lực tái lập độc lập; :numref:`sec_software_ecosystem` hướng dẫn cách thẩm định độ tin cậy của những nguồn thông tin này.

<!--en:0b9f61a6-->
- [Pro Git – Chacon and Straub](https://git-scm.com/book/en/v2): cuốn sách miễn phí mà các chương 1–3 và chương 6 trình bày trọn vẹn quy trình làm việc với Git và yêu cầu kéo được giả định sẵn trong :numref:`sec_developers_guide`.

<!--en:e76fff19-->
Công cụ cho học sâu: từ notebook cục bộ đến cụm máy phân tán và hệ thống phục vụ<br>**kernel tái lập · môi trường trực tuyến · kinh tế học đám mây · roofline phần cứng · tài nguyên trọng số mở · huấn luyện phân tán · động cơ suy luận**

<!--en:c169e67c-->
::: {.slide title="Bốn câu hỏi hệ thống đằng sau mọi lựa chọn công cụ"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:6a02baab-->
- **1. Tác vụ có nhét vừa bộ nhớ không?** Quá trình huấn luyện giữ tham số, gradient, mômen bộ tối ưu ($16N$) và kích hoạt trong VRAM; lỗi tràn bộ nhớ OOM chặn đứng lần chạy trước cả khi FLOP/s kịp có ý nghĩa.

<!--en:d07db932-->
- **2. Yếu tố nào chặn trên thông lượng?** Huấn luyện và prefill prompt bị giới hạn bởi tính toán, trong khi giải mã tự hồi quy cỡ batch 1 bị giới hạn bởi băng thông bộ nhớ.

<!--en:63b97272-->
- **3. Chi phí và tính tái lập:** Tối ưu tổng chi phí cho mỗi kết quả hoàn thành (gồm thiết lập, truyền dữ liệu ra ngoài và khôi phục máy spot) đồng thời khóa chặt môi trường/mã băm SHA ngay từ ô đầu tiên.

<!--en:517c847d-->
::: {.slide title="Ba phương trình nguyên lý gốc để định cỡ hệ thống"}

<!--en:b2d9898b-->
[Các quy tắc định lượng]{.kicker}

<!--en:7fd2b1d8-->
- **Trạng thái và chi phí tính toán huấn luyện (§{sec_hosted_notebooks}, §{sec_hardware_buyers}, §{sec_training_systems}):** Adam độ chính xác hỗn hợp dùng $16\text{ B/param}$ và tiêu tốn $C \approx 6ND\text{ FLOPs}$ qua $N$ tham số và $D$ token.

<!--en:50b9507a-->
- **Giải mã và chu kỳ lưu checkpoint (§{sec_hosted_notebooks}–§{num:sec_model_serving}):** Giải mã cỡ batch 1 đọc luồng $B_w + B_{\text{kv}}$ ở băng thông $\beta$, còn định luật của Young lưu checkpoint sau mỗi $\tau^* = \sqrt{2\delta M}$.

<!--en:d694597f-->
::: {.slide title="Lộ trình của §{num:chap_appendix_tools}: từ máy tính xách tay đến vận hành thực tế"}

<!--en:00be04d1-->
[Kiến trúc chương]{.kicker}

<!--en:ad3d532b-->
- **§{sec_interactive_development}–§{num:sec_cloud_instances} Notebook, máy ảo trực tuyến và đám mây:** Kỷ luật trạng thái kernel, tệp khóa `uv`, lưu trữ bền vững trên Colab/Kaggle và chi phí đám mây cho mỗi kết quả hoàn thành.

<!--en:46b2f579-->
- **§{sec_hardware_buyers}–§{num:sec_software_ecosystem} Phần cứng và hệ sinh thái:** Cận roofline dung lượng so với băng thông, bộ nhớ hợp nhất cho MoE, độ phân giải xếp hạng Elo trên Arena và ghim `safetensors`/SHA.

<!--en:931e7f99-->
- **§{sec_training_systems}–§{num:sec_utils} Mở rộng quy mô, phục vụ và cấu trúc nội bộ D2L:** DDP/FSDP2, song song 3D, gom batch liên tục, PagedAttention và hệ thống dựng một nguồn duy nhất của D2L.

<!--en:8142e7ce-->
::: {.slide title="Các bài tính chuẩn thực tế xuyên suốt toàn chương"}

<!--en:05adf916-->
[Mạch sư phạm]{.kicker}

<!--en:06cebc8a-->
- **Thiết lập tái lập và bài toán kinh tế (§{sec_interactive_development}–§{num:sec_cloud_instances}):** `uv pip sync`, dấu vân tay môi trường và mô hình chi phí đám mây có tính công kỹ sư trên 4090 / A100 / H100.

<!--en:f26e36ed-->
- **Định cỡ và kiểm chứng (§{sec_hardware_buyers}–§{num:sec_software_ecosystem}):** Trạng thái huấn luyện 7B ($78\text{ GiB}$ toàn phần so với $\sim 4\text{ GiB}$ QLoRA), cận giải mã, sai số chuẩn Bradley-Terry ($347/\sqrt{v}$) và bản kê khai đóng băng.

<!--en:e6bc6299-->
- **Huấn luyện phân tán, phục vụ và hệ thống dựng (§{sec_training_systems}–§{num:sec_developers_guide}):** FSDP2 trên 8 GPU ($22\text{ GiB}$ so với $95\text{ GiB}$ của DDP), trình mô phỏng gom batch liên tục và băm đầu ra theo tiền tố.

<!--en:5ec7fbd8-->
::: {.slide title="Cách đọc chương này và giữ kiến thức luôn cập nhật"}

<!--en:123f19cf-->
[Hướng dẫn học tập]{.kicker}

<!--en:33b7fe08-->
- **Thiết lập tức thì (§{sec_interactive_development}–§{num:sec_hosted_notebooks}):** Bắt đầu từ đây để chạy các notebook của sách ngay trên máy bằng `uv` hoặc trên Colab và Kaggle mà không mất dữ liệu khi hết phiên tạm thời.

<!--en:50ebd20b-->
- **Quyết định hạ tầng (§{sec_cloud_instances}–§{num:sec_software_ecosystem}):** Đọc các mục này trước khi thuê GPU đám mây, dựng máy trạm cá nhân hoặc tích hợp một checkpoint trọng số mở từ Hugging Face.

<!--en:ecb18b1a-->
- **Mở rộng quy mô và đóng góp (§{sec_training_systems}–§{num:sec_utils}):** Học §{sec_training_systems}–§{num:sec_model_serving} song song với §{num:chap_performance} (*Hiệu năng tính toán*) cho huấn luyện đa GPU và phục vụ LLM, xem §{sec_developers_guide} để đóng góp cho D2L và §{sec_utils} để tra cứu tiện ích `d2l`.

<!--en:c10e68dc-->
- **Tài liệu tham khảo đồng hành:** Kết hợp chương này với *How to Scale Your Model* của DeepMind, *Ultra-Scale Playbook* của Hugging Face và khóa học Stanford CS336.

<!--en:05480b67-->
**Tiếp theo (§{sec_interactive_development} Notebook):** Mô hình thực thi kernel Jupyter hoạt động ra sao, vì sao trạng thái ẩn phá vỡ tính tái lập và cách thiết lập môi trường cục bộ tất định bằng `uv`.
