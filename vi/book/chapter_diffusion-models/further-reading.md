<!--en:7902ddfd-->
# Đọc thêm

<!--en:243f93d1-->
Mục này tập hợp các chuyên khảo, tài liệu hướng dẫn, các bản lập trình tham chiếu và những công trình gốc mở rộng các phương pháp đã xây dựng trong chương này.

<!--en:21b2a03a-->
## Chuyên khảo, khóa học và mã nguồn

<!--en:08face5d-->
- [*The Principles of Diffusion Models*](https://arxiv.org/abs/2510.21890) :cite:`Lai.Song.Kim.ea.2025` suy dẫn các mô hình khuếch tán theo cả ba nhánh biến phân, dựa trên hàm điểm và dựa trên dòng, đồng thời chỉ rõ nơi ba nhánh gặp nhau.

<!--en:7dd3f191-->
- Bộ [bài giảng ghi chép, bài thuyết giảng và bài thực hành](https://diffusion.csail.mit.edu/) thuộc học phần 6.S184 của MIT :cite:`Holderrieth.Erives.2025` bao quát khớp dòng, transformer khuếch tán tiềm ẩn và khuếch tán rời rạc.

<!--en:7224b94e-->
- [*Diffusion Meets Flow Matching*](https://diffusionflow.github.io/) :cite:`Gao.Hoogeboom.Heek.ea.2024` minh họa bằng các hình vẽ tương tác rằng DDIM và bộ lấy mẫu Euler của khớp dòng hoàn toàn tương đương qua một phép co giãn lại lịch thời gian.

<!--en:94286aad-->
- Tài liệu [*Flow Matching Guide and Code*](https://arxiv.org/abs/2412.06264) :cite:`Lipman.Havasi.Holderrieth.ea.2024` cùng [thư viện đi kèm](https://github.com/facebookresearch/flow_matching) cung cấp đầy đủ các phép chứng minh và mã nguồn tham chiếu cho :numref:`sec_diffusion-gaussian-paths`.

<!--en:ecb3c42c-->
- [*Step-by-Step Diffusion*](https://arxiv.org/abs/2406.08929) :cite:`Nakkiran.Bradley.Zhou.ea.2025` suy ra các bộ lấy mẫu tất định và ngẫu nhiên (:numref:`sec_diffusion-integration` và :numref:`sec_diffusion-samplers`) chỉ từ xác suất sơ cấp mà không cần giải tích ngẫu nhiên.

<!--en:292b57c7-->
- [Trang blog](https://sander.ai/) của Sander Dieleman khảo sát khử nhiễu trên miền tần số :cite:`Dieleman.2024`, biểu diễn tiềm ẩn :cite:`Dieleman.2025`, ánh xạ dòng :cite:`Dieleman.2026` cũng như so sánh khuếch tán liên tục và rời rạc cho ngôn ngữ :cite:`Dieleman.2026b`.

<!--en:f4863c1d-->
- Các bản lập trình tham chiếu gồm [kho mã DDPM chính thức](https://github.com/hojonathanho/diffusion) :cite:`ho2020denoising`, [kho mã Score SDE](https://github.com/yang-song/score_sde_pytorch) :cite:`song2021score` và [kho mã MDLM](https://github.com/kuleshov-group/mdlm) :cite:`Sahoo.Arriola.Schiff.ea.2024`.

<!--en:c50e15d7-->
- [Khóa học *Deep Generative Models*](https://kuleshov-group.github.io/dgm-website/) :cite:`Kuleshov.2023`, [bài hướng dẫn dựa trên hàm điểm](https://yang-song.net/blog/2021/score/) của Yang Song :cite:`Song.2021`, bài viết [*What Are Diffusion Models?*](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) của Lilian Weng :cite:`Weng.2021` và :citet:`Luo.2022` mang đến các bài tổng quan dễ tiếp cận về khớp hàm điểm và khuếch tán biến phân.

<!--en:bad89039-->
Năm bài báo gốc đóng vai trò nền tảng đặc biệt quan trọng: :citet:`Karras.Aittala.Aila.ea.2022` (EDM) tách bạch bộ lấy mẫu, tiền điều kiện và lịch nhiễu; :citet:`Esser.Kulal.Blattmann.ea.2024` (Stable Diffusion 3) kết hợp dòng chỉnh lưu với transformer khuếch tán đa phương thức; :citet:`Lu.Zhou.Bao.ea.2025` (DPM-Solver++) phân tích các bộ giải bậc cao dưới tác động của dẫn hướng; :citet:`Lu.Song.2025` (sCM) ổn định hóa mô hình nhất quán thời gian liên tục ở quy mô lớn; và :citet:`Sahoo.Arriola.Schiff.ea.2024` (MDLM) đưa ra công thức gọn sáng cho khuếch tán rời rạc che mặt nạ. Các chủ đề lân cận xuất hiện trong :numref:`sec_gan-further-reading` (chưng cất đối kháng và khớp phân phối, đánh giá FID) cùng :numref:`sec_mdl-dynamics-further-reading` (bộ tích phân hàm mũ, cận sai số hàm điểm và cầu Schrödinger).

<!--en:0bde3a80-->
## Mô hình dựa trên năng lượng và khớp hàm điểm

<!--en:358d6d8c-->
**Huấn luyện mô hình dựa trên năng lượng.** :citet:`Song.Kingma.2021` tổng quan các phương pháp huấn luyện hợp lý cực đại cho mật độ chưa chuẩn hóa. Phân kỳ tương phản khởi tạo các chuỗi MCMC ngắn ngay tại điểm dữ liệu :cite:`Hinton.2002` nên ngăn chuỗi trộn lẫn giữa các mode tách biệt (:numref:`sec_diffusion-denoising`), trong khi phân kỳ tương phản bền bỉ duy trì trạng thái chuỗi xuyên suốt các bước cập nhật tham số :cite:`Tieleman.2008,Du.Mordatch.2019`.

<!--en:2edb1f15-->
**Ước lượng tương phản nhiễu.** Thay vì khử hằng số chuẩn hóa bằng phép lấy đạo hàm, :citet:`Gutmann.Hyvarinen.2012` xem nó như một tham số học được và huấn luyện mô hình thông qua hồi quy logistic đối chiếu với một phân phối nhiễu đã biết.

<!--en:49172c91-->
**Giới hạn của khớp hàm điểm.** Sự mù của phân kỳ Fisher trước trọng số các mode ngăn cách bởi thung lũng mật độ thấp (:numref:`sec_diffusion-denoising`) được phân tích bởi :citet:`Wenliang.Kanagawa.2020`, và :citet:`Koehler.Heckett.Risteski.2022` chặn hiệu quả thống kê của khớp hàm điểm thông qua các hằng số đẳng chu.

<!--en:843ff3c7-->
**Quy tắc thực nghiệm cho thang nhiễu.** :citet:`Song.Ermon.2020` đưa ra bốn quy tắc thực hành cho các thang nhiễu cấp số nhân (:numref:`sec_diffusion-gaussian-paths`): đặt mức nhiễu cực đại bằng khoảng cách từng đôi lớn nhất trong tập huấn luyện, chọn các mức kế cận đủ sát để các lớp vỏ xác suất cao chồng lấp lên nhau (Bài tập :exref:`ex_gaussian-paths-ladder-spacing` trong :numref:`sec_diffusion-gaussian-paths`), tinh chỉnh kích thước bước Langevin và áp dụng trung bình trượt hàm mũ lên bộ trọng số.

<!--en:43c71512-->
**Bayes thực nghiệm.** Công thức Tweedie bắt nguồn từ ước lượng Bayes thực nghiệm :cite:`Robbins.1956`, và :citet:`Efron.2011` đã phổ biến việc sử dụng nó để hiệu chỉnh độ chệch chọn lọc trong bài toán ước lượng nhiều chiều.

<!--en:6b534ab1-->
## Mạng xử lý ảnh và dẫn hướng

<!--en:f06c3c9d-->
**Kiến trúc U-Net ở quy mô lớn.** :citet:`Dhariwal.Nichol.2021` (ADM) bổ sung cho mạng U-Net của DDPM cơ chế chú ý đa độ phân giải, lấy mẫu lại phần dư và chuẩn hóa theo nhóm thích ứng. :citet:`Karras.Aittala.Lehtinen.ea.2024` (EDM2) thiết kế lại U-Net nhằm bảo toàn độ lớn của kích hoạt và trọng số, đồng thời giới thiệu kỹ thuật tái tạo EMA hậu nghiệm từ các điểm lưu định kỳ.

<!--en:6f1d843b-->
**Dẫn hướng không gây bão hòa.** Hệ số dẫn hướng lớn dễ làm bão hòa cường độ điểm ảnh (Bài tập :exref:`ex_image-diffusion-thresholding` trong :numref:`sec_diffusion-images`). :citet:`Sadat.Hilliges.Weber.2025` phân tách lượng cập nhật dẫn hướng thành hai thành phần song song và trực giao với dự đoán có điều kiện, rồi hãm bớt thành phần song song để ngăn bão hòa.

<!--en:8ecba538-->
**Điều kiện hóa không gian.** ControlNet :cite:`Zhang.Rao.Agrawala.2023` điều kiện hóa một mô hình sinh ảnh từ văn bản tiền huấn luyện theo các bản đồ không gian (biên, độ sâu, tư thế) bằng một bản sao huấn luyện được của bộ mã hóa nối vào mạng chính qua các tầng khởi tạo bằng không.

<!--en:d3bea0c1-->
## Đánh giá, ghi nhớ và khái quát hóa

<!--en:a8fd78b6-->
**Độ bám sát prompt.** Vì khoảng cách Fréchet chỉ đo độ tương đồng giữa hai phân phối chứ không đo mức độ tuân thủ nội dung prompt, CLIPScore :cite:`Hessel.Holtzman.Forbes.ea.2021` đo độ tương đồng ảnh–chú thích trong không gian embedding chung, còn GenEval :cite:`Ghosh.Hajishirzi.Schmidt.2023` kiểm tra số lượng, vị trí và thuộc tính vật thể bằng một bộ phát hiện đối tượng.

<!--en:26873971-->
**Hiện tượng ghi nhớ.** :citet:`Carlini.Hayes.Nasr.ea.2023` trích xuất được các bản sao gần trùng khớp với ảnh huấn luyện từ những mô hình sinh ảnh từ văn bản cỡ lớn, còn :citet:`Biroli.Bonnaire.deBortoli.ea.2024` chỉ ra các chế độ động lực tách biệt trong quá trình ngược tương ứng với giai đoạn chốt lớp đối tượng (phân loài) và giai đoạn ghi nhớ điểm dữ liệu huấn luyện (sụp đổ).

<!--en:f95f5085-->
**Khái quát hóa của bộ khử nhiễu.** Mặc dù nghiệm cực tiểu thực nghiệm chính xác của hàm mục tiêu khử nhiễu sẽ ghi nhớ toàn bộ tập huấn luyện hữu hạn, :citet:`Bertrand.Gagneux.Massias.ea.2025` chứng minh rằng riêng nhiễu trong mục tiêu không đủ giải thích khả năng khái quát hóa. Các bộ khử nhiễu huấn luyện trên những tập con rời nhau lại học được các trường hàm điểm gần như hệt nhau :cite:`Kadkhodaie.Guth.Simoncelli.ea.2024`, phần lớn được chi phối bởi tính cục bộ và tính đẳng biến của phép tích chập :cite:`Kamb.Ganguli.2025`; xem bài tổng quan của :citet:`Massias.Bertrand.2026`.

<!--en:d29b7e35-->
## Bộ lấy mẫu, chỉnh sửa ảnh và bài toán ngược

<!--en:f945cc79-->
**Bộ giải cho lấy mẫu có dẫn hướng.** Hệ số dẫn hướng lớn làm mất ổn định các bộ giải bậc cao tham số hóa theo dự đoán nhiễu (Bài tập :exref:`ex_samplers-dpm-solver` trong :numref:`sec_diffusion-samplers`). DPM-Solver++ :cite:`Lu.Zhou.Bao.ea.2025` chuyển sang tham số hóa cập nhật đa bước theo ước lượng ảnh sạch, còn UniPC :cite:`Zhao.Bai.Rao.ea.2023` bổ sung thêm một bước hiệu chỉnh không tốn thêm lần gọi mạng.

<!--en:278a52df-->
**Tính ngẫu nhiên trong bộ giải ODE.** :citet:`Karras.Aittala.Aila.ea.2022` bơm một lượng nhiễu nhỏ trước mỗi bước Heun, trong khi phương pháp lấy mẫu Restart :cite:`Xu.Deng.Cheng.ea.2023` xen kẽ tích phân ODE tất định với các bước nhảy thêm nhiễu thuận lớn hơn nhằm co giảm sai số rời rạc hóa tích lũy.

<!--en:c02f2f27-->
**Nghịch đảo chính xác.** Vì nghịch đảo DDIM (:numref:`sec_diffusion-samplers`) tích lũy sai số rời rạc hóa khi dùng dẫn hướng không cần bộ phân loại, nghịch đảo văn bản rỗng :cite:`Mokady.Hertz.Aberman.ea.2023` tối ưu hóa vector embedding không điều kiện xoay quanh một quỹ đạo không dẫn hướng, còn EDICT :cite:`Wallace.Gokul.Naik.2023` dùng cặp phép biến đổi affine liên kết để đạt tính khả nghịch chính xác.

<!--en:d5ace9b1-->
**Giải bài toán ngược không cần huấn luyện lại.** Đối với các bài toán ngược tuyến tính như khử nhòe hay siêu phân giải, lấy mẫu hậu nghiệm khuếch tán (DPS) :cite:`Chung.Kim.Mccann.ea.2023` xấp xỉ gradient hàm hợp lý của phép đo ngay tại kỳ vọng hậu nghiệm $\hat{\mathbf{x}}_0(\mathbf{x}_t)$, trong khi DDRM :cite:`Kawar.Elad.Ermon.ea.2022` vận hành trên miền phổ của toán tử đo.

<!--en:01e8f000-->
## Lịch nhiễu, đánh trọng số và hàm hợp lý

<!--en:d3bf9c07-->
**Học phương sai ngược.** Bên cạnh lịch cosin (:numref:`sec_diffusion-gaussian-paths`), :citet:`Nichol.Dhariwal.2021` tham số hóa phương sai quá trình ngược dưới dạng phép nội suy học được giữa $\tilde\beta_k$ và $\beta_k$, huấn luyện trực tiếp trên cận biến phân.

<!--en:ad9f0f6f-->
**Đánh trọng số Min-SNR.** :citet:`Hang.Gu.Li.ea.2023` nhân trọng số $\min(\mathrm{SNR}_t, \gamma)$ cho sai số bình phương ảnh sạch (tương đương nhân trọng số $\min(1, \gamma e^{-\lambda})$ cho sai số nhiễu), ngăn không cho các bước ít nhiễu lấn át cập nhật gradient.

<!--en:189c8f12-->
**Tối ưu hóa hàm hợp lý.** Mô hình khuếch tán biến phân (VDM) :cite:`Kingma.Salimans.Poole.ea.2021` tối ưu hóa lịch nhiễu nhằm cực tiểu hóa phương sai của ước lượng ELBO; :citet:`Song.Durkan.Murray.ea.2021` suy ra lịch đánh trọng số hợp lý cho khớp hàm điểm thời gian liên tục; và :citet:`Zheng.Lu.Chen.ea.2023` cải thiện quy trình huấn luyện cũng như tính giá trị hàm hợp lý chính xác cho ODE dòng xác suất.

<!--en:6e0a285c-->
## Không gian tiềm ẩn, văn bản và video

<!--en:2b27eb53-->
**Điều kiện hóa theo văn bản.** Các mô hình sinh ảnh từ văn bản cỡ lớn điều kiện hóa trên bộ mã hóa văn bản đóng băng CLIP :cite:`radford2021learning` hoặc T5 :cite:`raffel2020exploring` thông qua chú ý chéo (:numref:`sec_diffusion-latent`) hoặc tự chú ý kết hợp ảnh–văn bản :cite:`Esser.Kulal.Blattmann.ea.2024`; :citet:`saharia2022photorealistic` chỉ ra rằng tăng quy mô bộ mã hóa văn bản cải thiện độ bám sát prompt mạnh hơn so với tăng quy mô mạng U-Net.

<!--en:e46427f5-->
**Căn chỉnh biểu diễn và bộ tự mã hóa.** REPA :cite:`Yu.Kwak.Jang.ea.2025` tăng tốc huấn luyện DiT tiềm ẩn bằng cách căn chỉnh các trạng thái ẩn trung gian với một bộ mã hóa thị giác tiền huấn luyện. Bộ tự mã hóa nén sâu (DC-AE) :cite:`Chen.Cai.Chen.ea.2025` đẩy tỷ lệ giảm mẫu không gian vượt quá $8\times$, trong khi các bộ tự mã hóa biểu diễn :cite:`Zheng.Ma.Tong.ea.2026` ghép một bộ mã hóa ngữ nghĩa đóng băng (chẳng hạn DINO) với một bộ giải mã học được.

<!--en:f2481849-->
**Sinh video.** Các mô hình khuếch tán video sử dụng bộ tự mã hóa không–thời gian 3D cùng cơ chế chú ý phân rã hoặc kết hợp trên cả không gian và thời gian :cite:`Ho.Salimans.Gritsenko.ea.2022,Blattmann.Dockhorn.Kulal.ea.2023,Polyak.Zohar.Brown.ea.2024`.

<!--en:0456db4f-->
## Sinh mẫu ít bước

<!--en:90de5be8-->
**Chưng cất lũy tiến và chưng cất dẫn hướng.** Chưng cất lũy tiến :cite:`Salimans.Ho.2022` lặp lại việc cắt đôi số bước của mạng thầy và đưa ra cách tham số hóa dự đoán $\mathbf{v}$ nhằm giữ ổn định số học ở vùng SNR thấp. :citet:`Meng.Rombach.Gao.ea.2023` chưng cất dẫn hướng không cần bộ phân loại vào một lượt gọi mạng duy nhất có nhận điều kiện là hệ số dẫn hướng $\gamma$.

<!--en:510cb2e1-->
**Mô hình nhất quán và ánh xạ dòng ở quy mô lớn.** Huấn luyện nhất quán cải tiến (iCT) :cite:`Song.Dhariwal.2024` loại bỏ mạng thầy trong thời gian rời rạc, còn sCM :cite:`Lu.Song.2025` ổn định hóa huấn luyện nhất quán thời gian liên tục ở quy mô ImageNet nhờ đường đi lượng giác và chuẩn hóa vector tiếp tuyến. MeanFlow cải tiến :cite:`Geng.Lu.Wu.ea.2026` hồi quy trực tiếp về vận tốc tức thời, và :citet:`Boffi.Albergo.VandenEijnden.2025` phân tích cơ chế tự chưng cất xuyên suốt ba đồng nhất thức ánh xạ dòng Euler, Lagrange và hợp thành.

<!--en:cc839eee-->
## Khuếch tán rời rạc

<!--en:ccc7c374-->
**Hạt nhân chuyển tiếp thay thế và che mặt nạ lại.** Khớp dòng rời rạc :cite:`Gat.Remez.Shaul.ea.2024` xây dựng bài toán sinh rời rạc thông qua các đường đi xác suất trên đơn hình. Các hạt nhân làm nhiễu phân phối đều cho phép sửa lại token ở bất kỳ bước nào, và :citet:`Sahoo.Deschenaux.Gokaslan.ea.2025` kết nối khuếch tán rời rạc đều với khuếch tán Gauss cắt ngưỡng. ReMDM :cite:`Wang.Schiff.Sahoo.ea.2025` đưa cơ chế che mặt nạ lại vào khuếch tán hấp thụ, còn :citet:`Kim.Shah.Kontonis.ea.2025` chứng minh tác động mạnh mẽ của thứ tự mở mặt nạ theo độ tự tin trên các bài toán suy luận như Sudoku.

<!--en:badadf1b-->
**Mô hình ngôn ngữ khuếch tán.** LLaDA :cite:`Nie.Zhu.You.ea.2025` huấn luyện từ đầu một mô hình ngôn ngữ khuếch tán che mặt nạ cỡ 8B, trong khi Dream :cite:`Ye.Xie.Zheng.ea.2025` khởi tạo từ điểm lưu tự hồi quy. Khuếch tán theo khối :cite:`Arriola.Gokaslan.Chiu.ea.2025` kết hợp sinh tự hồi quy giữa các khối với khuếch tán song song bên trong từng khối, còn Fast-dLLM :cite:`Wu.Zhang.Xue.ea.2026` bổ sung kỹ thuật tái sử dụng bộ nhớ đệm KV (:numref:`sec_kv-cache`). :citet:`Zheng.Chen.Mao.ea.2025` cảnh báo rằng phép lấy mẫu Gumbel-max độ chính xác 32-bit vô tình hạ thấp nhiệt độ lấy mẫu, làm chỉ số perplexity sinh báo cáo trông tốt hơn thực tế nhưng đánh đổi bằng sự sụt giảm entropy của mẫu.

<!--en:224e09cf-->
## Hậu huấn luyện và ứng dụng ngoài thị giác và văn bản

<!--en:6f051c20-->
**Học tăng cường và tối ưu hóa sở thích.** DDPO :cite:`Black.Janner.Du.ea.2024` và Flow-GRPO :cite:`Liu.Liu.Liang.ea.2025` áp dụng cập nhật gradient chính sách (:numref:`sec_rl_sequences`) lên các phép chuyển tiếp ngược ngẫu nhiên của mô hình khuếch tán và khớp dòng. Diffusion-DPO :cite:`Wallace.Dang.Rafailov.ea.2024` điều chỉnh phương pháp tối ưu hóa sở thích trực tiếp bằng cách thay hàm log-hợp lý bất khả tính của mô hình bằng cận ELBO khuếch tán.

<!--en:aafea46a-->
**Âm thanh, robot và protein.** DiffWave :cite:`Kong.Ping.Huang.ea.2021` áp dụng khuếch tán trực tiếp trên dạng sóng âm thanh thô. Chính sách khuếch tán :cite:`Chi.Feng.Du.ea.2023` mô hình hóa quỹ đạo hành động đa mode của robot có điều kiện theo quan sát thị giác, tránh được thất bại lấy trung bình qua các mode của hồi quy chính sách MSE trực tiếp. Các mô hình protein đa phương thức :cite:`Campbell.Yim.Barzilay.ea.2024` khuếch tán đồng thời tọa độ nguyên tử 3D liên tục và chuỗi axit amin rời rạc.

<!--en:f75d086a-->
[Thảo luận](https://d2l.discourse.group/t/36894)
