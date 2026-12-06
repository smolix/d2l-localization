# Decisions log: Tiếng Việt (vi)

Binding like a verified glossary entry (TRANSLATING.md §7). The lexicon below has one line per English term and sense, `- english / variant (sense) → term — note`; a work file shows only the lines whose English occurs in its unit. `l10n apply` appends a section per unit after the lexicon; each chapter's editorial pass folds them in with `bin/l10n fold vi <lines>` (DESIGN.md §5).

## Lexicon

<!-- l10n:lexicon -->
- accuracy / precision / recall → độ chính xác / precision / recall — floating-point precision = độ chính xác (kép)
- array → mảng
- artificial intelligence / machine learning / deep learning → trí tuệ nhân tạo / học máy / học sâu
- attention / self-attention / multi-head attention → chú ý / tự chú ý / chú ý đa đầu — 'Note that' = lưu ý rằng, never chú ý rằng
- backpropagation → lan truyền ngược
- banded matrix → ma trận dải (alt: ma trận băng)
- batch / minibatch / epoch → batch / minibatch / epoch (kept in Latin spelling per vi/style.md §4.1)
- batch normalization / layer normalization → chuẩn hóa theo batch / chuẩn hóa theo tầng
- bias (layer parameter b) vs. statistical bias vs. inductive bias → hệ số điều chỉnh vs. độ chệch (không chệch) vs. thiên kiến quy nạp
- built-in → tích hợp sẵn (alt: có sẵn)
- chapter / section / part / appendix → Chương / Mục / Phần / Phụ lục — never Phần for section
- class (classification, Python) vs. layer (network) → lớp vs. tầng — never lớp for a network layer
- code (program text) / encode / decode → mã (mã nguồn) / mã hóa / giải mã
- convolution / strided convolution / cross-correlation → tích chập / tích chập có sải bước / tương quan chéo
- dense layer / fully connected layer → tầng kết nối đầy đủ (alt: tầng dày đặc) — prefer tầng kết nối đầy đủ for layers; dày đặc for dense matrices/arrays
- dropout / pooling / padding / stride → dropout / gộp (gộp cực đại, gộp trung bình) / đệm / sải bước
- edge (image feature) vs. image border vs. graph edge → biên (phát hiện biên, bộ phát hiện biên) vs. viền (mép) vs. cạnh — never cạnh for image edges
- edge map / feature map → bản đồ biên / bản đồ đặc trưng
- eigenvalue / eigenvector / singular value decomposition → trị riêng / vector riêng / phân tích giá trị suy biến
- element / entry (of a matrix, vector, or tensor) → phần tử
- embedding / token / prompt → embedding / token / prompt (with Vietnamese head noun where needed: vector embedding, tách token)
- error (training/test/generalization) vs. numerical error → lỗi vs. sai số (sai số bình phương, sai số làm tròn)
- expectation / variance / standard deviation → kỳ vọng / phương sai / độ lệch chuẩn
- exploration / exploitation → khám phá / khai thác
- feature (ML) vs. software feature → đặc trưng vs. tính năng
- flatten / reshape → trải phẳng / đổi kích thước — never định hình lại
- framework (PyTorch, JAX) → framework
- generalization → khái quát hóa (lỗi khái quát, khoảng cách khái quát)
- gradient descent / stochastic gradient descent → hạ gradient / hạ gradient ngẫu nhiên
- hallucination → ảo giác
- Hessian / Jacobian → ma trận Hesse (alt: ma trận Hessian) / ma trận Jacobi
- image → ảnh (alt: hình ảnh)
- implement vs. install → lập trình vs. cài đặt
- in-context learning → học trong ngữ cảnh
- input / output → đầu vào / đầu ra
- kernel (convolution) / kernel size vs. kernel function → hạt nhân / kích thước hạt nhân vs. hàm hạt nhân
- learning rate → tốc độ học
- locality → tính cục bộ
- loss function / objective function / cost → hàm mất mát / hàm mục tiêu / chi phí
- maximum likelihood estimation → ước lượng hợp lý cực đại
- mixture of experts → hỗn hợp chuyên gia (alt: MoE)
- notebook (Jupyter) → notebook (never sổ tay)
- null space → không gian hạt nhân (alt: không gian nghiệm không, hạt nhân của ma trận)
- optimizer → bộ tối ưu (alt: thuật toán tối ưu)
- ordinary / stochastic differential equation → phương trình vi phân thường (ODE) / phương trình vi phân ngẫu nhiên (SDE)
- overfitting / underfitting → quá khớp / dưới khớp
- parameter / hyperparameter → tham số / siêu tham số
- patch (image region) → mảnh (ma trận mảnh; alt: mảnh ảnh) — never vùng con or bản vá
- pretraining / post-training / fine-tuning → tiền huấn luyện / hậu huấn luyện / tinh chỉnh
- proximal policy optimization / soft actor-critic → tối ưu chính sách gần kề (PPO) / actor-critic mềm
- receptive field → vùng tiếp nhận
- regularization / weight decay → điều chuẩn / suy giảm trọng số — never chính quy hóa
- return (RL) → lợi tức (alt: tổng phần thưởng tích lũy)
- scalar → số vô hướng (noun), vô hướng (adjective)
- stack (layers or tensors) → xếp chồng (alt: ngăn xếp for stack data structure)
- standard normal distribution → phân phối chuẩn tắc
- supervised / unsupervised / self-supervised / reinforcement learning → học có giám sát / học không giám sát / học tự giám sát / học tăng cường
- trade-off → sự đánh đổi (đánh đổi độ chệch – phương sai)
- translation invariance / equivariance → tính bất biến tịnh tiến / tính đẳng biến tịnh tiến — never dịch thuật
- type I error / type II error → sai lầm loại I / sai lầm loại II
- vertical / window → dọc / cửa sổ
<!-- l10n:lexicon-end -->
