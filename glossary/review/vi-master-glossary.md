# Dive into Deep Learning (2nd Edition) — Vietnamese Master Glossary (`vi`)

Source-traceable English → Vietnamese (`vi`) terminology reference and 2026-12-02 academic verification log for `d2l-neu` in `d2l-localization`.

## Summary of the 2026-12-02 Overhaul

- **Total concepts**: `1216` (`0` unresolved — all 25 previously `unresolved` concepts resolved).
- **Status breakdown**: `113` `verified_external`, `180` `verified_d2l`, `25` `invariant`, `898` `proposed`, `0` `unresolved`.
- **Unicode & Orthography**: `100%` NFC precomposed Unicode; `0` new-style open-syllable tone placements (strictly old-style *hóa*, *hòa*, *lũy*, *thủy*, *tùy*, *ủy*, *quý* and *y* spelling *kỳ*, *lý*, *kỹ*, *ký*, *tỷ*, *quy* per `vi/style.md` §2).
- **Entries updated or newly verified in this sweep**: `74` entries aligned with `vi/style.md` (§1–§15), `vi/decisions.md` (`58` seeded core entries), `vi/strings.yml`, and Vietnamese university curricula and reference texts from [NEU CADA Lab](https://cada.neu.edu.vn/resources/glossary), [NEU Faculty of IT](https://fit.neu.edu.vn/post/hoi-quy-logistic-phan-loai-nhi-phan-ham-sigmoid-va-thuc-hanh-python), [HUST FaMI MI3030](https://fami.hust.edu.vn/wp-content/uploads/2024_MI3030_Xacsuatthongke_%C4%90HCQ_Final.pdf), [HaUI Linear Algebra](https://lic.haui.edu.vn/media/Quang/Gi%C3%A1o%20tr%C3%ACnh%20%C4%91%E1%BA%A1i%20s%E1%BB%91%20tuy%E1%BA%BFn%20t%C3%ADnh.pdf) & [Optimization](https://lic.haui.edu.vn/media/%C4%90i%E1%BB%87n/Mai%20Loan_T%E1%BB%91i%20%C6%B0u%20ho%C3%A1%20trong%20%C4%91i%E1%BB%81u%20khi%E1%BB%83n%20v%C3%A0%20%C4%91i%E1%BB%81u%20khi%E1%BB%83n%20t%E1%BB%91i%20%C6%B0u.pdf), [VNU-HUS PDE Notes](http://mim.hus.vnu.edu.vn/sites/default/files/blogfile/BaiGiangPTDHR_F0.pdf), [PTIT CNN Monograph](https://gwdu.ptit.edu.vn/slink/file/67ac4c70aa4dd9a7ba184388/De%20an%20Nguyen%20Duy%20Hung.pdf), and Vũ Hữu Tiệp's [*Machine Learning cơ bản*](https://machinelearningcoban.com/2018/10/03/conv2d).

## 1. Core Disambiguations & 2026-12-02 Unifications

| English Term | Preferred (`vi`) | Disambiguated / Rejected Forms | Rationale & Attestation |
| :--- | :--- | :--- | :--- |
| `layer` vs. `class` | **tầng** vs. **lớp** | ✗ lớp for a network layer | Settled D2L-vi house distinction (`vi/style.md` §4.1, §10.1; [Vũ Hữu Tiệp Bài 37](https://machinelearningcoban.com/2018/10/03/conv2d)) |
| `bias` ($b$) vs. `statistical bias` vs. `inductive bias` | **hệ số điều chỉnh** vs. **độ chệch** (`không chệch`) vs. **thiên kiến quy nạp** | ✗ độ lệch, ✗ thiên vị for parameter $b$ | Clean three-way sense split (`vi/style.md` §10.1; [NEU CADA Lab](https://cada.neu.edu.vn/resources/glossary), [HUST MI3030](https://fami.hust.edu.vn/wp-content/uploads/2024_MI3030_Xacsuatthongke_%C4%90HCQ_Final.pdf)) |
| `regularization` vs. `normalization` vs. `standard normal` | **điều chuẩn** vs. **chuẩn hóa** vs. **phân phối chuẩn tắc** | ✗ chính quy hóa, ✗ chuẩn hoá (new-style tone) | Prevents `chuẩn` collisions and enforces old-style tone placement (`vi/style.md` §2, §10.1; [HUST MI3030](https://fami.hust.edu.vn/wp-content/uploads/2024_MI3030_Xacsuatthongke_%C4%90HCQ_Final.pdf)) |
| `edge` (image) vs. `border` vs. `edge` (graph) | **biên** (`bản đồ biên`) vs. **viền** vs. **cạnh** | ✗ cạnh for an image edge | Standard Vietnamese image-processing distinction (`vi/style.md` §10.1; [Vũ Hữu Tiệp Bài 37](https://machinelearningcoban.com/2018/10/03/conv2d)) |
| `Section` vs. `Part` | **Mục** vs. **Phần** | ✗ phần for a numbered section | Prevents collision with book Parts (`vi/style.md` §7, §8, `vi/strings.yml`) |
| `pretraining` / `post-training` / `fine-tuning` | **tiền huấn luyện** / **hậu huấn luyện** / **tinh chỉnh** | ✗ đào tạo | Symmetric Sino-Vietnamese temporal prefixes (`vi/style.md` §10.1, §15) |

## 2. Complete Changelog of Resolved, Reconciled & Verified Entries

| Concept ID | English | Previous (`vi`) | Updated Preferred (`vi`) | Status Transition |
| :--- | :--- | :--- | :--- | :--- |
| `rank` | rank | hạng | **hạng** | `proposed → verified_external` |
| `normal-distribution` | normal distribution | phân phối chuẩn | **phân phối chuẩn** | `proposed → verified_external` |
| `bernoulli-distribution` | Bernoulli distribution | phân phối Bernoulli | **phân phối Bernoulli** | `proposed → verified_external` |
| `poisson-distribution` | Poisson distribution | phân phối Poisson | **phân phối Poisson** | `proposed → verified_external` |
| `maximum-likelihood` | maximum likelihood | hợp lý cực đại | **hợp lý cực đại** | `proposed → verified_external` |
| `maximum-likelihood-estimation` | maximum likelihood estimation | ước lượng hợp lý cực đại | **ước lượng hợp lý cực đại** | `proposed → verified_external` |
| `softmax` | softmax | softmax | **softmax** | `proposed → invariant` |
| `sigmoid` | sigmoid | sigmoid | **sigmoid** | `proposed → invariant` |
| `generalization` | generalization | khái quát hóa | **khái quát hóa** | `proposed → verified_external` |
| `transformer` | transformer | Transformer | **Transformer** | `proposed → invariant` |
| `bert` | BERT | BERT | **BERT** | `proposed → invariant` |
| `jacobian` | Jacobian | ma trận Jacobi | **ma trận Jacobi** | `proposed → verified_external` |
| `adam` | Adam | Adam | **Adam** | `proposed → invariant` |
| `adagrad` | AdaGrad | AdaGrad | **AdaGrad** | `proposed → invariant` |
| `rmsprop` | RMSProp | RMSProp | **RMSProp** | `proposed → invariant` |
| `word2vec` | word2vec | word2vec | **word2vec** | `proposed → invariant` |
| `bleu` | BLEU | BLEU | **BLEU** | `proposed → invariant` |
| `ordinary-differential-equation` | ordinary differential equation | phương trình vi phân thường | **phương trình vi phân thường** | `proposed → verified_external` |
| `hypothesis-testing` | hypothesis testing | kiểm định giả thuyết | **kiểm định giả thuyết** | `proposed → verified_external` |
| `cumulative-distribution-function` | cumulative distribution function | hàm phân phối tích lũy | **hàm phân phối tích lũy** | `proposed → verified_external` |
| `strided-convolution` | strided convolution | tích chập có sải bước | **tích chập có sải bước** | `proposed → verified_external` |
| `mixture-of-experts` | mixture of experts | hỗn hợp chuyên gia (MoE) | **hỗn hợp chuyên gia** | `proposed → proposed` |
| `adamw` | AdamW | AdamW | **AdamW** | `proposed → invariant` |
| `shampoo` | Shampoo | Shampoo | **Shampoo** | `proposed → invariant` |
| `muon` | Muon | Muon | **Muon** | `proposed → invariant` |
| `covariance-matrix` | covariance matrix | ma trận hiệp phương sai | **ma trận hiệp phương sai** | `proposed → verified_external` |
| `gelu` | GELU | GELU | **GELU** | `proposed → invariant` |
| `proximal-policy-optimization` | proximal policy optimization | tối ưu chính sách gần kề (PPO) | **tối ưu chính sách gần kề** | `proposed → proposed` |
| `positive-definite-matrix` | positive definite matrix | ma trận xác định dương | **ma trận xác định dương** | `proposed → verified_external` |
| `symmetric-matrix` | symmetric matrix | ma trận đối xứng | **ma trận đối xứng** | `proposed → verified_external` |
| `orthogonal-matrix` | orthogonal matrix | ma trận trực giao | **ma trận trực giao** | `proposed → verified_external` |
| `vector-space` | vector space | không gian vector | **không gian vector** | `proposed → verified_external` |
| `subspace` | subspace | không gian con | **không gian con** | `proposed → verified_external` |
| `orthonormal-basis` | orthonormal basis | cơ sở trực chuẩn | **cơ sở trực chuẩn** | `proposed → verified_external` |
| `unbiased-estimator` | unbiased estimator | ước lượng không chệch | **ước lượng không chệch** | `proposed → verified_external` |
| `type-i-error` | type I error | sai lầm loại I | **sai lầm loại I** | `proposed → verified_external` |
| `type-ii-error` | type II error | sai lầm loại II | **sai lầm loại II** | `proposed → verified_external` |
| `adaln-zero` | adaLN-Zero | adaLN-Zero | **AdaLN-Zero** | `proposed → proposed` |
| `adaln-zero` | adaLN-Zero | AdaLN-Zero | **AdaLN-Zero** | `proposed → invariant` |
| `decision-boundary` | decision boundary | ranh giới quyết định | **ranh giới quyết định** | `proposed → verified_external` |
| `kernel-size` | kernel size | kích thước hạt nhân | **kích thước hạt nhân** | `proposed → verified_external` |
| `ddpm` | DDPM | DDPM | **DDPM** | `proposed → invariant` |
| `ddim` | DDIM | DDIM | **DDIM** | `proposed → invariant` |
| `hyperband` | Hyperband | Hyperband | **Hyperband** | `proposed → invariant` |
| `infonce` | InfoNCE | InfoNCE | **InfoNCE** | `proposed → invariant` |
| `rmsnorm` | RMSNorm | RMSNorm | **RMSNorm** | `proposed → invariant` |
| `alibi` | ALiBi | ALiBi | **ALiBi** | `proposed → invariant` |
| `reflow` | Reflow | Reflow | **Reflow** | `proposed → invariant` |
| `mamba` | Mamba | Mamba | **Mamba** | `proposed → invariant` |
| `input` | input | *(unresolved)* | **đầu vào** | `unresolved → verified_external` |
| `output` | output | *(unresolved)* | **đầu ra** | `unresolved → verified_external` |
| `parameter` | parameter | *(unresolved)* | **tham số** | `unresolved → verified_external` |
| `window` | window | *(unresolved)* | **cửa sổ** | `unresolved → verified_external` |
| `patch` | patch | *(unresolved)* | **mảnh** | `unresolved → proposed` |
| `edge` | edge | *(unresolved)* | **biên** | `unresolved → verified_external` |
| `stack` | stack | *(unresolved)* | **xếp chồng** | `unresolved → proposed` |
| `framework` | framework | *(unresolved)* | **framework** | `unresolved → proposed` |
| `program-code` | code | *(unresolved)* | **mã** | `unresolved → proposed` |
| `dense-layer` | dense layer | *(unresolved)* | **tầng kết nối đầy đủ** | `unresolved → verified_external` |
| `vertical` | vertical | *(unresolved)* | **dọc** | `unresolved → proposed` |
| `jupyter-notebook` | notebook | *(unresolved)* | **notebook** | `unresolved → proposed` |
| `image` | image | *(unresolved)* | **ảnh** | `unresolved → verified_external` |
| `locality` | locality | *(unresolved)* | **tính cục bộ** | `unresolved → verified_external` |
| `element` | entry | *(unresolved)* | **phần tử** | `unresolved → verified_external` |
| `edge-map` | edge map | *(unresolved)* | **bản đồ biên** | `unresolved → proposed` |
| `flatten` | flatten | *(unresolved)* | **trải phẳng** | `unresolved → verified_external` |
| `banded-matrix` | banded matrix | *(unresolved)* | **ma trận dải** | `unresolved → proposed` |
| `built-in` | built-in | *(unresolved)* | **tích hợp sẵn** | `unresolved → proposed` |
| `deep-learning` | deep learning | *(unresolved)* | **học sâu** | `unresolved → verified_external` |
| `machine-learning` | machine learning | *(unresolved)* | **học máy** | `unresolved → verified_external` |
| `array` | array | *(unresolved)* | **mảng** | `unresolved → verified_external` |
| `optimizer` | optimizer | *(unresolved)* | **bộ tối ưu** | `unresolved → proposed` |
| `post-training` | post-training | *(unresolved)* | **hậu huấn luyện** | `unresolved → proposed` |
| `standard-normal-distribution` | standard normal distribution | *(unresolved)* | **phân phối chuẩn tắc** | `unresolved → verified_external` |
