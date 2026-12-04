# Dive into Deep Learning (2nd Edition) — Arabic Master Glossary (`ar`)

Source-traceable English → Modern Standard Arabic (`ar`) terminology reference and 2026-12-02 academic verification log for `d2l-neu` in `d2l-localization`.

## Summary of the 2026-12-02 Overhaul

- **Total concepts**: `1216` (`0` unresolved — all 13 previously `unresolved` concepts resolved).
- **Status breakdown**: `205` `verified_external`, `1` `verified_d2l`, `19` `invariant`, `991` `proposed`, `0` `unresolved`.
- **Entries updated or newly verified in this sweep**: `81` entries aligned with `ar/style.md` (§1–§16), `ar/decisions.md` (`4,137` folded lexicon entries), all `234` translated chapters in `ar/book/`, and Arabic university curricula and standards glossaries from [SDAIA & King Salman Global Academy for Arabic Language](https://sdaia.gov.sa/ar/MediaCenter/KnowledgeCenter/ResearchLibrary/SDAIAPublications15.pdf), [King Saud University Stat 100](https://faculty.ksu.edu.sa/sites/default/files/lectures_of_100_stat.pdf), [KSU Linear Algebra](https://faculty.ksu.edu.sa/sites/default/files/chapter4_5.pdf), [KSU Nonlinear Optimization](https://faculty.ksu.edu.sa/sites/default/files/9%20%20%20%20Non-Linear%20Programming_1.pdf), [KSU Multivariable Calculus](https://faculty.ksu.edu.sa/sites/default/files/201%20%D8%B1%D9%8A%D8%B6.pdf), [University of Jordan Mathematics B.Sc.](https://science.ju.edu.jo/Lists/OurPrograms/Attachments/2/Mathematics%20-%20Bsc.pdf), [Syrian Virtual University Deep Learning](https://lms.svuonline.org/pluginfile.php/586104/mod_resource/content/1/Deep%20Learning_CH1.pdf) & [Digital Image Processing](https://lms.svuonline.org/pluginfile.php/481680/mod_folder/content/0/Digital%20Image%20Processing_CH5.pdf?forcedownload=1), [University of Al-Qadisiyah ML/DL Glossary](https://linguist.page/books/%D9%85%D8%B9%D8%AC%D9%85%20%D9%85%D8%B5%D8%B7%D9%84%D8%AD%D8%A7%D8%AA%20%D8%A7%D9%84%D8%AA%D8%B9%D9%84%D9%85%20%D8%A7%D9%84%D8%A2%D9%84%D9%8A%20%D9%88%D8%A7%D9%84%D8%AA%D8%B9%D9%84%D9%85%20%D8%A7%D9%84%D8%B9%D9%85%D9%8A%D9%82%20%D9%88%D8%B9%D9%84%D9%85%20%D8%A7%D9%84%D8%A8%D9%8A%D8%A7%D9%86%D8%A7%D8%AA.pdf), and [Birzeit University Arabic Ontology](https://ontology.birzeit.edu/term/variance-covariance+matrix).

## 1. Core Disambiguations & 2026-12-02 Unifications

| English Term | Preferred (`ar`) | Disambiguated / Rejected Forms | Rationale & Attestation |
| :--- | :--- | :--- | :--- |
| `parameter` vs. `coefficient` | **معلَمة** (`معلَمات`) vs. **معامل** (`معاملات`) | ✗ معلّمة (means 'teacher'), ✗ معامل for parameter | Disambiguating fatha on معلَمة (`ar/style.md` §2 & §10.1); verified across all 234 chapters |
| `variance` vs. `covariance` | **تباين** vs. **تغاير** | `مصفوفة التغاير` (`مصفوفة التباين والتغاير`) | Attested in [KSU Stat 100](https://faculty.ksu.edu.sa/sites/default/files/lectures_of_100_stat.pdf) and [Birzeit Arabic Ontology](https://ontology.birzeit.edu/term/variance-covariance+matrix) |
| `mode collapse` / `mode dropping` | **انهيار المناويل** / **إغفال المناويل** | ✗ انهيار الأنماط / ✗ إغفال الأنماط | `منوال` (`مناويل`) is the statistical mode of a distribution; `نمط` (`أنماط`) is a regime or failure mode (`ar/style.md` §15.10) |
| `stationary distribution` / `sufficient statistic` | **توزيع مستقر** / **إحصاءة كافية** | `توزيع ساكن` / `إحصاء كاف` (secondary) | Unified with `ar/decisions.md` and MCMC / mathematical statistics chapters |
| `offline reinforcement learning` | **تعلم معزز دون اتصال** | `تعلم معزز غير متصل` (secondary) | Unified with `دون اتصال` across all RL chapters and `ar/decisions.md` |
| `aleatoric` vs. `epistemic uncertainty` | **عدم يقين صدفي** vs. **عدم يقين معرفي** | `عدم يقين عشوائي` (secondary) | Keeps `صدفي` (aleatoric) distinct from generic `عشوائي` (random) |
| `Fréchet Inception Distance` / `QK` & `OV circuit` | **مسافة Fréchet Inception** / **دائرة QK** & **دائرة OV** | ✗ مسافة فريشيه إنسبشن | Retains proper metric/circuit names in Latin script after an Arabic class noun (`ar/style.md` §15.6) |
| `1D` / `2D` (adjectival) & `component` | **أحادي / ثنائي الأبعاد** & **المكون** | ✗ أحادي البعد, ✗ المكوّن, ✗ كلًّا, ✗ أيًّا | Enforced across `ar/book/` per `ar/style.md` §2, §15.9, and §15.10 |

## 2. Complete Changelog of Resolved, Reconciled & Verified Entries

| Concept ID | English | Previous (`ar`) | Updated Preferred (`ar`) | Status Transition |
| :--- | :--- | :--- | :--- | :--- |
| `eigenvalue` | eigenvalue | قيمة ذاتية | **قيمة ذاتية** | `proposed → verified_external` |
| `eigenvector` | eigenvector | متجه ذاتي | **متجه ذاتي** | `proposed → verified_external` |
| `gaussian-distribution` | Gaussian distribution | توزيع غاوسي | **توزيع غاوسي** | `proposed → verified_external` |
| `normal-distribution` | normal distribution | توزيع طبيعي | **توزيع طبيعي** | `proposed → verified_external` |
| `bernoulli-distribution` | Bernoulli distribution | توزيع برنولي | **توزيع برنولي** | `proposed → verified_external` |
| `maximum-likelihood` | maximum likelihood | إمكان أعظم | **إمكان أعظم** | `proposed → verified_external` |
| `maximum-likelihood-estimation` | maximum likelihood estimation | تقدير الإمكان الأعظم | **تقدير الإمكان الأعظم** | `proposed → verified_external` |
| `decoder` | decoder | مفكك التشفير | **مفكك التشفير** | `proposed → verified_external` |
| `bert` | BERT | BERT | **BERT** | `proposed → invariant` |
| `convex-function` | convex function | دالة محدبة | **دالة محدبة** | `proposed → verified_external` |
| `convex-optimization` | convex optimization | تحسين محدب | **تحسين محدب** | `proposed → verified_external` |
| `jacobian` | Jacobian | مصفوفة يعقوبية | **مصفوفة يعقوبية** | `proposed → verified_external` |
| `adam` | Adam | Adam | **Adam** | `proposed → invariant` |
| `adagrad` | AdaGrad | AdaGrad | **AdaGrad** | `proposed → invariant` |
| `rmsprop` | RMSProp | RMSProp | **RMSProp** | `proposed → invariant` |
| `lagrange-multiplier` | Lagrange multiplier | مضاعف لاغرانج | **مضاعف لاغرانج** | `proposed → verified_external` |
| `word2vec` | word2vec | word2vec | **word2vec** | `proposed → invariant` |
| `bleu` | BLEU | درجة BLEU | **درجة BLEU** | `proposed → invariant` |
| `stationary-distribution` | stationary distribution | توزيع ساكن | **توزيع مستقر** | `proposed → proposed` |
| `confidence-interval` | confidence interval | فترة ثقة | **فترة ثقة** | `proposed → verified_external` |
| `hypothesis-testing` | hypothesis testing | اختبار الفرضيات | **اختبار الفرضيات** | `proposed → verified_external` |
| `law-of-large-numbers` | law of large numbers | قانون الأعداد الكبيرة | **قانون الأعداد الكبيرة** | `proposed → verified_external` |
| `exponential-distribution` | exponential distribution | توزيع أسي | **توزيع أسي** | `proposed → verified_external` |
| `uniform-distribution` | uniform distribution | توزيع منتظم | **توزيع منتظم** | `proposed → verified_external` |
| `sufficient-statistic` | sufficient statistic | إحصاء كاف | **إحصاءة كافية** | `proposed → proposed` |
| `null-hypothesis` | null hypothesis | فرضية العدم | **فرضية العدم** | `proposed → verified_external` |
| `convex-set` | convex set | مجموعة محدبة | **مجموعة محدبة** | `proposed → verified_external` |
| `adamw` | AdamW | AdamW | **AdamW** | `proposed → invariant` |
| `shampoo` | Shampoo | Shampoo | **Shampoo** | `proposed → invariant` |
| `muon` | Muon | Muon | **Muon** | `proposed → invariant` |
| `linear-independence` | linear independence | استقلال خطي | **استقلال خطي** | `proposed → verified_external` |
| `taylor-expansion` | Taylor expansion | مفكوك تايلور | **مفكوك تايلور** | `proposed → verified_external` |
| `mode-collapse` | mode collapse | انهيار الأنماط | **انهيار المناويل** | `proposed → proposed` |
| `gelu` | GELU | GELU | **GELU** | `proposed → invariant` |
| `offline-reinforcement-learning` | offline reinforcement learning | تعلم معزز غير متصل | **تعلم معزز دون اتصال** | `proposed → proposed` |
| `positive-definite-matrix` | positive definite matrix | مصفوفة موجبة التعريف | **مصفوفة موجبة التعريف** | `proposed → verified_external` |
| `symmetric-matrix` | symmetric matrix | مصفوفة متناظرة | **مصفوفة متناظرة** | `proposed → verified_external` |
| `orthogonal-matrix` | orthogonal matrix | مصفوفة متعامدة | **مصفوفة متعامدة** | `proposed → verified_external` |
| `vector-space` | vector space | فضاء متجهي | **فضاء متجهي** | `proposed → verified_external` |
| `subspace` | subspace | فضاء جزئي | **فضاء جزئي** | `proposed → verified_external` |
| `quadratic-form` | quadratic form | شكل تربيعي | **شكل تربيعي** | `proposed → verified_external` |
| `least-squares` | least squares | مربعات صغرى | **مربعات صغرى** | `proposed → verified_external` |
| `orthonormal-basis` | orthonormal basis | أساس متعامد معياري | **أساس متعامد معياري** | `proposed → verified_external` |
| `directional-derivative` | directional derivative | مشتق اتجاهي | **مشتق اتجاهي** | `proposed → verified_external` |
| `indefinite-integral` | indefinite integral | تكامل غير محدد | **تكامل غير محدد** | `proposed → verified_external` |
| `definite-integral` | definite integral | تكامل محدد | **تكامل محدد** | `proposed → verified_external` |
| `integration-by-parts` | integration by parts | تكامل بالتجزئة | **تكامل بالتجزئة** | `proposed → verified_external` |
| `maximum-likelihood-estimator` | maximum likelihood estimator | مقدر الإمكان الأعظم | **مقدر الإمكان الأعظم** | `proposed → verified_external` |
| `adaptive-layer-norm` | adaptive layer norm | تطبيع طبقة تكيفي | **تطبيع الطبقات التكيفي** | `proposed → proposed` |
| `adaln-zero` | adaLN-Zero | adaLN-Zero | **adaLN-Zero** | `proposed → invariant` |
| `autoregressive-decoding` | autoregressive decoding | فك تشفير انحدار ذاتي | **فك تشفير ذاتي الانحدار** | `proposed → proposed` |
| `aleatoric-uncertainty` | aleatoric uncertainty | عدم يقين عشوائي | **عدم يقين صدفي** | `proposed → proposed` |
| `score-network` | score network | شبكة الدرجة | **شبكة دالة الدرجة** | `proposed → proposed` |
| `ddpm` | DDPM | DDPM | **DDPM** | `proposed → invariant` |
| `ddim` | DDIM | DDIM | **DDIM** | `proposed → invariant` |
| `mode-dropping` | mode dropping | إغفال الأنماط | **إغفال المناويل** | `proposed → proposed` |
| `frechet-inception-distance` | Fréchet Inception Distance | مسافة فريشيه إنسبشن | **مسافة Fréchet Inception** | `proposed → proposed` |
| `strict-convexity` | strict convexity | تحدب صارم | **تحدب تام** | `proposed → proposed` |
| `identifiability` | identifiability | قابلية التعرف | **قابلية التحديد** | `proposed → proposed` |
| `fidelity` | fidelity | دقة المحاكاة | **أمانة** | `proposed → proposed` |
| `hyperband` | Hyperband | Hyperband | **Hyperband** | `proposed → invariant` |
| `infonce` | InfoNCE | InfoNCE | **InfoNCE** | `proposed → invariant` |
| `qk-circuit` | QK circuit | دائرة الاستعلام والمفتاح | **دائرة QK** | `proposed → proposed` |
| `ov-circuit` | OV circuit | دائرة المخرج والقيمة | **دائرة OV** | `proposed → proposed` |
| `rmsnorm` | RMSNorm | RMSNorm | **RMSNorm** | `proposed → invariant` |
| `alibi` | ALiBi | ALiBi | **ALiBi** | `proposed → invariant` |
| `reflow` | Reflow | إعادة التدفق | **إعادة التدفق** | `proposed → invariant` |
| `mamba` | Mamba | Mamba | **Mamba** | `proposed → invariant` |
| `image` | image | *(unresolved)* | **صورة** | `unresolved → verified_external` |
| `locality` | locality | *(unresolved)* | **محلية** | `unresolved → proposed` |
| `element` | entry | *(unresolved)* | **عنصر** | `unresolved → verified_external` |
| `edge-map` | edge map | *(unresolved)* | **خريطة الحواف** | `unresolved → verified_external` |
| `flatten` | flatten | *(unresolved)* | **تسطيح** | `unresolved → proposed` |
| `banded-matrix` | banded matrix | *(unresolved)* | **مصفوفة شريطية** | `unresolved → verified_external` |
| `built-in` | built-in | *(unresolved)* | **مدمج** | `unresolved → proposed` |
| `deep-learning` | deep learning | *(unresolved)* | **تعلم عميق** | `unresolved → verified_external` |
| `machine-learning` | machine learning | *(unresolved)* | **تعلم الآلة** | `unresolved → verified_external` |
| `array` | array | *(unresolved)* | **مصفوفة** | `unresolved → verified_external` |
| `optimizer` | optimizer | *(unresolved)* | **محسن** | `unresolved → verified_external` |
| `post-training` | post-training | *(unresolved)* | **تدريب لاحق** | `unresolved → proposed` |
| `standard-normal-distribution` | standard normal distribution | *(unresolved)* | **توزيع طبيعي معياري** | `unresolved → verified_external` |
