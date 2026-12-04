# Dive into Deep Learning (2nd Edition) — Turkish Master Glossary (`tr`)

Source-traceable English → Turkish (`tr`) terminology reference and 2026-12-02 academic verification log for `d2l-neu` in `d2l-localization`.

## Summary of the 2026-12-02 Overhaul

- **Total concepts**: `1216` (`0` unresolved — all 25 previously `unresolved` concepts resolved).
- **Status breakdown**: `148` `verified_external`, `126` `verified_d2l`, `21` `invariant`, `921` `proposed`, `0` `unresolved`.
- **Entries updated or newly verified in this sweep**: `97` entries aligned with `tr/style.md` (§1–§14), `tr/decisions.md` (`51` seeded core entries), `tr/strings.yml`, and Turkish university curricula and lecture notes from [İTÜ YZV 303](https://obs.itu.edu.tr/public/DersKatalog/DersKatalogBilgiBransDersKodu?bransKodu=YZV&dersNo=303) & [YZV 415](https://obs.itu.edu.tr/public/DersKatalog/DersKatalogBilgiBransDersKodu?bransKodu=YZV&dersNo=415), [İTÜ HM504 Sayısal Yöntemler](https://web.itu.edu.tr/yukselen/HM504/01-%20Lineer%20Denklem%20Tak%FDmlar%FDn%FDn%20%E7%F6z%FCm%FC.pdf), [Hacettepe VBM683](https://web.cs.hacettepe.edu.tr/~ozdemir/teaching/VBM683/), [ODTÜ IAM Ders Notları](https://iam.metu.edu.tr/sites/iam.metu.edu.tr/files/iamData/LectureNotes/kriptolojiye_giris_ders_notlari.pdf), [Ankara Üniversitesi Olasılık ve İstatistik](https://acikders.ankara.edu.tr/mod/resource/view.php?id=47595), and published `tr.d2l.ai` chapters ([Doğrusal Cebir](https://tr.d2l.ai/chapter_preliminaries/linear-algebra.html), [Dolgu ve Adım Aralığı](https://tr.d2l.ai/chapter_convolutional-neural-networks/padding-and-strides.html), [Optimizasyon](https://tr.d2l.ai/chapter_optimization/optimization-intro.html)).

## 1. Core Disambiguations & 2026-12-02 Unifications

| English Term | Preferred (`tr`) | Disambiguated / Rejected Forms | Rationale & Attestation |
| :--- | :--- | :--- | :--- |
| `bias` (layer) vs. `statistical bias` | **ek girdi** vs. **yanlılık** (`yansız`) | ✗ sapma, ✗ yanlılık for parameter $b$ | Settled Alpaydın / `tr.d2l.ai` distinction (`tr/style.md` §9.1) |
| `batch` vs. `stack` (layers) | **yığın** (`mini yığın`) vs. **üst üste dizmek** | ✗ grup / toplu for batch, ✗ yığın for layer stack | Prevents batch/stack collision (`tr/style.md` §4.1, §9.1; [Hacettepe VBM683](https://web.cs.hacettepe.edu.tr/~ozdemir/teaching/VBM683/)) |
| `entry` (matrix) vs. `input` / `output` | **eleman** vs. **girdi** / **çıktı** | ✗ giriş / çıkış, ✗ girdi for matrix entry | `tr/style.md` §4.1 & [tr.d2l.ai Doğrusal Cebir](https://tr.d2l.ai/chapter_preliminaries/linear-algebra.html) |
| `Transformer` & `type I / II error` | **Transformer** & **birinci / ikinci tür hata** | ✗ dönüştürücü, ✗ line-initial `1. tür hata` | Capitalised proper name + apostrophe; spelled-out ordinals prevent Markdown list misparsing (`tr/style.md` §2, §13) |
| `translation invariance` & `framework` | **öteleme değişmezliği** & **çerçeve** | ✗ çeviri değişmezliği, ✗ kütüphane (= library) | Fixes MT sense error (`tr/style.md` §4.1, §9.1) |

## 2. Complete Changelog of Resolved, Reconciled & Verified Entries

| Concept ID | English | Previous (`tr`) | Updated Preferred (`tr`) | Status Transition |
| :--- | :--- | :--- | :--- | :--- |
| `loss-function` | loss function | kayıp fonksiyonu | **kayıp fonksiyonu** | `verified_d2l → verified_external` |
| `gradient-descent` | gradient descent | gradyan inişi | **gradyan inişi** | `verified_d2l → verified_external` |
| `stochastic-gradient-descent` | stochastic gradient descent | stokastik gradyan inişi | **stokastik gradyan inişi** | `proposed → verified_external` |
| `learning-rate` | learning rate | öğrenme oranı | **öğrenme oranı** | `verified_d2l → verified_external` |
| `linear-transformation` | linear transformation | doğrusal dönüşüm | **doğrusal dönüşüm** | `proposed → verified_external` |
| `determinant` | determinant | determinant | **determinant** | `proposed → verified_external` |
| `probability-density` | probability density | olasılık yoğunluğu | **olasılık yoğunluğu** | `proposed → verified_external` |
| `normal-distribution` | normal distribution | normal dağılım | **normal dağılım** | `proposed → verified_external` |
| `bernoulli-distribution` | Bernoulli distribution | Bernoulli dağılımı | **Bernoulli dağılımı** | `proposed → verified_external` |
| `poisson-distribution` | Poisson distribution | Poisson dağılımı | **Poisson dağılımı** | `proposed → verified_external` |
| `maximum-likelihood-estimation` | maximum likelihood estimation | maksimum olabilirlik tahmini | **maksimum olabilirlik tahmini** | `proposed → verified_external` |
| `softmax` | softmax | softmax | **softmax** | `proposed → invariant` |
| `multilayer-perceptron` | multilayer perceptron | çok katmanlı algılayıcı | **çok katmanlı algılayıcı** | `proposed → verified_external` |
| `overfitting` | overfitting | aşırı öğrenme | **aşırı öğrenme** | `verified_d2l → verified_external` |
| `regularization` | regularization | düzenlileştirme | **düzenlileştirme** | `verified_d2l → verified_external` |
| `batch-normalization` | batch normalization | yığın normalleştirme | **yığın normalleştirme** | `proposed → verified_external` |
| `convolutional-neural-network` | convolutional neural network | evrişimli sinir ağı | **evrişimli sinir ağı** | `proposed → verified_external` |
| `fine-tuning` | fine-tuning | ince ayar | **ince ayar** | `verified_d2l → verified_external` |
| `pretraining` | pretraining | ön eğitim | **ön eğitim** | `verified_d2l → verified_external` |
| `recurrent-neural-network` | recurrent neural network | yinelemeli sinir ağı | **yinelemeli sinir ağı** | `verified_d2l → verified_external` |
| `embedding` | embedding | gömme | **gömme** | `proposed → verified_external` |
| `self-attention` | self-attention | özdikkat | **özdikkat** | `verified_d2l → verified_external` |
| `transformer` | transformer | transformer | **Transformer** | `verified_external → verified_external` |
| `transformer` | transformer | Transformer | **Transformer** | `verified_external → invariant` |
| `bert` | BERT | BERT | **BERT** | `proposed → invariant` |
| `autoencoder` | autoencoder | otokodlayıcı | **otokodlayıcı** | `proposed → verified_external` |
| `reinforcement-learning` | reinforcement learning | pekiştirmeli öğrenme | **pekiştirmeli öğrenme** | `verified_d2l → verified_external` |
| `convex-function` | convex function | dışbükey fonksiyon | **dışbükey fonksiyon** | `proposed → verified_external` |
| `saddle-point` | saddle point | eyer noktası | **eyer noktası** | `proposed → verified_external` |
| `adam` | Adam | Adam | **Adam** | `proposed → invariant` |
| `adagrad` | AdaGrad | AdaGrad | **AdaGrad** | `proposed → invariant` |
| `rmsprop` | RMSProp | RMSProp | **RMSProp** | `proposed → invariant` |
| `word2vec` | word2vec | word2vec | **word2vec** | `proposed → invariant` |
| `bleu` | BLEU | BLEU | **BLEU** | `proposed → invariant` |
| `confidence-interval` | confidence interval | güven aralığı | **güven aralığı** | `verified_d2l → verified_external` |
| `hypothesis-testing` | hypothesis testing | hipotez testi | **hipotez testi** | `proposed → verified_external` |
| `law-of-large-numbers` | law of large numbers | büyük sayılar yasası | **büyük sayılar yasası** | `proposed → verified_external` |
| `exponential-distribution` | exponential distribution | üstel dağılım | **üstel dağılım** | `proposed → verified_external` |
| `uniform-distribution` | uniform distribution | tekdüze dağılım | **tekdüze dağılım** | `proposed → verified_external` |
| `null-hypothesis` | null hypothesis | sıfır hipotezi | **sıfır hipotezi** | `verified_d2l → verified_external` |
| `self-supervised-learning` | self-supervised learning | öz gözetimli öğrenme | **özgözetimli öğrenme** | `verified_d2l → verified_d2l` |
| `prompt` | prompt | istem | **istem** | `proposed → verified_external` |
| `adamw` | AdamW | AdamW | **AdamW** | `proposed → invariant` |
| `shampoo` | Shampoo | Shampoo | **Shampoo** | `proposed → invariant` |
| `muon` | Muon | Muon | **Muon** | `proposed → invariant` |
| `null-space` | null space | sıfır uzayı | **sıfır uzayı** | `proposed → verified_external` |
| `linear-independence` | linear independence | doğrusal bağımsızlık | **doğrusal bağımsızlık** | `proposed → verified_external` |
| `covariance-matrix` | covariance matrix | kovaryans matrisi | **kovaryans matrisi** | `proposed → verified_external` |
| `gelu` | GELU | GELU | **GELU** | `proposed → invariant` |
| `positive-definite-matrix` | positive definite matrix | pozitif tanımlı matris | **pozitif tanımlı matris** | `proposed → verified_external` |
| `symmetric-matrix` | symmetric matrix | simetrik matris | **simetrik matris** | `proposed → verified_external` |
| `orthogonal-matrix` | orthogonal matrix | ortogonal matris | **ortogonal matris** | `proposed → verified_external` |
| `vector-space` | vector space | vektör uzayı | **vektör uzayı** | `proposed → verified_external` |
| `subspace` | subspace | alt uzay | **alt uzay** | `proposed → verified_external` |
| `least-squares` | least squares | en küçük kareler | **en küçük kareler** | `proposed → verified_external` |
| `singular-matrix` | singular matrix | tekil matris | **tekil matris** | `proposed → verified_external` |
| `invertible-matrix` | invertible matrix | tersinir matris | **tersinir matris** | `proposed → verified_external` |
| `unbiased-estimator` | unbiased estimator | yansız tahmin edici | **yansız tahmin edici** | `proposed → verified_external` |
| `type-i-error` | type I error | 1. tür hata | **birinci tür hata** | `verified_d2l → verified_d2l` |
| `type-i-error` | type I error | birinci tür hata | **birinci tür hata** | `verified_d2l → verified_external` |
| `type-ii-error` | type II error | 2. tür hata | **ikinci tür hata** | `verified_d2l → verified_d2l` |
| `type-ii-error` | type II error | ikinci tür hata | **ikinci tür hata** | `verified_d2l → verified_external` |
| `adaln-zero` | adaLN-Zero | AdaLN-Zero | **AdaLN-Zero** | `proposed → invariant` |
| `ddpm` | DDPM | DDPM | **DDPM** | `proposed → invariant` |
| `ddim` | DDIM | DDIM | **DDIM** | `proposed → invariant` |
| `cholesky-decomposition` | Cholesky decomposition | Cholesky ayrışımı | **Cholesky ayrışımı** | `proposed → verified_external` |
| `hyperband` | Hyperband | Hyperband | **Hyperband** | `proposed → invariant` |
| `infonce` | InfoNCE | InfoNCE | **InfoNCE** | `proposed → invariant` |
| `rmsnorm` | RMSNorm | RMSNorm | **RMSNorm** | `proposed → invariant` |
| `alibi` | ALiBi | ALiBi | **ALiBi** | `proposed → invariant` |
| `reflow` | Reflow | Reflow | **Reflow** | `proposed → invariant` |
| `mamba` | Mamba | Mamba | **Mamba** | `proposed → invariant` |
| `input` | input | *(unresolved)* | **girdi** | `unresolved → verified_external` |
| `output` | output | *(unresolved)* | **çıktı** | `unresolved → verified_external` |
| `parameter` | parameter | *(unresolved)* | **parametre** | `unresolved → verified_external` |
| `window` | window | *(unresolved)* | **pencere** | `unresolved → proposed` |
| `patch` | patch | *(unresolved)* | **yama** | `unresolved → proposed` |
| `edge` | edge | *(unresolved)* | **kenar** | `unresolved → proposed` |
| `stack` | stack | *(unresolved)* | **üst üste dizmek** | `unresolved → proposed` |
| `framework` | framework | *(unresolved)* | **çerçeve** | `unresolved → verified_external` |
| `program-code` | code | *(unresolved)* | **kod** | `unresolved → proposed` |
| `dense-layer` | dense layer | *(unresolved)* | **yoğun katman** | `unresolved → verified_external` |
| `vertical` | vertical | *(unresolved)* | **dikey** | `unresolved → proposed` |
| `jupyter-notebook` | notebook | *(unresolved)* | **not defteri** | `unresolved → proposed` |
| `image` | image | *(unresolved)* | **görüntü** | `unresolved → verified_external` |
| `locality` | locality | *(unresolved)* | **yerellik** | `unresolved → proposed` |
| `element` | entry | *(unresolved)* | **eleman** | `unresolved → verified_external` |
| `edge-map` | edge map | *(unresolved)* | **kenar haritası** | `unresolved → proposed` |
| `flatten` | flatten | *(unresolved)* | **düzleştirmek** | `unresolved → proposed` |
| `banded-matrix` | banded matrix | *(unresolved)* | **bant matrisi** | `unresolved → verified_external` |
| `built-in` | built-in | *(unresolved)* | **yerleşik** | `unresolved → proposed` |
| `deep-learning` | deep learning | *(unresolved)* | **derin öğrenme** | `unresolved → verified_external` |
| `machine-learning` | machine learning | *(unresolved)* | **makine öğrenmesi** | `unresolved → verified_external` |
| `array` | array | *(unresolved)* | **dizi** | `unresolved → proposed` |
| `optimizer` | optimizer | *(unresolved)* | **optimize edici** | `unresolved → verified_external` |
| `post-training` | post-training | *(unresolved)* | **eğitim sonrası** | `unresolved → verified_external` |
| `standard-normal-distribution` | standard normal distribution | *(unresolved)* | **standart normal dağılım** | `unresolved → verified_external` |
