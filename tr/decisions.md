# Decisions log: Türkçe (tr)

Binding like a verified glossary entry (TRANSLATING.md §7). The lexicon below has one line per English term and sense, `- english / variant (sense) → term — note`; a work file shows only the lines whose English occurs in its unit. `l10n apply` appends a section per unit after the lexicon; each chapter's editorial pass folds them in with `bin/l10n fold tr <lines>` (DESIGN.md §5).

## Lexicon

<!-- l10n:lexicon -->
- 2D / 3D / 4D → iki boyutlu … in prose; 2B, 3B, 4B in headings and slides
- accuracy / precision / recall → doğruluk / kesinlik / duyarlılık — float precision = hassasiyet
- array / sequence → dizi
- artificial intelligence / machine learning / deep learning → yapay zekâ / makine öğrenmesi / derin öğrenme
- banded matrix → bant matrisi
- batch / minibatch → yığın / mini yığın
- bias (layer parameter) vs. statistical bias → ek girdi vs. yanlılık (unbiased = yansız)
- built-in → yerleşik
- chapter / section vs. RL episode → bölüm (alt bölüm) vs. epizot
- code (program text) → kod; encode / decode → kodlamak / kodunu çözmek
- convolution / convolutional neural network → evrişim / evrişimli sinir ağı
- dataset → veri kümesi — never veri seti
- dense layer / fully connected layer → yoğun katman / tam bağlı katman
- derive (a formula) → türetmek (türetim)
- dropout / pooling / padding / stride → seyreltme / ortaklama / dolgu / adım aralığı
- edge (image feature) vs. border/boundary → kenar vs. sınır
- edge detection / edge detector → kenar algılama / kenar algılayıcı — never kenar tespiti
- edge map → kenar haritası
- embedding / token / prompt → gömme / belirteç / istem
- entry / element (of a matrix, vector, or tensor) → eleman — never girdi (= input)
- equation / section / figure / table reference → :eqref: ile verilen ifade; :numref: içinde — never :eqref: eşitliği/denklemi or :numref:'de
- example / generated sample vs. statistical sample → örnek vs. örneklem
- expectation / mean → beklenti / ortalama
- feature → öznitelik — library feature = özellik
- flatten / reshape → düzleştirmek / yeniden şekillendirmek
- framework (PyTorch, JAX) → çerçeve, derin öğrenme çerçevesi — library = kütüphane
- hidden vs. latent → gizli (gizli katman) vs. gizil (gizil değişken)
- image (2D pixel array) → görüntü — never imge or resim
- implement / implementation → gerçekleştirmek / gerçekleştirim — never gerçeklemek; from scratch = sıfırdan
- initialization → ilkleme; verb → ilklemek
- input / output → girdi / çıktı — never giriş / çıkış
- kernel (convolution, kernel methods) vs. linear-map null space → çekirdek vs. sıfır uzayı
- Langevin dynamics → Langevin dinamiği
- locality → yerellik
- nonlinearity → doğrusal olmama (property); doğrusal olmayan dönüşüm (layer)
- normalization / regularization / standardization → normalleştirme / düzenlileştirme / standartlaştırma
- notebook (Jupyter) → not defteri
- optimizer → optimize edici
- overfitting / underfitting → aşırı öğrenme / eksik öğrenme
- parameter / hyperparameter → parametre / hiperparametre
- patch (image region) → yama
- post-training → eğitim sonrası
- pretraining / fine-tuning → ön eğitim (önceden eğitmek) / ince ayar (ince ayar yapmak)
- rank / trace / norm → kerte / iz / norm
- return (RL) vs. function return → getiri vs. dönüş değeri, döndürmek
- self-supervised learning → özgözetimli öğrenme
- stack (layers or tensors) → üst üste dizmek, üst üste dizilmiş katmanlar — never yığın (= batch)
- standard normal distribution → standart normal dağılım
- step size (optimization) vs. stride (convolution) → adım büyüklüğü vs. adım aralığı
- Transformer → Transformer (capitalised, apostrophe before Turkish endings: Transformer'ın)
- translation invariance / equivariance → öteleme değişmezliği / ötelemeye eşdeğişim — never çeviri
- type I error / type II error → birinci tür hata / ikinci tür hata
- vertical → dikey
- window → pencere
<!-- l10n:lexicon-end -->
