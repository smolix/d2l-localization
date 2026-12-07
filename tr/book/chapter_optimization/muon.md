<!--en:ec4f9b5c-->
# Muon

<!--en:2de61e91-->
Şimdiye dek incelenen her optimize edici (SGD, Momentum ve AdamW) bir sinir ağının parametrelerini yapısız düz bir vektör olarak ele alır. AdamW bile bir $\mathbf{W}$ ağırlık matrisinin her $W_{ij}$ elemanı için iki skaler ortalamayı $(m_{t,ij}, v_{t,ij})$ birbirinden bağımsız tutar: $\mathbf{W}$ elemanları keyfi biçimde karıştırılsaydı AdamW bire bir aynı adımları atardı.

<!--en:5e701ddc-->
Oysa bir Transformer içindeki parametrelerin $80\%$ kadarından fazlası, $\mathbf{x} \in \mathbb{R}^n$ katman aktivasyonlarını $\mathbf{y} = \mathbf{W}\mathbf{x} \in \mathbb{R}^m$ çıktısına eşleyen doğrusal operatörler olarak etki eden iki boyutlu gizli izdüşüm matrislerinde ($\mathbf{W} \in \mathbb{R}^{m \times n}$) yer alır. *Doğrusal bir operatör olarak görülen* bir ağırlık matrisi için en dik iniş yönü nedir?

<!--en:fa3eee24-->
:citet:`Bernstein.Newhouse.2024` çalışmasının vurguladığı üzere en dik iniş, güncelleme adımını sınırlamak için seçilen norma göre tanımlanır. Adımı Öklid ($\ell_2$) normunda ölçmek SGD'nin ham gradyan yönünü verir; koordinat bazlı $\ell_\infty$ kutu normunda ölçmek ise Adam'ın belleksiz limiti olan işaret inişini verir. Bunun yerine bir $\Delta\mathbf{W}$ güncellemesinin katman çıktısında yaratabileceği en büyük değişimi, yani $\|\Delta\mathbf{W}\mathbf{x}\|_2 / \|\mathbf{x}\|_2$ oranını belirleyen **spektral normu** $\|\Delta\mathbf{W}\|_2$ sınırlarsak en dik iniş yönü gradyan matrisinin sıfırdan farklı her tekil değerini $1$ ile değiştirir ve **dikleştirilmiş gradyan** $\mathbf{U}\mathbf{V}^\top$ ifadesini verir.

<!--en:7de100ae-->
Her adımda tam bir Tekil Değer Ayrışımı (SVD) hesaplamak GPU'lar için fazla yavaştır; ancak beş adımlı bir tek dereceli matris polinomu (**Newton–Schulz yinelemesi**) yalnızca matris çarpımları kullanarak $\mathbf{U}\mathbf{V}^\top$ yönüne yaklaşır. Bu işlemin gizli iki boyutlu ağırlık matrislerindeki Nesterov momentum tamponlarına uygulanması (gömmelerin, tek boyutlu parametrelerin ve çıktı başlığının ise AdamW'ye bırakılması) **Muon** (*Newton–Schulz ile Dikleştirilmiş Momentum*, :citet:`Jordan.Jin.Boza.ea.2024`) optimize edicisini ortaya çıkarır. Bu bölümde Öklid, $\ell_\infty$ ve spektral norm küreleri boyunca en dik inişi türetecek, ayarlanmış beşinci dereceden Newton–Schulz yinelemesini inceleyecek, melez Muon+AdamW optimize edicisini sıfırdan gerçekleştirecek ve `TinyLM` üzerinde AdamW ile kıyaslayacağız.

<!--en:d6c2575c-->
## Normlar ve En Dik İniş

<!--en:0db74f83-->
### Bir Norm Küresinde En Dik İniş

<!--en:abd395cc-->
$\mathbf{g} = \nabla f(\mathbf{x})$ gradyanıyla birinci mertebeden Taylor açılımı $f(\mathbf{x} + \mathbf{d}) \approx f(\mathbf{x}) + \langle \mathbf{g}, \mathbf{d} \rangle$ verildiğinde bir $\|\cdot\|$ normu altında $\eta > 0$ yarıçaplı en dik iniş adımı şu problemi çözer:

<!--en:a2e52008-->
Farklı norm geometrileri kökten farklı güncelleme yönleri üretir :cite:`Bernstein.Newhouse.2024` (:numref:`fig_opt_norm_balls` ve :numref:`tab_muon_norms`):

<!--en:ec32b180-->
1. **Öklid küresi ($\|\mathbf{d}\|_2 \le \eta$):** Cauchy–Schwarz eşitsizliği gereğince minimize edici negatif gradyanla hizalanır, $\mathbf{d}^\star = -\eta\,\mathbf{g}/\|\mathbf{g}\|_2$ olur ve doğrusallaştırılmış amaç fonksiyonunu $\eta\|\mathbf{g}\|_2$ kadar azaltır (SGD'nin yönü).

<!--en:f5ff7920-->
2. **Koordinat kutusu ($\|\mathbf{d}\|_\infty = \max_i |d_i| \le \eta$):** $|d_i| \le \eta$ kısıtı altında $\sum_i g_i d_i$ toplamını en aza indirmek her koordinatı sınırına iter: $\mathbf{d}^\star = -\eta\,\operatorname{sign}(\mathbf{g})$ olur ve doğrusallaştırılmış amaç fonksiyonunu dual $\ell_1$ normu olan $\eta\|\mathbf{g}\|_1$ kadar azaltır. Bu, Adam'ın (:numref:`sec_adam`) sıfır bellekli ($\beta_1 = \beta_2 = 0$) limiti olan işaret inişidir.

<!--en:857bbe50-->
### Matrisler ve Spektral Norm

<!--en:979843e1-->
$\mathbf{x} \mapsto \mathbf{W}\mathbf{x}$ eşlemesini yapan bir $\mathbf{W} \in \mathbb{R}^{m \times n}$ gizli ağırlık matrisi için bir $\Delta\mathbf{W}$ sarsımı çıktıyı $\|\Delta\mathbf{W}\mathbf{x}\|_2 \le \|\Delta\mathbf{W}\|_2 \|\mathbf{x}\|_2$ kadar kaydırır; burada $\|\Delta\mathbf{W}\|_2 = \sigma_1(\Delta\mathbf{W})$ **spektral normdur** (operatör normu, :numref:`subsec_lin-alg-eigenvalues`). $\mathbf{G} \in \mathbb{R}^{m \times n}$ gradyan matrisinin indirgenmiş Tekil Değer Ayrışımı (:numref:`sec_mdl-svd-low-rank`) şöyle olsun:

<!--en:f0bd4b85-->
burada $\mathbf{U} \in \mathbb{R}^{m \times r}$ ile $\mathbf{V} \in \mathbb{R}^{n \times r}$ birim dik sütunlara sahiptir ve $\sigma_1 \ge \cdots \ge \sigma_r > 0$ koşulu sağlanır. Tekil değerler birbirine yakın büyüklükte olduğunda $\|\mathbf{G}\|_F = \sqrt{\sum_i \sigma_i^2}$ Frobenius normunun (düzleştirilmiş matrisin Öklid normunun) $\sigma_1$ spektral normunu $\sqrt{\min(m, n)}$ çarpanına kadar aşabildiğine dikkat edin.

<!--en:976b8dc3-->
$\|\Delta\mathbf{W}\|_2 \le \eta$ spektral norm kısıtı altında :eqref:`eq_muon-ball` problemini çözmek **dikleştirilmiş gradyanı** verir:

<!--en:67bdc3a1-->
bu ifade $\mathbf{G}$ matrisinin sıfırdan farklı her tekil değerini $1$ değerine eşitler. İspat doğrudandır: $\|\mathbf{A}\|_2 \le 1$ koşulunu sağlayan herhangi bir $\mathbf{A}$ için izin döngüsel değişmezliği şu sonucu verir:

<!--en:a8bc9ce4-->
çünkü $\|(\mathbf{U}^\top \mathbf{A} \mathbf{V})\|_2 \le \|\mathbf{A}\|_2 \le 1$ eşitsizliği $|(\mathbf{U}^\top \mathbf{A} \mathbf{V})_{ii}| \le 1$ olmasını gerektirir (Alıştırma :exref:`ex_muon-diagonal-entry`). $\mathbf{A} = -\mathbf{U}\mathbf{V}^\top$ seçmek $\mathbf{U}^\top\mathbf{A}\mathbf{V} = -\mathbf{I}_r$ eşitliğini sağlar ve $-\eta\sum_i \sigma_i = -\eta\|\mathbf{G}\|_*$ minimumuna (dual **nükleer norma**) ulaşır.

<!--en:85910aca-->
![Üç norm küresi altında en dik iniş yönleri: Öklid $\ell_2$ küresi (gradyan yönü), koordinat $\ell_\infty$ kutusu (işaret inişi) ve $\|\cdot\|_2$ spektral normu (her etkin tekil değerin $1$ olduğu dikleştirilmiş $\mathbf{U}\mathbf{V}^{\top}$ gradyanı).](../img/mdl-opt-norm-balls.svg)

<!--en:25b7a7e1-->
Adam güncelleme büyüklüklerini *tekil matris elemanları* genelinde eşitlerken ($\operatorname{sign}\!\begin{bmatrix}3 & 1\\ 1 & 1\end{bmatrix} = \begin{bmatrix}1 & 1\\ 1 & 1\end{bmatrix}$ matrisinin tekil değerlerinin $2$ ve $0$ olmasında görüldüğü üzere bu yine de kerte-$1$ bir yöne çökebilir), spektral en dik iniş $-\eta\mathbf{U}\mathbf{V}^\top$ gradyanın her etkin $(\mathbf{u}_i, \mathbf{v}_i)$ tekil yönü boyunca eşit $\eta$ adım büyüklüğüyle hareket eder. :numref:`fig_opt_muon_spectrum` bunun spektruma ne yaptığını gösterir: birkaç yönün baskın olduğu bir gradyan, tüm yönlere eşit ağırlık veren bir güncellemeye dönüşür.

<!--en:289952b7-->
![Bir $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ gradyan matrisinin en büyüğüne oranlanmış $\sigma_i/\sigma_1$ tekil değerleri (sol) ve $\mathbf{U}\mathbf{V}^\top$ dikleştirmesinin tekil değerleri (sağ). Dikleştirme tekil vektörleri korur ve sıfırdan farklı her tekil değeri $1$ yaparak güncellemenin her biri boyunca $\eta$ kadar ilerlemesini sağlar.](../img/mdl-opt-muon-spectrum.svg)

<!--en:16789a4c-->
:Üç norm geometrisi altında en dik iniş.

<!--en:6558932e-->
| Güncelleme üzerindeki norm küresi | En dik yön | Doğrusallaştırılmış azalma (dual norm) | Uygun parametre grubu |

<!--en:db71bc3b-->
| Öklid ($\|\mathbf{d}\|_2 \leq \eta$) | $-\eta\, \mathbf{g} / \|\mathbf{g}\|_2$ | $\eta\, \|\mathbf{g}\|_2$ | Yapısız vektör (SGD) |

<!--en:82087f1e-->
| Koordinat kutusu ($\|\mathbf{d}\|_\infty \leq \eta$) | $-\eta\, \mathrm{sign}(\mathbf{g})$ | $\eta\, \|\mathbf{g}\|_1$ | Heterojen koordinatlar / gömmeler (AdamW) |

<!--en:312654d2-->
| Spektral ($\|\Delta \mathbf{W}\|_2 \leq \eta$) | $-\eta\, \mathbf{U}\mathbf{V}^\top$ | $\eta \|\mathbf{G}\|_* = \eta \sum_i \sigma_i$ | Yoğun 2B gizli ağırlık matrisleri (Muon) |

<!--en:8733ed8a-->
### Matris Önkoşullayıcılarla (Shampoo) Bağlantı ve Parametre Bölümlemesi

<!--en:1a572e43-->
Dikleştirilmiş $\mathbf{U}\mathbf{V}^\top$ gradyanı, Kronecker çarpanlı matris önkoşullamanın sıfır bellekli limiti olarak da ortaya çıkar. **Shampoo** :cite:`Gupta.Koren.Singer.2018`, sol ve sağ Gram matrislerini $\mathbf{L}_t = \sum_{s \le t} \mathbf{G}_s \mathbf{G}_s^\top$ ve $\mathbf{R}_t = \sum_{s \le t} \mathbf{G}_s^\top \mathbf{G}_s$ biçiminde biriktirir ve gradyanı $\mathbf{L}_t^{-1/4}\mathbf{G}_t\mathbf{R}_t^{-1/4}$ aracılığıyla önkoşullar. Geçmiş birikimi olmadan tek bir $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ gradyanı üzerinde değerlendirildiğinde tekil değerler özdeş olarak sadeleşir:

<!--en:e600834e-->
$\mathbf{L}_t$ ve $\mathbf{R}_t$ matrislerini saklayıp terslerini almak yerine dikleştirmeyi standart bir birinci moment momentum tamponuna uygulayan Muon, matris başına yalnızca tek bir momentum tamponuyla tam matris önkoşullamayı yakalar (:numref:`subsec_mdl-preconditioning-ladder`).

<!--en:7e131a93-->
Spektral norm geometrisi özellikle aktivasyon uzayları arasındaki yoğun doğrusal dönüşümlere uygulandığından Muon **yalnızca gizli iki boyutlu ağırlık matrislerine** (dikkat `qkv`/`proj` ve MLP ağırlıkları) uygulanır. Gömme tabloları (one-hot satır aramaları yapan), tek boyutlu ek girdiler ile LayerNorm ölçekleri ve son sözcük dağarcığı okuma başlığı AdamW ile optimize edilir :cite:`Jordan.Jin.Boza.ea.2024`.

<!--en:adae62e2-->
## Newton–Schulz ile Dikleştirme

<!--en:4fd247fa-->
Açık bir SVD üzerinden $\mathbf{U}\mathbf{V}^\top$ hesaplamak eğitim sırasında aşırı yavaştır. Bunun yerine herhangi bir **tek dereceli matris polinomunun** $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ matrisinin tekil vektörlerini korurken tekil değerleri üzerinde bağımsız etki ettiğine dikkat edelim:

<!--en:2c498b6f-->
çünkü $\mathbf{X}\mathbf{X}^\top = \mathbf{U}\boldsymbol{\Sigma}^2\mathbf{U}^\top$ eşitliği sağlanır. Önce $\mathbf{X} \leftarrow \mathbf{X} / \|\mathbf{X}\|_F$ normalleştirmesini yapmak tüm tekil değerlerin $[0, 1]$ aralığında kalmasını güvence altına alır. Dolayısıyla $(0, 1]$ aralığını $1$ değerine doğru eşleyen tek dereceli bir $p(x)$ skaler polinomunu yinelemek (**Newton–Schulz yinelemesi**, :numref:`subsec_mdl-orthogonalized-updates`), yalnızca hızlı matris çarpımları kullanarak $\mathbf{X}$ matrisini dikleştirir.

<!--en:2a0774f7-->
Klasik üçüncü dereceden $p(x) = \frac{3}{2}x - \frac{1}{2}x^3$ polinomu yerine ($p'(0) = 1.5$ olan küçük eğimi küçük tekil değerleri $5$ adımda çok yavaş yükselttiğinden), :citet:`Jordan.Jin.Boza.ea.2024` dik bir $p'(0) = 3.4445$ başlangıç eğimine sahip ayarlanmış beşinci dereceden bir polinom kullanır:

<!--en:328dcff1-->
:numref:`fig_opt_ns_maps` içinde gösterildiği üzere :eqref:`eq_muon-quintic` polinomunun beş bileşkesi $[0.01, 1]$ içindeki her tekil değeri dar $[0.68, 1.13]$ bandına (ve $0.0015$ üzerindeki her tekil değeri en az $0.68$ düzeyine) yükseltir; böylece $1$ noktasına tam asimptotik yakınsamayı küçük tekil yönlerin $5$ adımda hızla şişirilmesiyle takas eder.

<!--en:1afde417-->
![Tekil değerler üzerinde etki eden Newton–Schulz polinomları. Sol: klasik üçüncü dereceden polinom ile ayarlanmış beşinci dereceden polinomun (:eqref:`eq_muon-quintic`) tek uygulaması. Sağ: $[10^{-3}, 1]$ üzerinde beş bileşkeli yineleme (çok polinomlu Polar Express türeviyle :cite:`Amsel.Persson.Musco.ea.2026` birlikte).](../img/mdl-opt-ns-maps.svg)

<!--en:252a0f4f-->
$m \times n$ boyutlu bir matris ($m \le n$) ve $B$ belirteç yığın boyutu için beş Newton–Schulz yinelemesi, ileri ve geri geçişlerin $6mnB$ FLOP maliyetine karşılık $5(4m^2n + 2m^3)$ FLOP tutar; bu da $\sim 5m/B$ ek yük demektir ($B \sim 5 \times 10^5$ üretim yığın boyutlarında $<1\%$ ve $B = 4{,}096$ değerindeki `TinyLM` üzerinde $\sim 12\%$). $96 \times 64$ boyutlu bir Gauss matrisine `newton_schulz` uygulamak, yinelemelerin tekil değer spektrumunu nasıl çökerttiğini gösterir: $k = 3$ adım sonunda $[0.68, 1.20]$ aralığına ve $k = 5$ adım sonunda $[0.68, 1.13]$ aralığına:

<!--en:10a6c2b9-->
Gerçek ağ gradyanlarında iki ayrıntı Muon lehine çalışır: birincisi Muon gürültülü tek yığın gradyanını değil, Nesterov momentum tamponunu $\mathbf{G}_t + \beta\mathbf{M}_t$ ($\beta = 0.95$ değerinde $\sim 1/(1-\beta) = 20$ adım üzerinden ortalaması alınmış) dikleştirir; ikincisi Frobenius normunun $0.15\%$ altındaki her tekil değer ($3.4445^5 \approx 485$ çarpanı $0.68$ düzeyine ulaşmaya yetmediğinden) sonuna kadar $1$ düzeyine itilmek yerine doğrusal büyütülür ve uç spektrumdaki saf gürültü yönleri doğal olarak sönümlenir.

<!--en:c8b784e4-->
## Sıfırdan Muon

<!--en:64a6cdef-->
### Güncelleme Kuralı ve RMS Hizalaması

<!--en:59724c9e-->
Gradyanı $\mathbf{G}_t$ olan $m \times n$ boyutlu bir $\mathbf{W}$ gizli ağırlık matrisi için Muon, $\mathbf{M}_t$ momentum tamponunu ($\beta = 0.95$) günceller ve ayrıştırılmış ağırlık sönümüyle birleştirerek $\mathbf{G}_t + \beta\mathbf{M}_t$ Nesterov ileri bakış gradyanına beş Newton–Schulz yinelemesi ($\mathrm{NS}_5$) uygular :cite:`Liu.Su.Yao.ea.2025`:

<!--en:f833cb5b-->
Neden $0.2\sqrt{\max(m, n)}$ ile çarpıyoruz? Ortogonal bir $m \times n$ matrisi olan $\mathbf{U}\mathbf{V}^\top$, $\min(m, n)$ adet birim tekil değere, $\sqrt{\min(m, n)}$ Frobenius normuna ve $\sqrt{\min(m, n)/(mn)} = 1/\sqrt{\max(m, n)}$ eleman bazlı RMS değerine sahiptir. $0.2\sqrt{\max(m, n)}$ ile çarpmak güncellemeye matris boyutlarından bağımsız olarak $0.2\,\eta$ eleman bazlı RMS değeri kazandırır; böylece :numref:`sec_adam` içinde ölçülen AdamW yönteminin deneysel $\sim 0.2\,\eta$ eleman bazlı RMS adımıyla eşleşir ve her iki optimize edicinin aynı $\eta$ öğrenme oranını ve $\lambda$ ağırlık sönümünü paylaşmasına olanak tanır :cite:`Liu.Su.Yao.ea.2025`.

<!--en:ce156b91-->
Her adımını görmek amacıyla Muon algoritmasını kendimiz yazdık, ancak derin öğrenme çerçevesi de yerleşik bir sürüm sunar. Çerçevenin ayarları :eqref:`eq_muon-update` içindeki $0.2\sqrt{\max(m, n)}$ çarpanıyla nasıl ilişkilidir? Bunu görmek için $96 \times 64$ boyutlu bir Gauss gradyanı üzerinde sıfır ağırlıklardan bir kez kendi gerçekleştirimimizle, bir kez de kütüphane sürümüyle tek bir adım atıyor ve iki güncellemeyi karşılaştırıyoruz:

<!--en:4e9314eb-->
İki güncelleme yaklaşık yüzde bir hata payı içinde uyuşur ve her ikisinin de eleman bazlı RMS değeri yaklaşık $0.18\,\eta$ olur. Beş Newton–Schulz yinelemesi tekil değerleri tam $1$ yerine $0.68$ ile $1.13$ arasında yayılı bıraktığından bu değer nominal $0.2\,\eta$ düzeyinin biraz altındadır. Aşağıdaki deneylerde kendi gerçekleştirimimizi kullanmayı sürdürüyoruz.

<!--en:2aed377b-->
`torch.optim.Muon` yalnızca iki boyutlu parametreleri kabul eder; bu nedenle ek girdiler, normalleştirme parametreleri ve gömmeler yine ikinci bir optimize ediciye ihtiyaç duyar. `adjust_lr_fn='match_rms_adamw'` ayarı $0.2\sqrt{\max(m, n)}$ çarpanına karşılık gelir;
varsayılan `'original'` ayarı ise bunun yerine $\sqrt{\max(1, m/n)}$ ile çarpar ve varsayılan ağırlık sönümü $0.1$ değerindedir. Kütüphane Newton–Schulz adımlarını bfloat16 biçiminde çalıştırır; iki güncelleme arasındaki yaklaşık yüzde birlik fark buradan kaynaklanır.

<!--en:b096c4d0-->
`optax.contrib.muon` çarpanın sabitini `consistent_rms` argümanı olarak alır: $0.2$ değeri $0.2\sqrt{\max(m, n)}$ çarpanını verir, bu argüman verilmediğinde ise güncelleme $\sqrt{\max(1, \text{fan-out}/\text{fan-in})}$ ile çarpılır. İki boyutlu parametrelere Muon, diğer tüm parametrelere Adam uyguladığından modelin tamamı doğrudan bu optimize ediciye teslim edilebilir.

<!--en:4daae54f-->
### Parametre Grupları ve Melez Optimize Edici

<!--en:97795973-->
`TinyLM` üzerinde $8$ iç blok matrisini ($2$ blok boyunca `qkv`, `proj`, `mlp1`, `mlp2`) Muon optimize edicisine ve kalan $22$ tensörü (gömmeler, LayerNorm vektörleri, ek girdiler ve çıktı başlığı) AdamW optimize edicisine yönlendirmek, $470{,}784$ parametrenin $393{,}216$ tanesini ($84\%$) Muon grubuna atar. Muon, AdamW'nin iki momenti yerine parametre başına yalnızca tek bir momentum tamponu sakladığından melez optimize edici toplam optimize edici durum belleğini $42\%$ oranında azaltır.

<!--en:058ac43a-->
Ardından `muon_adamw` aracılığıyla `Muon` (gizli iki boyutlu matrisler üzerinde ayrıştırılmış ağırlık sönümüyle) ve `AdamW` (kalan parametrelerde ağırlık sönümü olmadan) yöntemlerini tek bir melez optimize edicide birleştiriyoruz:

<!--en:c87b66e2-->
### AdamW ile Karşılaştırma

<!--en:192729aa-->
Muon+AdamW melezini ortak başlangıç ağırlıklarından $2{,}000$ adım boyunca gizli matrislerde $\lambda = 0.1$ ile $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}, 3 \times 10^{-2}, 10^{-1}\}$ ızgarası üzerinde standart AdamW ile kıyaslıyor ve her $250$ adımda doğrulama kaybını değerlendiriyoruz. Önce `run_lm` aracılığıyla `adamw` temel model taramasını çalıştırıyoruz:

<!--en:fda4616d-->
Sonrasında `muon_adamw` melezini bire bir aynı `lrs` öğrenme oranı ızgarası ve başlangıç `seed` tohumu üzerinde tarıyoruz:

<!--en:bd9a3371-->
Her optimize ediciyi kendi en iyi doğrulama öğrenme oranında (`best_adamw` ve `best_muon`) karşılaştırarak yumuşatılmış eğitim ve doğrulama eğrilerini çizdiriyor; kullanılabilir öğrenme oranı penceresiyle birlikte doğrulama kaybının $1.6$ nat altına indiği adımı tablolaştırıyoruz:

<!--en:08ca519c-->
`TinyLM` üzerinde Muon+AdamW daha $500$. adımda $>0.1$ nat doğrulama üstünlüğü kurar, $1.6$ nat eşiğini AdamW'den en az bir kayıt noktası ($250$ adım) daha erken geçer ve kullanılabilir öğrenme oranı penceresini $\eta = 3 \times 10^{-2}$ düzeyine kadar genişletir (bu oranda AdamW $2$ natın oldukça üzerinde tamamlanır; çünkü eleman bazlı normalleştirme altındaki kerte-$1$ erken gradyanların spektral normu dikleştirilmiş bir güncellemeden $\sqrt{\min(m, n)}$ kat daha büyük olabilir).

<!--en:425d6803-->
Daha büyük ölçekte bu üstünlük daha küçüktür ve buna ilişkin kanıtlar daha sınırlıdır. Tam öğrenme oranı azalması altında :citet:`Wen.Hall.Ma.ea.2025`, titizlikle ayarlanmış AdamW karşısında model büyüdükçe küçülen adım azalmaları ölçer: $0.1\text{B}$ parametrede yaklaşık $1.4\times$ düzeyinden $1.2\text{B}$ parametrede yaklaşık $1.1\times$ düzeyine. :citet:`Liu.Su.Yao.ea.2025` kendi ölçekleme deneylerinde AdamW yönteminin kabaca iki katı hesaplama verimliliği bildirir. Trilyon parametreli Kimi K2, Muon ve dikkat logiti kırpmasıyla eğitildi :cite:`Kimi.Team.2025`; ancak bu boyutta karşılaştırma yapılabilecek bir AdamW çalıştırması yoktur. Optimize edici durum belleğindeki neredeyse yarı yarıya tasarruf ise ölçekten bağımsızdır.

<!--en:30ac03ff-->
## Özet

<!--en:79bec545-->
En dik iniş, güncellemeyi sınırlayan norm küresine göre tanımlanır: Öklid $\ell_2$ küresi SGD yöntemini, koordinat $\ell_\infty$ kutusu işaret inişini (Adam ile yumuşatılır) ve $\|\Delta\mathbf{W}\|_2 \le \eta$ spektral norm küresi bir matris operatörünün her etkin tekil yönü boyunca eşit adım atan $-\eta\mathbf{U}\mathbf{V}^\top$ dikleştirilmiş gradyanını verir. **Muon**, ayarlanmış beşinci dereceden bir Newton–Schulz polinomunun (:eqref:`eq_muon-quintic`) beş yinelemesiyle her gizli iki boyutlu ağırlık matrisinin Nesterov momentum tamponu üzerinde $\mathbf{U}\mathbf{V}^\top$ yönüne yaklaşır, AdamW'nin eleman bazlı RMS adım büyüklüğüyle eşleşmek için güncellemeyi $0.2\sqrt{\max(m, n)}$ ile ölçekler ve gömmeleri, tek boyutlu vektörleri ve okuma başlığını AdamW'ye bırakırken ayrıştırılmış ağırlık sönümü uygular. `TinyLM` üzerinde bu Muon+AdamW melezi erken yakınsamayı hızlandırır, AdamW'den $3\times$ daha yüksek öğrenme oranlarında kararlı kalır ve optimize edici durum belleğini $42\%$ oranında azaltır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:9a685631-->
1. **Köşegen eleman sınırı ve spektral adımın biricikliği.** $\mathbf{U} \in \mathbb{R}^{m \times r}$ ve $\mathbf{V} \in \mathbb{R}^{n \times r}$ birim dik sütunlara sahip olsun. $\|\mathbf{U}^\top\mathbf{A}\mathbf{V}\|_2 \le \|\mathbf{A}\|_2$ ve $|(\mathbf{U}^\top\mathbf{A}\mathbf{V})_{ii}| \le \|\mathbf{A}\|_2$ olduğunu gösterin ve :eqref:`eq_muon-spectral-step` içindeki $\Delta\mathbf{W}^\star = -\eta\mathbf{U}\mathbf{V}^\top$ minimize edicisinin ne zaman biricik olduğunu belirleyin.
   :exlabel:`ex_muon-diagonal-entry`

<!--en:c75f5092-->
1. [code] **Deneysel güncelleme RMS değeri ve tekil değer spektrumu.** `TinyLM` üzerinde $2{,}000$ adım boyunca $\Delta\mathbf{W} / \eta$ güncellemesinin eleman bazlı RMS değerini izlemek üzere `Muon` sınıfını donatın ve $0$. ile $500$. adımlarda tek bir mini yığın gradyanı $\mathbf{G}_t$ ile $\mathbf{M}_t$ momentum tamponunun tekil değer spektrumlarını karşılaştırın.
   :exlabel:`ex_muon-step-size`

<!--en:6560717a-->
1. [code] **Newton–Schulz yineleme sayısı ve polinom derecesi.** `TinyLM` üzerinde ayarlanmış beşinci dereceden polinomla (:eqref:`eq_muon-quintic`) `num_iters` $\in \{1, 3, 5, 10\}$ seçeneklerini klasik üçüncü dereceden $p(x) = 1.5x - 0.5x^3$ polinomunun $5$ yinelemesiyle karşılaştırın; doğrulama kaybını ve duvar saati adım süresini raporlayın.
   :exlabel:`ex_muon-iterations`

<!--en:b648b5d9-->
1. [code] **Gömmeler neden AdamW'de kalır?**
   :exlabel:`ex_muon-embeddings`
    1. $m \times n$ boyutlu bir $\mathbf{M}$ gradyan matrisinin yalnızca $r \le n$ adet sıfırdan farklı doğrusal bağımsız satırı varsa (bir mini yığındaki $r$ farklı belirtece karşılık gelen), ilgili belirtecin bir kez mi yoksa $500$ kez mi geçtiğinden bağımsız olarak $\mathbf{U}\mathbf{V}^\top$ matrisinin her etkin satırının birim $\ell_2$ normuna sahip olduğunu gösterin.
    1. `TinyLM` üzerinde `token_emb` parametresini Muon parametre grubuna taşıyın ve `token_emb` parametresini AdamW grubunda tutmaya kıyasla doğrulama şaşkınlığının bozulduğunu deneysel olarak doğrulayın.

<!--en:cd9d3531-->
[Tartışmalar](https://d2l.discourse.group/t/36764)

<!--en:c6c95b7f-->
Matris önkoşullama ve Muon<br>**norm küreleri altında en dik iniş · spektral norm ve UVᵀ · beşinci dereceden Newton–Schulz · RMS hizalaması · Muon+AdamW melezi**

<!--en:d7fc58d1-->
::: {.slide title="Ağırlık Matrisleri Düz Vektörler Değil, Doğrusal Operatörlerdir"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:b53781d0-->
- **Eleman bazlı yöntemlerin permütasyon körlüğü:** SGD, Momentum ve AdamW, $\mathbf{W} \in \mathbb{R}^{m \times n}$ matrisini $mn$ bağımsız koordinat olarak görür; $\mathbf{W}$ elemanlarını karıştırmak AdamW adımlarını değiştirmez.

<!--en:f52b4369-->
- **Operatör geometrisi (`TinyLM` parametrelerinin $83.5\%$ kadarı):** İç 2B ağırlık matrisleri $\mathbf{x} \in \mathbb{R}^n \mapsto \mathbf{y} = \mathbf{W}\mathbf{x} \in \mathbb{R}^m$ katman aktivasyonlarını eşler.

<!--en:29776c00-->
- **Temel soru:** $\Delta\mathbf{y} = \Delta\mathbf{W}\,\mathbf{x}$ aktivasyon kaymasını sınırladığımızda en dik iniş yönü nedir?

<!--en:861bf260-->
::: {.slide title="En Dik İniş Norm Küresine Bağlıdır"}

<!--en:847a5857-->
[En Dik İnişin Geometrisi]{.kicker}

<!--en:06b9879f-->
Birinci mertebeden Taylor açılımı $f(\mathbf{x} + \mathbf{d}) \approx f(\mathbf{x}) + \langle\mathbf{g}, \mathbf{d}\rangle$ verildiğinde bir $\|\cdot\|$ normu altında $\eta > 0$ yarıçaplı en dik iniş adımı şu problemi çözer (Bernstein ve Newhouse, 2024):

<!--en:d499e476-->
- **1. Öklid küresi ($\|\mathbf{d}\|_2 \le \eta$):** Negatif gradyan boyunca $\mathbf{d}^\star = -\eta\,\frac{\mathbf{g}}{\|\mathbf{g}\|_2}$ noktasında en küçük değerini alır (**SGD** yönü).

<!--en:0f68f2a3-->
- **2. Koordinat kutusu ($\|\mathbf{d}\|_\infty = \max_i |d_i| \le \eta$):** Her koordinatı kendi köşesine iter: $\mathbf{d}^\star = -\eta\,\operatorname{sign}(\mathbf{g})$ (**Adam** ile yumuşatılan **işaret inişi**).

<!--en:8fd1ec29-->
::: {.slide title="Matris Adımlarını Spektral Operatör Normuyla Ölçme"}

<!--en:1197854b-->
[Matris Operatörü Geometrisi]{.kicker}

<!--en:c145343f-->
- **Spektral norm aktivasyon kaymasını sınırlar:**
  $$\|\Delta\mathbf{W}\,\mathbf{x}\|_2 \le \|\Delta\mathbf{W}\|_2\,\|\mathbf{x}\|_2, \quad \|\Delta\mathbf{W}\|_2 = \sigma_1(\Delta\mathbf{W})$$

<!--en:e77f880f-->
- **SVD ve Frobenius normu:** $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ için $\|\mathbf{G}\|_2 = \sigma_1$ en büyük yönlü gerilmeyi ölçerken $\|\mathbf{G}\|_F = \sqrt{\sum_i \sigma_i^2}$ dik bir $r=128$ güncellemesini $\sqrt{128} \approx 11.3\times$ abartır.

<!--en:51faf65e-->
::: {.slide title="Spektral Norm Altında En Dik İniş UVᵀ Yönüdür"}

<!--en:f1b01b59-->
[Dikleştirilmiş Gradyan]{.kicker}

<!--en:44525c27-->
- **Spektral en dik iniş her etkin tekil değeri $1$ ile değiştirir:**
  $$\Delta\mathbf{W}^\star = \operatorname*{argmin}_{\|\Delta\mathbf{W}\|_2 \le \eta}\; \langle\mathbf{G}, \Delta\mathbf{W}\rangle = -\eta\,\mathbf{U}\mathbf{V}^\top$$

<!--en:669a550c-->
- **İz ikizliği üzerinden ispat:** $\|\mathbf{A}\|_2 \le 1$ için $\langle\mathbf{G}, \mathbf{A}\rangle = \sum_{i=1}^r \sigma_i (\mathbf{U}^\top\mathbf{A}\mathbf{V})_{ii} \ge -\sum_{i=1}^r \sigma_i = -\|\mathbf{G}\|_*$ olur ve bu alt sınıra $\mathbf{A} = -\mathbf{U}\mathbf{V}^\top$ seçiminde ulaşılır.

<!--en:88cb1f6d-->
::: {.slide title="Eleman Bazlı İşaret İnişi Neden Kerte 1 Yönüne Çökebilir?"}

<!--en:3135b2f3-->
[Eleman Bazlı ve Spektral Eşitleme]{.kicker}

<!--en:3c1b954f-->
- $\mathbf{G} = \begin{bmatrix}3 & 1\\ 1 & 1\end{bmatrix}$ ($\sigma_1 \approx 3.41, \sigma_2 \approx 0.59$) örneğini ele alalım:
  - **Öklid ($-\mathbf{G}/\|\mathbf{G}\|_F$):** $(0.99, 0.17)$ tekil değerleri ikinci yönü yetersiz bırakır.
  - **Koordinat kutusu ($-\operatorname{sign}(\mathbf{G}) = -\mathbf{1}\mathbf{1}^\top$):** $(2.00, 0.00)$ tekil değerleri **kerte 1 yönüne çöker**.
  - **Spektral ($-\mathbf{U}\mathbf{V}^\top = -\mathbf{I}_2$):** **$(1.00, 1.00)$** tekil değerleri birbirine dik her öznitelik modu boyunca tam adım atar.

<!--en:a79a30f8-->
::: {.slide title="Üç Norm Geometrisi ve Shampoo ile Bağlantı"}

<!--en:18db82cd-->
[Önkoşullayıcıları Birleştirme]{.kicker}

<!--en:22e5bdca-->
| Güncelleme üzerindeki norm kısıtı | En dik yön | Doğrusallaştırılmış azalma | Uygun parametre grubu |

<!--en:4e1b7052-->
| **Öklid ($\|\mathbf{d}\|_2 \le \eta$)** | $-\eta\,\mathbf{g}/\|\mathbf{g}\|_2$ | $\eta\,\|\mathbf{g}\|_2$ | Yapısız vektör (SGD) |

<!--en:ce778d11-->
| **Koordinat kutusu ($\|\mathbf{d}\|_\infty \le \eta$)** | $-\eta\,\operatorname{sign}(\mathbf{g})$ | $\eta\,\|\mathbf{g}\|_1$ | Gömmeler, 1B normlar/ek girdiler, okuma başlığı (AdamW) |

<!--en:5f8f20a8-->
| **Spektral ($\|\Delta\mathbf{W}\|_2 \le \eta$)** | $-\eta\,\mathbf{U}\mathbf{V}^\top$ | $\eta\,\|\mathbf{G}\|_* = \eta\sum_i \sigma_i$ | Yoğun 2B gizli izdüşüm matrisleri (Muon) |

<!--en:dab4bb0b-->
- **Muon belleksiz Shampoo gibidir:** **Shampoo** (Gupta vd., 2018), $\mathbf{L}_t^{-1/4}\mathbf{G}_t\mathbf{R}_t^{-1/4}$ ile önkoşullama yapmak üzere sol ve sağ Gram matrislerini $\mathbf{L}_t = \sum_{s \le t}\mathbf{G}_s\mathbf{G}_s^\top$ ve $\mathbf{R}_t = \sum_{s \le t}\mathbf{G}_s^\top\mathbf{G}_s$ olarak biriktirir. Tek bir $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ matrisinde değerlendirildiğinde:
  $$(\mathbf{G}\mathbf{G}^\top)^{-1/4}\,\mathbf{G}\,(\mathbf{G}^\top\mathbf{G})^{-1/4} = \mathbf{U}\boldsymbol{\Sigma}^{-1/2}\mathbf{U}^\top \cdot \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top \cdot \mathbf{V}\boldsymbol{\Sigma}^{-1/2}\mathbf{V}^\top = \mathbf{U}\mathbf{V}^\top$$

<!--en:0dd6c57f-->
::: {.slide title="SVD Olmadan Dikleştirme: Tek Dereceli Matris Polinomları"}

<!--en:90ef9d24-->
[Newton–Schulz Yinelemesi]{.kicker}

<!--en:d65255f4-->
- **Tek dereceli matris polinomları tekil vektörleri korur:** $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ ve $\mathbf{A} = \mathbf{X}\mathbf{X}^\top = \mathbf{U}\boldsymbol{\Sigma}^2\mathbf{U}^\top$ için:
  $$p(\mathbf{X}) = (a\mathbf{I} + b\mathbf{A} + c\mathbf{A}^2)\mathbf{X} = \mathbf{U}\,p(\boldsymbol{\Sigma})\,\mathbf{V}^\top$$

<!--en:3cc3ded6-->
- **İki adımlı GPU tarifi:**
  1. $\sigma_i \in [0, 1]$ olması için $\mathbf{X}_0 = \mathbf{G} / (\|\mathbf{G}\|_F + \epsilon)$ normalleştirmesini yapın.
  2. $p^{(5)}(\sigma_i) \approx 1$ olması için $5$ hızlı matris çarpımı adımı boyunca $\mathbf{X}_{k+1} = p(\mathbf{X}_k)$ uygulayın.

<!--en:4e979f50-->
::: {.slide title="Jordan vd.nin Ayarladığı Beşinci Dereceden Newton–Schulz Polinomu"}

<!--en:e4128d7a-->
[Tam Asimptotik Yakınsamayı 5 Adımlık Hızla Takas Etme]{.kicker}

<!--en:0a704b16-->
- Klasik üçüncü dereceden $p(x) = 1.5x - 0.5x^3$ polinomu asimptotik olarak $1$ değerine yakınsar, ancak orijindeki küçük eğimi ($p'(0) = 1.5$, yani $1.5^5 \approx 7.6$) küçük tekil değerleri $5$ yinelemede çok yavaş yükseltir.

<!--en:1aa93dc7-->
- **Muon için ayarlanmış beşinci dereceden polinom** (Jordan vd., 2024) başlangıç eğimini $p'(0) = 3.4445$ değerinde en çoğa çıkarır ($3.4445^5 \approx 485\times$ büyütme):
  $$p(x) = 3.4445\,x - 4.7750\,x^3 + 2.0315\,x^5$$

<!--en:8b9c617b-->
- $5$ yineleme sonunda $[0.0015, 1]$ aralığındaki her tekil değer **$[0.68, 1.13]$** bandının içine yerleşir.

<!--en:5438a9aa-->
::: {.slide title="Newton–Schulz Gerçekleştirimi ve FLOP Maliyeti"}

<!--en:ea34d214-->
[GPU Üzerinde Hızlı Dikleştirme]{.kicker}

<!--en:bf01a058-->
- **Uzun matrislerin devriğini almak ($m > n$):** $m > n$ olduğunda $\mathbf{A} = \mathbf{X}\mathbf{X}^\top$ Gram matrisinin daha küçük olan $\min(m,n) \times \min(m,n)$ boyutunu alması için $\mathbf{X} \leftarrow \mathbf{M}^\top$ devriğini alıyoruz.

<!--en:1b2e0861-->
- **Büyük ölçekte ihmal edilebilir FLOP ek yükü:**
  - Boyutu $m \times n$ ($m \le n$) olan bir matris ve $B$ belirteç yığın boyutu için $5$ Newton–Schulz adımı, ileri + geri geçişin $6mnB$ FLOP maliyetine karşılık $5(4m^2 n + 2m^3)$ FLOP tutar.
  - Ek yük $\sim \frac{5m}{B}$ düzeyindedir: üretim yığın boyutlarında ($B \sim 5 \times 10^5$ belirteç) **$<1\%$** ve `TinyLM` ($m = 128, B = 4{,}096$) üzerinde $\sim 12\%$.

<!--en:40019407-->
::: {.slide title="Newton–Schulz Altında Tekil Değer Spektrumunun Çöküşü"}

<!--en:3aff906a-->
[Spektrum Düzleştirme]{.kicker}

<!--en:8abffa1c-->
- Normalleştirilmiş tekil değerleri $[0.02, 0.22]$ aralığına yayılan $96 \times 64$ boyutlu bir $\mathbf{G}$ Gauss matrisine `newton_schulz` uygulamak hızlı spektrum çöküşünü gösterir:
  - **$k = 1$:** $3.44\times$ kata kadar yükselir.
  - **$k = 3$:** Tüm spektrum $[0.68, 1.20]$ içine sıkışır.
  - **$k = 5$:** $[0.68, 1.13]$ içine düzleşir.

<!--en:549e8cc9-->
- **Yerleşik gürültü sönümleme:** $\|\mathbf{G}\|_F$ değerinin $0.15\%$ altındaki her kuyruk tekil değeri ($0.68 / 3.4445^5 \approx 0.0014$), $1$ değerine büyütülmek yerine küçük kalır.

<!--en:5b4296f8-->
::: {.slide title="Tam Muon Güncellemesi ve Eleman Bazlı RMS Hizalaması"}

<!--en:e14d8b60-->
[AdamW Öğrenme Oranıyla Eşleştirme]{.kicker}

<!--en:e129c287-->
- **Muon güncellemesi ($\beta = 0.95$, Liu vd., 2025):**
  $$\mathbf{W}_{t+1} = (1-\eta\lambda)\mathbf{W}_t - 0.2\eta\sqrt{\max(m,n)}\;\mathrm{NS}_5(\mathbf{G}_t + \beta\mathbf{M}_t)$$

<!--en:408df713-->
- **Neden $\mathrm{NS}_5$ öncesinde ortalama alınır?** Doğrusal olmayan dikleştirmeyi uygulamadan önce $20$ adım boyunca kalıcı tekil yönleri çıkarır.

<!--en:8b31d973-->
- **Neden $0.2\sqrt{\max(m, n)}$?** $\text{RMS}(\mathbf{U}\mathbf{V}^\top) = 1/\sqrt{\max(m,n)}$ olduğundan bu çarpan eleman bazlı adım RMS değerini **$0.2\,\eta$** düzeyine ayarlar; böylece AdamW ile eşleşir ve ikisi tek bir $\eta$ ile $\lambda$ değerini paylaşır.

<!--en:757b8914-->
::: {.slide title="Sıfırdan Muon Gerçekleştirimi"}

<!--en:a4fbb6b9-->
[Kod Gerçekleştirimi]{.kicker}

<!--en:57287f91-->
`Muon`, AdamW'nin optimize edici durumunun yarısı kadar, yani **parametre başına tek bir momentum tamponu (`buf`)** tutar:

<!--en:184a948b-->
::: {.slide title="Parametreleri Bölümleme: Muon + AdamW Melezi"}

<!--en:493c4f4c-->
[Melez Mimari]{.kicker}

<!--en:8fcdee72-->
- Spektral norm geometrisi özellikle sürekli aktivasyon vektörleri arasındaki yoğun doğrusal dönüşümler için geçerlidir:
  - **Muon grubuna yönlendirilenler ($8$ tensör, $393{,}216$ parametre, $83.5\%$):** Tüm iç 2B blok matrisleri (her iki Transformer bloğundaki `qkv`, `proj`, `mlp1`, `mlp2`), $\lambda = 0.1$ ayrıştırılmış ağırlık sönümüyle.
  - **AdamW grubuna yönlendirilenler ($22$ tensör, $77{,}568$ parametre, $16.5\%$):** Belirteç/konum gömme arama tabloları, 1B ek girdiler ile LayerNorm ölçekleri ve sözcük dağarcığı okuma başlığı `head` ($\lambda = 0$).

<!--en:2183e6e8-->
- **%42 optimize edici durum belleği azalması:** Parametrelerin $83.5\%$ kadarında 1 tampon, $16.5\%$ kadarında 2 tampon saklamak parametre başına $2.0$ yerine $0.835(1) + 0.165(2) = 1.165$ tampon kullanır (AdamW durum belleğinin $58\%$ kadarı).

<!--en:b3f612d1-->
::: {.slide title="TinyLM Üzerinde Muon + AdamW ile AdamW Kıyaslaması"}

<!--en:6a8b4076-->
[Eğitim ve Doğrulama Yörüngeleri]{.kicker}

<!--en:6b52c6b0-->
- Özdeş başlangıç ağırlıklarından $2{,}000$ adım boyunca (gizli matrislerde $\lambda = 0.1$ ile) hem `AdamW` hem de `Muon + AdamW` melezinin $\eta \in \{10^{-3}, 3{\times}10^{-3}, 10^{-2}, 3{\times}10^{-2}, 10^{-1}\}$ üzerinde taranması:
  - **Hızlı erken ilerleme:** $500$. adımda Muon+AdamW doğrulama kaybında **$>0.10$ nat** öndedir ($1.88$ nat karşısında yaklaşık $1.7$–$1.75$ nat).
  - **Daha erken eşik geçişi:** $1.60$ doğrulama natı eşiğini AdamW'den en az **$250$ adım daha erken** geçer.

<!--en:dc723930-->
::: {.slide title="Yüksek Oranda Kararlılık: Muon+AdamW 3× Daha Yüksek Öğrenme Oranında Eğitilir"}

<!--en:ad21732d-->
[Kullanılabilir Öğrenme Oranı Penceresi]{.kicker}

<!--en:9d986920-->
- **AdamW öğrenme oranı taraması:**
  - Kullanılabilir penceresinin üst sınırı olan $\eta = 0.01$ değerinin $3\times$ üzerinde ($\eta = 0.03$), erken kerte-1 işaret güncellemeleri eşit eleman RMS değerine sahip dikleştirilmiş bir güncellemeden $\sqrt{\min(m,n)} \approx 11\times$ daha büyük spektral norma sahip olduğu için AdamW $2.4$ natın üzerinde takılı kalır.

<!--en:921a2dde-->
- **Muon + AdamW melez taraması:**
  - Her gizli matris güncellemesinin spektral normunu sınırlayan melez model $\eta = 0.03$ oranında da eğitilebilir kalır (yaklaşık $1.67$ doğrulama kaybı) ve kullanılabilir öğrenme oranı penceresini yukarı doğru $3\times$ genişletir.

<!--en:8b35c6c5-->
::: {.slide title="Muon'u Uzun Ön Eğitim Çalıştırmalarına Ölçekleme ve QK-Clip"}

<!--en:e52359b6-->
[Uzun Ufuklu Ön Eğitim Uyarıları]{.kicker}

<!--en:5cd76a59-->
- **Adım azalmaları boyutla küçülür: 0.1B parametrede ≈1.4× iken 1.2B parametrede ≈1.1× olur (Wen vd., 2025).** Kimi K2 (1T, 2025) Muon ile eğitilmiştir ve karşılaştırılacak bir AdamW çalıştırması yoktur. Uzun çalıştırmalar iki güvenlik önlemi gerektirir:

<!--en:43e4deb9-->
- **1. Ayrıştırılmış ağırlık sönümü ($\lambda > 0$) zorunludur:** $\mathrm{NS}_5$ her adımda tekil değerleri $\sim 1$ düzeyine normalleştirdiğinden $(1-\eta\lambda)$ küçültmesi olmadan $\|\mathbf{W}\|_F$ ağırlık normları sınırsız büyür.

<!--en:8e631e30-->
- **2. İki doğrusal QK-Clip:** $\mathbf{q}^\top\mathbf{k} = \mathbf{x}^\top\mathbf{W}_Q^\top\mathbf{W}_K\mathbf{x}$ dikkat logitleri iki matrisin çarpımıdır; en büyük logitler $100$ değerini aştığında $\mathbf{W}_Q, \mathbf{W}_K$ matrislerini yeniden ölçeklemek softmax doyumunu önler.

<!--en:3ef29bd6-->
::: {.slide title="Kavram Kontrolü: Spektral Norm, Beşinci Dereceden Polinom ve RMS Ölçeği"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:8e74b271-->
Her Muon tasarım sorusu için tam sayısal yanıtı hesaplayın:

<!--en:3b5d9f15-->
1. **Eleman bazlı RMS eşleştirmesi:** `TinyLM` modelinin ilk MLP matrisi $\mathbf{W} \in \mathbb{R}^{512 \times 128}$ için tam ortogonal bir $\mathbf{U}\mathbf{V}^\top \in \mathbb{R}^{512 \times 128}$ matrisinin Frobenius normu ve eleman bazlı RMS değeri nedir ve $0.2\sqrt{\max(512, 128)}$ çarpanı bu eleman bazlı RMS değerini neye dönüştürür?

<!--en:aab193ca-->
2. **Gömmeler neden AdamW'de kalır:** Bir mini yığının $A$ belirtecini $500$ kez ve $B$ belirtecini bir kez içerdiğini, dolayısıyla $\mathbf{G}$ gömme gradyan matrisinin $\|\mathbf{g}_A\|_2 = 500\,\|\mathbf{g}_B\|_2$ koşulunu sağlayan sıfırdan farklı iki dik satıra ($\mathbf{g}_A \perp \mathbf{g}_B$) sahip olduğunu varsayın. Tam $\mathbf{U}\mathbf{V}^\top$ dikleştirmesi bu iki satıra ne yapar, buna karşılık AdamW ne yapar?

<!--en:80584480-->
3. **3 adımlı ve 5 adımlı Newton–Schulz erişimi:** Başlangıç beşinci dereceden polinom eğimi $p'(0) = 3.4445$ verildiğinde normalleştirilmiş bir $\sigma / \|\mathbf{G}\|_F$ tekil değerinin $3$ yinelemede ve $5$ yinelemede $0.68$ düzeyine ulaşabilmesi için ne kadar büyük olması gerekir?

<!--en:de3e4419-->
::: {.slide title="Kavram Kontrolü: Spektral Norm, Beşinci Dereceden Polinom ve RMS Ölçeği (Yanıtlar)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:d475a1b7-->
1. $\mathbf{U}\mathbf{V}^\top$ matrisinin $\min(512, 128) = 128$ adet birim tekil değeri vardır; dolayısıyla $512 \times 128 = 65{,}536$ eleman boyunca $\|\mathbf{U}\mathbf{V}^\top\|_F = \sqrt{128}$ olur ve eleman RMS değeri $\sqrt{\frac{128}{512 \times 128}} = \frac{1}{\sqrt{512}} \approx 0.0442$ bulunur. $0.2\sqrt{512} \approx 4.525$ ile çarpmak tam olarak **$0.2$** eleman bazlı RMS değerini verir.

<!--en:c5cbd933-->
2. $\mathbf{U}\mathbf{V}^\top$ matrisinin her iki etkin satırı da birim $\ell_2$ normu alır (sözcük dağarcığı genelinde nadir ve sık belirteç yönlerini birbirine bağlar); buna karşılık AdamW her satır elemanını kendi geçmiş üstel hareketli ortalaması $\sqrt{\hat{v}_{t,ij}}$ ile bağımsız olarak normalleştirir.

<!--en:b66c8e38-->
3. Üç adım küçük değerleri en fazla $3.4445^3 \approx 40.9$ kat büyütür ve $\sigma/\|\mathbf{G}\|_F \ge 0.68/40.9 \approx$ **$1.66\%$** gerektirir; beş adım ise $3.4445^5 \approx 485$ kat büyüterek **$0.14\%$** düzeyine kadar iner.

<!--en:cdd0014a-->
::: {.slide title="Özet: Norm Küreleri, Newton–Schulz ve Muon"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:6e132752-->
| Kavram / bileşen | Matematiksel formül | Hesaplama / bellek özelliği | Derin öğrenmedeki rolü |

<!--en:cfebe371-->
| **Spektral en dik iniş** | $\operatorname*{argmin}_{\|\Delta\mathbf{W}\|_2 \le \eta}\langle\mathbf{G}, \Delta\mathbf{W}\rangle = -\eta\,\mathbf{U}\mathbf{V}^\top$ | $\mathbf{G}$ matrisinin tüm etkin tekil değerlerini $1$ yapar; azalma $\eta\|\mathbf{G}\|_*$ | En kötü durum aktivasyon kaymasını sınırlar: $\|\Delta\mathbf{W}\mathbf{x}\|_2 / \|\mathbf{x}\|_2 \le \eta$ |

<!--en:d6207780-->
| **Beşinci dereceden Newton–Schulz** | $p(\mathbf{X}) = 3.4445\mathbf{X} - 4.7750\mathbf{A}\mathbf{X} + 2.0315\mathbf{A}^2\mathbf{X}$ | $5$ matris çarpımı adımı $\sigma/\|\mathbf{G}\|_F \ge 0.15\%$ değerlerini $[0.68, 1.13]$ içine taşır | GPU'larda $\sim 5m/B < 1\%$ FLOP ek yüküyle $\mathbf{U}\mathbf{V}^\top$ yönüne yaklaşır |

<!--en:6394cbe8-->
| **Muon güncellemesi ve ölçeği** | $\mathbf{W}_{t+1} = (1-\eta\lambda)\mathbf{W}_t - 0.2\eta\sqrt{\max(m,n)}\,\mathrm{NS}_5(\mathbf{G}_t+\beta\mathbf{M}_t)$ | Matris başına $1$ momentum tamponu ($\beta = 0.95$); eleman RMS $\approx 0.2\eta$ | $\eta$ ve $\lambda$ değerlerini doğrudan AdamW ile paylaşır; durum belleğini $42\%$ azaltır |

<!--en:9496eb5e-->
| **Muon + AdamW melezi** | Gizli 2B matrislerde Muon ($84\%$); gömme/başlık/1B grubunda AdamW ($16\%$) | `TinyLM` üzerinde $3\times$ daha yüksek kararlı öğrenme oranı; 0.1B ölçeğinde $\approx 1.4\times$, 1.2B ölçeğinde $\approx 1.1\times$ daha az adım | Ayrıştırılmış ağırlık sönümü $\lambda > 0$ (ve uç ölçekte QK-Clip) ile eşleştirin |
