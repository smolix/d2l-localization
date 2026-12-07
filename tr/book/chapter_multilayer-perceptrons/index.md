<!--en:daab1405-->
# Çok Katmanlı Algılayıcılar

<!--en:e2e253a5-->
Bu bölümde ilk *derin* sinir ağlarınızı tanıtıyoruz. :numref:`chap_classification` içinde softmax regresyonu bir Fashion-MNIST giysi görüntüsünün 784 pikselinin her birine sabit bir ağırlık atadı ve kanıtları topladı; dolayısıyla her piksel etrafını neyin çevrelediğinden bağımsız olarak bir sınıf lehine aynı oyu kullandı. Oysa parlak bir piksel bir kola, bir el çantası askısına veya bir yakaya ait olabilir ve hangisi olduğunu yalnızca komşuları söyleyebilir. Dört ikili noktada bile tek bir doğrusal katman iki bitin dışlamalı VEYA (XOR) işlemini hesaplayamaz; bu, Marvin Minsky ve Seymour Papert'in 1969'da Frank Rosenblatt'in tek katmanlı *algılayıcısı* için vurguladığı temel kısıttır.

<!--en:92bec8c6-->
*Çok katmanlı algılayıcılar* (MLP'ler), çıktı katmanından önce her biri bir afin dönüşümü doğrusal olmayan bir aktivasyon fonksiyonuyla eşleştiren bir veya daha fazla tam bağlı *gizli katmanı* üst üste dizip tüm katmanları *geri yayılım* :cite:`Rumelhart.Hinton.Williams.ea.1988` aracılığıyla ortaklaşa eğiterek bu doğrusal engeli aşar. Önce doğrusal modellerin XOR gibi öznitelik etkileşimlerinde neden başarısız olduğunu, gizli katmanların girdi uzayını derinlikle üstel sayıda doğrusal bölgeye nasıl katladığını ve yaygın aktivasyon fonksiyonlarının (ReLU, GELU, sigmoid ve $\tanh$) türev alma altında nasıl davrandığını göstererek başlıyoruz (:numref:`sec_mlp`). Fashion-MNIST üzerinde 256 birimli bir ReLU MLP'yi sıfırdan ve özlü biçimde gerçekleştirmek (:numref:`sec_mlp-implementation`), neredeyse aynı GPU dönem süresinde bulanık tam giysi şablonlarını yerel karşıtlık algılayıcılarıyla değiştirerek softmax regresyonunun sınıflandırma hatalarının kabaca beşte birini ortadan kaldırır ($\sim 84\%$ karşısında $\sim 87\%$ doğruluk).

<!--en:774825a8-->
Gizli katmanlar eklemek, bölümün geri kalanını meşgul eden üç temel derin öğrenme sorusunu da gündeme getirir. Birincisi, :numref:`sec_backprop` bir MLP boyunca ters mod türev almanın üç matris kalkülüsü kuralını türetir, makine hassasiyetinde otomatik türev almayla kontrol eder ve eğitimin aktivasyon belleği ile FLOP bütçesini açıklar. İkincisi, :numref:`sec_numerical_stability` $K$ katman boyunca sinyal ve gradyan varyansını izler, 10 katmanlı bir MLP'de kaybolan ve patlayan gradyanları önlemek için *Xavier* ve *He* ilklemesini türetir ve gizli birim simetrisini kırmak için rastgele ağırlıkların neden gerekli olduğunu gösterir. Üçüncüsü, :numref:`sec_generalization_deep` ve :numref:`sec_dropout`, :numref:`sec_kaggle_house` tüm araç kutusunu Kaggle'ın Ames Konut regresyon kıyaslamasında işe koşmadan önce aşırı parametreli ağların neden genelleme yaptığını inceler: rastgele etiket ezberlemesini, çift inişi, gradyan inişinin örtük yanlılığını, erken durdurmayı ve *seyreltme* yoluyla çarpımsal gürültü düzenlileştirmesini ele alır.

<!--en:c34a1e9b-->
Çok Katmanlı Algılayıcılar: Doğrusal Engeli Aşma<br>
**gizli katmanlar · geri yayılım · varyansı koruyan ilkleme · genelleme · seyreltme · Kaggle**

<!--en:74015760-->
::: {.slide title="Doğrusal Sınıflandırıcılar Gerçek Görevlerde Neden Tavana Çarpar?"}

<!--en:acc8203e-->
[Temel Problem]{.kicker}

<!--en:ef9c3705-->
- **Öznitelik etkileşimi yoktur (XOR):** Dışlamalı VEYA işleminde $x_1$ girdi bitini çevirmek $x_2$ değerine bağlı olarak çıktıyı tersine çevirir; tek bir hiperdüzlem $\{0, 1\}^2$ kümesinin dört köşesini birden ayıramaz.

<!--en:32fb9b82-->
- **Bağlama kör piksel ağırlıkları:** Fashion-MNIST'te parlak bir piksel, komşuları ister yaka ister kol ister el çantası askısı oluştursun bir sınıfa birebir aynı oyla katkıda bulunur ve doğrusal doğruluğu $\sim 84\%$ düzeyinde sınırlar.

<!--en:ef3358bf-->
- **Derin öğrenme çözümü:** Doğrusal olmayan öznitelik bileşimlerini çıktı sınıflandırıcısıyla ortaklaşa öğrenen $\mathbf{H} = \phi(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)})$ gizli katmanlarını araya ekleyin ($\sim 87\%$ doğruluk).

<!--en:c494cd83-->
::: {.slide title="Derin Ağların Üç Temel Zorluğu"}

<!--en:d70cdc74-->
[Derinliğin Getirdikleri]{.kicker}

<!--en:7a9116a5-->
1. **Verimli gradyan hesaplama:** Sonlu farklar adım başına $203{,}530$ ileri geçiş gerektirirdi; *geri yayılım*, ileri aktivasyonları GPU RAM alanında önbelleğe alarak tek bir ters taramada her gradyanı hesaplar.

<!--en:12095650-->
2. **Derinlik boyunca sayısal kararlılık:** $K$ katman boyunca sinyaller ve gradyanlar $K$ adet ağırlık ve eğim matrisinin çarpımından geçer; bu da varyansı koruyan *Xavier* ve *He* ilklemesini gerektirir.

<!--en:e95fbf07-->
3. **Enterpolasyonun ötesinde genelleme:** Aşırı parametreli MLP'ler rastgele gürültüyü ezberleyebilir ama gerçek veride SGD'nin örtük yanlılığı, erken durdurma ve *seyreltme* sayesinde genelleme yapar.

<!--en:4b951351-->
::: {.slide title="Süregelen Kıyaslama: Bölüm Boyunca Fashion-MNIST"}

<!--en:1e178678-->
[Süregelen Örnek]{.kicker}

<!--en:22a276e5-->
- **Softmax temel modeli ($784 \to 10$):** $7{,}850$ parametre ($n = 256$ için $0.8\textrm{ MB}$ aktivasyon) $\sim 84\%$ doğrulama doğruluğunda düzlüğe yerleşir.

<!--en:2167195f-->
- **1 ve 2 gizli katmanlı ReLU MLP'ler:** $203{,}530$–$269{,}322$ parametreye genişler ve dönem başına neredeyse birebir aynı GPU gerçek zamanında $\sim 87\%$ doğruluğa ulaşır.

<!--en:9c6db4fd-->
- **10 katmanlı derinlik testi ($795{,}658$ parametre):** $\mathcal{N}(0, 0.01^2)$ ilklemesi altında $10\%$ şans düzeyinde donmuş kalır ama He ilklemesi ($\tau = \sqrt{2/n_{\textrm{in}}}$) altında temiz biçimde $85\text{--}87\%$ düzeyine eğitilir.

<!--en:4c503820-->
::: {.slide title="Bölümün Mimari ve Matematiksel Yol Haritası"}

<!--en:99e0030a-->
[Bölüm Yol Haritası]{.kicker}

<!--en:390bf35c-->
- **Temsil ve öznitelikler:** Doğrusal olmayan aktivasyonlar doğrusal çökmeyi önler, uzayı derinlikle $2^m$ parçaya katlar ve tam giysi şablonları yerine karşıtlık örüntüleri öğrenir.

<!--en:f5cb7a9d-->
- **Optimizasyon ve kararlılık:** Üç yerel vektör-Jacobi çarpımı kuralı ($\mathbf{X}^\top\mathbf{G}$, $\mathbf{G}\mathbf{W}^\top$, $\odot\,\phi'$) $\sim 2\times$ ileri FLOP maliyetinde çalışır; $h\tau^2\mathbb{E}[\phi'(z)^2] = 1$ seçimi kaybolan/patlayan çarpımları önler.

<!--en:f146a231-->
- **Genelleme ve tablosal makine öğrenmesi:** Çift iniş, minimum normlu örtük yanlılık, ters seyreltme $h' = \xi h / (1 - p)$ ve sızıntısız 5 katlı Kaggle çapraz doğrulaması.

<!--en:380a87fc-->
::: {.slide title="Bölüm İçin Kavram Kontrolü ve Çalışma Rehberi"}

<!--en:6a3f295c-->
[Çalışma Rehberi]{.kicker}

<!--en:c04d3292-->
İlk bölüme dalmadan önce ilerideki bölümleri birbirine bağlayan iki temel soru üzerinde sezginizi sınayın:

<!--en:0d9160f3-->
1. **Doğrusal çökme:** Aktivasyon fonksiyonları olmadan ($\phi(z) = z$) $256$ genişliğinde 10 tam bağlı katmanı üst üste dizersek ağ tek bir $784 \times 10$ doğrusal katmandan daha fazla ifade gücü taşır mı?

<!--en:c3236889-->
2. **Bellek ile parametreler:** Derin bir ağı $n = 256$ büyüklüğündeki mini yığınlar üzerinde eğitirken her gizli katman girdiden daha dar olduğunda bile aktivasyon belleği parametre belleğini neden kolayca aşabilir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:c9289f5b-->
1. **Hayır:** $(\mathbf{X}\mathbf{W}^{(1)})\mathbf{W}^{(2)}\cdots\mathbf{W}^{(10)}$ çarpımı kertesi en fazla $256$ (ve çıktıda en fazla $10$) olan tek bir $\mathbf{X}\mathbf{W}$ matrisine indirgenir. Cebirsel çökmeyi önlemek için doğrusal olmayan aktivasyonlar şarttır.

<!--en:58804622-->
2. **Yığın ölçeklenmesi:** Bir $\mathbf{W}^{(k)} \in \mathbb{R}^{h \times h}$ ağırlık matrisi yığın büyüklüğünden bağımsız olarak $h^2$ kayan noktalı sayı saklarken önbelleğe alınan $\mathbf{H}^{(k)} \in \mathbb{R}^{n \times h}$ ileri aktivasyonu katman başına $nh$ kayan noktalı sayı saklar ve hem yığın büyüklüğü $n$ hem de derinlik $K$ ile doğrusal büyür.
