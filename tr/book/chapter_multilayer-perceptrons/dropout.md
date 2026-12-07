<!--en:61d6eacc-->
# Seyreltme

<!--en:a0b2a3fa-->
Aşırı parametreli bir ağ kıt veya gürültülü veriler üzerinde birçok dönem boyunca eğitildiğinde sonunda eğitim tuhaflıklarını ve bozulmuş etiketleri ezberler (:numref:`sec_generalization_deep`). Ağırlık sönümü (:numref:`sec_weight_decay`) büyük ağırlıkları cezalandırırken ve erken durdurma (:numref:`subsec_early_stopping`) geç aşamadaki ezberlemeden önce eğitimi durdururken, *seyreltme* (dropout) :cite:`Hinton.Srivastava.Krizhevsky.ea.2012,Srivastava.Hinton.Krizhevsky.ea.2014` eğitim sırasında doğrudan gizli katmanlara çarpımsal gürültü katarak ağı düzenlileştirir: her ileri geçişte her gizli birim $p$ olasılıkla bağımsız olarak sıfırlanır ve böylece her birim belirli ortak birimlere güvenmeden (birlikte uyum) güvenilir biçimde çalışan öznitelikler öğrenmeye zorlanır. Test zamanında seyreltme devre dışı bırakılır ve ağın tamamı deterministik olarak çalışır.

<!--en:5efc8186-->
Bu bölümde ters seyreltme maskelemesini ve yeniden ölçeklemesini formüle ediyor, Fashion-MNIST üzerindeki iki gizli katmanlı bir MLP'de sıfırdan ve özlü biçimde gerçekleştiriyor ve yoğun biçimde bozulmuş bir etiket gürültüsü deneyinde seyreltmenin ezberlemeyi nasıl yavaşlattığını ve bunun ne kadar doğrulama doğruluğu kurtardığını gösteriyoruz.

<!--en:4d7e7e87-->
## Gizli Katmanlarda Gürültü

<!--en:0f0f89be-->
### Maskeleme ve Yeniden Ölçekleme

<!--en:45a6bf3d-->
Eğitim sırasında girdilere rastgele gürültü katmak düzgün ve tedirginliklere dayanıklı fonksiyonları teşvik eder :cite:`Bishop.1995`; nitekim karesel hata altında doğrusal bir $\mathbf{w}^\top\mathbf{x} + b$ modeli için girdilere $s^2$ varyanslı sıfır ortalamalı bağımsız gürültü eklemek beklenen kayba $\ell_2$ ağırlık sönümü olan $s^2\|\mathbf{w}\|_2^2$ terimini ekler. Seyreltme, rastgele ikili maskeleme aracılığıyla gürültü katmayı gizli katmanlara genişletir.

<!--en:975cc0ee-->
Bir $h_j$ gizli aktivasyonu ve $p \in [0, 1)$ *seyreltme olasılığı* için her eğitim adımında $P(\xi_j = 0) = p$ ve $P(\xi_j = 1) = 1 - p$ olasılıklı bağımsız bir $\xi_j \in \{0, 1\}$ Bernoulli maskesi çeker ve $h_j$ yerine şu ifadeyi koyarız:

<!--en:c01ee068-->
Eğitim sırasında korunan aktivasyonları $1 - p$ değerine bölmek (ters seyreltme) beklentiyi yansız tutar:

<!--en:0d43bfcb-->
Eğitim sırasında $\mathbb{E}[h_j'] = h_j$ korunduğu için **çıkarım zamanında herhangi bir ağırlık yeniden ölçeklemesi yapmadan seyreltmeyi doğrudan kapatırız ($h_j' = h_j$)**. (Burada girdi seyreltmeli bir doğrusal regresyon modelinde $\mathrm{Var}[x_j'] = \frac{p}{1-p}x_j^2$ varyans formülü karesel kayba $\mathbb{E}[(\mathbf{w}^\top\mathbf{x}' + b - y)^2] = (\mathbf{w}^\top\mathbf{x} + b - y)^2 + \frac{p}{1-p}\sum_j x_j^2 w_j^2$ biçiminde uyarlamalı bir ridge cezası ekler; derin ve doğrusal olmayan bir ağda ise $\mathbb{E}[\mathrm{ReLU}(z)] \neq \mathrm{ReLU}(\mathbb{E}[z])$ olduğundan deterministik test zamanı ağı, inceltilmiş $2^h$ alt ağdan oluşan topluluğa etkili bir yaklaşıklamadır; bkz. :exref:`ex_dropout-monte-carlo-dropout` ve :exref:`ex_dropout-geometric-mean` numaralı alıştırmalar.)

<!--en:50c31334-->
## Gerçekleştirim

<!--en:3a469f20-->
### Seyreltme Katmanı

<!--en:86fe8cc3-->
Sıfırdan yazdığımız `dropout_layer(X, dropout)` fonksiyonu $[0, 1)$ aralığında düzgün dağılımlı bir tensör çeker, `dropout` eşiği için $\geq$ koşulunu sağlayan elemanları tutar ve `1.0 - dropout` değerine böler (`dropout == 1` olduğunda sıfırlar döndürür):

<!--en:fef4737c-->
`dropout_layer` fonksiyonunu $0$, $0.5$ ve $1$ seyreltme olasılıklarıyla $2 \times 8$ boyutlu bir tensör üzerinde sınayalım. Ayrıca bir milyon birden oluşan bir vektöre $p = 0.2$ uyguluyor ve deneysel ortalaması ile varyansının $1$ ve $p/(1 - p) = 0.25$ kuramsal değerleriyle örtüştüğünü doğruluyoruz.

<!--en:d4963cb5-->
### Modeli Sıfırdan Tanımlama ve Eğitme

<!--en:2d29f689-->
Seyreltmeyi her gizli katmanın çıktısına ReLU aktivasyonundan hemen sonra (:numref:`fig_dropout2`) ve *yalnızca* eğitim sırasında etkin olacak biçimde uygularız. Aşağıda `dropout_1` ve `dropout_2` ayrı seyreltme olasılıklarına sahip, He ilklemesiyle ilklenmiş iki gizli katmanlı `DropoutMLPScratch` ($784 \to 256 \to 256 \to 10$) sınıflandırıcımızı tanımlıyoruz:

<!--en:b5317627-->
![Seyreltme her eğitim adımında gizli birimlerin rastgele bir alt kümesini ($h_2$ ve $h_5$ gösterilmiştir) ve bunlara bağlı bağlantıları susturur.](../img/dropout2.svg)

<!--en:0cb00fbd-->
Katmanlar yalnızca `autograd.record()` içinde doğru olan `autograd.is_training()` durumunu sınar.

<!--en:ae0b4b2d-->
Katmanlar eğiticinin `model.eval()` çağrısıyla `False` yaptığı `self.training` durumunu sınar.

<!--en:04c950dd-->
Katmanlar, `Module.call` metodumuzun Keras'ın aktardığı `training` argümanından ayarladığı `self.training` durumunu sınar.

<!--en:ff8410a7-->
Katmanlar eğiticinin değerlendirme görünümünün `True` yaptığı `self.deterministic` durumunu sınar.

<!--en:a63aea76-->
Şimdi birinci gizli katmandan sonra `dropout_1 = 0.2`, ikinciden sonra `dropout_2 = 0.5` ve `lr = 0.1` öğrenme oranıyla (aşağıda yeniden kullanmak üzere hiperparametreleri `hparams` içine paketleyerek) `DropoutMLPScratch` örneğini oluşturuyor ve Fashion-MNIST üzerinde $20$ dönem boyunca eğitiyoruz:

<!--en:c0d81a71-->
Açılış dönemlerinde eğitim kaybının doğrulama kaybının *üzerinde* kaldığına dikkat edin; çünkü eğitim kaybı gürültülü seyreltme maskeleri etkinken değerlendirilirken doğrulama kaybı deterministik tam ağı çalıştırır.

<!--en:41f09a2d-->
### Özlü Gerçekleştirim

<!--en:8ff0824f-->
`Sequential` içinde çerçevenin `Dropout` katmanlarını kullanarak birebir aynı iki gizli katmanlı mimariyi birkaç satırda ifade edebiliriz:

<!--en:47353cd0-->
## Etiket Gürültüsü Altında Seyreltmenin Etkileri

<!--en:f05f1e41-->
$60{,}000$ görüntülük tam Fashion-MNIST veri kümesi üzerinde 20 dönem boyunca düzenlileştirilmemiş bir MLP neredeyse hiç aşırı öğrenme yapmaz ve seyreltmenin farkını göstermesine pek alan bırakmaz. Seyreltmenin şiddetli ezberlemeyle mücadelesini izlemek için :numref:`subsec_early_stopping` içindeki $1{,}000$ görüntülük gürültülü etiket kıyaslamasına geri dönüyor ve `d2l.corrupt` aracılığıyla eğitim etiketlerinin $40\%$ kadarını rastgele bozuyoruz (`wrong = labels != y` Boole maskesiyle indekslenen $\sim 36\%$ yanlış etiket):

<!--en:f0109cff-->
Şimdi her iki gizli katmanda `p = 0` (seyreltme yok) ile `p = 0.5` seyreltme olasılığını karşılaştırarak `(X, labels)` üzerinde `DropoutMLP` modelini $200$ dönem boyunca eğitiyor, bozulmuş `X[wrong]` eğitim alt kümesindeki doğruluğu ayrılmış `X_val` doğrulama doğruluğuyla yan yana kaydetmek için `d2l.Tracker` kullanıyoruz:

<!--en:ede111f2-->
İki yörüngeye bakın:

<!--en:97b673e3-->
- **Seyreltme olmadan ($p = 0$):** 100. döneme gelindiğinde MLP bozulmuş eğitim etiketlerinin $100\%$ kadarını ezberler ve doğrulama doğruluğu erken zirvesinden $\sim 10$ yüzdelik puan düşer.

<!--en:47caeb0e-->
- **Seyreltme ile ($p = 0.5$):** Yanlış etiketlerin ezberlenmesi yavaşlar. 200. dönemde MLP bunların tamamı yerine kabaca $70$–$85\%$ kadarını yeniden üretir ve son 10 dönemdeki doğrulama doğruluğu düzenlileştirilmemiş ağdan **3 ile 6 yüzdelik puan daha yüksektir**. Yine de yanlış etiket eğrisi yükselmeyi sürdürür: seyreltme hasarı ortadan kaldırmak yerine geciktirir; bu nedenle erken durdurmayla birlikte kullanılır.

<!--en:51962aae-->
Uygulamada seyreltme tam olarak parametre sayısı veri kümesi büyüklüğünü gölgede bıraktığında ve eğitim birçok dönem boyunca çalıştığında en değerlidir (2010'ların başındaki :numref:`sec_alexnet` içinde yer alan AlexNet gibi görü sınıflandırıcılarında olduğu gibi); tek geçişli temel model ön eğitiminde veya doğrudan yığın normalleştirmesi katmanlarından önce (:numref:`sec_batch_norm`; burada seyreltmenin $1/(1-p)$ eğitim varyansı şişmesi eğitim-test varyans kayması yaratır :cite:`Li.Chen.Hu.ea.2019`) seyreltme tipik olarak azaltılır veya çıkarılır.

<!--en:30ac03ff-->
## Özet

<!--en:a75b41b0-->
Ters seyreltme eğitim sırasında her gizli aktivasyonu $p$ olasılıkla bağımsız olarak sıfırlar ve korunan aktivasyonları $1/(1 - p)$ ile yeniden ölçekler. Bu yeniden ölçekleme $\frac{p}{1 - p}h_j^2$ varyansı katarken $\mathbb{E}[h_j'] = h_j$ beklentisini koruduğu için maskesiz tam ağ test zamanında hiçbir ağırlık yeniden ölçeklemesi olmadan deterministik biçimde çalışır. Parametre sayısının örneklem büyüklüğünü çok aştığı küçük veya gürültülü veri kümelerinde seyreltme gizli birimler arasındaki kırılgan birlikte uyumu caydırır, bozulmuş etiketlerin ezberlenmesini yavaşlatır ve ayrılmış veri doğruluğunu birkaç yüzdelik puan yükseltir. Nihai ezberlemeyi önlemek yerine geciktirdiği için seyreltme en iyi erken durdurma ve ağırlık sönümüyle birlikte çalışır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:75cbaf74-->
1. [code] **Seyreltme olasılıkları.** Bu bölümün modeli birimleri birinci gizli katmandan sonra 0.2, ikinciden sonra ise 0.5 olasılıkla düşürür.
    1. Modeli iki olasılık yer değiştirmiş olarak, her ikisi 0.5 olarak ve her ikisi 0.8 olarak eğitin. Her çalıştırma için en iyi doğrulama doğruluğunu raporlayın. Hangi katman daha yüksek olasılığı tolere eder?
    1. `Trainer` çizdiği eğitim kaybını maskeler açıkken hesaplar. Eğitimden sonra eğitim görüntüleri üzerindeki kaybı maskeler kapalıyken değerlendirin ve seyreltmeli ile seyreltmesiz eğitilen ağlar için eğitim ve doğrulama kaybı arasındaki farkı karşılaştırın.

<!--en:d9ad732f-->
1. **Seyreltme ve He ilklemesi.** :numref:`subsec_he_init` içindeki He ilklemesi, ön aktivasyonların ortalama karesi katmandan katmana aynı kalacak biçimde ağırlık varyansını seçer.
    1. Eğitim sırasında $p$ olasılıklı seyreltme bir sonraki katmanın ön aktivasyonlarının ortalama karesini hangi çarpanla değiştirir? Bu bölümdeki modelin iki seyreltme katmanının her biri için bu çarpanı verin.
    1. Her birini $p$ olasılıklı seyreltmenin izlediği $K - 1$ gizli katmanlı bir ağda bu çarpan $K$ ile nasıl büyür? Ağın test zamanında seyreltmesiz çalıştığı göz önüne alındığında ilkleme bunu düzeltmeli midir? Yanıtınızı seyreltmenin bir yığın normalleştirmesi katmanından önce yarattığı eğitim ve test uyuşmazlığıyla ilişkilendirin.

<!--en:6f5aa4d6-->
1. [code] **Monte Carlo seyreltme.** Test zamanında seyreltmeyi kapatmak yerine eğitilmiş `DropoutMLPScratch` içinde açık bırakın ve doğrulama görüntüsü başına $T = 20$ ileri geçiş çalıştırıp ardından softmax çıktılarının ortalamasını alın :cite:`Gal.Ghahramani.2016`. Doğruluğu ve kalibrasyonu (en büyük softmax olasılığının ortalamasının doğruluğa karşı durumu) tam ağın tek geçişiyle karşılaştırın. $T$ değeri 1'den 20'ye büyüdükçe doğruluk nasıl değişir?
   :exlabel:`ex_dropout-monte-carlo-dropout`

<!--en:db8d98d7-->
1. [code] **Seyreltme ve ağırlık sönümü.** Ağırlık sönümü ve seyreltme bu bölümün modelini farklı mekanizmalarla düzenlileştirir. Her iki kayıp da maskeler kapalıyken değerlendirilmek üzere her çalıştırmayı en iyi doğrulama doğruluğuyla ve eğitim ile doğrulama kaybı arasındaki farkla ölçün.
    1. Her iki seyreltme olasılığı sıfıra ayarlanmışken :numref:`sec_weight_decay` içinde olduğu gibi $\lambda \in \{10^{-4}, 10^{-3}, 10^{-2}\}$ güçlerinde ağırlık sönümü ekleyin. Bu çalıştırmaları bu bölümdeki seyreltmeli ve seyreltmesiz çalıştırmalarla karşılaştırın.
    1. Seyreltme olasılıklarını 0.2 ve 0.5 düzeyinde tutun ve aynı güçlerde ağırlık sönümü ekleyin. İki düzenlileştiricinin etkileri toplamsal mıdır, azalan verim mi gösterir, yoksa birbirini sıfırlar mı?

<!--en:3505f5e8-->
1. **Test zamanında seyreltme.** ● Yalnızca ikinci gizli katmanın maskelenmesi için `dropout_1` değerini sıfıra ayarlayın ve $\boldsymbol{\xi}$ onun maskeleri üzerinde değişsin. $P(\boldsymbol{\xi})$ olasılıkla gerçekleşen $\boldsymbol{\xi}$ maskesi altındaki logitler ve softmax çıktısı sırasıyla $\mathbf{o}(\boldsymbol{\xi})$ ve $\hat{\mathbf{y}}(\boldsymbol{\xi})$ olsun. Tam ağın logitlerinin $\sum_{\boldsymbol{\xi}} P(\boldsymbol{\xi})\, \mathbf{o}(\boldsymbol{\xi})$ toplamına eşit olduğunu gösterin. Ayrıca softmax çıktısının normalleştirilmiş ağırlıklı geometrik ortalamaya eşit olduğunu gösterin:

    $$\tilde{y}_j = \frac{\prod_{\boldsymbol{\xi}} \hat{y}_j(\boldsymbol{\xi})^{P(\boldsymbol{\xi})}}{\sum_k \prod_{\boldsymbol{\xi}} \hat{y}_k(\boldsymbol{\xi})^{P(\boldsymbol{\xi})}}.$$

    `dropout_1` sıfırdan farklı olduğunda bu iki eşitliğin genel olarak neden geçerli olmadığını açıklayın.
   :exlabel:`ex_dropout-geometric-mean`

<!--en:f1aa5423-->
[Tartışmalar](https://d2l.discourse.group/t/100)

<!--en:0f39d062-->
[Tartışmalar](https://d2l.discourse.group/t/101)

<!--en:02567678-->
[Tartışmalar](https://d2l.discourse.group/t/261)

<!--en:a723aec0-->
[Tartışmalar](https://d2l.discourse.group/t/17987)

<!--en:abfa3783-->
Seyreltme: Çarpımsal Gizli Gürültü Yoluyla Düzenlileştirme<br>**birlikte uyum · ters seyreltme $1/(1-p)$ · eğitim ve test semantiği · gürültülü etiket ezberlemesini yavaşlatma**

<!--en:c85aadba-->
::: {.slide title="Gizli Birimlere Neden Rastgele Gürültü Katılır?"}

<!--en:fe8bdd90-->
[Motivasyon ve Birlikte Uyum]{.kicker}

<!--en:17115cf4-->
- **Tamamlayıcı üç düzenlileştirici:** Ağırlık sönümü büyük $\|\mathbf{W}\|_{\textrm{F}}^2$ ağırlık normlarını cezalandırır; erken durdurma geç aşamadaki gürültü ezberlemesinden önce durur; **seyreltme** (Srivastava vd., 2014) her eğitim adımında her gizli birimi $p$ olasılıkla rastgele sıfırlar.

<!--en:d367b0d1-->
- **Gizli birimlerin birlikte uyumunu önleme:** Birimler her zaman bir arada bulunduğunda nöron grupları tekil eğitim hatalarını yamamak için işbirliği yapabilir. Rastgele maskeleme her birimi rastgele ortak alt kümeleriyle birlikte yararlı olan öznitelikler çıkarmaya zorlar.

<!--en:a48c14f4-->
::: {.slide title="Isınma: Girdi Gürültüsü L2 Ağırlık Sönümüne Eşittir"}

<!--en:677b1197-->
[Düzenlileştirme Olarak Gürültü]{.kicker}

<!--en:a4dc89de-->
- **Bishop eşdeğerliği (1995):** Girdileri $s^2$ varyanslı sıfır ortalamalı $\boldsymbol{\epsilon}$ gürültüsüyle tedirgin etmenin çapraz terimi sıfırdır ($\mathbb{E}[\boldsymbol{\epsilon}] = \mathbf{0}$) ve tam bir $s^2\|\mathbf{w}\|_2^2$ $\ell_2$ ridge cezası ekler.

<!--en:9b65913a-->
- **Toplamsaldan çarpımsal gürültüye:** Seyreltme, gürültü katmayı her gizli katman boyunca ikili çarpımsal maskelemeye genişletir.

<!--en:1d5a6fda-->
::: {.slide title="Ters Seyreltme: Maskeleme ve 1/(1 − p) Yeniden Ölçekleme"}

<!--en:6f14e397-->
[Matematiksel Formülasyon]{.kicker}

<!--en:feb83ec5-->
- **Yansız eğitim beklentisi ($\mathbb{E}[h_j'] = h_j$):** Eğitim sırasında korunan birimleri $1 - p$ değerine bölmek $\mathbb{E}[h_j'] = p \cdot 0 + (1 - p)\frac{h_j}{1 - p} = h_j$ eşitliğini sağlar.

<!--en:c8f9ea6a-->
- **Test zamanında sıfır ek yük:** Çıkarım zamanında hiçbir ağırlık yeniden ölçeklemesine gerek kalmadan seyreltmeyi doğrudan devre dışı bırakırız ($h_j' = h_j$).

<!--en:d6d78254-->
::: {.slide title="Ters Seyreltme Altında Varyans Şişmesi"}

<!--en:e608a2ca-->
[İkinci Moment Ölçeklenmesi]{.kicker}

<!--en:79b09a6e-->
- **Çarpımsal gürültü ölçeği:** $p = 0.5$ düzeyinde korunanlar iki katına çıkar ($2\times$) ve katılan standart sapma $|h_j|$ büyüklüğünün $100\%$ değerine eşit olur; $p = 0.8$ düzeyinde korunanlar $5\times$ ölçeklenir ($\textrm{std} = 2|h_j|$).

<!--en:3a4d2ed7-->
- **İkinci moment kayması:** Eğitim $\mathbb{E}[(h_j')^2]$ değerini $\frac{1}{1-p}$ çarpanıyla şişirdiği için seyreltmeyi doğrudan BatchNorm önüne koymak eğitim ile çıkarım arasında hareketli varyansı kaydırır.

<!--en:2ab8cadc-->
::: {.slide title="Uyarlamalı Ridge Cezası ile Doğrusal Olmayan Test Zamanı Uyuşmazlığı"}

<!--en:9e4ccb43-->
[Doğrusal Kesinlik ile ReLU Yaklaşıklaması]{.kicker}

<!--en:ec10d4d7-->
Deterministik test zamanı ağı ($h_j' = h_j$), eğitim sırasında örneklenen $2^h$ rastgele alt ağla nasıl ilişkilidir?

<!--en:2c5c5429-->
**1. Doğrusal katmanda kesin uyarlamalı ridge:**

<!--en:e6075348-->
- Her $w_j^2$ ağırlığını kendi $x_j^2$ öznitelik enerjisiyle orantılı biçimde cezalandırır (sık görülen öznitelikler daha güçlü düzenlileştirilir).

<!--en:e19a6e3b-->
**2. Doğrusal olmayan beklenti uyuşmazlığı ($\mathbb{E}[\mathrm{ReLU}(z)] \neq \mathrm{ReLU}(\mathbb{E}[z])$):**

<!--en:487e66ce-->
| $p = 0.5$ için $(h_1', h_2')$ | $(0, 0)$ | $(2, 0)$ | $(0, 2)$ | $(2, 2)$ |

<!--en:f2de7e52-->
| Ön aktivasyon $z = h_1' - h_2'$ | $0$ | $+2$ | $-2$ | $0$ |

<!--en:75365b9c-->
- İnceltilmiş ReLU'ların ortalaması $\mathbb{E}[\mathrm{ReLU}(z)] = 0.5$ iken deterministik test ağı $\mathrm{ReLU}(\mathbb{E}[z]) = \mathrm{ReLU}(0) = 0$ verir.

<!--en:552dc9c0-->
::: {.slide title="Üç Satır Kodla Ters Seyreltmeyi Gerçekleştirme"}

<!--en:e0151bb4-->
[Sıfırdan Katman]{.kicker}

<!--en:9cfc761a-->
`dropout_layer(X, dropout)` fonksiyonumuz $[0, 1)$ aralığında düzgün dağılımlı rastgele sayılar çeker, $\ge p$ olan elemanları tutar ve $1 / (1 - p)$ ile yeniden ölçekler:

<!--en:fedcb087-->
::: {.slide title="Çok Katmanlı Bir MLP'de Seyreltmenin Konumu"}

<!--en:beee0837-->
[Mimari ve Mod Geçişi]{.kicker}

<!--en:75453b18-->
Seyreltmeyi her gizli katmanın ReLU aktivasyonundan hemen sonraya yerleştiririz; **yalnızca eğitim sırasında** etkindir ve doğrulama/çıkarım sırasında atlanır:

<!--en:f920b335-->
- **İki gizli katmanlı Fashion-MNIST MLP:** $784 \to 256 \to 256 \to 10$ ($269{,}322$ parametre, He ilklemesiyle).

<!--en:4ee54bf3-->
- **Katman bazlı seyreltme çizelgesi:** Ham öznitelik sinyalini korumak için girdiye yakın yerde daha düşük seyreltme (`dropout_1 = 0.2`); birlikte uyum riskinin en yüksek olduğu daha derin katmanda daha güçlü seyreltme (`dropout_2 = 0.5`).

<!--en:3d66c908-->
- **Kendiliğinden maskelenen geri geçiş:** $h_j' = \frac{\xi_j}{1 - p}h_j$ olduğundan otomatik türev alma düşürülen birimlerden geçen gradyanları $0$ ile, korunan birimlerden geçenleri $\frac{1}{1 - p}$ ile çarpar.

<!--en:dc3fb122-->
::: {.slide title="DropoutMLPScratch Modelini Tanımlama ve Eğitme"}

<!--en:f6f46dbb-->
[Sıfırdan Model]{.kicker}

<!--en:9676c0e6-->
`DropoutMLPScratch` içinde her `dropout_layer` çağrısını çerçevenin eğitim modu bayrağıyla koruruz:

<!--en:b32bb124-->
::: {.slide title="Tam Fashion-MNIST Üzerinde 20 Dönemlik Eğitim Eğrisi"}

<!--en:0b6411a5-->
[Tam Veri Kümesi Kıyaslaması]{.kicker}

<!--en:af67f020-->
Tüm $60{,}000$ görüntü üzerinde `DropoutMLPScratch` modelini $20$ dönem eğitmek $\sim 87\%$ doğrulama doğruluğuna ulaşır:

<!--en:0523388a-->
- **Başlarda eğitim kaybı neden doğrulama kaybının *üzerindedir*:** `train_loss` gürültülü ve inceltilmiş ağlar ($p_1 = 0.2, p_2 = 0.5$) üzerinde değerlendirilirken `val_loss` temiz ve maskesiz topluluk yaklaşıklamasını kullanır.

<!--en:a6022661-->
- **$60{,}000$ temiz görüntüde çok az aşırı öğrenme:** $20$ dönem boyunca düzenlileştirilmemiş bir MLP bile tam veri kümesinde neredeyse hiç aşırı öğrenme yapmaz; seyreltmenin gerçek gücünü görmek için bir sonraki adımda etiket gürültüsü altında sınama yapılır.

<!--en:5262f50c-->
::: {.slide title="Çerçevenin Dropout Katmanlarıyla Özlü Gerçekleştirim"}

<!--en:05952cca-->
[Üst Düzey API]{.kicker}

<!--en:2d4e70db-->
Çerçevenin `Sequential` kapsayıcıları her `ReLU` katmanından sonraya `Dropout(p)` modüllerini yerleştirir ve `Trainer` içinde `train` ile `eval` modları arasında maskeleri kendiliğinden açıp kapatır:

<!--en:0933aeea-->
::: {.slide title="%40 Etiket Bozulması Altında Ezberlemeyle Mücadele"}

<!--en:9c425cb9-->
[Etiket Gürültüsü Stres Testi]{.kicker}

<!--en:b5b23e5d-->
Etiketlerin $40\%$ kadarının yeniden çekildiği ($\sim 36\%$ yanlış) $1{,}000$ görüntülük kıyaslamada `DropoutMLP` modeli $p = 0$ ve $p = 0.5$ ile $200$ dönem boyunca eğitilir:

<!--en:ec5ac706-->
- **Seyreltme yok ($p = 0$, mavi):** 100. döneme kadar yanlış etiketlerin $100\%$ kadarını ezberler (`C0--`) ve doğrulama doğruluğunu (`C0-`) erken zirvesinden $\sim 10$ puan aşağı çeker.

<!--en:fdefe227-->
- **Seyreltme ile ($p = 0.5$, turuncu):** Yanlış etiket ezberlemesini yavaşlatır (`C1--`, 200. dönemde $70$–$85\%$ yeniden üretilir ve yükselmeyi sürdürür) ve doğrulama doğruluğunu (`C1-`) **3 ile 6 yüzdelik puan daha yukarıda** tamamlar.

<!--en:0821d58e-->
::: {.slide title="Seyreltmenin Tamamlayıcı Üç Yorumu"}

<!--en:2d703e6e-->
[Kuramsal Bakış Açıları]{.kicker}

<!--en:1ef0f1c3-->
- **Uyarlamalı gürültü düzenlileştirmesi:** $\mathrm{Var}[h_j'] = \frac{p}{1-p}h_j^2$ çarpımsal varyansı katarak yüksek enerjili öznitelik ağırlıklarını $\propto \frac{p}{1-p}x_j^2 w_j^2$ oranında cezalandırır.

<!--en:6901205e-->
- **Birlikte uyumu önleme (Hinton vd.):** Herhangi bir birim çifti $(1 - p)^2$ olasılıkla ($p = 0.5$ için $25\%$) bir arada görünür ve gürültülü etiketlerde kırılgan çok birimli işbirliklerini bozar.

<!--en:0bb787ad-->
- **Örtük alt ağ topluluğu:** İnceltilmiş $2^h$ alt ağ arasında ağırlıkları paylaşır (2 katmanlı MLP modelimizde $2^{512} \approx 10^{154}$ maske).

<!--en:1ed0b0a3-->
::: {.slide title="Seyreltme Ne Zaman Kullanılmalı ve Ne Zaman Kaçınılmalı?"}

<!--en:57bd6a5d-->
[Modern Mühendislik İlkeleri]{.kicker}

<!--en:69ef322e-->
- **Küçük/gürültülü verilerde yoğun katmanlar ($p \in [0.2, 0.5]$):** Birçok dönem boyunca yüksek $p/n$ oranı güçlü birlikte uyum riski yaratır.

<!--en:e85e86fe-->
- **Çok dönemli Transformer'lar ($p \approx 0.1$) ile tek dönemli LLM'ler ($p = 0.0$):** Trilyonlarca belirteç üzerinde tek geçişli ön eğitim her adımda yeni veri gördüğünden dönem ezberlemesi birikemez.

<!--en:f5039e95-->
- **BatchNorm katmanının hemen önünden kaçının ($p = 0.0$):** Eğitimdeki $\frac{1}{1-p}$ ikinci moment şişmesi, BatchNorm'un hareketli istatistiklerinde eğitim/test varyans kaymasına yol açar (Li vd., 2019).

<!--en:b7ce1573-->
::: {.slide title="Kavram Kontrolü: Ters Seyreltme, Ortak Birimler ve Varyans"}

<!--en:ffcb46a8-->
[Kavram Kontrolü]{.kicker}

<!--en:79ad73f0-->
Seyreltme matematiğine ve sistem davranışına hakimiyetinizi sınayın:

<!--en:847acf37-->
1. **Aşırı seyreltme ($p = 0.8$):** Bir gizli birimin aktivasyonu $h_j = 1.0$ ise ve $p = 0.8$ ile ters seyreltme uygularsak korunan bir birim hangi değeri alır, ayrıca $\mathbb{E}[h_j']$ ve $\mathrm{Var}[h_j']$ değerleri nedir?

<!--en:31170022-->
2. **İkili birlikte uyum olasılığı:** $p = 0.5$ ile 256 birimli bir gizli katmanda örnek başına ortalama kaç birim korunur ve belirli üç ortak birim $(j_1, j_2, j_3)$ eğitim adımlarının hangi kesrinde *hep birlikte* etkin olur?

<!--en:f60f0533-->
3. **Test zamanında seyreltmeyi kapatmayı unutmak:** Doğrulama sırasında modeli yanlışlıkla eğitim modunda bırakırsanız hangi belirtiler ortaya çıkar?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:fac36778-->
1. **$p = 0.8$ düzeyinde:** Korunanlar $1 / (1 - 0.8) = 5.0$ değerine ölçeklenir ($20\%$ sıklıkta gerçekleşir). Ortalama $\mathbb{E}[h_j'] = 0.2 \times 5.0 = 1.0$, varyans ise $\mathrm{Var}[h_j'] = \frac{0.8}{0.2}(1.0)^2 = 4.0$ olur (standart sapma $2.0 = 2|h_j|$).

<!--en:a2538629-->
2. **Ortak birimlerin korunması:** Ortalamada $256 \times 0.5 = 128$ birim korunur ve herhangi bir $(j_1, j_2, j_3)$ üçlüsü adımların yalnızca $(1 - 0.5)^3 = 1/8 = 12.5\%$ kadarında birlikte görünür.

<!--en:de046b62-->
3. **Test zamanı hatası:** Doğrulama tahminleri çağrılar arasında deterministik olmaktan çıkar ve ($T \ge 20$ Monte Carlo geçişi üzerinden ortalaması alınmadıkça) daha düşük tek geçiş doğruluğu sergiler.

<!--en:fdbcfd4c-->
::: {.slide title="Özet: Seyreltme Düzenlileştirmesi"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:f2929934-->
- **Yansız ters maske:** $h_j' = \frac{\xi_j h_j}{1 - p}$ eğitim sırasında $\mathbb{E}[h_j'] = h_j$ eşitliğini korur; böylece test zamanı ağı tamamen ölçeksiz ($h_j' = h_j$) çalışır.

<!--en:dcaa35e8-->
- **Uyarlamalı düzenlileştirme:** Doğrusal katmanlarda enerji ağırlıklı bir $\ell_2$ cezası gibi davranan $\mathrm{Var}[h_j'] = \frac{p}{1-p}h_j^2$ çarpımsal varyansını katar.

<!--en:13511773-->
- **Deneysel etki:** $40\%$ oranında bozulmuş Fashion-MNIST ($n = 1{,}000$) üzerinde $p = 0.5$, yanlış etiket ezberlemesini yavaşlatır ve doğrulama doğruluğunu $3$–$6$ yüzdelik puan yükseltir.
