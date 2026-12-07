<!--en:8b5b7d76-->
# Kaggle Üzerinde Konut Fiyatlarını Tahmin Etme

<!--en:86972bcd-->
Fashion-MNIST gibi temiz görüntü kıyaslamaları $[0, 1]$ aralığında düzgün piksel ızgaralarıyla ve sıfır eksik değerle gelir. Gerçek dünyadaki tablosal veriler nadiren bu kadar düzenli görünür. Bölümün bu bitirme uygulamasında :citet:`De-Cock.2011` tarafından Ames, Iowa konut satışlarından (2006–2010) derlenen Kaggle [House Prices: Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) yarışmasını ele alıyoruz: ölçekleri beş büyüklük mertebesine yayılan ve $19$ sütunda eksik elemanlar barındıran $79$ türdeş olmayan sayısal ve kategorik nitelikle betimlenmiş $1{,}460$ etiketli eğitim konutu ve $1{,}459$ etiketsiz test konutu.

<!--en:143bd6dc-->
Bu uçtan uca tablosal iş hattı üzerinde çalışmak :numref:`chap_preliminaries` ile :numref:`chap_perceptrons` arasındaki araçları bir araya getirir: veri sızıntısı olmadan `pandas` ön işlemesi, logaritmik hedef dönüşümü, paylaşılan katlar üzerinde $K$ katlı çapraz doğrulama, doğrusal regresyon temel modelleri ve ağırlık sönümüyle düzenlileştirilmiş He ilklemesiyle ilklenmiş MLP'ler.

<!--en:0b0e4c29-->
## Veri Kümesi ve Log-RMSE Ölçütü

<!--en:1ccd247b-->
Eğitim ve test CSV dosyalarını `d2l.download` aracılığıyla indirip önbelleğe alıyor ve `pandas` DataFrame tablolarına (:numref:`sec_pandas`) yüklüyoruz:

<!--en:ea077454-->
`read_house_prices()` çağrısı iki tabloyu `raw_train` ve `raw_test` içine yükler; şekilleri $81$ sütun (`SalePrice` dahil) boyunca $1{,}460$ eğitim konutunu ve $80$ sütun boyunca $1{,}459$ test konutunu doğrular:

<!--en:7140d33c-->
`raw_train` tablosunun baştaki ve sondaki birkaç sütunu boyunca ilk dört satırı incelemek; tam sayı kodlarının (`Id`, `MSSubClass`), dizgi kategorilerinin (`MSZoning`, `SaleType`, `SaleCondition`), sürekli ölçümlerin (`LotFrontage`) ve dolar cinsinden `SalePrice` hedefinin temsili bir karışımını gösterir:

<!--en:2f10f892-->
Bilgi taşımayan `Id` satır indisi atıldıktan sonra kalan $79$ yordayıcı niteliğin $36$ tanesi sayı, $43$ tanesi ise dizgi olarak saklanır ve eksik değerler çoğunlukla bir özelliğin yokluğunu kodlar (yüzme havuzu olmayan evler için `PoolQC = NaN` gibi).

<!--en:983b377c-->
Konut fiyatları $\$34{,}900$ ile $\$755{,}000$ arasında değiştiğinden $\$50{,}000$ tutarındaki bir hata başlangıç seviyesi bir evde yıkıcı iken büyük bir malikanede ılımlıdır. Bu nedenle Kaggle tahminleri fiyatların *logaritmalarının* karekök ortalama karesel hatası üzerinden *göreli* doğrulukla puanlar:

<!--en:7d17b4be-->
Küçük $\delta = |\log \hat{y} - \log y|$ için $\hat{y}/y = e^{\pm \delta} \approx 1 \pm \delta$ olduğundan $0.135$ değerindeki bir log-RMSE kabaca $13.5\%$ tipik yüzdelik hataya karşılık gelir. Modellerimizi karesel hata kaybı altında $\log y$ tahmin etmek üzere eğiterek doğrudan yarışma ölçütünün karesini optimize ederiz.

<!--en:89c3dba3-->
## Sızıntısız Ön İşleme

<!--en:01737d51-->
Ham DataFrame tablolarını float32 öznitelik matrislerine dönüştürmek, aşağıdaki `preprocess(train, *others)` içinde gerçekleştirilen dikkatli dört adım gerektirir:

<!--en:9c8615c1-->
1. **Sayısal kategori kodlarını dizgiye dönüştürün:** `MSSubClass` konut tiplerini (1 katlı, 2 katlı, dubleks) adlandırmak için sayılar ($20, 60, 90, \ldots$) kullanır; bunu `str` türüne dönüştürmek modelin $90$ kodunu $20$ kodunun doğrusal bir katı olarak ele almasını önler.

<!--en:1412fb40-->
2. **Sayısal öznitelikleri yalnızca *eğitim kümesi* istatistikleriyle standartlaştırın:** $\mu$ ortalamalarını ve $s$ standart sapmalarını yalnızca `train` üzerinde hesaplayıp $(x - \mu)/s$ dönüşümünü hem eğitim hem de doğrulama/test tablolarına uygulamak, doğrulama veya test satırlarından *veri sızıntısını* önlerken tüm sayısal öznitelikleri SGD ve ağırlık sönümü için birim ölçeğe getirir.

<!--en:0ec41510-->
3. **Eksik sayısal değerleri $0$ (eğitim ortalaması) ile doldurun:** Standartlaştırılmış `NaN` elemanlarını `0` ile doldurmak eksik sayısal ölçümleri kendi eğitim kümesi ortalamalarıyla değiştirir (:exref:`ex_kaggle-house-mean-imputation` numaralı alıştırma).

<!--en:a86c491c-->
4. **Kategorik değişkenlere one-hot kodlama uygulayın (`pd.get_dummies(..., dummy_na=True)`):** Her kategorik sütunu ikili göstergelere (`NaN` için açık bir gösterge dahil) genişletir ve `reindex(..., fill_value=0)` aracılığıyla doğrulama/test sütunlarını eğitim sütunu dağarcığıyla birebir hizalar:

<!--en:668e94f2-->
Tam yarışma tabloları üzerinde `preprocess(raw_train, raw_test)` çalıştırmak, $79$ ham niteliği ev başına $345$ öznitelikli ve hizalanmış `float32` `X_train` ile `X_test` tasarım matrislerine genişletir:

<!--en:27200e13-->
Son olarak `KaggleHouse(d2l.DataModule)`, ağın 1. adımdan itibaren doğru taban çizgisinden başlaması için $\log(\textrm{SalePrice})$ değerinden eğitim bölünmesinin ortalama log fiyatı `self.offset` ($\approx 12.02$) değerini çıkararak `preprocess` fonksiyonunu logaritmik hedef ortalamayla eşleştirir (:exref:`ex_kaggle-house-scaling` numaralı alıştırma):

<!--en:d2c4dcfb-->
## $K$ Katlı Çapraz Doğrulama ile Model Seçimi

<!--en:ad827284-->
### Paylaşılan 5 Katlı Bölünmeler ve Doğrusal Temel Model

<!--en:cf5af55f-->
Yalnızca $1{,}460$ etiketli ev varken tek bir $20\%$ doğrulama bölünmesinin ($292$ ev) log-RMSE cinsinden kattan kata standart hatası yüzde birkaç düzeyindedir. `k_fold_data(raw, k)` yardımcımız `raw` tablosunu $K$ rastgele kata böler ve doğrulama katları eğitim öznitelik istatistiklerine hiçbir zaman sızmasın diye her tur için ayrı bir `KaggleHouse` veri modülü kurar:

<!--en:0b94ae91-->
Önceden kurulmuş `folds` listesi ve bir `make_model` model üreticisi verildiğinde `k_fold`, her kat üzerinde `max_epochs` dönem boyunca yeni bir model eğitir, tek dönemlik dalgalanmayı sönümlemek için karekök almadan önce karesel kaybın son beş döneminin ortalamasını alır ve tüm katlar üzerinden ortalama eğitim ile doğrulama log-RMSE değerlerini yazdırır:

<!--en:09de5faa-->
Şimdi aşağıdaki her aday model birebir aynı beş eğitim ve doğrulama bölünmesi üzerinde değerlendirilsin diye paylaşılan 5 katlı `folds` bölümlememizi bir kez üretiyoruz:

<!--en:002090af-->
İlk olarak `d2l.LinearRegression` temel modelimiz için `make_linear` fonksiyonunu tanımlayalım ($100$ dönem, yığın büyüklüğü $64$, öğrenme oranı $\eta = 0.02$):

<!--en:26abd8a1-->
`k_fold(folds, make_linear)` çalıştırmak düzenlileştirilmemiş doğrusal temel modeli beş katın tamamında eğitir ve eğitim ile doğrulama log-RMSE vektörlerini `linear` içine kaydeder:

<!--en:93525c5e-->
Doğrusal temel model $\sim 0.11$ eğitim log-RMSE değerine karşılık $\sim 0.15$ ($\sim 15\%$ tipik fiyat hatası) 5 katlı doğrulama log-RMSE değerine ulaşır.

<!--en:da553caa-->
### Ağırlık Sönümlü Bir MLP

<!--en:7d395a05-->
Şimdi `HouseMLP` modelini kuralım: $64$ ReLU birimli ($\sim 22{,}000$ parametre veya bir kattaki eğitim evi başına $\sim 19$ parametre), He ilklemesiyle ilklenmiş ağırlıklara ve yalnızca ağırlık matrislerine uygulanan (ek girdiler hariç) `wd` $\ell_2$ ağırlık sönümüne sahip tek gizli katmanlı bir MLP:

<!--en:7d0a3ca9-->
Şimdi paylaşılan 5 katlı `folds` bölünmelerimiz üzerinde `wd` değerini `wds = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]` boyunca tarıyor ve ortalama eğitim ile doğrulama RMSE değerlerini doğrusal temel modele karşı çiziyoruz:

<!--en:8fa8c6bb-->
En düşük 5 katlı ortalama doğrulama RMSE değerine sahip `best` ağırlık sönümünü seçerek kat örnekleme gürültüsünün birbirini götürdüğü `mlp[best][1] - linear[1]` eşleştirilmiş kat bazlı farkını da inceleyebiliriz:

<!--en:2889386f-->
Çapraz doğrulama eğrisi ders kitabı niteliğinde bir U biçimi çizer: zayıf ağırlık sönümü (`wd = 0.001`) eğitim katlarında aşırı öğrenme yapar (eğitim RMSE $\sim 0.09$, doğrulama RMSE $\sim 0.15$–$0.18$; doğrusal regresyondan kötü), orta düzey ağırlık sönümü (`wd = 0.03` veya `0.1`) doğrulama RMSE $\sim 0.13$–$0.14$ değerinde en uygun noktayı yakalar (çoğu katta doğrusal temel modeli geçer) ve aşırı sönüm (`wd = 0.3`) eksik öğrenmeye yol açar.

<!--en:6de16f63-->
## Tahminleri Gönderme

<!--en:9c921ce6-->
5 katlı çapraz doğrulamayla seçilen kazanan `best` ağırlık sönümüyle `HouseMLP` modelini tüm $1{,}460$ etiketli ev üzerinde yeniden eğitir (veya 5 kat modelini topluluk haline getiririz; bkz. :exref:`ex_kaggle-house-fold-ensemble` numaralı alıştırma), eğitim ortalama log fiyatı `data.offset` değerini geri ekler, üstel alarak dolar tahminlerine dönüştürür ve `submission.csv` dosyasını kaydederiz:

<!--en:30ac03ff-->
## Özet

<!--en:a3455337-->
Gerçek dünyadaki tablosal regresyon disiplinli ve sızıntısız ön işlemeye dayanır: keyfi satır tanımlayıcılarını atmak, sayısal kategori kodlarını dizgiye dönüştürmek, eksik elemanları sıfırla doldurmadan önce sayısal sütunları eğitim bölünmesinin ortalama ve standart sapmalarıyla standartlaştırmak, kategorik değişkenleri açık bir eksiklik göstergesiyle one-hot kodlamak ve log dönüşümlü hedefleri eğitim ortalaması etrafında ortalamak. Tüm aday modelleri her biri kendi dört eğitim katı üzerinde kendi ön işleyicisini yeniden uyduran aynı $K = 5$ çapraz doğrulama katında değerlendirmek, modelleri başa baş karşılaştırırken kat örnekleme gürültüsünü ortadan kaldırır. Ames Konut verisinde $\ell_2$ ağırlık sönümünü ayarlamak 22 000 parametreli bir ReLU MLP'yi aşırı öğrenmeden ($\sim 0.15$–$0.18$ log-RMSE) doğrusal temel modelin ($\sim 0.15$) ötesine, $\sim 0.13$–$0.14$ log-RMSE düzeyine taşır; bununla birlikte türdeş olmayan tablosal özniteliklerde gradyan artırmalı karar ağaçları güçlü bir rakip olmayı sürdürür (:exref:`ex_kaggle-house-trees` numaralı alıştırma).

<!--en:2294243a-->
## Alıştırmalar

<!--en:7d839c80-->
1. [code] **Ortalama ile doldurma.** `preprocess`, her eksik sayısal değeri kendi sütununun eğitim kümesi ortalamasıyla değiştirir. `dummy_na=True` ile yaptığı `pd.get_dummies` çağrısı ayrıca her kategorik öznitelik için bir eksik değer göstergesi sütunu ekler.
    1. Bu veri kümesinde eksikliği satış fiyatına göre rastgele olmayan bir sayısal öznitelik belirleyin.
    1. Tek başına ortalama ile doldurmanın bu öznitelik için hangi yanlılığı getireceğini ve etkilenen evlerde tahminleri hangi yöne kaydıracağını açıklayın. Ardından `preprocess` fonksiyonunun halihazırda oluşturduğu gösterge sütunlarının doğrusal bir modelin bu yanlılığı gidermesini sağlayıp sağlamadığını belirleyin.
    1. Ortalama ile doldurmayı medyan ile doldurmayla değiştirin ve doldurulan her öznitelik için ayrıca ikili bir eksiklik göstergesi sütunu ekleyin. Üç türevin çapraz doğrulanmış hatalarını karşılaştırın.

    *Kaggle Learn,
    [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning),
    Alıştırma 2'den uyarlanmıştır.*
   :exlabel:`ex_kaggle-house-mean-imputation`

<!--en:0395dfd0-->
1. [code] **Öznitelikleri ve hedefi ölçekleme.** `preprocess` içinden standartlaştırmayı kaldırın. `fillna(0)` yalnızca standartlaştırılmış sütunlarda sütun ortalamasını atadığından, eksik sayısal değerleri bunun yerine doğrudan eğitim kümesi sütun ortalamalarıyla doldurun.
    1. Doğrusal modelin çapraz doğrulamasını bölümdeki $0.02$ öğrenme oranında yeniden çalıştırın ve eğitim kaybını betimleyin.
    1. Standartlaştırılmamış doğrusal modelin ıraksamadan eğitildiği en büyük öğrenme oranını on kat aralığında bulun. $100$ dönem sonraki çapraz doğrulanmış hatasını standartlaştırılmış iş hattının hatasıyla karşılaştırın ve her iki gözlemi de açıklayın.
    1. Standartlaştırmayı geri yükleyin ama ortalamalarını çıkarmadan log fiyatlar üzerinde eğitim yapın. $100$ dönem sonraki çapraz doğrulanmış hatayı ortalanmış hedeflerinkiyle karşılaştırın ve farkı açıklayın.
    1. Bölümdeki iş hattıyla her dönemden sonra doğrusal modelin doğrulama RMSE değerini ve doğrulama katındaki artıklarının ortalamasını kaydedin. RMSE değerinin sıçradığı dönemlerde ne hareket etmiştir? Her evin 1'e eşit tam 44 one-hot özniteliği vardır (ek girdiyi de sayarsak 1'e eşit 45 girdi). Bir SGD adımının ortalama tahmini neden tek bir ağırlığı değiştirdiğinden daha fazla değiştirdiğini açıklayın ve öğrenme oranını yarıya indirmenin sıçramaları giderip gidermediğini kontrol edin.
   :exlabel:`ex_kaggle-house-scaling`

<!--en:1aea780b-->
1. [code] **Gradyan artırmalı ağaçlar.** Bunun gibi tablosal verilerde karar ağacı toplulukları çoğunlukla sinir ağlarından daha iyi tahmin yapar :cite:`Grinsztajn.Oyallon.Varoquaux.2022,Shwartz-Ziv.Armon.2022`. `folds` içindeki her katın eğitim satırlarına ait ortalanmış log fiyatlara bir gradyan artırmalı ağaç modeli (örneğin scikit-learn içindeki `GradientBoostingRegressor` ya da kuruluysa XGBoost veya LightGBM) uydurun ve her katta doğrulama RMSE değerini hesaplayın. Ortalamayı bu bölümdeki modellerin sonuçlarıyla karşılaştırın. Verinin hangi özellikleri ağaçların lehinedir?
   :exlabel:`ex_kaggle-house-trees`

<!--en:592d3903-->
1. [code] **Hedef sızıntısı.** Yalnızca tahmin edilen olaydan sonra veya o olay nedeniyle kaydedilen bir öznitelik, devreye alınmış bir modele hiçbir yarar sağlamadan doğrulama puanlarını şişirir.
    1. Bu veri kümesinde makul biçimde ancak satıştan sonra doldurulabilecek en az bir ham öznitelik belirleyin ve çapraz doğrulamanın bu sorunu neden yakalayamadığını açıklayın.
    1. Mekanizmayı deneysel olarak doğrulayın: log satış fiyatı artı küçük bir Gauss gürültüsüne eşit yapay bir öznitelik ekleyin, çapraz doğrulamayı yeniden çalıştırın ve doğrulama RMSE değerindeki değişimi raporlayın.

    *Kaggle Learn,
    [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning),
    Alıştırma 7'den uyarlanmıştır.*

<!--en:c82b598b-->
1. [code] **Kat topluluğu ile yeniden eğitim karşılaştırması.** :numref:`subsec_kaggle_submission` seçilen MLP modelini tüm evler üzerinde yeniden eğitir. Alternatif olarak çapraz doğrulama sırasında eğitilen beş modelin her biri kendi turunun ön işlemesiyle test evleri için tahmin üretebilir ve log-fiyat tahminlerinin ortalaması alınabilir.
    1. Bu kat topluluğunu gerçekleştirin ve hem onun tahminlerini hem de yeniden eğitilen modelin tahminlerini gönderin. İki liderlik tablosu puanını birbiriyle ve çapraz doğrulanmış RMSE ile karşılaştırın.
    1. Topluluktaki her model evlerin beşte dördü üzerinde eğitilmiştir. Topluluk buna rağmen neden tüm evler üzerinde yeniden eğitilen modelden daha iyi tahmin yapabilir?
    1. Yeniden eğitilen modelin eğitim hatasının neden çapraz doğrulanmış tahminin yerine geçemeyeceğini açıklayın.
   :exlabel:`ex_kaggle-house-fold-ensemble`

<!--en:625aa578-->
1. [code] **Hedef kodlama.** ● *Hedef kodlama*, kategorik bir sütunun her kategorisini o kategorideki eğitim satırlarının ortalama log satış fiyatıyla değiştirir; böylece öznitelik `preprocess` fonksiyonunun oluşturduğu kategori başına bir sütun yerine tek bir sütun kaplar.
    1. Ondan fazla kategoriye sahip her kategorik sütunu one-hot kodlamak yerine her katın eğitim satırlarından kategori ortalamalarını hesaplayarak hedef kodlamayla kodlayın. Bu satırlarda hiç geçmeyen bir kategoriye genel ortalamayı verin ve kodlanan sütunları tıpkı sayısal öznitelikler gibi standartlaştırın. Çapraz doğrulanmış hatayı one-hot kodlamanın hatasıyla karşılaştırın.
    1. Yukarıdaki kodlama her eğitim satırının değerini o satırın kendi etiketini de içeren bir ortalamadan hesaplar. Bunun yerine eğitim satırlarını kat dışı kodlayın: her katın eğitim satırlarını beş parçaya bölün ve her parçayı diğer dört parçadan hesaplanan kategori ortalamalarıyla kodlayın. Çapraz doğrulanmış hatayı örneklem içi kodlamanın hatasıyla karşılaştırın ve bir kategorinin büyüklüğünün iki kodlama arasındaki farkı nasıl etkilediğini açıklayın.

<!--en:8f418750-->
1. **Geometrik ortalama alma.** ● Bir evin $z_1, \ldots, z_K$ log fiyatlarını tahmin eden $K$ modelden oluşan bir topluluk, üstel almadan önce bunların ortalamasını alabilir; bu işlem fiyat uzayında geometrik ortalamaya karşılık gelir.
    1. $\exp\bigl(\frac{1}{K}\sum_{k=1}^K z_k\bigr)$ ifadesini fiyat uzayındaki $\frac{1}{K}\sum_{k=1}^K e^{z_k}$ ortalamasıyla karşılaştırın. İkisinden hangisinin diğerini hiçbir zaman aşmadığını gösterin ve ne zaman çakıştıklarını belirtin.
    1. Evin gerçek log fiyatı $\log y$ olsun. Log uzayındaki ortalamanın şu eşitsizliği sağladığını gösterin:

       $$\Bigl(\log y - \frac{1}{K}\sum_{k=1}^K z_k\Bigr)^2 \leq \frac{1}{K}\sum_{k=1}^K \left(\log y - z_k\right)^2.$$

       Fiyat uzayı ortalamasının logaritmasının tüm $z_1, \ldots, z_K$ tahminleri için aynı sınırı sağlayıp sağlamadığını belirleyin.

<!--en:5c2a5e24-->
[Tartışmalar](https://d2l.discourse.group/t/106)

<!--en:cdb2dfd6-->
[Tartışmalar](https://d2l.discourse.group/t/107)

<!--en:4deadd74-->
[Tartışmalar](https://d2l.discourse.group/t/237)

<!--en:80443f51-->
[Tartışmalar](https://d2l.discourse.group/t/17988)

<!--en:4de4134e-->
Kaggle Üzerinde Konut Fiyatlarını Tahmin Etme: Uçtan Uca Tablosal Makine Öğrenmesi<br>**log-RMSE ölçütü · sızıntısız ön işleme · paylaşılan 5 katlı çapraz doğrulama · ağırlık sönümlü MLP · gönderim**

<!--en:9f443437-->
::: {.slide title="Temiz Görüntü Izgaralarından Dağınık Tablosal Veriye"}

<!--en:f17369c6-->
[Bitirme Uygulaması Zorluğu]{.kicker}

<!--en:47da4bd0-->
- **Kıt ve türdeş olmayan veri:** $79$ karma sütun boyunca (`MSSubClass` dönüştürüldükten sonra $10^0$–$10^5$ aralığına yayılan $35$ sayısal ve $44$ kategorik sütun; $19$ sütunda `NaN`) yalnızca $1{,}460$ etiketli Ames evi ($+1{,}459$ test evi).

<!--en:d987567b-->
- **Göreli değerlendirme ölçütü:** Satış fiyatları $\$34.9\textrm{k}$–$\$755\textrm{k}$ aralığına ($22\times$ genişlik) yayılır ve **log-RMSE** ile puanlanır.

<!--en:95acc75a-->
- **Aşırı öğrenme riski (ev başına $\sim 19$ parametre):** One-hot ile genişletilmiş $345$ öznitelikte sızıntısız ön işleme, 5 katlı çapraz doğrulama ve $\ell_2$ ağırlık sönümü şarttır.

<!--en:8d47fe5d-->
::: {.slide title="Ham Ames Konut Tablosunu İnceleme"}

<!--en:7bfee4f9-->
[Ham Veri Yapısı]{.kicker}

<!--en:607cfb81-->
CSV tablolarını `read_house_prices()` ile yüklemek $1{,}460 \times 81$ eğitim satırını (`Id`, $79$ öznitelik, `SalePrice`) ve $1{,}459 \times 80$ test satırını ortaya çıkarır:

<!--en:69a6a794-->
- **Sayısal ile gizlenmiş kategorik kodlar:** `LotFrontage` fit cinsinden fiziksel bir uzunluktur ($259$ `NaN` satırlı), oysa `MSSubClass` konut stilini (1 katlı, 2 katlı, dubleks) kodlamak için tam sayılar ($20, 60, 90, \ldots$) kullanır ve `str` türüne dönüştürülmelidir.

<!--en:bafe2bf8-->
- **Bilgi taşıyan eksiklik:** Pek çok kategorik nitelikte (`PoolQC` veya `Alley` gibi) `NaN` bir kayıt hatası değildir; havuzun veya arka sokağın fiziksel yokluğunu kodlar.

<!--en:c2c492a8-->
- **Satır tanımlayıcısı tuzağı:** `Id` sütunu ($1, 2, \ldots, 1460$) sıfır yordayıcı sinyal taşır ve modelin satır indislerini ezberleyememesi için eğitimden önce atılmalıdır.

<!--en:3d1d6b06-->
::: {.slide title="Kaggle Neden Dolar RMSE Yerine Log-RMSE Puanlar?"}

<!--en:802cbaba-->
[Yarışma Ölçütü]{.kicker}

<!--en:db193024-->
- **Yüzdelik hata yorumu:** $\log(\hat{y}/y) \approx (\hat{y} - y)/y$ olduğundan $0.135$ değerindeki bir log-RMSE, tahminlerin tüm fiyat dilimlerinde tipik olarak gerçek fiyatın $e^{\pm 0.135} \approx \pm 14\%$ aralığında kaldığı anlamına gelir.

<!--en:b0cc2d46-->
- **Doğrudan kayıp uyumu:** Ortalama karesel hata altında $z_i = \log y_i$ tahmin etmek doğrudan yarışma ölçütünün tam karesini optimize eder.

<!--en:e396d7cc-->
::: {.slide title="Adım 1 ve 2: Standartlaştırma ve Ortalama ile Doldurma"}

<!--en:e60639a6-->
[Sızıntısız Ön İşleme]{.kicker}

<!--en:66f52119-->
- **Birim varyans ölçeklemesi:** Her sayısal özniteliği sıfır ortalama ve birim varyansa standartlaştırmak tüm $w_j$ ağırlıklarını $\frac{\lambda}{2}\|\mathbf{W}\|_{\textrm{F}}^2$ altında eşit zemine oturtur.

<!--en:6ad23529-->
- **Sıfırla doldurma ortalama ile doldurmaya eşittir:** $\hat{\mu}_j, \hat{s}_j$ ile standartlaştırdıktan sonra eksik elemanları değiştirmek (`fillna(0)`), sızıntı olmadan tam eğitim kümesi ortalamasını atar.

<!--en:ab0607e1-->
::: {.slide title="Adım 3 ve 4: Eksiklik Sütunuyla One-Hot Kodlama"}

<!--en:e60639a6-2-->
[Sızıntısız Ön İşleme]{.kicker}

<!--en:a52d5912-->
- **Bilgi taşıyan `NaN` değerlerini koruma:** `pd.get_dummies(df, dummy_na=True)` gözlenen her kategori için ikili gösterge sütunları ve ek olarak açık bir `_nan` sütunu oluşturur (örneğin havuzsuz evler için `PoolQC_nan = 1`).

<!--en:728baa2e-->
- **Dağarcık hizalama (`reindex`):** `train` içinde hiç görülmemiş her test kümesi kategorisi atılır ve `test` içinde bulunmayan her `train` kategorisi $0$ ile doldurulur (`reindex(columns=train_cols, fill_value=0)`).

<!--en:7361cd56-->
::: {.slide title="Eksiksiz Sızıntısız Ön İşleme Hattı"}

<!--en:99e67f6c-->
[Ön İşleme Kodu]{.kicker}

<!--en:0a7f1905-->
Dört adımın tümü yalnızca `train` üzerinde kurulur ve `*others` (`val` veya `test`) tablolarını birebir aynı biçimde dönüştürerek $79$ ham niteliği $345$ `float32` özniteliğe genişletir:

<!--en:f09674d1-->
::: {.slide title="KaggleHouse İçinde Hedef Ortalama"}

<!--en:ce8b981a-->
[Hedef Normalleştirmesi]{.kicker}

<!--en:6aed2a05-->
- **$\log y \approx 12.02$ neden ortalanır?** İlklenmiş bir ağ $0$ yakınında çıktılarla başlar. Hedefler $12.02$ civarında oturursa başlangıçtaki ortalama karesel hata $12^2 = 144$ olur ve ilk dönemleri çıktı ek girdisini kaydırmakla boşa harcar.

<!--en:e4b119f9-->
- **Sıfır ortalamalı hedefler ($y_i - \bar{y}_{\textrm{train}}$):** `self.offset` değerini çıkarmak 0. adım RMSE değerini $\approx 0.40$ düzeyinden başlatır; tahmin zamanında `np.exp(pred + data.offset)` öncesinde `self.offset` değerini geri ekleriz.

<!--en:980c3863-->
::: {.slide title="Sızıntısız Paylaşılan 5 Katlı Çapraz Doğrulama"}

<!--en:984980b5-->
[Model Seçim Protokolü]{.kicker}

<!--en:7b09ca11-->
Yalnızca $1{,}460$ etiketli ev varken tek bir $20\%$ doğrulama bölünmesinin ($292$ ev) log-RMSE cinsinden kattan kata standart hatası yüzde birkaç düzeyindedir ve rakip modeller arasındaki farktan büyüktür.

<!--en:525a5238-->
- **5 katlı bölümleme (`k_fold_data`):** `raw_train` tablosunu bir kez karıştırır ve her biri $292$ evlik $K = 5$ kata böler.

<!--en:afc241b9-->
- **Kata yerel ön işleme:** Her kat kendi `KaggleHouse(train_4_folds, val_1_fold)` örneğini oluşturarak $\hat{\mu}, \hat{s}$, kukla sütunlar ve `offset` değerlerini yalnızca kendi $1{,}168$ eğitim evi üzerinde yeniden hesaplar.

<!--en:91644d16-->
- **Eşleştirilmiş karşılaştırma için paylaşılan katlar:** Her aday modeli *birebir aynı 5 kat* üzerinde değerlendirmek ikili farklar alınırken kat örnekleme gürültüsünü ortadan kaldırır.

<!--en:d2db4767-->
::: {.slide title="Doğrusal Regresyon Temel Modelini Kıyaslama"}

<!--en:74421b4b-->
[Temel Model]{.kicker}

<!--en:53f34ce9-->
Bir MLP ayarlamadan önce $5$ kat boyunca `d2l.LinearRegression` modeli kıyaslanır ($100$ dönem, yığın büyüklüğü $64$, öğrenme oranı $\eta = 0.02$; tek dönemlik SGD gürültüsünü yumuşatmak için son $5$ dönemin ortalaması alınır):

<!--en:58669af3-->
- **Temel model başarımı:** $\sim 0.11$ eğitim log-RMSE ve **$\sim 0.15$ doğrulama log-RMSE** ($\sim 15\%$ tipik fiyat hatası) elde eder; tekil katlar (bir kattaki birkaç aykırı malikane nedeniyle) $\sim 0.12$ ile $\sim 0.19$ arasında değişir.

<!--en:f385900e-->
::: {.slide title="HouseMLP Kurulumu: Ağırlık Sönümlü 64 ReLU Birimi"}

<!--en:8cdff7d2-->
[Düzenlileştirilmiş MLP Mimarisi]{.kicker}

<!--en:aebf22db-->
`HouseMLP` ($345 \to 64 \to 1$, $\sim 22{,}200$ parametre): He ilklemesi, yalnızca ağırlıklarda ağırlık sönümü:

<!--en:8a9eaca4-->
::: {.slide title="Ağırlık Sönümünü Çapraz Doğrulama: Uygulamada U Eğrisi"}

<!--en:cb824272-->
[Hiperparametre Taraması]{.kicker}

<!--en:a3775e69-->
- Paylaşılan $5$ katımız üzerinde `wd` değerini $\{0.001, \ldots, 0.3\}$ kümesinde taramak ders kitabı niteliğinde bir U eğrisi çizer:

<!--en:27e0649d-->
- **Yetersiz düzenlileştirme (`wd = 0.001`):** $1{,}168$ eğitim evinde aşırı öğrenme yapar (eğitim RMSE $\sim 0.09$) ve doğrulama RMSE değerini doğrusal regresyondan daha iyi olmayan $\sim 0.15$–$0.18$ düzeyine iter.

<!--en:eeeacf0d-->
- **En uygun bölge (`wd = 0.03` veya `0.1`):** Ağırlık normlarını sınırlayarak doğrulama RMSE değerini **$\sim 0.13$–$0.15$** düzeyine indirir ve doğrusal temel modeli geçer.

<!--en:1316d320-->
- **Aşırı düzenlileştirme (`wd = 0.3`):** Ağırlıkları fazla sert küçülterek hem eğitim hem doğrulama bölünmelerinde eksik öğrenmeye yol açar ($\sim 0.17$).

<!--en:576b81ad-->
::: {.slide title="Ağırlık Sönümünü Çapraz Doğrulama"}

<!--en:58e1e3ed-->
[Yazdırılan Tarama]{.kicker}

<!--en:c349da10-->
Her ağırlık sönümü için: $5$ kat üzerinden ortalama eğitim ve doğrulama RMSE değeri ile kat bazlı doğrulama RMSE aralığı:

<!--en:f391de69-->
::: {.slide title="Doğrusal Temel Modele Karşı Eşleştirilmiş Kat Bazlı Karşılaştırma"}

<!--en:db51a481-->
[İstatistiksel Doğrulama]{.kicker}

<!--en:b9aa2924-->
Her iki model de birebir aynı $5$ kat üzerinde değerlendirildiği için her katta eşleştirilmiş $\textrm{RMSE}_{\textrm{MLP}} - \textrm{RMSE}_{\textrm{linear}}$ farkını inceleyebiliriz:

<!--en:97193fd9-->
- **Eşleştirmeyle varyans azaltma:** Kattan kata doğrulama RMSE değeri bölünmeler arasında $\pm 0.04$ değişse bile (hangi katın olağandışı lüks satışları dışarıda tuttuğuna bağlı olarak), eşleştirilmiş fark hemen her katta düzenlileştirilmiş MLP lehinedir ve ortalama doğrulama RMSE değerini $\sim 0.006$–$0.014$ düşürür.

<!--en:10a37373-->
- **Tablosal gerçeklik kontrolü:** Düzenlileştirilmiş 64 birimli MLP modelimiz doğrusal regresyonu ortalamada $\sim 0.01$ log-RMSE geçse de türdeş olmayan tablosal verilerde gradyan artırmalı karar ağaçları (XGBoost / LightGBM) çetin rakipler olmayı sürdürür (bkz. alıştırmalar).

<!--en:9cdc40e4-->
::: {.slide title="Tüm 1460 Ev Üzerinde Yeniden Eğitim ve submission.csv Yazımı"}

<!--en:b4b68a78-->
[Nihai Gönderim Hattı]{.kicker}

<!--en:224293f9-->
5 katlı çapraz doğrulama en iyi `best` ağırlık sönümünü seçtikten sonra yeni bir `KaggleHouse(raw_train, raw_test)` ön işleyicisi kurar ve `HouseMLP` modelini **tüm $1{,}460$ etiketli ev** üzerinde $100$ dönem boyunca yeniden eğitiriz:

<!--en:0b4e2d0f-->
- **Ortalamayı geri ekleme ve üstel alma:** Tahmin edilen ortalanmış log fiyatlara `data.offset` değerini geri ekleyip `np.exp(...)` uygulamak, `submission.csv` için log tahminlerini yeniden dolara dönüştürür.

<!--en:6fd28289-->
::: {.slide title="Kavram Kontrolü: Sızıntı, Log-RMSE ve Seçim Yanlılığı"}

<!--en:ffcb46a8-->
[Kavram Kontrolü]{.kicker}

<!--en:2859bf3b-->
Uçtan uca tablosal modelleme bilginizi sınayın:

<!--en:2f8f67a5-->
1. **Log-RMSE ölçütünün göreli doğası:** A Evi $\$100{,}000$ fiyata satılır ve $\$125{,}000$ olarak tahmin edilir; B Evi $\$400{,}000$ fiyata satılır ve $\$500{,}000$ olarak tahmin edilir. Dolar cinsinden karesel hatalarını ve log-fiyat karesel hatalarını karşılaştırın.

<!--en:7d9a3d92-->
2. **İnce veri sızıntısı hatası:** Birinin $5$ çapraz doğrulama katına bölmeden *önce* tüm $1{,}460$ satır üzerinde bir kez `preprocess(raw_train)` çalıştırdığını varsayın. Doğrulama katından eğitime hangi iki istatistik sızar?

<!--en:6aa8cfd3-->
3. **Model seçiminde kazananın laneti:** 5 katımız üzerinde $M$ hiperparametre adayı arasından en düşük doğrulama RMSE değerini seçtiğimizde bu kazanan puan test kümesi RMSE değerinin yansız bir tahmini midir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:775ee339-->
1. **Eşit log hatası:** Dolar cinsinden karesel hatalar $16\times$ farklıdır ($\$25\textrm{k}^2$ karşısında $\$100\textrm{k}^2$), ancak her ikisinde de $\hat{y}/y = 1.25$ oranı bulunduğundan birebir aynı $(\log 1.25)^2 \approx 0.223^2 \approx 0.050$ log karesel hatasını verir.

<!--en:d9ab4df1-->
2. **Sızan istatistikler:** Doğrulama katının öznitelik ortalamaları/standart sapmaları (ölçekleme ve ortalama ile doldurmada kullanılan $\hat{\mu}_j, \hat{s}_j$) ile kategori dağarcığı her eğitim katına sızar.

<!--en:c8a33cbd-->
3. **Aşağı yönlü seçim yanlılığı:** Hayır: $\mathbb{E}[\min_{m=1\dots M} \hat{R}_m] \le \min_m \mathbb{E}[\hat{R}_m]$. $5$ kat üzerinde $M = 6$ adayla iyimser yanlılık çok küçüktür; ancak yüzlerce hiperparametre denemesi boyunca ayrı tutulan bağımsız bir test bölünmesi gerekir.

<!--en:998426d4-->
::: {.slide title="Özet: Kaggle Üzerinde Uçtan Uca Tablosal İş Hattı"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:1d474969-->
| İş hattı aşaması | Gerçekleştirim seçimi | Matematiksel / istatistiksel gerekçe | Önlenen tuzak |

<!--en:a5818245-->
| **Ölçüt ve hedef** | MSE altında $z_i = \log y_i - \bar{z}_{\textrm{train}}$ tahmin et | $\sqrt{\textrm{MSE}(\log y, \log \hat{y})} = \textrm{log-RMSE}$ ($\approx \%$ hata) | Dolar MSE malikanelere aşırı ağırlık verir; ortalanmamış $\log y \approx 12$ 1. dönemi yavaşlatır |

<!--en:3f645e4b-->
| **Tür temizliği** | `Id` sütununu at; `MSSubClass` sütununu `str` yap | Satır kimlikleri keyfidir; sayısal kodlar adsal kategorilerdir | Satır sırasını ezberlemeyi veya dubleks kodu $90 = 4.5 \times 20$ saymayı önler |

<!--en:392784c1-->
| **Sayısal ölçekleme** | $x_{ij} \leftarrow (x_{ij} - \hat{\mu}_{\textrm{train}}) / \hat{s}_{\textrm{train}}$, ardından `fillna(0)` | SGD ve $\ell_2$ cezası için öznitelik ölçeklerini eşitler; $0 =$ eğitim ortalaması | Tam tabloda $\hat{\mu}, \hat{s}$ hesaplamak doğrulama/test dağılımını sızdırır |

<!--en:a15be92c-->
| **Kategorik değişkenler** | `get_dummies(dummy_na=True)` + `reindex` | Kategori başına ikili gösterge + açık `_nan` sütunu ($345$ sütun) | Bilgi taşıyan eksikliği korur (örneğin `PoolQC = NaN` havuz yok demektir) |

<!--en:30d66bd0-->
| **Model seçimi** | Paylaşılan katlarda 5 katlı çapraz doğrulama (`k_fold`) | $5$ doğrulama bölünmesinin ($292$ ev) ortalamasını alır; eşleştirilmiş farklar | Tek $292$ evlik bölünme yüzde birkaç oynar; düzenlileştirilmemiş MLP aşırı öğrenir ($0.16$) |

<!--en:390074be-->
| **Gönderim** | Tüm $1{,}460$ evde `wd = best` ile yeniden eğit | $\hat{y} = \exp(\hat{z} + \bar{z}_{\textrm{train}})$ dolar ölçeğini geri yükler | Yeniden eğitilen modelin eğitim hatası geçerli bir genelleme tahmini değildir |
