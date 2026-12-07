<!--en:216c2dac-->
# Doğrusal Regresyonun Özlü Gerçekleştirimi

<!--en:3cb13709-->
:numref:`sec_linear_scratch` içinde doğrusal regresyonun her parçasını ham tensörlerden kurduk: parametre ayırma, afin ileri geçiş, karesel kayıp, ters kip türev alma, mini yığın üreteci ve SGD güncelleme adımı. :numref:`sec_oo-design` içinde bu bileşenleri yeniden kullanılabilir temel sınıflar (`d2l.Module`, `d2l.DataModule` ve `d2l.Trainer`) altında düzenledik ve `trainer.fit(model, data)` üzerinden eğitilen `LinearRegressionScratch` modelinin kıyaslama sonuçlarımızı yeniden ürettiğini doğruladık.

<!--en:491c2121-->
Ham parametre tensörlerini ve güncelleme kurallarını elle yazıp sınamak 3 parametreli doğrusal bir model için kolaydı; ancak ResNet-50 (:numref:`sec_resnet`) veya GPT (:numref:`sec_gpt`) gibi çağdaş mimariler onlarca katmana yayılmış milyonlarca ila milyarlarca parametreyi yönetir ve durum bilgili uyarlamalı optimize edicilerle eğitilir. Bu nedenle derin öğrenme çerçeveleri (PyTorch :cite:`Paszke.Gross.Massa.ea.2019`, Flax ve Optax ile JAX :cite:`Frostig.Johnson.Leary.2018`, TensorFlow :cite:`Abadi.Barham.Chen.ea.2016` ve MXNet :cite:`Chen.Li.Li.ea.2015`) donanıma göre ayarlanmış katmanları, sayısal olarak sınanmış kayıp yapıtaşlarını ve standart optimize edicileri kullanıma hazır sunar. Bu bölümde bu üst düzey yapıtaşlarını `d2l.Module` ve `d2l.Trainer` içine takarak doğrusal regresyonu ne kadar özlü biçimde ifade edebildiğimizi görüyoruz.

<!--en:4d13c0fd-->
## Tam Bağlı Katman

<!--en:64f7f409-->
Özlü gerçekleştirimimizde bir `LinearRegression(d2l.Module)` alt sınıfı, ağırlıklarını $\mathcal{N}(0, 0.01^2)$ dağılımından ve ek girdisini sıfıra ilkleyerek tek çıktı birimli yerleşik bir tam bağlı katmanı sarmalar.

<!--en:a8c98ebc-->
PyTorch içindeki `nn.LazyLinear(1)` kurulum anında yalnızca çıktı boyutunu ister ve girdi özniteliklerinin sayısı olan $d$ değerini ilk ileri geçişte otomatik olarak çıkarır.

<!--en:e7a2cb3c-->
Gluon içindeki `nn.Dense(1)` de benzer biçimde ilk mini yığın içinden geçtiğinde kendi girdi boyutunu tembel olarak çıkarır.

<!--en:39b2baee-->
Keras içindeki `layers.Dense(1)` de ilk çağrıda girdi genişliğini tembel olarak çıkarır.

<!--en:510d8f4e-->
Flax NNX katmanları parametreleri kurulum anında hevesli biçimde ayırır; bu yüzden `nnx.Linear` hem girdi boyutunu (`2` olarak ayarladığımız `num_inputs`) hem de çıktı boyutunu (`1`) alır.

<!--en:0877220c-->
`LinearRegression` sınıfının `forward` tanımlamasına bile gerek olmadığına dikkat edin: doğrudan `self.net(X)` çağrısına yönlendirme yapan `Module.forward` metodunu :numref:`sec_oo-design` içinden miras alır.

<!--en:6f5e4337-->
## Kayıp Fonksiyonu

<!--en:94bd9db2-->
$(\hat{y} - y)^2 / 2$ ifadesini elle yazmak yerine `loss` metodunu çerçevenin yerleşik ortalama karesel hata yapıtaşına devrediyoruz. Standart ortalama karesel hata sıfırdan yazdığımız kayıptaki $\frac{1}{2}$ çarpanını içermez; bu nedenle sıfırdan elde ettiğimiz değerin iki katıdır ve $\sigma^2 / 2$ yerine $\sigma^2 = 10^{-4}$ düzeyinde düzleşir.

<!--en:0d66f2a1-->
MXNet içindeki `gluon.loss.L2Loss` zaten $\frac{1}{2}$ çarpanını içerdiğinden, standart ortalama karesel hatayla eşleşmesi için onu $2$ ile çarpıyoruz.

<!--en:8aa0af9a-->
## Optimize Edici

<!--en:73e27925-->
Benzer biçimde `configure_optimizers`, modülün kayıtlı parametrelerine ve `self.lr` öğrenme oranına bağlanmış olarak çerçevenin yerleşik mini yığınlı SGD optimize edicisini döndürür:

<!--en:ae027837-->
## Çerçeve Bileşenleriyle Eğitim

<!--en:a5c1ad1c-->
`LinearRegression` tanımlandıktan sonra eğitim; veri modülünü, modeli (iki katına çıkan MSE gradyanını dengelemek üzere sıfırdan kullandığımız $\eta = 0.03$ oranının yarısı olan $\eta = 0.015$ öğrenme oranıyla) ve `d2l.Trainer(max_epochs=10)` nesnesini örnekleyip `trainer.fit(model, data)` çağırmaya indirgenir:

<!--en:0e49b824-->
Son doğrulama kaybı sıfırdan gerçekleştirimimizi yansıtacak biçimde kuramsal $\sigma^2 = 10^{-4}$ gürültü tabanının kabaca $3\%$ yakınına yerleşir. Öğrenilmiş ağırlık tensörünü ve ek girdiyi çerçeve katmanından çıkarıp $(\mathbf{w}^*, b^*)$ ile karşılaştırmak için küçük bir `get_w_b` yardımcı metodu ekleyelim:

<!--en:89073002-->
Bir kez daha $\hat{\mathbf{w}}$ ve $\hat{b}$ hataları yaklaşık binde bir mertebesinde kalır ve sıfırdan çalıştırmamızla eşleşir; çünkü baskın hata kaynakları ($1{,}000$ örnek genelindeki etiket gürültüsü ve $10$ dönem sonrasında kalan uzaklık) katmanı kimin yazdığından bağımsız olarak bire bir aynıdır.

<!--en:632d52e1-->
Son üç bölümde kontrol ettiğimiz her şey gerçek veri kümelerinde hiçbir zaman sahip olmadığımız bir lükse, yani gerçek parametreleri bilmeye dayanıyordu; :numref:`sec_generalization_basics` içinde modelleri yalnızca ayrılmış verilerden hareketle nasıl değerlendireceğimizi ele alıyoruz.

<!--en:30ac03ff-->
## Özet

<!--en:5350d0e0-->
Üst düzey çerçeve API'leri kullanıldığında doğrusal regresyon, `loss` hesabını yerleşik ortalama karesel hataya ve `configure_optimizers` adımını yerleşik SGD optimize edicisine devreden bir `d2l.Module` alt sınıfı içindeki tek bir yoğun katmana indirgenir. Standart ortalama karesel hata sıfırdan amaç fonksiyonumuzdaki $\frac{1}{2}$ çarpanını içermediğinden hem kayıp ($\sigma^2 = 10^{-4}$ tabanında düzleşerek) hem de gradyanı iki katına çıkar; dolayısıyla öğrenme oranını $\eta = 0.015$ düzeyine yarılamak sıfırdan gerçekleştirimimizin parametre güncellemelerini yeniden üretir. `LinearRegression`, `d2l.Module` sözleşmesini sağladığından `d2l.Trainer` veri işlem hattında veya eğitim döngüsünde tek bir değişiklik gerektirmeden modeli uydurur.

<!--en:2294243a-->
## Alıştırmalar

<!--en:762c1537-->
1. [code] **Ek girdisiz bir katman.** `LinearRegression` modelini ek girdisi olmayan bir katmanla kurun (her çerçevenin yoğun katmanında ek girdiyi kapatan bir argüman bulunur) ve bu bölümdeki gibi eğitin.
    1. Eğitimden önce :numref:`sec_linear_scratch` içindeki beklenen karesel hata formülünü kullanarak (ortalama karesel hatadaki $2$ çarpanını da hesaba katarak) doğrulama kaybının düzleşeceği değeri tahmin edin. Ardından tahmininizi kontrol edin.
    1. Ağırlıkların neye yakınsayacağını ve $\mathbf{w}^*$ değerinden ne kadar uzakta sonlanacağını tahmin edin. Özniteliklerin ortalaması sıfır olduğundan eksik kalan ek girdi ağırlıklar üzerinde standart sapması $b^* = 4.2$ olan bir etiket gürültüsü gibi davranır; bu etki hem :numref:`subsec_synthetic-regression-data-recovery` içindeki tahmin hatasına hem de mini yığınlı SGD'nin gürültü küresine (:numref:`sec_linear_regression`) girer. Tahmininizi eğitilmiş ağırlıkların hatalarıyla karşılaştırın.
   :exlabel:`ex_linear-regression-concise-no-bias`

<!--en:ca87da4a-->
1. [code] **Birden çok çıktı.** `LinearRegression` içindeki katmanın çıktı genişliğini 1'den 2'ye değiştirin. `data` nesnesini oluşturduktan sonra `data.y` tensörüne, kendi seçeceğiniz üretici parametreler ve aynı büyüklükte gürültüyle `data.X` üzerinden hesaplanan ikinci bir etiket sütunu $y_2 = \mathbf{x}^\top \mathbf{w}_2^* + b_2^* + \epsilon_2$ ekleyin.
    1. İki çıktı üzerinden toplanan karesel kaybın her çıktı için birer tane olmak üzere iki bağımsız doğrusal regresyona ayrıldığını gösterin. Bir çıktı için öğrenilen parametrelerin diğerinin etiketlerine bağlı olmadığı sonucuna varın.
    1. Çerçeve kayıpları bir $\mathcal{B}$ mini yığınının yalnızca örnekleri üzerinden değil, $|\mathcal{B}| \times 2$ boyutlu hata matrisinin her elemanı üzerinden ortalama alır. Her çıktının parametrelerine ait gradyanın tek çıktılı modele kıyasla hangi çarpanla küçüldüğünü ve hangi öğrenme oranının tek çıktılı eğitim çalıştırmasını yeniden ürettiğini belirtin. Bunu her iki modeli de aynı başlangıç parametrelerinden aynı mini yığınlar üzerinde eğiterek doğrulayın.

<!--en:7929096a-->
1. [code] **Öznitelik ölçeği ve adım büyüklüğü.** `data` nesnesini oluşturduktan sonra `data.y` tensörünü değiştirmeden bırakıp `data.X` matrisinin ilk sütununu 100 ile çarpın; böylece o özniteliğin üretici ağırlığı $0.02$ olur. :exref:`ex_linear-regression-scratch-stability` alıştırmasından, $\mu_{\max}$ kaybın $\mathbf{H}$ Hesse matrisinin en büyük özdeğeri olmak üzere $\eta$ değeri $2/\mu_{\max}$ sınırını aştığında gradyan inişinin ıraksadığını hatırlayın.
    1. `LinearRegression.loss` için $\mathbf{H}$ matrisini hesaplayın ve yeniden ölçekleme öncesinde ve sonrasında özdeğerlerini tahmin edin.
    1. Yeniden ölçekleme öncesinde ve sonrasında eğitimin ıraksamadığı en büyük öğrenme oranını tahmin edin ve bu değerlerin çevresindeki öğrenme oranlarında eğitim yaparak her iki tahmini kontrol edin.
    1. Yeni sınırın hemen altındaki bir öğrenme oranında ikinci ağırlığın hatasını 100 kat azaltmak için kaç güncellemeye ihtiyaç duyduğunu tahmin edin ve tahmini bir ölçümle karşılaştırın. Ardından yeniden ölçeklenmiş özniteliği :numref:`sec_pandas` içindeki gibi standartlaştırın ve `lr=0.015` değerinin yeniden çalıştığını gösterin.

<!--en:532140ec-->
1. [code] **Optimizasyon hatası ve tahmin hatası.** ● `LinearRegression` modelini `lr=0.015` ve `max_epochs=10` ayarlarıyla, `num_train` değerini sırasıyla $5, 50, 500, 5{,}000$ yaparak ve `batch_size=min(32, num_train)` seçerek `SyntheticRegressionData` üzerinde eğitin. Her çalıştırma için eğitilmiş ağırlıkların `data.w` içinde saklanan üretici $\mathbf{w}^*$ ağırlıklarına uzaklığını $\|\hat{\mathbf{w}} - \mathbf{w}^*\|_2$, geri kazanım alt bölümündeki (:numref:`subsec_synthetic-regression-data-recovery`) gibi hesaplanan aynı eğitim verisi üzerindeki en küçük kareler çözümünün uzaklığıyla karşılaştırın.
    1. Her çalıştırmadaki parametre güncellemelerini sayın ve her `num_train` değerinde iki hatanın oranını açıklayın.
    1. `num_train=5` çalıştırmasının kendi en küçük kareler hatasının iki katı yakınlığına kaç dönem sonunda geldiğini bulun.

<!--en:0b6a5df3-->
[Tartışmalar](https://d2l.discourse.group/t/44)

<!--en:7b39ab9d-->
[Tartışmalar](https://d2l.discourse.group/t/45)

<!--en:08464b8d-->
[Tartışmalar](https://d2l.discourse.group/t/204)

<!--en:f95ef81b-->
[Tartışmalar](https://d2l.discourse.group/t/17977)

<!--en:cbdf3032-->
Doğrusal regresyonun özlü gerçekleştirimi<br>
**çerçeve katmanları · tembel şekil çıkarımı · MSE kayıp ölçeklemesi · yerleşik optimize ediciler · Trainer yeniden kullanımı**

<!--en:94d766df-->
::: {.slide title="Sıfırdan Koddan Özlü Çerçeve API'lerine Neden Geçilir?"}

<!--en:7b7950ad-->
[Derin Ağlara Ölçekleme]{.kicker}

<!--en:63979fb0-->
- **Donanıma göre ayarlanmış katmanlar:** Elle `w, b` ayırma ve `matmul(X, w) + b` işleminin yerine çerçevenin tek yoğun katmanını koyun.

<!--en:58ce7236-->
- **Sınanmış kayıplar ve optimize ediciler:** Elle yazılan `squared_loss` ve parametre döngülerinin yerine çerçevenin yerleşik MSE kaybını ve `SGD` optimize edicisini koyun.

<!--en:ec52a503-->
- **Sıfır Trainer değişikliği:** Nesne yönelimli tasarım bölümündeki `SyntheticRegressionData` ve `d2l.Trainer` sınıflarını bire bir yeniden kullanır.

<!--en:e139fa15-->
::: {.slide title="Özlü Model: Tek Bir Tam Bağlı Katman" except="jax"}

<!--en:352e813a-->
[Çerçeve Katman API'si]{.kicker}

<!--en:eb94e965-->
- **Miras alınan `forward` ve tembel şekil çıkarımı:** `d2l.Module.forward(X)` doğrudan `self.net(X)` çağrısına yönlendirir; çerçevenin yoğun katmanı $d = 2$ girdi boyutunu ilk mini yığında otomatik çıkarır.

<!--en:8eac08be-->
::: {.slide title="Özlü Model: Tek Bir Tam Bağlı Katman" only="jax"}

<!--en:352e813a-2-->
[Çerçeve Katman API'si]{.kicker}

<!--en:ea7a10ee-->
- **Miras alınan `forward` ve hevesli şekiller:** `d2l.Module.forward(X)` doğrudan `self.net(X)` çağrısına yönlendirir; `nnx.Linear` parametrelerini kurulum anında ayırdığı için $d = 2$ girdi boyutunu açıkça geçiririz.

<!--en:1b8d75bb-->
::: {.slide title="Parametre İlkleme: Küçük Gauss Ağırlıkları, Sıfır Ek Girdi" only="pytorch"}

<!--en:eb1bfb15-->
[Ağırlık ve Ek Girdi İlkleme]{.kicker}

<!--en:ba3aa3e2-->
- **Tembel katman (`LazyLinear`):** `model(data.X[:1])` sahte çağrısıyla şekilleri somutlaştırın, ardından ağırlığa `normal_(0, 0.01)` ve ek girdiye `zeros_` uygulayın.

<!--en:e2c9a444-->
::: {.slide title="Parametre İlkleme: Küçük Gauss Ağırlıkları, Sıfır Ek Girdi" only="tensorflow"}

<!--en:eb1bfb15-2-->
[Ağırlık ve Ek Girdi İlkleme]{.kicker}

<!--en:003ab0e4-->
- **Ertelenmiş ilkleyici (`Dense`):** Kurulum anında `RandomNormal(stddev=0.01)` bağlayın; ağırlıklar ilk mini yığında somutlaşır ve ek girdi sıfırdan başlar.

<!--en:3c42279e-->
::: {.slide title="Parametre İlkleme: Küçük Gauss Ağırlıkları, Sıfır Ek Girdi" only="mxnet"}

<!--en:eb1bfb15-3-->
[Ağırlık ve Ek Girdi İlkleme]{.kicker}

<!--en:f11542b9-->
- **Ertelenmiş ilkleyici (`Dense`):** Kurulum anında `init.Normal(0.01)` bağlayın; ağırlıklar ilk mini yığında somutlaşır ve ek girdi sıfırdan başlar.

<!--en:58574123-->
::: {.slide title="Parametre İlkleme: Küçük Gauss Ağırlıkları, Sıfır Ek Girdi" only="jax"}

<!--en:eb1bfb15-4-->
[Ağırlık ve Ek Girdi İlkleme]{.kicker}

<!--en:b35203da-->
- **Hevesli katman (`nnx.Linear`):** Kurulum anında `num_inputs=2`, `kernel_init=normal(0.01)` ve `rngs` kullanarak dizileri ayırır; ek girdi sıfırdan başlar.

<!--en:3ea06a6a-->
::: {.slide title="Çerçeve MSE Kaybı ve Öğrenme Oranını Yarıya İndirme"}

<!--en:1f879c30-->
[Kayıp Ölçeklemesi ve Hiperparametre Eşleşmesi]{.kicker}

<!--en:131b0402-->
- **$\eta$ neden $0.03$ değerinden $0.015$ değerine yarılanır?** Standart çerçeve MSE kaybı bizim $\frac{1}{2}$ çarpanımızı içermez; bu durum hem kayıp değerini ($\sigma^2 = 10^{-4}$ tabanı) hem de gradyanını ($2\mathbf{g}$) iki katına çıkarır. $\eta = 0.015$ seçerek yarıya indirmek $-\eta(2\mathbf{g}) = -0.03\mathbf{g}$ adımını sıfırdan adımımızla özdeş kılar.

<!--en:bae01c36-->
::: {.slide title="Yerleşik Çerçeve Optimize Edicisini Yapılandırma"}

<!--en:291636bc-->
[Optimize Edici Soyutlaması]{.kicker}

<!--en:02937ffb-->
- **Otomatik parametre keşfi:** Çerçeve modül ağacını dolaşarak kayıtlı her parametreyi toplar; bu sayede optimize edici elle hazırlanmış bir tensör listesine ihtiyaç duymaz.

<!--en:aa09aa3b-->
::: {.slide title="Çerçeve Parçalarıyla Eğitim ve Parametre Geri Kazanımı"}

<!--en:ad59a9d8-->
[Uçtan Uca Özlü Yürütme]{.kicker}

<!--en:1ec8b0dd-->
`LinearRegression(lr=0.015)` modelini `d2l.Trainer(max_epochs=10)` ile uydurmak dönem başına tam $7\times$ yakınsamayı ve yaklaşık $10^{-3}$ payı içinde parametre geri kazanımını yeniden üretir:

<!--en:32f65357-->
- **$\sigma^2 = 10^{-4}$ tabanı:** Çerçeve MSE kaybı $\frac{1}{2}$ çarpanını dışarıda bıraktığından kayıp $\sigma^2 = 10^{-4}$ düzeyine yerleşir; karekökü $\sqrt{10^{-4}} = 0.01 = \sigma$ etiket biriminde karekök ortalama kare tahmin hatasını verir.

<!--en:e16d0b29-->
::: {.slide title="Öğrenilmiş Katman Parametrelerini Çıkarma ve Doğrulama"}

<!--en:7d61e8cc-->
[Çerçeve Katman Ağırlıklarını İnceleme]{.kicker}

<!--en:5f696322-->
- **Gerçek değerlerle eşleşme:** Hem ağırlıklar hem de ek girdi birkaç $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$ payı içinde $(\mathbf{w}^*, b^*)$ ile eşleşir.

<!--en:482f8a71-->
::: {.slide title="Üç Soyutlama Düzeyi: Sıfırdan → NY Sıfırdan → Özlü"}

<!--en:8ec5c9f8-->
[Bölümün Eğitsel İlerleyişi]{.kicker}

<!--en:431354f0-->
- **Yalın fonksiyonlar:** Ham `w, b` tensörleri, elle yazılan `linreg` ve `squared_loss`, elle geri geçiş ve tek geçişlik `minibatches` üreteci.

<!--en:34d4069e-->
- **Nesne yönelimli sıfırdan (`LinearRegressionScratch`):** Ham tensörleri ve özel `SGD(lr=0.03)` sınıfını `d2l.Module` içine sarar; `SyntheticRegressionData` ve `d2l.Trainer` üzerinden eğitilir.

<!--en:8e0b237b-->
- **Özlü (`LinearRegression`):** `DataModule` ve `Trainer` sınıflarını değiştirmeden yeniden kullanırken çerçeve yoğun katmanlarını, yerleşik MSE kaybını ve yerleşik `SGD(lr=0.015)` optimize edicisini devreye alır.

<!--en:f0188e78-->
::: {.slide title="Kavram Kontrolü: Kayıp Ölçeklemesi, Eksik Ek Girdi ve Çoklu Çıktı"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:8a6cd163-->
Çerçeve katmanı ve kayıp kurallarına ilişkin anlayışınızı şu üç soruyla sınayın:

<!--en:8873dcbc-->
1. **Özlü kayıp neden iki kat yüksekte düzleşir?** Bire bir aynı yapay veri üretecinde sıfırdan çalıştırmamız $5 \times 10^{-5}$ yakınında düzleşirken özlü çalıştırmamız neden $10^{-4}$ yakınında düzleşir?

<!--en:3086bcab-->
2. **Ek girdiyi kapatma (`bias=False`):** Veri kümemizde ($b^* = 4.2$, sıfır ortalamalı $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$ öznitelikler) `LinearRegression` içindeki ek girdiyi devre dışı bırakırsanız doğrulama MSE değeri hangi düzeyde düzleşir?

<!--en:4fd74cfa-->
3. **İki çıktılı MSE ölçeklemesi:** `LinearRegression`, $1$ yerine $2$ çıktı tahmin ederse çerçeve MSE kaybı artık matrisinin tüm $2|\mathcal{B}|$ elemanı üzerinden ortalama alır. Bu durum her çıktının gradyanını ve eşdeğer öğrenme oranını nasıl etkiler?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:468759fe-->
1. Çerçeve MSE kaybı bizim $\frac{1}{2}$ çarpanımız olmadan $\frac{1}{|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ hesaplar; bu nedenle gerçek parametrelerde beklenen değeri $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$ yerine $\mathbb{E}[\epsilon^2] = \sigma^2 = (0.01)^2 = 10^{-4}$ olur.

<!--en:11312eaf-->
2. $\mathbb{E}[\mathbf{x}] = \mathbf{0}$ olduğundan ağırlıklar yine $\mathbf{w}^* = (2, -3.4)^\top$ yakınına yakınsar, ancak modellenmeyen $b^* = 4.2$ kesim noktası her artıkta kalarak MSE tabanını $(b^*)^2 + \sigma^2 = 4.2^2 + 10^{-4} \approx 17.64$ düzeyine yükseltir.

<!--en:83067e78-->
3. $|\mathcal{B}|$ yerine $2|\mathcal{B}|$ değerine bölmek her çıktının parametrelerine göre gradyanı yarıya indirir; dolayısıyla öğrenme oranını $\eta = 0.03$ düzeyine iki katına çıkarmak tek çıktılı adım büyüklüğünü geri kazandırır.

<!--en:ba43a2dd-->
::: {.slide title="Özet ve Temel Çıkarımlar"}

<!--en:d018528e-->
[Özet]{.kicker}

<!--en:f6e8f2c0-->
| Bileşen | Sıfırdan | Özlü çerçeve | Temel değişmez / çıkarım |

<!--en:a6b92315-->
| **Model ve parametreler** | `LinearRegressionScratch` (`self.w`, `self.b`) | `LinearRegression` (çerçevenin yoğun katmanı) | `Module.forward(X) -> self.net(X)` davranışını miras alır |

<!--en:ddcf88cc-->
| **Kayıp fonksiyonu** | $\frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ | Yerleşik MSE | Dışlanan $1/2 \implies$ kayıp ve gradyan $2\times$ büyüktür |

<!--en:8b6518eb-->
| **Optimize edici ve adım** | $\eta = 0.03$ ile özel `SGD` | $\eta = 0.015$ ile yerleşik `SGD` | $\eta$ değerini yarılamak tam $-\eta\nabla L$ güncellemesini korur |

<!--en:91431fa0-->
| **Gürültü tabanı ve geri kazanım** | Taban $\sigma^2/2 = 5 \times 10^{-5}$ | Taban $\sigma^2 = 10^{-4}$ ($\sqrt{\text{MSE}} = \sigma = 0.01$) | Her ikisi de $(\mathbf{w}^*, b^*)$ ikilisini $\sim 3\sigma/\sqrt{n} \approx 10^{-3}$ içinde bulur |
