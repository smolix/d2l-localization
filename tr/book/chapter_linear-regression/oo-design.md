<!--en:8386c2f6-->
# Gerçekleştirim İçin Nesne Yönelimli Tasarım

<!--en:0b062db3-->
:numref:`sec_linear_scratch` içinde doğrusal regresyonu ham tensörlerden gerçekleştirdik ve doğrudan tek bir modele ve tek bir veri kümesine bağlanmış on iki satırlık bağımsız bir `train` fonksiyonuyla eğittik. Çok katmanlı algılayıcılara, evrişimli ağlara, yinelemeli ağlara ve Transformer mimarilerine geçerken her bölümde veri yükleyicilerini, dönem döngülerini, ölçüt ortalayıcılarını ve canlı çizimleri baştan yazmak yeni fikirleri kendini tekrarlayan altyapı kodlarının altına gömerdi.

<!--en:5bbb8438-->
Eğitim düzeneğinin her satırını saydam ve değiştirilebilir tutarken odağımızı modellemede korumak için `d2l` kütüphanesini PyTorch Lightning :cite:`Falcon.ea.2019` gibi çerçevelerden esinlenen üç temiz nesne yönelimli soyutlama etrafında düzenliyoruz (:numref:`fig_oo_design`):

<!--en:2af4f292-->
1. **`Module` (modeller):** Eğitilebilir parametreleri tutar, `forward` ileri geçişini tanımlar, `loss` kaybını hesaplar, `training_step` ve `validation_step` adımlarını belirtir ve `configure_optimizers` aracılığıyla optimize edicisini döndürür.

<!--en:c0ea323f-->
2. **`DataModule` (veri):** Veri kümesi indirme, ön işleme ve bölme adımlarını kapsüller; yinelenebilir `train_dataloader()` ve `val_dataloader()` nesnelerini sunar.

<!--en:7565dc6c-->
3. **`Trainer` (eğitim döngüsü):** Herhangi bir `Module` nesnesini herhangi bir `DataModule` nesnesine bağlar; dönem bazında mini yığın eğitim ve doğrulama geçişlerini çalıştırır, yığınlar boyunca ölçütlerin ortalamasını alır ve bir `ProgressBoard` üzerinde canlı öğrenme eğrileri çizer.

<!--en:d9bad7a4-->
![`d2l` eğitim düzeneğinin üç çekirdek sınıfı: `DataModule` eğitim ve doğrulama mini yığınlarını sağlar, `Module` modeli, kaybı ve optimize ediciyi tanımlar, `Trainer` ise eğitim ve doğrulama döngülerini yürütür.](../img/mdl-linreg-oo-classes.svg)

<!--en:e0ac1db6-->
## Yardımcı Araçlar

<!--en:9605999e-->
Üç çekirdek sınıfı kurmadan önce not defteri tanımlarını okunabilir ve kendi içinde bütünlüklü tutan iki küçük Python yardımcı aracını tanıtıyoruz:

<!--en:1896af79-->
1. **`@add_to_class(Class)`:** Bir ders kitabında veya not defterinde 60 satırlık bir sınıfı tek bir dev kod bloğunda sunmak her metodu ortaya çıktığı yerde açıklamayı güçleştirir. `@add_to_class(Class)` bezeyicisi önce bir sınıfın iskeletini tanımlamamıza ve sonraki kod hücrelerinde ona yeni metotları adım adım eklememize olanak tanır.

<!--en:96adce25-->
2. **`HyperParameters` (`save_hyperparameters()`):** Her `__init__` metodunun başına `self.a = a; self.b = b; ...` yazmak saf basmakalıp koddur. `HyperParameters` sınıfından miras alıp `self.save_hyperparameters()` çağırmak çağıranın yığın çerçevesini inceler ve (`ignore` içinde listelenenler dışındaki) her `__init__` argümanını otomatik olarak `self` üzerinde bir öznitelik diye bağlar.

<!--en:e994fee1-->
Bunu oyuncak bir `A` sınıfı ve önceden örneklenmiş bir `a` nesnesi üzerinde deneyelim:

<!--en:edd11414-->
Şimdi ayrı bir hücrede yeni bir `do` metodu bağlıyoruz. Python metotları sınıf üzerinde çağrı anında çözümlediğinden mevcut `a` örneğimiz anında `do` metoduna erişim kazanır:

<!--en:54bd4e3f-->
İkinci yardımcımız, aksi halde `self.lr = lr` ve `self.batch_size = batch_size` gibi yinelenen atamalarla dolup taşan kurucu metotlardaki basmakalıp kodu ortadan kaldırır. Derin öğrenmede kurucu argümanlarının çoğu hiperparametre olduğundan `d2l.HyperParameters` sınıfından miras alır ve (`ignore` içinde listelenenler dışındaki) her kurucu argümanını otomatik olarak `self` üzerinde bir özniteliğe bağlayan `self.save_hyperparameters()` çağrısını yaparız. Perde arkasında Python'un `inspect` modülünü kullanarak çağıran yığın çerçevesini inceler; gerçekleştirimi :numref:`sec_utils` içinde yer alır.

<!--en:a7b9d20c-->
Bu bölümün geri kalanında kurduğumuz her sınıf `HyperParameters` sınıfından miras alır.

<!--en:0281e568-->
## Modeller

<!--en:ce374478-->
`Module` sınıfı gerçekleştirdiğimiz her modelin temel sınıfıdır. Çerçevenin doğal sinir ağı kapsayıcısının yanı sıra `d2l.HyperParameters` sınıfından da miras alır. Varsayılan olarak:

<!--en:7667c9ac-->
- `model(X)` çağrısı `model.forward(X)` metodunu çalıştırır.

<!--en:8a22a3a6-->
- `training_step(batch)` metodu `batch[:-1]` özniteliklerini modelden geçirir, tahminleri `batch[-1]` etiketleriyle karşılaştırır ve mini yığının ortalama kaybını döndürür (sonraki modeller
  `'loss'` anahtarını içeren bir ölçüt sözlüğü döndürebilir).

<!--en:e03db1cb-->
- `validation_step(batch)` metodu doğrulama verisinden oluşan bir mini yığın üzerinde aynı kaybı hesaplar (ve :numref:`sec_softmax_scratch` içinde `Classifier`, hem
  `'loss'` hem de
  `'acc'` bildirmek üzere `validation_step` metodunu geçersiz kılacaktır).

<!--en:29615dca-->
- `as_metrics` yardımcısı `Trainer` sınıfının keyfi adlandırılmış büyüklükleri birörnek biçimde kaydedebilmesi için tekil bir skaler veya sözlük dönüş değerini bir ölçüt sözlüğüne normalleştirir.

<!--en:9d0d26c2-->
MXNet'te bu kapsayıcı `nn.Block` sınıfıdır.

<!--en:e5df3e7f-->
PyTorch'ta bu kapsayıcı `nn.Module` sınıfıdır.

<!--en:81762897-->
TensorFlow'da bu kapsayıcı `tf.keras.Model` sınıfıdır.

<!--en:1ef8561b-->
JAX'te bu kapsayıcı Flax içindeki `nnx.Module` sınıfıdır.

<!--en:1646ff34-->
Kural gereği her mini yığın, son elemanı etiket tensörü ve önceki elemanları model girdileri olan bir demettir. Hem `training_step` hem de `validation_step`, `*batch[:-1]` elemanlarını `self(...)` içine açar, `batch[-1]` etiketine karşı kaybı hesaplar ve kendi başına hiçbir yazdırma, çizim veya kayıt yapmaksızın yalnızca sonucu *döndürür*. Modelleri eğiticiden bütünüyle habersiz tutmak bilinçli bir tasarım tercihidir: özel herhangi bir döngünün gizli yan etkiler olmadan bir `Module` nesnesini eğitebileceği ya da değerlendirebileceği anlamına gelir.

<!--en:1973420a-->
Bu bölümde her adım tek bir skaler, yani ortalama mini yığın kaybını döndürür. :numref:`sec_softmax_scratch` ile başlayarak adımlar bunun yerine ölçüt adlarını mini yığın ortalamalarına eşleyen (her zaman
`'loss'` anahtarını ve onun yanında
`'acc'` gibi büyüklükleri içeren) bir sözlük döndürebilir. Küçük `as_metrics` yardımcımız yalın bir skaler kaybı `{'loss': out}` biçimine normalleştirir; böylece eğitici her iki durumu da tekdüze biçimde işler.

<!--en:af9c78fb-->
### Module Olarak Doğrusal Regresyon

<!--en:8be254f5-->
Yerleşik çerçeve katmanlarını kullanmadan önce `Module` sınıfının uygulamada nasıl çalıştığını görmek için sıfırdan doğrusal regresyon parametrelerimizi $(\mathbf{w}, b)$, ileri geçişimizi, karesel kaybımızı ve sıfırdan `SGD` güncelleyicimizi `LinearRegressionScratch(d2l.Module)` içine saralım:

<!--en:cda42036-->
Ardından model örneğinden doğrudan `self.w` ve `self.b` değerlerini okuyan, :numref:`sec_linear_scratch` içindeki `linreg` ve `squared_loss` ile özdeş `forward` ve `loss` metotlarını bağlıyoruz.

<!--en:a6686047-->
Sonrasında sıfırdan mini yığınlı SGD güncelleme kuralımızı yeniden kullanılabilir bir `SGD(d2l.HyperParameters)` sınıfına sarıyor ve `LinearRegressionScratch.configure_optimizers` içinden döndürüyoruz:

<!--en:d89ef5f2-->
Son olarak `configure_optimizers` modeli `SGD` optimize edicimize bağlar:

<!--en:69e3dc6d-->
Geri yayılım sırasında `.grad` öznitelikleri gradyanları alan, `.data()` çağrısının döndürdüğü alttaki dizileri `SGD` sınıfına aktarıyoruz.

<!--en:864d49c6-->
## Veri

<!--en:44c6f214-->
`DataModule` temel sınıfı veri kümeleri için `Module` sınıfının karşılığıdır. Her somut veri kümesi alt sınıfı `train_dataloader()` ve `val_dataloader()` metotlarını gerçekleştirir (genellikle her ikisini de `get_dataloader(train=True/False)` metoduna devreder):

<!--en:618e6ee5-->
:numref:`sec_synthetic-regression-data` içindeki yapay regresyon üretecimizi `SyntheticRegressionData(d2l.DataModule)` içine paketleyelim. `Trainer` sınıfının her dönem sonrasında hem eğitim kaybını hem de ayrılmış doğrulama kaybını izleyebilmesi için baştan `num_train + num_val` örnek (varsayılan olarak 1000 eğitim ve 1000 doğrulama örneği) üretir:

<!--en:0bf27647-->
### Her Dönem İçin Yükleyici

<!--en:1be1b249-->
`get_dataloader` içinde her dönemde bir kez yinelenebilen, her dönemin başında eğitim ayrımını yeniden karıştırırken doğrulama ayrımını belirlenimci sırada okuyan bir nesne isteriz. Bir `get_tensorloader` metodu bu nesneyi ayrımın tensörlerinden oluşturur.

<!--en:906a7b29-->
Bu nesneyi :numref:`sec_linear_scratch` içindeki dilim bazlı indeks permütasyonu mantığımızı sarmalayan bir `ArrayLoader` sınıfı olarak sıfırdan yazıyoruz:

<!--en:3f5404da-->
`TensorDataset` tensörleri öncü örnek eksenleri boyunca hizalar ve `DataLoader` bunları mini yığınlara dilimleyerek `shuffle=True` olduğunda her geçişte otomatik olarak yeniden karıştırır.

<!--en:f3d180ce-->
`from_tensor_slices` tensörler genelinde örnekleri eşleştirir, `shuffle` bir arabellekten örnekleme yapar (birörnek eğitim karıştırmaları için tam ayrım büyüklüğünü, doğrulama sırasını korumak için `1` değerini kullanır) ve `batch` bunları mini yığınlar halinde gruplar.

<!--en:8a44c864-->
`get_tensorloader` istenen ayrımı dilimler ve tensörleri bir `ArrayLoader` içine sarar.

<!--en:0c2236b3-->
`get_tensorloader` istenen ayrımı dilimler ve tensörleri bir `ArrayLoader` içine sarar (mini yığınları her seferinde tek örnek birleştiren Gluon'un `DataLoader` sınıfının aksine `ArrayLoader` tensör başına tek bir vektörleştirilmiş dilimle tüm yığını çeker).

<!--en:2fb4a44d-->
Artık `SyntheticRegressionData.get_dataloader` yalnızca iki satırdır: eğitim ayrımını veya doğrulama ayrımını dilimler ve işi `get_tensorloader` metoduna devreder:

<!--en:0e6b5e14-->
Yapay veri kümemizden bir örnek oluşturalım ve daha önce yalın üretecimizi çelmeleyen iki geçişli testi yineleyelim:

<!--en:6b833440-->
Bu kez her iki geçiş de ($8$ örnekli kalanla biten) tüm $32$ mini yığını üretir ve her geçiş taze bir rastgele sıralamayla başlar. Daha da iyisi, veri kümesi üzerinde döngü kurmadan doğrudan `len(loader)` sorgusu yapabiliriz:

<!--en:4723154f-->
## Eğitim

<!--en:0148ef68-->
### Eğitim Döngüsü ve Geçmiş Kaydı

<!--en:f912df6a-->
Şimdi bir `Module` ile bir `DataModule` nesnesini birbirine bağlayan motor olan `Trainer` sınıfını kuruyoruz. `trainer.fit(model, data)` çağrısı veri yükleyicilerini hazırlar, modeli ve optimize edicisini bağlar ve `max_epochs` geçiş çalıştırır. Her dönemde `fit_epoch` eğitim mini yığınlarını tarar (parametreleri güncelleyip eğitim ölçütlerinin ortalamasını alır) ve ardından doğrulama mini yığınları üzerinde `validate` çağırarak dönem ortalamalarını `self.history` içine kaydeder ve canlı bir `ProgressBoard` çizimini günceller:

<!--en:7bbf9706-->
:numref:`sec_scheduler` içindeki öğrenme oranı çizelgelerini desteklemek için `prepare_optimizer`, `configure_optimizers` döndürdüğünde isteğe bağlı bir `(optimizer, scheduler)` demetini de açar.

<!--en:ff8d32c8-->
`prepare_model`, seyreltme ve yığın normalleştirmesi gibi katmanların her kipte uygun davranması için modelin parametre paylaşan iki görünümünü (biri eğitim, biri değerlendirme için) oluşturur. `prepare_optimizer`, Optax gradyan dönüşümünü `nnx.Optimizer` içine sarar ve tekrarlanan uydurmaların derlenmiş JIT çekirdeklerini yeniden kullanabilmesi için dönüşüm yapısını önbelleğe alır.

<!--en:14782a83-->
`fit(model, data)` metodu :numref:`sec_linear_scratch` içindeki `train` fonksiyonuyla aynı dış döngüyü gerçekleştirir. Üç kurulum kancasını çalıştırdıktan sonra `max_epochs` dönem boyunca döngü kurar: her dönemde `fit_epoch()` eğitim yükleyicisini tarayıp ortalama eğitim ölçütlerini döndürür, `validate()` (mevcut olduğunda) doğrulama yükleyicisini değerlendirir ve `record()` her ikisini kaydedip çizer.

<!--en:31b6a56c-->
`fit` metodunun geçerli dönem numarasını `self.epoch` üzerinde sunduğuna ve doğrudan hiçbir şey döndürmediğine dikkat edin: kaydedilen her eğri, ayrım ve ölçüt adıyla (
`'train_loss'`,
`'val_loss'` ve daha sonra
`'val_acc'`) anahtarlanan bir listeler sözlüğü olan `trainer.history` içinde yaşar. Böylece `trainer.history['val_loss'][-1]` son doğrulama kaybını anında getirir. Önce
`'loss'` anahtarını sıralamak ilerleme panosunda modeller genelinde tutarlı eğri renkleri sağlar.

<!--en:05d75079-->
İki eğri aynı konumlarda çizilmez ve :numref:`fig_oo_epoch_timeline` bunun nedenini gösterir. $e$ döneminin eğitim kaybı, o dönemin her biri farklı parametrelerle atılmış tüm mini yığın adımları üzerinden alınan bir ortalamadır; bu yüzden `fit` onu dönemin ortasında, $e + \frac{1}{2}$ noktasında çizer. Doğrulama kaybı ise dönemin sonlandığı parametrelerle tek bir kez hesaplanır ve $e + 1$ noktasında çizilir.

<!--en:632290d1-->
![İlerleme panosunda bir dönem. Griyle gösterilen tekil mini yığınların kayıpları parametreler iyileştikçe düşer; ortalamaları $e + \frac{1}{2}$ noktasında çizilen eğitim kaybıdır. Doğrulama kaybı dönemin sonundaki parametrelerle hesaplanır ve $e + 1$ noktasında çizilir.](../img/mdl-linreg-epoch-timeline.svg)

<!--en:2c64989a-->
### Dönem Ortalamaları

<!--en:28577fae-->
Bir dönemin son mini yığını çoğu zaman `batch_size` değerinden küçük olduğundan (örneğin $1{,}000 = 31 \times 32 + 8$), yığın bazlı ortalama kayıpların ağırlıksız bir ortalaması son yığındaki 8 örneğe önceki her yığındaki 32 örnekle bire bir aynı oy hakkını verirdi. `Averager` yardımcımız her yığının ölçütünü kendi `n` yığın büyüklüğüyle ağırlıklandırarak biriktirir; böylece `avg.mean()` her zaman tüm ayrım genelindeki tam örnek başı ortalamayı döndürür:

<!--en:b55ca022-->
### Eğitim ve Doğrulama Geçişleri

<!--en:58703ff3-->
Ardından `validate` ve `fit_epoch`, dört çerçevemiz genelinde yığın bazlı doğrulama ve eğitim döngülerini yürütür (:numref:`chap_rnn` içindeki yinelemeli ağlar için isteğe bağlı `gradient_clip_val` gradyan kırpma desteği hazır olarak):

<!--en:b1645821-->
Bu eğitici kitabın geri kalanı boyunca her modeli çalıştıracağından yalın doğrusal regresyonun gerektirdiğinden biraz daha uzundur; yine de algoritmik çekirdeği burada uykuda kalan sonraki bölümlere dönük birkaç ileriye yönelik kancayla birlikte hâlâ :numref:`fig_linreg_sgd_cycle` içindeki dört adımlı SGD döngüsünün (ileri geçiş, kayıp, geri geçiş ve parametre güncellemesi) bire bir aynısıdır.

<!--en:d6deb0fb-->
İki `if` bloğu gradyan kırpma ve öğrenme oranı çizelgeleyicileri için kancalardır. Ölçütleri `Averager` içine aktarmadan önce `.detach()` çağırmak ilerleyen kayıp toplamının her mini yığının hesaplama çizgesini bellekte tutmasını önler; `model.train()`/`model.eval()` ise tanıttığımız andan itibaren seyreltme ve yığın normalleştirmesi gibi katmanların kipini değiştirir.

<!--en:d3592d43-->
Kaybımız zaten bir mini yığın ortalaması olduğundan `self.optim.step(1)` çağrısı `1` yığın büyüklüğünü geçirir. Önceki yığının kaybı üzerinde `wait_to_read()` çağırmak Python'u MXNet'in eşzamansız arka ucunun en fazla bir mini yığın önünde tutarak bellek kullanımını sınırlar.

<!--en:afdeaf52-->
TensorFlow işlemlerini Python'dan tek tek hevesli kipte yürütmek ağır ek yük getirdiğinden bu `prepare_model` geçersiz kılması (Keras'ın tüm katman değişkenlerini somutlaştırması için) bir sahte ileri geçiş çalıştırır ve `train_step` ile `val_step` adımlarını hızlı birleşik çizgelere derlemek üzere `tf.function` ile sarar.

<!--en:28744b54-->
`_trainer_train_step` ve `_trainer_validation_step` fonksiyonlarını `@nnx.jit` ile bezemek ileri geçişi, kaybı, gradyanı ve optimize edici güncellemesini tek bir birleşik XLA hesaplamasına derler. `has_aux=True` geçirmek `nnx.grad` çağrısının gradyanlarla birlikte tam ölçüt sözlüğünü döndürürken `out['loss']` türevini almasını sağlar.

<!--en:7a93eb4e-->
### İlerleme Panosu

<!--en:66310bc6-->
Son olarak `ProgressBoard`, not defteri yürütülürken dönem bazında canlı öğrenme eğrileri çizer (ve sessiz taramalar çalıştırdığımızda `trainer.board.display = False` ile susturulabilir):

<!--en:765b63c7-->
## Doğrusal Regresyonu Yeniden Eğitme

<!--en:cc6c6283-->
Yeni birleştirdiğimiz `Module`, `DataModule` ve `Trainer` sınıflarını `LinearRegressionScratch` modelini `SyntheticRegressionData` üzerinde 10 dönem eğitip geri kazanılan parametreleri kontrol ederek uçtan uca sınayalım:

<!--en:577e31cd-->
Doğrulama kaybı :numref:`sec_linear_scratch` içindeki yörüngenin bire bir aynısını izler; $5 \times 10^{-5}$ yakınındaki gürültü tabanına çarpana dek dönem başına kabaca $7\times$ düşer ve eğitim eğrisi tam üzerinde uzanır (yalnızca $3$ parametre ve $1{,}000$ örnekle model neredeyse hiçbir etiket gürültüsünü ezberlemez). Son doğrulama kaybını ve parametre geri kazanım hatalarını sayısal olarak doğrulayalım:

<!--en:592cd636-->
Hem eğitim hem de doğrulama kaybı $0.00005$ gürültü tabanına pürüzsüzce iner ve geri kazanılan parametreler yaklaşık binde bir pay içinde $(\mathbf{w}^*, b^*)$ ile eşleşir; bu da nesne yönelimli düzeneğimizin gelecek bölümleri basmakalıp kodlardan kurtarırken bağımsız sıfırdan döngümüzü yeniden ürettiğini doğrular. :numref:`sec_linear_concise` içinde bir sonraki adımı atarak elle yazdığımız tensörleri, karesel kaybı ve `SGD` sınıfını her çerçevenin yerleşik katmanları, kayıpları ve optimize edicileriyle değiştiriyoruz.

<!--en:30ac03ff-->
## Özet

<!--en:9fc407f6-->
Sonraki bölümleri kendini tekrarlayan eğitim basmakalıp kodları yerine modellemeye odaklı tutmak için `d2l` kütüphanesi `@add_to_class`, `HyperParameters`, `Averager` ve `ProgressBoard` yardımcılarıyla desteklenen modelleri (`Module`), veri kümelerini (`DataModule`) ve optimizasyon döngülerini (`Trainer`) birbirinden ayırır. `DataModule` tek bir dönemden sonra tükenmeden her geçişte eğitim örneklerini yeniden karıştıran çok dönemli yükleyiciler döndürürken, `Averager` kısmi son yığınların dönem ortalamalarını çarpıtmaması için her mini yığın ölçütünü örnek sayısıyla ağırlıklandırır. `Module` temiz bir dönüş değeri sözleşmesi (`training_step`, `validation_step` ve `configure_optimizers`) sunduğundan, ister `LinearRegressionScratch` gibi ham tensörlerden ister çerçeve katmanlarından kurulmuş olsun her model aynı `trainer.fit(model, data)` çağrısı üzerinden eğitilir ve doğrulanır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:6a4b1d05-->
1. **Eğitim eğrilerini okuma.** Eğitici her dönemin ortalama eğitim kaybını dönemin ortasında, doğrulama kaybını ise sonunda çizer.
    1. Eğitimin başlarında her iki örnek kümesi de aynı dağılımdan geldiği halde eğitim eğrisi çoğu zaman doğrulama eğrisinin üzerinde uzanır. İki ortalamanın hesaplanma biçiminden yola çıkarak bunun nedenini açıklayın.
    1. `fit` metodunun eğitim kaybını da doğrulama kaybı gibi her dönemin sonundaki parametrelerle hesapladığını varsayın. Bunun dönem başına maliyeti ne olurdu ve iki eğri arasındaki fark o zaman neyi ölçerdi?

<!--en:624bce41-->
1. [code] **Erken durdurma.** Sabit sayıda dönem boyunca eğitim yapmak çok erken ya da çok geç durabilir. Yalnızca `self.history` üzerinden karar vererek doğrulama kaybı ardışık `patience` dönem boyunca azalmadığında eğitimi sonlandıran bir `fit` metoduna sahip bir `d2l.Trainer` alt sınıfı yazın. Hiçbir model veya veri kümesi sınıfının neden değişmesi gerekmediğini açıklayın. Eğiticinizi büyük bir `max_epochs` değeriyle yapay regresyon verisi üzerinde sınayın.

<!--en:2d23c93c-->
1. [code] **Planck yasası.** ● Aynı `Module` ve `Trainer` yalnızca doğrusal modelleri değil, kaybının türevi alınabilen her modeli uydurur. Bir kara cismin sıcaklığını birkaç dalga boyundaki spektral ışıma ölçümlerinden belirlemek için [Planck yasasını](https://en.wikipedia.org/wiki/Planck%27s_law) kullanın. Spektral ışıma şöyledir:

    $$B(\lambda, T) = \frac{2 hc^2}{\lambda^5} \cdot \left(\exp \frac{h c}{\lambda k T} - 1\right)^{-1},$$

    burada $\lambda$ dalga boyu, $T$ sıcaklık, $c$ ışık hızı, $h$ Planck sabiti ve $k$ Boltzmann sabitidir. Bilinen bir $T$ değerinde ölçümler üretin, ardından `forward` metodu tek parametresi $T$ olmak üzere $B(\lambda, T)$ değerini hesaplayan bir `d2l.Module` alt sınıfı yazın ve `d2l.Trainer` ile uydurun. Uydurma öncesinde $B$ ve $T$ büyüklüklerinin bir mertebesinde olduğu birimler seçin.

<!--en:5d2b6e53-->
1. **Kısmi son mini yığın.** Ayrım başına 1000 örnek ve `batch_size=32` ile her yükleyici bir geçişi 8 örnekli kısmi bir mini yığınla tamamlar. `ArrayLoader`, `drop_last=True` verildiğinde bu yığını atar. Eğitim yükleyicisi her dönemde yeniden karıştırırken doğrulama yükleyicisi sabit bir sırada okur. Her yükleyici için atılan kısmi bir mini yığının çok sayıda dönem boyunca hangi örnekleri dışarıda bıraktığını belirtin ve hangi yükleyicide atmanın kabul edilebilir olduğuna karar verin.

<!--en:33781f8f-->
1. **Kısmi son mini yığın.** Ayrım başına 1000 örnek ve `batch_size=32` ile her yükleyici bir geçişi 8 örnekli kısmi bir mini yığınla tamamlar. `DataLoader`, `drop_last=True` verildiğinde bu yığını atar. Eğitim yükleyicisi her dönemde yeniden karıştırırken doğrulama yükleyicisi sabit bir sırada okur. Her yükleyici için atılan kısmi bir mini yığının çok sayıda dönem boyunca hangi örnekleri dışarıda bıraktığını belirtin ve hangi yükleyicide atmanın kabul edilebilir olduğuna karar verin.

<!--en:cce5d52f-->
1. **Kısmi son mini yığın.** Ayrım başına 1000 örnek ve `batch_size=32` ile her yükleyici bir geçişi 8 örnekli kısmi bir mini yığınla tamamlar. `Dataset.batch`, `drop_remainder=True` verildiğinde bu yığını atar. Eğitim yükleyicisi her dönemde yeniden karıştırırken doğrulama yükleyicisi sabit bir sırada okur. Her yükleyici için atılan kısmi bir mini yığının çok sayıda dönem boyunca hangi örnekleri dışarıda bıraktığını belirtin ve hangi yükleyicide atmanın kabul edilebilir olduğuna karar verin.

<!--en:4b4306cb-->
1. **Kısmi son mini yığın.** Ayrım başına 1000 örnek ve `batch_size=32` ile her yükleyici bir geçişi 8 örnekli kısmi bir mini yığınla tamamlar. `ArrayLoader`, `drop_last=True` verildiğinde bu yığını atar.
    1. Eğitim yükleyicisi her dönemde yeniden karıştırırken doğrulama yükleyicisi sabit bir sırada okur. Her yükleyici için atılan kısmi bir mini yığının çok sayıda dönem boyunca hangi örnekleri dışarıda bıraktığını belirtin ve hangi yükleyicide atmanın kabul edilebilir olduğuna karar verin.
    1. Derlenmiş bir adım her yeni girdi şekli için bir kez derlenir. Kısmi mini yığını tutmanın on dönem boyunca eğitim ve doğrulama adımlarında kaç derlemeye yol açtığını sayın ve bunların maliyetini her dönemde 8 örneği atmanın maliyetiyle karşılaştırın.

<!--en:3a961683-->
1. [code] **Anında üretim.** Hiçbir $\mathbf{X}$ veya $\mathbf{y}$ saklamayan bir `DataModule` alt sınıfı yazın. Eğitim yükleyicisi bunun yerine her mini yığın istendiğinde mini yığını doğrudan veri üretme sürecinden taze olarak çeksin.
    1. Taze mini yığınlardan oluşan bir akışın doğal bir sonu yoktur, oysa `Trainer` bir dönemi yalnızca eğitim yükleyicisi üzerindeki geçiş bittiğinde sonlandırır. Bir dönemin kaç mini yığın üreteceğine karar verin, her geçişin orada durmasını sağlayın ve `len` çağrısının bu sayıyı döndürmesini sağlayın.
    1. Doğrulama yükleyicisinin de her geçişte taze örnekler çekip çekmemesi gerektiğine karar verin ve seçiminizi gerçekleştirin. Kararınızı doğrulama kaybının ne için kullanıldığıyla gerekçelendirin.

<!--en:5dc98cd0-->
[Tartışmalar](https://d2l.discourse.group/t/6645)

<!--en:739cd97c-->
[Tartışmalar](https://d2l.discourse.group/t/6646)

<!--en:44c2b62f-->
[Tartışmalar](https://d2l.discourse.group/t/6647)

<!--en:08edde1e-->
[Tartışmalar](https://d2l.discourse.group/t/17974)

<!--en:e5b5c54b-->
Derin öğrenme için nesne yönelimli tasarım<br>
**Module · DataModule · Trainer · yeniden kullanılabilir veri yükleyicileri · büyüklük ağırlıklı dönem ortalamaları**

<!--en:24b7cb33-->
::: {.slide title="Modeller, Veri Kümeleri ve Eğitim Döngüleri Neden Ayrıştırılır?"}

<!--en:2159915a-->
[Yazılım Mimarisi Motivasyonu]{.kicker}

<!--en:d6119c66-->
- **Sorumlulukların ayrılığı:** Her deneyi `DataModule`, `Module` ve `Trainer` bileşenlerine ayırmak $N \times M$ kopyalanmış döngünün yerine yeniden kullanılabilir tek bir düzenek koyar.

<!--en:95f8802d-->
::: {.slide title="d2l Düzeneğinin Üç Çekirdek Soyutlaması"}

<!--en:3031be70-->
[Sınıf Sorumlulukları ve Arayüzler]{.kicker}

<!--en:0015a5f9-->
- **`DataModule` (veri modülü):** Ham dizileri/dosyaları ve ayrım indekslerini sahiplenir; `train_dataloader()` ile `val_dataloader()` metotlarını sunar.

<!--en:e7624856-->
- **`Module` (model sınıfı):** Eğitilebilir parametreleri ve katmanları sahiplenir; `forward(X)`, `loss(y_hat, y)`, `training_step(batch)` ve `configure_optimizers()` metotlarını tanımlar.

<!--en:bef8dc3f-->
- **`Trainer` (eğitim döngüsü):** `fit(model, data)` üzerinden herhangi bir `Module` nesnesini herhangi bir `DataModule` nesnesine bağlayarak `fit_epoch()`, `validate()` ve `ProgressBoard` adımlarını yürütür.

<!--en:382a5a0c-->
::: {.slide title="Not Defteri Yardımcıları: add_to_class ve HyperParameters"}

<!--en:bc5c4d5b-->
[Temiz Okuryazar Kod]{.kicker}

<!--en:102beca0-->
- **Artımlı metotlar ve otomatik bağlama:** `@add_to_class(Class)` not defteri hücreleri boyunca metotlar eklerken `self.save_hyperparameters()` kurucu `__init__` argümanlarını otomatik olarak `self` üzerine bağlar.

<!--en:6c275772-->
::: {.slide title="Module Temel Sınıf Sözleşmesi"}

<!--en:b212bab0-->
[Model Soyutlaması]{.kicker}

<!--en:d7992e53-->
- **İleri geçiş ve kayıp (`forward`, `loss`):** `forward(X)` varsayılan olarak `self.net(X)` çağrısına yönlendirir; `loss(y_hat, y)` mini yığın başına skaler amaç değerini hesaplar.

<!--en:33b56be3-->
- **Adım kancaları (`training_step`, `validation_step`):** `*batch[:-1]` ve `batch[-1]` elemanlarını açar; `as_metrics` ile normalleştirilen bir skaler kayıp ya da ölçüt sözlüğü döndürür.

<!--en:e5f12b1c-->
- **Sıfır eğitici bağımlılığı:** Modeller hiçbir zaman doğrudan yazdırma veya çizim yapmaz ya da eğitici durumunu değiştirmez.

<!--en:100fd718-->
::: {.slide title="Sıfırdan Doğrusal Regresyonu Module İçine Paketleme"}

<!--en:7bdb6108-->
[LinearRegressionScratch]{.kicker}

<!--en:24303e99-->
- **Parametre kaydı:** Ham tensörleri modül parametresi olarak kaydetmek bunları gradyanlar ve aygıt aktarımı için keşfedilebilir kılar.

<!--en:68c31b57-->
::: {.slide title="Sıfırdan SGD Güncellememizi Optimize Ediciye Paketleme"}

<!--en:5f6c4845-->
[Optimize Edici Arayüzü]{.kicker}

<!--en:7e42a01e-->
::: {.slide title="DataModule ve Yeniden Kullanılabilir Çok Dönemli Veri Yükleyicileri"}

<!--en:02d2af58-->
[Veri İşlem Hattı Soyutlaması]{.kicker}

<!--en:e65b50a9-->
- **Yeniden kullanılabilir bir yükleyici neden yalın üreteci geçer?** Bir Python `yield` üreteci 1. dönemden sonra tükenirken, `get_tensorloader` çağrısının döndürdüğü yükleyici her dönemde yeniden karıştırılmış taze bir yineleyici oluşturur ve $O(1)$ zamanda `len(loader)` sorgusunu destekler.

<!--en:faca8514-->
::: {.slide title="Yapay Veri Üzerinde Çok Dönemli Yeniden Karıştırmayı Doğrulama"}

<!--en:d02844cd-->
[Yükleyici Davranışı]{.kicker}

<!--en:a3a581aa-->
`data.train_dataloader()` çağrısı her geçişte ($8$ örnekli kalanla biten) $32$ mini yığın üreten ve her dönemde taze bir rastgele permütasyonla başlayan yeniden kullanılabilir bir yükleyici döndürür:

<!--en:bcb854fa-->
::: {.slide title="Tuzak: Ağırlıksız Yığın Ortalamaları Dönem Ortalamalarını Çarpıtır"}

<!--en:c009d88e-->
[Büyüklük Ağırlıklı Dönem Ortalamaları]{.kicker}

<!--en:fdb261a1-->
- **Tam örnek ağırlıklandırması:** $1{,}000 = 31 \times 32 + 8$ olduğundan ağırlıksız bir ortalama son 8 örneği $4\times$ fazla ağırlıklandırır; `Averager` her yığını kendi $n_b$ büyüklüğüyle ağırlıklandırır.

<!--en:edffc034-->
::: {.slide title="Trainer Dış Döngüsü ve Dönem Bazlı Geçmiş"}

<!--en:1de2fa9e-->
[Eğitim Döngüsünü Yürütme]{.kicker}

<!--en:b7167d82-->
::: {.slide title="Eğitim ve Doğrulama Noktaları Nereye Düşer?"}

<!--en:1de2fa9e-2-->
[Eğitim Döngüsünü Yürütme]{.kicker}

<!--en:302be3c1-->
- **Dönem ortası ve dönem sonu koordinatları:** `fit_epoch()` güncellemeler boyunca eğitim kaybının ortalamasını alır ve $x = \text{epoch} + 0.5$ noktasında çizer; `validate()` ise dönem sonu ağırlıklarını $x = \text{epoch} + 1.0$ noktasında değerlendirir.

<!--en:2f1fd1ab-->
::: {.slide title="fit_epoch ve validate İç Yapısı: Dört Adımlı Çekirdek" only="pytorch"}

<!--en:8a0d2cde-->
[Mini Yığın Başına Yürütme]{.kicker}

<!--en:6af99427-->
- **Çizgeden ayırma:** Kaydedilen ölçütler üzerinde `.detach()` çağırmak her yığının otomatik türev çizgesini anında serbest bırakır.

<!--en:3d542247-->
::: {.slide title="fit_epoch ve validate İç Yapısı: Dört Adımlı Çekirdek" only="tensorflow"}

<!--en:8a0d2cde-2-->
[Mini Yığın Başına Yürütme]{.kicker}

<!--en:cb8e9d7a-->
- **Derlenmiş adım:** `train_step` ileri geçişi `tf.GradientTape` altında kaydeder, gradyanları hesaplar ve uygular; `prepare_model` bunu `tf.function` içine sardığından tüm adım derlenmiş tek bir çizge olarak çalışır.

<!--en:631dc0d5-->
- **İnce dış döngü:** `fit_epoch` yalnızca derlenmiş adıma mini yığınları besler ve döndürülen her ölçütü büyüklük ağırlıklı `Averager` içine ekler.

<!--en:5df5e3b0-->
::: {.slide title="fit_epoch ve validate İç Yapısı: Dört Adımlı Çekirdek" only="jax"}

<!--en:8a0d2cde-3-->
[Mini Yığın Başına Yürütme]{.kicker}

<!--en:84f6b25e-->
- **Derlenmiş adım:** `_trainer_train_step`, tümü `@nnx.jit` ile derlenmiş tek bir XLA hesaplaması içinde olmak üzere `nnx.grad(..., has_aux=True)` ile kaybı ve gradyanları hesaplar ve optimize ediciyi günceller.

<!--en:631dc0d5-2-->
- **İnce dış döngü:** `fit_epoch` yalnızca derlenmiş adıma mini yığınları besler ve döndürülen her ölçütü büyüklük ağırlıklı `Averager` içine ekler.

<!--en:a9f2a183-->
::: {.slide title="fit_epoch ve validate İç Yapısı: Dört Adımlı Çekirdek" only="mxnet"}

<!--en:8a0d2cde-4-->
[Mini Yığın Başına Yürütme]{.kicker}

<!--en:38b18b6b-->
- **Mini yığın başına dört adım:** `fit_epoch` ileri geçişi ve kaybı `autograd.record()` altında kaydeder, `backward()` çağırır ve kaybımız zaten bir mini yığın ortalaması olduğundan `self.optim.step(1)` uygular.

<!--en:af558fee-->
- **Sınırlı eşzamansızlık:** Önceki yığının kaybını beklemek (`wait_to_read()`) Python'u MXNet'in eşzamansız arka ucunun en fazla bir mini yığın önünde tutar.

<!--en:fcf6b2de-->
::: {.slide title="ProgressBoard Canlı Çizim Arayüzü"}

<!--en:6db02ea3-->
[Eğitim İlerlemesini Görselleştirme]{.kicker}

<!--en:32e1a467-->
`ProgressBoard` canlı eğitim ve doğrulama eğrilerini yerinde yeniden çizer:

<!--en:93e741a1-->
::: {.slide title="ProgressBoard: Çizim Koordinatları ve Başsız Kip"}

<!--en:6db02ea3-2-->
[Eğitim İlerlemesini Görselleştirme]{.kicker}

<!--en:08aecc6d-->
- **Dönem ortası eğitim ve dönem sonu doğrulama:**
  `'train_loss'` eğrisini $x = \text{epoch} + 0.5$ ve
  `'val_loss'` eğrisini $x = \text{epoch} + 1.0$ noktasında çizmek her eğriyi parametrelerinin değerlendirildiği ortalama zaman noktasıyla hizalar.

<!--en:7ed3a992-->
- **Başsız / tarama kipi:** `trainer.board.display = False` ayarı şekil çizimini kapatırken hiperparametre taramaları için `trainer.history` sözlüğünü doldurmayı sürdürür.

<!--en:fa6aa5b5-->
::: {.slide title="Uçtan Uca Kontrol: LinearRegressionScratch Eğitimi"}

<!--en:967cbd68-->
[Sıfırdan Kıyaslamayı Yeniden Üretme]{.kicker}

<!--en:d9af4fa1-->
`LinearRegressionScratch(2, lr=0.03)` üzerinde `Trainer(max_epochs=10)`, dönem başına $7\times$ yakınsamayı ve yaklaşık $10^{-3}$ payı içinde parametre geri kazanımını yeniden üretir:

<!--en:800146c7-->
- **Örtüşen eğitim ve doğrulama eğrileri:** Yalnızca $3$ parametre ve $1{,}000$ örnekle ezberleme olanaksızdır ve doğrulama kaybı eğitim kaybını $\sigma^2/2 = 5 \times 10^{-5}$ tabanına dek izler.

<!--en:02706483-->
- **Özlü gerçekleştirime hazır:** Bir sonraki bölüm `SyntheticRegressionData` veya `Trainer` sınıflarına hiç dokunmadan yerleşik katmanları, kayıpları ve optimize edicileri devreye alır.

<!--en:e68e959b-->
::: {.slide title="Kavram Kontrolü: Averager Matematiği, Eğri Zamanlaması ve Tasarım"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:3ae10682-->
Nesne yönelimli eğitim düzeneğine ilişkin kavrayışınızı şu üç soruyla sınayın:

<!--en:9e3959c9-->
1. **Büyüklük ağırlıklı `Averager` hesabı:** $32$ büyüklüğünde mini yığınlara ayrılmış $1{,}000$ doğrulama örneğinde ($32$ örnekli $31$ yığın ve $8$ örnekli $1$ yığın), $31$ tam yığının her birinin ortalama kaybının $0.010$, son $8$ örnekli yığının ortalama kaybının ise $0.050$ olduğunu varsayın. `Averager` hangi dönem ortalamasını bildirir ve $32$ yığın ortalamasının ağırlıksız ortalaması ne bildirirdi?

<!--en:fba5f9f5-->
2. **Başlangıçta eğitim kaybı neden doğrulama kaybının üzerinde durur?** 1. dönemde her iki ayrım da bire bir aynı dağılımdan geldiği halde çizilen eğitim kaybı neden çoğu zaman doğrulama kaybından *daha yüksekte* durur?

<!--en:47c1a7fb-->
3. **Nereden genişletilir?** (a) Kaybın yanında sınıflandırma doğruluğunu da bildirmek, (b) SGD'den Adam optimize edicisine geçmek ya da (c) doğrulama kaybı düzleştiğinde erken durdurma eklemek için hangi sınıfı ve metodu değiştirirsiniz?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:e6257a93-->
1. `Averager`, $(992 \times 0.010 + 8 \times 0.050) / 1000 = 0.01032$ bildirir. Ağırlıksız yığın ortalaması ise $(31 \times 0.010 + 1 \times 0.050) / 32 = 0.01125$ bildirir; $8$ gürültülü örnek gerçek ağırlığının $4\times$ katını aldığı için $9\%$ fazla tahmin oluşur.

<!--en:f59e697a-->
2. `fit_epoch()` eğitim kaybının dönem boyunca ortalamasını alır (1. adımdaki yüksek başlangıç kaybından başlayarak $x = 0.5$ noktasında çizilir); `validate()` ise modeli dönemin tüm $32$ gradyan adımı kaybı düşürdükten *sonra* değerlendirir ($x = 1.0$ noktasında çizilir).

<!--en:4b7f4aae-->
3. (a) `{'loss': ..., 'acc': ...}` döndürmek üzere `Module.validation_step` metodunu geçersiz kılın; (b) `Module.configure_optimizers` metodunu değiştirin; (c) `self.history['val_loss']` listesini incelemek için `Trainer.fit` metodundan bir kez alt sınıf türetin; hiçbir model veya veri kümesi sınıfının değişmesi gerekmez.

<!--en:ba43a2dd-->
::: {.slide title="Özet ve Temel Çıkarımlar"}

<!--en:d018528e-->
[Özet]{.kicker}

<!--en:81abff0c-->
| Sınıf / yardımcı araç | Temel sorumluluk | Önlenen temel tuzak | Kitabın geri kalanıyla sözleşme |

<!--en:40fdfbb0-->
| **`@add_to_class` ve `HyperParameters`** | Artımlı metot bağlama; otomatik `self.<arg>` ataması | 60 satırlık yekpare hücreleri ve kurucu basmakalıp kodunu ortadan kaldırır | Her `Module`, `DataModule` ve `Trainer` tarafından miras alınır |

<!--en:259780c9-->
| **`d2l.Module`** | Parametreleri, `forward`, `loss`, `training_step` ve optimize ediciyi tutar | Saf dönüş sözleşmesi (`as_metrics`) modelleri kayıt işleminden ayrık tutar | Kitaptaki tüm sinir ağlarının temel sınıfıdır |

<!--en:6c57f313-->
| **`d2l.DataModule`** | Ayrımları kapsüller ve çok dönemli yükleyiciler döndürür | 1. dönemden sonra tek geçişlik üretecin sessizce tükenmesini önler | Yapay, tablosal, görsel ve dizi veri kümelerinin temel sınıfıdır |

<!--en:1ab03b7c-->
| **`d2l.Averager`** | Aygıt üzerinde $\sum_b n_b \bar{L}_b / \sum_b n_b$ biriktirir | Kısmi son mini yığınların ($n_B < |\mathcal{B}|$) dönem ortalamasını çarpıtmasını önler | Tüm görevlerde `fit_epoch` ve `validate` içinde kullanılır |

<!--en:e5735b51-->
| **`d2l.Trainer`** | Dönem döngülerini çalıştırır, `history` ve `ProgressBoard` kaydeder | Kaydedilen ölçütlerin her yığının gradyan çizgesini tutmasını engeller | `trainer.fit(model, data)` ile her `Module` ve `DataModule` çiftini uydurur |
