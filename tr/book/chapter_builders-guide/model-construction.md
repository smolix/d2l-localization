<!--en:986eb32f-->
# Modüller ve Model İnşası

<!--en:7d9b893f-->
:numref:`sec_mlp-implementation` içindeki çok katmanlı algılayıcı, elle yönetilebilecek kadar küçük yalnızca dört parametre dizisine sahipti. Gerçek dünya mimarileri çok daha karmaşıktır. Bilgisayarlı görü için modern bir artık ağ onlarca veya yüzlerce katmanı üst üste dizer; 32 özdeş Transformer bloğu boyunca 8 milyar parametre barındıran Llama 3 8B :cite:`Grattafiori.Dubey.Jauhri.ea.2024` gibi bir dil modeli ise ağırlıklarını 291 ayrı diziye dağıtır. Bu dizilerin her birinin optimize ediciye ulaşması, kontrol noktalarına yazılması ve GPU'ya taşınması gerekir. Daha da kötüsü, bir diziyi atlamak hiçbir sözdizimi hatası üretmez: o dizi sessizce eğitilmeden veya kaydedilmeden olduğu yerde kalır.

<!--en:bf206375-->
Derin öğrenme çerçeveleri bu kayıt tutma sorununu tek bir özyinelemeli soyutlamayla çözer: *modül*. Bir modül tek bir katmanı, bir katman grubunu veya tüm bir modeli temsil edebilir. Parametreleri ve alt modülleri barındırır; ayrıca girdileri çıktılara eşleyen bir ileri hesaplama tanımlar. Modüller başka modüllerin içine yerleşebildiği için her mimari bir modül ağacı oluşturur (:numref:`fig_blocks`). Her alt modül üst modülüne düzgünce *kaydedildiği* sürece tüm çerçeveler bu ağacı dolaşarak bütün parametreleri keşfeder.

<!--en:7d26260e-->
Bu bölüm uygulamalıdır; daha önce özel modüller yazmış okurlar temel kısımlara hızlıca göz gezdirebilir. Ancak kayıt mekanizmasının nasıl çalıştığını ve nasıl sessizce başarısız olduğunu atlamayın, çünkü bu hataya düşmek son derece kolaydır. Ayrıca özel ileri hesaplamaların (artık bağlantılar gibi) nasıl yazılacağını, tembel ilklemenin şekilleri çalışma anında nasıl çıkarsadığını ve mimari hiperparametrelerin derli toplu bir yapılandırma nesnesine nasıl ayrılacağını da gösteriyoruz. Sonraki bölümler parametre sayma (:numref:`sec_parameters`), ağırlık ilkleme (:numref:`sec_init_param`), kontrol noktası kaydetme (:numref:`sec_read_write`) ve modelleri GPU'lara yerleştirme (:numref:`sec_use_gpu`) için aynı ağaç dolaşımını yeniden kullanır.

<!--en:3e7fa56c-->
![Bu bölümün sonunda kurduğumuz artık MLP'nin modül ağacı. Her ayrıt, üst modülün alt modülü kaydettiği adı taşır ve kökten bir parametreye giden adlar yolu o parametrenin adıdır; burada `1.body.0.weight`. 2'den 4'e kadar olan bloklar 1. bloğu tekrarlar.](../img/bg-module-names.svg)

<!--en:cda27237-->
## Modül Soyutlaması

<!--en:672f0b89-->
### Sıralı Kapsayıcılar ve Kayıt Defteri

<!--en:66d0b2e9-->
:numref:`sec_oo-design` itibarıyla yazdığımız her model bir modüldü: `d2l.Module`, her çerçevenin temel modül sınıfından türetilir. Bir katman hattını birleştirmenin en hızlı yolu, alt modüllerini arka arkaya zincirleyen *sıralı kapsayıcı* kullanmaktır. Aşağıda :numref:`sec_mlp-implementation` ile eşleşecek biçimde 256 ReLU birimli tek bir gizli katmana ve 10 çıktıya sahip bir MLP kuruyor ve içeriye her biri 20 öznitelikli iki örnekten oluşan bir mini yığın veriyoruz.

<!--en:47fb3413-->
Gluon'da temel sınıf `nn.Block` sınıfıdır, `nn.Sequential` katmanları `add` ile ekler ve `initialize()` ilk çağrıdan önce parametreleri hazırlar (:numref:`sec_lazy_init`).

<!--en:ebd9ce5d-->
PyTorch'ta temel sınıf `nn.Module` sınıfıdır ve `nn.Sequential` argüman olarak verilen katmanları zincirler.

<!--en:9a79a46c-->
Keras'ta temel sınıf `tf.keras.layers.Layer` sınıfıdır (eğitim metotları `tf.keras.Model` üzerindedir) ve `tf.keras.Sequential` bir katman listesini zincirler.

<!--en:4b13f34e-->
Flax NNX'te temel sınıf `nnx.Module` sınıfıdır, `nnx.Sequential` argümanlarını zincirler ve katmanlar `rngs` kullanarak kurulum anında parametre ayırır.

<!--en:52e05fa0-->
Arka planda kapsayıcı, alt modüllerini adları alt modüllere eşleyen sıralı bir *kayıt defterinde* saklar ve ileri geçişi bu tabloyu eklenme sırasıyla dolaşır.

<!--en:a044a938-->
Bloğu yazdırmak, alt modüllerini dizinle (`0`, `1`) anahtarlanmış olarak görüntüler.

<!--en:57c6bea6-->
`named_children`, `(name, module)` çiftlerini (`'0'`, `'1'`, `'2'`) üretir.

<!--en:7b983492-->
Keras alt modülleri otomatik üretilen adlarla `net.layers` içinde saklar.

<!--en:9cca1e43-->
`nnx.state(net, nnx.Param)`, her parametreyi `layers` içindeki yoluyla listeler.

<!--en:f5a977e9-->
Model üzerindeki her ağaç dolaşımı bu kayıt defterinden başlar. Optimize edici için parametreleri toplamak, ağırlıkları diske serileştirmek ve tensörleri bir GPU'ya taşımak, kayıtlı alt modüller üzerinden en uçtaki yaprak parametrelere kadar özyinelemeli olarak iner. Bu işlemler açısından kayıtsız bir katman hiç yokmuş gibidir.

<!--en:ada682c2-->
### Modül Sınıfının Alt Sınıfları

<!--en:89e15731-->
Sıralı bir kapsayıcı doğrusal zincirleri temiz biçimde yönetir; ancak pek çok mimari dallanır, birleşir veya bileşenleri yeniden kullanır. Düz bir zincirin ötesindeki her yapı için çerçevenin temel modülünden bir alt sınıf türetir ve iki metot gerçekleştiririz: alt modülleri oluşturan bir yapıcı ve verinin bunlar içinden nasıl akacağını belirten bir ileri geçiş metodu.

<!--en:46046445-->
Gluon'da ileri geçiş metodu `forward` metodudur.

<!--en:967a99bc-->
PyTorch'ta ileri geçiş metodu `forward` metodudur.

<!--en:f2c88f80-->
Keras'ta ileri geçiş metodu `call` metodudur.

<!--en:6c62ddea-->
Flax NNX'te ileri geçiş metodu `__call__` metodudur.

<!--en:0feda807-->
Aynı MLP'yi bir kez daha yazalım:

<!--en:1edf8555-->
`MLP` sınıfından bir örnek oluşturup `net(X)` çağrısını yapmak özel ileri geçiş metodumuza yönlendirilir ve $2 \times 20$ boyutlu `X` girdi yığınını `(2, 10)` şekilli bir çıktı tensörüne eşler:

<!--en:c1205484-->
MXNet'te `net.initialize()` önce parametreleri oluşturur.

<!--en:e0cdcdc2-->
JAX'te yapıcı açık bir `nnx.Rngs` argümanı alır.

<!--en:ca0193bc-->
Perde arkasında asıl yükü iki mekanizma taşır. Birincisi, `self.hidden = ...` ataması sıradan bir Python öznitelik saklama işlemi değildir: temel modül `__setattr__` aracılığıyla atamayı yakalar, değerin bir modül olduğunu fark eder ve onu ilgili öznitelik adıyla (`hidden` ve `out`) kaydeder. Her iki katmanın parametrelerinin optimize ediciye ulaşması için bu otomatik kayıt tek başına yeterlidir. İkincisi, hiçbir zaman bir geri geçiş metodu yazmamız gerekmez: otomatik türev alma (:numref:`sec_autograd`), ileri geçiş sırasında yapılan işlemlerden gradyanları doğrudan türetir.

<!--en:1f2852f2-->
Bir modülü her zaman `net(X)` biçiminde çağırın.

<!--en:f865e868-->
`forward` metodunu doğrudan çağırmak, `__call__` metodunun çalıştırdığı kancaları atlar (:numref:`sec_repro`).

<!--en:4e77c132-->
`call` metodunu doğrudan çağırmak, ilk çağrıda ertelenmiş değişkenleri oluşturan `__call__` metodunu atlar (:numref:`sec_lazy_init`).

<!--en:0f3eecde-->
## Modül Kapsayıcıları

<!--en:4bc16e58-->
### Kapsayıcı Yazma

<!--en:262ec370-->
Sıralı bir kapsayıcının yalnızca iki sorumluluğu vardır: eklenen her alt modülü kaydetmek ve girdiyi sırayla bunların içinden geçirmek. Minimal bir sürümü bizzat gerçekleştirmek, kaydın tam olarak nasıl çalıştığını ve nerede ters gidebileceğini netleştirir.

<!--en:de02ee59-->
`register_child`, bir bloğu kayıt defterine ekler (kayıt defteri zayıf başvurular tuttuğundan blokları `self._layers` canlı tutar).

<!--en:582c835a-->
`add_module` her alt modülü dizge diziniyle kaydeder ve `children()` kayıt defterini eklenme sırasıyla dolaşır.

<!--en:e82d118f-->
Keras'ın `__setattr__` metodu Python listelerinin, demetlerinin ve sözlüklerinin içini otomatik olarak tarayarak her katmanı `self.modules` içinde izler.

<!--en:f4c97958-->
`nnx.List`, bir modül dizisini `modules` altında çizge takipli bir kapsayıcı olarak sarar.

<!--en:09aff31d-->
Özel `MySequential` sınıfımız tıpkı yerleşik kapsayıcı gibi davranır:

<!--en:daa9bfc9-->
### Düz Listedeki Katmanlar

<!--en:324701e9-->
Modül kaydına aşina olmayan herkesin doğal olarak yapacağı gibi, katmanları sıradan bir Python `list` nesnesi içinde saklarsak ne olur? İleri geçiş yine liste üzerinde döngü kurabilir; ancak düz bir `list` bir modül değildir. Çerçeve onun içindeki katmanları yine de keşfedebilir mi?

<!--en:47823bc2-->
Aşağıdaki blok katmanlarını düz bir listede tutar. `net.initialize()` kayıt defterini dolaştığı için bu katmanlara ulaşamaz; bu yüzden ileri geçiş yapabilmek için bile her katmanı elle ilkliyoruz:

<!--en:472bc7a3-->
Keras'ta öznitelik taraması listelerin içine baktığı için, bir katman dizisini tutmanın olağan yolu düz listedir:

<!--en:6b853614-->
İleri geçiş başarılı olur, ancak `collect_params()` boştur. Tamamen boş bir parametre sözlüğü `Trainer` sınıfının anında hata vermesine yol açarken, *kısmen* kayıtlı bir model (dış katmanların öznitelik olduğu ve iç katmanların düz bir listede durduğu durum) eğitim sırasında sessizce başarısız olur. Böyle bir model üzerinde tek bir SGD adımı atıp hangi ağırlıkların değiştiğini kontrol ediyoruz:

<!--en:07dcffb0-->
İleri geçiş başarılı olur, ancak `__setattr__` düz bir Python `list` nesnesini modül kapsayıcısı yerine sıradan bir öznitelik olarak ele aldığı için `net.parameters()` boştur. Tamamen boş bir modelden (`torch.optim.SGD` bunu reddeder) daha kötüsü, dış katmanları öznitelik olan ve iç katmanları düz bir listede duran *kısmen* kayıtlı bir modeldir. Tek bir SGD adımı atıp hangi ağırlıkların değiştiğini kontrol ediyoruz:

<!--en:67d15464-->
Keras özniteliklere atanan Python listelerinin içini taradığı için 7946 parametrenin tamamı ($20 \cdot 256 + 256 + 256 \cdot 10 + 10$) otomatik olarak izlenir. Bunun yerine Keras'ın yasakladığı yapısal hata, model inşa edildikten *sonra* yeni bir katman eklemektir:

<!--en:f5bd1f24-->
NNX, düz bir Python listesi modül tuttuğunda kurulum anında hemen bir `ValueError` fırlatır ve çözüm olarak `nnx.List` sınıfını belirtir; böylece kısmen kayıtlı bir model hiçbir zaman sessizce oluşturulamaz:

<!--en:1e4fd6f0-->
Eğitim sırasında hangi katmanların gerçekten güncellendiğini görmek için `PartlyRegisteredMLP` içindeki dört ağırlık matrisinin tamamının görüntüsünü `before` içinde alıyor, `net(X).sum()` üzerinde tek bir geri geçiş ve ardından bir SGD adımı çalıştırıyor ve her katmanın ağırlıklarını `before` ile karşılaştırıyoruz:

<!--en:73876837-->
Yalnızca dış ağırlıklar güncellendi. Geri yayılım `self.first` katmanına ulaşmak için `self.blocks` içinden aktı, ancak `Trainer` listedeki parametreleri hiçbir zaman almadı (yine de `collect_params()` bir uyarı yazdırır). Her alt modülü `register_child` aracılığıyla kaydetmek bu hatayı düzeltir:

<!--en:eda9f2e5-->
Tek bir uyarı veya hata bile çıkmadan yalnızca dış ağırlıklar güncellendi. Geri yayılım `self.first` katmanına ulaşmak için `self.blocks` içinden aktı, ancak optimize edici orta katmanları hiçbir zaman görmedi. Listeyi `nn.ModuleList` (veya sözlükler için `nn.ModuleDict`) içine sarmak her alt modülü düzgünce kaydeder:

<!--en:548bb7e4-->
Artık 7946 parametrenin tamamı kayıtlıdır. Gluon'da alt modülleri öznitelik ataması, `nn.Sequential` veya `register_child` aracılığıyla kaydedin.

<!--en:75ce9400-->
Artık 7946 parametrenin tamamı kayıtlıdır. Düz zincirler için `nn.Sequential`, `forward` metodunuz alt modüller üzerinde elle döngü kurduğunda veya dizinleme yaptığında ise `nn.ModuleList` ya da `nn.ModuleDict` kullanın.

<!--en:39321cce-->
Keras, tüm katmanların `__init__` veya `build` içinde bağlanmasını şart koşar; bir öznitelikten erişilebilen her katman (listelerin veya sözlüklerin içindekiler dahil) otomatik olarak izlenir.

<!--en:864a3f69-->
`nnx.List` (veya eşlemeler için `nnx.Dict`) kullanıldığında 7946 parametrenin tamamı temiz biçimde kaydedilir.

<!--en:d9a91000-->
## İleri Hesaplama

<!--en:5922c9a1-->
Bir modülün ileri geçiş metodu doğrudan Python kodu olduğundan keyfi tensör işlemlerini, döngüleri, koşullu ifadeleri ve atlama yollarını çağırabilir. Bu esnekliği bir artık bağlantıyı gerçekleştirmek için kullanıyor, ardından bir çerçeve eğitim adımını derlediğinde hangi kısıtların ortaya çıktığını görüyoruz.

<!--en:eac9140e-->
### Artık Bağlantılar

<!--en:2a0a81d5-->
Düz bir zincir olmayan ve yaygın biçimde kullanılan en basit mimari, bir bloğun girdisini doğrudan çıktısına ekleyen *artık bağlantıdır* :cite:`He.Zhang.Ren.ea.2016*1`. Bloğun *gövdesini* (burada aralarında bir ReLU bulunan iki tam bağlı katman) $f$ ile gösterirsek blok şu hesabı yapar:

<!--en:6e87a024-->
$f(\mathbf{x}) = \mathbf{0}$ olduğu her durumda blok birim dönüşüme indirgenir; böylece her blok gösterimi sıfırdan yeniden kurmak yerine yalnızca bir $f(\mathbf{x})$ iyileştirmesini öğrenirken sinyaller derin blok dizileri boyunca temiz biçimde geçebilir. :numref:`sec_resnet` içindeki ResNet mimarileri bu örüntüye dayanır. Artık bağlantılar için hiçbir çerçevenin özel bir yerleşik katmana ihtiyacı yoktur: özel bir modülde bu yalnızca tek bir satırdır, `X + self.body(X)`:

<!--en:60de603c-->
![Bir artık blok. Girdi; doğrusal katman, ReLU ve doğrusal katmandan oluşan gövdeye ve birim yola ayrılır, ardından ikisi toplama işlemiyle yeniden birleşir.](../img/bg-residual-block.svg)

<!--en:3c8ec42d-->
:numref:`fig_bg_residual-block` bu bağlantı yapısını gösterir. $\mathbf{x}$ ile $f(\mathbf{x})$ değerlerini toplamak şekillerinin eşleşmesini gerektirdiğinden bir artık blok tek bir `num_hiddens` gizli genişliği alır.

<!--en:5a3453b6-->
Keras girdi genişliklerini katman kurulurken çıkarsar, dolayısıyla bu kısıt çağıran tarafa düşer: `num_hiddens` dışında bir sütun sayısına sahip girdi toplama işleminin hata vermesine yol açar.

<!--en:b3997517-->
Bir ileri geçiş metodu ne girdi ne de eğitilebilir parametre olan değerlere de bağlı olabilir. Skaler bir sabit sıradan bir Python özniteliği olarak yaşayabilirken, veriden izlenen bir tensörün (çalışma anı girdi istatistikleri gibi) optimize edici güncellemeksizin modelle birlikte kontrol noktalarına kaydedilmesi ve aygıtlar arasında taşınması gerekir. Bu tür eğitilemeyen *tamponların* nasıl kaydedileceğini :numref:`subsec_params_buffers` içinde ele alıyoruz.

<!--en:df0d8080-->
### Anında ve Derlenmiş Yürütme

<!--en:f4971e04-->
Şimdiye kadar ileri geçişlerimiz her seferinde bir işlem yürüterek normal Python kodu gibi çalıştı. Ancak Python ek yükünü ortadan kaldırmak ve işlemleri kaynaştırmak için çerçeveler bir hesaplamayı bir kez izleyip derlenmiş çizgeyi sonraki çağrılarda yeniden oynatabilir. Bu hızlanma bir ödünleşimle gelir: derlenmiş yürütme, ileri geçiş içindeki veriye bağlı Python denetim akışını kısıtlar.

<!--en:0f653f04-->
Hem Gluon `Block` hem de PyTorch `nn.Module` varsayılan olarak *anında* kipinde çalışır ve Python deyimlerini satır satır yürütür; bu nedenle veriye bağlı denetim akışı tıpkı NumPy gibi çalışır (çizge derlemesini :numref:`chap_performance` içinde ele alıyoruz).

<!--en:fecd9d53-->
Doğrudan çağrılar anında çalışır, ancak `d2l.Trainer` somut değerleri olmayan sembolik tensörler üzerinde `call` metodunu bir kez izleyerek eğitim adımlarını `tf.function` ile derler. Keras `Layer.call` içinde AutoGraph uygulamadığından, tensör değerlerine bağlı bir Python `while` döngüsü izleme sırasında başarısız olur:

<!--en:dd8fde7b-->
Doğrudan çağrılar anında çalışır, ancak `d2l.Trainer` şekil ve veri tipi taşıyan fakat değer taşımayan soyut *izleyiciler* üzerinde `__call__` metodunu bir kez izleyerek eğitim adımlarını `nnx.jit` ile derler. Bir Python `while` döngüsünde bir izleyici üzerinden dallanmak hata üretir:

<!--en:0c994920-->
Anında yürütme veriye bağlı döngüyü çalıştırırken, izleme sembolik bir tensörü veya izleyiciyi Python `bool` değerine dönüştürmeyi reddeder (`tf.while_loop` ya da `jax.lax.while_loop` gerektirir). `self.modules` üzerinde gezinmek gibi durağan model yapısı üzerindeki döngüler ise izleme anında temiz biçimde açılır.

<!--en:83ca1c82-->
## Tembel İlkleme

<!--en:e4682de1-->
### Veriden Şekil Çıkarımı

<!--en:042109af-->
Birçok katman kütüphanesi, bir katmanın kurulum anında yalnızca çıktı boyutunu belirtmesine ve girdi genişliğini ilk mini yığından çıkarsamasına olanak tanır.

<!--en:67665810-->
İlk ileri geçişten önce `nn.Dense(256)`, bilinmeyen `-1` girdi boyutuna sahip parametre yer tutucuları oluşturur:

<!--en:17f1dee5-->
İlk ileri geçişten önce `nn.LazyLinear(256)`, şekli olmayan bir `UninitializedParameter` tutar:

<!--en:d7e74594-->
İlk çağrıdan önce `Dense(256)` henüz hiçbir değişken ayırmaz:

<!--en:0463f247-->
NNX katmanları açık girdi ve çıktı genişlikleri gerektirir ve parametrelerini `__init__` içinde hemen ayırır.

<!--en:58162174-->
İlk `X` mini yığınını ağdan geçirmek şekilleri katmandan katmana aktarır ve her ağırlık tensörünü somutlaştırır:

<!--en:ca5ee176-->
### Deneme Geçişi Sonrasında İlkleme

<!--en:c9e15c74-->
Tembel katmanlar bizi girdi boyutlarını katmandan katmana elle taşımaktan kurtarır; nitekim bu işlem derin modellerde hızla hataya açık hale gelir. Bunun karşılığında veri ağdan akana kadar parametreler var olmaz: ilk geçişten önce parametre sayılarını inceleyemez veya Xavier ilklemesi (:numref:`subsec_xavier`) gibi şekle bağlı ilkleyicileri çalıştıramayız. Bu nedenle tembel bir modelin ilkleyicisinin ya baştan kaydedilmesi ya da her şekli somutlaştıran bir *deneme geçişi* (çıktısı atılan sahte bir mini yığın üzerinde yapılan tek bir ileri geçiş) sonrasında uygulanması gerekir.

<!--en:c69436d6-->
`net.initialize(init.Xavier())` ilkleyiciyi baştan kaydeder ve ilk ileri geçişte otomatik olarak uygular.

<!--en:9ed31f31-->
`d2l.Module.apply_init`, tembel şekilleri somutlaştırmak için gradyan izlemeden tek bir ileri geçiş çalıştırır, ardından `self.apply` aracılığıyla modül ağacı boyunca bir ilkleyici geri çağrısı uygular:

<!--en:bffe870b-->
Keras katmanları kurulum anında `kernel_initializer` argümanını alır ve `build` çalıştığında (ilk veri çağrısında ya da `net.build((None, 20))` ile) bunu uygular.

<!--en:76883333-->
`nnx.Linear`, `kernel_init` argümanını alır ve ağırlıkları yapıcı içinde hemen çeker.

<!--en:6df1d75e-->
`nn.Module.apply(fn)`, alt modüller üst modüllerinden önce gelecek biçimde ağacın her modülü üzerinde `fn` fonksiyonunu çağırır: ağaç üzerinde dolaşım olan bir görev daha. Xavier tekdüze ilkleyicisiyle `apply_init` kullanımı şöyledir:

<!--en:bb4f3193-->
Ne zaman tembel katmanları, ne zaman açık boyutları kullanmalıyız? Tanımadığımız veri kümeleri üzerinde hızlı prototipleme yaparken tembel katmanlar kullanışlıdır. Parametrelerini saymak, programatik olarak ilklemek veya sahte veriye gerek duymadan bir yapılandırma dosyasından örneklemek istediğimiz üretim modellerinde ise açık girdi ve çıktı genişlikleri bildirmek daha temizdir; bu bölümün geri kalanında da bu kuralı benimsiyoruz.

<!--en:7c2e446f-->
## Yapılandırmadan Modeller

<!--en:0109468f-->
### Yapılandırmalar ve Kurucular

<!--en:8d31b8df-->
Eğitilmiş bir modeli yalnızca kaydedilmiş ağırlık tensörlerinden yeniden kurabilir miyiz? Tam olarak değil. Eğitilmiş bir model hem sayısal dizilerden hem de onları yorumlayan koddan oluşur. Daha önce yazdığımız her genişlik ve derinlik doğrudan yapıcı çağrılarının içine sabitlenmişti; bir ağırlık dosyası bu seçimleri yalnızca dolaylı olarak yansıtır (tensör şekilleri katman genişliklerini ortaya koyar, ancak dizilerdeki hiçbir bilgi ReLU ile tanh arasındaki seçim gibi parametresiz bir tercihi göstermez).

<!--en:7b055e8e-->
Deneyler arasında değişen mimari hiperparametreler bu nedenle metriklerle birlikte günlüğe kaydedilebilen ve kontrol noktalarının yanına saklanabilen özel bir *yapılandırma* nesnesine aitken, topolojinin kendisi (her bloğun ne hesapladığı ve blokların birbirine nasıl bağlandığı) kod içinde yaşar. Aşağıda bir Python `dataclass` sınıfı dört mimari alanı yakalar ve bir `build` üretim fonksiyonu herhangi bir yapılandırmayı eksiksiz bir modül ağacına dönüştürür:

<!--en:e0efcad6-->
Tek bir yapılandırma, mimarinin bir örneğini eksiksiz olarak belirtir: `num_inputs` boyutundan `num_hiddens` boyutuna bir girdi izdüşümü, `num_blocks` adet artık blok ve bir çıktı başlığı. `blocks` değişkeninin geçici bir Python listesi olarak başladığına dikkat edin; burada listeyi sıralı kapsayıcının içine açmak her bloğu anında kaydettiği için bu tamamen güvenlidir. Her katman hem girdi hem de çıktı genişliğini belirttiğinden deneme geçişine gerek kalmadan parametreleri hemen inceleyip sayabiliriz.

<!--en:53d792fa-->
Ortaya çıkan model, 784 boyutlu vektörlerden (düzleştirilmiş Fashion-MNIST görüntüleri gibi) oluşan bir mini yığını 10 çıktı logitine eşler:

<!--en:5efeea02-->
### Parametreleri Sayma

<!--en:ed901dd6-->
Bir yapılandırma ayrıca henüz hiç bellek ayırmadan modelin tam parametre sayısını kâğıt üzerinde hesaplamamıza olanak tanır. Girdi izdüşümü $784 \cdot 256 + 256 = 200{,}960$ parametreye sahiptir, her artık blok toplam $2 \cdot (256 \cdot 256 + 256) = 131{,}584$ parametre içeren iki yoğun katman barındırır ve çıktı katmanı $256 \cdot 10 + 10 = 2{,}570$ parametre ekleyerek toplamda

<!--en:d6c17477-->
parametre verir; bu toplamda ağırlık artık bloklardadır. Modeli büyütmek artık model kodunu düzenlemek yerine yalnızca iki yapılandırma alanını değiştirmeyi gerektirir ve parametre ağacını dolaşmak hesabımızı doğrular:

<!--en:00a3ae7f-->
Gizli genişliği iki katına çıkarmak her bloğun içindeki parametre sayısını dört katına çıkarır ve blok sayısını iki katına çıkarmak bu toplamı yeniden ikiye katlar; dolayısıyla daha büyük yapılandırma altı kattan fazla parametre içerir. Gerçek dünyadaki temel modeller de bire bir aynı örüntüyü izler: 8B dil modelimiz, modül ağacını somutlaştıran kurucu koduyla eşleştirilmiş derli toplu bir yapılandırmayla (örneğin 32 blok, 4096 gizli genişlik) tanımlanır.

<!--en:f818133d-->
Bir yapılandırmanın gerçekleştirim kodunu değil, hiperparametreleri sakladığını unutmayın. Bir modeli kontrol noktasından geri yüklemek üç parçanın tamamını gerektirir: ağırlıklar, yapılandırma ve eşleşen `build` fonksiyonu ile blok tanımları. :numref:`sec_read_write` içinde ağırlıkları ve yapılandırmayı birlikte kaydediyoruz; kod tarafını ise sürüm denetimi üstlenir.

<!--en:7bc672a3-->
Şimdiye kadar içlerinde ne yaşadığına bakmaksızın yalnızca parametrelerin yerini bulduk ve sayısını hesapladık. :numref:`sec_parameters` içinde bir modelin barındırdığı tensörlerin içini açıyor, eğitimin ne kadar bellek tükettiğini hesaplıyor ve ağırlıkların nasıl paylaşılacağını veya dondurulacağını görüyoruz.

<!--en:30ac03ff-->
## Özet

<!--en:132156e8-->
Model inşasını üç temel fikir taşır. Birincisi, her sinir ağı her parametresi kökten gelen yoluyla benzersiz biçimde adreslenen bir modül ağacıdır. İkincisi, optimize ediciler, kontrol noktaları ve aygıt aktarımlarının tümü kayıtlı alt modülleri dolaşarak çalışır; dolayısıyla katmanları kayıtsız bir kapsayıcının içine gizlemek onları eğitimden ve kaydetme işleminden sessizce dışlar. Üçüncüsü, değişken boyutları bir `build` fonksiyonuyla eşleştirilmiş hafif bir yapılandırmaya ayırmak mimarilerin günlüğe kaydedilmesini, ölçeklenmesini ve yeniden üretilmesini kolaylaştırır. Bu temellerin üzerinde özel ileri geçiş metotları (derlenmiş yürütmedeki izleme kısıtlarına tabi olmak üzere) bize tam Python esnekliği sunarken, tembel katmanlar şekil oluşturmayı bir deneme geçişine erteleme pahasına hızlı deneyler için kolaylık sağlar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:41107b3c-->
1. [code] **Kayıtsız modüller.** `PlainListMLP` içindeki düz liste, katmanlarını `collect_params()`, `initialize()` ve `save_parameters` dışında tutar ve `collect_params()` bu konuda uyarı verir. İki ek işlemin modele ne yapacağını önce öngörün, ardından doğrulayın.
    1. Yeni bir `PlainListMLP` içinden bir yığın geçirin, `net.cast('float64')` çağrısını yapın, `net.layers[0].weight.data()` veri tipini kontrol edin ve modelden bir `float64` yığını geçirin.
    1. `load_parameters` metodu `save_parameters` metodunun tersidir: kaydedilmiş bir parametre dosyasını modele okur. Bir `RegisteredListMLP` üzerinden tek bir ileri geçiş çalıştırın, `save_parameters` ile kaydedin ve dosyayı `load_parameters` ile yeni bir `PlainListMLP` içine yükleyin.
    1. Bu başarısızlıklardan hangileri sessizdir ve hangileri hata üretir? Her ikisini de aynı eksik kayıt üzerinden açıklayın.

<!--en:fc6800b8-->
1. [code] **Kayıtsız modüller.** `PlainListMLP` içindeki düz liste, katmanlarını `net.parameters()`, `net.to(device)` ve `net.state_dict()` dışında tutar. Üç ek işlemin modele ne yapacağını önce öngörün, ardından doğrulayın.
    1. `net.apply(init_xavier)` çağrısını yapın ve `net.layers[0]` ağırlığının değişip değişmediğini kontrol edin.
    1. Listedeki `nn.ReLU()` sonrasına `nn.Dropout(0.5)` ekleyin, `net.eval()` çağrısını yapın ve aynı girdiyi modelden iki kez geçirin.
    1. `load_state_dict` metodu `state_dict` metodunun tersidir: kaydedilmiş tensörlerden oluşan bir sözlüğü modele kopyalar. `net.load_state_dict(ModuleListMLP().state_dict())` çağrısını yapın.
    1. Bu başarısızlıklardan hangileri sessizdir ve hangileri hata üretir? Üçünü de aynı eksik kayıt üzerinden açıklayın.

<!--en:895beafc-->
1. [code] **Kayıtsız modüller.** Keras, yapıcının bir özniteliğe atadığı katmanı izler, ancak `call` *içinde* oluşturulan bir `Dense` katmanını izlemez. Böyle bir model şikâyet etmeden çalışır. Bir tane yazın, çağırdıktan sonra `len(net.trainable_variables)` değerini kontrol edin, bir optimize edicinin neyi eğiteceğini ve iki çağrı arasında katmanın ağırlıklarına ne olduğunu açıklayın.

<!--en:8d744c06-->
1. [code] **Kayıtsız kapsayıcılar.** NNX, modül tutan düz bir Python listesini reddeder ve onarım olarak `nnx.List` ile `nnx.data` seçeneklerini belirtir.
    1. `ListMLP` sınıfını iki kez yeniden yazın: birinde iki katmanı
       `'hidden'` ve
       `'out'` anahtarlı bir `nnx.Dict` içinde, diğerinde düz listeyi `nnx.data` ile sarılmış biçimde tutun. Her iki sürümde de 7946 parametrenin tamamının `nnx.state(net, nnx.Param)` içinde göründüğünü doğrulayın.
    1. İki sürümün parametre yollarını `ListMLP` yollarıyla karşılaştırın. Bir kontrol noktası durumu yollardan dizilere giden bir eşleme olarak saklar. İki yeniden yazımdan hangisi `ListMLP` üzerinden kaydedilmiş bir kontrol noktasını geri yükleyebilir ve neden?

<!--en:04a352de-->
2. **Bir artık bloğu genişletmek.** `ResidualBlock`, girdi ve çıktı genişliklerinin eşleşmesini gerektirir. Bir bloğun $d$ genişliğini daha büyük bir $d'$ genişliğine eşlediğini, dolayısıyla gövdesinin $d'$ genişlikli bir katmanla bittiğini ve atlama yolunun da $d'$ genişliği üretmesi gerektiğini varsayalım. Bu atlama yolunu kurmak için parametreli bir yol ve parametresiz bir yol verin. Her biri için ek parametreleri sayın ve hangi çıktı koordinatlarının birim yolu almaya devam ettiğini belirtin.

<!--en:e4d31e2a-->
3. [code] **Sıfırdan bir modül.** ● Hiçbir çerçeve temel sınıfı kullanmadan düz Python ve NumPy ile bir diziyi saran bir `Parameter` sınıfı ve `__setattr__` metodu atanan her `Parameter` veya `Module` nesnesini kaydeden minimal bir `Module` sınıfı yazın. `Module` sınıfına kayıtlı alt modüllere özyinelemeli olarak inen bir `parameters()` metodu ekleyin. Bir ağırlık ve bir ek girdi tutan `Module` alt sınıfı `Linear` yazın, bunun iki örneğinden iki katmanlı bir MLP kurun ve `parameters()` çağrısının dört dizinin tamamını döndürdüğünü doğrulayın. Ardından iki katmanı düz bir listede saklayın, `parameters()` metodunun ne döndürdüğünü kontrol edin ve liste sürümünün de dört dizinin tamamını bulması için `Module` sınıfını genişletin.

    *CMU 10-714, [Ödev 2](https://github.com/dlsyscourse/hw2), Soru 2 kapsamından uyarlanmıştır.*

<!--en:e7aab761-->
4. [code] **Tembel girdi genişliği.** `nn.Dense(256, activation='relu')` ve `nn.Dense(10)` tutan bir `nn.Sequential` kurun, `initialize()` çağrısını yapın ve içinden önce 20 öznitelikli bir yığın, ardından 30 öznitelikli bir yığın geçirin. Sonucu, ilk ileri geçişin her katmana ne yaptığı üzerinden açıklayın. Daha sonra ilk katmandan sonraki tüm katmanları paylaşırken her iki genişlikteki girdileri de kabul eden bir model tanımlayın.

<!--en:f6963bdc-->
4. [code] **Tembel girdi genişliği.** `net = nn.Sequential(nn.LazyLinear(256), nn.ReLU(), nn.LazyLinear(10))` ağını kurun ve içinden önce 20 öznitelikli bir yığın, ardından 30 öznitelikli bir yığın geçirin. Sonucu, ilk ileri geçişin her katmana ne yaptığı üzerinden açıklayın. Daha sonra ilk katmandan sonraki tüm katmanları paylaşırken her iki genişlikteki girdileri de kabul eden bir model tanımlayın.

<!--en:e598fbeb-->
4. [code] **Tembel girdi genişliği.** `tf.keras.layers.Dense(256, activation='relu')` ve `tf.keras.layers.Dense(10)` tutan bir `tf.keras.Sequential` kurun ve içinden önce 20 öznitelikli bir yığın, ardından 30 öznitelikli bir yığın geçirin. Sonucu, ilk ileri geçişin her katmana ne yaptığı üzerinden açıklayın. Daha sonra ilk katmandan sonraki tüm katmanları paylaşırken her iki genişlikteki girdileri de kabul eden bir model tanımlayın.

<!--en:550b8fd7-->
4. [code] **Paylaşılan alt modüller.** Tek bir alt modülü birden fazla noktada yeniden kullanmak :numref:`fig_blocks` içindeki modül ağacını bir çizgeye dönüştürür. Aynı alt modülü iki noktada kullanan küçük bir ağ kurun. Önce öngörün, ardından doğrulayın: paylaşılan alt modülün parametre kümesi `nnx.state(net, nnx.Param)` içinde bir kez mi yoksa iki kez mi görünür? `nnx.split(net)` fonksiyonu bir modülü durağan çizge tanımı ile durumuna ayırır, `nnx.merge` ise bu ikisinden bir modülü yeniden kurar. Böyle bir gidiş dönüş sonrasında bu iki nokta `is` ile kontrol edildiğinde hâlâ tek bir nesne midir?

<!--en:aa93c36f-->
[Tartışmalar](https://d2l.discourse.group/t/36752)

<!--en:2f7264e4-->
Modüller ve Model İnşası<br>**modül ağaçları · alt modül kaydı · kapsayıcılar · artık bloklar · tembel şekiller · yapılandırmalar**

<!--en:b7c373ba-->
::: {.slide title="Modeller Neden Özyinelemeli Kayıt Tutma Soyutlamasına İhtiyaç Duyar?"}

<!--en:cd4a7eba-->
[Motivasyon ve Ölçek]{.kicker}

<!--en:e7fff520-->
- **Yüzlerce dağıtık ağırlık tensörü:** Llama 3 8B, her biri 9 parametre dizisi içeren 32 Transformer bloğunu ve 3 dış diziyi üst üste dizerek toplam $32 \times 9 + 3 = 291$ ayrı tensör barındırır.

<!--en:71cac550-->
- **Ya hep ya hiç yaşam döngüsü:** Her tensör optimize edicinin keşfine açık olmalı, kontrol noktalarına serileştirilmeli, ilklenmeli ve GPU belleğine aktarılmalıdır.

<!--en:62645375-->
- **Sessiz hata tehlikesi:** Bir ağırlık dizisini modül kayıt defterinden atlamak CPU ileri geçişi sırasında hiçbir hata üretmez; bu ağırlıklar yalnızca ilkleme değerlerinde donmuş kalır.

<!--en:4a2b54c0-->
::: {.slide title="Model Yolla Adreslenen Bir Modül Ağacıdır"}

<!--en:5cb42080-->
[Modül Ağacı]{.kicker}

<!--en:0471553d-->
- **Baştan aşağı modüller:** Her katman, bileşik blok ve tam ağ; parametreleri barındıran, alt modülleri kaydeden ve bir ileri geçiş tanımlayan birer **modüldür**.

<!--en:d311ca34-->
- **Hiyerarşik yollar:** Her ayrıt, üst modülün alt modülü kaydettiği öznitelik veya dizin adını taşır; böylece her yaprak parametre kökten gelen yoluyla benzersiz biçimde adlandırılır (örneğin blok 1, katman 0, ağırlık).

<!--en:cf1e22e5-->
::: {.slide title="Sıralı Kapsayıcılar Kayıtlı Alt Modülleri Zincirler"}

<!--en:4e6489ec-->
[Modül Soyutlaması]{.kicker}

<!--en:1ea22477-->
Katmanlar düz bir hat oluşturduğunda, sıralı bir kapsayıcı her alt modülü tamsayı diziniyle kaydeder ve aktivasyonları eklenme sırasıyla içlerinden geçirir:

<!--en:0778c93d-->
::: {.slide title="Özel Modül Alt Sınıfları Öznitelikleri Kaydeder"}

<!--en:20141fff-->
[Temel Modülden Alt Sınıf Türetme]{.kicker}

<!--en:0a1bc61c-->
- **`__setattr__` ile otomatik kayıt:** `self.hidden = ...` ataması alt modülü modülün alt modül kayıt defterine ekler; kancaları ve kurucuları çalıştırmak için her zaman `net(X)` çağrısını kullanın.

<!--en:b4337564-->
::: {.slide title="Tüm Modeli Kapsayan Her İşlem Modül Kayıt Defterini Dolaşır"}

<!--en:3ce9c1fb-->
[Kayıt Neden Önemlidir?]{.kicker}

<!--en:885a4b19-->
- **Beş özyinelemeli ağaç dolaşımı:** Optimize edici kurulumu, kontrol noktası alma, aygıta aktarım, ilkleme ve kip/kanca değiştirme işlemlerinin tümü kayıtlı alt modülleri dolaşır.

<!--en:58cac2e5-->
- **Kayıtsız bir katmanın sonucu:** Ağırlıkları asla güncellenmez, kontrol noktalarından dışlanır, model GPU'ya taşındığında geride kalır ve değerlendirme sırasında eğitim kipindeki seyreltme ile yığın normalleştirme davranışını sürdürür.

<!--en:7523c68d-->
::: {.slide title="Sıralı Kapsayıcının İçi: Kayıt + Döngü" except="mxnet"}

<!--en:30c46ea7-->
[Kapsayıcı Kurma]{.kicker}

<!--en:01861dea-->
- Sıralı bir kapsayıcı yalnızca `__init__` içinde alt modülleri kaydeder ve `forward` içinde bunlar üzerinde döngü kurar:

<!--en:d7538afc-->
::: {.slide title="Sıralı Kapsayıcının İçi: Kayıt + Döngü" only="mxnet"}

<!--en:30c46ea7-2-->
[Kapsayıcı Kurma]{.kicker}

<!--en:e0090283-->
- Sıralı bir kapsayıcı yalnızca `add` içinde alt modülleri kaydeder ve `forward` içinde bunlar üzerinde döngü kurar.

<!--en:4ad2f89a-->
::: {.slide title="Kodda Sıralı Kapsayıcı" only="mxnet"}

<!--en:30c46ea7-3-->
[Kapsayıcı Kurma]{.kicker}

<!--en:5c9d74f5-->
::: {.slide title="Tuzak: Düz Python Listeleri Katmanları PyTorch'tan Gizler" only="pytorch"}

<!--en:2676f33c-->
[Düz Liste Tuzağı]{.kicker}

<!--en:737ab418-->
- Katmanları sıradan bir Python `list` nesnesi içinde saklamak (`self.layers = [...]`) `forward` metodunun çalışmasına izin verir, ancak `net.parameters()` boştur (`7,946` yerine `0` parametre):

<!--en:b4dc338f-->
::: {.slide title="Tuzak: Düz Python Listeleri Katmanları Gluon'dan Gizler" only="mxnet"}

<!--en:2676f33c-2-->
[Düz Liste Tuzağı]{.kicker}

<!--en:2cc63625-->
- Düz bir Python `list` nesnesindeki katmanlar `net.initialize()` ve `net.collect_params()` çağrılarından gizlenir (`7,946` değil, `0` parametre):

<!--en:5f768681-->
::: {.slide title="Kısmen Kayıtlı Bir Model İç Katmanları Sessizce Dondurur" only="pytorch,mxnet"}

<!--en:a403ba1f-->
[Sessiz Eğitim Hatası]{.kicker}

<!--en:85d9f12b-->
Dış katmanlar öznitelik olarak, orta katmanlar düz bir listede: optimize edici modeli sessizce kabul eder.

<!--en:587095de-->
- **Gradyanlar akar, ağırlıklar donmuş kalır:** `self.first` güncellenir (`True`), ancak optimize edici `self.blocks` elemanlarını hiç almadığı için ağırlıkları asla değişmez (`False, False`).

<!--en:60277e89-->
::: {.slide title="Keras Özniteliklere Atanan Python Listelerini Tarar" only="tensorflow"}

<!--en:b6fc425e-->
[Keras'ta Kapsayıcı Kaydı]{.kicker}

<!--en:b38d91c8-->
- Keras'ın `__setattr__` metodu model özniteliklerine atanan Python listelerini, demetlerini ve sözlüklerini otomatik olarak inceleyerek $7{,}946$ parametrenin tamamını izler:

<!--en:4a6a0e66-->
::: {.slide title="Flax NNX Kurulumda Düz Modül Listelerini Reddeder" only="jax"}

<!--en:a68cc404-->
[NNX'te Kapsayıcı Kaydı]{.kicker}

<!--en:c5a46a49-->
- Flax NNX `__init__` sırasında öznitelikleri tarar ve düz bir Python listesi bir `nnx.Module` içeriyorsa anında `ValueError` fırlatır:

<!--en:7de00c86-->
::: {.slide title="Modül Kapsayıcılarıyla Liste Kaydını Düzeltme" only="pytorch"}

<!--en:a299d511-->
[Kayıtlı Koleksiyon Kapsayıcıları]{.kicker}

<!--en:f4064094-->
- Dinamik katman koleksiyonlarını `nn.ModuleList` (veya `nn.ModuleDict`) içine sararak $7{,}946$ parametrenin tamamının modül ağacına kaydolmasını sağlayın:

<!--en:5c23b3b7-->
::: {.slide title="register_child ile Liste Kaydını Düzeltme" only="mxnet"}

<!--en:a299d511-2-->
[Kayıtlı Koleksiyon Kapsayıcıları]{.kicker}

<!--en:93884adb-->
- Bir Python listesindeki her bloğu `self.register_child(layer)` ile kaydederek $7{,}946$ parametrenin tamamının `net.collect_params()` içinde görünmesini sağlayın:

<!--en:8a043e9c-->
::: {.slide title="Keras Kurulum Sonrasında Katman Eklemeyi Yasaklar" only="tensorflow"}

<!--en:daeb14b0-->
[Keras'ta Yapısal Bütünlük]{.kicker}

<!--en:7d1f0e4e-->
- Keras, değişkenler kurulduktan sonra modül ağacını kilitler; daha sonra yeni bir katman bağlamak anında `ValueError` fırlatır:

<!--en:13947ed0-->
::: {.slide title="nnx.List ile Liste Kaydını Düzeltme" only="jax"}

<!--en:a299d511-3-->
[Kayıtlı Koleksiyon Kapsayıcıları]{.kicker}

<!--en:7b7d3c1c-->
- Katman dizisini `nnx.List` (veya `nnx.Dict`) içine sarmak her alt modülü `nnx.state(net, nnx.Param)` içine kaydeder:

<!--en:248c6e17-->
::: {.slide title="Özel İleri Geçişler: Artık Bağlantı"}

<!--en:cebd09f3-->
[Ardışık Olmayan Bağlantılar]{.kicker}

<!--en:3b4028d2-->
Bir modülün ileri geçiş metodu, girdisini doğrudan iki katmanlı bir $f(\mathbf{x})$ dönüşümüne ekleyen bir **artık blok** gibi keyfi dallanma ve atlama yollarını ifade edebilir:

<!--en:59ce64d9-->
- **Birim temel çizgi:** $f(\mathbf{x}) = \mathbf{0}$ olduğunda blok $\mathbf{y} = \mathbf{x}$ birim dönüşümü gibi davranır ve derin blok dizilerinin artımlı iyileştirmeler öğrenmesini sağlar.

<!--en:d90e2711-->
- **Şekil değişmezi:** Eleman bazında toplama, $\mathbf{x}$ ile $f(\mathbf{x})$ çıktısının bire bir aynı `num_hiddens` öznitelik genişliğini paylaşmasını gerektirir.

<!--en:8fe76e64-->
::: {.slide title="Yeniden Kullanılabilir ResidualBlock Modülü Gerçekleştirme"}

<!--en:a7eba2f1-->
[İleri Geçiş Yalnızca Python Kodudur]{.kicker}

<!--en:bdf52681-->
Atlama bağlantısı için özel bir çerçeve ilkiline gerek yoktur; ileri geçiş metodu yalnızca `X + self.body(X)` ifadesini döndürür:

<!--en:31234696-->
::: {.slide title="Anında ve Derlenmiş Yürütme: İzleme Kısıtları" only="tensorflow,jax"}

<!--en:fa83dc38-->
[Çizge Derleme Sınırları]{.kicker}

<!--en:38f183d1-->
- `d2l.Trainer`, sembolik tensörler üzerinde `forward` metodunu bir kez izleyerek eğitim adımlarını derler:

<!--en:ee85e00e-->
::: {.slide title="Anında Yürütme ve Çizge İzleme" only="pytorch,mxnet"}

<!--en:2c5d34c6-->
[İleri Yürütme Kipleri]{.kicker}

<!--en:dbc205ea-->
- **Anında yürütme (varsayılan):** Somut değerler üzerinde satır satır çalışır; böylece veriye bağlı `if`/`while` döngüleri ve `print` ile hata ayıklama doğrudan çalışır.

<!--en:7a92b5da-->
- **Derlenmiş çizge izleme:** Kayıtlı modüller üzerindeki durağan döngüler (`for block in self.blocks:`) temiz biçimde açılırken, veriye bağlı dallanmalar sembolik denetim akışı gerektirir.

<!--en:bbf5b9e4-->
::: {.slide title="Tembel Katmanlar İlk Yığında Girdi Şekillerini Çıkarsar" except="jax"}

<!--en:b33592e8-->
[Ertelenmiş Şekil Çıkarımı]{.kicker}

<!--en:4e787cee-->
- Tembel katmanlar kurulumda yalnızca çıktı genişliğini belirtir ve ilk ileri geçişte ağırlık matrislerini somutlaştırır:

<!--en:4ef4c689-->
::: {.slide title="Flax NNX Kurulumda Açık Şekiller Ayırır" only="jax"}

<!--en:a85c5454-->
[Anında Parametre Ayırma]{.kicker}

<!--en:5e425922-->
- Flax NNX katmanları hem girdi hem de çıktı genişliklerini gerektirir (`nnx.Linear(20, 256, rngs=rngs)`) ve ağırlıkları `__init__` içinde hemen ayırır:

<!--en:31e29cc0-->
::: {.slide title="Deneme Geçişi Sonrasında Tembel Modelleri İlkleme" except="jax"}

<!--en:ea9b63f7-->
[Eğitim Öncesinde Şekilleri Somutlaştırma]{.kicker}

<!--en:cf6054be-->
- Varyans ölçekleyen ilkleyiciler $n_{\text{in}}$ ve $n_{\text{out}}$ değerlerine bağlı olduğundan, tembel katmanlar özel ilklemeden önce sahte bir ileri geçiş (**deneme geçişi**) çalıştırmalıdır:

<!--en:081f8eff-->
::: {.slide title="Mimari Yapılandırmalarını Kurucu Kodundan Ayırma"}

<!--en:ee5e5887-->
[Dataclass Yapılandırmaları]{.kicker}

<!--en:f23684f3-->
- Üretim kodu, hiperparametreleri bir `build` fonksiyonuyla eşleştirilmiş serileştirilebilir bir `@dataclass` içine ayırır.

<!--en:fdacb501-->
::: {.slide title="Yapılandırmadan Model Kurma"}

<!--en:ee5e5887-2-->
[Dataclass Yapılandırmaları]{.kicker}

<!--en:6609d151-->
::: {.slide title="Yapılandırmadan Tam Parametre Hesabı"}

<!--en:1ae01bc5-->
[Analitik Sayım ve Ağaç Dolaşımı]{.kicker}

<!--en:53383120-->
`MLPConfig(num_inputs=784, num_hiddens=256, num_blocks=4, num_outputs=10)` içindeki açık genişliklerle tam parametre sayısını kâğıt üzerinde hesaplayabilir ve modül ağacı boyunca doğrulayabiliriz:

<!--en:b34552a3-->
| Modül bileşeni | Şekil formülü ($W + b$) | Parametre sayısı |

<!--en:3bde9471-->
| **Girdi izdüşümü (`0`)** | $784 \times 256 + 256$ | $200{,}960$ |

<!--en:cf8e2b33-->
| **4 artık blok (`1..4`)** | $4 \times 2 \times (256 \times 256 + 256)$ | $526{,}336$ |

<!--en:b25b68da-->
| **Çıktı başlığı (`5`)** | $256 \times 10 + 10$ | $2{,}570$ |

<!--en:4353a49c-->
| **Toplam ağ** | **10 doğrusal katman (20 parametre tensörü)** | **$729{,}866$** |

<!--en:04f1ab25-->
::: {.slide title="Kavram Kontrolü: Modül Ağaçları ve Parametre Ölçekleme"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:3fc4d349-->
`MLPConfig` mimarisinden ($d_{\text{in}}=784$, genişliği $d$ olan $K$ artık blok, $d_{\text{out}}=10$) her iki soruyu da yanıtlayın:

<!--en:117f79b5-->
1. Bir programcının 4 artık bloğu (`d = 256`) düz bir Python `list` nesnesi içinde sakladığını (listeleri taramayan bir çerçevede), girdi ve çıktı katmanlarını ise `self.first` ve `self.last` özniteliklerine atadığını varsayalım. Optimize edici kaç parametre alır ve GPU üzerinde ne olur?

<!--en:87edfa2f-->
2. Hem `num_hiddens` ($256 \to 512$) hem de `num_blocks` ($4 \to 8$) değerlerini iki katına çıkarmak toplam parametre sayısını neden $6\times$ katından fazla artırır ($729{,}866 \to 4{,}609{,}546$)?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:17c6a71a-->
1. **Yalnızca $200{,}960 + 2{,}570 = 203{,}530$ parametre** optimize ediciye ulaşır; $526{,}336$ blok parametresi donmuş kalır. `.to(gpu)` çağrısı yalnızca dış katmanları taşır ve ilk ileri geçiş CPU/GPU aygıt uyuşmazlığıyla çöker.

<!--en:c4164c9a-->
2. Her artık bloğun ağırlıkları genişlikle **karesel** ($2 d^2$) ve derinlikle doğrusal ($K$) ölçeklenir; bu da blok parametrelerini $2^2 \times 2 = 8\times$ katına çıkarır ($526{,}336 \to 4{,}202{,}496$).

<!--en:dd3ba2d2-->
::: {.slide title="Özet: Modüller ve Model İnşası"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:d4235c82-->
| Kavram | Mekanizma / kural | Pratik sistem sonucu |

<!--en:218dbe90-->
| **Modül ağacı** | Katmanların/blokların özyinelemeli hiyerarşisi; yapraklar parametreleri tutar | Her parametre kökten yaprağa noktalı yoluyla benzersiz biçimde adreslenir |

<!--en:d70f46d6-->
| **Kayıt** | `__setattr__` ve kayıtlı modül kapsayıcıları | Kayıtsız düz listeler katmanları optimize edicilerden, kontrol noktalarından ve GPU'lardan gizler |

<!--en:d32c19e2-->
| **Özel `forward`** | Keyfi Python tensör kodu (örneğin $\mathbf{x} + f(\mathbf{x})$); `net(X)` ile çağrılır | Derlenmiş adımlar tensör değerleri üzerinden dallanmayı yasaklar |

<!--en:f3d500f0-->
| **Tembel katmanlar** | İlk mini yığında $n_{\text{in}}$ genişliğini çıkarsar; deneme geçişinden sonra ilkler | Hızlı prototipler için kullanışlıdır; üretim için açık genişlikler tercih edilir |

<!--en:fa2f20b7-->
| **Yapılandırma + kurucu** | Serileştirilebilir `@dataclass` hiperparametreleri + `build(cfg)` üreticisi | Bir modeli yeniden kurmak ağırlıklar + yapılandırma + kurucu kodu gerektirir |
