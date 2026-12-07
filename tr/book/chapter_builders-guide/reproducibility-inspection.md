<!--en:780fdc3f-->
# Yeniden Üretilebilirlik ve İnceleme

<!--en:8d1c4c05-->
Bir eğitim betiğinde tek bir satırı değiştirdiğinizi ve Fashion-MNIST üzerindeki doğrulama doğruluğunun 0.3 yüzde puanı yükseldiğini varsayalım. Kutlamadan önce, *değiştirilmemiş* betiğin iki çalıştırmasının kendi başına ne kadar farklılık gösterdiğini bilmeniz gerekir. :numref:`subsec_seed_spread` içinde yalnızca rastgele tohumları farklı olan beş softmax regresyonu çalıştırıyor ve salt farklı başlangıç ağırlıkları ile yığın karıştırmadan dolayı son doğrulukların bir ila dört yüzde puanı aralığına yayılarak 0.3 puanlık kazancı tamamen yuttuğunu izliyoruz.

<!--en:413b2575-->
Çöken bir eğitim çalıştırmasında hata ayıklamak ise bunun ayna görüntüsü olan sorunu karşımıza çıkarır: saatler süren eğitimden sonra kayıp NaN değerine patlarsa, çökmeye giden adımların bire bir aynı dizisini yeniden üretmek ve ardından çalışan ağın içine bakarak sonlu olmayan ilk değeri hangi katmanın ürettiğini tam olarak saptamak isteriz.

<!--en:79b67299-->
Bu bölüm her iki yarımı birlikte ele alır. İlk olarak sözde rastgele sayı üreteçlerini (genel tohumlar, özel üreteç nesneleri ve çok işçili veri yükleyiciler) denetleyerek çalıştırmaları tekrarlanabilir kılıyor, ardından daha çetrefilli GPU pürüzünü ele alıyoruz: paralel atomik indirgemeler altında kayan nokta toplamasının birleşme özelliğine sahip olmaması. İkinci olarak aktivasyon ölçeklerini günlüğe kaydetmek, ilk NaN katmanını yakalamak ve gradyan normlarını izlemek için *kancaları* (ve çerçevelerdeki karşılıklarını) kullanarak canlı modelleri kodlarını değiştirmeden inceliyoruz. Her iki yarım birbirini güçlendirir: iç tanılar iki kod sürümü arasında ancak çalıştırmalar arasında başka hiçbir şey değişmediğinde karşılaştırılabilir. İlk okumada üreteç nesneleri ve veri yükleyici işçileri alt bölümlerine hızlıca göz gezdirebilir, veri hatlarınız rastgele veri çoğaltma yapmaya başladığında bunlara geri dönebilirsiniz.

<!--en:b067c583-->
## Tohumlar ve Rastgele Sayı Üreteçleri

<!--en:0127875f-->
Rastgelelik bir eğitim hattına çoğu uygulayıcının fark ettiğinden çok daha fazla yerden sızar: ağırlık ilkleme (:numref:`sec_init_param`), her adımdaki seyreltme maskeleri, dönemden döneme mini yığın karıştırma, rastgele veri artırmalar (kırpmalar, çevirmeler, renk titreşimi) ve paralel veri yükleyici işçi süreçleri. Her rastgele sayı, tüm dizisi başlangıç *tohumuyla* belirlenen deterministik bir algoritma olan *sözde rastgele sayı üretecinden* (PRNG) gelir. Dolayısıyla hattın dokunduğu her üretece tohum vermek her rastgele çekilişi sabitler.

<!--en:2ba98bfe-->
### Genel Tohumlar

<!--en:9d73e200-->
Derin öğrenme çerçeveleri rastgele sayıları ya paylaşılan bir genel üreteçten çeker ya da üreteç durumunun bir argüman olarak açıkça geçirilmesini gerektirir. Aşağıda ağırlıkların ve yapay girdilerin tamamının tohumlanmış tek bir kaynaktan geldiği beş adımlık küçük bir eğitim döngüsü üzerinde tohumlamayı gösteriyoruz.

<!--en:cf3ba6fc-->
`mnp.random.seed(k)` çerçevenin genel CPU ve GPU üreteçlerini tohumlar (kullanılıyorsa Python'un `random` modülünün ve NumPy'ın `np.random` üretecinin ayrıca tohumlanması gerekir).

<!--en:53506c71-->
`torch.manual_seed(k)` çerçevenin genel CPU ve GPU üreteçlerini tohumlar (kullanılıyorsa Python'un `random` modülünün ve NumPy'ın `np.random` üretecinin ayrıca tohumlanması gerekir).

<!--en:68f19a14-->
`tf.keras.utils.set_random_seed(k)` tek çağrıda Python'un `random` modülünü, NumPy'ın genel RNG'sini ve TensorFlow'un genel RNG'sini tohumlar.

<!--en:7fd5ff02-->
JAX'te genel RNG yoktur: her rastgele fonksiyon açık bir *anahtar* (`jax.random.key(seed)`) alır ve `jax.random.split` ile bağımsız akışlar türetir.

<!--en:057b4195-->
`seed=0` ile yapılan her iki çalıştırma da *bit bit* eşleşir (her ağırlık ve son kayıp özdeştir); çünkü özdeş başlangıç ağırlıkları, veri ve deterministik aritmetik özdeş gradyanlar üretir (işlem sırasını :numref:`subsec_deterministic_arithmetic` içinde inceliyoruz). Tohumu `1` yapmak farklı bir yörünge ve kayıp üretir.

<!--en:9c977d4e-->
TensorFlow çalıştırmasını CPU üzerine yerleştirdik. Bir GPU üzerinde aynı tohumlanmış kod eşit kayıplar verir, ancak bazı çalıştırmalarda son bitlerinde farklılaşan ağırlıklar üretir.

<!--en:6090b59f-->
### Üreteç Nesneleri

<!--en:793e7e1e-->
Tek bir genel PRNG'ye güvenmek ondan çekiliş yapan her kod parçasını birbirine bağlar: hata ayıklama sırasında tek bir ek katman veya geçici bir rastgele yazdırma eklemek sonraki tüm akışı kaydırarak eğitim/doğrulama bölmelerini, ağırlık ilklemelerini ve seyreltme maskelerini aynı anda sessizce değiştirir. Özel bir *üreteç nesnesi*, bir akışı kendi tohumunun arkasına yalıtır; böylece başka yerlerdeki ilgisiz çekilişler onu hiçbir zaman bozamaz.

<!--en:e1f6826f-->
MXNet'te özel üreteç nesneleri bulunmadığından sabit kalması gereken çekilişlerin hemen öncesinde yeniden tohumlama yapıyoruz:

<!--en:d9fa398e-->
`torch.Generator().manual_seed(42)` genel çekilişlerden etkilenmeyen yalıtılmış bir PRNG akışı oluşturur:

<!--en:30e176b6-->
`tf.random.Generator.from_seed(42)` genel çekilişlerden etkilenmeyen yalıtılmış bir PRNG akışı oluşturur:

<!--en:1987db8e-->
Her JAX anahtarı zaten durumsuz ve yalıtılmış bir değerdir; `key_other` ile yapılan çekilişler `key_split` akışını asla etkilemez:

<!--en:819be5c3-->
### Veri Yükleyici İşçileri

<!--en:d0fdb1b0-->
Veri yükleyiciler mini yığınları paralel *işçi* süreçlerinde hazırladığında rastgele veri artırma iki sessiz başarısızlık kipi doğurur. İşçiler yeniden tohumlanmadan işletim sistemi `fork` çağrısıyla ana sürecin kopyaları olarak başlatılırsa her işçi bire bir aynı üreteç durumunu miras alır ve özdeş "rastgele" çoğaltmalar üretir. Tersine, her işçi işletim sistemi entropisinden ilklenirse hiçbir iki çalıştırma birbiriyle eşleşmez.

<!--en:4c5a77d1-->
Gluon'un `DataLoader` sınıfı işçi süreçlerini NumPy'ın genel RNG durumunun özdeş kopyalarıyla çatallandırır ve `worker_init_fn` kabul etmez. İşçiler arasında özdeş çekilişlerden kaçınmak için `__getitem__` içinde örnek başına `np.random.default_rng([seed, i])` tohumlayın (yükleyicinin karıştırma sırası için de `np.random.seed` kullanın):

<!--en:40c42393-->
`DataLoader`, her işçinin PyTorch, `random` ve genel NumPy RNG'lerini `base_seed + worker_id` değerinden tohumlar; ancak `Dataset` üzerindeki özel bir `np.random.default_rng()` özniteliği, `torch.utils.data.get_worker_info().seed` kullanılarak `worker_init_fn` içinde yeniden tohumlanmadığı sürece çatallanan işçiler arasında özdeş biçimde kopyalanır:

<!--en:ced52432-->
`tf.data` tek bir süreç içinde paralel iş parçacıkları çalıştırır ve açık tohumlar alır (`Dataset.shuffle(buffer_size, seed=0)`); böylece tasarım gereği çatallanmış RNG kopyalanmasından kaçınır:

<!--en:366eae85-->
JAX'te işçiler `jax.random.split(key, num_workers)` ve `jax.random.fold_in(key, epoch)` ile türetilen açık anahtarlar alır; bu da iki işçiye aynı anahtar verilmediği sürece kazara durum paylaşımını imkânsız kılar.

<!--en:47ae25b0-->
İşçi başına veya örnek başına yeniden tohumlama olmadan her iki işçi ilk satırda özdeş "rastgele" sayılar üretir; doğru tohumlama ikinci satırda birbirinden farklı ve yeniden üretilebilir çekilişler verir.

<!--en:433648de-->
### Değer Olarak Rastgelelik

<!--en:abb71f5b-->
Yukarıdaki her işçi hatası, gizli değiştirilebilir üreteç durumunun arka planda örtük olarak kopyalanmasından veya paylaşılmasından kaynaklanır. Fonksiyonel rastgelelik API'leri rastgeleliği açık bir değer olarak ele alarak gizli durumu ortadan kaldırır: her rastgele çağrı bir anahtar alır, aynı anahtarla iki kez çağırmak özdeş sayılar döndürür ve bağımsız akışlar anahtarların açıkça bölünmesinden gelir. Bir anahtarı yine yanlışlıkla yeniden kullanabilirsiniz, ancak bu yeniden kullanım doğrudan kodun içinde görünür. Bunun bedeli her stokastik fonksiyondan anahtar geçirmektir. Genel tohum aynı sözleşmenin örtük kısaltmasından ibarettir ve özel üreteç nesneleri gereken her yerde açık yalıtımı geri kazandırır.

<!--en:79286e64-->
JAX'in `jax.random` modülü bu şekilde çalışır.

<!--en:5bfdcc53-->
### Tohumlar Arasındaki Yayılım

<!--en:b09ee08c-->
Şimdi bölümün başında değindiğimiz tohumdan tohuma varyansı ölçüyoruz. Aşağıda bir GPU üzerinde beş tohum (0'dan 4'e kadar) boyunca Fashion-MNIST üzerinde üç dönem softmax regresyonu (:numref:`sec_softmax_concise`) eğitiyor, ilgili tüm üreteçleri tohumluyor ve her çalıştırmanın son doğrulama doğruluğu ile ağırlıklarını döndürüyoruz.

<!--en:0eba80b7-->
Beş çalıştırmanın tamamı özdeş kodu ve hiperparametreleri yürüttüğü halde son doğrulukları %81 etrafında bir ila dört yüzde puanı yayılır; bu da tek bir çalıştırmadan gelen 0.3 puanlık sıçramanın saf gürültü olduğunu doğrular. Sağlam deneysel karşılaştırmalar her zaman birden fazla tohum üzerindeki ortalamayı ve yayılımı raporlar.

<!--en:dfccefef-->
Bu farkları yalnızca tohum seçiminin doğurduğunu doğrulamak için `seed=0` çalıştırmasını yineliyor ve hem doğruluğu hem de her ağırlığı ilk çalıştırmayla karşılaştırıyoruz:

<!--en:22f03a31-->
Yeniden çalıştırma, ilk çalıştırmanın doğrulama doğruluğuyla bire bir eşleşir. Her bir ağırlığın son bitine kadar eşleşip eşleşmeyeceği ise GPU'nun kayan nokta sayılarını sabit bir sırada toplayıp toplamadığına bağlıdır; bu da tek başına tohumların denetlemediği bir unsurdur (:numref:`subsec_deterministic_arithmetic`).

<!--en:a3b12252-->
Bir GPU üzerinde TensorFlow'un ek girdi gradyanı indirgemesi terimleri deterministik olmayan iş parçacığı sırasıyla toplar; bu nedenle aynı tohumlu iki GPU çalıştırması en düşük bitlerinde $\sim 10^{-6}$ kadar farklılaşabilir.

<!--en:b5c89c5b-->
## Deterministik Aritmetik

<!--en:d65803ff-->
Tohumlama bir çalıştırmanın *hangi* rastgele sayıları çekeceğini sabitler, kayan nokta aritmetiğinin bunları *nasıl* birleştireceğini sabitlemez. Her kayan nokta toplaması temsil edilebilir en yakın değere yuvarlandığı için kayan nokta toplaması birleşme özelliğine sahip *değildir*: toplama sırasını değiştirmek sonucu değiştirebilir.

<!--en:8521042d-->
Üç float32 sayısı bu etkiyi tartışmasız biçimde ortaya koyar. $10^8$ yakınında komşu float32 sayıları birbirinden 8 birim uzakta yer alır (:numref:`sec_numerics`); bu yüzden $-10^8 + 1$ doğrudan tekrar $-10^8$ değerine yuvarlanır:

<!--en:4b435b31-->
Yalnızca parantezlerin yerini kaydırmak yanıtı `1.0` değerinden `0.0` değerine değiştirir. Uzun indirgemelerde bu tutarsızlık daha incedir ama her yere yayılır: bir milyon kayan nokta sayısını baştan sona toplamakla sondan başa toplamak rutin olarak en düşük bitlerde farklılaşır.

<!--en:53fd63a2-->
Sabit iş parçacığı sayısına sahip bir CPU üzerinde indirgeme sırası çoğunlukla sabit kalır; bu nedenle tohumlanmış çalıştırmalar temiz biçimde tekrarlanır. Bir GPU üzerinde ise binlerce iş parçacığı paralel olarak yarışır ve birkaç hızlı çekirdek (gömme gradyanları, saçarak toplama işlemleri, bazı evrişim geri geçişleri ve indirgemeler dahil) kısmi sonuçları iş parçacıkları hangi sırayla biterse o sırayla işlenen *atomik toplamalarla* biriktirir. Dolayısıyla aynı GPU üzerindeki aynı tohumlu iki çalıştırma en düşük bitlerinde ayrışabilir ve kaotik gradyan adımları zamanla bunu gözle görülür biçimde farklı kayıp eğrilerine büyütür. Her çerçeve, çoğunlukla belirli bir hız maliyeti karşılığında sabit bir toplama sırasını zorlayan bir determinizm kipi (veya alternatif çekirdek) sunar. Aşağıda bunu bir milyon rastgele sayıyı arka arkaya iki kez on kutuya toplayan bir GPU *saçarak toplama* işlemi üzerinde doğrudan gözlemliyoruz.

<!--en:b25f296d-->
`MXNET_ENFORCE_DETERMINISM=1` cuDNN evrişim algoritmalarını kısıtlar, ancak `npx.index_add` işlemini GPU üzerinde deterministik olmayan halde bırakır; saçarak toplama işlemini one-hot matris çarpımı olarak yeniden yazmak sabit sıralı bir cuBLAS indirgemesi kullanır:

<!--en:2fa8700c-->
`torch.use_deterministic_algorithms(True)`, `index_add_` gibi işlemleri deterministik çekirdeklere geçirir (veya böyle bir çekirdek yoksa `RuntimeError` üretir):

<!--en:382a8f91-->
`tf.config.experimental.enable_op_determinism()`, sürecin geri kalanı boyunca deterministik GPU çekirdeklerini (`tf.math.unsorted_segment_sum` gibi) zorlar:

<!--en:3ca14d76-->
`jax.jit` çağrısına `compiler_options={'xla_gpu_deterministic_ops': True}` vermek (veya `XLA_FLAGS=--xla_gpu_deterministic_ops=true` ayarlamak) deterministik XLA GPU indirgemelerini zorlar:

<!--en:bd0d194f-->
Determinizm etkinleştirilmediğinde bire bir aynı GPU verisi üzerindeki ardışık iki saçarak toplama işlemi birkaç yüzlük toplamlarda binde birkaç birim farklılaşır; deterministik çekirdekle her iki çağrı bit bit eşleşir.

<!--en:eb43d523-->
Bu anahtar açıkken rastgele işlemlerin bir tohuma sahip olması gerekir, çünkü kendisini işletim sisteminden tohumlayan bir işlem de deterministik değildir. Genel tohumu temizleyerek bu kuralı gösterebiliriz:

<!--en:b227241b-->
Bit düzeyinde yeniden üretilebilirliğin doğru kapsamını unutmayın: bu özellik yalnızca tek bir makine, yazılım yığını ve donanım yapılandırması üzerinde geçerlidir; hiçbir çerçeve kütüphane güncellemeleri, farklı GPU mimarileri veya CPU ile GPU arasında özdeş bitler vaat etmez. Bit düzeyinde determinizm, iki çalıştırmanın ayrıştığı tam adımı ikili aramayla bulmak için paha biçilmez bir *hata ayıklama* aracıdır. Bilimsel yeniden üretilebilirlik ise hem daha esnek hem de daha güçlüdür: gerçek bir iyileştirme ("bu mimari değişiklik doğruluğu artırıyor") tıpkı :numref:`subsec_seed_spread` içinde olduğu gibi (yaklaşık %81, 1–4 puana yayılan) ortalama ve yayılım olarak raporlanarak birden fazla tohum boyunca sağlam biçimde geçerli kalmalıdır. 16 bitlik biçimlerde (:numref:`sec_numerics`) olduğu gibi, yeni bir tohum veya son bit yuvarlaması altında tersine dönen her iddia daha güçlü kanıta ihtiyaç duyar.

<!--en:7a4c3dc7-->
## Kancalarla Model İnceleme

<!--en:1dab14a0-->
Bir hatayı güvenilir biçimde tekrarlamak onun gerçek olduğunu kanıtlar, ağın *neresinde* doğduğunu göstermez. Her katmanın `forward` metoduna yazdırma deyimleri eklemek hantaldır ve kaynak kodunu çatallamak istemediğiniz üçüncü taraf kütüphane modellerinde uygulanabilir değildir. Bir *kanca* bunu temiz biçimde çözer: modelin dışından kaydedilen ve çerçevenin bir katman çalışmadan önce veya çalıştıktan sonra otomatik olarak çağırdığı bir geri çağrı fonksiyonudur.

<!--en:94e3a019-->
`block.register_forward_hook(f)`, `__call__` içinde `forward` sonrasında `f(block, inputs, output)` çağrısını çalıştırır (`register_forward_pre_hook` ise öncesinde çalışır).

<!--en:85a52851-->
`module.register_forward_hook(f)`, `__call__` içinde `forward` sonrasında `f(module, inputs, output)` çağrısını çalıştırır (yeni bir tensör döndürmek çıktıyı değiştirir).

<!--en:0059043d-->
Keras'ta dış kanca API'si yoktur; bunun yerine ya fonksiyonel bir çizgenin ara sembolik tensörlerini dışarı açan ikincil bir `tf.keras.Model` kurarız ya da özel bir `call` içinde tensörleri günlüğe kaydederiz.

<!--en:93fd9ace-->
`nnx.capture(net, nnx.Intermediate, method_outputs=nnx.Intermediate)(X)`, model kodunu değiştirmeden tek bir fonksiyonel çağrıda her alt modülün dönüş değerini yakalar.

<!--en:110a38bd-->
![Bir işlem hattı olarak `__call__` sarmalayıcısı: girdi ön kancalardan, ardından ileri geçişten, ardından kancalardan geçerek çıktıya ulaşır; iki kanca aşaması ileri geçişin düz mavisine karşı kesikli turuncuyla gösterilir ve kancalar aşamasından yakalama, kontrol etme veya değiştirme yapabilen bir gözlemciye yan ok çıkar.](../img/bg-hooks.svg)

<!--en:eadf3c9b-->
İnceleme örneklerimiz için 20 girdili bir katman ile 10 çıktılı bir başlık (:numref:`sec_model_construction`) arasına, her bloğu Xavier ile ilklenmiş ağırlıklar (:numref:`subsec_xavier`) ve sıfır ek girdilerle $\mathbf{h} = \mathbf{x} + \textrm{body}(\mathbf{x})$ hesabını yapan 64 genişliğinde sekiz blokluk bir artık blok dizisi kuruyoruz. Her çalıştırma taze rastgele ağırlıklar çeksin diye bu ağı özellikle tohumsuz bırakıyoruz; aşağıdaki tanı ölçümlerinin tipik aralıklar olarak verilmesinin nedeni budur.

<!--en:6c29c95f-->
Yukarıdaki tohumlanmış çalıştırmalar MXNet'in genel üretecini sabit bir durumda bıraktı ve bu durum bu modelin ağırlıklarını da sabitleyecekti; bu yüzden hücre önce üreteci işletim sisteminin entropisinden yeniden tohumlar.

<!--en:9337b795-->
Yukarıdaki tohumlanmış çalıştırmalar PyTorch'un genel üretecini sabit bir durumda bıraktı ve bu durum bu modelin ağırlıklarını da sabitleyecekti; bu yüzden hücre önce `torch.seed()` ile üreteci işletim sisteminin entropisinden yeniden tohumlar.

<!--en:ea90c59f-->
### Aktivasyon İstatistikleri

<!--en:17ec0ccf-->
:numref:`sec_init_param` içinde derinlik boyunca aktivasyon standart sapmalarını ölçmek için bloklar üzerinde elle döngü kurmuştuk. Kancalarla 256 standart normal girdiden oluşan bir mini yığın üzerinde yalnızca birkaç satırla değiştirilmemiş bir modelden bire bir aynı profili toplayabiliriz:

<!--en:1972d24e-->
Aktivasyon standart sapmaları derinlikle düzenli biçimde tırmanarak girdi katmanının hemen sonrasındaki yaklaşık 0.7 değerinden sekizinci blok sonrasında yaklaşık 3–4.5 aralığına çıkar ve kuramla yakından örtüşür. Xavier ilklemesi $20 \to 64$ girdi katmanına $2/84$ ağırlık varyansı vererek $20 \cdot 2/84 \approx 0.48$ çıktı varyansı (0.69 standart sapma) üretir. Ardından her artık blok, varyansı kendi girdi varyansının yarısı olan yaklaşık ilintisiz bir gövde çıktısı ekler (ilk doğrusal katman varyansı korur, ReLU ortalama kareyi yarıya indirir ve ikinci doğrusal katman bunu korur); böylece her blokta toplam varyansı $1.5$ ile (standart sapmayı ise $\sqrt{1.5} \approx 1.22$ ile) çarpar. Sekiz blok boyunca $0.69 \times 1.5^4 \approx 3.5$ elde edilir; bu değer tam ölçümlerimizin ortasındadır. Bu, :numref:`sec_init_param` içindeki varyans artışı çözümlemesinin (He ilklemesi altındaki $2$ yerine burada $1.5$ çarpanıyla) bire bir aynısıdır ve derin artık dalların neden küçültülmüş çıktı izdüşümlerinden yararlandığını bir kez daha vurgular.

<!--en:bed2233b-->
İki kural kancaların bellek sızdırmamasını sağlar: kanca içinde saklanan her tensöre mutlaka `.detach()` uygulayın (aksi halde tüm otomatik türev çizgesi adımlar boyunca bellekte canlı kalır) ve inceleme bittiğinde kanca tutamacını (`h.detach()`) mutlaka kaldırın.

<!--en:9f53bf92-->
İki kural kancaların bellek sızdırmamasını sağlar: kanca içinde saklanan her tensöre mutlaka `.detach()` uygulayın (aksi halde tüm otomatik türev çizgesi adımlar boyunca bellekte canlı kalır) ve inceleme bittiğinde kanca tutamacını (`h.remove()`) mutlaka kaldırın.

<!--en:839d6c17-->
`probe(X)` modele kalıcı bir durum bağlamaz; dolayısıyla sonrasında ayrılması veya kaldırılması gereken hiçbir şey yoktur.

<!--en:d7b15839-->
`nnx.capture` modele kalıcı bir durum bağlamaz; dolayısıyla sonrasında ayrılması veya kaldırılması gereken hiçbir şey yoktur.

<!--en:9070aa22-->
### NaN Bulucu

<!--en:2686433e-->
Eğitim kaybı adım 40,000, yani kırk bininci adım civarında ansızın NaN değerine döndüğünde ilk tanı sorunuz *sonlu olmayan ilk değeri hangi katmanın ürettiğidir*. Kancalar ileri çalıştırma sırasıyla yürütüldüğünden her yaprak katmana bir sonluluk kancası bağlamak suçluyu tek bir ileri geçişte saptar. Algılayıcımızı sınamak için üçüncü artık bloğun (dizin 3) bir ağırlığına bilerek NaN yerleştiriyoruz:

<!--en:bfe1cfc8-->
Kanca, katman sınıflarının içine tek bir yazdırma deyimi bile eklemeden 3. bloktaki bozulmuş katmanı anında saptar. Elbette bilerek yerleştirilmiş bir NaN değerini yakalamak temiz bir gösterim örneğidir; gerçek bir eğitim çökmesinde bulucu size ilk *belirtiyi* gösterirken altta yatan neden (taşmayla sonuçlanan denetimsiz aktivasyon büyümesi gibi) birkaç katman daha geride başlamış olabilir.

<!--en:d4ae7e59-->
### Gradyan İncelemesi

<!--en:7ae18d83-->
Geri geçişi de aynı incelikle izleyebiliriz. İleri aktivasyonlar sekiz artık bloğumuz boyunca büyüdüğüne göre gradyanlar da ters yönde büyür mü? 256 standart normal girdi üzerindeki ortalama karesel çıktıyı kayıp olarak kullanarak her artık bloğun çıktısındaki gradyan normunu ve 3. bloktaki ilk doğrusal katmanın ağırlık ile ek girdi gradyan normlarını günlüğe kaydediyoruz.

<!--en:e54545bf-->
Geri kancalar olmadan ara çıktı gradyanlarını incelemek için her bloğun çıktısına bir `Z` sıfır tensörü ekliyor ve `Z` değişkenine göre türev alıyoruz:

<!--en:d9dc6213-->
`module.register_full_backward_hook(f)`, `backward()` sırasında `f(module, grad_input, grad_output)` çağrısını yapar (son bloktan ilk bloğa doğru ters topolojik sırayla tetiklenir):

<!--en:762f5296-->
`tape.gradient(loss, [acts[1:], net.trainable_variables])`, tek çağrıda hem ara fonksiyonel çıktılara hem de eğitilebilir değişkenlere göre gradyanları hesaplar:

<!--en:32df3dcf-->
Sekizinci bloktan birinci bloğa doğru geriye okunduğunda çıktı gradyan normu blok başına yaklaşık $1.2\times$ ile $1.4\times$ arasında (blok dizisi boyunca beş ila altı kat) büyüyerek bire bir aynı nedenden ötürü ileri yöndeki $1.22\times$ büyümeyi yansıtır: geri geçişte her artık blok dal gradyanını atlama bağlantısı gradyanının üzerine geri ekler. Tek başına yalıtılmış parametre gradyan normları pek bir şey ifade etmez, ancak bunları derinlik boyunca karşılaştırmak veya eğitim adımları boyunca izlemek sönümlenen ya da patlayan dinamikleri anında ortaya çıkarır (bkz. alıştırmalar).

<!--en:3580cd70-->
Bu hata ayıklama araçlarının neyi çözüp neyi çözmediğini unutmayın: iki farklı makineyi bit bit eşleşmeye zorlayamazlar ve tek bir çalıştırma deneysel bir kazancın gerçek olup olmadığını karara bağlayamaz (bunun için birden fazla tohum üzerindeki dağılımları karşılaştırın). Yine de kaldığı yerden sürdürülebilir kontrol noktalarıyla (:numref:`sec_read_write`) birleştirildiğinde artık başarısız olan bir işi tam çökme anına kadar yeniden oynatmak ve hatalı katmanı yalıtmak üzere bir tanı kancası bağlamak için gereken her parçaya sahipsiniz.

<!--en:f37062da-->
Bu bölümü açan 8 milyar parametreli dil modeli küçülmedi (fp32 içinde hâlâ 32 GB ağırlığındadır), ancak çerçevelerin onu nasıl işlediğine dair hiçbir şey artık bir kara kutu değildir. Yapılandırmalardan mimari kurmak, parametreleri ve tamponları denetlemek, derin blok dizilerini ilklemek, özel katmanlar ve gradyanlar yazmak, karma hassasiyetle eğitmek, çökmeye dayanıklı kontrol noktaları kaydetmek, GPU belleğini yönetmek ve canlı çalıştırmaları incelemek bire bir aynı modül ağacı üzerinde çalışır. Bu mühendislik araç takımıyla donanmış olarak gerçek dünya verilerinin yapısı etrafında kurulan mimarilere, :numref:`chap_cnn` içindeki evrişimli sinir ağlarıyla başlamaya hazırız.

<!--en:30ac03ff-->
## Özet

<!--en:36926a5c-->
Eğitimdeki her rastgele seçim (ilkleme, karıştırma, seyreltme ve veri artırma) tohumlarla denetlenen sözde rastgele sayı üreteçlerine dayanır; özel üreteç nesneleri veya açık anahtarlar ise ilgisiz kodun bir akışı bozmasını önler. Kayan nokta toplaması birleşme özelliğine sahip olmadığından ve paralel GPU atomik işlemleri keyfi iş parçacığı sırasıyla toplama yaptığından, bit bit tekrarlanabilirlik deterministik çekirdekler de gerektirir ve yalnızca tek bir makine ile yazılım yığını üzerinde geçerlidir; bu durum bit düzeyinde determinizmi bir hata ayıklama aracı yaparken bilimsel sonuçların birden fazla tohum boyunca korunmasını zorunlu kılar. Son olarak ileri ve geri kancalar (ve çerçevelerdeki karşılıkları) değiştirilmemiş modellerin içindeki aktivasyon ölçeklerini, gradyan normlarını ve ilk ortaya çıkan NaN değerlerini incelememize olanak tanır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:3d307450-->
1. [code] **Artık varyans bütçesi.** $\mathbf{x}_k$, $\mathbf{b}_k$ ve $\mathbf{h}_k$ sırasıyla `net` modelinin $k$. bloğunun girdisini, gövde çıktısını ve çıktısını göstersin; her varyans tüm elemanlar üzerinden alınsın. Tek bir yığın üzerinde her `ResidualBlock` için `register_forward_pre_hook` ile $\mathbf{x}_k$ varyansını (ön kanca argüman demetini alır, bu yüzden onu açın), `register_forward_hook` ile $\mathbf{h}_k$ varyansını ve `body` üzerindeki bir ileri kancayla $\mathbf{b}_k$ varyansını kaydedin. :numref:`subsec_activation_stats` içindeki tablonun standart sapmaları her blok gövde çıktısını akışa eklediği için büyür.

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   eşitliğinin her blok için ne kadar yakından sağlandığını ölçün ve bu denklemin atladığı terimi adlandırın.

<!--en:25edcc03-->
2. [code] **Tohumlar ve veri yükleme.** ● Başındaki tek `mnp.random.seed(seed)` çağrısını koruyarak verisini `shuffle=True` ve `num_workers=4` ile Gluon'un `DataLoader` sınıfı üzerinden yükleyecek biçimde `train_once` fonksiyonunu genişletin. MXNet'te üreteç nesneleri bulunmadığından veri kümesi NumPy kullanır: `__getitem__` içinde her örneğe veri kümesinin yapıcısında oluşturulan bir `np.random.default_rng()` nesnesinden çekilen gürültü ekler.
    1. Aynı tohumlu iki çalıştırmanın karıştırma sırasında ve gürültüde uyuşup uyuşmayacağını ve dört işçinin aynı gürültüyü çekip çekmeyeceğini öngörün. Her öngörüyü o rastgeleliğin nereden çekildiği üzerinden gerekçelendirin, ardından üçünü de doğrulayın.
    1. Bu bölümde olduğu gibi gürültüyü örneğin dizininden tohumlayın, karıştırma sırasını sabitleyin ve iki çalıştırmanın artık uyuştuğunu doğrulayın. Bu durumda bir örnek her dönemde aynı gürültüyü alır; bu da veri çoğaltmanın amacını boşa çıkarır. Gürültü dönemden döneme değişecek ama çalıştırmadan çalıştırmaya yine tekrarlanacak biçimde tohumlamayı değiştirin.

<!--en:e3708223-->
3. [code] **Iraksama izleyicisi.** ● :numref:`subsec_nan_finder` içindeki sonluluk kontrolünü adım başına çalışan bir eğitim izleyicisine dönüştürün. `net` ağını yeniden kurun ve 256 standart normal girdiden oluşan sabit tek bir yığın kullanarak çıktısı ile standart normal hedefler arasındaki ortalama karesel hata üzerinde öğrenme oranı 1 olan SGD ile eğitin. Bir katman çıktısının sonlu olmadığı ilk adımı ve derinliğe göre böyle ilk katmanı raporlayın. Her adımda kaybı da kontrol edin ve herhangi bir katman çıktısından önce sonlu olmaktan çıkıp çıkmadığını raporlayın.

<!--en:c6c3cc80-->
4. [code] **Gradyan normları.** ● `net` ağını yeniden kurun, artık bloklarının içindeki her `Dense` katmanının ağırlığını 3 ile çarpın ve sabit bir yığın üzerindeki ortalama karesel çıktıyı kayıp olarak kullanın.
    1. Bu bölümdeki gibi her bloğun çıktı gradyanının normunu ve `net.collect_params()` üzerinden her bloğun parametre gradyanı normunu hesaplayın. Her iki norm ailesini derinliğe karşı çizin.
    1. Doğrusal bir katmanın ağırlık gradyanını katmanın girdisi ve çıktı gradyanı cinsinden ifade edin. İki derinlik profilinin neden farklılaştığını açıklamak için bu ifadeyi kullanın ve patlayan bir geri sinyali yakalamak için hangi ailenin izlenmesi gerektiğini belirtin.
   :exlabel:`ex_reproducibility-inspection-gradient-norms`

<!--en:495717cf-->
1. [code] **Artık varyans bütçesi.** $\mathbf{x}_k$, $\mathbf{b}_k$ ve $\mathbf{h}_k$ sırasıyla $k$. bloğun girdisini, gövde çıktısını ve çıktısını göstersin; her varyans tüm elemanlar üzerinden alınsın. Tek bir yığın üzerinde her `ResidualBlock` için `register_forward_pre_hook` ile $\mathbf{x}_k$ varyansını (ön kanca argüman demetini alır, bu yüzden onu açın), blok üzerindeki bir ileri kancayla $\mathbf{h}_k$ varyansını ve `body` üzerindeki bir ileri kancayla $\mathbf{b}_k$ varyansını kaydedin. :numref:`subsec_activation_stats` içindeki tablonun standart sapmaları her blok gövde çıktısını akışa eklediği için büyür.

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   eşitliğinin her blok için ne kadar yakından sağlandığını ölçün ve bu denklemin atladığı terimi adlandırın.

<!--en:3bf3b774-->
2. [code] **Tohumlar ve veri yükleme.** ● Başındaki tek `torch.manual_seed(seed)` çağrısını koruyarak verisini `shuffle=True` ve `num_workers=4` ile bir `DataLoader` üzerinden yükleyecek biçimde `train_once` fonksiyonunu genişletin. Veri kümesi `__getitem__` içinde her örneğe veri kümesinin yapıcısında oluşturulan bir `np.random.default_rng()` nesnesinden çekilen gürültü ekler. macOS ve Windows üzerinde varsayılan olan `spawn` ile başlatılan işçi süreçleri bir not defterinde tanımlanan veri kümesi sınıfını içe aktaramadığından kodu bağımsız bir betik olarak çalıştırın.
    1. Aynı tohumlu iki çalıştırmanın karıştırma sırasında ve gürültüde uyuşup uyuşmayacağını ve dört işçinin aynı gürültüyü çekip çekmeyeceğini öngörün. Her öngörüyü o rastgeleliğin nereden çekildiği üzerinden gerekçelendirin, ardından üçünü de doğrulayın.
    1. Bu bölümdeki `seed_worker` fonksiyonunu ve tohumlanmış bir `generator` nesnesini yükleyiciye ekleyin; iki çalıştırmanın artık uyuştuğunu ve işçilerin farklı gürültü çektiğini doğrulayın. Bir örnek ikinci dönemde birinci dönemdekiyle aynı gürültüyü alır mı? Yanıtı, yükleyicinin temel tohumunu ne zaman çektiği ve ilkleyiciyi ne zaman çağırdığı üzerinden açıklayın.

    *PyTorch belgelerindeki
    [Multi-process data loading](https://docs.pytorch.org/docs/stable/data.html#randomness-in-multi-process-data-loading) bölümünden uyarlanmıştır.*

<!--en:e3708223-2-->
3. [code] **Iraksama izleyicisi.** ● :numref:`subsec_nan_finder` içindeki sonluluk kontrolünü adım başına çalışan bir eğitim izleyicisine dönüştürün. `net` ağını yeniden kurun ve 256 standart normal girdiden oluşan sabit tek bir yığın kullanarak çıktısı ile standart normal hedefler arasındaki ortalama karesel hata üzerinde öğrenme oranı 1 olan SGD ile eğitin. Bir katman çıktısının sonlu olmadığı ilk adımı ve derinliğe göre böyle ilk katmanı raporlayın. Her adımda kaybı da kontrol edin ve herhangi bir katman çıktısından önce sonlu olmaktan çıkıp çıkmadığını raporlayın.

<!--en:3edb5371-->
4. [code] **Gradyan normları.** ● `net` ağını yeniden kurun, artık bloklarının içindeki her doğrusal katmanın ağırlığını 3 ile çarpın ve sabit bir yığın üzerindeki ortalama karesel çıktıyı kayıp olarak kullanın.
    1. Bu bölümdeki gibi her bloğun çıktı gradyanının normunu kaydedin. Geri geçişten sonra her bloğun parametre gradyanı normunu hesaplayın ve her iki aileyi derinliğe karşı çizin.
    1. Doğrusal bir katmanın ağırlık gradyanını katmanın girdisi ve çıktı gradyanı cinsinden ifade edin. İki derinlik profilinin neden farklılaştığını açıklamak için bu ifadeyi kullanın ve patlayan bir geri sinyali yakalamak için hangi ailenin izlenmesi gerektiğini belirtin.
   :exlabel:`ex_reproducibility-inspection-gradient-norms`

<!--en:1ef20436-->
1. [code] **Artık varyans bütçesi.** `ResidualBlock` içinde `call` metodunu girdisinin, gövde çıktısının ve kendi çıktısının varyansını saklayacak biçimde geçersiz kılın ve yeni kurulan bir `Checked` modelini tek bir yığın üzerinde çalıştırın. $\mathbf{x}_k$, $\mathbf{b}_k$ ve $\mathbf{h}_k$ sırasıyla $k$. blok için bu üç tensörü göstersin; her varyans tüm elemanlar üzerinden alınsın. :numref:`subsec_activation_stats` içindeki tablonun standart sapmaları her blok gövde çıktısını akışa eklediği için büyür.

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   eşitliğinin her blok için ne kadar yakından sağlandığını ölçün ve bu denklemin atladığı terimi adlandırın.

<!--en:46d521a5-->
2. [code] **Tohumlar ve veri yükleme.** ● Bu bölüm geri alınamayan `enable_op_determinism` çağrısını zaten yaptığı için yeni bir süreçte çalışın. `Dataset.range(64)` üzerinde `shuffle(64, seed=0)` ile karıştıran ve `num_parallel_calls=4` kullanan bir `map` içinde her elemana gürültü ekleyen bir `tf.data` hattı kurun; her çalıştırmayı `tf.keras.utils.set_random_seed(0)` ile başlatın.
    1. Gürültüyü `tf.numpy_function` aracılığıyla NumPy'ın genel üretecinden çekin. Varsayılan `deterministic=True` altında iki çalıştırmanın aynı elemana aynı gürültüyü ekleyip eklemeyeceğini öngörün ve bu öngörüyü rastgeleliğin nereden çekildiği üzerinden gerekçelendirin. Beş çalıştırma boyunca doğrulayın.
    1. Beş çalıştırmayı iki kez daha tekrarlayın: birinde program başında `tf.config.experimental.enable_op_determinism()` çağrılmış olsun, diğerinde bu çağrı olmadan gürültü elemanın değerinden tohumlanan `tf.random.stateless_normal` ile çekilsin. Her sonucu açıklayın.

<!--en:8f0cfda3-->
3. [code] **Iraksama izleyicisi.** ● :numref:`subsec_nan_finder` içindeki sonluluk kontrolünü adım başına çalışan bir eğitim izleyicisine dönüştürün. `Checked` modelini yeniden kurun ve 256 standart normal girdiden oluşan sabit tek bir yığın kullanarak çıktısı ile standart normal hedefler arasındaki ortalama karesel hata üzerinde öğrenme oranı 1 olan SGD ile eğitin. Bir katman çıktısının sonlu olmadığı ilk adımı ve derinliğe göre böyle ilk katmanı raporlayın. Her adımda kaybı da kontrol edin ve herhangi bir katman çıktısından önce sonlu olmaktan çıkıp çıkmadığını raporlayın.

<!--en:8dcf6dd6-->
4. [code] **Gradyan normları.** ● `net` ağını yeniden kurun, artık bloklarının içindeki her `Dense` katmanının çekirdeğini 3 ile çarpın ve sabit bir yığın üzerindeki ortalama karesel çıktıyı kayıp olarak kullanın.
    1. Bu bölümdeki gibi her bloğun çıktı gradyanının normunu ve eğitilebilir değişkenlerin gradyanlarından her bloğun parametre gradyanı normunu hesaplayın. Her iki norm ailesini derinliğe karşı çizin.
    1. Doğrusal bir katmanın çekirdek gradyanını katmanın girdisi ve çıktı gradyanı cinsinden ifade edin. İki derinlik profilinin neden farklılaştığını açıklamak için bu ifadeyi kullanın ve patlayan bir geri sinyali yakalamak için hangi ailenin izlenmesi gerektiğini belirtin.
   :exlabel:`ex_reproducibility-inspection-gradient-norms`

<!--en:5da3ef2e-->
1. [code] **Artık varyans bütçesi.** $\mathbf{x}_k$, $\mathbf{b}_k$ ve $\mathbf{h}_k$ sırasıyla $k$. bloğun girdisini, gövde çıktısını ve çıktısını göstersin; her varyans tüm elemanlar üzerinden alınsın. `method_outputs=nnx.Intermediate` ile yapılan tek bir `nnx.capture` çağrısından her katmanın çıktısını ve her gövdenin çıktısını toplayın. $k$. bloğun girdisi kendisinden önceki katmanın çıktısıdır. :numref:`subsec_activation_stats` içindeki tablonun standart sapmaları her blok gövde çıktısını akışa eklediği için büyür.

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   eşitliğinin her blok için ne kadar yakından sağlandığını ölçün ve bu denklemin atladığı terimi adlandırın.

<!--en:58d803dc-->
2. [code] **Tohumlar ve veri yükleme.** ● Düz Python içinde dört işçili bir girdi hattını benzetimleyin: 20 öznitelikli 64 örnekten oluşan bir veri kümesini işçi başına bir tane olmak üzere dört parçaya bölün ve her işçinin `jax.random.normal` ile kendi örneklerine Gauss gürültüsü eklemesini sağlayın.
    1. Gürültü anahtarlarını tek bir temel anahtarı `jax.random.split(key, 4)` ile işçi başına anahtarlara bölüp her birine `jax.random.fold_in` ile dönem numarasını katlayarak türetin. Aynı temel anahtardan başlayan iki çalıştırmanın özdeş gürültü ürettiğini doğrulayın. Ardından işçi sayısını ikiye indirin ve her örneğin hâlâ aynı gürültüyü alıp almadığını kontrol edin.
    1. Bunun yerine her örneğin anahtarını temel anahtara önce dönem numarasını, ardından örneğin dizinini katlayarak türetin. Her iki kontrolü tekrarlayın ve hangi türetmenin bir örneğin gürültüsünü örneklerin işçilere nasıl atandığından bağımsız kıldığını açıklayın.

<!--en:e3708223-3-->
3. [code] **Iraksama izleyicisi.** ● :numref:`subsec_nan_finder` içindeki sonluluk kontrolünü adım başına çalışan bir eğitim izleyicisine dönüştürün. `net` ağını yeniden kurun ve 256 standart normal girdiden oluşan sabit tek bir yığın kullanarak çıktısı ile standart normal hedefler arasındaki ortalama karesel hata üzerinde öğrenme oranı 1 olan SGD ile eğitin. Bir katman çıktısının sonlu olmadığı ilk adımı ve derinliğe göre böyle ilk katmanı raporlayın. Her adımda kaybı da kontrol edin ve herhangi bir katman çıktısından önce sonlu olmaktan çıkıp çıkmadığını raporlayın.

<!--en:3864c825-->
4. [code] **Gradyan normları.** ● `net` ağını yeniden kurun, artık bloklarının içindeki her doğrusal katmanın çekirdeğini 3 ile çarpın ve sabit bir yığın üzerindeki ortalama karesel çıktıyı kayıp olarak kullanın.
    1. Bu bölümdeki gibi her bloğun çıktı gradyanının normunu ve `nnx.grad` çağrısının döndürdüğü ağaçtan her bloğun parametre gradyanı normunu hesaplayın. Her iki norm ailesini derinliğe karşı çizin.
    1. Doğrusal bir katmanın çekirdek gradyanını katmanın girdisi ve çıktı gradyanı cinsinden ifade edin. İki derinlik profilinin neden farklılaştığını açıklamak için bu ifadeyi kullanın ve patlayan bir geri sinyali yakalamak için hangi ailenin izlenmesi gerektiğini belirtin.
   :exlabel:`ex_reproducibility-inspection-gradient-norms`

<!--en:62210101-->
[Tartışmalar](https://d2l.discourse.group/t/36759)

<!--en:85e9f461-->
Yeniden Üretilebilirlik, Hata Ayıklama ve Model İnceleme<br>**PRNG tohumları ve anahtarları · veri yükleyici işçileri · birleşmeli olmayan GPU atomikleri · ileri ve geri kancalar**

<!--en:8be70322-->
::: {.slide title="Yeniden Üretilebilirlik ve Model İnceleme Neden Birlikte Düşünülmelidir?"}

<!--en:bd549f17-->
[Bilimsel Geçerlilik ve Hata Avı]{.kicker}

<!--en:4f5024a3-->
- **0.3 puanlık doğruluk artışı gerçek mi yoksa rastgele gürültü mü?** *Bire bir aynı* Fashion-MNIST eğitim betiğinin yalnızca rastgele tohumları farklı beş çalıştırması $1\text{--}4$ yüzde puanı aralığına yayılır.

<!--en:fdc66a5a-->
- **Kayıp 40 000. adımda neden `NaN` oldu?** Geç aşama çökmelerinde hata ayıklamak, tam yörüngeyi yeniden üretmeyi ve müdahalesiz kancalarla katman aktivasyonlarını/gradyanlarını incelemeyi gerektirir.

<!--en:004f2dfe-->
::: {.slide title="Rastgelelik Derin Öğrenme Hattına Nereden Girer?"}

<!--en:26be0852-->
[Beş Stokastik Giriş Noktası]{.kicker}

<!--en:0f1d1f3b-->
- **Model ve katman rastgeleliği:** Ağırlık ilkleme ($\mathbf{W}_0$) ve stokastik ileri geçiş maskeleri (seyreltme $\boldsymbol{\xi}_j$).

<!--en:cd7f5dd4-->
- **Veri ve işçi rastgeleliği:** Dönem mini yığın karıştırması, rastgele veri artırmalar ve çatallanmış çok süreçli veri yükleyici işçileri (işçi başına yeniden tohumlanmadığı sürece özdeş NumPy RNG durumunu kopyalar).

<!--en:84402ff4-->
::: {.slide title="Tohumlama Eğitim Yörüngesini Bit Bit Tekrarlar" except="tensorflow"}

<!--en:82b483f9-->
[Genel Tohumlar ve Açık Anahtarlar]{.kicker}

<!--en:3fce1fb4-->
Döngünün dokunduğu her PRNG'yi tohumladığımızda `seed=0` ile yapılan iki çalıştırma son bitine kadar özdeş kayıplar ve ağırlıklar üretir:

<!--en:466a80ed-->
- **Kapsam uyarısı:** Bir çerçeve tohumu Python'un `random` modülünü veya NumPy'ın `np.random` üretecini **tohumlamaz**; veri kümeniz NumPy kullanıyorsa onu da açıkça tohumlayın.

<!--en:18e48e18-->
::: {.slide title="Tohumlama Eğitim Yörüngesini Bit Bit Tekrarlar" only="tensorflow"}

<!--en:82b483f9-2-->
[Genel Tohumlar ve Açık Anahtarlar]{.kicker}

<!--en:3fce1fb4-2-->
Döngünün dokunduğu her PRNG'yi tohumladığımızda `seed=0` ile yapılan iki çalıştırma son bitine kadar özdeş kayıplar ve ağırlıklar üretir:

<!--en:e7c619d6-->
- **Kapsam uyarısı:** `tf.keras.utils.set_random_seed`; Python'un `random` modülünü, NumPy'ın `np.random` üretecini ve TensorFlow'u birlikte tohumlar; yalın `tf.random.set_seed` yalnızca TensorFlow'u kapsar.

<!--en:b5aa835d-->
::: {.slide title="Özel Üreteç Nesneleri Akış Bağlanmasını Önler"}

<!--en:f364e56d-->
[Stokastik Akışları Yalıtma]{.kicker}

<!--en:6f3d7085-->
- Özel bir **üreteç nesnesi** (veya bölünmüş bir anahtar) rastgele bir akışı yalıtır; böylece bir hata ayıklama çağrısı eklemek sonraki ağırlıkları veya yığınları asla kaydırmaz:

<!--en:58685406-->
::: {.slide title="Çok İşçili DataLoader Çatallanma Hatası" only="pytorch,mxnet"}

<!--en:b4aa8ff4-->
[Çatallanan İşçiler Neden Rastgele Çekilişleri Kopyalar?]{.kicker}

<!--en:7301e811-->
Bir `DataLoader` işletim sistemi `fork` çağrısıyla `num_workers=2` süreç başlattığında her işçi, veri kümesi üzerindeki herhangi bir `np.random.default_rng()` özniteliğinin özdeş bir kopyasını miras alır:

<!--en:afbee469-->
- **İşçiler arasında özdeş yığınlar (1. satır):** İşçi başına yeniden tohumlama olmadan İşçi 0 ve İşçi 1 bire bir aynı "rastgele" sayıları üretir; dolayısıyla ilk satırdaki iki yığın özdeştir.

<!--en:6c6a6905-->
- **Çözüm (2. satır):** Her işçinin üretecini `worker_init_fn` içinde `get_worker_info().seed` kullanarak yeniden tohumlayın (veya örnek dizini başına `[base_seed, i]` ile tohumlayın).

<!--en:28be3484-->
::: {.slide title="Çok İş Parçacıklı Veri Hatlarında Deterministik Karıştırma" only="tensorflow"}

<!--en:09dc5457-->
[tf.data Hatlarını Tohumlama]{.kicker}

<!--en:a3ebe9f9-->
- TensorFlow'da `tf.data` tek bir süreç içinde paralel işçi iş parçacıkları çalıştırır ve `.shuffle(buffer_size, seed=0)` üzerinde açık bir `seed=` argümanı alır:

<!--en:d5aafd68-->
::: {.slide title="Açık PRNG Anahtarları Gizli İşçi Durumunu Ortadan Kaldırır" only="jax"}

<!--en:a41ade9b-->
[Saf Değer Olarak Rastgelelik]{.kicker}

<!--en:16ad29af-->
- **Durumsuz fonksiyonel anahtarlar:** JAX'te `jax.random.normal(key, shape)`, `key` değerinin saf deterministik bir fonksiyonudur.

<!--en:e9d84f5c-->
- **Bağımsız işçi akışları:** Temel bir anahtarı `jax.random.split(base_key, num_workers)` veya `jax.random.fold_in(base_key, idx)` ile bölmek kazara akış kopyalanmasını imkânsız kılar.

<!--en:a26ddd2f-->
::: {.slide title="Beş Çalıştırma Boyunca Tohumdan Tohuma Varyansı Ölçme"}

<!--en:866c5107-->
[İstatistiksel Yeniden Üretilebilirlik]{.kicker}

<!--en:fa09763d-->
Özdeş kod ve hiperparametrelerle beş tohum (`0..4`) boyunca Fashion-MNIST üzerinde 3 dönem softmax regresyonu eğitmek stokastik optimizasyonun doğal varyansını ortaya koyar:

<!--en:ace2554f-->
- **Tek tohumlu farka asla güvenmeyin:** Son doğrulama doğrulukları tohumlar arasında $1\text{--}4$ yüzde puanına yayılır; her zaman birden fazla tohum üzerinden **ortalama $\pm$ standart sapma** raporlayın.

<!--en:f97b51cf-->
::: {.slide title="Kayan Nokta Toplaması Neden Birleşme Özelliğine Sahip Değildir?"}

<!--en:227aefdc-->
[Aritmetik Pürüz]{.kicker}

<!--en:41b09298-->
- Her kayan nokta toplaması temsil edilebilir en yakın değere yuvarlandığından $(a + b) + c \neq a + (b + c)$ olur:

<!--en:195b0ccd-->
- **$10^8$ ölçeğinde yutulma:** $10^8$ yakınında komşu `float32` sayıları $8.0$ aralıklıdır; dolayısıyla $(10^8 - 10^8) + 1.0 = 1.0$ iken $10^8 + (-10^8 + 1.0) = 0.0$ çıkar.

<!--en:e40de096-->
::: {.slide title="GPU Atomik İndirgemeleri ve Deterministik Çekirdek Anahtarları"}

<!--en:7bf655ce-->
[Tohumlanmış GPU Çalıştırmaları Neden Ayrışır?]{.kicker}

<!--en:81fab9ba-->
Bir GPU üzerinde binlerce iş parçacığı (`scatter_add`, `index_add_`, gömme geri geçişleri ve evrişimlerde) kısmi toplamları iş parçacıkları hangi sırayla biterse o sırayla işlenen **atomik toplamalarla** paylaşılan kutularda biriktirir:

<!--en:e52aa650-->
- **Bit düzeyinde GPU determinizmini etkinleştirmek:** Deterministik çekirdekleri açmak sabit bir indirgeme ağacını zorlar; böylece ardışık GPU çalıştırmaları bit bit eşleşir.

<!--en:8664cc57-->
::: {.slide title="Bit Düzeyinde Determinizm ve Bilimsel Yeniden Üretilebilirlik"}

<!--en:ce624784-->
[Bit Düzeyinde Tekrarlanabilirliğin Kapsamı]{.kicker}

<!--en:51ff27ba-->
- **Bit düzeyinde determinizm yerel bir hata ayıklama aracıdır:** Bir hatanın veya `NaN` değerinin göründüğü tam adımı ikili aramayla bulmak için **tek makine, tek GPU mimarisi ve tek kütüphane sürümü** üzerinde özdeş bitleri garanti eder.

<!--en:9e71e198-->
- **Bilimsel yeniden üretilebilirlik istatistikseldir:** Gerçek modelleme iyileştirmeleri birden fazla rastgele tohum ($N \ge 5$) boyunca geçerli kalmalı ve donanımlar arasındaki küçük kayan nokta sıra değişimlerine dayanmalıdır.

<!--en:c48b7b58-->
::: {.slide title="Yürütme Kancalarıyla Müdahalesiz Model İnceleme"}

<!--en:e00a8fa3-->
[Katmanları Dışarıdan Gözlemleme]{.kicker}

<!--en:45516778-->
Derin bir ağda veya kilitli bir üçüncü taraf kütüphane modelinde hata ayıklarken `print` deyimleri eklemek için her katmanın `forward` metodunu düzenlemek hantaldır. **Kancalar**, dışarıdan her alt modülün çalıştırması etrafında `__call__` çağrısını sarar:

<!--en:471c5590-->
- **`forward` etrafındaki hat:** `net(X)` çağrısı kayıtlı ön kancaları çalıştırır, `forward(X)` metodunu yürütür ve `(module, inputs, output)` üçlüsünü kayıtlı ileri kancalara geçirir.

<!--en:a372e4ec-->
::: {.slide title="İnceleme İçin 8 Bloklu Artık Dizi Kurma"}

<!--en:e829c7c5-->
[Ölçeklenmemiş Xavier Artık Dizisi]{.kicker}

<!--en:eb11f34b-->
- Xavier tekdüze ağırlıkları ve sıfır ek girdilerle ilklenen 8 bloklu bir artık MLP ($20 \to 64 \to 8\text{ blocks of width } 64 \to 10$) kuruyoruz.

<!--en:5fa35b14-->
::: {.slide title="Kodda 8 Bloklu Artık Dizi"}

<!--en:e829c7c5-2-->
[Ölçeklenmemiş Xavier Artık Dizisi]{.kicker}

<!--en:3a3c44c9-->
::: {.slide title="Derinlik Boyunca Aktivasyon Standart Sapmalarının Profilini Çıkarma"}

<!--en:c53f9012-->
[İleri Kanca Tanısı]{.kicker}

<!--en:2bbaf4b9-->
Her üst düzey modüle bir ileri kanca bağlamak, 256 standart normal girdi üzerindeki tek bir ileri geçişte 10 katmanın tamamı boyunca aktivasyon büyüme profilini yakalar:

<!--en:db1b7ed0-->
- **Bloklar boyunca düzenli büyüme:** Çıktı standart sapması $20 \to 64$ girdi katmanından sonra $\approx 0.7$ değerinden başlar ve sekizinci artık bloktan sonra düzenli biçimde $\approx 3.2\text{--}4.5$ aralığına tırmanır.

<!--en:02967725-->
- **Sıfır model düzenlemesi:** Ara çıktıları dışarıdan yakalamak, katman tanımlarını değiştirmeden her bloğun çıktı ölçeğini temiz biçimde kaydeder.

<!--en:6f6cf73d-->
::: {.slide title="Xavier Artık Blokları Neden Blok Başına √1.5 ≈ 1.22 Büyür?"}

<!--en:3d6d2933-->
[Kanca Ölçümlerinin Analitik Doğrulaması]{.kicker}

<!--en:cdfc798c-->
- **Gövde neden $\frac{1}{2}\text{Var}[\mathbf{x}_k]$ katar:** İlk $64 \to 64$ Xavier katmanı varyansı korur ($1\times$), ReLU ortalama kareyi yarıya indirir ($\frac{1}{2}\times$) ve ikinci Xavier katmanı bu yarıyı korur ($\frac{1}{2}\times$).

<!--en:8f638193-->
- **Kancalarla tam uyum:** $\approx 0.69$ değerinden başlayıp 8 blok boyunca $\sqrt{1.5} \approx 1.225$ ile çarpmak $0.69 \times 1.5^4 \approx 3.5$ öngörür.

<!--en:37f9a4f5-->
::: {.slide title="Sızıntısız Kancalar İçin İki Altın Kural" only="pytorch,mxnet"}

<!--en:895e3c36-->
[Autograd Bellek Sızıntılarını Önleme]{.kicker}

<!--en:7b218dd3-->
1. **Saklanan tensörlere her zaman `.detach()` uygulayın (veya `.item()` ile skaler çıkarın):** Canlı bir `output` aktivasyon tensörünü doğrudan bir Python listesine eklemek, tüm geri hesaplama çizgesini adımlar boyunca GPU belleğinde tutar.

<!--en:1bc33552-->
2. **İşiniz bittiğinde kanca tutamaçlarını her zaman kaldırın (`h.remove()` / `h.detach()`):** Gelecekteki ileri geçişlerde kalıcı olmamaları için geri çağrıların kaydını bir `finally` bloğu içinde silin.

<!--en:050aae61-->
::: {.slide title="Tek Bir İleri Geçişte İlk NaN Katmanını Saptama"}

<!--en:fc2b1478-->
[Otomatik NaN Tuzakları]{.kicker}

<!--en:79a88a35-->
İleri kancalar tam çalıştırma sırasıyla tetiklendiğinden her yaprak katmana bir sonluluk kontrolü (`isfinite(output).all()`) bağlamak anında durur ve `inf` veya `NaN` üreten ilk katmanın adını verir:

<!--en:b284d278-->
::: {.slide title="Derinlik Boyunca Geri Gradyan Normlarını İzleme"}

<!--en:a287f550-->
[Geri Kancalar ve Gradyan Akışı]{.kicker}

<!--en:1cf206ab-->
Geri yayılım sırasında her artık bloğun çıktısındaki gradyan normlarını incelemek, ileri aktivasyon büyümesinin tam ayna görüntüsünü ortaya koyar:

<!--en:5e0d0375-->
- **Geri yönde yükseltme (blok başına $\times 1.2\text{--}1.4$):** Her artık bloğun geri geçişi dal Jacobi matrisini atlama bağlantısının üzerine geri eklediğinden çıktı gradyan normları 8. bloktan 1. bloğa doğru geriye ilerlerken $5\text{--}6\times$ büyür.

<!--en:0ee8c46f-->
::: {.slide title="Kavram Kontrolü: Determinizm, Varyans Artışı ve Kancalar"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:50a73e0a-->
Tanı becerilerinizi şu üç soru üzerinde sınayın:

<!--en:1daec1f8-->
1. Bir eğitim betiği en başta çerçeve PRNG'sini `0` ile tohumluyor. Veri kümesinin `__getitem__` metodu içinde, kendi `__init__` metodunda oluşturulan `self.rng = np.random.default_rng()` üretecini kullanarak Gauss gürültüsü ekliyor. Tek süreçli iki çalıştırma eşleşir mi? `fork` altında 4 veri yükleyici işçisiyle ne olur?

<!--en:bcceb214-->
2. Xavier ile ilklenmiş artık blok dizimizde aktivasyon standart sapması blok başına $\sqrt{1.5} \approx 1.225$ büyür. Kaç $k$ bloktan sonra aktivasyon standart sapması girdi katmanı sonrası değerinin $100\times$ katını aşar?

<!--en:86d9f588-->
3. Bir ileri kanca `.detach()` çağırmadan her adımda `history.append(output)` çalıştırırsa eğitim sırasında GPU belleğine ne olur?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:9de27530-->
1. **Tek süreçli çalıştırmalar farklılaşır**, çünkü `np.random.default_rng()` çerçeve tohumunu yok sayarak taze işletim sistemi entropisi çeker. **Çatallanmış 4 işçiyle 4 işçinin tamamı** `self.rng` nesnesinin özdeş kopyalarını miras alır ve özdeş gürültü uygular.

<!--en:b49f938b-->
2. **$1.5^{k/2} \ge 100 \implies k \ge \frac{2 \ln 100}{\ln 1.5} \approx 22.7$ (23 blok).**

<!--en:ac6ecb24-->
3. **Bellek taşması çökmesi:** Her `output` tüm otomatik türev çizgesini ve ara aktivasyonlarını `history` içinde sonsuza dek canlı tutar.

<!--en:777330a2-->
::: {.slide title="Özet: Yeniden Üretilebilirlik, Hata Ayıklama ve İnceleme"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:27af68a7-->
- **PRNG tohumlama ve istatistik:** Çerçeveyi, NumPy'ı, Python `random` modülünü ve veri yükleyici işçilerini tohumlayın; $N \ge 5$ tohum üzerinden ortalama $\pm$ standart sapma raporlayın.

<!--en:84835d37-->
- **Bit düzeyinde determinizm:** Hata adımı araması sırasında birleşme özelliğine sahip olmayan paralel atomik toplamaları sabit sıralı indirgemelerle değiştirmek için deterministik GPU çekirdeklerini etkinleştirin.

<!--en:3ea0da55-->
- **Yürütme kancaları:** Ölçek profillerini çıkarmak ve ilk `NaN` katmanını yakalamak için ileri aktivasyonları ve geri gradyanları dışarıdan yakalayın (saklanan tensörleri ayırın ve işiniz bittiğinde tutamaçları kaldırın).
