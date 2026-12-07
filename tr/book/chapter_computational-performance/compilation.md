<!--en:95e8cfb0-->
# Hesaplama Çizgeleri ve Derleme

<!--en:44e0f922-->
:numref:`sec_perf_model` içinde sekiz işlemli `gelu_ish` aktivasyon zinciri aynı tensör üzerindeki tek bir toplamadan sekiz ila dokuz kat daha uzun sürdü: her işlem girdilerini DRAM'den okuyup çıktısını geri yazan ayrı bir GPU çekirdeği olarak çalıştı (2 yerine 18 dizi aktarımı). Küçük bir tensör üzerinde aynı zincir ikinci bir nedenden dolayı daha yavaştır: her işlem Python'dan sevk edilir ve ana bilgisayarın her çekirdeği başlatması GPU'nun onu çalıştırmasından daha uzun sürer.

<!--en:b6b2f57c-->
Her iki maliyet de Python işlemlere ulaştıkça onları teker teker çalıştıran *anında yürütmeden* kaynaklanır. Çalıştırma öncesinde tüm programı bir derleyiciye teslim etmek her ikisini de çözer: *işlem kaynaştırma* eleman bazlı zincirleri girdiyi bir kez okuyup çıktıyı bir kez yazan tek bir çekirdekte birleştirir (bant genişliği sınırlı maliyeti giderir), *çekirdek yeniden oynatma* ise çekirdek başlatma dizisini kaydedip tek bir ana bilgisayar çağrısıyla yeniden oynatır (ek yük sınırlı maliyeti giderir). Hesaplama sınırlı büyük bir matris çarpımı tek başına ikisinden de kazanç sağlamaz; ancak etrafındaki eleman bazlı işlemleri derlemek yine de karşılığını verir.

<!--en:5a3b2d23-->
## Çizge Yakalama

<!--en:22dadb52-->
### Hesaplama Çizgeleri

<!--en:55d99e6e-->
Bir sinir ağının işlemleri, düğümleri ilkel işlemler olan ve ayrıtları tensör taşıyan yönlü bir *hesaplama çizgesi* oluşturur (:numref:`fig_compute_graph`). Anında otomatik türev (:numref:`sec_autograd`) ileri geçiş sırasında bir geri şerit kaydetse de bu kayıt ileri geçişin kendisini optimize etmek için çok geç gelir: şerit oluştuğunda her işlem zaten $h$ ana bilgisayar sevk süresini ödemiş ve GPU belleğine kendi gidiş dönüşünü yapmıştır. Programı optimize etmek *çizge yakalamayı*, yani işlemler çalışmadan önce hesaplama çizgesini elde etmeyi gerektirir.

<!--en:27d8c413-->
![Kayıplı iki katmanlı bir ağın hesaplama çizgesi. Otomatik türev alma onu geriye doğru dolaşır; ileri geçişten önce tüm çizgeye sahip olan bir derleyici ise onu yeniden yazabilir.](../img/mdl-perf-compute-graph.svg)

<!--en:aa47bc8e-->
### İzleme

<!--en:7cb3ecc9-->
Modern çerçeveler çizgeleri *izleme* yoluyla yakalar: Python fonksiyonunu şekil ve veri tipi taşıyan ama somut sayısal değer taşımayan sembolik *yer tutucular* üzerinde bir kez çalıştırır (:numref:`fig_compile_pipelines`). Bir yer tutucu üzerindeki her tensör işlemi çizgede bir düğüm olarak kaydedilirken, yalnızca durağan şekillere veya döngü sınırlarına bağlı sıradan Python denetim akışı izleme sırasında açılır. Ardından bir derleyici yakalanan çizgeyi kaynaştırılmış GPU çekirdeklerine indirger ve eşleşen girdi şekilleri ile veri tiplerine sahip gelecek çağrılar için önbelleğe alır.

<!--en:1c591a15-->
![Çizge yakalama. İlk çağrı fonksiyonu yer tutucular üzerinde izler; bir derleyici kaydedilen çizgeyi çekirdeklere dönüştürür ve aynı şekil ile veri tiplerine sahip sonraki çağrılar bunları yeniden kullanır. Bir tensörün değerine bağlı dallanma kaydedilemez ve yeni bir şekil veya veri tipi yeni bir yakalama başlatabilir.](../img/mdl-perf-compile-pipelines.svg)

<!--en:8db0d260-->
PyTorch'ta `torch.compile`, TorchDynamo :cite:`Ansel.Yang.He.ea.2024` aracılığıyla Python bayt kodunu yakalar, tensör işlemlerini bir çizgeye izler, geri çizgeyi önceden yakalamak için AOTAutograd kullanır ve Inductor aracılığıyla her ikisini kaynaştırılmış Triton ve C++ çekirdeklerine derler. Dynamo girdi şekilleri ve veri tipleri üzerine *koruyucular* ekler; böylece koruyucular geçtiğinde sonraki çağrılar doğrudan derlenmiş çekirdeklere atlar.

<!--en:5d9858b6-->
JAX'te `jax.jit`, fonksiyonu soyut izleyici nesneleri kullanarak tipli bir ara gösterime (*jaxpr*, `jax.make_jaxpr` ile incelenebilir) :cite:`Frostig.Johnson.Leary.2018` izler; XLA derleyicisi de bunu girdi şekli ve veri tipiyle önbelleğe alınan kaynaştırılmış GPU çekirdeklerine indirger.

<!--en:cca46009-->
### Değer Üzerinden Dallanmalar

<!--en:5be46261-->
Yer tutucular sayısal değer taşımadığından bir izleyici `if x.sum() > 0:` gibi veriye bağlı bir Python dallanmasını hesaplayamaz. Bir yakalama sisteminin üç olası tepkisi vardır:

<!--en:ac20f079-->
1. Somut bir örnek girdinin izlediği dalı **dondurmak**: hızlıdır, ancak gelecekteki girdilerin diğer dalı izlemesi gerektiğinde sessizce yanlış sonuç üretir.

<!--en:dacbdbae-->
2. Bir hatayla **reddetmek** ve programcının dallanmayı bir çizge ilkeli olarak ifade etmesini istemek: ya bir *seçme* işlemi (her iki dalı da hesaplayıp birini seçer) ya da bir *koşullu işlem*.

<!--en:d69e06ac-->
3. Bir *çizge kesmesi* ekleyerek Python'a **geri düşmek**: ilk çizgeyi koşulda sonlandırmak, somutlaşan değer üzerinde dallanmayı Python'a hesaplatmak ve ikinci bir derlenmiş çizgede devam etmek.

<!--en:a7fa1d29-->
Durağan tensör şekilleri üzerindeki dallanmalar (`if x.shape[0] > 4:`) izleme zamanında bilinir ve özel bir işlem gerektirmez. Çerçevemizin veriye bağlı bir dallanmayı nasıl ele aldığına bakalım.

<!--en:a7adc669-->
Varsayılan olarak `torch.compile` bir çizge kesmesi ekler: Çizge 1 `x * 2` ve `x.sum() > 0` ifadelerini hesaplar, `if` koşulunu değerlendirmek üzere denetimi Python'a döndürür ve seçilen dal için Çizge 2'yi sevk eder. `fullgraph=True` vermek (veya `torch.export` kullanmak) bunun yerine çizge kesmelerini reddederken, dallanmayı `torch.where(x.sum() > 0, x + 1, x - 1)` ile yeniden yazmak tek bir çizge yakalar. Daha eski olan `torch.jit.trace` ise örnek girdisinin dalını dondurur.

<!--en:d59ca368-->
`jax.jit`, `TracerBoolConversionError` fırlatarak reddeder. Python `if` yapısını `jax.lax.select` (veya yalnızca tek bir dalın hesaplanması gerektiğinde `jax.lax.cond`) ile değiştirmek tek bir jaxpr üretir.

<!--en:91208d38-->
### Şekiller ve Yeniden Derleme

<!--en:c72c3a61-->
Derleyiciler çekirdekleri tensör şekillerine (karo boyutları, döngü sınırları, bellek yerleşimleri) göre özelleştirdiğinden, bir dönemin kısa kalan son mini yığını veya değişken dizi uzunlukları gibi değişen girdi şekilleri derleyici sembolik boyutlara genelleme yapmadığı sürece yeniden derlemeyi tetikler. Uygulamada girdileri ya küçük bir kova şekilleri kümesine dolgularız ya da değişen eksenleri dinamik olarak işaretleriz.

<!--en:f606d72a-->
Dynamo ilk çağrıda ($n = 8$) derler, ikinci çağrıda ($n = 8$) bu çizgeyi yeniden kullanır ve $n = 16$ gördüğünde sembolik bir boyutla (`SymInt` `s77`) yeniden derler; bu da daha sonra ek derleme olmadan $n = 32$ boyutunu işler.

<!--en:913152c4-->
`jax.jit` katı biçimde durağan şekillere özelleşir: Python `print` çağrısı 8, 16 ve 32 uzunlukları için izleme sırasında çalışırken (dört çağrı için üç izleme), 8 uzunluğundaki ikinci çağrı önbellekten karşılanır.

<!--en:7fbec394-->
## İşlem Kaynaştırma

<!--en:287b41dd-->
### Bellek Trafiği Sayımı

<!--en:83aba589-->
Anında yürütmede `gelu_ish(x)` sekiz eleman bazlı çekirdek çalıştırır (her biri bir dizi okuyup bir dizi yazan altı tekli işlem artı her biri iki dizi okuyup bir dizi yazan iki ikili işlem) ve $nb$ bayt boyutunda $10 + 8 = 18$ dizi taşır. Kaynaştırılmış bir çekirdek ise `x` girdisini bir kez okur, yedi ara değerin tamamını yazmaçlarda tutar ve çıktıyı bir kez yazar (:numref:`fig_fusion`); böylece bellek trafiğini şu oranda azaltır:

<!--en:fffde429-->
Kaynaştırılmış çekirdek bile fp32 biçiminde 8 bayt başına yalnızca yaklaşık 12 FLOP ($I \approx 1.5 \ll 82$ FLOP/bayt) gerçekleştirdiğinden her iki sürüm de bant genişliği sınırlıdır ve kaynaştırma `gelu_ish` zincirini yaklaşık $9\times$ hızlandırmalıdır.

<!--en:86dc3a23-->
![`gelu_ish` bellek trafiği. Anında yürütme on dizi okuyup sekiz dizi yazan sekiz çekirdek çalıştırır; kaynaştırılmış çekirdek girdiyi bir kez okur, yedi ara sonucu yazmaçlarda tutar ve sonucu bir kez yazar.](../img/mdl-perf-fusion.svg)

<!--en:d7d6149b-->
Her iki sürüm de bellekten 0.6–0.9 TB/s hızında akış yapar ve derlenmiş sürüm yalnızca 18 DRAM aktarımının 16 tanesini ortadan kaldırarak $8\times$ ile $11\times$ arasında, yani tam $9\times$ bayt sayısı öngörümüz civarında daha hızlı çalışır.

<!--en:f853597c-->
Bir Transformer bloğunun içinde aktivasyon kaynaştırma ne kadar önemlidir? bf16 biçiminde $d = 2048$ genişliğine ve $4d = 8192$ FFN gizli genişliğine sahip 1B parametreli bir GPT modelinde, $M$ belirteç üzerindeki kaynaştırılmamış 8 işlemli bir aktivasyon $18 \cdot 4dM \cdot 2 = 144\,dM$ bayt taşırken çevresindeki iki FFN matris çarpımı $2 \cdot 2 \cdot M \cdot d \cdot 4d = 16\,d^2M$ FLOP gerçekleştirir. Süre oranları $M$ belirteç sayısından bağımsızdır:

<!--en:5e925a0c-->
$I^* = 164$ FLOP/bayt ve $d = 2048$ için durum böyledir. Kaynaştırılmadığında aktivasyon iki matris çarpımının neredeyse dörtte üçü kadar süre alır; kaynaştırıldığında ise onda birinin altına iner.

<!--en:85242db0-->
### Kaynaştırma Örüntüleri

<!--en:e4d3ed11-->
Derleyiciler rutin olarak iki örüntüyü kaynaştırır:

<!--en:df4e3d0d-->
* **Eleman bazlı zincirler** (aktivasyonlar, artık toplamalar, seyreltme maskeleri, optimize edici güncellemeleri); burada her iş parçacığı çıktının $i$. elemanını yazmaçlarda hesaplar.

<!--en:32cbb421-->
* **Satır indirgemeleri** (softmax, LayerNorm, RMSNorm); burada her satır yonga üstü SRAM'e sığar, böylece çekirdek satırı bir kez okur, indirgemeyi ve normalleştirmeyi yonga üzerinde hesaplar ve çıktıyı bir kez yazar.

<!--en:30a0468f-->
Derleyiciler yeni algoritmalar icat etmez: hesaplama sınırlı bir matris çarpımını hızlandıramaz ve çevrim içi softmax yeniden ölçeklemesiyle (CUDA veya Triton :cite:`Tillet.Kung.Cox.2019` içinde elle yazılır) $T \times T$ dikkat matrisini somutlaştırmaktan kaçınan FlashAttention (:numref:`sec_attention-at-scale`, :cite:`Dao.Fu.Ermon.ea.2022`) gibi karolu algoritmaları keşfedemez.

<!--en:e0e5282d-->
## Eğitim Adımını Derleme

<!--en:cdb85962-->
Şimdi 512 örnekli bir yığın üzerinde `gelu_ish` aktivasyonlu 1024 genişliğindeki 4 katmanlı bir MLP için tam bir eğitim adımını (ileri geçiş, karesel kayıp, geri geçiş ve SGD güncellemesi) derleyelim.

<!--en:108b545e-->
Adım süresini öngörelim. Dört ileri çarpım ve yedi geri çarpım (ilk katman girdi gradyanına ihtiyaç duymaz) yaklaşık $11 \times 2
\cdot 512 \cdot 1024^2 \approx 1.2 \times 10^{10}$ FLOP gerçekleştirirken (tf32 içinde 82.6 TFLOP/s hızda 0.14 ms), 16 MiB parametreyi okumak ve güncellemek yaklaşık 96 MiB taşır (1 TB/s hızda 0.10 ms); böylece gerçek cihaz işi **yaklaşık 0.25 ms** tutar. Buna karşılık anında yürütme her biri $h \ge 10$ µs süren 100'ün üzerinde ayrı işlem başlatır (> 1 ms ana bilgisayar başlatma ek yükü) ve anında adımı ek yük sınırlı hale getirir.

<!--en:6c0e6c27-->
Derleme ilk çağrıda $t_\textrm{compile}$ maliyeti doğurduğu ve adım başına $t_\textrm{eager} - t_\textrm{compiled}$ tasarruf sağladığı için şu adım sayısından sonra başa baş noktasına ulaşır:

<!--en:39d3d2ee-->
adım.

<!--en:1ae65b56-->
Varsayılan `torch.compile`, adımı $2\times$ oranından az hızlandırarak 0.25 ms cihaz işinin 5–10× üzerinde kalır: `torch.autograd.grad` ileri/geri geçiş ile parametre güncellemesi arasında bir çizge kesmesine neden olur ve Inductor'ın ürettiği sarmalayıcı yine her çekirdeği Python'dan teker teker başlatır.

<!--en:c9f8115f-->
`jax.jit`; ileri geçişi, geri geçişi ve güncellemeyi tek çağrıda başlatılan tek bir XLA programına derler ve yaklaşık 0.25 ms içinde çalışır; kâğıt üzerindeki tahminimizle eşleşir ve derlenmemiş JAX çalıştırmasından yaklaşık $100\times$ daha hızlı koşar.

<!--en:f58957fb-->
## Çekirdek Yeniden Oynatma

<!--en:769fb216-->
Kaynaştırma matris çarpımlarını birleştiremez ve geriye kalan çekirdekler kısa olduğunda çekirdek başına ana bilgisayar başlatmaları adım süresine egemen olur. 64 örnekli bir yığın üzerinde $\tanh$ aktivasyonlu, 256 genişliğinde ek girdisiz 60 doğrusal katmandan oluşan bir diziyi düşünün (çağrı başına 120 işlem). Her katman yalnızca $8.4 \times 10^6$ FLOP gerçekleştirir ve 384 KiB taşır (çatı çizgisinde < 0.5 µs ve donanım çekirdek başlatma tabanının üzerinde çekirdek başına yaklaşık 1–3 µs ile yaklaşık 4–5 µs gerçek cihaz yürütmesi); buna karşılık anında yürütme işlem başına $h$ (toplamda $120\,h$) öder.

<!--en:a6caae63-->
Çekirdek başına ana bilgisayar sevkini ortadan kaldırmak için NVIDIA GPU'ları *CUDA çizgelerini* destekler: çalışma zamanı çekirdek başlatma dizisini ve sabit tampon adreslerini bir kez kaydeder, ardından tüm diziyi tek bir ana bilgisayar başlatmasıyla yeniden oynatır. Tampon adresleri ve şekiller kaydın içine gömüldüğünden yeniden oynatma öncesinde girdiler sabit tamponlara kopyalanır ve bir sonraki yeniden oynatmada çıktıların üzerine yazılır.

<!--en:4e6fc1af-->
![Kısa çekirdeklerden oluşan bir dizi için ana bilgisayar ve cihaz zaman çizelgeleri. Çekirdek başına bir başlatmayla GPU her çekirdekten önce ana bilgisayarı bekler ve aralarda boşta kalır. Bir CUDA çizgesi tek bir başlatmanın ardından tüm diziyi yeniden oynatır; böylece çekirdekler arka arkaya çalışır.](../img/mdl-perf-kernel-replay.svg)

<!--en:80357d2a-->
:numref:`fig_kernel_replay` bu iki zaman çizelgesini karşılaştırır. Çekirdeklerin kendisi her ikisinde de aynı süreyi alır; yeniden oynatmanın ortadan kaldırdığı şey aralarındaki boşta bekleme süresidir.

<!--en:9111087b-->
Varsayılan `torch.compile` (`fused`) anında yürütmeden zar zor daha hızlıdır: Inductor matris çarpımlarını cuBLAS kütüphanesine devrettiği için $\tanh$ işlemini bunların içine kaynaştıramaz ve tüm çekirdekleri Python'dan teker teker başlatmayı sürdürür (GPU'yu çağrının yalnızca yaklaşık %15'i boyunca meşgul bırakır). `mode='reduce-overhead'` aracılığıyla CUDA çizgelerini etkinleştirmek tüm diziyi tek başlatmada yeniden oynatarak çağrı süresini yaklaşık $7\times$ azaltır ve yaklaşık 0.3 ms olan gerçek GPU yürütme süresine indirir.

<!--en:b71a7efd-->
:numref:`subsec_comp-wholestep` içindeki MLP eğitim adımına `mode='reduce-overhead'` uygulamak benzer biçimde adım süresini bir milisaniyenin altına indirir; GPU öngörülen 0.25 ms boyunca meşgul kalırken kalan süre `autograd.grad` çizge kesmesinde Python içinde harcanır.

<!--en:460b5f69-->
`jax.jit` her $\tanh$ işlemini doğrudan izleyen matris çarpımının içine kaynaştırır ve derlenmiş diziyi bir XLA komut tamponu (CUDA çizgesi) olarak yeniden oynatarak anında sevkinden yaklaşık $30\times$ daha hızlı çalışır ve yaklaşık 0.25 ms süren çağrının neredeyse tamamında GPU'yu meşgul tutar.

<!--en:70f26cee-->
## Derlemenin Sınırları

<!--en:b55fbcfa-->
Derleme yalnızca bir program $n^*$ adımdan daha fazla çalıştığında ve bant genişliği sınırlı zincirlerde ya da ana bilgisayar başlatma ek yükünde önemli zaman harcadığında karşılığını verir. Üç pratik uyarıyı aklınızda tutun:

<!--en:37625f26-->
* **Tensör değerleri üzerinden dallanmalar:** Skaler bir kaybı günlüğe kaydetmek, `if loss < 0.1:` sınaması yapmak veya veriye bağlı dizinleme (`x[x > 0]`) çizge kesmelerini ya da hataları zorlar. Ana bilgisayar okumalarını derlenmiş fonksiyonların dışında tutun ve çizge içi dallanmaları `where` / `select` veya `cond` ile ifade edin.

<!--en:d85daa43-->
* **Değişen şekiller:** Değişken dizi uzunlukları veya bir dönemdeki kısa son mini yığın tekrarlanan yeniden derlemeleri tetikleyebilir. Son mini yığını atın veya dolgulayın, değişken uzunluklu dizileri ise kovalara ayırın.

<!--en:797b1e6a-->
* **Hata ayıklama:** Derlenmiş çekirdekler Python içinde satır satır çalışmaz. Önce anında kipte doğrulayıp hata ayıklayın, ardından derleyin.

<!--en:30ac03ff-->
## Özet

<!--en:df5d929c-->
Anında yürütme her seferinde tek bir işlem yürüterek çekirdek başına $h$ ana bilgisayar sevk gecikmesi ve eleman bazlı işlem başına bir DRAM gidiş dönüşü öder. İzleme, çalıştırma öncesinde sembolik yer tutucular üzerinde bir hesaplama çizgesi yakalar; veriye bağlı dallanmalar seçme veya koşullu ilkellerle yeniden yazılmalı ya da çizge kesmelerine katlanmalıdır ve boyutlar sembolik olmadığı sürece şekil değişimleri yeniden derlemeyi tetikler. İşlem kaynaştırma eleman bazlı zincirleri ve yonga üstü satır indirgemelerini tek çekirdeklerde birleştirerek `gelu_ish` bellek trafiğini ve çalışma süresini dokuz kat azaltırken, CUDA çizgesi yeniden oynatma küçük modeller ve yığınlar için çekirdek başına ana bilgisayar başlatma ek yükünü ortadan kaldırır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:762f77d9-->
1. [code] **Değere bağlı dallanmalar.** :numref:`subsec_comp-capture` içindeki `f` fonksiyonu `if` noktasında çizgeyi keser.
    1. `f` fonksiyonunu `fullgraph=True` ile derleyin ve hatayı okuyun. Dallanmayı `torch.cond` ile yeniden yazın, `torch._dynamo.explain` ile tek bir çizge yakaladığını doğrulayın ve `torch.cond` ile `torch.where` yaklaşımlarını karşılaştırın.
    1. Derlenmiş özgün sürümü ve derlenmiş `torch.where` sürümünü `d2l.Benchmark` ile 8 elemanlı bir girdi ve $4000 \times 4000$ boyutlu bir girdi üzerinde ölçün ve her boyuttaki farkı açıklayın.
    1. (Her iki dalı da hesaplayan) `torch.where` kullanımının bir çizge kesmesinden daha maliyetli olduğu bir dal çifti tanımlayın.

<!--en:0a7fd4f0-->
2. [code] **Şekil değişimleri.** `torch.compile` girdi şekilleri üzerine koruyucular koyar ve bir koruyucu başarısız olduğunda yeniden derler (:numref:`subsec_comp-capture`).
    1. `torch.tanh(x) * 2 + 1` ifadesini `recording_backend` ile derleyin ve $8, 16, 32, \ldots, 8192$ uzunluklu vektörler üzerinde çağırın. Derlemeleri sayın ve `torch._logging.set_logs(recompiles=True)` ile nedenlerini inceleyin.
    1. İlk çağrıdan önce `dynamic=False` ile ve `torch._dynamo.mark_dynamic(x, 0)` ile tekrarlayın. Her durumda kaç derleme gerçekleşir ve `mark_dynamic` ne zaman tercih edilir?

<!--en:a478c077-->
1. [code] **Değere bağlı dallanmalar.** İzleme argüman değerlerini sembolik yer tutucularla değiştirir (:numref:`subsec_comp-capture`).
    1. `f` fonksiyonunun dallanmasını `jnp.where` ve `jax.lax.cond` ile yeniden yazın ve `jax.make_jaxpr` ile her iki jaxpr çıktısını inceleyin. Çalışma zamanında her biri hangi işlemleri yürütür?
    1. Bir vektör yığını üzerinde `jax.lax.cond` sürümüne `jax.vmap` uygulayın ve jaxpr çıktısını inceleyin. Koşullu ifadeye ne oldu ve neden?
    1. `x.shape[0] > 4` üzerinden dallanan bir fonksiyonu derleyin ve 3, 5 ve 6 uzunluklu vektörler üzerinde çağırın. Neden başarılı olur ve kaç kez izleme yapar?

<!--en:7fb6b456-->
2. [code] **Şekil değişimleri.** Derlenmiş bir fonksiyon argüman şekillerine özelleşir (:numref:`subsec_comp-capture`).
    1. İzleme sırasında bir Python sayacını artıran ve `jnp.tanh(x).mean()` döndüren bir fonksiyonu derleyin. 100, 200 ve 300 uzunluklu vektörler üzerinde (her biri üç kez) çağırın ve ilk çağrı ile önbellekli çağrı sürelerini karşılaştırın.
    1. Tek bir izlemenin her üç uzunluk için de dolgusuz tam ortalamayı hesaplaması amacıyla her girdiyi 512 uzunluğuna dolgulayın ve bir maske veya uzunluk geçirin.
    1. Uzunluğu izlenen bir dizi olarak geçirmeyi `static_argnums` ile işaretlemekle karşılaştırın.

<!--en:e7515bd3-->
3. [code] **Matris çarpımı arkasında kaynaştırma.** ● Derleme büyük bir matris çarpımını değiştirmeden bırakır ancak onu izleyen eleman bazlı zinciri kaynaştırır. Tepe hızı $P$, bant genişliği $\beta$ ve sırt noktası $I^* = P/\beta$ olan bir GPU üzerindeki $n \times n$ boyutlu bf16 `a` matrisi için `gelu_ish(a @ a)` hesabını ele alın. Çarpımı hesaplama sınırlı ($2n^3/P$ saniye), zinciri ise bant genişliği sınırlı (kaynaştırıldığında 2 diziye karşılık anında kipte $b = 2$ baytlık $n^2$ elemanlı $m = 18$ dizi) olarak modelleyin.
    1. Derlenmiş çalıştırmanın anında yürütmeye göre $S(n)$ hızlanma sınırını $n, m, b, I^*$ cinsinden türetin, RTX 4090 ($I^* \approx 164$) üzerinde $n = 1024, 4096, 16384$ noktalarında hesaplayın ve $S(n) = 1.1$ olan $n$ değerini bulun.
    1. $n = 256, 512, \ldots, 8192$ için `gelu_ish(a @ a)` hesabının anında ve derlenmiş sürelerini ölçün, ölçülen hızlanmayı $S(n)$ karşısında çizin ve nerede farklılaştıklarını açıklayın.

<!--en:54b376df-->
4. **Bir indirgemeyi kaynaştırmak.** ● $R \times d$ boyutlu bir fp32 matrisi üzerinde sayısal olarak kararlı satır bazlı softmax beş anında işlem olarak yazılabilir: satır en büyüğü, çıkarma, üstel alma, satır toplamı ve bölme.
    1. Beş anında çekirdek ile her satırı SRAM içinde tutan kaynaştırılmış tek bir çekirdek için DRAM okuma ve yazmalarını ($Rd$ ile orantılı terimleri tutarak) sayın ve bant genişliği sınırlı hızlanma çarpanını belirtin.
    1. Bir satır SRAM kapasitesini aştığında en büyüğü ve toplamı ayrı geçişlerde hesaplayan kaynaştırılmış bir çekirdek ile $m_j = \max(m_{j-1}, x_j)$ ve $s_j = s_{j-1} e^{m_{j-1} - m_j} + e^{x_j - m_j}$ değerlerini tutan çevrim içi tek geçişli bir indirgeme için gereken en az geçiş sayısını bulun. $s_d = \sum_{j=1}^d e^{x_j - m_d}$ eşitliğini doğrulayın.

<!--en:1472d075-->
5. [code] **Optimize ediciyi derlemek.** ● :numref:`subsec_comp-wholestep` içindeki adımı `torch.optim.Adam` (`zero_grad`, `backward`, `step`) kullanarak yeniden yazın.
    1. Adımı `torch._dynamo.explain` ile inceleyin: kaç çizge yakalar ve nerede kesilir?
    1. Tek bir SGD güncellemesi ile tek bir Adam güncellemesinin (:numref:`sec_adam`) okuduğu ve yazdığı en az parametre boyutlu dizi sayısını bulun, her iki optimize edici için anında ve derlenmiş adımların süresini ölçün ve güncellemeyi derlemenin neden birinde diğerinden daha fazla kazandırdığını açıklayın.

<!--en:8e057904-->
5. [code] **İzleme zamanı sabitleri.** Derlenmiş bir fonksiyonun Python gövdesi yalnızca izleme sırasında çalışır (:numref:`subsec_comp-capture`).
    1. `x + np.random.randn()` döndüren bir fonksiyonu derleyin, iki kez çağırın, jaxpr çıktısını inceleyin ve iki çıktıyı açıklayın.
    1. Derlenmiş bir seyreltme fonksiyonunun bir Python genel değişkeninden PRNG anahtarı okuduğunu varsayalım. Genel değişken yeniden atandığında adımlar boyunca ne olacağını açıklayın ve her çağrının yeni bir maske çekmesi için fonksiyonu yeniden yazın.

<!--en:56479ab6-->
6. [code] **Ek yük kesişim noktası.** ● :numref:`subsec_comp-overhead` içindeki 60 katmanlı diziyi kullanarak çekirdek yeniden oynatmanın nerede önemini yitirdiğini araştırın:
    1. 256 genişliğinde $L \in [10, 200]$ derinlikleri için anında ve yeniden oynatılan çalıştırma sürelerini ölçün, $t(L) = c + sL$ doğrusunu oturtun ve eğimleri karşılaştırın.
    1. $\max(\textrm{FLOPs}/P, \textrm{bytes}/\beta) = h$ bağıntısından tek bir katmanın matris çarpımının yürütülmesinin başlatılması kadar uzun sürdüğü genişliği öngörün. Ardından 60 derinliğinde 64 ile 4096 arasındaki genişlikler için anında ve yeniden oynatılan süreleri ölçün ve kesişim genişliğini öngörünüzle karşılaştırın.
    1. Anında katman dizisinin `d2l.kernel_times` ve `d2l.show_profile` ile profilini çıkarın; meşgul cihaz payını ve başlatma başına gerçek süreyi derlenmiş profille karşılaştırın.

<!--en:6c738e4b-->
[Tartışmalar](https://d2l.discourse.group/t/36789)

<!--en:291b8372-->
Derleyiciler, operatör kaynaştırma ve çizge yakalama<br>**çizge yakalama ve izleme · değer dallanmaları ve dinamik şekiller · operatör kaynaştırma · tam adım derlemesi · CUDA çizgeleri**

<!--en:95a244b6-->
::: {.slide title="Sekiz İşlemli Bir Aktivasyon Neden Gerekenin 9× Katı Bayt Taşır?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:51b17eea-->
- **Gereksiz DRAM gidiş dönüşleri:** Anında kipte 8 işlemli `gelu_ish(x)`, 10 dizi okuyup 8 dizi yazan 8 ayrı çekirdek başlatır (en az $122\text{ MiB}$ karşısında $18 \times 61\text{ MiB} = 1.07\text{ GiB}$).

<!--en:325b12e9-->
- **Çekirdek başına ana bilgisayar sevki:** Küçük tensörlerde Python 8 çekirdeğin her biri için $h$ ($10\text{--}100\,\mu\text{s}$) başlatma gecikmesi öder.

<!--en:978513f3-->
- **Derleyici çözümü:** Operatör kaynaştırma ara değerleri yazmaçlarda tutar ($9\times$ daha az DRAM trafiği) ve CUDA çizgesi yeniden oynatma ana bilgisayar sevkini 1 çağrıya indirir.

<!--en:e4292703-->
::: {.slide title="Anında Autograd ve Önceden Çizge Yakalama"}

<!--en:efcc5bd7-->
[Hesaplama Çizgeleri]{.kicker}

<!--en:759545f6-->
- **Anında otomatik türev neden çok geç kalır:** Anında kip ileri geçiş *sırasında* dinamik olarak bir geri şerit kurar; şerit var olduğunda her ileri işlem zaten $h$ ana bilgisayar başlatma gecikmesini ödemiş ve çıktısını GPU DRAM'ine yazmıştır.

<!--en:7cf22f1d-->
- **Önceden çizge yakalama:** `add` işlemini `relu` içine kaynaştırmak veya bellek yeniden kullanımını planlamak için derleyicinin ileri ve geri hesaplama çizgelerini çekirdekleri çalıştırmadan *önce* yakalaması gerekir.

<!--en:f7a1941e-->
::: {.slide title="Sembolik İzleme ve Derleme Hatları" only="pytorch"}

<!--en:97d34cad-->
[Yer Tutucu İzleme]{.kicker}

<!--en:edbaa7ac-->
- **İzleme nasıl çalışır:** İlk çağrıda çerçeve, `shape` ve `dtype` taşıyan fakat sayısal değer taşımayan sembolik **yer tutucular**, yani izleyiciler kullanarak Python fonksiyonunu çalıştırır; durağan Python döngülerini açarken her tensör ilkelini bir çizgeye kaydeder.

<!--en:06427ed4-->
- **İndirgeme ve önbellekleme (`torch.compile`):** TorchDynamo bayt kodunu yakalar, AOTAutograd geri geçişi izler ve Inductor şekil/veri tipi kontrolleriyle korunan kaynaştırılmış Triton/C++ çekirdekleri üretir.

<!--en:1629898a-->
::: {.slide title="Sembolik İzleme ve Derleme Hatları" only="jax"}

<!--en:97d34cad-2-->
[Yer Tutucu İzleme]{.kicker}

<!--en:edbaa7ac-2-->
- **İzleme nasıl çalışır:** İlk çağrıda çerçeve, `shape` ve `dtype` taşıyan fakat sayısal değer taşımayan sembolik **yer tutucular**, yani izleyiciler kullanarak Python fonksiyonunu çalıştırır; durağan Python döngülerini açarken her tensör ilkelini bir çizgeye kaydeder.

<!--en:813d698d-->
- **İndirgeme ve önbellekleme (`jax.jit`):** `jax.jit` tipli bir `jaxpr` izler; XLA bunu girdi şekli ve veri tipiyle önbelleğe alınan kaynaştırılmış GPU çekirdeklerine indirger.

<!--en:2aaed29f-->
::: {.slide title="İzleyicinin Veriye Bağlı Dallanmaları Ele Almasının Üç Yolu" only="pytorch"}

<!--en:e9cfaa0d-->
[Denetim Akışı]{.kicker}

<!--en:e2c608a3-->
- **1. Dondurma (`torch.jit.trace`):** Yalnızca tek bir örnek girdinin izlediği dalı kaydeder; hızlıdır, ancak yeni girdiler diğer dalı izlediğinde **sessizce yanlış** sonuç verir.

<!--en:099f78fb-->
- **2. Reddetme (`fullgraph=True`):** İzleme zamanı hatası fırlatır ve tek bir kaynaştırılmış program içinde çizge ilkellerini (`torch.where` veya `torch.cond`) zorunlu kılar.

<!--en:3e503c19-->
- **3. Geri düşme (`torch.compile` varsayılanı):** Çizge 2'yi başlatmadan önce `if` koşulunu değerlendirmek üzere GPU'yu Python ile eşzamanlayan bir **çizge kesmesi** ekler.

<!--en:95539374-->
::: {.slide title="İzleyicinin Veriye Bağlı Dallanmaları Ele Almasının Üç Yolu" only="jax"}

<!--en:e9cfaa0d-2-->
[Denetim Akışı]{.kicker}

<!--en:f0340d49-->
- **1. Dondurma:** Yalnızca tek bir örnek girdinin izlediği dalı kaydeder; hızlıdır, ancak yeni girdiler diğer dalı izlediğinde **sessizce yanlış** sonuç verir.

<!--en:aa74b647-->
- **2. Reddetme (`jax.jit`):** İzleme zamanı hatası fırlatır ve tek bir kaynaştırılmış program içinde çizge ilkellerini (`jnp.where`/`lax.select` veya `lax.cond`) zorunlu kılar.

<!--en:b94bcc63-->
- **3. Geri düşme:** Çizge 2'yi başlatmadan önce `if` koşulunu değerlendirmek üzere GPU'yu Python ile eşzamanlayan bir **çizge kesmesi** ekler.

<!--en:45eb0d3f-->
::: {.slide title="torch.compile İçinde Çizge Kesmeleri ve torch.where" only="pytorch" layout="tall-output"}

<!--en:30d41c86-->
[PyTorch İçinde Değer Dallanmaları]{.kicker}

<!--en:43f98baa-->
Veriye bağlı `if x.sum() > 0:` içeren bir fonksiyonu `torch._dynamo.explain` ile incelemek TorchDynamo'nun programı dal üzerinden nasıl böldüğünü ortaya koyar:

<!--en:341b715a-->
- **İki çizge, bir kesme:** Çizge 1 `x * 2` ve mantıksal skaler `x.sum() > 0` hesabını yapar; Python bu mantıksal değeri okumak için cihaz üzerinde bekler ve Çizge 2'yi (`x + 1` veya `x - 1`) sevk eder.

<!--en:893703c4-->
- **Tek çizgeli yeniden yazım:** `if` yerine `torch.where(x.sum() > 0, x + 1, x - 1)` (veya `torch.cond`) kullanmak ana bilgisayar eşzamanlama engelini ortadan kaldırır ve tek bir çizge yakalar (`fullgraph=True`).

<!--en:1bd2b4f7-->
::: {.slide title="jax.jit İçinde TracerBoolConversionError ve lax.select" only="jax"}

<!--en:98a6e086-->
[JAX İçinde Değer Dallanmaları]{.kicker}

<!--en:9d846b3c-->
JAX'te `jax.jit` içinde izlenen bir `x.sum() > 0` mantıksal dizisini Python `bool` değerine dönüştürmeye çalışmak anında `TracerBoolConversionError` fırlatır:

<!--en:e91d572f-->
- **`jax.lax.select` (veya `jnp.where`):** Tek bir `jaxpr` içinde iki hafif eleman bazlı dalı da hesaplar ve hiçbir ana bilgisayar eşzamanlaması olmadan cihaz üzerinde çıktıyı seçer.

<!--en:75921dac-->
- **`jax.lax.cond`:** Yalnızca seçilen dalın çalışması gerektiğinde (örneğin maliyetli bir hesaplamayı atlarken) gerçek bir koşullu ilkel derler.

<!--en:bf151a78-->
::: {.slide title="Dynamo İçinde Şekil Koruyucuları ve Sembolik Boyutlar" only="pytorch"}

<!--en:38a5ae77-->
[Dinamik Şekiller]{.kicker}

<!--en:e01a3cba-->
Derlenmiş çekirdekler karo boyutlarını ve döngü sınırlarını tensör şekillerine özelleştirdiğinden girdi uzunluklarını değiştirmek koruyucu hatalarını ve yeniden derlemeyi tetikler:

<!--en:1d1ebe6a-->
- **Otomatik sembolik genelleme:** Dynamo $n = 8$ için bir kez derler, ikinci $n = 8$ çağrısında önbellekteki çekirdeği yeniden kullanır ve $n = 16$ gördüğünde ek derleme olmadan $n = 32$ boyutunu da işleyen sembolik bir tamsayı boyutuyla (`SymInt` `s77`) yeniden derler.

<!--en:c7d6ada6-->
::: {.slide title="jax.jit İçinde Durağan Şekil Özelleştirmesi ve Önbellekleme" only="jax"}

<!--en:8b31df1d-->
[Durağan Şekiller]{.kicker}

<!--en:5cbdc3cf-->
`jax.jit`, derlenmiş XLA çalıştırılabilirlerini her argümanın tam durağan `shape` ve `dtype` değerleriyle anahtarlayarak önbelleğe alır:

<!--en:e59c6465-->
- **Yan etkiler yalnızca izleme sırasında çalışır:** Python `print` çağrısı her farklı uzunluk ($8, 16, 32$) için ilk çağrıda çalışırken, $8$ uzunluğundaki ikinci çağrı Python'u yeniden çalıştırmadan doğrudan derlenmiş önbelleğe isabet eder.

<!--en:122ef6af-->
::: {.slide title="Yeniden Derleme Olmadan Düzensiz Uzunluklu Dizileri İşleme"}

<!--en:a8f5cb57-->
[Kovalama ve Dolgulama]{.kicker}

<!--en:2ca990ea-->
- **Dolgusuz düzensiz uzunluklar ($100, 128, 75$):** Her yeni dizi uzunluğu birkaç saniyelik bir derleme duraksamasını tetikleyerek eğitim döngüsünü sarsar.

<!--en:c941a3ce-->
- **İkinin kuvveti / 64'ün katı kovalama:** $100$ ve $75$ uzunluklarını maskelenmiş belirteçlerle $128$ kovasına dolgulamak **yalnızca 1 çekirdek** derler ve önbelleğe alır.

<!--en:17435d92-->
- **Dönem sonu artık yığınları:** Durağan şekiller için derlerken veya CUDA çizgelerini yeniden oynatırken her zaman `drop_last=True` verin (ya da son yığını dolgulayın).

<!--en:8e7c1fad-->
::: {.slide title="Operatör Kaynaştırma Yonga Dışı DRAM Gidiş Dönüşlerini Kaldırır"}

<!--en:abb92aa8-->
[Operatör Kaynaştırma]{.kicker}

<!--en:df199337-->
- **Yazmaçta yerleşik ara değerler:** Kaynaştırılmış bir çekirdek her $x_i$ elemanını DRAM'den bir kez yükler, `gelu_ish` zincirinin $8$ işleminin tamamını yonga üstü yazmaçlarda hesaplar ve son çıktıyı DRAM'e bir kez yazar:
  $$\textrm{Traffic Reduction} \;=\; \frac{\textrm{bytes moved (eager)}}{\textrm{bytes moved (fused)}} \;=\; \frac{(10\textrm{ reads} + 8\textrm{ writes})\, n b}{(1\textrm{ read} + 1\textrm{ write})\, n b} \;=\; 9\times$$

<!--en:ecfacf5c-->
::: {.slide title="Kaynaştırılmış gelu_ish Bayt Öngörüsüne Uygun Olarak 9× Hızlı Çalışır"}

<!--en:6b0b22da-->
[Kaynaştırma Ölçümü]{.kicker}

<!--en:7ec80de5-->
Kaynaştırma sonrasında bile `gelu_ish`, `float32` biçiminde $8\text{ B}$ başına yalnızca $\sim 12\text{ FLOPs}$ gerçekleştirir ($I \approx 1.5 \ll 82\text{ FLOP/byte}$); dolayısıyla hem anında hem de derlenmiş sürüm bant genişliği sınırlı kalır:

<!--en:9a5eef42-->
Derleyici kaynaştırması kayan nokta toplamalarının sırasını değiştirebildiğinden önce mutlaka `allclose` doğrulaması yapın. Her iki sürüm de $0.6\text{--}0.9\text{ TB/s}$ hızında akış yapar ve derlenmiş çekirdek $9\times$ bayt sayısı oranımızla uyumlu biçimde **$8\text{--}11\times$ daha hızlı** çalışır.

<!--en:f020f291-->
::: {.slide title="1B GPT Bloğu İçinde Aktivasyon Kaynaştırmanın Etkisi"}

<!--en:0f41375a-->
[Transformer FFN Kaynaştırması]{.kicker}

<!--en:fb020f12-->
- **$M$ belirteç sayısından bağımsız:** $M = 8{,}192$ belirteç üzerinde ($d = 2048$, gizli genişlik $4d = 8192$) iki `bf16` FFN GEMM işlemi $165\text{ TFLOP/s}$ hızda $\sim 3.3\text{ ms}$ sürer.

<!--en:fbf2ba05-->
- **Anında ve kaynaştırılmış aktivasyon:** Kaynaştırılmamış 8 işlemli `gelu_ish` $2.25\text{ GiB}$ taşır ($\sim 2.4\text{ ms}$, yani **GEMM süresinin $72\%$ kadarı**); kaynaştırma trafiği $9\times$ azaltarak $256\text{ MiB}$ düzeyine ($\sim 0.27\text{ ms}$, GEMM süresinin $< 8\%$ kadarı) indirir.

<!--en:b0aecc63-->
::: {.slide title="Derleyicilerin Kaynaştırdıkları ve Elle Karolanmış Çekirdek Algoritmaları"}

<!--en:6f0bb91f-->
[Kaynaştırmanın Kapsamı]{.kicker}

<!--en:8fcb6ff5-->
- **Otomatik kaynaştırılanlar:** Eleman bazlı zincirler (aktivasyonlar, artık toplamalar, AdamW) ve SRAM yerleşik satır indirgemeleri (RMSNorm, satır softmax) 1 okuma + 1 yazmaya iner.

<!--en:74389371-->
- **Kütüphane GEMM çağrılarına devredilenler:** Yoğun matris çarpımları ($\mathbf{X}\mathbf{W}$) cuBLAS/CUTLASS karolarıyla zaten $P$ tepe hızına yakın çalışır ve isteğe bağlı olarak ek girdi/aktivasyon son eklerini kaynaştırır.

<!--en:54566e14-->
- **Özel karolu algoritma gerektirenler:** DRAM'de $T \times T$ dikkat matrisinden kaçınmak, FlashAttention yönteminin K/V karoları boyunca çevrim içi softmax yeniden ölçeklemesini gerektirir.

<!--en:9b7a3c79-->
::: {.slide title="Tam Bir 4 Katmanlı MLP Eğitim Adımının Muhasebesi"}

<!--en:50434989-->
[Tam Adım Öngörüsü]{.kicker}

<!--en:f84656f2-->
`float32` biçiminde (`tf32` Tensor Core birimleri, $P = 82.6\text{ TFLOP/s}$) $B = 512$ yığını üzerinde `gelu_ish` aktivasyonlu $1024$ genişliğindeki 4 katmanlı bir MLP için tam bir eğitim adımını (ileri geçiş, MSE kaybı, geri geçiş ve SGD güncellemesi) ele alın:

<!--en:2211e57e-->
- **Hesaplama tabanı ($0.14\text{ ms}$):** Dört ileri ve yedi geri matris çarpımı (ilk katmanın girdi gradyanına ihtiyacı yoktur) $11 \times 2 \cdot 512 \cdot 1024^2 \approx 1.18 \times 10^{10}\text{ FLOPs}$ gerçekleştirir ve $82.6\text{ TFLOP/s}$ hızda $0.14\text{ ms}$ sürer.

<!--en:7c74e082-->
- **Bant genişliği tabanı ($0.10\text{ ms}$):** $16\text{ MiB}$ parametreyi ve $2\text{ MiB}$ aktivasyonu $\sim 6$ geçiş boyunca akıtmak $\sim 96\text{ MiB}$ taşır ve $1\text{ TB/s}$ hızda $0.10\text{ ms}$ sürer (toplam cihaz işi $\sim \mathbf{0.25\text{ ms}}$).

<!--en:0aeeeb76-->
- **Anında başlatma tabanı ($> 1.0\text{ ms}$):** Anında yürütme her biri $h \ge 10\,\mu\text{s}$ süren $> 100$ küçük işlem sevk ederek anında adımı $5\text{--}10\times$ çarpanla **ek yük sınırlı** hale getirir.

<!--en:330c08a8-->
::: {.slide title="Eğitim Adımını Derleme: Çizge Kesmeleri ve Başlatmalar" only="pytorch"}

<!--en:8600c8d3-->
[Tam Adım Derlemesi]{.kicker}

<!--en:0741e018-->
4 katmanlı MLP adımımıza varsayılan `torch.compile(train_step)` uygulamak anında yürütmeye göre $2\times$ oranından az hızlanma sağlar ve $0.25\text{ ms}$ cihaz tabanından $5\text{--}10\times$ daha yavaş kalır:

<!--en:df1727e7-->
- **Varsayılan `torch.compile` burada neden ek yük sınırlı kalır:** `train_step` içinde `torch.autograd.grad` çağırmak bir çizge kesmesine (`graphs: 2`) yol açar ve Inductor'un Python sarmalayıcısı her derlenmiş çekirdeği CPU'dan teker teker başlatmayı sürdürür.

<!--en:9d21f68c-->
::: {.slide title="Eğitim Adımını Tek Bir XLA Programına Derleme" only="jax"}

<!--en:8600c8d3-2-->
[Tam Adım Derlemesi]{.kicker}

<!--en:9533b79f-->
`jax.jit(train_step)` uygulamak; ileri geçişi, `jax.value_and_grad` çağrısını ve `jax.tree.map` SGD güncellemesini tek çağrıda sevk edilen tek bir XLA çalıştırılabiliri içine yakalar:

<!--en:d0322705-->
- **$0.25\text{ ms}$ kâğıt üstü tahminimizle eşleşir:** Derlenmiş adım $\sim 0.25\text{ ms}$ içinde, yani derlenmemiş anında JAX sevkinden yaklaşık **$100\times$ daha hızlı** çalışır ve yalnızca birkaç yüz adımdan sonra başa baş noktasına ulaşır.

<!--en:7a6b5f11-->
::: {.slide title="Derleme Başabaş Adım Sayısı n*"}

<!--en:1daffbcc-->
[Derleme Süresini Amorti Etme]{.kicker}

<!--en:1e58277c-->
Çizge yakalama, optimizasyon ve çekirdek kodu üretimi ilk adımda peşin bir $t_{\textrm{compile}}$ gerçek süresi aldığından derleme ancak $n^*$ adımdan sonra kazanca geçer:

<!--en:38972ab9-->
- **Çözümlü örnek:** Derleme $t_{\textrm{compile}} = 30\text{ s}$ sürer ve $t_{\textrm{eager}} - t_{\textrm{compiled}} = 10\text{ ms/step}$ tasarruf sağlarsa çalıştırma $n^* = 3{,}000\text{ steps}$ noktasında başa başa gelir; bu değer $100{,}000$ adımlık bir eğitim çalıştırmasının yanında küçücüktür, ancak $200$ adımlık hızlı bir değerlendirme için net kayıptır.

<!--en:8f28f083-->
- **Kalıcı derleme önbellekleri:** Derleyiciler derlenmiş ikili dosyaları diskte önbelleğe alarak sonraki süreç çalıştırmalarında $t_{\textrm{compile}}$ süresini onlarca saniyeden saniyenin kesrine indirebilir.

<!--en:38d8e85d-->
::: {.slide title="Kaynaştırma Yetmediğinde: İnce Katman Başlatma Ek Yükü"}

<!--en:f9da750b-->
[Ek Yük Rejimi]{.kicker}

<!--en:1bd5f11e-->
Operatör kaynaştırma ardışık matris çarpımlarını birleştiremez. $B = 64$ yığını üzerinde $256 \times 256$ doğrusal katmanlar ve $\tanh$ aktivasyonlarından oluşan 60 katmanlı bir ağı düşünün (ileri çağrı başına $120$ işlem):

<!--en:2a0089e8-->
- **Katman başına cihaz işi ($\sim 4\text{--}5\,\mu\text{s}$):** Her katman $2 \cdot 64 \cdot 256^2 = 8.4 \times 10^6\text{ FLOPs}$ gerçekleştirir ve $384\text{ KiB}$ taşır (çatı çizgisinde $< 0.5\,\mu\text{s}$, ancak katman başına $2\text{--}3$ çekirdekle donanım çekirdek başlatma tabanının üzerinde çekirdek başına $\sim 1\text{--}3\,\mu\text{s}$).

<!--en:2482d0b0-->
- **Ana bilgisayar başlatma maliyeti ($120\,h$):** $120\text{--}180$ çekirdeğini Python'dan teker teker başlatmak $\sim 0.3\text{ ms}$ GPU işine karşılık $\gtrsim 2\text{ ms}$ ana bilgisayar süresi tutar ve GPU'yu sürenin $\sim 85\%$ kadarında boşta bırakır.

<!--en:3a052097-->
::: {.slide title="CUDA Çizgeleri: Bir Kez Kaydet, Tek Başlatmada Oynat"}

<!--en:5f680546-->
[Çekirdek Yeniden Oynatma]{.kicker}

<!--en:e0b06ad8-->
- **Yakalama aşaması:** Ayrılmış bir akış üzerindeki ısınma çalıştırması her çekirdek tanımlayıcısını, ızgara şeklini ve tam GPU bellek işaretçisini durağan bir çizgeye kaydeder.

<!--en:857648b6-->
- **Yeniden oynatma aşaması (`cudaGraphLaunch`):** Tek bir CPU çağrısı 60'tan fazla çekirdekli tüm çizgeyi GPU donanım zamanlayıcısına teslim ederek çekirdek başına $h$ Python/sürücü ek yükünü ortadan kaldırır.

<!--en:fc774bb0-->
- **Durağan sözleşme:** Şekiller ve tampon adresleri kayda gömülür; çizge içinde dinamik şekillere veya ana bilgisayar eşzamanlama engellerine (`item()`, `print`) izin verilmez.

<!--en:c400a1d0-->
::: {.slide title="CUDA Çizgesi Yeniden Oynatma 60 Katmanlı Diziyi 7× Hızlandırır" only="pytorch"}

<!--en:cdf86c15-->
[Yeniden Oynatma Ölçümü]{.kicker}

<!--en:5ddde116-->
60 katmanlı dizimiz üzerinde `eager`, varsayılan `torch.compile` (`fused`) ve `torch.compile(..., mode='reduce-overhead')` (`replayed`) seçeneklerini karşılaştırmak kaynaştırmayı başlatma yeniden oynatmadan ayırır:

<!--en:432b7d5a-->
Varsayılan `torch.compile`, Python her katmanın cuBLAS ve Triton çekirdeklerini teker teker başlatmayı sürdürdüğü için GPU'yu çağrının yalnızca $\sim 15\%$ kadarında meşgul tutar; `mode='reduce-overhead'` tüm çekirdekleri tek başlatmada yeniden oynatarak çağrı süresini **$7\times$** azaltır ve $\sim 0.3\text{ ms}$ cihaz meşgul süresine indirir.

<!--en:770dd06d-->
::: {.slide title="XLA Komut Tamponları 60 Katmanlı Diziyi 30× Hızlandırır" only="jax"}

<!--en:cdf86c15-2-->
[Yeniden Oynatma Ölçümü]{.kicker}

<!--en:df320349-->
JAX'te `jax.jit`, her $\tanh$ işlemini doğrudan izleyen matris çarpımı çekirdeğine kaynaştırır ve derlenmiş diziyi bir XLA komut tamponu (CUDA çizgesi) aracılığıyla yeniden oynatır:

<!--en:48aed660-->
Tek bir Python çağrısı 60 katmanın tamamını $0.25\text{ ms}$ içinde sevk eder (işlem başına $\sim 2\,\mu\text{s}$, çağrının $95\%$ kadarında GPU'yu meşgul tutar); bu da katman başına anında sevkinden yaklaşık **$30\times$ daha hızlıdır**.

<!--en:ab0b7e60-->
::: {.slide title="MLP Eğitim Adımını 1 Milisaniyenin Altında Yeniden Oynatma" only="pytorch"}

<!--en:8d056c00-->
[Adım Yeniden Oynatma]{.kicker}

<!--en:a4acdd5a-->
4 katmanlı MLP eğitim adımımıza `mode='reduce-overhead'` uygulamak ileri/geri ve güncelleme çizgeleri için CUDA çizgeleri kaydederek adım süresini bir milisaniyenin altına indirir:

<!--en:3bf48f5a-->
- **Kalan boşluk:** GPU öngördüğümüz $0.25\text{ ms}$ boyunca meşgul kalırken kalan $\sim 0.5\text{ ms}$, yeniden oynatılan iki çizge arasındaki `autograd.grad` çizge kesmesinde Python içinde harcanır.

<!--en:467c6b09-->
::: {.slide title="Ne Zaman Derlememeli: Pratik Başarısızlık Kipleri"}

<!--en:aa8e1c30-->
[Pratik Tuzaklar]{.kicker}

<!--en:b933f104-->
Bir modeli veya eğitim adımını derlemeden önce dört pratik başarısızlık kipini kontrol edin:

<!--en:572685f2-->
- **Kısa çalıştırmalar ($N_{\textrm{steps}} < n^*$):** Bir betik yalnızca birkaç düzine değerlendirme yığını çalıştırıyorsa $t_{\textrm{compile}}$ derleme süresi tasarruf edilen toplam yürütme süresini aşar.

<!--en:d63c5674-->
- **Adım başına düzensiz şekiller:** Derlenmiş bir fonksiyonu her adımda $1$ belirteç büyüyen bir dizi üzerinde çağırmak, sabit kovalara dolgulanmadığı sürece sürekli yeniden derlemeyi tetikler.

<!--en:f94069f3-->
- **Çizge içi ana bilgisayar okumaları ve günlükleme:** Derlenmiş adım içinde `print(loss)` veya `if loss.item() < 0.1:` çağırmak çizge kesmelerini ya da izleme hatalarını zorlar; günlüklemeyi derlenmiş adım fonksiyonunun dışında tutun.

<!--en:1f035f14-->
- **Satır satır hata ayıklama:** Kaynaştırılmış çekirdeklerin içindeki yığıt izleri ve kesme noktaları Python satırlarına bire bir eşlenmez; sayısal doğruluğu her zaman önce anında kipte ayıklayın.

<!--en:3add741d-->
::: {.slide title="Kavram Kontrolü: Kaynaştırma Hızlanması, Yeniden Oynatma ve Dolgu"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:39d9d799-->
Üç derleyici tasarımı senaryosuyla anlayışınızı sınayın:

<!--en:f0114d27-->
1. $R \times d$ boyutlu bir `float32` matrisi üzerindeki satır bazlı softmax anında kipte $5$ çekirdek olarak çalışıyor: `m = max(x)` (1 okuma), `y = x - m` (1 okuma, 1 yazma), `e = exp(y)` (1 okuma, 1 yazma), `s = sum(e)` (1 okuma), `p = e / s` (1 okuma, 1 yazma). Her satırın yonga üstü SRAM'e sığdığını varsayarsak softmax işlemini 1 çekirdekte kaynaştırmanın bellek trafiği hızlanması nedir?

<!--en:75bb7db9-->
2. Bir adım her biri $h = 8\,\mu\text{s}$ ana bilgisayar sevk süresi alan $400$ küçük çekirdek başlatırken toplam GPU çekirdek yürütme süresi $1.5\text{ ms}$ tutuyor. Hangi rejim sınırlayıcıdır ve CUDA çizgesi yeniden oynatmadan elde edilebilecek en büyük hızlanma nedir?

<!--en:975ef343-->
3. Tek bir adım bir adet $8192 \times 8192$ `bfloat16` matris çarpımından oluşuyor. Bunu derlemek işlemi ne kadar hızlandırır?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:e0349d1b-->
1. **$\mathbf{4\times}$ hızlanma:** 5 anında çekirdek ($O(R)$ satır skalerleri ihmal edildiğinde) $5\text{ reads} + 3\text{ writes} = 8 Rd$ aktarım yapar; tek bir kaynaştırılmış SRAM indirgemesi ise $1\text{ read} + 1\text{ write} = 2 Rd$ aktarım yapar ($8/2 = 4\times$).

<!--en:51d80e70-->
2. **Ek yük sınırlı:** Ana bilgisayar sevki $400 \times 8\,\mu\text{s} = 3.2\text{ ms} > 1.5\text{ ms}$ sürer. CUDA çizgesi yeniden oynatma ana bilgisayar sevkini tek başlatmaya indirerek adım süresini $3.2\text{ ms} \to 1.5\text{ ms}$ düzeyine çeker (**$\approx 2.1\times$ hızlanma**).

<!--en:659f4fa9-->
3. **$1.0\times$ (hızlanma yok):** $8192^2$ GEMM işlemi tek bir cuBLAS çekirdeği içinde zaten $165\text{ TFLOP/s}$ yakınında hesaplama sınırlıdır; kaynaştırılacak eleman bazlı aktarım ve gizlenecek başlatma boşluğu yoktur.

<!--en:f4457fb8-->
::: {.slide title="Özet: Çizge Yakalama, Operatör Kaynaştırma ve Yeniden Oynatma" only="pytorch"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:563b900a-->
| Derleyici mekanizması | Hedef rejim | Nasıl çalışır | Somut bölüm kıyaslaması |

<!--en:8263733d-->
| **Sembolik izleme** | Ön koşul | Şekil/veri tipi yer tutucuları üzerinde Python'u bir kez çalıştırır (`TorchDynamo`) | Durağan döngüleri yakalar; değer dallanmaları `torch.where` veya `torch.cond` gerektirir |

<!--en:59a0788b-->
| **Şekil özelleştirme** | Ön koşul | Karo boyutlarını girdi şekillerine özelleştirir (`SymInt` koruyucuları) | Yeniden derlemeden kaçınmak için düzensiz diziler dolgulanmalı/kovalanmalıdır |

<!--en:7daea1cf-->
| **Operatör kaynaştırma** | **Bant genişliği sınırlı** | Eleman bazlı zincirleri ve SRAM satır indirgemelerini 1 DRAM okuma + 1 yazmada birleştirir | 8 işlemli `gelu_ish` trafiği $18 \to 2$ diziye iner (**$9\times$ hızlanma**) |

<!--en:dc4b89d7-->
| **CUDA çizgesi oynatma** | **Ek yük sınırlı** | Çekirdek başlatma tanımlayıcılarını ve işaretçileri kaydeder; 1 ana bilgisayar çağrısında oynatır | 256 genişliğinde 60 katmanlı dizi **$7\times$** hızlanır |

<!--en:b65fbe32-->
| **Başa baş adımı $n^*$** | Maliyet kontrolü | $n^* = t_{\textrm{compile}} / (t_{\textrm{eager}} - t_{\textrm{compiled}})$ | Birkaç saniyelik derleme maliyetini $> 10^3$ eğitim adımına amorti eder |

<!--en:6cd48167-->
::: {.slide title="Özet: Çizge Yakalama, Operatör Kaynaştırma ve Yeniden Oynatma" only="jax"}

<!--en:c5a222f8-2-->
[Temel Çıkarımlar]{.kicker}

<!--en:563b900a-2-->
| Derleyici mekanizması | Hedef rejim | Nasıl çalışır | Somut bölüm kıyaslaması |

<!--en:b929d424-->
| **Sembolik izleme** | Ön koşul | Şekil/veri tipi yer tutucuları üzerinde Python'u bir kez çalıştırır (`jaxpr`) | Durağan döngüleri yakalar; değer dallanmaları `lax.select` veya `lax.cond` gerektirir |

<!--en:1d31f496-->
| **Şekil özelleştirme** | Ön koşul | Karo boyutlarını girdi şekillerine özelleştirir (durağan şekil önbelleği) | Yeniden derlemeden kaçınmak için düzensiz diziler dolgulanmalı/kovalanmalıdır |

<!--en:7daea1cf-2-->
| **Operatör kaynaştırma** | **Bant genişliği sınırlı** | Eleman bazlı zincirleri ve SRAM satır indirgemelerini 1 DRAM okuma + 1 yazmada birleştirir | 8 işlemli `gelu_ish` trafiği $18 \to 2$ diziye iner (**$9\times$ hızlanma**) |

<!--en:d373e0ed-->
| **CUDA çizgesi oynatma** | **Ek yük sınırlı** | Çekirdek başlatma tanımlayıcılarını ve işaretçileri kaydeder; 1 ana bilgisayar çağrısında oynatır | 256 genişliğinde 60 katmanlı dizi **$30\times$** hızlanır |

<!--en:b65fbe32-2-->
| **Başa baş adımı $n^*$** | Maliyet kontrolü | $n^* = t_{\textrm{compile}} / (t_{\textrm{eager}} - t_{\textrm{compiled}})$ | Birkaç saniyelik derleme maliyetini $> 10^3$ eğitim adımına amorti eder |
