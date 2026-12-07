<!--en:a74121a0-->
# GPU'lar, Aygıtlar ve Bellek

<!--en:916eade1-->
:numref:`sec_oo-design` başlığından bu yana `Trainer` sınıfımız bir `num_gpus` argümanını kabul edip kibarca görmezden geliyordu. Önceki bölümlerin küçücük modellerinde CPU eğitimi saniyeler içinde tamamlandığı için bunun pek önemi yoktu. Ancak modeller büyüdüğünde aygıt yerleşimi saniyelerle saatler arasındaki farkı belirler: modern bir masaüstü GPU'su iki adet $4096 \times 4096$ matrisi 2 milisaniyenin altında çarparken bir CPU saniyenin onda birine veya daha fazlasına ihtiyaç duyar (:numref:`subsec_async_dispatch` içinde kıyasladığımız üzere). Bu ham hız sıkı bir donanım kısıtıyla birlikte gelir: GPU'nun kendine ait ayrılmış bir belleği vardır (örneğin bir masaüstü kartında 24 GB) ve üzerinde işlem yaptığı her tensör bu bellekte yer almalıdır.

<!--en:50553a47-->
Hedef model belleğe sığacak mıdır? Süregelen 8 milyar parametreli modelimiz bf16 biçiminde ağırlıkları için 16 GB gerektirir ve çıkarım için kolayca sığar. Ne var ki aynı modeli fp32 biçiminde Adam ile eğitmek, daha tek bir aktivasyon saklamadan önce 128 GB durağan durum gerektirir (:numref:`sec_parameters`); bu da tek bir 24 GB veya 80 GB kartın kapasitesinin çok üzerindedir. Bir modelin aygıta sığıp sığmayacağı ve GPU'nun hesaplamayla meşgul mü kalacağı yoksa veri bekleyerek boşta mı duracağı, her tensörün nerede yaşadığına ve kaç bayt tükettiğine bağlıdır.

<!--en:c5e4f454-->
Bu bölümde üç temel soruyu yanıtlıyoruz: tensörler ve modeller CPU'lar ile GPU'lar üzerine nasıl yerleştirilir ve aralarında nasıl kopyalanır; eşzamansız GPU yürütmesi nasıl çalışır (ve GPU çekirdekleri nasıl doğru kıyaslanır); ayrıca *aktivasyon kontrol noktalamasının* ek hesaplama karşılığında nasıl çarpıcı bellek tasarrufu sağladığı dahil olmak üzere eğitim sırasında GPU belleğini gerçekte nelerin doldurduğu nasıl belirlenir. Ardından tüm bunları kitabın geri kalanında kullanılan aygıt duyarlı `Trainer` sınıfına bağlıyoruz. :numref:`sec_parameters` ve :numref:`sec_numerics` parametre ve sayı başına bayt hesabını yapmıştı; burada ise çoklu GPU eğitimini :numref:`chap_performance` kapsamına bırakarak bu baytları gerçek donanım üzerine yerleştiriyoruz. Hiç GPU bulunmadığında her kod hücresi sorunsuzca CPU'ya geri düşerek zamanlama ölçümleri GPU gerektirse bile doğruluğu onaylar.

<!--en:55d9abc9-->
## Aygıtlar ve Yerleşim

<!--en:d81f641b-->
### Aygıt Nesneleri

<!--en:b6c53d98-->
Her tensör belirli bir *aygıt* üzerinde yaşar: ya ana bilgisayar RAM'iyle eşleşmiş CPU üzerinde ya da kendi yerleşik belleğiyle eşleşmiş tekil bir GPU üzerinde. Bir uçbirimde `nvidia-smi` çalıştırmak makinenizdeki her NVIDIA GPU'yu, toplam ve dolu belleğini ve etkin süreçleri listeler. Her çerçeve aygıtları biraz farklı adlandırsa da dördü de tek bir temel ilkeyi izler: bir işlem tek bir aygıt üzerinde yürütülür; bu nedenle tüm işlenenleri o aygıt üzerinde bulunmalıdır.

<!--en:fd176641-->
`npx.cpu()` ve `npx.gpu(i)` sırasıyla CPU'yu ve $i$ numaralı GPU'yu gösterir (MXNet 2.0 öncesinde `ctx` olarak adlandırılıyordu).

<!--en:50ad4bdc-->
`torch.device('cpu')` ve `torch.device(f'cuda:{i}')` sırasıyla CPU'yu ve $i$ numaralı GPU'yu gösterir.

<!--en:7dd4df34-->
`tf.device('/CPU:0')` ve `tf.device(f'/GPU:{i}')` aygıt yerleşim kapsamları oluşturur.

<!--en:3b6b0920-->
`jax.devices('cpu')[0]` ve `jax.devices('gpu')[i]` donanım aygıt tutamaçlarını döndürür.

<!--en:908bf274-->
Aygıt sorgulamayı kitabın geri kalanının içe aktardığı üç küçük yardımcı fonksiyonda sarmalıyoruz: biri CPU için, biri $i$ numaralı GPU için, biri de kullanılabilir GPU sayısını saymak için.

<!--en:9e7663db-->
Bir aygıt nesnesi oluşturmak her zaman başarılı olur; donanımın gerçekten var olup olmadığı yalnızca üzerine bir tensör yerleştirildiğinde kontrol edilir.

<!--en:ff4f3abe-->
TensorFlow varsayılan olarak *esnek yerleşim* kullanır ve istenen GPU kapsamı mevcut değilse sessizce CPU'ya geri düşer.

<!--en:88afa312-->
`jax.devices('gpu')` canlı donanımı anında sorgular ve hiçbir GPU bulunmadığında hata verir.

<!--en:359a59a9-->
`num_gpus` üzerine inşa ederek mevcut olduğunda bir GPU seçen, aksi halde CPU'ya geri düşen iki geri dönüş yardımcısı tanımlıyoruz; böylece özdeş not defteri kodu hem dizüstü bilgisayarlarda hem de GPU sunucularında hiç değiştirilmeden çalışır.

<!--en:a3d4d8c0-->
Apple Silicon GPU'lar (`mps`) ve Google TPU'lar gibi diğer hızlandırıcılar kendi aygıt tanımlayıcılarını kullanır, ancak aşağıdaki yerleşim ilkeleri onların tümü için de aynı şekilde geçerlidir. Bu kitap boyunca CPU'lara ve CUDA GPU'lara odaklanıyoruz.

<!--en:0502bb7b-->
### Aygıtlar Üzerindeki Diziler

<!--en:7783326f-->
Her tensör kendi konumunu `device` özniteliği aracılığıyla dışa açar:

<!--en:c5512ceb-->
MXNet tensörleri `device=` geçirilmedikçe varsayılan olarak CPU üzerinde oluşturulur.

<!--en:011cba51-->
PyTorch tensörleri `device=` geçirilmedikçe varsayılan olarak CPU üzerinde oluşturulur.

<!--en:0197a876-->
TensorFlow tensörleri mevcut olduğunda varsayılan olarak ilk GPU üzerinde oluşturulur (veya `with tf.device(...):` ile açıkça yerleştirilebilir).

<!--en:cfd40027-->
JAX dizileri mevcut olduğunda varsayılan olarak ilk GPU üzerinde oluşturulur (veya `jax.device_put` ile açıkça yerleştirilebilir).

<!--en:2b5ccf37-->
Doğrudan hedef aygıt üzerinde bellek ayırmak CPU'dan GPU'ya fazladan bir kopyalamayı önler. Aşağıda `X` tensörünü ilk GPU'ya ve `Y` tensörünü ikinci GPU'ya yerleştirip (ikiden az GPU bulunduğunda CPU'ya geri düşerek) bunları toplamayı deniyoruz:

<!--en:d9fba4f3-->
Farklı aygıtlardaki tensörleri toplamak anında hata vererek yanlışlıkla aygıtlar arası veri aktarımı yapılmasını önler.

<!--en:fb299e23-->
Açık bir aygıt kapsamının dışında TensorFlow (`tf.config.experimental.set_device_policy('explicit')` etkinleştirilmedikçe) uyumsuz işlenenleri sessizce varsayılan aygıta kopyalar.

<!--en:64b4456c-->
### Aygıtlar Arasında Kopyalama

<!--en:0e64e58e-->
Tensörleri aygıtlar arasında taşımak onlar üzerinde hesaplama yapmaktan çok daha yavaştır (:numref:`subsec_async_dispatch` bu farkı ölçer); bu yüzden uyumsuz işlenenleri sessizce kopyalamak ciddi performans hatalarını gizlerdi. Bunun yerine toplamadan önce `X` tensörünü açıkça `Y` tensörünün aygıtına kopyalarız (:numref:`fig_copyto`).

<!--en:10c2249b-->
![X tensörü GPU 0 üzerinde, Y ise GPU 1 üzerinde yaşar. X tensörünün GPU 1 üzerindeki kesikli çizgiyle gösterilen Z kopyası, Y + Z toplamının tamamen GPU 1 üzerinde çalışmasını sağlar.](../img/bg-copyto.svg)

<!--en:0d398bd5-->
Artık toplama işlemi çalışır ve her iki işlenenle birlikte ikinci GPU üzerine yerleşir. Pratik kural basittir: veriyi hesaplamanızın sınırında bir kez aktarın (bir tensörü zaten üzerinde bulunduğu aygıta taşımak esasen etkisiz bir işlemdir) ve iç döngüdeki her işlemi o tek aygıt üzerinde tutun.

<!--en:4481e7eb-->
Böyle bir taşıma için kullanılan metot, dizi zaten hedef aygıttaysa dizinin kendisini döndüren `to_device` metodudur; `copyto` ise her zaman kopyalar.

<!--en:ceaed4ec-->
### Aygıt Üzerindeki Modeller

<!--en:e9a6ff47-->
İleri geçiş girdileri model parametreleriyle birleştirdiğinden modelin tamamı kendi mini yığınlarıyla aynı aygıt üzerinde yaşamalıdır. :numref:`sec_model_construction` içindeki modül ağacı sayesinde her çerçeve tüm parametreleri tek bir çağrıyla taşır veya ilkler.

<!--en:caa51f7c-->
Girdiler ve parametreler aynı aygıtta bir arada bulunduğunda ileri geçiş orada çalışır ve çıktısını da aynı aygıt üzerinde döndürür.

<!--en:2d2aba5b-->
İki yerleşim kuralını aklınızda tutun: optimize edici momentleri aynı aygıtta ayrılsın diye optimize ediciyi kurmadan *önce* modeli hedef aygıtına taşıyın veya orada ilkleyin ve `forward` içinde oluşturulan tüm yeni tensörleri varsayılan CPU yerine `X.device` üzerinde ayırın.

<!--en:e4d81c1f-->
## Eşzamansız Yürütme

<!--en:30ce4cc6-->
### Yürütme Kuyruğu

<!--en:222b5f47-->
Bir GPU işlemleri Python onları çağırdığı anda eşzamanlı olarak yürütmez. Bunun yerine Python her çekirdek başlatma komutunu aygıtın komut kuyruğuna ekler ve anında geri döner; böylece GPU kuyruğundaki işleri sırayla eritirken CPU bir sonraki işi hazırlayabilir. Bu boru hattı yapısı Python ek yükünü gizler ancak kritik bir zamanlama tuzağını beraberinde getirir: bir Python döngüsünün ne kadar sürdüğünü ölçmek *yürütmeyi* değil *kuyruğa eklemeyi* ölçer. Aşağıda 32 adet $4096 \times 4096$ matris çarpımını kuyruğa ekliyor ve duvar saatini iki kez kontrol ediyoruz: Python kuyruğa eklemeyi bitirir bitirmez ve aygıt hesaplamayı bitirdiğinde.

<!--en:01664299-->
MXNet hem CPU hem de GPU üzerinde eşzamansız görev gönderir; `npx.waitall()` hesaplama tamamlanana dek bekletir.

<!--en:91d24936-->
JAX hem CPU hem de GPU üzerinde eşzamansız görev gönderir; `B.block_until_ready()` hesaplama tamamlanana dek bekletir.

<!--en:16430a33-->
CPU işlemleri eşzamanlı çalışırken GPU çekirdekleri eşzamansız çalışır; `torch.cuda.synchronize()` kuyruktaki tüm GPU işlerinin bitmesini bekler.

<!--en:cf43f427-->
CPU işlemleri eşzamanlı çalışırken GPU çekirdekleri eşzamansız çalışır; `tf.test.experimental.sync_devices()` kuyruktaki tüm GPU işlerinin bitmesini bekler.

<!--en:2525d7ad-->
Python 32 matris çarpımının tamamını gerçek hesaplama süresinin küçücük bir kesri içinde kuyruğa eklemeyi bitirir. Peki CPU gerçekte ne zaman bloke olup bekler? Yalnızca Python ana bilgisayarda somut bir değere ihtiyaç duyduğunda: bir tensörü yazdırırken, bir skaleri Python kayan noktalı sayısına dönüştürürken, NumPy dizisine çevirirken veya bir `if` deyiminde tensör değerine göre dallanırken. Bu tür her *eşzamanlama noktası*, GPU kuyruğunu o değere kadar boşaltana dek Python'u duraklatır ve ardından Python yetişmeye çalışırken GPU'yu boşta bırakır (:numref:`fig_bg_async_queue`). Her mini yığından sonra kaybı bir Python sayısı olarak kaydetmek her adıma bir eşzamanlama kabarcığı sokar; `Trainer` sınıfımızın kayıpları bir `d2l.Averager` içinde aygıt üzerinde tutmasının ve bunları dönem başına yalnızca bir kez Python kayan noktalı sayılarına dönüştürmesinin nedeni budur (:numref:`sec_oo-design`).

<!--en:87df6748-->
![Python op1 ile op4 arasındaki işlemleri kuyruğa ekler ve GPU bunları sırayla çalıştırırken yoluna devam eder. Kaybı bir Python sayısı olarak okumak bir eşzamanlama noktasıdır: GPU kuyruğunu boşaltana kadar CPU bekler; ardından Python yeniden çalışmaya başlar ve yeni iş gelene kadar GPU boşta kalır.](../img/bg-async-queue.svg)

<!--en:2dbb6705-->
Eşzamansız görev gönderimi güvenilir GPU kıyaslamaları için dört kuralı da zorunlu kılar: (1) tek seferlik bellek ayırma, kütüphane kurulumu ve JIT derlemesini dışarıda bırakmak için önce ısınma çağrıları çalıştırın; (2) sayacı başlatmadan hemen *önce* ve durdurmadan hemen *önce* aygıtı eşzamanlayın; (3) birden fazla tekrar üzerinden ortalama alın; (4) milisaniye altı çözünürlük için `time.perf_counter` kullanın. (Yukarıdaki gösterim hücresi ısınma ve eşzamanlama yaptı ancak 32 çarpımın toplamını raporladı; aşağıdaki `Benchmark` yardımcımız bu bölüm ve sonraki bölümler için dört kuralın tamamını otomatikleştirir.)

<!--en:cd2324f3-->
JAX tüm aygıtı değil belirli dizileri beklediğinden süresi ölçülen fonksiyon hesapladığı değeri döndürmelidir; `Benchmark` son çağrının döndürdüğü değeri bekler.

<!--en:0d29e549-->
Daha önce dile getirdiğimiz iki sav üzerinde `Benchmark` yardımcısını hemen çalıştırıyoruz: büyük matris çarpımlarında GPU'nun CPU'dan ne kadar hızlı olduğu ve ana bilgisayardan aygıta aktarımların hesaplamaya kıyasla ne kadar pahalı olduğu. Aşağıda tek bir $4096 \times 4096$ matrisi CPU RAM'inden GPU'ya kopyalamanın yanı sıra $4096 \times 4096$ boyutlu bir çarpımı CPU üzerinde (fp32) ve GPU üzerinde tf32 (:numref:`sec_numerics`) ile 16 bit hassasiyette ölçüyoruz.

<!--en:193954e5-->
MXNet fp32 matris çarpımları için varsayılan olarak tf32 kullanır. Matris çarpımı bf16 kabul etmediğinden buradaki 16 bitlik çarpım aynı Tensor Core birimlerinde aynı hızla çalışan fp16 biçimindedir.

<!--en:c1a51f33-->
TensorFlow fp32 matris çarpımları için varsayılan olarak tf32 kullanır.

<!--en:3e6cfe6c-->
JAX'in varsayılan matris çarpımı hassasiyeti bu GPU üzerinde tf32 seçer.

<!--en:ef8714f0-->
Modern bir GPU üzerinde $4096 \times 4096$ çarpımı 2 ms altında tamamlanırken CPU yaklaşık 100 ms ile 2 s arasında süreye ihtiyaç duyar (CPU çekirdek sayısına bağlı olarak yaklaşık $100\times$ ile $1000\times$ arası hızlanma). 16 bit hassasiyete inmek GPU süresini yaklaşık yarı yarıya daha keserek :numref:`sec_numerics` içinde sözü verilen Tensor Core hızlanmasını sunar.

<!--en:0155e3f0-->
Son satıra özellikle dikkat edin: matrisi CPU belleğinden GPU'ya yalnızca *kopyalamak*, çarpım işlemi kopyalanan eleman başına 4096 çarpma–toplama yürüttüğü halde matris ulaştıktan sonra onu çarpmaktan üç ila altı kat *daha uzun* sürer. Standart ana bilgisayar kopyaları, GPU'nun DMA motoru doğrudan çekebilsin diye veriyi önce *sabitlenmiş* (sayfa kilitli) ana bilgisayar belleği üzerinden geçirir; yığınları önceden sabitlemek bu ek kopyayı ortadan kaldırır ve aktarımların hesaplamayla örtüşmesine olanak tanır (:numref:`sec_hardware`).

<!--en:4a829697-->
## GPU Belleği

<!--en:d885ec77-->
### Belleğin Üç Görünümü

<!--en:dcae694e-->
Bir eğitim betiğinin ne kadar GPU belleği kullandığını sorduğunuzda yığının hangi katmanını sorguladığınıza bağlı olarak üç farklı sayı alabilirsiniz. Doğrudan CUDA sürücüsünden bellek istemek yavaştır; bu yüzden çerçeveler sürücüden büyük bloklar alan ve bunları tensörlere alt tahsis eden, serbest kalan blokları hemen iade etmek yerine yeniden kullanmak üzere elinde tutan dahili bir *önbellekli ayırıcı* çalıştırır. Bu yapı iç içe geçmiş üç bellek görünümü yaratır (:numref:`fig_bg_allocator`): canlı tensörlerin o an kapladığı baytlar, çerçeve ayırıcısının ayırdığı daha geniş havuz ve CUDA sürücüsünün sürece tahsis ettiği toplam bellek (`nvidia-smi` çıktısında gösterilen sayı).

<!--en:4a027632-->
![Üç bellek görünümü iç içe geçer: nvidia-smi çıktısının bildirdiği, sürücünün sürece yaptığı tahsis; ayırıcının ayrılmış bloklarını kapsar; bu bloklar da canlı dizileri kapsar.](../img/bg-allocator.svg)

<!--en:440bcbe9-->
`npx.gpu_memory_info(0)`, `gpu().empty_cache()` sonrasında CUDA sürücüsünden aygıt genelindeki boş/toplam baytları sorgular.

<!--en:bf510a4a-->
`torch.cuda.memory_allocated()` canlı tensör baytlarını raporlarken `torch.cuda.memory_reserved()` önbellekli ayırıcının havuzunu raporlar.

<!--en:57f94f2d-->
`tf.config.experimental.get_memory_info('GPU:0')`, TensorFlow GPU ayırıcısı içindeki
`'current'` ve
`'peak'` canlı bayt değerlerini raporlar.

<!--en:ae4b5222-->
`gpu().memory_stats()`, JAX'in önceden ayrılmış GPU havuzu içindeki
`'bytes_in_use'` ve
`'peak_bytes_in_use'` değerlerini raporlar.

<!--en:4f2a0a91-->
Bu sayaçların nasıl tepki verdiğini izlemek için 1 GiB boyutunda bir float32 tensörü ayırıp hemen siliyoruz:

<!--en:27321a35-->
MXNet yalnızca sürücü düzeyindeki kullanımı raporlar; bu değer `empty_cache()` bloğu sürücüye iade ettiğinde düşer.

<!--en:de4e0091-->
`big` tensörünü silmek 1 GiB canlı tensörü serbest bırakır, ancak çerçevenin önbellekli ayırıcısı serbest kalan 1 GiB bloğu ayrılmış havuzunda tuttuğu için `nvidia-smi` yerinden kıpırdamaz. (Her adımda yavaş sürücü tahsisleri ekleyeceğinden bir eğitim döngüsünün içinde blokları hiçbir zaman zorla CUDA sürücüsüne iade etmeyin.) En dıştaki sürücü görünümü kesin bellek yetersizliği tavanını belirler, çünkü sürücü kartın fiziksel olarak barındırdığından daha fazla RAM dağıtamaz. Kodumuzun içinde belleğin *nereye* gittiğini tanılamak için canlı bayt sayaçlarını, özellikle de bir adımın başarıyla tamamlanıp tamamlanmayacağını veya bellek yetersizliğiyle (OOM) çöküp çökmeyeceğini belirleyen çağrı sırasındaki *tepe* belleği inceleriz.

<!--en:08924997-->
`torch.cuda.reset_peak_memory_stats()` ve `torch.cuda.max_memory_allocated()` herhangi bir çağrının tam tepe canlı bellek artışını ölçer:

<!--en:a0ad8633-->
XLA derlenmiş fonksiyonlar için belleği durağan olarak planladığından `compiled.memory_analysis().temp_size_in_bytes` girdiler ve çıktılar ötesinde gereken geçici çalışma alanı ve aktivasyon baytlarını raporlar:

<!--en:d52c9932-->
MXNet'in C++ önbellekli ayırıcısı canlı tensör veya tepe bayt sayaçlarını Python'a açmaz; aygıt belleğini incelemek için `nvidia-smi` veya çerçeve düzeyindeki profil araçlarını kullanın.

<!--en:beaeb034-->
### Eğitim Sırasında Bellek

<!--en:a31fdc85-->
:numref:`sec_parameters` içinde fp32 Adam eğitimi için durağan bellek tabanını belirlemiştik: $N$ parametre için $16N$ bayt ($4N$ ağırlık, $4N$ gradyan ve $8N$ Adam momenti). Gerçek bir eğitim adımı sırasında bunlara dördüncü bir terim katılır: *aktivasyonlar*. Geriye yayılım, geri geçiş tüketene kadar ileri geçişin ara çıktılarını saklamak zorundadır ve durağan $16N$ teriminin aksine aktivasyon belleği mini yığın boyutuyla ve katman genişliğiyle doğrusal ölçeklenir. Ölçmeden önce bunu hesaplayabiliriz: mini yığın boyutu 4096 iken 1024 boyutlu girdiler alan 4096 genişlikli, üç gizli katmanlı bir MLP düşünelim ($N \approx 3.8 \times 10^7$ parametre, dolayısıyla $4N \approx 144$ MiB). Üç gizli katman çıktısının her biri 64 MiB büyüklüğünde (toplam 192 MiB) $4096 \times 4096$ boyutlu fp32 tensörleridir ve şimdiden ağırlıkların kendisinden üçte bir oranında daha büyüktür.

<!--en:95436ba6-->
MXNet adım başına canlı bayt ayırıcı sayacını Python'a açmadığından bu alt bölümde MXNet kodu yoktur; aşağıdaki analitik $16N$ artı aktivasyon bütçesi ise hiç değişmeden geçerlidir.

<!--en:6a1af672-->
Ölçümler bir eğitim adımının yaşam döngüsünü bire bir izler: önce ağırlıklar ($4N$ bayt) ile girdiler bellekte oturur; ileri geçiş saklanan aktivasyonları (~192 MiB, ağırlıkları aşar) ekler; geri geçiş gradyanları ($4N$) oluştururken bu aktivasyonları tüketip serbest bırakır; ilk optimize edici adımı ise Adam'ın iki momentini ($8N$) ayırır. :numref:`fig_bg_step-memory` 16 MiB girdi yığınını saymadan bu dört aşamayı çizer. İkinci adımdan itibaren bellek her adımın içinde yükselip alçalır: ileri geçiş ağırlıkların ve Adam momentlerinin üzerine aktivasyonları ekler, geri geçiş ise bunların yerini gradyanlarla değiştirir. Tepe bellek en fazla durağan $16N$ artı aktivasyonlar kadardır. Döngü bir sonraki ileri geçişten önce eski gradyanları serbest bıraktığında bu tepe $4N$ kadara varan ölçüde daha düşük olur. Aktivasyonlar belleği sınırın ötesine ittiğinde en hızlı kaldıraç mini yığın boyutunu küçültmektir, çünkü mimariyi değiştirmeden aktivasyon ayak izini keser. Buna karşılık bellek *adımdan adıma* sürekli tırmanıyorsa eski hesaplama çizgelerini canlı tutan bir bellek sızıntısı arayın; bunun klasik sorumlusu ham kayıp tensörlerini önce çizgeden ayırmadan bir Python listesine eklemektir.

<!--en:0e0babbf-->
`optimizer.zero_grad()` varsayılan olarak gradyanları serbest bırakır (`set_to_none=True`); bu nedenle onu ileri geçişten önce çağıran bir döngü aktivasyonlar saklanırken $16N$ değil $12N$ bayt tutar.

<!--en:f6f79d8d-->
![Mini yığın boyutu 4096 olan 4096 genişlikli MLP için ilk eğitim adımının her aşamasından sonra kullanılan bellek. Girdi yığını hesaba katılmaz. İleri geçiş saklanan üç aktivasyonu ağırlıklara ($4N$) ekler. Geri geçiş aktivasyonları serbest bırakır ve gradyanları ($4N$) bırakır. Optimize edici adımı Adam'ın iki momentini ($8N$) ekler.](../img/bg-step-memory.svg)

<!--en:d3e5e3e9-->
### Aktivasyon Kontrol Noktalaması

<!--en:7e8d23b1-->
Aktivasyon belleği için ikinci bir mimari kaldıraç daha vardır. Standart geriye yayılım her katmanın ara çıktısını yalnızca geri taramada bir kez okumak üzere saklar. *Aktivasyon kontrol noktalaması* (*gradyan kontrol noktalaması* veya *yeniden oluşturma* olarak da adlandırılır, :cite:`Chen.Xu.Zhang.ea.2016`) ileri geçiş sırasında ara aktivasyonların çoğunu atıp yalnızca seçilen dilimlerin sınırlarındaki girdileri tutar ve geri geçiş sırasında her dilimin iç aktivasyonlarını anında yeniden hesaplar. (Ortak sözcüğe karşın bellekte çalışan bu tekniğin :numref:`sec_read_write` içindeki disk kontrol noktalarıyla hiçbir ilgisi yoktur.)

<!--en:2a9e7017-->
$K$ özdeş katmanı $s$ katmanlı dilimlere bölmek yalnızca $K/s$ dilim sınırını ve etkin dilim içindeki $s$ canlı aktivasyonu ($K$ yerine yaklaşık $K/s + s$ tensör) saklar. $s = \sqrt{K}$ seçmek tepe aktivasyon belleğini $O(K)$ düzeyinden $O(\sqrt{K})$ düzeyine indirir. Bunun bedeli geriye yayılım sırasında dilim başına fazladan bir ileri geçiştir (:numref:`fig_bg_activation_checkpoint`). Doğrusal bir katmanın geri geçişi iki matris çarpımı (girdi gradyanı ve ağırlık gradyanı), ileri geçişi ise tek bir matris çarpımı hesapladığından fazladan bir ileri geçiş eklemek adım başına toplam hesaplamayı yaklaşık 3 ileri geçiş eşdeğerinden 4 eşdeğerine çıkarır: donanıma ve katman karışımına bağlı olarak yaklaşık %33 civarında kaba bir üst sınır oluşturur.

<!--en:d5da1496-->
![(a) Standart geriye yayılım her katmanın aktivasyonlarını saklar. (b) Kontrol noktalama yalnızca dilimlerin girdilerini (içi dolu daireler) saklar ve geri geçiş sırasında her dilimin içindeki aktivasyonları (içi boş daireler) yeniden hesaplar. $\sqrt{K}$ katmanlı dilimlere ayrılmış $K$ katmanda saklanan aktivasyonlar fazladan bir ileri geçiş bedeliyle $O(K)$ düzeyinden $O(\sqrt{K})$ düzeyine düşer.](../img/bg-activation-checkpoint.svg)

<!--en:019550d8-->
Aktivasyon kontrol noktalaması, artık MLP'miz (:numref:`sec_model_construction`) ve modern Transformer modelleri gibi özdeş bloklardan oluşan derin dizilimlerde parlar. Aşağıda $\mathcal{N}(0, 0.01^2)$ ağırlıklı ve sıfır ek girdili `ResidualBlock` sınıfını ve blokları isteğe bağlı kontrol noktalamayla dilimler halinde gruplayan `run_stack` yardımcısını tanımlıyoruz.

<!--en:b1c9c0f5-->
MXNet Python'da dilim bazında bir kontrol noktalama API'si sunmadığından (yalnızca melezleştirilmiş çizgeler için süreç genelinde bir `MXNET_BACKWARD_DO_MIRROR=1` bayrağı bulunur) bu alt bölümde MXNet kodu yoktur.

<!--en:b4655b18-->
`torch.utils.checkpoint.checkpoint(segment, X, use_reentrant=False)`, `segment` içindeki ara aktivasyonları atar, rastgele sayı üreteci durumunu kaydedip geri yükler (seyreltmenin tutarlı kalmasını sağlar) ve `backward()` sırasında `segment` dilimini yeniden çalıştırır.

<!--en:6fe66306-->
`tf.recompute_grad(segment)`, `GradientTape` yalnızca dilim sınırı girdisini tutsun ve geri taramada iç aktivasyonları yeniden hesaplasın diye `segment` fonksiyonunu sarar.

<!--en:5130abfd-->
`jax.checkpoint` (veya `jax.remat`), `jax.grad` yalnızca dilim sınırı girdilerini saklasın ve geriye yayılım sırasında iç aktivasyonları yeniden oluştursun diye (`nnx.split` ile elde edilen) saf bir fonksiyonu dönüştürür.

<!--en:461e5fa6-->
Önce hızlı bir tutarlılık denetimi: aktivasyonları yeniden hesaplamak matematiği asla değiştirmemelidir. Kontrol noktalı iki dilime bölünmüş sekiz bloklu bir dizilimde tüm gradyanların standart geriye yayılımla eşleştiğini doğruluyoruz.

<!--en:665d079e-->
Bu doğruluk kontrolü her yerde çalışır; bellek–hesaplama ödünleşimini ölçmek için dört bloklu dilimler halinde gruplanmış 16 blokluk daha derin bir dizilimle (genişlik 1024, yığın boyutu 8192) GPU'ya geçiyor ve `Benchmark` aracılığıyla hem *adım belleğini* (parametreler ve girdiler ötesindeki tepe bellek) hem de duvar saati süresini raporluyoruz.

<!--en:646ba6e9-->
Süresini ölçtüğümüz tüm TensorFlow kodları gibi bu adım da `tf.function` ile derlenir.

<!--en:71f477ab-->
Adım belleği, derlenmiş adımın girdilerinin ötesinde kullanmayı planladığı bellektir: çoğunluğu aktivasyonlar olan geçici diziler artı çıktısı olan gradyanlar. JAX sıfırlayamadığı ve önceki hücreler onu zaten yükselttiği için `peak_bytes_in_use` bu iş için uygun olmazdı.

<!--en:4c312377-->
Kontrol noktalama olmadan geri geçiş 16 bloğun tümüne ait aktivasyonları aynı anda tutar; dört bloklu dilimler halinde gruplamak yalnızca dört dilim sınırını ve bir etkin dilimi tutarak yaklaşık çeyrek oranında daha fazla hesaplama süresi (%33 kaba sınırımızın içinde) karşılığında adım belleğini yaklaşık 1.1 GiB düzeyinden 0.4–0.5 GiB düzeyine indirir. Bu elverişli takas, büyük Transformer ve derin görü modellerini eğitirken aktivasyon kontrol noktalamasını standart uygulama haline getirir.

<!--en:235e276d-->
## Aygıt Duyarlı Eğitici

<!--en:491c6993-->
Artık sonunda `num_gpus` argümanını `d2l.Trainer` sınıfına bağlayabiliriz. Kurallarımızı uygulamaya dökmek yalnızca iki adım gerektirir: eğitim başlamadan önce model parametrelerini hedef aygıta yerleştirin ve her adımın başında her mini yığını o aygıta taşıyın.

<!--en:dd8b2c31-->
`min(num_gpus, d2l.num_gpus())` kullanmak `num_gpus` argümanını katı bir zorunluluk yerine bir üst sınır olarak ele alır: yalnızca CPU bulunan makinelerde `self.gpus` boş kalır ve eğitim sorunsuzca CPU üzerinde çalışır; kitabın geri kalanındaki her `Trainer(num_gpus=1)` çağrısının ardındaki geri dönüş mekanizması tam olarak budur.

<!--en:d2aef107-->
Bir GPU küçük bir modeli gerçekte ne kadar hızlı eğitir? $4096 \times 4096$ matris çarpımımız yaklaşık $100\times$ veya daha fazla hızlanmış olsa da uçtan uca bir eğitim döngüsü veri yüklemeyi, Python görev gönderimini ve daha küçük katmanları içerir. Aşağıda $\mathcal{N}(0, 0.01^2)$ ağırlıklı ve sıfır ek girdili 256 genişliğinde iki artık bloktan (:numref:`subsec_activation_checkpointing`) kurulan bir Fashion-MNIST sınıflandırıcısını ölçüyoruz.

<!--en:e49206c6-->
Yukarıda MXNet için kontrol noktalama kodu bulunmadığından bu hücre :numref:`sec_model_construction` içindeki artık bloğun Gluon sürümünü tanımlar; modelin `initialize` çağrısı tüm ağırlıklarını $\mathcal{N}(0, 0.01^2)$ dağılımından çeker.

<!--en:f2de6b31-->
Fashion-MNIST üzerinde ısınma sonrası tek bir dönemi `num_gpus=0` ve `num_gpus=1` ayarlarıyla karşılaştırıyoruz:

<!--en:f6b3a4c8-->
Elde edilen hızlanma yararlı bir gerçeklik kontrolüdür: bu küçücük Fashion-MNIST ağında bir GPU dönemi CPU'dan en fazla birkaç kat hızlı çalışır ve $4096 \times 4096$ matris çarpımlarındaki $100\times$ kazancın yanına bile yaklaşamaz. Burada en büyük matris yalnızca $784 \times 256$ boyutundadır; veri yükleme ve çekirdek başlatma ek yükü zamana baskın çıkarken GPU büyük ölçüde atıl kalır. GPU'lar bir sonraki bölümden itibaren olduğu gibi büyük evrişimler, dikkat başları ve geniş doğrusal katmanlar iş yüküne egemen olduğunda karşılığını verir.

<!--en:8d88d85b-->
Bellek açısından bu küçük SGD modeli gigabaytlarca boş yer bırakarak rahatça sığar. Ancak 8 milyar parametreli modelimize geri dönelim: yığın boyutunu küçültmek ve aktivasyon kontrol noktalamasını etkinleştirmek aktivasyon belleğini dizginler, ne var ki fp32 ağırlıkların, gradyanların ve Adam momentlerinin 128 GB'lık durağan tabanı olduğu gibi kalır; üstelik `Trainer` sınıfının OOM hatasına çarpmadan önce sizi uyaramayacağını unutmayın. Kaba bellek bütçesi hesabı vazgeçilmezliğini korur ve tek bir aygıtın belleğinin ötesine ölçeklenmek bizi :numref:`chap_performance` içindeki çoklu GPU paralelliğine götürür.

<!--en:30ac03ff-->
## Özet

<!--en:f3e5932f-->
Her tensör ve model parametresi belirli bir aygıt üzerinde yaşar ve her işlem kendi işlenenlerinin aynı aygıtta bulunmasını gerektirir. Ana bilgisayar–aygıt aktarımları GPU hesaplamasından çok daha yavaş olduğundan modelleri başta bir kez yerleştirin, yığınları adım sınırlarında aktarın ve iç döngüleri aygıt üzerinde tutun. GPU'lar bir komut kuyruğundan eşzamansız yürütme yapar; yani Python yalnızca eşzamanlama noktalarında (bir skaleri Python kayan noktalı sayısına dönüştürmek veya NumPy dönüşümleri yapmak gibi) duraklar ve güvenilir kıyaslamalar ısınma, açık eşzamanlama ve tekrarlanan denemeler gerektirir. Eğitim belleği durağan model/optimize edici durumu ile yığına bağlı aktivasyonlardan oluşur; aktivasyon kontrol noktalaması yaklaşık bir ek ileri geçiş bedeliyle aktivasyon belleğini $O(K)$ düzeyinden $O(\sqrt{K})$ düzeyine indirir. Son olarak aygıt duyarlı `Trainer` sınıfımız tek GPU yerleşimini otomatikleştirirken GPU bulunmadığında temiz biçimde CPU'ya geri düşer.

<!--en:2294243a-->
## Alıştırmalar

<!--en:848dadc6-->
1. [code] **Tepe bellek.** :numref:`subsec_memory_during_training` içinde olduğu gibi Adam ile eğitilen, 1024, 4096, 4096, 4096 genişliklerine ve 10 çıktıya sahip dört katmanlı bir MLP alın. O alt bölümdeki muhasebeyi kullanarak ağırlıkları, gradyanları, optimize edici durumunu ve geri geçişin tuttuğu aktivasyonları sayarak 64, 256 ve 1024 yığın boyutlarında tek bir eğitim adımının tepe belleğini tahmin edin. Ardından bir GPU üzerinde tepe belleği ölçün. Tahmin nerede bozulur ve neyi dışarıda bırakır?

<!--en:517b9ee4-->
2. **Kontrol noktalama aritmetiği.** 8192 yığın boyutunda 1024 genişlikli on altı adet `ResidualBlock` dizilimi için :numref:`fig_bg_activation_checkpoint` çizelgesini kâğıt üzerinde çıkarın.
    1. Tek bir blok içinde geri geçişin saklamak zorunda olduğu dizileri adlandırın ve elemanlarını sayın.
    1. Kontrol noktalama olmadan ve bir, iki, dört ve sekiz blokluk dilimlerle geri geçişin tepe noktasında tutulan aktivasyon belleğini hesaplayın. Her çizelgenin ne kadar ileri hesaplamayı tekrarladığını belirtin.
    1. Burada hangi dilim boyutunu seçeceğinizi ve bu seçimin :numref:`subsec_activation_checkpointing` içindeki yaklaşık $\sqrt{K}$ katmanlık dilimler kuralıyla nasıl ilişkili olduğunu açıklayın.

<!--en:8157a5e5-->
3. [code] **Eşzamansız görev gönderimi.** ● Her iki şık için de :numref:`subsec_async_dispatch` içindeki zamanlama kurallarını kullanın.
    1. 256 ile 8192 arasındaki $n$ değerleri için $n \times n$ boyutlu bir matrisin CPU'dan GPU'ya gidip geri dönme süresini ve aygıt üzerinde tek bir $n \times n$ matris çarpımının süresini ölçün. İki sürenin birbirine eşit olduğu $n$ değerini bulun; bu aralıkta kesişmiyorlarsa her sürenin $n$ ile nasıl büyüdüğünden dışdeğerleme yapın. GPU'nuzun yayımlanmış ana bilgisayar–aygıt bant genişliğinden ve matris çarpımı iş hacminden bu kesişim noktasını tahmin edin ve tahmin ile ölçüm arasındaki farkları açıklayın.
    1. İki GPU'nuz varsa iki adet $4096 \times 4096$ matrisin tek bir GPU üzerinde yürütülen 1000 matris çarpımının süresini, ardından aynı döngüden gönderilen iki GPU'nun her biri üzerindeki 500'er çarpımın süresini ölçün. Ölçeklenmeyi ölçün, eşzamansız görev gönderiminin Python'un her iki aygıta birden iş göndermesine nasıl olanak tanıdığını açıklayın ve doğrusal ölçeklenmeden sapma kaynaklarını belirleyin. Deneyi `num_gpus() >= 2` koşuluyla koruyun.

<!--en:1fe84b97-->
4. [code] **Eşzamanlama noktaları.** ● :numref:`subsec_device_aware_trainer` içindeki `ResMLPClassifier` modelinin bir GPU üzerindeki eğitim koşusunu ele alın.
    1. Model kodunun yanı sıra `Trainer.fit_epoch`, `Trainer.prepare_batch` ve `Averager` sınıflarını okuyarak tek bir eğitim adımındaki her eşzamanlama noktasını listeleyin. Her birini doğru bir döngü için kaçınılmaz ya da kaçınılabilir bir izleme yan ürünü olarak sınıflandırın ve her sınıflandırmayı gerekçelendirin.
    1. Döngünün her adımdan sonra kaybı bir Python kayan noktalı sayısına okuduğunu varsayın. Listenizden yola çıkarak bu okumanın varsayılan `ResMLPClassifier` ile `ResMLPClassifier(num_hiddens=2048, num_blocks=8)` modellerini ne kadar yavaşlatacağını tahmin edin. Ardından her iki modelin birer dönemini bu okumayla ve okuma olmadan ölçün ve elde ettiğiniz dört süreyi açıklayın.

    *[CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html) başlıklı PyTorch belgesinden uyarlanmıştır.*

<!--en:aa598418-->
[Tartışmalar](https://d2l.discourse.group/t/36758)

<!--en:6941aca3-->
GPU'lar, Aygıtlar ve Bellek Bütçeleri<br>**aygıt yerleşimi · PCIe kopyalama darboğazları · eşzamansız komut kuyrukları · 3 bellek görünümü · $O(\sqrt{K})$ aktivasyon kontrol noktalaması**

<!--en:10b40618-->
::: {.slide title="Aygıt Yerleşimi ve Bellek Bütçeleri Ölçeği Neden Yönetir?"}

<!--en:c98a85b9-->
[Donanım İş Hacmi ve HBM Kapasitesi]{.kicker}

<!--en:b739f97d-->
- **Ayrılmış yerleşik bellek (HBM):** 8B ölçekli bir model `bf16` çıkarımı için (`16 GB` ağırlık) `24 GB` bir GPU'ya sığar, ancak `fp32` Adam eğitimi daha tek bir aktivasyon saklamadan `128 GB` durağan durum gerektirir.

<!--en:599a3e5f-->
- **Aynı aygıtta bulunma koşulu:** Aygıtlar arası PCIe aktarımları matris çarpımından $3\text{--}6\times$ daha yavaştır; tüm girdiler, ağırlıklar ve tamponlar aynı aygıtta bulunmalıdır.

<!--en:3251a36f-->
- **Eşzamansız komut kuyrukları:** Python GPU çekirdeklerini kuyruğa ekleyip hemen döner; her adımda ana bilgisayara skaler okumak boru hattını tıkayıp bekletir.

<!--en:dc7f138f-->
::: {.slide title="Sorunsuz CPU Geri Dönüşüyle Donanım Aygıtlarını Sorgulama"}

<!--en:6c00c008-->
[Aygıt Soyutlaması]{.kicker}

<!--en:f836778e-->
Her tensör belirli bir aygıtta yaşar (`cpu()`, `gpu(i)`). `try_gpu(i)` yardımcımız mevcut olduğunda GPU `i` aygıtını seçer, aksi halde temiz biçimde CPU'ya geri düşerek not defterlerinin her yerde değiştirilmeden çalışmasını sağlar:

<!--en:5e5af379-->
::: {.slide title="İşlemler Uyumsuz Aygıtlardaki İşlenenleri Reddeder" except="tensorflow"}

<!--en:7586b4ac-->
[Sessiz Aygıtlar Arası Kopyalama Yoktur]{.kicker}

<!--en:88f388f3-->
- `X` tensörünü GPU 0 ve `Y` tensörünü GPU 1 (veya CPU) üzerine koyup `X + Y` hesaplamak anında çalışma zamanı hatası verir; böylece örtük PCIe kopyaları eğitim döngülerini hiçbir zaman gizlice yavaşlatmaz:

<!--en:6a1d23ef-->
::: {.slide title="TensorFlow İçinde Aygıt Kapsamları ve Örtük Kopyalar" only="tensorflow"}

<!--en:b596db73-->
[TensorFlow Aygıt Politikası]{.kicker}

<!--en:de09343c-->
- `set_device_policy('explicit')` seçeneğini etkinleştirmek uyumsuz işlenenleri reddederek örtük PCIe aktarımlarının iç döngüleri yavaşlatmasını önler:

<!--en:f58d36fd-->
::: {.slide title="Açık Aygıt Aktarımları: Sınırda Bir Kez Kopyalayın"}

<!--en:5083407f-->
[Tensörleri Aygıtlar Arasında Taşıma]{.kicker}

<!--en:0744ea13-->
Farklı aygıtlardaki tensörleri birleştirmek için `X` tensörünü açıkça `Y` tensörünün aygıtına kopyalayın:

<!--en:9e91418b-->
- **Aktarım disiplini:** Veriyi döngünüzün sınırında bir kez taşıyın ve iç döngüdeki her işlemi tek bir aygıtta tutun.

<!--en:c54e3b79-->
::: {.slide title="Tüm Model Ağacını Hedef Aygıta Yerleştirme"}

<!--en:7c3225c8-->
[Parametreleri ve Girdileri Aynı Aygıtta Buluşturma]{.kicker}

<!--en:5e36afea-->
- Adam momentlerinin GPU üzerinde ayrılması için optimize ediciyi kurmadan **önce** modeli hedef GPU'ya taşıyın veya orada ilkleyin ve `forward` içindeki yeni tensörleri `X.device` üzerinde ayırın:

<!--en:91e04f59-->
::: {.slide title="Eşzamansız GPU Yürütmesi: Komut Kuyruğu"}

<!--en:56be30d2-->
[Python Bir GPU'yu Nasıl Sürer?]{.kicker}

<!--en:3d59c9af-->
Python `B = A @ A` işlemini beklemez: GPU'nun **yürütme kuyruğuna** bir çekirdek başlatma komutu iter ve yoluna devam eder:

<!--en:8a89ed54-->
- **Kuyruğa ekleme ve hesaplama farkı:** 32 adet $4096 \times 4096$ matris çarpımını kuyruğa eklemek CPU'da birkaç milisaniye sürerken GPU'nun kuyruğu eritmesi onlarca milisaniye alır.

<!--en:9e3dcbdd-->
::: {.slide title="Eşzamanlama Noktaları CPU–GPU Boru Hattını Duraklatır"}

<!--en:1a664a18-->
[Boru Hattını Kırmayın]{.kicker}

<!--en:adce65fb-->
- **Eşzamanlama duraklamasını ne tetikler:** `loss.item()`, `float(loss)`, `print(tensor)` veya `.numpy()` çağırmak ya da tensör değerine göre dallanmak (`if loss < best:`), GPU kuyruktaki tüm işleri bitirene kadar CPU'yu beklemeye zorlar ve Python yetişirken GPU'yu boşta bırakır.

<!--en:460adef1-->
- **Sistem en iyi uygulaması:** Adım başına kayıpları aygıt üzerindeki bir tensörde biriktirin ve yalnızca dönem sonunda Python kayan noktalı sayısına dönüştürün.

<!--en:e577977b-->
::: {.slide title="Doğru GPU Kıyaslaması İçin Dört Kural"}

<!--en:7ad4674a-->
[Eşzamansız Çekirdeklerin Süresini Ölçme]{.kicker}

<!--en:0036085e-->
- **Isınma + çift eşzamanlama:** Isınma yinelemeleri çalıştırın, `perf_counter()` başlatmadan önce eşzamanlayın ve saati durdurmadan önce yeniden eşzamanlayın.

<!--en:25b23459-->
::: {.slide title="Kurallara Uyan Bir Benchmark Yardımcı Sınıfı"}

<!--en:7ad4674a-2-->
[Eşzamansız Çekirdeklerin Süresini Ölçme]{.kicker}

<!--en:6d757652-->
::: {.slide title="4096×4096 Matris Çarpımı ve PCIe Kopyalama Karşılaştırması"}

<!--en:5dd66761-->
[Hesaplama İş Hacmi ve Bellek Bant Genişliği]{.kicker}

<!--en:e99b77dd-->
$4096 \times 4096$ matris çarpımını CPU'da (`fp32`), GPU'da (`tf32` ve 16 bit) ve CPU'dan GPU'ya kopyalama işleminde ölçmek derin öğrenmenin temel donanım darboğazını gözler önüne serer:

<!--en:c2094a41-->
- **Hesaplama GPU'da $100\text{--}1000\times$ daha hızlıdır:** Tensor Core birimleri $4096^3 \approx 6.9 \times 10^{10}$ çarpma–toplama işlemini `2 ms` altında tamamlar (16 bit hassasiyet bu süreyi tekrar yarıya indirir).

<!--en:ae723c7d-->
- **PCIe kopyaları matris çarpımından $3\text{--}6\times$ uzun sürer:** PCIe üzerinden $4096^2 \times 4\text{ B} = 64\text{ MiB}$ kopyalamak, veri GPU'ya ulaştıktan sonra eleman başına $4096$ çarpma–toplama yapmaktan daha uzun sürer.

<!--en:d676be16-->
::: {.slide title="GPU Belleğinin İç İçe Geçmiş Üç Görünümü"}

<!--en:f9eac136-->
[Canlı Tensörler, Önbellekli Ayırıcı ve CUDA Sürücüsü]{.kicker}

<!--en:617eb86b-->
Bir sürecin ne kadar GPU belleği kullandığını sormak bellek sıradüzeninin hangi katmanını sorguladığınıza bağlı olarak üç farklı yanıt verir:

<!--en:a1f202d1-->
- **`del big` komutu `nvidia-smi` çıktısını neden değiştirmez:** Çerçeveler, yavaş CUDA sürücüsü çağrılarına gerek kalmadan anında yeniden kullanmak üzere serbest kalan GPU bloklarını ayrılmış bir havuzda tutan **önbellekli bir ayırıcı** kullanır.

<!--en:8c4647a2-->
::: {.slide title="Tek Bir Eğitim Adımı Boyunca Belleği Çözümleme" except="mxnet"}

<!--en:5dd358e4-->
[Ağırlıklar + Aktivasyonlar + Gradyanlar + Optimize Edici Momentleri]{.kicker}

<!--en:91d9bccb-->
3 gizli katmanlı bir MLP'nin ($1024 \to 4096 \to 4096 \to 4096 \to 10$, $4N \approx 144\text{ MiB}$ ağırlık, yığın boyutu $B = 4096$) tek bir eğitim adımı boyunca canlı GPU belleğini izlemek dört bellek bileşeninin nasıl devreye girdiğini gösterir:

<!--en:0c208b2e-->
- **Aktivasyonlar ağırlıkları aşar ($+192\text{ MiB}$):** Üç adet $4096 \times 4096$ gizli çıktı ($3 \times 64\text{ MiB} = 192\text{ MiB}$) `forward` sırasında bellekte durur ve `backward` sırasında gradyanlar ($+144\text{ MiB}$) ile Adam momentleri ($+288\text{ MiB}$) oluşurken serbest bırakılır.

<!--en:d4c2a4bf-->
::: {.slide title="Tek Bir Eğitim Adımı Boyunca Belleği Çözümleme" only="mxnet"}

<!--en:5dd358e4-2-->
[Ağırlıklar + Aktivasyonlar + Gradyanlar + Optimize Edici Momentleri]{.kicker}

<!--en:993006ea-->
- **Durağan parametre durumu ($16N \approx 576\text{ MiB}$):** Ağırlıklar ($4N = 144\text{ MiB}$), gradyanlar ($4N = 144\text{ MiB}$) ve Adam momentleri ($8N = 288\text{ MiB}$).

<!--en:da7fdbe1-->
- **Dinamik ileri geçiş aktivasyonları ($\approx 192\text{ MiB}$):** İleri/geri geçiş sınırında tepe yapan üç adet $4096 \times 4096$ boyutlu `fp32` gizli çıktısı ($3 \times 64\text{ MiB}$).

<!--en:e0e66f5a-->
::: {.slide title="8B Model 24 GB veya 80 GB Bir GPU'ya Sığar mı?"}

<!--en:9a205237-->
[Durağan ve Dinamik Bellek Bütçeleri]{.kicker}

<!--en:ac96ef2b-->
- **Çıkarım (`bf16` ile `16 GB` karşısında `fp32` ile `32 GB`):** `bf16`, KV önbelleği ve aktivasyonlar için geriye `8 GB` bırakarak tek bir `24 GB` GPU'ya sığar.

<!--en:12aa9087-->
- **Eğitim (yalnızca başlık ile `38.3 GB` karşısında tam `fp32` Adam ile `128 GB`):** Yalnızca başlık üzerinde ince ayar tek bir `80 GB` GPU'ya sığar; tam `fp32` Adam eğitimi $\ge 2$ GPU gerektirir.

<!--en:26cf7121-->
- **Aktivasyon kaynaklı OOM hataları ($O(K \cdot B \cdot T \cdot d)$):** Önce mikro yığın boyutu $B$ değerini yarıya indirin, ardından **aktivasyon kontrol noktalamasını** etkinleştirin.

<!--en:fa5d83dc-->
::: {.slide title="Aktivasyon Kontrol Noktalaması: 1 Ek Geçişle O(√K) Bellek"}

<!--en:21644f0c-->
[Aktivasyon Belleği İçin Hesaplama Takası]{.kicker}

<!--en:4416c3b2-->
**Aktivasyon kontrol noktalaması** (Chen vd., 2016) yalnızca dilim sınırlarını saklar ve geri kalanını `backward` sırasında yeniden hesaplar:

<!--en:d3aecc7b-->
- **$O(K) \to O(\sqrt{K})$ tepe aktivasyon:** $K$ katmanı $s$ boyutlu dilimlere bölmek $K/s$ sınır tensörü artı $s$ canlı iç tensör tutar (toplam $K/s + s$; $s = \sqrt{K}$ seçiminde $2\sqrt{K}$ tensörle en küçük değerini alır).

<!--en:4d911c2f-->
- **Sınırlı hesaplama ek yükü:** Her dilimi yeniden hesaplamak fazladan bir ileri geçiş ekler (yaklaşık $20\text{--}30\%$ ek adım süresi).

<!--en:c0bc9a8d-->
::: {.slide title="Dilim Bazında Aktivasyon Kontrol Noktalamasını Gerçekleştirme" except="mxnet"}

<!--en:3577dafb-->
[Artık Blok Dizilimini Kontrol Noktalama]{.kicker}

<!--en:21797b75-->
- `ResidualBlock` modüllerini `segment_size = 4` boyutlu dilimler halinde gruplamak ve her dilimi çerçevenin kontrol noktalama sarmalayıcısına almak $O(\sqrt{K})$ bellekte tam gradyanlar üretir.

<!--en:ecff7885-->
::: {.slide title="Kontrol Noktalı Gradyanlar Olağan Geriye Yayılımla Eşleşir" except="mxnet"}

<!--en:3577dafb-2-->
[Artık Blok Dizilimini Kontrol Noktalama]{.kicker}

<!--en:7b1a1e83-->
- Aktivasyonları yeniden hesaplamak matematiği hiçbir zaman değiştirmemelidir: iki dilime bölünmüş sekiz bloklu bir dizilimde her gradyan standart geriye yayılımla eşleşir:

<!--en:04292743-->
::: {.slide title="Ölçüm: ~%25 Ek Süreyle >%50 Daha Az Adım Belleği" except="mxnet"}

<!--en:f5963e5e-->
[GPU Üzerinde 16 Artık Blok]{.kicker}

<!--en:1b677c70-->
16 bloklu bir artık dizilimde ($d = 1024$, yığın boyutu $B = 8192$, dört bloklu dilimler) aktivasyon kontrol noktalaması tepe adım belleğini $\sim 1.1\text{ GiB}$ düzeyinden $\sim 0.45\text{--}0.5\text{ GiB}$ düzeyine indirir:

<!--en:deaf5da7-->
::: {.slide title="Dilim Bazında API Olmadan Aktivasyon Belleğini Denetleme" only="mxnet"}

<!--en:d9b13bc2-->
[Aktivasyon Ayak İzini Denetleme]{.kicker}

<!--en:74dac4f5-->
- **Doğrusal yığın boyutu ölçeklemesi (biriktirilmiş gradyanlar):** Fiziksel mini yığın boyutu $B$ değerini yarıya indirmek aktivasyon belleğini yarıya indirirken 2 yarım yığın üzerinden biriktirme yapmak etkin adımı korur.

<!--en:65be1c3b-->
- **Analitik $\sqrt{K}$ kontrol noktalama kuralı:** $K = 16$ bloğu $s = \sqrt{16} = 4$ bloklu dilimlere bölmek saklanan aktivasyonları $16$ tensörden $16/4 + 4 = 8$ tensöre indirir.

<!--en:3638837e-->
::: {.slide title="Otomatik Aygıt Yerleşimini d2l.Trainer İçine Bağlama"}

<!--en:935f0267-->
[Aygıt Duyarlı Eğitici]{.kicker}

<!--en:f90988b2-->
- `d2l.Trainer`, `prepare_model` içinde modeli ve `prepare_batch` içinde her mini yığını `self.gpus[0]` üzerine taşır; GPU olmadığında CPU'ya geri düşer.

<!--en:ba315cbc-->
::: {.slide title="Aygıt Duyarlı Eğiticiyi CPU ve GPU Üzerinde Ölçme"}

<!--en:935f0267-2-->
[Aygıt Duyarlı Eğitici]{.kicker}

<!--en:6f6eea49-->
- **Küçük modeller neden mütevazı GPU hızlanması görür:** 256 genişlikli bir Fashion-MNIST MLP'sinde matrisler en fazla $784 \times 256$ boyutundadır; bu nedenle veri yükleme ve Python çekirdek başlatma gecikmesi baskın çıkar; geniş katmanlar, evrişimler ve dikkat hesaplamaya egemen olduğunda GPU'lar $100\times$ hızlanma sunar.

<!--en:9e5865e3-->
::: {.slide title="Kavram Kontrolü: Eşzamansız Kuyruklar ve Aktivasyon Belleği"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:7185e946-->
Şu üç senaryo üzerinde sistem sezginizi sınayın:

<!--en:4e5555d5-->
1. Bir eğitim döngüsü GPU üzerinde her mini yığın adımında `if loss < best_loss: best_loss = loss` çalıştırıyor. Bu tek `if` deyimi GPU kullanım oranına neden zarar verir ve onu nasıl yeniden yazmalısınız?

<!--en:2588e01e-->
2. Derin bir Transformer $K = 36$ özdeş bloğu üst üste diziyor. Kontrol noktalama olmadan ($s = 36$), her blokta kontrol noktalamayla ($s = 1$) ve en uygun $s = \sqrt{36} = 6$ dilim boyutuyla geri geçiş sırasında tepe noktada kaç blok girdisi aktivasyon tensörü tutulur?

<!--en:4a47e46c-->
3. `2 GiB` boyutunda bir GPU tensörünü sildiğinizde çerçevenin ayrılmış bellek sayacı `2 GiB` düşer ancak `nvidia-smi` sıfır değişim gösterir. Neden?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:b707bb8d-->
1. **Bir Python `bool` ifadesini (`loss < best_loss`) değerlendirmek her adımda CPU–GPU eşzamanlamasını zorunlu kılar** ve komut kuyruğunu boşaltır. Çözüm: aygıt üzerinde `best_loss = minimum(best_loss, loss)` güncelleyin ve dönem başına bir kez geri okuyun.

<!--en:98883d91-->
2. **Tepe noktada saklanan blok aktivasyonları ($K/s + s$):** Kontrol noktalamasız düzen $36$ tutar; $s = 1$ düzeni $36/1 + 1 = 37$ tutar; en uygun $s = 6$ düzeni yalnızca $36/6 + 6 = 12$ tutar ($3\times$ azalma).

<!--en:cb00f757-->
3. **Önbellekli ayırıcı serbest kalan blokları gelecekteki tensörler için kendi ayrılmış havuzunda tutar** ve bunları CUDA sürücüsüne (`nvidia-smi`) iade etmez.

<!--en:1cd6e238-->
::: {.slide title="Özet: GPU'lar, Aygıtlar ve Bellek Bütçeleri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:67063ea2-->
- **Aynı aygıtta tutma ve eşzamansız kuyruklar:** Optimize ediciyi kurmadan önce modeli GPU'ya taşıyın, her yığını sınırda bir kez aktarın ve adım başına ana bilgisayar eşzamanlama duraklamalarından kaçının.

<!--en:2f51346d-->
- **Kıyaslama ve bellek görünümleri:** GPU zamanlayıcılarının etrafında her zaman ısınma ve eşzamanlama yapın; canlı ayrılmış baytları önbellekli ayırıcı havuzundan ve `nvidia-smi` çıktısından ayırt edin.

<!--en:99902994-->
- **Aktivasyon kontrol noktalaması:** $K$ katmanı $s = \sqrt{K}$ ile dilimlemek $\sim 25\text{--}33\%$ ek hesaplama karşılığında aktivasyon belleğini $O(K)$ düzeyinden $O(\sqrt{K})$ düzeyine indirir.
