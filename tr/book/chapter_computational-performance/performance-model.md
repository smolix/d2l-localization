<!--en:9a8660c5-->
# Performans Modeli

<!--en:dfdf5910-->
Şimdiye kadar eğittiğimiz her ağ aritmetik işlemlerinin çoğunu matris çarpımlarında harcar ve bir GPU'nun bunları tepe hızına yakın hesapladığını örtük biçimde varsaydık. Bu varsayım çoğu zaman yanlıştır. Bu kitabın not defterlerini çalıştıran RTX 4090 üzerinde iki adet $8192 \times 8192$ boyutlu matrisin bf16 çarpımı 165 TFLOP/s donanım tepesinin yüzde birkaçı yakınında çalışırken $256 \times 256$ boyutlu bir çarpım bunun yüzde ikisinden azına ulaşır; üstelik aynı işlem, aynı yonga ve doğru süre ölçümüyle. Bir eğitim adımı bazıları küçük olan pek çok işlemin dizisidir. Bunların çoğu tepe hızın küçük bir kesrinde çalıştığında zaman hesaplamaya değil beklemeye gittiğinden daha hızlı bir GPU veya ikinci bir kart pek bir şey değiştirmez.

<!--en:9e3c7216-->
GPU üzerindeki her işlemi üç kaynaktan biri sınırlar: aritmetik birimler, onları besleyen bellek bant genişliği veya işlemi Python üzerinden sevk etmenin sabit ana bilgisayar maliyeti. Kağıt üzerinde yapılan iki sayım (bir işlemin gerçekleştirdiği FLOP sayısı ve taşıdığı bayt sayısı) ilk ikisi arasında karar verir. Ölçülen tek bir sabiti, yani bir çağrıyı sevk etme süresi $h$ değerini eklemek üçüncüsünü de öngörmemizi sağlar. Bölüm boyunca yöntemimiz FLOP ve baytları saymak, süreyi tahmin etmek, ölçmek ve aradaki farkı açıklamaktır.

<!--en:cf8ca2bf-->
PyTorch içinde ayrıca fp32 matris çarpımlarının tf32 Tensor Core birimlerini kullanması için float32 matris çarpımı hassasiyetini `'high'` olarak ayarlıyoruz:

<!--en:b26d632e-->
JAX, NVIDIA GPU'larda fp32 matris çarpımlarını varsayılan olarak tf32 Tensor Core birimleri üzerinde çalıştırır.

<!--en:621580d5-->
## Aritmetik Yoğunluk ve Çatı Çizgisi

<!--en:a07f3c91-->
Herhangi bir süre ölçümünden önce bir işlemin şekillerinden onu hangi kaynağın sınırladığını öngörebiliriz. Ön doldurmanın belirteçleri otoregresif kod çözmeden neden çok daha hızlı işlediğini açıklamak için bu fikri :numref:`subsec_kv-cache-prefill-decode` içinde kısaca kullanmıştık; burada tam olarak geliştiriyoruz.

<!--en:88ee42f5-->
### FLOP ve Bayt Sayımı

<!--en:19d328b3-->
Her tensör işlemi GPU'dan iki talepte bulunur: *Kayan nokta işlemleri* (FLOP; her bir toplama veya çarpma bir işlemdir) cinsinden sayılan aritmetik işlemler yapar ve GPU ana belleği ile yonga içi işlemcileri arasında bayt taşır.

<!--en:789d5633-->
GPU'nun bunların her biri için ayrı bir bütçesi vardır. RTX 4090 ana belleği en fazla $\beta = 1.008 \times 10^{12}$ bayt/s (~1 TB/s) veri sağlar. Tepe aritmetik hızı $P$ ise sayı biçimine ve birime bağlıdır: Tensor Core birimleri üzerindeki bf16 matris çarpımları $P = 165 \times 10^{12}$ FLOP/s değerine ulaşırken tf32 matris çarpımları ve standart fp32 aritmetiği anma 2.52 GHz artırma saatinde bunun yarı hızında (82.6 TFLOP/s) çalışır. Anma saat hızı nominal bir değerdir: Kart sıcaklığına ve güç çekişine bağlı olarak yüzde birkaç daha hızlı veya yavaş çalışır. Bu nedenle $P$ değerinin her iki yönde yaklaşık %5 yakınına düşen ölçümleri çatıya ulaşmış kabul ediyoruz.

<!--en:1c5e19c2-->
Hangi bütçenin önce tükeneceği bunların oranına, yani *aritmetik yoğunluğa* bağlıdır:

<!--en:538f18c6-->
$B$ satırlık bir yığına uygulanan doğrusal bir katmanı, yani $\mathbf{X} \in \mathbb{R}^{B \times D}$ ve $\mathbf{W} \in \mathbb{R}^{D \times F}$ için $\mathbf{X}\mathbf{W}$ matris çarpımını ele alalım. Bu işlem $2BDF$ FLOP gerçekleştirir (iç çarpım terimi başına bir çarpma ve bir toplama) ve en iyi olasılıkla $\mathbf{X}$ ile $\mathbf{W}$ matrislerini birer kez okuyup çıktıyı bir kez yazar ($BD + DF + BF$ sayı). Sayı başına $b$ bayt ile yoğunluğu şöyledir:

<!--en:cd9c9bfe-->
Ortadaki ifade $(B, D, F)$ üçlüsünden en küçüğünün yoğunluğu belirlediğini gösterir. $B$ yığın boyutu katman boyutlarından çok daha küçük olduğunda yoğunluk $B$ ile doğrusal büyür; çünkü bellekten getirilen her ağırlık $B$ satırın tamamında yeniden kullanılır.

<!--en:227bf092-->
bf16 biçiminde ($b = 2$) $D = F = 2048$ genişliğinde 1 milyar parametreli bir GPT için 1024 belirteçlik 8 diziden oluşan bir eğitim mini yığını $B = 8192$ satıra sahiptir ve :eqref:`eq_matmul_intensity` uyarınca ($D$ genişliğiyle sınırlı olarak) $I \approx 910$ FLOP/bayt verir. Tek dizili otoregresif üretim sırasında $B = 1$ ve $I \approx 1$ FLOP/bayt olur. Aynı katman, eğitim ile kod çözme arasında yoğunluk bakımından neredeyse üç büyüklük mertebesine yayılır. En alt uçta ise tensör boyutundan bağımsız olarak taşınan her $2b$ bayt başına 1 FLOP yapan (bf16 biçiminde $I = 0.25$ FLOP/bayt) $y_i = x_i + 1$ gibi eleman bazlı bir işlem yer alır.

<!--en:acd2838d-->
### Çatı Çizgisi Modeli

<!--en:d862bfcd-->
*Çatı çizgisi modeli* :cite:`Williams.Waterman.Patterson.2009` yoğunluğu iş hacmi üzerinde bir üst sınıra dönüştürür: Bir işlem ne $P$ hesaplama çatısından ne de belleğin $I\beta$ hızında veri sağladığından daha hızlı çalışabilir:

<!--en:a392fb84-->
Log–log eksenlerde bu sınır, düz hesaplama çatısıyla $I^* = P/\beta$ *sırt noktasında* buluşan eğimli bir bant genişliği doğrusudur (:numref:`fig_roofline`). $I^*$ değerinin altında işlem *bant genişliği sınırlıdır*: Bellek aritmetik birimleri beslemeye yetişemez, bu yüzden halihazırda yonga içinde bulunan veriler üzerinde fazladan aritmetik yapmak bedavadır. $I^*$ değerinin üzerinde ise işlem *hesaplama sınırlıdır*: Aritmetik birimler doymuştur ve daha az bayt taşımak işlemi hızlandırmaz. Bu bölüm boyunca $\beta$, ana bellek (DRAM) bant genişliğini gösterir; 72 MB boyutundaki yonga içi L2 önbelleğinde kalabilecek kadar küçük işlenenler bu çatıyı aşabilir.

<!--en:71c501f1-->
![RTX 4090 kartının çatı çizgisi. Ulaşılabilir iş hacmi, $P$ hesaplama çatısı ile aritmetik yoğunluk çarpı $\beta$ bellek bant genişliğinden küçük olanıdır. Noktalar metindeki örnekleri işaretler: bf16 biçiminde $x + 1$, tek bir belirtece uygulanan 2048 genişlikli doğrusal katman ve 8192 belirteçlik bir mini yığına uygulanan aynı katman. Sırt noktası 164 FLOP/bayt yakınındadır.](../img/mdl-perf-roofline.svg)

<!--en:eab7f042-->
### Sırt Noktası

<!--en:e9c96704-->
RTX 4090 üzerindeki bf16 Tensor Core çarpımları için sırt noktası $I^* = 165.2 / 1.008 \approx 164$ FLOP/bayt; tf32 çarpımları ($P = 82.6$ TFLOP/s) için ise $I^* \approx 82$ FLOP/bayt düzeyindedir. Modern veri merkezi GPU'ları, Tensor Core FLOP/s hızı HBM bant genişliğinden daha hızlı büyüdüğü için daha da yüksek sırt noktalarına (yaklaşık 280–300 FLOP/bayt) sahiptir. Bu eşikleri yalnızca büyük matris çarpımları aşar; eleman bazlı işlemler, normalleştirmeler ve tek belirteçli kod çözme sırt noktasının çok altında kalır.

<!--en:e0804497-->
Kare bir bf16 matris çarpımı için ($B = D = F = n$) yoğunluk $I = n / 3$ olur; dolayısıyla çatı çizgisi $n \gtrsim 500$ olan her çarpımın hesaplama sınırlı olduğunu öngörür. Bu tahmini sınamak doğru GPU süre ölçümü gerektirir.

<!--en:dda822cb-->
## GPU Kodunun Süresini Ölçme

<!--en:20176669-->
GPU sevki eşzamansız olduğundan (:numref:`subsec_async_dispatch`) Python çekirdekleri kuyruğa ekler ve hemen yoluna devam eder. Eşzamanlama yapmadan bir çekirdek çağrısının etrafında duvar saati okumak, GPU'nun işi ne kadar sürede yürüttüğünü değil Python'un işi kuyruğa eklemesinin ne kadar sürdüğünü ölçer. Doğru süre ölçümü `d2l.Benchmark` yardımcısının yaptığı gibi aygıtı ısıtır, saati başlatmadan ve durdurmadan önce eşzamanlar ve çok sayıda tekrar üzerinden ortalama alır.

<!--en:a16bb7f5-->
### Eşzamanlama Noktaları

<!--en:47308057-->
Python yalnızca aygıt üzerinde duran bir değeri istediğinde GPU'yu bekleyerek bloke olur: bir tensörü Python skalerine veya NumPy dizisine dönüştürmek, yazdırmak, ona göre dallanmak (`if loss < 0.1:`) ya da çıktı şekli tensör değerlerine bağlı bir işlem çalıştırmak (`x[x > 0]` mantıksal maskelemesi gibi).

<!--en:92032801-->
Ana bilgisayarın bir adımı sevk etmesi $h$ kadar ve GPU'nun onu yürütmesi $t_\textrm{dev}$ kadar sürüyorsa eşzamanlanmamış bir döngü ana bilgisayar sevkini aygıt yürütmesiyle örtüştürürken her adımda bir skaler okumak bunları serileştirir ve aygıttan ana bilgisayara $\sigma$ gidiş-dönüş gecikmesi ekler:

<!--en:725cdca6-->
$1024 \times 1024$ boyutlu bir matrisi kendisiyle çarpıp toplamı GPU üzerinde biriktiren 1000 adımlık iki döngüyü karşılaştırıyoruz: Biri biriken toplamı her adımda Python `float` türüne dönüştürürken diğeri yalnızca en sonda bir kez okur.

<!--en:4a1949db-->
Adım başı okuma olmadığında her adımdaki üç çağrı ~40 µs ana bilgisayar sevk süresi alır (~26 µs tutan tf32 aygıt işinden daha uzundur); böylece GPU ana bilgisayarın arkasından çalışır. Her adımda `float(s)` okumak ana bilgisayar ile aygıtı sırayla çalışmaya zorlayarak döngüyü ~1.6× yavaşlatır.

<!--en:27de2bbf-->
Adım başı okuma olmadığında JIT ile derlenmiş her çağrı ~0.1 ms ana bilgisayar sevk süresi alır. Her adımda `float(s)` okumak her yinelemeye $\sigma$ aygıttan ana bilgisayara gidiş-dönüş gecikmesini ekleyerek döngüyü üç kattan fazla yavaşlatır.

<!--en:dcc891cf-->
Bu nedenle eğitim döngüleri ölçütleri aygıt üzerinde biriktirmeli ve bunları yalnızca günlükleme aralıklarında okumalıdır.

<!--en:e3edefcc-->
### Kıyaslama Yardımcısı

<!--en:78984368-->
Buradan itibaren işlemlerin süresini, derleme ve çekirdek yükleme ek yükünü emmek için önce ısınma çağrıları çalıştıran ve ardından iki aygıt engeli arasında `repeats` sayıda çağrıyı ölçen `d2l.Benchmark` ile ölçüyoruz. İlk kontrol olarak $4096 \times 4096$ boyutlu bir bf16 çarpımı sırt noktasının çok üzerinde $I \approx 1365$ FLOP/bayt yoğunluğa sahiptir; bu yüzden çatı çizgisi $2 \cdot 4096^3 / P \approx 0.83$ ms öngörür.

<!--en:2ac18b01-->
Ölçülen süre, 0.83 ms tahmininin yaklaşık %10 yakınındadır.

<!--en:6423eb8e-->
## Üç Rejim

<!--en:b317d80d-->
Bir GPU programının duvar saati süresi hesaplama sınırlı çekirdeklere, bant genişliği sınırlı çekirdeklere ve aygıtın ana bilgisayarı beklediği boşta kalma aralıklarına ayrılır :cite:`He.2022`. Üç deney her bir rejimi ayrı ayrı yalıtır.

<!--en:8bfe044d-->
### Bant Genişliği Çatısı ve Hesaplama Çatısı

<!--en:9a4cd0d8-->
İlk olarak $B$ satırlık bir aktivasyon matrisini $d = 16{,}384$ olan $d \times d$ boyutlu bir bf16 ağırlık matrisiyle (512 MiB) çarpıyoruz. :eqref:`eq_matmul_intensity` uyarınca yoğunluk yaklaşık $B$ kadardır ve $B = 164$ yakınında sırt noktasını geçer. Sırtın altında her çağrı $B$ değerinden bağımsız olarak 512 MiB ağırlığı akıtmak zorundadır (1.008 TB/s hızda ~0.53 ms); sırtın üzerinde ise süreyi $B$ ile doğrusal ölçeklenen $2Bd^2$ FLOP belirler ($B = 256$ için 0.83 ms, $B = 1024$ için 3.32 ms).

<!--en:a912d1a0-->
Tek bir ağırlık matrisi her iki çatıya da ulaşır: $B = 1$ ile $B = 128$ arasında $128\times$ daha fazla aritmetiğe rağmen süre 0.6 ms yakınında düz kalır ve $B = 256$ değerinden yukarı doğru hesaplama çatısı yakınında $B$ ile doğrusal büyür. Aynı anda 1024 belirtece hizmet vermek, tek bir belirtece göre $1{,}024\times$ aritmetik işlemi $6\times$ katından daha kısa sürede gerçekleştirir.

<!--en:8b8c8f75-->
### Eleman Bazlı İşlemler

<!--en:9f21b610-->
Ardından sırt noktasının çok altında kalıyor ve $8192 \times 8192$ boyutlu bir fp32 tensörü (256 MiB) üzerinde eleman başına yapılan aritmetiği değiştiriyoruz: toplama, çarpma, sinüs ve sigmoid. Her biri 256 MiB okur ve 256 MiB yazar (toplam 512 MiB veya 1.008 TB/s hızda 0.53 ms).

<!--en:5e2a1a99-->
Dördü de ~0.6 ms sürerek ~0.9 TB/s etkin bellek bant genişliğine ulaşır: Süreyi bellek trafiği belirlediğinden aşkın aritmetik (`sin`, `sigmoid`), `x + 1` işleminden daha fazla zaman almaz.

<!--en:50f8c537-->
Hevesli yürütmede eleman bazlı işlemleri zincirlemek bu bellek trafiğini katlar. Aşağıdaki GELU tanh yaklaşıklaması (`gelu_ish`), 8 eleman bazlı işlemi zincirler. Altı tekli işlemin her biri bir tensör okuyup bir tensör yazar (12 tensör), iki ikili işlemin (`x + 0.04 * x**3` ve `0.5 * x` ile son çarpma) her biri ise iki tensör okuyup bir tensör yazar (6 tensör); böylece toplamda 256 MiB boyutlu 18 tensör, yani tek bir toplamanın $9\times$ katı bayt taşınır.

<!--en:a6250733-->
Öngörüldüğü üzere kaynaştırılmamış zincir `x + 1` işleminden $8\times$ ile $9\times$ arası daha uzun sürer. *Çekirdek kaynaştırma* (:numref:`sec_compilation`), zinciri `x` girdisini bir kez okuyup çıktıyı bir kez yazan tek bir çekirdekte birleştirir.

<!--en:ebaa1b9d-->
### Boyutlara Göre Matris Çarpımları

<!--en:656764b8-->
Kare bir bf16 çarpımı, $n = 500$ yakınında $I = n / 3$ değeri 164 eşiğinin üzerine çıkar çıkmaz hesaplama çatısına ulaşır mı? $n$ değerini 256'dan 8192'ye kadar tarayalım.

<!--en:79ab6795-->
Ulaşılan TFLOP/s hızını :eqref:`eq_roofline` çatı çizgisi sınırının yanında $n / 3$ aritmetik yoğunluğuna karşı çiziyoruz.

<!--en:04a31947-->
Her `n` matris boyutu için çağrı başına tam `t` gecikmesini (mikrosaniye cinsinden) ve `tf` iş hacmini yazdırmak küçük $n$ değerlerindeki sabit süre tabanını açıkça ortaya koyar:

<!--en:93d5fcbf-->
$n = 4096$ ve $8192$ boyutlarında çarpım, saat hızının değiştiği %5 pay içinde 165 TFLOP/s çatısında çalışır. Ancak küçük boyutlarda noktalar çatı çizgisinin çok altında kalır ve log–log ölçekte 3 eğimiyle tırmanır; bu, iş yükü $n^3$ ile ölçeklenirken çağrı başına sürenin sabit kalmasının imzasıdır. $n = 256$ değerinden $1024$ değerine çıkarken iş yükü $64\times$ büyüdüğü halde çağrı başına süre $2\times$ katından daha az değişir.

<!--en:0e0869a9-->
Bu sabit sürenin ana bilgisayarda mı yoksa aygıtta mı harcandığını görmek için aynı şekildeki `x + 1` ile birlikte $256 \times 256$ boyutlu bir çarpımın süresini ölçüyor ve GPU'nun kendisinin çağrı başına ne kadar meşgul olduğunu ölçmek üzere aşağıda :numref:`subsec_perf-profiler` içinde oluşturacağımız `d2l.kernel_times` profilleyici yardımcısını kullanıyoruz.

<!--en:21a340a2-->
Her iki durumda da GPU yalnızca birkaç mikrosaniye çalışır; geri kalan kısım ana bilgisayar sevk süresi $h$ değeridir (Python, çerçeve ve sürücü). $256 \times 256$ boyutlu bir matris çarpımı için işlemin en pahalı kısmı onu isteyen Python satırıdır. Çağrılar arka arkaya kuyruğa eklendiğinde ana bilgisayar ile aygıt örtüşür ve her çağrı $\max(h, 2n^3/P)$ sürer. Küçük $n$ değerlerinde ana bilgisayar bir sonraki çağrıyı sevk etmeden önce aygıt işini bitirir ve programı *ek yük sınırlı* rejime sokar. Hesaplamanın sevki geçtiği dirsek noktası $n \approx (hP/2)^{1/3}$ civarındadır.

<!--en:6286e9f8-->
$h \approx 13$ µs için dirsek noktası $n = 1{,}000$ yakınındadır.

<!--en:df6dc6e8-->
Tek işlemlik sevk $h \approx 50\text{--}100$ µs alır (JIT ile derlenmiş tüm bir eğitim adımı için bir kez ödenir); bu nedenle dirsek noktası $n = 1{,}600\text{--}2{,}000$ yakınındadır.

<!--en:0d6e17db-->
Üç tabanı bir araya getirmek, sevk edilen tek bir işlem için temel süre sınırımızı verir:

<!--en:91a6772b-->
$h = 10$ µs olduğunda $hP \approx 1.6 \times 10^9$ değerinden az FLOP yapan ve $h\beta \approx 10$ MB değerinden az veri taşıyan her işlem tek başına başlatma süresi kadar zaman alır. Üstelik $n \approx (hP/2)^{1/3}$ dirseği $P$ ile büyür: Daha hızlı GPU'lar ek yük sınırlı kalmamak için daha büyük işlemlere ihtiyaç duyar.

<!--en:bd6f952d-->
### Tanı ve Çözümler

<!--en:f92155c2-->
Tam bir eğitim adımında bu üç rejim iç içe geçer ve baskın pay adımın rejimini adlandırır (:numref:`fig_regimes`). :numref:`tab_perf_regimes`, her rejim için belirtiyi ve standart çözümleri özetler.

<!--en:147facc7-->
![Şematik olarak üç rejim. Bir adımın süresinin hesaplama sınırlı çekirdekler, bant genişliği sınırlı çekirdekler ve boşta kalma aralıkları arasında nereye gittiği hangi çözümün uygulanacağını belirler; her çubuk tipik bir çözümü adlandırır.](../img/mdl-perf-regimes.svg)

<!--en:1ae3d8f8-->
:Üç rejimin belirtileri ve standart çözümleri.

<!--en:e3bb30ac-->
| Rejim | Belirti | Standart çözüm |

<!--en:f7a75e80-->
| Hesaplama sınırlı | Aygıt meşgul; yoğunluk sırtın üzerinde; süre FLOP sayısıyla büyür | Daha az aritmetik; daha hızlı Tensor Core kullanan bir biçim; daha fazla aygıt |

<!--en:eba49ef1-->
| Bant genişliği sınırlı | Aygıt meşgul; yoğunluk sırtın altında; süre taşınan baytlarla büyür | Çarpımların yoğunluğunu artıran daha büyük yığın; daha dar bir biçim; kaynaştırma; saklama yerine yeniden hesaplama; veriyi yonga üzerinde yeniden kullanan algoritmalar |

<!--en:b7d24a65-->
| Ek yük sınırlı | Çekirdekler arasında aygıt boşta; çağrı başı süre boyuttan bağımsız | Örnek başına daha az çağrı anlamına gelen daha büyük yığın; bütün programı yakalayıp Python olmadan yeniden oynatma |

<!--en:fd55bd6d-->
## Bir Eğitim Adımının Profilini Çıkarma

<!--en:f0375286-->
Bir *profilleyici* her GPU çekirdeğinin süresini kaydeder; böylece meşgul aygıt süresini duvar saati süresiyle karşılaştırabilir ve aygıt süresini çekirdek türüne göre ayrıştırabiliriz. Profil çıkarmadan önce tf32 matris çarpımlarıyla ($P = 82.6$ TFLOP/s) fp32 biçiminde 1024 örneklik bir mini yığın üzerinde çalışan bir MLP'nin ($4096 \to 4096 \to 4096 \to 10$) tek bir SGD adımının süresini tahmin edelim.

<!--en:c6a296af-->
### Adımı Tahmin Etme

<!--en:38133422-->
İki adet $4096 \times 4096$ katmanın her biri ileri çarpım başına $2 \cdot 1024 \cdot 4096^2 \approx 3.44 \times 10^{10}$ FLOP gerçekleştirir. Bir eğitim adımı bu tür beş çarpım çalıştırır (iki ileri, iki ağırlık gradyanı ve ikinci gizli katman için bir girdi gradyanı). $I \approx 340$ FLOP/bayt yoğunlukta (82 olan tf32 sırt noktasının üzerinde) her çarpım $3.44 \times 10^{10} / (82.6 \times 10^{12}) \approx 0.42$ ms sürer. SGD güncellemesi 33.6M fp32 ağırlığının her birini ve gradyanını okuyup yeni ağırlığı yazar ($12 \times 33.6 \times 10^6 \approx 0.40$ GB) ve 1 TB/s hızda ~0.40 ms alır. Küçük son katmanı ve ReLU işlemlerini ihmal ettiğimizde adım şu kadar sürmelidir:

<!--en:4aa48a5d-->
`kernel_times`, çerçeve profilleyicisi altında bir fonksiyonu `steps` kez çalıştırır ve başlatılan her çekirdek için çağrı başına ortalama aygıt milisaniyesini döndürür.

<!--en:670d6498-->
Çerçeve profilleyicisi <https://ui.perfetto.dev> adresinde görüntülenebilen bir zaman çizelgesi izi de dışa aktarabilir.

<!--en:33c9ecc7-->
`prof.export_chrome_trace`, `kernel_times` içindeki profilin izini yazar.

<!--en:ba509a88-->
`jax.profiler.trace`, izi kendi iz dizinine yazar.

<!--en:161ec600-->
### Profili Okuma

<!--en:35a8955c-->
`show_profile`, meşgul aygıt süresini duvar saati adım süresiyle karşılaştırır, matris çarpımı çekirdeklerinde harcanan payı hesaplar ve en çok süre alan çekirdekleri listeler.

<!--en:8c644e58-->
Şimdi üç katmanlı MLP adımımızın çekirdek sürelerine (`kernel_times(step)`) `show_profile` uyguluyor ve meşgul aygıt süresini ölçülen duvar saati süresi `1000 * wall` ile karşılaştırıyoruz:

<!--en:46de3966-->
Ölçülen adım, GPU neredeyse tüm adım boyunca meşgul kalacak biçimde 2.5 ms tahmininin ~%10 yakınına gelir. Matris çarpımları (*gemm* çekirdekleri) aygıt süresinin dörtte üçünden fazlasını oluşturur.

<!--en:24b833bb-->
Üç `gemm` satırı beş büyük matris çarpımını bir araya getirir ve `multi_tensor_apply_kernel`, öngörülen 0.4 ms süresindeki toplu SGD güncellemesidir.

<!--en:39fb1ca7-->
Kaynaştırılmamış bir optimize edici güncellemesinin yığın boyutundan bağımsız sabit bir süre aldığına dikkat edin: 128 yığın boyutunda beş çarpımın her biri ~0.07 ms düzeyine küçülür (bant genişliği sınırlı hale gelirler) ve 0.4 ms güncellemesi beş çarpımın toplamından daha büyük kalır.

<!--en:844ba5af-->
XLA, SGD güncellemesini doğrudan ağırlık gradyanı çarpımlarının içine kaynaştırır (`gemm_fusion_dot`); güncellenmiş ağırlığı yazmadan önce ölçeklenmiş gradyanı çıkarır, böylece gradyan belleğe ayrı bir gidiş-dönüş yolculuğu hiç yapmaz.

<!--en:30ac03ff-->
## Özet

<!--en:61a21e71-->
Bir GPU işlemi $t \gtrsim \max(h,\, \textrm{FLOPs}/P,\, \textrm{bytes}/\beta)$ alt sınırıyla kısıtlıdır; burada $h$ ana bilgisayar sevk ek yükü, $P$ tepe aritmetik iş hacmi ve $\beta$ bellek bant genişliğidir. Aritmetik yoğunluk $I = \textrm{FLOPs}/\textrm{bytes}$ son ikisini karşılaştırır: $I^* = P/\beta$ sırt noktasının altında (RTX 4090 üzerinde bf16 için ~164 FLOP/bayt) işlem bant genişliği sınırlı, üzerinde ise hesaplama sınırlıdır. Doğrusal bir katman için yoğunluk, tek belirteçli kod çözme sırasındaki ~1 FLOP/bayt düzeyinden eğitim sırasındaki yüzlerce FLOP/bayt düzeyine kadar yığın boyutuyla ölçeklenir. Doğru kıyaslama, döngülerin dışında aygıt eşzamanlaması ve ısınma çalıştırmaları (`d2l.Benchmark`) gerektirirken `d2l.kernel_times` ve `d2l.show_profile` kağıt üzerindeki tahminleri çekirdek çekirdek doğrular.

<!--en:2294243a-->
## Alıştırmalar

<!--en:681f09d4-->
1. **En küçük boyut.** :eqref:`eq_matmul_intensity` içindeki $\mathbf{X}\mathbf{W}$ çarpımının yoğunluğuna ilişkin tam ifade, $B \ll D, F$ yaklaşıklamasından önce tüm şekiller için geçerlidir. $m = \min(B, D, F)$ olsun.
    1. Yoğunluğun $2m/(3b)$ ile $2m/b$ arasında kaldığını gösterin. Buradan bf16 biçiminde, sırt noktası 164 FLOP/bayt olan bir GPU üzerinde bir boyutu 164'ün altında kalan her matris çarpımının çatı çizgisi modelinde bant genişliği sınırlı olduğu sonucunu çıkarın.
    1. Bu sınırı üç bf16 çarpımına uygulayın: :numref:`subsec_perf-profiler` içindeki MLP'nin son katmanı (4096'lık yığın üzerinde $4096 \to 10$), $\mathbf{Q}, \mathbf{K} \in \mathbb{R}^{T \times 64}$ ile tek bir başın $\mathbf{Q}\mathbf{K}^\top$ dikkat puanları ve $32 \times 32$ piksellik 128 görüntüden oluşan bir yığın üzerinde 64 kanaldan 64 kanala $1 \times 1$ evrişim (:numref:`subsec_1x1`). Her birinin sırt noktasına ulaşması için hangi boyutların büyümesi gerekir?
    1. Çok başlı bir dikkat katmanı tüm başlarının puanlarını tek bir yığınlanmış çekirdekte hesaplar. Başları yığınlamak puanların yoğunluğunu değiştirir mi?

<!--en:68357fd0-->
2. [code] **Yığın boyutu ve sırt noktası.** bf16 biçiminde $\mathbf{X} \in \mathbb{R}^{B \times 8192}$ ve $\mathbf{W} \in \mathbb{R}^{8192 \times 8192}$ ile $\mathbf{X}\mathbf{W}$ çarpımını ele alın.
    1. :eqref:`eq_matmul_intensity` içindeki tam ifadeyi kullanarak çarpımın GPU'nuzun sırt noktasına ulaştığı yığın boyutunu bulun ve küçük $B$ yaklaşıklamasıyla karşılaştırın.
    1. $B = 1$ ve $B = 64$ eşzamanlı kod çözme dizisi için çarpım süresini :eqref:`eq_perf-time` üzerinden tahmin edin, her ikisini de `d2l.Benchmark` ile ölçün ve hangi yığın boyutuna kadar daha fazla diziye hizmet vermenin adım başına neredeyse hiç ek süre getirmediğini belirleyin.

<!--en:08624ba7-->
3. [code] **Gizli engeller.** Aşağıdaki satırların her biri, `x` ve `g` GPU tensörleri ve `c` bir Python kayan noktalı sayısı olmak üzere bir eğitim döngüsünün her adımında bir kez çalışır: `x[x > 0].sum()`, `print(x.shape)`, `x.argmax()`, `if g.norm() > c: g *= c / g.norm()` ve `x * torch.tensor(0.5, device=x.device)`.
    1. Hangi satırların ana bilgisayarı aygıt için beklettiğine karar verin ve her birini gerekçelendirin.
    1. Eşzamanlama yapan her satırı ana bilgisayar engeli olmadan aynı sonucu hesaplayacak biçimde yeniden yazın.
    1. Yanıtlarınızı `torch.cuda.set_sync_debug_mode('warn')` ile kontrol edin.

<!--en:229fb9ef-->
3. [code] **Gizli engeller.** Aşağıdaki satırların her biri, `x` ve `g` GPU dizileri ve `c` bir Python kayan noktalı sayısı olmak üzere bir eğitim döngüsünün her adımında bir kez çalışır: `x[x > 0].sum()`, `print(x.shape)`, `jnp.argmax(x)`, `if jnp.linalg.norm(g) > c: g = g * c / jnp.linalg.norm(g)` ve `x * jnp.asarray(0.5)`.
    1. Hangi satırların ana bilgisayarı aygıt için beklettiğine karar verin ve her birini gerekçelendirin.
    1. Eşzamanlama yapan her satırı ana bilgisayar engeli olmadan aynı sonucu hesaplayacak biçimde yeniden yazın.
    1. Yanıtlarınızı `with jax.transfer_guard_device_to_host('disallow'):` bloğu içinde kontrol edin.

<!--en:a344c0b2-->
4. **Süre ölçümlerinden tanı koyma.** `d2l.Benchmark` yardımcısının RTX 4090 ($P = 165$ TFLOP/s, $\beta = 1.008$ TB/s) üzerinde dört bf16 işlemi için çağrı başına şu süreleri raporladığını varsayın: İşlem A iki $8192 \times 8192$ matrisi 7.4 ms içinde çarpar; İşlem B $8192 \times 8192$ boyutlu bir matrise 0.30 ms içinde satır bazlı softmax uygular (~5 FLOP/eleman, bir okuma ve bir yazma); İşlem C iki $256 \times 256$ matrisi 10 µs içinde çarpar; İşlem D iki $1536 \times 1536$ matrisi 0.10 ms içinde çarpar.
    1. Her işlem için aritmetik yoğunluğunu ve ulaştığı $P$ ile $\beta$ kesirlerini hesaplayın. Her işlemi sırt noktasına göre yoğunluğuna ve yaklaştığı çatıya göre sınıflandırın. İki sınıflandırma nerede birbiriyle çelişir?
    1. İki çatıya da yaklaşmayan her işlem için ana bilgisayar sevk gecikmesi $h$ ile tüm akış çoklu işlemcilerini doldurmaya yetmeyen iş parçacığı bloğu karoları arasında ayrım yapın ve bir profilleyici zaman çizelgesinin her biri için ne göstereceğini belirtin.

<!--en:cfefce55-->
5. [code] **Sevk için ardışık düzen modeli.** ● Tek bir GPU çağrısını üç süreyle modelleyin: ana bilgisayar kuyruğa ekleme süresi $h$, aygıt yürütme süresi $t_\textrm{dev}$ ve son engel gecikmesi $\sigma$.
    1. Arka arkaya kuyruğa eklenen $R$ çağrı ve ardından gelen tek bir engelin $R \max(h, t_\textrm{dev}) + \min(h, t_\textrm{dev}) + \sigma$ sürdüğünü gösterin. $t_\textrm{dev} < h$ olduğunda `d2l.Benchmark` ne raporlar?
    1. :numref:`subsec_perf-measuring` içindeki döngüler için adım başı okumalı döngü süresinin tek okumalı döngü süresine oranını $h$, $t_\textrm{dev}$ ve $\sigma$ cinsinden türetin.
    1. Her iki döngüyü de $256, 512, 1024, 2048, 4096$ matris kenarları için çalıştırın, $h$, $\sigma$ ve $t_\textrm{dev}$ değerlerini tahmin edin ve adım başına hangi aygıt süresinin üzerinde her adımda bir skaler okumanın %10'dan az maliyet getirdiğini belirleyin.

<!--en:be94d524-->
6. [code] **Karolar ve dalgalar.** ● Bir GPU, $n_\textrm{SM}$ adet akış çoklu işlemcisinden oluşur (RTX 4090 üzerinde $n_\textrm{SM} = 128$). Bir matris çarpımı çekirdeğinin $n \times n$ boyutlu bir çıktıyı $128 \times 128$ boyutlu karolara böldüğünü, her SM biriminin $P / n_\textrm{SM}$ hızında tek seferde bir karo hesapladığını ve karoların en fazla $n_\textrm{SM}$ büyüklüğünde dalgalar halinde çalıştığını varsayın.
    1. Bu modelin izin verdiği tepe iş hacmi kesrini $n$ ve $n_\textrm{SM}$ fonksiyonu olarak türetin ve :numref:`subsec_perf-sweep` içindeki tarama ölçümlerinizle karşılaştırın.
    1. $n = 2048, 2176, 2304,
       2432, 2560$ (128'in ardışık katları) için tepe kesrini tahmin edip ölçün ve ölçümlerin basit dalga modelinden nerede saptığını açıklayın.
    1. Tüm SM birimlerinin katılması için bir çekirdeğin $n = 512$ boyutlu bir çarpımı daha fazla iş öğesine bölebileceği iki yolu açıklayın ve her birinin eklediği yükü belirtin.

<!--en:30a6603f-->
[Tartışmalar](https://d2l.discourse.group/t/36787)

<!--en:55c4c1bd-->
Çatı çizgisi modeli: hesaplama, bant genişliği ve ek yük rejimleri<br>**aritmetik yoğunluk · çatı çizgisi sınırı · sırt noktası · eşzamansız süre ölçümü · çekirdek profilleme**

<!--en:a0f57dd4-->
::: {.slide title="Matris Çarpımları Neden Tepenin %2 veya %100 Hızında Çalışır?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:45eea63b-->
- **Büyük kare çarpım ($8192 \times 8192$):** RTX 4090 kartının $165.2\text{ TFLOP/s}$ `bfloat16` tepesinin neredeyse $100\%$ kadarını sürdürür.

<!--en:d376f65f-->
- **Küçük kare çarpım ($256 \times 256$):** Bire bir aynı ilkel işlem üzerinde $50\times$ üzerinde daha düşük kullanımla **tepenin $2\%$ düzeyinden azına** ulaşır.

<!--en:43afe09e-->
- **Neden önemlidir:** Daha hızlı bir GPU veya ikinci bir kart yalnızca adımı **hesaplama ($P$)**, **bellek bant genişliği ($\beta$)** veya **ana bilgisayar sevkinden ($h$)** hangisinin sınırladığını biliyorsak işe yarar.

<!--en:1a7692d0-->
::: {.slide title="FLOP, Bayt ve Aritmetik Yoğunluk Sayımı"}

<!--en:de2b3858-->
[Aritmetik Yoğunluk]{.kicker}

<!--en:38e385eb-->
- **Donanım uçurumu:** DRAM üzerinden $1\text{ B}$ taşımak $1/\beta \approx 1\text{ ps}$ sürerken Tensor Core birimleri o pikosaniyede $P/\beta \approx 164\text{ FLOPs}$ yürütebilir.

<!--en:0e1eaa35-->
- **Eleman bazlı kıyaslama ($y_i = x_i + 1$):** `bf16` içinde $2\text{ B}$ okuyup $2\text{ B}$ yazarken eleman başına $1\text{ FLOP}$ yapar ve her boyutta $I = 0.25\text{ FLOP/B}$ verir.

<!--en:20fbc4d8-->
::: {.slide title="Doğrusal Katman Matris Çarpımının Aritmetik Yoğunluğu"}

<!--en:d03bbf68-->
[Matris Çarpımı]{.kicker}

<!--en:55680adb-->
- **En küçük boyut belirleyicidir:** Yığın belirteçleri $B$, girdi genişliği $D$ veya çıktı genişliği $F$ arasından hangisi en küçükse veri yeniden kullanımında darboğazı o oluşturur.

<!--en:3e19d291-->
- **Ağırlıkların yığın boyunca yeniden kullanımı:** $B \ll D, F$ olduğunda $\mathbf{W}$ matrisini getirmek ($bDF$ bayt) DRAM trafiğine egemen olur ve her ağırlık $B$ yığın satırının tamamında yeniden kullanılır.

<!--en:25f52557-->
::: {.slide title="Tek Bir GPT Katmanı Yoğunlukta 1000 Katlık Aralığa Yayılır"}

<!--en:6644cf3b-->
[Eğitim ve Kod Çözme]{.kicker}

<!--en:21d67f0d-->
- **Tek belirteçli kod çözme ($B = 1$):** Tek kullanım için $8.4\text{ MB}$ ağırlık akıtır ($I \approx 1.0\text{ FLOP/B}$, derinden bant genişliği sınırlıdır).

<!--en:288741ad-->
- **Yığınlı kod çözme ($B = 64$):** Ağırlıkları $64$ akış boyunca yeniden kullanarak ($I \approx 60\text{ FLOP/B}$) aynı adım süresinde iş hacmini $\sim 60\times$ artırır.

<!--en:607f77ec-->
- **Eğitim ($B = 8{,}192$):** Katman genişliği $D = 2048$ en küçük boyut haline gelir ($I \approx 910 \gg I^* = 164$) ve Tensor Core birimlerini doyurur.

<!--en:55d8f406-->
::: {.slide title="Çatı Çizgisi Sınırı ve Sırt Noktası"}

<!--en:eacee862-->
[Çatı Çizgisi Modeli]{.kicker}

<!--en:119ec426-->
- Aritmetik yoğunluğu $I$ olan bir işlem ne belleğin işlenenleri ulaştırdığından ($I\beta$) ne de hesaplama birimlerinin aritmetik yürüttüğünden ($P$) daha hızlı çalışabilir:
  $$\textrm{Throughput} \;\leq\; \min(P,\; I \beta)$$

<!--en:8bb7fee2-->
- **Sırtın altında ($I < I^*$):** Çekirdek **bant genişliği sınırlıdır**; aritmetik birimler DRAM bekler, bu yüzden yüklenmiş yazmaçlara ek matematik kaynaştırmak neredeyse bedavadır.

<!--en:f3d74edc-->
- **Sırtın üzerinde ($I > I^*$):** Çekirdek **hesaplama sınırlıdır**; aritmetik birimler doymuştur ve yalnızca daha hızlı sayı biçimleri veya daha az FLOP yardımcı olur.

<!--en:a5c4d808-->
::: {.slide title="RTX 4090 Üzerinde Sırt Noktası: bf16 Biçiminde 164 FLOP/Bayt"}

<!--en:f6875d79-->
[Donanım Eşikleri]{.kicker}

<!--en:60d2d297-->
**Sırt noktası** $I^* = P/\beta$, tepe hesaplama iş hacmine ulaşmak için gereken en düşük aritmetik yoğunluktur:

<!--en:dd156e83-->
- **Veri merkezi hızlandırıcılarının sırt noktaları daha da yüksektir:** Bir H100 üzerinde ($P = 989\text{ TFLOP/s}$, $\beta = 3.35\text{ TB/s}$), Tensor Core FLOP/s hızı HBM bant genişliğinden daha hızlı ölçeklendiği için $I^* \approx 295\text{ FLOP/byte}$ olur.

<!--en:7e57fa08-->
- **Kare matris çarpımı (`bf16` içinde $B = D = F = n$):** $I = \frac{2n^3}{2(3n^2)} = \frac{n}{3}$ olduğundan çatı çizgisi modeli kare çarpımların $n \gtrsim 3 I^* \approx 500$ değerinden itibaren hesaplama sınırlı hale geleceğini öngörür.

<!--en:5ff51373-->
- **Önbellek uyarısı:** Burada $\beta$ yonga dışı DRAM bant genişliğidir; yonga üstü $72\text{ MB}$ L2 önbelleğinde kalabilecek kadar küçük işlenenler DRAM bant genişliği çatısını aşabilir.

<!--en:bb9e2b45-->
::: {.slide title="Eşzamansız Sevk ve GPU Süre Ölçümü Tuzağı"}

<!--en:1dd824ef-->
[Doğru Kıyaslama]{.kicker}

<!--en:d1b9b025-->
- **Eşzamansız yürütme:** Python, çekirdek tanımlayıcılarını GPU sürücü kuyruğuna ekler ve GPU arkadan çalışırken hemen bir sonraki Python deyimine geçer.

<!--en:3352965d-->
- **Saf zamanlayıcılar neden yanıltır:** Eşzamanlanmamış bir çekirdek çağrısının etrafında `time.perf_counter()` başlatıp durdurmak GPU yürütme süresi $t_{\textrm{dev}}$ değerini değil yalnızca CPU kuyruğa ekleme süresi $h$ ($\sim 10\,\mu\text{s}$) değerini ölçer.

<!--en:fd25c35b-->
::: {.slide title="Gizli Ana Bilgisayar-Aygıt Engelleri Yürütmeyi Serileştirir"}

<!--en:c3c23369-->
[Eşzamanlama Tehlikeleri]{.kicker}

<!--en:bbf5afdb-->
Python, GPU üzerinde yaşayan bir tensör değerini istediğinde ana bilgisayar kuyruktaki tüm çekirdekler bitene kadar bloke olur; bu durum aygıttan ana bilgisayara $\sigma$ aktarım gecikmesi ekler ve ana bilgisayar–aygıt örtüşmesini yok eder:

<!--en:d1756fd0-->
**Eğitim döngülerindeki gizli engeller:** `float(loss)`, `loss.item()`, `print(x)`, `if loss < 0.1:` ana bilgisayar dallanmaları ve veriye bağımlı şekiller (`x[x > 0]`). Ölçütleri daima GPU üzerinde biriktirin ve yalnızca günlükleme aralıklarında eşzamanlayın.

<!--en:5e830498-->
::: {.slide title="Isınma ve Engellerle Doğru Kıyaslama"}

<!--en:40595b68-->
[Kıyaslama Disiplini]{.kicker}

<!--en:25919570-->
- `d2l.Benchmark` önce JIT derlemesini, cuBLAS tutamacı oluşturmayı ve çekirdek yüklemeyi emmek için **ısınma yinelemeleri** çalıştırır.

<!--en:9ce867ea-->
- Ardından `repeats` çağrı boyunca saati başlatmadan ve durdurmadan önce açık **aygıt engelleri** koyar.

<!--en:7019f73f-->
- **Doğrulama ($4096 \times 4096$ `bf16` matris çarpımı):** Yoğunluk $I = 4096/3 \approx 1365 \gg 164$ olduğundan çatı çizgisi $2 \cdot 4096^3 / P \approx 0.83\text{ ms}$ öngörür ve ölçümle $\sim 10\%$ içinde örtüşür.

<!--en:a49884c2-->
::: {.slide title="Sırt Noktasını Geçme: Tek Bir Matris İki Çatıya da Ulaşır"}

<!--en:d1125891-->
[Bant Genişliği ve Hesaplama Çatısı]{.kicker}

<!--en:3ce085b6-->
$B$ aktivasyon satırını $16384 \times 16384$ boyutlu bir `bfloat16` ağırlık matrisiyle ($512\text{ MiB}$) çarpmak $I \approx B$ yoğunluğunu verir ve $B = 128$ ile $B = 256$ arasında $I^* = 164$ sırt noktasını geçer:

<!--en:622ad622-->
$B = 1$ ile $B = 128$ arasında $128\times$ daha fazla aritmetiğe karşın yürütme süresi $0.6\text{ ms}$ yakınında ($\sim 0.9\text{ TB/s}$ hızda $512\text{ MiB}$ akıtma süresi) düz kalır; $B = 256$ üzerinde ise süre hesaplama çatısı boyunca $B$ ile doğrusal büyür.

<!--en:8ace8f34-->
::: {.slide title="Eleman Bazlı Çekirdekler Bant Genişliği Çatısında Çalışır"}

<!--en:1210151a-->
[Bant Genişliği Sınırlı Rejim]{.kicker}

<!--en:a878f070-->
$8192 \times 8192$ boyutlu bir `float32` matrisi ($256\text{ MiB}$) üzerinde tekli işlemlerin (`x + 1`, `x * 1.5`, `sin(x)`, `sigmoid(x)`) her biri $256\text{ MiB}$ okur ve $256\text{ MiB}$ yazar (toplam $512\text{ MiB}$ veya $1.008\text{ TB/s}$ hızda $0.53\text{ ms}$):

<!--en:3011fd20-->
- **Bant genişliği çatısı altında aritmetik bedavadır:** $I \le 1 \ll 82\text{ FLOP/byte}$ olduğundan aşkın işlemler (`sin`, `sigmoid`) basit toplamayla bire bir aynı $\sim 0.6\text{ ms}$ ($\sim 0.9\text{ TB/s}$) süreyi alır.

<!--en:752373a8-->
::: {.slide title="Hevesli Eleman Bazlı Zincirler Bellek Trafiğini Katlar"}

<!--en:fbe7a6e9-->
[Kaynaştırılmamış Zincirler]{.kicker}

<!--en:eaeac70e-->
Hevesli yürütmede 8 işlemlik GELU yaklaşıklaması `gelu_ish` içindeki her işlem, girdilerini DRAM üzerinden okuyup çıktısını DRAM üzerine geri yazan ayrı bir çekirdek başlatır:

<!--en:c512ce43-->
Altı tekli işlem $6 \times 2 = 12$ tensör ve iki ikili işlem $2 \times 3 = 6$ tensör taşır (`x + 1` için $2$ iken burada $18$ dizi aktarımı); bu da bir derleyici onu tek bir çekirdekte kaynaştırana dek (§{sec_compilation}) hevesli zinciri **$8\text{--}9\times$ daha yavaş** kılar.

<!--en:e07742ae-->
::: {.slide title="Küçük Matris Çarpımları Çatı Çizgisinin Çok Altında Kalır"}

<!--en:a570da7c-->
[Boyut Taraması]{.kicker}

<!--en:0ca3d57e-->
- Kare `bfloat16` çarpımlarını $n = 256$ ile $8192$ arasında taramak, hesaplama doygunluğunun kağıt üzerindeki $n \approx 500$ ($I = n/3 = 164$) eşiğinde başlayıp başlamadığını sınar.

<!--en:da8ed78c-->
- $n = 4096$ ve $8192$ boyutlarında ölçülen iş hacmi $165\text{ TFLOP/s}$ çatısına yaklaşır.

<!--en:15b862de-->
- Buna karşılık küçük $n$ değerlerinde iş hacmi çatı çizgisinin çok altına düşer ve **log–log ölçekte $3$ eğimiyle** tırmanır; bu, FLOP sayısı $2n^3$ ile ölçeklenirken çağrı başına sürenin sabit kalmasının imzasıdır.

<!--en:baeee84b-->
::: {.slide title="Küçük İşlemlere Ana Bilgisayar Sevk Gecikmesi Egemen Olur"}

<!--en:64caa0c3-->
[Ek Yük Sınırlı Rejim]{.kicker}

<!--en:9f5664f3-->
$256 \times 256$ boyutlu bir `bfloat16` tensörü üzerinde çağrı başı duvar saati süresini (`d2l.Benchmark`) gerçek GPU çekirdek yürütme süresiyle (`d2l.kernel_times`) karşılaştırmak sabit sürenin nereye gittiğini açığa çıkarır:

<!--en:9784eace-->
GPU her iki işlemi de $1\text{--}4\,\mu\text{s}$ içinde bitirir; geriye kalan $10\text{--}100\,\mu\text{s}$ ise **ana bilgisayar sevk gecikmesi $h$** (Python yorumlayıcısı, çerçeve sevk edicisi ve CUDA sürücü başlatması) süresidir. $256 \times 256$ boyutlu bir çarpım için en pahalı kısım onu isteyen Python satırıdır.

<!--en:bb99d80f-->
::: {.slide title="Üç Tabanlı Süre Sınırı ve Geçiş Dirseği" only="pytorch"}

<!--en:2fc8e397-->
[Birleşik Süre Modeli]{.kicker}

<!--en:67141a66-->
- **Baskın taban rejimi adlandırır:** Ek yük sınırlı ($h$), hesaplama sınırlı ($\textrm{FLOPs}/P$) veya bant genişliği sınırlı ($\textrm{bytes}/\beta$).

<!--en:3cab3273-->
- **Ek yük dirseği ($n^* \approx (hP/2)^{1/3}$):** Kare matris çarpımı hesaplaması $n^* \approx 1{,}000$ noktasında ana bilgisayar başlatmasını geçer (işlem başına $h \approx 13\,\mu\text{s}$).

<!--en:12741b2c-->
- **Daha hızlı GPU'lar daha geniş matrislere ihtiyaç duyar:** $14\times$ daha hızlı bir GPU, $n^*$ değerini $14^{1/3} \approx 2.4\times$ yukarı taşır.

<!--en:c08eec94-->
::: {.slide title="Üç Tabanlı Süre Sınırı ve Geçiş Dirseği" only="jax"}

<!--en:2fc8e397-2-->
[Birleşik Süre Modeli]{.kicker}

<!--en:67141a66-2-->
- **Baskın taban rejimi adlandırır:** Ek yük sınırlı ($h$), hesaplama sınırlı ($\textrm{FLOPs}/P$) veya bant genişliği sınırlı ($\textrm{bytes}/\beta$).

<!--en:9f5d1c60-->
- **Ek yük dirseği ($n^* \approx (hP/2)^{1/3}$):** Tek işlemlik sevkte ($h \approx 70\,\mu\text{s}$) kare matris çarpımı hesaplaması $n^* \approx 1{,}800$ noktasında ana bilgisayar başlatmasını geçer.

<!--en:12741b2c-2-->
- **Daha hızlı GPU'lar daha geniş matrislere ihtiyaç duyar:** $14\times$ daha hızlı bir GPU, $n^*$ değerini $14^{1/3} \approx 2.4\times$ yukarı taşır.

<!--en:dbb1d5dd-->
::: {.slide title="Üç Performans Rejimini Tanılama ve Düzeltme"}

<!--en:3b07d39f-->
[Tanı ve Çözümler]{.kicker}

<!--en:2e67c36c-->
| Rejim | Profilleyici ve süre belirtisi | Standart sistem çözümleri |

<!--en:5620b02e-->
| **Hesaplama sınırlı** | GPU $\approx 100\%$ meşgul; $I > I^*$; süre $\propto \textrm{FLOPs}$ | Daha dar hassasiyet (`bf16`/`fp8`), daha az FLOP, daha fazla GPU |

<!--en:c7a9d01d-->
| **Bant genişliği sınırlı** | GPU $\approx 100\%$ meşgul; $I < I^*$; süre $\propto \textrm{bytes}$ | Operatör kaynaştırma, daha büyük $B$ yığını, daha dar türler, yonga içi karolama |

<!--en:da23afbf-->
| **Ek yük sınırlı** | Çekirdekler arasında GPU boşta; boyuttan bağımsız süre $\approx h$ | Tüm adımı derleme, CUDA çizgesi yeniden oynatma, daha büyük yığınlar |

<!--en:62f83cfc-->
::: {.slide title="Tam Bir MLP Eğitim Adımını Tahmin Etme ve Profilleme"}

<!--en:3f240642-->
[Adım Muhasebesi]{.kicker}

<!--en:44f325a6-->
`tf32` Tensor Core birimlerini ($P = 82.6\text{ TFLOP/s}$, $I^* = 82\text{ FLOP/byte}$) kullanarak `float32` biçiminde $B = 1024$ yığını üzerinde 3 katmanlı bir MLP'nin ($4096 \to 4096 \to 4096 \to 10$) tek bir SGD adımını ele alın:

<!--en:5730e2a8-->
- **Kağıt üzeri tahmin ($2.5\text{ ms}$):** $I \approx 340 > 82$ yoğunluğunda beş büyük $1024 \times 4096 \times 4096$ matris çarpımı (2 ileri, 2 ağırlık gradyanı, 1 girdi gradyanı) $5 \times \frac{2 \cdot 1024 \cdot 4096^2}{82.6 \times 10^{12}} = 5 \times 0.42 = 2.1\text{ ms}$ ve SGD güncellemesinde $12\text{ B} \times 33.6\text{M} = 0.40\text{ GB}$ akıtmak $0.40\text{ ms}$ alır.

<!--en:967ba346-->
Profil, $2.5\text{ ms}$ kağıt üzeri tahminimizle $10\%$ içinde örtüşür: Adımın neredeyse $100\%$ kadarında GPU meşguldür ve `gemm` çekirdekleri aygıt süresinin $> 75\%$ payını oluşturur.

<!--en:d40a784f-->
::: {.slide title="Kavram Kontrolü: Çatı Çizgisi Sınırları ve Ek Yük Dirsekleri"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:ec5c0e37-->
Bir RTX 4090 üzerinde (`bfloat16` tepesi $P = 165\text{ TFLOP/s}$, bant genişliği $\beta = 1.0\text{ TB/s}$, sırt noktası $I^* = 164\text{ FLOP/byte}$, ana bilgisayar başlatması $h = 10\,\mu\text{s}$), her `bfloat16` işlemi için bağlayıcı tabanı ve en kısa süreyi tahmin edin:

<!--en:3e3c3a62-->
1. $10^8$ sayı üzerinde eleman bazlı `x + 1` toplaması ($200\text{ MB}$ okuma + $200\text{ MB}$ yazma).

<!--en:2d1090e2-->
2. Tek bir belirtece ($B = 1$) $2048 \times 2048$ doğrusal katman ($8.4\text{ MB}$ ağırlık) uygulama.

<!--en:4d5bd2c6-->
3. İki $4096 \times 4096$ matrisi çarpma ($1.37 \times 10^{11}\text{ FLOPs}$, toplam $100\text{ MB}$ trafik).

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:53873e0a-->
1. **Bant genişliği sınırlı ($I = 0.25 < 164$):** $1.0\text{ TB/s}$ hızda $4 \times 10^8\text{ B}$ taşır $\to$ **$t \ge 0.40\text{ ms}$** ($\gg h = 10\,\mu\text{s}$).

<!--en:b731650f-->
2. **Ek yük sınırlı ($h > \textrm{bytes}/\beta > \textrm{FLOPs}/P$):** $8.4\text{ MB}$ akıtmak $8.4\,\mu\text{s}$ ve hesaplama $0.05\,\mu\text{s}$ sürer; bu yüzden ana bilgisayar sevki $h$ bağlayıcı olur $\to$ **$t \ge 10\,\mu\text{s}$**.

<!--en:fa2e8759-->
3. **Hesaplama sınırlı ($I = 1365 > 164$):** $165\text{ TFLOP/s}$ hızda $1.37 \times 10^{11}\text{ FLOPs}$ $\to$ **$t \ge 0.83\text{ ms}$** ($0.10\text{ ms}$ bellek tabanına karşı).

<!--en:06869d16-->
::: {.slide title="Özet: Çatı Çizgisi ve Üç Rejim Modeli"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:1c7d1f3f-->
| Kavram / büyüklük | Formül / tanım | RTX 4090 değeri | Derin öğrenmedeki sistem rolü |

<!--en:54e5c391-->
| **Aritmetik yoğunluk ($I$)** | $\textrm{FLOPs} / \textrm{bytes moved}$ | $0.25$ (toplama işlemi) ile $> 10^3$ (GEMM) arası | Bellek açlığı çeken işlemleri aritmetiği doymuş işlemlerden ayırır |

<!--en:68af5e41-->
| **Matris çarpımı yoğunluğu ($\mathbf{X}\mathbf{W}$)** | $B \ll D, F$ için $\approx 2B/b$ | $\sim 1$ ($B=1$) ile $910$ ($B=8192$) arası | Yığınlamanın doğrusal katmanları neden hızlandırdığını açıklar |

<!--en:32ee85ff-->
| **Çatı çizgisi sınırı** | $\textrm{Throughput} \le \min(P, I\beta)$ | $P = 165\text{ TF/s}$, $\beta = 1\text{ TB/s}$ | $I$ yoğunluğunda ulaşılabilir FLOP/s için üst sınır |

<!--en:ba811457-->
| **Sırt noktası ($I^*$)** | $P / \beta$ | $164\text{ FLOP/B}$ (`bf16`), $82$ (`tf32`) | Tensor Core birimlerini doyurmak için gereken en düşük yoğunluk |

<!--en:75edda06-->
| **Üç tabanlı adım sınırı** | $t \gtrsim \max(h, \textrm{FLOPs}/P, \textrm{bytes}/\beta)$ | $h \approx 13\text{--}100\,\mu\text{s}$ | Ek yük, hesaplama ve bant genişliği sınırlı işlemleri tanılar |

<!--en:3c627904-->
| **Eşzamanlama kuralı** | Isınma + döngü dışında engel | `d2l.Benchmark`, `kernel_times` | Ana bilgisayar–aygıt serileşmesini ve yalnızca kuyruk ölçümünü önler |
