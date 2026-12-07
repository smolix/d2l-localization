<!--en:b363e5df-->
# Ortaklama

<!--en:310052b4-->
Evrişim katmanları yerel soruları ($(i, j)$ pikselinde bir kenar bulunup bulunmadığını) yanıtlarken, bir sınıflandırıcının görüntünün tamamı hakkında küresel bir soruyu yanıtlaması gerekir. Yerel öznitelik haritalarından küresel bir tahmine köprü kurmak hem geniş bir uzamsal erişim (:numref:`subsec_stride_rf`) hem de tek piksellik bir kamera titremesinin tahmini değiştirmemesi için küçük uzamsal kaymalara karşı dayanıklılık gerektirir.

<!--en:35e7fd65-->
Bir *ortaklama katmanı*, öğrenilebilir parametre eklemeden her iki amaca da hizmet eder: her kanal üzerinde bağımsız olarak bir pencere kaydırır ve her yamayı *en büyük* değeriyle veya *ortalamasıyla* özetler. Küçük bir blok üzerindeki en büyük değer, tepe tepki o bloğun içinde kaldığı sürece değişmediğinden, yerel ortaklama küçük kaymalara karşı *tolerans* sağlarken tüm öznitelik haritası üzerindeki *küresel ortaklama*, uzamsal koordinatları kanal bazında tek bir vektöre indirger.

<!--en:70a2ce9e-->
## Maksimum Ortaklama ve Ortalama Ortaklama

<!--en:96f50ea3-->
Bir evrişim katmanı gibi ortaklama operatörü de girdisi üzerinde sabit şekilli bir pencereyi (ortaklama penceresi) kaydırır ve her konumda tek bir skaler çıktı hesaplar. Ancak evrişimden farklı olarak ortaklama katmanının öğrenilebilir çekirdek ağırlıkları yoktur: pencerenin içindeki elemanlara sabit ve deterministik bir indirgeme uygular. *Maksimum ortaklama* penceredeki en büyük elemanı döndürürken, *ortalama ortaklama* bunların aritmetik ortalamasını döndürür.

<!--en:aacb14ad-->
![$2\times 2$ ortaklama penceresi şekliyle maksimum ortaklama. Gölgeli kısımlar ilk çıktı elemanını ve bu çıktının hesabında kullanılan girdi tensörü elemanlarını gösterir: $\max(0, 1, 3, 4)=4$.](../img/pooling.svg)

<!--en:e1debe05-->
:numref:`fig_pooling` içinde $2\times2$ boyutunda bir pencere, $3\times3$ boyutundaki bir girdi üzerinde adım aralığı 1 ile soldan sağa ve yukarıdan aşağıya doğru kayar. Pencere her eksen boyunca iki konuma sığdığından çıktı $2\times2$ şeklindedir ve elemanları her pencerenin en büyük değeriyle verilir:

<!--en:0b6c9c44-->
Dokuz girdi elemanından beşinin (0, 1, 2, 3 ve 6) hiçbir pencerenin en büyük değeri olmadığına dikkat edin. Maksimum ortaklama her pencerede yalnızca kazanan elemana bağlı olduğundan, bu elemanları küçük miktarda değiştirmek çıktıyı hiç etkilemez. Aynı kayan pencere yapısı herhangi bir $k_\textrm{h} \times k_\textrm{w}$ ortaklama penceresine doğrudan genelleşir.

<!--en:a0a332c0-->
Aşağıda `pool2d` içinde iki boyutlu ortaklama için ileri yayılımı gerçekleştiriyoruz. İç içe döngüsü, ağırlıklı iç çarpımı `max` veya `mean` ile değiştirerek :numref:`sec_conv_layer` içindeki `corr2d` fonksiyonunu yansıtır. Hemen ardından alt örneklemeyi inceleyebilmek için bir `stride` argümanı da ekliyoruz.

<!--en:1969ade8-->
`pool2d` fonksiyonunu :numref:`fig_pooling` içindeki $3\times3$ tensörü üzerinde sınamak, maksimum ortaklamanın 4, 5, 7 ve 8 sonuçlarını ürettiğini doğrular.

<!--en:37f39316-->
Aynı girdi üzerinde ortalama ortaklamaya geçmek dört pencere ortalamasını döndürür: 2, 3, 5 ve 6.

<!--en:058c2abb-->
## Küçük Kaymalara Tolerans

<!--en:f35d56eb-->
Ortaklama tam olarak ne kadar uzamsal kaymayı soğurabilir? Mümkün olan en basit kurulumu sınayalım. Adım aralığı 2 olan bir $2\times2$ ortaklama katmanı, girdisini örtüşmeyen $2\times2$ bloklara böler ve her bloğu tek bir değerle özetler. Değeri 1 olan tek bir sıfır dışı tepki içeren (yalıtılmış bir kenarda ateşlenen bir kenar algılayıcı gibi) $4\times4$ boyutunda bir öznitelik haritası düşünün ve bu tepkiyi 1. satır boyunca her seferinde bir piksel kaydırın. Aşağıda ardışık üç sütun konumu boyunca maksimum ortaklama ve ortalama ortaklama çıktılarını karşılaştırıyoruz.

<!--en:09dd1ba4-->
Tepkiyi 0. sütundan 1. sütuna kaydırmak her iki konum da aynı $2\times2$ bloğun içine düştüğünden her iki ortaklama çıktısını da hiç değiştirmez. Bir piksel daha ileriye, 2. sütuna kaydırmak ise bir blok sınırını geçerek ortaklanmış tepkinin komşu çıktı hücresine sıçramasına yol açar. Dolayısıyla tek piksellik yatay bir kayma, tepki kendi bloğu içinde kaldığında (tüm başlangıç sütunlarının yarısında) soğurulur, aksi halde çıktıyı bir konum kaydırır. Bu nedenle yerel ortaklama bir gösterimi belirli küçük kaymalara karşı tam değişmez değil, *toleranslı* kılar. :numref:`fig_pooling_shift`, dört sütun konumunun tamamı boyunca maksimum ortaklama çıktılarını gösterir.

<!--en:2d8be369-->
![$4\times4$ öznitelik haritasının dört sütunu boyunca hareket ettirilen tek bir tepki (üst satır), adım aralığı 2 ile $2\times2$ maksimum ortaklama haritası (orta satır) ve küresel en büyük değeri (alt satır). Kalın çizgiler ortaklama bloklarını işaretler. Ortaklanmış tepki, sinyal kendi bloğu içinde kaldığı sürece yerinde kalır ve bir sonrakine geçtiğinde sıçrar; küresel en büyük değer ise hiç yer değiştirmez.](../img/pooling-shift.svg)

<!--en:40e6884e-->
Maksimum ortaklama ile ortalama ortaklamanın bloğu nasıl farklı biçimde özetlediğine de dikkat edin. Maksimum ortaklama bloğun neresinde olursa olsun aktivasyonun tam gücünü (1) koruyarak, etkili biçimde özniteliğin o komşulukta bir yerde görünüp görünmediğini sorar. Ortalama ortaklama ise öznitelik dört hücreden yalnızca birini kapladığı için 0.25 çıktısını üretir; böylece özniteliğin uzamsal kaplamasını ölçer ve yalıtılmış güçlü bir tepkiyi sıfır komşularıyla seyreltir.

<!--en:7df4381e-->
Adım aralığı 2 ile alt örnekleme yapmak, bir öznitelik örnekleme sınırını geçtiğinde ince bir sinyal işleme tehlikesi de doğurur. Uç durumda, yüksek frekanslı almaşık bir $1, 0, 1, 0, \ldots$ sinyalinin her ikinci örneğini almak, tek piksellik bir kaymaya bağlı olarak ya tamamı birlerden ya da tamamı sıfırlardan oluşan bir çıktı üretir. Bir sinyal örnekleme hızının çözebileceğinden daha hızlı değiştiğinde ortaya çıkan bu bozulmaya *örtüşme bozulması* (aliasing) denir ve ortaklama ya da evrişim tabanlı olsun adım aralığı 2 olan her alt örnekleyiciyi etkiler. Alt örneklemeden önce küçük bir yumuşatma filtresi uygulamak örtüşme bozulmasını hafifletir :cite:`zhang2019making`; bu teknik aşağıdaki alıştırmalarda incelenir.

<!--en:42aa14cd-->
Tarihsel olarak ortaklamanın arkasındaki temel motivasyon kayma toleransıydı. Fukushima'nın Neocognitron modeli :cite:`Fukushima.1980`, öznitelik algılayan her hücre katmanını, yerel bir komşulukta bir öznitelik nerede belirirse belirsin ateşlenen ortaklama benzeri hücrelerle eşleştirmişti. Maksimum ortaklamanın erken bir sürümü konuşma tanımada ortaya çıktı :cite:`Yamaguchi.Sakamoto.Akabane.ea.1990` ve daha sonra hesaplamalı sinirbilimde görsel korteksteki hiyerarşik kanıt toplamanın bir modeli olarak önerildi :cite:`Riesenhuber.Poggio.1999`.

<!--en:0c7ed5da-->
## Küresel Ortaklama

<!--en:81a09bc1-->
Peki bir görüntünün *herhangi bir yerinde* Waldo'nun görünüp görünmediğini sorarken :numref:`sec_why-conv` içinde arzuladığımız tam öteleme değişmezliğine ne oldu? Az önce gördüğümüz gibi küçük, sabit bir pencere bunu garanti edemez. Ortaklama penceresini her öznitelik haritasının uzamsal yayılımının *tamamını* kaplayacak biçimde genişletmek ise bunu sağlayabilir: tüm uzamsal konumlar üzerindeki en büyük değer veya ortalama, tepki nerede durursa dursun bire bir aynı skaleri üretir (:numref:`fig_pooling_shift` alt satırı). Bu işleme *küresel ortaklama* adı verilir ve her kanalı tek bir sayıya indirger.

<!--en:b33d7dbc-->
Ancak tam bir CNN içinde küresel ortaklama, yalnızca görüntü sınırlarından uzakta tam ötelemeye eşdeğişimli olan sıfır dolgulu evrişim katmanlarının üzerinde yer alır (:numref:`sec_why-conv`). :numref:`subsec_padding_values` içinde gördüğümüz üzere, bir iç piksel $3 \times 3$ boyutundaki bir çekirdeğin dokuz penceresinin tamamına katılırken bir sınır pikseli yalnızca altısına (ve bir köşe pikseli dördüne) katılır; bu nedenle yalıtılmış bir tepki üzerindeki küresel en büyük değer sütunlar boyunca sabit kalsa da bir öznitelik dolgulu sınıra kaydığında küresel ortalama düşer. Dolayısıyla küresel ortaklamayla sonlanan adım aralığı 1 evrişim dizilimleri, belirgin içeriği sınırlardan uzakta tutan kaymalara karşı tam değişmez, diğer durumlarda ise yaklaşık değişmezdir. Adım aralıklı katmanlar bu garantiyi zayıflatır: yukarıda karşılaştığımız örtüşme bozulması nedeniyle değişmezlik artık yalnızca adım aralıklarının çarpımının bir katı kadar olan kaymalar için kesindir.

<!--en:89e11729-->
:numref:`chap_modern_cnn` kapsamındaki modern mimarilerde ortaklamanın iki rolü çoğunlukla birbirinden ayrılır. Ara katmanlardaki uzamsal alt örnekleme genellikle sabit bir en büyük değere veya ortalamaya bağlı kalmak yerine her pencereyi nasıl ağırlıklandıracağını öğrenen adım aralığı 2 evrişimlerle gerçekleştirilirken, ağ son doğrusal sınıflandırıcıdan önce *küresel ortalama ortaklama* :cite:`Lin.Chen.Yan.2013` ile sonlanır. Bir sonraki bölümde kuracağımız klasik mimari olan LeNet, bu iki geleneğin de öncesine dayanır.

<!--en:c93fd141-->
## Dolgu ve Adım Aralığı

<!--en:033a3b60-->
Ortaklama, uzamsal ızgaralar üzerinde bir pencereyi evrişimle bire bir aynı biçimde kaydırdığından, derin öğrenme çerçeveleri ortaklama katmanlarını aynı pencere şekli, dolgu ve adım aralığı argümanlarıyla parametrelendirir ve çıktı şekli :numref:`sec_padding` içindeki özdeş formüle uyar: $n$ uzunluğundaki bir eksenin her iki tarafına $p$ piksel dolgu ekleyip pencere boyutu $k$ ve adım aralığı $s$ kullanmak, o eksen boyunca $\lfloor(n+2p-k)/s\rfloor+1$ çıktı üretir. Aradaki tek ince fark, dolgulanmış sınırı hangi *değerin* doldurduğudur. Bu davranışları yerleşik ortaklama katmanlarıyla göstermek için önce elemanları 0 ile 15 arasında değişen tek bir $4\times4$ öznitelik haritası tutan dört boyutlu bir tensör oluşturuyoruz.

<!--en:7f76be93-->
Ortaklama genellikle örtüşmeyen bölgeleri özetlemek için kullanıldığından, çoğu çerçeve pencerelerin girdiyi örtüşmeden döşemesi için adım aralığını varsayılan olarak ortaklama penceresi boyutuna eşitler. $4\times4$ girdimiz üzerinde adım aralığı 3 olan bir $3\times3$ pencere yalnızca bir kez sığar ve sol üstteki $3\times3$ bloğun en büyük değerini (10) döndürür. Ortaklamanın öğrenilebilir ağırlığı olmadığından katman parametre ilklemesi gerektirmez.

<!--en:0a4a16a1-->
Bununla birlikte `nnx.max_pool` fonksiyonu varsayılan olarak adım aralığı 1 kullanır; bu nedenle `strides` argümanını açıkça geçiriyoruz.

<!--en:adf5335d-->
Örtüşen pencereler veya açık dolgu istediğimizde bu varsayılanları geçersiz kılabiliriz. Dolguyu 1 ve adım aralığını 2 olarak ayarlamak hem yükseklik hem de genişlik boyunca $\lfloor(4+2-3)/2\rfloor+1 = 2$ boyutunda bir çıktı üretir.

<!--en:0bb2fdd0-->
Bir ortaklama katmanının dolgulanmış sınırını hangi değer doldurmalıdır? Evrişimde sıfır doğal etkisiz elemandır, çünkü sıfırla çarpmak ağırlıklı toplama hiçbir katkıda bulunmaz. Maksimum ortaklamada ise etkisiz eleman $-\infty$ değeridir: dolgulanmış hücreler gerçek bir aktivasyonu hiçbir zaman geçemez ve böylece her çıktının kendi penceresi içindeki gerçek girdi elemanları üzerindeki en büyük değere eşit olması sağlanır. Yukarıdaki örneğimizde pencereler gerçek $\{0, 1\}$ ile $\{1, 2, 3\}$ satır ve sütunlarını kaplayarak 5, 7, 13 ve 15 değerlerini üretir. $-\infty$ ile dolgulamak aynı zamanda *değer* bakımından ötelemeye eşdeğişimi de korur: her girdi elemanına bir sabit eklemek, ortaklanmış her çıktıyı tam olarak aynı sabit kadar kaydırır. Bunu tüm elemanları kesin negatif olan `X - 16` üzerinde doğrulayabiliriz.

<!--en:728b7c1d-->
Beklendiği gibi her çıktı tam 16 azalır. Katman bunun yerine sıfırlarla dolgulama yapsaydı sınıra değen üç pencere 0 döndürecek ve yalnızca 0 tüm negatif girdilerden büyük olduğu için sonucu bozacaktı.

<!--en:c490c62c-->
Ortalama ortaklamanın buna benzer bir etkisiz sabiti yoktur. Dolgulanmış sıfırları paydaya katmak sınır ortalamalarını 0 yönünde saptırır; daha temiz alternatif, yalnızca her pencerenin içine düşen gerçek girdi elemanlarının sayısına bölmektir.

<!--en:4a3217eb-->
Buradaki ortalama ortaklama varsayılan olarak dolgulanmış sıfırları hesaba katar (`count_include_pad=True`); `count_include_pad=False` ise yalnızca gerçek elemanların ortalamasını alır.

<!--en:70d6b165-->
`padding='same'` ile kullanılan `tf.keras.layers.AvgPool2D`, her pencerenin altındaki yalnızca gerçek elemanların ortalamasını alır.

<!--en:ec7f4e81-->
## Çoklu Kanallar

<!--en:f45817df-->
Bir evrişim katmanı tüm girdi kanalları üzerinden toplama yaparak kanallar arasındaki bilgiyi karıştırırken (:numref:`sec_channels`), bir ortaklama katmanı her kanal üzerinde bağımsız olarak çalışır. Sonuç olarak çıktı her zaman girdiyle bire bir aynı kanal sayısına sahiptir. Bu davranışı doğrulamak için `X` ve `X + 1` tensörlerini kanal ekseni boyunca birleştirerek iki kanallı bir tensör oluşturuyoruz.

<!--en:179c9726-->
Önceki ortaklama işlemimizi (dolgu 1, adım aralığı 2) uygulamak iki çıktı kanalı üretir: birincisi 5, 7, 13 ve 15 değerlerini yeniden üretirken, ikincisi aynı değerlerin 1 artırılmış halini döndürür.

<!--en:1fddc623-->
Sonuç kanallar sonda düzenindedir; dolayısıyla iki kanal son eksende yan yana görünür.

<!--en:ef68dcb8-->
Ortaklamanın öğrenilebilir ağırlığı olmadığından kendi başına hiçbir örüntü keşfetmez; yalnızca kendisinden önceki evrişim katmanlarının algıladığı öznitelikleri özetleyebilir. Evrişimler, dolgu, adım aralığı, genişletme, çok kanallı öznitelik haritaları ve ortaklama elimizde olduğuna göre, artık eksiksiz bir evrişimli sinir ağını kurup eğitmek ve önceki MLP'lerimizle doğrudan karşılaştırmak için gereken tüm yapı taşlarına sahibiz.

<!--en:30ac03ff-->
## Özet

<!--en:dd1d2041-->
Ortaklama katmanları bir girdi öznitelik haritasının her uzamsal penceresini en büyük değeriyle veya ortalamasıyla özetler. Hiçbir öğrenilebilir parametre eklemez, her kanalı bağımsız olarak işler ve evrişimlerle bire bir aynı dolgu ve adım aralığı çıktı şekli kurallarını izler; maksimum ortaklama dolgulanmış konumların en büyük değeri hiçbir zaman etkilememesi için sınırları $-\infty$ ile dolgular. Adım aralığı 2 olan bir $2\times2$ ortaklama katmanı uzamsal çözünürlüğü her eksen boyunca yarıya indirir ve bir bloğun içinde kalan küçük kaymaları soğurur, ancak bir tepki blok sınırını geçtiğinde yine sıçrar. Maksimum ortaklama bir komşuluktaki tepe aktivasyonu korurken, ortalama ortaklama yalıtılmış tepe değerleri pencere geneline yayarak seyreltir. Son olarak küresel ortaklama her öznitelik haritasının tamamını tek bir skalere indirger. Adım aralığı 1 olan katmanların üzerinde bu işlem iç bölgelerdeki örüntüler için tam öteleme değişmezliği (ve dolgulu sınırların yakınında yaklaşık değişmezlik) sağlar; adım aralıklı katmanlarla birlikte ise değişmezlik yalnızca adım aralıklarının çarpımının bir katı kadar olan kaymalar için kesindir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:2a8148cd-->
1. **Ortaklama alternatifleri.**
    1. Ayrı bir en küçük ortaklama katmanına ihtiyacımız var mı, yoksa bu işlem bu bölümde zaten yer alan bir işlem aracılığıyla ifade edilebilir mi?
    1. $\tau > 0$ sıcaklığına sahip *softmax ortaklaması*, $x_1, \ldots, x_m$ pencere elemanlarını bunların softmax ağırlıklı ortalamasıyla değiştirir:
       $$\sum_{i=1}^m x_i \frac{\exp(x_i / \tau)}{\sum_{j=1}^m \exp(x_j / \tau)}.$$
       $\tau \to 0$ ve $\tau \to \infty$ iken limitlerini bulun. Softmax ortaklamasının maksimum ortaklamaya kıyasla eklediği bir maliyeti belirtin.

<!--en:726decd1-->
2. **Örtüşme bozulması ve bulanık ortaklama.** Saf adım aralığı 2 alt örneklemesi girdisinin her ikinci elemanını tutar. Frekansı girdi örneği başına devir cinsinden ölçün; böylece tek boyutlu $(1, 0, 1, 0, 1, 0)$ ve $(0, 1, 0, 1, 0, 1)$ sinyallerinin her ikisi de $\tfrac{1}{2}$ frekansına sahip olur.
    1. Aralarında bir konumluk kayma farkı bulunan bu iki sinyale saf adım aralığı 2 alt örneklemesini uygulayın ve iki çıktıyı karşılaştırın. Bu davranışa neden *örtüşme bozulması* denir?
    1. Adım aralığı 2 olan bir alt örnekleyici hangi girdi frekanslarını aslına sadık biçimde temsil edebilir?
    1. Bulanık ortaklama :cite:`zhang2019making`, alt örneklemeden önce küçük bir ortalama alma filtresi uygulayarak örtüşme bozulmasını dengeler. İki elemanlı $(\tfrac{1}{2}, \tfrac{1}{2})$ kutu filtresine sahip bulanık ortaklamanın yukarıdaki iki sinyal üzerinde ne hesapladığını bulun. Bu işlem, bu bölümdeki hangi ortaklama işlemiyle çakışır?

<!--en:786ccf6e-->
3. [code] **Maksimum ortaklamanın geri geçişi.** $k_\textrm{h} \times k_\textrm{w}$ boyutunda bir pencere ve pencere boyutuna eşit adım aralığı için iki boyutlu maksimum ortaklamanın girdisine göre gradyanını türetin ve otomatik türev kullanmadan gerçekleştirin. Küçük bir rastgele tensör üzerinde sonucu, otomatik türevin bu bölümdeki yerleşik maksimum ortaklama işlemi üzerinden hesapladığı gradyanla $10^{-4}$ değerinin altında bağıl hatayla doğrulayın.

    *Stanford CS231n,
    [Ödev 2](https://cs231n.github.io/assignments2024/assignment2/),
    ConvolutionalNetworks not defteri, saf maksimum ortaklama geri geçişi bölümünden uyarlanmıştır.*

<!--en:aa5dc1e5-->
4. **ReLU aracılığıyla maksimum ortaklama.** ● Evrişim doğrusaldır; dolayısıyla tek başına en büyük değeri hesaplayamaz.
    1. Yalnızca afin işlemler ve $\textrm{ReLU}(x) = \max(0, x)$ kullanarak $\max(a, b)$ değerini ifade edin.
    1. Bunu kullanarak maksimum ortaklamayı üst üste dizilmiş evrişim ve ReLU katmanları olarak gerçekleştirin.
    1. Kurduğunuz yapının $2 \times 2$ pencere ve $3 \times 3$ pencere için katman başına kullandığı kanal sayısını ve ReLU katmanı sayısını bulun. ReLU katmanlarının sayısı penceredeki eleman sayısıyla nasıl büyür?

<!--en:ca3b0d45-->
[Tartışmalar](https://d2l.discourse.group/t/71)

<!--en:a34e1b18-->
[Tartışmalar](https://d2l.discourse.group/t/72)

<!--en:886c76c6-->
[Tartışmalar](https://d2l.discourse.group/t/274)

<!--en:427755e2-->
[Tartışmalar](https://d2l.discourse.group/t/17999)

<!--en:a8baa677-->
Ortaklama Katmanları<br>**azami ve ortalama ortaklama · yerel kayma toleransı · örtüşme bozulması · küresel ortaklama · −∞ ile dolgulama**

<!--en:a65bc89b-->
::: {.slide title="Eşdeğişimli Öznitelik Haritaları Neden Uzamsal Toplamaya İhtiyaç Duyar?"}

<!--en:3c60aaa5-->
[Motivasyon ve Kayma Duyarlılığı Sorunu]{.kicker}

<!--en:e1508917-->
- **Eşdeğişim piksele duyarlıdır:** Bir girdi görüntüsünü 1 piksel kaydırmak, her öznitelik haritasındaki her kenar aktivasyonunu 1 piksel kaydırır.

<!--en:b71ac0b2-->
- **Tolerans ve alt örnekleme:** Sınıflandırıcılar yerel kayma kararlılığına ve aşamalı uzamsal kabalaştırmaya ihtiyaç duyar.

<!--en:222e735f-->
- **Parametresiz ortaklama:** Kanal başına her $k \times k$ yamayı **en büyük değeri** veya **ortalaması** ile özetler ($0$ öğrenilebilir ağırlık).

<!--en:471a5a3b-->
::: {.slide title="Maksimum Ortaklama ve Ortalama Ortaklama"}

<!--en:9a9125e4-->
[Deterministik Kayan Pencere İndirgemeleri]{.kicker}

<!--en:9387a0db-->
$k_\textrm{h} \times k_\textrm{w}$ boyutunda bir ortaklama penceresi girdi ızgarası üzerinde tıpkı `corr2d` gibi kayar, ancak ağırlıklı iç çarpım yerine sabit bir indirgeme (`max` veya `mean`) uygular:

<!--en:97bd32d4-->
- **$3 \times 3$ girdi üzerinde $2 \times 2$ maksimum ortaklama ($s=1$):**
  $\max(0,1,3,4) = 4$, $\max(1,2,4,5) = 5$, $\max(3,4,6,7) = 7$, $\max(4,5,7,8) = 8$.

<!--en:cc6074fe-->
- **Geriye yayılımda gradyan yönlendirme:** Maksimum ortaklama üst katmandan gelen gradyanın %100'ünü her penceredeki tek kazanan elemana yönlendirirken, ortalama ortaklama bunu eşit böler ($1 / (k_\textrm{h} k_\textrm{w})$).

<!--en:2869a7aa-->
::: {.slide title="2B Ortaklamayı Sıfırdan Gerçekleştirme"}

<!--en:819c2547-->
[Çekirdek İç Çarpımını En Büyük Değer veya Ortalamayla Değiştirme]{.kicker}

<!--en:cffee92f-->
`pool2d` fonksiyonu `corr2d` yapısını yansıtarak sol üst köşeyi `stride` kadar ilerletir ve her $k_\textrm{h} \times k_\textrm{w}$ penceresini `.max()` veya `.mean()` ile indirger:

<!--en:ef77fef7-->
::: {.slide title="Maksimum Ortaklama ile Ortalama Ortaklama Çıktılarını Karşılaştırma"}

<!--en:44bb56d5-->
[Tepe Aktivasyonu Koruma ve Uzamsal Ortalama Alma]{.kicker}

<!--en:6861c156-->
::: {.slide title="Hareket Eden Bir Dürtü Üzerinde Kayma Toleransını Sınama"}

<!--en:97844879-->
[Adım Aralığı 2 Olan 2×2 Ortaklamanın 1 Piksellik Kaymalara Tepkisi]{.kicker}

<!--en:dc8e9cf4-->
- **Blok içi soğurma ($j=0 \to 1$):** Çıktı $100\%$ oranında değişmeden kalır.

<!--en:91f16320-->
- **Sınır aşırı sıçrama ($j=1 \to 2$):** Tepe değer sağdaki $2 \times 2$ bloğa girer.

<!--en:3f1cb0f0-->
::: {.slide title="Yerel Kayma Toleransı ve Küresel Değişmezlik"}

<!--en:8531bc94-->
[Yerel Ortaklama 1 Piksellik Kaymaların Yarısını Neden Soğurur?]{.kicker}

<!--en:f5e5c8dc-->
Dürtüyü $4 \times 4$ ızgaranın dört sütunu boyunca izlemek, adım aralığı 2 olan yerel $2 \times 2$ ortaklamayı (orta satır) tüm ızgara üzerindeki küresel ortaklamayla (alt satır) karşılaştırır:

<!--en:bb265c92-->
- **Yerel ortaklama ($k \times k$, adım aralığı $k$):** Tepe değer bloğunun en sağ sütununda oturmadığı sürece 1 piksellik yatay kaymayı soğurur; bu da başlangıç sütunlarının $(k - 1)/k$ kadarıdır ($k = 2$ için $50\%$, $k = 3$ için $67\%$).

<!--en:2aaeb04a-->
- **Azami ve ortalama sinyal gücü:** Maksimum ortaklama bloğun her yerinde tam dürtü genliğini ($1.0$) korurken (*"Öznitelik ortaya çıktı mı?"*), ortalama ortaklama yalıtılmış bir tepkiyi $1/k^2 = 0.25$ oranında seyreltir (*"Bloğun ne kadarını kapladı?"*).

<!--en:e0e8ce9f-->
::: {.slide title="Sinyal İşleme Tuzağı: Alt Örnekleme ve Örtüşme Bozulması"}

<!--en:59b20ed5-->
[Adım Aralığı 2 Alt Örneklemesi Yüksek Frekanslı Sinyalleri Neden Tersine Çevirebilir?]{.kicker}

<!--en:39119cd4-->
- **Nyquist örtüşme bozulması:** $\mathbf{x} = (1,0,1,0,1,0)$ üzerinde saf adım aralığı 2 alt örneklemesi $(1,1,1)$ çıktısını verirken, 1 piksellik $T_1 \mathbf{x} = (0,1,0,1,0,1)$ kayması çıktıyı $(0,0,0)$ olarak tersine çevirir.

<!--en:083ee9ea-->
- **BlurPool çözümü (Zhang, 2019):** Adım aralığı 2 alt örneklemesinden önce $[\tfrac{1}{2}, \tfrac{1}{2}]$ alçak geçiren kutu filtresi uygulamak (yani $2 \times 2$ AvgPool) her ikisini de $(0.5, 0.5, 0.5)$ vektörüne eşler.

<!--en:dbe2f66d-->
::: {.slide title="Küresel Ortaklama ve Sınır Çekinceleri"}

<!--en:818eee33-->
[Her Öznitelik Haritasını Tek Bir Skalere İndirgeme]{.kicker}

<!--en:97f0696b-->
- **Küresel ortaklama ($H \times W \to 1 \times 1$):** Her kanalı tek bir skalere ($c_\textrm{o}$ boyutlu vektöre) indirgeyerek yoğun başlıktaki uzamsal ağırlıkları ortadan kaldırır.

<!--en:6ec45b91-->
- **Tam iç değişmezlik:** Küresel en büyük değer, dürtü koordinatından bağımsız olarak $1$ olur.

<!--en:94f337bf-->
- **Sıfır dolgulu sınır çekincesi:** Önceki dolgulu evrişimler iç pikselleri 9 pencerede örneklerken sınırlardakileri 6 pencerede örnekler (ortalama $9/16$ karşısında $6/16$).

<!--en:27c279ca-->
::: {.slide title="Yerleşik Ortaklama Katmanları: Varsayılan Örtüşmeyen Adım Aralığı"}

<!--en:beb0ee8b-->
[Çerçeve Varsayılanları ve 4B Girdi Tensörleri]{.kicker}

<!--en:f5e29b7a-->
::: {.slide title="Ortaklama Katmanlarında Özel Dolgu ve Adım Aralığı"}

<!--en:643e4e39-->
[Evrişimlerle Bire Bir Aynı Çıktı Şekli Formülünü Kullanma]{.kicker}

<!--en:fd1bd384-->
$3 \times 3$ boyutunda bir pencere üzerinde varsayılanları `padding=1` ve `stride=2` ile geçersiz kılmak, $\lfloor (n + 2p - k)/s \rfloor + 1 = \lfloor (4 + 2 - 3)/2 \rfloor + 1 = 2 \times 2$ boyutunda bir çıktı üretir:

<!--en:c1c9ad15-->
::: {.slide title="Sistem Tuzağı: Maksimum Ortaklama Sınırları Neden −∞ ile Dolgular?"}

<!--en:07d6c6b2-->
[Etkisiz Elemanlar ve Aktivasyon Değerinde Ötelemeye Eşdeğişim]{.kicker}

<!--en:5d00534b-->
- **Etkisiz eleman $-\infty$:** Dolgulanmış sınır hücrelerinin negatif gerçek aktivasyonları hiçbir zaman geçmemesini sağlar ($\max(\mathbf{X}-16) = \max(\mathbf{X})-16$).

<!--en:0daf6482-->
- **AvgPool seçeneği:** Yalnızca gerçek piksel sayılarına bölmek için `count_include_pad=False` kullanın.

<!--en:9dcbe32a-->
::: {.slide title="Ortaklama Katmanlarında Kanal Bağımsızlığı"}

<!--en:bd620028-->
[Kanal Başına Tek Uzamsal İndirgeme, Sıfır Kanallar Arası Karışım]{.kicker}

<!--en:61d8fd10-->
::: {.slide title="Modern Evrim: Adım Aralıklı Evrişimler ve Küresel Ortalama Ortaklama"}

<!--en:603d9a1a-->
[Çağdaş Mimarilerin Alt Örneklemeyi Değişmezlikten Ayırma Biçimi]{.kicker}

<!--en:29ac716d-->
- **Ara alt örnekleme:** Modern CNN'ler (ResNet, ConvNeXt), aşamalar arasındaki sabit yerel ortaklamayı alt örnekleme ağırlıklarını öğrenen **adım aralığı 2 evrişimlerle** değiştirir.

<!--en:e4d95220-->
- **Başlık toplaması:** **Küresel Ortalama Ortaklama** ($c \times h \times w \to c$) ve tek bir doğrusal katman, çok katmanlı düzleştirilmiş yoğun başlıkların yerini alarak parametrelerin $>75\%$ kadarını azaltır.

<!--en:0e2f10cd-->
::: {.slide title="Kavram Kontrolü: Ortaklama Mekaniği ve Değişmezlik"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:ec87df8e-->
Ortaklama şekilleri, hesaplama maliyeti ve kayma toleransı anlayışınızı sınayın:

<!--en:a593fc8c-->
1. **LeNet ilk ortaklama katmanı:** $6 \times 28 \times 28$ şeklinde bir öznitelik haritası alır ve adım aralığı $2$ ile dolgu $0$ kullanarak $2 \times 2$ ortaklama uygular. Çıktı şekli, parametre sayısı ve (maksimum ortaklama için) toplam ikili karşılaştırma sayısı nedir?

<!--en:e74475df-->
2. **Kayma soğurma olasılığı:** Yalıtılmış bir tepe aktivasyon büyük bir öznitelik haritasında tekdüze rastgele bir $(i, j)$ pikselinde duruyor ve $+1$ satır ile $+1$ sütun (köşegen boyunca) kayıyor. Başlangıç konumlarının kaçta kaçı adım aralığı 3 olan bir $3 \times 3$ maksimum ortaklama katmanının çıktısını değiştirmeden bırakır?

<!--en:62ca5ac3-->
3. **En küçük ortaklamayı ve softmax ortaklamasını ifade etme:** Yalnızca maksimum ortaklama kullanarak $\min_{x \in W} x$ en küçük ortaklamasını nasıl hesaplayabilirsiniz ve $\sum_i x_i e^{x_i/\tau} / \sum_j e^{x_j/\tau}$ softmax ortaklamasının $\tau \to 0^+$ ile $\tau \to \infty$ sıcaklık limitleri hangi işlemleri geri verir?

<!--en:942b6cee-->
**Yanıtlar:**
(1) Çıktı şekli: $6 \times 14 \times 14$ ($1{,}176$ değer). Parametre sayısı: **$0$**. Karşılaştırma sayısı: 4 sayıdan oluşan her $2 \times 2$ pencere $3$ karşılaştırma gerektirir; bu da (önceki evrişim katmanındaki $117{,}600$ MAC karşısında) toplam $1{,}176 \times 3 = 3{,}528$ karşılaştırma verir.
(2) Tepe değerin $3 \times 3$ bloğu içinde kalması ancak ve ancak satırının $\{0, 1\} \pmod 3$ ve sütununun $\{0, 1\} \pmod 3$ kümesinde olmasıyla mümkündür; bu durum konumların $(2/3) \times (2/3) = 4/9 \approx 44.4\%$ kadarında gerçekleşir.
(3) $\min(\mathbf{X}) = -\max(-\mathbf{X})$. $\tau \to 0^+$ iken softmax ağırlıkları en büyük eleman üzerinde yoğunlaşır (**maksimum ortaklama**); $\tau \to \infty$ iken tüm ağırlıklar $1/m$ değerine yaklaşır (**ortalama ortaklama**).

<!--en:ba43a2dd-->
::: {.slide title="Özet ve Temel Çıkarımlar"}

<!--en:ce12e85f-->
[Alt Bölüm Sentezi]{.kicker}

<!--en:1df0d637-->
| Ortaklama Türevi | Pencere İndirgemesi | Dolgu Kuralı | Parametre ve Kanal Kuralı | Mimari Rolü |

<!--en:284410c6-->
| **Maksimum Ortaklama ($k \times k$)** | $\max_{(a,b) \in W} X_{i\cdot s+a, j\cdot s+b}$ | $-\infty$ ile dolgular | $0$ parametre; $c_\textrm{o} = c_\textrm{i}$ (kanal başına) | Tepe öznitelik aktivasyonunu korur; gradyanı kazanana yönlendirir |

<!--en:8aaeb1a1-->
| **Ortalama Ortaklama ($k \times k$)** | $\frac{1}{|W|}\sum_{(a,b) \in W} X_{i\cdot s+a, j\cdot s+b}$ | Gerçek sayıya bölünür (`count_include_pad=False`) | $0$ parametre; $c_\textrm{o} = c_\textrm{i}$ (kanal başına) | Yüksek frekanslı örtüşme bozulmasını yumuşatır; alan kaplamasını ölçer |

<!--en:9cfcc27f-->
| **Yerel Adım Aralığı $k$ Ortaklama** | Örtüşmeyen $k \times k$ karolar | Çıktı boyutu $\lfloor (n+2p-k)/k \rfloor + 1$ | Uzamsal konumları $k^2$ oranında azaltır | Eksen başına 1 piksellik kaymaların $(k-1)/k$ kadarını soğurur (yerel kayma toleransı) |

<!--en:090b3f84-->
| **Küresel Ortaklama ($H \times W$)** | Tüm $(i,j)$ üzerinde $\max$ veya $\textrm{mean}$ | Dolgu gerekmez | Çıktı şekli $(c_\textrm{i}, 1, 1) \to \mathbb{R}^{c_\textrm{i}}$ | Yoğun düzleştirme başlığının yerini alır; iç kaymalara değişmezdir |

<!--en:fd8eb11c-->
**Sıradaki (§{sec_lenet}):** Evrişimleri, dolguyu, çok kanallı öznitelik haritalarını ve ortaklamayı uçtan uca eksiksiz bir CNN modelinde (**LeNet**) bir araya getiriyor; sıralı ve pikselleri karıştırılmış Fashion-MNIST görüntüleri üzerinde MLP modelimizle karşılaştırıyoruz.
