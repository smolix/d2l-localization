<!--en:d4c58907-->
# Çoklu Girdi ve Çoklu Çıktı Kanalları

<!--en:7ff92f27-->
Şimdiye kadar evrişimlerimiz tek bir iki boyutlu ızgarayı tek bir iki boyutlu ızgaraya eşledi. Gerçek görüntüler ve gizli gösterimler ise her iki tarafta da birden fazla *kanal* içerir: bir RGB fotoğraf $3 \times h \times w$ boyutlu bir tensördür (eşit parlaklıktaki kırmızı-yeşil sınırını yakalamak kanallar arası karşılaştırma gerektirir) ve bir gizli katman paralel olarak düzinelerce veya yüzlerce farklı öznitelik haritası çıkarır.

<!--en:117785bc-->
:numref:`sec_why-conv` içinde türetildiği üzere $c_\textrm{i}$ girdi kanalı ve $c_\textrm{o}$ çıktı kanalı olan bir katman, her çıktı kanalı için $c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}$ boyutlu bir çekirdek tutar; tüm girdi kanalları boyunca çapraz korelasyon hesaplayıp sonuçları toplar. Bu bölümde çok kanallı evrişimleri gerçekleştiriyor, ($c_\textrm{i} c_\textrm{o}$ çarpımının yönettiği) parametre, FLOP ve aktivasyon belleği maliyetlerini hesaplıyor ve $1 \times 1$ darboğaz evrişimlerini tanıtıyoruz.

<!--en:c36b8301-->
## Çoklu Girdi Kanalları

<!--en:df7b8e0b-->
Girdi tarafıyla başlayalım. Girdi $c_\textrm{i}$ kanal içerdiğinde çekirdek her girdi kanalı için bir adet $k_\textrm{h}\times k_\textrm{w}$ filtre sağlamalıdır; bu da $c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$ şeklinde üçüncü dereceden bir çekirdek tensörü verir. İki boyutlu çapraz korelasyonu (:numref:`sec_conv_layer`, `corr2d` ile hesaplanır) kullanarak her $\mathbf{X}_c$ girdi kanalını kendi karşılığı olan $\mathbf{K}_c$ çekirdek dilimiyle çapraz korelasyona sokar ve $c_\textrm{i}$ ara ızgarayı toplarız:

<!--en:acfd3e45-->
Dolayısıyla ortaya çıkan iki boyutlu çıktının her elemanı, tüm girdi kanalları boyunca aynı uzamsal pencere üzerinden alınan ve $c_\textrm{i} k_\textrm{h} k_\textrm{w}$ skaler çarpımı birleştiren ağırlıklı bir toplamdır. :numref:`fig_conv_multi_in` iki girdi kanalı için bu hesabı gösterir; taralı sol üst çıktı elemanı $(1\times1+2\times2+4\times3+5\times4)+(0\times0+1\times1+3\times2+4\times3)=56$ değerine eşittir.

<!--en:9bf57c84-->
![İki girdi kanalıyla çapraz korelasyon: kanal başına bir çapraz korelasyon, ardından toplama.](../img/conv-multi-in.svg)

<!--en:2cb504fd-->
Bir çekirdeğin renk gibi farklı kanallarca taşınan bilgileri karşılaştırmasını sağlayan şey tam olarak kanallar boyunca yapılan bu toplamadır. Kırmızı kanalda $+1$ ve yeşil kanalda $-1$ ağırlığına sahip bir $1\times 1$ çekirdeği düşünün: her pikselde kırmızı eksi yeşil farkını hesaplayarak parlaklıktan bağımsız biçimde kırmızı bölgelerde pozitif, yeşil bölgelerde negatif ve nötr gri bölgelerde sıfır değerler üretir. Komşu pikseller arasında işaretin değiştiği her yerde kırmızı bir bölge yeşil bir bölgeyle buluşur; her iki bölge bire bir aynı parlaklığa sahip olsa bile (ki bu durumda gri tonlamalı bir parlaklık filtresi hiçbir kenar göremezdi) sınır yakalanır.

<!--en:28706580-->
Çok girdili çapraz korelasyonu gerçekleştirmek formülü doğrudan Python koduna çevirir: kanal başına bir kez `corr2d` çağırır ve sonuçları toplarız.

<!--en:c6e41198-->
Gerçekleştirimi :numref:`fig_conv_multi_in` içindeki girdi ve çekirdek tensörleri üzerinde doğrulayalım; sol üst çıktı elemanı 56 olmalıdır.

<!--en:cbcc9b57-->
## Çoklu Çıktı Kanalları

<!--en:f137bf78-->
Kaç girdi kanalı okursa okusun, tek bir çok girdili çekirdek yalnızca tek bir iki boyutlu *öznitelik haritası* üretir (:numref:`subsec_why-conv-channels`). Eşzamanlı olarak $c_\textrm{o}$ farklı öznitelik haritası çıkarmak için bir evrişim katmanı her biri $c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$ şeklinde olan $c_\textrm{o}$ adet böyle çekirdek tutar. Bunları yeni bir eksen boyunca üst üste dizmek $c_\textrm{o}\times c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$ şeklinde dördüncü dereceden bir çekirdek tensörü verir ve $o$ çıktı kanalı şöyle tanımlanır:

<!--en:2c0b4ddd-->
Her çıktı kanalının kendine ait $k_\textrm{h}\times k_\textrm{w}$ boyutlu $\mathbf{K}_{o,c}$ dilimi üzerinden *her* girdi kanalına bağlandığına dikkat edin; bu yoğun tam bağlantılı kanal yapısı katmanın hesaplama maliyetinin başlıca kaynağıdır. Çıktı kanalı başına skaler bir $u_o$ ek girdisi eklemek :numref:`sec_why-conv` içinde türetilen çok kanallı evrişim katmanını geri kazandırır. Tipik CNN mimarilerinde uzamsal çözünürlük adım aralıkları veya ortaklama yoluyla küçüldükçe kanal sayısı büyür; böylece ince taneli uzamsal yerleşim, her konumda ortaklaşa öğrenilen daha zengin öznitelik betimlemeleriyle takas edilir.

<!--en:7cadb75c-->
Gluon çekirdekleri kanallar-önde düzeninde $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$ olarak saklar.

<!--en:c92f279b-->
PyTorch çekirdekleri kanallar-önde düzeninde $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$ olarak saklar.

<!--en:eda768f2-->
Keras çekirdekleri kanallar-sonda düzeninde $(k_\textrm{h}, k_\textrm{w}, c_\textrm{i}, c_\textrm{o})$ olarak saklar.

<!--en:034fcca0-->
Flax çekirdekleri kanallar-sonda düzeninde $(k_\textrm{h}, k_\textrm{w}, c_\textrm{i}, c_\textrm{o})$ olarak saklar.

<!--en:95ef245a-->
Çok kanallı çıktı çapraz korelasyonunu gerçekleştirmek için çıktı çekirdekleri üzerinde döner, her birine `corr2d_multi_in` uygular ve ortaya çıkan öznitelik haritalarını eksen 0 boyunca üst üste dizeriz.

<!--en:09d93357-->
`K`, `K + 1` ve `K + 2` tensörlerini üç çıktı kanallı bir çekirdek tensörü halinde üst üste dizerek bu fonksiyonu sınayalım.

<!--en:560c5457-->
İki kanallı `X` girdimize ve üst üste dizilmiş $3 \times 2 \times 2 \times 2$ boyutlu `K` çekirdeğine `corr2d_multi_in_out` uygulamak $(3, 2, 2)$ şeklinde üç kanallı bir çıktı tensörü üretir.

<!--en:51ee9067-->
İlk çıktı kanalı önceki sonucumuzla eşleşir; çünkü çekirdeği özgün `K` tensörüdür. İkinci kanalı zihinden aritmetikle doğrulayabiliriz: her çekirdek ağırlığına 1 eklemek, her çıktı elemanını her iki girdi kanalı boyunca alıcı penceresindeki tüm elemanların toplamı kadar artırır. Sol üst pencere için bu toplam 20 olduğundan ikinci kanal $56 + 20 = 76$ değeriyle başlar.

<!--en:b34f2951-->
### Parametreler ve Maliyet

<!--en:0c564b8d-->
Kanal eklemek ağa ifade gücü kazandırır, ancak belleği ve hesaplamayı da hızla büyütür. Çıktı kanalı başına bir skaler ek girdi dahil edildiğinde bir evrişim katmanı

<!--en:8d9a71a1-->
öğrenilebilir parametre içerir. Ağın girdisine yakın yerlerde bu sayı mütevazıdır: :numref:`sec_why-conv` içinde 3 RGB kanalını 64 kanala eşleyen $3\times 3$ katman yalnızca 1792 parametre içerir. Ne var ki ağın derinliklerinde kanal sayıları büyür: 256 kanalı 256 kanala eşleyen bir $3\times 3$ katman 589 824 ağırlık artı 256 ek girdi gerektirir.

<!--en:2827b201-->
Hesaplama maliyetine geçersek, her çıktı elemanı kendi çıktı kanalındaki her ağırlık için bir çarpma-toplama işlemi gerektirir (toplamda $c_\textrm{i} k_\textrm{h} k_\textrm{w}$ adet). Uzamsal boyutu $h_\textrm{o}\times w_\textrm{o}$ ve çıktı kanalı sayısı $c_\textrm{o}$ olan bir çıktı öznitelik haritası boyunca katman

<!--en:4acec263-->
çarpma-toplama yürütür. $56\times 56$ boyutlu bir öznitelik haritasına uygulandığında 256'dan 256'ya katmanımız tek bir görüntü için $56^2\cdot 589{,}824 \approx 1.8\times 10^9$ çarpma-toplama gerçekleştirir. Hem parametre sayısı hem de aritmetik maliyet $c_\textrm{i} c_\textrm{o}$ çarpımıyla ölçeklenir; bu da her katmanın genişliğini ikiye katlamanın her iki maliyeti de dört katına çıkarması demektir. Aynı ağırlıklar her uzamsal konumda yeniden kullanıldığından aritmetik maliyet $h_\textrm{o} w_\textrm{o}$ çıktı alanıyla da doğru orantılı ölçeklenir.

<!--en:25258d98-->
Üçüncü bir kaynak maliyeti eğitim sırasında en az diğerleri kadar önemlidir ancak kolayca gözden kaçar: *aktivasyon belleği*. Geri geçişte gradyanları hesaplamak için çerçeve her katmanın çıktı aktivasyonlarını tutmalı ve eğitim örneği başına $h_\textrm{o} w_\textrm{o} c_\textrm{o}$ sayı saklamalıdır (:numref:`subsec_memory_during_training`). Parametre belleğinin aksine aktivasyon belleği, parametre sayıları çok küçük olsa bile uzamsal çözünürlüğün en yüksek olduğu *en erken* katmanlarda en büyüktür. Örneğin $224\times 224$ çıktı üreten 3'ten 64'e bir katman, örnek başına $224^2\cdot 64 \approx 3.2\times 10^6$ aktivasyonu önbelleğe almalıdır; bu da 1792 parametresinin neredeyse iki bin katı sayı demektir.

<!--en:b8045b4b-->
## $1\times 1$ Evrişim

<!--en:f9996044-->
İlk bakışta bir $1\times 1$ evrişim ($k_\textrm{h} = k_\textrm{w} = 1$) anlamsız görünebilir: uzamsal penceresi yalnızca tek bir pikseli kapladığından kenarları, köşeleri veya komşu konumlara yayılan başka hiçbir örüntüyü algılayamaz. Ancak birden fazla kanal bulunduğunda, tıpkı daha önceki kırmızı eksi yeşil renk filtremizin yaptığı gibi çok yararlı bir işlem gerçekleştirir. Her $(i, j)$ uzamsal koordinatında bir $1\times 1$ evrişim, $c_\textrm{i}$ boyutlu kanal vektörünü paylaşımlı bir $c_\textrm{o}\times c_\textrm{i}$ ağırlık matrisiyle çarparak $c_\textrm{o}$ boyutlu bir çıktı vektörü üretir. Başka bir deyişle tüm uzamsal konumlar boyunca ağırlıkları birbirine bağlı, her piksele bağımsız olarak uygulanan tam bağlı bir katman gibi davranır. :numref:`fig_conv_1x1`, yüksekliği ve genişliği değiştirmeden 3 girdi kanalını 2 çıktı kanalına eşleyen bir $1\times 1$ evrişimi betimler.

<!--en:331016e1-->
![Üç girdi kanallı ve iki çıktı kanallı bir $1\times 1$ evrişim. Her çıktı elemanı aynı konumdaki girdi elemanlarının doğrusal bir birleşimidir.](../img/conv-1x1.svg)

<!--en:18b53dd9-->
Her pikselde bire bir aynı doğrusal eşleme uygulandığından $1\times 1$ evrişimin tamamını tek bir matris çarpımıyla hesaplayabiliriz: girdiyi $c_\textrm{i}\times hw$ boyutlu bir matrise yeniden şekillendirir, soldan $c_\textrm{o}\times c_\textrm{i}$ çekirdek matrisiyle çarpar ve çıktıyı tekrar $(c_\textrm{o}, h, w)$ biçimine yeniden şekillendiririz.

<!--en:acf19fca-->
Rastgele girdiler üzerinde bu matris çarpımı formülasyonunun `corr2d_multi_in_out` ile uyuştuğunu doğrulayalım.

<!--en:cb5fbe75-->
Beklendiği üzere iki sonuç kayan nokta yuvarlama hatasına kadar eşleşir.

<!--en:3bc0704b-->
$1\times 1$ evrişimler modern mimarilerde neden bu kadar yaygındır? Temel güçleri, pahalı uzamsal evrişimlerin daha dar gösterimler üzerinde çalışabilmesi için kanal boyutunu ucuza ayarlamalarıdır. 256'dan 256'ya $3\times 3$ katmanımıza geri dönelim. $3\times 3$ çekirdekleri doğrudan 256 kanalın tamamına uygulamak yerine bir $1\times 1$ evrişimle 256 kanalı 64 kanala izdüşürebilir, $3\times 3$ evrişimi bu 64 kanal boyunca uygulayabilir ve ikinci bir $1\times 1$ evrişimle tekrar 256 kanala genişletebiliriz. Üç katman birlikte $589{,}824$ yerine yalnızca $16{,}384 + 36{,}864 + 16{,}384 = 69{,}632$ ağırlık kullanarak hem parametrelerde hem de çarpma-toplamalarda kabaca $8.5\times$ azalma sağlar. Böyle bir *darboğaz* ara uzamsal karıştırmayı 64 kanallık bir alt uzayla sınırlar; ResNet (:numref:`sec_resnet`) gibi mimariler çok daha büyük derinlik karşılığında bu ödünleşimi memnuniyetle kabul eder. Bir $1\times 1$ evrişimden sonra aktivasyon fonksiyonu koymak onu her pikselde değerlendirilen minik doğrusal olmayan bir MLP yapısına dönüştürür :cite:`Lin.Chen.Yan.2013`; doğrusal olmayan dönüşüm olmadan ardışık doğrusal evrişimler tek bir doğrusal eşlemeye çökerdi.

<!--en:83ff5562-->
Diğer iki mimari mekanizma, her çıktı kanalını hangi girdi kanallarının besleyeceğini kısıtlayarak $c_\textrm{i} c_\textrm{o}$ çarpanını küçültür: ResNeXt ile yaygınlaşan *gruplu evrişimler* (:numref:`subsec_resnext`) ve hafif mobil modellerin temelini oluşturan *derinliğine ayrılabilir evrişimler* (:numref:`sec_depthwise_separable`). Bunlara dayanan mimarileri kurarken sonraki bölümde her ikisini de tanıtacağız.

<!--en:83bd0b3f-->
Kanalların tek başına temel bir özelliği değiştirmediğine dikkat edin: girdi her kaydığında evrişim çıktıları da piksel piksel kaymayı sürdürür. :numref:`sec_pooling` içinde yerel komşulukları özetlemek ve küçük uzamsal kaymalara karşı tolerans oluşturmak üzere ortaklama katmanlarını tanıtacağız.

<!--en:30ac03ff-->
## Özet

<!--en:ecfa5438-->
Çok kanallı girdileri işlemek için bir evrişim katmanı her girdi kanalını kendine ait uzamsal çekirdekle çapraz korelasyona sokar ve sonuçları toplar; böylece tek bir filtre renk gibi kanallar arası ipuçlarını tümleştirebilir. $c_\textrm{o}$ çıktı öznitelik haritası üretmek üzere katman, bu tür $c_\textrm{o}$ adet çok girdili çekirdeği $c_\textrm{o}\times c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$ şeklinde bir tensör halinde üst üste dizerek $c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$ parametre ve $h_\textrm{o} w_\textrm{o} c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$ çarpma-toplama maliyeti doğurur (her ikisi de $c_\textrm{i} c_\textrm{o}$ ile orantılıdır); ayrıca eğitim sırasında örnek başına $h_\textrm{o} w_\textrm{o} c_\textrm{o}$ aktivasyon saklanmalıdır. Bir $1\times 1$ evrişim her pikselde paylaşımlı bir tam bağlı katman gibi davranarak mimarilerin kanalları karıştırmasına ve parametre ile hesaplama açısından verimli darboğazlar kurmasına olanak tanır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:4c55fece-->
1. **Evrişimlerin bileşkesi.** Adım aralığı 1 olan, dolgusu bulunmayan ve aralarında doğrusal olmayan dönüşüm yer almayan iki evrişim katmanı $c_\textrm{m} \times c_\textrm{i} \times k_1 \times k_1$ ve $c_\textrm{o} \times c_\textrm{m} \times k_2 \times k_2$ şeklinde çekirdekler taşır.
    1. Bileşkelerinin tek bir evrişim olduğunu kanıtlayın ve çekirdeğinin şeklini verin.
    1. Bu çiftin ağırlık sayısını tek evrişimin ağırlık sayısıyla karşılaştırın. Hangi $c_\textrm{m}$ ara genişliği için ikili yapı daha ucuzdur?
    1. :numref:`sec_conv_layer` içinde gösterildiği üzere üst üste dizilmiş tek kanallı üç adet $3 \times 3$ çekirdek $7 \times 7$ alıcı alana ulaşır. Tek kanallı her $7 \times 7$ çekirdeğin üç adet $3 \times 3$ çekirdeğin bileşkesi olup olmadığına karar verin ve yanıtınızı gerekçelendirin.

<!--en:47dc79e1-->
1. **Üç maliyet, üç katman.** $224\times 224$ RGB görüntüler için kurulan bir ağ dolgusu 1 olan dört adet $3\times 3$ evrişimle başlar: adım aralığı 1 ile 3'ten 64 kanala, adım aralığı 2 ile 64'ten 128 kanala, adım aralığı 1 ile 128'den 128 kanala ve adım aralığı 2 ile 128'den 256 kanala.
    1. Her katman için çıktı şeklini, ağırlık sayısını, görüntü başına çarpma-toplama sayısını ve eğitimin geri geçiş için saklaması gereken çıktı değeri sayısını verin.
    1. En çok ağırlığa sahip katman hangisidir, en çok çarpma-toplamayı hangisi yapar ve en çok çıktı değerini hangisi saklar? Bunların neden üç farklı katman olduğunu açıklayın.
    1. Görüntüler $448\times 448$ boyutlu olanlarla değiştiriliyor. Üç maliyetten hangileri, hangi çarpanla değişir?

<!--en:4917601d-->
1. [code] **Çok kanallı im2col.** :numref:`subsec_conv_matmul` içindeki yama matrisini birden fazla girdi ve çıktı kanalına genişletin. Bu bölümün sonraki hücreleri ikisinin de üzerine yazdığından :numref:`fig_conv_multi_in` içindeki iki kanallı `X` ile :numref:`subsec_multi-output-channels` içindeki üç çıktı kanallı `K` tensörlerini yeniden oluşturun. Satırları bu sırayla düzleştirilmiş $c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}$ şekilli girdi yamalarından oluşan yama matrisini kurun ve `K` tensörünü satırları aynı sırayı izleyen $c_\textrm{i} k_\textrm{h} k_\textrm{w} \times c_\textrm{o}$ boyutlu bir çekirdek matrisi halinde düzenleyin. Çarpımlarının çıktı şekline yeniden düzenlendiğinde `corr2d_multi_in_out(X, K)` sonucunu bire bir ürettiğini doğrulayın.

    *Simon Prince,
    [Understanding Deep Learning](https://udlbook.github.io/udlbook/),
    Problem 10.6 ve 10.7'den uyarlanmıştır.*

<!--en:23645f35-->
[Tartışmalar](https://d2l.discourse.group/t/69)

<!--en:b7d28c4f-->
[Tartışmalar](https://d2l.discourse.group/t/70)

<!--en:3df6a369-->
[Tartışmalar](https://d2l.discourse.group/t/273)

<!--en:d46791c7-->
[Tartışmalar](https://d2l.discourse.group/t/17998)

<!--en:adcd2a94-->
Çoklu Girdi ve Çoklu Çıktı Kanalları<br>**çok kanallı çekirdekler · öznitelik haritaları · hesaplama ve bellek ölçeklemesi · 1×1 darboğazlar**

<!--en:eb89328a-->
::: {.slide title="Görsel Ağlar Neden Çok Kanallı Tensörlere İhtiyaç Duyar?"}

<!--en:0f618e37-->
[Motivasyon ve Karesel Kanal Ölçekleme Duvarı]{.kicker}

<!--en:483bd06e-->
- **Çok kanallı girdiler ($c_\textrm{i}$):** RGB görüntüler piksel başına 3 kanal taşır; gizli aşamalar $64\text{--}512$ paralel öznitelik haritası ($c_\textrm{o}$) taşır.

<!--en:a3b9493c-->
- **$c_\textrm{i} c_\textrm{o}$ ölçekleme duvarı:** Her çıktı kanalı her girdi kanalına bağlandığından $56 \times 56$ çözünürlükte tek bir $256 \to 256$ boyutlu $3 \times 3$ katman **$590{,}080$ parametre** ve **$1.85 \times 10^9$ MAC** gerektirir.

<!--en:6263b39a-->
- **Çözüm önizlemesi:** $1 \times 1$ darboğaz izdüşümleri her ikisini de $8.5\times$ azaltır.

<!--en:c449b1cb-->
::: {.slide title="Çoklu Girdi Kanallarıyla Çapraz Korelasyon"}

<!--en:ffdeab82-->
[Girdi Kanalı Başına Bir Uzamsal Filtre Dilimi, Ardından Toplama]{.kicker}

<!--en:cafb904b-->
$\mathsf{X}$ girdisi $(c_\textrm{i}, n_\textrm{h}, n_\textrm{w})$ şeklinde $c_\textrm{i}$ kanala sahip olduğunda tek bir çıktı kanalının $\mathsf{K}$ çekirdeği $(c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$ şeklinde olmalıdır. Her $\mathbf{X}_c$ kanalını kendi $\mathbf{K}_c$ filtre dilimiyle çapraz korelasyona sokar ve tüm $c_\textrm{i}$ kanal üzerinden toplarız:

<!--en:d23a6827-->
- **Çıktı pikseli başına skaler çarpımlar:** Her $[\mathbf{Y}]_{i,j}$ elemanı uzay ve kanallar boyunca $c_\textrm{i} k_\textrm{h} k_\textrm{w}$ çarpımı bir araya getirir.

<!--en:c4a50dc7-->
- **Taralı sol üst çıktı $(0,0)$ ($c_\textrm{i}=2$):**
  - Kanal 0: $0{\cdot}0 + 1{\cdot}1 + 3{\cdot}2 + 4{\cdot}3 = 19$.
  - Kanal 1: $1{\cdot}1 + 2{\cdot}2 + 4{\cdot}3 + 5{\cdot}4 = 37$.
  - Toplam: $19 + 37 = 56$.

<!--en:3fe01a6f-->
::: {.slide title="Kanallar Arası Toplama Renk Karşıtlığını Nasıl Algılar?"}

<!--en:aba6d6f4-->
[Tek Başına Uzamsal Filtreleme Eşit Parlaklıktaki Kenarları Neden Göremez?]{.kicker}

<!--en:0e97af97-->
- **Karşıt renk ağırlıklandırması:** Kırmızıda $+1$ ile yeşilde $-1$ eşleştirmesi parlaklıktan bağımsız biçimde kırmızıda $+1$, yeşilde $-1$ ve nötr gride $0$ çıktısı verir.

<!--en:f30c84ce-->
- **Eş parlaklıklı kenarlar:** Gri tonlamalı parlaklığın tamamen düz kaldığı kırmızı-yeşil sınırlarını algılar.

<!--en:c84b01ea-->
::: {.slide title="Çok Girdili Çapraz Korelasyonu Kodda Gerçekleştirme"}

<!--en:486329f7-->
[Kanal Ekseni Üzerinde 2B Çapraz Korelasyonları Toplama]{.kicker}

<!--en:723cfe5e-->
Python'da `corr2d_multi_in`, `X` ve `K` kanal dilimlerini eşleştirir, her çift üzerinde `d2l.corr2d(x, k)` çağırır ve ortaya çıkan 2B ızgaraları toplar:

<!--en:599bb492-->
::: {.slide title="Çoklu Çıktı Kanalları: 4B Çekirdek Tensörü"}

<!--en:ff61ad3f-->
[c_o Adet Paralel Öznitelik Haritası Çıkarma]{.kicker}

<!--en:b4e99e35-->
- **4B filtre bankası $\mathsf{K} \in \mathbb{R}^{c_\textrm{o} \times c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}}$:** $c_\textrm{o}$ çıktı öznitelik haritası üretmek üzere $c_\textrm{o}$ bağımsız 3B çekirdeği üst üste dizer.

<!--en:cd7c35c1-->
- **Bellek düzenleri:** Çerçeveye bağlı olarak kanal ekseni başta $(B, C, H, W)$ veya sonda $(B, H, W, C)$ yer alır; aritmetik özdeştir.

<!--en:f35c6f53-->
::: {.slide title="Çok Girdili, Çok Çıktılı Evrişimi Gerçekleştirme"}

<!--en:fe4131c7-->
[Çıktı Öznitelik Haritalarını Eksen 0 Boyunca Üst Üste Dizme]{.kicker}

<!--en:f63ff0cd-->
4B `K` tensöründeki her 3B `k` çekirdeği üzerinde `corr2d_multi_in(X, k)` çalıştırıp eksen 0 boyunca üst üste dizmek 3B $(c_\textrm{o}, h_\textrm{o}, w_\textrm{o})$ çıktı tensörünü üretir:

<!--en:392772ee-->
::: {.slide title="Çok Kanallı Çıktıların Zihinden Matematikle Doğrulanması"}

<!--en:46657185-->
[Tüm Çekirdek Ağırlıklarına +1 Eklemek (0,0) Konumuna Neden 20 Ekler?]{.kicker}

<!--en:01da81d9-->
- **Çekirdekte doğrusallık:** $\mathsf{K}$ içindeki her ağırlığı $+c$ kaydırmak, pencere içindeki tüm girdi elemanları toplamının $c$ katını çıktıya ekler.

<!--en:f1b73f6a-->
- **Sol üst $2 \times 2$ pencere toplamı:** $(0+1+3+4) + (1+2+4+5) = 20$.

<!--en:b84b2e43-->
- **$(0,0)$ noktasındaki tam çıktılar:** Kanal 0 $56$ verir, Kanal 1 ($\mathsf{K}+1$) $56 + 20 = 76$ verir ve Kanal 2 ($\mathsf{K}+2$) $56 + 40 = 96$ verir.

<!--en:a17c1d9b-->
::: {.slide title="Evrişim Katmanının Üç Ayrı Kaynak Maliyeti"}

<!--en:d11dd2d7-->
[Parametreler, Çarpma-Toplamalar (MAC) ve Aktivasyon Belleği]{.kicker}

<!--en:f000c0f0-->
- **1. Parametreler:** $c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$ ($H \times W$ boyutundan bağımsız).

<!--en:884729d6-->
- **2. Çarpma-toplamalar (MAC):** $h_\textrm{o} w_\textrm{o} \cdot c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$ (çıktı alanı $\times$ ağırlıklarla ölçeklenir).

<!--en:505e0f46-->
- **3. Aktivasyon RAM kullanımı:** Geri yayılım için ileri geçiş sırasında önbelleğe alınan $B \cdot h_\textrm{o} w_\textrm{o} c_\textrm{o}$.

<!--en:c9d0b865-->
::: {.slide title="Sistem Tuzağı: Bellek ve Hesaplama Gerçekte Nerede Yaşar?"}

<!--en:a1fec68d-->
[Erken Gövde Katmanları ve Derin Yüksek Kanallı Katmanlar]{.kicker}

<!--en:eca5f817-->
- **Erken gövde ($224^2$ üzerinde $3 \to 64$):** Küçücük ağırlıklar ($1{,}792$ parametre = $7\textrm{ KB}$), devasa önbellek aktivasyonları ($3.21\textrm{M}$ = **$12.8\textrm{ MB/image}**).

<!--en:93b55dbe-->
- **Derin aşama ($56^2$ üzerinde $256 \to 256$):** Devasa ağırlıklar ($590\textrm{K}$ parametre = **$2.36\textrm{ MB}**), $4\times$ daha küçük aktivasyonlar ($3.2\textrm{ MB/image}$).

<!--en:0e5dca4e-->
- **Eğitimde bellek taşması kuralı:** GPU VRAM kullanımına **yığın boyutu $\times$ erken yüksek çözünürlüklü öznitelik haritaları** hükmeder.

<!--en:e1143667-->
::: {.slide title="1×1 Evrişim: Piksel Bazlı Bir Kanal MLP Katmanı"}

<!--en:e3fcb98d-->
[Uzamsal Toplama Olmadan Kanalları Karıştırma]{.kicker}

<!--en:cfb5d8de-->
$k_\textrm{h} = k_\textrm{w} = 1$ olduğunda uzamsal pencere yalnızca tek bir $(i, j)$ pikselini kaplar; peki bir $1 \times 1$ evrişim gerçekte ne hesaplar?

<!--en:cdce3af1-->
- **Uzay boyunca paylaşımlı yoğun katman:** Her $(i, j)$ pikselinde $c_\textrm{i}$ boyutlu girdi kanalları vektörünü aynı $c_\textrm{o} \times c_\textrm{i}$ boyutlu $\mathbf{K}$ ağırlık matrisiyle çarpar.

<!--en:d96a2a05-->
- **Rolleri:** Kanallar arası öznitelik karıştırma, kanal sayısını yukarı veya aşağı izdüşürme ($c_\textrm{i} \to c_\textrm{o}$) ve (ReLU izlediğinde) piksel bazlı doğrusal olmama ekleme.

<!--en:519a917e-->
::: {.slide title="1×1 Evrişimi Tek Bir Matris Çarpımı Olarak Gerçekleştirme"}

<!--en:dd506663-->
[im2col Kopyalaması Olmadan (c_i, H, W) Şeklini (c_i, H*W) Olarak Yeniden Şekillendirme]{.kicker}

<!--en:7073f7c0-->
::: {.slide title="1×1 Darboğazlar: 8.5× Daha Az Parametre ve MAC"}

<!--en:8243e380-->
[Geniş 3×3 Evrişimlerin c_i * c_o Maliyetini Kırma]{.kicker}

<!--en:458f4642-->
- **Doğrudan $3 \times 3$ ($256 \to 256$):** $56 \times 56$ çözünürlükte $589{,}824$ ağırlık ve $1.85 \times 10^9$ MAC tutar.

<!--en:fa0351f2-->
- **Darboğaz ($256 \xrightarrow{1\times 1} 64 \xrightarrow{3\times 3} 64 \xrightarrow{1\times 1} 256$):** Yalnızca $16{,}384 + 36{,}864 + 16{,}384 = 69{,}632$ ağırlık kullanır (**$8.5\times$ azalma**).

<!--en:f6ba3d9c-->
- **Zorunlu doğrusal olmayan dönüşümler:** Araya ReLU koymak 3 doğrusal katmanın kerte-64 boyutlu tek bir matrise çökmesini önler.

<!--en:ec1d20c1-->
::: {.slide title="1×1 Darboğazların Ötesi: Gruplu ve Derinliğine Evrişimler"}

<!--en:7f00cbed-->
[Modern CNN Modellerinde Tam Bağlantılı Kanal Yapısını Çarpanlara Ayırma]{.kicker}

<!--en:73317876-->
- **Gruplu evrişim ($g$ grup):** Kanalları $g$ bağımsız gruba bölerek ağırlıkları ve MAC sayısını $g\times$ azaltır (ResNeXt, RegNet).

<!--en:7ff32900-->
- **Derinliğine ayrılabilir ($g = c_\textrm{i}$ + $1 \times 1$):** Uzamsal filtrelemeyi ($c_\textrm{i} k^2$) kanal karıştırmadan ($c_\textrm{o} c_\textrm{i}$) ayırarak $3 \times 3$ katmanlarda $\approx 8\text{--}9\times$ tasarruf sağlar (MobileNet, ConvNeXt).

<!--en:fa526291-->
::: {.slide title="Kavram Kontrolü: Çok Kanallı Aritmetik ve Ölçekleme"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:fe04b7e4-->
Şu üç hesabı yapın:

<!--en:911e1641-->
1. **Elle çapraz korelasyon:** Daha önceki çözümlü örneğimizde yer alan iki kanallı $3 \times 3$ girdi ve $2 \times 2$ çekirdek için $[\mathbf{Y}]_{0,0} = 19 + 37 = 56$ bulmuştuk. Birinci satır, ikinci sütun elemanı $[\mathbf{Y}]_{0,1}$ değerini hesaplayın.

<!--en:b55b74ef-->
2. **LeNet'in ikinci evrişim katmanı:** $14 \times 14$ boyutlu bir girdi üzerinde dolgusuz $5 \times 5$ çekirdeklerle $c_\textrm{i} = 6$ kanalı $c_\textrm{o} = 16$ kanala eşler. Çıktı şekli, parametre sayısı ve çarpma-toplama sayısı nedir?

<!--en:020b07fd-->
3. **Çözünürlüğü ikiye katlama testi:** Girdi görüntüsü çözünürlüğünü $224 \times 224$ boyutundan $448 \times 448$ boyutuna ikiye katlarsanız bir evrişim katmanının (a) parametreleri, (b) çarpma-toplamaları ve (c) aktivasyon belleği tam olarak hangi çarpanla değişir?

<!--en:2bc32333-->
**Yanıtlar:**
(1) Kanal 0 sağ üst pencere: $1{\cdot}0 + 2{\cdot}1 + 4{\cdot}2 + 5{\cdot}3 = 25$. Kanal 1 sağ üst pencere: $2{\cdot}1 + 3{\cdot}2 + 5{\cdot}3 + 6{\cdot}4 = 47$. Toplam: $25 + 47 = 72$.
(2) Çıktı şekli: $16 \times 10 \times 10$. Parametreler: $16 \times 6 \times 25 + 16 = 2{,}416$. MAC sayısı: $10^2 \times 2{,}400 = 240{,}000$.
(3) (a) Parametreler: **$1\times$** (değişmez); (b) Çarpma-toplamalar: **$4\times$** ($h_\textrm{o} w_\textrm{o}$ dört katına çıkar); (c) Aktivasyon belleği: **$4\times$**.

<!--en:ba43a2dd-->
::: {.slide title="Özet ve Temel Çıkarımlar"}

<!--en:ce12e85f-->
[Alt Bölüm Sentezi]{.kicker}

<!--en:ec7742dc-->
| Kavram / mekanizma | Matematiksel / tensör biçimi | Ölçekleme maliyeti | Mimari rolü |

<!--en:e0bc0b35-->
| **Çok girdili evrişim** | $\mathbf{Y} = \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_c$ | $\mathsf{K} \in \mathbb{R}^{c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}}$ | Kanallar boyunca renk veya çoklu öznitelik ipuçlarını birleştirir |

<!--en:54409a32-->
| **Çok çıktılı evrişim** | $\mathbf{Y}_o = u_o + \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_{o,c}$ | $c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$ parametre | $c_\textrm{o}$ paralel öznitelik haritası çıkarır; $H, W$ küçüldükçe büyür |

<!--en:e86127d9-->
| **Hesaplama ve bellek** | $\textrm{MACs} = h_\textrm{o} w_\textrm{o} c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$ | $\textrm{Activations} = h_\textrm{o} w_\textrm{o} c_\textrm{o}$ | Erken katmanlar RAM tüketimine, derin geniş katmanlar parametrelere hükmeder |

<!--en:fab47780-->
| **$1 \times 1$ evrişim** | $\mathbf{Y} = \textrm{reshape}(\mathbf{K}\,\textrm{reshape}(\mathsf{X}))$ | $c_\textrm{o} c_\textrm{i} + c_\textrm{o}$ parametre | Piksel bazlı kanal MLP katmanı; darboğaz izdüşümleri maliyeti $8.5\times$ keser |

<!--en:59564370-->
**Sıradaki (§{sec_pooling}):** **Ortaklama katmanları** aracılığıyla yerel komşulukların nasıl özetleneceği, küçük uzamsal titreşimlerin nasıl sönümleneceği ve uzamsal öznitelik haritalarının öteleme değişmez vektörlere nasıl indirgeneceği.
