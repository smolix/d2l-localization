<!--en:e207b0fd-->
# Dolgu, Adım Aralığı ve Genişletme

<!--en:2a517bb8-->
Dolgusuz bir $k \times k$ evrişim, girdisini her eksen boyunca $k - 1$ piksel küçültür (:numref:`sec_conv_layer`). On adet $5 \times 5$ katman boyunca $240 \times 240$ boyutundaki bir görüntü $200 \times 200$ boyutuna küçülerek sınırlar boyunca alanının %30'unu kaybeder. Öte yandan adım aralığı 1 ile her katmanı tam çözünürlükte tutmak tam tersi bir soruna yol açar: her $3 \times 3$ katman bir birimin alıcı alanını yalnızca iki piksel genişlettiğinden, $224 \times 224$ boyutundaki bir görüntüyü kaplamak yüzün üzerinde katman gerektirir. Üstelik anlamsal bölütleme gibi yoğun tahmin görevlerinde, devasa çekirdeklerin karesel maliyetine katlanmadan *hem* geniş bir görüş alanı *hem de* tam uzamsal çözünürlük isteriz.

<!--en:d0e92128-->
Bu ödünleşimleri üç geometrik kontrol yönetir: *dolgu*, çekirdeklerin sınır piksellerine ortalanabilmesi ve uzamsal boyutları koruyabilmesi için girdiyi bir sınırla çevreler; *adım aralığı*, öznitelik haritalarını alt örneklemek ve alıcı alan büyümesini hızlandırmak için pencereyi bir pikselden daha büyük adımlarla ilerletir; *genişletme* ise küçük bir çekirdeğin tam çözünürlükte daha geniş bir ayak izini kaplaması için çekirdek ağırlıklarını birbirinden aralıklı yerleştirir.

<!--en:d305fe05-->
## Dolgu

<!--en:4924faaf-->
### Sınır Pikselleri

<!--en:b78ebdc5-->
Ardışık katmanlar görüntünün çevresini kırpmadan önce bile sınıra yakın pikseller çok az kullanılır. :numref:`img_conv_reuse`, dolgusuz bir evrişimde her pikseli kaç kayan pencerenin kapladığını sayar. $k\times k$ boyutunda bir çekirdekle, her sınırdan en az $k-1$ adım uzaktaki bir iç piksel $k^2$ pencereye katılırken, bir sınır pikseli en fazla $k$ pencerede, bir köşe pikseli ise yalnızca tek bir pencerede yer alır. $5\times 5$ boyutunda bir çekirdek için bir iç piksel 25 çıktı konumuna katkıda bulunurken bir köşe pikseli yalnızca bir konuma katkıda bulunur; yani köşeye yakın bir nesne bir sonraki katmanda neredeyse hiç temsil edilmez. Müdahale edilmediğinde her katman, bilgisini orantısız biçimde girdisinin merkezinden çeker.

<!--en:ab749495-->
![Dolgu olmadan büyük bir girdi üzerinde $1\times 1$, $2\times 2$ veya $3\times 3$ çekirdek kaydırıldığında her pikseli içeren pencere sayısı. İç pikseller $k^2$ kez, köşe pikselleri ise bir kez kaplanır. Uzatılmış her hücre, sayısı kaç olursa olsun sınırdan o uzaklıktaki tüm pikselleri temsil eder.](../img/conv-reuse.svg)

<!--en:1bcae6d2-->
### Sıfır Dolgusu

<!--en:c54c2692-->
En basit çözüm, çekirdeği üzerinde kaydırmadan önce girdiyi fazladan dolgu piksellerinden (genellikle sıfırlardan) oluşan bir sınırla çevrelemektir; bu tekniğe *dolgu* adı verilir. :numref:`img_conv_pad` içinde, üste ve alta birer sıfır satırı ile sola ve sağa birer sıfır sütunu eklemek, $3\times 3$ boyutundaki bir girdiyi $5\times 5$ ızgaraya genişleterek $2\times 2$ boyutundaki bir çekirdeğin $2\times 2$ yerine $4\times 4$ çıktı üretmesini sağlar. Gölgeli sol üst çıktı elemanı, dolgulanmış üç sıfırı özgün girdinin köşesiyle birleştirir: $0\times0+0\times1+0\times2+0\times3=0$.

<!--en:b2d4bab4-->
![Her kenarında bir piksellik sıfır dolgusu bulunan iki boyutlu çapraz korelasyon.](../img/conv-pad.svg)

<!--en:9bddf95d-->
Derin öğrenme çerçevelerinde kullanılan kuralı izleyerek dolguyu kenar başına sayarız: girdinin üstüne $p_\textrm{h}$ ve altına $p_\textrm{h}$ satır, soluna ve sağına da $p_\textrm{w}$ sütun eklenir. Böylece dolgulanmış girdi $(n_\textrm{h}+2p_\textrm{h})\times(n_\textrm{w}+2p_\textrm{w})$ şekline sahip olur ve çıktının şekli şu şekilde elde edilir:

<!--en:22b35f8b-->
Her iki taraftaki her dolgu satırı çıktıya bir satır, her sütun da bir sütun ekler. Çekirdek $k_\textrm{h}-1$ satır ve $k_\textrm{w}-1$ sütun eksilttiğinden, $p_\textrm{h}=(k_\textrm{h}-1)/2$ ve $p_\textrm{w}=(k_\textrm{w}-1)/2$ seçmek girdinin yüksekliğini ve genişliğini bire bir korur. Uygulamada açık ara en yaygın seçim budur: şekil koruyan katmanlardan oluşan bir dizilim her derinlikte aynı uzamsal çözünürlüğü sürdürerek ağ mimarilerini tasarlamayı ve analiz etmeyi çok daha kolay hale getirir.

<!--en:ca96b71a-->
$k-1$ değerini ikiye bölmenin, CNN'lerin neden neredeyse her zaman 0, 1, 2 veya 3 dolgularıyla eşleştirilmiş 1, 3, 5 veya 7 gibi tek sayı çekirdek boyutları kullandığını açıkladığına dikkat edin. Boyutu tek sayı olan bir çekirdeğin iyi tanımlanmış bir merkez pikseli vardır; bu sayede simetrik dolgu, `Y[i, j]` çıktısını hesaplayan pencereyi doğrudan `X[i, j]` girdi pikseline ortalayarak girdi ve çıktı ızgaralarını hizalı tutar. Boyutu çift sayı olan bir çekirdekte ise $k_\textrm{h}-1$ tektir; bu nedenle uzamsal boyutları korumak asimetrik dolgu (bir tarafa diğerine göre fazladan bir satır) gerektirir ve çıktı ızgarasını girdiye göre yarım piksel kaydırır.

<!--en:e1dd1834-->
Bu çıktı şekli formüllerini kodda doğrulamak için önce küçük bir yardımcı fonksiyon tanımlıyoruz. Yerleşik evrişim katmanları yığın ve kanal eksenleri taşıyan dört boyutlu girdiler beklediğinden, `comp_conv2d` iki boyutlu bir girdinin etrafına iki tekil boyut ekler, katmanı uygular ve sonuçtan bu fazladan boyutları çıkarır.

<!--en:d7eff6ba-->
$3\times 3$ boyutunda bir çekirdek için şekil koruyan dolgu $p = (3-1)/2 = 1$ (kodda `padding=1`) gerektirir. Bu katmanı $8\times 8$ boyutundaki bir girdiye uygulamak uzamsal şekli değiştirmeden $8\times 8$ olarak bırakmalıdır.

<!--en:12bf77dd-->
Keras `Conv2D`, `padding='valid'` (dolgusuz) veya `padding='same'` (çıktı boyutu $\lceil n/s \rceil$; tek $k$ ve adım aralığı 1 için simetrik $(k-1)/2$ dolgusuna eşittir) alır; özel dolgu genişlikleri `padding='valid'` öncesinde `ZeroPadding2D` kullanır. Girdiler kanallar sonda düzenindedir: `(batch, height, width, channel)`.

<!--en:8b11f2c1-->
`nnx.Conv` varsayılan olarak `padding='SAME'` kullanır ve ayrıca
`'VALID'`, bir tam sayı (veya eksen başına demet),
`'REFLECT'` ya da
`'CIRCULAR'` kabul eder. Girdiler kanallar sonda düzenindedir: `(batch, height, width, channel)`.

<!--en:093e8cb5-->
### Dolgu Değerleri

<!--en:8a2b4aa3-->
Sıfır dolgusu, görüntünün çerçevesinin dışında siyah piksellerle çevrili olduğunu örtük biçimde varsayar. Daha biçimsel ifadeyle dolgu bir *sınır koşulu* belirtir: hiçbir ölçümün bulunmadığı görüntü sınırının ötesinde değer sağlama kuralı. Sıfır dolgusunun çıktıyı nasıl etkilediğini görmek için tamamı birlerden oluşan tekdüze bir $5\times 5$ görüntüyü her kenarından bir piksellik sıfırlarla dolgulayalım ve :numref:`sec_conv_layer` içindeki `corr2d` fonksiyonunu kullanarak tamamı birlerden oluşan bir $3\times 3$ çekirdekle çapraz korelasyonunu alalım. Böylece her çıktı elemanı, penceresinin içine kaç gerçek görüntü pikseli düştüğünü sayar.

<!--en:ea31b813-->
İç çıktılar 9 olurken sınır çıktıları 6'ya, köşe çıktıları ise 4'e düşer: özgün görüntü tamamen tekdüze olsa bile katman onun etrafında koyu bir çerçeve görür. Bu yapay çerçeve sonraki katmanlar boyunca içe doğru yayılır ve katmanlar bunu örtük bir konumsal ipucu olarak kullanmayı öğrenebilir; aynı zamanda sınır yapaylıkları, ağın zayıf tepki verdiği kenar yakınlarında kör noktalar oluşturabilir :cite:`Alsallakh.Kokhlikyan.Miglani.ea.2020`. Yaygın iki alternatif sıfır eklemekten kaçınır: *yansıtma dolgusu* pikselleri sınır üzerinden aynalarken, *yineleme dolgusu* sınır değerlerini dışa doğru tekrarlar. Her ikisi de sabit bir görüntüyü sabit bir çıktıya eşlediğinden, sınır kararmasının üretilen piksellerde doğrudan görüneceği görüntü üretimi ve onarımı ağlarında sıkça tercih edilir. Bununla birlikte sınıflandırma ağlarında basit olması ve daha büyük bir dolgulanmış tensör ayırmadan hızlı çekirdeklerin bunu örtük biçimde uygulayabilmesi nedeniyle sıfır dolgusu standart seçim olmayı sürdürür.

<!--en:d3ceace8-->
## Adım Aralığı

<!--en:03c515ae-->
### Adım Aralıklı Evrişim

<!--en:27f9c895-->
$224\times 224$ boyutundaki bir görüntüyü ağ boyunca tam çözünürlükte tutmak hem maliyetlidir hem de küresel bağlamı bir araya getirmekte yavaştır: her kanal katman başına 50 176 uzamsal konum içerir ve her $3\times 3$ evrişim bir birimin görüşünü yalnızca iki piksel genişlettiğinden, tek bir birimin tüm görüntüyü görebilmesi için 100'den fazla katman gerekir. Evrişim penceresini girdi üzerinde daha büyük artışlarla ilerletmek her iki sorunu aynı anda çözerek uzamsal çözünürlüğü düşürür ve küresel bağlam için gereken derinliği azaltır.

<!--en:e072585d-->
Şimdiye kadar kayan penceremiz her satır boyunca ve her sütun aşağısında birer piksel ilerledi. Yükseklik ve genişlik boyunca atılan bu adım miktarına *adım aralığı* adını veriyoruz. Dikey adım aralığı $s_\textrm{h}$ ve yatay adım aralığı $s_\textrm{w}$ olduğunda katman, çekirdeği yalnızca her $s_\textrm{h}$. satırda ve her $s_\textrm{w}$. sütunda değerlendirerek çıktı elemanlarının sayısını yaklaşık $s_\textrm{h} s_\textrm{w}$ çarpanı kadar azaltır. :numref:`img_conv_stride`, :numref:`img_conv_pad` içindeki dolgulanmış girdi üzerinde dikey adım aralığı 3 ve yatay adım aralığı 2 durumunu gösterir (iki ekseni ayırt etmeyi kolaylaştıran asimetrik bir seçim). Her gölgeli çıktı, kendisini üreten pencerenin rengiyle eşleşir: ilk pencerenin iki sütun sağına kaydırılmış pencereden gelen mavi eleman $0\times0+0\times1+1\times2+2\times3=8$ değerine, üç satır aşağı kaydırılmış pencereden gelen turuncu eleman ise $0\times0+6\times1+0\times2+0\times3=6$ değerine eşittir. Sağa doğru iki sütun daha ilerlemek pencereyi dolgulanmış girdinin sağ sınırının dışına taşıracağından satır başına iki çıktı kalır.

<!--en:cc8e31e5-->
![Yükseklik ve genişlik için sırasıyla 3 ve 2 adım aralıklarıyla çapraz korelasyon. Her gölgeli çıktı, kendisini üreten pencerenin rengindedir.](../img/conv-stride.svg)

<!--en:fa2e28db-->
Çıktı yüksekliğini genel olarak belirlemek için pencerenin dolgulanmış girdinin 0. satırından başladığını ve $n_\textrm{h}+2p_\textrm{h}$ dolgulanmış satırın tamamı içine sığması gerektiğini göz önüne alalım. Geçerli başlangıç satırları $0, s_\textrm{h}, 2s_\textrm{h}, \ldots$ değerlerinden başlayarak $n_\textrm{h}+2p_\textrm{h}-k_\textrm{h}$ değerine kadar uzanır. Aynı akıl yürütmeyi genişliğe de uygulamak şu çıktı şeklini verir:

<!--en:e7574d4d-->
Burada taban fonksiyonlu terim pencerenin ilk yerleşiminden sonra kaç tam adım atabileceğini sayar, $+1$ ise bu başlangıç konumunu hesaba katar. :numref:`img_conv_stride` kontrol edildiğinde $\lfloor 3/3\rfloor+1=2$ satır ve $\lfloor 3/2\rfloor+1=2$ sütun elde edilir; $s_\textrm{h}=s_\textrm{w}=1$ koymak ise önceki dolgu formülümüzü geri verir. Adım aralığını şekil koruyan dolguyla ($2p_\textrm{h}=k_\textrm{h}-1$) eşleştirdiğimizde çıktı yüksekliği $\lfloor (n_\textrm{h}-1)/s_\textrm{h}\rfloor+1=\lceil n_\textrm{h}/s_\textrm{h}\rceil$ biçimine sadeleşir: $s$ adım aralığı, uzamsal çözünürlüğü yukarı yuvarlayarak $s$ değerine böler.

<!--en:c84b7c96-->
ResNet ailesi (:numref:`sec_resnet`) boyunca kullanılan çok yaygın bir alt örnekleme katmanı, dolgusu 1 ve adım aralığı 2 olan $3\times 3$ evrişimdir. Bu katman $8\times 8$ girdimize uygulandığında her iki uzamsal boyutu da yarıya indirerek $4\times 4$ yapar.

<!--en:b8c52bcd-->
Çift boyutlu bir girdi üzerinde adım aralığı 2 iken `padding='same'`, alta ve sağa birer satır ve sütun ekler ancak üste ve sola hiç dolgu eklemez; bu nedenle $i$ çıktısı $2i$ yerine $2i+1$ girdi pikseline ortalanır. Ardından `padding='valid'` gelen `ZeroPadding2D(1)` her iki tarafı da 1 birim dolgular.

<!--en:1fa12c06-->
Yükseklik ve genişliğin aynı çekirdek boyutunu, dolguyu veya adım aralığını paylaşması gerekmez; çıktı şekli formülü her eksene bağımsız olarak uygulanır.

<!--en:1efa53f7-->
Adım aralığı çekirdek boyutuna eşit ve dolgu sıfır olduğunda önemli bir özel durum ortaya çıkar: pencereler girdiyi örtüşmeyen karolara böler. Örneğin adım aralığı 16 olan bir $16\times 16$ evrişim, $224\times 224$ boyutundaki bir görüntüyü $14\times 14$ boyutunda bir yama ızgarasına böler ve her yamayı kanal çıktılarından oluşan bir vektöre izdüşürür. Bu *yamalama* (patchify) kök katmanı, görü Transformer modellerinin görüntüleri belirteç dizilerine dönüştürme biçimidir ve birçok modern CNN de aynı işlemle başlar.

<!--en:3615417b-->
Yükseklik ve genişlik aynı ayarları paylaştığında alt indisleri düşürüp yalnızca $p$ ve $s$ yazarız. Aksi belirtilmedikçe bir evrişim katmanı varsayılan olarak adım aralığı 1 ve sıfır dolgusu ($p=0$) kullanır.

<!--en:0dd739bf-->
Bununla birlikte `nnx.Conv` içinde varsayılan ayar `padding='SAME'` değeridir.

<!--en:1754b416-->
### Adım Aralığı ve Alıcı Alan

<!--en:f1d9d49c-->
:numref:`sec_conv_layer` içinde adım aralığı 1 iken her $k\times k$ katmanın alıcı alanı eksen başına $k-1$ piksel genişleterek derinlikle yalnızca doğrusal bir büyüme ürettiğini görmüştük. Adım aralığı bu büyümeyi çarpıcı biçimde hızlandırır. Adım aralığı 2 olan bir katmandan sonra çıktısındaki komşu elemanlar özgün görüntüde birbirinden iki piksel uzaktaki konumlara karşılık gelir; dolayısıyla hemen ardından gelen bir $3\times 3$ çekirdek, alıcı alanı iki piksel yerine $(3-1)\cdot 2=4$ girdi pikseli kadar genişletir.

<!--en:ed79abf2-->
2. Daha genel olarak, $i$. katmanın girdisindeki tek bir adım özgün görüntünün $\prod_{j<i} s_j$ pikselini kaplar; böylece çekirdek boyutları $k_i$ ve adım aralıkları $s_i$ olan $L$ katmanlı bir dizilimin en üstündeki bir birimin alıcı alan genişliği şöyle olur:

<!--en:0575ddb9-->
Burada $i = 1$ için boş çarpım 1 olarak tanımlanır. Her katman kendi çekirdeğinin özgün görüntü pikselleri cinsinden ölçülen yayılımı kadar katkıda bulunur; tüm adım aralıklarını 1 yapmak her terimi $k_i-1$ değerine indirgeyerek :numref:`sec_conv_layer` içindeki doğrusal sayımı geri verir. Dolgunun formüle girmediğine dikkat edin: dolgu her birimin ne kadar geniş bir yamayı gözlemlediğini değil, hangi çıktı konumlarının var olacağını belirler. Üç katmanlı iki $3\times 3$ evrişim dizilimini karşılaştırdığımızda, $(1, 1, 1)$ adım aralıkları $r = 1+2+2+2 = 7$ verirken, $(2, 2, 1)$ adım aralıkları erişimi iki katından fazlasına çıkararak $r = 1+2+4+8 = 15$ yapar.

<!--en:a1f9471a-->
Her adım aralığı kendisinin üzerindeki tüm katmanların etkin erişimini çarptığından, alt örnekleme sürdüğü sürece alıcı alan geometrik olarak büyür. Adım aralığı 2 olan beş aşamadan sonra ($224\times 224$ girdilerle çalışan görüntü sınıflandırıcılarında tipiktir) öznitelik haritasındaki tek bir adım 32 girdi pikselini kaplar ve en üst düzey birimlerin yalnızca birkaç katmanda tüm görüntüyü görmesini sağlar.

<!--en:551ff1e1-->
## Genişletme

<!--en:6059ce21-->
### Genişletilmiş Evrişim

<!--en:8bcefe89-->
Adım aralıklı evrişimler geniş bir alıcı alanı uzamsal çözünürlük pahasına satın alır. Ancak bazı görevlerde hem geniş bir bağlam hem de her girdi pikselinde bir çıktı isteriz. Yalnızca çekirdeği büyütmek daha geniş bir görüş sağlasa da parametre sayısı ve hesaplama maliyeti çekirdek boyutuyla karesel olarak büyür. Dolgu ve adım aralığı çekirdeğin *nereye* yerleştirileceğini kontrol ederken, genişletme *çekirdeğin kendi aralığını* değiştirir: *genişletilmiş evrişim* :cite:`yu2016dilated`, komşu ağırlıklar arasına boşluklar yerleştirerek bunların birbirinden $d$ piksel uzakta değerlendirilmesini sağlar; burada $d$ *genişletme* oranıdır. Genişletme oranı $d$ olan bir $k\times k$ çekirdek yine yalnızca $k^2$ öğrenilebilir ağırlık içerir, ancak her eksen boyunca şu *etkin çekirdek boyutunu* kaplar:

<!--en:74641642-->
Böylece ardışık bağlantılar arasında $d-1$ piksel atlanır. $d=1$ koymak sıradan yoğun evrişimi geri verir. :numref:`fig_conv_dilation`, $d=1$ ve $d=2$ değerlerindeki bir $3\times 3$ çekirdeği karşılaştırır: genişletme 2 olduğunda aynı dokuz ağırlık her iki pikselden birini örnekleyerek $5\times 5$ boyutunda bir ayak izini kaplar, ancak çıktı konumu başına yine yalnızca dokuz çarpma işlemi gerektirir.

<!--en:23b2b719-->
![Genişletme 1 ve genişletme 2 değerlerinde bir $3\times 3$ çekirdek. Genişletme 2 olduğunda dokuz ağırlığı $5\times 5$ boyutunda bir ayak izini kaplar.](../img/arch-conv-dilation.svg)

<!--en:51ef77b5-->
Çıktı boyutları açısından genişletilmiş bir çekirdek, $k'$ boyutundaki yoğun bir çekirdekle bire bir aynı davranır. Adım aralıklı formülümüzde $k$ yerine $k' = d(k-1)+1$ koymak, keyfi dolgu, adım aralığı ve genişletmeye sahip bir eksen boyunca çıktı boyutu için tek bir birleşik ifade verir:

<!--en:86ea3af7-->
Bu ifade kendi $n$, $k$, $p$, $s$ ve $d$ parametreleriyle yüksekliğe ve genişliğe bağımsız olarak uygulanır. $d=1$ seçmek adım aralıklı formülü yeniden üretir; $s=1$ ve $p=0$ seçmek ise bizi en baştaki $n-k+1$ ifadesine geri götürür. Dolayısıyla $8\times 8$ girdimiz üzerinde genişletme oranı 2 olan bir $3\times 3$ çekirdek, yoğun bir $5\times 5$ çekirdekle aynı $4\times 4$ çıktı şeklini üretmelidir.

<!--en:91f42d5c-->
### Genişletme ve Alıcı Alan

<!--en:b3e58ac7-->
Adım aralığı 1 iken genişletilmiş bir katman alıcı alanı $k'-1 = d(k-1)$ piksel genişletir; dolayısıyla her $k_i$ kendi etkin boyutu $k'_i$ ile değiştirildiğinde :eqref:`eq_receptive_field` geçerliliğini korur. Genişletme oranını her katmanda iki katına çıkarırsak ($d_i = 1, 2, 4, \ldots, 2^{L-1}$), $3\times 3$ çekirdekli $L$ katmandan oluşan bir dizilim $1 + 2(1 + 2 + \cdots + 2^{L-1}) = 2^{L+1}-1$ genişliğinde bir alıcı alana ulaşır. Tıpkı adım aralıklı bir dizilimde olduğu gibi alıcı alanı derinlikle üstel olarak büyür, ancak her katman girdinin tam uzamsal çözünürlüğünü korur.

<!--en:f861b4b8-->
:numref:`fig_conv_rf_towers` bu iki stratejiyi yan yana gösterir. Panel (a), $(2, 2, 1)$ adım aralıklarına sahip adım aralıklı dizilimimizi sergiler: üç katman en üstteki birimin görüşüne $2$, $4$ ve $8$ piksel ekleyerek toplamda 15 girdi pikseline ulaşır. Panel (b), adım aralığı 1 ve $(1, 2, 4)$ genişletmelerini kullanarak en üst birimi girdiye bire bir aynı bağlantı örüntüsüyle bağlar ve tam olarak aynı 15 piksellik alıcı alanı elde eder. Tek fark uzamsal yoğunluktur: adım aralıklı dizilim yalnızca her dördüncü uzamsal konumu tutarken genişletilmiş dizilim hepsini değerlendirir. Gerçekten de dolgu olmadan ve paylaşılan ağırlıklarla, her katmandan sonra eleman bazında doğrusal olmayan dönüşümler uygulansa bile adım aralıklı dizilimin çıktısı, genişletilmiş dizilimin çıktısının her dördüncü elemanından ibarettir. Bu özellik, genişletilmiş evrişimleri çevredeki geniş bağlamdan yararlanırken her piksele bir sınıf etiketi atamamız gereken anlamsal bölütleme gibi *yoğun tahmin* görevleri için özellikle değerli kılar :cite:`yu2016dilated`. Buradaki ödünleşim hesaplama ve bellektir, çünkü her katmanın tam çözünürlüklü öznitelik haritalarını işlemesi gerekir; bir alternatif, adım aralıklarıyla alt örnekleme yapıp daha sonra :numref:`sec_transposed_conv` içindeki devrik evrişim gibi öğrenilmiş yukarı örnekleme katmanlarıyla uzamsal çözünürlüğü geri kazanmaktır.

<!--en:5f14ab5c-->
![Tek boyutta, çekirdek boyutu 3 olan üst üste dizilmiş üç katmanın en üst biriminin alıcı alanı. Hücreler her katmanın hesapladığı konumları, gölgeli hücreler en üst birimin bağlı olduğu konumları, çizgiler ise çekirdek bağlantılarını gösterir. (a) Adım aralıkları 2, 2, 1: katman 1 her ikinci konumu, katman 2 ve 3 her dördüncü konumu tutar. (b) Genişletmeleri 1, 2, 4 olan adım aralığı 1: her katman tüm konumları tutar. Her iki üst birim de aynı 15 girdi pikselini görür.](../img/conv-rf-towers.svg)

<!--en:282a444e-->
Şimdiye kadar bu bölümdeki her örnek tek bir çekirdekle tek kanallı bir girdi üzerinde çalıştı. Gerçek dünyadaki görüntüler birden fazla renk kanalı içerir ve kullanışlı gizli katmanlar aynı anda onlarca veya yüzlerce farklı örüntüyü algılar. Her iki kısıtlamayı da :numref:`sec_channels` içinde kaldırıyoruz.

<!--en:30ac03ff-->
## Özet

<!--en:68ea0e27-->
Dolgu olmadığında bir evrişim girdisini her eksen boyunca $k-1$ piksel küçültür ve sınır piksellerini iç piksellere kıyasla çok daha az pencerede örnekler. Tek sayılı boyuttaki bir çekirdeğin her kenarına $(k-1)/2$ piksel dolgu eklemek girdi şeklini korur ve her çıktıyı karşılık gelen girdi pikseline ortalı tutar; ancak sıfır dolgusu derin katmanların algılayabildiği bir sınır koşulu yaratır. $s > 1$ adım aralığı kullanmak yalnızca her $s$. pencere konumunu değerlendirerek uzamsal çözünürlüğü ve hesaplamayı eksen başına yaklaşık $s$ çarpanı kadar azaltırken üst katmanların alıcı alanının geometrik olarak büyümesini sağlar. Son olarak $d$ genişletmesi bir çekirdeğin ağırlıklarını $d(k-1)+1$ büyüklüğünde etkin bir ayak izine yayarak parametre eklemeden alıcı alanı tam çözünürlükte üstel biçimde genişletir. Her üç mekanizma da :eqref:`eq_conv_output_shape` ile verilen tek bir çıktı şekli formülüyle ifade edilir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:a4611816-->
1. [code] **Ayna dolgusu.** Yansıtma dolgusu olarak da adlandırılan ayna dolgusu, sınır elemanını tekrarlamadan bir tensörü elemanlarını sınıra göre yansıtarak uzatır: $(1, 2, 3)$ vektörünü her iki taraftan birer elemanla dolgulamak $(2, 1, 2, 3, 2)$ sonucunu verir.
    1. İki boyutlu bir tensörün her kenarında birer elemanlık ayna dolgusunu gerçekleştirin ve elemanları birbirinden farklı bir $3 \times 3$ tensör üzerinde sonucu elle kontrol edin.
    1. Sıfır dolgusu yerine ayna dolgusu kullanarak :numref:`subsec_padding_values` içindeki hesaplamayı tekrarlayın ve sonucu açıklayın.
    1. $x_{ij} = j$ olan $5\times 5$ rampa matrisini ve tüm elemanları $\frac{1}{9}$ değerine eşit $3\times 3$ çekirdeği ele alın. İç bölgede çıktının girdiye eşit olduğunu gösterin. Sıfır dolgusu ve ayna dolgusu altında ilk ve son sütunlardaki çıktıları hesaplayın ve rampayı bire bir yeniden üreten bir dolgulama yöntemi bulun.

<!--en:5b3a3c91-->
2. **Genişletme ve ızgaralanma.** Bir ağ, adım aralığı 1 olan dört adet $3 \times 3$ evrişimi üst üste diziyor. İkiye katlanan $(1, 2, 4, 8)$ genişletme takvimi bir çıktı elemanına kenar uzunluğu $31$ olan bir alıcı alan kazandırır. Bunu sabit $(4, 4, 4, 4)$ takvimiyle karşılaştırın.
    1. Her çekirdeği kendi etkin boyutuyla değiştirerek sabit takvimin alıcı alanını hesaplamak için :eqref:`eq_receptive_field` ifadesini kullanın.
    1. Her takvim için çıktının alıcı alan içindeki hangi piksellere gerçekten bağlı olduğunu belirleyin ve bunları sayın. Çıktısı kendi alıcı alanı içinde yalnızca seyrek bir kafese bağlı olan takvimlerin *ızgaralanma* sergilediği söylenir.
    1. Izgaralanmanın bölütleme gibi yoğun tahmin görevleri için zararlı olmasının bir nedenini açıklayın.
    1. ● Adım aralığı 1 olan $3 \times 3$ evrişimlerden oluşan bir dizilimin $d_1, \ldots, d_L$ genişletmeleri üzerinde, çıktının alıcı alanındaki her piksele bağlı olmasını garanti eden bir koşul ifade edin ve bu koşulun yeterli olduğunu gösterin.

<!--en:47f1579b-->
3. **Adım aralıkları ve genişletmeler.** Her iki dizilimin paylaştığı 3 boyutlu $\mathbf{w}_1, \mathbf{w}_2, \mathbf{w}_3$ çekirdeklerine ve her katmandan sonra eleman bazında doğrusal olmayan bir dönüşüme sahip, dolgusuz :numref:`fig_conv_rf_towers` içindeki tek boyutlu iki dizilimi ele alın.
    1. Her dizilimin $i$ konumundaki çıktısını girdinin bir fonksiyonu olarak yazın ve adım aralıklı dizilimin $i$ konumundaki çıktısının, genişletilmiş dizilimin $4i$ konumundaki çıktısına eşit olduğunu gösterin.
    1. $n$ uzunluğundaki bir girdi için sınır etkilerini yok sayarak her dizilimin yaptığı çarpma sayısını bulun.
    1. İlk şıkkı genelleştirin: hangi genişletmeler $s_1, \ldots, s_L$ adım aralıklarına sahip bir dizilimi yeniden üretir?

<!--en:f87c6e0f-->
4. **Kök katman boyunca şekiller.** $224\times 224$ boyutunda bir görüntü dört katmandan geçiyor: dolgusu 3 ve adım aralığı 2 olan bir $7\times 7$ evrişim, dolgusu 1 ve adım aralığı 2 olan bir $3\times 3$ evrişim ve dolgusu 1 ile adım aralığı 1 olan iki adet $3\times 3$ evrişim.
    1. Her katmanın çıktısının yüksekliğini verin.
    1. Son katmandaki bir birimin alıcı alanını hesaplamak için :eqref:`eq_receptive_field` ifadesini kullanın. Bu birim görüntü genişliğinin kaçta kaçını görür?
    1. İlk iki katmanı bu bölümdeki yamalama katmanı olan adım aralığı 4 ve dolgusuz tek bir $4\times 4$ evrişimle değiştirin. Çıktı yüksekliğini ve alıcı alanı yeniden bulun. İlk katmanın komşu pencereleri hâlâ örtüşüyor mu?

<!--en:9c565944-->
[Tartışmalar](https://d2l.discourse.group/t/67)

<!--en:da98f5a3-->
[Tartışmalar](https://d2l.discourse.group/t/68)

<!--en:5f479630-->
[Tartışmalar](https://d2l.discourse.group/t/272)

<!--en:3dee25a1-->
[Tartışmalar](https://d2l.discourse.group/t/17997)

<!--en:6d38b3e3-->
Dolgu, Adım Aralığı ve Genişletme<br>**sınır kontrolü · uzamsal alt örnekleme · genişletilmiş ayak izleri · alıcı alan büyümesi**

<!--en:3dea6ae0-->
::: {.slide title="Temel Evrişimlerin Üç Geometrik İkilemi"}

<!--en:bf18c1e6-->
[Motivasyon ve Uzamsal Ödünleşimler]{.kicker}

<!--en:3bb2a0d7-->
- **Sınır aşınması $\to$ Dolgu ($p$):** On adet dolgusuz $5 \times 5$ katman, $240 \times 240$ boyutundaki bir görüntüyü $200 \times 200$ boyutuna küçültür (alanının %30'unu kaybeder); $p = (k-1)/2$ dolgusu çözünürlüğü korur.

<!--en:70fb56da-->
- **Yavaş doğrusal alıcı alan büyümesi $\to$ Adım aralığı ($s$):** Adım aralığı 1 olan $3 \times 3$ katmanların $224 \times 224$ boyutu kaplaması için $>110$ katman gerekir; $s > 1$ adım aralığı erişimi geometrik olarak büyütür.

<!--en:bc39ba1f-->
- **Tam çözünürlüklü bağlam $\to$ Genişletme ($d$):** Parametre eklemeden çekirdek bağlantılarını $d$ piksel aralıkla yerleştirir.

<!--en:f589c777-->
::: {.slide title="Dolgusuz Evrişimler Sınır Piksellerini Neden Eksik Örnekler?"}

<!--en:9339a7d9-->
[Sınır Pikseli Kullanımı]{.kicker}

<!--en:06442400-->
Tek bir dolgusuz $k \times k$ katmanda bile çerçevenin sınırına yakın pikseller, iç piksellere kıyasla çok daha az kayan pencereye katılır:

<!--en:4eb9a971-->
- **İç ve köşe eşitsizliği:** Sınırdan $\ge k-1$ uzaklıktaki her iç piksel $k^2$ pencereye ($5 \times 5$ çekirdek için $25$ pencere) katılırken, bir sınır pikseli en fazla $k$ pencerede, bir köşe pikseli ise **yalnızca 1 pencerede** yer alır.

<!--en:6d4d3d27-->
- **Birikimli merkez yanlılığı:** Üst üste dizilmiş katmanlar boyunca dolgusuz evrişimler görüntünün çevresine yakın bilgilerin ağırlığını üstel olarak azaltır.

<!--en:f3365d64-->
::: {.slide title="Sıfır Dolgusu Sınırları ve Çıktı Boyutlarını Geri Kazandırır"}

<!--en:0d99853e-->
[Kenar Başına Simetrik Dolgu]{.kicker}

<!--en:117a0d0a-->
Girdiyi hem üstten hem alttan $p_\textrm{h}$ sıfır satırıyla ve hem soldan hem sağdan $p_\textrm{w}$ sütunla çevrelemek, etkin girdi ızgarasını $(n_\textrm{h} + 2p_\textrm{h}) \times (n_\textrm{w} + 2p_\textrm{w})$ boyutuna genişletir:

<!--en:977dd02e-->
- **Şekil koruyan ("same") dolgu:** $p_\textrm{h} = (k_\textrm{h}-1)/2$ ve $p_\textrm{w} = (k_\textrm{w}-1)/2$ seçimi $k - 1$ küçülmesini dengeleyerek çıktının $n_\textrm{h} \times n_\textrm{w}$ boyutunu korumasını sağlar.

<!--en:5646658d-->
- **Örnek ($3 \times 3$ girdi, $p=1$, $2 \times 2$ çekirdek):** Dolgu boyutu $3 \times 3 \to 5 \times 5$ biçiminde genişleterek $2 \times 2$ yerine $4 \times 4$ çıktı verir.

<!--en:93818bda-->
::: {.slide title="Evrişim Çekirdeklerinin Boyutu Neden Neredeyse Her Zaman Tek Sayıdır?"}

<!--en:bb86dc3f-->
[Simetrik Dolgu Altında Izgara Hizalaması]{.kicker}

<!--en:7b285dec-->
- **Tek $k \in \{1, 3, 5, 7\}$:** $k - 1$ çifttir; dolayısıyla $p = (k-1)/2$ iki tarafı eşit dolgular ve her pencereyi $(i, j)$ girdi pikseline ortalar.

<!--en:6e568516-->
- **Çift $k$ neden kullanışsızdır:** $k - 1$ tektir; bu durum asimetrik dolguyu ($p_{\textrm{left}} \ne p_{\textrm{right}}$) ve katmanlar arasında yarım piksellik koordinat kaymasını zorunlu kılar.

<!--en:557484f9-->
::: {.slide title="Şekil Koruyan Dolgunun Kodda Doğrulanması"}

<!--en:5c731266-->
[Yığın ve Kanal Sarmalayıcı Yardımcı Fonksiyon]{.kicker}

<!--en:62ed7b52-->
Yerleşik 2B evrişim katmanları, yığın ve kanal eksenleri taşıyan 4B tensörler bekler. Yardımcı `comp_conv2d` fonksiyonumuz $(H, W)$ boyutlu 2B bir matrisi tekil yığın/kanal boyutlarıyla sarar ve 2B uzamsal çıktıyı döndürür:

<!--en:ced56228-->
::: {.slide title="Sınır Tuzakları: Koyu Bir Çerçeve Olarak Sıfır Dolgusu"}

<!--en:7fd77227-->
[Örtük Konum Sızıntısı ve Yansıtma/Yineleme Dolgusu]{.kicker}

<!--en:aac66a79-->
- **Sınır kararması ($9 \to 6 \to 4$):** Sıfır dolgusu, derin katmanlara mutlak uzamsal konumu sızdıran yapay bir koyu çerçeve oluşturur.

<!--en:35f2275d-->
- **Üretici çözüm:** Yansıtma veya yineleme dolgusu sınıra kadar sabit yoğunluğu korur.

<!--en:df9ca757-->
::: {.slide title="Adım Aralıklı Evrişimler: Izgarayı Alt Örnekleme"}

<!--en:29df5332-->
[Kayan Pencereyi s > 1 Piksel Kaydırma]{.kicker}

<!--en:b707d505-->
Çekirdeği her pikselde ($s = 1$) değerlendirmek yerine dikey adım aralığı $s_\textrm{h}$ ve yatay adım aralığı $s_\textrm{w}$, pencereyi her adımda $s_\textrm{h}$ satır ve $s_\textrm{w}$ sütun kaydırır:

<!--en:1a429866-->
- **Örnek (dolgulu $3 \times 3$ üzerinde $s_\textrm{h} = 3$, $s_\textrm{w} = 2$):**
  - Sol üst pencere (sol üst gri pencere): $0\cdot 0 + 0\cdot 1 + 0\cdot 2 + 0\cdot 3 = 0$.
  - Sağa 2 sütun kaydırma (sağdaki mavi pencere): $0\cdot 0 + 0\cdot 1 + 1\cdot 2 + 2\cdot 3 = 8$.
  - Aşağı 3 satır kaydırma (alt turuncu pencere): $0\cdot 0 + 6\cdot 1 + 0\cdot 2 + 0\cdot 3 = 6$.

<!--en:e66b8254-->
- **Hesaplama tasarrufu:** Her $s$. satır ve sütunu değerlendirmek, çıktı aktivasyonlarını ve çarpma–toplama işlemlerini $s_\textrm{h} s_\textrm{w}$ çarpanı kadar azaltır.

<!--en:9dd2c78f-->
::: {.slide title="Adım Aralıklı Çıktı Şekli Formülünü Türetme"}

<!--en:03440481-->
[Geçerli Adımları ve Başlangıç Konumunu Sayma]{.kicker}

<!--en:aaa04f58-->
- **Adım sayımı:** $k$ boyutlu ilk pencereyi $0$ indisine yerleştirdikten sonra kalan $n + 2p - k$ piksele $s$ büyüklüğünde $\lfloor (n+2p-k)/s \rfloor$ adım sığar.

<!--en:1319c338-->
- **"Same" dolgusuyla ($2p = k - 1$):** İfade $h_\textrm{o} = \lceil n / s \rceil$ biçimine sadeleşerek çözünürlüğü temiz biçimde $s$ değerine böler.

<!--en:b3420b9f-->
::: {.slide title="Kodda Adım Aralıklı Alt Örnekleme ve Tasarım Örüntüleri"}

<!--en:1987095f-->
[Üç Temel Dolgu ve Adım Aralığı Rejimi]{.kicker}

<!--en:c6bd4b18-->
- **Üç standart rejim:** Çözünürlüğü koruma ($k=3, p=1, s=1$), aşama sınırlarında çözünürlüğü yarıya indirme ($k=3, p=1, s=2$) veya örtüşmeyen belirteçlere bölme ($p=0, s=k$).

<!--en:02004b37-->
::: {.slide title="Adım Aralığı Altında Geometrik Alıcı Alan Büyümesi"}

<!--en:648e90dc-->
[Erken Adım Aralıklarının Sonraki Tüm Çekirdekleri Çarpması]{.kicker}

<!--en:67c223c5-->
- **Birikimli çarpan $\prod_{j < i} s_j$:** Her erken adım aralığı kendisinin üzerindeki tüm katmanların uzamsal erişimini çarpar (ve $p$ dolgusundan bağımsızdır).

<!--en:438b240d-->
- **Doğrusal ve geometrik erişim:** Üç adet $3 \times 3$ katman, $s=(1,1,1)$ ile $r = 7$ kaplarken $s=(2,2,1)$ ile $r = 15$ kaplar.

<!--en:305a4fe8-->
::: {.slide title="Genişletilmiş Evrişimler: Adım Aralığı 1 İken Ayak İzini Büyütme"}

<!--en:bb3c4876-->
[Çekirdek Bağlantılarını d Genişletme Oranıyla Aralama]{.kicker}

<!--en:1b40ed45-->
Bir görev uzamsal çözünürlüğü *kaybetmeden* geniş bir alıcı alan gerektirdiğinde (örneğin piksel bazında anlamsal bölütleme), **genişletme** komşu çekirdek bağlantıları arasına $d - 1$ piksellik boşluklar yerleştirir:

<!--en:512b62ba-->
- **Etkin çekirdek boyutu $k'$:** Genişletme oranı $d$ olan bir $k \times k$ çekirdeğin yayılımı:
  $$k' = k + (k - 1)(d - 1) = d(k - 1) + 1$$

<!--en:f173637d-->
- **Sıfır ek parametre veya FLOP:** $d = 2$ değerinde bir $3 \times 3$ çekirdek, piksel başına $25$ yerine yalnızca **$9$ ağırlık ve $9$ çarpma–toplama** kullanarak $5 \times 5$ ayak izini ($k' = 2(2)+1 = 5$) kaplar.

<!--en:85bc43f9-->
::: {.slide title="Birleşik Şekil Formülü: Dolgu, Adım Aralığı ve Genişletme"}

<!--en:4618cf50-->
[Etkin Çekirdek Boyutu k' = d(k - 1) + 1 Yerine Koyma]{.kicker}

<!--en:e0579832-->
Adım aralıklı çıktı şekli formülünde $k$ yerine $k' = d(k - 1) + 1$ koymak, bir eksen boyunca her evrişim katmanını yöneten tek bir ana denklem verir:

<!--en:fc33cfa0-->
- **Hızlı doğrulama:** Dolgusuz $8 \times 8$ bir girdi ($p=0, s=1$) üzerinde $d=2$ genişletmeli bir $3 \times 3$ çekirdek, $k' = 5$ etkin boyutuna sahiptir ve yoğun bir $5 \times 5$ çekirdekle bire bir aynı $4 \times 4$ çıktı şeklini üretir.

<!--en:4d83de10-->
::: {.slide title="Adım Aralıklı ve Genişletilmiş Kuleler: Erişim ve Yoğunluk"}

<!--en:beaa7f85-->
[(2, 2, 1) Adım Aralıklarıyla (1, 2, 4) Genişletmelerinin Karşılaştırılması]{.kicker}

<!--en:d81317fb-->
Alıcı alan formülümüzde $k_i - 1$ yerine $k'_i - 1 = d_i(k_i - 1)$ koymak, adım aralığı 1 iken genişletme oranlarını $d_i = 2^{i-1}$ biçiminde ikiye katlamanın alıcı alanı **üstel olarak** büyüttüğünü gösterir ($3 \times 3$ çekirdekler için $r = 2^{L+1} - 1$):

<!--en:3e852a96-->
- **(a) Adım aralıklı kule ($s = 2, 2, 1$, $d = 1, 1, 1$):** Her 4. uzamsal konuma alt örnekleyerek $r = 1 + 2 + 4 + 8 = 15$ girdi pikseline ulaşır (2B durumda $16\times$ daha ucuzdur).

<!--en:36154d31-->
- **(b) Genişletilmiş kule ($s = 1, 1, 1$, $d = 1, 2, 4$):** Tam çözünürlükte **her uzamsal konumu** değerlendirirken özdeş bağlantı yapısıyla bire bir aynı $r = 1 + 2(1) + 2(2) + 2(4) = 15$ girdi pikseline ulaşır.

<!--en:652eda86-->
::: {.slide title="Sistem Tuzağı: Genişletmede Izgaralanma Yapaylıkları"}

<!--en:9567807f-->
[Sabit Genişletme Takvimleri Neden Kör Kafesler Oluşturur?]{.kicker}

<!--en:c8829717-->
- **Izgaralanma tehlikesi:** Sabit $d = (4, 4, 4, 4)$ genişletmesi yalnızca $(i+4a, j+4b)$ kaymalarını örnekleyerek $33 \times 33$ kutusu içindeki $1{,}089$ pikselin yalnızca $81$ tanesini ($7.4\%$) okur.

<!--en:1f0f86cf-->
- **İnce yapılara körlük:** $4$ piksellik kafes çizgileri arasına düşen küçük nesneler hiçbir ağırlığa temas etmez.

<!--en:b7405c20-->
- **Üstel çözüm:** İkiye katlanan $d = (1, 2, 4, 8)$ takvimi her boşluğu kapatarak $100\%$ yoğun kapsama sağlar ($r = 31$).

<!--en:8c9c2da1-->
::: {.slide title="Kavram Kontrolü: Şekiller ve Alıcı Alanlar"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:a52334f7-->
Birleşik şekil ve alıcı alan denklemlerine hakimiyetinizi sınayın:

<!--en:93bcee8a-->
1. **Dolgusuz ve dolgulu dizilim:** $28 \times 28$ boyutunda bir görüntü adım aralığı 1 olan üç adet dolgusuz $5 \times 5$ katmandan geçtiğinde çıktı şekli ne olur? Kenar başına hangi $p$ dolgusu üç katman boyunca $28 \times 28$ boyutunu korur?

<!--en:7a44956c-->
2. **ResNet tarzı kök katman:** $224 \times 224$ boyutunda bir görüntü önce bir $7 \times 7$ evrişimden ($p=3, s=2$), ardından bir $3 \times 3$ evrişimden ($p=1, s=2$) geçiyor. Her katmandan sonraki uzamsal çıktı şekli nedir ve ikinci katmandan sonraki bir birimin $r$ alıcı alanı kaçtır?

<!--en:06207387-->
3. **Genişletilmiş şekil koruyan dolgu:** Genişletme oranı $d = 4$ ve adım aralığı $s = 1$ olan bir $3 \times 3$ çekirdek için kenar başına hangi $p$ dolgusu girdi yüksekliğini ve genişliğini korur?

<!--en:d7036035-->
**Yanıtlar:**
(1) Her dolgusuz $5 \times 5$ katman $4$ piksel eksiltir: $28 \to 24 \to 20 \to 16$ ($16 \times 16$). Her kenarda $p = (5-1)/2 = 2$ dolgusu $28 \times 28$ boyutunu korur.
(2) Katman 1 çıktısı: $\lfloor(224+6-7)/2\rfloor + 1 = 112 \times 112$. Katman 2 çıktısı: $\lfloor(112+2-3)/2\rfloor + 1 = 56 \times 56$. Katman 2 sonrası alıcı alan: $r = 1 + (7-1)(1) + (3-1)(2) = 1 + 6 + 4 = 11$ piksel.
(3) Etkin çekirdek boyutu $k' = 4(3-1)+1 = 9$ olduğundan şekil koruyan dolgu kenar başına $p = (k'-1)/2 = 4$ piksel gerektirir.

<!--en:ba43a2dd-->
::: {.slide title="Özet ve Temel Çıkarımlar"}

<!--en:ce12e85f-->
[Alt Bölüm Sentezi]{.kicker}

<!--en:5c38ee2c-->
| Hiperparametre | $n_\textrm{out}$ Çıktı Boyutuna Etkisi | $r$ Alıcı Alanına Etkisi | Sistem ve Mimari Rolü |

<!--en:b8c6b292-->
| **Dolgu (kenar başına $p$)** | Etkin girdi uzunluğuna $2p$ ekler | Yok ($r$ değeri $p$ değerinden bağımsızdır) | Sınır küçülmesini önler; $s=1$ iken $p = (k-1)/2$ değeri $H \times W$ boyutunu korur |

<!--en:b8219f6e-->
| **Adım aralığı ($s$)** | Çıktı uzunluğunu $s$ değerine böler ($\approx \lceil n/s \rceil$) | Sonraki tüm katmanların erişimini $s$ ile çarpar | Aktivasyonları ve MAC sayısını $s^2$ oranında azaltır; alıcı alanı geometrik büyütür |

<!--en:53776224-->
| **Genişletme ($d$)** | Çekirdeği $k \to k' = d(k-1)+1$ biçiminde genişletir | $r$ değerine $d(k-1) \prod_{j<i} s_j$ ekler | Tam çözünürlükte üstel alıcı alan büyümesi ($0$ ek parametre) |

<!--en:5c6bc7dd-->
| **Ana Formül** | $\lfloor (n + 2p - d(k-1) - 1)/s \rfloor + 1$ | $1 + \sum_{i=1}^L d_i(k_i - 1)\prod_{j<i} s_j$ | Tüm 1B, 2B ve 3B evrişim ve ortaklama katmanlarını yönetir |

<!--en:5ec9d0bc-->
**Sıradaki (§{sec_channels}):** Evrişimlerin tek kanallı 2B ızgaralardan girdi ve çıktı kanallarından oluşan 3B dizilimlere genişletilmesi, $c_\textrm{i} c_\textrm{o}$ hesaplama/bellek maliyetinin incelenmesi ve $1 \times 1$ darboğaz katmanlarının kurulması.
