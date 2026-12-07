<!--en:d1b764e3-->
# Verimli Evrişimli Ağlar

<!--en:a3a1ebfa-->
Şimdiye kadar incelediğimiz mimariler, veri merkezi GPU'larını kullanarak akademik doğruluk liderlik tablolarında zirveye yerleşmek üzere tasarlanmıştı. Oysa gerçek dünya uygulamalarında çok sayıda evrişimli ağ; gecikme süresi, bellek ayak izi ve pil tüketiminin katı birer bütçe olduğu akıllı telefonlarda, akıllı kameralarda, otonom araçlarda ve gömülü kartlarda çalışır: kıyaslama doğruluğu ne olursa olsun bütçesini aşan bir model ürün olarak sunulamaz. Kamerasından gelen kareleri gerçek zamanlı sınıflandıran bir telefonu düşünün. VGG-16 tek bir $224 \times 224$ kare için 15.3 milyar çarpma-toplama işlemi gerektirir; bu da saniyede 30 karede saniyede 460 milyar çarpma-toplama demektir, üstelik 138 milyon tek hassasiyetli parametresi cihazdaki diğer tüm uygulamaların yanında 550 MB RAM tüketir. Bir evrişimli ağın maliyetini bir mertebe nasıl küçültebiliriz ve bu durum nasıl bir doğruluk ödünleşimi doğurur?

<!--en:c3fd22ce-->
Bu bölümde verimli evrişimli ağ tasarımının arkasındaki üç temel fikri inceliyoruz. *Çarpanlara ayırma*, her yoğun evrişimi kanal bazlı hafif bir uzamsal filtre ile $1 \times 1$ boyutlu bir kanal karıştırıcısına ayrıştırır. *Ölçekleme ve arama*, güçlü bir yapı taşını sabitleyip aşama derinliklerini, genişliklerini ve girdi çözünürlüğünü sistematik olarak optimize eder. *Yapısal yeniden parametreleme*, kolay optimizasyon için çok dallı bir mimariyi eğitir ve ardından dağıtım aşamasında bu dalları cebirsel olarak tek bir hızlı evrişimde birleştirir. Bu süreçte çarpanlara ayırmayı hem doğruluk hem de gerçek çalışma süresi açısından doğrudan kıyaslıyor ve öğretici bir ders çıkarıyoruz: kuramsal çarpma-toplama sayıları hız hikayesinin tamamını nadiren anlatır ve çarpanlara ayırmanın yoğun bir modeli yalnızca daraltmaktan daha iyi sonuç verip vermeyeceği görevin ölçeğine güçlü biçimde bağlıdır.

<!--en:df769c4e-->
## Derinlemesine Ayrılabilir Ağlar

<!--en:76f7fabc-->
Yoğun uzamsal evrişimler bir evrişimli ağın aritmetik yükünün aslan payını tükettiğinden, verimliliğe giden en doğrudan yol bizzat evrişim katmanını çarpanlara ayırmaktır.

<!--en:03abecf8-->
### Derinlemesine Ayrılabilir Evrişimler

<!--en:0423d65d-->
Standart bir yoğun evrişim $c_\textrm{i} c_\textrm{o}$ ile ölçeklenir; çünkü her çıktı kanalı her girdi kanalını kendine ait uzamsal filtresi üzerinden okur. :numref:`subsec_resnext` içinde ResNeXt mimarisinin gruplu evrişimi, kanalları $g$ ayrık gruba bölüp her çıktı grubunu eşleşen girdi grubuyla sınırlandırarak ve hem ağırlıkları hem de çarpma-toplamaları $g$'ye bölerek bu tam bağlantılı yapıyı kırmıştı. :numref:`fig_conv_groups` üzerinde görüldüğü üzere gruplama, yoğun kanal bağlantı matrisini blok köşegen bir örüntüye dönüştürür.

<!--en:644d83f5-->
![8 girdi ve 8 çıktı kanalı için her çıktı kanalının okuduğu girdi kanalları. Her taralı hücre bir $k_\textrm{h}\times k_\textrm{w}$ çekirdeğidir; $g$ grup bunların $1/g$ kadarını tutar.](../img/conv-groups.svg)

<!--en:768dd916-->
Şimdi gruplamayı uç sınırına kadar götürelim: $g = c_\textrm{i} = c_\textrm{o}$ olsun, yani her grup tek bir kanal içersin. Bu *derinlemesine evrişim*, kanallar arası sıfır karıştırmayla her girdi kanalına bağımsız olarak bir adet $k\times k$ uzamsal filtre uygular; bu da sıfır uzamsal etkileşimle her pikselde tüm kanalları karıştıran $1\times 1$ evrişimin (:numref:`subsec_1x1`) tam tümleyenidir. Derinlemesine bir $k\times k$ evrişim ile *noktasal* (pointwise) bir $1\times 1$ evrişimi arka arkaya bağlamak, hem uzamsal filtrelemeyi hem de kanal karıştırmayı iki ucuz adımda geri kazandırarak *derinlemesine ayrılabilir evrişimi* :cite:`chollet2017xception,howard2017mobilenet` verir. :numref:`fig_conv_depthwise`, bu iki aşamalı çarpanlara ayırmayı yerini aldığı yoğun evrişimle karşılaştırır.

<!--en:67555a41-->
![$3\times 3$ çekirdeklerle üç girdi ve üç çıktı kanalı. Üstte: her çıktı kanalının kendine ait bir çekirdek dizisi aracılığıyla her girdi kanalını okuduğu yoğun evrişim. Altta: derinlemesine evrişim tüm çıktı kanalları için her kanalı ayrı ayrı bir kez filtreler ve noktasal evrişim çıktı kanalı başına bir adet $1\times 1$ çekirdek dizisiyle kanalları karıştırır.](../img/arch-conv-depthwise.svg)

<!--en:43a201dd-->
Tasarrufu nicel olarak hesaplayalım. $h\times w$ boyutlu bir çıktı ve $k\times k$ boyutlu bir çekirdek için yoğun evrişim $hw\cdot c_\textrm{i} c_\textrm{o} k^2$ çarpma-toplama gerektirirken, derinlemesine ayrılabilir çift uzamsal filtreleme için $hw\cdot c_\textrm{i} k^2$ ve noktasal karıştırma için $hw\cdot c_\textrm{i} c_\textrm{o}$ işlem gerektirir. Bunların oranı şöyledir:

<!--en:b265e527-->
ve parametre sayıları için de bire bir aynı oran geçerlidir. :numref:`fig_conv_depthwise` örneğinde ($c_\textrm{i} = c_\textrm{o} = k = 3$) yoğun katman $3 \cdot 27 = 81$ ağırlık kullanırken ayrılabilir çift $27 + 9 = 36$ ağırlık kullanır (oran $1/3 + 1/9 = 4/9$). Bir çıktı kanalı daha eklemek yoğun katmanda 27 yeni ağırlığa mal olurken ayrılabilir katmanda yalnızca 3 ağırlık gerektirir. $c_\textrm{o}$ büyüdüğünde ve $k = 3$ olduğunda oran $1/9$ değerine yaklaşır: hem ağırlıklarda hem de aritmetik işlem sayısında yaklaşık dokuz kat azalma sağlanır.

<!--en:363f2411-->
Doğal olarak bu tasarruf karşılıksız değildir; etkin filtre tensörü üzerindeki yapısal bir kısıttan doğar. Ayrılabilir çift, $c$ girdi kanalına tek bir $\mathbf{D}_c$ uzamsal filtresi uygulayıp ardından filtrelenmiş haritaları skaler $P_{o,c}$ noktasal ağırlıklarıyla doğrusal birleştirdiği için, çekirdekleri $\mathbf{K}_{o,c} = P_{o,c}\,\mathbf{D}_c$ çarpım biçimine zorlanmış bir yoğun evrişime eşdeğerdir. Her çıktı kanalı $c$ girdi kanalı üzerinde (skaler bir katına kadar) aynı uzamsal filtreyi paylaşmak zorundadır; oysa yoğun evrişim her $(o, c)$ çifti için birbirinden bağımsız keyfi bir $k\times k$ filtre öğrenebilir. Verimli ağlar bu kerte-1 kısıtını kabul eder ve serbest kalan bütçeyi daha derin veya daha geniş aşamalara yatırır.

<!--en:d08249f7-->
:eqref:`eq_depthwise_sep_ratio` bağıntısının $(1/128 + 1/9)^{-1} \approx 8.4$ küçülme çarpanı öngördüğü, 128 kanalı 128 kanala eşleyen ek girdisiz bir $3\times 3$ katman için parametre oranını kod üzerinde doğrulayalım.

<!--en:d3afba07-->
Keras katmanları kanallar-sonda düzeninde girdi aldığından aşağıdaki `X` tensörü $(1, 32, 32, c_\textrm{i})$ şeklindedir.

<!--en:b1dd828c-->
Flax katmanları kanallar-sonda düzeninde girdi aldığından aşağıdaki `X` tensörü $(1, 32, 32, c_\textrm{i})$ şeklindedir.

<!--en:9f0aa01c-->
Yoğun katman 147 456 ağırlık kullanırken ayrılabilir çift 17 536 ağırlık kullanır: tam olarak $8.4\times$ azalma.

<!--en:55a23717-->
Gluon çerçevesinde `groups=c_i` argümanı `nn.Conv2D` katmanını derinlemesine evrişime dönüştürür.

<!--en:46aab459-->
PyTorch çerçevesinde `groups=c_i` argümanı `nn.Conv2d` katmanını derinlemesine evrişime dönüştürür; her iki kanal sayısını da tam bölen herhangi bir `groups` değeri gruplu evrişim verir.

<!--en:02da8b14-->
Keras içinde ayrı bir `DepthwiseConv2D` katmanı bulunur; gruplu evrişimler ise `Conv2D` katmanının `groups` argümanını kullanır.

<!--en:87f5ad0a-->
Flax çerçevesinde `feature_group_count=c_i` argümanı `nnx.Conv` katmanını derinlemesine evrişime dönüştürür; bu parametre $g$ grup sayısıdır.

<!--en:692d2590-->
### MobileNet

<!--en:2e418b6b-->
*MobileNet* :cite:`howard2017mobilenet`, derinlemesine ayrılabilir evrişimleri eksiksiz bir mobil sınıf omurgaya ölçekledi. Tek bir yoğun gövde evrişiminden sonra her katman :numref:`fig_dws_block` içindeki bloğu kullanır: derinlemesine bir $3 \times 3$ evrişim ve ardından noktasal bir $1 \times 1$ evrişim; her ikisinin de arkasından yığın normalleştirme ve ReLU gelir. Uzamsal alt örnekleme (ayrı ortaklama katmanlarından kaçınarak) doğrudan adım aralığı 2 olan derinlemesine evrişimlerle gerçekleştirilir ve model NiN mimarisinin küresel ortalama ortaklaması ile tek bir doğrusal katmanla (:numref:`sec_nin`) sonlanır. ImageNet üzerindeki getirisi çarpıcıydı: MobileNet yalnızca 0.57 milyar çarpma-toplama ve 4.2 milyon parametre kullanarak ($27\times$ daha az aritmetik ve $33\times$ daha az parametre) VGG-16 modeline bir yüzde puan kadar yaklaştı (%71.5 karşısında %70.6 ilk-1 doğruluğu).

<!--en:7d025d59-->
![$c_\textrm{i}$ kanaldan $c_\textrm{o}$ kanala derinlemesine ayrılabilir bir blok. Derinlemesine $3 \times 3$ evrişim her girdi kanalını ayrı ayrı filtreler; noktasal $1 \times 1$ evrişim her konumda kanalları karıştırır; her evrişimi yığın normalleştirme ve ReLU izler.](../img/arch-dws-block.svg)

<!--en:4e6314e8-->
### Ters Darboğaz

<!--en:8f1af9d0-->
Klasik bir ResNet veya ResNeXt darboğazının (:numref:`subsec_resnext`) uzamsal filtresinden önce kanalları *sıkıştırdığını* hatırlayın: pahalı yoğun $3 \times 3$ evrişim hesaplanabilir kalsın diye bir $1 \times 1$ katman geniş bir gösterimi dar bir alt uzaya sıkıştırır, ikinci bir $1 \times 1$ katman da tekrar dışarı genişletir. Ne var ki $3 \times 3$ katman *derinlemesine* olduğunda bu mantık tamamen tersine döner. Derinlemesine evrişim geniş öznitelik haritalarında bile ucuzdur ve kanal başına yalnızca tek bir uzamsal filtre öğrendiğinden yüksek genişlikte çalışmaktan doğrudan yarar sağlar.

<!--en:a8fa9a28-->
Bu nedenle *MobileNetV2* :cite:`sandler2018mobilenetv2` darboğazı *tersine çevirir*. Artık anayolu dar kalır (örneğin 24 kanal); blok içinde bir $1 \times 1$ genişletme bunu altı katına çıkararak 144 kanala yükseltir, derinlemesine bir $3 \times 3$ evrişim bu genişletilmiş uzayı filtreler ve doğrusal bir $1 \times 1$ izdüşüm tekrar 24 kanala sıkıştırır. Kritik olarak, son izdüşüm ReLU içermez: çok ince bir darboğaza ReLU uygulamak negatif koordinatları sıfırlar ve sonraki katmanların bir daha kurtaramayacağı bilgileri kalıcı olarak siler. :numref:`fig_inverted_bottleneck` standart ve ters darboğazları yan yana koyar.

<!--en:e017f202-->
![Bir ResNet darboğaz bloğu (sol panel) ve bir MobileNetV2 ters darboğazı (sağda); girdi alttadır. Darboğaz, yoğun bir $3 \times 3$ evrişim için 256 kanalı 64 kanala daraltır ve yeniden genişletir. Ters darboğaz ise kanal başına tek filtre öğrenen derinlemesine $3 \times 3$ evrişim için 24 kanalı 144 kanala genişletir ve ReLU olmadan tekrar 24 kanala izdüşürür; artık bağlantı ince uçları birleştirir.](../img/arch-inverted-bottleneck.svg)

<!--en:9fe940b3-->
Artık kısayol geniş iç kısımlar yerine ince uçları birbirine bağladığından, bloklar arasında bellekte yalnızca küçük tensörler tutulur; bu durum, aktivasyon RAM kapasitesinin ağırlıklar için ayrılan kalıcı depolamadan çoğu zaman daha kısıtlı olduğu mobil işlemcilerde büyük bir kazançtır. Tam olarak bu ters darboğaz geometrisiyle (daha büyük $7 \times 7$ derinlemesine çekirdeğin başa alınmış haliyle) ConvNeXt içinde (:numref:`sec_convnext`) yeniden karşılaşacağız.

<!--en:2137ad92-->
### Mini-MobileNet

<!--en:92cf26f6-->
Derinlemesine ayrılabilir çarpanlara ayırmayı Fashion-MNIST üzerinde doğrudan sınamak için, bizzat çarpanlara ayırma adımını ön planda tutacak biçimde :numref:`fig_dws_block` içindeki sade bloğu kullanan derli toplu bir MobileNetV1 tarzı ağ kuruyoruz. Her evrişimi yığın normalleştirme izlediğinden tüm evrişimlerde ek girdi kullanılmaz ve tüm evrişim ile doğrusal ağırlıklarda He ilklemesi (:numref:`sec_numerical_stability`) uygulanır.

<!--en:27895821-->
VGG mimarisinde olduğu gibi (:numref:`sec_vgg`), mimari `(out_channels, stride)` çiftlerinden oluşan bir liste halinde temizce tanımlanır. Adım aralığı 2 olan bir $3 \times 3$ gövde tek kanallı girdiyi yarı çözünürlükte 32 kanala çıkarır; ardından yedi derinlemesine ayrılabilir blok kanalları ikiye katlayıp uzamsal çözünürlüğü üç kez yarıya indirir; küresel ortalama ortaklama ve doğrusal başlık ise on sınıf logitini üretir.

<!--en:2ce722e9-->
Burada ayrıca optimize ediciyi 0.9 momentumlu SGD olarak güncelliyoruz; bu yöntem geçmiş gradyanların üstel ağırlıklı hareketli ortalamasını biriktirerek etkin adım büyüklüklerinin aynı öğrenme oranındaki yalın SGD adımının on katına kadar çıkmasını sağlar (:numref:`sec_momentum`). Optimize edicideki bu değişiklik nedeniyle buradaki ham doğrulukları :numref:`sec_resnet` içindeki yalın SGD ile eğitilmiş ResNet-18 sonuçlarıyla doğrudan karşılaştırmayın. Önceki gibi öğrenme oranı, her çerçevenin ısınmasız yerleşik kosinüs çizelgeleyicisini kullanarak `num_steps` eğitim adımı (10 dönem için 4690 mini yığın) boyunca bir yarım kosinüs eğrisi (:numref:`sec_alexnet`) üzerinde pürüzsüzce sıfıra iner.

<!--en:ba2d0b68-->
`MiniMobileNet` modelinin eğitilebilir parametrelerini sayalım ve yoğun karşılığıyla kıyaslayalım; sonraki bölümlerde yeniden kullanmak üzere `num_params` fonksiyonunu `d2l` içine kaydediyoruz.

<!--en:3fc40ed4-->
`MiniMobileNet` 542 474 eğitilebilir parametre içerir. Her ayrılabilir bloğu aynı genişlikler arasında sıradan yoğun bir $3 \times 3$ evrişimle değiştirmek yalnızca bu yedi blokta $9 \sum_l c_{\textrm{i},l}\, c_{\textrm{o},l} = 4{,}663{,}296$ ağırlık gerektirirdi; bu da ayrılabilir katmanlarımızdaki 530 528 ağırlığın $8.8\times$ katıdır ve kanal genişliği 512 değerine ulaştıkça asimptotik $9\times$ tavanına yaklaşır.

<!--en:99381c15-->
### Aritmetik, Doğruluk ve Süre

<!--en:e9057bcb-->
Çarpanlara ayırma doğruluktan ne kadar ödün verir ve gerçek çalışma süresinde fiilen ne kadar hız satın alır? Bunu görmek için önce `MiniMobileNet` modelinin *parametre sayısıyla* eşleştirilmiş yoğun bir VGG tarzı ağ (:numref:`sec_vgg`) olan `VGGSmall` modelini kuruyoruz. Her yoğun $3 \times 3$ katman ayrılabilir bir bloğun yaklaşık dokuz katı ağırlık kullandığından, parametre bütçesini eşitlemek `MiniMobileNet` modelinin 512 kanala çıktığı yerde `VGGSmall` modelini 128 kanalla sınırlar. Her iki model de yığın normalleştirmeyi, He ilklemesini, küresel ortalama ortaklama başlığını ve bire bir aynı eğitim çizelgesini paylaşır. Parametreleri eşitlemenin hem katman türünün hem de kanal genişliğinin birlikte değişmesine izin verdiğini unutmayın.

<!--en:42b473c7-->
Eğitimi başlatmadan önce $96 \times 96$ girdiler üzerindeki tam çarpma-toplama sayılarını hesaplayalım. "Aynı" (same) dolgusu ve $s$ adım aralığıyla $h \times h$ boyutlu bir girdi $\lceil h/s \rceil$ kenar uzunluğuna eşlenir ve $g$ gruplu bir $k \times k$ evrişim çıktı elemanı başına $k^2 c_\textrm{i} / g$ çarpma-toplama harcar.

<!--en:9bb59df6-->
Parametre sayıları eşleşmesine rağmen `VGGSmall` görüntü başına 385 milyon çarpma-toplama yürütürken `MiniMobileNet` yalnızca 50 milyon işleme ihtiyaç duyar: $7.7\times$ daha az aritmetik. Bu uçurum her modelin ağırlıklarını *nereye* yerleştirdiğini yansıtır: `VGGSmall` yoğun filtreleri $96 \times 96$ ile $24 \times 24$ arasındaki yüksek çözünürlüklü öznitelik haritalarına uygularken, `MiniMobileNet` ağırlıklarının yaklaşık dörtte üçü minik $6 \times 6$ ızgaralar üzerinde çalışan son iki noktasal katmanda oturur.

<!--en:f0b54cc4-->
Bununla birlikte uç donanımlarda belirleyici karşılaştırma *eşit aritmetik* bütçesinde yapılır. `VGGSmall` modelini `MiniMobileNet` modelinin 50 milyon çarpma-toplama düzeyine indirmek için her kanal sayısını ~2.8 çarpanıyla `(11, 23, 46, 46)` değerlerine küçültüyoruz (yukarıdaki `narrow`); geriye yalnızca 76 000 parametre, yani `MiniMobileNet` ağırlık sayısının yedide biri kalır. Her üç modeli de $96 \times 96$ Fashion-MNIST üzerinde 10 dönem boyunca eğitelim.

<!--en:5877a09f-->
İşlem sayıları geçen süreyi değil aritmetiği ölçer. Çarpma-toplama işlemlerinin gerçek gecikme süresine nasıl yansıdığını görmek için GPU üzerinde 128 görüntülük yığınlarla çıkarım ileri geçişlerini kıyaslıyoruz; saati okumadan önce bir kez ısınma çalıştırıp cihazı eşzamanlıyoruz (:numref:`subsec_async_dispatch`).

<!--en:65b3d15b-->
:numref:`tab_dws_vs_dense`, tekrarlanan çalıştırmalar üzerinden üç modelin tamamını özetleyerek doğrulama doğruluğunun yanında her modelin `MiniMobileNet` süresine göre normalleştirilmiş ileri geçiş gecikmesini raporlar.

<!--en:afc4bc70-->
:Mini-MobileNet ile yaklaşık aynı parametre sayısına sahip yoğun bir VGG tarzı ağın ve yaklaşık aynı çarpma-toplama sayısına sahip dar bir ağın karşılaştırması ($96 \times 96$ çözünürlükte Fashion-MNIST, 10 dönem; tekrarlanan çalıştırmalar üzerinden doğrulama doğruluğu ve ileri geçiş süre oranı).

<!--en:3f3239aa-->
| Model | Parametre | Çarpma-toplama | Doğrulama doğruluğu | İleri geçiş süresi |

<!--en:5accfe08-->
| Mini-MobileNet | 542 474 | 50.3 milyon | %91–92 | 1 |

<!--en:84a10f56-->
| VGG tarzı | 583 594 | 384.9 milyon | %93.5–94 | 2–3.5 |

<!--en:e0caa43a-->
| VGG tarzı, dar | 75 854 | 49.1 milyon | %93 | 0.5–0.8 |

<!--en:a54a2084-->
:numref:`tab_dws_vs_dense` sonuçlarından üç temel ders öne çıkar:

<!--en:47dec844-->
1. **Parametreleri eşitlemek hesaplamayı eşitlemek değildir:** ~550 bin parametrede `VGGSmall`, $7.7\times$ daha fazla çarpma-toplama yaparken (açılış aşamasında tam $96 \times 96$ çözünürlüğü koruyarak ve kısıtsız yoğun çekirdekler öğrenerek) `MiniMobileNet` modelini ~2 yüzde puan geride bırakır.

<!--en:350d827e-->
2. **Küçük bir veri kümesinde eşit aritmetikte daraltmak çarpanlara ayırmayı yener:** `VGGSmall` modelini 50 milyon çarpma-toplamaya küçültmek (`VGG-style, narrow`, 76 bin parametre) `MiniMobileNet` modelini ~1 puan geçer *ve* daha hızlı çalışır. :eqref:`eq_depthwise_sep_ratio` uyarınca derinlemesine çarpanlara ayırma en çok yüksek kanal sayılarında karşılığını verir ($c = 11$ için $5\times$, $c = 512$ için yaklaşık $9\times$ tasarruf); 10 sınıflı Fashion-MNIST dar yoğun katmanlara rahatça sığarken, 1000 sınıflı ImageNet yoğun bir evrişimli ağı daraltmanın kapasiteyi aç bıraktığı geniş aşamalar gerektirir.

<!--en:1e9eb4dd-->
3. **Çarpma-toplama sayısı GPU gerçek gecikme süresi için zayıf bir göstergedir:** $7.7\times$ aritmetik azalma yalnızca $2\text{--}3.5\times$ hızlanma sağlar; çünkü yoğun bir $3 \times 3$ katman girdi okuması başına $9c_\textrm{o}$ çarpma-toplama yaparken (yüksek aritmetik yoğunluk), derinlemesine bir $3 \times 3$ katman girdi okuması başına yalnızca 9 çarpma-toplama yapar ve GPU'yu bellek bant genişliği darboğazında bırakır.

<!--en:cd448cb3-->
## Ölçekleme ve Arama

<!--en:a3ca54f7-->
MobileNet verimli bir yapı taşını sabitler ve aşama genişliklerini elle seçer. Bunu iki doğal soru izler: daha fazla hesaplama gücü erişilebilir olduğunda temel bir mimariyi nasıl yukarı ölçeklemeliyiz ve otomatik optimizasyon aşama genişliklerini, derinliklerini ve çözünürlüklerini insan deneme-yanılmasından daha iyi seçebilir mi?

<!--en:af2c2a66-->
### Bileşik Ölçekleme

<!--en:be09a483-->
Hesaplama maliyetini saymak ölçekleme sorusunu hemen netleştirir: bir evrişimli ağın aritmetik yükü derinlikle doğrusal, kanal genişliğiyle karesel ($c_\textrm{i} c_\textrm{o}$ üzerinden) ve girdi çözünürlüğüyle karesel ($hw$ üzerinden) büyür. Tek bir boyutu tek başına zorlamak hızla azalan verime çarpar: minik görüntüler üzerindeki çok derin bir model analiz edecek ince ayrıntı bulamazken, yüksek çözünürlüklü görüntüler alıcı alanların büyük nesneleri kapsayabilmesi için daha fazla katman gerektirir. *Bileşik ölçekleme* :cite:`tan2019efficientnet` her üç boyutu eşzamanlı ölçekler: her ölçekleme adımı derinliği 1.2, genişliği 1.1 ve çözünürlüğü 1.15 ile çarparak toplam hesaplamayı kabaca iki katına çıkarır ($1.2 \cdot 1.1^2 \cdot 1.15^2 \approx 1.92$). Tek bir tam sayı ayar düğmesi artık koca bir model ailesi üretir: üç adım, yaklaşık $7\times$ hesaplama maliyetiyle $1.5\times$ daha büyük görüntüler üzerinde $1.7\times$ daha derin ve $1.3\times$ daha geniş bir ağ ortaya çıkarır.

<!--en:2c425c8f-->
### Mimari Arama

<!--en:147c0036-->
Temel ağın kendisini tasarlamak için EfficientNet, doğruluğu çarpma-toplama sayısına karşı dengeleyen bir amaç fonksiyonunu optimize ederek üst üste dizilmiş ters darboğaz blokları üzerinde *sinir mimarisi araması* (NAS) kullandı. GPU süre kıyaslamamızın az önce gösterdiği gibi kuramsal çarpma-toplama sayılarını optimize etmek gerçek donanımı yanıltabilir. *EfficientNetV2* :cite:`tan2021efficientnetv2`, arama amacında çarpma-toplamaların yerine ölçülen eğitim hızını ve parametre sayısını koydu; dikkat çekici biçimde arama algoritması erken yüksek çözünürlüklü aşamalardaki derinlemesine blokları, daha fazla aritmetik işlem yapmalarına karşın hızlandırıcılarda daha çabuk çalışan standart yoğun $3 \times 3$ evrişimlerle otomatik olarak değiştirdi. Her iki nesilde de çekirdek yapı taşlarını insan mühendisliği tasarlarken aşamalar arasındaki genişlik, derinlik ve çözünürlük dağılımını otomatik arama belirledi.

<!--en:64310170-->
### Sıkıştır ve Uyar Kapıları

<!--en:41fc5d22-->
EfficientNet'in aradığı ters darboğaz blokları, derinlemesine evrişimden hemen sonra fazladan hafif bir modül daha içerir: bir *sıkıştır ve uyar* (squeeze-and-excitation, SE) kapısı :cite:`Hu.Shen.Sun.2018`. Evrişim bilgiyi yalnızca yerel bir uzamsal pencere üzerinden toplarken, SE kapısı ağın küresel görüntü bağlamını kullanarak öznitelik kanallarının tamamını dinamik olarak yeniden ağırlıklandırmasını sağlar. Küresel ortalama ortaklama yoluyla $c$ kanalın her birini tek bir skalere *sıkıştırır*, bu $c$ boyutlu özeti minik iki katmanlı bir darboğaz MLP yapısından geçirir (ReLU ile $c/r$ gizli genişliği, sigmoid ile $c$ çıktı genişliği; yani *uyarma* adımı) ve öznitelik haritasının her kanalını $(0, 1)$ aralığında kestirilen kapı değeriyle ölçekler. $r$ küçültme oranıyla MLP yalnızca ~$2c^2/r$ parametre ekler ve her piksel yerine görüntü başına tek bir vektör üzerinde çalıştığından aritmetik maliyeti ihmal edilebilir düzeydedir. Kavramsal olarak SE, :numref:`chap_attention` içindeki genel dikkat katmanlarının habercisi olan basit bir kanal bazlı dikkat mekanizması gibi davranır.

<!--en:b40dde8f-->
SE kapıları neredeyse sıfır hesaplama maliyetiyle tutarlı doğruluk artışları sağladığından MobileNetV3 ve RegNetY (:numref:`sec_cnn-design`, burada Alıştırma :exref:`ex_cnn-design-regnety` RegNet mimarisine SE ekler) genelinde yer alır. Bir SE bloğunu gerçekleştirmek yalnızca birkaç satır sürer: küresel ortaklama, iki doğrusal katman ve kanal bazlı yeniden ölçekleme.

<!--en:d04b00ef-->
$c = 32$ ve $r = 4$ seçildiğinde SE modülü tam tensör şeklini korurken yalnızca $2 \cdot 32^2 / 4 = 512$ ağırlık ve 40 ek girdi ekler; böylece herhangi bir bloğun içine sorunsuzca yerleştirilebilir.

<!--en:3816b7ca-->
## Yapısal Yeniden Parametreleme

<!--en:f5df6932-->
### RepVGG Bloğu

<!--en:a63a231f-->
ResNet (:numref:`sec_resnet`), kısayol bağlantılarına sahip çok dallı blokların yalın ardışık yapılara kıyasla çok daha kolay optimize edildiğini ortaya koydu. Ancak çıkarım zamanında paralel dallar ciddi bir sistem ek yükü taşır: her dal ayrı ayrı başlatılmalı ve toplama noktasına kadar bellekte canlı tutulmalıdır; bu da donanım kullanım verimini düşürür. Buna karşılık üst üste dizilmiş yalın ardışık $3 \times 3$ evrişimler hızlandırıcılar için idealdir: katman başına yüksek düzeyde optimize edilmiş tek bir yoğun çekirdek ve canlı tutulan tek bir aktivasyon tamponu yeterlidir. *RepVGG* :cite:`ding2021repvgg` eğitim topolojisini çıkarım topolojisinden ayırarak her iki dünyanın en iyi yanlarını birleştirir. Eğitim sırasında her katman ReLU öncesinde üç paralel dalı toplar: her biri kendi yığın normalleştirmesine sahip bir $3 \times 3$ evrişim, bir $1 \times 1$ evrişim ve bir birim dönüşüm yolu (:numref:`fig_repvgg_reparam`). Eğitim bittiğinde her dal girdisine göre tamamen doğrusal olduğundan, üçü birden cebirsel olarak tam aynı fonksiyonu hesaplayan *tek bir $3 \times 3$ evrişimde birleştirilir*. Çok dallı bir artık ağı eğitir, hızlı ve yalın bir VGG yapısı dağıtırız.

<!--en:224c6169-->
![Yapısal yeniden parametreleme. Eğitim zamanında her RepVGG katmanı, her biri yığın normalleştirmeli bir $3 \times 3$ evrişim, bir $1 \times 1$ evrişim ve bir birim dönüşümden oluşan üç dalı toplar. Çıkarım için dallar ek girdili tek bir $3 \times 3$ evrişim içine katlanır; iki ağ aynı fonksiyonu hesaplar.](../img/arch-repvgg-reparam.svg)

<!--en:0eb460b2-->
### Dalları Birleştirme

<!--en:cb473a65-->
Üç dalın tamamını tek bir evrişimde toplamak üç basit doğrusal cebir adımı gerektirir. İlk olarak çıkarım kipinde yığın normalleştirme, kanal bazlı sabit bir afin dönüşümdür: hareketli ortalama $\mu_o$ değerini çıkarır, $\sqrt{\sigma_o^2 + \epsilon}$ değerine böler, $\gamma_o$ ile çarpar ve $\beta_o$ ekler. Bu afin dönüşümü doğrudan $\mathbf{W}$ çekirdekli ve $b_o$ ek girdili ($o$ çıktı kanalıyla indekslenen) bir önceki evrişimin içine yedirmek eşdeğer birleştirilmiş çekirdeği ve ek girdiyi verir:

<!--en:cde7613e-->
Her çıktı kanalının çekirdeği yalnızca kendi normalleştirme çarpanıyla ölçeklenirken birleştirilmiş ek girdi girdiden bağımsız tüm kaymaları içine alır (örneğin $\gamma_o = 2$, $\sigma_o^2 + \epsilon = 16$, $\mu_o = 1$, $\beta_o = 1$ ve $b_o = 0$ değerleri $\hat{\mathbf{W}}_o = \mathbf{W}_o / 2$ ve $\hat{b}_o = 1 - 0.5 = 0.5$ verir). `RepVGGBlock` evrişimleri ek girdi taşımadığından aşağıdaki `fuse_bn` fonksiyonu $b_o = 0$ durumunu gerçekleştirir. Burada BN katlama işlemi tamamen geneldir ve çıkarım derleyicileri her `Conv + BN` çiftine bunu rutin olarak uygular.

<!--en:3a411048-->
İkinci olarak kalan iki dalı $3 \times 3$ evrişimler biçiminde yazarız: $1 \times 1$ çekirdek, merkezinin çevresine bir piksellik sıfır dolgusu eklenmiş bir $3 \times 3$ çekirdekten ibarettir; birim dönüşüm ise $\mathbf{W}^{\textrm{id}}_{o,i}$ çekirdeği $i = o$ iken merkez konumda 1, diğer her yerde 0 olan bir $3 \times 3$ evrişimdir. Üçüncü olarak evrişimin doğrusallığı gereği aynı girdi üzerindeki üç paralel evrişimin çıktılarını toplamak, çekirdeği üç katlanmış çekirdeğin toplamı ve ek girdisi üç katlanmış ek girdinin toplamı olan tek bir evrişimle bire bir aynıdır (:numref:`fig_repvgg_kernels`).

<!--en:888fb74f-->
![Her dala yığın normalleştirme katlandıktan sonra $i = o$ girdi kanalına uygulanan bir $o$ çıktı kanalının çekirdekleri (örnek değerler; katlama sonrasında birim dönüşümün merkez elemanı 1 yerine $\gamma_o/\sqrt{\sigma_o^2+\epsilon}$ olur). Dolgulu $1 \times 1$ çekirdek ve birim çekirdek yalnızca merkezde sıfırdan farklıdır; dolayısıyla birleştirilmiş çekirdek $3 \times 3$ dalından yalnızca merkezde ayrılır. $i \neq o$ için birim çekirdek sıfırdır.](../img/arch-repvgg-kernels.svg)

<!--en:2359a2f7-->
Birleştirme işlemi çıkarım kipindeki hareketli istatistiklere dayandığından `fuse_block` fonksiyonunu titizlikle sınıyoruz: ilk adımda birkaç eğitim yığınını (ortalama 1, standart sapma

<!--en:eefd35e9-->
2) `RepVGGBlock` içinden geçirerek hareketli istatistiklerinin 0 ve 1 değerlerinden uzaklaşmasını sağlıyor, :eqref:`eq_bn_fold` içindeki her terim sınansın diye $\gamma_o$ ve $\beta_o$ parametrelerini rastgeleleştiriyor ve ardından yeni veriler üzerinde çıkarım kipindeki çok dallı blok ile birleştirilmiş tek evrişim arasındaki en büyük mutlak farkı karşılaştırıyoruz.

<!--en:bb4f4ead-->
TensorFlow güncel NVIDIA GPU'larında float32 evrişimleri varsayılan olarak azaltılmış hassasiyetli TF32 biçiminde çalıştırır (:numref:`sec_numerics`). Kontrolün evrişim yuvarlamasını değil birleştirme işlemini ölçmesi için TF32'yi kapatıyoruz.

<!--en:1dc72969-->
En büyük fark $10^{-6}$ mertebesindedir (saf tek hassasiyetli kayan nokta yuvarlama hatası); bu da tam işlevsel eşdeğerliği doğrular. Ağırlık sayısı yalnızca onda bir oranında düşse de ($10c^2$ değerinden $9c^2$ değerine), çalışma zamanı yürütmesi çarpıcı biçimde sadeleşir: iki evrişim, üç normalleştirme, iki toplama ve üç eşzamanlı öznitelik tamponunun yerini tek bir yoğun evrişim ile tek bir canlı aktivasyon tensörü alır.

<!--en:29e6fc49-->
### Birleştirme Sonrası Nicemleme

<!--en:d7545c91-->
Gerçek dünya dağıtımı, tam kayan nokta cebirinin gözden kaçırdığı ince bir uyarıyı gündeme getirir. Enerji ve bellek bant genişliğinden tasarruf etmek amacıyla uç hızlandırıcılar ağırlıkları ve aktivasyonları yaygın biçimde 8 bitlik tam sayılara nicemleyerek her tensörün dinamik aralığını eşit aralıklı yalnızca 256 seviyeye eşler. RepVGG'nin birleştirilmiş çekirdeği, katlama sonrası ölçekleri mertebelerce farklılaşabilen bağımsız yığın normalleştirmeli üç dalı topladığından, birleştirilmiş ağırlıklar ve aktivasyonlar çoğu zaman 256 ayrık kutunun zayıf temsil ettiği ağır kuyruklu dinamik aralıklar geliştirir. Etkisi yıkıcı olabilir: saf eğitim sonrası 8 bit nicemleme, birleştirilmiş bir RepVGG-B0 modelinin ImageNet ilk-1 doğruluğunu %75.1 düzeyinden %40.2 düzeyine düşürürken standart bir ResNet yalnızca bir puanın kesri kadar kayıp yaşar :cite:`chu2024qarepvgg`. Eğitim sırasında dal ölçeklerini düzenlileştirmek sorunu çözer ve önemli bir mühendislik dersi bırakır: FP32'de tam cebirsel eşdeğerlik, düşük hassasiyetli nicemleme altında eşdeğerliği garanti etmez.

<!--en:30ac03ff-->
## Özet

<!--en:50fe9e47-->
Verimli evrişimli ağlar gecikme süresi, bellek ve enerjiyi doğruluğun yanında birinci sınıf tasarım hedefleri konumuna yükseltir. Derinlemesine ayrılabilir evrişimler uzamsal filtrelemeyi kanal karıştırmadan ayırarak katman maliyetini yoğun bir evrişimin $1/c_\textrm{o} + 1/k^2$ kesrine indirirken, MobileNetV2'nin ters darboğazı doruk aktivasyon belleğini en aza indirmek için artık anayolu dar tutar. Fashion-MNIST üzerinde `MiniMobileNet`, $7.7\times$ daha az çarpma-toplama yaparken parametre sayısı eşleştirilmiş yoğun bir ağın yaklaşık iki puan gerisinde kalır, ancak düşük yoğunluklu derinlemesine katmanlar bellek bant genişliği darboğazına takıldığı için yalnızca $2\text{--}3.5\times$ daha hızlı çalışır; üstelik yoğun ağı aynı aritmetik bütçeye daraltmak bu küçük görevde `MiniMobileNet` modelini hem doğrulukta hem de hızda geride bırakır. Katman çarpanlara ayırmasının ötesinde bileşik ölçekleme ve gecikme duyarlı mimari arama aşamalar arasında derinlik, genişlik ve çözünürlüğü paylaştırır; sıkıştır ve uyar kapıları ihmal edilebilir aritmetik maliyetle küresel kanal yeniden ağırlıklandırması ekler; yapısal yeniden parametreleme ise çıkarım zamanında hızlı yalın evrişimlere katlanan çok dallı bloklar eğitir (birleştirme sonrası nicemleme için dikkatli olunmalıdır). Elle yapılan verimlilik tasarımlarını ve tekil model aramalarını incelediğimize göre, sırada eğitim reçeteleri, sistematik ResNet modernleştirmesi ve topluluk düzeyinde mimari tasarım uzayları var.

<!--en:2294243a-->
## Alıştırmalar

<!--en:0e537f07-->
1. **Gruplar arası kanal permütasyonu (ShuffleNet).** ● Gruplu evrişimler yoğun $1 \times 1$ ağırlıklar olmadan da karıştırılabilir :cite:`Zhang.Zhou.Lin.ea.2018`. Gruplu bir $k \times k$ evrişimin ($c_\textrm{i} \to c_\textrm{o}$ kanal, $g$ grup) ardından $c_\textrm{o}$ ara kanalın sabit bir permütasyonunu ve ikinci bir gruplu evrişimi ($c_\textrm{o} \to c_\textrm{o}$, $g$ grup) uygulayın. Bir permütasyonun ikinci katmandaki her çıktı kanalının tüm $c_\textrm{i}$ girdi kanalına bağlı olmasını sağladığı $g$ ve $c_\textrm{o}$ koşulunu bulun ve bu permütasyonu açık biçimde kurun.

<!--en:b8d1a2e9-->
1. [code] **Genişlik çarpanı.** `MiniMobileNet` modeline her aşamanın kanal sayısını $m$ ile ölçekleyen bir $m$ genişlik çarpanı ekleyin :cite:`howard2017mobilenet`. Parametre sayısının ve çarpma-toplamaların $m$ ile nasıl ölçekleneceğini öngörün ve `num_params` ile `mobilenet_macs` kullanarak $m = 0.5$ noktasında öngörünüzü doğrulayın.
   :exlabel:`ex_efficient-convnets-width-multiplier`

<!--en:25356823-->
1. [code] **Ek girdili yığın normalleştirmeyi katlamak.** :eqref:`eq_bn_fold` bağıntısını kullanarak `fuse_bn` fonksiyonunu sıfırdan farklı bir $b_o$ ek girdisi taşıyan önceki evrişimi kapsayacak biçimde genişletin ve çıkarım kipindeki `Conv + BN` çiftinin tek katlanmış evrişimle $10^{-6}$ hassasiyetinde uyuştuğunu sayısal olarak doğrulayın. Yığın normalleştirme *eğitim* kipinde çalışırken neden hiçbir sabit çekirdek ve ek girdi çifti `Conv + BN` çıktısını yeniden üretemez?

<!--en:9393b933-->
1. [code] **MobileNetV2 ters darboğazı.** ● MobileNetV2 :cite:`sandler2018mobilenetv2`, :numref:`fig_dws_block` içindeki bloğu bir ters darboğazla değiştirir: $t = 6$ çarpanlı bir $1 \times 1$ genişletme, derinlemesine bir $3 \times 3$ evrişim, *doğrusal* bir $1 \times 1$ izdüşüm ve girdi ile çıktı şekilleri eşleştiğinde bir artık kısayol.
    1. $t = 6$ ile ters darboğaz bloğunu gerçekleştirin ve toplam parametre sayısı 542 474 civarında kalacak biçimde aşama genişliklerini seçerek `MiniMobileNet` bloklarını bu blokla değiştirin. :numref:`tab_dws_vs_dense` düzeneği altında eğitin ve doğrulama doğruluğu ile ileri geçiş gecikmesini `MiniMobileNet` karşısında karşılaştırın.
    1. Son $1 \times 1$ izdüşümden sonra bir ReLU ekleyin, hem doğrusal hem de ReLU türevlerini üçer kez eğitin ve bu ölçekte doğrusal izdüşümün ReLU izdüşümünü geçip geçmediğini kontrol edin.
    1. $96 \times 96$ boyutlu bir girdi için her bloğun girdi, çıktı ve genişletilmiş iç tensöründeki eleman sayılarını tablolaştırın. Genişletme ve derinlemesine filtrelemeyi kanal kanal birleştiren veya döşeyen bir çıkarım motorunun neden tam genişletilmiş tensörü RAM üzerinde hiçbir zaman bütünüyle oluşturmak zorunda kalmadığını açıklayın.

<!--en:0ed4abbf-->
1. [code] **Aritmetik yoğunluk ve yığın boyutu.** ● `MiniMobileNet`, `VGGSmall` modelinden $7.7\times$ daha az çarpma-toplama yapar; buna karşın :numref:`tab_dws_vs_dense` içindeki GPU ileri geçişi yalnızca $2\text{--}3.5\times$ daha hızlıdır.
    1. Bir katmanın aritmetik yoğunluğunu, çarpma-toplama sayısının okuduğu ve yazdığı toplam tensör elemanı sayısına (ağırlıklar + girdi aktivasyonları + çıktı aktivasyonları) bölümü olarak tanımlayın. `MiniMobileNet` modelinin her aşaması için derinlemesine evrişimin, noktasal evrişimin ve eşdeğer yoğun $3 \times 3$ evrişimin aritmetik yoğunluğunu hesaplayın. Derinlemesine aritmetik yoğunluk hangi aşamalarda en düşüktür ve bu durum EfficientNetV2 :cite:`tan2021efficientnetv2` modelinin erken derinlemesine aşamaları neden yoğun evrişimlerle değiştirdiğini nasıl açıklar?
    1. $B \in \{1, 16, 128, 512\}$ yığın boyutları boyunca `MiniMobileNet` ve `VGGSmall` için `forward_ms` süresini ölçün ve görüntü başına gecikmeyi $B$'ye karşı çizin. Hız oranları $B$ ile nasıl değişiyor ve neden?

<!--en:a8076f23-->
1. [code] **RepVGG bloklarını eğitmek ve nicemlemek.** ● Çıkarım zamanında tek bir $3 \times 3$ evrişime birleşiyorsa neden üç dallı bir `RepVGGBlock` eğitelim?
    1. Kanal genişliğini değiştiren adım aralığı 2 alt örnekleme bloklarını destekleyecek biçimde `RepVGGBlock` ve `fuse_block` yapılarını genişletin (girdi ve çıktı şekilleri farklı olduğunda yalnızca $3 \times 3$ ve $1 \times 1$ dallarını koruyarak :cite:`ding2021repvgg`). `RepVGGBlock` bloklarından küçük bir evrişimli ağ ve eğitim sırasında yalnızca tek $3 \times 3$ dalını tutan eşleştirilmiş yalın bir evrişimli ağ kurun. İkisini de Fashion-MNIST üzerinde eğitin, yakınsamalarını karşılaştırın ve eğitilmiş RepVGG ağını birleştirmenin doğrulama doğruluğunu değiştirmediğini doğrulayın.
    1. Yalın ağın yığın normalleştirmelerini `fuse_bn` ile katlayın, ardından dağıtılan her iki ağın ağırlıklarını simetrik tensör bazlı ölçeklemeyle ($s = \max |w| / 127$ ile $\hat{w} = s \cdot \mathrm{round}(w / s)$) 8 bitlik tam sayılara nicemleyin. Birleştirilmiş RepVGG ağının doğruluk düşüşünü yalın ağla karşılaştırın ve bunu :citet:`chu2024qarepvgg` çalışmasındaki ağırlık dağılımı analiziyle ilişkilendirin.

<!--en:2733dd2c-->
[Tartışmalar](https://d2l.discourse.group/t/36760)

<!--en:1b9d3dea-->
Verimli Evrişimli Ağlar<br>**derinlemesine ayrılabilir çarpanlara ayırma · ters darboğazlar · FLOP ve gecikme karşılaştırması · bileşik ölçekleme · RepVGG birleştirme**

<!--en:58314379-->
::: {.slide title="Katı Uç Bütçeleri: 15 Milyar Çarpma-Toplama Neden Dağıtılamaz?"}

<!--en:f0e670cc-->
[Motivasyon ve Dağıtım Kısıtları]{.kicker}

<!--en:62dd1f60-->
- **Veri merkezi ve uç cihaz karşılaştırması:** VGG-16 kare başına $15.3\textrm{B}$ MAC ve $550\textrm{ MB}$ fp32 ağırlık ister; MobileNetV1 **$27\times$ daha az MAC** ($0.57\textrm{B}$) ve **$33\times$ daha az ağırlık** ($4.2\textrm{M}$) ile ImageNet ilk-1 doğruluğunda $70.6\%$ ($-0.9\%$) yakalar.

<!--en:d96b6e16-->
- **Üç temel sütun:** Derinlemesine ayrılabilir çarpanlara ayırma, bileşik ölçekleme + SE kapıları ve RepVGG eğitimden değerlendirmeye dal birleştirme.

<!--en:1b0f625e-->
::: {.slide title="Gruplu Evrişimlerden Derinlemesine Evrişim Sınırına"}

<!--en:7aedd311-->
[Kanal Bağlantı Matrisi]{.kicker}

<!--en:5e2de1a2-->
Standart bir $k \times k$ evrişim genişlikle karesel ölçeklenir ($c_{\textrm{i}} c_{\textrm{o}} k^2$); çünkü her çıktı kanalı her girdi kanalını bağımsız bir uzamsal filtreyle evriştirir:

<!--en:0b190196-->
- **Gruplu evrişim ($g$ grup):** Kanalları $c_{\textrm{i}}/g \to c_{\textrm{o}}/g$ boyutlu $g$ ayrık bloğa bölerek bağlantı matrisini blok köşegen yapar ve ağırlıklar ile MAC sayısını $c_{\textrm{i}} c_{\textrm{o}} k^2 / g$ düzeyine indirir.

<!--en:7acb2031-->
- **Derinlemesine sınırı ($g = c_{\textrm{i}} = c_{\textrm{o}}$):** Her grup **tek bir kanal** tutar. $c_{\textrm{i}}$ kanalın her biri kanallar arası sıfır karıştırmayla kendine ayrılmış $k \times k$ çekirdekle ($c_{\textrm{i}} k^2$ ağırlık) filtrelenir.

<!--en:5149dafa-->
::: {.slide title="Derinlemesine Ayrılabilir Evrişimler: Uzayı ve Kanalları Ayırma"}

<!--en:17304bef-->
[İki Adımlı Çarpanlara Ayırma]{.kicker}

<!--en:ad551ea1-->
Derinlemesine bir $k \times k$ uzamsal filtreyi noktasal bir $1 \times 1$ kanal karıştırıcısıyla zincirlemek, tek bir yoğun evrişimi iki hafif adıma ayırır:

<!--en:fdb7b3a7-->
- **Adım 1, derinlemesine ($k \times k$, $g = c_{\textrm{i}}$):** Her girdi kanalının kendi içinde uzamsal komşulukları bağımsız filtreler: $h w c_{\textrm{i}} k^2$ çarpma-toplama.

<!--en:415a4090-->
- **Adım 2, noktasal ($1 \times 1$, $c_{\textrm{i}} \to c_{\textrm{o}}$):** Her pikselde filtrelenmiş $c_{\textrm{i}}$ kanalı doğrusal birleştirir: $h w c_{\textrm{i}} c_{\textrm{o}}$ çarpma-toplama.

<!--en:5f6baf27-->
- **İfade gücü kısıtı (kerte-1 çekirdek çarpanlara ayırması):** Her $(o, c)$ yoğun $k\times k$ filtresini $\mathbf{K}_{o,c} = P_{o,c}\,\mathbf{D}_c$ çarpım biçimiyle sınırlamaya eşdeğerdir.

<!--en:d87a183c-->
::: {.slide title="Derinlemesine Ayrılabilir FLOP ve Parametre Oranı"}

<!--en:aefbeeb4-->
[Nicel Tasarruf]{.kicker}

<!--en:c70202d8-->
İki adımlı ayrılabilir maliyeti standart yoğun maliyete bölmek hem parametreler hem de çarpma-toplamalar için tam küçülme oranını verir:

<!--en:1145c70e-->
- **Asimptotik $k^2$ hızlanması:** $c_{\textrm{o}} \gg k^2$ olduğunda $1/c_{\textrm{o}}$ terimi ihmal edilebilir hale gelir ve $3\times 3$ ayrılabilir bir katman yoğun $3\times 3$ katmanın **$\approx 1/9$** kadarına ($8\text{--}9\times$ daha ucuz) mal olur; $7\times 7$ ayrılabilir katman (ConvNeXt) ise $\approx 1/49$ maliyetlidir.

<!--en:d1fda345-->
- **$c_{\textrm{i}} = c_{\textrm{o}} = 128, k = 3$ noktasında doğrulama:** $(1/128 + 1/9)^{-1} = 147{,}456 / 17{,}536 \approx \mathbf{8.41\times}$ daha az ağırlık:

<!--en:177d1957-->
::: {.slide title="MobileNetV1 ve Derinlemesine Ayrılabilir Blok"}

<!--en:9cb76810-->
[MobileNet Mimarisi]{.kicker}

<!--en:599b5ec7-->
MobileNetV1, gövdeden sonraki her standart evrişim katmanını bir `Depthwise 3×3 -> BN -> ReLU -> Pointwise 1×1 -> BN -> ReLU` bloğuyla değiştirir:

<!--en:ab3a7868-->
- **Adım aralıklı derinlemesine alt örnekleme:** Derinlemesine $3\times 3$ evrişimde `stride=2` ayarlamak ayrı ortaklama katmanları olmadan çözünürlüğü yarıya indirir.

<!--en:0e5df5cd-->
- **$96\times 96$ Fashion-MNIST üzerinde Mini-MobileNet:** Adım aralığı 2 olan 32 kanallı $3\times 3$ gövde ve ardından 512 kanala tırmanan 7 ayrılabilir blok **$542{,}474$ parametre** kullanır (bu 7 blok yoğun $3\times 3$ evrişim olsaydı $4.66\text{M}$ ağırlık gerekirdi; $8.8\times$ azalma).

<!--en:436878ba-->
::: {.slide title="Derinlemesine Ayrılabilir Bloğun Kodda Gerçekleştirimi"}

<!--en:2e26dadc-->
[Mini-MobileNet Bloğu]{.kicker}

<!--en:0a4ee8f1-->
Derinlemesine bir $3\times 3$ evrişim (kanal başına bir filtre), ardından $1\times 1$ noktasal kanal karıştırıcısı:

<!--en:74fbe6b0-->
::: {.slide title="Mini-MobileNet Ağını Birleştirme ve Parametreleri Sayma"}

<!--en:e7d7882e-->
[Mini-MobileNet Omurgası]{.kicker}

<!--en:76763efd-->
::: {.slide title="MobileNetV2: Ters Darboğaz ve Doğrusal İzdüşüm"}

<!--en:3d34459c-->
[Ters Darboğazlar]{.kicker}

<!--en:3cc26e9d-->
$3\times 3$ filtre yoğun yerine derinlemesine olduğunda halihazırda ucuzdur ve kanal başına yalnızca bir filtre öğrendiğinden ifade gücü için *geniş* bir kanal uzayına ihtiyaç duyar:

<!--en:2f48a61d-->
- **Klasik ResNet darboğazı (sol taraf):** Pahalı yoğun $3\times 3$ katman dar genişlikte çalışsın diye $256 \xrightarrow{1\times 1} 64$ $\to$ $\text{dense } 3\times 3$ $\to$ $64 \xrightarrow{1\times 1} 256$ sıkıştırması yapar.

<!--en:a093c0fc-->
- **Ters darboğaz (sağda, MobileNetV2):** Artık akışı ince tutar ($24$ kanal), $1\times 1$ ile $6\times$ *genişletir* ($24 \to 144$), $144$ kanalda derinlemesine $3\times 3$ çalıştırır ve $144 \to 24$ izdüşümü yapar.

<!--en:2d5c7a4c-->
- **Son $1\times 1$ izdüşüm neden ReLU içermez:** Düşük boyutlu 24 kanallı bir darboğaza ReLU uygulamak negatif koordinatları yok eder; dar izdüşümü *doğrusal* tutmak bilgiyi korurken ince kısayollar bloklar arası SRAM trafiğini en aza indirir.

<!--en:a19c00b2-->
::: {.slide title="Kontrollü Kıyaslama: Parametre Eşleştirmeli ve FLOP Eşleştirmeli"}

<!--en:fd01f7e0-->
[Üçlü Karşılaştırma]{.kicker}

<!--en:75e96104-->
$96\times 96$ Fashion-MNIST üzerinde `MiniMobileNet` ($542\text{K}$ parametre, $50.3\text{M}$ MAC) modelini iki yoğun VGG tarzı temel modelle karşılaştırıyoruz: *parametre* bakımından eşleştirilmiş `VGGSmall` ($584\text{K}$ parametre, 128'e varan genişlik) ve *çarpma-toplama* bakımından eşleştirilmiş `VGG-style, narrow` ($49.1\text{M}$ MAC, genişlik $\div 2.8$, $76\text{K}$ parametre):

<!--en:95ae5244-->
::: {.slide title="7.7× Daha Az FLOP Neden GPU'da Yalnızca 2–3.5× Hızlanma Sağlar?"}

<!--en:4103de9d-->
[Sistem Analizi: Aritmetik Yoğunluk]{.kicker}

<!--en:7362d81c-->
- **Parametre eşleştirmeli (`VGGSmall`, 385 milyon MAC):** `MiniMobileNet` ($50.3\textrm{M}$) modelinden $7.7\times$ daha fazla MAC yapar, ancak GPU üzerinde yalnızca $2\text{--}3.5\times$ daha yavaştır ($93.8\%$ karşısında $91.5\%$ doğruluk).

<!--en:af9cadc9-->
- **FLOP eşleştirmeli (`VGG-style, narrow`, 49.1M MAC):** `MiniMobileNet` modelini doğrulukta geçer ($93\%$) *ve* daha hızlı çalışır ($0.5\text{--}0.8\times$ süre).

<!--en:2bed1aa9-->
- **Çatı çizgisi darboğazı:** Yoğun $3 \times 3$ katmanın okuma başına $9c_\textrm{o}$ MAC işlemine karşılık derinlemesine $3 \times 3$ katman okuma başına yalnızca $9$ MAC yapar.

<!--en:f772c259-->
::: {.slide title="Bileşik Ölçekleme ve Gecikme Duyarlı Mimari Arama"}

<!--en:2f40a7f0-->
[EfficientNet ve EfficientNetV2]{.kicker}

<!--en:4de6e61c-->
- **Bileşik ölçekleme (Tan ve Le, 2019):** Her $\phi$ adımı $(d, w, r)$ üçlüsünü $(1.2^\phi, 1.1^\phi, 1.15^\phi)$ ile ölçekleyerek hesaplamayı $\approx 1.92^\phi$ çarpanıyla büyütür.

<!--en:f77313f2-->
- **Gecikme duyarlı NAS (EfficientNetV2):** Daha yüksek GPU aritmetik yoğunluğu için erken yüksek çözünürlüklü derinlemesine aşamaları birleştirilmiş yoğun $3 \times 3$ evrişimlerle değiştirir.

<!--en:43835e8c-->
::: {.slide title="Sıkıştır ve Uyar (SE): Küresel Kanal Dikkati"}

<!--en:4bc9f364-->
[Sıkıştır ve Uyar Kapıları]{.kicker}

<!--en:bed3fb4c-->
- **Sıkıştır $\to$ uyar $\to$ yeniden ölçekle:** $(C, H, W) \to (C, 1, 1)$ ortaklaması yapar ve $<0.03\%$ ek MAC karşılığında bir $C \to C/r \to C$ kapılama MLP katmanı ($\sigma$) çalıştırır.

<!--en:6359e329-->
::: {.slide title="RepVGG: Çok Dallı Eğitim, Tek Yollu Çıkarım"}

<!--en:86db09c5-->
[Yapısal Yeniden Parametreleme]{.kicker}

<!--en:2bc40b68-->
Çok dallı artık topolojiler eğitim sırasında kolay optimize edilirken, yalın tek yollu $3\times 3$ yapılar çıkarımda doruk bellek ve hesaplama verimliliğine ulaşır. *RepVGG* (Ding vd., 2021) cebirsel birleştirmeyle bu iki dünyayı buluşturur:

<!--en:d709b6fd-->
- **Eğitim zamanı bloğu:** ReLU öncesinde yığın normalleştirmeli üç paralel dalı toplar:
  $$\mathbf{Y} = \textrm{ReLU}\bigl(\textrm{BN}_3(\textrm{Conv}_{3\times 3}(\mathbf{X})) + \textrm{BN}_1(\textrm{Conv}_{1\times 1}(\mathbf{X})) + \textrm{BN}_0(\mathbf{X})\bigr)$$

<!--en:76e6755d-->
- **Dağıtım zamanı birleştirmesi:** Çıkarım zamanında $\textrm{ReLU}(\cdot)$ içindeki üç dalın tamamı doğrusal operatör olduğundan, cebirsel olarak **ek girdili tek bir $3\times 3$ evrişim** içine katlanarak iki dalı ve iki canlı aktivasyon tamponunu ortadan kaldırır.

<!--en:b5dc86c5-->
::: {.slide title="Dal Birleştirmenin Üç Doğrusal Cebir Adımı"}

<!--en:d4659533-->
[Cebirsel BN Katlama ve Çekirdek Toplama]{.kicker}

<!--en:e6870553-->
Eğitilmiş bir `RepVGGBlock` yapısını tek bir $3\times 3$ katmana $(\hat{\mathbf{W}}, \hat{\mathbf{b}})$ indirgemek her $o$ çıktı kanalı için üç tam dönüşüm gerektirir:

<!--en:3cb97bb7-->
- **1. Çıkarım kipi BatchNorm katmanını her dala katlama:** Dondurulmuş $(\mu_o, \sigma_o^2)$ hareketli istatistikleri ve $(\gamma_o, \beta_o)$ parametreleriyle:
  $$\hat{\mathbf{W}}_o = \frac{\gamma_o}{\sqrt{\sigma_o^2 + \epsilon}}\,\mathbf{W}_o, \qquad \hat{b}_o = \beta_o + \frac{\gamma_o(b_o - \mu_o)}{\sqrt{\sigma_o^2 + \epsilon}}$$

<!--en:ba81a543-->
- **2. $1\times 1$ ve birim dönüşümü $3\times 3$ çekirdek olarak gömme:** $1\times 1$ çekirdeğe dört yandan 1 piksel sıfır dolgusu ekleyin; $o$ kanalı üzerindeki birim dönüşümü merkez $(i=o, 1, 1)$ noktasında $1$, diğer her yerde $0$ olan bir $3\times 3$ çekirdek olarak yazın.

<!--en:d66a0b6d-->
- **3. Doğrusallıkla toplama:** $\hat{\mathbf{W}}_{\text{fused}} = \hat{\mathbf{W}}^{(3)} + \hat{\mathbf{W}}^{(1)} + \hat{\mathbf{W}}^{(0)}$ ve $\hat{\mathbf{b}}_{\text{fused}} = \hat{\mathbf{b}}^{(3)} + \hat{\mathbf{b}}^{(1)} + \hat{\mathbf{b}}^{(0)}$.

<!--en:486821bc-->
::: {.slide title="Dal Birleştirme Gerçekleştirimi (`fuse_bn` ve `fuse_block`)"}

<!--en:880813c7-->
[RepVGG Birleştirme Kodu]{.kicker}

<!--en:db01073f-->
Her dalın BatchNorm katmanını bir $3\times 3$ çekirdeğe katlayın, ardından üçünü tek bir evrişimde toplayın:

<!--en:1f50b2a3-->
::: {.slide title="Tam FP32 Eşdeğerliği ve INT8 Nicemleme Tuzağı"}

<!--en:f02f2aab-->
[Kod Doğrulaması ve Dağıtım Tuzağı]{.kicker}

<!--en:24eda2a4-->
`fuse_bn` ve `fuse_block` fonksiyonlarını gerçekleştiriyor, `float32` içinde tam eşdeğerliği doğruluyor ve kritik bir eğitim sonrası nicemleme tehlikesine dikkat çekiyoruz:

<!--en:b18025f2-->
- **FP32 yuvarlama hatasına kadar tam eşdeğer ($\sim 10^{-6}$):** Hareketli istatistikleri güncelleyip $(\gamma, \beta)$ değerlerini rastgeleleştirdikten sonra birleştirilmiş $3\times 3$ katman 3 dallı blokla $10^{-6}$ hassasiyetinde eşleşir.

<!--en:e72d5886-->
- **Tuzak, FP32 eşdeğerliği $\neq$ INT8 eşdeğerliği (Chu vd., 2024):** $\hat{\mathbf{W}}_{\text{fused}}$ merkez elemanı çok farklı ölçeklerde ($\gamma_o / \sqrt{\sigma_o^2 + \epsilon}$) bağımsız normalleştirilmiş üç dalı topladığından, birleştirilmiş ağırlıklarda ağır kuyruklu aykırı değerler oluşur. Saf 8 bit düzgün nicemleme (256 kutu), birleştirilmiş RepVGG-B0 modelini ImageNet üzerinde **$75.1\%$ düzeyinden $40.2\%$ düzeyine** çökertir (QAT veya dal ölçeği düzenlileştirmesiyle kurtarılabilir).

<!--en:09253856-->
::: {.slide title="Kavram Kontrolü: Ayrılabilir Tasarruf, SE Maliyeti ve BN Katlama"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:f9fb00e6-->
Şu üç nicel verimlilik kontrolünü çözün:

<!--en:f606a35e-->
1. **Ayrılabilir $7\times 7$ tasarrufu:** ConvNeXt (§{sec_convnext}) içinde bir blok, $c_{\textrm{i}} = c_{\textrm{o}} = 96$ genişliğinde $7\times 7$ derinlemesine evrişim ve ardından $1\times 1$ evrişim kullanır. Bu derinlemesine ayrılabilir çift, $c = 96$ genişliğindeki yoğun bir $7\times 7$ evrişimden kaç kat daha ucuzdur?

<!--en:9b68d009-->
2. **Sıkıştır ve uyar ek yükü:** $14\times 14$ çözünürlükte $c = 256$ kanallı bir aşamada, bir SE kapısının ($r = 4$) çarpma-toplama sayısını tek bir yoğun $3\times 3$ evrişimle ($256 \to 256$) karşılaştırın.

<!--en:c3c0d55f-->
3. **Elle BN katlama:** Ek girdisiz bir evrişim kanalında ($b_o = 0$) $\mathbf{W}_o$ çekirdeği ve ardından $\mu_o = 0.5$ hareketli ortalamalı, $\sigma_o^2 + \epsilon = 0.25$ hareketli varyanslı, $\gamma_o = 1$ ölçekli ve $\beta_o = 0$ kaymalı bir BatchNorm katmanı yer alır. Katlanmış $\hat{\mathbf{W}}_o$ çekirdeği ve $\hat{b}_o$ ek girdisi nedir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:81bc8be9-->
1. Küçülme oranı: $1/c_{\textrm{o}} + 1/k^2 = 1/96 + 1/49 \approx 0.0308$; dolayısıyla **$32.4\times$ daha ucuzdur** ($c_{\textrm{o}}$ büyüdükçe $49\times$ değerine yaklaşır).

<!--en:968327b3-->
2. **SE kapısı:** $2 c^2 / r = 2(256^2)/4 = 32{,}768$ MAC ($1\times 1$ ortaklanmış vektör üzerinde çalışır). **Yoğun $3\times 3$ evrişim:** $14^2 \cdot 9 \cdot 256^2 \approx 115.6\text{M}$ MAC. SE kapısı yalnızca **$0.028\%$** aritmetik ek yük getirir.

<!--en:730748a7-->
3. Ölçek çarpanı $\gamma_o / \sqrt{\sigma_o^2 + \epsilon} = 1 / \sqrt{0.25} = 2$ olur. Böylece $\hat{\mathbf{W}}_o = 2\mathbf{W}_o$ ve $\hat{b}_o = 0 + 2(0 - 0.5) = -1$ bulunur.

<!--en:75d81987-->
::: {.slide title="Özet: Verimli Evrişimli Ağlar Üzerine Temel Çıkarımlar"}

<!--en:d018528e-->
[Özet]{.kicker}

<!--en:a8e09fc7-->
| Teknik | Matematiksel / yapısal biçim | Verimlilik kazancı ve pratik uyarı |

<!--en:88758c7b-->
| **Derinlemesine ayrılabilir evrişim** | Derinlemesine $k\times k$ ($g=c_{\textrm{i}}$) + noktasal $1\times 1$ ($c_{\textrm{i}}\to c_{\textrm{o}}$) | Ağırlıkları ve MAC sayısını $1/c_{\textrm{o}} + 1/k^2$ oranına indirir ($3\times 3$ için $\approx 1/9$), ancak derinlemesine adımın aritmetik yoğunluğu düşüktür (okuma başına $9$ MAC) |

<!--en:5c41767d-->
| **Ters darboğaz (MBConv)** | İnce artık akış ($c$) $\to$ $1\times 1$ ($tc$) $\to$ $\text{DW } 3\times 3$ ($tc$) $\to$ doğrusal $1\times 1$ ($c$) | Bloklar arası tensörleri SRAM içinde ince tutar; dar darboğazda kerte çökmesini önlemek için son ReLU'yu atlar |

<!--en:256d7589-->
| **Bileşik ölçekleme** | $\alpha\beta^2\gamma^2 \approx 2$ ile $(d, w, r) \leftarrow (\alpha^\phi d, \beta^\phi w, \gamma^\phi r)$ ölçeklemesi | Alıcı alanı, öznitelik kapasitesini ve görüntü ayrıntısını eşzamanlı dengeler (EfficientNet) |

<!--en:62f9a8b9-->
| **Sıkıştır ve uyar (SE)** | $\mathbf{X} \odot \sigma(\mathbf{W}_2\,\textrm{ReLU}(\mathbf{W}_1\,\textrm{GAP}(\mathbf{X})))$ | $2c^2/r$ ağırlık ve $<0.1\%$ FLOP karşılığında küresel kanal dikkati |

<!--en:cd2f0df5-->
| **RepVGG yeniden parametrelemesi** | $\textrm{BN}$ katmanını $3\times 3, 1\times 1, \mathbf{I}$ dallarına katlayıp tek bir $3\times 3$ evrişimde toplama | Çok dallı eğitilebilirlik + tek yollu FP32 çıkarım hızı; INT8 nicemleme için dal ölçeği kontrolü gerektirir |
