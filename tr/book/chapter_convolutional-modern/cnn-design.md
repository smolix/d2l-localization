<!--en:dd7e5485-->
# Evrişimli Ağ Tasarım Uzayları

<!--en:85727b90-->
Bu bölümde kurduğumuz ağların çoğu, her aşamada küçük bir yapısal hiperparametre kümesi sabitlenerek elle tasarlandı: kaç bloğun üst üste dizileceği, her aşamanın kaç kanal üreteceği ve hangi blok topolojisinin kullanılacağı. Bu sayılar nereden geliyor ve onları yöneten genel ilkeler var mı? Modellerimize geriye dönüp bakmak şaşırtıcı derecede az yol gösterir: ResNet-18 aşama başına $(2, 2, 2, 2)$ blok, ResNet-50 $(3, 4, 6, 3)$ blok ve ConvNeXt-T ise Swin'den ödünç alınıp bir kez doğrulanan $(3, 3, 9, 3)$ blok kullanır. Daha da kötüsü bu parametreler birbiriyle sıkı sıkıya etkileşir: sabit bir hesaplama bütçesi altında bir aşamayı daha derin yapmak onu daha dar olmaya zorlar ve gruplu evrişimler daha geniş kanallar için hesaplama bütçesi açar. Kapsamlı arama söz konusu bile olamaz: dört aşama boyunca aşama başına dört sayıyla sayı başına yalnızca iki seçenek bile her biri kendi eğitim çalıştırmasını gerektiren $2^{16} = 65{,}536$ farklı ağ üretir. Üstelik kaba kuvvet kazanan tek bir ağı ortaya çıkarsa bile tek bir nokta tahmini *hangi* tasarım seçimlerinin önemli olduğunu veya bunların yeni bir hesaplama bütçesine ya da yapı taşına nasıl uyarlanacağını gösteremez.

<!--en:b7db15b5-->
EfficientNet'i (:numref:`sec_efficient_cnns`) üreten *sinirsel mimari arama* (NAS) :cite:`zoph2016neural,liu2018darts`, tekil model seçimini otomatikleştirir; ancak tıpkı elle mühendislik gibi yeniden kullanılabilir bilimsel kurallar yerine tek bir nokta çözümü döndürür. :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` temelden farklı bir yol izledi: ortak bir şablon ve küçük bir kısıt kümesi tarafından üretilen ağ topluluklarını, yani tüm *tasarım uzaylarını* karşılaştırmak. Bir tasarım uzayından ağlar örnekleyerek, bunları kısa süreli eğiterek ve önerilen bir kısıtın tüm topluluğun *hata dağılımını* iyileştirip iyileştirmediğini denetleyerek *RegNet* ailesini tanımlayan yalın ve genellenebilir tasarım kuralları damıttılar. Aşağıda onların AnyNet şablonunu gerçekleştiriyor, ImageNet topluluk kanıtlarını (uzay başına 500 model) adım adım inceliyor, en güçlü kurallarını iki küçük Fashion-MNIST topluluğu üzerinde bizzat sınıyor ve derli toplu bir RegNet modelini ResNet-18 ile başa baş eğitiyoruz.

<!--en:651c2162-->
## AnyNet Tasarım Uzayı

<!--en:674b68e4-->
Bu bölüm boyunca modern evrişimli ağlar, :numref:`sec_googlenet` içinde tanıtılan üç parçalı gövde–ana yapı–başlık şablonunda yakınsadı. *Gövde*, ham pikselleri bir veya birkaç evrişimle işler ve genellikle hemen alt örnekler; *ana yapı*, her aşama sınırında uzamsal boyutları yarıya indirip kanalları genişletirken sabit bir çözünürlükte tekdüze bir *bloğu* yineleyen bir *aşamalar* dizisi aracılığıyla hesaplamanın büyük bölümünü gerçekleştirir; *başlık* ise son öznitelik tensörünü küresel ortalama ortaklama ve doğrusal bir katman aracılığıyla sınıf logitlerine eşler. ResNet'in dört aşaması girdi çözünürlüğünün $1/4$, $1/8$, $1/16$ ve $1/32$ katında öznitelikler üretir; bu çok ölçekli piramit, büyük ölçüde sonraki nesne algılayıcılar ve bölütleme başlıkları dört ölçeğin tümünden aynı anda yararlandığı için ConvNeXt'e kadar varlığını sürdürmüştür (:numref:`sec_multiscale-object-detection`).

<!--en:15d398df-->
### Elle Tasarlanmış Ağların Aşama Parametreleri

<!--en:2705380d-->
:numref:`tab_hand_designed_stages` bu bölümdeki dört dönüm noktası mimariyi yan yana karşılaştırır. Kanal genişlikleri her satırda aşamadan aşamaya temiz biçimde iki katına çıkarken aşama derinliklerinin belirgin hiçbir kural izlemediğine dikkat edin.

<!--en:de7f42b3-->
:Elle tasarlanmış dört ağın aşama derinlikleri ve genişlikleri (ImageNet sürümleri).

<!--en:f6b660ee-->
| Ağ | Aşama başına blok | Aşama başına çıktı kanalı | Blok |

<!--en:b851f020-->
| ResNet-18 (:numref:`sec_resnet`) | 2, 2, 2, 2 | 64, 128, 256, 512 | iki adet $3 \times 3$ evrişim |

<!--en:17d80dc6-->
| ResNet-50 :cite:`He.Zhang.Ren.ea.2016` | 3, 4, 6, 3 | 256, 512, 1024, 2048 | $1 \times 1$, $3 \times 3$, $1 \times 1$ darboğaz |

<!--en:2c183258-->
| ResNeXt-50 (:numref:`subsec_resnext`) | 3, 4, 6, 3 | 256, 512, 1024, 2048 | 32 gruplu darboğaz |

<!--en:d4ff45dc-->
| ConvNeXt-T (:numref:`sec_convnext`) | 3, 3, 9, 3 | 96, 192, 384, 768 | $7 \times 7$ derinlemesine, ters darboğaz |

<!--en:147fcec6-->
:citet:`Radosavovic.Kosaraju.Girshick.ea.2020` tarafından sunulan *AnyNet* tasarım uzayı aşama hiperparametrelerini serbest bırakırken bu makro şablonu sabitler (:numref:`fig_anynet_full`). Gövdesi, $c_0 = 32$ kanal üreten adım aralığı 2 olan tek bir $3 \times 3$ evrişimdir ve ardından yığın normalleştirme ile ReLU gelir (ImageNet üzerinde RGB görüntüleri, Fashion-MNIST üzerinde ise tek bir gri tonlamalı kanalı okur). Ana yapısı dört aşamadan oluşur; burada $i$. aşama $d_i$ adet ResNeXt bloğunu (:numref:`fig_resnext_block`) üst üste dizer: bir $1 \times 1$ evrişim $c_i$ kanalı $c_i / b_i$ kanala izdüşürür, gruplu bir $3 \times 3$ evrişim $g_i$ kanallık grupları işler ve ikinci bir $1 \times 1$ evrişim $c_i$ kanalı geri yükler; her evrişimden sonra yığın normalleştirme ve bir artık kısayol bulunur. (Makalenin gösteriminde $b_i$ *darboğaz oranıdır*; dolayısıyla :numref:`subsec_resnext` içinde $b$ ile gösterilen darboğaz genişliği burada $c_i / b_i$ olur.) Her aşamanın açılış bloğu uzamsal çözünürlüğü adım aralığı 2 ile yarıya indirir ve kısayolu adım aralığı 2 olan bir $1 \times 1$ evrişim aracılığıyla izdüşürür. Küresel ortalama ortaklama ve doğrusal bir sınıflandırıcı başlığı oluşturur.

<!--en:de87ac6d-->
![AnyNet tasarım uzayı: bir gövde, dört aşamalı bir ana yapı ve bir başlık. $\mathit{i}$. aşama bir ResNeXt bloğunu $\mathit{d_i}$ kez yineler; her aşamanın ilk bloğu çözünürlüğü yarıya indirir. Açıklamalar $\mathit{r} \times \mathit{r}$ boyutlu bir girdi için her parçadan sonraki kanal sayısını ve çözünürlüğü verir; başlık $\mathit{n}$ sınıf puanı üretir. Aşama başına serbest seçimler $\mathit{d_i}$ derinliği, $\mathit{c_i}$ genişliği, $\mathit{g_i}$ grup genişliği ve $\mathit{b_i}$ darboğaz oranıdır.](../img/arch-anynet.svg)

<!--en:543f804e-->
Böylece her aşama dört serbestlik derecesi sunar: $d_i$ derinliği, $c_i$ çıktı genişliği, $b_i \geq 1$ darboğaz oranı ve $g_i$ *grup genişliği* (grup başına kanal sayısı; bunu :numref:`subsec_resnext` içindeki ve `d2l.ResNeXtBlock` sınıfının `groups` argümanının anlamı olmayı sürdüren $g$ *grup sayısı* ile karıştırmayın). Dört aşama boyunca bu 16 serbest sayı (16'ya kadar derinliklerin, 8'lik adımlarla 1024'e kadar genişliklerin, $\{1, 2, 4\}$ kümesinden darboğaz oranlarının ve 32'ye kadar ikinin kuvveti grup genişliklerinin örneklenmesi) kabaca $(16 \cdot 128 \cdot 3 \cdot 6)^4 \approx 2 \times 10^{18}$ aday mimariyi kapsar: tek tek sıralamak olanaksızdır ama rastgele örneklemek son derece kolaydır. $224 \times 224$ ImageNet girdileri üzerinde gövde ve dört aşama beş uzamsal yarıya indirme gerçekleştirerek $224 / 2^5 = 7 \times 7$ boyutunda sonlanır.

<!--en:8c3a694a-->
### AnyNet Gerçekleştirimi

<!--en:257d0a51-->
Bu uzayı kodda keşfetmek için üç katmanlı gövdesinden başlayarak aşama demetleriyle yönlendirilen genel bir `AnyNet` kurucusu oluşturuyoruz.

<!--en:0bd64da6-->
Her aşama; $c_i$ çıktı genişliği, grup sayısı ve `bot_mul` $= 1/b_i$ (böylece grup genişliği $(c_i/b_i)/\text{groups}$ olur) ile parametrelenen `depth` adet `d2l.ResNeXtBlock` (:numref:`subsec_resnext`) örneğini üst üste dizer ve adım aralığı 2 yalnızca açılış bloğuna uygulanır.

<!--en:f1c5f25e-->
Gövdeyi, `arch` içindeki her `(depth, num_channels, groups, bot_mul)` girdisi için bir aşamayı ve küresel ortaklama başlığını bir araya getirmek `AnyNet` sınıfını tamamlar. :numref:`sec_resnet` içinde olduğu gibi tüm evrişim ve doğrusal katman ağırlıkları He ilklemesi (:numref:`subsec_he_init`) kullanır ve evrişimler yığın normalleştirmeden önce ek girdileri atlar.

<!--en:8b298540-->
Bir tasarım uzayındaki örneklenen her model bire bir aynı eğitim protokolü altında değerlendirilmesi gerektiğinden optimize ediciyi doğrudan `AnyNet` sınıfına bağlıyoruz; bu protokol :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` tarafından kullanılan protokolle (ve :numref:`sec_training_recipes` içindeki Reçete A ile) eşleşir: 0.9 momentumlu SGD (:numref:`sec_efficient_cnns`, :numref:`chap_optimization`), eşleşik ağırlık sönümü (:numref:`sec_weight_decay`) ve bölüm genelindeki `d2l.cosine_warmup` çizelgemiz (:numref:`sec_alexnet`; `num_steps` adımlarının ilk %10'luk kısmında `lr` değerine ısınır ve yarım kosinüs boyunca sıfıra çürür). Makale 100 ImageNet dönemi için ağırlık sönümünü $5 \times 10^{-5}$ olarak ayarlarken bizim daha kısa Fashion-MNIST çalıştırmalarımız için `RegNetX32` (:numref:`subsec_regnet`) üzerinde en iyi ayarlanan ve `ResNet18` için de eşit derecede iyi sonuç veren $10^{-3}$ değerini kullanıyoruz.

<!--en:6d5b44d4-->
Bir Keras optimize edicisinin `weight_decay` argümanı, ağırlıkları momentum arabelleğinin dışında doğrudan küçültür. `CoupledSGD` ise :numref:`sec_training_recipes` içinde olduğu gibi çürümeyi bunun yerine gradyana ekler.

<!--en:b1969d0f-->
## Tasarım Uzaylarının Karşılaştırılması

<!--en:14c71ec1-->
İki devasa tasarım uzayını, hiçbirinde tek en iyi mimariyi bulmadan nasıl karşılaştırabiliriz? :citet:`radosavovic2019network`, kısa süreli eğitilmiş modellerden oluşan mütevazı büyüklükteki bir örneklemin tüm bir uzayı sadık biçimde temsil edebilmesi için dört çalışma varsayımına dayanır:

<!--en:be3dded9-->
1. **İyi ilkeler boldur.** Sağlam tasarım kurallarını sağlayan pek çok ağ iyi başarım gösterir (samanlıkta çok sayıda iyi iğne vardır); dolayısıyla mimariler üzerindeki bir *dağılımı* optimize etmek anlamlıdır.

<!--en:a3a3da84-->
1. **Kısa çalıştırma sıralaması aktarılır.** Kısa bir eğitim çalıştırmasından sonraki doğrulama doğruluğu, yakınsamış son doğrulukla güçlü biçimde ilişkilidir (makalede 10 dönemlik ImageNet çalıştırmalarına ve aşağıda 1 dönemlik Fashion-MNIST çalıştırmalarına olanak tanır).

<!--en:d4635cf1-->
1. **Küçük ölçekli bulgular dışdeğerlenir.** Düşük hesaplama bütçelerinde keşfedilen kurallar büyük modellere ölçeklendiğinde de geçerliliğini korur (sonda büyük ölçekte doğrulanır).

<!--en:fe4e9df4-->
1. **Tasarım etmenleri kabaca ayrışır.** Tekil yapısal kısıtlar şiddetli gizli etkileşimler olmaksızın ardışık olarak değerlendirilebilir.

<!--en:545673bb-->
Bu dört varsayımın hiçbiri önsel olarak güvence altında değildir (ikincisi ve üçüncüsü özellikle güçlüdür) ve aşağıdaki alıştırmalar bunları küçük ölçekte doğrudan sınar.

<!--en:76c030ba-->
Bu varsayımları kabul ederek bir uzaydan $n$ rastgele ağ çekiyor, her birini kısa süreli eğitiyor ve $e_1, \ldots, e_n$ doğrulama hatalarını kaydediyoruz. *Deneysel birikimli dağılım fonksiyonu* (CDF), her $e$ hata eşiğinde en fazla $e$ hataya ulaşan örneklenmiş modellerin oranını verir:

<!--en:ddfa313d-->
Bir CDF eğrisi ne kadar yükseğe ve sola doğru yükselirse uzay doğru ağlar bakımından o kadar zengindir. Bir uzayın CDF'si bir diğerininkinin düzgün biçimde üzerinde yer aldığında iki uzaydaki tek en iyi model rastlantısal olarak çakışsa bile ilk uzaydan rastgele çekilen bir model herhangi bir hata eşiğini daha yüksek olasılıkla geçer.

<!--en:1d6667d3-->
Bu bakış açısıyla :citet:`Radosavovic.Kosaraju.Girshick.ea.2020`, ~400 milyon çarpma-toplamada (400 MFLOP) uzay başına 500 ağ örnekledi, her birini 10 ImageNet dönemi boyunca eğitti ve kısıtsız AnyNetX$_A$ uzayını her seferinde bir kural daraltarak ortaya çıkan CDF'leri :numref:`fig_regnet-fig` üzerinde çizdi. Dört aşamanın tümünde tek bir $b$ darboğaz oranını (AnyNetX$_B$) ve ardından tek bir $g$ grup genişliğini (AnyNetX$_C$) paylaşmak hata dağılımına dokunmaz (ortalama hata ~%49); bu bile doğruluk kaybı olmadan 16 serbest hiperparametrenin 6'sını ortadan kaldırdığı için başlı başına büyük bir kazanımdır. Çarpıcı atılım *aşama genişliklerini* kısıtlamaktan gelir: azalmayan genişlikler ($c_{i+1} \geq c_i$) zorunlu kılındığında ortalama topluluk hatası tam altı puan düşerek ~%43 düzeyine inerken sabit veya azalan genişlikler ortalama hatayı %56 ve %63 düzeylerine kötüleştirir. Azalmayan derinlikler ($d_{i+1} \geq d_i$) zorunlu kılındığında sabit veya azalan derinlikler geride kalırken yarım puan daha kırpılır.

<!--en:f3c273f3-->
![Tasarım uzaylarının hata CDF'leri, :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` çalışmasından yeniden üretilmiştir: her uzaydan örneklenen 500 ağın her biri yaklaşık 400 milyon çarpma-toplamada ImageNet üzerinde 10 dönem eğitilmiştir. Gösterge kutuları yüzde cinsinden en düşük ve ortalama ilk-1 hatasını verir; $w_i$, makalenin $c_i$ genişliği için kullandığı simgedir. Üst: tüm aşamalar için kısıtsız duruma (AnyNetX$_A$) karşı tek bir darboğaz oranı (AnyNetX$_B$), ardından ek olarak tek bir grup genişliği (AnyNetX$_C$). Alt: aşamalar boyunca artan, eşit kalan veya azalan genişlikler; ardından artan genişlikli uzayda (AnyNetX$_D$) aynı davranışı gösteren derinlikler.](../img/regnet-fig.png)

<!--en:01ed24d5-->
Deneysel kurallar veri kümesine, hesaplama bütçesine ve blok türüne bağlı olduğundan bire bir aynı topluluk yöntembilimini tek en güçlü kural (artan ve azalan genişlikler) için Fashion-MNIST'e uygulamak öğreticidir. 32 kanallı bir gövde ve ResNeXt blokları ($b = 1$, grup genişliği 16) kullanarak iki adet iki aşamalı uzay tanımlıyor, bir uzayda $c_1 < c_2$ ve diğerinde $c_1 > c_2$ kısıtına tabi olmak üzere $d_i \in \{1, \ldots, 8\}$ aşama derinliklerini ve $c_i \in \{16, 32, \ldots, 256\}$ genişliklerini çekiyoruz. Tıpkı makalede olduğu gibi gövde, her blok ve tüm izdüşüm kısayolları boyunca çarpma-toplamaları toplayarak hesaplama bütçelerini eşleştiriyoruz (:numref:`sec_alexnet`).

<!--en:a3bf3cf4-->
Bir aday model çekmek için iki derinlik ve iki farklı genişlik örnekliyor, genişlikleri uzayın kısıtına göre sıralıyor ve çekilişi yalnızca çarpma-toplamaları $96 \times 96$ görüntü başına 112Mn bütçemizin %20'si dahilinde kalırsa (:numref:`subsec_regnet` içinde eğittiğimiz `RegNetX32` modeliyle eşleşecek şekilde) kabul ediyoruz.

<!--en:150c4d5a-->
Eşleştirilmiş hesaplamada azalan genişlikli modeller kanallarını yüksek çözünürlüklü erken haritalara harcar ve tepede daralır. Aşağıda örneklenen her mimariyi `AnyNet` optimize edicisini kullanarak bir dönem boyunca (:numref:`subsec_regnet` içindeki tam çalıştırmalarımızın onda biri) eğitiyor ve doğrulama hatasını kaydediyoruz.

<!--en:090eb88b-->
Her uzaydan 12 model çekip eğitiyoruz (toplamda 24 tek dönemlik çalıştırma).

<!--en:0a3a9764-->
Deneysel CDF'yi (:eqref:`eq_edf`) çizmek, sıralanmış her doğrulama hatasında $1/n$ kadar sıçrayan bir basamak fonksiyonu üretir.

<!--en:bab61b88-->
Burada iki CDF büyük ölçüde örtüşür: yinelenen çekilişler boyunca ortalama hatalar %12 yakınında gezinir ve bir yüzde puanından daha az farklılık gösterir (genellikle artan genişlikler lehine hafifçe kayar), her iki uzaydaki en iyi modeller ise %11 civarına yerleşir. ImageNet üzerinde tam yirmi puanlık ortalama hata değerindeki bir kısıt Fashion-MNIST üzerinde bir puanın altına küçülür; bu fark uzay başına 12 örneğin temiz biçimde ayıramayacağı kadar küçüktür. Bu düşündürücü ama aydınlatıcı bir bulgudur: makul hemen her evrişimli ağın tek bir dönemde ~%88'e ulaştığı kolay, on sınıflı bir veri kümesinde mimari kısıtların toplulukları ayırmak için çok az alanı vardır. Tasarım kuralları asla evrensel yasalar değildir; büyüklükleri doğrudan keşfedildikleri görevin karmaşıklığına bağlıdır.

<!--en:e3803591-->
## RegNet

<!--en:0fc767f0-->
### Tasarım İlkeleri

<!--en:c3b3c8cc-->
ImageNet'ten sağ çıkan kısıtları birleştirmek derli toplu AnyNetX$_E$ tasarım uzayını tanımlar:

<!--en:079fb53d-->
* tüm aşamalar boyunca paylaşılan tek bir $b$ darboğaz oranı;

<!--en:186bb35a-->
* tüm aşamalar boyunca paylaşılan tek bir $g$ grup genişliği;

<!--en:bf4495e3-->
* azalmayan aşama genişlikleri, $c_{i} \leq c_{i+1}$;

<!--en:948823d2-->
* azalmayan aşama derinlikleri, $d_{i} \leq d_{i+1}$.

<!--en:7612532d-->
AnyNetX$_E$ içindeki en yüksek başarımlı ağları incelemek çarpıcı bir örüntüyü daha ortaya çıkarır. Blokları aşağıdan yukarıya ardışık olarak $j = 0, 1, \ldots$ şeklinde dizinlediğimizde en uygun blok genişlikleri yalın bir doğrusal rampayı izler:

<!--en:76ca4139-->
bu rampa bir $u_0$ başlangıç genişliği ve $a > 0$ eğimiyle parametrelenir. Bir aşama içindeki her blok tek bir genişliği paylaştığı için RegNet, tıpkı :numref:`tab_hand_designed_stages` içindeki elle tasarlanmış ağların ikiye katlanan genişlikleri gibi her $u_j$ değerini geometrik bir ızgara üzerine nicemler ve temiz bir basamak yapısı oluşturmak üzere aynı nicemlenmiş genişliğe oturan ardışık blokları tek bir aşamada gruplar. :numref:`fig_regnet_staircase` bir RegNet'in basamak yapısını gösterir ve Alıştırma :exref:`ex_cnn-design-quantized-widths` sizden bir başkasını hesaplamanızı ister. Şaşırtıcı biçimde yazarlar ayrıca $b = 1$ (hiç iç darboğaz sıkıştırması olmaması) seçiminin ResNet-50 ve ResNeXt-50 modellerinin $b = 4$ darboğazlarını tutarlı olarak geride bıraktığını bulmuştur. Nicemlenmiş doğrusal genişlikleri $b = 1$ ile birleştirmek *RegNetX* ailesini tanımlar ve 16 keyfi aşama sayısını hesaplama bütçesi başına yorumlanabilir birkaç parametreye indirger.

<!--en:622424c3-->
![13 bloklu bir ağ olan RegNetX-200MF için nicemlenmiş doğrusal genişlikler. $u_j = u_0 + a j$ doğrusal rampası üzerindeki her bloğun genişliği (işaretli noktalar) $u_0, u_0 m, u_0 m^2, \ldots$ geometrik ızgarasının en yakın düzeyine (kesikli çizgiler) oturur ve aynı düzeydeki ardışık bloklar bir aşama oluşturur. $u_0 = 24$, $a = 36.44$ ve $m = 2.49$ ile bu yapı, 8'in katlarına yuvarlandıktan sonra genişlikleri 24, 56, 152 ve 368 kanal olan 1, 1, 4 ve 7 derinliklerinde dört aşama verir.](../img/arch-regnet-staircase.svg)

<!--en:cd355eb5-->
### Fashion-MNIST Üzerinde RegNetX32

<!--en:b4a7cf95-->
Şimdi bu kurallara uyan derli toplu bir RegNet tarzı ağ kuralım ve onu doğrudan ResNet-18 ile karşılaştıralım. Üst örneklenmiş $96 \times 96$ Fashion-MNIST görüntüleri $28 \times 28$ küçük görüntülerden kaynaklandığı için dört aşama çalıştırmak (beş yarıya indirme) son aşamaları minik $6 \times 6$ ve $3 \times 3$ ızgaralara küçültür; bu nedenle $24 \times 24$ ve $12 \times 12$ çözünürlüklerinde çalışan iki aşama kullanıyoruz (Alıştırma :exref:`ex_cnn-design-four-stages` dört aşamayı sınar). 32 kanallı bir gövdenin arkasına $b = 1$ ve ortak $g = 16$ grup genişliğiyle ($64/16 = 4$ ve $160/16 = 10$ grup verecek şekilde) birlikte artan derinlikler ve genişlikler ($d_1 = 4$, $c_1 = 64$ ile 1. aşama ve $d_2 = 6$, $c_2 = 160$ ile 2. aşama) seçiyoruz. Bir gövde evrişimi, on adet üç katmanlı blok ve bir doğrusal sınıflandırıcı toplam 32 katman ederek `RegNetX32` modelini verir.

<!--en:86f84044-->
`layer_summary` çıktısını incelemek, kanal derinliği büyürken uzamsal çözünürlüğün $96 \to 48 \to 24 \to 12$ şeklinde temiz biçimde indiğini doğrular.

<!--en:3e8d7f3c-->
Aritmetiği :numref:`sec_alexnet` içinde olduğu gibi topladığımızda `RegNetX32`, $96 \times 96$ görüntü başına 112 milyon çarpma-toplama yürütür; bu değer ResNet-18'in 319 milyonundan neredeyse üç kat daha azdır.

<!--en:5c0758b0-->
`RegNetX32` modelini 0.1 tepe oranında (bir dönemlik ısınmayla) `AnyNet` sınıfının momentumlu SGD optimize edicisini kullanarak 128 yığın boyutuyla $96 \times 96$ Fashion-MNIST üzerinde 10 dönem boyunca eğitelim.

<!--en:8a4c475c-->
10 dönemlik eğitim çalıştırması bittiğinde `RegNetX32` modelinin toplam parametre sayısını son doğrulama doğruluğu `trainer.history["val_acc"][-1]` ile birlikte bildirmek için `d2l.num_params(model)` çağrısını yapıyoruz.

<!--en:0be8cdc7-->
Karşılaştırmayı sıkı biçimde kontrollü tutmak için ResNet-18'i bire bir aynı `AnyNet` optimize edicisi altında eğitiyoruz. ResNet-18 aynı gövde–ana yapı–başlık yapısını paylaştığından her aşama için `(depth, width, stride)` aktararak `AnyNet` sınıfından alt sınıf türetiyor ve `d2l.Residual` (:numref:`sec_resnet`) kullanarak `stem` ile `stage` metotlarını geçersiz kılıyoruz.

<!--en:a941e187-->
Şimdi `ResNet18` modelini bire bir aynı veri üzerinde 10 dönem boyunca eğitiyoruz.

<!--en:85bd46bd-->
Daha önce olduğu gibi `ResNet18` modelini doğrudan `RegNetX32` ile karşılaştırabilmek için `d2l.num_params(model)` değerini ve `trainer.history["val_acc"][-1]` son doğrulama doğruluğunu yazdırıyoruz.

<!--en:f652903e-->
Her iki mimari de %94 doğrulama doğruluğu yakınında (çalıştırmalar boyunca %93.7–94.2) tamamlar; ancak `RegNetX32`, ResNet-18'in 11 175 370 parametresine kıyasla yalnızca 519 658 parametre kullanır: ağırlıkların %5'inin altı ve çarpma-toplamaların üçte biri (112Mn ve 319Mn). Bu sonucu üç incelik çerçeveler:

<!--en:77157e85-->
1. **Mimari–optimize edici eşleşmesi:** Momentum veya ağırlık sönümü olmayan yalın SGD altında (:numref:`sec_resnet`), `RegNetX32` ~%91'e düşerken ResNet-18 ~%93'e ulaşır; `RegNetX32` yalnızca RegNet uzayının kalibre edildiği momentum ve ağırlık sönümü protokolü altında durumu eşitler.

<!--en:d62d4759-->
2. **Veri kümesi tavanı:** Dört aşamalı RegNet modellerine (RegNetX-400MF, -800MF, -1.6GF; 4.8–8.3Mn parametre) ölçeklenmek Fashion-MNIST üzerinde aynı %93–94 tavanında düzlüğe ulaşır.

<!--en:4c1a0c24-->
3. **Aritmetik ve GPU gecikmesi:** Çarpma-toplamaların üçte birine karşın `RegNetX32` modelinin bir dönemi ResNet-18'inkinden kabaca $1.5\times$ daha uzun sürer. Çarpma-toplamalar zamanı değil aritmetiği sayar (:numref:`sec_efficient_cnns`): `RegNetX32` neredeyse iki kat derindir ve çok sayıdaki dar, gruplu katmanı görüntü başına yaklaşık $2.5\times$ daha fazla aktivasyon yazar; dolayısıyla hızı aritmetikten ziyade bellek trafiği belirler. RegNet yazarları ImageNet üzerinde de aynısını bulmuştur :cite:`Radosavovic.Kosaraju.Girshick.ea.2020`: GPU çalışma süresi çarpma-toplamalardan çok aktivasyonları izler, RegNetX modelleri eşit aktivasyon sayısına sahip ResNet modelleriyle yaklaşık aynı hızda eğitilip çalışır ve karşılaştırılabilir çarpma-toplamalarda RegNet modelleri, aktivasyonları çarpma-toplamalarla doğrusal büyüyen EfficientNet modellerinden $5\times$ katına kadar daha hızlı çalışır.

<!--en:30ac03ff-->
## Özet

<!--en:8710da22-->
*Tasarım uzaylarını* karşılaştırmak, mimari çözümlemeyi tekil nokta tahminlerinden parametreli bir şablondan (`AnyNet`) örneklenen topluluklar üzerindeki hata dağılımlarına kaydırır. Uzay başına kısa süreli eğitilmiş 500 ImageNet örneği boyunca tek bir $b$ darboğaz oranını ve $g$ grup genişliğini aşamalar arasında bağlamak hiçbir maliyete yol açmazken azalmayan aşama genişliklerini (basamak yapısına nicemlenmiş $u_j = u_0 + a j$) ve derinliklerini dayatmak ortalama topluluk hatasını %49'dan %43'e düşürerek RegNetX ailesini verir. Fashion-MNIST üzerinde `RegNetX32`, parametrelerinin %5'inin altıyla ve çarpma-toplamalarının üçte biriyle ResNet-18'in ~%94 doğruluğunu yakalar. Tüm bölüm boyunca küçük bir yapısal ilkeller çekirdeği (yinelenebilir bloklar, aktivasyon normalleştirmesi ve artık kısayollar) ile mimari kazanımları eğitim reçetesi kazanımlarından ayırma disiplini modern görsel omurgaların temelini oluşturur.

<!--en:2294243a-->
## Alıştırmalar

<!--en:fc80b192-->
1. [code] **Eşleştirilmiş bütçede dört aşama.** `RegNetX32`, $96 \times 96$ Fashion-MNIST üzerinde iki aşama kullanır. Genişlikleri ve derinlikleri aşamalar boyunca azalmayan biçimde ve toplam parametre sayısını `RegNetX32` modelinin %10'u dahilinde tutarak onu :numref:`fig_anynet_full` içindeki dört aşamaya genişletin. Doğrulama doğruluğunu ve dönem başına süreyi `RegNetX32` ile karşılaştırın ve dört aşamanın her birinin çalıştığı uzamsal öznitelik haritası çözünürlüğünü belirtin.
   :exlabel:`ex_cnn-design-four-stages`

<!--en:a971943b-->
1. **Nicemlenmiş doğrusal genişlikler.** :citet:`Radosavovic.Kosaraju.Girshick.ea.2020`, $d$ bloklu bir ağın blok genişliklerini :numref:`subsec_regnet` içindeki $u_j = u_0 + a\, j$ ($j = 0, \ldots, d-1$) doğrusal rampası aracılığıyla parametreleştirir, ardından her bloğu $m$ oranlı geometrik bir ızgaraya oturtur:
   $$s_j = \operatorname{round}\left(\frac{\log(u_j / u_0)}{\log m}\right), \qquad \tilde{u}_j = u_0\, m^{s_j},$$
   ve eşit $\tilde{u}_j$ değerine sahip blokları tek bir aşamada gruplar.
    1. :numref:`fig_regnet_staircase`, RegNetX-200MF için sonucu gösterir. Hesaplamayı $d = 22$, $u_0 = 24$, $a = 24.48$ ve $m = 2.54$ (makaledeki $w_0, w_a, w_m$) değerlerine sahip RegNetX-400MF için yineleyin: aşama sayısını, her aşamanın $d_i$ derinliğini ve en yakın 8'in katına yuvarlanmış aşama genişliklerini hesaplayın.
    1. $m \to 1$ iken ve $m$ büyürken aşama sayısı ve $\tilde{u}_j \approx u_j$ basamak yaklaşıklığı nasıl davranır?
    1. (a) şıkkındaki yuvarlanmış aşama genişliklerinizden hangileri ortak $g = 16$ grup genişliğine tam bölünmez ve bunlar nasıl ayarlanmalıdır?
   :exlabel:`ex_cnn-design-quantized-widths`

<!--en:ae53ac4a-->
1. [code] **RegNetY (sıkıştır ve uyar ekleme).** RegNetY, sıkıştır ve uyar kapısı `SE` yapısını (:numref:`subsec_se`, $r = 4$ indirgeme oranıyla) her `ResNeXtBlock` içine gruplu $3 \times 3$ evrişiminden hemen sonra yerleştirir :cite:`Radosavovic.Kosaraju.Girshick.ea.2020`.
    1. `RegNetX32` aşama yapılandırmasıyla `RegNetY32` modelini kurun. Eklenen parametre sayısını $2c^2/r$ formülünü kullanarak öngörün ve bunu `d2l.num_params` karşısında doğrulayın.
    1. `RegNetY32` modelini $96 \times 96$ Fashion-MNIST üzerinde eğitin ve doğrulama doğruluğu ile dönem başına süresini `RegNetX32` ile karşılaştırın. Neredeyse sıfır çarpma-toplama eklemesine karşın `SE` neden ölçülebilir duvar saati süresi ekler?
   :exlabel:`ex_cnn-design-regnety`

<!--en:832b94b8-->
1. [code] **RegNet kurallarını bozmak.** ● Kabaca eşleştirilmiş parametre sayılarında her biri bir AnyNetX$_E$ kuralını (:numref:`subsec_regnet`) ihlal eden üç `RegNetX32` çeşitlemesi gerçekleştirin: (i) azalan aşama derinlikleri ($d_1 > d_2$), (ii) aşamalar arasında eşit olmayan grup genişlikleri ve (iii) aşamalar arasında farklılaşan $b_i > 1$ darboğaz sıkıştırması. Her çeşitlemeyi Fashion-MNIST üzerinde üç kez eğitin, `RegNetX32` ile karşılaştırın ve bulgularınızı :numref:`fig_regnet-fig` içindeki topluluk CDF'leriyle kıyaslayın. İhlal başına elle seçilmiş tek bir ağı sınamak neden iki deneysel CDF'yi karşılaştırmaktan daha zayıf kanıt sunar?
   :exlabel:`ex_cnn-design-vionet`

<!--en:3c984cf9-->
1. [extended] **Bir ConvNeXt tasarım uzayı.** ● `ConvNeXt` gövde ve alt örnekleme katmanlarıyla birlikte `ConvNeXtBlock` (:numref:`sec_convnext`, $t \in \{2, 4\}$ genişleme oranını bir argüman olarak ekleyerek) kullanarak $d_i \in \{1, 2, 4\}$ aşama derinliklerini ve $c_i \in \{32, 64, 128\}$ genişliklerini örnekleyen iki aşamalı bir AnyNet tasarım uzayı kurun.
    1. AnyNet'in aşama başına dört serbestlik derecesinden ($d_i, c_i, g_i, b_i$) hangilerinin `ConvNeXtBlock` içinde doğrudan bir karşılığı vardır ve hangileri derinlemesine ayrılabilirlik nedeniyle sabitlenir?
    1. Kısıtsız uzaydan 16 ağ, ortak $t_1 = t_2$ genişleme oranlı 16 ağ ve $c_1 \le c_2$ ile $d_1 \le d_2$ koşullarını dayatan 16 ağ örnekleyin. Her birini $96 \times 96$ Fashion-MNIST üzerinde 2 dönem boyunca eğitin, üç deneysel hata CDF'sini (:eqref:`eq_edf`) çizin ve hangi RegNet ilkelerinin ConvNeXt bloklarına taşındığını denetleyin.
   :exlabel:`ex_cnn-design-convnext-space`

<!--en:31f866eb-->
[Tartışmalar](https://d2l.discourse.group/t/7462)

<!--en:d418b2a7-->
[Tartışmalar](https://d2l.discourse.group/t/7463)

<!--en:d1c5dfb3-->
[Tartışmalar](https://d2l.discourse.group/t/8738)

<!--en:0e4642d5-->
[Tartışmalar](https://d2l.discourse.group/t/18009)

<!--en:ab210935-->
Evrişimli Ağ Tasarım Uzayları (RegNet)<br>**AnyNet şablonu · anakütle hata CDF'leri · aşamalı uzay arıtımı · nicemlenmiş doğrusal genişlikler · RegNetX32**

<!--en:31761307-->
::: {.slide title="Elle Tasarlanmış Modellerden Topluluk Tasarım Uzaylarına"}

<!--en:a5c18c67-->
[Motivasyon ve Tekil Model Aramasının Sınırları]{.kicker}

<!--en:148aec12-->
- **Nokta aramasının sınırları:** Elle ayarlama ve NAS, tek bir bütçede tek bir model için $1.8 \times 10^{18}$ büyüklüğündeki bir samanlığı arayarak $(3,4,6,3)$ veya $(3,3,9,3)$ gibi anlaşılması güç aşama derinlikleri üretir.

<!--en:87454ec3-->
- **Tasarım uzayı damıtımı (RegNet, Radosavovic vd., 2020):** Parametreli uzay başına $n=500$ model örnekler ve tüm FLOP rejimlerine genellenen yalın yapısal kuralları keşfetmek için deneysel hata CDF'lerini $\hat{F}(e)$ karşılaştırır.

<!--en:275ed874-->
::: {.slide title="AnyNet Tasarım Uzayı: 16 Serbestlik Derecesi"}

<!--en:9610a108-->
[Kısıtsız Şablon]{.kicker}

<!--en:5ae161b3-->
*AnyNet* şablonu gövde–ana yapı–başlık makro düzenini sabitlerken dört aşamasının her birinde $(i = 1, 2, 3, 4)$ dört hiperparametreyi serbest bırakır:

<!--en:5518916a-->
- **Sabit gövde ve başlık:** Adım aralığı 2 olan $3\times 3$ gövde ($c_0 = 32$ kanal, BN, ReLU) ve küresel ortalama ortaklama + doğrusal başlık.

<!--en:8799cfe4-->
- **Aşama başına dört serbest sayı ($d_i, c_i, b_i, g_i$):** $i$. aşama; $c_i$ çıktı kanalı, $b_i \in \{1, 2, 4\}$ darboğaz sıkıştırma oranı (böylece darboğaz genişliği $c_i / b_i$ olur) ve $g_i \in \{1, 2, \ldots, 32\}$ *grup genişliği* (böylece grup sayısı $(c_i / b_i)/g_i$ olur) ile $d_i$ adet ResNeXt bloğunu (§{sec_resnet}) üst üste dizer.

<!--en:edc510e6-->
- **$1.8 \times 10^{18}$ aday model:** $d_i \le 16$ ve $c_i \le 1024$ (8'in katları) örneklemek $(16 \cdot 128 \cdot 3 \cdot 6)^4 \approx 1.8 \times 10^{18}$ farklı mimari üretir.

<!--en:eed2b063-->
::: {.slide title="Parametreli AnyNet Omurgasının Gerçekleştirimi"}

<!--en:30e13891-->
[Modüler Kod Şablonu]{.kicker}

<!--en:82957f13-->
`AnyNet` içinde her aşama, `bot_mul` $= 1/b_i$ olmak üzere 4 elemanlı bir `(depth, num_channels, groups, bot_mul)` demetiyle belirtilir ve her aşamanın açılış bloğu `strides=2` ile alt örnekleme yapar:

<!--en:9cf07d72-->
::: {.slide title="Deneysel Hata CDF'leri ile Tasarım Uzaylarını Karşılaştırma"}

<!--en:2c0f30e4-->
[İstatistiksel Yöntembilim]{.kicker}

<!--en:3f9ed38f-->
- **Stokastik baskınlık:** $\hat{F}_1(e)$ eğrisi $\hat{F}_2(e)$ eğrisinin üstünde ve solunda yer alıyorsa 1. uzaydan rastgele seçilen bir ağ herhangi bir $e$ hata eşiğini daha yüksek olasılıkla geçer.

<!--en:b12ae4d6-->
- **Topluluk bakışı:** Gürültülü tek nokta en iyileri yerine geçerli mimarilerin tüm dağılımını değerlendirir.

<!--en:d4f49cf3-->
::: {.slide title="Tasarım Uzayı Arıtımı: AnyNetXA'dan AnyNetXE'ye"}

<!--en:f9f0dc24-->
[ImageNet Topluluk Kanıtı]{.kicker}

<!--en:1dcfb984-->
$\approx 400\text{M}$ çarpma-toplamada (10 ImageNet dönemi) uzay başına $n = 500$ model örneklemek dört yapısal kural damıtır:

<!--en:11e7c4b7-->
- **$\text{AnyNetX}_A \to \text{AnyNetX}_B$ (ortak $b_i = b$):** Aşamalar boyunca tek bir darboğaz oranını bağlamak CDF'yi korur ($49.0\% \to 49.2\%$ ortalama hata) ve 3 ayar düğmesini eler.

<!--en:6b19ae37-->
- **$\text{AnyNetX}_B \to \text{AnyNetX}_C$ (ortak $g_i = g$):** Aşamalar boyunca tek bir grup genişliğini bağlamak da CDF'yi korur ($49.4\%$, 3 ayar düğmesini daha eler).

<!--en:f07e0462-->
- **$\text{AnyNetX}_C \to \text{AnyNetX}_D$ (artan genişlikler $c_{i+1} \ge c_i$):** Ortalama hatayı **6 puan düşürerek $43.2\%$** düzeyine indirir (azalan genişlikler $c_{i+1} < c_i$ ise $63.2\%$ düzeyine kötüleşir).

<!--en:2817b177-->
- **$\text{AnyNetX}_D \to \text{AnyNetX}_E$ (artan derinlikler $d_{i+1} \ge d_i$):** Ortalama hatayı **$42.7\%$** düzeyine kırpar ($16 \to 10$ kısıtlı aşama düğmesi).

<!--en:ced90e17-->
::: {.slide title="AnyNet Örneği Boyunca Çarpma-Toplamaları Toplama"}

<!--en:8365710d-->
[FLOP Bütçe Muhasebesi]{.kicker}

<!--en:1aafb36f-->
- **Doğrusal gruplu $3 \times 3$ maliyeti:** $b=1$ ve $g$ grup genişliğiyle grup sayısı $= c/g$ olur; dolayısıyla blok başına gruplu $3 \times 3$ MAC sayısı $= 9 r^2 g c$ değeridir.

<!--en:93056b14-->
::: {.slide title="Hesaplama Eşleştirmeli Aday Mimarileri Örnekleme"}

<!--en:f4579ce1-->
[112Mn MAC Bütçesinde Reddetme Örneklemesi]{.kicker}

<!--en:f3933ad9-->
`sample_arch`, rastgele $d_i \in \{1,\ldots,8\}$ derinlikleri ve farklı $c_i \in \{16, 32, \ldots, 256\}$ genişlikleri çeker, $c_1 < c_2$ (`increasing=True`) veya $c_1 > c_2$ (`increasing=False`) koşulunu dayatmak için genişlikleri sıralar ve $112\text{M}$ çarpma-toplama bütçemizin $\pm 20\%$ aralığındaki modelleri kabul eder:

<!--en:68553b1e-->
::: {.slide title="Fashion-MNIST Üzerinde Artan ve Azalan Genişliklerin Sınanması"}

<!--en:d8398283-->
[Küçük Ölçekli Topluluk Deneyi]{.kicker}

<!--en:6743c5d1-->
$112\text{M} \pm 20\%$ çarpma-toplamada artan genişlikli ($c_1 < c_2$) $n = 12$ iki aşamalı ağ ve azalan genişlikli ($c_1 > c_2$) $12$ ağ örnekliyor ve her birini $96\times 96$ Fashion-MNIST üzerinde 1 dönem eğitiyoruz:

<!--en:e9af2c80-->
- **Görev karmaşıklığı duyarlılığı:** $c_{i+1} \ge c_i$ koşulu ImageNet topluluk ortalamalarını **20 yüzde puanı** ($43\%$ ve $63\%$) ayırırken 10 sınıflı Fashion-MNIST üzerinde iki CDF **1 yüzde puanının altında** farklılık gösterir (ortalama hata $\approx 12\%$, en iyi $\approx 11\%$).

<!--en:b1c9f1bd-->
- **Bilimsel çıkarım:** Makul hemen her evrişimli ağın tek bir dönemde $\approx 88\%$ doğruluğa ulaştığı basit bir gri tonlamalı veri kümesinde erken yüksek çözünürlüklü aşamalar üst aşama anlamsal kapasitesini aç bırakmaz. Tasarım kuralları asla veri kümesinden bağımsız yasalar değildir.

<!--en:02e53641-->
::: {.slide title="RegNetX Ailesi: Nicemlenmiş Doğrusal Genişlik Basamakları"}

<!--en:7a2d70e6-->
[AnyNetXE'den RegNetX'e]{.kicker}

<!--en:81bd99ac-->
- **Nicemlenmiş doğrusal basamak:** Blok genişlikleri $s_j = \operatorname{round}(\log(u_j/u_0)/\log m)$ geometrik aşamalarına oturtulan doğrusal bir $(u_0, a)$ rampasını izler.

<!--en:9d3a264c-->
- **Darboğaz yok ($b = 1$):** 16 aşama hiperparametresini $(d, u_0, a, m, g)$ beşlisine indirger.

<!--en:ecdf1c7f-->
::: {.slide title="Fashion-MNIST İçin RegNetX32 Kurulumu"}

<!--en:9bafa7c7-->
[RegNetX32 Gerçekleştirimi]{.kicker}

<!--en:cc240e25-->
RegNetX kurallarını ($b = 1$, ortak grup genişliği $g = 16$, artan derinlikler $d_1 < d_2$, artan genişlikler $c_1 < c_2$) izleyerek 32 katmanlı, iki aşamalı bir `RegNetX32` kuruyoruz ($1\text{ stem} + (4 + 6) \times 3\text{ block convs} + 1\text{ head} = 32\text{ layers}$):

<!--en:024e1392-->
::: {.slide title="Kontrollü Kıyaslama: RegNetX32 ve ResNet-18"}

<!--en:3078e51d-->
[Deneysel Kanıt]{.kicker}

<!--en:fa285b89-->
Hem `RegNetX32` hem de `ResNet18` modellerini bire bir aynı `AnyNet` optimize edicisi ($0.9$ momentumlu SGD, $10^{-3}$ eşleşik ağırlık sönümü, $\eta_0 = 0.1$ değerine 1 dönemlik doğrusal ısınma + kosinüs çürümesi) altında $96\times 96$ Fashion-MNIST üzerinde 10 dönem boyunca eğitiyoruz:

<!--en:5fe60df9-->
| Model ($96^2$, 10 dönem) | Parametre | Çarpma-toplama | Doğrulama doğruluğu |

<!--en:b2c62a49-->
| **ResNet-18** (4 aşama) | $11.18\text{M}$ | $319\text{M}$ | $\approx 94.0\%$ |

<!--en:a83336e5-->
| **RegNetX32** (2 aşama) | **$0.52\text{M}$** | **$112\text{M}$** | **$\approx 94.0\%$** |

<!--en:bb08ea48-->
| **RegNetX-400MF..1.6GF** | $4.8\text{--}8.3\text{M}$ | $70\text{--}290\text{M}$ | $93\text{--}94\%$ |

<!--en:8eb721d8-->
- **$21\times$ daha az ağırlık, $3\times$ daha az MAC:** `RegNetX32`, parametrelerinin $<5\%$ kadarını kullanarak ResNet-18'in $\approx 94\%$ doğruluğunu yakalar.

<!--en:2f9ee3e7-->
::: {.slide title="ResNet-18'i Adil Karşılaştırma İçin AnyNet Alt Sınıfı Türetme"}

<!--en:78c9556c-->
[Eşleştirilmiş Protokollü Temel Çizgi]{.kicker}

<!--en:a0e85c98-->
ResNet-18 gövde–ana yapı–başlık şablonunu paylaştığından her iki modelin de bire bir aynı momentumlu SGD + ağırlık sönümü optimize edicisini devralması için `AnyNet` sınıfından alt sınıf türetiyor ve `d2l.Residual` ile `stem` ve `stage` metotlarını geçersiz kılıyoruz:

<!--en:30ce10d1-->
::: {.slide title="Üç İncelik: Optimize Edici Eşleşmesi, Tavan ve Gecikme"}

<!--en:d0da1ad0-->
[Sistem ve Deney Tuzakları]{.kicker}

<!--en:e35aadea-->
- **1. Mimari–optimize edici eşleşmesi:** Momentum + ağırlık sönümü olmadan `RegNetX32`, ResNet-18'in $\approx 93\%$ değerine karşılık $\approx 91\%$ düzeyine düşer.

<!--en:e64462a6-->
- **2. Veri kümesi tavanı:** Daha büyük 4 aşamalı RegNet modelleri aynı $\approx 94\%$ Fashion-MNIST tavanında düzlüğe ulaşır.

<!--en:c5af6b4e-->
- **3. GPU gecikmesi:** Çarpma-toplamaların üçte birinde `RegNetX32` (32 katman, gruplu), dönem başına ResNet-18'den (18 katman, yoğun) kabaca $1.5\times$ daha uzun sürer: çalışma süresi FLOP sayısını değil aktivasyonları izler. Karşılaştırılabilir FLOP değerlerinde RegNet modelleri, EfficientNet modellerinden **$5\times$ katına kadar daha hızlı** çalışır.

<!--en:72e12ebf-->
::: {.slide title="Kavram Kontrolü: Nicemlenmiş Basamaklar, Grup Sayıları ve EDF'ler"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:071b5283-->
Tasarım uzayları ve RegNet parametreleştirmesi hakkındaki anlayışınızı sınayın:

<!--en:cb4d12bb-->
1. **Grup sayısı ve grup genişliği:** `RegNetX32` içinde 1. aşamanın genişliği $c_1 = 64$ ve 2. aşamanın genişliği $c_2 = 160$ olup her ikisinde de darboğaz oranı $b = 1$ ve ortak *grup genişliği* $g = 16$ değeridir. $3\times 3$ evrişim 1. aşamada ve 2. aşamada kaç grup (`groups = (c_i / b) // g`) kullanır?

<!--en:9cef72d6-->
2. **Nicemlenmiş doğrusal basamak:** Bir RegNet'in başlangıç genişliği $u_0 = 24$, eğimi $a = 36$ ve geometrik adım oranı $m = 2.5$ olsun. $j = 2$ bloğu için nicemlenmemiş doğrusal genişlik $u_2$ nedir, hangi $s_2 = \operatorname{round}(\log(u_2/u_0)/\log m)$ aşama dizinine oturur ve $\tilde{u}_2 = u_0 m^{s_2}$ değeri kaçtır?

<!--en:cb48bc48-->
3. **Deneysel CDF'leri okuma:** $\mathcal{A}$ uzayında $18\%$ hatalı tek bir aykırı model bulunduğunu ancak ortalama hatanın $52\%$ olduğunu, buna karşılık $\mathcal{B}$ uzayında tüm $e > 20\%$ değerleri için $\hat{F}_\mathcal{B}(e) > \hat{F}_\mathcal{A}(e)$ koşuluyla en düşük hatanın $19\%$ ve ortalama hatanın $42\%$ olduğunu varsayın. Tasarım uzayı yöntembilimi neden $\mathcal{B}$ uzayını yeğler?

<!--en:f0f4dccf-->
::: {.slide title="Kavram Kontrolü: Nicemlenmiş Basamaklar, Grup Sayıları ve EDF'ler (Yanıtlar)"}

<!--en:26a317d8-2-->
[Kavram Kontrolü]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:d3a65c3a-->
1. **1. aşama:** $64 / 16 = \mathbf{4\text{ groups}}$. **2. aşama:** $160 / 16 = \mathbf{10\text{ groups}}$. Grup genişliğini $g = 16$ değerinde sabit tutmak paralel grupların sayısını (küme büyüklüğünü) aşama genişliğiyle orantılı büyümeye zorlar.

<!--en:8b6e7bac-->
2. $u_2 = 24 + 36(2) = 96$. $\log(96/24) / \log(2.5) = \log(4) / \log(2.5) \approx 1.386 / 0.916 \approx 1.513$ olduğundan yuvarlama $s_2 = \mathbf{2}$ aşama dizinini ve $\tilde{u}_2 = 24 \times 2.5^2 = \mathbf{150}$ nicemlenmiş genişliğini verir (bu değer 8'in katı olarak $152$ değerine yuvarlanır).

<!--en:0f27bf18-->
3. Şans eseri bulunan tek bir nokta örneği gürültülüdür ve hesaplama bütçeleri arasında aktarılamaz; düzgün stokastik baskınlık ($\hat{F}_\mathcal{B} > \hat{F}_\mathcal{A}$) ise yapısal kısıtın geçerli ağların tüm dağılımını sistematik olarak zenginleştirdiğini kanıtlar.

<!--en:bcc25f39-->
::: {.slide title="Özet: Ağ Tasarım Uzayları Üzerine Temel Çıkarımlar"}

<!--en:d018528e-->
[Özet]{.kicker}

<!--en:d819240e-->
| Tasarım uzayı / kavram | Kısıt / matematiksel kural | Topluluk etkisi ve çıkarım |

<!--en:e0e705a5-->
| **AnyNet ($\text{AnyNetX}_A$)** | 4 aşama $\times$ 4 serbest sayı $(d_i, c_i, b_i, g_i) \implies 16$ düğme | $\sim 1.8 \times 10^{18}$ ResNeXt tarzı ağı kapsar; ImageNet 10 dönemlik ortalama hata $49.0\%$ |

<!--en:f30c9ab7-->
| **Deneysel hata CDF'si** | FLOP eşleştirmeli $n=500$ model üzerinde $\hat{F}(e) = \frac{1}{n}\sum_{j=1}^n \mathbf{1}(e_j \le e)$ | Gürültülü tekil model nokta en iyileri yerine tüm mimari dağılımlarını değerlendirir |

<!--en:d75d9eb7-->
| **Ortak $b$ ve $g$ ($\text{AnyNetX}_C$)** | 4 aşamanın tümünde $b_i = b$ ve $g_i = g$ ($16 \to 10$ düğme) | **Sıfır doğruluk kaybı** ($49.4\%$ ortalama hata); hiperparametre arama karmaşıklığını yarıya indirir |

<!--en:218037fe-->
| **Monoton aşamalar ($\text{AnyNetX}_E$)** | Azalmayan genişlikler $c_{i+1} \ge c_i$ ve derinlikler $d_{i+1} \ge d_i$ | ImageNet ortalama hatasını **yaklaşık 6 puan** düşürür ($49\% \to 43\%$); kolay Fashion-MNIST üzerinde $<1$ puan değerindedir |

<!--en:f40fbf15-->
| **RegNetX ailesi** | $b = 1$ (darboğaz yok) + nicemlenmiş doğrusal rampa $u_j = u_0 + a j$ | 16 aşama sayısını $(d, u_0, a, m, g)$ beşlisine indirger; `RegNetX32`, $21\times$ daha az ağırlıkla ResNet-18'i ($\approx 94\%$) yakalar |
