<!--en:30d49f41-->
# ConvNeXt: ResNet Modelini Adım Adım Modernleştirme

<!--en:c5cc31ab-->
Bu bölümde şimdiye kadar incelediğimiz her mimari evrişimliydi ve 2020 yılına kadar evrişimli ağlar başlıca görüntü sınıflandırma liderlik tablolarının zirvesinde yer aldı. Ardından, örtüşen tek bir uzamsal evrişim bile içermeyen, *dikkat* (attention) mekanizması etrafında kurulu mimariler öne geçti. İlk görsel Transformer modeli bunu 2020 sonlarında ImageNet'ten çok daha büyük bir ön eğitim kümesinin yardımıyla başardı. 2021 yılında ise *Swin Transformer* :cite:`liu2021swin` böyle bir desteğe ihtiyaç duymadı: yalnızca ImageNet üzerinde eğitildiğinde, benzer büyüklükteki ResNet-50 modelinin %76.1 değerine karşılık %81.3 ilk-1 doğruluğuna ulaştı. Bu beş puanlık sıçramaya bizzat dikkat mekanizması mı yol açmıştı ve eğer öyleyse evrişimli ağlar artık eskimiş miydi?

<!--en:b3b4f1d4-->
Burada görsel Transformer mimarilerinin kısa bir özeti yeterlidir (bunları :numref:`chap_transformers` içinde eksiksiz olarak geliştireceğiz). Bir *görsel Transformer* :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` görüntüyü bir yama ızgarasına böler, her yamayı bir öznitelik vektörü olarak gömer ve diziyi özdeş bloklardan oluşan üst üste dizilmiş bir yapı boyunca işler. Her blok iki alt katmandan oluşur: her yamanın diğer yamaların veriye bağlı ağırlıklı ortalamasını hesaplamasını sağlayan bir *dikkat* katmanı ve ardından her yama vektörüne bağımsız olarak uygulanan noktasal bir MLP. Swin, dikkati yerel $7 \times 7$ pencereler içinde hesaplayıp aşamalar arasında alt örnekleme yaparak hiyerarşik evrişimli ağ yapısını geri kazandırır.

<!--en:b3e0ff6f-->
:numref:`sec_training_recipes` sonrasında beş puanlık farkı tek başına dikkat mekanizmasına bağlamaya hemen kuşkuyla yaklaşmalıyız. Swin, 2015 yılına ait bir ResNet modelinden dikkat dışında en az bir düzine noktada ayrılır: 300 dönemlik modern bir reçeteyle eğitilir, görüntüleri yama gövdesiyle dilimler, derinliği aşamalar arasında farklı dağıtır ve farklı aktivasyon ile normalleştirme katmanları kullanır. Bu etkenleri birbirinden ayırmak için :citet:`liu2022convnet` çığır açıcı kontrollü bir deney yürüttü: standart bir ResNet-50 modelinden başlayarak Swin esinli modernleştirmeleri teker teker ekledi ve hiçbir aşamada dikkat katmanı eklemeden her değişiklikten sonra ImageNet ilk-1 doğruluğunu ölçtü. Ortaya çıkan saf evrişimli ağ *ConvNeXt*, bu bölümde halihazırda kurduğumuz yapı taşlarını kullanarak %82.0 değerine ulaşıp Swin-T'yi geride bırakır: modern eğitim reçeteleri (:numref:`sec_training_recipes`), derinlemesine evrişimler ile ters darboğazlar (:numref:`sec_efficient_cnns`) ve katman normalleştirme (:numref:`sec_batch_norm`). Onların çıkarma çalışmasındaki her satır tam bir ImageNet eğitimi gerektirdiğinden, yayımlanan yol haritasını adım adım inceleyecek, ConvNeXt mimarisini sıfırdan gerçekleştirecek ve ardından parametre sayısı eşleştirilmiş bir ResNet-18 modelinden başlayarak Fashion-MNIST üzerinde üç adımlı derli toplu bir modernleştirme yol haritası yürüteceğiz.

<!--en:2b70bd1e-->
## Modernleştirme Yol Haritası

<!--en:9e563797-->
:numref:`tab_convnext_roadmap`, :citet:`liu2022convnet` çalışmasında sınanan değişiklik dizisini bire bir izler. Her satır, hesaplama bütçesini Swin-T'nin görüntü başına yaklaşık 4.5 milyar çarpma-toplama işlemi (makalede 4.5 GFLOPs olarak raporlanmıştır) civarında sabit tutarken kendisinden önceki tüm değişiklikleri biriktirir.

<!--en:539829c1-->
:ConvNeXt modernleştirme yol haritası :cite:`liu2022convnet`. Tasarım değişiklikleri biriktikçe bir ResNet-50 modelinin ImageNet ilk-1 doğruluğu; her satır yaklaşık sabit maliyetle üstündeki tüm satırları içerir. Benzer maliyetli bir Transformer olan Swin-T %81.3 değerine ulaşır.

<!--en:7514b4e5-->
| Değişiklik | Anlamı | İlk-1 |

<!--en:048500dc-->
| (başlangıç noktası) | 2015 reçetesiyle ResNet-50 | %76.1 |

<!--en:ee1bdb96-->
| Modern eğitim reçetesi | 300 dönem, AdamW, Mixup, etiket yumuşatma, stokastik derinlik (:numref:`sec_training_recipes`) | %78.8 |

<!--en:f7c6bf8e-->
| Aşama oranı | aşama başına blok sayısı $(3, 4, 6, 3) \to (3, 3, 9, 3)$ | %79.4 |

<!--en:a1c9b63f-->
| Yamalama gövdesi | $7 \times 7$ adım aralığı 2 evrişim artı ortaklama $\to$ tek bir $4 \times 4$ adım aralığı 4 evrişim | %79.5 |

<!--en:ef74bc05-->
| Derinlemesine evrişimler | $3 \times 3$ evrişim derinlemesine olur; genişlik 64 kanaldan 96 kanala çıkar | %80.5 |

<!--en:89578dea-->
| Ters darboğaz | blok içinde sıkıştırmak yerine $4\times$ genişletme | %80.6 |

<!--en:71f13a8d-->
| Büyük çekirdekler | derinlemesine evrişim başa alınır ve $7 \times 7$ boyutuna büyütülür | %80.6 |

<!--en:aae0b946-->
| ReLU $\to$ GELU | Transformer modellerindeki gibi pürüzsüz bir aktivasyon | %80.6 |

<!--en:cd521e70-->
| Daha az aktivasyon | blok başına üç yerine tek aktivasyon | %81.3 |

<!--en:525058ea-->
| Daha az normalleştirme | blok başına üç yerine tek normalleştirme | %81.4 |

<!--en:34d162d0-->
| BN $\to$ LN | her konumda kanallar üzerinden katman normalleştirme | %81.5 |

<!--en:73b38d26-->
| Ayrı alt örnekleme | aşamalar arasında LN artı $2 \times 2$ adım aralığı 2 evrişim | %82.0 |

<!--en:45a10c81-->
Daha ilk satır, ağın tek bir katmanına bile dokunmadan tek seferdeki en büyük sıçramayı sağlar. :numref:`sec_training_recipes` bulgularıyla uyumlu biçimde, yalnızca eğitim reçetesini güncellemek bile dokunulmamış bir ResNet-50 modelini 2.7 yüzde puan yukarı taşır. 2015 ResNet-50 ile ConvNeXt arasındaki 5.9 puanlık toplam kazancın (bu sıralamayla) 2.7 puanı eğitimden, 3.2 puanı ise mimariden gelir; bu da modern bir Transformer modelini 2015 reçeteli bir ResNet ile yarıştırmanın eğitim reçeteleriyle mimarileri birbirine karıştırdığını doğrular.

<!--en:bba128fc-->
### Makro Tasarım

<!--en:831bbb6a-->
Sonraki iki satır ağın makro yapısını yeniden biçimlendirir. Swin-T bloklarını dört aşamaya $1{:}1{:}3{:}1$ oranında dağıtarak derinliği öznitelik haritalarının küçük ve hesaplamanın ucuz olduğu 3. aşamada yoğunlaştırır; ResNet-50'nin $(3, 4, 6, 3)$ düzenini $(3, 3, 9, 3)$ yapısına kaydırmak 0.6 puan ekler. Sırada gövde katmanı vardır. ResNet uzamsal boyutu dört kat küçültmek için örtüşen $7 \times 7$ boyutlu ve adım aralığı 2 olan bir evrişim ile hemen ardından maksimum ortaklama kullanırken, görsel Transformer görüntüyü ayrık yamalara böler ve her yamayı paylaşımlı bir doğrusal katmandan geçirir; bu işlem cebirsel olarak adım aralığı 4 olan örtüşmesiz bir $4 \times 4$ evrişimle bire bir aynıdır (:numref:`sec_padding`). Bu *yamalama* (patchify) gövdesine geçmek doğruluğu korurken (%79.5), tıpkı bir Transformer gibi her $4 \times 4$ yama başına bir belirteç vektörü üretir.

<!--en:e27dd1f8-->
### Derinlemesine Evrişimler ve Ters Darboğaz

<!--en:6a1aeed8-->
Bir Transformer bloğu hesaplamayı temiz biçimde iki aşamaya ayırır: dikkat mekanizması bilgiyi *uzamsal konumlar arasında* karıştırırken, MLP her konumda bilgiyi *kanallar arasında* karıştırır. :numref:`sec_depthwise_separable` içinde gördüğümüz üzere bir evrişimli ağ da tam olarak aynı çarpanlara ayırmayı yapabilir: *derinlemesine* (depthwise) evrişim her kanalın kendi içinde uzamsal karıştırma yapar, $1 \times 1$ evrişimler ise her pikselde kanallar arası karıştırma gerçekleştirir. ResNet darboğazındaki yoğun $3 \times 3$ katmanını derinlemesine evrişimle değiştirmek hesaplama maliyetini o kadar düşürür ki 1. aşama genişliği (Swin-T ile eşleşecek biçimde) 64 kanaldan 96 kanala çıkarılabilir ve doğruluk %80.5 seviyesine sıçrar.

<!--en:cc700527-->
Uzamsal evrişim yoğun yerine derinlemesine olduğunda maliyeti genişlikle karesel değil doğrusal ölçeklenir; bu da filtreleme öncesinde kanalları sıkıştırma gerekçesini ortadan kaldırır. Bu nedenle ConvNeXt, MobileNetV2'nin *ters darboğaz* (inverted bottleneck) yapısını (:numref:`sec_efficient_cnns`) benimser: ince bir artık akışı koruyup blok içinde $4\times$ genişleterek (Transformer MLP katmanındaki $1\times \to 4\times \to 1\times$ geometrisinin aynısı) doğruluğu %80.6 düzeyine taşır.

<!--en:818d022d-->
Uzamsal filtreleme hafifleyince çekirdek boyutunu büyütmek de kolaylaşır. İlk olarak derinlemesine evrişimi $4c$ yerine $c$ kanal üzerinde çalışacak biçimde bloğun en başına taşımak doğruluğu 0.7 puan düşürür (%79.9; yol haritasındaki tek düşüş budur); ardından çekirdeği $3 \times 3$ boyutundan $7 \times 7$ boyutuna genişletmek bu kaybı anında geri kazanır. Tek bir $7 \times 7$ filtre, üst üste dizilmiş üç adet $3 \times 3$ katmanın alıcı alanıyla eşleşir (:numref:`sec_padding`). İkisi de aynı pencereyi kapsıyorsa tek bir büyük çekirdek neden avantaj sağlasın? Üst üste dizilmiş katmanlar pencereyi eşitsiz biçimde tarar: merkezdeki bir pikselden çıktıya sınırdaki bir piksele kıyasla çok daha fazla yol ulaşır; dolayısıyla üst üste dizilmiş yapının *etkin* alıcı alanı kabaca Gauss biçimlidir ve kuramsal alıcı alandan çok daha küçüktür :cite:`Luo.Li.Urtasun.ea.2016`. Tek bir $7 \times 7$ çekirdek ise penceredeki her konuma öğrendiği ağırlığı tek katmanda doğrudan verebilir. VGG döneminde (:numref:`sec_vgg`) yoğun $7 \times 7$ çekirdekler aşırı maliyetliydi ($k^2 c_\textrm{i} c_\textrm{o}$); oysa derinlemesine bir çekirdekte ($k^2 c$) $3 \times 3$ boyutundan $7 \times 7$ boyutuna geçmek blok hesaplamasının yalnızca çok küçük bir kısmını $49/9 \approx 5$ katsayısıyla büyütür. Doğruluk, Swin modelinin yerel dikkat penceresi boyutuyla bire bir örtüşen $7 \times 7$ noktasında doyuma ulaşır.

<!--en:b33cc02e-->
### Mikro Tasarım

<!--en:98b3b5d6-->
Son düzenleme grubu blok içindeki tekil katmanları iyileştirir. ReLU yerine Transformer modellerinin tercih ettiği pürüzsüz aktivasyon olan *GELU* :cite:`Hendrycks.Gimpel.2016` fonksiyonuna geçmek tek başına doğruluğu değiştirmez (%80.6). Asıl fark yaratan adım, aktivasyon ve normalleştirme *sayısını* azaltmaktır. Klasik bir ResNet darboğazı her üç evrişimden sonra bir normalleştirme ve bir aktivasyon koyarken, bir Transformer bloğu MLP katmanı içinde yalnızca tek bir aktivasyon ve daha az normalleştirme kullanır. Üç GELU katmanından ikisini kaldırıp yalnızca iki $1 \times 1$ katman arasındaki tek GELU'yu bırakmak doğruluğu 0.7 puan artırarak tablodaki en büyük mikro tasarım kazancını sağlar. (İki doğrusal olmayan dönüşümü kaldırmanın doğruluğu neden artırdığına dair henüz keskin bir kuramsal ispat yoktur; bunu temiz bir deneysel bulgu olarak görmek en doğrusudur.) Üç normalleştirmeyi teke indirmek 0.1 puan ekler; kalan tek normalleştirmeyi yığın normalleştirmeden kanallar boyunca konum bazlı *katman normalleştirmeye* (:numref:`subsec_layer-normalization-in-bn`) çevirmek ise 0.1 puan daha kazandırır (%81.5). :numref:`fig_resnet_vs_convnext_block`, özgün ResNet darboğazı ile ortaya çıkan ConvNeXt bloğunu (aşağıda açıklanan öğrenilebilir kanal bazlı katman ölçeği $\boldsymbol{\gamma}$ dahil) karşılaştırır.

<!--en:bf78d4e3-->
![ResNet-50 darboğaz bloğu ve yol haritasının onu dönüştürdüğü ConvNeXt bloğu. Üç normalleştirme ve üç aktivasyon bire iner; sıkıştır-işle-genişlet darboğazı, başında $7 \times 7$ derinlemesine evrişim bulunan bir ters darboğaza dönüşür ve toplama öncesinde dalı öğrenilebilir kanal bazlı bir $\boldsymbol{\gamma}$ katman ölçeği çarpar.](../img/arch-resnet-vs-convnext-block.svg)

<!--en:42161037-->
Son olarak, ResNet her aşamanın ilk bloğu içinde adım aralığı 2 olan bir evrişimle alt örnekleme yaparken, Swin aşamalar arasına özel yama birleştirme katmanları yerleştirir. Ayrı alt örnekleme katmanlarını (aşamalar arasında katman normalleştirme ve ardından adım aralığı 2 olan $2 \times 2$ evrişim; ayrıca eğitimi kararlı kılmak için gövdeden sonra ve doğrusal başlıktan önce ek normalleştirmeler) benimsemek yol haritasını %82.0 ile tamamlar. :numref:`fig_convnext`, klasik gövde–ana yapı–başlık düzeninde (:numref:`sec_googlenet`) $(96, 192, 384, 768)$ genişlikli $(3, 3, 9, 3)$ blokları üst üste dizen birleştirilmiş ConvNeXt-T omurgasını gösterir.

<!--en:c73b5217-->
![ConvNeXt-T. Evrişim artı ortaklama yapısının yerini yamalama gövdesi alır; 3, 3, 9 ve 3 blokluk aşamalar ayrı LN artı $2 \times 2$ adım aralığı 2 alt örnekleme katmanlarıyla birleştirilir; ana yapının hiçbir yerinde ortaklama yoktur.](../img/arch-convnext.svg)

<!--en:fb705e5d-->
Eşit hesaplama bütçesinde ConvNeXt-T, tek bir dikkat katmanı bile kullanmadan Swin-T modelini geride bırakır. Buradan çıkarılacak ders evrişimlerin doğası gereği dikkatten üstün olduğu değil, 2021 yılındaki doğruluk farkının tek başına dikkatten ziyade eğitim reçeteleri ve mimari tasarım temizliğinden kaynaklandığıdır: eşleştirilmiş ayarlamalar altında her iki yaklaşım da benzer biçimde ölçeklenir.

<!--en:50c31334-->
## Gerçekleştirim

<!--en:956d50c7-->
Modernleştirme yol haritası eklediğinden daha fazla katmanı çıkardığı için ConvNeXt bloğunu gerçekleştirmek son derece sadedir.

<!--en:87a6e561-->
### ConvNeXt Bloğu

<!--en:fa3d9c60-->
Her blok sırasıyla $7 \times 7$ derinlemesine evrişim, konum bazlı katman normalleştirme, $1 \times 1$ genişletme ($c \to 4c$), GELU ve $1 \times 1$ izdüşüm ($4c \to c$) uygular, ardından artık girdiyi ekler. Makaledeki iki eğitim kararlılaştırıcısı bloğa eşlik eder. *Katman ölçeği* :cite:`touvron2021cait`, artık dalı $10^{-6}$ ile ilklenen öğrenilebilir kanal bazlı bir $\boldsymbol{\gamma}$ vektörüyle (yığın normalleştirme ölçeğinden farklıdır) çarpar; böylece her blok neredeyse birim dönüşüm olarak başlar ve derin optimizasyon pürüzsüz biçimde devreye girer. Bu mekanizma, bir artık dalın son yığın normalleştirmesi ölçeğini sıfırdan başlatmanın ResNet için yaptığı işi (:numref:`subsec_residual-blks`) katman normalleştirmeli blok için yapar. *Stokastik derinlik* ise eğitim sırasında `d2l.drop_path` aracılığıyla artık dalların tamamını rastgele düşürür (:numref:`sec_training_recipes`).

<!--en:99c3d4f8-->
Katman normalleştirme her uzamsal konumdaki kanal vektörü boyunca çalıştığından, kanallar-sonda düzenindeki `(batch, height, width, channels)` biçimli bir tensörde son eksen üzerinde standart `LayerNorm` işlemine karşılık gelir; iki $1 \times 1$ evrişim de aynı eksen üzerinde sıradan doğrusal katmanlardır. :citet:`liu2022convnet` yaklaşımını izleyerek tüm evrişim ve doğrusal katman ağırlıklarını sıfır ek girdiyle $\mathcal{N}(0, 0.02^2)$ dağılımından ilkliyoruz.

<!--en:10cd6d69-->
Görüntüler kanallar-önde düzeninde saklandığından blok `axis=1` üzerinden normalleştirme yapar ve $1 \times 1$ evrişimlerini evrişim katmanı olarak tutar.

<!--en:2a72720c-->
Görüntüler kanallar-önde düzeninde saklandığından `LayerNorm2d` normalleştirme için eksenleri kanallar-sonda düzenine çevirip geri döndürür; blok da iki doğrusal katmanının çevresinde aynı işlemi uygular.

<!--en:2e5c3cbe-->
Görüntüler kanallar-sonda düzeninde saklandığından blok kütüphanenin katman normalleştirmesini ve yoğun katmanlarını doğrudan kullanır.

<!--en:9076b3b8-->
### Tam Ağ

<!--en:d3acc2b1-->
VGG mimarisinde olduğu gibi (:numref:`sec_vgg`), tam mimari `(depth, channels)` aşama tanımları demeti üzerinde döner; yamalama gövdesi ve katman normalleştirmeyle başlar, ana yapının hiçbir yerinde uzamsal ortaklama kullanmadan aşamalar arasına özel alt örnekleme katmanları yerleştirir. Stokastik derinlik düşürme olasılıkları ilk blokta 0 değerinden son blokta `drop_path_max` değerine doğrusal olarak artar. Fashion-MNIST için $(40, 80, 160, 320)$ genişliklerine ve $(2, 2, 6, 2)$ aşama derinliklerine sahip küçük *ConvNeXt-atto* profilini benimseyerek tıpkı ConvNeXt-T gibi üçüncü aşamayı en derin tutuyoruz. `norm` yapısını bir argüman ve `stem` katmanını bir metot olarak dışarı açmak, aşağıdaki çıkarma çalışmasında bunları değiştirmeyi son derece kolaylaştırır.

<!--en:7ac5c063-->
$64 \times 64$ boyutlu Fashion-MNIST girdilerinde yamalama gövdesi $16 \times 16$ boyutlu bir ızgara üretir; üç alt örnekleme katmanı ise küresel ortalama ortaklama öncesinde çözünürlüğü sırasıyla $8 \times 8$, $4 \times 4$ ve $2 \times 2$ düzeyine indirir. Çıktı şeklini kontrol edelim ve eğitilebilir parametreleri sayalım.

<!--en:2bad9a37-->
ConvNeXt-atto modelimiz tam olarak 3 376 450 parametre içerir; bu da ResNet-18 modelinin 11.2 milyon parametresinin (:numref:`sec_resnet`) kabaca üçte biridir. Yanlış yapılandırılmış herhangi bir genişlik veya çekirdek boyutu bu tam sayıyı anında değiştireceğinden, parametre sayısını tutturmak her yeniden gerçekleştirim için güvenilir bir sağlamlık kontrolüdür.

<!--en:d5dc597f-->
## Fashion-MNIST Üzerinde Küçük Yol Haritası

<!--en:fb403840-->
:numref:`tab_convnext_roadmap` içindeki her tercih 1.3 milyon adet $224 \times 224$ ImageNet fotoğrafı üzerinde doğrulanmıştı. Aynı mimari kararlar $64 \times 64$ boyutlu küçük gri tonlamalı giysi görüntülerine de taşınır mı? Bunu öğrenmek için kendi derli toplu birikimli yol haritamızı çalıştırıyoruz: parametre sayısı eşleştirilmiş bir kontrol modelinden, taban genişliği 64 kanaldan 35 kanala daraltılmış bir ResNet-18 ağından (3.35M parametre) başlayarak ConvNeXt değişikliklerini üç birikimli adımda uyguluyoruz. Her model, :numref:`sec_training_recipes` içindeki modern reçeteyle (ayrıştırılmış ağırlık sönümü kullanan AdamW, %10 doğrusal ısınma artı kosinüs sönümlemesi, etiket yumuşatma ve Mixup; :numref:`chap_optimization` AdamW optimize edicisini ayrıntılı biçimde ele alır) tam Fashion-MNIST üzerinde 20 dönem boyunca eğitilir. Mimariyi temiz biçimde yalıtmak amacıyla ConvNeXt'in stokastik derinlik oranını 0 olarak ayarlıyoruz; böylece her iki aile de bire bir aynı düzenlileştirmeyi paylaşır.

<!--en:a3efe332-->
Eğitim yordamını bir `ModernRecipe` karışım sınıfı (mixin) olarak paketlemek, doğrulama kaybını yalın çapraz entropi olarak tutarken yol haritasındaki her modelin tam olarak aynı optimize ediciyi, çizelgeyi ve karma eğitim adımını miras almasını sağlar.

<!--en:897adc24-->
Temel modelimiz `CompactResNet18`, ResNet'in standart $7 \times 7$ adım aralığı 2 gövdesi ve maksimum ortaklamasının arkasına 35, 70, 140 ve 280 genişliklerinde `d2l.Residual` bloklarını (:numref:`sec_resnet`) üst üste dizer.

<!--en:ae3af592-->
Makaledeki değişiklikleri mimari bölgelere göre üç temiz adımda topluyoruz: (1) ResNet'in gövdesini ve yığın normalleştirmesini korurken bloklarını ve aşamalarını ConvNeXt'in $7 \times 7$ ters darboğazları, $(2, 2, 6, 2)$ aşama oranı, tek GELU/normalleştirmesi, katman ölçeği ve ayrı alt örneklemesiyle değiştirmek (:numref:`tab_convnext_roadmap` içindeki sekiz satırı kapsar); (2) yığın normalleştirmeyi katman normalleştirmeyle değiştirmek ve (3) tam ConvNeXt mimarisine ulaşmak için ResNet gövdesini $4 \times 4$ yamalama gövdesiyle değiştirmek. (Özgün makale gövdeyi daha erken değiştirmiş olsa da, tekil adımlara düşen paylar az miktar değişebilse bile nihai mimari sıralamadan bağımsızdır.) `ResNetStemConvNeXt` içinde `stem` metodunu ezmek ve `norm` argümanını değiştirmek dört modelin tamamını temizce gerçekleştirir.

<!--en:a96fac67-->
Dört modelin tamamını sırayla eğitelim, parametre sayılarını ve son doğrulama doğruluklarını kaydedelim.

<!--en:bdb0ba0d-->
Şimdi `roadmap` üzerindeki her adım için parametre sayısını ve 20 dönemlik doğrulama doğruluğunu görüntülemek üzere `results` üzerinde dönüyoruz.

<!--en:91750d9c-->
:Makalenin yol haritasının yanında Fashion-MNIST üzerindeki yol haritamız. Son sütun, $64 \times 64$ çözünürlükte modern reçeteyle 20 dönem sonundaki doğrulama doğruluğudur ve tekrarlanan çalıştırmaların kararlılığına yuvarlanmıştır; makale sütunu, her adımın kapsadığı :numref:`tab_convnext_roadmap` satırlarının ImageNet ilk-1 kazançlarını toplar.

<!--en:dfbf7dc3-->
| Adım | Makaledeki satırlar | ImageNet kazancı | Parametre | Doğrulama doğruluğu |

<!--en:569dbb99-->
| Küçük ResNet-18 | (modern reçeteli ResNet-50) | | 3.35M | ≈ %94 |

<!--en:da372328-->
| ConvNeXt blokları ve aşamaları, BN | aşama oranından daha az normalleştirmeye ve ayrı alt örneklemeye | +3.0 | 3.38M | ≈ %94 |

<!--en:bb2785fb-->
| BN $\to$ LN | BN $\to$ LN | +0.1 | 3.38M | ≈ %94 |

<!--en:7b866602-->
| Yamalama gövdesi | yamalama gövdesi | +0.1 | 3.38M | ≈ %92 |

<!--en:df64c61a-->
:numref:`tab_convnext_local` içindeki sonuçlar $64 \times 64$ Fashion-MNIST veri kümesine nelerin aktarılıp nelerin aktarılmadığını net biçimde ortaya koyar. ResNet'in örtüşen gövdesi korunduğunda ConvNeXt'in modernleştirilmiş blokları, aşama oranı ve katman normalleştirme, parametre sayısı eşleştirilmiş `CompactResNet18` modelimizle başa baş kalır (~%94, görüntü başına ~43–46 milyon çarpma-toplama aralığında). ~%92 seviyesine yaşanan ~2 puanlık düşüşün tamamı, $224 \times 224$ ImageNet üzerinde nötr kalan tek bir adımdan kaynaklanır: tek bir doğrusal izdüşümle doğrudan kaba bir $16 \times 16$ ızgaraya atlayan örtüşmesiz $4 \times 4$ adım aralığı 4 yamalama gövdesi. ImageNet çözünürlüğünde ayarlanmış mimari tercihler düşük çözünürlüklü alanlara körü körüne taşınmaz ve birikimli bir çıkarma çalışması hangi bileşenin uyarlanması gerektiğini anında saptar.

<!--en:89c23ea2-->
## Sınırlar ve Açık Problemler

<!--en:445b387f-->
ConvNeXt, eşleştirilmiş reçeteler altında gözetimli sınıflandırmada saf evrişimli ağların hiyerarşik görsel Transformer modellerini yakaladığını göstermiş olsa da iki aktif araştırma cephesi açık kalır:

<!--en:da5732b3-->
1. **Maskeli özgözetimli ön eğitim:** Maskeli öz kodlayıcılarda :cite:`he2022masked` olduğu gibi rastgele görüntü yamalarını düşürmek bir yama belirteçleri dizisi için doğalken, yoğun kayan evrişimler maskelenmiş boşlukların üzerinden bilgi sızdırır. *ConvNeXt V2* :cite:`woo2023convnextv2` bu boşluğu seyrek evrişimler ve Küresel Tepki Normalleştirmesi ile kapatır (Alıştırma :exref:`ex_convnext-global-response-normalization`).

<!--en:dacf6f37-->
2. **Küresel bağlam:** $7 \times 7$ boyutlu bir derinlemesine filtre bile yereldir; bu da aşırı büyük derinlemesine çekirdeklerin :cite:`ding2022replknet`, biçim değiştirebilir evrişimlerin ve melez evrişim-dikkat yapılarının büyük ölçekte nasıl karşılaştırılacağı sorusunu açık bırakır.

<!--en:30ac03ff-->
## Özet

<!--en:1ca2bb4d-->
Standart bir ResNet-50 modelinden başlayan ConvNeXt, Swin esinli iyileştirmeleri teker teker uyguladı: 300 dönemlik modern eğitim reçetesi (+2.7 puan), $1{:}1{:}3{:}1$ aşama oranı, $4 \times 4$ adım aralığı 4 yamalama gövdesi, $4\times$ ters darboğazın başında yer alan $7 \times 7$ derinlemesine evrişim, blok başına tek bir GELU ve LayerNorm, katman ölçeği ve ayrı $2 \times 2$ adım aralığı 2 alt örnekleme katmanları. Bu değişiklikler bir arada dikkat mekanizması kullanmadan ImageNet üzerinde %82.0 doğruluğa ulaşır. $64 \times 64$ Fashion-MNIST üzerinde ConvNeXt'in ana yapısı ve LayerNorm katmanı parametre sayısı eşleştirilmiş bir ResNet-18 ile başa baş gelirken (~%94), kaba $4 \times 4$ yamalama gövdesi ~2 puana mal olur.

<!--en:2294243a-->
## Alıştırmalar

<!--en:c936467e-->
1. **Derinlemesine katmanı başa taşıma ve çekirdek büyütme aritmetiği.** :numref:`tab_convnext_roadmap` içinde "Büyük çekirdekler" satırının hemen öncesinde her blok, $1 \times 1$ evrişimle $c \to 4c$ genişletme yapar, $4c$ kanalı $3 \times 3$ derinlemesine evrişimle filtreler ve ikinci bir $1 \times 1$ evrişimle $4c \to c$ izdüşümü uygular. "Büyük çekirdekler" adımı önce derinlemesine evrişimi bloğun *en başına* ($4c$ yerine $c$ kanal üzerinde çalışacağı yere) taşır, ardından çekirdeğini $7 \times 7$ boyutuna büyütür.
    1. Taşımadan önce ($4c$ üzerinde $3 \times 3$), taşımadan sonra ($c$ üzerinde $3 \times 3$) ve $c$ üzerinde $7 \times 7$ boyutuna büyüttükten sonra derinlemesine katmanın uzamsal piksel başına çarpma-toplama sayısını hesaplayın. Net değişimi, çekirdeği *olduğu yerde* $4c$ kanal üzerinde $7 \times 7$ boyutuna büyütmenin getireceği maliyetle karşılaştırın.
    1. $c = 96$ ve $c = 384$ değerlerinde $7 \times 7$ derinlemesine evrişim, tam `ConvNeXtBlock` yapısının piksel başına çarpma-toplama sayısının ($49c + 8c^2$) ne kadarlık bir kesrini oluşturur?

<!--en:c3ea99ca-->
1. **ConvNeXt içinde parametrelerin dağılımı.**
    1. Bu bölümdeki `ConvNeXt` modeli ($3{,}376{,}450$ parametre) için parametrelerin tam oranını şu bileşenlerde hesaplayın: (i) $7 \times 7$ derinlemesine evrişimler, (ii) $1 \times 1$ genişletme ve izdüşüm katmanları, (iii) blok içindeki normalleştirme ve katman ölçeği vektörleri, (iv) alt örnekleme katmanları ve (v) gövde ile başlık.
    1. Bir `ConvNeXtBlock` ile iki katmanlı bir `Residual` bloğunun (:numref:`sec_resnet`, $1 \times 1$ kısayolu olmadan) parametre sayısını $c$ genişliğinin fonksiyonu olarak ifade edin. Büyük $c$ değerleri için `ConvNeXtBlock` asimptotik olarak hangi çarpanla daha parametre verimlidir ve bu çarpanı hangi tasarım tercihi açıklar?

<!--en:d1bd7ee0-->
1. [code] **Katman ölçeği ve stokastik derinlik karşılaştırması.** :numref:`tab_convnext_local` içindeki yol haritası reçetesi altında `ConvNeXt` modelini $\gamma_0 = 10^{-6}$ katman ölçeği ilklemesiyle (varsayılan), $\gamma_0 = 1$ ile ve katman ölçeğini tamamen kaldırarak eğitin; eğitim eğrilerini karşılaştırın. Hem $10^{-6}$ düzeyindeki katman ölçeği hem de stokastik derinlik (:numref:`sec_training_recipes`) derin bir ağı eğitimin başında fiilen daha sığ hale getirir: her bir mekanizmanın nasıl çalıştığını, eğitimin hangi aşamasında etkin olduğunu ve değerlendirme sırasındaki ağı değiştirip değiştirmediğini karşılaştırın.

<!--en:cbfe078b-->
1. [code] **Küresel tepki normalleştirmesi (ConvNeXt V2).** ConvNeXt V2 :cite:`woo2023convnextv2` katman ölçeğini kaldırır ve her bloğun içinde GELU'nun hemen arkasına küresel tepki normalleştirmesi (GRN) ekler. $C$ kanallı bir $\mathbf{X}$ öznitelik haritası için $g_c = \|\mathbf{X}_c\|_2$, $c$ kanalının uzamsal $\ell_2$ normu ve $\bar{g} = \frac{1}{C}\sum_{c=1}^C g_c$ olsun. GRN, her kanalı öğrenilebilir bir afin dönüşüm ve artık bağlantıyla göreli tepkisine göre yeniden ölçekler:
   $$\mathrm{GRN}(\mathbf{X})_c = \gamma_c \frac{g_c}{\bar{g} + \epsilon} \mathbf{X}_c + \beta_c + \mathbf{X}_c,$$
   burada $\epsilon = 10^{-6}$ olup GRN'nin birim dönüşüm olarak başlaması için $\boldsymbol{\gamma}, \boldsymbol{\beta}$ sıfırla ilklenir. GRN'yi birkaç satır kodla gerçekleştirin, katman ölçeği yerine `ConvNeXtBlock` içine yerleştirin ve :numref:`tab_convnext_local` yol haritası reçetesi altında doğrulama doğruluğunu karşılaştırın.
   :exlabel:`ex_convnext-global-response-normalization`

<!--en:efc082d2-->
1. [code] **Derinlemesine çekirdek boyutu taraması.** ● :numref:`tab_convnext_local` reçetesi altında `ConvNeXt` modelini $3 \times 3$, $7 \times 7$ ve $11 \times 11$ derinlemesine çekirdeklerle (sırasıyla 1, 3 ve 5 dolgu ile) eğitin; parametre sayılarını, çarpma-toplama işlemlerini, dönem başına gerçek çalışma süresini ve doğrulama doğruluğunu karşılaştırın. Dönem başına gerçek çalışma süresi $7 \times 7$ boyutundan $11 \times 11$ boyutuna geçerken neden toplam çarpma-toplama sayısının işaret ettiğinden çok daha hızlı artar?

<!--en:f083bf2d-->
1. [code] **2×2 mimari-reçete çıkarma çalışması.** ● :numref:`tab_convnext_local` içindeki ilk ve son satırlar modern AdamW/Mixup/yumuşatma reçetesi altında `CompactResNet18` ile `ModernConvNeXt` modellerini karşılaştırır. Her iki mimariyi :numref:`sec_training_recipes` içindeki Reçete A altında (momentumlu SGD, basamaklı azaltma, Mixup veya etiket yumuşatma olmadan, tepe öğrenme oranını yeniden ayarlayarak) eğitip $2 \times 2$ çıkarma karesini tamamlayın. Modern eğitim reçetesi her iki mimariyi eşit ölçüde güçlendiriyor mu?

<!--en:edb361f4-->
[Tartışmalar](https://d2l.discourse.group/t/36762)

<!--en:839b6fcc-->
ConvNeXt: ResNet Modelini Adım Adım Modernleştirme<br>**Swin-T karşısında kontrollü ablasyon · $7\times 7$ derinlemesine + $4\times$ ters darboğaz · tek GELU/LayerNorm · yamalama gövdesi tuzağı**

<!--en:a413214a-->
::: {.slide title="Özdikkat 2021'de Evrişimli Ağları Eskitti mi?"}

<!--en:b8129b07-->
[Motivasyon ve Swin-T Meydan Okuması]{.kicker}

<!--en:745bfbf6-->
- **2021 Swin-T meydan okuması:** Swin-T ($4.5\textrm{G}$ MAC), 2015 ResNet-50 modelinin **$76.1\%$** değerine karşılık ImageNet ilk-1 doğruluğunda **$81.3\%$** seviyesine ulaştı.

<!--en:aa02b7da-->
- **Karışan değişkenler:** Swin-T aynı zamanda 300 dönemlik AdamW reçetesini, aşama oranını, gövdeyi, darboğaz geometrisini ve normalleştiriciyi de değiştirmişti.

<!--en:b0d0a715-->
- **ConvNeXt (Liu vd., 2022):** ResNet-50'yi adım adım modernleştirmek *sıfır dikkat katmanıyla* **$82.0\%$** doğruluğa ulaşır.

<!--en:18e6e279-->
::: {.slide title="On Bir Adımlı ConvNeXt Modernleştirme Yol Haritası"}

<!--en:df528262-->
[Birikimli ImageNet Çıkarma Çalışması]{.kicker}

<!--en:b2d2e4e6-->
- **Adım 1, 300 dönemlik modern reçete (+%2.7):** Dokunulmamış ResNet-50'yi $76.1\% \to 78.8\%$ seviyesine taşır (toplam kazancın %46'sı).

<!--en:a72818cf-->
- **Adım 2–6, makro yapı ve $7 \times 7$ ters darboğaz (+%1.8):** $(3,3,9,3)$ aşamalar, $4 \times 4_{s4}$ yamalama gövdesi, $4\times$ ters darboğazın başında derinlemesine $7 \times 7$ evrişim ($80.6\%$).

<!--en:ce2447a8-->
- **Adım 7–11, mikro sadeleştirme (+%1.4):** 1 GELU, 1 LayerNorm, katman ölçeği ve ayrı $2 \times 2_{s2}$ alt örnekleyiciler (**$82.0\%$**).

<!--en:70abae3c-->
::: {.slide title="Makro Tasarım: Reçete, 1:1:3:1 Aşamalar ve Yamalama Gövdesi"}

<!--en:971aa8b6-->
[Adım 1–3: Makro Yapı]{.kicker}

<!--en:8e16de5b-->
- **Aşama oranı $(3,4,6,3) \to (3,3,9,3)$ (+%0.6):** Blokların %50'sini 3. aşamada ($14 \times 14$ çözünürlük) yoğunlaştırır.

<!--en:5433ef7d-->
- **Yamalama gövdesi ($224^2$ üzerinde +%0.1):** Örtüşen $7 \times 7_{s2}$ + MaxPool yapısını örtüşmesiz $4 \times 4$ adım aralığı 4 evrişimle değiştirir (ViT yama gömmesiyle özdeştir, ancak $64 \times 64$ küçük görüntüler için fazla kabadır).

<!--en:0c3eb298-->
::: {.slide title="Blok Geometrisi: Derinlemesine + 1×1 Yapısı Transformer ile Örtüşür"}

<!--en:c3eba31e-->
[Adım 4–6: Çarpanlara Ayırma ve 7×7 Çekirdekler]{.kicker}

<!--en:90679531-->
- **Derinlemesine evrişimi başa taşımak:** $\textrm{DWConv}_{7\times 7}$ katmanını $c \to 4c$ genişletmesinden *önce* konumlandırmak $4c$ yerine $c$ kanalı filtreler (piksel başına $196c$ yerine $49c$ MAC).

<!--en:629e58bd-->
- **Blok MAC sayısının $<6\%$ kadarıyla geniş uzamsal çekirdek:** Toplam blok hesaplaması piksel başına $49c + 8c^2$ kadardır; $c=96$ için $7 \times 7$ uzamsal filtre blok MAC sayısının yalnızca **$6.0\%$** kadarıdır ($c=384$ için $1.6\%$).

<!--en:6d4d09ac-->
::: {.slide title="Mikro Tasarım: Neden Daha Az Aktivasyon ve Normalleştirme Kazanır?"}

<!--en:c52f312f-->
[Adım 7–11: Blok Sadeleştirmesi]{.kicker}

<!--en:7f3fd738-->
ResNet-50 darboğazını ConvNeXt bloğuyla karşılaştırmak, fazlalık aktivasyon ve normalleştirmeleri çıkarmanın doğruluğu $+1.4$ puan nasıl artırdığını açıkça ortaya koyar:

<!--en:92a62e2a-->
- **Blok başına tek GELU ($+0.7\%$):** Klasik ResNet her evrişimden sonra ReLU koyar (blok başına 3 adet). İki $1\times 1$ katman arasında (tıpkı bir Transformer MLP katmanı gibi) yalnızca *tek* bir GELU tutmak yol haritasındaki en büyük mikro tasarım sıçramasını sağlar.

<!--en:7b1301e4-->
- **Blok başına tek LayerNorm ($+0.2\%$):** $7\times 7$ derinlemesine evrişimden hemen sonra piksel bazlı tek bir kanal `LayerNorm` katmanı bırakır.

<!--en:2901ed94-->
- **Katman ölçeği $\boldsymbol{\gamma} \in \mathbb{R}^c$ (ilkleme $10^{-6}$):** Derin blokların birim dönüşüme yakın başlaması için toplama öncesinde artık dalı çarpar.

<!--en:8de6e316-->
::: {.slide title="Ayrı Alt Örnekleme Katmanları ve Tam ConvNeXt-T"}

<!--en:ca6f2a60-->
[Tam Omurga Topolojisi]{.kicker}

<!--en:c2f554c2-->
ResNet her aşamanın ilk artık bloğu *içinde* adım aralığı 2 olan bir evrişimle alt örnekleme yaparken, ConvNeXt aşamalar *arasına* özel $\textrm{LayerNorm} + 2\times 2\text{ stride-2 conv}$ yama birleştirme katmanları yerleştirir ($+0.5\%$):

<!--en:92f8dd11-->
- **Ana yapıda sıfır ortaklama:** Alt örnekleme tamamen örtüşmesiz adım aralığı 4 ($4\times 4$ gövde) ve adım aralığı 2 ($2\times 2$ aşamalar arası) evrişimlerle yürütülür.

<!--en:07569a9f-->
- **Kararlılık sağlayan normalleştirmeler:** Her $2\times 2$ adım aralığı 2 alt örnekleme evrişiminden önce, gövdeden sonra ve küresel ortalama ortaklamadan sonra `LayerNorm` eklemek, uzamsal belirteçler birleşirken aktivasyon ölçeğindeki ani sıçramaları önler.

<!--en:aef0235d-->
- **Nihai ImageNet sonucu:** **%82.0** (ayarlanmış EMA ile %82.1); eşit FLOP bütçesi ve daha yüksek iş çıkarma hızıyla Swin-T'nin %81.3 değerini geçer.

<!--en:9525227f-->
::: {.slide title="ConvNeXt Bloğunun Gerçekleştirimi"}

<!--en:a4fbb6b9-->
[Kod Gerçekleştirimi]{.kicker}

<!--en:79705590-->
::: {.slide title="Tam ConvNeXt Sınıfını Birleştirme"}

<!--en:7fd9e4ea-->
[Omurga Gerçekleştirimi]{.kicker}

<!--en:cdf6505c-->
`ConvNeXt` aşamalar arasında alt örnekleme yapar ve yol düşürme oranını bloklar boyunca doğrusal artırır:

<!--en:979e2f41-->
::: {.slide title="ConvNeXt-Atto Şekillerini ve Parametre Sayısını Doğrulama"}

<!--en:bfee07a2-->
[Sağlamlık Kontrolü: 3 376 450 Parametre]{.kicker}

<!--en:48f0018e-->
- **Derli toplu Atto piramidi:** $(2, 2, 6, 2)$ derinlikleri ve $(40, 80, 160, 320)$ genişlikleri toplamda $3.38\textrm{M}$ parametreye ulaşır (ResNet-18 boyutunun $1/3$ kadarı).

<!--en:cfd6719c-->
::: {.slide title="Adil Çıkarma İçin Paylaşımlı ModernRecipe Karışım Sınıfı"}

<!--en:d4c97741-->
[Kontrollü Eğitim Protokolü]{.kicker}

<!--en:442240ba-->
`ModernRecipe` yol haritasındaki her adım için optimize ediciyi ve düzenlileştirmeyi sabitler:

<!--en:52dc538f-->
::: {.slide title="64×64 Fashion-MNIST Üzerinde Kontrollü Üç Adımlı Çıkarma"}

<!--en:5b3f4289-->
[Yerel Modernleştirme Yol Haritası]{.kicker}

<!--en:526101a8-->
`ModernRecipe` sabit tutulduğunda, üç adım parametre eşleştirmeli `CompactResNet18` modelini `ConvNeXt` mimarisine dönüştürür:

<!--en:7baaece1-->
::: {.slide title="ImageNet Tasarım Tercihleri Küçük Görüntü Görevlerine Zarar Verdiğinde"}

<!--en:793b88f8-->
[Çıkarma Sonuçları ve Çözünürlük Tuzağı]{.kicker}

<!--en:958965a4-->
- **Ana yapı + LN $\approx 94.0\%$ düzeyinde berabere:** Örtüşen gövde korunduğunda `CompactResNet18` ile eşleşir.

<!--en:b531a4ca-->
- **Yamalama tuzağı ($\approx -2$ puan):** Örtüşmesiz $4 \times 4_{s4}$ gövde $64 \times 64$ küçük görüntülerde fazla kabadır.

<!--en:32e76c34-->
::: {.slide title="Ufuk Noktaları: Maskeli Ön Eğitim ve Küresel Tepki Normalleştirmesi"}

<!--en:638a8d0c-->
[ConvNeXt V2 ve Açık Sorular]{.kicker}

<!--en:b8c74fb7-->
- **Seyrek MAE ön eğitimi:** Alt manifold seyrek evrişimleri maskelenmiş sıfırların sızmasını önler.

<!--en:79e05660-->
- **Küresel tepki normalleştirmesi (GRN):** Ölü veya çökmüş kanalları önlemek için kanal L2 normlarını ($g_c = \|\mathbf{X}_c\|_2$) katman ortalaması $\bar{g}$ değerine göre normalleştirir.

<!--en:a17b64a1-->
::: {.slide title="Kavram Kontrolü: Blok FLOP Sayısı, Parametreler ve Katman Ölçeği"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:fef1ccdc-->
- **1. Blok MAC dağılımı ($c=96$):** $7 \times 7$ derinlemesine evrişim piksel başına $49c = 4{,}704$ MAC (**yalnızca %6.0**) tutarken iki $1 \times 1$ katman $8c^2 = 73{,}728$ MAC harcar.

<!--en:28079747-->
- **2. Derinlemesine katman neden başa alınır:** $4c$ yerine $c$ kanalı filtrelemek $4\times$ tasarruf sağlar ($196c$ karşısında $49c$).

<!--en:ec52d9fe-->
- **3. LayerScale ve DropPath karşılaştırması:** LayerScale ($\gamma_0 = 10^{-6}$) değerlendirmede korunan belirlenimci bir çarpandır; DropPath ise değerlendirmede kapatılan ($b \equiv 1$) rastgele bir kapıdır.

<!--en:b818de07-->
::: {.slide title="Özet: ConvNeXt Mimarisinden Temel Çıkarımlar"}

<!--en:d018528e-->
[Özet]{.kicker}

<!--en:aca28f12-->
| Tasarım boyutu | Klasik ResNet-50 (2015) | Modernleştirilmiş ConvNeXt-T (2022) | ImageNet etkisi ve ilke |

<!--en:fa318c3e-->
| **Eğitim reçetesi** | 90 dönem, SGD + basamaklı azaltma, kırpma/çevirme | 300 dönem, AdamW, Mixup/CutMix, yumuşatma, EMA | **$+2.7\%$** ($76.1\% \to 78.8\%$); ViT farkının neredeyse yarısını açıklar |

<!--en:c3a556f1-->
| **Aşama oranı ve gövde** | $(3, 4, 6, 3)$ aşamalar; $7\times 7_{s2}$ + maksimum ortaklama | $(3, 3, 9, 3)$ aşamalar; $4\times 4_{s4}$ yamalama evrişimi | $224^2$ ImageNet üzerinde **$+0.7\%$** (ancak $4\times 4_{s4}$ gövde $64^2$ küçük görüntülerde $\approx 2\%$ kaybeder) |

<!--en:7cb7faf6-->
| **Uzamsal ve kanal karıştırma** | $4\times$ sıkıştırılmış darboğaz içinde yoğun $3\times 3$ | Başta $7\times 7$ derinlemesine evrişim + $4\times$ ters darboğaz | **$+1.1\%$**; $c=96$ için $49c$ derinlemesine maliyet, bloğun $49c + 8c^2$ MAC toplamının $\approx 6\%$ kadarıdır |

<!--en:d29f0747-->
| **Aktivasyonlar ve normalleştirmeler** | Blok başına 3 ReLU ve 3 BatchNorm | Blok başına **1 GELU** ve **1 piksel bazlı LayerNorm** | **$+0.9\%$**; blok başına 2 doğrusal olmayan dönüşümü kaldırmak tek başına $+0.7\%$ kazandırır |

<!--en:9cdffe32-->
| **Alt örnekleme ve ölçekleme** | Aşamanın 1. bloğu içinde adım aralığı 2 evrişim | Ayrı $\textrm{LN} + 2\times 2_{s2}$ evrişim; katman ölçeği $\boldsymbol{\gamma}=10^{-6}$ | **$+0.5\%$** (dikkat katmanı olmadan Swin-T'nin $81.3\%$ değerine karşı **$82.0\%$** seviyesine ulaşır) |
