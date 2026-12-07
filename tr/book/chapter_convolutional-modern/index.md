<!--en:c3e528a8-->
# Modern Evrişimli Sinir Ağları

<!--en:fcbebf97-->
Evrişim katmanlarının işleyişini ve LeNet mimarisini ele aldığımıza göre (:numref:`chap_cnn`), şimdi AlexNet modelinin 2012 ImageNet atılımından 2020'lerin başındaki evrişimli ağlar ile görsel Transformer modelleri arasındaki diyaloğa uzanan on yıllık evrişimli mimari tasarımının izini sürüyoruz. Her dönüm noktası modeli yalıtılmış birer yapı olarak ele almak yerine, her tasarım adımını hangi darboğazın tetiklediğini soruyor ve bölüm boyunca birikimli bir araç takımı taşıyoruz.

<!--en:b5e7c447-->
Açılış bölümleri elle bağlanmış katmanlardan modüler yapı taşlarına geçer. AlexNet (:numref:`sec_alexnet`), büyük etiketli veri kümeleri ile GPU'lar bir araya geldiğinde uçtan uca öznitelik öğrenmesinin elle tasarlanmış görsel işleme hatlarını nasıl geride bıraktığını gösterir; ReLU aktivasyonlarını, seyreltmeyi, veri artırmayı ve bölüm boyunca yeniden kullanılan ısınmalı kosinüs öğrenme oranı çizelgesini tanıtırken evrişimli hesaplama ile yoğun başlıktaki parametre sayısı arasındaki keskin dengesizliği gözler önüne serer. VGG, Ağ İçinde Ağ (NiN) ve GoogLeNet (:numref:`sec_blocks`), ağları yinelenebilir $3 \times 3$ bloklar halinde düzenleyerek, piksel başına kanalları $1 \times 1$ evrişimlerle karıştırarak, devasa yoğun başlıkların yerine küresel ortalama ortaklama koyarak ve gövde–ana yapı–başlık düzeni içinde paralel çok ölçekli dalları birleştirerek bu dengesizliği giderir.

<!--en:4e79ff87-->
Orta bölümler derinliği ve donanım verimliliğini ölçekler. Normalleştirme katmanları (:numref:`sec_batch_norm`) ara aktivasyonları mini yığın genelinde veya tekil örnekler içinde standartlaştırarak gizli katmanları ağırlık ölçeğine duyarsız kılar ve kullanılabilir öğrenme oranlarını mertebelerce genişletir. Artık ağlar (:numref:`sec_resnet`), $g = 0$ noktasında birim dönüşümü koruyan toplamsal $\mathbf{x} + g(\mathbf{x})$ kısayollarıyla derin yalın yapıların optimizasyon bozulmasını çözer; ardından bloğu gruplu evrişimler (ResNeXt) ve öznitelik birleştirme (DenseNet) yoluyla genişletir. Verimli evrişimli ağlar (:numref:`sec_efficient_cnns`), derinlemesine ayrılabilir çarpanlara ayırma, ters darboğazlar, bileşik ölçekleme, sıkıştır ve uyar kapıları ve yapısal yeniden parametreleme aracılığıyla doğruluğun yanında gecikme süresi, bellek ve enerjiyi öne çıkarırken işlem sayılarının neden çoğu zaman GPU gerçek çalışma süresinden ayrıştığını gösterir.

<!--en:e931cb7c-->
Kapanış bölümleri eğitim metodolojisini mimariden ayırır. Modern eğitim reçeteleri (:numref:`sec_training_recipes`), güncel optimizasyon ve düzenlileştirme tekniklerinin (AdamW, kosinüs ısınması, etiket yumuşatma, Mixup, CutMix, stokastik derinlik ve ağırlık ortalaması) hiç değiştirilmemiş bir ResNet üzerinde birkaç yüzde puanlık ImageNet doğruluğunu açıkladığını ortaya koyar. Böyle bir reçeteyi sabit tutan ConvNeXt (:numref:`sec_convnext`), dikkat mekanizması kullanmadan hiyerarşik görsel Transformer modellerini yakalamak üzere bir ResNet ağını adım adım modernleştirir; evrişimli tasarım uzayları (:numref:`sec_cnn-design`) ise RegNet ailesinin yalın yapısal kurallarını damıtmak için örneklenmiş topluluklar genelinde deneysel hata dağılımlarını karşılaştırır.

<!--en:e0422d3d-->
Modern Evrişimli Sinir Ağları<br>**AlexNet · bloklar · normalleştirme · artık kısayollar · verimli evrişimli ağlar · eğitim reçeteleri · ConvNeXt · RegNet**

<!--en:c9a3fb38-->
::: {.slide title="Daha Fazla LeNet Katmanı Üst Üste Dizme Pratikte Neden Başarısız Olur?"}

<!--en:acc8203e-->
[Temel Problem]{.kicker}

<!--en:8e2134cc-->
- **Sinyal ve bozulma kayması:** Sigmoid katmanları gradyanları $\le 1/4^L$ oranında küçültür; ReLU + BN ile bile 56 katmanlı yalın bir ağ 20 katmanlı bir ağdan daha kötü eğitilir ($\approx 0.28$ karşısında $0.20$ kayıp).

<!--en:42c9fb0c-->
- **%92 yoğun başlık şişkinliği ve FLOP ile gecikme farkı:** AlexNet/VGG ağırlıkların $>92\%$ kadarını başlığa yığar; derinlemesine evrişimler MAC sayısını $8\times$ keser ama GPU bellek bant genişliği sınırına takılır.

<!--en:8dc95df8-->
- **Karışan reçeteler:** Yalnızca modern bir reçete bile (LAMB, BCE kaybı, RandAugment/Mixup/CutMix, 600 dönem) hiç değiştirilmemiş bir ResNet-50 modeline $4.3$ puan ekler ($76.1\% \to 80.4\%$).

<!--en:38b564de-->
::: {.slide title="Bölüm Boyunca Mimari Araç Takımı"}

<!--en:99e0030a-->
[Bölüm Yol Haritası]{.kicker}

<!--en:a7bdbd8d-->
- **§§{sec_alexnet}–§{num:sec_blocks} (AlexNet, VGG, NiN, GoogLeNet):** Gövde–ana yapı–başlık şablonu içinde ReLU, seyreltme, $3 \times 3$ bloklar, $1 \times 1$ darboğazlar ve küresel ortalama ortaklama.

<!--en:c5d48b77-->
- **§§{sec_batch_norm}–§{num:sec_resnet} (normalleştirmeler ve artık bağlantılar):** BatchNorm, LayerNorm, GroupNorm, toplamsal $\mathbf{x} + g(\mathbf{x})$ kısayolları, gruplu ResNeXt blokları ve DenseNet birleştirmesi.

<!--en:136cab62-->
- **§§{sec_efficient_cnns}–§{num:sec_cnn-design} (verimlilik, reçeteler, ConvNeXt, RegNet):** Derinlemesine çarpanlara ayırma, RepVGG birleştirme, AdamW/Mixup/EMA, $7 \times 7$ ConvNeXt blokları ve anakütle hata CDF'leri.

<!--en:a2a396a1-->
::: {.slide title="Üç Birleştirici Tasarım Değişmezi"}

<!--en:acd261d6-->
[Temel Zihinsel Modeller]{.kicker}

<!--en:c98fd784-->
- **1. FLOP başına alıcı alan ve GAP:** Üst üste dizilmiş $3 \times 3$ evrişimler daha fazla doğrusal olmayan dönüşümle $5 \times 5$ ($25c^2$ karşısında $18c^2$) veya $7 \times 7$ ($49c^2$ karşısında $27c^2$) alanı kapsar; GAP 43 milyon parametreli başlıkları kaldırır.

<!--en:b524125d-->
- **2. Ölçek değişmezliği ve iç içe sınıflar:** $\textrm{BN}(a\mathbf{w}^\top\mathbf{h}) = \textrm{BN}(\mathbf{w}^\top\mathbf{h})$ olur ve $\mathbf{x} + g(\mathbf{x})$ yapısı $g=0$ noktasında birim dönüşümü korur ($\mathcal{F} \subseteq \mathcal{F}'$).

<!--en:7d7f0815-->
- **3. Çarpanlara ayırma ve yoğunluk karşılaştırması:** Derinlemesine ayrılabilir evrişimler MAC sayısını $1/c_\textrm{o} + 1/k^2 \approx 1/9$ oranına indirir, ancak belleği okuma başına $9c_\textrm{o}$ yerine $9$ MAC yoğunluğuyla okur.

<!--en:e47006f5-->
::: {.slide title="Kontrollü Fashion-MNIST Sürekli Kıyaslaması"}

<!--en:343fa0a9-->
[Deneysel Karşılaştırma]{.kicker}

<!--en:e8dd206b-->
- **AlexNet $\to$ çeyrek-VGG / ResNet-18:** Parametreler $46.8\textrm{M}$ değerinden $11.2\textrm{M}$ değerine (veya GAP ile $0.6\textrm{M}$ düzeyine) küçülürken doğruluk $91\%$ seviyesinden $93\text{--}94\%$ aralığına tırmanır.

<!--en:9616121d-->
- **BNLeNet ve ResNet-56:** BatchNorm kullanılabilir öğrenme oranı bandını $300\times$ genişletir ($\eta_0 \in [0.03, 10]$); artık atlamalar 56 katmanlı bozulmayı tersine çevirir.

<!--en:684beff0-->
- **ConvNeXt ve RegNetX32:** $3.38\textrm{M}$ ve $0.52\textrm{M}$ parametreyle ($21\times$ daha küçük) ResNet-18 ile başa baş gelir ($\approx 94\%$).
