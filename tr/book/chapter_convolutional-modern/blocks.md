<!--en:14015428-->
# Bloklar, Darboğazlar ve Dallar: VGG, NiN, GoogLeNet

<!--en:734692bf-->
AlexNet (:numref:`sec_alexnet`) katman katman tasarlanmıştı: şurada bir $11 \times 11$ çekirdek, burada 384 kanal ve birinci, ikinci ile beşinci evrişimlerden sonra maksimum ortaklama. Her katmanı elle ayarlamak sekiz katmanlı bir model için yönetilebilir olsa da yirmi veya daha fazla katmana ölçeklenmek sistematik tasarım kuralları gerektirir. Aynı ölçüde çarpıcı biçimde AlexNet, 47 milyon parametresinin %92'sini tam bağlı sınıflandırma başlığının içine yığar; burada bu parametreler aritmetiğin yalnızca %5'ine katkıda bulunur ve eğitim kümesini ezberlemekten kaçınmak için yoğun seyreltmeye dayanır. 2013 ile 2014 arasında üç dönüm noktası mimari bu darboğazları sırasıyla ele aldı. Uygulayıcılar bugün tam olarak bu modelleri nadiren devreye alsa da tanıttıkları yapısal fikirler neredeyse her modern evrişimli ağda yer alır.

<!--en:59f11b2c-->
İlk olarak *VGG* :cite:`Simonyan.Zisserman.2014`, tasarımı tekil katmanlardan ortaklamanın izlediği küçük $3 \times 3$ evrişimlerden oluşan yinelenebilir *bloklara* kaydırarak tüm bir mimariyi derli toplu bir blok belirtimleri listesine dönüştürdü. İkinci olarak *Ağ İçinde Ağ* (NiN) :cite:`Lin.Chen.Yan.2013`, şişkin tam bağlı başlığı tamamen ortadan kaldırdı; $1 \times 1$ evrişimler aracılığıyla her pikselde kanalları karıştırdı ve son öznitelik haritalarını küresel ortalama ortaklama ile doğrudan sınıf puanlarına indirgedi. Üçüncü olarak *GoogLeNet* :cite:`Szegedy.Liu.Jia.ea.2015`, her bloğun içinde birden çok filtre boyutunu paralel çalıştırarak tek bir çekirdek boyutuna bağlı kalmaktan kaçındı ve $1 \times 1$ kanal azaltma darboğazları sayesinde daha büyük evrişimleri hesaplanabilir düzeyde tuttu. Aşağıda üç mimarinin tümünü kuruyor, tıpkı AlexNet için yaptığımız gibi parametrelerini ve çarpma-toplamalarını sayıyor ve yan yana karşılaştırabilmek için aynı kosinüs çizelgesi altında Fashion-MNIST üzerinde eğitiyoruz.

<!--en:debe1453-->
## VGG: Tasarım Birimi Olarak Bloklar

<!--en:dd8fad6a-->
### Üst Üste Dizilmiş $3 \times 3$ Evrişimler

<!--en:3f6b9c8a-->
Her evrişim katmanını adım aralığı 2 olan bir ortaklama izleseydi $d$ genişliğindeki bir girdi, $1 \times 1$ boyutuna çökmeden önce en fazla $\lfloor\log_2 d\rfloor$ katmanı destekleyebilirdi ($224 \to 112 \to 56 \to 28 \to 14 \to 7 \to 3 \to 1$). Daha derine inmek, alt örneklemeden önce her uzamsal çözünürlükte adım aralığı 1 olan ve şekli koruyan birkaç evrişimi üst üste dizmeyi gerektirir.

<!--en:71ea682c-->
VGG :cite:`Simonyan.Zisserman.2014`, sol/sağ ve yukarı/aşağı komşuları yakalayan en küçük simetrik filtre olan $3 \times 3$ çekirdekleri standart hale getirdi. Üst üste dizilmiş iki $3 \times 3$ katman, tek bir $5 \times 5$ katmanla aynı $5 \times 5$ alıcı alanı $25c^2$ yerine $2 \cdot 9c^2 = 18c^2$ ağırlık kullanarak kapsar; üst üste dizilmiş üç $3 \times 3$ katman ise bir yerine üç ReLU doğrusal olmama katmanı eklerken $49c^2$ yerine $27c^2$ ağırlıkla $7 \times 7$ boyutlu bir pencereyi kapsar. Bir *VGG bloğu*, ReLU'lu `num_convs` adet dolgulu $3 \times 3$ evrişimi üst üste dizer ve ardından adım aralığı 2 olan $2 \times 2$ maksimum ortaklama uygular:

<!--en:0dbd5afd-->
### VGG Ağı

<!--en:76991338-->
Tam bir VGG ağı bu bloklardan oluşan bir diziyi birbirine zincirler ve AlexNet'in yoğun sınıflandırma başlığını ekler: seyreltmeli 4096 birimli iki gizli katman ve ardından çıktı katmanı. :numref:`fig_vgg`, VGG-11 ile AlexNet'i karşılaştırır. Beş ortaklama aşaması $224 \times 224$ boyutlu bir girdiyi yarıya indire indire $7 \times 7$ boyutuna düşürürken kanal genişliği aşamadan aşamaya iki katına çıkarak 512'ye ulaşır.

<!--en:078f5220-->
![Tek kanallı $224 \times 224$ görüntüler ve on sınıf için AlexNet (sol) ve VGG-11 (sağ); girdi alttadır. AlexNet'in katmanları tek tek seçilmiştir; VGG ise artan kanal sayılarında birkaç $3 \times 3$ evrişim ve ardından maksimum ortaklamadan oluşan tek bir bloğu yineler.](../img/arch-vgg.svg)

<!--en:eb54da00-->
Her VGG bloğu iki tam sayıyla (evrişim sayısı ve çıktı kanalı sayısı) eksiksiz belirtildiği için tüm evrişimli ana yapı, `(num_convs, out_channels)` demetlerinden oluşan bir liste (`arch`) olarak aktarılabilir. VGG tek bir katı mimari tanımlamak yerine *parametreli bir aile* tanımlar: VGG-11, VGG-16 ve VGG-19 bire bir aynı sınıfı paylaşır ve yalnızca `arch` bakımından ayrılır. Ağ topolojisini elle yazılmış kod yerine modüler veri olarak ele almak VGG'nin en kalıcı mirasıdır. :numref:`sec_alexnet` içinde olduğu gibi bu bölümdeki tüm ağları He-normal ağırlıklar ve sıfır ek girdilerle ilkliyoruz.

<!--en:4da14f49-->
AlexNet'te olduğu gibi ağlar `HybridSequential` kapsayıcılarından ve `HybridBlock` yapılarından oluşturulur ve `hybridize()` çağrısıyla tek bir çizgede derlenir. Gluon'daki `Dense` katmanı girdisini düzleştirdiği için başlığın ayrıca bir düzleştirme katmanına gereksinimi yoktur.

<!--en:6bf815dd-->
AlexNet'te olduğu gibi ilk mini yığın tembel katmanların şekillerini sabitledikten sonra `Trainer` her katmanda `weight_init` çağrısını yapar.

<!--en:c38ad8f5-->
Tohumlanmamış bir Keras ilkleyicisi her çağrıda aynı değerleri döndürdüğünden `he()` her katmana kendi ilkleyicisini verir.

<!--en:29e469ea-->
`init` sözlüğü, ağırlık ilkleyicisini ve rastgele sayı akışlarını her katmana taşır.

<!--en:211ab761-->
NNX katmanları kurulurken girdi boyutlarına gereksinim duyduğundan `VGG`, görüntü boyutunu `input_shape` olarak alır: ilk tam bağlı katman, $h \times w$ piksel ve $c$ kanallı son öznitelik haritası için $h w c$ adet sayı okur.

<!--en:ce5d79ce-->
Özgün makaledeki en küçük çeşitleme olan VGG-11, (1, 1, 2, 2, 2) evrişim katmanlı ve (64, 128, 256, 512, 512) kanallı beş bloğu üst üste dizer: sekiz evrişim katmanı artı üç yoğun katman olmak üzere toplam 11 parametreli katman içerir. Tek bir $224 \times 224$ görüntü üzerinde ara tensör şekillerini inceleyelim.

<!--en:c53876b3-->
Son evrişim bloğu $512 \times 7 \times 7$ boyutlu bir tensör üretir ve bu tensör yoğun başlığa girerken 25 088 özniteliğe düzleştirilir. Katmanları AlexNet'teki gibi toplamak, VGG-11'in 128.8 milyon parametre içerdiğini ve görüntü başına 7.5 milyar çarpma-toplama gerçekleştirdiğini gösterir; bu da AlexNet'in hesaplama yükünün sekiz katıdır. Parametreler ve hesaplama bir kez daha bambaşka yerlerde yaşar: yoğun başlık tüm ağırlıkların %93'ünü barındırır ve tek başına ilk $25{,}088 \times 4096$ matrisi 103 milyon parametreden sorumludur.

<!--en:70d292d9-->
### Eğitim

<!--en:7fb7b362-->
Bir Fashion-MNIST gösterimi için AlexNet'in sekiz katı hesaplama çalıştırmak gereksiz yere ağır olduğundan kanal sayıları 16, 32, 64, 128 ve 128 olan çeyrek genişlikli bir VGG-11 eğitiyoruz; bu model görüntü başına 512 milyon çarpma-toplama yürütür, yani AlexNet'in 938 milyonunun kabaca yarısı kadardır. Diğer tüm eğitim ayarları :numref:`sec_alexnet` ile eşleşir: $224 \times 224$ üst örneklenmiş görüntüler, 128 yığın boyutu ve AlexNet'in `configure_optimizers` metodu yeniden kullanılarak :numref:`sec_alexnet` içindeki ısınma ve kosinüs çizelgesiyle 10 dönemlik SGD.

<!--en:bec8842c-->
Bu kısımdaki ağlar arasında değişen tek hiperparametre tepe öğrenme oranıdır. 0.1 tepe değerinde aşağıdaki normalleştirilmemiş mimarilerin birkaçı kararsızlığa tehlikeli ölçüde yakın durur, zaman zaman ıraksar veya şans düzeyinde takılır; bu modeller bunun yerine 0.03 değerinde eğitilir. Çeyrek genişlikli VGG modelimiz 0.1 değerinde pürüzsüzce eğitilir ve 0.03 değerine göre 1.5 ile 2 yüzde puanı kazanç sağlar; bu nedenle onu 0.1 ile çalıştırıyoruz.

<!--en:be5ef793-->
Kosinüs ısınma çizelgesi eklenmiş olarak çeyrek genişlikli `VGG` modelimizi $224 \times 224$ Fashion-MNIST üzerinde 10 dönem boyunca eğitiyor ve doğrulama yörüngesini `val_acc['VGG']` içinde saklıyoruz.

<!--en:53d06342-->
Çeyrek genişlikli VGG modelimiz kabaca yarı aritmetikle AlexNet'in iki yüzde puanı önünde yaklaşık %93 doğrulama doğruluğuna ulaşır. Adil olmak gerekirse bu üstünlüğün büyük bölümü daha yüksek öğrenme oranını yansıtır: kısa süre sonra doğrulayacağımız gibi AlexNet'in 0.03 tepe değerinde aynı VGG %92'nin hemen altında tamamlar. Ancak evrişimli ana yapıyı daraltmanın neyi düzeltemediğine dikkat edin: evrişimler yalnızca 0.6 milyon parametreye küçülmüş olsa da yoğun başlık hâlâ $128 \times 7 \times 7 = 6272$ aktivasyonu 4096 gizli birime eşleyerek modelin 43.1 milyon parametresinin 42.5 milyonunu, yani şaşırtıcı bir biçimde %99'unu oluşturur. Bloklar ağın ana yapısını düzenli hale getirmiş ama başlığı eskisi kadar şişkin bırakmıştır.

<!--en:bfb24bf3-->
## NiN: $1 \times 1$ Evrişimler ve Küresel Ortalama Ortaklama

<!--en:6abc2384-->
Yoğun bir sınıflandırma başlığı, her kanalın her uzamsal koordinatını her gizli birime bağlayan ayrı bir ağırlık atadığı için on milyonlarca parametre tüketir. Tüm bu kapasite tek bir göreve hizmet eder: son öznitelik haritalarını sınıf logitlerine özetlemek. *Ağ İçinde Ağ* (NiN), her evrişim bloğunun içindeki doğrusal olmamayı eşzamanlı olarak zenginleştirirken bu yoğun başlıktan tamamen vazgeçip vazgeçemeyeceğimizi sorar. Standart bir evrişim ve ardından gelen ReLU'nun her yerel yamaya yalnızca eşiklenmiş doğrusal bir filtre uyguladığını hatırlayın. Çekirdeği büyütmeden aynı uzamsal pencerenin daha zengin bir doğrusal olmayan fonksiyonunu hesaplamak için piksel bazlı kanal karıştırma katmanlarını, yani tam da :numref:`subsec_1x1` içinde tanıtılan $1 \times 1$ evrişimleri üst üste dizebiliriz.

<!--en:4831b688-->
### NiN Blokları

<!--en:195f8123-->
Bir $1 \times 1$ evrişim her pikselde bağımsız olarak aynı tam bağlı katmanı uyguladığından uzamsal bir evrişimi iki $1 \times 1$ evrişimle (her biri ReLU ile eşleştirilmiş) izlemek her uzamsal konuma tek gizli katmanlı minyatür bir MLP yerleştirir; *ağ içinde ağ* adı buradan gelir. :numref:`fig_nin`, VGG'nin yoğun başlığı ile NiN'in sonunu karşılaştırır.

<!--en:4eb38e1a-->
![Her ikisi de on sınıf için VGG'nin başlığı ve NiN'in sonu (sağ); girdi alttadır. VGG son öznitelik haritasını tam bağlı katmanlara düzleştirir. Seyreltmeden sonra NiN'in bir $3 \times 3$ evrişim ile sonuncusundan sonra ReLU bulunmayan iki $1 \times 1$ evrişimden oluşan son bloğu sınıf başına bir kanal üretir ve küresel ortalama ortaklama her kanalı tek bir puana dönüştürür.](../img/arch-nin.svg)

<!--en:7d7f64a2-->
### Küresel Ortalama Ortaklama

<!--en:84f24cf0-->
Omurgası için NiN, AlexNet'in erken çekirdek boyutlarını ve kanal sayılarını yansıtır: 96, 256 ve 384 genişliklerinde $11 \times 11$, $5 \times 5$ ve $3 \times 3$ evrişimlerle başlayan ve her birini adım aralığı 2 olan $3 \times 3$ maksimum ortaklamanın izlediği bloklar. Ancak ağın tepesinde NiN, AlexNet ve VGG'den kesin biçimde ayrılır. Seyreltmeden sonra 384 kanallı dördüncü bir NiN bloğu, çıktı kanalı sayısı sınıf sayısına (Fashion-MNIST için 10) eşit olan bir $1 \times 1$ evrişimle sonlanır ve *küresel ortalama ortaklama*, on sınıf logitini doğrudan üretmek için bu on öznitelik haritasının her birinin tüm uzamsal koordinatlar üzerinden ortalamasını alır. Ortaklama başlığında sıfır parametre bulunduğundan son bloğun kendisi gerçek sınıfa karşılık gelen kanalda yüksek ortalama uzamsal yanıtlar üretmeyi öğrenmek zorundadır.

<!--en:4b90a4d9-->
Burada önemli bir gerçekleştirim ayrıntısı öne çıkar: `nin_block` fonksiyonuna `num_classes` aktarıldığında çıktıları ham sınıf logitleri olduğu için bu son $1 \times 1$ evrişim ReLU aktivasyonunu atlar. Logitlerin üzerine bir ReLU koymak bir sınıfı kalıcı olarak öldürme tehlikesi doğurur: bir sınıf kanalının her uzamsal konumu veri kümesi genelinde bir kez negatif olursa logiti ve gradyanı özdeş olarak sıfırlanır ve SGD'nin onu bir daha canlandırmasını engeller.

<!--en:9700d406-->
Küresel ortalama ortaklama, parametre tasarrufunun yanı sıra ikinci bir kavramsal üstünlük getirir. Evrişimler ötelemeye eşdeğişimli olduğundan ve tüm uzamsal koordinatlar üzerinden ortalama almak permütasyonlara karşı değişmez olduğundan elde edilen sınıf puanları (kenar ve adım aralığı etkileri dışında) bir nesnenin görüntüde *nerede* göründüğüne bağlı olmaz. Buna karşılık düzleştirilmiş yoğun bir başlık her uzamsal hücreye ayrı ağırlıklar atar ve her nesneyi her konumda yeniden öğrenmek zorunda kalır.

<!--en:c178d69b-->
Tek bir $224 \times 224$ girdi üzerinde tensör şekillerini izleyelim.

<!--en:f99ca3ba-->
Tıpkı AlexNet'te olduğu gibi uzamsal boyutlar 224'ten 54, 26, 12 ve 5'e iner; ardından son NiN bloğu, küresel ortalama ortaklamanın on logite daralttığı on adet $5 \times 5$ puan haritası üretir. Yoğun başlığı ortadan kaldırmak parametre sayısını yalnızca 3.4 milyona (AlexNet'in ayak izinin yalnızca %7'si) indirirken eklenen $1 \times 1$ evrişimler hesaplamayı evrişimli ana yapıya kaydırdığı için toplam aritmetik görüntü başına 798 milyon çarpma-toplama ile karşılaştırılabilir düzeyde kalır (AlexNet için 938 milyon).

<!--en:513da5f5-->
### NiN Eğitimi

<!--en:def88d1b-->
0.1 değerindeki çalıştırmalar zaman zaman ıraksadığından 0.03 tepe öğrenme oranı kullanarak NiN'i VGG ile aynı optimize edici çizelgesiyle eğitiyoruz.

<!--en:385f30aa-->
10 dönemden sonra NiN yaklaşık %89 doğrulama doğruluğuna ulaşır; bu değer AlexNet'in yaklaşık iki puan ve çeyrek genişlikli VGG modelimizin dört puan altındadır. Eğitim kaybı 0.30 yakınında tamamlanır (AlexNet için ~0.22 ile karşılaştırıldığında) ve doğrulama kaybı bunu yakından izler; bu da 10 dönemde NiN'in aşırı öğrenme olmadan hafifçe eksik öğrendiğini gösterir. Tek başına bir mimari olarak NiN, aritmetik maliyetine kıyasla mütevazıdır; kalıcı etkisi yaygınlaştırdığı yeniden kullanılabilir iki ilkelden gelir: $1 \times 1$ kanal karıştırma evrişimleri ve küresel ortalama ortaklama başlıkları.

<!--en:e79ddcb0-->
### VGG İçin Ortaklamalı Başlık

<!--en:09a0e42f-->
NiN hem evrişimli ana yapıyı hem de sınıflandırıcı başlığını aynı anda değiştirdiği için tek başına puanı yoğun başlığın gerçekte ne kadar katkı sağladığını bize söylemez. Başlığı temiz biçimde yalıtmak için bire bir aynı çeyrek genişlikli VGG ana yapısını koruyor ve yalnızca `VGG.head` metodunu geçersiz kılıyoruz. `PooledVGG` içinde küresel ortalama ortaklama son bloğun 128 çıktı kanalını özetler ve tek bir doğrusal katman bu 128 özniteliği doğrudan on sınıfa eşler; böylece ağın 43.1 milyon parametresinin 42.5 milyonunu (ve aynı sayıda çarpma-toplamayı) kesip atar.

<!--en:52776463-->
`PooledVGG` de `NiN` gibi 0.1 değerinde ıraksayabildiği veya çökebildiği için hem `VGG` hem de `PooledVGG` modellerini eşleştirilmiş `lr=0.03` tepe öğrenme oranında eğitiyor ve son doğrulama doğruluklarını `heads` içinde saklıyoruz.

<!--en:54984f27-->
`PooledVGG`, daha yüksek bir eğitim kaybıyla (~0.20 karşısında ~0.25) yoğun başlıklı `VGG` modelinin (aynı 0.03 tepe değerinde %91–92) kabaca iki yüzde puanı gerisinde, %89–90 doğrulama doğruluğunda tamamlar. Dolayısıyla Fashion-MNIST üzerinde 10 dönem boyunca eğitilen bu dar evrişimli ana yapı için yoğun başlığın ek kapasitesi model parametrelerinin %99'u pahasına kabaca iki doğruluk puanı değerindedir.

<!--en:ad6b848c-->
## GoogLeNet: Çok Dallı Bloklar

<!--en:91b674ce-->
Şimdiye kadarki her mimari tasarımcıyı her katmanda tek bir çekirdek boyutu seçmeye zorladı: $1 \times 1$ kanalları yerel olarak karıştırır, $3 \times 3$ ince dokuları yakalar ve $5 \times 5$ daha geniş komşulukları kapsar; oysa gerçek fotoğraflardaki nesneler her ölçekte görünür. GoogLeNet bu seçimi tamamen aşar: *Inception bloğu* aynı girdiyi paralel olarak birden çok çekirdek boyutu üzerinden işler ve çıktılarını kanal ekseni boyunca birleştirir. Birden çok filtre boyutunu aynı anda çalıştırmak doğrudan uygulandığında hem parametreleri hem de hesaplamayı patlatacağından GoogLeNet, her pahalı uzamsal filtrenin önünde boyut azaltma darboğazı olarak NiN'in $1 \times 1$ evrişimini ödünç alır.

<!--en:c0b25dcc-->
### Inception Bloğu

<!--en:de521f68-->
:numref:`fig_inception` üzerinde gösterildiği gibi her Inception bloğu girdisini dört paralel dala böler: (1) bir $1 \times 1$ evrişim; (2) bir $1 \times 1$ kanal azaltma ve ardından bir $3 \times 3$ evrişim; (3) bir $1 \times 1$ kanal azaltma ve ardından bir $5 \times 5$ evrişim; (4) adım aralığı 1 olan bir $3 \times 3$ maksimum ortaklama katmanı ve ardından bir $1 \times 1$ evrişim. Dört çıktının kanal boyutu boyunca temiz biçimde birleştirilebilmesi için her dal uzamsal yüksekliği ve genişliği koruyacak şekilde girdisini dolgular. Dal başına kanal sayıları kapasiteyi uzamsal ölçekler arasında paylaştıran ayar düğmeleri işlevi görür. (Bloğun adı *Inception* filmine ve derin öğrenmedeki "daha derine inmeliyiz" esprisine gönderme yapar.)

<!--en:fd7b1972-->
![Inception bloğu; girdi alttadır. Dört paralel dal aynı girdiyi farklı çekirdek boyutlarıyla okur; $1 \times 1$ evrişimler $3 \times 3$ ve $5 \times 5$ evrişimlerden önce kanal sayısını azaltır; dal çıktıları kanal boyutu boyunca birleştirilir. Şekiller, $224 \times 224$ boyutlu bir girdi üzerinde GoogLeNet'in ilk Inception bloğuna aittir.](../img/arch-inception-block.svg)

<!--en:9c4879f5-->
GoogLeNet'in ilk Inception bloğu, $1 \times 1$ kanal azaltmanın sağladığı tasarrufu çarpıcı biçimde gösterir. $224 \times 224$ boyutlu bir girdi üzerinde $28 \times 28$ çözünürlükte 192 kanal alır (:numref:`fig_inception`). $c_1 = 64$, $c_2 = (96, 128)$, $c_3 = (16, 32)$ ve $c_4 = 32$ dal genişlikleriyle aynı $28 \times 28$ çözünürlükte $64 + 128 + 32 + 32 = 256$ kanal üretir. 192 kanaldan 32 kanala doğrudan bir $5 \times 5$ evrişim uygulamak $25 \cdot 192 \cdot 32 = 153{,}600$ ağırlık gerektirirdi. Önce 192 kanalı 16'ya izdüşürmek ise $1 \times 1$ azaltma için yalnızca $192 \cdot 16 = 3{,}072$ ağırlığa artı $5 \times 5$ filtre için $25 \cdot 16 \cdot 32 = 12{,}800$ ağırlığa, yani toplamda 15 872 ağırlığa mal olur; bu da hem parametrelerde hem de çarpma-toplamalarda neredeyse on kat azalmadır. Pahalı bir uzamsal evrişimin önüne dar bir $1 \times 1$ izdüşüm yerleştirmeye *darboğaz* denir ve bu yapı :numref:`subsec_resnext` ile :numref:`sec_efficient_cnns` içinde yeniden karşımıza çıkan, derin görsel algıda en yaygın benimsenen ilkellerden biri haline gelmiştir.

<!--en:95ddcd32-->
### Gövde, Ana Yapı ve Başlık

<!--en:8fbced55-->
Makro düzeyde GoogLeNet, neredeyse tüm modern görsel omurgaların paylaştığı üç parçalı *gövde–ana yapı–başlık* taslağını kurdu. *Gövde*, standart evrişimler ve ortaklama katmanlarından oluşan kısa bir dizi aracılığıyla (burada üç evrişim ve iki maksimum ortaklama) ham pikselleri alır ve 192 kanala genişlerken uzamsal çözünürlüğü hızla sekiz kat düşürür. *Ana yapı*, adım aralığı 2 olan maksimum ortaklamayla ayrılmış iki, beş ve iki blokluk üç aşama halinde düzenlenmiş dokuz Inception bloğunu zincirler. Son olarak *başlık*, NiN'in derli toplu tasarımını benimser: küresel ortalama ortaklama ve ardından tek bir doğrusal sınıflandırıcı katman.

<!--en:e6d43d32-->
Dokuz Inception bloğunun dal başına genişlikleri özgün makalede basit bir formülden türetilmek yerine elle ayarlanmıştı. Tıpkı VGG'de olduğu gibi tüm çizelgeyi yapılandırılmış veri olarak, yani her biri Inception bloğu başına bir yapılandırma demeti tutan bir aşamalar demeti halinde kodluyoruz:

<!--en:5edb9d08-->
`arch` yapısını `GoogLeNet` sınıfına aktarmak gövdeyi, maksimum ortaklamayla ayrılmış üç Inception aşamasını ve küresel ortaklama başlığını bir araya getirir.

<!--en:3e671361-->
Üçü gövdenin içinde (baştaki $7 \times 7$ evrişim artı iki maksimum ortaklama) ve ikisi Inception aşamaları arasında olmak üzere toplam beş adet adım aralığı 2 olan alt örnekleme işlemiyle GoogLeNet uzamsal çözünürlüğü 32 kat küçültür. Fashion-MNIST eğitimini çevik tutmak için girdileri $96 \times 96$ boyutuna yeniden boyutlandırıyoruz; böylece kanal derinliği gövdeden sonra 192'den 480, 832 ve 1024'e tırmanırken üç Inception aşaması $12 \times 12$, $6 \times 6$ ve $3 \times 3$ çözünürlüklerinde çalışır.

<!--en:a9a0d159-->
GoogLeNet en uzun yolu boyunca 22 parametreli katman (üçü gövdede, dokuz blok boyunca her Inception bloğunda ikişer katman ve doğrusal başlık) kapsayarak bu bölümdeki açık ara en derin mimaridir. 0.1 değerindeki bazı çalıştırmalar şans düzeyinde takıldığı için NiN'de olduğu gibi onu da 0.03 tepe öğrenme oranında eğitiyoruz. Aşağıdaki karşılaştırma için tek bir deneysel ayrıntıyı aklınızda tutun: $224 \times 224$ yerine $96 \times 96$ girdiler üzerinde eğitim yaptığımız için GoogLeNet'in 6.0 milyon parametresi görüntü başına yalnızca 276 milyon çarpma-toplama gerektirir.

<!--en:86c504cb-->
10 dönemden sonra GoogLeNet biraz daha düşük bir eğitim kaybı (0.20'nin hemen altında) ve eşleşen bir doğrulama kaybıyla (~0.25) aynı tepe öğrenme oranında AlexNet'i yakalayarak %91 yakınında doğrulama doğruluğuyla tamamlar.

<!--en:8c8caa4a-->
## Ağların Karşılaştırılması

<!--en:76ffc31a-->
Kosinüs çizelgesi öğrenme oranını pürüzsüzce sıfıra düşürdüğü için son dönem doğrulama doğruluğu dört modelin tümünde kararlıdır ve onları doğrudan karşılaştırmamıza olanak tanır:

<!--en:ec6e9425-->
:numref:`tab_blocks_scoreboard`; LeNet, AlexNet ve bu kısımdaki dört mimarinin tümünü bir araya getirerek girdi çözünürlüğünü, parametre sayısını, görüntü başına çarpma-toplamayı, tepe öğrenme oranını ve Fashion-MNIST doğrulama doğruluğunu listeler.

<!--en:2bf8fec3-->
:Bu kısımdaki, :numref:`sec_lenet` içindeki ve :numref:`sec_alexnet` içindeki ağların parametreleri, çarpma-toplamaları ve Fashion-MNIST doğrulama doğruluğu. Çarpma-toplamalar eğitim girdi boyutunda görüntü başınadır. Doğruluklar verilen tepe öğrenme oranında 10 dönem sonrasında yinelenen çalıştırmalar üzerindeki aralıklar olarak verilmiştir; tek bir değer çalıştırmaların yarım puan içinde uyuştuğu anlamına gelir. LeNet sonuçları sabit öğrenme oranında 30 dönem sonrasına aittir.

<!--en:802f11e3-->
| Ağ | Girdi | Parametre | Çarpma-toplama | Tepe oranı | Doğrulama doğruluğu |

<!--en:66e6fc81-->
| LeNet | $28 \times 28$ | 0.06Mn | 0.4Mn | 2.0 | %88–90 (30 dönem) |

<!--en:4595ffc4-->
| AlexNet | $224 \times 224$ | 46.8Mn | 938Mn | 0.03 | %91 |

<!--en:59c5d0fe-->
| VGG, çeyrek genişlik | $224 \times 224$ | 43.1Mn | 512Mn | 0.1 | %93 |

<!--en:8209b159-->
| VGG, çeyrek genişlik | $224 \times 224$ | 43.1Mn | 512Mn | 0.03 | %91–92 |

<!--en:fe2927cf-->
| VGG, çeyrek genişlik, ortaklamalı başlık | $224 \times 224$ | 0.6Mn | 470Mn | 0.03 | %89–90 |

<!--en:addf48a5-->
| NiN | $224 \times 224$ | 3.4Mn | 798Mn | 0.03 | %89 |

<!--en:8b2c2564-->
| GoogLeNet | $96 \times 96$ | 6.0Mn | 276Mn | 0.03 | %91 |

<!--en:21d8f540-->
:numref:`tab_blocks_scoreboard` üzerinden üç ders öne çıkar:

<!--en:4ea9280a-->
1. **Ham aritmetik doğruluğu belirlemez:** Çeyrek genişlikli VGG, AlexNet'in çarpma-toplamalarının yarısıyla en yüksek doğruluğa ulaşırken NiN neredeyse AlexNet kadar hesaplama harcamasına karşın iki puan daha düşük tamamlar.

<!--en:0cf9f67e-->
2. **Darboğazlar ve gövdede alt örnekleme, parametre ve piksel bütçelerini keskin biçimde düşürür:** GoogLeNet, $8\times$ daha az parametreyle (46.8Mn karşısında 6.0Mn) ve $96 \times 96$ girdilerle (276Mn çarpma-toplama; ancak $224 \times 224$ boyutunda GoogLeNet ~1.5Mr çarpma-toplama gerçekleştirir) AlexNet'in %91 doğruluğunu yakalar.

<!--en:24622eca-->
3. **Küresel ortalama ortaklama, dar ana yapılarda küçük bir doğruluk payını devasa parametre tasarrufuyla takas eder:** `VGG` modelinin yoğun başlığını küresel ortalama ortaklamayla değiştirmek (`PooledVGG`), Fashion-MNIST üzerinde ~2 yüzde puanı maliyetle parametrelerinin %99'unu (43.1Mn $\to$ 0.6Mn) kaldırırken ImageNet üzerinde GoogLeNet'in ortaklamalı başlıklı daha derin ana yapısı 144Mn parametreli VGG modellerini açık farkla geride bırakmıştır.

<!--en:af1f2655-->
Dört ağın tümünde ortak bir tavan da görülür: hiçbiri ara aktivasyonları normalleştirmez, hiçbiri yardımcı başlıklar veya aşamalı ön eğitim olmadan ~22 katmanı aşmaz ve tepe öğrenme oranı 0.03'ten 0.1'e çıktığında NiN, `PooledVGG` ve GoogLeNet modellerinin tümü kararsız hale gelir. :numref:`sec_batch_norm` içinde bu ölçek kırılganlığını doğrudan gideriyoruz.

<!--en:30ac03ff-->
## Özet

<!--en:87cbece4-->
AlexNet'ten sonra derin görsel algı, tekil katmanları elle tasarlamaktan modüler blokları birleştirmeye geçti. VGG, dolgulu $3 \times 3$ evrişimler ve ortaklamadan oluşan yinelenebilir blok dizilerini tanıtarak üst üste dizilmiş küçük çekirdeklerin daha az ağırlık ve daha fazla doğrusal olmamayla geniş alıcı alanları yakaladığını gösterirken ağ topolojisini veriye dönüştürdü. NiN, $1 \times 1$ piksel bazlı kanal karıştırmayı tanıttı ve (AlexNet ile VGG'deki ağırlıkların %90'ından fazlasını tutan) devasa yoğun sınıflandırıcı başlıklarını parametresiz küresel ortalama ortaklamayla değiştirdi. GoogLeNet, temiz bir gövde–ana yapı–başlık düzeni içinde çok ölçekli paralel dalları $1 \times 1$ darboğazlarla birleştirdi. Ortak bir kosinüs ısınma çizelgesi altında Fashion-MNIST üzerinde çeyrek genişlikli VGG doğrulukta başı çeker, GoogLeNet parametrelerinin sekizde biriyle AlexNet'i yakalar ve VGG'nin yoğun başlığını küresel ortalama ortaklamayla değiştirmek kabaca iki yüzde puanı maliyetle parametrelerinin %99'undan tasarruf sağlar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:e377c9ef-->
1. **Yapılandırmasından VGG-16.** VGG-16, $224 \times 224$ RGB görüntüler üzerinde `arch=((2, 64), (2, 128), (3, 256), (3, 512), (3, 512))` ile beş blokta 13 evrişim katmanını ve 4096, 4096 ile 1000 birimli üç tam bağlı katmanı üst üste dizer.
    1. Evrişimli ana yapı ve tam bağlı başlık için ayrı ayrı olmak üzere parametrelerini ve çarpma-toplamalarını elle sayın ve toplamınızı :citet:`Simonyan.Zisserman.2014` tarafından bildirilen 138 milyon parametreye karşı doğrulayın.
    1. Tek başına hangi katman en çok parametreyi barındırır? Hangi katmanlar en çok çarpma-toplamayı gerçekleştirir ve neden birkaç evrişim katmanı berabere kalır?

<!--en:3e0b32bf-->
1. [code] **Doğal çözünürlük.** Fashion-MNIST görüntüleri $28 \times 28$ boyutundadır; bu nedenle $224 \times 224$ boyutuna üst örneklemek bilgi eklemeden hesaplama harcar.
    1. Çeyrek genişlikli `VGG` modelini (`arch=((1, 16), (1, 32), (2, 64), (2, 128), (2, 128))`, `lr=0.1`) $56 \times 56$ ve $84 \times 84$ boyutlarına yeniden boyutlandırılmış görüntüler üzerinde eğitin. Her çözünürlükte yoğun başlığa giren öznitelik haritasının uzamsal boyutunu belirtin ve doğrulama doğruluğu ile dönem süresini $224 \times 224$ çalıştırmasıyla karşılaştırın.
    1. Adım aralığı 2 olan her adım çözünürlüğü (yukarı yuvarlayarak) yarıya indirecek şekilde dolgulama yaptığından `GoogLeNet` yazıldığı haliyle $28 \times 28$ boyutlu bir girdiyi kabul eder. $28 \times 28$ boyutlu bir girdi üzerinde üç Inception aşamasının her birinin hangi uzamsal çözünürlükte çalıştığını hesaplayın. Son aşamada $3 \times 3$ ve $5 \times 5$ dalları ne hesaplar?

<!--en:f0cb83fb-->
1. **Tasarrufların kaynağı.** ● Bu bölümdeki katman sayılarını ve :numref:`tab_alexnet_cost` verilerini kullanarak:
    1. 10 sınıflı tek kanallı bir $224 \times 224$ görüntü üzerinde VGG-11, `NiN` ve `GoogLeNet` için parametreleri ve çarpma-toplamaları evrişim katmanları ile sınıflandırma başlığı arasında ayırın.
    1. VGG-11'e kıyasla `NiN` ana yapısında mı yoksa başlığında mı daha çok parametre tasarrufu sağlar? Peki ya `GoogLeNet`? Aynı soruları çarpma-toplamalar için de yanıtlayın ve her tasarruftan sorumlu tasarım seçimini adlandırın.

<!--en:ab640df9-->
1. [code] **Tek dallı Inception ablasyonu.** ● Inception blokları $1 \times 1$ azaltmasıyla birlikte yalnızca $3 \times 3$ dalını koruyan bir `GoogLeNet` çeşitlemesi kurun: $3 \times 3$ evrişimin tam dört dallı blokla aynı sayıda kanal üretmesini sağlayın ve her bloğun parametre sayısı özgün bloğun %10'u dahilinde kalacak şekilde $1 \times 1$ azaltma genişliğini seçin. Her iki ağı da $96 \times 96$ Fashion-MNIST üzerinde eğitin ve doğrulama doğruluğunu karşılaştırın. Sonuç bir blok içinde çekirdek boyutlarını karıştırmak hakkında ne söylüyor?

<!--en:432ec46c-->
[Tartışmalar](https://d2l.discourse.group/t/77)

<!--en:0d4deb7f-->
[Tartışmalar](https://d2l.discourse.group/t/78)

<!--en:f7aec69c-->
[Tartışmalar](https://d2l.discourse.group/t/277)

<!--en:fbf2271e-->
[Tartışmalar](https://d2l.discourse.group/t/18002)

<!--en:a4f10707-->
Bloklar, Darboğazlar ve Dallar: VGG, NiN, GoogLeNet<br>**yinelenebilir $3\times 3$ bloklar · $1\times 1$ kanal karıştırma · küresel ortalama ortaklama · çok dallı Inception**

<!--en:bd6fc5c8-->
::: {.slide title="AlexNet'in Katman Katman Tasarımındaki İki Yapısal Kusur"}

<!--en:b8c6532e-->
[Motivasyon ve Tasarım Darboğazları]{.kicker}

<!--en:5399ca25-->
- **Tekil katman listeleri:** $11 \times 11$, $5 \times 5$ ve $3 \times 3$ çekirdekleri katman katman seçmek 20+ katmanlı ağlar için hiçbir sistematik şablon sunmaz.

<!--en:1829027e-->
- **43Mn parametreli yoğun başlık:** MAC'ların yalnızca %5'i karşılığında AlexNet ağırlıklarının %92'sini barındırır.

<!--en:0d7a223e-->
- **Üç çözüm:** **VGG** ($3 \times 3$ bloklar), **NiN** ($1 \times 1$ evrişimler + küresel ortalama ortaklama) ve **GoogLeNet** (gövde–ana yapı–başlık düzeninde çok dallı $1 \times 1$ darboğazlar).

<!--en:58f86fd8-->
::: {.slide title="Neden Büyük Çekirdekler Yerine Dar 3×3 Evrişimler Üst Üste Dizilir?"}

<!--en:2a75b96a-->
[VGG: FLOP Başına Alıcı Alan]{.kicker}

<!--en:19b10211-->
- **Eşleşen alıcı alan:** İki $3 \times 3$ katman $5 \times 5$ alanı kapsar; üç $3 \times 3$ katman $7 \times 7$ alanı kapsar ($r = 2k+1$).

<!--en:5394399f-->
- **Daha az ağırlık ve MAC:** İki $3 \times 3$ katman $25c^2$ yerine $18c^2$ (**%28 daha az**); üç $3 \times 3$ katman $49c^2$ yerine $27c^2$ (**%45 daha az**) kullanır.

<!--en:0eb07bd0-->
- **Daha zengin doğrusal olmama:** 1 yerine $k$ ReLU aktivasyonu ekler.

<!--en:229acbd5-->
::: {.slide title="Yeniden Kullanılabilir VGG Bloğu Gerçekleştirimi" except="tensorflow"}

<!--en:d80dad6b-->
[VGG: Modüler Blok Kodu]{.kicker}

<!--en:9808143d-->
Bir VGG bloğu `num_convs` adet dolgulu $3\times 3$ evrişimi ($p=1$, yüksekliği ve genişliği koruyarak) yineler ve ardından uzamsal boyutları yarıya indiren adım aralığı 2 olan $2\times 2$ maksimum ortaklama uygular:

<!--en:59b4c445-->
::: {.slide title="Yeniden Kullanılabilir VGG Bloğu Gerçekleştirimi" only="tensorflow"}

<!--en:d80dad6b-2-->
[VGG: Modüler Blok Kodu]{.kicker}

<!--en:1a7057c8-->
Bir VGG bloğu `num_convs` adet dolgulu $3\times 3$ evrişimi (`padding='same'`, yüksekliği ve genişliği koruyarak) yineler ve ardından uzamsal boyutları yarıya indiren adım aralığı 2 olan $2\times 2$ maksimum ortaklama uygular:

<!--en:d51ddf7d-->
::: {.slide title="Veri Olarak Ağ Topolojisi: VGG Ailesi"}

<!--en:020c4f87-->
[VGG: Parametreli Mimari]{.kicker}

<!--en:cbea8bf4-->
Her VGG bloğu bir `(num_convs, out_channels)` demetiyle tanımlandığı için tüm bir mimari ailesi tek bir sınıfa bir `arch` listesi aktarılarak belirtilir:

<!--en:3169cc16-->
- **VGG-11 belirtimi:** `arch = ((1, 64), (1, 128), (2, 256), (2, 512), (2, 512))` (8 evrişim + 3 yoğun katman = 11 katman).

<!--en:970c1bb9-->
- **Çözünürlük ve genişlik değişmezi:** Adım aralığı 2 olan beş ortaklama boyutu $224$ $\to$ $112$ $\to$ $56$ $\to$ $28$ $\to$ $14$ $\to$ $7$ şeklinde yarıya indirirken kanallar $64$ $\to$ $128$ $\to$ $256$ $\to$ $512$ şeklinde iki katına çıkar ve katman başına $h w c^2$ hesaplama yükünü aşamalar boyunca kabaca sabit tutar.

<!--en:202e9168-->
- **VGG-16 ve VGG-19:** Sınıf kodunu değiştirmeden `arch` ayarını `(2, 2, 3, 3, 3)` veya `(2, 2, 4, 4, 4)` bloklarına çevirmek yeterlidir.

<!--en:8441c2d9-->
::: {.slide title="VGG-11 Şekilleri ve 103Mn Parametreli Yoğun Darboğaz" layout="tall-output"}

<!--en:93979781-->
[VGG: Kaynak Dökümü]{.kicker}

<!--en:d2880844-->
VGG-11'i $224\times 224$ boyutlu bir girdi üzerinde incelemek, evrişimli ana yapıyı modülerleştirmenin sınıflandırıcı başlığını AlexNet'inkinden bile daha şişkin bıraktığını gösterir:

<!--en:b49e37da-->
- **Evrişimli ana yapı:** 8 katman $9.2\text{M}$ parametre (%7) barındırır ve $7.43\text{G}$ çarpma-toplama yürütür (hesaplamanın %98'i; AlexNet'in $8\times$ katı).

<!--en:73437086-->
- **Düzleştirilmiş yoğun başlık:** Son $512 \times 7 \times 7$ harita $25{,}088$ özniteliğe düzleştirilir; bu da ilk yoğun matrisi $25{,}088 \times 4096 = 102.8\text{M}$ ağırlığa çıkarır (üç yoğun katmanın tümünde $119.6\text{M}$, yani **VGG-11'in 128.8Mn parametresinin %93'ü**).

<!--en:87522563-->
::: {.slide title="Fashion-MNIST Üzerinde Çeyrek Genişlikli VGG-11 Eğitimi"}

<!--en:2483d5f2-->
[VGG: Deneysel Kanıt]{.kicker}

<!--en:47015710-->
Kanal genişliklerini dörtte birine indirerek `(16, 32, 64, 128, 128)` yapmak hesaplamayı $512\text{M}$ çarpma-toplamaya (AlexNet'in yarısına) düşürür ve $\eta_0 = 0.1$ tepe öğrenme oranında temiz biçimde eğitilir:

<!--en:3ef4e79c-->
- **Doğruluk ve hesaplama:** Çeyrek genişlikli VGG, 10 dönemde **$\approx 93\%$** doğrulama doğruluğuna ulaşır: yarı aritmetikle AlexNet'in 2 puan önündedir (AlexNet'in $\eta_0 = 0.03$ oranında ise $91\text{--}92\%$).

<!--en:ff585b8a-->
- **Başlık sorunu sürer:** Ana yapıyı küçültmek evrişim ağırlıklarını $0.6\text{M}$ düzeyine indirir; ancak yoğun başlık ($6272$ $\to$ $4096$ $\to$ $4096$ $\to$ $10$) hâlâ **$43.1\text{M}$ parametrenin $42.5\text{M}$ kadarını (%99)** barındırır.

<!--en:ff1f6ff2-->
::: {.slide title="NiN: 1×1 Evrişimlerle Piksel Bazlı Kanal Karıştırma"}

<!--en:5f7fef73-->
[Ağ İçinde Ağ (NiN)]{.kicker}

<!--en:c9b91b19-->
- **Paylaşılan piksel bazlı MLP:** Her $(x, y)$ konumunda kanallar boyunca her $k \times k$ uzamsal evrişimi iki adet $1 \times 1$ evrişim + ReLU ile izler.

<!--en:a1d6cc2e-->
::: {.slide title="Küresel Ortalama Ortaklama 43Mn Parametreli Başlığı Ortadan Kaldırır"}

<!--en:cdcf1228-->
[NiN: Parametresiz Sınıflandırma Başlığı]{.kicker}

<!--en:dd7c2fa2-->
Öznitelik haritalarını devasa yoğun katmanlara düzleştirmek yerine NiN, son bloğu doğrudan $K$ sınıf kanalına izdüşürür ve her kanalın uzamsal olarak ortalamasını alır:

<!--en:a30a4c7e-->
- **Sıfır parametreli uzamsal toplama:** Son NiN bloğu sınıf başına ($K=10$) bir $h \times w$ öznitelik haritası üretir ve *küresel ortalama ortaklama*, $10$ sınıf logitini elde etmek için her $5\times 5$ haritanın ortalamasını hesaplar:
  $$z_k = \frac{1}{h w} \sum_{x=1}^h \sum_{y=1}^w X_{k, x, y}$$

<!--en:c3881a33-->
- **Yerleşik öteleme değişmezliği:** Tüm $(x,y)$ koordinatları üzerinden ortalama almak sınıf puanlarını nesnenin nerede göründüğüne karşı değişmez kılar.

<!--en:a9d7a3bf-->
- **14× parametre azalması:** Toplam parametre sayısı AlexNet'in $46.8\text{M}$ değerinden **$3.4\text{M}$** düzeyine düşer ($798\text{M}$ MAC).

<!--en:05cae7ad-->
::: {.slide title="Kritik Tuzak: Son Logit Haritalarına Asla ReLU Koymayın"}

<!--en:ae734a52-->
[NiN: Eğitim ve Gerçekleştirim Tuzağı]{.kicker}

<!--en:862014d0-->
Son `nin_block` çağrısına `num_classes` aktarıldığında eğitilebilirlik için son $1\times 1$ evrişimden sonra ReLU'yu atlamak zorunludur:

<!--en:e84c07b7-->
- **Ölü sınıf hata kipi:** Son $1\times 1$ katmanını bir ReLU izleseydi $5\times 5$ uzamsal elemanlarının tümü negatif olan herhangi bir sınıf kanalı her yerde $0$ değerine kırpılır, özdeş olarak $z_k = 0$ logiti ve $\partial L / \partial W = 0$ gradyanı üreterek o sınıfı kalıcı biçimde öldürürdü.

<!--en:bd649a11-->
- **Fashion-MNIST üzerinde NiN eğitimi:** $\eta_0 = 0.03$ tepe öğrenme oranında NiN, $\approx 89\%$ doğrulama doğruluğuna ulaşır (eğitim kaybı $\approx 0.30$; 10 dönemde aşırı öğrenme olmaksızın hafif eksik öğrenme).

<!--en:d93000b9-->
::: {.slide title="Kontrollü Ablasyon: VGG Üzerinde Küresel Ortalama Ortaklama"}

<!--en:b89d56ef-->
[Başlık Ablasyonu: VGG ve PooledVGG]{.kicker}

<!--en:4895dc28-->
::: {.slide title="Kontrollü Ablasyon: VGG Üzerinde Küresel Ortalama Ortaklama (Devamı)"}

<!--en:b89d56ef-2-->
[Başlık Ablasyonu: VGG ve PooledVGG]{.kicker}

<!--en:69982f19-->
Yoğun başlıklı `VGG` modelinin 0.03 tepe oranında eğitilmesi:

<!--en:c079cd65-->
::: {.slide title="Kontrollü Ablasyon: VGG Üzerinde Küresel Ortalama Ortaklama (Sonuç)"}

<!--en:b89d56ef-3-->
[Başlık Ablasyonu: VGG ve PooledVGG]{.kicker}

<!--en:1953351b-->
`PooledVGG` modelinin aynı oranda eğitilmesi ve ardından her iki son doğrulama doğruluğu:

<!--en:8193bca6-->
::: {.slide title="GoogLeNet: Çok Ölçekli Paralel Dallar ve Darboğazlar"}

<!--en:59573d68-->
[GoogLeNet ve Inception Bloğu]{.kicker}

<!--en:ef3a7052-->
Doğal görüntülerdeki nesneler çok farklı uzamsal ölçeklerde görünür. Katman başına tek bir çekirdek boyutuna bağlı kalmak yerine GoogLeNet'in *Inception bloğu* dört paralel dal çalıştırır ve çıktılarını kanal ekseni boyunca birleştirir:

<!--en:9026cd16-->
- **Dört paralel uzamsal ölçek:**
  1. $1\times 1$ evrişim ($c_1$ kanal): piksel bazlı kanal öznitelikleri.
  2. $1\times 1$ azaltma $\to$ $3\times 3$ evrişim ($c_{2,1} \to c_{2,2}$ kanal).
  3. $1\times 1$ azaltma $\to$ $5\times 5$ evrişim ($c_{3,1} \to c_{3,2}$ kanal).
  4. Adım aralığı 1 olan $3\times 3$ maksimum ortaklama $\to$ $1\times 1$ evrişim ($c_4$ kanal).

<!--en:87beead4-->
- **1×1 boyut azaltma darboğazları:** Pahalı $3\times 3$ ve $5\times 5$ filtrelerden önce $c_{\textrm{i}}$ girdi kanallarını dar bir ara alt uzaya sıkıştırır.

<!--en:beedde80-->
::: {.slide title="Dört Dallı Inception Bloğunun Gerçekleştirimi"}

<!--en:e93e07a5-->
[GoogLeNet: Blok Kodu]{.kicker}

<!--en:39cf5573-->
Boyut koruyan dolgulama, kanal birleştirmesi için dört dal çıktısının tümünü aynı boyutta tutar:

<!--en:2e7f69b8-->
::: {.slide title="1×1 Darboğazlar Uzamsal Filtre Maliyetini Neden On Kat Düşürür?"}

<!--en:28a40e4d-->
[GoogLeNet: Darboğaz Aritmetiği]{.kicker}

<!--en:68a442e2-->
- **Doğrudan $5 \times 5$ dal ($192 \to 32$):** $25 \cdot 192 \cdot 32 = 153{,}600$ ağırlığa mal olur ($28 \times 28$ çözünürlükte $120.4\textrm{M}$ MAC).

<!--en:5c6a6e7e-->
- **$1 \times 1$ darboğazla ($192 \to 16 \to 32$):** $3{,}072 + 12{,}800 = 15{,}872$ ağırlığa ($12.4\textrm{M}$ MAC) mal olur; hem parametrelerde hem de hesaplamada **$9.7\times$ azalma** sağlar.

<!--en:174728c3-->
::: {.slide title="Gövde–Ana Yapı–Başlık Makro Taslağı"}

<!--en:d2d1987e-->
[GoogLeNet: Makro Mimari]{.kicker}

<!--en:764dd9cd-->
GoogLeNet; ResNet, MobileNet, ConvNeXt ve RegNet mimarilerinin devraldığı üç parçalı makro şablonu kurmuştur:

<!--en:4f9ebdce-->
- **Hızla alt örnekleyen gövde:** Adım aralığı 2 olan bir $7\times 7$ evrişim, adım aralığı 2 olan maksimum ortaklama, $1\times 1$ evrişim, $3\times 3$ evrişim ve ikinci adım aralığı 2 olan maksimum ortaklama 192 kanala genişlerken uzamsal çözünürlüğü $8\times$ düşürür.

<!--en:b3ed955f-->
- **Üç aşamalı Inception ana yapısı:** Adım aralığı 2 olan maksimum ortaklamayla ayrılmış 2, 5 ve 2 Inception bloğunu üst üste dizer (toplam 22 ağırlık katmanı boyunca $192$ $\to$ $480$ $\to$ $832$ $\to$ $1024$ kanal).

<!--en:8bdd7497-->
- **Küresel ortalama ortaklama başlığı:** Son $1024$ kanalın ortalamasını alarak tek bir $1024 \to 10$ doğrusal katmanı besleyen 1024 boyutlu bir vektöre indirger.

<!--en:3ae062cf-->
::: {.slide title="GoogLeNet Eğitimi ve Beş Mimarinin Tümünün Karşılaştırılması"}

<!--en:343fa0a9-->
[Deneysel Karşılaştırma]{.kicker}

<!--en:ca5a43d2-->
$96\times 96$ Fashion-MNIST üzerinde $\eta_0 = 0.03$ oranında eğitilen GoogLeNet, $8\times$ daha az parametreyle ($46.8\text{M}$ karşısında $6.0\text{M}$) AlexNet'in %91 doğrulama doğruluğunu yakalar:

<!--en:bb820883-->
| Model | Girdi | Parametre | MAC | Tepe $\eta_0$ | Doğrulama doğruluğu |

<!--en:f35a92ba-->
| LeNet (30 dönem) | $28^2$ | 0.06Mn | 0.4Mn | 2.0 | %88–90 |

<!--en:9ddbff60-->
| AlexNet | $224^2$ | 46.8Mn | 938Mn | 0.03 | %91 |

<!--en:ac4046db-->
| Çeyrek VGG | $224^2$ | 43.1Mn | 512Mn | 0.1 / 0.03 | %93 / %91–92 |

<!--en:cda69361-->
| PooledVGG | $224^2$ | 0.6Mn | 470Mn | 0.03 | %89–90 |

<!--en:248691f0-->
| NiN | $224^2$ | 3.4Mn | 798Mn | 0.03 | %89 |

<!--en:a66d24a1-->
| GoogLeNet | $96^2$ | 6.0Mn | 276Mn | 0.03 | %91 |

<!--en:df4bc07a-->
::: {.slide title="Kavram Kontrolü: Blok Tasarımı ve Darboğaz Aritmetiği"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:4b021d66-->
Bloklar, darboğazlar ve ortaklama başlıkları hakkındaki anlayışınızı sınayın:

<!--en:fb2aa204-->
1. **Üst üste dizilmiş $3\times 3$ ve $7\times 7$:** Bir aşama $c = 256$ kanalda çalışıyor. Üst üste dizilmiş üç $3\times 3$ evrişim, tek bir $7\times 7$ evrişime kıyasla (ek girdiler göz ardı edildiğinde) kaç parametre gerektirir ve her ikisi hangi alıcı alanı kapsar?

<!--en:b826971a-->
2. **Inception $3\times 3$ darboğazı:** GoogLeNet'in ilk Inception bloğunda ($c_{\textrm{i}} = 192$), 2. dal $128$ kanal üreten bir $3\times 3$ evrişimden önce bir $1\times 1$ evrişimle kanalları $192 \to 96$ şeklinde azaltır. $1\times 1$ azaltma, doğrudan bir $192 \to 128$ $3\times 3$ evrişime kıyasla dalın ağırlık sayısını kaç kat küçültür?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:fe0bdd62-->
1. Her ikisi de **$7\times 7$ alıcı alanı** kapsar. Üç $3\times 3$ katman, tek bir $7\times 7$ katman için gereken $49 \cdot 256^2 = 3{,}211{,}264$ ağırlığa karşılık $3 \cdot 9 \cdot 256^2 = 1{,}769{,}472$ ağırlık kullanır; böylece fazladan iki ReLU doğrusal olmama katmanı eklerken $1.44\text{M}$ ağırlık ($45\%$) tasarruf sağlar.

<!--en:51ab2409-->
2. Doğrudan $3\times 3$: $9 \cdot 192 \cdot 128 = 221{,}184$ ağırlık. $1\times 1$ darboğazla: $192 \cdot 96 + 9 \cdot 96 \cdot 128 = 18{,}432 + 110{,}592 = 129{,}024$ ağırlık (**$1.71\times$ azalma**).

<!--en:1c83799f-->
::: {.slide title="Özet: VGG, NiN ve GoogLeNet'ten Temel Çıkarımlar"}

<!--en:d018528e-->
[Özet]{.kicker}

<!--en:6f02fc7f-->
- **VGG ($3 \times 3$ bloklar):** Ağ topolojisini `(num_convs, c)` aşama demetleri aracılığıyla parametreleştirir.

<!--en:7ca3dde1-->
- **NiN ($1 \times 1$ + küresel ortalama ortaklama):** Piksel başına kanalları karıştırır ve yoğun başlıkları küresel ortalama ortaklamayla değiştirerek ağırlıkların $>90\%$ kadarını ortadan kaldırır.

<!--en:a3997cb8-->
- **GoogLeNet (gövde–ana yapı–başlık):** Evrensel 3 parçalı omurga düzeni içinde $1 \times 1$ darboğazlı çok ölçekli Inception dalları kullanır.
