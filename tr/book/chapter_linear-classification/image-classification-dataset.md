<!--en:b7e57356-->
# Görüntü Sınıflandırma Verisi

<!--en:58c1a818-->
Softmax regresyonunu eğitmek ve sınamak için, zayıf modelleri güçlü olanlardan ayıracak kadar zengin ama etkileşimli bir not defteri içinde saniyeler mertebesinde eğitilecek kadar küçük ölçekli bir görüntü sınıflandırma kıyaslama veri kümesine ihtiyacımız vardır. Klasik [MNIST](https://en.wikipedia.org/wiki/MNIST_database) el yazısı rakamları :cite:`LeCun.Bottou.Bengio.ea.1998` (10 rakam sınıfına yayılmış $70{,}000$ adet gri tonlamalı $28 \times 28$ boyutlu görüntü) 1990'larda dönüm noktası niteliğinde bir kıyaslama ölçütüydü; ne var ki günümüzde en basit modeller bile $97\%$ doğruluk eşiğini aşar ve evrişimli ağlar $99\%$ değerini geçer, dolayısıyla mimari iyileştirmelerin etkisini görmeye neredeyse hiç pay kalmaz. Karşı uçta yer alan ImageNet :cite:`Deng.Dong.Socher.ea.2009` ($1{,}000$ kategoriye yayılmış $1.2$ milyon renkli fotoğraf) ise her çalıştırmada saatler süren GPU hesaplaması gerektirir.

<!--en:8e26b233-->
*Fashion-MNIST* :cite:`Xiao.Rasul.Vollgraf.2017` tam bu denge noktasını yakalar: MNIST'in bellek izini ($10$ dengeli sınıfa yayılmış $28 \times 28$ boyutunda $60{,}000$ eğitim ve $10{,}000$ test gri tonlamalı görüntüsü) korurken rakamların yerine giysi türlerini (tişört, pantolon, kazak, elbise, palto, sandalet, gömlek, spor ayakkabı, çanta ve bot) koyar. Fashion-MNIST üzerinde doğrusal softmax regresyonu yaklaşık $83\%$ doğruluğa ulaşırken evrişimli ağlar $90\%$ düzeyinin üzerine çıkar. Bu bölümde, izleyen birkaç bölüm boyunca görüntü sınıflandırıcılarımızı besleyecek olan `FashionMNIST(d2l.DataModule)` sınıfını oluşturuyoruz.

<!--en:b17ecc77-->
## Veri Kümesini Yükleme

<!--en:176884aa-->
Fashion-MNIST, $10$ giysi kategorisinin her biri için $[0, 255]$ aralığında ($0$ = koyu arka plan) 8 bitlik işaretsiz tam sayılar olarak saklanan $6{,}000$ eğitim görüntüsü ve $1{,}000$ test görüntüsü (toplamda $60{,}000$ ve $10{,}000$) içerir. Nesne yönelimli tasarımımızı (:numref:`sec_oo-design`) izleyerek `FashionMNIST`, `d2l.DataModule` sınıfından türetilir ve `batch_size` ile isteğe bağlı uzamsal `resize` demetini (varsayılan olarak $(28, 28)$) kabul eder:

<!--en:87d23308-->
`torchvision.datasets.FashionMNIST` veri kümesini indirir ve bir ayrımın tüm görüntülerini tek bir `uint8` tensöründe tutar. Aşağıda tanımladığımız veri yükleyici bu tensörü okur ve tek seferde tam mini yığınları dönüştürür. `transforms.Compose` işlem hattı tek bir görüntüyü yeniden boyutlandırıp piksel yoğunluklarını $[0, 1]$ aralığında bir float32 tensörüne ölçekler. Veri kümesini `data.train[i]` örneğindeki gibi doğrudan indekslediğimizde veya `data.train` nesnesini kendi yükleyicimize aktardığımızda bu dönüşüm devreye girer.

<!--en:ec960caa-->
Gluon'un yerleşik Fashion-MNIST yardımcısı standart dışı bir eğitim/test ayrımı kullandığından, `FashionMNIST.read` resmi sıkıştırılmış (gzip) IDX bayt dosyalarını doğrudan indirip ayrıştırır (16 baytlık görüntü üstbilgisini ve 8 baytlık etiket üstbilgisini atlayarak) ve `to_dataset` pikselleri $[0, 1]$ aralığında float32 türüne ölçekler.

<!--en:39dafe97-->
`tf.keras.datasets.fashion_mnist.load_data()` resmi eğitim ve test ayrımlarını `(images, labels)` biçiminde NumPy dizileri olarak döndürür.

<!--en:34e29cd6-->
Veri kümesinden bir örnek oluşturalım ve her bir ayrımın büyüklüğünü doğrulayalım.

<!--en:6bf891a9-->
Fashion-MNIST yalnızca iki ayrımla sunulduğundan, eğitim sırasında doğrulama kümemiz olarak $10{,}000$ görüntülük test ayrımını kullanıyoruz (test kümesi üzerinde yinelenen değerlendirmenin istatistiksel etkisini :numref:`chap_classification_generalization` içinde çözümlüyoruz). Ayrıca $0, \ldots, 9$ tam sayı sınıf indekslerini okunabilir giysi adlarına çevirmek için `text_labels` metodunu ekleyelim:

<!--en:c7bbce38-->
## Mini Yığınları Okuma

<!--en:246f68c9-->
Derin öğrenme çerçevelerinde, $c$ kanallı (gri tonlama için $c = 1$, RGB renkli görüntü için $c = 3$), $h$ yüksekliğinde ve $w$ genişliğinde, $n$ büyüklüğünde bir mini yığındaki her görüntü, çerçeveye bağlı olarak ya *önce kanal* (channel-first) düzeninde $(n, c, h, w)$ ya da *sonda kanal* (channel-last) düzeninde $(n, h, w, c)$ saklanır.

<!--en:78e754d8-->
MXNet görüntüleri önce kanal düzeninde $(n, c, h, w)$ saklar.

<!--en:81fbd3bc-->
PyTorch görüntüleri önce kanal düzeninde $(n, c, h, w)$ saklar.

<!--en:2becfc30-->
TensorFlow görüntüleri sonda kanal düzeninde $(n, h, w, c)$ saklar.

<!--en:3977e682-->
JAX görüntüleri sonda kanal düzeninde $(n, h, w, c)$ saklar. Her dönemin doğrudan NumPy mini yığınları üretmesi için `tf.data.Dataset` yapısını `.as_numpy_iterator()` ve `__len__` sunan hafif bir `TensorFlowDataLoader` yardımcısıyla sarmalıyoruz:

<!--en:8b8388c8-->
Şimdi `FashionMNIST` sınıfına `get_dataloader(self, train)` metodunu ekleyerek çerçevenin doğal veri yükleyicisini sarmalıyoruz; böylece yükleyici her dönemde eğitim ayrımını yeniden karıştırır ve her görüntünün dönem başına bir kez ziyaret edilmesi için sondaki kısmi mini yığını ($60{,}000 = 937 \times 64 + 32$) korur:

<!--en:14da29fe-->
Bir `batchify` yardımcısı, yükleyici okudukça her bir mini yığını yeniden boyutlandırır.

<!--en:c7d69d37-->
Bir `batchify` yardımcısı, yükleyici okudukça her bir mini yığını $[0, 1]$ aralığında float32 türüne ölçekler ve yeniden boyutlandırır. Tüm bir mini yığın üzerinde tek bir işlem yapmak, her görüntü için ayrı bir işlem yapmaktan çok daha ucuzdur; yükleyicinin görüntü bazlı dönüşümden geçmemesinin nedeni budur.

<!--en:bf3b82c3-->
`train_dataloader()` çağrısından bir `(X, y)` mini yığını çekelim ve hem tek görüntü düzenini hem de tam mini yığın tensör şekillerini ve veri türlerini inceleyelim:

<!--en:e7d36e8d-->
Örnekleri bir mini yığın halinde üst üste dizmek görüntülerin başına bir öncü yığın ekseni eklerken, etiketler görüntü başına bir eleman içeren tek boyutlu bir vektör olarak gelir.

<!--en:c4629ba6-->
Mini yığın başına $64 \times 28 \times 28 \times 4 \approx 200\textrm{ KB}$ (ve tüm $60{,}000$ float32 eğitim görüntüsü için $\sim 190\textrm{ MB}$) boyutuyla veri kümesinin tamamı RAM'e rahatlıkla sığar. Yine de veri yükleyiciyi tek başına kıyaslamak (hiçbir model bağlı değilken `train_dataloader()` üzerinde bir tam geçişin süresini ölçmek) yaşamsal bir alışkanlıktır; çünkü hiçbir eğitim dönemi kendi veri işlem hattından daha hızlı çalışamaz.

<!--en:2683844a-->
## Görüntüleri İnceleme

<!--en:60b66265-->
Herhangi bir modeli eğitmeden önce etiketli görüntülerden oluşan bir örneği mutlaka gözle inceleyin: yanlış hizalanmış etiketler, ters çevrilmiş piksel yoğunlukları veya bozulmuş bir yeniden şekillendirme işlemi çalışma zamanı hatası üretmeden eğitimi mahveder. `FashionMNIST` sınıfına tek elemanlı kanal eksenini düşürüp metin etiketleriyle başlıklandırılmış gri tonlamalı görüntülerden oluşan bir ızgara çizen `visualize` metodunu ekliyoruz:

<!--en:a6c48d84-->
Doğrulama yükleyicisinin görüntüleri her zaman belirlenimci sırada döndürmesinden yararlanarak, her sınıfa ait ilk üç doğrulama görüntüsünü kategori başına bir sütun olacak biçimde görüntüleyelim:

<!--en:1dc92377-->
Hızlı bir görsel tarama bile doğrusal sınıflandırıcımızın neyle karşı karşıya olduğunu önceden gösterir: pantolonların ve çantaların ilk bakışta ayırt edilen silüetleri vardır; sandaletler, spor ayakkabılar ve botlar belirgin bir ayakkabı kümesi oluşturur; dört üst giysi (tişört, kazak, palto ve gömlek) ise neredeyse aynı köşeli gövde dış hattını paylaşır ve yalnızca $28 \times 28$ çözünürlüğün güçlükle ayırt edebildiği ince yaka, kol ve düğme ayrıntılarında farklılaşır.

<!--en:30ac03ff-->
## Özet

<!--en:4ff99acb-->
Fashion-MNIST, $10$ dengeli giysi kategorisine yayılmış $60{,}000$ eğitim ve $10{,}000$ test gri tonlamalı $28 \times 28$ boyutlu görüntü sunarak doğrusal modelleri ($\sim 83\%$) evrişimli ağlardan ($>90\%$) ayıracak kadar zengin, aynı zamanda saniyeler içinde eğitilecek kadar küçük bir yapı sağlar. `FashionMNIST(d2l.DataModule)` işlem hattımız ham `uint8` pikselleri $[0, 1]$ aralığında `float32` türüne yeniden ölçekler, isteğe bağlı uzamsal yeniden boyutlandırmayı destekler ve yeniden karıştırılmış mini yığınları tam sayı etiketleriyle birlikte her çerçevenin doğal kanal düzeninde sunar. Yükleyiciyi tek başına kıyaslamak dönem süresi üzerinde bir alt sınır belirler, etiketli bir galeriyi incelemek ise eğitim başlamadan önce sessiz şekil veya etiket uyuşmazlıklarını yakalar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:1e747f1f-->
1. [code] **Sınıf ortalamaları.** Eğitim kümesi üzerinde her sınıfın ortalama görüntüsünü hesaplayın ve 10 ortalamayı bir görüntü ızgarası olarak gösterin.
    1. Her sınıf ortalaması çifti arasındaki Öklid uzaklığını hesaplayın ve uzaklıkları $10 \times 10$ boyutlu bir tablo olarak sunun. Hangi çiftler birbirine en yakındır ve hangi sınıf diğerlerinin tümünden en uzaktır?
    1. Tablodan yola çıkarak doğrusal bir sınıflandırıcının en sık hangi sınıfları birbirine karıştıracağını ve hangilerini neredeyse hiç karıştırmayacağını tahmin edin. Tahmininizi saklayın; yanıt :numref:`sec_softmax_scratch` içinde hesaplanır.
    1. Ortalamaları birbirine yakın olduğu halde bir insanın kolayca ayırt edebildiği bir sınıf çifti belirtin ve farkı hangi piksellerin taşıdığını açıklayın.

<!--en:b30b2618-->
2. [code] **Yükleyici iş çıkarma hızı.** Eğitim kümesi üzerindeki bir tam geçişin süresi mini yığın büyüklüğüne ve işlem hattının ne kadarının paralel çalıştığına bağlıdır.
    1. `batch_size` değeri 1, 16, 64, 256 ve 1024 ile oluşturulan `FashionMNIST` için `train_dataloader` üzerinde bir tam geçişin süresini ölçün ve saniyedeki görüntü sayısı cinsinden iş çıkarma hızını `batch_size` değerine karşı çizin. Eğrinin biçimini yığın başına ek yük ve görüntü başına iş açısından açıklayın.
    1. `get_dataloader` içindeki `tf.data` işlem hattı, `DataModule` sınıfının `num_workers` özniteliğini kullanmaz; paralelliği aşama bazında ayarlanır. Bir tam geçişin süresini önce yazıldığı haliyle, ardından `map` çağrısında `num_parallel_calls=tf.data.AUTOTUNE` ve sonda `.prefetch(tf.data.AUTOTUNE)` kullanarak ölçün. Hangi koşullar altında daha fazla paralelliğin artık fayda sağlamadığını belirtin.

<!--en:b30b2618-2-->
2. [code] **Yükleyici iş çıkarma hızı.** Eğitim kümesi üzerindeki bir tam geçişin süresi mini yığın büyüklüğüne ve işlem hattının ne kadarının paralel çalıştığına bağlıdır.
    1. `batch_size` değeri 1, 16, 64, 256 ve 1024 ile oluşturulan `FashionMNIST` için `train_dataloader` üzerinde bir tam geçişin süresini ölçün ve saniyedeki görüntü sayısı cinsinden iş çıkarma hızını `batch_size` değerine karşı çizin. Eğrinin biçimini yığın başına ek yük ve görüntü başına iş açısından açıklayın.
    1. `get_dataloader` içindeki `tf.data` işlem hattı, `DataModule` sınıfının `num_workers` özniteliğini kullanmaz; paralelliği aşama bazında ayarlanır. Bir tam geçişin süresini önce yazıldığı haliyle, ardından `map` çağrısında `num_parallel_calls=tf.data.AUTOTUNE` ve sonda `.prefetch(tf.data.AUTOTUNE)` kullanarak ölçün. Hangi koşullar altında daha fazla paralelliğin artık fayda sağlamadığını belirtin.

<!--en:2c202c24-->
2. [code] **Yükleyici iş çıkarma hızı.** Eğitim kümesi üzerindeki bir tam geçişin süresi mini yığın büyüklüğüne ve yükleyicinin teslim ettiği görüntülerin boyutuna bağlıdır.
    1. `batch_size` değeri 1, 16, 64, 256 ve 1024 ile oluşturulan `FashionMNIST` için `train_dataloader` üzerinde bir tam geçişin süresini ölçün ve saniyedeki görüntü sayısı cinsinden iş çıkarma hızını `batch_size` değerine karşı çizin. Eğrinin biçimini yığın başına ek yük ve görüntü başına iş açısından açıklayın.
    1. `batchify`, yükleyici okudukça her mini yığını yeniden boyutlandırır. $s$ = 28, 56, 112 ve 224 değerleri için `FashionMNIST(resize=(s, s))` üzerinde `train_dataloader` ile bir geçişin süresini ölçün ve süreyi görüntü başına piksel sayısına karşı çizin. Sürenin hangi kısmı piksel sayısıyla büyür, hangi kısmı büyümez?

<!--en:834d5fa5-->
3. [code] **Yukarı örnekleme ve doğrusal modeller.** ● $28 \times 28$ boyutundan $32 \times 32$ boyutuna yeniden boyutlandırmayı, $\mathbf{A} \in \mathbb{R}^{1024 \times 784}$ matrisinin sütunları doğrusal bağımsız olmak üzere 784 özgün pikselden 1024 yeniden boyutlandırılmış piksele giden doğrusal bir dönüşüm $\mathbf{x}' = \mathbf{A}\mathbf{x}$ olarak ele alın.
    1. $\mathbf{x}'$ üzerindeki softmax regresyonunun, $\mathbf{x}$ üzerindeki softmax regresyonunun temsil edebildiği sınıflandırıcıların tam olarak aynılarını temsil edebildiğini gösterin.
    1. :numref:`sec_softmax_scratch` sonrasında, `num_inputs` değerini görüntü başına piksel sayısına ayarlayarak `SoftmaxRegressionScratch` modelini `FashionMNIST()` ve `FashionMNIST(resize=(32, 32))` verileri üzerinde eğitin. Doğrulama doğruluklarını karşılaştırın ve olası farkları bir önceki şık ışığında açıklayın.

<!--en:303e9696-->
[Tartışmalar](https://d2l.discourse.group/t/48)

<!--en:8ea5b6a1-->
[Tartışmalar](https://d2l.discourse.group/t/49)

<!--en:e3e1e385-->
[Tartışmalar](https://d2l.discourse.group/t/224)

<!--en:2445e033-->
[Tartışmalar](https://d2l.discourse.group/t/17980)

<!--en:654df33f-->
Görüntü sınıflandırma veri kümesi: Fashion-MNIST ve veri işlem hatları<br>**Fashion-MNIST kıyaslaması · `DataModule` API'si · tensör düzenleri · mini yığın yükleyicileri · işlem hattı iş çıkarma hızı · görsel hata ayıklama**

<!--en:242af7f7-->
::: {.slide title="Fashion-MNIST Neden Sürekli Görüntü Kıyaslamamızdır?"}

<!--en:fb220909-->
[Kıyaslama Seçimi]{.kicker}

<!--en:6bcee1fe-->
Etkili bir geliştirme kıyaslaması belleğe sığıp saniyeler içinde eğitilirken zayıf modelleri güçlü mimarilerden ayırabilmelidir:

<!--en:a5a1209d-->
- **MNIST (1998) fazla kolaydır:** Doğrusal modeller $\approx 92\%$ düzeyine ulaşır ve küçük CNN'ler $99\%$ değerini geçer; yeni fikirleri sınamak için neredeyse hiç pay kalmaz.

<!--en:5ee54d1d-->
- **ImageNet-1K (ILSVRC-2012) fazla ağırdır:** $1{,}000$ sınıfa yayılmış $1.2\text{M}$ renkli fotoğraf, deney başına saatlerce çoklu GPU hesaplaması gerektirir.

<!--en:95042594-->
- **Fashion-MNIST (2017) ideal dengeyi yakalar:** Doğrusal softmax modelinin $\sim 83\%$ değerine ulaştığı ve CNN'lerin $90\%$ düzeyini aştığı, doğrudan yerine geçebilen $70{,}000$ görüntülük ($28\times 28$) bellek izi sunar.

<!--en:1f31cb57-->
::: {.slide title="Dengeli On Giysi Kategorisi"}

<!--en:bf1f79d1-->
[Sınıf Taksonomisi]{.kicker}

<!--en:4365e2e5-->
Fashion-MNIST, $q = 10$ giysi kategorisinin ($0$ tabanlı $0, \ldots, 9$ indeksleri) her biri için $6{,}000$ eğitim ve $1{,}000$ test görüntüsü içerir:

<!--en:28263c77-->
- **Silüet kümeleri:** $4$ köşeli üst giysi (`0, 2, 4, 6`), $3$ ayakkabı türü (`5, 7, 9`) ve $3$ ayırt edici şekil (`1` pantolon, `3` elbise, `8` çanta).

<!--en:eebb18ff-->
::: {.slide title="Fashion-MNIST Veri Kümesini DataModule İçinde Kapsülleme"}

<!--en:ab1af787-->
[Nesne Yönelimli Veri İşlem Hattı]{.kicker}

<!--en:c905e05f-->
`FashionMNIST`, `d2l.DataModule` sınıfından türetilir; `resize=(h, w)` yeni eğitim kodu gerektirmeden çözünürlüğü değiştirir:

<!--en:daa6aa4a-->
::: {.slide title="Veri Modülünde Pikselleri Yeniden Ölçekleme"}

<!--en:ab1af787-2-->
[Nesne Yönelimli Veri İşlem Hattı]{.kicker}

<!--en:5e2e9ef9-->
- **Model öncesinde normalleştirme:** Ham 8 bitlik pikseller (`uint8` olarak $[0, 255]$ aralığında, koyu arka plan $= 0$), mini yığın yükleyiciden çıkmadan önce $[0, 1]$ aralığında `float32` türüne yeniden ölçeklenir.

<!--en:a3dc4c9b-->
- **Değişiklik için tek nokta:** Yeniden ölçekleme `DataModule` içinde yaşadığından, Fashion-MNIST yükleyen her model aynı $[0, 1]$ girdilerini görür.

<!--en:5d22d1a4-->
::: {.slide title="Resmi Eğitim ve Doğrulama Ayrımlarını Doğrulama"}

<!--en:7b706305-->
[Veri Kümesi Ayrımları ve Tuzaklar]{.kicker}

<!--en:b7b0ad97-->
`FashionMNIST()` örneği oluşturmak resmi $60{,}000$ görüntülük eğitim ayrımını ve $10{,}000$ görüntülük değerlendirme ayrımını belleğe yükler:

<!--en:aa5474af-->
- **Küçük bellek izi:** Görüntü başına $784$ pikselle $60{,}000$ eğitim görüntüsü `uint8` türünde $\approx 47\text{ MB}$ veya `float32` türünde $\approx 188\text{ MB}$ yer kaplar.

<!--en:d75004c7-->
- **Test kümesi yeniden kullanım uyarısı:** Fashion-MNIST yalnızca iki ayrımla sunulduğundan `data.val`, $10\text{k}$ test ayrımını kullanır (§{chap_classification_generalization} yeniden kullanım şişmesini niceler).

<!--en:0c406a0a-->
::: {.slide title="MXNet Neden Ham IDX Bayt Dosyalarını Doğrudan Okur?" only="mxnet"}

<!--en:2e837f54-->
[Çerçeveler Arası Tekrarlanabilirlik]{.kicker}

<!--en:8ca07960-->
MXNet neden `gluon.data.vision.FashionMNIST` çağrısı yapmak yerine resmi `*-ubyte.gz` dosyalarını doğrudan ayrıştırır?

<!--en:2b5cce62-->
- **Gluon yardımcısındaki standart dışı ayrım:** Gluon'un yerleşik yardımcısı, $10{,}000$ "test" görüntüsünün yaklaşık $80\%$ kadarını yayımlanmış **eğitim** ayrımından çeker.

<!--en:392e5ab8-->
- **Çerçeveler arası karşılaştırılabilirlik:** Resmi IDX ikili dosyalarını doğrudan ayrıştırmak ($16$ baytlık görüntü üstbilgisini ve $8$ baytlık etiket üstbilgisini atlayarak) tüm çerçevelerde bire bir aynı $60\text{k} + 10\text{k}$ ayrımlarını güvence altına alır.

<!--en:75dae6bc-->
::: {.slide title="Mini Yığın Yükleyicisini Oluşturma"}

<!--en:072b7a25-->
[Karıştırma ve Yığınlama]{.kicker}

<!--en:03c4cfa2-->
`get_dataloader(train)` metodu veri kümesini yinelenebilir bir mini yığın yükleyicisiyle sarmalar:

<!--en:4e70ebd1-->
::: {.slide title="Dönem Bazında Yeniden Karıştırma ve Kısa Son Yığın"}

<!--en:072b7a25-2-->
[Karıştırma ve Yığınlama]{.kicker}

<!--en:b613bdf8-->
- **Dönem bazında yeniden karıştırma (`shuffle=train`):** Eğitim her dönemde tüm $60{,}000$ indeksi yeniden karıştırır; doğrulama belirlenimci sırada ilerler.

<!--en:c61d2324-->
- **Kısa son mini yığını koruma:** `batch_size=64` değerinde $60{,}000 = 937 \times 64 + 32$, hiçbir örnek düşürülmeden dönem başına $938$ yığın üretir.

<!--en:3ab9e463-->
::: {.slide title="Tek Görüntü Düzenleri: Önce Kanal ve Sonda Kanal" only="pytorch,mxnet"}

<!--en:89169841-->
[Çerçeve Tensör Kuralları]{.kicker}

<!--en:c59b6981-->
Tek bir gri tonlamalı görüntü ($c = 1$, $h = 28$, $w = 28$), kanal ekseninin konumu çerçeveye bağlı olan 3B bir tensör olarak saklanır:

<!--en:2017e56d-->
- **Önce kanal $(c, h, w) = (1, 28, 28)$:** Bu çerçeve kanal eksenini başa koyar (mini yığın için `NCHW`).

<!--en:5f8d4a20-->
- **Diğer kural:** Sonda kanal $(h, w, c)$ (`NHWC`) her pikselin kanallarını bir arada saklar; her ikisi de aynı $784$ özniteliğe düzleştirilir.

<!--en:79ff072e-->
::: {.slide title="Tek Görüntü Düzenleri: Önce Kanal ve Sonda Kanal" only="tensorflow,jax"}

<!--en:89169841-2-->
[Çerçeve Tensör Kuralları]{.kicker}

<!--en:c59b6981-2-->
Tek bir gri tonlamalı görüntü ($c = 1$, $h = 28$, $w = 28$), kanal ekseninin konumu çerçeveye bağlı olan 3B bir tensör olarak saklanır:

<!--en:5297f67f-->
- **Sonda kanal $(h, w, c) = (28, 28, 1)$:** Bu çerçeve kanal eksenini sona koyar (mini yığın için `NHWC`).

<!--en:ee88cca1-->
- **Diğer kural:** Önce kanal $(c, h, w)$ (`NCHW`) her kanalı bitişik tek bir düzlem olarak saklar; her ikisi de aynı $784$ özniteliğe düzleştirilir.

<!--en:45502e6e-->
::: {.slide title="Görüntü ve Etiketlerden Oluşan Tam Bir Mini Yığını İnceleme"}

<!--en:250b91a1-->
[4B Görüntü Tensörleri ve 1B Etiket Vektörleri]{.kicker}

<!--en:dfc87e63-->
$n = 64$ görüntüyü üst üste dizmek `X` tensörünün başına öncü bir yığın ekseni ekler ve onu 1B tam sayı vektörü `y` ile eşleştirir:

<!--en:ec5ae56b-->
- **Mini yığın bellek izi:** $64 \times 1 \times 28 \times 28 \times 4\text{ B} \approx 200\text{ KB}$ ($n = 256$ değerinde $\approx 803\text{ KB}$).

<!--en:76a108cb-->
- **Doğrusal modeller için düzleştirme:** `X` tensörünü `(-1, 784)` şekline getirmek hem `NCHW` hem de `NHWC` düzeninde $\mathbf{X} \in \mathbb{R}^{n \times 784}$ üretir.

<!--en:6778a1a6-->
::: {.slide title="Yükleyici İş Çıkarma Hızını Tek Başına Kıyaslama"}

<!--en:be6df23a-->
[Sistem Darboğazı Çözümlemesi]{.kicker}

<!--en:0e92e41a-->
Herhangi bir sinir ağı bağlamadan önce her zaman `train_dataloader()` üzerinde tek başına bir tam geçişin süresini ölçün:

<!--en:88677add-->
- **Dönem süresi üzerinde kesin alt sınır:** Veri yükleme ile model yürütme bir üretici-tüketici işlem hattı oluşturduğundan, hiçbir eğitim dönemi veri yükleyicinin tek başına çalıştığından daha hızlı tamamlanamaz.

<!--en:531fcaa9-->
::: {.slide title="Veri İşlem Hattı Darboğazlarını Tanılama"}

<!--en:4449fc1d-->
[Üretici–Tüketici Örtüşmesi]{.kicker}

<!--en:ade3b69c-->
Arka plandaki CPU işçileri, GPU $b$ yığını üzerinde hesaplama yaparken $b + 1$ yığınını önceden getirdiğinde dönem duvar saati süresi şu bağıntıya uyar:

<!--en:432b519e-->
- **Küçük yığın büyüklükleri ($n = 1$ veya $16$):** Yığın başına Python yönlendirme ek yükü baskın gelir (`T_load >> T_compute`) ve GPU'yu verisiz bırakır.

<!--en:953472f5-->
- **İşçi ölçekleme:** `num_workers=0` adımlar arasında seri biçimde bloklar; $T_{\text{load}} < T_{\text{compute}}$ sağlandıktan sonra ek işçiler sıfır hızlanma getirir.

<!--en:55577406-->
::: {.slide title="Eğitim Öncesinde Etiketli Mini Yığınları Görselleştirme"}

<!--en:ed2a54a4-->
[Savunmacı Veri İncelemesi]{.kicker}

<!--en:0ed0c665-->
Sessiz veri hataları (kaymış etiket eşlemeleri, devrik uzamsal eksenler veya karışmış kanallar) hiçbir zaman sözdizimi hatası üretmez. Her zaman önce etiketli bir galeri çizin:

<!--en:c9708f00-->
- **Tek elemanlı kanalı düşürme:** `X` tensörünü `(-1, *self.resize)` şekline getirmek, `(n, 1, h, w)` veya `(n, h, w, 1)` düzeninden $1$ uzunluklu kanal eksenini ayıklar.

<!--en:b3690aa4-->
::: {.slide title="Giysi Silüetleri Model Hataları Hakkında Ne Öngörür?"}

<!--en:a2cb3498-->
[Görsel Hata Önizlemesi]{.kicker}

<!--en:b1db23f1-->
Her kategorinin ilk üç doğrulama görüntüsünü (sınıf başına bir sütun) görüntülemek, doğrusal bir şablon sınıflandırıcısının nerede zorlanacağını anında ortaya koyar:

<!--en:6550ae41-->
**Silüet kümeleri:** Pantolon (`1`) ve çantanın (`8`) dış hatları belirgindir; sandalet (`5`), spor ayakkabı (`7`) ve bot (`9`) bir ayakkabı kümesi oluşturur; dört üst giysi (**tişört `0`, kazak `2`, palto `4`, gömlek `6`**) ise $28 \times 28$ çözünürlükte neredeyse özdeş köşeli silüetleri paylaşır.

<!--en:12288d86-->
::: {.slide title="Kavram Kontrolü: Şekiller, Yığınlar ve Görsel Hata Ayıklama"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:33f6c107-->
`FashionMNIST` işlem hattına ilişkin anlayışınızı üç uygulamalı soruyla sınayın:

<!--en:b16f38c9-->
1. **Mini yığın sayıları:** §{sec_softmax_scratch} içinde `batch_size=256` değerine geçtiğimizde bir eğitim dönemi ($60{,}000$ görüntü) kaç mini yığın üretir ve son mini yığında kaç görüntü bulunur?

<!--en:0d67d6d5-->
2. **Görsel ve sayısal hatalar:** Şu dört hatadan hangilerini bir `data.visualize` galerisi gözle anında açığa çıkarır, hangilerini kaçırır: *(a)* $+1$ kaydırılmış etiketler, *(b)* devrik görüntüler $(h \leftrightarrow w)$, *(c)* $[0, 255.0]$ aralığında normalleştirilmeden bırakılmış pikseller, *(d)* dönem başına iki kez kopyalanmış her görüntü?

<!--en:1602c854-->
3. **Yukarı örnekleme değişmezliği:** `resize=(32, 32)` ayarını yaparsak (çift doğrusal aradeğerleme $\mathbf{x}' = \mathbf{A}\mathbf{x}$ yoluyla $1{,}024$ piksel), doğrusal bir softmax sınıflandırıcısı yeni bir ifade gücü kazanır mı?

<!--en:074c68ab-->
**Yanıtlar:** **(1)** $60{,}000 = 234 \times 256 + 96$ olduğundan dönem başına $235$ mini yığın ve son yığında $96$ görüntü bulunur (doğrulama kümesinde $39 \times 256 + 16 \to 40$ yığın vardır). **(2)** *(a)* ve *(b)* gözle hemen fark edilir (yanlış başlıklar, yan yatmış giysiler); `imshow` `[vmin, vmax]` aralığını otomatik yeniden ölçeklediği için *(c)* gizli kalır; *(d)* ise `len(dataloader)` kontrolü gerektirir. **(3)** Hayır: herhangi bir doğrusal puan $\mathbf{w}'^\top(\mathbf{A}\mathbf{x}) + b = (\mathbf{A}^\top\mathbf{w}')^\top\mathbf{x} + b$ zaten özgün $784$ piksel üzerinde doğrusal bir puandır.

<!--en:604fe64c-->
::: {.slide title="Özet: Fashion-MNIST Veri İşlem Hattı"}

<!--en:27de615d-->
[Temel Çıkarımlar]{.kicker}

<!--en:a132a410-->
| İşlem hattı aşaması | Belirtim / şekil | Sistem ve modelleme çıkarımı |

<!--en:29bb5206-->
| **Veri kümesi ayrımları** | $60{,}000$ eğitim / $10{,}000$ doğrulama (sınıf başına $6\text{k} / 1\text{k}$) | $10$ giysi kategorisi genelinde tam dengeli; `float32` türünde $\approx 188\text{ MB}$ |

<!--en:530280f7-->
| **Piksel kodlaması** | Ham `uint8` $\in [0, 255]$ $\to$ `float32` $\in [0, 1]$ | Koyu arka plan $= 0$; yeniden ölçekleme ilk doğrusal logitleri $\mathbf{W}^\top\mathbf{x}$ değerini $0$ yakınında tutar |

<!--en:afbfee75-->
| **Mini yığın tensörü `X`** | Çerçeveye göre önce kanal `(n, 1, 28, 28)` veya sonda kanal `(n, 28, 28, 1)` | $n = 64 \to 200\text{ KB}$; $n = 256 \to 803\text{ KB}$; doğrusal katmanlar için `(n, 784)` şekline düzleştirilir |

<!--en:9b179642-->
| **Etiket vektörü `y`** | $\{0, \ldots, 9\}$ kümesinde değerler alan 1B tam sayı tensörü `(n,)` | $0$ tabanlı sınıf indeksini doğrudan saklar; `text_labels` indeksleri giysi adlarına eşler |

<!--en:9467e747-->
| **Dönem yinelemesi** | $n=64$ değerinde $938$ yığın ($n=256$ değerinde $235$) | Her dönemde eğitim ayrımını karıştırır; hiçbir verinin düşmemesi için kısmi son yığını korur |

<!--en:afc26c27-->
| **İş çıkarma hızı sınırı** | $T_{\text{epoch}} \ge \max(T_{\text{load}}, T_{\text{compute}})$ | Yükleyiciyi her zaman tek başına kıyaslayın; `batch_size` ve işçi paralelliğini ayarlayın |
