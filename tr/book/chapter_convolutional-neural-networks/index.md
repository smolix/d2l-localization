<!--en:ef761b00-->
# Evrişimli Sinir Ağları

<!--en:029944cc-->
Şimdiye kadar kurduğumuz her görüntü sınıflandırıcı, iki boyutlu bir piksel ızgarasını tek boyutlu bir vektöre düzleştirerek görüntülerin uzamsal geometrisini göz ardı etti. :numref:`chap_perceptrons` içindeki MLP, $28 \times 28$ boyutlu bir Fashion-MNIST fotoğrafına 784 sayıdan oluşan sırasız bir liste muamelesi yapar: her görüntünün piksellerine aynı sabit rastgele permütasyonu uygulayıp yeniden eğitseydik, karıştırılmış görüntüler insan gözüne saf karıncalanma gibi görüneceği halde MLP bire bir aynı doğruluğa ulaşırdı. İnsanlar bir spor ayakkabıyı dış hatlarından ve dokularından, yani *komşu* piksellerin oluşturduğu örüntülerden tanır ve bir dış hat karenin neresinde görünürse görünsün aynı anlamı taşır.

<!--en:9838d1c2-->
Sinirbilim erken bir ipucu sunmuştu. Kediler ve maymunlar üzerindeki klasik deneylerde Hubel ve Wiesel, erken görsel korteksteki nöronların görme alanının yerel yamaları, yani her nöronun kendi *alıcı alanı* içindeki yönelimli kenarlara ve çubuklara tepki verdiğini keşfetti :cite:`Hubel.Wiesel.1959,Hubel.Wiesel.1962,Hubel.Wiesel.1968`. Daha sonra :citet:`Field.1987`, her görüntü konumu boyunca kaydırılan küçük bir yerel filtre bankası kullanarak doğal görüntüler üzerinde bu tepkileri modelledi (:numref:`field_visual`).

<!--en:fb4f9a8d-->
![:citet:`Field.1987` çalışmasından uyarlanan altı alıcı alan filtresi ve doğal bir görüntüye verdikleri tepkiler. Sol panel filtreleri, orta panel girdi görüntüsünü ve sağ panel her filtrenin boyutuyla orantılı aralıklarla örneklenmiş filtrelenmiş tepkileri gösterir. Farklı filtreler farklı yerel kenar örüntülerine tepki verir.](../img/field-visual.png)

<!--en:b6ce82d4-->
Bu bulgulardan esinlenen Fukushima'nın Neocognitron modeli :cite:`Fukushima.1980` yerel algılayıcıları uzay boyunca tekrarlanan hiyerarşik katmanlar halinde düzenledi; LeCun ve çalışma arkadaşları ise el yazısı posta kodlarını tanımak üzere bu tür mimarilerin geri yayılımla uçtan uca nasıl eğitileceğini gösterdi :cite:`LeCun.Boser.Denker.ea.1989,LeCun.Jackel.Bottou.ea.1995`. Eğitilmiş görsel ağların daha derin katmanları primat görme yolunun üst aşamalarıyla gösterimsel paralellikler bile sergiler :cite:`Kuzovkin.Vicente.Petton.ea.2018`; yine de biyoloji silisyum tabanlı hesaplama için bire bir şablondan ziyade mimari bir esin kaynağı oldu.

<!--en:65cf35a0-->
Bu mimarilerin kalbinde, görüntünün her komşuluğu boyunca paylaşımlı küçük bir ağırlık çekirdeğini kaydıran *evrişim katmanı* yatar. Her çıktı birimi yalnızca yakındaki piksellere bağlıdır ve girdiyi kaydırmak çıktıyı da aynı biçimde kaydırır; bu da parametre sayılarını mertebelerce azaltırken yerelliği ve ötelemeye eşdeğişimi doğrudan ağın içine yerleştirir. Bu *evrişimli sinir ağları* (CNN'ler), ImageNet üzerindeki dönüm noktası atılıma öncülük etti :cite:`Deng.Dong.Socher.ea.2009,Krizhevsky.Sutskever.Hinton.2012` ve görsel Transformer modelleriyle (:numref:`chap_transformers`) birlikte bilgisayarlı görü alanının temel taşlarından biri olmayı sürdürür.

<!--en:d976ee85-->
Bu bölüm CNN'leri temel ilkelerden başlayarak üç adımda türetir ve inşa eder. Yoğun bir katman üzerinde yerelliği ve ötelemeye eşdeğişimi zorunlu kılmanın tek doğrusal seçenek olarak evrişimi bıraktığını göstererek başlıyor (:numref:`sec_why-conv`), ardından iki boyutlu çapraz korelasyonu gerçekleştiriyor, gradyan inişiyle kenar algılayan bir çekirdek öğreniyor, evrişimi matris çarpımı (*im2col*) olarak yeniden yazıyor ve üst üste dizilmiş katmanların alıcı alanları nasıl genişlettiğini izliyoruz (:numref:`sec_conv_layer`). Daha sonra dolgu, adım aralığı ve genişletme (:numref:`sec_padding`), çok kanallı filtre bankaları ile $1 \times 1$ darboğazlar (:numref:`sec_channels`) ve yerel ile küresel ortaklama (:numref:`sec_pooling`) aracılığıyla uzamsal çözünürlüğü, görüş alanını ve öznitelik kapasitesini denetliyoruz. Son olarak bu parçaları LeNet mimarisinde (:numref:`sec_lenet`) birleştiriyor, Fashion-MNIST üzerinde MLP modelimizle karşılaştırıyor, öğrendiği ilk katman filtrelerini inceliyor ve uzamsal tümevarımsal yanlılığın katkısını yalıtmak için (simetri gereği MLP doğruluğunu değiştirmeyen) pikselleri karıştırılmış görüntüler üzerinde LeNet'i yeniden eğitiyoruz. Modern derin evrişimli mimariler :numref:`chap_modern_cnn` içinde devam eder.

<!--en:5dd576ec-->
## Kaynaklar ve İleri Okuma {.unnumbered}

<!--en:a64691d2-->
Aşağıdaki kaynaklar bu bölümün alt bölümlerine eşlik eder; her biri ilişkili olduğu alt bölümü belirtir. Aksi belirtilmedikçe tümüne çevrim içi olarak ücretsiz erişilebilir.

<!--en:f3e47eb0-->
**Kitaplar**

<!--en:e68aa4cd-->
- [Deep Learning (Goodfellow, Bengio ve Courville)](https://www.deeplearningbook.org/): ücretsiz HTML; Bölüm 9 seyrek etkileşimleri, parametre paylaşımını ve eşdeğişimi ayrıntılı biçimde geliştirir (:numref:`sec_why-conv`, :numref:`sec_pooling`).

<!--en:e398d41c-->
- [Understanding Deep Learning (Simon J. D. Prince)](https://udlbook.github.io/udlbook/): ücretsiz PDF; Bölüm 10 açık geometrik şekillerle evrişimleri, adım aralığını, genişletmeyi ve alıcı alanları işler (:numref:`sec_conv_layer`, :numref:`sec_padding`).

<!--en:2ca5481e-->
- [Neural Networks and Deep Learning (Michael Nielsen)](http://neuralnetworksanddeeplearning.com/chap6.html): ücretsiz çevrim içi; Bölüm 6 temel ilkelerden başlayarak evrişim katmanlarını, paylaşımlı ağırlıkları ve ortaklamayı tanıtır (:numref:`sec_conv_layer`, :numref:`sec_pooling`).

<!--en:51311a3d-->
**Kurslar ve video dersler**

<!--en:3911fa8a-->
- [Stanford CS231n: Deep Learning for Computer Vision](https://cs231n.github.io/convolutional-networks/): ücretsiz ders notları; "Convolutional Networks" modülü (katman aritmetiği, parametre sayma, katman örüntüleri) bu bölüme eşlik eden yaygın bir çevrim içi kaynaktır (:numref:`sec_padding`, :numref:`sec_channels`).

<!--en:ffafa570-->
- [Michigan EECS 498-007: Deep Learning for Computer Vision (Justin Johnson)](https://web.eecs.umich.edu/~justincj/teaching/eecs498/): evrişim ve ortaklama aritmetiğini bu bölümün temposunda işleyen ücretsiz ders videoları (:numref:`sec_conv_layer`, :numref:`sec_pooling`).

<!--en:b24c3731-->
**Öğreticiler, notlar ve etkileşimli kaynaklar**

<!--en:40460908-->
- [A guide to convolution arithmetic for deep learning (Dumoulin ve Visin, 2016)](https://arxiv.org/abs/1603.07285): ücretsiz, eşlik eden [animasyonlar](https://github.com/vdumoulin/conv_arithmetic) ile birlikte; dolgu, adım aralığı, genişletme ve devrik evrişimler için görsel başvuru kaynağı (:numref:`sec_padding`).

<!--en:058c280d-->
- [CNN Explainer (Wang vd., Polo Club)](https://poloclub.github.io/cnn-explainer/): aktivasyonları, çekirdekleri ve alıcı alanları incelemek için tarayıcı tabanlı etkileşimli evrişimli ağ (:numref:`sec_channels`, :numref:`sec_lenet`).

<!--en:a492243e-->
- [Computing Receptive Fields of Convolutional Neural Networks (Araujo, Norris ve Sim, 2019, *Distill*)](https://distill.pub/2019/computing-receptive-fields/): adım aralıklı ve çok yollu durumlar dahil :numref:`sec_conv_layer` içinde tanıtılan kapalı biçimli alıcı alan aritmetiğini türetir.

<!--en:6e881d9e-->
- [Conv Nets: A Modular Perspective (Chris Olah)](https://colah.github.io/posts/2014-07-Conv-Nets-Modular/): yapılandırılmış ağırlık paylaşımı olarak evrişim sezgisini kuran kısa klasik yazı (:numref:`sec_why-conv`).

<!--en:f65c5934-->
- [Image Kernels Explained Visually (Victor Powell)](https://setosa.io/ev/image-kernels/): elle tasarlanmış çekirdekleri bir görüntü üzerinde kaydırmaya yarayan, :numref:`sec_conv_layer` içeriğini tamamlayan etkileşimli araç.

<!--en:0c736337-->
- [Feature Visualization (Olah, Mordvintsev ve Schubert, 2017, *Distill*)](https://distill.pub/2017/feature-visualization/): evrişimli ağ birimlerinin nelere tepki verdiğinin :numref:`sec_lenet` ile uyumlu görsel incelemesi.

<!--en:d63f4e40-->
**Temel makaleler**

<!--en:d85d5677-->
- [Gradient-Based Learning Applied to Document Recognition (LeCun, Bottou, Bengio ve Haffner, 1998, *Proc. IEEE*)](http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf): ücretsiz PDF; :numref:`sec_lenet` arkasındaki LeNet-5 makalesi.

<!--en:d46d3469-->
- [Backpropagation Applied to Handwritten Zip Code Recognition (LeCun vd., 1989, *Neural Computation*)](https://doi.org/10.1162/neco.1989.1.4.541): geri yayılımla uçtan uca eğitilen ilk evrişimli ağ (abonelik duvarlı) (:numref:`sec_lenet`).

<!--en:9410a7b8-->
- [Neocognitron (Fukushima, 1980, *Biological Cybernetics*)](https://doi.org/10.1007/BF00344251): birbirini izleyen evrişim ve ortaklama aşamalarının geri yayılım öncesi atası (abonelik duvarlı) (:numref:`sec_pooling`).

<!--en:fe39f3f3-->
- [Receptive fields, binocular interaction and functional architecture in the cat's visual cortex (Hubel ve Wiesel, 1962, *J. Physiology*)](https://pmc.ncbi.nlm.nih.gov/articles/PMC1359523/): ücretsiz (PMC); yerel alıcı alanların ve hiyerarşik öznitelik algılamanın biyolojik kökü (:numref:`sec_why-conv`).

<!--en:49541e54-->
Evrişimli Sinir Ağları: Geometriye Duyarlı Görsel Katmanlar<br>**yerellik · ötelemeye eşdeğişim · çapraz korelasyon · dolgu · kanallar · ortaklama · LeNet**

<!--en:67402ace-->
::: {.slide title="Görüntüleri Düzleştirmek Uzamsal Geometriyi Yıkar"}

<!--en:ae166c83-->
[Motivasyon ve Tümevarımsal Yanlılık]{.kicker}

<!--en:d1c67e2f-->
- **Permütasyon körlüğü:** Fashion-MNIST veri kümesinin 784 pikselinin tamamını sabit bir permütasyonla karıştırmak bir MLP'nin doğruluğunu değiştirmez ($\approx 87\%$).

<!--en:874a0bc3-->
- **Büyük ölçekte parametre patlaması:** 1 megapiksellik bir RGB yoğun katman $(3 \times 10^6)^2 = 9 \times 10^{12}$ ağırlık (`float32` içinde **36 TB**) gerektirir.

<!--en:bdbc2d1f-->
- **Geometrik önsel bilgi:** **Yerellik** ve **ötelemeye eşdeğişimi** zorunlu kılmak trilyonlarca ağırlığı birkaç yüz parametrelik paylaşımlı bir çekirdeğe indirger.

<!--en:c2ffd101-->
::: {.slide title="Biyolojik ve Silisyum Tabanlı Görmede Alıcı Alanlar"}

<!--en:3ae29bb0-->
[Görsel Korteksten Evrişimli Ağlara]{.kicker}

<!--en:49025cdd-->
Hubel ve Wiesel, erken görsel korteks nöronlarının yerel *alıcı alanlar* içindeki yönelimli kenarlara tepki verdiğini keşfederek uzay boyunca kaydırılan hiyerarşik filtre bankalarına esin kaynağı oldu:

<!--en:02cc4043-->
- **Yerel filtre bankası (sol $\to$ sağ):** Doğal bir görüntüyle evriştirilen altı yönelimli kenar filtresi, farklı yönelim ve ölçeklerde yerel dış hatları vurgulayan seyrek aktivasyon haritaları üretir.

<!--en:1169bf6b-->
- **Uçtan uca öğrenme:** Filtre bankalarını elle tasarlamak yerine evrişimli sinir ağları (CNN'ler) tüm katmanlardaki çekirdek ağırlıklarını geri yayılımla eşzamanlı öğrenir.

<!--en:39d2dfa9-->
::: {.slide title="§{num:chap_cnn} İçin Matematiksel ve Mimari Yol Haritası"}

<!--en:00be04d1-->
[Bölüm Mimarisi]{.kicker}

<!--en:6e6c72e3-->
- **§§{sec_why-conv}–§{num:sec_conv_layer} (simetri ve evrişim katmanı):** Ötelemeye eşdeğişim ve yerellik, `im2col` GEMM ile yürütülen $\mathbf{Y} = \mathbf{X} \star \mathbf{K}$ biçimindeki 2B çapraz korelasyonu verir.

<!--en:e2d5e914-->
- **§§{sec_padding}–§{num:sec_channels} (uzamsal yapı ve kanallar):** $p$ dolgusu, $s$ adım aralığı, $d$ genişletmesi, 4B $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$ filtre bankaları ve $1 \times 1$ darboğazlar.

<!--en:67976edf-->
- **§§{sec_pooling}–§{num:sec_lenet} (ortaklama ve LeNet):** Parametresiz ortaklama ve MLP modelimize karşı uçtan uca LeNet doğrulaması.

<!--en:d8bc79ea-->
::: {.slide title="§{num:chap_cnn} Genelinde Somut Kıyaslamalar"}

<!--en:418d9f93-->
[Nicel Dayanaklar]{.kicker}

<!--en:f9c20798-->
- **Çözünürlükten bağımsız ağırlıklar:** RGB'den 64 kanala bir $3 \times 3$ gövde her görüntü çözünürlüğünde $1{,}792$ parametre kullanır; $1 \times 1$ darboğazlar derin $3 \times 3$ maliyetini $8.5\times$ keser.

<!--en:f4667bb8-->
- **Geometrik erişim ve kayma toleransı:** $(2,2,1)$ adım aralıkları veya $(1,2,4)$ genişletmeleri 3 katmanlı erişimi $r=7$ değerinden $r=15$ değerine ikiye katlar; $2 \times 2$ ortaklama 1 piksellik kaymaların $50\%$ kadarını sönümler.

<!--en:e3569e2a-->
- **LeNet kaynak dağılımı:** Evrişimler ağırlıkların $4.2\%$ kadarını tutarken MAC işlemlerinin $85.9\%$ kadarını yürütür.

<!--en:2caa5954-->
::: {.slide title="Kavram Kontrolü ve Bölüm Çalışma Stratejisi"}

<!--en:6a3f295c-->
[Kontrol ve Sentez]{.kicker}

<!--en:3ed99e5d-->
- **1. Çözünürlük ölçeklemesi ($224^2 \to 448^2$):** Yükseklik ve genişlik ikiye katlandığında parametre sayısı, MAC işlemleri ve aktivasyon RAM kullanımı nasıl ölçeklenir?

<!--en:81f49b72-->
- **2. Tümevarımsal yanlılık testi:** Bir CNN doğal görüntülerde MLP'yi neden geçer de sabit bir rastgele piksel permütasyonu altında bu üstünlüğünü neden yitirir?

<!--en:e6db9f74-->
- **Yanıt:** Parametreler **$1\times$** kalır ($c_\textrm{o}, c_\textrm{i}, k$ ile sabitlenir), buna karşın MAC işlemleri ve aktivasyonlar $H \times W$ alanıyla birlikte **$4\times$** ölçeklenir. Karıştırma işlemi 2B yerelliği yıkar.
