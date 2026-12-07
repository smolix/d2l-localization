<!--en:7902ddfd-->
# İleri Okuma

<!--en:0f8c5028-->
Bu bölümün sonundaki liste, burada işlenen konulara eşlik eden kitapları ve dersleri bir araya getirir. Önce bölümün dışarıda bıraktığı konulara dönelim. Bölümdeki sırayı izleyerek her kısa başlık, işlediğimiz bir yöntemin bir kısıtından yola çıkar ve literatürün bunu nasıl aştığını açıklar. Bu fikirlerden ikisi, konformal öngörü ve güven dizileri, uygulamada hemen işe yarar ve :numref:`sec_mdl-statistics` içindeki aralıkları ve testleri gerçek deneylerin karmaşık koşulları altında onarır. VC boyutu gibi diğerleri esasen kuramsal öneme sahiptir; gradyan gürültüsünün gerçekten ağır kuyruklu olup olmadığı gibi bazıları ise hâlâ canlı biçimde tartışılır. Kitabın ilerleyen bölümlerindeki hiçbir konu bu bölüme dayanmaz; dolayısıyla burayı daha derin keşifler için bir yol haritası olarak görebilirsiniz.

<!--en:4e312377-->
## Olasılık Modelleri

<!--en:f70877d7-->
İşe dağılımlara ilişkin incelememizin üç uzantısıyla başlıyoruz: ayrık ile sürekli arasından sıyrılan ince bir dağılım sınıfı, varyansı sonsuz olan ortalamalar için limit yasaları ve seçenekler birbirine benzediğinde softmax fonksiyonunun sergilediği klasik bir tuhaflık.

<!--en:3f2eee7e-->
### Atomsuz ve Yoğunluksuz Dağılımlar

<!--en:e9632933-->
:numref:`sec_mdl-random_variables` içinde yoğunluğa sahip bir rastgele değişkenin nokta kütlesi (atom) taşımadığını belirtmiş ve her dağılımı ayrık, yoğunluklu sürekli veya ikisinin bir karışımı olarak ele almıştık. Şaşırtıcı biçimde bunun tersi geçerli değildir: hiç atom taşımamak bir yoğunluğun varlığını garanti etmeye yetmez. Nedenini görmek için her basamağı bağımsız ve adil bir yazı turayla seçerek yalnızca $0$ ve $2$ rakamlarıyla $3$ tabanında $[0, 1]$ aralığında rastgele bir sayı oluşturalım. Birikimli dağılım fonksiyonu her yerde süreklidir, dolayısıyla hiçbir tek nokta pozitif olasılık taşımaz; buna karşın kütlesinin tamamı toplam uzunluğu sıfır olan Cantor kümesi üzerinde oturur. Hiçbir yoğunluk fonksiyonu uzunluğu sıfır olan bir küme üzerinde integrallendiğinde $1$ değerini veremez.

<!--en:b67974c8-->
*Lebesgue ayrışımı* bu sınıflandırmayı tamamlar: gerçel doğru üzerindeki her olasılık dağılımı ayrık bir kısmın, yoğunluğa sahip bir kısmın ve Cantor dağılımı gibi *tekil sürekli* bir kısmın karışımıdır. Bir yoğunluğa sahip olmak tam olarak uzunluğa göre *mutlak sürekli* olmaya karşılık gelir; bu durumda yoğunluğu Radon–Nikodym teoremi sağlar. :citet:`Billingsley.1995` olasılık kuramını bu ölçü kuramsal temel üzerinde geliştirir; orada beklenti dağılıma göre alınan tek bir integrale dönüşür ve bölümümüzdeki toplamlar ile integraller yalnızca iki özel durum olarak ortaya çıkar.

<!--en:b9156b2b-->
### Ağır Kuyruklar ve Kararlı Yasalar

<!--en:995d4630-->
:numref:`sec_mdl-random_variables` içinde belirtildiği üzere bağımsız Cauchy çekilişlerinin ortalaması bire bir aynı Cauchy dağılımına sahiptir ve Alıştırma :exref:`ex_mdl-random-variables-heavy-tail-averages`, kuvvet yasası kuyruklu değişkenlerin ortalamalarının tanıdık $1/\sqrt{n}$ hızından çok daha yavaş durulduğunu gösterir. Gauss dağılımına yaklaşmıyorlarsa neye yakınsarlar? $P(|X| > x)$ kuyruğu $0 < \alpha < 2$ ile $x^{-\alpha}$ gibi azaldığında varyans sonsuzdur ve uygun biçimde merkezlenip $\sqrt{n}$ yerine $n^{1/\alpha}$ ile ölçeklenen toplamlar bir *$\alpha$-kararlı* yasaya yakınsar. Cauchy dağılımı $\alpha = 1$ olan simetrik kararlı yasayken Gauss dağılımı $\alpha = 2$ sınırında yer alır. :citet:`Gnedenko.Kolmogorov.1954` bu limit yasalarının klasik kuramını geliştirir.

<!--en:4875a291-->
Derin öğrenmede ağır kuyruklar hem :citet:`Simsekli.Sagun.Gurbuzbalaban.2019` tarafından $\alpha$-kararlı olarak modellenen mini yığın gradyan gürültüsünde hem de eğitilmiş ağırlık matrislerinin özdeğer spektrumlarında :cite:`Martin.Mahoney.2021` dikkat çekmiştir. Yine de temkinli yaklaşmakta yarar vardır: bu türden her ampirik iddia $\alpha$ kuyruk indisinin tahminine dayanır ve kuyruğun ne kadar uzağına bakıldığına bağlı olarak bu tahminler çarpıcı biçimde kayabilir.

<!--en:e9f6ae4a-->
### Seçim Modelleri ve İlgisiz Seçenekler

<!--en:2709f438-->
:numref:`subsec_mdl-softmax-origins` içinde her seçeneğin puanına bağımsız Gumbel gürültüsü ekleyerek softmax fonksiyonunu türetmiştik. Bu bağımsızlığın bir sonucu olarak herhangi iki seçim arasındaki bahis oranı olan $p_i / p_j = e^{z_i - z_j}$, menüdeki diğer tüm seçenekleri görmezden gelir. İki seçenek neredeyse birbirinin kopyası olur olmaz bu özellik çöker. Otomobil kullanmak ile kırmızı bir otobüse binmek arasında eşit bölünen bir yolcuyu düşünün. Şehir özdeş bir mavi otobüs eklerse yolcu yine zamanın yarısında otomobil kullanmalı, kalan yarısını ise iki otobüs arasında bölüştürmelidir. Oysa softmax altında üç seçeneğin her biri $\tfrac{1}{3}$ olasılık alır.

<!--en:c3d6b8c6-->
Benzer seçeneklerin gürültülerinin ilişkili olmasına izin vermek (iç içe logit modelinde veya ilişkili Gauss gürültülü probit modelinde olduğu gibi), kapalı biçimli seçim olasılıklarını kaybetme bedeli karşılığında otomobilin olasılığını $\tfrac{1}{2}$ civarında tutar. :citet:`McFadden.1974` logit modelini Gumbel gürültüsünden türetmiş ve Luce'un *ilgisiz seçeneklerin bağımsızlığı* olarak bilinen bu kısıtını modelin temel sınırlaması olarak vurgulamıştır.

<!--en:89afc9a1-->
## Tahmin ve Hipotez Testi

<!--en:e1cc6019-->
:numref:`sec_mdl-statistics` içindeki güven aralıkları ve hipotez testleri üç kolaylığa dayanmıştı: Gauss yaklaşıklığı, hatalar için bilinen bir model veya veriyi görmeden önce sabitlenmiş bir örneklem büyüklüğü. Aşağıdaki üç konu bu dayanaklardan birinden vazgeçtiğimizde ne olduğunu gösterir.

<!--en:5d8f1379-->
### Daha İyi Bootstrap Aralıkları

<!--en:0649f53c-->
:numref:`sec_mdl-statistics` içindeki basit yüzdelik bootstrap, yeniden örneklenen tahminlerdeki yanlılığı veya çarpıklığı miras alır; bu nedenle küçük örneklemlerde veya çarpık istatistiklerde gerçek kapsama oranı nominal düzeyinin belirgin biçimde altında kalabilir. İki iyileştirme bu açığın büyük kısmını kapatır. *Studentlaştırılmış* bootstrap, doğrudan $\hat\theta^*$ yerine öz-normalleştirilmiş $(\hat\theta^* - \hat\theta)/\widehat{\textrm{se}}^*$ pivotunu yeniden örneklerken, *BCa* (yanlılığı düzeltilmiş ve ivmelendirilmiş) aralığı hem yanlılığı hem de standart hatanın $\theta$ ile değişim biçimini hesaba katmak üzere yüzdelik kesme noktalarını kaydırır. Tek taraflı aralıklarda her iki iyileştirme de kapsama hatasını $1/\sqrt{n}$ mertebesinden $1/n$ mertebesine indirir :cite:`Hall.1992`. Binlerce test örneği üzerinde bir doğruluk raporlarken bunlara nadiren ihtiyaç duyarsınız, ancak küçük değerlendirme kümelerinde veya hata oranı oranlarında anında karşılığını verirler. :citet:`DiCiccio.Efron.1996` bu yöntemlerin berrak bir değerlendirmesini sunar.

<!--en:21c854e6-->
### Konformal Öngörü

<!--en:3d46456b-->
Eğitilmiş bir sinir ağı bize noktasal bir öngörü verir, ancak parametrik bir hata modeli varsaymaya razı olmadığımız sürece kapsama garantili bir öngörü aralığı sunmaz. *Bölünmüş konformal öngörü* modelleme varsayımlarını tamamen devre dışı bırakır. Kenara ayrılmış $n$ kalibrasyon noktasını kullanarak modelin her birini ne kadar kötü ıskaladığını, örneğin $|y - f(\mathbf{x})|$ artığıyla puanlarız. Ardından yeni bir girdi için puanı en küçük $\lceil(n+1)(1-\alpha)\rceil$. kalibrasyon puanını aşmayan her etiketi döndürürüz.

<!--en:ad73e69b-->
Kalibrasyon ve test noktaları değiştirilebilir (exchangeable) olduğu sürece elde edilen öngörü kümesi, *herhangi bir* model ve *herhangi bir* veri dağılımı için gerçek etiketi en az $1 - \alpha$ olasılıkla içerir. İspat, permütasyon testinin ardındaki aynı simetriyi kullanır: değiştirilebilirlik altında test puanının $n + 1$ puanın tamamı içindeki sırası düzgün dağılımlıdır. Uygulamada bir uyarı önem taşır: bu garanti her bir tekil girdi için koşullu olarak değil, girdiler üzerinden ortalamada geçerlidir. :citet:`Vovk.Gammerman.Shafer.2022` kuramın tamamını geliştirir; :citet:`Angelopoulos.Bates.2023` ise hem sınıflandırma hem de regresyon için kod içeren anlaşılır bir rehber sunar.

<!--en:69bbbe7a-->
### Güven Dizileri

<!--en:4a8e3d01-->
:numref:`sec_mdl-statistics` içindeki $z$-testi, tek bir sonuca bile bakmadan önce $n$ örneklem büyüklüğünü seçtiğinizi varsayar. Bunun yerine devam eden bir deneye her yığından sonra göz atıp $p < 0.05$ olduğu anda durursanız, yeterince uzun izlediğinizde yanlış alarm neredeyse kesinleşir. Alıştırma :exref:`ex_mdl-statistics-peeking`, ne kadar sık denetlerseniz denetleyin geçerliliğini koruyan bir Gauss karışımı martingal testi kurar. *Güven dizileri* bu fikri tek bir parametrik model yerine sınırlı veya alt-Gauss her türlü veri için her $n$ örneklem büyüklüğünde eşzamanlı olarak geçerli kalan tam aralıklara taşır. Bu özgürlüğün bedelini daha geniş aralıklarla ödersiniz; yine de en keskin sınırlarda fazladan genişlik son derece yavaş, yalnızca $\sqrt{\log\log n}$ hızıyla büyür. :citet:`Howard.Ramdas.McAuliffe.ea.2021` bu dizileri negatif olmayan süpermartingallerden inşa eder, :citet:`Johari.Koomen.Pekelis.ea.2017` ise her zaman geçerli $p$-değerlerinin ticari bir A/B test platformunda nasıl devreye alındığını anlatır.

<!--en:1ba803d4-->
## Sonsal Dağılımlarla Hesaplama

<!--en:c000dade-->
:numref:`sec_mdl-bayesian-computation` içinde iki parametreli bir sonsal üzerinde tek bir Markov zinciriyle, rastgele yürüyüş Metropolis algoritmasıyla çalıştık. Gerçek Bayesçi modeller binlerce veya milyonlarca parametreye sahiptir; bu da daha keskin örnekleyiciler ve ölçeklenebilir yaklaşıklıklar gerektirir.

<!--en:33fc1c76-->
### Gibbs Örneklemesi ve Hamilton Monte Carlo

<!--en:4fe7ca5e-->
Rastgele yürüyüş Metropolis yöntemi (:numref:`sec_mdl-bayes-mcmc`) her yönde bir öneri ölçeği ayarlamayı gerektirir ve küçük yayınım adımlarıyla ağır ağır ilerler. Sonsal yüksek boyutlu veya sıkı ilişkili olduğunda zincir zamanının büyük kısmını ileri geri dolaşarak harcar. *Gibbs örneklemesi*, her seferinde bir koordinatı kendi tam koşullu dağılımından güncelleyerek öneri ayarından kaçınır ve böylece her hamle kabul edilir; darboğazı ise bu koşullu dağılımların kolay örneklenebilir olması gerekliliği ve koordinatlar arasındaki güçlü korelasyonların yöntemi yine de yavaşlatmasıdır :cite:`Geman.Geman.1984`.

<!--en:ee0fee8d-->
*Hamilton Monte Carlo* daha fiziksel bir yaklaşım benimser: $-\log\tilde{p}$ niceliğini potansiyel enerji gibi ele alır, rastgele bir momentum ekler ve ortaya çıkan yörüngeyi birçok adım boyunca benzetmek için gradyanları kullanır. Dinamikler enerjiyi neredeyse koruduğundan tek bir öneri sonsal boyunca çok uzağa süzülebilir ve yine de yüksek olasılıkla kabul edilir. :citet:`Neal.2011` yönteme ve ayarlarına berrak bir giriş sunar; :citet:`Hoffman.Gelman.2014` ise Stan paketinin varsayılan motoru haline gelen No-U-Turn Sampler ile yörünge uzunluğunu otomatikleştirir.

<!--en:87c7a178-->
### Sinir Ağlarının Sonsalları

<!--en:9d5b75e9-->
:numref:`sec_mdl-bayesian-computation` içindeki her algoritma her adımda tüm veri kümesi üzerinden tam bileşik log-yoğunluğu hesaplar; Laplace yaklaşıklığı ise $d \times d$ boyutlu bir Hesse matrisini saklayıp tersini almayı gerektirir. Milyonlarca parametreli ve milyonlarca eğitim örnekli bir sinir ağı için ikisi de uygulanabilir değildir. *Stokastik gradyan Langevin dinamiği*, :exref:`ex_mdl-bayesian-computation-mala` numaralı alıştırmadaki düzeltilmemiş Langevin güncellemesini mini yığın gradyanları ve küçülen bir adım büyüklüğü yerleştirerek uyarlar; Metropolis kabul denetiminden vazgeçerek sıradan SGD ile özdeş bir adım başı maliyet elde eder :cite:`Welling.Teh.2011`. Laplace yaklaşıklıkları ise eğriliğin yalnızca en bilgilendirici dilimini (katman başına Kronecker çarpanlı bir blok veya yalnızca son katmanın Hesse matrisi) tutarak farklı bir yoldan ölçeklenir. :citet:`Daxberger.Kristiadi.Immer.ea.2021`, bu hafif yaklaşıklıkların çok küçük bir hesaplama kesriyle çok daha pahalı Bayesçi yöntemleri çoğu kez yakaladığını gösterir.

<!--en:2323a87b-->
## Yoğunlaşma ve Öğrenme Kuramı

<!--en:ea66818a-->
Aşağıdaki ilk iki konu :numref:`sec_mdl-concentration-generalization` ve :numref:`sec_mdl-generalization-bounds` içindeki araçları basit ortalamaların ve Rademacher karmaşıklığının ötesine genelleştirir. Son iki konu ise kuram bölümlerimizin kapanışındaki bilmeceyi ele alır: hipotez sınıfında pusuda bekleyen en kötü fonksiyon için değil, bir algoritmanın fiilen bulduğu belirli çözüm için garantiler nasıl ispatlanır?

<!--en:e0b68a2d-->
### Sınırlı Farklar ve Lipschitz Fonksiyonlar

<!--en:f1d9fa26-->
:numref:`sec_mdl-concentration-generalization` içindeki Chernoff yöntemi toplamın bağımsız terimlerden oluşmasına dayanır. Tüm bir model sınıfı boyunca gerçek risk ile ampirik risk arasındaki en büyük fark gibi önemsediğimiz pek çok nicelik, basit bir toplam olmaksızın bağımsız girdilere bağlıdır. *McDiarmid eşitsizliği* Hoeffding sınırını bu tür fonksiyonlara genelleştirir: "her terim $c_i$ uzunluğunda bir aralıkta yer alır" koşulunu "yalnızca $i$. girdiyi değiştirmek fonksiyonu en fazla $c_i$ kadar oynatır" koşuluyla değiştirdiğinizde, moment üreten fonksiyonların çarpımını bir martingalle değiştirerek ispatlanan aynı $e^{-2t^2/\sum_i c_i^2}$ kuyruk sınırı geçerliliğini korur.

<!--en:616e9323-->
Gauss vektörleri daha da temiz bir özelliğe sahiptir: herhangi bir $d$ boyutundaki standart bir Gauss vektörü için her $L$-Lipschitz $f$ fonksiyonu $P(|f - \mathbb{E}f| \ge t) \le 2e^{-t^2/(2L^2)}$ eşitsizliğine uyar. Öklid normu $1$-Lipschitz olduğundan ince kabuk etrafındaki dalgalanmaları $d$ ne kadar büyürse büyüsün $1$ mertebesinde kalır. :citet:`Boucheron.Lugosi.Massart.2013` her iki sonucu ve arkalarındaki matematiksel düzeneği kapsamlı biçimde ele alır.

<!--en:9780de59-->
### VC Boyutu ve Örtme Sayıları

<!--en:30ae3ef8-->
:numref:`sec_mdl-generalization-bounds` içinde sonsuz hipotez sınıflarını Rademacher karmaşıklıkları üzerinden kontrol etmiştik. Klasik alternatif, bir sınıfın sonlu bir nokta kümesi üzerinde kaç farklı etiketleme üretebildiğini sayar. İkili bir sınıflandırıcı ailesinin herhangi bir $d+1$ noktanın $2^{d+1}$ etiketlemesinin tamamını üretemediğini varsayalım (örneğin $\mathbb{R}^m$ içindeki doğrusal yarı uzaylar için $d = m + 1$ olur). Bu durumda Sauer lemması sınıfın herhangi bir $n \ge d$ nokta üzerinde en fazla $(en/d)^d$ etiketleme ürettiğini garanti eder ve bu etiketlemeler üzerindeki birleşim sınırı, :citet:`Vapnik.Chervonenkis.1971` çalışmasının ünlü argümanı olan $\sqrt{d \log n / n}$ mertebesinde bir genelleme farkı verir. Gerçel değerli fonksiyon sınıflarında ise sınıf her $\epsilon$ çözünürlüğünde sonlu sayıda temsilciyle örtülür; *zincirleme* (chaining) adı verilen teknik ölçekler üzerinden toplama yaparak fazladan $\log n$ çarpanını tıraşlar :cite:`Vershynin.2018`.

<!--en:5a925ffc-->
### PAC-Bayes Sınırları

<!--en:f21e276c-->
:numref:`sec_mdl-generalization-bounds` içindeki her sınır, veriyi görmeden önce sabitlenmiş bir hipotez sınıfındaki en kötü fonksiyona karşı koruma sağlar. Bir *PAC-Bayes* sınırı bakış açısını değiştirir: veriyi gözlemledikten *sonra* seçilen fonksiyonlar üzerindeki bir $Q$ sonsal dağılımını, önceden sabitlenmiş bir $P$ önsele karşı ölçerek değerlendirir. Böylece sınıf karmaşıklığı teriminin yerini karekök altında $D_{\textrm{KL}}(Q\|P)/n$ alır :cite:`McAllester.1999`. Tam hipotez sınıfı devasa olsa bile önsele yakın kalan bir sonsal yalnızca küçük bir karmaşıklık cezası öder. Bu fikirden yola çıkan :citet:`Dziugaite.Roy.2017`, SGD'nin bulduğu ağırlıkların etrafında bir Gauss sonsalını optimize ederek eğitim örneğinden çok daha fazla parametreye sahip stokastik ağlar için ikili bir MNIST görevinde boş olmayan (anlamlı) genelleme sınırları üretmiştir.

<!--en:ac75992d-->
### Algoritmik Kararlılık

<!--en:418d2157-->
Rastgele etiket deneyi (:numref:`subsec_random_labels`), bir sinir ağının temsil *edebildiği* fonksiyon sınıfının, SGD'nin gerçek veriler üzerinde fiilen ziyaret ettiği alt kümeden katbekat büyük olduğunu açıkça gösterir. *Algoritmik kararlılık*, hipotez sınıfını değil öğrenme algoritmasını sınırlar. Tek bir eğitim örneğini değiştirmek öğrenilen modelin herhangi bir test noktasındaki kaybını en fazla $\beta$ kadar kaydırıyorsa beklenen genelleme farkı da $\beta$ mertebesindedir ve McDiarmid eşitsizliği bu beklentiyi yüksek olasılıklı bir sınıra yükseltir :cite:`Bousquet.Elisseeff.2002`. Düzgün ve Lipschitz dışbükey kayıplarda SGD, adım büyüklüklerinin toplamının $n$'ye bölümüyle orantılı bir $\beta$ ile kararlıdır; bu da eğitim daha az veya daha küçük adım attığında daha sıkı garantiler sağlar :cite:`Hardt.Recht.Singer.2016`.

<!--en:c6669a52-->
## Sayımlardan Sınıflandırıcılar

<!--en:73a72916-->
Bölümü :numref:`sec_mdl-naive_bayes` konusunun iki devamıyla kapatıyoruz: tek bir sıcaklığın yetmediği durumlarda kötü kalibre edilmiş olasılıkları onarmak ve salt ayırt edici bir uyumun doğrudan yapamadığı biçimde, etiketsiz veriden öğrenmek için üretici bir sınıflandırıcı kullanmak.

<!--en:2a6d198f-->
### Tek Sıcaklığın Ötesinde Kalibrasyon

<!--en:32a74feb-->
Sıcaklık ölçekleme (Alıştırma :exref:`ex_mdl-naive-bayes-temperature-scaling`), bir sınıflandırıcının puanları tek bir çarpımsal ölçeğe kadar doğru olduğunda işe yarar. Bozulma daha karmaşık olduğunda daha zengin dönüşümler yardımcı olur. *Platt ölçeklemesi*, ikili puanları olasılıklara eşleyen bir lojistik eğrinin içine hem bir eğim hem de bir kayma uydururken :cite:`Platt.1999`, izotonik regresyon azalmayan herhangi bir fonksiyonu uydurur; :citet:`Zadrozny.Elkan.2002` naif Bayes ve diğer sınıflandırıcıları kalibre etmek için izotonik regresyonu uygulamıştır. Buradaki ödünleşim tanıdıktır: daha esnek bir kalibratör aşırı öğrenmeden kaçınmak için kenara ayrılmış daha fazla veri ister ve modern derin ağlarda çoğu kez tek bir sıcaklık da aynı derecede iyi çalışır :cite:`Guo.Pleiss.Sun.Weinberger.2017`.

<!--en:894a7b15-->
### Yarı Gözetimli Naif Bayes

<!--en:a0547d40-->
Birçok gerçek problemde etiketli örnekler pahalıyken etiketsiz girdiler bolca bulunur. Naif Bayes her sınıfın kendi özniteliklerini nasıl ürettiğini modellediğinden, etiketsiz bir örnek eksik sınıfı gizil bir değişken olarak ele alındığında olabilirlik fonksiyonuna doğal biçimde yerleşir. Ardından :numref:`sec_mdl-latent-em-elbo` içindeki EM algoritması, etiketsiz örnekler için sınıf sonsallarını hesaplamak ile bu sonsalları kesirli etiketler olarak kullanıp sözcük ya da piksel sayımlarını güncellemek arasında sırayla gidip gelir. :citet:`Nigam.McCallum.Thrun.ea.2000`, yalnızca bir avuç belgenin etiketli olduğu metin sınıflandırmada kayda değer doğruluk kazançları göstermiş, aynı zamanda üretici model veriye kötü uyduğunda etiketsiz verinin zarar verebileceği uyarısında bulunmuştur.

<!--en:35e6f3e0-->
## Genel Olasılık ve İstatistik Kaynakları

<!--en:f3e47eb0-->
**Kitaplar**

<!--en:ea6b0504-->
- [Introduction to Probability – Blitzstein ve Hwang](https://probabilitybook.net/): rastgele değişkenlere, beklentiye, koşullamaya ve :numref:`sec_mdl-random_variables` ile :numref:`sec_mdl-distributions` içindeki adlandırılmış dağılımlara davetkâr bir giriş; Harvard Stat 110 dersine ücretsiz bir PDF eşlik eder.

<!--en:9d567148-->
- [Mathematics for Machine Learning – Deisenroth, Faisal ve Ong](https://mml-book.github.io/): Bölüm 6, :numref:`sec_mdl-exponential-family` içindeki üstel aile de dahil olmak üzere olasılık ve dağılımların kendi kendine yeten bir özeti niteliğindedir.

<!--en:17001375-->
- [All of Statistics – Wasserman](https://www.stat.cmu.edu/~larry/all-of-statistics/): tahmin, hipotez testi, güven aralıkları ve bootstrap konularının bilgisayar bilimcilerine hitap eden özlü bir incelemesi olup :numref:`sec_mdl-statistics` ve :numref:`sec_mdl-maximum_likelihood` konularını kapsar; eşlik eden web sayfası düzeltmeleri, kodları ve veri kümelerini içerir.

<!--en:44e50319-->
- [Computer Age Statistical Inference – Efron ve Hastie](https://hastie.su.domains/CASI/): :numref:`sec_mdl-statistics` içeriğini tamamlayacak şekilde bootstrap yöntemini, büyük ölçekli testleri ve frekansçı ile Bayesçi çıkarım arasındaki ilişkiyi inceler.

<!--en:88cd4628-->
- [Pattern Recognition and Machine Learning – Bishop](https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/): üstel aileyi, karışım modellerini ve EM algoritmasını (:numref:`sec_mdl-latent-em-elbo`) ve :numref:`sec_mdl-bayesian-computation` içindeki Laplace ile varyasyonel yaklaşıklıkları kapsar; Microsoft Research ücretsiz bir PDF sunar.

<!--en:6e73de1a-->
- [Probabilistic Machine Learning: An Introduction – Murphy](https://probml.github.io/pml-book/book1.html): MAP tahmini (:numref:`sec_mdl-maximum_likelihood`) ve üretici sınıflandırıcılar (:numref:`sec_mdl-naive_bayes`) dahil olmak üzere makine öğrenmesini olasılık ve karar kuramı üzerinden geliştirir; ücretsiz taslak ve çalıştırılabilir not defterleri mevcuttur.

<!--en:e2cdd7ce-->
- [Information Theory, Inference, and Learning Algorithms – MacKay](https://www.inference.org.uk/itila/book.html): çıkarımı bilgi teorisiyle iç içe işler; Laplace yöntemi, Monte Carlo yöntemleri ve varyasyonel çıkarım üzerine bölümleri :numref:`sec_mdl-bayesian-computation` içeriğine eşlik eder.

<!--en:f053e7e6-->
- [Bayesian Data Analysis – Gelman vd.](https://sites.stat.columbia.edu/gelman/book/): :numref:`sec_mdl-bayesian-computation` için önselleri, sonsalları, tanı araçlarıyla birlikte Markov zinciri Monte Carlo yöntemini ve uygulamalı Bayesçi iş akışını kapsar; üçüncü baskı ücretsiz PDF olarak erişilebilirdir.

<!--en:69719ecd-->
- [High-Dimensional Probability – Vershynin](https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-book.html): :numref:`sec_mdl-concentration-generalization` konularını genişleterek yoğunlaşma eşitsizliklerini, alt-Gauss değişkenleri ve yüksek boyutlu geometriyi geliştirir.

<!--en:62bd0c45-->
- [Understanding Machine Learning: From Theory to Algorithms – Shalev-Shwartz ve Ben-David](https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/): :numref:`sec_mdl-generalization-bounds` içinde olduğu gibi düzgün yakınsama, Rademacher karmaşıklığı ve marj sınırlarını türetir; yazarlar ücretsiz bir PDF sunar.

<!--en:51311a3d-->
**Dersler ve video kayıtları**

<!--en:92bc4104-->
- [Statistics 110: Probability – Harvard (Blitzstein)](https://stat110.hsites.harvard.edu/): :numref:`sec_mdl-random_variables` ve :numref:`sec_mdl-distributions` için ders videoları, ödev setleri ve çözümlü 250'den fazla alıştırma sorusu sunar.

<!--en:7a737a10-->
- [Stat 110 lecture videos – YouTube](https://stat110.hsites.harvard.edu/youtube): olasılık, dağılımlar ve koşullama üzerine eksiksiz ders serisini içerir.

<!--en:613e8301-->
**Eğitim notları ve rehberler**

<!--en:ea2da4c6-->
- [Probability Theory Review – Stanford CS229 (Maleki ve Do)](https://cs229.stanford.edu/section/cs229-prob.pdf): makine öğrenmesi için rastgele değişkenleri, beklentiyi, varyansı, Gauss dağılımlarını ve çok değişkenli olasılığı gözden geçirerek :numref:`sec_mdl-random_variables` için özlü bir yardımcı kaynak görevi görür.

<!--en:30918443-->
[Tartışmalar](https://d2l.discourse.group/t/36864)
