<!--en:7902ddfd-->
# İleri Okuma

<!--en:cb8b64be-->
Bu bölümün ana kısımları, temiz biçimde ispatlayabildiğimiz ve küçük örnekler üzerinde sınayabildiğimiz sonuçlara bağlı kalır. Aşağıdaki her kısa not, ilgili bölümün bıraktığı yerden devam ederek ana akışa girmeyen komşu fikirleri ele alır. Vaktiniz kısıtlıysa günlük uygulamada en doğrudan karşımıza çıkan üç konuyla başlayın: model kalibrasyonu, ölçekleme yasalarındaki indirgenemez kayıp sabiti ve karşılıklı bilgi tahmin edicilerinin yanlılık-varyans ödünleşimi. Geri-bit kodlaması da salt fikrin kendisi son derece zekice olduğu için okunmaya değerdir. Kanal kapasitesi ve bilgi geometrisi ise rahatlıkla sonraya bırakılabilir; kitabın ilerleyen hiçbir kısmı bu sayfaya dayanmaz.

<!--en:198fec87-->
## Entropi ve Kayıplar

<!--en:50387741-->
### Eğitim Sonrası Kalibrasyon

<!--en:b874e174-->
İlke olarak anakütle log-kaybını en küçüklemek, kendiliğinden kalibre olmuş gerçek koşullu sınıf olasılıklarını geri kazandırır (:numref:`subsec_mdl-irreducible-loss`). Ne var ki eğitilmiş sinir ağları nadiren bu optimumda durur. :citet:`Guo.Pleiss.Sun.Weinberger.2017` çalışmasının ünlü gözlemine göre modern ağlar belirli bir yönde hata yapma eğilimindedir: aşırı özgüvenlidirler. One-hot eğitim etiketleri bunun başlıca sorumlularından biridir. Kazanan logiti diğerlerinin sonsuz ölçüde önüne geçirmeyi ödüllendirdikleri için (:numref:`sec_mdl-information_theory`), bir ağ eğitim kümesini kusursuz sınıflandırdığı andan itibaren kaybı düşürmeye devam etmesinin tek yolu logitlerini birbirinden giderek daha fazla uzaklaştırmaktır. Eğitimin ilerleyen aşamalarında aynı yazarlar, ayrılmış küme sınıflandırma hatası sabit kalırken ayrılmış küme log-kaybının tırmanmaya başladığını gözlemler: ağ kararlarına değil, olasılık tahminlerine aşırı öğrenme yapıyordur. Sıcaklık ölçeklemesi (:numref:`sec_classification`), ayrılmış bir doğrulama kümesi üzerinde uydurulan tek bir skalerle bu sorunun büyük bölümünü giderir. Bu parametre, damıtmada kullanılan sıcaklık parametresinin aşırı özgüvenli tahminleri yumuşatmak üzere yeniden görevlendirilmiş halidir.

<!--en:231481ef-->
Böyle bir sonradan yeniden kalibrasyon ne kadar ileri gidebilir? Modelin $\mathbf{q}$ olasılık vektörünü ürettiği tüm girdiler arasındaki gerçek deneysel sınıf frekanslarını $\bar{\mathbf{p}}(\mathbf{q})$ ile gösterelim. Her çapraz entropi bir entropi ile bir KL ıraksamasının toplamına ayrıştığından, bu özdeşliği tahmin edilen her $\mathbf{q}$ vektöründe koşullu olarak uygulamak ayrılmış küme log-kaybını iki parçaya ayırır:

<!--en:9284eb3f-->
İlk terim kalibrasyon bozukluğunu nat cinsinden ölçer: ancak ve ancak olaylar gerçekten modelin öngördüğü olasılıkların iddia ettiği sıklıkta gerçekleştiğinde sıfır olur. İkinci terim ise modelin tahminini bildikten sonra bile gerçek etiket hakkında geriye kalan belirsizliktir. Tahmin edilen olasılıkların sonradan yapılan herhangi bir yeniden eşlemesi ilk terimi sıfıra yaklaştırabilir, ancak ikinci terimi asla küçültemez. Sıcaklık ölçeklemesi bu tür yeniden eşlemelerin tek parametreli bir ailesidir; bu onu son derece yalın kılsa da tek bir skaler bazı sınıflarda aşırı özgüvenli, bazılarında ise düşük özgüvenli olan bir modeli düzeltemez. Daha genel olarak her uygun puanlama kuralı bir ıraksama terimi ile bir entropi terimine benzer biçimde ayrışır :cite:`Gneiting.Raftery.2007`.

<!--en:e798f114-->
### Referansa Göre Entropi

<!--en:dd615881-->
:numref:`subsec_mdl-differential-entropy` içinde diferansiyel entropinin tuhaf bir özelliğini görmüştük: birimleri metreden santimetreye çevirmek entropiyi $\ln 100$ kadar yukarı kaydırır. Buna karşılık bir KL ıraksaması yerinden oynamaz, çünkü oran içindeki her iki yoğunluk da aynı çarpanla yeniden ölçeklenir. Entropiyi bir $m$ referans yoğunluğuna göre ölçerek ve $-\int p \log(p/m)\,dx = -D_{\textrm{KL}}(p\|m)$ tanımlayarak ona da aynı koordinat değişmezliğini kazandırabiliriz. Alışılmış $h$ diferansiyel entropisi, seçtiğimiz birimde yalnızca $m = 1$ özel durumudur. Metre başına bir olan tekdüze yoğunluk ile santimetre başına bir olan tekdüze yoğunluk aynı ölçü olmadığından, söz konusu $\ln 100$ kayması aslında gizli bir referans değişimiydi. :citet:`Jaynes.1968` bu göreli biçimi giderek incelen ızgaralar üzerindeki ayrık entropilerin limiti olarak türetir; bu tanımla maksimum entropi ilkesi "kısıtların izin verdiği ölçüde referans ölçüye yakın kal" biçimindeki doğal ifadesine kavuşur. İşaret farkı dışında, bir değişimsel otokodlayıcıdaki KL cezası (:numref:`subsec_mdl-variational-bottleneck`), önsel dağılımın $m$ rolünü üstlendiği bu türden bir entropidir; gizil uzayın düzgün yeniden parametrelendirmeleri altında değişmez kalmasının nedeni de budur.

<!--en:0b7a4e8f-->
## Kodlar ve Sıkıştırma

<!--en:ee8c3a56-->
### Modelsiz Sıkıştırma

<!--en:ca28237f-->
:numref:`sec_mdl-coding-compression` içindeki her sıkıştırıcı bir sonraki sembolü tahmin etmek için açık bir olasılıksal modele dayanır. Lempel-Ziv ailesi bu gereksinimi tamamen ortadan kaldırır. LZ77 :cite:`Ziv.Lempel.1977` tekrarlanan her alt dizgiyi daha önceki bir geçişe işaret eden kısa bir göstericiyle değiştirirken, LZ78 :cite:`Ziv.Lempel.1978` dosyayı tararken anlık olarak bir ifadeler sözlüğü kurar. Çarpıcı biçimde her iki algoritma da *evrenseldir*: herhangi bir durağan ergodik kaynak için (kabaca, uzun vadeli istatistikleri tek bir uzun örneklemden anlaşılabilen bir kaynak için), kaynağa dair önceden hiçbir bilgi verilmese bile dosya büyüdükçe ortalama kod uzunlukları gerçek entropi hızına yaklaşır. Ne var ki pratikte bu limite yakınsama yavaştır. *The Time Machine* üzerinde (LZ77 ile Huffman kodlamasını birleştiren) `zlib` karakter başına $2.84$ bit kullanırken, her karakteri kendisinden önceki üç karakterden tahmin eden :numref:`subsec_mdl-lm-compressor` içindeki basit sayma modeli şimdiden $2.55$ düzeyine iner.

<!--en:7e225c8f-->
### Geri-Bit Kodlaması

<!--en:1bdf9c43-->
Değişimsel otokodlayıcı gibi bir gizil değişkenli model, :numref:`subsec_mdl-arithmetic-coding` içindeki aritmetik kodlayıcıyı doğrudan süremez. Kodlayıcı tam $p(x)$ marjinal olasılığına ihtiyaç duyarken, model bize yalnızca yaklaşık bir $q(z \mid x)$ sonsal dağılımından kurulan ve $\log p(x)$ üzerinde bir alt sınır olan ELBO değerini (:numref:`sec_mdl-latent-em-elbo`) verir. Şaşırtıcı biçimde bu alt sınır yine de ulaşılabilir bir dosya uzunluğuna karşılık gelir; bunun ardında zarif bir dualite yatar: sıkıştırılmış bir akışın kodunu çözmek matematiksel olarak örneklemeyle aynı şeydir. $q(z \mid x)$ için tasarlanmış bir kod çözücüye rastgele bitler beslerseniz yaklaşık $\log_2 1/q(z \mid x)$ bit tüketir ve $q$ dağılımından çekilmiş bir $z$ gizil örneği üretir.

<!--en:aedd0e83-->
*Geri-bit kodlaması* (bits-back coding) bu gözlemi uygulanabilir bir şemaya dönüştürür. Göndericinin elinde daha önceki veri noktalarını tutan sıkıştırılmış bir dosya bulunduğunu varsayalım; iyi bir sıkıştırma fazlalığı giderdiğinden bu dosyanın sonundaki bitler rastgele yazı-tura atışlarından ayırt edilemez görünür. Yeni bir $x$ veri noktasını kodlamak için gönderici dosyanın sonundan $\log_2 1/q(z \mid x)$ bit ödünç alır ve bunları $q(z \mid x)$ ile "çözerek" bir $z$ gizil değişkeni çeker. Ardından $x$ verisini $p(x \mid z)$ ile, $z$ değişkenini ise $p(z)$ önseliyle kodlayıp her ikisini dosyaya ekler. Alıcı $x$ verisini açmak için süreci tersine çevirir: önselden $z$ kodunu çözer, $p(x \mid z)$ üzerinden $x$ kodunu çözer ve sonra $q(z \mid x)$ kullanarak $z$ değişkenini *yeniden kodlar*; böylece ödünç alınan bitler tam olarak alındıkları yere geri konur. Toplamda dosya $\log_2 1/p(x \mid z) + \log_2 1/p(z)$ bit büyümüş ve $\log_2 1/q(z \mid x)$ bit küçülmüştür; dolayısıyla $q$ altındaki beklenen net büyümesi negatif ELBO değeridir. Alıcının göndericinin işlemlerini son giren ilk çıkar sırasıyla geri alması gerektiğinden, alttaki kodlayıcının bir yığıt gibi davranması gerekir. Geri-bit argümanının kendisi :citet:`Wallace.1990` ve :citet:`Hinton.Van-Camp.1993` çalışmalarına kadar uzanır; :citet:`Frey.Hinton.1997` ise kuyruk gibi davranan geleneksel aritmetik kodlamanın üzerine bu fikre dayalı ilk çalışan kodlayıcıyı kurmuştur. Asimetrik sayı sistemleri :cite:`Duda.2013` doğal olarak yığıt tabanlıdır ve :citet:`Townsend.Bird.Barber.2019` bunları kullanarak MNIST veri kümesini küçük bir değişimsel otokodlayıcıyla negatif ELBO değerinin hemen yakınındaki oranlarda sıkıştırmayı göstermiştir.

<!--en:71f3fe1f-->
### İki Parçalı Kodların Ötesinde Betimleme Uzunluğu

<!--en:90b82ad3-->
:numref:`subsec_mdl-mdl` içindeki iki parçalı kod, model parametrelerini seçilen bir hassasiyette açıkça kodlar; bu durum toplam betimleme uzunluğunu parametre uzayını ne kadar ince ayrıklaştırdığımıza duyarlı hale getirir. *Öngörüsel* (prequential) kod ise hiç parametre göndermekten kaçınır. Bunun yerine, tıpkı :numref:`subsec_mdl-lm-compressor` içindeki uyarlamalı sayma modelinde olduğu gibi her veri noktasını o ana dek görülen noktalara uydurulan modeli kullanarak kodlar; böylece modeli öğrenmenin maliyeti doğrudan veri kod uzunluğunun içine emilir. :citet:`Blier.Ollivier.2018` derin sinir ağlarının eğitim etiketlerini sıkıştırmak için öngörüsel kodlamayı kullanmış ve hem iki parçalı kodlardan hem de (ağ ağırlıklarına geri-bit kodlaması uygulayan) değişimsel kodlardan çok daha kısa kodlar elde etmiştir. Bu şekilde ölçüldüğünde aşırı parametreli bir ağ bile etiketlerini sıkıştırır. :citet:`Grunwald.2007` hem öngörüsel kodları hem de geriye dönük bakışla sınıftaki en iyi modele kıyasla en kötü durum pişmanlığını en küçükleyen kod olan normalleştirilmiş maksimum olabilirliği geliştirir. Bu sıkıştırma bakış açısını kuramsal uç noktasına taşımak, veriyi çıktı olarak üreten en kısa bilgisayar programının uzunluğu olan Kolmogorov karmaşıklığına götürür; bu kavram tüm bu fikirleri birleştirse de hesaplanamaz oluşuyla ünlüdür :cite:`Li.Vitanyi.2019`.

<!--en:aa0d5d2d-->
### Ölçekleme Yasasının Sabiti

<!--en:8c0f0f75-->
:numref:`sec_scaling-laws` içinde dil modellerinin birçok ölçekteki ayrılmış küme kaybı, bir $E$ sabiti ile biri parametre sayısıyla diğeri eğitim belirteci sayısıyla sönümlenen iki kuvvet yasası teriminin toplamı olarak modellenir :cite:`hoffmann2022training`. $E$ değerini doğal metnin gerçek entropisi olarak okumak caziptir ve en iyi durumda $E$ gerçekten de hiçbir beklenen kaybın altına düşemeyeceği taban olan belirteç başına entropi hızına (:numref:`subsec_mdl-entropy-rate`) karşılık gelir. Ne var ki pratikte $E$, entropi hızının doğrudan bir ölçümü değil, tamamı bu tabanın oldukça üzerinde kalan kayıplardan dışdeğerlemeyle elde edilmiş uydurulmuş bir regresyon sabitidir. :citet:`kaplan2020scaling` daha önceki çalışmasında benzer ölçekleme eğrilerini hiçbir toplamsal sabit olmadan uydurmuştu; kayıp entropi tabanının altına inemeyeceği için bu yaklaşıklık yeterince büyük ölçekte kaçınılmaz olarak bozulur. Ayrıca $E$ değerinin belirteç başına ölçüldüğünü unutmayın: farklı belirteçleyiciler altında uydurulan sabitler, her ikisi de bayt başına bit birimine dönüştürülmeden (:numref:`subsec_bits-per-byte`) doğrudan karşılaştırılamaz.

<!--en:91d5bbee-->
## Dağılımları Karşılaştırma

<!--en:41aa6e51-->
### Rényi Iraksamaları ve Mahremiyet

<!--en:e2855dc6-->
Rastgeleleştirilmiş bir algoritma tekrar tekrar çalıştırıldığında tek bir eğitim kaydı hakkında ne kadar bilgi sızdırır? Diferansiyel mahremiyet bu sızıntıyı, algoritmanın yalnızca o tek kayıtta farklılaşan iki veri kümesi üzerindeki çıktı dağılımları arasındaki bir ıraksama olarak biçimselleştirir. Diferansiyel mahremiyetli SGD her gradyan adımında gürültü eklediği ve binlerce yineleme boyunca çalıştığı için bağımsız adımlar boyunca temiz biçimde birleşen bir ıraksamaya ihtiyaç duyarız. $\alpha$ mertebeli Rényi ıraksaması :cite:`Renyi.1961`,

<!--en:09037f16-->
bu özelliğe sahiptir. Bir f-ıraksaması dışbükey fonksiyonunu toplamın içine uygularken burada logaritmanın toplamın *dışında* durduğuna dikkat edin. Toplam bağımsız koordinatlar üzerinde çarpanlarına ayrıldığından logaritma bu çarpımı bir toplama dönüştürür; böylece $D_\alpha$, tıpkı KL ıraksamasında olduğu gibi ve $\chi^2$ ya da toplam değişim uzaklığının aksine bağımsız adımlar boyunca doğrudan toplanır. Rényi diferansiyel mahremiyeti :cite:`Mironov.2017` tek bir gürültülü adım için $D_\alpha$ büyüklüğünü üstten sınırlar ve ardından bu sınırı tüm eğitim çalışması boyunca toplar. KL ıraksaması da adımlar boyunca toplansa da $\log(p(x)/q(x))$ log-yoğunluk oranını yalnızca ortalama anlamda denetler. $D_\alpha$ büyüklüğü $\alpha$ ile monoton arttığından ve $\alpha \to 1$ iken KL ıraksamasından $\alpha \to \infty$ iken en kötü durum log-oranına kadar aradeğerleme yaptığından, daha büyük bir $\alpha$ mertebesi seçmek nadir fakat yüksek sızıntılı çıktılara karşı da koruma sağlar. :citet:`Van-Erven.Harremoes.2014` bu limitlerin ve eşitsizliklerin kapsamlı bir dökümünü sunar; ayrıca :numref:`sec_mdl-divergences-distances` içindeki Alıştırma :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl` (d) şıkkı $D_\alpha$ büyüklüğünü $\alpha$-ıraksamalarına bağlar.

<!--en:61740827-->
### Bilgi Geometrisi

<!--en:ca692b58-->
:numref:`sec_mdl-divergences-distances` içinde hızlı bir Taylor açılımı, $q_{\boldsymbol\theta + \mathbf{h}}$ ile $q_{\boldsymbol\theta}$ arasındaki her düzgün f-ıraksamasının ikinci mertebede Fisher bilgi matrisi cinsinden $\tfrac12 f''(1)\, \mathbf{h}^\top \mathbf{I}(\boldsymbol\theta)\, \mathbf{h}$ karesel formuna indirgendiğini göstermişti. Bu cebirsel bir rastlantı gibi görünebilir, ancak Chentsov teoremi sonucun başka türlü olamayacağını ortaya koyar. Pozitif tanımlı bir karesel form her sonsuz küçük $\mathbf{h}$ adımına bir uzunluk atayarak dağılımlar uzayını bir Riemann manifolduna dönüştürür (:numref:`sec_mdl-what-is-a-divergence` içindeki metrikler iki dağılım arasındaki küresel uzaklıkları ölçerken bu yapı yerel adımları ölçer). Sonlu kümeler üzerindeki dağılımlar için Chentsov, ham veri yeterli bir istatistikle değiştirildiğinde değişmez kalan *tek* Riemann metriğinin pozitif bir sabit çarpan farkıyla Fisher bilgisi olduğunu ispatlamıştır :cite:`Cencov.1982`. Her f-ıraksaması bu değişmezliği paylaşır: veri $\boldsymbol\theta$ bilinmeden yeterli bir istatistikten yeniden örneklenebildiği için :numref:`subsec_mdl-f-div-data-processing` içindeki veri işleme eşitsizliği her iki yönde de uygulanır ve eşitliği zorunlu kılar. Sonuç olarak herhangi bir düzgün f-ıraksamasının yerel karesel yaklaşıklığı Fisher bilgisinin bir katı olmak zorundadır. Uzunluğu bu geometride ölçülen gradyan adımları atmak, K-FAC yönteminin katman başına bir Kronecker çarpımıyla yaklaşıkladığı doğal gradyanı (:numref:`subsec_mdl-preconditioning-ladder`) verir; :numref:`sec_ppo` içindeki KL güven bölgesi de ikinci mertebede tam olarak bu metrikteki bir yuvarlaktır. :citet:`Amari.2016` bu geometrik bakış açısını eksiksiz biçimde geliştirerek maksimum olabilirliğin ve EM algoritmasının her iki adımının (:numref:`sec_mdl-latent-em-elbo`) dik izdüşümler olarak nasıl anlaşılabileceğini gösterir.

<!--en:e66547a1-->
### Sinkhorn Iraksamaları ve Dilimlenmiş Wasserstein

<!--en:ae9603d6-->
Bir optimal taşıma uzaklığını yüksek boyutlu mini yığınlar üzerinde uygulanabilir bir kayıp fonksiyonuna dönüştürmek iki engelle karşılaşır: hesaplama maliyeti ve istatistiksel yanlılık. Entropik düzenlileştirme (:numref:`subsec_mdl-sinkhorn`) hesaplama sorununu çözer, ancak ince bir yanlılık doğurur: bir dağılımdan kendisine olan düzenlileştirilmiş taşıma maliyeti kesinlikle sıfırdan farklıdır, bu yüzden onu en küçüklemek üzere eğitilen bir model veriden daha dar bir dağılıma doğru büzülme eğilimi gösterir. :numref:`sec_mdl-test-functions-transport` içindeki Alıştırma :exref:`ex_mdl-divergences-distances-sinkhorn-divergences` kapsamında incelenen Sinkhorn ıraksaması, iki öz-taşıma maliyetinin ortalamasını çıkararak bu sorunu giderir. Bu alıştırmanın ötesinde, onu güvenilir bir eğitim amacı kılan teorem yer alır: sınırlı bir tanım kümesinde taban maliyet olarak Öklid uzaklığı veya karesi kullanıldığında Sinkhorn ıraksaması negatif değildir, ancak ve ancak iki dağılım çakıştığında sıfıra eşittir ve ancak ve ancak model dağılımda veriye yakınsadığında sıfıra yakınsar :cite:`Feydy.Sejourne.Vialard.ea.2019`.

<!--en:04881087-->
*Dilimlenmiş* (sliced) Wasserstein uzaklığı ise bambaşka bir yol izler. Yüksek boyutlu iki örneklemi tek boyutlu bir doğru üzerine izdüşürürsek optimal taşıma yalnızca izdüşürülmüş değerleri sıralamaya indirgenir (:numref:`sec_mdl-optimal-transport`). Bu tek boyutlu maliyetin çok sayıda rastgele yön üzerinden ortalamasını almak dilimlenmiş Wasserstein uzaklığını üretir :cite:`Bonneel.Rabin.Peyre.ea.2015`. Yüksek boyutlardaki pürüz, rastgele bir yönün iki dağılımın gerçekten farklılaştığı alt uzayla nadiren hizalanmasıdır. Bunu aşmak için :citet:`Deshpande.Zhang.Schwing.2018` bilgilendirici öznitelikler çıkarmak üzere bir ayırt edici eğitir ve dilimlenmiş Wasserstein uzaklığını ham pikseller yerine öğrenilen bu öznitelik uzayında hesaplar.

<!--en:1f2dd48b-->
### Wasserstein GAN Modellerinde Lipschitz Eleştirmenler

<!--en:295af25a-->
:numref:`sec_mdl-optimal-transport` içindeki Kantorovich-Rubinstein dual problemi 1-Lipschitz fonksiyonlar üzerinde optimizasyon yapar; sıradan bir sinir ağı bu kısıtı kendiliğinden sağlamaz. :numref:`sec_gan_objectives` bu kısıtı dayatmanın üç temel yolunu (ağırlık kırpma, spektral normalleştirme ve gradyan cezaları) karşılaştırırken, :numref:`sec_gan_convergence` gradyan cezalarını ayrıntılı olarak inceler. Özellikle :citet:`Gulrajani.Ahmed.Arjovsky.ea.2017` çalışmasında önerilen ceza, gerçek ve üretilmiş örnekler arasında aradeğerlenen rastgele noktalarda eleştirmenin gradyan normunu bire doğru iter; bu yaklaşım, optimal bir eleştirmenin eşleşen noktaları birleştiren taşıma ışınları boyunca birim eğime sahip olduğu geometrik gerçeğini yansıtır (:numref:`sec_mdl-test-functions-transport` içindeki Alıştırma :exref:`ex_mdl-test-functions-transport-optimal-critics` (d) şıkkı).

<!--en:7f1cebf5-->
### Stein Değişimsel Gradyan İnişi

<!--en:bb75a17e-->
Yalnızca $s_Q$ skoru aracılığıyla bilinen bir $Q$ dağılımından örnek çekmek normalde uzun bir stokastik rastgele yürüyüş çalıştırmayı gerektirir (:numref:`sec_mdl-scores`). :numref:`sec_mdl-ksd` içinde çekirdek Stein uyuşmazlığının bir $P$ örneklem dağılımının böyle bir $Q$ modelinden ne kadar uzakta durduğunu ölçtüğünü görmüştük. Stein değişimsel gradyan inişi :cite:`Liu.Wang.2016` bu uyuşmazlığı, bir parçacık kümesini etkin biçimde $Q$ dağılımına doğru taşıyan deterministik bir algoritmaya dönüştürür. $P$ dağılımlı herhangi bir başlangıç nokta bulutundan yola çıkarak her $y$ parçacığı aşağıdaki hız alanı boyunca küçük adımlarla hareket eder:

<!--en:c2cab908-->
Beklenti içindeki iki terim birbirini tamamlayan roller üstlenir. İlki, $y$ yakınındaki skorların çekirdek ağırlıklı ortalamasıdır ve parçacıkları daha yüksek olasılık yoğunluklu bölgelere doğru yokuş yukarı yönlendirir. İkincisi ise $y$ parçacığını komşularından uzağa iten itici bir kuvvettir ve Langevin dinamiğindeki rastgele gürültünün rolünü devralır; bu terim olmasaydı tüm parçacıklar tek bir moda çökerdi. :numref:`sec_mdl-ksd` içindeki doğurucu çekirdek Hilbert uzayının birim yuvarına normalleştirildiğinde bu hız alanı $D_{\textrm{KL}}(P\|Q)$ için en dik iniş yönüdür ve KL ıraksamasını $\|v\| = \mathrm{KSD}(P, Q)$ hızıyla azaltır. Dikkat çekici biçimde aynı Stein operatörü hem uyum iyiliği testi hem de parçacık taşıma kuralı olarak görev yapar. Parçacıklar yine çok sayıda küçük adım gerektirse de güncellemelerin deterministik olması ve parçacıkların işbirliği içinde yayılması, bu yöntemi özgün makaledeki küçük bir sinir ağının ağırlıkları gibi bir sonsal dağılımı yalnızca birkaç düzine parçacıkla yaklaşıklamak için son derece elverişli kılar.

<!--en:0e8ee723-->
## Karşılıklı Bilgi

<!--en:c8b9966a-->
### Kapasiteye Yaklaşan Kodlar

<!--en:5b7fc8fe-->
Shannon'ın kanal kodlama teoremi (:numref:`subsec_mdl-channel-capacity`), kanal kapasitesinin altındaki her hızda güvenilir iletişimin mümkün olduğunu garanti eder; ancak ispatı, kod çözümü üstel zaman alan rastgele kod kitaplarına dayanır. Bu varlık teoremi ile pratik donanım arasındaki boşluğu kapatmak on yıllar almıştır. Seyrek bir çarpan çizgesi boyunca mesaj iletimiyle verimli biçimde çözülen düşük yoğunluklu eşlik denetimi (LDPC) kodları pratikte kapasiteye çarpıcı ölçüde yaklaşır :cite:`Richardson.Urbanke.2008`. Kutupsal kodlar :cite:`Arikan.2009` ise bir adım daha ileri gider: $n$ blok uzunluğu için hem kodlaması hem de kod çözümü $O(n \log n)$ işlemde çalışan, simetrik ikili girdili kanallarda kapasiteye ulaştığı kanıtlanmış ilk açık kod ailesidir. Modern 5G kablosuz iletişim standartları her iki aileyi de kullanır.

<!--en:4cf7227a-->
### Öğrenilmiş Kayıplı Sıkıştırma

<!--en:3a5bd207-->
:numref:`subsec_mdl-rate-distortion` içinde bir Gauss kaynağı için tam hız-bozulma eğrisini türetmiştik. Doğal fotoğraflar için kapalı formlu bir hız-bozulma fonksiyonu bilinmez; bu nedenle öğrenilmiş her görüntü çözücü-kodlayıcısı, bilinmeyen bu sınırın biraz üzerinde pratik bir çalışma noktasını temsil eder. :citet:`Balle.Laparra.Simoncelli.2017` üç bileşeni birlikte eğitir: bir kodlayıcı, bir kod çözücü ve nicemlenmiş gizil temsil üzerinde öğrenilmiş bir olasılık dağılımı tanımlayan bir *entropi modeli*. Yuvarlama işleminin gradyanı hemen her yerde sıfır olduğundan, eğitim sırasında nicemlemeyi toplamsal tekdüze gürültüyle değiştirirler. Amaç fonksiyonları $R + \lambda D$ toplamını en küçükler; burada $R$ hızı entropi modeli altında gizil temsilin aritmetik kodlama uzunluğu (:numref:`sec_mdl-coding-compression`), $D$ ise kodu çözülen görüntünün yeniden yapılandırma bozulmasıdır; $\lambda$ değerini değiştirmek $-\lambda$ eğimli noktayı seçerek çözücü-kodlayıcının hız-bozulma eğrisini tarar. Devam çalışmasında :citet:`Balle.Minnen.Singh.ea.2018`, entropi modelini *üst önsel* (hyperprior) adı verilen daha küçük ikinci bir gizil değişkene koşullandırır; bu yapı görüntü karmaşıklığındaki uzamsal değişimleri yakalayarak aynı görsel kalitede bit hızını önemli ölçüde düşürür.

<!--en:4071a501-->
## Karşılıklı Bilgi Tahmini

<!--en:9164835c-->
### Üst Sınırlar

<!--en:d22a5b6d-->
:numref:`sec_mdl-mi-estimation` içinde geliştirilen her değişimsel tahmin edici karşılıklı bilgi üzerinde bir *alt* sınırdır. Bu özellik paylaşılan bilgiyi en büyüklemek istediğinizde yararlıdır; ancak öğrenilmiş bir temsilin atması gereken hassas veya korunan bir öznitelik hakkında *az* bilgi tuttuğunu belgeleyemez. Gerçek bir üst sınır elde etmek, stokastik bir kodlayıcının sağladığı $p(z \mid x)$ koşullu yoğunluğuna erişim gerektirir. Değişimsel bilgi darboğazı (:numref:`subsec_mdl-variational-bottleneck`), sabit bir $r(z)$ marjinal yaklaşıklığı kullanan böyle bir üst sınırdır. Karşıtsal log-oran üst sınırı ya da kısaca CLUB :cite:`Cheng.Hao.Dai.ea.2020`, $r(z)$ gereksinimini tamamen ortadan kaldırır: bir mini yığındaki eşleşen çiftler üzerinden $\log p(z \mid x)$ ortalamasını alır ve eşleşmeyen çiftler üzerindeki ortalamayı bundan çıkarır. $p(z \mid x)$ gerçek kodlayıcı yoğunluğu olduğunda CLUB beklentide bir üst sınırdır. Ne var ki bir temsil ile korunan bir öznitelik arasında analitik bir koşullu yoğunluk bulunmadığından bunun yerine bir sinir ağı uydurmak gerekir. Bu durumda üst sınır yalnızca uydurulan koşullu dağılımın KL ıraksaması bakımından marjinallerin çarpımından ziyade gerçek bileşik dağılıma daha yakın olması halinde geçerlidir; bu ise en başta elimizde olmayan yoğunluk bilinmeden doğrulanamayacak bir koşuldur.

<!--en:5c8575b1-->
### Sınırların Yanlılığı ve Varyansı

<!--en:c8d02af2-->
Tam optimal eleştirmen verildiğinde bile değişimsel sınırlar keskin bir ödünleşimle karşı karşıyadır: NWJ ortalama anlamda yansızdır ama yüksek varyanstan muzdariptir, buna karşılık InfoNCE düşük varyanslıdır fakat $\log N$ ile üstten sınırlıdır (:numref:`subsec_mdl-exact-critics`). :citet:`Poole.Oord.Alemi.ea.2019` iki sınır arasında düzgün biçimde aradeğerleme yapan tek bir karıştırma parametresi tanımlayarak bu ödünleşim üzerinde ayar yapmanıza olanak tanır. Daha da kötüsü, :citet:`Song.Ermon.2020b` varyans patlamasının tek bir amaç fonksiyonunun yan ürünü değil, temel bir engel olduğunu ispatlar: hem NWJ hem de Donsker-Varadhan sınırları için tahmin edici varyansı, tam eleştirmenle bile gerçek karşılıklı bilgiyle birlikte üstel olarak büyür. Önerdikleri çözüm eleştirmenin yoğunluk oranını kırparak yanlılık ekleme pahasına varyansı dizginler. Kısacası mevcut her çare hatayı ortadan kaldırmak yerine varyans ile yanlılık arasında kaydırır.

<!--en:6ab2338b-->
Gerçek verilerde doğru karşılıklı bilgi nadiren bilindiğinden, aynı yazarlar bilinen bir yanıt gerektirmeyen iç tutarlılık kontrolleri önerir: güvenilir bir tahmin edici, değişkenlerden birine o değişkenin deterministik bir fonksiyonu eklendiğinde değişmemeli ve tek bir $(X, Y)$ çifti kendisinin bağımsız iki kopyasıyla değiştirildiğinde iki katına çıkmalıdır. Değerlendirdikleri standart tahmin ediciler görüntü veri kümeleri üzerinde bu temel testlerde başarısız olur. Pratik bir kural olarak, birkaç nat düzeyinde raporlanan bir karşılıklı bilgi tahminini her zaman yığın büyüklüğünün logaritmasıyla karşılaştırın ve kendi veriniz üzerinde bu tutarlılık testlerinden geçtiğini doğrulamadan bir tahmin ediciye güvenmeyin.

<!--en:161096d4-->
### Gürültülü Ağlar ve Darboğaz Bakışı

<!--en:9cf578d6-->
:numref:`subsec_mdl-compression-debate` içindeki sıkıştırma tartışması, :citet:`Tishby.Zaslavsky.2015` çalışmasının bir sinir ağındaki her katmanı, verilen bir $I(X; Z)$ değeri için ulaşılabilir en yüksek $I(Y; Z)$ değerini izleyen bilgi darboğazı sınırına (:numref:`sec_mdl-information-bottleneck`) karşı çizmeyi önermesiyle başlamıştır. Ancak söz konusu alt bölümde gördüğümüz gibi bu fikir matematiksel bir engele takılır: sürekli girdilerle beslenen deterministik bir ağda $I(X; Z)$ biçimsel olarak sonsuzdur ve izlenecek sonlu bir sıkıştırma eğrisi bırakmaz. :citet:`Goldfeld.Berg.Greenewald.ea.2019` gizli aktivasyonlara küçük Gauss gürültüsü ekleyerek $I(X; Z)$ değerini sonlu hale getirir ve soruyu iyi tanımlı kılar. Bu gürültülü model altında $I(X; Z)$ eğitim sırasında gerçekten azalabilir; yazarlar bu düşüşü aynı sınıftan gelen gizli temsiller birbirine yaklaştıkça ortaya çıkan geometrik kümelenmeye bağlar. Onlara göre deterministik ağlar üzerinde kutulama yoluyla yapılan daha önceki karşılıklı bilgi tahminlerinin en başından beri yakaladığı şey gerçekte bu kümelenmedir.

<!--en:e8db4f80-->
## Genel Bilgi Teorisi Kaynakları

<!--en:f3e47eb0-->
**Kitaplar**

<!--en:5d2dbe48-->
- [Elements of Information Theory – Cover ve Thomas](https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X): entropiyi, KL ıraksamasını (burada göreli entropi olarak adlandırılır), karşılıklı bilgiyi ve bunların zincir kurallarını temel ilkelerden başlayarak kaynak kodlaması, kanal kapasitesi ve hız-bozulma teorisiyle birlikte geliştiren klasik lisansüstü başvuru kaynağı; :numref:`sec_mdl-information_theory`, :numref:`sec_mdl-coding-compression` ve :numref:`sec_mdl-mutual-information` içeriğine eşlik eder.

<!--en:1c9c53df-->
- [Information Theory, Inference, and Learning Algorithms – David MacKay](https://www.inference.org.uk/mackay/itila/): çevrim içi olarak ücretsiz erişilebilir; bilgi teorisi ile makine öğrenmesini baştan sona bir arada örer ve :numref:`sec_mdl-coding-compression` içeriğine eşlik eden sembol kodları ile (aritmetik kodlama dahil) akış kodları bölümlerini içerir.

<!--en:1fa9ddc6-->
- [Information Theory: From Coding to Learning – Polyanskiy ve Wu](https://www.cambridge.org/9781108832908): istatistik ve makine öğrenmesine yönelik modern bir lisansüstü ders kitabı; f-ıraksamaları, değişimsel gösterimler ve veri işleme konuları :numref:`sec_mdl-divergences-distances` ile :numref:`sec_mdl-mutual-information` içeriğine eşlik eder; kitabın içinden doğduğu [MIT 6.441 ders notları](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/pages/lecture-notes/) ücretsiz erişime açıktır.

<!--en:4940a6ad-->
- [Computational Optimal Transport – Peyré ve Cuturi](https://optimaltransport.github.io/book/): veri bilimi için Wasserstein uzaklıklarını, entropik düzenlileştirmeyi ve Sinkhorn yinelemelerini ele alarak :numref:`sec_mdl-test-functions-transport` içeriğinin taşıma yarısını destekler; tam metin ayrıca [arXiv](https://arxiv.org/abs/1803.00567) üzerinde mevcuttur.

<!--en:ae356d1b-->
- [The Minimum Description Length Principle – Peter Grünwald](https://mitpress.mit.edu/9780262072816/the-minimum-description-length-principle/): istatistiksel öğrenmeyi iki parçalı ve evrensel kodlar aracılığıyla veri sıkıştırma olarak geliştirir ve :numref:`subsec_mdl-mdl` konusunu genişletir; temel fikirler ayrıca [ücretsiz erişilebilir bir öğretici yazıda](https://arxiv.org/abs/math/0406077) sunulmuştur.

<!--en:b4a79945-->
**Dersler, öğreticiler ve yazılımlar**

<!--en:912d6a39-->
- [Stanford EE376A Information Theory – Tsachy Weissman](https://web.stanford.edu/class/ee376a/): entropi, önek kodları ve tipik kümeleri kapsayan, öğrenciler tarafından tutulmuş herkese açık [ders notları](https://web.stanford.edu/class/ee376a/files/scribes/lecture_notes.pdf) bulunan anlaşılır bir ders; :numref:`sec_mdl-information_theory` ve :numref:`sec_mdl-coding-compression` konularına eşlik eder.

<!--en:268070ac-->
- [Visual Information Theory – Christopher Olah](https://colah.github.io/posts/2015-09-Visual-Information/): kod sözcüğü uzunluklarından başlayarak entropi, çapraz entropi ve karşılıklı bilgiye uzanan sezgisel bir görsel giriş; :numref:`sec_mdl-information_theory`, :numref:`sec_mdl-coding-compression` ve :numref:`sec_mdl-mutual-information` konularına eşlik eder.

<!--en:ce625855-->
- [From GAN to WGAN – Lilian Weng](https://lilianweng.github.io/posts/2017-08-20-gan/): üretici modeller için KL, Jensen-Shannon ve Wasserstein kayıplarını karşılaştıran, :numref:`sec_mdl-divergences-distances` ve :numref:`sec_mdl-test-functions-transport` ile paralel ilerleyen duru bir inceleme.

<!--en:bc259aa4-->
- [POT: Python Optimal Transport – Flamary vd.](https://pythonot.github.io/): hem tam optimal taşıma hem de entropik düzenlileştirmeli Sinkhorn yinelemeleri için çözücüler sunan açık kaynaklı bir Python kütüphanesi; kendi veri kümeleriniz üzerinde :numref:`sec_mdl-optimal-transport` içindeki uzaklıkları hesaplamak için kullanışlıdır.

<!--en:13e6eab6-->
- [Generative Modeling by Estimating Gradients of the Data Distribution – Yang Song](https://yang-song.net/blog/2021/score/): örnekleme ve difüzyon modellerine geçmeden önce skor fonksiyonlarının neden normalleştirme sabitlerinden kaçındığını ve skor eşleştirmenin bunları veriye nasıl uydurduğunu (:numref:`sec_mdl-scores` kapsamını) açıklayan anlaşılır bir öğretici yazı.

<!--en:d63f4e40-->
**Kurucu makaleler**

<!--en:ab57dafd-->
- [Language Modeling Is Compression – Delétang vd.](https://arxiv.org/abs/2309.10668): bir aritmetik kodlayıcıyı dil modelinin sonraki belirteç olasılıklarıyla eşleştirir; tam olarak :numref:`subsec_mdl-lm-compressor` içinde gösterilen fikirdir.

<!--en:6a1067d6-->
- [f-GAN: Training Generative Neural Samplers using Variational Divergence Minimization – Nowozin vd.](https://arxiv.org/abs/1606.00709): :numref:`sec_mdl-f-gan-dual` içinde türetildiği üzere her f-ıraksamasının kendi Fenchel eşleniği alt sınırı üzerinden çekişmeli bir eğitim amacı verdiğini gösterir.

<!--en:ebed8555-->
- [A Kernel Two-Sample Test – Gretton vd.](https://jmlr.org/papers/v13/gretton12a.html): :numref:`sec_mdl-ipm-mmd` içindeki maksimum ortalama uyuşmazlığı, yansız iki örneklem tahmin edicisini ve ortaya çıkan hipotez testini tanıtır.

<!--en:ac6b4748-->
- [Wasserstein GAN – Arjovsky vd.](https://arxiv.org/abs/1701.07875): destek kümeleri örtüşmediğinde bile gradyanların bilgilendirici kalması için Jensen-Shannon ıraksamasını Wasserstein-1 uzaklığıyla değiştirir; :numref:`sec_mdl-optimal-transport` konusuna eşlik eder.

<!--en:d6f3fa17-->
- [Estimation of Non-Normalized Statistical Models by Score Matching – Aapo Hyvärinen](https://jmlr.org/papers/v6/hyvarinen05a.html): log-yoğunluğun gradyanını verinin gradyanıyla eşleştirip bilinmeyen veri skorunu kısmi integrasyonla eleyerek normalleştirilmemiş modelleri uydurur; bunlar :numref:`sec_mdl-scores` içindeki iki temel adımdır.

<!--en:58989f40-->
- [A Kernelized Stein Discrepancy for Goodness-of-fit Tests – Liu, Lee ve Jordan](https://proceedings.mlr.press/v48/liub16.html): :numref:`sec_mdl-ksd` içinde sunulduğu üzere ikili çekirdek değerlendirmeleri kullanarak bir örneklemin yalnızca skoru aracılığıyla bilinen bir modelden gelip gelmediğini sınar.

<!--en:9c21094d-->
- [The Information Bottleneck Method – Tishby, Pereira ve Bialek](https://arxiv.org/abs/physics/0004057): $Y$ hakkındaki bilgiyi korurken $X$ değişkenini sıkıştırma problemini biçimselleştirir; :numref:`sec_mdl-information-bottleneck` içinde incelenen çerçevedir.

<!--en:a3fdafab-->
- [Estimating Mutual Information – Kraskov, Stögbauer ve Grassberger](https://arxiv.org/abs/cond-mat/0305641): sürekli değişkenlerin karşılıklı bilgisini en yakın komşu uzaklıklarından tahmin eder; scikit-learn kütüphanesindeki [`mutual_info_regression`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_regression.html) fonksiyonunun üzerine kurulduğu :numref:`subsec_mdl-ksg` tahmin edicisidir.

<!--en:9fed735f-->
- [On Variational Bounds of Mutual Information – Poole vd.](https://arxiv.org/abs/1905.06922): Barber-Agakov, Donsker-Varadhan, NWJ ve InfoNCE sınırlarını tek bir çerçevede birleştirir ve yanlılık-varyans ödünleşimlerini çözümler; :numref:`sec_mdl-mi-variational-bounds` konusuna eşlik eder.

<!--en:e06d1664-->
- [Representation Learning with Contrastive Predictive Coding – van den Oord vd.](https://arxiv.org/abs/1807.03748): :numref:`sec_mdl-infonce` içinde geliştirildiği üzere özgözetimli temsil öğrenmesi için karşılıklı bilgi üzerinde bir alt sınır olarak InfoNCE kaybını tanıtır.

<!--en:e67f7d89-->
[Tartışmalar](https://d2l.discourse.group/t/36867)
