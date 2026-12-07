<!--en:aa79663f-->
# Düzgün Yakınsama ve Genelleme

<!--en:5367ada9-->
Önceki bölüm veriden hesaplanan bir ortalamaya nasıl hata çubuğu konulacağını gösterdi. Ayrılmış 10 000 görüntü üzerinde değerlendirilen bir sınıflandırıcının gerçek hatası, %95 güvenle test hatasının yaklaşık 1.4 yüzde puanı komşuluğundadır. Bu güvence gözden kaçması kolay bir koşula dayanır: sınıflandırıcı, test görüntüleri çekilmeden *önce* sabitlenmiş olmalıdır. Uygulamada nadiren bu biçimde çalışırız. Pek çok yapılandırma eğitir, doğrulama puanlarını inceler ve en iyisini tutarız. Bildirdiğimiz puan bir yarışmanın kazananına aittir ve kazanan kısmen örneklem üzerinde şansı en yaver giden yapılandırmadır.

<!--en:e3a4c85d-->
:numref:`chap_classification_generalization` bu problemi Vapnik ve Chervonenkis tarafından önerilen çözümle birlikte tanıttı :cite:`Vapnik.Chervonenkis.1971`: öğrenicinin seçtiği fonksiyon hangisi olursa olsun kendiliğinden kapsaması için her aday fonksiyon için aynı anda geçerli olan bir güvence talep edin. Aday listesi sonlu olduğunda sınır yalnızca aday sayısının logaritmasıyla genişler. Burada sonlu sınıfa ilişkin bu sonucu kısaca hatırlatıyor ve seçilebilecek ne kadar büyük bir şans payı olduğunu gösteren somut bir deneyle eşleştiriyoruz: 1000 adil paranın her birini 100 kez atın ve en çok tura gelen parayı tutun. Bu para kaç tura gösterir?

<!--en:54d68adb-->
Bununla birlikte bu bölümün kalbi gerçekte eğittiğimiz sonsuz fonksiyon sınıflarıdır. Bunlar için daha yeni bir fikir, bir sınıfın zenginliğini salt yazı tura gürültüsünden oluşan etiketlere ne kadar iyi uyum sağlayabildiğiyle, yani *Rademacher karmaşıklığı* ile ölçer. Bu ölçüt doğrusal bir modelin kapasitesinin neden parametre sayısından ziyade ağırlık normuna bağlı olduğunu açıklar ve aynı zamanda düzgün yakınsamanın nerede sınırına dayandığını ortaya koyar: ana metindeki derin ağlar gibi rastgele etiketlere uyum sağlayacak kadar esnek modellerde. Son kısımda :numref:`subsec_double_descent` içindeki çift iniş deneyine, düzeneğin her parçasını kapalı formda hesaplayabileceğimiz kadar yalın bir model üzerinde yeniden dönüyoruz.

<!--en:0024ab22-->
## Düzgün Yakınsama

<!--en:0d42aa0c-->
Sabit bir modeli test kümesi üzerinde değerlendirmek ile bir öğrenici eğitmek birbirinden yalnızca iki olayın sırasıyla ayrılır: fonksiyonu seçmek ve örneklemi çekmek. Burada bu sırayı tersine çevirmenin puanı ne kadar çarpıttığını ve seçim örnekleme bağlı hale geldiğinde ne kadar ek veriye ihtiyaç duyduğumuzu ölçüyoruz.

<!--en:e2cfd7e7-->
### Çok Sayıda Paranın En İyisi

<!--en:60c5decf-->
Önce tek fonksiyona ilişkin güvenceyi bu bölüm boyunca kullanacağımız gösterimle ifade edelim. Bir $S=\{(\mathbf x_1,y_1),\ldots,(\mathbf x_n,y_n)\}$ örneklemi bilinmeyen bir dağılımdan yapılan $n$ bağımsız çekilişten oluşur ve $[0,1]$ aralığında değer alan bir $\ell$ kaybı (örneğin hata durumunda $1$, aksi halde $0$ olan 0-1 kaybı) her tahmini puanlar.

<!--en:43122124-->
Bir $f$ fonksiyonunun *ampirik riski* örneklem üzerindeki ortalama kaybı olan $\hat R(f)=\frac1n\sum_{i=1}^n\ell(f(\mathbf x_i),y_i)$ iken, *riski* yeni bir çekiliş üzerindeki beklenen kaybı olan $R(f)=\mathbb{E}[\ell(f(\mathbf x),y)]$ değeridir. (0-1 kaybı için bunlar ana metindeki $\epsilon_\mathcal{S}(f)$ ampirik hatası ve $\epsilon(f)$ anakütle hatasıdır.) $f$, $S$ çekilmeden önce sabitlendiğinde $\hat R(f)$, $[0,1]$ aralığında ortalaması $R(f)$ olan $n$ bağımsız terimin ortalamasıdır. Dolayısıyla Hoeffding eşitsizliği (:numref:`sec_mdl-concentration-generalization`) $P(|\hat R(f)-R(f)|\ge t)$ olasılığını üstten $2e^{-2nt^2}$ ile sınırlar. Bu başarısızlık olasılığını $\delta=0.05$ değerine eşitleyip $t$ için çözmek, ana metnin Hoeffding yarıçapı adını verdiği $\sqrt{\log(2/\delta)/(2n)}$ yarı genişliğini verir. $n=10{,}000$ için bu değer $0.0136$, yani yukarıda anılan 1.4 yüzde puanıdır.

<!--en:650361e3-->
Bir öğrenici olayların sırasını tersine çevirir. Bir $\mathcal F$ fonksiyon sınıfını tarar ve gözlenen örneklem üzerinde en küçük $\hat R$ ampirik riskine sahip $\hat f$ tahmincisini döndürür. Her $\hat R(f)$ kendi gerçek $R(f)$ riskinin etrafında dalgalanır ve öğrenici doğal olarak rastgele dalgalanması lehte düşmüş bir fonksiyonu seçer. $\hat R(\hat f)$ dalgalanan pek çok büyüklüğün minimumu olduğundan, sabit her $f$ için tek tek geçerli olan bir eşitsizlik artık onu kapsamaz.

<!--en:431042e8-->
Yazı tura deneyimiz bu seçim etkisinin ne kadar büyük olabileceğini açıkça gösterir. $k=1{,}000$ adil paranın her birini $m=100$ kez attığımızı varsayalım. Önceden belirlenmiş tek bir para için $\delta=0.05$ düzeyinde Hoeffding eşitsizliği tura oranında $\sqrt{\log 40/200}=0.136$ sapmaya izin verir; dolayısıyla bu para en az %95 olasılıkla (tam olasılık %99.3'tür) 37 ile 63 tura arasına düşer. 1000 paranın en iyisi ise böyle bir güvence taşımaz. Deneyi 2000 kez tekrarlayalım ve kazanan paranın ne kadar saptığını ve tek para bandının dışına ne sıklıkla taştığını ölçelim.

<!--en:b11c94e4-->
Tipik bir deneyde en iyi para 66 tura gösterir ve on deneyin dokuzunda 64 ile 69 arasına düşer. Çalıştırmaların %96 ila %97'sinde tek para bandının dışına çıkar; yani önceden belirlenen her para için geçerli olan bir güvence, sonradan seçilen para için neredeyse her seferinde çöker. Paraların hiçbiri hileli değildir. Kazananın 16 yüzde puanı sapmasının tek nedeni 1000 rastgele dalgalanmayı inceleyip en büyüğünü tutmuş olmamızdır.

<!--en:da2dd7ac-->
:numref:`fig_mdl-gen-best-of-many` bunun nedenini görünür kılar. Tek başına herhangi bir para bandın üst kenarını $0.0033$ olasılıkla aşar; bu tek başına nadir bir olaydır, ancak 1000 para arasında yaklaşık $3.3$ tanesinin bu sınırı aşması beklenir. Tek bir paranın neredeyse hiç ulaşamadığı bir kuyruk, bin para atıldığında kalabalıklaşır.

<!--en:f40b6f2c-->
![Her biri 100 kez atılan 1000 adil para için tura oranının logaritmik ölçekte gösterilen beklenen histogramı. Tek paralık %95 Hoeffding bandı paraların %99'unu kapsasa da üst kenarının üzerinde yaklaşık 3.3 para beklenir ve en iyi para genellikle 0.66 yakınında yer alır. 1000 paranın tamamı için hesaplanan daha geniş birleşim sınırı bandı ise en iyi parayı kapsar.](../img/mdl-prob-gen-best-of-many.svg)

<!--en:d5b4d039-->
Bir doğrulama kümesi üzerinde model seçimi, farklı etiketlerle bire bir aynı deneydir: her yapılandırma bir madeni para, her doğrulama örneği ise bir atıştır. Bağımsız adil paralarımızın aksine doğrulama yapılandırmaları aynı örnekleri paylaşır ve farklı gerçek hatalara sahiptir; yine de birazdan türeteceğimiz sınır ne adaylar arasında bağımsızlık ne de eşit ortalamalar gerektirir.

<!--en:1b67ed81-->
Öyleyse seçilen fonksiyonu da kapsayan bir güvenceyi nasıl elde edebiliriz? Tüm sınıf boyunca en büyük sapmanın, yani

<!--en:a8287891-->
büyüklüğünün en fazla $t$ olduğunu varsayalım. Bu durumda her fonksiyonun ampirik riski kendi gerçek riskinin $t$ komşuluğunda kalır; dolayısıyla özel olarak öğrenicinin seçtiği fonksiyon için de aynı şey geçerlidir. Bu supremum üzerindeki sınırlara *düzgün yakınsama* sınırları denir :cite:`Vapnik.Chervonenkis.1971`. Güvence veri gelmeden önce tüm adaylar için aynı anda geçerli olduğunda veriyi gördükten sonra seçim yapmak güvenli hale gelir; çünkü hangi adayı seçersek seçelim halihazırda kapsama altındadır (:numref:`fig_mdl-gen-uniform-sup`).

<!--en:19bf688f-->
![Düzgün yakınsama. $\hat R(f)$ ampirik riski (turuncu eğri), sınıftaki her fonksiyon için aynı anda $R(f)$ gerçek riskinin (mavi eğri) $t$ komşuluğunda kalır. Öğrenici, gerçek riskin altındaki aşağı yönlü bir çukurda oturan ampirik risk minimize edicisi $\hat f$ fonksiyonunu seçer. Bant bu fonksiyonu da kapsadığı için $R(\hat f)\le\hat R(\hat f)+t$ sağlanır.](../img/mdl-prob-gen-uniform-sup.svg)

<!--en:3af55a6f-->
### Sonlu Sınıflar ve Birleşim Sınırı

<!--en:7ff93c45-->
En yalın kurgu, önceden belirlenmiş bir hiperparametre yapılandırmaları ızgarası gibi baştan sabitlenmiş sonlu bir aday listesidir. Bu durum için ana metin sonucu zaten :numref:`chap_classification_generalization` içinde ifade etmişti ve ispatı yalnızca iki satır sürer. Hoeffding eşitsizliği tek bir sabit $f$ fonksiyonunun $t$ veya daha fazla sapma olasılığını $2e^{-2nt^2}$ ile sınırlar. Tüm $|\mathcal F|$ aday boyunca birleşim sınırını (:numref:`sec_mdl-concentration-generalization`) uygulamak, bunlardan *herhangi birinin* $t$ veya daha fazla sapma olasılığını $2|\mathcal F|e^{-2nt^2}$ ile sınırlar. Bu toplam başarısızlık olasılığını $\delta$ değerine eşitleyip $t$ için çözmek ilk düzgün yakınsama teoremimizi verir: $[0,1]$ aralığında değer alan bir kayıp ve $n$ büyüklüğünde bağımsız ve özdeş dağılımlı bir örneklem için en az $1-\delta$ olasılıkla,

<!--en:77248975-->
Tek bir sabit fonksiyonu değerlendirmekle karşılaştırıldığında $|\mathcal F|$ aday arasından seçim yapmak karekökün içine yalnızca $\log|\mathcal F|$ ekler, başka hiçbir şey eklemez.

<!--en:c8457aa8-->
Madeni para deneyimizde $|\mathcal F|=1{,}000$ ve $n=100$ koymak $\sqrt{\log(2{,}000/0.05)/200}=0.230$ yarı genişliğini üretir; dolayısıyla en az %95 olasılıkla kazanan para da dahil olmak üzere her para 27 ile 73 tura arasına düşer. Sınır kabul etmek gerekir ki tutucudur: herhangi bir paranın 27 ile 73 tura aralığının dışına düşmesinin gerçek olasılığı yaklaşık %0.17 olup %5 bütçesinin oldukça altındadır. Bu 30 katlık bolluğun neredeyse tamamı tek bir para üzerindeki Hoeffding eşitsizliğinden kaynaklanır (gerçekte bu aralığın dışına $1.7\times10^{-6}$ olasılıkla çıkılırken Hoeffding $5\times10^{-5}$ değerine izin verir); nadir bağımsız olaylar için birleşim sınırının kendisi neredeyse sıkıdır. Tutucu olsun ya da olmasın bu bant geçerlidir, oysa tek para bandı geçerli değildi.

<!--en:f5523c2f-->
10 000 örnekten oluşan bir doğrulama kümesi için ana metin yarı genişlikleri şöyle kaydeder: tek bir fonksiyon için $0.014$ ve bir milyon fonksiyon için $0.030$. :eqref:`eq_mdl-finite-class` bağıntısını $n$ örneklem büyüklüğü için çözmek arama maliyetini daha şeffaf kılar:

<!--en:387316c5-->
$\log|\mathcal F|$ içindeki her ek birim $1/(2t^2)$ ek örnek gerektirir. $t=0.01$ toleransında aday model sayısını iki katına çıkarmak $\log 2/(2\cdot 10^{-4})\approx3{,}500$ fazladan doğrulama örneğine mal olur.

<!--en:c5452f15-->
Bu logaritmik bağımlılık doğrudan Hoeffding eşitsizliğinin üstel kuyruğunun bir armağanıdır. Bunun yerine Chebyshev eşitsizliğini kullansaydık ($[0,1]$ değerli bir kaybın varyansının en fazla $\tfrac14$ olduğuna dikkat ederek), aynı birleşim sınırı $t=\sqrt{|\mathcal F|/(4n\delta)}$ verirdi. $\delta=0.05$ düzeyinde 10 000 örnek üzerinde 2000 yapılandırma için Chebyshev kaybın tüm aralığını kaplayan ve bize hiçbir şey söylemeyen $t=1$ değerini verirken Hoeffding $t=0.024$ verir.

<!--en:a950a4c0-->
İspat daha ilk adımında kritik bir hipoteze dayanır: $\mathcal F$ aday sınıfı örneklem çekilmeden önce sabitlenmelidir. Açık bir kıyaslama liderlik tablosu, her yeni gönderim daha öncekilerin test puanları incelendikten sonra seçildiğinde bu varsayımı ihlal eder :cite:`Dwork.Feldman.Hardt.ea.2015`. Adaylar ayrılmış kümeye uyarlandığı anda hata güvencesi $k$ sabit aday için $\sqrt{\log k/n}$ mertebesinden, $k$ rastgele tahminciden oluşturulan uyarlamalı bir çoğunluk oyu için $\sqrt{k/n}$ mertebesine bozulur (Alıştırma :exref:`ex_mdl-concentration-generalization-leaderboard-attack`).

<!--en:8376d04b-->
## Rademacher Karmaşıklığı

<!--en:975406ed-->
Gerçekte eğittiğimiz fonksiyon sınıfları sonsuzdur. Her $\mathbf w\in\mathbb{R}^d$ ağırlık vektörü farklı bir doğrusal sınıflandırıcı tanımlar ve sonsuz sayıda olay üzerindeki bir birleşim sınırı içi boştur. Klasik öğrenme kuramı bunu ya sınıfı sonlu sayıda temsilciyle yaklaşıklandırarak (örtme sayıları) ya da $n$ nokta üzerinde kaç farklı etiketleme üretebildiğini sayarak (:numref:`chap_classification_generalization` içinde ana hatları verilen VC boyutu) aşar. Burada herhangi bir uygulayıcının sınayabileceği işlemsel bir soru soran daha doğrudan bir yaklaşım izliyoruz :cite:`Bartlett.Mendelson.2002`: sınıf salt gürültüye ne kadar iyi uyum sağlayabilir?

<!--en:893148e5-->
Bu bölümün iki temel sonucu bu kısımda yer alır: :eqref:`eq_mdl-rademacher-bound` düzgün yakınsama teoremi ve norm sınırlı doğrusal modeller için :eqref:`eq_mdl-linear-rademacher` ile verilen $Br/\sqrt n$ karmaşıklık sınırı. İnce olan tek adım birincisinin ispatındaki simetrikleştirme argümanıdır.

<!--en:eebb0e93-->
### Rastgele İşaretlerle Korelasyon

<!--en:6db7a048-->
Bir fonksiyon sınıfı hiçbir sinyal taşımayan etiketlere uyum sağlayabiliyorsa gerçek etiketlerdeki gürültüye de aynı kolaylıkla uyum sağlayabilir; bu durumda ampirik riski gerçek riski hakkında çok az bilgi verir. Bir sınıfın gürültüyü ezberleme kapasitesini sınamak için ona kurgusal rastgele etiketler veririz. $\varepsilon_1,\ldots,\varepsilon_n$, her biri $\tfrac12$ olasılıkla $+1$ veya $-1$ değerini alan bağımsız adil rastgele işaretler olsun; bunlara *Rademacher değişkenleri* denir. Verilen bir $\boldsymbol\varepsilon$ işaret vektörü için $\frac1n\sum_i\varepsilon_if(\mathbf x_i)$ ortalaması, $f$ fonksiyonunun örneklem üzerinde bu işaretlerle ne kadar iyi korelasyon kurduğunu, $f\in\mathcal F$ üzerinden alınan supremum ise sınıfın ulaşabileceği en iyi korelasyonu ölçer.

<!--en:3d9f4acc-->
**Tanım.** Gerçel değerli fonksiyonlardan oluşan bir $\mathcal F$ sınıfının $S=(\mathbf x_1,\ldots,\mathbf x_n)$ örneklem noktaları üzerindeki *ampirik Rademacher karmaşıklığı*, sınıfın rastgele işaretlerle yakaladığı beklenen en iyi korelasyondur:

<!--en:7e4707d5-->
ve $\mathfrak R_n(\mathcal F)=\mathbb{E}_S[\widehat{\mathfrak R}_S(\mathcal F)]$ *Rademacher karmaşıklığı*, bu büyüklüğün $n$ boyutlu rastgele örneklemler üzerinden ortalamasıdır.

<!--en:4ae16202-->
Herhangi bir işaret örüntüsüyle eşleşebilen bir sınıf yüksek puan alırken hareket alanı dar bir sınıf sıfıra yakın puan alır. Kesin üst tavan fonksiyonların değer aralığına bağlıdır. Her $f\in\mathcal F$ fonksiyonu $[-1,1]$ aralığında değer alıyorsa her korelasyon en fazla $1$ olur ve $[-1,1]$ değer kümesine giden *tüm* fonksiyonlar sınıfı, birbirinden farklı noktalar üzerinde her işaret örüntüsü için $f(\mathbf x_i)=\varepsilon_i$ koyarak $1$ değerine ulaşır. $[0,1]$ aralığında değer alan bir sınıf için mümkün olan en büyük karmaşıklık $\tfrac12$ değeridir: en iyi seçim $\varepsilon_i=+1$ olan her yerde $f(\mathbf x_i)=1$ ve diğer yerlerde $0$ koyarak ortalaması $\tfrac12$ olan artı işaretlerin oranını toplar. Az sonra inceleyeceğimiz doğrusal fonksiyonlar gibi sınırsız bir sınıfın ise böyle bir tavanı yoktur: örneklem üzerindeki her işaret örüntüsünü aradeğerleyebiliyorsa karmaşıklığı en az $1$ olur ve daha da büyük çıkabilir.

<!--en:65c2aae9-->
Sayılar hakkında sezgi kazanmak için sıradan olmayan en yalın sınıfı ele alalım: $\{+1,-1\}$ sabit fonksiyon çifti. Bir işaret vektörüyle en iyi korelasyonu, $\bar\varepsilon$ işaretlerin örneklem ortalaması olmak üzere $\max(\bar\varepsilon,-\bar\varepsilon)=|\bar\varepsilon|$ değeridir. $n=2$ için eşit olasılıklı dört örüntü olan $(+,+),(+,-),(-,+),(-,-)$ sırasıyla $|\bar\varepsilon|=1,0,0,1$ verir; dolayısıyla $\widehat{\mathfrak R}_S=\tfrac12$ olur. $n=4$ için işaretlerin toplamı $\tfrac2{16}$ olasılıkla $\pm4$, $\tfrac8{16}$ olasılıkla $\pm2$ ve aksi halde $0$ olup $\widehat{\mathfrak R}_S=\tfrac38$ verir. Büyük $n$ için $\bar\varepsilon$ yaklaşık olarak $0$ ortalamalı ve $1/n$ varyanslı normal dağılımlıdır; bu nedenle $\widehat{\mathfrak R}_S\approx\sqrt{2/(\pi n)}$ bulunur; $n=100$ değerinde normal yaklaşıklamanın verdiği $0.0798$ karşısında tam değer $0.0796$ çıkar. Yalnızca iki fonksiyonlu bir sınıf bile gürültüyle $1/\sqrt n$ hızında korelasyon kurar; çünkü $n$ rastgele işaretin ortalaması bu ölçekte dalgalanır. Buna karşılık tek elemanlı $\{f\}$ sınıfının karmaşıklığı $0$ olur: aralarından seçim yapılacak bir alternatif olmadığından $\mathbb{E}[\frac1n\sum_i\varepsilon_if(\mathbf x_i)]=0$ çıkar.

<!--en:f47f10d7-->
Doğrusal bir sınıf için en iyi korelasyonun :numref:`fig_mdl-gen-rademacher` içinde önceden gösterilen berrak bir geometrik yorumu vardır: girdi vektörlerinin işaretli toplamının uzunluğunun $n$ sayısına bölümüdür. Bunu birazdan :numref:`subsec_mdl-linear-class` içinde kanıtlayacağız.

<!--en:e954f19e-->
![Düzlemdeki sekiz birim vektör ve birim normlu doğrusal fonksiyonlar sınıfı için doğrusal bir sınıfın Rademacher karmaşıklığı. (a) Tek bir işaret örüntüsü için içi dolu noktalar $+1$, içi boş noktalar $-1$ değerini gösterir. En iyi korelasyona $\mathbf s=\sum_i\varepsilon_i\mathbf x_i$ işaretli toplamıyla hizalanmış $\mathbf w^*$ birim ağırlık vektörü ulaşır ve değeri $\|\mathbf s\|/n=0.27$ olur. (b) Tüm 256 işaret örüntüsü boyunca en iyi korelasyonun tam dağılımı. Ortalaması, yani ampirik Rademacher karmaşıklığı 0.316 olup metinde kanıtlanan $Br/\sqrt n=0.354$ sınırıyla karşılaştırılmıştır.](../img/mdl-prob-gen-rademacher.svg)

<!--en:f2e9129f-->
$[-1,1]$ içinde değer alan sonlu bir sınıf, $\widehat{\mathfrak R}_S(\mathcal F)\le\sqrt{2\log|\mathcal F|/n}$ *Massart lemmasını* sağlar (Alıştırma :exref:`ex_mdl-concentration-generalization-massart-l1`); dolayısıyla karmaşıklığı fonksiyon sayısıyla yalnızca logaritmik olarak büyür. Daha genel olarak Rademacher karmaşıklığı, kaç parametresi veya üyesi olduğundan bağımsız biçimde bir sınıfın eldeki gerçek örneklem noktaları üzerinde ne kadar serbestçe değişebildiğini yakalar.

<!--en:a2d98617-->
### Düzgün Yakınsama Teoremi

<!--en:c0368e92-->
Artık Rademacher karmaşıklığının tüm sınıf boyunca ampirik risk ile gerçek risk arasındaki en büyük farkı kontrol ettiğini göstermeye hazırız. Tahminler ve kayıplar farklı fonksiyon sınıflarına ait olduğu için önce küçük bir kayıt ayrımı gelir. $\mathcal F$ *tahminci sınıfı* uydurduğumuz modelleri içerirken, ortalamalarını karşılaştırdığımız büyüklükler kayıplardır. Bu nedenle şu *kayıp sınıfını* tanımlarız:

<!--en:d38e7f64-->
bu sınıfın fonksiyonları $[0,1]$ aralığında değer alır. Etiketli bir örnek için $z=(\mathbf x,y)$ yazarak $g\in\mathcal G$ için $R(g)=\mathbb{E}[g(z)]$ ve $\hat R_S(g)=\frac1n\sum_ig(z_i)$ tanımlayalım. Bir tahmincinin riski doğrudan karşılık gelen kayıp fonksiyonunun riskidir.

<!--en:6262cf92-->
**Önerme (Rademacher karmaşıklığı ile düzgün yakınsama)** :cite:`Bartlett.Mendelson.2002`. *$S=(z_1,\ldots,z_n)$ bağımsız ve özdeş dağılımlı bir örneklem ve $\mathcal G$, $[0,1]$ aralığında değer alan fonksiyonlardan oluşan bir sınıf olsun. O halde en az $1-\delta$ olasılıkla,*

<!--en:e1bcacc5-->
Bu sınırın sonlu sınıf sınırıyla bire bir aynı üç parçalı yapıya sahip olduğuna dikkat edin: eğitim örneklemi üzerindeki ampirik risk, sınıfın zenginliğini ölçen bir karmaşıklık terimi ve tek bir sabit fonksiyon için bile görünecek bir güven terimi. Burada zenginlik terimi, sınıfın rastgele işaretlere uyum sağlama yeteneğinin iki katıdır.

<!--en:dc1ff9dc-->
**İspat.** Önce beklenen en kötü durum farkını üç adımda $\mathbb{E}_S\bigl[\sup_g(R(g)-\hat R_S(g))\bigr]\le2\mathfrak R_n(\mathcal G)$ olarak sınırlarız; yüksek olasılıklı ifade yoğunlaşma eşitsizliğinden gelir.

<!--en:50bc79b0-->
I. *Hayalet örneklem.* İspatın içinde yalnızca analitik bir araç işlevi gören $S$ örnekleminin bağımsız bir $S'=(z'_1,\ldots,z'_n)$ kopyasını tanımlayın. $R(g)=\mathbb{E}_{S'}[\hat R_{S'}(g)]$ olduğu ve bir beklentinin supremumu her zaman supremumun beklentisini aşmadığı için şunu elde ederiz:

<!--en:e9708118-->
Bilinmeyen anakütle riskinin yerini yeni bir örneklem üzerindeki ampirik risk almıştır.

<!--en:6e399da0-->
II. *İşaret takası.* Her iki nokta da aynı dağılımdan yapılan bağımsız çekilişler olduğundan $z_i$ ile $z'_i$ noktasını takas etmek $(S,S')$ bileşik dağılımını hiç değiştirmez. Ne var ki bu takas her $g\in\mathcal G$ için aynı anda $i$. fark olan $g(z'_i)-g(z_i)$ teriminin işaretini tersine çevirir. Sonuç olarak sabit herhangi bir $\varepsilon_1,\ldots,\varepsilon_n\in\{-1,+1\}$ işaret seçimi için $i$. farkı $\varepsilon_i$ ile çarpmak :eqref:`eq_mdl-symmetrization` sağ tarafını değiştirmez. Rastgele işaretler üzerinden ortalama almak da değeri değiştirmez:

<!--en:41b59aef-->
III. *Ayırma.* Bir toplamın supremumu en fazla supremumların toplamı kadar olduğundan sağ taraf üstten şu ifadeyle sınırlanır:

<!--en:b18ef4ec-->
çünkü $-\boldsymbol\varepsilon$ ile $\boldsymbol\varepsilon$ aynı dağılıma sahiptir ve her iki beklentiyi de $\mathfrak R_n(\mathcal G)$ değerine eşit kılar. $2$ çarpanının geldiği yer bu ayırma adımıdır.

<!--en:c06c8e6e-->
Beklentiden yüksek olasılıklı bir sınıra geçmek için $\Phi(S)=\sup_g(R(g)-\hat R_S(g))$ tanımlayın. Tek bir $z_i$ örneklem noktasını değiştirmek her $\hat R_S(g)$ ampirik riskini en fazla $1/n$ kadar ($g$, $[0,1]$ içinde değer aldığından) ve dolayısıyla $\Phi(S)$ supremumunu da en fazla $1/n$ kadar değiştirir. Hoeffding eşitsizliğini toplamlardan tek bir girdinin fazla kaydıramadığı her fonksiyona genelleştiren *McDiarmid eşitsizliği* :cite:`McDiarmid.1989` buradan $P(\Phi-\mathbb{E}\Phi\ge t)\le e^{-2nt^2}$ verir (Alıştırma :exref:`ex_mdl-concentration-generalization-mcdiarmid-s-inequality`). Sağ tarafı $\delta$ değerine eşitleyip $\mathbb{E}\Phi\le2\mathfrak R_n(\mathcal G)$ ile birleştirmek :eqref:`eq_mdl-rademacher-bound` sonucunu verir. $\blacksquare$

<!--en:b40be63d-->
Bu *simetrikleştirme* argümanının ardındaki sezgi son derece berraktır. Hayalet örneklem anakütlenin yerini tutar. Gerçek ve hayalet noktalar birbiriyle değiştirilebilir olduğundan herhangi bir çifti takas etmek dağılımda hiçbir şeyi değiştirmez ve bu takaslar rastgeleleştirildiğinde geriye yalnızca yazı tura atışları kalır: eğitim riski ile anakütle riski arasındaki en kötü durum farkı, sınıfın rastgele işaretleri ne kadar iyi yakalayabildiğine bağlıdır.

<!--en:48dc4a70-->
Uygulamaya dönük bir ayrıntı kalır. Teorem sınırı $\mathfrak R_n(\mathcal G)$ beklenen karmaşıklığı cinsinden ifade ederken gerçek bir veri kümesinde yalnızca eldeki örneklem üzerindeki $\widehat{\mathfrak R}_S(\mathcal G)$ ampirik karmaşıklığını hesaplayabiliriz. Tek bir örneklem noktasını değiştirmek $\widehat{\mathfrak R}_S(\mathcal G)$ değerini de en fazla $1/n$ kadar oynattığından, McDiarmid eşitsizliğinin ikinci kez uygulanması güven terimini $3\sqrt{\log(2/\delta)/(2n)}$ değerine genişletme pahasına :eqref:`eq_mdl-rademacher-bound` içinde $\mathfrak R_n(\mathcal G)$ yerine $\widehat{\mathfrak R}_S(\mathcal G)$ koymamızı sağlar. Aşağıdaki sayısal kontrollerimiz bu ampirik formu kullanır.

<!--en:0615e51f-->
Bir teoremi uç durumlarında sınamak her zaman yararlıdır. Tek elemanlı bir sınıf için $\mathfrak R_n=0$ olur ve :eqref:`eq_mdl-rademacher-bound` doğrudan tek taraflı Hoeffding eşitsizliğine indirgenir. Sonlu bir sınıf için Massart lemması daha gevşek sabitlerle de olsa :eqref:`eq_mdl-finite-class` biçimini geri kazanır: 10 000 örnek üzerinde 2000 yapılandırma için birleşim sınırının $0.024$ olan tüm yarı genişliğine kıyasla yalnızca karmaşıklık terimi $2\sqrt{2\log 2000/n}=0.078$ çıkar. Rademacher karmaşıklığı sonsuz sınıfları zahmetsizce ele almanın karşılığında sonlu sınıflarda sabit çarpanlı bir bedel öder. İkili sınıflandırıcılar için $n$ nokta üzerinde üretilebilir etiketlemeleri saymak, $d_{\mathrm{VC}}$ ana metindeki VC boyutu (sınıfın her olası etiketlemeyi üretebildiği en büyük nokta sayısı) olmak üzere $\mathfrak R_n$ değerini sabit bir çarpan çarpı $\sqrt{d_{\mathrm{VC}}\log n/n}$ ile sınırlar :cite:`boucheron2005theory`.

<!--en:c8ad57b7-->
Karşı uçta, $[0,1]$ içinde değer alan her kayıp sınıfı $\mathfrak R_n(\mathcal G)\le\tfrac12$ sağlar. Eşitlik durumunda $2\mathfrak R_n(\mathcal G)$ karmaşıklık terimi $1$ değerine eşit olur ve sınır %100'e varan her riske izin vererek içi boş hale gelir. $g(\mathbf x,y)=(1-yf(\mathbf x))/2$ biçimindeki 0-1 kaybı altında $\{-1,+1\}$ içinde değer alan ikili sınıflandırıcılar için kayıp karmaşıklığı ile tahminci karmaşıklığı arasında tam iki katlık bir oran vardır. Korelasyonu açmak $\sum_i\varepsilon_ig(z_i)=\tfrac12\sum_i\varepsilon_i+\tfrac12\sum_i(-\varepsilon_iy_i)f(\mathbf x_i)$ verir. İlk toplam sıfır ortalamalıdır ve $f$ fonksiyonuna bağlı değildir; sabit $y_i\in\{-1,+1\}$ etiketleri için ise $-\varepsilon_iy_i$ çarpımları yine bağımsız adil rastgele işaretlerdir. Supremum ve beklenti almak şunu verir:

<!--en:67c564ee-->
Dolayısıyla ikili bir tahminci sınıfı örneklem üzerindeki her işaret örüntüsüne uyum sağlayabiliyorsa $\widehat{\mathfrak R}_S(\mathcal F)=1$ olur, kayıp karmaşıklığının iki katı $1$ çıkar ve düzgün yakınsama teoremi %100'ün altında bir hata oranından daha iyi hiçbir şey vaat etmez.

<!--en:5946db08-->
### Doğrusal Sınıf

<!--en:9430ba2d-->
Bir genelleme teoremi ancak gerçekten önem verdiğimiz sınıflar üzerinde karmaşıklık terimini hesaplayabildiğimiz ölçüde işe yarar. Sınırlı ağırlık normuna sahip doğrusal tahminciler için bu hesap yalnızca dört satır sürer ve yanıtı şaşırtıcı biçimde girdi boyutundan bağımsızdır.

<!--en:6afe7784-->
**Önerme (norm sınırlı doğrusal bir sınıfın Rademacher karmaşıklığı).** *$\mathcal F=\{\mathbf x\mapsto\langle\mathbf w,\mathbf x\rangle :
\|\mathbf w\|_2\le B\}$ olsun ve her örneklem girdisinin $\|\mathbf x_i\|_2\le r$ koşulunu sağladığını varsayalım. O halde*

<!--en:80a2f5f6-->
**İspat.** İçteki supremumun kapalı bir formu vardır. İç çarpımın doğrusallığı ve Cauchy–Schwarz eşitsizliği gereği maksimuma, işaretli toplam doğrultusunu gösteren $B$ uzunluğundaki $\mathbf w$ ağırlık vektöründe ulaşılır:

<!--en:179161aa-->
$\boldsymbol\varepsilon$ üzerinden beklenti almak önermedeki eşitliği verir. Üst sınırı elde etmek için karekök fonksiyonunun içbükeyliğine ($\mathbb{E}\|\cdot\|\le\sqrt{\mathbb{E}\|\cdot\|^2}$) başvurun ve karesel normu açın:

<!--en:034cc58d-->
Bağımsız adil işaretler $i\ne j$ için $\mathbb{E}[\varepsilon_i\varepsilon_j]=0$ sağladığından tüm çapraz terimler sıfırlanır. $B/n$ ile çarpmak $Br/\sqrt n$ sonucunu verir. $\blacksquare$

<!--en:213392f6-->
:numref:`fig_mdl-gen-rademacher` içindeki (a) paneli bu ispatın ilk adımını resmeder: herhangi bir işaret örüntüsü için en uygun ağırlık vektörü doğrudan girdilerin işaretli toplamıyla hizalanır.

<!--en:5c54286f-->
Dikkat çekici biçimde bu ispattaki tek gevşeklik yalnızca tek bir adımdan kaynaklanır. $\mathbb{E}\|\sum_i\varepsilon_i\mathbf x_i\|^2=\sum_i\|\mathbf x_i\|^2$ özdeşliği tam olduğundan tüm fark, işaretli toplamın ortalama uzunluğunu karekök ortalama kare uzunluğuyla değiştirmekten gelir. Bu eşitsizlik, uzunluk işaret örüntüleri boyunca az değiştiği her durumda sıkıdır. Şekildeki sekiz nokta için gevşeklik payı %11 düzeyindedir ($0.354$ karşısında $0.316$). İki boyutta iyi yayılmış çok sayıda birim vektörün işaretli toplamı, ortalama uzunluğu karekök ortalama kare uzunluğunun $\sqrt\pi/2\approx0.89$ katı olan iki boyutlu bir Gauss vektörü gibi davranır; bu yüzden $n$ ne olursa olsun gevşeklik %11 yakınında kalır. Yirmi boyutta ise işaretli toplamın uzunluğu :numref:`subsec_mdl-thin-shell` içindeki ince kabuk olgusu gereği karekök ortalama karesi etrafında sıkıca yoğunlaşır ve gevşeklik yaklaşık %1 düzeyine düşer.

<!--en:97a7a577-->
:eqref:`eq_mdl-linear-rademacher` ifadesinde neyin eksik olduğuna dikkat edin: $d$ girdi boyutu hiç görünmez. Yalnızca $B$ ve $r$ üzerinden dolaylı olarak girer. Bu sınırda doğrusal bir modelin kapasitesi, ister on öznitelik ister bir milyon öznitelik üzerinde çalışsın ağırlık normu ile girdi yarıçapının çarpımıyla belirlenir. Bu sonuç ağırlık sönümü (:numref:`sec_weight_decay`) için temiz bir kuramsal gerekçe sunar: $\|\mathbf w\|$ değerini küçük tutmak eğitilmiş modeli barındıran fonksiyon sınıfını küçültür. Üstelik boyuttan bağımsız bu davranış yalnızca doğrusal modellerle sınırlı değildir: çıktı ağırlıklarının $\ell_1$ normu en fazla $B_1$ ve gizli ağırlık vektörlerinin $\ell_2$ normu en fazla $B_2$ olan iki katmanlı bir ReLU ağının Rademacher karmaşıklığı, genişliğinden bağımsız olarak en fazla $2B_1B_2r/\sqrt n$ olur (Alıştırma :exref:`ex_mdl-generalization-bounds-two-layer-norm-bound`).

<!--en:ec80e8a3-->
Dikkatli bir okur doğal bir itiraz yöneltebilir: önerme $B$ yarıçapının veriyi görmeden *önce* sabitlenmesini gerektirirken, eğitilmiş bir ağırlık vektörünün normu ancak eğitimden *sonra* bilinir. Bu itiraz geçerlidir ve yarıçaplardan oluşan bir merdiven üzerindeki birleşim sınırı sorunu çözer. Teoremi toplamları $\delta$ eden $\delta_j=\delta/(j(j+1))$ başarısızlık olasılıklarıyla her $B_j=2^j$ yarıçapına uygulayın ve sınırı uydurulan ağırlık vektörünü içeren en küçük $B_j$ değerinde hesaplayın. $\|\mathbf w\|>1$ için bu işlem karmaşıklık teriminde en fazla $2$ çarpanına mal olur ve ılımlı bir $\sqrt{\log\log\|\mathbf w\|/n}$ cezası ekler (Alıştırma :exref:`ex_mdl-concentration-generalization-margin-bound`).

<!--en:6ea4c509-->
:eqref:`eq_mdl-linear-rademacher` ifadesini doğrusal sınıflandırıcılar için bir genelleme sınırına dönüştürmeden önce tek bir halka kalır. Düzgün yakınsama teoremi $\mathcal G$ *kayıp* sınıfının karmaşıklığını gerektirirken önermemiz $\mathcal F$ *tahminci* sınıfını sınırladı. Lipschitz sürekli bir kayıp ikisi arasında köprü kurar.

<!--en:35cd9970-->
**Lemma (daralma)** :cite:`Boucheron.Lugosi.Massart.2013`. *$\phi_1,\ldots,\phi_n:\mathbb{R}\to\mathbb{R}$ fonksiyonlarının her biri $L$-Lipschitz olsun. O halde herhangi bir $\mathcal F$ fonksiyon sınıfı ve $\mathbf x_1,\ldots,\mathbf x_n$ noktaları için,*

<!--en:41a6b654-->
Yalın bir ifadeyle bir fonksiyon sınıfını uzaklıkları en fazla $L$ kat geren dönüşümlerle bileşkeye sokmak Rademacher karmaşıklığını en fazla $L$ ile çarpabilir. Her $\phi_i$ fonksiyonunun farklı olmasına izin verilmesi tam olarak gözetimli bir kaybın gerektirdiği şeydir: $i$. örnekte $\phi_i$, $y_i$ etiketi sabit tutulmak üzere $u\mapsto\ell(u,y_i)$ dönüşümüdür. Herhangi bir merkezleme koşuluna gerek yoktur; çünkü $\phi_i$ fonksiyonuna bir $c$ sabiti eklemek toplamı beklentisi sıfır olan $c\,\varepsilon_i$ kadar kaydırır. Daralma lemmasını ispatsız ifade ediyoruz.

<!--en:802b4f9f-->
Düzgün yakınsama teoremi ayrıca $[0,1]$ aralığında sınırlı kayıplar gerektirir. Menteşe kaybı ve lojistik kayıp gibi yaygın eğitim kayıpları üstten sınırsızdır: norm sınırlı doğrusal sınıfımız üzerinde kabaca $1+Br$ değerine ulaşabilirler; dolayısıyla teoremi doğrudan uygulamak bu maksimuma bölmeyi ve yeniden ölçeklenmiş bir kaybı sınırlamayı gerektirirdi. Çözümleme için daha temiz bir seçim en baştan sınırlı olan bir kayıptır: $u=yf(\mathbf x)$ sınıflandırma marjına uygulanan *rampa kaybı*,

<!--en:699da616-->
Rampa kaybı hata durumunda ($u\le0$) $1$ değerine eşittir, bir tahmin en az $\gamma$ marjıyla doğru olduğunda ($u\ge\gamma$) $0$ değerine düşer ve arada doğrusal aradeğerleme yapar. :numref:`fig_mdl-gen-ramp-margin` içinde gösterildiği üzere her yerde 0-1 kaybını üstten sınırlar ve $(1/\gamma)$-Lipschitz süreklidir.

<!--en:3a4471fa-->
![$u=yf(\mathbf{x})$ marjının bir fonksiyonu olarak $\phi_\gamma$ rampa kaybı (mavi eğri) ve $\mathbf{1}\{u\le0\}$ biçimindeki 0-1 kaybı (kesikli eğri). İkisi, bir tahminin marjdan daha az bir farkla doğru olduğu ve rampanın $-1/\gamma$ eğimiyle indiği $0<u<\gamma$ aralığı (taralı bölge) dışında birbiriyle çakışır.](../img/mdl-prob-gen-ramp-margin.svg)

<!--en:b17f9931-->
Örneklem üzerindeki ampirik rampa kaybı için $\hat R_\gamma(\mathbf w)=\frac1n\sum_i\phi_\gamma(y_i\langle\mathbf w,\mathbf x_i\rangle)$ yazalım. Her girdi $\|\mathbf x\|\le r$ koşulunu sağladığında daralma lemmasını doğrusal sınıf önermemizle birleştirmek kayıp sınıfı karmaşıklığını $Br/(\gamma\sqrt n)$ ile sınırlar. Bunu :eqref:`eq_mdl-rademacher-bound` içine yerleştirmek bir *marj sınırı* verir: en az $1-\delta$ olasılıkla, $\|\mathbf w\|\le B$ koşulunu sağlayan her $\mathbf w$ için aynı anda,

<!--en:a1badb83-->
Sol taraf gerçek sınıflandırma hata oranıyken sağ taraf eğitim rampa kaybı artı hesaplanabilir iki terimdir. Bu sayıların ölçeğini görmek için $Br/\gamma=10$, $n=50{,}000$ ve $\delta=0.05$ olan açıklayıcı bir kurgu alalım (oranı belirli bir veri kümesinde ölçmek yerine seçerek). Karmaşıklık terimi $0.089$ ve güven terimi $0.005$ olup toplamları $0.095$ eder. Böylece $B=10\gamma/r$ önceden sabitlendiğinde, eğitim kümesini $\gamma$ marjıyla ayıran sınıftaki herhangi bir doğrusal sınıflandırıcının gerçek hata oranının %95 güvenle $9.5\%$ altında kalacağı güvence altına alınır. Buna karşılık doğrusal bir modeli rastgele etiketlere $\gamma$ marjıyla uydurmaya zorlamak $Br/\gamma$ oranını yukarı sürükler: $Br/\gamma\approx10.6$ değerinin ötesinde iki ceza terimi $0.1$ düzeyini aşar ve $Br/\gamma\approx110$ yakınında yalnızca karmaşıklık terimi $1$ değerine ulaşarak sınırı içi boş bırakır.

<!--en:6129f6ce-->
### Sayılarla Rademacher Karmaşıklığı

<!--en:4b2cb5ac-->
:eqref:`eq_mdl-linear-rademacher` doğrusal bir sınıfın ampirik Rademacher karmaşıklığını beklenen bir Öklid normu olarak ifade ettiği için rastgele işaret vektörleri üzerinden ortalama alarak bunu doğrudan tahmin edebiliriz. Aşağıda bunu $d=2$, $20$ ve $1{,}000$ boyutlarında birim normlu 50 nokta için yapıyoruz. Gevşeklik çözümlememiz iki boyutta $Br/\sqrt n=1/\sqrt{50}$ sınırının kabaca %11 altında, yirmi boyuta ulaştığımızda ise sınırın yaklaşık %1 komşuluğunda bir tahmin öngörür.

<!--en:90c584b1-->
Monte Carlo tahmini tam öngörüldüğü gibi düzlemde $0.125$ civarına, 20 ve 1000 boyutlarında ise $0.141$ sınırına yaslanarak $0.139$ ile $0.141$ arasına yerleşir. Boyutu 20'den 1000'e elli kat artırmak karmaşıklığı hiç değiştirmez.

<!--en:6e331220-->
Yelpazenin karşı ucunda eğitim örneklemi üzerindeki her etiket atamasını tam olarak yeniden üretebilen, yani *aradeğerleme* yapabilecek kadar zengin bir sınıf yer alır. $\boldsymbol\Phi\in\mathbb{R}^{n\times p}$ öznitelik matrisinin $n$ noktanın öznitelik vektörlerini satırlar olarak tuttuğu $p=2n$ standart Gauss özniteliği üzerinde en küçük kareler yöntemini ele alalım. :numref:`subsec_mdl-pseudoinverse` içindeki sözde tersi kullandığımızda $\mathbf w=\boldsymbol\Phi^+\boldsymbol\varepsilon$ çözümü her $\boldsymbol\varepsilon$ işaret vektörü için en küçük normlu aradeğerleyiciyi döndürür ve inşası gereği her örüntüde $1$ korelasyonuna ulaşır. Önermemiz bu uyumların tamamını barındırmak için ne kadar büyük bir ağırlık küresine ihtiyaç duyulduğunu söyler: her işaret örüntüsünü aradeğerleyen herhangi bir sınıf $\widehat{\mathfrak R}_S\ge1$ sağlamalıdır; :eqref:`eq_mdl-linear-rademacher` ise bunu $Br/\sqrt n$ ile sınırladığından tüm aradeğerleyicileri içeren her küre $Br/\sqrt n\ge1$ koşulunu sağlamak zorundadır. Gerçek uyumlar bu alt sınıra ne kadar yaklaşır? Şimdi 2000 rastgele işaret vektörüne uyum yapıyor, ağırlık normlarını $\sqrt{n/(p-n-1)}$ kuramsal öngörüsüyle (Alıştırma :exref:`ex_mdl-concentration-generalization-fitting-random-signs` içinde türetilir) karşılaştırıyor ve hepsini çevreleyen en küçük küre için $Br/\sqrt n$ değerini hesaplıyoruz.

<!--en:3bee8755-->
Her uyumun ağırlık normu $1$ yakınında, $\boldsymbol\Phi$ satırlarının ortalama uzunluğu ise $\sqrt p=10$ yakınındadır; bu da tipik bir uyumu $\|\mathbf w\|r/\sqrt n\approx1.4$ düzeyine yerleştirir. 2000 işaret örüntüsü boyunca en büyük ağırlık normu $1.3$ ile $1.8$ arasına, en uzun satır ise $11$ ile $12.5$ arasına düşer; dolayısıyla 2000 uyumun tamamını çevreleyen küre için $Br/\sqrt n$ değeri $2$ ile $3$ arasında yer alır. Böylece salt gürültüyü aradeğerlemek kuramsal tabanın yalnızca 1.5 ila 3 katı bir norm gerektirir: $Br/\sqrt n$ doğrusal sınıf sınırı bilgi verici olmaktan çıktığı rejimde bile neredeyse sıkı kalır.

<!--en:7b58756d-->
Aynı aritmetik doğrudan sinir ağlarına da uygulanır. Verilen bir mimarinin temsil edebildiği tüm sınıflandırıcılar sınıfını düşünün. Rastgele $\boldsymbol\varepsilon$ işaretleri üzerinde eğitim hemen her noktada onlarla eşleşen bir fonksiyon bulduğunda, o $\boldsymbol\varepsilon$ için :eqref:`eq_mdl-rademacher` içindeki supremum $1$'e yakındır; bu durum tipik işaret vektörleri için gerçekleşiyorsa Rademacher karmaşıklığının kendisi de $1$'e yakındır. :numref:`subsec_random_labels` içinde bir MLP, :citet:`zhang2021understanding` görüntü sınıflandırma deneylerini yansıtacak biçimde eğitim görüntülerindeki rastgele etiketlere sıfır hatayla uyum sağladı. (Bu deneyler on sınıflı birkaç etiketlemeyi sınadığı için biçimsel bir ispattan ziyade ampirik kanıt niteliğindedir.) Bu durumda kayıp sınıfı karmaşıklığının iki katı $1$'e yakın çıkar ve :eqref:`eq_mdl-rademacher-bound` her türlü test hatasına izin verir. Buna karşın bire bir aynı ağ gerçek etiketler üzerinde eğitildiğinde iyi genelleme yapar. Dolayısıyla test hatasını yöneten mekanizma her ne ise tüm fonksiyon sınıfı üzerindeki hiçbir en kötü durum sınırına görünmez: veriye, optimize ediciye ve eğitimin ulaştığı belirli çözüme bağlıdır. Bunun nasıl işlediğini görmek için öğrenilen çözümün kapalı formda çözümlenebildiği bir modele geçiyoruz.

<!--en:205cc8f0-->
## Aradeğerleme ve Çift İniş

<!--en:9b28a140-->
:numref:`subsec_double_descent` içinde gizli katmanı rastgele ilklemesinde dondurulmuş bir ağın $h$ genişliğini taramıştık. Test hatası tam olarak aradeğerlemenin ilk kez mümkün hale geldiği ve gizli gösterimin en küçük tekil değerinin çöktüğü $h=n$ eşiğinde sıçrama yapmış, ardından $h$ büyümeye devam ettikçe yeniden inişe geçmişti. Burada düzeneğin her parçasının açıkça hesaplanabildiği yapay veri üzerinde aynı inşayı yeniden kuruyor ve ana metnin anlatımına iki bileşen ekliyoruz: uydurulan ağırlıklar için tekil değerler cinsinden kapalı formda bir formül ve test hatasının gerçek hedeften kaynaklanan kısım ile etiket gürültüsünden kaynaklanan kısma ayrışımı. Öznitelikler dondurulmuş bir $\mathbf V$ rastgele matrisiyle $\boldsymbol\phi(\mathbf x)=\mathrm{ReLU}(\mathbf V\mathbf x)$ biçimindedir (*rastgele öznitelikler* modeli olarak bilinir :cite:`Rahimi.Recht.2007`) ve yalnızca doğrusal $\mathbf w$ çıktı katmanını uydururuz. İlk okumadaki okurlar bölümün akışını yitirmeden bu kısmı atlayabilir.

<!--en:40c58eab-->
### En Küçük Normlu Aradeğerleyici

<!--en:311f313e-->
$p=n$ aradeğerleme eşiğinin neden bu kadar çarpıcı davrandığını anlamak için çözümü kapalı formda yazalım. $p$ öznitelik ve $n$ eğitim noktasıyla eğitim öznitelik vektörlerini $\boldsymbol\Phi\in\mathbb{R}^{n\times p}$ matrisinin satırları olarak üst üste dizin ve $\mathbf w=\boldsymbol\Phi^+\mathbf y$ çözümünü uydurun. $p=n$ altında bu sıradan en küçük kareler çözümüdür; $p=n$ üzerinde ise en küçük Öklid normuna sahip aradeğerleyicidir.

<!--en:47cc6269-->
En küçük normlu aradeğerleyici çok sayıda aradeğerleyici arasından yapılmış keyfi bir seçim değildir: eğitimin bulduğu çözümdür. Karesel kaybın $\boldsymbol\Phi^\top(\boldsymbol\Phi\mathbf w-\mathbf y)$ gradyanı eğitim öznitelik vektörlerinin bir birleşimidir; dolayısıyla $\mathbf w=\mathbf 0$ noktasından başlatılan gradyan inişi hiçbir zaman $\boldsymbol\Phi$ matrisinin satır uzayından ayrılmaz. O satır uzayındaki tek aradeğerleyici $\boldsymbol\Phi^+\mathbf y$ olup norm üzerinde hiçbir ceza terimi bulunmasa bile gradyan inişi ona yakınsar. Bir optimize edicinin veriye eşit derecede iyi uyan pek çok çözüm arasından belirli bir çözümü tercih etmesine *örtük yanlılığı* denir.

<!--en:349521ab-->
Tekil değer ayrışımı her üç rejimi de (eşiğin altı, eşik ve eşiğin üstü) aydınlatır. $\boldsymbol\Phi$ matrisinin $q=\min(n,p)$ tam kertesine ve $\sigma_1\ge\cdots\ge\sigma_q>0$ ile $\boldsymbol\Phi=\sum_{i=1}^q\sigma_i\mathbf u_i\mathbf v_i^\top$ tekil değer ayrışımına sahip olduğunu varsayalım. Bu durumda sözde ters çözümü şöyledir:

<!--en:61f45455-->
$\mathbf y$ vektörünün bir $\mathbf u_i$ sol tekil vektörü doğrultusundaki her bileşeni kendi $\sigma_i$ tekil değerine bölünür; dolayısıyla en küçük tekil değer olan $\sigma_{\min}=\sigma_q$ en güçlü yükseltici görevi görür. $\mathbf y$ vektörünün $\mathbf u_q$ boyunca düşen bileşeni her ne ise $1/\sigma_{\min}$ çarpanıyla büyütülerek $\mathbf w$ içine girer ve bu yükseltme hem etiket gürültüsünü hem de gerçek hedefin özniteliklerce zayıf yaklaşıklandırılan kısmını vurur.

<!--en:31217cda-->
$p<n$ olduğunda uydurulan $\boldsymbol\Phi\mathbf w$ tahminleri yalnızca $\mathbf y$ vektörünü $\mathbf u_i$ vektörlerinin gerdiği $p$ boyutlu alt uzaya izdüşürür ve kalanı eğitim artığı olarak bırakır. Ancak $p=n$ noktasında bu $n$ doğrultu tüm $\mathbb{R}^n$ uzayını gerer: uyum tam hale gelir ve zayıf temsil edilen bileşeni soğuracak hiçbir artık kalmaz. Rastgele bir ReLU öznitelik kare matrisi neredeyse kesin olarak tersinirdir ama nadiren *iyi* koşulludur: en küçük tekil değeri genellikle çok küçüktür ve :numref:`subsec_mdl-condition-number` içindeki koşul sayısı çözümlemesi uyarınca çözüm $\mathbf v_q$ doğrultusu boyunca çok uzaklara fırlar. $p=n$ ötesinde öznitelik eklemek matrise $\mathbb{R}^n$ uzayını germek için ek alan tanır ve $\sigma_{\min}$ yeniden yukarı tırmanır.

<!--en:3f81429f-->
Eşiğin ötesinde, öznitelik kümeleri iç içe olduğu sürece ($(p+1)$ öznitelikli model önceki $p$ özniteliğin tamamını koruyup bir yenisini eklediğinde) öznitelik ekledikçe çözüm normu yalnızca azalabilir. Bu sonuç :numref:`subsec_double_descent` içindeki sıfırla genişletme argümanından çıkar: yeni özniteliğe sıfır ağırlık atamak en küçük normlu $p$ öznitelikli aradeğerleyiciyi bire bir aynı norma sahip geçerli bir $(p+1)$ öznitelikli aradeğerleyiciye dönüştürür; dolayısıyla yeni minimum norm daha büyük olamaz. Bu monotonluğun tam aradeğerlemeye dayandığına dikkat edin. $p=n$ altında en küçük kareler uyumu aradeğerleme yapmaz ve normu gerçekte $p$ ile *büyür*: aşağıdaki taramada $p=2$ değerinde kabaca $0.5$ düzeyinden $p=15$ değerinde neredeyse $2$ düzeyine tırmanır.

<!--en:c33a0f68-->
Doğrusal sınıf sınırımız tarama boyunca izlenecek doğal bir büyüklüğe işaret eder: uydurulan ağırlıkları içeren en küçük küre için $Br/\sqrt n$ ifadesine karşılık gelen $\|\mathbf w\|\cdot\max_i\|\boldsymbol\phi(\mathbf x_i)\|/\sqrt n$ *kapasite çarpımı*. Bu tarama sınırlı bir sınıflandırma kaybı yerine sınırsız regresyon hedefleri üzerinde karesel kayıp kullandığı için bunu biçimsel bir sınır olarak değil, yalnızca bir tanı aracı olarak ödünç alıyoruz. Eşiğin ötesinde $\|\mathbf w\|$ küçülürken öznitelik yarıçapı $\sqrt p$ gibi büyür; bu nedenle çarpımın net davranışı önceden aşikar değildir.

<!--en:2e47432d-->
### Çift İniş Taraması

<!--en:e42d6931-->
Somut bir problem üzerinde bu büyüklüklerin birlikte nasıl hareket ettiğini izleyelim. $d=15$ boyutta $\|\boldsymbol\beta\|=1$ olan doğrusal bir $y=\langle\boldsymbol\beta,\mathbf x\rangle$ öğretmen modelden $0.1$ standart sapmalı Gauss etiket gürültüsüyle $n=40$ eğitim noktası çekiyoruz. İç içe ReLU rastgele öznitelikleri oluşturuyor ve doğrusal çıktı katmanını `pinv` ile uydurarak $p=40$ altında en küçük kareler çözümünü, üzerinde ise en küçük normlu aradeğerleyiciyi elde ediyoruz. Eşikteki tepe noktasının keskin biçimde çözünmesi için $p=39$, $40$ ve $41$ değerlerini de dahil ederek $p$ sayısını $2$ ile $400$ arasında tarıyoruz. Her $p$ değerinde test ortalama karesel hatasını (MSE), eğitim MSE değerini, $\|\mathbf w\|$ normunu, $\sigma_{\min}$ tekil değerini ve kapasite çarpımını; ayrıca :numref:`subsec_mdl-benign-overfitting` içinde çözümlenen iki test hatası bileşenini kaydediyoruz: *temiz kısım* (gürültüsüz etiketlere uyumun test hatası) ve *gürültü kısmı* (etiket gürültüsünün eklediği test hatası). Bağımsız 20 deneme üzerinden medyan almak eğrileri okunaklı tutar.

<!--en:0fc6fdc4-->
Aşağıdaki şekil test MSE değerinin, çözüm normunun ve kapasite çarpımının medyanlarını logaritmik eksenlerde çizer.

<!--en:8540aa71-->
Aşağıdaki tablo yedi temsili öznitelik sayısında tam dökümü yazdırır. Son iki sütunu :numref:`subsec_mdl-benign-overfitting` içinde ele alınır, son satır ise doğrudan ham girdiler üzerinde en küçük kareler uyumu yapan klasik referans modeli bildirir.

<!--en:72a78b8b-->
Tablo en iyi üç rejimde okunur: eşiğin altında, eşikte ve eşiğin ötesinde.

<!--en:94b8a861-->
*Eşiğin altında* model eğitim noktalarından daha az parametreyle klasik biçimde davranır. Test hatası önce $p=2$ değerinde kabaca $1$ düzeyinden $p=15$ yakınında yaklaşık $0.65$–$0.85$ aralığına düşer, ardından $p$ değeri $40$ eşiğine yaklaştıkça yeniden tırmanarak tanıdık klasik U eğrisini çizer. Herhangi bir şeyi bu rejimle karşılaştırmadan önce iki uyarı elzemdir. Birincisi, en iyi noktasında bile bu klasik uyum zayıftır: hedeflerin varyansı $1$'dir (her zaman sıfır tahmin etmenin hatası); dolayısıyla U eğrisinin minimumu varyansın yaklaşık üçte birinden fazlasını gideremez. İkincisi, çok daha iyi bir klasik model mevcuttur. Gerçek öğretmen 15 ham girdide doğrusal olduğundan bu ham girdiler üzerindeki sıradan en küçük karelerin beklenen test hatası $0.01\cdot15/(40-15-1)\approx0.006$ olur ($d=15$ için gürültü varyansı çarpı $d/(n-d-1)$) ve çıktının son satırı bunu doğrular. Rastgele öznitelikler modeli tasarımı gereği dezavantajlıdır: doğrusal bir fonksiyonu ReLU sırtlarından yeniden kurmak zorundadır ve kırk nokta bunun için çok azdır.

<!--en:2a9de28e-->
*Eşikte* üç sütun eşzamanlı hareket eder. Eğitim hatası $p=38$ değerinde birkaç çarpı $10^{-3}$ düzeyinden kabaca $10^{-28}$ düzeyine, yani kayan nokta hassasiyetine kadar tam aradeğerlemeye çakılır. Aynı anda en küçük tekil değer $p=38$ veya $p=42$ değerlerindekinden birkaç kat daha küçük olan $0.01$–$0.04$ civarına düşer. :eqref:`eq_mdl-svd-interpolant` ifadesi $\sigma_{\min}$ değerine böldüğü için çözüm patlar: $\|\mathbf w\|$ normu $10$ ile $30$ arasına fırlar ve test MSE değeri U eğrisi minimumunun bir ila iki büyüklük mertebesi üzerine, $10$ ile $70$ arasına sıçrar. Bu aralıklar geniştir; çünkü tıpkı $\mathbb{E}[1/\sigma_{\min}^2]=\infty$ olan bir Gauss kare matrisinde olduğu gibi tepe noktası ağır kuyrukludur ve 20 deneme üzerinden alınan medyan bile çalıştırmadan çalıştırmaya belirgin biçimde dalgalanır.

<!--en:4046b56c-->
*Eşiğin ötesinde* sıçrayan her şey yeniden aşağı iner. En küçük tekil değer $p=400$ değerinde kabaca $2.8$ düzeyine toparlanır. Sıfırla genişletme argümanının güvence altına aldığı üzere $\|\mathbf w\|$ her denemede (yalnızca medyanlarda değil) monoton olarak azalır ve yaklaşık $0.4$ düzeyine ulaşır. Test MSE değeri de onu izleyerek $p=80$ için yaklaşık $0.2$ ve $p=400$ için $0.04$–$0.07$ aralığına düşer. Bu sırada bir sütun tamamen sessizliğe bürünür: eğitim hatası $p=40$ sonrasındaki her yerde (kayan nokta hassasiyeti dahilinde) sıfırda oturur; dolayısıyla test hataları bir büyüklük mertebesinden fazla ayrıldığı halde eğitim kaybına dayalı hiçbir ölçüt $p=42$ ile $p=400$ durumlarını birbirinden ayırt edemez. Oysa çözüm normu, $\sigma_{\min}$ ve kapasite çarpımının tümü bunları açıkça ayırır.

<!--en:e1f9c350-->
Peki bu tarama gerçekte neyi kanıtlar? Çarpıcı eğrinin ilk bakışta düşündürebileceğinden daha azını. İç içe rastgele öznitelikler ailesinin içinde en geniş model, tüm etiket gürültüsünü ezberlediği noktanın çok ötesinde bile en iyi eksik parametreli model dahil daha dar her modeli kabaca on kat farkla geçer. Bu gerçek ve şaşırtıcı bir olgudur. Ne var ki yine de ham girdiler üzerindeki sıradan en küçük karelere bir on kat farkla kaybeder. Aradeğerleyen bir modelin iyi belirlenmiş küçük bir modeli geçip geçemeyeceği ayrı bir sorudur ve burada yanıt hayırdır.

<!--en:8fd4a639-->
Kapasite çarpımı $p=40$ noktasında 10 ila 35 yakınında tepe yapar ve $p=400$ değerinde yeniden kabaca $1.2$–$1.3$ düzeyine düşer. Test eğrisinin biçimini yansıtır, ancak onu bir genelleme sertifikasıyla karıştırmamalıyız: bu bölümdeki hiçbir teorem sınırsız karesel kaybı kapsamaz, çarpım hedeflerin yeniden ölçeklenmesine karşı değişmez değildir ve $B$ veriyi görmeden önce sabitlenmek yerine uydurulan çözümden okunmuştur.

<!--en:206b889c-->
Son olarak tepe noktasına yol açan şeyin etiket gürültüsü *olmadığına* dikkat edin. Taramayı `noise = 0` ile yeniden çalıştırmak neredeyse aynı yükseklikte bir tepe üretir ve tablo bunun nedenini gösterir: $p=40$ noktasında test hatasının temiz kısmı zaten gürültü kısmından büyüktür, çoğu zaman birkaç kat daha büyüktür. Doğrusal bir öğretmen ReLU özniteliklerinin sonlu bir birleşimi olarak yazılamadığı için $\sigma_{\min}$ değerinin böldüğü şey $\mathbf u_q$ doğrultusundaki yaklaşıklama hatasıdır. Öğretmeni ilk on özniteliğin tam bir doğrusal birleşimiyle değiştirip gürültüyü kaldırırsak tepe noktası bütünüyle ortadan kalkar (Alıştırma :exref:`ex_mdl-generalization-bounds-square-case`).

<!--en:fdd6b019-->
### Zararsız Aşırı Öğrenme

<!--en:f1bc5ab2-->
Geriye tek bir bilmece kalır. $p=400$ değerinde model her gürültülü eğitim etiketini sıfır artıkla aradeğerlediği halde taramadaki en düşük test hatasına ulaşır. Gürültüye uyum sağlamak orada neden bu kadar az hasar verir?

<!--en:9e2591f8-->
Test hatasını hesaplanabilir iki parçaya ayırarak bu soruyu yanıtlayabiliriz. Gürültülü eğitim etiketlerini, $\mathbf y_0$ gürültüsüz etiketler ve $\boldsymbol\xi$ örnek başına $\sigma_\xi^2=0.01$ varyanslı bağımsız gürültü olmak üzere $\mathbf y=\mathbf y_0+\boldsymbol\xi$ biçiminde yazın. Sözde tersin doğrusallığı gereği $\mathbf w=\boldsymbol\Phi^+\mathbf y_0+\boldsymbol\Phi^+\boldsymbol\xi$ olur; dolayısıyla test tahminleri $\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\mathbf y_0+\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\boldsymbol\xi$ biçiminde ikiye ayrılır. $\boldsymbol\xi$ sıfır ortalamalı olduğundan çapraz terim beklentide düşer ve $n_{\mathrm{te}}$ test noktası üzerindeki beklenen test MSE değerinin tam bir ayrışımını bırakır:

<!--en:759513ff-->
Tablomuzun `clean` ve `noise` sütunları bu iki terimi yazdırır. $p=40$ noktasında gürültü kısmı kabaca $1$ ila $4$ düzeyindedir ($0.01$ olan etiket gürültüsü varyansının yüz katı veya daha fazlası) ve temiz kısım bundan da büyüktür. Daha $p=42$ olduğunda gürültü kısmı onda birkaç düzeyine, $p=80$ değerinde yaklaşık $0.02$ düzeyine ve $p=400$ değerinde $0.01$ değerinin hemen altına iner. Aynı aralık boyunca temiz kısım tepedeki yaklaşık 8–60 düzeyinden $p=400$ noktasında yaklaşık $0.05$ düzeyine geriler; yani eşik sonrasındaki iyileşmenin büyük bölümü hedefi daha iyi yaklaşıklandırmaktan gelir.

<!--en:24508430-->
$p=40$ noktasındaki sıçramayı yaratan düzeneğin ta kendisi olan küçük tekil değerlere bölme işlemi $p=400$ değerinde neden neredeyse zararsız hale gelir? :eqref:`eq_mdl-svd-interpolant` uyarınca $\mathbf u_i$ boyunca uzanan bir gürültü bileşeni, $\mathbf v_i$ doğrultusunda $1/\sigma_i$ ile ölçeklenerek ağırlıklara girer ve bir test tahminini test özniteliğinin $\mathbf v_i$ doğrultusundaki bileşeniyle orantılı biçimde kaydırır. $\|\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\|_F^2=\sum_i\|\boldsymbol\Phi_{\mathrm{te}}\mathbf v_i\|^2/\sigma_i^2$ eşitliğini $\sigma_i^2=\|\boldsymbol\Phi\mathbf v_i\|^2$ ile birlikte kullandığımızda $p\ge n$ için gürültü kısmı şu aydınlatıcı biçimi alır:

<!--en:d7d7a973-->
yani gürültü varyansı çarpı her $\mathbf v_i$ sağ tekil doğrultusu boyunca ortalama karesel test öznitelik enerjisinin ortalama karesel eğitim öznitelik enerjisine oranının ortalaması. Çok küçük bir $\sigma_i$ tekil değeri yalnızca test girdileri aynı doğrultuda kayda değer enerji taşıdığında sorun çıkarır. $p=n$ noktasında çok küçük bir $\sigma_{\min}$ değeri kırk eğitim noktasının bir rastlantısıdır: $\mathbf v_q$ doğrultusunda test öznitelikleri ortalama kare bakımından genellikle eğitim özniteliklerinden binlerce kat büyüktür. Buna karşılık $p=400$ noktasında küçük bir $\sigma_i$, özniteliklerin hem eğitim hem de test noktaları için küçük kaldığı bir doğrultuyu işaretler. Tablonun son iki sütunu bunu doğrular: `ratio_q` ($\mathbf v_q$ boyunca) yalnızca yaklaşık $2$ iken `ratio` (tüm doğrultular üzerindeki ortalama) $1$ değerinin hemen altında oturur; böylece küçük paydayı küçük bir pay dengeler. Aşırı öğrenmeye *zararsız* denmesinin anlamı budur. Zararsız sözcüğünün sıfır değil *sınırlı* anlamına geldiğine dikkat edin: $p=400$ değerinde tahminler hâlâ kabaca tek bir gürültülü eğitim etiketinin varyansını taşır.

<!--en:2c3e834c-->
:citet:`Bartlett.Long.Lugosi.Tsigler.2020`, Alıştırma :exref:`ex_mdl-concentration-generalization-benign-spectra` içinde doğrudan hesaplanan girdi kovaryans matrisinin iki etkin kertesi aracılığıyla doğrusal regresyon için bu olguyu kesinleştirir. Derin sinir ağlarında ise özniteliklerin kendisi öğrenilir ve spektrumları eğitim boyunca evrilir; bu yüzden eğitilmiş bir ağın test hatasını ilk ilkelerden öngören bir kuram henüz ulaşılamaz durumdadır. Bu bölümdeki her biçimsel sınır veriyi görmeden önce seçilen bir sınıftaki en kötü fonksiyonu kapsarken, sahaya sürdüğümüz tahminci bir optimize edicinin bulduğu belirli çözümdür. Yalnızca fonksiyon sınıfına değil, algoritmaya ve veriye bağlı güvencelerle bu boşluğu kapatmak bu bölümün geride bıraktığı temel açık sorudur.

<!--en:30ac03ff-->
## Özet

<!--en:ef788a32-->
Veriden önce sabitlenmiş tek bir fonksiyona yönelik yoğunlaşma sınırı, örneklem üzerinde en yüksek puanı aldığı için seçilen bir modeli kapsamaz. Düzgün yakınsama, sınıftaki her fonksiyonun tahmin hatasını aynı anda sınırlayarak bu boşluğu kapatır. Sonlu bir $\mathcal F$ sınıfı için Hoeffding eşitsizliği ve birleşim sınırı bunu $t$ toleransında $\log|\mathcal F|/(2t^2)$ ek örnek maliyetiyle başarır. Sonsuz sınıflar için bir hayalet örneklemle yapılan simetrikleştirme en kötü durum farkını rastgele işaretlerle korelasyona indirger ve ampirik riske kayıp sınıfının Rademacher karmaşıklığının iki katını ekler. Norm sınırlı doğrusal modeller ($\|\mathbf w\|_2\le B$, $\|\mathbf x_i\|_2\le r$) için bu karmaşıklık boyuttan bağımsız olarak en fazla $Br/\sqrt n$ değerindedir. Düzgün yakınsama, rastgele etiketlere uyum sağlayan derin ağlar gibi keyfi işaret örüntülerini aradeğerleyecek kadar esnek sınıflarda sınırına dayanır ve bu noktada sınır içi boş hale gelir. Rastgele öznitelikler taramamız bu rejimde genellemenin neden yine de başarılı olabildiğini gösterir: test hatası $\sigma_{\min}$ değerinin çöktüğü yerde sıçrar ve en küçük normlu aradeğerleyici küçüldükçe düşer; bunlar tüm fonksiyon sınıfının değil, öğrenilen çözümün özellikleridir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:a03642eb-->
1. **McDiarmid eşitsizliği.** ● :citet:`McDiarmid.1989` tarafından kanıtlanan eşitsizlik, Hoeffding eşitsizliğini toplamlardan *sınırlı farklara* sahip fonksiyonlara genişletir. $g(x_1,\ldots,x_n)$ fonksiyonunun yalnızca $i$. argümanını değiştirmenin değerini en fazla $c_i$ kadar oynattığını ve $X_1,\ldots,X_n$ değişkenlerinin bağımsız olduğunu varsayalım. Bu durumda

   $$P\bigl(g(X_1,\ldots,X_n)-\mathbb{E}[g(X_1,\ldots,X_n)]\ge t\bigr)\le\exp\left(-\frac{2t^2}{\sum_{i=1}^n c_i^2}\right),$$

   olur ve aynı sınır alt kuyruk için de geçerlidir. İspatı martingalleri kullanan bu ifadeyi doğru kabul edin.
    1. Buradan bağımsız $X_i\in[a_i,b_i]$ terimlerinin ortalaması için Hoeffding eşitsizliğini geri elde edin.
    1. $[0,1]$ aralığında değer alan bir $\mathcal G$ kayıp sınıfı için $\Phi(S)=\sup_{g\in\mathcal G}\bigl(R(g)-\hat R_S(g)\bigr)$ olsun. $\Phi$ fonksiyonunun $c_i=1/n$ sınırlı farklarına sahip olduğunu gösterin. McDiarmid eşitsizliğini metindeki $\mathbb{E}_S[\Phi(S)]\le 2\mathfrak R_n(\mathcal G)$ simetrikleştirme sınırıyla birleştirerek :eqref:`eq_mdl-rademacher-bound` bağıntısını türetin.
    1. $[0,1]$ aralığındaki veriler için örneklem ortalamasının sınırlı farkları $1/n$ olur. $[0,1]$ içinde tek bir noktayı değiştirmenin örneklem medyanını $1$ kadar oynattığı tek sayı $n$ boyutlu bir örneklem kurun. Bu sonuç, :numref:`sec_mdl-statistics` içindeki medyanın bootstrap tahminine hata çubuğu koymak amacıyla McDiarmid eşitsizliğini kullanmak açısından ne anlama gelir?
   :exlabel:`ex_mdl-concentration-generalization-mcdiarmid-s-inequality`

<!--en:89033090-->
1. **Massart lemması ve $\ell_1$ küreleri.** ● Sonlu sınıflar için Massart lemması ve $\ell_1$ sınırlı doğrusal sınıfların Rademacher karmaşıklığı, alt-Gauss değişkenlerinin beklenen maksimumuna ilişkin tek bir sınıra dayanır.
    1. $Z_1,\ldots,Z_N$, bağımsız olması gerekmeyen ama tüm $\lambda$ değerleri için $\mathbb{E}[e^{\lambda Z_j}]\le e^{\lambda^2\sigma^2/2}$ sağlayan $\sigma^2$ varyans vekilli merkezlenmiş alt-Gauss değişkenleri olsun. $e^{\lambda \mathbb{E}[\max_j Z_j]}$ ifadesini $\sum_j \mathbb{E}[e^{\lambda Z_j}]$ ile sınırlayıp $\lambda>0$ üzerinden optimize ederek $\mathbb{E}[\max_j Z_j]\le\sigma\sqrt{2\log N}$ olduğunu gösterin. Buradan $[-1,1]$ aralığında değer alan sonlu bir sınıf için $\widehat{\mathfrak R}_S(\mathcal F)\le\sqrt{2\log|\mathcal F|/n}$ Massart lemmasını çıkarın.
    1. Tüm $i$ indisleri için $\|\mathbf x_i\|_\infty\le r$ olmak üzere $\mathcal F=\{\mathbf x\mapsto\langle\mathbf w,\mathbf x\rangle:
       \|\mathbf w\|_1\le B\}$ olsun. Cauchy–Schwarz yerine $\sup_{\|\mathbf w\|_1\le B}\langle\mathbf w,\mathbf
       v\rangle=B\|\mathbf v\|_\infty$ ikiliğini koyarak :eqref:`eq_mdl-linear-rademacher` ispatını izleyin ve $\widehat{\mathfrak R}_S(\mathcal F)\le Br\sqrt{2\log(2d)/n}$ olduğunu gösterin. Şimdi $d$ boyutu neden devreye girer ve neden yalnızca logaritmik olarak girer?
    1. Girdiler $\{-1,+1\}^d$ içinde yer alsın ve hedef ağırlık vektörünün her biri $\pm1$ değerine eşit sıfırdan farklı $k$ elemanı bulunsun. Her ikisini de hedefi içeren en küçük $B$ yarıçapıyla alarak (b) şıkkındaki sınırı :eqref:`eq_mdl-linear-rademacher` ile karşılaştırın. $d=10^4$ olduğunda hangi $k$ değerleri için $\ell_1$ sınırı daha küçüktür?
   :exlabel:`ex_mdl-concentration-generalization-massart-l1`

<!--en:0eb0b0ad-->
1. **Marj sınırı.** ● $\|\mathbf x\|_2\le r$ ile $\mathcal F=\{\mathbf x\mapsto\langle\mathbf
   w,\mathbf x\rangle:\|\mathbf w\|_2\le B\}$, etiketler $y\in\{-1,+1\}$ olsun ve sabit bir $\gamma>0$ için $\phi_\gamma(u)=\min\{1,\max\{0,1-u/\gamma\}\}$ rampa kaybı $u=yf(\mathbf x)$ marjı üzerine etki etsin.
    1. $\phi_\gamma(yf(\mathbf x))$ değerinin en az $\mathbf 1\{yf(\mathbf x)\le 0\}$ biçimindeki 0-1 kaybı kadar olduğunu ve $\phi_\gamma$ fonksiyonunun $(1/\gamma)$-Lipschitz olduğunu gösterin. Her $f(\mathbf x_i)$ tahminini sabit bir $y_i$ etiketiyle çarpmanın $\widehat{\mathfrak R}_S(\mathcal F)$ değerini değiştirmediğini gösterin.
    1. (a) şıkkını, :eqref:`eq_mdl-contraction` daralma lemmasını, :eqref:`eq_mdl-rademacher-bound` ve :eqref:`eq_mdl-linear-rademacher` ifadelerini birleştirerek :eqref:`eq_mdl-margin-bound` bağıntısını elde edin. $n=50{,}000$ ve $\delta=0.05$ için karmaşıklık ve güven terimlerinin toplamını $0.1$ altında tutan en büyük $Br/\gamma$ oranını bulun.
    1. Sınır veri çekilmeden önce sabitlenmiş bir $B$ yarıçapı için geçerliyken, eğitilmiş bir ağırlık vektörünün normu ancak sonradan bilinir. Sınırı her $j\ge1$ için $B_j=2^j$ yarıçapı ve $\delta_j=\delta/(j(j+1))$ güven düzeyiyle uygulayın ve $j$ üzerinden birleşim sınırı alın. Veriyi gördükten sonra seçilen $\|\mathbf w\|>1$ koşuluna sahip bir ağırlık vektörü için geçerli olan sınırı yazın. Yarıçapı seçme serbestliğinin karmaşıklık teriminde en fazla $2$ çarpanına ve $\sqrt{\log\log\|\mathbf w\|/n}$ mertebesinde ek bir terime mal olduğunu gösterin.
   :exlabel:`ex_mdl-concentration-generalization-margin-bound`

<!--en:4f5adf8b-->
1. [code] **Rastgele işaretlere uyum.** ● :numref:`subsec_mdl-coin-flips-code` içindeki ikinci hücre, $p=2n$ standart Gauss özniteliği üzerinde $\mathbf w=\boldsymbol\Phi^+\boldsymbol\varepsilon$ ile $2{,}000$ adet $\boldsymbol\varepsilon\in\{-1,+1\}^n$ işaret vektörüne uyum yapar ve uyumların normlarını ölçer.
    1. $p<n$ olsun ve $\boldsymbol\Phi$ tam sütun kertesine sahip olsun. İşaretler üzerinden $\frac1n\sum_i\varepsilon_i(\boldsymbol\Phi\mathbf w)_i$ korelasyonunun beklentisinin $p/n$ olduğunu gösterin. $\boldsymbol\Phi\boldsymbol\Phi^+$ matrisi bir izdüşümdür.
    1. $p>n$, $r$ değeri $\boldsymbol\Phi$ matrisinin en büyük satır normu ve $B$, $\{\|\mathbf w\|\le B\}$ sınıfı her işaret vektörünün bir aradeğerleyicisini içerecek kadar büyük olsun. Bu durumda $Br/\sqrt n$ değerinin neden $1$'den küçük olamayacağını açıklayın. $p>n+1$ koşulunu sağlayan standart Gauss dağılımlı bir $\boldsymbol\Phi$ için $\mathbb{E}[(\boldsymbol\Phi\boldsymbol\Phi^\top)^{-1}]=\mathbf I_n/(p-n-1)$ eşitliği geçerlidir. Bu özdeşliği kullanarak tipik $\|\mathbf w\|$ değerini ve tipik $\|\mathbf w\|$ çarpı tipik $\boldsymbol\Phi$ satır normunun $\sqrt n$ değerine bölümünü $p$ ve $n$ cinsinden öngörün.
    1. Hücreyi $n=50$ ve $p\in\{10,25,45,55,100,400,1000\}$ için yeniden çalıştırın ($p<n$ için norm yerine korelasyonu yazdırın) ve (a) ile (b) şıklarıyla karşılaştırın. $p\to\infty$ iken (b) şıkkındaki kapasite değerine ne olur ve en büyük satır normunu kullanan sürüm neden $1$'in üzerinde kalır?
   :exlabel:`ex_mdl-concentration-generalization-fitting-random-signs`

<!--en:dbecd714-->
1. [code] **Liderlik tablosu saldırısı.** ●● Bir liderlik tablosu, $\mathbf y\in\{0,1\}^n$ etiketli $n=4{,}000$ örnekten oluşan ayrılmış bir küme üzerinde gönderilen her etiket vektörünün 0-1 kaybını bildiriyor. :citet:`Blum.Hardt.2015` tarafından tanımlanan *güçlendirme saldırısı* görev hakkında hiçbir bilgi kullanmaz: tekdüze rastgele $k$ etiket vektörü gönderin, bildirilen kaybı en fazla $\tfrac12$ olanları tutun ve bunların koordinat bazında çoğunluk oyunu gönderin. Yeni veri üzerinde çoğunluk oyunun kaybı $\tfrac12$ olur.
    1. Tekdüze rastgele $\mathbf y$ ve $k\in\{10,30,100,300,1000,3000\}$ için saldırıyı gerçekleştirin ve çoğunluk oyunun bildirilen kaybını kaydedin. $\tfrac12$ değerinden uzaklığını, $\delta=0.05$ düzeyinde önceden kayıtlı $k+1$ modellik bir havuz için :eqref:`eq_mdl-finite-class` bağıntısının izin verdiği sapmayla karşılaştırın. Hangi $k$ değerinden itibaren saldırı bu sapmayı aşar ve önermenin hangi hipotezini ihlal eder?
    1. :citet:`Blum.Hardt.2015` bildirilen kaybın $\tfrac12-\Omega(\sqrt{k/n})$ olduğunu kanıtlar ancak sabiti vermez. Gauss yaklaşıklamalarıyla bunu sezgisel olarak türetin: tutulan bir vektörün $\mathbf y$ ile beklenen fazladan uyuşmasını, ardından yaklaşık $k/2$ böyle vektörün çoğunluğunun tek bir koordinatta doğru olma olasılığını tahmin edin. Bulduğunuz sabiti (a) şıkkındaki ölçümlerle karşılaştırın.
    1. :citet:`Blum.Hardt.2015` tarafından önerilen *Merdiven* düzeneği yalnızca bir gönderim açıklanan en iyi puanı bir $\eta$ adımından daha fazla geçtiğinde yeni bir puan açıklar, bunu $\eta$ katına yuvarlar ve aksi halde önceki puanı tekrarlar. Merdiven düzeneğine karşı saldırgan yalnızca açıklanan puanı düşüren vektörleri tutabilir. Her ikisini de $\eta\in\{0.005,0.01\}$ ve $k\in\{100,1000,3000\}$ için gerçekleştirin. Çoğunluk oyu şimdi $\tfrac12$ değerinin ne kadar altına iner ve bu sonuç (a) şıkkındaki sapmayla nasıl karşılaştırılır?
   :exlabel:`ex_mdl-concentration-generalization-leaderboard-attack`

<!--en:dcb17416-->
1. [code] **Kare matris durumu.** ● :numref:`subsec_mdl-double-descent-example` içindeki çift iniş deneyinin taramasını kullanın.
    1. Saklanan normlardan eşiğin altında iç içe geçme monotonluğunun bozulduğunu gösterin ve sıfırla genişletme argümanının orada neden uygulanamadığını açıklayın.
    1. $p=n$ noktasında $\mathbf w$ vektörünü :eqref:`eq_mdl-svd-interpolant` boyunca ayrıştırın. Denemeler üzerinden medyan olarak en küçük tekil doğrultunun $|\langle\mathbf u_n,\mathbf y\rangle|/\sigma_{\min}$ katsayısını $\|\mathbf w\|$ değerinin yanında bildirin. Tek başına bu doğrultu normun ne kadarlık payını taşır?
    1. Taramayı `noise = 0` ile yeniden çalıştırın. Ardından öğretmeni $\|\mathbf c\|=1$ ve gürültüsüz olmak üzere ilk on özniteliğin tam bir doğrusal birleşimi olan $y=\langle\mathbf c,\boldsymbol\phi_{1:10}(\mathbf x)\rangle$ hedefiyle değiştirin. İki eğriyi betimleyin. Her iki durumda $\sigma_{\min}$ neyi böler? Hedef yalnızca on özniteliği kullandığında öznitelikler eklendikçe en küçük normlu aradeğerleyici neden *kötüleşir*?
    1. (c) şıkkındaki hedefe $0.1$ standart sapmalı etiket gürültüsü ekleyin. Test hatası şimdi nerede en yüksektir, tepe noktası gürültü varyansıyla nasıl karşılaştırılır ve hata nerede en düşüktür?
   :exlabel:`ex_mdl-generalization-bounds-square-case`

<!--en:149b7556-->
1. [extended] **Zararsız spektrumlar.** ●● :citet:`Bartlett.Long.Lugosi.Tsigler.2020`, doğrusal regresyonda en küçük normlu aradeğerleyicinin ne zaman küçük fazladan riske sahip olduğunu, yani :numref:`subsec_mdl-benign-overfitting` içinde sözlü olarak betimlenen düzeneği karakterize eder. $\lambda_1\ge\lambda_2\ge\cdots$ ve $\boldsymbol\Sigma=\operatorname{diag}(\lambda_1,\ldots,\lambda_p)$ ile $\mathbf x\sim\mathcal N(\mathbf 0,\boldsymbol\Sigma)$, $\xi\sim\mathcal N(0,\sigma^2)$ ile $y=\langle\boldsymbol\theta^*,\mathbf x\rangle+\xi$ olsun; $n<p$ eğitim girdisini $\mathbf X\in\mathbb R^{n\times p}$ matrisinde üst üste dizin ve $\hat{\boldsymbol\theta}=\mathbf X^+\mathbf y$ tanımlayın. Fazladan risk $(\hat{\boldsymbol\theta}-\boldsymbol\theta^*)^\top\boldsymbol\Sigma
   (\hat{\boldsymbol\theta}-\boldsymbol\theta^*)$ ifadesidir.
    1. Gürültü üzerinden beklentisinin, $\mathbf P=\mathbf X^+\mathbf X$ olmak üzere $\boldsymbol\theta^{*\top}(\mathbf I-\mathbf P)\boldsymbol\Sigma
       (\mathbf I-\mathbf P)\boldsymbol\theta^*$ yanlılık terimi ile $\sigma^2\operatorname{tr}\bigl((\mathbf X^+)^\top\boldsymbol\Sigma
       \mathbf X^+\bigr)$ varyans teriminin toplamına eşit olduğunu gösterin. Her iki terimi de kodla gerçekleştirin; test kümesine gerek yoktur.
    1. Makalenin etkin kerteleri $\rho_k=\sum_{i>k}\lambda_i/\lambda_{k+1}$ ve $\varrho_k=\bigl(\sum_{i>k}\lambda_i\bigr)^2/\sum_{i>k}\lambda_i^2$ olarak tanımlanır. $k^*$, $\rho_k\ge bn$ koşulunu sağlayan en küçük $k$ olmak üzere varyans terimi sabit çarpanlar farkla $\sigma^2(k^*/n+n/\varrho_{k^*})$ mertebesindedir; $b=1$ alın. $n=100$, $\sigma=1$, birim normlu bir $\boldsymbol\theta^*$ içeren $\lambda_i=1$ değerli beş güçlü doğrultu ve $q\in\{100,300,10^3,3\cdot10^3,10^4\}$ için her biri $\lambda_i=1/q$ değerli $q$ zayıf doğrultu kullanın. Ölçülen varyansı $\sigma^2(k^*/n+n/\varrho_{k^*})$ ile karşılaştırın. $q=100$ değerinde ne olur ve neden?
    1. $p=40n$ noktasında kesilmiş $\lambda_i=i^{-\alpha}$ kuvvet yasası spektrumlarıyla $\alpha\in\{0.5,1,2\}$, $\boldsymbol\theta^*=\mathbf e_1$ ve $n\in\{50,100,200,400\}$ için deneyi tekrarlayın. Hangi spektrumlar için fazladan risk $n$ ile azalır? Diğerlerinde yanlılık mı yoksa varyans mı başarısız olur ve $\rho_0/n$, $k^*/n$ ile $n/\varrho_{k^*}$ bunu nasıl gösterir?
   :exlabel:`ex_mdl-concentration-generalization-benign-spectra`

<!--en:ff65f71d-->
1. **Genişlik değil normlar: iki katmanlı bir ağ.** ●● $\|\mathbf x_i\|\le r$ koşulunu sağlayan noktalar üzerinde $\mathcal F_1=\{\mathbf x\mapsto\mathrm{ReLU}(\langle\mathbf v,\mathbf x\rangle):\|\mathbf v\|_2\le B_2\}$ ve $\mathcal F_2=\{\mathbf x\mapsto\sum_{j=1}^hw_j\,\mathrm{ReLU}(\langle\mathbf v_j,\mathbf x\rangle):\|\mathbf w\|_1\le B_1,\ \|\mathbf v_j\|_2\le B_2\}$ sınıfları verilsin.
    1. $\widehat{\mathfrak R}_S(\mathcal F_1)\le B_2r/\sqrt n$ olduğunu gösterin.
    1. $\mathcal F_2$ sınıfının $\mathcal F_1\cup(-\mathcal F_1)$ dışbükey zarfının $B_1$ katının içinde kaldığını ve bir sınıfın dışbükey zarfını almanın ampirik Rademacher karmaşıklığını değiştirmediğini gösterin. İpucu: $\sum_jw_jf_j=\|\mathbf w\|_1\sum_j\frac{|w_j|}{\|\mathbf w\|_1}(\pm f_j)$.
    1. $0\in\mathcal F_1$ özelliğini kullanarak $\mathbb{E}_{\boldsymbol\varepsilon}\sup_{f\in\mathcal F_1}|\sum_i\varepsilon_if(\mathbf x_i)|\le2n\,\widehat{\mathfrak R}_S(\mathcal F_1)$ olduğunu gösterin ve buradan $\widehat{\mathfrak R}_S(\mathcal F_2)\le2B_1B_2r/\sqrt n$ sonucuna varın.
    1. $h$ genişliği sınırda görünmez. Bu sınır her iki katmandaki ağırlık sönümü hakkında ne söyler? :numref:`subsec_random_labels` içindeki rastgele etiket deneyini neden açıklamaz?
   :exlabel:`ex_mdl-generalization-bounds-two-layer-norm-bound`

<!--en:05c394e3-->
[Tartışmalar](https://d2l.discourse.group/t/36863)

<!--en:30f784c5-->
Genelleme Sınırları, Simetrikleştirme ve Rademacher Karmaşıklığı<br>**düzgün yakınsama · birleşim sınırı · hayalet örneklem simetrikleştirmesi · Rademacher karmaşıklığı · marj sınırları · çift iniş ve zararsız aşırı öğrenme**

<!--en:dcb2c367-->
::: {.slide title="1000 Adil Paranın En İyisi 66 Tura Gösterir"}

<!--en:81f68873-->
[Motivasyon ve Seçim Yanlılığı]{.kicker}

<!--en:dc098f08-->
- **Önceden belirlenmiş tek para ($m = 100$ atış):** Hoeffding eşitsizliği uyarınca tek bir adil para en az $95\%$ olasılıkla (tam değer $99.3\%$) $50 \pm 13.6$ tura aralığına ($[37, 63]$) düşer.

<!--en:67fec8a6-->
- **$k = 1{,}000$ adil paranın kazananını seçmek:** Tek başına her paranın $63$ turayı aşma olasılığı yalnızca $0.0033$ olsa da $1{,}000$ para arasından yaklaşık $3.3$ tanesinin bu eşiği geçmesi beklenir.

<!--en:464dbc26-->
- **Salt dalgalanma sinyal gibi görünür:** Her para tamamen adil olduğu halde kazanan para genellikle **$66$ tura** gösterir (denemelerin $90\%$ kadarında $[64, 69]$ aralığında).

<!--en:d3f8992d-->
::: {.slide title="Model Seçiminde Kazananın Lanetinin Benzetimi"}

<!--en:63718f6d-->
[Ampirik Doğrulama]{.kicker}

<!--en:3a274c7d-->
$1{,}000$ paralık deneyi $2{,}000$ kez tekrarlamak, tek paralık $95\%$ güven bandının seçim sonrası kazanana uygulandığında neredeyse her seferinde ($96\%\text{--}97\%$) başarısız olduğunu gösterir:

<!--en:a07ccea9-->
- **Doğrulama kümeleri yazı tura turnuvalarıdır:** Her hiperparametre yapılandırması veya eğitim kontrol noktası bir madeni para, her doğrulama örneği ise bir atıştır.

<!--en:5a42a8cb-->
- **Seçim ile örnekleme sırasını tersine çevirmek:** $S$ örneklemini gördükten *sonra* $\hat{f} = \operatorname{argmin}_{f \in \mathcal{F}} \hat{R}_S(f)$ seçtiğimizde, en elverişli aşağı yönlü dalgalanmayı sistematik olarak toplarız.

<!--en:e6cfd0f2-->
::: {.slide title="Noktasal Yoğunlaşmadan Düzgün Yakınsamaya"}

<!--en:0c02929b-->
[Bir Fonksiyon Sınıfı Üzerinde Supremum]{.kicker}

<!--en:a10bcbcd-->
- **Noktasal sınırlar neden çöker:** $\hat{f} = \operatorname{argmin}_{f \in \mathcal{F}} \hat{R}_S(f)$, $S$ örneklemine bağlı olduğundan ampirik riskteki en derin aşağı yönlü çukuru sistematik biçimde seçer.

<!--en:7408f311-->
- **Düzgün yakınsama çözümü:** Tüm $f \in \mathcal{F}$ üzerinden supremumu sınırlamak, $\hat{f}(S)$ dahil her adayı aynı anda güvence altına alır.

<!--en:8f014ddb-->
::: {.slide title="Sonlu Fonksiyon Sınıfları ve Birleşim Sınırı"}

<!--en:31179a44-->
[Aramanın Logaritmik Maliyeti]{.kicker}

<!--en:ccfb2568-->
- **Arama için logaritmik ceza:** Hoeffding eşitsizliğinin üstel kuyruğu altında $n = 10{,}000$ örnek üzerinde sabit $\lvert\mathcal{F}\rvert$ modeli taramak $95\%$ bandını $\pm 1.36\%$ ($1$ model) değerinden yumuşakça $\pm 2.38\%$ ($2{,}000$ model) ve $\pm 2.96\%$ ($10^6$ model) düzeyine genişletir.

<!--en:fe5849fc-->
- **Polinom kuyruklar çöker:** Chebyshev eşitsizliğinin $1/n$ kuyruğu altında $2{,}000$ model üzerindeki birleşim sınırı içi boş bir $\pm 100\%$ sınırı verir.

<!--en:a9fd9b2e-->
::: {.slide title="Tuzak: Uyarlamalı Liderlik Tabloları Birleşim Sınırını Bozar"}

<!--en:e7a166e0-->
[Uyarlamasız ve Uyarlamalı Sorgular]{.kicker}

<!--en:f46833e8-->
- **Uyarlamasız havuz ($\sqrt{\log k / n}$):** Ayrılmış küme puanlarını görmeden *önce* tüm $k$ adayı sabitlemek $k = 10^6$ için bile logaritmik birleşim sınırını korur.

<!--en:dab51e40-->
- **Uyarlamalı Blum–Hardt saldırısı ($\sqrt{k / n}$):** Her sorgudan sonra liderlik tablosunu incelemek, bir saldırganın $k$ rastgele yazı tura vektörü gönderip hatası $\le 1/2$ olanları tutmasına ve bunların çoğunluk oyunu almasına olanak tanır; gerçek hata $50\%$ kalırken ayrılmış küme hatasını $\frac{1}{2} - \Omega(\sqrt{k/n})$ düzeyine indirir.

<!--en:b9e878a6-->
::: {.slide title="Rademacher Karmaşıklığı: Yazı Tura Gürültüsüyle Korelasyon"}

<!--en:5d7ff5c0-->
[Sonsuz Fonksiyon Sınıflarını Ölçmek]{.kicker}

<!--en:2a1ad40f-->
- **İşlemsel zenginlik ölçütü:** $\mathcal{F}$ sınıfının gözlenen $S$ girdileri üzerindeki rastgele $\varepsilon_i \in \{\pm 1\}$ yazı tura işaretleriyle ne kadar iyi hizalanabildiğini ölçer.

<!--en:1bd004a0-->
- **Üç kapasite katmanı:** Tek elemanlı $\{f\}$ kümesi için $\widehat{\mathfrak{R}}_S = 0$; iki sabit $\{\pm 1\}$ için $\mathbb{E}|\bar{\varepsilon}| \approx \sqrt{2/(\pi n)}$; $[-1, 1]$ içinde parçalayan bir sınıf için $\widehat{\mathfrak{R}}_S = 1.0$.

<!--en:e75129ea-->
::: {.slide title="Sınıflar Boyunca Rademacher Karmaşıklığı Yelpazesi"}

<!--en:10de9d42-->
[Tek Elemanlı Sınıflardan Parçalayan Sınıflara]{.kicker}

<!--en:38ba7ba4-->
Rademacher karmaşıklığı sabit bir fonksiyon için sıfırdan başlayarak $S = (\mathbf{x}_1, \dots, \mathbf{x}_n)$ üzerindeki keyfi işaret örüntülerini ezberleyen bir sınıf için $1$ değerine kadar düzgün biçimde ölçeklenir:

<!--en:b3baa3b6-->
| Fonksiyon sınıfı $\mathcal{F}$ | Ampirik Rademacher karmaşıklığı $\widehat{\mathfrak{R}}_S(\mathcal{F})$ | $n$ örneklem büyüklüğüyle ölçeklenme |

<!--en:a10b91ed-->
| **Tek elemanlı sınıf** $\{f\}$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\frac{1}{n}\sum_i \varepsilon_i f(\mathbf{x}_i)\bigr] = 0$ | Özdeş olarak $0$ (seçim yok) |

<!--en:c18b5387-->
| **İki sabit** $\{+1, -1\}$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\lvert\bar{\varepsilon}\rvert\bigr] \approx \sqrt{\frac{2}{\pi n}}$ | $O(n^{-1/2})$ hızıyla küçülür |

<!--en:7e9d822a-->
| $[-1, 1]$ içinde **sonlu sınıf** | $\le \sqrt{\frac{2\log\lvert\mathcal{F}\rvert}{n}}$ (**Massart lemması**) | $\lvert\mathcal{F}\rvert$ cinsinden logaritmik, $O(\sqrt{\log\lvert\mathcal{F}\rvert / n})$ |

<!--en:0b0a9e1e-->
| $\{-1, +1\}$ içinde **VC ikili sınıfı** | $\le C\sqrt{\frac{d_{\mathrm{VC}}\log n}{n}}$ | $d_{\mathrm{VC}}$ VC boyutuyla sınırlanır |

<!--en:263b612a-->
| $[0, 1]$ değer kümesine giden **tüm fonksiyonlar** | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\frac{1}{n}\sum_i \mathbf{1}\{\varepsilon_i = +1\}\bigr] = \frac{1}{2}$ | Sabit $\frac{1}{2}$ (genelleme sağlamaz) |

<!--en:98fb6b89-->
| $[-1, 1]$ değer kümesine giden **tüm fonksiyonlar** | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\frac{1}{n}\sum_i \varepsilon_i^2\bigr] = 1$ (birbirinden farklı $\mathbf{x}_i$ noktalarında) | Sabit $1$ (tümüyle ezberleme) |

<!--en:e51ea401-->
::: {.slide title="Teorem: Rademacher Karmaşıklığı ile Düzgün Yakınsama"}

<!--en:c29774f2-->
[Sonsuz Sınıflar İçin Genelleme Sınırı]{.kicker}

<!--en:84db3e25-->
Genelleme riskini sınırlamak için Rademacher karmaşıklığını $\mathcal{G} = \{z = (\mathbf{x}, y) \mapsto \ell(f(\mathbf{x}), y) : f \in \mathcal{F}\}$ **$[0, 1]$ değerli kayıp sınıfına** uygularız. $n$ büyüklüğünde bağımsız ve özdeş dağılımlı bir $S$ örneklemi üzerinden en az $1 - \delta$ olasılıkla, her $g \in \mathcal{G}$ için aynı anda:

<!--en:7940ea2f-->
- **Veriye bağımlı ampirik form:** McDiarmid eşitsizliğini ikinci kez uygulamak, güven terimini $3\sqrt{\frac{\log(2/\delta)}{2n}}$ değerine genişletme pahasına $\mathfrak{R}_n(\mathcal{G})$ anakütle ortalamasını hesaplanabilir $\widehat{\mathfrak{R}}_S(\mathcal{G})$ örneklem büyüklüğüyle değiştirir.

<!--en:aa8ec4b0-->
- **İkili $0\text{--}1$ sınıflandırması için tam bağıntı:** $f(\mathbf{x}) \in \{-1, +1\}$ tahmincileri ve $y \in \{-1, +1\}$ etiketleri için $0\text{--}1$ kaybı $g(\mathbf{x}, y) = \frac{1 - yf(\mathbf{x})}{2}$ olur. $-\varepsilon_i y_i$ çarpımı $\varepsilon_i$ ile bire bir aynı dağılıma sahip olduğundan $\widehat{\mathfrak{R}}_S(\mathcal{G}) = \frac{1}{2}\widehat{\mathfrak{R}}_S(\mathcal{F})$ ve $2\widehat{\mathfrak{R}}_S(\mathcal{G}) = \widehat{\mathfrak{R}}_S(\mathcal{F})$ sağlanır.

<!--en:0ac40014-->
::: {.slide title="Simetrikleştirme ile İspat: Hayalet Örneklem ve İşaret Takasları"}

<!--en:6e807739-->
[Üç Adımlı Simetrikleştirme Argümanı]{.kicker}

<!--en:ad28734e-->
- **1. Hayalet örneklem $S'$:** Jensen eşitsizliğiyle $R(g) = \mathbb{E}_{S'}[\hat{R}_{S'}(g)]$ beklentisini supremumun dışına çekin.

<!--en:4535b4c8-->
- **2. Değiştirilebilir işaret takasları ($z_i \leftrightarrow z'_i$):** Her $g(z'_i) - g(z_i)$ farkını bağımsız bir $\varepsilon_i \in \{\pm 1\}$ Rademacher işaretiyle çarpın ve supremumu $2\,\mathfrak{R}_n(\mathcal{G})$ toplamına ayırın.

<!--en:0909e3a4-->
::: {.slide title="Doğrusal Modeller İçin Rademacher Karmaşıklığının Geometrisi"}

<!--en:f9f2b37f-->
[Norm Sınırlı Doğrusal Tahminciler]{.kicker}

<!--en:2977f42f-->
- **Norm sınırlı doğrusal sınıf:** $\|\mathbf{x}_i\|_2 \le r$ koşulunu sağlayan örneklem girdileri üzerinde $\mathcal{F} = \bigl\{\mathbf{x} \mapsto \langle\mathbf{w}, \mathbf{x}\rangle : \|\mathbf{w}\|_2 \le B\bigr\}$ sınıfını ele alın.

<!--en:e25908f2-->
- **Cauchy–Schwarz ile tam iç supremum:** İç çarpımın doğrusallığı gereği $\frac{1}{n}\sum_{i=1}^n \varepsilon_i \langle\mathbf{w}, \mathbf{x}_i\rangle = \bigl\langle\mathbf{w},\, \frac{1}{n}\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\bigr\rangle$ olup bu ifade $\mathbf{w}^*$ vektörü $\mathbf{s} = \sum_{i=1}^n \varepsilon_i \mathbf{x}_i$ işaretli vektör toplamı doğrultusunu gösterdiğinde maksimize edilir:
  $$\widehat{\mathfrak{R}}_S(\mathcal{F}) = \frac{B}{n}\,\mathbb{E}_{\boldsymbol{\varepsilon}}\Biggl[\Biggl\|\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\Biggr\|_2\Biggr]$$

<!--en:ddb902b2-->
::: {.slide title="Boyuttan Bağımsız Doğrusal Rademacher Karmaşıklığı"}

<!--en:6ec931cf-->
[R_S(F) <= B r / sqrt(n) Sınırının İspatı]{.kicker}

<!--en:8866d33b-->
$\mathbf{s} = \sum_{i=1}^n \varepsilon_i \mathbf{x}_i$ vektörünün beklenen Öklid normunu Jensen eşitsizliğiyle ($\mathbb{E}\|\mathbf{s}\|_2 \le \sqrt{\mathbb{E}\|\mathbf{s}\|_2^2}$) karekök ortalama kare normu üzerinden sınırlamak kapalı formda bir üst sınır verir:

<!--en:73042baa-->
- **Bağımsız işaretlerin dikliği:** $\mathbb{E}[\varepsilon_i \varepsilon_j] = \mathbb{E}[\varepsilon_i]\mathbb{E}[\varepsilon_j] = 0$ ve $\varepsilon_i^2 = 1$ olduğundan $i \neq j$ olan her çapraz terim sıfırlanır.

<!--en:e1efa9d1-->
- **Çevreleyen $d$ boyutu tamamen yok olur:** $\mathbf{x}_i$ ister $\mathbb{R}^{10}$ ister $\mathbb{R}^{10^6}$ içinde yaşasın karmaşıklık yalnızca $Br$ norm çarpımıyla belirlenir ve **$L_2$ ağırlık sönümünü** gerekçelendirir.

<!--en:0434993d-->
- **İki katmanlı ReLU ağlarına genişletme:** $\|\mathbf{w}\|_1 \le B_1$ ve $\|\mathbf{v}_j\|_2 \le B_2$ kısıtlı $f(\mathbf{x}) = \sum_{j=1}^h w_j \mathrm{ReLU}(\langle\mathbf{v}_j, \mathbf{x}\rangle)$ için gizli genişlik $h$ değerinden bağımsız olarak $\widehat{\mathfrak{R}}_S \le \frac{2B_1 B_2 r}{\sqrt{n}}$ sağlanır.

<!--en:91f775f7-->
::: {.slide title="Talagrand Daralma Lemması ve Marj Sınırları"}

<!--en:fcd56210-->
[Gerçel Değerli Puanlardan Sınıflandırma Riskine]{.kicker}

<!--en:6b666fb0-->
- **Rampa kaybı $\phi_\gamma(u)$:** Her yerde $0\text{--}1$ basamak kaybını üstten sınırlar ve $[0, \gamma]$ üzerinde $(1/\gamma)$-Lipschitz süreklidir.

<!--en:d4aa5625-->
- **Talagrand daralması:** $Br/\sqrt{n}$ doğrusal Rademacher karmaşıklığını $1/\gamma$ ile çarparak büyük $\gamma / B$ marjının her $d$ boyutunda düşük test hatasını belgelediğini kanıtlar.

<!--en:a7b4efd2-->
::: {.slide title="Boyuttan Bağımsız Karmaşıklığın Monte Carlo Doğrulaması"}

<!--en:fae9edc0-->
[Kodda Ampirik Rademacher Karmaşıklığı]{.kicker}

<!--en:53cf799e-->
$d \in \{2, 20, 1000\}$ boyutları boyunca $n = 50$ birim vektör ($B = r = 1$) için $2{,}000$ rastgele işaret vektörü üzerinden $\frac{B}{n}\bigl\|\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\bigr\|_2$ tam supremumunun ortalamasını almak kuramımızı doğrular:

<!--en:6720488c-->
- **Sınır yüksek boyutlarda neden keskinleşir:** İspatımızdaki tek eşitsizlik $\mathbb{E}\|\mathbf{s}\|_2 \le \sqrt{\mathbb{E}\|\mathbf{s}\|_2^2}$ Jensen eşitsizliğiydi. $d = 2$ durumunda 2B bir Gauss vektörünün ortalama uzunluğu, karekök ortalama kare uzunluğunun $\frac{\sqrt{\pi}}{2} \approx 0.89$ katıdır ($0.141$ karşısında $0.125$); $d \ge 20$ olduğunda ince kabuk norm yoğunlaşması (§{sec_mdl-concentration-generalization}) $\|\mathbf{s}\|_2$ değerini işaret örüntüleri boyunca neredeyse sabit kılarak gevşekliği $< 1\%$ düzeyine indirir.

<!--en:bfa308da-->
::: {.slide title="Düzgün Yakınsamanın Durduğu Yer: Rastgele Etiketlere Uyum"}

<!--en:f80ab8e6-->
[Aradeğerleme Sınırı]{.kicker}

<!--en:2b3b1b3f-->
Bir model ailesi aşırı parametrelendirildiğinde ($n = 50$ nokta üzerinde $p = 2n = 100$ standart Gauss özniteliği) ve $\mathbf{w} = \boldsymbol{\Phi}^+\boldsymbol{\varepsilon}$ aracılığıyla her rastgele $\boldsymbol{\varepsilon} \in \{\pm 1\}^n$ işaret vektörünü aradeğerleyebildiğinde ne olur?

<!--en:af31ef88-->
- **Gürültüyü aradeğerlemek $Br/\sqrt{n} \ge 1$ koşulunu zorunlu kılar:** $\boldsymbol{\Phi}\mathbf{w} = \boldsymbol{\varepsilon}$ her işaret örüntüsünde $1$ korelasyonuna ulaştığından bu aradeğerleyicileri içeren herhangi bir $\|\mathbf{w}\|_2 \le B$ ağırlık küresi için $\widehat{\mathfrak{R}}_S(\mathcal{F}) \ge 1$ ve $Br/\sqrt{n} \approx 2.4 > 1$ olur.

<!--en:ed69113e-->
- **Zhang vd. (2017) rastgele etiket bulmacası:** Derin sinir ağları rastgele etiketlere sıfır eğitim hatasıyla uyum sağlayabildiğinden kısıtsız mimari sınıfı için $2\mathfrak{R}_n(\mathcal{G}) \approx 1$ olur ve tüm sınıf üzerindeki düzgün yakınsama sınırlarını içi boş bırakır: genelleme, optimize edicinin seçtiği belirli çözüme bağlıdır.

<!--en:1ed47356-->
::: {.slide title="En Küçük Normlu Aradeğerleme ve SVD Spektrumu"}

<!--en:6ad125e8-->
[Çift İnişin Analitik Mekanizması]{.kicker}

<!--en:98e51cd5-->
- **$p = n$ neden patlar:** $p = n$ aradeğerleme eşiğinde artık sıfırlanır ve rastgele bir kare matrisin çok küçük bir $\sigma_n \ll 1$ tekil değeri ortaya çıkarak $1/\sigma_n$ ile $\|\mathbf{w}\|_2$ değerlerini patlatır.

<!--en:c4e6987a-->
- **$p \gg n$ neden toparlanır:** Öznitelik eklemek $\sigma_n$ değerini yukarı taşır ve en küçük normlu aradeğerleyiciyi monoton biçimde küçültür ($\|\mathbf{w}_{p+1}\|_2 \le \|\mathbf{w}_p\|_2$).

<!--en:68684069-->
::: {.slide title="Rastgele ReLU Öznitelikleri Üzerinde Çift İniş Benzetimi"}

<!--en:7c26f661-->
[Kodda Üç Rejim]{.kicker}

<!--en:3010b370-->
- **Kurulum ($n = 40, d_{\mathrm{in}} = 15, \sigma_\xi = 0.1$):** $20$ deneme boyunca iç içe $p \in [2, 400]$ rastgele ReLU özniteliğini taramak eksiksiz çift iniş eğrisini çizer.

<!--en:20253ebb-->
- **Eksik parametreli rejim ($p < 40$):** $\|\mathbf{w}\|_2$ büyürken eşiğe doğru yükselmeden önce $p = 15$ yakınında çukur yapan ($\mathrm{MSE} \approx 0.7$) klasik U eğrisi.

<!--en:5e3740f1-->
- **Aradeğerleme tepesi ($p = n = 40$) ve ikinci iniş ($p > 40$):** Test MSE değeri $p = 40$ noktasında U eğrisi minimumunun bir ila iki büyüklük mertebesi üzerine, kabaca $10\text{--}70$ aralığına sıçrar; ardından $\|\mathbf{w}\|_2$ normu $0.4$ değerine küçüldükçe $p = 400$ noktasında monoton olarak $\approx 0.06$ düzeyine düşer.

<!--en:cca2c9a5-->
::: {.slide title="Çift İniş Tarama Tablosunun İncelenmesi"}

<!--en:0be10957-->
[Tekil Değerler, Normlar ve Referans Modeller]{.kicker}

<!--en:f047046f-->
$p \in \{15, 38, 40, 42, 50, 80, 400\}$ boyunca dokuz tanı ölçütünün tamamını incelemek üç temel inceliği ortaya çıkarır:

<!--en:554ca998-->
- **$p = 40$ sonrasında eğitim hatası kördür:** Her $p \ge 40$ için eğitim MSE değeri kayan nokta sıfırıdır ($\sim 10^{-28}$); buna karşın test MSE değeri $\sigma_{\min}$ ($0.02 \to 2.8$) ve $\|\mathbf{w}\|_2$ ($10$–$30 \to 0.4$) ile paralel biçimde $p = 40$ ile $400$ arasında $100\times$ üzerinde düşer.

<!--en:d946dd92-->
- **Hedefin yanlış belirlenmesi tek başına sıçramayı tetikler:** $p = 40$ noktasında bile gürültüsüz `clean` hatası `noise` hatasını aşar; çünkü doğrusal bir öğretmen $\mathbf{u}_n$ boyunca $40$ ReLU sırtıyla zayıf yaklaşıklandırılır.

<!--en:8d50675e-->
- **İyi belirlenmiş küçük modeller yine de kazanır:** $p = 400$ daha küçük her ReLU modelini geçse de doğrudan $15$ ham girdi üzerindeki sıradan en küçük kareler bir $10\times$ daha düşük olan $\mathrm{MSE} \approx 0.006$ hatasına ulaşır.

<!--en:a2b8ee5f-->
::: {.slide title="Aradeğerleyen Uyumların Yanlılık–Varyans Ayrışımı"}

<!--en:ea128bdb-->
[Temiz Hata ve Gürültü Hatası]{.kicker}

<!--en:3fce2bad-->
- **$\boldsymbol{\Phi}^+$ doğrusallığı:** $\mathbf{w} = \boldsymbol{\Phi}^+\mathbf{y}_0 + \boldsymbol{\Phi}^+\boldsymbol{\xi}$ yazmak gürültüsüz hedef yaklaşıklama hatasını etiket gürültüsü yükseltmesinden ayırır.

<!--en:190e17de-->
- **Ortalama enerji oranı:** $p \ge n$ için gürültü hatası, $\sigma_\xi^2$ çarpı $n$ tekil doğrultu boyunca ortalama test-eğitim öznitelik enerjisi oranına eşittir.

<!--en:eafb138c-->
::: {.slide title="Genişlik Büyüdüğünde (p >> n) Aşırı Öğrenme Neden Zararsızlaşır?"}

<!--en:607e82dc-->
[Test ve Eğitim Öznitelik Enerjisi Oranları]{.kicker}

<!--en:49638831-->
- **$p = n = 40$ eşiği (yıkıcı rejim):** Test girdileri $O(1)$ enerji taşırken $\mathbf{v}_n$, $40$ eğitim noktasındaki rastlantısal bir sıkışma doğrultusudur ($\sigma_{\min}^2/n \approx 10^{-5}$) ve $\sim 10^4\times$ düzeyinde bir enerji oranı üretir.

<!--en:5532095f-->
- **$p = 400$ geniş limiti (zararsız aşırı öğrenme):** Etiket gürültüsü, test girdilerinin *de* küçük izdüşümlere sahip olduğu düşük varyanslı doğrultularda soğurulur ve ortalama enerji oranını $\approx 0.9\times$ düzeyinde tutar.

<!--en:0b4839fe-->
::: {.slide title="Tanı Aracı ve Sertifika: Düzgün Sınırların Limitleri"}

<!--en:a201c34f-->
[Kuramın Belgeledikleri ve Açık Kalanlar]{.kicker}

<!--en:184dea20-->
$\frac{Br}{\gamma\sqrt{n}}$ Rademacher marj sınırımızı ampirik çift iniş taramasıyla nasıl uzlaştırırız?

<!--en:ac3e4c9f-->
- **$B$ neden sonradan doğrudan yerine konulamaz:** Doğrusal Rademacher sınırı, $B$ norm yarıçapının $S$ gözlenmeden *önce* sabitlenmesini gerektirir. Veriye bağımlı bir $\|\hat{\mathbf{w}}\|_2$ normunu kapsamak için **yapısal risk minimizasyonu**, $\delta_j = \frac{\delta}{j(j+1)}$ başarısızlık bütçeleriyle ($\sum_{j=1}^\infty \delta_j = \delta$) $B_j = 2^j$ geometrik yarıçap merdiveni üzerinde birleşim sınırı uygular ve $\|\hat{\mathbf{w}}\|_2$ üzerinde en fazla $2$ çarpanı ile $O\bigl(\sqrt{\frac{\log\log\|\hat{\mathbf{w}}\|_2}{n}}\bigr)$ mertebesinde bir güven terimi öder.

<!--en:de987bf8-->
- **Kapasite çarpımı ne zaman bir sınır değil tanı aracıdır:** Regresyon taramamızda sınırsız karesel kayıp $[0, 1]$ kayıp teoreminin dışında kalsa da $\|\hat{\mathbf{w}}\|_2 r/\sqrt{n}$ çarpımı test MSE tepesini ve inişini ($15 \to 1.2$) izleyerek en küçük normlu aradeğerleyicinin *hangi* alt sınıfa düştüğünü açıklar.

<!--en:1f7befbc-->
- **Derin öğrenme kuramının açık ufku:** Düzgün yakınsama önceden belirlenmiş bir $\mathcal{F}$ sınıfındaki *en kötü* fonksiyonu sınırlarken, modern aşırı parametreli eğitim gürültüye uyum sağlayabilecek kadar büyük bir sınıftan zararsız bir çözüm seçmek için **optimize edicinin örtük yanlılığına** (örneğin en küçük norm veya en büyük marj) güvenir.

<!--en:a6fa62f5-->
::: {.slide title="Genelleme Çerçevelerinin Karşılaştırılması"}

<!--en:c9af3aca-->
[Tekil Model, Sonlu Havuz, Doğrusal Marj, Aradeğerleme Rejimi]{.kicker}

<!--en:13735e1a-->
| Kurgu | Karmaşıklık ölçütü | Genelleme farkı sınırı / ölçeklenme | Temel gereklilik veya kısıt |

<!--en:a8f3986d-->
| **Tekil sabit model** $\{f\}$ | $\mathfrak{R}_n = 0$ | $\sqrt{\frac{\log(2/\delta)}{2n}}$ | $f$, $S$ test kümesi çekilmeden *önce* sabitlenmelidir |

<!--en:3da97a0d-->
| **Sonlu aday havuzu** $\mathcal{F}$ | $\log\lvert\mathcal{F}\rvert$ | $\sqrt{\frac{\log(2\lvert\mathcal{F}\rvert/\delta)}{2n}}$ | $\mathcal{F}$ havuzu uyarlamasız olmalıdır (liderlik tablosu geri bildirimi olmaksızın) |

<!--en:48726893-->
| **Genel sonsuz sınıf** $\mathcal{G}$ | $2\,\mathfrak{R}_n(\mathcal{G})$ | $2\,\mathfrak{R}_n(\mathcal{G}) + \sqrt{\frac{\log(1/\delta)}{2n}}$ | $[0, 1]$ aralığında sınırlı kayıplar ve bağımsız ve özdeş dağılımlı veri gerektirir |

<!--en:8f2cadbb-->
| **Doğrusal marj sınıflandırıcısı** | $\frac{Br}{\gamma\sqrt{n}}$ | $\hat{R}_\gamma(\mathbf{w}) + \frac{2Br}{\gamma\sqrt{n}} + \sqrt{\frac{\log(1/\delta)}{2n}}$ | Boyuttan bağımsızdır; $Br/\gamma \gtrsim \sqrt{n}$ olduğunda içi boş kalır |

<!--en:6bbb9297-->
| **İki katmanlı ReLU ağı** | $\frac{2B_1 B_2 r}{\sqrt{n}}$ | $\ell_1 \times \ell_2$ yol normlarıyla sınırlanır | Genişlikten bağımsızdır, ancak eğitilmiş normlar çoğu zaman $\sqrt{n}$ değerini aşar |

<!--en:da427d51-->
| **En küçük normlu aradeğerleyici** | $\sigma_{\min}(\boldsymbol{\Phi})$ ve etkin kerteler | Gürültü hatası $\frac{\sigma_\xi^2}{n}\sum_i \frac{\|\boldsymbol{\Phi}_{\mathrm{te}}\mathbf{v}_i\|^2/n_{\mathrm{te}}}{\|\boldsymbol{\Phi}\mathbf{v}_i\|^2/n}$ | Algoritmaya bağımlıdır; $p = n$ noktasında sıçrar, $p \gg n$ için zararsızdır |

<!--en:81c25b55-->
::: {.slide title="Kavram Kontrolü: Düzgün Yakınsama ve Çift İniş"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:6b1fc529-->
1. **Bir hiperparametre ızgarasını ikiye katlamanın örneklem maliyeti:** $n = \frac{\log(2/\delta) + \log\lvert\mathcal{F}\rvert}{2t^2}$ sonlu sınıf birleşim sınırını kullanarak aday model sayısı $\lvert\mathcal{F}\rvert$ her iki katına çıkarıldığında $t = 0.01$ toleransını korumak için kaç ek doğrulama örneği gerekir?

<!--en:68165fb2-->
2. **Aradeğerleyen bir sınıflandırıcının Rademacher karmaşıklığı:** İkili bir $\mathcal{F} \subseteq \{\pm 1\}^{\mathcal{X}}$ sınıflandırıcı ailesinin $S$ eğitim kümesini parçalayabildiğini (üzerindeki her $\boldsymbol{\varepsilon} \in \{\pm 1\}^n$ işaret örüntüsüne uyum sağlayabildiğini) varsayın. $\widehat{\mathfrak{R}}_S(\mathcal{F})$ ve buradan çıkan Rademacher $0\text{--}1$ risk sınırı nedir?

<!--en:3db094a8-->
3. **Sıfır eğitim hatalı iki uyumu ayırt etmek:** Rastgele öznitelikler taramamızda hem $p = 42$ hem de $p = 400$ modelleri $\approx 10^{-28}$ eğitim MSE değerine ulaşır. SVD çözümlemesinden bunların genelleme davranışını ayıran üç büyüklük söyleyin.

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:58e81bc1-->
1. $\lvert\mathcal{F}\rvert$ sayısını ikiye katlamak $\log\lvert\mathcal{F}\rvert$ terimine $\log 2 \approx 0.693$ ekler ve mevcut havuz büyüklüğünden bağımsız olarak $\frac{\log 2}{2(0.01)^2} \approx 3{,}466$ ek doğrulama örneği gerektirir.

<!--en:89419820-->
2. $\mathcal{F}$ her $\boldsymbol{\varepsilon}$ vektörüyle tam eşleştiğinden $\widehat{\mathfrak{R}}_S(\mathcal{F}) = 1$ olur. $0\text{--}1$ kayıp sınıfı $\mathcal{G}$ için $\widehat{\mathfrak{R}}_S(\mathcal{G}) = \frac{1}{2}\widehat{\mathfrak{R}}_S(\mathcal{F}) = \frac{1}{2}$ olduğundan $2\widehat{\mathfrak{R}}_S(\mathcal{G}) = 1.0$ ($100\%$) karmaşıklık cezası sınırı içi boş bırakır.

<!--en:15266594-->
3. $p = 42$ değerinden $p = 400$ değerine geçerken: (1) $\|\mathbf{w}\|_2$ çözüm normu $\sim 5$ düzeyinden $0.4$ düzeyine düşer; (2) en küçük tekil değer $\sigma_{\min}$, $\sim 0.08$ düzeyinden $2.8$ düzeyine yükselir ve (3) $\mathbf{v}_{\min}$ doğrultusundaki test-eğitim öznitelik enerjisi oranı $\sim 500$–$800$ düzeyinden $\sim 2$ düzeyine iner.

<!--en:058097ff-->
::: {.slide title="Özet: Genelleme ve Çift İniş"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:f932efc8-->
| Kavram | Matematiksel form | İstatistiksel ve derin öğrenmedeki rolü |

<!--en:141689ba-->
| **Düzgün yakınsama** | $\sup_{f \in \mathcal{F}} \lvert\hat{R}_S(f) - R(f)\rvert \le t$ | Veriye bağımlı $\hat{f} = \operatorname{argmin}_f \hat{R}_S(f)$ model seçimini korur |

<!--en:a9e7841d-->
| **Sonlu sınıf birleşim sınırı** | $\lvert\hat{R}_S(f) - R(f)\rvert \le \sqrt{\frac{\log(2\lvert\mathcal{F}\rvert/\delta)}{2n}}$ | Üstel kuyruklar sayesinde sabit $\lvert\mathcal{F}\rvert$ modeli taramak yalnızca $\log\lvert\mathcal{F}\rvert$ maliyet getirir |

<!--en:e422bab1-->
| **Rademacher karmaşıklığı** | $\widehat{\mathfrak{R}}_S(\mathcal{F}) = \mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\sup_{f \in \mathcal{F}} \frac{1}{n}\sum_i \varepsilon_i f(\mathbf{x}_i)\bigr]$ | Hayalet örneklem simetrikleştirmesi genelleme farkını rastgele işaretlere uyuma indirger |

<!--en:574ed392-->
| **Doğrusal ve marj sınırları** | $\widehat{\mathfrak{R}}_S(\mathcal{F}) \le \frac{Br}{\sqrt{n}}$; $R_{0\text{--}1} \le \hat{R}_\gamma + \frac{2Br}{\gamma\sqrt{n}} + \sqrt{\frac{\log(1/\delta)}{2n}}$ | Kapasite $d$ boyutuna değil $Br/\gamma$ norm çarpımına bağlıdır |

<!--en:53b2afa5-->
| **SVD aradeğerleme tepesi** | $\mathbf{w} = \boldsymbol{\Phi}^+\mathbf{y} = \sum_{i=1}^q \frac{\langle\mathbf{u}_i, \mathbf{y}\rangle}{\sigma_i}\mathbf{v}_i$ | $p = n$ noktasında $\sigma_{\min}$ çöküşü $\|\mathbf{w}\|_2$ normunu ve test hatasını patlatır |

<!--en:829a33b5-->
| **Zararsız aşırı öğrenme** | $\text{Noise MSE} = \frac{\sigma_\xi^2}{n}\sum_{i=1}^n \frac{\|\boldsymbol{\Phi}_{\mathrm{te}}\mathbf{v}_i\|^2/n_{\mathrm{te}}}{\|\boldsymbol{\Phi}\mathbf{v}_i\|^2/n}$ | $p \gg n$ için gürültü, test özniteliklerinin de küçük olduğu düşük enerjili doğrultularda soğurulur |
