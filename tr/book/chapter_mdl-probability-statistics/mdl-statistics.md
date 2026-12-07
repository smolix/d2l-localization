<!--en:7b3eabfb-->
# İstatistik

<!--en:3e4889cc-->
Bu kitaptaki her model sonunda ayrılmış veri üzerinde hesaplanan bir sayıyla değerlendirilir: bir test doğruluğu, bir doğrulama kaybı veya bir kıyaslama skoru. Bu sayıyı modelin içsel bir özelliği gibi görme eğilimindeyizdir; oysa aynı zamanda test kümesine tesadüfen düşen belirli örnekleri de yansıtır. Bir sınıflandırıcının 1000 test sorusunun 912 tanesini doğru yanıtlayarak %91.2 doğruluk elde ettiğini varsayalım. Aynı kaynaktan gelen farklı bir 1000 soruluk kümede biraz daha yüksek veya biraz daha düşük puan alırdı; dolayısıyla %91.2 aslında bir rastgele değişkenin tek bir gerçekleşmesidir. Şimdi ikinci bir modelin aynı soruların 921 tanesini doğru yanıtladığını varsayalım. Gerçekten daha mı iyidir, yoksa bu özel soru grubu tesadüfen onun lehine mi düşmüştür?

<!--en:b700e944-->
İstatistik bu tür soruları, bir tahminin hiç çekmediğimiz tüm alternatif örneklemler boyunca nasıl dalgalanacağını sorarak yanıtlar. Bu dalgalanmalar bir dağılımı, tahminin *örnekleme dağılımını* izler ve bu bölümdeki her araç onu betimlemek ya da onunla akıl yürütmek için kurulmuştur. Merkezi ve yayılımı bir tahminin sistematik olarak hedefin uzağına düşüp düşmediğini ve ne kadar geniş saçıldığını söyler. Bir hipotez testi, gözlenen bir farkın tek başına şansın üreteceği saçılmanın içine rahatça sığıp sığmadığını denetler. Bir güven aralığı, verinin dışlayamadığı tüm parametre değerlerini bir araya toplar. Örnekleme dağılımını betimleyen kapalı biçimli bir formül olmadığında ise bootstrap onu eldeki veriden doğrudan benzetimle üretir.

<!--en:44be3e11-->
Derin öğrenmede bu araçlar önemlidir; çünkü neredeyse her mühendislik kararı gürültülü sayıları karşılaştırmaya dayanır: hangi modelin devreye alınacağı, hangi hiperparametrenin kazandığı ya da yeni bir fikrin işe yarayıp yaramadığı. Kendi gürültüsünden daha küçük bir farka dayanarak harekete geçmek yazı-tura atmaktan farksızdır. Bu ana bölümün önceki kısımları altta yatan dağılım bilindiğinde verinin nasıl davrandığını betimlerken bu bölüm ters yönde çalışarak gözlenen veriyi dürüst hata çubuklarına sahip tahminlere dönüştürür. Verinin dış dünyadan gelmesi bile gerekmez. Bilgisayarda üretilen örneklerin ortalamasını alarak bir beklentiye yaklaştığımızda (bir Monte Carlo tahmini), sonuç yalnızca bir başka örneklem ortalamasıdır; dolayısıyla aynı kuram onun hata çubuğunu da verir (:numref:`subsec_mdl-monte-carlo`). Benzer biçimde test doğruluğu da soru başına bir kez atılan bir madeni para gibi davranır; bu nedenle önceki bölümlerdeki para (13 atışta 9 yazı) yol boyunca bir sağlama denetimi olarak yeniden karşımıza çıkacaktır.

<!--en:9d7c5d8a-->
Bu bölümden yalnızca üç fikri aklınızda tutacaksanız bunları şunlar yapın: ortalama karesel hata temiz biçimde yanlılığın karesi artı varyansa ayrışır; sıfır hipotezi doğru olduğunda bir $p$-değeri tekdüze dağılımlıdır; bir güven aralığı ise bir hipotez testinin reddedemediği parametre değerleri kümesinden ibarettir. İlk okumada tutarlılık ve delta yöntemi tartışmalarını güvenle gözden geçirebilirsiniz. Bölüm boyunca tek bir uyarıyı aklınızda tutun: aşağıdaki her güvence, tahmin edicinin veya testin veriye bakmadan *önce* seçildiğini varsayar. Bölümün sonunda bu koşul sağlanmadığında söz konusu güvencelerin ne kadar kolay bozulduğunu göreceğiz.

<!--en:9627cba8-->
## Tahmin Ediciler ve Örnekleme Dağılımları

<!--en:43ee10e4-->
O %91.2 doğruluğa ne kadar güveneceğimize karar vermeden önce onu üreten kural için kesin bir ada ve test sorularının nasıl geldiğine ilişkin basit bir olasılık modeline ihtiyacımız vardır.

<!--en:14eb52b4-->
### Tahmin Ediciler ve Örneklem Oranı

<!--en:c27cf192-->
Bir *tahmin edici*, bir $x_1,\ldots,x_n$ örneklemini bilinmeyen bir $\theta$ parametresine yaklaşması amaçlanan bir $\hat\theta_n$ sayısına dönüştüren herhangi bir kuraldır. Örneklem ortalaması, örneklem medyanı ve bir test kümesindeki doğru yanıtların oranı birer tahmin edicidir. Veri rastgele olduğundan $\hat\theta_n$ de rastgeledir ve $n$ büyüklüğündeki yinelenen örneklemler boyunca sergilediği dağılım onun *örnekleme dağılımıdır*.

<!--en:fe018916-->
Sınıflandırıcımızın test doğruluğunu modellemek üzere model $i$. soruyu doğru yanıtlarsa $x_i=1$, aksi hâlde $x_i=0$ olsun. Test sorularının, üzerinde sınıflandırıcının gerçek doğruluğunun $\theta$ olduğu geniş bir havuzdan bağımsız olarak çekildiğini varsayarsak $x_i$ göstergeleri $\theta$ ortalamalı bağımsız ve özdeş dağılımlı Bernoulli rastgele değişkenleridir. Tahminimiz $n$ soru içindeki doğru yanıtların $\hat\theta$ örneklem oranıdır. Beklentinin doğrusallığı uyarınca $\mathbb{E}[\hat\theta]=\theta$ olur ve :numref:`sec_prob` içinde olduğu gibi varyansı $\textrm{Var}(\hat\theta)=\theta(1-\theta)/n$ değeridir. Başka bir deyişle örneklem oranı tam gerçek doğruluğun üzerinde merkezlenir ve tipik hatası $1/\sqrt n$ hızında küçülür. $\theta=0.912$ ve $n=1{,}000$ değerlerini yerine koymak $\sqrt{0.912\cdot0.088/1000}\approx0.0090$, yani yaklaşık 0.9 yüzde puanı standart sapma verir. Merkezi limit teoremi uyarınca örnekleme dağılımı bir Gauss dağılımıyla yakından yaklaştırılır; böylece test kümelerinin kabaca %95'i $\theta$ değerinin $\pm1.8$ yüzde puanı komşuluğunda bir doğruluk üretir.

<!--en:2374dd4c-->
Yalnızca formüllere dayanmak yerine bu örnekleme dağılımını doğrudan gözlemleyebiliriz. Gerçek doğruluğu $0.912$ olan bir sınıflandırıcı için 1000 soruluk 10 000 bağımsız test kümesini benzetimle üretelim ve ortaya çıkan doğrulukların ortalaması ile yayılımını denetleyelim.

<!--en:3cf80c7f-->
Tıpkı formülün öngördüğü gibi benzetimle üretilen doğruluklar $0.0090$ standart sapmayla $0.912$ etrafında kümelenir. Hiç çekmediğimiz varsayımsal test kümeleri üzerindeki doğrulukları temsil eden bu 10 000 sayılık bulut, bu bölümdeki her aracın hakkında akıl yürüttüğü nesnedir.

<!--en:4793216c-->
Şimdi 921 soruyu doğru yanıtlayan ikinci modelimize dönelim. Skoru 1000 soruluk ayrı ve bağımsız bir test kümesi üzerinde ölçülmüş olsaydı iki doğruluk arasındaki $0.009$ gözlenen farkın standart sapması, $0.0085$ değeri aynı formülün $0.921$ noktasında hesaplanmasından gelmek üzere $\sqrt{0.0090^2+0.0085^2}\approx0.012$ olurdu. $0.009$ düzeyindeki bir fark kendi standart hatasının yalnızca yaklaşık 0.7 katıdır ve iki modeli birbirinden ayırmaya kesinlikle yetmez. Ne var ki burada her iki model de *aynı* 1000 soru üzerinde değerlendirildi. :numref:`subsec_mdl-paired-comparisons` içinde bu ortak test kümesinden yararlandığımızda karşılaştırmanın ne kadar keskinleştiğini göreceğiz.

<!--en:78261cde-->
### Yanlılık ve Varyans

<!--en:1ce619a2-->
Bir tahmin edici gerçeği iki farklı biçimde ıskalayabilir: ortalama olarak merkezin uzağına nişan alabilir veya kendi ortalamasının etrafında genişçe saçılabilir. $\hat\theta_n$ tahmin edicisinin *yanlılığı* ilk tür hatayı, yani tahmin edicinin ortalama değeri ile gerçek parametre arasındaki sistematik kaymayı ölçer:

<!--en:f0deca55-->
burada beklenti örneklemin rastgele çekilişi üzerinden alınır. Yanlılık $\theta$ parametresinin olası her değeri için sıfır olduğunda tahmin ediciye *yansız* deriz. *Varyans* ikinci tür hatayı, yani $\hat\theta_n$ değerinin kendi merkezi etrafında ne kadar geniş dalgalandığını ölçer ve karekökü *standart hatadır*:

<!--en:ee3ce9a8-->
Yalın bir ifadeyle yanlılık tahminlerin ortalama olarak nereye düştüğünü, standart hata ise tipik bir çekilişin bu ortalamadan ne kadar uzağa düştüğünü söyler. Doğruluk örneğimizde örneklem oranının yanlılığı $0$ ve standart hatası $0.009$ değeridir. Varyansın $\theta$ etrafında değil tahmin edicinin kendi ortalaması etrafında ölçüldüğüne dikkat edin: veriyi tamamen yok sayıp her zaman $0.5$ çıktısı veren inatçı bir kuralın varyansı sıfırdır; dolayısıyla hatasının tamamı yanlılıktan gelir.

<!--en:3a027d2c-->
### Örneklem Varyansı

<!--en:93d6d93e-->
Örneklem oranı yansızdır; bu da yansızlığın kendiliğinden sağlandığı izlenimini verebilir. Oysa veriden bir standart hata hesaplamaya çalıştığımız anda karşımıza hemen yanlı bir tahmin edici çıkar. Bir örneklem ortalamasının standart hatası neredeyse hiçbir zaman bilinmeyen ve aynı örneklemden tahmin edilmesi gereken $\sigma^2$ anakütle varyansına bağlıdır. En doğal seçim, $\bar x$ örneklem ortalamasından karesel sapmaların ortalaması olan *yerine koyma varyansıdır*:

<!--en:0b64bdaa-->
Şaşırtıcı biçimde $s_0^2$ sistematik olarak fazla küçüktür. Neden? Çünkü $\bar x$, *bu* özel örneklem için karesel sapmalar toplamını en aza indiren tek noktadır. Sapmaları farklı bir nokta olan gerçek $\mu$ ortalamasından ölçmek her zaman daha büyük bir toplam verir; dolayısıyla $\mu$ yerine $\bar x$ koymak payı küçültür.

<!--en:082a5c5c-->
Sıradan olmayan en küçük örneklem, yani $n=2$, bu büzülmenin boyutunu açıkça gösterir. Burada örneklem ortalaması yalnızca $x_1$ ile $x_2$ değerlerinin orta noktasıdır; dolayısıyla her iki sapma da $\pm(x_1-x_2)/2$ değerine eşittir ve şunu verir:

<!--en:f07e6b6e-->
$x_1$ ve $x_2$, $\mu$ ortalamalı ve $\sigma^2$ varyanslı bağımsız değişkenler olduğundan $x_1-x_2$ farkının ortalaması $0$ ve varyansı $2\sigma^2$ olur. Böylece sağ tarafın beklentisi $\sigma^2$ değeridir. $n=2$ sayısına bölersek ortalama olarak $\sigma^2/2$, yani gerçek varyansın yalnızca yarısını elde ederiz. Bunun yerine $n-1=1$ sayısına bölmek ortalama olarak $\sigma^2$ değerini geri kazandırır. Dikkat çekici biçimde bire bir aynı $n-1$ düzeltmesi her $n$ örneklem büyüklüğü için yanlılığı ortadan kaldırır.

<!--en:64e20ec2-->
**Önerme (yansız örneklem varyansı).** *$x_1,\ldots,x_n$, ortalaması $\mu$ ve sonlu varyansı $\sigma^2$ olan bağımsız ve özdeş dağılımlı değişkenler ve $n\ge2$ olsun. Bu durumda*

<!--en:44a6ea0b-->
**İspat.** $\bar x$ etrafındaki sapmaları $\mu$ etrafındakilerle karşılaştırmak için $x_i-\bar x=(x_i-\mu)-(\bar x-\mu)$ yazın ve kareyi açın. Çapraz terimi sadeleştirmek üzere $\sum_i(x_i-\mu)=n(\bar x-\mu)$ eşitliğini kullanmak şunu verir:

<!--en:7ad3f523-->
Çapraz terim son terimin ters işaretli iki katıdır; dolayısıyla $\mu$ yerine $\bar x$ noktasında merkezlemek kareler toplamından $n(\bar x-\mu)^2$ çıkarır. Şimdi her iki tarafın beklentisini alın. Her $\mathbb{E}[(x_i-\mu)^2]$ terimi $\sigma^2$ değerine eşit olduğundan ilk toplamın beklentisi $n\sigma^2$ olur. Bu arada örneklem ortalamasının varyansı $\sigma^2/n$ olduğundan $\mathbb{E}[n(\bar x-\mu)^2]=\sigma^2$ bulunur. Karesel sapmalar toplamının beklentisi böylece $(n-1)\sigma^2$ olur ve $n-1$ değerine bölmek $\mathbb{E}[s^2]=\sigma^2$ sonucunu verir. $\blacksquare$

<!--en:d4f11f51-->
Bu çarpanı hatırlamanın yararlı bir yolu *serbestlik derecesidir*. $n$ adet $x_i-\bar x$ sapmasının toplamı sıfır olmak zorunda olduğundan bunların yalnızca $n-1$ tanesi serbestçe değişebilir: veriden $\bar x$ değerini tahmin etmek bir serbestlik derecesini tüketir. $s_0^2$ yerine koyma varyansının yanlılığı $\frac{n-1}{n}\sigma^2-\sigma^2=-\sigma^2/n$ değeridir; bu fark küçük $n$ değerlerinde önem taşır ve örneklem büyüdükçe yok olur.

<!--en:8eb90549-->
Bir uyarıyı belirtmekte yarar vardır: yansızlık doğrusal olmayan dönüşümler altında korunmaz. İçbükey karekök fonksiyonuna uygulanan Jensen eşitsizliği uyarınca $\mathbb{E}[s]\le\sqrt{\mathbb{E}[s^2]}=\sigma$ olur ve $s$ sabit olmadığı sürece kesin eşitsizlik geçerlidir. $n=2$ düzeyindeki Gauss verisi için örneklem standart sapması $s=|x_1-x_2|/\sqrt2$ biçimindedir ve beklentisi $\mathbb{E}[s]=\sigma\sqrt{2/\pi}\approx0.80\,\sigma$ olur. Dolayısıyla yansız bir varyans tahmininin karekökünü almak bile standart sapmayı ortalama olarak %20 düşük tahmin eder.

<!--en:b9cc5622-->
Sayısal kütüphanelerde bu iki payda arasındaki seçimi bir "serbestlik derecesi farkı" bayrağıyla yaparsınız: `np.var(x, ddof=0)` toplamı $n$ değerine bölerken `np.var(x, ddof=1)` toplamı $n-1$ değerine böler.

<!--en:76077a21-->
### Yanlılık-Varyans Ayrışımı

<!--en:3b8be72c-->
Yanlılık ile varyansın etkileşimini görmek için birini diğeriyle bilinçli olarak takas eden bir tahmin edici kuralım. $\theta=1$ ve $\sigma=4$ ile $n=30$ adet gürültülü $x_i\sim\mathcal N(\theta,\sigma^2)$ ölçümü gözlemlediğimizi varsayalım. Sıradan $\bar x$ örneklem ortalaması yansızdır ve varyansı $\sigma^2/n=16/30\approx0.533$ değeridir (standart hatası $0.73$). Şimdi örneklem ortalamasını $0$'a doğru çeken $0<c<1$ çarpanlı $c\,\bar x$ *büzülmüş ortalamasını* ele alalım. Sıfıra doğru çekmek $c\theta-\theta=(c-1)\theta$ yanlılığını doğurur, ama aynı zamanda varyansı $c^2\sigma^2/n$ değerine sıkıştırır. $c=0.65$ noktasında yanlılık $-0.35$ olurken standart hata $0.73$ düzeyinden $0.47$ düzeyine keskin biçimde düşer. :numref:`fig_mdl-sampling-distribution` her iki örnekleme dağılımını yan yana gösterir.

<!--en:a261a77d-->
![$\mathcal N(1,16)$ dağılımından alınan 30 çekilişle $\theta=1$ parametresinin iki tahmin edicisinin örnekleme dağılımları. Sol: 0 yanlılığa ve 0.73 standart hataya sahip $\bar x$ örneklem ortalaması. Sağ: $-0.35$ yanlılığa ve 0.47 standart hataya sahip $0.65\,\bar x$ büzülmüş ortalaması. Yanlılık merkezin $\theta$ değerinden sapması, standart hata ise genişliktir.](../img/mdl-prob-sampling-distribution.svg)

<!--en:e5f6cee1-->
Gerçekte hangi tahmin edici daha iyidir? Büzülmüş ortalama sistematik olarak hedefin uzağındadır; ancak çok daha az saçıldığı için ondan alınan tek bir çekiliş çoğu kez $\theta$ değerine $\bar x$ ortalamasından daha yakın düşer. Karşılaştırmayı karara bağlamak için her iki hatayı aynı anda hesaba katan tek bir skora ihtiyacımız vardır. *Ortalama karesel hata* (MSE), tahmin ediciden gerçek parametreye olan karesel uzaklığın ortalamasıdır:

<!--en:583bd0ff-->
Elverişli biçimde MSE, az önce tanımladığımız iki büyüklüğe temizce ayrışır.

<!--en:d7c15436-->
**Önerme (yanlılık-varyans ayrışımı).** *$\hat\theta_n$ sonlu varyansa sahipse,*

<!--en:17beb657-->
**İspat.** $m=\mathbb{E}[\hat\theta_n]$ tahmin edicinin merkezi olsun ve karenin içinde $m$ değerini ekleyip çıkaralım:

<!--en:53116c37-->
Şimdi terim terim beklenti alın. İlk terim $\textrm{Var}(\hat\theta_n)$ değerini verir, üçüncü terim ise sabit $\textrm{Bias}(\hat\theta_n)^2$ terimidir. $m-\theta$ sabit olduğundan ve $m$'nin tanımı gereği $\mathbb{E}[\hat\theta_n-m]=0$ sağlandığından çapraz terim yok olur. $\blacksquare$

<!--en:52a64ccb-->
Bu özdeşliği gözümüzde canlandırmanın hoş bir geometrik yolu vardır: kılık değiştirmiş Pisagor teoremidir. Rastgele değişkenleri $\langle U,V\rangle=\mathbb{E}[UV]$ iç çarpımıyla donatılmış vektörler olarak ele alırsak sıfır ortalamalı $\hat\theta_n-m$ dalgalanması her $a$ sabitine diktir; çünkü $\langle\hat\theta_n-m,\,a\rangle=a\,\mathbb{E}[\hat\theta_n-m]=0$ olur. Dolayısıyla $\hat\theta_n-\theta$ toplam hatasını bu dalgalanma ile sabit $m-\theta$ yanlılığının toplamı olarak yazmak, onu uzunlukları $\textrm{se}$ ve $|\textrm{Bias}|$ olan birbirine dik iki kenara ayırır; bunların uzunluklarının kareleri toplamı da hipotenüsün karesi olan $\textrm{MSE}$ değerini verir. Bu bakış açısından $\mathbb{E}[X]$, beklentinin nokta çarpımı rolünü oynadığı :numref:`sec_mdl-geometry-linear-algebraic-ops` içinde karşılaştığımız izdüşümün aynısı olarak $X$'in sabitler alt uzayı üzerindeki dik izdüşümüdür. :numref:`fig_mdl-stat-mse-triangle` bu dik üçgeni gösterir.

<!--en:9fec67e3-->
![$\mathcal N(1,16)$ dağılımından alınan 30 çekilişle $\theta=1$ tahmin edicileri için Pisagor teoremi olarak yanlılık-varyans ayrışımı. Her tahmin edici $|\textrm{bias}|$ yatay koordinatında ve $\textrm{se}$ dikey koordinatında oturur; böylece başlangıç noktasından uzaklığı $\sqrt{\textrm{MSE}}$ olur. $\bar x$ ortalamasını $0.65\,\bar x$ biçiminde küçültmek 0.35 uzunluğunda bir yatay kenar ekler ama dikey kenarı 0.73 değerinden 0.47 değerine indirerek hipotenüsü 0.59 düzeyine düşürür ve onu $\bar x$ kadar doğru tahmin edicilerin kesikli çemberinin içine yerleştirir. Örneklem medyanı yansızdır ama çemberin dışında kalır.](../img/mdl-prob-stat-mse-triangle.svg)

<!--en:4cc01fb7-->
Ayrışım elimizde olduğuna göre tahmin edicileri nicel olarak sıralayabiliriz. 30 gözlemli problemimiz için formül örneklem ortalamasına $0.533$ (tamamı varyans) ve $0.65\,\bar x$ büzülmüş ortalamasına $0.123+0.225=0.348$ MSE öngörür. Peki ya örneklem medyanı? Gauss dağılımının simetrisi gereği yansızdır, ancak varyansı için henüz bir formülümüz yoktur. 30 büyüklüğünde 10 000 veri kümesini benzetimle üretelim ve üç tahmin edicinin tümünü deneysel olarak karşılaştıralım.

<!--en:c57421f9-->
`estimates` içindeki her tahmin edici için şimdi benzetimle üretilen 10 000 veri kümesi boyunca deneysel karesel yanlılığı, varyansı ve toplam MSE değerini hesaplıyor ve $\textrm{Bias}^2 + \textrm{Var}$ toplamını analitik öngörülerimizle karşılaştırıyoruz:

<!--en:e1edcad2-->
Benzetim formülleri doğrular: örneklem ortalamasının MSE değeri $0.53$ civarındayken büzülmüş ortalama $0.12+0.23=0.35$ değerine oturur. Örneklem medyanı ise yaklaşık $0.80$ ile geride kalır; yansız olmasına karşın varyansı $\bar x$ varyansının kabaca bir buçuk katıdır. Buradaki ana fikre dikkat edin: yanlı bir tahmin edici yansız bir tahmin ediciyi açıkça geride bırakabilir ve yansız olmak doğruluk güvencesi değildir.

<!--en:8bbb1b7c-->
### Büzülmüş Ortalama ve Ödünleşim

<!--en:8071f20b-->
Bu karşılaştırma hemen pratik bir soruyu gündeme getirir: daha düşük varyans karşılığında ne kadar yanlılığı kabul etmeliyiz? $c\,\bar x$ büzülmüş ortalaması için bu ödünleşimi kapalı biçimde çözebiliriz. Yanlılığını ve varyansını :eqref:`eq_mdl-bias-variance` içinde yerine koymak şunu verir:

<!--en:7a17c401-->
$c$ çarpanını sıfıra doğru büzdükçe yanlılığın karesi büyürken varyans düşer. $c$'ye göre türev alıp $-2(1-c)\theta^2+2c\,\sigma^2/n=0$ eşitlemek en iyi büzülme çarpanını ve ulaştığı en küçük hatayı verir:

<!--en:5918f931-->
En iyi büzülmenin her zaman büzülmemiş örneklem ortalamasını geçtiğine ve en çok $\sigma^2/n$ gürültüsü $\theta^2$ sinyaline göre büyük olduğunda yardımcı olduğuna dikkat edin. Yürüttüğümüz sayılar için ($\theta=1$, $\sigma=4$, $n=30$) formül daha önce seçtiğimiz çarpan olan $c^\star=1/1.533\approx0.65$ değerini verir ve MSE'yi $0.533$ düzeyinden $0.348$ düzeyine indirir. :numref:`fig_mdl-bias-variance-u-curve` her iki hata bileşenini ve toplamlarını $c$'ye karşı çizer. Burada klasik U biçimli eğri tamdır; çünkü azalan bir parabol ile artan bir parabolün toplamından ibarettir.

<!--en:7d91e984-->
![$\theta=1$, $\sigma=4$ ve $n=30$ için $c$'nin fonksiyonları olarak $c\,\bar x$ büzülmüş ortalamasının karesel yanlılığı ve varyansı. Toplamları olan MSE, $c^\star\approx0.65$ noktasında minimumuna ulaşarak $c=1$ noktasındaki küçültülmemiş örneklem ortalamasının 0.53 değerine karşılık 0.35 düzeyine iner.](../img/mdl-prob-bias-variance-u-curve.svg)

<!--en:d95323c6-->
Elbette bir pürüz vardır: $c^\star$ bilinmeyen $\theta$ parametresine bağlı olduğundan veriden doğrudan hesaplanamaz. Daha da kötüsü, $\theta$ değerini bilmeden sabit bir büzülme çarpanı seçmek ağır biçimde ters tepebilir. Gerçek ortalama $\theta=10$ olsaydı aynı $c=0.65$ değerini kullanmak $-3.5$ yanlılığa ve $12.25+0.23\approx12.5$ MSE değerine, yani $\bar x$ ortalamasının $0.533$ hatasından yirmi kat daha kötü bir sonuca yol açardı. $0$'a doğru büzmek yalnızca gerçek değer gerçekten $0$ yakınında yattığında işe yarar. Alıştırma :exref:`ex_mdl-statistics-shrinking-mean`, $c^\star$ içine bir $\theta$ tahmini koyduğumuzda ne olduğunu inceler; Alıştırma :exref:`ex_mdl-statistics-stein` ise ünlü bir sürprizi ortaya çıkarır: üç veya daha fazla boyutta veriye dayalı benzer bir büzülme, $\theta$ parametresinin *her* değeri için örneklem ortalamasını geçer.

<!--en:f6ac78f2-->
Aynı yanlılık-varyans ödünleşimi gözetimli tahmini de yönetir. Herhangi bir sabit $x$ girdisinde rastgele bir veri kümesi üzerinde eğitilen bir modelin $\hat f(x)$ tahmini, gerçek $f^*(x)$ regresyon fonksiyonunun bir tahmin edicisidir. Taze bir etiket üzerindeki beklenen karesel hatası, bu tahmin edicinin MSE değeri artı etiket gürültüsünün indirgenemez varyansına eşittir (:numref:`sec_generalization_basics`). Pek çok model ailesi boyunca esneklik eklemek varyansı artırırken yanlılığı azaltır ve düzenlileştirme büyük ölçüde $c$ büzülme çarpanı gibi davranır :cite:`Geman.Bienenstock.Doursat.1992`. Bununla birlikte aşırı parametreli modern modellerde test hatasının her zaman basit bir U eğrisi çizmediğini unutmayın: modelin kendi eğitim verisine tam uyum sağladığı aradeğerleme eşiğinin ötesinde test hatası ikinci kez inişe geçebilir (:numref:`subsec_mdl-double-descent-example`).

<!--en:5f5d149f-->
### Tutarlılık ve Etkinlik

<!--en:8807af35-->
Yanlılık ve varyans bir tahmin ediciyi sabit bir $n$ örneklem büyüklüğünde değerlendirir. Ayrı bir soru, giderek daha fazla veri topladığımızda ne olduğudur: tahmin sonunda gerçeğe kilitlenir mi? Bir $\hat\theta_n$ tahmin edicisi $\theta$ değerine *olasılıkta yakınsıyorsa*, yani aşağıdaki koşul sağlanıyorsa *tutarlıdır* deriz:

<!--en:26b82330-->
bu durum $\hat\theta_n\xrightarrow{P}\theta$ biçiminde yazılır. Sezgisel olarak herhangi bir $\varepsilon>0$ toleransı için $\theta$ değerini $\varepsilon$ payından fazla ıskalama olasılığı örneklem büyüdükçe sıfıra küçülür.

<!--en:53908f02-->
Yanlılık-varyans ayrışımı tutarlılığı denetlemenin hızlı bir yolunu verir. Negatif olmayan $(\hat\theta_n-\theta)^2$ rastgele değişkenine $\varepsilon^2$ eşiğiyle Markov eşitsizliğini (:numref:`sec_mdl-random_variables`) uygulamak büyük bir hata olasılığını doğrudan MSE ile sınırlar:

<!--en:13ec8c50-->
Sonuç olarak $n\to\infty$ iken hem yanlılık hem de varyans sıfıra gidiyorsa tahmin edicinin tutarlı olduğu garanti edilir. Koşullardan hiçbiri tek başına yeterli değildir. Yalnızca ilk gözlemi tutan $\hat\theta_n=x_1$ her $n$ için yansızdır, ancak varyansı $\sigma^2$ düzeyinde takılı kaldığı için hiçbir zaman yakınsamaz. Tersine $\bar x+1$ tahmin edicisinin varyansı $\sigma^2/n\to0$ sağlar, ama yanlış değere yakınsar. $s_0^2$ yerine koyma varyansı ise mutlu orta yolu örnekler: her sonlu $n$ değerinde yanlı olsa da $-\sigma^2/n$ yanlılığı ve (sonlu bir dördüncü moment varsayımıyla) varyansı $n$ büyüdükçe yok olur; dolayısıyla tutarlıdır.

<!--en:4c98a95a-->
Bu sınırı örneklem ortalamasına uygulamak ortalama almanın çalışmasını sağlayan temel sonucu verir.

<!--en:2822b65a-->
**Önerme (zayıf büyük sayılar yasası).** *$x_1,\ldots,x_n$, ortalaması $\mu$ ve sonlu varyansı $\sigma^2$ olan bağımsız ve özdeş dağılımlı değişkenlerse $\bar x_n=\frac1n\sum_{i=1}^n x_i$ örneklem ortalaması şu eşitsizliği sağlar:*

<!--en:f36d634f-->
**İspat.** Beklentinin doğrusallığı uyarınca $\mathbb{E}[\bar x_n]=\mu$ olur; dolayısıyla yanlılık sıfırdır. Değişkenler bağımsız olduğundan toplamlarının varyansı varyanslarının toplamına eşittir ve $\textrm{Var}(\bar x_n)=n\sigma^2/n^2=\sigma^2/n$ verir. Yukarıdaki Markov sınırında $\textrm{MSE}=\sigma^2/n$ yerine koymak sağ tarafı $n\to\infty$ iken sıfıra giden eşitsizliği üretir. $\blacksquare$

<!--en:708e6d6f-->
Aslında yasa, ispatı daha uzun olsa da sonlu ortalama $\mathbb{E}|x_1|<\infty$ gibi daha zayıf bir varsayım altında da geçerlidir :cite:`Wasserman.2013`. Bu yalın teorem makine öğrenmesinin büyük bölümünün temelini oluşturur: bir integralin Monte Carlo tahmininin neden yakınsadığını, geniş bir test kümesindeki doğruluğun neden gerçek doğruluğu yansıttığını ve ortalama eğitim kaybının neden beklenen kaybı izlediğini açıklar. Bununla birlikte sınırın kendisi oldukça gevşektir. 1000 soru üzerinde %91.2 doğruluğa sahip sınıflandırıcımız için test doğruluğunun $\theta$ değerini 3 yüzde puanından fazla ıskalama olasılığının yalnızca en çok $0.0803/(1000\cdot0.03^2)\approx0.09$ olmasını garanti ederken Gauss yaklaşıklığı bu olasılığı $0.001$ yakınına koyar. Gerçek gücü genelliğindedir: sonlu varyansın ötesinde hiçbir şey varsaymaz. :numref:`sec_mdl-concentration-generalization` içinde daha güçlü kuyruk varsayımları sağlandığında çok daha sıkı sınırlar türeteceğiz.

<!--en:b667d19f-->
Tutarlılık yalnızca bir taban çizgisidir; iki tutarlı tahmin edici arasında ayrım yapmaz. Yansız tahmin ediciler arasında daha küçük varyansa sahip olanı daha *etkindir*, yani aynı kesinliğe daha az örnekle ulaşır. Gauss verisi için hem örneklem ortalaması hem de örneklem medyanı $\mu$ için yansızdır; ancak büyük $n$ değerlerinde medyanın varyansı kabaca $\frac{\pi}{2}\,\sigma^2/n$ düzeyindedir (Alıştırma :exref:`ex_mdl-statistics-median-se`). Dolayısıyla medyan, ortalamanın standart hatasını yakalamak için yaklaşık $\pi/2\approx1.57$ kat daha fazla veriye ihtiyaç duyar ve etkinliği $2/\pi\approx64\%$ olur. $n=30$ benzetimimiz $0.53$ karşısında $0.80$ değeriyle bu orana zaten işaret etmişti. Buna karşılık örneklem oranı, bir Bernoulli parametresinin herhangi bir yansız tahmin edicisinin ulaşabileceği en küçük varyansa, yani Cramér-Rao sınırı olarak bilinen temel alt limite ulaşır (:numref:`subsec_mdl-cramer-rao`).

<!--en:855dbc7b-->
### Monte Carlo Tahmini

<!--en:3fc181ac-->
Şimdiye dek örneklemlerimiz dış veriden geldi: test soruları, gürültülü ölçümler veya eğitim çalıştırmaları. Oysa büyük sayılar yasası örneklerin nereden geldiğiyle ilgilenmez; bu da örneklem ortalamasını güçlü bir hesaplama aracına dönüştürür. Derin öğrenmede karşılaştığımız beklentilerin çoğu (beklenen bir kayıp, bir normalleştirme sabiti veya ikisinden birinin gradyanı) kapalı biçimi olmayan ve sayısal ızgaraların umutsuzca pahalı kaldığı binlerce boyuta yayılan integrallerdir. Bir ızgara kuramadığımızda bile genellikle örnek çekebiliriz. Fikir ilk elektronik bilgisayarlara kadar uzanır :cite:`Metropolis.Ulam.1949`: $p$ yoğunluklu bir $X$ rastgele değişkeni için $\mathbb{E}[g(X)]$ değerine yaklaşmak üzere $p$ yoğunluğundan bağımsız $x_1,\dots,x_n$ örnekleri çekin ve fonksiyon değerlerinin ortalamasını alın:

<!--en:791ea291-->
Bir **Monte Carlo** tahminini, değerlendirme noktaları eşit $1/n$ ağırlığıyla rastgele seçilen ve $p$ yoğunluğunun yüksek olduğu yerlere kendiliğinden daha fazla nokta yerleştiren bir Riemann toplamı olarak düşünebilirsiniz. :eqref:`eq_mdl-lln` büyük sayılar yasası uyarınca bu ortalama yansızdır ve $n\to\infty$ iken $\mathbb{E}[g(X)]$ değerine yakınsar. Yakınsama hızını varyansı belirler: $X_1,\dots,X_n$ değişkenleri $p$ yoğunluklu bağımsız ve özdeş dağılımlıysa ve $\sigma^2=\textrm{Var}(g(X))$ sonluysa,

<!--en:9a72057b-->
Burada matematiksel açıdan yeni hiçbir şey yoktur: bu ifade $x_i$ rolünü $g(X_i)$ teriminin oynadığı (:numref:`sec_mdl-joint-distributions`), büyük sayılar yasasındaki bir örneklem ortalamasının $\sigma^2/n$ varyansından ibarettir. Olağanüstü olan sonuçtur. Karekök ortalama karesel hata $\sigma/\sqrt n$ hızında küçülür. İlk bakışta bu yavaştır: doğrulukta fazladan bir ondalık basamak kazanmak 100 kat daha fazla örnek gerektirir. Ne var ki $x$'in boyutu üste hiçbir zaman görünmez ve örneklemenin yüksek boyutlarda çalışmasının tek nedeni boyuttan bu bağımsızlıktır. Vazgeçilmez tek koşul sonlu varyanstır; :numref:`sec_mdl-random_variables` içinde gördüğümüz üzere ağır kuyruklar bir ortalamayı raydan çıkarabilir (bkz. Alıştırma :exref:`ex_mdl-random-variables-heavy-tail-averages`).

<!--en:bd13e2ba-->
Bunu gerekirci bir ızgarayla karşılaştırın. $d$ boyutta $\epsilon$ ızgara aralığına ulaşmak $N=\epsilon^{-d}$ değerlendirme noktası gerektirir. :numref:`sec_mdl-integral_calculus` içindeki sol uç nokta kuralının hatası $\epsilon=N^{-1/d}$ ile orantılıdır ve *orta nokta kuralı* (her hücreyi merkezinde değerlendirme) gibi ikinci mertebeden bir kural bunu $\epsilon^2=N^{-2/d}$ düzeyine iyileştirir. Monte Carlo ise her boyutta $N^{-1/2}$ hızını korur. Tek boyutta orta nokta ızgarası kolayca kazanır; $d=4$ boyutunda üsler eşitlenir; $d=10$ boyutuna gelindiğinde ızgara $N^{-1/5}$ hızına yavaşlarken Monte Carlo hâlâ $N^{-1/2}$ hızında yakınsar. Paydaki $\sigma$ değeri $d$ ile büyüyebilse de üs hiçbir zaman bozulmaz (Alıştırma :exref:`ex_mdl-integral-calculus-grids-monte-carlo`).

<!--en:fc6c3a9c-->
Bu $1/\sqrt n$ hızını somut bir integral üzerinde iş başında görelim: $[0,1]$ üzerinde tekdüze $U$ için $\int_0^1e^{-x^2}dx=\mathbb{E}[e^{-U^2}]$. Tam değeri $\tfrac{\sqrt\pi}2\operatorname{erf}(1)=0.746824$ olarak verilir. Aşağıda $\sigma=\mathrm{sd}(e^{-U^2})\approx0.2$ örneklemlerden tahmin edilmek üzere gerçek hatayı öngörülen $\sigma/\sqrt n$ ölçeğiyle karşılaştırarak onun kuvvetleri boyunca kümülatif ortalamayı izliyoruz.

<!--en:1e476f83-->
Gözlenen hatalar öngörülen $\sigma/\sqrt n$ ölçeğini yakından izler; bununla birlikte her satır yine de yalnızca tek bir rastgele gerçekleşmedir: tekil bir hata $\sigma/\sqrt n$ değerini nadiren iki veya üç kattan fazla aşar ve zaman zaman çok altına düşer. Hatanın örneklem büyüklükleri boyunca sürekli olarak nasıl davrandığını görmek için logaritmik aralıklı 200 adet $n$ değerinde tek bir kümülatif ortalamayı, :eqref:`eq_mdl-mc-variance` bağıntısının tam olarak öngördüğü büyüklük olan 200 bağımsız çalıştırma üzerindeki karekök ortalama karesel hatayla yan yana çizelim.

<!--en:1bb9ef08-->
İki eğri arasındaki farka dikkat edin. Tek bir kümülatif ortalama, yakın $n$ değerlerindeki noktaları neredeyse aynı örneklerin tamamını paylaştığı için kuramsal doğrunun üstünde ve altında dolaşır ve hata sıfırı her kestiğinde keskin biçimde aşağı dalar. Buna karşılık 200 bağımsız çalıştırma üzerinden ortalaması alınan karekök ortalama karesel hata, her $n$ değerinde $\sigma/\sqrt n$ doğrusunun yaklaşık %20 komşuluğunda kalır ve dört büyüklük mertebesinin tamamı boyunca $-\tfrac12$ eğimiyle düzenli biçimde düşer.

<!--en:3eb1c7e2-->
## Hipotez Testi

<!--en:ae38a93e-->
Bir hata çubuğu tek bir tahminin ne kadar belirsiz olduğunu söyler; ancak makine öğrenmesindeki kararların çoğu iki tahmini karşılaştırır: yeni bir mimari, optimize edici veya düzenlileştirme hilesi temel modeli gerçekten geçti mi? Bu alt bölümde önce benzetim yoluyla sıfırdan bir karşılaştırma testi kuracak, ardından kapalı biçimli karşılığını türetecek ve son olarak gerçek bir kazancı güvenilir biçimde saptamak için bir deneyin ne kadar veriye ihtiyaç duyduğunu soracağız.

<!--en:5b2aff34-->
### İki Modelin Karşılaştırılması

<!--en:65471322-->
Bir sinir ağını eğitmek doğası gereği rastgeledir: ağırlık ilklemesi, veri karıştırma ve *seyreltme* (dropout) maskelerinin tümü rastgele tohuma göre değişir; bu nedenle birebir aynı eğitim betiğini iki kez çalıştırmak biraz farklı test doğrulukları üretir. A modelini ve B modelini her biri için 20 tohum boyunca eğittiğimizi ve test doğruluklarını kaydettiğimizi varsayalım. Tohumdan tohuma gürültünün tek bir çalıştırmayı kabaca bir yüzdelik puan kaydırdığını, B modelinin ise gerçekte 0.8 yüzdelik puan daha iyi olduğunu düşünün. Yalnızca bu 40 sayıya bakarak B'nin daha iyi olduğunu söyleyebilir miyiz? Doğal özet, bizim *test istatistiğimiz* olarak işlev görecek olan iki ortalama doğruluk arasındaki farktır.

<!--en:920bacf2-->
Her hipotez testi, çürütmeye çalıştığı kuşkucu iddiayı ifade ederek başlar. Burada *sıfır hipotezi* $H_0$, her iki doğruluk listesinin de aynı dağılımdan geldiğini, dolayısıyla iki modelin ortalamada eşit derecede iyi başarım gösterdiğini ileri sürer. *Karşıt hipotez* $H_A$ ise dağılımlarının farklı olduğunu ileri sürer. Ardından şunu sorarız: $H_0$ doğru olsaydı en az bizimki kadar büyük bir fark görmek ne kadar şaşırtıcı olurdu? Farkın yalnızca şans eseri ortaya çıkması çok düşük olasılıklıysa $H_0$ hipotezini *reddederiz*; aksi halde *reddedemeyiz*. Bu bakışımsız ifade bilinçlidir: $H_0$ hipotezini reddedememek modellerin eşit olduğunu kanıtlamaz; tıpkı mahkemede verilen "suçsuz" kararının masumiyeti kanıtlamaması gibi.

<!--en:1f4c3ada-->
### Permütasyon Testi

<!--en:21d68828-->
Gözlenen bir farkın $H_0$ altında şaşırtıcı olup olmadığına karar vermek için, $H_0$ geçerliyken bu farkın sahip olduğu ve *sıfır dağılımı* olarak adlandırılan dağılımı bilmemiz gerekir. Dikkat çekici bir biçimde, Gauss dağılımı veya başka herhangi bir parametrik biçim varsaymadan bir *permütasyon testi* :cite:`Fisher.1935` kullanarak bu dağılımı doğrudan veriden oluşturabiliriz. Mantık basittir: her iki liste gerçekten aynı dağılımdan gelmiş olsaydı "A" ve "B" etiketleri hiçbir bilgi taşımazdı. Bu 40 sayının 20'şerli iki gruba herhangi bir şekilde yeniden atanması, gözlemlediğimiz bölünme kadar olası olurdu. Etiketleri karıştırıp ortalama farkı yeniden hesaplayarak ve bunu $R$ kez tekrarlayarak salt şansın ürettiği fark aralığını ortaya çıkarırız. Aşağıdaki yardımcı fonksiyon $R$ karıştırmanın tümünü tek seferde vektörleştirir ve karıştırılmış bir farkın mutlak değerce gözlenen farktan ne sıklıkta en az onun kadar büyük çıktığını sayar.

<!--en:8dc0739c-->
Gözlenen etiketlemeyi $R+1$ karıştırmadan biri olarak dahil etmek *$p$-değerini* verir:

<!--en:36c7221a-->
Bu değer, $H_0$ altında gerçekte gördüğümüz fark kadar veya ondan daha uç bir fark gözlemleme olasılığını tahmin eder. Çok küçük bir $p$-değeri, etiketler anlamsız olsaydı bu kadar büyük bir farkın nadiren ortaya çıkacağı anlamına gelir. Bu $p$-değerinin *iki yönlü* olduğuna dikkat edin: her iki yöndeki büyük farklar da $H_0$ aleyhine sayılır. (Yalnızca B'nin A'yı geçip geçmediğini sorsaydık tek yönlü bir test yalnızca gözlenen pozitif fark kadar veya daha büyük karıştırılmış farkları sayardı.)

<!--en:882d0c79-->
Veriye bakmadan önce bir $\alpha$ *anlamlılık düzeyine* (geleneksel olarak $\alpha=0.05$) bağlı kalır ve $p\le\alpha$ olduğunda $H_0$ hipotezini reddetmeyi kabul ederiz. Testi çalışırken görmek için yukarıdaki sayılarla bir benzetim deneyi çalıştıralım.

<!--en:ee82cc90-->
Her deney yeni tohumlar çektiği için gözlenen fark çalıştırmadan çalıştırmaya gerçek $0.008$ değeri etrafında dalgalanır. Çoğu çalıştırmada $p$ değeri $0.05$'in altına düşer ve test $H_0$ hipotezini reddeder; ancak burada da olabileceği gibi fark edilir bir azınlıkta reddedemez. Tam bir yüzdelik puanlık tohum gürültüsü altında model başına 20 tohum, 0.8 puanlık bir kazancı yakalamak için her zaman yeterli değildir. Az sonra bunun tam olarak ne sıklıkta gerçekleştiğini ölçecek ve testteki bir kusurdan ziyade deneyin örneklem büyüklüğünü yansıttığını göreceğiz.

<!--en:e0791c8d-->
Karıştırılmış farkların histogramını gözlenen farkla (ve negatif ayna görüntüsüyle) yan yana çizmek sıfır dağılımını görsel olarak incelememizi sağlar.

<!--en:4cc8a21b-->
Permütasyon testi verinin biçimi hakkında hiçbir varsayımda bulunmamış olsa da karıştırılmış farklar sıfır merkezli düzgün bir çan eğrisine yerleşir ve gözlenen fark tipik olarak kuyruklardan birine düşer. En iyisi de birebir aynı tarif *herhangi* bir iki gruplu özet istatistik için çalışır: medyan farkları, hata oranları veya doğrulama kayıpları. (Ortalamalar kapalı biçimde karşılaştırıldığında bunun klasik karşılığı Welch $t$-testidir.) Her hipotez testi aynı disiplini izler: $H_0$ ve $H_A$ hipotezlerini belirtin, $\alpha$ düzeyini sabitleyip anlamlı bir etkiyi saptayacak büyüklükte bir örneklem büyüklüğü seçin ve ancak ondan sonra veriyi toplayıp $p$-değerini hesaplayarak $p\le\alpha$ ise $H_0$ hipotezini reddedin.

<!--en:2ade0f15-->
### $z$-Testi

<!--en:951e309a-->
Karıştırma sıfır dağılımını deneysel olarak kurarken, varyansı bilinen Gauss verisi varsaymak bize hem $p$-değeri hem de saptama oranı için kapalı biçimli formüller verir. Bilinen bir $\sigma$ ile $x_1,\ldots,x_n$ gözlemlerinin bağımsız ve özdeş dağılımlı $\mathcal N(\mu,\sigma^2)$ olduğunu ve $H_0\!:\mu=0$ hipotezini test etmek istediğimizi varsayalım. Aşağıdaki test istatistiğini oluşturmak için örneklem ortalamasını kendi standart hatasıyla standartlaştırırız:

<!--en:cca82d0e-->
$H_0$ altında $\bar x\sim\mathcal N(0,\sigma^2/n)$ olduğundan $T$ standart normal dağılıma uyar. Standart normal birikimli dağılım fonksiyonunu $\Phi$ ile, $\Phi(z_q)=q$ eşitliğiyle tanımlanan $q$-kantilini ise $z_q$ ile gösterelim (örneğin $z_{0.975}\approx1.96$). İki yönlü $p$-değeri $2(1-\Phi(|T|))$ olduğundan $p\le\alpha$ koşulu $|T|\ge z_{1-\alpha/2}$ koşuluna eşdeğerdir. $\alpha=0.05$ düzeyinde örneklem ortalaması $0$'dan $1.96$ standart hatadan daha uzağa düştüğünde $H_0$ hipotezini reddederiz. :numref:`fig_mdl-statistical_significance` bu iki ret kuyruğunu vurgular.

<!--en:922bf473-->
![$\alpha=0.05$ düzeyinde iki yönlü $z$-testinin ret bölgesi. $H_0$ altında standartlaştırılmış istatistik standart normal dağılıma uyar: merkez bölge $1-\alpha=0.95$ olasılığını taşırken $\pm1.96$ ötesindeki iki kuyruk birlikte $\alpha$ olasılığını taşır. Kuyruklardan birinde istatistik gözlemlemek $H_0$ altında nadir olacağından $H_0$ hipotezini reddederiz.](../img/mdl-prob-significance.svg)

<!--en:4d7732eb-->
İki modelli karşılaştırmamız bu testin doğrudan iki örneklemli bir sürümüne sahiptir. Model başına $k$ bağımsız tohum ve tohum başına $\sigma$ standart sapmasıyla $\bar x_B-\bar x_A$ ortalama farkının varyansı $2\sigma^2/k$ olur; dolayısıyla $T=(\bar x_B-\bar x_A)/(\sigma\sqrt{2/k})$ istatistiği $H_0$ altında standart normaldir. $\sigma=0.01$ ve $k=20$ değerlerini yerine koymak fark için $0.0032$ standart hata verir. Bu nedenle $0.008$ büyüklüğündeki gerçek bir iyileşme sıfırın $2.5$ standart hata üzerinde, $1.96$ eşiğinin ilerisinde ama çok da rahat olmayan bir payla yer alır.

<!--en:827424d9-->
### İki Tür Hata ve Güç

<!--en:becf5cb2-->
Her hipotez testi iki biçimde yanılabilir ve iyi bir deney tasarımı her ikisini de kontrol altında tutar. Doğru olan bir $H_0$ hipotezini reddedip gerçekte var olmayan bir iyileşme iddia ettiğimizde *birinci tür hata* (veya yanlış pozitif) oluşur. Yanlış olan bir $H_0$ hipotezini reddedemeyip gerçek bir iyileşmeyi kaçırdığımızda ise *ikinci tür hata* (veya yanlış negatif) oluşur. Bunların olasılıkları şöyledir:

<!--en:27e11e54-->
Burada $\beta$, 0.8 yüzdelik puanlık gerçek bir fark gibi belirli bir alternatifte hesaplanır. Tümleyeni olan $1-\beta$ testin *gücü* olarak adlandırılır: deneyin söz konusu gerçek etkiyi fiilen saptama olasılığıdır. :numref:`fig_mdl-type-i-ii-matrix` olası dört sonucu özetler.

<!--en:abc13f8b-->
![Bir hipotez testinin $2\times 2$ karar matrisi: köşegende doğru kararları, köşegen dışında birinci tür hatayı ($\alpha$ oranı) ve ikinci tür hatayı ($\beta$ oranı), doğru ret hücresinde ise istatistiksel gücü ($1-\beta$) gösterir.](../img/mdl-prob-type-i-ii-matrix.svg)

<!--en:ad311da2-->
"$p\le\alpha$ olduğunda reddet" gibi basit bir kural neden tam olarak $\alpha$ değerinde bir birinci tür hata oranını garanti eder? Çünkü $H_0$ altında $p$-değeri $[0,1]$ üzerinde tekdüze dağılımlıdır. Bu gerçeği ispatlamaya değer: yalnızca bir anlamlılık düzeyinin ne anlama geldiğini açıklamakla kalmaz, aynı zamanda ileride çoklu testi anlamanın da anahtarıdır.

<!--en:1c5acfb3-->
**Önerme ($p$-değerleri sıfır hipotezi altında tekdüze dağılımlıdır).** *$T$ test istatistiği $H_0$ altında sürekli bir $F$ birikimli dağılım fonksiyonuna sahip olsun ve $p=1-F(T)$ (tek yönlü) veya $p=2\min\{F(T),1-F(T)\}$ (iki yönlü) olsun. Bu durumda her $\alpha\in[0,1]$ için $P_{H_0}(p\le\alpha)=\alpha$ olur.*

<!--en:1e71fea8-->
**İspat.** Önce $U=F(T)$ değişkeninin $[0,1]$ üzerinde tekdüze dağıldığını gösteririz. Herhangi bir $u\in(0,1)$ için $t_u$, $F(t)=u$ eşitliğini sağlayan en büyük $t$ değeri olsun; $F$ sürekli olduğu ve $0$'dan $1$'e uzandığı için böyle bir değer vardır. $F$ azalmayan olduğundan $F(T)\le u$ eşitsizliği ancak ve ancak $T\le t_u$ olduğunda sağlanır; bu da $P(U\le u)=F(t_u)=u$ sonucunu verir. Tek yönlü $p$-değeri için buradan doğrudan $P(1-U\le\alpha)=P(U\ge1-\alpha)=\alpha$ çıkar. İki yönlü $p$-değeri için $2\min\{U,1-U\}\le\alpha$ olayı $U\le\alpha/2$ veya $U\ge1-\alpha/2$ anlamına gelir; bu iki ayrık olayın her biri $\alpha/2$ olasılığına sahip olduğundan birleşimlerinin olasılığı $\alpha$ olur. $\blacksquare$

<!--en:adbccce2-->
Permütasyon $p$-değeri için daha da basit bir sayma argümanı aynı garantiyi verir. $H_0$ altında gözlenen etiketleme ile $R$ rastgele karıştırma tamamen birbiriyle değiştirilebilir olduğundan, gözlenen farkın $R+1$ sıradan herhangi birine düşme olasılığı eşittir. Dolayısıyla $p\le\alpha$ durumu yalnızca gözlenen fark mutlak değerce en büyük $\lfloor\alpha(R+1)\rfloor$ sıra arasına girdiğinde gerçekleşir ve $P_{H_0}(p\le\alpha)\le\alpha$ sonucunu verir (eşitlikler $p$ değerini yalnızca artırabilir). Pay ve paydadaki $+1$ teriminin önemli olmasının nedeni budur: $\alpha$ düzeyindeki bir testin doğru olan sıfır hipotezini en fazla $\alpha$ oranında reddetmesini güvence altına alır.

<!--en:7ac76fb0-->
$H_0$ yanlış olduğunda $p$-değerlerinin dağılımına ne olur? Aradaki karşıtlığı görmek için model başına 20 tohumla, önce hiçbir gerçek fark yokken, ardından $0.008$ büyüklüğündeki gerçek farkımızla 2000 adet iki örneklemli $z$-testinin benzetimini yapalım ve elde edilen $p$-değerlerinin on eşit aralıklı histogramını çizelim.

<!--en:aa79aa03-->
$H_0$ geçerliyken ($0.000$ fark) histogram düzdür: $p$-değerlerinin kabaca onda biri her bir aralığa düşer ve yaklaşık %5'i $0.05$ veya altına iner. $0.008$ büyüklüğünde gerçek bir fark olduğunda ise $p$-değerleri sıfır yakınında keskin biçimde yığılır: yaklaşık %80'i $0.1$'in altına ve %70 ile %74 arası $0.05$ veya altına düşer. Bu ret oranı testin gücüdür ve aşağıdaki kapalı biçimli formülümüz bunu $0.72$ olarak öngörür.

<!--en:38e047ed-->
Bu formülü türetmeden önce $p$-değerinin iki klasik yanlış yorumuna karşı dikkatli olmakta yarar vardır :cite:`Wasserstein.Lazar.2016`. Birincisi, $p$-değeri *$H_0$ doğru varsayıldığında* en az bu kadar uç veri görme olasılığıdır; $H_0$ hipotezinin doğru olma olasılığı *değildir* (bunun için bir önsel dağılım ve Bayes kuralı gerekir). İkincisi, büyük bir $p$-değeri $H_0$ hipotezinin geçerli olduğunu kanıtlamaz; yalnızca deneyin belki de yeterli güce sahip olmadığı için bir etki saptayamadığını söyler.

<!--en:5380804c-->
Şimdi bu gücü tek örneklemli $z$-testi için açıkça hesaplayalım. Gerçek ortalama $\mu\ne0$ olduğunda $T$ istatistiği $\sqrt n\,\mu/\sigma$ ortalamalı ve 1 varyanslı normal dağılıma uyar. *Standartlaştırılmış etkiyi* $\delta=|\mu|/\sigma$ (gürültü birimi cinsinden ölçülen etki büyüklüğü) olarak tanımlarsak test $|T|\ge z_{1-\alpha/2}$ olduğunda reddeder ve bunun gerçekleşme olasılığı

<!--en:35d69eea-->
ihmal edilebilir karşı kuyruk $\Phi(-\delta\sqrt n-z_{1-\alpha/2})$ atıldıktan sonra yukarıdaki ifadeye eşit olur. Böylece güç, $\delta$ etki büyüklüğüyle ve $\sqrt n$ ile artar. $\delta=1$ gibi büyük bir etki için $n=8$ gözlem bile $\Phi(2.83-1.96)\approx0.81$ gücünü verir.

<!--en:9cdad69b-->
İki örneklemli model karşılaştırmamızda $\delta=0.008/0.010=0.8$ olmak üzere istatistiğin ortalaması $\delta\sqrt{k/2}$ değerindedir; dolayısıyla model başına $k$ tohumla $z$-testinin gücü $\Phi(0.8\sqrt{k/2}-1.96)$ olur: 20 tohumla yaklaşık $0.72$, 5 tohumla ise yalnızca $0.24$. Bu formül $\sigma$ değerini önceden bildiğimizi varsaydığından, önceden hiçbir şey tahmin etmeyen permütasyon testinin her bir tohum bütçesi için 400 yeni benzetim deneyinde nasıl başarım gösterdiğini kontrol edelim.

<!--en:93e44433-->
400 çalıştırma boyunca permütasyon testi 20 tohumlu deneylerin yaklaşık %70'inde, 5 tohumlu deneylerin ise yalnızca yaklaşık %20'sinde ret kararı verir (her oran çalıştırmadan çalıştırmaya kabaca iki yüzdelik puan dalgalanır). Permütasyon testi gürültüyü fiilen veriden tahmin ettiği ve bu da küçük bir güç kaybına mal olduğu için her iki sayı da $z$-testi formülünün biraz altında kalır. Öyleyse 20 tohumla bile deneyimiz gerçek bir 0.8 puanlık kazancı on seferde kabaca üç kez kaçırır; yalnızca 5 tohumla ise beş seferde dört kez kaçırır. $0.2$ gücündeki bir testte reddedememek bize neredeyse hiçbir şey söylemez. Uygulamada araştırmacılar genellikle en az $0.8$ gücünü hedefler.

<!--en:f53d258d-->
### Örneklem Büyüklüğü

<!--en:68ce6eb1-->
Bir deneyin yetersiz güce sahip olduğunu iş işten geçtikten sonra fark etmek yerine örneklem büyüklüğünü baştan planlayabiliriz. Güç formülünü $1-\beta$ değerine eşitlemek $\delta\sqrt n-z_{1-\alpha/2}=z_{1-\beta}$ bağıntısını verir ve $n$ için çözmek, standartlaştırılmış bir $\delta$ etkisini $\alpha$ anlamlılık düzeyinde ve $1-\beta$ gücüyle saptamak için gereken örneklem büyüklüğünü verir:

<!--en:1df798ad-->
Dikkat çekici $1/\delta^2$ ölçeklenmesine dikkat edin: hedef etki büyüklüğünü yarıya indirmek dört kat fazla veri gerektirir. Standart $\alpha=0.05$ ve $0.8$ güç ölçütü için $z_{0.975}\approx1.960$ ve $z_{0.8}\approx0.842$ değerlerine sahibizdir; bu da kullanışlı $n\approx7.85/\delta^2$ pratik kuralına sadeleşir. :numref:`fig_mdl-power` farklı etki büyüklükleri boyunca ortaya çıkan güç eğrilerini çizer.

<!--en:3554721a-->
![$\alpha=0.05$ düzeyinde iki yönlü $z$-testinin örneklem büyüklüğü $n$'ye karşı gücü; her standartlaştırılmış $\delta$ etkisi için bir eğri çizilmiştir. Her eğri, testin yalnızca şans eseri reddettiği $\alpha$ yakınından (noktalı çizgi) başlar ve $1$'e doğru tırmanır. Kesikli çizgi $n\propto 1/\delta^2$ ölçeğinde ulaşılan $0.8$ güç hedefini işaretler: $\delta=1$ için yaklaşık 8 gözlem gerekirken $\delta=0.01$ için bu sayı yaklaşık 78 500'e çıkar.](../img/mdl-prob-power.svg)

<!--en:cf257f58-->
Ortak standart sapması $\sigma$ olan $k$'şar gözlemli iki bağımsız grup karşılaştırıldığında farkın varyansı iki katına çıkarak $\textrm{Var}(\bar x_B-\bar x_A)=2\sigma^2/k$ olur. Buna bağlı olarak grup başına gereken örneklem büyüklüğü de iki katına çıkar:

<!--en:07f3e8f8-->
$\delta=0.8$ olan model karşılaştırmamızda %80 güce ulaşmak model başına $k=2\cdot7.85/0.64\approx25$ tohum gerektirir; bu da 20 tohumun neden hedefin biraz gerisinde kaldığını açıklar.

<!--en:1f74badb-->
### Eşleştirilmiş Karşılaştırmalar

<!--en:e6d5e44d-->
Şimdi açılış bilmecemize geri dönelim: 1000 soruda 912 ve 921 puan alan iki sınıflandırıcı. Daha önce puanlarını bağımsız kabul etmenin aradaki farkı gürültüye gömdüğünü belirtmiştik. Ne var ki her iki model de kritik biçimde *aynı* 1000 soruyu yanıtlamıştır. Bazı sorular her iki model için de kolay, bazıları ise her ikisi için de zordur ve eşleştirilmemiş bir çözümleme tüm bu ortak soru zorluğunu gürültünün içine katar.

<!--en:863ae1d5-->
*Eşleştirilmiş* bir karşılaştırma, doğrudan $i$. soruda B modelinin doğruluğu eksi A modelinin doğruluğu olarak tanımlanan $d_i\in\{-1,0,1\}$ soru bazlı farklarla çalışarak bu ortak değişkenliği ayıklar. Her iki model aynı fikirde olduğunda $d_i=0$ olur. Modellerin 41 soruda ayrıştığını varsayalım: 25 soruda yalnızca B modeli, 16 soruda ise yalnızca A modeli doğru yanıt vererek $+9$ (0.9 yüzdelik puan) düzeyindeki net üstünlüğü oluşturur. İki modelin birbiriyle değiştirilebilir olduğunu söyleyen sıfır hipotezi altında her uyuşmazlık, A veya B lehine sonuçlanma olasılığı eşit olan adil bir yazı tura atışı gibidir. Dolayısıyla uygun sıfır benzetimi, sıfırdan farklı her $d_i$ değerinin işaretini rastgele çevirir; bu yöntem *işaret çevirme permütasyon testi* olarak bilinir. Bu 41 uyuşmazlık üzerinde testi çalıştıralım.

<!--en:744450f8-->
İşaret çevirme testi $p\approx0.21$ döndürür (rastgele işaret çevirmeleri kesin binom olasılığıyla değiştirmek McNemar testini verir). Bunu birebir aynı sayıların eşleştirilmemiş çözümlemesiyle karşılaştırın: eşleştirilmemiş çözümleme yalnızca $0.7$ standart hatalık bir fark ve $p\approx0.47$ verir. Eşleştirme, modellerin uzlaştığı 959 soru artık gürültü katmadığı için farkın standart hatasını yarıya indirerek $0.012$'den $\sqrt{41}/1000\approx0.006$ düzeyine çeker. Yine de 41 uyuşmazlık içinde 25'e 16'lık bir bölünme ikna edici olamayacak kadar küçüktür: 1000 soruluk bir testte dokuz soruluk fark, B modelinin daha iyi olduğunu kanıtlamaz.

<!--en:022490bf-->
Eşleştirme en çok sıfırdan bir değerlendirme tasarlarken önem kazanır. İki modelin gerçek doğruluklarının %90 ve %91 olduğunu ve soruların %4'ünde ayrıştıklarını (yalnızca B'nin doğru olduğu %2.5, yalnızca A'nın doğru olduğu %1.5) varsayalım. Bu durumda $d_i$ değişkeninin ortalaması $0.01$, varyansı ise $\mathbb{E}[d_i^2]-0.01^2=0.04-0.0001=0.0399$ olur ve $\delta=0.01/\sqrt{0.0399}\approx0.050$ standartlaştırılmış etkisini verir. :eqref:`eq_mdl-power-sample-size` uyarınca eşleştirilmiş bir test %80 güce yaklaşık $7.85\cdot0.0399/0.01^2\approx3{,}100$ soruyla ulaşır. Buna karşılık iki modeli ayrı ve bağımsız test kümeleri üzerinde değerlendirmek soru çifti başına $0.9\cdot0.1+0.91\cdot0.09=0.1719$ düzeyinde eşleştirilmemiş varyans bırakır ve *model başına* kabaca $7.85\cdot0.1719/0.01^2\approx13{,}500$ soru gerektirir.

<!--en:95a533fa-->
Bu örnekte eşleştirme her bir test kümesini dört kattan fazla küçültür ve toplam etiketleme emeğini neredeyse dokuz kat azaltır; üstelik iki model daha sık uzlaştığında tasarruf daha da büyür. Pratik kural açıktır: rakip modelleri her zaman aynı test kümesi üzerinde değerlendirin ve soru bazlı farkları çözümleyin. Aynı ilke rastgele tohumlar için de geçerlidir: iki model aynı eğitim tohumlarını paylaştığında tohum bazlı farkların işaretlerini çevirin (Alıştırma :exref:`ex_mdl-statistics-paired-comparisons`).

<!--en:450378e3-->
### Çoklu Test

<!--en:e3c7ede7-->
Şimdiye kadarki her $P(\textrm{reject}\mid H_0)=\alpha$ anlamlılık garantisi, önceden seçilmiş *tek* bir test çalıştırdığımızı varsayar. Oysa makine öğrenmesinde hiperparametre taramaları rutin olarak aynı anda onlarca karşılaştırma çalıştırır. Gerçekte hiçbiri daha iyi değilken 20 yeni yapılandırmayı her biri $\alpha=0.05$ düzeyinde olmak üzere bir temel modelle karşılaştırdığınızı varsayalım. Testler bağımsızsa en az bir yapılandırmanın yanlışlıkla anlamlı görünme olasılığı $1-0.95^{20}\approx0.64$ olur. Yalnızca kazananları cımbızla seçmek veya $p\le\alpha$ olana dek çözümlemeyle tekrar tekrar oynamak (*$p$-değeri avcılığı*), saf gürültüyü güvenilir biçimde yayımlanabilir görünen kazançlara dönüştürür.

<!--en:4a4db39f-->
En basit güvence *Bonferroni düzeltmesidir* :cite:`Bonferroni.1936`: $m$ test çalıştırırken her bir bireysel eşiği $\alpha/m$ düzeyine düşürün. $j$. testin doğru olan sıfır hipotezini yanlışlıkla reddetmesi olayını $A_j$ ile gösterirsek birleşim sınırı şunu verir:

<!--en:01e5ef4b-->
Bu sınırın ne kadar genel olduğuna dikkat edin: $m$ testin birbiriyle nasıl korelasyonlu olduğu hakkında hiçbir varsayımda bulunmadan *herhangi* bir yanlış keşif yapma olasılığını $\alpha$ ile sınırlar. $0.05/20$ düzeyinde çalıştırılan 20 bağımsız test için en az bir yanlış pozitif olasılığı $0.64$'ten $1-(1-0.0025)^{20}\approx0.049$ değerine düşer.

<!--en:397c9b86-->
Ne yazık ki $m$ yüzlere veya binlere ulaştığında $m$'ye bölmek Bonferroni eşiğini o kadar katı hale getirir ki gerçek keşifler gömülüp kalır. Büyük ölçekli taramalarda istatistikçiler bunun yerine *yanlış keşif oranını*, yani reddettiğimiz hipotezler arasındaki beklenen yanlış pozitif oranını kontrol eder. Benjamini-Hochberg yöntemi :cite:`Benjamini.Hochberg.1995`, $p$-değerleri bağımsız veya pozitif bağımlı olduğunda bu oranı $\alpha$ veya altında tutar; Alıştırma :exref:`ex_mdl-statistics-multiple-comparisons` bu kuralı tanıtır ve benzetimde sınar.

<!--en:b5917577-->
## Güven Aralıkları

<!--en:8d83ce42-->
Bir $p$-değeri tek bir aday parametre değeri hakkındaki ikili soruyu yanıtlar. Uygulamada genellikle daha fazlasını isteriz: tahminimizin etrafında doğrudan bir hata çubuğu olarak raporlanan, veriyle tutarlı tüm parametre değerleri aralığını.

<!--en:6bbade3f-->
### Tanım ve Yorumlama

<!--en:6fdf365e-->
Bir *güven aralığı*, tekrarlanan deneylerin belirli bir oranında sabit ve bilinmeyen parametreyi yakalamayı garanti eden bir kuralla üretilir :cite:`Neyman.1937`. Biçimsel olarak $1-\alpha$ düzeyinde bir güven aralığı, veriden hesaplanan ve aşağıdaki koşulu sağlayan rastgele bir $C_n$ aralığıdır:

<!--en:4365ef00-->
Rastgeleliğin nerede durduğunu vurgulamak için bilinçli olarak $\theta\in C_n$ yerine $C_n\ni\theta$ yazarız: $\theta$ sabit bir sayıdır, $C_n$ aralığı ise bir veri kümesinden diğerine kayar. $1-\alpha$ olasılığı *yöntemin* bir özelliğidir. Çok sayıda bağımsız deney boyunca, elde edilen %95 güven aralıklarının en az %95'i $\theta$ parametresini kapsayacaktır. Hesapladığınız tek bir aralık $\theta$ değerini ya içerir ya da kaçırır ve aralığın kendisi hangisinin gerçekleştiğine dair hiçbir ipucu taşımaz. :numref:`fig_mdl-prob-coverage` bunu 100 bağımsız örneklemden çizilen 100 aralıkla gösterir. Uygulamada kullanılan pek çok aralık bu garantiyi yalnızca büyük örneklem limitinde sağlar: *asimptotik* bir $1-\alpha$ aralığı her $\theta$ için $\liminf_{n\to\infty}P_\theta(C_n\ni\theta)\ge1-\alpha$ koşulunu sağlar.

<!--en:80e741db-->
![Her biri kendi bağımsız örnekleminden oluşturulan ve sabit gerçek ortalamaya (kesikli çizgi) karşı çizilen yüz adet %95 güven aralığı. Çoğu aralık gerçeği kapsarken turuncu olanlar kaçırır. %95 garantisi yöntemin uzun vadeli isabet oranını betimler; tek bir aralık başarılı olup olmadığına dair hiçbir işaret vermez.](../img/mdl-prob-coverage.svg)

<!--en:b06b64ac-->
### Gauss Aralığı

<!--en:a089bb5c-->
Her adımın kesin olduğu en temiz durumla başlayalım. Bilinen bir $\sigma$ ile $x_1,\ldots,x_n$ gözlemlerinin bağımsız ve özdeş dağılımlı $\mathcal N(\mu,\sigma^2)$ olduğunu varsayalım. $\bar x\sim\mathcal N(\mu,\sigma^2/n)$ olduğundan yarı genişliği $h=z_{1-\alpha/2}\,\sigma/\sqrt n$ olarak belirlemek, $\bar x$ ortalamasının $1-\alpha$ olasılıkla $\mu$ değerinin $h$ yakınlığına düşmesini sağlar. Şimdi bu eşitsizliği $\mu$ hakkında bir ifade olarak okunacak biçimde ters çevirelim:

<!--en:b3e94417-->
Dolayısıyla her $\mu$ için $P_\mu(\mu\in[\bar x-h,\bar x+h])=1-\alpha$ olur. Bu basit cebirsel ters çevirme, güven aralığının arkasındaki tüm fikirdir. $\alpha=0.05$ düzeyinde aralık $\bar x\pm1.96\,\sigma/\sqrt n$ biçimindedir.

<!--en:fe74aa78-->
Gerçek problemlerde $\sigma$ nadiren bilinir; bu yüzden :eqref:`eq_mdl-unbiased-var` ile verilen $s$ örneklem standart sapmasını yerine koyarız. $s$ veriden tahmin edildiğinde standartlaştırılmış $T=(\bar x-\mu)/(s/\sqrt n)$ istatistiği artık normal dağılmaz. Gauss verisi için $s$ içindeki ek rastgeleliği hesaba katmak üzere normal dağılımdan daha ağır kuyruklara sahip olan $n-1$ serbestlik dereceli Student $t$ dağılımına :cite:`Student.1908` uyar. (Burada bu dağılımı ispatlamadan kabul ediyoruz; Alıştırma :exref:`ex_mdl-distributions-student-t` onu rastgele kesinlikli bir Gauss dağılımı olarak türetir.) $z_{1-\alpha/2}$ yerine $t_{n-1,1-\alpha/2}$ $t$-kantilini koymak şunu verir:

<!--en:3c86f07e-->
Bu aralık her $n\ge2$ için Gauss verisinde $1-\alpha$ kapsamasını yakalar. Küçük örneklem büyüklüklerinde bu ayrım son derece önemlidir: $t_{n-1,0.975}$ değeri $n=2$ için $12.71$, $n=5$ için $2.776$ ve $n=100$ için $1.984$ olup $n$ büyüdükçe $1.96$'ya yakınsar. Uygulamalı çalışmalar boyunca kullanılan temel aralık doğrudan büyük örneklem limitini yerine koyar:

<!--en:d304f64c-->
Bu ifade her sonlu $n$'de biraz fazla dar kalan asimptotik bir %95 aralığıdır. Gauss verisi için gerçek kapsaması $P(|t_{n-1}|\le1.96)$ olup $n=100$ değerinde nominal düzeye yakındır ($0.947$), ancak $n=5$ değerinde $0.878$'e düşer.

<!--en:d35d7447-->
Peki veri Gauss dağılımlı değilse ne olur? Merkezi limit teoremi (:numref:`subsec_mdl-gaussian-clt`) uyarınca varyans sonlu olduğu sürece $\sqrt n(\bar x-\mu)/\sigma$ standart normal dağılıma, büyük sayılar yasası uyarınca da $s$ değeri $\sigma$ değerine yakınsar. Sonuç olarak :eqref:`eq_mdl-gauss_confidence` ifadesi sonlu varyanslı *herhangi* bir dağılımın ortalaması için asimptotik %95 aralığı olmayı sürdürür. $n$'nin ne kadar büyük olması gerektiği verinin biçimine bağlıdır: çarpık dağılımlar daha fazla örnekleme ihtiyaç duyar (Alıştırma :exref:`ex_mdl-statistics-coverage-small-n`); %100'e yakın doğruluklar ise pek çok test kümesi sıfır örneklem varyanslı tam puan ürettiğinden çok daha fazlasına ihtiyaç duyar (Alıştırma :exref:`ex_mdl-statistics-delta-boundary`). Her durumda yarı genişlik $1/\sqrt n$ ile ölçeklenir; dolayısıyla bir hata çubuğunu yarıya indirmek dört kat veri gerektirir.

<!--en:70b1e2c5-->
Test doğruluğu $s^2\approx\hat\theta(1-\hat\theta)$ varyanslı 0/1 göstergelerinin ortalaması olduğundan aynı formül *Wald aralığı* olarak bilinen $\hat\theta\pm1.96\sqrt{\hat\theta(1-\hat\theta)/n}$ ifadesini verir. Bunu 1000 soruluk sınıflandırıcımız ve süregelen yazı tura örneğimiz (13 atışta 9 tura) için hesaplayalım.

<!--en:54ee8e6e-->
Sınıflandırıcı için $91.2\%\pm1.8$ yüzdelik puan elde ederiz. Madeni para için $(0.44,0.94)$ aralığı $\tfrac12$ değerini rahatlıkla içerir ve 13 atışın paranın hileli olduğu sonucuna varmak için çok az olduğunu doğrular. Yanlılığını $\pm0.05$ darlığına sıkıştırmak kabaca $1.96^2\cdot0.69\cdot0.31/0.05^2\approx330$ atış gerektirir.

<!--en:9626b63a-->
Bunu aynı madeni para için Bayesçi bir *güvenilirlik aralığıyla* karşılaştırmak aydınlatıcıdır. Bayesçi çözümleme bizzat $\theta$ parametresini rastgele kabul eder, üzerine bir önsel dağılım koyar ve gözlenen atışlar verildiğinde $1-\alpha$ sonsal olasılığını içeren bir aralık raporlar. Tekdüze bir önsel dağılımla sonsal dağılım $\mathrm{Beta}(10,5)$ (:numref:`sec_mdl-exponential-family`) olur ve merkezi %95 güvenilirlik aralığı (%2.5 ile %97.5 sonsal kantilleri arası) $(0.42,0.87)$ çıkar. Burada sayılar birbirine benzese de iki aralık temelden farklı iddialarda bulunur. Güvenilirlik aralığı, seçilen önsel dağılım altında $\theta$ parametresinin $0.95$ olasılıkla $(0.42,0.87)$ içinde yattığını söyler. Güven aralığı ise $\theta$ ne olursa olsun kendi oluşturma yönteminin sabit gerçek $\theta$ değerini tekrarlanan deneylerin en az %95'inde yakaladığını söyler. Wald aralığının kendi garantisini yalnızca asimptotik olarak karşıladığını da unutmayın: 13 atışta gerçek kapsaması $\theta=\frac12$ için %91 civarındadır ve $\theta=0.05$ değerinde %50'nin altına düşer.

<!--en:7439411d-->
Kapsama tekrarlanan deneyler boyunca tanımlanan bir sıklık olduğundan bunu doğrudan benzetimle test edebiliriz. Her biri $n=100$ standart normal gözlemden oluşan 1000 bağımsız veri kümesi çekelim, her biri üzerinde :eqref:`eq_mdl-gauss_confidence` ile verilen asimptotik aralığı hesaplayalım ve kaç tanesinin gerçek $0$ ortalamasını kapsadığını sayalım.

<!--en:67357641-->
İlk aralık çalıştırmaların yaklaşık %95'inde $0$'ı kapsar ve toplam isabet sayısı 950 yerine 947 etrafında (tipik olarak $\pm14$ içinde) toplanır. Bu üç isabetlik eksiklik rastgele gürültü değildir. $n=100$ değerinde kesin $t$-kantili $1.96$ yerine $t_{99,0.975}=1.984$ olduğundan 1.96 aralığının gerçek kapsaması $P(|t_{99}|\le1.96)=0.947$ olur. 947 etrafındaki $\pm14$ dağılımı ise yalnızca iki binom standart sapmasıdır: $2\sqrt{1000\cdot0.947\cdot0.053}\approx14$. Birebir aynı tarif $k$ eğitim tohumu üzerinden hesaplanan ortalama doğruluk üzerindeki hata çubuğunu da verir: tohumdan tohuma standart sapmayı $\sqrt k$ değerine bölün ve uygun kantille çarpın.

<!--en:fb282910-->
### Testler ve Aralıklar

<!--en:8b92aac1-->
$1.96$ sayısının az önce iki kez karşımıza çıktığını fark etmiş olabilirsiniz: ilki $z$-testinin ret eşiği olarak, ikincisi ise Gauss güven aralığındaki çarpan olarak. Bu bir tesadüf değildir; testler ve güven aralıkları birebir aynı madalyonun iki yüzüdür.

<!--en:398dd4a9-->
Bilinen $\sigma$ ile Gauss verisini ele alalım. $H_0\!:\mu=\mu_0$ hipotezinin iki yönlü bir $z$-testi, $T=\sqrt n(\bar x-\mu_0)/\sigma$ olmak üzere tam olarak $|T|\le z_{1-\alpha/2}$ olduğunda $H_0$ hipotezini reddedemez. Bu eşitsizliği yeniden düzenlemek $h=z_{1-\alpha/2}\,\sigma/\sqrt n$ ile $|\bar x-\mu_0|\le h$ bağıntısını verir; bu da yalnızca $\mu_0\in[\bar x-h,\,\bar x+h]$ demektir. Kısacası *bir %95 güven aralığı, %5 düzeyindeki bir hipotez testinin koruduğu sıfır değerleri kümesidir*. Kapsama garantisi doğrudan testin birinci tür hata oranından çıkar: her $\mu$ için $P_\mu(\mu\in[\bar x-h,\bar x+h])=1-P_\mu(\textrm{the test of }H_0\!:\mu\textrm{ rejects})=1-\alpha$.

<!--en:5b739877-->
Bu ikiliği bu kadar kullanışlı kılan şey *herhangi* bir hipotez testi ailesi için çalışmasıdır. Her aday $\theta_0$ için $H_0\!:\theta=\theta_0$ hipotezinin $\alpha$ düzeyinde bir testine sahipsek testin reddetmediği tüm $\theta_0$ değerlerini toplamak aynı tek satırlık argümanla kendiliğinden bir $1-\alpha$ güven kümesi oluşturur. Açık bir formül başarısız olduğunda veya kötü davrandığında bunun yerine bir testi tersine çevirebiliriz. Örneğin bir model 30 sorunun 29'unu doğru yanıtlarsa Wald aralığı saçma bir biçimde $1$ doğruluğunun ötesine taşar; oysa kesin binom testini tersine çevirmek $[0,1]$ içinde geçerli bir aralık üretir (Alıştırma :exref:`ex_mdl-statistics-delta-boundary`).

<!--en:5f7258e1-->
Bu ikilik aynı zamanda iki modeli karşılaştırırken daha iyi bir alışkanlık önerir: $k$ tohum üzerinden $\bar x_B-\bar x_A\pm1.96\,\sigma\sqrt{2/k}$ gibi fark için bir güven aralığı raporlayın. Bu aralık $0$'ı ancak ve ancak hipotez testi reddettiğinde dışarıda bırakır; üstelik iyileşmenin gerçekte ne kadar büyük olabileceğini de gösterir.

<!--en:f0ab668e-->
### Delta Yöntemi

<!--en:ad317554-->
Çoğu zaman $\hat\theta$ tahmininin kendisiyle değil, onun düzgün bir $g(\hat\theta)$ fonksiyonuyla ilgileniriz: bir doğruluğun log-bahis oranı, iki kaybın oranı veya göreli hata azalması. Hata çubuğumuzu $g$ üzerinden nasıl yayarız? $g$ fonksiyonu $\theta$ noktasında türevlenebilir olduğunda birinci mertebeden Taylor açılımı şunu verir:

<!--en:8daad20d-->
$\theta$ etrafında yerel olarak $g$ fonksiyonu küçük sapmaları yalnızca kendi $|g'(\theta)|$ eğimiyle yeniden ölçekler. Standart sapmaları almak ve $g'$ içindeki bilinmeyen $\theta$ yerine $\hat\theta$ koymak *delta yöntemini* verir :cite:`Wasserman.2013`:

<!--en:1e68caed-->
Bunu somut bir sayı üzerinde deneyelim. $n=1{,}000$ soru üzerinde ölçülen $\hat\theta=0.90$ doğruluğunun standart hatası $\textrm{se}(\hat\theta)=\sqrt{0.9\cdot0.1/1000}\approx0.0095$ değerindedir. Bunun log-bahis oranı $g(\hat\theta)=\log\frac{\hat\theta}{1-\hat\theta}\approx2.20$ olup türevi $g'(\hat\theta)=1/(\hat\theta(1-\hat\theta))\approx11.1$ olduğundan log-bahis oranının standart hatası kabaca $11.1\cdot0.0095\approx0.105$ olur.

<!--en:ecf0dc88-->
Aynı doğrusallaştırma, kovaryans matrisi $\boldsymbol\Sigma$ olan bir $\hat{\boldsymbol\theta}$ tahmin vektörüne doğrudan genişleyerek $\textrm{Var}(g(\hat{\boldsymbol\theta}))\approx\nabla g^\top\boldsymbol\Sigma\,\nabla g$ ifadesini verir. $\boldsymbol\Sigma$ içindeki köşegen dışı kovaryansların önemli olduğuna dikkat edin: aynı test kümesi üzerinde ölçülen iki kaybın oranını alırsanız pay ve payda birlikte dalgalanır.

<!--en:ef525813-->
Her doğrusal yaklaşıklama gibi delta yönteminin de açık sınırları vardır. Birincisi, $g'(\theta)\ne0$ koşulunu gerektirir: $\theta=\frac12$ noktasında hesaplanan $g(\theta)=(\theta-\frac12)^2$ gibi bir durağan noktada doğrusal terim sıfırlanır ve $g(\hat\theta)$ değeri $1/\sqrt n$ yerine daha hızlı olan $1/n$ oranında dalgalanır. İkincisi, $\hat\theta$ tahmini $g$'nin yaklaşık doğrusal olduğu bir bölgenin içinde kalmalıdır; bu koşul %100'e çok yakın bir doğrulukta bozulur (Alıştırma :exref:`ex_mdl-statistics-delta-boundary`). Bir istatistiğin elverişli hiçbir türevi olmadığında ise tamamen farklı bir yaklaşıma ihtiyaç duyarız: yeniden örnekleme.

<!--en:43400867-->
## Bootstrap

<!--en:9fdf1c09-->
Şimdiye kadar hesapladığımız her standart hata analitik bir formülden geldi. Oysa uygulamada önemsediğimiz örneklem medyanı, AUC veya BLEU puanı gibi pek çok büyüklük, varyansları için derli toplu bir formül sunmaksızın tıpkı doğruluk gibi bir test kümesinden diğerine dalgalanır. Bootstrap, örnekleme dağılımını doğrudan veriden benzeterek bu sorunu çözer. Aşağıda yöntemi önce yanıtını bildiğimiz bir durumda doğrulayacak, ardından basit hiçbir formülün bulunmadığı bir probleme uygulayacak ve son olarak başarısız olabileceği öğretici iki durumu inceleyeceğiz.

<!--en:573bedc0-->
### Yerine Koyma İlkesi

<!--en:3956cf74-->
Veriyi üreten gerçek $F$ dağılımını bilseydik *herhangi* bir istatistiğin örnekleme dağılımını bulmak zahmetsiz olurdu: $F$ dağılımından binlerce yeni veri kümesi çekip her birinde istatistiği yeniden hesaplamak yeterdi. Elbette $F$ dağılımını bilmiyoruz. *Bootstrap* :cite:`Efron.1979` cesur bir ikame yapar: bilinmeyen $F$ dağılımını, gözlenen $n$ veri noktasının her birine $1/n$ olasılığı veren *deneysel dağılım* $\hat F_n$ ile değiştirir. $\hat F_n$ dağılımından $n$ büyüklüğünde yeni bir örneklem çekmek, kendi verimizden *yerine koyarak* $n$ nokta örneklemekten ibarettir. Tüm algoritma üç adımdan oluşur:

<!--en:1baebcb1-->
1. Bir *bootstrap yeniden örneklemi* oluşturmak için gözlenen örneklemden yerine koyarak $n$ nokta çekin (bazı özgün noktalar birden çok kez görünürken bazıları hiç görünmez).

<!--en:36ea29fa-->
2. Bu yeniden örneklem üzerinde $\hat\theta^*$ istatistiğini yeniden hesaplayın.

<!--en:62fb47b1-->
3. $\hat\theta^*_1,\ldots,\hat\theta^*_R$ kopyalarını toplamak için işlemi $R$ kez tekrarlayın.

<!--en:3f250d62-->
Bu $R$ kopyanın standart sapması $\textrm{se}(\hat\theta)$ değerini tahmin eder; $\alpha/2$ ve $1-\alpha/2$ kantilleri ise *yüzdelik güven aralığını* oluşturur. :numref:`fig_mdl-bootstrap` bu iş akışını gösterir. Basitliğinin arkasında iki temel varsayım yatar: gözlemler bağımsız ve özdeş dağılımlıdır ve istatistik verideki küçük tedirginlikler altında düzgün biçimde değişir.

<!--en:5f64c7ae-->
![Olağan bootstrap. Gözlenen tek bir örneklemden (sol üst) başlayarak yerine koyma yoluyla aynı büyüklükte çok sayıda yeniden örneklem çeker (sol alt; çentik yükseklikleri her gözlemin kaç kez seçildiğini sayar) ve istatistiği, burada medyanı yeniden hesaplarız. Kopyaların histogramı (sağ), $\hat\theta$ (kesikli çizgi) etrafındaki örnekleme dağılımına yaklaşır: standart sapması standart hatayı tahmin eder, merkezi kantilleri ise bir yüzdelik aralığı oluşturur. Herhangi bir yeniden örneklemin medyanı gözlenen birkaç değerden birine eşit olmak zorunda olduğundan histogram tırtıklı görünür; bu hafif pürüzlülük maksimum istatistiğinde tam bir başarısızlığa dönüşür.](../img/mdl-prob-bootstrap.svg)

<!--en:22c5f655-->
### Bootstrap Standart Hataları

<!--en:872c5b08-->
Zor bir istatistik üzerinde bootstrap yöntemine güvenmeden önce onu zaten bildiğimiz bir formülle karşılaştıralım. Açılıştaki test kümemizde $0.0090$ kuramsal standart hatayla 912 doğru ve 88 yanlış yanıt vardı. Bu 1000 ikili göstergeyi 5000 kez yeniden örnekleyelim ve bootstrap yönteminin aynı sayıyı bulup bulmadığına bakalım.

<!--en:77f544fe-->
İki tahmin yüzde birkaç fark içinde birbiriyle örtüşür. Şimdi pratik bir kapalı biçimli standart hatası olmayan bir istatistiğe geçelim: ortalaması 1 olan ve gerçek medyanı $\log2\approx0.69$ ortalamasının altında kalan sağa çarpık üstel dağılımdan çekilen 200 gözlemin medyanı. Medyanın standart hatası için asimptotik bir formül vardır; $f(m)$ yoğunluğun $m$ medyanındaki değeri olmak üzere bu formül $1/(2f(m)\sqrt n)$ şeklindedir (Alıştırma :exref:`ex_mdl-statistics-median-se`), ancak gerçek hayatta $f(m)$ değerini bilmeyiz. Yapay deneyimizde ise $f(m)=e^{-\log2}=\frac12$ değerini *biliyoruz*; bu da bootstrap yöntemini değerlendirebileceğimiz $1/\sqrt{200}\approx0.071$ kuramsal ölçütünü verir.

<!--en:9d070250-->
Yoğunluk kendisine hiç verilmediği halde bootstrap tipik olarak $0.07$ yakınına iner. Farklı veri kümeleri boyunca örneklem medyanı $\log2$ etrafında (genellikle $0.15$ içinde) dalgalanır ve bootstrap standart hatasının kendisi de kabaca $0.05$ ile $0.11$ arasında değişir. Neden bu kadar çok değişkenlik vardır? Çünkü herhangi bir yeniden örneklemin medyanı, örneklemin ortasına yakın oturan birkaç özgün veri noktasından birine eşit olmak zorundadır; bu da bootstrap dağılımını pürüzlü ve bu noktalar arasındaki rastgele boşluklara duyarlı hale getirir. Sonuç olarak yüzdelik aralığı biraz kabadır ve ara sıra $\log2$ değerini ucu ucuna kapsar. Yine de altta yatan yoğunluk medyanda kesin pozitif olduğundan medyan, bootstrap yönteminin geçerli kalmasına yetecek kadar düzgündür.

<!--en:76da25c7-->
### Bootstrap Yönteminin Başarısızlıkları

<!--en:f592ff93-->
Bootstrap yönteminin ne zaman bozulduğunu bilmek de aynı derecede önemlidir. İki temel varsayımı olan düzgünlük ve bağımsızlık uygulamada bozulabilir.

<!--en:7cd7f950-->
Birincisi, bir istatistik uç veri noktalarına aşırı keskin biçimde bağlı olduğunda bootstrap başarısız olur. Klasik karşı örnek örneklem maksimumudur. $x_1,\ldots,x_n$ gözlemleri $[0,\theta]$ üzerinde bağımsız ve özdeş olarak tekdüze dağılımlı, tahmin edici ise $\hat\theta=\max_i x_i$ olsun. $n$ çekilişin tümü tek en büyük gözlemi şans eseri ıskalamadığı sürece her bootstrap yeniden örneklemi birebir aynı $\hat\theta$ maksimumuna ulaşır; bu da şunu verir:

<!--en:8a81c505-->
Dolayısıyla $\hat\theta$ tahmin edicisinin gerçek örnekleme dağılımı sürekli olduğu halde bootstrap dağılımı olasılık kütlesinin %63'ünü tek bir noktaya yığar. Daha da kötüsü, hiçbir yeniden örneklem kesin olarak $\theta$ değerinin altında kalan $\hat\theta$ değerini aşamaz; bu nedenle yüzdelik aralığının $\theta$ parametresini içerme şansı sıfırdır.

<!--en:c0815b8f-->
İkincisi, bağımsız olmayan birimleri yeniden örneklediğinizde bootstrap başarısız olur; bu, modern NLP ve görü kıyaslamalarında sık düşülen bir tuzaktır. Her birinde $m$ soru bulunan $G$ parçadan oluşan bir okuduğunu anlama kıyaslamasını ele alın. Model bir parçayı yanlış anlarsa o parçanın birkaç sorusunu birden kaçırma eğilimindedir. Aynı parçaya ait iki sorunun doğruluk göstergelerinin $\rho$ korelasyonuna sahip olduğunu, farklı parçaların ise bağımsız olduğunu varsayalım. Bu durumda genel doğruluğun varyansı şöyledir:

<!--en:f54447ef-->
Bu varyans, $Gm$ bağımsız soruya kıyasla $1+(m-1)\rho$ çarpanı kadar şişmiştir. Tekil soruları yeniden örnekleyen naif bir bootstrap bu parça içi korelasyonu göz ardı eder ve standart hatayı $\sqrt{1+(m-1)\rho}$ çarpanı kadar düşük tahmin eder. $m=20$ ve $\rho=0.1$ gibi ılımlı bir korelasyonda bile bu durum hata çubuğunu $\sqrt{2.9}\approx1.7$ kat küçük gösterir :cite:`Miller.2024`. Çözüm basittir: tekil sorular yerine parçaların tamamını yeniden örnekleyin (Alıştırma :exref:`ex_mdl-statistics-clustered`).

<!--en:dbb196a0-->
Bu bölümü açık bıraktığımız iki önemli soruyla tamamlıyoruz. Birincisi, verilmiş bir tahmin ediciyi nasıl değerlendireceğimizi ve üzerine nasıl hata çubukları koyacağımızı inceledik, ancak henüz baştan iyi bir tahmin edicinin nasıl *kurulacağını* veya herhangi bir tahmin edicinin bir parametreyi ne kadar sıkı yakalayabileceğini sormadık; :numref:`sec_mdl-maximum_likelihood` her iki soruyu da olabilirlik fonksiyonu ve eğriliği aracılığıyla yanıtlar. İkincisi, bu bölümdeki her garanti veriyi görmeden *önce* sabitlenmiş tek bir tahmin edici veya hipotez testi varsaydı. Doğrulama kümesinde en yüksek puanı aldığı için seçilen bir model bu varsayımı sağlamaz: birçok aday arasından kazananı seçmek kılık değiştirmiş çoklu testtir. :numref:`sec_mdl-generalization-bounds` içinde garantilerimizin tüm bir model ailesi üzerinde eşzamanlı geçerli olması için ne kadar büyük bir örnekleme ihtiyaç duyduğumuzu soracağız.

<!--en:30ac03ff-->
## Özet

<!--en:e854554b-->
Rastgele veriden hesaplanan her sayı kendisi de bir rastgele değişkendir ve varsayımsal alternatif veri kümeleri üzerindeki örnekleme dağılımı ona ne ölçüde güvenebileceğimizi belirler. Ortalama karesel hata, yanlılığın karesi artı varyans olarak ayrıştığından büzülmüş ortalama gibi yanlı bir tahmin edici, yansız örneklem ortalamasını geride bırakabilir. Bir integrali beklenti olarak görmek örneklem ortalamasını, deterministik ızgaraların aksine $\sigma/\sqrt n$ hata oranı boyuta göre hiç bozulmayan Monte Carlo tahminine dönüştürür. Bir hipotez testi, gözlenen bir farkın şans eseri ortaya çıkması nadirse sıfır hipotezini reddeder; $p$-değeri sıfır hipotezi altında tekdüze dağıldığından $p\le\alpha$ iken reddetmek yanlış pozitif oranını $\alpha$ düzeyinde kontrol eder; buna karşılık istatistiksel güç standartlaştırılmış etki çarpı $\sqrt n$ ile büyür ve rakip modeller aynı sorular üzerinde eşleştirildiğinde çarpıcı biçimde artar. Bir güven aralığı, bir hipotez testinin reddedemediği parametre değerleri kümesinden ibarettir. Son olarak analitik hiçbir standart hata bulunmadığında bootstrap, veriyi yeniden örnekleyerek örnekleme dağılımının benzetimini yapar; bağımsız gözlemlerin düzgün istatistiklerinde iyi çalışırken maksimum gibi uç değerlerde ve kümelenmiş test kümelerinde bozulur.

<!--en:2294243a-->
## Alıştırmalar

<!--en:bdbee143-->
1. [code] **Örneklem ortalamasını büzme.** Metinde bağımsız ve özdeş dağılımlı $\mathcal N(\theta,\sigma^2)$ gözlemleri $x_1,\ldots,x_n$ için büzülmüş ortalama $c\,\bar x$ tahmin edicisinin en küçük ortalama karesel hataya $c^\star=\theta^2/(\theta^2+\sigma^2/n)$ noktasında ulaştığı bulundu.
    1. Metindeki örneklem ortalaması, büzülmüş ortalama ve medyan benzetimini $\theta=1$, $\sigma=4$ ve $n=30$ değerlerinde $c\in[0,1]$ çarpanlarından oluşan bir ızgaraya genişletin. `d2l.plot` ile yanlılığın karesini, varyansı ve ortalama karesel hatayı $c$'ye karşı çizin ve deneysel minimum noktasını $c^\star$ ile karşılaştırın.
    1. $a+c(\bar x-a)$ tahmin edicisiyle $0$ yerine bir $a$ noktasına doğru büzün. Bunun ortalama karesel hatasını ve en uygun çarpanını hesaplayın. Hangi $a$ değerini seçerdiniz ve bu yanıt metindeki $0$ seçimi hakkında ne söyler?
    1. $c^\star$ ifadesi $\theta$ içerdiği için bir tahmin edici değildir. $\theta$ yerine $\bar x$, $\sigma^2$ yerine de $s^2$ koyarak $\hat c=\bar x^2/(\bar x^2+s^2/n)$ elde edin ve $\theta\in\{0,1,3,10\}$ değerlerinde $\hat c\,\bar x$ tahmin edicisinin ortalama karesel hatasını benzetimle ölçün. Nerede $\bar x$ ortalamasını geçer, nerede gerisinde kalır? Alıştırma :exref:`ex_mdl-statistics-stein`, üç veya daha fazla boyutta benzer bir yerine koymanın her $\theta$ için kazandığını gösterir.

   *(c) için ipucu:* $\theta=0$ noktasında yerine konan çarpanın kendisi gürültülüdür; dağılımına bakın.
   :exlabel:`ex_mdl-statistics-shrinking-mean`

<!--en:ecfe9faf-->
1. [code] **Çoklu karşılaştırmalar.** Bir hiperparametre taraması pek çok yapılandırmayı tek bir temel modelle karşılaştırır; dolayısıyla aynı anda birçok test çalıştırır.
    1. Hiçbiri temel modelden daha iyi olmayan yirmi modelin her biri $\alpha=0.05$ düzeyinde bağımsız bir testle temel modelle karşılaştırılıyor. En az bir karşılaştırmanın anlamlı çıkma olasılığını ve aynı olasılığı $\alpha/20$ Bonferroni eşiğinde hesaplayın. Testler bağımlı olduğunda bile Bonferroni düzeltmesinin en az bir yanlış pozitif olasılığını $\alpha$ veya altında tuttuğunu gösterin.
    1. Benjamini-Hochberg yöntemi :cite:`Benjamini.Hochberg.1995`, $m$ adet $p$-değerini $p_{(1)}\le\cdots\le p_{(m)}$ biçiminde sıralar, $p_{(k)}\le k\alpha/m$ koşulunu sağlayan en büyük $k$'yi bulur ve en küçük $p$-değerine sahip $k$ hipotezi reddeder. İçlerinden $m_0=180$ tanesinin hiçbir etkisinin olmadığı $m=200$ yapılandırmalık bir taramanın benzetimini yapın. Etkisiz olanlar için $z$-istatistiklerini $\mathcal N(0,1)$ dağılımından, diğer $20$ tanesi için $\mathcal N(3,1)$ dağılımından çekin ve iki yönlü $p$-değerlerini `2 * norm.sf(np.abs(z))` ile hesaplayın. $1{,}000$ tekrar üzerinden düzeltilmemiş $0.05$ eşiği, Bonferroni ve Benjamini-Hochberg için ortalama doğru ve yanlış keşif sayılarını ve ortalama yanlış keşif oranını (retlerin yanlış olan kesri veya hiç ret yoksa $0$) raporlayın. Bağımsız testler için Benjamini-Hochberg beklenen yanlış keşif oranının en fazla $\alpha m_0/m$ olmasını garanti eder. Benzetim bu sonuçla uyuşuyor mu?
   :exlabel:`ex_mdl-statistics-multiple-comparisons`

<!--en:152aca4a-->
1. [code] **Küçük $n$ değerlerinde kapsama.** :eqref:`eq_mdl-gauss_confidence` aralığı $t$-kantili yerine $1.96$ Gauss kantilini kullanır ve örneklem ortalamalarının yaklaşık Gauss dağıldığını varsayar.
    1. Metindeki kapsama benzetimini (standart normal veri kümelerinden 1000 aralık) $n\in\{2,5,10,30,100\}$ ve $100{,}000$ deneme ile çalıştırın ve aralığın kapsamasını kaydedin. Ardından $1.96$ yerine $n-1$ serbestlik dereceli $t$-dağılımının bu $n$ değerleri için sırasıyla $12.71$, $2.776$, $2.262$, $2.045$ ve $1.984$ olan $97.5\%$ kantilini koyun ve kapsamayı yeniden kaydedin.
    1. $n=2$ alın ve aralığın $50\%$ kapsamaya sahip olması için $1.96$ yerine bir serbestlik dereceli $t$-dağılımının $75\%$ kantili olan $1.0$ değerini koyun. Medyan genişlikten daha kısa ve daha uzun aralıklar için kapsamayı ayrı ayrı hesaplayın. Aradaki fark :eqref:`eq_mdl-confidence` ile çelişir mi? Kısa bir aralığı kesin bir tahminin işareti olarak okur muydunuz?
    1. $2.262$ $t$-kantilini koruyarak $n=10$ değerinde ortalaması $1$ olan üstel dağılımdan veri çekin. Kapsamayı ölçün ve tamamen gerçek ortalamanın altında kalan aralıklarla tamamen üzerinde kalan aralıkları ayrı ayrı sayın. Bu bakışımsızlığı dağılımın biçiminden yola çıkarak açıklayın.
   :exlabel:`ex_mdl-statistics-coverage-small-n`

<!--en:9c3b232b-->
1. [code] **Sınır yakınında delta yöntemi.** :eqref:`eq_mdl-delta-method` uyarınca $n=1{,}000$ test örneği üzerinde ölçülen $\hat\theta=0.90$ doğruluğunun $\log\frac{\hat\theta}{1-\hat\theta}$ log-bahis oranı yaklaşık $0.105$ standart hataya sahiptir.
    1. Doğru tahmin sayısını $n=1{,}000$ ve $\theta=0.9$ parametreli binom dağılımından çekerek $100{,}000$ test kümesinin benzetimini yapın. Log-bahis oranının standart sapmasını delta yönteminin verdiği değerle karşılaştırın.
    1. Aynı işlemi $\theta=0.999$ ile tekrarlayın. $\hat\theta=1$ çıkan test kümelerinin oranını tahmin edin, kesin değeriyle karşılaştırın ve böyle bir test kümesinin log-bahis oranını belirtin.
    1. Birinci mertebeden açılımın arkasındaki hangi varsayım $\theta=0.999$ değerinde bozulur? Her iki $\theta$ değeri için beklenen yanlış yanıt sayısı olan $n(1-\theta)$ değerini hesaplayın ve delta yöntemi ile Wald aralığına güvenilip güvenilemeyeceğine tek başına $n$ yerine neden bu sayının karar verdiğini açıklayın.
    1. Bir kıyaslamada 30 soru vardır ve bir model bunların 29'unu doğru yanıtlar. $\hat\theta\pm1.96\sqrt{\hat\theta(1-\hat\theta)/30}$ Wald aralığını hesaplayın ve nerede bittiğine dikkat edin. Ardından bir testi tersine çevirin: $[0.5,1]$ üzerindeki ince bir ızgaradaki her $\theta_0$ için $K\sim\mathrm{Binomial}(30,\theta_0)$ olmak üzere $H_0\!:\theta=\theta_0$ hipotezinin kesin iki yönlü $p$-değerini, yani $\min\{1,\,2\min\{P_{\theta_0}(K\le29),\,P_{\theta_0}(K\ge29)\}\}$ ifadesini hesaplayın ve $\alpha=0.05$ düzeyinde koruduğu $\theta_0$ değerlerini toplayın. İki aralığı ve $100{,}000$ benzetim kıyaslaması üzerinden $\theta=0.95$ noktasındaki kapsamalarını karşılaştırın.
   :exlabel:`ex_mdl-statistics-delta-boundary`

<!--en:9447cb74-->
1. [code] **Eşleştirilmiş karşılaştırmalar.** ● Aynı test örnekleri veya aynı tohumlar üzerinde değerlendirilen iki model gürültülerinin bir kısmını paylaşır ve eşleştirilmiş bir test bunu ortadan kaldırır.
    1. Metinde iki model 41 soruda 25'e 16 ayrışır. $H_0$ altında yalnızca B'nin doğru bildiği soru sayısı $\mathrm{Binomial}(41,\tfrac12)$ dağılımına uyar. Kesin iki yönlü $p$-değerini hesaplayın ve :numref:`subsec_mdl-paired-comparisons` içindeki işaret çevirme hücresinin Monte Carlo değeriyle karşılaştırın. Ardından net farkı 9'da sabitleyip uyuşmazlık sayısını değiştirin: 9'a 0, 17'ye 8, 25'e 16 ve 55'e 46 için $p$ değerini hesaplayın. Kararı belirleyen fark mıdır yoksa uyuşmazlık sayısı mı?
    1. Tohum bazlı doğrulukları her iki modelin paylaştığı bir tohum etkisiyle modelleyin: $s$ tohumu için doğruluklar, $u_s\sim\mathcal N(0,0.01^2)$ ve $e_{A,s},e_{B,s}\sim\mathcal N(0,0.003^2)$ birbirinden bağımsız olmak üzere $0.850+u_s+e_{A,s}$ ve $0.858+u_s+e_{B,s}$ olsun. Tohum bazlı farklar üzerindeki işaret çevirme testini kesin test olarak gerçekleştirin: $k$ tohumla rastgele örüntüler çekmek yerine tüm $2^k$ işaret örüntüsünü numaralandırın. $10$ tohumlu $1{,}000$ deney üzerinden bu testin gücünü eşleştirilmemiş `perm_p` permütasyon testinin gücüyle karşılaştırın.
    1. İşlemi $5$ tohumla tekrarlayın. Kesin işaret çevirme testinin döndürebileceği en küçük iki yönlü $p$-değeri nedir ve bu durum $\alpha=0.05$ düzeyinde ne anlama gelir? Tıpkı `perm_p` fonksiyonunun rastgele karıştırmalar çekmesi gibi $999$ rastgele işaret örüntüsü çeken bir Monte Carlo sürümü bu deneylerin yüzde birkaçında ret kararı verir. Neden?
   :exlabel:`ex_mdl-statistics-paired-comparisons`

<!--en:96b6c1d2-->
1. **Medyanın standart hatası.** ● $x_1,\ldots,x_n$ gözlemleri birikimli dağılım fonksiyonu $F$, medyanı $m$ ve medyandaki yoğunluğu $f(m)>0$ olan bağımsız ve özdeş dağılımlı değişkenler olsun. Örneklem medyanı $\hat m$, tam olarak gözlemlerin en az yarısı en fazla $m+t$ olduğunda en fazla $m+t$ değerini alır.
    1. Deneysel birikimli dağılım fonksiyonu $\hat F_n(m+t)$ ifadesinin ortalaması $F(m+t)$, varyansı ise $F(m+t)\bigl(1-F(m+t)\bigr)/n$ değerindedir. Merkezi limit teoremini kullanarak küçük $t$ için $P(\hat m\le m+t)\approx\Phi\bigl(2\sqrt n\,f(m)\,t\bigr)$ olduğunu gösterin ve buradan $\textrm{se}(\hat m)\approx 1/\bigl(2f(m)\sqrt n\bigr)$ sonucuna varın. $1/f(m)$ çarpanını :eqref:`eq_mdl-delta-method` içindeki $g'$ eğimiyle ilişkilendirin.
    1. Bu yaklaşıklamayı $n=200$ değerinde ortalaması $1$ olan üstel dağılım için hesaplayın ve metindeki medyan bootstrap kodunu çalıştırdığınızda yazdırılan bootstrap standart hatasıyla karşılaştırın. Hücreyi birkaç kez yeniden çalıştırın: yazdırılan değer yaklaşık $0.05$ ile $0.11$ arasında değişir. Bir ortalamanın standart hatasına ilişkin bootstrap tahmini veri kümesinden veri kümesine bu kadar değişmezken medyanın standart hatasına ilişkin bootstrap tahmini neden bu kadar çok değişir?
    1. Büyük $n$ için Gauss verisinde ve Laplace verisinde $\textrm{Var}(\hat m)/\textrm{Var}(\bar x)$ oranını hesaplayın. Ağır kuyruklu veriler için hangi konum tahmin edicisini seçerdiniz?

   *(b) için ipucu:* bir yeniden örneklemin medyanı $\hat m$ yakınındaki gözlenen birkaç değerden biridir ve bu değerlerin aralıkları rastgeledir.
   :exlabel:`ex_mdl-statistics-median-se`

<!--en:519fcf6b-->
1. [code] **Monte Carlo karşısında ızgaralar.** ● :numref:`subsec_mdl-monte-carlo` üsleri karşılaştırır: $d$ boyutta $N$ fonksiyon hesaplamasıyla ikinci mertebeden bir ızgaranın hatası $N^{-2/d}$ mertebesindeyken Monte Carlo hatası $N^{-1/2}$ mertebesindedir. Bu karşılaştırmayı $[0,1]^d$ üzerinde integrali Fubini çarpım kuralıyla (:numref:`sec_mdl-integral_calculus`) $\bigl(\tfrac{\sqrt\pi}{2}\operatorname{erf}(1)\bigr)^d$ olan $f(\mathbf x)=\exp(-\|\mathbf x\|^2)$ fonksiyonunda sınayın.
    1. $m^d$ küpten oluşan tam ızgara üzerinde orta nokta kuralını ve $N=m^d$ tekdüze örnek üzerinde :eqref:`eq_mdl-monte-carlo` Monte Carlo ortalamasını gerçekleştirin. $d\in\{1,2,4,5,6\}$ ve yaklaşık $10^6$ değerine kadar $N$ için, Monte Carlo'da $20$ tekrar üzerinden karekök ortalama karesel hatayı kullanarak göreli hatayı log-log eksenlerde $N$'ye karşı çizin. Eğimler öngörülen üslerle eşleşiyor mu?
    1. $d=4$ boyutunda üsler eşitlenir. Orada hangi yöntem daha doğrudur? Her bir oranın önündeki sabiti ne belirler ve her bir sabit $d$ ile nasıl değişir?
    1. Her iki hata da öngörülebilir. $f$ fonksiyonunun orta nokta toplamı tek boyutlu orta nokta toplamlarının çarpımıdır. Monte Carlo'nun karekök ortalama karesel hatası, $[0,1]^d$ üzerinde tekdüze dağılımlı $\mathbf U$ için :eqref:`eq_mdl-mc-variance` uyarınca $\mathrm{sd}\bigl(f(\mathbf U)\bigr)/\sqrt N$ değerindedir ve çarpım kuralı $\mathbb{E}\bigl[f(\mathbf U)^2\bigr]$ beklentisini tek boyutlu integrallere çarpanlarına ayırır. $N\approx 10^5$ değerinde $d\in\{4,5,6\}$ için öngörülen her iki göreli hatayı da hesaplayın ve ölçümlerinizle karşılaştırın. İki yöntem hangi $d$ boyutunda başa baş gelir? O $d$ boyutunda $20$ tekrar karşılaştırmayı ne kadar güvenilir biçimde karara bağlar?
   :exlabel:`ex_mdl-integral-calculus-grids-monte-carlo`

<!--en:ab324b88-->
1. [code] **Kümelenmiş test kümeleri.** ● Değerlendirme kümeleri çoğunlukla tek bir parçayla ilgili birkaç soru gibi ilişkili öğe kümelerinden oluşur ve bağımsız ve özdeş dağılımlı bootstrap bu durumda standart hatayı olduğundan küçük gösterir :cite:`Miller.2024`. Bir test kümesinde her biri $m$ öğeli $G$ küme vardır; beklenen doğruluğu $\theta$ değerindedir, aynı kümedeki iki öğenin doğruluk göstergeleri $\rho$ korelasyonuna sahiptir ve farklı kümelerdeki öğeler bağımsızdır.
    1. Ortak varyansı $v$ ve ikili korelasyonu $\rho$ olan $m$ değişkenin ortalamasının $v\bigl(1+(m-1)\rho\bigr)/m$ varyansına sahip olduğunu gösterin ve buradan test kümesi üzerindeki $\hat\theta$ doğruluğunun varyansının şu şekilde olduğu sonucuna varın:
       $$\textrm{Var}(\hat\theta)=\frac{\theta(1-\theta)}{Gm}\bigl(1+(m-1)\rho\bigr).$$
    1. Her küme için $\theta_g\sim\mathrm{Beta}(6.3,2.7)$ küme doğruluğu ve $\theta_g$ verildiğinde koşullu bağımsız öğeler çekerek $G=100$ ve $m=20$ için benzetim yapın. Bu seçimler $\theta=0.7$ ve $\rho=1/(6.3+2.7+1)=0.1$ değerlerini verir. $300$ test kümesi üzerinden $\hat\theta$ standart sapmasını, her biri için $R=1{,}000$ yeniden örneklem kullanarak metindeki doğruluk bootstrap kodunda olduğu gibi tekil öğeleri yeniden örnekleyen ortalama bağımsız ve özdeş dağılımlı bootstrap standart hatasıyla ve kümelerin tamamını yeniden örnekleyen ortalama küme bootstrap standart hatasıyla karşılaştırın. Bağımsız özdeş dağılımlı bootstrap standart hatayı hangi çarpanla küçük gösterir? Bu çarpanı (a) şıkkının öngörüsüyle karşılaştırın.
   :exlabel:`ex_mdl-statistics-clustered`

<!--en:abd24a90-->
1. [code] **Stein paradoksu.** ●● $\mathbf x\sim\mathcal
   N(\boldsymbol\theta,\mathbf I_d)$ gözlemlensin ve bir tahmin edici, karelerin norm kareleriyle değiştirildiği ortalama karesel hata olan $\mathbb{E}\|\hat{\boldsymbol\theta}-\boldsymbol\theta\|^2$ riskiyle ölçülsün. $\mathbf x$ tahmin edicisi her $\boldsymbol\theta$ için $d$ riskine sahiptir. :citet:`James.Stein.1961`, $d\ge3$ için
   $$\hat{\boldsymbol\theta}_{\textrm{JS}}=\left(1-\frac{d-2}{\|\mathbf x\|^2}\right)\mathbf x$$
   tahmin edicisinin her $\boldsymbol\theta$ değerinde daha küçük riske sahip olduğunu gösterdi.
    1. Stein lemmasını :cite:`Stein.1981` kanıtlayın: $z\sim\mathcal N(\theta,1)$ ise ve $h$ türevlenebilir olup $\mathbb{E}|h'(z)|<\infty$ koşulunu sağlıyorsa $\mathbb{E}[(z-\theta)h(z)]=\mathbb{E}[h'(z)]$ olur. Kısmi integrasyon uygulayın.
    1. $\mathbf g$ zayıf türevlenebilir (burada: orijin dışında türevlenebilir ve $\mathbb{E}\|\mathbf g(\mathbf x)\|^2<\infty$) olmak üzere $\mathbf x+\mathbf g(\mathbf x)$ tahmin edicisinin riskinin şu olduğunu gösterin:
       $$d+\mathbb{E}\|\mathbf g(\mathbf x)\|^2+2\sum_{i=1}^d\mathbb{E}\left[\frac{\partial g_i}{\partial x_i}(\mathbf x)\right].$$
       Bu özdeşliği kullanarak $\hat{\boldsymbol\theta}_{\textrm{JS}}$ tahmin edicisinin $d-(d-2)^2\,\mathbb{E}\bigl[1/\|\mathbf x\|^2\bigr]$ riskine sahip olduğunu gösterin. Argüman nerede $d\ge3$ koşuluna ihtiyaç duyar?
    1. $d=10$ ve $\|\boldsymbol\theta\|\in\{0,1,2,5,10,20\}$ için $\mathbf x$, $\hat{\boldsymbol\theta}_{\textrm{JS}}$ ve pozitif kısım tahmin edicisi $\max\bigl(0,1-(d-2)/\|\mathbf x\|^2\bigr)\mathbf x$ risklerinin benzetimini yapın ve bunları $\|\boldsymbol\theta\|$ normuna karşı çizin.
    1. $d$ boyutta $c\,\mathbf x$ için metindeki $c^\star$ çarpanının karşılığı olan en uygun $c^\star$ çarpanını yazın. $\hat{\boldsymbol\theta}_{\textrm{JS}}$ içinde bilinmeyen büyüklüğün yerini verinin hangi fonksiyonu alır ve bu ikame $d$ büyüdükçe neden doğru hale gelir? :exref:`ex_mdl-statistics-shrinking-mean`c numaralı alıştırmayla karşılaştırın.
   :exlabel:`ex_mdl-statistics-stein`

<!--en:6818aac5-->
1. [extended] **Çalışmakta olan bir teste göz atma.** ●● Bir A/B testi veya eğitim sırasındaki bir değerlendirme çoğunlukla veri geldikçe izlenir ve sonuç anlamlı görünür görünmez durdurulur :cite:`Johari.Koomen.Pekelis.ea.2017`. $x_1,x_2,\ldots$ gözlemleri bağımsız ve özdeş dağılımlı $\mathcal N(\mu,1)$, $H_0\!:\mu=0$ ve $S_n=\sum_{i\le n}x_i$ olsun. $n$ anındaki $z$-testi $|S_n|/\sqrt n\ge1.96$ olduğunda reddeder.
    1. $H_0$ altında $N=10{,}000$ uzunluğunda $4{,}000$ çalıştırmanın benzetimini yapın. $K\in\{1,2,5,10,100,1000,10000\}$ için eşit aralıklı $K$ bakıştan en az birinin ret kararı verme olasılığını tahmin edin. Tekrarlanan logaritma yasası, izleme süresiz devam ettikçe bu olasılığın bire yakınsadığını ima eder. Tablonuzda ne kadar hızlı büyüyor?
    1. $\mu$ üzerine $\mathcal N(0,\tau^2)$ önsel dağılımını koyun ve karışım olabilirlik oranını şöyle tanımlayın:
       $$\Lambda_n=\int\prod_{i=1}^n\frac{p(x_i\mid\mu)}{p(x_i\mid0)}\,\mathcal N(\mu;0,\tau^2)\,d\mu.$$
       $\Lambda_n=(1+n\tau^2)^{-1/2}\exp\bigl(\tau^2S_n^2/(2(1+n\tau^2))\bigr)$ olduğunu ve $H_0$ altında bunun bir martingal oluşturduğunu, yani $\mathbb{E}[\Lambda_{n+1}\mid x_1,\ldots,x_n]=\Lambda_n$ eşitliğini sağladığını gösterin.
    1. Burada ispatlamadan kabul ettiğimiz Ville eşitsizliği, $\Lambda_0=1$ koşulunu sağlayan negatif olmayan bir martingalin $P(\sup_n\Lambda_n\ge1/\alpha)\le\alpha$ eşitsizliğini sağladığını söyler. Veriye ne kadar sık bakılırsa bakılsın $\Lambda_n\ge1/\alpha$ koşulunu sağlayan ilk $n$'de reddetmenin en fazla $\alpha$ birinci tür hatasına sahip olduğu sonucuna varın. $|S_n|$ için ret sınırını türetin ve $n$'ye göre büyümesini sabit $1.96\sqrt n$ sınırının büyümesiyle karşılaştırın.
    1. $\tau^2\in\{0.01,0.1,1\}$ için ardışık testin birinci tür hatasını benzetimle kontrol edin. Ardından $\mu=0.2$ alın ve referans olarak $0.8$ güç için $n$ örneklem büyüklüğü :eqref:`eq_mdl-power-sample-size` ile belirlenen sabit örneklemli $z$-testini seçin. Üç $\tau^2$ değerinin her biri için ardışık testin söz konusu $n$ adımına kadarki gücünü, medyan durma zamanını ve $N$ adımına kadarki gücünü raporlayın. $\tau^2$ seçimi bu sayıları nasıl etkiler? Her bakışta geçerli olan bir test neden feragat eder ve ne kazanır?
   :exlabel:`ex_mdl-statistics-peeking`

<!--en:512137e9-->
[Tartışmalar](https://d2l.discourse.group/t/419)

<!--en:b6902b17-->
[Tartışmalar](https://d2l.discourse.group/t/1102)

<!--en:faa63821-->
[Tartışmalar](https://d2l.discourse.group/t/1103)

<!--en:faa63821-2-->
[Tartışmalar](https://d2l.discourse.group/t/1103)

<!--en:3c3e83e3-->
Nokta Tahmini, Hipotez Testi, Güven Aralıkları ve Bootstrap<br>**örnekleme dağılımları · yanlılık-varyans üçgeni · Monte Carlo · permütasyon ve $z$-testleri · istatistiksel güç · güven aralıkları · bootstrap**

<!--en:4e407765-->
::: {.slide title="921/1000 Gerçekten 912/1000 Değerinden Daha mı İyi?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:03707427-->
- **1000 soruluk test kümesi:** A sınıflandırıcısı $912/1000$ ($91.2\%$) ve B sınıflandırıcısı $921/1000$ ($92.1\%$) puan alır; tek modelin standart hatası $\mathrm{se} \approx 0.90\%$ düzeyindedir.

<!--en:bf7bada8-->
- **Eşleştirilmemiş ve eşleştirilmiş karşılaştırma:** İki bağımsız test kümesi gibi ele alındığında $+0.9\%$ farkı $\mathrm{se} = 1.24\%$ gürültüsünün içinde kaybolur; *aynı* sorular üzerinde eşleştirme yapmak ortak soru zorluğunu götürür ve soruların $4\%$ kadarında ayrışan $90\%$ ile $91\%$ doğruluklu bir çift için gereken etiket sayısını yaklaşık $9\times$ azaltır.

<!--en:0c5840a3-->
::: {.slide title="Tahmin Ediciler ve Örnekleme Dağılımları"}

<!--en:a14ea64e-->
[Varsayımsal Veri Kümeleri Boyunca Dalgalanmalar]{.kicker}

<!--en:2d463b78-->
Bir $\hat{\theta}_n = T(x_1, \dots, x_n)$ **tahmin edicisi**, $n$ büyüklüğündeki rastgele bir örneklemi bir parametre tahminine eşleyen herhangi bir kuraldır. Tüm veri kümesinin yinelenen çekilişleri boyunca sergilediği dağılım onun **örnekleme dağılımıdır**:

<!--en:8ae3f390-->
- **Örneklem oranı olarak test doğruluğu:** $x_i \in \{0, 1\}$, $i$. sorunun doğru yanıtlanıp yanıtlanmadığını göstersin ($x_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bernoulli}(\theta)$). $\hat{\theta}_n = \frac{1}{n}\sum_{i=1}^n x_i$ örneklem doğruluğunun tam momentleri şöyledir:
  $$\mathbb{E}[\hat{\theta}_n] = \theta, \qquad \mathrm{Var}(\hat{\theta}_n) = \frac{\theta(1 - \theta)}{n}, \qquad \mathrm{se}(\hat{\theta}_n) = \sqrt{\frac{\theta(1 - \theta)}{n}}$$

<!--en:97971079-->
- $\theta = 0.912$ gerçek doğruluğunda $n = 1{,}000$ büyüklüğünde $10{,}000$ bağımsız test kümesini benzetimle üretme:

<!--en:ade687ea-->
**Frekansçı istatistiğin temel zihinsel modeli:** Gerçekte yalnızca *tek* bir test kümesi gözlemleriz, ancak kuralımızın güvenilirliğini çekmediğimiz $10{,}000$ varsayımsal test kümesi boyunca nasıl saçıldığını çözümleyerek değerlendiririz.

<!--en:53c9e663-->
::: {.slide title="Yanlılık ve Standart Hata: Sapma ve Saçılma"}

<!--en:2e47a789-->
[Tahmin Hatasının İki Farklı Biçimi]{.kicker}

<!--en:85e72173-->
- **Yanlılık (merkezin $\theta$ değerinden sistematik sapması):**
  $$\mathrm{Bias}(\hat{\theta}_n) = \mathbb{E}[\hat{\theta}_n] - \theta \quad (\text{unbiased if } \mathrm{Bias} = 0\ \forall\theta)$$

<!--en:62407025-->
- **Varyans ve standart hata ($\mathbb{E}[\hat{\theta}_n]$ etrafındaki genişlik):**
  $$\mathrm{Var}(\hat{\theta}_n) = \mathbb{E}\Bigl[\bigl(\hat{\theta}_n - \mathbb{E}[\hat{\theta}_n]\bigr)^2\Bigr], \quad \mathrm{se}(\hat{\theta}_n) = \sqrt{\mathrm{Var}(\hat{\theta}_n)}$$

<!--en:871aa989-->
- **Kıyaslama ($\mathcal{N}(1, 16)$ dağılımından $n = 30$ çekiliş):**
  * Örneklem ortalaması $\bar{x}$: $\mathrm{Bias} = 0$, $\mathrm{se} = 4/\sqrt{30} \approx 0.73$.
  * Büzülmüş ortalama $0.65\,\bar{x}$: $\mathrm{Bias} = -0.35$, $\mathrm{se} = 0.65(0.73) \approx 0.47$.

<!--en:a8cde197-->
::: {.slide title="Paydada n Kullanmak Varyansı Neden Düşük Tahmin Eder?"}

<!--en:18a0dfca-->
[Bessel n − 1 Düzeltmesi ve Serbestlik Derecesi]{.kicker}

<!--en:991fcaac-->
- **$\bar{x}$ artıkları neden küçültür:** $\bar{x}$ örneklem ortalaması eldeki örneklem için $\sum_i (x_i - c)^2$ toplamını en aza indirerek $\sum_i (x_i - \bar{x})^2$ toplamını $\sum_i (x_i - \mu)^2$ değerinden tam olarak $n(\bar{x} - \mu)^2$ kadar küçük yapar.

<!--en:60bef330-->
- **Bessel düzeltmesi (`ddof=1`):** $n - 1$ serbestlik derecesine bölmek $s^2 = \frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})^2$ tahmin edicisini yansız kılar ($\mathbb{E}[s^2] = \sigma^2$).

<!--en:3c20f7f4-->
::: {.slide title="Pisagor Teoremi Olarak Yanlılık-Varyans Ayrışımı"}

<!--en:216f68fa-->
[Dik Hata Ayrışımı]{.kicker}

<!--en:886b3925-->
- **Ortalama karesel hata (MSE)** gerçek $\theta$ değerine olan toplam karesel uzaklığı ölçer:
  $$\mathrm{MSE}(\hat{\theta}_n) = \mathbb{E}\bigl[(\hat{\theta}_n - \theta)^2\bigr] = \mathrm{Bias}(\hat{\theta}_n)^2 + \mathrm{Var}(\hat{\theta}_n)$$

<!--en:41825d2d-->
- **İspat ve geometri:** $m = \mathbb{E}[\hat{\theta}_n]$ seçin ve $\hat{\theta}_n - \theta = (\hat{\theta}_n - m) + (m - \theta)$ biçiminde ayırın. $\langle U, V \rangle = \mathbb{E}[UV]$ iç çarpımı altında sıfır ortalamalı $\hat{\theta}_n - m$ dalgalanması sabit $m - \theta$ yanlılığına diktir:
  $$\mathbb{E}\bigl[(\hat{\theta}_n - m)(m - \theta)\bigr] = (m - \theta)\,\underbrace{\mathbb{E}[\hat{\theta}_n - m]}_{0} = 0$$

<!--en:3ee89434-->
- **Pisagor hipotenüsü:** $\sqrt{\mathrm{MSE}} = \sqrt{\mathrm{Bias}^2 + \mathrm{se}^2}$ ($0.65\bar{x}$ hipotenüsü $0.59 < 0.73$ değerindedir).

<!--en:bc59e313-->
::: {.slide title="Deneysel Sıralama: Yanlı Büzülme Yansız Tahmini Geçer"}

<!--en:ae909843-->
[Yansız Olmak Doğru Olmak Demek Değildir]{.kicker}

<!--en:d8a3761e-->
$\mathcal{N}(1, 16)$ dağılımından alınan $n = 30$ çekilişlik $10{,}000$ veri kümesi boyunca $\bar{x}$ örneklem ortalamasını, $0.65\,\bar{x}$ büzülmüş ortalamasını ve örneklem medyanını karşılaştırma:

<!--en:49ec8272-->
**Medyanın ortalamaya göre bağıl etkinliği:** Gauss verisi için örneklem medyanı simetri gereği yansızdır, ancak asimptotik varyansı $\frac{\pi}{2}\frac{\sigma^2}{n} \approx 1.57\frac{\sigma^2}{n}$ değerindedir ($n=30$ düzeyinde $0.53$ karşısında $0.80$) ve etkinliği $2/\pi \approx 64\%$ olur.

<!--en:9faca0a6-->
::: {.slide title="En İyi Büzülme ve Yanlılık-Varyans Ödünleşimi"}

<!--en:73bce54c-->
[Minyatür Düzenlileştirme]{.kicker}

<!--en:267298d2-->
- Büzülmüş $c\,\bar{x}$ tahmin edicisi için ($0 < c < 1$), MSE $c$ cinsinden iki parabolün toplamıdır:
  $$\mathrm{MSE}(c) = (1 - c)^2\theta^2 + c^2\frac{\sigma^2}{n}$$

<!--en:8504d7fd-->
- $\frac{d}{dc}\mathrm{MSE}(c) = 0$ eşitlemek en iyi büzülmeyi verir:
  $$c^\star = \frac{\theta^2}{\theta^2 + \sigma^2/n} < 1, \quad \mathrm{MSE}(c^\star) = \frac{\theta^2\,\sigma^2/n}{\theta^2 + \sigma^2/n} < \frac{\sigma^2}{n}$$

<!--en:0c23623d-->
- **Pürüz:** $c^\star$ bilinmeyen $\theta$ parametresine bağlıdır ($\theta=1$ için $c^\star \approx 0.65$ seçimi $\mathrm{MSE} = 0.35$ verir; $\theta=10$ olsaydı $c=0.65$ seçimi $\mathrm{MSE} = 12.5 \gg 0.53$ verirdi). $d \ge 3$ boyutta veriye dayalı **James-Stein büzülmesi** $\left(1 - \frac{d-2}{\|\mathbf{x}\|^2}\right)\mathbf{x}$, *her* $\boldsymbol{\theta}$ için $\mathbf{x}$ tahminini geçer.

<!--en:c315a078-->
::: {.slide title="Tutarlılık ve Zayıf Büyük Sayılar Yasası"}

<!--en:67c2f1b9-->
[n → ∞ İken Asimptotik Yakınsama]{.kicker}

<!--en:b4cfcd7b-->
Bir $\hat{\theta}_n$ tahmin edicisi, her $\varepsilon > 0$ toleransı için $n \to \infty$ iken $P(|\hat{\theta}_n - \theta| > \varepsilon) \to 0$ sağlıyorsa **tutarlıdır** ($\hat{\theta}_n \xrightarrow{P} \theta$). $(\hat{\theta}_n - \theta)^2 > \varepsilon^2$ olayına Markov eşitsizliğini uygulamak tutarlılığı doğrudan MSE değerine bağlar:

<!--en:0f2f0896-->
- **Tutarlılık için yeter koşul:** $n \to \infty$ iken $\mathrm{Bias}(\hat{\theta}_n) \to 0$ ve $\mathrm{Var}(\hat{\theta}_n) \to 0$ ise $\hat{\theta}_n \xrightarrow{P} \theta$ sağlanır.
  * *Sonlu $n$ yanlılığına karşın tutarlı:* $s_0^2 = \frac{n-1}{n}s^2$ yerine koyma varyansının yanlılığı $-\sigma^2/n \to 0$ ve varyansı $O(1/n) \to 0$ sağlar.
  * *Sıfır yanlılığa karşın tutarsız:* İlk gözlem $\hat{\theta}_n = x_1$ için $\mathrm{Bias} = 0$ sağlanır ama $\mathrm{Var} = \sigma^2 \not\to 0$ kalır.

<!--en:1b51fa4d-->
- **Önerme (zayıf büyük sayılar yasası):** Ortalaması $\mu$ ve varyansı $\sigma^2 < \infty$ olan bağımsız ve özdeş dağılımlı $x_1, \dots, x_n$ için $\bar{x}_n$ ortalaması $\mathrm{Bias} = 0$ ve $\mathrm{Var}(\bar{x}_n) = \sigma^2/n$ sağlar; dolayısıyla
  $$P\bigl(|\bar{x}_n - \mu| > \varepsilon\bigr) \le \frac{\sigma^2}{n\,\varepsilon^2} \xrightarrow{n \to \infty} 0 \implies \bar{x}_n \xrightarrow{P} \mu$$

<!--en:172de98a-->
::: {.slide title="Monte Carlo Tahmini ve Gerekirci Izgaralar"}

<!--en:af920fdf-->
[Boyutsallık Lanetini Aşma]{.kicker}

<!--en:66ac4047-->
- **Izgaralarda boyutsallık laneti:** $N = \epsilon^{-d}$ noktalı ikinci mertebeden bir orta nokta ızgarası $O(\epsilon^2) = O(N^{-2/d})$ hatasına sahiptir ve yüksek boyutlarda çöker.

<!--en:098e702a-->
- **Boyuttan bağımsız Monte Carlo:** Bağımsız ve özdeş dağılımlı $N$ çekilişin ortalamasını almak *her* $d$ boyutunda $\sigma N^{-1/2}$ hızında yakınsar; $d = 4$ boyutunda orta nokta ızgaralarıyla eşitlenir ve tüm $d > 4$ boyutlarında kazanır.

<!--en:1372cfdd-->
::: {.slide title="Monte Carlo Yakınsaması: Tek Çalıştırma ve Karekök Ortalama Kare Hata"}

<!--en:45fe54f7-->
[σ / √n Hızının Deneysel Doğrulaması]{.kicker}

<!--en:4fdeeb8a-->
- $U \sim \mathrm{Unif}(0, 1)$ ile ($\sigma = \mathrm{sd}(e^{-U^2}) \approx 0.201$) $\int_0^1 e^{-x^2}\,dx = \mathbb{E}[e^{-U^2}] = \frac{\sqrt{\pi}}{2}\mathrm{erf}(1) \approx 0.746824$ integralini tahmin etme:
  * $n = 10^2$: $\sigma/\sqrt{n} \approx 2.0 \times 10^{-2}$
  * $n = 10^4$: $\sigma/\sqrt{n} \approx 2.0 \times 10^{-3}$

<!--en:b61b3946-->
- **Tek çalıştırma ve topluluk karekök ortalama kare hatası:** Tek bir kümülatif ortalama gezinir ve hatası sıfırı her kestiğinde keskin biçimde aşağı dalar; buna karşılık $200$ bağımsız çalıştırma üzerindeki karekök ortalama karesel hata dört büyüklük mertebesi boyunca $-1/2$ eğimli kuramsal $\sigma/\sqrt{n}$ doğrusuna kilitlenir.

<!--en:9955a31a-->
::: {.slide title="Hipotez Testi: Sıfır Dağılımı ve p-Değerleri"}

<!--en:333a1bde-->
[Modelleri Rastgele Tohumlar Boyunca Karşılaştırma]{.kicker}

<!--en:94acf86c-->
A Modelini ve B Modelini her biri için $k = 20$ rastgele tohum boyunca eğittiğimizi varsayalım (tohum standart sapması $\sigma = 1.0\%$, gerçek iyileşme $\mu_B - \mu_A = +0.8\%$). Bu $40$ sayıdan B Modelinin daha iyi olduğunu anlayabilir miyiz?

<!--en:d44556dc-->
- **Sıfır hipotezi ($H_0$):** Her iki doğruluk kümesi de aynı dağılımdan gelir ($\mu_A = \mu_B$).

<!--en:e35bf283-->
- **Karşıt hipotez ($H_A$):** Dağılımlar farklıdır ($\mu_A \ne \mu_B$).

<!--en:fc1bc442-->
- **Permütasyon testi (Fisher, 1935):** $H_0$ altında `"A"` ve `"B"` grup etiketleri anlamsızdır. Tüm $40$ puanı birleştirin, $R$ permütasyon boyunca $20$'şerli iki gruba karıştırın ve iki yönlü **$p$-değerini** hesaplayın:
  $$p = \frac{1 + \#\bigl\{r : |\text{gap}_r| \ge |\text{gap}_{\text{obs}}|\bigr\}}{R + 1}$$

<!--en:99939037-->
::: {.slide title="Kodda Vektörleştirilmiş Permütasyon Testi"}

<!--en:cc438e6c-->
[Dağılımdan Bağımsız Model Karşılaştırması]{.kicker}

<!--en:076ccef5-->
Birleştirilmiş doğrulukların $R$ rastgele yeniden etiketlemesinin vektörleştirilmesi ve model başına $k = 20$ tohumun test edilmesi:

<!--en:e0cb3965-->
**Pay ve paydadaki $+1$ neden önemlidir:** Gözlenen etiketlemeyi $H_0$ altında birbiriyle değiştirilebilir $R + 1$ sıralamadan biri olarak ele almak, gözlenen farkın sırasının $\{1, \dots, R+1\}$ üzerinde tekdüze dağılmasını sağlayarak $P_{H_0}(p \le \alpha) \le \alpha$ garantisini verir.

<!--en:b55a8d4c-->
::: {.slide title="Parametrik z-Testi ve Ret Bölgeleri"}

<!--en:8abd4abf-->
[Kapalı Biçimli Hipotez Testi]{.kicker}

<!--en:94085212-->
- Bilinen $\sigma$ ile $x_1, \dots, x_n \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\mu, \sigma^2)$ için $H_0 : \mu = 0$ hipotezini test etmek standartlaştırılmış istatistiği kullanır:
  $$T = \frac{\bar{x}}{\sigma / \sqrt{n}} = \frac{\sqrt{n}\,\bar{x}}{\sigma} \;\underset{H_0}{\sim}\; \mathcal{N}(0, 1)$$

<!--en:fa9d8187-->
- **İki yönlü $p$-değeri ve kritik eşik:**
  $$p = 2\bigl(1 - \Phi(|T|)\bigr) \le \alpha \iff |T| \ge z_{1 - \alpha/2}$$
  $\alpha = 0.05$ düzeyinde $z_{0.975} \approx 1.96$ olur: $\bar{x}$ ortalaması $0$'dan $1.96$ standart hatadan fazla uzaklaştığında $H_0$ hipotezini reddederiz.

<!--en:4d3824c5-->
- **İki örneklemli tohum karşılaştırması:** $T = \frac{\bar{x}_B - \bar{x}_A}{\sigma\sqrt{2/k}}$ istatistiği için $\mathrm{se} = 0.01\sqrt{2/20} \approx 0.00316$ olur ($+0.008$ farkı $2.53\,\mathrm{se}$ düzeyindedir).

<!--en:11339572-->
::: {.slide title="Birinci Tür Hata, İkinci Tür Hata ve İstatistiksel Güç"}

<!--en:9f2cee16-->
[Bir Deneyin 2×2 Karar Matrisi]{.kicker}

<!--en:31fea5d0-->
- **Birinci tür hata (yanlış pozitif, $\alpha$ oranı):** $H_0$ doğruyken $H_0$ hipotezini reddetmek (sahte bir iyileşme iddia etmek).

<!--en:4d11b122-->
- **İkinci tür hata (yanlış negatif, $\beta$ oranı):** $H_A$ doğruyken $H_0$ hipotezini reddedememek (gerçek bir kazancı kaçırmak).

<!--en:f45785af-->
- **İstatistiksel güç ($1 - \beta$):** $\delta$ büyüklüğündeki gerçek bir etkiyi saptama olasılığı:
  $$1 - \beta = P(\text{reject } H_0 \mid H_A \text{ true})$$

<!--en:8b685596-->
- **Kaçınılması gereken iki klasik $p$-değeri yanılgısı:**
  1. $p$ değeri $P(H_0 \mid \text{data})$ **değil**, $P(\text{data this extreme} \mid H_0)$ olasılığıdır.
  2. $p > 0.05$ olması $H_0$ hipotezinin doğru olduğunu **kanıtlamaz**: düşük güçlü bir test ($k = 5$ tohum) gerçek kazançları rutin olarak kaçırır.

<!--en:72953427-->
::: {.slide title="Sıfır Hipotezi Altında p-Değerleri Neden Tekdüze Dağılır?"}

<!--en:6c412572-->
[Yanlış Pozitif Oranının Kesin Kalibrasyonu]{.kicker}

<!--en:077187ae-->
**Önerme:** $T$ istatistiği $H_0$ altında sürekli bir $F$ birikimli dağılım fonksiyonuna sahipse tek yönlü $p$-değeri $p = 1 - F(T)$ ile iki yönlü $p$-değeri $p = 2\min\{F(T), 1 - F(T)\}$ istatistiklerinin her ikisi de $H_0$ altında $\mathrm{Unif}(0, 1)$ dağılımına uyar; dolayısıyla $P_{H_0}(p \le \alpha) = \alpha$ olur.

<!--en:aa54b46a-->
- **İspat:** Ters dönüşüm örneklemesinin tersi uyarınca $U = F(T)$ değişkeni $P(U \le u) = P(T \le F^{-1}(u)) = F(F^{-1}(u)) = u$ eşitliğini sağlar, dolayısıyla $U \sim \mathrm{Unif}(0, 1)$ olur. Böylece $P(2\min\{U, 1-U\} \le \alpha) = P(U \le \alpha/2) + P(U \ge 1 - \alpha/2) = \alpha/2 + \alpha/2 = \alpha$ elde edilir. $\blacksquare$

<!--en:7d49a341-->
::: {.slide title="Güç Çözümlemesi ve Örneklem Büyüklüğü Planlaması"}

<!--en:36bf7723-->
[5 Tohumun Gerçek Kazançları Kaçırması ve 1/δ² Ölçeklenme Yasası]{.kicker}

<!--en:c32c6ba3-->
- Standartlaştırılmış $\delta = |\mu|/\sigma$ etkisine sahip $H_A$ altında $T \sim \mathcal{N}(\delta\sqrt{n}, 1)$ istatistiği $T \ge z_{1-\alpha/2}$ olduğunda reddeder ve şu gücü verir:
  $$1 - \beta \approx \Phi\bigl(\delta\sqrt{n} - z_{1-\alpha/2}\bigr)$$

<!--en:78eda780-->
- **Hedef $1 - \beta$ gücü için örneklem büyüklüğü ($\alpha = 0.05$, güç $0.80$ $\implies$ $z_{0.975} + z_{0.80} = 1.96 + 0.842 = 2.802$):**
  $$n = \frac{(z_{1-\alpha/2} + z_{1-\beta})^2}{\delta^2} \approx \frac{7.85}{\delta^2}$$
  (İki örneklemli bir testte grup başına iki katına çıkarak $k \approx \frac{15.7}{\delta^2}$ olur).

<!--en:69baef28-->
- $\delta = 0.8$ düzeyinde $80\%$ güç model başına $k = 25$ tohum gerektirir ($k = 20$ tohum $72\%$ güç verirken $k = 5$ yalnızca $24\%$ güç verir).

<!--en:89656cdb-->
::: {.slide title="Eşleştirilmiş Karşılaştırmalar: Ortak Gürültüyü Ayıklama"}

<!--en:a3709aea-->
[Rakip Modeller Neden Aynı Test Kümesini Paylaşmalıdır?]{.kicker}

<!--en:2a41f6e1-->
A Sınıflandırıcısını ($912/1000$) ve B Sınıflandırıcısını ($921/1000$) *aynı* $1{,}000$ soru üzerinde değerlendirmek, $d_i = x_{B,i} - x_{A,i} \in \{-1, 0, +1\}$ soru bazlı farkını çözümlememizi sağlar. $959$ uzlaşmada $d_i = 0$ olduğunda ve yalnızca $41$ soruda ayrışma yaşandığında (B için $25$, A için $16$), **işaret çevirme permütasyon testi** bu $41$ uyuşmazlık üzerinde işaretleri çevirir:

<!--en:40544343-->
- **Büyük örneklem büyüklüğü tasarrufu ($9\times$ daha az etiket):** $\mathrm{Var}(X_B - X_A) = \mathrm{Var}(X_B) + \mathrm{Var}(X_A) - 2\,\mathrm{Cov}(X_B, X_A)$ olduğundan, paylaşılan sorular üzerindeki pozitif korelasyon gürültüyü büyük ölçüde keser. Modeller soruların $4\%$ kadarında ayrıştığında ($\mathrm{Var}(d_i) \approx 0.0399$) $91\%$ ile $90\%$ doğruluğu ayırt etmek, **model başına $13{,}500$ eşleştirilmemiş soru** (toplam $27{,}000$) yerine **$n \approx 3{,}100$ eşleştirilmiş soru** gerektirir.

<!--en:1b840b79-->
::: {.slide title="Çoklu Test, p-Değeri Avcılığı ve Bonferroni"}

<!--en:a78a65f4-->
[Hiperparametre Taramalarında Yanlış Keşifleri Kontrol Etme]{.kicker}

<!--en:1897ab91-->
- **Yanlış pozitif şişmesi:** $\alpha = 0.05$ düzeyinde $m = 20$ etkisiz modeli test etmek, $1 - 0.95^{20} \approx \mathbf{64.2\%}$ olasılıkla en az bir yanlış keşif üretir.

<!--en:ad5d1cd0-->
- **Bonferroni düzeltmesi ($\alpha/m$):** Yalnızca $p_j \le \alpha/m$ olduğunda reddetmek, birleşim sınırı aracılığıyla korelasyonlu testlerde bile $\mathrm{FWER} \le m(\alpha/m) = \alpha$ garantisini verir.

<!--en:d9df1a6f-->
- **Benjamini-Hochberg (FDR $\le \alpha$):** $p_{(1)} \le \dots \le p_{(m)}$ değerlerini sıralayıp $p_{(k)} \le \frac{k}{m}\alpha$ koşulunu sağlayan en büyük $k$'yi bulmak, geniş taramalarda ($m \gg 100$) gücü korur.

<!--en:33745637-->
::: {.slide title="Güven Aralıkları: Yöntemin İsabet Oranı ve Gerçek"}

<!--en:77603ac8-->
[Sıklıkçı Kapsama Garantisi]{.kicker}

<!--en:3e646292-->
- Bir **$1 - \alpha$ güven aralığı**, oluşturma yöntemi sabit $\theta$ parametresini en az $1 - \alpha$ olasılıkla yakalayan rastgele bir $C_n = [L(x_{1:n}), U(x_{1:n})]$ aralığıdır:
  $$P_\theta(C_n \ni \theta) \ge 1 - \alpha \quad \text{for every } \theta$$

<!--en:19560925-->
- **Rastgelelik nerededir:** $\theta$ sabittir; $C_n$ aralığı örneklemden örnekleme kayar. $100$ bağımsız deneyden $\sim 95$ aralık $\theta$ değerini kapsar, $\sim 5$ tanesi kaçırır.

<!--en:4fd4e704-->
- **Güven aralığı ile güvenilirlik aralığı ($9/13$ yazı tura):**
  - *Sıklıkçı $95\%$ Wald güven aralığı $(0.44, 0.94)$:* Yöntem tekrarlanan deneyler boyunca sabit $\theta$ değerinin $95\%$ oranında kapsanmasını hedefler ama yalnızca asimptotik olarak: $13$ atışta $\theta = 1/2$ için yaklaşık $91\%$ oranında kapsar.
  - *Bayesçi $95\%$ güvenilirlik aralığı $(0.42, 0.87)$:* $\mathrm{Beta}(1,1)$ önsel dağılımı altında $P(\theta \in (0.42, 0.87) \mid x=9) = 0.95$ olur.

<!--en:77b75a6a-->
::: {.slide title="Gauss, Student-t ve Wald Güven Aralıkları"}

<!--en:8cf243c6-->
[Örnekleme Dağılımını Tersine Çevirme]{.kicker}

<!--en:d4036fae-->
$|\bar{x} - \mu| \le h \iff \mu \in [\bar{x} - h, \bar{x} + h]$ olasılık ifadesini ters çevirmek güven aralığını verir:

<!--en:23a83e45-->
- **Bilinen $\sigma$ ile tahmin edilen $s$:** Bilinen $\sigma$ ile $h = z_{1-\alpha/2}\frac{\sigma}{\sqrt{n}}$ ($95\%$ düzeyinde $1.96\frac{\sigma}{\sqrt{n}}$) olur. $\sigma$ yerine örneklem standart sapması $s$ koymak ek payda gürültüsü katar; dolayısıyla $(\bar{x} - \mu)/(s/\sqrt{n}) \sim t_{n-1}$ daha ağır kuyruklu **Student-$t$ kantili** $t_{n-1, 0.975}$ gerektirir ($n=2$ için $12.71$; $n=5$ için $2.776$; $n=100 \to 1.96$ için $1.984$).

<!--en:851910d2-->
- **Doğruluk için Wald aralığı ($\hat{\theta} \pm 1.96\sqrt{\hat{\theta}(1-\hat{\theta})/n}$)** ve $n = 100$ değerinde $1{,}000$ deneme boyunca deneysel kapsama:

<!--en:86b8f981-->
::: {.slide title="Test-Aralık İkiliği ve Delta Yöntemi"}

<!--en:a42d5c2f-->
[Testleri Tersine Çevirme ve Hata Çubuklarını Fonksiyonlardan Geçirme]{.kicker}

<!--en:ae8faeec-->
**1. Testler ile güven kümelerinin ikiliği**

<!--en:61bf988c-->
- $H_0 : \mu = \mu_0$ hipotezinin $\alpha$ düzeyindeki iki yönlü bir testi, ancak ve ancak $|\bar{x} - \mu_0| \le 1.96\frac{\sigma}{\sqrt{n}} \iff \mu_0 \in [\bar{x} - h, \bar{x} + h]$ olduğunda $H_0$ hipotezini reddedemez.

<!--en:be52aa5a-->
- **Evrensel tersine çevirme teoremi:** $H_0 : \theta = \theta_0$ hipotezinin $\alpha$ düzeyindeki *herhangi* bir testi için reddedilmeyen tüm parametre değerlerini toplamak,
  $$C_n = \bigl\{\theta_0 : \text{test of } H_0:\theta=\theta_0 \text{ does not reject}\bigr\}$$
  kendiliğinden kesin bir $1 - \alpha$ güven kümesi oluşturur.

<!--en:8390ec66-->
- **Sınır taşmasını düzeltme ($29/30$ doğru):** Wald aralığı $(0.90, 1.03)$ ile $1.0$ sınırını aşarken kesin binom testini tersine çevirmek aralığı $(0.83, 0.999) \subset [0, 1]$ içinde tutar.

<!--en:a5cd39ba-->
**2. Düzgün $g(\hat{\theta})$ fonksiyonları için delta yöntemi**

<!--en:5a846553-->
- $\hat{\theta}$ içindeki belirsizlik $g(\hat{\theta})$ değerine (örneğin log-bahis oranına) nasıl yayılır? $g(\hat{\theta}) \approx g(\theta) + g'(\theta)(\hat{\theta} - \theta)$ doğrusallaştırması standart hatayı yerel eğimle yeniden ölçekler:
  $$\mathrm{se}\bigl(g(\hat{\theta})\bigr) \approx \bigl|g'(\hat{\theta})\bigr|\,\mathrm{se}(\hat{\theta})$$
  (veya vektörler için $\mathrm{Var}(g(\hat{\boldsymbol{\theta}})) \approx \nabla g^\top \boldsymbol{\Sigma}\nabla g$).

<!--en:893def4d-->
- **$\hat{\theta} = 0.90$ için log-bahis oranı ($n = 1{,}000$, $\mathrm{se} = 0.0095$):**
  $g(\theta) = \log\frac{\theta}{1-\theta}$ fonksiyonunun türevi $g'(0.9) = \frac{1}{0.9 \times 0.1} \approx 11.11$ olduğundan $\mathrm{se}(\text{log-odds}) \approx 11.11 \times 0.0095 \approx \mathbf{0.105}$ olur.

<!--en:d87e18b0-->
::: {.slide title="Parametrik Olmayan Bootstrap: Yerine Koymalı Yeniden Örnekleme"}

<!--en:5f86a0c6-->
[Kapalı Biçimli Formülün Olmadığı Yerde Hata Çubukları]{.kicker}

<!--en:86640d5a-->
- **Efron'un yerine koyma ilkesi (1979):** Bilinmeyen gerçek $F$ dağılımını deneysel $\hat{F}_n$ dağılımıyla (gözlenen her $x_i$ noktasına $1/n$ kütle) değiştirin.

<!--en:df620a7e-->
- **Üç adımlı algoritma:**
  1. $\{x_1, \dots, x_n\}$ kümesinden **yerine koyarak** $n$ nokta çekin.
  2. $r$ yeniden örneklemi üzerinde $\hat{\theta}^*_r$ istatistiğini yeniden hesaplayın.
  3. Bunu $R$ kez tekrarlayın; $\mathrm{se}(\hat{\theta})$ olarak $\mathrm{sd}(\hat{\theta}^*_{1:R})$ değerini, $95\%$ yüzdelik güven aralığı olarak ise $2.5\%$ ve $97.5\%$ kantillerini kullanın.

<!--en:d584aebf-->
- Gözlemler bağımsız ve özdeş dağılımlı ve fonksiyonel düzgün olduğunda karmaşık ölçütler (medyan, AUC, F1, BLEU) için kendiliğinden çalışır.

<!--en:80abbed3-->
::: {.slide title="Bootstrap Doğrulaması ve İki Klasik Başarısızlık"}

<!--en:917df73b-->
[Yeniden Örnekleme Ne Zaman Başarılı Olur ve Ne Zaman Bozulur?]{.kicker}

<!--en:fe6fe719-->
- **Düzgün istatistiklerde başarı:** $f(m)$ yoğunluğunu bilmeden kesin $0.0090$ doğruluk standart hatasını geri kazanır ve $\mathrm{Exp}(1)$ medyan standart hatasını ($\approx 0.071$) tahmin eder:

<!--en:34938505-->
- **Başarısızlık 1: Düzgün olmayan uç değerler ($U(0, \theta)$ üzerinde $\hat{\theta} = \max_i x_i$):** Her yeniden örneklem $\hat{\theta}^* \le \hat{\theta} < \theta$ koşulunu sağlar ($0\%$ güven aralığı kapsaması) ve kütleyi örneklem maksimumuna yığar:
  $$P(\hat{\theta}^* = \hat{\theta}) = 1 - \left(1 - \frac{1}{n}\right)^n \xrightarrow{n \to \infty} 1 - \frac{1}{e} \approx 0.632$$

<!--en:e923e480-->
- **Başarısızlık 2: Kümelenmiş kıyaslamalar ($G$ parça $\times$ $m$ soru, parça içi korelasyon $\rho$):**
  $$\mathrm{Var}(\hat{\theta}) = \frac{\theta(1 - \theta)}{Gm}\bigl(1 + (m - 1)\rho\bigr)$$
  $m = 20, \rho = 0.1$ değerlerinde tekil soruları yeniden örneklemek $\mathrm{se}$ değerini $\sqrt{2.9} \approx \mathbf{1.7\times}$ küçük gösterir. **Çözüm:** Parçaların tamamına küme bazlı bootstrap uygulayın.

<!--en:48d8fa51-->
::: {.slide title="Kavram Kontrolü: Bessel Düzeltmesi, Güç ve Bootstrap"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:36bf4d3d-->
Üç pratik istatistiksel tasarım problemi üzerinde anlayışınızı sınayın:

<!--en:bc9846f7-->
1. **Hedef etki için örneklem büyüklüğü:** $n \approx 7.85/\delta^2$ ($\alpha = 0.05$, $80\%$ güç) kuralını kullanarak $\delta = 0.5$ büyüklüğündeki standartlaştırılmış bir etkiyi saptamak için kaç bağımsız gözlem gerekir? $\delta$ beş kat küçülüp $\delta = 0.1$ olursa kaç gözlem gerekir?

<!--en:35d602e6-->
2. **Kümelenmiş kıyaslama hata çubukları:** Bir görü kıyaslamasında video başına $m = 16$ kare içeren $G = 200$ video vardır. Aynı videodaki kare tahminleri $\rho = 0.2$ korelasyonuna sahiptir. Kare düzeyindeki naif bir bootstrap gerçek standart hatayı hangi çarpanla küçük gösterir?

<!--en:502d61aa-->
3. **Tek bir örneklem maksimumu neden yeniden örneklemlerin $63.2\%$ kadarında tekrarlanır:** $n$ farklı noktadan oluşan bir örneklemde, $n \to \infty$ iken belirli bir $x_i$ gözleminin $n$ büyüklüğündeki bir bootstrap yeniden örnekleminde *hiç* seçilmeme olasılığı nedir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:c0df709d-->
1. $\delta = 0.5$ için $n \approx 7.85 / 0.25 \approx \mathbf{32}$ gözlem gerekir. $\delta$ değerini $5\times$ küçültüp $0.1$ yapmak $5^2 = 25\times$ daha fazla veri gerektirir: $n \approx 7.85 / 0.01 = \mathbf{785}$ gözlem.

<!--en:8771e334-->
2. Varyans şişme çarpanı $1 + (m - 1)\rho = 1 + 15(0.2) = 4.0$ olduğundan kare düzeyindeki naif bootstrap gerçek standart hatayı **$\sqrt{4.0} = 2.0\times$** çarpanıyla küçük gösterir.

<!--en:7aa09c20-->
3. $n$ çekilişin her biri $x_i$ noktasını $1 - 1/n$ olasılıkla ıskalar; dolayısıyla $n$ çekilişin tümü $x_i$ noktasını **$(1 - 1/n)^n \to e^{-1} \approx 36.8\%$** olasılıkla ıskalar (yani her yeniden örneklem özgün tekil noktaların $\approx 63.2\%$ kadarını içerir).

<!--en:b2b06a82-->
::: {.slide title="Özet: İstatistiksel Tahmin ve Hipotez Testi"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:f1bb0327-->
| İstatistiksel araç | Matematiksel formül / kural | §{sec_mdl-statistics} içindeki kıyas değeri | Derin öğrenme mühendisliğindeki rolü |

<!--en:76fe15f8-->
| **Örneklem oranı $\hat{\theta}_n$** | $\mathbb{E}[\hat{\theta}_n] = \theta$, $\mathrm{se}(\hat{\theta}_n) = \sqrt{\theta(1-\theta)/n}$ | $912/1000 \implies 91.2\% \pm 0.90\%$ ($\mathrm{se}$) | Sınıflandırma test doğruluğu üzerinde hata çubukları |

<!--en:2abfd26e-->
| **Yansız varyans $s^2$** | $s^2 = \frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})^2$ (`ddof=1`) | $n$'ye bölmek $-\sigma^2/n$ yanlılığına sahiptir | Küçük $k$ değerlerinde tohumdan tohuma varyans tahmini |

<!--en:249b9232-->
| **Yanlılık-varyans üçgeni** | $\mathrm{MSE}(\hat{\theta}_n) = \mathrm{Bias}(\hat{\theta}_n)^2 + \mathrm{Var}(\hat{\theta}_n)$ | Büzülmüş ortalama $0.65\bar{x}$ ($0.35$), $\bar{x}$ ($0.53$) tahminini geçer | Düzenlileştirme, büzülme ve model karmaşıklığı |

<!--en:ade237bc-->
| **Monte Carlo integrali** | $\mathrm{RMSE}(\frac{1}{N}\sum_{i=1}^N g(\mathbf{x}_i)) = \sigma / \sqrt{N}$ | $d > 4$ için $2$. mertebe ızgaraları ($N^{-2/d}$) geçer | Yüksek $d$ boyutlu kayıp, ELBO ve gradyan tahmini |

<!--en:1d8dcdce-->
| **Permütasyon ve eşleştirilmiş testler** | $p = \frac{1 + \#\{\|\text{gap}_r\| \ge \|\text{gap}_{\text{obs}}\|\}}{R+1}$; $P_{H_0}(p \le \alpha) \le \alpha$ | Eşleştirme $90\%\text{ vs. }91\%$ bütçesini $9\times$ düşürür | Paylaşılan test kümeleri ve tohumlar üzerinde model karşılaştırma |

<!--en:f5df41be-->
| **Güç ve örneklem büyüklüğü** | $1 - \beta \approx \Phi(\delta\sqrt{n} - z_{1-\alpha/2})$; $n \approx 7.85/\delta^2$ | $\delta = 0.8$: $k=25$ tohum ($80\%$), $k=5$ ($24\%$) | Ablasyon bütçelerini boyutlandırma ve Bonferroni ($\alpha/m$) |

<!--en:7d364e7e-->
| **Güven aralıkları ve bootstrap** | $P_\theta(C_n \ni \theta) \ge 1-\alpha$; yerine koyarak $n$ yeniden örneklem | $\bar{x} \pm t_{n-1, 0.975}s/\sqrt{n}$; grupları küme bazlı yeniden örnekleme | Doğruluk, log-bahis oranı ve F1/BLEU için geçerli belirsizlik |
