<!--en:81957c7e-->
# İntegral Kalkülüsü

<!--en:73387004-->
Önceki bölümler, olasılıklarının nasıl hesaplandığını sormaksızın sürekli rastgele değişkenleri kullandı. Bir normal dağılımı yoğunluğuyla betimledik (:numref:`subsec_normal_distribution_and_squared_loss`), beklenen bir kaybı bu yoğunluk üzerinden bir ortalama olarak yazdık ve her ikisini de verili kabul ettik. Bu bölümde bir aralık üzerine sürekli biçimde yayılmış bir niceliğin nasıl toplanacağını soruyoruz.

<!--en:5dd8cefa-->
Tanıdık çan eğrisi olan standart normal dağılım, sürekli toplamanın neden özen gerektirdiğini açıkça gösterir. Standart normal bir $Z$ rastgele değişkeni $p(z)=e^{-z^2/2}/\sqrt{2\pi}$ yoğunluğuna sahiptir. $z=0$ noktasında eğri $p(0)\approx 0.40$ yüksekliğine ulaşır; buna karşın tam sıfıra düşme olasılığı $P(Z=0)=0$ olur ve aynı durum diğer her tek nokta için de geçerlidir. Öte yandan aralıklar olasılık taşır: $P(-1\le Z\le 1)\approx 0.68$. Geometrik olarak bu sayı $-1$ ile $1$ arasında $p$ eğrisinin altında kalan alandır ve $1/\sqrt{2\pi}$ de eğrinin altındaki toplam alanı $1$'e eşitleyen sabittir. Peki $\sqrt{2\pi}$ nereden gelir ve $0.68$ değerini nasıl hesaplarız?

<!--en:e7ee3c58-->
Bu sorular çan eğrisinin çok ötesine uzanır. Sürekli bir değişken üzerindeki her olasılık ve her beklenen kayıp bu türden bir alandır. Değişimsel öz-kodlayıcıların ve politika gradyanı yöntemlerinin yaptığı gibi rastgele örnekleme yoluyla bir model eğitmek, aynı zamanda böyle bir alanın bir model parametresine göre türevinin alınmasını da gerektirir.

<!--en:c8aae28d-->
Stratejimiz yalındır: alanı ince dilimlere böler, alanlarını toplar ve dilim genişliklerini sıfıra götürürüz. Bu limit integraldir. Ardından kalkülüsün temel teoremi bu sonsuz toplamayı türev almanın tersiyle değiştirerek çoğu integrali tek satırda çözer. Ancak normalleştirme sabiti $\sqrt{2\pi}$ iki boyuta geçmeyi gerektiren çan eğrisini tek başına çözemez. Bölümün omurgasını üç sonuç oluşturur: temel teorem :eqref:`eq_mdl-ftc`, çok değişkenli değişken değiştirme formülü :eqref:`eq_mdl-change_var_nd` ve Gauss integrali :eqref:`eq_mdl-gaussian-integral`. Birinci sınıf kalkülüs bilginiz tazeyse doğrudan :numref:`subsec_mdl-improper-integrals` başlığına kadar hızlıca göz gezdirebilirsiniz. Bir integralin bir parametreye göre türevini almak bu araçların tamamının üzerine kurulur ve :numref:`sec_mdl-expectation-gradients` içinde kendine ait ayrı bir bölümde ele alınır. Ölçü kuramını ve Lebesgue integralini kapsam dışı bırakıyor, meraklı okurları :numref:`sec_mdl-calculus-further-reading` kaynağına yönlendiriyoruz.

<!--en:2211b404-->
## Belirli İntegral

<!--en:af6782fc-->
### Riemann Toplamları

<!--en:967307db-->
Bir olasılık yoğunluğu birim uzunluk başına olasılığı verdiğinden, $\epsilon$ genişliğindeki kısa bir aralık üzerinde olasılık yaklaşık olarak yoğunluk çarpı genişliğe eşittir. Daha uzun bir aralıkta ise aralığı ince dilimlere keser, her dilimde yüksekliği genişlikle çarpar ve sonuçları toplarız. Bu düşüncede yoğunluklara özgü hiçbir şey yoktur: aynı tarif herhangi bir fonksiyon için çalışır.

<!--en:0ade4caf-->
Elle çözebileceğimiz bir örnekle başlayalım. $[0,1]$ üzerinde $f(x)=x^2$ fonksiyonunu alalım ve aralığı $\epsilon=1/N$ eşit genişlikli $N$ dilime bölelim. $i$. dilim olan $[i/N,(i+1)/N]$ üzerinde alanı, yüksekliği $f$ fonksiyonunun sol uç noktadaki $(i/N)^2$ değeri olan bir dikdörtgenle yaklaşıklarız. $N$ dikdörtgenin tamamını topladığımızda şunu buluruz:

<!--en:93004c0d-->
burada ortadaki adım klasik $\sum_{i=0}^{N-1}i^2=(N-1)N(2N-1)/6$ özdeşliğini kullanır. $N$ büyüdükçe dikdörtgen toplamları $\tfrac13$ değerine yakınsar ve limiti yaklaşık $\tfrac1{2N}$, yani $\epsilon$ dilim genişliğinde birinci mertebeden bir hata kadar kaçırır.

<!--en:2e9ddb04-->
Yardımcı `left_sum` fonksiyonu herhangi bir $f$ fonksiyonu için bu **sol uç nokta kuralını** gerçekleştirir: :numref:`fig_mdl-riemann` içinde gösterildiği üzere $[a,b]$ aralığını $\epsilon$ genişlikli dilimlere böler ve $f$ fonksiyonunu her dilimin sol ucunda hesaplar. Bu bölümdeki tüm ızgara toplamlarında `left_sum` fonksiyonunu kullanacağız; işe $x^2$ üzerinde hızlı bir doğrulamayla başlayalım.

<!--en:e08dedd3-->
Sayısal toplamlar yazdırılan her basamakta kapalı biçimli formülle eşleşir.

<!--en:a9584cc3-->
**Tanım.** Bu kurguda eşit dilim genişliklerini ya da sol uç noktaları zorunlu kılan hiçbir şey yoktur. Daha genel olarak bir $P:a=x_0<x_1<\cdots<x_N=b$ *parçalanışı* $[a,b]$ aralığını alt aralıklara keser, bir $\xi_i\in[x_{i-1},x_i]$ *etiketi* her dilimin içinden bir örnek nokta seçer ve $\|P\|=\max_i(x_i-x_{i-1})$ *göz açıklığı* en geniş dilimin genişliğini ölçer. Etiketler nasıl seçilirse seçilsin göz açıklığı sıfıra giderken her etiketli toplamın yaklaştığı tek bir $I$ sayısı varsa, sınırlı bir $f$ fonksiyonu $[a,b]$ üzerinde **Riemann anlamında integrallenebilirdir**:

<!--en:8e16c1b6-->
Kısacası belirli integral, dilimler istendiği kadar incelirken dilim toplamlarının ortak limitidir. Yukarıdaki elle hesabımız $\int_0^1x^2\,dx=\tfrac13$ olduğunu ispatlar. $[a,b]$ üzerindeki her sürekli fonksiyon Riemann anlamında integrallenebilir olduğu gibi, sonlu sayıda sıçrama süreksizliği içeren her sınırlı fonksiyon da Riemann anlamında integrallenebilirdir :cite:`Rudin.1976`. Rasyonel sayıların gösterge fonksiyonu gibi bazı patolojik sınırlı fonksiyonların Riemann integrali yoktur; Lebesgue integrali (:numref:`sec_mdl-calculus-further-reading`), Riemann integralinin var olduğu her yerde onunla uyuşurken integral kavramını bu fonksiyonlara da genişletir.

<!--en:4ff489cd-->
Doğrudan tanımdan çıkan iki temel özellik aşağıdaki ispatlara güç verecektir. Birincisi, integral **monotondur**: $[a,b]$ üzerinde her yerde $f\le g$ ise $f$ fonksiyonunun her etiketli toplamı $g$ fonksiyonunun karşılık gelen etiketli toplamından büyük değildir ve limit almak eşitsizliği koruyarak $\int_a^b f\,dx\le\int_a^b g\,dx$ sonucunu verir. İkincisi, integral **alt aralıklar üzerinde toplamsaldır**: herhangi bir $a\le b\le c$ için $\int_a^c f\,dx=\int_a^b f\,dx+\int_b^c f\,dx$ sağlanır; çünkü $b$ noktasını içeren her parçalanış, $[a,b]$ aralığının bir parçalanışı ile $[b,c]$ aralığının bir parçalanışına temiz biçimde ayrılır.

<!--en:2bba8b76-->
**Ortak örnek.** Gauss integraline ulaşana dek bölüm boyunca tek bir somut örneği taşıyacağız:

<!--en:776f4223-->
:eqref:`eq_mdl-ftc-eval` hesaplama kuralını kurduğumuzda bu integralin değerinin neden $\tfrac12\log5$ olduğunu göreceğiz. :numref:`fig_mdl-riemann`, üç farklı dilim genişliğinde bu eğrinin altındaki sol uç nokta dikdörtgenlerini gösterir.

<!--en:d4d913a1-->
![$\epsilon=0.5$, $0.2$ ve $0.05$ dilim genişlikleri için $[0,2]$ üzerinde $f(x)=x/(1+x^2)$ eğrisinin altındaki sol uç nokta dikdörtgenleri. Her dilim $f$ fonksiyonunun sol uç noktadaki yüksekliğini alır ve $\epsilon\to0$ iken dikdörtgen toplamları $\tfrac12\log 5$ alanına yaklaşır.](../img/mdl-cal-riemann.svg)

<!--en:33d74fb0-->
Sol toplamlar $\tfrac12\log5$ değerine ne kadar hızlı yakınsar? $[0,1]$ üzerindeki $x^2$ için hata $\tfrac1{2N}=\tfrac\epsilon2$ idi. Birinci mertebeden yakınsama tipikse dilimleri on kat inceltmek hatayı da on kat küçültmelidir. Hatayı $0.2\,\epsilon$ değeriyle yan yana yazdırarak bunu kontrol edelim.

<!--en:2246bccb-->
$\epsilon$ her on kat küçüldüğünde hata da on kat küçülür ve her toplam gerçek değerin altında kalır. $0.2$ sabiti dikkat edilirse $f(2)-f(0)=0.4$ farkının yarısıdır. Bu bir rastlantı değildir; temel teorem yerli yerine oturduğu anda bunun ardındaki formülü türeteceğiz.

<!--en:20ce65d1-->
### İşaretli Alan

<!--en:42f8d280-->
Yatay eksenin altında kalan dikdörtgenler negatif $f(\xi_i)<0$ yüksekliğine sahiptir ve Riemann toplamına eksi işaretiyle girer. Dolayısıyla integral *işaretli* alanı ölçer: $\int_0^1(-1)\,dx=-1$ örneğinde olduğu gibi $f<0$ bölgeleri negatif katkı yapar. Uzlaşım gereği sağdan sola doğru integral almak da sonucu eksiltir: $\int_b^a f\,dx=-\int_a^b f\,dx$. Bu uzlaşım $a$, $b$ ve $c$ noktaları nasıl sıralanırsa sıralansın toplamsallığın geçerli kalmasını sağlar. :numref:`fig_mdl-signed-area` her iki uzlaşımı da tek bir eğri üzerinde gösterir.

<!--en:dd655c43-->
![İşaretli alan. Eksenin üzerindeki loblar pozitif, altındaki lob ise negatif sayılır; böylece $\int_a^b f$ taralı bölgeleri kendi işaretleriyle toplar, sınırları ters çevirmek ise aynı alanı sağdan sola katederek toplamın işaretini değiştirir.](../img/mdl-cal-signed-area.svg)

<!--en:3e4441c9-->
## Kalkülüsün Temel Teoremi

<!--en:8b88b7d2-->
### Teorem

<!--en:2b543337-->
Dilimleri toplamak $x^2$ için yalnızca $\sum i^2$ toplamının kapalı bir biçimi bulunduğu için $\tfrac13$ sonucunu verdi. Ortak örneğimizde ise sol toplam $\sum_i\epsilon\cdot i\epsilon/(1+i^2\epsilon^2)$ biçimindedir ve hiçbir cebirsel özdeşlik bunu tek ifadeye indirgeyemez. Dilimleri hiç toplamadan integralleri hesaplayacak bir yola ihtiyacımız vardır.

<!--en:cb3d5695-->
Çığır açan fikir üst sınırı bir değişken olarak ele almaktan gelir. Bir $a$ taban noktasını sabitleyelim ve **birikimli alan fonksiyonunu** tanımlayalım:

<!--en:e90860c0-->
bu fonksiyon $a$ noktasından $x$ noktasına kadar biriken işaretli alanı kaydeder. Tek başına bu fonksiyon $f$ fonksiyonunun tüm belirli integrallerini kodlar: toplamsallık gereği herhangi bir $[x_1,x_2]$ aralığı üzerindeki alan, iki birikimli alanın farkından ibarettir:

<!--en:0cad1a8f-->
bu ilişki :numref:`fig_mdl-area-subtract` üzerinde gösterilmiştir. Dolayısıyla $F$ fonksiyonunu bulmak tüm problemi çözer.

<!--en:fff7de60-->
![Grafiğin sol kenarındaki $a$ taban noktasından biriken iki alanın farkı olarak $x_1$ ile $x_2$ arasında $f$ eğrisinin altındaki alan: $\int_{x_1}^{x_2} f\,dx=\int_a^{x_2} f\,dx-\int_a^{x_1} f\,dx$.](../img/mdl-cal-sub-area.svg)

<!--en:28ae0544-->
$x$ noktasını sağa doğru azıcık kaydırdığımızda $F$ nasıl değişir? :numref:`fig_mdl-ftc-sliver`, $x$ noktasına kadar biriken alanı $x+\epsilon$ konumuna geçildiğinde eklenen $\epsilon$ genişliğindeki ince şeritle birlikte gösterir. Bu şerit yaklaşık olarak $f(x)$ yüksekliğinde bir dikdörtgendir; dolayısıyla $F(x+\epsilon)-F(x)\approx\epsilon f(x)$ olur. İfadeyi $\epsilon$ değerine bölmek $F'(x)=f(x)$ olduğuna işaret eder.

<!--en:235afbdb-->
![$a=0$ noktasından $x=1.2$ noktasına kadar $f(y)=y/(1+y^2)$ altındaki $F(x)$ birikimli alanı (açık bölgeli) ve $x+\epsilon$ konumuna geçildiğinde eklenen şerit (koyu bölgeli). Şerit $f(x)$ yüksekliğindeki kesikli dikdörtgene yakındır; bu yüzden $F(x+\epsilon)-F(x)\approx\epsilon f(x)$ olur.](../img/mdl-cal-ftc-sliver.svg)

<!--en:e11e10e8-->
**Teorem (Kalkülüsün temel teoremi).** *$f$ fonksiyonu $[a,b]$ üzerinde Riemann anlamında integrallenebilir, $F(x)=\int_a^x f(y)\,dy$ tanımlı ve $f$ bir $x\in(a,b)$ noktasında sürekli olsun. Bu durumda $F$ fonksiyonu $x$ noktasında türevlenebilirdir ve*

<!--en:168c283b-->
*Sözlü olarak, alanın birikme hızı eğrinin o andaki yüksekliğine eşittir.*

<!--en:e2549c0c-->
**İspat.** $x$ noktasını $\epsilon>0$ kadar kaydıralım ve eklenen alana bakalım. :eqref:`eq_mdl-area-fn` ve toplamsallık gereği değişim tek bir ince şerittir:

<!--en:bd2f9058-->
$m_\epsilon = \inf_{[x,x+\epsilon]} f$ ve $M_\epsilon = \sup_{[x,x+\epsilon]} f$ bu şerit üzerinde $f$ fonksiyonunun en sıkı sabit sınırları olsun; integrallenebilir bir fonksiyon sınırlı olduğundan her ikisi de sonludur. $[x,x+\epsilon]$ boyunca $m_\epsilon\le f\le M_\epsilon$ sağlandığından, integralin monotonluğu şeridin alanını $\epsilon$ genişliğinde iki dikdörtgen arasına sıkıştırır:

<!--en:54357a0c-->
Şimdi eşitsizliği boydan boya $\epsilon$ değerine bölelim. $f$ fonksiyonu $x$ noktasında sürekli olduğundan, her $\delta>0$ için yeterince küçük adımlarda $[x,x+\epsilon]$ aralığının tamamı $|f(y)-f(x)|<\delta$ bölgesinin içinde kalır. Bu nedenle $\epsilon \to 0$ iken hem $m_\epsilon$ hem de $M_\epsilon$ değeri $f(x)$ değerine yakınsar ve sıkıştırma teoremi $\lim_{\epsilon\to 0}\frac{F(x+\epsilon)-F(x)}{\epsilon}=f(x)$ eşitliğini zorunlu kılar. $\epsilon<0$ olduğunda şerit $x$ noktasının solunda yer alır ve fark bölümünde iki işaret değişimi birbirini götürerek aynı sınırlar korunur. Bu limit $F'(x)$ türevidir. $\blacksquare$

<!--en:c0757783-->
İspatın yalnızca tanımdan doğrudan okuduğumuz iki özelliği, yani monotonluk ve toplamsallığı kullandığına dikkat edin. Teorem, alan bulma problemini $G'=f$ koşulunu sağlayan bir $G$ fonksiyonu, yani bir **ters türev** bulma problemine dönüştürür; bunu da çoğu zaman doğrudan :numref:`sec_mdl-derivative_table` içindeki türev tablosundan okuyabiliriz. Herhangi bir ters türev **hesaplama kuralı** aracılığıyla belirli integrali verir: *$f$ fonksiyonu $[a,b]$ üzerinde sürekliyse ve $[a,b]$ aralığının tamamında $G'=f$ sağlanıyorsa*

<!--en:b85506ac-->
Neden yalnızca $F$ değil de herhangi bir ters türev işe yarar? Çünkü $F$ ve $G$ fonksiyonları $(a,b)$ üzerinde aynı $f$ türevini paylaşır; dolayısıyla $G-F$ farkının türevi sıfırdır ve ortalama değer teoremi (:numref:`sec_mdl-mvt`) gereği bu fark sabit olmalıdır. Söz konusu toplamsal sabit $G(b)-G(a)=F(b)-F(a)=\int_a^b f\,dx$ farkında birbirini götürür.

<!--en:8d02e0d5-->
"$[a,b]$ aralığının tamamında" koşulu hayati önem taşır. $(-1/x)'=x^{-2}$ olduğundan kuralı körü körüne uygulamak, kesin pozitif bir integrant için negatif bir yanıt olan $\int_{-1}^1x^{-2}\,dx=[-1/x]_{-1}^1=-2$ sonucunu verir. Kural burada uygulanamaz; çünkü $G'=f$ eşitliği her iki fonksiyonun da tanımsız olduğu $x=0$ noktasında bozulur ve gerçekte integral ıraksar (:numref:`subsec_mdl-improper-integrals`).

<!--en:7a88cc9f-->
Tersten okunduğunda her türev formülü bir integrale dönüşür: $(y^3)'=3y^2$ tek bir dilime bile gerek duymadan $\int_0^1y^2\,dy=\tfrac13$ sonucunu, $(e^t)'=e^t$ ise $\int_0^xe^t\,dt=e^x-1$ sonucunu verir. Ortak örneğimiz için $G(x)=\tfrac12\log(1+x^2)$ seçimini deneyelim. Zincir kuralıyla $G'(x)=\tfrac12\cdot\frac{2x}{1+x^2}=\frac{x}{1+x^2}$ olduğundan,

<!--en:dda8efd9-->
bulunur ve Riemann toplamlarımızın yaklaştığı limit doğrulanmış olur.

<!--en:300688aa-->
**Sol uç nokta kuralının hatası.** Hesaplama kuralı, sol toplam hatasındaki $0.2$ sabitinin nereden geldiğini de açıklar. $x_i$ noktasından başlayan dilimde birinci mertebeden açılım $f(x)\approx f(x_i)+f'(x_i)(x-x_i)$ verir. $[x_i,x_i+\epsilon]$ üzerinden integral alındığında dilimin gerçek alanının $\epsilon f(x_i)$ dikdörtgenini yaklaşık $\tfrac{\epsilon^2}2f'(x_i)$ kadar aştığı görülür. Bu üçgensel fazlalıkları tüm dilimler boyunca toplamak, $f'$ türevinin sol toplamının $\tfrac\epsilon2$ katını verir; bu da $\tfrac\epsilon2\int_a^bf'\,dx=\tfrac\epsilon2(f(b)-f(a))$ değerine yaklaşır. $\epsilon$ cinsinden birinci mertebede,

<!--en:31ed91a8-->
$[0,1]$ üzerindeki $x^2$ için bu ifade $-\tfrac\epsilon2=-\tfrac1{2N}$ vererek elle bulduğumuz başat hata terimiyle örtüşür. Ortak örneğimizde ise $f(0)=0$ ve $f(2)=0.4$ değerleri $-0.2\,\epsilon$ sonucunu üretir. Bu tahmin saf kalkülüsten ziyade sayısal analiz konusu olsa da bu bölümdeki üç deneyde daha kalıntı hatayı açıklar ve :numref:`subsec_mdl-monte-carlo` içinde rastgele örneklemenin değerlendirileceği referans ölçütü oluşturur.

<!--en:d1600935-->
Temel teorem bize gerçekte $\int_0^2f=G(2)-G(0)$ eşitliğinden fazlasını söyler: $F(x)$ birikimli alan fonksiyonu her $x$ noktasında $G(x)-G(0)$ farkına eşit olmalıdır. $F$ fonksiyonunu $[0,2]$ boyunca birikimli bir sol toplam olarak hesaplayıp her ızgara noktasında $G(x)-G(0)$ ile karşılaştırarak bunu doğrulayalım. İki büyüklük makine hassasiyetinde örtüşmeyecektir; çünkü $[0,x]$ üzerindeki sol toplam $\tfrac\epsilon2\bigl(f(0)-f(x)\bigr)$ yanlılığını taşır. Bu yanlılık $f$ fonksiyonunun tepe yaptığı yerde, yani $f(1)=\tfrac12$ olan $x=1$ noktasında en büyüktür; dolayısıyla aralık boyunca en büyük uyuşmazlık $\tfrac\epsilon4$ olmalıdır.

<!--en:771398f4-->
Her dilim genişliğinde en büyük uyuşmazlık tam öngörüldüğü gibi $\tfrac\epsilon4$ çıkar. Birikimli toplam yalnızca $x=2$ sağ uç noktasında değil, tüm aralık boyunca ters türevi izler.

<!--en:8e74dd3a-->
### Genelleştirilmiş İntegraller

<!--en:6eadbc44-->
Normal, üstel ve daha pek çok olasılık yoğunluğu sınırsız tanım kümeleri üzerinde yaşarken, :eqref:`eq_mdl-riemann` integralleri yalnızca sonlu bir $[a,b]$ aralığı üzerinde tanımlar. Tanımı, onu kurduğumuz yolla, yani limit alarak genişletiriz. $[a,\infty)$ üzerindeki **genelleştirilmiş integral** şöyledir:

<!--en:5dc23f38-->
yani büyük $b$ limitinde $b$ noktasına kadar biriken alandır. Bu limit mevcut ve sonluysa integral *yakınsar*; aksi halde *ıraksar*. Tüm gerçel doğru üzerinde integral almak için $\int_{-\infty}^\infty f\,dx$ ifadesini uygun herhangi bir noktadan iki tek taraflı genelleştirilmiş integrale ayırırız ve *her ikisinin de* birbirinden bağımsız olarak yakınsaması gerekir. Simetrik bir limit yeterli değildir: her $b$ için $\int_{-b}^b x\,dx=0$ olduğu halde $\int_0^\infty x\,dx=\infty$ olduğundan $\int_{-\infty}^\infty
x\,dx$ integrali mevcut değildir.

<!--en:9cf0fe3f-->
$x^{-s}$ kuvvet yasası ($s>0$ üssüyle), bir kuyruğun sonlu bir alan sınırlayacak kadar hızlı sönümlenip sönümlenmediğine karar vermek için standart ölçüttür. $[1,b]$ üzerinde hesaplama kuralını uygulayıp $b\to\infty$ limitini aldığımızda şunu elde ederiz:

<!--en:32554d86-->
($s=1$ değerinde ifade $0/0$ görünümündedir; belirli integral $\log b$ olup formülün $s\to 1$ limitidir ve $b\to\infty$ iken ıraksar.) Böylece $\int_1^\infty x^{-2}\,dx=1$ iken $\int_1^\infty x^{-1}\,dx=\infty$ çıkar: sonlu alan ile sonsuz alanı ayıran sınır çizgisi tam $s=1$ noktasındadır.

<!--en:e894816c-->
Kuvvet yasaları en tipik **ağır kuyruklu** dağılımlardır (:numref:`sec_mdl-random_variables` ağır kuyrukların ortalamaları nasıl etkilediğini de inceler). Kuyruğu $p(x)\propto x^{-s}$ biçiminde azalan bir yoğunlukta normalleştirme sabiti ancak $s>1$ iken sonludur; aynı ölçüt $x\cdot x^{-s}=x^{1-s}$ çarpımına uygulandığında sınanan ortalama ise ancak $s>2$ iken sonludur.

<!--en:f39f6695-->
Aynı limit alma düzeneği bir uç noktada patlayan integrantları da ele alır: $\int_0^1 f\,dx=\lim_{a\to0^+}\int_a^1 f\,dx$. $x^{-s}$ kuvvet yasası için koşul tersine döner:

<!--en:702f2a49-->
$s\ge1$ içinse integral ıraksar. Örneğin $s=\tfrac12$ değerinde $x^{-1/2}$ fonksiyonu $0$ noktasında sonsuza fırlar, buna karşın altındaki alan yalnızca $2$ kadardır. Sonsuz yakınında bir kuvvet yasasının sonlu alana sahip olması için $1/x$ hızından daha hızlı düşmesi, sıfır yakınında ise $1/x$ hızından daha yavaş büyümesi gerekir.

<!--en:b26a8fb9-->
Bir genelleştirilmiş integrali sayısal olarak yaklaşık hesapladığımızda devreye birbirinden ayrı iki hata girer: tanım kümesini sonlu bir $b$ noktasında keseriz ve sonlu $\epsilon$ genişlikli dilimleri toplarız. $\int_0^\infty e^{-x}\,dx = 1$ için bu iki hatayı birbirinden ayırabiliriz. Aşağıda ($-e^{-x}$ ters türevinden gelen) $\int_0^b e^{-x}\,dx = 1-e^{-b}$ tam kısmi integralini $\epsilon = 10^{-3}$ adım genişlikli sol toplamın yanında yazdırıyoruz.

<!--en:c1435161-->
Tam kısmi integraller hızla $1$'e yakınsar: $b$ noktasında durmaktan kaynaklanan *kesme hatası* $e^{-b}$ olup daha $b=20$ değerinde virgülden sonraki altıncı basamağın altına iner. Buna karşılık sol toplamlar $1$ yerine $1.0005$ yakınında sabitlenir. Bu kalıntı *ayrıklaştırma hatasıdır*, yani $\tfrac{\epsilon}{2}\bigl(f(0)-f(b)\bigr)\to\tfrac{\epsilon}{2}=0.0005$ sol kural yanlılığımızdır. Başat mertebede iki hata doğrudan toplanır: $b$ sınırını büyütmek kesme hatasını, $\epsilon$ genişliğini küçültmek ise ayrıklaştırma hatasını ortadan kaldırır.

<!--en:4c957a4a-->
### Kısmi İntegral

<!--en:6b0f29d6-->
Hesaplama kuralı üzerinden okunan her türev alma kuralı eşleşen bir integral kuralı üretir. Çarpım kuralı kısmi integrale dönüşür.

<!--en:27a6f6bf-->
$[a,b]$ üzerinde sürekli türevlenebilir $u$ ve $v$ fonksiyonları için,

<!--en:ad961390-->
burada $[\,h(x)\,]_a^b$ gösterimi $h(b)-h(a)$ farkının kısaltmasıdır. İspatı tek satır sürer: çarpım kuralı gereği $uv$ çarpımı $u'v + uv'$ toplamının bir ters türevidir; dolayısıyla :eqref:`eq_mdl-ftc-eval` bağıntısı $\int_a^b (u'v + uv')\,dx = [\,u(x)v(x)\,]_a^b$ verir ve her iki taraftan $\int_a^b u'v\,dx$ çıkarıldığında :eqref:`eq_mdl-parts` elde edilir.

<!--en:7e7f1d5d-->
Bu formülün yaptığı iş, bir sınır terimi bedeli karşılığında türevi bir çarpandan diğerine aktarmaktır. Yeni $u'v$ integrantı $uv'$ integrantından daha yalın olduğu her durumda bu aktarım kazanç sağlar. $u(x)=x$ ve $v'(x)=e^{-x}$ seçip ($u'=1$ ve $v=-e^{-x}$ olur) $[0,b]$ üzerinde :eqref:`eq_mdl-parts` bağıntısını uygulayarak $b\to\infty$ limitine geçtiğimizde şunu buluruz:

<!--en:818d9f3f-->
Her iki uç noktada $x e^{-x}\to 0$ olduğundan sınır terimi yok olur ve geriye az önce hesapladığımız genelleştirilmiş integral kalır. Bu integral üstel dağılımın ortalamasıdır (:numref:`sec_mdl-distributions`).

<!--en:7d820ae9-->
Beklentiler çarpımların integralleri olduğundan, olasılık ve makine öğrenmesinde sıkça başvurulan bir teknik türevi analitik olarak zor bir çarpandan alıp kolay işlenebilir bir çarpana kaydırmaktır. Çan eğrisi bu tekniği en duru haliyle sergiler. $w'(z)=-z\,w(z)$ bağıntısını sağlayan normalleştirilmemiş $w(z)=e^{-z^2/2}$ çan ağırlığını ele alalım. $g$, $z\to\pm\infty$ iken $g(z)w(z)\to0$ koşulunu sağlayan sürekli türevlenebilir bir fonksiyon olsun ve aşağıdaki iki integralin yakınsadığını varsayalım. $[-a,b]$ üzerinde kısmi integral alıp ardından ayrı ayrı $a\to\infty$ ve $b\to\infty$ limitlerine geçildiğinde şu sonuç çıkar:

<!--en:49d13c7a-->
Çan ağırlığı altında $z$ ile çarpmak, $g$ fonksiyonunun türevini almakla aynı etkiyi yaratır. Her iki varsayım da tüm $g$ polinomları için sağlanır. $g(z)=z$ seçimi $\int z^2 w\,dz=\int w\,dz$ verir: normalleştirme sabiti $\int w\,dz$ kaç çıkarsa çıksın (:eqref:`eq_mdl-normal-normalizer` içinde bunun $\sqrt{2\pi}$ olduğunu göstereceğiz) çan ağırlığı altında $z^2$ ortalaması $1$'dir. $g(z)=z^3$ seçimi $\int z^4 w\,dz=3\int z^2 w\,dz=3\int w\,dz$ verir; yani $z^4$ ortalaması $3$ olur. $w$ ağırlığı $p=w/\sqrt{2\pi}$ standart normal yoğunluğuna normalleştirildiğinde bu bağıntı, standart normal dağılım için Stein özdeşliği olarak bilinen $\mathbb{E}[g'(Z)]=\mathbb{E}[Z\,g(Z)]$ eşitliğine dönüşür. Türevi bilinmeyen bir çarpandan bilinen bir çarpana aktarmak, skor eşleştirmenin de (:numref:`sec_mdl-score-matching-diffusion-flow`, :cite:`Hyvarinen.2005`) ardındaki kilit adımdır. $\mathbb{R}^d$ uzayında buna karşılık gelen kural tek boyutlu türev yerine ıraksamayı taşır; :numref:`sec_mdl-dyn-vector-calculus` ıraksamayı, Laplace operatörünü ve bu çok değişkenli özdeşliği ilk kez ihtiyaç duyuldukları yerde tanıtır.

<!--en:de0b02a1-->
### Değişken Değiştirme

<!--en:abb50eeb-->
Zincir kuralını hesaplama kuralı üzerinden tersten okumak değişken değiştirme (yerine koyma) kuralını üretir. $u$ fonksiyonunun $[a,b]$ üzerinde sürekli türevlenebilir ve $f$ fonksiyonunun $u([a,b])$ görüntüsünü kapsayan bir aralıkta sürekli olup $G$ ters türevine sahip olduğunu varsayalım. Zincir kuralıyla $(G\circ u)'(x)=f(u(x))\,u'(x)$ olduğundan,

<!--en:b05fe747-->
Sağdan sola okunduğunda bu ifade **değişken değiştirme formülüdür**:

<!--en:ae4e6292-->
Sözlü olarak, integrantı yerel germe çarpanı $du/dx$ ile çarptığımız sürece $y$ üzerinden alınan bir integral $x$ üzerinden bir integral olarak yeniden yazılabilir. Üstelik $u$ fonksiyonunun monoton olması bile gerekmez.

<!--en:3389df6d-->
Tek bir ince dilim bu germe çarpanını tüm açıklığıyla gösterir. $[a,b]$ aralığını $\epsilon$ genişlikli dilimlere bölelim. $u$ dönüşümü, $x$ noktasındaki dilimi $y=u(x)$ konumunda yaklaşık $\epsilon\,u'(x)$ genişlikli bir dilime taşır; burada eğrinin yüksekliği $f(y)=f(u(x))$ değerindedir. Dolayısıyla dilimin alanı $f(u(x))\,u'(x)\,\epsilon$ olur ve $x$ üzerinden alınan integralin topladığı nicelik tam olarak budur (:numref:`fig_mdl-rect-transform`).

<!--en:6d9d886b-->
![$y=u(x)$ değişken değiştirmesi altında ince bir şerit. Solda $x$ tarafı (formülün sağ yanı): $x$ noktasında $\epsilon$ genişlikli ve $f(u(x))$ yükseklikli şerit. Sağda $y$ tarafı: aynı yükseklikte ve $\epsilon\,u'(x)$ genişliğindeki görüntüsü. İki alanı eşitlemek $du/dx$ çarpanını gerektirir.](../img/mdl-cal-rect-trans.svg)

<!--en:f8f236fc-->
Uygulamada değişken değiştirme, bir integrantın içindeki $f(u(x))\,u'(x)$ kalıbını fark ederek çalışır. $\int_0^1 x\,e^{-x^2}\,dx$ integralinde $u'(x)=2x$ olacak biçimde $u(x)=x^2$ koyalım: integrant $\tfrac12 e^{-u(x)}u'(x)$ biçimini alır ve

<!--en:a7c9b2bc-->
Burada $x$ çarpanı, değişken değiştirmenin ihtiyaç duyduğu $u'(x)$ türevini sağladı. O $x$ çarpanını kaldırırsak elimizde ilkel fonksiyonlarla yazılabilecek bir ters türevi bulunmayan ve çan eğrisinin $1/\sqrt{2\pi}$ normalleştirme sabitinin ardındaki integral olan $\int e^{-x^2}\,dx$ kalır. Bunu :eqref:`eq_mdl-gaussian-integral` içinde hesaplamak için iki boyuta geçip kutupsal koordinatlara dönerek eksik çarpanı elde edeceğiz.

<!--en:ba1369f1-->
## Çok Katlı İntegraller

<!--en:8734f6e5-->
Bu noktadan itibaren her ikisi de :cite:`Folland.1999` kaynağından alınan iki standart teoremi ispatsız kullanacağız: Fubini teoremi ve çok değişkenli değişken değiştirme formülü.

<!--en:09f7dd6b-->
### İki Katlı İntegraller ve Fubini Teoremi

<!--en:ee8a7b57-->
$\int e^{-x^2}\,dx$ integraline giden rotamız iki boyuttan geçtiğinden, önce integrali aralıklardan düzlem bölgelerine genişletiriz. $[-2,2]^2$ karesi üzerinde taban düzleminin üstünde bir hacim sınırlayan iki boyutlu $f(x,y)=e^{-x^2-y^2}$ çan yüzeyini ele alalım. Bu hacmi tıpkı alanları yaklaşık hesapladığımız gibi yaklaşıklarız: tabanı $\epsilon\times\epsilon$ karelerle döşer, her karenin üzerine $f$ yüksekliğinde bir sütun diker ve sütun hacimlerini toplarız (:numref:`fig_mdl-bell-surface`). Bir $R=[a,b]\times[c,d]$ dikdörtgeni üzerindeki bir $f$ fonksiyonu için $\epsilon\to0$ iken bu kutu toplamlarının limiti, yüzeyin altındaki işaretli hacim olan $\iint_R f(x,y)\,dx\,dy$ **iki katlı integralidir**.

<!--en:499ce3ba-->
![$[-2,2]^2$ karesi üzerindeki $z=e^{-x^2-y^2}$ çan yüzeyi. Tabanı $\epsilon\times\epsilon$ karelerle ($\epsilon=0.5$) döşeyip her birinin üzerine $f$ yüksekliğinde bir kutu yerleştirmek yüzeyin altındaki hacmi yaklaşıklar; sabit bir $x$ değerinde vurgulanan kutu sütunu Fubini teoremindeki tek bir iç toplama karşılık gelir.](../img/mdl-cal-bell-surface.svg)

<!--en:6d0f838b-->
Tek boyutlu araçlarımızı kullanarak böyle bir hacmi nasıl hesaplayabiliriz? Her sonlu toplam istediğimiz herhangi bir sırayla toplanabilir. Izgara karelerini $x$ boyunca $i$ ve $y$ boyunca $j$ ile indisleyerek kutuları sütun sütun toplayabiliriz (:numref:`fig_mdl-sum-order`):

<!--en:3a56b328-->
İçteki toplam, yüzeyin $x=a+\epsilon i$ konumundaki kesit alanı olan $\int_c^d f(a+\epsilon i,y)\,dy$ integralinin sol uç nokta yaklaşıklamasıdır (:numref:`fig_mdl-bell-surface` içinde vurgulanan sütun); dıştaki toplam ise bu dilim alanının $x$ boyunca integralini alır.

<!--en:e74d833f-->
![Köşesi $(a,c)$ olan, $x$ boyunca $i$ ve $y$ boyunca $j$ ile indislenen $\epsilon\times\epsilon$ hücreli bir ızgaranın toplanması. (1) Her sütunu sabit $i$ değerinde $j$ üzerinden toplayın. (2) Sütun toplamlarını soldan sağa doğru ekleyin. Sonlu bir toplamın sırasını değiştirmek sonucu etkilemez; bu ayrık olgu tekrarlı integralin temelini oluşturur.](../img/mdl-cal-sum-order.svg)

<!--en:30e9bdcd-->
Sonlu bir ızgara toplamının sırasını değiştirmek temel bir işlemdir, ancak bu eşitliğin $\epsilon\to0$ limitinde de korunduğunu güvence altına almak bir teorem ve bir koşul gerektirir. **Fubini teoremi**, $f$ fonksiyonunun $R$ üzerinde **mutlak integrallenebilir** olması, yani $\iint_R|f(x,y)|\,dx\,dy<\infty$ koşulunu sağlaması durumunda iki katlı integralin her iki tekrarlı integrale de eşit olduğunu söyler:

<!--en:efd8535c-->
Geometrik terimlerle ifade edersek bir hacim her iki yönde de dilim dilim hesaplanabilir. $f\ge0$ olduğunda aynı eşitlik hiçbir integrallenebilirlik kontrolüne gerek kalmadan geçerlidir ve üç tarafın da $+\infty$ olmasına izin verir (Tonelli teoremi). Dolayısıyla olasılık yoğunlukları, karesel kayıplar ve negatif olmayan diğer integrantlar hiçbir ön doğrulama gerektirmez; ancak işaret değiştiren bir integrantta önce $\iint|f|<\infty$ koşulunu kontrol etmemiz şarttır. Bir bileşik yoğunluktan bir değişkeni marjinalleştirdiğimiz ya da bir beklentiyle başka bir integralin sırasını değiştirdiğimiz her yerde Fubini teoremi iş başındadır.

<!--en:aaaf16c2-->
En yaygın özel durum $f(x,y)=g(x)h(y)$ biçimindeki çarpım integrantıdır. $g(x)$ çarpanı $y$ değişkenine göre sabit olduğundan içteki integralin doğrudan dışına çıkar, yani $\int_c^d g(x)h(y)\,dy=g(x)\int_c^d h(y)\,dy$ olur ve geriye şu ifade kalır:

<!--en:94765d32-->
Çarpım biçimindeki bir integrant çarpan çarpan integrallenir. En önemli nokta, iki boyutlu çan yüzeyinin $e^{-x^2-y^2}=e^{-x^2}e^{-y^2}$ biçiminde tam olarak bu yolla çarpanlarına ayrılmasıdır; aşağıda Gauss integralini hesaplayışımız bu gözleme dayanır.

<!--en:662d6769-->
Mutlak integrallenebilirlik varsayımı salt bir formalite değildir. $[0,1]^2$ üzerinde $f(x,y)=(x^2-y^2)/(x^2+y^2)^2$ fonksiyonunu düşünelim. Kısa bir türev hesabı $\partial_y\bigl(y/(x^2+y^2)\bigr)=f(x,y)$ olduğunu gösterir; dolayısıyla hesaplama kuralı $x>0$ için $\int_0^1 f(x,y)\,dy=\frac1{1+x^2}$ verir ve $x$ üzerinden integral alındığında $\int_0^1\frac{dx}{1+x^2}=\arctan 1=\frac\pi4$ bulunur. Oysa $f(x,y)=-f(y,x)$ olduğundan ters sırayla integral almak $-\frac\pi4$ sonucunu üretir. İki sıranın uyuşmamasının nedeni $\iint|f|=\infty$ olmasıdır: orijin yakınında $|f|$ uzaklığın karesinin tersi hızında büyür ve toplam hacmi ıraksar.

<!--en:2242680f-->
$D$ tanım kümesi bir dikdörtgen olmadığında $\int_D f(\mathbf x)\,d\mathbf x$ integrali *sıfırla genişletme* yoluyla tanımlanır: $D$ dışında $f$ fonksiyonunu $0$ değerine eşitler ve $D$ bölgesini kapsayan herhangi bir dikdörtgen üzerinde integral alırız.

<!--en:58d9221d-->
### Çok Boyutta Değişken Değiştirme

<!--en:5ead0ade-->
Tek boyutlu $du/dx$ germe çarpanı yüksek boyutlara doğal biçimde genelleşir ve doğrusal dönüşümler bunun alması gereken biçimi şimdiden gösterir. Doğrusal bir dönüşüm her alanı veya hacmi kendi determinantının mutlak değeri oranında ölçekler (:numref:`sec_mdl-linear-maps`), determinantın işareti ise yalnızca yönelimi izler. Örneğin $a,b>0$ için determinantı $ab$ olan $\boldsymbol\phi(u,v)=(au,bv)$ dönüşümü ($\pi$ alanlı) birim diski $x^2/a^2+y^2/b^2\le1$ elipsine gerer; bu nedenle elipsin alanı $\pi ab$ olur.

<!--en:5cd0035a-->
Yerel olarak düzgün ve doğrusal olmayan bir dönüşüm doğrusal görünür ve doğrusal yaklaşıklama görevini kendi Jacobi matrisi üstlenir; hacim ölçekleme çarpanı yalnızca noktadan noktaya değişir. $\Omega\subseteq\mathbb{R}^n$ açık bir küme ve $\boldsymbol{\phi}:\Omega\to\mathbb{R}^n$ kendi görüntüsü üzerine bir **$C^1$-difeomorfizma** olsun: başka bir deyişle $\boldsymbol{\phi}$ sürekli türevlenebilir ve bire birdir, ayrıca (:numref:`sec_mdl-matrix-calculus` içindeki kısmi türevler matrisi olan) $\mathbf J_{\boldsymbol\phi}$ Jacobi matrisi $\Omega$ üzerinde her yerde $\det\mathbf J_{\boldsymbol\phi}(\mathbf{x})\neq 0$ koşulunu sağlar. Bire birlik dönüşümün uzayı kendi üzerine katlamasını, sıfırdan farklı determinant ise bir bölgeyi daha düşük bir boyuta yassıltmasını engeller. Bu koşullar altında mutlak integrallenebilir her $f$ için,

<!--en:584659ed-->
$\mathbf x$ noktasındaki $d\mathbf x$ hacimli sonsuz küçük bir küp, $\mathbf y=\boldsymbol\phi(\mathbf x)$ noktasında $|\det\mathbf J_{\boldsymbol\phi}(\mathbf x)|\,d\mathbf x$ hacimli sonsuz küçük bir paralelkenar prizmaya eşlenir ve Jacobi determinantı bu yerel bozulmayı telafi edecek biçimde integrantı düzeltir. :numref:`fig_mdl-cov-jacobian` bir ve iki boyutlu resimleri yan yana koyar.

<!--en:6c4f198b-->
![Sol: tek boyutlu değişken değiştirme $\epsilon$ uzunluklu bir doğru parçasını $u'(x)$ oranında ölçekler. Sağ: iki boyutta doğrusal bir $\boldsymbol\phi$ dönüşümü birim kareyi alanı $|\det\mathbf J_{\boldsymbol\phi}|$ hacim çarpanına eşit bir paralelkenara gönderir.](../img/mdl-cal-cov-jacobian.svg)

<!--en:df3cacee-->
:eqref:`eq_mdl-change_var_nd` bağıntısı neden $\det\mathbf J_{\boldsymbol\phi}$ yerine $|\det\mathbf J_{\boldsymbol\phi}|$ mutlak değerini taşır? Çünkü sol taraf sıralı uç noktalar arasında değil, yönlendirilmemiş bir küme üzerinde integral alır. Tek boyutta işareti sınırların sırası taşır: $u$ azalan bir fonksiyonsa $u'<0$ iken :eqref:`eq_mdl-change_var` içindeki sınırlar da ters yönde dizilir; böylece iki eksi işareti birbirini götürür ve eşdeğer olarak görüntü aralığı üzerinde $|u'|$ ile integral alabiliriz. $\mathbb R^n$ içindeki bölgelerin doğal bir sıralaması olmadığından yalnızca bu işaretsiz biçim yüksek boyutlara genelleşir.

<!--en:040fad8b-->
$f$ bir olasılık yoğunluğu olduğunda :eqref:`eq_mdl-change_var_nd` bize düzgün ve tersinir bir dönüşüm altında bir yoğunluğun nasıl dönüştüğünü söyler; normalleştirici bir akışın kendi çıktısının yoğunluğunu hesaplama biçimi tam olarak budur (:numref:`sec_mdl-joint-distributions`).

<!--en:b84cc57e-->
### Gauss İntegrali

<!--en:5186e4a4-->
Çan eğrisinin $1/\sqrt{2\pi}$ normalleştirme sabiti tek boyutlu $\int_{-\infty}^\infty e^{-x^2}\,dx$ integralinden gelir. Burada temel teorem bize kapalı bir biçim veremez: $e^{-x^2}$ sürekli olduğundan bir ters türev elbette mevcuttur ama ilkel fonksiyonlar cinsinden yazılamayan büsbütün yeni bir fonksiyondur. Şaşırtıcı biçimde, iki boyuttan geçen küçük bir dolambaçla tüm gerçel doğru üzerindeki integral yine de kapalı biçimde hesaplanabilir. İspat üç adımdan oluşur ve bölümün en zarif hesabıdır. (Normalleştirilmiş haliyle söz konusu ters türev, birazdan ispatlayacağımız sonuç gereği $x\to\infty$ iken $1$'e giden $\operatorname{erf}(x)=\frac2{\sqrt\pi}\int_0^x
e^{-t^2}\,dt$ **hata fonksiyonudur**; standart kütüphaneler bunu `math.erf` adıyla sunar.)

<!--en:33d9b2c8-->
**I. Karesini alma ve çarpanlara ayırma.** $[-b,b]^2$ karesi üzerinde :eqref:`eq_mdl-fubini-product` çarpım kuralı $\iint_{[-b,b]^2}e^{-x^2-y^2}\,dx\,dy=\bigl(\int_{-b}^b e^{-x^2}\,dx\bigr)^2$ eşitliğini verir. Her iki tarafta $b\to\infty$ limitine geçildiğinde şunu elde ederiz:

<!--en:bc724c0e-->
Tek boyutlu integralimizin karesi iki boyutlu çan yüzeyinin altındaki hacimden başka bir şey değildir ve bu yüzey orijin etrafında dönel simetriktir.

<!--en:fcdfe0e2-->
**II. Kutupsal koordinatlar.** Dönel simetri, dönüşümün bire bir olduğu $\Omega=(0,\infty)\times(0,2\pi)$ açık kümesi üzerinde $\boldsymbol{\phi}(r,\theta)=(r\cos\theta, r\sin\theta)$ kutupsal koordinatlarına geçmeyi doğal kılar. Dönüşümün Jacobi determinantı şöyledir:

<!--en:e5f62053-->
Geometrik olarak radyal kenarı $dr$ ve yay uzunluğu $r\,d\theta$ olan bir kutupsal hücrenin alanı yaklaşık $r\,dr\,d\theta$ kadardır (:numref:`fig_mdl-polar-cell`); bu da orijinden uzaktaki hücrelerin daha geniş olduğu gerçeğini yansıtır. İşin kilit noktası, gelen bu $r$ çarpanının $\int_0^1 x\,e^{-x^2}\,dx$ değişken değiştirme örneğimizdeki eksik $x$ çarpanını sağlamasıdır.

<!--en:6f513685-->
![Bir hücresi taranmış kutupsal ızgara: radyal kenar $dr$ ve yay kenarı $r\,d\theta$ olup yaklaşık $r\,dr\,d\theta$ alanı verir. Kutupsal koordinatlara geçmek integrantı $|\det\mathbf J_{\boldsymbol\phi}|=r$ ile çarpar.](../img/mdl-cal-polar-cell.svg)

<!--en:22ad8e1d-->
**III. İntegral alma.** :eqref:`eq_mdl-change_var_nd` formülünü uygulayıp $r e^{-r^2}$ çarpımının $-\tfrac12 e^{-r^2}$ ters türevini kullandığımızda şu sonuca ulaşırız:

<!--en:5952535a-->
:eqref:`eq_mdl-gauss-square` ifadesinin pozitif karekökünü aldığımızda,

<!--en:d9296166-->
Böylece $e^{-x^2}$ altındaki toplam alan $\sqrt\pi\approx 1.7725$ olarak bulunur.

<!--en:678379d4-->
Üç teknik ayrıntı bu ispatı tam anlamıyla titiz kılar. Birincisi, integrant negatif olmadığından genişleyen kareler üzerindeki integraller ile genişleyen diskler üzerindeki integraller aynı limite yakınsar: her disk bir karenin içine, her kare de bir diskin içine sığdığından büyüyen bölgenin şekli sonucu etkilemez. İkincisi, kutupsal dönüşüm negatif olmayan $\theta=0$ ışınını dışarıda bırakır; ancak bu ışının alanı sıfırdır ve integrale hiçbir katkısı yoktur. Üçüncüsü, değişken değiştirmeyi integrantın sınırlı ve sürekli olduğu $(0,b)\times(0,2\pi)$ sınırlı dikdörtgenleri üzerinde uygular ve $b\to\infty$ limitini bundan sonra alırız.

<!--en:f5bd54cd-->
Standart normal dağılımın normalleştirme sabiti artık tek bir değişken değiştirmeyle hemen çıkar. :eqref:`eq_mdl-change_var` içinde $z=\sqrt2\,x$ koyduğumuzda şunu buluruz:

<!--en:5177a623-->
$e^{-z^2/2}$ çan eğrisini $\sqrt{2\pi}\approx 2.5066$ sabitine bölmek toplam alanını $1$'e ölçekler; standart normal yoğunluktaki sabit tam olarak buradan gelir.

<!--en:f6e8e65f-->
I. adımı sayısal olarak da kontrol edelim: genişleyen $[-b,b]^2$ kareleri gerçekten tüm düzlemi tüketip $\pi$ sayısına yakınsıyor mu? Aşağıdaki kod $\epsilon=0.01$ çözünürlüğünde $[-b,b]^2$ üzerindeki iki boyutlu ızgara toplamını, $\bigl(\int_{-b}^b e^{-x^2}\,dx\bigr)^2=\pi\operatorname{erf}(b)^2$ tam kare hacmi ve $\pi$ limit değeriyle yan yana hesaplar.

<!--en:a54b9382-->
Izgara toplamları $\pi\operatorname{erf}(b)^2$ değerini yakından izleyerek $\pi$ limitine tırmanır; daha $b=3$ değerinde karenin dışında kalan hacim yalnızca $10^{-4}$ dolayındadır. $\epsilon=0.01$ adımında dört ve daha fazla ondalık basamağa varan bu uyumun yalın bir açıklaması vardır: simetrik bir aralık üzerindeki çift bir integrantta sol kuralın birinci mertebeden $\tfrac\epsilon2\bigl(f(-b)-f(b)\bigr)$ yanlılığı özdeş olarak sıfırlanır.

<!--en:62dbbb81-->
Artık $P(-1\le Z\le1)\approx0.68$ standart normal olasılığını da hesaplayabiliriz. $z=\sqrt2\,t$ dönüşümü $p(z)=e^{-z^2/2}/\sqrt{2\pi}$ altındaki alanı hata fonksiyonuna çevirir:

<!--en:90ddfaba-->
Çan eğrisi hakkında sorduğumuz her iki soru da böylece yanıtlanmış olur ve $p(0)\approx 0.40$ iken $P(Z=0)=0$ olmasının yarattığı görünürdeki paradoks ortadan kalkar: yoğunluk birim uzunluk başına olasılığı ölçer, tek bir nokta ise uzunluğu sıfır olan bir aralıktır.

<!--en:2db71535-->
Girişteki tek bir soru açıkta kalır. Rastgele örnekleme yoluyla bir model eğitmek, yoğunluğun bir parametresi hareket ettiğinde bu türden bir alanın nasıl değiştiğini bilmeyi gerektirir; bunun için de bir integralin türevini almamız gerekir.

<!--en:30ac03ff-->
## Özet

<!--en:c5d3a035-->
Belirli integral ince dilimlerin toplamlarının limitidir ve bir eğrinin altındaki işaretli alanı ölçer. Kalkülüsün temel teoremi bu limiti ters türev bulmayla değiştirir: birikimli alan fonksiyonu $F'=f$ bağıntısını sağladığından herhangi bir $G$ ters türevi $\int_a^b f\,dx=G(b)-G(a)$ değerini verir. Kısmi integral ve değişken değiştirme, çarpım ve zincir kurallarının tersten okunuşudur. Çok boyutta Fubini teoremi hacim integrallerini tekrarlı tek boyutlu integrallere indirger ve değişken değiştirmenin germe çarpanı yerel hacim bozulmasını ölçen $|\det\mathbf J_{\boldsymbol\phi}|$ büyüklüğüne dönüşür; bu araçlar kutupsal koordinatlarla birleştirildiğinde $\int_{-\infty}^\infty e^{-x^2}\,dx=\sqrt\pi$ sonucunu ve standart normal dağılımın $\sqrt{2\pi}$ normalleştirme sabitini verir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:70d37b4c-->
1. **Birikimli alanlar olarak aktivasyonlar.** $H$, $t>0$ için $H(t)=1$ ve $t\le 0$ için $H(t)=0$ olan birim basamak fonksiyonu olsun. $\phi(t)=e^{-t^2/2}/\sqrt{2\pi}$ standart Gauss yoğunluğunu ve $\Phi(x)=\int_{-\infty}^x \phi(t)\,dt$ onun dağılım fonksiyonunu göstersin.
    1. $\int_{-\infty}^{x} H(t)\,dt=\mathrm{ReLU}(x)$ olduğunu gösterin. :eqref:`eq_mdl-ftc` temel teoreminin hangi varsayımı $x=0$ noktasında bozulur? İntegralin bu noktadaki tek taraflı türevleri kaçtır?
    1. $\Phi'=\phi$ sonucuna varmak için $\Phi(x)=\Phi(0)+\int_0^x \phi(t)\,dt$ yazın. Ardından $t=\sqrt2\,s$ değişken değiştirmesiyle $\Phi(x)=\tfrac12\bigl(1+\operatorname{erf}(x/\sqrt2)\bigr)$ olduğunu gösterin.
    1. :numref:`sec_mlp` içindeki GELU aktivasyonu $x\Phi(x)$ olarak tanımlanır. Türevini bulun, türevin en büyük ve en küçük olduğu noktaları belirleyin ve `math.erf` kullanarak bu noktalardaki değerini hesaplayın. GELU eğimi hangi aralıkta yer alır ve bu aralık ReLU fonksiyonunun $0$ ve $1$ eğimleriyle nasıl karşılaştırılır?
   :exlabel:`ex_mdl-integral-calculus-activation-areas`

<!--en:06b2d838-->
1. **Ağır kuyruklar.** $\alpha>0$ kuyruk indisli *Pareto yoğunluğu*, $x\ge 1$ için $p(x)=\alpha x^{-\alpha-1}$ ve diğer yerlerde $p(x)=0$ olarak tanımlanır. *Cauchy yoğunluğu* ise $\mathbb R$ üzerinde $p(x)=\tfrac{1}{\pi(1+x^2)}$ biçimindedir.
    1. Pareto yoğunluğunun her $\alpha>0$ için normalleştirilmiş olduğunu gösterin. Hangi $\alpha$ değerleri için $\mathbb{E}[X]$ ve $\mathbb{E}[X^2]$ sonludur? Sonlu olduğu yerde $\mathbb{E}[X]$ beklentisini hesaplayın.
    1. $\tfrac{1}{1+x^2}$ fonksiyonunun $\arctan x$ ters türevini kullanarak Cauchy yoğunluğunun normalleştirilmiş olduğunu gösterin.
    1. Cauchy yoğunluğu ve her $b>0$ için $\int_{-b}^{b} x\,p(x)\,dx=0$ olduğunu gösterin. Buna karşın :eqref:`eq_mdl-improper` ardından gelen $\int_{-\infty}^{\infty}$ tanımı altında Cauchy yoğunluğunun neden bir ortalaması yoktur? $\int_0^b x\,p(x)\,dx$ integrali $b$ ile ne kadar hızlı büyür?
   :exlabel:`ex_mdl-integral-calculus-heavy-tails`

<!--en:2abfc861-->
1. **Kısmi integralle Gama fonksiyonu.** *Gama fonksiyonu* $\Gamma(t)=\int_0^\infty u^{t-1}e^{-u}\,du$ olarak tanımlanır. $t<1$ için integrant $u=0$ noktasında sınırsızdır ve $0$ yakınındaki integral :numref:`subsec_mdl-improper-integrals` içinde olduğu gibi $\int_0^1=\lim_{a\to 0^+}\int_a^1$ limitiyle tanımlanır.
    1. İntegral hangi $t$ değerleri için $u=0$ yakınında yakınsar? Bu koşulu :numref:`subsec_mdl-improper-integrals` içindeki $\int_0^1x^{-s}\,dx$ testiyle karşılaştırın.
    1. Genel bir $t>0$ için :eqref:`eq_mdl-parts` ile verilen kısmi integral kuralını uygulayarak $\Gamma(t+1)=t\,\Gamma(t)$ olduğunu gösterin ve her $n\ge 0$ tam sayısı için $\Gamma(n+1)=n!$ sonucuna varın. Akıl yürütme $t>0$ koşulunu nerede kullanır? Bu sonucu kullanarak, ortalamasını :numref:`subsec_mdl-integration-by-parts` içinde bulduğumuz $u\ge 0$ üzerindeki $e^{-u}$ üstel yoğunluğunun varyansını hesaplayın.
    1. $u=x^2$ dönüşümünü ve :eqref:`eq_mdl-gaussian-integral` Gauss integralini kullanarak $\Gamma(\tfrac12)$ değerini hesaplayın.
    1. $d$ kez uygulanan :eqref:`eq_mdl-fubini-product` çarpım kuralı $\int_{\mathbb R^d}e^{-\|\mathbf x\|^2}\,d\mathbf x=\pi^{d/2}$ verir. Kutupsal biçimde aynı integral $S_{d-1}\int_0^\infty r^{d-1}e^{-r^2}\,dr$ olup burada $S_{d-1}$, $\mathbb R^d$ içindeki birim kürenin yüzey alanıdır. Radyal integralin $\tfrac12\Gamma(d/2)$ olduğunu gösterin ve buradan $S_{d-1}=2\pi^{d/2}/\Gamma(d/2)$ bağıntısını çıkarın. Birim yuvarın hacminin $V_d=\pi^{d/2}/\Gamma(d/2+1)$ olduğunu göstermek üzere $S_{d-1}r^{d-1}$ ifadesinin $r\in[0,1]$ üzerinde integralini alın. $d\in\{1,2,3,5,10,20\}$ için $V_d$ hacmini hesaplayın ve neden $V_d\to0$ olduğunu açıklayın. $[-1,1]^{10}$ küpü üzerinde eksen başına üç noktalı bir orta nokta ızgarasının $3^{10}$ noktası vardır; bunların kaçta kaçı birim yuvarın içine düşer ve bu durum yüksek boyutlardaki ızgaralar hakkında ne söyler?
   :exlabel:`ex_mdl-integral-calculus-gamma-function`

<!--en:f960e2d3-->
1. **İntegral sırasını değiştirme.** :eqref:`eq_mdl-fubini` Fubini teoremi, dikdörtgen olmayan bölgeler için sıfırla genişletmeyle birleştiğinde integral alma sırasını seçmemize olanak tanır.
    1. $\int_0^1\bigl(\int_y^1 e^{-x^2}\,dx\bigr)\,dy$ ifadesindeki iç integralin ilkel bir ters türevi yoktur. Üçgensel integral bölgesini taslak olarak çizin, integral sırasını tersine çevirin ve integrali kapalı biçimde hesaplayın.
    1. $X\ge 0$ rastgele değişkeni $p$ yoğunluğuna sahip olsun. $\mathbb{E}[X]=\int_0^\infty P(X>t)\,dt$ olduğunu göstermek için $\mathbb{E}[X]=\int_0^\infty x\,p(x)\,dx$ içinde $x=\int_0^x dt$ yazın ve iki integralin sırasını değiştirin. $\mathbb{E}[X]=\infty$ olduğunda bile sıra değiştirme neden geçerlidir? Formülü $x\ge 0$ üzerindeki $\lambda e^{-\lambda x}$ yoğunluğunda doğrulayın.
   :exlabel:`ex_mdl-integral-calculus-order-of-integration`

<!--en:b46b3b27-->
1. **Gauss normalleştirme sabitleri ve momentleri.** Metin, standart normal dağılımı normalleştirir ve çan ağırlığına yönelik :eqref:`eq_mdl-stein-1d` Stein özdeşliğiyle momentlerini hesaplar. $\sigma>0$ olmak üzere $p(x)=\tfrac{1}{\sqrt{2\pi\sigma^2}}\exp\bigl(-\tfrac{(x-\mu)^2}{2\sigma^2}\bigr)$ olsun.
    1. $x=\mu+\sigma z$ değişken değiştirmesini ve :eqref:`eq_mdl-normal-normalizer` bağıntısını kullanarak $p$ yoğunluğunun normalleştirilmiş olduğunu gösterin. $\tfrac{1}{\sqrt\pi}e^{-x^2}$ yoğunluğu hangi $\mu$ ve $\sigma^2$ parametrelerine sahiptir?
    1. $X$ değişkeni $p$ yoğunluğuna sahip olsun ve $g$, $x\to\pm\infty$ iken $g(x)\,p(x)\to 0$ koşulunu sağlayan sürekli türevlenebilir bir fonksiyon olsun. $p'(x)=-\tfrac{x-\mu}{\sigma^2}\,p(x)$ bağıntısını ve kısmi integrali kullanarak şu eşitliği gösterin:

       $$\mathbb{E}\bigl[(X-\mu)\,g(X)\bigr]=\sigma^2\,\mathbb{E}\bigl[g'(X)\bigr].$$

       Buradan $\mathbb{E}[(X-\mu)^2]=\sigma^2$ ve $\mathbb{E}[(X-\mu)^4]=3\sigma^4$ sonuçlarını çıkarın.
    1. $\mathbf L$ tersinir olmak üzere $\boldsymbol\Sigma=\mathbf L\mathbf L^\top$ matrisi $d\times d$ boyutlu bir kovaryans matrisi olsun. :eqref:`eq_mdl-change_var_nd` içinde $\mathbf x=\mathbf L\mathbf z$ değişken değiştirmesini ve :eqref:`eq_mdl-fubini-product` çarpım kuralını kullanarak aşağıdaki özdeşliği kanıtlayın:

       $$\int_{\mathbb R^d}\exp\bigl(-\tfrac12\mathbf x^\top\boldsymbol\Sigma^{-1}\mathbf x\bigr)\,d\mathbf x=(2\pi)^{d/2}\,(\det\boldsymbol\Sigma)^{1/2}.$$
   :exlabel:`ex_mdl-integral-calculus-gaussian-normalizers`

<!--en:f9848e28-->
[Tartışmalar](https://d2l.discourse.group/t/414)

<!--en:ef7207b9-->
[Tartışmalar](https://d2l.discourse.group/t/1092)

<!--en:575bcd2a-->
[Tartışmalar](https://d2l.discourse.group/t/1093)

<!--en:575bcd2a-2-->
[Tartışmalar](https://d2l.discourse.group/t/1093)

<!--en:27621000-->
İntegral Kalkülüsü<br>**Riemann toplamları · Kalkülüsün Temel Teoremi · genelleştirilmiş integraller · kısmi integral ve değişken değiştirme · Fubini teoremi · Jacobi determinantları · Gauss integrali**

<!--en:edca331b-->
::: {.slide title="Sürekli Olasılıklar Neden İntegral Gerektirir?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:48151c5e-->
- **Standart normal paradoksu:** $Z \sim \mathcal{N}(0, 1)$ için yoğunluk yüksekliği $p(0) \approx 0.40$ değerinde tepe yapar, buna karşın tek nokta olasılığı $P(Z = 0) = 0$ olur; yalnızca aralıklar pozitif alan taşır ($P(-1 \le Z \le 1) = \int_{-1}^1 p(z)\,dz \approx 0.683$).

<!--en:75e695cd-->
- **İki temel soru:** Ters türevler yardımıyla belirli integralleri nasıl hesaplarız ve $\int_{-\infty}^\infty e^{-z^2/2}\,dz = \sqrt{2\pi}$ eşitliği nereden gelir?

<!--en:36944eab-->
::: {.slide title="Riemann Toplamları: Alanı İnce Dikdörtgenlere Dilimleme"}

<!--en:7bf231b4-->
[Belirli İntegral]{.kicker}

<!--en:8ff882e6-->
- **$[0, 1]$ üzerinde $f(x) = x^2$ için sol uç nokta dikdörtgenleri:** $[0, 1]$ aralığını $\epsilon = 1/N$ genişlikli $N$ dilime bölmek tam kapalı biçimli toplamı verir:
  $$\sum_{i=0}^{N-1} \frac{1}{N}\left(\frac{i}{N}\right)^2 = \frac{1}{3} - \frac{1}{2N} + \frac{1}{6N^2}$$
  bu toplam $\approx \tfrac{1}{2N} = \tfrac{\epsilon}{2}$ birinci mertebe hatayla $\tfrac{1}{3}$ değerine yakınsar.

<!--en:caa36b8e-->
- **Genel Riemann integrali:** En büyük dilim genişliği $\|P\| \to 0$ iken her etiketli parçalanış toplamı $\sum_{i=1}^N f(\xi_i)(x_i - x_{i-1})$ aynı $\int_a^b f(x)\,dx$ limitine yakınsıyorsa sınırlı $f$ fonksiyonu $[a, b]$ üzerinde **Riemann anlamında integrallenebilirdir**.

<!--en:dfb5bd3a-->
::: {.slide title="Sol Toplamların Birinci Mertebeden Ayrıklaştırma Hatası"}

<!--en:2659a6a2-->
[Yakınsama Hızı]{.kicker}

<!--en:fcb33cec-->
Ortak örneğimiz olan $\int_0^2 \frac{x}{1 + x^2}\,dx = \tfrac{1}{2}\log 5 \approx 0.804719$ integralinde $\epsilon$ dilim genişliğini on kat küçültmek sol toplam hatasını da on kat azaltır:

<!--en:f234c9c0-->
**Hata neden $\tfrac{\epsilon}{2}(f(a) - f(b)) = -0.2\epsilon$ değerine eşittir:** Her sol dikdörtgenin üzerindeki $\tfrac{\epsilon^2}{2}f'(x_i)$ üçgensel fazlalıkları toplandığında $\tfrac{\epsilon}{2}\int_a^b f'(x)\,dx = \tfrac{\epsilon}{2}(f(b) - f(a))$ elde edilir.

<!--en:3780589b-->
::: {.slide title="İşaretli Alan ve İntegralin Monotonluğu"}

<!--en:0f14c9c2-->
[İntegral Özellikleri]{.kicker}

<!--en:ee3352e6-->
- **Eksenin üstünde ve altında işaretli alan:** Yatay eksenin altındaki loblar ($f(\xi_i) < 0$) Riemann toplamlarına negatif yükseklikle girer ve toplam alandan düşülür.

<!--en:e11b39e4-->
- **Yönlendirilmiş sınırlar:** Sağdan sola integral almak dilim genişliklerinin işaretini değiştirir; dolayısıyla $\int_b^a f(x)\,dx = -\int_a^b f(x)\,dx$ olur.

<!--en:ec2341a2-->
- **Monotonluk:** $[a, b]$ üzerinde her yerde $f(x) \le g(x)$ ise $f$ fonksiyonunun her etiketli toplamı $g$ toplamıyla üstten sınırlanır ve $\int_a^b f(x)\,dx \le \int_a^b g(x)\,dx$ sağlanır.

<!--en:c52ad75a-->
::: {.slide title="Aralık Toplamsallığı ve Birikimli Alan Fonksiyonu"}

<!--en:a70c85ab-->
[Birikimli Alan]{.kicker}

<!--en:af432810-->
- **Alt aralıklar üzerinde toplamsallık:** $b \in [a, c]$ noktasını içeren her parçalanış $[a, b]$ ve $[b, c]$ parçalanışlarına ayrılarak $\int_a^c f\,dx = \int_a^b f\,dx + \int_b^c f\,dx$ eşitliğini verir.

<!--en:d359362d-->
- **Birikimli alan fonksiyonu $F(x)$:** Bir $a$ taban noktasını sabitleyin ve üst uç nokta $x$'i değişken olarak ele alın:
  $$F(x) = \int_a^x f(y)\,dy$$

<!--en:64049371-->
- **Her integral $F$ değerlerinin farkıdır:** Toplamsallık gereği $[x_1, x_2]$ üzerindeki alan $\int_{x_1}^{x_2} f(x)\,dx = F(x_2) - F(x_1)$ farkından ibarettir.

<!--en:43974c66-->
::: {.slide title="Kalkülüsün Temel Teoremi"}

<!--en:9cf82324-->
[Alan Birikim Hızı]{.kicker}

<!--en:c5b466c7-->
- **Teorem (kalkülüsün temel teoremi, 1. kısım):** $f$, $[a, b]$ üzerinde Riemann anlamında integrallenebilir olsun ve $F(x) = \int_a^x f(y)\,dy$ tanımlansın. $f$ fonksiyonunun sürekli olduğu her $x \in (a, b)$ iç noktasında $F$ türevlenebilirdir ve
  $$\frac{dF}{dx}(x) = f(x)$$

<!--en:cce2750c-->
- **Monotonluk ve toplamsallıkla sıkıştırma ispatı:** $x \mapsto x+\epsilon$ ($\epsilon > 0$) kayması tek bir ince şerit ekler: $F(x+\epsilon) - F(x) = \int_x^{x+\epsilon} f(y)\,dy$. $m_\epsilon = \inf_{[x, x+\epsilon]} f$ ve $M_\epsilon = \sup_{[x, x+\epsilon]} f$ denildiğinde monotonluk bu şeridi iki dikdörtgen arasına sıkıştırır:
  $$m_\epsilon \le \frac{F(x+\epsilon) - F(x)}{\epsilon} \le M_\epsilon$$
  $f$ fonksiyonunun $x$ noktasındaki sürekliliği gereği $\epsilon \to 0$ iken $m_\epsilon, M_\epsilon \to f(x)$ yakınsaması sağlanır.

<!--en:26aad0cf-->
::: {.slide title="Hesaplama Kuralı ve Ters Türev Tuzakları"}

<!--en:08418c91-->
[İntegrallerin Hesaplanması]{.kicker}

<!--en:a4e99498-->
- **Hesaplama kuralı (kalkülüsün temel teoremi, 2. kısım):** $f$, $[a, b]$ üzerinde sürekliyse ve **tüm** $x \in [a, b]$ noktalarında $G'(x) = f(x)$ sağlanıyorsa $\int_a^b f(x)\,dx = G(b) - G(a)$ olur.

<!--en:da638df0-->
- **Ortak örnek:** $\int_0^2 \frac{x}{1+x^2}\,dx = [\tfrac{1}{2}\log(1+x^2)]_0^2 = \tfrac{1}{2}\log 5$.

<!--en:8afaec73-->
- **Tekil ters türev tuzağı:** $\int_{-1}^1 x^{-2}\,dx = [-1/x]_{-1}^1 = -2$ yazmak yanlıştır; çünkü $-1/x$ fonksiyonu $x = 0 \in [-1, 1]$ noktasında patlar.

<!--en:fbd21dda-->
::: {.slide title="[0, 2] Boyunca Birikimli Alan Fonksiyonunun Doğrulanması"}

<!--en:2997b726-->
[Sayısal Kontrol]{.kicker}

<!--en:8f470d3b-->
$[0, 2]$ ızgarasının tamamı boyunca birikimli sol uç nokta toplamı $F(x) = \int_0^x \frac{y}{1+y^2}\,dy$ ile $G(x) - G(0) = \tfrac{1}{2}\log(1+x^2)$ değerini karşılaştırmak, en büyük farkın ($f(1) = \tfrac{1}{2}$ tepe noktasının bulunduğu) $x = 1$ konumunda yer aldığını ve $\tfrac{\epsilon}{2}f(1) = \tfrac{\epsilon}{4}$ değerine eşit olduğunu doğrular:

<!--en:df5925d0-->
::: {.slide title="Genelleştirilmiş İntegraller ve Ağır Kuyruklu Kuvvet Yasaları"}

<!--en:7306033f-->
[Sınırsız Tanım Kümeleri ve Patlamalar]{.kicker}

<!--en:5b390940-->
- **Kuvvet yasası yakınsama eşikleri:**
  - Sınırsız kuyruk $\int_1^\infty x^{-s}\,dx = \frac{1}{s-1}$ ancak ve ancak $s > 1$ ise yakınsar.
  - Uç noktada patlama $\int_0^1 x^{-s}\,dx = \frac{1}{1-s}$ ancak ve ancak $s < 1$ ise yakınsar.

<!--en:103ddd8a-->
- **Ağır kuyruklarda momentlerin varlığı ($p(x) \propto x^{-s}$):** $s > 1$ için normalleştirilebilir, $s > 2$ için sonlu ortalamaya ve $s > 3$ için sonlu varyansa sahiptir.

<!--en:b3cacb68-->
::: {.slide title="Kesme Hatası ve Ayrıklaştırma Hatası"}

<!--en:524a4b8f-->
[Sayısal Tümlevleme Tuzağı]{.kicker}

<!--en:554f5dda-->
$\int_0^\infty e^{-x}\,dx = 1$ genelleştirilmiş integralini $\epsilon = 10^{-3}$ dilim genişlikli sonlu bir $[0, b]$ ızgarasında yaklaşık hesaplamak birbirinden bağımsız iki hata doğurur: tanım kümesi **kesme hatası** $e^{-b}$ ve dilim **ayrıklaştırma hatası** $\tfrac{\epsilon}{2} = 0.0005$:

<!--en:ef5683e2-->
$b$ kesme sınırını $1$'den $20$'ye çıkarmak $e^{-b}$ kesme hatasını $10^{-8}$ altına indirir; buna karşın sol toplam $1.000500$ değerinde düzleşir: $b \to \infty$ yapmak $\tfrac{\epsilon}{2}(f(0) - 0) = 0.0005$ ayrıklaştırma yanlılığını hiçbir zaman azaltmaz.

<!--en:47fefa9b-->
::: {.slide title="Kısmi İntegral ve Stein Özdeşliği"}

<!--en:56883621-->
[Çarpım Kuralını Tersine Çevirme]{.kicker}

<!--en:34809084-->
- **Kısmi integral:** $\int_a^b u(x)v'(x)\,dx = [u(x)v(x)]_a^b - \int_a^b u'(x)v(x)\,dx$.

<!--en:35b43f13-->
- **$w(z) = e^{-z^2/2}$ ($w' = -zw$) için Stein özdeşliği:** $g'(z)w(z)$ çarpımına kısmi integral uygulamak $Z \sim \mathcal{N}(0, 1)$ için $\mathbb{E}[Z\,g(Z)] = \mathbb{E}[g'(Z)]$ verir ve ters türev aramaksızın $\mathbb{E}[Z^2] = 1$ ile $\mathbb{E}[Z^4] = 3$ sonuçlarını üretir.

<!--en:404c679e-->
::: {.slide title="1B Uzayda Değişken Değiştirme"}

<!--en:4d85c067-->
[Zincir Kuralını Tersine Çevirme]{.kicker}

<!--en:93faff63-->
- **Tersten okunan zincir kuralı:** $G' = f$ ise $(G \circ u)'(x) = f(u(x))\,u'(x)$ olur; böylece hesaplama kuralı **1B değişken değiştirme formülünü** verir:
  $$\int_{u(a)}^{u(b)} f(y)\,dy = \int_a^b f(u(x))\,\frac{du}{dx}\,dx$$

<!--en:e4d8fa37-->
- **Geometrik germe çarpanı $du/dx$:** $x$ noktasındaki $\epsilon$ genişlikli bir dilim, $y = u(x)$ noktasında $\Delta y \approx u'(x)\epsilon$ genişlikli ve $f(u(x))$ yükseklikli görüntü dilimine eşlenir.

<!--en:d3a0c459-->
- **Çözümlü örnek:** $\int_0^1 x e^{-x^2}\,dx$ integralinde $y = u(x) = x^2$ ($dy = 2x\,dx$) koymak $u'(x)$ türev çarpanını sağlar ve $\tfrac{1}{2}\int_0^1 e^{-y}\,dy = \tfrac{1 - e^{-1}}{2} \approx 0.316$ sonucunu verir.

<!--en:727073f3-->
::: {.slide title="İki Katlı İntegraller ve Yüzey Altındaki Hacim"}

<!--en:63c272e7-->
[Çok Katlı İntegraller]{.kicker}

<!--en:8a433bfe-->
- **Aralıklardan $R = [a, b] \times [c, d]$ dikdörtgenlerine:** Taban düzlemini $\epsilon^2$ alanlı $\epsilon \times \epsilon$ karelerle döşeyin, her hücre üzerine $f(x_i, y_j)$ yüksekliğinde dikey bir sütun dikin ve $\epsilon \to 0$ limitini alın:
  $$\iint_R f(x, y)\,dx\,dy = \lim_{\epsilon \to 0} \sum_{i, j} \epsilon^2 f(x_i, y_j)$$

<!--en:0f081fb1-->
- **İşaretli hacim:** Tıpkı 1B durumunda olduğu gibi $f(x, y) > 0$ bölgeleri pozitif hacim, $f(x, y) < 0$ bölgeleri ise negatif hacim katkısı yapar.

<!--en:b1b7e542-->
- **2B Gauss çanı:** $[-2, 2]^2$ üzerindeki $z = e^{-x^2 - y^2}$ yüzeyi dönel simetriktir ve $e^{-x^2}e^{-y^2}$ biçiminde çarpanlarına ayrılır.

<!--en:08014634-->
::: {.slide title="Fubini Teoremi ve Çarpım İntegrallerini Çarpanlarına Ayırma"}

<!--en:a29e0d06-->
[Tekrarlı İntegral]{.kicker}

<!--en:e2809f9b-->
- **Fubini teoremi:** $f$ fonksiyonu $R$ üzerinde **mutlak integrallenebilirse** ($\iint_R |f| < \infty$) veya her yerde $f \ge 0$ sağlanıyorsa (**Tonelli teoremi**), iki katlı integrali dilimleme sırasını istediğimiz gibi seçerek hesaplayabiliriz:
  $$\iint_R f(x,y)\,dx\,dy = \int_a^b\!\left(\int_c^d f(x,y)\,dy\right)dx$$

<!--en:c53c604c-->
- **Çarpım integrantları tamamen ayrışır:** $f(x, y) = g(x)h(y)$ olduğunda içteki çarpan dışarı çıkar ve $\iint_R g(x)h(y)\,dx\,dy = \bigl(\int_a^b g\,dx\bigr)\bigl(\int_c^d h\,dy\bigr)$ elde edilir.

<!--en:b9a1eaee-->
- **$\iint |f| < \infty$ koşulu neden önemlidir:** $[0,1]^2$ üzerinde $f(x,y) = \frac{x^2-y^2}{(x^2+y^2)^2}$ için $\iint |f| = \infty$ olur ve iki sıra birbiriyle çelişir ($+\frac{\pi}{4}$ karşısında $-\frac{\pi}{4}$).

<!--en:26d649a0-->
::: {.slide title="Çok Değişkenli Değişken Değiştirme ve Jacobi Determinantı"}

<!--en:665ad500-->
[R^n Uzayında Hacim Bozulması]{.kicker}

<!--en:a3a7cdc0-->
- **1B $|u'(x)|$ germe çarpanından $n$ boyutlu $|\det \mathbf{J}_{\boldsymbol{\phi}}|$ hacim çarpanına:** $\boldsymbol{\phi} : \Omega \to \mathbb{R}^n$ bir $C^1$-difeomorfizma olsun (açık $\Omega$ üzerinde her yerde sürekli türevlenebilir, bire bir ve $\det \mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x}) \ne 0$).

<!--en:d4ebffcd-->
- **Değişken değiştirme teoremi:** Mutlak integrallenebilir her $f$ için,
  $$\int_{\boldsymbol{\phi}(\Omega)} f(\mathbf{y})\,d\mathbf{y} = \int_{\Omega} f(\boldsymbol{\phi}(\mathbf{x}))\,\bigl|\det \mathbf{J}_{\boldsymbol{\phi}}\bigr|\,d\mathbf{x}$$

<!--en:b8bcabae-->
- **Geometrik anlam:** Yerel olarak $\boldsymbol{\phi}$, kendi $\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})$ Jacobi matrisi gibi davranarak $d\mathbf{x}$ hacimli sonsuz küçük bir küpü $|\det \mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})|\,d\mathbf{x}$ hacimli bir paralelkenar prizmaya eşler.

<!--en:47376c4d-->
::: {.slide title="Normalleştirici Akışlarda Yoğunluk Dönüşümü"}

<!--en:4eaa37a6-->
[Derin Üretici Modeller]{.kicker}

<!--en:7015dbbc-->
- **Olasılık kütlesinin korunumu ($\mathbf{Y} = \boldsymbol{\phi}(\mathbf{X})$):** $P(\mathbf{Y} \in \boldsymbol{\phi}(\Omega)) = P(\mathbf{X} \in \Omega)$ eşitliği $p_{\mathbf{Y}}(\boldsymbol{\phi}(\mathbf{x}))\,|\det\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})| = p_{\mathbf{X}}(\mathbf{x})$ bağıntısını zorunlu kılar.

<!--en:9f20ada0-->
- **Tam log-olabilirlik formülü:** $\log p_{\mathbf{Y}}(\boldsymbol{\phi}(\mathbf{x})) = \log p_{\mathbf{X}}(\mathbf{x}) - \log|\det\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})|$.

<!--en:9c46888b-->
- **Mimari etki:** Üçgensel ve eşlemeli akış katmanları $\log|\det\mathbf{J}_{\boldsymbol{\phi}}|$ terimini $O(n^3)$ yerine $O(n)$ zamanda hesaplar.

<!--en:513e765a-->
::: {.slide title="Kutupsal Koordinatlarla Gauss İntegralinin Hesaplanması"}

<!--en:dfb5f10c-->
[√(2π) Normalleştirme Sabiti]{.kicker}

<!--en:b29c4bfb-->
$e^{-x^2}$ fonksiyonunun ilkel bir ters türevi bulunmadığından, $I = \int_{-\infty}^\infty e^{-x^2}\,dx$ integralini karesini alıp 2B bir integrale dönüştürerek ve $\boldsymbol{\phi}(r, \theta) = (r\cos\theta, r\sin\theta)$ kutupsal koordinatlarına geçerek hesaplarız:

<!--en:4676b943-->
- **1. Karesini alma ve çarpanlara ayırma (Fubini):** $I^2 = \iint_{\mathbb{R}^2} e^{-x^2-y^2}\,dx\,dy$.

<!--en:d53f6f0f-->
- **2. Kutupsal Jacobi determinantı:** Kenarları $dr$ ve $r\,d\theta$ olan bir kutupsal hücrenin hacim çarpanı $|\det \mathbf{J}_{\boldsymbol{\phi}}(r, \theta)| = r(\cos^2\theta + \sin^2\theta) = r$ olur.

<!--en:42689474-->
- **3. Gelen $r$ çarpanıyla integral alma:**
  $$I^2 = \int_0^{2\pi}\!\!\int_0^\infty r e^{-r^2}\,dr\,d\theta = 2\pi \cdot \frac{1}{2} = \pi$$
  Karekök alındığında $I = \sqrt{\pi} \approx 1.7725$ bulunur.

<!--en:963c915f-->
::: {.slide title="Düzlemi Tüketme ve Standart Normal Olasılıkları"}

<!--en:f989df99-->
[Kod Doğrulaması]{.kicker}

<!--en:29733ffb-->
$\int_{-\infty}^\infty e^{-x^2}\,dx = \sqrt{\pi}$ integralinde $z = \sqrt{2}\,x$ ($dz = \sqrt{2}\,dx$) dönüşümü yapmak $\int_{-\infty}^\infty e^{-z^2/2}\,dz = \sqrt{2\pi} \approx 2.5066$ standart normal normalleştirme sabitini ve $P(-1 \le Z \le 1) = \operatorname{erf}(1/\sqrt{2}) \approx 0.6827$ olasılığını verir:

<!--en:c6ff3f56-->
Sol kural normalde $O(\epsilon)$ mertebesinde olduğu halde $\epsilon = 0.01$ adımında $[-b, b]^2$ üzerindeki 2B ızgara toplamları neden $\pi\operatorname{erf}(b)^2$ değeriyle 6 basamağa kadar eşleşir? Simetrik bir $[-b, b]$ aralığındaki çift bir integrantta birinci mertebeden $\tfrac{\epsilon}{2}(f(-b) - f(b))$ yanlılığı özdeş olarak sıfırlanır.

<!--en:a165e868-->
::: {.slide title="Kavram Kontrolü: İntegral Kalkülüsü"}

<!--en:b6d9a92f-->
[Tekrar ve Uygulama]{.kicker}

<!--en:f1702164-->
Temel teorem, değişken değiştirme ve Gauss momentleri konusundaki kavrayışınızı sınayın:

<!--en:d7287dae-->
1. **İntegral olarak GELU ve ReLU:** $\phi(t) = \frac{1}{\sqrt{2\pi}}e^{-t^2/2}$ standart normal yoğunluğu ve $\Phi(x) = \int_{-\infty}^x \phi(t)\,dt$ onun birikimli dağılım fonksiyonu olsun. Temel teoremi ve çarpım kuralını kullanarak $\mathrm{GELU}(x) = x\Phi(x)$ biçimindeki $\mathrm{GELU}$ aktivasyonunun türevini bulun.

<!--en:6cc9f463-->
2. **İntegral sırasını değiştirme (Fubini):** $\int_0^1 \bigl(\int_y^1 e^{-x^2}\,dx\bigr)\,dy$ ifadesinin iç integralinin ilkel bir ters türevi yoktur. $0 \le y \le x \le 1$ üçgeni üzerindeki integral sırasını tersine çevirin ve integrali kapalı biçimde hesaplayın.

<!--en:bec54e73-->
3. **Çok değişkenli Gauss normalleştirme sabiti:** $d$ boyutlu $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$ ($\det \mathbf{L} > 0$) kovaryans matrisi için $\mathbf{x} = \mathbf{L}\mathbf{z}$ dönüşümünü kullanarak $\int_{\mathbb{R}^d} \exp(-\tfrac{1}{2}\mathbf{x}^\top\boldsymbol{\Sigma}^{-1}\mathbf{x})\,d\mathbf{x}$ integralini hesaplayın.

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:8f1e644c-->
1. Temel teorem gereği $\Phi'(x) = \phi(x)$ olduğundan çarpım kuralı $\mathrm{GELU}'(x) = \Phi(x) + x\phi(x)$ sonucunu verir.

<!--en:6ef9a3ae-->
2. $0 \le y \le x \le 1$ üçgeni dikey olarak $0 \le x \le 1$ ve $0 \le y \le x$ biçiminde dilimlenir: içteki $y$ integrali eksik olan $x$ çarpanını tam olarak sağladığından $\int_0^1 \bigl(\int_0^x e^{-x^2}\,dy\bigr)\,dx = \int_0^1 x e^{-x^2}\,dx = \tfrac{1}{2}(1 - e^{-1})$ bulunur.

<!--en:292d4801-->
3. $\mathbf{x} = \mathbf{L}\mathbf{z}$ altında $|\det \mathbf{J}| = |\det \mathbf{L}| = (\det \boldsymbol{\Sigma})^{1/2}$ ve $\mathbf{x}^\top\boldsymbol{\Sigma}^{-1}\mathbf{x} = \|\mathbf{z}\|_2^2$ olur; böylece Fubini teoremi integrali $(\det \boldsymbol{\Sigma})^{1/2}\prod_{i=1}^d \int_{-\infty}^\infty e^{-z_i^2/2}\,dz_i = (2\pi)^{d/2}(\det \boldsymbol{\Sigma})^{1/2}$ çarpımına ayırır.

<!--en:89076e84-->
::: {.slide title="Özet: İntegral Kalkülüsü Araç Kutusu"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:9e71216e-->
| Teorem / teknik | Matematiksel formül | Olasılık ve derin öğrenmedeki rolü |

<!--en:082cdf91-->
| **Belirli integral ve yanlılık** | $\int_a^b f(x)\,dx = \lim_{\|P\|\to 0}\sum_i f(\xi_i)\Delta x_i$ | Sol toplam yanlılığı $\tfrac{\epsilon}{2}(f(a)-f(b))$ olup simetrik çanlarda sıfırlanır |

<!--en:7954d658-->
| **Kalkülüsün temel teoremi** | $\frac{d}{dx}\int_a^x f(y)\,dy = f(x)$; $\int_a^b f(x)\,dx = G(b)-G(a)$ | Dilim toplamayı ters türev bulmayla değiştirir ($[a,b]$ üzerinde $G'=f$) |

<!--en:ba75b645-->
| **Genelleştirilmiş kuvvet testi** | $\int_1^\infty x^{-s}dx = \frac{1}{s-1}$ ($s>1$); $\int_0^1 x^{-s}dx = \frac{1}{1-s}$ ($s<1$) | Ağır kuyruklu dağılımların ne zaman sonlu ortalama/varyansa sahip olacağını belirler |

<!--en:8c9a0c3b-->
| **Kısmi integral ve Stein** | $\int_a^b u v'\,dx = [uv]_a^b - \int_a^b u'v\,dx$; $\mathbb{E}[g'(Z)] = \mathbb{E}[Z g(Z)]$ | Türevleri bilinmeyen yoğunluklardan kaydırır (skor eşleştirme, momentler) |

<!--en:5cb74a5b-->
| **Fubini teoremi** | $\iint_R f\,dx\,dy = \int_a^b(\int_c^d f\,dy)dx$ ($\iint\|f\|<\infty$ veya $f\ge 0$) | Bileşik yoğunlukları marjinalleştirir; bağımsız çarpım integrallerini ayırır |

<!--en:5083570e-->
| **$n$ boyutlu değişken değiştirme** | $\int_{\boldsymbol{\phi}(\Omega)} f(\mathbf{y})\,d\mathbf{y} = \int_\Omega f(\boldsymbol{\phi}(\mathbf{x}))\|\det\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})\|\,d\mathbf{x}$ | Normalleştirici akışlarda yoğunlukları $\log\|\det\mathbf{J}_{\boldsymbol{\phi}}\|$ kadar düzeltir |

<!--en:b34ba343-->
| **Gauss integrali** | $\int_{-\infty}^\infty e^{-x^2}dx = \sqrt{\pi}$ $\implies$ $\int_{-\infty}^\infty e^{-z^2/2}dz = \sqrt{2\pi}$ | 2B kutupsal koordinatlarla ($\|\det\mathbf{J}\| = r$) ispatlanır; $\mathcal{N}(0,1)$ yoğunluğunu normalleştirir |
