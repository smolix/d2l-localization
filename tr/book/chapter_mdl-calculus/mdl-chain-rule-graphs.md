<!--en:79fa9fa0-->
# Hesaplama Çizgelerinde Zincir Kuralı

<!--en:9b276d51-->
Bu kitaptaki her eğitim adımı, ağdaki her ağırlığa göre kaybın eğimini döndüren tek bir `backward()` veya `grad` çağrısıyla başlar. :numref:`sec_mdl-multivariable_calculus` içinde bu eğimlerin ne anlama geldiğini gördük: hep birlikte, parametrelerin küçük bir ortak hareketi altında kaybın nasıl değişeceğini öngören vektörü, yani gradyanı oluştururlar. Henüz açıklamadığımız nokta ise bir programın bu milyonlarca eğimi, ağı yalnızca birkaç kez çalıştırmak için gereken sürede nasıl hesapladığıdır. Her seferinde tek bir ağırlığı azıcık oynatıp her pertürbasyon için ağı baştan çalıştıran saf yaklaşım, ağırlık başına ayrı bir geçiş gerektirir ve kısa sürede uygulanamaz hale gelir.

<!--en:1cc5c285-->
Zincir kuralı bundan katbekat daha iyisini başarır ve bunun nedenini hiçbir cebirsel ifade yazmadan bile görmek kolaydır. Bir sinir ağı basit fonksiyonların derin bir bileşimi olduğundan, çok sayıdaki ağırlığına göre alınan türevler yapılan işin neredeyse tamamını paylaşır: her ağırlığın etkisi kayba ulaşmak için sonraki katmanların içinden geçmek zorundadır. İç içe geçmiş tek bir formül bu ortak yapıyı gizlerken, bir *hesaplama çizgesi* onu açıkça gözler önüne serer: her ara değer için bir düğüm ve her doğrudan bağımlılık için yönlü bir kenar bulunur. Çizge üzerinde bakıldığında zincir kuralı yollar üzerinden bir toplama dönüşür ve ortak işten yararlanmak da bu toplamın nasıl gruplanacağını seçmekten ibarettir. Yolları çıktıdan geriye doğru gruplamak, her girdiye göre türevi tek bir geçişte verir. İşte bu gruplama geri yayılımdır.

<!--en:d586f615-->
Her adımı somut ve elle kolayca doğrulanabilir kılmak için bölüm boyunca tam sayı değerler alan skaler değişkenlerden oluşan küçük çizgeler üzerinde çalışacağız. Tüm kurgu :numref:`sec_mdl-multivariable_calculus` içinden tek bir olguya dayanır: bir fonksiyonun türevlenebilir olduğu herhangi bir noktanın yakınında fonksiyonun değişimi, adım ile gradyanının iç çarpımıyla, yani :numref:`subsec_mdl-gradient` içindeki doğrusal modelle yaklaşık olarak verilir. Bu fikri vektörleri vektörlere eşleyen katmanlara genişletmek ve gerçek ağlar üzerindeki hesaplama maliyetini ölçmek ise izleyen iki bölümün konusudur.

<!--en:c290ea67-->
## Yollar Üzerinden Toplam Olarak Zincir Kuralı

<!--en:1672aa14-->
### Skalerlerden Oluşan Çizge

<!--en:d0d323f9-->
Baştan sona elle izlenebilecek kadar küçük, somut bir örnekle başlayalım. Dört skaler girdi $w, x, y, z$, iki ara değişken katmanından geçerek tek bir skaler çıktı üretir:

<!--en:8e2b508f-->
Bu denklemler yönlü çevrimsiz bir çizge (:numref:`fig_mdl-chain-1`) tanımlar; burada her düğüm bir ara değeri tutar ve her ok doğrudan bir fonksiyonel bağımlılığı gösterir. Kare alma işlemlerinin özel bir yanı yoktur; bunları yalnızca tüm ara değerleri ve türevleri tam sayı olarak tuttuğu için seçiyoruz. Bu bölüm boyunca $f$, incelenen çizgenin skaler çıktısını gösterir.

<!--en:77989587-->
![:eqref:`eq_mdl-multi_func_def` bağımlılık çizgesi: her düğüm bir değişkeni ve her yönlü kenar doğrudan bir fonksiyonel bağımlılığı temsil eder.](../img/mdl-cal-chain-net1.svg)

<!--en:1a33eb2a-->
### Tek Adımda İki Yol

<!--en:e8af79fb-->
Tüm çizgeyi ele almadan önce yalnızca son bileşik adımı olan $f(u(a,b), v(a,b))$ ifadesini düşünelim ve $a$ değişkenini küçük bir $\epsilon$ miktarı kadar oynattığımızda $f$ çıktısının nasıl tepki verdiğini soralım. Her iki ara düğüm de bu pertürbasyonu kendi kısmi türevlerine göre hisseder: $u$ değeri $u + \epsilon\frac{\partial u}{\partial a}$ konumuna, $v$ değeri ise $v + \epsilon\frac{\partial v}{\partial a}$ konumuna kayar. Her iki kaymayı $f$ fonksiyonunun birinci mertebeden doğrusal yaklaşıklamasında (:numref:`subsec_mdl-gradient`) yerine koyduğumuzda şu ifadeyi elde ederiz:

<!--en:e949353b-->
Buradan $\epsilon$ katsayısını okumak, bileşik fonksiyonun $a$ değişkenine göre türevini, yani çok değişkenli zincir kuralını verir:

<!--en:50a33455-->
Türev için kullanılan iki farklı simgeye dikkat edin; bundan böyle bunları titizlikle birbirinden ayıracağız. Kıvrımlı $\partial$ simgesi, tek bir düğümü tanımlayan fonksiyonun diğer argümanları sabit tutulurken doğrudan argümanlarından birine göre alınan kısmi türevini gösterir. Dik $\mathrm{d}$ simgesi ise $a$'nın akış yönündeki her değişkenin tepki vermesine izin veren $\mathrm{d}f/\mathrm{d}a$ *tam* türevini gösterir. (Bir girdi düğümü için tam türev, yalnızca girdilerin fonksiyonu olarak görülen $f$'nin olağan kısmi türeviyle çakışır.) Geometrik olarak $a$'nın $f$'yi etkilediği iki yönlü *yol* vardır: $a \to u \to f$ ve $a \to v \to f$. Her yol kendi kenarları boyunca yer alan türevlerin çarpımı kadar katkı sağlar ve tam türev tüm yollar üzerindeki bu katkıları toplar.

<!--en:2b3a028d-->
Bu türetim, zincir kuralının tek değişkenli ispatıyla (:numref:`sec_mdl-derivative_table`) bire bir aynı yapıyı izler: iç fonksiyonların doğrusal değişimini dış fonksiyonun doğrusal modeline besleriz. Ancak burada iki değişken aynı anda hareket ettiğinden, $f$ fonksiyonunun $(u, v)$ noktasında yalnızca kısmi türevlere sahip olması yetmez; *türevlenebilir* olması gerekir. :numref:`subsec_mdl-gradient` içindeki $2xy/(x^2+y^2)$ karşıt örneğini hatırlayın: $x = y = t$ köşegeni boyunca her iki kısmi türev de orijinde sıfır olur; dolayısıyla zincir kuralı $t = 0$ noktasında türevin $0$ olacağını öngörür, oysa fonksiyon orada süreksiz biçimde $0$'dan $1$'e sıçrar.

<!--en:c5d798b3-->
### Kenar Türevleri ve Tam Türevler

<!--en:f322f94e-->
Aynı akıl yürütme tümevarımla herhangi bir yönlü çevrimsiz çizgeye uzanır. Bir düğümün ebeveynlerinden birine göre *kenar türevini*, diğer tüm ebeveynler sabit tutulurken o düğümün fonksiyonunun söz konusu ebeveyne göre kısmi türevi olarak tanımlayalım. Bu durumda bir $f$ çıktısının bir $x$ girdisine göre tam türevi şöyle yazılır:

<!--en:61a80f28-->
Sözlü olarak ifade edersek, $x$'ten $f$'ye giden her yönlü yol kendi kenarları üzerindeki yerel değişim hızlarını çarpar ve tam türev bu yol çarpımlarını birbirine ekler.

<!--en:8dbb8527-->
Atlama bağlantısı içeren bir çizge, kenar türevleri ile tam türevlerin neden asla birbirine karıştırılmaması gerektiğini açıkça gösterir. Aşağıdaki beş düğümlü sistemi ele alalım:

<!--en:aef4de5c-->
Burada $f$, $r$ ve $s$'ye bağlı olduğu gibi bir atlama kenarı aracılığıyla doğrudan $p$'ye de bağlıdır (:numref:`fig_mdl-chain-2`). Sonuç olarak $y$ girdisi $f$ çıktısına üç ayrı yoldan ulaşır: $y \to p \to r \to f$, kısa yol olan $y \to p \to f$ ve $y \to q \to s \to f$. Yerel kenar türevleri $\partial f/\partial r = \partial f/\partial p = \partial f/\partial s = 1$, $\partial r/\partial p = 2p$, $\partial s/\partial q = 2q$, $\partial p/\partial y = 1$ ve $\partial q/\partial y = -1$ değerlerini alır. Üç yol çarpımını topladığımızda şu sonucu buluruz:

<!--en:fc5cf4d8-->
Bunu her şeyi $f$ içinde doğrudan yerine koyarak doğrulayabiliriz: $f = (x+y)^2 + (x+y) + (x-y)^2$ fonksiyonunun $y$'ye göre türevi gerçekten de $1 + 4y$ olur. $(x, y) = (1, 2)$ noktasında $p = 3$ ve $q = -1$ olduğundan üç yol sırasıyla $6 + 1 + 2 = 9 = 1 + 4 \cdot 2$ katkısı yapar. $p$ düğümündeki keskin ayrıma dikkat edin: $\partial f/\partial p$ *kenar* türevi ($r$ sabit tutulduğunda) yalnızca $1$ iken, $\mathrm{d}f/\mathrm{d}p$ *tam* türevi hem atlama kenarını hem de $r$ üzerinden geçen dolaylı rotayı hesaba katarak $2p + 1 = 7$ değerini verir. Bu iki niceliği birbirine karıştırmak, çok değişkenli zincir kuralı uygulanırken yapılan en yaygın hatadır.

<!--en:9d185778-->
![:eqref:`eq_mdl-multi_func_def_2` bağımlılık çizgesi: $y$ girdisi $f$ çıktısına $y\to p\to r\to f$, $y\to p\to f$ atlama kenarı ve $y\to q\to s\to f$ olmak üzere üç yoldan ulaşır.](../img/mdl-cal-chain-net2.svg)

<!--en:1d9f6bb7-->
Yol toplamı bakış açısı, gradyanların derin mimarilerde nasıl ilerlediğini de açıklar. Bir LSTM içindeki kapılar (:numref:`sec_lstm`) ya da bir artık ağdaki atlama bağlantıları (:numref:`sec_resnet`) gibi yolları açıp kapatan mekanizmalar, hangi yolların önceki katmanlara gradyan sinyali taşıyacağını denetleyerek öğrenmeyi doğrudan biçimlendirir.

<!--en:c3c9823b-->
## Geri Yayılım

<!--en:5cbd0f46-->
Matematiksel bir özdeşlik olarak :eqref:`eq_mdl-chain-rule-paths` yollar üzerinden toplam formülü tamamen geneldir: her hesaplama çizgesinin her türevini verir. Ancak doğrudan çalıştırılacak bir algoritma olarak umutsuzdur; çünkü yol sayısı derinlikle birlikte üstel olarak büyüyebilir. Her aşamasında iki paralel düğüm bulunan $m$ aşamalı basit bir zincir bile baştan sona şimdiden $2^m$ yol içerir. Neyse ki bu yollar büyük ölçüde örtüşür ve pek çok yolun paylaştığı herhangi bir alt çarpımın yalnızca bir kez hesaplanması yeterlidir. Bu ortak alt çarpımları hangi sırayla ortak çarpan parantezine aldığımız ise hesaplama maliyetini belirler.

<!--en:b052fdcc-->
### İleri Kip

<!--en:0d53ea45-->
Dört girdili :eqref:`eq_mdl-multi_func_def` fonksiyonumuz üzerinde $(w, x, y, z) = (1, 1, -2, 1)$ noktasında toplamı çarpanlarına ayırmanın iki yolunu karşılaştıralım. Bir *ileri geçiş* düğümleri topolojik sırayla hesaplar: $a = 1^2 = 1$, $b = 3^2 = 9$, $u = 10^2 = 100$, $v = (-8)^2 = 64$ ve $f = 164^2 = 26896$. Bu düğüm değerlerinden tüm yerel kenar türevlerini doğrudan okuruz:

<!--en:6fe669d2-->
Her kenar türevi, yalnızca bir düğümden ve onun doğrudan ebeveynlerinden hesaplanan yerel bir sayıdır.

<!--en:0de02097-->
$\mathrm{d}f/\mathrm{d}w$ değerini bulmak için $w$ girdisinden $f$ çıktısına giden dört yolun da önce $a$ veya $b$ üzerinden, ardından $u$ veya $v$ üzerinden geçtiğine dikkat edin. Yolları $w$ girdisinden ileriye doğru çizge boyunca çarpanlarına ayırdığımızda şu ifadeyi elde ederiz:

<!--en:fc39b061-->
Parantez içindeki iki toplam, ara düğümlerin $w$ girdisine göre tam türevleri olan $\mathrm{d}u/\mathrm{d}w = 160$ ve $\mathrm{d}v/\mathrm{d}w = 64$ değerlerinden başka bir şey değildir. Tek bir girdiye olan duyarlılığı çizge boyunca bu biçimde ileriye taşımaya *ileri kip* denir. Bu hesabı yalın Python ile doğrulayabiliriz:

<!--en:01324504-->
İleri kip $\mathrm{d}f/\mathrm{d}w = 73472$ değerini döndürür, ancak ürettiği ara türevlerin hiçbiri $x$, $y$ veya $z$ için yeniden kullanılamaz: hem $\mathrm{d}u/\mathrm{d}w$ hem de $\mathrm{d}v/\mathrm{d}w$ yalnızca $w$ girdisine bağlıdır. Bir sinir ağını eğitmek tek bir skaler kaybın her parametreye göre türevini gerektirdiğinden, bunları her seferinde bir girdi için hesaplamak ortak yapının büyük bölümünü atıl bırakır.

<!--en:bdf523ee-->
### Eşlenik Türevler ve Geri Geçiş

<!--en:d99fe186-->
Çözüm, bakış açısını tersine çevirmektir: girdiyi değil çıktıyı sabit tutarız. İleri kip tek bir girdiyi sabitleyip akış yönündeki her düğümün ona nasıl tepki verdiğini sormuştu. Şimdi ise tek $f$ çıktısını sabitliyor ve kaynak yönündeki her düğüme nasıl tepki verdiğini soruyoruz. Bir $n$ düğümünün *eşlenik türevini* $\bar{n}$, çıktının $n$ düğümüne göre $\mathrm{d}f/\mathrm{d}n$ tam türevi, yani $n$'den $f$'ye giden tüm yönlü yollar üzerindeki kenar türevi çarpımlarının toplamı olarak tanımlayalım. Böyle her yol $n$ düğümünden onun doğrudan çocuklarından biri olan $c$ üzerinden ayrılmak zorundadır ve $c$'den $f$'ye kalan yolların toplamı $\bar{c}$ değerine eşittir. :eqref:`eq_mdl-chain-rule-paths` yol toplamını bu ilk kenara göre gruplamak onu basit bir özyinelemeye dönüştürür:

<!--en:d431eb95-->
Sağ tarafta yalnızca yerel kenar türevleri ve akış yönündeki düğümlerin eşlenik türevleri yer alır. $\bar f = 1$ değerinden başlayıp düğümleri ters topolojik sırayla ziyaret ettiğimizde, ihtiyaç duyduğumuz anda her çocuğun eşlenik türevi zaten hesaplanmış olur. Örneğin atlama kenarlı :eqref:`eq_mdl-multi_func_def_2` çizgesinde bu özyineleme $\bar r = 1$ ve $\bar p = \bar r \cdot 2p + \bar f \cdot 1 = 7$ vererek daha önce bulduğumuz tam türevle bire bir örtüşür. Aynı taramayı dört girdili çizgemize uyguladığımızda şunları elde ederiz:

<!--en:058ba842-->
* $\bar{a} = \bar{u}\cdot 20 + \bar{v}\cdot(-16) = 1312$ ve
  $\bar{b} = \bar{u}\cdot 20 + \bar{v}\cdot 16 = 11808$;

<!--en:febc6148-->
* $\bar{w} = \bar{x} = \bar{a}\cdot 2 + \bar{b}\cdot 6 = 73472$ ve
  $\bar{y} = \bar{z} = \bar{a}\cdot 2 - \bar{b}\cdot 6 = -68224$.

<!--en:f6c81987-->
Böylece tek bir *geri geçiş*, dört girdinin tamamına göre kısmi türevleri tek seferde üretir (:numref:`fig_mdl-cal-backward-sweep`). Önceki hücrede hesaplanan kenar türevlerini yeniden kullanarak bu geri taramayı Python'da çalıştıralım.

<!--en:154bbe90-->
![(a) İleri geçiş her düğüm değerini ve yerel kenar türevini kaydeder. (b) Geri geçiş $\bar f = 1$ noktasından başlayarak eşlenik türevleri biriktirir; $\bar a = 328\cdot 20 + 328\cdot(-16) = 1312$ ve $\bar w = 1312\cdot 2 + 11808\cdot 6 = 73472$ sonuçlarını verir.](../img/mdl-cal-backward-sweep.svg)

<!--en:91d07a0e-->
$f$ fonksiyonu girdilerine yalnızca $w + x$ ve $y + z$ bileşimleri üzerinden bağlı olduğundan, $w$ ve $x$ girdilerine göre türevler birbiriyle, $y$ ve $z$ girdilerine göre türevler de kendi aralarında eşleşir.

<!--en:5f9e192e-->
Kısa bir işlem sayımı bu üstünlüğü somutlaştırır. İleri kip girdi başına altı çarpma ($\mathrm{d}u/\mathrm{d}w$, $\mathrm{d}v/\mathrm{d}w$ ve $\mathrm{d}f/\mathrm{d}w$ için ikişer çarpma), yani dört girdinin tamamı için toplam $24$ çarpma gerektirir. Geri geçiş ise çizgenin paylaşılan üst kısmını yalnızca bir kez katettiğinden, $\bar a$ ve $\bar b$ için dört çarpma ve ardından girdi başına iki çarpma olmak üzere toplamda yalnızca $12$ çarpmaya ihtiyaç duyar. Küçük bir örnek çizgedeki iki katlık kazanç mütevazı görünebilir ama girdi sayısı arttıkça fark hızla açılır: eklenen her yeni girdi ileri kipe tüm çizge boyunca tam bir geçişe mal olurken, geri geçiş yalnızca iki ek çarpma ister.

<!--en:c4e1ee21-->
### Çerçevede Geri Yayılım

<!--en:7d234ed0-->
Eşlenik türevleri çıktıdan girdilere doğru geriye yayarak türev hesaplama yöntemine *geri yayılım* denir :cite:`Rumelhart.Hinton.Williams.ea.1988`; :numref:`sec_backprop` bunu çok katmanlı algılayıcılara uygular. Modern otomatik türev alma motorlarının tamamı aynı iki geçişi yürütür: ileri geçiş sırasında ara değerleri (veya kenar türevlerini oluşturmak için gereken işlemleri) kaydeder, ardından geri geçiş sırasında eşlenik türevleri biriktirir. Elle yaptığımız hesabı aynı dört girdi üzerinde çerçevenin otomatik türev alma sonucuyla karşılaştıralım.

<!--en:b511dc74-->
Çerçeve $(73472, 73472, -68224, -68224)$ değerlerini döndürerek elle bulduğumuz eşlenik türevlerle bire bir uyuşur. Bu uyum yaklaşık değil tamdır; çünkü her ara sayı, tek hassasiyetin yuvarlama hatası olmaksızın temsil edebildiği $2^{24}$ sınırının altındaki bir tam sayıdır.

<!--en:674d3790-->
Şimdiye dek çizgelerimizdeki her düğüm bir skalerdi ve çarpma sayılarını kâğıt üzerinde kolayca sayabildik. Gerçek bir sinir ağında ise her katman bir vektörü bir vektöre eşler; dolayısıyla kenar türevleri matrise dönüşür ve bu matrislerin hangi sırayla çarpıldığı, skaler çarpmaların sırasından çok daha büyük önem taşır. Bu adımı :numref:`sec_mdl-matrix-calculus` içinde atacağız.

<!--en:30ac03ff-->
## Özet

<!--en:80fc84f9-->
Bir hesaplama çizgesinde bir çıktının bir girdiye göre tam türevi, aralarındaki tüm yönlü yollar boyunca yerel kenar türevlerinin çarpımlarının toplamına eşittir. Bir düğümün eşlenik türevi, yani çıktının o düğüme göre tam türevi, ondan ayrılan tüm yolları bir araya toplar. Bu yolları ilk giden kenarlarına göre çarpanlarına ayırmak, çıktıdan geriye doğru çalıştırıldığında her eşlenik türevi tek bir geçişte hesaplayan bir özyineleme verir. Bu ters yönlü biriktirme geri yayılımdır. Bunun yerine tek bir girdiyi ileriye doğru yaymak yalnızca o girdinin türevini hesaplar; skaler bir kaybın çok sayıda parametreye göre türevinin her zaman geriye doğru alınmasının nedeni budur.

<!--en:2294243a-->
## Alıştırmalar

<!--en:fd8d1db7-->
1. [code] **İki tanh birimi için geri geçiş.** Tek bir $x$ girdisi, iki gizli birimi ve tek bir çıktısı olan bir ağ, bir $t$ hedefi için aşağıdaki büyüklükleri hesaplar:

   $$h_i = \tanh(w_i x + b_i) \quad (i = 1, 2), \qquad f = v_1 h_1 + v_2 h_2, \qquad \ell = \tfrac12 (f - t)^2.$$

    1. $\ell$ kaybının bağımlılık çizgesini çizin. Yalın Python kullanarak her ara değeri saklayan bir ileri geçiş ile $\ell$ kaybının altı parametrenin ($w_1, b_1, w_2, b_2, v_1, v_2$) tamamına göre kısmi türevlerini döndüren bir geri geçiş yazın. Sonuçları $x = 1.5$, $t = 0.5$ ve $(w_1, b_1, w_2, b_2, v_1, v_2) = (0.5, 0, -1, 0.2, 1, -0.5)$ değerlerinde otomatik türev alma ile karşılaştırın. Altı kısmi türevin tamamı hangi ara türevi yeniden kullanır?
    1. Diğer değerleri sabit tutarak $w_1 = 5$ ve $x = 2$ atayın. Yalın Python geri geçişiyle $\partial \ell / \partial w_1$ türevini hesaplayın ve büyüklüğünü kendi yolu üzerindeki kenar türevlerinin çarpımıyla açıklayın. Bunu tek hassasiyette otomatik türev almanın döndürdüğü değerle karşılaştırın ve aradaki farkı açıklayın. Bu durum ön aktivasyonu büyük olan bir birimin eğitimi açısından ne anlama gelir?
    1. $w_1 = w_2$, $b_1 = b_2$ ve $v_1 = v_2$ atayın. Geri geçiş üzerinden her iki birimin de özdeş gradyanlar aldığını ve dolayısıyla gradyan inişinin bunları her adımda özdeş tuttuğunu gösterin. Bu sonuç gizli birimlerin ilklenmesi için ne ifade eder?

<!--en:f18a9b71-->
1. **Artık katman dizisindeki yollar.** ● :numref:`sec_resnet` içindeki artık ağların tek boyutlu bir modelinde skaler bloklar, türevlenebilir $g_l$ fonksiyonlarıyla $l = 0, \ldots, m-1$ için $x_{l+1} = x_l + g_l(x_l)$ hesabını yapar.
    1. Zincir kuralını kullanarak $\partial x_m / \partial x_0$ türevini $m$ çarpanlı bir çarpım olarak yazın.
    1. Çarpımı açın ve her terimi bağımlılık çizgesinde $x_0$ girdisinden $x_m$ çıktısına giden yönlü bir yolla eşleştirin. Toplam kaç yol vardır ve bunların kaç tanesi tam olarak $k$ adet $g_l$ fonksiyonundan geçer? Yol sayısını, bir geri geçişin $\partial x_m / \partial x_0$ değerini hesaplamak için ihtiyaç duyduğu çarpma sayısıyla karşılaştırın.
    1. $m = 54$ artık bloktan oluşan eğitilmiş bir ağda :citet:`Veit.Wilber.Belongie.2016`, gradyanın neredeyse tamamının $5$ ile $17$ arasında bloktan geçen yollar boyunca aktığını bulmuştur. Bu yollar tüm yolların kaçta kaçıdır? Şimdi her blok için $g_l'(x_l) = c > 0$ olduğunu varsayın. Hangi $c$ değeri yaklaşık $11$ bloktan geçen yolların $\partial x_m / \partial x_0$ türevine en büyük katkıyı yapmasını sağlar ve bu durumda $5$ ile $17$ arasında bloktan geçen yollar türevin ne kadarlık payını taşır?

<!--en:94a5ffd8-->
1. [code] **Tek hassasiyette gradyan kontrolleri.** ● Bir gradyan kontrolü, geri geçiş sonucunu $\bigl(f(w + h, x, y, z) - f(w - h, x, y, z)\bigr) / (2h)$ merkezi farkıyla karşılaştırır. $f$, $(w, x, y, z) = (1, 1, -2, 1)$ noktasındaki tam kısmi türevi $\partial f / \partial w = 73472$ olan :eqref:`eq_mdl-multi_func_def` fonksiyonu olsun.
    1. $f$ fonksiyonunu NumPy ile gerçekleştirin ve bu noktadaki merkezi farkı $h = 10^{-1}, 10^{-2}, \ldots, 10^{-12}$ değerleri için bir kez `float64`, bir kez de `float32` kullanarak hesaplayın. Her iki hassasiyet için bağıl hatayı $h$ adımına karşı log-log eksenlerde çizin; her birinde en iyi $h$ değerini ve en küçük bağıl hatayı grafikten okuyun.
    1. Merkezi farkın hatası $h^2$ mertebesinde bir kesme terimi ile $\varepsilon_{\textrm{mach}} |f| / h$ mertebesinde bir yuvarlama teriminin toplamıdır; burada makine epsilonu $\varepsilon_{\textrm{mach}}$, `float64` için yaklaşık $2.2 \times 10^{-16}$ ve `float32` için yaklaşık $1.2 \times 10^{-7}$ değerindedir. `float64` hassasiyetinden `float32` hassasiyetine geçildiğinde en iyi $h$ ve en küçük bağıl hata hangi çarpanlarla değişmelidir? Öngörülen çarpanları grafikle karşılaştırın.
    1. `float32` ile yapılan bir gradyan kontrolü, doğru bir geri geçişi yanlışlıkla reddetmemek için bağıl hatada hangi toleransı kullanabilir? Gradyan kontrolleri neden çift hassasiyette çalıştırılır?
    1. En küçük $h$ değerleri için `float32` tahmini neden tam olarak sıfır çıkar?
   :exlabel:`ex_mdl-multivariable-calculus-gradient-check`

<!--en:c1136f50-->
[Tartışmalar](https://d2l.discourse.group/t/36877)

<!--en:6517b282-->
Hesaplama Çizgelerinde Zincir Kuralı<br>**bağımlılık DAG'leri · kenar türevleri ve tam türevler · yollar üzerinden toplam · ileri kip · eşlenik türevler ve geri yayılım**

<!--en:93948f9f-->
::: {.slide title="Tek Geri Geçiş Neden Milyonlarca Pertürbasyonun Yerini Alır?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:5cfd0b5d-->
- **Pertürbasyon darboğazı:** $N = 10^8$ parametreyi tek tek oynatmak $10^8$ ayrı ileri geçiş gerektirir.

<!--en:1368ff45-->
- **Paylaşılan akış yönü alt yolları:** Erken katmanlardaki her parametrenin etkisi, skaler $f$ kaybına ulaşmak için bire bir aynı üst katmanlardan geçer.

<!--en:72a78c07-->
- **Yol çarpanlarına ayırma olarak geri yayılım:** Yol toplamı zincir kuralını $f$ çıktısından geriye doğru gruplamak, akış yönündeki her türevi tüm girdiler için yeniden kullanır.

<!--en:8eb9ca3e-->
::: {.slide title="Fonksiyonun Hesaplama Çizgesi Olarak Gösterimi"}

<!--en:438da543-->
[Yönlü Çevrimsiz Çizgeler]{.kicker}

<!--en:0932638a-->
- **Somut 4 girdili tam sayı örneği:** Dört girdi $(w, x, y, z)$, önce 1. katmandaki $a = (w + x + y + z)^2$ ve $b = (w + x - y - z)^2$ düğümlerinden, ardından 2. katmandaki $u = (a + b)^2$ ve $v = (a - b)^2$ düğümlerinden geçerek skaler çıktıyı üretir:
  $$f(u, v) = (u + v)^2$$

<!--en:67869503-->
- **Düğümler ve yönlü kenarlar:** Her düğüm bir ara değişkeni saklar; $n \to c$ yönlü kenarı ise $c$ düğümünün tanımlayıcı formülünün $n$'yi doğrudan argüman olarak aldığını gösterir.

<!--en:4504860f-->
- **Tam sayı aritmetiği:** Kare alma işlemleri tüm düğüm değerlerini ve türevleri tam sayı olarak tutar; böylece kayan nokta yuvarlaması olmadan her adımı doğrulayabiliriz.

<!--en:7affa82f-->
::: {.slide title="Pertürbasyonun Paralel Dallar Boyunca İlerletilmesi"}

<!--en:27498137-->
[Çok Değişkenli Zincir Kuralı]{.kicker}

<!--en:38f697ae-->
- **1. Ara çocuk düğümleri oynatma:** $a \mapsto a + \epsilon$ kayması $u$ düğümünü $\Delta u \approx \epsilon\frac{\partial u}{\partial a}$ kadar, $v$ düğümünü ise $\Delta v \approx \epsilon\frac{\partial v}{\partial a}$ kadar kaydırır.

<!--en:a85ed1ea-->
- **2. $f(u, v)$ doğrusal modelinde yerine koyma:** $\Delta f \approx \frac{\partial f}{\partial u}\Delta u + \frac{\partial f}{\partial v}\Delta v$.

<!--en:d98145bd-->
- **3. Paralel dalları toplama:** $\frac{\mathrm{d}f}{\mathrm{d}a} = \frac{\partial f}{\partial u}\frac{\partial u}{\partial a} + \frac{\partial f}{\partial v}\frac{\partial v}{\partial a}$.

<!--en:e6dae895-->
::: {.slide title="Kenar Türevleri (∂) ve Tam Türevler (d)"}

<!--en:1fcc4bdb-->
[Gösterim ve Anlam]{.kicker}

<!--en:77a0a0c5-->
- **Kenar türevi $\frac{\partial c}{\partial n}$:** **$c$ düğümünün diğer tüm doğrudan ebeveynleri sabit tutulurken**, çocuk düğüm $c$'nin formülünün ebeveyn $n$'ye göre yerel kısmi türevidir.

<!--en:5d5ec7d4-->
- **Tam türev (eşlenik türev) $\bar{n} = \frac{\mathrm{d}f}{\mathrm{d}n}$:** $n$ düğümü oynatıldığında ve **akış yönündeki tüm düğümler** $n \to \cdots \to f$ yönlü yollarının tamamı boyunca tepki verdiğinde nihai $f$ çıktısının toplam değişim hızıdır.

<!--en:8e055180-->
::: {.slide title="Yollar Üzerinden Toplam Olarak Genel Zincir Kuralı"}

<!--en:45b0fbda-->
[Yol Toplamı Formülü]{.kicker}

<!--en:9709fb0f-->
- **Yol toplamı zincir kuralı:** $\frac{\mathrm{d}f}{\mathrm{d}x} = \sum_{\text{paths } x \to \cdots \to f} \prod_{(u \to v)} \frac{\partial v}{\partial u}$ (her yolun kenarları boyunca çarp, paralel yollar boyunca topla).

<!--en:a9cf7fbd-->
- **Saf sıralamanın üstel şişmesi:** Her aşamada 2 paralel düğüm içeren $m$ aşamalı bir çizgede $2^m$ yol vardır; dinamik programlama (otomatik türev alma) paylaşılan düğümleri $O(|\text{Edges}|)$ zamanda çarpanlarına ayırır.

<!--en:8a58818e-->
::: {.slide title="Atlama Bağlantıları ve Çok Yollu Girişim"}

<!--en:b02ff776-->
[Çözümlü Örnek]{.kicker}

<!--en:44e25374-->
- **Atlama kenarlı 5 düğümlü bir DAG:** $p = x + y$, $q = x - y$, $r = p^2$, $s = q^2$ ve $f(r, p, s) = r + p + s$ olsun.

<!--en:c869085c-->
- **$y$'den $f$'ye üç yol:** $y \to p \to r \to f$ yolu $1 \cdot 2p \cdot 1 = 2p$, $y \to p \to f$ atlama kenarı $1 \cdot 1 = 1$ ve $y \to q \to s \to f$ yolu $1 \cdot 2q \cdot (-1) = -2q$ katkısı yapar:
  $$\frac{\mathrm{d}f}{\mathrm{d}y} = 2p + 1 - 2q = 1 + 4y$$

<!--en:404c69f0-->
- **$(x, y) = (1, 2)$ noktasında ($p = 3, q = -1$):** Üç yol toplamda $6 + 1 + 2 = 9 = 1 + 4(2)$ katkısı sağlar.

<!--en:0e5cc713-->
- **$p$ düğümünde kenar türevi ile tam türev farkı:** Doğrudan atlama kenarı ($r$ sabit tutulduğunda) $\frac{\partial f}{\partial p} = 1$ değerine sahipken, tam türev $\frac{\mathrm{d}f}{\mathrm{d}p} = 2p + 1 = 7$ olur.

<!--en:321b69d6-->
::: {.slide title="Mimari Ders: ResNet'ler ve Kapılar Yolları Biçimlendirir"}

<!--en:8db841f9-->
[Derin Öğrenme Bağlantısı]{.kicker}

<!--en:35b09515-->
- **Artık katman dizisi ($x_{l+1} = x_l + g_l(x_l)$):** Her blok birim eğimli ($1$) bir atlama kenarı ile $g_l'$ eğimli bir artık dala ayrılarak $\frac{\mathrm{d}x_m}{\mathrm{d}x_0} = \prod_{l=0}^{m-1}(1 + g_l'(x_l))$ çarpımını üretir.

<!--en:2b648add-->
- **Yol topluluğu ($2^m$ yol):** Çarpım açıldığında $k$ doğrusal olmayan bloktan geçen ve $m - k$ bloğu birim eğimle atlayan $\binom{m}{k}$ yol elde edilir (Veit vd., 2016).

<!--en:122b468d-->
::: {.slide title="İleri Geçiş ve Yerel Kenar Türevleri"}

<!--en:9b873311-->
[Elle İzleme: Adım 1]{.kicker}

<!--en:4945d9ff-->
- **$(1, 1, -2, 1)$ noktasında ileri geçiş değerleri:** 1. katman $a = 1^2 = 1$ ve $b = 3^2 = 9$ verir; 2. katman $u = 10^2 = 100$ ve $v = (-8)^2 = 64$ verir; çıktı $f = 164^2 = 26{,}896$ olur.

<!--en:ca63b1e8-->
- **14 kenar eğiminin tamamı anında bilinir:** Yerel kısmi türevler ($\partial a/\partial w = 2$, $\partial b/\partial w = 6$, $\partial u/\partial a = 20$, $\partial v/\partial a = -16$, $\partial f/\partial u = 328$) yalnızca her düğüme ve onun doğrudan ebeveynlerine bağlıdır.

<!--en:8665f67e-->
::: {.slide title="İleri Kip: Yolları Tek Girdiden Dışarı Doğru Çarpanlarına Ayırma"}

<!--en:7ce6ceb6-->
[İleri Biriktirme]{.kicker}

<!--en:e7cd3689-->
- **Tek bir girdi duyarlılığını ileri taşıma:** $w$ sabitlendiğinde $\mathrm{d}a/\mathrm{d}w = 2, \mathrm{d}b/\mathrm{d}w = 6 \implies \mathrm{d}u/\mathrm{d}w = 160, \mathrm{d}v/\mathrm{d}w = 64 \implies \mathrm{d}f/\mathrm{d}w = 328(160 + 64) = 73{,}472$ hesaplanır.

<!--en:860f9882-->
- **İleri kip neden $N$ ile kötü ölçeklenir:** $\mathrm{d}u/\mathrm{d}w$ ve $\mathrm{d}v/\mathrm{d}w$ ara teğetleri yalnızca $w$ girdisine özgüdür; bu yüzden $N$ girdi için $N$ ayrı tarama ($4 \times 6 = 24$ çarpma) gerekir.

<!--en:13504114-->
::: {.slide title="Yalın Python ile İleri Kipin Çalıştırılması"}

<!--en:f989df99-->
[Kod Doğrulaması]{.kicker}

<!--en:cd26a198-->
Python'da ileri geçişi çalıştırıp $w$ duyarlılığını ileriye taşımak, tek bir girdi için $6$ çarpma maliyetiyle $\mathrm{d}f/\mathrm{d}w = 73472$ sonucunu doğrular:

<!--en:dcf580d5-->
::: {.slide title="Yalın Python ile İleri Kipin Çalıştırılması (Devamı)"}

<!--en:f989df99-2-->
[Kod Doğrulaması]{.kicker}

<!--en:592d05ac-->
$4$ girdinin tamamı üzerinden tam gradyanı ileri kiple hesaplamak $4 \times 6 = 24$ çarpma ($N$ girdi için $N$ ayrı ileri tarama) gerektirir.

<!--en:05832826-->
::: {.slide title="Eşlenik Türevler ve Ters Kip Yol Çarpanlarına Ayırma"}

<!--en:9efce640-->
[Geri Biriktirme]{.kicker}

<!--en:8c634445-->
- **Bakış açısını ters çevirin, $f$ çıktısını sabitleyin:** $n$ düğümünün $\bar{n} = \frac{\mathrm{d}f}{\mathrm{d}n}$ **eşlenik türevini**, $\bar{f} = 1$ başlangıç değeriyle nihai $f$ çıktısının $n$ düğümüne göre tam türevi olarak tanımlayın.

<!--en:5e555481-->
- **Yolları ilk giden kenarlarına göre gruplayın:** $n$'den $f$'ye giden her yol önce $n$'nin doğrudan bir $c$ çocuğuna uğramalıdır ve $c$'den $f$'ye kalan yolların toplamı $\bar{c}$ değerini verir:
  $$\bar{n} = \sum_{c \in \mathrm{children}(n)} \bar{c}\,\frac{\partial c}{\partial n}$$

<!--en:d5d3e295-->
- **Tüm girdiler için tek bir ters tarama:** Düğümleri ters topolojik sırayla ziyaret etmek, $\bar{n}$ hesaplanmadan önce her $\bar{c}$ çocuk eşlenik türevinin hazır olmasını sağlar.

<!--en:c41ef000-->
::: {.slide title="Tüm Düğümler Boyunca Geri Taramayı İzleme"}

<!--en:ec6dc05e-->
[Elle İzleme: Adım 2]{.kicker}

<!--en:2b5a03c6-->
- **Yukarıdan aşağıya eşlenik türev özyinelemesi ($\bar{n} = \sum_c \bar{c}\frac{\partial c}{\partial n}$):** Başlangıç $\bar{f} = 1 \implies \bar{u} = \bar{v} = 328 \implies \bar{a} = 1{,}312, \bar{b} = 11{,}808$.

<!--en:1312de57-->
- **12 çarpmada 4 girdinin tamamı:** $\bar{w} = \bar{x} = 1312(2) + 11808(6) = 73{,}472$ ve $\bar{y} = \bar{z} = 1312(2) - 11808(6) = -68{,}224$.

<!--en:2eb455af-->
::: {.slide title="Yalın Python ile Geri Taramanın Çalıştırılması"}

<!--en:f989df99-3-->
[Kod Doğrulaması]{.kicker}

<!--en:1052c74e-->
$\bar{a} = 1312$ ve $\bar{b} = 11808$ üst çizgenin tamamını şimdiden özetlediğinden, eklenen her girdi en alt katmanda yalnızca $2$ çarpmaya mal olur:

<!--en:d69a416f-->
Simetri kontrolü: $w$ ve $x$ değişkenleri $a$ ile $b$'ye yalnızca $w + x$ üzerinden girdiğinden $\bar{w} = \bar{x} = 73472$ olur; benzer biçimde $y$ ve $z$ yalnızca $y + z$ üzerinden ve $b$ içinde eksi işaretiyle girdiğinden $\bar{y} = \bar{z} = -68224$ bulunur.

<!--en:fd1a39e6-->
::: {.slide title="Elle Bulunan Eşlenik Türevlerin Çerçeve Otomatik Türeviyle Doğrulanması"}

<!--en:9964fa76-->
[Çerçeve Çalıştırması]{.kicker}

<!--en:63e288a5-->
Modern otomatik türev alma motorlarının tümü bire bir bu iki aşamalı algoritmayı yürütür: ileri geçiş sırasında değerleri kaydeder ve `backward()` sırasında eşlenik türevleri biriktirir:

<!--en:427a0e63-->
Çerçeve `[73472., 73472., -68224., -68224.]` döndürerek elle yaptığımız hesapla bit düzeyinde eşleşir; çünkü her ara tam sayı IEEE 754 `float32` biçiminin tam sayı sınırı olan $2^{24} \approx 1.68 \times 10^7$ değerinin altındadır.

<!--en:61726cf6-->
::: {.slide title="Uygulama Tuzağı: Float32 ile Gradyan Kontrolleri"}

<!--en:1b718c47-->
[Sayısal Doğrulama]{.kicker}

<!--en:184a2502-->
- **Merkezi farklarda yarışan hatalar:** Kesme hatası büyük $h$ için $O(h^2)$ ile ölçeklenirken, çıkarmalı sadeleşme hatası küçük $h$ için $O(\varepsilon_{\text{mach}}|f|/h)$ ile ölçeklenir; bu da en uygun $h^\star \propto \varepsilon_{\text{mach}}^{1/3}$ adımını ve en küçük $O(\varepsilon_{\text{mach}}^{2/3})$ hatasını verir.

<!--en:fc0dffbe-->
- **`float64` neden zorunludur:** `float64` biçimi $h^\star \approx 10^{-5}$ noktasında $\sim 10^{-11}$ bağıl hataya ulaşırken, `float32` biçimi $\sim 10^{-4}$ düzeyinde takılır ve $h \le 10^{-8}$ için $w + h == w$ alt taşmasıyla sıfıra düşer.

<!--en:56d4b52f-->
::: {.slide title="Kavram Kontrolü: Hesaplama Çizgelerinde Zincir Kuralı"}

<!--en:b6d9a92f-->
[Tekrar ve Uygulama]{.kicker}

<!--en:e76c05a1-->
Hesaplama çizgeleri ve eşlenik türevler üzerine şu üç soruyu çözün:

<!--en:417a71d1-->
1. **Kenar türevi ile tam türev karşılaştırması:** $p = x + y$, $r = p^2$, $f = r + 3p$ çizgesinde $p = 4$ noktasında $\frac{\partial f}{\partial p}$ kenar türevi ve $\bar{p} = \frac{\mathrm{d}f}{\mathrm{d}p}$ tam türevi (eşlenik türev) kaçtır?

<!--en:a47c490d-->
2. **Paylaşılan ara eşlenik türev:** İki gizli birimli ($h_1, h_2$), $f = v_1 h_1 + v_2 h_2$ tahminli ve $\ell = \tfrac{1}{2}(f - t)^2$ kayıplı bir ağda hangi eşlenik türev tek bir kez hesaplanıp ağdaki her ağırlık için yeniden kullanılır?

<!--en:b73da965-->
3. **Simetri tuzağı (ağırlık ilkleme):** İki gizli birim olan $h_1 = \tanh(w_1 x + b_1)$ ve $h_2 = \tanh(w_2 x + b_2)$ özdeş biçimde ilklenirse ($w_1 = w_2$, $b_1 = b_2$, $v_1 = v_2$), geri yayılım sırasında $\bar{w}_1, \bar{w}_2$ eşlenik türevlerine ne olur?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:5bfb03e0-->
1. $r$ sabit tutulduğunda doğrudan kenar türevi $\frac{\partial f}{\partial p} = 3$ olur. Tam türev ise $p$ düğümünden çıkan her iki yolu toplar: $\bar{p} = \frac{\partial f}{\partial r}\frac{\partial r}{\partial p} + \frac{\partial f}{\partial p} = 1(2p) + 3 = 2(4) + 3 = 11$.

<!--en:29209686-->
2. $\ell$ kaybına giden her parametre yolu $f$ üzerinden geçtiğinden, $\bar{f} = \frac{\mathrm{d}\ell}{\mathrm{d}f} = f - t$ tahmin eşlenik türevi bir kez hesaplanır ve tüm parametrelerce paylaşılır.

<!--en:fb20f7c0-->
3. İki yol simetrik olduğundan her adımda $\bar{h}_1 = \bar{h}_2$, $\bar{w}_1 = \bar{w}_2$ ve $\bar{b}_1 = \bar{b}_2$ olur; dolayısıyla gradyan inişi iki birimi sonsuza dek özdeş biçimde günceller. Gizli birimler rastgele asimetriyle ilklenmelidir.

<!--en:ccb5a959-->
::: {.slide title="Özet: Hesaplama Çizgeleri ve Geri Yayılım"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:6d283e1c-->
| Kavram / yöntem | Matematiksel formül | Hesaplama ve mimari rolü |

<!--en:f1f67057-->
| **Kenar türevi ($\partial$)** | $\frac{\partial c}{\partial n}$ ($c$'nin diğer doğrudan ebeveynleri sabit) | Tek bir temel işlemin yerel duyarlılığı |

<!--en:d4f5c287-->
| **Tam türev ($\mathrm{d}$ / $\bar{n}$)** | $\bar{n} = \frac{\mathrm{d}f}{\mathrm{d}n}$ (akış yönündeki tüm düğümler tepki verir) | Nihai $f$ çıktısının ara $n$ düğümüne gerçek duyarlılığı |

<!--en:62309da6-->
| **Yol toplamı zincir kuralı** | $\frac{\mathrm{d}f}{\mathrm{d}x} = \sum_{\text{paths } x \to f} \prod_{(u \to v)} \frac{\partial v}{\partial u}$ | Atlama bağlantılı gradyan otoyollarını açıklar (ResNet'lerde $2^m$ yol) |

<!--en:dbf5df8e-->
| **İleri kip taraması** | $\dot{n} = \frac{\mathrm{d}n}{\mathrm{d}x_j} = \sum_{p \in \mathrm{parents}(n)} \frac{\partial n}{\partial p}\dot{p}$ | Tek bir girdi tohumunu ileri taşır; $N$ parametre için $N$ tarama gerekir |

<!--en:2b231e80-->
| **Ters kip (geri yayılım)** | $\bar{f} = 1$, $\bar{n} = \sum_{c \in \mathrm{children}(n)} \bar{c}\frac{\partial c}{\partial n}$ | Tek bir çıktı tohumunu geriye çeker; $N$ gradyanın tamamını $1$ taramada hesaplar |

<!--en:326e6598-->
| **Merkezi fark kontrolü** | $\frac{f(w+h)-f(w-h)}{2h} = f'(w) + O(h^2) + O(\frac{\varepsilon_{\text{mach}}}{h})$ | `float32` yuvarlama tabanından kaçınmak için `float64` ($h \approx 10^{-5}$) ile çalıştırılmalıdır |
