<!--en:546b4f5c-->
# Sayısal Çözücüler

<!--en:e43f4612-->
Bir sinir ağını eğitmiş herkes, öğrenme oranı çok büyük seçildiği için eğitimin patladığına tanık olmuştur. Keskin vadileri ve düzlükleriyle suçu kayıp yüzeyine atmak caziptir. Ne var ki aynı durum olabilecek en basit kayıp fonksiyonunda bile yaşanır. $\mathcal L(x)=25x^2$ çanağı üzerinde gradyan inişi $x\leftarrow x-\eta\cdot 50x$ adımını atar ve çanağın tek bir minimumu olup hiçbir zorluğu bulunmamasına karşın $\eta=0.04$ üzerindeki her öğrenme oranında yinelemeler sınırsızca büyür. Sorun kayıp fonksiyonu değilse nedir?

<!--en:91530045-->
Yanıt daha eski bir alandan gelir. Gradyan inişi, eğimle orantılı bir hızda yokuş aşağı inilmesini söyleyen $\dot x=-50x$ diferansiyel denkleminin adım adım çözümüdür. Bu denklem, :numref:`sec_mdl-odes-solvers` içinde çözülen sönüm denkleminin elli kat hızlandırılmış halidir ve $x(t)=e^{-50t}x_0$ tam çözümü her başlangıç noktasından sıfıra doğru sönümlenir. Euler 1768 yılında böyle bir denklemi kısa bir $h$ süresi boyunca oku izleyip ardından oku yeniden okuyarak çözmeyi önermişti; burada öğrenme oranı tam olarak $h$ rolünü oynar. Tek bir adım $x$ değerini $1-50h$ ile çarpar. $h=0.01$ için çarpan $0.5$ olur ve hesaplanan çözüm gerçek çözüm gibi sönümlenir. $h=0.05$ içinse tam çarpan $e^{-2.5}=0.08$ iken sayısal çarpan $-1.5$ olur; hesaplanan çözüm her adımda işaret değiştirerek büyür. Denklem kararlıdır ama adımlar kararlı değildir. Önceki bölümde bir denklemin özdeğerleri tam hareketi belirlemişti; burada aynı özdeğerler o hareketi ne kadar büyük bir adımın izleyebileceğine karar verir.

<!--en:fa89fc08-->
Derin öğrenme bir denklem ile onun adımları arasındaki bu farkla adım attığı her yerde karşılaşır: gradyan inişinde (:numref:`sec_gd`), bir artık ağın katmanlarında (:numref:`sec_resnet`) ve difüzyon ile akış eşleştirme modellerinin örnekleyicilerinde (:numref:`sec_diffusion-samplers`). Bir örnekleyici her adımda ağı bir ya da iki kez değerlendirdiğinden adım sayısı doğrudan üretilen bir görüntünün maliyetini belirler.

<!--en:38fc6e00-->
Adım adım ilerleyen bir çözümün ne değer taşıdığını üç soru belirler: Gerçek çözümden ne kadar sapar? Aynı iş karşılığında nasıl daha az sapabilir? Ve hataların sönümlenmek yerine büyümeye başlamasından önce bir adım ne kadar uzun olabilir? Bu üç sorunun tamamına tek bir nesnenin yanıt verdiği görülür: bir adımın çözümü çarptığı çarpan (çanak üzerindeki Euler yöntemi için bu çarpan $1-50h$ idi). Bölümün sonunda gradyan inişine geri dönecek ve daha iyi bir çözücünün eğitim için ne sağlayacağını soracağız.

<!--en:645cb1c5-->
## İleri Euler Yöntemi

<!--en:5d44593e-->
Bir yörünge, başlangıç noktası ile yol boyunca biriken hızın toplamıdır. Kısa bir adım boyunca Euler'in önerisi olabilecek en kaba yaklaşımdır: hızın adımın başındaki değerini koruduğunu varsayın. Önce bu yaklaşımın yanıtını bildiğimiz bir denklemde ne yaptığına bakalım.

<!--en:0f030a11-->
Tam yanıtın $e=2.718$ olduğu $x_0=1$ başlangıcından $T=1$ anına kadar $\dot x=x$ denklemini ele alalım. Aralığı $h=1/n$ uzunluğunda $n$ adıma bölün ve her adımda adımın başındaki hızla ilerleyin: $x\leftarrow x+hx=(1+1/n)x$. $n$ adım sonunda $x_n=(1+1/n)^n$ elde edilir. Bu, yılda $n$ kez bileşik faiz uygulanan %100 yıllık faizli bir doların ulaştığı tutardır:

<!--en:de84b685-->
| hata | 0.718 | 0.468 | 0.277 | 0.153 | 0.080 | 0.041 | 0.0037 |

<!--en:ef86f06a-->
Ardışık hataların oranları $1.53,1.69,1.82,1.90,1.95$ biçimindedir: adım sayısını iki katına çıkarmak hatayı yarıya indirmeye giderek daha çok yaklaşır. Günlük bileşik faiz bile $e$ dolardan bir sentin üçte birinden fazla eksik kalır.

<!--en:e1d340b7-->
Bu yavaş limitle daha önce de karşılaşmıştık. :numref:`sec_mdl-odes-solvers` içindeki $(\mathbf I+t\mathbf A/n)^n$ bileşik çarpımı henüz adı konulmamış Euler yöntemiydi: doğrusal bir alan boyunca $t/n$ uzunluğunda $n$ adım. Orada bulunan $(1+\lambda t/n)^n\approx e^{\lambda t}\bigl(1-\tfrac{(\lambda t)^2}{2n}\bigr)$ açılımı $\lambda t=1$ koyulduğunda bir doların hatasını verir. Bu hata yaklaşık $e/(2n)=1.36\,h$ kadardır. $h$ ile orantılı hataya birinci mertebe adını vereceğiz.

<!--en:82b26256-->
Genel bir $\mathbf f(\mathbf x,t)$ vektör alanı için $h$ adım büyüklüğü ve bundan böyle şimdiye dek atılan adımları sayan $n$ indisiyle $t_n = nh$ ızgarası üzerinde **ileri Euler** güncellemesi şöyledir:

<!--en:6aeaa37c-->
Yöntem mevcut noktadaki oku $h$ süresi boyunca izler, ardından alanı yeniden okur. Eşdeğer olarak gerçek çözümün doğrusal terimden sonra kesilmiş Taylor açılımıdır ve tek bir adımın hatası atılan ilk terimdir. Çözüm boyunca $\|\ddot{\mathbf{x}}(t)\| \le M$ sağlanıyorsa,

<!--en:bc4a5936-->
$\mathbf r_n$ kalan terimi **yerel hatadır**: gerçek çözüm üzerinden başladığında tek bir adımın kaybettiği miktar. Bizim bilmek istediğimiz ise **küresel hatadır**, yani sabit bir $T$ ufkuna kadar tüm adımlar tamamlandıktan sonra gerçek çözüme olan uzaklık. $h^2$ mertebesindeki bir yerel hata $h^2$ mertebesinde bir küresel hata vermez. $T$ anına ulaşmak $T/h$ adım sürer, yerel hatalar üst üste birikir ve her adım daha önce yapılmış hatayı büyütebilir. Böylece $h$ kuvvetlerinden biri kaybolur. İspat kısadır ve sabiti değil yapısı önemlidir.

<!--en:81759ae2-->
**Önerme (Euler yöntemi 1. mertebeden yakınsar).** *$\mathbf{f}$ alanı $\mathbf{x}$ değişkeninde $L$-Lipschitz olsun, yani tüm $\mathbf x$, $\mathbf y$ ve $t$ için $\|\mathbf f(\mathbf x,t)-\mathbf f(\mathbf y,t)\|\le L\|\mathbf x-\mathbf y\|$ sağlansın; ayrıca $\mathbf x(0)=\mathbf x_0$ başlangıcından $\dot{\mathbf x}=\mathbf f(\mathbf x,t)$ denkleminin çözümü $[0, T]$ üzerinde $\|\ddot{\mathbf{x}}(t)\| \le M$ koşuluna uysun. Bu durumda aynı başlangıçtan başlayan :eqref:`eq_mdl-ode-euler-update` Euler yinelemeleri şu sınırı sağlar:*

<!--en:b42bdd0e-->
**İspat.** $\varepsilon_n = \|\mathbf{x}_n - \mathbf{x}(t_n)\|$ olsun ve yukarıdaki Taylor özdeşliğini :eqref:`eq_mdl-ode-euler-update` güncellemesinden çıkaralım:

<!--en:d1761ff8-->
Her adım mevcut hatayı en fazla $1 + hL$ ile çarpar ve üzerine en fazla $Mh^2/2$ ekler. Yinelemeyi $\varepsilon_0 = 0$ değerinden açmak bir geometrik seriyi toplar:

<!--en:9a66f6c6-->
burada $(1 + hL)^n \le e^{nhL} \le e^{LT}$ eşitsizliği kullanılmıştır. $\blacksquare$

<!--en:9273439c-->
$[0,1]$ üzerinde $\dot x=x$ için $M=\max|\ddot x|=e$ ve $L=1$ olduğundan üst sınır $\tfrac e2(e-1)h=2.3\,h$ çıkar; gerçek $1.36\,h$ hatasına karşı doğru mertebeyi kötümser bir sabitle yakalar. Bu sınırın yapısı her çözücüde yinelenir. Adım başına $h^{p+1}$ mertebesindeki bir yerel hata, dinamiklerin eski hataları ne kadar güçlü büyüttüğünü ölçen $e^{LT}$ çarpanıyla şişirilerek $T/h$ adım sonunda $h^p$ mertebesinde bir küresel hataya dönüşür. Küresel hatası $h^p$ mertebesinde olan bir yöntemin **mertebesi** $p$ olarak adlandırılır; Euler yönteminin mertebesi $1$ değeridir.

<!--en:019c23f2-->
Sınırın kaba olan kısmı $e^{LT}$ çarpanıdır. $L$ sabiti alanın hangi yöne eğildiğini değil yalnızca ne kadar dik olduğunu kaydeder; bu yüzden üst sınır yörüngeleri birbirinden uzaklaştıran bir alan ile onları bir araya toplayan bir alanı ayırt edemez. $[0,1]$ üzerinde çanak denklemi $\dot x=-50x$ için bu çarpan $e^{50}\approx5\times10^{21}$ olur ve küçük adımlar sönümü gayet iyi izlemesine karşın bir bilgisayarın atabileceği hiçbir adımda işe yaramaz. Daralan bir alan kendine özgü bir analiz ister; mertebeyi yükselttikten sonra bu konuya döneceğiz.

<!--en:60d9f9de-->
## Runge-Kutta Yöntemleri

<!--en:276d4a4e-->
Euler yöntemi yörünge kıvrılıp uzaklaşırken adımın başındaki eğime bağlı kalır. Runge-Kutta yöntemleri ise adımın içindeki noktalarda eğimi ölçer ve bu ölçümleri birleştirir. :numref:`fig_mdl-dyn-solver-geometry`, $x=1$ noktasından başlayan $\dot x=x$ denklemi üzerinde $h=1$ büyüklüğünde tek bir adımı gösterir.

<!--en:7a3f026f-->
![$x=1$ noktasından başlayan $\dot x=x$ üzerinde $h=1$ büyüklüğünde bir adım. (a) Euler başlangıç eğimini izler ve $2$ noktasına varır. (b) Orta nokta yöntemi yalnızca oradaki $1.5$ eğimini ölçmek üzere yarım adım atar ve $2.5$ noktasına varır. (c) RK4 dört eğim ($1$, $1.5$, $1.75$ ve $2.75$) ölçer, bunları $\tfrac16(1,2,2,1)$ ağırlıklarıyla ortalar ve $2.708$ noktasına varır; tam değer ise $e=2.718$ sayısıdır.](../img/mdl-dyn-solver-geometry.svg)

<!--en:30fba58b-->
### Orta Nokta, Heun ve RK4

<!--en:3fb3d4fc-->
En basit iyileştirme olan **orta nokta yöntemi**, yalnızca orta noktadaki eğimi ölçmek amacıyla yarım bir Euler adımı atar ve ardından gerçek adımı o eğimle gerçekleştirir. Zamana bağlı olmayan bir alanı $\mathbf f(\mathbf x)$ ile yazarsak güncelleme $\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}\!\left(\mathbf{x}_n + \tfrac{h}{2}\mathbf{f}(\mathbf{x}_n)\right)$ biçimindedir. Tek boyutta tek satırlık bir Taylor açılımı bunun neden işe yaradığını gösterir:

<!--en:9ac2361f-->
Gerçek çözümün açılımı $\ddot{x} = \tfrac{d}{dt} f(x(t)) = f' f$ olmak üzere $x(t+h) = x + h\dot{x} + \tfrac{h^2}{2}\ddot{x} + O(h^3)$ olduğundan $h^2$ terimi artık eksik değil tam olarak doğrudur. Adım başına iki alan değerlendirmesiyle yerel hata $O(h^3)$, küresel mertebe ise $2$ olur.

<!--en:e7c79286-->
Orta nokta yöntemi ilk değerlendirmesini yarım bir adıma harcar. **Heun yöntemi** bunun yerine tam boy bir deneme Euler adımı atar ve adımın iki ucundaki eğimlerin ortalamasını alır:

<!--en:da5f42f5-->
Orta nokta yöntemi bir integral için orta nokta kuralıysa bu yöntem de yamuk kuralıdır. Aynı Taylor satırı yine iki değerlendirme karşılığında aynı $2$ mertebesini verir. İkisi arasından özellikle akılda tutulması gereken Heun yöntemidir; çünkü pek çok difüzyon örnekleyicisi onu kullanır (:numref:`sec_diffusion-samplers`).

<!--en:7943ba0a-->
Dört eğim ölçümü bilimsel hesaplamanın standart genel amaçlı yöntemi olan ve geçmişi Kutta'nın 1901 yılındaki çalışmasına uzanan **klasik Runge-Kutta (RK4)** yöntemini verir:

<!--en:e6175620-->
Güncelleme dört eğim ölçümünün ortalamasını alırken orta noktadaki iki ölçüme ikişer kat ağırlık verir. Bunlar kübik polinomları tam entegre eden $\int_a^b g \approx \tfrac{b-a}{6}\bigl(g(a) + 4g(\tfrac{a+b}{2}) + g(b)\bigr)$ Simpson kuralının ağırlıklarıdır; yalnızca orta noktanın payı iki ölçüm arasında bölüştürülmüştür.

<!--en:811dac54-->
### Kararlılık Fonksiyonu

<!--en:0f1418a3-->
Peki neden $4$. mertebe? Doğrusal bir alanda yanıt tek bir hesapla çıkar. $\lambda$ gerçel ya da karmaşık olmak üzere $\dot y=\lambda y$ skaler denklemini ele alın. *Test denklemi* olarak bilinen bu denklem tüm doğrusal alanları aynı anda temsil eder: $\dot{\mathbf x}=\mathbf A\mathbf x$ sisteminin her modu, $\lambda$ değeri $\mathbf A$ matrisinin bir özdeğeri olmak üzere bu denkleme uyar (:numref:`sec_mdl-odes-solvers`). Gerçek çözümü $h$ süresi boyunca $e^{h\lambda}$ çarpanını kazanır. Her sayısal yöntem ise adım başına $y$ değişkenini $z=h\lambda$ çarpımının sabit bir fonksiyonuyla çarpar ve biz bu fonksiyonu doğrudan $e^z$ ile karşılaştırabiliriz.

<!--en:c529b63f-->
**Önerme (kararlılık fonksiyonları).** *Test denklemi üzerinde $z=h\lambda$ olmak üzere her yöntemin tek bir adımı $y$ değişkenini kendi $R(z)$ **kararlılık fonksiyonuyla** çarpar:*

<!--en:e2bd3ed2-->
**İspat.** RK4 için dört ölçüm, her biri bir öncekinin yerine konulmasıyla elde edilen $k_1=\lambda y$, $k_2=\lambda y(1+\tfrac z2)$, $k_3=\lambda y(1+\tfrac z2+\tfrac{z^2}4)$ ve $k_4=\lambda y(1+z+\tfrac{z^2}2+\tfrac{z^3}4)$ ifadeleridir. Güncelleme $y+\tfrac z6\left(6+3z+z^2+\tfrac{z^3}4\right)y$, yani belirtilen polinom ile $y$ değişkeninin çarpımı olur. Euler için $y+zy$, orta nokta yöntemi için $y+h\lambda(y+\tfrac z2y)$ ve Heun için $y+\tfrac z2(y+(1+z)y)$ elde edilir; son ikisi de $(1+z+\tfrac{z^2}2)y$ ifadesine eşittir. $\blacksquare$

<!--en:606372e4-->
Her $R$ fonksiyonu tam çarpan $e^z$ serisinin yöntemin mertebesinde kesilmiş Taylor polinomudur. RK4 için $e^z-R_{\textrm{RK4}}(z)=z^5/120+O(z^6)$ olduğundan bu denklemde bir adım $O(h^5)$, $T/h$ adım ise $O(h^4)$ hata yapar. Dört kez sürekli türevlenebilir ve $\mathbf x$ değişkeninde Lipschitz olan doğrusal olmayan alanlar için daha uzun bir Taylor eşleştirmesi aynı mertebeleri verir: orta nokta ve Heun yöntemleri $2$., RK4 ise $4$. mertebedendir :cite:`Hairer.Norsett.Wanner.1993`. Bunu burada kanıtlamıyoruz; iç içe geçmiş dört değerlendirmenin açılımı sayfalar doldurur ve çok az şey öğretir. Bu bölümden saklanması gereken temel nesne kararlılık fonksiyonudur. $z=0$ yakınında $e^z$ fonksiyonunu ne kadar yakından izlediği yöntemin doğruluğunu, sıfırdan uzakta ne kadar büyüdüğü ise hangi adımların kararlı kalacağını belirler.

<!--en:f6b8e29a-->
### Eşit Maliyette Mertebe

<!--en:4b9f8926-->
Geriye mertebeleri ölçmek ve yöntemleri aynı sayıda alan değerlendirmesinde karşılaştırmak kalıyor. Zamana bağlı olmayan bir `f` alanı için ailenin iki uç üyesi kodda yalnızca birkaç satır tutar.

<!--en:565e2302-->
Çift logaritmik eksenlerde $\textrm{error} \approx C h^p$ bağıntısı $p$ eğimli bir doğrudur; dolayısıyla ölçülen eğimler $1$ ve $4$ olmalıdır. Bunu özdeğerleri $-0.5\pm\mathrm i$ olan :numref:`fig_mdl-dyn-ode-field` içindeki $\dot{\mathbf x}=\mathbf A\mathbf x$ sarmalında sınıyoruz. Sarmal üzerindeki bir nokta birim hızla dönerken $\tfrac12$ hızıyla boy kaybeder; dolayısıyla $\mathbf x_0=(2,0)$ noktasından $T=2$ anındaki tam durum $0.736$ uzunluğundaki $e^{-1}(2\cos 2,\,2\sin 2)=(-0.306,\,0.669)$ vektörüdür (:numref:`sec_mdl-odes-solvers`).

<!--en:2a614077-->
Doğrusal bir alanda eğimler kadar sabitleri de önceden kestirebiliriz. Sarmal üzerinde her iki çözücünün bir adımı da tıpkı gerçek hareket gibi bir dönme ile yeniden ölçeklemenin bileşimidir. Çarpanı her modda belirli bir kesir kadar şaşan bir çözücü, gerçek uç noktanın $0.736$ uzunluğunun aynı kesri kadar hata yapar. Euler için bu kesir bileşik faiz hesabında bulunan $|\lambda T|^2/(2n)$ değeridir. Burada $|\lambda T|^2=5$ olduğundan Euler uzunluğun $2.5/n$ kadarı, yani $1.84/n$ kadar şaşmalıdır.

<!--en:ada0ab01-->
RK4 için kesir doğrudan kararlılık fonksiyonundan gelir. Tek bir adım $|z|=|\lambda T|/n=\sqrt5/n$ olmak üzere $|z|^5/120$ kesri kadar şaşar ve $n$ adımın hataları toplanır. Toplam hata uzunluğun $5^{5/2}/(120\,n^4)$ kadarı, yani $0.343/n^4$ olur. Kod hücresi adımı $8$ adımdan $512$ adıma kadar altı kez yarıya böler.

<!--en:182a4789-->
Uydurulan doğruların eğimleri $1.04$ ve $4.02$ çıkar; bu değerlerin $1$ ve $4$ değerlerinin biraz üzerinde kalmasının nedeni uyum hesabının açılımlardaki bir sonraki terimlerin hâlâ hissedildiği $h=0.25$ kadar kaba adımları da içermesidir. $512$ adımda hatalar $1.84/n$ ve $0.343/n^4$ formüllerinin öngördüğü üzere $3.6\times10^{-3}$ ve $5.0\times10^{-12}$ düzeyindedir. Ne var ki eğimler maliyeti gizler. RK4 alanı adım başına dört kez okuduğundan adil bir karşılaştırma ona dörtte bir adım verir. Aynı $512$ alan değerlendirmesiyle, yani $128$ adımla RK4, Euler yönteminin altı büyüklük mertebesi altına inerek $1.3\times10^{-9}$ hatasına ulaşır. Euler'in $1.84/n$ yasası bu düzeye erişmek için bir milyardan fazla adım ister. Genel olarak $p$ mertebeli bir yöntem $\varepsilon$ düzeyinde bir hata için $\varepsilon^{-1/p}$ ile orantılı sayıda adıma ihtiyaç duyar.

<!--en:55edef41-->
Pratik çözücüler ayrıca ilerlerken adım büyüklüğünü kendileri seçer. Dormand-Prince gibi bir *gömülü çift*, aynı alan değerlendirmelerinden $4$. ve $5$. mertebeden iki çözüm üretir ve aralarındaki farkı yerel hatanın tahmini olarak alır :cite:`Dormand.Prince.1980`. Ardından bu tahminin büyük olduğu yerde adımı kısaltır, küçük olduğu yerde uzatır. Alıştırma :exref:`ex_mdl-odes-solvers-adaptive-steps` bu türden en basit denetleyiciyi kurar.

<!--en:6207ca76-->
Tüm bu yöntemler her adıma sıfırdan başlar ve bir önceki adımın ölçtüğü eğimleri çöpe atar. *Çok adımlı* bir yöntem ise onları saklar. En basiti olan iki adımlı **Adams-Bashforth yöntemi**, alanı adım başına yalnızca bir kez okur ve son iki okumadan dışdeğerleme yapar:

<!--en:8f796d9e-->
Köşeli parantez içindeki ifade $\mathbf f(\mathbf x_n)+\tfrac12[\mathbf f(\mathbf x_n)-\mathbf f(\mathbf x_{n-1})]$ biçimindedir; yani son iki okumadan geçen doğrunun yarım adım daha ileriye uzatılmasıdır. Bu ifade gelecek adımın ortasındaki eğimin bir tahminidir; dolayısıyla orta nokta eğiminin ikinci bir değerlendirme yerine bellekten alındığı bir orta nokta yöntemidir ve Euler maliyetine $2$. mertebe doğruluk verir. Karşılığında iki şey kaybedilir: İlk adımın öncülü olmadığından tek adımlı bir yöntemle atılması gerekir; ayrıca $\tfrac32$ ve $-\tfrac12$ ağırlıkları yalnızca eşit adımlar için geçerlidir ve adım büyüklüğü değiştiğinde yeniden hesaplanmalıdır. Tek bir değerlendirmenin büyük bir ağ üzerinden tam bir geçiş olduğu durumlarda sağlanan tasarruf her iki külfete de ağır basar; :numref:`sec_diffusion-samplers` içindeki çok adımlı örnekleyiciler tam bu adım üzerine kuruludur.

<!--en:eaa695e8-->
## Katılık ve Örtük Yöntemler

<!--en:eb60392d-->
Mertebe, bir adım küçük olduğunda ne kadar doğru olduğunu ölçer. Kararlılık ise bambaşka bir soru sorar: birçok adımın hataları zamanla sönümlenir mi yoksa katlanarak büyür mü? Euler ve RK4 için bu sorunun yanıtı ne kadar düşük doğrulukla yetinirsek yetinelim adım büyüklüğüne bir üst sınır koyar.

<!--en:ad8c863b-->
Sorunu sergileyen en küçük sistem $(1,1)$ noktasından başlayıp $T=1$ anına kadar izlenen ayrık iki modlu $\dot{\mathbf x}=\mathrm{diag}(-50,-1)\,\mathbf x$ sistemidir. O ana gelindiğinde hızlı mod $e^{-50}\approx10^{-22}$ değerine sönümlenmiş, yavaş mod ise $e^{-1}=0.368$ değerine gelmiştir. $t\approx0.1$ sonrasından itibaren geriye yalnızca yavaş mod kalır ve $h=0.1$ büyüklüğündeki adımlar onu rahatça izleyebilir. Gelgelelim hızlı koordinat, girişteki $\dot x=-50x$ denklemidir ve Euler yöntemi integral aldığımız sürece onu her adımda $1-50h$ ile çarpmaya devam eder. Bazı Jacobi özdeğerleri ilgilenilen çözümün değişim hızına kıyasla büyük negatif gerçel kısımlara sahip olduğunda sisteme **katı** (stiff) denir: çoktan yok olup gitmiş bir mod adım büyüklüğünü belirlemeyi sürdürür.

<!--en:10b3cea0-->
Hangi adımlara izin vardır? Yanıtı kararlılık fonksiyonu verir. Çözümü ancak ve ancak $\operatorname{Re}\lambda<0$ olduğunda sönümlenen $\dot y=\lambda y$ test denkleminde bir yöntem $n$ adım sonunda $y_0$ değerini $R(z)^ny_0$ değerine dönüştürür. Dolayısıyla hesaplanan mod ancak ve ancak $|R(z)|<1$ ise sönümlenir. İleri Euler için bu koşul $|1+z|<1$, gerçel bir $\lambda<0$ içinse $-2<h\lambda<0$ ya da

<!--en:05b129df-->
biçimindedir. Çanak örneğinde $2/|\lambda|=2/50=0.04$ değeri, girişteki yinelemelerin aşılması halinde büyümeye başladığı öğrenme oranı sınırıdır.

<!--en:e55b4c44-->
Bu sınırın altında Euler yönteminin genel hata sınırında eksik olan şeye, yani daralan bir alana özgü analize de kavuşuruz. Genel ispatın ancak $1+hL$ ile sınırlayabildiği çarpan yerine artık her adım daha önce yapılmış hatayı $|1+h\lambda|<1$ ile çarpar. $h\le1/|\lambda|$ için o ispattaki geometrik toplam $1/(h|\lambda|)$ değerinin altında kalır ve hata sınırı üstel teriminden arınmış biçimde $Mh/(2|\lambda|)$ olur. $M=2500$ olan $x_0=1$ başlangıçlı çanak denkleminde bu sınır $25\,h$ değeridir ve gerçek hatanın üç katı içinde kalır.

<!--en:19b1ec62-->
### Geri Euler Yöntemi

<!--en:31d5282a-->
Daha kısa adım atmak çıkış yollarından biridir. İkinci yol ise ilk bakışta tuhaf görünür: Euler adımını adımın *sonundaki* eğimle atın,

<!--en:06eda6da-->
Bu yöntem **geri Euler** yöntemidir. Bilinmeyen $\mathbf x_{n+1}$ her iki tarafta da yer alır; yöntemin ne başardığını görene dek bu zahmeti bir kenara bırakıyoruz.

<!--en:1b9fb10a-->
**Önerme (geri Euler her adım büyüklüğünde kararlıdır).** *$\operatorname{Re}\lambda<0$ koşulunu sağlayan test denklemi üzerinde geri Euler yönteminin kararlılık fonksiyonu $R(z)=1/(1-z)$ biçimindedir ve her $h>0$ adımı için $|R(z)|<1$ sağlanır.*

<!--en:a485a3d3-->
**İspat.** Tek bir adım $y_{n+1}=y_n+h\lambda y_{n+1}$ olduğundan $y_{n+1}=y_n/(1-z)$ bulunur ve $\operatorname{Re}z<0$ iken $|1-z|\ge\operatorname{Re}(1-z)=1-\operatorname{Re}z>1$ eşitsizliği geçerlidir. $\blacksquare$

<!--en:37d55f17-->
Bunun nedeni cebire başvurmadan da görülebilir. İleri Euler durduğu noktadaki eğimle dışdeğerleme yapar ve dik bir mod üzerinde uzun bir adım boyunca sabit tutulan o eğim çözümü sıfırın çok ötesine fırlatır. Geri Euler ise kendi eğimi bizi bulunduğumuz noktaya geri getirecek olan hedef noktayı arar. Neredeyse tamamen sönümlenmiş bir noktanın eğimi neredeyse sıfırdır; dolayısıyla hiçbir adım hedefi aşacak kadar uzun olamaz.

<!--en:6a77b7b3-->
Şimdi gelelim az önce ertelediğimiz zahmete: vektör alanı henüz bilinmeyen bir noktada değerlendirildiğinden her adım çözülmesi gereken bir denklemdir; alan doğrusalsa bir doğrusal denklem sistemi, değilse birkaç Newton yinelemesi gerektirir (Alıştırma :exref:`ex_mdl-odes-solvers-stiff-newton`). Bu tür yöntemlere *örtük* (implicit), yeni durumu doğrudan bir formülle hesaplayan Euler ve RK4 gibi yöntemlere ise *açık* (explicit) yöntemler denir. Açık bir yöntemin adım büyüklüğünü doğruluk değil de kararlılık sınırladığında örtük bir adım gerektirdiği denklem çözümüne fazlasıyla değer.

<!--en:dfc130dd-->
Şimdi her iki yöntemi beş farklı adım büyüklüğünde iki modlu sistem üzerinde çalıştırıyoruz; geri Euler adım başına bir doğrusal sistem çözüyor. Okur ilk satırı şimdiden tahmin edebilir: $h=0.1$ değerinde ileri Euler hızlı koordinatı on kez $1-5=-4$ ile çarpar.

<!--en:1efc0272-->
$h=0.1$ adımında her iki yöntem de yavaş modu gerçek değerin yaklaşık $5\%$ yakınında tutar ($0.368$ karşısında $0.349$ ve $0.386$); bu doğruluk pek çok amaç için yeterlidir. Ne var ki ileri Euler gerçek değeri $10^{-22}$ olan hızlı bileşen için $4^{10}\approx10^6$ döndürür. $h=0.05$ adımında çarpanı yirmi kez uygulanan girişteki $-1.5$ değeridir. $h=0.04$ adımında çarpan $-1$ olur ve hızlı bileşen hiç küçülmeden her adımda işaret değiştirir. ($h=0.02$ satırındaki sıfır tamdır: orada $1-50h=0$ olur ve tek bir adım hızlı modu tamamen siler.) İleri Euler $h<0.04$ koşuluna muhtaçtır; bu adımda ise yavaş modu zaten yaklaşık $2\%$ hata içindedir. Biz $5\%$ doğruluk istemiştik ama kararlılık bizi $2\%$ hesaplamaya zorladı.

<!--en:ae40c71a-->
Geri Euler her adım büyüklüğünde kararlıdır. Yavaş moddaki hatası birinci mertebeden bir yöntemin $O(h)$ hatasıdır; yani kararlılık beraberinde otomatik olarak yüksek doğruluk getirmez.

<!--en:fded8e25-->
### Kararlılık Bölgeleri

<!--en:c5efb513-->
İleri Euler'in bir adım büyüklüğü sınırı varken geri Euler'in yoktur. Peki diğer yöntemler nerede durur? Karmaşık $z$ düzleminin tek bir çizimi hepsini bir arada gösterir. Bir yöntemin **kararlılık bölgesi**, güncellemesinin sönümlendiği $\{z:|R(z)|<1\}$ kümesidir. Kararlılık bölgesi açık sol yarı düzlemin ($\operatorname{Re}z<0$) tamamını içeriyorsa yöntem **A-kararlıdır**: adım ne olursa olsun sönümlenen her modu sayısal olarak da sönümlendirir :cite:`Dahlquist.1963`. Geri Euler'in bölgesi $+1$ merkezli kapalı birim diskin dışı olduğundan geri Euler A-kararlıdır.

<!--en:a0efdaf4-->
:numref:`fig_mdl-dyn-stability-regions` incelenen örnekleri düzlem üzerinde işaretler. Girişteki $\dot x=-50x$ denklemi üzerinde $h=0.05$ adımı Euler diskinin dışındaki $z=-2.5$ noktası, $h=0.01$ adımı ise diskin içindeki $z=-0.5$ noktasıdır. $\lambda=-0.5\pm\mathrm i$ özdeğerli sarmal $|1+z|^2=(1-h/2)^2+h^2$ verir ve bu değer ancak ve ancak $h<0.8$ iken $1$ sınırının altındadır; $h=0.8$ değerinde $-0.4\pm0.8\,\mathrm i$ noktaları çemberin tam üzerine düşer. Saf bir dönme $z$ değerini Euler diskine yalnızca orijinde teğet olan sanal eksen üzerine koyar; bu yüzden ileri Euler sönümsüz bir salınımı her adım büyüklüğünde büyütür (Alıştırma :exref:`ex_mdl-odes-solvers-rotating-modes` ve Alıştırma :exref:`ex_mdl-odes-solvers-symplectic-euler`). :numref:`subsec_mdl-ode-driven-linear` içindeki $e^{z}$ tam adımının modülü tüm sol yarı düzlemde birin altındadır; geri Euler'in taklit ettiği, ileri Euler'in ise edemediği davranış tam olarak budur.

<!--en:88e11a72-->
![$\dot{y} = \lambda y$ test denklemi için karmaşık $z = h\lambda$ düzlemindeki kararlılık bölgeleri; sönümlenen bir mod sol yarı düzlemde yer alır. İleri Euler yalnızca gerçel kesiti $-2 < h\lambda < 0$ olan $\lvert 1 + z \rvert < 1$ diskinin içinde sönümlenir; RK4 bu bölgeyi gerçel eksende $\approx -2.79$ noktasına uzanan loblu bir bölgeye genişletir; geri Euler ise $+1$ çevresindeki disk dışında her yerde, özellikle de tüm sol yarı düzlemde kararlıdır (A-kararlılığı). İşaretli noktalar girişteki $h=0.05$ adımı, $h=0.01$ adımı ve Euler diskinin sınırında yer alan $h=0.8$ sarmal adımıdır.](../img/mdl-dyn-stability-regions.svg)

<!--en:16211bed-->
Kaç aşamalı olursa olsun hiçbir açık Runge-Kutta yöntemi A-kararlı değildir. Kararlılık fonksiyonu $R$ bir polinomdur (Alıştırma :exref:`ex_mdl-odes-solvers-rotating-modes`) ve sabit olmayan her polinom $z$ negatif gerçel eksen boyunca sonsuza giderken sınırsızca büyür. Dolayısıyla mertebeyi yükseltmek katılığı tedavi etmez. RK4 yönteminin bölgesi gerçel eksen üzerinde $R_{\textrm{RK4}}(z)=1$ denkleminin negatif kökü olan $z=-2.79$ noktasında sona erer. Çanak denkleminde Euler'in $0.04$ sınırına karşılık $h<2.79/50=0.056$ adımına izin verir ama alanı adım başına dört kez okur. İşte bu yüzden örtük yöntemler katı alanlara saklanırken diğer her yerde açık yöntemler varsayılan tercihtir. Bu kitabın okurlarının en sık karşılaştığı katı alan, eğriliği bazı doğrultularda büyük, bazı doğrultularda küçük olan bir kayıp fonksiyonunun gradyanıdır.

<!--en:cfd6ef4d-->
## Bir Çözücü Olarak Gradyan İnişi

<!--en:b47892d7-->
Giriş tek bir koordinatı ele almıştı. Birden çok koordinat olduğunda aynı çarpan Hesse matrisinin her özdeğeri için bir kez ortaya çıkar. Bir $\mathcal L$ kaybı üzerinde her an negatif gradyan yönünde sürekli yokuş aşağı ilerlemek **gradyan akışıdır**:

<!--en:9553715e-->
bu alan $\mathcal L$ fonksiyonunun kritik noktalarında sıfırlanır ve yörüngeleri boyunca kayıp yalnızca düşer: $\tfrac{d}{dt}\mathcal L(\mathbf{x}(t)) = \nabla \mathcal L^\top \dot{\mathbf{x}} = -\|\nabla \mathcal L\|^2 \le 0$. $\eta$ öğrenme oranlı $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \nabla \mathcal L(\mathbf{x}_k)$ gradyan inişi ise bu akış üzerinde $h = \eta$ adımlı :eqref:`eq_mdl-ode-euler-update` ileri Euler yöntemidir.

<!--en:851035c2-->
:numref:`sec_mdl-gradient-based-optimization`, Hesse matrisi $\mathbf H$ olan bir karesel fonksiyon üzerinde $\eta<2/\lambda_{\max}(\mathbf H)$ öğrenme oranı tavanını türetir ve bu tavanın altındaki yakınsama hızını inceler. Hız incelemesini burada tekrarlamıyoruz. Tavanı ise üç ok adımıyla bir kez daha türetiyoruz; çünkü çözücü bakış açısının kattığı asıl yenilik bu türetim yoludur. Hesse matrisi $\mathbf H$ olan bir $\mathbf x^\star$ minimumundan olan yerdeğiştirmeyi $\boldsymbol\delta=\mathbf x-\mathbf x^\star$ ile yazalım. Minimum yakınında akış doğrusallaşır ve $\mathbf H$ matrisinin her $\lambda_i$ özdeğeri test denkleminin bir kopyası olarak $-\lambda_i$ hızlı sönümlenen bir moda dönüşür:

<!--en:f96333d6-->
Öğrenme oranı tavanı böylece en dik modun $z=-\eta\lambda_{\max}=-2$ noktasında ulaştığı Euler kararlılık diskinin sınırıdır. İlk ok Hesse matrisini sabit tutar; dolayısıyla tavan karesel bir kayıp hakkındaki bir yargıdır. Bir sinir ağında ise Hesse matrisi eğitim sırasında hareket eder ve tavanın üzerindeki bir çalıştırma çoğu zaman patlamaz: en büyük özdeğeri $2/\eta$ düzeyine doğru geri çekilir ve kayıp her adımda olmasa bile uzun vadede düşmeyi sürdürür (:numref:`subsec_mdl-edge-of-stability`).

<!--en:71f04f56-->
Bu okuma doğruysa tavan doğrudan Euler yönteminden kaynaklanıyordur ve başka bir çözücünün başka bir tavanı olmalıdır. Bu öngörüyü :numref:`sec_mdl-gradient-based-optimization` içinde öğrenme oranının tarandığı $\mathbf H=\mathrm{diag}(10,1)$ matrisli $\mathcal L(\mathbf x)=\tfrac12\mathbf x^\top\mathbf H\mathbf x$ vadisinde sınayalım (o bölüm düz koordinatı ilk sıraya yazar). $\dot{\mathbf x}=-\mathbf H\mathbf x$ gradyan akışının $-10$ hızlı dik bir modu ve $-1$ hızlı düz bir modu vardır. $(1,1)$ noktasından başlayarak üç çözücüyle $\eta$ büyüklüğünde $100$ adım atıyoruz. İleri Euler, tavanı $2/10=0.2$ olan gradyan inişidir. RK4 adım başına gradyanı dört kez okur ve kararlılık bölgesi gerçel eksende $-2.79$ noktasına uzandığından (:numref:`fig_mdl-dyn-stability-regions`) tavanı $0.279$ olmalıdır. $\mathbf x_{k+1}=(\mathbf I+\eta\mathbf H)^{-1}\mathbf x_k$ geri Euler yönteminin ise hiçbir tavanı olmamalıdır. Kod hücresi her çalıştırma için bir adımın iki modu çarptığı $R(-10\eta)$ ve $R(-\eta)$ çarpanlarını ve $100$ adım sonundaki yineleme vektörünün uzunluğunu yazdırır. Çarpanlar birim matrise tek bir adım uygulanarak doğrudan ölçülür.

<!--en:fc2b09ff-->
Her çözücünün kendi kararlılık bölgesinin bittiği yerde kendi tavanı vardır. İleri Euler $\eta=0.19$ değerinde $-0.9$ dik mod çarpanıyla yakınsar, $\eta=0.21$ değerinde ise $-1.1$ çarpanıyla ıraksar. RK4 $\eta=0.27$ değerinde hâlâ yakınsar ve $0.29$ değerinde ıraksar. Geri Euler hem gradyan inişinin tavanının üzerindeki $\eta=0.25$ değerinde hem de her ikisinin çok üzerindeki $\eta=25$ değerinde yakınsar; üstelik ikinci durumda çarpanları $0.004$ ile $0.038$ olur ve yüz adım sonunda yinelemeden ölçülebilir hiçbir büyüklük kalmaz. Giriş bölümü sorun kayıp fonksiyonu değilse nedir diye sormuştu. Yanıt, tavanın bir bölüm olduğudur: Paydasını $\lambda_{\max}$ ile kayıp fonksiyonu, payını ise ileri Euler için $2$, RK4 için $2.79$ olmak üzere çözücü verir. Geri Euler'in ise hiçbir tavanı yoktur.

<!--en:ff23c38a-->
Öyleyse ağları RK4 ile mi eğitmeliyiz? Hayır. Tavanı $1.4$ kat daha yüksektir ama her adımı dört gradyan harcar; dolayısıyla her gradyan değerlendirmesi akışı gradyan inişindeki $0.2$ birime karşılık en fazla $0.07$ birim ilerletir. Fazladan hesaplanan gradyanlar gradyan akışının yolunu daha sadık biçimde izlemeye yarar; oysa bir optimize edicinin yolla işi yoktur, istediği tek şey yolun bittiği noktadır. Kaldı ki yoldan ayrılmak salt bir hata da değildir. Gradyan inişinin yinelemeleri $\eta$ cinsinden ikinci mertebeye kadar büyük gradyanları cezalandıran değiştirilmiş bir kaybın akışını izler; yani Euler yönteminin bir çözücü olarak yaptığı hata örtük bir düzenlileştirici gibi çalışır (Alıştırma :exref:`ex_mdl-odes-solvers-implicit-gradient-regularization`).

<!--en:07317821-->
İki yöntem başarısız olurken de farklı davranır. Euler'in dik mod çarpanı kararlı aralığı $-1$ üzerinden terk eder ve yineleme her seferinde daha yükseğe konmak üzere vadi tabanının bir yakasından öbürüne sıçrar. RK4 yönteminin çarpanı ise tüm gerçel eksende pozitiftir ve kararlı aralığı $+1$ üzerinden terk eder: $\eta=0.29$ değerinde çarpan $1.187$ olur ve yineleme bir kez bile işaret değiştirmeden minimumdan yürüyüp uzaklaşır. Zikzak hareketi de Euler yöntemine özgüdür. Bunun alışıldık çaresi olan momentum ise bambaşka bir denklemi çözer: Polyak'ın ağır top yöntemi, kütleli ve sürtünmeli bir topun hareket denklemi olan $m\ddot{\mathbf x}+c\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$ sistemini ayrıklaştırır :cite:`Polyak.1964` (Alıştırma :exref:`ex_mdl-odes-solvers-heavy-ball-ode`).

<!--en:59ac732b-->
Geri Euler adım büyüdükçe daha da iyileşir; çünkü $1/(1+\eta\lambda_i)$ çarpanları küçülür. Buradaki pürüz denklem çözümüdür. $\mathbf x_{k+1}=\mathbf x_k-\eta\nabla\mathcal L(\mathbf x_{k+1})$ adımı, $\mathcal L(\mathbf x)+\tfrac1{2\eta}\|\mathbf x-\mathbf x_k\|^2$ fonksiyonunun gradyanının $\mathbf x_{k+1}$ noktasında sıfırlandığını söyler; dışbükey bir kayıp için bu, :numref:`subsec_mdl-proximal-operators` içindeki $\mathrm{prox}_{\eta\mathcal L}(\mathbf x_k)$ proksimal adımının doğrudan kaybın kendisine uygulanmasıdır. Karesel vadimizde bu tek bir doğrusal sistemdir. Bir sinir ağında ise her adımda başlı başına bir optimizasyon problemidir ve büyük $\eta$ değerlerinde en başta çözmek üzere yola çıktığımız problemin ta kendisine dönüşür.

<!--en:326727c5-->
İncelediğimiz vadi, $50$ ve $1$ oranları yerine $10$ ve $1$ oranlarıyla, $h$ yerine de $\eta$ ile :numref:`sec_mdl-stiffness-implicit` içindeki katı sistemin daha yumuşak bir biçimidir. $\eta<0.2$ koşulunu sağlayan her öğrenme oranında gradyan inişinin $1-\eta$ düz mod çarpanı $0.8$ üzerinde kalır (tablo $\eta=0.19$ için $0.81$ yazdırır); dolayısıyla dik doğrultu ne kadar hızlı ilerlerse ilerlesin düz doğrultu her adımda uzunluğunun beşte birinden azını kaybeder. Genel durumda adım başına $2\lambda_{\min}/\lambda_{\max}$ kesrinden azını kaybeder ki koşul sayısı $1000$ olduğunda bu oran beş yüzde birdir. Kararlılık $\lambda_{\max}$ üzerinden $\eta$ değerini sabitler, ardından $\lambda_{\min}$ hızı belirler; kısacası Hesse matrisinin koşul sayısı gradyan akışının katılığıdır. Karesel bir kayıpta ıraksayan öğrenme oranı bir çözücü kararsızlığıdır.

<!--en:6a75e3de-->
Bu bölümdeki her vektör alanının özdeğerlerini daha ilk adımı atmadan önce biliyorduk; çünkü alanı kendi elimizle yazmıştık. Bir sinir ağından oluşan vektör alanı ise böyle hazır bir özdeğer listesiyle gelmez. :numref:`sec_mdl-neural-odes-cnf`, Euler adımlarının yerini katmanların aldığı öğrenilmiş bir alanı doğrudan modelin kendisi olarak ele alır ve böyle bir modelin nasıl eğitildiğini, bir olasılık yoğunluğuna ne yaptığını sorar.

<!--en:30ac03ff-->
## Özet

<!--en:3d6884e8-->
Sayısal bir çözücü sürekli bir yörüngeyi ayrık adımlarla değiştirir ve iki temel özellikle değerlendirilir. Mertebesi $p$, adım küçüldükçe hatanın ne kadar hızlı düştüğünü söyler: $O(h^{p+1})$ büyüklüğündeki yerel hata, Euler için $p=1$ ve RK4 için $p=4$ olmak üzere $O(h^p)$ küresel hatasına birikir. Kararlılık bölgesi ise hangi adımların patlamayacağını söyler: ileri Euler $|1+h\lambda|<1$ koşuluna ihtiyaç duyar, geri Euler tüm sol yarı düzlemde kararlıdır ve her adımda bir denklem çözer; çoktan sönümlenmiş hızlı bir mod adım büyüklüğünü hâlâ sınırlıyorsa sistem katıdır. Doğrusal bir alanda her iki özellik de tek bir adımın bir modu çarptığı çarpan olan $R(h\lambda)$ kararlılık fonksiyonundan doğrudan okunur. Gradyan inişi $\dot{\mathbf x}=-\nabla\mathcal L$ üzerinde ileri Euler yöntemi olduğundan $\eta<2/\lambda_{\max}(\mathbf H)$ tavanı Euler kararlılık bölgesinin sınırıdır ve kötü koşullanma tam olarak katılıktır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:34455f45-->
1. [code] **Uyarlamalı adım büyüklüğü.** ● Gömülü bir çift yerel hatayı farklı mertebeden iki yöntem yardımıyla tahmin eder. En basit çift Heun yönteminin $\mathbf{k}_1 = \mathbf{f}(\mathbf{x})$ ve $\mathbf{k}_2 = \mathbf{f}(\mathbf{x} + h\mathbf{k}_1)$ aşamalarını kullanır: $\mathbf{x} + h\mathbf{k}_1$ Euler değeri ile $\mathbf{x} + \tfrac{h}{2}(\mathbf{k}_1 + \mathbf{k}_2)$ Heun değeri birbirinden $\Delta = \tfrac{h}{2}\|\mathbf{k}_2 - \mathbf{k}_1\|$ kadar ayrılır. Bir denetleyici $\Delta \le \texttt{tol}$ olduğunda Heun değerini saklayarak adımı kabul eder ve her iki durumda da adım büyüklüğünü şu kuralla güncelleyerek devam eder:

   $$
   h \leftarrow h \min\!\Big(2,\ \max\!\big(0.2,\ 0.9\sqrt{\texttt{tol}/\Delta}\,\big)\Big).
   $$

    1. Karekök içindeki $1/2$ üssü yerel hatanın hangi mertebeden olduğunu varsayar?
    1. $h = 0.1$ değerinden başlayan ve tam $T$ anında bitmesi için son adımı kısaltan bu denetleyiciyi gerçekleştirin. Sarmal alanı `f` fonksiyonunu `x0` başlangıcından $T = 2$ anına kadar $\texttt{tol} = 10^{-2}, 10^{-3}, \ldots, 10^{-6}$ için entegre edin. Reddedilen adımlardakiler de dahil olmak üzere toplam alan değerlendirmelerini sayın ve hatayı tam uç nokta `x_true` ile karşılaştırın. Değerlendirme sayısı $\texttt{tol}$ ile nasıl ölçeklenir?
    1. `A_stiff` alanını $(1, 1)$ noktasından $T = 10$ anına kadar $\texttt{tol} = 10^{-3}$ ile entegre edin ve kabul edilen adım büyüklüklerini zamana karşı çizin. Hızlı mod sönümlendikten sonra adım büyüklükleri hangi değerde sabitlenir? Bu değeri :eqref:`eq_mdl-ode-stability-function` içindeki $1 + z + z^2/2$ Heun kararlılık fonksiyonuyla açıklayın.
   :exlabel:`ex_mdl-odes-solvers-adaptive-steps`

<!--en:2313d4b8-->
1. **Dönen modlar.** ● Metindeki katı örnek gerçel özdeğerlere sahipti. Karmaşık bir $\lambda$ özdeğeri analize :numref:`fig_mdl-dyn-stability-regions` içindeki koordinat olan $z = h\lambda$ üzerinden girer ve sanal kısmı bir adımın kararlı olup olmadığını belirleyebilir.
    1. Özdeğerleri $-0.5 \pm \mathrm i$ olan :numref:`fig_mdl-dyn-ode-field` içindeki sarmal alanı için metin ileri Euler yönteminin $h < 0.8$ iken sönümlendiğini bulmuştu. :eqref:`eq_mdl-ode-stability-function` içindeki kararlılık fonksiyonunu kullanarak Heun yöntemi için (koşul $h$ cinsinden üçüncü dereceden bir denklemdir; sayısal olarak çözün) ve RK4 için bu türden en büyük adımı bulun. Heun yöntemi alanı adım başına iki kez, RK4 ise dört kez okur. Üç yöntemden hangisi büyümeden alan değerlendirmesi başına en fazla zaman ilerlemesini sağlar?
    1. $\dot{\mathbf{x}} = \left(\begin{smallmatrix}0&-b\\b&0\end{smallmatrix}\right)\mathbf{x}$ dönme alanı için ileri Euler yönteminin her adımda $\|\mathbf{x}\|$ normunu $\sqrt{1 + h^2 b^2}$ ile çarptığını, geri Euler yönteminin ise aynı çarpana böldüğünü gösterin. $hb = 0.1$ iken bir tam devir boyunca, yani $2\pi/(hb)$ adımda her yöntem $\|\mathbf{x}\|$ uzunluğunu hangi çarpanla değiştirir?
    1. RK4 yönteminin kararlılık fonksiyonu :eqref:`eq_mdl-ode-stability-function` içindeki son formüldür ve sanal eksen üzerindeki modül karesi dönme davranışını belirler. Gerçel $y$ için $|R(\mathrm iy)|^2 = 1 - y^6/72 + y^8/576$ olduğunu gösterin ve RK4 yönteminin dönmeyi büyütmediği $hb$ aralığını bulun.
    1. $s$ aşamalı açık bir Runge-Kutta yöntemi, RK4 yönteminin :eqref:`eq_mdl-ode-rk4-update` içinde yaptığı gibi $i = 1, \ldots, s$ için $\mathbf{k}_i = \mathbf{f}\big(\mathbf{x}_n + h\sum_{j<i} a_{ij}\mathbf{k}_j\big)$ aşamalarını ve $\mathbf{x}_{n+1} = \mathbf{x}_n + h\sum_{i} b_i\mathbf{k}_i$ güncellemesini hesaplar. Kararlılık fonksiyonunun $z$ cinsinden en fazla $s$ dereceli bir polinom olduğunu gösterin. Bu sonuç açık yöntemler için A-kararlılığını neden imkânsız kılar?
   :exlabel:`ex_mdl-odes-solvers-rotating-modes`

<!--en:26e4fb3e-->
1. [code] **Katı ve doğrusal olmayan bir alanda örtük adımlar.** ● Metindeki katı sistem doğrusal ve köşegen olduğundan her geri Euler adımı tek bir doğrusal sistem çözümüydü. Bunun yerine :numref:`subsec_mdl-ode-linearization` içindeki $\dot\phi=\omega$, $\dot\omega=-\sin\phi-c\,\omega$ sönümlü sarkacını $c=50$ ağır sönümüyle $(\phi,\omega)=(1,0)$ noktasından $T=2$ anına kadar ele alın.
    1. Alt denge noktası $(0,0)$ üzerinde $\mathbf J(\phi,\omega)=\left(\begin{smallmatrix}0&1\\-\cos\phi&-c\end{smallmatrix}\right)$ Jacobi matrisinin özdeğerlerini ve bunların ileri Euler ile RK4 için ima ettiği adım büyüklüğü sınırlarını hesaplayın.
    1. Hızlı geçici rejim söndükten sonra hareketin yaklaşık olarak $\dot\phi=-\sin\phi/c$ denklemini sağladığını gösterin ve bu tek boyutlu denklemden $\phi(2)$ değerini hesaplayın.
    1. Tek bir geri Euler adımı $\mathbf y=\mathbf x_{n+1}$ için $\mathbf g(\mathbf y)=\mathbf y-\mathbf x_n-h\mathbf f(\mathbf y)=\mathbf 0$ denklemini çözer. Bunun için $\mathbf y\leftarrow\mathbf y-(\mathbf I-h\mathbf J(\mathbf y))^{-1}\mathbf g(\mathbf y)$ Newton yinelemesini yazın ve $\mathbf x_n$ noktasından başlayarak adım başına üç Newton yinelemesiyle geri Euler yöntemini gerçekleştirin.
    1. İleri Euler, RK4 ve geri Euler yöntemlerini $n=20$, $33$, $36$ ve $100$ eşit adımla ($h=0.1$, $0.061$, $0.056$ ve $0.02$), `rk4` ve $2^{16}$ adımla hesaplanan bir referans çözüme karşı çalıştırın. Hangi çalıştırmalar patlar ve ilk şıktaki sınırlar bunları doğru öngörür mü? Ardından her yöntem için uç nokta hatasını $10^{-4}$ altına indiren en küçük $n$ değerini bulun ve harcadığı alan ile Jacobi matrisi değerlendirmelerini sayın. Hangi yöntemde $n$ sayısını doğruluk, hangisinde kararlılık belirler?
   :exlabel:`ex_mdl-odes-solvers-stiff-newton`

<!--en:b151aa68-->
1. [code] **Semplektik Euler ve operatör ayırma.** ● $\dot q=p$, $\dot p=-q$ harmonik salınıcısı $q^2+p^2$ büyüklüğünü korur. İleri Euler çembersel yörüngelerden dışarıya doğru, geri Euler ise içeriye doğru sarmal çizer. *Semplektik Euler* güncellemesi önce eski $p$ ile $q$ konumunu, ardından yeni $q$ ile $p$ momentumunu ilerletir: $q_{n+1}=q_n+hp_n$, $p_{n+1}=p_n-hq_{n+1}$.
    1. Güncellemeyi $(q,p)$ üzerine etki eden bir $\mathbf S_h$ matrisi olarak yazın ve her $h$ için $\det\mathbf S_h=1$ olduğunu, yani ileri Euler matrisinin determinantı $1+h^2$ iken bu güncellemenin tıpkı tam akış gibi alanı koruduğunu gösterin.
    1. $\mathbf S_h$ özdeğerlerinin ancak ve ancak $0<h<2$ iken birbirinden farklı olup birim çember üzerinde yer aldığını gösterin. $h=2$ noktasında ve $h>2$ için ne olur?
    1. Güncellemenin $q^2+p^2+hqp$ büyüklüğünü tam olarak koruduğunu gösterin. $(1,0)$ noktasından geçen düzey kümesi neye benzer ve hesaplanan yörünge $h=0.5$ ile $h=1$ değerlerinde orijinden en fazla ne kadar uzaklaşabilir? (İpucu: karesel formun eksen uzunlukları $\sqrt{(2+h)/(2-h)}$ oranındadır.)
    1. $(1,0)$ başlangıcından $T=200$ anına kadar $h=0.1$ ve $h=1$ adımlarıyla ileri Euler, geri Euler ve semplektik Euler yöntemlerini entegre edin; her çalıştırma boyunca karşılaşılan en büyük ve en küçük $\|(q,p)\|$ değerlerini raporlayın.
    1. Bu güncelleme, $p$ dondurulmuşken $\dot q=p$ denkleminin $h$ süreli tam akışının ardından $q$ dondurulmuşken $\dot p=-q$ denkleminin tam akışıdır. Toplamları salınıcının matrisini veren $\mathbf P$ ve $\mathbf Q$ üreteçlerini yazın, $e^{h\mathbf P}$, $e^{h\mathbf Q}$ ve $e^{h(\mathbf P+\mathbf Q)}$ üstellerini hesaplayın ve $e^{h\mathbf Q}e^{h\mathbf P}=\mathbf S_h$ çarpımının $e^{h(\mathbf P+\mathbf Q)}$ matrisinden $h^2$ mertebesindeki terimler kadar ayrıldığını gösterin. :numref:`sec_mdl-odes-solvers` içindeki kapalı biçimli sarmal çözümü bir matris üstelini hiçbir hata yapmadan ikiye ayırmıştı; orada kullanılan hangi özellik burada sağlanmaz? Simetrik $e^{h\mathbf Q/2}e^{h\mathbf P}e^{h\mathbf Q/2}$ ayrıştırması Hamilton Monte Carlo yönteminin *sıçramalı adım* integratörüdür :cite:`Neal.2011`; bu yöntemin mertebesi kaçtır?
   :exlabel:`ex_mdl-odes-solvers-symplectic-euler`

<!--en:2302f9cb-->
1. [code] **Örtük gradyan düzenlileştirmesi.** ●● Gradyan inişi gradyan akışı üzerinde ileri Euler yöntemi olduğundan (:numref:`sec_mdl-gd-as-solver`) her adım $\mathcal L$ akışından $O(\eta^2)$ kadar ayrılır. Geri hata analizi, $\eta$ süreli tam akışı tek bir Euler adımıyla $O(\eta^3)$ mertebesine kadar örtüşen değiştirilmiş bir $\tilde{\mathbf{f}} = \mathbf{f} + \eta\mathbf{f}_1$ alanı arar. :citet:`Barrett.Dherin.2021` gradyan inişi için bu alanın da değiştirilmiş şu kaybın gradyan alanı olduğunu bulmuştur:

   $$
   \tilde{\mathcal L}(\mathbf{x}) = \mathcal L(\mathbf{x}) + \frac{\eta}{4}\|\nabla \mathcal L(\mathbf{x})\|^2 .
   $$

    1. $\tilde{\mathbf{f}}$ alanının $\eta$ süresi boyunca tam akışını ikinci mertebeye kadar açın ve $\mathbf{f}_1 = -\tfrac12(\partial\mathbf{f}/\partial\mathbf{x})\,\mathbf{f}$ olduğunu gösterin. $\mathbf{f} = -\nabla \mathcal L$ için $\tilde{\mathcal L}$ kaybını türetin. Eklenen terim parametre uzayının hangi bölgelerini cezalandırır?
    1. $0 < \eta\lambda < 1$ olmak üzere $\mathcal L(x) = \tfrac{\lambda}{2}x^2$ için gradyan inişi yinelemelerinin $\tilde{\lambda} = -\log(1 - \eta\lambda)/\eta$ seçilmiş $\tfrac{\tilde{\lambda}}{2}x^2$ kaybının gradyan akışı üzerinde tam olarak yer aldığını gösterin. $\tilde{\lambda}$ ifadesini $\eta$ cinsinden seriye açın ve $\tilde{\mathcal L}$ fonksiyonunun eğriliğiyle karşılaştırın.
    1. Bu karesel kayıp üzerinde gradyan inişi $1 < \eta\lambda < 2$ aralığında da işaret değiştiren yinelemelerle yakınsar. Lipschitz sabitine sahip skaler otonom bir alanın yörüngeleri kesişemediğinden böyle bir alanın $\eta$ süreli akış haritası sırayı korur. Buradan hiçbir skaler otonom alanın $k\eta$ anlarında bu yinelemelerin değerlerini alamayacağı sonucuna varın. $d$ boyutta Hesse matrisi $\mathbf H$ olan bir karesel fonksiyon için, en büyük özvektör doğrultusunda bileşeni bulunan her başlangıç noktasında $\eta \ge 1/\lambda_{\max}(\mathbf H)$ olduğu andan itibaren yinelemelerin hiçbir $-\nabla\big(\tfrac12\mathbf{x}^\top\tilde{\mathbf H}\mathbf{x}\big)$ gradyan alanının akışı üzerinde yer almadığını gösterin.
    1. $\mathcal L(x) = x^4/4 + x^2/2$ ve $x_0 = 1.5$ için gradyan inişini $\eta = 0.1, 0.05, 0.025, 0.0125$ değerleriyle $T = 1$ anına kadar çalıştırın. $\mathcal L$ ve (her $\eta$ için ayrı ayrı olmak üzere) $\tilde{\mathcal L}$ gradyan akışlarını `rk4` ve çok sayıda adımla $T = 1$ anına kadar hesaplayın. Gradyan inişinin iki uç nokta hatasının $\eta$ değişkenine göre eğimlerini uydurun.
   :exlabel:`ex_mdl-odes-solvers-implicit-gradient-regularization`

<!--en:de4ebfaa-->
1. **Ayrıklaştırılmış bir ODE olarak ağır top yöntemi.** ● $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\nabla \mathcal L(\mathbf{x}_k) + \beta(\mathbf{x}_k - \mathbf{x}_{k-1})$ ağır top momentumu, kütlesi $m$ ve sürtünmesi $c$ olan bir topun $m\ddot{\mathbf{x}} + c\dot{\mathbf{x}} = -\nabla \mathcal L(\mathbf{x})$ hareket denklemini ayrıklaştırır.
    1. $\ddot{\mathbf{x}}(t_k)$ yerine $(\mathbf{x}_{k+1} - 2\mathbf{x}_k + \mathbf{x}_{k-1})/h^2$ merkezi farkını ve $\dot{\mathbf{x}}(t_k)$ yerine $(\mathbf{x}_k - \mathbf{x}_{k-1})/h$ geri farkını koyun. Sonucun ağır top güncellemesi olduğunu gösterin, ardından $\eta$ ve $\beta$ parametrelerini $m$, $c$ ve $h$ cinsinden ifade edin.
    1. $\mathcal L(x) = \tfrac{\lambda}{2}x^2$ için bu ODE, $c = 2\sqrt{m\lambda}$ değerinde kritik sönümlü olan sönümlü bir salınıcıdır. Bu koşulu $\eta$, $\beta$ ve $\lambda$ cinsinden yazın. Ağır top yinelemesi ise $z^2 - (1 + \beta - \eta\lambda)z + \beta$ karakteristik polinomu çift katlı köke sahip olduğunda kritik sönümlüdür. Karşılık gelen $\beta$ değerini bulun ve küçük $\eta\lambda$ için iki koşulu karşılaştırın.
    1. Bu karesel kayıp üzerinde ağır top yinelemesi $0 \le \beta < 1$ için ancak ve ancak $0 < \eta\lambda < 2(1 + \beta)$ olduğunda yakınsar (:numref:`sec_mdl-gradient-based-optimization` içindeki Alıştırma :exref:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum` ilk şıkkında bunun ispatını ister). Bu koşulu $h$, $m$, $c$ ve $\lambda$ cinsinden bir koşula çevirin. Sürekli ODE her $\lambda > 0$ için sönümlenir ama ayrıklaştırması sönümlenmez. $c \to 0$ limitinde en büyük kararlı $h$ adımı salınıcının $\sqrt{\lambda/m}$ açısal frekansı cinsinden nedir? Kötü koşullu bir karesel kaybın Hesse matrisinin hangi özdeğeri adım sınırını belirler?
   :exlabel:`ex_mdl-odes-solvers-heavy-ball-ode`

<!--en:c211ac20-->
[Tartışmalar](https://d2l.discourse.group/t/36897)

<!--en:bbb83c9e-->
Sayısal ODE Çözücüleri: Doğruluk, Katılık ve Optimizasyon<br>**Euler ve Runge-Kutta · yerel ve küresel hata · R(z) kararlılık fonksiyonu · katılık ve A-kararlılığı · gradyan inişi**

<!--en:ba7c2bbb-->
::: {.slide title="Gradyan İnişi Basit Bir Çanak Üzerinde Neden Patlar?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:7ea217b6-->
Bir eğitim çalıştırması büyük bir $\eta$ öğrenme oranında ıraksadığında patolojik bir kayıp yüzeyini suçlamak kolaydır. Oysa ıraksama en basit dışbükey parabol olan $\mathcal{L}(x) = 25x^2$ üzerinde bile gerçekleşir:

<!--en:0d986400-->
- **Euler yöntemi olarak gradyan inişi:** $x_{k+1} = x_k - \eta \cdot 50x_k = (1 - 50\eta)x_k$ güncellemesi, $\dot{x} = -50x$ gradyan akışı ODE'si üzerinde $h = \eta$ büyüklüğünde tek bir ileri Euler adımıdır.

<!--en:908210d3-->
- **Tam akış ve ayrık adımlar:** Gerçek sürekli $x(t) = e^{-50t}x_0$ yörüngesi her başlangıç noktasından monoton biçimde sıfıra sönümlenir.

<!--en:bb99b826-->
- **Adım büyüklüğü kararsızlığı:** $h = 0.01$ değerinde Euler durumu $1 - 50(0.01) = 0.5$ ile çarparak yakınsar; $h = 0.05$ değerinde ise tam akış $e^{-2.5} \approx 0.082$ çarpanıyla küçülürken Euler $1 - 50(0.05) = -1.5$ ile çarpar, işaret değiştirir ve patlar.

<!--en:a82f52d0-->
$\dot{x} = -50x$ diferansiyel denklemi tamamen kararlıdır; ancak $h > 2/50 = 0.04$ olduğu her durumda **sayısal adımlar** kararsızdır.

<!--en:07faf183-->
::: {.slide title="Vektör Alanında Bileşik Faiz Olarak İleri Euler"}

<!--en:b9a796ef-->
[Birinci Mertebeden Çözücü]{.kicker}

<!--en:5c8283f8-->
$h = T/n$ adım büyüklüğü ve $t_n = nh$ ızgara zamanlarıyla **ileri Euler**, hız okunu her adımın başlangıç noktasında dondurur:

<!--en:478ff266-->
- **$\dot{x} = x$ ($x_0 = 1, T = 1$) üzerinde bileşik faiz:** $n$ adım $x_n = (1 + 1/n)^n \to e \approx 2.7183$ değerini hesaplar.

<!--en:9f2059d6-->
- **Birinci mertebe doğruluk ($p = 1$):** $n$ sayısını iki katına çıkarmak $|x_n - e| \approx \frac{e}{2n} \approx 1.36\,h$ uç nokta hatasını yarıya indirir.

<!--en:2f40e769-->
::: {.slide title="Yerel Kesme Hatası ve Küresel Hata Birikimi"}

<!--en:44a9369d-->
[Hata Analizi I]{.kicker}

<!--en:740bea4f-->
- **Yerel kesme hatası ($\|\mathbf{r}_n\| \le \frac12 M h^2$):** Gerçek yörünge üzerinden başlayan tek bir Euler adımı $O(h^2)$ hata yapar.

<!--en:c04dd962-->
- **Tek adımlı hata yinelemesi:** $L$-Lipschitz bir alan için $\varepsilon_n = \|\mathbf{x}_n - \mathbf{x}(t_n)\|$ küresel hatası $\varepsilon_{n+1} \le (1 + hL)\varepsilon_n + \frac12 M h^2$ bağıntısına uyar.

<!--en:1c341ff4-->
- **Bir $h$ kuvvetinin kaybolma nedeni:** $n = T/h$ adımın toplanması ifadeyi $h$ değerine böler ve $p = 1$ küresel mertebesini verir: $\varepsilon_n \le \frac{Mh}{2L}(e^{LT} - 1) = O(h)$.

<!--en:81157bf2-->
::: {.slide title="İleri Euler İçin 1. Mertebeden Küresel Yakınsama İspatı"}

<!--en:0c621399-->
[Hata Analizi II]{.kicker}

<!--en:40db3060-->
$\varepsilon_{n+1} \le (1 + hL)\varepsilon_n + \frac{1}{2}Mh^2$ yinelemesini $\varepsilon_0 = 0$ başlangıcından $n \le T/h$ adım boyunca açmak bir geometrik seriyi toplar:

<!--en:7ffe9e99-->
- **Bir $h$ kuvvetinin kaybolduğu yer:** $O(h^{p+1})$ büyüklüğündeki $T/h$ yerel hatayı biriktirmek ifadeyi $h$ değerine böler ve **$p$ mertebesinde** ($O(h^p)$) bir küresel hata verir.

<!--en:23a774b8-->
- **$e^{LT}$ ne zaman sıkı, ne zaman kötümserdir:** Genişleyen $\dot{x} = x$ ($L=1, M=e$) denkleminde üst sınır $1.36h$ gerçek hatasına karşılık $2.3h$ verir. Daralan $\dot{x} = -50x$ denkleminde ise $L = 50$ eğimin işaretini görmezden gelerek $e^{50} \approx 5 \times 10^{21}$ öngörür; oysa kararlı adımlar eski hataları gerçekte $|1 - 50h| < 1$ çarpanıyla daraltır.

<!--en:4fedd32f-->
::: {.slide title="Adım İçinde Eğim Yoklama: Runge-Kutta Geometrisi"}

<!--en:571d3e30-->
[Yüksek Mertebeli Çözücüler]{.kicker}

<!--en:9cdbaa4a-->
İleri Euler yörünge kıvrılıp uzaklaşırken başlangıç eğimine bağlı kalır. **Runge-Kutta yöntemleri** ise yüksek mertebeli Taylor terimlerini sadeleştirmek için vektör alanını adımın içindeki ara noktalarda yoklar:

<!--en:79046679-->
$x_0 = 1$ başlangıcından $\dot{x} = x$ üzerinde tek bir dev $h = 1$ adımıyla (tam değer $e \approx 2.718$): Euler $2.0$ noktasına, orta nokta yöntemi $2.5$ noktasına ve 4 aşamalı RK4 $2.708$ noktasına ($0.4\%$ hata içinde) ulaşır.

<!--en:72a7c90f-->
::: {.slide title="İkinci Mertebeden Çözücüler: Orta Nokta ve Heun Yöntemi"}

<!--en:48cdf035-->
[2. Mertebeden Yöntemler]{.kicker}

<!--en:0cc698ad-->
Vektör alanını **adım başına iki kez** değerlendirmek gerçek Taylor açılımının $O(h^2)$ mertebeli $\ddot{x} = f'(x)f(x)$ ikinci türevini yakalayarak $O(h^3)$ yerel hata ve **$p = 2$ mertebeli** küresel hata bırakır:

<!--en:c2c62708-->
- **Açık orta nokta yöntemi:** $t_n + h/2$ orta noktasındaki eğimi örneklemek için yarım uzunlukta bir deneme Euler adımı atar:
  $$\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}\!\left(\mathbf{x}_n + \frac{h}{2}\mathbf{f}(\mathbf{x}_n)\right)$$

<!--en:40551695-->
- **Taylor doğrulaması (1B):**
  $$x + h f\!\left(x + \tfrac{h}{2}f\right) = x + hf + \tfrac{h^2}{2}f'f + O(h^3)$$

<!--en:7ff0d111-->
- **Heun yöntemi (açık yamuk kuralı):** Tam boy bir deneme Euler adımı atar, ardından başlangıç ve uç nokta eğimlerinin ortalamasını alır:
  $$\mathbf{x}_{n+1} = \mathbf{x}_n + \frac{h}{2}\Big[\mathbf{f}(\mathbf{x}_n) + \mathbf{f}\big(\mathbf{x}_n + h\mathbf{f}(\mathbf{x}_n)\big)\Big]$$

<!--en:d264344f-->
- **Difüzyon modellerindeki rolü:** Modern difüzyon ve akış eşleştirme örnekleyicileri (örneğin EDM) adım sayısını çarpıcı biçimde azaltmak için Heun yöntemini kullanır.

<!--en:283822c8-->
::: {.slide title="Klasik Dördüncü Mertebeden Runge-Kutta (RK4)"}

<!--en:bfe7f948-->
[Temel Çözücü]{.kicker}

<!--en:a70a245a-->
**Klasik RK4** her adımda Simpson ağırlıklarıyla birleştirilen dört eğim yoklar (başlangıç $\mathbf{k}_1$, iki orta nokta $\mathbf{k}_2, \mathbf{k}_3$ ve uç nokta $\mathbf{k}_4$):

<!--en:a5848813-->
- **Dördüncü mertebe doğruluk ($O(h^4)$):** Adım başına $4$ alan değerlendirmesi karşılığında $h$ değerini yarıya indirmek küresel hatayı $2^4 = 16\times$ küçültür (Euler için $2\times$ ve Heun için $4\times$).

<!--en:82dc0d4a-->
::: {.slide title="Test Denklemi Üzerinde R(z) Kararlılık Fonksiyonu"}

<!--en:06e0b45b-->
[Birleştirici Polinom]{.kicker}

<!--en:6ac81d98-->
Skaler bir $\dot{y} = \lambda y$ özmodu üzerinde ($z = h\lambda$), bir çözücü adımı durumu kendi **kararlılık fonksiyonu** ile çarpar: $y_{n+1} = R(z)y_n$:

<!--en:80c84f4e-->
- **Açık Taylor polinomları:** Euler $R(z) = 1 + z$ ($p=1$); orta nokta ve Heun $R(z) = 1 + z + \tfrac12 z^2$ ($p=2$); RK4 ise $e^z$ serisini $\frac{1}{24}z^4$ terimine kadar keser ($p=4$).

<!--en:d4573137-->
- **$R(z)$ fonksiyonunun iki rolü:** $z = 0$ yakınında $e^z$ ile örtüşme **doğruluk mertebesi** $p$ değerini, $\{|R(z)| < 1\}$ bölgesi ise **sayısal kararlılığı** belirler.

<!--en:1436ad64-->
::: {.slide title="Kodda İleri Euler ve RK4 Gerçekleştirimi"}

<!--en:a5a60910-->
[Temiz Gerçekleştirim]{.kicker}

<!--en:28680d2e-->
Her iki açık çözücü de yalnızca $h = T/n$ büyüklüğünde $n$ adım üzerinden bir döngü ve `f(x)` vektör alanı değerlendirmeleri gerektirir:

<!--en:fd9db6c2-->
::: {.slide title="Eşit Hesaplama İşinde Doğruluk Mertebesi"}

<!--en:1cf1469e-->
[Sarmal Üzerinde Karşılaştırma]{.kicker}

<!--en:47a8e1a0-->
Düzlemsel $\mathbf{A} = -\frac{1}{2}\mathbf{I} + \mathbf{K}$ sarmalı üzerinde ($\lambda = -0.5 \pm \mathrm{i}$, $T = 2$ anında $|\lambda T|^2 = 5$), $R(z)$ fonksiyonu Euler için $1.84/n$, RK4 için $0.343/n^4$ küresel hatasını öngörür:

<!--en:d9f8dd70-->
- **Ölçülen log-log eğimler:** Doğrusal regresyon Euler için $1.04$, RK4 için $4.02$ mertebesini doğrular.

<!--en:f15f84e0-->
- **Eşit bütçe (512 değerlendirme):** $512$ Euler adımı $3.6 \times 10^{-3}$ hata verirken $128$ RK4 adımı ($4 \times 128 = 512$ değerlendirme) altı büyüklük mertebesi daha doğru olan $1.3 \times 10^{-9}$ değerine ulaşır.

<!--en:31451ab8-->
- **RK4 doğruluğunu yakalamak için Euler maliyeti:** Euler ile $1.3 \times 10^{-9}$ hatasına inmek $n \approx 1.4 \times 10^9$ değerlendirme gerektirir.

<!--en:f28a6094-->
::: {.slide title="Uyarlamalı Adım Büyüklükleri ve Semplektik İntegratörler"}

<!--en:31657a86-->
[Özel Çözücüler]{.kicker}

<!--en:7a5786de-->
- **Uyarlamalı adım denetimi (Dormand-Prince RK45):** Aynı aşamalar üzerinde gömülü $p$ ve $p+1$ mertebelerini karşılaştırır ($\Delta = \|\hat{\mathbf{x}} - \mathbf{x}\|$) ve adımı $h \leftarrow 0.9\,h(\text{tol}/\Delta)^{1/(p+1)}$ ile ölçekler.

<!--en:f2c8eea6-->
- **Semplektik Euler ve sıçramalı adım (HMC):** Hamilton salınıcılarında önce $q_{n+1} = q_n + h p_n$, ardından $p_{n+1} = p_n - h q_{n+1}$ güncellemesi her $h$ değerinde faz uzayı alanını tam korur ($\det\mathbf{S}_h = 1$) ve $h < 2$ için yörüngeleri sınırlı tutar.

<!--en:f4bd28f2-->
::: {.slide title="Katılık: Sönmüş Hızlı Modlar Bile Adımı Sınırlar"}

<!--en:6d547161-->
[Katılık Darboğazı]{.kicker}

<!--en:b76babdd-->
Hızlı sönümlenen bir mod kendisi çoktan yok olduktan sonra bile küçücük açık adımları zorunlu kılıyorsa sistem **katıdır**:

<!--en:9e46467c-->
- **Kararlılık tuzağı:** $t = 0.1$ anına gelindiğinde $x_1(t) = e^{-50t}$ yok olmuştur ve $h = 0.1$ adımı $e^{-t}$ bileşenini $5\%$ hata içinde izler. Yine de ileri Euler her adımda $x_1$ bileşenini $1 - 50(0.1) = -4$ ile çarpar ve $h < 2/50 = 0.04$ olmadıkça patlar.

<!--en:8994408e-->
::: {.slide title="Geri Euler ve Koşulsuz A-Kararlılığı"}

<!--en:82949b24-->
[Örtük Çözücüler]{.kicker}

<!--en:dabc3368-->
**Geri Euler** hız okunu adımın *bitiş noktasında* değerlendirir:

<!--en:b2d6b740-->
- **Koşulsuz A-kararlılığı:** Tüm $\operatorname{Re}z < 0$ sol yarı düzlemi boyunca $|(1 - z)^{-1}| < 1$ sağlanır ($h = 0.1, \lambda = -50$ değerlerinde patlamak yerine her adımda $1/6$ oranında sönümler).

<!--en:24e4a138-->
- **Hesaplama ödünleşimi:** Her adımda bir doğrusal sistem ya da Newton çözümü gerektirir.

<!--en:9cb54836-->
::: {.slide title="Katılığın Ölçülmesi: Açık ve Örtük Adımlar"}

<!--en:f473cea7-->
[Sayısal Deney]{.kicker}

<!--en:82d1b9fa-->
$h \in [0.01, 0.10]$ adım büyüklükleri boyunca $T = 1$ anında $\dot{\mathbf{x}} = \mathrm{diag}(-50, -1)\mathbf{x}$ üzerinde ileri ve geri Euler karşılaştırması:

<!--en:6b79e2f9-->
$h = 0.10$ adımında her iki çözücü de $e^{-1} \approx 0.3679$ yavaş modunu $5\%$ hata içinde izler ($0.3487$ ve $0.3855$); ancak ileri Euler hızlı modu $1.0 \times 10^6$ değerine patlatırken geri Euler onu $1.7 \times 10^{-8}$ düzeyine sönümler.

<!--en:830cd541-->
::: {.slide title="Karmaşık z = hλ Düzleminde Kararlılık Bölgeleri"}

<!--en:d317149d-->
[A-Kararlılığı]{.kicker}

<!--en:456894ca-->
Bir çözücünün $\{z \in \mathbb{C} : |R(z)| < 1\}$ **kararlılık bölgesi**, hangi $h$ adım büyüklüğü ve $\lambda$ özdeğeri bileşimlerinin sönümlendiğini gösterir:

<!--en:136fe23c-->
- **İleri Euler diski ($|1 + z| < 1$):** Gerçel eksende $z = -2$ noktasına ulaşan $-1$ merkezli birim disktir. Sönümsüz dönmeler ($z = \mathrm{i}hb$) diskin dışında kalır ve her $h > 0$ için dışarıya doğru sarmal çizerek büyür.

<!--en:bac227e0-->
- **RK4 loblu bölgesi:** Negatif gerçel eksende $z \approx -2.79$ değerine ulaşır ve sanal eksenin belirli bir aralığını kapsar.

<!--en:0c16df45-->
- **Hiçbir açık RK yöntemi A-kararlı değildir:** $s$ aşamalı her açık Runge-Kutta yöntemi derecesi $\le s$ olan ve $|z| \to \infty$ iken ıraksamak zorunda kalan bir $R(z)$ polinomuna sahiptir. Yalnızca geri Euler gibi örtük çözücüler tüm $\operatorname{Re}z < 0$ sol yarı düzlemini kapsar (**A-kararlılığı**).

<!--en:85195b7e-->
::: {.slide title="Gradyan İnişi, Gradyan Akışı Üzerinde İleri Euler Yöntemidir"}

<!--en:1c4ce518-->
[Dinamik Olarak Optimizasyon]{.kicker}

<!--en:5ee043f2-->
Bir $\mathcal{L}(\mathbf{x})$ kaybı üzerinde sürekli en dik iniş, boyunca $\frac{d}{dt}\mathcal{L}(\mathbf{x}(t)) = -\|\nabla\mathcal{L}\|^2 \le 0$ sağlanan $\dot{\mathbf{x}} = -\nabla\mathcal{L}(\mathbf{x})$ **gradyan akışını** tanımlar. $\eta$ öğrenme oranlı gradyan inişi, $h = \eta$ seçilmiş ileri Euler yöntemidir:

<!--en:0d3a0a16-->
- **Öğrenme oranı tavanı:** $\mathbf{H}$ Hesse matrisinin her $\lambda_i > 0$ özdeğeri $z_i = -\eta\lambda_i$ ile evrilir. Tüm modlarda $|1 - \eta\lambda_i| < 1$ kararlılığı şu koşulu zorunlu kılar:
  $$\eta < \frac{2}{\lambda_{\max}(\mathbf{H})}$$

<!--en:f57ab85f-->
- **Kötü koşullanma katılıktır:** $\eta$ en keskin $\lambda_{\max}$ eğriliğiyle sınırlandığında en düz $\lambda_{\min}$ doğrultusu adım başına en fazla $2\lambda_{\min}/\lambda_{\max} = 2/\kappa$ oranında daralır.

<!--en:c16e7de7-->
::: {.slide title="Kötü Koşullu Karesel Bir Vadide Üç Çözücü"}

<!--en:f473cea7-2-->
[Sayısal Deney]{.kicker}

<!--en:45d0e585-->
$\mathcal{L}(\mathbf{x}) = \frac{1}{2}\mathbf{x}^\top\mathrm{diag}(10, 1)\mathbf{x}$ üzerinde $\dot{\mathbf{x}} = -\mathbf{H}\mathbf{x}$ gradyan akışının $\eta$ büyüklüğünde $100$ adım boyunca entegre edilmesi:

<!--en:d0323da4-->
**Tavan bir bölümdür:** Kayıp Hesse matrisi $\lambda_{\max} = 10$ paydasını verirken çözücünün gerçel kararlılık sınırı payı belirler (Euler için $2 / 10 = 0.20$, RK4 için $2.79 / 10 = 0.279$ ve geri Euler için $\infty$).

<!--en:411d1ff6-->
::: {.slide title="Derin Öğrenme Optimize Edicileri Neden Euler (ve Momentum) Kullanır?"}

<!--en:a723b9bd-->
[Sistem Ödünleşimleri]{.kicker}

<!--en:735171b8-->
- **Gradyan başına en yüksek akış süresi:** $\lambda_{\max} = 10$ üzerinde Euler gradyan değerlendirmesi başına $0.200$ birim akış zamanı ilerletirken 4 aşamalı RK4 gradyan başına yalnızca $0.279/4 = 0.070$ birim ilerletir.

<!--en:54eb5147-->
- **Uç noktalar ve yollar:** Optimizasyon yalnızca $\mathbf{x}^\star$ noktasına ulaşmayı önemser; üstelik Euler yönteminin geri hatası $\mathcal{L}(\mathbf{x}) + \frac{\eta}{4}\|\nabla\mathcal{L}(\mathbf{x})\|^2$ kaybını örtük biçimde düzenlileştirir.

<!--en:97d1095f-->
- **Momentum ODE'yi değiştirir:** Ağır top momentumu, adım başına $1$ gradyanla $\sqrt{\kappa}$ ölçeklenmesine ulaşmak için ikinci mertebeden sönümlü $m\ddot{\mathbf{x}} + c\dot{\mathbf{x}} = -\nabla\mathcal{L}$ salınıcısını ayrıklaştırır.

<!--en:397ebff9-->
::: {.slide title="Kavram Kontrolü: Mertebe, Katılık ve Kararlılık Bölgeleri"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:1e5981e1-->
Aşağıdaki üç çözücü sorusunu yanıtlayın:

<!--en:1b0cb434-->
1. **Hata ölçeklenmesi ve iş yükü:** Düzgün bir ODE üzerinde adım büyüklüğünü $h \to h/2$ biçiminde yarıya indiriyorsunuz. **Heun yöntemi** ve **RK4** için küresel hata hangi çarpanla düşer?

<!--en:250cae3c-->
2. **Sarmal adım tavanı:** $\lambda = -0.5 \pm \mathrm{i}$ özdeğerli düzlemsel sarmalda ileri Euler $|1 + h\lambda|^2 = (1 - 0.5h)^2 + h^2$ büyüklüğüne sahiptir. Euler yinelemelerinin sönümlendiği en büyük $h$ adım büyüklüğü nedir?

<!--en:c41a9a82-->
3. **Iraksama biçimi:** $\dot{x} = -10x$ üzerinde $\eta$ kararlılık tavanını az farkla aştığında **Euler** yönteminin $\eta = 0.21$ noktasındaki ıraksaması ile **RK4** yönteminin $\eta = 0.29$ noktasındaki ıraksaması görsel olarak nasıl ayrışır?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:65ad4bbd-->
1. 2. mertebeden Heun yönteminde hata $2^2 = 4\times$ düşer; 4. mertebeden RK4 yönteminde hata $2^4 = 16\times$ düşer.

<!--en:cd9ec00d-->
3. Euler'in $R(-2.1) = 1 - 2.1 = -1.1 < -1$ çarpanı negatiftir; bu yüzden yinelemeler artan genlikle vadi tabanının iki yakası arasında **zikzak** çizer. RK4'ün $R(-2.9) = +1.187 > 1$ polinom değeri ise pozitiftir; dolayısıyla yinelemeler hiç işaret değiştirmeden tek bir yamaçta **monoton biçimde yokuş yukarı yürür**.

<!--en:5ec6dc14-->
::: {.slide title="Özet: Sayısal Çözücüler ve Kararlılık"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:dd344759-->
| Çözücü / Kavram | Güncelleme veya Formül | Mertebe $p$ | Kararlılık Koşulu ($z = h\lambda$) | Derin Öğrenmedeki Rolü |

<!--en:6c7f95b6-->
| **İleri Euler** | $\mathbf{x}_{n+1} = \mathbf{x}_n + h\mathbf{f}(\mathbf{x}_n, t_n)$ | $1$ ($O(h)$) | $\|1 + z\| < 1$ ($h < 2/\|\lambda\|$) | Gradyan inişi, ResNet blokları, DDIM |

<!--en:eced7ecc-->
| **Heun yöntemi** | $\mathbf{x}_n + \frac{h}{2}[\mathbf{f}(\mathbf{x}_n) + \mathbf{f}(\mathbf{x}_n + h\mathbf{f}(\mathbf{x}_n))]$ | $2$ ($O(h^2)$) | $\|1 + z + \frac{1}{2}z^2\| < 1$ | 2 aşamalı difüzyon ve akış eşleştirme örnekleyicileri |

<!--en:fe10109e-->
| **Klasik RK4** | $\mathbf{x}_n + \frac{h}{6}(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4)$ | $4$ ($O(h^4)$) | $\|1 + z + \frac{z^2}{2} + \frac{z^3}{6} + \frac{z^4}{24}\| < 1$ | Yüksek doğruluklu sürekli normalleştirici akışlar |

<!--en:b5539711-->
| **Geri Euler** | $\mathbf{x}_{n+1} = \mathbf{x}_n + h\mathbf{f}(\mathbf{x}_{n+1}, t_{n+1})$ | $1$ ($O(h)$) | $\|(1 - z)^{-1}\| < 1$ ($\operatorname{Re}z < 0$ üzerinde A-kararlı) | Katı sistemler ve proksimal optimizasyon |

<!--en:5c013ba7-->
| **Gradyan akışı** | $\dot{\mathbf{x}} = -\nabla\mathcal{L}(\mathbf{x})$, $\mathbf{J} = -\mathbf{H}$ | – | Euler altında $\eta < 2/\lambda_{\max}(\mathbf{H})$ | Öğrenme oranı patlamasını ve $\kappa$ koşul sayısını açıklar |
