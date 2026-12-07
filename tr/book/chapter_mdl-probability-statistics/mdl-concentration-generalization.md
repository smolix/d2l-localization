<!--en:55ea9050-->
# Yoğunlaşma Eşitsizlikleri

<!--en:007949ca-->
Bir modelin test doğruluğunu ne zaman raporlasak sonlu bir örneklem üzerinde yapılmış bir ölçümü raporluyoruzdur. :numref:`sec_mdl-statistics` içinde merkezi limit teoremine başvurarak bu ölçüme $\pm1.96\,\hat\sigma/\sqrt n$ biçiminde bir hata çubuğu eklemiştik. Bu Gauss yaklaşıklığı kullanışlı ve çoğu zaman isabetlidir, ancak yalnızca $n\to\infty$ limitinde tamdır ve tahmin edilmiş bir $\hat\sigma$ standart sapmasının yerine konulmasına dayanır. Daha önce :numref:`sec_mdl-random_variables` içinde hiçbir yaklaşıklık yapmaksızın her sonlu $n$ değerinde geçerli olan bir sınır, yani Chebyshev eşitsizliğini görmüştük; ne var ki bu sınır da can sıkıcı ölçüde zayıf çıkmıştı. Bu durum bizi doğal bir soruyla baş başa bırakır: elimizdeki gerçek örneklem büyüklüğünde geçerli olan ve neredeyse hiçbir zaman yanılmamasını şart koştuğumuzda bile işe yarar kalan bir garanti istiyorsak, bir test kümesi hatası gerçek değerden ne kadar sapabilir?

<!--en:f30d535d-->
Aradaki farkı somutlaştırmak için 10 000 test görüntüsünde 830 hata yapan ve böylece %8.3 gözlenen hata oranı veren bir sınıflandırıcıyı ele alalım. Chebyshev eşitsizliği, $n$ bağımsız çekilişin ortalamasının kendi ortalamasından $t$ veya daha fazla sapma olasılığını $\sigma^2/(nt^2)$ ile sınırlar. Bir 0/1 sonucunun varyansı en fazla $\sigma^2\leq\tfrac14$ olduğundan, Chebyshev gerçek hatanın %95 güvenle %8.3 değerinin $\pm2.2\%$ komşuluğunda kaldığını garanti eder. Bu aralık zaten Gauss aralığından daha geniştir ve daha da kötüsü yüksek güvenilirlik istediğimizde tamamen çöker: milyonda yalnızca bir kez başarısız olan bir garanti istediğinizde Chebyshev bize hiçbir şey söylemeyen $\pm500\%$ yanıtını verir. Oysa 0/1 sonuçlarının ortalamasının kendi ortalamasından uzağa sapma olasılığı gerçekte $1/n$ gibi değil, $n$ cinsinden *üstel* olarak azalır. Bu üstel azalımı yakalayan bir sınır %95 güvende $\pm1.4\%$, milyonda bir hata payında ise $\pm2.7\%$ yanıtını verir.

<!--en:5d0fd0fb-->
Bu daha keskin sınırların ardındaki temel fikir şaşırtıcı derecede basittir: Markov eşitsizliğini ortalamanın kendisine değil, bağımsız terimlerin toplamını çarpıma dönüştüren üsteline uygulamak. Sergei Bernstein 1920'lerde bu türden sınırlar geliştirmiş, Herman Chernoff 1952'de istatistiksel testlerin ne kadar hızla güvenilir hale geldiğini ölçmek için bu yöntemi kullanmış ve Wassily Hoeffding 1963'te makine öğrenmesi boyunca kullanılan yalın biçimi vermiştir :cite:`Hoeffding.1963`.

<!--en:032028a3-->
Bir uygulayıcı neden milyonda yalnızca bir kez yanılan bir garanti istesin? Uygulamada nadiren tek bir modeli değerlendiririz: bir öğrenme algoritması pek çok adayı karşılaştırır ve en iyisini tutar. Bunların *hiçbirinin* şans eseri iyi görünmemesini garanti altına almak, her biri için çok küçük bir başarısızlık olasılığı gerektirir ve gerçekçi bir örneklem büyüklüğünde bunu karşılanabilir kılan tek şey üstel olarak küçülen bir kuyruktur; bu temayı :numref:`sec_mdl-generalization-bounds` içinde eksiksiz geliştireceğiz. Bu bölümde önce istenen bir duyarlılık için test kümesi büyüklüğünü belirlemek amacıyla üstel kuyruk sınırlarını kullanacağız. Ardından tıpatıp aynı mekanizmayı $\mathbb{R}^d$ uzayındaki rastgele bir vektörün koordinatlarına uygulayarak iki çarpıcı geometrik gerçeği ortaya çıkaracağız: $\mathbb{R}^{784}$ uzayındaki standart bir Gauss vektörünün uzunluğu neredeyse her zaman 28 değerinin yüzde birkaç yakınına düşer ve iki bağımsız rastgele yön neredeyse birbirine diktir. Her iki gerçek de sinir ağı ilklemesinin ve yüksek boyutlu gömmelerin temelini oluşturur.

<!--en:a6ba4e13-->
Bu bölümdeki üç sonuç hafızaya kazınmaya değerdir: Chernoff yöntemi :eqref:`eq_mdl-chernoff`, Hoeffding güven aralığı :eqref:`eq_mdl-hoeffding-interval` ve Öklid normunun yoğunlaşması :eqref:`eq_mdl-norm-concentration`.

<!--en:b33a5b84-->
## Üstel Kuyruk Sınırları

<!--en:807af3c1-->
Gauss güven aralığı dardır çünkü Gauss kuyrukları $e^{-z^2/2}$ hızıyla azalır; bu hız merkezi limit teoreminden miras alınır ve dolayısıyla yalnızca büyük $n$ limitinde garanti edilir. Biz aynı hızlı azalımı her sonlu örneklem büyüklüğünde geçerli bir garantiyle birleştirmek istiyoruz. Böyle bir sınırı kurmadan önce Chebyshev eşitsizliğinin gerçekten ne kadar geride kaldığını görelim.

<!--en:7e9d791b-->
### Chebyshev Hızı

<!--en:5218419a-->
Chebyshev sınırı, Markov eşitsizliğinin (:numref:`sec_mdl-random_variables`) karesel sapmaya uygulanmasından ibarettir. Her birinin ortalaması $\mu$ ve sonlu varyansı $\sigma^2$ olan $n$ bağımsız çekilişin örneklem ortalaması $\bar X$ olsun. Beklenen karesel sapma $\mathbb{E}[(\bar X-\mu)^2]=\textrm{Var}(\bar
X)=\sigma^2/n$ olduğundan Markov eşitsizliği şunu verir:

<!--en:cf6871db-->
Burada ıskalama olasılığı yalnızca $1/n$ hızıyla küçülür. Sabit bir $t$ sapmasında başarısızlık olasılığını $1$ düzeyinden $10^{-6}$ düzeyine indirmek için örneklem büyüklüğünü bir milyon kat büyütmemiz gerekir.

<!--en:fa242b33-->
Gerçek ıskalama olasılığı ne kadar küçüktür? Bunu tam olarak hesaplayabileceğimiz en basit düzenek adil bir madeni paradır. $n$ bağımsız atıştaki tura oranını $\hat p$ ile gösterelim ve $\hat p$ değerinin $\tfrac12$ ortalamasından $t=0.1$ veya daha fazla sapma olasılığını soralım. Her atışın varyansı $\tfrac14$ olduğundan Chebyshev sınırı $0.25/(0.01\,n)=25/n$ olur. Tam olasılık ise binom olasılıklarının bir toplamıdır; $n=5{,}000$ değerinde sıfıra alt taşma yapmaması için bunu logaritmik uzayda hesaplıyoruz.

<!--en:92f4ff83-->
$n=1{,}000$ değerinde Chebyshev kırk deneyden birinde sapmaya izin verir. Tabloyu okumadan önce böyle bir sapmanın gerçekte ne sıklıkta yaşandığını tahmin edin.

<!--en:8384497e-->
$n=10$ için tam kuyruk olasılığı $0.75$ iken $2.5$ olan sınır önemsizdir. $n=100$ değerinde sınır $0.25$ düzeyine, yani $0.057$ olan tam değerin kabaca dört katına iner. Bu noktadan sonra iki eğri çarpıcı biçimde birbirinden ayrılır. $n=1{,}000$ değerinde tam kuyruk $2.7\times10^{-10}$ iken Chebyshev hâlâ bundan sekiz büyüklük mertebesi daha büyük olan $0.025$ değerine izin verir; $n=5{,}000$ olduğunda ise fark kırk iki büyüklük mertebesine açılır. $n$ değerindeki her on katlık artış Chebyshev sınırını yalnızca ona bölerken, tam kuyruk her yüz atışta sabit sayıda ondalık basamak eritir: logaritmik ölçekte düz bir doğru boyunca aşağı iner.

<!--en:6a2cf2c9-->
Ne yazık ki dağılım hakkında daha fazla varsayımda bulunmadan Chebyshev sınırı sıkılaştırılamaz. :numref:`sec_mdl-random_variables` içinde gördüğümüz üzere üç nokta üzerinde desteklenen bir dağılım için bu sınır eşitlikle sağlanır; dolayısıyla yalnızca ortalama ve varyansa dayanan hiçbir sınır genel durumda bunun üzerine çıkamaz. Buna karşılık bir madeni para atışı iki sonlu momentten çok daha fazla yapıya sahiptir: değerleri sınırlıdır ve bu durum tüm yüksek dereceli momentlerini de küçük tutar. Tüm momentleri aynı anda devreye sokmak için moment üreten fonksiyona yöneliyoruz.

<!--en:964149b6-->
### Chernoff Yöntemi

<!--en:759d4665-->
Yüksek dereceli momentlerin nasıl kullanılacağını görmek için Markov ve Chebyshev eşitsizliklerinin ortak noktasına bakalım. Bir $g$ fonksiyonunun her yerde $\mathbf 1\{x\geq t\}$ göstergesinin üzerinde kaldığını, yani göstergenin bir *üstleyeni* olduğunu varsayalım. Beklenti almak doğrudan $P(X\geq t)=\mathbb{E}[\mathbf 1\{X\geq t\}]\leq\mathbb{E}[g(X)]$ bağıntısını verir. Markov eşitsizliği negatif olmayan bir $X$ için $g(x)=x/t$ doğrusal üstleyenini seçerken, Chebyshev eşitsizliği ($X-\mu$ merkezlenmiş sapmasına uygulanan) $g(x)=(x/t)^2$ karesel üstleyenini seçer. Şimdi herhangi bir $\lambda>0$ için $e^{\lambda(x-t)}$ üstel fonksiyonunun da tüm gerçel doğru boyunca göstergenin üzerinde kaldığına dikkat edin. :numref:`fig_mdl-conc-majorants` içindeki (a) paneli negatif olmayan bir $X$ için bu üç üstleyeni karşılaştırır. Sınır yalnızca $g(X)$ ortalaması olduğundan, sıkılığını belirleyen şey $X$ değişkeninin olasılık kütlesinin fiilen oturduğu bölgede $g$ fonksiyonunun ne kadar küçük kaldığıdır.

<!--en:187c8f2f-->
![Bir kuyruk sınırı, göstergenin üzerinde kalan bir fonksiyonun beklentisidir. (a) $t=2$ eşiği için $\mathbf{1}\{x\geq t\}$ göstergesi (siyah eğri) ve üzerindeki üç fonksiyon: Markov'un $x/t$ fonksiyonu, Chebyshev'in $(x/t)^2$ fonksiyonu ve $\lambda=1.5$ ile Chernoff'un $e^{\lambda(x-t)}$ fonksiyonu. Taralı tümsek $X$ kütlesinin oturduğu bölgeyi işaretler; her sınır kendi fonksiyonunun bu kütle altındaki ortalamasıdır ve $\lambda$ değerini büyütmek üstel fonksiyonu bu bölgede küçültür. (b) $t=0.1$ değerinde $n=100$ adil paranın ortalaması için $-\lambda nt+n\lambda^2/8$ Chernoff üssü. Her $\lambda>0$ geçerli bir sınır verir; parabolün $\lambda=4t$ minimumundaki en iyi sınır $e^{-2}$ değerindedir.](../img/mdl-prob-conc-majorants.svg)

<!--en:f86ac4d1-->
Bu üstelin beklentisinin standart bir adı vardır. $X$ rastgele değişkeninin *moment üreten fonksiyonu* (MGF), beklentinin sonlu olduğu her yerde $\lambda$ parametresinin bir fonksiyonu olarak görülen $\mathbb{E}[e^{\lambda X}]$ ifadesidir. Sıfırda merkezlenmiş adil bir para olan $Z\in\{-\tfrac12,\tfrac12\}$ için bu ifade yalnızca $\tfrac12(e^{\lambda/2}+e^{-\lambda/2})=\cosh(\lambda/2)$ değerine eşittir. $X$ sınırlı olduğunda MGF her $\lambda$ için sonludur; buna karşılık Student-$t$ değişkeninde olduğu gibi sağ kuyruk yalnızca polinom hızında azaldığında her $\lambda>0$ için sonsuzdur ve bu tür ağır kuyruklu değişkenlere aşağıdaki üstel yöntem uygulanamaz.

<!--en:d407409d-->
Markov eşitsizliğini negatif olmayan $e^{\lambda X}$ rastgele değişkenine uygulamak sınırı tek satırda verir. $\lambda>0$ için $x\mapsto e^{\lambda x}$ kesin artan olduğundan $\{X\geq t\}$ olayı $\{e^{\lambda X}\geq e^{\lambda t}\}$ olayıyla özdeştir; dolayısıyla

<!--en:ac5d0580-->
Her $\lambda>0$ seçimi geçerli bir üst sınır üretir; infimum almak yalnızca bunlar arasındaki en sıkı olanı tutar. Bu iki adımlı reçeteye *Chernoff yöntemi* denir.

<!--en:e8e3cfd0-->
Üstel fonksiyonun doğru üstleyen olmasının eşit derecede belirleyici ikinci bir nedeni daha vardır. $S=X_1+\cdots+X_n$ bağımsız rastgele değişkenlerin bir toplamı olduğunda $e^{\lambda S}=\prod_{i=1}^n e^{\lambda X_i}$ bağımsız çarpanların bir çarpımına dönüşür ve bağımsız değişkenlerin çarpımının beklentisi beklentilerinin çarpımıdır:

<!--en:fe91d47f-->
Böylece bir toplamın moment üreten fonksiyonu terimlerinin MGF'lerinin çarpımına ayrışır; dolayısıyla Chernoff sınırının logaritması $n$ parçanın toplamına bölünür ve $n$ ile doğrusal ölçeklenir. Hiçbir polinom üstleyen bu özelliğe sahip değildir: $\mathbb{E}[S^4]$ dördüncü momentlerin çarpımına ayrışmaz. Geriye kalan tek iş tek bir toplananın MGF'sini sınırlamaktır.

<!--en:f7e3524a-->
### Adil Madeni Para

<!--en:a275b2d1-->
Genel ispatın her adımını şimdiden barındırdığı için adil madeni para örneğini sonuna kadar çözelim. Merkezlenmiş bir atış olan $Z=X-\tfrac12$ eşit olasılıkla $\pm\tfrac12$ değerlerini alır; bu nedenle MGF'si $\mathbb{E}[e^{\lambda Z}]=\cosh(\lambda/2)$ olur. $\cosh u$ ve $e^{u^2/2}$ fonksiyonlarının Taylor serilerini terim terim karşılaştırmak şunu verir:

<!--en:0f0b4527-->
çünkü $(2k)!\geq2\cdot4\cdots(2k)=2^kk!$ eşitsizliği geçerlidir: $(2k)!$ çarpımının yalnızca çift çarpanları bile şimdiden $2^kk!$ değerini üretir ve her tek çarpan en az $1$ değerindedir. $u=\lambda/2$ koyduğumuzda tek bir merkezlenmiş atışın her $\lambda$ için $\mathbb{E}[e^{\lambda Z}]\leq e^{\lambda^2/8}$ sağladığını görürüz. Karşılaştırmak gerekirse $\mathcal N(0,\sigma^2)$ Gauss dağılımı için (integralde tam kareye tamamlayarak bulunan) $\mathbb{E}[e^{\lambda X}]=e^{\lambda^2\sigma^2/2}$ bağıntısı geçerlidir; yani merkezlenmiş bir paranın MGF'si hiçbir zaman standart sapması $\tfrac12$ olan bir Gauss dağılımınınkinden büyük değildir.

<!--en:45ee01a3-->
Şimdi $n$ bağımsız atışı ele alalım. $\hat p-\tfrac12\geq t$ olayı $\sum_{i=1}^n Z_i\geq nt$ ile aynı olduğundan Chernoff yöntemi ve çarpım kuralı şunu verir:

<!--en:11afdb44-->
Üs, $\lambda$ cinsinden basit bir paraboldür. :numref:`fig_mdl-conc-majorants` içindeki (b) paneli bunu $-10\lambda+12.5\lambda^2$ değerine eşit olduğu $n=100$ ve $t=0.1$ durumu için çizer. Herhangi bir $\lambda>0$ geçerli bir sınır verir; örneğin $\lambda=0.1$ noktasında $e^{-0.875}\approx0.42$ elde edilir. En sıkı sınır parabolün $\lambda=4t$ tepe noktasında yer alır ve burada üs $-4nt^2+2nt^2=-2nt^2$ biçimine sadeleşir. Simetri gereği alt kuyruk da aynı sınıra uyar ve iki kuyruğun toplanması şunu verir:

<!--en:c3a2cba4-->
$t$ kadar sapma olasılığı artık $nt^2$ cinsinden üstel olarak azalır. $n=100$ ve $t=0.1$ değerlerinde bu sınır $2e^{-2}\approx0.27$ verirken, $n=1{,}000$ değerinde $2e^{-20}\approx4.1\times10^{-9}$ düzeyine düşerek Chebyshev'in $0.025$ sınırına kıyasla çarpıcı bir iyileşme sağlar.

<!--en:85d63a19-->
Üstel üstleyen neden bu kadar iyi çalışır? $S=nt$ eşiğinde $e^{\lambda(S-nt)}$ fonksiyonu $1$ değerine eşitken, olasılık kütlesinin neredeyse tamamının oturduğu $S=0$ ortalamasında $n$ cinsinden üstel derecede küçük olan $e^{-\lambda nt}$ değerine büzülür. $\lambda$ değerini sonsuza götürmemizi engelleyen şey, fonksiyonun $S>0$ bölgesinde dik biçimde büyümesi ve bu yüzden yukarı yönlü dalgalanmaların orantısız ağırlık taşımasıdır. $e^{n\lambda^2/8}$ ile sınırlanan MGF çarpımı bu cezayı ölçer ve en uygun $\lambda=4t$ seçimi ikisi arasındaki tam dengeyi kurar.

<!--en:e45ea395-->
Tüm türetmenin paranın tek bir özelliğine dayandığına dikkat edin: merkezlenmiş bir atışın MGF'si, paranın değer aralığının yarısı olan $\tfrac12$ standart sapmalı bir Gauss dağılımının MGF'si $e^{\lambda^2/8}$ ile sınırlıdır. Hoeffding lemması bu tek adımı genelleştirerek bir $[a,b]$ aralığına hapsolmuş *her* rastgele değişkenin $\tfrac12$ yerine $(b-a)/2$ gelmek üzere aynı sınıra uyduğunu gösterir.

<!--en:a77781d1-->
### Hoeffding Lemması ve Hoeffding Eşitsizliği

<!--en:3e396575-->
Bir test kümesi kaybı nadiren adil bir madeni paradır. %8.3 düzeyindeki bir hata oranı ağır biçimde yanlı bir para gibi davranır ve kırpılmış bir kayıp yalnızca $0$ ile $1$ değil sürekli bir değerler kümesi alır. Adil paranın üstel sınırının *herhangi* bir sınırlı rastgele değişken için geçerli olmasını isteriz. Bunu sağlayan lemma bölümün ana teknik adımıdır ve ispatı varyanslara ilişkin tek bir temel gerçeğe dayanır.

<!--en:fe825fae-->
**Önerme (sınırlı bir değişkenin varyansı).** *$Y$ değişkeni $[a,b]$ aralığında değerler alıyorsa $\textrm{Var}(Y)\leq(b-a)^2/4$ olur; $Y$ değişkeni $a$ ve $b$ değerlerinin her birini $\tfrac12$ olasılıkla aldığında eşitlik sağlanır.*

<!--en:63211349-->
**İspat.** Her $c$ merkezi seçimi için $\mathbb{E}[(Y-c)^2]=\textrm{Var}(Y)+(\mathbb{E}[Y]-c)^2$ olduğundan beklenen karesel sapmayı ortalama minimize eder. $c=(a+b)/2$ seçildiğinde $[a,b]$ aralığındaki her nokta orta noktaya en fazla $(b-a)/2$ uzaklıktadır; dolayısıyla

<!--en:5a17d374-->
$Y$ iki uç nokta olan $a$ ve $b$ üzerine eşit kütle koyduğunda her iki eşitsizlik de eşitliğe dönüşür. $\blacksquare$

<!--en:a7424577-->
$[0,1]$ üzerindeki adil madeni para $\tfrac14$ varyansıyla tam olarak bu uç durumdur. Eldeki bu varyans sınırıyla Hoeffding lemmasını ispatlayabiliriz.

<!--en:ccf753de-->
**Önerme (Hoeffding lemması).** *$X$, $[a,b]$ aralığında değerler alan ve $\mathbb{E}[X]=0$ sağlayan bir rastgele değişken olsun. Bu durumda her $\lambda\in\mathbb{R}$ için,*

<!--en:7fcdc6ac-->
**İspat.** $\psi(\lambda)=\log\mathbb{E}[e^{\lambda X}]$ log-MGF'sinin $\lambda^2(b-a)^2/8$ parabolünden daha hızlı büyümediğini göstermek istiyoruz. $X$ sınırlı olduğundan $\psi$ her yerde sonlu ve düzgündür; bu da beklenti altında türev almamıza olanak tanır. $\lambda=0$ noktasında $\psi(0)=\log 1=0$ olur ve

<!--en:acfe3fa8-->
Tıpkı üstel bir ailenin log-bölüşüm fonksiyonunda olduğu gibi (:numref:`sec_mdl-exponential-family`), $\psi$ fonksiyonunun ikinci türevi bir varyanstır. $X$ dağılımını $e^{\lambda x}$ ile yeniden ağırlıklandırıp normalleştirerek $q_\lambda$ *eğik* dağılımını tanımlayalım. $q_\lambda$ altında $\psi'(\lambda)$ ifadesi $X$ değişkeninin ortalamasıdır ve bir kez daha türev almak şunu verir:

<!--en:9158a2ab-->
Kritik nokta şudur ki üstel eğme yalnızca noktaları yeniden ağırlıklandırır; kütleyi hiçbir zaman $[a,b]$ dışına taşımaz. Bu nedenle varyans sınırımız her $\lambda$ değerinde $q_\lambda$ için geçerliliğini korur ve $\psi''(\lambda)\leq(b-a)^2/4$ verir. Lagrange kalan terimli Taylor teoremi artık ispatı tamamlar: $0$ ile $\lambda$ arasındaki bir $\xi$ için,

<!--en:469c63e6-->
ve her iki tarafın üstelini almak :eqref:`eq_mdl-hoeffding-lemma` ile verilen sonucu verir. $\blacksquare$

<!--en:f9b74ef7-->
Sözlü olarak ifade edersek, sınırlı ve merkezlenmiş herhangi bir rastgele değişkenin moment üreten fonksiyonu, standart sapması $(b-a)/2$ olan bir Gauss dağılımınınkinden büyük değildir. Merkezlenmiş bir para için $b-a=1$ olduğundan lemma, Taylor serisiyle ispatladığımız $\cosh(\lambda/2)\leq e^{\lambda^2/8}$ sınırını anında geri verir. Bu tek bileşen yerine oturduğunda, madeni para ispatımız bağımsız sınırlı değişkenlerin herhangi bir ortalamasına kelimesi kelimesine taşınır.

<!--en:7be4ebfc-->
**Önerme (Hoeffding eşitsizliği).** *$X_1,\ldots,X_n$, $X_i\in[a,b]$ koşulunu sağlayan bağımsız rastgele değişkenler ve $\bar X = \frac1n\sum_i X_i$ olsun. Bu durumda her $t>0$ için,*

<!--en:1b9f371f-->
**İspat.** $Z_i = X_i - \mathbb{E}[X_i]$ olsun. Her bir $Z_i$ sıfır ortalamalıdır ve $b-a$ uzunluğunda bir aralıkta yer alır; dolayısıyla Hoeffding lemması her terime uygulanır. Herhangi bir $\lambda>0$ için Chernoff yöntemi :eqref:`eq_mdl-chernoff` ve çarpım kuralı şunu verir:

<!--en:e2d7d4bc-->
Bu ifade, $1$ yerine $(b-a)^2$ gelmesi dışında madeni para için minimize ettiğimiz parabolün aynısıdır. Minimumu $\lambda = 4t/(b-a)^2$ noktasında gerçekleşir ve burada üs $-2nt^2/(b-a)^2$ değerine eşittir. Aynı argümanı $-Z_i$ değişkenlerine uygulamak alt kuyruğu da aynı büyüklükle sınırlar ve iki kuyruğun toplanması $2$ çarpanını üretir. $\blacksquare$

<!--en:50cf3031-->
Böylece $n$ bağımsız sınırlı değişkenin örneklem ortalaması, $t$ büyüklüğü $b-a$ aralığı biriminde ölçülmek üzere, beklentisinden $nt^2$ cinsinden üstel olarak azalan bir olasılıkla $t$ kadar sapar. Sınırın nelere ihtiyaç *duymadığına* dikkat edin: Gauss dağılımı varsayımı yok, varyans tahmini yok ve asimptotik limit yok. Yalnızca sınırlılık ve bağımsızlık ister ve her sonlu $n$ değerinde geçerlidir. Buna karşılık bağımsızlık gerçek bir gerekliliktir: bu sınır bir Markov zincirinin birbiriyle ilişkili örneklemlerine uygulanamaz.

<!--en:75e82ffc-->
İspata geri dönüp baktığınızda tüm aralıkların aynı uzunlukta olmasına aslında hiç ihtiyaç duymadığımızı fark edeceksiniz. Bağımsız merkezlenmiş değişkenler $Y_i\in[a_i,b_i]$ koşulunu sağlıyorsa Hoeffding lemması sınırlarının çarpımı $n(b-a)^2$ yerine $\sum_i(b_i-a_i)^2$ koyar ve aynı karesel minimizasyon şunu verir:

<!--en:c2053c1e-->
Eşit olmayan aralıklara yönelik bu sürümü birazdan yüksek boyutlarda rastgele yönleri incelerken devreye sokacağız.

<!--en:4443fb29-->
Hoeffding eşitsizliğini pratik bir test kümesi büyüklüğüne çevirelim. $[0,1]$ aralığındaki kayıplar için $b-a=1$ olduğundan $n\geq\log(2/\delta)/(2t^2)$ sağlandığı anda başarısızlık olasılığı en fazla $\delta$ olur. Bir hata oranını $\delta=0.05$ başarısızlık olasılığıyla $t=0.01$ hata payı içinde tahmin etmek için $n\geq\log 40/(2\cdot10^{-4})=18{,}444.4$, yani $18{,}445$ test örneğine ihtiyacımız vardır. Bu sayı :numref:`chap_classification_generalization` içinde aktarılan değerdir ve asimptotik Gauss yaklaşıklığının önerdiği 9604 örneğin kabaca iki katıdır.

<!--en:0ef32e6d-->
Eşdeğer olarak :eqref:`eq_mdl-hoeffding` ifadesinin sağ tarafını $\delta$ değerine eşitleyip $t$ için çözmek uygulamada kullanılan güven aralığı biçimini verir: en az $1-\delta$ olasılıkla,

<!--en:4feee026-->
Tıpkı $\hat\mu\pm1.96\,\hat\sigma/\sqrt n$ Gauss aralığında olduğu gibi yarı genişlik $1/\sqrt n$ hızıyla küçülür, ancak katı bir sonlu örneklem garantisiyle birlikte gelir.

<!--en:2398c3e5-->
10 000 görüntüde 830 hata yapan sınıflandırıcımıza $\delta=0.05$ düzeyinde geri dönersek, Hoeffding sınırı $\pm1.96\sqrt{0.083\cdot0.917/10^4}=\pm0.54\%$ olan Gauss aralığına kıyasla $\pm1.36\%$ verir. İkisi yalnızca sabitlerinde ayrılır: Hoeffding $\hat\sigma=0.28$ ampirik standart sapmasının yerine en kötü durum değeri olan $(b-a)/2=0.5$ sayısını, $1.96$ Gauss kantilinin yerine ise $\sqrt{2\log(2/\delta)}=2.72$ değerini koyarak aralığı $2.5$ kat genişletir. Verinin gerçek yayılımı değer aralığından çok daha küçük olduğunda Hoeffding kaçınılmaz olarak tutucu kalır; bu boşluğu aşağıda Bernstein eşitsizliği kapatacaktır.

<!--en:7e5e4b8f-->
Hoeffding lemmasındaki $\tfrac18$ sabitinin keskinleştirilip keskinleştirilemeyeceği merak edilebilir. Keskinleştirilemez: $[a,b]$ aralığının her iki uç noktasına $\tfrac12$ olasılık koyan bir değişken $\lambda$ cinsinden ikinci mertebede $\tfrac18$ değerine ulaşır (Alıştırma :exref:`ex_mdl-concentration-generalization-random-signs`).

<!--en:58aa8009-->
### Sayılarla Adil Madeni Para

<!--en:489840b6-->
$t=0.1$ değerinde Hoeffding'in $2e^{-2nt^2}$ sınırının adil madeni paranın tam kuyruk olasılığına ne kadar yaklaştığını görelim. Her ikisini oranlarıyla birlikte yazdırıyor ve Chebyshev sınırıyla beraber logaritmik ölçekte $n$ değerine karşı çiziyoruz.

<!--en:0cd3e47c-->
$n=10$ değerinde her iki sınır da $1$ değerini aşar ve bilgi vermez. $n=100$ değerinde Chebyshev'in $0.25$ sınırı aslında Hoeffding'in $0.27$ sınırından ufak bir farkla daha sıkıdır: küçük örneklem büyüklüklerinde baş katsayılar belirleyicidir ve Chebyshev $\tfrac14$ tam varyansını bilmenin avantajından yararlanır. Ancak $n$ büyüdüğünde üstel hız tamamen baskın çıkar. Hoeffding $n=1{,}000$ değerinde tam kuyruğun 15 katı, $n=5{,}000$ değerinde ise 57 katı içinde kalır.

<!--en:43ff527d-->
Logaritmik grafikte tam kuyruk ile Hoeffding sınırı birbirine neredeyse paralel düz doğrular çizer. Hoeffding sınırının logaritması atış başına $2t^2=0.02$ düşerken, tam kuyruk atış başına kabaca $0.0201$ düşer. Bu daha keskin eğim, $0.6$ olasılıklı yanlı bir para ile adil bir para arasındaki $D_{\textrm{KL}}(0.6\|0.5)=0.6\log1.2+0.4\log0.8$ Kullback-Leibler ıraksamasıdır (:numref:`sec_mdl-divergences-distances`). Chernoff yöntemini bir Bernoulli değişkeninin tam MGF'si ile uygulamak bu tam hızı geri verir (Alıştırma :exref:`ex_mdl-concentration-generalization-chernoff-coins`).

<!--en:c23553ef-->
Elbette $n$ çok küçük olduğunda hiçbir eşitsizlik ortada olmayan bir kanıtı yoktan var edemez. Bölüm girişindeki 13 atışta 9 kez tura gelen ve $\tfrac12$ ortalamasından $t=2.5/13$ sapma gösteren madeni parayı hatırlayın. Böyle bir sapma üzerinde Hoeffding sınırı $2e^{-2\cdot13\cdot(2.5/13)^2}=2e^{-0.96}\approx0.77$ olur ve hiçbir seçeneği elemez. Tam iki yönlü binom olasılığı bile $0.27$ değerindedir: on üç atış adil bir parayı elemek için tek başına yeterli değildir.

<!--en:d65dbf46-->
### Alt-Gauss ve Alt-Üstel Değişkenler

<!--en:d20055f8-->
%8.3 hata oranlı sınıflandırıcımız için Hoeffding aralığı Gauss aralığından 2.5 kat daha genişti; çünkü bir 0/1 kaybının yalnızca değer aralığını biliyor ve küçük varyansını göz ardı ediyordu. *Bernstein eşitsizliği* her ikisini de hesaba katar.

<!--en:475564f9-->
**Önerme (Bernstein eşitsizliği).** *$X_1,\ldots,X_n$, $\textrm{Var}(X_i)\leq\sigma^2$ ve $|X_i-\mathbb{E}[X_i]|\leq M$ koşullarını sağlayan bağımsız değişkenler olsun. Bu durumda her $t>0$ için,*

<!--en:0946fa8b-->
İspat yine hem varyansı hem de değer aralığını izleyen bir MGF sınırıyla eşleştirilmiş Chernoff yöntemidir :cite:`Boucheron.Lugosi.Massart.2013` (Alıştırma :exref:`ex_mdl-concentration-generalization-bernstein` içinde ayrıntılı olarak türetilmiştir). Paydadaki iki rejime bakalım. $t$ küçük olduğunda $\sigma^2$ terimi $Mt/3$ terimine baskın çıkar ve sınır *gerçek* $\sigma^2$ varyansına sahip bir Gauss kuyruğu gibi davranır. $t$ büyük olduğunda ise doğrusal $Mt/3$ terimi kontrolü devralır ve kuyruk $t^2$ cinsinden bir Gauss gibi değil, $t$ cinsinden yalnızca üstel olarak azalır.

<!--en:c8dd9145-->
Varyansı hesaba katmak uygulamada ne kadar yardımcı olur? $n=10{,}000$ test örneği üzerinde %2 hata oranına sahip bir sınıflandırıcıyı düşünün: her 0/1 kaybının varyansı $\sigma^2=0.02\cdot0.98$ iken merkezlenmiş sapması $M=1$ koşulunu sağlar. :eqref:`eq_mdl-bernstein` ifadesinin sağ tarafını $\delta$ değerine eşitlemek $t$ cinsinden ikinci dereceden bir denklem, yani $nt^2/(2(\sigma^2+t/3))=\log(2/\delta)$ bağıntısını üretir. Aşağıda bu karesel denklemi $\delta=0.05$ düzeyinde hem %8.3 hem de %2 hata oranlarımız için Hoeffding ve Gauss aralığıyla yan yana çözüyor; hem yerine koyma tahminini (varyansta gözlenen oranı kullanarak) hem de çıktıdan hemen sonra açıklayacağımız tam garantili sürümü hesaplıyoruz.

<!--en:7e040978-->
`half_widths(p, 10000)` ifadesini hem $8.3\%$ hem de $2.0\%$ hata oranlarında hesaplamak, ortaya çıkan %95 güven yarı genişliklerini dört yöntemin tamamında karşılaştırır:

<!--en:743b7a97-->
%2 hata oranında Bernstein'ın yerine koyma yarı genişliği Hoeffding'in $\pm1.36\%$ değerine kıyasla $\pm0.39\%$ düzeyine büzülür: bu yaklaşık üç buçuk kat daha sıkıdır ve asimptotik Gauss değeri olan $\pm0.27\%$ sınırının $1.4$ katı içindedir. %8.3 hata oranında iyileşme daha küçük ama yine de kayda değerdir ve $\pm1.36\%$ aralığını $\pm0.76\%$ düzeyine daraltır.

<!--en:8f5269f3-->
Tam konuşmak gerekirse bu iki yerine koyma sayısı ($\pm0.39\%$ ve $\pm0.76\%$) henüz gerçek sonlu örneklem garantileri değildir. Kod $p(1-p)$ varyansında gözlenen $\hat p$ oranını yerine koymuştur; oysa Bernstein eşitsizliği tıpkı Gauss aralığına karşı yönelttiğimiz itirazda olduğu gibi *gerçek* varyans üzerinde bir üst sınır gerektirir. Neyse ki bunu düzeltmek zahmetsizdir. Sınır geçerli olduğu sürece gerçek hata oranı en fazla $\hat p+t$ olduğundan aynı denklemi en kötü durum varyansı olan $(\hat p+t)(1-\hat p-t)$ ile çözmemiz yeterlidir. Bu sabit nokta denklemini (hücrenin yaptığı gibi) yinelemek yarı genişlikleri yalnızca çok az iterek tam garantili $\pm0.43\%$ ve $\pm0.79\%$ değerlerine taşır. Bu da açılış sorumuza keskin bir yanıt verir: 10 000 görüntüde 830 hata yapan sınıflandırıcının gerçek hata oranı %95 güvenle %8.3 değerinin yaklaşık $0.8\%$ komşuluğundadır. Uygulamadaki modeller çoğunlukla yüzde birkaçlık hata oranlarında çalıştığından varyansa duyarlı sınırlar somut bir fark yaratır.

<!--en:56216725-->
Bir adım geri çekilip baktığımızda Hoeffding ispatının toplananların tek bir özelliğine dayandığını görürüz: moment üreten fonksiyonları bir Gauss dağılımınınkiyle sınırlıydı. Bu özelliğe bir ad vermek aynı ispatı sınırsız rastgele değişkenlere genişletmemizi sağlar ve tam olarak nerede çalışmayı bıraktığını netleştirir. Merkezlenmiş MGF'si hiçbir zaman $\mathcal N(0,\sigma^2)$ dağılımınınkini aşmayan bir $X$ rastgele değişkenine $\sigma^2$ *varyans vekilli* **alt-Gauss** denir:

<!--en:6a7264a1-->
Her alt-Gauss değişkenin kuyrukları en az bir Gauss dağılımınınkiler kadar hafiftir: Chernoff yöntemini $\lambda=t/\sigma^2$ ile uygulamak $P(|X-\mathbb{E}[X]|\geq t)\leq2e^{-t^2/(2\sigma^2)}$ sınırını verir. Buradaki $\sigma^2$ parametresinin gerçek varyans olmak zorunda olmayan bir *vekil* olduğunu unutmayın. :eqref:`eq_mdl-subgaussian` ifadesinin her iki tarafını $\lambda$ cinsinden ikinci mertebeye kadar karşılaştırmak vekilin hiçbir zaman $\textrm{Var}(X)$ değerinden küçük olamayacağını, ama çok daha büyük olabileceğini gösterir: %2 hatalı bir 0/1 sonucunun varyansı $0.0196$ iken Hoeffding lemması $\tfrac14$ vekilini verir ki Hoeffding aralığının bu kadar geniş olmasının tam nedeni de budur.

<!--en:7780d7b9-->
Üç standart aile alt-Gauss özelliğindedir. Bir $\mathcal N(\mu,\sigma^2)$ Gauss dağılımı eşitlikle $\sigma^2$ vekiline sahiptir; $[a,b]$ üzerindeki herhangi bir değişken Hoeffding lemması uyarınca $(b-a)^2/4$ vekiline sahiptir; $\xi\in\{-1,+1\}$ tekdüze rastgele işareti ise daha önceki seri karşılaştırmamızdan $\mathbb{E}[e^{\lambda\xi}]=\cosh\lambda\leq e^{\lambda^2/2}$ çıktığından $1$ vekiline sahiptir. En güzeli de alt-Gauss özelliğinin ortalama alma altında korunmasıdır: $X_1,\ldots,X_n$ değişkenleri $\sigma^2$ vekiliyle bağımsızsa çarpım kuralı $\bar X$ ortalamasına $\sigma^2/n$ vekilini kazandırır ve dolayısıyla $P(|\bar X-\mathbb{E}\bar X|\geq t)\leq2e^{-nt^2/(2\sigma^2)}$ sağlanır.

<!--en:32024fd7-->
Bununla birlikte iyi huylu her rastgele değişken alt-Gauss değildir ve hemen bir sonraki adımda ihtiyaç duyacağımız büyüklük de bunlardan biridir. Bir Gauss vektörünün karesel uzunluğu standart Gauss değişkenlerinin karelerinin toplamıdır ve tek bir standart Gauss $x$ için tam kareye tamamlama işlemi şunu verir:

<!--en:ca5e4aed-->
buna karşılık beklenti her $\lambda\geq\tfrac12$ için sonsuza ıraksar. MGF $\lambda=\tfrac12$ noktasında patladığından :eqref:`eq_mdl-subgaussian` koşulu hiçbir varyans vekili altında $x^2$ için sağlanamaz: sağ kuyruğu bir Gauss sınırı için fazla yavaş biçimde, $e^{-t/2}$ gibi azalır.

<!--en:b49dc61b-->
Yine de $\lambda=0$ çevresindeki kısıtlı bir pencerede Gauss biçimli bir MGF sınırı *geçerlidir*. Aşağıdaki koşul sağlanıyorsa bir $X$ rastgele değişkeninin $(\nu,\alpha)$ parametreli **alt-üstel** olduğunu söyleriz:

<!--en:549b8bcd-->
Burada $\nu^2$ parametresi $\lambda=0$ yakınında yerel bir varyans vekili gibi davranırken, $1/\alpha$ kabul edilebilir pencerenin yarı genişliğini belirleyerek Chernoff yönteminin ne kadar büyük bir $\lambda$ seçebileceğini üstten sınırlar. :numref:`subsec_mdl-thin-shell` içinde $x^2$ değişkeninin $\nu=2$ ve $\alpha=4$ ile alt-üstel olduğunu göreceğiz. Chernoff yöntemini alt-üstel değişkenlerin ortalamasına uyguladığımızda optimizasyon doğal olarak bu pencerenin sınırında ikiye ayrılır. İlk okumada ispatı atlayabilirsiniz; bir sonraki alt bölüm yalnızca önermenin ifadesini kullanır.

<!--en:95c2ab41-->
**Önerme (alt-üstel kuyruk sınırı).** *$X_1,\ldots,X_n$ bağımsız ve $(\nu,\alpha)$-alt-üstel olsun. Bu durumda her $t>0$ için,*

<!--en:a1ee5b0e-->
**İspat.** Herhangi bir $0<\lambda\leq1/\alpha$ için Chernoff yöntemi ve çarpım kuralı $P(\bar X-\mathbb{E}[\bar X]\geq t)$ olasılığını $\exp(-\lambda nt+n\lambda^2\nu^2/2)$ ile sınırlar. $t\leq\nu^2/\alpha$ olduğunda kısıtsız minimize edici $\lambda=t/\nu^2$ pencerenin içine düşer ve $e^{-nt^2/(2\nu^2)}$ verir. $t>\nu^2/\alpha$ olduğunda ise bu minimize edici pencerenin dışında kalır; bu yüzden $\lambda$ parametresini kabul edilebilir en büyük değer olan $\lambda=1/\alpha$ noktasına sabitleriz. Üs $-nt/\alpha+n\nu^2/(2\alpha^2)$ olur ve $\nu^2/\alpha<t$ olduğundan bu ifade en fazla $-nt/\alpha+nt/(2\alpha)=-nt/(2\alpha)$ değerindedir. İki rejimi birleştirmek en fazla $-\tfrac n2\min(t^2/\nu^2,t/\alpha)$ olan bir üs verir. Alt kuyruk da $\lambda\in[-1/\alpha,0)$ kullanılarak aynı biçimde elde edilir. $\blacksquare$

<!--en:f699a82d-->
Alt-Gauss ortalamalarla olan karşıtlık artık son derece açıktır. Sınırlı veya alt-Gauss değişkenlerin ortalamaları her ölçekte $e^{-ct^2}$ biçimli Gauss tipi kuyruklara sahiptir. Bir alt-üstel ortalama ise $\nu^2/\alpha$ altındaki ılımlı sapmalar için aynı Gauss kuyruğunu sergiler, ardından daha uzakta daha yavaş olan $e^{-nt/(2\alpha)}$ üstel kuyruğuna geçer.

<!--en:45577ad9-->
## Yüksek Boyutta Olasılık

<!--en:b22ac90a-->
Şimdiye kadar sınırlarımız tek bir örneklem ortalamasını korudu. Şimdi $\mathbb{R}^d$ uzayında $d$ bağımsız koordinata sahip rastgele bir vektörü ele alalım: hem karesel uzunluğu hem de diğer vektörlerle yaptığı iç çarpımlar bu $d$ koordinat üzerindeki toplamlardır. Dolayısıyla yoğunlaşma eşitsizlikleri yüksek boyutlu uzayın geometrisini yönetir. Doğrudan bu alt bölümden başlıyorsanız bölümün ilk yarısından yalnızca iki sonuca ihtiyacınız vardır: karesel uzunluklar için alt-üstel kuyruk sınırı :eqref:`eq_mdl-subexponential-tail` ve iç çarpımlar için eşit olmayan aralıklı Hoeffding sınırı :eqref:`eq_mdl-hoeffding-unequal`.

<!--en:f7630263-->
### İnce Kabuk

<!--en:1b2538e2-->
$28\times28$ boyutlu bir görüntüyle aynı sayıda koordinata sahip standart bir $\mathbf x\sim\mathcal N(\mathbf 0,\mathbf
I_{784})$ Gauss vektörü çekin. Olasılık yoğunluğu en yüksek değerini orijinde alır. Ne var ki şaşırtıcı biçimde $\mathbf x$ vektörünün orijine (tipik uzunluğunun yarısı olan) 14 uzaklık içine düşme olasılığı kabaca $10^{-110}$ düzeyindedir; bu değer 784 standart Gauss karesinin toplamının en fazla 196 olma şansıdır. Bir bilgisayarda çekebileceğiniz hiçbir örneklem modun yakınında tek bir nokta bile barındırmayacaktır. Bunun yerine tipik bir çekiliş $28.0\pm0.7$ normuna sahiptir.

<!--en:99ae31b5-->
Bunun açıklaması, $\|\mathbf x\|^2=\sum_{i=1}^d x_i^2$ ifadesinin her biri $1$ ortalamalı $d$ bağımsız terimin toplamı ve dolayısıyla $\|\mathbf x\|^2/d$ oranının bir örneklem ortalaması olmasıdır. $x_i^2$ sınırsız olduğundan Hoeffding eşitsizliği uygulanamaz, ancak alt-üstel sınırımız bu durumu temiz biçimde ele alır.

<!--en:256dd178-->
**Önerme (norm yoğunlaşması).** *$\mathbf x\sim\mathcal N(\mathbf 0,\mathbf I_d)$ olsun. Her $0<\varepsilon\leq 1$ için,*

<!--en:18b98dc0-->
**İspat.** Argüman üç kısa adımda ilerler. İlk olarak bir kuvvet serisi karşılaştırması (Alıştırma :exref:`ex_mdl-concentration-generalization-chi-square-tail`), merkezlenmiş bir karenin MGF'si olan $e^{-\lambda}/\sqrt{1-2\lambda}$ fonksiyonunun şu eşitsizliği sağladığını gösterir:

<!--en:99c1f53d-->
:eqref:`eq_mdl-subexponential` terminolojisiyle $x_i^2$ değişkeni $\nu=2$ ve $\alpha=4$ ile alt-üsteldir. İkinci olarak alt-üstel kuyruk sınırını :eqref:`eq_mdl-subexponential-tail` $n=d$ ve $t=\varepsilon$ ile uygulamak şunu verir:

<!--en:96f5249c-->
Üçüncü olarak karesel normdan normun kendisine geçeriz. $z=\|\mathbf x\|/\sqrt d\geq0$ olsun. $|z-1|\geq\varepsilon$ sağlandığı her durumda $z+1\geq1$ olduğundan $|z^2-1|=|z-1|\,(z+1)\geq\varepsilon$ eşitsizliği de sağlanır. Dolayısıyla norma ilişkin olay karesel norma ilişkin olayın alt kümesidir ve onun üst sınırını miras alır. $\blacksquare$

<!--en:cd78359b-->
Kısacası standart bir Gauss vektörünün uzunluğunun $\sqrt d$ değerinden sabit bir oran kadar sapma olasılığı $d$ boyutu cinsinden üstel olarak azalır. $\varepsilon\leq1$ kısıtının, $\varepsilon=1$ ötesindeki üst kuyruğu $e^{-d\varepsilon/8}$ gibi yalnızca üstel azalan *karesel* normu sınırlamanın bir yan ürünü olduğuna dikkat edin (Alıştırma :exref:`ex_mdl-concentration-generalization-chi-square-tail`). Normun kendisi ise her ölçekte bir Gauss kuyruğunu korur: $(1+\varepsilon)\sqrt d$ değerini aşmak karesel normu $(1+2\varepsilon+\varepsilon^2)d$ üzerine çıkmaya zorlar ki bunun olasılığı $s=2\varepsilon+\varepsilon^2$ olmak üzere en fazla $e^{-d\min(s,s^2)/8}$ değerindedir; $s\geq\varepsilon^2$ ve $s^2\geq4\varepsilon^2$ olduğundan bu olasılık en fazla $e^{-d\varepsilon^2/8}$ olur.

<!--en:977f9d39-->
Tipik normlardan oluşan bu kabuk ne kadar kalındır? $\mathbb{E}[x^4]=3$ olduğundan her koordinat karesi $\textrm{Var}(x^2)=3-1=2$ sağlar ve buradan $\textrm{Var}(\|\mathbf x\|^2)=2d$ bulunur. Karekökü $d$ çevresinde doğrusallaştırmak $\|\mathbf x\|\approx\sqrt d+(\|\mathbf x\|^2-d)/(2\sqrt d)$ yaklaşıklığını verir; dolayısıyla $\|\mathbf x\|$ normunun standart sapması boyuttan bağımsız olarak yaklaşık $\sqrt{2d}/(2\sqrt d)=1/\sqrt2
\approx0.71$ değerindedir. Çarpıcı biçimde $\mathbb{R}^d$ uzayındaki standart bir Gauss dağılımı, $d$ ne kadar büyürse büyüsün kalınlığı bir mertebesinde kalan $\sqrt d$ yarıçaplı ince bir kabuk üzerinde yoğunlaşır.

<!--en:6576a568-->
Neden tüm olasılık kütlesi moddan bu kadar uzakta oturur? $(2\pi)^{-d/2}e^{-\|\mathbf x\|^2/2}$ bileşik yoğunluğu $\mathbf x$ vektörüne yalnızca $r=\|\mathbf x\|$ yarıçapı üzerinden bağlıyken, $r$ yarıçaplı bir kürenin yüzey alanı $r^{d-1}$ gibi büyür. Yoğunluğu yüzey alanıyla çarptığımızda $\|\mathbf x\|$ yarıçapının dağılımı $r^{d-1}e^{-r^2/2}$ ile orantılı çıkar. $r$ büyüdükçe $r^{d-1}$ hacim çarpanı patlarken $e^{-r^2/2}$ yoğunluğu hızla çakılır; ikisinin çarpımı $(d-1)\log r-r^2/2$ ifadesinin türevinin sıfırlandığı noktada, yani $r=\sqrt{d-1}$ yarıçapında zirve yapar. :numref:`fig_mdl-conc-shell` içindeki (a) paneli $d=20$ boyutunda hacim ile yoğunluk arasındaki bu rekabeti gösterir.

<!--en:9152077f-->
Normu $\sqrt d$ olan tipik bir noktada noktasal yoğunluk orijindeki değerinin $e^{-d/2}$ katıdır ($d=784$ olduğunda $10^{-170}$ gibi küçücük bir sayı); buna karşın $\sqrt d$ yarıçapında o kadar fazla yüzey alanı vardır ki kütlenin neredeyse tamamı orada yaşar. (b) paneli $d=2$ ile $d=512$ arasında $\|\mathbf x\|$ normunun tam yoğunluğunu sergiler: tepeler $\sqrt d$ gibi dışarı doğru ilerlerken genişlikleri $1/\sqrt2$ yakınında sabit kalır.

<!--en:1fa91c78-->
![İnce kabuk. (a) $d=20$ boyutunda $e^{-r^2/2}$ Gauss yoğunluğu $r$ yarıçapıyla düşer, $r$ yarıçapındaki kabuğun $r^{d-1}$ hacmi büyür ve ikisinin çarpımı olan $\|\mathbf{x}\|$ yoğunluğu, yoğunluğun en büyük olduğu orijinden çok uzakta $\sqrt{d-1}$ noktasında zirve yapar; her eğri maksimumu 1 olacak biçimde ölçeklenmiştir. (b) $\mathbf{x}\sim\mathcal{N}(\mathbf{0},\mathbf{I}_d)$ ve $d=2,8,32,128,512$ için $\|\mathbf{x}\|$ normunun tam yoğunluğu. Merkezler $\sqrt{d}$ gibi dışarı kayarken genişlikler $1/\sqrt{2}$ yakınında kalır.](../img/mdl-prob-conc-shell.svg)

<!--en:214c2c2a-->
Sınırımızın tam sayısal değeri yakalamasa da $d$ cinsinden üstel ölçeklenmeyi yakaladığına dikkat edin. $d=784$ boyutunda 14 altındaki bir norm $\varepsilon=\tfrac12$ değerine karşılık gelir ve bunun için :eqref:`eq_mdl-norm-concentration` tam değer olan $10^{-110}$ karşısında $2e^{-784/32}=2e^{-24.5}\approx5\times10^{-11}$ verir. Paydadaki $8$ sabiti gevşektir, ancak nitel sonuç, yani $d$ cinsinden üstel azalım tam isabetlidir.

<!--en:1aa17ceb-->
### Rastgele Yönlerin Neredeyse Dikliği

<!--en:eb86ec4c-->
:numref:`sec_mdl-geometry-linear-algebraic-ops` içinde sabit bir birim vektör ile $\mathbb{R}^d$ uzayındaki rastgele bir yön arasındaki açının kosinüsünün $1/d$ varyansına sahip olduğunu görmüştük. Chebyshev eşitsizliğiyle birleştirildiğinde bu bilgi $1/(d\varepsilon^2)$ mertebesinde zayıf bir kuyruk vermişti. Yoğunlaşma bunu üstel bir kuyruğa keskinleştirir ve bu da aynı anda kaç tane rastgele yönün neredeyse birbirine dik olabileceğini saymamıza olanak tanır.

<!--en:fb502286-->
Rastgele işaret vektörleri en temiz hesabı sunar. Herhangi bir $\mathbf u$ birim vektörünü sabitleyin ve bağımsız tekdüze $x_i\in\{-1,+1\}$ işaretleri çekin. $\langle\mathbf x,\mathbf u\rangle$ iç çarpımının her bir $u_ix_i$ terimi sıfır ortalamalıdır ve $2|u_i|$ uzunluğundaki $[-|u_i|,|u_i|]$ aralığında yer alır. Bu aralıkları eşit olmayan aralıklı Hoeffding sınırımızda :eqref:`eq_mdl-hoeffding-unequal` yerine koyduğumuzda payda $4\sum_i u_i^2=4$ olur ve geriye şu kalır:

<!--en:04f2e2e3-->
Rastgele bir işaret vektörünün herhangi bir sabit birim vektörle iç çarpımı bir Gauss kuyruğuyla bir mertebesinde kalır; çünkü $\pm|u_i|$ katkıları büyük ölçüde birbirini götürür. Bu sırada $\mathbf x$ vektörünün normu $\sqrt d$ değerindedir. $s=\varepsilon\sqrt d$ koymak doğrudan $P(|\cos(\mathbf x,\mathbf u)|\geq\varepsilon)\leq2e^{-d\varepsilon^2/2}$ sınırını verir. Standart bir Gauss vektörü $\mathbf x$ için de aynı davranış geçerlidir: her $\mathbf u$ birim vektörü için $\langle\mathbf x,\mathbf u\rangle$ iç çarpımının kendisi standart bir Gauss değişkenidir, dolayısıyla tıpatıp aynı $2e^{-s^2/2}$ kuyruğuna uyar ve ince kabuk da $\|\mathbf x\|$ normunu $\sqrt d$ değerinin yüzde birkaç yakınında tutar.

<!--en:db8defef-->
Eldeki üstel kuyrukla birlikte tek bir ek araç kullanarak aynı anda *pek çok* çifti kontrol edebiliriz: olaylar bağımsız olsun ya da olmasın birkaç olaydan en az birinin gerçekleşme olasılığının bireysel olasılıkların toplamını aşamayacağını söyleyen *birleşim sınırı*. $m$ bağımsız rastgele işaret vektörü alın. Bunlar $m(m-1)/2<m^2/2$ farklı çift oluşturur ve tek bir çiftin $|\cos|\geq\varepsilon$ verme olasılığı en fazla $2e^{-d\varepsilon^2/2}$ kadardır. Birleşim sınırı uyarınca *herhangi* bir çiftin $\varepsilon$ eşiğini aşma olasılığı en fazla $m^2e^{-d\varepsilon^2/2}$ olur. Sonuç olarak $m\leq\sqrt\delta\,e^{d\varepsilon^2/4}$ koşulu sağlandığında en az $1-\delta$ olasılıkla tüm ikili kosinüsler $\varepsilon$ altında kalır. Yüksek boyutlarda $\mathbb{R}^d$ uzayına *üstel* sayıda neredeyse dik vektör sığdırabilirsiniz.

<!--en:86b3fd8e-->
$d=784$ ve $\delta=0.05$ değerlerini yerine koyalım. Bu gevşek sınır bile tüm ikili $|\cos|<0.2$ koşuluyla kabaca 570 yönü ve tüm ikili $|\cos|<0.3$ koşuluyla kabaca $10^7$ yönü garanti eder. Üstelik bunlar tüm çiftler üzerindeki en kötü durum garantileridir; tipik tek bir çiftin $|\cos|$ değeri çok daha küçüktür ve standart sapması $1/\sqrt d$ olan bir Gauss değişkeninin ortalama mutlak değeri olan $\sqrt{2/(\pi d)}\approx0.028$ civarındadır.

<!--en:bd75c022-->
Elbette öğrenilmiş sinir ağı gömmeleri bağımsız rastgele vektörler değildir ve bu hesabı yararlı kılan da tam olarak budur. $d=784$ boyutunda $0.3$ düzeyindeki bir kosinüs benzerliği, bağımsız rastgele yönlerin ürettiği değerin sekiz standart sapmadan ($1/\sqrt{784}=0.036$) daha üzerinde yer alır. Böylece rastgele yönler, eğitilmiş gömmelerdeki gerçek geometrik yapının kendisine kıyasla ölçüldüğü sıfır model işlevini görür.

<!--en:09fdcf78-->
### Sayılarla İnce Kabuk

<!--en:d9c8a1a5-->
Kuramsal sınırlarımız gevşek sabitler içerdiğinden gerçek sayıları doğrudan ölçelim. Teğet doğrusu argümanımız $\|\mathbf x\|$ standart sapmasının her $d$ boyutunda $1/\sqrt2\approx0.71$ yakınında kaldığını öngörürken, Gauss yaklaşıklığı ortalama $|\cos|$ değerinin $\sqrt{2/(\pi d)}$ olacağını öngörür. Aşağıda her iki öngörüyü sınamak için $d=2,20,200,2000$ boyutlarında 10 000 çift standart Gauss vektörü çekiyoruz; bir satırın uyuşmayacağına dikkat edin.

<!--en:5b86333e-->
Öngörüldüğü gibi normun standart sapması $d=2$ boyutunda $0.65$ yakınında durur ve normun kendisi kabaca 1.3 düzeyinden 45 düzeyine tırmanırken bile sonraki boyutlarda tam $0.7$ civarına yerleşir. Asimptotik formülle uyuşmayan tek satır, ortalama $|\cos|$ değerinin yaklaşık $0.64$ çıktığı $d=2$ satırıdır: düzlemde iki izotropik vektör arasındaki açı tekdüzedir ve $\mathbb{E}|\cos\theta|=2/\pi$ verir; oysa $\sqrt{2/(\pi d)}$ yüksek boyutlu bir yaklaşıklıktır. $d=20$ boyutundan itibaren ölçülen değerler (yaklaşık $0.18$, $0.057$ ve $0.018$) formülle yüzde birkaç hata payı içinde uyuşur.

<!--en:688000f7-->
İki devam sorusu bu geometriyi daha da canlı kılar. Birincisi, olasılık kütlesinin ne kadarı tipik normun %10 komşuluğunda, yani $(1\pm0.1)\sqrt d$ kabuğunun içinde yatar? İkincisi, Öklid uzaklıkları yakın noktaları uzak olanlardan hâlâ ayırabilir mi? Ayrımı ölçmek için bir sorgu noktasının 200 rastgele noktaya olan uzaklıkları üzerinden $(d_{\max}-d_{\min})/d_{\min}$ *karşıtlığını* hesaplıyor ve 100 sorgu üzerindeki medyan karşıtlığı raporluyoruz.

<!--en:951b702a-->
$d=2$ boyutunda %10 kabuğu kütlenin yalnızca yaklaşık %15 kadarını yakalarken; $d=20$ boyutunda kabaca %47 kadarını ve $d=200$ boyutunda kabaca %95 kadarını yakalar. Bu %95 değeri teğet doğrusu tahminimizle bire bir örtüşür: $d=200$ boyutunda $\|\mathbf x\|/\sqrt d$ oranının standart sapması $1/\sqrt{2d}=0.05$ olduğundan $\pm0.1$ aralığı ortalamanın her iki yanında iki standart sapmalık bir bölgeyi kapsar. $d=2000$ boyutuna gelindiğinde 10 000 çekilişin tamamı kabuğun içine düşer. Bu arada medyan uzaklık karşıtlığı $d=2$ boyutundaki yaklaşık 30 düzeyinden (çalıştırmadan çalıştırmaya kabaca 25 ile 40 arasında dalgalanır) sırasıyla yaklaşık 1.2, 0.27 ve son olarak 0.08 düzeyine çöker. $d=2000$ boyutunda tipik bir sorgu için 200 rastgele noktanın en uzağı, en yakınına kıyasla %10 oranından daha az uzaktadır.

<!--en:01e0df53-->
### Derin Öğrenme İçin Sonuçları

<!--en:a56aa009-->
Derin öğrenmedeki üç standart uygulama doğrudan bu yüksek boyutlu geometriye dayanır.

<!--en:abe06a5f-->
**İlkleme.** LeCun ilklemesi :cite:`LeCun.Bottou.Orr.ea.1998` bir $d\times d$ ağırlık matrisinin elemanlarını bağımsız olarak $1/d$ varyansıyla örneklerken, He ilklemesi :cite:`He.Zhang.Ren.ea.2015` ReLU ağları için $2/d$ varyansını kullanır (:numref:`sec_numerical_stability`). Bu ölçeklerin klasik türetimi ağırlıkların tüm rastgele çekilişleri üzerinden beklenti alarak çalışır: LeCun ölçeğinde her bir $\langle\mathbf w,\mathbf x\rangle$ ön aktivasyonu $\|\mathbf x\|^2/d$ varyansına sahiptir ve birim varyanslı koordinatlara sahip girdiler için norm yoğunlaşması bu oranı $1$ yakınına sabitler. Ancak uygulamada sonsuz sayıda ağın ortalamasını değil, *tek* bir ağı ilkleyip eğitiriz. Yoğunlaşma bize bu beklentinin elimizdeki tek çekilişi ne zaman gerçekten betimlediğini söyler.

<!--en:02bebd24-->
$d$ genişliğinde He ile ilklenmiş tek bir ReLU katmanı için karesel aktivasyon normlarının $\rho=\|\mathbf h_k\|^2/\|\mathbf h_{k-1}\|^2$ oranı $1$ ortalamasına ve $5/d$ varyansına sahiptir (Alıştırma :exref:`ex_mdl-concentration-generalization-depth-norms`); dolayısıyla tek bir katman karesel normu kabaca $\sqrt{5/d}$ kadar, yani $d=512$ için yaklaşık %10 sarsar. $K$ katman boyunca bu çarpımsal dalgalanmalar logaritmik ölçekte toplanarak $\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$ ifadesine kabaca $5K/d$ varyansı kazandırır. Bu nedenle beklenen varyans sezgiseli tipik bir ağı yalnızca $K\ll d$ iken betimler. $K=50$ ve $d=512$ değerlerinde log-varyans yaklaşık $0.5$ düzeyine ulaşır; bu da tipik bir ilklenmiş ağın karesel normunun şimdiden her iki yönde iki kat sapmış olduğu anlamına gelir.

<!--en:a0a3b17d-->
**Uzaklıklar ve en yakın komşular.** İki bağımsız standart Gauss çekilişi için fark $\mathbf x-\mathbf y\sim\mathcal N(\mathbf 0,2\mathbf I)$ dağılımına uyar; bu nedenle norm yoğunlaşması doğrudan $(\mathbf x-\mathbf y)/\sqrt2$ vektörüne uygulanır: her ikili uzaklık $2e^{-d\varepsilon^2/8}$ olasılık dışında $(1\pm\varepsilon)\sqrt{2d}$ aralığına düşer. Yönler için kullandığımız aynı birleşim sınırını uygulamak, $n$ ile yalnızca logaritmik büyüyen bir eşik olan $d\geq(8/\varepsilon^2)\log(n^2/\delta)$ sağlandığı anda $n$ nokta arasındaki *tüm* ikili uzaklıkları aynı anda bu dar bandın içine yerleştirir. Tüm uzaklıklar neredeyse birbirine eşit olduğunda, tıpkı karşıtlık deneyimizin gösterdiği gibi en yakın ve en uzak komşular yalnızca küçük bir göreli pay kadar ayrılır. Öğrenilmiş gerçek gömmelerin anlamlı uzaklık karşıtlığını korumasının tek nedeni gerçek verilerin çok daha düşük boyutlu bir yapının yakınında yatmasıdır. Madalyonun diğer yüzünde ise aynı hesap güçlü bir araç sunar: $k$ boyuta yapılan rastgele bir izdüşüm, çevreleyen boyuttan bağımsız olarak $k$ sayısı $\log n$ mertebesine ulaştığı anda $n$ nokta arasındaki tüm ikili uzaklıkları korur (Alıştırma :exref:`ex_mdl-concentration-generalization-johnson-lindenstrauss`).

<!--en:95b9cd1a-->
**Gizil kodlar.** $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$ gizil kodları üzerinde eğitilmiş üretici bir kod çözücü neredeyse yalnızca normu $\sqrt d$ değerine yakın girdiler görür. Hem önsel ortalama (normu $0$) hem de iki bağımsız kodu birleştiren düz kirişin orta noktası (normu $\sqrt{d/2}$ değerine yakın), kod çözücünün hiç eğitilmediği boş iç bölgenin derinliklerinde kalır. Bu nedenle uygulayıcılar, :numref:`fig_mdl-conc-slerp-vs-lerp` içinde gösterildiği gibi gizil kodlar arasında düz bir doğru yerine küresel bir yay boyunca aradeğerleme yapar (Alıştırma :exref:`ex_mdl-concentration-generalization-latent-interpolation`).

<!--en:1812a590-->
![$\mathbf{z}_1,\mathbf{z}_2\sim\mathcal{N}(\mathbf{0},\mathbf{I}_d)$ gizil kodları arasında aradeğerleme yapmanın iki yolu. (a) Her iki kod da $\sqrt d$ yarıçaplı ince kabukta (taralı bölge) yer alır ve neredeyse birbirine diktir. Düz kiriş (lerp) iç bölgeden kestirme geçer ve orta noktasının normu yaklaşık $\sqrt{d/2}$ olur; küresel yay (slerp) ise kabuğun içinde kalır. (b) $d=512$ boyutunda rastgele bir çift için her iki yol boyunca $\sqrt d$ değerine bölünmüş norm.](../img/mdl-prob-conc-slerp-vs-lerp.svg)

<!--en:e1c7a56c-->
Kritik bir sınırlama varlığını korur. Bu bölümdeki her sınır veri çekilmeden *önce* sabitlenmiş tek bir büyüklüğü korur. Oysa bir öğrenme algoritması veriyi inceler ve pek çok aday arasından en iyi modeli veri çekildikten *sonra* seçer; çok sayıda adil para arasından en iyisi ise her zaman yanlı görünecektir. :numref:`sec_mdl-generalization-bounds` içinde bu seçimi hesaba katmak üzere yoğunlaşma eşitsizliklerinin nasıl genişletileceğini gösteriyoruz.

<!--en:30ac03ff-->
## Özet

<!--en:3b512fe2-->
Sonlu bir $n$ örneklem büyüklüğünde $n$ bağımsız terimin ortalaması kendi beklentisinden ne kadar uzaklaşabilir? Chebyshev eşitsizliği yalnızca $1/n$ hızıyla azalan bir kuyruk olasılığı verir ki neredeyse hiç yanılmayan bir garantiye ihtiyaç duyduğumuzda bu hız fazlasıyla yavaştır. Chernoff yöntemi Markov eşitsizliğini $e^{\lambda X}$ değişkenine uygulayarak bağımsız bir toplamın moment üreten fonksiyonunu çarpıma dönüştürür ve ardından $\lambda$ üzerinden optimize eder. Hoeffding lemmasıyla birleştirildiğinde bu yaklaşım $[0,1]$ aralığındaki kayıplar için $2e^{-2nt^2}$ üstel kuyruğunu ve yarı genişliği $\sqrt{\log(2/\delta)/(2n)}$ olan bir sonlu örneklem güven aralığını verir; varyans değer aralığına kıyasla küçük olduğunda Bernstein eşitsizliği bu aralığı önemli ölçüde daraltır. Rastgele bir vektörün $d$ koordinatına uygulandığında aynı fikirler, standart bir Gauss dağılımının $\sqrt d$ yarıçaplı ve yaklaşık $1/\sqrt2$ kalınlıklı ince bir kabuk üzerinde yoğunlaştığını ve üstel sayıda rastgele yönün ikili olarak neredeyse birbirine dik olduğunu gösterir. Bu sonuçlar bir arada test kümelerini nasıl boyutlandıracağımızı, ilkleme sezgisel yaklaşımlarının eğitilen tek bir ağ için ne zaman geçerli kaldığını ve yüksek boyutlu gömmelerde kosinüs benzerlikleri ile uzaklıkları nasıl değerlendireceğimizi söyler.

<!--en:2294243a-->
## Alıştırmalar

<!--en:227e3d82-->
1. **Alt-Gauss rastgele işaretler.** Bir $\xi$ rastgele işareti $-1$ ve $+1$ değerlerinin her birini $\tfrac12$ olasılıkla alır; dolayısıyla $\mathbb{E}[e^{\lambda\xi}]=\cosh\lambda\leq e^{\lambda^2/2}$ sağlanır.
    1. Chernoff yöntemi :eqref:`eq_mdl-chernoff` ile $n$ bağımsız rastgele işaretin $\bar\xi$ ortalamasının $P(|\bar\xi|\geq t)\leq 2e^{-nt^2/2}$ sağladığı sonucunu çıkarın.
    1. $[a,b]=[-1,1]$ ile Hoeffding lemması :eqref:`eq_mdl-hoeffding-lemma` da $\xi$ için bir varyans vekili verir. Bunu $\cosh\lambda\leq e^{\lambda^2/2}$ sınırıyla karşılaştırın. $\lambda=0$ çevresinde $\log\cosh\lambda=\lambda^2/2-\lambda^4/12+\cdots$ açılımını yapın ve tüm sınırlı değişkenler için :eqref:`eq_mdl-hoeffding-lemma` içindeki $\tfrac18$ yerine neden $\tfrac18$ değerinden daha küçük hiçbir sabitin konulamayacağını açıklayın.
   :exlabel:`ex_mdl-concentration-generalization-random-signs`

<!--en:125e54b9-->
1. **Gizil aradeğerleme.** Üretici bir model $d=512$ ile $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$ gizil kodlarını çözer. $\mathbf z_1,\mathbf z_2$ iki bağımsız kod ve $\gamma\in[0,1]$ için doğrusal aradeğerlemeleri $\mathbf z(\gamma)=(1-\gamma)\mathbf z_1+\gamma\mathbf z_2$ olsun.
    1. $\mathbf z(\gamma)$ dağılımını ve $\|\mathbf z(\gamma)\|$ normunun yaklaşık değerini bulun. Norm hangi $\gamma$ değerinde en küçüktür?
    1. Orta nokta olan $\mathbf z(\tfrac12)$ vektörünün en az $0.9\sqrt d$ normuna sahip olma, yani tipik kodların içinde yattığı $(1\pm 0.1)\sqrt d$ kabuğuna ulaşma olasılığını sınırlamak için :eqref:`eq_mdl-norm-concentration` bağıntısını kullanın. Ardından 512 serbestlik dereceli bir ki-kare değişkeni için (`scipy.stats.chi2.sf` fonksiyonuyla) $P(\chi^2_{512}\geq 2\cdot0.81\cdot512)$ olan tam olasılığı hesaplayın. Sınır kaç büyüklük mertebesi gevşektir?
    1. Küresel aradeğerleme :cite:`White.2016` kirişi şu yayla değiştirir:

       $$\tilde{\mathbf z}(\gamma)=\frac{\sin((1-\gamma)\theta)}{\sin\theta}\,\mathbf z_1+\frac{\sin(\gamma\theta)}{\sin\theta}\,\mathbf z_2,$$

       burada $\theta$, $\mathbf z_1$ ile $\mathbf z_2$ arasındaki açıdır. $\|\mathbf z_1\|=\|\mathbf z_2\|=r$ olduğunda her $\gamma$ için $\|\tilde{\mathbf z}(\gamma)\|=r$ sağlandığını gösterin. $d=512$ için $\theta$ yaklaşık hangi değeri alır ve neden?
   :exlabel:`ex_mdl-concentration-generalization-latent-interpolation`

<!--en:bc8f83f3-->
1. [code] **Madeni paralar için Chernoff sınırı.** ● $\hat p$, tura olasılığı $p$ olan yanlı bir paranın $n$ bağımsız atışındaki tura oranı ve $a>p$ olsun.
    1. Moment üreten fonksiyonu $(1-p+pe^\lambda)^n$ olan $n\hat p$ toplamına Chernoff yöntemini :eqref:`eq_mdl-chernoff` uygulayın. $\lambda$ üzerinden optimize edin ve $D_{\textrm{KL}}(a\|p)=a\log\frac ap+(1-a)\log\frac{1-a}{1-p}$ olmak üzere $P(\hat p\geq a)\leq e^{-n\,D_{\textrm{KL}}(a\|p)}$ olduğunu gösterin.
    1. $a$ değişkenine göre ikinci türevi inceleyerek $D_{\textrm{KL}}(a\|p)\geq 2(a-p)^2$ eşitsizliğini ve dolayısıyla (a) şıkkındaki sınırın Hoeffding sınırının tek tarafındakinden hiçbir zaman daha zayıf olmadığını gösterin. $p=\tfrac12$ ve $a=0.6$ için her iki üssü de hesaplayın.
    1. $n\in\{10,100,1000,5000\}$ için iki yönlü $2e^{-n\,D_{\textrm{KL}}(0.6\|0.5)}$ sınırını :numref:`subsec_mdl-tail-bounds-numerical` içindeki tabloya yeni bir sütun olarak ekleyin. Tam kuyruğun bu sınıra oranı $n$ büyüdükçe hâlâ azalır. Bu oran $n$ ile nasıl ölçeklenir ve bu ölçeklenme Chernoff yönteminin kaybettiği çarpan hakkında ne söyler?
   :exlabel:`ex_mdl-concentration-generalization-chernoff-coins`

<!--en:4a53418c-->
1. **Ki-kare kuyruğu.** ● :eqref:`eq_mdl-norm-concentration` ispatı, $x\sim\mathcal N(0,1)$ iken $x^2-1$ için türetilmeden verilen :eqref:`eq_mdl-chi2-mgf` sınırına dayanır.
    1. Gauss integralinde tam kareye tamamlayarak $\lambda<\tfrac12$ için $\mathbb{E}[e^{\lambda(x^2-1)}]=e^{-\lambda}/\sqrt{1-2\lambda}$ olduğunu gösterin.
    1. $\log\mathbb{E}[e^{\lambda(x^2-1)}]$ ifadesini $2\lambda$ cinsinden bir kuvvet serisine açın ve :eqref:`eq_mdl-chi2-mgf` bağıntısını ispatlayın. Seri karesel terimden başlar.
    1. :eqref:`eq_mdl-norm-concentration` ispatı yalnızca $\varepsilon\leq 1$ için geçerli olan $\lambda=\varepsilon/4$ seçimini yapar. $\varepsilon>1$ durumu için $\lambda=\tfrac14$ koyun ve $P(\|\mathbf x\|^2\geq(1+\varepsilon)d)$ olasılığını sınırlayın. Sonuç $\varepsilon$ cinsinden $e^{-c\varepsilon^2}$ gibi mi yoksa $e^{-c\varepsilon}$ gibi mi azalır ve :eqref:`eq_mdl-subexponential-tail` içindeki hangi rejime aittir?
   :exlabel:`ex_mdl-concentration-generalization-chi-square-tail`

<!--en:38ab07cc-->
1. [code] **Derinlik boyunca aktivasyon normları.** ● Ağırlıkları $\mathcal N(0,2/d)$ dağılımından bağımsız çekilen (He ilklemesi, :numref:`sec_numerical_stability`), ek girdisiz, $d$ genişliğinde ve $K$ derinliğinde bir $\mathbf h_k=\mathrm{ReLU}(\mathbf W_k\mathbf h_{k-1})$ ReLU ağını ele alın. $\rho_k=\|\mathbf h_k\|^2/\|\mathbf h_{k-1}\|^2$ olsun. Bu tür normların derinlik ve genişlikle nasıl dalgalandığı :citet:`Hanin.Nica.2020` tarafından analiz edilmiştir.
    1. $\mathbf h_{k-1}\ne\mathbf 0$ verildiğinde, $\mathbf h_{k-1}$ yönü ne olursa olsun $\rho_k$ oranının bağımsız $g_j\sim\mathcal N(0,1)$ değişkenleriyle $\frac2d\sum_{j=1}^d\mathrm{ReLU}(g_j)^2$ dağılımına sahip olduğunu gösterin. $\mathbb{E}[g^2]=1$ ve $\mathbb{E}[g^4]=3$ eşitliklerini kullanarak $\mathbb{E}[\rho_k]=1$ ve $\textrm{Var}(\rho_k)=5/d$ olduğu sonucunu çıkarın.
    1. $\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$ ifadesini $K$ bağımsız terimin toplamı olarak yazın (katman başına $\rho_k=0$ olasılığı $2^{-d}$ kadardır; bunu ihmal edin). $\log\rho$ fonksiyonunu $1$ çevresinde ikinci mertebeye kadar açın ve bu toplamın ortalaması ile varyansını $K/d$ cinsinden öngörün.
    1. Her bir $d\in\{32,128\}$ genişliği ve $K\in\{1,10,50\}$ derinliği için her biri taze bir standart Gauss girdisi alan $1{,}000$ ağ benzetimi yapın. $\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$ ortalaması ile varyansını (b) şıkkıyla karşılaştırın ve doğrudan $\|\mathbf h_K\|^2/\|\mathbf h_0\|^2$ oranının ortalaması ile medyanını raporlayın. :numref:`sec_numerical_stability` içindeki varyans hesabı her derinlikte $\mathbb{E}[\|\mathbf h_K\|^2/\|\mathbf h_0\|^2]=1$ verir. Çalıştırmayı $K=50$ ve $d=32$ değerlerinde birkaç kez tekrarlayın. $1{,}000$ ağ üzerindeki örneklem ortalaması neden $1$ çevresinde bu kadar geniş dağılır? Beklenti bu rejimde neden tipik bir ağı betimlemez?
   :exlabel:`ex_mdl-concentration-generalization-depth-norms`

<!--en:2c6ee064-->
1. [code] **Rastgele izdüşümler uzaklıkları korur.** ● $\mathbf A\in\mathbb{R}^{k\times d}$ matrisi bağımsız $\mathcal N(0,1/k)$ elemanlarına sahip olsun.
    1. Sabit bir $\mathbf v\neq\mathbf 0$ için $\|\mathbf A\mathbf v\|^2/\|\mathbf v\|^2$ oranının $\mathbf g\sim\mathcal N(\mathbf 0,\mathbf I_k)$ ile $\|\mathbf g\|^2/k$ dağılımına sahip olduğunu ve dolayısıyla :eqref:`eq_mdl-norm-concentration` uyarınca $P(|\|\mathbf A\mathbf v\|/\|\mathbf v\|-1|\geq\varepsilon)\leq
       2e^{-k\varepsilon^2/8}$ sağlandığını gösterin. İpucu: $\mathbf v$ birinci eksen boyunca uzanacak biçimde döndürün.
    1. $n$ nokta için (a) şıkkını $n(n-1)/2$ fark vektörüne uygulayın ve birleşim sınırı kullanın. $d$ boyutuna bağlı olmayan bir sınır olan $k\geq(8/\varepsilon^2)\log(n^2/\delta)$ sağlandığı anda tüm ikili uzaklıkların en az $1-\delta$ olasılıkla $1\pm\varepsilon$ çarpanı içinde korunduğunu gösterin. Bu sonuç Johnson-Lindenstrauss lemmasıdır. Sınırı $n=1{,}000$, $\varepsilon=0.3$ ve $\delta=0.05$ için hesaplayın.
    1. Sonucu $d=2{,}000$ boyutunda $1{,}000$ standart Gauss noktası üzerinde doğrulayın. $k\in\{50,200,800\}$ boyutlarına izdüşüm yapın ve tüm çiftler üzerindeki en büyük bozulma olan $|\|\mathbf A(\mathbf x_i-\mathbf x_j)\|/\|\mathbf x_i-\mathbf x_j\|-1|$ değerini $1/\sqrt{2k}$ tipik dalgalanmasıyla birlikte raporlayın. İkili uzaklıkları $1{,}000\times1{,}000\times2{,}000$ boyutlu bir diziyi yayarak değil, Gram matrisi üzerinden $\|\mathbf x_i-\mathbf x_j\|^2=\|\mathbf x_i\|^2+\|\mathbf x_j\|^2-2\,
       \mathbf x_i^\top\mathbf x_j$ bağıntısıyla hesaplayın. İki sayı arasındaki oranı çift sayısından yola çıkarak açıklayın. Daha $k=200$ değerinde bile en büyük bozulma $\varepsilon=0.3$ altındayken (b) şıkkı çok daha büyük bir $k$ istemişti. Sınırın hangi kısmı gevşektir: 8 sabiti mi yoksa $\log n$ çarpanı mı?
   :exlabel:`ex_mdl-concentration-generalization-johnson-lindenstrauss`

<!--en:75b62b2d-->
1. **Bernstein eşitsizliği.** ● $X$, $|X|\leq M$ ve $\textrm{Var}(X)=\sigma^2$ sağlayan merkezlenmiş bir rastgele değişken olsun.
    1. $k\geq2$ için $\mathbb{E}[X^k]\leq\sigma^2M^{k-2}$ olduğunu ve buradan $\lambda>0$ için $\mathbb{E}[e^{\lambda X}]\leq1+\sigma^2(e^{\lambda M}-1-\lambda M)/M^2$ sağlandığını gösterin.
    1. $k!\geq2\cdot3^{k-2}$ eşitsizliğini kullanarak $u^k/k!$ terimini $(u^2/2)(u/3)^{k-2}$ ile karşılaştırıp $0\leq u<3$ için $e^u-1-u\leq u^2/(2(1-u/3))$ olduğunu gösterin. $1+y\leq e^y$ eşitsizliğiyle birleştirerek $0<\lambda<3/M$ için $\mathbb{E}[e^{\lambda X}]\leq\exp(\lambda^2\sigma^2/(2(1-\lambda M/3)))$ sonucunu çıkarın.
    1. Chernoff yöntemini $c=\sigma^2+Mt/3$ olmak üzere $\lambda=t/c$ seçimiyle bu türden $n$ değişkenin ortalamasına uygulayın. $\lambda<3/M$ ve $1-\lambda M/3=\sigma^2/c$ olduğunu kontrol edin ve üssün tam olarak $-nt^2/(2c)$ çıktığı sonucuna vararak :eqref:`eq_mdl-bernstein` bağıntısını ispatlayın.
    1. (b) şıkkının $X$ değişkenini $\nu^2=2\sigma^2$ ve $\alpha=2M/3$ parametreleriyle :eqref:`eq_mdl-subexponential` anlamında alt-üstel yaptığını gösterin.
    1. $n=10{,}000$ ve $\delta=0.05$ ile bir 0/1 sonucunun en kötü durum varyansı olan $\sigma^2=\tfrac14$ değerinde Bernstein sınırının Hoeffding sınırından daha zayıf olduğunu gösterin. Hangi varyansın altında Bernstein üstün gelir ve bu durum hangi hata oranlarına karşılık gelir?
   :exlabel:`ex_mdl-concentration-generalization-bernstein`

<!--en:f64ec8df-->
[Tartışmalar](https://d2l.discourse.group/t/36834)

<!--en:7d99d695-->
Yoğunlaşma Eşitsizlikleri ve Yüksek Boyutlu Ölçü<br>**Chernoff yöntemi · Hoeffding ve Bernstein sınırları · alt-Gauss ve alt-üstel kuyruklar · ince Gauss kabuğu · neredeyse diklik**

<!--en:06612cd9-->
::: {.slide title="10 000 Görüntüde 830 Hata: Ortalamaya Ne Kadar Güvenebiliriz?"}

<!--en:25d9aa8a-->
[Motivasyon ve Temel Problem]{.kicker}

<!--en:dab830e9-->
- **Asimptotik CLT ($95\%$ güvende $\pm 0.54\%$):** Dardır, ancak yalnızca $n \to \infty$ iken tamdır ve yerine konulan $\hat{\sigma}$ tahminine dayanır.

<!--en:c93660e1-->
- **Chebyshev'in polinom kuyruğu ($\sigma^2 / nt^2 \le \delta$):** $\delta = 0.05$ için $\pm 2.24\%$ verir ve $\delta = 10^{-6}$ düzeyinde işe yaramaz bir **$\pm 500\%$** değerine patlar.

<!--en:ee74bb73-->
- **Üstel yoğunlaşma (Hoeffding ve Bernstein):** $\delta = 0.05$ için **$\pm 1.36\%$** ve $\delta = 10^{-6}$ için **$\pm 2.69\%$** sınırını belgeler (varyansa duyarlı Bernstein ile **$\pm 0.79\%$** ve **$\pm 1.66\%$** düzeyine daraltılır).

<!--en:043e3df1-->
::: {.slide title="Chebyshev'in Polinom Kuyruğu Neden Yetersiz Kalır?"}

<!--en:ef71b7c8-->
[Polinom ve Üstel Azalım]{.kicker}

<!--en:4d7da2fb-->
Markov eşitsizliğini $(\bar{X} - \mu)^2$ karesel sapmasına uygulamak yalnızca $1/n$ hızıyla azalan $P(\lvert\bar{X} - \mu\rvert \ge t) \le \frac{\sigma^2}{nt^2}$ Chebyshev eşitsizliğini verir. $n$ adil para atışı için Chebyshev'in $25/n$ sınırını $P(\lvert\hat{p} - 0.5\rvert \ge 0.1)$ tam binom kuyruğuyla karşılaştırmak aradaki uçurumu gözler önüne serer:

<!--en:c56bfa83-->
- **$n = 1{,}000$ değerinde sekiz büyüklük mertebesi gevşeklik:** Tam kuyruk $2.7 \times 10^{-10}$ iken Chebyshev $2.5 \times 10^{-2}$ değerine izin verir; $n = 5{,}000$ olduğunda fark $42$ büyüklük mertebesine ulaşır.

<!--en:0c067d13-->
- **İki moment neden yetmez:** Chebyshev ayrık üç noktalı dağılımlar için sıkıdır; $1/n$ hızını aşmak *tüm* yüksek dereceli momentlerin moment üreten fonksiyon aracılığıyla aynı anda kullanılmasını gerektirir.

<!--en:d4f3ac01-->
::: {.slide title="Chernoff Yöntemi: Üstel Üstleyenler"}

<!--en:4493de6f-->
[Tüm Momentleri Aynı Anda Kullanma]{.kicker}

<!--en:dc12ae90-->
- **Basamak göstergesini üstten sınırlama:** Negatif olmayan her $g(x) \ge \mathbf{1}\{x \ge t\}$ fonksiyonu $P(X \ge t) \le \mathbb{E}[g(X)]$ sağlar. Markov $x/t$, Chebyshev $(x/t)^2$ ve Chernoff $\lambda > 0$ için $e^{\lambda(x-t)}$ kullanır:
  $$P(X \ge t) = P\bigl(e^{\lambda X} \ge e^{\lambda t}\bigr) \le \inf_{\lambda > 0}\, e^{-\lambda t}\,\mathbb{E}\bigl[e^{\lambda X}\bigr]$$

<!--en:9de8a3fa-->
- **Bağımsız toplamlar çarpımlara ayrışır:** Bağımsız $X_1, \dots, X_n$ ve $S = \sum_{i=1}^n X_i$ için $\mathbb{E}[e^{\lambda S}] = \prod_{i=1}^n \mathbb{E}[e^{\lambda X_i}]$ olur ve üs $n$ terimli bir toplama dönüşür.

<!--en:342228b7-->
::: {.slide title="Çözümlü Türetim: Adil Madeni Paranın Üstel Kuyruğu"}

<!--en:b20cf19b-->
[Merkezlenmiş Para Atışlarında Chernoff]{.kicker}

<!--en:7d72fb04-->
- **1. Tek atış MGF sınırı:** $Z_i \in \{-\frac{1}{2}, +\frac{1}{2}\}$ için $(2k)! \ge 2^k k!$ olduğundan $\mathbb{E}[e^{\lambda Z_i}] = \cosh(\lambda/2) \le e^{\lambda^2/8}$ sağlanır.

<!--en:8ec68eeb-->
- **2. Çarpanlara ayırma ve optimizasyon:** $\sum_{i=1}^n Z_i \ge nt$ üzerinde Chernoff yöntemi $\exp(-\lambda nt + n\lambda^2/8)$ verir; bu ifade $\lambda^* = 4t$ tepe noktasında minimize edilerek $e^{-2nt^2}$ elde edilir.

<!--en:6eb220c6-->
::: {.slide title="Genel Sınırlı Değişkenler İçin Hoeffding Lemması"}

<!--en:fa12bedd-->
[Kümülant Üreten Fonksiyonu Sınırlama]{.kicker}

<!--en:5b9d4717-->
- **$[a, b]$ üzerinde maksimum varyans:** $[a, b]$ üzerindeki her dağılım $\operatorname{Var}(Y) \le (b-a)^2/4$ koşulunu sağlar.

<!--en:0b1ddfec-->
- **Eğik eğrilik sınırı:** $\psi(\lambda) = \log \mathbb{E}[e^{\lambda X}]$ log-MGF'si $\psi(0) = \psi'(0) = 0$ ve $\psi''(\lambda) = \operatorname{Var}_{q_\lambda}(X) \le (b-a)^2/4$ ikinci türevine sahiptir; dolayısıyla Taylor teoremi $\psi(\lambda) \le \lambda^2(b-a)^2/8$ verir.

<!--en:e9f994a0-->
::: {.slide title="Sınırlı Bağımsız Toplamlar İçin Hoeffding Eşitsizliği"}

<!--en:d72cf239-->
[Sonlu Örneklem Kuyruk Garantisi]{.kicker}

<!--en:1fa03902-->
Chernoff yöntemini Hoeffding lemmasıyla birlikte $X_1, \dots, X_n \in [a, b]$ bağımsız rastgele değişkenlerine uygulamak ve $-\lambda nt + \frac{n\lambda^2(b-a)^2}{8}$ ifadesini $\lambda^* = \frac{4t}{(b-a)^2}$ noktasında minimize etmek **Hoeffding eşitsizliğini** kurar:

<!--en:dc57133f-->
- **Sınırlılık ve bağımsızlık ötesinde sıfır dağılım varsayımı:** Gerçek varyansı bilmeden veya merkezi limit teoremine başvurmadan her sonlu $n$ örneklem büyüklüğünde geçerlidir.

<!--en:b67b4fff-->
- **Eşit olmayan aralık uzantısı:** Bağımsız merkezlenmiş değişkenler $Y_i \in [a_i, b_i]$ sağladığında bireysel MGF sınırları çarpılarak $n(b-a)^2$ yerine $\sum_{i=1}^n (b_i - a_i)^2$ koyar:
  $$P\Biggl(\Biggl\lvert\sum_{i=1}^n Y_i\Biggr\rvert \ge s\Biggr) \le 2\exp\!\left(-\frac{2s^2}{\sum_{i=1}^n (b_i - a_i)^2}\right)$$

<!--en:6a149c06-->
::: {.slide title="Hoeffding Güven Aralığı ile Test Kümesi Boyutlandırma"}

<!--en:a4984420-->
[Değerlendirmenin Örneklem Karmaşıklığı]{.kicker}

<!--en:d3343867-->
$2\exp\bigl(-\frac{2nt^2}{(b-a)^2}\bigr) = \delta$ başarısızlık olasılığını eşitleyip $t$ yarı genişliği veya $n$ örneklem büyüklüğü için çözmek en az $1 - \delta$ olasılıkla katı bir sonlu örneklem garantisi sağlar:

<!--en:e3f67938-->
- **Kıyaslama test kümesi boyutlandırması ($[a,b] = [0,1]$):** Bir hata oranını $95\%$ güvende ($\delta = 0.05$) $t = \pm 0.01$ ($1\%$) içinde belgelemek $n = \frac{\log 40}{2 \cdot 10^{-4}} = 18{,}445$ test örneği gerektirir (asimptotik Gauss değeri olan $9{,}604$ örneğin kabaca iki katı).

<!--en:8f711513-->
- **Aşırı yüksek güvenin logaritmik maliyeti:** Güvenilirliği $\delta = 0.05$ düzeyinden $\delta = 10^{-6}$ düzeyine çıkarmak $\log(2/\delta)$ çarpanını $4\times$ oranından daha az artırır ($n = 72{,}544$ örnek); oysa Chebyshev'in $1/\delta$ ölçeklemesi $2.5 \times 10^9$ örnek isterdi.

<!--en:75c18040-->
::: {.slide title="Kodda Kuyruk Yarışı: Tam Binom ve Hoeffding"}

<!--en:63718f6d-->
[Ampirik Doğrulama]{.kicker}

<!--en:c461ed69-->
- **Paralel üstel azalım:** Logaritmik eksende Hoeffding'in $2e^{-2nt^2}$ sınırı ile tam binom kuyruğu birbirine neredeyse paralel düz doğrular çizer.

<!--en:2fc78b09-->
- **Atış başına azalım hızı:** Hoeffding atış başına $2t^2 = 0.0200$ nat düşerek atış başına $D_{\mathrm{KL}}(0.6 \,\|\, 0.5) = 0.0201$ nat olan tam Cramér-Chernoff KL hızıyla $1\%$ hata payı içinde eşleşir.

<!--en:7a92d8e3-->
- **Küçük $n$ rejimi ($n \le 13$):** $13$ atışta $9$ tura ($t = 2.5/13$) için Hoeffding $0.77$ verir ve tam kuyruk $0.27$ olur; hiçbir eşitsizlik $13$ atıştan kanıt üretemez.

<!--en:dae5ad76-->
::: {.slide title="Alt-Gauss Rastgele Değişkenler ve Varyans Vekilleri"}

<!--en:0478e0c1-->
[Sınırlı Desteğin Ötesine Genelleştirme]{.kicker}

<!--en:ca128365-->
Hoeffding ispatı yalnızca merkezlenmiş MGF'nin bir Gauss MGF'si ile sınırlanmasını gerektirmişti. Bir $X$ rastgele değişkeni aşağıdaki koşulu sağlıyorsa $\sigma^2$ *varyans vekilli* **alt-Gauss** olarak adlandırılır:

<!--en:c631f2bb-->
- **Temel alt-Gauss aileleri:** (1) $\mathcal{N}(\mu, \sigma^2)$ eşitlikle $\sigma^2$ vekiline sahiptir; (2) sınırlı her $X \in [a,b]$ değişkeni Hoeffding lemması uyarınca $\sigma^2 = (b-a)^2/4$ vekiline sahiptir; (3) bir Rademacher işareti $\xi \in \{-1, +1\}$ ise $\sigma^2 = 1$ vekiline sahiptir.

<!--en:26d0b8e1-->
- **Ortalama alma altında korunum:** $X_1, \dots, X_n$ bağımsız ve $\sigma^2$-alt-Gauss ise $\bar{X}$ ortalaması $(\sigma^2/n)$-alt-Gauss olur ve $P(\lvert\bar{X} - \mathbb{E}[\bar{X}]\rvert \ge t) \le 2e^{-nt^2/(2\sigma^2)}$ sağlar.

<!--en:af786b82-->
- **$\sigma^2$ neden bir vekildir:** İki tarafı $O(\lambda^2)$ mertebesine açmak $\operatorname{Var}(X) \le \sigma^2$ olduğunu gösterir; $2\%$ hatalı bir $0/1$ kaybı için $\operatorname{Var}(X) = 0.0196$ değeri Hoeffding'in en kötü durum vekili olan $1/4$ sayısından $12.7\times$ daha küçüktür.

<!--en:0aab8484-->
::: {.slide title="Karesel Gauss Değişkenleri Neden Yalnızca Alt-Üsteldir?"}

<!--en:0142611c-->
[İki Rejimli MGF Sınırları]{.kicker}

<!--en:19a017c3-->
- **$\lambda = 1/2$ noktasında MGF kutbu:** $x_i \sim \mathcal{N}(0, 1)$ için $\mathbb{E}[e^{\lambda(x_i^2 - 1)}] = e^{-\lambda}/\sqrt{1 - 2\lambda}$ ifadesi $\lambda \ge 1/2$ bölgesinde patlar; dolayısıyla yalnızca $|\lambda| \le 1/\alpha$ içinde $e^{\lambda^2\nu^2/2}$ ile sınırlanabilir.

<!--en:37ac7479-->
- **İki kuyruk rejimi:** Küçük $t \le \nu^2/\alpha$ için kısıtsız Gauss kuyruğu $e^{-nt^2/(2\nu^2)}$; büyük $t > \nu^2/\alpha$ için sınıra sabitlenmiş üstel kuyruk $e^{-nt/(2\alpha)}$.

<!--en:297be539-->
::: {.slide title="Bernstein Eşitsizliği: Küçük Varyanstan Yararlanma"}

<!--en:3e831985-->
[Varyansa Duyarlı Yoğunlaşma]{.kicker}

<!--en:b1253bc2-->
Sınırlı $\lvert X_i - \mathbb{E}[X_i]\rvert \le M$ değişkenleri aynı zamanda küçük $\operatorname{Var}(X_i) \le \sigma^2 \ll M^2$ varyansına sahip olduğunda, **Bernstein eşitsizliği** her iki momenti de izleyerek alt-Gauss ve alt-üstel rejimler arasında köprü kurar:

<!--en:f1a42811-->
- **CLT ile aradaki farkı kapatma:** $n = 10{,}000$ görüntüde $2\%$ hata oranında sabit nokta denklemini en kötü durum gerçek varyansı $(\hat{p}+t)(1-\hat{p}-t)$ ile çözmek katı biçimde garanti edilmiş **$\pm 0.43\%$** yarı genişliğini verir; bu değer Hoeffding'in $\pm 1.36\%$ sınırından $3\times$ oranından daha sıkıdır.

<!--en:41b499c0-->
::: {.slide title="Yüksek Boyutlu Paradoks: Bir Gauss Dağılımının Boş Modu"}

<!--en:8f65deb7-->
[R^d Uzayında Ölçü Yoğunlaşması]{.kicker}

<!--en:1ecc0192-->
- **$\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{784})$ nerede yaşar?** $(2\pi)^{-d/2}e^{-\|\mathbf{x}\|^2/2}$ yoğunluğu en yüksek değerini $\mathbf{0}$ orijininde alsa da orijine $14$ uzaklık içine düşme olasılığı $\approx 10^{-110}$ kadardır.

<!--en:28b6c3fe-->
- **Yoğunluk ve küresel hacim:** $r = \|\mathbf{x}\|$ yarıçaplı küresel kabuklar üzerinden integral almak, azalan $e^{-r^2/2}$ yoğunluğunu hızla büyüyen $\propto r^{d-1}$ yüzey alanıyla çarpar:
  $$p(r) \propto r^{d-1}e^{-r^2/2}$$

<!--en:6e4a417a-->
- **İnce kabuk:** Radyal yoğunluk $r_{\mathrm{mode}} = \sqrt{d - 1} \approx \sqrt{d}$ noktasında zirve yapar. $d = 784$ boyutunda olasılık kütlesinin neredeyse tamamı $\sqrt{784} = 28.0 \pm 0.7$ yarıçapındaki ince bir kabukta oturur.

<!--en:a6f048e8-->
::: {.slide title="Teorem: Öklid Normunun Yoğunlaşması"}

<!--en:6fd8061f-->
[İnce Kabuk Sınırı]{.kicker}

<!--en:36ddef04-->
$\frac{1}{d}\|\mathbf{x}\|^2 = \frac{1}{d}\sum_{i=1}^d x_i^2$ ifadesini $d$ bağımsız karesel Gauss değişkeninin bir örneklem ortalaması olarak görmek yüksek boyutlu geometriyi bir yoğunlaşma eşitsizliğine dönüştürür:

<!--en:5f353713-->
1. **Alt-üstel koordinatlar:** Kuvvet serisi açılımı $\lvert\lambda\rvert \le \frac{1}{4}$ için $\mathbb{E}[e^{\lambda(x_i^2 - 1)}] = \frac{e^{-\lambda}}{\sqrt{1-2\lambda}} \le e^{2\lambda^2}$ olduğunu gösterir; yani her bir $x_i^2$ değişkeni $(\nu = 2, \alpha = 4)$-alt-üsteldir.

<!--en:088875f2-->
2. **Karesel normun yoğunlaşması:** Alt-üstel kuyruk sınırımızı $n = d$ ve $t = \varepsilon \le 1$ ile uygulamak $P\bigl(\bigl\lvert\frac{\|\mathbf{x}\|^2}{d} - 1\bigr\rvert \ge \varepsilon\bigr) \le 2\exp\bigl(-\frac{d}{2}\min(\frac{\varepsilon^2}{4}, \frac{\varepsilon}{4})\bigr) = 2e^{-d\varepsilon^2/8}$ verir.

<!--en:fce6c448-->
3. **Karesel normdan norma geçiş:** $z = \|\mathbf{x}\|/\sqrt{d} \ge 0$ yazıldığında $z + 1 \ge 1$ olduğundan $\lvert z - 1\rvert \ge \varepsilon$ sağlanan her durumda $\lvert z^2 - 1\rvert = \lvert z - 1\rvert(z + 1) \ge \varepsilon$ elde edilir.

<!--en:1a7c2330-->
::: {.slide title="Tüm Boyutlarda Sabit Kabuk Kalınlığı"}

<!--en:4c33ac31-->
[sqrt(d) Yarıçapında O(1) Genişlik]{.kicker}

<!--en:adabf65b-->
$\sqrt{d}$ yarıçapı çevresindeki kabuk ne kadar kalındır? $\mathbb{E}[x_i^4] = 3$ olduğundan karesi alınmış her koordinat $\operatorname{Var}(x_i^2) = 3 - 1 = 2$ varyansına sahiptir ve buradan $\operatorname{Var}(\|\mathbf{x}\|^2) = 2d$ elde edilir. Karekökü $d$ çevresinde doğrusallaştırmak kabuk kalınlığının boyuttan bağımsız olduğunu gösterir:

<!--en:2e9293c4-->
::: {.slide title="Yüksek Boyutlu Rastgele Vektörlerin Neredeyse Dikliği"}

<!--en:9c71e6d5-->
[Yüksek Boyutta Açılar]{.kicker}

<!--en:d40c5224-->
- **Eşit olmayan aralıklı Hoeffding:** Birim $\mathbf{u}$ ve rastgele işaretler $\mathbf{x} \in \{\pm 1\}^d$ için $Y_i = u_i x_i \in [-|u_i|, |u_i|]$ terimleri $\sum (2|u_i|)^2 = 4$ sağlar ve $\|\mathbf{x}\| = \sqrt{d}$ iken $\langle\mathbf{x}, \mathbf{u}\rangle = O(1)$ tutar.

<!--en:14e713ce-->
- **Gömme temel çizgisi ($d = 784$):** Rastgele vektörler $\mathrm{sd}(\cos) = 1/\sqrt{784} = 0.036$ ($90^\circ \pm 2.1^\circ$) verir; dolayısıyla $\cos = 0.30$ değeri $>8\sigma$ gücünde bir sinyaldir.

<!--en:3a081a62-->
::: {.slide title="Üstel Sayıda Yarı Dik Vektörü Sığdırma"}

<!--en:080ca3c6-->
[R^d Uzayında Birleşim Sınırı]{.kicker}

<!--en:6122c253-->
- **Tam ve yarı dik kapasite:** Tam diklik ($\cos = 0$) $\mathbb{R}^d$ uzayına en fazla $m = d$ vektör sığdırabilir.

<!--en:0be357c1-->
- **$\mathbb{R}^{784}$ uzayında üstel alan:** $|\cos| < \varepsilon$ esnekliğine izin vermek $\varepsilon = 0.2$ için $m \approx 570$ vektör ve $\varepsilon = 0.3$ için **$m \approx 10^7$ vektör** sığdırır ($\delta = 0.05$).

<!--en:0a1541d6-->
::: {.slide title="İkili Öklid Uzaklık Karşıtlığının Çöküşü"}

<!--en:c7cd27e8-->
[En Yakın Komşular İçin Boyut Laneti]{.kicker}

<!--en:0e182179-->
İki bağımsız Gauss vektörü $\mathbf{x}, \mathbf{y} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ için farkları $\mathbf{x} - \mathbf{y} \sim \mathcal{N}(\mathbf{0}, 2\mathbf{I}_d)$ dağılımını izler; dolayısıyla $\|\mathbf{x} - \mathbf{y}\| / \sqrt{2d}$ oranı $2e^{-d\varepsilon^2/8}$ kuyruğuyla $1$ çevresinde yoğunlaşır:

<!--en:23e97b6c-->
- **Tüm rastgele noktalar eşit uzaklıklı hale gelir:** $\binom{n}{2}$ çift üzerinden birleşim sınırıyla, $d \ge \frac{8}{\varepsilon^2}\log(n^2/\delta)$ sağlandığında $n$ rastgele nokta arasındaki tüm ikili uzaklıklar $(1 \pm \varepsilon)\sqrt{2d}$ içine düşer. $d = 2000$ boyutunda $200$ rastgele komşunun en uzağı en yakınına göre yalnızca $8\%$ daha uzaktadır.

<!--en:a21608bc-->
::: {.slide title="Sonuç 1: Derinlik Boyunca Ağırlık İlklemesi"}

<!--en:d2b593aa-->
[LeCun ve He İlkleme Dalgalanmaları]{.kicker}

<!--en:73ae2fbd-->
- **Tek katman dalgalanması:** He ilklemesi ($W_{ij} \sim \mathcal{N}(0, 2/d)$) altında $d$ genişlikli bir ReLU katmanı $d = 512$ için $\operatorname{sd}(\rho_k) = \sqrt{5/d} \approx 10\%$ oranında dalgalanır.

<!--en:94c20c94-->
- **$K/d$ en-boy oranı:** $K$ derinliği boyunca $\operatorname{Var}\bigl(\log\frac{\|\mathbf{h}_K\|^2}{\|\mathbf{h}_0\|^2}\bigr) \approx \frac{5K}{d}$ olur; norm kaymasını önlemek için $K \ll d$ koşulunu (veya katman normalleştirmesi ya da artık bağlantıları) gerektirir.

<!--en:3c004577-->
::: {.slide title="Johnson-Lindenstrauss ve Küresel Gizil Yaylar"}

<!--en:3a8e1700-->
[Rastgele İzdüşümler ve Üretici Aradeğerleme]{.kicker}

<!--en:dabb05d0-->
- **Johnson-Lindenstrauss izdüşümleri:** Elemanları $\mathcal{N}(0, 1/k)$ dağılımlı rastgele bir $\mathbf{A} \in \mathbb{R}^{k \times d}$ matrisi, ($d$ boyutundan bağımsız olarak) $k \ge \frac{8}{\varepsilon^2}\log\frac{n^2}{\delta}$ sağlandığında $n$ nokta arasındaki tüm ikili uzaklıkları $1 \pm \varepsilon$ çarpanı içinde korur.

<!--en:8d89c60e-->
- **Küresel aradeğerleme (Slerp) ve Lerp:** $\mathbf{z}_1, \mathbf{z}_2 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ kodlarının normu $\approx \sqrt{d}$ ve aralarındaki açı $\theta \approx 90^\circ$ olduğundan doğrusal orta noktaları $\sqrt{d/2} \approx 0.71\sqrt{d}$ normuna düşer (boş iç bölgeye iner); oysa Slerp $\sqrt{d}$ eğitim kabuğu üzerinde kalır.

<!--en:7defc6e1-->
::: {.slide title="Tuzak: Tek Ortalamalı Sınırlar Seçim Sonrasında Çöker"}

<!--en:112320e6-->
[Düzgün Yakınsamaya Köprü]{.kicker}

<!--en:e7b1ad81-->
Bu bölümdeki her yoğunlaşma eşitsizliği (Hoeffding, Bernstein ve alt-üstel norm sınırları) tek bir kritik hipoteze dayanır:

<!--en:364316d4-->
**Sabit değişken hipotezi:** Ortalaması alınan rastgele değişken (bir test kümesi üzerindeki $f$ sınıflandırıcısı veya izdüşümü alınan $\mathbf{v}$ vektörü), rastgele $S$ örneklemi çekilmeden **önce** seçilip sabitlenmelidir.

<!--en:52e80efc-->
- **Eğitim ve model seçimi sırasında ne olur?** Bir öğrenme algoritması $S$ veri kümesini inceler, binlerce veya sonsuz sayıda $f \in \mathcal{F}$ aday fonksiyonunu değerlendirir ve ampirik kazananı $\hat{f} = \operatorname{argmin}_{f \in \mathcal{F}} \hat{R}_S(f)$ olarak seçer.

<!--en:6309428f-->
- **Minimumun seçim yanlılığı:** Her adayın gerçek riski $R(f) = 0.5$ olsa bile $n = 100$ örnek üzerindeki $1{,}000$ ampirik ortalamanın en iyisi sistematik biçimde $0.34$ yakınına iner. Veriye bağımlı bir $\hat{f}$ seçimini belgelemek tüm $\mathcal{F}$ sınıfı üzerinde **düzgün yakınsama** gerektirir (§{sec_mdl-generalization-bounds}).

<!--en:6b26f071-->
::: {.slide title="Yoğunlaşma Kuyruk Sınırlarının Karşılaştırılması"}

<!--en:c231a18c-->
[Markov, Chebyshev, Hoeffding, Bernstein, Alt-Üstel]{.kicker}

<!--en:09ad8349-->
- **Polinom ve üstel:** Markov ($1/\delta$) ve Chebyshev ($1/(\delta t^2)$) yalnızca bir veya iki moment kullanır ve küçük $\delta$ değerlerinde patlar.

<!--en:2eca162f-->
- **MGF destekli üstel kuyruklar:** Alt-üstel, Hoeffding ve Bernstein sınırları $e^{\lambda X}$ aracılığıyla tüm momentleri kullanarak örneklem büyüklüğünü $\log(2/\delta)$ olarak logaritmik ölçeklendirir.

<!--en:ad068ac1-->
- **Varyans duyarlılığı:** Bernstein, Hoeffding'in en kötü durum aralığı $(b-a)^2$ yerine gerçek $\sigma^2$ varyansını koyar.

<!--en:650b2a69-->
::: {.slide title="Kavram Kontrolü: Yoğunlaşma ve Yüksek Boyutlar"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:9fe435dd-->
1. **$99\%$ güven için test kümesi boyutlandırma:** Bir $0/1$ sınıflandırma kaybında Hoeffding eşitsizliğini kullanarak, ampirik doğruluğun $99\%$ güvenle ($\delta = 0.01$) gerçek doğruluğun $\pm 1\%$ ($t = 0.01$) komşuluğunda kalmasını garanti etmek için ayrılmış kaç test örneği gerekir?

<!--en:2ccf0686-->
2. **Gizil kiriş orta noktası ve kabuk:** İki bağımsız gizil vektör $\mathbf{z}_1, \mathbf{z}_2 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{512})$ doğrusal ortalaması alınarak $\mathbf{z}_{\mathrm{mid}} = \frac{1}{2}(\mathbf{z}_1 + \mathbf{z}_2)$ orta noktası oluşturuluyor. $\mathbf{z}_1$, $\mathbf{z}_2$ ve $\mathbf{z}_{\mathrm{mid}}$ vektörlerinin tipik Öklid normları nedir?

<!--en:2c616021-->
3. **Düşük hata oranlarında Bernstein neden Hoeffding'i geçer:** $n = 10{,}000$ görüntü üzerinde $1\%$ hata oranına sahip bir sınıflandırıcı için Hoeffding güven aralığı neden Bernstein aralığından $3\times$ oranından daha geniştir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:9f10097e-->
1. $n \ge \frac{\log(2/\delta)}{2t^2} = \frac{\log(200)}{2 \times 10^{-4}} \approx \frac{5.2983}{0.0002} = 26{,}492$ test örneği.

<!--en:32922eda-->
2. Tipik çekilişler $\|\mathbf{z}_1\| \approx \|\mathbf{z}_2\| \approx \sqrt{512} \approx 22.6 \pm 0.7$ normuna sahipken, $\mathbf{z}_{\mathrm{mid}} \sim \mathcal{N}(\mathbf{0}, \frac{1}{2}\mathbf{I}_{512})$ vektörünün tipik normu $\sqrt{256} = 16.0 \pm 0.5$ olur ve eğitim kabuğunun $9$ kabuk standart sapmasından daha altında kalır.

<!--en:6e025eb4-->
3. Hoeffding her $[0,1]$ değişkenini (yalnızca $p = 0.5$ noktasında ulaşılan) en kötü durum varyans vekili $\sigma^2 = 1/4 = 0.25$ ile sınırlarken, Bernstein bundan $25\times$ daha küçük olan $\sigma^2 = 0.01 \times 0.99 \approx 0.01$ gerçek Bernoulli varyansını kullanır.

<!--en:9a38c6d0-->
::: {.slide title="Özet: Yoğunlaşma ve Yüksek Boyutlu Geometri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:f932efc8-->
| Kavram | Matematiksel biçim | İstatistiksel ve derin öğrenmedeki rolü |

<!--en:dd3c7004-->
| **Chernoff yöntemi** | $P(S \ge nt) \le \inf_{\lambda > 0} e^{-\lambda nt}\prod_{i=1}^n \mathbb{E}[e^{\lambda X_i}]$ | Üstel azalım için bağımsız toplamları MGF çarpımlarına dönüştürür |

<!--en:067ca1ef-->
| **Hoeffding eşitsizliği** | $\lvert\bar{X} - \mu\rvert \le (b-a)\sqrt{\frac{\log(2/\delta)}{2n}}$, olasılık $\ge 1-\delta$ | Dağılımdan bağımsız sonlu örneklem hata çubuğu; $\log(1/\delta)$ birleşim sınırlarına olanak tanır |

<!--en:1858ddd2-->
| **Bernstein eşitsizliği** | $P(\lvert\bar{X} - \mu\rvert \ge t) \le 2\exp\!\left(-\frac{nt^2}{2(\sigma^2 + Mt/3)}\right)$ | Hata varyansı $\sigma^2 \ll (b-a)^2/4$ olduğunda güven aralıklarını sıkılaştırır |

<!--en:c29b407a-->
| **Gauss ince kabuğu** | $P\bigl(\bigl\lvert\frac{\|\mathbf{x}\|}{\sqrt{d}} - 1\bigr\rvert \ge \varepsilon\bigr) \le 2e^{-d\varepsilon^2/8}$; $\operatorname{sd}(\|\mathbf{x}\|) \approx \frac{1}{\sqrt{2}}$ | $\mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ dağılımı $\sqrt{d}$ yarıçaplı ve $O(1)$ kalınlıklı bir kabukta yaşar; Slerp gerektirir |

<!--en:ec227f4e-->
| **Neredeyse diklik** | $P(\lvert\cos(\mathbf{x}, \mathbf{u})\rvert \ge \varepsilon) \le 2e^{-d\varepsilon^2/2}$ | $\mathbb{R}^d$ uzayına üstel sayıda ($e^{d\varepsilon^2/4}$) yarı dik yön sığar |

<!--en:e2b04a0d-->
| **Derinlik ve rastgele izdüşümler** | $\operatorname{Var}\bigl(\log\frac{\|\mathbf{h}_K\|^2}{\|\mathbf{h}_0\|^2}\bigr) \approx \frac{5K}{d}$; JL $k \ge \frac{8}{\varepsilon^2}\log\frac{n^2}{\delta}$ | He ilklemesinin neden $K \ll d$ gerektirdiğini ve $O(\log n)$ izdüşümün uzaklıkları neden koruduğunu açıklar |
