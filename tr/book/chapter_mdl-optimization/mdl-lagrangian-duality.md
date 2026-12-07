<!--en:572c847e-->
# Dualite

<!--en:e7119089-->
İteratif bir çözücü ilerlemeyi durdurup yakınsama bildirdiğinde doğal bir soru geriye kalır: döndürdüğü nokta gerçekten optimal midir? Kısıtsız bir dışbükey fonksiyon için sıfır gradyan bu soruyu anında çözer (:numref:`sec_mdl-convexity`). Ancak kısıtlar varken optimum genellikle sıfırdan farklı bir gradyanla sınır üzerinde oturur (:numref:`sec_mdl-constrained-optimization-duality`); dolayısıyla o basit test ortadan kalkar. Bu nedenle hem sayısal çözücülerin hem de matematiksel ispatların farklı bir araca ihtiyacı vardır: optimal değer üzerinde güvenilir bir alt sınır. Bu bölümde bu tür sınırları kurmanın sistematik bir yolunu geliştiriyor ve KKT koşullarındaki Lagrange çarpanlarının gerçekte neyi ölçtüğünü ortaya çıkarıyoruz.

<!--en:52215460-->
Zorluğu somut biçimde görmek için :numref:`subsec_mdl-kkt-conditions` içindeki kırpma problemine dönelim. Orada $\|\mathbf{x}\| \le 1$ birim diski üzerinde $\mathbf{x}_0 = (3, 4)$ hedefine olan $\tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$ karesel uzaklığını minimize etmiş ve $8$ optimal değeriyle $\mathbf{x}^\star = (0.6, 0.8)$ optimumunu bulmuştuk. ($\mathbf{y}$ sembolünü etiketlere ve ileride dışbükey eşleniğin argümanına ayırmak için burada $\mathbf{y}$ yerine $\mathbf{x}_0$ yazıyoruz.) Şimdi iteratif bir çözücünün $\mathbf{x} = (0.55, 0.835)$ noktasında durduğunu düşünün. $\|\mathbf{x}\|^2 = 0.9997 \le 1$ olduğundan bu nokta olurludur ve $8.01$ amaç değerine ulaşır. $8.01$ değerinin neredeyse optimal olduğunu mu, yoksa diskteki başka bir noktanın $7$ değerine ulaşıp ulaşmadığını mı nasıl anlayabiliriz? Gerçek optimumdaki gradyan $(-2.4, -3.2)$ olup sıfıra hiç yakın değildir ve disk sonsuz sayıda nokta içerdiğinden bunları tek tek denetlemek söz konusu olamaz.

<!--en:777003f0-->
Temel fikir kısıtı amaç fonksiyonunun içine katmaktır. Amaç fonksiyonuna $\tfrac12(\|\mathbf{x}\|^2 - 1)$ kısıt fonksiyonunun negatif olmayan bir $\lambda \ge 0$ katını ekleyin. Her olurlu noktada eklenen bu terim pozitif olmadığından, değiştirilmiş amaç fonksiyonunu $\mathbb{R}^2$ uzayının *tamamı* üzerinde minimize etmek kısıtlı optimumdan daha büyük olmayan bir değer üretmek zorundadır. Böylece her $\lambda \ge 0$ seçimi kısıtsız bir minimizasyon aracılığıyla bir alt sınır üretir ve $\lambda = 4$ seçimi $8$ sınırını vererek çözücünün bulduğu $8.01$ değerinin optimuma $0.01$ mesafede olduğunu anında kanıtlar. Bu tür en sıkı sınırı aramak eşlik eden bir optimizasyon problemini, yani *dual problemi* tanımlar. Dikkat çekici biçimde özgün problem dışbükey olmasa bile dual problem her zaman dışbükeydir. Katı olurlu bir noktaya sahip dışbükey bir problem için dual optimal değer kısıtlı optimumla eşleşir ve optimal çarpanlar her bir kısıt gevşetildiğinde optimal değerin ne kadar hızlı iyileştiğini söyler.

<!--en:5ccb2b35-->
İzleyen kısımlarda önce bu sınırlama fikrini kırpma probleminin optimalliğini kanıtlamak için kullanacak ve her optimizasyon problemi için geçerli iki satırlık bir argüman olan *zayıf dualiteyi* ifade edeceğiz. Ardından ispatı bölümdeki tek incelikli geometrik adımı barındıran dışbükey problemler için *güçlü dualiteyi* kuracak ve optimal çarpanları *gölge fiyatlar* olarak yorumlayarak ağırlık sönümünü doğrudan norm kısıtlarına bağlayacağız. Doğrusal kısıtlı problemlerin duallerini hesaplamak için kullanışlı bir araç olarak *dışbükey eşleniği* tanıttıktan sonra (ilk okumada göz gezdirilerek geçilebilir), üç aydınlatıcı örneği ayrıntılı biçimde çözeceğiz: destek vektör makinesi, su doldurma güç tahsisi ve en iyi dual sınırı kendi optimumunun kesin olarak altında kalan dışbükey olmayan bir problem. Tüm hesaplamalar NumPy için yeterince küçüktür ve çizimleri `d2l` üstlenir.

<!--en:40c031e5-->
## Dual Problem

<!--en:e47938fc-->
İlk hedefimiz olurlu noktaları tek tek denetlemeden kırpma probleminin hiçbir olurlu noktasının $8$ altında bir değere ulaşmadığını kanıtlamaktır. Bu bölümdeki her alt sınır tek bir temel gözleme dayanır: herhangi bir olurlu noktada her eşitsizlik kısıtı fonksiyonu pozitif değildir.

<!--en:67511456-->
### Tek Bir Çarpandan Alt Sınır

<!--en:57d90043-->
Kırpma problemini hatırlayalım: $\mathbf{x}_0 = (3, 4)$ ile $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$ kısıtı altında $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$ fonksiyonunu minimize edin. $g$ içine $\tfrac12$ çarpanını koymak yalnızca gradyanını $\mathbf{x}$ vektörüne eşit kılar. KKT koşullarından çözümü zaten biliyoruz: optimal değeri $p^\star = \tfrac12(5 - 1)^2 = 8$ olan $\mathbf{x}^\star = \mathbf{x}_0 / \|\mathbf{x}_0\| = (0.6, 0.8)$ ve $\nabla f(\mathbf{x}^\star) + \lambda^\star \mathbf{x}^\star = (-2.4, -3.2) + 4\,(0.6, 0.8) = \mathbf{0}$ durağanlık koşulunun belirlediği $\lambda^\star = 4$ optimal çarpanı.

<!--en:0bb19240-->
Şimdi herhangi bir $\lambda \ge 0$ çarpanı ve herhangi bir olurlu $\mathbf{x}$ noktası seçin. $g(\mathbf{x}) \le 0$ ve $\lambda \ge 0$ olduğundan çarpımları olan $\lambda g(\mathbf{x})$ pozitif değildir; bu da $f(\mathbf{x}) + \lambda g(\mathbf{x}) \le f(\mathbf{x})$ anlamına gelir. Sol tarafı tüm $\mathbb{R}^2$ üzerinde minimize etmek onu ancak daha da küçültebilir; dolayısıyla bu kısıtsız minimum en fazla $f(\mathbf{x})$ kadardır. Bu eşitsizlik her olurlu $\mathbf{x}$ için geçerli olduğundan en iyi olurlu $\mathbf{x}$ için de geçerlidir:

<!--en:12379109-->
Sol tarafı açıkça hesaplayalım. Minimize edilen fonksiyon $\mathcal{L}(\mathbf{x}, \lambda) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2 + \tfrac\lambda2(\|\mathbf{x}\|^2 - 1)$ Lagrange fonksiyonudur. Herhangi bir $\lambda \ge 0$ için bu ifade $\mathbf{x}$ cinsinden $(1 + \lambda)\mathbf{I}$ Hesse matrisli dışbükey bir kuadratiktir; dolayısıyla tek minimize edicisi $(\mathbf{x} - \mathbf{x}_0) + \lambda \mathbf{x}$ gradyanının sıfırlandığı yerde, yani $\mathbf{x}(\lambda) = \mathbf{x}_0 / (1 + \lambda)$ noktasında ortaya çıkar. $\lambda$ değerini artırmak $\mathbf{x}_0$ noktasını orijine doğru daha güçlü çeker. $\mathbf{x}(\lambda) - \mathbf{x}_0 = -\lambda\mathbf{x}_0 / (1 + \lambda)$ ve $\|\mathbf{x}_0\|^2 = 25$ bağıntılarını kullanarak $\mathbf{x}(\lambda)$ noktasını Lagrange fonksiyonunda yerine koymak $\tfrac12\|\mathbf{x}(\lambda) - \mathbf{x}_0\|^2 = \tfrac{25}{2}\lambda^2/(1+\lambda)^2$ ve $\tfrac\lambda2\|\mathbf{x}(\lambda)\|^2 = \tfrac{25}{2}\lambda/(1+\lambda)^2$ sonuçlarını verir. Bu iki kesri toplamak bir $(1 + \lambda)$ çarpanını sadeleştirir ve minimum değeri $\lambda$ değişkeninin basit bir fonksiyonu olarak bırakır:

<!--en:8ea99047-->
İki terim zıt yönlere çeker. $\lambda$ büyüdükçe ilk terim $12.5$ değerine doğru yükselirken, $g$ içindeki $-\tfrac12$ sabitinden gelen ikinci terim sınırsız biçimde doğrusal olarak düşer. En sıkı alt sınır bu iki etkinin dengelendiği yerde oturur.

<!--en:bf076653-->
Birkaç sayı yerine koymak bu dengeyi somutlaştırır: $q(0) = 0$, $q(1) = 5.75$, $q(2) = 7.33$, $q(3) = 7.875$, $q(4) = 8$, $q(5) = 7.92$ ve $q(8) = 7.11$. Bu değerlerin her biri $p^\star$ üzerinde geçerli bir alt sınırdır. Türev almak $q'(\lambda) = \tfrac{25}{2(1 + \lambda)^2} - \tfrac12$ ifadesini verir ve bu türev $(1 + \lambda)^2 = 25$, yani $\lambda = 4$ olduğunda sıfırlanır. $q''(\lambda) = -25/(1 + \lambda)^3 < 0$ olduğundan $\lambda = 4$ tek maksimumdur ve $q(4) = 10 - 2 = 8 = p^\star$ değerine ulaşır. En iyi alt sınır gerçek optimuma eşittir ve buna ulaşan çarpan KKT çarpanıdır. Bu sonuç çözücünün bulduğu $8.01$ değerinin optimuma $0.01$ mesafede olduğunu onaylar; optimize edilmemiş $\lambda = 3$ tahmini bile şimdiden $0.135$ mesafede olduğunu kanıtlar.

<!--en:f09aa88d-->
$\lambda = 4$ neden tam optimumu vurur? Lagrange minimize edicisindeki kısıt değerine bakın: $g(\mathbf{x}(\lambda)) = \tfrac12\bigl(25/(1 + \lambda)^2 - 1\bigr)$. $\lambda < 4$ iken çarpan minimize ediciyi birim diskin içine çekemeyecek kadar zayıftır (örneğin $\mathbf{x}(1) = (1.5, 2)$ noktasının normu $2.5$ değerindedir); dolayısıyla $g(\mathbf{x}(\lambda)) > 0$ olur ve sınır olursuz bir noktayı yansıtır. $\lambda > 4$ iken çarpan minimize ediciyi diskin fazla içine çeker (örneğin $\mathbf{x}(8)$ noktasının normu $\tfrac59$ olur); böylece $\lambda g(\mathbf{x}(\lambda)) < 0$ terimi sınırı yeniden aşağı çeker. Tam $\lambda = 4$ noktasında $\mathbf{x}(4) = (0.6, 0.8)$ minimize edicisi sınır çemberinin üzerine iner, $\lambda g(\mathbf{x}(\lambda))$ ceza terimi sıfırlanır ve sınır olurlu bir noktanın amaç değeriyle çakışır.

<!--en:ff322069-->
Bu sınırların nasıl davrandığını görmek için bir $\lambda$ değerleri ızgarası boyunca $q(\lambda)$ eğrisini $p^\star$ ile birlikte çizelim.

<!--en:820973a4-->
Ortaya çıkan eğri içbükeydir ve her yerde $p^\star = 8$ yatay doğrusunun altında kalarak ona yalnızca $\lambda = 4$ noktasında teğet geçer. Şaşırtıcı biçimde buradaki içbükeyliğin diskin geometrisiyle hiçbir ilgisi yoktur: şimdi göstereceğimiz üzere dual fonksiyon *her* optimizasyon problemi için içbükeydir.

<!--en:0f078303-->
### Lagrange Dual Fonksiyonu

<!--en:dc07b7a5-->
Yukarıdaki sınırlama argümanındaki hiçbir şey kırpma problemine özgü değildi. Aynı inşayı :numref:`subsec_mdl-kkt-conditions` içindeki genel kısıtlı probleme uygulayalım:

<!--en:8fc1451c-->
Problemin optimal değeri, tüm olurlu noktalar üzerinde $f$ fonksiyonunun infimumu olarak tanımlanan $p^\star$ olsun (hiçbir olurlu nokta yoksa $p^\star = +\infty$ alınır). Burada $\mathcal{D}$, $f$ ile tüm kısıt fonksiyonlarının tanımlı olduğu tanım kümesidir; bu bölümün sonundaki dualite aralığı örneğinde $[0, 1]$ ile yapacağımız gibi bir kümeyi katı kısıt olarak tutmadığımız sürece doğrudan $\mathbb{R}^n$ uzayıdır. Lagrange fonksiyonu her kısıt için bir çarpan tanımlar:

<!--en:593d2a74-->
Burada eşitsizlikler için $\lambda_i \ge 0$ koşulu aranırken eşitlikler için $\nu_j \in \mathbb{R}$ işaretçe kısıtsızdır. Her $i$ koordinatı için $\lambda_i \ge 0$ anlamına gelmek üzere $\boldsymbol{\lambda} \succeq 0$ yazarız.

<!--en:d1c47070-->
Sabit çarpanlar için Lagrange fonksiyonunu $\mathbf{x}$ üzerinde minimize etmek alt sınır inşamızı $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ değişkenlerinin bir fonksiyonuna dönüştürür. **Lagrange dual fonksiyonu** şöyledir:

<!--en:49672262-->
Sözlü olarak $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$, katı kısıtları kaldırıp yerlerine $\boldsymbol{\lambda}$ ve $\boldsymbol{\nu}$ ağırlıklı doğrusal cezalar koyduğumuzda $f$ fonksiyonunun ne kadar aşağı inebileceğini sorar. Kırpma probleminde bu tanım :eqref:`eq_mdl-opt-ball-dual` ifadesini vermişti. Genel durumda infimuma ulaşılması gerekmez ve değer $-\infty$ bile olabilir. Örneğin $-x \le 0$ kısıtı altında $x$ değişkenini minimize ettiğimizi düşünelim: $(1 - \lambda)x$ Lagrange fonksiyonu $\lambda = 1$ olmadığı sürece alttan sınırsızdır; dolayısıyla $q(1) = 0$ ve diğer tüm $\lambda$ değerleri için $q(\lambda) = -\infty$ olur. $-\infty$ sınırı önemsiz biçimde doğrudur ama işe yaramaz. $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) > -\infty$ koşulunu sağlayan çarpanlar kümesine $q$ fonksiyonunun *etkin tanım kümesi* denir; aşağıda destek vektör makinesi dualini türettiğimizde bu örtük tanım kümesi kısıtlaması açık bir eşitlik kısıtı olarak yüzeye çıkacaktır.

<!--en:1eca180d-->
$q$ fonksiyonunun iki temel özelliği, dışbükeylik ya da türevlenebilirlik bile dahil olmak üzere $f$, $g_i$ veya $h_j$ üzerinde hiçbir varsayım gerektirmeden geçerlidir.

<!--en:f61675fa-->
**Önerme (dual fonksiyon içbükeydir).** *Herhangi bir primal problem için :eqref:`eq_mdl-opt-dual-function` içindeki $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ içbükeydir.*

<!--en:a6b2ddff-->
**İspat.** Herhangi bir $\mathbf{x} \in \mathcal{D}$ noktasını sabitleyin. Çarpanlar $\mathcal{L}$ içine doğrusal girdiğinden $(\boldsymbol{\lambda}, \boldsymbol{\nu}) \mapsto \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$ dönüşümü afindir. Dual fonksiyon $q$, bu afin fonksiyonlar ailesinin noktasal infimumudur. Dolayısıyla grafiğinin üzerinde veya altında kalan noktalar kümesi olan **hipografı**, bu afin fonksiyonların altındaki yarı uzayların kesişimidir. Dışbükey kümelerin herhangi bir kesişimi dışbükey olduğundan $q$ içbükeydir. $\blacksquare$

<!--en:b449d6fc-->
:numref:`fig_mdl-opt-dual-envelope` bu inşayı kırpma problemi için çizer. Her kesikli doğru sabit bir $\mathbf{x}$ noktasının $\lambda$ fonksiyonu olarak Lagrange doğrusudur ve $q$ bunların tümünün altında kalan eğridir. Kırpma probleminin amaç fonksiyonu dışbükeydir, ancak argüman bunu hiç kullanmadı: $f$ ve $g$ hangi şekle sahip olursa olsun doğruların alt zarfı içbükeydir.

<!--en:8dd7c903-->
![Bir alt zarf olarak kırpma probleminin dual fonksiyonu. Sabit her $\mathbf{x}$ noktası bir $\lambda \mapsto \mathcal{L}(\mathbf{x}, \lambda)$ kesikli doğrusu üretir ve $q(\lambda)$ bu doğrulardan herhangi birinin $\lambda$ noktasında aldığı en küçük değerdir. Çizilen doğrular çeşitli $\lambda$ değerleri için $\mathbf{x}(\lambda) = \mathbf{x}_0/(1+\lambda)$ minimize edicilerine aittir ve her biri kendi $\lambda$ değerinde (işaretli noktalar) $q$ eğrisine değer. $\mathbf{x}^\star = \mathbf{x}(4)$ doğrusu $g(\mathbf{x}^\star) = 0$ nedeniyle yataydır ve $d^\star = q(4) = p^\star = 8$ maksimumunda $q$ eğrisine teğet geçer.](../img/mdl-opt-dual-envelope.svg)

<!--en:4cc68c5a-->
**Önerme (zayıf dualite).** *$\mathbf{x}$ olurlu ve $\boldsymbol{\lambda} \succeq 0$ ise $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le f(\mathbf{x})$ sağlanır. Dolayısıyla,*

<!--en:480fe1c0-->
**İspat.** Herhangi bir olurlu $\mathbf{x}$ ve herhangi bir $\boldsymbol{\lambda} \succeq 0$ için ($\lambda_i \ge 0$ ve $g_i(\mathbf{x}) \le 0$ olduğundan) $\lambda_i g_i(\mathbf{x}) \le 0$ ve $\nu_j h_j(\mathbf{x}) = 0$ geçerlidir. Bu nedenle,

<!--en:1bcd02d2-->
Solda $\boldsymbol{\lambda} \succeq 0$ koşuluyla $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ üzerinden supremum ve sağda olurlu $\mathbf{x}$ üzerinden infimum almak :eqref:`eq_mdl-opt-weak-duality` eşitsizliğini verir. $\blacksquare$

<!--en:21660043-->
Zayıf dualite, kırpma problemindeki her $q(\lambda)$ değerini onaylı bir alt sınıra dönüştüren iki satırlık eşitsizliktir. Aynı zamanda :numref:`subsec_mdl-kkt-conditions` içindeki KKT yeterliliğinin arkasındaki tam motordur; orada aynı zinciri KKT çarpanlarında değerlendirmek tamamlayıcı gevşeklik aracılığıyla her iki eşitsizliği de sıkı hale getirir.

<!--en:569722bc-->
$q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ fonksiyonunu $\boldsymbol{\lambda} \succeq 0$ ve $\boldsymbol{\nu}$ üzerinde maksimize etmeye **dual problem** denir. Dışbükey bir küme üzerinde içbükey bir fonksiyonu maksimize ettiği için primal problem ne kadar kötü biçimde dışbükey olmaktan uzak olursa olsun dual problem *her zaman* bir dışbükey optimizasyon problemidir. Optimal değeri olan $d^\star$ bu inşanın sağlayabileceği en sıkı alt sınırdır ve dual olurlu her $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ geçerli bir alt sınır verir. Negatif olmayan $p^\star - d^\star \ge 0$ farkına **dualite aralığı** denir. Kırpma probleminde bu aralık sıfırdı, oysa son çözümlü örneğimiz kesin pozitif bir aralık sergileyecektir. Doğal bir sonraki soru, bu aralığın sıfır olacağını ne zaman önceden garanti edebileceğimizdir.

<!--en:8d7df980-->
## Güçlü Dualite

<!--en:3c57ca05-->
Kırpma probleminde en iyi dual sınır, primal optimumla bire bir eşleşti. Ancak dışbükey olmayan bir problemde dual sınır kesin olarak aşağıda kalabilir ve yanıtın yalnızca bir kısmını onaylayabilir. Neyse ki iki ılımlı bileşen, yani dışbükeylik ve tek bir katı olurlu nokta bu aralığı kapatmaya yeter. Ulaşılabilir kısıt ve amaç değerlerine ilişkin basit bir geometrik bakış her ikisine de neden ihtiyaç duyulduğunu gösterir.

<!--en:9ad8f1db-->
### Slater Koşulu

<!--en:ca1f9704-->
**Önerme (Slater koşulu güçlü dualiteyi gerektirir).** *Problemin dışbükey olduğunu ($f$ ve her $g_i$ dışbükey, her $h_j$ afin) ve Slater koşulunu (:numref:`subsec_mdl-constraint-qualifications`) sağladığını varsayalım: $\mathcal{D}$ tanım kümesinin göreli iç bölgesinde, afin olmayan her $g_i$ eşitsizlik kısıtı için $g_i(\bar{\mathbf{x}}) < 0$ sağlayan olurlu bir $\bar{\mathbf{x}}$ noktası bulunsun. Bu durumda $d^\star = p^\star$ sağlanır ve $p^\star$ sonlu olduğu her durumda dual optimuma ulaşılır.*

<!--en:82193ac2-->
Bu koşul, :numref:`subsec_mdl-kkt-conditions` içinde dışbükey problemler için tanıtılan kısıt yeterlilik koşulunun ta kendisidir: en az bir nokta tüm eğrisel eşitsizlik kısıtlarının kesin iç bölgesinde oturmalıdır. (Çok boyuttaki tam ispat için :citet:`Boyd.Vandenberghe.2004`, Bölüm 5.3.2'ye bakınız.) Kırpma problemi Slater koşulunu zahmetsizce sağlar: hem $f$ hem de $g$ dışbükeydir ve $\mathbf{0}$ orijin noktası $g(\mathbf{0}) = -\tfrac12 < 0$ koşulunu sağlar. Dolayısıyla daha tek bir türev bile hesaplamadan önce $q(4) = p^\star$ eşitliği garanti altındaydı.

<!--en:5b53975c-->
Dışbükeylik ile katı olurluluğun aralığı *neden* kapattığını anlamak için tek bir $g(\mathbf{x}) \le 0$ eşitsizlik kısıtına sahip bir problemi ele alalım. Her $\mathbf{x} \in \mathcal{D}$ noktasını kısıt değeri ile amaç değerinden oluşan $(g(\mathbf{x}), f(\mathbf{x}))$ çiftine eşleyelim ve bu çiftlerin yukarısında ve sağında kalan tüm noktaları toplayalım:

<!--en:13a2b897-->
Bu $(u, t)$ düzleminde olurlu noktalar $u \le 0$ bölgesine karşılık gelir; dolayısıyla $p^\star$ primal optimumu yalnızca $\mathcal{A}$ kümesinin $u = 0$ dikey ekseni üzerinde ulaştığı en düşük $t$ yüksekliğidir. Şimdi $\lambda \ge 0$ değerini sabitleyelim. Verilen bir $\mathbf{x}$ noktasının katkıda bulunduğu tüm $(u, t)$ çiftleri üzerinde $t + \lambda u$ doğrusal fonksiyonu minimumuna $(g(\mathbf{x}), f(\mathbf{x}))$ noktasında ulaşır; böylece $q(\lambda) = \inf_{(u, t) \in \mathcal{A}} (t + \lambda u)$ olur. Geometrik olarak $-\lambda$ eğimli bir $t + \lambda u = c$ doğrusunu alır ve $\mathcal{A}$ kümesini tam alttan destekleyene dek yukarı doğru iteriz; bu doğrunun $u = 0$ dikey eksenini kestiği nokta $q(\lambda)$ değeridir. $\mathcal{A}$ kümesinin tamamı bu destek doğrusunun üzerinde veya üstünde kaldığından $q(\lambda)$ kesim noktası hiçbir zaman $p^\star$ değerini aşamaz. Bu, gözle görülür hale getirilmiş zayıf dualitedir (:numref:`fig_mdl-opt-primal-dual-gap`).

<!--en:63c7230c-->
![Dualitenin destek doğrusu geometrisi. Her $\mathbf{x}$ noktası $(g(\mathbf{x}),f(\mathbf{x}))$ çiftine eşlenir; taralı $\mathcal{A}$ kümesi bu çiftleri ve bunların yukarısında ve sağında kalan tüm noktaları içerir. Duali $\lambda$ noktasında hesaplamak, $-\lambda$ eğimli bir doğruyu $\mathcal{A}$ kümesini alttan destekleyene dek yukarı iter ve doğrunun $u=0$ noktasındaki eksen kesimi $q(\lambda)$ olur. (a) Kırpma problemi: $\mathcal{A}$ dışbükeydir ve $\mathbf{0}$ katı olurludur; böylece optimal destek doğrusu $-4$ eğimiyle $(0,p^\star)$ noktasında teğet geçerek $d^\star=p^\star=8$ verir. (b) $x\le\tfrac12$ kısıtı altında $[0,1]$ üzerinde $-x^2$ minimizasyonu: $\mathcal{A}$ dışbükey değildir; bu yüzden en yüksek destek doğrusu $(0,p^\star)$ noktasının kesin olarak altından geçer ve $d^\star=-\tfrac12<-\tfrac14=p^\star$ bırakır.](../img/mdl-opt-primal-dual-gap.svg)

<!--en:fd143e5f-->
Bu geometri kurulduktan sonra tek bir eşitsizlik kısıtı için güçlü dualitenin ispatı son derece şeffaf hale gelir.

<!--en:84ceb212-->
**İspat ($g(\bar{\mathbf{x}}) < 0$ sağlayan tek eşitsizlik kısıtı, $p^\star$ sonlu).** İlk olarak $\mathcal{A}$ dışbükeydir. $\mathbf{x}_1$ ve $\mathbf{x}_2$ noktalarının ürettiği $\mathcal{A}$ içindeki herhangi iki $(u_1, t_1)$ ve $(u_2, t_2)$ noktasını ve herhangi bir $\theta \in [0, 1]$ sayısını alın. $g$ fonksiyonunun dışbükeyliği gereğince $\mathbf{x}_\theta = \theta\mathbf{x}_1 + (1 - \theta)\mathbf{x}_2$ ara noktası $g(\mathbf{x}_\theta) \le \theta g(\mathbf{x}_1) + (1 - \theta) g(\mathbf{x}_2) \le \theta u_1 + (1 - \theta) u_2$ eşitsizliğini sağlar ve aynı eşitsizlik $f$ için de geçerlidir. Dolayısıyla $(u_1, t_1)$ ile $(u_2, t_2)$ çiftlerinin dışbükey kombinasyonu $\mathcal{A}$ kümesine aittir.

<!--en:1b9651b0-->
İkinci olarak $(0, p^\star)$ noktası $\mathcal{A}$ kümesinin sınırında yer alır: $\mathcal{A}$ içindeki noktaların bir limitidir, buna karşılık her $\varepsilon > 0$ için $(0, p^\star - \varepsilon) \notin \mathcal{A}$ olur. Dışbükey bir kümenin her sınır noktasından bir destek doğrusu geçer: tüm $(u, t) \in \mathcal{A}$ için $\gamma t + \lambda u \ge \gamma p^\star$ eşitsizliğini sağlayan sıfırdan farklı bir $(\lambda, \gamma) \neq (0, 0)$ vektörü vardır (:citet:`Boyd.Vandenberghe.2004`, Bölüm 2.5.2; bu sonuç :numref:`sec_mdl-convexity` içinde alt gradyanları üreten geometrik gerçeğin aynısıdır). $\mathcal{A}$ yukarı ve sağa doğru sınırsızca uzandığından $\gamma \ge 0$ ve $\lambda \ge 0$ olmak zorundadır.

<!--en:c053643c-->
$\gamma = 0$ olabilir mi? Öyle olsaydı destek doğrusu dikey olur ve $\lambda > 0$ seçilerek tüm $\mathcal{A}$ boyunca $\lambda u \ge 0$ (ve dolayısıyla $u \ge 0$) koşulu zorlanırdı. Bu durum, $u = g(\bar{\mathbf{x}}) < 0$ katkısını sağlayan katı olurlu $\bar{\mathbf{x}}$ noktasıyla çelişir. Bu nedenle $\gamma > 0$ olmalıdır. $\gamma$ ile bölmek tüm $(u, t) \in \mathcal{A}$ için $t + (\lambda/\gamma)\,u \ge p^\star$ eşitsizliğini verir; bu da $q(\lambda/\gamma) \ge p^\star$ demektir. Zayıf dualite ile birleştirildiğinde $q(\lambda/\gamma) = p^\star$ elde edilir: dual optimuma ulaşılır ve bu değer $p^\star$ ile eşittir. $\blacksquare$

<!--en:50f6400b-->
İspatta iki hipotezin birbirinden ne kadar temiz biçimde ayrıldığına dikkat edin. Dışbükeylik bir kez, $(0, p^\star)$ noktasında bir destek doğrusu var olsun diye $\mathcal{A}$ kümesini dışbükey yapmak için kullanılır. Slater koşulu da bir kez, sonsuz bir çarpana karşılık gelecek şekilde bu destek doğrusunun dikey olmasını engellemek için kullanılır. :numref:`fig_mdl-opt-primal-dual-gap` içindeki (a) panelinde kırpma problemi için normu $\|\mathbf{x}\| = r$ olan bir noktanın minimum amaç değeri $\tfrac12(5 - r)^2$ ve kısıt değeri $u = \tfrac12(r^2 - 1)$ olduğundan $\mathcal{A}$ kümesinin alt sınırı $t = \tfrac12\bigl(5 - \sqrt{1 + 2u}\bigr)^2$ eğrisidir. Bu eğrinin $u = 0$ noktasındaki eğimi $-4$ olup $-\lambda^\star = -4$ eğimli optimal destek doğrusuyla eşleşir. (b) paneli ise bu bölümün sonundaki dışbükey olmayan örneğin önizlemesini sunar: orada $\mathcal{A}$ ters yönde bükülür ve bu yüzden $\mathcal{A}$ altındaki her doğru $(0, p^\star)$ noktasının kesin olarak altından geçer.

<!--en:fc55be48-->
### Eyer Noktaları

<!--en:5d43e006-->
Güçlü dualite, dual fonksiyondan hiç söz etmeden yalnızca Lagrange fonksiyonu cinsinden de yeniden ifade edilebilir. Primal problemi bir min-maks problemi olarak yeniden yazabileceğimize dikkat edin: herhangi bir $\mathbf{x} \in \mathcal{D}$ için,

<!--en:66d24b5c-->
$\mathbf{x}$ herhangi bir kısıtı ihlal ederse ilgili çarpanı büyütüp $\mathcal{L}$ değerini $+\infty$ düzeyine sürebiliriz; $\mathbf{x}$ olurluysa çarpanların yapabileceği en iyi şey gevşek olan her kısıtta $\lambda_i = 0$ seçip geriye $f(\mathbf{x})$ bırakmaktır. Dolayısıyla $p^\star = \inf_{\mathbf{x}} \sup_{\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu}} \mathcal{L}$ olurken tanım gereği $d^\star = \sup_{\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu}} \inf_{\mathbf{x}} \mathcal{L}$ geçerlidir. Zayıf dualite yalnızca iki değişkenli her fonksiyon için geçerli olan evrensel $\sup \inf \le \inf \sup$ eşitsizliğidir. Güçlü dualite ise değeri değiştirmeden minimizasyon ile maksimizasyonun sırasını değiştirebileceğimizi söyler. Her iki optimuma da ulaşıldığında bu sıra değiştirilebilirlik, Lagrange fonksiyonunun bir eyer noktasının varlığına eşdeğerdir.

<!--en:165d5173-->
**Önerme (güçlü dualite bir eyer noktasıdır).** *Güçlü dualitenin sağlandığını ve bir $\mathbf{x}^\star$ primal optimumu ile bir $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ dual optimumunda her iki optimuma da ulaşıldığını varsayalım. Bu durumda $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ üçlüsü Lagrange fonksiyonunun bir* **eyer noktasıdır** *: tüm $\mathbf{x} \in \mathcal{D}$, tüm $\boldsymbol{\lambda} \succeq 0$ ve tüm $\boldsymbol{\nu}$ için,*

<!--en:37ec584e-->
*Tersine, $\mathbf{x} \in \mathcal{D}$ ve $(\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu})$ üzerinde $\mathcal{L}$ fonksiyonunun herhangi bir eyer noktası $p^\star = d^\star$ eyer değeriyle dualite aralığını kapatır.*

<!--en:b00567e3-->
**İspat.** $q$ tanımı ve zayıf dualite gereğince,

<!--en:c316cfea-->
Burada son eşitsizlik, $\lambda_i^\star \ge 0$ ve $g_i(\mathbf{x}^\star) \le 0$ koşullarının her bir ceza terimini pozitif olmaktan çıkarması nedeniyle sağlanır. Güçlü dualite ($d^\star = p^\star$) bu zincirdeki her eşitsizliği eşitlik olmaya zorlar. Soldaki eşitlik, $\mathbf{x}^\star$ noktasının $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ fonksiyonunu minimize ettiği anlamına gelir ve :eqref:`eq_mdl-opt-saddle-point` bağıntısının sağ tarafındaki eşitsizliği verir. Sağdaki eşitlik ise tamamlayıcı gevşeklik olan $\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$ koşulunu zorunlu kılar. Dolayısıyla herhangi bir $\boldsymbol{\lambda} \succeq 0$ ve $\boldsymbol{\nu}$ için $\mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu})
= f(\mathbf{x}^\star) + \sum_i \lambda_i g_i(\mathbf{x}^\star)
\le f(\mathbf{x}^\star)
= \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ elde edilir ve bu da :eqref:`eq_mdl-opt-saddle-point` bağıntısının sol tarafındaki eşitsizliği verir.

<!--en:22beb46f-->
Tersine, $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ bir eyer noktasıysa,

<!--en:8b6455d8-->
bağıntısı $p^\star \le d^\star$ olduğunu gösterir. Zayıf dualite ters yöndeki eşitsizliği sağladığından $p^\star = d^\star$ bulunur. $\blacksquare$

<!--en:6b69060b-->
Kırpma örneğimizde eyer noktası $(\mathbf{x}^\star, \lambda^\star) = ((0.6, 0.8), 4)$ çiftidir: $\mathbf{x}$ değişkenini $\mathbf{x}^\star$ noktasından uzağa oynatmak $\mathcal{L}(\cdot, 4)$ değerini artırırken, $g(\mathbf{x}^\star) = 0$ olduğundan $\lambda$ değişkenini değiştirmek $\mathcal{L}(\mathbf{x}^\star, \lambda) = 8$ değerini sabit bırakır.

<!--en:ec0ee7dc-->
Güçlü dualite üç pratik yarar getirir:

<!--en:a38b5087-->
- *Dual problem, primal problemden daha basit veya daha küçük olabilir.* Destek vektör makinesi duali basit işaret kısıtları ve en fazla bir eşitlik kısıtıyla her veri noktası başına bir değişken içerir; :exref:`ex_mdl-lagrangian-duality-ridge-dual` numaralı alıştırmadaki ridge regresyonu duali ise öznitelik boyutu yerine örnek sayısına eşit boyutta bir doğrusal sisteme indirgenir.

<!--en:ea7c6fd1-->
- *Her dual nokta bir durdurma ölçütü verir.* Primal olurlu herhangi bir $\mathbf{x}$ ve dual olurlu herhangi bir $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ için $f(\mathbf{x}) - q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ farkı, $f(\mathbf{x})$ değerinin $p^\star$ optimumundan ne kadar uzakta olabileceğini üstten sınırlar.

<!--en:a84c9e43-->
- *Dual çözüm, primal çözümün geri kazanılmasına yardımcı olur.* :eqref:`eq_mdl-opt-saddle-point` gereğince $\mathbf{x}^\star$, $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ fonksiyonunun minimize edicileri *arasındadır*. Bu minimize edici tek olduğunda (örneğin $f$ katı dışbükey olduğunda), kırpma problemindeki $\mathbf{x}(4) = \mathbf{x}_0 / 5 = \mathbf{x}^\star$ örneğinde olduğu gibi doğrudan $\mathbf{x}^\star$ çözümünü verir. Minimize edici tek olmadığında ise olurluluk ve tamamlayıcı gevşeklik koşulları minimize edici kümesi içinden $\mathbf{x}^\star$ noktasını seçer. Doğrusal bir programda $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star)$ fonksiyonu $\mathbf{x}$ bakımından düzdür; aşağıda cezasız kayma terimli SVM'de ise Lagrange fonksiyonunu minimize etmek kayma terimini belirsiz bırakır ve tamamlayıcı gevşeklik onu sabitler.

<!--en:a4c21721-->
Eyer noktası önermesi, :numref:`subsec_mdl-kkt-conditions` içinde dışbükey problemler için yeterli olduğu gösterilen KKT koşullarının zorunluluğunu da çözüme kavuşturur. $\mathcal{D} = \mathbb{R}^n$ üzerinde türevlenebilir $f$, $g_i$ ve $h_j$ fonksiyonlarına sahip dışbükey bir problemin Slater koşulunu sağladığını ve optimumuna $\mathbf{x}^\star$ noktasında ulaştığını varsayalım. Bu durumda ulaşılan bir $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ dual optimumuyla güçlü dualite geçerlidir. $\mathbf{x}^\star$ tüm $\mathbb{R}^n$ üzerinde $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ fonksiyonunu minimize ettiğinden bu noktada $\nabla_{\mathbf{x}} \mathcal{L}$ gradyanı sıfırlanır ve az önce gördüğümüz üzere tamamlayıcı gevşeklik de sağlanır. Primal ve dual olurlulukla birleştirildiğinde bunlar tam olarak dört KKT koşuludur: Slater koşulu altında bu koşullar hem zorunlu hem de yeterlidir.

<!--en:d4685887-->
Son olarak min-maks yapısı açık kısıtları bulunmayan derin öğrenme problemlerinde bile ortaya çıkar. Üretici çekişmeli ağlar (:numref:`sec_basic_gan`) ve çekişmeli eğitim doğrudan $\min_{\boldsymbol{\theta}} \max_{\boldsymbol{\phi}}$ oyunları olarak formüle edilir :cite:`Goodfellow.Pouget-Abadie.Mirza.ea.2014,Madry.Makelov.Schmidt.ea.2018`. Bir eyer noktası olmadığında $\min\max$ ve $\max\min$ değerleri arasında bir boşluk bulunabilir. Bir eyer noktası var olduğunda bile minimize eden değişkende eşzamanlı gradyan inişi ve maksimize eden değişkende gradyan çıkışı adımları atmak yakınsamayabilir: eyer noktası orijin olan basit iki doğrusal $xy$ amaç fonksiyonunda eşzamanlı iniş-çıkış her pozitif adım büyüklüğü için dışarı doğru sarmal çizer (:exref:`ex_mdl-lagrangian-duality-descent-ascent` numaralı alıştırma).

<!--en:d3317854-->
## Fiyat Olarak Çarpanlar

<!--en:235d3159-->
Bir kısıtın değeri nedir? Kırpma probleminde birim diski biraz büyütürsek $\mathbf{x}_0$ noktasına ne kadar daha yaklaşabiliriz? Optimal Lagrange çarpanı bu soruyu doğrudan yanıtlar. Daha da iyisi, aynı duyarlılık argümanı dışbükey bir kayıp için ağırlık sönümü ile ağırlıklar üzerindeki bir norm kısıtının bire bir aynı çözüm ailesini çizdiğini ortaya koyar.

<!--en:1ef82dda-->
### Gölge Fiyatlar

<!--en:97163e32-->
Her bir kısıtın değerini ölçmek için sağ tarafını küçük bir miktar bozun ve optimal amaç değerinin nasıl değiştiğini izleyin. $\mathbf{u} \in \mathbb{R}^m$ ve $\mathbf{v} \in \mathbb{R}^p$ bozulma vektörleri için bozulmuş optimal değeri şöyle tanımlayın:

<!--en:bf4ceac2-->
$(\mathbf{0}, \mathbf{0})$ noktasında özgün $p^\star(\mathbf{0}, \mathbf{0})$ optimumunu geri kazanırken, $u_i > 0$ almak $i$. eşitsizlik kısıtını gevşetir. Bu fonksiyonu geometrik olarak zaten gördük: tek bir eşitsizlik kısıtı için $p^\star(u)$, :numref:`fig_mdl-opt-primal-dual-gap` içindeki $\mathcal{A}$ kümesinin $u$ yatay koordinatında ulaştığı en düşük $t$ yüksekliğidir. $\mathcal{A}$ kümesinin alt sınırı $p^\star(u)$ fonksiyonunun grafiğidir ve $-\lambda^\star$ eğimli destek doğrusu her yerde bu grafiğin altında kalır. Bir sonraki önerme bu geometrik eşitsizliği istenen sayıda kısıta genişletir.

<!--en:c38c6829-->
**Önerme (çarpanlar gölge fiyatlardır).** *$(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ dual optimumuyla güçlü dualitenin sağlandığını varsayalım. Bu durumda tüm $\mathbf{u}$ ve $\mathbf{v}$ için,*

<!--en:84e66b9f-->
*ve $p^\star$ fonksiyonu $(\mathbf{0}, \mathbf{0})$ noktasında türevlenebilirse bu noktada $\nabla_{\mathbf{u}} p^\star = -\boldsymbol{\lambda}^\star$ ve $\nabla_{\mathbf{v}} p^\star = -\boldsymbol{\nu}^\star$ eşitlikleri geçerlidir.*

<!--en:278a6978-->
**İspat.** $\mathbf{x}$ bozulmuş problem için olurlu herhangi bir nokta olsun; yani $g_i(\mathbf{x}) \le u_i$ ve $h_j(\mathbf{x}) = v_j$ sağlansın. Güçlü dualiteyi, $q$ fonksiyonunun bir infimum olarak tanımını, $\lambda_i^\star \ge 0$ özelliğini ve bozulmuş kısıtları kullanarak şu zinciri elde ederiz:

<!--en:c4a5b3e5-->
Bozulmuş problem için olurlu tüm $\mathbf{x}$ noktaları üzerinden infimum almak :eqref:`eq_mdl-opt-shadow-price` eşitsizliğini verir. $p^\star$ orijinde türevlenebilirse negatif olmayan $p^\star(\mathbf{u}, \mathbf{v}) - p^\star(\mathbf{0}, \mathbf{0}) + \boldsymbol{\lambda}^{\star\top}\mathbf{u} + \boldsymbol{\nu}^{\star\top}\mathbf{v}$ fonksiyonu $0$ küresel minimumuna $(\mathbf{0}, \mathbf{0})$ noktasında ulaşır; dolayısıyla bu noktada gradyanı sıfır olmalıdır. $\blacksquare$

<!--en:1ef9ea18-->
Optimal $\lambda_i^\star$ çarpanına $i$. kısıtın **gölge fiyatı** denir: kısıt gevşetildiğinde optimal değerin hangi hızda iyileştiğini ölçer. :eqref:`eq_mdl-opt-shadow-price` eşitsizliğinin küresel olduğuna ve *herhangi* bir büyüklükteki bozulmalar için geçerli kaldığına dikkat edin. $i$. kısıtı $u_i > 0$ kadar gevşetmek optimal değeri en fazla $\lambda_i^\star u_i$ kadar düşürebilirken, aynı miktarda sıkılaştırmak optimal değeri en az $\lambda_i^\star u_i$ kadar yükseltir; $p^\star$ türevlenebilir olduğunda birinci mertebede değişim $-\lambda_i^\star u_i$ kadardır. Gevşek bir kısıt tamamlayıcı gevşeklik gereğince $\lambda_i^\star = 0$ değerine sahiptir ve bu da sezgiyle örtüşür: bağlayıcı olmayan bir kısıtı gevşetmek optimumu iyileştiremez.

<!--en:92c79868-->
Bunu kırpma problemi üzerinde doğrulayalım. $g(\mathbf{x}) \le 0$ kısıtını $g(\mathbf{x}) \le u$ biçiminde gevşetmek diski $r = \sqrt{1 + 2u}$ yarıçapına genişletir ve daha önce hesapladığımız $\mathcal{A}$ alt sınırı olan $p^\star(u) = \tfrac12\bigl(5 - \sqrt{1 + 2u}\bigr)^2$ değerini verir; bu fonksiyonun $u = 0$ noktasındaki türevi gerçekten de $-4 = -\lambda^\star$ değerine eşittir. Kısıtı $u = \tfrac12$ kadar gevşetirsek ($\sqrt2$ yarıçaplı bir disk) yeni optimum $p^\star(\tfrac12) = \tfrac12(5 - \sqrt2)^2 \approx 6.43$ olur ve :eqref:`eq_mdl-opt-shadow-price` ifadesinin garanti ettiği $8 - 4 \cdot \tfrac12 = 6$ küresel alt sınırının güvenli biçimde üzerinde kalır.

<!--en:b2f67a97-->
Bir inceliği akılda tutmakta yarar vardır: bir çarpan kısıtın nasıl ölçeklendiğine bağlıdır. Burada $\lambda^\star = 4$ çarpanı doğrudan $r$ yarıçapını değil, yarıçapın karesinin *yarısı* olan $u$ büyüklüğünü fiyatlandırır. Birim yarıçap başına zincir kuralı $\mathrm{d}p^\star / \mathrm{d}r = -(5 - r)$ türevini verir; bu değer $u$'ya göre türevin $r$ katıdır ve $-\lambda^\star$ ile yalnızca $r = 1$ olduğu için çakışır. Bir kısıtı yeniden ölçeklemek çarpanını da buna göre ölçekler: $\tfrac12$ çarpanı olmadan $\|\mathbf{x}\|^2 - 1 \le 0$ yazmak çarpanı yarıya indirerek $2$ yapardı.

<!--en:3a522141-->
:numref:`subsec_mdl-closest-point` içindeki en yakın nokta problemi eşitlik durumunu örnekler. Orada $\mathbf{a}^\top\mathbf{x} = b$ hiperdüzlemi üzerinde $\tfrac12\|\mathbf{x}\|^2$ fonksiyonunun minimumu $p^\star(b) = b^2 / (2\|\mathbf{a}\|^2)$ olup $\partial p^\star / \partial b = -\nu^\star$ bağıntısı, hiperdüzlemi $b + v$ konumuna kaydıran $h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = v$ bozulmasına uygulanmış :eqref:`eq_mdl-opt-shadow-price` ifadesinden başka bir şey değildir. Bu sonuç o bölümde sayısal olarak gözlemlediğimiz $0.02 = 0.2 \cdot 0.1$ artışını açıklar.

<!--en:cb335928-->
### Ağırlık Sönümü ve Norm Kısıtları

<!--en:7c9c65b7-->
Derin öğrenmede model karmaşıklığını düzenli olarak ya bir $\ell(\mathbf{w})$ eğitim kaybına ağırlık sönümü (:numref:`sec_weight_decay`) ekleyerek ya da ağırlıklar üzerine katı bir norm kısıtı koyarak denetleriz. Kitabın gösterimiyle bu iki problem şöyledir:

<!--en:4688b0a2-->
Cezalı problemin durağan bir noktasında $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$ sağlanır. Kısıtlı problemde ise $g(\mathbf{w}) = \tfrac12\|\mathbf{w}\|^2 - \tfrac12 r^2$ için bir $\lambda \ge 0$ çarpanı tanımlamak $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$ KKT durağanlık koşulunu üretir: ağırlık sönümü katsayısının Lagrange çarpanı rolünü üstlendiği bire bir aynı denklem elde edilir.

<!--en:450b5476-->
$\ell$ kaybı *dışbükey* olduğunda bu eşdeğerlik her iki yönde de çalışır. Cezadan kısıta giderken $\mathbf{w}_\lambda$ cezalı amaç fonksiyonunu minimize etsin ve norm bütçesini $r = \|\mathbf{w}_\lambda\|$ seçelim. Bu durumda $\mathbf{w}_\lambda$ olurludur, kısıt etkindir (tamamlayıcı gevşekliği sağlar) ve KKT durağanlığı otomatik olarak geçerlidir. Dışbükey problemlerde KKT koşulları yeterli olduğundan (:numref:`subsec_mdl-kkt-conditions`) $\mathbf{w}_\lambda$ kısıtlı problemi çözer.

<!--en:bce1c70c-->
Kısıttan cezaya giderken herhangi bir $r > 0$ bütçesi alın. $\mathbf{w} = \mathbf{0}$ orijini katı olurlu olduğundan Slater koşulu sağlanır. Kısıtlı minimuma $\mathbf{w}^\star$ noktasında ulaşılıyorsa KKT zorunluluğu bir $\lambda^\star(r) \ge 0$ çarpanı verir ve $\mathbf{w}^\star$, dışbükey $\ell(\mathbf{w}) + \tfrac{\lambda^\star}{2}\|\mathbf{w}\|^2$ cezalı amaç fonksiyonunu minimize eder. $\lambda^\star > 0$ olduğu her durumda kuadratik terim bu amaç fonksiyonunu katı dışbükey yapar ve böylece $\mathbf{w}^\star$ onun tek minimize edicisi olur; bütçe gevşek olduğunda ise $\lambda^\star = 0$ olur ve cezalı problem düzenlileştirmesiz minimizasyona indirgenir. Gölge fiyat önermesi gereğince $\lambda^\star(r) = -\partial p^\star / \partial(\tfrac12 r^2)$ geçerlidir: ağırlık sönümü katsayısı, yarım norm karesinin birim artışı başına eğitim kaybındaki marjinal azalmadır.

<!--en:325d14fc-->
Aslında bu iki yönün hiçbiri özel olarak $\ell_2$ normuna bağlı değildir. $\tfrac12\|\mathbf{w}\|^2$ yerine lasso yönteminde kullanılan $\|\mathbf{w}\|_1$ $\ell_1$ normu (:numref:`subsec_mdl-proximal-operators`) gibi herhangi bir dışbükey $\Omega(\mathbf{w})$ cezası koyun. $\ell + \lambda\Omega$ toplamının herhangi bir $\mathbf{w}_\lambda$ minimize edicisi, bu bütçe içindeki her $\mathbf{w}$ vektörü $\ell(\mathbf{w}) \ge \ell(\mathbf{w}_\lambda) + \lambda\,(\Omega(\mathbf{w}_\lambda) - \Omega(\mathbf{w})) \ge \ell(\mathbf{w}_\lambda)$ sağladığından $\Omega(\mathbf{w}) \le \Omega(\mathbf{w}_\lambda)$ bütçeli kısıtlı problemi çözer. Tersine, dışbükey $\ell$ ve $\inf \Omega$ değerinin kesin üzerindeki her bütçe için Slater koşulu sağlanır ve eyer noktası önermesi her kısıtlı minimize edicinin aynı zamanda $\ell + \lambda^\star\Omega$ fonksiyonunu da minimize etmesini güvence altına alır.

<!--en:b0e393c0-->
Ne var ki tam eşdeğerlik için $\ell$ fonksiyonunun dışbükeyliği vazgeçilmezdir. Dışbükey olmayan bir kayıpta cezalı durağan bir nokta yine eşleşen kısıtlı problemin bir KKT noktasıdır; ancak küresel çözüm kümeleri farklılaşabilir ve bazı norm bütçelerine *hiçbir* $\lambda$ ceza ağırlığıyla ulaşılamayabilir (:exref:`ex_mdl-lagrangian-duality-penalty-nonconvex` numaralı alıştırma).

<!--en:96d1aa2c-->
Aynı kuadratik terimin üçüncü bir yorumunu da belirtmeye değer. $\sigma^2$ gürültü varyanslı karesel kayıp ve ağırlıklar üzerindeki izotropik $\mathcal{N}(\mathbf{0}, \tau^2\mathbf{I})$ Gauss önsel dağılımı için $\lambda = \sigma^2/\tau^2$ ile $\tfrac\lambda2\|\mathbf{w}\|^2$ cezası, bir sabit terim ve genel ölçek çarpanı farkıyla negatif log-önsel yoğunluktur (:numref:`sec_mdl-maximum_likelihood`). Böylece tek bir $\lambda$ sayısı üç biçimde okunabilir: bir ağırlık sönümü katsayısı, bir norm bütçesinin Lagrange çarpanı ve gürültü varyansının önsel varyansa oranı.

<!--en:16d30b1e-->
Bu eşdeğerliği sayısal olarak doğrulayalım. Rastgele veriler üzerindeki dışbükey $\ell(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|^2$ en küçük kareler kaybı için cezalı problemi $(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ üzerinden kapalı biçimde çözüyor, $r = \|\mathbf{w}_\lambda\|$ koyuyor ve ardından kırpma yoluyla $r$-yuvarına izdüşüm yaparak $1/\lambda_{\max}(\mathbf{A}^\top\mathbf{A})$ adım büyüklüğüyle izdüşümlü gradyan inişi kullanarak kısıtlı problemi çözüyoruz. Kısıtlı çözücü aynı ağırlıkları geri kazanır mı ve durağanlıktan, yani $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$ denkleminin $\mathbf{w}$ ile iç çarpımını alıp $\lambda = -\mathbf{w}^\top\nabla\ell(\mathbf{w}) / r^2$ yazarak hesaplanan çarpan $\lambda$ ile eşleşir mi?

<!--en:ba5f24c4-->
Her satırda kısıtlı çözüm makine hassasiyetine kadar cezalı çözümle uyuşur ve durağanlıktan geri kazanılan çarpan yazdırılan altı ondalık basamağın tamamında $\lambda$ ile eşleşir (tam $r$ bütçeleri rastgele çekilişe göre değişir). Ceza ve kısıt yalnızca aynı çözüm yolunun iki farklı parametrelendirmesidir ve Lagrange çarpanı ikisi arasında çeviri yapar.

<!--en:1a6399a9-->
## Dışbükey Eşlenik

<!--en:483b3ac5-->
$q$ dual fonksiyonunu hesaplamak normalde her çarpan seçimi için yeni bir kısıtsız minimizasyon çözmeyi gerektirir. Ancak kısıtlar doğrusal olduğunda ortak işi paranteze alıp bu minimizasyonu bir kez ve kalıcı olarak yapabiliriz. $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$ kısıtları için Lagrange fonksiyonu $f(\mathbf{x}) + \boldsymbol{\lambda}^\top(\mathbf{A}\mathbf{x} - \mathbf{b})$ biçimindedir; dolayısıyla,

<!--en:a119b51f-->
İnfimumun $\mathbf{A}$ veya $\mathbf{b}$ büyüklüklerine ayrı ayrı değil, yalnızca $f$ fonksiyonuna ve tek bir $\mathbf{A}^\top\boldsymbol{\lambda}$ vektörüne bağlı olduğuna dikkat edin. Yaygın her $f$ amaç fonksiyonu için $\inf_{\mathbf{x}} [f(\mathbf{x}) - \mathbf{y}^\top\mathbf{x}]$ değerini $\mathbf{y}$ değişkeninin fonksiyonu olarak bir kez hesaplarsak, $f$ amaç fonksiyonlu doğrusal kısıtlı *herhangi* bir problemin dualini doğrudan bir başvuru tablosundan okuyabiliriz. İşte bu başvuru tablosu dışbükey eşleniktir.

<!--en:9e0ca218-->
### Destek Doğruları

<!--en:7ffc00d6-->
Tek boyutta $f(x) = \tfrac12 x^2$ ile başlayalım ve $y = 2$ eğimini seçelim. $2$ eğimli hangi $t = 2x + c$ doğruları her yerde parabolün üzerinde veya altında kalır? Tüm $x$ için $2x + c \le \tfrac12 x^2$, yani $x = 2$ noktasında ulaşılan $c \le \min_x (\tfrac12 x^2 - 2x) = -2$ koşuluna ihtiyacımız vardır. Bu tür en yüksek doğru olan $t = 2x - 2$, parabole $f'(2) = 2$ olan $(2, 2)$ noktasında teğet değerek geçer. $2$ eğimli bir doğruyu grafiğe değene dek aşağı indirmek dikey eksen kesimini $-2$ noktasına yerleştirir ve $\max_x (2x - \tfrac12 x^2) = 2$ sayısı, :numref:`fig_mdl-opt-conjugate-intercept`(a) içinde gösterildiği gibi bu eksen kesiminin eksilisidir.

<!--en:f906f08d-->
![Bir destek doğrusu olarak dışbükey eşlenik. (a) $f(x)=\tfrac12x^2$ ve $2$ eğimi için $2$ eğimli kesikli doğruyu grafiğe değene dek aşağı indirmek $-2$ eksen kesimiyle $x=2$ noktasına oturur ve $f^*(2)=2$ verir. (b) $f(x)=|x|$ için $\tfrac12$ eğimli bir doğru grafiği orijinde $0$ eksen kesimiyle desteklerken, $2$ eğimli bir doğru her eksen kesimi için $|x|$ grafiğinden daha hızlı tırmanır; bu da $f^*(\tfrac12)=0$ ve $f^*(2)=+\infty$ sonuçlarını verir. Dolayısıyla eşlenik tam olarak grafiğin altında bir destek doğrusuna izin veren eğimler için sonludur.](../img/mdl-opt-conjugate-intercept.svg)

<!--en:4d2a6fe7-->
Bir $f : \mathbb{R}^n \to \mathbb{R} \cup \{+\infty\}$ fonksiyonunun **dışbükey eşleniği** (Fenchel-Legendre dönüşümü olarak da bilinir), her $\mathbf{y}$ eğim vektörü için bu işaret değiştirmiş eksen kesimini kaydeder (eşlenikler için yıldız imi $*$, optimumlar için ise $\star$ kullanıyoruz):

<!--en:ff5caa31-->
Geometrik terimlerle $f^*(\mathbf{y})$, her yerde $f$ grafiğinin altında kalan $\mathbf{y}$ eğimli en yüksek afin fonksiyonun dikey eksen kesiminin eksilisidir. Eşlenik, $f$ fonksiyonunu noktasal değerleriyle tanımlamak yerine $f$ fonksiyonunu destek doğruları ailesiyle tanımlar. $f(x) = \tfrac12 x^2$ ve herhangi bir $y$ eğimi için supremuma $x = y$ noktasında ulaşılır ve $f^*(y) = \tfrac12 y^2$ bulunur: kuadratik fonksiyon kendi eşleniğidir.

<!--en:a533e28a-->
$f$ fonksiyonunun $+\infty$ değerini almasına izin vermek kısıtlı bir tanım kümesini kodlamanın kullanışlı bir yoludur: $f(\mathbf{x}) = +\infty$ olan noktalar supremuma hiçbir zaman katkıda bulunmaz ve genişletilmiş değerli böyle bir fonksiyonun dışbükeyliği yalnızca epigrafının dışbükeyliği anlamına gelir.

<!--en:2b703676-->
Supremumun kendisi de $+\infty$ olabilir. $f(x) = |x|$ fonksiyonunu ve $y = 2$ eğimini alın. $x > 0$ için $2x - |x| = x$ sınırsız büyür: eksen kesimi ne kadar düşük olursa olsun $2$ eğimli hiçbir doğru V biçimli grafiğin altında kalamaz. Öte yandan $|y| \le 1$ olduğunda eşitlik $x = 0$ noktasında sağlanmak üzere $yx - |x| \le 0$ olur; dolayısıyla orijinden geçen $y$ eğimli doğru grafiği destekler. Bu nedenle $|y| \le 1$ için $f^*(y) = 0$, aksi halde $f^*(y) = +\infty$ bulunur (:numref:`fig_mdl-opt-conjugate-intercept`(b)). Başka bir deyişle mutlak değerin eşleniği $[-1, 1]$ aralığının *gösterge fonksiyonudur*, yani kümenin içinde $0$, dışında $+\infty$ değerini alan fonksiyondur.

<!--en:a5ea470b-->
:eqref:`eq_mdl-opt-conjugate` tanımından iki doğrudan özellik hemen çıkar. İlk olarak, $f$ dışbükey olsun ya da olmasın $f^*$ *her zaman* dışbükeydir. Sabit her $\mathbf{x}$ için $\mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ ifadesi $\mathbf{y}$ cinsinden afindir ve afin fonksiyonların noktasal supremumu, epigrafı bunların üzerindeki yarı uzayların kesişimi olduğu için dışbükeydir ($q$ fonksiyonunu içbükey yapan argümanın tam ayna görüntüsü).

<!--en:f61859de-->
İkinci olarak $f^*(\mathbf{y})$ tüm $\mathbf{x}$ noktaları üzerindeki supremum olduğundan her $\mathbf{x}$ ve $\mathbf{y}$ için $f^*(\mathbf{y}) \ge \mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ geçerlidir. Terimleri yeniden düzenlemek **Fenchel-Young eşitsizliğini** verir:

<!--en:42eae714-->
Eşitlik ancak ve ancak $\mathbf{x}$ noktası :eqref:`eq_mdl-opt-conjugate` içindeki supremuma ulaştığında sağlanır. $f$ dışbükey ve türevlenebilir olduğunda bu durum tam olarak $\mathbf{y} = \nabla f(\mathbf{x})$ iken gerçekleşir; çünkü o zaman $\mathbf{x} \mapsto \mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ dönüşümü içbükeydir ve gradyanının sıfırlandığı yerde maksimumuna ulaşır. Burada dışbükeylik önemlidir: dışbükey olmayan çift çukurlu $\phi_0(x) = (x^2 - 1)^2$ fonksiyonu $\phi_0'(0) = 0$ sağlar, ancak $x = 0$ yatay bir doğrunun grafiği alttan desteklediği bir nokta değil yerel bir maksimum olduğundan $\phi_0^*(0) = -\min \phi_0 = 0$ ve $\phi_0(0) + \phi_0^*(0) = 1 > 0$ çıkar. Öz-eşlenik $\tfrac12\|\mathbf{x}\|^2$ çifti için Fenchel-Young eşitsizliği tanıdık $\mathbf{y}^\top\mathbf{x} \le \tfrac12\|\mathbf{x}\|^2 + \tfrac12\|\mathbf{y}\|^2$ eşitsizliğine indirgenir.

<!--en:acbc5454-->
Eşleniğe geçmek herhangi bir bilgi kaybına yol açar mı? *Öz* (hiçbir zaman $-\infty$ almayan ve özdeş olarak $+\infty$ olmayan) ve *kapalı* (epigrafı kapalı bir küme olan) herhangi bir dışbükey $f$ fonksiyonu için destek doğruları grafiği eksiksiz belirler ve eşleniği ikinci kez almak $f$ fonksiyonunu geri verir: $f^{**} = f$ :cite:`Rockafellar.1970`. $f$ dışbükey olmadığında (ve en az bir afin fonksiyonla alttan sınırlandığında) ise $f^{**}$, $f$ fonksiyonunun altında kalan en sıkı kapalı dışbükey fonksiyondur, yani onun dışbükey zarfıdır (:exref:`ex_mdl-convexity-conjugate-pairs` numaralı alıştırmanın d şıkkı).

<!--en:95b3ffb0-->
Bu bölümde ve alıştırmalarında kullandığımız dört eşlenik çifti şunlardır:

<!--en:b2bb5740-->
- Öz-eşlenik çift olan $\tfrac12\|\mathbf{x}\|^2$ ve $\tfrac12\|\mathbf{y}\|^2$;

<!--en:81105514-->
- $\mathbf{A} \succ 0$ için $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ ve $\tfrac12\mathbf{y}^\top\mathbf{A}^{-1}\mathbf{y}$ ($\mathbf{x} = \mathbf{A}^{-1}\mathbf{y}$ noktasında ulaşılır);

<!--en:157c6b6b-->
- $e^x$ ile $y > 0$ için $y \log y - y$ fonksiyonu; bu eşlenik $y = 0$ noktasında $0$ ve $y < 0$ için $+\infty$ değerini alır ($x = \log y$ noktasında ulaşılır; dolayısıyla örneğin $f^*(1) = -1$ ve $f^*(e) = 0$ olur);

<!--en:9df6acd0-->
- $\lambda\|\mathbf{x}\|_1$ ile yukarıdaki mutlak değerin vektör karşılığı olan $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le \lambda\}$ kutusunun gösterge fonksiyonu.

<!--en:59df5aa5-->
### Doğrusal Kısıtlı Problemlerin Dualleri

<!--en:5a8221ce-->
Şimdi eşleniğe motivasyon sağlayan doğrusal kısıtlı probleme dönelim: $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$ kısıtı altında $f(\mathbf{x})$ fonksiyonunu minimize edin. İnfimumun dışına bir eksi işareti çekmek onu doğrudan $f^*$ fonksiyonunu tanımlayan supremuma dönüştürür:

<!--en:4184aaa8-->
$\mathbf{A}\mathbf{x} = \mathbf{b}$ eşitlik kısıtları için de bire bir aynı üç satır, $\boldsymbol{\nu}$ işaretçe kısıtsız olmak üzere $q(\boldsymbol{\nu}) = -f^*(-\mathbf{A}^\top\boldsymbol{\nu}) - \mathbf{b}^\top\boldsymbol{\nu}$ sonucunu verir. Bunun $q$ fonksiyonunun neden içbükey olduğuna dair ikinci bir açıklama sunduğuna dikkat edin: $f^*$ dışbükeydir, argümanı $\boldsymbol{\lambda}$ cinsinden doğrusaldır ve önündeki eksi işareti dışbükeyliği içbükeyliğe çevirir.

<!--en:b2742340-->
:eqref:`eq_mdl-opt-dual-conjugate` formülünü mümkün olan en küçük örnek üzerinde deneyelim: bir yarı düzlemde orijine en yakın noktayı bulma problemi olan, $\mathbf{a} = (1, 2)$ ve $b = -1$ için $\mathbf{a}^\top\mathbf{x} \le b$ kısıtı altında $\min_{\mathbf{x}} \tfrac12\|\mathbf{x}\|^2$. Orijin kısıtı ihlal ettiğinden ($\mathbf{a}^\top\mathbf{0} = 0 > -1$) kısıt optimumda bağlayıcı olmalıdır. $f^*(\mathbf{y}) = \tfrac12\|\mathbf{y}\|^2$ ve $\|\mathbf{a}\|^2 = 5$ değerlerini :eqref:`eq_mdl-opt-dual-conjugate` içine yerleştirmek tek adımda dual fonksiyonu verir:

<!--en:53adc8f5-->
$q'(\lambda) = 1 - 5\lambda = 0$ eşitlemek $\lambda^\star = \tfrac15$ ve $d^\star = \tfrac15 - \tfrac1{10} = \tfrac1{10}$ sonuçlarını verir. $\lambda^\star$ noktasında Lagrange fonksiyonunun minimize edicisi, eşlenik supremumuna ulaşan $\mathbf{x} = -\lambda^\star\mathbf{a} = (-0.2, -0.4)$ noktasıdır. Doğrudan denetlendiğinde $\mathbf{a}^\top\mathbf{x} = -1 = b$ ve $f(\mathbf{x}) = \tfrac12(0.04 + 0.16) = \tfrac1{10} = d^\star$ bulunur; böylece zayıf dualite $\mathbf{x}$ noktasının optimal olduğunu onaylar. Bu çözüm, :numref:`subsec_mdl-closest-point` içindeki $(b / \|\mathbf{a}\|^2)\,\mathbf{a}$ izdüşüm formülüyle (burada farklı bir hiperdüzlem için) eşleşir; üstelik primal problem iki değişkenliyken dual problem tek değişkenlidir ve tek satırda çözülür.

<!--en:28adf05c-->
### Log-Sum-Exp ve Entropi

<!--en:f28e32a3-->
Derin öğrenmenin her yerinde softmax, ham puanları üs alıp normalleştirerek olasılıklara dönüştürür. Neden başka bir pozitif fonksiyon değil de üstel fonksiyon kullanılır? Log-sum-exp fonksiyonu olan $\mathrm{lse}(\mathbf{x}) = \log \sum_i e^{x_i}$ ifadesinin eşleniği buna temiz bir yanıt verir. Olasılık simpleksini $\Delta = \{\mathbf{p} : \mathbf{p} \succeq 0,\ \mathbf{1}^\top\mathbf{p} = 1\}$ ile, Shannon entropisini ise $H(\mathbf{p}) = -\sum_i p_i \log p_i$ ile gösterelim.

<!--en:9985e750-->
$\mathrm{lse}^*(\mathbf{p}) = \sup_{\mathbf{x}} \bigl(\mathbf{p}^\top\mathbf{x} - \mathrm{lse}(\mathbf{x})\bigr)$ değerini hesaplamak için önce supremumun ne zaman sonlu kalabileceğini denetleyelim. Herhangi bir $p_i$ koordinatı negatifse $x_i \to -\infty$ göndermek $\mathrm{lse}(\mathbf{x})$ sınırlı kalırken $\mathbf{p}^\top\mathbf{x}$ çarpımını $+\infty$ değerine sürer; dolayısıyla supremum $+\infty$ olur. $\mathbf{1}^\top\mathbf{p} \neq 1$ ise tüm koordinatları sabit bir $\mathbf{x} = c\mathbf{1}$ vektörüyle kaydırmak ($\mathrm{lse}(c\mathbf{1}) = c + \log n$ olduğundan) $c(\mathbf{1}^\top\mathbf{p} - 1) - \log n$ ifadesini verir ve bu da $c \to \pm\infty$ iken yine patlar. Bu nedenle $\mathrm{lse}^*(\mathbf{p})$ yalnızca $\Delta$ olasılık simpleksi üzerinde sonludur.

<!--en:4eea0f23-->
$\Delta$ kümesinin iç bölgesindeki (tüm $p_i > 0$ olan) $\mathbf{p}$ vektörleri için $\mathbf{x}$ değişkenine göre gradyanı sıfıra eşitlemek $\mathrm{softmax}(\mathbf{x}) = \mathbf{p}$ denklemini verir; bunun çözümü (toplamsal bir sabit farkıyla) $\mathbf{x} = \log\mathbf{p}$ olup $\sum_i p_i \log p_i$ değerini üretir. Bazı $p_i = 0$ bileşenleriyle $\mathbf{p}$ noktası $\Delta$ sınırında yer alıyorsa softmax çıktıları her zaman kesin pozitif olduğundan sonlu bir maksimize edici yoktur; buna karşın söz konusu koordinatları $x_i \to -\infty$ limitine göndermek aynı değere yaklaşır ve böylece standart $0 \log 0 = 0$ kabulü altında formül tüm $\Delta$ üzerine sürekli biçimde uzanır. $\mathrm{lse}$ her yerde dışbükey ve sonlu olduğundan $\mathrm{lse}^{**} = \mathrm{lse}$ sağlanır ve şu eşlenik çifti elde edilir:

<!--en:5a8c8d02-->
:eqref:`eq_mdl-opt-lse-entropy` ifadesinin ikinci satırını sözlü olarak okuyalım: log-sum-exp, $n$ sonuç üzerindeki tüm dağılımlar üzerinden beklenen $\mathbf{p}^\top\mathbf{x}$ puanı ile bir $H(\mathbf{p})$ entropi ödülünün toplamının maksimumudur. Bu maksimuma hangi dağılım ulaşır? Fenchel-Young eşitlik koşulu gereğince bu dağılım, $i$. elemanı $\partial\,\mathrm{lse}/\partial x_i = e^{x_i} / \sum_j e^{x_j}$ olan $\mathbf{p} = \nabla\mathrm{lse}(\mathbf{x})$ vektörüdür; yani tam olarak (:numref:`sec_mdl-convexity` içinde Hesse matrisini hesapladığımız) softmax fonksiyonudur. Başka bir deyişle aynı $\mathbf{p}^\top\mathbf{x}$ beklenen puanını veren tüm dağılımlar arasında softmax en büyük entropiye sahip olanıdır; bu sonuç :numref:`subsec_mdl-max-entropy-derivation` içindeki maksimum entropi türetimiyle eşleşir (:exref:`ex_mdl-lagrangian-duality-max-entropy` numaralı alıştırma da softmax fonksiyonunu o kısıt cephesinden türetir). Entropi terimi olmadan $\Delta$ üzerinde $\mathbf{p}^\top\mathbf{x}$ ifadesini maksimize etmek tüm olasılık kütlesini $\arg\max_i x_i$ üzerine yığar; entropi eklemek bu keskin seçimi yumuşatarak düzgün bir olasılık dağılımına dönüştürür. Bire bir aynı eşleniklik inşası bir $f$-ıraksamasının dışbükey üretecine uygulandığında $f$-GAN'ları eğitmek için kullanılan varyasyonel sınırları üretir (:numref:`sec_mdl-f-gan-dual`).

<!--en:20a08b01-->
## Çözümlü Örnekler

<!--en:320f6403-->
Şimdi dualitenin uygulamada neleri açığa çıkardığını vurgulayan üç örneği ayrıntılı biçimde inceliyoruz. Destek vektör makinesinde tamamlayıcı gevşeklik çözümü yalnızca bir avuç veri noktası üzerinde yoğunlaştırırken, dual problem verileri yalnızca iç çarpımlar üzerinden görünür kılar. Su doldurma probleminde Lagrange çarpanı somut mühendislik birimleri, yani birim güç başına iletişim hızı taşır. Son olarak tek boyutlu dışbükey olmayan bir problem, dışbükeyliğin önlediği kesin dualite aralığını sergiler.

<!--en:f15cda19-->
### Destek Vektör Makinesi Duali

<!--en:c216616e-->
$y_i \in \{\pm 1\}$ etiketli doğrusal ayrılabilir $(\mathbf{x}_i, y_i)$ eğitim verileri verildiğinde destek vektör makinesi :cite:`Boser.Guyon.Vapnik.1992`, mümkün olan en geniş marja sahip ayırıcı $\mathbf{w}^\top\mathbf{x} + b = 0$ hiperdüzlemini arar. Primal problemi şöyledir:

<!--en:d5ee7aa7-->
Bir $\mathbf{x}$ noktasının hiperdüzleme uzaklığı $|\mathbf{w}^\top\mathbf{x} + b| / \|\mathbf{w}\|$ olduğundan (:numref:`sec_mdl-geometry-linear-algebraic-ops`), $\mathbf{w}^\top\mathbf{x} + b = \pm 1$ marj hiperdüzlemlerinin ikisi karar sınırının iki yanında $1/\|\mathbf{w}\|$ uzaklıkta, yani birbirinden $2/\|\mathbf{w}\|$ mesafede oturur. Dolayısıyla $\tfrac12\|\mathbf{w}\|^2$ ifadesini minimize etmek marjı maksimize eder. Bu, eğitim noktası başına bir afin eşitsizlik içeren dışbükey bir kuadratik programdır. Kısıtlar afin olduğundan Slater koşulu yalnızca olurlu bir nokta gerektirir; bunu da herhangi bir ayırıcı $(\mathbf{w}, b)$ çiftini her noktanın marjı en az $1$ olana dek yeniden ölçekleyerek elde ederiz. Böylece güçlü dualite garanti edilir.

<!--en:e4ee6636-->
Her kısıt için negatif olmayan bir $\alpha_i \ge 0$ çarpanı tanımlayıp Lagrange fonksiyonunu oluşturalım:

<!--en:df442b4c-->
$q(\boldsymbol{\alpha}) = \inf_{\mathbf{w}, b} \mathcal{L}$ dual fonksiyonunu hesaplamak için önce $\mathcal{L}$ fonksiyonunun cezasız $b$ kayma terimi cinsinden $-\sum_i \alpha_i y_i$ katsayısıyla afin olduğuna dikkat edin. Bu katsayı sıfırlanmadığı sürece $b \to \pm\infty$ göndermek $\mathcal{L}$ değerini $-\infty$ düzeyine sürer; dolayısıyla $\sum_i \alpha_i y_i \neq 0$ olduğu her durumda $q(\boldsymbol{\alpha}) = -\infty$ olur. Burada :eqref:`eq_mdl-opt-dual-function` etkin tanım kümesini iş başında görüyoruz: $\sum_i \alpha_i y_i = 0$ sonluluk koşulu dual problemde açık bir eşitlik kısıtına dönüşür. Bu tanım kümesi üzerinde $b$ terimi kaybolur ve geriye tek minimumu $\nabla_{\mathbf{w}} \mathcal{L} = \mathbf{0}$ noktasında bulunan $\mathbf{w}$ cinsinden katı dışbükey bir kuadratik kalır:

<!--en:1afe8d33-->
Böylece optimal ağırlık vektörü, eğitim girdilerinin kendi çarpanlarıyla ağırlıklandırılmış doğrusal bir kombinasyonudur. Bu ifadeyi $\mathcal{L}$ içinde yerine koymak **SVM dualini** verir:

<!--en:8653be82-->
Daha bir çözücü bile seçmeden iki çarpıcı sonuç ortaya çıkar. İlk olarak, $\alpha_i (1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)) = 0$ tamamlayıcı gevşekliği bize $\alpha_i > 0$ olan her noktanın $y_i(\mathbf{w}^\top\mathbf{x}_i + b) = 1$ koşulunu sağlaması, yani tam olarak marj hiperdüzlemlerinden birinin üzerinde yatması gerektiğini söyler. Bu noktalar **destek vektörleridir**. :numref:`fig_mdl-opt-svm-margin` içinde bunlar yalnızca halkayla işaretlenmiş dört nokta arasından çıkabilir. Kısıtları etkindir ve normalleri :numref:`fig_mdl-opt-kkt-active-set` içinde olduğu gibi $\nabla f$ gradyanını dengeler; buna karşılık $\alpha_i = 0$ olan her nokta $\mathbf{w}$ toplamından tamamen düşer. İkinci olarak eğitim girdileri :eqref:`eq_mdl-opt-svm-dual` içine yalnızca $\mathbf{x}_i^\top\mathbf{x}_j$ iç çarpımları aracılığıyla girer. Bu iç çarpımları bir $k(\mathbf{x}_i, \mathbf{x}_j)$ çekirdek fonksiyonuyla değiştirmek anında doğrusal olmayan bir sınıflandırıcı verir; bu, primal formülasyonun gizlediği bir yapıdır.

<!--en:191df6e3-->
![Aşağıdaki kod hücresinin kullandığı sekiz noktanın maksimum marjlı ayrımı. Düz çizgi $\mathbf{w}^\star = (\tfrac47, \tfrac47)$ ve $b^\star = -\tfrac37$ ile $\mathbf{w}^{\star\top}\mathbf{x} + b^\star = 0$ karar sınırıdır. Kesikli çizgiler birbirinden $2/\|\mathbf{w}^\star\|$ uzaklıktaki $\mathbf{w}^{\star\top}\mathbf{x} + b^\star = \pm 1$ marj hiperdüzlemleridir. Yalnızca bir marj hiperdüzlemi üzerinde yatan halkalı dört nokta $\alpha_i > 0$ taşıyabilir.](../img/mdl-opt-svm-margin.svg)

<!--en:8796a539-->
$\sum_i \alpha_i y_i = 0$ eşitlik kısıtının yalnızca cezasız $b$ kayma teriminin Lagrange fonksiyonunu bir yönde afin bırakması yüzünden ortaya çıktığına dikkat edin. Dual olurlu kümeyi negatif olmayan ortant kadar basit tutmak için (burada izdüşüm yalnızca negatif elemanları sıfıra kırpar), kodda kayma terimini ağırlıkların içine katarak yakından ilişkili bir türevi çözüyoruz: her girdiyi sabit bir öznitelikle $\tilde{\mathbf{x}}_i = (\mathbf{x}_i, 1)$ olarak genişletin, $\tilde{\mathbf{w}} = (\mathbf{w}, b)$ koyun ve $y_i \tilde{\mathbf{w}}^\top \tilde{\mathbf{x}}_i \ge 1$ kısıtı altında $\tfrac12\|\tilde{\mathbf{w}}\|^2$ fonksiyonunu minimize edin. Bu türev $b$ terimini de cezalandırdığı için karar sınırı :eqref:`eq_mdl-opt-svm-primal` çözümünden biraz farklı olabilir; karşılığında Lagrange fonksiyonu her primal değişkende katı dışbükey olur ve eşitlik kısıtını ortadan kaldırır. $\mathbf{Q}_{ij} = y_i y_j \tilde{\mathbf{x}}_i^\top \tilde{\mathbf{x}}_j$ tanımlandığında dual problem,

<!--en:b25ab82b-->
negatif olmayan ortant üzerinde içbükey bir kuadratik haline gelir. :numref:`subsec_mdl-projected-gd` güncellemesinin adım işareti çevrilmiş hali olan izdüşümlü gradyan çıkışını uygulamak, güvenli $\eta = 1/\lambda_{\max}(\mathbf{Q})$ adım büyüklüğünü kullanarak $\boldsymbol{\alpha} \leftarrow \max(\mathbf{0},\, \boldsymbol{\alpha} + \eta\,(\mathbf{1} - \mathbf{Q}\boldsymbol{\alpha}))$ iterasyonunu çalıştırır. Bu çıkışı düzlemdeki sekiz nokta üzerinde çalıştıralım ve üç öngörüyü denetleyelim: geri kazanılan hiperdüzlem verileri ayırır mı, tüm pozitif çarpanlar marjı $1$ olan noktalar üzerinde mi oturur ve dual değer primal değerle eşleşir mi?

<!--en:9455b74d-->
Üç öngörünün tamamı doğrulanır. Dört çarpan pozitiftir ve tam olarak bu dört nokta $1$ marjında oturur; diğer dördünün marjları $\alpha_i = 0$ ile $1.29$ ve $2.43$ arasındadır. Yazdırılan basamaklar $p^\star = d^\star = \tfrac{41}{98} \approx 0.418367$ ve $10^{-16}$ civarında bir dualite aralığıyla tam $\tilde{\mathbf{w}}^\star = (\tfrac47, \tfrac47, -\tfrac37)$ çözümüyle, yani $\mathbf{w}^\star = (\tfrac47, \tfrac47)$ ve $b^\star = -\tfrac37$ değerleriyle eşleşir. (Primal ve dual değerlerin eşitliği optimumdaki $\sum_i \alpha_i^\star = \|\tilde{\mathbf{w}}^\star\|^2$ özdeşliğinden de doğrudan çıkar; bkz. :exref:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual` numaralı alıştırmanın a şıkkı.)

<!--en:130d0530-->
Çıktı aynı zamanda dual çözümlerin yorumlanmasına ilişkin incelikli bir noktayı vurgular. Primal $\tfrac12\|\tilde{\mathbf{w}}\|^2$ amaç fonksiyonu katı dışbükey olduğundan $\tilde{\mathbf{w}}^\star$ primal optimumu tektir. Ancak $\boldsymbol{\alpha}^\star$ dual optimumu tek *değildir*. Burada $\mathbf{G}$, satırları $y_i\tilde{\mathbf{x}}_i^\top$ olan $8 \times 3$ boyutlu matris olmak üzere $\mathbf{Q} = \mathbf{G}\mathbf{G}^\top$ biçimindedir; dolayısıyla $\mathbf{Q}$ matrisinin kertesi en fazla $3$ olur. Dört destek vektörü $\mathbb{R}^3$ uzayındaki dört vektöre karşılık geldiği için doğrusal bağımlıdır: desteği bu dört indis üzerinde kalan ve $\mathbf{G}^\top\mathbf{d} = \mathbf{0}$ sağlayan sıfırdan farklı bir $\mathbf{d}$ vektörü vardır. $\boldsymbol{\alpha}^\star$ vektörünü $\mathbf{d}$ boyunca kaydırmak ($\mathbf{Q}\mathbf{d} = \mathbf{0}$ olduğundan) kuadratik terimi değiştirmez ve her destek vektörünün marjı $1$ olduğundan doğrusal terimi de değiştirmez: $\mathbf{1}^\top\mathbf{d} = \sum_i d_i\, y_i\tilde{\mathbf{w}}^{\star\top}\tilde{\mathbf{x}}_i = \tilde{\mathbf{w}}^{\star\top}\mathbf{G}^\top\mathbf{d} = 0$. Böylece tamamı aynı $\tilde{\mathbf{w}}^\star$ vektörünü ve aynı dual değeri veren koca bir doğru parçası dolusu çarpan vektörü optimaldir; $\mathbf{0}$ noktasından başlayan izdüşümlü çıkış yalnızca bu doğru parçası üzerindeki tek bir noktayı döndürür. Doğru parçasının her iki uç noktasında marjı $1$ olan dört noktadan birinin çarpanı aslında $\alpha_i = 0$ olur (:exref:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual` numaralı alıştırmanın c şıkkı). Tamamlayıcı gevşekliğin tek yönlü çalıştığını unutmayın: $\alpha_i > 0$ olması marjın $1$ olmasını garanti eder, ancak marjın $1$ olması $\alpha_i > 0$ olmasını zorunlu kılmaz.

<!--en:c48a714f-->
### Su Doldurma

<!--en:5b6754a6-->
İkinci çözümlü örneğimizin hem kapalı biçimli bir çözümü hem de unutulmaz bir fiziksel resmi vardır. Bir vericinin toplam $P$ güç bütçesini $n$ bağımsız iletişim kanalı arasında bölüştürmesi gerektiğini varsayalım. $i$. kanalın arka plan gürültü gücü $N_i > 0$ olup bu kanala $P_i \ge 0$ gücü tahsis etmek kullanım başına $\log(1 + P_i / N_i)$ nat iletim hızı sağlar :cite:`Cover.Thomas.1999`. (Cover ve Thomas gerçel Gauss kanalı için $\tfrac12$ çarpanını ekler; bu çarpan optimal tahsisi değiştirmeden aşağıdaki Lagrange çarpanını yeniden ölçekler.) Toplam hızı maksimize etmek için şu problemi çözeriz:

<!--en:70620c6d-->
İçbükey $U$ fonksiyonunu maksimize etmek, afin kısıtlar altında dışbükey $-U$ fonksiyonunu minimize etmeye eşdeğerdir. Katı pozitif bir olurlu tahsis var olduğundan Slater koşulu sağlanır ve KKT koşulları hem zorunlu hem de yeterlidir. $\sum_i P_i - P = 0$ bütçe eşitliği için bir $\nu$ çarpanı ve $-P_i \le 0$ negatif olmama kısıtları için $\lambda_i \ge 0$ çarpanları tanımlandığında $-U$ Lagrange fonksiyonunun durağanlığı şöyle yazılır:

<!--en:4e29a72a-->
Şimdi iki durumu doğrudan okuyalım. $i$. kanal pozitif güç aldığında ($P_i > 0$) tamamlayıcı gevşeklik $\lambda_i = 0$ olmasını zorunlu kılar ve böylece $N_i + P_i = 1/\nu$ elde edilir: her etkin kanal bire bir aynı $1/\nu$ toplam düzeyinde sonlanır. $i$. kanal hiç güç almadığında ($P_i = 0$) ise $\lambda_i = \nu - 1/N_i \ge 0$ dual olurluluğu $N_i \ge 1/\nu$ koşulunu gerektirir. Bu ortak eşik için $\theta = 1/\nu$ yazıldığında optimal tahsis şu özlü biçimi alır:

<!--en:b5214aa9-->
Bu klasik **su doldurma** kuralıdır. Her kanalı tabanı $N_i$ yüksekliğinde oturan bir hazne olarak hayal edin ve bu hazneler topluluğuna $P$ hacminde su dökün. :numref:`fig_mdl-opt-water-filling` çiziminin gösterdiği gibi su birörnek bir $\theta$ yüzey seviyesinde dengelenir; en çok gücü en sessiz kanallara akıtırken tabanı $\theta$ seviyesini aşan her hazneyi tamamen kuru bırakır. $\sum_i \max(\theta - N_i, 0)$ toplamı sürekli, parçalı doğrusal, $\theta \le \min_i N_i$ için sıfır ve $\theta > \min_i N_i$ için kesin artan olduğundan herhangi bir $P > 0$ bütçesi tek bir $\theta$ su seviyesi belirler ve ikiye bölme yöntemi bunu zahmetsizce bulur. (:numref:`subsec_mdl-projected-gd` içindeki simpleks izdüşümü aynı eşik yapısının ters çevrilmiş haline sahiptir: her koordinattan ortak bir seviyeyi çıkarıp sıfırda kırpın.)

<!--en:b05e09bd-->
![Aşağıdaki kod hücresinde kullanılan gürültü tabanları ve bütçe için su doldurma: tabanları $N_i$ yüksekliğindeki haznelere $P=3$ birim güç dökmek en sessiz üç kanalı ortak $\theta=1/\nu^\star\approx1.43$ seviyesine kadar doldurarak her birine $P_i^\star=\theta-N_i$ tahsis eder; tabanı $\theta$ üzerinde kalan iki hazne ise tamamlayıcı gevşekliğin gerektirdiği üzere hiç güç almaz.](../img/mdl-opt-water-filling.svg)

<!--en:f6a6baeb-->
Gölge fiyat önermesi $\nu^\star$ çarpanına doğrudan bir mühendislik anlamı kazandırır. $U$ maksimizasyonu $-U$ minimizasyonu olduğundan bütçeyi $P$ değerinden $P + v$ değerine gevşetmek $-U^\star$ değerini $-\nu^\star$ hızında değiştirir; dolayısıyla $\mathrm{d}U^\star / \mathrm{d}P = \nu^\star = 1/\theta$ olur: optimal çarpan, eklenen birim güç başına kazanılan fazladan iletişim hızıdır. Beş kanal için su doldurma tahsisini hesaplayalım ve bu gölge fiyat öngörüsünü $P \pm 10^{-4}$ noktalarındaki sonlu farklarla karşılaştıralım.

<!--en:41b0307d-->
Güç bütçesi makine hassasiyetinde karşılanır, üç etkin kanalın tamamı $\theta = (3 + 0.1 + 0.4 + 0.8)/3 \approx 1.4333$ ortak seviyesinde oturur ve $1.6$ ile $2.5$ seviyelerindeki gürültülü kanallar tam olarak dual olurluluğun gerektirdiği gibi kuru kalır. Üstelik $\nu^\star = 1/\theta = 0.697674$ çarpanı, yazdırılan altı basamağın tamamında $\mathrm{d}U^\star / \mathrm{d}P$ sonlu fark duyarlılığıyla eşleşir.

<!--en:9e5deb0e-->
### Açık Dualite Aralığı

<!--en:9c3ae3c3-->
Zayıf dualite her problem için geçerlidir, ancak güçlü dualite geçerli değildir. Tek boyutlu dışbükey olmayan bir örnek bu aralığı somutlaştırır. $\mathcal{D} = [0, 1]$ tanım kümesi üzerinde şu problemi ele alın:

<!--en:5b958b5c-->
$f(x) = -x^2$ dışbükey değil içbükey olduğundan problem dışbükey değildir. Olurlu küme $[0, \tfrac12]$ aralığıdır ve minimum sağ uç noktada, $p^\star = f(\tfrac12) = -\tfrac14$ değerinde oturur. :eqref:`eq_mdl-opt-dual-function` içindeki infimum $[0, 1]$ üzerinde alınsın diye $\mathcal{D} = [0, 1]$ kümesini katı bir tanım kümesi kısıtı olarak tutup yalnızca $g(x) \le 0$ kısıtını dualleştiriyoruz (zayıf dualite değişmeden geçerlidir). Herhangi bir $\lambda \ge 0$ için $\mathcal{L}(x, \lambda) = -x^2 + \lambda(x - \tfrac12)$ Lagrange fonksiyonu $x$ cinsinden içbükeydir; dolayısıyla $[0, 1]$ üzerindeki minimumuna iki uç noktadan birinde ulaşmak zorundadır: $\mathcal{L}(0, \lambda) = -\lambda/2$ veya $\mathcal{L}(1, \lambda) = \lambda/2 - 1$. Bu nedenle,

<!--en:8f787b2a-->
elde edilir ve bu fonksiyon garanti edildiği üzere parçalı doğrusal ve içbükeydir. İki doğru $\lambda^\star = 1$ noktasında kesişir ve burada $d^\star = -\tfrac12 < -\tfrac14 = p^\star$ bulunur: $\tfrac14$ büyüklüğünde kesin bir dualite aralığı vardır. Dışbükey olmayan bu dual eğriyi bölümün başındaki kırpma grafiğiyle karşılaştırmak için $q(\lambda)$ fonksiyonunu $p^\star$ ile birlikte çizelim.

<!--en:4f77df99-->
$p^\star$ değerine değmek üzere düzgün biçimde yükselen kırpma eğrisinin aksine bu çadır eğrisi primal optimumun tam bir çeyrek altında, $-\tfrac12$ değerinde tepe yapar. Katı olurlu bir noktanın kesinlikle var olduğuna dikkat edin: $x = \tfrac14$ noktası $g(\tfrac14) = -\tfrac14 < 0$ ile $\mathcal{D}$ kümesinin iç bölgesinde yer alır; dolayısıyla aralık Slater koşulunun sağlanmamasından değil, tamamen dışbükeylik eksikliğinden kaynaklanır. :numref:`fig_mdl-opt-primal-dual-gap` içindeki (b) paneline döndüğümüzde $\{(u, -(u + \tfrac12)^2) : u \in [-\tfrac12, \tfrac12]\}$ görüntü eğrisi aşağı doğru bükülür; bu yüzden $\mathcal{A}$ altındaki hiçbir destek doğrusu $(0, p^\star)$ noktasına ulaşamaz ve $-1$ eğimli en yüksek doğru yalnızca $-\tfrac12$ sınırını onaylar.

<!--en:95b911ce-->
İki açık güçlük geriye kalır. İlk olarak dışbükey olmayan bir problemde dual, optimumu alttan sınırlayabilir ama ona ulaşmak zorunda değildir. İkinci olarak bir eyer noktası var olduğunda bile $\mathbf{x}$ ve $\boldsymbol{\lambda}$ değişkenlerini eşzamanlı güncellemek yakınsamayabilir; bu durum minimaks eğitiminin temel bir güçlüğüdür. Bir derin ağın tamamını eğitmek dışbükey olmasa da yapı taşlarının pek çoğu (izdüşümler, kırpılmış güncellemeler, son katman uyumları ve dışbükey güven bölgesi alt problemleri) dışbükeydir ve bu bölümdeki her sonuç doğrudan bunlara uygulanır. Ne var ki şimdiye dek bu bölümdeki her türetim tam gerçel aritmetik varsaydı; bir sonraki bölümde yanıtı optimizasyon algoritmasının kendisi yerine sonlu kayan nokta hassasiyetinin belirlediği durumlarda neler olduğuna yöneliyoruz.

<!--en:30ac03ff-->
## Özet

<!--en:859aafdf-->
Herhangi bir kısıtlı optimizasyon problemi için $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{x} \in \mathcal{D}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$ Lagrange dual fonksiyonu içbükeydir ve $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^\star$ zayıf dualitesini sağlar; böylece her $\boldsymbol{\lambda} \succeq 0$ seçimi primal optimum üzerinde bir alt sınır onaylar. Primal problem dışbükey olduğunda ve Slater koşulunu (afin olmayan tüm eşitsizlikler için katı olurlu bir nokta) sağladığında güçlü dualite aralığı kapatır ($d^\star = p^\star$) ve ulaşılan primal-dual optimumlar Lagrange fonksiyonunun bir eyer noktasını oluşturur. Doğrusal kısıtlar için dual problem $q(\boldsymbol{\lambda}) = -f^*(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}$ dışbükey eşleniğine indirgenir ve log-sum-exp ile negatif entropi gibi eşlenik çiftlerini doğrudan dual formülasyonlara dönüştürür. Güçlü dualite altında optimal çarpanlar ($p^\star$ fonksiyonunun türevlenebilir olduğu her yerde $\lambda_i^\star = -\partial p^\star / \partial u_i$ ve $\nu_j^\star = -\partial p^\star / \partial v_j$) gölge fiyatlar gibi davranır; dışbükey kayıplarda ağırlık sönümünün neden bir norm kısıtıyla eşleştiğini, SVM çarpanlarının destek vektörleri dışında neden sıfırlandığını ve su doldurma çarpanı olan $1/\theta$ değerinin neden birim güç başına iletişim hızını ölçtüğünü açıklar. Dışbükeylik olmadığında ise $x \le \tfrac12$ kısıtı altında $[0, 1]$ üzerinde $-x^2$ minimizasyonunun gösterdiği gibi kesin bir dualite aralığı kalabilir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:3cb5eba8-->
1. **Eşlenik çiftleri.** Her bir eşleniği :eqref:`eq_mdl-opt-conjugate` tanımından hesaplayın.
    1. $\lambda > 0$ ile $f(\mathbf{x}) = \lambda\|\mathbf{x}\|_1$.
    1. $\mathbf{A} \succ 0$ ile $f(\mathbf{x}) = \tfrac12 \mathbf{x}^\top \mathbf{A} \mathbf{x}$. :eqref:`eq_mdl-opt-fenchel-young` Fenchel-Young eşitsizliği bu çift için ne söyler?
    1. $\mathbb{R}$ üzerindeki $f(t) = \log(1 + e^t)$ softplus fonksiyonu. Bir $t$ logit değerinin bir $p \in [0, 1]$ yumuşak etiketine karşı ikili çapraz entropisi $\log(1 + e^t) - pt$ ifadesidir. Fenchel-Young eşitsizliğini kullanarak bu ifadenin en az $H(p) = -p\log p - (1-p)\log(1-p)$ ikili entropisi kadar olduğunu ve eşitliğin tam olarak $t$ değerinin sigmoidi olan $p = 1/(1 + e^{-t})$ noktasında sağlandığını gösterin. Aradaki farkı bir KL ıraksaması olarak yazın.
    1. :numref:`subsec_mdl-recognizing-convexity` içindeki $\phi_0(x) = (x^2 - 1)^2$ çift çukurlu fonksiyonu (oradaki $\phi$ fonksiyonunun $x/2$ eğimi çıkarılmış hali) dışbükey değildir. Bunun $\phi_0^{**}$ dışbükey zarfını ve $\phi_0^{**} < \phi_0$ olduğu kümeyi bulun.

   *Boyd ve Vandenberghe, [Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/), Örnek 3.22 ve 3.26'dan uyarlanır.*
   :exlabel:`ex_mdl-convexity-conjugate-pairs`

<!--en:9843fc77-->
1. **Maksimum entropi ve sıcaklık.** Bir $\mathbf{p} \in \mathbb{R}^n$ olasılık vektörünün entropisi $H(\mathbf{p}) = -\sum_i p_i \log p_i$ ile verilir. Bu alıştırma softmax fonksiyonunu kısıt cephesinden türetir.
    1. $p_i \ge 0$ işaret kısıtlarını göz ardı ederek tek bir Lagrange çarpanıyla $\sum_i p_i = 1$ kısıtı altında $H$ fonksiyonunu maksimize edin. Tek durağan noktanın tekdüze dağılım olduğunu gösterin. İşaret kısıtlarını göz ardı etmek neden yanıtı değiştirmez?
    1. Hepsi birbirine eşit olmayan $s_1, \ldots, s_n$ puanlarını ve $\min_i s_i$ ile $\max_i s_i$ arasında kesin olarak yer alan bir $\bar s$ hedefini sabitleyin ve $\sum_i p_i s_i = \bar s$ kısıtını ekleyin. Maksimize edicinin, puan kısıtının çarpanınca belirlenen bir $\beta$ skaleri için $\mathbf{p} = \mathrm{softmax}(\beta\mathbf{s})$ olduğunu gösterin. $\mathrm{softmax}(\beta\mathbf{s})$ altındaki ortalama puanın $\beta$ ile kesin arttığını, dolayısıyla hedefi tam olarak tek bir $\beta$ değerinin karşıladığını gösterin.
    1. Maksimal entropi $H^\star(\bar s)$ olsun. $\mathrm{d}H^\star / \mathrm{d}\bar s = -\beta$ olduğunu, yani :numref:`subsec_mdl-closest-point` çarpanının $b$ kaymasını fiyatlandırması gibi bu çarpanın da puan kısıtını fiyatlandırdığını gösterin. Hangi $\bar s$ hedefleri için $\beta$ negatiftir? $\bar s$ değeri $\max_i s_i$ sınırına yaklaşırken $1/\beta$ softmax sıcaklığına ne olur?
   :exlabel:`ex_mdl-lagrangian-duality-max-entropy`

<!--en:86524813-->
1. **$\ell_1$ minimizasyonu için bir dual sertifika.** $m < n$ olmak üzere $\mathbf{A} \in \mathbb{R}^{m \times n}$ ile taban takibi problemi,

   $$\min_{\mathbf{x}}\; \|\mathbf{x}\|_1 \quad \textrm{subject to} \quad \mathbf{A}\mathbf{x} = \mathbf{b},$$

   eksik belirlenmiş bir doğrusal sistemin seyrek bir çözümünü seçer. Kısıtları afin olduğundan Slater koşulu yalnızca olurlu bir nokta gerektirir ve sistemin bir çözümü olduğu her durumda $d^\star = p^\star$ verir. $\|\cdot\|_1$ normunun eşleniği $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le 1\}$ kutusunun gösterge fonksiyonudur.
    1. :eqref:`eq_mdl-opt-dual-conjugate` ifadesinin eşitlik biçimini kullanarak $\boldsymbol{\nu}$ yerine $-\boldsymbol{\nu}$ koyduktan sonra dual problemin $\|\mathbf{A}^\top \boldsymbol{\nu}\|_\infty \le 1$ kısıtı altında $\max_{\boldsymbol{\nu}} \mathbf{b}^\top \boldsymbol{\nu}$ olduğunu gösterin.
    1. $\mathbf{A} = (1\;\; 2)$ ve $b = 2$ için her iki problemi elle çözün ve $d^\star = p^\star$ eşitliğini doğrulayın.
    1. $\mathbf{x}^\star$ ve $\boldsymbol{\nu}^\star$ optimal olsun. $|(\mathbf{A}^\top \boldsymbol{\nu}^\star)_i| < 1$ olan her yerde $x_i^\star = 0$ olduğunu ve $x_i^\star \neq 0$ olan her yerde $(\mathbf{A}^\top \boldsymbol{\nu}^\star)_i = \mathrm{sign}(x_i^\star)$ sağlandığını gösterin. $\mathbf{A}\mathbf{x} = \mathbf{b}$ koşulunu sağlayan bir aday $\mathbf{x}$ verilsin. Problemi çözmeden $\mathbf{x}$ adayının optimal olduğunu onaylamak için bir $\boldsymbol{\nu}$ vektörü hangi koşulları sağlamalıdır?

<!--en:0d13d622-->
1. **Destek vektörleri ve dual değer.** Kayma terimi katılmış :eqref:`eq_mdl-opt-svm-dual-folded` SVM duali için $\boldsymbol{\alpha}^\star$ optimal ve $\tilde{\mathbf{w}}^\star = \sum_i \alpha_i^\star y_i \tilde{\mathbf{x}}_i$ olsun.
    1. Ortant üzerindeki dual problemin KKT koşullarını yazarak $\sum_i \alpha_i^\star = \|\tilde{\mathbf{w}}^\star\|^2$ olduğunu gösterin. Buradan dual optimal değerin $\tfrac12 \|\tilde{\mathbf{w}}^\star\|^2$ primal değerine eşit olduğu sonucuna varın.
    1. $\alpha_j^\star = 0$ olan bir eğitim noktasını silmenin kalan çarpanları daha küçük problem için optimal bıraktığını ve $\tilde{\mathbf{w}}^\star$ vektörünü değiştirmediğini gösterin. Biri dışarıda doğrulamada $n$ noktanın her biri diğer $n - 1$ nokta üzerinde eğitilen SVM tarafından sınıflandırılır. Her optimal $\boldsymbol{\alpha}^\star$ için biri dışarıda hata oranının en fazla $\alpha_i^\star > 0$ olan noktaların kesri kadar olduğu sonucuna varın. Hangi optimal $\boldsymbol{\alpha}^\star$ en iyi sınırı verir?
    1. [code] SVM hücresindeki $\mathbf{Q}$ matrisinin kertesi $3$ değerindedir. $S$, $\alpha_i^\star > 0$ olan dört indisi ve $\mathbf{G}_S$ de `G` matrisinin karşılık gelen satırlarını göstersin. $\mathbf{G}_S^\top\mathbf{d} = \mathbf{0}$ sağlayan sıfırdan farklı bir $\mathbf{d} \in \mathbb{R}^4$ vektörü bulun ($\mathbf{G}_S^\top$ üzerinde `np.linalg.svd` kullanın) ve bir koordinat sıfıra ulaşana dek $\boldsymbol{\alpha}^\star_S + t\mathbf{d}$ vektörünü her iki yönde kaydırın. Her iki uç noktanın da dual olurlu olduğunu, $\tfrac{41}{98}$ dual değerini aldığını ve aynı $\tilde{\mathbf{w}}^\star$ vektörünü verdiğini doğrulayın. Her bir uç noktada marjı $1$ olan hangi noktanın çarpanı $\alpha_i = 0$ olur? Bu sonuç çarpanlara bakarak "destek vektörü" okumak hakkında ne söyler? (Uç noktaları $(0, 0.204, 0, 0, 0, 0.192, 0, 0.441)$ ve $(0.204, 0, 0, 0, 0, 0.273, 0, 0.359)$ olarak bulmalısınız.)
   :exlabel:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual`

<!--en:f06790ef-->
1. [code] **Gradyan iniş-çıkışı.** ● Primal-dual yöntemler ve GAN eğitimi, minimize eden değişkeni gradyan inişiyle ve maksimize eden değişkeni gradyan çıkışıyla aynı anda günceller.
    1. Eyer noktası orijin olan iki doğrusal $\min_x \max_y\, xy$ oyunu için $x \leftarrow x - \eta y$ ve $y \leftarrow y + \eta x$ eşzamanlı iniş-çıkış güncellemesini doğrusal bir dönüşüm olarak yazın. Her $\eta > 0$ için sıfırdan farklı her başlangıç noktasının eyer noktasından sarmal çizerek uzaklaştığını gösterin. $y$ güncellemesinin yeni $x$ değerini kullandığı dönüşümlü sürümün ise determinantı $1$ olan doğrusal bir dönüşüm olduğunu gösterin. $\eta < 2$ için bunun iterasyonları nasıl davranır?
    1. Burada $\mathbf{a} = (1, 2)$, $b = 1$ ve $\mathbf{x} = \mathbf{0}$, $\nu = 0$ başlangıcıyla :numref:`subsec_mdl-closest-point` içindeki en yakın nokta probleminin $\mathcal{L}(\mathbf{x}, \nu) = \tfrac12\mathbf{x}^\top \mathbf{x} + \nu(\mathbf{a}^\top \mathbf{x} - b)$ Lagrange fonksiyonu üzerinde eşzamanlı iniş-çıkış çalıştırın. İterasyonların $(\mathbf{x}^\star, \nu^\star)$ noktasına yakınsadığı adım büyüklüklerini bulun. Bunları güncellemenin $(\mathbf{a}^\top \mathbf{x} / \|\mathbf{a}\|, \nu)$ çifti ve $\mathbf{x}$ vektörünün $\mathbf{a}$ yönüne dik bileşenleri üzerindeki etkisinin özdeğerlerinden türetin.
    1. İki doğrusal oyunun amaç fonksiyonuna $0 < \epsilon \le 2$ ile $\tfrac{\epsilon}{2} x^2$ terimini ekleyin. Eşzamanlı iniş-çıkış şimdi hangi adım büyüklükleri için yakınsar? Bir önceki şıktaki Lagrange fonksiyonunun hangi terimi $\epsilon$ rolünü oynar?
   :exlabel:`ex_mdl-lagrangian-duality-descent-ascent`

<!--en:1194be41-->
1. [code] **Dışbükeylik olmadan ceza ve kısıt.** ● Dışbükey bir kayıp için :numref:`subsec_mdl-weight-decay-duality`, ağırlık sönümü ile norm kısıtının aynı çözümleri çizdiğini gösterir. Bunun yerine yerel minimumları $w = 1.16$ ve $w = 3.11$ yakınında bulunan dışbükey olmayan tek boyutlu $\ell(w) = (w - 1)^2 (w - 3)^2 - w$ kaybını ele alın.
    1. İnce bir $w$ ızgarası üzerinde logaritmik bir ızgaradaki $\lambda$ değerleri için $w_\lambda = \mathrm{argmin}_w\, \ell(w) + \tfrac\lambda2 w^2$ cezalı minimize edicilerini ve $r \in [0, 3.2]$ için $p^\star(r) = \min \{\ell(w) : w^2 \le r^2\}$ kısıtlı optimumunu hesaplayın. $(w_\lambda^2, \ell(w_\lambda))$ noktalarını $(r^2, p^\star(r))$ eğrisinin üzerine çizin. Hangi $r$ bütçeleri hiçbir zaman bir cezalı minimize edicinin $|w_\lambda|$ normuna eşit olmaz?
    1. $w_\lambda$ noktasının $\ell(w) + \tfrac\lambda2 w^2$ fonksiyonunu minimize etmesinin ancak ve ancak $(w_\lambda^2, \ell(w_\lambda))$ noktasından geçen $-\tfrac\lambda2$ eğimli doğrunun $\{(w^2, \ell(w)) : w \in \mathbb{R}\}$ kümesindeki her noktanın altında kalmasıyla mümkün olduğunu gösterin. Bunu ve :numref:`fig_mdl-opt-primal-dual-gap` içindeki destek doğrusu resmini kullanarak eksik bütçeleri açıklayın.
    1. Kısıtın etkin olduğu eksik aralıktan bir $r$ bütçesi seçin. Kısıt metindeki gibi $\tfrac12 w^2 \le \tfrac12 r^2$ biçiminde yazılmak üzere kısıtlı çözümün $\lambda$ KKT çarpanını hesaplayın ve bu $\lambda$ ile cezalı amaç fonksiyonunun daha düşük değer aldığı bir nokta bulun. Kısıtlı problemin $p^\star(r) - d^\star(r)$ dualite aralığını hesaplayın.
   :exlabel:`ex_mdl-lagrangian-duality-penalty-nonconvex`

<!--en:c7b7aec4-->
1. [extended] **Entropik optimal taşıma.** ●● $\mathbf{p} \in \mathbb{R}^n$ ve $\mathbf{r} \in \mathbb{R}^m$ olasılık vektörleri ile bir $\mathbf{C} \in \mathbb{R}^{n \times m}$ maliyet matrisi verildiğinde optimal taşıma, $\mathbf{p}$ kütlesini $\mathbf{r}$ kütlesine taşıyan en ucuz $\boldsymbol{\Gamma}$ planını bulur:

   $$\mathrm{OT} = \min_{\boldsymbol{\Gamma} \ge 0}\; \sum_{i,j} C_{ij} \Gamma_{ij} \quad \textrm{subject to} \quad \boldsymbol{\Gamma} \mathbf{1} = \mathbf{p}, \;\; \boldsymbol{\Gamma}^\top \mathbf{1} = \mathbf{r},$$

   Bu problem $nm$ değişkenli bir doğrusal programdır. Entropik düzenlileştirme :cite:`Cuturi.2013`, $\varepsilon > 0$ olmak üzere amaç fonksiyonuna $\varepsilon \sum_{i,j} \Gamma_{ij} (\log \Gamma_{ij} - 1)$ terimini ekler; düzenlileştirilmiş optimumu $\boldsymbol{\Gamma}_\varepsilon$ ile gösterelim. Sinkhorn iterasyonlarıyla elde edilen çözümü dağılımları karşılaştırmak için kullanılır :cite:`Peyre.Cuturi.2019`.
    1. Marjinal kısıtlar için $\boldsymbol{\phi}^\top (\mathbf{p} - \boldsymbol{\Gamma} \mathbf{1}) + \boldsymbol{\psi}^\top (\mathbf{r} - \boldsymbol{\Gamma}^\top \mathbf{1})$ terimleriyle Lagrange fonksiyonunu kurun. $K_{ij} = e^{-C_{ij} / \varepsilon}$, $u_i = e^{\phi_i / \varepsilon}$ ve $v_j = e^{\psi_j / \varepsilon}$ olmak üzere $\boldsymbol{\Gamma}_\varepsilon = \mathrm{diag}(\mathbf{u})\, \mathbf{K}\, \mathrm{diag}(\mathbf{v})$ olduğunu gösterin. $\Gamma_{ij} \ge 0$ işaret kısıtları neden Lagrange fonksiyonunun dışında bırakılabilir?
    1. Dual fonksiyonun

       $$q(\boldsymbol{\phi}, \boldsymbol{\psi}) = \mathbf{p}^\top \boldsymbol{\phi} + \mathbf{r}^\top \boldsymbol{\psi} - \varepsilon \sum_{i,j} e^{(\phi_i + \psi_j - C_{ij}) / \varepsilon},$$

       biçiminde olduğunu ve $\boldsymbol{\psi}$ sabitken bunu $\boldsymbol{\phi}$ üzerinde tam olarak maksimize etmenin eleman bazında $\mathbf{u} = \mathbf{p} / (\mathbf{K} \mathbf{v})$ Sinkhorn güncellemesini verdiğini gösterin. Buradan Sinkhorn algoritmasının içbükey bir fonksiyon üzerinde blok koordinat çıkışı olduğu ve dual değerinin hiçbir zaman azalmadığı sonucuna varın. Neden her dual değer $\mathrm{OT}$ üzerinde bir alt sınırdır?
    1. $H(\boldsymbol{\Gamma}) = -\sum_{i,j} \Gamma_{ij} \log \Gamma_{ij}$ olsun ve her olurlu planın $\max(H(\mathbf{p}), H(\mathbf{r})) \le H(\boldsymbol{\Gamma}) \le H(\mathbf{p}) + H(\mathbf{r})$ sağladığını kabul edin. $0 \le \sum_{i,j} C_{ij} (\boldsymbol{\Gamma}_\varepsilon)_{ij} - \mathrm{OT} \le \varepsilon \min(H(\mathbf{p}), H(\mathbf{r}))$ olduğunu gösterin.
    1. Maliyetler $[0, 1]$ aralığında yer alsın. float64 biçiminde $e^{-x}$ değeri $745$ civarının üzerindeki $x$ sayıları için sıfıra yuvarlanır. Hangi $\varepsilon$ değerleri için $\mathbf{K}$ matrisinin elemanları sıfırlanabilir ve bu durumda $\mathbf{u} = \mathbf{p} / (\mathbf{K}\mathbf{v})$ çarpımsal güncellemelerine ne olur? $\mathbf{K}$ ile çarpımlar yerine bir log-sum-exp kullanarak doğrudan $\boldsymbol{\phi}$ ve $\boldsymbol{\psi}$ değişkenlerini güncellemenin bu sorunu neden önlediğini açıklayın.
   :exlabel:`ex_mdl-lagrangian-duality-entropic-ot`

<!--en:35adf513-->
1. [code] **Ridge regresyonunun duali.** $\mathbf{A} \in \mathbb{R}^{n \times d}$ olmak üzere $\min_{\mathbf{w}}\tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|^2 + \tfrac\lambda2\|\mathbf{w}\|^2$ problemini, $\boldsymbol{\alpha} \in \mathbb{R}^n$ çarpanıyla $\mathbf{A}\mathbf{w} - \mathbf{b} - \mathbf{z} = \mathbf{0}$ kısıtı altında $\min_{\mathbf{w}, \mathbf{z}}\tfrac12\|\mathbf{z}\|^2 + \tfrac\lambda2\|\mathbf{w}\|^2$ olarak yazın.
    1. Lagrange fonksiyonunu $\mathbf{z}$ ve $\mathbf{w}$ üzerinde minimize ederek $\mathbf{z} = \boldsymbol{\alpha}$, $\mathbf{w} = -\mathbf{A}^\top\boldsymbol{\alpha}/\lambda$ ifadelerini ve $q(\boldsymbol{\alpha}) = -\tfrac12\|\boldsymbol{\alpha}\|^2 - \tfrac1{2\lambda}\boldsymbol{\alpha}^\top\mathbf{A}\mathbf{A}^\top\boldsymbol{\alpha} - \mathbf{b}^\top\boldsymbol{\alpha}$ dual fonksiyonunu elde edin. Güçlü dualite neden geçerlidir?
    1. $q$ fonksiyonunu maksimize ederek $\boldsymbol{\alpha}^\star = -\lambda(\mathbf{A}\mathbf{A}^\top + \lambda\mathbf{I})^{-1}\mathbf{b}$ ve $\mathbf{w}^\star = \mathbf{A}^\top(\mathbf{A}\mathbf{A}^\top + \lambda\mathbf{I})^{-1}\mathbf{b}$ ifadelerini bulun. Tıpkı SVM ağırlık vektörünün veri noktalarının bir kombinasyonu olması gibi çözümün neden $\mathbf{A}$ satırlarının bir kombinasyonu olduğunu ve verilerin neden yalnızca $\mathbf{A}\mathbf{A}^\top$ üzerinden girdiğini açıklayın.
    1. $n = 20$ örnek ve $d = 50$ öznitelik için $(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ primal çözümü ile dual formülün yaklaşık $10^{-14}$ hassasiyetle uyuştuğunu ve primal ile dual değerlerin çakıştığını sayısal olarak doğrulayın. $n \ll d$ iken hangi çözüm daha ucuzdur? $\mathbf{A}\mathbf{A}^\top$ çarpımını bir çekirdek matrisiyle değiştirmek ne sağlar?
   :exlabel:`ex_mdl-lagrangian-duality-ridge-dual`

<!--en:b81ac181-->
[Tartışmalar](https://d2l.discourse.group/t/36860)

<!--en:5c6046df-->
Dualite<br>**Lagrange dual fonksiyonu · zayıf ve güçlü dualite · Slater koşulu · gölge fiyatlar · Fenchel eşlenikleri · SVM ve su doldurma**

<!--en:540d09bf-->
::: {.slide title="Gradyan Sıfırdan Farklıyken Optimalliği Onaylama"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:0bb3660b-->
$\min_{\|\mathbf{x}\|_2 \le 1}\tfrac12\|\mathbf{x} - \mathbf{x}_0\|_2^2$ ($\mathbf{x}_0 = (3, 4)$) problemi için iteratif bir çözücünün $f(\mathbf{x}) = 8.01 \ge p^\star$ değeriyle olurlu $\mathbf{x} = (0.55, 0.835)$ noktasında durduğu varsayılsın:

<!--en:f701a7a6-->
- **Kısıtsız testler neden başarısız olur:** Kısıtlı $\mathbf{x}^\star = (0.6, 0.8)$ optimumunda $\nabla f(\mathbf{x}^\star) = (-2.4, -3.2) \neq \mathbf{0}$ olur.

<!--en:3e61db22-->
- **Dual alt sınır sertifikası:** Herhangi bir $\lambda \ge 0$ için disk üzerinde $\lambda g(\mathbf{x}) \le 0$ sağlandığından, $f(\mathbf{x}) + \lambda g(\mathbf{x})$ ifadesini tüm $\mathbb{R}^2$ üzerinde minimize etmek kesin bir $q(\lambda) \le p^\star$ alt sınırını onaylar.

<!--en:f595dfb0-->
::: {.slide title="Kısıtları Kısıtsız Alt Sınırlara Katma"}

<!--en:1ca48427-->
[Dual Problem]{.kicker}

<!--en:09442e20-->
Kırpma problemi ($f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$, $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$, $\|\mathbf{x}_0\|^2 = 25$) için herhangi bir $\lambda \ge 0$ sabitleyin:

<!--en:b0f4da25-->
- **Kapalı biçimli kısıtsız minimizasyon:** $\nabla_{\mathbf{x}}\mathcal{L}(\mathbf{x}, \lambda) = (\mathbf{x} - \mathbf{x}_0) + \lambda\mathbf{x} = \mathbf{0}$ eşitlemesi tek minimize edici olan $\mathbf{x}(\lambda) = \frac{\mathbf{x}_0}{1 + \lambda}$ noktasını verir.

<!--en:a6f7d250-->
- **$q(\lambda) = \mathcal{L}(\mathbf{x}(\lambda), \lambda)$ alt sınırının hesaplanması:**
  $$q(\lambda) = \frac{25}{2}\frac{\lambda^2}{(1+\lambda)^2} + \frac{\lambda}{2}\left(\frac{25}{(1+\lambda)^2} - 1\right) = \frac{25}{2}\frac{\lambda}{1 + \lambda} - \frac{\lambda}{2}$$

<!--en:396871de-->
- **En sıkı alt sınır:** $q'(\lambda) = \frac{25}{2(1+\lambda)^2} - \frac12 = 0$ eşitlemesi $\lambda^\star = 4$ değerini seçer; burada $q(4) = 10 - 2 = \mathbf{8 = p^\star}$ elde edilir ve $8.01$ değerinin optimuma $0.01$ yakınlıkta olduğu anında kanıtlanır.

<!--en:d8f6f97d-->
::: {.slide title="Birim Disk Üzerinde Dual Fonksiyonun Görselleştirilmesi"}

<!--en:1ca48427-2-->
[Dual Problem]{.kicker}

<!--en:ef3dec2e-->
Her $\lambda \ge 0$ geçerli bir $q(\lambda) \le p^\star = 8$ alt sınırı sağlar:

<!--en:b9addcaf-->
- $\lambda < 4$ için $\mathbf{x}(\lambda)$ diskin dışında kalır ($g > 0$).

<!--en:4a46c5ed-->
- $\lambda > 4$ için $\mathbf{x}(\lambda)$ diskin kesin iç bölgesine çekilir ($g < 0$).

<!--en:37b63ff7-->
- $\lambda^\star = 4$ noktasında $\mathbf{x}(4) = (0.6, 0.8)$ sınır çemberinin üzerine iner ($g = 0$).

<!--en:f521a4e5-->
::: {.slide title="Lagrange Dual Fonksiyonu Her Zaman İçbükeydir"}

<!--en:1ca48427-3-->
[Dual Problem]{.kicker}

<!--en:0187b497-->
**Lagrange dual fonksiyonu**, $\mathcal{L}$ fonksiyonunun $\mathbf{x} \in \mathcal{D}$ üzerindeki kısıtsız infimumudur:

<!--en:a91621ee-->
- **Evrensel içbükeylik:** Sabit her $\mathbf{x}$ için $\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$ ifadesi $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ cinsinden afindir. Afin doğruların noktasal infimumu her zaman içbükey olduğundan **primal problem dışbükey olmasa bile $q$ içbükeydir**.

<!--en:488fad6a-->
::: {.slide title="Zayıf Dualite ve Dualite Aralığı"}

<!--en:1ca48427-4-->
[Dual Problem]{.kicker}

<!--en:e15cea5a-->
İçbükey dual fonksiyonu dual olurlu çarpanlar ($\boldsymbol{\lambda} \succeq \mathbf{0}$) üzerinde maksimize etmek dışbükey **dual problemi** tanımlar:

<!--en:875372b1-->
- **Zayıf dualitenin iki satırlık ispatı ($d^\star \le p^\star$):** Primal olurlu herhangi bir $\mathbf{x}$ ($g_i(\mathbf{x}) \le 0, h_j(\mathbf{x}) = 0$) ve dual olurlu herhangi bir $(\boldsymbol{\lambda} \succeq \mathbf{0}, \boldsymbol{\nu})$ için her ceza terimi $\lambda_i g_i(\mathbf{x}) \le 0$ ve $\nu_j h_j(\mathbf{x}) = 0$ koşullarını sağlar:
  $$q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{z} \in \mathcal{D}}\mathcal{L}(\mathbf{z}, \boldsymbol{\lambda}, \boldsymbol{\nu}) \le \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f(\mathbf{x}) + \sum_{i=1}^m \lambda_i g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j h_j(\mathbf{x}) \le f(\mathbf{x})$$

<!--en:78108cda-->
- **Dualite aralığı ve durdurma sertifikaları:** Negatif olmayan $p^\star - d^\star \ge 0$ farkına **dualite aralığı** denir. Dual olurlu herhangi bir $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ çifti, primal olurlu herhangi bir $\mathbf{x}$ adayının altoptimalliğini $f(\mathbf{x}) - p^\star \le f(\mathbf{x}) - q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ üzerinden anında sınırlar.

<!--en:f79c54ae-->
::: {.slide title="Slater Koşulu ve Güçlü Dualite"}

<!--en:ba03859a-->
[Güçlü Dualite]{.kicker}

<!--en:e4ac947e-->
- **Slater koşulu ($\Rightarrow d^\star = p^\star$):** Primal problem dışbükeyse ($f, g_i$ dışbükey, $h_j$ afin) ve (afin olmayan $g_i$ için) $g_i(\bar{\mathbf{x}}) < 0$, (afin $g_i$ için) $g_i(\bar{\mathbf{x}}) \le 0$ ile $h_j(\bar{\mathbf{x}}) = 0$ koşullarını sağlayan bir $\bar{\mathbf{x}} \in \mathrm{relint}(\mathcal{D})$ noktası varsa **güçlü dualite sağlanır ($d^\star = p^\star$)** ve dual optimal $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ çarpanları vardır.

<!--en:7a1b5090-->
- **Afin kısayol:** Tüm eşitsizlikler doğrusal veya afin olduğunda (doğrusal programlar, SVM'ler) yalnızca olurluluk yeterlidir.

<!--en:142df958-->
::: {.slide title="Güçlü Dualitenin Destek Doğrusu Geometrisi"}

<!--en:ba03859a-2-->
[Güçlü Dualite]{.kicker}

<!--en:861c196b-->
Tek bir $g(\mathbf{x}) \le 0$ eşitsizliği için ulaşılabilir kısıt ve amaç değerlerinin epigraf kümesi oluşturulur:

<!--en:6a1a37d9-->
- **$p^\star$ ve $q(\lambda)$ değerlerinin görselleştirilmesi:** $p^\star$, $\mathcal{A}$ kümesinin $u = 0$ dikey ekseni üzerindeki en düşük $t$ yüksekliğidir. $q(\lambda) = \inf_{(u,t)\in\mathcal{A}}(t + \lambda u)$ hesabı, $-\lambda$ eğimli bir doğruyu $\mathcal{A}$ kümesini destekleyene dek alttan yukarı iter; bu doğrunun $u = 0$ eksenini kestiği nokta $q(\lambda)$ değeridir.

<!--en:40b4247a-->
- **Dışbükeylik ve Slater koşulu neden çalışır:** Dışbükeylik $\mathcal{A}$ kümesini dışbükey yaparak $(0, p^\star)$ noktasında bir destek doğrusunun varlığını sağlar; $u = g(\bar{\mathbf{x}}) < 0$ Slater noktası ise bu doğrunun dikey olmasını engeller.

<!--en:0bc188e7-->
::: {.slide title="Eyer Noktaları ve Min–Maks Sıra Değiştirilebilirliği"}

<!--en:ba03859a-3-->
[Güçlü Dualite]{.kicker}

<!--en:ef6d22c8-->
Primal ve dual optimumlar, $\mathcal{L}$ üzerindeki bir min–maks oyununun iki farklı sırasıdır:

<!--en:11695b42-->
- **Eyer noktası eşdeğerliği:** Ulaşılan optimumlarla $d^\star = p^\star$ eşitliği, ancak ve ancak $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ bir eyer noktası olduğunda ($\mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu}) \le \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) \le \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$) geçerlidir.

<!--en:369a91ec-->
- **KKT zorunluluğu:** $\mathbf{x}$ üzerinde minimize etmek $\nabla_{\mathbf{x}}\mathcal{L} = \mathbf{0}$ verir ve $d^\star = p^\star$ eşitliği $\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$ koşulunu zorunlu kılar.

<!--en:ed1deffa-->
::: {.slide title="Derin Öğrenmede Min–Maks Oyunları: GAN'lar ve Dayanıklılık"}

<!--en:ba03859a-4-->
[Güçlü Dualite]{.kicker}

<!--en:5ccc136e-->
- **Primal geri kazanım ve boyut indirgeme:** $f$ katı dışbükey olduğunda $\mathbf{x}^\star = \mathrm{argmin}_{\mathbf{x}}\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$, $n$ değişkenli dualden primal çözümü geri kazanır (örneğin $n \ll d$ iken çekirdekli SVM'ler).

<!--en:d5426d44-->
- **GAN ve çekişmeli eğitimde dönel kararsızlık:** İki doğrusal $\min_x\max_y xy$ oyununda eşzamanlı gradyan iniş-çıkışı her adımda yarıçapı $\sqrt{1 + \eta^2} > 1$ ile çarpar ve ekstragradyan ya da sönümleme ile dengelenmedikçe dışarı doğru sarmal çizer.

<!--en:55b6a930-->
::: {.slide title="Gölge Fiyatlar Olarak Lagrange Çarpanları"}

<!--en:cdaeec6a-->
[Duyarlılık ve Fiyatlar]{.kicker}

<!--en:50ad3a7f-->
Kısıtları $g_i(\mathbf{x}) \le u_i$ ve $h_j(\mathbf{x}) = v_j$ biçiminde gevşetilirse optimal değer ne kadar iyileşir? Bozulmuş optimal değer $p^\star(\mathbf{u}, \mathbf{v})$ ile gösterilir:

<!--en:028e0d65-->
- **Küresel duyarlılık alt sınırı:** $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ dual optimumuyla güçlü dualite altında $(\mathbf{u}, \mathbf{v})$ için olurlu her $\mathbf{x}$ noktası şu eşitsizliği sağlar:
  $$p^\star(\mathbf{0}, \mathbf{0}) = q(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) \le f(\mathbf{x}) + \sum_{i=1}^m \lambda_i^\star g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j^\star h_j(\mathbf{x}) \le f(\mathbf{x}) + \boldsymbol{\lambda}^{\star\top}\mathbf{u} + \boldsymbol{\nu}^{\star\top}\mathbf{v}$$
  Bozulmuş problem için olurlu $\mathbf{x}$ üzerinden infimum almak şu sınırı verir:
  $$p^\star(\mathbf{u}, \mathbf{v}) \ge p^\star(\mathbf{0}, \mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u} - \boldsymbol{\nu}^{\star\top}\mathbf{v}$$

<!--en:2ee71d49-->
- **Diferansiyel gölge fiyat:** $p^\star(\mathbf{u}, \mathbf{v})$ fonksiyonunun $(\mathbf{0}, \mathbf{0})$ noktasında türevlenebilir olduğu her yerde,
  $$\lambda_i^\star = -\frac{\partial p^\star}{\partial u_i}(\mathbf{0}, \mathbf{0}), \qquad \nu_j^\star = -\frac{\partial p^\star}{\partial v_j}(\mathbf{0}, \mathbf{0})$$

<!--en:da50e5fc-->
::: {.slide title="Ağırlık Sönümü ile Norm Bütçelerinin Eşdeğerliği"}

<!--en:cdaeec6a-2-->
[Duyarlılık ve Fiyatlar]{.kicker}

<!--en:75e10d57-->
Dışbükey $\ell(\mathbf{w})$ için bir $\ell_2$ cezası eklemek, çözüm yolu bakımından ağırlıkları bir norm yuvarıyla kısıtlamaya eşdeğerdir:

<!--en:17c7c1c0-->
- **Özdeş KKT durağanlığı:** Her iki problem de $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$ denklemini paylaşır.

<!--en:99d55019-->
- **Bire bir ve örten eşleşme:** Cezalı minimize edici $\mathbf{w}_\lambda$, $r = \|\mathbf{w}_\lambda\|_2$ yarıçaplı yuvar problemini çözer ve yuvar çarpanı $\lambda^\star = -\partial p^\star/\partial(\tfrac12 r^2)$ bağıntısını sağlar.

<!--en:18ad2d61-->
::: {.slide title="Sayısal Doğrulama: Ceza ve Yuvar İzdüşümü"}

<!--en:cdaeec6a-3-->
[Duyarlılık ve Fiyatlar]{.kicker}

<!--en:754fc022-->
Dışbükey $\ell(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|_2^2$ ($30 \times 5$) en küçük kareler kaybı üzerinde $\lambda \in \{0.1, 1.0, 10.0\}$ için cezalı ridge problemi kapalı biçimde çözülür, $r = \|\mathbf{w}_\lambda\|_2$ seçilir ve $r$-yuvarı üzerinde izdüşümlü gradyan inişi çalıştırılır:

<!--en:2c96b715-->
- Norm yuvarı üzerindeki izdüşümlü gradyan inişi $\mathbf{w}_\lambda$ cezalı çözümünü makine hassasiyetinde ($10^{-16}$) geri kazanır ve $-\mathbf{w}^\top\nabla\ell(\mathbf{w})/r^2$ ifadesinden bulunan çarpan altı ondalık basamağın tamamında $\lambda$ ile eşleşir.

<!--en:96041f54-->
::: {.slide title="Fenchel Dışbükey Eşleniği: Destek Doğruları"}

<!--en:d2ab5ffe-->
[Dışbükey Eşlenikler]{.kicker}

<!--en:65a75c17-->
**Dışbükey eşlenik** (veya Fenchel eşleniği) $f^*(\mathbf{y})$, bir $f(\mathbf{x})$ fonksiyonunu $\mathbf{y}$ eğimli destek hiperdüzlemlerinin eksen kesimleri aracılığıyla kodlar:

<!--en:28214bb8-->
- **Her zaman dışbükeylik ve çift eşlenik:** $f^*$, $\mathbf{y}$ değişkeninin afin fonksiyonlarının noktasal supremumudur; dolayısıyla her zaman dışbükeydir. $f$ öz, kapalı ve dışbükeyse $f^{**} = f$ sağlanır.

<!--en:dd0b2ccc-->
- **Fenchel–Young eşitsizliği ($\forall\,\mathbf{x}, \mathbf{y}$):**
  $$\mathbf{y}^\top\mathbf{x} \le f(\mathbf{x}) + f^*(\mathbf{y})$$
  Dışbükey ve türevlenebilir $f$ için eşitlik ancak ve ancak $\mathbf{y} = \nabla f(\mathbf{x})$ olduğunda geçerlidir.

<!--en:6e5df341-->
::: {.slide title="Dört Temel Fenchel Eşlenik Çifti"}

<!--en:d2ab5ffe-2-->
[Dışbükey Eşlenikler]{.kicker}

<!--en:1847b3ff-->
- **Kuadratikler:** $\tfrac12\|\mathbf{x}\|_2^2$ öz-eşleniktir ($\tfrac12\|\mathbf{y}\|_2^2$) ve ($\mathbf{A} \succ \mathbf{0}$ için) $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ fonksiyonunun eşleniği $\tfrac12\mathbf{y}^\top\mathbf{A}^{-1}\mathbf{y}$ olur.

<!--en:7af9ec43-->
- **Üstel $\leftrightarrow$ entropi:** $f(x) = e^x$ fonksiyonunun eşleniği $y > 0$ için $f^*(y) = y\log y - y$ olur ($x^\star = \log y$ noktasında ulaşılır).

<!--en:149fc90c-->
- **$\ell_1$ cezası $\leftrightarrow$ $\ell_\infty$ kutusu:** $f(\mathbf{x}) = \lambda\|\mathbf{x}\|_1$ fonksiyonunun eşleniği $I_{\{\|\mathbf{y}\|_\infty \le \lambda\}}(\mathbf{y})$ gösterge fonksiyonudur.

<!--en:775bb9c9-->
::: {.slide title="Doğrusal Kısıtlı Problemlerin Tek Satırlık Dualleri"}

<!--en:d2ab5ffe-3-->
[Dışbükey Eşlenikler]{.kicker}

<!--en:61bf9ddb-->
$\mathbf{A}\mathbf{x} \preceq \mathbf{b}$ (veya $\mathbf{A}\mathbf{x} = \mathbf{b}$) kısıtı altında herhangi bir doğrusal kısıtlı $\min_{\mathbf{x}} f(\mathbf{x})$ problemi için $q(\boldsymbol{\lambda})$ dual fonksiyonu doğrudan $f^*$ Fenchel eşleniğine indirgenir:

<!--en:8760bba9-->
- **Çözümlü örnek (yarı düzlemde en yakın nokta):** $\mathbf{a} = (1, 2)$ ($\|\mathbf{a}\|^2 = 5$) ve $b = -1$ ile $\mathbf{a}^\top\mathbf{x} \le b$ kısıtı altında $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|_2^2$ fonksiyonunu minimize edin.

<!--en:8f97ead0-->
- **$f^*(\mathbf{y}) = \tfrac12\|\mathbf{y}\|_2^2$ üzerinden tek satırlık dual:**
  $$q(\lambda) = -f^*(-\lambda\mathbf{a}) - b\lambda = -\tfrac12\lambda^2\|\mathbf{a}\|_2^2 - b\lambda = \lambda - \tfrac52\lambda^2 \quad (\lambda \ge 0)$$

<!--en:742ac6eb-->
- $q'(\lambda) = 1 - 5\lambda = 0$ eşitlemek $\lambda^\star = \tfrac15$, $d^\star = p^\star = \tfrac{1}{10}$ ve $\mathbf{x}^\star = -\lambda^\star\mathbf{a} = (-0.2, -0.4)$ primal optimumunu verir.

<!--en:f59a4c1d-->
::: {.slide title="Log-Sum-Exp ve Negatif Shannon Entropisi"}

<!--en:d2ab5ffe-4-->
[Dışbükey Eşlenikler]{.kicker}

<!--en:c9be4cad-->
$\mathrm{lse}(\mathbf{x}) = \log\sum_{i=1}^n e^{x_i}$ fonksiyonunun Fenchel eşleniği, $\Delta$ olasılık simpleksi üzerindeki negatif Shannon entropisidir:

<!--en:fd0dbf9d-->
- **Çift eşlenik varyasyonel yasası ($\mathrm{lse}^{**} = \mathrm{lse}$):** $\mathrm{lse}(\mathbf{x}) = \max_{\mathbf{p} \in \Delta}(\mathbf{p}^\top\mathbf{x} + H(\mathbf{p}))$ olup maksimuma tek olarak $\mathbf{p}^\star = \mathrm{softmax}(\mathbf{x})$ noktasında ulaşılır.

<!--en:8ef88646-->
::: {.slide title="Destek Vektör Makinesi (SVM) Dualinin Türetilmesi"}

<!--en:158c57bf-->
[Çözümlü Dualler: SVM]{.kicker}

<!--en:f2f8fe4e-->
$y_i \in \{\pm 1\}$ etiketli doğrusal ayrılabilir $\{(\mathbf{x}_i, y_i)\}_{i=1}^n$ verileri için katı marjlı SVM, aşağıdaki dışbükey kuadratik programı çözerek $2/\|\mathbf{w}\|_2$ geometrik marjını maksimize eder:

<!--en:57672f7c-->
- **Lagrange fonksiyonunu oluşturma ve minimize etme ($\alpha_i \ge 0$):**
  $$\mathcal{L}(\mathbf{w}, b, \boldsymbol{\alpha}) = \tfrac12\|\mathbf{w}\|_2^2 + \sum_{i=1}^n \alpha_i\big(1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)\big)$$
  1. **$b$ üzerinden minimize etme:** $\partial_b\mathcal{L} = -\sum_{i=1}^n \alpha_i y_i = 0$ (aksi halde $\inf_b \mathcal{L} = -\infty$).
  2. **$\mathbf{w}$ üzerinden minimize etme:** $\nabla_{\mathbf{w}}\mathcal{L} = \mathbf{w} - \sum_{i=1}^n \alpha_i y_i \mathbf{x}_i = \mathbf{0} \implies \mathbf{w}^\star = \sum_{i=1}^n \alpha_i^\star y_i \mathbf{x}_i$.

<!--en:c1d32d3d-->
::: {.slide title="Destek Vektörleri ve Çekirdek Hilesi"}

<!--en:158c57bf-2-->
[Çözümlü Dualler: SVM]{.kicker}

<!--en:3b063b7b-->
$\mathbf{w}^\star = \sum_i \alpha_i^\star y_i \mathbf{x}_i$ ve $\sum_i \alpha_i y_i = 0$ bağıntılarını $\mathcal{L}$ içine yerleştirmek **SVM dualini** verir:

<!--en:3d50d0bf-->
- **Destek vektörü seyrekliği:** Tamamlayıcı gevşeklik gereğince yalnızca $y_i(\mathbf{w}^{\star\top}\mathbf{x}_i + b^\star) = 1$ marjı üzerindeki etkin noktalar için $\alpha_i^\star > 0$ olur.

<!--en:f780dc02-->
- **Çekirdek hilesi:** Eğitim ve öngörü $\mathbf{x}_i$ girdilerine yalnızca $\mathbf{x}_i^\top\mathbf{x}_j \mapsto k(\mathbf{x}_i, \mathbf{x}_j)$ iç çarpımları üzerinden bağlıdır.

<!--en:3207b5fb-->
::: {.slide title="İzdüşümlü Gradyan Çıkışıyla SVM Dualinin Çözümü"}

<!--en:158c57bf-3-->
[Çözümlü Dualler: SVM]{.kicker}

<!--en:0ed65246-->
$\tilde{\mathbf{x}}_i = (\mathbf{x}_i, 1)$ ile $b$ kayma terimini $\tilde{\mathbf{w}} = (\mathbf{w}, b)$ içine katmak, duali negatif olmayan ortant üzerinde izdüşümlü gradyan çıkışıyla çözülen $\max_{\boldsymbol{\alpha} \succeq \mathbf{0}}\big(\mathbf{1}^\top\boldsymbol{\alpha} - \tfrac12\boldsymbol{\alpha}^\top\mathbf{Q}\boldsymbol{\alpha}\big)$ problemine dönüştürür:

<!--en:b00c4e70-->
- Pozitif $4$ çarpanın tamamı $1.0000$ marjında oturur ve $10^{-16}$ aralıkla $p^\star = d^\star = 41/98 \approx 0.418367$ elde edilir.

<!--en:c10b61ee-->
::: {.slide title="Kanallar Arasında Su Doldurma Güç Tahsisi"}

<!--en:bc8a5ac0-->
[Çözümlü Dualler: Su Doldurma]{.kicker}

<!--en:c11bcb6d-->
Toplam Shannon kapasitesini maksimize etmek üzere toplam $P > 0$ gücünü $N_i > 0$ gürültü tabanlı $n$ kanal arasında bölüştürün:

<!--en:c63d1530-->
- **KKT durağanlığı:** $\sum_i P_i = P$ üzerinde $\nu$ çarpanı ve $-P_i \le 0$ üzerinde $\lambda_i \ge 0$ çarpanlarıyla ($\lambda_i P_i = 0$) durağanlık $\frac{1}{N_i + P_i} = \nu - \lambda_i$ koşulunu gerektirir.

<!--en:d9cce500-->
- **Birörnek su seviyesi $\theta = 1/\nu^\star$:** Etkin kanallar $\theta$ seviyesine kadar dolar ($P_i^\star = \max(\theta - N_i,\, 0)$) ve burada $\theta$ şu denklemi çözer:
  $$\sum_{i=1}^n \max(\theta - N_i,\, 0) = P$$

<!--en:142662f4-->
::: {.slide title="Su Doldurma Çözümünün ve Gölge Fiyatının Doğrulanması"}

<!--en:bc8a5ac0-2-->
[Çözümlü Dualler: Su Doldurma]{.kicker}

<!--en:325c41bb-->
$\mathbf{N} = (0.1, 0.4, 0.8, 1.6, 2.5)$ gürültü tabanları ve $P = 3.0$ toplam bütçesiyle ikiye bölme yöntemi $\theta$ su seviyesini bulur ve $\nu^\star = 1/\theta$ Lagrange çarpanının $\mathrm{d}U^\star / \mathrm{d}P$ marjinal kapasitesine eşit olduğunu doğrular:

<!--en:3292990f-->
- En sessiz üç kanal $N_i + P_i^\star = \theta = 1.433333$ seviyesine kadar dolar, iki gürültülü kanal ($N_i > \theta$) kuru kalır ($P_4^\star = P_5^\star = 0$) ve $\nu^\star = 1/\theta = 0.697674$ değeri $\mathrm{d}U^\star/\mathrm{d}P$ türeviyle altı basamakta eşleşir.

<!--en:23951907-->
::: {.slide title="Güçlü Dualite Sağlanmadığında: Açık Dualite Aralığı"}

<!--en:87f9b99b-->
[Dışbükey Olmayan Dualite]{.kicker}

<!--en:70c8d4fc-->
Güçlü dualite için dışbükeyliğin neden gerekli olduğunu görmek amacıyla $g(x) = x - \tfrac12 \le 0$ kısıtı altında $\mathcal{D} = [0, 1]$ üzerinde *içbükey* $f(x) = -x^2$ amaç fonksiyonunu minimize edin ($p^\star = f(\tfrac12) = -\tfrac14$):

<!--en:e61145f4-->
- $x = 1/4$ katı olurlu olsa bile ($g(1/4) = -1/4 < 0$) dışbükey olmama durumu $p^\star - d^\star = 1/4$ büyüklüğünde kesin bir dualite aralığı bırakır.

<!--en:72a18dda-->
::: {.slide title="Kavram Kontrolü: Dual Sınırlar, Fiyatlar ve Su Seviyeleri"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:aad51b96-->
Dual sertifikalar, gölge fiyatlar ve su doldurma konularındaki anlayışınızı sınayın:

<!--en:24bd50c0-->
1. Disk kırpma probleminde ($p^\star = 8$) bir çözücü $f(\mathbf{x}) = 8.01$ değerli olurlu bir noktada duruyor. $\lambda^\star = 4$ değerini bulmadan, optimize edilmemiş $\lambda = 3$ çarpanı ($q(3) = 7.875$) hangi altoptimallik sınırını onaylar?

<!--en:fa0e6d78-->
2. $(3, 4)$ noktasını birim diske ($\tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$) kırpma probleminin optimal değeri $p^\star(0) = 8$ ve optimal çarpanı $\lambda^\star = 4$ değerindedir. Kısıtı $u = \tfrac12$ kadar gevşetirsek (diski $r = \sqrt{2}$ yarıçapına büyütürsek) gölge fiyat $p^\star(\tfrac12)$ üzerinde hangi alt sınırı garanti eder ve bu sınır gerçek $p^\star(\tfrac12)$ değeriyle nasıl karşılaştırılır?

<!--en:4a34f4e3-->
3. $(0.1, 0.4, 0.8, 1.6, 2.5)$ gürültü tabanlı su doldurma probleminde $P = 3$ için tam $\theta = 1.433333$ su seviyesini elle nasıl hesapladık?

<!--en:e41de942-->
**Yanıtlar:** **(1)** Zayıf dualite $p^\star \ge q(3) = 7.875$ garantisini vererek anında $f(\mathbf{x}) - p^\star \le 8.01 - 7.875 = \mathbf{0.135}$ sınırını onaylar. **(2)** Küresel duyarlılık sınırı $p^\star(\tfrac12) \ge p^\star(0) - \lambda^\star u = 8 - 4(\tfrac12) = \mathbf{6.00}$ garantisini verir. Tam yeni optimum $\tfrac12(5 - \sqrt{2})^2 \approx \mathbf{6.43} > 6.00$ olur. **(3)** En sessiz $3$ kanalın etkin olduğunu tahmin ederek $\sum_{i=1}^3(\theta - N_i) = 3\theta - (0.1 + 0.4 + 0.8) = 3 \implies 3\theta = 4.3 \implies \theta = \mathbf{4.3/3 \approx 1.4333}$ buluruz; $0.8 < 1.4333 < 1.6$ sağlandığından bu tahmin tutarlıdır.

<!--en:2c677b90-->
::: {.slide title="Özet: Lagrange Dualitesi ve Eşlenikler"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:ac4e390e-->
| Kavram / Teorem | Matematiksel İfade | Gereken Hipotezler | Pratik Önemi |

<!--en:3f9e48a0-->
| **Lagrange duali $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$** | $\inf_{\mathbf{x} \in \mathcal{D}}\big(f(\mathbf{x}) + \sum_i \lambda_i g_i(\mathbf{x}) + \sum_j \nu_j h_j(\mathbf{x})\big)$ | Yok | Dışbükey olmayan primal için bile $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ cinsinden her zaman içbükey |

<!--en:8503bd9b-->
| **Zayıf dualite** | $d^\star = \sup_{\boldsymbol{\lambda} \succeq \mathbf{0}, \boldsymbol{\nu}} q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^\star$ | Yok | Dual olurlu her $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ çifti $p^\star$ için bir alt sınır onaylar |

<!--en:32eadba3-->
| **Güçlü dualite (Slater)** | $d^\star = p^\star$ ve $\mathcal{L}$ eyer noktası | Dışbükey primal + katı iç $\bar{\mathbf{x}}$ | Sıfır dualite aralığı; KKT koşulları zorunlu ve yeterli |

<!--en:f2c8c8ba-->
| **Gölge fiyatlar** | $p^\star(\mathbf{u}, \mathbf{v}) \ge p^\star(\mathbf{0}, \mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u} - \boldsymbol{\nu}^{\star\top}\mathbf{v}$ | Güçlü dualite ($d^\star = p^\star$) | $\lambda_i^\star = -\partial p^\star/\partial u_i$; ağırlık sönümünü norm bütçesine eşitler |

<!--en:25c79312-->
| **Fenchel eşleniği $f^*(\mathbf{y})$** | $\sup_{\mathbf{x}}(\mathbf{y}^\top\mathbf{x} - f(\mathbf{x}))$; $\mathbf{y}^\top\mathbf{x} \le f(\mathbf{x}) + f^*(\mathbf{y})$ | Öz, kapalı, dışbükey ise $f^{**} = f$ | Doğrusal kısıtlı dual $-f^*(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}$ olur; $\mathrm{lse}^* = -H$ |
