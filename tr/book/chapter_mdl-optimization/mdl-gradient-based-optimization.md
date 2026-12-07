<!--en:df8214b0-->
# Gradyan İnişi ve Eğrilik

<!--en:384ebabe-->
Uygulamada bir öğrenme oranı çoğunlukla deneme yanılmayla seçilir: bir değer belirler, kaybı izler ve eğitim patlarsa bu değeri düşürürüz. Her adım kayıp gradyanının ters yönünde ilerlediği için yönü gradyan sabitler, öğrenme oranı ise yalnızca mesafeyi belirler. Ne var ki kötü seçilmiş bir mesafe eğitimi ya katlanılmaz derecede yavaş ya da kararsız hale getirir. Gradyan yönündeki bir adıma ne kadar uzağa dek güvenebiliriz ve bu sınır bizi kaç iterasyona mecbur bırakır?

<!--en:3cda0bea-->
Yalnızca iki değişkenli bir fonksiyon bile zorluğu açıkça ortaya koyar. $y$ boyunca $x$ yönüne göre on kat daha dik bükülen $f(x, y) = \tfrac12(x^2 + 10\,y^2)$ eliptik çanağını ele alalım ve $f = 7$, $\nabla f = (2, 10)$ olan $(2, 1)$ noktasından başlayalım. Gradyanın tersi yönünde $\eta$ büyüklüğünde bir adım atmak bizi $(2 - 2\eta,\, 1 - 10\eta)$ noktasına taşır. $\eta = 0.01$ ile kayıp neredeyse hiç kıpırdamaz ve $6.01$ değerine iner. $\eta = 0.1$ ile keskin biçimde $1.62$ değerine düşer. $\eta = 0.25$ ile ise $12.4$ değerine *yükselir*. Bu adımların her biri yokuş aşağı bakıyordu; değişen yalnızca adım uzunluğuydu.

<!--en:ab4f8d17-->
Suçlu eğriliktir. Dik $y$ ekseni boyunca güvenli kalacak kadar kısa bir adım, düz $x$ ekseni boyunca sürünerek ilerler. En iyi sabit öğrenme oranı bile hatayı $10^6$ çarpanıyla küçültmek (altı basamak doğruluk kazanmak) için $69$ iterasyona ihtiyaç duyar. Eğrilik oranını $1000$ düzeyine çıkardığınızda, yani bölüm boyunca süregelen $\tfrac12(x_1^2 + 1000\,x_2^2)$ örneğimize geçtiğinizde gradyan inişi $6{,}908$ adıma gereksinim duyar. Momentum eklemek bu sayıyı $315$ adıma indirir. Hesse matrisi $\mathrm{diag}(1, 10)$ sayesinde her sayının kolayca doğrulanabildiği daha yumuşak çanak üzerinde hesapları elle yapacak ve daha dik olan süregelen örnek için karşılık gelen adım sayılarını aktaracağız.

<!--en:8bf0f06f-->
Analizi üç aşamada kuruyoruz. İlk olarak, :numref:`sec_mdl-multivariable_calculus` içindeki yerel doğrusal yaklaşıklamayı sonlu adımlar üzerinde bir garantiye dönüştürmek üzere düzgünlük kavramını biçimselleştiriyor ve :eqref:`eq_mdl-opt-descent-lemma` iniş lemmasını elde ediyoruz. Ardından gradyan inişini kuadratik fonksiyonlar üzerinde tam olarak çözüyoruz; burada eğriliklerin oranı koşul sayısı olarak ortaya çıkar ve :eqref:`eq_mdl-opt-optimal-step` optimal adımını belirler. Son olarak momentumu tanıtıyor ve :eqref:`eq_mdl-opt-hb-rate` ile verilen $\sqrt\kappa$ yakınsama yasasını türetiyoruz. Bu bölüm boyunca yöntemlerimiz eğriliği modellemeden yalnızca ona uyum sağlar; Newton yöntemi gibi eğriliği doğrudan modelleyen yöntemler :numref:`sec_mdl-curvature-methods` içinde ele alınır. Ayrıca burada tam gradyanlar varsayıyor ve mini yığın eğitiminin gürültülü gradyanlarını :numref:`sec_mdl-stochastic-gradient-methods` kapsamına bırakıyoruz. Aşağıdaki tüm kodlar yalın NumPy ile yazılır; böylece her güncelleme doğrudan kendi denklemiyle karşılaştırılarak okunabilir.

<!--en:7ad2277a-->
## İniş Yönleri ve Düzgünlük

<!--en:c6f64149-->
Her gradyan adımı iki soruyu yanıtlar: hangi yöne gidilmeli ve ne kadar ilerlenmeli? İlk sorunun yanıtı birinci mertebe Taylor açılımından doğrudan çıkar. İkinci soru ise gradyanın kendisinin ne kadar hızlı değişebileceğini bilmeyi gerektirir; bu varsayım yerel doğrusal yaklaşıklamayı sonlu uzunluktaki adımlar için bir garantiye dönüştürür.

<!--en:2badfefb-->
### En Dik Yön

<!--en:ffdb048f-->
Açılış örneğimizde başka bir yönün daha iyi olup olmayacağını sormadan doğrudan $-\nabla f$ boyunca adım attık. Negatif gradyanın neden doğal seçim olduğunu görmek için $f : \mathbb{R}^d \to \mathbb{R}$ fonksiyonunu birinci mertebeye kadar açalım. Bir $\mathbf{d}$ yönü boyunca $\eta > 0$ büyüklüğündeki küçük bir adım fonksiyon değerini şu kadar değiştirir:

<!--en:085324e4-->
Birinci mertebede değişim yalnızca $\eta$ ile $\nabla f(\mathbf{x})^\top \mathbf{d}$ yönlü türevinin çarpımıdır. $\nabla f(\mathbf{x})^\top \mathbf{d} < 0$ olduğu her durumda $\mathbf{d}$ vektörüne $\mathbf{x}$ noktasında bir **iniş yönü** deriz.

<!--en:f16c6ba1-->
**Önerme (iniş yönleri ve en dik olanı).** *$f$ fonksiyonu $\nabla f(\mathbf{x}) \neq \mathbf{0}$ olmak üzere $\mathbf{x}$ noktasında türevlenebilir olsun.*

<!--en:f51e7d57-->
1. *$\nabla f(\mathbf{x})^\top \mathbf{d} < 0$ ise yeterince küçük her $\eta > 0$ için $f(\mathbf{x} + \eta\,\mathbf{d}) < f(\mathbf{x})$ sağlanır.*

<!--en:915e23af-->
2. *Tüm birim vektörler arasında yönlü türevi tek olarak birimleştirilmiş negatif gradyan minimize eder:*

<!--en:9fda6ef0-->
**İspat.** İlk iddia için $\varphi(\eta) = f(\mathbf{x} + \eta\,\mathbf{d})$ tanımlayalım. Zincir kuralı gereğince $\varphi'(0) = \nabla f(\mathbf{x})^\top \mathbf{d} < 0$ olduğundan $(\varphi(\eta) - \varphi(0))/\eta$ fark bölümü yeterince küçük tüm $\eta > 0$ değerleri için kesin negatiftir; dolayısıyla $\varphi(\eta) < \varphi(0)$ olur. İkinci iddia için Cauchy-Schwarz eşitsizliği her birim $\mathbf{d}$ vektörü için $\nabla f(\mathbf{x})^\top \mathbf{d} \ge -\|\nabla f(\mathbf{x})\|\,\|\mathbf{d}\| = -\|\nabla f(\mathbf{x})\|$ alt sınırını verir ve eşitlik ancak ve ancak $\mathbf{d}$ vektörü $\nabla f(\mathbf{x})$ gradyanının negatif bir skaler katı olduğunda sağlanır. Bu özelliğe sahip tek birim vektör $-\nabla f(\mathbf{x})/\|\nabla f(\mathbf{x})\|$ vektörüdür ve bu sınıra ulaşır. $\blacksquare$

<!--en:11b66a64-->
Açılıştaki çanağımızda $(2, 1)$ noktasındaki en dik birim yön, $-\|\nabla f\| = -10.198$ eğimiyle $-(2, 10)/\sqrt{104} = (-0.196, -0.981)$ vektörüdür. $(-1, 0)$ koordinat yönü de yokuş aşağı bakar, ancak $-2$ gibi çok daha yumuşak bir eğime sahiptir. Aslında iniş yönleri, $-\nabla f$ ile dar açı yapan vektörlerin oluşturduğu açık yarı uzayın tamamını doldurur; negatif gradyan yalnızca bunlar arasından en dik olanını seçer. Bu sonuç eğimleri (sonsuz küçük adımların limitini) yönettiği için, şimdi dört birim yön boyunca $\eta = 0.01$ büyüklüğündeki küçük ve sonlu bir adımda bu eğimlerin gerçek azalmayı ne kadar sadık biçimde öngördüğünü denetleyelim.

<!--en:ca1de743-->
$\eta = 0.01$ değerinde her bir gerçek değişim, $\eta$ ile yönlü eğimin çarpımını %1 hata payı içinde izler; dolayısıyla birinci mertebe model kısa adımlar için güvenilir bir kılavuzdur. Türevlenebilirlik bunun ötesinde hiçbir söz vermez: yalnızca yeterince küçük adımlar için azalma garanti eder. "Yeterince küçük" ifadesinin ne kadar küçük olduğu ise bir sonraki sorumuzdur.

<!--en:9cc17f4a-->
### Düzgünlük ve İniş Lemması

<!--en:da9c59ce-->
**Gradyan inişi**, sabit bir $\eta > 0$ **adım büyüklüğü** (veya öğrenme oranı) ile en dik iniş adımını tekrarlar:

<!--en:7a5226f7-->
Bu bölüm boyunca $k$ indisi iterasyonları numaralandırır ve kısaca $\mathbf{g}_k = \nabla f(\mathbf{x}_k)$ yazarız. Birinci mertebe Taylor açılımı $-\mathbf{g}_k$ yönünü gerekçelendirdi, ancak bu yöne ne kadar uzağa dek güvenilebileceği hakkında hiçbir şey söylemez: iterasyon gradyanın belirgin biçimde değişeceği kadar uzağa taşındığında $\mathbf{g}_k$ artık $f$ fonksiyonunu tanımlamaz. Sonlu bir adım büyüklüğünü güvence altına almak için gradyanın ne kadar hızlı değişebileceğine ilişkin bir sınıra ihtiyacımız vardır.

<!--en:6293e642-->
**Tanım ($L$-düzgünlük).** Türevlenebilir bir $f$ fonksiyonunun gradyanı birim mesafe başına en fazla $L$ kadar değişiyorsa bu fonksiyona **$L$-düzgün** denir:

<!--en:c415e265-->
$f$ iki kez sürekli türevlenebilir olduğunda $L$-düzgünlük, Hesse matrisinin her özdeğerinin $[-L, L]$ aralığında yer almasına eşdeğerdir. Sınırlı özdeğerler, Hesse matrisini $\mathbf{y}$ ile $\mathbf{x}$ arasındaki doğru parçası boyunca integre ederek :eqref:`eq_mdl-opt-smoothness` koşulunu verir; ters yön ise bir fark bölümü limiti alınarak elde edilir (:exref:`ex_mdl-gradient-based-optimization-smoothness-constants` numaralı alıştırmanın a şıkkı). Kısacası $L$ sabiti her yöndeki eğriliği üstten sınırlar. Açılıştaki çanağımız sabit $\mathrm{diag}(1, 10)$ Hesse matrisine sahiptir; dolayısıyla $L = 10$ olur. Buna karşılık eğriliği sınırsız büyüyen bir fonksiyonun küresel bir düzgünlük sabiti yoktur: $\tfrac14 x^4$ fonksiyonu için $f''(x) = 3x^2$ olduğundan sonlu bir küresel $L$ bulunmaz. Bu durumu birazdan geri izlemeli çizgi aramasıyla ele alacağız.

<!--en:71281cbf-->
Düzgünlük, yerel teğet düzlemini küresel bir üst sınıra, yani bir kuadratik üst sınıra yükseltir:

<!--en:3edee3cc-->
Geometrik olarak $f$ fonksiyonunun grafiği, $\mathbf{x}$ noktasındaki teğet düzleminin üzerine hiçbir zaman uzaklığın karesinin $\tfrac{L}{2}$ katından fazla çıkamaz. Bu eşitsizliği kanıtlamadan önce $\mathbf{y} = \mathbf{x} - \eta\,\mathbf{g}$ gradyan adımını yerine koyalım ve iki terimin rekabetini izleyelim. Birinci mertebeden doğrusal azalma olan $\eta\,\|\mathbf{g}\|^2$ terimi $\eta$ ile orantılı büyürken, $\tfrac{L}{2}\eta^2\|\mathbf{g}\|^2$ kuadratik eğrilik cezası $\eta^2$ ile büyür. Küçük $\eta$ değerleri için doğrusal azalma baskın gelir; $\eta = 2/L$ noktasında ise iki terim birbirini tam olarak götürür.

<!--en:018bd01e-->
**Önerme (iniş lemması).** *$f$ fonksiyonu $L$-düzgünse :eqref:`eq_mdl-opt-gd-step` gradyan adımı şu eşitsizliği sağlar:*

<!--en:0e55d43e-->
*Özellikle $0 < \eta < 2/L$ ve $\mathbf{g}_k \neq \mathbf{0}$ olduğu her durumda $f$ kesin olarak azalır. Garanti edilen azalma $\eta = 1/L$ seçiminde maksimuma ulaşır ve bu noktada $f(\mathbf{x}_{k+1}) \le f(\mathbf{x}_k) - \tfrac{1}{2L}\|\mathbf{g}_k\|^2$ sağlanır.*

<!--en:ef0294e1-->
**İspat.** Önce :eqref:`eq_mdl-opt-quadratic-ceiling` kuadratik üst sınırını kuralım. $t \in [0, 1]$ için $\psi(t) = f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))$ tanımlayarak $f$ fonksiyonunu $\mathbf{x}$ ile $\mathbf{y}$ arasındaki doğru parçasına kısıtlayalım; bu durumda $\psi'(t) = \nabla f(\mathbf{x} + t(\mathbf{y}-\mathbf{x}))^\top (\mathbf{y} - \mathbf{x})$ olur. Kalkülüsün temel teoremini, Cauchy-Schwarz eşitsizliğini ve :eqref:`eq_mdl-opt-smoothness` Lipschitz koşulunu uygulamak şu sonucu verir:

<!--en:6ce317e1-->
$\mathbf{y} = \mathbf{x}_k - \eta\,\mathbf{g}_k$ gradyan adımını yerine koyduğumuzda şu ifadeyi elde ederiz:

<!--en:97b8ac03-->
$\eta(1 - L\eta/2)$ çarpanı ancak ve ancak $0 < \eta < 2/L$ iken kesin pozitiftir ve maksimumuna $\eta = 1/L$ değerinde ulaşır. $\blacksquare$

<!--en:21f0cd1a-->
İspatın yalnızca $\mathbf{x}_k$ ile $\mathbf{x}_{k+1}$ noktasına uzanan doğru parçası üzerindeki noktaların gradyanlarını karşılaştırdığına dikkat edin; dolayısıyla $\nabla f$ gradyanının bu doğru parçası üzerinde $L$-Lipschitz olması yeterlidir. Şimdi lemmayı $\|\mathbf{g}\|^2 = 104$ ve $L = 10$ olan açılış çanağımız üzerinde sınayalım. $\eta = 1/L = 0.1$ seçiminde sınır $f \le 7 - 104/20 = 1.8$ değerini garanti eder. $\eta = 0.01$ seçiminde $f \le 7 - 104 \cdot 0.01 \cdot 0.95 = 6.012$ sınırını garanti eder. $\eta = 0.25 > 2/L$ olduğunda ise $1 - L\eta/2$ çarpanı negatife döner ve sınır başlangıç değerinin üzerine çıkarak hiçbir garanti sunmaz. Bu sınırlar, üç adımın gerçekte ulaştığı değerlerle karşılaştırıldığında ne kadar sıkıdır?

<!--en:509e9a9b-->
İki kararlı adım için sınırlar dikkat çekici ölçüde sıkıdır: $6.0102$ değeri $6.012$ sınırının hemen altında yer alır ve $1.62$ değeri $1.8$ sınırının net biçimde altında kalır. $\eta = 0.25$ değerinde ise $13.5$ sınırı $f = 7$ başlangıç değerinin oldukça üzerindedir ve gerçekten de adım hedefi aşarak $12.375$ düzeyine fırlar. :numref:`fig_mdl-opt-descent-lemma-slice` her iki eğriyi $\eta$ değişkeninin fonksiyonu olarak çizer. Arama yönü boyunca $\mathbf{g}^\top\mathrm{diag}(1, 10)\,\mathbf{g} = 1004$ olduğundan gerçek amaç fonksiyonu $7 - 104\,\eta + 502\,\eta^2$ parabolü, kuadratik üst sınır ise $7 - 104\,\eta + 520\,\eta^2$ parabolüdür. İki parabolün birbirine bu denli yakın durmasının nedeni, bu gradyanın neredeyse tamamen yönlü eğriliğin $L$ değerine çok yakın olduğu dik eksen boyunca uzanmasıdır.

<!--en:9a138444-->
![Açılış örneği üzerinde iniş lemması. $(2,1)$ noktasından $-\mathbf{g}$ yönü boyunca gerçek amaç fonksiyonu alttaki parabol, $\eta=0$ noktasında teğet olan $f-\eta\|\mathbf{g}\|^2+\tfrac{L}{2}\eta^2\|\mathbf{g}\|^2$ kuadratik üst sınırı ise üstteki paraboldür. Üst sınırı $\eta=1/L=0.1$ değerinde minimize etmek $f\le 1.8$ garantisini verir ve adım $1.62$ değerine ulaşır. $2/L=0.2$ ötesinde üst sınır başlangıç değerinin üzerine çıkar ve hiçbir garanti vermez; $\eta=0.25$ değerinde amaç fonksiyonu $12.4$ düzeyine tırmanır.](../img/mdl-opt-descent-lemma-slice.svg)

<!--en:34f134c7-->
Kısacası $\eta = 1/L$ adımı kuadratik üst sınırı minimize eder ve $f$ fonksiyonunun bu üst sınırın altında kalması garanti edilir. :numref:`sec_mdl-single_variable_calculus` aynı geometrik argümanı tek değişkende geliştirir.

<!--en:c7df1c87-->
### Dışbükeylik Olmadan Durağan Noktalar

<!--en:190a3f20-->
Şaşırtıcı biçimde, hiçbir dışbükeylik varsayımı olmaksızın yalnızca iniş lemmasının kendisi bile uzun bir çalıştırmaya nicel bir sınır koyar: gradyan sonsuza dek büyük kalamaz.

<!--en:340e8d12-->
**Önerme (gradyan inişi yaklaşık durağan noktalar bulur).** *$f$ fonksiyonu $L$-düzgün ve alttan $f_{\mathrm{low}}$ ile sınırlı olsun ve :eqref:`eq_mdl-opt-gd-step` kuralı $\eta = 1/L$ ile çalıştırılsın. Bu durumda her $K \ge 1$ için şu eşitsizlik geçerlidir:*

<!--en:03e6b2b2-->
**İspat.** $\eta = 1/L$ değerinde iniş lemması yeniden düzenlendiğinde $\|\mathbf{g}_k\|^2 \le 2L\,(f(\mathbf{x}_k) - f(\mathbf{x}_{k+1}))$ biçimini alır. $k = 0, \ldots, K-1$ üzerinden toplandığında sağ taraf teleskopik olarak sadeleşip $2L\,(f(\mathbf{x}_0) - f(\mathbf{x}_K)) \le 2L\,(f(\mathbf{x}_0) - f_{\mathrm{low}})$ değerini verir. $K$ sayının minimumu en fazla ortalamaları kadar olduğundan $K$ ile bölmek istenen sınırı verir. $\blacksquare$

<!--en:15085452-->
Böylece $f$ üzerindeki bir alt sınır ve bir düzgünlük sabitinden başka hiçbir şey kullanmadan, ilk $K$ iterasyonun en az birinde gradyan normunun karesi $O(1/K)$ mertebesindedir. Bu sonucun küresel bir $L$ varsaydığını unutmayın; ReLU ağları düzgün değildir, dolayısıyla bu ağlar için söz konusu sınır biçimsel bir garantiden ziyade idealleştirilmiş bir model işlevi görür.

<!--en:80db5be2-->
Ne var ki küçük bir gradyan bir minimumu garanti etmez. Alttan $-1$ ile sınırlı ve $1$-düzgün olan ($\mathrm{diag}(1, -\cos y)$ Hesse matrisinin özdeğerleri $[-1, 1]$ aralığındadır) $f(x, y) = \tfrac12 x^2 + \cos y$ fonksiyonunu ele alalım. Gradyan inişini $\eta = 1$ ile $(1, 0)$ noktasından başlatmak tek adımda $x$'i $0$ değerine götürür ve $\partial f/\partial y = -\sin y$ türevi $y = 0$ noktasında sıfırlandığı için $y$'yi hiçbir zaman değiştirmez. Algoritma, $(0, \pi)$ noktasındaki gerçek minimum değeri olan $-1$ düzeyinden çok uzakta, $f$ yüzeyinin $x$ boyunca yukarı ve $y$ boyunca aşağı büküldüğü bir eyer noktası olan $(0, 0)$ noktasında $f = 1$ değeriyle durur. Eyer noktasında gradyan sıfırlandığı için teorem yine geçerlidir, ancak ulaştığımız durağan noktanın türünü bize söyleyemez. Bu takılma başlangıç noktasının bir rastlantısıdır. Bunun yerine sıfırdan farklı küçük herhangi bir $y_0 \neq 0$ ile $(1, y_0)$ noktasından başlarsanız her $y \leftarrow y + \eta \sin y$ adımı $y$'yi $0$ noktasından uzaklaştırır ve süreç sonunda bir minimuma yerleşir. Genel olarak gradyan inişinin negatif eğrilik yönüne sahip bir eyer noktasına yakınsadığı başlangıç noktaları sıfır ölçülü bir küme oluşturur (:numref:`subsec_opt-intro-saddles`); dolayısıyla rastgele bir ilkleme bundan kaçınır, ancak iterasyonlar uzun süre yakınlarda oyalanabilir. Dışbükey amaç fonksiyonlarında ise bu soru hiç doğmaz: her durağan nokta otomatik olarak küresel bir minimumdur (:numref:`sec_mdl-convexity`).

<!--en:0e939d12-->
### Geri İzlemeli Çizgi Araması

<!--en:4462ad16-->
$\eta = 1/L$ seçimi $L$ sabitini bildiğimizi varsayar. Uygulamada bunu nadiren biliriz ve küresel bir $L$ var olsa bile yerel eğrilik kayıp yüzeyi boyunca değiştiğinden tek bir küresel sabit aşırı tutucu kalır. Bir **çizgi araması**, adım büyüklüğünü çalışma sırasında uyarlar. Verilen bir aday $\eta$ adımını yalnızca gerçek azalma birinci mertebe modelin öngördüğü azalmanın en az sabit bir $c \in (0, 1)$ kesrine ulaştığında kabul eder; buna **Armijo koşulu** (veya yeterli azalma koşulu) denir :cite:`Armijo.1966`:

<!--en:dc35ef3d-->
Sağ taraf, eğimi $c$ çarpanıyla küçültülmüş doğrusal Taylor öngörüsünden ibarettir. **Geri izleme**, iyimser bir $\eta_0$ deneme adımından başlar ve :eqref:`eq_mdl-opt-armijo` koşulu sağlanana dek $\eta$ değerini tekrar tekrar yarıya indirir. İniş lemması gereğince $1 - L\eta/2 \ge c$, yani eşdeğer olarak $\eta \le 2(1-c)/L$ sağlanır sağlanmaz testin geçmesi garanti edilir. Dolayısıyla döngü her zaman sonlu sayıda yarıya bölme adımında sonlanır ve $L$ sabitini önceden bilmeye hiç gerek duymadan kuramsal eşiğin iki katı yakınlığında kalan $\eta \ge \min\big(\eta_0,\, (1-c)/L\big)$ adımını döndürür.

<!--en:f8be104c-->
Daha da iyisi, bu garanti $L$ sabitinin yalnızca iterasyonların fiilen ziyaret ettiği bölgede geçerli olmasını gerektirir. Küresel bir $L$ sabiti bulunmayan dördüncü dereceden $f(x) = \tfrac14 x^4$ fonksiyonunu $c = \tfrac12$ ile $x_0 = 3$ başlangıcından ele alalım. Geri izleme $f$ değerini hiçbir zaman artırmadığından her iterasyon $f''(x) = 3x^2 \le 27$ koşulunun sağlandığı $[-3, 3]$ aralığında kalır. $\eta \le 1/27$ koşulunu sağlayan bir deneme adımı $x$ noktasını $\tfrac23 x$ ile $x$ arasında yer alan $x(1 - \eta x^2)$ noktasına gönderir ve tüm doğru parçasını $[-3, 3]$ içinde tutar; böylece yerel olarak $L = 27$ yeterli olur. Dördüncü dereceden fonksiyonun eğriliği orijinden uzakta dik olup sıfır yakınında kaybolduğundan tek bir sabit adım büyüklüğü tüm yörüngeye uymaz. Şimdi $x_0 = 3$ başlangıcından iki stratejiyi karşılaştıralım: sabit $\eta = 0.3$ adımı (orijin yakınında tamamen güvenli olurdu) ve $\eta_0 = 1$ değerinden başlayan geri izleme.

<!--en:b9516343-->
Sabit adım anında patlar: yalnızca altı iterasyon sonunda $|x_6| \approx 6.5 \times 10^{103}$ olur. $x \mapsto x(1 - \eta x^2)$ güncellemesi $|x|$ değerini ancak ve ancak $\eta x^2 < 2$ olduğunda küçülttüğünden, $x_0 = 3$ noktasından başlayan sabit bir adım $\eta < 2/9 \approx 0.22$ için yakınsar ve bunun üzerinde ıraksar. Bu kararlılık eşiğinin $2/f''(x_0) = 2/27$ değil, $2/9$ olduğuna dikkat edin; $2/f''(x_0)$ kuralı kuadratik fonksiyonlara aittir. Orijine doğru atılan bir adım, $f''$ türevinin $3x^2$ tepe değerini değil, $0$ ile $x$ arasındaki ortalamasını (yani $x^2$ değerini) hisseder. İniş lemması doğru parçası üzerindeki en kötü durum eğriliğine karşı koruma sağlamak zorunda olduğundan gerçek güvenli aralığın yalnızca üçte birini onaylar.

<!--en:8bbb6eb0-->
Buna karşılık geri izleme ilk adımda $0.031$ değerini kabul eder. Bir önceki denemesi olan $0.0625$, bu dördüncü dereceden fonksiyonda ancak ve ancak $\eta x^2 \le 0.456$ (yani $x_0 = 3$ noktasında yaklaşık $\eta \le 0.05$) olduğunda sağlanan Armijo testini geçemez. İterasyon orijine yaklaşıp eğrilik düzleştikçe çizgi araması yerel eğriliği anında yokladığı için kabul edilen adımlar otomatik olarak büyür ($0.0625, 0.125, 0.25, 0.5, 1.0$; her biri $0.3/x^2$ değerine yakındır). Mini yığın kaybı iki aday adımı güvenilir biçimde karşılaştırmak için fazla gürültülü olduğundan ve her deneme ek bir ileri geçiş gerektirdiğinden derin öğrenme eğitiminde geri izleme nadiren kullanılır. Bunun yerine eğitim genellikle adım büyüklüğünü bir çizelge aracılığıyla önceden belirler (:numref:`sec_scheduler`).

<!--en:c2afc66a-->
### Gevşetilmiş Düzgünlük ve Gradyan Kırpma

<!--en:74d2d8d9-->
Bir çizelge, iterasyon yüksek eğrilikli bir bölgeye girdiğinde tepki veremez. Eğitimin bu amaçla kullandığı güvence gradyan kırpmadır ve dördüncü dereceden fonksiyon bunun neden işe yaradığını gösterir. $f''(x) = 3x^2$ eğriliği sınırsızdır, ancak yalnızca $f'(x) = x^3$ gradyanının da büyük olduğu yerlerde büyüktür: her $x$ için $3x^2 \le 4 + |x|^3$ sağlanır. İki kez türevlenebilir bir fonksiyonun eğriliği gradyanıyla bu biçimde sınırlanıyorsa fonksiyona **$(L_0, L_1)$-düzgün** denir :cite:`Zhang.He.Sra.ea.2020`:

<!--en:a264463f-->
Burada soldaki norm, Hesse matrisinin mutlak değerce en büyük özdeğeridir. $L_1 = 0$ seçimi $L$-düzgünlüğü geri verir ve dördüncü dereceden fonksiyon $L_0 = 4$, $L_1 = 1$ ile bu tanıma uyar. Bu koşul altında iniş lemmasının onaylayabildiği adım artık sabit bir $1/L$ değildir; $1/(L_0 + L_1\|\mathbf{g}\|)$ mertebesindedir: yani gradyanın küçük olduğu yerde sabit bir adım büyüklüğü, büyük olduğu yerde ise $1/L_1$ mertebesinde sabit bir $\eta\,\|\mathbf{g}\|$ *mesafesi* verir. Bir $c$ eşiği için $\mathbf{g}$ gradyanını $\min(1, c/\|\mathbf{g}\|)\,\mathbf{g}$ ile değiştiren gradyan kırpma, hiçbir ek maliyet getirmeden bu biçimde adımlar atar. $c = 1$ ile dördüncü dereceden fonksiyon üzerinde yukarıda ıraksayan $\eta = 0.3$ adımı artık $|x| \le 1$ olana dek her iterasyonda $x$'i $0.3$ kadar kaydırır ve oradan itibaren yakınsar (:exref:`ex_mdl-gradient-based-optimization-relaxed-smoothness` numaralı alıştırma).

<!--en:544a7560-->
## Kuadratik Model ve Koşul Sayısı

<!--en:59dcafc2-->
Bölümün girişinde bir çanağın neden $69$ adım, diğerinin ise $6{,}908$ adım sürdüğünü açıklayacağımıza söz vermiştik. Her iki amaç fonksiyonu da kuadratiktir ve bir kuadratik üzerinde gradyan inişini kapalı biçimde çözebiliriz. Dikkat çekici biçimde iterasyon sayısı tek bir büyüklüğe indirgenir: en büyük eğriliğin en küçük eğriliğe oranı.

<!--en:0ecb335e-->
### Kötü Koşullu Vadiler

<!--en:17992a6e-->
Herhangi bir cebirsel ifade yazmadan önce iki kuadratik üzerinde gradyan inişini karşılaştıran :numref:`fig_mdl-opt-gd-bowl-vs-valley` çizimine bakalım. Yuvarlak bir çanakta iterasyonlar neredeyse dümdüz minimuma yürür. Uzamış bir vadide ise duvarlar dik, taban düzdür: duvarların dayattığı kararlılık tavanına yakın herhangi bir adım vadiyi boydan boya aşarak duvardan duvara sekerken taban boyunca neredeyse milim milim ilerler. Sonuç klasik zikzak yörüngesidir. (Gösterilen vadi, $0.1$ kararlılık tavanının hemen altındaki $\eta = 0.097$ ile $\mathrm{diag}(1, 20)$ matrisini kullanır ve alt yazıda belirtilen büzülme çarpanlarını üretir.)

<!--en:4d3bf1db-->
![İki $f(\mathbf{x})=\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ kuadratiği üzerinde gradyan inişi. Sol: iyi koşullu bir çanakta iterasyonlar neredeyse doğrudan minimuma yönelir. Sağ: kötü koşullu bir vadide kararlılık tavanına yakın bir adım dik modun hedefi aşıp işaret değiştirmesine ($-0.94$ çarpanı) yol açarken yavaş eksen adım başına yalnızca $0.90$ çarpanıyla büzülür.](../img/mdl-opt-gd-bowl-vs-valley.svg)

<!--en:5aed6a80-->
Kuadratik fonksiyonlar eksiksiz bir analizi hak eder, çünkü her düzgün fonksiyon katı bir minimumun yakınında bir kuadratiğe benzer. Pozitif tanımlı $\mathbf{A}$ Hesse matrisine sahip bir $\mathbf{x}^\star$ minimize edicisinin etrafında ikinci mertebe Taylor açılımı $f$ fonksiyonunu $f(\mathbf{x}^\star) + \tfrac12 (\mathbf{x}-\mathbf{x}^\star)^\top \mathbf{A}\, (\mathbf{x}-\mathbf{x}^\star)$ ile yaklaşıklar. Minimize ediciyi orijine kaydırıp toplamsal sabiti düşürmek model problemimizi bırakır:

<!--en:41e611fb-->
Bu fonksiyonun gradyanı $\mathbf{A}\mathbf{x}$ ve Hesse matrisi $\mathbf{A}$ olduğundan düzgünlük sabiti doğrudan $L = \lambda_{\max}$ olur. En büyük eğriliğin en küçüğüne oranı olan

<!--en:ac051a53-->
büyüklüğü problemin **koşul sayısıdır**. Bu oran $\mathrm{diag}(1, 10)$ açılış çanağımız için $10$, bölüm boyunca süregelen örnek için ise $10^3$ değerindedir. $\mathbf{A}$ simetrik pozitif tanımlı olduğundan $\kappa$, :numref:`subsec_mdl-condition-number` içinde tanıtılan $\kappa(\mathbf{A})$ tekil değer oranıyla çakışır.

<!--en:b2a1dc71-->
### Mod Başına Büzülme ve Kararlılık Tavanı

<!--en:2a04ace3-->
:numref:`fig_mdl-opt-gd-bowl-vs-valley` içindeki zikzak hareketi doğrudan en dik yönün dayattığı adım büyüklüğü tavanından kaynaklanır. Bu tavanı tam olarak belirlemek ve düz yönü ne denli ağır biçimde yavaşlattığını görmek için bir kuadratik üzerinde gradyan inişini tam olarak çözelim ve her zamanki gibi tek değişkenle başlayalım.

<!--en:d3250905-->
$\lambda > 0$ olmak üzere $f(u) = \tfrac{\lambda}{2} u^2$ fonksiyonunu alalım. Tek bir gradyan adımı $u_k$ değerini $u_{k+1} = u_k - \eta\lambda u_k$ değerine gönderir; dolayısıyla

<!--en:82e5f3fd-->
Her iterasyon hatayı aynı $1 - \eta\lambda$ skaler çarpanıyla çarpar. Yakınsama ancak ve ancak $|1 - \eta\lambda| < 1$, yani $0 < \eta < 2/\lambda$ olduğunda gerçekleşir. En ideal değer olan $\eta = 1/\lambda$ noktasında iterasyon tek adımda $0$ noktasına iner. $1/\lambda < \eta < 2/\lambda$ aralığında çarpan negatiftir; bu yüzden $u_k$ sıfıra doğru küçülürken her adımda işaret değiştirir. Örneğin $\lambda = 10$ için $\eta = 0.1$ seçimi $0$ çarpanını, $\eta = 0.19$ seçimi $-0.9$ çarpanını, $\eta = 0.21$ seçimi ise ıraksayan $-1.1$ çarpanını verir.

<!--en:99c3e351-->
$d$ boyutlu kuadratik de bire bir aynı yapıyı korur. $\nabla f(\mathbf{x}) = \mathbf{A}\mathbf{x}$ olduğundan :eqref:`eq_mdl-opt-gd-step` güncellemesi şu biçimi alır:

<!--en:3b20366c-->
Her adım aynı doğrusal operatörü uyguladığından $k$ adım sonunda $\mathbf{x}_k = (\mathbf{I} - \eta\mathbf{A})^k\mathbf{x}_0$ olur. $\mathbf{A}$ simetrik olduğundan özvektörlerden oluşan birimdik bir tabana sahiptir (:numref:`sec_mdl-eigendecompositions`). $\mathbf{x}_k$ vektörünü bu öztabanda $u_i^{(k)}$ koordinatlarıyla ifade edelim. $\mathbf{I} - \eta\mathbf{A}$ matrisi aynı özvektörleri $1 - \eta\lambda_i$ özdeğerleriyle paylaştığından koordinatlar birbirinden tamamen ayrışır ve bağımsız biçimde evrilir:

<!--en:fde67aa1-->
Böylece $d$ boyutlu bir kuadratik üzerinde gradyan inişi, her bir özdeğer veya **mod** için bir tane olmak üzere tek değişkenli özyinelemenin $d$ bağımsız kopyasından başka bir şey değildir. $1 - \eta\lambda_i$ çarpanlarından iki sonuç hemen çıkar:

<!--en:e66e3b1a-->
* **Yakınsama**, her mod için $|1 - \eta \lambda_i| < 1$ olmasını gerektirir ve bu koşul $0 < \eta < 2/\lambda_{\max} = 2/L$ aralığına indirgenir. Bu eşik **kararlılık tavanıdır**. Kuadratikler üzerinde iniş lemmasının yeterli olarak garanti ettiği $2/L$ sınırı aynı zamanda kesin olarak zorunludur. $\eta$ bu sınırı aştığında en dik modun çarpanı $-1$ değerinin altına düşer: diğer tüm modlar temiz biçimde sönümlense bile bu koordinat büyüyen genlikle salınır.

<!--en:83bb6276-->
* **Hızı** en yavaş mod belirler. Hata normu $\rho(\eta)^k$ hızıyla azalır; burada $\rho(\eta) = \max_i |1 - \eta\lambda_i|$, $\mathbf{I} - \eta\mathbf{A}$ matrisinin en büyük özdeğer büyüklüğü olan **spektral yarıçapıdır**.

<!--en:368941cf-->
$\mathbf{A} = \mathrm{diag}(1, 10)$ üzerinde kararlılık tavanı $\eta = 0.2$ değeridir. Aşağıdaki taramayı çalıştırmadan önce $(1, 1)$ başlangıcından $60$ adım sonra hangi adım büyüklüğünün en küçük hatayı bırakacağını tahmin edin: temkinli $0.02$ mi, iniş lemmasının gözdesi olan $0.1 = 1/L$ mi, yoksa tavana daha yakın bir değer mi?

<!--en:253a9101-->
Temkinli $\eta = 0.02$ seçimi güvenlidir ama hantaldır ($\rho = 0.98$; $60$ adım sonunda $0.3$ hata bırakır). $\eta = 0.1$ seçiminde dik mod tek adımda yok olur, ancak yavaş mod yine de toplam hızı $\rho = 0.9$ düzeyinde sınırlar. İlginç biçimde $\eta = 0.19$ da tam tersi bir nedenle bire bir aynı $\rho = 0.9$ hızını paylaşır: bu kez dik mod $-0.9$ çarpanıyla salınır. İkisinin arasındaki $\eta = 2/11 \approx 0.182$ her iki ucu dengeler ve diğer tüm seçimleri iki büyüklük mertebesi farkla geride bırakır ($\rho = 0.818$, hata $8.3 \times 10^{-6}$). Tam $\eta = 0.2$ tavanında dik modun çarpanı $-1$ olur ve sonsuza dek $\pm 1$ arasında işaret değiştirerek $\|\mathbf{x}_{60}\| = 1.0$ bırakır. Tavanı azıcık aşıp $\eta = 0.21$ seçtiğinizde ise altmış iterasyon hatayı $3 \times 10^{2}$ düzeyine şişirir.

<!--en:6d5bee82-->
### Optimal Adım

<!--en:4ae17cd2-->
Kararlı aralık içinde hangi sabit $\eta$ adım büyüklüğü en hızlı yakınsar? Tarama doğrudan yanıta işaret eder: iki uç modu dengeleyin. Herhangi bir sabit $\eta$ için $\lambda \mapsto |1 - \eta\lambda|$ dönüşümü tepe noktası $\lambda = 1/\eta$ olan V biçimli bir grafik çizer. $[\lambda_{\min}, \lambda_{\max}]$ aralığı üzerinde V biçimli bir fonksiyon maksimumuna uç noktalardan birinde ulaşır; dolayısıyla $\rho(\eta) = \max\big(|1 - \eta\lambda_{\min}|,\, |1 - \eta\lambda_{\max}|\big)$ olur. $\eta$ değeri $1/\lambda_{\max}$ eşiğini geçtikten sonra onu daha da büyütmek $\lambda_{\min}$ noktasındaki yavaş moda yardımcı olurken $\lambda_{\max}$ noktasındaki dik moda zarar verir.

<!--en:4f4ad9d4-->
**Önerme (kuadratik üzerinde optimal sabit adım).** *$f(\mathbf{x}) = \tfrac12 \mathbf{x}^\top \mathbf{A} \mathbf{x}$ için $\rho(\eta) = \max_i |1 - \eta\lambda_i|$ yakınsama çarpanını minimize eden adım büyüklüğü şudur:*

<!--en:865c33dc-->
**İspat.** Her $\eta$ için $\rho(\eta) \ge \max(1 - \eta\lambda_{\min},\, \eta\lambda_{\max} - 1)$ geçerlidir ve iki sayının maksimumu, onların herhangi bir dışbükey kombinasyonundan en az o kadar büyüktür. $\lambda_{\max}/(\lambda_{\min}+\lambda_{\max})$ ve $\lambda_{\min}/(\lambda_{\min}+\lambda_{\max})$ ağırlıklarını seçmek $\eta$ içeren terimlerin temiz biçimde sadeleşmesini sağlar:

<!--en:2b9d00d6-->
Eşitlik yalnızca iki terim birbirine eşit olduğunda, yani $1 - \eta\lambda_{\min} = \eta\lambda_{\max} - 1$ sağlandığında geçerlidir ve bunun çözümü $\eta = \eta^\star$ verir. $\eta^\star$ noktasında her iki uç nokta da $(\kappa - 1)/(\kappa + 1)$ değerine eşittir ve V biçimi aradaki her özdeğeri bu yüksekliğin altında tutar; dolayısıyla alt sınıra ulaşılır. $\blacksquare$

<!--en:03a7eea2-->
:numref:`fig_mdl-opt-eta-tent` bu ispatı $\mathrm{diag}(1, 10)$ üzerinde görselleştirir: optimal V şekli, iki uç noktası aynı yükseklikte oturan eğridir. Burada $\eta^\star = 2/11$ ve $\rho = 9/11 = 0.818$ olduğundan altı basamak kazanmak $\log 10^6/\log(11/9) \approx 69$ adım sürer. Bölümün süregelen örneğinde ($\kappa = 1000$) ise $\rho = 999/1001$ olur ve aynı altı basamak $6{,}908$ adım gerektirir.

<!--en:6c436804-->
![Mod başına $|1-\eta\lambda|$ büzülme çarpanları tepe noktası $\lambda = 1/\eta$ olan bir V şekli oluşturur ve $\rho(\eta)$ yakınsama çarpanı bunun $\lambda_{\min} = 1$ ile $\lambda_{\max} = 10$ uç özdeğerlerindeki değerlerinden büyük olanıdır. $\eta = 0.1$ seçmek dik modu hemen yok eder ama yavaş modu $0.9$ büzülme oranında bırakır; optimal $\eta^\star = 2/(\lambda_{\min} + \lambda_{\max})$ adımı ise her iki uç noktayı $(\kappa-1)/(\kappa+1) = 9/11$ değerinde eşitler. Uç noktalardan birini indirmek diğerini yükseltir.](../img/mdl-opt-eta-tent.svg)

<!--en:65536caa-->
$\kappa = 1$ olduğunda (kusursuz yuvarlak bir çanak) $\rho = 0$ olur ve tek bir adım minimuma iner. Büyük $\kappa$ değerleri için $(\kappa-1)/(\kappa+1) \approx 1 - 2/\kappa$ olduğundan $\log(1/\rho) \approx 2/\kappa$ bulunur ve hatayı $\epsilon$ çarpanıyla küçültmek yaklaşık $\tfrac{\kappa}{2}\log\tfrac1\epsilon$ iterasyon gerektirir: **gradyan inişinin iterasyon sayısı koşul sayısıyla doğrusal büyür**. Darboğaz tek cümlede kolayca görülür: kararlılık adımı en dik moda uymaya ($\eta \lesssim 2/\lambda_{\max}$) zorlar ve en düz modun iterasyon başına yalnızca $\eta\,\lambda_{\min} \approx 2/\kappa$ kadar ilerlemesine izin verir.

<!--en:31255647-->
$\eta^\star$ noktasında $\rho$ çarpanı asimptotik bir hızdan bile daha güçlüdür. $\mathrm{diag}(1, 10)$ üzerinde mod başına iki çarpan $+9/11$ ve $-9/11$ değerlerindedir (taramadaki $\eta = 2/11$ satırı): yavaş mod monoton biçimde büzülürken dik mod işaret değiştirir. Her iki koordinat aynı büyüklük oranında küçüldüğü için $\|\mathbf{x}_k\|$ normu yalnızca ortalama olarak değil, atılan her tek adımda $(\kappa-1)/(\kappa+1)$ çarpanıyla büzülür.

<!--en:44b82a2f-->
### Kararlılığın Eşiği

<!--en:2d254bb2-->
Kararlılık tavanı sinir ağları için basit bir reçete akla getirir: en büyük Hesse özdeğeri $\lambda_{\max}(\nabla^2 f)$ olan **keskinliği** hesaplayın ve $\eta < 2/\lambda_{\max}$ seçin. Uygulamada bir sinir ağını eğitmek bu reçeteye uymaz, çünkü Hesse matrisi yörünge boyunca evrilir. Tam yığın gradyan inişi altında keskinlik tipik olarak yaklaşık $2/\eta$ değerine çarpana dek tırmanır ve ardından tam bu eşiğin etrafında gezinir; bu sırada kayıp tekil adımların çoğunda yukarı sıçrasa bile uzun vadede azalır :cite:`Cohen.Kaur.Li.ea.2021`. :numref:`subsec_gd-edge-of-stability` bu deneyi küçük bir $\tanh$ ağı üzerinde çalıştırır ve ayrıntılı biçimde inceler. Burada daha dar bir soru soruyoruz: kuadratik modelimiz bu davranışın ne kadarını açıklar?

<!--en:6f4c89ba-->
Yaklaşık yarısını. Hesse matrisinin öztabanında en üst modun çarpanı $1 - \eta\lambda_{\max}$ olup tam olarak $\lambda_{\max} > 2/\eta$ olduğunda $-1$ değerinin altına düşer. Bu koordinat ardından büyüyen genlikle işaret değiştirir ve genel eğilimi aşağı yönlü olan bir kaybın tekil adımlarda nasıl ani sıçramalar yapabildiğini açıklar. Ancak sabit bir kuadratik üzerinde bu büyüme sonsuza kaçardı. Keskinliği yeniden aşağı çeken mekanizma ise kuadratik yaklaşıklamanın dışında yatar: kuadratik modelin yok saydığı üçüncü mertebe Taylor terimi, salınımı daha düşük keskinlikli düz bölgelere doğru kademeli bir sürüklenmeye dönüştürür :cite:`Damian.Nichani.Lee.2023`. :exref:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum` numaralı alıştırma, momentum eklemenin bu kararlılık eşiğini $(2 + 2\beta)/\eta$ değerine kaydırdığını gösterir.

<!--en:8dcf4f5e-->
### Kuadratiklerden Dışbükey Fonksiyonlara

<!--en:1e769f29-->
Kuadratiklerin ötesine taşınan özellik $\kappa$ koşul sayısına olan doğrusal bağımlılıktır. Türevlenebilir bir fonksiyon teğet düzlemlerinin her birinin üzerinde veya üstünde kalıyorsa dışbükeydir; her $\mathbf{x}, \mathbf{y}$ için $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{\mu}{2}\|\mathbf{y} - \mathbf{x}\|^2$ olacak şekilde bu düzlemlerin kuadratik bir payla üzerinde kalıyorsa $\mu$-güçlü dışbükeydir; :numref:`sec_mdl-convexity` her iki kavramı da geliştirir. $f$ fonksiyonu $L$-düzgün ve $\mu$-güçlü dışbükeyse her noktada eğrilikleri $\mu$ ve $L$ olan iki kuadratik arasına sıkışır. $\lambda_{\max}/\lambda_{\min}$ oranının yerini $\kappa = L/\mu$ oranı alır ve $\eta = 1/L$ adımlı gradyan inişi şu bağıntıyı sağlar:

<!--en:733f0037-->
Bu da yine $O(\kappa\log\tfrac1\epsilon)$ iterasyon gerektirir. $f$ güçlü dışbükey olmadan düzgün ve dışbükeyse gradyan inişi yine küresel optimuma yakınsar, ancak daha yavaş olan $O(1/k)$ altdoğrusal hızıyla ilerler; dışbükeyliği tamamen bıraktığınızda ise geriye yalnızca :eqref:`eq_mdl-opt-stationarity-rate` durağanlık sınırı kalır. İspatlar dışbükeyliğe dayanır ve bu genel sınırları kuadratikler üzerinde ulaşılan daha keskin hızla da karşılaştıran :numref:`subsec_mdl-convergence-rates` içinde geliştirilir.

<!--en:49d722bd-->
## Momentum ve Hızlandırma

<!--en:a30d1252-->
Gradyan inişi $O(\kappa)$ iterasyon gerektirir, çünkü tek bir adım büyüklüğü hem en dik hem de en düz moda aynı anda uyum sağlamak zorundadır. Momentum adım başına aynı tek gradyan hesabını korur, ancak güncelleme kuralını her iki modun da aynı hızda büzülebileceği biçimde değiştirir.

<!--en:3d92a1fc-->
### Ağır Top Momentumu

<!--en:5b5bdcfc-->
Vadinin geometrisi neyin değiştirilmesi gerektiğini hemen fısıldar. Dik duvarlar boyunca ardışık gradyanlar zıt yönlere bakar (:numref:`fig_mdl-opt-gd-bowl-vs-valley` içindeki zikzaklar); dolayısıyla yakın geçmişteki gradyanların ortalamasını almak salınımı sönümler. Düz taban boyunca ise ardışık gradyanlar küçüktür ama tutarlı biçimde aynı yöne bakar; dolayısıyla bunları biriktirmek hız kazandırır. Tek bir basit mekanizma her ikisini de başarır: iterasyona belleğe sahip bir hız kazandırmak. **Ağır top momentumu** :cite:`Polyak.1964`, yalın gradyan adımını şu kural ile değiştirir:

<!--en:c166b355-->
Burada $\beta \in [0, 1)$ momentum parametresidir. $\mathbf{v}_k$ hızı, geçmiş gradyanların üstel olarak azalan bir toplamıdır. $\mathbf{v}_k = \mathbf{x}_k - \mathbf{x}_{k-1}$ olduğundan $\mathbf{v}$ hızını yok etmek eşdeğer iki adımlı biçimi verir:

<!--en:a6ffccb9-->
Her güncelleme bir gradyan adımı atar ve buna önceki yerdeğiştirmenin $\beta$ katını ekler; $\beta = 0$ seçimi olağan gradyan inişini geri verir.

<!--en:72aeae36-->
Bir kuadratik üzerinde modlar yine birbirinden ayrışır. Gradyanı $\lambda u_k$ olan tek bir modda iki adımlı güncelleme $u_{k+1} = (1 + \beta - \eta\lambda)\, u_k - \beta\, u_{k-1}$ biçimini alır; yani her iterasyon kendisinden önceki iki değere bağlıdır. Bu biçimdeki ikinci mertebe bir yineleme, sönümlü harmonik salınıcının, yani $1 - \beta$ sürtünmeli bir çanakta yuvarlanan ve sönümlemesini $\beta$ parametresinin denetlediği ağır bir topun ayrık karşılığıdır.

<!--en:3e27f3a6-->
:numref:`fig_mdl-opt-momentum-damping`, tamamı gradyan inişinin optimal $\eta = 2/11$ adımını kullanan üç rejimi $\mathrm{diag}(1, 10)$ üzerinde gösterir. Çok az momentumla yol tıpkı yalın gradyan inişi gibi zikzak çizer. Tam kararında momentumla tek bir aşmanın ardından düzgün biçimde hedefe yerleşir. Çok fazla momentumla ise top aşırı eylemsizlik taşır ve minimumun etrafında sarmal çizer. Şimdi bu üç rejimin her birine tam yakınsama hızları bağlayacak ve mümkün olan en yüksek hıza ulaşmanın daha büyük bir adım büyüklüğü de gerektirdiğini keşfedeceğiz.

<!--en:551c4325-->
![Üç çalıştırmanın da gradyan inişinin $\eta=2/11$ adımını kullandığı $\kappa=10$ vadisi $\tfrac12(x^2+10y^2)$ üzerinde ağır top yöntemi. Çok az momentum gradyan inişi gibi zikzak çizer (dik modun $1+\beta-\eta\lambda_{\max}$ katsayısı negatiftir ve negatif bir gerçel kök verir); bu adım için kritik sönümlü $\beta$ en hızlısıdır; çok fazla momentum ise minimum etrafında sarmal çizer. Optimal $0.52$ düzeyindeki $\sqrt\kappa$ hızına ulaşmak :eqref:`eq_mdl-opt-hb-tuning` içindeki daha büyük $\eta_{\mathrm{HB}}$ adımını gerektirir ve bu adımda $\beta=0.05$ ıraksar.](../img/mdl-opt-momentum-damping.svg)

<!--en:05b2d0a1-->
### $\sqrt{\kappa}$ Yasası

<!--en:dbe43576-->
Şimdi doğru $(\eta, \beta)$ çiftiyle her modun bire bir aynı $(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ hızında büzüldüğünü gösteriyoruz. $\kappa = 10$ için bu optimal çift $\beta^\star \approx 0.27$ ve $\eta_{\mathrm{HB}} \approx 0.23$ olup büzülme çarpanını gradyan inişinin $0.82$ değerinden $0.52$ değerine düşürür ve altı basamağa $69$ yerine $27$ adımda ulaşır. Dikkat çekici biçimde tüm sonuç tek bir moda ilişkin tek bir cebirsel gerçekten çıkar.

<!--en:9f2c41b3-->
**Önerme (ağır top her modu $\sqrt\beta$ hızında büzüştürür).** *$0 < \beta < 1$ olsun. $f(u) = \tfrac{\lambda}{2}u^2$ üzerinde ağır top iterasyonları $u_{k+1} = (1 + \beta - \eta\lambda)u_k - \beta u_{k-1}$ bağıntısına uyar. $(1 - \sqrt\beta)^2 \le \eta\lambda \le (1 + \sqrt\beta)^2$ sağlandığı her durumda karakteristik polinomun her iki kökünün de modülü $\sqrt\beta$ olur ve $u_0$, $u_1$ ile $\eta\lambda$ değerlerine bağlı bir $C$ sabiti için tüm $k \ge 1$ adımlarında $|u_k| \le C\,k\,\beta^{k/2}$ sağlanır. Doğrusal $k$ çarpanına yalnızca kökün katlı olduğu iki uç noktada ihtiyaç duyulur.*

<!--en:85b2d681-->
**İspat.** Yinelemeye $u_k = z^k$ deneme çözümünü yerleştirip $z^{k-1}$ ile bölerek karakteristik denklemi elde edelim:

<!--en:07bb9106-->
İki kökün çarpımı $\beta$ değeridir. $(1 + \beta - \eta\lambda)^2 - 4\beta$ diskriminantı negatif olduğunda, yani $|1 + \beta - \eta\lambda| < 2\sqrt\beta$ ya da yeniden düzenlenmiş haliyle $(1 - \sqrt\beta)^2 < \eta\lambda < (1 + \sqrt\beta)^2$ sağlandığında kökler bir karmaşık eşlenik çift oluşturur. Karmaşık eşlenik $z, \bar z$ sayıları $|z|^2 = z\bar z = \beta$ eşitliğini sağladığından $\lambda$ değerinden bağımsız olarak her iki kökün modülü de $\sqrt\beta$ olur ve $u_k = a z^k + b \bar z^k$ genel çözümü $|u_k| \le (|a| + |b|)\beta^{k/2}$ sınırını sağlar. İki uç noktada diskriminant sıfırlanır ve $(1 + \beta - \eta\lambda)/2 = \pm\sqrt\beta$ katlı gerçel kökü elde edilir. Tekrarlanan bir $z$ kökü $u_k = (a + bk)z^k$ genel çözümünü verir ve fazladan gelen $k$ çarpanını açıklar. $\blacksquare$

<!--en:035c2353-->
**Sonuç (parametre ayarı).** İki uç modu karmaşık kök aralığının tam uç noktalarına yerleştirin: $\eta\lambda_{\min} = (1 - \sqrt\beta)^2$ ve $\eta\lambda_{\max} = (1 + \sqrt\beta)^2$. Bu durumda aradaki her özdeğer aralığın içine düşer ve böylece istisnasız her modun kök modülü $\sqrt\beta$ olur. Karekök almak $\sqrt{\eta\lambda_{\max}} - \sqrt{\eta\lambda_{\min}} = 2\sqrt\beta$ ve $\sqrt{\eta\lambda_{\max}} + \sqrt{\eta\lambda_{\min}} = 2$ bağıntılarını verir. İkinci denklemi $\eta$ için çözüp birinciyi ikinciye bölmek $\sqrt\beta = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ sonucunu verir. Şu parametre ayarıyla:

<!--en:0d2ce7d5-->
ağır top yöntemi her modu şu hızda büzüştürür:

<!--en:a3abe1f7-->
Bunu :eqref:`eq_mdl-opt-optimal-step` ile karşılaştırın: momentum $\kappa$ yerine $\sqrt\kappa$ koyarak iterasyon karmaşıklığını $O(\kappa \log \tfrac1\epsilon)$ düzeyinden $O(\sqrt{\kappa} \log \tfrac1\epsilon)$ düzeyine indirir :cite:`Polyak.1964`. Sonlu $k$ değerlerinde iki uç moddaki katlı kökler mütevazı bir logaritmik ek yük getirir: hata $k\rho^k$ gibi ölçeklenir; dolayısıyla $\log(1/\rho) \approx 2/\sqrt\kappa$ ile $\epsilon$ doğruluğuna ulaşmak, asimptotik yasaya $\sqrt\kappa\log\kappa$ mertebesinde bir düzeltme ekleyen $k \approx \tfrac{\sqrt\kappa}{2}\big(\log\tfrac1\epsilon + \log k\big)$ bağıntısını çözer.

<!--en:e297c5dc-->
:numref:`fig_mdl-opt-hb-eigenvalues` bu ispatı $\kappa = 10$ için görselleştirir. Solda baskın kökün modülü tüm karmaşık kök aralığı boyunca $\sqrt\beta$ düzeyinde düz uzanır. Sağda karmaşık düzlemde her modun kök çifti tam olarak $\sqrt{\beta^\star} = 0.52$ yarıçaplı çember üzerinde yer alırken, gradyan inişinin gerçel çarpanları $\pm 0.82$ değerlerine kadar yayılır. Köklerin gerçel eksenden ayrılmasına izin veren momentum, düz modu $1 - 2/\kappa$ hızında sürünmeye mahkûm etmek yerine dik ve düz modların aynı küçük modülü paylaşmasını sağlar.

<!--en:edabf38e-->
Önerme, $\eta = 2/11$ seçiminin iki modu $\eta\lambda = 0.18$ ve $1.82$ noktalarına yerleştirdiği :numref:`fig_mdl-opt-momentum-damping` içindeki üç yörüngenin tam hızlarını da açıklar. $\beta = 0.85$ değerinde her iki mod da kesin olarak aralığın içinde kalır: büzülme hızı $\sqrt{0.85} = 0.92$ olur ve karmaşık kökler sarmal biçimli aşmayı üretir. Aralığı yavaş modu hâlâ yakalayan en küçük $\beta$ değeri olan $\beta = (1 - \sqrt{2/11})^2 \approx 0.33$, bu adım büyüklüğü için en hızlı seçimdir ve $0.57$ hızına ulaşır. $\beta = 0.05$ değerinde ise $[0.60, 1.50]$ aralığı her iki modu da kaçırır: yavaş mod $0.81$ gerçel kökünü alırken dik mod her adımda işaret değiştiren negatif bir gerçel kök alır; bu, sürekli zamanlı fiziksel bir salınıcının asla üretemeyeceği bir işaret değişimidir.

<!--en:60006109-->
![$\kappa=10$ örneği üzerinde :eqref:`eq_mdl-opt-hb-tuning` ayarıyla ağır top yöntemi. (a) Sabit $\beta$ için büyük kökün modülü, köklerin karmaşık olduğu her yerde $\sqrt\beta$ değerinde sabittir; optimal ayar iki uç modu bu aralığın uçlarına yerleştirir. (b) Karmaşık düzlemde her modun kök çifti ($\lambda$ özdeğeriyle etiketlenmiştir) $\sqrt{\beta^\star}=0.52$ yarıçaplı çember üzerinde yer alırken, gradyan inişinin çarpanları gerçel eksende $[-0.82,0.82]$ aralığına yayılır. Uç modlar katlı köklerdir ve hatadaki $k$ çarpanını üretir.](../img/mdl-opt-hb-eigenvalues.svg)

<!--en:3134804e-->
Bu $\sqrt\kappa$ teoreminin kesinlikle kuadratik fonksiyonlara özgü olduğuna dikkat edin. :citet:`Lessard.Recht.Packard.2016`, üzerinde :eqref:`eq_mdl-opt-hb-tuning` ayarlı ağır top yönteminin bazı ilklemelerden yakınsayamadığı ve iterasyonları kararlı bir limit döngüsüne hapsettiği tek boyutlu, düzgün ve güçlü dışbükey bir fonksiyon kurar (:exref:`ex_mdl-gradient-based-optimization-heavy-ball-limit-cycle` numaralı alıştırma). Dolayısıyla ağır top momentumunun derin öğrenmedeki yaygın kullanımı :cite:`Sutskever.Martens.Dahl.ea.2013`, küresel bir yakınsama teoreminden ziyade yerel kuadratik tabloya ve deneysel başarıya dayanır.

<!--en:a3c89752-->
### Nesterov İleri Bakışı

<!--en:80323b27-->
Küçük bir değişiklik küresel garantiyi geri kazandırır: gradyanı mevcut $\mathbf{x}_k$ konumunda değil, momentumun bizi taşımak üzere olduğu $\mathbf{x}_k + \beta\,\mathbf{v}_k$ ileri bakış noktasında hesaplayın. **Nesterov hızlandırılmış gradyan yöntemi** :cite:`Nesterov.1983` şu güncellemeyi uygular:

<!--en:bfc4090c-->
Hesaplama noktasındaki bu kaydırma ağır top yönteminden tek farktır. Sezgisel olarak momentum iterasyonu minimumun ötesine taşımak üzereyse ileri bakış noktasındaki gradyan şimdiden geriye, yokuş yukarı doğru bakar ve aşma gerçekleşmeden önce frene basar.

<!--en:87987171-->
**Önerme (kuadratikler üzerinde Nesterov yöntemi).** *$\kappa = L/\mu$ olsun. $\eta = 1/L$ ve $\beta = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ seçildiğinde, özdeğerleri $[\mu, L]$ aralığında yer alan bir kuadratiğin her modu modülü en fazla $1 - 1/\sqrt\kappa$ olan karakteristik köklere sahiptir ve $\lambda = \mu$ yavaş modunda katlı bir kök oluşur. Dolayısıyla hata $C\,k\,(1 - 1/\sqrt\kappa)^k$ ile üstten sınırlanır.*

<!--en:2e92f57f-->
**İspat.** $\lambda$ özdeğerli tek bir modda $a = 1 - \eta\lambda \in [0, 1 - 1/\kappa]$ yazalım. Hız güncellemesi $v_{k+1} = a\beta v_k - \eta\lambda u_k$ biçimini alır ve $u_{k+1} = a u_k + a\beta v_k$ sonucunu verir. $v_k = u_k - u_{k-1}$ koymak $u_{k+1} = (1 + \beta)a\,u_k - \beta a\,u_{k-1}$ yinelemesini üretir; bunun $z^2 - (1 + \beta)a\,z + \beta a$ karakteristik polinomunun diskriminantı $a\,[(1 + \beta)^2 a - 4\beta]$ olur. Seçtiğimiz $\beta$ için $(1 + \beta)^2 = 4\kappa/(\sqrt\kappa + 1)^2$ eşitliği geçerlidir. $a = (\kappa - 1)/\kappa$ yavaş modunda köşeli parantez $4(\kappa - 1)/(\sqrt\kappa + 1)^2 - 4\beta = 4\beta - 4\beta = 0$ değerini alır ve $(1 + \beta)a/2 = (\sqrt\kappa - 1)/\sqrt\kappa = 1 - 1/\sqrt\kappa$ noktasında katlı bir kök verir. Daha dik olan her mod daha küçük bir $a$ değerine sahiptir; bu da köşeli parantezi kesin negatif yaparak modülü $\sqrt{\beta a} < \sqrt{\beta(1 - 1/\kappa)} = 1 - 1/\sqrt\kappa$ olan karmaşık kökler (veya $a = 0$ iken $0$ noktasında kökler) üretir. $\blacksquare$

<!--en:82d7778b-->
Kuadratikler üzerinde Nesterov yönteminin büzülme çarpanı $\kappa = 10$ için $0.684$, $\kappa = 100$ için $0.900$ ve $\kappa = 1000$ için $0.968$ olup ağır top yönteminin $0.519$, $0.818$ ve $0.939$ değerlerinden biraz daha yavaştır, ancak aynı $\sqrt\kappa$ ölçeklenmesini korur. Kritik olarak ağır topun aksine Nesterov yöntemi garantilerini kuadratiklerin ötesinde de korur; bu sonuçları burada ispatsız aktarıyoruz :cite:`Nesterov.2018`. Her $\mu$-güçlü dışbükey ve $L$-düzgün fonksiyonda aynı sabit $\beta$ ile Nesterov güncellemesi $f(\mathbf{x}_k) - f^\star \le C\,(1 - 1/\sqrt\kappa)^k$ sınırını sağlar. (Birimlere dikkat edin: bu eşitsizlik uzaklığın karesi gibi ölçeklenen $f - f^\star$ fonksiyon farkını sınırlar; dolayısıyla üssü kuadratik önermesindeki üssün yarısıdır.) Güçlü dışbükey olmayan düzgün dışbükey fonksiyonlarda $\beta_k \to 1$ çizelgesi $f(\mathbf{x}_k) - f^\star = O(1/k^2)$ hızına ulaşarak gradyan inişinin $O(1/k)$ hızını iyileştirir. Üstelik boyut iterasyon sayısına kıyasla büyük olduğu sürece bu hız genel olarak geçilemez: iterasyonlarını yalnızca geçmiş gradyanlardan kuran hiçbir yöntem en kötü durumda $O(1/k^2)$ hızını veya $\sqrt\kappa$ bağımlılığını aşamaz :cite:`Nemirovski.Yudin.1983`. :exref:`ex_mdl-gradient-based-optimization-first-order-lower-bound` numaralı alıştırma bu sınırı kanıtlayan en kötü durum fonksiyonunu kurar.

<!--en:b3f46b77-->
Şimdi bölümün başında aktardığımız iterasyon sayılarını doğrulayalım. $(1, 1)$ noktasından başlayan $\mathrm{diag}(1, \kappa)$ üzerinde altı basamak kazanmak gradyan inişine yaklaşık $\tfrac{\kappa}{2}\log 10^6 \approx 6.9\,\kappa$ adıma, ağır top yöntemine ise $6.9\sqrt\kappa$ değerinden biraz fazlasına mal olmalıdır.

<!--en:e88f2e82-->
Tablo tüm öngörüleri doğrular. Gradyan inişinin $\kappa$ değerine bölünen adım sayısı $6.9$ değerinde sabit kalarak $\kappa = 1000$ için $6{,}908$ iterasyona ulaşırken ağır top yöntemi yalnızca $315$ adımda tamamlanır. Ağır top yönteminin $k/\sqrt\kappa$ oranının hafifçe yukarı sürüklendiğine ($8.5$, $9.3$, $10.0$) dikkat edin; çünkü her bir uç mod katlı bir köke sahiptir: $2\times 2$ boyutlu iterasyon matrisi yalnızca tek bir özvektöre sahip tekrarlanan özdeğerli bir Jordan bloğu oluşturur (:numref:`subsec_mdl-jordan`) ve bunun $k$. kuvveti $k$ çarpanını getirir. İyileştirilmiş $k \approx \tfrac{\sqrt\kappa}{2}(\log 10^6 + \log k)$ öngörüsü ölçümlerle yakından uyuşur ($8.6$, $9.2$, $9.8$) ve $\kappa = 10^4$ değerinde ağır top yöntemi $10.6$ oranıyla $1{,}056$ adım sürer (:exref:`ex_mdl-gradient-based-optimization-write-heavy-ball-eqref` numaralı alıştırma). Nesterov yönteminin $\kappa = 1000$ değerindeki $508$ iterasyonu, ağır topun $0.939$ çarpanına karşılık kendi $0.968$ büzülme çarpanının öngördüğü üzere tam ikisinin arasına yerleşir. Her üç yöntem de adım başına yalnızca bir gradyan hesapladığından momentumun hızlanması ek hiçbir gradyan işi gerektirmez. Bununla birlikte $\sqrt\kappa$, yalnızca gradyanların başarabileceği hızın da sınırıdır: birinci mertebe alt sınırına göre yalnızca geçmiş gradyanlardan kurulan hiçbir yöntem yüksek boyutlarda bunu geçemez. $\kappa$ bağımlılığını tamamen ortadan kaldırmak, eğriliği doğrudan modelleyen bir adım gerektirir (:numref:`sec_mdl-curvature-methods`).

<!--en:30ac03ff-->
## Özet

<!--en:f3afa704-->
Düzgünlük bir gradyan adımına ne kadar uzağa dek güvenilebileceğini sınırlar: $L$-düzgün bir amaç fonksiyonunda $\eta = 2/L$ değerine kadar iniş garanti edilir. Bir kuadratik üzerinde en iyi sabit adım her iterasyonda hatayı $(\kappa - 1)/(\kappa + 1)$ çarpanıyla büzüştürür; kararlılığı en dik mod, ilerlemeyi ise en düz mod yönettiğinden adım sayısı $\kappa$ koşul sayısıyla doğrusal büyümek zorunda kalır. Momentum her modu ortak $\sqrt\beta$ büzülme hızında eşitler ve ayarlanmış $(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ çarpanı hiçbir ek gradyan maliyeti getirmeden iterasyon sayısını $O(\kappa)$ mertebesinden $O(\sqrt\kappa)$ mertebesine indirir. Sinir ağlarında keskinlik, seçilen adım büyüklüğünün $2/\eta$ kararlılık tavanına kadar yükselir ve kuadratik model bu olguyu yalnızca kısmen açıklar. Üç soru açık kalır: bir optimize edici eğriliği doğrudan modellediğinde neler başarabilir (:numref:`sec_mdl-curvature-methods`), bir durağan noktanın küresel minimum olması ne zaman garanti edilir (:numref:`sec_mdl-convexity`) ve gradyanlar gürültülü olduğunda neler değişir (:numref:`sec_mdl-stochastic-gradient-methods`)?

<!--en:2294243a-->
## Alıştırmalar

<!--en:460959d6-->
1. **Önkoşullu iniş yönleri.** :numref:`subsec_mdl-descent-directions` içindeki önerme bir yönün uzunluğunu Öklid normuyla ölçer. Farklı bir norm seçmek farklı bir en dik iniş yönü verir.
    1. Her pozitif tanımlı $\mathbf{P}$ matrisi için $\mathbf{d} = -\mathbf{P}^{-1}\nabla f(\mathbf{x})$ vektörünün bir iniş yönü olduğunu gösterin.
    1. Uzunluğu $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\, \mathbf{d}}$ ile ölçün. $\|\mathbf{d}\|_{\mathbf{P}} = 1$ üzerinde $\nabla f(\mathbf{x})^\top \mathbf{d}$ ifadesini minimize eden yönün $-\mathbf{P}^{-1}\nabla f(\mathbf{x})$ ile orantılı olduğunu gösterin ve :numref:`sec_mdl-curvature-methods` konusu olan $-\big(\nabla^2 f(\mathbf{x})\big)^{-1}\nabla f(\mathbf{x})$ Newton yönünü geri veren $\mathbf{P}$ matrisini belirleyin. $\mathbf{u} = \mathbf{P}^{1/2}\mathbf{d}$ değişken değiştirmesi problemi Öklid durumuna indirger.
   :exlabel:`ex_mdl-gradient-based-optimization-show-that-is-de`

<!--en:3a1f2474-->
1. [code] **Düzgünlük sabitleri.** :eqref:`eq_mdl-opt-smoothness` içindeki $L$ düzgünlük sabiti $f$ fonksiyonunun eğriliğini üstten sınırlar ve lojistik kayıp için doğrudan verilerden hesaplanabilir.
    1. $f$ iki kez sürekli türevlenebilir ve $L$-düzgün olsun. Tüm $\mathbf{x}$ ve $\mathbf{v}$ için $\|\nabla^2 f(\mathbf{x})\,\mathbf{v}\| \le L\,\|\mathbf{v}\|$ olduğunu gösterin ve buradan her Hesse özdeğerinin $[-L, L]$ aralığında yer aldığı sonucuna varın. Bu sonuç :eqref:`eq_mdl-opt-smoothness` sonrasında ifade edilen eşdeğerliğin ters yönünü kurar.
    1. $\mathbf{x}_i^\top$ vektörü $\mathbf{X} \in \mathbb{R}^{n \times d}$ ($n = 200$, $d = 5$; bağımsız standart Gauss elemanlı) matrisinin $i$. satırı olmak üzere, :numref:`subsec_mdl-why-not-newton` veri hücresinde kullanacağımız `loss` fonksiyonunu $y_i = \pm 1$ etiketleri ve $\nu = 0.1$ ile ele alın:

       $$
       f(\mathbf{w}) = \frac1n \sum_{i=1}^n \log\big(1 + \exp(-y_i\, \mathbf{x}_i^\top \mathbf{w})\big) + \frac{\nu}{2}\|\mathbf{w}\|^2
       $$

       $L = \lambda_{\max}(\mathbf{X}^\top \mathbf{X})/(4n) + \nu$ değerinin geçerli bir düzgünlük sabiti olduğunu ve Hesse matrisinin bu sınıra $\mathbf{w} = \mathbf{0}$ noktasında ulaştığını gösterin.
    1. Bu $L$ sabitini standart Gauss elemanlı $200 \times 5$ boyutlu bir $\mathbf{X}$ matrisi ve $\mathbf{w}_{\mathrm{true}} = (1, -2, 1.5, 0, 2)$ için $P(y_i = 1) = 1/(1 + \exp(-\mathbf{x}_i^\top \mathbf{w}_{\mathrm{true}}))$ olasılığıyla çekilen $y_i \in \{\pm 1\}$ etiketleri için hesaplayın. Değer her çekilişte $0.4$ civarında çıkar; standart Gauss elemanlar için $\lambda_{\max}(\mathbf{X}^\top\mathbf{X})/n \approx (1 + \sqrt{d/n})^2$ yaklaşıklamasını kullanarak bunun nedenini açıklayın. $\mathbf{w} = \mathbf{0}$ başlangıcından $\|\nabla f(\mathbf{w})\| \le 10^{-10}$ düzeyine ulaşmak için $\eta = 0.5$ (referans adım) ve $\eta = 1/L$ seçimlerinin kaçar adıma ihtiyaç duyduğunu sayın. Hangisi daha hızlıdır ve $\eta = 0.5$ değeri $2/L$ sınırının altında kalır mı?
   :exlabel:`ex_mdl-gradient-based-optimization-smoothness-constants`

<!--en:93c3beac-->
1. [code] **Dördüncü dereceden fonksiyon üzerinde kırpma.** $f(x) = \tfrac14 x^4$ fonksiyonunu ve $g = x^3$ olmak üzere $x \leftarrow x - \eta \min(1, c/|g|)\, g$ kırpılmış güncellemesini alın.
    1. Tüm $x$ için, eşitlik $|x| = 2$ noktasında sağlanmak üzere $3x^2 \le 4 + |x|^3$ olduğunu, dolayısıyla $f$ fonksiyonunun $L_0 = 4$ ve $L_1 = 1$ ile :eqref:`eq_mdl-opt-relaxed-smoothness` koşulunu sağladığını gösterin. Ayrıca $L_1 = 0$ seçildiğinde hiçbir $L_0$ değerinin işe yaramadığını gösterin.
    1. Kırpılmamış iterasyonun altı adımda $6.5 \times 10^{103}$ düzeyine fırladığı adım olan $\eta = 0.3$ ve $c = 1$ ile $x_0 = 3$ noktasından kırpılmış güncellemeyi çalıştırın. Kaç adım kırpılır ve bunların her biri $x$ değerini ne kadar hareket ettirir?
    1. $\eta\, c^{2/3} < 2$ olduğu sürece kırpılmış güncellemenin sıfırdan farklı her $x_0 \neq 0$ başlangıç noktasından her adımda $|x|$ değerini küçülttüğünü gösterin. $|x| > c^{1/3}$ kırpılmış durumunu ve kırpılmamış durumu ayrı ayrı inceleyin. Neden kırpma olmadan hiçbir sabit adım bu özelliğe sahip olamaz?
   :exlabel:`ex_mdl-gradient-based-optimization-relaxed-smoothness`

<!--en:b1602e0b-->
1. **Diğer normlarda en dik iniş.** ● :exref:`ex_mdl-gradient-based-optimization-show-that-is-de` numaralı alıştırmanın (b) şıkkı uzunluğu bir iç çarpımdan türeyen $\|\cdot\|_{\mathbf{P}}$ normuyla ölçer. Bir iç çarpımdan gelmeyen normlar çok farklı biçimde en dik yönler üretir.
    1. $\|\mathbf{d}\|_\infty = 1$ ve $\|\mathbf{d}\|_1 = 1$ üzerinde $\nabla f(\mathbf{x})^\top \mathbf{d}$ ifadesinin minimize edicilerini minimal eğimleriyle birlikte bulun ve her bir minimize edicinin ne zaman tek olduğunu belirtin.
    1. Parametre, gradyanı $\mathbf{G}$ indirgenmiş $\mathbf{G} = \mathbf{U}\, \mathrm{diag}(\sigma_i)\, \mathbf{V}^\top$ tekil değer ayrışımına sahip bir matris olsun; $\mathbf{D}$ yönündeki yönlü eğim $\operatorname{tr}(\mathbf{G}^\top \mathbf{D})$ ile verilsin ve uzunluk $\|\mathbf{D}\|_2$ spektral normuyla ölçülsün. $\|\mathbf{D}\|_2 \le 1$ üzerindeki minimal eğimin $-\sum_i \sigma_i$ olduğunu ve buna Muon optimize edicisinin kendi momentum matrisine uyguladığı kutupsal çarpan (:numref:`sec_muon`) olan $\mathbf{D} = -\mathbf{U} \mathbf{V}^\top$ noktasında ulaşıldığını gösterin. $\operatorname{tr}(\mathbf{G}^\top \mathbf{D}) = \sum_i \sigma_i\, \mathbf{u}_i^\top \mathbf{D}\, \mathbf{v}_i$ biçiminde yazmak yararlı bir ilk adımdır. Bu, :citet:`Bernstein.Newhouse.2024` çalışmasının en dik iniş bakış açısıdır.
   :exlabel:`ex_mdl-gradient-based-optimization-steepest-other-norms`

<!--en:a6a20331-->
1. [code] **Ağır top: katlı kök ve $k$ çarpanı.** ● :eqref:`eq_mdl-opt-heavy-ball` ağır top yöntemini $f(u) = \tfrac{\lambda}{2} u^2$ fonksiyonuna uygulayın.
    1. Bir iterasyonu $(u_k, u_{k-1})$ durumu üzerinde doğrusal bir dönüşüm olarak yazın ve bunun $2 \times 2$ boyutlu matrisinin karakteristik polinomunun :eqref:`eq_mdl-opt-hb-char-poly` olduğunu gösterin.
    1. :eqref:`eq_mdl-opt-hb-tuning` ayarında iki uç mod $\sqrt{\beta^\star}$ ve $-\sqrt{\beta^\star}$ katlı özdeğerlerine sahiptir. Bu durumda matrisin yalnızca tek bir özvektörü bulunduğunu ve $\left(\begin{smallmatrix}\rho&1\\0&\rho\end{smallmatrix}\right)$ Jordan bloğunun $k$. kuvvetinin köşegen üzerinde $k\rho^{k-1}$ elemanına sahip olduğunu gösterin.
    1. $\|\mathbf{e}_k\| \approx k\rho^k$ ve $\log(1/\rho) \approx 2/\sqrt\kappa$ yaklaşıklamalarıyla $\epsilon = 10^{-6}$ ve $\kappa \in \{10, 100, 1000\}$ için $k = \tfrac{\sqrt\kappa}{2}\big(\log\tfrac1\epsilon + \log k\big)$ denklemini sayısal olarak çözün ve $k/\sqrt\kappa$ oranını momentum hücresindeki $8.5$, $9.3$, $10.0$ sütunuyla karşılaştırın.
    1. Momentum hücresindeki ağır top yöntemini $\kappa = 10^4$ değerinde çalıştırın ve adım sayısını kendi öngörünüzle karşılaştırın. $\kappa$ büyüdükçe $k/\sqrt\kappa$ oranının neden hiçbir zaman bir sabite yerleşmediğini açıklayın.
   :exlabel:`ex_mdl-gradient-based-optimization-write-heavy-ball-eqref`

<!--en:743268cd-->
1. [code] **Kuadratiklerin ötesinde ağır top.** ● :citet:`Lessard.Recht.Packard.2016` tek boyutlu bir fonksiyonu gradyanı üzerinden tanımlar:

   $$
   \nabla f(x) = \begin{cases} 25x, & x < 1, \\ x + 24, & 1 \le x < 2, \\ 25x - 24, & x \ge 2. \end{cases}
   $$

    1. $f$ fonksiyonunun $\mu = 1$ ile $\mu$-güçlü dışbükey ve $L = 25$ ile $L$-düzgün olduğunu gösterin.
    1. Sıfır başlangıç hızıyla $x_0 = 3.3$ noktasından $300$ adım boyunca :eqref:`eq_mdl-opt-hb-tuning` ayarlı ağır top yöntemini çalıştırın ve $\kappa = L/\mu$ olmak üzere aynı başlangıçtan $\eta = 1/L$ ve $\beta = (\sqrt{\kappa} - 1)/(\sqrt{\kappa} + 1)$ ile :eqref:`eq_mdl-opt-nesterov` Nesterov yöntemini çalıştırın. Her iki yöntem için $k$'ye karşı $x_k$ değerlerini çizin.
    1. Ağır top iterasyonları $x < 1$ parçasını iki kez, $x \ge 2$ parçasını ise bir kez ziyaret eden üç periyotlu bir döngüye yaklaşır. Bu parçalar boyunca ağır top güncellemesini üç döngü noktası için bir doğrusal sistem olarak yazın, çözün ve çözümünüzü benzetimle karşılaştırın.
    1. Ağır top çalıştırmasını $[-6, 6]$ üzerindeki bir başlangıç noktaları ızgarasından tekrarlayın ve döngüye yakalanan noktaların oranını bildirin. $f$ fonksiyonunun her parçası eğriliği $[\mu, L]$ içinde kalan bir kuadratiktir; :eqref:`eq_mdl-opt-hb-rate` arkasındaki mod başına analiz neden $f$ fonksiyonuna uygulanamaz?
   :exlabel:`ex_mdl-gradient-based-optimization-heavy-ball-limit-cycle`

<!--en:f6efc0e8-->
1. [code] **Birinci mertebe yöntemler için bir alt sınır.** ● Bu alıştırma, :citet:`Nesterov.2018` inşasını izleyerek :numref:`subsec_mdl-momentum-acceleration` içinde aktarılan :citet:`Nemirovski.Yudin.1983` sınırının $O(1/k^2)$ kısmını (düzgün dışbükey durum) türetir. Burada birinci mertebe bir yöntem, iterasyonları $\mathbf{x}_k \in \mathbf{x}_0 + \mathrm{span}\{\nabla f(\mathbf{x}_0), \ldots, \nabla f(\mathbf{x}_{k-1})\}$ koşulunu sağlayan herhangi bir algoritmadır; $\mathbf{x}_0 = \mathbf{0}$ alın. $p \le d$ için $\mathbf{A}_p \in \mathbb{R}^{d \times d}$, köşegeninde $2$ ve her iki yan köşegeninde $-1$ bulunan üç köşegenli baştaki $p \times p$ bloğu dışında sıfır olan matris olsun ve şu fonksiyonu tanımlayın:

   $$
   f_p(\mathbf{x}) = \frac{L}{4} \left( \tfrac12\, \mathbf{x}^\top \mathbf{A}_p\, \mathbf{x} - x_1 \right).
   $$

    1. $f_p$ fonksiyonunun dışbükey ve $L$-düzgün olduğunu gösterin.
    1. $\mathbf{x}$ vektörünün desteği ilk $j$ koordinat üzerindeyse $\nabla f_p(\mathbf{x})$ gradyanının desteğinin ilk $j + 1$ koordinat üzerinde kaldığını gösterin. Buradan her birinci mertebe yöntemin $k$. iterasyonunun desteğinin ilk $k$ koordinat içinde kaldığı sonucuna varın.
    1. $f_p$ fonksiyonunun minimize edicisinin elemanlarının $i \le p$ için $x_i^\star = 1 - i/(p+1)$ ve sonrasında sıfır olduğunu, minimum değerin $-\frac{L}{8}\big(1 - \frac{1}{p+1}\big)$ olduğunu ve $\|\mathbf{x}^\star\|^2 \le (p+1)/3$ sağlandığını gösterin.
    1. $2k + 1 \le d$ olsun. $f_{2k+1}$ ve $f_k$ fonksiyonları desteği ilk $k$ koordinat içinde kalan tüm vektörler üzerinde aynı değeri alır. Bu gerçeği kullanarak $f_{2k+1}$ üzerine uygulanan her birinci mertebe yöntemin, $\mathbf{x}^\star$ vektörü $f_{2k+1}$ fonksiyonunun minimize edicisi olmak üzere şu eşitsizliği sağladığını gösterin:

       $$
       f_{2k+1}(\mathbf{x}_k) - \min f_{2k+1} \;\ge\; \frac{3L\, \|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{32\,(k+1)^2}.
       $$

       İnşa $d \ge 2k + 1$ şartını gerektirdiğinden bu sınır yaklaşık olarak ilk $d/2$ iterasyonu yönetir. Sabit boyutta uzun çalıştırmalar asimptotik olarak sonunda daha iyisini yapabilir, ancak $d$ boyutu milyonları bulan sinir ağlarında bu kısıt hiçbir zaman devreye girmez.
    1. $k \in \{5, 10, 25, 50, 100, 200, 400\}$ için $d = 2k + 1$ boyutlu $f_{2k+1}$ üzerinde $\eta = 1/L$ adımlı gradyan inişini ve $j = 1, 2, \ldots$ adımlarında $\eta = 1/L$, $\beta_j = (j-1)/(j+2)$ kullanan :eqref:`eq_mdl-opt-nesterov` Nesterov güncellemesini $k$ adım çalıştırın ve her altoptimallik farkını alt sınıra bölün. $k$ büyüdükçe hangi oran sınırlı kalır?
   :exlabel:`ex_mdl-gradient-based-optimization-first-order-lower-bound`

<!--en:c7a7842b-->
1. [code] **Momentumla kararlılığın eşiği.** ●● :citet:`Cohen.Kaur.Li.ea.2021`, momentum eklendiğinde keskinliğin $2/\eta$ değerinden farklı bir eşiğe yerleştiğini bildirir.
    1. :exref:`ex_mdl-gradient-based-optimization-write-heavy-ball-eqref` numaralı alıştırmanın (a) şıkkındaki iterasyon matrisini kullanarak $0 \le \beta < 1$ ile $f(x) = \tfrac{\lambda}{2} x^2$ üzerinde :eqref:`eq_mdl-opt-heavy-ball` ağır top yönteminin ancak ve ancak $0 < \eta\lambda < 2 + 2\beta$ iken yakınsadığını gösterin. :eqref:`eq_mdl-opt-nesterov` Nesterov güncellemesi için karşılık gelen kararlılık aralığını türetin.
    1. :numref:`subsec_gd-edge-of-stability` içindeki kararlılığın eşiği deneyini, her çalıştırma için öngörülen eşiği $5$ ile $12$ arasına düşen bir adım büyüklüğü seçerek $\beta \in \{0.25, 0.5\}$ değerleriyle ağır top ve Nesterov güncellemesiyle eğitim yapacak biçimde değiştirin. Keskinliği hem $2/\eta$ hem de (a) şıkkındaki eşiğiniz karşısında izleyin.
    1. Keskinlik hangi eşiğe yerleşir? Momentumla eğitim yaparken ilkleme anında ölçülen bir keskinlikten $\eta$ seçmek açısından bu sonuç ne anlama gelir?
   :exlabel:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum`

<!--en:5e70b3c6-->
[Tartışmalar](https://d2l.discourse.group/t/36828)

<!--en:5b12aebe-->
Gradyan İnişi ve Eğrilik<br>**en dik iniş · L-düzgünlük · iniş lemması · koşul sayısı · ağır top ve Nesterov momentumu**

<!--en:8adc0246-->
::: {.slide title="Tek İniş Yönü, Üç Adım Uzunluğu"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:9d674010-->
$\mathbf{x}_0 = (2, 1)$ ($f = 7, \nabla f = (2, 10)$) noktasından başlayarak $f(x, y) = \tfrac12(x^2 + 10y^2)$ üzerinde $-\nabla f$ yönü sabitlerken $\eta$ adım uzunluğunu belirler:

<!--en:f335525c-->
- **Fazla çekingen ($\eta = 0.01$):** $f = 6.01$ ile $(1.98, 0.90)$ noktasına gider; güvenlidir ama çok yavaştır.

<!--en:54bcab67-->
- **Tam kararında ($\eta = 0.10 = 1/L$):** Dik $y$ modunu tek adımda sıfırlar ($f = 1.62$); düz $x$ modu ise adım başına $0.9\times$ çarpanıyla ilerler.

<!--en:d07795f0-->
- **Fazla atılgan ($\eta = 0.25 > 2/L$):** Dik duvarı aşarak $(1.50, -1.50)$ noktasına fırlar ($f = 12.38$) ve ıraksar.

<!--en:785823e8-->
::: {.slide title="Birinci Mertebe Taylor Modeli ve İniş Yönleri"}

<!--en:1558a39d-->
[En Dik İniş]{.kicker}

<!--en:4ad15dd3-->
Küçük $\eta > 0$ için $\|\mathbf{d}\| = 1$ birim vektörü boyunca $f$ fonksiyonunu $\mathbf{x}$ etrafında açtığımızda:

<!--en:b83b23ef-->
- **İniş yarı uzayı:** $\nabla f(\mathbf{x})^\top \mathbf{d} < 0$ koşulunu sağlayan her yön, yeterince küçük $\eta > 0$ için $f$ değerini düşürür.

<!--en:0a446eeb-->
- **Cauchy–Schwarz optimalliği:** $\nabla f(\mathbf{x})^\top \mathbf{d} \ge -\|\nabla f(\mathbf{x})\|$ sınırı tek olarak $\mathbf{d}^\star = -\nabla f(\mathbf{x}) / \|\nabla f(\mathbf{x})\|$ yönünde sağlanır.

<!--en:295b0f85-->
::: {.slide title="Sonlu Adımlar Üzerinde Yönlü Eğimlerin Karşılaştırılması"}

<!--en:1558a39d-2-->
[En Dik İniş]{.kicker}

<!--en:d5a70980-->
$(2, 1)$ noktasında $f(x, y) = \tfrac12(x^2 + 10y^2)$ üzerinde birimleştirilmiş negatif gradyan, $-\|\nabla f\| = -10.198$ yönlü eğimiyle $(-0.196, -0.981)$ vektörüdür. Kısa bir $\eta = 0.01$ adımında gerçek kayıp değişimleri $\eta \nabla f^\top \mathbf{d}$ değerini $1\%$ fark içinde izler:

<!--en:03f82dcf-->
Türevlenebilirlik tek başına yalnızca *sonsuz küçük* adımlar için iniş garanti eder. Sonlu bir $\eta > 0$ adım büyüklüğünü onaylamak için adım boyunca gradyanın kendisinin ne kadar hızlı değişebileceğini sınırlamamız gerekir.

<!--en:134dbb59-->
::: {.slide title="L-Düzgünlük ve Küresel Kuadratik Üst Sınır"}

<!--en:b16fe7c7-->
[Düzgünlük]{.kicker}

<!--en:622308cc-->
Türevlenebilir bir $f$ fonksiyonunun gradyanı $L$-Lipschitz ise ($\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\| \le L\|\mathbf{x} - \mathbf{y}\|$) bu fonksiyon **$L$-düzgündür**:

<!--en:65229589-->
- **Hesse testi:** $C^2$ fonksiyonları için $L$-düzgünlük, ancak ve ancak $\nabla^2 f(\mathbf{x})$ matrisinin tüm özdeğerleri $[-L, L]$ aralığında yer aldığında sağlanır.

<!--en:fa0b58ec-->
- **Geometrik garanti:** $f$ fonksiyonunun grafiği kendi teğet düzleminin üzerine hiçbir zaman izotropik $\tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$ parabolünden fazla çıkamaz.

<!--en:f63f3e6b-->
::: {.slide title="İniş Lemması ve 2/L Adım Tavanı"}

<!--en:b16fe7c7-2-->
[Düzgünlük]{.kicker}

<!--en:32fa87b0-->
$\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\,\mathbf{g}_k$ ($\mathbf{g}_k = \nabla f(\mathbf{x}_k)$) gradyan inişi güncellemesini kuadratik üst sınıra yerleştirmek **iniş lemmasını** verir:

<!--en:52f4830a-->
- **Doğrusal kazanç ve eğrilik cezası:** Küçük $\eta$ değerlerinde birinci mertebe $-\eta\|\mathbf{g}_k\|^2$ düşüşü baskın gelirken, en kötü durum eğrilik cezası olan $+\tfrac{L}{2}\eta^2\|\mathbf{g}_k\|^2$ terimi $\eta$ ile kuadratik büyür.

<!--en:d348b669-->
- **Kesin iniş penceresi:** $\eta(1 - L\eta/2)$ çarpanı ancak ve ancak $0 < \eta < 2/L$ olduğunda kesin pozitiftir. $\eta = 2/L$ değerinde doğrusal kazanç ile eğrilik cezası birbirini tamamen sıfırlar.

<!--en:f670969c-->
- **En kötü durum için optimal adım:** Kuadratik üst sınırı minimize etmek $\eta = 1/L$ değerini seçer ve adım başına en az $f(\mathbf{x}_{k+1}) \le f(\mathbf{x}_k) - \tfrac{1}{2L}\|\mathbf{g}_k\|^2$ azalmayı garanti eder.

<!--en:3cb4d066-->
::: {.slide title="Adım Boyunca Kuadratik Üst Sınırın Görselleştirilmesi"}

<!--en:b16fe7c7-3-->
[Düzgünlük]{.kicker}

<!--en:9803d732-->
$(2, 1)$ noktasından başlayan $f(x,y) = \tfrac12(x^2 + 10y^2)$ üzerinde $L = 10$ ve $\|\mathbf{g}_0\|^2 = 104$ değerlerine sahibiz:

<!--en:f4683ca5-->
- $\eta = 1/L = 0.1$ değerinde üst sınır $f \le 1.8$ garantisini verir ve adım $1.62$ değerine ulaşır.

<!--en:91263d23-->
- $2/L = 0.2$ ötesinde üst sınır $f(\mathbf{x}_0) = 7$ değerini aşar ve $\eta = 0.25$ seçildiğinde gerçek kayıp $12.375$ düzeyine tırmanır.

<!--en:d608d0b7-->
::: {.slide title="Dışbükeylik Olmadan Durağan Noktaları Bulma"}

<!--en:1f829d82-->
[Dışbükey Olmayan Garantiler]{.kicker}

<!--en:1b650644-->
Dışbükey olmayan yüzeylerde bile $f$ alttan $f_{\mathrm{low}}$ ile sınırlı olduğunda yalnızca iniş lemması, gradyan normunun sonsuza dek büyük kalmasını engeller:

<!--en:f6d74da4-->
- **Adım başına düşüşlerin teleskopik toplamı:** $\eta = 1/L$ değerinde iniş lemmasını $\|\mathbf{g}_k\|^2 \le 2L\big(f(\mathbf{x}_k) - f(\mathbf{x}_{k+1})\big)$ olarak yeniden düzenleyip $k = 0, \ldots, K-1$ üzerinden toplayın:
  $$\sum_{k=0}^{K-1} \|\nabla f(\mathbf{x}_k)\|^2 \le 2L\big(f(\mathbf{x}_0) - f(\mathbf{x}_K)\big) \le 2L\big(f(\mathbf{x}_0) - f_{\mathrm{low}}\big)$$

<!--en:0f81be53-->
- **Altdoğrusal durağanlık hızı:** $K$ adım üzerindeki minimum en fazla ortalama kadar olduğundan,
  $$\min_{0 \le k < K} \|\nabla f(\mathbf{x}_k)\|^2 \le \frac{2L\big(f(\mathbf{x}_0) - f_{\mathrm{low}}\big)}{K}$$

<!--en:e7121176-->
İlk $K$ iterasyonun en az biri, yalnızca $L$-düzgünlük ve amaç fonksiyonu üzerinde bir alt sınır gerektirecek biçimde $\|\nabla f(\mathbf{x}_k)\| = O(1/\sqrt{K})$ gradyan normuna sahiptir.

<!--en:164aba61-->
::: {.slide title="Durağanlık Neden Minimumu Garanti Etmez?"}

<!--en:4585c242-->
[Dışbükey Olmayan Tuzaklar]{.kicker}

<!--en:877ea37d-->
Dışbükeylik olmadan $\nabla f(\mathbf{x}) = \mathbf{0}$ koşulu bir minimumu bir eyer noktasından ayırt edemez:

<!--en:3287f79a-->
- **Eyer tuzağı:** $f(x, y) = \tfrac12 x^2 + \cos y$ fonksiyonu alttan $-1$ ile sınırlıdır ve küresel olarak $1$-düzgündür ($\nabla^2 f = \mathrm{diag}(1, -\cos y)$).

<!--en:da125a4d-->
- **Tek adımda durma:** $\eta = 1/L = 1$ ile $(1, 0)$ noktasından başlayan gradyan inişi doğrudan $\nabla f(0, 0) = \mathbf{0}$ olan $(0, 0)$ noktasına adım atar.

<!--en:8f60dbb2-->
- **Altoptimal düzlük:** Gradyan inişi, $f(0, \pi) = -1$ küresel minimumunun iki birim üzerindeki $f(0, 0) = +1$ eyer noktasında kalıcı olarak donar.

<!--en:0e41449b-->
- **Sıfır ölçülü bir rastlantı:** Yalnızca $y = 0$ doğrusu üzerindeki başlangıçlar burada sonlanır; küçük herhangi bir $y_0 \neq 0$ değerinden gradyan inişi bir minimuma kaçar.

<!--en:aa97340c-->
::: {.slide title="Geri İzlemeli Çizgi Araması ve Armijo Kuralı"}

<!--en:f4b57e7c-->
[Uyarlamalı Adım Büyüklükleri]{.kicker}

<!--en:a65dfbd5-->
$L$ bilinmediğinde veya yerel olarak değiştiğinde (örneğin $f(x) = \tfrac14 x^4$), **geri izlemeli çizgi araması** Armijo koşulu sağlanana dek ($c \in (0, 1)$) bir deneme adımını $\eta \leftarrow \eta/2$ kuralıyla yarıya böler:

<!--en:510cf596-->
- **Yeterli azalma:** Gerçek kayıp azalması doğrusal Taylor düşüşünün $c$ kesrine ulaşır ulaşmaz $\eta$ adımını kabul eder.

<!--en:3554e19a-->
- **Otomatik sonlanma:** $\eta \le 2(1-c)/L_{\mathrm{loc}}$ olduğunda testi geçmesi garanti edilir ve $L_{\mathrm{loc}}$ değerini bilmeden $\eta \ge \min(\eta_0, (1-c)/L_{\mathrm{loc}})$ adımını döndürür.

<!--en:5397076d-->
::: {.slide title="Dördüncü Dereceden Çanakta Geri İzleme ve Sabit Adım"}

<!--en:f4b57e7c-2-->
[Uyarlamalı Adım Büyüklükleri]{.kicker}

<!--en:9d711c29-->
$c = \tfrac12$ ile $x_0 = 3$ noktasından başlayan $f(x) = \tfrac14 x^4$ üzerinde $x \mapsto x(1 - \eta x^2)$ güncellemesi $|x|$ değerini ancak ve ancak $\eta x_0^2 < 2$ ($\eta < 2/9 \approx 0.22$) olduğunda büzüştürürken, $x_0 = 3$ noktasındaki yerel eğrilik $f''(3) = 27$ düzeyindedir:

<!--en:86185a52-->
Sabit bir $\eta = 0.3$ adımı (orijin yakınında güvenlidir) $x_0 = 3$ başlangıcından $6$ adımda $6.5 \times 10^{103}$ düzeyine patlar. Geri izleme ise $\eta = 0.031 < 1/27$ adımından başlar ve iterasyon sıfır yakınındaki daha düz bölgelere girdikçe $\eta$ değerini otomatik olarak iki katına çıkarır.

<!--en:46e40197-->
::: {.slide title="Kuadratik Model ve Koşul Sayısı"}

<!--en:d5f2d7c0-->
[Kuadratik Geometri]{.kicker}

<!--en:2ce7919d-->
Pozitif tanımlı $\mathbf{A} = \nabla^2 f(\mathbf{x}^\star) \succ \mathbf{0}$ Hesse matrisine sahip herhangi bir katı yerel $\mathbf{x}^\star$ minimize edicisinin yakınında $\mathbf{x}^\star$ noktasını orijine kaydırmak kanonik kuadratik modeli verir:

<!--en:c5c1f4de-->
- **Spektrum:** $0 < \lambda_{\min} = \lambda_1 \le \cdots \le \lambda_d = \lambda_{\max} = L$.

<!--en:5d5cf9bd-->
- **Koşul sayısı:** $\kappa = \lambda_{\max} / \lambda_{\min} \ge 1$ en dik eğriliğin en düz eğriliğe oranını ölçer (yumuşak çanağımızda $\kappa = 10$, bölüm kıstasında $\kappa = 1000$).

<!--en:7a6770fd-->
::: {.slide title="Skaler Özyinelemelere Spektral Ayrışma"}

<!--en:d5f2d7c0-2-->
[Kuadratik Geometri]{.kicker}

<!--en:b3282647-->
$\nabla f(\mathbf{x}) = \mathbf{A}\mathbf{x}$ olduğundan gradyan inişi $\mathbf{x}_{k+1} = (\mathbf{I} - \eta\mathbf{A})\mathbf{x}_k$ doğrusal operatörünü uygular. $\mathbf{x}_k$ vektörünü $\mathbf{A}$ matrisinin birimdik öztabanında $u_i^{(k)}$ koordinatlarıyla açmak $d$ değişkeni birbirinden tamamen ayırır:

<!--en:655459b9-->
- **Tam kararlılık tavanı:** Her mod ancak ve ancak tüm $i$ için $|1 - \eta\lambda_i| < 1$ olduğunda büzülür; bu da $0 < \eta < 2/\lambda_{\max} = 2/L$ koşulunu gerektirir. Böylece iniş lemmasının yeterli eşiği olan $2/L$, kuadratikler üzerinde aynı zamanda *kesin olarak zorunludur*.

<!--en:380f7444-->
- **Hızı spektral yarıçap belirler:** En kötü durum hata normu $\rho(\eta)^k$ hızıyla azalır; burada $\rho(\eta) = \max_i |1 - \eta\lambda_i| = \max\big(|1 - \eta\lambda_{\min}|,\, |1 - \eta\lambda_{\max}|\big)$ iki uç özdeğerle belirlenir.

<!--en:c47d427b-->
::: {.slide title="Kararlılık Sınırı Boyunca Adım Büyüklüğü Taraması"}

<!--en:d5f2d7c0-3-->
[Kuadratik Geometri]{.kicker}

<!--en:2d4d976f-->
$\mathbf{x}_0 = (1, 1)$ başlangıcından $\mathbf{A} = \mathrm{diag}(1, 10)$ üzerinde kararlılık tavanı $2/\lambda_{\max} = 0.20$ değeridir:

<!--en:0f2f8d0d-->
- $\eta = 0.10 = 1/L$ değerinde dik mod $1$ adımda kaybolur ($1 - 10\eta = 0$), ancak yavaş mod $1 - \eta = 0.90$ oranıyla sürünür.

<!--en:7acf753a-->
- $\eta = 2/11 \approx 0.182$ değerinde her iki mod da $9/11 \approx 0.818$ oranıyla ($+9/11$ ve $-9/11$) büzülerek $60$. adım hatasını iki büyüklük mertebesi düşürür.

<!--en:e19e9cb5-->
::: {.slide title="Optimal Sabit Adım Uç Modları Dengeler"}

<!--en:d5f2d7c0-4-->
[Kuadratik Geometri]{.kicker}

<!--en:d1d8cfda-->
$\lambda \mapsto |1 - \eta\lambda|$ dönüşümü $[\lambda_{\min}, \lambda_{\max}]$ üzerinde V biçimli olduğundan, $\rho(\eta)$ iki uç noktadaki büzülme büyüklükleri eşitlenerek minimize edilir:

<!--en:e2cebd80-->
- **Optimal büzülme hızı:**
  $$\rho(\eta^\star) = \frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$$

<!--en:2f34e9ee-->
- **Doğrusal iterasyon karmaşıklığı:** $\|\mathbf{x}_k\| \le \epsilon\|\mathbf{x}_0\|$ düzeyine ulaşmak $k \approx \frac{\kappa}{2}\log\frac{1}{\epsilon}$ adım sürer ($\kappa=10$ için $69$, $\kappa=1000$ için $6{,}908$).

<!--en:db51c521-->
::: {.slide title="Kararlılığın Eşiğinde Sinir Ağı Eğitimi"}

<!--en:1977ae3e-->
[Derin Öğrenme Dinamiği]{.kicker}

<!--en:db920d74-->
- **Aşamalı keskinleşme:** Derin ağlar üzerinde tam yığın gradyan inişi sırasında en büyük Hesse keskinliği $\lambda_{\max}(\nabla^2 f(\mathbf{x}_k))$, $2/\eta$ kararlılık sınırına çarpana dek yükselir ve orada gezinir.

<!--en:87430ab3-->
- **Kayıp sıçramalarının nedeni:** $\lambda_{\max} > 2/\eta$ olduğunda en üst modun $1 - \eta\lambda_{\max} < -1$ çarpanı büyüyen genlikle salınır.

<!--en:995af7ff-->
- **Kuadratiklerin ötesinde özdengeleme:** Üçüncü mertebe Taylor terimleri salınımı değişen eğriliğe bağlayarak iterasyonu $\lambda_{\max} \approx 2/\eta$ olan daha düz bölgelere yönlendirir.

<!--en:d5878e84-->
::: {.slide title="Dışbükeylik Yakınsama Garantilerini Nasıl Güçlendirir?"}

<!--en:612a075e-->
[Hız Hiyerarşisi]{.kicker}

<!--en:94274138-->
$f$ üzerine yapısal varsayımlar eklemek, gradyan inişini ($\eta = 1/L$) yerel durağanlıktan küresel optimalliğe ve geometrik yakınsamaya taşır:

<!--en:7b13f436-->
| Amaç Sınıfı | Matematiksel Varsayım | $\eta = 1/L$ İçin Garanti Edilen Hız | $\epsilon$ Doğruluğu İçin Adım Sayısı |

<!--en:c1468507-->
| **Düzgün dışbükey olmayan** | $\nabla f$ fonksiyonu $L$-Lipschitz, $f \ge f_{\mathrm{low}}$ | $\min_{k < K}\|\nabla f(\mathbf{x}_k)\|^2 \le \frac{2L(f_0 - f_{\mathrm{low}})}{K}$ | $\|\nabla f\| \le \epsilon$ için $O(1/\epsilon^2)$ |

<!--en:b5cf2347-->
| **Düzgün dışbükey** | $L$-düzgün ve $\nabla^2 f(\mathbf{x}) \succeq \mathbf{0}$ | $f(\mathbf{x}_k) - f^\star \le \frac{L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{2k}$ | $f - f^\star \le \epsilon$ için $O(1/\epsilon)$ |

<!--en:71e414ea-->
| **Güçlü dışbükey** | $\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$ ($\kappa = L/\mu$) | $f(\mathbf{x}_k) - f^\star \le (1 - 1/\kappa)^k(f_0 - f^\star)$ | $O(\kappa \log(1/\epsilon))$ |

<!--en:8e11488b-->
| **$\eta^\star$ ile kuadratik** | $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, $\eta^\star = \frac{2}{\mu + L}$ | $f(\mathbf{x}_k) - f^\star \le \bigl(\frac{\kappa - 1}{\kappa + 1}\bigr)^{2k}(f_0 - f^\star)$ | $f - f^\star$ için $\approx \frac{\kappa}{4}\log(1/\epsilon)$ |

<!--en:b81f2fe0-->
::: {.slide title="Ağır Top Momentumu: Belleğe Sahip Hız"}

<!--en:331a968b-->
[Momentum]{.kicker}

<!--en:e24ed384-->
Gradyan inişi $O(\kappa)$ adım sürer, çünkü belleksiz bir adım düz yönleri aç bırakmadan dik salınımları sönümleyemez. Polyak'ın **ağır top momentumu**, üstel ağırlıklı bir $\mathbf{v}_k$ hızı tutar ve $\mathbf{x}_{k+1} = \mathbf{x}_k + \mathbf{v}_{k+1}$ güncellemesini uygular:

<!--en:faff339e-->
- **İki adımlı yineleme:** $\mathbf{v}_k = \mathbf{x}_k - \mathbf{x}_{k-1}$ hızını yok etmek $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\nabla f(\mathbf{x}_k) + \beta(\mathbf{x}_k - \mathbf{x}_{k-1})$ bağıntısını verir.

<!--en:48d9cbf3-->
- **Çifte etki:** Dik duvarlar boyunca zıt yönlü gradyanlar birbirini götürür; düz taban boyunca aynı yönlü gradyanlar hız biriktirir.

<!--en:87de0bb8-->
::: {.slide title="Momentum Modunun Karakteristik Polinomu"}

<!--en:e4b5ea71-->
[Momentum Analizi]{.kicker}

<!--en:918df085-->
Bir $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ kuadratiğinin öztabanında $\lambda$ özdeğerli her $u_k$ modu $u_{k+1} = (1 + \beta - \eta\lambda)u_k - \beta u_{k-1}$ ikinci mertebe doğrusal yinelemesine uyar. $u_k = z^k$ koymak karakteristik denklemi verir:

<!--en:7c0f438d-->
- **Karmaşık eşlenik kök rejimi:** $(1 + \beta - \eta\lambda)^2 - 4\beta$ diskriminantı şu aralıkta pozitif değildir:
  $$(1 - \sqrt{\beta})^2 \le \eta\lambda \le (1 + \sqrt{\beta})^2$$

<!--en:0d95b1e5-->
- **Eşitlenmiş kök modülü:** $z, \bar{z}$ kökleri karmaşık eşlenik olduğunda çarpımları sabit terim olan $z\bar{z} = |z|^2 = \beta$ değerine eşittir; dolayısıyla **$\lambda$ değerinden bağımsız olarak her iki kökün de modülü $|z| = \sqrt{\beta}$ olur**.

<!--en:fbc84172-->
- **Uç noktalarda katlı kökler:** $\eta\lambda = (1 \pm \sqrt{\beta})^2$ sınırlarının ikisinde de tekrarlanan $z = \pm\sqrt{\beta}$ gerçel kökü doğrusal bir çarpan getirerek $|u_k| \le C\,k\,\beta^{k/2}$ sınırını doğurur.

<!--en:276c8073-->
::: {.slide title="Optimal Ağır Top Ayarı ve √κ Yasası"}

<!--en:e4b5ea71-2-->
[Momentum Analizi]{.kicker}

<!--en:532cab75-->
$\lambda_{\min}$ ve $\lambda_{\max}$ uç özdeğerlerini karmaşık kök aralığının tam uç noktalarına, yani $\eta\lambda_{\min} = (1 - \sqrt{\beta})^2$ ve $\eta\lambda_{\max} = (1 + \sqrt{\beta})^2$ konumlarına yerleştirmek, $\eta_{\mathrm{HB}} = 4 / (\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}})^2$ adım büyüklüğüyle her modu $\sqrt{\beta^\star}$ yarıçaplı çember üzerine zorlar:

<!--en:f57e51b6-->
- **Hızlandırılmış büzülme hızı:** Her mod şu hızda büzülür:
  $$\rho_{\mathrm{HB}} = \sqrt{\beta^\star} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \approx 1 - \frac{2}{\sqrt{\kappa}}$$

<!--en:ffa67498-->
- **Hızlanma:** İterasyon karmaşıklığı $O(\kappa\log\tfrac{1}{\epsilon})$ mertebesinden $O(\sqrt{\kappa}\log\tfrac{1}{\epsilon})$ mertebesine düşer.

<!--en:7b77af16-->
::: {.slide title="Nesterov Hızlandırması ve Küresel Garantiler"}

<!--en:fbc4ca8c-->
[Hızlandırılmış Yöntemler]{.kicker}

<!--en:9d86986d-->
**Nesterov hızlandırılmış gradyan yöntemi**, $\nabla f$ gradyanını $\tilde{\mathbf{x}}_k = \mathbf{x}_k + \beta\mathbf{v}_k$ ileri bakış noktasında hesaplar:

<!--en:52deeb4f-->
- **İleri bakışlı frenleme:** Momentum iterasyonu yokuş yukarı taşıyorsa $\nabla f(\tilde{\mathbf{x}}_k)$ geriye doğru bakar ve hedefi aşmadan *önce* fren yapar.

<!--en:6fbfbee4-->
- **Minimaks optimal hızlar:** Tüm $L$-düzgün ve $\mu$-güçlü dışbükey amaç fonksiyonlarında küresel olarak $O(\sqrt{\kappa}\log(1/\epsilon))$, düzgün dışbükey amaç fonksiyonlarında ise (Nemirovski–Yudin alt sınırıyla eşleşen) $O(1/k^2)$ hızına ulaşır.

<!--en:9f8aa561-->
::: {.slide title="κ Boyunca İterasyon Ölçeklenmesinin Kıyaslanması"}

<!--en:63718f6d-->
[Deneysel Doğrulama]{.kicker}

<!--en:58a88bb3-->
$(1, 1)$ başlangıcından $\mathrm{diag}(1, \kappa)$ üzerinde $\|\mathbf{x}_k\| \le 10^{-6}\|\mathbf{x}_0\|$ düzeyine ulaşmak için gereken tam iterasyon sayısını ölçmek, doğrusal $\kappa$ ile $\sqrt{\kappa}$ ölçeklenme yasalarını doğrular:

<!--en:68e0af14-->
- **Gradyan inişi** $k/\kappa \approx 6.9$ oranında sabit kalır ($\kappa = 1000$ için $6{,}908$ adım).

<!--en:349bfd98-->
- **Ağır top** $\kappa = 1000$ için $315$ adımda biter; Jordan bloğunun katlı kök çarpanı $k\rho_{\mathrm{HB}}^k$ nedeniyle $k/\sqrt{\kappa}$ oranı hafifçe kayar ($8.5$ $\to$ $10.0$) ve $k \approx \frac{\sqrt{\kappa}}{2}(\log 10^6 + \log k)$ öngörüsüyle eşleşir.

<!--en:feabfc93-->
::: {.slide title="Kavram Kontrolü: Adım Büyüklükleri ve Momentum Hızları"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:500bb39c-->
Özdeğerleri $\lambda_{\min} = 1$, $\lambda_{\max} = 100$ ($\kappa = 100$) olan $f(x_1, x_2) = \tfrac12(x_1^2 + 100\,x_2^2)$ kuadratik amaç fonksiyonunu ele alın:

<!--en:afa3b209-->
1. Gradyan inişi için maksimum kararlı öğrenme oranı, optimal sabit $\eta^\star$ adımı ve adım başına $\rho(\eta^\star)$ büzülme çarpanı nedir?

<!--en:3abbe8ed-->
2. $\|\mathbf{x}_k\|$ normunu $10^{-6}$ çarpanıyla küçültmek için yaklaşık kaç gradyan inişi adımı gerekir?

<!--en:78cc9e20-->
3. Ayarlanmış ağır top momentumu hangi $\rho_{\mathrm{HB}}$ büzülme çarpanına ulaşır ve (katlı kök logaritmik terimi dahil) yaklaşık kaç adıma ihtiyaç duyar?

<!--en:fa08144f-->
**Yanıtlar:** **(1)** Kararlılık tavanı: $2/L = 0.02$. Optimal adım: $\eta^\star = 2/(1 + 100) = 2/101 \approx 0.0198$. Büzülme çarpanı: $\rho(\eta^\star) = 99/101 \approx 0.9802$. **(2)** $\log(10^6)/\log(101/99) \approx \frac{100}{2}\ln(10^6) \approx 691$ adım. **(3)** $\sqrt{\kappa} = 10$ ile $\rho_{\mathrm{HB}} = (10 - 1)/(10 + 1) = 9/11 \approx 0.818$. Saf geometrik azalma $69$ adım öngörür; $k\rho_{\mathrm{HB}}^k$ katlı kök çarpanı ise $\frac{\sqrt{\kappa}}{2}\ln k \approx 24$ adım ekleyerek ölçülen $93$ adımla eşleşir.

<!--en:fdd970e4-->
::: {.slide title="Özet: Birinci Mertebe Yöntemler ve Eğrilik"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:96a945e3-->
| Yöntem / Kavram | Adım Kuralı / Formül | Büzülme / Garanti | Temel Çıkarım |

<!--en:0a0b4b5e-->
| **İniş lemması** | $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\mathbf{g}_k$, $0 < \eta < 2/L$ | $\Delta f \le -\eta(1 - L\eta/2)\|\mathbf{g}_k\|^2$ | En dik $L$ eğriliği güvenli adımı $2/L$ ile sınırlar |

<!--en:af29671f-->
| **Geri izleme (Armijo)** | $f(\mathbf{x} - \eta\mathbf{g}) \le f(\mathbf{x}) - c\eta\|\mathbf{g}\|^2$ olana dek $\eta$ değerini yarıya böl | $\eta \ge \min(\eta_0, (1-c)/L_{\mathrm{loc}})$ bulur | $L$ bilinmeden yerel eğriliğe uyum sağlar |

<!--en:afbea15c-->
| **Optimal sabit adımlı GD** | $\eta^\star = \frac{2}{\lambda_{\min} + \lambda_{\max}}$ | $\rho_{\mathrm{GD}} = \frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$ | İterasyon sayısı $\kappa = L/\mu$ ile doğrusal büyür |

<!--en:e05fbbf9-->
| **Ağır top momentumu** | $\mathbf{v}_{k+1} = \beta^\star\mathbf{v}_k - \eta_{\mathrm{HB}}\mathbf{g}_k$ | $\rho_{\mathrm{HB}} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \approx 1 - \frac{2}{\sqrt{\kappa}}$ | Karmaşık kökler tüm modları $\sqrt{\beta^\star}$ modülünde eşitler |

<!--en:f12bf86d-->
| **Nesterov ileri bakışı** | $\mathbf{v}_{k+1} = \beta\mathbf{v}_k - \frac{1}{L}\nabla f(\mathbf{x}_k + \beta\mathbf{v}_k)$ | $\rho_{\mathrm{NAG}} = 1 - \frac{1}{\sqrt{\kappa}}$ ($\mu=0$ ise $O(1/k^2)$) | Kuadratiklerin ötesinde küresel olarak optimal $O(\sqrt{\kappa})$ hızına ulaşır |
