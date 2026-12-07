<!--en:9042de8d-->
# Çok Değişkenli Kalkülüs

<!--en:d665c952-->
Bir önceki bölümde diğer tüm ağırlıkları sabit tutarak kayıp fonksiyonunu tek bir ağırlığın fonksiyonu olarak inceledik. Gerçek eğitim hiçbir zaman bu biçimde çalışmaz. Gradyan inişinin her adımı tüm ağırlıkları aynı anda oynatır; dolayısıyla kaybın ortak bir harekete nasıl tepki verdiğini ve hangi ortak hareketin onu en hızlı aşağı çektiğini bilmemiz gerekir. Ağırlık başına birer tane olmak üzere bir milyon ayrı eğime sahip olmak tek başına bu iki sorunun hiçbirini yanıtlamaz.

<!--en:9609d42b-->
Buna karşın mütevazı tek bir varsayım altında söz konusu eğimler her iki soruyu da yanıtlar. Kayıp türevlenebilir olduğunda, *gradyan* adı verilen eğimler vektörü her küçük ortak hareketin etkisini birinci mertebede tek seferde öngörür ve en dik artış yönünü gösterir. Daha ileri gidip yerel bir minimumu bir eyer noktasından ayırt etmek içinse yüzeyin nasıl büküldüğünü ölçen ikinci türevlerden oluşan simetrik bir tabloya, yani *Hesse matrisine* ihtiyaç duyarız. Bu bölüm, bu iki nesnenin çok değişkenli bir fonksiyon hakkında bize neler söylediğini geliştirir. Bir programın büyük bir ağ için gradyanı fiilen nasıl hesapladığı ise ayrı bir problemdir ve hemen ardından :numref:`sec_mdl-chain-rule-graphs` içinde ele alınacaktır.

<!--en:e339dc63-->
:numref:`sec_calculus` türev alma kurallarını daha önce ifade etmiş ve gradyanı işe koşmuştu. Burada, tıpkı :numref:`sec_mdl-single_variable_calculus` içinde tek değişken için yaptığımız gibi temelleri kuruyoruz: doğrusal yaklaşıklamanın ne zaman geçerli olduğunu ve ikinci türevlerin kritik noktaları nasıl sınıflandırdığını kanıtlayacağız. Tüm bölümü iki sonuç taşır: çok değişkenli doğrusal model ve ikinci türev testi. Teğet düzlemler üzerine kısa alt bölüm ile Lagrange çarpanlarına ilişkin kapanış konusu ilk okumada güvenle atlanabilir. Bölüm boyunca her fikri ortak bir örnek üzerinde sınayacağız: $(0, \log 2)$ noktasında hesaplanan iki değişkenli $f(x, y) = \log(e^x + e^y)$ log-sum-exp fonksiyonu. Bunun gradyanının tanıdık softmax olduğu ortaya çıkacaktır.

<!--en:b50c0c6c-->
## Kısmi Türevler ve Gradyan

<!--en:7133f178-->
### Kısmi Türevler

<!--en:5dc90f87-->
$w_1$ dışındaki her ağırlığı dondurursak kayıp tek değişkenli bir fonksiyona dönüşür. Bunun olağan türevi :numref:`sec_calculus` içinden tanıdığımız $\partial\ell/\partial w_1$ *kısmi türevidir*: geometrik olarak yalnızca $w_1$ değiştirilerek elde edilen tek boyutlu $\ell$ grafiği kesitinin eğimidir. Tıpkı tek değişkenli kalkülüste olduğu gibi bu eğim, yalnızca $w_1$ içindeki küçük bir $\epsilon_1$ değişiminin etkisini öngörür:

<!--en:75602cac-->
Ortak örneğimiz olan $f(x, y) = \log(e^x + e^y)$ fonksiyonunun kısmi türevlerini hesaplayalım. $y$ değişkenini sabit tutup $x$ değişkenine göre türev almak $\partial f/\partial x = e^x/(e^x+e^y)$ verir; simetri gereği $\partial f/\partial y = e^y/(e^x+e^y)$ olur. $(0, \log 2)$ noktasında $e^x = 1$ ve $e^y = 2$ olduğundan $f(0, \log 2) = \log 3 \approx 1.0986$, $\partial f/\partial x = \tfrac13$ ve $\partial f/\partial y = \tfrac23$ bulunur. Başka bir deyişle, tek başına $y$ değişkenini oynatmak $f$ değerini tek başına $x$ değişkenini oynatmaktan iki kat hızlı yükseltir.

<!--en:7a74358f-->
### Türevlenebilirlik ve Gradyan

<!--en:21c17cf5-->
Kısmi türevler bize her seferinde bir koordinat ekseni boyunca eğimi verir. Ancak tüm koordinatlar birlikte hareket ettiğinde, örneğin $(0, \log 2)$ noktasından $\boldsymbol{\epsilon} = (0.01, -0.03)$ adımıyla ilerlediğimizde ne olacağını kendiliğinden söylemezler. Koordinat bazındaki iki değişimin doğrudan toplanarak $\tfrac13 \cdot 0.01 + \tfrac23 \cdot (-0.03)$ vereceğini tahmin etmek caziptir. Ne var ki bu tahmin aslında $f$ fonksiyonunun söz konusu nokta yakınında nasıl davrandığına dair güçlü bir iddiadır ve bir varsayım gerektirir.

<!--en:5cf303bd-->
Bu varsayım, $\mathbf{w}$ yakınında $\ell$ fonksiyonunun adım büyüklüğünden daha hızlı sıfırlanan bir hata payına kadar doğrusal görünmesidir. Biçimsel olarak, aşağıdaki koşulu sağlayan doğrusal bir $\Lambda$ dönüşümü varsa $\ell$ fonksiyonu $\mathbf{w}$ noktasında *türevlenebilirdir* deriz:

<!--en:866dcc0f-->
burada $o(\|\boldsymbol{\epsilon}\|)$, $\|\boldsymbol{\epsilon}\|$ normuna bölündüğünde $\boldsymbol{\epsilon} \to \mathbf{0}$ iken sıfıra yakınsayan herhangi bir kalan terimi gösterir.

<!--en:5f3438e4-->
Böyle bir doğrusal $\Lambda$ dönüşümü var olduğunda kısmi türevler onu bütünüyle belirler. :eqref:`eq_mdl-differentiable` içinde $\boldsymbol{\epsilon} = h\mathbf{e}_i$ koyup her iki tarafı $h$ değerine bölmek ve $h \to 0$ limitine geçmek $\Lambda(\mathbf{e}_i) = \partial\ell/\partial w_i$ eşitliğini zorunlu kılar. $\Lambda$ doğrusal olduğundan herhangi bir ortak $\boldsymbol{\epsilon}$ adımı üzerindeki etkisi de kesinleşmiş olur:

<!--en:9f29497a-->
Kısmi türevlerden oluşan bu $\nabla_{\mathbf{w}}\ell$ sütun vektörüne $\ell$ fonksiyonunun *gradyanı* adını veririz. Bunu :eqref:`eq_mdl-differentiable` içinde yerine koymak çok değişkenli doğrusal yaklaşıklamayı verir:

<!--en:036a5e0b-->
Bunu tek değişkenli $f(x+\epsilon) \approx f(x) + \epsilon f'(x)$ yaklaşıklamasıyla karşılaştırın: skaler eğimin yerini bir vektörün, olağan çarpmanın yerini ise iç çarpımın alması dışında yapı bire bir aynıdır. Gradyan, bir adımla iç çarpımı alındığında $\ell$ içindeki birinci mertebeden değişimi veren tek vektördür. Bir gradyanı düşünmenin tüm yolları arasında akılda tutulması gereken budur. Bu kitap boyunca gradyanı bir sütun vektörü olarak ele alıyoruz.

<!--en:9064f264-->
$(0, \log 2)$ noktasındaki ortak örneğimize dönersek $\nabla f = [\tfrac13, \tfrac23]^\top$ olduğunu biliyoruz. :eqref:`eq_mdl-nabla_use` içinde $\boldsymbol{\epsilon} = (0.01, -0.03)$ koyduğumuzda $f(0.01, \log 2 - 0.03) \approx \log 3 + \tfrac13 \cdot 0.01 - \tfrac23 \cdot 0.03 \approx 1.081946$ öngörüsünü elde ederiz. *Her* $(x, y)$ noktasında $\nabla f$ vektörünün iki elemanının da pozitif olduğuna ve toplamlarının bire eşit olduğuna dikkat edin: log-sum-exp fonksiyonunun gradyanı, elemanları $e^x/(e^x+e^y)$ ve $e^y/(e^x+e^y)$ olan $\mathbf{p} = \operatorname{softmax}(x, y)$ softmax vektörüdür.

<!--en:95cb5786-->
Türevlenebilirliğin neden kısmi türevlerin salt varlığından fazlasını istediğine bakmak için bir an durmaya değer. $f(0, 0) = 0$ ile tanımlanan $f(x, y) = 2xy/(x^2+y^2)$ fonksiyonunu düşünelim. Her iki koordinat ekseni boyunca $f$ özdeş olarak sıfır olduğundan orijindeki her iki kısmi türev de $0$ çıkar ve olası tek doğrusal model olarak sabit $0$ fonksiyonu kalır. Gelgelelim $x = y \neq 0$ köşegeni boyunca orijine ne kadar yaklaşırsak yaklaşalım $f(x, x) = 1$ olur; dolayısıyla orada hiçbir doğrusal yaklaşıklama geçerli olamaz. Burada $f$ orijinde sürekli bile değildir; üstelik :exref:`ex_mdl-multivariable-calculus-no-gradient` alıştırması sürekli bir fonksiyonun bile tüm kısmi türevlere sahip olup yine de türevlenemez olabileceğini gösterir.

<!--en:4bb642c6-->
Neyse ki :eqref:`eq_mdl-differentiable` tanımını doğrudan kontrol etmemiz nadiren gerekir. Kullanışlı bir yeter koşul, tüm kısmi türevlerin $\mathbf{w}$ komşuluğunda var olması ve $\mathbf{w}$ noktasında sürekli olmasıdır :cite:`Rudin.1976`. Log-sum-exp fonksiyonunun kısmi türevleri her yerde sürekli olduğundan fonksiyon her yerde türevlenebilirdir.

<!--en:00caad63-->
Türevlenebilirlik tanımı yalnızca yaklaşıklama hatasının $o(\|\boldsymbol{\epsilon}\|)$ olduğunu, yani $\|\boldsymbol{\epsilon}\|$ normundan daha hızlı küçüldüğünü vaat eder. Peki uygulamada ne kadar daha hızlı küçülür? Bir sonraki hücreyi çalıştırmadan önce $\boldsymbol{\epsilon} = (0.01, -0.03)$ adımını on kat küçülttüğümüzde doğrusal modelin hatasının hangi çarpanla küçüleceğini tahmin edin. Aşağıdaki deney bunu yalın NumPy ile sınar.

<!--en:e161ad41-->
$\|\boldsymbol{\epsilon}\| \approx 0.03$ büyüklüğünde doğrusal model gerçek değeri $1.79 \times 10^{-4}$ kadar (yalnızca virgülden sonraki dördüncü basamakta) kaçırır ve adımdaki her on katlık küçülme farkı yüz kat daraltır. Bu da hatanın adım cinsinden ikinci mertebeden olduğu anlamına gelir ki bu, tek başına türevlenebilirliğin garanti ettiğinden çok daha sıkı bir sınırdır. Birazdan Hesse matrisi bu farkı yüksek doğrulukla öngörmemizi sağlayacaktır (:numref:`subsec_mdl-second-order-taylor`).

<!--en:f2122ebd-->
### Yönlü Türevler

<!--en:fab1b612-->
Şimdiye dek gradyanı küçük adımları öngörmek için kullandık. Gradyan aynı zamanda yalnızca koordinat eksenleri boyunca değil, istenen herhangi bir yön boyunca tam anlık eğimi de verir. Herhangi bir $\mathbf{u}$ birim vektörünü alın, :eqref:`eq_mdl-nabla_use` içinde $\boldsymbol{\epsilon} = h\mathbf{u}$ koyun, ifadeyi $h$ değerine bölün ve $h \to 0$ limitine geçin. $o(\|h\mathbf{u}\|)$ kalanı sıfırlanır ve geriye şu kalır:

<!--en:66f78010-->
Soldaki limit $\ell$ fonksiyonunun $\mathbf{u}$ yönündeki *yönlü türevidir*; sağ taraf ise bunun gradyanın $\mathbf{u}$ üzerine izdüşümünden ibaret olduğunu söyler. Böylece tek bir vektör olası her yöndeki eğimi aynı anda kodlar.

<!--en:5d5cd1b1-->
$(0, \log 2)$ noktasındaki ortak örneğimiz için seçilen üç yön olası davranış yelpazesinin tamamını sergiler. $\mathbf{u} = (1, 1)/\sqrt{2}$ köşegeni boyunca eğim $(\tfrac13 + \tfrac23)/\sqrt{2} = 1/\sqrt{2} \approx 0.707$ olur. Aslına bakılırsa bu eğim *her* noktada aynıdır; çünkü $f(x+t, y+t) = \log\bigl(e^t(e^x+e^y)\bigr) = f(x, y) + t$ özdeşliği gereği köşegen boyunca $\sqrt{2}\,t$ mesafe ilerlemek $f$ değerini her zaman $t$ kadar artırır. Doğrudan gradyanın tersine, yani $\mathbf{u} = -(1, 2)/\sqrt{5}$ yönüne dönmek $-(\tfrac13 + \tfrac43)/\sqrt{5} = -\sqrt{5}/3 \approx -0.745$ eğimini verir. Son olarak $\mathbf{u} = (2, -1)/\sqrt{5}$ yönünde eğim $(\tfrac23 - \tfrac23)/\sqrt{5} = 0$ çıkar; yani birinci mertebede $f$ o yönde hiç değişmez.

<!--en:a4ad7a20-->
## Gradyanların Geometrisi

<!--en:500b6622-->
### En Dik İniş

<!--en:d27dcf6d-->
Gradyan inişi (:numref:`sec_linear_regression`), parametreleri kaybın en hızlı düştüğü yönde kısa bir mesafe kaydırır. :eqref:`eq_mdl-directional-derivative` uyarınca $\mathbf{v}\cdot\nabla\ell$ izdüşümü olabildiğince negatif olan $\mathbf{v}$ birim vektörünü arıyoruz. :numref:`sec_calculus` bu yönü $\mathbf{v}$ ile gradyan arasındaki açının kosinüsünden belirlemişti; Cauchy–Schwarz eşitsizliği çok daha duru bir ispat sunar ve yönün tek olduğunu doğrular.

<!--en:e8815def-->
**Önerme (en dik çıkış ve iniş).** *$\nabla \ell \neq \mathbf{0}$ olan herhangi bir noktada tüm $\mathbf{v}$ birim vektörleri arasında $\mathbf{v}\cdot\nabla \ell$ yönlü türevini $\mathbf{v} = \nabla\ell/\|\nabla\ell\|$ seçimi en büyük, $\mathbf{v} = -\nabla\ell/\|\nabla\ell\|$ seçimi ise en küçük yapar. Böylece $+\nabla \ell$ en dik çıkış yönü, $-\nabla \ell$ ise en dik iniş yönüdür.*

<!--en:d5b6b0f0-->
**İspat.** Cauchy–Schwarz eşitsizliği (:numref:`sec_mdl-geometry-linear-algebraic-ops`), eşitlik ancak ve ancak $\mathbf{v}$ ile $\mathbf{g}$ aynı doğrultuda olduğunda sağlanmak üzere $|\mathbf{v}\cdot\mathbf{g}| \le \|\mathbf{v}\|\|\mathbf{g}\|$ olduğunu söyler. Birim uzunluklu bir $\mathbf{v}$ vektörü ve $\mathbf{g} = \nabla \ell$ için bu eşitsizlik şöyle yazılır:

<!--en:e1cca1c3-->
Her bir sınıra $\nabla \ell$ ile aynı doğrultudaki tek bir birim vektör ulaşır: üst sınıra $\mathbf{v} = \nabla \ell/\|\nabla \ell\|$, alt sınıra ise $\mathbf{v} = -\nabla \ell/\|\nabla \ell\|$. $\blacksquare$

<!--en:46f8d59e-->
$(0, \log 2)$ noktasındaki ortak örneğimizde en dik iniş yönü $-(1, 2)/\sqrt{5}$ olup eğimi az önce hesapladığımız üç eğim arasında en negatifi olan $-\|\nabla f\| = -\sqrt{5}/3 \approx -0.745$ değeridir. $-\nabla_{\mathbf{w}} \ell$ boyunca bir adım atmak tanıdık gradyan inişi güncellemesini verir:

<!--en:20cbf4ef-->
Güncellemenin gradyanı normalleştirmediğine dikkat edin. Adım uzunluğu $\eta\|\nabla\ell\|$ olup minimum yakınında gradyan küçüldükçe kendiliğinden küçülür.

<!--en:5472a183-->
Önermedeki "birim" sözcüğünün birim *Öklid* uzunluğu anlamına geldiğini ve bunun bir doğa yasası değil bir modelleme tercihi olduğunu gözden kaçırmak kolaydır. Bunun yerine adımın her koordinatını büyüklükçe en fazla bir olacak biçimde kısıtlarsak en dik iniş adımı koordinat koordinat uygulanan $-\operatorname{sign}(\nabla \ell)$ olur. $(0, \log 2)$ noktasında bu adım $(-1, -1)$ olup $-(\tfrac13 + \tfrac23) = -1$ eğimini verir. Güncellemenin her koordinatını kendi ölçeğinin hareketli bir tahminine bölen (:numref:`chap_optimization`) Adam gibi uyarlamalı optimize ediciler, Öklid anlamındaki en dik inişten çok bu işaret adımına benzer biçimde davranır. :exref:`ex_mdl-gradient-based-optimization-steepest-other-norms` alıştırması diğer normlar altındaki en dik inişi inceler.

<!--en:73afaf3f-->
### Gradyanlar ve Düzey Kümeleri

<!--en:7da5b9ec-->
Adımlardan hiç söz etmeden doğrudan bir eşyükselti haritası üzerinden de gradyanı okuyabiliriz. $\ell$ fonksiyonunun bir *düzey kümesi*, $\ell$ değerinin sabit bir $c$ sayısına eşit olduğu tüm noktaların kümesidir. Düzey kümesi boyunca hareket etmek $\ell$ değerini sabit tuttuğundan herhangi bir teğet yönündeki yönlü türevin sıfır olması beklenir.

<!--en:dde884f0-->
**Önerme (gradyanlar düzey kümelerine diktir).** *$\ell$ fonksiyonu $\mathbf{x}$ noktasında türevlenebilir olsun. Bu durumda $\nabla \ell(\mathbf{x})$, $\mathbf{x}$ noktasından geçen $\{\mathbf{x}' : \ell(\mathbf{x}') = c\}$ düzey kümesine $\mathbf{x}$ noktasında teğet olan her yöne diktir.*

<!--en:2e27f53d-->
**İspat.** Düzey kümesinin içinde yatan ve $\boldsymbol{\gamma}(0) = \mathbf{x}$ koşulunu sağlayan türevlenebilir bir $\boldsymbol{\gamma}(t)$ eğrisi için $\mathbf{v} = \boldsymbol{\gamma}'(0)$ oluyorsa $\mathbf{v}$ vektörü $\mathbf{x}$ noktasında düzey kümesine *teğettir*. Böyle bir eğri boyunca her $t$ için $\ell(\boldsymbol{\gamma}(t)) = c$ sağlandığından, $t \mapsto \ell(\boldsymbol{\gamma}(t))$ fonksiyonunun $t = 0$ noktasındaki türevi sıfır olmalıdır. Birinci mertebede $\boldsymbol{\gamma}(t) = \mathbf{x} + t\mathbf{v} + o(t)$ olduğundan :eqref:`eq_mdl-nabla_use` bize bu türevin $\mathbf{v}\cdot\nabla \ell(\mathbf{x})$ değerine eşit olduğunu söyler. Dolayısıyla $\mathbf{v}\cdot\nabla \ell(\mathbf{x}) = 0$ elde edilir. $\blacksquare$

<!--en:5183af45-->
Bunu ortak örneğimiz üzerinde doğrulayalım. $(0, \log 2)$ noktasından geçen $f$ düzey kümesi $e^x + e^y = 3$ eğrisidir. Eğri boyunca diferansiyel almak $e^x\,dx + e^y\,dy = 0$ verir; dolayısıyla $(0, \log 2)$ noktasındaki teğet yönü $(e^y, -e^x) = (2, -1)$ olur. Gradyanla iç çarpımını almak $(2, -1)\cdot(\tfrac13, \tfrac23) = 0$ eşitliğini, yani daha önce bulduğumuz sıfır eğim yönünü doğrular.

<!--en:af3ecb54-->
Bu nedenle bir eşyükselti haritasında gradyan her eşyükselti eğrisini dik açıyla keser ve daha yüksek değerlere doğru bakar. Üstelik komşu eşyükselti eğrileri arasında $\Delta c$ değer farkı ve $d$ mesafesi varsa aralarındaki eğim yaklaşık $\Delta c/d$ olur; dolayısıyla eşyükselti eğrilerinin en sıkışık olduğu yerde gradyan en uzundur (:numref:`fig_mdl-cal-gradient-field`).

<!--en:6bb54c29-->
![Bir $\ell$ kaybının eşyükselti eğrileri (gri çizgiler) ve çeşitli noktalardaki $\nabla \ell$ vektörleri. Her gradyan kendi eşyükselti eğrisine diktir, daha büyük değerlere doğru yönelir ve eğrilerin en sıkışık olduğu yerde en uzundur.](../img/mdl-cal-gradient-field.svg)

<!--en:52d86457-->
### Teğet Düzlemler

<!--en:e52694e6-->
:eqref:`eq_mdl-nabla_use` doğrusal yaklaşıklamasındaki hata terimini atıp öngörülen yüksekliği $z$ ile yazarsak $f$ grafiğinin $\mathbf{x}_0$ noktasındaki *teğet düzlemini* elde ederiz:

<!--en:08cb7848-->
$(0, \log 2)$ noktasındaki ortak örneğimiz için bu düzlem $z = \log 3 + \tfrac13 x + \tfrac23 (y - \log 2)$ denklemine sahiptir. :eqref:`eq_mdl-tangent_plane` bağıntısını $\nabla f(\mathbf{x}_0)\cdot(\mathbf{x}-\mathbf{x}_0) - (z - f(\mathbf{x}_0)) = 0$ biçiminde yeniden yazmak, $(\mathbf{x}, z)$ uzayında $[\nabla f(\mathbf{x}_0), -1]^\top$ vektörünün teğet düzleme dik olduğunu anında gösterir. Yükseklik koordinatını düşürmek taban düzlemindeki düzey eğrisinin normali olan $\nabla f(\mathbf{x}_0)$ vektörünü bırakır (:numref:`fig_mdl-tangent-plane`).

<!--en:ae25551e-->
![Bir $z = f(\mathbf{x})$ yüzeyi (mavi yüzey) ve bir noktadaki teğet düzlemi (turuncu düzlem). $[\nabla f, -1]$ vektörünün ters işaretlisi olan $[-\nabla f, 1]$ vektörü düzleme diktir (siyah ok yönü). Yükseklik koordinatını düşürmek taban düzleminde (turuncu ok yönü) noktadan geçen düzey eğrisine (siyah eğri) dik olan bir $\nabla f$ katını bırakır.](../img/mdl-cal-tangent-plane.svg)

<!--en:bba23847-->
### Kritik Noktalar

<!--en:786f5445-->
Derin öğrenme kayıpları kapalı biçimde en aza indirilemeyecek kadar karmaşıktır; buna karşın doğrusal model her minimumun uymak zorunda olduğu bir gerek koşul sunar ve gradyan inişi tam bu koşulun sağlandığı yerde durur. Bu tartışma boyunca $f$ fonksiyonunun tüm $\mathbb{R}^n$ üzerinde tanımlı ve $\mathbf{x}_0$ noktasında türevlenebilir olduğunu varsayalım.

<!--en:063e4186-->
$\nabla f(\mathbf{x}_0) \neq \mathbf{0}$ ise $\eta > 0$ ile $\boldsymbol{\epsilon} = -\eta\nabla f(\mathbf{x}_0)$ koyarak gradyanın tersi yönünde adım atabiliriz. :eqref:`eq_mdl-nabla_use` gereği $f$ içinde oluşan değişim $-\eta\|\nabla f(\mathbf{x}_0)\|^2 + o(\eta)$ olup yeterince küçük her $\eta$ için kesin negatiftir. Dolayısıyla $\mathbf{x}_0$ yerel bir minimum olamaz; aynı argümanı $+\eta$ ile tekrarlamak yerel bir maksimum da olamayacağını gösterir. Bu nedenle **her yerel minimum veya maksimum noktasında $\nabla f(\mathbf{x}_0) = \mathbf{0}$ sağlanır.** Gradyanın sıfırlandığı noktalara *kritik noktalar* denir. Bu birinci mertebe koşulu yeter değil gerek koşuldur ve sıradaki örnek küresel bir uç değer bulduğumuzdan emin olmak için başka neye ihtiyacımız olduğunu gösterir.

<!--en:547e3db0-->
$x > 0$ bölgesinde pozitif bir tepesi ve $x < 0$ bölgesinde simetrik negatif bir çukuru bulunan $\psi(x, y) = x e^{-x^2-y^2}$ yüzeyini ele alalım. Kısmi türevleri şöyledir:

<!--en:7971326b-->
İkinci kısmi türevi sıfıra eşitlemek ya $x = 0$ ya da $y = 0$ olmasını zorunlu kılar. $x = 0$ seçimi birinci kısmi türevi $e^{-y^2} \neq 0$ yaptığından $y = 0$ olmak zorundadır; ardından $1 - 2x^2 = 0$ denklemi $x = \pm 1/\sqrt{2}$ çözümlerini verir. İki kritik noktadaki fonksiyon değerleri $\psi(\mp 1/\sqrt{2}, 0) = \mp e^{-1/2}/\sqrt{2} \approx \mp 0.4289$ olur.

<!--en:04843eea-->
Ne var ki $(-1/\sqrt{2}, 0)$ noktasının *küresel* minimum olduğu sonucuna varmak için önce bir küresel minimumun gerçekten var olduğunu bilmemiz gerekir. $R = 2$ yarıçaplı diskin dışında üstel sönümlenme $|\psi| \le R e^{-R^2} < 0.04$ sınırını zorunlu kılarken, diskin içinde $\psi(-1/\sqrt{2}, 0) \approx -0.43$ değerine ulaşılır. $\psi$ sürekli olduğundan kapalı disk üzerinde minimum değerini alır; bu minimum $-0.04$ değerinin altında kaldığından sınır çemberi üzerinde yatamaz ve tüm $\mathbb{R}^2$ üzerinde $\psi$ fonksiyonunun küresel bir minimumu, dolayısıyla bir kritik nokta olmak zorundadır. İki adayımızı karşılaştırmak $(-1/\sqrt{2}, 0)$ noktasını küresel minimum olarak belirler ve aynı akıl yürütme $(+1/\sqrt{2}, 0)$ noktasını küresel maksimum olarak saptar. Varlık kontrolünü atlarsanız tüm mantık çöker: $x^3$ fonksiyonunun tek bir kritik noktası vardır ama hiçbir yerde minimumu yoktur.

<!--en:1bd324ae-->
Birinci mertebe bilgisinin neyi yapamadığına da dikkat edin: hem minimum hem de maksimum sıfır gradyana sahiptir, dolayısıyla gradyan tek başına ikisini birbirinden ayırt edemez. Bunun için ikinci türevlere başvuracağız (:numref:`subsec_mdl-second-derivative-test`).

<!--en:02e03698-->
## Hesse Matrisi

<!--en:2afa2b9f-->
### Hesse Matrisinin Simetrisi

<!--en:b49b02b8-->
Doğrusal model yalnızca birinci mertebeden davranışı yakalar. Bir kritik noktanın minimum mu, maksimum mu yoksa ikisi de mi olmadığı yüzeyin teğet düzleminden nasıl bükülerek uzaklaştığına bağlıdır; eğrilik ise ikinci türevlerle ölçülür. $n$ değişkenli bir fonksiyonun $n^2$ tane ikinci kısmi türevi vardır,

<!--en:0c3bccd8-->
ve bunları *Hesse* matrisinde toplarız:

<!--en:82a7531b-->
$(i, j)$ elemanı, $x_i$ koordinatı boyunca ilerlediğimizde $j$. eğimin ne kadar hızlı değiştiğini ölçer. Hesse matrisi $\nabla^2 f$ biçiminde de yazılır; fonksiyon ve nokta bağlamdan açık olduğunda kısaca $\mathbf{H}$ yazarız.

<!--en:134409d4-->
Log-sum-exp için $(x_1, x_2) = (x, y)$ yazalım ve $p_i = e^{x_i}/(e^{x_1}+e^{x_2})$ softmax elemanlarının bir kez daha türevini alalım. Bölüm kuralını uygulamak $\partial p_i/\partial x_j = p_i\delta_{ij} - p_ip_j$ verir; burada $\delta_{ij}$, $i = j$ iken $1$, aksi halde $0$ değerini alır. Matris biçiminde,

<!--en:75497027-->
Bu $2 \times 2$ boyutlu matris $(1, 1)$ yönünde $0$, $(1, -1)$ yönünde ise $\tfrac49$ özdeğerine sahiptir. Sıfır özdeğeri daha önce gördüğümüz sonuçla bire bir örtüşür: $(1, 1)$ köşegeni boyunca $f(x+t, y+t) = f(x, y) + t$ tümüyle doğrusaldır ve hiçbir eğriliği yoktur. Bu pozitif yarı tanımlı ve tekil Hesse matrisiyle ikinci türev testinde yeniden karşılaşacağız.

<!--en:92ea69bb-->
Bir Hesse matrisinin $n^2$ elemanı birbirinden bağımsız değildir. $f$ iki kez sürekli türevlenebilir olduğunda türev alma sırası önem taşımaz ve Hesse matrisi simetrik olur; bu klasik sonuç Clairaut–Schwarz teoremi olarak bilinir :cite:`Rudin.1976`. Bu simetri hayati önemdedir: spektral teorem (:numref:`sec_mdl-eigendecompositions`) aracılığıyla gerçel özdeğerleri ve birbirine dik özvektörleri garanti eder ki ikinci türev testini mümkün kılan da budur.

<!--en:103ee04b-->
**Önerme (Hesse matrisinin simetrisi; Clairaut–Schwarz).** *$f$ fonksiyonunun birinci kısmi türevleri ile $\frac{\partial^2 f}{\partial x_i \partial x_j}$ ve $\frac{\partial^2 f}{\partial x_j \partial x_i}$ karışık kısmi türevlerinin $\mathbf{x}$ yakınında var olduğunu ve karışık kısmi türevlerin $\mathbf{x}$ noktasında sürekli olduğunu varsayalım. Bu durumda*

<!--en:ee15da65-->
*Bu eşitlik tüm $i, j$ çiftleri için sağlandığında Hesse matrisi simetriktir: $\mathbf{H}_f = \mathbf{H}_f^\top$.*

<!--en:e3e96e43-->
**İspat.** Temel fikir, her iki karışık kısmi türevi de *aynı* niceliğin, yani simetrik ikinci farkın limiti olarak ifade etmektir:

<!--en:c6a7b59c-->
bu ifade $i$ ile $j$ yer değiştirdiğinde açıkça değişmeden kalır. Görevimiz $\Delta_h$ niceliğini yakındaki bir noktada hesaplanan bir karışık kısmi türev olarak yazmaktır. Tek değişkenli $\varphi(t) = f(\mathbf{x}+t\mathbf{e}_i+h\mathbf{e}_j) - f(\mathbf{x}+t\mathbf{e}_i)$ fonksiyonunu tanımlayalım; böylece $h^2\Delta_h = \varphi(h)-\varphi(0)$ olur. Ortalama değer teoremini (:numref:`sec_mdl-mvt`) önce $\varphi$ fonksiyonuna, ardından da $\varphi'$ içindeki birinci kısmi türevler farkına $x_j$ boyunca olmak üzere iki kez uygulamak, $0$ ile $h$ arasında aşağıdaki eşitliği sağlayan $\tau$ ve $\sigma$ sayılarını verir:

<!--en:272b6d9c-->
Dolayısıyla köşeleri $\mathbf{x}$ ve $\mathbf{x} + h\mathbf{e}_i + h\mathbf{e}_j$ olan karenin içinde, $\mathbf{x}$ noktasına en fazla $\sqrt{2}\,|h|$ uzaklıktaki bir $\boldsymbol{\xi}_h$ noktasında $\Delta_h = \frac{\partial^2 f}{\partial x_j \partial x_i}(\boldsymbol{\xi}_h)$ olur. $i$ ile $j$ indislerinin rollerini değiştirmek $\Delta_h$ değerini değiştirmez ve aynı karenin bir başka noktasında $\Delta_h = \frac{\partial^2 f}{\partial x_i \partial x_j}(\boldsymbol{\xi}'_h)$ sonucunu verir. $h \to 0$ limitine geçildiğinde, karışık kısmi türevlerin $\mathbf{x}$ noktasındaki sürekliliği bu iki ifadeyi $\mathbf{x}$ noktasındaki iki karışık kısmi türeve götürür. İfadeler her $h$ için çakıştığından limitleri de eşit olmak zorundadır. $\blacksquare$

<!--en:11f2dc33-->
Süreklilik hipotezi kesin olarak gereklidir: karışık kısmi türevleri her yerde var olduğu halde orijinde sürekli olmayan ve orada birbirinden farklı değerler alan fonksiyonlar mevcuttur.

<!--en:1dff931d-->
### İkinci Mertebeden Taylor Yaklaşıklaması

<!--en:c69bc4fe-->
Tıpkı gradyanın $f$ fonksiyonuna en iyi doğrusal yaklaşıklamayı sağlaması gibi, Hesse matrisi de en iyi *karesel* yaklaşıklamayı sağlar. Katsayıların nereden geldiğini görmek için bunları önce tam bir karesel fonksiyon üzerinden okumak yararlıdır. $f(x_1, x_2) = a + b_1x_1 + b_2x_2 + c_{11}x_1^{2} + c_{12}x_1x_2 + c_{22}x_2^{2}$ polinomunu ele alalım. Bunun değerini, gradyanını ve :eqref:`eq_mdl-hess_def` içindeki Hesse matrisini orijinde hesaplamak şunu verir:

<!--en:07fb403d-->
ve bu parçaları bir araya getirmek polinomu tam olarak geri verir: $f(\mathbf{x}) = f(\mathbf{0}) + \nabla f(\mathbf{0}) \cdot \mathbf{x} + \tfrac12\mathbf{x}^\top \mathbf{H}_f(\mathbf{0})\, \mathbf{x}$. Buradaki $\tfrac12$ çarpanı, bir karenin türevini aldığımızda ortaya çıkan $2$ çarpanını sadeleştirmekten başka bir iş yapmaz.

<!--en:16751e39-->
Genel bir $f$ fonksiyonu için bu karesel ifade artık tam değildir, ancak $f$ fonksiyonunu bir doğru parçasına kısıtlamak yaklaşıklamanın ne kadar isabetli olduğunu gösterir. $f$ fonksiyonunun $\mathbf{x}_0$ ile $\mathbf{x}$ noktalarını birleştiren doğru parçası yakınında iki kez sürekli türevlenebilir olduğunu varsayalım. Yer değiştirmeyi $\boldsymbol{\delta} = \mathbf{x} - \mathbf{x}_0$ olarak yazalım ve tek değişkenli $\varphi(t) = f(\mathbf{x}_0 + t\boldsymbol{\delta})$ kesitini ele alalım. :eqref:`eq_mdl-nabla_use` doğrusal modeline göre bunun birinci türevi $\varphi'(t) = \sum_i \frac{\partial f}{\partial x_i}(\mathbf{x}_0 + t\boldsymbol{\delta})\,\delta_i$ olur. Bu toplamdaki her kısmi türev kendi başına türevlenebilir olduğundan aynı adımı bir kez daha uygulamak ikinci türevi verir: $\varphi''(t) = \sum_{i,j} \delta_j\frac{\partial^2 f}{\partial x_j\partial x_i}(\mathbf{x}_0 + t\boldsymbol{\delta})\,\delta_i = \boldsymbol{\delta}^\top \mathbf{H}_f(\mathbf{x}_0 + t\boldsymbol{\delta})\,\boldsymbol{\delta}$.

<!--en:ef94d952-->
Şimdi Lagrange kalanlı tek değişkenli birinci dereceden Taylor teoremini (:numref:`subsec_mdl-taylor-series`) $0$ ile $1$ arasında $\varphi$ fonksiyonuna uygulayalım: $\varphi(1) = \varphi(0) + \varphi'(0) + \tfrac12\varphi''(\tau)$ eşitliğini sağlayan bir $\tau \in (0, 1)$ vardır. Bunu yeniden $f$ cinsinden yazmak şunu verir:

<!--en:a0630ce3-->
Bu özdeşlik, Hesse matrisini $\mathbf{x}_0$ yerine doğru parçası üzerindeki bilinmeyen bir $\boldsymbol{\xi}$ ara noktasında hesaplama pahasına tamdır. İkinci kısmi türevler sürekli olduğundan $\mathbf{H}_f(\boldsymbol{\xi})$ yerine $\mathbf{H}_f(\mathbf{x}_0)$ koymak karesel terimi en fazla $\tfrac12\|\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}_f(\mathbf{x}_0)\|\,\|\boldsymbol{\delta}\|^2 = o(\|\boldsymbol{\delta}\|^2)$ kadar değiştirir. Böylece *ikinci mertebeden Taylor yaklaşıklaması* elde edilir:

<!--en:e7499c49-->
Bu karesel model $f$ fonksiyonunu yalnızca adım büyüklüğünün karesinden daha hızlı sıfırlanan bir hatayla kaçırır ve bu özelliğe sahip yegâne karesel fonksiyondur. $f$ üç sürekli türeve sahip olduğunda hata adım cinsinden üçüncü mertebedendir.

<!--en:90c65b03-->
Herhangi bir $\mathbf{v}$ yönü boyunca atılan $t\mathbf{v}$ adımı $\tfrac{t^2}{2}\mathbf{v}^\top\mathbf{H}\mathbf{v}$ biçiminde karesel bir terim üretir. $\mathbf{v}^\top\mathbf{H}\mathbf{v} = \tfrac{d^2}{dt^2}f(\mathbf{x}_0 + t\mathbf{v})\big|_{t=0}$ sayısı *ikinci yönlü türevdir*: $f$ fonksiyonunun $\mathbf{v}$ yönündeki kesitinin eğriliğini ölçer.

<!--en:7e6611aa-->
Artık ilk kod hücremizde doğrusal modelin bıraktığı farkı açıklayabiliriz. $(0, \log 2)$ noktasından atılan $\boldsymbol{\epsilon} = (0.01, -0.03)$ adımı için :eqref:`eq_mdl-lse-hessian` içindeki Hesse matrisi $\tfrac12\boldsymbol{\epsilon}^\top\mathbf{H}\boldsymbol{\epsilon} = \tfrac19(\epsilon_1 - \epsilon_2)^2 = \tfrac19 (0.04)^2 \approx 1.78 \times 10^{-4}$ büyüklüğünde ikinci mertebeden bir düzeltme öngörür; bu da ölçülen $1.786 \times 10^{-4}$ farkıyla yakından örtüşür. Hem $\mathbf{H}$ matrisinin özdeğerlerini hem de öngörülen farkları kodla doğrulayalım.

<!--en:8acdc02d-->
Hem matris hem de $0$ ve $\tfrac49$ özdeğerleri :eqref:`eq_mdl-lse-hessian` ile örtüşür. Öngörülen $1.7778 \times 10^{-4}$ ve $1.7778 \times 10^{-6}$ farkları, ölçülen $1.786 \times 10^{-4}$ ve $1.779 \times 10^{-6}$ değerleriyle iki veya üç anlamlı basamağa kadar uyuşur. İlk farkta kalan yaklaşık $10^{-6}$ düzeyindeki küçük artık üçüncü mertebeden terimden kaynaklanır; adım on kat küçüldüğünde bu artık kabaca bin kat azalır ve yazdırılan basamakların altına inerek gözden kaybolur.

<!--en:bb925f99-->
Log-sum-exp örneğinde yönlerden biri tümüyle düzdü. Şimdi her iki yönde de bükülen bir fonksiyona bakalım: $\mathbf{x}_0 = (-1, 0)$ taban noktasında $\psi(x, y) = xe^{-x^2-y^2}$. Daha önce hesapladığımız kısmi türevlerden $\psi(-1, 0) = -e^{-1}$ ve $\nabla \psi(-1, 0) = (-e^{-1}, 0)$ bulunur; bir kez daha türev almak ise $\mathbf{H}_\psi(-1, 0) = 2e^{-1}\mathbf{I}$ verir. Bunları :eqref:`eq_mdl-second_taylor` içinde yerine koymak $q(x, y) = e^{-1}\bigl(-1 - (x+1) + (x+1)^2 + y^2\bigr)$ karesel modelini üretir. :numref:`fig_mdl-taylor-quadratic` üzerinde görüldüğü gibi yüzey ile karesel yaklaşıklaması $(-1, 0)$ yakınında neredeyse ayırt edilemez durumdadır, daha uzakta ise birbirinden ayrılır.

<!--en:6b6b4742-->
![$z = xe^{-x^2-y^2}$ yüzeyi (mavi yüzey) ve $(-1, 0)$ taban noktasındaki ikinci mertebeden karesel Taylor yaklaşıklaması (turuncu yüzey). İkisi bu noktada değer, eğim ve eğrilik bakımından çakışır; bu yüzden taban noktası yakınında neredeyse ayırt edilemezken daha dışarıda birbirinden ayrılır.](../img/mdl-cal-taylor-quadratic.svg)

<!--en:c8a7b475-->
Bu karesel modelin hatası gerçekten üçüncü mertebedense adım büyüklüğünü iki katına çıkarmak farkı yaklaşık sekiz katına çıkarmalıdır. Bir sonraki hücre bunu kontrol etmek için $(-1, 0)$ noktasından her koordinatta $d$ büyüklüğündeki adımlarda $\psi$ ve $q$ değerlerini hesaplar.

<!--en:db07343c-->
Beklendiği üzere fark taban noktasında sıfırlanır ve adımı $0.05$ değerinden $0.1$ değerine iki katına çıkarmak farkı sekizin hemen altında bir çarpanla büyütür ($0.000119$ düzeyinden $0.000921$ düzeyine); bu da üçüncü mertebeden bir kalanla uyumludur. Her adımda bu yerel karesel modeli uydurup doğrudan *onun* minimumuna sıçramak, :numref:`subsec_mdl-newton` içinde tek değişkende tanıtılan ve :numref:`subsec_gd-newton` içinde çok değişkenli bir optimize edici olarak geliştirilen Newton yöntemidir.

<!--en:9c91f467-->
### İkinci Türev Testi

<!--en:dc9e1acd-->
Bir $\mathbf{x}_0$ kritik noktasında :eqref:`eq_mdl-second_taylor` içindeki doğrusal terim ortadan kalkar. Dolayısıyla $\mathbf{x}_0$ yakınında fonksiyon $o(\|\mathbf{x} - \mathbf{x}_0\|^2)$ mertebesinde bir hataya kadar kendi karesel terimi gibi davranır; bu nedenle bir $\mathbf{v}$ yönünde uzaklaşırken $f$ değerinin yükselip yükselmeyeceği veya düşüp düşmeyeceği, eğrilik sıfırdan farklı olduğu sürece $\mathbf{v}^\top\mathbf{H}\mathbf{v}$ ifadesinin işareti tarafından belirlenir.

<!--en:c8fc0703-->
$\mathbf{H}$ matrisinin özdeğerleri bu işaretleri temiz biçimde düzenler. $\mathbf{H}$ simetrik olduğundan spektral teorem (:numref:`sec_mdl-eigendecompositions`) gerçel $\lambda_i$ özdeğerlerine sahip ortonormal bir $\mathbf{q}_i$ özbazını garanti eder. Bu bazda açıldığında karesel biçim basit bir ağırlıklı kareler toplamına dönüşür:

<!--en:17c69ad4-->
Bu formülden yerel geometriyi bir bakışta okuyabiliriz. Her $\lambda_i > 0$ ise eğrilik her yönde kesin pozitiftir ve en az $\lambda_{\min}\|\mathbf{v}\|^2$ kadardır. Özdeğerler karışık işaretlere sahipse yüzey bazı özvektörler boyunca yukarı, diğerleri boyunca aşağı doğru bükülür.

<!--en:d90e5c7f-->
**Önerme (ikinci mertebeden koşullar).** *$f$ fonksiyonu bir $\mathbf{x}_0$ kritik noktası yakınında iki kez sürekli türevlenebilir olsun ve $\mathbf{H} = \mathbf{H}_f(\mathbf{x}_0)$ yazalım.*

<!--en:e2a9cbcb-->
1. *$\mathbf{x}_0$ bir yerel minimum ise $\mathbf{H} \succeq 0$ olur (tüm özdeğerler $\ge 0$ koşulunu sağlar).*

<!--en:cb1fc083-->
2. *$\mathbf{H} \succ 0$ ise (tüm özdeğerler $> 0$ ise), $\mathbf{x}_0$ bir kesin yerel minimumdur.*

<!--en:6bd2b7a4-->
3. *$\mathbf{H}$ hem pozitif hem negatif işaretli özdeğerlere sahipse, olası sıfır özdeğerlerden bağımsız olarak $\mathbf{x}_0$ ne yerel minimum ne de yerel maksimumdur: bir eyer noktasıdır.*

<!--en:c7980fe2-->
*Maksimumlara karşılık gelen ifadeler önermenin $-f$ fonksiyonuna uygulanmasıyla elde edilir. $\mathbf{H}$ tekil ve yarı tanımlı olduğunda ne 2. durum ne de 3. durum geçerlidir ve ikinci türev testi sonuçsuzdur.*

<!--en:e74fe08c-->
**İspat.** (1) Tersine, bir $\mathbf{v}$ yönü için $\mathbf{v}^\top\mathbf{H}\mathbf{v} < 0$ olduğunu varsayalım. Tek değişkenli $\varphi(t) = f(\mathbf{x}_0 + t\mathbf{v})$ kesiti $\varphi'(0) = \nabla f(\mathbf{x}_0)\cdot\mathbf{v} = 0$ ve $\varphi''(0) = \mathbf{v}^\top\mathbf{H}\mathbf{v} < 0$ özelliklerini sağlar. Tek değişkenli ikinci türev testine göre $\varphi$, $t = 0$ noktasında kesin yerel maksimuma sahiptir; dolayısıyla $f$, $\mathbf{x}_0$ noktasına istenildiği kadar yakın yerlerde $f(\mathbf{x}_0)$ değerinin kesin olarak altında değerler alır ve bu da $\mathbf{x}_0$ noktasının yerel minimum olduğu varsayımıyla çelişir.

<!--en:268cc3ef-->
(2) Özen gerektiren adım budur; çünkü kalanı tüm yönlerde aynı anda düzgün biçimde kontrol etmemiz gerekir. $\nabla f(\mathbf{x}_0) = \mathbf{0}$ ile tam Taylor özdeşliğini kullandığımızda, $\mathbf{x}_0$ ile $\mathbf{x}_0 + \boldsymbol{\delta}$ arasındaki doğru parçası üzerinde yer alan bir $\boldsymbol{\xi}$ noktası için $f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) = \tfrac12 \boldsymbol{\delta}^\top\mathbf{H}_f(\boldsymbol{\xi})\boldsymbol{\delta}$ elde ederiz. Hesse matrisini $\mathbf{H}_f(\boldsymbol{\xi}) = \mathbf{H} + \bigl(\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}\bigr)$ biçiminde ayıralım. :eqref:`eq_mdl-quadform-eig` uyarınca baş terim $\boldsymbol{\delta}^\top\mathbf{H}\boldsymbol{\delta} \ge \lambda_{\min}\|\boldsymbol{\delta}\|^2$ eşitsizliğini sağlar. İkinci kısmi türevlerin sürekliliği gereği, yeterince küçük tüm $\boldsymbol{\delta}$ vektörleri için $\|\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}\| \le \tfrac12\lambda_{\min}$ olur. İki sınırı birleştirmek, yeterince küçük her $\boldsymbol{\delta} \neq \mathbf{0}$ için $f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) \ge \tfrac12\bigl(\lambda_{\min} - \tfrac12\lambda_{\min}\bigr)\|\boldsymbol{\delta}\|^2 = \tfrac14\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$ verir.

<!--en:982c362b-->
(3) $\lambda > 0$ olan bir özvektör boyunca $\varphi$ kesiti $\varphi'(0) = 0$ ve $\varphi''(0) = \lambda > 0$ koşullarını sağlar; dolayısıyla $f$, $\mathbf{x}_0$ noktasına istenildiği kadar yakın yerlerde $f(\mathbf{x}_0)$ değerinden kesin olarak daha büyük değerler alır. $\lambda < 0$ olan bir özvektör boyunca ise kesin olarak daha küçük değerler alır. $\blacksquare$

<!--en:38887e85-->
Bu üç ifade arasında akılda tutulması gereken ve ispatı gerçek emek isteyen tek ifade ikincisidir. Sonuçsuz durumun salt kuramsal bir dipnot olmadığına da dikkat edin: sıfır özdeğerli bir özvektör boyunca karesel model tümüyle düzdür ve kontrolü yüksek mertebeden terimlere bırakır. Örneğin $x^2 + y^4$ ve $x^2 - y^4$ fonksiyonları orijinde aynı $\operatorname{diag}(2, 0)$ Hesse matrisini paylaşır; buna karşın ilki orada kesin bir minimuma, ikincisi ise bir eyer noktasına sahiptir (:exref:`ex_mdl-multivariable-calculus-flat` alıştırması bu olguyu daha da ileri taşır). :numref:`fig_mdl-cal-second-derivative-test`, ortak örneklerimizden alınan karesel modeller üzerinde dört durumun tamamını gösterir.

<!--en:c2d40d5c-->
![$\tfrac12\mathbf{v}^\top\mathbf{H}\mathbf{v}$ karesel modelinin eşyükselti eğrileri (gri eğriler), özdeğerleriyle birlikte özvektör yönleri (kesikli çizgiler) ve $-\mathbf{H}\mathbf{v}$ iniş okları (kırmızı oklar). (a) $\mathbf{H}\succ 0$: bir minimum; her iniş oku içeri bakar. (b) $\mathbf{H}\prec 0$: bir maksimum. (c) Belirsiz işaretli durum: bir eyer noktası; iniş bir özvektör boyunca içeri, diğeri boyunca dışarı akar. (d) Tekil ve yarı tanımlı durum: karesel model sıfır özvektörü boyunca düzdür ve ikinci mertebe testi sonuçsuzdur.](../img/mdl-cal-second-derivative-test.svg)

<!--en:70d2d1a3-->
:numref:`fig_mdl-cal-second-derivative-test` içinde (a) paneli $\psi$ fonksiyonunun $(-1/\sqrt{2}, 0)$ noktasındaki $e^{-1/2}\operatorname{diag}(2\sqrt{2}, \sqrt{2})$ Hesse matrisini, (b) paneli ise bunun $(+1/\sqrt{2}, 0)$ noktasındaki negatifini gösterir. (c) paneli, Hesse matrisi $\left(\begin{smallmatrix} 0 & -4 \\ -4 & 0 \end{smallmatrix}\right)$ olan $x^4 + y^4 - 4xy$ fonksiyonunun orijinini gösterir. (d) paneli :eqref:`eq_mdl-lse-hessian` log-sum-exp Hesse matrisini salt örnek bir matris olarak yeniden kullanır: log-sum-exp fonksiyonunun kendisinin kritik noktası yoktur; çünkü gradyanı olan softmax hiçbir zaman sıfırlanmaz.

<!--en:668d5c21-->
İkinci türev testini sayısal olarak gerçekleştirip düz bir yön üzerinde çalıştırdığımızda ne olur? Sonlu farklardan kurulan bir Hesse matrisi neredeyse hiçbir zaman tam sıfır özdeğeri üretmez; bu yüzden altında kalan özdeğerlerin sıfır kabul edileceği bir tolerans seçmemiz gerekir. Bir sonraki hücrede yer alan `fxy` merkezi karışık farkı, $(x-h, y-h)$ noktasına sabitlenmiş $2h$ adımlı :eqref:`eq_mdl-second-difference` ikinci farkıdır.

<!--en:b10167e7-->
$(-1/\sqrt{2}, 0)$ noktasında özdeğerler $0.858$ ve $1.716$ çıkar ($\sqrt{2}e^{-1/2}$ ve $2\sqrt{2}e^{-1/2}$ ile eşleşir) ve daha önce bulduğumuz küresel minimumu doğrular. $(+1/\sqrt{2}, 0)$ noktasında her ikisi de işaret değiştirerek bir maksimumu doğrular. $x^4 + y^4 - 4xy$ fonksiyonunun orijininde özdeğerler $\pm 4$ olup yükseliş ve düşüş yönleri olan $(1, -1)$ ile $(1, 1)$ koordinat eksenlerinden döndürülmüş bir eyer noktası verir. Asıl öğretici olan dördüncü noktadır. $x^2 + y^4$ fonksiyonunun orijininde sonlu farklar düz yön boyunca $2h^2 = 2 \times 10^{-8}$ döndürür; bu değer toleransımızın altında kaldığından, orijin kesin bir minimum olduğu halde program haklı olarak "sonuçsuz" çıktısını verir. İkinci mertebeden bilgi dördüncü dereceden yükselişi görmekten acizdir ve sayısal testin aksini iddia etmesini yalnızca tolerans engeller.

<!--en:f99c801e-->
### Yüksek Boyutta Eyer Noktaları

<!--en:fd6c0cb3-->
$n$ boyutta bir yerel minimum, Hesse matrisinin $n$ özdeğerinin tamamının negatif olmamasını, yozlaşmamış bir minimum ise $n$ özdeğerin tamamının kesin pozitif olmasını gerektirir. Rastgele bir kritik noktadaki özdeğer işaretleri bağımsız yazı tura atışları gibi davransaydı, $n$ özdeğerin tümü $2^{-n}$ olasılıkla pozitif gelirdi ki bu bile $n$ büyük olduğunda yok denecek kadar küçüktür.

<!--en:f6774257-->
Şaşırtıcı biçimde bu yazı tura sezgiseli bir minimum bulma şansını aslında *olduğundan yüksek* tahmin eder. Köşegen elemanları köşegen dışı elemanların iki katı varyansa sahip olan Gauss dik topluluğundan seçilmiş rastgele simetrik matrisleri düşünelim. Daha $n = 2$ değerinde bile her iki özdeğerin pozitif olma olasılığı $0.25$ yerine tam olarak $(1 - 1/\sqrt{2})/2 \approx 0.146$ değerindedir (:exref:`ex_mdl-multivariable-calculus-random-hessians` alıştırması). Büyük $n$ değerleri için bu olasılık üstel azalıştan çok daha hızlı, $\exp\bigl(-\tfrac{\ln 3}{4}n^2\bigr)$ biçiminde küçülür :cite:`Dean.Majumdar.2006`; çünkü rastgele bir simetrik matrisin özdeğerleri birbirini iter ve neredeyse hiçbir zaman sıfırın tek bir tarafına yığılmaz.

<!--en:f3f27090-->
Öyleyse yüksek boyutlu rastgele yüzeylerde tipik (yüksek) fonksiyon değerlerindeki kritik noktalar ezici çoğunlukla eyer noktasıdır. Hesse matrisi ancak düşük fonksiyon değerlerinde pozitif özdeğerlere doğru kayar ve minimumlar baskın olmaya başlar :cite:`Bray.Dean.2007`. Sinir ağları da aynı davranışı sergiler: Newton yöntemi küçük ağların kayıp yüzeyleri üzerindeki kritik noktaları bulduğunda yüksek kayıplı kritik noktalar eyer noktası çıkar :cite:`Dauphin.Pascanu.Gulcehre.ea.2014`. Uygulamada bir optimize edici yüksek kayıpta takıldığında en düşük olasılıklı açıklama kötü bir yerel minimumdur. Optimize edici bir eyer noktası yakınında oyalanıyor ya da daha büyük olasılıkla gradyanın hiç de küçük olmadığı kötü koşullu bir bölgeden geçiyor olabilir.

<!--en:74573f56-->
## Kısıtlı Optimizasyon ve Lagrange Çarpanları

<!--en:92f59f8e-->
Şimdiye dek değişkenlerimiz istedikleri yönde hareket etmekte serbestti. Oysa pek çok makine öğrenmesi problemi parametreleri bir yüzeye kısıtlar: birim uzunluğa normalleştirilmiş ağırlıklar, toplamları bire eşit olmaya zorlanan olasılıklar ya da bir eğri üzerinde orijine en yakın nokta buna örnektir. Bunların hepsinde bir $g(\mathbf{x}) = c$ kısıtına bağlı olarak $f(\mathbf{x})$ fonksiyonunu en küçüklemek isteriz. Kısıtsız $\nabla f = \mathbf{0}$ koşulu artık geçerli değildir; çünkü en iyi olur noktada $\nabla f$ gradyanının sıfırlanması gerekmez, yalnızca kısıt yüzeyi üzerinde kalan hareketler boyunca birinci mertebeden bir azalma üretmemesi yeterlidir. Çarpıcı olan şudur ki $\nabla f = \mathbf{0}$ koşulunun yerini alan bağıntı, hiçbir ikinci türeve gerek kalmaksızın doğrudan düzey kümelerinin geometrisinden çıkar.

<!--en:20b5305b-->
$f$ ve $g$ fonksiyonlarının türevlenebilir olduğunu varsayalım. Bir olur noktada izin verilen sonsuz küçük hareketler $\{g = c\}$ kısıt yüzeyine teğet olan $\mathbf{v}$ yönleridir. Kısıtlı bir $\mathbf{x}^\star$ yerel en küçükleyicisinde izin verilen hiçbir hareket $f$ değerini birinci mertebede azaltamaz; dolayısıyla her $\mathbf{v}$ teğet yönü için $\mathbf{v}\cdot\nabla f(\mathbf{x}^\star) \ge 0$ olur. $-\mathbf{v}$ vektörü de teğet olduğundan eşitlik sağlanmak zorundadır: $\nabla f(\mathbf{x}^\star)$ her teğet yöne diktir. Düzey kümesi önermemize göre $\nabla g(\mathbf{x}^\star)$ vektörü de her teğet yöne diktir ve bu durum iki gradyanı aynı doğrultuda hizalanmaya zorlar.

<!--en:af1fec9d-->
**Önerme (Lagrange koşulu).** *$\mathbf{x}^\star$, $\{\mathbf{x} : g(\mathbf{x}) = c\}$ kümesi üzerinde $f$ fonksiyonunun bir yerel en küçükleyicisi olsun. $f$ fonksiyonunun $\mathbf{x}^\star$ noktasında türevlenebilir, $g$ fonksiyonunun $\mathbf{x}^\star$ yakınında sürekli türevlenebilir ve $\nabla g(\mathbf{x}^\star) \neq \mathbf{0}$ olduğunu varsayalım. Bu durumda Lagrange çarpanı adı verilen öyle bir $\mu$ skaleri vardır ki*

<!--en:f5ce028e-->
**İspat.** İspat, kısıt kümesine ilişkin tek bir geometrik olguya dayanır. Son iki hipotez altında $\{g = c\}$ kümesi $\mathbf{x}^\star$ yakınında düzgün bir yüzeydir ve $\nabla g(\mathbf{x}^\star)\cdot\mathbf{v} = 0$ koşulunu sağlayan her $\mathbf{v}$ vektörü, $\{g = c\}$ içinde yatan ve $\boldsymbol{\gamma}(0) = \mathbf{x}^\star$ koşulunu sağlayan türevlenebilir bir $\boldsymbol{\gamma}$ eğrisinin $\boldsymbol{\gamma}'(0)$ hızıdır :cite:`Rudin.1976`. Böyle bir eğri boyunca tek değişkenli $t \mapsto f(\boldsymbol{\gamma}(t))$ fonksiyonu $t = 0$ noktasında yerel minimuma sahiptir; dolayısıyla oradaki türevi sıfır olmalıdır. Tıpkı düzey kümesi ispatında olduğu gibi bu türev $\mathbf{v}\cdot\nabla f(\mathbf{x}^\star)$ iç çarpımına eşittir. Sonuç olarak $\nabla f(\mathbf{x}^\star)$, $\nabla g(\mathbf{x}^\star)$ vektörüne dik olan tüm $\mathbf{v}$ vektörlerinin oluşturduğu hiperdüzlemin tamamına diktir. Söz konusu hiperdüzleme dik olan yegâne vektörler $\nabla g(\mathbf{x}^\star)$ vektörünün skaler katları olduğundan $\nabla f(\mathbf{x}^\star) = \mu\nabla g(\mathbf{x}^\star)$ elde edilir. $\blacksquare$

<!--en:2568b0a5-->
Geometrik olarak kısıtlı bir en uygun noktada $f$ ve $g$ gradyanları birbirine paraleldir; yani $f$ fonksiyonunun $\mathbf{x}^\star$ noktasından geçen düzey kümesi kısıt yüzeyine teğettir. Cebirsel olarak :eqref:`eq_mdl-lagrange-condition` içindeki $n$ bağıntıyı $g(\mathbf{x}) = c$ kısıtıyla eşleştirmek, $\mathbf{x}$ ve $\mu$ olmak üzere $n + 1$ bilinmeyenli $n + 1$ denklem verir.

<!--en:6f721060-->
Somut bir örnek olarak $xy = 1$ hiperbolü üzerinde orijine en yakın noktaları bulalım: $g(x, y) = xy = 1$ kısıtına bağlı olarak $f(x, y) = x^2 + y^2$ fonksiyonunu en küçüklemek istiyoruz. Gradyanlar $\nabla f = (2x, 2y)$ ve $\nabla g = (y, x)$ olup hiperbolün her noktasında $\nabla g \neq \mathbf{0}$ koşulu sağlanır. Lagrange koşulu $2x = \mu y$ ve $2y = \mu x$ denklemlerini verir. İkinci denklemi birincide yerine koymak $4x = \mu^2 x$, yani $x(4 - \mu^2) = 0$ sonucunu doğurur. $xy = 1$ üzerinde $x = 0$ olanaksız olduğundan $\mu = \pm 2$ olmalıdır. $\mu = -2$ seçimi $y = -x$ ve dolayısıyla gerçel çözümü olmayan $xy = -x^2 = 1$ eşitliğini zorunlu kılar. Geriye $\mu = 2$ ve $x = y$ kalır; bu da her ikisinde de $f = 2$ olan $(1, 1)$ ve $(-1, -1)$ adaylarını verir. Her kol üzerinde $x \to 0$ veya $|x| \to \infty$ iken $f = x^2 + 1/x^2$ sınırsız büyüdüğünden küresel bir minimum var olmak zorundadır; dolayısıyla bu iki nokta gerçekten de orijine en yakın noktalardır. $(1, 1)$ noktasında $x^2 + y^2 = 2$ çemberi hiperbole teğet olarak değer ve $\nabla f = (2, 2) = 2\,\nabla g$ olur (:numref:`fig_mdl-lagrange-tangency`).

<!--en:4fce73a6-->
![$xy = 1$ eğrisinin orijine en yakın noktası. $(1, 1)$ noktasında $x^2+y^2=2$ çemberi hiperbole teğettir ve $\nabla f = (2,2) = 2\nabla g$, dolayısıyla $\mu = 2$ olur; simetrik $(-1,-1)$ çözümü çizim çerçevesinin dışındadır. En uygun olmayan bir olur noktada iki gradyan farklı yönlere bakar ve $\nabla f$ kısıt boyunca bir bileşen korur.](../img/mdl-cal-lagrange-tangency.svg)

<!--en:a8a6a271-->
Hiperbol geometriyi çizmeyi kolaylaştırır, ancak aynı araç bizi doğrudan ortak örneğimize geri getirir. $\sum_i p_i = 1$ kısıtına bağlı olarak $\mathbf{p}$ olasılık vektörleri üzerinde $\mathbf{z}\cdot\mathbf{p} - \sum_i p_i\log p_i$ ifadesini en büyüklemeyi düşünelim. Lagrange koşulunu açıkça yazmak her $i$ koordinatı için $z_i - \log p_i - 1 = \mu$ verir ki bu da $p_i \propto e^{z_i}$ anlamına gelir. Dolayısıyla en uygun dağılım softmax, ulaşılan en büyük değer ise log-sum-exp olur (:numref:`sec_mdl-lagrangian-duality`).

<!--en:d64b21bc-->
$\nabla g(\mathbf{x}^\star) \neq \mathbf{0}$ düzenlilik hipotezinden vazgeçilemez: bu koşul olmadığında bir Lagrange çarpanının var olması bile gerekmez (:exref:`ex_mdl-multivariable-calculus-rayleigh` alıştırması temiz bir karşı örnek sunar). İleride :numref:`sec_mdl-constrained-optimization-duality` bu koşulu KKT koşulları aracılığıyla eşitsizlik kısıtlarına genişletir, :numref:`sec_mdl-lagrangian-duality` ise ikiz problemi geliştirir.

<!--en:f272a6fc-->
Bu bölümdeki her sonuç gradyanı halihazırda biliniyor kabul etti. Kara tahtadaki iki değişkenli bir formül için gradyanı elle hesaplamak zahmetsizdir. Bir milyon ağırlıklı bir sinir ağında ise asıl zor kısım gradyanı verimli biçimde elde etmektir.

<!--en:30ac03ff-->
## Özet

<!--en:c5a25a9a-->
Türevlenebilir bir fonksiyon birinci mertebede adım ile gradyanının iç çarpımı kadar değişir; salt kısmi türevlere sahip olmak bunu garanti etmez. Geometrik olarak negatif gradyan en dik iniş yönünü gösterir ve gradyan her düzey kümesine dik durur. Bir üst mertebede simetrik Hesse matrisi yerel karesel yaklaşıklamayı tanımlar: bir kritik noktada özdeğerlerinin işaretleri minimumları, maksimumları ve eyer noktalarını birbirinden ayırırken tekil yarı tanımlı bir Hesse matrisi testi sonuçsuz bırakır. Değişkenler bir $g(\mathbf{x}) = c$ kısıt yüzeyine sınırlandığında düzey kümelerinin geometrisi $\nabla f = \mathbf{0}$ koşulunu $\nabla f = \mu\nabla g$ Lagrange koşuluyla değiştirir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:9541909e-->
1. **Gradyansız yönlü türevler.** $(x, y) \neq (0, 0)$ için $f(x, y) = x^2 y / (x^2 + y^2)$ ve $f(0, 0) = 0$ olsun.
    1. $f$ fonksiyonunun orijinde sürekli olduğunu gösterin.
    1. $f$ fonksiyonunun orijindeki iki kısmi türevini ve her $\mathbf{u} = [\cos\theta, \sin\theta]^\top$ birim vektörü boyunca oradaki yönlü türevini hesaplayın.
    1. Hiçbir $\mathbf{g}$ vektörünün bu yönlü türevleri $\mathbf{u}\cdot\mathbf{g}$ biçiminde vermediğini, dolayısıyla $f$ fonksiyonunun orijinde türevlenebilir olmadığını gösterin. :numref:`subsec_mdl-gradient` içindeki türevlenebilirlik yeter koşulunun hangi hipotezi sağlanmaz? Bu fonksiyon, oradaki $2xy/(x^2+y^2)$ karşı örneğinin göstermediği neyi gösterir?
   :exlabel:`ex_mdl-multivariable-calculus-no-gradient`

<!--en:472b9572-->
1. **Uzamış bir çanağın gradyanları.** $\kappa \ge 1$ olmak üzere $f(x, y) = x^2 + \kappa y^2$ olsun. En küçükleyicisi orijindir ve $\kappa$ katsayısı $f$ fonksiyonunun $y$ boyunca $x$ yönüne kıyasla ne kadar daha güçlü büküldüğünü ölçer.
    1. $f$ fonksiyonunun $(1, 1)$ noktasından geçen düzey eğrisine teğet bir yön bulun, bunun $\nabla f(1, 1)$ vektörüne dik olduğunu doğrulayın ve $-\nabla f(1, 1)$ ile $(1, 1)$ noktasından en küçükleyiciye uzanan $-[1, 1]^\top$ yönü arasındaki açıyı hesaplayın. Negatif gradyan hangi $(x, y) \neq (0, 0)$ noktalarında doğrudan en küçükleyiciye bakar?
    1. Tüm $(x, y) \neq (0, 0)$ noktaları üzerinden bu açının kosinüsünün en küçük değerini ve bu değere ulaşılan noktaları bulun. (İpucu: $\rho = y/x$ koyun ve $\rho$ üzerinden en küçükleyin.) Bunu $\kappa = 10$ için hesaplayın. $\kappa$ büyüdükçe bu sonuç böyle bir kayıp üzerindeki gradyan inişi adımı için ne ifade eder?

<!--en:01af43f9-->
1. **Düz yönler.**
    1. Orijinde kritik noktaya ve orada $\operatorname{diag}(2, 0)$ Hesse matrisine sahip $(x, y)$ değişkenli üç fonksiyon verin: biri kesin yerel minimuma sahip olsun, biri kesin olmayan bir yerel minimuma sahip olsun, birinin ise yerel minimumu olmasın.
    1. $f(x, y) = (x - y^2)(x - 2y^2)$ fonksiyonu da orijinde $\operatorname{diag}(2, 0)$ Hesse matrisine sahiptir. Orijinden geçen her doğruya kısıtlanışının orada kesin bir yerel minimuma sahip olduğunu gösterin. Düzlemde $f < 0$ olan bölgeyi taslak olarak çizin ve buna rağmen orijinin $f$ için bir yerel minimum olmadığını gösterin. Bu durum, kaybı birkaç yön boyunca yoklayarak bir kritik noktayı sınamak açısından ne ifade eder?
    1. *Maymun eyeri* $f(x, y) = x^3 - 3xy^2$ orijinde bir kritik noktaya sahiptir. Oradaki Hesse matrisini hesaplayın, $f$ fonksiyonunu kutupsal koordinatlarda yazın ve $f$ değerinin azaldığı yönleri bulun. $x^2 - y^2$ eyeriyle karşılaştırıldığında $\|\nabla f\|$ normu orijine olan uzaklıkla nasıl ölçeklenir? Bu durum, söz konusu iki eyerin yakınından başlatılan gradyan inişi için ne ifade eder?
   :exlabel:`ex_mdl-multivariable-calculus-flat`

<!--en:31a5798a-->
1. [code] **Rastgele Hesse matrisleri.** ● Bir yerel minimum Hesse matrisinin $n$ özdeğerinin tamamının negatif olmamasını, yozlaşmamış bir yerel minimum ise hepsinin pozitif olmasını gerektirir; bölümdeki yazı tura sezgiseli ikincisinin olasılığını $2^{-n}$ olarak verir. Bu sezgiseli, $n \times n$ boyutlu $\mathbf{G}$ matrisinin bağımsız standart normal elemanlara sahip olduğu $\mathbf{A} = (\mathbf{G} + \mathbf{G}^\top)/\sqrt{2}$ rastgele simetrik matrisleri üzerinde sınayın.
    1. $n = 2$ için $s = (a_{11} + a_{22})/2$, $d = (a_{11} - a_{22})/2$ ve $a_{12}$ değişkenlerinin bağımsız standart normal değişkenler olduğunu ve $\mathbf{A} \succ 0$ koşulunun tam olarak $s > \sqrt{d^2 + a_{12}^2}$ olduğunda sağlandığını gösterin. Üç boyuttaki standart normal dağılımın dönel simetrisini kullanarak $P(\mathbf{A} \succ 0)$ olasılığını tam olarak hesaplayın ve $2^{-2}$ ile karşılaştırın.
    1. $n \le 5$ için $10^6$ çekiliş, $n = 6$ içinse yığınlar halinde üretilen $10^7$ çekiliş kullanarak $n = 1, \ldots, 6$ için $P(\mathbf{A} \succ 0)$ olasılığını Monte Carlo ile tahmin edin. $\log P$ değerlerini $\log 2^{-n}$ ile birlikte $n$ değişkenine karşı çizin ve tahminlerinize $n$ cinsinden karesel bir eğri uydurun. :citet:`Dean.Majumdar.2006`, büyük $n$ için $\log P \approx -\tfrac{\ln 3}{4} n^2$ olduğunu ispatlar. Bu katsayıyı uydurduğunuz eğrinin karesel katsayısıyla karşılaştırın. Sezgisel yaklaşım bir minimum olasılığını olduğundan yüksek mi yoksa düşük mü tahmin eder ve özdeğerlerin hangi özelliğini göz ardı eder?
    1. Büyük $n$ için $\mathbf{A}$ matrisinin en küçük özdeğeri $-2\sqrt{n}$ yakınına düşer. $n = 5, 10, 20$ için $\mathbf{A} + \beta\mathbf{I}$ matrislerinin yarısının pozitif tanımlı olduğu $\beta$ kaymasını bulun ve $2\sqrt{n}$ ile karşılaştırın. :citet:`Bray.Dean.2007` tarafından incelenen rastgele yüzeylerde bir kritik noktadaki Hesse matrisi böyle kaydırılmış bir matris gibi davranır ve bu kayma rastgele fonksiyonun kritik noktadaki değeri azaldıkça büyür. Elde ettiğiniz sonuç düşük kayıplı kritik noktalar hakkında neye işaret eder?
   :exlabel:`ex_mdl-multivariable-calculus-random-hessians`

<!--en:c1f37814-->
1. [extended] **Doğrusal bir ağın eyer noktaları.** ●● $\mathbf{A}$, $\lambda_1 > \lambda_2 > \cdots > \lambda_n > 0$ özdeğerlerine ve $\mathbf{q}_1, \ldots, \mathbf{q}_n$ ortonormal özvektörlerine sahip $n \times n$ boyutlu simetrik bir matris olsun. Tek gizli birimli, $\mathbf{v}$ girdi ağırlıklı ve $\mathbf{u}$ çıktı ağırlıklı doğrusal bir ağ $\mathbf{x}$ girdisini $\mathbf{u}\mathbf{v}^\top\mathbf{x}$ çıktısına eşler. Beyazlatılmış girdiler ($\mathbb{E}[\mathbf{x}\mathbf{x}^\top] = \mathbf{I}$) ve $\mathbf{A}\mathbf{x}$ hedefleri üzerinde eğitildiğinde beklenen karesel hatasının yarısı şöyledir:

   $$\ell(\mathbf{u}, \mathbf{v}) = \tfrac12 \|\mathbf{A} - \mathbf{u}\mathbf{v}^\top\|_F^2.$$

   :citet:`Baldi.Hornik.1989`, bu tür doğrusal ağların yerel minimumlarının küresel olduğunu gösterdi. Bu problem kritik noktaların tam kümesini türetir ve bunu :citet:`Dauphin.Pascanu.Gulcehre.ea.2014` tarafından doğrusal olmayan ağlar için ölçülen kayıp ile indeks arasındaki ilişkiyle karşılaştırır; bir kritik noktanın *indeksi*, Hesse matrisinin negatif özdeğerlerinin oranıdır.
    1. $\nabla_{\mathbf{u}} \ell$ ve $\nabla_{\mathbf{v}} \ell$ gradyanlarını hesaplayın. Kritik noktaların orijin ile $\alpha \neq 0$ olmak üzere $\mathbf{u} = \alpha\mathbf{q}_i$, $\mathbf{v} = (\lambda_i / \alpha)\mathbf{q}_i$ noktaları olduğunu gösterin ve bunların her birinde $\ell$ kaybını hesaplayın.
    1. $\mathbf{u} = \mathbf{v} = \sqrt{\lambda_i}\,\mathbf{q}_i$ dengeli noktasında ve orijinde $2n \times 2n$ boyutlu Hesse matrisinin özdeğerlerini hesaplayın. (Özbazda Hesse matrisi, $\mathbf{u}$ ve $\mathbf{v}$ içinde $\mathbf{q}_j$ yönündeki her koordinat çifti için birer tane olmak üzere $2 \times 2$ bloklara ayrılır.) Her bir kritik noktada kaç özdeğer negatiftir? Sıfır özdeğerini $\ell$ kaybının bir simetrisiyle açıklayın ve buradan her yerel minimumun küresel olduğu sonucunu çıkarın.
    1. $n = 4$, $(\lambda_1, \ldots, \lambda_4) = (4, 3, 2, 1)$ ve rastgele bir ortonormal özbaz alın. Farklı ölçeklerdeki çok sayıda rastgele başlangıç noktasından Newton yöntemini çalıştırın ve ulaştığı her kritik noktanın kaybını ve indeksini kaydedin. Hesse matrisi orijin dışındaki her kritik noktada tekil olduğundan her Newton adımını en küçük karelerle hesaplayın. :citet:`Dauphin.Pascanu.Gulcehre.ea.2014`, Şekil 1 içindeki gibi kaybı indekse karşı çizin. Newton yöntemi her bir kritik nokta türünde ne sıklıkla sonlanır ve küçük rastgele ilklemelerden başlatılan gradyan inişi nerede sonlanır?
    1. İki gizli birim kullanarak $\mathbf{u}\mathbf{v}^\top$ yerine $\mathbf{U}\mathbf{V}^\top$ koyun; böylece $\mathbf{U}$ ve $\mathbf{V}$ matrisleri $4 \times 2$ boyutlu olsun. Kritik noktaların kayıp değerlerini kerte-bir analizinden öngörün ve bunları Newton yöntemiyle doğrulayın. Kritik noktalarda Hesse matrisinin kaç sıfır özdeğeri vardır ve bunları hangi simetri açıklar? İndeks, kaybın monoton bir fonksiyonu mudur?

<!--en:477fa8f6-->
1. **Lagrange çarpanları ve Rayleigh bölümü.** $\mathbf{A}$, $n \times n$ boyutlu simetrik bir matris olsun. $g(\mathbf{x}) =
   \|\mathbf{x}\|^2 = 1$ kısıtına bağlı olarak $f(\mathbf{x}) =
   \mathbf{x}^\top\mathbf{A}\mathbf{x}$ fonksiyonunu en büyükleyin.
    1. Lagrange koşulunu yazın ve bunun $\mathbf{A}\mathbf{x} = \mu\mathbf{x}$ biçimini aldığını gösterin: her kısıtlı kritik nokta bir birim özvektör, çarpanı ise özdeğerdir.
    1. Her kısıtlı kritik noktada $f(\mathbf{x}) = \mu$ olduğunu gösterin. Kısıtlı bir maksimum neden vardır? Buradan maksimumun $\lambda_{\max}(\mathbf{A})$ ve minimumun $\lambda_{\min}(\mathbf{A})$ olduğu sonucunu çıkarın.
    1. $\mathbf{A} = \left(\begin{smallmatrix} 2 & 1 \\ 1 & 2 \end{smallmatrix}\right)$ için en büyükleyicileri, en küçükleyicileri ve aldıkları değerleri bulun; bir en büyükleyicide $f$ fonksiyonunun bu noktadan geçen düzey kümesinin birim çembere teğet olduğunu kontrol edin.
    1. $g(\mathbf{x}) = \|\mathbf{x}\|^2$ fonksiyonu birim kürenin her noktasında Lagrange önermesinin hangi hipotezini sağlar? Şimdi $\|\mathbf{x}\|^2 = 0$ kısıtına bağlı olarak $\mathbf{c} \neq \mathbf{0}$ için doğrusal $\mathbf{c}^\top\mathbf{x}$ fonksiyonunu en küçükleyin. En küçükleyici nedir ve neden orada hiçbir $\mu$ çarpanı $\nabla f = \mu\nabla g$ eşitliğini sağlamaz?
   :exlabel:`ex_mdl-multivariable-calculus-rayleigh`

<!--en:a8c7d176-->
[Tartışmalar](https://d2l.discourse.group/t/413)

<!--en:1ac47d7c-->
[Tartışmalar](https://d2l.discourse.group/t/1090)

<!--en:f7019250-->
[Tartışmalar](https://d2l.discourse.group/t/1091)

<!--en:f7019250-2-->
[Tartışmalar](https://d2l.discourse.group/t/1091)

<!--en:f2a77a06-->
Çok Değişkenli Kalkülüs<br>**kısmi türevler · gradyan · yönlü türevler · düzey kümeleri · Hesse matrisi · kritik noktalar · Lagrange çarpanları**

<!--en:deb05fe5-->
::: {.slide title="Milyonlarca Ağırlık Üzerinde Ortak Parametre Hareketleri"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:f565375c-->
- **Kesitlerden ortak adımlara:** Gradyan inişi $N = 10^6$ ağırlığın tamamını $\boldsymbol{\epsilon} \in \mathbb{R}^N$ adımıyla aynı anda günceller.

<!--en:6b5f5e37-->
- **Birinci mertebe eğimler için tek vektör:** Sütun **gradyan** vektörü $\nabla_{\mathbf{w}}\ell$, her küçük ortak hareketi $\boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell$ üzerinden öngörür ve en dik çıkış yönünü gösterir.

<!--en:720887e0-->
- **Yüzey eğriliği için tek matris:** Simetrik **Hesse matrisi** $\mathbf{H}_\ell$, yönlü bükülmeyi yakalar ve minimumlar ile eyer noktalarını sınıflandırır.

<!--en:242317d8-->
::: {.slide title="Kısmi Türevler ve Log-Sum-Exp Ortak Örneği"}

<!--en:965259cb-->
[Koordinat Kesitleri]{.kicker}

<!--en:57a9f6f1-->
- **Koordinat kesiti türevi:** $w_i$ dışındaki tüm koordinatları dondurmak $\partial\ell/\partial w_i$ kısmi türevini tanımlar.

<!--en:cf40847b-->
- **Log-sum-exp $f(x, y) = \log(e^x + e^y)$:** $\frac{\partial f}{\partial x} = \frac{e^x}{e^x+e^y}$ ve $\frac{\partial f}{\partial y} = \frac{e^y}{e^x+e^y}$ kısmi türevleri $\mathbf{p} = \operatorname{softmax}(x, y)$ olasılık vektörünü oluşturur.

<!--en:34153e63-->
- **$(0, \log 2)$ noktasında:** $f = \log 3$ ve $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$.

<!--en:619a6ab1-->
::: {.slide title="Çok Değişkenli Türevlenebilirlik ve Gradyan"}

<!--en:2e3fe40a-->
[Birinci Mertebeden Doğrusal Model]{.kicker}

<!--en:e28c9c4b-->
- **Çok değişkenli türevlenebilirlik:** $\ell(\mathbf{w} + \boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w}) + o(\|\boldsymbol{\epsilon}\|)$.

<!--en:980d5a1e-->
- **Kısmi türevler doğrusal dönüşümü neden sabitler:** $\boldsymbol{\epsilon} = h\mathbf{e}_i$ boyunca yoklama yapmak $\Lambda(\mathbf{e}_i) = \partial\ell/\partial w_i$ değerini zorunlu kılar; böylece $\Lambda(\boldsymbol{\epsilon}) = \sum_i \epsilon_i \frac{\partial\ell}{\partial w_i}$ olur.

<!--en:0f527002-->
- **$(0, \log 2)$ noktasında ortak öngörü:** $\boldsymbol{\epsilon} = (0.01, -0.03)$ adımı $\Delta f \approx \tfrac{1}{3}(0.01) + \tfrac{2}{3}(-0.03) = -0.01667$ değişimini öngörür.

<!--en:2ed3f7f0-->
::: {.slide title="Kısmi Türevler Tek Başına Neden Yetmez?"}

<!--en:2287b2d2-->
[Türevlenebilirlik Tuzağı]{.kicker}

<!--en:31485fc9-->
- **Patolojik sırt $f(x, y) = \frac{2xy}{x^2+y^2}$ ($f(0,0)=0$):** Her iki eksen boyunca özdeş olarak sıfırdır ($\partial_x f(0,0) = \partial_y f(0,0) = 0$), ancak $y = x \neq 0$ köşegeni boyunca $1$ değerini alır.

<!--en:9897e685-->
- **$C^1$ yeter koşulu:** Tüm kısmi türevler $\mathbf{w}$ komşuluğunda mevcut ve $\mathbf{w}$ noktasında **sürekliyse**, $\ell$ fonksiyonunun $\mathbf{w}$ noktasında türevlenebilir olduğu kesinleşir.

<!--en:041912a5-->
::: {.slide title="Deneysel Kontrol: Doğrusal Hata O(‖ε‖²) Hızıyla Küçülür"}

<!--en:1b718c47-->
[Sayısal Doğrulama]{.kicker}

<!--en:68524fd6-->
Türevlenebilirlik yalnızca doğrusal yaklaşıklama hatasının $o(\|\boldsymbol{\epsilon}\|)$ olduğunu vaat eder, ancak log-sum-exp gibi düzgün fonksiyonlarda $\boldsymbol{\epsilon} = (0.01, -0.03)$ adımını on kat küçültmek hatayı yüz kat daraltır:

<!--en:6487f384-->
$\|\boldsymbol{\epsilon}\| = 3.2 \times 10^{-2}$ değerinde doğrusal model $1.786 \times 10^{-4}$ kadar şaşar; $\|\boldsymbol{\epsilon}\|$ adımını $10\times$ ve $100\times$ küçültmek farkı $1.779 \times 10^{-6}$ ve $1.778 \times 10^{-8}$ düzeylerine düşürerek karesel $O(\|\boldsymbol{\epsilon}\|^2)$ hata azalışını gösterir.

<!--en:c81fbf5f-->
::: {.slide title="Yönlü Türevler: Herhangi Bir Işın Boyunca Eğimler"}

<!--en:4d2b930e-->
[Gradyanın İzdüşümleri]{.kicker}

<!--en:3328504c-->
- **Yönlü türev formülü:** Herhangi bir $\mathbf{u}$ birim vektörü ($\|\mathbf{u}\|_2 = 1$) için $D_{\mathbf{u}}\ell(\mathbf{w}) = \lim_{h \to 0}\frac{\ell(\mathbf{w}+h\mathbf{u})-\ell(\mathbf{w})}{h} = \mathbf{u}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w})$.

<!--en:47c9c10f-->
- **$\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$ ile $(0, \log 2)$ noktasında üç ışın:**
  - Kayma ışını $(1, 1)/\sqrt{2}$ yönünde eğim $+1/\sqrt{2} \approx +0.707$ olur.
  - En dik iniş $-(1, 2)/\sqrt{5}$ yönünde eğim $-\sqrt{5}/3 \approx -0.745$ olur.
  - Eşyükselti teğeti $(2, -1)/\sqrt{5}$ yönünde eğim $0$ olur.

<!--en:2b09798f-->
::: {.slide title="Cauchy-Schwarz Eşitsizliğiyle En Dik İniş"}

<!--en:106df48d-->
[Birinci Mertebeden Optimizasyon]{.kicker}

<!--en:f33723a9-->
- **Yönlü eğimler üzerinde Cauchy–Schwarz sınırı:** Herhangi bir $\mathbf{v}$ birim vektörü ($\|\mathbf{v}\|_2 = 1$) için,
  $$-\|\nabla \ell\|_2 \le \mathbf{v} \cdot \nabla \ell \le \|\nabla \ell\|_2$$

<!--en:c5c10359-->
- **Tekil en dik yönler:** Üst sınıra yalnızca $\mathbf{v} = +\nabla \ell / \|\nabla \ell\|_2$ (en dik çıkış), alt sınıra ise yalnızca $\mathbf{v} = -\nabla \ell / \|\nabla \ell\|_2$ (en dik iniş) ile ulaşılır.

<!--en:650d5635-->
- **Norm bağımlılığı (SGD ve Adam):** "En dik" kavramı adımı kısıtlayan norma bağlıdır: $\|\mathbf{v}\|_\infty \le 1$ biçimindeki $\ell_\infty$ kutu kısıtı altında en dik iniş adımı koordinat bazında $-\operatorname{sign}(\nabla \ell)$ olup Adam'ın normalleştirilmiş güncellemelerine yakından benzer.

<!--en:180fe76d-->
::: {.slide title="Gradyanlar Düzey Kümelerine Dik Durur"}

<!--en:33e43f76-->
[Eşyükselti Geometrisi]{.kicker}

<!--en:a4a0c32b-->
- **Düzey kümesi eğrileriyle ispat:** $\{\ell(\mathbf{x}) = c\}$ içinde yatan, $\boldsymbol{\gamma}(0) = \mathbf{x}$ ve hızı $\mathbf{v} = \boldsymbol{\gamma}'(0)$ olan herhangi bir $\boldsymbol{\gamma}(t)$ eğrisi için $\ell(\boldsymbol{\gamma}(t)) = c$ özdeşliğinin türevini almak $0 = \mathbf{v}\cdot\nabla\ell(\mathbf{x})$ verir.

<!--en:5a4c17df-->
- **$(0, \log 2)$ noktasında LSE doğrulaması:** $e^x + e^y = 3$ düzey eğrisinin teğeti $\mathbf{v} = (e^y, -e^x) = (2, -1)$ olup $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$ gradyanına diktir.

<!--en:ad11918a-->
::: {.slide title="Kayıp Yüzeylerinin Teğet Düzlemleri"}

<!--en:d3267e4f-->
[Yüzey Doğrusallaştırması]{.kicker}

<!--en:5c66016f-->
- **Doğrusal yaklaşıklamanın grafiği:** Birinci mertebeden açılımdaki $o(\|\mathbf{x} - \mathbf{x}_0\|)$ kalanını atmak, $\mathbf{x}_0$ noktasında $z = f(\mathbf{x})$ yüzeyinin **teğet düzlemini** tanımlar:
  $$z = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0) \cdot (\mathbf{x} - \mathbf{x}_0)$$

<!--en:7fcb4898-->
- **3B yüzey normali ve 2B eşyükselti normali:** Düzlemi $\nabla f(\mathbf{x}_0) \cdot (\mathbf{x} - \mathbf{x}_0) - (z - f(\mathbf{x}_0)) = 0$ olarak yeniden yazmak, $(\mathbf{x}, z)$ uzayında $[\nabla f(\mathbf{x}_0), -1]^\top$ (veya $[-\nabla f(\mathbf{x}_0), 1]^\top$) vektörünün teğet düzleme dik olduğunu gösterir.

<!--en:fa432f02-->
- **Yatay kesit:** Bu 3B normali taban düzlemine izdüşürmek $z$ bileşenini düşürür ve düzey eğrisine dik olan $\nabla f(\mathbf{x}_0)$ gradyanını bırakır.

<!--en:b49993f4-->
::: {.slide title="Kritik Noktalar ve Küresel Varlık Kontrolleri"}

<!--en:1bcd4dc3-->
[Birinci Mertebeden En Uygunluk]{.kicker}

<!--en:753637cc-->
- **Kritik noktalar ($\nabla f(\mathbf{x}_0) = \mathbf{0}$):** $\psi(x, y) = x e^{-x^2 - y^2}$ için $\nabla\psi = \mathbf{0}$ koşulu $y = 0$ ve $x = \pm 1/\sqrt{2}$ ($\psi \approx \mp 0.4289$) sonuçlarını zorunlu kılar.

<!--en:20d50000-->
- **Küresel kontroller neden zorunludur:** Tek başına $\nabla f = \mathbf{0}$ bir minimumun var olduğunu kanıtlamaz ($0$ noktasında $x^3$).

<!--en:b841664c-->
- **Tıkız disk sınırı:** $R = 2$ dışında $|\psi| \le 2e^{-4} < 0.04$ olduğundan uç değer teoremi $(-1/\sqrt{2}, 0)$ noktasının küresel minimum olduğunu belgeler.

<!--en:dad70a1a-->
::: {.slide title="Hesse Matrisi ve Log-Sum-Exp Eğriliği"}

<!--en:c0496c30-->
[İkinci Kısmi Türevler]{.kicker}

<!--en:3e5b35a0-->
- **Hesse elemanları:** $[\mathbf{H}_f(\mathbf{x})]_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}(\mathbf{x})$, $j$. eğimin $i$. eksen boyunca nasıl değiştiğini ölçer.

<!--en:135dcc7e-->
- **Log-sum-exp Hesse matrisi:** $p_i = e^{x_i}/\sum_k e^{x_k}$ türevini almak $\mathbf{H}_f(\mathbf{x}) = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ matrisini verir.

<!--en:b190d2df-->
- **$(0, \log 2)$ noktasında spektrum:** $(1, 1)^\top$ boyunca (düz kayma ışını) $0$ özdeğeri ve $(1, -1)^\top$ boyunca $\tfrac{4}{9}$ özdeğeri.

<!--en:02a899d7-->
::: {.slide title="Hesse Matrisinin Simetrisi: Clairaut-Schwarz Teoremi"}

<!--en:eb70e62e-->
[Karışık Kısmi Türevler]{.kicker}

<!--en:4f61e472-->
- **Clairaut–Schwarz teoremi:** $\partial^2_{ij}f$ ve $\partial^2_{ji}f$ karışık kısmi türevleri $\mathbf{x}$ noktasında sürekli olduğunda birbirine eşittir; dolayısıyla $\mathbf{H}_f(\mathbf{x}) = \mathbf{H}_f(\mathbf{x})^\top$ olur.

<!--en:e775a1aa-->
- **Simetrik ikinci fark ispatı:** Her iki sıra da $i \leftrightarrow j$ altında simetrik olan aynı dört köşeli $\Delta_h$ oranının limitidir.

<!--en:57e24984-->
- **Spektral teorem kazancı:** Her $C^2$ Hesse matrisi gerçel özdeğerlere ve ortonormal bir özbazı vardır.

<!--en:eb0abae3-->
::: {.slide title="Çok Değişkenli İkinci Mertebeden Taylor Açılımı"}

<!--en:88aa9790-->
[Karesel Yaklaşıklama]{.kicker}

<!--en:3d4f3430-->
- **1B kesite indirgeme ($\varphi(t) = f(\mathbf{x}_0 + t\boldsymbol{\delta})$):** $\varphi'(t) = \nabla f\cdot\boldsymbol{\delta}$ ve $\varphi''(t) = \boldsymbol{\delta}^\top\mathbf{H}_f\boldsymbol{\delta}$.

<!--en:82879b0a-->
- **Tam Lagrange biçimi:** Doğru parçası üzerindeki bir $\boldsymbol{\xi}$ için $f(\mathbf{x}_0 + \boldsymbol{\delta}) = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)\cdot\boldsymbol{\delta} + \tfrac{1}{2}\boldsymbol{\delta}^\top\mathbf{H}_f(\boldsymbol{\xi})\boldsymbol{\delta}$.

<!--en:8fe5c80c-->
- **Yerel karesel çanak:** $\mathbf{H}_f(\boldsymbol{\xi})$ yerine $\mathbf{H}_f(\mathbf{x}_0)$ koymak $o(\|\boldsymbol{\delta}\|^2)$ mertebesinde ($C^3$ için $O(\|\boldsymbol{\delta}\|^3)$) bir kalan bırakır.

<!--en:9b515222-->
::: {.slide title="Doğrusal Model Farkını Hesse Matrisiyle Öngörmek"}

<!--en:fc917b85-->
[İkinci Mertebeden Doğruluk]{.kicker}

<!--en:63962d6f-->
$(0, \log 2)$ noktasında $\boldsymbol{\epsilon} = (0.01, -0.03)$ adımıyla log-sum-exp için $\tfrac{1}{2}\boldsymbol{\epsilon}^\top \mathbf{H}_f \boldsymbol{\epsilon} = \tfrac{1}{9}(\epsilon_1 - \epsilon_2)^2$ $= \tfrac{1}{9}(0.04)^2$ $\approx 1.7778 \times 10^{-4}$ karesel terimi, ölçülen $1.786 \times 10^{-4}$ farkını iki basamağa kadar (%0.5 hata payı içinde) öngörür:

<!--en:0c325ce8-->
Gerçek fark ile $\tfrac{1}{2}\boldsymbol{\epsilon}^\top \mathbf{H}_f \boldsymbol{\epsilon}$ arasındaki küçük artık fark ($\approx 8 \times 10^{-7}$), üçüncü mertebeden $O(\|\boldsymbol{\epsilon}\|^3)$ Taylor terimidir ve $\|\boldsymbol{\epsilon}\|$ on kat küçüldüğünde bin kat düşer.

<!--en:a055ef9d-->
::: {.slide title="Eğri Bir Yüzeyi ve Taylor Çanağını Görselleştirmek"}

<!--en:a5996e51-->
[3B Karesel Uyum]{.kicker}

<!--en:208711af-->
- **$(-1, 0)$ noktasında $\psi(x, y) = x e^{-x^2 - y^2}$ fonksiyonunun karesel modeli:** $\psi(-1, 0) = -e^{-1}$, $\nabla \psi(-1, 0) = (-e^{-1}, 0)^\top$ ve $\mathbf{H}_\psi(-1, 0) = 2e^{-1}\mathbf{I}$ ile ikinci mertebeden karesel Taylor yaklaşıklaması şöyledir:
  $$q(x, y) = e^{-1}\bigl(-1 - (x + 1) + (x + 1)^2 + y^2\bigr)$$

<!--en:e4142b94-->
- **Geometrik uyum:** $(-1, 0)$ yakınında $z = \psi(x, y)$ yüzeyi (mavi yüzey) ile $z = q(x, y)$ Taylor paraboloidi (turuncu yüzey) değer, gradyan ve eğrilik bakımından çakışır.

<!--en:568bfc03-->
::: {.slide title="Taylor Çanağında Kübik Kalan Ölçeklenmesini Doğrulamak"}

<!--en:8283c3dc-->
[Üçüncü Mertebeden Kalan]{.kicker}

<!--en:06e1dc4b-->
$(-1, 0)$ noktasından $(-1 + d, d)$ adımlarıyla uzaklaşarak $\psi(x, y)$ ve ikinci mertebeden karesel yaklaşıklaması $q(x, y)$ değerlerini hesaplamak, kalanın $O(d^3)$ olarak ölçeklendiğini doğrular:

<!--en:e8bd4623-->
$d$ koordinat adımını $0.05$ değerinden $0.10$ değerine iki katına çıkarmak $|\psi - q|$ farkını yaklaşık $8 = 2^3$ katına çıkarır ($0.000119 \to 0.000921$). Her adımda bu yerel karesel modelin en küçükleyicisine doğrudan sıçramak çok değişkenli Newton yöntemidir.

<!--en:2b9d7c63-->
::: {.slide title="Özdeğerler Üzerinden İkinci Türev Testi"}

<!--en:4115ea21-->
[Kritik Nokta Sınıflandırması]{.kicker}

<!--en:df1d8a8c-->
$\nabla f(\mathbf{x}_0) = \mathbf{0}$ kritik noktasında $\mathbf{v}$ vektörünü simetrik $\mathbf{H} = \mathbf{H}_f(\mathbf{x}_0)$ Hesse matrisinin $\{(\lambda_i, \mathbf{q}_i)\}$ ortonormal özbazında açmak karesel biçimi köşegenleştirir:

<!--en:b6fb7f74-->
**Önerme ($\nabla f(\mathbf{x}_0) = \mathbf{0}$ noktasında ikinci mertebeden en uygunluk koşulları):**

<!--en:f1a17e96-->
1. **Yerel minimum için gerek koşul:** $\mathbf{x}_0$ bir yerel minimum ise $\mathbf{H} \succeq 0$ olur (tüm $\lambda_i \ge 0$ değerleri için).

<!--en:5437e4c3-->
2. **Kesin yerel minimum için yeter koşul:** $\mathbf{H} \succ 0$ ise (tüm $\lambda_i > 0$ değerleri için), küçük $\boldsymbol{\delta} \ne \mathbf{0}$ adımları için $f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) \ge \tfrac{1}{4}\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$ olur; dolayısıyla $\mathbf{x}_0$ bir kesin yerel minimumdur ($\mathbf{H} \prec 0$ ise kesin yerel maksimumdur).

<!--en:050c2b4f-->
3. **Eyer noktası:** $\mathbf{H}$ hem kesin pozitif hem de kesin negatif özdeğerlere sahipse $f$ pozitif özvektörler boyunca yükselir, negatif özvektörler boyunca düşer; dolayısıyla $\mathbf{x}_0$ bir **eyer noktasıdır**.

<!--en:e1914550-->
::: {.slide title="Kritik Noktalarda Dört Eğrilik Rejimi"}

<!--en:b8d63b39-->
[Geometrik Sınıflandırma]{.kicker}

<!--en:bf2979a1-->
- **(a) $\mathbf{H} \succ 0$ (yerel minimum noktası):** Tüm özdeğerler pozitiftir ($(-1/\sqrt{2}, 0)$ noktasında $\psi$); eşyükselti eğrileri elipstir ve $-\mathbf{H}\mathbf{v}$ içeri doğru bakar.

<!--en:9688b44b-->
- **(b) $\mathbf{H} \prec 0$ (yerel maksimum noktası):** Tüm özdeğerler negatiftir ($(+1/\sqrt{2}, 0)$ noktasında $\psi$); yüzey her yönde aşağı doğru bükülür.

<!--en:cc85f50d-->
- **(c) Belirsiz işaretli $\mathbf{H}$ (eyer noktası):** Karışık işaretler ($\mathbf{0}$ noktasında $x^4 + y^4 - 4xy$ üzerinde $\lambda = \pm 4$); hiperbolik eşyükselti eğrileri bir eksen boyunca içeri, diğer eksen boyunca dışarı akar.

<!--en:92161b68-->
- **(d) Tekil yarı tanımlı $\mathbf{H}$ (sonuçsuz durum):** Sıfır özdeğeri kontrolü yüksek mertebeden terimlere bırakır ($x^2 + y^4$ bir minimum, $x^2 - y^4$ bir eyer noktasıdır; oysa her ikisi için de $\mathbf{H}(\mathbf{0}) = \operatorname{diag}(2, 0)$ olur).

<!--en:2ab5fd70-->
::: {.slide title="Sayısal Sınıflandırma ve Düz Yön Tuzakları"}

<!--en:de9e7a8c-->
[Sonlu Fark Hesse Matrisleri]{.kicker}

<!--en:c3d2a13b-->
Merkezi ikinci farklardan $2 \times 2$ boyutlu bir Hesse matrisi hesaplayıp kritik noktaları özdeğerlerine göre sınıflandırmak, düz dördüncü dereceden yönler boyunca oluşan sonlu fark kesme hatasının gerçek eğrilik sanılmaması için pozitif bir `tol` sıfır toleransı gerektirir:

<!--en:27a54583-->
$(0, 0)$ noktasındaki $x^2 + y^4$ oluğunda gerçek ikinci kısmi türev $\partial_{yy} f(0, 0)$ değeri $0$ olduğu halde $h = 10^{-4}$ adımlı sonlu farklar $2h^2 = 2 \times 10^{-8} > 0$ döndürür. `tol=1e-6` seçimi ikinci mertebe testini haklı olarak **sonuçsuz** diye işaretler.

<!--en:22b609ce-->
::: {.slide title="Yüksek Boyutlu Yüzeylerde Neden Eyer Noktaları Baskındır?"}

<!--en:35911c1c-->
[Rastgele Matris Kuramı]{.kicker}

<!--en:4684577f-->
- **Rastgele Hesse matrislerinde özdeğer itmesi:** $n$ boyutta yerel bir minimum $n$ özdeğerin tamamının pozitif olmasını gerektirir. GOE rastgele simetrik matrisleri için $P(\mathbf{H} \succ 0) \sim \exp(-\frac{\ln 3}{4}n^2) \ll 2^{-n}$ olur.

<!--en:2c53a462-->
- **Kayıp ve indeks ilişkisi (Dauphin vd., 2014):** Yüksek kayıplı kritik noktalar ezici çoğunlukla eyer noktasıdır (yüksek negatif $\lambda_i$ oranı); yerel minimumlar ise küresel minimum kayıp tabanı yakınında yoğunlaşır.

<!--en:4cd049ec-->
::: {.slide title="Kısıtlı Optimizasyon ve Lagrange Çarpanları"}

<!--en:ef374ef9-->
[Kısıt Yüzeyleri]{.kicker}

<!--en:3dc97455-->
- **$\mathbf{x}$ değişkenini $\{g(\mathbf{x}) = c\}$ kümesine kısıtlamak:** Kısıtlı bir $\mathbf{x}^\star$ yerel en uygun noktasında kısıt yüzeyine teğet her $\mathbf{v}$ hareketi $f$ içinde birinci mertebeden sıfır değişim üretmelidir; dolayısıyla $\mathbf{v} \cdot \nabla f(\mathbf{x}^\star) = 0$ olur.

<!--en:289f71f3-->
- **Teğetlikte gradyanlar hizalanır:** $\nabla g(\mathbf{x}^\star) \ne \mathbf{0}$ kısıt yüzeyine dik olduğundan $\nabla g(\mathbf{x}^\star)$ vektörüne dik olan her vektör $\nabla f(\mathbf{x}^\star)$ vektörüne de diktir ve bu durum **Lagrange koşulunu** zorunlu kılar:
  $$\nabla f(\mathbf{x}^\star) = \mu\,\nabla g(\mathbf{x}^\star)$$

<!--en:319f81f9-->
- **Çözümlü örnek ($xy = 1$ üzerinde $\min x^2 + y^2$):** $xy = 1$ kısıtıyla $(2x, 2y) = \mu(y, x)$ sistemi $\mu = 2$ çarpanını ve karesel uzaklığı $2$ olan en yakın $\pm(1, 1)$ noktalarını verir.

<!--en:ba3d41c5-->
::: {.slide title="Kavram Kontrolü: Çok Değişkenli Kalkülüs"}

<!--en:b6d9a92f-->
[Tekrar ve Uygulama]{.kicker}

<!--en:2102d872-->
Yönlü türevler, Hesse özdeğerleri ve Lagrange çarpanları konusundaki kavrayışınızı sınayın:

<!--en:f9c4ee5f-->
1. **Yönlü türev ve düzey kümeleri:** $(0, \log 2)$ noktasında log-sum-exp fonksiyonu $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$ gradyanına sahiptir. Tüm $\mathbf{u}$ birim vektörleri üzerinden olası en büyük $D_{\mathbf{u}}f$ yönlü türevi nedir ve hangi $\mathbf{u}$ birim vektörü boyunca gerçekleşir?

<!--en:44261c89-->
2. **Hesse sınıflandırması:** $\nabla f(\mathbf{x}_0) = \mathbf{0}$ ve $\mathbf{H}_f(\mathbf{x}_0) = \begin{bmatrix} 1 & 3 \\ 3 & 1 \end{bmatrix}$ olduğunu varsayalım. $\mathbf{x}_0$ bir yerel minimum mu, yerel maksimum mu yoksa eyer noktası mıdır?

<!--en:37c65462-->
3. **Maksimum entropi için Lagrange çarpanı:** $g(\mathbf{p}) = \sum_i p_i = 1$ kısıtı altında $\mathbf{z} \cdot \mathbf{p} - \sum_i p_i \log p_i$ ifadesini en büyüklemek $z_i - \log p_i - 1 = \mu$ koşulunu verir. Bunu hangi $\mathbf{p}^\star$ olasılık dağılımı çözer?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:d4e69fb7-->
1. Cauchy–Schwarz eşitsizliği gereği en büyük yönlü türev $\|\nabla f\|_2 = \sqrt{(1/3)^2 + (2/3)^2} = \sqrt{5}/3 \approx 0.745$ olup $\mathbf{u} = \nabla f / \|\nabla f\|_2 = \frac{1}{\sqrt{5}}(1, 2)^\top$ yönünde elde edilir.

<!--en:a0acc007-->
2. $\mathbf{H}_f(\mathbf{x}_0)$ matrisinin izi $2$, determinantı ise $1 - 9 = -8 < 0$ değerindedir ($(1,1)^\top$ boyunca $\lambda_1 = 4 > 0$ ve $(1,-1)^\top$ boyunca $\lambda_2 = -2 < 0$ özdeğerleri). Özdeğerler zıt işaretli olduğundan köşegen elemanları pozitif olsa da $\mathbf{x}_0$ bir **eyer noktasıdır**.

<!--en:53acb240-->
3. $z_i - \log p_i - 1 = \mu$ bağıntısını çözmek $p_i = e^{z_i - 1 - \mu} \propto e^{z_i}$ verir; $\sum_i p_i = 1$ olacak biçimde normalleştirmek $p_i^\star = e^{z_i} / \sum_k e^{z_k}$ **softmax** dağılımını üretir.

<!--en:7555a790-->
::: {.slide title="Özet: Çok Değişkenli Kalkülüs Araç Kutusu"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:3eff081a-->
| Matematiksel nesne / kural | Formül ve koşul | Geometrik ve derin öğrenme yorumu |

<!--en:23f07d28-->
| **Çok değişkenli doğrusal model** | $\ell(\mathbf{w}+\boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w}) + o(\|\boldsymbol{\epsilon}\|)$ | Kısmi türevler sürekli olduğunda ($C^1$) geçerlidir; ortak ağırlık hareketlerini öngörür |

<!--en:1b16d638-->
| **Yönlü türev** | $D_{\mathbf{u}}\ell(\mathbf{w}) = \mathbf{u} \cdot \nabla_{\mathbf{w}}\ell(\mathbf{w})$ ($\|\mathbf{u}\|_2 = 1$) | $\mathbf{u}$ ışını boyunca anlık eğim; $[-\|\nabla\ell\|_2, +\|\nabla\ell\|_2]$ aralığında sınırlıdır |

<!--en:68cf66de-->
| **En dik iniş ve eşyükseltiler** | $\mathbf{u}^\star = -\nabla\ell / \|\nabla\ell\|_2$; $\mathbf{v}_{\text{tangent}} \cdot \nabla\ell = 0$ | $-\nabla\ell$, $\{\ell = c\}$ düzey kümelerine dik olarak yokuş aşağı yönelir |

<!--en:5ccef131-->
| **Simetrik Hesse matrisi $\mathbf{H}_f$** | $[\mathbf{H}_f]_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j} = \frac{\partial^2 f}{\partial x_j \partial x_i}$ | Yüzey eğriliğini yakalar; log-sum-exp için $\mathbf{H} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ |

<!--en:d9329394-->
| **İkinci mertebeden Taylor modeli** | $f(\mathbf{x}_0+\boldsymbol{\delta}) \approx f(\mathbf{x}_0) + \nabla f\cdot\boldsymbol{\delta} + \tfrac{1}{2}\boldsymbol{\delta}^\top\mathbf{H}_f\boldsymbol{\delta}$ | Yerel karesel çanak; teğet düzleminin $O(\|\boldsymbol{\delta}\|^2)$ farkını açıklar |

<!--en:0045b466-->
| **İkinci türev testi** | $\nabla f(\mathbf{x}_0)=\mathbf{0}$ noktasında $\mathbf{v}^\top\mathbf{H}\mathbf{v} = \sum_i \lambda_i (\mathbf{q}_i^\top\mathbf{v})^2$ | $\lambda_i > 0 \Rightarrow$ kesin minimum; $\lambda_i < 0 \Rightarrow$ kesin maksimum; karışık işaretler $\Rightarrow$ eyer noktası |

<!--en:5a5a07b6-->
| **Lagrange çarpanları** | $g(\mathbf{x}) = c$ üzerinde $\nabla f(\mathbf{x}^\star) = \mu\,\nabla g(\mathbf{x}^\star)$ | $f$ düzey kümesi kısıt yüzeyine teğettir ($\nabla g(\mathbf{x}^\star) \ne \mathbf{0}$) |
