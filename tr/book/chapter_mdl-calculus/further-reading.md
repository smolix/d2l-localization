<!--en:7902ddfd-->
# İleri Okuma

<!--en:d2ffd1d7-->
Bu bölüm boyunca temel sonuçlarımızı, derin öğrenme uygulamalarının sıkça esnettiği temiz varsayımlar altında kanıtladık: bir ReLU ağı keskin kırılma noktalarıyla doludur, ters kip şeridi GPU belleğini kolayca aşabilir ve bin boyutlu bir integral ızgara üzerine yerleştirilemez. Aşağıdaki kısa notlar bu varsayımlar bozulduğunda ne olduğunu özetler; ardından bölümün temel konularını kapsayan seçilmiş ders kitapları, dersler ve öğretici kaynaklar listelenir. Günlük eğitim süreçlerini doğrudan ilgilendiren iki konu öncelikle okunmaya değerdir: kırılma noktaları üzerinden geri yayılımın hangi anlamda geçerli kaldığını açıklayan korunumlu alanlar ve uzun hesaplamalarda belleği yönetilebilir düzeyde tutan özyinelemeli kontrol noktalama. Kitabın geri kalanındaki hiçbir kısım bu bölüme bağlı değildir.

<!--en:6b973d86-->
## Kırılma Noktalarında Türevler

<!--en:aff6a25c-->
### Korunumlu Alanlar

<!--en:358b97f6-->
:numref:`sec_mdl-single_variable_calculus` içinde gösterildiği üzere, standart $\mathrm{ReLU}'(0)=0$ kabulünü benimsemek ilginç bir aykırılığa yol açar: birim fonksiyonu $\mathrm{ReLU}(x)-\mathrm{ReLU}(-x)=x$ biçiminde yazarsak geri yayılım $x=0$ noktasında eğim olarak $0$ döndürür; oysa bu sayı $x$ fonksiyonunun ne gerçek türevidir ne de geçerli bir alt gradyanıdır. Klasik alt diferansiyeller bu davranışı açıklayamaz; çünkü bileşen fonksiyonlar dışbükeyliğini yitirdiğinde toplam ve zincir kuralları eşitlik olarak değil, yalnızca küme kapsama bağıntısı olarak geçerli kalır. Bu boşluğu kapatmak amacıyla :citet:`Bolte.Pauwels.2021`, kuruluşu gereği zincir kuralına uyan ve ölçüsü sıfır olan bir kümenin dışında her yerde olağan gradyanla örtüşen, küme değerli türev genellemeleri olan *korunumlu alanları* tanıttı. Her kırılma noktasında sabit bir eğim seçimiyle çalıştırılan geri yayılım her zaman böyle bir alanın bir elemanını döndürür. Peki kırılma noktalarından oluşan bu istisnai küme neden zararsız ölçüde küçüktür? Rademacher teoremine göre :cite:`Rademacher.1919`, $\mathbb R^n$ üzerindeki her Lipschitz fonksiyon hemen her yerde türevlenebilir; dolayısıyla bir ReLU ağının kayıp fonksiyonundaki kırılma noktaları ölçüsü sıfır olan bir küme kaplar.

<!--en:303b85df-->
Aynı çalışma, bu geri yayılım değerleriyle sürülen stokastik gradyan inişinin yine de yakınsayıp yakınsamadığına ilişkin pratik soruyu da yanıtlar. Standart sinir ağı katmanlarından kurulan kayıp fonksiyonları için, yinelemelerin sınırlı kaldığı ve adım büyüklükleri ile gradyan gürültüsüne dair olağan koşulların sağlandığı varsayıldığında, yinelemeler korunumlu alanın sıfırı içerdiği kritik noktalar kümesine yakınsar. Bu güvence tam aritmetikte geçerlidir; sonlu hassasiyetli kayan nokta aritmetiğinde ise yinelemeler fiilen kırılma noktalarının üzerine düşebilir. :numref:`sec_mdl-single_variable_calculus`, :citet:`Bertoin.Bolte.Gerchinovitz.ea.2021` tarafından ölçülen ve yazarların 2023 düzeltme notunda güncellenen sonuçlara dayanarak bunun üç farklı sayısal hassasiyette ne sıklıkla gerçekleştiğini aktarır ve $\mathrm{ReLU}'(0)$ seçiminin eğitimi ne kadar az etkilediğini gösterir.

<!--en:6e481674-->
### Alt Gradyan Yöntemleri

<!--en:862dfc2d-->
Düzgün optimizasyon, gradyanın tersi yönünde atılan küçük bir adımın amaç fonksiyonunu küçülttüğünü garanti eden iniş lemmasına dayanır. Düzgün olmayan fonksiyonlar bu garantiyi bozar: :numref:`sec_mdl-single_variable_calculus` içinde gösterildiği gibi $|x|$ fonksiyonunun minimum noktasında geçerli alt gradyan $\tfrac12$ aslında yokuş yukarı yönü gösterir. Buna karşın alt gradyan yöntemi şaşırtıcı biçimde yine de yakınsar; çünkü yakınsama analizi amaç fonksiyonunun değerini değil, bir minimum noktasına olan Öklid uzaklığını izler. $\sum_t\eta_t=\infty$ ve $\sum_t\eta_t^2<\infty$ koşullarını sağlayan azalan adım büyüklükleriyle, o ana dek görülen en iyi amaç değeri minimuma yakınsar. En uygun yakınsama hızına ulaşmak ise farklı bir adım çizelgesi gerektirir: alt gradyanlarının normu en fazla $G$ olan dışbükey bir fonksiyonda, bir minimum noktasından $R$ uzaklıkta başlandığında sabit $R/(G\sqrt T)$ adım büyüklüğü, $T$ yineleme içindeki en iyi noktayı minimumun $RG/\sqrt T$ komşuluğuna getirir. Boyut $T$'yi aştığında yalnızca alt gradyanlara dayanan hiçbir yöntem bu hızı sabit bir çarpandan fazla iyileştiremez :cite:`Nesterov.2018`. Toplam kuralının eşitlikle sağlanmasına ilişkin tam koşullar da dahil olmak üzere alt diferansiyel hesabının sistematik bir sunumu için :citet:`Rockafellar.1970` kaynağına bakılabilir.

<!--en:44bd0467-->
## Vektör ve Matris Dönüşümlerinin Türevleri

<!--en:f29c7da0-->
### Vektör Değerli Dönüşümler İçin Ortalama Değer Teoremi

<!--en:4a2725c0-->
Tek boyutta, :numref:`sec_mdl-single_variable_calculus` içindeki ortalama değer teoremi $f(b)-f(a)=f'(\xi)(b-a)$ eşitliğini sağlayan bir $\xi$ ara noktasının varlığını garanti eder. Aynı eşitliğin $\boldsymbol\gamma:\mathbb R\to\mathbb R^n$ biçimindeki vektör değerli eğriler için de geçerli olduğunu varsaymak cazip görünse de bu iddia tamamen çöker. Birim çember $\boldsymbol\gamma(t)=(\cos t,\sin t)$ örneğini ele alalım: $t=2\pi$ anındaki tam bir turun ardından eğri başlangıç noktasına döner ve $\boldsymbol\gamma(2\pi)-\boldsymbol\gamma(0)=\mathbf 0$ olur; buna karşın $\boldsymbol\gamma'(\xi)$ hız vektörü birim uzunluktadır ve hiçbir $\xi$ için $\mathbf 0$ olmaz. Yüksek boyutlarda ayakta kalan tek sonuç $\|\boldsymbol\gamma(b)-\boldsymbol\gamma(a)\|\le\sup_\xi\|\boldsymbol\gamma'(\xi)\|\,|b-a|$ biçimindeki *ortalama değer eşitsizliğidir* (:citet:`Rudin.1976`, Teorem 5.19). Neyse ki :numref:`sec_mdl-multivariable_calculus` içindeki Taylor sınırları teoremin vektör sürümüne hiç ihtiyaç duymaz; çünkü skaler değerli kayıp fonksiyonunu bir doğru parçasına kısıtlar ve burada olağan tek değişkenli teorem doğrudan uygulanır.

<!--en:9d2f8415-->
### Matris Değerli Dönüşümlerin Jacobi Matrisleri

<!--en:792c9e0f-->
:numref:`sec_mdl-matrix-calculus` içinde skaler kayıp fonksiyonlarının türevini aldığımızdan, her gradyan kendi matris değişkeniyle aynı şekle sahip olur. Ancak matris değerli bir fonksiyonun matris girdisine göre türevini aldığımız anda tam türev dört indisli bir diziye dönüşür. Cebiri doğrusal ve tanıdık biçimde tutmanın standart yolu, her iki matrisi de sütunları alt alta dizen $\operatorname{vec}$ operatörüyle düzleştirerek dört indisli tensörü olağan bir Jacobi matrisine çevirmektir. Bu düzleştirme altında $d\mathbf F=\mathbf A\,d\mathbf X\,\mathbf B$ matris diferansiyeli $d\operatorname{vec}\mathbf F=(\mathbf B^\top\otimes\mathbf A)\,d\operatorname{vec}\mathbf X$ biçimini alır ve zincir kuralı yalnızca Kronecker çarpımlarını çarpmaya indirgenir. :citet:`Giles.2008b`, matris çarpımları, tersleri, determinantları ve standart matris ayrışımları için ileri ve ters türev alma kurallarının kullanışlı bir kataloğunu sunar.

<!--en:0a27cc09-->
## Otomatik Türev Alma

<!--en:e876fc98-->
### En Uygun Jacobi Biriktirme

<!--en:e9f3b586-->
:numref:`sec_mdl-matrix-calculus` içinde gösterildiği üzere, bir Jacobi matrisleri zincirini çarpma sırasını değiştirmek bile hesaplama maliyetini kabaca katman genişliği çarpanı kadar değiştirebilir. $K$ çarpandan oluşan düz bir zincirde en ucuz parantezlemeyi bulmak, dinamik programlamanın $O(K^3)$ zamanda çözdüğü klasik matris zinciri çarpımı problemidir. Dallanmalar ve atlama bağlantıları içeren genel bir hesaplama çizgesi ise çok daha geniş bir eleme sıralamaları uzayı açar: her ara düğüm, gelen ve giden kenarlarındaki kısmi türevlerin istenen herhangi bir sırayla çarpılmasıyla elenebilir. En az çarpma işlemi gerektiren eleme sırasını bulmanın NP-tam olduğu kanıtlanmıştır :cite:`Naumann.2008`. Bu nedenle derin öğrenme çerçeveleri eleme sırasını küresel ölçekte optimize etmeye çalışmaz; bunun yerine ileri kipi, ters kipi ve bunların bileşimlerini sunarak kip seçimini kullanıcıya bırakır. :citet:`Griewank.Walther.2008` tepe, kenar ve yüz eleme yöntemlerini tüm genelliğiyle geliştirir ve türev derleyicilerinin kullandığı sezgiselleri inceler.

<!--en:a06624e4-->
### Özyinelemeli Kontrol Noktalama

<!--en:094675ad-->
:numref:`sec_mdl-matrix-calculus-autodiff` içindeki tek düzeyli kontrol noktalama şeması, tepe aktivasyon belleğini saklanan $T/s+s$ duruma düşürür ve fazladan tek bir ileri geçiş bedeli karşılığında en uygun $s$ blok boyutunda $2\sqrt T$ değerine ulaşır :cite:`Chen.Xu.Zhang.ea.2016`. Çok uzun dizilerde veya açık hale getirilmiş yinelemeli çözücülerde $O(\sqrt T)$ bellek bile fazla gelebilir. Aynı fikri yeniden hesaplanan her parçanın içinde özyinelemeli biçimde uygulamak, $O(T\log T)$ yeniden hesaplama karşılığında belleği $O(\log T)$ düzeyine kadar indirir :cite:`Griewank.1992`. Her adım aynı maliyete sahip olduğunda Griewank'ın binom kontrol noktalama çizelgesinin her sabit bellek bütçesi için kanıtlanabilir biçimde en uygun olduğu bilinir :cite:`Griewank.Walther.2008`. Uygulamada kontrol noktalama araçları işaretlenen her blok başına tek düzeyli kontrol noktalama gerçekleştirir.

<!--en:17f669c1-->
PyTorch `torch.utils.checkpoint` aracını sunar.

<!--en:27148441-->
TensorFlow `tf.recompute_grad` aracını sunar.

<!--en:9ff8db7f-->
JAX `jax.checkpoint` aracını sunar; bu blokları iç içe yerleştirerek özyinelemeli bir çizelgeyi elle kurabilirsiniz.

<!--en:ddd1af4b-->
### Taylor Kipi

<!--en:73310c4e-->
İleri kip otomatik türev almayı $k$ kez iç içe yerleştirerek $k$. yönlü türevi hesaplamak savurgandır; çünkü her iç içe yerleştirme durumu ikiye katlar ve değer başına $2^k$ bileşen taşır. *Taylor kipi*, ikili sayıları $\varepsilon^{k+1}=0$ koşuluna tabi kesilmiş $a_0+a_1\varepsilon+\cdots+a_k\varepsilon^k$ kuvvet serileriyle değiştirerek bu üstel şişmeyi önler. Her temel işlem $k+1$ katsayının tamamını tek bir geçişte ilerletir: çarpma işlemi iki katsayı dizisini $O(k^2)$ işlemle evriştirir; $\exp$, $\log$ ve $\sin$ gibi aşkın fonksiyonlar da yine $O(k^2)$ maliyetli yineleme bağıntılarından elde edilir :cite:`Griewank.Walther.2008`. :numref:`sec_mdl-matrix-calculus-autodiff` içinde ikinci türevlerin tek bir ileri geçişte hesaplanmasına yönelik alıştırma bu yöntemin $k=2$ özel durumudur.

<!--en:1ffe76e6-->
`jax.experimental.jet`, keyfi $k$ mertebesi için Taylor kipini gerçekleştirir.

<!--en:d48bdc26-->
### İleri Gradyanlar

<!--en:40b1e987-->
Ters kip türev alma ara değerlerden oluşan bir şeridin saklanmasını gerektirirken, ileri kip şeritten kaçınır ancak girdi parametresi başına ayrı bir geçiş ister. :citet:`Baydin.Pearlmutter.Syme.ea.2022`, rastgele bir $\mathbf v\sim\mathcal N(\mathbf 0,\mathbf I)$ Gauss teğeti boyunca tek bir ileri geçiş çalıştırıp $(\nabla\ell^\top\mathbf v)\,\mathbf v$ ifadesini stokastik gradyan tahmini olarak alarak her iki maliyetten de kaçınır. $\mathbb{E}[\mathbf v\mathbf v^\top]=\mathbf I$ olduğundan bu tahmin yansızdır ve $n$ parametre için ortalama karesel hatası $(n+1)\|\nabla\ell\|^2$ olur. Bellek şeridi tamamen ortadan kalkar ama ödünleşim keskindir: tipik tahmin hatası gerçek gradyan normunun kabaca $\sqrt n$ katıdır; bu oran küçük modellerde yönetilebilir olsa da modern sinir ağı ölçeklerinde engelleyici düzeydedir.

<!--en:3484711e-->
## İntegral Hesabı

<!--en:76ccb530-->
### Lebesgue İntegrali

<!--en:3afd9d00-->
Riemann integrali tanım kümesini aralıklara böler; ne var ki bu strateji aşırı süreksiz fonksiyonlarda çöker: :numref:`sec_mdl-integral_calculus` içinde gösterildiği gibi rasyonel sayıların gösterge fonksiyonunun etiketli toplamları hiçbir değere oturmaz, hatta Riemann anlamında integrallenebilir fonksiyonların noktasal limiti bile Riemann anlamında integrallenebilir kalmayabilir. Lebesgue'in temel sezgisi tanım kümesi yerine değer kümesini dilimlemektir: $f$ fonksiyonunun her yükseklik düzeyini aştığı kümenin büyüklüğünü ölçer ve bu ölçüleri toplar. Rasyonel sayılar veya kutupsal koordinatlardaki $\theta=0$ ışını gibi ölçüsü sıfır olan kümeler hiçbir katkı yapmaz; böylece rasyonel sayıların gösterge fonksiyonunun integrali temiz biçimde $0$ çıkar. Gerek :numref:`sec_mdl-integral_calculus` gerekse :numref:`sec_mdl-expectation-gradients` bu kuramın üç temel teoremini ispatsız kullanır: Fubini–Tonelli teoremi, $n$ boyutlu değişken değiştirme ve sonsuz tanım kümesi üzerinde integral işareti altında türev alma. Her üçü de limit ile integralin ne zaman yer değiştirebileceğini belirleyen monoton yakınsama ve baskın yakınsama teoremlerine dayanır: $f_k\to f$ noktasal yakınsıyorsa ve integrallenebilir tek bir $g$ fonksiyonu için $|f_k|\le g$ sağlanıyorsa $\int f_k\to\int f$ olur :cite:`Folland.1999`.

<!--en:aa9afb07-->
### Yarı Monte Carlo

<!--en:380436fc-->
:numref:`subsec_mdl-monte-carlo` içinde hatası $N^{-2/d}$ hızıyla azalan ikinci mertebeden bir ızgarayı, boyuttan bağımsız olarak hatası $N^{-1/2}$ hızıyla azalan Monte Carlo integraliyle karşılaştırdık. Ancak tamamen rastgele örneklemler kaçınılmaz olarak tesadüfi kümelenmeler ve boşluklar bırakır. Sobol dizileri, Halton dizileri ve kafes kuralları gibi *düşük uyuşmazlıklı* nokta kümeleri birim küpü çok daha dengeli dolduracak biçimde kurulur ve Hardy ile Krause anlamında sınırlı değişimli integrantlar için $O(N^{-1}(\log N)^d)$ hata hızına ulaşır. Salt en kötü durum garantisi olarak bakıldığında bu sınır düşündürücüdür: sabitler göz ardı edildiğinde $N^{-1/2}$ değerinin altına $d=2$ için ancak birkaç bin noktadan sonra, $d=5$ içinse $10^{15}$ noktadan sonra iner. Uygulamada ise yarı Monte Carlo yüksek boyutlarda bile olağan Monte Carlo'yu sıkça geride bırakır; bunun nedeni gerçek integrantların çoğunlukla aynı anda az sayıda etkin koordinata bağlı olmasıdır. Belirlenimci bir nokta kümesi yerleşik bir hata çubuğu sunmadığından, *rastgeleleştirilmiş yarı Monte Carlo* bağımsız tekrarların yansız bir varyans tahmini vermesi için noktaları rastgele kaydırır veya karıştırır. :citet:`Owen.2013`, Bölüm 15–17 boyunca hem belirlenimci hem de rastgeleleştirilmiş yöntemleri ayrıntılı biçimde ele alır.

<!--en:26a4906a-->
### Skor ve Yol Boyunca Tahmin Edicilerin Ötesinde Gradyan Tahmin Edicileri

<!--en:aca1b809-->
:numref:`sec_mdl-expectation-gradients` içinde skor fonksiyonu ve yol boyunca tahmin edicileri türettik ve sabit bir taban çizgisi kullanarak skor fonksiyonu tahmin edicisinin varyansını düşürdük. Daha gelişmiş kontrol değişkenleri doğrudan modelin kendi yapısından yararlanır: REBAR :cite:`Tucker.Mnih.Maddison.ea.2017`, sürekli bir gevşetmenin yol boyunca gradyanını skor fonksiyonu tahmin edicisinden çıkarıp analitik beklentisini geri ekleyerek kesikli rastgele değişkenler için tahmin ediciyi yansız tutarken varyansı azaltır. Gumbel-softmax :cite:`Jang.Gu.Poole.2017,Maddison.Mnih.Teh.2017` ve doğrudan geçişli tahmin ediciler :cite:`Bengio.Leonard.Courville.2013` gibi sürekli gevşetmelerin kendileri ise özgün kesikli amaca göre yanlılık katma pahasına düşük varyans sunar. Üçüncü bir yaklaşım olan *ölçü değerli türevler*, bir olasılık yoğunluğunun türevini iki yoğunluğun ölçeklenmiş farkı olarak yazar ve her ikisinden örnekleme yaparak gradyanı tahmin eder. :citet:`Mohamed.Rosca.Figurnov.ea.2020` bu üç aileyi tek bir çerçevede birleştirir ve her birinin hangi koşullar altında uygulanabileceğini açıkça ortaya koyar.

<!--en:5fd245f8-->
## Kitaplar, Dersler ve Öğretici Kaynaklar

<!--en:f3e47eb0-->
**Kitaplar**

<!--en:68dc8bfa-->
- Deisenroth, Faisal ve Ong tarafından yazılan [Mathematics for Machine Learning](https://mml-book.github.io/): Bölüm 5 ("Vector Calculus"), makine öğrenmesi için gradyanları, Jacobi matrislerini ve zincir kuralını ele alır (:numref:`sec_mdl-single_variable_calculus` ve :numref:`sec_mdl-multivariable_calculus`).

<!--en:22f58cb0-->
- Gilbert Strang tarafından hazırlanan [Calculus](https://ocw.mit.edu/courses/res-18-001-calculus-fall-2023/) (MIT OpenCourseWare): integraller, temel teorem ve katlı integraller üzerine bölümleri :numref:`sec_mdl-integral_calculus` ile paralel okunabilecek ücretsiz bir ders kitabı.

<!--en:04840500-->
- Petersen ve Pedersen tarafından hazırlanan [The Matrix Cookbook](https://archive.org/details/imm3274): diferansiyel yöntemiyle türetilen sonuçları doğrulamak için yararlı bir matris türevi özdeşlikleri başvuru tablosu (:numref:`sec_mdl-matrix-calculus`).

<!--en:b4291163-->
- Griewank ve Walther tarafından yazılan [Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation](https://epubs.siam.org/doi/book/10.1137/1.9780898717761) ile Naumann tarafından yazılan [The Art of Differentiating Computer Programs](https://epubs.siam.org/doi/book/10.1137/1.9781611972078): ileri ve ters kip, VJP ve JVP çarpımları, kontrol noktalama ve türev derleyicileri üzerine standart monografiler (:numref:`sec_mdl-matrix-calculus-autodiff`).

<!--en:6eeb657c-->
**Dersler ve Öğretici Kaynaklar**

<!--en:0fa7dd2a-->
- 3Blue1Brown tarafından hazırlanan [Essence of Calculus](https://www.3blue1brown.com/topics/calculus) ile MIT OpenCourseWare üzerindeki [Single Variable Calculus (18.01SC)](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/) ve [Multivariable Calculus (18.02SC)](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/).

<!--en:fc48b701-->
- Edelman ve Johnson tarafından verilen [Matrix Calculus for Machine Learning and Beyond (18.S096)](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/) (MIT OCW), Parr ve Howard tarafından yazılan [The Matrix Calculus You Need For Deep Learning](https://explained.ai/matrix-calculus/) ile Laue, Mitterreiter ve Giesen tarafından geliştirilen [matrixcalculus.org](https://www.matrixcalculus.org/).

<!--en:8c4697b5-->
- Christopher Olah'ın [Calculus on Computational Graphs: Backpropagation](https://colah.github.io/posts/2015-08-Backprop/) yazısı, Baydin vd. tarafından hazırlanan [Automatic Differentiation in Machine Learning: a Survey](https://www.jmlr.org/papers/volume18/17-468/17-468.pdf), JAX belgelerindeki [The Autodiff Cookbook](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html) ve [Autodidax](https://docs.jax.dev/en/latest/autodidax.html) (:numref:`sec_mdl-matrix-calculus-autodiff`) ile skor fonksiyonu (REINFORCE) tahmin edicisi, yol boyunca yeniden parametrelendirme ve kontrol değişkenleriyle varyans azaltımı için Mohamed vd. tarafından yazılan [Monte Carlo Gradient Estimation in Machine Learning](https://jmlr.org/papers/v21/19-346.html) (:numref:`sec_mdl-expectation-gradients`).

<!--en:9b6632a7-->
[Tartışmalar](https://d2l.discourse.group/t/36858)
