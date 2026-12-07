<!--en:15e3bac5-->
# Eğrilik Yöntemleri: Newton, Newton Benzeri Yöntemler ve Güven Bölgeleri

<!--en:01b52458-->
Gradyan inişi, minimize ettiği fonksiyonun eğriliğini hiçbir zaman ölçmez; yalnızca ona katlanır. En dik yön adım büyüklüğünü sınırlar, en düz yön ise kaplumbağa hızıyla ilerler ve iterasyon sayısı $\kappa$ koşul sayısıyla ya da momentum eklendiğinde $\sqrt\kappa$ ile büyür (:numref:`subsec_mdl-momentum-acceleration`). Süregelen $\tfrac12(x_1^2 + 1000\,x_2^2)$ örneğimizde bu durum $6{,}908$ gradyan inişi adımına, momentumla ise $315$ adıma karşılık gelmişti. Oysa bu problemi herkes bakarak çözebilir: gradyanın her koordinatını kendi eğriliğine ($1$ veya $1000$) böldüğünüzde tek bir adım doğrudan minimuma iner. Bir optimize edici eğriliğe yalnızca katlanmak yerine onu hesaba kattığında neler başarabilir?

<!--en:151ea6bb-->
Klasik yanıt, gradyan inişinden bir buçuk yüzyıl daha eski olan Newton yöntemidir. Her iterasyonda amaç fonksiyonuna kuadratik bir yaklaşıklama uydurur ve doğrudan bu kuadratik fonksiyonun minimize edicisine sıçrar. Bu bölümde bu adımın ne kadar hızlı yakınsadığını, maliyetinin ne olduğunu, nerede bozulduğunu ve ikinci türevler hesaplanamadığında eğrilik bilgisinin ne kadarının yalnızca gradyanlardan geri kazanılabileceğini inceliyoruz. Bir minimumun yakınında Newton yöntemi olağanüstü hızlıdır; ne var ki bir sinir ağı için Hesse matrisini oluşturmak çok pahalıdır ve dışbükey olmayan fonksiyonlarda yöntem, minimumlara olduğu kadar kolaylıkla eyer noktalarına da çekilir. Bunun ardından iki çareye yöneliyoruz: ardışık gradyan farklarından eğriliği yeniden kuran Newton benzeri yöntemler ve her adımı kuadratik modelin fonksiyonla gerçekten uyuştuğu bir komşulukla sınırlayan güven bölgesi yöntemleri.

<!--en:f655f1b2-->
Derin ağların eğitiminde bu klasik yöntemler birinci mertebe optimize edicilere kıyasla çok daha az kullanılır ve bunun nedenini açıkça belirtmek gerekir. Tam bir Hesse matrisi oluşturulamayacak kadar büyüktür ve mini yığın gürültüsü, gradyan farklarından kurulan eğrilik tahminlerini bozar. Yine de temel fikirler derin öğrenmenin her yerinde yeniden karşımıza çıkar: Adam algoritmasının koordinat bazlı ölçeklemesi Newton yöntemindeki ters Hesse matrisinin köşegen bir vekili gibi davranır (:numref:`sec_mdl-adaptive-stochastic-methods`) ve eğrilik matrislerine eklenen sönümleme terimi bir güven bölgesiyle aynı dengeleyici rolü üstlenir. Akılda tutulması gereken temel sonuç, Newton yönteminin :eqref:`eq_mdl-opt-newton-error` ile verilen kuadratik yakınsamasıdır; Newton benzeri yöntemlere ayrılan alt bölüm ilk okumada atlanabilir. :numref:`sec_mdl-gradient-based-optimization` içinden iki bileşeni devralıyoruz: geri izlemeli çizgi araması için Armijo koşulu ve eyer noktası gradyan inişini durduran $\tfrac12 x^2 + \cos y$ test fonksiyonu.

<!--en:5e0e312d-->
## Newton Yöntemi

<!--en:d80462f5-->
Gradyan inişi, mevcut noktada $f$ için doğrusal bir yaklaşıklama kurar. Doğrusal bir fonksiyonun minimumu olmadığından algoritma kendi adım uzunluğunu seçemez ve dışarıdan verilen bir öğrenme oranına bağımlı kalır. Buna karşılık kuadratik bir yaklaşıklama, yukarı doğru büküldüğü her durumda tek bir minimumu vardır; bu da uzunluğunu yerel geometrinin otomatik olarak belirlediği bir adım sağlar.

<!--en:7cce7f9c-->
### Newton Adımı

<!--en:90912a05-->
Newton yöntemi, adımın hem yönünü hem de uzunluğunu yerel eğriliğin belirlemesine olanak tanır (:numref:`subsec_gd-newton`). $\mathbf{g}_k = \nabla f(\mathbf{x}_k)$ yazarak, $\mathbf{x}_k$ yakınında $f$ fonksiyonunu $\mathbf{p}$ yerdeğiştirmesi cinsinden ikinci mertebe Taylor açılımıyla yaklaşıklarız:

<!--en:d7c7cc92-->
$\nabla^2 f(\mathbf{x}_k)$ Hesse matrisi pozitif tanımlı olduğunda $m_k$ modeli, $\nabla m_k(\mathbf{p}) = \mathbf{g}_k + \nabla^2 f(\mathbf{x}_k)\,\mathbf{p} = \mathbf{0}$ eşitlenerek bulunan tek bir minimize ediciye sahip katı dışbükey bir çanaktır. $\mathbf{p}$ için çözüp bu noktaya ilerlemek **Newton yöntemini** verir:

<!--en:fe5c3358-->
![$x_k = 1$ noktasından başlayarak $f(x) = \tfrac14 x^4 + \tfrac12 x^2$ üzerinde bir Newton adımı. $m_k$ modeli (kesikli çizgi) $x_k$ noktasında $f$ ile aynı değeri, eğimi ve eğriliği paylaşır ve $p$ adımı modelin minimize edicisi olan $x_{k+1} = \tfrac12$ noktasına gider. $f$ fonksiyonunun minimize edicisi $x^\star = 0$ noktasıdır.](../img/mdl-opt-newton-model.svg)

<!--en:6ac405c8-->
:numref:`fig_mdl-opt-newton-model` tek boyutta böyle bir adımı gösterir. :eqref:`eq_mdl-opt-newton-step` ifadesinde hiçbir adım büyüklüğünün yer almadığına dikkat edin: ters Hesse matrisi her yönü kendi eğriliğine göre yeniden ölçekler. Daha genel olarak Newton yönü, pozitif tanımlı bir $\mathbf{P}$ matrisi (burada $\mathbf{P} = \nabla^2 f$) ile tanımlanan $\mathbf{d} = -\mathbf{P}^{-1}\nabla f$ önkoşullu adımlar ailesine aittir. $\nabla f^\top \mathbf{d} = -\nabla f^\top \mathbf{P}^{-1}\nabla f < 0$ olduğundan bu tür her yön bir iniş yönüdür. Aslında Newton yönü, adım uzunlukları Öklid normu yerine Hesse matrisinin ürettiği normla ölçüldüğünde elde edilen en dik iniş yönünden başka bir şey değildir (:exref:`ex_mdl-gradient-based-optimization-show-that-is-de` numaralı alıştırma).

<!--en:d5358fc2-->
Pozitif tanımlı bir $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ kuadratik fonksiyonu üzerinde Taylor modeli tamdır; dolayısıyla $\kappa$ koşul sayısından bağımsız olarak tek bir Newton adımı doğrudan minimize ediciye iner: $\mathbf{x}_1 = \mathbf{x}_0 - \mathbf{A}^{-1}\mathbf{A}\mathbf{x}_0 = \mathbf{0}$. Bunun nedeni matris sadeleşmesinden daha derindir. Newton yöntemi **afin değişmezdir**; yani izlediği yörünge koordinat seçimine bağlı değildir. Herhangi bir tersinir doğrusal $\mathbf{x} = \mathbf{T}\mathbf{y}$ değişken değiştirmesi altında Newton yöntemini $f(\mathbf{T}\mathbf{y})$ üzerinde çalıştırmak, $f$ için üretilen Newton iterasyonlarının tam görüntülerini verir. Buna karşılık gradyan inişi, dik olmayan her $\mathbf{T}$ dönüşümü altında yolunu değiştirir; dik bir matrisin skaler katı ise yalnızca etkin adım büyüklüğünü yeniden ölçekler (:exref:`ex_mdl-gradient-based-optimization-newton-show-that-any` numaralı alıştırma). Uygun bir doğrusal dönüşüm herhangi bir pozitif tanımlı kuadratiği kusursuz bir küreye dönüştürdüğünden, koşul sayısı Newton yöntemini etkileyemez. Uzun ve dar bir vadi, Newton yöntemi için gerilmiş bir kâğıt üzerine çizilmiş yuvarlak bir çanaktan ibarettir.

<!--en:ba1c9b52-->
### Kuadratik Yakınsama

<!--en:33bcb181-->
Kuadratik olmayan genel bir amaç fonksiyonunda Taylor modeli yalnızca yerel bir yaklaşıklamadır; bu yüzden tek bir adım artık yeterli olmaz. Geriye kalan şey ise olağanüstü bir hızdır. İterasyon bir minimize edicinin komşuluğuna girdiğinde Newton yöntemi geometrik hızdan çok daha hızlı yakınsar ve bunun ispatı kalkülüsün temel teoreminden fazlasını pek gerektirmez. $k$. iterasyondaki hatayı $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}^\star$ ile gösterelim.

<!--en:6e300e8f-->
**Önerme (kuadratik yakınsama).** *$\nabla f(\mathbf{x}^\star) = \mathbf{0}$ olsun ve $\mathbf{x}^\star$ etrafındaki bir yuvar üzerinde Hesse matrisinin $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ ile $\|\nabla^2 f(\mathbf{x}) - \nabla^2 f(\mathbf{y})\| \le L_2\|\mathbf{x} - \mathbf{y}\|$ koşullarını sağladığını varsayalım. $\mathbf{x}_k$ bu yuvarın içindeyse şu eşitsizlik geçerlidir:*

<!--en:191178d2-->
**İspat.** Kısaca $\nabla^2 f_k = \nabla^2 f(\mathbf{x}_k)$ yazalım. $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ olduğundan Newton güncellemesinden $\mathbf{x}^\star$ vektörünü çıkarmak $\mathbf{e}_{k+1} = \mathbf{e}_k - (\nabla^2 f_k)^{-1}\mathbf{g}_k = (\nabla^2 f_k)^{-1}\big[\nabla^2 f_k\,\mathbf{e}_k - (\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star))\big]$ eşitliğini verir. $\mathbf{x}^\star$ ile $\mathbf{x}_k$ arasındaki doğru parçası boyunca kalkülüsün temel teoremini uygulamak, gradyan farkını $\int_0^1 \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\,\mathbf{e}_k\,dt$ biçiminde yazar; böylece köşeli parantez içindeki terim $\int_0^1 \big[\nabla^2 f_k - \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\big]\mathbf{e}_k\,dt$ olur. $\mathbf{x}_k$ ile $\mathbf{x}^\star + t\mathbf{e}_k$ arasındaki fark $(1 - t)\mathbf{e}_k$ olduğundan Hesse matrisi üzerindeki Lipschitz sınırı bu integralin normunu en fazla $\int_0^1 L_2(1 - t)\|\mathbf{e}_k\|^2\,dt = \tfrac{L_2}{2}\|\mathbf{e}_k\|^2$ ile sınırlar. Bunu $\|(\nabla^2 f_k)^{-1}\| \le 1/\mu$ sınırı ile birleştirmek ispatı tamamlar. $\blacksquare$

<!--en:058a3289-->
:eqref:`eq_mdl-opt-newton-error` bağıntısının ne anlama geldiğini görmek için her iki tarafı $L_2/(2\mu)$ ile çarpalım: $\tfrac{L_2}{2\mu}\|\mathbf{e}_{k+1}\| \le \big(\tfrac{L_2}{2\mu}\|\mathbf{e}_k\|\big)^2$. Ölçeklenmiş hata her adımda karesine düşer. $1$ değerinin altında başlarsa monoton biçimde küçülür ve sonraki her iterasyon yuvarın içinde kalır. $0.1$ değerinin altına indiğinde ise $10^{-2}$, $10^{-4}$, $10^{-8}$ biçiminde hızla küçülerek her iterasyonda doğru basamak sayısını yaklaşık iki katına çıkarır. Bunu, süregelen örneğimizde tek bir basamak kazanmak için yaklaşık $1{,}150$ adıma ihtiyaç duyan gradyan inişiyle karşılaştırın. Buradaki kısıt doğrudan hipotezlerde yazılıdır: bu kuadratik yakınsama hızı kesinlikle yereldir ve iterasyon zaten $\mathbf{x}^\star$ noktasına yaklaşana dek hiçbir garanti vermez.

<!--en:00daebf2-->
$\mathbf{x}^\star$ noktasından uzakta, Hesse matrisi pozitif tanımlı olsa bile saf Newton adımı hedefi aşabilir. Standart güvence **sönümlemedir**: $\mathbf{p}_k = -(\nabla^2 f(\mathbf{x}_k))^{-1}\mathbf{g}_k$ Newton yönü boyunca $\mathbf{x}_k + \alpha_k\mathbf{p}_k$ güncellemesini uygularken, $f(\mathbf{x}_k + \alpha\mathbf{p}_k) \le f(\mathbf{x}_k) + c\,\alpha\,\mathbf{g}_k^\top\mathbf{p}_k$ Armijo koşulu (:numref:`sec_mdl-gradient-based-optimization` içindeki Armijo kuralının genel yön biçimi) sağlanana kadar geri izleme ile $\alpha_k \le 1$ seçilir. Hesse matrisi pozitif tanımlı olan bir minimize edicinin yakınında, $c < \tfrac12$ olduğu sürece $\alpha = 1$ tam adımı bu testi otomatik olarak geçer; dolayısıyla kuadratik yakınsama devreye girdiğinde sönümleme hiçbir ek yük getirmez.

<!--en:7040e56b-->
Bu öngörüleri kod üzerinde sınamak için $d = 5$ boyutta $n = 200$ yapay örnek üzerinde $\ell_2$-düzenlileştirmeli lojistik regresyon kullanıyoruz:

<!--en:bfbfcef0-->
Burada $y_i = \pm 1$ ikili etiketleri lojistik bir modelden örneklenir ($\lambda$ sembolünü özdeğerlere ayırmak için ağırlık sönümü katsayısını $\nu$ ile gösteriyoruz). Aşağıdaki kurulum hücresi ayrıca $\eta = 0.5$ büyüklüğünde $4{,}000$ gradyan adımı kullanarak bir $\mathbf{w}^\star$ referans optimumu hesaplar; burada $L = \lambda_{\max}(\mathbf{X}^\top\mathbf{X})/(4n) + \nu$ yaklaşık $0.4$ olduğundan bu adım büyüklüğü güvenli biçimde $2/L$ sınırının altındadır (:exref:`ex_mdl-gradient-based-optimization-smoothness-constants` numaralı alıştırma).

<!--en:8280cebb-->
Artık her iki öngörüyü de doğrudan sınayabiliriz. Süregelen $\mathrm{diag}(1, 1000)$ kuadratik örneğimizde tek bir Newton adımı, optimal sabit adım büyüklüğündeki gradyan inişinin gerektirdiği $\log 10^6/\log(1001/999) \approx 6{,}908$ adımın yerini almalıdır (:numref:`subsec_mdl-momentum-acceleration`). Kuadratik olmayan lojistik kayıpta ise yerel evre başladıktan sonra gradyan normunun üssü her iterasyonda yaklaşık iki katına çıkmalıdır.

<!--en:37274c65-->
Her iki öngörü de doğrulanır. Kuadratik fonksiyonda tek bir Newton adımı hatayı sıfıra indirirken, optimal sabit adımlı gradyan inişi adım başına yalnızca $0.998$ oranında büzülür ve $6{,}908$ iterasyon gerektirir. Lojistik kayıpta ise gradyan normu onda birkaç mertebesinden başlayıp beşinci iterasyonda $10^{-8}$ altına düşer ve küçüldükten sonra üssü her adımda yaklaşık iki katına çıkar. Yalnızca altı iterasyon sonunda Newton iterasyonu referans optimumla yaklaşık $10^{-15}$ düzeyinde uyuşarak referansın kendi hassasiyetine ulaşır. Altı doğrusal sistem çözümü, $4{,}000$ gradyan adımının yaptığını başarır.

<!--en:1313a13d-->
### Adım Maliyeti

<!--en:28ecbc48-->
Ne yazık ki yalnızca iterasyon sayılarını karşılaştırmak Newton yöntemini olduğundan parlak gösterir. Hesse matrisi $d^2$ eleman içerir ve :eqref:`eq_mdl-opt-newton-step` içindeki doğrusal sistemi çözmek genellikle adım başına $O(d^3)$ işlem gerektirir. $d = 5$ için bu maliyet ihmal edilebilir düzeydedir; ancak mütevazı sayılacak $10^8$ parametreli bir sinir ağında bile Hesse matrisinin $10^{16}$ elemanı vardır ve bu durum tam Newton yöntemini daha ilk adım atılmadan devre dışı bırakır (:numref:`subsec_gd-newton`). Pratik alternatifler ya aşağıdaki Newton benzeri yöntemlerde olduğu gibi Hesse matrisini gradyanlardan yaklaşıklar ya da ucuz köşegen ve yapılandırılmış önkoşullayıcılar kullanır (:numref:`sec_mdl-adaptive-stochastic-methods`).

<!--en:fc55be48-->
### Eyer Noktaları

<!--en:af739f3f-->
Hesaplama maliyeti Newton yönteminin tek sakıncası olmadığı gibi en öğretici olanı da değildir. Newton adımı $\nabla m_k = \mathbf{0}$ denklemini çözdüğü için, kuadratik modelin durağan noktası ister minimum, ister maksimum, isterse eyer noktası olsun doğrudan oraya sıçrar. :numref:`sec_mdl-gradient-based-optimization` içindeki, orijinde bir eyer noktası ve $(0, \pi)$ noktasında $-1$ değerli bir minimumu bulunan $f(x, y) = \tfrac12 x^2 + \cos y$ fonksiyonuna dönelim ve $(0.5, 0.3)$ noktasından başlayalım. Burada gradyan $(0.5, -\sin 0.3) = (0.5, -0.296)$ olup $\mathrm{diag}(1, -\cos 0.3) = \mathrm{diag}(1, -0.955)$ Hesse matrisi belirsiz işaretlidir: yüzey $x$ boyunca yukarı, $y$ boyunca aşağı doğru bükülür. Bu noktadan bir Newton adımı, $\eta = 1$ büyüklüğündeki yalın bir gradyan adımına kıyasla $y$ koordinatını hangi yöne taşır?

<!--en:22e08fab-->
Newton yönteminin ilk adımı $x$'i $0$ değerine ve $y$'yi $0.3 - \tan 0.3 = -0.0093$ değerine gönderir; ikinci adım ise $y$'yi $2.7 \times 10^{-7}$ noktasına taşır. Burada Newton yönteminin hızlı yerel yakınsamasının ($y - \tan y \approx -y^3/3$ nedeniyle burada hatta kübik hızda) iterasyonu doğrudan $f = 1$ değerli $(0, 0)$ eyer noktasına sürüklediğini görüyoruz. Gradyan inişi ise $y$'yi ters yönde $0.60$, $1.16$, $2.07$, $2.95$, $3.140$ ve $3.1416$ üzerinden geçirerek $f = -1$ değerli $(0, \pi)$ minimumuna ulaştırır. Daha zengin olan model daha kötü bir noktaya götürür. $y$ yönündeki eğrilik negatif olduğundan kuadratik modelin durağan noktası bir eyer noktasıdır ve Newton yöntemi bir eyer noktası ile bir minimum arasındaki farka karşı kördür. Bir güven bölgesi (:numref:`subsec_mdl-trust-region`) bu kusuru giderir.

<!--en:600a83e4-->
## Newton Benzeri Yöntemler

<!--en:ac09dcdb-->
Newton yöntemi açık ikinci türevler gerektirir. Bunun yerine eğriliği halihazırda hesapladığımız gradyanlardan çıkarabilir miyiz? Bir adım boyunca gradyan hızla değişiyorsa amaç fonksiyonunun o yöndeki eğriliği büyük olmalıdır. Bu değişimleri kaydeden bir optimize edici, tek bir ikinci türev bile hesaplamadan adım adım Hesse matrisinin bir modelini kurabilir.

<!--en:32d76912-->
### Sekant Yöntemi

<!--en:e901e2b9-->
Tek boyutta fikir doğrudan ortaya çıkar: son iki gradyanı birleştiren kirişin eğimi $f''$ değerini tahmin eder:

<!--en:cd360d48-->
Bu yöntem **sekant yöntemidir** ve yalnızca $f''(x_k)$ değerinin gradyanların sonlu farkıyla değiştirildiği Newton adımıdır. Minimize edicisi $\log 2 \approx 0.6931$ olan $f(x) = e^x - 2x$ fonksiyonunu $x_0 = 0$ ve $x_1 = 1$ başlangıç noktalarıyla ele alalım. İlk sekant eğimi $h_1 = (e - 2) - (1 - 2) = e - 1 \approx 1.718$ olur ve $x_2 = 1 - (e - 2)/1.718 \approx 0.582$ sonucunu verir. Buradan itibaren hatalar $1.1 \times 10^{-1}$, $1.6 \times 10^{-2}$, $9.3 \times 10^{-4}$, $7.7 \times 10^{-6}$ ve $3.6 \times 10^{-9}$ biçiminde küçülür. Her hata bir önceki ikisinin çarpımının yaklaşık yarısıdır (yarım çarpanı minimize edicideki $f'''/(2f'')$ değerinden gelir); dolayısıyla doğru basamak sayısı adım başına $1.6$ değerine yaklaşan bir çarpanla büyür. Bu hız Newton yönteminin $2$ çarpanından biraz yavaştır, ancak her iterasyon yalnızca tek bir gradyan hesabı gerektirir ve hiç ikinci türev kullanmaz. Tek boyutlu bir $\tfrac{\lambda}{2}x^2$ kuadratiği üzerinde sekant eğimi tam olarak $\lambda$ değerine eşittir ve $x_1$ noktasından atılan adım doğrudan minimize ediciye iner.

<!--en:41130dd9-->
$d$ boyutta benzer sekant koşulu tek bir vektör denklemidir ve bu denklem $d \times d$ boyutlu bir matrisi belirlemekten çok uzaktır: tek bir adım eğriliği yalnızca tek bir yön boyunca açığa çıkarır. Kalan yönleri doldurmak için ilkeli bir kurala ihtiyacımız vardır.

<!--en:84a54ba0-->
### BFGS

<!--en:84c00ad4-->
Bir **Newton benzeri** yöntem, ters Hesse matrisi için bir $\mathbf{M}_k$ yaklaşıklamasını tutar ve her adımdan sonra gradyanda gözlemlenen değişimi kullanarak bunu günceller. $\mathbf{x}_k$ noktasından $\mathbf{x}_{k+1}$ noktasına ilerledikten sonra şu sekant çiftini kaydederiz:

<!--en:f143abb1-->
Bir $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ kuadratiği üzerinde gradyan farkı $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$ bağıntısını sağlar; dolayısıyla gerçek ters Hesse matrisi $\mathbf{y}_k$ vektörünü geri $\mathbf{s}_k$ vektörüne eşler. Güncellenmiş $\mathbf{M}_{k+1}$ yaklaşıklamasının da aynı **sekant denklemini** sağlamasını isteriz:

<!--en:5d315373-->
:eqref:`eq_mdl-opt-secant` bağıntısını sağlayan tüm simetrik matrisler arasından **BFGS** (adını Broyden, Fletcher, Goldfarb ve Shanno'dan alır), uygun biçimde ağırlıklandırılmış bir Frobenius normunda bir önceki $\mathbf{M}_k$ tahminine en yakın olan matrisi seçer:

<!--en:93da3cbe-->
:eqref:`eq_mdl-opt-bfgs` ifadesini türetmeden bile nasıl çalıştığını doğrudan okuyabiliriz (açıklık için çift üzerindeki $k$ indisini düşürelim). Sağdaki $\mathbf{I} - \gamma\mathbf{y}\mathbf{s}^\top$ çarpanı, $\gamma\,\mathbf{s}^\top\mathbf{y} = 1$ olduğundan $\mathbf{y}$ vektörünü sıfıra gönderirken $\mathbf{s}$ vektörüne dik olan her vektörü olduğu gibi bırakır. Böylece ilk terim $\mathbf{M}_k$ matrisinin daha önce $\mathbf{y}$ yönünde öngördüğü bilgiyi siler, ikinci terim ise yeni gözlemi yazar: $\mathbf{M}_{k+1}\mathbf{y} = \gamma\,\mathbf{s}\,(\mathbf{s}^\top\mathbf{y}) = \mathbf{s}$ elde edilir ve sekant denklemi sağlanır.

<!--en:b0eff1b1-->
En az bunun kadar önemli olarak güncelleme pozitif tanımlılığı korur ve böylece bir sonraki arama yönü olan $-\mathbf{M}_{k+1}\nabla f(\mathbf{x}_{k+1})$ vektörünün bir iniş yönü olarak kalmasını güvence altına alır. Sıfırdan farklı herhangi bir $\mathbf{z}$ vektörü için $\mathbf{w} = (\mathbf{I} - \gamma\mathbf{y}\mathbf{s}^\top)\mathbf{z}$ koyalım; bu durumda $\mathbf{z}^\top\mathbf{M}_{k+1}\mathbf{z} = \mathbf{w}^\top\mathbf{M}_k\mathbf{w} + \gamma(\mathbf{s}^\top\mathbf{z})^2$ olur. $\mathbf{M}_k \succ 0$ ve $\gamma > 0$ olduğunda her iki terim de negatif değildir ve aynı anda sıfır olamazlar: $\mathbf{w} = \mathbf{0}$ olması $\mathbf{z} = \gamma(\mathbf{s}^\top\mathbf{z})\,\mathbf{y}$ eşitliğini zorunlu kılar ve bu da $\mathbf{s}^\top\mathbf{z} \neq 0$ olmasını gerektirir. $\gamma > 0$ şartı, adım boyunca yönlü eğimin arttığı anlamına gelen $\mathbf{y}_k^\top\mathbf{s}_k > 0$ **eğrilik koşuludur**. Bu koşul katı dışbükey her amaç fonksiyonunda otomatik olarak sağlanır; genel amaç fonksiyonlarında ise çizgi araması bunu Wolfe koşulu olarak bilinen ikinci bir denetimle zorunlu tutar :cite:`Nocedal.Wright.2006`.

<!--en:96d48c84-->
Sekant çiftleri gerçek eğriliği ne kadar hızlı yeniden kurar? $\mathbf{M}_0 = \mathbf{I}$ ile başlayıp $\alpha = -\mathbf{g}^\top\mathbf{p}/(\mathbf{p}^\top\mathbf{A}\mathbf{p})$ tam çizgi aramasını kullanarak iki boyutlu $\mathrm{diag}(1, 10)$ kuadratiği üzerinde $(1, 1)$ noktasından BFGS çalıştıralım ve her adımdan sonra hem $\mathbf{x}$ vektörünü hem de $\mathbf{M}$ matrisini inceleyelim.

<!--en:cd58327d-->
Tek bir adımın ardından $\mathbf{M}_1 \approx \mathrm{diag}(1.009, 0.100)$ matrisi, az önce yokladığı dik yön boyunca şimdiden $\mathbf{A}^{-1}$ matrisine yaklaşır. İkinci adımdan sonra kayan nokta yuvarlaması sınırları içinde $\mathbf{M}_2 = \mathbf{A}^{-1}$ ve $\mathbf{x}_2 = \mathbf{0}$ elde edilir. Bu iki boyutlu davranış temiz biçimde genelleşir: tam çizgi aramalı herhangi bir $d$ boyutlu pozitif tanımlı kuadratik üzerinde her sekant denklemi sonraki güncellemelerden sonra da geçerliliğini korur ve adımlar karşılıklı olarak $\mathbf{A}$-eşleniktir ($i \neq j$ için $\mathbf{s}_i^\top\mathbf{A}\mathbf{s}_j = 0$). $d$ adım sonunda $\mathbf{M}_d\mathbf{A} = \mathbf{I}$ olur ve BFGS tam minimize ediciye ulaşır (:exref:`ex_mdl-gradient-based-optimization-bfgs-quadratic` numaralı alıştırma).

<!--en:ffc8f0b3-->
Bununla birlikte sonlu adımda sonlanma özelliği, tam çizgi aramalı kuadratik fonksiyonlara özgüdür ve genel bir garanti olarak görülmemelidir. Kuadratik olmayan amaç fonksiyonlarında çizgi aramaları yaklaşık yapılır, gerçek Hesse matrisi adımdan adıma değişir ve stokastik gradyanlar $\mathbf{y}_k$ farkını bozar: iki mini yığın gradyanı arasındaki fark çoğu zaman eğrilikten ziyade örnekleme gürültüsünün etkisi altındadır. Üstelik tam BFGS yoğun bir $d \times d$ matris saklar. **L-BFGS**, yalnızca en güncel $m$ sekant çiftini tutarak ve ortaya çıkan ters Hesse yaklaşıklamasını (ölçeklenmiş bir birim matris artı kertesi en fazla $2m$ olan bir düzeltme) $O(md)$ zaman ve bellekte uygulayarak bu bellek maliyetinden kaçınır :cite:`Liu.Nocedal.1989`. Yöntem deterministik orta ölçekli problemlerde çok iyi çalışır; ancak taze mini yığın gürültüsü gradyan farklarını güvenilmez kıldığında kullanışsız kalır.

<!--en:7422edf9-->
## Güven Bölgeleri

<!--en:68dacd73-->
Newton yöntemi $(0.5, 0.3)$ noktasında yolunu şaşırdı, çünkü yerel kuadratik modeline tüm uzay boyunca güvendi. Oysa bu model tek bir noktadaki türevlerden kurulmuştu ve $f$ fonksiyonunu yalnızca yakın çevrede doğru yansıtıyordu. Bir güven bölgesi yöntemi bu sınırlamayı doğrudan ciddiye alır: negatif eğrilik yönleri de dahil olmak üzere tüm eğrilik bilgisini korur ve bunun yerine adımı modelin güvenilir olduğu bir bölgeyle sınırlar.

<!--en:241c8585-->
### Alt Problem

<!--en:1764bdfd-->
$(0.5, 0.3)$ noktasında $\tfrac12 x^2 + \cos y$ fonksiyonunun kuadratik modeli $y$ boyunca $-0.955$ eğriliğine sahiptir. Model aşağı doğru sınırsızca büküldüğünden kısıtsız minimumunu aramak anlamsızdır. Bunun yerine bir **güven bölgesi yöntemi**, yaklaşıklamanın ne kadar uzağa dek geçerli olduğuna inandığımızı temsil eden $\Delta_k$ yarıçaplı bir yuvar içinde kuadratik modeli minimize eder:

<!--en:304c8522-->
Burada $\mathbf{B}_k$ ya tam Hesse matrisidir ya da onun simetrik bir yaklaşıklamasıdır. Her sürekli fonksiyon kompakt bir küme üzerinde minimum değerine ulaştığından, $\mathbf{p}$ adımını kapalı bir yuvarla sınırlamak $\mathbf{B}_k$ negatif özdeğerlere sahip olduğunda bile bir minimize edicinin varlığını garanti eder. Daha da iyisi, bu kısıtlı problemin tam çözümleri temiz bir karakterizasyona sahiptir.

<!--en:30837a6e-->
**Önerme (alt problemin çözümü).** *$\|\mathbf{p}\| \le \Delta$ koşulunu sağlayan bir $\mathbf{p}$ adımı, ancak ve ancak aşağıdaki koşulları sağlayan bir $\tau \ge 0$ varsa :eqref:`eq_mdl-opt-trust-region` alt problemini çözer:*

<!--en:ec7fd0da-->
Bu sonuç :citet:`Nocedal.Wright.2006` içindeki Teorem 4.1'dir; :exref:`ex_mdl-gradient-based-optimization-trust-region-saddle` numaralı alıştırma bu koşulların yeterliliğini kanıtlar. Geometrik olarak güven bölgesi, $\mathbf{B}$ matrisinin her özdeğerine kaydırılmış kuadratiği dışbükey yapmaya tam yetecek kadar birörnek bir $\tau$ kaydırması ekler. İki durum ortaya çıkar. $\mathbf{B}$ pozitif tanımlı olduğunda ve kısıtsız Newton adımı zaten yuvarın içinde kaldığında $\tau = 0$ olur ve doğrudan Newton adımını atarız. Aksi halde çözüm $\|\mathbf{p}\| = \Delta$ sınırı üzerinde yer alır ve $\tau$, sol tarafı $\tau$ büyüdükçe kesin azalan $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$ skaler denkleminin $\tau > -\lambda_{\min}(\mathbf{B})$ üzerindeki köküdür.

<!--en:004edda7-->
Bu skaler denklem yalnızca $\mathbf{g}$ vektörünün $\mathbf{B}$ matrisinin en küçük özdeğerine karşılık gelen özvektörlere dik olduğu yozlaşmış *zor durumda* kök vermez (:exref:`ex_mdl-gradient-based-optimization-trust-region-saddle` numaralı alıştırmanın d şıkkında incelenir). :numref:`sec_mdl-constrained-optimization-duality` içinde göreceğimiz üzere $\tau$ kaydırması, $\tfrac12\|\mathbf{p}\|^2 \le \tfrac12\Delta^2$ kısıtını zorlayan Lagrange çarpanından başka bir şey değildir.

<!--en:4b290ee5-->
İterasyonlar arasında $\Delta_k$ yarıçapı, modelin $f$ değerindeki gerçek düşüşü ne kadar doğru öngördüğüne bağlı olarak uyarlanır. :eqref:`eq_mdl-opt-trust-region` problemini çözdükten sonra gerçek azalmanın öngörülen azalmaya oranını oluştururuz:

<!--en:eada3770-->
$1$ civarındaki bir oran, kuadratik modelin amaç fonksiyonuyla iyi uyuştuğunu gösterir. Aşağıdaki gerçekleştirimde $r_k > 0.1$ olduğu her durumda adımı kabul ediyoruz. Bundan bağımsız olarak $r_k < \tfrac14$ olduğunda yarıçapı $\Delta \leftarrow \Delta/4$ olacak şekilde küçültüyor, $r_k > \tfrac34$ olduğunda ve adım $\|\mathbf{p}_k\| = \Delta_k$ sınırına dayandığında ise yarıçapı iki katına çıkarıyoruz.

<!--en:0cb55930-->
### Eyer Noktasında Güven Bölgesi Adımı

<!--en:e8888092-->
$\Delta = 0.5$ seçerek $(0.5, 0.3)$ noktasında bir güven bölgesi adımını elle hesaplayalım. Bu noktada $\mathbf{g} = (0.5, -0.296)$ ve $\mathbf{B} = \mathrm{diag}(1, -0.955)$ olur. $\mathbf{B} + \tau\mathbf{I}$ matrisini pozitif yarı tanımlı yapmak $\tau \ge 0.955$ koşulunu gerektirir; dolayısıyla $\tau = 0$ olanaksızdır ve adım yuvarın sınırında yer almalıdır. Optimallik sistemi, $p_1^2 + p_2^2 = 0.25$ kısıtı altında $(1 + \tau)p_1 = -0.5$ ve $(\tau - 0.955)p_2 = 0.296$ denklemlerini verir; bunun çözümü $\tau \approx 1.60$ ve $\mathbf{p} \approx (-0.19, 0.46)$ olur. $(0.31, 0.76)$ noktasına gitmek $f$ değerini $1.080$ düzeyinden $0.771$ düzeyine düşürür. Model $0.316$ büyüklüğünde bir azalma öngördüğü ve gerçek azalma $0.309$ olduğu için oran $r = 0.98$ çıkar; böylece adım kabul edilir ve yarıçap iki katına çıkar. Kritik nokta şudur: kısıtsız Newton adımı olan $(-0.5, -0.31)$ doğrudan eyer noktasına doğru yürürken, güven bölgesi adımı modelin azaldığı negatif eğrilik yönü boyunca eyer noktasından *uzağa* hareket eder.

<!--en:c3ed8ad5-->
Bu alt problem çözümünün birkaç iterasyon boyunca nereye vardığını görmek için önce `tr_step(g, B, Delta)` fonksiyonunu gerçekleştiriyoruz; bu fonksiyon $\mathbf{B} \succ \mathbf{0}$ ve $\|\mathbf{B}^{-1}\mathbf{g}\| \le \Delta$ olduğunda kısıtsız Newton adımını döndürür, aksi takdirde $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$ sağlanana dek $\tau$ üzerinde ikiye bölme yöntemi uygular:

<!--en:d307f7bd-->
Şimdi $\Delta = 0.5$ ile $\mathbf{x} = (0.5, 0.3)$ noktasından başlayarak $f_s$ üzerinde altı güven bölgesi iterasyonu çalıştırıyor ve her adımda iterasyon noktasını, amaç fonksiyonu değerini, $\|\mathbf{p}\|$ adım normunu, $\tau$ kaydırmasını, $r$ uyum oranını ve $\Delta$ yarıçapını yazdırıyoruz:

<!--en:11ee997e-->
İlk satır elle yaptığımız hesapla uyuşur. Yarıçap $0.5$ değerinden $1$ ve ardından $2$ değerine iki katlanarak büyürken, üçüncü adım ($0.41$ oranıyla) yarıçap değiştirilmeden kabul edilir. Üçüncü iterasyon olan $(0.18, 1.75)$ noktasına gelindiğinde algoritma Hesse matrisinin pozitif tanımlı olduğu çanağa girer. Bir sonraki iterasyondan itibaren kısıtsız Newton adımı $\tau = 0$ ile güven bölgesi yuvarının içine sığar; böylece yöntem kesintisiz biçimde Newton yöntemine dönüşür ve $f = -1$ değerli $(0, \pi)$ minimumuna kuadratik hızla yakınsar. Altı iterasyon yeterlidir; :numref:`fig_mdl-opt-trust-region-saddle` iki yörüngeyi karşılaştırır.

<!--en:e65c793e-->
![Hesse matrisinin $\mathrm{diag}(1,-0.96)$ olduğu $\tfrac12 x^2 + \cos y$ üzerinde $(0.5,0.3)$ noktasından başlayan Newton yöntemi ve güven bölgesi yöntemi. (a) Yerel kuadratik model bir eyer yüzeyi oluşturur: Newton adımı bu yüzeyin durağan noktasına giderken, modeli $\Delta = 0.5$ yarıçaplı yuvar üzerinde minimize etmek negatif eğrilik yönünü izleyerek eyer noktasından uzaklaşır. (b) Newton yöntemi $f = 1$ değerli $(0,0)$ eyer noktasına kuadratik hızla yakınsarken, güven bölgesi yöntemi (başlangıç yarıçapıyla gösterilmiştir) yarıçapı $0.5, 1, 2$ değerleri boyunca genişledikçe altı adımda $f = -1$ değerli $(0,\pi)$ minimumuna ulaşır.](../img/mdl-opt-trust-region-saddle.svg)

<!--en:03fa4ae5-->
Güven bölgesi alt problemini tam olarak çözmek, denenen her $\tau$ değeri için $\mathbf{B}_k + \tau\mathbf{I}$ matrisini çarpanlarına ayırmayı gerektirir. Büyük ölçekli gerçekleştirimler bunun yerine her biri yaklaşık olarak tek bir gradyan hesabı kadar maliyetli olan Hesse matrisi-vektör çarpımlarını kullanarak alt problemi yaklaşık biçimde çözer (:numref:`sec_mdl-matrix-calculus-autodiff`). Bu hızlandırmaya rağmen ne BFGS ne de güven bölgesi yöntemleri büyük ve gürültülü derin öğrenme amaç fonksiyonlarında stokastik gradyan inişinin yerini alır.

<!--en:9d50f73c-->
$\tfrac12 x^2 + \cos y$ fonksiyonunun eyer noktası şimdiye dek iki optimize ediciyi çelmeledi: gradyan inişi $y = 0$ doğrusu üzerindeki bir başlangıçtan burada takılıp kaldı, Newton yöntemi ise genel konumdaki bir başlangıçtan doğrudan onun içine koştu. Güven bölgesi her yerel modeli gerçek amaç fonksiyonuna karşı denetleyerek bu tuzaktan kurtulur. Yine de bu önlemlerin hiçbirine gerek duyulmayan geniş bir fonksiyon sınıfı vardır: eyer noktası ve sahte çanağı bulunmayan, her durağan noktanın küresel bir minimum olduğu fonksiyonlar. Bu fonksiyonları tanımak :numref:`sec_mdl-convexity` konusudur.

<!--en:30ac03ff-->
## Özet

<!--en:0300390b-->
Newton yöntemi her iterasyonda $f$ fonksiyonunun yerel bir kuadratik modelini minimize eder. Koşul sayısından bağımsız olarak herhangi bir pozitif tanımlı kuadratiği tek adımda çözer ve Hesse matrisi pozitif tanımlı ve Lipschitz sürekli olan bir minimize edicinin yakınında her iterasyonda hatanın karesini alır. Bu hız iki engelle birlikte gelir: her adım bir sinir ağının karşılayabileceğinin çok ötesinde $O(d^2)$ bellek ve $O(d^3)$ işlem gerektirir ve kısıtsız adım minimumlar kadar güçlü biçimde eyer noktalarına da çekilir. BFGS, ters Hesse matrisini geçmiş adım ve gradyan farklarından yeniden kurarak açık ikinci türevlerden kaçınır ve $d$ boyutlu bir kuadratik üzerinde bu matrisi $d$ adımda eksiksiz geri kazanır. Güven bölgesi yöntemleri ise her adımı bir yuvarla sınırlayarak, $f$ değerindeki öngörülen ve gerçek azalmaları karşılaştırarak ve yuvarı buna göre genişletip küçülterek herhangi bir kuadratik modelin güvenle kullanılmasını sağlar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:0cf47e1b-->
1. **Yeniden parametrelendirme ve önkoşullama.** $\mathbf{T}$ tersinir bir matris ve $\mathbf{x} = \mathbf{T}\mathbf{y}$ bir koordinat dönüşümü olmak üzere $h(\mathbf{y}) = f(\mathbf{T}\mathbf{y})$ olsun.
    1. $\nabla h$ ve $\nabla^2 h$ ifadelerini $f$ fonksiyonunun türevleri cinsinden yazın. $\mathbf{y}_0 = \mathbf{T}^{-1}\mathbf{x}_0$ noktasından başlatılan $h$ için :eqref:`eq_mdl-opt-newton-step` Newton iterasyonlarının, $\mathbf{x}_k$ dizisi $f$ için Newton iterasyonları olmak üzere $\mathbf{y}_k = \mathbf{T}^{-1}\mathbf{x}_k$ bağıntısını sağladığını gösterin.
    1. $h$ üzerinde $\eta$ adımıyla gradyan inişi çalıştırın ve her iterasyonu $\mathbf{x}_k = \mathbf{T}\mathbf{y}_k$ ile geri eşleyin. Eşlenen iterasyonların pozitif tanımlı bir $\mathbf{P}$ matrisi için $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{P}^{-1} \nabla f(\mathbf{x}_k)$ kuralını izlediğini gösterin ve $\mathbf{P}$ matrisini bulun. :exref:`ex_mdl-gradient-based-optimization-show-that-is-de` numaralı alıştırmanın (b) şıkkına göre bu yön, $\|\cdot\|_{\mathbf{P}}$ normundaki en dik iniş yönüdür. $\mathbf{y}$ koordinatlarında $\|\mathbf{x}\|_{\mathbf{P}}$ nedir?
    1. Newton alt bölümündeki $\kappa = 1000$ koşul sayılı kuadratik olan $\mathbf{A} = \mathrm{diag}(1, 1000)$ ile $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top \mathbf{A}\,\mathbf{x}$ için, $h$ üzerinde $\eta = 1$ adımlı gradyan inişinin tek adımda minimize ediciye ulaşmasını sağlayan köşegen bir $\mathbf{T}$ matrisi bulun. Genel bir pozitif tanımlı $\mathbf{A}$ matrisi için böyle bir $\mathbf{T}$ kurmak ne gerektirir?
   :exlabel:`ex_mdl-gradient-based-optimization-newton-show-that-any`

<!--en:69a8e86d-->
1. [code] **Kuadratik fonksiyon üzerinde BFGS.** ● $\mathbf{A}$ pozitif tanımlı olmak üzere $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x} - \mathbf{b}^\top\mathbf{x}$ olsun ve $\mathbf{M}_0 = \mathbf{I}$ başlangıcından tam çizgi aramalarıyla :eqref:`eq_mdl-opt-bfgs` BFGS yöntemini çalıştırın.
    1. $\mathbf{p}_k$ yönü boyunca tam çizgi aramasının $\nabla f(\mathbf{x}_{k+1})^\top\mathbf{p}_k = 0$ ve $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$ sonuçlarını verdiğini gösterin.
    1. Kalıtsallık özelliğini gösterin: tüm $j < k$ için $\mathbf{M}_k\mathbf{y}_j = \mathbf{s}_j$ sağlanıyorsa ve $\mathbf{s}_0, \ldots, \mathbf{s}_{k-1}$, $\mathbf{s}_k$ adımları $\mathbf{A}$-eşlenikse tüm $j \le k$ için $\mathbf{M}_{k+1}\mathbf{y}_j = \mathbf{s}_j$ olur. (İpucu: $j < k$ için $\mathbf{s}_j^\top\mathbf{y}_k = \mathbf{s}_j^\top\mathbf{A}\mathbf{s}_k = 0$.) Buradan doğrusal bağımsız $d$ adım sonunda $\mathbf{M}_d\mathbf{A} = \mathbf{I}$ olduğu sonucuna varın.
    1. Metindeki BFGS döngüsünü $d = 6$ boyutta, özdeğerleri $1$ ile $1000$ arasında uzanan rastgele döndürülmüş bir kuadratik üzerinde çalıştırın. Her adımdan sonra $\max_{j \le k}\|\mathbf{M}_{k+1}\mathbf{y}_j - \mathbf{s}_j\|$ değerini yazdırın; yuvarlama hatası düzeyinde kaldığını ve $\mathbf{M}_6 = \mathbf{A}^{-1}$ olduğunu doğrulayın. En iyi sabit adım büyüklüğündeki gradyan inişi aynı altı gradyan hesabından sonra minimize ediciden ne kadar uzaktadır?
    1. Simetrik kerte-bir güncellemesi olan $\mathbf{M}_{k+1} = \mathbf{M}_k + \frac{(\mathbf{s} - \mathbf{M}_k\mathbf{y})(\mathbf{s} - \mathbf{M}_k\mathbf{y})^\top}{(\mathbf{s} - \mathbf{M}_k\mathbf{y})^\top\mathbf{y}}$ de sekant denklemini sağlar. $2 \times 2$ boyutlu bir örnekle $\mathbf{y}^\top\mathbf{s} > 0$ olduğunda bile bu matrisin pozitif tanımlı kalmak zorunda olmadığını gösterin ve metindeki iki denetimden hangisinin bu güncelleme için başarısız olduğunu belirtin.
   :exlabel:`ex_mdl-gradient-based-optimization-bfgs-quadratic`

<!--en:d83e27a0-->
1. [code] **Bir eyer noktasında güven bölgesi.** ● $\mathbf{B} = \mathrm{diag}(1, -1)$ ve $\mathbf{g} = (\tfrac12, -\tfrac{3}{10})$ ile tanımlanan $m(\mathbf{p}) = \mathbf{g}^\top\mathbf{p} + \tfrac12\mathbf{p}^\top\mathbf{B}\mathbf{p}$ modelini ele alın.
    1. $m$ fonksiyonunun $\mathbb{R}^2$ üzerinde alttan sınırsız olduğunu ve $-\mathbf{B}^{-1}\mathbf{g} = (-\tfrac12, -\tfrac{3}{10})$ Newton noktasının bir minimum değil, $m$ modelinin bir eyer noktası olduğunu gösterin.
    1. Alt problem önermesindeki koşulların yeterli olduğunu kanıtlayın: $\tau \ge 0$, $\mathbf{B} + \tau\mathbf{I} \succeq \mathbf{0}$ ve $\tau(\Delta - \|\mathbf{p}\|) = 0$ ile $(\mathbf{B} + \tau\mathbf{I})\mathbf{p} = -\mathbf{g}$ sağlanıyorsa $\|\mathbf{q}\| \le \Delta$ koşulunu sağlayan her vektör için $m(\mathbf{q}) \ge m(\mathbf{p}) + \tfrac{\tau}{2}(\|\mathbf{p}\|^2 - \|\mathbf{q}\|^2) \ge m(\mathbf{p})$ geçerlidir. (İpucu: $m(\mathbf{q}) - m(\mathbf{p})$ farkını $\mathbf{p}$ etrafında açın ve $\mathbf{g} = -(\mathbf{B} + \tau\mathbf{I})\mathbf{p}$ eşitliğini kullanın.)
    1. $\Delta = \tfrac12$ için $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$ denklemi üzerinde ikiye bölme yöntemiyle $\tau \ge 1$ kökünü bulun (yanıt $\tau \approx 1.65$, $\mathbf{p} \approx (-0.19, 0.46)$ değerleridir) ve Newton adımı negatif eğrilikli koordinatı azaltırken bu adımın söz konusu koordinatı artırdığını doğrulayın.
    1. $\mathbf{g}$ vektörünü $(\tfrac12, 0)$ ile değiştirin. Tüm $\tau > 1$ için $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \tfrac12/(1 + \tau) \le \tfrac14$ olduğunu, dolayısıyla sınır denkleminin $\tau > 1$ bölgesinde hiçbir çözümü bulunmadığını gösterin. Yuvar üzerindeki minimize edicileri doğrudan bulun (bunlar $\tau = 1$ ve $p_2 = \pm\sqrt{\Delta^2 - p_1^2}$ değerlerine sahiptir) ve gradyanın görmediği bir negatif eğrilik yönüyle yuvarın ne yaptığını tek cümleyle açıklayın.
   :exlabel:`ex_mdl-gradient-based-optimization-trust-region-saddle`

<!--en:72a34797-->
[Tartışmalar](https://d2l.discourse.group/t/36879)

<!--en:171a968a-->
Eğrilik Yöntemleri: Newton, Newton Benzeri Yöntemler ve Güven Bölgeleri<br>**Newton adımı · afin değişmezlik · kuadratik yakınsama · BFGS · güven bölgesi alt problemi**

<!--en:3cdc8bb0-->
::: {.slide title="Eğriliğe Katlanma ve Eğriliği Modelleme"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:2d402d5c-->
$(1, 1)$ noktasından başlayarak $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ üzerinde eğriliği modellemek iterasyon sayısını kökten değiştirir:

<!--en:46a3c113-->
- **Gradyan inişi ($6{,}908$ adım):** Tek bir skaler $L = 1000$ üst sınırı kullanır; dik eksen $\eta < 2/L$ sınırını dayatırken düz eksen çok yavaş ilerler.

<!--en:0db2f273-->
- **Ağır top momentumu ($315$ adım):** Mod sönümlenmesini $\sqrt{\kappa}$ düzeyinde eşitlemek için $\mu = 1, L = 1000$ değerlerini kullanır.

<!--en:ead6e19d-->
- **Newton yöntemi ($1$ adım):** Her koordinatı kendi tam eğriliğiyle yeniden ölçeklemek için tam $\nabla^2 f = \mathrm{diag}(1, 1000)$ Hesse matrisini kullanır.

<!--en:b06b5fe4-->
::: {.slide title="İkinci Mertebe Taylor Modeli ve Newton Adımı"}

<!--en:e5b15e13-->
[Newton Yöntemi]{.kicker}

<!--en:073b4e08-->
**Newton yöntemi**, $\mathbf{x}_k$ etrafındaki yerel kuadratik $m_k(\mathbf{p})$ Taylor yaklaşıklamasını minimize eder:

<!--en:8e8c69f3-->
- **Tek çanak minimumu:** $\nabla^2 f(\mathbf{x}_k) \succ \mathbf{0}$ olduğunda $\nabla m_k(\mathbf{p}) = \mathbf{0}$ eşitlemesi $\mathbf{x}_{k+1} = \mathbf{x}_k - (\nabla^2 f(\mathbf{x}_k))^{-1}\nabla f(\mathbf{x}_k)$ güncellemesini verir.

<!--en:166bbdf5-->
- **Doğal birim adım:** Ters Hesse matrisi hem yönü hem de adımın fiziksel birimlerini otomatik olarak belirler ($\eta = 1$).

<!--en:e55b00e6-->
::: {.slide title="Önkoşullu En Dik İniş ve Geometri"}

<!--en:e5b15e13-2-->
[Newton Yöntemi]{.kicker}

<!--en:0e7a74c4-->
Herhangi bir simetrik pozitif tanımlı $\mathbf{P} \succ \mathbf{0}$ önkoşullayıcısı için $\mathbf{d} = -\mathbf{P}^{-1}\nabla f(\mathbf{x})$ adımı, $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\mathbf{d}}$ Mahalanobis normunda en dik iniş yönüdür:

<!--en:40cefbac-->
- **Optimizasyon ailelerini birleştirir:** $\mathbf{P} = \mathbf{I}$ gradyan inişini, köşegen $\mathbf{P}$ AdaGrad/Adam yöntemlerini, $\mathbf{P} = \nabla^2 f(\mathbf{x}_k)$ ise Newton yöntemini verir.

<!--en:a8ecd584-->
::: {.slide title="Afin Değişmezlik Koşul Sayısını Ortadan Kaldırır"}

<!--en:e5b15e13-3-->
[Newton Yöntemi]{.kicker}

<!--en:40d8837e-->
$h(\mathbf{y}) = f(\mathbf{T}\mathbf{y})$ olacak şekilde herhangi bir tersinir $\mathbf{x} = \mathbf{T}\mathbf{y}$ koordinat dönüşümü altında gradyan ve Hesse matrisi $\nabla h = \mathbf{T}^\top \nabla f$ ve $\nabla^2 h = \mathbf{T}^\top \nabla^2 f\,\mathbf{T}$ biçiminde dönüşür; dolayısıyla:

<!--en:92314ebd-->
- **Tam $\kappa$-değişmezliği:** $\mathbf{T} = \mathbf{A}^{-1/2}$ dönüşümü uzamış herhangi bir $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ kuadratik vadisini izotropik bir küreye ($\kappa = 1$) eşlediğinden, Newton yörüngesi koşul sayısından tamamen bağımsızdır.

<!--en:0fe5252c-->
::: {.slide title="Yerel Kuadratik Yakınsama: Hata Ayrışımı"}

<!--en:92320639-->
[Yakınsama İspatı]{.kicker}

<!--en:ff9d50c3-->
$\nabla f(\mathbf{x}^\star) = \mathbf{0}$ olan kuadratik olmayan bir $\mathbf{x}^\star$ minimize edicisinin yakınında $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}^\star$ hatası ne kadar hızlı küçülür?

<!--en:7b2701b3-->
- **Adım 1: Yeni hatayı $\mathbf{x}_k$ noktasındaki Hesse matrisiyle ifade edin:** Newton güncellemesinden $\mathbf{x}^\star$ çıkarıp $(\nabla^2 f_k)^{-1}$ parantezine alın:
  $$\mathbf{e}_{k+1} = \mathbf{e}_k - (\nabla^2 f_k)^{-1}\mathbf{g}_k = (\nabla^2 f_k)^{-1}\Big[\nabla^2 f_k\,\mathbf{e}_k - \big(\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star)\big)\Big]$$

<!--en:ea1e47b4-->
- **Adım 2: Kalkülüsün temel teoremini uygulayın:** Gradyan farkını $\mathbf{x}^\star + t\mathbf{e}_k$ doğru parçası boyunca Hesse matrisinin integrali olarak yazın:
  $$\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star) = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\,\mathbf{e}_k\,dt$$

<!--en:0d5d7ed3-->
- **Adım 3: İntegral içinde birleştirin:** Köşeli parantez içindeki artık terim $\int_0^1 \big[\nabla^2 f(\mathbf{x}_k) - \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\big]\mathbf{e}_k\,dt$ olur.

<!--en:dd09816c-->
::: {.slide title="Yerel Kuadratik Yakınsama: Basamak Sayısını İkiye Katlama"}

<!--en:92320639-2-->
[Yakınsama İspatı]{.kicker}

<!--en:8b88cef0-->
$\mathbf{x}^\star$ yakınında $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ ve $\nabla^2 f$ fonksiyonu $L_2$-Lipschitz olduğunda integral artığı en fazla $\tfrac{L_2}{2}\|\mathbf{e}_k\|^2$ olur:

<!--en:d82b1cf1-->
- **Doğru basamakların ikiye katlanması:** Ölçeklenmiş hata $\frac{L_2}{2\mu}\|\mathbf{e}_k\| < 10^{-1}$ altına indiğinde her Newton adımı hatanın karesini alır ($10^{-1} \to 10^{-2} \to 10^{-4} \to 10^{-8} \to 10^{-16}$).

<!--en:6597604e-->
- **Sönümlü Newton:** $\mathbf{x}^\star$ noktasından uzakta $\mathbf{p}_k$ boyunca Armijo geri izlemesi inişi garanti eder ve $\mathbf{x}^\star$ yakınında otomatik olarak $\alpha_k = 1$ adımını kabul eder.

<!--en:d6437345-->
::: {.slide title="Vadiler ve Lojistik Kayıp Üzerinde Newton Yöntemi"}

<!--en:63718f6d-->
[Deneysel Doğrulama]{.kicker}

<!--en:0451e1a4-->
Newton yöntemi $\kappa = 1000$ koşul sayılı $\mathrm{diag}(1, 1000)$ kuadratiği ve $\ell_2$-düzenlileştirmeli lojistik regresyon ($n = 200$ örnek, $d = 5$ ağırlık, $\nu = 0.1$) üzerinde sınanır:

<!--en:09fd8e35-->
- $\kappa = 1000$ vadisinde $1$ Newton adımı, $6{,}908$ gradyan inişi adımının yerini alır.

<!--en:df6d91a3-->
- Kuadratik olmayan lojistik kayıpta $\|\nabla f\|$ her adımda karesine düşer ($10^{-1}$ $\to$ $10^{-2}$ $\to$ $10^{-3}$ $\to$ $10^{-6}$ $\to$ $10^{-11}$ $\to$ $10^{-17}$) ve $4{,}000$ gradyan inişi adımının ulaştığı sonuca $6$ doğrusal sistem çözümünde ulaşır.

<!--en:9313d397-->
::: {.slide title="Tam Newton Yöntemi Derin Öğrenme Ölçeğinde Neden Başarısız Olur?"}

<!--en:bd602953-->
[Hesaplama Maliyeti]{.kicker}

<!--en:fe17f1b1-->
- **Kuadratik bellek ve kübik hesaplama:** $\nabla^2 f(\mathbf{x}_k)$ matrisini saklamak $O(d^2)$ bellek, $(\nabla^2 f_k)\mathbf{p}_k = -\mathbf{g}_k$ sistemini çözmek ise adım başına $O(d^3)$ FLOP gerektirir.

<!--en:99761b6d-->
- **Ölçek duvarı:** $d = 10^4$ boyutlu doğrusal bir katman için yönetilebilir ($400\text{ MB}$) olsa da $d = 10^8$ parametreli bir ConvNet/ViT $40\text{ PB}$ bellek, $d = 10^{11}$ parametreli bir LLM ise $10^{33}\text{ FLOPs}$ gerektirir.

<!--en:f41441c1-->
- **Çözüm:** Düşük bellekli Newton benzeri güncellemeler (L-BFGS) ile köşegen ve Kronecker önkoşullayıcılar.

<!--en:4c7e7f6a-->
::: {.slide title="Dışbükey Olmayan Yüzeylerde Eyer Noktası Çekimi"}

<!--en:4585c242-->
[Dışbükey Olmayan Tuzaklar]{.kicker}

<!--en:c1828f25-->
Newton yöntemi $\nabla m_k(\mathbf{p}) = \mathbf{0}$ noktasına sıçradığı için, $\nabla^2 f$ negatif özdeğerlere sahip olduğunda eyer noktalarına ve maksimumlara çekilir:

<!--en:9852ee79-->
- **Ters yönde adım:** $f(x,y) = \tfrac12 x^2 + \cos y$ fonksiyonunda $(0.5, 0.3)$ noktasında $-\sin y$ değerini $f_{yy} = -\cos y < 0$ değerine bölmek güncellemenin işaretini ters çevirir ve Newton adımını yokuş yukarı $(0, 0)$ eyer noktasına çeker.

<!--en:89279411-->
::: {.slide title="Eyer Noktası Yakınında Newton Yöntemi ve Gradyan İnişi"}

<!--en:4585c242-2-->
[Dışbükey Olmayan Tuzaklar]{.kicker}

<!--en:561ee039-->
Her iki yöntemi $f(x, y) = \tfrac12 x^2 + \cos y$ üzerinde $(0.5, 0.3)$ noktasından başlatmak, daha zengin bir yerel modelin nasıl daha kötü bir durağan noktaya yakınsayabildiğini gösterir:

<!--en:a6534960-->
Newton yöntemi üç adımda $f = 1$ değerli $(0, 0)$ eyer noktasına çekilirken, gradyan inişi ($\eta = 1$) negatif gradyanı yokuş aşağı izleyerek $f = -1$ değerli $(0, \pi)$ küresel minimumuna ulaşır.

<!--en:96f4d0c5-->
::: {.slide title="Gradyanlardan Eğrilik Çıkarımı: Sekant Kuralı"}

<!--en:0666593d-->
[Newton Benzeri Yöntemler]{.kicker}

<!--en:8d95ab26-->
1B durumda **sekant yöntemi**, $f''(x_k)$ değerini son iki gradyandan tahmin eder:

<!--en:5edd0033-->
- **Süperdoğrusal yakınsama:** Hatalar $e_{k+1} \approx C e_k e_{k-1}$ bağıntısına uyar ve yalnızca birinci türevleri kullanarak doğru basamak sayısını adım başına altın oran olan $\approx 1.618$ çarpanıyla artırır.

<!--en:cc0e7763-->
::: {.slide title="Çok Değişkenli Sekant Denklemi ve BFGS"}

<!--en:0666593d-2-->
[Newton Benzeri Yöntemler]{.kicker}

<!--en:bd38ed44-->
$d$ boyutta bir **Newton benzeri yöntem**, simetrik pozitif tanımlı bir $\mathbf{M}_k \approx (\nabla^2 f(\mathbf{x}_k))^{-1}$ yaklaşıklamasını tutar ve bunu gözlemlenen adım ile gradyan farkından günceller:

<!--en:d1377c59-->
- **Sekant denklemi:** $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ kuadratiği üzerinde $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$ olduğundan, $\mathbf{M}_{k+1}$ matrisinin $\mathbf{y}_k$ vektörünü geri $\mathbf{s}_k$ vektörüne eşlemesini isteriz:
  $$\mathbf{M}_{k+1}\,\mathbf{y}_k = \mathbf{s}_k$$

<!--en:b4415e0d-->
- **BFGS güncellemesi:** $d$ denklem $d \times d$ boyutlu simetrik bir matrisi tek olarak belirleyemediğinden, **BFGS** yöntemi $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$ koşulunu sağlayan ve (ağırlıklı bir Frobenius normunda) $\mathbf{M}_k$ matrisine en yakın olan simetrik matrisi seçer:
  $$\mathbf{M}_{k+1} = \big(\mathbf{I} - \gamma_k\mathbf{s}_k\mathbf{y}_k^\top\big)\,\mathbf{M}_k\,\big(\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top\big) + \gamma_k\mathbf{s}_k\mathbf{s}_k^\top, \qquad \gamma_k = \frac{1}{\mathbf{y}_k^\top \mathbf{s}_k}$$

<!--en:03b83d92-->
::: {.slide title="BFGS Pozitif Tanımlılığı Nasıl Korur?"}

<!--en:0666593d-3-->
[Newton Benzeri Yöntemler]{.kicker}

<!--en:d7345a7e-->
$\mathbf{w} = (\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top)\mathbf{z}$ ve $\gamma_k = 1/(\mathbf{y}_k^\top\mathbf{s}_k)$ seçildiğinde BFGS kuadratik formu şu şekildedir:

<!--en:cd00b45e-->
- **Sil ve yaz:** $(\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top)$ çarpanı $\mathbf{y}_k$ yönünü sıfırlarken, $+\gamma_k\mathbf{s}_k\mathbf{s}_k^\top$ terimi $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$ bilgisini yazar.

<!--en:b9af28c9-->
- **Eğrilik koşulu:** $\mathbf{M}_k \succ \mathbf{0}$ ve (Wolfe çizgi aramasıyla sağlanan) $\mathbf{y}_k^\top\mathbf{s}_k > 0$ koşulları geçerli olduğunda $\mathbf{M}_{k+1} \succ \mathbf{0}$ olması garanti edilir.

<!--en:fd7c2ef7-->
::: {.slide title="BFGS Tam Ters Hesse Matrisini d Adımda Geri Kazanır"}

<!--en:0666593d-4-->
[Newton Benzeri Yöntemler]{.kicker}

<!--en:cc93c9a1-->
$\mathbf{M}_0 = \mathbf{I}$ ve tam çizgi aramasıyla $(1, 1)$ noktasından başlayan $\mathbf{A} = \mathrm{diag}(1, 10)$ üzerinde BFGS, 1. adımda dik yönü yoklar ve $d = 2$. adımda $\mathbf{A}^{-1} = \mathrm{diag}(1, 0.1)$ matrisini tam olarak geri kazanır:

<!--en:85c20af9-->
- **Büyük $d$ için L-BFGS:** Yoğun bir $d \times d$ boyutlu $\mathbf{M}_k$ matrisini saklamak yine $O(d^2)$ bellek gerektirir. **L-BFGS** yalnızca en güncel $m$ adet $\{(\mathbf{s}_j, \mathbf{y}_j)\}$ çiftini saklar ve $\mathbf{M}_k\mathbf{g}_k$ çarpımını $O(md)$ zaman ve bellekte uygular; deterministik problemler için ideal olsa da $\mathbf{y}_k$ içindeki mini yığın gürültüsüne karşı kırılgandır.

<!--en:7ec0f921-->
::: {.slide title="Güven Bölgesi Yöntemleri: Model Yarıçapını Sınırlama"}

<!--en:7e615035-->
[Güven Bölgeleri]{.kicker}

<!--en:780aac47-->
Newton yöntemi $\tfrac12 x^2 + \cos y$ fonksiyonunun eyer noktasına saplandı, çünkü yerel Taylor yaklaşıklamasına tüm $\mathbb{R}^d$ üzerinde güvendi. Bir **güven bölgesi yöntemi**, negatif eğrilik yönleri de dahil olmak üzere tam kuadratik modeli korurken $\mathbf{p}$ adımını $\Delta_k$ yarıçaplı bir yuvarla sınırlar:

<!--en:64d48c32-->
- **Her zaman iyi tanımlı:** Kapalı $\{\mathbf{p} : \|\mathbf{p}\| \le \Delta_k\}$ yuvarı kompakt ve $m_k$ sürekli olduğundan, $\mathbf{B}_k = \nabla^2 f(\mathbf{x}_k)$ belirsiz işaretli veya negatif tanımlı olsa bile alt problemin küresel bir minimize edicisi her zaman vardır.

<!--en:7321c6b9-->
- **Eyer noktalarından kaçış:** $\mathbf{B}_k$ matrisinin negatif özdeğerli herhangi bir özvektörü boyunca kuadratik model aşağı doğru bükülür; dolayısıyla $m_k$ fonksiyonunu yuvar içinde minimize etmek $\mathbf{p}$ adımını eyer noktasından uzağa, doğrudan $\|\mathbf{p}\| = \Delta_k$ sınırına iter.

<!--en:1c175282-->
::: {.slide title="Güven Bölgesi Yuvarı İçin Optimallik Koşulları"}

<!--en:7e615035-2-->
[Güven Bölgeleri]{.kicker}

<!--en:f761d83d-->
$\|\mathbf{p}\| \le \Delta$ koşulunu sağlayan bir vektör, ancak ve ancak aşağıdaki koşulları sağlayan bir $\tau \ge 0$ varsa yuvar içinde $m_k(\mathbf{p})$ modelini küresel olarak minimize eder:

<!--en:e254b72c-->
- **İç bölge ($\tau = 0$):** $\mathbf{B} \succ \mathbf{0}$ ve $\|\mathbf{B}^{-1}\mathbf{g}\| \le \Delta$ olduğunda saf Newton adımı atılır.

<!--en:88b4d0f1-->
- **Sınır ($\tau > -\lambda_{\min}(\mathbf{B})$):** $\mathbf{B} + \tau\mathbf{I} \succ \mathbf{0}$ ve $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$ olana dek tüm özdeğerleri yukarı kaydırarak eyer noktalarından kaçmak üzere negatif eğrilik yönlerini ters çevirir.

<!--en:2b44a7b4-->
::: {.slide title="Güven Bölgesi Adımıyla Eyer Noktasından Kaçış"}

<!--en:7e615035-3-->
[Güven Bölgeleri]{.kicker}

<!--en:8d156676-->
$f(x,y) = \tfrac12 x^2 + \cos y$ üzerinde $\Delta = 0.5$ yarıçapıyla $\mathbf{x}_0 = (0.5, 0.3)$ noktasında güven bölgesi alt problemi elle çözülür:

<!--en:d5e5b3dc-->
- **Yerel türevler:** $\mathbf{g} = (0.5, -0.296)$ ve $\mathbf{B} = \mathrm{diag}(1, -0.955)$.

<!--en:f8fa9537-->
- **Pozitiflik eşiği:** $\mathbf{B} + \tau\mathbf{I} = \mathrm{diag}(1 + \tau,\, \tau - 0.955) \succeq \mathbf{0}$ şartı $\tau \ge 0.955 > 0$ olmasını zorunlu kılar; bu yüzden adım $\|\mathbf{p}\| = 0.5$ sınırında yer almalıdır.

<!--en:80912560-->
- **Sınır sistemi:** $p_1^2 + p_2^2 = 0.25$ kısıtı altında $(1 + \tau)p_1 = -0.5$ ve $(\tau - 0.955)p_2 = 0.296$ denklemlerini çözün:
  $$\tau \approx 1.60, \qquad \mathbf{p} \approx (-0.19,\, +0.46), \qquad \mathbf{x}_1 = \mathbf{x}_0 + \mathbf{p} \approx (0.31,\, 0.76)$$

<!--en:72787237-->
- **Newton ile karşılaştırma:** Kısıtsız Newton adımı $(0, 0)$ eyer noktasına *doğru* $(-0.5, -0.31)$ yönünde ilerlerken, kaydırılmış $(\mathbf{B} + \tau\mathbf{I}) \succ \mathbf{0}$ matrisi $p_2$ bileşeninin işaretini çevirip eyer noktasından *uzağa* adım atar ve $f$ değerini $1.080$ düzeyinden $0.771$ düzeyine düşürür.

<!--en:d23d7de4-->
::: {.slide title="Uyum Oranı ile Uyarlamalı Yarıçap Denetimi"}

<!--en:7e615035-4-->
[Güven Bölgeleri]{.kicker}

<!--en:1124b561-->
Aday $\mathbf{p}_k$ adımını hesapladıktan sonra algoritma, gerçek kayıp azalmasını kuadratik modelin öngördüğü azalmayla karşılaştırır:

<!--en:01c8610b-->
- Sınır üzerinde $r_k > 0.75$ olduğunda $\Delta_k$ iki katına çıkar ($0.5 \to 1 \to 2$); Newton adımı yuvarın içine sığdığında ($k \ge 3$) $\tau = 0$ olur ve yöntem saf Newton yöntemine dönüşerek $6$ adımda $(0, \pi)$ noktasına ulaşır.

<!--en:be2f2547-->
::: {.slide title="Yörüngelerin Karşılaştırılması: Newton ve Güven Bölgesi"}

<!--en:7e615035-5-->
[Güven Bölgeleri]{.kicker}

<!--en:ce0b7a3d-->
- **Panel (a): yerel eyer yüzeyi:** $(0.5, 0.3)$ noktasında $m_0(\mathbf{p})$ kuadratik modeli hiperbolik bir eyer yüzeyidir. Saf Newton orijindeki durağan noktaya sıçrarken, $m_0$ modelini $\|\mathbf{p}\| \le 0.5$ yuvarı içinde minimize etmek aşağı bükülen $y$ eksenini izler.

<!--en:fc66f655-->
- **Panel (b): küresel yörünge:** Güven bölgesi iki adımda belirsiz işaretli bölgeden çıkar, $\Delta$ yarıçapını genişletir, dördüncü adımdan itibaren saf Newton adımları ($\tau = 0$) atar ve $(0, \pi)$ küresel minimumuna kuadratik hızla yakınsar.

<!--en:a4e42d60-->
::: {.slide title="Kavram Kontrolü: Eğrilik, Maliyet ve Sönümleme"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:ab3740d8-->
İkinci mertebe ve Newton benzeri yöntemlere ilişkin anlayışınızı sınayın:

<!--en:e7825b8e-->
1. Newton yönteminin $\frac{L_2}{2\mu}\|\mathbf{e}_k\| = 10^{-1}$ ölçeklenmiş hatasıyla kuadratik yakınsama çanağına girdiğini varsayın. $\kappa = 10^3$ koşul sayılı gradyan inişiyle karşılaştırıldığında $10^{-8}$ düzeyine ulaşmak için kaç Newton adımı gerekir?

<!--en:2a2faf18-->
2. $\mathbf{B} = \mathrm{diag}(1, 4)$, $\mathbf{g} = (1, 4)$ ve $\Delta = 2$ yarıçaplı bir güven bölgesi alt probleminde optimal $\tau$ çarpanı ve $\mathbf{p}$ adımı nedir?

<!--en:1358f6eb-->
3. BFGS neden $\mathbf{y}_k^\top \mathbf{s}_k > 0$ eğrilik koşuluna ihtiyaç duyar?

<!--en:a1c61764-->
**Yanıtlar:** **(1) 3 Newton adımı:** Ölçeklenmiş hata her adımda karesine düşer ($10^{-1}$ $\to$ $10^{-2}$ $\to$ $10^{-4}$ $\to$ $10^{-8}$). $\kappa = 10^3$ koşul sayısında gradyan inişi basamak başına $\approx 1{,}150$ adıma, yani yedi basamak için yaklaşık **$8{,}050$ adıma** ihtiyaç duyar. **(2) $\tau = 0$ ve $\mathbf{p} = (-1, -1)$:** Burada $\mathbf{B} \succ \mathbf{0}$ olup $-\mathbf{B}^{-1}\mathbf{g} = (-1, -1)$ kısıtsız Newton adımının normu $\sqrt{2} \approx 1.414 < \Delta = 2$ olduğundan adım kesin olarak yuvarın içine sığar. **(3) $\mathbf{M}_{k+1} \succ \mathbf{0}$ özelliğini korumak için:** $\mathbf{z}^\top\mathbf{M}_{k+1}\mathbf{z} = \mathbf{w}^\top\mathbf{M}_k\mathbf{w} + (\mathbf{s}_k^\top\mathbf{z})^2 / (\mathbf{y}_k^\top\mathbf{s}_k)$ kuadratik formunda pozitif tanımlılık ancak ve ancak $\mathbf{y}_k^\top\mathbf{s}_k > 0$ olduğunda korunur.

<!--en:9526d5ca-->
::: {.slide title="Özet: İkinci Mertebe ve Eğrilik Yöntemleri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:250c6568-->
| Yöntem | Adım / Alt Problem | Yakınsama Hızı | Adım Başına Bellek ve Hesaplama | Derin Öğrenmedeki Rolü ve Sınırı |

<!--en:92089457-->
| **Saf Newton** | $\mathbf{p}_k = -(\nabla^2 f_k)^{-1}\mathbf{g}_k$ | Kuadratik ($\|\mathbf{e}_{k+1}\| \le \frac{L_2}{2\mu}\|\mathbf{e}_k\|^2$), afin değişmez | $O(d^2)$ bellek, $O(d^3)$ çözüm | Büyük $d$ için aşırı maliyetli; eyer noktalarına çekilir |

<!--en:18679a90-->
| **Sönümlü Newton** | Armijo çizgi aramasıyla $\mathbf{x}_k + \alpha_k \mathbf{p}_k$ | $\nabla^2 f_k \succ \mathbf{0}$ iken küresel iniş; yerel kuadratik ($\alpha_k = 1$) | $O(d^2)$ bellek, $O(d^3)$ çözüm | $\mathbf{x}^\star$ uzağında hedefi aşmayı önler, yine $\nabla^2 f_k \succ \mathbf{0}$ gerektirir |

<!--en:052258c2-->
| **BFGS / L-BFGS** | $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$ çözen kerte-2 güncellemesi | Süperdoğrusal ($d$ boyutlu kuadratikte $d$ adım) | BFGS: $O(d^2)$; L-BFGS: $O(md)$ | Deterministik orta ölçekli uyum için standart; mini yığın gürültüsüne duyarlı |

<!--en:f6373c9a-->
| **Güven bölgesi** | $\min_{\|\mathbf{p}\| \le \Delta_k} m_k(\mathbf{p})$ $\iff$ $(\mathbf{B}_k + \tau\mathbf{I})\mathbf{p} = -\mathbf{g}_k$ | Negatif eğrilikli eyer noktalarından kaçar; yerel kuadratik | Adım başına alt problem çözümü | İkinci mertebe önkoşullayıcılarda spektral sönümlemeye ($\mathbf{B} + \tau\mathbf{I}$) esin kaynağı oldu |
