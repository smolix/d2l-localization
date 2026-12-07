<!--en:ebe0b943-->
# Yüzeyler ve Gradyan İnişi

<!--en:c74a46d7-->
Momentum, uyarlamalı önkoşullama veya öğrenme oranı çizelgelerindeki farklılıklarının altında tüm standart derin öğrenme optimize edicileri aynı temel işlemi yineler: kaybın gradyanını hesapla ve ters yönde adım at. Bu adım neden bazı amaç fonksiyonlarında hızla ilerlerken bazılarında kaplumbağa hızıyla sürünür ve öğrenme oranını bir eşiğin ötesine artırmak neden ani ıraksamaya yol açar?

<!--en:8d6f7d34-->
$d$ parametreli bir ağ, $d$ boyutlu $\mathbf{x}$ parametre vektörü üzerinde bir $f: \mathbb{R}^d \to \mathbb{R}$ deneysel riski tanımlar. Genelleme nihayetinde görülmemiş veriler üzerindeki beklenen riske bağlı olsa da (:numref:`subsec_empirical-risk-and-risk`), bir optimizasyon algoritmasının birincil görevi $f(\mathbf{x})$ deneysel amaç fonksiyonunu olabildiğince hızlı ve güvenilir biçimde azaltmaktır. Dışbükey olmayan optimizasyona ilişkin geleneksel anlatılar çoğu zaman kötü yerel minimumlara sıkışma tehlikesini vurgular. Oysa yüksek boyutlu sinir ağlarında eğitim dinamiğine başka iki geometrik özellik yön verir: **kötü koşulluluk** (farklı yönler arasında büyük eğrilik uyumsuzlukları) ve **eyer noktaları**.

<!--en:134ffc29-->
Bu bölümde önce eğrilik, en yüksek kararlı öğrenme oranı ve yineleme sayısı arasındaki tam ilişkiyi kurmak için kötü koşullu iki boyutlu bir karesel vadi üzerinde gradyan inişini inceleyeceğiz. Ardından yüksek boyutlu kayıp yüzeylerindeki kritik noktaları, eyer noktalarını ve platoları ele alacak, düzgün fonksiyonlar için genel iniş güvencesini ispatlayacak, öğrenme oranının yerel minimumlar arasından keskinliklerine göre nasıl seçim yaptığını (sinir ağı eğitimindeki *kararlılık sınırına* yol açarak) gösterecek ve kötü koşulluluğa bir çare olarak *önkoşullamayı* tanıtacağız.

<!--en:c523e94a-->
## Optimizasyon Yüzeyleri ve Koşul Sayısı

<!--en:85c9be8f-->
Dengesiz eğriliğin etkisini yalıtmak için iki boyutlu karesel amaç fonksiyonunu ele alalım:

<!--en:83fb3963-->
bu fonksiyonun tek minimumu orijinde yer alır. İkinci türev (eğrilik) yatay $x_1$ ekseni boyunca $\lambda_1 = 0.2$ ve dik $x_2$ ekseni boyunca $\lambda_2 = 4$ değerindedir; bu da dar bir vadi oluşturan uzamış eliptik eşyükselti kümeleri üretir.

<!--en:2efd081f-->
$\eta > 0$ öğrenme oranlı gradyan inişi yinelemeyi $\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f(\mathbf{x})$ kuralıyla günceller. $\nabla f(\mathbf{x}) = (0.2 x_1, 4 x_2)$ olduğundan iki koordinat birbirinden ayrışır ve her adımda çarpımsal olarak evrilir:

<!--en:4f80d4cf-->
Her koordinat $\eta$ üzerinde birbiriyle yarışan bir kısıt koyar:

<!--en:d505b673-->
* **Kararlılık tavanı (dik yön):** Dik $x_2$ koordinatı ancak ve ancak $|1 - 4\eta| < 1$ olduğunda büzülür; bu da $\eta < 0.5$ katı kararlılık tavanını dayatır.

<!--en:140eeafb-->
* **Yakınsama temposu (yatay yön):** Herhangi bir kararlı $\eta < 0.5$ adım büyüklüğü için yatay büzülme çarpanı $1 - 0.2\eta > 0.9$ koşulunu sağlar; yani her adım $x_1$ boyunca kalan hatanın $10\%$ kadarından daha azını giderir.

<!--en:949b3a7e-->
Sonraki bölümlerin her optimize ediciyi bire bir aynı yüzey üzerinde kıyaslayabilmesi için `f_valley` vadi amaç fonksiyonunu, `valley_grad` gradyanını, $(-5, -2)$ noktasından başlayan iki boyutlu `train_2d` yörünge çalıştırıcısını ve yalın gradyan inişi adımı `gd_2d` fonksiyonunu `d2l` içine kaydediyoruz.

<!--en:d2765e7d-->
Kararlılık tavanının hemen altındaki $\eta = 0.45$ değerinde dik çarpan $1 - 4(0.45) = -0.8$ olur; dolayısıyla $x_2$ büyüklükçe $20\%$ küçülürken her adımda vadi tabanını aşar ve işaret değiştirir. Bu sırada yatay çarpan $1 - 0.2(0.45) = 0.91$ olduğundan $(-5, -2)$ noktasından atılan $30$ adım sonrasında bile yatay koordinat $-5 \times 0.91^{30} \approx -0.3$ dolayında kalır.

<!--en:dd2480cb-->
$\eta$ değerini $(0, 0.5]$ aralığında taramak, toplam yakınsama süresinin (her iki koordinatı da orijine olan başlangıç uzaklıklarının $1\%$ komşuluğuna getirmek için gereken adım sayısıyla ölçülür) bu iki etmeni dengelemeye nasıl bağlı olduğunu gösterir:

<!--en:03ac74cf-->
En uygun adım büyüklüğü yatay ve dik çarpanların büyüklüklerini birbirine eşitler: $1 - 0.2\eta = -(1 - 4\eta)$ denkleminden $\eta^\star = 2 / 4.2 \approx 0.476$ elde edilir; bu noktada her iki çarpan da $0.905$ büyüklüğündedir ve $1\%$ düzeyine yakınsama $47$ adım sürer. Kararlılık eşiğinin yakınındaki keskin bakışımsızlığa dikkat edin: $\eta^\star$ değerinin biraz altına, $\eta = 0.45$ düzeyine inmek yalnızca iki ek adıma ($49$) mal olurken biraz üzerine, $\eta = 0.49$ düzeyine çıkmak adım sayısını iki katından fazlasına ($113$) çıkarır.

<!--en:33000aa0-->
Bu analiz simetrik $\mathbf{H} \succ \mathbf{0}$ Hesse matrisine sahip herhangi bir $d$ boyutlu pozitif tanımlı $f(\mathbf{x}) = \frac{1}{2} \mathbf{x}^\top \mathbf{H} \mathbf{x}$ karesel fonksiyonuna doğrudan genişler. $\mathbf{x} = \sum_{i=1}^d c_i \mathbf{v}_i$ vektörünü $\mathbf{H}$ matrisinin birim dik öztabanında açmak ($\mathbf{H}\mathbf{v}_i = \lambda_i \mathbf{v}_i$ ve $0 < \lambda_{\min} = \lambda_1 \le \cdots \le \lambda_d = \lambda_{\max}$ olmak üzere), gradyan inişi adımını her özvektör boyunca birbirinden ayrıştırır:

<!--en:0f957214-->
Kararlılık her $i$ için $|1 - \eta\lambda_i| < 1$ koşulunu gerektirir ve en büyük özdeğerle belirlenir:

<!--en:15c7183b-->
Bu tavana tabi olmak üzere en yatay $\mathbf{v}_1$ özvektörü boyunca kaydedilen ilerleme yalnızca **koşul sayısına** bağlıdır:

<!--en:521a64a5-->
$f$ amaç fonksiyonunu bir $c > 0$ sabitiyle yeniden ölçeklemek tüm özdeğerleri $c$ ile çarpar ve kararlı öğrenme oranını $c$ değerine bölerek yörüngeyi değişmez bırakır; boyutsuz $\kappa$ oranı yüzeyin içsel geometrik zorluğunu yakalar. Uç büzülme çarpanlarını $1 - \eta\lambda_{\min} = -(1 - \eta\lambda_{\max})$ biçiminde dengelemek, en uygun sabit öğrenme oranı $\eta^\star = 2 / (\lambda_{\min} + \lambda_{\max})$ ile en kötü durumda adım başına $(\kappa - 1)/(\kappa + 1) \approx 1 - 2/\kappa$ büzülme çarpanını verir (:numref:`subsec_mdl-quadratic-model`). Dolayısıyla hatayı $\epsilon$ çarpanı kadar azaltmak

<!--en:ee1ae004-->
adım gerektirir. Vadimiz üzerinde ($\kappa = 4 / 0.2 = 20$, $\epsilon = 0.01$) bu formül $10 \log 100 \approx 46$ adım öngörür ve yukarıda gözlemlenen $47$ adımla örtüşür. $t$ adım sayısı $\kappa$ ile doğrusal ölçeklendiğinden hiçbir skaler öğrenme oranı kötü koşulluluğun üstesinden gelemez; yakınsamayı hızlandırmak güncelleme yönünün kendisini değiştirmeyi gerektirir.

<!--en:7515d192-->
## Kritik Noktalar, Eyer Noktaları ve Platolar

<!--en:47e4b056-->
Dışbükey bir karesel çanağın aksine bir sinir ağı kayıp yüzeyi dışbükey değildir; $\nabla f(\mathbf{x}) = \mathbf{0}$ olan pek çok **kritik nokta** ve $\|\nabla f(\mathbf{x})\|$ normunun ihmal edilecek kadar küçüldüğü **platolar** barındırır. İki kez türevlenebilir bir $f: \mathbb{R}^d \to \mathbb{R}$ fonksiyonunun herhangi bir kritik noktasında $\mathbf{H} = \nabla^2 f(\mathbf{x})$ Hesse matrisinin özdeğerleri yerel geometriyi sınıflandırır:

<!--en:5c047447-->
* **Yerel minimum:** $d$ özdeğerin tamamı kesin pozitiftir ($\mathbf{H} \succ \mathbf{0}$).

<!--en:10bfbbf9-->
* **Yerel maksimum:** $d$ özdeğerin tamamı kesin negatiftir ($\mathbf{H} \prec \mathbf{0}$).

<!--en:c852b5d9-->
* **Eyer noktası:** $\mathbf{H}$ hem pozitif hem negatif özdeğerlere sahiptir; orijindeki $f(x, y) = x^2 - y^2$ örneğinde olduğu gibi (:numref:`fig_mdl-opt-saddle`) bazı özvektörler boyunca yukarı, bazıları boyunca aşağı doğru bükülür.

<!--en:4f246c5d-->
* **Dejenere kritik nokta:** $\mathbf{H}$ sıfır özdeğerlere sahiptir ve zıt işaretli özdeğer içermez; bu yüzden noktanın bir ekstremum ($x^4$ gibi) mu yoksa bir büküm noktası ($x^3$ gibi) mı olduğunu daha yüksek mertebeden türevler belirler.

<!--en:7b36a4b4-->
![$z=x^2-y^2$ eyer yüzeyinin, orijinden geçen iki kesitte (sağ) görüldüğü üzere $x$ boyunca bir minimumu ve $y$ boyunca bir maksimumu vardır (sol).](../img/mdl-opt-saddle.svg)

<!--en:a7df9d17-->
Yüksek boyutlarda eyer noktalarının sayısı yerel minimumlardan katbekat fazladır. Bir kritik noktanın yerel minimum olabilmesi için $d$ adet Hesse matrisi özdeğerinin her birinin pozitif olması gerekir; basit bir rastgele işaret sezgiseli altında $d$ özdeğerin tamamının pozitif olma olasılığı $2^{-d}$ düzeyindedir (rastgele matris kuramı da simetrik rastgele matrislerin özdeğerlerinin, temel kayıp çok düşene dek sıfırın iki yanına eşit bölündüğünü doğrular; bkz. Alıştırma :exref:`ex_optimization-intro-eigenvalues-symmetric-random-matrices`). Sinir ağları üzerindeki deneysel Hesse matrisi ölçümleri, yüksek kayıptaki kritik noktaların ezici çoğunlukla çok sayıda negatif özdeğerli eyer noktaları olduğunu ve negatif özdeğer oranının ancak düşük kayıp değerlerinde sıfıra yaklaştığını doğrular :cite:`Dauphin.Pascanu.Gulcehre.ea.2014`.

<!--en:7a9b13c5-->
En önemlisi, **katı eyer noktaları** (en az bir $\lambda < 0$ negatif özdeğere sahip kritik noktalar) gradyan inişini hapsedemez. Eğriliği $-\mu < 0$ olan aşağı bükümlü bir özvektör boyunca her gradyan adımı yer değiştirmeyi $(1 + \eta\mu) > 1$ çarpanıyla büyütür. Katı bir eyer noktasına yakınsayan ilklemelerin kararlı çokkatlısı sıfır ölçümlüdür; dolayısıyla rastgele bir ilklemeden başlayan gradyan inişi bir olasılıkla eyer noktasından kaçar :cite:`Lee.Simchowitz.Jordan.ea.2016`. Sırttan $\delta$ uzaklıkta başlayıp kararsız yön boyunca $1$ uzaklığına ulaşmak $\log(1/\delta)/\log(1 + \eta\mu) \approx \log(1/\delta)/(\eta\mu)$ adım sürer; bu süre $\delta$ cinsinden logaritmik, ancak $\mu$ negatif eğriliğiyle ters orantılıdır. Üstelik mini yığın gradyan gürültüsü $\delta = 0$ olduğunda bile yinelemeleri sırtın dışına etkin biçimde iter (Alıştırma :exref:`ex_optimization-intro-saddle-escape-time`).

<!--en:663c7e0f-->
![$x=4$ noktasından $f(x)=\tanh x$ fonksiyonunu en aza indirmek, hiçbir kritik nokta bulunmamasına karşın $f'(4) \approx 0.0013$ olan bir aktivasyon platosunda duraklar.](../img/mdl-opt-tanh-flat.svg)

<!--en:88102d7b-->
Buna karşılık **platolar**, aktivasyon türevleri doyuma ulaştığında herhangi bir kritik nokta olmaksızın ortaya çıkar: örneğin $x = 4$ noktasındaki $f(x) = \tanh(x)$ fonksiyonunda (:numref:`fig_mdl-opt-tanh-flat`) $f'(4) = 1 - \tanh^2(4) \approx 0.0013$ olduğundan $\eta = 1$ öğrenme oranlı gradyan inişi $x = 4$ noktasından $x = 2$ noktasına sürünerek ilerlemek için $370$ adım harcar. Derin ağlarda bu tür kaybolan gradyanlar (:numref:`sec_numerical_stability`) öncelikle mimari tasarımla ortadan kaldırılır: doyuma ulaşmayan aktivasyonlar (:numref:`subsec_activation-functions`), normalleştirme katmanları (:numref:`sec_batch_norm`) ve artık bağlantılar (:numref:`sec_resnet`) sayesinde optimize edici için temel zorluk olarak geriye kötü koşulluluk kalır.

<!--en:756fffb4-->
Bir sinir ağı kaybı küresel olarak dışbükey olmasa da (örneğin bir katmanın $d$ gizli birimini permütasyona uğratmak, ortalamaları daha yüksek kayıplı tek birimli bir ağa çöken özdeş kayıplı $d!$ farklı parametre vektörü üretir; Alıştırma :exref:`ex_optimization-intro-permutation-symmetric-minima`), herhangi bir yinelemenin çevresindeki yerel geometriyi Hesse matrisinin spektrumu yönetir. Derin ağların deneysel spektrumları, sıfır yakınında yoğunlaşan dev bir özdeğer yığınının yanında birkaç büyük pozitif aykırı özdeğer sergiler :cite:`Ghorbani.Krishnan.Xiao.2019`. **Keskinlik** $\lambda_{\max}$ olarak adlandırılan en büyük özdeğer kararlı öğrenme oranını sınırlarken yatay yığın $\eta\lambda_i \ll 1$ hızında ilerler ve yüksek boyutlarda dar vadi darboğazını yeniden üretir.

<!--en:9c9f1231-->
## İniş Güvencesi ve Minimumların Kararlılığı

<!--en:0e58b42f-->
Karesel olmayan bir amaç fonksiyonunda eğrilik noktadan noktaya değişir. Öyleyse $2/\lambda_{\max}$ kuralı neden adım büyüklüğü kararlılığını yönetmeye devam eder?

<!--en:70f552e9-->
Birinci mertebeden Taylor açılımı $f(\mathbf{x} + \boldsymbol{\epsilon}) \approx f(\mathbf{x}) + \boldsymbol{\epsilon}^\top \nabla f(\mathbf{x})$ ve Cauchy–Schwarz eşitsizliği uyarınca $-\nabla f(\mathbf{x})$ negatif gradyanı en dik yerel iniş yönüdür. Sonlu bir $\mathbf{x} - \eta \nabla f(\mathbf{x})$ adımının $f$ değerini gerçekten düşürdüğünü güvence altına almak için $f$ fonksiyonunun **$L$-düzgün** olduğunu, yani gradyanının $L$-Lipschitz sürekli olduğunu varsayalım (tek değişkende $|f'(y) - f'(x)| \le L|y - x|$ veya $|f''(x)| \le L$). Bir $\epsilon$ adımı boyunca eğim farkının integralini almak, $f$ fonksiyonunu yukarıdan $L$ eğrilikli teğet bir parabolle sınırlar:

<!--en:c89c9e7f-->
$\epsilon = -\eta f'(x)$ gradyan adımını (veya $\|\nabla^2 f(\mathbf{x})\|_2 \le L$ olmak üzere $d$ boyutta $\boldsymbol{\epsilon} = -\eta \nabla f(\mathbf{x})$ adımını; :numref:`subsec_mdl-gd-smoothness`) yerine koymak **iniş lemmasını** verir:

<!--en:19f11827-->
$0 < \eta < 2/L$ olduğu sürece her gradyan adımı kritik olmayan herhangi bir noktada $f$ değerini kesin biçimde düşürür; tek adımda en büyük güvenceli azalma olan $\|\nabla f(\mathbf{x})\|^2 / (2L)$ değeri $\eta = 1/L$ noktasında elde edilir.

<!--en:7e01987e-->
Şimdi bu bakış açısını tersine çevirelim: farklı eğriliklere sahip birden fazla yerel minimum barındıran bir kayıp yüzeyinde $\eta$ öğrenme oranını sabitleyelim. Eğriliği $\lambda = f''(x^\star) > 0$ olan herhangi bir $x^\star$ yerel minimumunun yakınında bir gradyan adımı küçük bir $x - x^\star$ yer değiştirmesini $1 - \eta\lambda$ ile çarpar. Sonuç olarak:

<!--en:71382c94-->
* $\lambda < 2/\eta$ ise $|1 - \eta\lambda| < 1$ olur ve minimum **doğrusal olarak kararlıdır** (yakındaki yinelemeleri kendine çeker).

<!--en:1720bba9-->
* $\lambda > 2/\eta$ ise $1 - \eta\lambda < -1$ olur ve minimum **kararsızdır** (tam olarak $x^\star$ üzerine düşmeyen her yinelemeyi iter).

<!--en:c2b5109c-->
Dolayısıyla $\eta$ öğrenme oranı yerel minimumları derinliklerine göre değil **keskinliklerine** göre süzer: gradyan inişi yalnızca keskinliği $\lambda_{\max} \le 2/\eta$ koşulunu sağlayan minimumlara yakınsayabilir. Bu seçimi :numref:`tab_gd-minima-factors` içinde özetlendiği üzere $x = 7.27$ yakınında derin ve daha keskin bir minimuma ($f'' \approx 1.81$), $x = -1.83$ yakınında ise daha sığ ve daha düz bir minimuma ($f'' \approx 0.98$) sahip $f(x) = x\cos(0.15\pi x)$ fonksiyonu üzerinde doğrudan gözlemleyebiliriz.

<!--en:83c657aa-->
:Fonksiyon $f(x) = x \cos(0.15\pi x)$ için iki minimumdaki yerel $f''$ eğriliği ve adım başına $1 - \eta f''$ yer değiştirme çarpanı.

<!--en:ead7e82f-->
| Minimum | Eğrilik $f''$ | $\eta = 0.5$ için çarpan | $\eta = 2$ için çarpan |

<!--en:3b521c87-->
| Derin ($x = 7.27$) | $1.81$ | $0.09$ (kararlı) | $-2.62$ (kararsız) |

<!--en:2bedc04a-->
| Sığ ($x = -1.83$) | $0.98$ | $0.51$ (kararlı) | $-0.96$ (kararlı) |

<!--en:e8267423-->
Önce tek boyutlu gradyan inişi çalıştırıcısı `gd` fonksiyonunu ve yörünge çizici `show_trace` fonksiyonunu tanımlıyoruz:

<!--en:23790a13-->
Ardından birinci türevi `f_cos_grad` ve ikinci türevi `f_cos_hess` ile birlikte $f(x) = x\cos(0.15\pi x)$ fonksiyonunu tanımlıyoruz:

<!--en:daa4da53-->
İki yerel minimumda `f_cos_hess` değerini hesaplayıp $x = 10$ noktasından $\eta \in \{0.5, 2\}$ oranlarında `gd` çalıştırmak, $2/\eta$ kararlılık tavanının derin keskin minimum ile sığ düz minimum arasında nasıl seçim yaptığını gösterir:

<!--en:65595e50-->
$x = 10$ noktasından başlayan $\eta = 0.5$ ($2/\eta = 4 > 1.81$) çalıştırması hızla $x = 7.269$ noktasındaki derin minimuma yakınsar. $\eta = 2$ ($2/\eta = 1 < 1.81$) değerinde ise derin minimum kararsızdır ($1 - \eta f'' = -2.62$) ve yineleme bunun yerine $f'' = 0.98 < 2/\eta$ koşulunun sağlandığı $x = -1.83$ yakınındaki daha düz minimuma yerleşir.

<!--en:bcc1ee4c-->
## Kararlılık Sınırı

<!--en:6f3a90a7-->
Sinir ağı eğitiminde $\lambda_{\max}$ keskinliği ile $2/\eta$ kararlılık limiti arasındaki ilişki dinamik hale gelir. :citet:`Cohen.Kaur.Li.ea.2021`, tam yığın gradyan inişi altında $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t))$ Hesse matrisi keskinliğinin kayıp düştükçe düzenli biçimde arttığını (**aşamalı keskinleşme**) ve sonunda $2/\eta$ kararlılık eşiğine ulaştığını gösterdi. Iraksamak yerine keskinlik eğitimin geri kalanında $2/\eta$ yakınında gezinirken kayıp monoton olmayan biçimde düşmeyi sürdürür. Bu çalışma rejimi **kararlılık sınırı** olarak bilinir.

<!--en:98db8fe3-->
Bu olguyu $[-2, 2]$ aralığında $y = \sin(3x)$ eğrisinin $16$ noktasına uyum sağlayan 25 parametreli, tek gizli katmanlı bir $\tanh$ ağı üzerinde doğrudan ölçebiliriz. $d = 25$ olduğundan $\eta = 0.4$ ($2/\eta = 5$) ve $\eta = 0.25$ ($2/\eta = 8$) değerleri için $10$ rastgele ilkleme boyunca her $500$ adımda bir tam $25 \times 25$ Hesse matrisini ve en büyük özdeğeri $\lambda_{\max}$ büyüklüğünü hesaplayabiliriz.

<!--en:0dbea375-->
On ortak `P0` ilklemesinden $\eta = 0.4$ ($2/\eta = 5$) ve $\eta = 0.25$ ($2/\eta = 8$) değerlerinde `gd_sharpness` çalıştırmak başlangıç ve son keskinliği, son kaybı ve kaybın yükseldiği geç adımların oranını tablolaştırır:

<!--en:476ad81c-->
Kararlılık eşiğiyle normalleştirilmiş $\lambda_{\max} / (2/\eta)$ keskinliğini $20{,}000$ adımın tamamı boyunca çizdirmek, her iki öğrenme oranında da keskinliğin $1$ değerindeki kararlılık sınırına doğru yükseldiğini gösterir:

<!--en:3e5078ba-->
Bire bir aynı ilklemelerden başlayan normalleştirilmiş $\lambda_{\max} / (2/\eta)$ keskinliği $1$ düzeyine tırmanır ve orada düzleşir: $\eta = 0.4$ çalıştırmaları $\lambda_{\max} \approx 5.0$ keskinliğinde dururken $\eta = 0.25$ çalıştırmalarının çoğu $\lambda_{\max} \approx 8.0$ düzeyine tırmanır. Her çalıştırma oraya ulaşmaz: $\eta = 0.25$ değerinde birkaç başlangıç noktası keskinlik $8$ düzeyine varmadan önce veriye uyum sağlar, eşiğin hemen altında kalır ve neredeyse hiç yükselen adım olmadan iner. $2/\eta$ eşiğindeki çalıştırmalarda ise yineleme en keskin özvektör boyunca salınırken ($1 - \eta\lambda_{\max} \approx -1$) kalan $24$ daha yatay yön boyunca inmeyi sürdürdüğünden kayıp tipik olarak adımların kabaca $50\%$ kadarında yükselir. $\lambda_{\max}$ anlık olarak $2/\eta$ değerini aştığında en keskin özvektör boyunca büyüyen salınım kaybın üçüncü mertebeden türevleriyle eşleşerek daha düz bölgelere doğru geri çağırıcı bir sürüklenme doğurur ve $\lambda_{\max}$ değerini $2/\eta$ düzeyinde kararlı kılar :cite:`Damian.Nichani.Lee.2023`. Bu kendi kendini kararlılaştırma mekanizması, eğitimin başında $\eta$ oranını kademeli olarak artırmanın (*öğrenme oranı ısınması*, :numref:`sec_scheduler`) ağı neden tepe öğrenme oranına dayanabilecek kadar düz bir bölgeye yönlendirdiğini de açıklar :cite:`Kalra.Barkeshli.2024`.

<!--en:d08779fa-->
Bu deneyde tam yığın gradyan inişi kullanıldı; oysa bölümün geri kalanında eğitim momentum, Adam ve mini yığınlarla yürütülür. Kararlılık sınırı her birinde farklı bir eşikle olmak üzere üç yöntem altında da varlığını korur. $\beta$ katsayılı ağır top momentumu (:numref:`sec_momentum`) kararlılık limitini $\eta\lambda_{\max} < 2$ değerinden $\eta\lambda_{\max} < 2(1 + \beta)$ değerine yükseltir ve keskinlik buna uygun biçimde $2(1 + \beta)/\eta$ düzeyine yerleşir :cite:`Cohen.Kaur.Li.ea.2021`. Adam (:numref:`sec_adam`) adımın her koordinatını kendi gradyan ölçeğine böldüğünden yerleşen büyüklük aynı yeniden ölçekleme sonrasındaki Hesse matrisi keskinliği, yani *önkoşullanmış keskinliktir*. Adam'ın olağan $\beta_1 = 0.9$ momentum katsayısıyla eşiği yaklaşık $38/\eta$ olur :cite:`Cohen.Ghorbani.Krishnan.ea.2022`. Mini yığın gradyanlarıyla keskinlik $2/\eta$ değerinin altında yükselmeyi bırakır ve yığın ne kadar küçükse o kadar erken durur. Her durumda daha büyük bir öğrenme oranı keskinlik üzerinde daha alçak bir tavan anlamına gelir; dolayısıyla ısınma argümanı bundan sonra kullanacağımız optimize edicilere de taşınır.

<!--en:e8d4eee5-->
## Newton Yöntemi ve Önkoşullama

<!--en:ec1d3e77-->
### İkinci Mertebeden Adımlar ve Newton Yöntemi

<!--en:f517e9d9-->
Gradyan inişi :eqref:`eq_opt-intro-valley` vadisinde neden zorlanır? $(-5, -2)$ noktasında $(1, 8)$ negatif gradyanı $(0, 0)$ orijinine değil, neredeyse doğrudan dik duvarın karşısına işaret eder. Dik $x_2$ koordinatı vadi tabanına tek adımda ulaşmak için $\eta = 1/4 = 0.25$ değerine ihtiyaç duyarken yatay $x_1$ koordinatı $\eta = 1/0.2 = 5$ değerini gerektirir.

<!--en:1e595d30-->
**Newton yöntemi**, $\mathbf{x}$ çevresindeki ikinci mertebeden Taylor yaklaşıklamasını en aza indirerek her yöne kendi yerel eğriliğinin tersini sağlar:

<!--en:d6c8fd3b-->
$\boldsymbol{\epsilon}$ değişkenine göre gradyanı sıfıra eşitlemek Newton güncellemesini verir:

<!--en:cd95b0ad-->
Pozitif tanımlı herhangi bir karesel fonksiyonda ikinci mertebeden açılım tamdır ve tek bir Newton adımı $\kappa$ koşul sayısından bağımsız olarak minimuma ulaşır. Genel bir düzgün fonksiyonun düzenli bir yerel minimumunun yakınında Newton yöntemi her adımda doğru basamak sayısını ikiye katlayarak *karesel yakınsama* elde eder (:numref:`sec_mdl-curvature-methods`).

<!--en:3d9d55e9-->
Bu hızlı yerel yakınsamaya karşın tam Newton adımları derin sinir ağları için üç nedenden ötürü uygulanabilir değildir:

<!--en:938d161e-->
1. **Hesaplama maliyeti:** $d \times d$ boyutlu Hesse matrisini ($d = 10^9$ için $10^{18}$ eleman) saklamaktan kaçınmak amacıyla Hesse matrisi-vektör çarpımları (:numref:`subsec_mdl-hvp`) kullanılsa bile $\mathbf{H}\boldsymbol{\epsilon} = -\nabla f(\mathbf{x})$ sistemini yinelemeli olarak çözmek parametre güncellemesi başına onlarca geri yayılım geçişi gerektirir.

<!--en:cde0ae3e-->
2. **Negatif eğrilik:** $\mathbf{H}$ tüm kritik noktalar üzerinde simetrik etki ettiğinden, sönümleme veya mutlak spektrum izdüşümleriyle değiştirilmediği sürece negatif özdeğerler adım yönünü tersine çevirir ve yinelemeleri eyer noktalarına veya yerel maksimumlara doğru yokuş yukarı sürer (:numref:`subsec_mdl-why-not-newton`).

<!--en:328b7123-->
3. **Mini yığın gürültüsüne duyarlılık:** Sıfır yakınındaki gürültülü eğrilik tahminlerinin tersini almak örnekleme gürültüsünü yıkıcı biçimde büyütür.

<!--en:f2476681-->
### Köşegen Önkoşullama

<!--en:7ade00dd-->
Uygulamadaki derin öğrenme optimize edicileri tam Hesse matrisinin tersini almak yerine ikinci mertebeden yöntemlerin hesaplanabilir özünü korur: her koordinatı (veya katman matrisini) kendi eğriliğinin ucuz bir tahminiyle yeniden ölçeklemek. Genel olarak $\mathbf{x} \leftarrow \mathbf{x} - \eta \mathbf{P}^{-1} \nabla f(\mathbf{x})$ biçimindeki her güncellemeye **önkoşullanmış gradyan inişi** denir; buradaki $\mathbf{P}$ **önkoşullayıcısı**, $\mathbf{P}^{-1/2}\mathbf{H}\mathbf{P}^{-1/2}$ matrisinin etkin koşul sayısını düşürür.

<!--en:024afb21-->
En yalın seçim, gradyanın her koordinatını kendi ikinci türevine bölen $\mathbf{P} = \operatorname{diag}(\mathbf{H})$ **köşegen önkoşullayıcısıdır**:

<!--en:cecab97c-->
$\operatorname{diag}(\mathbf{H}) = (0.2, 4)$ olan eksenlerle hizalı vadide :eqref:`eq_gd-diag-precond` ile verilen güncelleme her adımda her iki koordinatı da aynı $1 - \eta$ çarpanıyla büzerek etkin koşul sayısını $\kappa = 20$ değerinden $1$ değerine indirir. $\eta = 0.5$ seçildiğinde her iki koordinat da $47$ adım yerine yalnızca $7$ adımda ($0.5^7 \approx 0.0078$) başlangıç değerlerinin $1\%$ altına iner:

<!--en:1cc82bdf-->
Derin ağlarda ne $\operatorname{diag}(\mathbf{H})$ bize doğrudan verilir ne de asal eğrilik yönleri koordinat eksenleriyle hizalıdır (vadiyi $45^\circ$ döndürmek $\mathbf{H}$ matrisinin köşegen elemanlarını birbirine eşitler ve köşegen önkoşullamayı etkisiz kılar; Alıştırma :exref:`ex_gd-diagonal-preconditioning`). Sonraki bölümler her iki kısıtı da ele alır: Adam (:numref:`sec_adam`) koordinat bazlı ölçekleri gradyan karelerinden çevrim içi tahmin ederken Momentum (:numref:`sec_momentum`) ve Muon (:numref:`sec_muon`) eksenlerle hizalı olmayan yönler boyunca ilerlemeyi hızlandırır. Ancak daha önce tam gradyanlar yerine gürültülü mini yığın tahminleri konulduğunda ne olduğuna bakacağız (:numref:`sec_sgd`).

<!--en:30ac03ff-->
## Özet

<!--en:ec32a070-->
Hesse matrisi özdeğerleri $\lambda_{\min} \le \cdots \le \lambda_{\max}$ olan pozitif tanımlı bir karesel fonksiyonda gradyan inişi ancak ve ancak $\eta < 2/\lambda_{\max}$ iken kararlıdır ve en uygun sabit adım büyüklüğü $\eta^\star = 2/(\lambda_{\min} + \lambda_{\max})$ değerinde $\epsilon$ göreli doğruluğuna ulaşmak, $\kappa = \lambda_{\max}/\lambda_{\min}$ koşul sayısı olmak üzere $t \approx (\kappa/2)\log(1/\epsilon)$ adım gerektirir. Yüksek boyutlu dışbükey olmayan yüzeylerde yüksek kayıptaki kritik noktalar ağırlıklı olarak gradyan inişinin negatif eğrilikli özvektörler boyunca kaçtığı katı eyer noktalarıdır; aktivasyon platoları ise modern aktivasyonlar, normalleştirme katmanları ve artık bağlantılarla büyük ölçüde önlenir. Herhangi bir $L$-düzgün amaç fonksiyonu için iniş lemması $0 < \eta < 2/L$ olduğunda monoton azalmayı güvence altına alır; tersine sabit bir $\eta$ öğrenme oranı $2/\eta$ değerinden daha keskin her minimumu kararsızlaştırır ve tam yığın sinir ağı eğitimi $\lambda_{\max}$ bu $2/\eta$ *kararlılık sınırı* yakınında gezinene dek aşamalı olarak keskinleşir. Gradyanı bir eğrilik önkoşullayıcısıyla yeniden ölçeklemek etkin koşul sayısını düşürür ve köşegen önkoşullama $O(d)$ bellekte eksenlerle hizalı kötü koşulluluğu ortadan kaldırarak :numref:`sec_adam` içindeki uyarlamalı koordinat bazlı yöntemleri motive eder.

<!--en:2294243a-->
## Alıştırmalar

<!--en:66808e51-->
1. [code] **Eyer noktasından kaçış süresi.** $\mu > 0$ (aşağı yönlü eğrilik $2\mu$) olan $f(x, y) = x^2 - \mu y^2$ eyer yüzeyini ele alın ve $\eta$ öğrenme oranlı gradyan inişini $(1, \delta)$ noktasından başlatın.
    1. Küçük $\eta\mu$ değerleri için $|y| \geq 1$ olana dek geçen adım sayısının yaklaşık $\log(1/\delta)/(2\eta\mu)$ olduğunu gösterin. Bu tahmini $\delta = 10^{-2}$ ve $\eta = 0.1$ değerlerinde $\mu \in \{1, 0.01\}$ için sayısal olarak doğrulayın ve sonucu $2\mu$ eğrilikli pozitif eğrilikli bir koordinatı $\delta$ çarpanı kadar küçültmek için gereken adım sayısıyla karşılaştırın.
    1. $\mu = 1$ ve $\delta = 0$ seçin, her gradyan hesaplamasına $\sigma \in \{10^{-3}, 10^{-1}\}$ standart sapmalı sıfır ortalamalı Gauss gürültüsü ekleyin ve kaçış süresini ölçün. Bulgularınızı :numref:`subsec_opt-intro-saddles` içindeki sıfır ölçümlü kararlı çokkatlı sonucuyla uzlaştırın.
   :exlabel:`ex_optimization-intro-saddle-escape-time`

<!--en:c64c26be-->
1. [code] **Öğrenme oranı ve keskinlik.** İki katmanlı skaler bir doğrusal ağ $1$ girdisi üzerinde $\ell(a, b) = \frac{1}{2}(ab - 1)^2$ karesel kaybıyla $ab$ tahminini üretir; dolayısıyla $ab = 1$ hiperbolü üzerindeki her nokta küresel bir minimize edicidir.
    1. $ab = 1$ üzerindeki bir $(a, b)$ minimize edicisinde Hesse matrisinin en büyük özdeğerinin $\lambda_{\max} = a^2 + b^2$ olduğunu gösterin. Hangi minimize ediciler en düzdür?
    1. $(a, b) = (4, 0.1)$ noktasından $\eta \in \{0.05, 0.1, 0.15, 0.2\}$ oranlarında $200$ gradyan inişi adımı çalıştırın ve son $\lambda_{\max}$ keskinliğini $2/\eta$ kararlılık eşiğiyle karşılaştırın.
   :exlabel:`ex_optimization-intro-learning-rate-sharpness`

<!--en:c83dc797-->
1. **Permütasyon simetrik minimumlar ve dışbükey olmama.** ● $\boldsymbol{\theta}^\star$, hiçbir iki gizli birimin özdeş gelen ağırlıkları paylaşmadığı $d \ge 2$ gizli birimli tek gizli katmanlı bir MLP'nin yerel minimumu olsun.
    1. Gizli birimleri permütasyona uğratmanın özdeş kayıplı $d!$ farklı parametre vektörü verdiğini gösterin ve kayıp dışbükey olsaydı bunların ortalamasının da tek gizli birimli bir ağa eşdeğer küresel bir minimize edici olacağını ispatlayın.
    1. Bir $\tanh$ aktivasyonu için her gizli birimin işaret çevirme simetrisini belirleyin ve ortaya çıkan eşdeğer minimum sayısını ifade edin.
   :exlabel:`ex_optimization-intro-permutation-symmetric-minima`

<!--en:6a1d80b4-->
1. **Simetrik rastgele matrislerin özdeğerleri.** ● $\mathbf{M}$, bağımsız $M_{ij} = M_{ji}$ ($i \le j$) elemanları $p_{ij}(x) = p_{ij}(-x)$ simetrik dağılımlarından çekilen $k \times k$ boyutlu simetrik bir rastgele matris olsun :cite:`Wigner.1958`.
    1. $\mathbf{M}$ matrisinin tekdüze seçilen bir $\lambda$ özdeğerinin $P(\lambda > 0) = P(\lambda < 0)$ eşitliğini sağladığını ispatlayın ve $[-2\sigma, 2\sigma]$ üzerindeki Wigner yarım çember yasasını kullanarak büyük boyutlu tek bir $\mathbf{M}/\sqrt{k}$ gerçekleşmesindeki negatif özdeğerlerin limit oranını belirtin.
    1. $M_{ii} \sim \mathcal{N}(0, 1)$ ve $M_{12} \sim \mathcal{N}(0, 1/2)$ olmak üzere $k = 2$ için her iki özdeğerin de pozitif olma olasılığını tam olarak hesaplayın ve bağımsız yazı tura tahmini olan $2^{-2}$ ile karşılaştırın.
   :exlabel:`ex_optimization-intro-eigenvalues-symmetric-random-matrices`

<!--en:aa3677ed-->
1. **Çok adım boyunca iniş güvencesi.** $f$ fonksiyonu $L$-düzgün ve alttan $f^\star$ ile sınırlı olsun; $\mathbf{x}_0$ noktasından $\eta = 1/L$ oranında gradyan inişi çalıştırın.
    1. $\min_{0 \le t < T} \|\nabla f(\mathbf{x}_t)\|^2 \le 2L\,(f(\mathbf{x}_0) - f^\star)/T$ olduğunu göstermek için :eqref:`gd-guarantee` bağıntısını $T$ adım üzerinden toplayın. Bu sınır dışbükeylik gerektirir mi?
    1. $(-5, -2)$ noktasından başlayan vadide $T = 100$ adım sonunda bu üst sınırı yinelemenin ulaştığı gerçek gradyan norm karesiyle karşılaştırın.
   :exlabel:`ex_gd-guarantee-long-run`

<!--en:12e58a20-->
1. [code] **Erişimdeki minimumlar ve sınırın altında çalışma.**
    1. $(-20, 30)$ aralığında $f(x) = x\cos(0.15\pi x)$ fonksiyonunun dört yerel minimumunu bulun, her birinde $f''$ eğriliğini ve $2/f''$ kararlılık eşiğini hesaplayın ve her minimumdan $0.01$ uzağa ilklenen gradyan inişini kendi eşiğinin $0.9\times$ ve $1.1\times$ katlarında sınayın.
       :exlabel:`ex_gd-minima-within-reach`
    1. :numref:`subsec_gd-edge-of-stability` içindeki 25 parametreli ağ üzerinde çalıştırmadan önce `gd_sharpness(0.5, P0)` çıktısının son keskinliğini öngörün; ardından $\eta = 0.1$ değerini $50{,}000$ adım boyunca ($2/\eta = 20$) sınayın ve $2/\eta$ eşiğine ulaşmadan önce veriye uyum sağlayan çalıştırmaların neden monoton kaldığını (`rising = 0%`) açıklayın.
       :exlabel:`ex_gd-below-the-edge`

<!--en:aca2846c-->
1. [code] **Döndürme altında köşegen önkoşullama ve Newton yakınsama mertebesi.** ●
    1. $\mathbf{H}_\theta = \mathbf{R}_\theta \operatorname{diag}(0.2, 4)\mathbf{R}_\theta^\top$ aracılığıyla vadiyi $\theta$ açısı kadar döndürün. Köşegen önkoşullanmış $\mathbf{D}^{-1/2}\mathbf{H}_\theta\mathbf{D}^{-1/2}$ Hesse matrisinin ($\mathbf{D} = \operatorname{diag}(\mathbf{H}_\theta)$ olmak üzere) koşul sayısını $\theta$ değişkeninin fonksiyonu olarak hesaplayın ve $\theta = 45^\circ$ değerinde köşegen önkoşullamanın $\kappa = 20$ koşul sayısını koruyan skaler bir öğrenme oranı değişikliğine indirgendiğini sayısal olarak doğrulayın.
       :exlabel:`ex_gd-diagonal-preconditioning`
    1. $x_0 = 10$ noktasından $f(x) = \cosh(0.5x)$ üzerinde tek boyutlu $x_{t+1} = x_t - f'(x_t)/f''(x_t)$ Newton yöntemini çalıştırın, $0$ yakınında $|x_{t+1}| \approx C|x_t|^p$ içindeki yerel $p$ yakınsama mertebesini tahmin edin ve $x - 2\tanh(0.5x)$ ifadesinin Taylor açılımından $p = 3$ sonucunu türetin.
       :exlabel:`ex_gd-newton-order`

<!--en:29170301-->
[Tartışmalar](https://d2l.discourse.group/t/351)

<!--en:4001df12-->
Yüzeyler ve gradyan inişi<br>**kötü koşullu vadiler · koşul sayısı κ · eyer noktaları ve platolar · iniş lemması · kararlılık sınırı · önkoşullama**

<!--en:95a80165-->
::: {.slide title="Gradyan İnişi Neden Sürünür veya Aniden Iraksar?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:b528e02e-->
- **Deneysel risk minimizasyonu:** Yüksek boyutlarda ($d \gg 10^6$) $\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f(\mathbf{x})$ güncellemesine kötü yerel minimumlar değil, üç geometrik özellik yön verir:

<!--en:173f3909-->
- **1. Kötü koşulluluk ($\kappa = \lambda_{\max}/\lambda_{\min} \gg 1$):** Büyük eğrilik oranları kararlı adım büyüklüğünü $\eta < 2/\lambda_{\max}$ ile sınırlar ve yatay yönleri aç bırakır.

<!--en:47e0f47f-->
- **2. Yüksek boyutlu eyer noktaları ve aşamalı keskinleşme:** Yüksek kayıptaki kritik noktalar ezici çoğunlukla eyer noktasıdır ve $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t))$ keskinliği dinamik olarak tırmanıp $2/\eta$ düzeyinde durur.

<!--en:79117233-->
::: {.slide title="Karesel Vadi: 0.2 ve 4.0 Eğrilikleri"}

<!--en:805524a0-->
[Karesel Model]{.kicker}

<!--en:0c66987e-->
$\nabla f(\mathbf{x}) = (0.2x_1, 4x_2)$ gradyanına ve $\lambda_1 = 0.2, \lambda_2 = 4.0$ eğriliklerine sahip eksenlerle hizalı $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ vadisini ele alalım:

<!--en:91bab1ba-->
- **Ayrışmış çarpımsal güncellemeler:**
  $$x_i \leftarrow (1 - \lambda_i \eta)\, x_i$$

<!--en:35a21bd3-->
- **Kararlılık tavanı ($x_2$, $\lambda_2 = 4$):** $|1 - 4\eta| < 1$ büzülmesi **$\eta < 0.5$** koşulunu gerektirir.

<!--en:ce115c2a-->
- **Yakınsama temposu ($x_1$, $\lambda_1 = 0.2$):** Kararlı her $\eta < 0.5$ için yatay çarpan $1 - 0.2\eta > 0.9$ olur ve adım başına $x_1$ hatasının $<10\%$ kadarını giderir.

<!--en:bec8f0c0-->
::: {.slide title="η = 0.45 Dinamiği: Dik Salınım ve Yatay Sürünme"}

<!--en:06892055-->
[Vadi Yörüngesi]{.kicker}

<!--en:3558836f-->
- $\eta = 0.45$ değerinde ($2/\lambda_2 = 0.5$ kararlılık tavanının hemen altında) iki koordinat $(-5, -2)$ noktasından çok farklı hızlarda evrilir:
  - **Dik duvar ($x_2$):** $1 - 4(0.45) = -0.80$ çarpanı her adımda işaret değiştirir ve adım başına $20\%$ küçülürken vadi tabanını aşar.
  - **Yatay taban ($x_1$):** $1 - 0.2(0.45) = 0.91$ çarpanı işaret değiştirmeden monoton sürünür; $30$ adım sonra $x_1 \approx -5 \times 0.91^{30} \approx -0.30$ olur.

<!--en:231a1261-->
- $(-5, -2)$ noktasındaki $(1, 8)$ negatif gradyanı orijine değil, neredeyse doğrudan dik duvarın karşısına yönelir.

<!--en:cddce95a-->
::: {.slide title="Her İki Ekseni Dengeleme: En Uygun Adım Büyüklüğü η* = 0.476"}

<!--en:9a07be39-->
[Adım Büyüklüğü Taraması]{.kicker}

<!--en:e9e5fc20-->
- Yakınsama *her iki* koordinatın da başlangıç uzaklıklarının $1\%$ altına inmesini gerektirir:
  $$1 - \lambda_1 \eta^\star = -(1 - \lambda_2 \eta^\star)$$

<!--en:9dcbfe02-->
- Denklem çözüldüğünde $\eta^\star = \frac{2}{\lambda_1 + \lambda_2} = \frac{2}{4.2} \approx 0.476$ bulunur; bu noktada her iki çarpan da $0.905$ büyüklüğündedir ve **$47$ adımda** $1\%$ düzeyine ulaşır.

<!--en:520e0613-->
- **$\eta^\star$ üzerindeki keskin uçurum:** Biraz altına, $\eta = 0.45$ düzeyine inmek yalnızca $2$ ek adıma ($49$) mal olurken biraz üzerine, $\eta = 0.49$ düzeyine çıkmak adım sayısını iki katından fazlasına ($113$ adım) çıkarır.

<!--en:9c5f5f8e-->
::: {.slide title="Genel Karesel Fonksiyonlar ve κ Koşul Sayısı"}

<!--en:369fb24d-->
[Öztaban Analizi]{.kicker}

<!--en:018a23dd-->
- **Ayrışmış özmodlar:** Özdeğerleri $0 < \lambda_{\min} \le \cdots \le \lambda_{\max}$ olan $f(\mathbf{x}) = \frac{1}{2}\mathbf{x}^\top \mathbf{H}\mathbf{x}$ için her $\mathbf{v}_i$ özvektörü bağımsız olarak $(1 - \eta\lambda_i)^t$ çarpanıyla büzülür.

<!--en:64bd6682-->
- **Küresel kararlılık tavanı:** Her modun büzülmesi $|1 - \eta\lambda_i| < 1$ koşulunu gerektirir ve sınırı en keskin mod belirler: **$\eta < 2/\lambda_{\max}$**.

<!--en:b546660e-->
- **$\kappa = \lambda_{\max}/\lambda_{\min}$ koşul sayısı:** $\eta^\star = \frac{2}{\lambda_{\min} + \lambda_{\max}}$ noktasında en kötü durum büzülmesi $\frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$ olur ve **$t \approx \frac{\kappa}{2}\ln\frac{1}{\epsilon}$** adım gerektirir.

<!--en:3ba3d9ca-->
::: {.slide title="Kritik Noktalar: Yüksek d Boyutunda Neden Eyer Noktaları Baskındır?"}

<!--en:a864f85b-->
[Dışbükey Olmayan Geometri]{.kicker}

<!--en:de5f0258-->
Herhangi bir kritik noktada ($\nabla f(\mathbf{x}) = \mathbf{0}$), $\mathbf{H} = \nabla^2 f(\mathbf{x})$ Hesse matrisinin özdeğerleri yerel geometriyi sınıflandırır:

<!--en:7cd7cdfc-->
- **Yerel minimum ($\mathbf{H} \succ \mathbf{0}$):** $d$ özdeğerin tamamı kesin pozitiftir.

<!--en:bbb81a1a-->
- **Yerel maksimum ($\mathbf{H} \prec \mathbf{0}$):** $d$ özdeğerin tamamı kesin negatiftir.

<!--en:99b4182e-->
- **Eyer noktası:** Hem pozitif hem negatif özdeğerler bulunur (örneğin $z = x^2 - y^2$).

<!--en:694c6396-->
- **Yüksek kayıplı minimumların kombinatoryal nadirliği:** Yüksek kayıpta özdeğer işaretleri sıfır çevresinde kabaca simetrik davranıyorsa $d$ özdeğerin tamamının pozitif olma olasılığı $\sim 2^{-d}$ olur; bu yüzden yüksek kayıplı kritik noktalar ezici çoğunlukla **eyer noktalarıdır**.

<!--en:7d69cbdc-->
::: {.slide title="Katı Eyer Noktaları Gradyan İnişini Neden Hapsedemez?"}

<!--en:2254ea91-->
[Eyer Noktalarından Kaçış]{.kicker}

<!--en:51809a55-->
- **Kararsız modlar boyunca üstel itme:** $\lambda = -\mu < 0$ negatif özdeğerli katı bir eyer noktasında her gradyan adımı herhangi bir $c_t$ yer değiştirmesini büyütür:
  $$c_{t+1} = (1 + \eta\mu)\, c_t$$

<!--en:f614500b-->
- **Sıfır ölçümlü kararlı çokkatlı:** Rastgele ilklemeler $1$ olasılıkla sıfırdan farklı kararsız izdüşümlere sahiptir (Lee vd., 2016).

<!--en:70cc3e66-->
- **Logaritmik kaçış süresi:** $\delta > 0$ başlangıç sapmasından $1$ uzaklığına kaçmak yalnızca $t \approx \frac{\ln(1/\delta)}{\eta\mu}$ adım sürer; üstelik mini yığın gürültüsü $\delta = 0$ olsa bile yinelemeleri sırttan dışarı iter.

<!--en:600960cb-->
::: {.slide title="Aktivasyon Platoları ve Aykırı-Yığın Hesse Spektrumları"}

<!--en:74fc93cd-->
[Platolar ve Sinir Ağı Spektrumları]{.kicker}

<!--en:53449900-->
- **Aktivasyon platoları:** Doyuma ulaşan doğrusal olmayan dönüşümler hiçbir kritik nokta olmadan geniş düz bölgeler yaratır: $x = 4$ noktasındaki $f(x) = \tanh(x)$ üzerinde $f'(4) = 1 - \tanh^2(4) \approx 0.0013$ olduğundan $\eta = 1$ oranlı gradyan inişi $x = 4$ değerinden $x = 2$ değerine sürünmek için bile $370$ adım harcar.

<!--en:a5a6c253-->
- **Mimari çözüm:** Modern ağlar ReLU/GELU aktivasyonları, LayerNorm/BatchNorm ve artık bağlantılar aracılığıyla doyum platolarını ortadan kaldırır.

<!--en:b5f2df5e-->
- **Deneysel Hesse spektrumu:** Geriye şiddetli **kötü koşulluluk** kalır: sıfır yakınında dev bir özdeğer yığını ve maksimumu (**keskinlik** $\lambda_{\max}$) $\eta < 2/\lambda_{\max}$ sınırını koyan birkaç büyük pozitif aykırı değer.

<!--en:2567003f-->
::: {.slide title="L-Düzgünlük ve İniş Lemması"}

<!--en:93d69e5c-->
[Karesel Olmayan Güvenceler]{.kicker}

<!--en:b83f2c8f-->
- **Karesel üst sınır ($L$-düzgünlük):** Her yerde $\|\nabla^2 f(\mathbf{x})\|_2 \le L$ ise $f(\mathbf{x}+\boldsymbol{\epsilon}) \le f(\mathbf{x}) + \boldsymbol{\epsilon}^\top\nabla f(\mathbf{x}) + \frac{L}{2}\|\boldsymbol{\epsilon}\|^2$ sağlanır.

<!--en:47ef1e19-->
- **İniş lemması ($\boldsymbol{\epsilon} = -\eta\nabla f(\mathbf{x})$):**
  $$f(\mathbf{x} - \eta\nabla f(\mathbf{x})) \le f(\mathbf{x}) - \eta\Big(1 - \frac{\eta L}{2}\Big)\|\nabla f(\mathbf{x})\|^2$$

<!--en:f6b484df-->
- **Güvenceli azalma:** Her $0 < \eta < 2/L$ seçimi $f$ değerini kesin biçimde düşürür; tek adımda en büyük güvenceli düşüş $\eta = 1/L$ değerinde $\frac{\|\nabla f\|^2}{2L}$ olarak gerçekleşir.

<!--en:086e89cd-->
::: {.slide title="Öğrenme Oranı Minimumları Keskinliğe Göre Nasıl Seçer?"}

<!--en:787edb90-->
[Minimumların Doğrusal Kararlılığı]{.kicker}

<!--en:7cc06f81-->
- **Eğrilik süzgeci:** Eğriliği $\lambda = f''(x^\star) > 0$ olan bir $x^\star$ minimumunun yakınında tek bir adım $x - x^\star$ yer değiştirmesini $1 - \eta\lambda$ ile çarpar:
  - **Kararlı ($\lambda < 2/\eta$):** $|1 - \eta\lambda| < 1$ yinelemeleri $x^\star$ içine çeker.
  - **Kararsız ($\lambda > 2/\eta$):** $1 - \eta\lambda < -1$ yinelemeleri çanaktan dışarı fırlatır.

<!--en:b20f8be8-->
- **$f(x) = x\cos(0.15\pi x)$ üzerinde:** $\eta = 0.5$ ($2/\eta = 4$) değerinde hem derin keskin minimum ($f'' = 1.81$) hem de sığ düz minimum ($f'' = 0.98$) kararlıdır; oranı $\eta = 2.0$ ($2/\eta = 1$) düzeyine çıkarmak derin minimumu kararsızlaştırır ($-2.62$) ve düz olana yakınsamayı zorlar.

<!--en:5230d79b-->
::: {.slide title="Keskinlik Seçimi İş Başında: η = 0.5 ve η = 2.0"}

<!--en:acde40e1-->
[Deneysel Gösterim]{.kicker}

<!--en:d7a6b308-->
- $f(x) = x\cos(0.15\pi x)$ üzerinde $x_0 = 10$ noktasından başlayarak:
  - **$\eta = 0.5$ ($2/\eta = 4 > 1.81$):** Hızla $x = 7.269$ noktasındaki derin ve daha keskin minimuma yakınsar.
  - **$\eta = 2.0$ ($2/\eta = 1 < 1.81$):** Derin minimum kararsız olduğundan ($1 - \eta f'' = -2.62$) yineleme derin çanaktan dışarı fırlatılır ve $x = -1.83$ yakınındaki daha sığ, daha düz minimuma ($f'' = 0.98 < 1$) yerleşir.

<!--en:998dde88-->
- **Temel ilke:** $\eta$ öğrenme oranı çözümleri kayıp derinliklerine göre değil **eğriliklerine ($\lambda_{\max} \le 2/\eta$)** göre süzer.

<!--en:a8e66899-->
::: {.slide title="Aşamalı Keskinleşme ve Kararlılık Sınırı"}

<!--en:da8a976d-->
[Sinir Ağı Dinamiği]{.kicker}

<!--en:f98549cb-->
- Tam yığın gradyan inişiyle eğitilen sinir ağlarında $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t))$ Hesse matrisi keskinliği durağan değildir; kayıp düştükçe **düzenli olarak artar** (**aşamalı keskinleşme**, Cohen vd., 2021).

<!--en:e5230551-->
- $y = \sin(3x)$ eğrisine uyum sağlayan 25 parametreli bir $\tanh$ MLP üzerinde $10$ rastgele ilkleme boyunca her $500$ adımda bir tam $25 \times 25$ Hesse matrisini hesaplıyoruz:
  - Normalleştirilmiş $\frac{\lambda_{\max}}{2/\eta}$ keskinliği **$1.0$** değerine ($\lambda_{\max} \approx 2/\eta$) çarpana dek tırmanır ve eğitimin geri kalanında orada düzleşir.

<!--en:2c875903-->
::: {.slide title="Kararlılık Sınırında: Monoton Olmayan İniş" layout="tall-output"}

<!--en:b892d649-->
[2/η Eşiğinde Özkararlılaşma]{.kicker}

<!--en:621b785e-->
- **$10$ rastgele ilklemenin tamamı:** $\eta = 0.4$ çalıştırmaları $\lambda_{\max} \approx 5.0 = 2/0.4$ keskinliğinde durur; $\eta = 0.25$ çalıştırmalarının çoğu daha yükseğe, $\lambda_{\max} \approx 8.0 = 2/0.25$ düzeyine tırmanır (birkaçı veriye daha önce uyum sağlayıp hemen aşağıda kalır ve adımların $\approx 0\%$ kadarında yükselir).

<!--en:61634499-->
- **Çalıştırma neden ıraksamaz?** $\lambda_{\max}$ anlık olarak $2/\eta$ sınırını aştığında en keskin özvektör boyunca büyüyen salınım ($1 - \eta\lambda_{\max} \approx -1$ olup adımların $\sim 50\%$ kadarında kaybı yükseltir) kaybın üçüncü türevleriyle eşleşerek yinelemeyi daha düz bölgelere iter (Damian vd., 2023).

<!--en:f1709aa0-->
::: {.slide title="Newton Yöntemi: Tam Hesse Tersi Alma Neden Başarısız Olur?"}

<!--en:f20fdef3-->
[İkinci Mertebeden Optimizasyon]{.kicker}

<!--en:2102cae4-->
- **Newton adımı ($\mathbf{x} \leftarrow \mathbf{x} - \mathbf{H}^{-1}\nabla f(\mathbf{x})$):** Her özyönü $1/\lambda_i$ ile yeniden ölçekleyerek $\kappa \to 1$ çöküşünü sağlar ve pozitif tanımlı her karesel problemi $1$ adımda çözer.

<!--en:e2201d53-->
- **Tam Newton adımları derin öğrenmede neden başarısız olur:**
  1. **$O(d^2)$ depolama ve $O(d^3)$ ters alma:** $d = 10^9$ değerinde $\mathbf{H}$ matrisinin $10^{18}$ elemanı vardır.
  2. **Eyer çekimi:** Negatif $\lambda_i < 0$ özdeğerleri adım işaretini ters çevirir ve yinelemeleri eyer noktalarına veya maksimumlara doğru *yokuş yukarı* sürer.
  3. **Gürültü büyütmesi:** Çok küçük gürültülü eğrilik tahminlerinin tersini almak mini yığın varyansını patlatır.

<!--en:6c1d068c-->
::: {.slide title="Köşegen Önkoşullama: Her Koordinatı Yeniden Ölçekleme"}

<!--en:5e0396e7-->
[Hesaplanabilir Eğrilik Ölçeklemesi]{.kicker}

<!--en:bf70c3dc-->
- **Önkoşullanmış gradyan inişi** $\mathbf{x} \leftarrow \mathbf{x} - \eta\mathbf{P}^{-1}\nabla f(\mathbf{x})$, $\mathbf{H}$ yerine $\mathbf{P}^{-1/2}\mathbf{H}\mathbf{P}^{-1/2}$ matrisinin etkin koşul sayısını düşüren ucuz bir $O(d)$ yaklaşıklaması olan $\mathbf{P}$ matrisini koyar.

<!--en:1312c5d0-->
- **Köşegen önkoşullama ($\mathbf{P} = \operatorname{diag}(\mathbf{H})$):**
  $$x_i \leftarrow x_i - \eta\,\frac{\partial_i f(\mathbf{x})}{H_{ii}}$$

<!--en:8248b32e-->
- Eksenlerle hizalı vadimizde ($\operatorname{diag}(\mathbf{H}) = (0.2, 4)$) her iki koordinat da $1 - \eta$ çarpanıyla büzülerek $\kappa = 20 \to 1$ çöküşünü sağlar ve $\eta = 0.5$ değerinde $47$ adım yerine **$7$ adımda** ($0.5^7 \approx 0.0078$) $1\%$ hataya ulaşır.

<!--en:e97a3476-->
::: {.slide title="Kavram Kontrolü: Koşulluluk, Kararlılık ve Keskinlik"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:14696181-->
Her senaryo için tam sayısal yanıtı hesaplayın:

<!--en:e48c33c7-->
1. **Koşul sayısı ve adım sayısı:** Karesel bir amaç fonksiyonunun özdeğerleri $\lambda_{\min} = 0.05$ ile $\lambda_{\max} = 10$ arasında değişiyor. En yüksek kararlı öğrenme oranı $\eta_{\max}$, koşul sayısı $\kappa$ ve $\eta^\star$ değerinde $\epsilon = e^{-4} \approx 1.8\%$ hataya ulaşmak için gereken yaklaşık adım sayısı $t \approx \frac{\kappa}{2}\ln(1/\epsilon)$ nedir?

<!--en:f64231bc-->
2. **Kararlılık sınırı öngörüsü:** 25 parametreli $\tanh$ ağı üzerinde $\eta = 0.5$ oranında tam yığın gradyan inişi çalıştırırsak aşamalı keskinleşme hangi $\lambda_{\max}$ Hesse keskinliğinde düzleşir?

<!--en:351a2bed-->
3. **Döndürülmüş vadi tuzağı:** $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ fonksiyonunu $45^\circ$ döndürürsek döndürülmüş Hesse matrisinin $H_{11}, H_{22}$ köşegen elemanları ve köşegen önkoşullama sonrasındaki koşul sayısı ne olur?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:babefb6b-->
1. **$\eta_{\max} = 2/\lambda_{\max} = 0.2$**; **$\kappa = 10 / 0.05 = 200$** ve **$t \approx \frac{200}{2} \times 4 = 400$ adım**.

<!--en:03562ec1-->
2. Keskinlik **$\lambda_{\max} \approx 2/\eta = 2/0.5 = 4.0$** kararlılık tavanında durur.

<!--en:a57d0640-->
3. $45^\circ$ açıda $H_{11} = H_{22} = \frac{0.2 + 4.0}{2} = 2.1$ olup birbirine özdeştir. $\operatorname{diag}(\mathbf{H})$ değerine bölmek yalnızca $\eta$ oranını $1/2.1$ ile yeniden ölçekler ve **$\kappa = 20$ koşul sayısını değiştirmeden bırakır**; bu da momentumu (§{sec_momentum}) ve tam matris önkoşullamayı (§{sec_muon}) motive eder.

<!--en:780920cf-->
::: {.slide title="Özet: Yüzeyler, Koşulluluk ve Gradyan İnişi"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:75261ab7-->
| Kavram / olgu | Matematiksel formül | Ölçekleme ve kararlılık davranışı | Uygulamadaki karşılığı |

<!--en:ace98ed6-->
| **Karesel kararlılık tavanı** | $\eta < \frac{2}{\lambda_{\max}}$ | $\eta\lambda_{\max} \ge 2$ ise en dik özvektör işaret değiştirip ıraksar | En keskin Hesse aykırı değeri küresel öğrenme oranını sınırlar |

<!--en:74069387-->
| **$\kappa$ koşul sayısı** | $\kappa = \frac{\lambda_{\max}}{\lambda_{\min}} \ge 1$ | $\eta^\star = \frac{2}{\lambda_{\min}+\lambda_{\max}}$ değerinde $\epsilon$ doğruluğu için $t \approx \frac{\kappa}{2}\log\frac{1}{\epsilon}$ adım | Hiçbir skaler $\eta$ kötü koşullu vadileri ($\kappa \gg 1$) hızlandıramaz |

<!--en:e241f550-->
| **Katı eyerden kaçış** | $c_{t+1} = (1 + \eta\mu)c_t$ ($\lambda = -\mu < 0$) | Rastgele ilklemeden $O(\frac{1}{\eta\mu}\log\frac{1}{\delta})$ adımda kaçar | Yüksek boyutlu eyer noktaları gradyan inişini hapsedemez |

<!--en:7fa69be4-->
| **$L$-düzgün iniş lemması** | $\Delta f \le -\eta(1 - \frac{\eta L}{2})\|\nabla f\|^2$ | $0 < \eta < 2/L$ için kesin azalma; en iyi güvenceli adım $\eta = 1/L$ | $\|\nabla^2 f(\mathbf{x})\|_2 \le L$ iken tek adım ilerlemesini sınırlar |

<!--en:8fdf881b-->
| **Kararlılık sınırı** | $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t)) \to \frac{2}{\eta}$ | Aşamalı keskinleşme monoton olmayan adımlarla $2/\eta$ düzeyinde durur | Büyük $\eta$ daha düz çanakları seçer; ısınma düz bölgelere yönlendirir |

<!--en:4e0e3516-->
| **Köşegen önkoşullama** | $\mathbf{x} \leftarrow \mathbf{x} - \eta\,\operatorname{diag}(\mathbf{H})^{-1}\nabla f(\mathbf{x})$ | $O(d)$ bellekte eksenlerle hizalı $\kappa \to 1$ çöküşü ($47 \to 7$ adım) | AdaGrad, RMSProp ve Adam içindeki çevrim içi koordinat ölçeklemeyi motive eder |
