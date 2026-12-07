<!--en:b0bebc98-->
# Çekişmeli Amaçlar ve Iraksamalar

<!--en:f7a226f3-->
Çoğu GAN gerçekleştirimi birbirinin yerine kullanılabilen birkaç eğitim amacı sunar: doyuma ulaşmayan lojistik kayıp, en küçük kareler (LSGAN), menteşe kaybı ve Wasserstein kaybı. :numref:`sec_basic_gan` lojistik amacı inceleyerek en uygun ayırt edicisinin log yoğunluk oranı $\lambda(x) = \log(p(x)/q(x))$ değerini geri kazandığını ve minimaks değerinin $p$ ile $q$ destekleri örtüşmeyi bıraktığı anda doyuma ulaşan bir büyüklük olan Jensen–Shannon ıraksaması olduğunu göstermişti. Diğer amaçlar hangi ıraksamaları ölçer? Peki üretilen örnekler veriden uzakta yer aldığında, sıfırlanan bir gradyan kayıp fonksiyonundan mı, eleştirmen mimarisinden mi yoksa altta yatan ıraksamadan mı kaynaklanır?

<!--en:1f477316-->
Bu ailedeki her amaç ya eleştirmenin çıktılarına uygulanan puanlama fonksiyonlarını ya da eleştirmenin üzerinde optimizasyon yaptığı $\mathcal{T}$ fonksiyon sınıfını değiştirir. Sınıflandırma kayıplarıyla eşleştirilen kısıtsız eleştirmenler, yalnızca noktasal yoğunluk oranı $p(x)/q(x)$ değerine bağlı olan $f$-ıraksamalarını hesaplar. Buna karşılık eleştirmeni doğrusal getirilerle düzgün bir fonksiyon sınıfına kısıtlamak, destekler ayrık olduğunda bile uzamsal uzaklıklara duyarlı kalan Maksimum Ortalama Uyuşmazlık (MMD) ve Wasserstein-1 uzaklığı ($W_1$) gibi *integral olasılık metriklerini* (IPM'ler) verir. Aşağıda her iki aileyi de türetiyor ve ayrık tek boyutlu Gauss dağılımları ile iki boyutlu bir Gauss karışımı üzerindeki davranışlarını karşılaştırıyoruz.

<!--en:7e9338cb-->
## Genel Şablon

<!--en:e7777891-->
:numref:`sec_basic_gan` içinde eleştirmen, gerçek $x \sim p$ örneklerinde $\log \sigma(D(x))$ ve üretilmiş $x' \sim q$ örneklerinde $\log \sigma(-D(x'))$ almıştı. Bu log-olabilirlik terimlerini bir $\mathcal{T}$ eleştirmen sınıfı üzerinde genel $\ell_p$ ve $\ell_q$ getiri fonksiyonlarıyla değiştirmek genel çekişmeli uyuşmazlığı verir:

<!--en:3f48aaea-->
$\mathcal{T}$ kısıtsız iken $\ell_p(t) = \log \sigma(t)$ ve $\ell_q(t) = \log \sigma(-t)$ seçmek $2\,\mathrm{JS}(p, q) - 2\log 2$ değerini geri kazanır. Bu bölüm boyunca eleştirmen beklenen getirilerin toplamını en üst düzeye çıkarır (eşdeğer olarak negatif getirileri, yani eleştirmen kaybı dediğimiz büyüklüğü en aza indirir).

<!--en:25de18c5-->
:numref:`tab_gan_objective_families`, bölümdeki amaçları iki eksen boyunca düzenler: eleştirmenin tekil örnekleri mi yoksa gerçek–üretilmiş çiftlerini mi puanladığı ve $\mathcal{T}$ eleştirmen sınıfının kısıtsız mı yoksa düzenlileştirilmiş mi olduğu.

<!--en:8659ed60-->
:Eleştirmen girdisi ve fonksiyon sınıfı kısıtına göre çekişmeli amaçların sınıflandırması.

<!--en:75ec0b3e-->
| | kısıtsız eleştirmen | kısıtlı veya cezalı eleştirmen |

<!--en:e56c1697-->
| **tek örnekli eleştirmen** | sınıflandırma kayıpları (lojistik, en küçük kareler, menteşe) $\to$ $p/q$ oranının $f$-ıraksamaları | RKHS yuvarı (MMD) veya Lipschitz yuvarı ($W_1$) üzerinde doğrusal getiriler; spektral normalleştirmeli menteşe kaybı |

<!--en:5c5dbbe8-->
| **ikili eleştirmen** | göreceli eşleştirme kaybı (RpGAN, :numref:`sec_gan_relativistic`) | sıfır merkezli $R_1 + R_2$ gradyan cezalı eşleştirme kaybı (R3GAN, :numref:`sec_gan_convergence`, :numref:`sec_dcgan`) |

<!--en:eced794a-->
Herhangi bir sabit $T$ eleştirmeni için :eqref:`eq_gan_template` içindeki beklentinin $q$ dağılımına göre doğrusal olduğuna dikkat edin. Doğrusal fonksiyoneller ailesinin supremumu dışbükey olduğundan, sabit $p$ için $d(p, q)$ her zaman $q$ olasılık ölçüsüne göre dışbükeydir. Ancak bir $G_\theta$ sinir ağıyla parametrelendirilen $\{q_\theta\}$ dağılımlar kümesi dışbükey olmadığından, dağılım uzayındaki dışbükeylik $\theta$ üretici parametrelerinde dışbükeylik anlamına gelmez (Alıştırma :exref:`ex_objectives-convexity-parameterization`).

<!--en:88d4aba8-->
## Sınıflandırma Kayıpları ve $f$-Iraksamaları

<!--en:9947de54-->
### İki Sonuçlu Bir Örnek

<!--en:5eed8745-->
Eşit $\tfrac12$ önsel olasılıkla örneklenen, veri dağılımı $p = (\tfrac34, \tfrac14)$ ve üretici dağılımı $q = (\tfrac14, \tfrac34)$ olan ikili bir sonuç uzayı (yazı ve tura) düşünün. Bir sonuç verildiğinde bunun $p$ dağılımından gelmiş olma Bayes sonsal olasılığı $\eta = p/(p + q)$ olup tura için $\tfrac34$ ve yazı için $\tfrac14$ değerine eşittir. Kör bir tahmin ($D = 0$), sonuçtan bağımsız olarak $\tfrac12$ öngörür. Sonucu gözlemlemekten kaynaklanan beklenen kayıp azalması sınıflandırma kaybına bağlıdır:

<!--en:0ff1989c-->
- *Log kaybı*: en uygun $\eta$ tahmini, kör tahminin $\log 2 = 0.693$ nat değerine karşılık $H_b(\tfrac34) = 0.562$ nat ikili entropiye ulaşarak $0.131\text{ nats} = \mathrm{JS}(p, q)$ kazanç sağlar.

<!--en:edfdd385-->
- Olasılıklar üzerinde *karesel hata*: $\eta$ tahmini yapmak, $\tfrac12$ tahmininin $\tfrac14$ kaybına karşılık $\tfrac34 \cdot \tfrac14 = \tfrac{3}{16}$ beklenen kayba ulaşarak $\tfrac{1}{16}$ kazanç sağlar.

<!--en:998eb833-->
- Bir $t$ puanı üzerinde *menteşe kaybı*: en uygun $t = +1$ (tura) ve $t = -1$ (yazı) puanları, $t = 0$ noktasındaki $1$ değerine karşılık $2 \cdot \tfrac14 = \tfrac12$ beklenen kayba ulaşarak $\tfrac12 = \mathrm{TV}(p, q) = \tfrac12 \sum |p - q|$ kazanç sağlar.

<!--en:c3cf71c3-->
Her kayıp, aynı $\eta$ sonsal olasılığına dayanarak aynı $(p, q)$ çiftine negatif olmayan farklı bir ıraksama atar. Şimdi marj tabanlı her sınıflandırma kaybının bir $f$-ıraksaması tanımladığını gösteriyoruz.

<!--en:470f8b73-->
### Bayes Risk Açığı

<!--en:20c50e8f-->
Bakışımlı sınıflandırma kayıpları, gerçek örneklerde $D(x)$ ve üretilmiş örneklerde $-D(x')$ değerine tek bir $\ell$ marj getirisi uygular ($\ell_p(t) = \ell(t)$, $\ell_q(t) = \ell(-t)$):

<!--en:28a91d63-->
Burada işaretli $t$ puanı (gerçek veride $+D(x)$, üretilmiş veride $-D(x')$) sınıflandırma *marjıdır*. Her $x$ noktasında, $m = (p+q)/2$ ve $\eta(x) = p(x)/(p(x)+q(x))$ olmak üzere $p(x)\ell(t) + q(x)\ell(-t) = 2m(x)\big[\eta(x)\ell(t) + (1 - \eta(x))\ell(-t)\big]$ eşitliği geçerlidir. $\eta$ sonsal olasılığındaki en küçük noktasal beklenen kayıp *koşullu Bayes riskidir*:

<!--en:d1b97b41-->
$\eta$ değişkeninin afin fonksiyonlarının bir infimumu olarak $L(\eta)$, $[0, 1]$ üzerinde içbükeydir. Sabit bir eleştirmen ($t = 0$), $L(\tfrac12)$ riskine ulaşır. $x$ gözleminden kaynaklanan risk azalması *Bayes risk açığıdır*:

<!--en:ebfced29-->
ve bu büyüklük $\sup_D V_\ell(D) = 2\Delta_\ell(p, q) - 2L(\tfrac12)$ en uygun değerini belirler. Jensen eşitsizliği ve $\mathbb{E}_m[\eta] = \tfrac12$ uyarınca $\Delta_\ell(p, q) \geq 0$ olur.

<!--en:0e2a300a-->
### $f$-Iraksamaları Olarak Bayes Risk Açıkları

<!--en:6fef01ab-->
:numref:`sec_mdl-f-divergences` içinden hatırlanacağı üzere bir $f$-ıraksaması, yoğunluk oranı $\rho(x) = p(x)/q(x)$ üzerinde tanımlı dışbükey bir $f$ fonksiyonunun ($f(1) = 0$ olmak üzere) $q$ altındaki ortalamasını alır: $D_f(p \,\|\, q) = \mathbb{E}_{x \sim q}[f(\rho(x))]$.

<!--en:8f70fb36-->
**Önerme.** *Koşullu Bayes riski $L$, $[0, 1]$ üzerinde sonluysa,*

<!--en:23e6a157-->
*bağıntısı sağlanır; burada $f$, $f(1) = 0$ olmak üzere $[0, \infty)$ üzerinde dışbükeydir.*

<!--en:d3aa66ae-->
**İspat.** $u = \rho = p/q$ koyulduğunda $m = q\,(u+1)/2$ ve $\eta = u/(u+1)$ elde edilir; dolayısıyla

<!--en:c8ed785d-->
olur ve $L(\tfrac12) = \int q\, L(\tfrac12)$ ifadesini integralin içine taşımak $\Delta_\ell(p, q) = \mathbb{E}_q[f(\rho)]$ sonucunu verir. İçbükey $L(v) = \inf_j \{\alpha_j v + \beta_j\}$ fonksiyonunu teğet doğrularının alt zarfı olarak yazmak, $(u+1)L(u/(u+1)) = \inf_j \{\alpha_j u + \beta_j(u+1)\}$ ifadesinin $u$ cinsinden içbükey olduğunu gösterir; dolayısıyla $f(u)$ dışbükeydir ve $f(1) = L(\tfrac12) - L(\tfrac12) = 0$ olur. $\blacksquare$

<!--en:891a5aec-->
Böylece kısıtsız eleştirmene sahip her bakışımlı sınıflandırma kaybı bir $f$-ıraksaması hesaplar ve en uygun eleştirmeni $D^\star(x)$, log yoğunluk oranı $\lambda(x) = \log(p(x)/q(x))$ büyüklüğünün monoton bir *bağlantı fonksiyonudur*.

<!--en:1c965359-->
### Yaygın Sınıflandırma Kayıplarının Iraksamaları

<!--en:0fa5b553-->
:numref:`tab_gan_loss_divergences` dört standart sınıflandırma kaybını, bunların koşullu Bayes risklerini $L(\eta)$, Bayes risk açıklarını $\Delta_\ell(p, q)$, en uygun eleştirmen bağlantılarını $D^\star(\lambda)$ ve bunlarla birlikte kullanılan uygulamadaki üretici kayıplarını özetler.

<!--en:aa607e3f-->
:Kısıtsız eleştirmenli sınıflandırma kayıpları: marj kaybı $-\ell(t)$, Bayes riski $L(\eta)$, Bayes risk açığı $\Delta_\ell(p, q)$, en uygun eleştirmen bağlantısı $D^\star(\lambda)$ ve $D = D(x')$ üzerinde uygulamadaki üretici kaybı.

<!--en:e7af48ed-->
| kayıp | marj kaybı $-\ell(t)$ | Bayes riski $L(\eta)$ | açık $\Delta_\ell(p,q)$ | en uygun eleştirmen bağlantısı | üretici kaybı |

<!--en:62955b4c-->
| lojistik | $\log(1 + e^{-t})$ | $H_b(\eta)$ | $\mathrm{JS}(p,q)$ | $\lambda$ | $-\log \sigma(D)$ |

<!--en:6ddefe3f-->
| en küçük kareler (LSGAN) | $\tfrac14 (1 - t)^2$, $t = 2D - 1$ | $\eta(1-\eta)$ | $\tfrac{1}{8}\int \frac{(p-q)^2}{p+q}$ | $\sigma(\lambda)$ | $\tfrac12 (D - 1)^2$ |

<!--en:b68a0e1d-->
| karesel menteşe | $\max(0, 1 - t)^2$ | $4\eta(1-\eta)$ | $\tfrac{1}{2}\int \frac{(p-q)^2}{p+q}$ | $\tanh(\lambda/2)$ | $-D$ |

<!--en:18a93d8b-->
| menteşe | $\max(0, 1 - t)$ | $2\min(\eta, 1-\eta)$ | $\mathrm{TV}(p,q)$ | $\operatorname{sign} \lambda$ | $-D$ |

<!--en:6388f2dc-->
LSGAN :cite:`Mao.Li.Xie.ea.2017` içinde eleştirmen $1$ (gerçek) ve $0$ (sahte) hedeflerine regresyon yapar; bu da $t = 2D - 1$ altında $\tfrac14(1 - t)^2$ karesel marj kaybına karşılık gelir ve Vincze–Le Cam ıraksaması $\chi^2(p \,\|\, m) = \tfrac12 \int (p-q)^2/(p+q)$ değerinin dörtte birini hesaplar. Menteşe kaybı :cite:`Lim.Ye.2017` toplam değişim $\mathrm{TV}(p, q) = \tfrac12 \int |p - q|$ büyüklüğünü hesaplar ve en uygun eleştirmeni $\operatorname{sign} \lambda$ çıktısını verir ($\eta = \tfrac12$ noktasında $[-1, 1]$ içindeki herhangi bir değer en uygundur). Karesel menteşe kaybı, menteşe marjını ve $-D(x')$ üretici amacını paylaşır ancak düzgün $\tanh(\lambda/2)$ bağlantısı $\lambda$ büyüklüğünü korur. Uygulamada her kayıp, $q = p$ dengesini paylaşan doyuma ulaşmayan bir üretici amacı (son sütun) kullanır.

<!--en:cc8ec623-->
### Fenchel–Young Varyasyonel Sınırı ($f$-GAN)

<!--en:e84895f9-->
:eqref:`eq_gan_margin` ifadesi $D$ ve $-D$ puanlarına aynı getiriyi uyguladığından, Bayes riski $L(\eta) = L(1 - \eta)$ eşitliğini sağlar; bu nedenle her sınıflandırma açığı $\Delta_\ell(p, q)$, $p$ ve $q$ cinsinden bakışımlıdır ve üstten $L(\tfrac12)$ ile sınırlıdır (Alıştırma :exref:`ex_objectives-divergences-a-loss-can-reach`). İleri KL ıraksaması $D_{\textrm{KL}}(p \,\|\, q)$ gibi bakışımsız veya sınırsız $f$-ıraksamalarına ulaşmak, $\ell_p \neq \ell_q$ biçiminde bakışımsız getiriler gerektirir.

<!--en:4a6bb0e7-->
$f^*(t) = \sup_u \{ut - f(u)\}$, dışbükey bir $f$ ıraksama fonksiyonunun *dışbükey eşleniği* olsun. Fenchel–Young eşitsizliği uyarınca, eşitlik $t = f'(u)$ olduğunda sağlanmak üzere tüm $u, t$ değerleri için $f(u) \geq ut - f^*(t)$ geçerlidir. $u = \rho(x) = p(x)/q(x)$ ve $t = T(x)$ koyup $q$ altında beklenti almak ($\mathbb{E}_q[\rho\, T] = \mathbb{E}_p[T]$ kullanılarak) $f$-GAN varyasyonel alt sınırını :cite:`Nowozin.Cseke.Tomioka.2016` verir (:numref:`sec_mdl-f-gan-dual`):

<!--en:9e3d719f-->
Bu ifade $\ell_p(t) = t$ ve $\ell_q(t) = -f^*(t)$ ile :eqref:`eq_gan_template` şablonumuzla eşleşir ve en uygun eleştirmen $T^\star(x) = f'(\rho(x))$ noktasında sıkıdır (Alıştırma :exref:`ex_objectives-variational-bound-eqref-eq`). İleri KL ıraksaması için $f(u) = u \log u$ fonksiyonunun eşleniği $f^*(t) = e^{t-1}$ ve en uygun eleştirmeni $T^\star(x) = 1 + \log \rho(x) = 1 + \lambda(x)$ olur.

<!--en:868e7e2f-->
### Eleştirmen Bağlantı Fonksiyonlarını Ampirik Olarak Doğrulama

<!--en:55a85e78-->
Şimdi lojistik, en küçük kareler, menteşe ve ileri KL amaçları altında eğitilen eleştirmenlerin $\lambda(x)$ büyüklüğüne ilişkin kendi kuramsal bağlantı fonksiyonlarını ($\lambda$, $\sigma(\lambda)$, $\operatorname{sign} \lambda$ ve $1 + \lambda$) öğrendiğini doğruluyoruz. $\lambda(x)$ değerinin her yerde analitik olarak bilinmesi için $p$ dağılımını üç adet iki boyutlu Gauss dağılımının birörnek karışımı olarak tanımlıyor ve kaydırılmış 3 bileşenli bir $q$ karışımı kuruyoruz.

<!--en:78b24c83-->
Sabit bir ızgara üzerinde sayısal tümlevleme, bu biçimdeki herhangi bir $q$ karışımı için $\mathrm{JS}(p, q)$ değerini verir. Bölümün ilerleyen kısmında aynı fonksiyon, eğitilmiş bir üreticiyi her adımdan sonra puanlar.

<!--en:81188469-->
Elle belirlenen $q$ dağılımı veriden natın birkaç yüzde biri kadar uzaktadır; bu, bir üreticinin eğitimin sonlarına doğru karşılaştığı büyüklükte bir uyuşmazlıktır. Eleştirmen, 64 birimlik iki gizli katmana sahip küçük bir sızıntılı ReLU ağıdır.

<!--en:48ec9dd4-->
Her kayıp, :numref:`tab_gan_loss_divergences` içindeki eleştirmen kaybı ve üretici kaybından oluşan bir çift olarak saklanır ve her ikisi de eleştirmenin gerçek bir yığın üzerindeki `r` ile üretilmiş bir yığın üzerindeki `f` puanları cinsinden yazılır.

<!--en:b921cfd1-->
Bir bağlantı fonksiyonu sabit bir $q$ dağılımına verilen en iyi tepkiyi betimler; bu yüzden elle belirlenen $q$ dağılımına karşı kayıplardan üçü altında birer taze eleştirmen, dördüncü bir eleştirmeni ise ileri KL sınırı $\mathbb{E}_p[T] - \mathbb{E}_q[e^{T-1}]$ ifadesini en üst düzeye çıkaracak biçimde eğitiyoruz.

<!--en:08179a25-->
Eğitilen her eleştirmeni $p$ dağılımından 300 ve $q$ dağılımından 300 noktada değerlendirerek çıktısını kuramsal bağlantı fonksiyonuyla (kesikli eğri) birlikte gerçek log yoğunluk oranı $\lambda(x)$ değerine karşı çiziyoruz.

<!--en:3b107ff7-->
Dört ağın tamamı $\lambda(x)$ için öngörülen kuramsal bağlantılarını izler: birim fonksiyon $\lambda$, sigmoid $\sigma(\lambda)$, basamak fonksiyonu $\operatorname{sign} \lambda$ ve kaydırılmış birim fonksiyon $1 + \lambda$. $[-1, 1]$ içindeki herhangi bir çıktının en düşük koşullu riske ulaştığı $\lambda = 0$ yakınında menteşe eleştirmeninin daha geniş bir dağılma sergilediğine dikkat edin.

<!--en:6cad5a0b-->
## İntegral Olasılık Metrikleri

<!--en:ebe34999-->
$f$-ıraksamaları kısıtsız bir eleştirmeni doğrusal olmayan getirilerle eşleştirirken, *integral olasılık metrikleri* (IPM'ler) eleştirmeni bakışımlı bir $\mathcal{F}$ fonksiyon sınıfıyla sınırlandırarak doğrusal $\ell_p(t) = t$ ve $\ell_q(t) = -t$ getirilerini kullanır (:numref:`sec_mdl-ipm-mmd`):

<!--en:985bbdcf-->
$\mathcal{F}$ üzerinde bir kısıt olmasaydı, $T$ fonksiyonunu keyfi bir pozitif sabitle ölçeklendirmek $p \neq q$ olduğu her durumda beklentiler farkını $+\infty$ değerine gönderirdi. $\mathcal{F}$ düzgün fonksiyonlardan oluştuğunda, $d_{\mathcal{F}}(p, q)$ yalnızca noktasal $p(x)/q(x)$ oranına değil $\mathcal{X}$ uzayının uzamsal geometrisine de bağlı olur.

<!--en:237826fe-->
### Maksimum Ortalama Uyuşmazlık

<!--en:9ee89f9c-->
Bant genişliği $s$ olan Gauss RBF çekirdeği $k(x, x') = \exp(-\|x - x'\|^2/(2s^2))$ gibi pozitif tanımlı bir $k(x, x')$ çekirdeği verildiğinde, $\mathcal{F}$ kümesini $k$ ile ilişkili doğuran çekirdek Hilbert uzayının (RKHS) birim yuvarı olarak seçmek *Maksimum Ortalama Uyuşmazlık* (MMD) metriğini verir :cite:`Gretton.Borgwardt.Rasch.ea.2012` (:numref:`sec_mdl-ipm-mmd`); bunun karesi ikili çekirdek beklentileri cinsinden kapalı bir biçime sahiptir:

<!--en:77f3fd92-->
En uygun test fonksiyonu (ölçeklendirmeye kadar), bir noktanın $p$ dağılımına olan ortalama benzerliği ile $q$ dağılımına olan ortalama benzerliği arasındaki farkı ölçen *tanık fonksiyonu* $w(x) = \mathbb{E}_{\tilde x \sim p}[k(x, \tilde x)] - \mathbb{E}_{\tilde x' \sim q}[k(x, \tilde x')]$ ifadesidir. :eqref:`eq_gan_mmd2` hiçbir eleştirmen ağı gerektirmediğinden, bir üretici yansız sonlu örneklem kestiricisi `mmd2_unbiased` değerini doğrudan en aza indirebilir (bu kestirici :numref:`sec_dcgan` içinde KID hesabı için de kullanılır).

<!--en:3822fbdf-->
### Wasserstein-1 Uzaklığı ($W_1$)

<!--en:730a3889-->
$\mathcal{F}$ kümesini *1-Lipschitz* fonksiyonlar sınıfı (tüm $x, y$ için $|T(x) - T(y)| \leq \|x - y\|$) olarak seçmek, Kantorovich–Rubinstein ikiliği (:numref:`sec_mdl-optimal-transport`) aracılığıyla *Wasserstein-1* (veya *Toprak Taşıyıcı*) uzaklığını verir:

<!--en:58e2ba42-->
burada $\Pi(p, q)$, marjinalleri $p$ ve $q$ olan ortak taşıma planları kümesidir. En uygun bir 1-Lipschitz eleştirmeni (bir *Kantorovich potansiyeli*), $q$ dağılımından $p$ dağılımına giden en uygun taşıma ışınları boyunca birim gradyan normuna sahiptir. Tek boyutta $W_1(p, q) = \int_{-\infty}^\infty |F_p(t) - F_q(t)|\,dt$ olduğundan, bir dağılımı $\mu$ kadar kaydırmak her ayrıklıkta sabit birim eğimle $W_1(p, q) = |\mu|$ değerini verir.

<!--en:db599f66-->
Daha yüksek boyutlarda Wasserstein GAN'lar (WGAN'lar), bir $T$ sinir ağı eleştirmeni üzerindeki 1-Lipschitz kısıtını üç ana mekanizmayla yaklaşıklar:

<!--en:1a69e02c-->
1. *Ağırlık kırpma* :cite:`Arjovsky.Chintala.Bottou.2017`, kapasiteyi kısıtlama pahasına mimariye bağlı bir $\kappa$ sabiti için $\kappa$-Lipschitz özelliğini dayatarak ağırlıkları $[-c, c]$ aralığına sıkıştırır.

<!--en:2fc08a11-->
2. *Gradyan cezası* (WGAN-GP) :cite:`Gulrajani.Ahmed.Arjovsky.ea.2017`, gerçek ve üretilmiş örnekler arasındaki rastgele aradeğerleme noktaları $\tilde x = u x + (1-u)x'$ üzerinde $\gamma\,\mathbb{E}[(\|\nabla_x T(\tilde x)\| - 1)^2]$ terimini ekler.

<!--en:7f48a98e-->
3. *Spektral normalleştirme* :cite:`Miyato.Kataoka.Koyama.ea.2018`, her ağırlık matrisini en büyük tekil değeri $\sigma_{\max}(W)$ ile normalleştirerek her doğrusal katmanın Lipschitz sabitini üstten $1$ ile sınırlar.

<!--en:0191e76e-->
Menteşe kaybının iki aile arasında köprü kurduğuna dikkat edin: $|D(x)| \leq 1$ olduğunda getirileri doğrusaldır; dolayısıyla kısıtsız bir menteşe eleştirmeni $|D(x)| \leq 1$ ile sınırlı fonksiyonlar üzerindeki IPM'ye karşılık gelir ($2\,\mathrm{TV}(p, q) - 2$ hesaplar). Menteşe kaybını spektral normalleştirmeyle birleştirmek (SAGAN ve BigGAN'da olduğu gibi $D$ ağını hem sınırlı hem de $\kappa$-Lipschitz yapmak), doyuma ulaşmadan önce $2/\kappa$ ayrıklığına kadar $\kappa\,W_1$ gibi doğrusal büyüyen bir eleştirmen verir.

<!--en:2ffc5766-->
### Yüksek Boyutlarda Örneklem Karmaşıklığı

<!--en:63570ae4-->
Sabit çekirdekli MMD ile ampirik $W_1$, örneklem karmaşıklığı bakımından keskin biçimde ayrışır: yansız $\mathrm{MMD}^2$ kestiricisi boyuttan bağımsız $O(n^{-1/2})$ hızında yakınsarken :cite:`Gretton.Borgwardt.Rasch.ea.2012` (her ne kadar kestirilen büyüklüğün kendisi, yani sabit bir çekirdek altında belirli bir kaymanın $\mathrm{MMD}^2$ değeri boyut büyüdükçe küçülebilse de :cite:`Ramdas.Reddi.Poczos.ea.2015`), $d_x > 2$ boyutta doğrudan yerine koymalı ampirik $W_1$ uzaklığı $O(n^{-1/d_x})$ hızıyla boyut lanetinden etkilenir :cite:`Weed.Bach.2019`. Öte yandan varyasyonel $f$-ıraksaması kestiricileri $\rho = p/q$ büyük olduğunda yüksek varyans sergileyebilir: örneğin ileri KL ikili sınırında $e^{T^\star(x') - 1} = \rho(x')$ büyüklüğünün $q$ altındaki varyansı $\chi^2(p \,\|\, q)$ değerine eşittir ve bu değer $D_{\textrm{KL}}(p \,\|\, q) < \infty$ olduğunda bile ıraksayabilir (Alıştırma :exref:`ex_objectives-estimation-and-dimension`).

<!--en:fee94940-->
## Veriden Uzakta ve Verinin Yakınında Gradyanlar

<!--en:f83e453c-->
### Ayrıklığa Karşı Iraksama Eğimi

<!--en:8cdbd260-->
İki dağılım birbirinden ayrılırken anakütle ıraksamalarının nasıl davrandığını görmek için $\mu > 0$ ayrıklığının bir fonksiyonu olarak $p = \mathcal{N}(0, 1)$ ve $q = \mathcal{N}(\mu, 1)$ dağılımlarını ele alalım. Burada $W_1(p, q) = \mu$ sabit $1$ türevine sahiptir, $\mathrm{JS}(p, q)$ sayısal olarak tümlevlenebilir ve $s$ bant genişlikli Gauss RBF çekirdeği altındaki $\mathrm{MMD}^2(p, q)$ tam Gauss integraline sahiptir:

<!--en:26b9c8c2-->
bunun $\mu$ değişkenine göre türevi, $e^{-\mu^2/(2(s^2+2))}$ hızıyla azalmadan önce $\mu = \sqrt{s^2 + 2}$ ($s = 4$ için $\approx 4.2$) noktasında tepe yapar.

<!--en:3a678a95-->
Grafikte ve :numref:`fig_gan_critics_separated` içinde gösterildiği gibi, $\mathrm{JS}(p, q)$ türevi $\mu = 7$ değerine gelindiğinde iki büyüklük mertebesinden fazla düşer ($\mu = 1$ noktasındaki $0.20$ değerine karşılık $0.0013$) ve $\mu = 20$ noktasında $1.5 \times 10^{-22}$ değerine iner. Buna karşılık $W_1$ her uzaklıkta birim eğimi korur, $\mathrm{MMD}^2$ ise çekirdek bant genişliği $s$ mertebesindeki ayrıklıklara kadar güçlü bir gradyan sürdürür.

<!--en:edb4e05b-->
![Mavi renkli $p$ ve turuncu renkli $q$ ayrık desteklere sahip olduğunda en uygun eleştirmenler. Sol: JS en uygun eleştirmeni $\log(p/q)$, her ikisi üzerinde de sıfır eğimle $\operatorname{supp}(p)$ üzerinde $+\infty$ ve $\operatorname{supp}(q)$ üzerinde $-\infty$ değerlerini alır. Orta: $W_1$ Kantorovich potansiyeli birim eğimli doğrusal bir rampadır. Sağ: MMD tanığı $\mathbb{E}_p[k(x, \cdot)] - \mathbb{E}_q[k(x, \cdot)]$, kuyruğu $p$ yönüne doğru eğimlenen çekirdek tümseklerinin düzgün bir farkıdır.](../img/mdl-gan-critics-separated.svg)

<!--en:98df1a64-->
### Ayrık Başlangıçtan Eğitilen Eleştirmenler

<!--en:77f76371-->
Kuramsal ıraksama eğrileri tüm ölçülebilir fonksiyonlar üzerinde en uygun bir eleştirmen varsayar. Uygulamada ise eleştirmen, üretici güncellemesi başına birkaç adım eğitilen sonlu bir sinir ağıdır. Eğitilmiş eleştirmenlerin uzak bir ilklemeden nasıl davrandığını sınamak için, üretici adımı başına 5 kez güncellenen 2 gizli katmanlı bir ReLU eleştirmenine karşı $\theta$ parametresini yalın SGD ile güncelleyerek (böylece adım boyutları gradyan büyüklüklerini doğrudan yansıtır) $\theta_0 = 6$ noktasından başlayan tek boyutlu bir konum üreticisi $q_\theta = \mathcal{N}(\theta, 1)$ ($x' = \theta + z$) modelini $p = \mathcal{N}(0, 1)$ dağılımına uyduruyoruz.

<!--en:fcc72060-->
`train_shift`, her üretici adımı için eleştirmene beş Adam adımı vererek onu en iyi tepkisinin yakınında tutar. Üretici $0.01$ öğrenme oranıyla yalın gradyan adımları atar: Adam her adımı yaklaşık kendi öğrenme oranına yeniden ölçeklendirerek tam da görmek istediğimiz gradyan büyüklüğünü gizlerdi. Fonksiyon her adımda $\theta$ değerini ve üreticinin gradyanını kaydeder. Pozitif bir `gp` eleştirmen kaybına gradyan cezasını ekler ve `one_sided=True` yalnızca birden dik eğimleri, yani $\max(0, |T'| - 1)^2$ değerini cezalandırır; `critic_loss` argümanı `None` yapıldığında ise üretici iki yığın üzerindeki `gen_loss` kaybını en aza indirir.

<!--en:7dc1085e-->
Her biri üçer tohum üzerinden altı yapılandırmayı karşılaştırıyoruz: doyuma ulaşan lojistik, doyuma ulaşmayan lojistik, menteşe, WGAN-GP ($\gamma = 10$, iki taraflı $(|T'| - 1)^2$ cezası), tek taraflı $\max(0, |T'| - 1)^2$ cezalı WGAN-GP ve ortanca bant genişlikli MMD. Her çalıştırma için ilk 100 adımdaki ortanca üretici gradyan büyüklüğünü, $\theta$ yörüngesini, *varış* adımını ($|\theta| < 0.5$ koşulunun sağlandığı ilk adım) ve varıştan sonraki *en uzak* sapma $\max |\theta|$ değerini raporluyoruz.

<!--en:17eacacf-->
Sonuçlar, uygulamadaki sinirsel eleştirmenlerin kısıtsız kuramsal en uygun çözümlerden nasıl farklılaştığını açıklığa kavuşturur:

<!--en:6ddf4f87-->
- **Doyuma ulaşan ve doyuma ulaşmayan lojistik:** :numref:`sec_basic_gan` içinde olduğu gibi doyuma ulaşan üretici gradyanı çok küçüktür ($\sim 0.01$) ve $\theta$ değeri $6.0$ noktasından $5.76$ noktasına zar zor hareket ederken, doyuma ulaşmayan üretici güçlü bir gradyan ($\sim 3$) alır ve 400. adımdan önce hedefe ulaşır.

<!--en:a555fb01-->
- **Menteşe eleştirmeni:** Kuramsal en uygun menteşe eleştirmeni $\operatorname{sign} \lambda$ her iki bulutun içinde de sıfır eğime sahip olsa da sonlu bir ReLU MLP boşluk boyunca $1.1\text{--}1.7$ eğimle düzgün biçimde aradeğerleme yaparak üreticiyi $700\text{--}950$. adımlara kadar hedefe ulaştırır.

<!--en:78404f8c-->
- **Ortanca bant genişlikli MMD:** Doyuma ulaşan kol dışında adım 1,500, yani $\theta \approx 1.3$ olduğu aşama itibarıyla hedefe ulaşamayan tek kol budur. Üretici burada yavaştır ancak tıkanmamıştır. Ortanca sezgiseli bant genişliğini ayrıklıkla karşılaştırılabilir düzeyde tuttuğu için gradyan hiçbir zaman sıfırlanmaz. $\sim 0.2$ düzeyindeki bu gradyan bir sonraki maddede yer alan $W_1$ eleştirmenlerinin eğiminden yaklaşık altı kat daha küçüktür ve $0.01$ büyüklüğündeki yalın gradyan adımlarının orantılı olarak daha uzun sürmesi gerekir.

<!--en:75587f3d-->
- **İki taraflı ve tek taraflı WGAN-GP:** Her iki $W_1$ kolu da üreticiyi $\approx 1.26$ eğimle içe doğru çeker ($-ad + 10(a-1)^2$ ifadesini en aza indirmek $a = 1 + d/20$ verir) ve 500. adım civarında hedefe varır. Ancak varıştan sonra iki taraflı her `W1 + GP` çalıştırması hedefi şiddetle aşarken (`farthest` $> 1$, hatta $> 7$ düzeyine kadar), tek taraflı hiçbir çalıştırma varış noktasından daha uzağa gitmez (`farthest` $\le 0.5$) ve 1000. adıma gelindiğinde her biri orijinin $0.06$ yakınına yerleşir. Neden? $\theta$ değeri $0$ noktasını geçtiğinde eleştirmenin kendi eğimini negatiften pozitife çevirmesi gerekir. İki taraflı $(|T'| - 1)^2$ cezası düz bir eleştirmeni ($T' = 0$) $\gamma$ ile cezalandırdığından, sıfır eğimde bir potansiyel engeli yaratarak eleştirmeni eski eğim işaretinde ($1 - d/20$) hapseder ya da aşağıda 1500. adımdaki eleştirmen eğimleri ve etkin ReLU sayıları incelenerek doğrulandığı üzere tüm ReLU birimlerinin ölmesine yol açar:

<!--en:3b6d49b8-->
Tek taraflı $\max(0, |T'| - 1)^2$ cezası $|T'| \leq 1$ olduğunda hiçbir ceza uygulamaz; böylece $\theta$ veriye ulaşırken eleştirmenin sıfır eğimden serbestçe geçmesine olanak tanır. :numref:`sec_gan_convergence`, dengede eleştirmen eğimini etkin biçimde sıfıra çeken sıfır merkezli cezaları ($R_1$ ve $R_2$) inceler.

<!--en:c51cc6f3-->
### 2B Gauss Karışımı Üzerinde Beş Amacın Karşılaştırılması

<!--en:07949ab4-->
Sırada üretici ve veri destekleri örtüştüğünde beş amacı karşılaştırıyoruz: doyuma ulaşmayan lojistik, en küçük kareler, menteşe, karesel menteşe ve çoklu bant genişlikli MMD ($s \in \{0.5, 1.0, 2.0\}$). `MixtureGenerator` üreticisi, kaydırılmış `mu_0` ortalamaları ve daha dar `A_0 = 0.4 * I` ölçekleriyle ($\mathrm{JS}(p, q_0) \approx 0.53$ nat) ilklenen 3 bileşenli bir Gauss karışımını parametrelendirir.

<!--en:02efdecb-->
Başlangıç noktası veriden yaklaşık yarım nat uzaktadır. MMD kolu, birkaç ölçekte birden duyarlı bir çekirdek olan $0.5$, $1$ ve $2$ bant genişlikli üç RBF çekirdeğinin toplamı altında yansız mini yığın $\mathrm{MMD}^2$ değerini en aza indirir.

<!--en:2c7d4ef8-->
`train_toy` iki kaybı argüman olarak alır ve bir eleştirmen adımı ile bir üretici adımını dönüşümlü olarak uygular. Eleştirmen kaybı `None` ile saklanan MMD kolu, eleştirmen puanları yerine `mmd2_loss(X, fake)` üzerinde yalnızca üretici adımını atar. Her 200 adımda tam $\mathrm{JS}(p, q_t)$ değerini kaydeder.

<!--en:1ac9d9d8-->
Amaç başına üç tohumun her biri için son 2000 adımdaki ortanca $\mathrm{JS}(p, q_t)$ değerini ve $\mathrm{JS}(p, q_t) < 0.1$ ile $< 0.01$ nat eşiklerine ulaşan ilk adımı raporluyoruz.

<!--en:e0236c73-->
Beş amacın tamamı $\mathrm{JS}(p, q_t)$ değerini $0.53$ nat düzeyinden natın birkaç binde birine veya daha altına indirir. Doğrudan MMD en aza indirmesi (hareketli bir eleştirmeni izlemediği için) en sıkı son uyuma ($0.0001$ nat) ulaşırken, menteşe kaybı düzgün bağlantılı amaçlardan (lojistik, en küçük kareler ve karesel menteşe; tümü $\leq 0.0024$ nat; Alıştırma :exref:`ex_objectives-plateaus-lag`) biraz daha yüksek bir düzeye ($0.003\text{--}0.007$ nat) yerleşir. Sırada :numref:`sec_gan_relativistic`, her bir örneği tek başına puanlamak yerine gerçek ve üretilmiş örnekleri çiftler halinde karşılaştıran eleştirmenleri inceler.

<!--en:30ac03ff-->
## Özet

<!--en:c3d48236-->
Tek örnekli her çekişmeli amaç, bir $\mathcal{T}$ eleştirmen sınıfı üzerinde beklenen getirilerin supremumunu alır (:eqref:`eq_gan_template`); bu da üretici parametreleri $\theta$ cinsinden dışbükey olmasa bile onu $q$ dağılımı cinsinden dışbükey kılar. Kısıtsız bir eleştirmenle, bakışımlı marj sınıflandırma kayıpları kendi Bayes risk açıkları $\Delta_\ell(p, q)$ ile belirlenen $f$-ıraksamasını hesaplar (:numref:`tab_gan_loss_divergences`) ve en uygun eleştirmenleri $\lambda = \log(p/q)$ oranının monoton bağlantılarını çıktı olarak verirken, Fenchel–Young varyasyonel sınırı (:eqref:`eq_gan_fgan_bound`) bu ikiliği bakışımsız $f$-ıraksamalarına genişletir. Doğrusal olmayan getirileri kısıtlı bir $\mathcal{F}$ fonksiyon sınıfı üzerinde doğrusal beklentilerle değiştirmek ise başta bir RKHS birim yuvarı üzerinde Maksimum Ortalama Uyuşmazlık ve 1-Lipschitz fonksiyonlar üzerinde Wasserstein-1 olmak üzere integral olasılık metriklerini tanımlar. Destekler ayrıldığında $f$-ıraksamaları doyuma ulaşırken $W_1$ birim eğimi korur ve $\mathrm{MMD}^2$ çekirdek bant genişliğine kadar bilgilendirici gradyanlar sağlar; uygulamada sonlu sinirsel eleştirmenler, doyuma ulaşmayan bir üretici kaybıyla eşleştirildikleri sürece boşluklar boyunca düzgün biçimde aradeğerleme yapar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:f64d284f-->
1. [code] **Dağılım uzayında ve parametre uzayında dışbükeylik.** :eqref:`eq_gan_template` biçimindeki her amaç $q$ cinsinden dışbükeydir, ancak parametrik bir üretici doğrudan $q$ yerine $\theta$ parametresini değiştirir. `normal_pdf`, `js_1d` ve `xs` kullanın.
    1. $p = \mathcal{N}(0, 1)$ ve $q_0 = \mathcal{N}(8, 1)$ olsun. İkinci farklar yardımıyla $q_t = (1 - t)\, q_0 + t\, p$ doğrusal karışım yolu boyunca $\mathrm{JS}(p, q_t)$ ifadesinin $t \in [0, 1]$ cinsinden dışbükey olduğunu doğrulayın.
    1. Şimdi $p = 0.7\, \mathcal{N}(-4, 1) + 0.3\, \mathcal{N}(4, 1)$ ve $q_\theta = \mathcal{N}(\theta, 1)$ olsun. $\theta \in [-6, 6]$ için $\mathrm{JS}(p, q_\theta)$ grafiğini çizin ve yerel minimumları ile maksimumlarını belirleyin.
    1. $\theta$ cinsinden bu dışbükey olmayan özellikler neden $q$ cinsinden dışbükeylikle çelişmez?
   :exlabel:`ex_objectives-convexity-parameterization`

<!--en:fe1858c5-->
1. **Jensen–Shannon dışbükey eşleniği.** Jensen–Shannon ıraksamasının iki katı $f(u) = u \log u - (u + 1) \log \frac{u + 1}{2}$ ıraksama fonksiyonuna karşılık gelir.
    1. Tanım kümesi $t < \log 2$ olan $f^*(t) = -\log(2 - e^t)$ dışbükey eşleniğini türetin.
    1. $T(x) = \log(2 \sigma(D(x)))$ yeniden parametrelendirmesi altında en uygun eleştirmen $T^\star = f'(\rho)$ çözümünün $D^\star = \lambda$ bağıntısına karşılık geldiğini ve :eqref:`eq_gan_fgan_bound` varyasyonel sınırının, $V(D)$ :numref:`sec_basic_gan` içindeki klasik log kayıplı GAN amacı olmak üzere, $2 \log 2 + V(D)$ biçimine dönüştüğünü gösterin.
   :exlabel:`ex_objectives-variational-bound-eqref-eq`

<!--en:d0822db7-->
1. [code] **Gauss karışımı üzerinde üretici ağırlıkları ve eleştirmen gecikmesi.** ● `train_toy` fonksiyonunu ve :numref:`subsec_gan_objectives_testbed` içindeki beş amacı kullanın.
    1. Lojistik eleştirmen kaybını doğrusal üretici kaybı $-D(x')$ (ağırlık $w = 1$) ile eşleştirin ve $\mathrm{JS}(p, q_t) < 0.1$ nat koşuluna ulaşılan ilk adıma göre üç tohum üzerinden doyuma ulaşmayan $-\log \sigma(D(x'))$ kaybıyla karşılaştırın. Aradaki farkı örnek başına ağırlıklarını kullanarak açıklayın.
    1. Menteşe kaybının biraz daha yüksek çıkan son $\mathrm{JS}$ değerinin eleştirmen gecikmesinden mi yoksa mini yığın gürültüsünden mi kaynaklandığını üç tohum üzerinden iki kontrol çalıştırarak sınayın: (i) üretici güncellemesi başına 5 eleştirmen güncellemesi ve (ii) $4\times$ daha büyük eleştirmen yığın boyutu.
   :exlabel:`ex_objectives-plateaus-lag`

<!--en:84b3b57e-->
1. [code] **Örneklem karmaşıklığı ve boyut.** ● $\|\boldsymbol{\mu}\| = 1$ olmak üzere $p = \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_x})$ ve $q = \mathcal{N}(\boldsymbol{\mu}, \mathbf{I}_{d_x})$ olsun; böylece her $d_x$ boyutunda $W_1(p, q) = 1$ olur.
    1. $d_x \in \{1, 2, 10, 50\}$ ve $n \in \{100, 400, 1600\}$ için en uygun doğrusal atama (`scipy.optimize.linear_sum_assignment`) aracılığıyla $n$ boyutlu iki örneklemden $W_1$ değerini kestirin ve bağıl hatayı log–log eksenlerde $n$ değerine karşı çizin. Bant genişliği $s = \sqrt{d_x}$ olan bir RBF çekirdeği kullanan yansız $\mathrm{MMD}^2$ kestiricisiyle karşılaştırın.
    1. $d_x = 50$ boyutunda *aynı* $p$ dağılımından çekilen $n = 256$ boyutlu iki bağımsız örneklem arasındaki ampirik $W_1$ uzaklığını ölçün.
    1. `grid_2d` üzerinde sayısal tümlevlemeyle `critics['forward KL']` için :eqref:`eq_gan_fgan_bound` ileri KL varyasyonel sınırını hesaplayın ve bunu gerçek $D_{\textrm{KL}}(p \,\|\, q) \approx 0.16$ nat değeriyle ve 512 boyutlu mini yığın kestirimleriyle karşılaştırın. $q(x')$ değerinin küçük olduğu bölgelerde $T(x')$ çıktısı $1 + \lambda(x')$ değerini aştığında, $q$ dağılımından alınan sonlu bir mini yığın sınırı neden olduğundan büyük kestirebilir?
   :exlabel:`ex_objectives-estimation-and-dimension`

<!--en:c1e425da-->
1. **Sınıflandırma kayıplarından bakışımlı $f$-ıraksamaları.** ●● Her marj sınıflandırma kaybı :eqref:`eq_gan_margin`, bakışımlı bir $L(\eta) = L(1 - \eta)$ Bayes riskine sahiptir ve dolayısıyla bakışımlı bir $f$-ıraksaması hesaplar. Tersine (:citet:`Nguyen.Wainwright.Jordan.2009`, Sonuç 3), $f(1) = 0$, $f(u) = u f(1/u)$ ve $f(0) = \lim_{u \to 0} f(u) < \infty$ koşullarını sağlayacak biçimde $f$ fonksiyonu $(0, \infty)$ üzerinde dışbükey olsun ve şu tanımı yapalım:

   $$
   L(\eta) = 2 f(0) - 2 (1 - \eta)\, f\!\left( \frac{\eta}{1 - \eta} \right), \qquad 0 < \eta < 1.
   $$

    1. $L(\eta)$ fonksiyonunun içbükey ve $\tfrac12$ etrafında bakışımlı olduğunu, $\eta \to 0$ veya $1$ iken sıfırlandığını ve $\Delta_\ell(p, q) = D_f(p \,\|\, q)$ Bayes risk açığına sahip olduğunu gösterin.
    1. Türevlenebilir $L$ ve $\hat\eta = \sigma(t)$ için gerçek örnek kaybını $-\ell(t) = L(\hat\eta) + (1 - \hat\eta) L'(\hat\eta)$ olarak tanımlayın. $-\ell(-t) = L(\hat\eta) - \hat\eta L'(\hat\eta)$ olduğunu, koşullu riskin $L(\eta)$ değeriyle $\hat\eta = \eta$ noktasında en aza indiğini ve $-\ell(t) \geq 0$ olduğunu gösterin.
    1. Bu kurulumu Jensen–Shannon ıraksamasına uygulamanın lojistik kaybı geri kazandığını doğrulayın.
   :exlabel:`ex_objectives-divergences-a-loss-can-reach`

<!--en:48fc4d1f-->
[Tartışmalar](https://d2l.discourse.group/t/36809)

<!--en:c21b2e3b-->
Çekişmeli Amaçlar ve Iraksamalar<br>**sınıflandırma getirileri ve $f$-ıraksamaları · en uygun eleştirmen bağlantıları · Fenchel–Young $f$-GAN ikilisi · MMD ve Wasserstein-1 IPM'leri · ayrık desteklerde gradyanlar**

<!--en:f42e47c8-->
::: {.slide title="GAN Kod Tabanları Neden Amaç Menüsü Sunar?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:6023ceba-->
- **1. Anakütle ıraksaması doyumu:** Destekler ayrıldığında (örneğin $\mathcal{N}(0, 1)$ ve $\mathcal{N}(7, 1)$), $\mathrm{JS}(p, q)$ değeri $0.0013$ türevle $\log 2$ sınırının $0.1\%$ yakınına yerleşir.

<!--en:550fbd6c-->
- **2. Eleştirmen fonksiyon sınıfı geometrisi ($\mathcal{T}$):** $D \in \mathcal{T}$ eleştirmeni destekler arasında süreksiz biçimde sıçrar mı, yoksa boş aralık boyunca sıfırdan farklı bir uzamsal gradyan $\nabla_x D(x')$ korur mu?

<!--en:6e0d21c7-->
- **3. Üretici kaybı ağırlıklandırması:** Üretici kaybı $\nabla_x D(x')$ gradyanını iletir mi (`w_ns ≈ 1`), yoksa üstel olarak sıfırlanan bir ağırlıkla mı çarpar (`w_sat ≈ e^D → 0`)?

<!--en:16b48a87-->
::: {.slide title="Çekişmeli Uyuşmazlıklar İçin Genel Şablon"}

<!--en:4b1803a3-->
[Birleştirici Formülasyon]{.kicker}

<!--en:2906fe06-->
- **Sınıflandırma getirileri ($\mathcal{T}$ kısıtsız):** Doğrusal olmayan $(\ell_p, \ell_q)$ marj kayıpları, $\lambda(x) = \log(p/q)$ büyüklüğünün monoton bağlantılarını kestirir ve **$f$-ıraksamalarını** (veya eşleştirme altında çarpım uzayı JS değerini) hesaplar.

<!--en:cf5a4753-->
- **İntegral olasılık metrikleri ($\mathcal{T}$ kısıtlı):** Bir RKHS yuvarı (**MMD**) veya 1-Lipschitz yuvarı (**$W_1$**) üzerinde $\ell_p(t) = t, \ell_q(t) = -t$ doğrusal getirileri.

<!--en:7fd92f85-->
- **Ölçü uzayında dışbükeylik:** $q$ cinsinden doğrusal beklentilerin bir supremumu olarak $d(p, q)$ her zaman $q$ cinsinden dışbükeydir (ancak üretici ağırlıkları $\theta$ cinsinden dışbükey değildir).

<!--en:e5372b4f-->
::: {.slide title="Sonsal Olasılıktan Bayes Risk Açıklarına"}

<!--en:ae898812-->
[İki Sonuçlu Sezgi]{.kicker}

<!--en:6b488470-->
- **İki durumlu örnek ($p = (\frac{3}{4}, \frac{1}{4}), q = (\frac{1}{4}, \frac{3}{4})$):** Her sınıflandırma kaybı birebir aynı Bayes sonsal olasılığı $\eta(x) = \frac{p(x)}{p(x) + q(x)}$ değerini (turada $\frac{3}{4}$, yazıda $\frac{1}{4}$) kör tahmin taban çizgisi $\eta = \frac{1}{2}$ karşısında puanlar.

<!--en:3d73a8f6-->
- **$\Delta_\ell = L(\frac{1}{2}) - \mathbb{E}_m[L(\eta)]$ Bayes risk açığının doğurduğu ıraksamalar:**
  - **Lojistik:** $\log 2 - H_b(\frac{3}{4}) \approx 0.131\text{ nats} = \mathrm{JS}(p, q)$.
  - **Karesel (LSGAN):** $\frac{1}{4} - \frac{3}{16} = \frac{1}{16} = \frac{1}{4}\chi^2(p \,\|\, m)$.
  - **Menteşe:** $1 - \frac{1}{2} = \frac{1}{2} = \mathrm{TV}(p, q)$.

<!--en:2ac2aa22-->
::: {.slide title="Teorem: Her Sınıflandırma Kaybı Bir f-Iraksamasıdır"}

<!--en:bd11cf1b-->
[Bayes Risk Açığı]{.kicker}

<!--en:6329130e-->
- **İçbükey koşullu Bayes riski:** $L(\eta) = \inf_t \{-\eta\,\ell(t) - (1 - \eta)\,\ell(-t)\}$, $\eta$ değişkeninin afin fonksiyonlarının bir infimumu olarak $[0, 1]$ üzerinde içbükeydir.

<!--en:01a22bf8-->
- **Dışbükey $f$-ıraksaması üreteci:** Yoğunluk oranı $u = p(x)/q(x)$ değişkenine geçmek ($\eta = u/(u+1)$ olmak üzere), $f(1) = 0$ ile $f(u)$ fonksiyonunu $[0, \infty)$ üzerinde dışbükey yapar.

<!--en:79ffb371-->
- **Monoton eleştirmen bağlantısı $D^\star(\lambda)$:** Noktasal en uygun eleştirmen, log yoğunluk oranı $\lambda = \log(p/q)$ değerinin monoton bir fonksiyonudur.

<!--en:503e87d4-->
::: {.slide title="Standart Sınıflandırma Kayıpları ve Eleştirmen Bağlantıları"}

<!--en:077f2737-->
[Marj Kayıplarının Sınıflandırması]{.kicker}

<!--en:5c767302-->
Her marj kaybı bir $\Delta_\ell$ ıraksama açığı ve $\lambda = \log(p/q)$ oranının monoton bir **bağlantısı** olan en uygun bir $D^\star$ eleştirmeni verir:

<!--en:bb2663a3-->
| Amaç | Marj kaybı $-\ell(t)$ | Bayes riski $L(\eta)$ | Açık $\Delta_\ell(p, q)$ | En uygun bağlantı $D^\star(\lambda)$ | Uygulamadaki $G$ kaybı |

<!--en:e9743e23-->
| **Lojistik** | $\log(1 + e^{-t})$ | $H_b(\eta)$ | $\mathrm{JS}(p, q)$ | $\lambda$ | $-\log \sigma(D)$ |

<!--en:453b95cb-->
| **En küçük kareler** | $\tfrac{1}{4}(1 - t)^2$ ($t = 2D - 1$) | $\eta(1 - \eta)$ | $\tfrac{1}{8}\int \frac{(p-q)^2}{p+q}$ | $\sigma(\lambda)$ | $\tfrac{1}{2}(D - 1)^2$ |

<!--en:13da453b-->
| **Karesel menteşe** | $\max(0, 1 - t)^2$ | $4\eta(1 - \eta)$ | $\tfrac{1}{2}\int \frac{(p-q)^2}{p+q}$ | $\tanh(\lambda / 2)$ | $-D$ |

<!--en:3feeb406-->
| **Menteşe** | $\max(0, 1 - t)$ | $2\min(\eta, 1 - \eta)$ | $\mathrm{TV}(p, q)$ | $\operatorname{sign}(\lambda)$ | $-D$ |

<!--en:ea3091a9-->
::: {.slide title="Fenchel–Young Varyasyonel Sınırı (f-GAN)"}

<!--en:12f3df2b-->
[Bakışımsız ve Sınırsız Iraksamalar]{.kicker}

<!--en:0989a0db-->
- **Bakışımsız $\ell_p \neq \ell_q$ getirileri neden gereklidir:** Herhangi bir bakışımlı marj kaybı sınırlı $\Delta_\ell \le L(\frac{1}{2})$ açığına sahiptir ve ileri KL $D_{\textrm{KL}}(p \,\|\, q)$ gibi sınırsız bakışımsız ıraksamaları temsil edemez.

<!--en:f0b922d8-->
- **Fenchel eşleniği $f^*(t) = \sup_u \{ut - f(u)\}$:** $T^\star(x) = f'(p(x)/q(x))$ noktasında sıkıdır; ileri KL ($f(u) = u\log u$) için $f^*(t) = e^{t-1}$ ve $T^\star(x) = 1 + \lambda(x)$ olur.

<!--en:c6fe870e-->
::: {.slide title="Eleştirmen Bağlantı Fonksiyonlarının Ampirik Doğrulanması"}

<!--en:dd69a946-->
[2B Gauss Karışımı Karşılaştırma Ölçütü]{.kicker}

<!--en:2367903b-->
$\lambda(x) = \log(p(x)/q(x))$ ifadesinin kapalı biçimde bilindiği sabit bir 3 bileşenli 2B Gauss karışımı $q$ ($\mathrm{JS}(p, q) = 0.033$ nat) karşısında $3{,}000$ adım boyunca taze 3 katmanlı sızıntılı ReLU MLP eleştirmenleri ($2 \to 64 \to 64 \to 1$) eğitilir:

<!--en:74aa0cea-->
- **Tam bağlantı geri kazanımı:** $300$ gerçek ve $300$ üretilmiş çekim üzerinde değerlendirildiğinde eğitilen dört ağın tamamı $\lambda$ büyüklüğünün kuramsal bağlantı fonksiyonlarını izler:
  - **Lojistik:** Birim fonksiyon $D^\star(\lambda) = \lambda$,
  - **En küçük kareler:** Sigmoid $D^\star(\lambda) = \sigma(\lambda)$,
  - **Menteşe:** Basamak fonksiyonu $D^\star(\lambda) = \operatorname{sign}(\lambda)$ (her $D \in [-1, 1]$ değerinin en uygun riske ulaştığı $\lambda = 0$ yakınında daha geniş dağılmayla),
  - **İleri KL:** Kaydırılmış doğru $T^\star(\lambda) = 1 + \lambda$.

<!--en:29061718-->
::: {.slide title="İntegral Olasılık Metrikleri ve MMD"}

<!--en:a857ad5d-->
[Eleştirmen Sınıfını Kısıtlama]{.kicker}

<!--en:8ca876e0-->
$f$-ıraksamaları kısıtsız bir eleştirmeni doğrusal olmayan getirilerle eşleştirirken, **integral olasılık metrikleri (IPM'ler)** kısıtlı bakışımlı bir $\mathcal{F}$ fonksiyon sınıfı üzerinde doğrusal $\ell_p(t) = t$ ve $\ell_q(t) = -t$ getirilerini kullanır:

<!--en:4b68dbdf-->
- **IPM tanımı:**
  $$d_{\mathcal{F}}(p, q) = \sup_{T \in \mathcal{F}} \Big\{ \mathbb{E}_{x \sim p}\big[T(x)\big] - \mathbb{E}_{x' \sim q}\big[T(x')\big] \Big\}$$

<!--en:bb9ab86c-->
- **Maksimum ortalama uyuşmazlık (MMD; Gretton vd., 2012):** $\mathcal{F}$ kümesini pozitif tanımlı $k(x, x')$ çekirdeğine (örneğin Gauss RBF $e^{-\|x - x'\|^2 / (2s^2)}$) sahip bir RKHS birim yuvarı olarak seçmek, eleştirmen ağı gerektirmeyen kapalı biçimli bir karesel uzaklık verir:
  $$\mathrm{MMD}^2(p, q) = \mathbb{E}_{p,p}[k(x, \tilde{x})] + \mathbb{E}_{q,q}[k(x', \tilde{x}')] - 2\mathbb{E}_{p,q}[k(x, x')]$$

<!--en:02e91377-->
::: {.slide title="Wasserstein-1 Uzaklığı ve Lipschitz Eleştirmenleri"}

<!--en:d8b43afd-->
[En Uygun Taşıma İkiliği]{.kicker}

<!--en:539fbcd8-->
- **Kantorovich–Rubinstein ikiliği:** IPM tanık sınıfı $\mathcal{F}$ kümesini **1-Lipschitz fonksiyonlarla** ($|T(x) - T(y)| \le \|x - y\|$) kısıtlamak Toprak Taşıyıcı uzaklığı $W_1(p, q)$ büyüklüğünü geri kazanır.

<!--en:ba61fc73-->
- **Üç sinirsel dayatma mekanizması:** Ağırlık kırpma (kapasiteyi kısıtlar), WGAN-GP ışın gradyan cezası (iki taraflı birim eğim hedefi $q = p$ noktasında engel yaratır) ve spektral normalleştirme ($W \leftarrow W/\sigma_{\max}(W)$).

<!--en:d27f6b58-->
::: {.slide title="Yüksek Boyutlarda Örneklem Karmaşıklığı: MMD ve W₁"}

<!--en:e192f361-->
[İstatistiksel Ölçeklenme Tuzakları]{.kicker}

<!--en:fe432632-->
- **Sabit çekirdekli MMD (her boyutta $O(n^{-1/2})$):** Yansız U-istatistiği kestiricisi `mmd2_unbiased`, $d_x$ boyutundan bağımsız olarak parametrik $O(n^{-1/2})$ hızında yakınsar.

<!--en:1005b8a9-->
- **Ampirik $W_1$ ($d_x > 2$ için $O(n^{-1/d_x})$):** Gerçek ampirik en uygun taşıma boyut lanetinden etkilenir (Weed ve Bach, 2019); WGAN uygulamada düzgün sinirsel mimarisi parametrik bir tanık gibi davrandığı için çalışır.

<!--en:2e0aa962-->
- **Varyasyonel $f$-GAN varyans patlaması:** İleri KL ikilisinde $e^{T^\star(x')-1} = p(x')/q(x')$ terimi $\chi^2(p \,\|\, q)$ varyansına sahiptir ve bu değer $D_{\textrm{KL}}(p \,\|\, q) < \infty$ iken bile ıraksayabilir.

<!--en:2bdc7d7b-->
::: {.slide title="Ayrıklığa Karşı Anakütle Iraksaması Eğimi" layout="tight"}

<!--en:05498b2f-->
[Veriden Uzakta Gradyanlar]{.kicker}

<!--en:a9f4b9f0-->
1B birim varyanslı Gauss dağılımları $p = \mathcal{N}(0, 1)$ ve $q = \mathcal{N}(\mu, 1)$ çiftini $\mu > 0$ ayrıklığı boyunca karşılaştırmak, dağılımlar birbirinden ayrıldığında her bir anakütle ıraksamasının nasıl tepki verdiğini gösterir:

<!--en:79ac491b-->
- **Wasserstein-1 ($W_1(p, q) = \mu$):** Her $\mu$ ayrıklığında sabit birim türev $\frac{d}{d\mu}W_1 = 1$ korur.

<!--en:aba3f514-->
- **Gauss çekirdekli $\mathrm{MMD}^2$ (bant genişliği $s = 4$):**
  $$\mathrm{MMD}^2(\mu) = \frac{2s}{\sqrt{s^2 + 2}}\!\left(1 - \exp\!\left(-\frac{\mu^2}{2(s^2 + 2)}\right)\right)$$
  Eğimi Gauss kuyruğunda azalmadan önce $\mu = \sqrt{s^2 + 2} \approx 4.2$ noktasında tepe yapar.

<!--en:d4bd543e-->
- **Jensen–Shannon $\mathrm{JS}(p, q)$:** Eğimi $\mu = 1$ noktasındaki $0.20$ değerinden $\mu = 7$ noktasında $0.0013$ ve $\mu = 20$ noktasında $1.5 \times 10^{-22}$ düzeyine düşer.

<!--en:3833196c-->
::: {.slide title="Ayrık Desteklerde En Uygun Eleştirmenlerin Geometrisi"}

<!--en:d618fbea-->
[Düzgün Eleştirmenler Neden Gradyan Sağlar?]{.kicker}

<!--en:5dc8586a-->
- **Sol (Kısıtsız JS eleştirmeni $\log(p/q)$):** Her iki bulut üzerinde de sıfır uzamsal eğimle $\operatorname{supp}(p)$ üzerinde $+\infty$ ve $\operatorname{supp}(q)$ üzerinde $-\infty$ değerini alır.

<!--en:cc11939a-->
- **Orta ($W_1$ Kantorovich potansiyeli):** $q$ dağılımını $p$ dağılımına bağlayan ve boşluk boyunca sabit geri çağırıcı gradyan sağlayan birim eğimli doğrusal bir rampa.

<!--en:46e988a7-->
- **Sağ (MMD tanığı $w(x) = \mathbb{E}_p[k(x, \cdot)] - \mathbb{E}_q[k(x, \cdot)]$):** Kuyruğu $s$ bant genişliğiyle karşılaştırılabilir uzaklıklar boyunca $p$ yönüne doğru eğimlenen çekirdek tümseklerinin düzgün farkı.

<!--en:424bddb9-->
::: {.slide title="MMD ve WGAN-GP Gradyan Cezalarının Gerçekleştirimi" layout="tight"}

<!--en:8f069e89-->
[Kod Yapıtaşları]{.kicker}

<!--en:a64ac00c-->
`mmd2_loss` birkaç bant genişliği üzerinden RBF çekirdeklerini toplar; `mmd2_median` tek bir bant genişliğini birleştirilmiş mini yığının ortanca ikili uzaklığına ayarlar:

<!--en:2fc319ff-->
::: {.slide title="MMD ve WGAN-GP Gradyan Cezalarının Gerçekleştirimi (Devamı)" layout="tight"}

<!--en:8f069e89-2-->
[Kod Yapıtaşları]{.kicker}

<!--en:11f31c51-->
`gradient_penalty`, rastgele aradeğerleme noktaları $\tilde{x} = uX + (1 - u)X'$ üzerinde iki taraflı WGAN-GP cezası $(|D'(x)| - 1)^2$ ya da tek taraflı Lipschitz cezası $\max(0, |D'(x)| - 1)^2$ değerini hesaplar:

<!--en:7fa13243-->
::: {.slide title="Ayrık Başlangıçtan Eğitilen Sinirsel Eleştirmenler" layout="code"}

<!--en:eac50973-->
[Kuram ve Sinirsel Uygulama]{.kicker}

<!--en:2ba39704-->
Üretici adımı başına $5$ kez güncellenen 2 katmanlı ReLU MLP eleştirmenine karşı $\theta$ üzerinde yalın SGD kullanarak (böylece adım boyutları gradyan büyüklüklerini doğrudan yansıtır) $\theta_0 = 6.0$ noktasından başlayan 1B konum üreticisi $q_\theta = \mathcal{N}(\theta, 1)$ ($x' = \theta + z$) modeli $p = \mathcal{N}(0, 1)$ dağılımına uydurulur:

<!--en:c705792e-->
**Sonlu sinirsel eleştirmenler lojistik ve menteşe kaybı altında bile neden hareket eder:** *Kısıtsız* en uygun menteşe eleştirmeni $\operatorname{sign}(\lambda)$ her iki bulut üzerinde düz olsa da sonlu bir ReLU MLP boşluk boyunca $1.1\text{--}1.7$ eğimle doğrusal aradeğerleme yapar. Uzaktaki bir üretici, eğitilmiş eleştirmeni $x'$ noktasında sıfırdan farklı bir eğime sahip olduğunda **ve** üretici kaybı doyuma ulaşmadığında hareket eder (`logistic, NS` adım $400$ öncesinde varır; `logistic, sat.` ise $5.76$ noktasında tıkanır).

<!--en:d37035a3-->
::: {.slide title="İki Taraflı WGAN-GP Dengede Neden Hedefi Aşar?"}

<!--en:326ec756-->
[Birim Eğim Engeli Tuzağı]{.kicker}

<!--en:09522ae7-->
Her iki $W_1$ kolu da adım $500$ civarında üreticiyi $|\theta| < 0.5$ bölgesine çeker; ancak iki taraflı her `W1 + GP` çalıştırması sonrasında hedefi aşarken ($|\theta| > 1.1$, hatta $> 7$ düzeyine kadar), tek taraflı her `W1 + 1-sided GP` çalıştırması orijinin $0.06$ komşuluğuna yerleşir:

<!--en:0cef4424-->
- **Sıfır eğim engeli:** $\theta$ değeri $0$ noktasını geçtiğinde eleştirmen $D'$ eğimini negatiften pozitife çevirmelidir. İki taraflı $\gamma(|D'| - 1)^2$ cezası $D' = 0$ noktasında $\gamma$ maliyeti kestiğinden, eleştirmen ya eski eğim işaretinde hapsolur ($\theta$ değerini dışarı iter) ya da tüm gizli ReLU birimlerini öldürür (`active = 0`).

<!--en:663fe114-->
- **Tek taraflı çözüm:** $\gamma\max(0, |D'| - 1)^2$ cezası $|D'| \le 1$ olduğunda hiçbir maliyet kesmez ve $q$ dağılımı $p$ dağılımına ulaşırken eleştirmen eğiminin sıfırdan serbestçe geçmesine izin verir.

<!--en:2974f004-->
::: {.slide title="2B Gauss Karışımı Üzerinde Beş Amacın Karşılaştırılması" layout="tight"}

<!--en:0dddbda8-->
[Örtüşen Destekler Karşılaştırma Ölçütü]{.kicker}

<!--en:f2c956ec-->
Başlangıç üreticisi zaten veriyle örtüştüğünde (3 bileşenli 2B Gauss karışımında $\mathrm{JS}(p, q_0) = 0.529$ nat), üçer tohum üzerinden $6{,}000$ dönüşümlü adım boyunca beş amaç karşılaştırılır:

<!--en:b58391a0-->
- **Doyuma ulaşmayan beş amacın tamamı yakınsar:** Her kol $\mathrm{JS}(p, q_t)$ değerini $0.529$ nat düzeyinden natın birkaç binde birine veya daha altına indirir.

<!--en:77666b70-->
- **Doğrudan çoklu bant genişlikli MMD ($s \in \{0.5, 1, 2\}$):** Eleştirmen ağına ihtiyaç duymaz ve en sıkı son uyuma ($0.0001$ nat) ulaşır.

<!--en:0ae626cc-->
- **Düzgün bağlantılar ve menteşe basamak bağlantısı:** Lojistik, en küçük kareler ve karesel menteşe kayıplarının tümü $\le 0.0024$ nat düzeyine ulaşırken, süreksiz menteşe bağlantısı ($\operatorname{sign}\lambda$) biraz daha yüksekte ($0.003\text{--}0.007$ nat) düzleşir.

<!--en:d14c936c-->
::: {.slide title="2B Gauss Karışımı Üzerinde Beş Amacın Karşılaştırılması (Devamı)"}

<!--en:0dddbda8-2-->
[Örtüşen Destekler Karşılaştırma Ölçütü]{.kicker}

<!--en:a5830157-->
Her amaç ve tohum için son 2000 adımdaki ortanca JS değeri ile JS değerinin $0.1$ ve $0.01$ altına düştüğü ilk adımlar:

<!--en:4e166d4c-->
::: {.slide title="Kavram Kontrolü: Iraksamalar, Bağlantılar ve Eleştirmenler"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:8c29a79f-->
Çekişmeli amaçlara ve integral olasılık metriklerine ilişkin anlayışınızı sınayın:

<!--en:491bcea7-->
1. **Sıfır–bir kaybı ve ileri KL:** $0\text{--}1$ sınıflandırma kaybı $L(\eta) = \min(\eta, 1 - \eta)$ koşullu Bayes riskine sahiptir. Bunun Bayes risk açığı $\Delta_\ell(p, q)$ nedir ve neden negatif olmayan hiçbir bakışımlı sınıflandırma kaybı ileri KL ıraksaması $D_{\textrm{KL}}(p \,\|\, q)$ değerini hesaplayamaz?

<!--en:92b810a9-->
2. **En yüksek MMD gradyan uzaklığı:** Bant genişliği $s = 4$ olan bir Gauss RBF çekirdeği altında 1B birim Gauss dağılımları $p = \mathcal{N}(0, 1)$ ve $q = \mathcal{N}(\mu, 1)$ için $\frac{d}{d\mu}\mathrm{MMD}^2(p, q)$ gradyanı hangi $\mu$ ayrıklığında en büyüktür?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:88c853ef-->
1. $L(\frac{1}{2}) - \mathbb{E}_m[\min(\eta, 1 - \eta)]$ $= \frac{1}{2}\int |p - q|\,\frac{dx}{2}$ $= \mathbf{\frac{1}{2}\mathrm{TV}(p, q)}$ (menteşe açığının yarısı). Negatif olmayan her kayıp için $L(\eta) \ge 0$ olduğundan açığı üstten $\Delta_\ell(p, q) \le L(\frac{1}{2}) < \infty$ ile sınırlıdır; oysa $D_{\textrm{KL}}(p \,\|\, q)$ sınırsız ve bakışımsızdır.

<!--en:4ea948b9-->
2. $1 - \exp(-\mu^2 / (2(s^2 + 2)))$ ifadesinin $\mu$ değişkenine göre türevini almak $\propto \mu\exp(-\mu^2 / (2(s^2 + 2)))$ sonucunu verir; bu da $\mu = \sqrt{s^2 + 2} = \sqrt{18} \approx \mathbf{4.24}$ noktasında tepe yapar.

<!--en:1dd86c36-->
::: {.slide title="Kavram Kontrolü: Iraksamalar, Bağlantılar ve Eleştirmenler (Devamı)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:8c09a833-->
3. **Menteşe eleştirmenleri ayrık bir üreticiyi neden yine de hareket ettirir:** Kuramsal en uygun çözüm $D^\star(x) = \operatorname{sign}(\lambda(x))$ noktasında menteşe eleştirmeni karar sınırı dışında her yerde $0$ türevine sahiptir. Eğitilmiş menteşe eleştirmenimiz yine de neden $\theta_0 = 6 \to 0$ yakınsamasını sağladı?

<!--en:23db34b8-->
**Yanıt:**

<!--en:0484d819-->
3. Sonlu adımlarla eğitilen sonlu bir parçalı doğrusal ReLU ağı $+1$ değerinden $-1$ değerine süreksiz biçimde sıçramaz; iki bulut arasındaki boşluk boyunca $\approx 1.1\text{--}1.7$ eğimle doğrusal aradeğerleme yapar ve doğrusal üretici kaybı $-D(x')$ bu eğimi doğrudan $\theta$ parametresine geçirir.

<!--en:015ad4df-->
::: {.slide title="Özet: Çekişmeli Amaçlar ve Iraksamalar"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:4872bde4-->
| Amaç ailesi | Eleştirmen kaybı / kısıtı | Anakütle uyuşmazlığı | En uygun eleştirmen $D^\star$ | Ayrık desteklerde davranış |

<!--en:67097a0a-->
| **Lojistik (doyuma ulaşmayan)** | $\operatorname{softplus}(-D(x)) + \operatorname{softplus}(D(x'))$ | $\mathrm{JS}(p, q)$ ($G$, $2\,D_{\textrm{KL}}(m \,\|\, p)$ azaltır) | $\lambda(x) = \log \frac{p(x)}{q(x)}$ | Anakütle $\mathrm{JS}$ doyuma ulaşır; sinirsel eleştirmen + $w_{\textrm{ns}}$, $G$ ağını taşır |

<!--en:b0b5722e-->
| **En küçük kareler (LSGAN)** | $\frac{1}{2}(D(x) - 1)^2 + \frac{1}{2}D(x')^2$ | $\frac{1}{8}\int \frac{(p - q)^2}{p + q}$ ($\frac{1}{4}\chi^2(p \,\|\, m)$) | $\sigma(\lambda(x)) = \frac{p(x)}{p(x) + q(x)}$ | Sınırlı $\sigma(\lambda) \in (0, 1)$ bağlantısı uzak kuyruklarda düzleşir |

<!--en:879ac9d3-->
| **Menteşe / karesel menteşe** | $\max(0, 1 - D(x)) + \max(0, 1 + D(x'))$ | $\mathrm{TV}(p, q)$ (veya karesel menteşe için $\chi^2(p \,\|\, m)$) | $\operatorname{sign}(\lambda(x))$ (veya $\tanh \frac{\lambda}{2}$) | $\kappa$-Lipschitz eleştirmenle eşleştirildiğinde $2/\kappa$ uzaklığına dek doğrusal eğim |

<!--en:8a648569-->
::: {.slide title="Özet: Çekişmeli Amaçlar ve Iraksamalar (Devamı)"}

<!--en:c5a222f8-2-->
[Temel Çıkarımlar]{.kicker}

<!--en:4872bde4-2-->
| Amaç ailesi | Eleştirmen kaybı / kısıtı | Anakütle uyuşmazlığı | En uygun eleştirmen $D^\star$ | Ayrık desteklerde davranış |

<!--en:5adb6d1a-->
| **$f$-GAN ikili sınırı** | $-\mathbb{E}_p[T(x)] + \mathbb{E}_q[f^*(T(x'))]$ | Herhangi bir $f$-ıraksaması $D_f(p \,\|\, q)$ | $f'(p(x)/q(x))$ | İleri KL ($1 + \lambda$) hedeflenebilir ancak kestirici varyansı yüksektir |

<!--en:f13db22c-->
| **Çekirdek MMD** | Kapalı biçimli U-istatistiği (eleştirmen ağı yok) | RKHS yuvarında $\mathrm{MMD}^2(p, q)$ | Tanık $\mathbb{E}_p[k(x, \cdot)] - \mathbb{E}_q[k(x, \cdot)]$ | Her boyutta $O(n^{-1/2})$; $s$ bant genişliğine dek güçlü eğim |

<!--en:a339ef3e-->
| **Wasserstein-1 ($W_1$)** | $\mathbb{E}_q[T(x')] - \mathbb{E}_p[T(x)]$ + Lipschitz düz. | $W_1(p, q)$ (Toprak Taşıyıcı uzaklığı) | Kantorovich potansiyeli ($\|\nabla T^\star\| = 1$) | Tüm uzaklıklarda birim eğim; iki taraflı GP, $q = p$ noktasında hedefi aşar |
