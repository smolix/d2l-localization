<!--en:69ea020b-->
# Momentum

<!--en:8604647f-->
:numref:`sec_gd` içinde yalın gradyan inişinin kötü koşullu bir vadide neden zorlandığını görmüştük: en dik $\lambda_{\max}$ eğriliği $\eta < 2/\lambda_{\max}$ kararlılık tavanını dayatır ve $\kappa = \lambda_{\max}/\lambda_{\min}$ koşul sayısı olmak üzere en yatay $\lambda_{\min}$ yönünü adım başına en fazla $O(1/\kappa)$ oranında büzülmeye zorlar. Yalın gradyan inişi yavaştır; çünkü her adım yalnızca o andaki $\mathbf{g}_t$ gradyanına dayanır. Oysa yakın geçmişteki gradyanların öyküsü açık bir geometrik bilgi taşır: vadi tabanı boyunca ardışık gradyanlar tutarlı biçimde aynı yöne işaret ederken dik duvarlar boyunca yineleme bir yandan öbür yana aşım yaptıkça işaret değiştirir.

<!--en:06950f0c-->
:citet:`Polyak.1964`, yatay yönler boyunca kalıcı bileşenlerin birikmesi, dik yönler boyunca salınan bileşenlerin ise birbirini götürmesi için geçmiş gradyanların **hız** adı verilen üstel ağırlıklı bir toplamı boyunca adım atılmasını önerdi. Sürtünmeye karşı bir oluktan aşağı yuvarlanan ağır bir topa benzer biçimde **ağır top momentumu**, parametre başına tek bir hız tamponu saklama maliyetiyle karesel bir çanaktaki en kötü durum yineleme sayısını $O(\kappa)$ mertebesinden $O(\sqrt{\kappa})$ mertebesine indirir.

<!--en:36e5beac-->
Bu bölümde hız özyinelemesini, etkin adım büyüklüğünü, bellek zaman ölçeğini ve kritik sönümleme üzerinden $\sqrt{\kappa}$ ivmelenme yasasını inceleyeceğiz. Ardından tam yığın softmax regresyonu ve `FashionCNN` modelinin mini yığın eğitimi üzerinde momentumu sınayacak, Nesterov ileri bakışlı momentumunu tanıtacak ve $\beta$ ile $\eta$ ayarı için uygulamalı kurallar ortaya koyacağız.

<!--en:dfc60fe6-->
## Momentum Yöntemi

<!--en:46752dd1-->
### Hız ve Etkin Adım Büyüklüğü

<!--en:5b5be529-->
$t$. adımda $\mathbf{g}_t$ gradyanı (tam veya mini yığın) verildiğinde ağır top momentumu $\mathbf{v}_0 = \mathbf{0}$ ile ilklenen bir $\mathbf{v}_t$ hız vektörü tutar ve şu güncellemeyi uygular:

<!--en:e4811ab0-->
burada $\beta \in [0, 1)$ momentum katsayısıdır ($\beta = 0$ gradyan inişini geri verir). Özyinelemeyi açmak hızı tüm geçmiş gradyanların üstel ağırlıklı bir toplamı olarak ifade eder:

<!--en:7f63dedf-->
Bu ağırlıklı toplamın $\eta = 0.6$ değerinde $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$ ($\lambda_1 = 0.2, \lambda_2 = 4$) vadisinin iki koordinatına ne yaptığına bakalım: bu oran yalın gradyan inişinin $2/\lambda_2 = 0.5$ kararlılık limitinin üzerindedir ve yalın gradyan inişi $x_2$ boyunca her adımda $1 - 4(0.6) = -1.4$ çarpanıyla ıraksar. $\beta = 0.5$ momentumunu eklemek yörüngeyi kararlı kılar ve her iki koordinatı $20$ adımda orijinin $0.01$ komşuluğuna getirir:

<!--en:ae08f7d7-->
İki uç durum, momentumun neden aynı anda yatay koordinatı hızlandırıp dik koordinatı kararlı kıldığını açıklar:

<!--en:6c72fa63-->
* **Kalıcı gradyanlar (yatay taban):** Ardışık gradyanlar neredeyse sabit kaldığında ($\mathbf{g}_{t-k} \approx \mathbf{g}$) hız $\mathbf{v}_t \approx (1 + \beta + \beta^2 + \cdots)\mathbf{g} = \frac{1}{1-\beta}\mathbf{g}$ değerine ulaşır ve aşağıdaki **etkin adım büyüklüğünü** verir:
  $$\eta_\textrm{eff} = \frac{\eta}{1-\beta}.$$

<!--en:cb56143c-->
* **İşaret değiştiren gradyanlar (dik duvarlar):** Ardışık gradyanlar işaret değiştirdiğinde ($\mathbf{g}_{t-k} \approx (-1)^k \mathbf{g}$) geometrik seri $1 - \beta + \beta^2 - \cdots = \frac{1}{1+\beta}$ değerine toplanır ve adım $\frac{\eta}{1+\beta}$ etkin adım büyüklüğüne sönümlenir.

<!--en:3436c174-->
:numref:`fig_opt_momentum_gain` birim büyüklükteki gradyanlar için her iki durumu da gösterir.

<!--en:4da29d1d-->
![$\beta = 0.5$ değerinde birim $g_t$ gradyanları (gri çubuklar) için $v_t = \beta v_{t-1} + g_t$ hızı (mavi eğri). Sol: aynı işaretli gradyanlar üst üste eklenir ve $v_t$ değeri $1/(1-\beta) = 2$ sınırına yaklaşır. Sağ: zıt işaretli gradyanlar büyük ölçüde birbirini götürür ve $v_t$ genliği $1/(1+\beta) = 2/3$ olan bir salınıma yerleşir.](../img/mdl-opt-momentum-gain.svg)

<!--en:e013621c-->
$\eta = 0.6$ ve $\beta = 0.5$ değerlerinde momentum, vadi tabanı boyunca ilerlemeyi $\eta_{\text{eff}} = 0.6 / 0.5 = 1.2$ düzeyine büyütürken dik duvar boyunca salınımları $0.6 / 1.5 = 0.4 < 0.5$ düzeyine sönümler. Sonuç olarak $\lambda$ eğriliği için kararlılık tavanı $\eta\lambda < 2$ sınırından $\eta\lambda < 2(1 + \beta)$ sınırına yükselir (Alıştırma :exref:`ex_momentum-stability`).

<!--en:4f710858-->
### $\beta$ Katsayısının Zaman Ölçeği ve Mini Yığın Gürültüsü

<!--en:97ad41ef-->
$1, \beta, \beta^2, \ldots$ ağırlıklarının toplamı $1/(1-\beta)$ olduğundan hızın etkin bellek penceresi $\tau = 1/(1-\beta)$ adım, yarı ömrü ise $\log(1/2)/\log\beta$ adımdır:

<!--en:cec865dd-->
$\beta$ değerini $0.9$ düzeyinden $0.99$ düzeyine çıkarmak hem bellek ufkunu hem de $\eta_{\text{eff}} = \eta/(1-\beta)$ etkin adım büyüklüğünü on kat genişletir ($10$ adımdan $100$ adıma).

<!--en:756f357f-->
$\mathbf{g}_t = \nabla f(\mathbf{x}_t) + \boldsymbol{\xi}_t$ stokastik gradyanları altında $1/(1-\beta)$ adım üzerinden ortalama almak :numref:`sec_sgd` içindeki durağan gürültü küresini küçültür mü? Hayır: her $\boldsymbol{\xi}_t$ gürültü sarsımı $\mathbf{v}_t$ içine $1$ ağırlığıyla girer ve izleyen adımlarda $\beta^k$ hızıyla sönümlenerek toplam $\eta(1 + \beta + \beta^2 + \cdots)\boldsymbol{\xi}_t = \eta_{\text{eff}}\boldsymbol{\xi}_t$ birikimli yer değiştirmesine katkıda bulunur. Dolayısıyla eşleştirilmiş $\eta_{\text{eff}} = \eta/(1-\beta)$ etkin adım büyüklüğünde momentumlu ve momentumsuz SGD neredeyse özdeş varyanslı durağan gürültü kürelerine yerleşir (Alıştırma :exref:`ex_momentum-momentum-under-minibatch-noise`). Bu nedenle gürültü sınırlı bir çalıştırmada $\beta$ artırılırken $\eta_{\text{eff}}$ değerini sabit tutmak için $\eta$ öğrenme oranı $1 - \beta$ ile orantılı ölçeklenmelidir.

<!--en:3834eb8f-->
## İvmelenme ve Kritik Sönümleme

<!--en:7ccb4310-->
Özdeğerleri $\lambda_{\min} \le \cdots \le \lambda_{\max}$ ve koşul sayısı $\kappa = \lambda_{\max}/\lambda_{\min}$ olan bir karesel fonksiyonda hangi $(\eta, \beta)$ seçimi en uygundur? :citet:`Polyak.1964` şu seçimin

<!--en:e5dcb3f6-->
en kötü durumda adım başına aşağıdaki büzülme çarpanına ulaştığını ispatladı:

<!--en:fa1b1dbe-->
böylece $\epsilon$ göreli doğruluğuna ulaşmak için gereken adım sayısını $\frac{\kappa}{2}\log(1/\epsilon)$ değerinden $\frac{\sqrt{\kappa}}{2}\log(1/\epsilon)$ değerine indirir (:numref:`subsec_mdl-momentum-acceleration`).

<!--en:997bd433-->
Büzülme çarpanının neden $\sqrt{\beta^\star}$ değerine eşit olduğunu görmek için $\lambda$ eğrilikli bir özvektör boyunca tek boyutlu hız güncellemesinde $\eta v_t = x_t - x_{t+1}$ koyarak ikinci mertebeden doğrusal yinelemeyi elde edelim:

<!--en:c97db829-->
bu bağıntının karakteristik polinomu $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$ biçimindedir. Vieta formüllerine göre iki kökün çarpımı $z_1 z_2 = \beta$ olur. $\Delta = (1 + \beta - \eta\lambda)^2 - 4\beta$ diskriminantı pozitif olmadığında (ki bu durum $\beta \ge \beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$ olan tüm değerler için geçerlidir), kökler $\lambda$ eğriliğinden bağımsız olarak özdeş $|z_1| = |z_2| = \sqrt{\beta}$ modülüne sahip bir karmaşık eşlenik çift oluşturur (:numref:`fig_opt_critical_damping`).

<!--en:4b4a7fe1-->
![$\lambda$ eğriliği boyunca ağır top momentumunun adım başına büzülme çarpanının $\beta$ fonksiyonu olarak değişimi. Yakınsama $\beta_\textrm{c} = (1 - \sqrt{\eta\lambda})^2$ kritik sönümleme eşiğinde en hızlıdır; $\beta_\textrm{c}$ altında mod aşırı sönümlüdür, $\beta_\textrm{c}$ üzerinde ise $\sqrt{\beta}$ modülüyle salınır.](../img/mdl-opt-critical-damping.svg)

<!--en:952b3f5a-->
:eqref:`eq_momentum-optimal` ile verilen en uygun parametreler en yatay ve en dik özdeğerlerin kritik sönümleme eşiklerini birbirine eşitler: $(1 - \sqrt{\eta^\star\lambda_{\min}})^2 = (\sqrt{\eta^\star\lambda_{\max}} - 1)^2 = \beta^\star$; böylece her iki uç modu kritik biçimde sönümlerken aradaki her $\lambda \in [\lambda_{\min}, \lambda_{\max}]$ özdeğerinin eksik sönümlü karmaşık kök rejiminde kalmasını ve $\sqrt{\beta^\star}$ hızında büzülmesini sağlar.

<!--en:204174d9-->
Vadimiz üzerinde ($\kappa = 20$) :eqref:`eq_momentum-optimal` bağıntısı $\eta^\star \approx 0.668, \beta^\star \approx 0.403$ değerlerini verir; asimptotik büzülme çarpanını $0.905$ düzeyinden $\sqrt{\beta^\star} \approx 0.635$ düzeyine düşürür ve $10^{-6}$ göreli hataya ulaşma adım sayısını $139$ adımdan $40$ adıma indirir:

<!--en:9245e22c-->
Dördüncü satıra ($\eta = 0.3, \beta = 0.8$) dikkat edin: $\beta$ değerini $\beta_{\text{c}}$ kritik eşiğinin çok üzerinde seçmek her iki koordinatı da $\sqrt{0.8} \approx 0.894$ modülüyle eksik sönümlü bırakır ve yörüngenin aşım yaparak orijin çevresinde çınlamasına yol açar:

<!--en:0981e9c1-->
## Veri Üzerinde Momentum

<!--en:2c4af4d7-->
Analizimiz veri üzerinde eğitim yaparken iki ayrı rejim öngörür:

<!--en:72ed1371-->
1. **Eğrilik sınırlı rejim (doğru gradyanlar, büyük $\kappa$):** Momentum daha büyük bir $\eta_{\text{eff}}$ etkin adımına izin verir ve gereken yineleme sayısını büyük bir çarpanla düşürür.

<!--en:06afa5d5-->
2. **Gürültü sınırlı rejim (küçük mini yığınlar):** Durağan gürültü tabanını $\eta_{\text{eff}} = \eta/(1-\beta)$ belirler; bu yüzden $\beta = 0.9$ eklemek karşılaştırılabilir yakınsama hızına ulaşırken en uygun öğrenme oranını $1 - \beta = 0.1$ çarpanıyla aşağı kaydırır.

<!--en:d73ceef7-->
Fashion-MNIST üzerinde $\beta = 0$ ile $\beta = 0.9$ değerlerini (1) tam yığın softmax regresyonunda ($b = 60{,}000$, tam gradyanlar, negatif olmayan piksel yoğunlukları nedeniyle kötü koşullu) ve (2) küçük mini yığınlı ($b = 32$) `FashionCNN` (:numref:`subsec_fashioncnn`) üzerinde karşılaştırarak her iki rejimi doğruluyoruz. Önce normalleştirilmiş Fashion-MNIST tensörlerini bellek içi bir `Batches` yükleyicisi içinde hızlandırıcıya önceden yüklüyoruz:

<!--en:62d3802f-->
Ardından sıfırla ilklenmiş doğrusal `softmax_regression` modelini ve momentum parametreli SGD kurucusu `make_sgd(beta)` fonksiyonunu tanımlıyoruz:

<!--en:e63032a0-->
Şimdi her iki model için $\beta \in \{0.0, 0.9\}$ değerlerinde `grids` boyunca `d2l.lr_sweep` taramasını çalıştırıyor; her yapılandırmanın en iyi öğrenme oranını, hedef kayba ulaşma adım sayısını ve son kaybını kaydediyoruz:

<!--en:6f291a4e-->
Her iki öngörü de nicel olarak doğrulanır:

<!--en:a42eefb1-->
* Tam yığın **softmax regresyonunda** $\beta = 0.9$ momentumu eklemek en uygun öğrenme oranını $\eta = 0.125$ düzeyinden $\eta = 0.4$ düzeyine yükseltir ($\eta_{\text{eff}} = 4.0$, yani $32\times$ daha büyük etkin adım); böylece $0.5$ kaybına ulaşmak için gereken adım sayısını $6\times$ katından fazla keser ($625 \to 100$ adım) ve son kaybı $0.472$ değerinden $0.365$ değerine indirir.

<!--en:25d3708d-->
* Küçük yığınlı **`FashionCNN`** ($b = 32$) üzerinde çalıştırma gürültü sınırlıdır: en uygun öğrenme oranı $\beta = 0$ değerindeki $\eta \approx 0.1$–$0.2$ aralığından $\beta = 0.9$ değerinde $\eta \approx 0.02$–$0.04$ aralığına düşer ($\eta_{\text{eff}}$ etkin adımını $\beta = 0$ değerinin iki çarpanlı ızgarasında bir adım komşuluğunda tutan $5$–$10$ katlık bir düşüş) ve her iki yapılandırma da :numref:`sec_test_models` içindeki tek tohumlu değişim aralığı dahilinde $0.3$ kayıp eşiğine ve $0.26$–$0.30$ son kayıplarına ulaşır.

<!--en:b493bcd5-->
## Nesterov Momentumu

<!--en:768cf354-->
Eksik sönümlü çalıştırmada ($\eta = 0.3, \beta = 0.8$) ağır top momentumu minimumu aşmıştı; çünkü gradyanı hızın kendisini taşımak üzere olduğu noktada değil mevcut $\mathbf{x}_t$ konumunda hesaplıyordu. :citet:`Nesterov.1983`, gradyanın $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$ **ileri bakış noktasında** hesaplanmasını önerdi (:numref:`fig_opt_nesterov_lookahead`):

<!--en:65de7c87-->
![Aynı yineleme ve hızdan başlayan ağır top ve Nesterov momentumunun tek adımı. Ağır top momentumu gradyanı $\mathbf{x}_t$ noktasında hesaplar ve aşım yapar; Nesterov momentumu ise gradyanı $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$ ileri bakış noktasında hesaplayarak anında geri çağırıcı bir düzeltme uygular.](../img/mdl-opt-nesterov-lookahead.svg)

<!--en:814d3202-->
Gradyanı ileri bakış noktasında hesaplamak dik yön salınımlarını bastıran öngörülü bir sönümleme sağlar. Kuramsal güvenceleri de ağır top momentumundan daha geniştir. Sabit $\beta = (\sqrt{\kappa} - 1)/(\sqrt{\kappa} + 1)$ seçimiyle Nesterov momentumu yalnızca karesel fonksiyonlarda değil, her düzgün ve güçlü dışbükey fonksiyonda $\sqrt{\kappa}$ hızına ulaşır. Artan $\beta_t = (t-1)/(t+2)$ çizelgesiyle ise genel düzgün dışbükey amaç fonksiyonlarında en uygun $O(1/t^2)$ yakınsama hızını elde eder :cite:`Nesterov.2018` (:numref:`subsec_mdl-momentum-acceleration`). Burada sabit bir $\beta$ kullanıyoruz:

<!--en:db0ef59f-->
Uygulamada $\beta = 0.9$, öğrenme oranının $\eta_{\text{eff}} = \eta/(1-\beta)$ etkin adımı üzerinden ayarlandığı çoğu mimaride sağlam bir varsayılan değerdir. Bununla birlikte momentum tüm koordinatlara hâlâ tek bir skaler adım büyüklüğü uygular. Transformer'larda olduğu gibi gradyan ölçekleri katmanlar arasında mertebelerce farklılaştığında koordinat bazlı uyarlamalı ölçeklemeye ihtiyaç duyarız (:numref:`sec_adam`).

<!--en:30ac03ff-->
## Özet

<!--en:c05f895f-->
Ağır top momentumu, parametreleri $1/(1-\beta)$ bellek ufkuna sahip üstel azalan $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \mathbf{g}_t$ hızı boyunca güncelleyerek kalıcı gradyan yönlerini $\eta_{\text{eff}} = \eta/(1-\beta)$ etkin adımına büyütürken işaret değiştiren yönleri $\eta/(1+\beta)$ değerine sönümler ve kararlılık tavanını $\eta\lambda < 2(1+\beta)$ sınırına yükseltir. Koşul sayısı $\kappa$ olan karesel bir çanakta uç özdeğerleri $(\eta^\star, \beta^\star)$ noktasında kritik biçimde sönümlemek yineleme karmaşıklığını $O(\kappa)$ mertebesinden $O(\sqrt{\kappa})$ mertebesine indirir. Nesterov momentumu gradyanı $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$ ileri bakış noktasında hesaplayarak eksik sönümlü çınlamayı bastıran ve ivmelenmeyi genel düzgün dışbükey fonksiyonlara genişleten öngörülü bir sönümleme sunar. Mini yığın gürültüsü altında momentum, eşleştirilmiş $\eta_{\text{eff}} = \eta/(1-\beta)$ etkin adımında durağan gürültü küresini koruyarak eğrilik sınırlı rejimlerde büyük hızlanmalar sağlarken gürültü sınırlı rejimlerde $\eta \propto 1 - \beta$ ölçeklemesini gerektirir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:7c83754d-->
1. [code] **Momentum ve öğrenme oranı ızgarası.** `f_valley` üzerinde $\beta \in \{0, 0.25, 0.5, 0.8\}$ ve $\eta \in \{0.1, 0.3, 0.6, 1.0\}$ ızgarası boyunca $1{,}000$ adıma kadar `momentum_2d` çalıştırın. $\|\mathbf{x}_t\| \le 10^{-3}$ koşuluna (veya ıraksamaya) ulaşmak için gereken adımları tablolaştırın ve her $\eta$ değerindeki deneysel optimumu :eqref:`eq_momentum-optimal` içindeki $\beta^\star$ ile $\beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$ değerlerine karşı karşılaştırın.
   :exlabel:`ex_momentum-momentum-learning-rate-together`

<!--en:41e3027e-->
1. **Hızın gürültü-sinyal oranı.** Koordinat başına $\sigma^2$ varyanslı bağımsız ve özdeş dağılımlı sıfır ortalamalı gürültü içeren $\mathbf{g}_t = \mathbf{g} + \boldsymbol{\xi}_t$ için :eqref:`eq_momentum` içindeki $\mathbf{v}_t$ hızının $\mathbf{g}/(1-\beta)$ durağan ortalamasına ve $\sigma^2/(1-\beta^2)$ durağan varyansına sahip olduğunu, böylece hızın gürültü-sinyal oranını $\sqrt{(1-\beta)/(1+\beta)}$ çarpanıyla azalttığını gösterin.
   :exlabel:`ex_momentum-velocity-noise`

<!--en:1e1a713e-->
1. **Nesterov momentumunun eşdeğer biçimleri ve kararlılık.**
    1. Kütüphane biçimi olan $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \nabla f(\mathbf{y}_t)$, $\mathbf{y}_{t+1} = \mathbf{y}_t - \eta(\nabla f(\mathbf{y}_t) + \beta\mathbf{v}_t)$ güncellemesinin $\mathbf{y}_t = \mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$ dönüşümüyle :eqref:`eq_nesterov` ile bire bir aynı hızları ürettiğini tümevarımla gösterin.
       :exlabel:`ex_momentum-two-forms-nesterov-momentum`
    1. $0 \le \beta < 1$ için $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$ denkleminin her iki kökünün de ancak ve ancak $0 < \eta\lambda < 2(1+\beta)$ olduğunda birim çemberin kesin içinde yer aldığını :eqref:`eq_momentum-recurrence` üzerinden ispatlayın.
       :exlabel:`ex_momentum-stability`

<!--en:9dc3878e-->
1. **Üstel ortalamalı momentum biçimi.** :eqref:`eq_momentum` güncellemesini Adam içinde (:numref:`sec_adam`) kullanılan normalleştirilmiş EMA biçimi $\mathbf{m}_t = \beta\mathbf{m}_{t-1} + (1-\beta)\mathbf{g}_t$, $\mathbf{x}_{t+1} = \mathbf{x}_t - \alpha\mathbf{m}_t$ ile karşılaştırın. $\mathbf{m}_t = (1-\beta)\mathbf{v}_t$ olduğunu ve dolayısıyla $\alpha = \eta/(1-\beta) = \eta_{\text{eff}}$ seçildiğinde her iki yörüngenin çakıştığını gösterin.
   :exlabel:`ex_momentum-averaged-form`

<!--en:7487ec2a-->
1. [code] **Yığın boyutları genelinde mini yığın gürültüsü altında momentum.** ●
    1. Gürültülü gradyanı $g_t = \lambda x_t + \xi_t$ olan $f(x) = \frac{\lambda}{2}x^2$ üzerinde $\alpha\lambda \in \{0.05, 0.2\}$ için $\alpha$ adım büyüklüğündeki yalın SGD'nin durağan yineleme varyansını $\eta = (1-\beta)\alpha$ değerindeki momentumla ($\beta = 0.9$) karşılaştırın.
    1. Eşleştirilmiş $\eta/(1-\beta) = 0.2$ etkin adımında $\beta \in \{0, 0.9\}$ ve $b \in \{32, 500, 6000\}$ yığın boyutlarıyla `d2l.FashionCNN` modelini $1{,}000$ adım eğitin; ardından yığın boyutu eğrilik sınırlı rejime girecek kadar büyüdüğünde momentumun eğitimi hızlandırdığını doğrulamak için $b = 6000$ değerinde $\eta$ oranını tarayın.
   :exlabel:`ex_momentum-momentum-under-minibatch-noise`

<!--en:e6b11b68-->
[Tartışmalar](https://d2l.discourse.group/t/1070)

<!--en:3183d2d1-->
[Tartışmalar](https://d2l.discourse.group/t/1071)

<!--en:93649e9b-->
Momentum ve Nesterov hızlandırılmış gradyanı<br>**hız özyinelemesi · etkin adım büyüklüğü · bellek zaman ölçeği · kritik sönümleme ve √κ ivmelenmesi · Nesterov ileri bakışı**

<!--en:67a6068e-->
::: {.slide title="Belleksiz Gradyan İnişi Vadilerde Neden Zorlanır?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:f8aa5735-->
- **Belleksiz $O(\kappa)$ darboğazı:** $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ ($\kappa = 20$) üzerinde yalın gradyan inişi zamansal gradyan hizalanmasını göz ardı ettiği için $1\%$ hataya $47$ adımda ($10^{-6}$ hataya $139$ adımda) ulaşır:
  - **Yatay taban boyunca ($x_1$):** Gradyanlar **kalıcı biçimde aynı yöne** işaret eder.
  - **Dik duvarlar boyunca ($x_2$):** Gradyanlar her adımda **işaret değiştirir**.

<!--en:f6ba3323-->
- **Polyak'ın ağır top fikri (1964):** Taban gradyanlarının birbirini güçlendirmesi ve duvar salınımlarının birbirini götürmesi için üstel azalan bir hız toplamı biriktirin.

<!--en:cbe9da60-->
::: {.slide title="Ağır Top Momentumu: Hız Özyinelemesi"}

<!--en:90578f94-->
[Güncelleme Denklemleri]{.kicker}

<!--en:6eb13c6c-->
- **Hız güncellemesi ($\beta \in [0, 1)$, $\mathbf{v}_0 = \mathbf{0}$):**
  $$\mathbf{v}_t = \beta\,\mathbf{v}_{t-1} + \mathbf{g}_t, \qquad \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\,\mathbf{v}_t$$

<!--en:e57229d9-->
- **Açılmış geometrik geçmiş:**
  $$\mathbf{v}_t = \sum_{k=0}^{t-1} \beta^k \mathbf{g}_{t-k}$$

<!--en:6b6f9187-->
- **Fiziksel benzetme:** $\tau = \frac{1}{1-\beta}$ bellek penceresi boyunca $\beta$ eylemsizliği ve $1 - \beta$ viskoz sürtünmesiyle $f(\mathbf{x})$ yüzeyinden aşağı yuvarlanan ağır bir top.

<!--en:c0c59793-->
::: {.slide title="Momentum Iraksayan Bir Öğrenme Oranını (η = 0.6) Kararlı Kılar"}

<!--en:06892055-->
[Vadi Yörüngesi]{.kicker}

<!--en:2751cbb9-->
- $\eta = 0.6 > 2/\lambda_2 = 0.5$ değerinde yalın gradyan inişi dik duvar boyunca şiddetle ıraksar; çünkü $x_2$ her adımda $1 - 4(0.6) = -1.4$ ile çarpılır ($1.4^{20} \approx 837$).

<!--en:c4df96af-->
- *Bire bir aynı* $\eta = 0.6$ değerinde **$\beta = 0.5$** ile ağır top momentumu eklemek enine duvar salınımını sönümler ve her iki koordinatı **$20$ adımda** orijinin $1\%$ komşuluğuna indirir.

<!--en:28f1efb2-->
- **Görünürdeki paradoks:** Geçmiş gradyanları toplamak vadi tabanı boyunca toplam adım uzunluğunu büyütür; peki aynı anda dik duvarı nasıl *kararlı kılar*?

<!--en:7f9bd9ad-->
::: {.slide title="Kalıcı Büyütme ve İşaret Değiştiren Sadeleşme"}

<!--en:40756f41-->
[Etkin Adım Büyüklüğü]{.kicker}

<!--en:3e80f0a4-->
- **Kalıcı taban modu ($\mathbf{g}_{t-k} \approx \mathbf{g}$):** $\sum_{k \ge 0}\beta^k = \frac{1}{1-\beta}$ geometrik toplamı **$\eta_{\text{eff}} = \frac{\eta}{1-\beta}$** etkin adımını verir ($\eta=0.6, \beta=0.5$ için $1.2$).

<!--en:69850254-->
- **İşaret değiştiren duvar modu ($\mathbf{g}_{t-k} \approx (-1)^k\mathbf{g}$):** $\sum_{k \ge 0}(-\beta)^k = \frac{1}{1+\beta}$ almaşık toplamı adımı **$\eta_{\text{alt}} = \frac{\eta}{1+\beta}$** değerine sönümler ($0.4 < 0.5$, kararlı).

<!--en:fe9c9156-->
- **Genişletilmiş kararlılık tavanı:** $\eta\lambda_{\max} < 2(1+\beta)$ koşulu yalın gradyan inişinden $\frac{1+\beta}{1-\beta}$ kat daha büyük taban adımlarının önünü açar.

<!--en:5edae217-->
::: {.slide title="Momentum Kararlılık Tavanını Nasıl Genişletir?"}

<!--en:d67b5088-->
[Kararlılık ve En Yüksek Hızlanma]{.kicker}

<!--en:b5beaac6-->
İşaret değiştiren bir $x_t \propto (-1)^t$ modu sönümlenmiş $\frac{\eta}{1+\beta}$ adım büyüklüğünü gördüğünden $\frac{\eta}{1+\beta}\lambda < 2$ kararlılık eşiği $1 + \beta$ çarpanı kadar yükselir:

<!--en:e9fabbcd-->
| Optimize edici | İşaret değiştiren adım büyüklüğü | $\lambda$ eğriliği için kararlılık tavanı | Vadideki tavan ($\lambda_{\max} = 4$) | En büyük kararlı taban adımı $\eta_{\text{eff}}$ |

<!--en:5e33461b-->
| **Yalın gradyan inişi ($\beta = 0$)** | $\eta$ | $\eta\lambda < 2$ | $\eta < 0.50$ | $0.50$ |

<!--en:a3595806-->
| **Ağır top momentumu ($\beta$)** | $\frac{\eta}{1 + \beta}$ | **$\eta\lambda < 2(1 + \beta)$** | $\eta < 0.75$ ($\beta = 0.5$ için) | **$\frac{2(1+\beta)}{(1-\beta)\lambda_{\max}} = 1.50$** ($\beta = 0.5$ için) |

<!--en:38ec5240-->
- $\beta = 0.5$ değerinde momentum, vadi tabanı boyunca yalın gradyan inişinin en büyük kararlı adımından $\frac{1+\beta}{1-\beta} = 3\times$ kata kadar daha büyük bir etkin adım atabilir.

<!--en:eb90c4db-->
::: {.slide title="β Katsayısının Bellek Zaman Ölçeği ve Yarı Ömrü"}

<!--en:69562191-->
[Üstel Ufuk]{.kicker}

<!--en:63e6d8af-->
- $1, \beta, \beta^2, \ldots$ geometrik ağırlıklarının toplamı $\frac{1}{1-\beta}$ olduğundan hız, gradyanların karakteristik bir **bellek penceresi** üzerinden ortalamasını alır:
  $$\tau = \frac{1}{1 - \beta} \text{ steps}$$

<!--en:a0ba2b60-->
- **Yarı ömür:** Bir gradyanın $\beta^k$ ağırlığı $k_{1/2} = \frac{\ln 0.5}{\ln\beta} \approx 0.693\,\tau$ adım sonra $0.5$ değerine düşer ve ilk $\tau$ adım her zaman toplam ağırlığın $1 - \beta^{1/(1-\beta)} \approx 1 - e^{-1} \approx 63\text{--}75\%$ kadarını yakalar.

<!--en:1aa8dffe-->
- $\beta$ değerini $0.9 \to 0.99$ aralığında kaydırmak hem $\tau$ hem de $\eta_{\text{eff}}$ büyüklüğünü **on kat** genişletir ($10 \to 100$ adım).

<!--en:02b8cece-->
::: {.slide title="Mini Yığın Gürültüsü Altında Momentum: Aynı Gürültü Tabanı"}

<!--en:9ba355d1-->
[Stokastik Gürültüyle Etkileşim]{.kicker}

<!--en:600f704d-->
- **Tek bir $\boldsymbol{\xi}_t$ gürültü darbesinin toplam itkisi:** $\mathbf{v}_{t+k}$ içinde $\beta^k$ ağırlığıyla sürer ve toplam birikimli yer değiştirmeye şu katkıyı yapar:
  $$-\eta\,(1 + \beta + \beta^2 + \cdots)\,\boldsymbol{\xi}_t = -\frac{\eta}{1 - \beta}\,\boldsymbol{\xi}_t = -\eta_{\text{eff}}\,\boldsymbol{\xi}_t$$

<!--en:bd79a7bc-->
- **Eşleştirilmiş $\eta_{\text{eff}}$ değerinde bedava gürültü küresi küçülmesi yoktur:** Momentum her gürültü darbesini $\tau = \frac{1}{1-\beta}$ adıma yayar ve $\eta_{\text{eff}}$ adım büyüklüğündeki yalın SGD ile aynı durağan varyansa yerleşir.

<!--en:4b82e2b8-->
- **Ayar kuralı:** Gürültü sınırlı bir çalıştırmada $\beta = 0.9$ etkinleştirilirken $\eta$ oranını $1 - \beta = 0.1$ çarpanıyla küçültün.

<!--en:f346caa3-->
::: {.slide title="En Uygun Karesel İvmelenme: O(κ) Mertebesinden O(√κ) Mertebesine"}

<!--en:b8b673ae-->
[Polyak İvmelenme Yasası]{.kicker}

<!--en:e23f921f-->
- **Polyak'ın en uygun ayarı (1964):**
  $$\eta^\star = \frac{4}{\left(\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}}\right)^2}, \qquad \beta^\star = \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^2$$

<!--en:f4d030ad-->
- **$O(\kappa)$ adımdan $O(\sqrt{\kappa})$ adıma:** Büzülme $\frac{\kappa-1}{\kappa+1} \approx 1 - \frac{2}{\kappa}$ (yalın gradyan inişi) düzeyinden **$\sqrt{\beta^\star} = \frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1} \approx 1 - \frac{2}{\sqrt{\kappa}}$** düzeyine iyileşir ($\kappa = 1{,}400$ için $37\times$ daha az adım).

<!--en:6a7365e2-->
- **Neden $\sqrt{\beta}$?** $\beta \ge \beta_{\text{c}}(\lambda) = (1-\sqrt{\eta\lambda})^2$ için $z_1, z_2$ karakteristik kökleri $z_1 z_2 = \beta \implies |z| = \sqrt{\beta}$ sağlayan karmaşık eşleniklerdir.

<!--en:235f7ca8-->
::: {.slide title="İkinci Mertebeden Yineleme ve √β Karmaşık Kök Yasası"}

<!--en:8a09bacf-->
[Büzülme Neden √β Değerine Eşittir?]{.kicker}

<!--en:b5780800-->
Neden *tüm* ara özmodlar kendi $\lambda$ eğriliklerinden bağımsız olarak bire bir aynı $\sqrt{\beta^\star}$ hızında büzülür?

<!--en:72a44218-->
- $\lambda$ eğrilikli bir özvektör boyunca ($g_t = \lambda x_t$), $x_{t+1} = x_t - \eta(\beta v_{t-1} + \lambda x_t)$ içine $\eta v_{t-1} = x_{t-1} - x_t$ koymak ikinci mertebeden doğrusal bir yineleme verir:
  $$x_{t+1} - (1 + \beta - \eta\lambda)\,x_t + \beta\,x_{t-1} = 0$$

<!--en:ca33077d-->
- **Karakteristik polinom:** $x_t = z^t$ denendiğinde $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$ denklemi elde edilir ve iki kökü Vieta çarpım formülü **$z_1 z_2 = \beta$** bağıntısını sağlar.

<!--en:28a82da9-->
- **Karmaşık eşlenik rejimi:** $\Delta = (1 + \beta - \eta\lambda)^2 - 4\beta \le 0$ diskriminant koşulu sağlandığı sürece (ki $\beta \ge \beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$ olan tüm değerlerde geçerlidir), $z_1, z_2 = z_1^*$ kökleri özdeş modüllü karmaşık eşleniklerdir:
  $$|z_1| = |z_2| = \sqrt{z_1 z_2} = \sqrt{\beta}$$

<!--en:e212d813-->
::: {.slide title="Aşırı Sönümlü, Kritik Sönümlü ve Eksik Sönümlü Modlar"}

<!--en:688a5219-->
[Kritik Sönümleme Geometrisi]{.kicker}

<!--en:17ef1ef4-->
- **$\lambda$ eğrilikli bir mod için üç sönümleme rejimi:**
  - **Aşırı sönümlü ($\beta < \beta_{\text{c}}$):** İki ayrı gerçel kök; büyük kök salınmadan yavaşça sıfıra sürünür.
  - **Kritik sönümlü ($\beta = \beta_{\text{c}} = (1 - \sqrt{\eta\lambda})^2$):** Kökler $z_1 = z_2 = \sqrt{\beta_{\text{c}}}$ noktasında çakışır ve ilgili mod için mümkün olan en hızlı büzülmeyi verir.
  - **Eksik sönümlü ($\beta > \beta_{\text{c}}$):** Karmaşık kökler salınır ve $\sqrt{\beta}$ zarf hızında sönümlenir.

<!--en:b6822252-->
- **Polyak'ın en uygun $(\eta^\star, \beta^\star)$ ayarı**, $\lambda_{\min}$ ve $\lambda_{\max}$ kritik eşiklerini birbirine eşitler: $(1 - \sqrt{\eta^\star\lambda_{\min}})^2 = (\sqrt{\eta^\star\lambda_{\max}} - 1)^2 = \beta^\star$.

<!--en:6cf99f82-->
::: {.slide title="κ = 20 Vadisi Üzerinde Nicel Doğrulama"}

<!--en:adf60e20-->
[40 Adım ve 139 Adım]{.kicker}

<!--en:64d83061-->
- Vadimiz üzerinde ($\lambda_1 = 0.2, \lambda_2 = 4.0, \kappa = 20$):
  - En uygun ayar $\eta^\star \approx 0.668$ ve $\beta^\star \approx 0.403$ değerlerini verir.
  - Adım başına büzülme çarpanı $0.905$ (yalın gradyan inişi) düzeyinden $\sqrt{\beta^\star} \approx 0.635$ düzeyine düşer.
  - Göreli hatada $10^{-6}$ düzeyine ulaşma adımları **$139$ adımdan $40$ adıma** inerek **$3.5\times$** azalır.

<!--en:72f9cc3a-->
::: {.slide title="β Kritik Sönümlemeyi Aştığında Eksik Sönümlü Çınlama"}

<!--en:6c368af7-->
[Aşım Tehlikesi]{.kicker}

<!--en:287e88b7-->
- $\eta = 0.3$ değerinde $\beta = 0.8$ seçersek, yani her iki koordinatın kritik sönümleme eşiklerinin ($\beta_{\text{c}}(\lambda_1) = 0.57, \beta_{\text{c}}(\lambda_2) = 0.01$) çok üzerine çıkarsak ne olur?

<!--en:aec81681-->
- Her iki koordinat da $\sqrt{0.8} \approx 0.894$ modülüyle eksik sönümlü karmaşık kök rejiminin derinliklerinde kalır (yalın gradyan inişinin $0.905$ hızından ancak biraz daha hızlı).

<!--en:09ac7d43-->
- Hız $\tau = \frac{1}{1-0.8} = 5$ adımlık yokuş aşağı itkiyi hatırladığından yineleme orijini aşar ve her iki eksen boyunca ileri geri çınlar.

<!--en:8ff6b868-->
::: {.slide title="Gerçek Veride İki Rejim: Eğrilik ve Gürültü"}

<!--en:eb9c79b3-->
[Fashion-MNIST Üzerinde Deneysel Sınama]{.kicker}

<!--en:5c602bb3-->
Kuramımız Fashion-MNIST üzerinde $\beta = 0$ ve $\beta = 0.9$ karşılaştırıldığında birbirine zıt iki sonuç öngörür:

<!--en:7e278928-->
- **1. Eğrilik sınırlı (tam yığın softmax regresyonu, $b = 60{,}000$):** Tam gradyanlar, kötü koşullu piksel kovaryansı. $\beta = 0.9$ eklemek en uygun etkin adımı $32\times$ yükseltir ($\eta_{\text{eff}}: 0.125 \to 4.0$) ve $0.5$ kaybına ulaşma adımlarını **$6.25\times$** keser ($625 \to 100$ adım).

<!--en:19986031-->
- **2. Gürültü sınırlı (`FashionCNN`, küçük yığın $b = 32$):** En uygun $\eta$, $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$ oranını korumak üzere $\sim 10\times$ düşer ($0.2 \to 0.02$) ve benzer adım sayıları ile kayıplarda tamamlanır.

<!--en:ead647db-->
::: {.slide title="Nesterov Hızlandırılmış Gradyanı: İleri Bakış Düzeltmesi"}

<!--en:f3f0260d-->
[Öngörülü Sönümleme]{.kicker}

<!--en:8081036d-->
- Eksik sönümlü ağır top momentumu neden aşım yapmıştı? Çünkü $\nabla f(\mathbf{x}_t)$ gradyanını $-\eta\beta\mathbf{v}_{t-1}$ momentum adımının kendisini taşımak üzere olduğu yerde değil, mevcut konumda hesaplamıştı.

<!--en:8ada0986-->
- **Nesterov momentumu (1983)** gradyanı $\tilde{\mathbf{x}}_t = \mathbf{x}_t - \eta\beta\,\mathbf{v}_{t-1}$ **ileri bakış noktasında** hesaplar:
  $$\mathbf{v}_t = \beta\,\mathbf{v}_{t-1} + \nabla f(\mathbf{x}_t - \eta\beta\,\mathbf{v}_{t-1})$$

<!--en:3036a06c-->
- İleri bakışlı eğrilik değerlendirmesi aşım gerçekleşmeden *önce* hızı frenler ve $\beta_t = (t-1)/(t+2)$ çizelgesiyle genel düzgün dışbükey fonksiyonlarda en uygun $O(1/t^2)$ hızına ulaşır.

<!--en:3af6bc90-->
::: {.slide title="Nesterov İleri Bakışı Eksik Sönümlü Çınlamayı Bastırır"}

<!--en:3f8bb317-->
[Ağır Top ve Nesterov]{.kicker}

<!--en:d454abae-->
- Vadide bire bir aynı eksik sönümlü hiperparametrelerde ($\eta = 0.3, \beta = 0.8$) Nesterov momentumunu çalıştırmak anında öngörülü sönümlemeyi gösterir:
  - Dik duvar boyunca $x_2$ salınımı $20$ adım içinde $|x_2| < 10^{-4}$ altına sönümlenir (ağır top altında $-0.25$ iken).
  - Boyuna eksen $x_1$ üzerindeki aşım neredeyse yarı yarıya azalır.

<!--en:48251e3d-->
- Uygulamada $\beta = 0.9$ (ağır top veya Nesterov ileri bakışıyla), $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$ üzerinden ayarlanan standart bir varsayılan değerdir.

<!--en:60ba1718-->
::: {.slide title="Kavram Kontrolü: Etkin Adım, Zaman Ölçekleri ve √κ"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:5cce3512-->
Her momentum senaryosu için nicel yanıtı hesaplayın:

<!--en:44281f24-->
1. **$\beta$ değiştiğinde $\eta$ oranını ayarlamak:** Bir mini yığın SGD çalıştırması $\beta = 0.9$ ile $\eta = 0.02$ değerinde iyi eğitiliyor. Momentumu $\beta = 0.98$ değerine çıkarırsanız hangi $\eta$ öğrenme oranı $\eta_{\text{eff}}$ etkin adım büyüklüğünü ve durağan gürültü küresini korur ve $\tau$ bellek penceresi nasıl değişir?

<!--en:0e4a1be0-->
2. **$\sqrt{\kappa}$ ivmelenmesi:** Koşul sayısı $\kappa = 10{,}000$ olan bir karesel fonksiyonda en uygun $\beta^\star$ momentumu nedir ve en uygun momentum hatayı $10^{-2}$ çarpanı kadar küçültmek için gereken adım sayısını en uygun yalın gradyan inişine kıyasla hangi çarpanla düşürür?

<!--en:9b831269-->
3. **Yığın boyutu geçişi:** $\beta = 0.9$ eklemek neden tam yığın softmax regresyonunda ($b = 60{,}000$) adım sayısını $6\times$ kestiği halde $b = 32$ değerindeki `FashionCNN` üzerinde kesmedi?

<!--en:a5a47016-->
::: {.slide title="Kavram Kontrolü: Etkin Adım, Zaman Ölçekleri ve √κ (Yanıtlar)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:50b29342-->
1. $\beta = 0.9$ değerinde $\eta_{\text{eff}} = \frac{0.02}{1 - 0.9} = 0.2$ ve $\tau = 10$ adımdır. $\beta = 0.98$ ($1 - \beta = 0.02$) değerinde $\eta_{\text{eff}} = 0.2$ oranını korumak **$\eta = 0.2 \times 0.02 = 0.004$** ($5\times$ daha küçük) seçmeyi gerektirir; bu sırada bellek penceresi **$10 \to 50$ adıma çıkarak $5\times$** genişler.

<!--en:b4b6c3b9-->
2. $\sqrt{\kappa} = 100$ olduğundan **$\beta^\star = (99/101)^2 \approx 0.9608$** bulunur ve gerekli adım sayısı **$\frac{\kappa}{\sqrt{\kappa}} = \sqrt{\kappa} = 100\times$** azalır ($23{,}000$ adım karşısında $\approx 230$ adım).

<!--en:0dedd414-->
3. $b = 32$ değerinde eğitim **gürültü sınırlıdır** ($b \ll b_{\text{crit}}$), dolayısıyla $\eta_{\text{eff}}$ değerini gürültü küresi sınırlar; tam yığında ($b = 60{,}000$) ise gradyan gürültüsü sıfırdır ve eğitim **eğrilik sınırlıdır**, böylece momentumun $32\times$ daha büyük $\eta_{\text{eff}}$ adımı devreye girer.

<!--en:5126529b-->
::: {.slide title="Özet: Ağır Top ve Nesterov Momentumu"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:0382e49d-->
| Kavram / kural | Matematiksel ifade | Temel özellik | Uygulama ilkesi |

<!--en:90440225-->
| **Ağır top hızı** | $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \mathbf{g}_t,\; \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\mathbf{v}_t$ | $\sum_{k=0}^{t-1} \beta^k \mathbf{g}_{t-k}$ toplamına açılır | Varsayılan $\beta = 0.9$; parametre başına 1 durum tamponu ekler |

<!--en:71cf2ec9-->
| **Etkin adım ve pencere** | $\eta_{\text{eff}} = \frac{\eta}{1-\beta},\quad \tau = \frac{1}{1-\beta}$ | Almaşık adımları $\frac{\eta}{1+\beta}$ düzeyine sönümler; tavan $\eta\lambda < 2(1+\beta)$ | Gürültü altında $\beta$ değişirken $\eta \propto (1-\beta)$ ölçekleyin |

<!--en:ce449060-->
| **Kritik sönümleme ve $\sqrt{\kappa}$** | $\beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2,\; \rho^\star = \frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}$ | $\beta \ge \beta_{\text{c}}$ için karmaşık köklerin modülü $|z| = \sqrt{\beta}$ olur | Eğrilik sınırlı adım karmaşıklığını $O(\kappa)$ mertebesinden $O(\sqrt{\kappa})$ mertebesine indirir |

<!--en:fc134325-->
| **Nesterov ileri bakışı** | $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \nabla f(\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1})$ | Eğriliği öngörülen $\tilde{\mathbf{x}}_t$ konumunda hesaplar | Eksik sönümlü çınlamayı bastırır; Muon yönteminin temelini oluşturur (§{sec_muon}) |
