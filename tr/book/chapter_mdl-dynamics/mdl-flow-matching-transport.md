<!--en:472a0b2c-->
# Akış Eşleştirme ve Optimal Taşıma

<!--en:45ee1652-->
Önceki bölümün örnekleyicileri skoru adım başına bir kez, ters zincir için bin kez ve onun deterministik uzun adımları için birkaç düzine kez çağırır. Bu kadar çok adıma ihtiyaç duymalarının nedeni, gürültüden veriye giden yolların eğri olması ve bir çözücünün eğri bir yolu ancak kısa parçalar halinde izleyebilmesidir. Bu yolları kimse tasarlamadı; gürültü ekleme süreciyle birlikte geldiler. Gürültüden veriye giden yolu kendimiz seçebilir ve bir çözücünün uzun adımlar atabileceği bir yol belirleyebilir miyiz?

<!--en:d3cf585e-->
$-2$ ve $+2$ noktalarında iki veri noktası ve bunların üzerinde sonlanması gereken bir Gauss gürültü bulutu düşünün. Her parçacık kendi noktasına doğru sabit süratle düz bir doğru boyunca hareket etseydi, birim uzunlukta tek bir Euler adımı onu tam olarak oraya taşırdı. Ne var ki hız alanı, konum ve zamanın tek bir fonksiyonudur. Farklı noktalara yönelmiş parçacıklar aynı yerden geçer ve oradaki alan yalnızca tek bir yönü gösterebilir.

<!--en:666805ff-->
Akış eşleştirme (flow matching) :cite:`Lipman.Chen.BenHamu.ea.2022` ve doğrultulmuş akış (rectified flow) :cite:`Liu.Gong.Liu.2022` gerçekten de bu seçimi yapar: yolu önceden belirler ve yalnızca kütleyi bu yol boyunca taşıyan hızı öğrenir. Hangi yolların en düşük maliyetli olduğu ise çok daha eski bir sorudur: *optimal taşıma* problemi. Gaspard Monge bu soruyu 1781'de bir toprak yığınını bir çukura taşıma bağlamında sormuştur; karesel uzaklık altında en düşük maliyetli hareketin tam da az önce dilediğimiz hareket, yani her parçacığın sabit süratle düz bir doğru üzerinde ilerlemesi olduğu ortaya çıkar :cite:`McCann.1997,Benamou.Brenier.2000`.

<!--en:dbeef422-->
Basit parçalardan birleştirilmiş herhangi bir yolun hızını tek bir regresyon eğitir; çünkü bu hız parçacıklar üzerinden alınan bir ortalamadır ve en küçük kareler yöntemi ortalamaları öğrenir (:numref:`sec_mdl-flow-matching`). Düz parçalar yine de eğri bir akış verir. Gürültüyü veriyle yeniden eşleştirmek akışı düzleştirir (:numref:`sec_mdl-rectified-flow`) ve optimal taşıma bu yeniden eşleştirmenin neyi hedeflediğini söyler (:numref:`sec_mdl-ot-connection`). İki kısım ikinci bir okumaya bırakılabilir: :numref:`sec_mdl-score-velocity-dictionary` içindeki Gauss yolu tanımını izleyen skor, gürültü ve hız arasındaki dönüşümler ile :numref:`sec_mdl-sampling-learned-dynamics` kapsamındaki çözücü karşılaştırması.

<!--en:bbd7cd40-->
::: {.callout-important title="Tek bir saat"}

<!--en:ea79e332-->
Zaman, önceki bölümde olduğu gibi $t = 0$ anındaki veriden artık $t = 1$ anında bulunan gürültüye doğru akar. Bu kural hem skorlar hem de hızlar için geçerlidir: eğitim veriye zamanda ileri doğru gürültü ekler ve her örnekleyici $t = 1$ anından $t = 0$ anına doğru integral alır.

<!--en:6040110b-->
Bu bölümde atıf yapılan akış eşleştirme makaleleri ve kodları zamanı ters yönde, $0$ anındaki gürültüden $1$ anındaki veriye doğru çalıştırır (:numref:`fig_mdl-dyn-time-conventions`). Bir formülü onlarınkiyle karşılaştırmak için onların $t$ değişkeni yerine $1 - t$ koyun, onların $\mathbf{x}_0$ gürültüsünü bizim $\boldsymbol{\epsilon}$ değişkenimiz ve onların $\mathbf{x}_1$ verisini bizim $\mathbf{x}_0$ değişkenimiz olarak okuyun ve her hızın işaretini ters çevirin.

<!--en:dda09edd-->
![Tek bir saat ve makalelerin saati. Bu kitap (üst kısımda) veriyi $t = 0$ anına ve gürültüyü $t = 1$ anına koyar, veriye zamanda ileri doğru gürültü ekler ve bir skoru ya da hızı $1$ değerinden $0$ değerine entegre ederek örnekleme yapar. Akış eşleştirme makaleleri (alt kısımda) gürültüyü $0$ anına ve veriyi $1$ anına koyar ve ileri yönde örnekleme yapar. Uç nokta yoğunlukları aynıdır; $t \mapsto 1 - t$ dönüşümü bir saati diğerine çevirir ve her hızın işaretini tersine çevirir.](../img/mdl-dyn-time-conventions.svg)

<!--en:8ded8d2d-->
Veri $\mathbf{x}_0 \sim p_0$ ile gösterilir ve $p_t$, $p_0$ dağılımından $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ gürültüsüne uzanan bir yoğunluk yoludur. Gürültü ucundan alınan bir örneğin iki adı vardır: önceki bölümde olduğu gibi Gauss gürültüsü olduğunda $\boldsymbol{\epsilon}$ ve herhangi iki uç nokta dağılımı için geçerli olan eşleştirme ifadelerinde $\mathbf{x}_1$.

<!--en:88d3a2a1-->
## Akış Eşleştirme

<!--en:151e5647-->
### Olasılık Yolları ve Hız Alanları

<!--en:3446f349-->
Difüzyon, yolunu bir gürültü ekleme sürecinden almış ve ardından bu süreci geriye doğru çalıştırmak için skoru öğrenmek zorunda kalmıştı. Burada yolu seçmek bize aittir. Bir **olasılık yolu**, $p_0$ veri ve $p_1$ gürültü olmak üzere $(p_t)_{t \in [0, 1]}$ yoğunluk ailesidir. Bir $\mathbf{u}_t$ hız alanı ile yol çifti, bir hız alanının taşıdığı yoğunluğun net kütle girişiyle değiştiğini söyleyen :numref:`sec_mdl-continuity-equation` kapsamındaki süreklilik denklemini sağlıyorsa bu hız alanı söz konusu yolu *üretir*:

<!--en:3c8c5ff5-->
Bu durumda Lipschitz bir alan için, $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x})$ denklemini $t = 1$ anındaki bir $p_1$ örneğinden $t = 0$ anına kadar entegre etmek, her anda bir $p_t$ örneği ve $t = 0$ anında bir veri örneği verir. Yöne dikkat edin. Alan, gürültü eklemenin ilerlediği yöne, yani veriden gürültüye doğru işaret eder; örnekleyici ise buna ters yönde adım atar. Bir $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ ağı $\mathbf{u}_t$ alanına yaklaşıyorsa üretim, gürültüden başlayan bir ODE çözümüdür. Böyle bir model, zamanda geriye doğru çalıştırılan sürekli normalleştirici akıştır (:numref:`sec_mdl-continuous-normalizing-flows`): $t = 1$ anından $t = 0$ anına akış haritası üreteci oluşturur. Akış eşleştirme bu modeli ODE'yi tek bir kez bile çözmeden eğitir. Doğal amaç fonksiyonu **akış eşleştirme kaybıdır**:

<!--en:0aaf1a93-->
Bu ifade, ağın gerçek hıza karşı zaman ve bulut üzerinden ortalaması alınmış ortalama karesel hatasıdır. Olduğu haliyle işe yaramaz; çünkü hesaplayamadığımız bir alan üzerinde regresyon yapar: $\mathbf{u}_t$ tüm veri dağılımına bağlıdır.

<!--en:2b033149-->
Bu nedenle yolu açıkça yazabileceğimiz parçalardan inşa ederiz. Bir $q$ dağılımından çekilen $\mathbf{z}$ koşullama değişkeni bir veri noktası ya da bir gürültü noktası ile bir veri noktasından oluşan bir çift olsun. Her $\mathbf{z}$ değeri için, $t = 0$ anında veri noktasının üzerinde oturan ve $t = 1$ anında gürültüde sonlanan küçük bir hareketli $p_t(\mathbf{x} \mid \mathbf{z})$ damlası seçelim: $\mathbf{z}$ bir veri noktasıysa tüm gürültüye yayılsın, $\mathbf{z}$ bir çift ise kendi gürültü noktasının üzerinde sonlansın. Her damla kapalı formda bildiğimiz bir $\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$ hızıyla birlikte gelir. Yol, bu damlaların karışımıdır: $p_t(\mathbf{x}) = \int p_t(\mathbf{x} \mid \mathbf{z})\, q(\mathbf{z})\, d\mathbf{z}$; bunun bir parçacığını $\mathbf{x}_t$ ile yazarız: $q$ dağılımından $\mathbf{z}$ çekin, ardından $t$ anında onun damlasından bir nokta çekin. Karışımı hangi hız hareket ettirir? Bu bölümdeki her şey bu sorunun yanıtına dayanır.

<!--en:6a93b6e6-->
**Önerme (marjinal hız bir sonsal ortalamadır).** *Her $\mathbf{z}$ için $p_t(\cdot \mid \mathbf{z})$ yoğunluğunun pozitif ve $(\mathbf{x}, t)$ cinsinden sürekli türevlenebilir olduğunu, sürekli türevlenebilir bir hızla $\partial_t p_t(\mathbf{x} \mid \mathbf{z}) = -\nabla \cdot \left( p_t(\mathbf{x} \mid \mathbf{z})\, \mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \right)$ süreklilik denklemini sağladığını ve aşağıdaki integrallerin integral işareti altında türevlenebildiğini varsayalım. $\{p_t > 0\}$ üzerinde şu* **marjinal hızı** *tanımlayalım:*

<!--en:61b78b70-->
*Bu durumda $(p_t, \mathbf{u}_t)$ süreklilik denklemini sağlar.*

<!--en:8201c7b6-->
Bulutun $\mathbf{x}$ noktasındaki hızı, $\mathbf{x}$ noktasına bir parçacık bırakmış olabilecek damlaların hızlarının, her birinin bunu yapmış olma olasılığıyla ağırlıklandırılmış ortalamasıdır.

<!--en:dd59372e-->
**İspat.** Karışımın integral işareti altında türevini alın, koşullu süreklilik denklemini yerine koyun ve diverjansı integralin dışına çıkarın:

<!--en:3d01c677-->
Son adım ifadeyi $p_t(\mathbf{x})$ ile çarpıp böler ve :eqref:`eq_mdl-marginal-velocity` ifadesini elde eder. $\blacksquare$

<!--en:56b07787-->
Yalnızca tek bir damlanın geçtiği yerde marjinal hız o damlanın hızıdır. Birden fazla damlanın geçtiği yerde ise bunların ortalamasıdır ve akışı bükecek olan şey tam olarak bu ortalama alma işlemidir.

<!--en:f1bbddbd-->
### Koşullu Akış Eşleştirme Teoremi

<!--en:2e0b99fc-->
:eqref:`eq_mdl-fm-loss` hedefi, her örnek için hesaplayabildiğimiz bir büyüklüğün :eqref:`eq_mdl-marginal-velocity` sonsal ortalamasıdır. Regresyon lemması (:numref:`sec_mdl-denoising-score-matching`) gereği, örnek bazında bir hedefe karşı en küçük kareler yöntemi onun koşullu ortalamasına uyum sağlar. Dolayısıyla örnek bazındaki büyüklük üzerinde regresyon yapabiliriz; **koşullu akış eşleştirme** (CFM) kaybının yaptığı şey de budur:

<!--en:63905023-->
Bu kayıp yalnızca bir $(t, \mathbf{z}, \mathbf{x})$ örneğine ve kapalı formdaki koşullu hıza ihtiyaç duyar.

<!--en:49e2a7bf-->
**Teorem (CFM marjinal alanı eğitir).** *$\mathbf{u}_t$, :eqref:`eq_mdl-marginal-velocity` ile tanımlanan marjinal hız olsun ve $\mathbb{E}\|\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\|^2 < \infty$ sağlansın. Bu durumda*

<!--en:7d3f7fea-->
*bağıntısı $\boldsymbol{\theta}$ parametresinden bağımsız bir $C$ sabitiyle geçerlidir. Özel olarak, iki amaç fonksiyonu aynı gradyanlara ve aynı minimize edicilere sahiptir* :cite:`Lipman.Chen.BenHamu.ea.2022,Tong.Fatras.Malkin.ea.2023`.

<!--en:9d114d28-->
**İspat.** Regresyon lemmasını $\mathbf{x} \sim p_t(\cdot \mid \mathbf{z})$ olmak üzere $X = (\mathbf{x}, t)$ ve hipotez gereği karesi entegre edilebilir olan $Y = \mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$ ile uygulayın. $X$ değişkeninin dağılımı $t \sim \mathcal{U}[0,1]$ ve $\mathbf{x} \sim p_t$ ile verilir; $X$ verildiğinde $Y$ değişkeninin koşullu ortalaması ise :eqref:`eq_mdl-marginal-velocity` tanımı gereği marjinal hızdır. Lemma, $\mathcal{L}_{\mathrm{CFM}}$ kaybını $\mathbb{E}\| \mathbf{u}_{\boldsymbol{\theta}}(X) - \mathbf{u}_t(\mathbf{x}) \|^2 = \mathcal{L}_{\mathrm{FM}}$ terimine ve $\boldsymbol{\theta}$ içermeyen $C = \mathbb{E}\| Y - \mathbf{u}_t(\mathbf{x}) \|^2$ sabitine ayırır. $\blacksquare$

<!--en:b944b624-->
İspat tek satırlıktır çünkü asıl işi lemma yapar ve teorem, karesi entegre edilebilir bir hedef dışında yol üzerinde hiçbir varsayıma ihtiyaç duymaz. Teorem yalnızca regresyonun doğru minimize ediciye sahip olduğunu söyler. Bu minimize edicinin $t = 1$ anından $t = 0$ anına entegre edildiğinde $p_1$ dağılımını $p_0$ dağılımına taşıdığını ise bir önceki önerme garanti eder. $C$ sabiti hedefin koşullu varyansıdır. Bir noktadan geçen örnek bazlı hızların birbiriyle ne kadar uyuşmadığını ölçer; dolayısıyla kusursuz bir alanın CFM kaybı sıfıra değil, $C$ değerine eşittir. $C$ sabitine kaybın *tabanı* adını veririz. Gürültü giderici skor eşleştirme de örnek bazlı büyüklük olarak gürültü çekirdeğinin skoru ve sonsal ortalama olarak marjinal skor ile aynı yapıya sahiptir.

<!--en:ab65d449-->
Bu kayıpta hiçbir çözücü yer almaz ve eğitim sırasında hiçbir yörünge entegre edilmez. :numref:`sec_mdl-neural-odes` içinde on Euler adımı üzerinden eğitilen model, hedeflerini on adımla tutturmuş ancak daha ince adımlarla entegre edildiğinde hedefleri kaçırmıştı: on adımlık bir programa uyum sağlamıştı. Bu regresyonun uyum sağladığı nesne ise bir alandır ve adım sayısı daha sonra seçilir.

<!--en:fdbff87d-->
### Skor, Gürültü ve Hız

<!--en:e34501f4-->
Marjinal hız önermesi hızları bilinen damlalar ister ve şimdiye kadar böyle hiçbir aile adlandırmadık. İlk aile halihazırda sahip olduğumuz bir ailedir. Önceki bölümün Gauss yolları bu türden olasılık yollarıdır ve bunlar üzerinde hız yeni bir nesne değildir. Bir ağın difüzyon modellerinde olduğu gibi gürültüyü tahmin etmek üzere eğitildiğini varsayalım. Hız elde etmek için ikinci bir eğitim çalıştırmasına ihtiyacımız var mı? Hayır. Skor, gürültü, temiz nokta ve hız tek bir sonsal ortalamanın afin fonksiyonlarıdır; gürültüyü öğrenmiş bir ağ diğer üçünü de öğrenmiştir.

<!--en:bfb0f5b5-->
Bir veri noktası üzerinde koşullama yapalım, $\mathbf{z} = \mathbf{x}_0$ alalım ve şu yolu seçelim:

<!--en:ab90d30d-->
Burada $(\alpha_t, \sigma_t)$ düzgün katsayıları $(\alpha_0, \sigma_0) = (1, 0)$ ve $(\alpha_1, \sigma_1) = (0, 1)$ koşullarını sağlar. $\alpha_t \mathbf{x}_0$ etrafındaki damlanın genişliği $\sigma_t$ kadardır: $t = 0$ anında veri noktası, $t = 1$ anında ise gürültüdür. Bu, gürültü ucu $t = 1$ anına yerleştirilmiş olarak önceki bölümün gürültü ekleme çekirdeğidir.

<!--en:0e8b071d-->
En küçük durumla, $\alpha_t = \cos\frac{\pi t}{2}$, $\sigma_t = \sin\frac{\pi t}{2}$ kosinüs yolu üzerinde tek boyutta $x_0 \sim \mathcal{N}(0, s_0^2)$ Gauss verisiyle başlayalım. Marjinal dağılım $s_t^2 = \alpha_t^2 s_0^2 + \sigma_t^2$ olmak üzere $\mathcal{N}(0, s_t^2)$, skor $-x/s_t^2$ ve hız $u_t(x) = (\dot{s}_t/s_t)\, x$ olur: bir Gauss bulutu yalnızca genleşir veya büzülür (Alıştırma :exref:`ex_mdl-flow-matching-transport-kinetic-energy`). $s_0 = 2$ ile $t = \tfrac12$ anında $s_t^2 = 2.5$ elde ederiz ve $x$ konumundaki bir parçacığın hızı $-0.94\, x$ olur. Alan içe doğru işaret eder çünkü gürültü ekleme bu bulutu $t = 0$ anındaki $2$ genişliğinden $t = 1$ anındaki $1$ genişliğine büzüştürür. Örnekleyici buna karşı yönde çalışır ve bulutu yeniden $2$ genişliğine gerer. $s_0 = 1$ olduğunda her $p_t$ standart Gauss dağılımıdır ve bulut hiç hareket etmez: $u \equiv 0$.

<!--en:794b3b72-->
**Önerme (skor-hız özdeşliği).** *:eqref:`eq_mdl-gaussian-path` Gauss yolu için, $\alpha_t, \sigma_t > 0$ olan herhangi bir $t$ anında ve $\{p_t > 0\}$ üzerinde marjinal hız, marjinal skorun bir afin fonksiyonudur:*

<!--en:0c7fccc5-->
Hız, konumun bir katı ile skorun bir katının toplamıdır ve her iki çarpanı yalnızca çizelge belirler. Veri denkleme yalnızca skor aracılığıyla girer. Skorun önündeki parantez içi ifade $\sigma_t^2\, \frac{d}{dt} \log(\sigma_t/\alpha_t)$ değerine eşittir; bu da gürültü-sinyal oranı büyüdüğü sürece (kullandığımız her yolda olduğu gibi) pozitiftir. Böylece özdeşlik skor için çözülebilir ve her alan diğerini belirler.

<!--en:280ae437-->
**İspat.** Her iki tarafın da tek bir sonsal ortalamanın, yani $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$ büyüklüğünün afin fonksiyonu olduğunu gösteririz. Yolun türevini almak $\dot{\mathbf{x}}_t = \dot{\alpha}_t \mathbf{x}_0 + \dot{\sigma}_t \boldsymbol{\epsilon}$ koşullu hızını verir ve burada $\boldsymbol{\epsilon} = (\mathbf{x} - \alpha_t \mathbf{x}_0)/\sigma_t$ olur. :eqref:`eq_mdl-marginal-velocity` ifadesindeki gibi sonsal ortalama alındığında,

<!--en:060c3062-->
Marjinal skor, çekirdek skorlarının sonsal ortalamasıdır; bu da önceki bölümdeki Tweedie formülüdür. $\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$ çekirdeğinin skoru $(\alpha_t \mathbf{x}_0 - \mathbf{x})/\sigma_t^2$ olduğundan,

<!--en:3e784aba-->
Bu $\hat{\mathbf{x}}_0$ ifadesini hızda yerine koyup $\mathbf{x}$ ve $\nabla \log p_t$ terimlerini toplamak :eqref:`eq_mdl-score-velocity` bağıntısını verir. $\blacksquare$

<!--en:a3a0f932-->
İki özel durumu açıkça yazmaya değer. Varyansı koruyan bir yolda $\alpha_t^2 + \sigma_t^2 = 1$ olduğundan $\sigma_t \dot{\sigma}_t = -\alpha_t \dot{\alpha}_t$ olur ve skorun katsayısı $\dot{\alpha}_t/\alpha_t$ değerine sadeleşir: $\mathbf{u}_t(\mathbf{x}) = \frac{\dot{\alpha}_t}{\alpha_t}\big(\mathbf{x} + \nabla \log p_t(\mathbf{x})\big)$. Önceki bölümün varyansı koruyan SDE'si için $\alpha_t = \exp\big(-\tfrac12 \int_0^t \beta(s)\, ds\big)$ olduğundan $\dot{\alpha}_t/\alpha_t = -\tfrac12 \beta(t)$ bulunur ve hız $-\tfrac12 \beta(t) \big(\mathbf{x} + \nabla \log p_t(\mathbf{x})\big)$ olur. Bu ifade, $\mathbf{f} = -\tfrac12 \beta\, \mathbf{x}$ ve $g^2 = \beta$ ile $\mathbf{f} - \tfrac12 g^2 \nabla \log p_t$ olasılık akışı hızıdır (:numref:`sec_mdl-continuity-equation`). Bu yol üzerinde akış eşleştirme hızı ile olasılık akışı ODE'si aynı saat üzerinde aynı alandır. Gauss örneğindeki kosinüs yolu da varyansı korur; dolayısıyla formu onun üzerinde doğrulayabiliriz: $\nabla \log p_t = -x/s_t^2$ koymak, yukarıda bulunan $\dot{s}_t/s_t$ gerilme hızı olan $\frac{\dot\alpha_t}{\alpha_t}(1 - 1/s_t^2)\, x = \alpha_t \dot{\alpha}_t (s_0^2 - 1)\, x / s_t^2$ sonucunu verir.

<!--en:e8848e47-->
Bölümün geri kalanında kullanılan $\alpha_t = 1 - t$, $\sigma_t = t$ düz yolu üzerinde özdeşlik $\mathbf{u}_t(\mathbf{x}) = -\big(\mathbf{x} + t\, \nabla \log p_t(\mathbf{x})\big)/(1 - t)$ biçimini alır.

<!--en:20278f14-->
Uygulamada ağların üzerinde eğitildiği hedeflerin temelinde de aynı sonsal ortalama yatar (:numref:`tab_mdl-score-noise-velocity`).

<!--en:12301ce5-->
:Bir Gauss yolu üzerindeki ağ hedefleri. Her satır bir ağın tahmin ettiği büyüklüğü, kestirdiği sonsal ortalamayı ve skordan dönüşümünü verir. $\mathbf{v}$-tahmini adı literatürden gelir; kosinüs yolu üzerinde bunun $\alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ hedefi, hız hedefinin $2/\pi$ katıdır.

<!--en:ebe37e77-->
| Ağın tahmin ettiği | Sonsal ortalama | $\mathbf{s} = \nabla \log p_t$ skorundan dönüşüm |

<!--en:bfe51d11-->
| skor $\mathbf{s}_{\boldsymbol{\theta}}$ | $\nabla \log p_t(\mathbf{x})$ | $\mathbf{s}$ |

<!--en:e69a4837-->
| gürültü $\hat{\boldsymbol{\epsilon}}$ | $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t = \mathbf{x}]$ | $-\sigma_t\, \mathbf{s}$ |

<!--en:d7f1b1bc-->
| temiz nokta $\hat{\mathbf{x}}_0$ | $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$ | $(\mathbf{x} + \sigma_t^2\, \mathbf{s})/\alpha_t$ |

<!--en:12bf8309-->
| hız $\mathbf{u}_{\boldsymbol{\theta}}$ | $\mathbb{E}[\dot{\mathbf{x}}_t \mid \mathbf{x}_t = \mathbf{x}]$ | :eqref:`eq_mdl-score-velocity` özdeşliği |

<!--en:eabd397e-->
| $\mathbf{v}$-tahmini $\hat{\mathbf{v}}$ | $\mathbb{E}[\alpha_t \boldsymbol{\epsilon} - \sigma_t \mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$ | $-\tfrac{\sigma_t}{\alpha_t}\, \mathbf{x} - \sigma_t\, \tfrac{\alpha_t^2 + \sigma_t^2}{\alpha_t}\, \mathbf{s}$ |

<!--en:213e5aa6-->
Her satır aynı sonsal ortalamanın $t$ zamanına bağlı bir afin fonksiyonudur; dolayısıyla herhangi bir satır üzerinde eğitilen bir ağ bunların hepsini tanımlar. Hangi satırın en kolay öğrenildiği ise yolun iki ucundaki eğitim hedeflerinin varyansıyla ilgili ayrı bir sorudur (Alıştırma :exref:`ex_mdl-flow-matching-transport-target-conditioning`). Bu nedenle bir gürültü tahmincisi aynı zamanda bir hız alanıdır: bu bölümün örnekleyicileri :numref:`tab_mdl-score-noise-velocity` dönüşümünün ardından ona da uygulanır.

<!--en:5fa852f0-->
### Örnek: Tek Boyutta İki Nokta

<!--en:ad7ffbae-->
Yollar arasında seçim yapmadan önce bir durumu sonuna kadar çözelim. Girişteki iki noktalı veri kümesi için şimdiye kadarki her nesnenin kapalı formu vardır ve bu kapalı form, :numref:`sec_mdl-rectified-flow` kapsamında onarılan başarısızlığı gözler önüne serer. Veri, $a = 2$ olmak üzere her biri $\tfrac12$ olasılıkla $x_0 = \pm a$ noktalarıdır: bölüm boyunca kullanılan karışımın genişlikleri kaldırılmış iki modu. Gürültü, $x_0$ değişkeninden bağımsız çekilen $\epsilon \sim \mathcal{N}(0, 1)$ dağılımıdır. Her veri noktasını kendi gürültü noktasına sabit süratli düz bir doğruyla birleştiren $\alpha_t = 1 - t$ ve $\sigma_t = t$ katsayılı Gauss yolunu alıyoruz: hız $\dot{x}_t = \epsilon - x_0$ olmak üzere $x_t = (1 - t)\, x_0 + t\, \epsilon$.

<!--en:a7bf46bd-->
Koşullama değişkeni olarak veri noktasını, yani $\mathbf{z} = x_0$ seçimini alalım. $x_0$ verildiğinde $x_t$ konumu $\mathcal{N}((1 - t)\, x_0, t^2)$ dağılımına sahiptir; bu $t > 0$ için pozitif bir yoğunluk olduğundan marjinal hız önermesi geçerlidir. $\epsilon = (x - (1 - t)\, x_0)/t$ değişkenini yok etmek hızı mevcut konumun bir fonksiyonu olarak ifade eder: $u_t(x \mid x_0) = (x - x_0)/t$. Zamanda geriye doğru çalıştırıldığında parçacık, tam $t = 0$ anında varacak süratle kendi veri noktasına yönelir.

<!--en:45fa611d-->
Bu hızın ortalamasını almak için bir $x$ noktasında $x_0$ değişkeninin sonsal dağılımına ihtiyacımız vardır. $x$ noktasında $+a$ değerinin $-a$ değerine karşı sonsal bahis oranı, iki Gauss yoğunluğunun oranıdır. Üs içinde $x^2$ ve $(1 - t)^2 a^2$ terimleri birbirini götürür ve yalnızca çapraz terim kalır; böylece bahis oranı $\exp\big(2 (1 - t)\, a x / t^2\big)$ ve sonsal ortalama $\mathbb{E}[x_0 \mid x_t = x] = a \tanh\big((1 - t)\, a x / t^2\big)$ olur. Dolayısıyla marjinal hız şöyledir:

<!--en:5107564b-->
Zamanda geriye doğru çalıştırıldığında $x$ konumundaki bulut, iki hedefin $x$ noktasından ne kadar makul göründükleriyle ağırlıklandırılmış ortalamasına tam zamanında varacak süratle yönelir. $(t, x) = (0.5, 0.5)$ noktasında hız $-2.86$, $(0.7, -1)$ noktasında ise $0.97$ değerindedir. :eqref:`eq_mdl-two-point-velocity` üzerinden üç özellik okunabilir ve :numref:`fig_mdl-dyn-two-point-flow` bunların ilk ikisini çizer.

<!--en:185924fb-->
* **$t = 1$ anında alan $u_1(x) = x$ biçimindedir.** Gürültü örneği hedefi hakkında hiçbir bilgi taşımaz; dolayısıyla sonsal ortalama, veri ortalaması olan $0$ değeridir. $t = 1$ anından $t = 0$ anına tek bir Euler adımı, $x \mapsto x - u_1(x)$, *her* örneği $0$ noktasına gönderir. Bu durum bağımsız eşleştirme altında her veri için geçerlidir: $\mathbf{u}_1(\mathbf{x}) = \mathbb{E}[\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \boldsymbol{\epsilon} = \mathbf{x}] = \mathbf{x} - \mathbb{E}[\mathbf{x}_0]$ olduğundan tam alanın tek bir adımı veri ortalamasına iner.

<!--en:c34cdaf6-->
* **Orijin önce çeker, sonra iter.** $t$ azaldıkça örnekleyici $u_t$ alanına ters yönde hareket eder; dolayısıyla orijindeki pozitif eğim parçacıkları orijine doğru çekerken negatif eğim onları uzağa iter. Eğim $\partial_x u_t(0) = \big(1 - (1 - t)\, a^2/t^2\big)/t$ olup $t = 0.9$ anında $+0.56$, $t^* = 2\sqrt{2} - 2 \approx 0.83$ anında ($(1 - t)\, a^2 = t^2$ denkleminin kökü) sıfır, $t = 0.8$ anında $-0.31$ ve $t = 0.5$ anında $-14$ değerini alır. $0$ yakınındaki parçacıklar $t$ değeri $t^*$ eşiğine düşene kadar $0$ noktasına doğru sürüklenir ve ancak daha sonra bir moda doğru ayrılır; yani akış mod seçimini geç yapar. Orijinden uzakta $\tanh$ doyuma ulaşır ve $u_t \approx (x \mp a)/t$, yani doğrudan koşullu hızın kendisi olur.

<!--en:a517602b-->
* **Taban gürültü yakınında toplanır.** $\epsilon - x_0$ hedefinin karesel ortalaması $a^2 + 1 = 5$ değerindedir. Bunun $\textrm{Var}(x_0 \mid x_t = x) = a^2 \operatorname{sech}^2\big((1 - t)\, a x/t^2\big)$ olmak üzere $C = \mathbb{E}_t \mathbb{E}_x \textrm{Var}(x_0 \mid x_t)/t^2 \approx 2.0$ kadarı tabandır; kalan $3.0$ ise marjinal hızın karesel ortalamasıdır. $C$ değerinin neredeyse tamamı iki damlanın örtüştüğü ve bir konumun parçacığının hangi noktaya yöneldiğini söylemediği $t > 0.5$ bölgesinden gelir. $t = 0.4$ altında ise konum bunu söyler ve $(x - x_0)/t$ koşullu hızı sınırsız büyümesine rağmen tabanın yalnızca binde biri kadarlık kısmı orada toplanır (Alıştırma :exref:`ex_mdl-flow-matching-transport-late-decisions`).

<!--en:36cab35f-->
![$\pm 2$ konumundaki iki veri noktası ve bağımsız eşleştirmeli standart Gauss gürültüsü; örnekleme $t=1$ anındaki gürültüden (sağ tarafta) $t=0$ anındaki veriye (sol kısımda) doğru çalışır. (a) İki koşullu damlanın bir standart sapmalık bantları üzerinde tam marjinal akışın yörüngeleri: $t$ değeri $t^*=0.83$ eşiğine düşene kadar her yörünge $0$ noktasına doğru ilerler ve $0$ yakınında başlayanlar ancak $t\approx 0.6$ altında bir moda doğru ayrılır. (b) $u_t(x)$ hızı $t=1$ anında $x$ değerindedir, $t$ azaldıkça orijindeki eğimi negatife dönüp dikleşir ve orijinden uzakta $(x\mp 2)/t$ ifadesine yaklaşır.](../img/mdl-dyn-two-point-flow.svg)

<!--en:5ca1050f-->
Hücre, ikinci özelliğin üç zaman noktasında sonlu farkla orijindeki eğimi hesaplar. Ardından ilk özelliği sınar ve daha fazla adımın ne yapacağını sorar. Tam alanı tüm gürültü dağılımından başlayarak $1$, $2$, $4$ ve $8$ eşit Euler adımıyla $t = 1$ anından $t = 0$ anına entegre eder ve kütlenin ne kadarının bir veri noktasının $0.1$ yakınına indiğini, sondaki $|x|$ ortalamasıyla birlikte yazdırır. Gürültü dağılımı Gauss yoğunluğuyla ağırlıklandırılmış ince bir başlangıç noktaları ızgarasıdır; dolayısıyla çıktıdaki hiçbir şey rastgele değildir.

<!--en:58c770fb-->
Eğimler formüldeki değerlerle bire bir örtüşür. Tek bir Euler adımından sonra hiçbir kütle bir veri noktasının yakınında yer almaz ve $|x|$ ortalaması $0$ olur: her örnek veri ortalamasının üzerinde oturur. Böylece girişteki dileğimiz ilk sınavında başarısız olur. Her koşullu yol düzdür, buna karşın marjinal akış eğridir ve atmayı umduğumuz tek uzun adım her örneği ortalamanın üzerine çökertir.

<!--en:dce1163b-->
Daha fazla adım hasarı hızla onarır. İki adım kütlenin üçte birinden biraz fazlasını bir veri noktasına taşır, dört adım yaklaşık yüzde biri dışındaki tamamını, sekiz adım ise neredeyse hepsini ulaştırır. Bu kadar az adımın yetmesinin nedeni, herhangi bir ızgaranın son adımının $a \tanh(\cdot)$ sonsal ortalamasına inmesi ve önceki adımların orijinden yeterince uzağa taşıdığı her parçacık için bunun $\pm a$ olmasıdır (Alıştırma :exref:`ex_mdl-flow-matching-transport-late-decisions`). Ne var ki bizim tasarruf etmek için yola çıktığımız şey zaten adım sayısıydı. Akışın düz çıkması ve tek bir adımın yetmesi için gürültünün veriyle nasıl eşleştirileceği :numref:`sec_mdl-rectified-flow` konusudur.

<!--en:ff5472b8-->
## Doğrultulmuş Akış

<!--en:f7239a13-->
### Düz Yollar ve Kesişmeleri

<!--en:952d2453-->
İki nokta örneği düz koşullu yollar kullanmıştı. $d$ boyutta da aynı yapı, bağımsız olarak çekilen bir $\mathbf{x}_0$ veri örneğini bir $\boldsymbol{\epsilon}$ gürültü örneğiyle eşleştirir ve bunları sabit süratle kat edilen düz bir doğruyla birleştirir:

<!--en:da05c4ed-->
Koşullu hız $t$ zamanına bağlı değildir ve :eqref:`eq_mdl-cfm-loss` CFM kaybı **doğrultulmuş akış** amaç fonksiyonuna dönüşür :cite:`Liu.Gong.Liu.2022,Lipman.Chen.BenHamu.ea.2022`:

<!--en:b2c0e0bd-->
Eğitim veri ve gürültü çeker, aralarında aradeğerleme yapar ve fark üzerinde regresyon uygular. Algoritmanın tamamı bundan ibarettir. Adı ilerisine işaret eder: *doğrultulmuş* sözcüğü düzleştirilmiş anlamına gelir ve eşleştirme onarıldığında akışın aldığı biçim tam olarak budur. Az önce gördüğümüz gibi bağımsız çiftlerin akışı ise düz değildir.

<!--en:48140606-->
Teknik bir noktanın netleştirilmesi gerekir. Gauss gürültüsüyle, iki nokta örneğinde olduğu gibi yalnızca $\mathbf{x}_0$ üzerinde koşullama yapabilirdik ve marjinal hız önermesi geçerli olurdu. Daha sonra eşleştirmeyi değiştirmemize olanak tanıyan şey çift üzerinde koşullama yapmaktır; ancak çift verildiğinde bir doğru boyunca kayan bir noktanın yoğunluğu yoktur, dolayısıyla önerme ifade edildiği biçimiyle uygulanamaz. Yine de sonucu, düzgün bir $\varphi$ test fonksiyonunun $\mathbb{E}\,\varphi(\mathbf{x}_t)$ beklentisine uygulanan aynı hesaplamayla geçerliliğini korur (Alıştırma :exref:`ex_mdl-flow-matching-transport-reflow-fixed-points`).

<!--en:1d8565b0-->
Akış neden bükülür? $(\mathbf{x}, t)$ noktasında kesişen iki doğru parçası, :eqref:`eq_mdl-marginal-velocity` sonsal ortalamasını iki farklı yönle besler (:numref:`fig_mdl-dyn-fm-paths`). Bir fonksiyonun her noktada tek bir değeri vardır, bu yüzden alan bunların ortalamasını alır. Alanı $\mathbf{x}$ cinsinden Lipschitz olan bir ODE, her noktadan geçen tam bir yörüngeye sahiptir (:numref:`sec_mdl-ode-existence-uniqueness`); dolayısıyla öğrenilen akışın iki yörüngesi asla buluşamaz. Doğru parçalarının kesiştiği yerde yörüngeler bunun yerine birbirinden uzağa doğru bükülür.

<!--en:5b6d87aa-->
![Tek boyutta düz doğru parçalarıyla (kesikli çizgiler) birleştirilmiş üç veri-gürültü çifti; bunlardan iki çift kesişir (×). Doğru parçalarının kesiştiği yerde marjinal hız yönlerinin ortalamasını alır; bu nedenle $t = 1$ anındaki gürültüden $t = 0$ anındaki veriye çalıştırılan akış yörüngeleri (düz çizgiler) bükülür ve asla buluşmaz. Her yörünge kendi doğru parçasınınkinden farklı bir veri noktasında sonlanır ve yörüngeler başladıkları sırayla varır.](../img/mdl-dyn-fm-paths.svg)

<!--en:2ec1e4c0-->
Hedef, yörüngeleri sabit süratle kat edilen düz doğrular olan bir alandır. Böyle bir alan her yörünge boyunca sabittir; dolayısıyla herhangi bir uzunluktaki tek bir Euler adımı kesindir. Bağımsız eşleştirme bu limitten çok uzaktır. Kaybı doğru alan minimize eder ve parçalar olabilecekleri kadar düzdür; geriye değiştirilecek tek bir şey kalır: hangi gürültü noktasının hangi veri noktasına bağlandığı.

<!--en:2cca61cc-->
### Örnek: İki Hilal

<!--en:d38f3796-->
İki noktanın bir formülü vardı ve formül tek adımın başarısız olduğunu söylüyordu. Formülü olmayan bir veri üzerinde eğitilmiş bir ağ kaç adıma ihtiyaç duyar? Düzlemde iç içe geçmiş iki hilalden oluşan iki hilal veri kümesini alıyor, üzerinde küçük bir ağ eğitiyor ve adımları sayıyoruz. Saymak için örneklere bir puan vermemiz gerekir; bunun için sonlu birinci momentlere sahip $P$ ve $Q$ dağılımları arasındaki **karesel enerji uzaklığını** :cite:`Szekely.Rizzo.2013` kullanıyoruz:

<!--en:dbff5550-->
Burada $X, X' \sim P$ ve $Y, Y' \sim Q$ bağımsızdır. Bu ölçü, $P$ dağılımından bir nokta ile $Q$ dağılımından bir nokta arasındaki ortalama uzaklığı her bir dağılımın kendi içindeki ortalama uzaklıklarla karşılaştırır. Székely ve Rizzo doğrudan bu ifadenin kendisine enerji uzaklığı adını verir; biz ise karekökü metrik olduğu için buna karesel diyoruz. Bu bir karesel MMD ölçüsüdür (:numref:`sec_mdl-ipm-mmd`) ve yalnızca $P = Q$ olduğunda sıfırdır. Onu iki örneklemden yansız U-istatistiğiyle tahmin ediyoruz ve aşağıda aktarılan her puan bu karesel uzaklıktır.

<!--en:c925cdd1-->
Hücre, koordinat başına sıfır ortalama ve birim varyansa standartlaştırılmış veriyi, $2{,}048$ noktalık ayrılmış bir örneklemi ve sonraki her karşılaştırmanın yeniden kullandığı tek bir `z_eval` gürültü dizisini oluşturur. Ardından ayrılmış örnekleme karşı iki referansı puanlar: veriden çekilen taze bir örneklem ve tam alanın tek bir Euler adımının ürettiği veri ortalamasındaki bir nokta kütlesi.

<!--en:b3a1d975-->
Aynı dağılımdan alınan iki örneklem sıfırın binde birkaçı dahilinde puan alır; bu da bu örneklem büyüklüğünde metriğin çözünürlüğüdür. Nokta kütlesi ise yaklaşık $0.9$ puan alır.

<!--en:31aa1892-->
Model, $(\mathbf{x}, t)$ girdisini alıp bir hız döndüren küçük bir tanh ağıdır; `field` fonksiyonu onu hesaplar. `train_rf` fonksiyonu daha sonra eşleştirmeyi değiştirebilmemiz için bir çift örnekleyicisi alır. Tekil yığınlar saçılım gösterdiğinden son $500$ yığın üzerinden ve iki koordinat üzerinden ortalaması alınmış kaybıyla birlikte ağı döndürür; dolayısıyla yazdırılan değer $\mathcal{L}_{\mathrm{RF}}/2$ olur.

<!--en:4f1cdea5-->
İlk çalıştırma gürültü ve veriyi bağımsız olarak eşleştirir. CFM teoremi gereği kaybı sıfıra ulaşamaz ve durduğu seviye doğru parçalarının ne kadar kesiştiğini ölçer. $C$ tabanı, $\mathbf{x}_t$ verildiğinde $\boldsymbol{\epsilon} - \mathbf{x}_0$ farkının $t$ üzerinden ortalaması alınmış koşullu varyansıdır. Eğitimden önce bu değeri bilebilir miyiz? Sonlu bir veri kümesi için hiçbir ağ kullanmadan bilebiliriz. $\mathbf{x}_t$ verildiğinde $\mathbf{x}_0$ sonsal dağılımı her bir $\mathbf{x}_0'$ eğitim noktasına $\exp\big(-\|\mathbf{x}_t - (1 - t)\, \mathbf{x}_0'\|^2 / 2t^2\big)$ ile orantılı bir ağırlık verir. Hedef $\boldsymbol{\epsilon} - \mathbf{x}_0 = (\mathbf{x}_t - \mathbf{x}_0)/t$ olduğundan koşullu varyansı, $\mathbf{x}_0$ sonsal varyansının $t^2$ değerine bölümüdür. `pairing_floor` fonksiyonu bu büyüklüğün $4{,}000$ adet $(t, \mathbf{x}_0, \boldsymbol{\epsilon})$ çekilişi üzerinden ortalamasını alır ve `train_rf` fonksiyonu kaybını koordinat başına raporladığı için sonucu yarıya böler.

<!--en:710c0a25-->
Taban koordinat başına yaklaşık $1.37$ değerindedir ve tahmin bir çekilişten diğerine ikinci ondalık basamakta oynar. Kusursuz bir ağ burada dururdu. Bizim ağımız ise buna yaklaşmak için her biri $256$ birimli iki gizli katmana ve her biri $2{,}048$ çiftten oluşan $10{,}000$ adıma sahiptir.

<!--en:ec4da3ff-->
Kayıp koordinat başına yaklaşık $1.4$ seviyesine, tabanın yüzde birkaçı yakınına yerleşir. Dolayısıyla $1.4$ değerindeki bir kayıp zayıf bir uyum anlamına gelmez. Neredeyse tamamı, hiçbir ağın ortadan kaldıramayacağı kesişen doğru parçaları arasındaki uyuşmazlıktır. CFM teoremi gereği yalnızca tabanın üzerindeki fazlalık alanın hatasıdır.

<!--en:e7dbdad2-->
Yine de bu yüzde birkaçlık fark göründüğü kadar küçük değildir. Hedefin koordinat başına karesel ortalaması biri gürültüden, biri standartlaştırılmış veriden gelmek üzere $2$ değerindedir ve bunun $1.37$ kadarı tabandır. Dolayısıyla alanın kendisi yalnızca yaklaşık $0.6$ karesel ortalamaya sahiptir ve hatası bunun yüzde birkaçı düzeyindedir. Bu hatayla örneklerde yeniden karşılaşacağız.

<!--en:3a8c6386-->
Örnekleme, Euler yöntemiyle (:numref:`sec_mdl-euler-runge-kutta`) $\dot{\mathbf{x}} = \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ denklemini $t = 1$ anından $0$ anına doğru entegre eder: her biri $t = 1, 1 - 1/K, \ldots, 1/K$ anlarında $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)/K$ terimini çıkaran $1/K$ uzunluğunda $K$ adım. `euler_path` fonksiyonu `(steps + 1, n, 2)` biçimli tüm yörüngeyi döndürür; bunun son satırı örnektir.

<!--en:424e78e0-->
Tam alanın tek bir adımı $0.9$ puan alan nokta kütlesini verirdi. Eğitilmiş alan için hücre, `z_eval` gürültü dizisini $K = 1, 2, 4, \ldots, 64$ adımla entegre eder ve ayrılmış veriye olan karesel enerji uzaklığını log-log eksenlerde çizer. Tahmin yansız olduğundan metriğin çözünürlük sınırında negatife dönebilir; grafik bunu $10^{-3}$ değerinde kırpar.

<!--en:619894fe-->
Tek bir adım $0.7$ ile $0.75$ arasında, yani ortalamadaki nokta kütlesiyle ($0.9$) aynı mertebede puan alır: ağ, tam alanın $t = 1$ anında gerçekleştirdiği çökmeyi kusurlu biçimde öğrenmiştir. İki adım $0.16$ ile $0.19$ arasında, dört adım $0.03$ ile $0.04$ arasında, sekiz adım yaklaşık $0.01$ veya daha az puan alır ve on altı adımdan itibaren puan sıfırın binde birkaçı dahilinde kalır. Bu düşüş Euler ayrıklaştırma hatasıdır. Geriye kalan ise eğitilmiş alanın hatasıdır ve bu hata metriğin $2{,}048$ noktayla ayırt edebileceği kadar küçüktür. Çözücü olmadan uyum sağlanan bir alanda olması gerektiği gibi daha fazla adım yardımcı olur; oysa :numref:`sec_mdl-neural-odes` içinde on Euler adımı üzerinden eğitilen alan, adımları inceltildiğinde daha kötü sonuç vermişti.

<!--en:8ca61300-->
Bir puan tek bir sayıdır ve neyi özetlediğine bakmaya değer. Sonraki hücre $1$, $2$, $8$ ve $32$ adımın örneklerini ve yanlarına ayrılmış veriyi çizer.

<!--en:4ad3186c-->
Tek adım ortalama etrafında bir damla, iki adım ise eğik bir bant verir. Sekiz adım bulutu iki hilale yayar ancak aralarında hâlâ saçılmış pek çok nokta kalır. Otuz iki adım bunların çoğunu temizler ve son paneldeki veri gibi iki ayrı hilal çizer. Ancak bunları verinin yanına koyduğunuzda biraz daha kalın oldukları ve boşluklarda birkaç nokta kaldığı görülür. Daha fazla adım bunları ortadan kaldırmaz; dolayısıyla bu kusurlar çözücüye değil alana aittir: kayıp ile tabanı arasındaki yüzde birkaçlık farkın görünümü tam olarak budur.

<!--en:17b2f67b-->
Puan bu kusurları neredeyse hiç kaydetmez. Noktalar arasındaki ortalama uzaklıkları karşılaştırdığı için kenarların ne kadar keskin olduğunu bildirmeden çok önce kütlenin nerede yattığını bildirir ve metriğin çözünürlük düzeyindeki bir puan örneklerin veri kadar keskin olduğunu belgelemez. Daha fazla adımın gerçekten ortadan kaldırdığı şey çözücünün hatasıdır ve puana göre bu, örnek başına on altı ila otuz iki ağ çağrısı gerektirir. Bağımsız eşleştirmenin akışın içine yerleştirdiği eğriliğin bedeli budur.

<!--en:e53c3e6a-->
### Reflow

<!--en:a61f04d2-->
Akışı büken şey bağımsız eşleştirmedir ve eğitilmiş model daha iyisini sunar. Modelin ODE'sini taze gürültüden çalıştırın ve her $\boldsymbol{\epsilon}$ gürültü noktasını vardığı $\hat{\mathbf{x}}_0(\boldsymbol{\epsilon})$ uç noktasıyla eşleştirin. Tek bir akışın yörüngeleri asla kesişmez; dolayısıyla bu çiftler bağımsız çiftlere kıyasla çok daha az kesişir. Aynı mimariyi yeni çiftler üzerinde yeniden eğitmeye **Reflow** adı verilir :cite:`Liu.Gong.Liu.2022`.

<!--en:69c5947e-->
Yeniden eşleştirme herhangi bir zarar verir mi? Uç nokta dağılımlarını bozabilir ya da birbirinden öncekinden daha uzakta yatan noktaları eşleştirebilir. İkisini de yapmaz. Bir eşleştirmenin noktalarını ne kadar uzağa taşıdığı, yer değiştirmenin karesel uzunluk gibi dışbükey bir $c$ fonksiyonunun çiftler üzerindeki ortalaması olan $\mathbb{E}\, c(\mathbf{x}_1 - \mathbf{x}_0)$ *taşıma maliyeti* ile ölçülür. Önerme ifadesinde büyük harfler rastgele yolları gösterir: $\mathbf{X}_t$ bir çiftin düz doğru parçası ve $\mathbf{Z}_t$ aynı gürültü noktasından başlayan akış yörüngesidir.

<!--en:22dfd93f-->
**Önerme (Reflow marjinalleri korur ve taşıma maliyetini düşürür).** *Bir veri noktası ile bir gürültü noktasından oluşan $(\mathbf{X}_0, \mathbf{X}_1)$ çiftinin sonlu ikinci momentlere sahip olduğunu, $\mathbf{X}_t = (1 - t) \mathbf{X}_0 + t \mathbf{X}_1$ olduğunu, $\mathbf{u}_t$ alanının bu düz yolun marjinal hızı olduğunu ve $\mathbf{Z}_t$ sürecinin gürültü ucundan, $\mathbf{Z}_1 = \mathbf{X}_1$ koşuluyla zamanda geriye doğru $\dot{\mathbf{Z}}_t = \mathbf{u}_t(\mathbf{Z}_t)$ denklemini çözdüğünü varsayalım. Bu akışın var olması için $\mathbf{X}_t$ değişkeninin her $t > 0$ için pozitif bir yoğunluğa sahip olduğunu ve $\mathbf{u}_t$ alanının sürekli türevlenebilir ve $t$ zamanından bağımsız bir sabitle $\mathbf{x}$ cinsinden Lipschitz olduğunu kabul edelim. Bu durumda (i) her $t$ için $\mathbf{Z}_t$, $\mathbf{X}_t$ ile aynı dağılıma sahiptir, özel olarak $\mathbf{Z}_0 \sim p_0$ olur; (ii) her dışbükey $c$ fonksiyonu için,*

<!--en:f59a3811-->
**İspat.** (i) $\mathbf{X}_t$ dağılımı, nokta kütlelerini kapsayan zayıf formda $\mathbf{z} = (\mathbf{X}_0, \mathbf{X}_1)$ ile marjinal hız önermesi gereği $\mathbf{u}_t$ alanıyla süreklilik denklemini sağlar (Alıştırma :exref:`ex_mdl-flow-matching-transport-reflow-fixed-points`). $\mathbf{Z}_t$ süreci $\mathbf{u}_t$ alanıyla hareket ettiği için $\mathbf{Z}_t$ dağılımı da aynı denklemi sağlar. Her ikisi de $t = 1$ anında $p_1$ dağılımına eşittir ve böyle bir alanla süreklilik denkleminin bir anda uyuşan iki çözümü her anda uyuşur. Tam olarak ispatlamadığımız tek adım bu teklik özelliğidir: :numref:`sec_mdl-probability-flow-ode` bu argümanı her yörünge boyunca her iki log-yoğunluğun da $-\nabla \cdot \mathbf{u}_t$ hızında değiştiği düzgün pozitif yoğunluklar için vermişti; burada onu zayıf formda yeniden yapmaksızın kullanıyoruz. (ii) Yer değiştirmeyi bir zaman integrali olarak yazın ve Jensen eşitsizliğini iki kez uygulayın:

<!--en:50702307-->
İlk eşitsizlik zaman ortalaması için Jensen eşitsizliğidir. Eşitlik, $\mathbf{Z}_t$ yerine $\mathbf{X}_t$ koymak için (i) şıkkını ve ardından marjinal hızın tanımını kullanır. Son eşitsizlik ise koşullu Jensen eşitsizliğidir. $\blacksquare$

<!--en:9f16d6fb-->
$c = \|\cdot\|^2$ seçildiğinde son adım tam olarak koşullu varyans kadar kayıp verir; dolayısıyla maliyet en az eski eşleştirmenin tabanı kadar düşer: $\mathbb{E}\|\mathbf{Z}_1 - \mathbf{Z}_0\|^2 \le \mathbb{E}\|\mathbf{X}_1 - \mathbf{X}_0\|^2 - C$. Eğitimde bir baş ağrısı olan $C$ tabanı, tek bir Reflow turunun garanti ettiği tasarruftur. Hiçbir doğru parçasının kesişmediği yerde taban sıfırdır ve yeniden eşleştirmenin kazanacağı hiçbir şey yoktur.

<!--en:716e7bdf-->
Varsayımlar örneklerimizin izin verdiğinden daha güçlüdür. İki nokta için ve Gauss gürültüsüyle bağımsız olarak eşleştirilmiş herhangi bir sonlu eğitim kümesi için marjinal alan her $\delta > 0$ için $[\delta, 1]$ üzerinde Lipschitz'dir ancak $t = 0$ noktasına kadar Lipschitz değildir: iki nokta alanının $t = 0.5$ anındaki $-14$ eğimi $t \to 0$ iken sınırsız büyür. Bu durumda ispat akışı yalnızca $\delta$ zamanına kadar kapsar: $t \ge \delta$ için (i) şıkkını ve $\mathbb{E}\, c\big((\mathbf{Z}_1 - \mathbf{Z}_\delta)/(1 - \delta)\big) \le \mathbb{E}\, c(\mathbf{X}_1 - \mathbf{X}_0)$ biçiminde (ii) şıkkını verir. $\delta \to 0$ limitini ispatlamıyoruz ve bu anlamda izleyen örnekler önermenin ötesine geçer.

<!--en:6c3d8e88-->
İki nokta için sonuç doğrudan doğrulanabilir. Tek boyutta bir akış sırayı korur; dolayısıyla bir tur her $\epsilon$ gürültü noktasını $a \operatorname{sign}(\epsilon)$ ile eşleştirir (Alıştırma :exref:`ex_mdl-flow-matching-transport-reflow-two-points`). Bu eşleştirmenin maliyeti bağımsız eşleştirmenin $a^2 + 1 = 5$ değerine karşılık $a^2 - 2a\sqrt{2/\pi} + 1 = 1.81$ olur ve doğru parçaları asla kesişmez; bu nedenle ikinci turda $C = 0$ olur ve alanı tek bir Euler adımıyla tam olarak entegre edilir.

<!--en:4ab5f51f-->
İki hilal için hücre $8{,}192$ taze gürültü noktası çeker, uç noktalarını elde etmek üzere eğitilmiş modeli $32$ adım boyunca entegre eder ve bu sabit çiftler üzerinde `train_rf` fonksiyonuyla yeni bir ağ eğitir.

<!--en:d387454c-->
İlk kaybın $1.4$ seviyesinde durduğu yerde Reflow kaybı binde birin altına yerleşir; yani yeni doğru parçaları neredeyse hiç kesişmez. Kesişmesiz bir alan yörüngeleri boyunca neredeyse sabittir ve bu durumda birkaç Euler adımı yetmelidir. Sonraki hücre aynı gürültü dizisinden başlayarak her iki modelden $1$, $2$ ve $32$ adımla örnekleme yapar.

<!--en:c1449198-->
Hücre ayrıca önermenin sınırladığı maliyet olan eski ve yeni çiftlerin ortalama karesel uzunluğunu da yazdırır. Eski çiftlerin maliyeti $4$ değerindedir: gürültü ve standartlaştırılmış veri iki koordinatın her birinde birim varyansa sahiptir ve bağımsız çekilişler için varyanslar toplanır. Bağımsız eşleştirmenin iki koordinat üzerinden toplanan tabanı, yukarıda yazdırılan değerin iki katı, yani yaklaşık $2.75$ olur. Tam marjinal akış için önerme dolayısıyla maliyeti en fazla yaklaşık $1.25$ olan yeni çiftler vaat eder.

<!--en:c7d30a77-->
Reflow uygulanmış modelin tek bir Euler adımı, orijinal modelin otuz iki adımıyla aynı puanı alır: orijinalin tek adımının yaklaşık $0.7$ puan aldığı yerde metriğin çözünürlüğü olan en fazla binde bir ya da iki. Bundan daha iyisini yapamazdı. Reflow ağı orijinalin $32$ adımlık uç noktalarını yeniden üretmek üzere eğitildiğinden, örnekleriyle birlikte ilk modelin hatasını da miras alır.

<!--en:5d8cf2cf-->
Çiftlerin ortalama karesel uzunluğu $4$ değerinden yaklaşık $0.3$ düzeyine, yani sınırın garanti ettiği $1.25$ değerinin çok altına düşer. Gevşeklik ispatın ilk adımındadır: zaman ortalaması için Jensen eşitsizliği ilk akışın eğri yörüngeleri üzerinde sıkı olmaktan çok uzaktır.

<!--en:af54696b-->
Düzlük de her bir $32$ adımlık yörüngenin iki ucunu birleştiren kirişe olan ortalama uzaklığıyla ölçülebilir.

<!--en:56fef9d5-->
Orijinal yörüngeler kirişlerinden yaklaşık çeyrek birim kadar sapar. Tek bir Euler adımının onları bıraktığı ortalamaya doğru yola çıkar ve ancak daha sonra hilallere dönerler. Reflow yörüngeleri ise kendi kirişlerinin yüzde birinin yarısı dahilinde, yani yaklaşık elli kat daha yakında kalır; tek bir adımın yetmesinin nedeni budur. Reflow bir akışı düzleştirir ama onu optimal yapmaz. Birden fazla boyutta bir akış hem düz hem de kesişmesiz olup kütleyi yine de gerektiğinden daha uzağa taşıyabilir.

<!--en:6380f076-->
## Optimal Taşıma ve Düzlük

<!--en:c7e4097a-->
### Kuplajlar ve Wasserstein Uzaklığı

<!--en:edf38578-->
Reflow taşıma maliyetini düşürdü. Bu maliyet ne kadar düşebilir ve en düşük maliyetli eşleştirmenin akışı düz müdür? :numref:`sec_mdl-optimal-transport` içindeki kavram dağarcığını yeniden ifade edelim. $p_0$ ve $p_1$ dağılımlarının bir $\pi$ **kuplajı**, bu marjinallere sahip çiftlerin birleşik dağılımıdır; her kaynak noktadan her hedef noktaya ne kadar kütle taşındığını söyleyen bir plandır. **2-Wasserstein uzaklığı**, karesel uzaklık altında en düşük maliyetli planın maliyetidir:

<!--en:cd8383e7-->
Burada $\Pi(p_0, p_1)$ kuplajlar kümesidir. Dolayısıyla $W_2^2$, bir dağılımı diğerine dönüştüren en küçük ortalama karesel yer değiştirmedir.

<!--en:8dd3b85e-->
En düşük maliyetli plan neye benzer? İki dağılımdan birinin yoğunluğu olduğunda ve her ikisi de sonlu ikinci momentlere sahip olduğunda bu plan tektir ve kütleyi bölmez: yoğunluğa sahip dağılımdan çıkan bir haritadır. Bizim için bu dağılım $p_1$ gürültüsüdür ve gürültüden veriye giden harita dışbükey bir fonksiyonun gradyanıdır; buna *Brenier haritası* denir. Bu, ispatsız olarak alıntıladığımız Brenier teoremidir :cite:`Brenier.1991`. Verinin bir yoğunluğa sahip olması gerekmez: iki noktanın yoğunluğu yoktur, $8{,}192$ hilalimiz gibi sonlu bir eğitim kümesinin de yoktur. Bir doğru üzerinde teoremi gözümüzde canlandırmak kolaydır. Tek değişkenli dışbükey bir fonksiyonun türevi asla azalmaz; dolayısıyla optimal harita noktaları sırayla tutar.

<!--en:0b33fa13-->
En küçük durum, tek boyutta $s > 0$ ile $\mathcal{N}(m, s^2)$ verisi ve $\mathcal{N}(0, 1)$ gürültüsünden oluşan Gauss durumudur. Sıralı eşleştirme her kantili aynı kantile gönderir, $x_0 = m + s\epsilon$ olur ve $\mathbb{E}(m + s\epsilon - \epsilon)^2 = m^2 + (s - 1)^2$ maliyet çıkarır. Bağımsız eşleştirmenin maliyeti ise $\mathbb{E}(\epsilon - x_0)^2 = m^2 + 1 + s^2$ değerindedir. Tek boyutta sıralı eşleştirme her dışbükey maliyet için optimaldir: iki çift kesişiyorsa hedeflerini takas etmek maliyeti artırmaz (:numref:`sec_mdl-test-functions-transport` içindeki Alıştırma :exref:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`d). Dolayısıyla,

<!--en:bd729f9e-->
Bu uzaklık, ortalamayı kaydırma maliyetini genişliği germe maliyetinden ayırır. $\mathcal{N}(0, 4)$ ile $\mathcal{N}(0, 1)$ arasında bağımsız çiftlerin $5$ maliyetine karşılık bu değer $1$ olur (:numref:`fig_mdl-dyn-couplings-energy` içindeki (a) ve (b) panelleri): bağımsız eşleştirme maliyetinin beşte dördünü kütleyi başka kütlenin yanından geçirerek taşımaya harcar.

<!--en:f0bc16ce-->
Bu durum, :numref:`fig_mdl-dyn-fm-paths` içindeki yörüngelerin nerede sonlandığını açıklar. Tek boyutta bir akışın yörüngeleri kesişemez; dolayısıyla akış sırayı korur ve sırayı koruyan eşleştirme optimal olandır. Bu nedenle bir doğru üzerinde tek bir Reflow turu optimal taşımaya ulaşır (Alıştırma :exref:`ex_mdl-flow-matching-transport-reflow-two-points`).

<!--en:12016509-->
İki boyutta kesişmesizlik yeterli değildir. Standart bir Gauss bulutunu $(\xi_1, \xi_2)$ noktasına $\tfrac{\pi}{2}\, (-\xi_2, \xi_1)$ hızını atayan alanla birim zamanda orijin etrafında çeyrek tur döndürün. Hiçbir iki yörünge kesişmez ve bulut başladığı yerde biter; dolayısıyla $W_2^2(p_0, p_1) = 0$ olur. Buna karşın her parçacık $\tfrac{\pi}{2}\|\mathbf{x}\|$ süratiyle hareket eder. Bu bir atlıkarıncadır: herkes yol alır ama kalabalık bir bütün olarak hiçbir yere gitmez (:numref:`fig_mdl-dyn-couplings-energy` içindeki (c) paneli).

<!--en:8580af6b-->
Yayları düzleştirmek bunu iyileştirmez. Her $\mathbf{x}_0$ noktasını kendi çeyrek dönüşü olan $\mathbf{R}\mathbf{x}_0$ ile eşleştirin ve ikisini bir doğru parçasıyla birleştirin. Söz konusu matris her $t$ için tersinir olduğundan $\big((1 - t)\mathbf{I} + t\mathbf{R}\big)\mathbf{x}_0$ doğru parçaları asla kesişmez ve her biri sabit süratle kat edilir. Dolayısıyla $C = 0$ olur ve Reflow eşleştirmeyi değiştirmeden bırakır; buna karşın $W_2^2 = 0$ iken bu eşleştirmenin maliyeti $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$ olur. Bir doğru üzerinde hareketi boşa harcamanın tek yolu kesişmelerdir. Düzlemde ise bir eşleştirme düz, kesişmesiz ve yine de yanlış olabilir. Brenier teoremi bunda neyin eksik olduğunu söyler. Optimal bir harita dışbükey bir fonksiyonun gradyanıdır ve çeyrek dönüş hiçbir şeyin gradyanı değildir: bir gradyanın türevi simetrik bir matristir, oysa $\mathbf{R}$ simetrik değildir.

<!--en:a1f4e0bf-->
![Bir Gauss dağılımını taşımanın üç yolu. (a) $t=0$ anındaki $\mathcal{N}(0,4)$ verisinin $t=1$ anındaki $\mathcal{N}(0,1)$ gürültüsüyle on eşit aralıklı kantil düzeyi ($0.05, 0.15, \ldots, 0.95$) için çizilmiş bağımsız eşleştirmesi: doğru parçaları kesişir ve ortalama karesel yer değiştirme $5$ olur. (b) $x_0=2\epsilon$ sıralı eşleştirmesi asla kesişmez ve maliyeti karesel Wasserstein uzaklığı olan $1$ değerindedir. (c) Düzlemde çeyrek tur döndürülen standart bir Gauss bulutu. Dönme yaylarının (kesikli çizgiler) kinetik enerjisi $\pi^2/2$ düzeyindedir. Her noktayı çeyrek dönüşüyle eşleştiren kirişler (oklu çizgiler) düzdür, asla kesişmez ve $4$ maliyet çıkarır. Bulut başladığı yerde sonlandığından $W_2^2=0$ olur: iki boyutta düz ve kesişmesiz bir eşleştirme optimal olmak zorunda değildir.](../img/mdl-dyn-couplings-energy.svg)

<!--en:888ad0c6-->
Bir eşleştirme yalnızca her parçacığın nerede sonlandığını kaydeder. Aradaki hareket nasıl ücretlendirilmelidir? Bir $\mathbf{x}_t$ yolu boyunca birim zamanda $\mathbf{x}_1$ noktasından $\mathbf{x}_0$ noktasına giden tek bir parçacığı ele alalım. Zaman ortalaması için Jensen eşitsizliği gereği,

<!--en:3655d4a6-->
burada eşitlik yalnızca hız sabitse sağlanır. Karesel süratin integrali sabit süratli düz doğru üzerinde en küçüktür ve her sapma ile her tempo değişimi için bedel keser. Bunun parçacıklar üzerindeki ortalaması bir akışın **kinetik enerjisidir**: $\int_0^1 \mathbb{E}\|\mathbf{u}_t(\mathbf{x}_t)\|^2\, dt$. Atlıkarıncanın kinetik enerjisi $(\pi/2)^2\, \mathbb{E}\|\mathbf{x}\|^2 = \pi^2/2 \approx 4.9$ olup tamamı boşa harcanır.

<!--en:84d234af-->
Kinetik enerji aynı uç noktalara sahip akışları da sıralar. $\mathcal{N}(0, 4)$ verisi ile $\mathcal{N}(0, 1)$ gürültüsü arasındaki üç akışı ele alalım: sıralı eşleştirmenin düz akışı, bağımsız eşleştirme altında düz doğru parçalarının marjinal akışı ve :numref:`sec_mdl-score-velocity-dictionary` içindeki kosinüs yolu. Hangisi en düşük maliyetlidir ve düz doğru parçalarından birleştirilmiş bir akış böyle olmayan bir akışı geride bırakır mı? Üçünün de $\mathcal{N}(0, s_t^2)$ Gauss marjinalleri vardır; dolayısıyla hızları $(\dot{s}_t/s_t)\, x$ ve kinetik enerjileri $\int_0^1 \dot{s}_t^2\, dt$ olur (Alıştırma :exref:`ex_mdl-flow-matching-transport-kinetic-energy`). Hücre önce örnekleri sıralayarak $5$ ve $1$ olan iki eşleştirme maliyetini doğrular.

<!--en:05e0cd24-->
Sıralı düz akış en düşük maliyetli olandır ve kinetik enerjisi $W_2^2 = 1$ değerindedir. Şaşırtıcı olan diğer ikisinin sırasıdır. Bağımsız eşleştirmenin düz doğru parçaları, kosinüs yolunun $1.23$ maliyetinden daha yüksek olan $1.86$ maliyetli bir marjinal akış üretir. Bunun $s_t^2 = 4(1 - t)^2 + t^2$ varyansı $t$ değeri $1$ anından $0.8$ değerine düşerken önce küçülür, sonra büyür; dolayısıyla parçacıkları önce içe, sonra geri dışa hareket eder. Yanlış eşleştirme altındaki düz koşullu doğru parçaları düz bir akış oluşturmaz.

<!--en:1fe155e5-->
### Benamou-Brenier Teoremi

<!--en:2ad9cd9e-->
Üç akışın en düşük maliyetlisi tam olarak en düşük maliyetli eşleştirmenin maliyeti olan $W_2^2$ kadar tuttu. Bu, Gauss dağılımlarına özgü bir rastlantı değildir. İki dağılım arasındaki en düşük maliyetli akış her zaman en düşük maliyetli eşleştirmenin tuttuğu kadar tutar ve bu akış, söz konusu eşleştirmenin her çiftini kendi doğru parçası boyunca sabit süratle taşıyan akıştır. Bu, bölümün en derin gerçeğidir. Uç noktaları eşleştiren :eqref:`eq_mdl-w2` statik problemini akış eşleştirmenin eğittiği nesnelere, yani akışlara bağlar.

<!--en:2fc42dfc-->
**Teorem (Benamou-Brenier).** *$p_0$ ve $p_1$ sonlu ikinci momentlere sahip olsun ve bunlardan biri, burada $p_1$ gürültüsü, bir yoğunluğa sahip olsun. $\mathbf{u}_t$ sürekli türevlenebilir ve $t$ zamanından bağımsız bir sabitle $\mathbf{x}$ cinsinden Lipschitz ise ve $(p_t, \mathbf{u}_t)$ çifti $p_0$ ve $p_1$ uç noktalarıyla süreklilik denklemini sağlıyorsa bu çifte kabul edilebilir diyelim. (i) Kabul edilebilir her çiftin kinetik enerjisi en az $W_2^2(p_0, p_1)$ kadardır. (ii) Optimal bir kuplajın çiftlerini düz doğru parçalarıyla birleştirin. Bu yolun marjinal hızı kabul edilebilir ise kinetik enerjisi $W_2^2(p_0, p_1)$ olur; öyle ki kabul edilebilir çiftler üzerinden alınan minimumla,* :cite:`Benamou.Brenier.2000`

<!--en:8a28541d-->
(ii) şıkkındaki koşul, örneğin Brenier haritası türevi ve ters türevi sınırlı düzgün bir difeomorfizma olduğunda sağlanır. Bu koşul olmadan da minimum, karesi entegre edilebilir hıza sahip süreklilik denkleminin zayıf çözümleri üzerinden alındığında eşitlik geçerliliğini korur. Bu genel formu ispatlamıyoruz, ancak örneklerimizin buna ihtiyacı vardır: iki nokta için optimal alan $1/t$ eğimine sahiptir ve kabul edilebilir değildir.

<!--en:aa1b2b0f-->
**İspat.** En küçük kinetik enerjiyi alttan ve üstten $W_2^2$ ile sınırlıyoruz. II. adım (i) alt sınırını, III. adım ise (ii) şıkkını verir.

<!--en:e6608e07-->
I. *Her akış bir kuplaj tanımlar.* $\mathbf{Z}_t$, $\mathbf{Z}_1 \sim p_1$ başlangıcından zamanda geriye doğru $\dot{\mathbf{Z}}_t = \mathbf{u}_t(\mathbf{Z}_t)$ denklemini çözsün. Reflow önermesinde kullanılan teklik gerçeği uyarınca her $t$ için $\mathbf{Z}_t \sim p_t$ olur; dolayısıyla $(\mathbf{Z}_0, \mathbf{Z}_1)$, $p_0$ ve $p_1$ dağılımlarının bir kuplajıdır.

<!--en:9d3d2c87-->
II. *Alt sınır.* Bu kuplajın maliyeti en az $W_2^2$ kadardır ve zaman ortalaması için Jensen eşitsizliği onu üstten kinetik enerjiyle sınırlar:

<!--en:95e42b41-->
III. *Üst sınır.* Optimal bir $\pi^\star$ kuplajı ve onun $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t = \mathbf{x}]$ marjinal hızına sahip $\mathbf{X}_t = (1 - t)\mathbf{X}_0 + t\mathbf{X}_1$ düz aradeğerlemesini alın. Zayıf formdaki marjinal hız önermesi gereği bu çift doğru uç noktalarla süreklilik denklemini sağlar ve koşullu Jensen eşitsizliği gereği kinetik enerjisi şöyledir:

<!--en:f57ac540-->
İki sınır birbiriyle buluşur. $\blacksquare$

<!--en:f402ec81-->
Teorem model hakkında ne söyler? Doğrultulmuş akışı optimal bir eşleştirme üzerinde eğittiğinizde girişteki dileğimiz gerçekleşir: taban sıfırdır, tam alan her yörünge boyunca sabittir ve birim uzunlukta tek bir Euler adımı onu hatasız entegre eder. Her iki özellik de iki eşitsizliğiyle Reflow önermesinde karşılaştığımız ispattaki eşitlik durumlarıdır. Optimal bir kuplajın akışı kabul edilebilir olduğunda alt sınıra ulaşır; dolayısıyla III. adımdaki eşitsizlik onun için bir eşitliktir ve koşullu varyans sıfırdır: optimal bir kuplajın doğru parçaları kesişmez. II. adımdaki Jensen eşitsizliği yalnızca her parçacık sabit hızla hareket ediyorsa sıkıdır; dolayısıyla her minimize edici parçacıklarını sabit süratle düz doğrular boyunca taşır. Çeyrek dönüş örneğinin gösterdiği gibi bunun tersi geçerli değildir. Bir akış en düşük maliyetli olmaksızın düz, kesişmesiz ve tek adımda kesin olabilir; $W_2^2$ değerine ancak eşleştirmesi de optimalse ulaşır (Alıştırma :exref:`ex_mdl-flow-matching-transport-reflow-fixed-points`).

<!--en:4566db42-->
O halde hedef optimal bir kuplajdır ve uygulamada buna yönelik iki yaklaşıklama vardır. Reflow model aracılığıyla yeniden eşleştirme yapar. *Mini yığın optimal taşıma* eşleştirmesi :cite:`Tong.Fatras.Malkin.ea.2023,Pooladian.BenHamu.DomingoEnrich.ea.2023` ise eğitilmiş bir modele ihtiyaç duymaz: her eğitim adımından önce yığındaki gürültü ve veri noktalarını en küçük toplam karesel uzaklıklı atamayla yeniden eşleştirir. Alıştırma :exref:`ex_mdl-flow-matching-transport-minibatch-ot`, iki hilali bu eşleştirmeyle eğitir ve bunun kayıp platosuna, tek adım puanına ve çiftlerin uzunluğuna ne yaptığını ölçer. İki yöntem de iki dağılımın gerçek optimal kuplajını bulamaz. Yığın planı yığına bağlıdır. Reflow ise çeyrek dönüş örneğinin gösterdiği gibi optimal olsun ya da olmasın kesişmesiz herhangi bir eşleştirmede durur ve üstelik ilk modelin hatalarını miras alır.

<!--en:eba4c8e0-->
## Öğrenilmiş Bir Alanla Örnekleme

<!--en:b534fa50-->
Akışı düzleştirmek ağ çağrılarından tasarruf etmenin bir yoludur. Diğer yol ise bu çağrıları daha iyi kullanmaktır: daha yüksek mertebeden bir çözücü ya da yolun hareket ettiği yerlere yerleştirilmiş adımlar. Bu olanak öğrenilmiş bir hız kadar öğrenilmiş bir skora da açıktır; çünkü :numref:`sec_mdl-score-based-generative-modeling` içindeki olasılık akışı ODE'si skoru bir hız alanına, varyansı koruyan bir yolda ise bizzat akış eşleştirmenin öğreneceği alana dönüştürür. Bir örnek, çözücü aşaması başına bir alan değerlendirmesine mal olur ve soru bu bütçenin nasıl kullanılacağıdır. İçindeki her hatanın çözücüye ait olması için öğrenme hatası olmayan bir alan üzerinde tek bir deney çalıştırıyoruz.

<!--en:cd2ad25d-->
Heun yöntemi ikinci mertebedendir ancak alanı adım başına iki kez değerlendirir. İki değerlendirmeye değer mi? $\beta(t)$ fonksiyonunun $0.1$ değerinden $20$ değerine doğrusal olarak yükseldiği varyansı koruyan çizelge altında, $\pm 2$ konumlarında $0.25$ varyanslı bileşenlere sahip bölüm karışımının *tam* skoruyla olasılık akışı ODE'sini alıyoruz. Hücre, Euler ve Heun yöntemleriyle (:numref:`sec_mdl-euler-runge-kutta`) $t = 1$ anından $t = 0$ anına integral alır ve $8{,}000$ başlangıç noktasının uç noktalarını $800$ adımlı bir Heun çözümüyle karşılaştırır. Her iki yönteme de iki farklı zaman ızgarası üzerinde harcanmak üzere $10$ ila $80$ alan değerlendirmelik aynı bütçeler (yazdırılan tablonun "fonksiyon değerlendirme sayısı" anlamına gelen NFE satırı) verilir: $t$ üzerinde eşit adımlar ve adımları $t = 0$ veri ucuna doğru küçülen $k = 0, \ldots, K$ için $t_k = (1 - k/K)^2$ *karesel* ızgarası. Heun hatası adımın karesi gibi, Euler hatası ise adımın kendisi gibi küçülür; dolayısıyla yeterince değerlendirmeyle Heun mutlaka kazanmalıdır. On değerlendirme yeterli midir?

<!--en:3df3dc47-->
Düzgün ızgarada mertebeler azalma hızlarında kendini gösterir. Bütçenin her iki katına çıkışı Euler hatasını yaklaşık ikiye, Heun hatasını ise yaklaşık üçten dörde doğru büyüyen bir çarpana böler. Eşit maliyette ise Heun $10$ değerlendirmede (Euler'in $0.04$ değerine karşılık yaklaşık $0.08$) ve $20$ değerlendirmede ($0.02$ değerine karşılık neredeyse $0.03$) kaybeder ve ancak $40$ değerlendirmeden itibaren öne geçer. Karesel ızgarada ise Heun her bütçede kazanır ve $10$ değerlendirmedeki yaklaşık $0.03$ hatası, her iki ızgaradaki Euler hatasının da altındadır. Euler ise ters yönde hareket eder: karesel ızgara onun hatasını iki katından fazlasına çıkarır. Bu alanda küçük bütçelerde hangi çözücünün kazanacağını ızgara belirler.

<!--en:9faa611e-->
Birinci mertebeden bir yöntem ikinci mertebeden bir yöntemi nasıl geride bırakabilir? Uç nokta hatası işaretli adım hatalarının toplamıdır ve işaretli hatalar birbirini götürebilir. Sonraki hücre bunun ne ölçüde gerçekleştiğini ölçer. Tam yolun bir noktasından başlatılan $k$. kaba adımın hatasını alır ve bunu uç noktanın o zamandaki bir yer değiştirmeye olan, tam akışın komşu bir yörüngesinden okunan duyarlılığıyla çarpar. $c_k$ çarpımı, birinci mertebeye kadar adımın uç nokta hatasına katkısıdır. Hücre iki tablo yazdırır: toplama işleminden sağ çıkan $|\sum_k c_k| / \sum_k |c_k|$ payı ve başlangıç noktaları üzerinden ortalaması alınmış olarak herhangi bir birbirini götürme öncesindeki $\sum_k |c_k|$ toplamı. Son satırı ise her yol uzunluğunun ne kadarının $t = 1$ ile $t = 0.5$ arasında yattığını söyler.

<!--en:8352b3bd-->
$t = 0.5$ anına gelindiğinde yollar toplam uzunluklarının onda birinden azını kat etmiştir; çünkü bu sürenin büyük bölümünde gürültülü dağılım, skoru sürüklenmeyi götüren $\mathcal{N}(0, 1)$ dağılımına yakındır. $t$ üzerindeki eşit adımlar bütçenin yarısını bu onda birlik kısma harcar; sıklaştırılmış bir ızgarayı denemenin asıl nedeni budur.

<!--en:76ee7482-->
Paylar Euler'in üstünlüğünü açıklar. Eşit adımlarda her bütçede Heun adım hatalarının yarısından fazlasına karşılık Euler adım hatalarının yalnızca yaklaşık sekizde biri uç noktada sağ kalır. Birbirini götürme öncesinde Euler'in adım hataları daha büyük olanlardır: ikinci tablodaki toplamları her bütçede Heun'unkinin iki katından fazladır. Onların da aynı büyüklükte bir payı sağ kalsaydı Euler her yerde kaybederdi. Üstünlüğü birbirini götürmeden kaynaklanır; bu da yöntemin değil, bu ızgara üzerindeki bu alanın bir özelliğidir. Karesel ızgara bunu elinden alır: orada Euler adım hatalarının yaklaşık üçte biri, Heun adım hatalarının ise dörtte biri ila beşte ikisi sağ kalır.

<!--en:9d6a2105-->
Şaşırtıcı biçimde karesel ızgaranın değiştirdiği şey neredeyse yalnızca bundan ibarettir. Toplamlar ızgarayı neredeyse hiç fark etmez. $10$ değerlendirmede Heun için toplam eşit adımlarda $0.13$, karesel ızgarada $0.125$ olur ve ikisi her bütçede birbirinin yüzde birkaçı yakınında kalır. Euler'in toplamı karesel ızgarada $10$ değerlendirmede yaklaşık yedide bir, $80$ değerlendirmede ise onda bir oranında daha bile küçüktür; buna karşın uç nokta hatası iki katından fazlasına çıkar. Yani adımları sıklaştırmak adım hatalarını toplamda yalnızca çok az küçültmüştür. Asıl değiştirdiği şey bunların ne kadarının birbirini götürdüğüdür; bu da Heun'un kazancına ve Euler'in kaybına yol açmıştır. Karesel ızgara göründüğünden daha kabadır: $t$ anındaki adımı eşit adımın yaklaşık $2\sqrt{t}$ katıdır; $t = 1/4$ altında daha kısa, üzerinde ise daha uzundur.

<!--en:6ab163b0-->
Görüntü modellerinin örnekleyicileri de adımlarını veriye doğru sıklaştırır ve :numref:`sec_diffusion-samplers` kapsamında anlatıldığı gibi bunun ölçüsünü deneysel ölçümle ayarlar :cite:`Karras.Aittala.Aila.ea.2022`. Tablolarımız neden ölçüm yapmak zorunda olduklarını gösterir: tek bir ızgara üzerinde yapılan çözücü karşılaştırması o ızgara hakkında bir önermedir.

<!--en:b822572d-->
İki soru açık kalır. Yüksek boyutta optimal eşleştirmenin düşük maliyetle nasıl bulunacağını kimse bilmez; Reflow ve yığın yeniden eşleştirmesi buna yalnızca yaklaşır. Bölümün başladığı soru, yani bir modelin en az kaç adım atabileceği ise her yeni alan için hâlâ denemeyle yanıtlanır: adımların sayısı ve yerleşimi türetilmez, ayarlanır. :numref:`chap_diffusion` her iki soruyu da görüntüler için ele alır.

<!--en:30ac03ff-->
## Özet

<!--en:bf785e3e-->
Gürültüden veriye giden yol seçilebilir. Onu üreten hız, örnek bazlı yolların hızlarının sonsal ortalamasıdır; dolayısıyla koşullu akış eşleştirme onu bu yolların ne kadar uyuşmadığını ölçen bir $C$ kayıp tabanıyla en küçük kareler yöntemiyle eğitir. Bu bölümün ve bir öncekinin her modeli bu şekilde eğitilir: kapalı biçimde bilinen örnek bazlı bir büyüklüğün koşullu ortalamasına uyum sağlar ve bir çözücüyle örnekleme yapar. Bir Gauss yolu üzerinde skor, gürültü ve hız tek bir sonsal ortalamanın afin fonksiyonlarıdır; bu nedenle tek bir ağ bunların herhangi biri olarak okunabilir. Düz koşullu yollar doğru parçalarının kesiştiği her yerde eğri bir akış verir; Reflow gürültüyü akışın kendi uç noktalarıyla yeniden eşleştirir, taşıma maliyetini artırmaz ve iki hilal üzerinde tek bir Euler adımının otuz iki adımı yakalamasını sağlar. Maliyet, uç noktalar arasındaki herhangi bir akışın en küçük kinetik enerjisi olan karesel Wasserstein uzaklığının altına düşemez; sabit süratli düz hareket bu değere yalnızca optimal bir eşleştirme altında ulaşır. Bir alanın kaç adıma ihtiyaç duyduğu adımların nereye yerleştirildiğine de bağlıdır; çünkü adım hatalarının ne kadarının birbirini götüreceğini ızgara belirler. Bölüm karışımının tam alanı üzerinde Heun yöntemi tekdüze bir ızgarada yaklaşık $40$ değerlendirmenin altında Euler yöntemine kaybeder ve veriye doğru sıklaştırılmış bir ızgarada her bütçede kazanır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:107a5b9d-->
1. **Stokastik aradeğerleyiciler.** ● :citet:`Albergo.Boffi.VandenEijnden.2023`, bu bölümün ve bir öncekinin yollarını $\mathbf{x}_t = a_t \mathbf{x}_0 + b_t \mathbf{x}_1 + c_t \mathbf{w}$ biçiminde yazar; burada $(\mathbf{x}_0, \mathbf{x}_1)$ çifti $p_0$ ve $p_1$ dağılımlarının bir kuplajından çekilir, $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ her ikisinden de bağımsızdır ve düzgün çizelgeler $a_0 = b_1 = 1$ ile $a_1 = b_0 = c_0 = c_1 = 0$ koşullarını sağlar. Gauss bir $p_1$ ile difüzyon ve doğrultulmuş akış yolları $c \equiv 0$ tek taraflı durumudur; $c_t \mathbf{w}$ gizil terimi ise keyfi $p_0$ ve $p_1$ arasındaki iki taraflı yollara hizmet eder.
    1. :eqref:`eq_mdl-marginal-velocity` marjinal hızında $\mathbf{z} = (\mathbf{x}_0, \mathbf{x}_1, \mathbf{w})$ alın. Bunun $\mathbb{E}[\dot{a}_t \mathbf{x}_0 + \dot{b}_t \mathbf{x}_1 + \dot{c}_t \mathbf{w} \mid \mathbf{x}_t = \mathbf{x}]$ olduğunu gösterin ve karşılık gelen :eqref:`eq_mdl-cfm-loss` CFM kaybını yazın.
    1. Her ikisi de bağımsız uç noktalara ve $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ dağılımına sahip olmak üzere, :eqref:`eq_mdl-rf-path` doğrultulmuş akışını ve veri ile gürültü katsayıları $\cos \tfrac{\pi t}{2}$ ve $\sin \tfrac{\pi t}{2}$ olan kosinüs yolunu geri veren çizelgeleri yazın.
    1. $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$, bağımsız uç noktalar ve $c_t > 0$ için aradeğerleyicinin, $c \equiv 0$ ve $b_t$ yerine $\sqrt{b_t^2 + c_t^2}$ konmuş aradeğerleyiciyle aynı marjinal hıza sahip olduğunu gösterin.
    1. $c_t > 0$ için $\nabla \log p_t(\mathbf{x}) = -\mathbb{E}[\mathbf{w} \mid \mathbf{x}_t = \mathbf{x}] / c_t$ olduğunu gösterin. $p_1$ bir Gauss yerine keyfi bir dağılım olduğunda iç gürültü ne sağlar?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-stochastic-interpolants`

<!--en:8dd8e4b1-->
1. **Geç kararlar.** $\pm a$ verili iki nokta örneğini ele alın.
    1. $+a$ noktasına $w$ ağırlığını ve $-a$ noktasına $1 - w$ ağırlığını verin. :eqref:`eq_mdl-two-point-velocity` türetimini tekrarlayın ve sonsal ortalamanın $a \tanh\big((1 - t)\, a x/t^2 + \tfrac12 \log\tfrac{w}{1 - w}\big)$ biçimini aldığını gösterin. $t = 1$ anından $t = 0$ anına tek bir Euler adımı şimdi nereye iner?
    1. Eşit ağırlıklar için $\partial_x u_t(0) = \big(1 - (1 - t)\, a^2/t^2\big)/t$ olduğunu ve $t$ azaldıkça orijinin $a = 2$ için $2\sqrt{2} - 2 \approx 0.83$ olan $t^* = \tfrac12\big(\sqrt{a^4 + 4a^2} - a^2\big)$ anında çekicilikten iticiliğe döndüğünü gösterin. $a \to \infty$ ve $a \to 0$ iken $t^*$ nasıl davranır? Her iki limiti de yorumlayın.
    1. Orijinden uzakta $\partial_x u_t$ eğiminin $1/t$ değerine yaklaştığını ve $t = h$ anından $t = 0$ anına bir Euler adımının $\tanh$ fonksiyonunun doyuma ulaştığı herhangi bir noktadan tam olarak $\pm a$ üzerine indiğini gösterin. O halde akışın hangi kısmı sabit adımlı bir çözücüyü sınırlar ve hangi zamanlarda?
    1. Taban, $\textrm{Var}(x_0 \mid x_t = x) = a^2 \operatorname{sech}^2\big((1 - t)\, a x/t^2\big)$ olmak üzere $C = \mathbb{E}_t \mathbb{E}_x \textrm{Var}(x_0 \mid x_t)/t^2$ ile verilir. $C \le a^2 + 1$ olduğunu gösterin. Ardından $(x - x_0)/t$ koşullu hızı orada sınırsız olmasına rağmen $t = 0$ yakınındaki zamanların $C$ değerine neden neredeyse hiç katkıda bulunmadığını açıklayın. $0$ yakınında $x_t$ yoğunluğunun $e^{-(1 - t)^2 a^2/2t^2}/t$ mertebesinde olduğu gerçeğini kullanın.
   :exlabel:`ex_mdl-flow-matching-transport-late-decisions`

<!--en:f06f2ee0-->
1. **Gauss yollarının kinetik enerjisi.**
    1. Tek boyutta $p_t = \mathcal{N}(0, s_t^2)$ ise $u_t(x) = (\dot{s}_t/s_t)\, x$ hızının süreklilik denklemini sağladığını ve kinetik enerjisinin $\int_0^1 \dot{s}_t^2\, dt$ olduğunu gösterin. Bir Gauss bulutu neden başka bir hıza ihtiyaç duymaz?
    1. $\mathcal{N}(0, 4)$ verisi ve $\mathcal{N}(0, 1)$ gürültüsü için hücredeki üç akışın, yani sıralı eşleştirmenin düz akışının, bağımsız eşleştirme altında düz doğru parçalarının marjinal akışının ve kosinüs yolunun $s_t$ ifadelerini yazın. İlk iki kinetik enerjinin tam olarak $1$ ve $5 - \pi$ olduğunu gösterin.
    1. Bağımsız eşleştirmeyi $\mathcal{N}(0, 1)$ verisi için tekrarlayın. $W_2^2 = 0$ olmasına rağmen marjinal akışının $2 - \pi/2 \approx 0.43$ kinetik enerjisine sahip olduğunu gösterin. Hangi eşleştirmenin maliyeti sıfırdır ve onun akışı nedir?
   :exlabel:`ex_mdl-flow-matching-transport-kinetic-energy`

<!--en:0f77541c-->
1. [code] **İki nokta üzerinde tek bir Reflow turu.** İki nokta örneğindeki $\pm a$ verisini, $\mathcal{N}(0, 1)$ gürültüsünü, bağımsız eşleştirmeyi ve :eqref:`eq_mdl-two-point-velocity` marjinal akışını alın.
    1. :numref:`subsec_mdl-flow-order` içindeki sıra koruma önermesini ve simetriyi kullanarak $t = 1$ anından $t = 0$ anına akış haritasının $\epsilon \mapsto a \operatorname{sign}(\epsilon)$ olduğunu, dolayısıyla tek bir Reflow turunun sıralı eşleştirmeyi ürettiğini gösterin.
    1. Bunun maliyetinin bağımsız eşleştirmedeki $a^2 + 1 = 5$ değerine karşılık $a^2 - 2a\sqrt{2/\pi} + 1$, yani $a = 2$ için yaklaşık $1.81$ olduğunu gösterin ve bu maliyetin neden $W_2^2$ olduğunu açıklayın.
    1. Reflow uygulanmış $(1 - t)\, a \operatorname{sign}(\epsilon) + t\, \epsilon$ doğru parçalarının asla kesişmediğini, dolayısıyla ikinci turun tabanının $C = 0$ olduğunu gösterin ve alanını yazın. Bunun tek bir Euler adımı kesin midir?
    1. Kapalı formdaki alanı $t = 1$ anındaki $20{,}000$ Gauss çekilişinden $t = 10^{-3}$ anına kadar RK4 ile entegre edin (alanın eğimi $1/t$ gibi büyüdüğünden $0$ noktasına varmadan durun) ve uç noktalar ile maliyeti kontrol edin.
    1. Bağımsız eşleştirmenin tabanı $a = 2$ için $C \approx 2.03$ değerindedir. Bunu Alıştırma :exref:`ex_mdl-flow-matching-transport-late-decisions` içindeki (d) şıkkında verilen formülden sayısal integrasyonla hesaplayın ve $99\%$ kadarının üzerinde toplandığı zamanı bulun. Reflow önermesinin $\mathbb{E}\|\mathbf{Z}_1 - \mathbf{Z}_0\|^2 \le \mathbb{E}\|\mathbf{X}_1 - \mathbf{X}_0\|^2 - C$ sınırını kontrol edin. Burada ne kadar gevşeklik bırakır?
   :exlabel:`ex_mdl-flow-matching-transport-reflow-two-points`

<!--en:cd1a4b95-->
1. [code] **Mini yığın optimal taşıma eşleştirmesi.** `independent_pairs` fonksiyonunu, yığınını $256$ gürültü noktası ve $256$ veri noktasından oluşan bloklar halinde çeken ve her bloğu en küçük toplam karesel uzaklıklı atamayla yeniden eşleştiren ($256 \times 256$ maliyet matrisi üzerinde `scipy.optimize.linear_sum_assignment`) bir örnekleyiciyle değiştirin ve `train_rf` ile eğitin.
    1. Kayıp platosunu, $1$, $2$, $8$ ve $32$ adımdaki karesel enerji uzaklığını ve yeniden eşleştirme öncesi ile sonrasındaki ortalama karesel çift uzunluğunu raporlayın. Bağımsız eşleştirmeyle ve Reflow ile karşılaştırın.
    1. Yeniden eşleştirilmiş bir gürültü noktasının hâlâ standart bir Gauss çekilişi ve yeniden eşleştirilmiş bir veri noktasının hâlâ veriden bir çekiliş olduğunu, dolayısıyla marjinal alanın hâlâ $p_1$ dağılımını $p_0$ dağılımına taşıdığını gösterin.
    1. Yığın eşleştirmesinin neden iki dağılımın optimal bir kuplajı olmadığını ve blok büyüklüğü arttıkça ne olduğunu açıklayın. İki yeniden eşleştirme yönteminden hangisi eğitilmiş bir modele ihtiyaç duyar ve hangisi onun hatalarını miras alır?
   :exlabel:`ex_mdl-flow-matching-transport-minibatch-ot`

<!--en:0d3460ff-->
1. **Tahmin hedeflerinin koşullandırılması.** Tek boyutlu $x_0 \sim \mathcal{N}(0, 1)$ verisi ve kosinüs yoluyla :eqref:`eq_mdl-gaussian-path` Gauss yolunu alın.
    1. :numref:`tab_mdl-score-noise-velocity` içindeki örneklenmiş eğitim hedeflerinin varyanslarını $t$ zamanının fonksiyonları olarak hesaplayın: $-\epsilon/\sigma_t$ koşullu skoru, $\epsilon$ gürültüsü, $x_0$ temiz noktası, $\dot{\alpha}_t x_0 + \dot{\sigma}_t \epsilon$ hızı ve $\alpha_t \epsilon - \sigma_t x_0$ biçimindeki $\mathbf{v}$-hedefi. Hangileri patlar ve yolun hangi ucunda?
    1. Gürültü üzerinde eğitilmiş bir ağ $\delta$ hatasıyla $\hat{\epsilon}$ çıktısı üretir. Dolaylı $(x - \sigma_t \hat{\epsilon})/\alpha_t$ temiz noktasının $\sigma_t \delta/\alpha_t$ hatasını taşıdığını ve $\delta$ hatalı bir temiz nokta tahmininin ima ettiği gürültünün $\alpha_t \delta/\sigma_t$ hatasını taşıdığını gösterin. Her biri yolun hangi ucunda büyütülür?
    1. Kosinüs yolu üzerinde hız hedefinin $\mathbf{v}$-hedefinin $\pi/2$ katına eşit olduğunu, dolayısıyla $\mathbf{v}$-tahmininin hız tahmini olduğunu ve bir gürültü tahmininin ima ettiği hızın $\pi\delta/(2\alpha_t)$ hatasını taşıdığını gösterin. Hangi parametrelendirmeler hatayı her iki uçta da sınırlı tutar?
    1. :numref:`tab_mdl-score-noise-velocity` dönüşümleri her veri için geçerlidir. :eqref:`eq_mdl-score-velocity` bağıntısını $t = 0.4$ anında kosinüs yolu üzerindeki $\tfrac12 \mathcal{N}(-2, 0.25) + \tfrac12 \mathcal{N}(2, 0.25)$ karışımı üzerinde sayısal olarak kontrol edin. Bir $x$ noktaları ızgarası üzerinde marjinal hızı bir kez her bileşeni kendi sonsal olasılığıyla ağırlıklandırarak $\dot{\alpha}_t x_0 + \dot{\sigma}_t \epsilon$ ifadesinin sonsal ortalaması olarak, bir kez de gürültülü karışımın skorundan hesaplayın. İkisi yuvarlama hatasına kadar uyuşmalıdır. Karışım ağırlıkları $0.8$ ve $0.2$ olduğunda hesaplamadaki hangi sayılar değişir, hangileri değişmez?
   :exlabel:`ex_mdl-flow-matching-transport-target-conditioning`

<!--en:9d04625d-->
1. **Reflow marjinalleri korur ve duraksayabilir.**
    1. Koşullu dağılımları nokta kütleleri olan düz yol için Reflow önermesinin (i) şıkkını ayrıntılı olarak ispatlayın. Tıkız destekli düzgün bir $\varphi$ test fonksiyonu için zayıf formdaki süreklilik denklemi olan $\frac{d}{dt}\mathbb{E}\,\varphi(\mathbf{X}_t) = \mathbb{E}\big[\nabla\varphi(\mathbf{X}_t) \cdot \mathbf{u}_t(\mathbf{X}_t)\big]$ bağıntısını gösterin. Kule özelliği nerede ve Lipschitz varsayımı nerede kullanılır?
    1. $\pi_k$, $k$ tur sonrasındaki eşleştirme olsun. $\mathbb{E}_{\pi_k}\|\mathbf{x}_1 - \mathbf{x}_0\|^2$ dizisinin artmayan ve alttan $W_2^2$ ile sınırlı, dolayısıyla yakınsak olduğunu gösterin.
    1. Bir tur hiçbir şeyi değiştirmiyorsa, yani $\pi_{k+1} = \pi_k$ ise $\pi_k$ için $C = 0$ olduğunu gösterin. Tek boyuttaki sabit noktayı belirleyin.
    1. İki boyutta her $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ noktasını, $\mathbf{R}$ çeyrek dönüş matrisi olmak üzere $\mathbf{R}\mathbf{x}_0$ ile eşleştirin. $\big((1 - t)\mathbf{I} + t\mathbf{R}\big)\mathbf{x}_0$ doğru parçalarının asla kesişmediğini (özdeğerleri $(1 - t) \pm \mathrm{i}\, t$ olduğundan matris her $t$ için tersinirdir), dolayısıyla $C = 0$ olduğunu ve $W_2^2 = 0$ değerine karşılık maliyet $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$ iken Reflow işleminin hiçbir şeyi değiştirmediğini gösterin. Hangi $\mathbf{A}$ matrisleri için $\mathbf{x} \mapsto \mathbf{A}\mathbf{x}$ doğrusal haritası dışbükey bir fonksiyonun gradyanıdır ve dolayısıyla $\mathcal{N}(\mathbf{0}, \mathbf{I})$ dağılımının kendi görüntüsüyle optimal eşleştirmesidir?
   :exlabel:`ex_mdl-flow-matching-transport-reflow-fixed-points`

<!--en:c6fa5d85-->
1. [code] **Bir akış eşleştirme modeli için stokastik örnekleyici.** ●
    1. $\alpha_t = 1 - t$, $\sigma_t = t$ düz yolu üzerinde $\nabla \log p_t(\mathbf{x}) = -\big(\mathbf{x} + (1 - t)\, \mathbf{u}_t(\mathbf{x})\big)/t$ elde etmek üzere :eqref:`eq_mdl-score-velocity` bağıntısını tersine çevirin.
    1. Her $g \ge 0$ için, zamanda geriye doğru çalışan bir $\bar{\mathbf{W}}$ Brown hareketiyle $t = 1$ anından $t = 0$ anına entegre edilen $d\mathbf{X} = \big[\mathbf{u}_t(\mathbf{X}) - \tfrac12 g^2 \nabla \log p_t(\mathbf{X})\big] dt + g\, d\bar{\mathbf{W}}$ SDE'sinin $p_t$ marjinallerine sahip olduğunu gösterin. $\tau = 1 - t$ koyun, $\tau$ cinsinden Fokker-Planck denklemini yazın ve $\nabla \cdot (p \nabla \log p) = \Delta p$ özdeşliğini kullanın. Skor terimi burada neden eksi işaretiyle girer? Böylece eğitilmiş bir hız alanı bir stokastik örnekleyiciler ailesi tanımlar.
    1. Eğitilmiş iki hilal alanı için örnekleyiciyi $g \in \{0, \tfrac12, 1\}$ ve $K \in \{8, 32, 128\}$ adımla Euler-Maruyama yöntemiyle gerçekleştirin. Skor $t = 0$ anında tekil olduğu için onu yalnızca $t = 1, 1 - 1/K, \ldots, 1/K$ noktalarında değerlendirin ve her çalıştırmanın karesel enerji uzaklığını raporlayın. Verilen bir kalite için hangi $g$ değeri en az adıma ihtiyaç duyar ve $K = 8$ düzeyinde gürültü yardımcı olur mu?
    1. Aynı işlemi Reflow uygulanmış alan için tekrarlayın. Yörüngelerinin düzlüğünden yola çıkarak neden hiçbir tek adımlı stokastik örneğin onun tek adımlı deterministik örneğini yakalayamayacağını açıklayın.
   :exlabel:`ex_mdl-flow-matching-transport-stochastic-sampler`

<!--en:8d978bc2-->
[Tartışmalar](https://d2l.discourse.group/t/36869)

<!--en:de8e941a-->
Akış Eşleştirme, Doğrultulmuş Akışlar ve Optimal Taşıma<br>**olasılık yolları · koşullu akış eşleştirme · skor-hız sözlüğü · Reflow · Wasserstein optimal taşıma**

<!--en:b6ff0af8-->
::: {.slide title="Difüzyon Örnekleyicileri Neden Bu Kadar Çok Adıma İhtiyaç Duyar?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:4e7e144b-->
- **Eğri difüzyon yolları:** OU / VP-SDE gürültü ekleme sürecinden miras kalan olasılık akışı ODE yörüngeleri zaman boyunca bükülür. Bu bölümün karışımı üzerinde yol uzunluklarının $90\%$ değerinden fazlasını $t = 0.5$ altında kat ederler ve bir çözücünün bunları izlemesi için 20–50 adıma ihtiyacı vardır.

<!--en:d758b261-->
- **Sabit süratli düz ideal:** Parçacıklar kesişme olmaksızın $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\mathbf{x}_1$ doğrusu boyunca ilerlerse ($\dot{\mathbf{x}}_t = \mathbf{x}_1 - \mathbf{x}_0$), **tek** bir Euler adımı ($h = 1$) $100\%$ kesindir.

<!--en:30fadf6b-->
- **Akış eşleştirme paradigması:** $p_t$ yolunu doğrudan belirleyin ve en küçük kareler yöntemiyle $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ ağını örnek bazlı hızlar üzerine regrese edin.

<!--en:b1b57b59-->
::: {.slide title="Zaman Kuralı: t = 0 Anında Veri ve t = 1 Anında Gürültü"}

<!--en:50236848-->
[Birleşik Bölüm Saati]{.kicker}

<!--en:ccf7df02-->
Skor tabanlı difüzyonu (§{sec_mdl-score-matching-diffusion-flow}) ve akış eşleştirmeyi (§{sec_mdl-flow-matching-transport}) tam olarak aynı zeminde karşılaştırmak için bu kitap boyunca **tek bir saat** korunur: $\mathbf{x}_0 \sim p_0$ verisi $t = 0$ anında, $\mathbf{x}_1 = \boldsymbol{\epsilon} \sim p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ standart Gauss gürültüsü ise $t = 1$ anında yer alır.

<!--en:230e31fe-->
- **Örnekleme $t = 1$ anından $t = 0$ anına integral alır:** $\mathbf{u}_t(\mathbf{x})$ hızı ileri gürültü ekleme yönünü ($t: 0 \to 1$) gösterir; dolayısıyla üretici bir Euler adımı $\Delta t\,\mathbf{u}_t(\mathbf{x})$ terimini çıkarır.

<!--en:ea5879c0-->
- **Akış eşleştirme makalelerini dönüştürme:** Gürültüyü $t = 0$ anına ve veriyi $t = 1$ anına koyan literatür, $t \mapsto 1 - t$ koyarak, $(\mathbf{x}_0, \mathbf{x}_1)$ çiftini yer değiştirerek ve hızın işaretini $\mathbf{u} \mapsto -\mathbf{u}$ biçiminde ters çevirerek elde edilir.

<!--en:46f0cd6c-->
::: {.slide title="Olasılık Yolları ve Marjinal Hız Alanı"}

<!--en:49a0efea-->
[Akış Eşleştirme Formülasyonu]{.kicker}

<!--en:ead67c6c-->
Bir $\mathbf{u}_t: \mathbb{R}^d \to \mathbb{R}^d$ hız alanı, ikili $\partial_t p_t + \nabla \cdot (p_t\,\mathbf{u}_t) = 0$ süreklilik denklemini sağlıyorsa $p_0$ ile $p_1$ arasındaki bir $(p_t)_{t \in [0, 1]}$ olasılık yolunu **üretir**. $p_0$ yalnızca örnekler aracılığıyla bilindiğinde $(p_t, \mathbf{u}_t)$ ikilisini nasıl inşa ederiz?

<!--en:483186a9-->
- **$p_t$ yolunu koşullu damlalardan birleştirme:** $\mathbf{z} \sim q$ bir koşullama değişkeni (temiz bir $\mathbf{x}_0$ veri noktası ya da eşleşmiş bir $(\mathbf{x}_0, \mathbf{x}_1)$ çifti) olsun ve $\partial_t p_t(\mathbf{x} \mid \mathbf{z}) = -\nabla\cdot\big(p_t(\mathbf{x} \mid \mathbf{z})\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\big)$ denklemini sağlayan bilinen $\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$ hızına sahip hesaplanabilir bir $p_t(\mathbf{x} \mid \mathbf{z})$ koşullu yoğunluğu seçilsin.

<!--en:d5ed02ce-->
- **Önerme (marjinal hız bir sonsal ortalamadır):** $p_t(\mathbf{x}) = \int p_t(\mathbf{x} \mid \mathbf{z})q(\mathbf{z})\,d\mathbf{z}$ karışımı, şu **marjinal hız** ile $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$ süreklilik denklemini sağlar:
  $$\mathbf{u}_t(\mathbf{x}) = \mathbb{E}\!\left[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \,\middle|\, \mathbf{x}_t = \mathbf{x}\right] = \int \mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\,\frac{p_t(\mathbf{x} \mid \mathbf{z})\,q(\mathbf{z})}{p_t(\mathbf{x})}\,d\mathbf{z}$$

<!--en:2b3c177e-->
- **Tek satırlık ispat:** İntegral altında türev almak $\partial_t p_t(\mathbf{x}) = -\nabla\cdot\int p_t(\mathbf{x} \mid \mathbf{z})\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})q(\mathbf{z})\,d\mathbf{z} = -\nabla\cdot\big(p_t(\mathbf{x})\mathbf{u}_t(\mathbf{x})\big)$ sonucunu verir.

<!--en:c630b1e8-->
::: {.slide title="Koşullu Akış Eşleştirme (CFM) Teoremi"}

<!--en:43edd1f9-->
[Simülasyonsuz Eğitim]{.kicker}

<!--en:4b266ef8-->
Marjinal hız $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t = \mathbf{x}]$ sonsal ortalaması olduğundan, regresyon lemması marjinal ve koşullu amaç fonksiyonlarını sabit bir $C$ tabanına kadar birbirine eşitler:

<!--en:8576d6b7-->
- **Kesişme varyansı tabanı $C$:** $C = \mathbb{E}[\operatorname{Var}(\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t)]$ değeri ancak ve ancak farklı örnek yolları hiçbir zaman kesişmiyorsa sıfır olur ($C = 0$).

<!--en:09cb8b65-->
::: {.slide title="Gauss Yollarında Skor-Hız Sözlüğü"}

<!--en:42c84e26-->
[Difüzyon ve Akış Eşleştirmeyi Birleştirme]{.kicker}

<!--en:e794630f-->
Herhangi bir $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol{\epsilon}$ Gauss yolu üzerinde $\mathbf{s}$ skoru, $\hat{\boldsymbol{\epsilon}}$ gürültüsü, $\hat{\mathbf{x}}_0$ temiz noktası ve $\mathbf{u}_t$ hızı birbirinin afin dönüşümleridir:

<!--en:deb85976-->
- **Tek bir sonsal ortalama:** $\mathbf{s}_{\boldsymbol{\theta}}$, $\hat{\boldsymbol{\epsilon}} = -\sigma_t\mathbf{s}$, $\hat{\mathbf{x}}_0 = (\mathbf{x} + \sigma_t^2\mathbf{s})/\alpha_t$ veya $\mathbf{u}_{\boldsymbol{\theta}}$ niceliklerinden herhangi birini öğrenmek, temeldeki bire bir aynı koşullu beklentiyi eğitir.

<!--en:06c1d693-->
::: {.slide title="Çözümlü Kapalı Form: ±2 Konumunda İki Veri Noktası"}

<!--en:9dc306cb-->
[Analitik Akış Eşleştirme]{.kicker}

<!--en:fc682c88-->
$x_t = (1 - t)x_0 + t\epsilon$ düz yolu ($\dot{x}_t = \epsilon - x_0 = \frac{x_t - x_0}{t}$) boyunca $\epsilon \sim \mathcal{N}(0, 1)$ gürültüsüyle **bağımsız** olarak eşleştirilmiş $x_0 \in \{-a, +a\}$ ($a = 2$, her biri $\frac{1}{2}$ olasılıkla) iki veri noktasını ele alalım:

<!--en:c37df62b-->
- **Tam marjinal hız:** Bayes kuralı gereği $\mathbb{E}[x_0 \mid x_t = x] = a\tanh\!\big(\frac{(1-t)ax}{t^2}\big)$ olur ve şu sonucu verir:
  $$u_t(x) = \frac{x - a\tanh\!\big(\frac{(1-t)ax}{t^2}\big)}{t}$$

<!--en:7442a4e5-->
- **Geç mod kararı ($t^* = 2\sqrt{2} - 2 \approx 0.83$):** Orijindeki eğim $\partial_x u_t(0) = \frac{1}{t}\big(1 - \frac{(1-t)a^2}{t^2}\big)$ değerindedir. $t = 1$ anından $t^* = 0.83$ değerine inene kadar $\partial_x u_t(0) > 0$ olması parçacıkları $x = 0$ noktasına *doğru* çeker; orijin ancak $t^* = 0.83$ altında parçacıkları $\pm 2$ yönüne iter.

<!--en:974f7053-->
::: {.slide title="Tek Bir Euler Adımı Bağımsız Çiftleri Neden 0 Noktasına Çökertir?"}

<!--en:b1785a1c-->
[1 Adımda Çökme]{.kicker}

<!--en:a6025d39-->
$t = 1$ anında bir $\mathbf{x}_1 = \boldsymbol{\epsilon}$ gürültü çekilişi, kendisinden bağımsız çekilen $\mathbf{x}_0$ veri eşi hakkında sıfır bilgi taşır; bu yüzden $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_1 = \mathbf{x}] = \mathbb{E}[\mathbf{x}_0]$ ve $\mathbf{u}_1(\mathbf{x}) = \mathbf{x} - \mathbb{E}[\mathbf{x}_0]$ olur. Dolayısıyla $t = 1$ anından $t = 0$ anına $1$ uzunluğunda tek bir Euler adımı **her** örneği $\mathbf{x} - \mathbf{u}_1(\mathbf{x}) = \mathbb{E}[\mathbf{x}_0] = \mathbf{0}$ veri ortalamasına eşler:

<!--en:ac4adb7a-->
::: {.slide title="Doğrultulmuş Akış: Kesişen Düz Doğru Parçaları"}

<!--en:3d6d655b-->
[Marjinal Akış Neden Bükülür?]{.kicker}

<!--en:6b62505a-->
**Doğrultulmuş akış**, $\mathbf{x}_0 \sim p_0$ ve $\boldsymbol{\epsilon} \sim p_1$ örneklerini sabit süratli $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol{\epsilon}$ düz doğru parçaları boyunca eşleştirir ve $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$ ağını en küçük kareler yöntemiyle sabit $\boldsymbol{\epsilon} - \mathbf{x}_0$ farkına karşı eğitir:

<!--en:96f0d904-->
- **Kesişen doğru parçaları ve kesişmeyen ODE akışları:** $(\mathbf{x}_0, \boldsymbol{\epsilon})$ ve $(\mathbf{x}_0', \boldsymbol{\epsilon}')$ gibi iki düz doğru parçası $(\mathbf{x}, t)$ noktasında kesiştiğinde iki farklı hız talep eder.

<!--en:fc2ebf4f-->
- **Ortalama alma eğriliğe yol açar:** $\mathbf{u}_t(\mathbf{x})$ marjinal alanı kesişen hızların ortalamasını alır. Lipschitz bir ODE her noktadan geçen tek bir yörüngeye sahip olduğundan, entegre edilen yollar kesişemez: birbirlerinden **uzağa doğru bükülür** ve uç noktaları takas eder.

<!--en:3cc041e9-->
::: {.slide title="İki Hilal Kıyaslaması ve Karesel Enerji Uzaklığı"}

<!--en:8c0c25b7-->
[2B Örnek Kalitesini Değerlendirme]{.kicker}

<!--en:48748b9e-->
$\mathbb{R}^2$ uzayında akış eşleştirmeyi kıyaslamak için iki hilal dağılımından $8{,}192$ eğitim noktasını standartlaştırıyor ve ayrılmış $2{,}048$ noktaya olan dağılımsal uzaklığı **karesel enerji uzaklığı** aracılığıyla ölçüyoruz:

<!--en:4d073528-->
- **Metrik kalibrasyonu:** Gerçek veri dağılımından $2{,}048$ büyüklüğünde iki bağımsız örneklem sıfırın binde birkaçı dahilinde puan alırken, tüm örnekleri $\mathbf{0}$ veri ortalamasına çökertmek (bağımsız tam alanın 1 Euler adımının yaptığı şey) $\approx 0.9$ puan alır.

<!--en:40f3d9ed-->
::: {.slide title="Eğitim Öncesinde CFM Kayıp Tabanını Tahmin Etme"}

<!--en:59d9b795-->
[Kesişme Varyansı Tabanı]{.kicker}

<!--en:87bead3e-->
Herhangi bir sinir ağını eğitmeden önce, $\mathbf{x}_0$ sonsal varyansının $8{,}192$ eğitim noktası üzerinden ortalamasını alarak koordinat başına indirgenemez tam CFM kayıp tabanı olan $C = \frac{1}{2}\mathbb{E}_{t, \mathbf{x}_t}\big[\operatorname{Var}(\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \mathbf{x}_t)\big]$ değerini hesaplayabiliriz:

<!--en:9116056d-->
- **Toplam hedef varyansının yaklaşık %70'i tabandır:** Bağımsız düz doğru parçaları iki hilal ile $\mathcal{N}(\mathbf{0}, \mathbf{I})$ arasında yoğun biçimde kesiştiğinden, koordinat başına $2.00$ olan toplam hedef ikinci momentinin $C \approx 1.37$ kadarı indirgenemez kesişme uyuşmazlığıdır.

<!--en:c6f89555-->
::: {.slide title="Bağımsız Çiftler Üzerinde Doğrultulmuş Akış Eğitimi"}

<!--en:7767e746-->
[Kesişme Platosuna Ulaşma]{.kicker}

<!--en:e8475b34-->
$2{,}048$ bağımsız $(\mathbf{x}_0, \boldsymbol{\epsilon})$ çiftinden oluşan $10{,}000$ mini yığın boyunca Adam ve kosinüs öğrenme oranı sönümlemesiyle 2 gizli katmanlı bir `tanh` MLP (katman başına 256 birim) eğitimi:

<!--en:bb537e50-->
- **$1.4$ değerindeki bir kayıp neden iyi bir uyumdur:** CFM teoremi gereği $\mathcal{L}_{\text{CFM}}(\boldsymbol{\theta}) = \mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) + C$ eşitliği geçerlidir. Ağın $\approx 1.40$ düzeyindeki son kaybı $C \approx 1.37$ kitle tabanının yalnızca yüzde birkaçı üzerinde oturur; bu da koordinat başına $\mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) \approx 0.03$ demektir.

<!--en:12e273c9-->
::: {.slide title="İki Hilal Üzerinde Örnekleme Kalitesi ve Euler Adımları"}

<!--en:86481fc6-->
[Ayrıklaştırma Hatası ve Alan Hatası]{.kicker}

<!--en:69b78d3c-->
Eğitilmiş $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ hız alanını $K \in \{1, 2, 4, 8, 16, 32, 64\}$ Euler adımı boyunca $2{,}048$ gürültü noktası üzerinde $t = 1$ anından $t = 0$ anına geriye doğru entegre etme:

<!--en:8d70307b-->
- **1 adımda çökme ($K = 1$, $\mathcal{E}^2 \approx 0.7$):** $\mathbf{0}$ veri ortalamasına doğru kuramsal çökmeyi yansıtır.

<!--en:03452278-->
- **Eğrilik cezası ($K = 16\text{–}32$, $\mathcal{E}^2 \le 0.01$):** Bağımsız eşleştirmenin doğurduğu eğri yörüngeleri izlemek örnek başına 16–32 ağ değerlendirmesi gerektirir.

<!--en:eccfed89-->
::: {.slide title="İki Hilal Üzerinde 1, 2, 8 ve 32 Euler Adımını Görselleştirme"}

<!--en:f84d987b-->
[Çözücü Hatası ve Ağ Hatası]{.kicker}

<!--en:8bc0d1c0-->
Üretilen nokta bulutlarını adım sayıları boyunca çizmek, çözücünün ayrıklaştırma hatasını ağın yaklaşıklama hatasından ayırır:

<!--en:370ccd58-->
Adım sayısını $K = 1$ değerinden $K = 8$ değerine çıkarmak ortalama etrafındaki damlayı iki hilale açar ve $K = 32$ aralarına saçılmış noktaların çoğunu temizler (Euler kesme hatasını giderir). $K = 32$ düzeyinde kalan biraz daha kalın hilaller ve birkaç sapmış nokta ise daha fazla adımla kaybolmaz: bunlar $C$ tabanının üzerindeki $\approx 0.03$ fazladan regresyon kaybından kaynaklanır.

<!--en:bae04127-->
::: {.slide title="Reflow: Model Yeniden Eşleştirmesiyle Akışları Düzleştirme"}

<!--en:8bda1188-->
[Doğrultulmuş Akış Yeniden Eşleştirmesi]{.kicker}

<!--en:1788e907-->
**Reflow**, deterministik $(\mathbf{Z}_0, \mathbf{Z}_1)$ çiftlerini elde etmek için eğitilmiş ODE'yi $\mathbf{Z}_1 = \mathbf{X}_1 \sim p_1$ gürültüsünden $t = 0$ anına entegre eder ve bunların düz kirişleri üzerinde yeniden eğitim yapar:

<!--en:8763b38d-->
- **Marjinallerin korunması ve maliyet düşüşü:** Zaman üzerinden ve $\mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t]$ sonsalı üzerinden Jensen eşitsizliğini uygulamak daha düşük dışbükey taşıma maliyetini garanti eder ve doğru parçası kesişmelerini ortadan kaldırır ($C \to 0$).

<!--en:4e998bd2-->
::: {.slide title="Tek Bir Reflow Turu Kaybı 1.4 Değerinden 0.001 Altına Düşürür"}

<!--en:c2b6acda-->
[Doğru Parçası Kesişmelerini Giderme]{.kicker}

<!--en:2bd0eb15-->
İlk ağı $32$ Euler adımı boyunca entegre ederek $8{,}192$ bağlı $(\hat{\mathbf{x}}_0(\boldsymbol{\epsilon}), \boldsymbol{\epsilon})$ çifti üretme ve bire bir aynı mimariyi yeniden eşleştirilmiş bu uç noktalar üzerinde yeniden eğitme:

<!--en:2aa9d14e-->
- **Kesişme tabanı sıfırlanır:** Deterministik ODE akışının yörüngeleri asla kesişmediğinden, $\boldsymbol{\epsilon}$ ile $\hat{\mathbf{x}}_0(\boldsymbol{\epsilon})$ noktalarını birleştiren düz kirişler uzay-zamanda neredeyse hiç kesişmez ve eğitim kaybı tabanını $1.37$ seviyesinden $0.001$ altına çökertir.

<!--en:9ba6ce66-->
::: {.slide title="Tek Bir Reflow Turunun Ardından 1 Adım 32 Adımı Yakalar"}

<!--en:b060e29e-->
[İki Hilal Üzerinde Reflow Ölçümü]{.kicker}

<!--en:1e5e5c14-->
Orijinal ve Reflow uygulanmış ağları $K \in \{1, 2, 32\}$ Euler adımı ve çift yer değiştirme maliyetleri üzerinden karşılaştırma:

<!--en:1bb33926-->
- **Test zamanında 32 kat hızlanma:** Reflow uygulanmış ağın **tek bir Euler adımı**, orijinal modelin $32$ adımıyla aynı karesel enerji uzaklığına ($\le 0.002$, metriğin çözünürlüğü) ulaşırken ortalama karesel çift uzunluğu yaklaşık $13\times$ düşer ($\approx 4.0 \to \approx 0.3$; $4.00 - 2.75 = 1.25$ kuramsal sınırının çok altında).

<!--en:d7a8fb2c-->
::: {.slide title="Kiriş Sapmasıyla Yörünge Düzlüğünü Ölçme"}

<!--en:3db9fce9-->
[Geometrik Düzleşme]{.kicker}

<!--en:fb969edc-->
$32$ adımlı ODE yörüngeleri, $\mathbf{Z}_1$ gürültü başlangıcını üretilen $\mathbf{Z}_0$ veri uç noktasına bağlayan düz doğru parçasından (kirişten) ne kadar uzaklaşır?

<!--en:7afeeb92-->
- **Yaklaşık 50 kat daha düz yörüngeler:** Orijinal yörüngeler hilallere dönmeden önce $\mathbf{0}$ orijinine doğru içe bükülürken (ortalama kiriş sapması $0.25$), Reflow yörüngeleri neredeyse düz doğrular boyunca ilerler (ortalama kiriş sapması $\approx 0.005$).

<!--en:cd92c348-->
::: {.slide title="Optimal Taşıma, Wasserstein Uzaklığı ve Dönmeler"}

<!--en:a240bc11-->
[Statik ve Dinamik Kuplajlar]{.kicker}

<!--en:c50b132c-->
Bir $\pi \in \Pi(p_0, p_1)$ **kuplajı**, marjinalleri $p_0$ ve $p_1$ olan bir birleşik dağılımdır ve karesel **2-Wasserstein uzaklığı** tüm kuplajlar üzerindeki en küçük ortalama karesel yer değiştirmedir:

<!--en:af709b4f-->
- **1B monoton sıralama ve 2B çeyrek dönüşlü atlıkarınca:** 1B uzayda kesişmeyen sıra koruma özelliği optimallik için yeterlidir ($m=0, s=2$ için bağımsız çiftlerdeki $5$ değerine karşılık $W_2^2(\mathcal{N}(0, 1), \mathcal{N}(m, s^2)) = m^2 + (s - 1)^2 = 1$).

<!--en:88bed06c-->
- **$\mathbb{R}^d$ ($d \ge 2$) uzayında kesişmesizliğin tek başına yetmeme nedeni:** $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ noktasını kendi $90^\circ$ dönmüş hali olan $\mathbf{R}\mathbf{x}_0$ ile eşleştirmek, **asla kesişmeyen** ($C = 0$, bir Reflow sabit noktası) düz $((1-t)\mathbf{I} + t\mathbf{R})\mathbf{x}_0$ doğru parçaları üretir; buna karşın $W_2^2 = 0$ iken $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$ maliyet çıkarır. **Brenier teoremi** gereği optimal bir harita dışbükey bir fonksiyonun gradyanı $\nabla\psi$ olmalıdır, oysa $\mathbf{R} \ne \mathbf{R}^\top$ rotasyonele sahiptir.

<!--en:95acb3f1-->
::: {.slide title="Teorem: Dinamik Optimal Taşıma (Benamou-Brenier)"}

<!--en:1cd6fdda-->
[Kinetik Enerji Alt Sınırı]{.kicker}

<!--en:c914b350-->
Statik $W_2^2(p_0, p_1)$ Wasserstein uzaklığı, akış eşleştirmenin öğrendiği sürekli $\mathbf{u}_t(\mathbf{x})$ hız alanlarıyla nasıl ilişkilidir?

<!--en:d9071ba9-->
**Teorem (Benamou-Brenier, 2000):** $p_0$ dağılımından $p_1$ dağılımına $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$ süreklilik denklemini çözen tüm kabul edilebilir $(p_t, \mathbf{u}_t)$ çiftleri üzerinde en küçük **kinetik enerji**, $W_2^2(p_0, p_1)$ değerine eşittir:
$$W_2^2(p_0, p_1) = \min_{(p_t, \mathbf{u}_t)} \int_0^1 \int_{\mathbb{R}^d} \|\mathbf{u}_t(\mathbf{x})\|^2\,p_t(\mathbf{x})\,d\mathbf{x}\,dt$$
ve optimal $\pi^\star$ Brenier kuplajının her $(\mathbf{x}_0, \mathbf{x}_1)$ çiftini sabit süratle düz bir doğru boyunca taşıyarak elde edilir ($C = 0$, $1$ Euler adımında kesin).

<!--en:687e3afa-->
::: {.slide title="Eşit Bütçede Çözücü Mertebesi ve Zaman Izgarası Yerleşimi"}

<!--en:f1752f58-->
[PF-ODE Üzerinde Euler ve Heun]{.kicker}

<!--en:79c06b55-->
$10$ ila $80$ fonksiyon değerlendirmelik (NFE) sıkı bir bütçeyle eğri bir olasılık akışı ODE'sinden örnekleme yaparken 2. mertebe **Heun** ($2$ NFE/adım) her zaman 1. mertebe **Euler** ($1$ NFE/adım) yöntemini geride bırakır mı?

<!--en:14aecf94-->
- **Izgara duyarlılığı:** **Düzgün bir ızgarada** Euler, 10 ve 20 NFE'de Heun yöntemini geçer. $t = 0$ veri ucuna doğru sıklaştırılmış $t_k = (1 - k/K)^2$ **karesel ızgarasında** ise Heun her bütçede kazanır ve 10 NFE hatasını yaklaşık $0.034$ düzeyine indirir.

<!--en:773d83c4-->
::: {.slide title="Tekdüze Izgaralarda Euler'in Öne Geçme Nedeni: Hataların Birbirini Götürmesi" layout="tall-output"}

<!--en:d30a4c4f-->
[Adım Hatalarını Tanılama]{.kicker}

<!--en:e721b421-->
Uç nokta hatasını $t = 0$ anına taşınan işaretli $c_k$ adım katkılarına ayrıştırmak, ızgara yerleşiminin çözücü mertebesiyle nasıl etkileştiğini gösterir:

<!--en:550e3d76-->
- **Hareketin çoğu geç gerçekleşir:** Yollar toplam uzunluklarının $>90\%$ kadarını $t = 0.5$ altında kat eder; $t = 1$ yakınında dağılım neredeyse $\mathcal{N}(0, 1)$ olduğundan düzgün adımlar NFE bütçesinin yarısını $t = 0.5$ üzerinde yolculuğun $<10\%$ kadarına harcar.

<!--en:264a8207-->
- **Rastlantısal işaret sadeleşmesi:** Euler'in mutlak adım hataları $\sum_k |c_k|$ her iki ızgarada da Heun hatalarının yaklaşık $2\times$ katı veya daha fazlasıdır; buna karşın zıt işaretler düzgün ızgarada hataların $88\%$ kadarını götürür (kalan pay $0.12$). Adımları $t = 0$ yakınına sıklaştırmak Heun yönteminin $O(h^2)$ doğruluğunun baskın çıkmasını sağlar.

<!--en:774f5804-->
::: {.slide title="Kavram Kontrolü: Akış Eşleştirme, Reflow ve Taşıma"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:250ced7e-->
Koşullu akış eşleştirme, Reflow ve optimal taşıma anlayışınızı sınayın:

<!--en:20923ef6-->
1. **Bağımsız eşleştirme altında tek bir Euler adımı:** $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol{\epsilon}$ yolu boyunca $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ ile bağımsız olarak eşleştirilmiş $\boldsymbol{\mu} = (3, -1)$ ortalamalı $\mathbb{R}^d$ içindeki bir veri kümesi için, $\mathbf{u}_1(\mathbf{x})$ tam marjinal hızıyla $t = 1$ anından $t = 0$ anına tek bir Euler adımı her gürültü noktasını nereye gönderir?

<!--en:10a07107-->
2. **1B Reflow optimalliği:** 1B $p_0$ verisi ve $p_1$ Gauss gürültüsü üzerinde **tek** bir tam Reflow turu neden her zaman $C = 0$ kayıp tabanlı tam $W_2$-optimal taşıma kuplajına ulaşır?

<!--en:57f423aa-->
3. **Reflow'un 2B sabit noktaları:** $p_0 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ ile $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ arasında, taşıma maliyeti $W_2^2(p_0, p_1) = 0$ değerinden kesin olarak büyük olmasına rağmen düz doğru parçaları asla kesişmeyen ($C = 0$, dolayısıyla Reflow onu değiştirmez) bir 2B kuplaj örneği verin.

<!--en:fa6dac62-->
::: {.slide title="Kavram Kontrolü: Akış Eşleştirme, Reflow ve Taşıma (Devamı)"}

<!--en:26a317d8-2-->
[Kavram Kontrolü]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:0c1d6ab0-->
1. $t = 1$ anında $\mathbf{u}_1(\mathbf{x}) = \mathbb{E}[\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \boldsymbol{\epsilon} = \mathbf{x}] = \mathbf{x} - \mathbb{E}[\mathbf{x}_0] = \mathbf{x} - \boldsymbol{\mu}$ olur. Tek bir Euler adımı $\mathbf{x} - 1 \cdot \mathbf{u}_1(\mathbf{x}) = \boldsymbol{\mu} = (3, -1)$ her noktayı veri ortalamasının üzerine çökertir.

<!--en:daf4f6b1-->
2. 1B uzayda Lipschitz bir ODE'nin yörüngeleri kesişemez; dolayısıyla $\Phi_{1 \to 0}$ akış haritası kesin artandır (sıra koruyucu ve monoton). 1B uzayda tek monoton harita, dışbükey bir fonksiyonun gradyanı olan ve her dışbükey taşıma maliyetini ($W_2^2$) minimize eden kantil sıralama kuplajıdır.

<!--en:652cb388-->
3. $\mathbf{R} = \left(\begin{smallmatrix}0 & -1 \\ 1 & 0\end{smallmatrix}\right)$ ile $\mathbf{x}_1 = \mathbf{R}\mathbf{x}_0$ biçimindeki $90^\circ$ dönme eşleştirmesi: $(1-t)\mathbf{I} + t\mathbf{R}$ matrisi tüm $t \in [0, 1]$ için tersinirdir (özdeğerleri $(1-t) \pm \mathrm{i}t \ne 0$), bu yüzden doğru parçaları asla kesişmez ($C = 0$); buna karşın $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4 > W_2^2 = 0$ olur.

<!--en:12176db9-->
::: {.slide title="Özet: Akış Eşleştirme, Reflow ve Optimal Taşıma"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:f500b488-->
| Kavram / teorem | Matematiksel biçim | Üretici modelleme ve sistemlerdeki rolü |

<!--en:2afa6355-->
| **Marjinal hız** | $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}\big[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t = \mathbf{x}\big]$ | Örnek bazlı hızların sonsal ortalaması $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$ denklemini sağlar |

<!--en:8fcff639-->
| **CFM teoremi** | $\mathcal{L}_{\text{CFM}}(\boldsymbol{\theta}) = \mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) + C$ | $\mathbf{u}_{\boldsymbol{\theta}}$ ağını simülasyonsuz en küçük karelerle eğitir; $C$ tabanı yol kesişmelerini ölçer |

<!--en:dc2082bc-->
| **Skor-hız özdeşliği** | $\mathbf{u}_t(\mathbf{x}) = \frac{\dot{\alpha}_t}{\alpha_t}\mathbf{x} - (\sigma_t\dot{\sigma}_t - \sigma_t^2\frac{\dot{\alpha}_t}{\alpha_t})\nabla\log p_t$ | Herhangi bir difüzyon gürültü/skor tahmincisini yeniden eğitim olmadan akış hızına dönüştürür |

<!--en:249131f9-->
| **Doğrultulmuş akış ve Reflow** | $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol{\epsilon}$, $(\mathbf{Z}_0, \mathbf{Z}_1)$ yeniden eşleştirmesi | Kesişmeleri giderir ($C \to 0$), $\mathbb{E}\,c(\mathbf{Z}_1 - \mathbf{Z}_0)$ maliyetini düşürür, 1 adımlı Euler üretimini sağlar |

<!--en:75e8328f-->
| **Benamou-Brenier teoremi** | $W_2^2(p_0, p_1) = \min_{(p_t, \mathbf{u}_t)} \int_0^1 \mathbb{E}_{p_t}\|\mathbf{u}_t\|^2\,dt$ | En küçük kinetik enerji $W_2^2$ değerine eşittir ve sabit süratli düz Brenier haritalarıyla elde edilir |
