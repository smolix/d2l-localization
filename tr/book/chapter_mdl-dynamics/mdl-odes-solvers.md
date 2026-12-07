<!--en:ac979613-->
# Adi Diferansiyel Denklemler

<!--en:bd4e339e-->
Bölüm girişinde belirtildiği üzere bir gradyan adımı, bir artık blok ve bir difüzyon örnekleyicisinin tek bir adımı ortak bir yapı taşır: her biri, bir durumun ne kadar hızlı değiştiğini söyleyen bir ok boyunca yapılan kısa bir harekettir. Bir sonraki bölüm bu tür adımların ne kadar iyi olduğunu sorar. Bu bölüm ise onların *neyin* adımları olduğunu soruyor. Bir hava durumu haritasındaki rüzgâr gibi uzayın her noktasında bir hız tanımlandığını ve bu akışın içine bir balon bırakıldığını varsayalım. Balonun izleyeceği yol belirli midir? Aynı noktadan bırakılan iki balon yollarını ayırabilir mi? Balonun bir saat önce nerede olduğunu söyleyebilir miyiz? Ve sonunda nereye varır?

<!--en:0ee53314-->
Newton'un 1687 tarihli yasaları bu türden kurallardır: bir cismin gelecekte nerede olacağını değil durumunun anlık olarak nasıl değiştiğini söylerler. Böyle bir kuralın tam olarak tek bir çözüme sahip olması kendiliğinden garanti değildir. Bunu güvence altına alan ve 1890'larda Picard ile Lindelöf'ün kanıtladığı teorem, hızın bir noktadan diğerine aşırı ani değişmemesini şart koşar; birazdan zararsız görünen ama bu sınamadan geçemeyen bir kuralla karşılaşacağız.

<!--en:ae83bcd0-->
Modeller bu teoreme muhtaçtır. Hızı bir sinir ağı sağladığında ve modelin çıktısı hareketin girdiyi taşıdığı nokta olarak tanımlandığında, teklik özelliği çıktıyı girdinin iyi tanımlı bir fonksiyonu yapar; hareketi geriye doğru çalıştırmak ise üretici bir akışın ihtiyaç duyduğu biçimde bu fonksiyonun tersini alır. Doğrusal bir kural için bundan fazlasını yapıp çözümü açıkça yazabiliriz. Matrisinin özdeğerleri hareketin sönümlendiğini mi, büyüdüğünü mü yoksa döndüğünü mü söyler; bir durum uzayı modelinin (:numref:`sec_ssm`) belleği de bir eğitim çalıştırmasının yakınsaması da bu özdeğerlerden okunur.

<!--en:e1e96b0c-->
İşe elle çözülebilen iki hareketle başlayacak, teoremi kanıtlayacak ve ardından doğrusal denklemleri eksiksiz biçimde çözeceğiz. İlerideki her şey iki temel sonuca dayanır: yumuşak değişen bir hız kuralının her noktadan geçen tek bir yörüngesi vardır ve doğrusal bir kuralın hareketinin sönümlenip sönümlenmeyeceğine özdeğerlerinin gerçel kısımları karar verir. Sönümlenmeden önce geçici olarak büyüyen bir sistemi ve sarkacı ele alan son iki alt bölüm ilk okumada atlanabilir.

<!--en:599e8650-->
## Vektör Alanları ve Akışlar

<!--en:2f9a9cca-->
### Sönüm, Dönme ve Sarmal

<!--en:8b01ff8c-->
En basit hareket *sönümdür*. "Uzunlukla orantılı bir hızla sıfıra doğru ilerle" kuralı, noktanın zamana göre türevi gösterdiği $\dot x=-x$ denklemidir. $x(0)=x_0$ başlangıcından çözümü şöyledir:

<!--en:a9000deb-->
türev alındığında doğrudan görüldüğü üzere $\dot x=-e^{-t}x_0=-x$ sağlanır. Geçen her zaman birimi orijine olan uzaklığı $e^{-1}\approx0.37$ ile çarpar.

<!--en:667375d6-->
Sırada *dönme* vardır. Düzlemde hız, konumun dik açıyla döndürülmüş hali olsun:

<!--en:f7768700-->
yani $\dot x_1=-x_2$ ve $\dot x_2=x_1$. $\mathbf x^\top\mathbf K\mathbf x=-x_1x_2+x_2x_1=0$ olduğundan hız vektörü konum vektörüne diktir; dolayısıyla $\mathbf x$ uzunluğu hiçbir zaman değişmez:

<!--en:9ea145aa-->
Nokta bir çember üzerinde hareket eder ve $\|\mathbf K\mathbf x\|$ sürati $\|\mathbf x\|$ yarıçapına eşit olduğundan birim zamanda bir radyan döner: bir tam devir $2\pi$ sürer.

<!--en:966ce3da-->
Dönmeye sönümün yarısını eklemek bu bölümün ve izleyen iki bölümün süregelen örneği olarak hizmet edecek denklemi verir:

<!--en:2ec604b3-->
Dönme kısmı uzunluğu değiştirmez, sönüm kısmı ise küçültür: $\tfrac{d}{dt}\|\mathbf x\|^2=2\mathbf x^\top\mathbf A\mathbf x
=-\|\mathbf x\|^2$. Bu yine sönüm denklemidir ama bu kez uzunluğun karesi içindir; dolayısıyla $\|\mathbf x(t)\|^2=e^{-t}\|\mathbf x_0\|^2$ ve $\|\mathbf x(t)\|=e^{-t/2}\|\mathbf x_0\|$ bulunur. Bir nokta birim hızla dönerken $\tfrac12$ hızıyla boy kaybeder, yani sarmal çizerek orijine iner (:numref:`fig_mdl-dyn-ode-field`). $\mathbf A$ matrisinin özdeğerleri $-0.5\pm\mathrm i$ değerleridir. Gerçel kısımları olan $-\tfrac12$ sönümü, sanal kısımları olan $\pm1$ ise açısal hızı verir. Bu bir rastlantı değildir: :numref:`sec_mdl-linear-odes-stability`, bu türden her doğrusal denklemin her özdeğer için birer tane olmak üzere sönümlerin, büyümelerin ve dönmelerin bir toplamı olduğunu gösterir.

<!--en:f91522e7-->
![Bir hız alanı olarak ODE. Soluk ızgara okları, $\mathbf{A}=\left(\begin{smallmatrix}-0.5&-1\\1&-0.5\end{smallmatrix}\right)$ matrisli ve $-0.5\pm\mathrm{i}$ özdeğerli $\mathbf{f}(\mathbf{x})=\mathbf{A}\mathbf{x}$ alanını gösterir. İki renkli eğri birer yörüngedir: her biri her anda yerel oku izler ve alanın sıfırlandığı tek nokta (bir sabit nokta) olan orijine doğru sarmal çizerek iner.](../img/mdl-dyn-ode-field.svg)

<!--en:8473b749-->
### Başlangıç Değer Problemi

<!--en:d8a01198-->
Hareket kurallarının çoğu doğrusal değildir; bu yüzden hepsini kapsayan genel bir biçime ihtiyacımız vardır. Genel problem bir hız kuralı ile bir başlangıç noktası verir:

<!--en:2370ac69-->
Burada $\mathbf x(t)\in\mathbb R^d$ durumdur. $\mathbf f:\mathbb R^d\times\mathbb R\to\mathbb R^d$ fonksiyonu bir **vektör alanıdır**: her anda uzayın her noktasına bir ok iliştirir. **Yörünge** ise her andaki teğeti o anki konumunda bulunan oka eşit olan türevlenebilir bir yoldur.

<!--en:bc7cc0b4-->
$\mathbf x_0$ vektörü **başlangıç değeridir** ve :eqref:`eq_mdl-ode-ivp` sistemine **başlangıç değer problemi** denir. $\mathbf f$ alanı $t$ zamanına bağlı olmadığında sistem **otonomdur**: oklar sabit durur, yalnızca durum hareket eder. Sönüm, dönme ve sarmal sırasıyla $\mathbf f(\mathbf x)=-\mathbf x$, $\mathbf K\mathbf x$ ve $\mathbf A\mathbf x$ otonom alanlarıdır. Hava durumu haritası ise balon uçarken rüzgâr değiştiği için otonom değildir.

<!--en:b719a2ba-->
Her iki tarafın $0$ ile $t$ arasında integralini almak (:numref:`sec_mdl-integral_calculus`) eşdeğer **integral biçimini** verir:

<!--en:63fe6b33-->
Çözüm, başlangıç noktası artı biriken hızdır. Bilinmeyen yol her iki tarafta da yer aldığından bu henüz açık bir formül değil yine bir denklemdir; ancak aşağıdaki varlık ispatı doğrudan bu biçimle çalışır.

<!--en:35f1e2e1-->
### Varlık ve Teklik

<!--en:a76ea117-->
Bir başlangıç değer probleminin her zaman bir çözümü, üstelik yalnızca tek bir çözümü var mıdır? Her zaman değil. $x_0=0$ başlangıcından $\dot x=\sqrt{|x|}$ denklemini düşünün. Sabit $x\equiv0$ yolu bu denklemi çözer. Ama her $c\ge0$ bekleme süresi için şu fonksiyon da çözer:

<!--en:278b3773-->
çünkü $t>c$ için $\dot x_c=(t-c)/2=\sqrt{x_c}$ sağlanır. Hareketsiz duran bir parçacık istediği herhangi bir anda harekete geçebilir. Çözümler her ayrılış zamanı için bir tane olmak üzere eksenden yelpaze gibi açılır (:numref:`fig_mdl-dyn-uniqueness-fan` içindeki (a) paneli); bu görünüme *yelpaze* adını vereceğiz. Böyle bir alanla tanımlanan bir model girdisine tek bir çıktı atayamazdı. Sorunun kaynağı $\sqrt{|x|}$ fonksiyonunun $0$ noktasında sınırsız olan eğimidir: küçük bir $x$ yerdeğiştirmesi çok daha büyük bir $\sqrt{|x|}$ hızı üretir.

<!--en:f5768a72-->
![Aşağıdaki teoremin kapsamadığı iki alan. (a) $x(0) = 0$ noktasından geçen $\dot{x} = \sqrt{|x|}$ çözümleri: sabit $x \equiv 0$ çözümü ve her $c$ ayrılış zamanı için parabolik $x_c(t) = (t-c)^2/4$ çözümü. $\sqrt{|x|}$ eğimi orijinde sınırsız olduğundan orada hızın ne kadar çabuk değiştiğini hiçbir sabit sınırlayamaz (teoremin Lipschitz koşulu bozulur) ve çözüm tek değildir. (b) $x_0 = 2$, $1$ ve $1/2$ noktalarından (işaretli noktalar) başlayan $\dot x = x^2$ çözümleri. Burada alanın eğimi her noktanın yakınında sınırlıdır ama tüm $x$ değerleri için tek bir sabitle sınırlı değildir; her $x_0/(1 - x_0 t)$ çözümü yalnızca sonsuza ulaştığı $t = 1/x_0$ anına kadar (kesikli çizgiler) var olur.](../img/mdl-dyn-uniqueness-fan.svg)

<!--en:9d595415-->
İyi huylu bir alanda çözüm :eqref:`eq_mdl-ode-integral-form` integral biçimini yineleyerek kurulabilir: bir yol tahmin edin, alanın bu yol boyunca öngördüğü hızları okuyun, başlangıçtan itibaren bunları toplayarak yeni bir yol elde edin ve işlemi tekrarlayın. Buna **Picard yinelemesi** denir. $x_0=1$ başlangıçlı $\dot x=x$ için sabit $\varphi_0\equiv1$ yolundan başlayıp $\varphi_{k+1}(t)=1+\int_0^t\varphi_k(s)\,ds$ kuralını uygulayın:

<!--en:7e12dc24-->
Yinelemeler $e^t$ çözümüne yakınsar. Bu örnekte her yineleme $e^t$ serisine bir Taylor terimi ekler; başka alanlarda yinelemeler farklı görünür ama alan noktadan noktaya aşırı ani değişmediği sürece yine yakınsar. Aşağıdaki teorem "aşırı ani değişmeme" koşulunu matematiksel olarak kesinleştirir.

<!--en:cb1256c8-->
**Teorem (Picard-Lindelöf).** *$\mathbf{f}(\mathbf{x}, t)$ alanı $t$ değişkeninde sürekli ve $\mathbf{x}$ değişkeninde küresel Lipschitz olsun; yani öyle bir $L$ sabiti bulunsun ki*

<!--en:62a8e952-->
*koşulu sağlansın. Bu durumda :eqref:`eq_mdl-ode-ivp` başlangıç değer probleminin her $\mathbf{x}_0$ ve her $T>0$ için $[0, T]$ üzerinde tam olarak bir çözümü vardır* :cite:`Coddington.Levinson.1955`.

<!--en:46993648-->
Bir modelin bir vektör alanıyla tanımlanabilmesine olanak tanıyan teorem budur. $L$ sabiti okların noktadan noktaya ne kadar hızlı değişebileceğini sınırlar. Sönüm alanı için $L=1$, doğrusal bir $\mathbf A\mathbf x$ alanı içinse $L=\|\mathbf A\|$ olur; burada ve bölümün geri kalanında bir matrisin normu onun spektral normudur, yani matrisin bir vektörü esnetebileceği en büyük çarpandır (:numref:`subsec_mdl-normal-matrices`). Yelpaze örneği, $0$ yakınında böyle bir $L$ bulunmadığında neler olacağını gösterir. İspat, Picard yinelemelerinin yakınsadığını ve var olan tek çözüme yakınsadığını ortaya koyar.

<!--en:28dd6e72-->
**İspat.** $[0,\delta]$ üzerindeki sürekli bir $\boldsymbol\varphi$ yolu problemi ancak ve ancak şu **Picard operatörünün** bir sabit noktasıysa çözer:

<!--en:f0293896-->
Sözlü olarak ifade edersek $P$ tek bir Picard yinelemesi adımıdır: tahmin edilen bir yol boyunca hızları okur ve başlangıçtan itibaren bunları biriktirir. (Bir çözüm integral biçimini sağlar; tersine sürekli bir sabit nokta da analizin temel teoremi gereği türevlenebilirdir ve doğru türev ile doğru başlangıç değerine sahiptir.)

<!--en:4055bcbd-->
Rutin olmayan asıl adım Lipschitz sınırını integralin içinden geçirmektir. $[0,\delta]$ üzerindeki iki yol için uzaklığı $d(\boldsymbol\varphi,\boldsymbol\psi)=\max_{t\le\delta}\|\boldsymbol\varphi(t)-\boldsymbol\psi(t)\|$ olarak yazalım. Bu durumda $t\le\delta$ için,

<!--en:d089a3c2-->
$\delta=1/(2L)$ seçildiğinde $P$ operatörünün her uygulanışı iki aday yol arasındaki uzaklığı yarıya indirir.

<!--en:9df1fa46-->
Sabit $\boldsymbol\varphi_0\equiv\mathbf x_0$ yolundan başlayın ve $\boldsymbol\varphi_{k+1}=P\boldsymbol\varphi_k$ tanımlayın. Ardışık yinelemeler bu durumda birbirinden en fazla $2^{-k}d(\boldsymbol\varphi_1,\boldsymbol\varphi_0)$ kadar ayrılır ve bu farklar bir geometrik seri gibi toplanır. Dolayısıyla yinelemeler $d$ uzaklığında, yani $[0,\delta]$ üzerinde düzgün olarak bir $\boldsymbol\varphi$ yoluna yakınsar. Burada analizden tek bir olguyu hazır kabul ediyoruz: sürekli yolların düzgün limiti süreklidir. $d(P\boldsymbol\varphi_k,P\boldsymbol\varphi)\le\tfrac12d(\boldsymbol\varphi_k,\boldsymbol\varphi)\to0$ olduğundan $P\boldsymbol\varphi_k=\boldsymbol\varphi_{k+1}$ yolları $\boldsymbol\varphi$ yanında $P\boldsymbol\varphi$ yoluna da yakınsar. Böylece $\boldsymbol\varphi=P\boldsymbol\varphi$ bulunur: limit bir çözümdür. İki ayrı $\boldsymbol\varphi,\boldsymbol\psi$ çözümü $d(\boldsymbol\varphi,\boldsymbol\psi)=d(P\boldsymbol\varphi,P\boldsymbol\psi)\le\tfrac12d(\boldsymbol\varphi,\boldsymbol\psi)$ eşitsizliğini sağlayacağından birbiriyle çakışır.

<!--en:fc07dcde-->
Son olarak $t=\delta$ anında $\boldsymbol\varphi(\delta)$ değerinden yeniden başlayın. $L$ her yerde aynı olduğundan $1/(2L)$ adım uzunluğu çözümün nerede bulunduğuna bağlı değildir; dolayısıyla bu uzunlukta $\lceil 2LT\rceil$ parça her birinde tek bir çözümle tüm $[0,T]$ aralığını örter. $\blacksquare$

<!--en:75ec1886-->
Teorem hem bir Lipschitz sınırı ister hem de bu sınırın küresel olarak geçerli olmasını şart koşar; bu iki koşulun her biri farklı bir çöküş biçimini engeller. Yelpaze örneği Lipschitz sınırı olmadığında ne yaşandığını gösterdi. Küresel sınır olmadığında ise çözüm sonlu zamanda patlayabilir. $\dot x=x^2$ alanı düzgündür ve açıkça çözülebilir. $\tfrac{d}{dt}(-1/x)=\dot x/x^2=1$ olduğundan $-1/x$ büyüklüğü birim hızla artar: $-1/x(t)=t-1/x_0$ olur ve buradan

<!--en:d2b4e5c3-->
bulunur; bu çözüm pozitif bir $x_0>0$ başlangıcından sonlu $t=1/x_0$ anında sonsuza ulaşır (:numref:`fig_mdl-dyn-uniqueness-fan` içindeki (b) paneli). İspatın son adımı teoremin bunu neden kapsamadığını açıklar. $|x^2-y^2|=|x+y|\,|x-y|$ olduğundan $|x|\le\rho$ aralığında alan $L=2\rho$ sabitiyle Lipschitz özelliğindedir. Dolayısıyla $1/(2L)=1/(4\rho)$ yeniden başlatma uzunluğu çözüm büyüdükçe kısalır ve yeniden başlatmaların toplamı sonlu bir zamanda tıkanabilir. Yalnızca sınırlı kümeler üzerinde Lipschitz olan bir alan, çözümü yalnızca kısa bir süre için garanti eder.

<!--en:0c163fe6-->
### Akış Haritası

<!--en:7936817d-->
Üretici bir model başlangıç noktalarından oluşan koca bir bulutu aynı anda taşır; bu yüzden şimdi alanı sabitleyip başlangıç noktasını değiştirelim. Önce basit durumu, yani zamana göre değişmeyen bir alanı ele alalım; rüzgâr örneği alt bölümün sonunda geri dönecek. Otonom ve küresel Lipschitz bir alan için

<!--en:ab63f527-->
ifadesini $\mathbf x_0$ noktasından başlayan o tek yörüngenin $t$ anındaki durumu için yazalım. Bu $\Phi_t:\mathbb R^d\to\mathbb R^d$ **akış haritası**, tüm uzayı oklar boyunca $t$ süresi kadar ileri taşır.

<!--en:1d1c4ba7-->
Sönüm denklemi için akış haritası $\Phi_t(x)=e^{-t}x$ biçimindedir. Önce $s$, ardından $t$ kadar akmak $\Phi_t(\Phi_s(x))=e^{-t}e^{-s}x=e^{-(t+s)}x=\Phi_{t+s}(x)$ verir ve $\Phi_{-t}(x)=e^{t}x$ gönderimi $\Phi_t$ etkisini geri alır. Aynı yasa her otonom alan için geçerlidir:

<!--en:c7637be7-->
Bunun nedeni okların zamanla değişmemesidir: $\tau\mapsto\mathbf x(s+\tau)$ yolu $\Phi_s(\mathbf x_0)$ noktasından başlar ve aynı okları izler; dolayısıyla teklik özelliği gereği o noktadan çıkan yörüngedir. Sönüm örneği bu yasanın negatif zamanlar için de geçerli olduğunu düşündürür. Gerçekten de öyledir; çünkü bir alanı geriye doğru çalıştırmak ikinci bir alana uygulanan aynı teoremdir.

<!--en:f53277a2-->
**Sonuç (akış haritası bire bir örten bir dönüşümdür).** *$\mathbf f(\mathbf x)$ alanı otonom ve küresel Lipschitz olsun. Bu durumda $\Phi_t$ her $t\in\mathbb R$ için mevcuttur ve her $\Phi_t$, tersi $\Phi_{-t}$ olan $\mathbb R^d$ üzerinde bire bir örten bir dönüşümdür. Bunun yerine $\mathbf f(\mathbf x,t)$ zamana bağlıysa ve teoremin hipotezlerini sağlıyorsa her $T>0$ için $0$ anındaki durumu $T$ anındaki duruma taşıyan harita $\mathbb R^d$ üzerinde bire bir örten bir dönüşümdür.*

<!--en:e3cd9d92-->
**İspat.** $\mathbf g(\mathbf y)=-\mathbf f(\mathbf y)$ alanı aynı $L$ sabitiyle Lipschitz özelliğindedir. $\dot{\mathbf y}(s)=-\dot{\mathbf x}(-s)=-\mathbf f(\mathbf y(s))$ olduğundan bir $\mathbf x(t)$ yolu $[-T,0]$ üzerinde $\dot{\mathbf x}=\mathbf f$ denklemini ancak ve ancak $\mathbf y(s)=\mathbf x(-s)$ yolu $[0,T]$ üzerinde $\dot{\mathbf y}=\mathbf g$ denklemini çözüyorsa çözer. $\mathbf g$ alanına uygulanan teorem her başlangıç için zamanda geriye doğru tek bir çözüm verir; dolayısıyla $\Phi_t$ tüm gerçel $t$ değerleri için tanımlıdır. İspatı $s$ veya $t$ işaretini kullanmayan :eqref:`eq_mdl-ode-flow-group` bileşke yasası buradan $\Phi_{-t}\circ\Phi_t=\Phi_t\circ\Phi_{-t}=\Phi_0=\mathrm{id}$ sonucunu verir.

<!--en:94db6126-->
Zamanı tersine çevirmek okların hareketsiz durmasını şart koşmadı. Zamana bağlı bir alan için filmi $T$ anından geriye doğru oynatın: bir $\mathbf x(t)$ yolu $[0,T]$ üzerinde $\dot{\mathbf x}=\mathbf f(\mathbf x,t)$ denklemini ancak ve ancak $\mathbf g(\mathbf y,s)=-\mathbf f(\mathbf y,T-s)$ olmak üzere $\mathbf y(s)=\mathbf x(T-s)$ yolu $\dot{\mathbf y}=\mathbf g(\mathbf y,s)$ denklemini çözüyorsa çözer. Bu $\mathbf g$ alanı da zamanda süreklidir ve aynı $L$ sabitiyle Lipschitz özelliğindedir; dolayısıyla teorem gereği her $\mathbf z$ noktasından tam olarak tek bir ters çevrilmiş yol çıkar. İleriye doğru okunduğunda bu yol $T$ anında $\mathbf z$ noktasında sonlanan o tek yörüngedir: her bitiş durumu tam olarak tek bir başlangıçtan gelir. $\blacksquare$

<!--en:c26b9f7b-->
Zamanla değişen bir alan :eqref:`eq_mdl-ode-flow-group` yasasını yalnızca o tek parametreli yazılımında kaybeder. Öğleden itibaren esen bir saatlik rüzgâr ile gece yarısından itibaren esen bir saatlik rüzgâr farklı gönderimlerdir; yani gönderim süre kadar başlangıç anına da bağlıdır. $s$ anında $\mathbf x$ konumunda bulunan yörüngenin $t$ anındaki durumunu $\Phi_{s\to t}(\mathbf x)$ ile gösterelim. Az önceki aynı teklik argümanıyla $s$ anından $r$ anına ve $r$ anından $t$ anına gitmek doğrudan $s$ anından $t$ anına gitmektir:

<!--en:1e330f49-->
Bu üç zaman herhangi bir sırada gelebilir; dolayısıyla $\Phi_{t\to s}$ gönderimi $\Phi_{s\to t}$ gönderiminin tersini alır. Otonom bir alan için $\Phi_{s\to t}=\Phi_{t-s}$ olur ve :eqref:`eq_mdl-ode-two-time-flow` eski yasaya indirgenir. Zamana bağlı alanlarda da $\Phi_{0\to t}$ kısaltması olarak $\Phi_t$ sembolünü korumaya devam edeceğiz. İki zamanlı yasa salt bir formalite değildir: :numref:`sec_diffusion-few-step` içindeki az adımlı örnekleyiciler bir sinir ağını doğrudan $\Phi_{s\to t}$ gönderimini taklit edecek biçimde eğitir ve bir kısmı bu yasayı eğitim sinyali olarak kullanır, yani ağın iki kısa sıçrayışı tek uzun sıçrayışına eşit olmak zorundadır.

<!--en:d7a7c3a9-->
Bunun önemli bir sonucu, iki farklı yörüngenin hiçbir zaman aynı anda aynı noktada bulunamamasıdır: böyle bir karşılaşmadan geriye doğru gidildiğinde teorem yalnızca tek bir yola izin verir. Lipschitz bir rüzgâr alanı için bu sonuç girişteki ilk üç soruyu yanıtlar: Balonun yolu belirlidir, birlikte bırakılan iki balon birlikte kalır ve hava durumu haritasını geriye doğru oynatmak bir saat önce nerede olduklarını gösterir.

<!--en:bcd2fcda-->
Gürültüden veriye giden ve tersi hesaplanabilen tersinir bir harita tam olarak üretici bir akışın aradığı şeydir ve pek çok sinir ağının tanımladığı vektör alanı bu koşulu karşılar. Doğrusal dönüşümler ve Lipschitz aktivasyonlardan kurulan $\mathbf f(\mathbf x)=\mathbf W_2\tanh(\mathbf W_1\mathbf x+\mathbf b_1)+\mathbf b_2$ gibi bir alan küresel Lipschitz özelliğindedir ve $L$ sabiti en fazla ağırlık normları ile aktivasyon sabitlerinin çarpımı kadardır (burada $\|\mathbf W_2\|\,\|\mathbf W_1\|$). Dolayısıyla alanı zamana da bağlı olabilen :numref:`sec_mdl-neural-odes-cnf` içindeki model iyi kurulmuştur ve sonuç önermesi gereği girdiden çıktıya kurduğu harita bire bir örten bir dönüşümdür.

<!--en:446f45d2-->
## Doğrusal ODE'ler ve Kararlılık

<!--en:2595a71a-->
Girişin son sorusu olan hareketin nereye varacağı sorusu, bir denklem ailesi için eksiksiz yanıta sahiptir. Doğrusal alanlar kapalı biçimde çözülebilir ve diğer çoğu alanı da alanın sıfırlandığı bir noktanın yakınında betimler.

<!--en:7281cc67-->
### Matris Üsteli

<!--en:345cfc3f-->
$\dot x=ax$ skaler denklemi $x(t)=e^{at}x_0$ ile çözülür. Doğrusal bir sistem için,

<!--en:ae3221f4-->
üs kısmında bir matris bulunan aynı biçimi ararız. Herhangi bir $\mathbf C$ kare matrisi için **matris üstelini**, $e^z$ fonksiyonunu tanımlayan kuvvet serisiyle tanımlayın:

<!--en:1b352714-->
Bu seri her matris için yakınsar. Önce bir matrisle ardından bir diğeriyle esnetmek en fazla iki çarpanın çarpımı kadar esnetir, yani $\|\mathbf C\mathbf D\|\le\|\mathbf C\|\,\|\mathbf D\|$ olur; dolayısıyla $\|\mathbf C^k\| \le \|\mathbf C\|^k$ sağlanır ve seri terim terim yakınsak skaler $e^{\|\mathbf C\|}$ serisiyle üstten sınırlanır.

<!--en:43a6e932-->
**Önerme (matris üsteli doğrusal ODE'leri çözer).** *$\mathbf{x}(t) = e^{\mathbf At}\mathbf{x}_0$ ifadesi, $\dot{\mathbf{x}} = \mathbf A\mathbf{x}$, $\mathbf{x}(0) = \mathbf{x}_0$ başlangıç değer probleminin tek çözümüdür.*

<!--en:ee7a9e8c-->
**İspat.** $\mathbf C = \mathbf At$ seçerek :eqref:`eq_mdl-ode-matrix-exp-series` serisinin terim terim türevini alın (bu işlem geçerlidir: sınırlı herhangi bir $t$ aralığında türevi alınmış seri de aynı üstten sınırlamayla düzgün yakınsar):

<!--en:9e9b1908-->
Böylece $\mathbf{x}(t) = e^{\mathbf At}\mathbf{x}_0$ fonksiyonu ODE'yi sağlar ve $t = 0$ anında seri $\mathbf I$ birim matrisine çöktüğünden $\mathbf{x}(0) = \mathbf{x}_0$ koşulunu da karşılar. Teklik doğrudan Picard-Lindelöf teoreminden gelir: $\mathbf{x} \mapsto \mathbf A\mathbf{x}$ alanı $L = \|\mathbf A\|$ sabitiyle Lipschitz özelliğindedir. $\blacksquare$

<!--en:bc952285-->
Matris kuvvetlerinden oluşan sonsuz bir seri henüz bakınca davranışını okuyabildiğimiz bir formül değildir. Özdeğer ayrışımı onu $d$ adet skaler üstele dönüştürür. :numref:`sec_mdl-eigendecompositions` içinden hatırlayacağımız üzere $\mathbf A$ matrisinin $\mathbf A\mathbf v_j=\lambda_j\mathbf v_j$ sağlayan $d$ adet bağımsız $\mathbf v_j$ özvektörü varsa $\mathbf V=(\mathbf v_1,\ldots,\mathbf v_d)$ ve $\boldsymbol\Lambda=\mathrm{diag}(\lambda_1,\ldots,\lambda_d)$ tanımıyla $\mathbf A=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$ eşitliği yazılır.

<!--en:e4f797a5-->
Bu durumda komşu her $\mathbf V^{-1} \mathbf V$ çifti birbirini götürdüğü için kuvvetler sadeleşir, $(\mathbf At)^k = \mathbf V (\boldsymbol\Lambda t)^k \mathbf V^{-1}$ olur ve :eqref:`eq_mdl-ode-matrix-exp-series` serisini toplamak şu sonucu verir:

<!--en:77e474f4-->
Özdeğerler bölümü bu formülü alıntılamış ve türetimini buraya bırakmıştı. Formül sistemin bileşenlerine ayrıştığını söyler. Başlangıç durumunu öztabanda $\mathbf{x}_0 = \sum_j c_j \mathbf{v}_j$ olarak açarsak,

<!--en:bd858bd3-->
Her özdoğrultu boyunca sistem diğerlerinden bağımsız evrilen $\dot{x} = \lambda_j x$ skaler denklemidir. Her bir $c_je^{\lambda_jt}\mathbf v_j$ terimine sistemin bir **modu** denir.

<!--en:dbce9cfe-->
Sarmal için genel formülden daha iyisini yapabiliriz. Matrisi $\mathbf A=-\tfrac12\mathbf I+\mathbf K$ biçiminde bir toplamdır ve üsteli sayılardaki $e^{p+q}=e^pe^q$ kuralı gibi ikiye ayırmak isteriz. Matrislerde $e^{\mathbf P+\mathbf Q}=e^{\mathbf P}e^{\mathbf Q}$ kuralı $\mathbf P\mathbf Q=\mathbf Q\mathbf P$ sağlandığında geçerlidir; çünkü o zaman $(\mathbf P+\mathbf Q)^k$ kuvveti tıpkı sayılarda olduğu gibi binom teoremiyle açılır. Birim matris her matrisle değişmeli olduğundan $e^{\mathbf At}=e^{-t/2}e^{\mathbf Kt}$ olur. $\mathbf K^2=-\mathbf I$ nedeniyle $\mathbf K$ kuvvetleri $\mathbf I,\mathbf K,-\mathbf I,-\mathbf K$ döngüsünü izler ve $e^{\mathbf Kt}$ serisi $\cos t$ ile $\sin t$ serileri olan çift ve tek terimlere ayrılır:

<!--en:df743f23-->
Akış doğrudan vektör alanından bulduğumuz gibi $e^{-t/2}$ çarpanıyla küçülür ve $t$ radyan döner. $\mathbf x_0=(2,0)$ başlangıcından $t=2$ anındaki durum $2e^{-1}=0.736$ uzunluğundaki $e^{-1}(2\cos2,\,2\sin2)=(-0.306,\,0.669)$ vektörüdür. Bu $\mathbf A$ matrisi için özvektörler ve $-0.5\pm\mathrm i$ özdeğerleri karmaşıktır ama $\mathbf Ve^{\boldsymbol\Lambda t}\mathbf V^{-1}$ çarpımı gerçeldir.

<!--en:bea92a39-->
Küçük bir uyarı: iki matris değişmeli olmadığında bu ayırma kuralı bozulur. Kareleri sıfır olan $\mathbf P=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$ ve $\mathbf Q=\mathbf P^\top$ matrisleri için $e^{\mathbf P}e^{\mathbf Q}=(\mathbf I+\mathbf P)(\mathbf I+\mathbf Q)
=\left(\begin{smallmatrix}2&1\\1&1\end{smallmatrix}\right)$ çıkarken $e^{\mathbf P+\mathbf Q}$ matrisinin her iki köşegen elemanında $\cosh1\approx1.54$ yer alır.

<!--en:0efa22f7-->
$e^{\mathbf At}$ matrisine giden, ne seriye ne de özvektörlere ihtiyaç duyan üçüncü bir yol daha vardır: $n\to\infty$ iken $(\mathbf I+t\mathbf A/n)^n$ bileşik faiz limiti. Her çarpan durumu kısa $t/n$ süresi boyunca alan yönünde ilerletir. Peki bu limit ne kadar hızlı yakınsar? Öztabanda çarpım $\mathbf V\,\mathrm{diag}\bigl((1+\lambda_jt/n)^n\bigr)\mathbf V^{-1}$ biçiminde olduğundan tek bir özdeğere bakmak yeterlidir. $\log(1+z)=z-z^2/2+\cdots$ olduğundan,

<!--en:cfd8262b-->
böylece her $(1+\lambda_jt/n)^n$ terimi $e^{\lambda_jt}$ değerine yakınsar ve onu kendi büyüklüğünün $|\lambda_jt|^2/(2n)$ kesri kadar ıskalar. $t=2$ anındaki sarmalda bu kesir her iki özdeğer için de $2.5/n$ değeridir ve $|e^{\lambda t}|=e^{-1}$ yaklaşık $0.9/n$ büyüklüğünde bir hata öngörür. Kod hücresi $e^{\mathbf At}$ matrisini özdeğer ayrışımından hesaplar ve üç farklı $n$ değerinde bileşik çarpımla karşılaştırır.

<!--en:8fe34dd5-->
$(-0.3062,\,0.6690)$ durumu ve $0.735759$ uzunluğu elle hesaplanan değerlerle örtüşür. Bileşik çarpım öngörülen hızda yakınsar, daha hızlı değil: hatasının en büyük elemanı $n$ ile çarpıldığında $n=2^{10}$ değerinden $n=2^{24}$ değerine kadar $0.90$ düzeyinde sabit kalır. Bu, faiz oranı matris olan bir bileşik faizdir: üsteli çok güzel tanımlar ama çok kötü hesaplar. Yaklaşık on yedi milyon bileşik dönemden sonra bile hata hâlâ $5\times10^{-8}$ düzeyindedir.

<!--en:306500e0-->
### Özdeğerlerden Kararlılık

<!--en:0aca417e-->
Ayrıştırılmış biçim doğrusal bir sistemin yatışıp yatışmadığını tek bakışta söyler. Her özdeğeri $\lambda_j = a_j + \mathrm i\, b_j$ olarak yazalım. $e^{\mathrm i b_jt}=\cos b_jt+\mathrm i\sin b_jt$ modülü bir olan bir sayı olduğundan ilgili modun büyüklüğü $|e^{\lambda_j t}| = e^{a_j t}$ olur. Gerçel kısım büyümeyi ya da sönümü, sanal kısım ise dönmeyi belirler. Köşegenleştirilebilir bir $\mathbf A$ matrisi için bu gözlem aşağıdaki sınıflandırmayı verir.

<!--en:d3a7b15d-->
* Tüm $j$ için $\operatorname{Re}\lambda_j < 0$ ise her mod sönümlenir ve her başlangıç noktasından $\mathbf{x}(t) \to \mathbf{0}$ olur: orijin **asimptotik kararlıdır**. Sönüm hızı olan $-\max_j \operatorname{Re}\lambda_j$ değerini en yavaş mod belirler.

<!--en:99178dfa-->
* Bazı $j$ değerleri için $\operatorname{Re}\lambda_j > 0$ ise o mod üstel olarak büyür ve $\mathbf v_j$ doğrultusunda bileşeni olan her başlangıç noktası uzaklaşıp kaçar: orijin **kararsızdır**.

<!--en:97cb202f-->
* İkisinin arasında, $\operatorname{Re}\lambda_j=0$ olan bir mod ne büyür ne de sönümlenir; tıpkı saf dönme örneğinde olduğu gibi yerinde durur ya da sonsuza dek çember çizer.

<!--en:a85812f1-->
Karmaşık bir $a\pm\mathrm ib$ özdeğer çifti genel oranlara sahip sarmaldır: $b$ açısal hızında dönen ve $a$ sayısının işaretine göre sönümlenen ya da büyüyen bir hareket. Bunu görmek için $\lambda=a+\mathrm ib$ özdeğerinin özvektörünü gerçel $\mathbf p,\mathbf q$ vektörleriyle ($b\ne0$ olduğundan doğrusal bağımsızdırlar) $\mathbf v=\mathbf p+\mathrm i\mathbf q$ biçiminde yazalım. $\mathbf A\mathbf v=(a+\mathrm ib)\mathbf v$ eşitliğinin gerçel ve sanal kısımları şöyledir:

<!--en:577c02aa-->
Dolayısıyla $\mathbf A$ matrisi $\mathbf p$ ve $\mathbf q$ vektörlerinin gerdiği düzlemi yine kendisine gönderir ve $(\mathbf q,\mathbf p)$ tabanında $a\mathbf I+b\mathbf K$ matrisine eşittir. Sarmal için yaptığımız hesap buradan doğrudan şu sonucu verir:

<!--en:bf71c9cc-->
yani $bt$ açılı dönme ile $e^{at}$ ölçeklemesinin bileşkesi. Sürekli akış yerine ayrık zamanda yinelenen aynı blok :numref:`subsec_mdl-complex-rotation` içinde karşımıza çıkar.

<!--en:89cabb74-->
İki boyutta bu sınıflandırma altı farklı görünüm bırakır ve :numref:`fig_mdl-dyn-phase-portraits` her türden birer alanı çizer. Gerçel özdeğerlerde orijin bir **kararlı düğüm** (her iki özdeğer negatif), bir **kararsız düğüm** (her iki özdeğer pozitif) ya da bir **eyer** (zıt işaretli) noktasıdır. Karmaşık eşlenik çiftte ise bir **kararlı sarmal**, bir **kararsız sarmal** ya da gerçel kısım sıfır olduğunda bir **merkez** olur. (Sıfır özdeğer dışarıda bırakılmıştır; hareketsiz noktalardan oluşan tam bir doğru üretir.) Kararlı sarmal bizim süregelen örneğimizdir.

<!--en:e6d676d3-->
![Altı düzlemsel doğrusal sistem. Üst satır, gerçel özdeğerler: kesikli çizgilerle gösterilen özdoğrultular boyunca yörüngelerin girdiği ya da çıktığı kararlı düğüm (her iki özdeğer negatif), kararsız düğüm (her iki özdeğer pozitif) ve eyer (zıt işaretler). Alt satır, karmaşık $a\pm\mathrm{i}b$ çifti: kararlı sarmal ($a<0$), kararsız sarmal ($a>0$) ve merkez ($a=0$, kapalı yörüngeler).](../img/mdl-dyn-phase-portraits.svg)

<!--en:7f1b4832-->
Model eğitiminde en sık üst satırla karşılaşırız. Karesel bir $\tfrac12\mathbf x^\top\mathbf H\mathbf x$ kaybı üzerinde sürekli zamanlı gradyan inişi $\dot{\mathbf x}=-\mathbf H\mathbf x$ doğrusal alanıdır ve simetrik bir $\mathbf H$ matrisinin özdeğerleri gerçel olduğundan böyle bir kayıp yalnızca düğümler ve eyerler üretir. Dönme hareketi için gradyan olmayan bir alan gerekir; tıpkı en küçük GAN oyunundaki iki oyuncunun denge noktalarının çevresinde bir merkez çizerek dönmesi gibi (:numref:`sec_gan_convergence`).

<!--en:cf9a38ab-->
$\mathbf A$ matrisi köşegenleştirilemeyecek kadar az sayıda özvektöre sahip olduğunda modlar $t^ke^{\lambda t}$ biçiminde polinom çarpanlar kazanır. Bu çarpanlar kararlılık hükmünü yalnızca sanal eksen üzerindeki özdeğerlerde değiştirir; Alıştırma :exref:`ex_mdl-odes-solvers-repeated-eigenvalue` bunun en küçük örneğini çözer.

<!--en:abbd8d90-->
### Girdili Doğrusal Sistemler

<!--en:5d616bcb-->
Şimdiye dek sistemi dışarıdan iten hiçbir etki yoktu. Bir diziyi okuyan durum uzayı modelinin (:numref:`sec_ssm`) durumu ise bir $\mathbf B$ matrisi üzerinden duruma giren $\mathbf u(t)$ girdili doğrusal bir denkleme uyar:

<!--en:f5cf7235-->
Matris üsteli bu denklemi de çözer ve tek bir gözlem çözümü hemen buldurur. Girdi olmadığında $e^{-\mathbf At}\mathbf x(t)$ büyüklüğü $\mathbf x_0$ noktasında hareketsiz durur: serbest hareket boyunca $0$ anına geri taşınmış durumdur. Girdi varken yalnızca girdinin ittiği hızla hareket edebilir. Gerçekten de $\tfrac{d}{dt}e^{-\mathbf At}=-e^{-\mathbf At}\mathbf A$ olduğundan çarpım kuralı $\tfrac{d}{dt}\bigl(e^{-\mathbf At}\mathbf x\bigr)
=e^{-\mathbf At}(\dot{\mathbf x}-\mathbf A\mathbf x)
=e^{-\mathbf At}\mathbf B\mathbf u$ verir ve sağ taraf artık $\mathbf x$ içermez. $0$ ile $t$ arasında integral alıp $e^{\mathbf At}$ ile çarpmak şu ifadeyi üretir:

<!--en:31f4da8a-->
Bu bağıntıya, $e^{\mathbf At}\mathbf x_0$ serbest çözümündeki $\mathbf x_0$ sabitinin zamanla değişmesine izin verildiği için **sabitlerin değişimi** formülü denir. Mevcut durum, sönümlenmiş başlangıç durumu ile her biri ulaştığı andan beri geçen süre boyunca sönümlenmiş tüm geçmiş girdilerin toplamıdır.

<!--en:cfb77810-->
Bir dizi modeli girdisini her an sürekli olarak değil adım başına bir örnek olarak alır. Bu yüzden zamanı $t_n=nh$ ızgara anları ve $\mathbf x_n=\mathbf x(t_n)$ ızgara durumlarıyla $h$ uzunluğunda adımlara bölün ve her adım boyunca girdinin sabit kaldığını, yani $s\in[t_n,t_n+h)$ için $\mathbf u(s)=\mathbf u_n$ olduğunu varsayın. Buna *sıfırıncı mertebeden tutucu* (zero-order hold) denir. $t_n$ anında $\mathbf x_n$ durumundan başlayan tek bir adıma :eqref:`eq_mdl-ode-variation-of-constants` formülünü uygulayın. Sabit $\mathbf u_n$ integralin dışına çıkar ve $\tau=t_{n+1}-s$ dönüşümüyle geriye her adım için aynı matris olan $\int_0^he^{\mathbf A\tau}d\tau$ kalır. Böylece ızgara durumları hiçbir yaklaşıklık içermeyen tam bir doğrusal yinelemeye uyar:

<!--en:c336ec23-->
burada son yazılım $\mathbf A$ matrisinin tersinir olmasını gerektirir. Tek boyutta bu katsayılar $\bar a=e^{h\lambda}$ ve $\bar b=(e^{h\lambda}-1)\,b/\lambda$ biçimini alır ki :numref:`subsec_zoh` içindeki durum uzayı modelleri tam olarak bunların üzerine kuruludur (orada adım $\Delta$, durum ise $h$ ile gösterilir).

<!--en:52c33c5b-->
Unutulmaması gereken nokta, $\operatorname{Re}\lambda<0$ olduğu sürece her $h>0$ adımı için $|e^{h\lambda}|=e^{h\operatorname{Re}\lambda}<1$ sağlanmasıdır: sürekli denklem kararlı olduğunda bu tam yineleme de kararlıdır. Bunu bir kez bile yeniden bakmadan alanı $h$ süresi boyunca izleyen tek bir bileşik dönemin $1+h\lambda$ çarpanıyla karşılaştırın. $h=0.05$ ile $\dot x=-50x$ üzerinde tam çarpan $e^{-2.5}=0.08$ iken $1+h\lambda=-1.5$ durumun işaretini ters çevirir ve genliğini büyütür. Alan boyunca bu şekilde adım atmak Euler yöntemidir ve :numref:`sec_mdl-euler-runge-kutta` bu $-1.5$ çarpanının bir eğitim çalıştırmasına ne yaptığını gösterir.

<!--en:099e5971-->
Yineleme yalnızca girdi her adım boyunca sabit kaldığı sürece tamdır; oysa bir dizi modeli örnekler arasında değişmeyi sürdüren bir sinyalin örneklerini okur. Peki o zaman sabit tutma varsayımının bedeli nedir? Kod hücresi, girdiyi her adımın başındaki değerinde sabit tutarak $x(0)=1$ başlangıcından $T=2$ anına kadar $\dot x=\lambda x+\sin t$ üzerinde skaler yinelemeyi çalıştırır ve sonucu kapalı biçimli tam çözümle karşılaştırır. Bunu yavaş bir $\lambda=-1$ oranı ile hızlı bir $\lambda=-50$ oranı için yapar ve tam $e^{h\lambda}$ çarpanının yanına $1+h\lambda$ değerini yazdırır.

<!--en:7c3dea74-->
Yinelemenin kendisi hiçbir yaklaşıklık yapmadığından tek hata, sinüs dalgasının her adım boyunca hareketsiz durduğunu varsayan tutucu hatasıdır. Bu hata yaklaşık olarak adım büyüklüğüyle orantılı küçülür: $\lambda=-1$ için $h=0.5$, $0.1$ ve $0.02$ adımlarında sırasıyla $0.068$, $0.0097$ ve $0.0018$ değerlerini alır. Asıl incelenmesi gereken satır, durumun geçmişi unuttuğu $1/|\lambda|$ süresinden yirmi beş kat uzun bir adım olan $h=0.5$ ile $\lambda=-50$ satırıdır. Orada $1+h\lambda=-24$ çarpanının durumu patlatacağı yerde tam çarpan $1.4\times10^{-11}$ ve hata yalnızca $0.0016$ çıkar. :numref:`subsec_zoh` içindeki modeller bu gerçeğe dayanır: oranlar negatif kaldığı sürece eğitimin seçebileceği hiçbir adım büyüklüğü yinelemeyi patlatamaz.

<!--en:dd19c715-->
### Geçici Büyüme

<!--en:30c707b9-->
Özdeğerlere dayalı kararlılık hükmüne düşülmesi gereken bir şerh daha vardır. Her mod sönümlendiğinde durum sonunda sıfıra gider ama $\|\mathbf x(t)\|$ uzunluğunun yol boyunca monoton olarak azalması şart değildir. Üçgensel bir matris bunu hemen gösterir:

<!--en:9bc15eb9-->
özdeğerleri $-1$ ve $-2$ olup ikisi de negatiftir. İkinci satır yalnızca $x_2$ değişkenini içerdiğinden $x_2(t)=e^{-2t}$ olur. İlk satır bunun üzerine girdili bir sönüm denklemi olan $\dot x_1=-x_1+10e^{-2t}$ biçimini alır ve :eqref:`eq_mdl-ode-variation-of-constants` şu çözümü verir:

<!--en:e086a4b3-->
İlk koordinat $0$ değerinden başlar ve $10(2e^{-2t}-e^{-t})$ türevi $e^{-t}=\tfrac12$ noktasında sıfırlanana dek yükselir. Orada, yani $t=\log2\approx0.69$ anında $10(\tfrac12-\tfrac14)=2.5$ değerine ulaşır ve $x_2=\tfrac14$ olduğundan başlangıçta uzunluğu $1$ olan durumun uzunluğu $\sqrt{2.5^2+0.25^2}\approx2.51$ değerine çıkar. O andan sonra $x_1$ sönümlenir ve uzun vadede daha yavaş modun hızı olan $10e^{-t}$ gibi azalır (:numref:`fig_mdl-dyn-nonnormal-transient`).

<!--en:d21267ac-->
![$\mathbf x_0=(0,1)$ noktasından başlayan üçgensel sistem durumunun logaritmik eksende $\|\mathbf x(t)\|$ uzunluğu. $10e^{-t}$ gibi sönümlenmeden önce $t=\log 2$ anında $2.51$ değerine yükselir. Kesikli çizgi: aynı özdeğerlere sahip $\boldsymbol\Lambda=\mathrm{diag}(-1,-2)$ köşegen matrisi altında birim uzunluklu bir başlangıcın $t$ anında alabileceği en büyük uzunluk olan $\|e^{\boldsymbol\Lambda t}\|_2=e^{-t}$. İki eğri aynı eğimle sonlanır; özdeğerlerin tek başına belirlediği şey yalnızca bu son eğimdir.](../img/mdl-dyn-nonnormal-transient.svg)

<!--en:c485631a-->
Bunun nedeni ayrık zamanlı durumu bütün ayrıntılarıyla ele alan :numref:`subsec_mdl-transient-growth` içindekiyle aynıdır: $\mathbf v_1=(1,0)$ ve $\mathbf v_2=(0.995,\,-0.0995)$ özvektörleri aralarında yalnızca $5.7^\circ$ açı bulunan doğruları gerer; dolayısıyla kısa $\mathbf x_0=10.0\,\mathbf v_1-10.05\,\mathbf v_2$ vektörü iki uzun vektörün farkıdır. Bu iki bileşen farklı hızlarda sönümlendiği için birbirini götürme etkisi ikisi de yok olmadan önce bozulur. Özdeğerler geçici rejimin büyüklüğünü değil yalnızca asimptotik sönüm hızını verir. Bir eğitim eğrisine bakarken bunu hatırlamakta yarar vardır: yakınsayan bir momentum çalıştırması ilk birkaç adımında büyüyebilir (Alıştırma :exref:`ex_mdl-odes-solvers-transient-growth`).

<!--en:ae06ad0c-->
### Sabit Noktalarda Doğrusallaştırma

<!--en:4fd8dcc1-->
Çok az sayıda doğrusal olmayan alanın kapalı biçimli çözümü vardır ama alanın sıfırlandığı bir noktanın yakınında çoğu doğrusal bir alan gibi davranır. Otonom bir alanın **sabit noktası**, $\mathbf f(\mathbf x^\star)=\mathbf 0$ koşulunu sağlayan bir $\mathbf x^\star$ durumudur: oraya bırakılan bir parçacık hiç kıpırdamaz. Sürekli türevlenebilir bir $\mathbf f$ ve küçük bir $\boldsymbol\delta(t)=\mathbf x(t)-\mathbf x^\star$ yerdeğiştirmesi için Taylor teoremi (:numref:`sec_mdl-multivariable_calculus`) şu açılımı verir:

<!--en:a98974d9-->
Sabit noktanın yakınında alan, yerdeğiştirmeden daha hızlı sıfıra giden bir kalan terim farkıyla $\mathbf J$ Jacobi matrisinin doğrusal alanıdır. Bu kalan terimi göz ardı edebilir miyiz? Çoğu durumda evet. $\mathbf J$ matrisinin hiçbir özdeğerinin gerçel kısmı sıfır değilse sabit noktaya **hiperbolik** denir. Hiperbolik bir sabit nokta için burada ispatsız alıntıladığımız Hartman-Grobman teoremi :cite:`Hartman.1960,Grobman.1959`, $\mathbf x^\star$ yakınında doğrusal olmayan alanın yörüngelerinin sürekli bir koordinat dönüşümü farkıyla $\dot{\boldsymbol\delta}=\mathbf J\boldsymbol\delta$ yörüngeleriyle aynı olduğunu söyler. Böylece Jacobi matrisinin özdeğerleri yukarıdaki sınıflandırmayla yerel kararlılığı belirler.

<!--en:0dff507b-->
Sürekli zamanlı gradyan inişi $\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$ için bu sonuç tanıdık bir gerçeğin yeni sözcüklerle ifadesidir. Sabit noktalar kaybın kritik noktalarıdır ve Jacobi matrisi eksi Hesse matrisi olan $-\mathbf H$ matrisidir. Her doğrultuda pozitif eğriliğe sahip bir minimum bu nedenle bir kararlı düğüm, kaybın bir eyer noktası ise akışın bir eyer noktasıdır.

<!--en:e3d2063f-->
Sönümlü sarkaç açıkça çözeceğimiz tek doğrusal olmayan alandır. Yerçekiminin uzunluğa oranı olan $g/\ell$ değerini bire eşitleyen zaman birimlerinde alt noktadan ölçülen $\phi$ açısı, $c\ge0$ sönüm katsayısıyla $\ddot\phi=-\sin\phi-c\dot\phi$ denklemine uyar. $\omega=\dot\phi$ açısal hızıyla bu denklem burada Jacobi matrisiyle birlikte yazılan birinci mertebeden bir sisteme dönüşür:

<!--en:24a31142-->
Sabit noktalar $\omega=0$ ve $\sin\phi=0$ koşulunu sağlar: $\phi=0$ açısında aşağı sarkan sarkaç ve $\phi=\pi$ açısında dik dengede duran sarkaç.

<!--en:60785559-->
* Alt noktada $\mathbf J$ matrisi $\lambda^2+c\lambda+1$ karakteristik polinomuna ve $c<2$ için $\lambda=-c/2\pm\mathrm i\sqrt{1-c^2/4}$ köklerine sahiptir. $c=0.5$ değerinde kökler $-0.25\pm0.97\,\mathrm i$ olur, yani kararlı bir sarmaldır. Bu, serbest bırakılan sarkacın sönümlü salınımıdır: genliği $e^{-t/4}$ gibi küçülürken yaklaşık $2\pi/0.97$ periyoduyla salınır.

<!--en:cc525fe9-->
* Tepe noktasında polinom $\lambda^2+c\lambda-1$ olur ve $(-c\pm\sqrt{c^2+4})/2$ köklerinin çarpımı $-1$ olduğundan her $c$ için biri pozitif biri negatiftir. $c=0.5$ değerinde kökler $0.78$ ve $-1.28$ çıkar: bu bir eyer noktasıdır. Yalnızca tek bir özel eğri üzerindeki başlangıç durumları tepeye yaklaşır; bunlar tam kararında bir hızla yukarı savrulup tıpkı ucu üzerinde dengede duran bir kurşun kalem gibi tepede duraklayan sarkaç hareketleridir.

<!--en:366728f2-->
Bir Jacobi matrisi ve onun özdeğerlerinden oluşan aynı hesap tek bir istisna dışında düzgün her alanın sabit noktalarını sınıflandırır. Pozitif gerçel kısımlı hiçbir özdeğer yokken özdeğerlerden biri sanal eksen üzerinde yer aldığında doğrusallaştırma kararlılığı tek başına belirleyemez. $\dot x=-x^3$ ve $\dot x=x^3$ alanlarının ikisinin de orijindeki Jacobi değeri $0$ çıkar. Oysa ilki $x(t)=x_0/\sqrt{1+2x_0^2t}\to0$ çözümüyle kararlıdır; ikincisi ise $t=1/(2x_0^2)$ anında sonsuza kaçar.

<!--en:c4e36fcf-->
Bu iki alanı birbirinden ancak açıkça çözebildiğimiz için ayırt edebildik. Lyapunov'un 1892 tarihli fikri bu tür durumları denklemi hiç çözmeden karara bağlar: hareketin yalnızca azaltabildiği bir büyüklük bulun. Bir $\mathbf x^\star$ sabit noktası için **Lyapunov fonksiyonu**, $V(\mathbf x^\star)=0$ olan, yakın çevredeki diğer her noktada $V(\mathbf x)>0$ sağlayan ve hiçbir yörünge boyunca değeri yükselmeyen sürekli türevlenebilir bir $V$ durum fonksiyonudur:

<!--en:876dacfc-->
Ortadaki ifade zincir kuralıdır ve yörüngeye değil yalnızca vektör alanına ihtiyaç duyar. $V$ değerinin küçük olduğu yerden başlayan bir durum $V$ değerinin daha büyük olduğu bir yere asla ulaşamaz ve bu yüzden $\mathbf x^\star$ yakınında kalır: sabit nokta kararlıdır. Eşitsizlik $\mathbf x^\star$ dışında kesin ise yakındaki durumlar sabit noktaya yakınsar. İki kübik alan için türevi $2x\dot x$ olan $V(x)=x^2$ fonksiyonunu seçin. $\dot x=-x^3$ altında türev $-2x^4$ olur ve orijin kararlıdır. $\dot x=x^3$ altında ise $+2x^4$ olur: artık $x^2$ her yörünge boyunca büyür ve orijin kararsızdır.

<!--en:6b03b1f3-->
Aslına bakılırsa bu fikri daha önce kullandık. Sarmalda uzunluğun karesi olan $V=\|\mathbf x\|^2$ büyüklüğü $\dot V=-V$ denklemine uymuştu. Sürekli zamanlı gradyan inişinde yalıtılmış bir minimumdaki değerinden ölçülen kayıp fonksiyonu, $\tfrac{d}{dt}\mathcal L=\nabla\mathcal L^\top\dot{\mathbf x}=-\|\nabla\mathcal L\|^2$ olduğundan o minimum yakınında bir Lyapunov fonksiyonudur (Alıştırma :exref:`ex_mdl-odes-solvers-gradient-flow-orbits`). Sarkacın ise alt noktada sıfır olan ve kinetik artı potansiyel enerjiden oluşan $E=\tfrac12\omega^2+1-\cos\phi$ enerjisi vardır; bu enerji şu hızla değişir:

<!--en:7ad57f3f-->
Sönüm sistemden yalnızca enerji çekebilir. Üstelik bu özellik Jacobi matrisinin söyleyecek sözü olmadığı alt noktadan çok uzaktaki her boyutta salınım için geçerlidir. Enerji $\omega=0$ olan her dönüş noktasında bir anlığına sabit kaldığından eşitsizlik kesin değildir; sönümlü sarkacın buna rağmen durgunluğa vardığını göstermek burada atladığımız bir ek argüman ister. Jacobi matrisi hazır bir tarifle gelir, Lyapunov fonksiyonu ise gelmez: tahmin edilmesi gerekir ve fiziksel enerji ya da kayıp fonksiyonu her zaman ilk doğal tahmindir.

<!--en:2f244db9-->
Şimdiye dek bütün işi kapalı bir formül gördü. Bir sinir ağıyla verilen bir vektör alanında ise hiçbir kapalı formül yoktur ve bilgisayar yalnızca adım atabilir: oku oku, biraz ilerle, yeniden oku. Bu tür adımlar taklit ettikleri gerçek yörüngeden ne kadar sapar ve sürekli denklemin çökmediği yerde sayısal adımlar çökebilir mi?

<!--en:30ac03ff-->
## Özet

<!--en:6323980f-->
Bir adi diferansiyel denklem her noktada bir hız tanımlar ve ilk soru bunun tek bir hareketi belirleyip belirlemediğidir. Vektör alanı küresel Lipschitz olduğunda belirler: ileri ve geri yönde her noktadan tek bir yörünge geçer; dolayısıyla akış haritası bire bir örten bir dönüşümdür ve bir model bir vektör alanıyla tanımlanabilir. Doğrusal sistemler $e^{\mathbf At}=\mathbf Ve^{\boldsymbol\Lambda t}\mathbf V^{-1}$ ile çözülür: özdeğerlerin gerçel kısımları sönüme, sanal kısımları dönmeye karar verir. Her adım boyunca sabit tutulan bir girdi, sürekli denklemi tam olan ve denklem kararlı olduğunda her adım büyüklüğünde kararlı kalan bir yinelemeye dönüştürür. Özdeğerler geçici büyümenin boyutunu değil uzun vadedeki sönüm hızını verir ve hiperbolik bir sabit noktada Jacobi matrisi üzerinden doğrusal olmayan bir alanı sınıflandırır. Jacobi matrisinin karar veremediği ya da yerdeğiştirmenin büyük olduğu durumlarda kararı hiçbir yörüngenin artıramadığı enerji veya kayıp gibi bir Lyapunov fonksiyonu verir. Ne var ki kapalı bir formül yokken bunların hiçbiri yörüngeyi sayısal olarak hesaplamaz.

<!--en:2294243a-->
## Alıştırmalar

<!--en:9dc8c524-->
1. **Tek üs, iki çöküş.** $\alpha>0$ için $\dot x=|x|^\alpha$ denklemini ele alın.
    1. $0<\alpha<1$ için $x(0)=0$ koşulunu sağlayan tüm çözümleri bulun ve $\alpha=\tfrac12$ değerinin :numref:`fig_mdl-dyn-uniqueness-fan` içindeki yelpazeyi verdiğini doğrulayın. Picard-Lindelöf teoreminin hangi hipotezi, hangi noktada bozulur?
    1. $\alpha=1$ için teorem geçerlidir. $L$ sabiti nedir ve $x(0)=0$ başlangıcından çıkan çözüm nedir?
    1. $\alpha>1$ ve $x_0>0$ için metnin $\dot x=x^2$ denklemini çözdüğü gibi ($x^{1-\alpha}$ ifadesinin türevini alarak) denklemi çözün ve çözümün sonsuza ulaştığı anı bulun. Şimdi hangi hipotez bozulmuştur? Buna karşın $x(0)=0$ başlangıcından çıkan çözümün yine de tek olduğunu gösterin. (İki çözüm de kısa bir süre boyunca alanın $\alpha$ sabitiyle Lipschitz olduğu $|x|\le1$ bölgesinde kalır; ispatın teklik adımını kısa bir aralıkta uygulayıp yeniden başlatın.)
    1. $\alpha=\tfrac12$ durumunda zamanı tersine çevirin. $x\ge0$ için $\dot x=-\sqrt x$ denklemi uygun birimlerde altındaki bir delikten boşalan bir kovadaki su seviyesini betimler (Torricelli yasası). Her çözümün sonlu zamanda $0$ düzeyine ulaştığını ve orada kaldığını gösterin. Boş bir kova ne zaman kuruduğunu söylemez: akış haritasına ilişkin sonuç önermesinin hangi ifadesi burada geçersiz kalır?
   :exlabel:`ex_mdl-odes-solvers-uniqueness-exponent`

<!--en:c275d724-->
1. **Yörüngelerin ayrılması.** Bir sinirsel ODE'nin entegre ettiği türden (:numref:`sec_mdl-neural-odes-cnf`) $\mathbf{f}(\mathbf{x}) = \mathbf W_2 \tanh(\mathbf W_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2$ biçimli bir vektör alanını ele alın.
    1. $\mathbf{f}$ alanının spektral normda $L = \|\mathbf W_2\|\,\|\mathbf W_1\|$ sabitiyle Lipschitz olduğunu gösterin. İspat $\tanh$ fonksiyonunun hangi özelliğini kullanır? $\tanh$ yerine ReLU konulduğunda bu sınır değişir mi?
    1. $\mathbf{x}(t)$ ve $\mathbf{y}(t)$, Lipschitz sabiti $L$ olan otonom bir alanın iki yörüngesi olsun. $\|\mathbf{x}(t) - \mathbf{y}(t)\|^2$ ifadesinin türevini alarak şu eşitsizliği gösterin:

       $$
       e^{-Lt}\|\mathbf{x}(0) - \mathbf{y}(0)\|
       \le \|\mathbf{x}(t) - \mathbf{y}(t)\|
       \le e^{Lt}\|\mathbf{x}(0) - \mathbf{y}(0)\| .
       $$

       Alt sınır farklı noktalardan başlayan iki yörünge için ne ifade eder? Bu iki sınır $\Phi_T$ gönderiminin ve tersinin Lipschitz sabitleri hakkında ne söyler?
   :exlabel:`ex_mdl-odes-solvers-trajectory-separation`

<!--en:7a64e5f0-->
1. **Katlı bir özdeğer.** Gerçel $\lambda$ için $\mathbf A=\left(\begin{smallmatrix}\lambda&1\\0&\lambda\end{smallmatrix}\right)$ matrisinin tek bir özdeğeri ve yalnızca bir özdoğrultusu vardır; dolayısıyla :eqref:`eq_mdl-ode-matrix-exp-eig` bu matrise uygulanamaz.
    1. $\mathbf A=\lambda\mathbf I+\mathbf N$ yazın ve $\mathbf N^2=\mathbf 0$ eşitliğini kullanarak $e^{\mathbf At}=e^{\lambda t}\left(\begin{smallmatrix}1&t\\0&1\end{smallmatrix}\right)$ olduğunu gösterin. Matris üsteli burada neden çarpanlarına ayrılabilir?
    1. $\mathbf x_0=(0,1)$ başlangıcından ilk koordinat $te^{\lambda t}$ olur. $\lambda<0$ için bu koordinatın tepe değerini ve tepeye ulaştığı anı bulun. Hangi $\lambda$ değeri için $t$ çarpanı tek başına $\lambda$ işaretinin vereceği kararlılık hükmünü değiştirir?
    1. :numref:`subsec_mdl-ode-transient-growth` içindeki matrisin iki özdeğerini birbirine yaklaştırın. $\left(\begin{smallmatrix}-1&10\\0&-1-\varepsilon\end{smallmatrix}\right)$ ve $\mathbf x_0=(0,1)$ için $x_1(t)$ çözümünü ve $\varepsilon\to0$ iken limitini hesaplayın. Bu limitte iki özdoğrultu arasındaki açıya ne olur ve bu durum köşegenleştirilemeyen bir matris hakkında ne söyler?
   :exlabel:`ex_mdl-odes-solvers-repeated-eigenvalue`

<!--en:6c7425ef-->
1. [code] **Sıfırıncı mertebeden tutucu.** $\lambda<0$ ile $\dot x=\lambda x+b\,u(t)$ skaler denklemini ele alın. (:numref:`sec_ssm` içindeki ayrıklaştırma kuralları alıştırması bu tutucuyu denklemi yinelemeye çeviren diğer üç yolla karşılaştırır.)
    1. $\bar a=e^{h\lambda}$ ve $\bar b=(e^{h\lambda}-1)\,b/\lambda$ katsayılarını elde etmek üzere :eqref:`eq_mdl-ode-zoh` bağıntısını tek boyuta özelleştirin ve $\lambda\to0$ iken $\bar b$ limitini bulun. Sabit bir girdi için yineleme ile sürekli denklemin aynı denge değerine yerleştiğini gösterin.
    1. Değişken bir girdinin $u(t_n)$ örnekleri üzerinde yineleme, basamaklı bir fonksiyonla sürülen denklemi tam çözer. Basamaklı fonksiyonun ortalamada $h/2$ kadar gecikmiş girdi olduğunu savunun ve buradan $h$ cinsinden birinci mertebede $T$ anındaki hatanın $\tfrac h2\bigl|\int_0^Te^{\lambda(T-s)}\,b\,u'(s)\,ds\bigr|$ büyüklüğünde olduğu sonucuna varın. Bunu $\lambda=-1$, $b=1$, $u=\sin$ ve $T=2$ için hesaplayın. Bulduğunuz değer :numref:`subsec_mdl-ode-driven-linear` içindeki hücrenin $\lambda=-1$ için yazdırdığı üç hataya ne kadar yakındır?
    1. O alt bölümdeki hücreyi girdiyi her adımın ortasında, yani $u(t_n+h/2)$ noktasında örnekleyecek biçimde değiştirin. Şimdi $\lambda=-1$ için hata $h$ ile nasıl düşer ve neden?
   :exlabel:`ex_mdl-odes-solvers-zero-order-hold`

<!--en:af708a52-->
1. [code] **Geçici büyüme ve normal olmama.** ● Metin geçici büyüme sergileyen tek bir matris göstermişti. Bu alıştırma büyümenin özvektörler arasındaki açıya nasıl bağlı olduğunu bulur ve aynı olguyla momentum yönteminde yeniden karşılaşır.
    1. $\mathbf A_\nu=\left(\begin{smallmatrix}-1&\nu\\0&-2\end{smallmatrix}\right)$ ve $\mathbf x_0=(0,1)$ için $x_1(t)=\nu(e^{-t}-e^{-2t})$ olduğunu gösterin; $x_1$ bileşeninin tepe değerini ve gerçekleştiği zamanı bulun. $\|\mathbf x(t)\|$ normunun $\|\mathbf x_0\|$ başlangıç normunu aştığı en küçük $\nu$ değerini sayısal olarak hesaplayın.
    1. $\mathbf A_\nu$ matrisinin iki özvektörü arasındaki açıyı $\nu$ cinsinden hesaplayın, $\mathbf x_0$ durumunu öztabanda ifade edin ve geçici büyümeyi iki büyük bileşenin birbirini sadeleştirmesinin bozulması olarak açıklayın.
    1. $\nu=1,5,10,20$ için $\max_t\|e^{\mathbf A_\nu t}\|_2$ değerini sayısal olarak hesaplayın ve $(0,1)$ noktasından başlayan yörüngenin tepesiyle karşılaştırın. Birincisi neden hiçbir zaman ikincisinden küçük olamaz?
    1. $\mathcal L(x)=\tfrac\lambda2x^2$ üzerinde ağır top momentumu, :numref:`sec_mdl-euler-runge-kutta` içindeki Alıştırma :exref:`ex_mdl-odes-solvers-heavy-ball-ode` kapsamında sönümlü bir salınıcıdan türetilen $x_{k+1}=(1+\beta-\eta\lambda)x_k-\beta x_{k-1}$ yinelemesidir. Bu yineleme $\mathbf M=\left(\begin{smallmatrix}1+\beta-\eta\lambda&-\beta\\1&0\end{smallmatrix}\right)$ ile $(x_{k+1},x_k)=\mathbf M(x_k,x_{k-1})$ doğrusal gönderimidir. $\mathbf M$ matrisinin normal olmadığını, yani $\mathbf M\mathbf M^\top\ne\mathbf M^\top\mathbf M$ sağlandığını gösterin (normal matrislerin dik özvektörleri vardır ve geçici büyüme göstermezler, bkz. :numref:`subsec_mdl-transient-growth`). $\beta=0.9$ için $\eta\lambda=0.1$ ve $\eta\lambda=3$ değerlerinde özdeğerlerini hesaplayın ve her iki durumda da modüllerinin $\sqrt\beta\approx0.95$ olduğunu doğrulayın. Her ikisini de $x_0=x_{-1}=1$ durgun başlangıcından çalıştırın. Hangi çalıştırmada $\|(x_{k+1},x_k)\|$ sönümlenmeden önce büyür, kaç adım boyunca hangi tepe değerine çıkar ve ilk adımda kayba ne olur? Bu gözlem bir momentum çalıştırmasının ilk yinelemelerini ıraksama olarak yorumlamak hakkında ne söyler?
   :exlabel:`ex_mdl-odes-solvers-transient-growth`

<!--en:8c220ea4-->
1. **Bir gradyan akışı çember çizemez.** $\mathcal L$ iki kez sürekli türevlenebilir ve alttan sınırlı olsun; $\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$ gradyan akışını ele alın.
    1. $\tfrac{d}{dt}\mathcal L(\mathbf x(t))=-\|\nabla\mathcal L(\mathbf x(t))\|^2$ olduğunu gösterin. Buradan hiçbir yörüngenin ayrıldığı bir noktaya geri dönemeyeceği, dolayısıyla bir gradyan akışının kapalı yörüngesi ve merkezi olamayacağı sonucuna varın.
    1. Bu özdeşliği $0$ ile $T$ arasında entegre edin ve $\min_{t\le T}\|\nabla\mathcal L(\mathbf x(t))\|^2\le(\mathcal L(\mathbf x_0)-\inf\mathcal L)/T$ eşitsizliğini gösterin. Bu sınır kayıp fonksiyonu üzerindeki hangi varsayımlara ihtiyaç duymadı?
    1. $x_1$ değişkeninin $x_1x_2$ değerini indirdiği, $x_2$ değişkeninin ise çıkardığı $\min_{x_1}\max_{x_2}x_1x_2$ oyunu $\dot x_1=-x_2$, $\dot x_2=x_1$ vektör alanına, yani $\mathbf K$ dönmesine sahiptir. Bu alanın hiçbir fonksiyonun negatif gradyanı olmadığını gösterin. ($\partial f_1/\partial x_2$ ile $\partial f_2/\partial x_1$ türevlerini karşılaştırın.) Bu durumda (a) şıkkı tek bir kaybı eğitmek ile iki oyuncuyu birbirine karşı eğitmek arasındaki fark hakkında ne söyler?
   :exlabel:`ex_mdl-odes-solvers-gradient-flow-orbits`

<!--en:08d9d6ed-->
1. **Doğrusallaştırmanın sınırları.**
    1. $\dot x=x^2$ alanının orijindeki Jacobi değeri tıpkı metindeki iki kübik alanda olduğu gibi $0$ değeridir. :numref:`sec_mdl-ode-existence-uniqueness` içindeki çözümü her $x_0$ başlangıcı için geçerlidir. Durumun orijine yaklaştığı başlangıç noktalarını bulun. Orijin kararlı mıdır, kararsız mıdır, yoksa yalnızca tek taraftan mı kararlıdır? Hartman-Grobman teoremi bu üç alan hakkında ne söyler?
    1. Sönümlü sarkaç için alt denge noktasının sarmaldan düğüme dönüştüğü $c$ sönüm katsayısını bulun. $c=0.5$, $c=2$ ve $c=4$ için alt nokta yakınındaki faz portresini taslak olarak çizin ve serbest bırakılan sarkacın her durumda nasıl hareket ettiğini betimleyin.
    1. $\mathcal L(w_1,w_2)=\tfrac12(w_1w_2-1)^2$ kaybı, $1$ hedefine oturtulan iki ağırlık çarpımından oluşan en küçük derin doğrusal ağın kaybıdır. $\dot{\mathbf w}=-\nabla\mathcal L(\mathbf w)$ gradyan akışını yazın, tüm sabit noktaları bulun ve orijini sınıflandırın. $w_1w_2=1$ eğrisinin her noktasında Jacobi matrisinin $0$ ve $-(w_1^2+w_2^2)$ özdeğerlerine sahip olduğunu gösterin. Sabit noktalardan oluşan bir eğrinin üzerindeki hiçbir nokta neden hiperbolik olamaz ve negatif özdeğer size yine de ne söyler?
   :exlabel:`ex_mdl-odes-solvers-linearization-limits`

<!--en:da2ea984-->
[Tartışmalar](https://d2l.discourse.group/t/36837)

<!--en:e7f22f91-->
Adi Diferansiyel Denklemler, Faz Portreleri ve Akışlar<br>**vektör alanları · Picard-Lindelöf tekliği · bire bir örten akışlar · matris üsteli · faz portreleri**

<!--en:4e05de68-->
::: {.slide title="Bir Hız Alanı Ne Zaman Tek Bir Hareket Belirler?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:654a794b-->
- **Küresel Lipschitz ($\dot{x} = -x, x_0 = 1$):** Tüm $[0, T]$ üzerinde tek $x(t) = e^{-t}$ çözümü vardır ve tersinir bir $\Phi_t(x_0) = e^{-t}x_0$ akışı tanımlar.

<!--en:1979111b-->
- **Lipschitz olmayan ($\dot{x} = \sqrt{|x|}, x_0 = 0$):** Sonsuz sayıda $x_c(t) = (t-c)^2/4$ çözümü $0$ noktasından dallanarak tekliği ve tersinirliği bozar.

<!--en:90374138-->
- **Yalnızca yerel Lipschitz ($\dot{x} = x^2, x_0 > 0$):** Yerel olarak tektir ama sonlu $t^\star = 1/x_0$ anında $\infty$ değerine patlar.

<!--en:09fd35c3-->
::: {.slide title="Temel Hareketler: Üstel Sönüm ve Dönme"}

<!--en:b47479c8-->
[Yapı Taşları]{.kicker}

<!--en:b2ec6167-->
- **Radyal sönüm ($\dot{x} = -x$):** Hız uzaklıkla orantılı biçimde içe doğru bakar ve $|x(t)| = e^{-t}|x_0|$ uzunluğunu küçültür.

<!--en:942c478a-->
- **Dik dönme ($\mathbf{K} = \left(\begin{smallmatrix}0 & -1 \\ 1 & 0\end{smallmatrix}\right)$ ile $\dot{\mathbf{x}} = \mathbf{K}\mathbf{x}$):** $\mathbf{x}^\top\mathbf{K}\mathbf{x} = 0$ olduğundan hız konuma diktir ve birim açısal hızda $\frac{d}{dt}\|\mathbf{x}\|^2 = 0$ ile uzunluğu korur.

<!--en:c054243a-->
- **Birleşik düzlemsel sarmal ($\mathbf{A} = -\tfrac12\mathbf{I} + \mathbf{K}$):** $\lambda = -0.5 \pm \mathrm{i}$ özdeğerleri $1\text{ rad/s}$ hızla dönerken $e^{-t/2}$ gibi sönümlenir.

<!--en:d33fce0d-->
::: {.slide title="Süregelen Örnek: Sönüm Artı Dönme Bir Sarmaldır"}

<!--en:884f9431-->
[Vektör Alanları]{.kicker}

<!--en:49299a46-->
Yarım sönüm hızını birim dönmeyle birleştirmek süregelen düzlemsel $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$ sistemimizi üretir:

<!--en:da3aab77-->
- **Sistem matrisi:** $\mathbf{A} = -\tfrac{1}{2}\mathbf{I} + \mathbf{K} = \left(\begin{smallmatrix}-0.5 & -1 \\ 1 & -0.5\end{smallmatrix}\right)$.

<!--en:9e1a3119-->
- **Uzunluğun evrimi:** $\mathbf{K}$ dönme terimi uzunluğu korurken $-\tfrac{1}{2}\mathbf{I}$ terimi onu daraltır:
  $$\frac{d}{dt}\|\mathbf{x}\|^2 = 2\,\mathbf{x}^\top \mathbf{A}\mathbf{x} = -\|\mathbf{x}\|^2$$

<!--en:7fa8a8fd-->
- **Sarmal yörünge:** Norm $\|\mathbf{x}(t)\| = e^{-t/2}\|\mathbf{x}_0\|$ biçiminde sönümlenirken durum $1$ rad/s hızla dönerek $\mathbf{x}^\star = \mathbf{0}$ sabit noktasına iner.

<!--en:baba7de1-->
- **Özdeğer imzası:** $\mathbf{A}$ matrisi karmaşık $\lambda = -0.5 \pm \mathrm{i}$ özdeğerlerine sahiptir (gerçel kısım $=$ sönüm hızı $-\tfrac{1}{2}$, sanal kısım $=$ açısal hız $\pm 1$).

<!--en:65c8ab99-->
::: {.slide title="Başlangıç Değer Problemi ve İntegral Biçimi"}

<!--en:b2ddf5af-->
[Biçimsel Tanımlar]{.kicker}

<!--en:b21552be-->
Genel bir birinci mertebeden adi diferansiyel denklem bir başlangıç durumuyla eşleştirilmiş olarak her nokta ve her zaman anında bir hız vektörü tanımlar:

<!--en:8e5d6e64-->
- **Vektör alanı ($\mathbf{f}: \mathbb{R}^d \times \mathbb{R} \to \mathbb{R}^d$):** $t$ anındaki her $\mathbf{x}$ konumuna bir $\mathbf{f}(\mathbf{x}, t)$ hız oku atar. $\mathbf{f}(\mathbf{x})$ alanı $t$ zamanından bağımsız olduğunda sistem **otonomdur** (parçacıklar hareket ederken oklar sabit durur).

<!--en:b783c574-->
- **Yörünge ($\mathbf{x}(t)$):** $\mathbf{x}_0$ noktasından geçen ve her anda $\dot{\mathbf{x}}(t)$ teğeti yerel $\mathbf{f}(\mathbf{x}(t), t)$ okuyla örtüşen türevlenebilir eğridir.

<!--en:fee421ef-->
- **Eşdeğer integral biçimi:** Analizin temel teoremiyle her iki tarafın $0$ ile $t$ arasında integralini almak durumu başlangıç değeri artı biriken hız olarak ifade eder:
  $$\mathbf{x}(t) = \mathbf{x}_0 + \int_0^t \mathbf{f}(\mathbf{x}(s), s)\,ds$$

<!--en:f4144cab-->
::: {.slide title="Tekliğin Bozulduğu Yer: Lipschitz Olmayan Dallanma"}

<!--en:db490683-->
[Karşıt Örnek]{.kicker}

<!--en:2d395cab-->
Hız bir noktanın yakınında aşırı ani değişiyorsa tek bir başlangıç koşulu sonsuz sayıda geçerli yörünge doğurabilir:

<!--en:2e5e7f0d-->
- **Yelpaze denklemi:** Hareketsiz başlangıçla ($x_0 = 0$) $\dot{x} = \sqrt{|x|}$ denklemini ele alın.

<!--en:5a1fcc94-->
- **Sonsuz sayıda çözüm:** $x(t) \equiv 0$ çözümünün yanı sıra parçacık herhangi bir $c \ge 0$ ayrılış anına kadar $0$ noktasında bekleyip ardından bir parabol boyunca ayrılabilir:
  $$x_c(t) = \begin{cases} 0, & t \le c \\ (t - c)^2 / 4, & t > c \end{cases}$$

<!--en:1693e18f-->
- **Temel neden:** $x \to 0^+$ iken $\frac{d}{dx}\sqrt{x} = \frac{1}{2\sqrt{x}} \to \infty$ olur. Orijin yakınında $|f(x) - f(0)| \le L|x - 0|$ farkını hiçbir doğrusal $L$ sabiti sınırlayamaz.

<!--en:4f4bfefe-->
::: {.slide title="Picard Yinelemesi: İntegralle Çözüm İnşası"}

<!--en:76c65690-->
[Kurucu Varlık]{.kicker}

<!--en:0417702b-->
**Picard integral operatörü** $P$, sürekli herhangi bir $\boldsymbol{\varphi}$ yolunu iyileştirilmiş bir yola gönderir:

<!--en:3501dffe-->
- **Sabit nokta eşdeğerliği:** $\boldsymbol{\varphi} = P\boldsymbol{\varphi}$ ancak ve ancak $\boldsymbol{\varphi}$ yolu ODE'yi çözüyorsa sağlanır.

<!--en:83949e4d-->
- **Banach büzülmesi:** $\mathbf{f}$ küresel $L$-Lipschitz olduğunda $\delta = 1/(2L)$ seçimi her adımda yol uzaklığını yarıya indirir ve $\lceil 2LT \rceil$ düzgün yeniden başlatma herhangi bir $[0, T]$ ufkunu örter.

<!--en:2cda6d9c-->
::: {.slide title="Picard-Lindelöf Varlık ve Teklik Teoremi"}

<!--en:0fcbf466-->
[Temel Teorem]{.kicker}

<!--en:f041125c-->
Vektör alanının noktadan noktaya ne kadar hızlı değişebileceğine ilişkin küresel bir sınır, $P$ Picard operatörünü kesin bir büzülme gönderimi yapar:

<!--en:e5fa8317-->
**Teorem (Picard-Lindelöf):** $\mathbf{f}(\mathbf{x}, t)$ alanı $t$ değişkeninde sürekli ve $\mathbf{x}$ değişkeninde **küresel $L$-Lipschitz** ise,
$$\|\mathbf{f}(\mathbf{x}, t) - \mathbf{f}(\mathbf{y}, t)\| \le L\,\|\mathbf{x} - \mathbf{y}\| \qquad \text{for all } \mathbf{x}, \mathbf{y} \in \mathbb{R}^d,\; t \in [0, T],$$
$\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, t)$, $\mathbf{x}(0) = \mathbf{x}_0$ probleminin her $\mathbf{x}_0$ ve her $T > 0$ için $[0, T]$ üzerinde **tam olarak bir** çözümü vardır.

<!--en:3667f4ce-->
- **Kısa aralıklarda büzülme:** Yol uzaklığını $d(\boldsymbol{\varphi}, \boldsymbol{\psi}) = \max_{t \le \delta}\|\boldsymbol{\varphi}(t) - \boldsymbol{\psi}(t)\|$ ile ölçüp Lipschitz sabitini integralin içinden geçirmek şu eşitsizliği verir:
  $$d(P\boldsymbol{\varphi}, P\boldsymbol{\psi}) \le \int_0^\delta L\,\|\boldsymbol{\varphi}(s) - \boldsymbol{\psi}(s)\|\,ds \le L\delta\,d(\boldsymbol{\varphi}, \boldsymbol{\psi})$$

<!--en:468633f8-->
- **Küresel genişletme:** $\delta = \frac{1}{2L}$ seçimi her Picard adımında uzaklığı yarıya indirerek $[0, \delta]$ üzerinde yakınsama ve tekliği garanti eder. $L$ küresel olduğundan $\delta$ durumdan bağımsızdır ve $\lceil 2LT \rceil$ yeniden başlatma tüm $[0, T]$ aralığını kaplar.

<!--en:80952ad5-->
::: {.slide title="Küresel Sınır Olmadan Yerel Lipschitz: Sonlu Zamanda Patlama"}

<!--en:49c0f019-->
[Teoremin Sınırları]{.kicker}

<!--en:43a03770-->
$f(x) = x^2$ yalnızca *yerel* Lipschitz olduğunda ($|x| \le \rho$ üzerinde $L_\rho = 2\rho$), çözüm sonlu zamanda $+\infty$ değerine kaçar:

<!--en:036df52c-->
- **Teoremin yetersiz kalma nedeni:** $x(t)$ büyüdükçe güvenli Picard adımı $\delta_\rho = 1/(2L_\rho) = 1/(4\rho)$ küçülür ve yeniden başlatmaların toplamı sonlu bir zamanda tıkanabilir. Bu adımlar çözümü yalnızca bir süreliğine garanti eder; patlama zamanı $t^\star = 1/x_0$ doğrudan formülden okunur.

<!--en:f72b3a4b-->
::: {.slide title="Akış Haritası Uzayın Düzgün Bire Bir Örten Bir Dönüşümüdür"}

<!--en:be301acf-->
[Akış Haritaları ve Tersinirlik]{.kicker}

<!--en:83aadfbc-->
Küresel Lipschitz bir vektör alanını sabitleyip $\mathbf{x}_0$ başlangıcını değiştirmek $\Phi_t(\mathbf{x}_0) = \mathbf{x}(t)$ **akış haritasını** tanımlar:

<!--en:7c5b9f23-->
- **Bire bir örtenlik ve kesişmeme:** Zamanı tersine çevirmek ($\dot{\mathbf{y}} = -\mathbf{f}(\mathbf{y}, T-s)$) de küresel $L$-Lipschitz olduğundan farklı yörüngeler uzay-zamanda asla kesişemez ve $\Phi_T : \mathbb{R}^d \to \mathbb{R}^d$ düzgün, bire bir örten bir dönüşümdür.

<!--en:f1777f28-->
::: {.slide title="Doğrusal Sistemler ve Matris Üsteli Serisi"}

<!--en:9b37e004-->
[Doğrusal ODE'ler]{.kicker}

<!--en:68508eaa-->
Nasıl $\dot{x} = ax$ denklemi $x(t) = e^{at}x_0$ ile çözülüyorsa $d$ boyutlu $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$ doğrusal sistemi de **matris üsteli** kuvvet serisiyle çözülür:

<!--en:006ccca1-->
- **Evrensel yakınsama:** Spektral normun alt çarpımsallığı ($\|\mathbf{A}^k\| \le \|\mathbf{A}\|^k$), serinin terim terim yakınsak skaler $e^{\|\mathbf{A}\||t|}$ üsteliyle üstten sınırlanmasını sağlar.

<!--en:927b1c1b-->
- **Terim terim türev alma:** Serinin türevini almak, $\mathbf{x}(t) = e^{\mathbf{A}t}\mathbf{x}_0$ ifadesinin tek Picard-Lindelöf çözümü ($L = \|\mathbf{A}\|_2$) olduğunu gösterir:
  $$\frac{d}{dt}e^{\mathbf{A}t} = \sum_{k=1}^\infty \frac{\mathbf{A}^k t^{k-1}}{(k-1)!} = \mathbf{A}\sum_{j=0}^\infty \frac{(\mathbf{A}t)^j}{j!} = \mathbf{A}e^{\mathbf{A}t}$$

<!--en:367e8dea-->
::: {.slide title="Bağımsız Özmodlara Spektral Ayrışma"}

<!--en:54cce930-->
[Özdeğer Ayrışımı]{.kicker}

<!--en:5e432331-->
$\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$ köşegenleştirmesi $(\mathbf{A}t)^k = \mathbf{V}(\boldsymbol{\Lambda}t)^k\mathbf{V}^{-1}$ kuvvetlerini sadeleştirir ve matris üstelini ayrıştırır:

<!--en:18568d64-->
- **Mod üst üste binmesi:** $\mathbf{x}_0 = \sum_{j=1}^d c_j\mathbf{v}_j$ açılımı sistemi $d$ adet bağımsız skaler üstele ayrıştırır: $\mathbf{x}(t) = \sum_{j=1}^d c_j e^{\lambda_j t}\mathbf{v}_j$.

<!--en:ecdd5b1d-->
::: {.slide title="Düzlemsel Sarmal İçin Kapalı Biçimli Matris Üsteli"}

<!--en:0b66c979-->
[Değişmeli Matrisler]{.kicker}

<!--en:5529fb2b-->
$-\tfrac12\mathbf{I}$ ile $\mathbf{K}$ birbiriyle değişmeli olduğundan $e^{(-\frac12\mathbf{I} + \mathbf{K})t} = e^{-t/2\mathbf{I}}e^{\mathbf{K}t}$ eşitliği geçerlidir:

<!--en:c79b4d08-->
- **$\mathbf{K}$ matrisinin döngüsel kuvvetleri:** $\mathbf{K}^2 = -\mathbf{I}$ olduğundan çift kuvvetler $\cos t\,\mathbf{I}$ değerine, tek kuvvetler ise $\sin t\,\mathbf{K}$ değerine toplanır.

<!--en:9e1dfab1-->
- **Değişmeme uyarısı:** $\mathbf{P}\mathbf{Q} \neq \mathbf{Q}\mathbf{P}$ olduğunda $e^{\mathbf{P}+\mathbf{Q}} \neq e^{\mathbf{P}}e^{\mathbf{Q}}$ olur.

<!--en:8426aec9-->
::: {.slide title="Matris Bileşik Faizi Yalnızca O(1/n) Hızıyla Yakınsar"}

<!--en:1b718c47-->
[Sayısal Doğrulama]{.kicker}

<!--en:15235b60-->
Doğrusal alan boyunca $t/n$ uzunluğunda $n$ kısa adım atmak, her özdeğer üzerindeki hatası $\log(1 + z) = z - z^2/2 + \cdots$ açılımıyla yönetilen $(\mathbf{I} + t\mathbf{A}/n)^n \approx e^{\mathbf{A}t}$ bileşik faiz yaklaşıklığını verir:

<!--en:afbe814b-->
::: {.slide title="Özdeğer Spektrumu ve Düzlemsel Faz Portreleri"}

<!--en:72437262-->
[Kararlılık Sınıflandırması]{.kicker}

<!--en:81a2caed-->
Her özdeğer $\lambda_j = a_j + \mathrm{i}\,b_j$ olarak yazıldığında mod genliği $b_j$ açısal hızıyla dönerken $|e^{\lambda_j t}| = e^{a_j t}$ biçiminde ölçeklenir:

<!--en:1043917c-->
- **Asimptotik kararlılık ($\max_j a_j < 0$):** Her mod en yavaş $-\max_j \operatorname{Re}\lambda_j$ özdeğerinin belirlediği hızda $\mathbf{0}$ durumuna sönümlenir.

<!--en:57be10ce-->
- **Kararsızlık ($\max_j a_j > 0$):** Genişleyen bir $\mathbf{v}_j$ özvektörü boyunca bileşeni bulunan her başlangıç durumu üstel olarak kaçar.

<!--en:53ba49e5-->
- **Gradyan akışları ve oyunlar:** Sürekli gradyan inişi $\dot{\mathbf{x}} = -\mathbf{H}\mathbf{x}$, tamamen gerçel özdeğerlere sahip simetrik bir $\mathbf{H}$ Hesse matrisi taşır (yalnızca düğümler ve eyerler üretir, üst satır); GAN'lar gibi min-maks oyunlar ise merkezlerde ya da sarmallarda dönen karmaşık özdeğerlere sahiptir (alt satır).

<!--en:a09199eb-->
::: {.slide title="Sürülen Doğrusal Sistemler ve Sabitlerin Değişimi"}

<!--en:6f1aa65e-->
[Durum Uzayı Modelleri]{.kicker}

<!--en:9477a65c-->
Sürekli zamanlı bir durum uzayı modelinde (SSM), dış bir $\mathbf{u}(t)$ girdi dizisi gizli durumu bir $\mathbf{B}$ girdi matrisi üzerinden sürer:

<!--en:98b5fe48-->
- **İntegral çarpanı ($e^{-\mathbf{A}t}$):** Durumu serbest hareket boyunca $t = 0$ anına geri çekmek çarpım kuralıyla $\mathbf{A}\mathbf{x}$ terimini sadeleştirir:
  $$\frac{d}{dt}\left(e^{-\mathbf{A}t}\mathbf{x}(t)\right) = e^{-\mathbf{A}t}\big(\dot{\mathbf{x}}(t) - \mathbf{A}\mathbf{x}(t)\big) = e^{-\mathbf{A}t}\mathbf{B}\mathbf{u}(t)$$

<!--en:7e4e36fb-->
- **Sabitlerin değişimi formülü:** $0$ ile $t$ arasında integral alıp $e^{\mathbf{A}t}$ ile çarpmak, durumu sönümlenmiş başlangıç artı tüm geçmiş girdiler üzerinden bir evrişim olarak ifade eder:
  $$\mathbf{x}(t) = e^{\mathbf{A}t}\mathbf{x}_0 + \int_0^t e^{\mathbf{A}(t-s)}\,\mathbf{B}\mathbf{u}(s)\,ds$$

<!--en:80628228-->
::: {.slide title="Sıfırıncı Mertebeden Tutucu: SSM'ler İçin Tam Ayrıklaştırma"}

<!--en:8b924e9f-->
[Tam Yineleme]{.kicker}

<!--en:f4f354e6-->
Her adım boyunca girdiyi sabit tutmak ($[t_n, t_n + h)$ üzerinde $\mathbf{u}(s) = \mathbf{u}_n$), durum uzayı modelleri (S4, Mamba) için **tam ZOH yinelemesini** verir:

<!--en:6d0092e4-->
- **Koşulsuz kararlılık:** $\operatorname{Re}\lambda < 0$ olduğu her durumda *her* $h > 0$ adım büyüklüğü için $|\bar{a}| = e^{h\operatorname{Re}\lambda} < 1$ sağlanır ($\lambda = -50, h = 0.05$ iken Euler'in $1 + h\lambda = -1.5$ çarpanı patlarken $\bar{a} = e^{-2.5} \approx 0.082$ kararlı kalır).

<!--en:1e1623a0-->
::: {.slide title="Hızlı ve Yavaş Modlarda Sıfırıncı Mertebeden Tutucunun Ölçülmesi"}

<!--en:f473cea7-->
[Sayısal Deney]{.kicker}

<!--en:7969fa86-->
Girdi her adımda sabit tutularak $\dot{x} = \lambda x + \sin t$ denklemini $T = 2$ anına kadar entegre etmek hareketli sinüs dalgası üzerinde yalnızca $O(h)$ tutucu hatası doğurur; $h|\lambda| = 25$ değerinde bile asla kararsızlık üretmez:

<!--en:47f3c515-->
$\lambda = -50$ ve $h = 0.5$ iken adım $1/|\lambda|$ gevşeme süresinden $25\times$ daha uzundur; buna karşın $1 + h\lambda = -24$ patlarken ZOH yinelemesi kaya gibi sağlam kalır ($e^{h\lambda} = 1.4 \times 10^{-11}$, hata $1.6 \times 10^{-3}$).

<!--en:212a1247-->
::: {.slide title="Normal Olmayan Matrisler ve Sönüm Öncesi Geçici Büyüme"}

<!--en:c11ee6eb-->
[Geçici Rejim Dinamiği]{.kicker}

<!--en:fa2e9b03-->
$\mathbf{A}\mathbf{A}^\top \neq \mathbf{A}^\top\mathbf{A}$ olduğunda neredeyse paralel özvektörler asimptotik sönümden önce belirgin bir geçici büyümeye yol açabilir:

<!--en:bc1fe4fc-->
- **$2.5\times$ norm sıçraması:** $\lambda_1 = -1, \lambda_2 = -2 < 0$ olmasına karşın özvektörler birbirinden yalnızca $5.7^\circ$ uzakta durur; bu yüzden $\|\mathbf{x}(t)\|$ sönümlenmeden önce $t = \log 2$ anında $2.51$ değerine tırmanır (erken momentum sıçramalarını açıklar).

<!--en:06620a31-->
::: {.slide title="Hiperbolik Sabit Noktalarda Yerel Doğrusallaştırma"}

<!--en:8f51ad16-->
[Doğrusal Olmayan Sistemler]{.kicker}

<!--en:8e2928ec-->
Bir $\mathbf{f}(\mathbf{x}^\star) = \mathbf{0}$ sabit noktası yakınında düzgün ve doğrusal olmayan bir ODE, kendi $\dot{\boldsymbol{\delta}} = \mathbf{J}(\mathbf{x}^\star)\boldsymbol{\delta}$ Jacobi doğrusallaştırması gibi davranır:

<!--en:4a1c5a2d-->
- **Hartman-Grobman teoremi:** $\mathbf{x}^\star$ **hiperbolik** ise (tüm $j$ için $\operatorname{Re}\lambda_j \neq 0$), yerel doğrusal olmayan akış $\dot{\boldsymbol{\delta}} = \mathbf{J}\boldsymbol{\delta}$ akışına topolojik olarak eşleniktir.

<!--en:2dec53fc-->
- **Sönümlü sarkaç ($\ddot{\phi} + 0.5\dot{\phi} + \sin\phi = 0$):** Aşağı sarkan $(0, 0)$ alt noktası $\lambda = -0.25 \pm 0.97\mathrm{i}$ (kararlı sarmal), dik duran $(\pi, 0)$ tepe noktası ise $\lambda = +0.78, -1.28$ (kararsız eyer) özdeğerlerine sahiptir.

<!--en:2a22073e-->
::: {.slide title="Kavram Kontrolü: Teklik, Spektrum ve Ayrıklaştırma"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:807395a5-->
Vektör alanları, matris üstelleri ve yerel kararlılık konusundaki anlayışınızı sınayın:

<!--en:9936dd28-->
1. **Küresel varlık ve teklik:** $\dot{x} = \tanh(x)$, $\dot{x} = x^3$ ve $\dot{x} = |x|^{1/3}$ skaler alanlarından hangisi her $x_0 \in \mathbb{R}$ başlangıç noktasından $[0, T]$ üzerinde tek bir yörüngeyi garanti eder?

<!--en:4d0972e1-->
2. **Gradyan akışı portreleri:** İki kez türevlenebilir bir $\mathcal{L}$ kaybı üzerindeki sürekli zamanlı $\dot{\mathbf{x}} = -\nabla\mathcal{L}(\mathbf{x})$ gradyan inişi bir $\mathbf{x}^\star$ kritik noktasının çevresinde hiç sarmal çizebilir mi?

<!--en:c1574285-->
3. **SSM adım kararlılığı:** $h = 0.1$ adımında ayrıklaştırılan $\dot{x} = -100x + u(t)$ denklemi için tam ZOH durum çarpanı $\bar{a}$ ile naif doğrusal $1 + h\lambda$ çarpanını karşılaştırın.

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:812de3bd-->
1. Yalnızca $\dot{x} = \tanh(x)$ ($L = \max \operatorname{sech}^2(x) = 1$ ile küresel Lipschitz). $x^3$ alanı $x_0 \ne 0$ için sonlu zamanda patlar, $|x|^{1/3}$ alanı ise $x_0 = 0$ noktasında Lipschitz tekliğini ihlal eder.

<!--en:6e02cb6f-->
2. **Hayır:** Her kritik noktada $-\nabla\mathcal{L}$ alanının Jacobi matrisi, özdeğerleri tamamen gerçel ($\mathrm{i}b_j = 0$) olan simetrik eksi Hesse matrisi $-\mathbf{H}(\mathbf{x}^\star)$ değeridir. Gradyan akışları yalnızca düğümler ve eyerler oluşturur; hiçbir zaman sarmal ya da merkez oluşturmaz.

<!--en:484476c9-->
3. Tam ZOH $\bar{a} = e^{-10} \approx 4.5 \times 10^{-5}$ (kararlı daralma) verirken $1 + h\lambda = 1 - 10 = -9$ çarpanı durumu her adımda $9\times$ büyüterek patlatır.

<!--en:277fad9d-->
::: {.slide title="Özet: Adi Diferansiyel Denklemler ve Akışlar"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:a9beea2b-->
| Kavram | Matematiksel Biçim | Derin Öğrenme ve Sistemlerdeki Rolü |

<!--en:6e7a2e03-->
| **Picard-Lindelöf teoremi** | $\|\mathbf{f}(\mathbf{x},t) - \mathbf{f}(\mathbf{y},t)\| \le L\|\mathbf{x} - \mathbf{y}\|$ | $[0, T]$ üzerinde kesişmeyen tek yörüngeleri garanti eder |

<!--en:9944859b-->
| **Bire bir örten akış haritası** | $\Phi_T(\mathbf{x}_0) = \mathbf{x}(T)$, $\Phi_T^{-1} = \Phi_{-T}$ | Sinirsel ODE'leri ve sürekli normalleştirici akışları tersinir kılar |

<!--en:3dcc1f3b-->
| **Matris üsteli** | $e^{\mathbf{A}t} = \mathbf{V}\mathrm{diag}(e^{\lambda_1 t}, \ldots, e^{\lambda_d t})\mathbf{V}^{-1}$ | Doğrusal dinamiği $d$ bağımsız özmoda ayrıştırır |

<!--en:5638d654-->
| **Özdeğer kararlılığı** | $\lambda_j = a_j + \mathrm{i}b_j \implies |e^{\lambda_j t}| = e^{a_j t}$ | Gerçel kısım $a_j < 0$ sönüm hızını, sanal kısım $b_j$ dönmeyi belirler |

<!--en:3bf046c9-->
| **Sıfırıncı mertebe tutucu (ZOH)** | $\mathbf{x}_{n+1} = e^{\mathbf{A}h}\mathbf{x}_n + \mathbf{A}^{-1}(e^{\mathbf{A}h}-\mathbf{I})\mathbf{B}\mathbf{u}_n$ | Durum uzayı modelleri için tam ve koşulsuz kararlı yineleme |

<!--en:50dcccbc-->
| **Jacobi doğrusallaştırması** | $\dot{\boldsymbol{\delta}} = \mathbf{J}(\mathbf{x}^\star)\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$ | Sabit noktaları sınıflandırır (gradyan akışlarında minimumlar ve eyerler) |
