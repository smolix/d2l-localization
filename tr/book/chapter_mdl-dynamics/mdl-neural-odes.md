<!--en:3ec0ae36-->
# Sinirsel ODE'ler, Eşlenik Durum Yöntemi ve Sürekli Akışlar

<!--en:61c098a0-->
Bir artık blok girdisine bir düzeltme ekler; Euler yönteminin (:numref:`sec_mdl-euler-runge-kutta`) bir adımı da tam olarak bunu yapar. Bir artık ağ (:numref:`sec_resnet`) bir diferansiyel denklemin sayısal çözümü olarak okunabiliyorsa, doğrudan denklemin kendisini model olarak almaktan ne kazanırız ve bunun bedeli nedir?

<!--en:280e6a9e-->
Üretici modelleme bu soruya güçlü bir yanıt verir. Maksimum olabilirlik tahmini, modelin ürettiği çıktının olasılık yoğunluğunu gerektirir. Normalleştirici akış tersinir bir ağdır; böylece söz konusu yoğunluk değişken değiştirme formülünden elde edilir. Ne var ki bu formül, her örnekte ağın Jacobi matrisinin determinantını ister ve bu matris $32\times32$ piksellik renkli bir görüntü için $3072$ satıra sahiptir. Sürekli zamanda ise determinant bir ize dönüşür ve bu iz tek bir geri geçişle tahmin edilebilir.

<!--en:e28a9e26-->
Bir *sinirsel ODE* :cite:`Chen.Rubanova.Bettencourt.ea.2018` doğrudan denklemin kendisini model olarak alır: vektör alanı bir sinir ağı olan ve son andaki çözümü çıktıyı veren $\dot{\mathbf{x}}=\mathbf{f}_{\boldsymbol\theta}(\mathbf{x},t)$ diferansiyel denklemi. Bu modeli eğitmek de yoğunluğunu hesaplamak da durumun yanında birer denklem daha entegre etmeye indirgenir. Eğitim için bu ek denklem, optimal kontrol kuramının bir yörüngenin maliyetinin kontrol girdileriyle nasıl değiştiğini sormak üzere 1950'lerde geliştirdiği *eşlenik* (adjoint) denklemdir :cite:`Pontryagin.Boltyanskii.Gamkrelidze.ea.1962`. Yoğunluk içinse Jacobi matrisinin izinin integralidir.

<!--en:7323cb06-->
Üst üste dizilmiş artık bloklarla karşılaştırıldığında model tersinir bir gönderim, artık model tanımının parçası olmayan bir adım sayısı, ara aktivasyonları saklamaya gerek duymayan bir gradyan ve hesaplanabilir bir yoğunluk kazanır. Ancak her kazancın bir pürüzü vardır ve bu bölüm dördünü de nicel olarak ölçer: doğru üzerindeki bir akış iki noktanın yerini değiştiremez, eğitilmiş bir alan kendi çözücüsüne bağımlı kalır, durumları saklamadan hesaplanan gradyan sapar ve ucuz iz tahmini gürültülüdür.

<!--en:039fa3d0-->
Böyle bir modeli bir çözücü üzerinden eğitecek, eşlenik denklemlerini türetecek ve akış boyunca bir olasılık yoğunluğunu izleyeceğiz. Akılda tutulması gereken temel sonuçlar eşlenik denklemleri ile difüzyon modellerinin olabilirlik hesaplarının dayandığı :eqref:`eq_mdl-ode-instant-cov` ile verilen iz kuralıdır; yalnızca ikincisiyle ilgilenen okur doğrudan :numref:`sec_mdl-continuous-normalizing-flows` ile başlayabilir. Bellek ve sapma üzerine olan alt bölüme ilerideki hiçbir konu dayanmaz.

<!--en:a4c4b28f-->
Aşağıdaki kod hücreleri :numref:`sec_mdl-euler-runge-kutta` içindeki Euler ve RK4 adımları üzerinden eğitim yapar: `solve` döngüsü $T/N$ büyüklüğünde $N$ adım atar ve negatif bir $T$ değeri alanı zamanda geriye doğru çalıştırır. Daha aşağıda yer alan eşlenik doğrulaması ise :numref:`sec_mdl-odes-solvers` içindeki $\mathbf A$ sarmalını, $\mathbf{x}_0$ başlangıç noktasını ve $e^{\mathbf Cs}=\mathbf Ve^{\boldsymbol\Lambda s}\mathbf V^{-1}$ matris üstelini kullanır.

<!--en:004b65b2-->
## Sinirsel ODE'ler

<!--en:94a4b39f-->
Bir sinirsel ODE, derinliği zamana dönüştürüldüğünde bir artık ağın aldığı biçimdir.

<!--en:206b61be-->
### Artık Bloklardan Sürekli Modele

<!--en:fcc08f69-->
Bir artık bloğu :cite:`He.Zhang.Ren.ea.2016`, $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},t)$ diferansiyel denkleminin ileri Euler adımıyla yan yana koyalım:

<!--en:dc80332b-->
$h=1$ ve $\mathbf{f}(\cdot,t_l)=\mathbf{f}_{\boldsymbol\theta_l}$ seçildiğinde iki güncelleme bire bir aynı formüldür. Dolayısıyla blokları farklı ağırlıklara sahip bir ResNet, katman zamanlarında örneklenen ve birim adımlı Euler yöntemiyle entegre edilen zamana bağlı bir vektör alanıdır (:numref:`fig_mdl-dyn-resnet-as-euler` tüm blokların tek bir alanı paylaştığı durumu çizer). Ufku kendi derinliğidir: on blok alanı $10$ zamanına kadar entegre eder.

<!--en:e3318bb5-->
![Sol: tek bir vektör alanını paylaşan ve her biri öğrenilen dalı birim atlama bağlantısına ekleyen üst üste dizilmiş artık bloklar. Sağ: aynı güncellemelerin aynı alanın tam akışı yanında $h=1$ büyüklüğünde ileri Euler adımları olarak okunuşu ve tam akıştan sapması.](../img/mdl-dyn-resnet-as-euler.svg)

<!--en:3fa3454f-->
Limiti almak için $T$ ufkunu sabitleyin, tüm zamanlar için tek bir $\boldsymbol\theta$ parametre vektörü tutun ve adımların küçülmesine izin verin. Katman diliyle söylersek ağ derinleşirken her katmanın yaptığı düzeltme küçülür. (Alan yine de $t$ zamanına bağlı olabilir: ağ $t$ değerini girdi olarak alır ve tek bir parametre vektörünün farklılaşan bloklara hizmet etmesi bu yolla sağlanır.) $t_n=nh$ anlarında $h=T/N$ büyüklüğünde $N$ adımla,

<!--en:8f3c7b5b-->
Yakınsama, :numref:`sec_mdl-euler-runge-kutta` içindeki Euler hata sınırından gelir: $\mathbf{x}$ değişkeninde Lipschitz olan düzgün bir alan için $N$ adım sonundaki Euler yinelemesi tam çözüme $O(h)$ mertebesinde yakındır. **sinirsel ODE** bu limit nesnesidir: çıktısı, $\mathbf{x}(0)=\mathbf{x}_0$ başlangıç koşulu altında $\dot{\mathbf{x}}=\mathbf{f}_{\boldsymbol\theta}(\mathbf{x},t)$ denkleminin $\mathbf{x}(T)$ çözümü olan model. Parametreler vektör alanını tanımlar. Çözücü (Euler, RK4 veya uyarlamalı bir yöntem) sonradan yapılan bir seçimdir; hesaplanan gönderimi, maliyetini ve hatasını değiştirir ama modelin kendisini değiştirmez.

<!--en:78e1b1f8-->
Tam gönderim ile sayısal olarak hesaplanan gönderim yalnızca doğruluk bakımından değil nitelik bakımından da ayrışabilir. $\dot{x}=-x$ alanı her $t$ için $\mathbb{R}$ üzerinde bire bir örten bir dönüşüm olan $\Phi_t(x)=e^{-t}x$ tam akışına sahiptir. Oysa $h=1$ büyüklüğünde tek bir Euler adımı $x+1\cdot(-x)=0$ hesaplar ve her girdiyi sıfıra götürür. Buna karşılık tam gönderim, alan $t$ değişkeninde sürekli ve $\mathbf{x}$ değişkeninde küresel Lipschitz olduğu sürece bire bir örten bir dönüşümdür: alanı $\mathbf{x}(T)$ noktasından geriye doğru çalıştırmak yine tam olarak tek çözümlü bir başlangıç değer problemidir ve bu çözüm başlangıç noktasına geri döner (:numref:`sec_mdl-ode-existence-uniqueness`).

<!--en:8d4b2254-->
### Doğru Üzerinde Sıranın Korunması

<!--en:d41344bf-->
Tersinirlik önemli bir kazançtır ama aynı zamanda bir kısıttır. Bir sinirsel ODE en az içinden çıktığı artık blok dizisi kadar ifade gücüne sahip midir? Gerçel doğru üzerinde değildir ve bunun nedenini tek bir çizim açıkça gösterir. $(t,x)$ düzleminde Lipschitz bir alanın yörüngeleri asla kesişmez. $-1$ ile $1$ noktalarının yerini değiştiren iki yörüngenin ise yolda karşılaşması gerekir (:numref:`fig_mdl-dyn-flow-order` içindeki (a) paneli).

<!--en:1e2e2419-->
![(a) Doğru üzerinde Lipschitz bir alanın yörüngeleri asla kesişmez (burada $\dot x=-x$); bu yüzden $T$ anındaki gönderim sırayı korur ve $-1$ ile $1$ noktalarının yerini değiştiren kesikli çiftin tek bir noktadan geçen iki çözüme ihtiyacı olurdu. (b) $f(x)=-2x$ seçilen $x+f(x)$ artık adımı noktaların yerini tek adımda değiştirir: bu bir akış değil, $hL=2$ olan bir Euler adımıdır. (c) Fazladan tek bir boyut engeli ortadan kaldırır: $\pi$ açılı dönme, $(x,0)$ noktasını birbirine değmeden geçen yarım çemberler boyunca $(-x,0)$ noktasına taşır (renkler (b) panelindeki gibidir).](../img/mdl-dyn-flow-order.svg)

<!--en:44369b70-->
**Önerme ($\mathbb{R}$ üzerindeki akışlar sırayı korur).** *$f(x,t)$ fonksiyonu $t$ değişkeninde sürekli ve $x$ değişkeninde küresel Lipschitz olsun; $0$ anında $x$ noktasından başlayan çözümün $t$ anındaki değerini $\Phi_t(x)$ ile gösterelim. Bu durumda her $T>0$ için $\Phi_T$ gönderimi kesin artandır.*

<!--en:5f08ee53-->
**İspat.** $x<y$ olsun ve $\Phi_T(x)\ge\Phi_T(y)$ olduğunu varsayalım. $g(t)=\Phi_t(y)-\Phi_t(x)$ fonksiyonu süreklidir, $g(0)>0$ ve $g(T)\le0$ sağlar; dolayısıyla ara değer teoremine göre bir $s\in(0,T]$ için $g(s)=0$ olur, yani iki yörünge $s$ anında bir $z$ noktasında buluşur. Şimdi zamanı $s$ anından geriye doğru çalıştıralım. Ters çevrilmiş $\tau\mapsto\Phi_{s-\tau}(x)$ ve $\tau\mapsto\Phi_{s-\tau}(y)$ yörüngelerinin her ikisi de alanı yine Lipschitz olan aynı $\dot{w}=-f(w,s-\tau)$, $w(0)=z$ başlangıç değer problemini çözer. Picard-Lindelöf teoremine göre bu problemin tek bir çözümü vardır; dolayısıyla ters çevrilmiş iki yörünge çakışır ve $\tau=s$ anında $x=y$ çıkar. Bu ise bir çelişkidir. $\blacksquare$

<!--en:566fb035-->
İspat tek bir fikre dayanır: buluşma anından geriye doğru teklik teoremini uygulamak. Bunun doğal sonucu olarak $\mathbb{R}$ üzerindeki hiçbir sinirsel ODE $x\mapsto-x$ gönderimini gerçekleştiremez; çünkü bu gönderim $-1$ değerini $1$ değerine ve $1$ değerini $-1$ değerine götürerek aralarındaki sırayı tersine çevirir.

<!--en:b5c7fc25-->
Oysa $f(x)=-2x$ seçilen $x+f(x)$ artık bloğu bunu tek adımda gerçekleştirir (:numref:`fig_mdl-dyn-flow-order` içindeki (b) paneli). Söz konusu blok, tam akışı $e^{-2t}x$ olup sırayı hiçbir zaman tersine çevirmeyen $\dot{x}=-2x$ denkleminin $h=1$ büyüklüğündeki Euler adımıdır. Bu iki olgu birbiriyle çelişmez; çünkü Lipschitz sabiti $L$ olan bir alanın $x+hf(x)$ biçimindeki tek bir Euler adımının artan olması $hL<1$ koşulu altında güvence altındadır: $x>y$ için,

<!--en:9e0d45eb-->
ifadesi $hL<1$ iken pozitiftir. Burada $hL=2$ olduğundan adım sırayı tersine çevirebilir. Sonlu bir adım bir akış değildir ve önerme onu kısıtlamaz.

<!--en:7765bd2c-->
Fazladan tek bir boyut bu engeli ortadan kaldırır. :numref:`sec_mdl-odes-solvers` içindeki $\mathbf K=\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ matrisli $\dot{\mathbf{x}}=\mathbf K\mathbf{x}$ dönme alanı, düzlemi $s$ açısı kadar döndüren $e^{s\mathbf K}=\cos s\,\mathbf{I}+\sin s\,\mathbf K$ akışına sahiptir. $\dot{\mathbf{x}}=\pi \mathbf K\mathbf{x}$ biçiminde $\pi$ kat hızlı çalıştırıldığında birim zaman gönderimi şöyle olur:

<!--en:ebcc7ca2-->
Bu akış $(x,0)$ noktasını yarım çemberler boyunca $(-x,0)$ noktasına taşır ve yörüngeler düzlemde birbirine değmeden yan yana geçer (:numref:`fig_mdl-dyn-flow-order` içindeki (c) paneli). Bu yolla boyut eklemeye *boyut artırma* (augmentation) denir :cite:`Dupont.Doucet.Teh.2019`: $x$ girdisi $(x,0)$ olarak gömülür, akış düzlemde çalıştırılır ve sonunda ilk koordinat okunur. Akış uzayın sürekli bir yeniden düzenlenmesidir ve tek bir doğru üzerinde iki noktanın birbirinin yanından geçebileceği yer yoktur.

<!--en:e1d42208-->
### Çözücü Üzerinden Eğitim

<!--en:d63fc094-->
Bir sinirsel ODE'nin ileri geçişi $N$ çözücü adımından oluşan bir döngüdür. Modeli eğitmenin en doğrudan yolu *önce ayrıklaştırıp sonra türev almaktır*: çözücüyü hesaplama çizgesine yazın, $\mathbf{x}_N$ üzerinde kaybı hesaplayın ve açılmış adımlar boyunca geri yayılım yapın. Çözücü olarak Euler seçildiğinde program tek bir ağırlık kümesini paylaşan $N$ bloklu bir ResNet olduğundan sıradan otomatik türev alma onu doğrudan eğitir.

<!--en:47a782d9-->
Bunu bilerek kolay seçilmiş bir görevde deneyelim: birim çember üzerindeki $64$ noktayı, merkezi $(1.5,0)$ ve yarı eksenleri $1.2$ ile $0.4$ olan elips üzerindeki karşılık gelen noktalara, yani bir esnetme ve öteleme dönüşümüne taşıyalım. Uygun bir $\mathbf{c}$ için $\dot{\mathbf{x}}=\mathrm{diag}(\ln1.2,\ln0.4)\,\mathbf{x}+\mathbf{c}$ afin alanının tam akışı bunu hatasız yapar; dolayısıyla karşılaşacağımız hiçbir hata çözüm yokluğundan kaynaklanmayacaktır. Eğitilen vektör alanı yüksek doğrulukla entegre edildiğinde de hedeflere ulaşacak mıdır, yoksa yalnızca eğitildiği on adımla mı çalışır? İlk durumda eğitim gerçek bir akış bulmuş, ikincisinde ise yalnızca on adımlık bir program öğrenmiştir.

<!--en:659806cd-->
Vektör alanı $32$ adet tanh biriminden oluşan tek bir gizli katmana sahiptir, kayıp fonksiyonu uç noktalardaki ortalama karesel hatadır ve Adam (:numref:`sec_mdl-adaptive-stochastic-methods`) $0$ ile $400$ arasındaki tam yığın yinelemelerini $0.05$ öğrenme oranıyla (son yüz yinelemede $0.005$ düzeyine düşürülerek) çalıştırır. Aynı başlangıç ağırlıklarından iki kez eğitim yapıyoruz: bir kez $h=0.1$ büyüklüğünde $N=10$ Euler adımı üzerinden, bir kez de alanı adım başına dört kez değerlendiren on RK4 adımı üzerinden.

<!--en:09607c16-->
Kaynak çember `X0_ring`, hedef elips `X1_ring` ve ortak ilkleme tohumu `seed` sabit tutularak `train`, `solvers` içindeki her çözücü için `solve(step, net, X, 1.0, 10)` çağrısının 10 adımı boyunca geri yayılım yaparak iki katmanlı `tanh` vektör alanı `net` ağını eğitir:

<!--en:8ad0ddf1-->
Her iki kayıp da bir mertebesinden $10^{-5}$ değerinin altına iner. Eğitildikleri kayıp üzerinden değerlendirildiklerinde iki vektör alanı eşit derecede başarılıdır.

<!--en:11fc4897-->
Bunu iki sınama izler. İlki sorumuzu doğrudan sorar: eğitilen her alanı kendi çözücüsüyle $N=100$ ve $N=1000$ adımda (baştan sona $Nh=1$ kalarak) entegre edin. $N$ büyüdükçe hesaplanan gönderim alanın tam birim zaman akışına yaklaşır. Hücreyi çalıştırmadan önce bunun iki uç nokta hatasına ne yapacağını tahmin edin. İkinci sınama ise listemizdeki ilk kazanç olan tersinirlikle ilgilidir. Euler ile eğitilmiş alanı $N$ adım ileri, ardından $N$ adım geri götürün ve gidiş-dönüş yolculuğunun başladığı yerden ne kadar uzağa düştüğünü ölçün. Tam bir akış her noktayı başlangıç konumuna geri döndürürdü.

<!--en:0f72bf5b-->
Önce son sütundaki gidiş-dönüş hatasına bakalım. Yolculuk başlangıç noktasını $N=10$ için yaklaşık $0.055$, $N=100$ için $0.0055$ ve $N=1000$ için $0.00055$ kadar ıskalar; yani adım sayısı on katına çıktıkça hata onda birine düşer. Bir ileri ve bir geri Euler adımından oluşan her çift $h^2$ mertebesinde bir artık bırakır ve bunların $N$ tanesi toplanarak Euler yönteminin mertebesi olan $O(h)$ hatasını verir. Alanı geriye doğru çalıştırmak tam akışı geri alır; Euler programını ise ancak $h\to0$ limitinde geri alır. $hL<1$ koşulunu sağlayan bir Euler programının her adımı bire bir örten bir dönüşüm olduğundan tersi gerçekten vardır (Alıştırma :exref:`ex_mdl-odes-solvers-residual-logdet`). Ancak bu ters gönderim $-h$ adımlı açık Euler adımlarından değil örtük adımlardan oluşur.

<!--en:6114031a-->
Şimdi uç nokta hatalarına geçelim. Eğitimdeki adım sayısında her iki alan da hedeflerine binde birkaç birimlik hata içinde ulaşır. Şaşırtıcı biçimde daha ince adımlar Euler ile eğitilmiş alanı kötüleştirir: hatası yaklaşık $0.02$ değerine *yükselir* ve ardından değişmeyi bırakır. Eğitim on adımlık programa uyum sağlamıştır. O alanın $N=1000$ ile yaklaşıklanan tam birim zaman akışı ise hedeflerden $0.02$ uzağa, yani elipsin uzun yarı ekseninin $2\%$ değerinin altına düşer: alan, on adımlık programına eşit değil ona yakın bir akış tanımlar.

<!--en:83c02613-->
RK4 ile eğitilmiş alan on, yüz ve bin adımda aynı hatayı yazdırır. On RK4 adımı bu kadar düzgün bir alanın akışını zaten gösterilen basamaklara kadar tam hesapladığından programa uyum sağlamak doğrudan akışa uyum sağlamıştır ve eğitim sonrasında adım sayısı serbesttir. Kaba bir çözücü üzerinden eğitilen alan bir program, hassas bir çözücü üzerinden eğitilen alan ise bir akıştır.

<!--en:373f1702-->
Ne var ki bu doğruluğun her eğitim yinelemesinde sağlanması gerekir. RK4 üzerinden eğitim alanı yineleme başına kırk kez değerlendirir ve kırk değerlendirmenin tamamı boyunca geri yayılım yapar; Euler üzerinden eğitim ise bunu on kez yapar. Yüz Euler adımı ya da ikinci mertebeden bir çözücü yalnızca bu sayıyı değiştirir. Alternatif yol, çözücüyü eğitim döngüsünden tamamen çıkarmaktır: örnek başına tek bir alan değerlendirmesiyle alanı kapalı biçimde bilinen hedefler üzerine regresyonla oturtun ki en baştan itibaren öğrenilen şey doğrudan bir akış olsun. :numref:`sec_mdl-score-matching-diffusion-flow` ve :numref:`sec_mdl-flow-matching-transport` kendi vektör alanlarını tam olarak bu yolla öğrenir.

<!--en:6a8a6f37-->
## Eşlenik Durum Yöntemi

<!--en:2d0e6275-->
Eğitim bize on adımlık programın gradyanını verdi ve program ile akışın birbirinden farklı gönderimler olduğu ortaya çıktı. Peki gradyanları da farklı mıdır? Üstelik hiçbir sonlu program akışı tam hesaplayamıyorken akışın gradyanı nasıl hesaplanabilir?

<!--en:b0560b32-->
Ters mod türev almanın zaten barındırdığı bir fikirle bu gradyan hesaplanabilir. Ters mod, kaybın bir katmanın aktivasyonlarına göre türevini katmandan katmana geriye taşır; :numref:`subsec_mdl-backpropagation` buna bir düğümün eşleniği adını vermişti. Eşlenik durum yöntemi her an için bir $\mathbf{x}(t)$ düğümü tanımlayarak aynı büyüklüğü zamanda geriye taşır. Merkezdeki nesne, kaybın $t$ anındaki duruma göre gradyanı olan $\mathbf{a}(t)=\partial\mathcal{L}/\partial\mathbf{x}(t)$ *eşlenik durumudur* ve bu büyüklüğün kendine ait doğrusal bir diferansiyel denkleme uyduğu görülür.

<!--en:ca9aa749-->
### Skaler Durum

<!--en:9f081418-->
Genel ifadeye geçmeden önce her büyüklüğün kapalı biçime sahip olduğu tek bir örneği sonuna kadar çözelim. $x(0)=x_0$ başlangıç koşulu ve uç noktadaki $\mathcal{L}=\tfrac12x(T)^2$ kaybıyla $\dot{x}=\theta x$ denklemini ele alalım. Doğrudan hesapla $x(T)=e^{\theta T}x_0$ olduğundan $\partial x(T)/\partial\theta=T\,x(T)$ bulunur ve

<!--en:58badf27-->
$\theta=T=x_0=1$ değerleri için bu sonuç $e^2=7.389$ olur.

<!--en:ee57688a-->
Eşlenik yaklaşımı aynı sayıya başka bir yoldan ulaşır. $t$ anında duruma uygulanan küçük bir $\delta$ dürtüsü $T$ anına kadar $e^{\theta(T-t)}\delta$ büyüklüğüne erişir ve kaybı $x(T)\,e^{\theta(T-t)}\delta$ kadar değiştirir; dolayısıyla $a(t)=e^{\theta(T-t)}x(T)$ olur. Bu eşlenik, $\ell(x)=\tfrac12x^2$ kaybının $x(T)$ noktasındaki türevi olan $a(T)=x(T)$ son değerinden geriye doğru $\dot{a}=-\theta a$ diferansiyel denklemini çözer. Parametredeki bir $\delta\theta$ değişimi, $\partial f/\partial\theta=x$ olduğundan her anda hızı $x(t)\,\delta\theta$ kadar değiştirir ve eşlenik bu dürtülerin her birini kayıptaki karşılık gelen değişime çevirir. Zaman üzerinden toplandığında,

<!--en:15085c72-->
İntegral altındaki ifade sabittir: ileri okunduğunda $x$ büyür, $a$ aynı çarpanla küçülür ve çarpımları $x(T)^2$ değerinde sabit kalır (:numref:`fig_mdl-dyn-adjoint-timeline`). Gradyan bu doğrunun altındaki alandır.

<!--en:655bfd40-->
![$\theta=1$, $x_0=1$, $T=1$ değerlerinde $\dot x=\theta x$ için skaler eşlenik: durum ileriye doğru büyür, eşlenik $a(1)=x(1)$ kayıp gradyanından geriye doğru entegre edilir ve çarpımları sabittir; parametre gradyanı taralı alan olan $Tx(T)^2=e^2$ değeridir.](../img/mdl-dyn-adjoint-timeline.svg)

<!--en:e26f1e92-->
### Eşlenik Denklemler

<!--en:dfed7c73-->
Genel durum da skaler durumun kalıbını korur: kaybın gradyanından geriye doğru akan bir eşlenik ve eşleniği $\partial\mathbf{f}/\partial\boldsymbol\theta$ ile çarpıp entegre eden bir parametre gradyanı.

<!--en:baa5bc0e-->
**Önerme (eşlenik denklemleri).** *$\mathbf{f}$ fonksiyonu $\mathbf{x}$ ve $\boldsymbol\theta$ değişkenlerinde sürekli türevlenebilir olsun, $\mathbf{x}(t)$ sabit bir $\mathbf{x}(0)$ başlangıcından $[0,T]$ aralığında $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},\boldsymbol\theta,t)$ denklemini (parametreleri açık bir argüman olarak yazılmış $\mathbf{f}_{\boldsymbol\theta}$ alanını) çözsün ve türevlenebilir bir $\ell$ için $\mathcal{L}=\ell(\mathbf{x}(T))$ olsun. Bu durumda eşlenik durumu,*

<!--en:edd4527b-->
*biçiminde $T$ anından geriye doğru entegre edilen doğrusal ODE'yi sağlar ve parametre gradyanı,*

<!--en:be73ad5f-->
*integralidir; her iki kısmi türev de $(\mathbf{x}(t),\boldsymbol\theta,t)$ yörüngesi boyunca değerlendirilir* :cite:`Chen.Rubanova.Bettencourt.ea.2018`.

<!--en:a7705efa-->
**İspat (varyasyonel).** Parametreleri sonsuz küçük bir $\delta\boldsymbol\theta$ kadar sarsalım. $\mathbf{f}$ fonksiyonu $C^1$ sınıfında olduğundan çözüm $\boldsymbol\theta$ değişkenine göre türevlenebilirdir ve yörüngenin birinci mertebeden $\delta\mathbf{x}(t)$ sarsıntısı dinamiğin *doğrusallaştırmasına* uyar (ODE'nin $\boldsymbol\theta$ değişkenine göre türevini alıp zincir kuralını uygulayın):

<!--en:f85d4ed7-->
$\mathbf{a}(t)$ durumunu :eqref:`eq_mdl-ode-adjoint` ile verilen geri ODE üzerinden tanımlayın ve $\mathbf{a}^\top\delta\mathbf{x}$ eşleşmesinin türevini alın:

<!--en:e1f11d93-->
Durum bağlaşım terimleri birbirini götürür; zaten eşlenik ODE'si tam olarak bunların sadeleşmesi için böyle tanımlanmıştır. Sol uçtaki $\delta\mathbf{x}(0)=\mathbf{0}$ koşulunu kullanarak $0$ ile $T$ arasında integral alın:

<!--en:261acfaf-->
Sol taraf kaybın birinci mertebeden değişimi olan $\nabla\ell(\mathbf{x}(T))^\top\delta\mathbf{x}(T)=\delta\mathcal{L}$ değeridir; sağ taraf ise katsayısı :eqref:`eq_mdl-ode-adjoint-grad` ile verilen ifadeye eşit olmak üzere $\delta\boldsymbol\theta$ değişkeninde doğrusaldır. Geriye $\mathbf{a}$ vektörünün eşlenik durumu olduğunu göstermek kalır. Aynı argümanı $\delta\boldsymbol\theta=\mathbf{0}$ ve $s$ anında enjekte edilen bir $\delta\mathbf{x}(s)$ dürtüsüyle çalıştırın: $\mathbf{a}^\top\delta\mathbf{x}$ eşleşmesi $[s,T]$ üzerinde sabit kalır, dolayısıyla $\delta\mathcal{L}=\mathbf{a}(T)^\top\delta\mathbf{x}(T)=\mathbf{a}(s)^\top\delta\mathbf{x}(s)$ olur ve :eqref:`eq_mdl-ode-adjoint` ifadesinin çözümü $\partial\mathcal{L}/\partial\mathbf{x}(s)$ değerini verir. $\blacksquare$

<!--en:bae1c200-->
Geri ODE, matrisi devrik Jacobi matrisi olmak üzere $\mathbf{a}$ değişkeninde doğrusaldır. Her adımı, $\mathbf{f}$ üzerinden tek bir ters mod geçişi gerektiren bir vektör-Jacobi çarpımını, yani $\mathbf{a}^\top\partial\mathbf{f}/\partial\mathbf{x}$ ifadesini hesaplar (:numref:`sec_mdl-matrix-calculus-autodiff`). Aynı geçiş, parametre sayısı ne kadar çok olursa olsun parametre gradyanının integral altındaki ifadesi olan $(\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a}$ çarpımını da döndürür. (ReLU alanı yalnızca parçalı $C^1$ olduğundan önerme onu kapsamaz; gerçi otomatik türev alma açılmış çözücünün türevini yine parça parça alır. Tanh veya GELU gibi düzgün aktivasyonlar hipotezi sağlar.)

<!--en:5556e8f7-->
### Ayrık Eşlenik Olarak Geri Yayılım

<!--en:1b4ded32-->
Artık Euler programı boyunca yapılan geri yayılımı eşlenik ODE'siyle satır satır yan yana koyabiliriz. Formülleri kısa tutmak için alanın otonom olduğunu varsayalım ve Jacobi matrisini $\mathbf J=\partial\mathbf{f}/\partial\mathbf{x}$ ile gösterelim. $\mathbf{a}_n=\partial\mathcal{L}/\partial\mathbf{x}_n$ tanımıyla $\mathbf{x}_{n+1}=\mathbf{x}_n+h\,\mathbf{f}(\mathbf{x}_n,\boldsymbol\theta)$ programının zincir kuralıyla türevini alın. Tek bir adımın Jacobi matrisi $\mathbf{I}+h\mathbf J(\mathbf{x}_n)$ olduğundan,

<!--en:1bcdbd46-->
Bunu :eqref:`eq_mdl-ode-adjoint` ile verilen eşlenik ODE'sinin $t_{n+1}$ anından $t_n$ anına geriye doğru atılan bir açık Euler adımıyla karşılaştırın:

<!--en:cca13e9b-->
İki güncelleme yalnızca Jacobi matrisinin nerede değerlendirildiğinde ayrılır: ileri adımın başındaki $\mathbf{x}_n$ noktasında ya da sonundaki $\mathbf{x}_{n+1}$ noktasında. :eqref:`eq_mdl-ode-discrete-adjoint` içindeki toplam, :eqref:`eq_mdl-ode-adjoint-grad` ile verilen integral için bir dikdörtgen kuralıdır. Dolayısıyla bir çözücü boyunca geri yayılım yapmak bir *ayrık eşlenik*, çözücüyü eşlenik ODE'sine uygulamak ise ayrıklaştırılmış *sürekli eşlenik* yöntemidir. Literatür bu iki yolu, eğitim çalıştırmamızdaki "önce ayrıklaştır, sonra türev al" yaklaşımı olan önce-ayrıklaştır-sonra-optimize-et ile önce-optimize-et-sonra-ayrıklaştır olarak adlandırır :cite:`Kidger.2022`. İlki programın tam gradyanını verir, ikincisi akışın gradyanına yaklaşıklık yapar ve Euler için iki gradyan $h$ cinsinden birinci mertebede ayrılır. Bu alt bölümdeki her şey içinde akılda tutulması gereken temel yargı budur.

<!--en:e8df48fa-->
Skaler örnek her iki gradyanı aynı anda gösterir. $\dot{x}=\theta x$ için Euler programı $x_N=(1+h\theta)^Nx_0$ olduğundan $\partial x_N/\partial\theta=Nh(1+h\theta)^{N-1}x_0=T\,x_N/(1+h\theta)$ olur ve ayrık eşlenik $\partial\mathcal{L}/\partial\theta=T\,x_N^2/(1+h\theta)$ değerini verir. $\theta=T=x_0=1$ için bu değer tam $e^2=7.389$ karşısında $N=10$ için $6.116$, $N=100$ için $7.244$ ve $N=1000$ için $7.374$ çıkar. Aradaki $1.27$, $0.145$ ve $0.0148$ farkları $N$ her on katına çıktığında onda birine iner.

<!--en:1a36c9c6-->
:numref:`sec_mdl-odes-solvers` içindeki $\mathbf A=\left(\begin{smallmatrix}-0.5&-1\\1&-0.5\end{smallmatrix}\right)$ matrisli $\dot{\mathbf{x}}=\mathbf A\mathbf{x}$ sarmal alanı, her bileşeni kapalı biçimde bilinen aynı doğrulamayı iki boyutta sunar. Doğrusal bir alanda Jacobi matrisi her noktada $\mathbf A$ olduğundan yukarıda sergilenen iki yineleme bire bir aynıdır. Ölçülmesi gereken tek şey, durumların, eşleniğin ve toplamın tamamı Euler ile hesaplandığında ikisinin de tam akış karşısında yaptığı hatadır.

<!--en:d975588e-->
$\boldsymbol\theta$ parametrelerini $\mathbf A$ matrisinin elemanları, kaybı da $\mathcal{L}=\tfrac12\|\mathbf{x}(T)\|^2$ olarak alın. Yörünge $e^{\mathbf At}\mathbf{x}_0$, eşlenik $\mathbf{a}(t)=e^{\mathbf A^\top(T-t)}\mathbf{x}(T)$ ($\dot{\mathbf{a}}=-\mathbf A^\top\mathbf{a}$ denkleminin çözümü) olur ve $\partial\mathbf{f}/\partial A_{ij}=x_j\mathbf{e}_i$ olduğundan :eqref:`eq_mdl-ode-adjoint-grad` ile verilen gradyan $\partial\mathcal{L}/\partial \mathbf A=\int_0^T\mathbf{a}(t)\,\mathbf{x}(t)^\top dt$ biçimini alır.

<!--en:6bc091a1-->
Kod hücresi $T=2$ için :eqref:`eq_mdl-ode-discrete-adjoint` ile verilen geri taramayı elle yazar. Çıktının ilk satırı bu taramayı $N=1000$ adımda aynı programın merkezi sonlu farklarıyla sınar; bu bize yalnızca taramanın doğru kodlandığını söyler. Asıl önemli olan mesafe, tam akışın gradyanına olan uzaklıktır. Hücre bunun için matris üstelinden gelen $\mathbf{a}$ ve $\mathbf{x}$ ile sürekli eşlenik integralini $2000$ alt aralık üzerinde yamuk kuralıyla hesaplar ve üç farklı adım sayısında ayrık eşlenik ile karşılaştırır.

<!--en:5288d26e-->
Geri tarama, sonlu farkların kendi doğruluk sınırı olan yaklaşık $10^{-10}$ düzeyine kadar sonlu farklarla örtüşür. Akışın gradyanına olan farkı ise skaler durumda olduğu gibi $N$ her on katına çıktığında onda birine düşerek $2.9\times10^{-2}$ değerinden $2.8\times10^{-3}$ ve $2.8\times10^{-4}$ değerlerine geriler.

<!--en:96b45bd4-->
### Bellek ve Sapma

<!--en:1ae882e5-->
Eşlenik ODE'si her geri adımda $\mathbf{x}(t)$ durumuna ihtiyaç duyar; çünkü Jacobi matrisi o noktada değerlendirilir. Bunu sağlamanın iki yolu vardır: geri yayılımın yaptığı gibi ileri durumları saklamak ($N$ ile orantılı bellek harcar) ya da adım başına bir ek alan değerlendirmesi karşılığında belleği $N$ bakımından sabit tutarak $\dot{\mathbf{x}}=\mathbf{f}$ denklemini $\mathbf{x}(T)$ noktasından $\mathbf{a}$ ile birlikte geriye doğru yeniden entegre etmek. İkinci seçenek kulağa gerçek olamayacak kadar iyi gelir ve en küçük örnek nedenini hemen gösterir: bu yol hataları büyütür.

<!--en:3b047a94-->
$\lambda>0$ olmak üzere $\dot{x}=-\lambda x$ denklemi için geriye doğru integral alma $\dot{x}=+\lambda x$ denklemini çözer. Saklanan $x(T)$ değerindeki bir $\delta$ mutlak hatası bu yüzden $t=0$ anına varana dek $e^{\lambda T}\delta$ büyüklüğüne ulaşır.

<!--en:0549bb3b-->
Peki $\delta$ ne kadar büyüktür? İki modlu bir durum düşünün. Biri :numref:`sec_mdl-stiffness-implicit` içindeki katı örneğin hızlı oranı olan $\lambda=50$ hızıyla sönümlenirken diğeri neredeyse hiç kıpırdamasın. Hızlı mod bir köşegen boyunca uzansın ki her koordinat ondan bir pay taşısın. $T$ anına gelindiğinde hızlı mod tamamen sönmüş, saklanan koordinatlar bir büyüklüğünde kalmış ve çift hassasiyetli aritmetik her birini yaklaşık $10^{-16}$ düzeyinde yuvarlamıştır. Yuvarlama işlemi modları tanımaz: hatanın bir kısmı hızlı doğrultu üzerine düşer, yani $\delta\approx10^{-16}$ olur. Yeniden oluşturulan başlangıç noktası bu durumda $T=0.25$ için $2.7\times10^{-11}$, $T=0.5$ için $7\times10^{-6}$ ve $T=1$ için durumun kendisinden bile büyük olan $5\times10^{5}$ kadar sapar. Çift hassasiyet yaklaşık on altı ondalık basamak taşır; $e^{50}\approx5\times10^{21}$ çarpanı ise sahip olduğundan beş basamak daha fazladır. Alıştırma :exref:`ex_mdl-odes-solvers-backward-reconstruction` bu büyümeyi doğrudan ölçer.

<!--en:967a9b07-->
Özdeğerlerinin gerçel kısmı $-0.5$ olan sarmal için $T=2$ boyunca büyütme çarpanı yalnızca $e$ kadardır. İleri yönde güçlü biçimde daralan bir akış, geri yönde güçlü biçimde genişleyen bir akıştır; dolayısıyla durumu yeniden entegre etmek sapma pahasına bellek tasarrufu sağlar. Katı alanlar için *kontrol noktası alma* (:numref:`subsec_mdl-checkpointing`) çok daha sağlam bir tercihtir. Durumu yalnızca birkaç kontrol noktasında saklar ve aradaki durumları bir önceki kontrol noktasından ileriye doğru yeniden hesaplar; böylece hiçbir şey akışın tersine entegre edilmez. Her $\sqrt N$ adımda bir kontrol noktası konulduğunda geri tarama tek bir ek ileri geçiş bedeliyle yaklaşık $2\sqrt N$ durum, yani $N=1000$ için $1000$ yerine yalnızca $63$ durum tutar.

<!--en:8359a983-->
Böylece gradyana giden üç yol ortaya çıkar. Hangisini kullanmalıyız? Bellek kısıtlı olduğunda kontrol noktalarıyla birlikte çözücü boyunca geri yayılımı: bu yol fiilen çalıştırılan programın tam gradyanını döndürür. Sürekli eşlenik, bu gradyanın yakınsadığı hedeftir ve kuramsal akıl yürütmede kullanılacak formüldür. Durumu geriye doğru yeniden entegre etmek ise yalnızca katı olmayan alanlarda başvurulacak son çaredir.

<!--en:bf80cdb3-->
## Sürekli Normalleştirici Akışlar

<!--en:5216900a-->
Bir sinirsel ODE noktaları taşır. Maksimum olabilirlikle eğitilen bir üretici model ise ürettiği her çıktının ne kadar olası olduğunu da söylemek zorundadır; bu yüzden şimdi akış boyunca bir olasılık yoğunluğunu izleyeceğiz.

<!--en:aab8ecf9-->
### Akış Boyunca Yoğunluk

<!--en:d9b3f234-->
Örnekleri bir akıştan geçirmek o akışı bir üreticiye dönüştürür: basit bir $p_0$ yoğunluğundan $\mathbf{x}(0)$ çekin ve entegre edin. Böyle bir üreticiyi maksimum olabilirlikle eğitmek dışarı çıkan dağılımın yoğunluğunu gerektirir. *Normalleştirici akış* bu şekilde eğitilen tersinir bir ağdır ve yoğunluğu :numref:`sec_mdl-joint-distributions` içindeki değişken değiştirme formülünden bulunur: Jacobi matrisi $\mathbf J_{\mathbf{g}}$ olan tersinir ve türevlenebilir bir $\mathbf{g}$ gönderimi için,

<!--en:781ca0e0-->
Log-yoğunluk, $\mathbf{g}$ gönderiminin $\mathbf{x}$ yakınındaki hacmi esnetme çarpanının logaritması kadar azalır. Çok sayıda katmandan kurulan bir normalleştirici akış her katman ve her örnek için bir log-determinant ister. Genel bir determinant hesaplamak $O(d^3)$ işlem, yani $32\times32$ piksellik renkli bir görüntünün $d=3072$ boyutu için yaklaşık $2\times10^{10}$ işlem gerektirir. Ayrık akışlar bu nedenle katmanlarını determinantı köşegen çarpımı olan üçgensel Jacobi matrisleriyle ya da $\det(\mathbf{I}+\mathbf{u}\mathbf{v}^\top)=1+\mathbf{v}^\top\mathbf{u}$ gibi birim artı düşük kerteli Jacobi matrisleriyle sınırlar. Her iki determinant da $O(d)$ maliyetlidir.

<!--en:86f7c172-->
Sürekli zamanda formül büyük ölçüde sadeleşir. Tek boyutla başlayalım. $\mathbb{R}$ üzerindeki $\dot{x}=\theta x$ alanı, her aralığı $e^{\theta t}$ çarpanıyla esneten $\Phi_t(x)=e^{\theta t}x$ akışına sahiptir. Akışla taşınan yoğunluk bu esnetme çarpanına bölünür; dolayısıyla $\log p_t(x(t))=\log p_0(x_0)-\theta t$ ve $\tfrac{d}{dt}\log p_t(x(t))=-\theta$ olur. Buradaki $\theta$ sayısı alanın $1\times1$ boyutlu Jacobi matrisidir ve dolayısıyla aynı zamanda izidir.

<!--en:99fdb001-->
İki boyuttaki süregelen örneğimiz sarmaldır. $e^{\mathbf At}=e^{-t/2}e^{t\mathbf K}$ akışı bir dönmenin ardından $e^{-t/2}$ oranında bir küçülmedir (:numref:`sec_mdl-odes-solvers`). Bir disk, yarıçapı $e^{-t/2}$ ile çarpılmış bir diske taşınır; dolayısıyla alanı $e^{-t}$ ile çarpılır ve her yörünge boyunca yoğunluk $e^{t}$ çarpanıyla artar. Burada $\operatorname{tr}\mathbf A=-1$ olduğundan log-yoğunluğun değişim hızı yine eksi izdir. :numref:`fig_mdl-dyn-divergence-volume` bu durumu alanı koruyan ve alanı genişleten iki alanın yanında çizer: sarmalın $t=1.2$ anındaki en koyu diski, en açık diskin alanının $e^{-1.2}\approx0.30$ kadarına sahiptir.

<!--en:d39f283b-->
![Üç doğrusal alanın tam akışlarıyla taşınan bir örnek diskinin $t=0$, $0.6$ ve $1.2$ anlarındaki görünümü (daha koyu olan daha sonraki zamanı gösterir); noktalı çizgi merkezin izlediği yoldur. Bir yörünge boyunca yoğunluk $e^{-t\operatorname{tr}\mathbf A}$ çarpanıyla değişir: akışın daraldığı yerde yükselir (sol, sarmal), şekil değişse bile alanı koruyan eyer altında sabit kalır (orta panel) ve akışın genişlediği yerde düşer (sağ).](../img/mdl-dyn-divergence-volume.svg)

<!--en:a7f839ca-->
### Anlık Değişken Değiştirme

<!--en:70769ca4-->
Her iki örnek de doğrusaldı ve ikisinde de log-yoğunluk eksi iz hızıyla değişti. Genel durum determinantlar hakkında tek bir olguya ihtiyaç duyar: kısa bir adım boyunca akış haritası birim gönderime yakındır ve birime yakın bir matrisin determinantını onun izi belirler.

<!--en:ecf0cd39-->
**Lemma.** *Herhangi bir $\mathbf J$ kare matrisi için $\det(\mathbf{I}+h\mathbf J)=1+h\operatorname{tr}\mathbf J+O(h^2)$ eşitliği sağlanır.*

<!--en:53f0f366-->
**İspat.** Permütasyon formülü (:numref:`subsec_mdl-determinant-general`), determinantı tüm permütasyonlar üzerinden her satır ve her sütundan birer eleman içeren çarpımların işaretli toplamı olarak yazar. Birim dışındaki her permütasyon her biri $O(h)$ büyüklüğünde en az iki köşegen dışı eleman seçer ve bu yüzden $O(h^2)$ katkıda bulunur. Birim permütasyon ise $\prod_i(1+hJ_{ii})=1+h\sum_iJ_{ii}+O(h^2)$ katkısını verir. $\blacksquare$

<!--en:3e83488d-->
**Önerme (anlık değişken değiştirme).** *$\mathbf{f}$ fonksiyonu $(\mathbf{x},t)$ değişkenlerinde sürekli türevlenebilir ve $\mathbf{x}$ değişkeninde küresel Lipschitz olmak üzere $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},t)$ verilsin; böylece her $\Phi_t$ akış haritası, tersi de $C^1$ olan bire bir örten bir $C^1$ dönüşümü olur ($C^1$ bir alanın çözümü başlangıç değerine göre $C^1$ sınıfındadır :cite:`Hairer.Norsett.Wanner.1993` ve ters dönüşüm alanı geriye çalıştırır). Türevlenebilir pozitif bir $p_0$ yoğunluğu için $\mathbf{x}(0)\sim p_0$ olsun. Bu durumda $\mathbf{x}(t)$ durumunun $p_t$ yoğunluğu mevcuttur, pozitiftir ve her yörünge boyunca* :cite:`Chen.Rubanova.Bettencourt.ea.2018`

<!--en:9f2ca7b2-->
**İspat.** Yoğunluk, $\Phi_t$ dönüşümüne uygulanan :eqref:`eq_mdl-ode-discrete-cov` gereği mevcuttur; ayrıca $p_0$ pozitif ve türevlenebilir tersi olan bir gönderimin Jacobi matrisi tekil olmadığından pozitiftir. Kısa bir aralık boyunca akış $\Phi_{t\to t+h}(\mathbf{x})=\mathbf{x}+\int_t^{t+h}\mathbf{f}(\mathbf{x}(s),s)\,ds$ gönderimiyle ilerler. $\mathbf{x}$ değişkenine göre türev alındığında ve $\mathbf J$ matrisinin sürekliliği kullanıldığında, $\mathbf J=\partial\mathbf{f}/\partial\mathbf{x}$ ifadesi $(\mathbf{x}(t),t)$ noktasında değerlendirilmek ve $o(h)$ terimi $h$ büyüklüğünden daha hızlı sıfıra giden terimleri göstermek üzere Jacobi matrisi $\mathbf{I}+h\mathbf J+o(h)$ olur. Bu tek gönderime :eqref:`eq_mdl-ode-discrete-cov` ifadesini uygulayıp bu sarsıntıyı kaldırabilen Lemma ile açılım yapın: $h\mathbf J$ yerine $h\mathbf J+o(h)$ koymak determinantı yalnızca $o(h)$ kadar değiştirir. Küçük $h$ için determinant $1$ değerine yakın, dolayısıyla pozitif olduğundan mutlak değer kaldırılabilir:

<!--en:66f6e58c-->
burada $\log(1+u)=u+O(u^2)$ açılımı kullanılmıştır. $\log p_t(\mathbf{x}(t))$ terimini çıkarın, $h$ değerine bölün ve $h\to0$ limitine geçin. $\blacksquare$

<!--en:533ac7dd-->
Hipotezler göründüğünden daha hafiftir: yalnızca her akış haritasının düzgün, bire bir örten bir dönüşüm olmasını isterler; tanh gibi düzgün Lipschitz aktivasyonlara sahip bir alan bunu zaten sağlar. Önermenin özü, izi içeren o tek satırdır.

<!--en:2ebe0b4b-->
Jacobi matrisinin izi alanın $\nabla\cdot\mathbf{f}$ *diverjansıdır*, yani akışın hacmi yerel olarak genişletme hızıdır. Alanın örnekleri birbirinden uzaklaştırdığı ($\operatorname{tr}\mathbf J>0$) bölgelerde her yörünge boyunca log-yoğunluk düşer, sıkıştırdığı bölgelerde ise yükselir. :eqref:`eq_mdl-ode-instant-cov` ile verilen ifadeyi bir yörünge boyunca entegre etmek şu bağıntıyı verir:

<!--en:fb553e40-->
Ayrık bir akıştaki katman başına log-determinantlar toplamı artık izlerin bir integraline dönüşmüştür. $(\mathbf{x},\log p)$ çiftini herhangi bir ODE çözücüsüyle entegre ederek bunu hesaplayan modele **sürekli normalleştirici akış** (CNF) denir :cite:`Chen.Rubanova.Bettencourt.ea.2018`. Bu model $\mathbf{f}$ mimarisi üzerinde hiçbir kısıt gerektirmez. Verilen bir $\mathbf{x}(T)$ noktasının yoğunluğunu hesaplamak için alanı bu noktadan $\mathbf{x}(0)$ başlangıcına geriye doğru entegre edin, yol boyunca izi biriktirin ve orada $p_0$ değerini okuyun. Difüzyon modellerinin olabilirlikleri tam olarak bu yolla hesaplanır (:numref:`sec_diffusion-design-space`). Formüldeki hiçbir şey zamanın belirli bir yönünü kayırmaz: :numref:`sec_mdl-score-matching-diffusion-flow` ve :numref:`sec_mdl-flow-matching-transport` içindeki üreticiler gürültüyü son zamana, veriyi ise $t=0$ anına koyar ve aynı formül onlara da hizmet eder.

<!--en:f988200a-->
Doğrusal bir alan için iz integrali $t\operatorname{tr}\mathbf A$ olur ve $e^{\mathbf At}$ gönderimi için :eqref:`eq_mdl-ode-discrete-cov` ile karşılaştırılan :eqref:`eq_mdl-ode-cnf-likelihood` bağıntısı $\log\det e^{\mathbf At}=t\operatorname{tr}\mathbf A$ olduğunu söyler. Köşegenleştirilebilir bir $\mathbf A=\mathbf V\boldsymbol\Lambda \mathbf V^{-1}$ matrisi için aynı özdeşlik özdeğerlerden tek satırda da çıkar:

<!--en:8998433d-->
ve iki formülün karşılaştırılması bu özdeşliği her $\mathbf A$ matrisi için verir.

<!--en:df06a3de-->
Önerme her seferinde tek bir yörüngeyi izler. Tüm yoğunluk alanı için aynı anda ifade edildiğinde aynı yasa, :numref:`sec_mdl-fokker-planck-probability-flow` içinde gürültünün eklediği terimle birlikte türetilen akışkanlar mekaniğinin süreklilik denklemidir.

<!--en:0ca8b110-->
### İz İntegralinin Doğrulanması

<!--en:40874600-->
Doğrusal bir alan önerme için zayıf bir sınamadır; çünkü izi sabittir ve integral yalnızca $t\operatorname{tr}\mathbf A$ değerine eşittir. Doğrusal olmayan bir alan ise izi yol boyunca değiştiğinden gerçek bir sınamadır. Rastgele ağırlıklara ve $8$ gizli birime sahip düzlemsel $\mathbf{f}(\mathbf{x})=\mathbf W_2\tanh(\mathbf W_1\mathbf{x}+\mathbf{b}_1)$ alanını ele alalım. Jacobi matrisi ve izi açık biçimde yazılabilir:

<!--en:c12583f6-->
burada $\operatorname{tr}\big(\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1\big)=\operatorname{tr}\big(\mathrm{diag}(\mathbf{s})\,\mathbf W_1\mathbf W_2\big)$ döngüsel özelliği kullanılmıştır. Kod hücresi $(\mathbf{x},\int\operatorname{tr}\mathbf J\,dt)$ çiftini RK4 ile $T=1$ anına kadar entegre eder ve yolu saklar. Yol boyunca karşılaşılan en küçük ve en büyük iz değerlerini yazdırır, ardından integrali akış haritasının kendi merkezi sonlu farklarından hesaplanan $D\Phi_T$ Jacobi matrisine ait $\log|\det D\Phi_T|$ değeriyle karşılaştırır.

<!--en:2b35f98d-->
İz gerçekten de hareket eder: ilk satır yol boyunca taradığı aralığı verir. Bu aralığın ne kadar geniş olduğu çekilen ağırlıklara bağlıdır. Onda birlik ya da daha geniş bir değişim tipiktir ve bazı çekilişlerde aralık sıfırı içerir; yani akış yolun bir kesiminde alanı genişletirken başka bir kesiminde sıkıştırır. Buna rağmen integral ile log-determinant, çözücünün ve sonlu farkların doğruluk sınırı olan sekiz ya da daha fazla basamakta uyuşur. Önermedeki hiçbir adım doğrusallık kullanmamıştır.

<!--en:4394988b-->
### Hutchinson İz Tahmin Edicisi

<!--en:baad29a4-->
Yukarıdaki $\operatorname{tr}\mathbf J$ formülü tek katmanlı bir alanın özel yapısını kullandı. Genel bir ağda ise iz hesabı $\mathbf J$ matrisinin $d$ köşegen elemanını ister; bu da her koordinat için birer tane olmak üzere $d$ ters mod geçişine mal olur. İz formülü $O(d^3)$ maliyetli determinantı zaten $d$ geçişe indirmiştir. Rastgele bir izdüşüm ise bu $d$ geçişi tek bir geçişe indirir ve yansız ama gürültülü bir tahmin döndürür :cite:`Hutchinson.1989`.

<!--en:a6b9d35a-->
**Önerme (Hutchinson tahmin edicisi).** *Herhangi bir $\mathbf M\in\mathbb{R}^{d\times d}$ matrisi ve standart Gauss vektörü ya da eşit olasılıklı bağımsız $\pm1$ elemanlarına sahip bir Rademacher vektörü gibi $\mathbb{E}[\boldsymbol\epsilon\boldsymbol\epsilon^\top]=\mathbf{I}$ koşulunu sağlayan herhangi bir rastgele $\boldsymbol\epsilon\in\mathbb{R}^d$ vektörü için,*

<!--en:3074738e-->
**İspat.** İzin döngüsel özelliği ve beklenti operatörüyle yer değiştirmesine izin veren doğrusallığı sayesinde $\mathbb{E}[\boldsymbol\epsilon^\top \mathbf M\boldsymbol\epsilon]
=\mathbb{E}[\operatorname{tr}(\mathbf M\boldsymbol\epsilon\boldsymbol\epsilon^\top)]
=\operatorname{tr}(\mathbf M\,\mathbb{E}[\boldsymbol\epsilon\boldsymbol\epsilon^\top])
=\operatorname{tr}(\mathbf M)$ elde edilir. $\blacksquare$

<!--en:1fd7b7eb-->
Tahmin edici $\mathbf J$ matrisine yalnızca $\boldsymbol\epsilon^\top \mathbf J$ üzerinden, yani tohum olarak $\boldsymbol\epsilon$ verilen $\mathbf{f}$ üzerinden tek bir ters mod geçişine karşılık gelen tek bir vektör-Jacobi çarpımıyla dokunur; hiçbir Jacobi matrisi açıkça kurulmaz. Tek gizli katmanlı alan için bu çarpım açıkça yazılabilir:

<!--en:c53f2a8c-->
ve maliyeti yaklaşık olarak $\mathbf{f}$ alanını değerlendirmek kadardır. Bir CNF alanın her değerlendirilişinde böyle bir çarpım hesaplar; dolayısıyla olabilirlik hesabı alan değerlendirmesi başına tek bir ek geri geçişe mal olur. :citet:`Grathwohl.Chen.Bettencourt.ea.2018` çalışmasının FFJORD adını verdiği yöntem budur.

<!--en:a2050259-->
Önerme, sonda vektörleri üzerindeki ortalamanın ize yakınsadığını söyler; ancak ne kadar hızlı yakınsadığını söylemez. Tek bir sonda kullanıldığında ise asıl mesele budur. $\mathbf S=(\mathbf J+\mathbf J^\top)/2$ olmak üzere tek bir Rademacher sondasının varyansı $2\sum_{i\ne j}S_{ij}^2$, tek bir Gauss sondasının varyansı ise köşegenin de dahil edildiği aynı toplam olan $2\sum_{i,j}S_{ij}^2$ değeridir (Alıştırma :exref:`ex_mdl-odes-solvers-hutchinson-variance`). İz yalnızca $\mathbf J$ matrisinin köşegenini görür, bir Rademacher sondasının gürültüsü ise yalnızca köşegenin dışındaki elemanları görür.

<!--en:5ed4ca9a-->
Tahmin ediciyi $d=50$ boyutta izini öngörebildiğimiz bir alanda deneyelim: $64$ adet tanh birimli rastgele tek gizli katmanlı bir kısım ve orijine doğru bir çekim terimi içeren $\mathbf{f}(\mathbf{x})=\mathbf W_2\tanh(\mathbf W_1\mathbf{x}+\mathbf{b}_1)-\mathbf{x}$ alanı. Jacobi matrisi $\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1-\mathbf{I}$ olduğundan çekim terimi ize $-50$, rastgele kısım ise bir mertebesinde bir sayı ekler. Çekim terimi ayrıca her tahmine $-\boldsymbol\epsilon^\top\boldsymbol\epsilon$ ekler. Bir Rademacher sondası için bu değer tam olarak $-50$ olur ve tüm gürültü rastgele kısımdan gelir. Bir Gauss sondası içinse $\boldsymbol\epsilon^\top\boldsymbol\epsilon$ ifadesinin kendisi rastgeledir ve iki varyans formülü bunun bedelini açıkça söyler. İki formül $2\sum_iS_{ii}^2$ köşegen terimi kadar ayrılır; burada her $S_{ii}=J_{ii}$ yaklaşık $-1$ olduğundan bir Gauss sondasının varyansı Rademacher sondasınınkinden yaklaşık $2\cdot50=100$ kadar fazla olmalıdır. Kod hücresi her türden $m=1000$ sonda çeker ve her $\boldsymbol\epsilon^\top\mathbf J$ çarpımını ters modla hesaplar.

<!--en:28dcd5a5-->
Şimdi tüm $m = 1000$ Rademacher (`E`) ve Gauss (`E_gauss`) sondası için `x` noktasında ters mod $\boldsymbol\epsilon_k^\top \mathbf{J}$ vektör-Jacobi çarpımını hesaplıyor ve ortaya çıkan $\boldsymbol\epsilon_k^\top \mathbf{J}\boldsymbol\epsilon_k$ iz tahminleri ile tek sonda standart sapmalarını tam iz `tr_tanh - d` ile karşılaştırıyoruz:

<!--en:c4fc66f0-->
Her iki ortalama da yansız tahminlerden beklendiği üzere tam izden kendi standart hatalarının birkaç katı kadar uzaklıkta kalır. Tek bir Rademacher sondasının standart sapması yaklaşık $5$, yani izin onda biridir: tam değerin $50$ geçiş gerektirdiği yerde tek bir geri geçiş izi yüzde on hata içinde yakalar. Tek bir Gauss sondasının standart sapması yaklaşık $11$ çıkar ve $11^2-5^2=96$ değeri öngörülen $100$ farkına oldukça yakındır. Rademacher sondaları hiçbir zaman daha gürültülü olan taraf değildir ve bu örnekte çok daha sessizdir.

<!--en:87424c23-->
Yüzde onluk bağıl doğruluk tahmin ediciye değil bu özel alana aittir. Çekim terimi olmasaydı her Rademacher tahmini tam olarak $+50$ kayardı: standart sapma yine $5$ kalır, izin kendisi ise bir mertebesinde olur ve tek bir sonda iz hakkında neredeyse hiçbir şey söylemezdi. Yüksek boyuttaki bir modelin bu iki durumdan hangisine benzediği Alıştırma :exref:`ex_mdl-odes-solvers-hutchinson-variance` içinde incelenir.

<!--en:f0b08144-->
Olabilirlik hesabı tek bir izden fazlasını, bir yörünge boyunca adım başına bir tahminle $\int_0^T\operatorname{tr}\mathbf J\,dt$ integralini gerektirir ve sondalar iki biçimde sağlanabilir: tüm çözüm boyunca sabit tutulan tek bir sonda ya da her adımda taze çekilen bir sonda. Ne beklemeliyiz? Sabit tutulan sonda $\sum_nh\,\mathbf J(\mathbf x_n)$ toplamını tek bir matris olarak görür ve izini bir kez tahmin eder; bu yüzden $N$ ne olursa olsun gürültüsü tek bir tahminin gürültüsü kadardır. Taze sondalar ise her biri $h=1/N$ ağırlıklı bağımsız hatalar yapar ve toplamlarının gürültüsü $1/\sqrt N$ gibi düşer. Bir sonraki hücre aynı alanın bir Euler yörüngesini $N=10$, $100$ ve $1000$ adımla $T=1$ anına kadar izler ve yukarıdaki açık çarpımdan $\boldsymbol\epsilon^\top\mathbf J$ değerini alarak her iki stratejiyi Rademacher sondalarıyla $200$ kez tekrarlar.

<!--en:913446d5-->
Tam integral yine $-50$ civarındadır ve her iki stratejinin ortalaması da örnekleme hatası sınırları içinde onunla uyuşur: tahmin her iki durumda da yansızdır. Yayılımlar öngörüldüğü gibidir. Sabit tutulan sondanın standart sapması her $N$ değerinde yaklaşık $5$ ile $6$ arasındadır. Taze sondalar ise $N=10$ için $1.5$ ile $1.8$ arasına, $N=100$ için yaklaşık $0.5$ ile $0.6$ arasına ve $N=1000$ için $0.2$ değerinin hemen altına iner: her satırda sabit sonda değerinin $\sqrt N$ değerine bölümü elde edilir.

<!--en:d6fa6158-->
Taze sondalar $N=1000$ adımında yaklaşık otuz kat daha sessizdir ve maliyetleri aynıdır. Öyleyse neden birisi sondayı sabit tutsun? Çünkü sabit tutulan sonda çözücüye sıradan bir adi diferansiyel denklem bırakır. $\boldsymbol\epsilon$ sabitken $\boldsymbol\epsilon^\top\mathbf J(\mathbf{x})\boldsymbol\epsilon$ tahmini durumun deterministik bir fonksiyonudur; böylece herhangi bir çözücü uygulanabilir, uyarlamalı bir çözücü kendi hatasını denetleyebilir ve eşlenik denklemleri gradyanı verir. Her değerlendirmede taze sonda çekildiğinde ise sağ taraf gürültüye dönüşür ve adımını değerlendirmek için iki alan okumasını karşılaştıran bir çözücü iki rastgele çekilişi karşılaştırmış olur. Kod hücremiz Euler adımları önceden sabitlendiği için taze sonda kullanabildi. FFJORD ise sondayı sabit tutar ve gürültüyü kabullenir.

<!--en:9e9bfc2e-->
Eğitim bu gürültüyle yaşayabilir; çünkü eğitim hiçbir zaman yüksek doğruluklu bir olabilirliğe değil yalnızca yansız bir olabilirliğe ihtiyaç duyar. Tahmin log-olabilirliğe doğrusal olarak girdiğinden tahmin edilen log-olabilirlik de onun gradyanı da yansızdır ve stokastik gradyan bundan fazlasını istemez (:numref:`sec_mdl-stochastic-gradient-methods`). Sondaların gürültüsü, tıpkı mini yığının kendi örnekleme gürültüsü gibi mini yığın ve yinelemeler üzerinden ortalanır. Sabit tutulan tek bir sondanın veremeyeceği şey tek bir noktanın olabilirliğidir. Log-olabilirlikteki $5$ birimlik bir hata yoğunlukta $e^5\approx150$ katlık bir çarpan demektir; bu yüzden tek nokta değerlendirmesinde birçok sondanın ortalaması alınır, sabit bir adım ızgarası boyunca taze sondalar çekilir ya da tam iz hesaplanır.

<!--en:879b4963-->
Bu bölümdeki tek gürültü sondalarımızdaydı; yörüngelerin kendisi deterministikti. Bir difüzyon modeli ise her adımda duruma taze gürültü ekler ve $\sqrt{h}$ gibi ölçeklenen artışlar bu bölümün dayandığı Taylor açılımlarını bozar. Böyle bir denklemi entegre etmek kendine özgü bir analiz gerektirir (:numref:`sec_mdl-sdes`).

<!--en:30ac03ff-->
## Özet

<!--en:96efdf57-->
Bir artık blok bir Euler adımıdır ve küçülen adımlarla entegre edilen tek bir vektör alanı, tam akışı tersinir olan ve adım sayısı çözücüye bırakılan bir sinirsel ODE verir. Her iki kazancın da sınırları vardır: $\mathbb{R}$ üzerinde bir akış sırayı korur, bu yüzden $x\mapsto-x$ gönderimi ikinci bir boyuta ihtiyaç duyar; ayrıca on Euler adımı üzerinden eğitilen bir alan on adımlık programa uyum sağlarken RK4 üzerinden eğitilen bir alan dört kat fazla alan değerlendirmesi karşılığında doğrudan akışa uyum sağlar. $\mathbf{x}(T)$ üzerindeki bir kaybın gradyanı, $\mathbf{a}$ eşlenik durumu $\nabla\ell(\mathbf{x}(T))$ değerinden geriye doğru doğrusal bir ODE çözmek üzere yörünge boyunca $(\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a}$ ifadesinin integralidir; Euler boyunca yapılan geri yayılım program için tamdır ve bu gradyana $O(h)$ mertebesinde yakındır. Durumu geriye doğru yeniden entegre etmek bellekten tasarruf ettirir ancak $\lambda$ hızıyla sönümlenen bir mod için saklanan durumdaki hatayı $e^{\lambda T}$ çarpanıyla büyütür. Bir yörünge boyunca $\tfrac{d}{dt}\log p_t=-\operatorname{tr}\mathbf J$ bağıntısı geçerlidir; yani ayrık akışın determinant istediği yerde bir iz yeterlidir. Hutchinson tahmin edicisi bu izi sonda başına tek bir vektör-Jacobi çarpımından yansız olarak, fakat eğitimin ortalayıp tekil bir olabilirlik hesabının ortalayamadığı bir gürültüyle elde eder.

<!--en:2294243a-->
## Alıştırmalar

<!--en:858e94b6-->
1. [code] **Bir akışın temsil edemeyeceği dönüşümler.** ● Lipschitz sabiti $L$ olan bir alanın iki yörüngesi $e^{-Lt}\|\mathbf{x}-\mathbf{y}\|\le\|\Phi_t(\mathbf{x})-\Phi_t(\mathbf{y})\|\le e^{Lt}\|\mathbf{x}-\mathbf{y}\|$ eşitsizliğini sağlar (:numref:`sec_mdl-odes-solvers` içindeki Alıştırma :exref:`ex_mdl-odes-solvers-trajectory-separation`) ve :numref:`subsec_mdl-flow-order` $\mathbb{R}$ üzerindeki hiçbir akışın sırayı tersine çeviremeyeceğini göstermişti :cite:`Dupont.Doucet.Teh.2019`.
    1. $d=1$ olsun. Alt sınırı kullanarak $\Phi_T$ gönderiminin kesin artan olduğuna ilişkin ikinci bir ispat verin ve $\Phi_T(1)-\Phi_T(-1)\ge2e^{-LT}$ olduğunu gösterin. Sıra ve uzaklık ifadelerinden hangisini metindeki önerme verir, hangisi bu sınıra ihtiyaç duyar?
    1. Eğitim örneği aralarındaki uzaklık $2$ olan $(0,\pm1)$ çember noktalarını aralarındaki uzaklık $0.8$ olan $(1.5,\pm0.4)$ noktalarına taşır. Lipschitz sabiti $L$ olan bir alanın $T$ zamanındaki tam akışının bunu ancak $LT\ge\ln2.5\approx0.92$ koşuluyla yapabileceğini, buna karşılık $2$ uzunluğundan $2.4$ uzunluğuna esnetilen uzun eksenin yalnızca $LT\ge\ln1.2$ gerektirdiğini gösterin. Tek gizli katmanlı bir tanh alanı için $\tanh$ fonksiyonu $1$-Lipschitz olduğundan $L\le\|\mathbf W_2\|_2\|\mathbf W_1\|_2$ sınırı geçerlidir. RK4 ile eğitilen alan için bu sınırı hesaplayın ve eşitsizliği doğrulayın.
    1. $\mathbb{R}$ uzayını $x\mapsto(x,0)$ ile $\mathbb{R}^2$ içine gömün. Birim zaman gönderimi her $x$ için $(x,0)$ noktasını $(-x,0)$ noktasına götüren her $\dot{\mathbf{x}}=\mathbf C\mathbf{x}$ doğrusal alanının $e^{\mathbf C}=-\mathbf{I}$ sağladığını gösterin. *İpucu: $e^{\mathbf C}$ matrisinin $-1$ özdeğeri, $\mathbf C$ matrisinin gerçel olmayan ve $e^{\mu}=-1$ sağlayan bir $\mu$ özdeğerinden gelir.* Yörüngeleri çember yerine elips olan böyle bir alan bulun.
    1. Eğitim hücresini $[-1,1]$ aralığındaki eşit aralıklı $64$ nokta üzerinde girdi ve çıktı boyutu $1$ olan bir alan ve $N=10$ Euler adımıyla $x\mapsto-x$ gönderimine uyum sağlayacak biçimde değiştirin. Eğitilen model ne çıktı üretir ve kayıp neden eğitimden önce öngörebileceğiniz bir değerde sabitlenir? Aynı deneyi boyutu $2$ olan bir alan, $(x,0)$ girdileri ve ilk koordinat üzerindeki kayıpla tekrarlayın.
    1. Tek boyutlu modeli $N=1$ ve $h=1$ ile bir kez daha eğitin, ardından $N=1$ ile ve $h=0.01$ büyüklüğünde $N=100$ adımla değerlendirin. İki sonucu önermeyle ve $hL<1$ koşuluyla ilişkilendirin.
   :exlabel:`ex_mdl-odes-solvers-flow-expressivity`

<!--en:673b0e48-->
1. **Yol boyu kayıplı eşlenik.** ● :eqref:`eq_mdl-ode-adjoint` ve :eqref:`eq_mdl-ode-adjoint-grad` ile verilen eşlenik denklemleri uç noktadaki bir kaybı ele alır. :citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` çalışmasındaki $\int_0^T\|\mathbf{f}(\mathbf{x}(t),\boldsymbol\theta,t)\|^2\,dt$ kinetik enerjisi gibi düzenlileştiriciler ise yörünge boyunca maliyet biriktirir. Kayıp fonksiyonu şöyle tanımlansın:

   $$
   \mathcal{L} = \ell_T(\mathbf{x}(T)) + \int_0^T \ell(\mathbf{x}(t), \boldsymbol\theta, t)\,dt .
   $$

    1. :eqref:`eq_mdl-ode-adjoint` ifadesinin varyasyonel ispatını genişleterek eşlenik denkleminin bir kaynak terimi kazandığını, yani $\mathbf{a}(T) = \nabla\ell_T(\mathbf{x}(T))$ koşuluyla $\dot{\mathbf{a}} = -(\partial\mathbf{f}/\partial\mathbf{x})^\top\mathbf{a} - \nabla_{\mathbf{x}}\ell$ olduğunu ve $\partial\mathcal{L}/\partial\boldsymbol\theta = \int_0^T \big((\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a} + \nabla_{\boldsymbol\theta}\ell\big)\,dt$ bağıntısının sağlandığını gösterin.
    1. :citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` bunun yerine duruma $\dot{E} = \ell$ ve $E(0) = 0$ koşulunu sağlayan bir $E$ koordinatı ekler ve uç nokta kaybına $E(T)$ değerini ilave eder. Genişletilmiş $(\mathbf{x},E)$ durumuna :eqref:`eq_mdl-ode-adjoint` ifadesini uygulayın ve (a) şıkkındaki sonucu bire bir verdiğini gösterin.
    1. Kinetik enerji için $\ell = \|\mathbf{f}\|^2$ olur. $\nabla_{\mathbf{x}}\ell$ gradyanını bir vektör-Jacobi çarpımı olarak yazın. Bu durumda eşlenik ODE'sinin bir adımı $\mathbf{f}$ üzerinden kaç ters mod geçişi gerektirir?
   :exlabel:`ex_mdl-odes-solvers-running-loss-adjoint`

<!--en:7e8e8432-->
1. [code] **Yörüngeyi geriye doğru yeniden oluşturma.** ● Sürekli eşlenik durum yöntemi $\mathbf{x}(t)$ durumunu $\mathbf{x}(T)$ noktasından $\mathbf{a}(t)$ ile birlikte geriye doğru entegre ederek ileri durumları saklamaktan kaçınabilir. :numref:`sec_mdl-adjoint-method`, $\lambda$ hızıyla sönümlenen bir modun saklanan $\mathbf{x}(T)$ değerindeki bir $\delta$ hatasını $e^{\lambda T}\delta$ düzeyine büyüttüğünü bulmuştu.
    1. $\mathbf R$ matrisi $0.6$ radyanlık dönme ve $\mathbf C=\mathbf R\,\mathrm{diag}(-50,-1)\,\mathbf R^\top$ olsun. $\dot{\mathbf{x}}=\mathbf C\mathbf{x}$ denklemini $(1,1)$ noktasından $T$ anına kadar $2000$ RK4 adımıyla (`rk4_step` ile `solve`) entegre edin, ardından negatif ufuk vererek elde edilen sonuçtan aynı süre boyunca geriye doğru entegre edin. $T=0.25$, $0.5$, $1$ ve $2$ için yeniden oluşturma hatasını raporlayın ve büyümesini $e^{50T}\delta$ ile karşılaştırın. Hangi $\delta$ değeri uyum sağlar? Neden metindeki $10^{-16}$ yerine $10^{-17}$ değerine daha yakındır? *İpucu: $\mathbf{x}(T)$ koordinatları ne büyüklüktedir?*
    1. Aynı deneyi doğrudan $\mathrm{diag}(-50,-1)$ matrisiyle tekrarlayın. $T=0.5$ değerinden itibaren başlangıç noktasını $\mathbf C$ matrisinden çok daha doğru biçimde yeniden oluşturur. Neden?
    1. Aktivasyon kontrol noktası alma (:numref:`subsec_activation_checkpointing`) durumu yörüngenin her parçasının başında saklar. Melez bir şema ise bir parçanın içindeki durumları parçanın sonundaki kontrol noktasından geriye doğru entegre ederek yeniden oluşturur. (a) şıkkındaki $\mathbf C$ matrisi için $\delta=10^{-16}$ iken $e^{50T}\delta$ sapmasının $10^{-8}$ altında kaldığı en uzun parça süresi nedir?
   :exlabel:`ex_mdl-odes-solvers-backward-reconstruction`

<!--en:d7fbb18e-->
1. **Bir artık adımın log-determinantı.** ●● :eqref:`eq_mdl-ode-instant-cov` ile verilen anlık değişken değiştirme formülü sonsuz küçük adımların bir limitidir. Sonlu bir $F(\mathbf{x})=\mathbf{x}+\mathbf{g}(\mathbf{x})$ artık adımı ise :citet:`Behrmann.Grathwohl.Chen.ea.2019` çalışmasındaki tersinir artık ağlarda olduğu gibi kendi tam log-determinantına ihtiyaç duyar.
    1. $\mathbf{g}$ fonksiyonu $c<1$ sabitiyle Lipschitz olsun. $d=1$ için :numref:`subsec_mdl-flow-order` içindeki tek satırlık argüman ($hL<1$ iken bir Euler adımı artandır) $F$ gönderiminin kesin artan, dolayısıyla bire bir olduğunu gösterir. Genel $d$ için $F(\mathbf{x})=\mathbf{y}$ denklemini $\mathbf{x}$ için bir sabit nokta denklemi olarak yazın ve Picard-Lindelöf ispatında olduğu gibi Banach sabit nokta teoremini kullanarak $F$ gönderiminin $\mathbb{R}^d$ üzerinde bire bir örten bir dönüşüm olduğunu gösterin. Sabit nokta yinelemesi ne kadar hızlı yakınsar?
    1. $\mathbf J_{\mathbf{g}}$ matrisi $\mathbf{g}$ fonksiyonunun Jacobi matrisi olmak üzere $\|\mathbf J_{\mathbf{g}}\|\le c$ olduğunu gösterin ve $\mathbf J_{\mathbf{g}}$ özdeğerlerini kullanarak şu açılımı kanıtlayın:

       $$
       \log\det(\mathbf{I} + \mathbf J_{\mathbf{g}})
       = \sum_{k=1}^\infty \frac{(-1)^{k+1}}{k}\operatorname{tr}\big(\mathbf J_{\mathbf{g}}^k\big).
       $$

    1. Bir Euler adımında $\mathbf{g}=h\mathbf{f}$ ve $\mathbf J_{\mathbf{g}}=h\mathbf J$ olur. $\log\det(\mathbf{I}+h\mathbf J)$ ifadesini :eqref:`eq_mdl-ode-cnf-likelihood` bağıntısının adım başına biriktirdiği $h\operatorname{tr}\mathbf J$ terimiyle karşılaştırın. Adım başına fark ne büyüklüktedir ve $T/h$ adım sonunda toplam fark ne büyüklüktedir?
    1. :eqref:`eq_mdl-ode-hutchinson` ile verilen Hutchinson tahmin edicisi $\operatorname{tr}(\mathbf J_{\mathbf{g}}^k)$ değerini $\boldsymbol{\epsilon}^\top \mathbf J_{\mathbf{g}}^k\boldsymbol{\epsilon}$ ile tahmin eder. $K$ terim sonra kesilen seri sonda başına kaç vektör-Jacobi çarpımı gerektirir?
   :exlabel:`ex_mdl-odes-solvers-residual-logdet`

<!--en:ffb74c1c-->
1. [code] **Hutchinson tahmin edicisinin varyansı.** ● :eqref:`eq_mdl-ode-hutchinson` ile verilen tahmin edici tek bir $\boldsymbol{\epsilon}$ sondası için $\operatorname{tr}\mathbf M$ değerini $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}$ ile tahmin eder. $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}=\boldsymbol{\epsilon}^\top \mathbf S\boldsymbol{\epsilon}$ olacak biçimde $\mathbf S=(\mathbf M+\mathbf M^\top)/2$ tanımlansın.
    1. $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}$ varyansının Gauss sondaları için $2\|\mathbf S\|_F^2$ ve Rademacher sondaları için $2\sum_{i\neq j}S_{ij}^2$ olduğunu gösterin. Hangi matrisler için tek bir Rademacher sondası tam sonucu verir?
    1. Hutchinson deneyindeki ağırlıklardan ve noktadan çekim terimli alanın $\mathbf J=\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1-\mathbf{I}$ Jacobi matrisini açıkça oluşturun ($50\times50$ boyutludur). Her iki varyansı da hesaplayın ve kareköklerini deneyin yazdırdığı tek sonda standart sapmalarıyla karşılaştırın. $0.01$ düzeyinde bir standart hata için her iki dağılım kaç sondaya ihtiyaç duyar?
    1. Bir CNF içinde $\mathbf M$, $d$ boyutta $\partial\mathbf{f}/\partial\mathbf{x}$ Jacobi matrisidir. Tüm elemanların karşılaştırılabilir büyüklükte olduğunu varsayın. Köşegen elemanlar aynı işareti paylaştığında ve işaretleri rastgele olduğunda tek bir sondanın $\sqrt{\textrm{Var}}/|\operatorname{tr}\mathbf M|$ bağıl standart hatası $d$ ile nasıl ölçeklenir?
    1. Eğitim sırasında bir mini yığındaki $B$ noktanın her biri kendi yörüngesine ve kendi sabit sondasına sahiptir. Ortalama log-olabilirliğin gürültüsü $B$ değerine nasıl bağlıdır? Hangi $B$ değeri için bu gürültü, tek bir noktanın $N=100$ adımda taze sondalarla sahip olduğu gürültüyle eşleşir?
   :exlabel:`ex_mdl-odes-solvers-hutchinson-variance`

<!--en:f0af9483-->
1. [code] **Ayrık ve sürekli eşlenikler.** ●● Bir çözücü boyunca geri yayılım çalıştırılan programın türevini alırken :eqref:`eq_mdl-ode-adjoint` ile verilen eşlenik ODE'sine uygulanan bir çözücü tam akışın gradyanına yaklaşıklık yapar :cite:`Kidger.2022`. Jacobi matrisi $\mathbf J(\mathbf{x})=\partial\mathbf{f}/\partial\mathbf{x}$ ve ileri durumları $\mathbf{x}_n$ olan otonom bir alan için iki yinelemeyi adım adım karşılaştırın.
    1. İleri Euler için :eqref:`eq_mdl-ode-discrete-adjoint` ile verilen ayrık eşlenik $\mathbf{a}_n=(\mathbf{I}+h\mathbf J(\mathbf{x}_n))^\top\mathbf{a}_{n+1}$ hesaplarken eşlenik ODE'sinin $t_{n+1}$ anından $t_n$ anına atılan açık Euler adımı $\mathbf{a}_n=\mathbf{a}_{n+1}+h\mathbf J(\mathbf{x}_{n+1})^\top\mathbf{a}_{n+1}$ hesaplar. Düzgün bir $\mathbf{f}$ için iki güncellemenin farkını sınırlayın. Doğrusal bir alanda ikisi çakışır ve metin bu durumda akışın gradyanına olan farkın doğrudan Euler yönteminin kendi hatası olduğunu belirtmişti. Bunu $x_N=(1+h\theta)^Nx_0$ skaler programı için kesinleştirin: yinelemenin metnin bulduğu $T\,x_N^2/(1+h\theta)$ gradyanını hesapladığını ve bunun $T\,x(T)^2\big(1-h\theta(1+\theta T)\big)+O(h^2)$ ifadesine eşit olduğunu gösterin.
    1. $\mathbf{u}_n=\mathbf{x}_n+h\mathbf{f}(\mathbf{x}_n)$ olmak üzere bir $\mathbf{x}_{n+1}=\mathbf{x}_n+\tfrac{h}{2}\big[\mathbf{f}(\mathbf{x}_n)+\mathbf{f}(\mathbf{u}_n)\big]$ Heun adımının türevini alarak ayrık eşlenik yinelemesini elde edin. Bu yinelemenin, $\mathbf J(\mathbf{x}_{n+1})$ yerine $\mathbf J(\mathbf{u}_n)$ konulmuş biçimde eşlenik ODE'sinin $t_{n+1}$ anından $t_n$ anına atılan bir Heun adımı olduğunu gösterin. İki güncelleme $h$ cinsinden hangi mertebede ayrılır?
    1. Doğrusal bir $\mathbf{f}(\mathbf{x})=\mathbf A\mathbf{x}$ alanı için tek bir RK4 adımı durumu, $R(z)=1+z+z^2/2+z^3/6+z^4/24$ RK4 kararlılık fonksiyonu olmak üzere (:numref:`sec_mdl-euler-runge-kutta`; oradaki Alıştırma :exref:`ex_mdl-odes-solvers-rotating-modes` bunu sanal eksen üzerinde inceler) $R(h\mathbf A)$ ile çarpar. RK4 yönteminin ayrık eşleniğinin eşlenik ODE'sinin bir RK4 adımı olduğunu gösterin.
    1. `loss_and_grad_unrolled` içindeki Euler adımını bir RK4 adımıyla değiştirin ve açılmış kaybın gradyanını elle yazılmış geri tarama yerine merkezi sonlu farklarla hesaplayın. $N=5$, $10$, $20$, $40$ ve $80$ adım için sürekli eşlenik gradyanı `g_cont` değerine olan farkını ölçün. `g_cont` değerini hesaplayan yamuk kuralı `n_quad = 2000` alt aralık kullanır ve yalnızca yaklaşık $10^{-7}$ düzeyine kadar doğrudur; bu yüzden önce onu inceltin. Hangi eğimi ölçüyorsunuz? Mertebesi $p$ olan bir çözücü üzerinden hesaplanan gradyan hangi mertebeyi miras alır?
   :exlabel:`ex_mdl-odes-solvers-re-derive-adjoint-equations`

<!--en:cd6fda23-->
1. [code] **Liouville formülü.** ●● Anlık değişken değiştirme kuralı bir yoğunluğu tek bir yörünge boyunca izlemişti. Bu alıştırma aynı sonucu ikinci bir yoldan, doğrudan akış haritasının $\mathbf M(t)=D\Phi_t(\mathbf{x}_0)$ Jacobi matrisi üzerinden kanıtlar.
    1. $\mathbf M(0)=\mathbf{I}$ başlangıç koşuluyla $\dot{\mathbf M}=\mathbf J(\mathbf{x}(t),t)\,\mathbf M$ varyasyonel denklemini elde etmek üzere $\tfrac{d}{dt}\Phi_t(\mathbf{x}_0)=\mathbf{f}(\Phi_t(\mathbf{x}_0),t)$ bağıntısının $\mathbf{x}_0$ değişkenine göre türevini alın.
    1. Tersinir $\mathbf M(t)$ için $\tfrac{d}{dt}\det \mathbf M=\operatorname{tr}(\mathbf M^{-1}\dot{\mathbf M})\det \mathbf M$ Jacobi formülünü kanıtlayın. *İpucu: $\det \mathbf M(t+h)=\det \mathbf M(t)\,\det\big(\mathbf{I}+h\mathbf M^{-1}\dot{\mathbf M}+O(h^2)\big)$ biçiminde yazın ve Lemma sonucunu kullanın.*
    1. Buradan $\log|\det D\Phi_T(\mathbf{x}_0)|=\int_0^T\operatorname{tr}\mathbf J(\mathbf{x}(t),t)\,dt$ sonucuna ulaşın ve $\Phi_T$ dönüşümüne uygulanan :eqref:`eq_mdl-ode-discrete-cov` ayrık değişken değiştirme formülünden :eqref:`eq_mdl-ode-cnf-likelihood` bağıntısını türetin. Doğrusal bir alan için bu sonuç :eqref:`eq_mdl-ode-jacobi` ile verilen formüldür.
    1. Hutchinson deneyinin ağırlık adlarını yeniden kullanmasından önce iz integralini doğrulayan hücrede, :numref:`sec_mdl-continuous-normalizing-flows` içindeki $8$ birimli tanh alanıyla birlikte $\dot{\mathbf M}=\mathbf J\mathbf M$ denklemini RK4 ile entegre edin ve $\log|\det \mathbf M(1)|$ değerini hücrenin yazdırdığı iz integrali ve log-determinant ile karşılaştırın.
   :exlabel:`ex_mdl-neural-odes-liouville`

<!--en:d7268f3f-->
[Tartışmalar](https://d2l.discourse.group/t/36868)

<!--en:089815a4-->
Sinirsel ODE'ler, Eşlenik Duyarlılığı ve Sürekli Akışlar<br>**sürekli derinlikli ResNet'ler · Pontryagin eşlenik ODE'si · Liouville iz kuralı · Hutchinson FFJORD**

<!--en:7b8ccb28-->
::: {.slide title="Ayrık Normalleştirici Akışlar Neden O(d³) Duvarına Çarpar?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:c0c27b4b-->
Tersinir bir ayrık $\mathbf{g} : \mathbb{R}^d \to \mathbb{R}^d$ katmanını maksimum olabilirlikle eğitmek Jacobi determinantını gerektirir:

<!--en:adfa5c5d-->
- **$O(d^3)$ determinant duvarı:** $32 \times 32$ boyutlu bir RGB görüntü ($d = 3072$) için $\det\mathbf{J}_{\mathbf{g}}$ katman başına $\approx 2 \times 10^{10}$ FLOP gerektirir ve üçgensel ya da bağlaşımlı mimari kısıtlarını zorunlu kılar.

<!--en:110c1108-->
- **Sürekli zaman çıkış yolu:** Ayrık katmanları $\dot{\mathbf{x}} = \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ ile değiştirmek, $\log|\det\mathbf{J}|$ terimini 1 VJP ile yansız tahmin edilen $-\int_0^T \operatorname{tr}(\mathbf{J})\,dt$ **iz** integraline dönüştürür.

<!--en:8aae0207-->
::: {.slide title="İleri Euler Ayrıklaştırması Olarak Artık Ağlar"}

<!--en:9d2ab3cf-->
[ResNet'lerden ODE'lere]{.kicker}

<!--en:e1dec338-->
Bir artık bloğu bir ODE'nin ileri Euler adımıyla yan yana koymak, ResNet mimarisinin $h = 1$ birim adım büyüklüğüne sahip ayrıklaştırılmış bir dinamik sistem olduğunu ortaya koyar:

<!--en:5ab5a57a-->
- **Ayrık artık blok ($l = 0, \ldots, L-1$):**
  $$\mathbf{x}_{l+1} = \mathbf{x}_l + \mathbf{f}_{\boldsymbol{\theta}_l}(\mathbf{x}_l)$$

<!--en:e82272b9-->
- **İleri Euler adımı ($t_n = nh$):**
  $$\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}(\mathbf{x}_n, t_n)$$

<!--en:d697a073-->
- **Adımlar ile akışlar arasındaki nitel fark:** $\dot{x} = -x$ denkleminde $\Phi_t(x) = e^{-t}x$ tam akışı her $t \in \mathbb{R}$ için düzgün, bire bir örten bir dönüşüm iken $h = 1$ büyüklüğünde tek bir Euler adımı $x \mapsto x - x = 0$ gönderimiyle tüm $\mathbb{R}$ uzayını orijine çökertir.

<!--en:a6b72098-->
::: {.slide title="Sinirsel ODE Limiti: Dört Kazanç ve Dört Pürüz"}

<!--en:e87e59a5-->
[Sürekli Model]{.kicker}

<!--en:14312d2d-->
$\mathbf{x}(T) = \mathbf{x}_0 + \int_0^T \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}(t), t)\,dt$ sürekli limitini almak dört kuramsal kazancı dört pratik pürüzle dengeler:

<!--en:a30a93f2-->
- **1. Bire bir örten $\Phi_T$ akışı** $\leftrightarrow$ kesişmeyen yollar 1B sırayı korur.

<!--en:dd33f6ba-->
- **2. Test anında uyarlamalı çözücü** $\leftrightarrow$ kaba Euler eğitimi ayrık bir programa uyum sağlar.

<!--en:7418d847-->
- **3. $O(1)$ bellekli eşlenik ODE'si** $\leftrightarrow$ geriye doğru durum integrali yuvarlama hatasını $e^{\lambda T}$ ile büyütür.

<!--en:decef7ec-->
- **4. $-\operatorname{tr}(\mathbf{J})$ iz olabilirliği** $\leftrightarrow$ Hutchinson sondaları Monte Carlo varyansı ekler.

<!--en:1109e72b-->
::: {.slide title="Pürüz 1: Doğru Üzerindeki Sürekli Akışlar Sırayı Korur"}

<!--en:00351b3f-->
[Topolojik İfade Gücü]{.kicker}

<!--en:795a5d87-->
Lipschitz bir ODE'nin yörüngeleri uzay-zamanda kesişemediğinden 1B bir sinirsel ODE, 1 adımlı bir artık bloktan kesin olarak daha az ifade gücüne sahiptir:

<!--en:c6a0cba0-->
- **$\mathbb{R}$ üzerinde kesin monotonluk:** $x < y$ ise $\dot{z} = f(z, t)$ altındaki yörüngeleri asla buluşamaz (herhangi bir kesişmeden geriye doğru uygulanan Picard-Lindelöf tekliği gereği); dolayısıyla tüm $T > 0$ için $\Phi_T(x) < \Phi_T(y)$ olur.

<!--en:9ddf84aa-->
- **$x \mapsto -x$ yansıması 1B uzayda neden başarısız olur:** $-1$ ile $+1$ değerlerinin yerini değiştirmek sırayı tersine çevirir. $f(x) = -2x$ seçilen ayrık $x + f(x)$ artık adımı $hL = 2 > 1$ kesişmenin üzerinden atladığı için $x \mapsto -x$ dönüşümünü başarır.

<!--en:48e010a7-->
- **2B boyut artırma çözümü:** $x \mapsto (x, 0) \in \mathbb{R}^2$ gömmesi ve $\dot{\mathbf{x}} = \pi\mathbf{K}\mathbf{x}$ dönmesi $\Phi_1 = e^{\pi\mathbf{K}} = -\mathbf{I}$ vererek $(x, 0) \to (-x, 0)$ dönüşümünü kesişmeyen yarım çemberler boyunca taşır.

<!--en:4505c23d-->
::: {.slide title="Önce Ayrıklaştır Sonra Optimize Et: Çözücü Üzerinden Eğitim"}

<!--en:aec61804-->
[Eğitim Kurulumu]{.kicker}

<!--en:31dc0fee-->
Birim çember üzerindeki $64$ noktayı merkezi $(1.5, 0)$ ve yarı eksenleri $(1.2, 0.4)$ olan elipse göndermek için **Euler** veya **RK4** çözücüsünün açılmış $N = 10$ adımı ($h = 0.1$) boyunca doğrudan geri yayılım yaparak 32 birimli bir `tanh` ağı eğitiyoruz:

<!--en:87472d31-->
Eğitildikleri 10 adımlı amaç fonksiyonu üzerinden değerlendirildiğinde her iki çalıştırma da uç nokta ortalama karesel hatasını $O(1)$ düzeyinden $10^{-5}$ altına indirir.

<!--en:365e1832-->
::: {.slide title="Pürüz 2: Sürekli Akış mı Yoksa Program mı Öğrendik?"}

<!--en:50dded7f-->
[Test Anında İnceltme]{.kicker}

<!--en:6069aa9b-->
Eğitilen vektör alanlarını 1 zamanındaki gerçek sürekli akışlarına yaklaşmak üzere daha ince adım sayılarında ($Nh = 1$ sabit kalarak $N = 100$ ve $N = 1000$) değerlendirirsek ya da ileri-geri gidiş-dönüş tersinirliğini sınarsak ne olur?

<!--en:8f14f44b-->
- **Euler 10 adımlı bir program eğitti:** Adım büyüklüğünü inceltmek Euler ile eğitilmiş ağı *kötüleştirir* (hata $9 \times 10^{-4}$ değerinden $2 \times 10^{-2}$ değerine sıçrar); çünkü ağırlıkları kaba $h = 0.1$ kesme hatasını telafi edecek biçimde ayarlanmıştır.

<!--en:801b1b5b-->
- **RK4 gerçek bir akış eğitti:** 10 RK4 adımı çalışma hassasiyetinde zaten tam olduğundan uç nokta hatası tüm $N \in \{10, 100, 1000\}$ adım sayılarında aynı değerde (yaklaşık $10^{-3}$) kalır.

<!--en:58243b4e-->
- **Ayrık gidiş-dönüş hatası:** $N$ ileri Euler adımının ardından $N$ geri Euler adımı çalıştırmak $\mathbf{x}_0$ başlangıcını $O(h) = O(1/N)$ kadar ıskalar ($5.5 \times 10^{-2} \to 5.5 \times 10^{-4}$).

<!--en:0d3a0d4e-->
::: {.slide title="Sürekli Vektör Alanlarının Eğitimi İçin Üç Paradigma"}

<!--en:1498b5e7-->
[Hesaplama Ödünleşimleri]{.kicker}

<!--en:b9133b2a-->
- **Açılmış ileri Euler ($N = 10$):** $10$ ileri $+ 10$ geri değerlendirme ve $O(N)$ bellek harcar; ancak kaba 10 adımlı ayrıklaştırmaya uyum sağlar (test anında $N$ değerini inceltmek hatayı artırır).

<!--en:fbecd518-->
- **Açılmış klasik RK4 ($N = 10$):** $40$ ileri $+ 40$ geri değerlendirme harcayarak test anındaki tüm çözücülerde gerçek sürekli akışı $O(h^4)$ doğruluğunda yakalar.

<!--en:3732bd81-->
- **Skor ve akış eşleştirme (§§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}):** Eğitim döngüsünde hiçbir ODE çözücüsü olmadan **1 ileri + 1 geri değerlendirmede** ve $O(1)$ bellekle doğrudan kapalı biçimli hedefler üzerine regresyon yapar.

<!--en:1240b7f9-->
::: {.slide title="Sürekli Geri Yayılım: a(t) Eşlenik Durumu"}

<!--en:7136f201-->
[Eşlenik Durum Yöntemi]{.kicker}

<!--en:5ef57e8d-->
Ayrık bir ağda ters mod otomatik türev alma, $\mathbf{a}_l = \frac{\partial\mathcal{L}}{\partial\mathbf{x}_l}$ duyarlılığını $l+1$ katmanından $l$ katmanına geriye doğru yayar. Sürekli zamanda ise her $t \in [0, T]$ anında **eşlenik durumu** izlenir:

<!--en:4c731ce5-->
- **Çözümlü skaler durum ($\dot{x} = \theta x$, $x(0) = x_0$, $\mathcal{L} = \frac{1}{2}x(T)^2$):**
  - **Doğrudan türev alma:** $x(T) = e^{\theta T}x_0$ olduğundan $\frac{\partial\mathcal{L}}{\partial\theta} = x(T)\frac{\partial x(T)}{\partial\theta} = T\,x(T)^2$ ($\theta = T = x_0 = 1$ için $= e^2 \approx 7.389$).
  - **Eşlenik bakış açısı:** $t$ anındaki bir $\delta x(t)$ durum sarsıntısı $T$ anına kadar kalan $e^{\theta(T-t)}$ akışıyla büyütülür; dolayısıyla $a(t) = e^{\theta(T-t)}x(T)$ olur ve bu ifade $\dot{a}(t) = -\theta a(t)$ geri ODE'sini sağlar.

<!--en:23fef549-->
::: {.slide title="Skaler Eşlenik Geometrisi: Sabit a(t)x(t) Çarpımı"}

<!--en:dcd3b746-->
[Eşlenik Geometrisi]{.kicker}

<!--en:f47ab2d5-->
Bir $\delta\theta$ parametre sarsıntısı $t$ anındaki hızı $\frac{\partial f}{\partial\theta}\delta\theta = x(t)\delta\theta$ kadar dürter ve $a(t)$ eşlenik durumu bu dürtüyü $\mathcal{L}$ üzerindeki nihai etkisine dönüştürür:

<!--en:e18ecb4d-->
- **İleri durum büyümesi:** $x(t) = e^{\theta t}x_0$ ifadesi $t = 0$ anından $T$ anına üstel olarak büyür.

<!--en:9ae4bb02-->
- **Geri eşlenik sönümü:** $a(t) = e^{\theta(T-t)}x(T)$ ifadesi $T$ anından $0$ anına geriye doğru büyür (soldan sağa okunduğunda küçülür).

<!--en:58c0ff51-->
- **Çarpımda tam sadeleşme:**
  $$\frac{\partial\mathcal{L}}{\partial\theta} = \int_0^T a(t)\,\frac{\partial f}{\partial\theta}(x(t), \theta)\,dt = \int_0^T x(T)^2\,dt = T\,x(T)^2$$

<!--en:c5422a85-->
::: {.slide title="Pontryagin Sürekli Eşlenik Denklemleri"}

<!--en:d0c01ef8-->
[Genel Teorem]{.kicker}

<!--en:0ba99427-->
$\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)$ ve uç kayıp $\mathcal{L} = \ell(\mathbf{x}(T))$ için $\mathbf{a}(t) = \frac{\partial\mathcal{L}}{\partial\mathbf{x}(t)}$ eşlenik durumu ile parametre gradyanı $\mathbf{a}(T) = \nabla\ell(\mathbf{x}(T))$ değerinden zamanda geriye doğru çözülür:

<!--en:64fb8d88-->
- **Adım başına tek VJP:** Her iki çarpım da $d \times d$ boyutlu Jacobi matrisini hiç kurmadan $\mathbf{a}(t)$ ile tohumlanan standart ters mod vektör-Jacobi çarpımlarıdır.

<!--en:120cf72e-->
::: {.slide title="Sürekli Eşlenik Denklemlerin Varyasyonel İspatı"}

<!--en:5d5ccc2a-->
[Türetim]{.kicker}

<!--en:ae603824-->
Geri eşlenik ODE'sinde neden eksi işareti ve devrik Jacobi matrisi $-(\frac{\partial\mathbf{f}}{\partial\mathbf{x}})^\top$ ortaya çıkar?

<!--en:ab6a3122-->
1. **Parametre sarsıntısını ($\delta\boldsymbol{\theta}$) doğrusallaştırın:** $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)$ denkleminin türevini almak, $\delta\mathbf{x}(t)$ yörünge sarsıntısının $\delta\mathbf{x}(0) = \mathbf{0}$ başlangıcından nasıl evrildiğini gösterir:
   $$\delta\dot{\mathbf{x}}(t) = \frac{\partial\mathbf{f}}{\partial\mathbf{x}}\,\delta\mathbf{x}(t) + \frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\,\delta\boldsymbol{\theta}$$

<!--en:001f8da6-->
2. **$\mathbf{a}(t)^\top\delta\mathbf{x}(t)$ eşleşmesinin türevini alın:** Çarpım kuralı gereği $\dot{\mathbf{a}} = -(\frac{\partial\mathbf{f}}{\partial\mathbf{x}})^\top\mathbf{a}$ seçimi durum bağlaşım terimlerinin özdeş olarak sadeleşmesini sağlar:
   $$\frac{d}{dt}\left(\mathbf{a}^\top\delta\mathbf{x}\right) = \dot{\mathbf{a}}^\top\delta\mathbf{x} + \mathbf{a}^\top\delta\dot{\mathbf{x}} = -\mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\delta\mathbf{x} + \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\delta\mathbf{x} + \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\delta\boldsymbol{\theta} = \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\delta\boldsymbol{\theta}$$

<!--en:642205c9-->
3. **$0$ ile $T$ arasında integral alın:** $\delta\mathbf{x}(0) = \mathbf{0}$ ve $\mathbf{a}(T)^\top\delta\mathbf{x}(T) = \delta\mathcal{L}$ kullanıldığında $\delta\mathcal{L} = \left(\int_0^T \mathbf{a}(t)^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\,dt\right)\delta\boldsymbol{\theta}$ elde edilir.

<!--en:dd12bc7a-->
::: {.slide title="Önce Ayrıklaştır Sonra Optimize Et ve Önce Optimize Et Sonra Ayrıklaştır"}

<!--en:e06cfaa8-->
[Ayrık ve Sürekli Eşlenik]{.kicker}

<!--en:d4585228-->
- **Önce ayrıklaştır sonra optimize et (geri yayılım):** $N$ adımlı Euler programının türevini $\mathbf{a}_n = (\mathbf{I} + h\mathbf{J}(\mathbf{x}_n))^\top\mathbf{a}_{n+1}$ üzerinden tam olarak alır (her $\sqrt{N}$ adımda bir kontrol noktası tutarak yaklaşık $2\sqrt{N}$ durum saklar).

<!--en:3ab86c91-->
- **Önce optimize et sonra ayrıklaştır (sürekli eşlenik):** $\dot{\mathbf{a}} = -\mathbf{J}^\top\mathbf{a}$ denklemini geriye doğru entegre eder; $\mathbf{x}(t)$ kontrol noktası olmadan geriye doğru yeniden entegre edilirse $\lambda = 50$ hızında daralan bir mod `fp64` yuvarlama hatasını $e^{50T} \approx 5 \times 10^{21}$ çarpanıyla büyütür.

<!--en:42592fb6-->
::: {.slide title="2B Uzayda Ayrık ve Sürekli Eşleniklerin Ölçülmesi"}

<!--en:1b718c47-->
[Sayısal Doğrulama]{.kicker}

<!--en:07cedd21-->
$T = 2$ anında $\mathcal{L} = \frac{1}{2}\|\mathbf{x}(T)\|^2$ kaybıyla düzlemsel $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$ sarmalı üzerinde sürekli eşlenik integrali $\frac{\partial\mathcal{L}}{\partial\mathbf{A}} = \int_0^T \mathbf{a}(t)\mathbf{x}(t)^\top\,dt$ biçimindedir:

<!--en:d7204d29-->
::: {.slide title="Pürüz 3: Geriye Doğru İntegral Alma Sapmayı e^(λT) ile Büyütür"}

<!--en:0b618086-->
[Bellek ve Sayısal Sapma]{.kicker}

<!--en:29a0a0e2-->
Geri eşlenik geçişi sırasında $\mathbf{J}(\mathbf{x}(t))$ Jacobi matrisini değerlendirmek ileri durumları, yani $\mathbf{x}(t)$ yörüngesini gerektirir. İleri kaydı atıp $O(1)$ bellekte $\mathbf{x}(T)$ noktasından geriye doğru $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, t)$ denklemini yeniden entegre edersek ne ters gider?

<!--en:cd8dfc72-->
- **İleri yönde daralma = geri yönde patlama:** Kararlı bir ileri $\dot{x} = -\lambda x$ ($\lambda > 0$) modu, $T$ anından $0$ anına geriye entegre edildiğinde kararsız bir $\dot{x} = +\lambda x$ geri moduna dönüşür.

<!--en:91ce63f4-->
- **Float64 yuvarlama hatasının yıkıcı büyümesi:** Katı bir $\lambda = 50$ modunda saklanan $\mathbf{x}(T)$ son durumundaki $\delta \approx 10^{-16}$ büyüklükte `float64` yuvarlaması $e^{50T}\delta$ düzeyine büyür:
  - Zaman $T = 0.25$ iken: sapma $e^{12.5} \cdot 10^{-16} \approx 2.7 \times 10^{-11}$ olur.
  - Zaman $T = 1.00$ iken: sapma $e^{50} \cdot 10^{-16} \approx 5 \times 10^{5}$ olur (yörüngeyi ve gradyanı tamamen bozar).

<!--en:97aa55fa-->
**Sistem en iyi uygulaması:** Her $\sqrt{N}$ adımda bir **aktivasyon kontrol noktası alma** ile birlikte **önce-ayrıklaştır-sonra-optimize-et** yaklaşımını (çözücü boyunca geri yayılım) kullanın: $N = 1000$ için yalnızca $2\sqrt{N} \approx 63$ durum saklayıp parçaları zamanda *ileriye* doğru yeniden hesaplayarak hiçbir modun kararlı yönünün tersine entegre edilmemesini sağlayın.

<!--en:59a580f8-->
::: {.slide title="Liouville Denklemi: Anlık Değişken Değiştirme"}

<!--en:f63dcac2-->
[Sürekli Normalleştirici Akışlar]{.kicker}

<!--en:f51b625b-->
Kısa bir $h$ adımı boyunca $\mathbf{I} + h\mathbf{J} + o(h)$ akış Jacobi matrisi $\det(\mathbf{I} + h\mathbf{J}) = 1 + h\operatorname{tr}(\mathbf{J}) + O(h^2)$ bağıntısını sağlar. $h \to 0$ limitini almak **Liouville iz kuralını** verir:

<!--en:a28eef25-->
- **Sıfır $O(d^3)$ determinant:** Yalnızca birinci mertebeden izi kullanarak yörünge boyunca log-yoğunluğu entegre eder.

<!--en:e530ae49-->
::: {.slide title="Hacim Daralması ve Yoğunluk Değişimi Olarak Diverjans"}

<!--en:9914b045-->
[Geometrik Sezgi]{.kicker}

<!--en:fffe81dd-->
$-\operatorname{tr}(\mathbf{J})$ ifadesini $0$ ile $T$ arasında entegre etmek, $O(d^3)$ maliyetli katman log-determinantları toplamının yerine tek bir yol integrali koyar:

<!--en:277c5376-->
- **Doğrusal özel durum (Jacobi formülü):** $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$ için $\det(e^{\mathbf{A}t}) = e^{t\operatorname{tr}\mathbf{A}}$ olur. Daralan sarmalda ($\operatorname{tr}\mathbf{A} = -0.5 - 0.5 = -1$), $t = 1.2$ anında disk alanı $e^{-1.2} \approx 0.30$ çarpanıyla küçülürken her yörünge boyunca yoğunluk $e^{+1.2} \approx 3.32$ çarpanıyla yükselir.

<!--en:c98c53ce-->
::: {.slide title="Doğrusal Olmayan Bir Akış Boyunca İz İntegralinin Doğrulanması"}

<!--en:1b718c47-2-->
[Sayısal Doğrulama]{.kicker}

<!--en:3915a277-->
Doğrusal olmayan 8 birimli `tanh` vektör alanı $\mathbf{f}(\mathbf{x}) = \mathbf{W}_2\tanh(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1)$ üzerinde $\operatorname{tr}\mathbf{J}(\mathbf{x})$ diverjansı yörünge boyunca sürekli değişir; yine de RK4 zaman integrali sonlu farklarla hesaplanan $\log|\det D\Phi_1(\mathbf{x}_0)|$ log-determinantıyla 8 basamağa kadar örtüşür:

<!--en:178fed37-->
::: {.slide title="Hutchinson İz Tahmin Edicisi ve FFJORD"}

<!--en:892c09d3-->
[Stokastik İz Tahmini]{.kicker}

<!--en:b3110c1f-->
$\mathbb{E}[\boldsymbol{\epsilon}\boldsymbol{\epsilon}^\top] = \mathbf{I}$ koşulunu sağlayan herhangi bir izotropik $\boldsymbol{\epsilon}$ sondası için **Hutchinson tahmin edicisi**, $\operatorname{tr}(\mathbf{J})$ değerini **tek** bir ters mod VJP ile hesaplar:

<!--en:29a8ec71-->
- **Rademacher ($\epsilon_i \in \{\pm 1\}$) Gauss dağılımını geçer:** $\epsilon_i^2 \equiv 1$ deterministik olarak sağlandığından Rademacher sondalarının **köşegen varyansı sıfırdır** (Gauss için $2\sum_{i,j} S_{ij}^2$ karşısında $2\sum_{i \neq j} S_{ij}^2$).

<!--en:e45d9dfc-->
::: {.slide title="d = 50 Boyutta Rademacher ve Gauss Sondalarının Karşılaştırılması"}

<!--en:6326b828-->
[Tahmin Edici Varyansı]{.kicker}

<!--en:65c12617-->
$d = 50$ boyutta $\mathbf{f}(\mathbf{x}) = \mathbf{W}_2\tanh(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) - \mathbf{x}$ alanı üzerinde $-\mathbf{x}$ çekimi her $J_{ii}$ köşegen elemanına $-1$ ekler ($\operatorname{tr}\mathbf{J} \approx -50$). Rademacher sondaları için $\boldsymbol{\epsilon}^\top\boldsymbol{\epsilon} = d = 50$ deterministik olduğundan Gauss sondalarının $2\sum_i J_{ii}^2 \approx 100$ değerindeki köşegen varyans cezasından kaçınırlar:

<!--en:ff1dd51c-->
::: {.slide title="Pürüz 4: Bir Yol Boyunca Sabit Sondalar ve Taze Sondalar"}

<!--en:49ab8b88-->
[FFJORD Tasarım Ödünleşimi]{.kicker}

<!--en:126e6c22-->
$N$ çözücü adımı boyunca $\int_0^T \boldsymbol{\epsilon}^\top\mathbf{J}(\mathbf{x}(t))\boldsymbol{\epsilon}\,dt$ integralini alırken tüm yörünge boyunca tek bir $\boldsymbol{\epsilon}$ sondasını sabit mi tutmalıyız, yoksa her adımda taze bir $\boldsymbol{\epsilon}_n$ mi çekmeliyiz?

<!--en:94dfc910-->
- **Taze sondalar ($\text{SD} \propto 1/\sqrt{N}$):** Bağımsız adım hataları ortalanarak sönümlenir (standart sapma $N=10$ için $1.7$ düzeyinden $N=1000$ için $0.17$ düzeyine iner), ancak ODE sağ tarafına beyaz gürültü enjekte ederek uyarlamalı adım büyüklüğü denetleyicilerini bozar.

<!--en:70f3774d-->
- **Sabit sonda (FFJORD standardı):** $\boldsymbol{\epsilon}$ vektörünü sabit tutmak genişletilmiş ODE'yi RK45 ve eşlenik geri yayılımı için deterministik ve düzgün tutarken mini yığın SGD'si $O(1)$ sonda varyansını örnekler ve eğitim yinelemeleri üzerinden ortalar.

<!--en:30c238e5-->
::: {.slide title="Tersinir Artık Bloklar ve Sürekli Akışlar"}

<!--en:d2e8dcc7-->
[Ayrık Büzülme Serileri]{.kicker}

<!--en:c32ff1ee-->
$h \to 0$ sürekli limitini almak yerine $F(\mathbf{x}) = \mathbf{x} + \mathbf{g}(\mathbf{x})$ ayrık artık adımlarını korursak ne olur?

<!--en:8a783be6-->
- **Banach büzülme tersinirliği ($c < 1$):** $\mathbf{g}$ fonksiyonu $c = \|\mathbf{J}_{\mathbf{g}}\|_2 < 1$ Lipschitz sabitine sahipse (spektral normalleştirme), $\mathbf{x} = \mathbf{y} - \mathbf{g}(\mathbf{x})$ bir büzülme gönderimidir ve $F$ fonksiyonunu tersi sabit nokta yinelemesiyle $c^k$ geometrik hızında hesaplanan küresel bire bir örten bir dönüşüm yapar.

<!--en:f9e34fbb-->
- **Kuvvet serisi log-determinantı (i-ResNet):** $\|\mathbf{J}_{\mathbf{g}}\|_2 \le c < 1$ olduğunda $\log(1 + \lambda_i)$ ifadesini $\mathbf{J}_{\mathbf{g}}$ özdeğerlerinde açmak ayrık log-determinantı sonsuz bir iz serisi olarak yazar:
  $$\log\det(\mathbf{I} + \mathbf{J}_{\mathbf{g}}) = \sum_{k=1}^\infty \frac{(-1)^{k+1}}{k}\operatorname{tr}\!\left(\mathbf{J}_{\mathbf{g}}^k\right)$$

<!--en:87249839-->
- **Sürekli akışlar neden kazanır:** Ayrık tersinir bir ResNet $\|\mathbf{J}_{\mathbf{g}}\|_2 < 1$ kısıtını dayatmak ve kuvvet serisini kesmek için katman başına $K$ ardışık VJP ödemek zorundayken sürekli normalleştirici akış hiçbir Lipschitz üst sınırı olmadan **yalnızca $k = 1$ doğrusal iz terimine**, yani $h\operatorname{tr}(\mathbf{J})$ değerine ihtiyaç duyar.

<!--en:a0363035-->
::: {.slide title="Yol Boyu Maliyet Eşlenikleri ve Kinetik Enerji Düzenlileştirmesi"}

<!--en:9ec76c86-->
[Eşlenik ODE'sinin Genişletilmesi]{.kicker}

<!--en:54cd0d73-->
Uygulamada sürekli normalleştirici akışlar düz ve katı olmayan yörüngeleri teşvik etmek amacıyla $\ell_T(\mathbf{x}(T))$ uç kaybını $\mathcal{L} = \ell_T(\mathbf{x}(T)) + \int_0^T \ell(\mathbf{x}(t), \boldsymbol{\theta}, t)\,dt$ yol boyu integral cezasıyla zenginleştirir:

<!--en:e453a38a-->
- **Yol boyu kaynak terimli eşlenik ODE'si:** Varyasyonel ispatı genişletmek, geri geçiş boyunca sürekli duyarlılık enjekte eden bir kaynak olarak $-\nabla_{\mathbf{x}}\ell(\mathbf{x}(t), \boldsymbol{\theta}, t)$ terimini ekler:
  $$\dot{\mathbf{a}}(t) = -\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right)^{\!\top}\mathbf{a}(t) - \nabla_{\mathbf{x}}\ell(\mathbf{x}(t), \boldsymbol{\theta}, t), \qquad \mathbf{a}(T) = \nabla\ell_T(\mathbf{x}(T))$$

<!--en:c16d833e-->
- **Kinetik enerji ve Jacobi Frobenius düzenlileştirmesi (RNODE):** $\ell(\mathbf{x}, \boldsymbol{\theta}, t) = \|\mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)\|^2 + \lambda\|\mathbf{J}(\mathbf{x}, t)\|_F^2$ cezasını uygulamak kıvrımlı ve katı yörüngeleri önler, uyarlamalı çözücü değerlendirmelerini mertebelerce azaltır.

<!--en:2bf2e644-->
::: {.slide title="Kavram Kontrolü: İfade Gücü, Eşlenikler ve Yoğunluklar"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:5301bcce-->
Sinirsel ODE'ler ve sürekli normalleştirici akışlar konusundaki kavrayışınızı sınayın:

<!--en:acdd2a93-->
1. **1B akış engeli:** 1 katmanlı bir $x \mapsto x - 3x = -2x$ artık bloğu gerçel doğrunun yönünü ters çevirebiliyorken $\mathbb{R}$ üzerindeki hiçbir Lipschitz $\dot{x} = f(x, t)$ Sinirsel ODE'si neden $(-1, 1) \mapsto (2, -2)$ gönderimini gerçekleştiremez?

<!--en:179fb183-->
2. **Kontrol noktası alma ve geriye doğru integral:** $T = 1$ boyunca hızlı sönümlenen bir $\lambda = 50$ moduna sahip bir sistemde aktivasyon kontrol noktası alma neden kararlı kalırken durumun geriye doğru yeniden entegre edilmesi `float64` hassasiyetinin 16 basamağının tamamını kaybeder?

<!--en:dbfb637a-->
3. **İz tahmin edicisi seçimi:** Köşegen bir $\mathbf{J} = \mathrm{diag}(c_1, \ldots, c_d)$ Jacobi matrisi için tek bir **Rademacher** Hutchinson sondasının, yani $\boldsymbol{\epsilon}^\top\mathbf{J}\boldsymbol{\epsilon}$ tahmininin varyansı nedir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:45690742-->
1. 1B uzayda sırayı tersine çevirmek için $-1$ ve $+1$ noktalarının sürekli yörüngelerinin bir ara $s \in (0, T)$ anında kesişmesi gerekir; bu ise Picard-Lindelöf tekliğini ihlal eder. $hL = 3 > 1$ olan ayrık bir adım tek sıçrayışta orijinin karşı tarafına atlar.

<!--en:f71290ac-->
2. Kontrol noktası alma durumları ileri geçiş boyunca kaydeder ve kısa parçaları yalnızca zamanda **ileriye** doğru yeniden hesaplar ($e^{-50\Delta t}$ hataları daraltır); $e^{+50T} \approx 5 \times 10^{21}$ çarpanının yuvarlama hatalarını patlattığı geri yönde hiçbir zaman integral almaz.

<!--en:18858dd5-->
3. **Sıfırdır.** Köşegen bir matriste tüm $i \ne j$ için $S_{ij} = 0$ olur ve $\sum_i \epsilon_i^2 c_i = \sum_i (\pm 1)^2 c_i = \sum_i c_i = \operatorname{tr}(\mathbf{J})$ ifadesi tek bir Rademacher sondasında bile tam sonucu verir.

<!--en:e58b2a6d-->
::: {.slide title="Özet: Sinirsel ODE'ler, Eşlenik Durum Yöntemi ve Sürekli Akışlar"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:043dda0e-->
| Bileşen | Sürekli Denklem | Hesaplama Maliyeti ve Pratik Ödünleşim |

<!--en:21023a7a-->
| **Sinirsel ODE ileri gönderimi** | $\mathbf{x}(T) = \mathbf{x}_0 + \int_0^T \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}(t), t)\,dt$ | Bire bir örten $\Phi_T$ gönderimi; gerçek bir akış öğrenmek için hassas çözücü (RK4) veya doğrudan regresyon gerekir |

<!--en:d446f1bf-->
| **Sürekli eşlenik ODE'si** | $\dot{\mathbf{a}}(t) = -\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right)^\top\mathbf{a}(t)$, $\mathbf{a}(T) = \nabla\ell(\mathbf{x}(T))$ | Duyarlılığı adım başına 1 VJP ile geriye yayar; $e^{\lambda T}$ sapmasını önlemek için ileri kontrol noktası kullanın |

<!--en:d0958aa9-->
| **Parametre gradyanı** | $\frac{\partial\mathcal{L}}{\partial\boldsymbol{\theta}} = \int_0^T \left(\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\right)^\top\mathbf{a}(t)\,dt$ | Euler boyunca geri yayılım ayrık program için tamdır ve akış gradyanına $O(h)$ yakınlıktadır |

<!--en:8d2cec5d-->
| **Anlık log-yoğunluk** | $\frac{d}{dt}\log p_t(\mathbf{x}(t)) = -\operatorname{tr}\!\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right) = -\nabla\cdot\mathbf{f}$ | $O(d^3)$ ayrık Jacobi determinantlarının yerine izin 1B yol integralini koyar |

<!--en:f671b1a5-->
| **Hutchinson izi (FFJORD)** | $\operatorname{tr}(\mathbf{J}) = \mathbb{E}\!\left[\boldsymbol{\epsilon}^\top\mathbf{J}\boldsymbol{\epsilon}\right]$ ($\epsilon_i \in \{\pm 1\}$) | Adım başına 1 VJP ile yansız iz; Rademacher sondaları köşegen varyansını ortadan kaldırır |
