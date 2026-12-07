<!--en:321a9f76-->
# Otomatik Türev Alma

<!--en:0648fb11-->
Kitabın Temeller kısmı boyunca her gradyan, çerçevenin otomatik türev alma motoruna yapılan tek bir çağrıdan geldi. Bir önceki bölüm bu çağrının matematiksel olarak ne hesapladığını gösterdi: bir ağın türevi her katmandan birer tane gelen Jacobi matrislerinin çarpımıdır ve bu matrisleri hangi sırayla çarptığımız maliyeti belirler. Ancak gerçek bir program düzenli bir matrisler listesi değil; toplamalar, çarpmalar ve fonksiyon çağrılarından oluşan bir dizidir. Bir çerçeve sıradan kodun içinden bu çarpanları nasıl çıkarır ve onları ucuz olan sırayla nasıl çarpar?

<!--en:1631e647-->
Ucuz sıranın ne kadar tasarruf sağladığı modern bir ağ üzerinde su götürmez biçimde görülür. Tek bir skaler $\ell$ kaybı üreten $10^8$ parametreli bir modeli düşünelim. Her eğitim adımı $\ell$ kaybının $10^8$ parametrenin tamamına göre türevine ihtiyaç duyar. Doğrudan sonlu farklar yaklaşımı her seferinde bir parametreyi azıcık oynatır, ağı yeniden çalıştırır ve $\ell$ içindeki değişimi bu oynama miktarına böler. Bu da adım başına $10^8$ çalıştırma demektir. Çalıştırma başına 10 ms sürede tek bir gradyanı hesaplamak $10^6$ s, yani yaklaşık on iki gün sürerdi; üstelik adım büyüklüğü seçimi yine de kesme ve yuvarlama hataları katardı. Geri yayılım ise $10^8$ türevin tamamını, kayan nokta yuvarlamasına kadar tam doğrulukla, yaklaşık üç ileri çalıştırma maliyetine, yani kabaca 30 ms içinde döndürür. Bu bölüm söz konusu $10^8$ çarpanının nereye gittiğini açıklar.

<!--en:ed16a9dd-->
Temel fikir şaşırtıcı ölçüde yalındır: Jacobi matrislerinin bir çarpımı iki uçtan da hesaplanabilir. Girdi ucundan başlandığında her geçiş tek bir girdi yönünü ileriye taşır; dolayısıyla $10^8$ girdi $10^8$ geçiş ister. Kayıp ucundan başlandığında ise her geçiş tek bir çıktı yönünü geriye taşır ve skaler bir kaybın yalnızca tek bir çıktısı vardır.

<!--en:625eb165-->
:numref:`sec_autograd` içinde bir derin öğrenme çerçevesinde her iki kipin nasıl çağrıldığını görmüştük. Burada kaputu açıyoruz. Birkaç düzine Python satırında ileri kipi ve ters kipi sıfırdan kuracak, gerçek türevleri döndürdüklerini kanıtlayacak, bir geri geçişi elle izleyecek ve her kipin maliyetini ölçeceğiz. Ardından bir yön boyunca ikinci mertebeden eğriliği hesaplamak ve çözücünün kendisi üzerinden türev almaksızın bir denklemin çözümünün türevini almak üzere iki kipi bileştireceğiz. İki temel çıkarım diğerlerinin üzerinde öne çıkar: bir programı *ikili sayılar* üzerinde çalıştırmak türevleri otomatik olarak verir (bölümün tek önermesi) ve ileri kip girdi yönü başına bir tarama, ters kip ise çıktı yönü başına bir tarama gerektirmek üzere her tarama programı bir kez çalıştırmanın yalnızca küçük bir katına mal olur. İlk okumadaki okurlar :numref:`subsec_mdl-composing-products` başlığını ikinci bir okumaya bırakabilir.

<!--en:1f40d413-->
Tartışmayı üç küçük ortak örnek somutlaştıracaktır: bölümün gradyanı softmax olan $\ell(\mathbf x)=\log\sum_j e^{x_j}$ log-sum-exp fonksiyonu; bir önceki bölümdeki $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ düzlem dönüşümü; ve baştan sona elle izlenebilecek kadar küçük olan $y=(uv+u)^2$ polinom ifadesi.

<!--en:857f9054-->
Bu bölüm boyunca aşağıdaki içe aktarmaları kullanıyoruz.

<!--en:7286bb23-->
## İleri Kip ve İkili Sayılar

<!--en:12712f02-->
### İkili Sayılar

<!--en:c9c7c82f-->
Ayarlanacak hiçbir adım büyüklüğü olmadan ve önceden $f'$ için hiçbir sembolik formül yazmadan, tek bir çalıştırmadan bir programın hem değerini hem de türevini elde etmek istiyoruz. İşin sırrı gerçel sayıların son derece küçük bir genişlemesindedir. Sıfırdan farklı olan ama karesi sıfırlanan yeni bir $\varepsilon$ simgesi ekleriz:

<!--en:227df8ba-->
Yalnızca bu tek kuralla, *ikili sayılar* adı verilen $a+b\varepsilon$ biçimindeki ifadelerle olağan cebir kurallarını kullanarak hesap yaparız. :numref:`sec_mdl-single_variable_calculus` içindeki her türev alma kuralı ikinci mertebeden terimleri atarak çalışır; $\varepsilon^2=0$ koymak ise bu atma işlemini doğrudan aritmetiğin içine yerleştirir.

<!--en:0b154256-->
Bu kuralı $3+\varepsilon$ sayısına uyguladığımızda ne olduğuna bakalım. Karesini ve küpünü aldığımızda şunları buluruz:

<!--en:fb75e3df-->
$\varepsilon$ katsayılarına dikkat edin: $6$ ve $27$, $x=3$ noktasında sırasıyla $x^2$ ve $x^3$ fonksiyonlarının türevleridir. Hiçbir türev kuralı çağırmadık; türevler doğrudan çarpma işleminin içinden çıktı. Aynı durum her çarpım için geçerlidir. İki ikili sayıyı çarpıp $\varepsilon^2$ terimini düşürmek şu sonucu verir:

<!--en:197effbc-->
$b$ ve $d$, değerleri $a$ ve $c$ olan iki niceliğin türevleriyse $ad+bc$ onların çarpımının türevidir. İkili sayıların çarpımı doğrudan çarpım kuralının kendisidir.

<!--en:37da98d4-->
Kuşkucu bir okur, hiçbir sayının hem sıfırdan farklı olup hem de karesinin sıfır olamayacağına itiraz edebilir. Hiçbir gerçel sayı bunu sağlayamaz elbette, ama bir matris kolayca sağlar. $\varepsilon=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$ alalım. Bu durumda $\varepsilon^2=\mathbf 0$ olur, $a+b\varepsilon$ ikili sayısı $2\times2$ boyutlu $\left(\begin{smallmatrix}a&b\\0&a\end{smallmatrix}\right)$ matrisine dönüşür ve olağan $\left(\begin{smallmatrix}a&b\\0&a\end{smallmatrix}\right)\left(\begin{smallmatrix}c&d\\0&c\end{smallmatrix}\right)=\left(\begin{smallmatrix}ac&ad+bc\\0&ac\end{smallmatrix}\right)$ matris çarpımı :eqref:`eq_mdl-dual-mul` kuralını bire bir yeniden üretir. Tıpkı karmaşık sayıların düzlemdeki döndürme ve ölçeklemeler kadar somut olması gibi, ikili sayılar da $2\times2$ matrisler kadar somuttur.

<!--en:741a785b-->
Gerçek programlar $\sin$, $\exp$ ve $\log$ gibi ilkel fonksiyonları da çağırır. $a$ etrafındaki Taylor serisiyle verilen bir $\varphi$ fonksiyonunda seriye $a+b\varepsilon$ koymak $(b\varepsilon)^2$ ve sonrasındaki her terimi yok ederek geriye yalnızca doğrusal yaklaşıklamayı bırakır:

<!--en:ca831bcd-->
Böylece $e^{a+b\varepsilon}=e^a+e^a b\,\varepsilon$ ve $\sin(a+b\varepsilon)=\sin a+(\cos a)\,b\,\varepsilon$ bağıntıları doğrudan cebirin kendisinden zorunlu olarak çıkar. Analitik olmak yerine $a$ noktasında yalnızca türevlenebilir olan bir temel fonksiyon için yukarıdaki formülü ikili sayılar üzerindeki etkisinin tanımı olarak benimseriz. Her iki durumda da $\varepsilon$ bileşeni zincir kuralına uyar: argümanın gelen $b$ türevi, $\varphi'(a)$ yerel türeviyle çarpılır.

<!--en:6b5f4848-->
**Önerme (ikili sayılar türev hesaplar).** *$f$, sabitler, birim fonksiyon, toplamlar, çarpımlar ve ($\sin$, $\exp$, $\log$ gibi) $\varphi$ temel fonksiyonlarından kurulan bir ifade olsun. $f$ ifadesi $x$ noktasında hesaplandığında her temel fonksiyonun aldığı argümanda ($\log$ için pozitif bir argümanda) türevlenebilir olduğunu varsayalım. Bu durumda aynı ifadeyi $x+\varepsilon$ ikili sayısı üzerinde hesaplamak şu sonucu verir:*

<!--en:e49bb84e-->
**İspat.** İfade üzerinde yapısal tümevarımla ilerleriz. Bir $c$ sabiti $c+0\varepsilon$, birim fonksiyon ise $x+1\varepsilon$ olarak temsil edilir; dolayısıyla $\varepsilon$ bileşenleri kendi türevleri olan $0$ ve $1$'dir. Şimdi iki alt ifadenin $g(x+\varepsilon)=g(x)+g'(x)\varepsilon$ ve $h(x+\varepsilon)=h(x)+h'(x)\varepsilon$ koşullarını sağladığını varsayalım. Toplamlarının $\varepsilon$ bileşeni $g'+h'=(g+h)'$ olur. :eqref:`eq_mdl-dual-mul` gereği çarpımlarının $\varepsilon$ bileşeni $g'h+gh'=(gh)'$ olur. Son olarak $g$ ifadesine bir $\varphi$ temel fonksiyonu uygulamak, $a=g(x)$ ve $b=g'(x)$ ile yukarıdaki kural uyarınca $\varphi'(g(x))\,g'(x)=(\varphi\circ g)'(x)$ biçimindeki $\varepsilon$ bileşenini üretir. Alt ifadeleri birleştirmenin her yolu bu özelliği koruduğundan tam ifade :eqref:`eq_mdl-dual-eval` bağıntısını sağlar. $\blacksquare$

<!--en:6948668f-->
Bir programın türevini almak için onu $x+\varepsilon$ üzerinde çalıştırıp çıktının $\varepsilon$ bileşenini okumamız yeterlidir. Döngüler ve dallanmalar içeren programlar da kendiliğinden ele alınır: herhangi bir sabit girdi için program tam bu biçimde bir ifade olan tek bir somut temel işlemler dizisi yürütür ve ikili sayı çalıştırması o yürütme yolunun türevini alır (:numref:`subsec_autograd_control_flow` bunu çerçevelerde gösterir). Bununla birlikte sonucun yürütülen yolun türevi olduğuna ve ancak yakındaki tüm girdiler aynı dalları izliyorsa $f'(x)$ değerine eşit olacağına dikkat edin. `x != 0` ise `x`, aksi halde `0.0` döndüren bir program birim fonksiyonu hesaplar; ne var ki $x=0$ noktasında sabit dalı yürüttüğünden ikili sayı çalıştırması eğimi $0$ olarak bildirir. Bu durum, :numref:`subsec_mdl-nonsmooth-training` içinde $\mathrm{ReLU}(x)-\mathrm{ReLU}(-x)$ örneğinde karşılaştığımız başarısızlığın aynısıdır. Girdinin buradaki değeri $1$ olan $\varepsilon$ bileşenine *tohum* denir. $f'$ için hiçbir sembolik ifade kurulmaz ve hiçbir adım büyüklüğü seçilmez; tek hata kayan nokta yuvarlamasıdır.

<!--en:eacd806e-->
### İleri Kip Motoru

<!--en:7d348b44-->
Operatör aşırı yükleme bu cebiri doğrudan koda dönüştürür. Aşağıdaki `Dual` sınıfı bir $a$ değerini, *teğet* adını verdiğimiz ve bir $v$ niceliği için $\dot v$ ile gösterdiğimiz $b$ türev bileşeniyle birlikte saklar. `*` operatörü için :eqref:`eq_mdl-dual-mul` kuralını gerçekleştirir ve `sin`, `exp` ile `log` fonksiyonlarını temel fonksiyon kuralıyla donatır. Sınıf düzeyindeki `ops` sayacı kaç temel işlemin yürütüldüğünü sayar; bunu :numref:`subsec_mdl-cost-asymmetry` içinde maliyeti ölçmek için kullanacağız.

<!--en:574827a6-->
$1.3+\varepsilon$ girdisini vererek `Dual` sınıfını $x=1.3$ noktasında $f(x)=\sin(x^2)+e^x$ üzerinde sınayalım ve $\varepsilon$ bileşenini elle türetilen $f'(x)=2x\cos(x^2)+e^x$ türeviyle karşılaştıralım:

<!--en:a240c9e2-->
Tek bir çalıştırma hem $4.6622$ fonksiyon değerini hem de yazdırılan her basamakta analitik formülle eşleşen $3.360101$ türevini döndürür.

<!--en:90a10706-->
Ancak tek değişkenli bir örnek ileri kipin temel kısıtını gizler. Gradyanı $\partial\ell/\partial x_j=e^{x_j}/\sum_k e^{x_k}=p_j$ softmax vektörü olan log-sum-exp fonksiyonunu üç boyutlu $\mathbf x=(1,-0.5,2)$ girdisinde ele alalım. İleri kipin bu tam gradyanı elde etmek için kaç geçişe ihtiyacı vardır? $j$. girdiye $1$, diğer tüm girdilere $0$ tohumu vermek çıktının $\varepsilon$ bileşeninde yalnızca tek bir $\partial\ell/\partial x_j$ kısmi türevini verir, başka hiçbir şey vermez.

<!--en:4f9c4181-->
Üç geçiş gerekir. Her geçiş aynı $2.371539$ değerini yeniden hesaplar ve yalnızca tek bir softmax elemanını ($0.253716$, $0.056612$ veya $0.689672$) kurtarır. Daha genel olarak $n$ girdi üzerindeki bir gradyan $n$ geçiş gerektirir. Girişteki $10^8$ parametreli ağda bu bizi doğrudan programın $10^8$ kez çalıştırılmasına geri götürür. İleri kip sonlu fark adım büyüklüğünü ortadan kaldırır ama çalıştırma sayısını azaltmaz.

<!--en:63962663-->
### Vektör Teğetleri ve Jacobi Sütunları

<!--en:7c11e887-->
Şimdi $m\times n$ boyutlu $\mathbf J$ Jacobi matrisine sahip vektör değerli bir $\mathbf f:\mathbb R^n\to\mathbb R^m$ dönüşümünü ele alalım. Tek bir ileri geçiş ne hesaplar? Girdilere keyfi bir $\mathbf v$ yönüyle tohum verdiğimizi, yani $j$. girdiyi $x_j+v_j\varepsilon$ yaptığımızı varsayalım. Önermemizi $t\mapsto f_i(\mathbf x+t\mathbf v)$ tek boyutlu kesitine uygulamak, $i$. çıktının $f_i(\mathbf x)+(\nabla f_i\cdot\mathbf v)\,\varepsilon$ biçiminde ortaya çıktığını gösterir. Dolayısıyla $m$ çıktının tamamındaki $\varepsilon$ bileşenlerini bir araya toplamak, *Jacobi–vektör çarpımı* (JVP) olarak bilinen $\mathbf J\mathbf v$ vektörünü üretir. $\mathbf v$, $j$. standart baz vektörü $\mathbf e_j$ seçildiğinde JVP çarpımı $\mathbf J$ matrisinin $j$. sütununu çekip çıkarır. Tek bir ileri geçiş tek bir girdi yönünü tüm dönüşüm boyunca taşır.

<!--en:cc2575ea-->
Bunu $(0.5,0.5)$ noktasındaki $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ düzlem dönüşümü üzerinde doğrulayalım. $i$. satırı $i$. çıktının kısmi türevlerini tutan Jacobi matrisi şöyledir:

<!--en:7c90f53d-->
Önce $\mathbf e_1$, ardından $\mathbf e_2$ tohumuyla çalıştırılan iki ileri geçiş bu matrisin iki sütununu geri verir.

<!--en:df092509-->
`Dual` sınıfında teğeti skaler olmaya zorlayan hiçbir şey olmadığına dikkat edin. $x$ girdisine $(1,0)$ vektör teğetini ve $y$ girdisine $(0,1)$ vektör teğetini verirsek her işlem iki girdi yönünü aynı anda ilerletir ve $i$. çıktının teğeti $\mathbf J$ matrisinin $i$. satırı olur. Peki tek bir geçiş matrisin tamamını kurtarabilir mi?

<!--en:5da44a95-->
Kurtarabilir ama sağladığı tasarruf yanıltıcıdır. Artık her teğet işlemi $n$ uzunluklu diziler üzerinde çalıştığından, söz konusu tek geçiş skaler bir geçişin yaklaşık $n$ katı kadar aritmetik işlem yapar. Geçiş saymak ile aritmetik işlem saymak aynı şey değildir; aritmetiği :numref:`subsec_mdl-cost-asymmetry` içinde doğrudan ölçeceğiz. $10^8$ girdili skaler bir kayıp için ileri kip ya $10^8$ skaler geçiş ya da $10^8$ uzunluklu teğetler taşıyan tek bir geçiş ister. Her iki yolda da toplam iş yükü programın $n$ kez çalıştırılmasıyla orantılı büyür.

<!--en:bc687f26-->
## Ters Kip ve Şerit

<!--en:85c480ff-->
### Tek Çarpımın İki Sırası

<!--en:3c0d36da-->
$n$ çarpanını ortadan kaldırmak için türevler zincirini ters sırayla çarpmamız gerekir. :numref:`sec_mdl-matrix-calculus` içinde $K$ adımlı bir $\mathbf f=\mathbf f_K\circ\cdots\circ\mathbf f_1$ programının Jacobi matrisinin adım Jacobi matrislerinin çarpımı olduğunu görmüştük:

<!--en:eaba6426-->
ayrıca bu çarpımın parantezlenme biçiminin maliyeti belirlediğini de incelemiştik: soldan bir satır vektörüyle çarpılan $1000$ genişlikli üç katmanda soldan parantezleme $3\times10^6$ çarpma gerektirirken, sağdan parantezleme $2\times10^9$ çarpma ister (:numref:`fig_mdl-cal-jacobian-chain-order`). Bir otomatik türev alma motoru bu Jacobi matrislerini hiçbir zaman açıkça bellekte kurmaz. Bunun yerine bir tohum vektörünü adım adım ilerletir. İleri kip sağdan bir $\mathbf v$ sütun yönünü, ters kip ise soldan bir $\mathbf u^\top$ satır vektörünü çarpar:

<!--en:3e2a583c-->
En baştan itibaren bir tohum vektörü bulunduğundan her adım bir matris–ma-tris çarpımı değil, bir matris–vektör çarpımıdır. Soldaki düzende bir girdi yönü ileriye doğru ilerleyerek $\mathbf J\mathbf v$ JVP çarpımını üretir. Sağdaki düzende ise bir çıktı yönü geriye doğru ilerleyerek $\mathbf J$ satırlarının $\mathbf u$ ağırlıklı doğrusal birleşimi olan $\mathbf u^\top\mathbf J$ *vektör–Jacobi çarpımını* (VJP) üretir. $\mathbf u=\mathbf e_i$ seçmek $\mathbf J$ matrisinin $i$. satırını çekip çıkarır.

<!--en:5f2e9d3f-->
Otomatik türev almanın temel maliyet kuralı bu simetriden doğar. İleri kip girdi yönü başına bir tarama, ters kip ise çıktı yönü başına bir tarama gerektirir ve her tarama programı bir kez hesaplamaya kıyasla yalnızca küçük bir sabit çarpan maliyetindedir. $+,-,\times,\div$ işlemlerinden kurulan programlar için Baur ve Strassen, tüm kısmi türevleri birlikte hesaplamanın en fazla programın kendi işlem sayısının sabit bir katı (hangi işlemlerin sayıldığına bağlı olarak üç ile beş katı arasında) sürdüğünü kanıtlamıştır :cite:`Baur.Strassen.1983`. Skaler bir kaybın Jacobi matrisi $1\times n$ boyutludur, yani tek bir satırdır; dolayısıyla $1$ tohumuyla başlatılan tek bir ters tarama tüm gradyanı bir çırpıda döndürür. :numref:`fig_mdl-cal-jacobian-shapes` bu kuralı matris şekilleri üzerinden gösterir.

<!--en:2081d8d7-->
![Daha ucuz kipi Jacobi matrisinin şekli belirler. Skaler bir kaybın $1\times n$ Jacobi matrisi vardır: tek satır, tek VJP, tek geri geçiş. Tek girdili bir dönüşümün $m\times 1$ Jacobi matrisi vardır: tek sütun, tek JVP, tek ileri geçiş. Tam bir $m\times n$ Jacobi matrisi daha ucuz kiple $\min(m,n)$ geçişe mal olur.](../img/mdl-cal-jacobian-shapes.svg)

<!--en:256bd843-->
İki kip bire bir aynı matris çarpımını zıt uçlardan hesaplar. Hangi ucun kazanacağı yalnızca $\mathbf J$ matrisinin şekline bağlıdır: daha ucuz olan kip, tohum sayısı kısa kenarla eşleşen moddur. Tek bir skaler çıktısı ve milyonlarca ya da milyarlarca parametresi olan bir sinir ağı kaybı, hayal edilebilecek en dengesiz Jacobi matrisine sahiptir.

<!--en:4d903979-->
### Şerit

<!--en:f2777096-->
İleri kip ile ters kip temelden farklı iki niceliği ilerletir. $x$ girdisini $y$ çıktısına götüren bir programda bir $v$ ara değişkeninin $\dot v$ teğeti, girdi $\dot x$ yönünde hareket ettiğinde $v$ değerinin ne kadar hızlı değiştiğini ölçer. Buna karşılık :numref:`sec_mdl-chain-rule-graphs` içinde tanıtılan $\bar v$ *eşlenik türevi*, $v$ düğümünden $y$ çıktısına giden tüm yollar üzerinden toplanan nihai $y$ çıktısının $v$ değişkenine göre tam türevidir. Bir teğet yalnızca $v$ *öncesindeki* adımlara bağlıyken, bir eşlenik türev $v$ *sonrasındaki* adımlara bağlıdır. Örneğin $v=3x$ ile $y=v^2$ hesabında aşağıdan gelen $\dot v=3\dot x$ ve yukarıdan gelen $\bar v=2v$ olur.

<!--en:96343d67-->
Bu asimetri her kipin nasıl çalıştırılacağını belirler (:numref:`fig_mdl-cal-fwd-vs-rev`). Teğetler değerlerle aynı yönde ilerlediğinden ileri kip programın kendisiyle birlikte tek bir geçişte tamamlanır; `Dual` sınıfının geçmiş ara değerleri hatırlamasına hiç gerek yoktur. Oysa eşlenik türevler yürütme akışının tersine ilerler: bir düğümün eşlenik türevini hesaplamak onu tüketen her düğümün eşlenik türevini gerektirir ve bunlar ancak program çıktısına ulaştıktan sonra var olur. Bu nedenle ters kip iki aşamada çalışır. Önce her temel işlemi kaydederek programı ileri doğru çalıştırır; ardından bu kaydı tersten oynatır. Bu kayda, :citet:`Wengert.1964` tarafından ileri kip için tanıtılan temel işlemler listesine atıfla *şerit* veya Wengert listesi denir; listeyi tersine çevirmek :citet:`Linnainmaa.1970` tarafından tanıtılan ters kipi verir.

<!--en:a626b35d-->
![$x\to a\to b\to\ell$ zinciri üzerinde ileri ve ters kip. Her ikisi de zinciri soldan sağa hesaplar (gri çizgiler). İleri kip (üst panel) tarama başına bir girdi yönü olmak üzere değerlerle birlikte $\dot v$ teğetlerini taşır. Ters kip (alt panel) önce zinciri çalıştırır, ardından tarama başına bir çıktı yönü olmak üzere $\bar\ell=1$ tohumundan geriye doğru $\ell$ kaybının $v$ değişkenine göre tam türevleri olan $\bar v$ eşlenik türevlerini taşır; skaler bir kayıp için bu tek tarama tüm gradyandır.](../img/mdl-cal-fwd-vs-rev.svg)

<!--en:6767a7ab-->
Yaklaşık kırk satırlık Python koduyla çalışan bir ters kip motoru kurabiliriz. Şeritteki her düğüm kendi ileri değerini, ebeveyn düğümlerini ve küçük bir geri geçiş kapanışını saklar. Düğümün kendi $g$ eşlenik türevi verildiğinde bu kapanış, düğümün katkısını her ebeveynin eşlenik türevine ekler: $c=a+b$ için her iki ebeveyne $g$ eklerken, $c=ab$ için $\bar a$ üzerine $b\,g$ ve $\bar b$ üzerine $a\,g$ ekler. `backprop` fonksiyonu her düğüm kendi ebeveynlerinden sonra gelecek biçimde çizgeyi topolojik olarak sıralar, çıktı eşlenik türevine $1$ tohumunu verir ve kapanışları ters sırayla çağırır. Tıpkı `Dual` gibi bu sınıf da hem ileri hem geri adımlar boyunca bir `ops` sayacı tutar.

<!--en:02af19cd-->
`Var` sınıfı yalnızca `+` ve `*` işlemlerini gerçekleştirse de bu kadarı bile üçüncü ortak örneğimiz olan $y=(uv+u)^2$ için yeterlidir. Kodu çalıştırmadan önce $u=2$, $v=-3$ noktasında tüm ters taramayı elle izleyelim. İleri geçiş üç temel işlemi kaydeder: $t=uv=-6$, ardından $r=t+u=-4$ ve son olarak $y=r\cdot r=16$. Ters tarama düğümleri $y,r,t,u,v$ gibi bir ters topolojik sırayla ziyaret ederek her düğümün ancak kendisine bağımlı tüm düğümlerden sonra işlenmesini güvence altına alır (`backprop` fonksiyonu $u$ öncesinde $v$ düğümünü ziyaret eder ki bu da aynı ölçüde geçerlidir). Her eşlenik türev kendi giden kenarları boyunca gelen katkıların toplamıdır ve her katkı tüketicinin eşlenik türevini yerel türevle çarpar:

<!--en:c7df6e3e-->
| düğüm | giden kenarlar ve katkıları | eşlenik türev |

<!--en:c12abaa9-->
| $y$ | yok: başlangıç tohumu | $\bar y=1$ |

<!--en:bc60dad5-->
| $r$ | $y=r\cdot r$ çarpımının her iki argümanı: $\bar y\,r+\bar y\,r$ | $\bar r=-8$ |

<!--en:5029bc4a-->
| $u$ | $r=t+u$ ve $t=uv$: $\bar r\cdot1+\bar t\cdot v$ | $\bar u=-8+24=16$ |

<!--en:965a9a41-->
$y=(uv+u)^2$ ifadesinin doğrudan türevini almak her iki yanıtı da doğrular: $\partial y/\partial u=2(uv+u)(v+1)=2(-4)(-2)=16$ ve $\partial y/\partial v=2(uv+u)\,u=2(-4)(2)=-16$. Çizgedeki iki noktada biriktirmenin ne kadar hayati olduğuna dikkat edin: $r$ son çarpımın her iki argümanını besler, $u$ ise hem $t$ hem de $r$ düğümünü besler (:numref:`fig_mdl-cal-tape-dag`). Toplamak yerine üzerine yazmak $\bar r=-4$ bırakırdı; $\bar r$ düzeltilse bile en son hangi kapanışın çalıştığına bağlı olarak $\bar u$ değerini $-8$ ya da $24$ olarak hatalı bırakırdı. Bir eşlenik türev tüm giden kenarlar üzerinden toplam aldığından (zincir kuralının yollar üzerinden toplamı), her geri geçiş kapanışı `+=` ile biriktirme yapmalıdır.

<!--en:e64de405-->
![$u=2$, $v=-3$ noktasında $y=(uv+u)^2$ şeridi. Her kutu düğümün ileri değerini, turuncu etiket ise onun eşlenik türevini, yani $y$ çıktısının o düğüme göre türevini gösterir. Çizge düz bir zincir değil bir elmastır: $u$ hem $t=uv$ hem de $r=t+u$ düğümünü, $r$ ise $y=r\cdot r$ çarpımının her iki argümanını besler; bu yüzden $r$ ve $u$ eşlenik türevleri ikişer katkının toplamıdır.](../img/mdl-cal-tape-dag.svg)

<!--en:ab1c3beb-->
Aynı ifadeyi `Var` ile kaydedip tek bir ters tarama çalıştırmak şu sonucu verir:

<!--en:20528c20-->
Bu değerler elle yaptığımız izlemedeki $\bar u$ ve $\bar v$ sonuçlarıyla bire bir eşleşir. Üretim düzeyindeki bir derin öğrenme çerçevesi aynı algoritmayı tensör ölçeğinde çalıştırır ve aynı iki türevi üretir:

<!--en:78224e75-->
Üretim düzeyindeki bir çerçeve bizim küçük `Var` motorumuzdan temel algoritmayı hiç değiştirmeyen üç pratik açıdan ayrılır. Birincisi, düğümleri skalerler yerine tam tensörler tutar; dolayısıyla her geri geçiş kapanışı, matris çarpımı için $\bar{\mathbf X}=\bar{\mathbf Y}\mathbf W^\top$ ve $\bar{\mathbf W}=\mathbf X^\top\bar{\mathbf Y}$ (:numref:`subsec_mdl-layer-vjp`) örneğinde olduğu gibi tam bir tensör işleminin VJP kuralını gerçekleştirir. İkincisi, her biri elle optimize edilmiş bir VJP kuralıyla eşleştirilen çok daha geniş bir temel işlemler kütüphanesine sahiptir. Üçüncüsü, çerçeveler hesaplama çizgesini iki yoldan biriyle kurar. *Hevesli şerit* (eager tape), tıpkı `Var` gibi program çalışırken işlemleri dinamik olarak kaydeder. *İzleyici* (tracer) ise işlem dizisini yakalamak üzere programı soyut yer tutucu girdiler üzerinde bir kez çalıştırır, her adım için doğrusallaştırılmış ileri kip kuralını kurar ve ardından bu dizinin devriğini alıp sırasını tersine çevirir. Her iki yol da bire bir aynı ters taramayı üretir. Bir sinir ağına uygulandığında bu ters kip taraması derin öğrenmenin *geri yayılım* adını verdiği işlemdir :cite:`Rumelhart.Hinton.Williams.ea.1988`.

<!--en:7e8a283f-->
PyTorch hevesli biçimde kayıt tutar: `requires_grad=True` bayraklı bir tensör üzerindeki her işlem çizgeye bir düğüm ekler ve `backward()` bu düğümleri tersten oynatır.

<!--en:a7dafd20-->
MXNet `autograd.record()` içinde hevesli biçimde kayıt tutar ve `backward()` kaydedilen çizgeyi tersten oynatır.

<!--en:f1393209-->
TensorFlow bir `GradientTape` bağlamı içinde hevesli biçimde kayıt tutar ve `tape.gradient` şeridi tersten oynatır.

<!--en:96ec8a30-->
JAX bir izleyicidir: `jax.grad` fonksiyonu izler ve devriği alınmış ters taramayı yürüten yeni bir Python fonksiyonu döndürür.

<!--en:3e2fc1b5-->
Çerçeveler ikili sayı önermesinin temel varsayımını da miras alır: her temel işlem kendisine ulaşan argümanda türevlenebilir olmalıdır. Uygulamada bu varsayımın en sık bozulduğu yer maskelemedir. Dolgulanmış bir vektörün gerçek elemanları üzerinden $\log x_i$ toplamını aldığımızı ve bir `where` işleminin dolgulu elemanları sıfıra eşitlediğini varsayalım. `where` zaten hesaplanmış iki değer arasından seçim yaptığından, $\log$ işlemi dolgu elemanı olan $x_2=0$ üzerinde yine de çalışır. İleri geçiş zarar görmez: $-\infty$ değeri atılır ve kayıp $\log 2\approx0.6931$ çıkar. Ancak ters taramada `where`, atılan dala $0$ eşlenik türevini gönderir ve $\log$ fonksiyonunun VJP kuralı bunu $1/0=\infty$ yerel türeviyle çarpar. Kayan nokta aritmetiğinde $0\cdot\infty$ çarpımı $0$ değil NaN verir.

<!--en:8de4e867-->
İlk satır, kayıp dolgulu elemana hiç bağlı olmadığı ve oradaki gerçek türev $0$ olduğu halde gradyanı $(0.5, \textrm{NaN})$ olarak bildirir. Tek bir NaN yerel bir kusurla sınırlı kalmaz: $x_2$ elemanının kaynak yönündeki her parametreye bulaşır. İkinci satır standart çözümü, yani *çift where* tekniğini gösterir. İçteki `where`, temel fonksiyon görmeden önce maskelenmiş elemanları zararsız bir değerle (burada $1$ ile) değiştirir; böylece hiçbir zaman sonsuz bir yerel türev oluşmaz ve gradyan $(0.5, 0)$ çıkar. Argümanı tanım kümesinin sınırından uzağa kırpmak da aynı işlevi görür. Aynı tuzak $0$ noktasında $\sqrt{x}$ fonksiyonunu ve dolayısıyla $\mathbf x=\mathbf 0$ noktasında $\sqrt{\sum_i x_i^2}$ biçiminde hesaplanan bir normu da bekler.

<!--en:ed05ecae-->
### Parametre Gradyanları

<!--en:97c95277-->
Şimdiye dek :eqref:`eq_mdl-ad-jacobian-product` Jacobi çarpımı ağın girdisine göre türevleri izledi; oysa eğitim ağın ağırlıklarına göre türevlere ihtiyaç duyar. Neyse ki ağırlık gradyanları, katman VJP kuralı (:numref:`subsec_mdl-layer-vjp`) sayesinde bire bir aynı ters taramanın içinden kendiliğinden çıkar. $d_k\times d_{k-1}$ şekilli $\mathbf W_k$ ağırlık matrisine sahip doğrusal bir $\mathbf h_k=\mathbf W_k\mathbf h_{k-1}$ katmanında bu kural şöyle yazılır:

<!--en:c4e74c98-->
yani yukarıdan gelen eşlenik türev ile aşağıdan saklanan aktivasyonun dış çarpımıdır. Sezgisel olarak bir ağırlık, hem kendi çıktısının kaybı ne kadar güçlü etkilediğiyle hem de girdi aktivasyonunun ne kadar büyük olduğuyla orantılı ölçüde önem taşır. Maliyet analizimiz açısından asıl önemli olan ise bu kuralın ne kadar aritmetik işlem gerektirdiğidir.

<!--en:a6a36849-->
$\bar{\mathbf h}_k\,\mathbf h_{k-1}^\top$ dış çarpımını oluşturmak, ileri $\mathbf W_k\mathbf h_{k-1}$ matris–vektör çarpımıyla aynı sayıda, yani $d_kd_{k-1}$ çarpma gerektirir. Eşlenik türevi bir önceki katmana indiren $\bar{\mathbf h}_{k-1}^\top=\bar{\mathbf h}_k^\top\mathbf W_k$ hesabı da bir $d_kd_{k-1}$ çarpma daha ister. Çarpma sayısı cinsinden ölçüldüğünde ters tarama yaklaşık olarak bir ileri geçişin iki katına, ileri geçiş ile ters taramanın toplamı ise yaklaşık üç ileri geçişe mal olur; bu da girişteki 30 ms rakamıyla bire bir örtüşür. Buna karşılık ileri kip, her tekil ağırlığı kendi başına ayrı bir girdi yönü olarak ele almak zorunda kalacağından yalnızca tek bir katman için bile $d_kd_{k-1}$ geçiş gerektirirdi. Hiçbir çerçevenin sinir ağlarını ileri kipte eğitmemesinin nedeni budur.

<!--en:5f7e7738-->
### İki Kipin Maliyeti

<!--en:8998dd7d-->
Her iki motoru da kendimiz kurduğumuzdan, asimptotik argümanlara dayanmak yerine işlem sayılarını doğrudan ölçebiliriz. $j=1,\ldots,200$ için $x_j=0.01\,j$ ile verilen $n=200$ girdi üzerinde $f(\mathbf x)=(\sum_j x_j^2)^2$ fonksiyonunu alalım. (`Dual` metotlarının kopyası olacak `exp` ve `log` kapanışlarını eklemeden) `Var` sınıfının doğrudan kaydedebilmesi için yalnızca $+$ ve $\times$ işlemlerinden kurulu bir polinom seçiyoruz. Gradyanı $\nabla f=4\bigl(\sum_jx_j^2\bigr)\mathbf x$ olup tek bir yalın hesaplama $2n+1=401$ temel işlem ($n$ kare alma, $n$ toplama ve son bir kare alma) çalıştırır. İleri kipin her biri $401$ işlemlik $200$ geçişe ihtiyaç duyacağı açıktır. Aşağıdaki çıktıyı okumadan önce durup ters kipin kaç işlem yapacağını tahmin edin.

<!--en:7964c23b-->
İleri kip $80{,}200=n(2n+1)$ işlem yürütürken, ters kip yalnızca $802=2(2n+1)$ işlem ($401$ ileri geçiş kaydı ve tarama sırasında $401$ geri geçiş kapanışı) yürüttü. Oran $100=n/2$ olup iki gradyan yazdırılan her basamakta uyuşur. Bu motorlarda geçiş sayıları $n$ çarpanıyla, işlem sayıları ise $n/2$ çarpanıyla ayrışır; $n=10^8$ ölçeğinde bu sonuç aynı küçük sabite kadar girişteki çarpanı geri verir.

<!--en:8e277217-->
İlk bakışta, ölçülen iki katlık oran daha önce aktardığımız üç katlık oranla çelişiyor görünebilir. Gerçekte çelişmez: çarpma işlemine ait kapanış kendi içinde iki çarpma yaptığı halde `Var.ops` her geri geçiş kapanışını tek bir işlem olarak sayar. Doğrudan skaler çarpmaları saymak ileri geçişteki $201$ çarpmaya karşılık ters taramada $402$ çarpma verir; dolayısıyla değer ile gradyanı birlikte hesaplamak, tıpkı doğrusal katmanda olduğu gibi tek başına değeri hesaplamanın üç katına mal olur. Eşlenik türevleri biriktiren toplamalar da dahil edildiğinde ters tarama $1204$ işleme ve toplam çarpan dörde çıkar; bu da hâlâ Baur–Strassen sınırının rahatlıkla içindedir.

<!--en:2a0a7821-->
Ters kip bu hız karşılığında bellekten ödün verir. Şerit, ters tarama tüketene dek kaydedilen $401$ ara değerin tamamını bellekte tutmak zorundadır; ileri kip ise tıpkı özgün program gibi yalnızca mevcut değerleri kendi teğetleriyle birlikte tutar.

<!--en:bddf54f6-->
### Gradyan Kontrol Noktalama

<!--en:d69166c9-->
Kaydedilmiş $T$ adımdan oluşan bir hesaplama, ters tarama onlara ulaşana dek $T$ ara değeri bellekte canlı tutar. Derin bir sinir ağında bu değerler yığındaki her örnek için her katmanın aktivasyonlarıdır ve yığın boyutunu ya da derinliği sınırlayan etken çoğu zaman aritmetik değil aktivasyon belleğidir.

<!--en:0ef3f644-->
En yalın çözüm şeridi $s$ adımlık parçalara bölmektir. İleri geçiş sırasında yalnızca her $s$. değeri, yani $T/s$ adet *kontrol noktasını* saklar ve aradaki her şeyi atarız. Ters tarama bir parçaya ulaştığında, kaydedilmiş kontrol noktasından başlayarak o parçanın $s$ adımını geçici bir şerit üzerine yeniden hesaplar, bu kısa şeridi geriye doğru tarar ve hemen bellekten siler. Herhangi bir anda bellekte yalnızca $T/s$ kontrol noktası ile $s$ uzunluğunda tek bir etkin parça bulunur. Bu iki terimi dengeleyecek $s$ seçimi tepe belleği en aza indirir:

<!--en:00293899-->
Minimum noktası ister $M'(s)=1-T/s^2=0$ eşitliğinden ister doğrudan $T/s+s\ge2\sqrt T$ aritmetik–geometrik ortalama eşitsizliğinden hemen bulunur. Artık tepe bellek hesaplama uzunluğuyla doğrusal değil, yalnızca karekökü hızında büyür. Her adım bir kez yeniden hesaplandığından ek işlem maliyeti yalnızca fazladan bir ileri geçiştir. $T=400$ için $s=1,5,10,20,100,400$ parça uzunlukları $M=401,85,50,40,104,401$ tepe bellek değerlerini verir ve minimuma $s=20=\sqrt{400}$ noktasında ulaşılır. $T=10^4$ olduğunda $s=100$ uzunluklu parçalar $10{,}000$ yerine yalnızca $200$ değer saklar :cite:`Chen.Xu.Zhang.ea.2016`. :numref:`fig_mdl-cal-checkpointing` bu çizelgeyi görselleştirir.

<!--en:52736240-->
![$T$ adımlık bir şerit üzerinde gradyan kontrol noktalama. Yalın ters kip (üst panel) ters tarama kullanana dek $T$ değerin tamamını tutar. Kontrol noktalama her $s$. değeri saklar; ters tarama bir parçaya ulaştığında parça kendi kontrol noktasından yeniden hesaplanır ve taranır. Fazladan tek bir ileri geçiş karşılığında bellek $T/s+s$ olup $s=\sqrt T$ seçiminde $2\sqrt T$ değerine iner.](../img/mdl-cal-checkpointing.svg)

<!--en:e8451f9d-->
Önemli bir nokta olarak, yeniden hesaplama belirlenimci olduğu sürece kontrol noktalama gradyanı hiç değiştirmeden yalnızca zaman ve bellek dengesini değiştirir: yeniden hesaplanan ara değerler ilk geçişle özdeş olduğundan elde edilen türevler yalın ters kiple bit düzeyinde eşleşir. Derin öğrenme çerçeveleri bu ödünleşimi ağ blokları düzeyinde sunar; yalnızca kontrol noktalanan bloğun girdisini saklar ve geri yayılım sırasında bloğu yeniden çalıştırır. Burada belirlenimcilik koşulu dikkat ister. Yeniden çalıştırılan bir blok, rastgele sayı üretecinin durumu geri yüklenmezse yeni bir seyreltme maskesi çeker, yığın normalleştirme hareketli istatistiklerini ikinci kez günceller ve belirlenimci olmayan GPU çekirdekleri ilk çalıştırmanın bitlerini bire bir üretmeyebilir. Aynı fikri her parçanın içinde özyinelemeli olarak uygulamak ise $O(T\log T)$ yeniden hesaplama pahasına belleği $O(\log T)$ düzeyine kadar indirir.

<!--en:86307fa2-->
## Jacobi Çarpımlarının Bileşimi

<!--en:c3a4f568-->
Otomatik türev alma, küçük örnek motorlarımızın az önce kurduğu her iki doğrusal operatörü de sunar: ileri kip JVP çarpımı $\mathbf J\mathbf v$ ve ters kip VJP çarpımı $\mathbf u^\top\mathbf J$. Her ikisi de birbiriyle bileştirilebilir temel işlemler olarak elimizin altında olduğunda yönlü eğriliği hesaplayabilir, sayısal çözücüler üzerinden türev alabilir veya gerektiğinde tam Jacobi matrislerini oluşturabiliriz.

<!--en:2b19da33-->
MXNet'in otomatik türev modülü yalnızca ters kip VJP çarpımını sunduğundan, aşağıdaki MXNet kodu eksik JVP işlemini dolaylı yoldan çözer.

<!--en:4ecc4658-->
### Jacobi–Vektör ve Vektör–Jacobi Çarpımları

<!--en:df07a826-->
:numref:`subsec_autograd_fwd_rev` içinde her iki çarpım için çerçeve arayüzleriyle tanışmıştık. Bunları $\mathbf v=\mathbf u=(1,2)$ seçimiyle $(0.5,0.5)$ noktasındaki düzlem dönüşümü üzerinde hesaplayalım. Daha önce `Dual` ile hesapladığımız Jacobi matrisini kullanarak $\mathbf J\mathbf v=(1+2\cdot0.8776,\ 0.5+2)=(2.7552,\ 2.5)$ ve $\mathbf u^\top\mathbf J=(1+2\cdot0.5,\ 0.8776+2)=(2,\ 2.8776)$ çıkmasını bekleriz; çerçeve çağrıları bu değerlerle doğrudan eşleşir.

<!--en:8ee9d5d7-->
MXNet'in otomatik türev modülü yalnızca ters kipi destekler. Bu sekme her satır için birer tane olmak üzere iki VJP çarpımından $\mathbf J$ matrisini kurar ve ardından bunu $\mathbf v$ ile çarpar; $2\times2$ boyutlu bir dönüşümde bu işlem iki JVP çarpımından daha pahalı değildir.

<!--en:a3e400f4-->
VJP ek olarak şeridi üzerinde ileri ara değerleri tutmak zorunda olsa da hem JVP hem de VJP tek bir taramaya mal olur ve yalnızca bir türev bilgisi vektörünü ilerletir. Yoğun bir $m\times n$ Jacobi matrisini açıkça bir araya getirmek, daha ucuz kipte $\min(m,n)$ tarama ile $mn$ sayılık depolama alanı gerektirir. Matrisin tamamını bellekte kurmak, bu $2\times2$ örnekte olduğu gibi $n$ küçük olduğunda ya da olasılık yoğunluklarını $|\det\mathbf J|$ ile dönüştüren normalleştirici akışlarda olduğu gibi bir algoritma matrisin determinantına ihtiyaç duyduğunda doğru seçimdir.

<!--en:ef532a0e-->
### Hesse Matrisi–Vektör Çarpımları

<!--en:a7fa6dbb-->
$n=10^6$ parametreli bir modelde Hesse matrisinin $10^{12}$ elemanı vardır ve bu matris float32 biçiminde 4 TB yer kaplar. Buna karşın ikinci mertebeden optimizasyon yöntemleri matrisin kendisine nadiren ihtiyaç duyar. Newton yöntemi Hesse matrisini yalnızca $\mathbf d$ güncelleme adımı için $\mathbf H\mathbf d=-\nabla\ell$ sistemini çözmekte kullanır; Newton–CG (veya kesilmiş Newton) yöntemi ise bu doğrusal sistemi $\mathbf H$ matrisine yalnızca $\mathbf H\mathbf v$ matris–vektör çarpımları aracılığıyla erişen yinelemeli bir çözücü olan eşlenik gradyanlarla çözer :cite:`Nocedal.Wright.2006,Martens.2010`. Peki $\mathbf H$ matrisini hiç kurmadan $\mathbf H\mathbf v$ çarpımını hesaplayabilir miyiz?

<!--en:63508c37-->
Ters kip ile ileri kipi bileştirerek bunu yapabiliriz. Hesse matrisi $\nabla\ell$ gradyan dönüşümünün Jacobi matrisi olduğundan, $\mathbf H\mathbf v$ çarpımı gradyanın $\mathbf v$ yönünde ne kadar hızlı değiştiğini ölçen bir gradyan JVP çarpımından ibarettir:

<!--en:f447f6eb-->
Bir ters tarama $\nabla\ell$ gradyanını hesaplar; $\mathbf v$ teğet tohumuyla bu gradyan hesabının içinden geçirilen bir ileri kip geçişi ise onun $\mathbf v$ yönündeki türevini alır. Bu bileşime *ters-üzeri-ileri* (forward over reverse) adı verilir :cite:`Pearlmutter.1994`. $n$ boyutu ne olursa olsun maliyeti tek bir gradyan hesaplamanın yalnızca küçük bir sabit katıdır.

<!--en:0e4d455a-->
Log-sum-exp bize kapalı biçimli yanıtı olan temiz bir test sunar. Gradyanı $\mathbf p$ softmax vektörü olduğundan Hesse matrisi de softmax Jacobi matrisidir (:numref:`sec_mdl-matrix-calculus`; eşdeğer olarak $J$ indisi $\mathbf p$ dağılımından çekilen one-hot $\mathbf e_J$ vektörünün kovaryans matrisidir). Dolayısıyla,

<!--en:874d19b5-->
burada $\odot$ eleman bazında çarpımı gösterir. Sağ tarafı hesaplamak yalnızca $3n$ çarpma ister ve hiçbir zaman $n\times n$ boyutlu bir matris kurmaz. $\mathbf x=(1,-0.5,2)$ ve $\mathbf v=(1,0.5,-1)$ değerlerinde $\mathbf p=(0.2537,0.0566,0.6897)$ ve $\mathbf p^\top\mathbf v=-0.4077$ olduğundan şu sonucu elde ederiz:

<!--en:90ad5fe4-->
Bunun, karesel bir $\tfrac12\mathbf x^\top\mathbf A\mathbf x$ fonksiyonunda sınama yapmanın aksine gerçek bir doğrulama olduğuna dikkat edin. Karesel bir fonksiyonda $\mathbf v$ noktasındaki gradyan tesadüfen $\mathbf H\mathbf v$ çarpımına eşit olduğundan hatalı bir gerçekleştirim bile testi geçebilir; log-sum-exp fonksiyonunda ise $\mathbf H$ matrisi $\mathbf x$ ile değişir ve $\mathbf v$ noktasındaki gradyan olan $\operatorname{softmax}(\mathbf v)=(0.574,0.348,0.078)$ değeri $\mathbf H\mathbf v$ çarpımının yakınından bile geçmez.

<!--en:b9dd75ad-->
Her iki kip hazır olduğunda ters-üzeri-ileri hesabı tek bir kod satırı sürer.

<!--en:0b19e3fd-->
MXNet ileri kipe sahip değildir ve ikinci mertebeden otomatik türevi `exp` fonksiyonunu kapsamaz. Bu nedenle bu sekme :eqref:`eq_mdl-hvp` ifadesini float64 biçiminde $h=10^{-4}$ adımlı ters kip gradyanının merkezi farkı olarak doğrudan hesaplar ve analitik formülle yaklaşık sekiz basamak uyuşur.

<!--en:86cf1417-->
Hesaplanan çarpımlar $3\times3$ Hesse matrisini hiç oluşturmadan yazdırılan tam hassasiyette :eqref:`eq_mdl-ad-lse-hessian` sonucuyla örtüşür. :exref:`ex_mdl-matrix-calculus-autodiff-hessian-vector-product` alıştırmasında aynı çarpımı doğrudan `Dual` ve `Var` sınıflarımızdan kuracak ve ters-üzeri-ileri ile ters-üzeri-ters yaklaşımlarını karşılaştıracaksınız.

<!--en:7c3fde0d-->
### Örtük Türev Alma

<!--en:4c2a45a6-->
İlgilendiğimiz her nicelik açık bir formülden gelmez. Pek çok büyüklük bir denklemin çözümü olarak örtük biçimde tanımlanır ve yinelemeli bir çözücüyle hesaplanır: bir yinelemenin sabit noktası, fiziksel bir sistemin dengesi veya bir iç optimizasyon probleminin minimum noktası buna örnektir. Yirmi Newton yinelemesini şeride kaydedip hepsinin üzerinden geri yayılım yapmak işe yarasa da her ara yinelemeyi bellekte saklar ve çözücünün izlediği özel yörüngenin türevini alır. Peki türevi yalnızca tanımlayıcı denklemden elde edebilir miyiz?

<!--en:0e8cd33d-->
Olabilecek en yalın durumla başlayalım: çözümü $x^\star=\sqrt\theta$ olan tek bilinmeyenli $g(x,\theta)=x^2-\theta=0$ denklemi. Kapalı biçimin türevini almak yerine doğrudan $x^\star(\theta)^2-\theta\equiv0$ özdeşliğinin $\theta$ parametresine göre türevini alalım. Bu işlem $2x^\star\,dx^\star/d\theta-1=0$ verir ve türev yalnız bırakıldığında şu ifade bulunur:

<!--en:ebcdcd34-->
bu sonuç gerçekten de $\sqrt\theta$ fonksiyonunun türevidir ($\theta=4$ noktasında $0.25$ değerine eşittir). En önemli nokta, $x^\star$ için açık bir formülü hiçbir yerde kullanmamış, yalnızca $g(x,\theta)=0$ denklemiyle ve çözümün kendi değeriyle yetinmiş olmamızdır.

<!--en:efbb7563-->
Genel sonuç, burada ispatsız ifade edeceğimiz *örtük fonksiyon teoremidir* :cite:`Rudin.1976`. $\mathbf g(\mathbf x,\boldsymbol\theta)$ dönüşümü $\mathbb R^d\times\mathbb R^p$ uzayını $\mathbb R^d$ uzayına eşlesin; $\mathbf g=\mathbf 0$ denkleminin bir $(\mathbf x^\star,\boldsymbol\theta)$ çözümü yakınında $\mathbf g$ sürekli türevlenebilir ve bu noktada $\partial\mathbf g/\partial\mathbf x$ Jacobi matrisi tersinir olsun. Bu durumda $\boldsymbol\theta$ komşuluğunda çözüm, türevlenebilir bir $\mathbf x^\star(\boldsymbol\theta)$ fonksiyonudur. Zincir kuralını $\mathbf g(\mathbf x^\star(\boldsymbol\theta),\boldsymbol\theta)\equiv\mathbf 0$ özdeşliğine uygulamak $\frac{\partial\mathbf g}{\partial\mathbf x}\frac{\partial\mathbf x^\star}{\partial\boldsymbol\theta}
+\frac{\partial\mathbf g}{\partial\boldsymbol\theta}=\mathbf 0$ verir; dolayısıyla,

<!--en:87c3eecb-->
Sağ taraftaki her iki Jacobi matrisi de yalnızca $(\mathbf x^\star,\boldsymbol\theta)$ çözüm noktasında hesaplanır. Tam türev matrisini hesaplamak, çözücü kaç yineleme yapmış olursa olsun parametre başına $\partial\mathbf g/\partial\mathbf x$ matrisiyle tek bir doğrusal sistem çözümüne mal olur. Daha da iyisi, VJP biçiminde tüm parametreler için bir arada yalnızca tek bir doğrusal sistem çözümü yeterlidir: $\mathbf u^\top\partial\mathbf x^\star/\partial\boldsymbol\theta
=-\mathbf a^\top\partial\mathbf g/\partial\boldsymbol\theta$; burada $\mathbf a$ eşlenik vektörü $(\partial\mathbf g/\partial\mathbf x)^\top\mathbf a=\mathbf u$ sistemini çözer.

<!--en:5d2f2aea-->
Aynı ilke makine öğrenmesindeki birçok temel tekniğe güç verir: adi diferansiyel denklem çözücüleri üzerinden türev almaya yarayan eşlenik yöntem (:numref:`sec_mdl-adjoint-method`), tüm bir katmanı $\mathbf z^\star=\mathbf f(\mathbf z^\star,\boldsymbol\theta)$ sabit noktası olarak tanımlayıp :eqref:`eq_mdl-implicit-grad` aracılığıyla eğiten derin denge modelleri :cite:`Bai.Kolter.Koltun.2019` ve iç minimizasyon üzerinden yapılan gradyan tabanlı hiperparametre ayarı bunların başında gelir.

<!--en:7e035981-->
Yirmi Newton adımıyla çözülen doğrusal olmayan $2\times2$ boyutlu $g_1=x_1^2+\theta x_2-2=0$ ve $g_2=x_1x_2+\theta-1=0$ sistemi üzerinde :eqref:`eq_mdl-implicit-grad` formülünü sınayalım ve örtük gradyanı çözücü çıktısının merkezi farkıyla karşılaştıralım.

<!--en:c1d8902e-->
İki vektör sonlu farkın tam hassasiyetine kadar uyuşur ve yirmi Newton yinelemesinin hiçbiri örtük formülde yer almaz. Türev yalnızca $\mathbf g$ fonksiyonuna ve $\mathbf x^\star$ çözümüne bağlı olduğundan, aynı köke yakınsayan her çözücü aynı gradyanı üretir.

<!--en:1ec136f4-->
Her teorem gibi örtük fonksiyon teoreminin de iki net sınırı vardır ve her ikisini de uygulamada gözlemlemek kolaydır. Birincisi, çözüm noktasında $\partial\mathbf g/\partial\mathbf x$ tersinir olmalıdır. Skaler $x^2=\theta$ örneğimizde $\theta=0$ noktasında $\partial g/\partial x=2x^\star=0$ olur; dolayısıyla formül sıfıra bölme üretir ki bu da $\sqrt\theta$ eğrisinin orijindeki düşey teğetini yansıtır. İkincisi, formül çözücünün gerçekten yakınsadığını varsayar. Yakınsamadığında neyin ters gittiğini görmek için $x=1$ noktasından başlayarak $x^2=4$ üzerinde Newton yöntemini çalıştırıp $k=1,2,3$ adım sonra erken duralım ve yakınsamamış $\tilde x_k$ yinelemesinde hesaplanan $1/(2\tilde x_k)$ örtük formülünü, $k$ adımlı açık çözücünün ($\theta$ üzerinden merkezi farkla tahmin edilen) kendi türeviyle karşılaştıralım.

<!--en:15e7b68c-->
Bir, iki ve üç adımın ardından Newton yöntemi sırasıyla $2.5$, $2.05$ ve $2.00061$ değerlerine ulaşır. Gerçek türev olan $0.25$ karşısında örtük formül $0.2000$, $0.2439$ ve $0.2499$ döndürürken, açık çözücü türevi $0.5000$, $0.2900$ ve $0.2509$ verir. Yakınsama öncesinde her ikisi de hatalıdır: örtük formül çözücünün kalıntı hatasını miras alır, kesilmiş yineleme yolunun türevini alan açık türev ise burada hedeften daha da uzaktır. Çözüm basittir: önce çözücünün yakınsamasına izin verin.

<!--en:88dbf7c8-->
Temel bir sorun ise hâlâ açıktır. Otomatik türev alma $\mathbf J_K\cdots\mathbf J_1$ çarpımını kayan nokta yuvarlamasına kadar doğru hesaplar ama bu çarpımın değerini değiştiremez. Çok sayıda katman boyunca uzun bir Jacobi matrisleri çarpımı yine de geometrik olarak küçülebilir veya patlayabilir (:numref:`sec_mdl-matrix-calculus`) ve $10^{-20}$ büyüklüğündeki tam bir gradyan eğitim açısından sıfırdan daha yararlı değildir. Kaybolan ve patlayan gradyanları denetim altına almak dikkatli ilkleme ve mimari seçimler gerektirir; bu konuları :numref:`sec_numerical_stability` ile başlayarak ele alacağız.

<!--en:30ac03ff-->
## Özet

<!--en:9533ec94-->
Bir programın türevi temel adımlarının Jacobi matrislerinin çarpımıdır ve otomatik türev alma her adımın matris–matris çarpımı yerine matris–vektör çarpımı olarak kalması için bu çarpımı bir tohum vektörüne karşı hesaplar. İleri kip geçiş başına bir Jacobi–vektör çarpımı (tek bir girdi yönü) hesaplamak üzere programı ikili sayılar üzerinde çalıştırır; ters kip ise ileri geçiş sırasında bir şerit kaydeder ve geçiş başına bir vektör–Jacobi çarpımı (tek bir çıktı yönü) hesaplamak üzere şeridi geriye doğru oynatır. Hangi kipin daha ucuz olacağını Jacobi matrisinin şekli belirler. Skaler bir kaybın tek bir çıktısı olduğundan tek bir ters tarama, kaybı bir kez hesaplamanın yaklaşık üç katı maliyetle tüm parametre gradyanlarını verir. $n=200$ girdili $(\sum_j x_j^2)^2$ fonksiyonunda ileri kipin $80{,}200$ işlemine karşılık ters kip $802$ işlem kullandı. Şeridin belleği $T$ hesaplama uzunluğuyla doğrusal büyür; gradyan kontrol noktalama ise fazladan tek bir ileri geçiş karşılığında tepe belleği $2\sqrt T$ düzeyine indirir. Son olarak ileri kipi ters kipin üzerine bileştirmek tek bir gradyan hesabının küçük bir sabit katı maliyetle Hesse matrisi–vektör çarpımlarını hesaplar; örtük fonksiyon teoremi ise yakınsamış çözümde tek bir doğrusal sistem çözümüyle bir çözücünün çıktısının türevini alır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:a52fb2b6-->
1. [code] **İkili ve karmaşık adımlar.** $\mathbf x_0=(0.5,0.5)$ noktasında $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ dönüşümünü ve onun Jacobi matrisinin ikinci sütunu olan $\mathbf J\mathbf e_2=(\cos0.5,\ 1)$ vektörünü ele alın. $(\mathbf f(\mathbf x_0+t\mathbf e_2)-\mathbf f(\mathbf x_0-t\mathbf e_2))/(2t)$ merkezi farkı, kesmeden kaynaklanan $t^2$ mertebesinde bir hata ile yuvarlamadan kaynaklanan $u/t$ mertebesinde bir hatanın toplamını taşır; burada $u\approx10^{-16}$, float64 birim yuvarlama hatasıdır.
    1. En iyi adımı ve en küçük hatayı kuramsal olarak öngörün, ardından $t=10^{-1},10^{-2},\ldots,10^{-12}$ için bu öngörüyü doğrulayın ($t=10^{-5}$ yakınında yaklaşık $2\times10^{-11}$ bulmalısınız). Sonucu $\mathbf e_2$ tohumlu tek bir `Dual` geçişiyle karşılaştırın. İkili sayı hesabına neden hiçbir adım büyüklüğü girmez?
    1. (a) şıkkını birinci sütun $\mathbf J\mathbf e_1$ için tekrarlayın ve merkezi farkın orada yuvarlama hatasına kadar neden her $t$ için tam olduğunu açıklayın. (İpucu: $\mathbf f$ dönüşümü $x$ değişkeninde ikinci dereceden bir polinomdur.)
    1. $\varepsilon$ yerine sanal birim $i$ koymak, buradaki örnekte olduğu gibi karmaşık argümanlara analitik olarak uzanan $\mathbf f$ fonksiyonları için geçerli olan $\operatorname{Im}\mathbf f(\mathbf x_0+it\mathbf e_2)/t$ karmaşık adım tahminini verir :cite:`Squire.Trapp.1998`. $\mathbf f(\mathbf x_0+it\mathbf e_2)$ ifadesini $t$ cinsinden üçüncü mertebeye kadar açın ve tahmin hatasının $O(t^2)$ olduğunu gösterin. Bu tahmin neden birbirine çok yakın sayıları birbirinden çıkarmaz?
    1. NumPy'ın karmaşık sayı aritmetiğiyle $t=10^{-1},10^{-2},\ldots,10^{-20}$ için karmaşık adım tahminini hesaplayın ve hatalarını (a) şıkkındakilerle karşılaştırın. $\varepsilon^2=0$ ile $i^2=-1$ arasındaki hangi fark karmaşık adımın $O(t^2)$ hatasına yol açar?

<!--en:170a9bf5-->
1. [code] **Hiperparametre gradyanı.** Öznitelik başına bir $\lambda_j>0$ cezası kullanan ridge regresyonu, $(\mathbf X,\mathbf y)$ eğitim verisi üzerinde

   $$\mathbf w^\star(\boldsymbol\lambda)=\operatorname*{argmin}_{\mathbf w}\ \|\mathbf X\mathbf w-\mathbf y\|^2+\sum_{j=1}^d\lambda_jw_j^2$$

   çözümünü bulur ve $(\mathbf X_{\text{v}},\mathbf y_{\text{v}})$ verisi üzerindeki doğrulama kaybı $V(\boldsymbol\lambda)=\|\mathbf X_{\text{v}}\mathbf w^\star(\boldsymbol\lambda)-\mathbf y_{\text{v}}\|^2$ olarak tanımlanır.
    1. $\mathbf w^\star$ vektörünün $\mathbf g(\mathbf w,\boldsymbol\lambda)=(\mathbf X^\top\mathbf X+\operatorname{diag}(\boldsymbol\lambda))\,\mathbf w-\mathbf X^\top\mathbf y=\mathbf 0$ denklemini çözdüğünü gösterin ve :eqref:`eq_mdl-implicit-grad` bağıntısını kullanarak $\partial\mathbf w^\star/\partial\boldsymbol\lambda$ türevini elde edin.
    1. $\mathbf a$ vektörü $\mathbf X^\top\mathbf X+\operatorname{diag}(\boldsymbol\lambda)$ matrisiyle kurulan tek bir doğrusal sistemi çözmek üzere $\nabla_{\boldsymbol\lambda}V=-\mathbf a\odot\mathbf w^\star$ olduğunu gösterin ve sistemin sağ tarafını yazın. $d$ ceza parametresi için $\partial\mathbf w^\star/\partial\boldsymbol\lambda$ üzerinden giden ileri yol kaç doğrusal sistem çözümüne ihtiyaç duyar; bu eşlenik yol kaç çözüme ihtiyaç duyar?
    1. $50$ eğitim örneği, $50$ doğrulama örneği ve $d=10$ öznitelikten oluşan rastgele veri için $V$ kaybını ve eşlenik gradyanı NumPy ile gerçekleştirin. Gradyanı $V$ fonksiyonunun merkezi farklarıyla karşılaştırarak doğrulayın.

    *Alan Edelman ve Steven G. Johnson tarafından hazırlanan [Matrix Calculus for Machine Learning and Beyond, problem set 2](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/mit18_s096iap23_pset2.pdf) kaynağından uyarlanmıştır, MIT 18.S096, IAP 2023, Problem 1.*

<!--en:00f5d7af-->
1. [code] **Hesse matrisi–vektör çarpımı.** ● :numref:`subsec_mdl-cost-asymmetry` içindeki $f(\mathbf x)=\bigl(\sum_j x_j^2\bigr)^2$ fonksiyonu, $n=200$ boyutlu `xs0` girdilerinde yalnızca toplama ve çarpmadan kurulduğu için hem `Dual` hem de `Var` ile hesaplanabilir.
    1. $f$ fonksiyonunun $\nabla f$ gradyanını ve $\mathbf H$ Hesse matrisini türetin; ardından $\mathbf H\mathbf v$ çarpımını $\mathbf H$ matrisini hiç kurmayan bir biçimde yazın.
    1. Rastgele bir $\mathbf v$ yönü çekin, her $x_j$ girdisini `Var(Dual(x_j, v_j))` olarak sarın ve `backprop` fonksiyonunu çalıştırın. Elde edilen eşlenik türevlerin değer kısımlarının $\nabla f$ gradyanını, $\varepsilon$ kısımlarının ise $\mathbf H\mathbf v$ çarpımını oluşturduğunu gösterin; her ikisini (a) şıkkıyla ve aynı $f$ fonksiyonuna uygulanan :numref:`subsec_mdl-hvp` içindeki Hesse matrisi–vektör çarpımıyla karşılaştırın. Geri geçiş kapanışlarındaki hangi işlemler ikili sayı aritmetiğinde çalışır ve bu durum hesabı :eqref:`eq_mdl-hvp` anlamında neden ters-üzeri-ileri yapar?
    1. Bunun yerine şeridi kendi içine yerleştirin. Her girdiyi `Var(Var(x_j))` olarak sarıp `backprop` çalıştırın; eşlenik türevler artık birer `Var` nesnesidir. Bunlardan $\sum_j(\nabla f)_jv_j$ toplamını kurun ve ters-üzeri-ters yoluyla $\mathbf H\mathbf v$ çarpımını elde etmek üzere bunun üzerinde yeniden `backprop` çalıştırın. Örneğin `Var.__init__` içine bir sayaç koyarak her yöntemin oluşturduğu `Var` nesnelerini sayın ve her iki sayıyı tek bir yalın gradyan hesabıyla karşılaştırın. Hangi yöntem geri geçişi şeride kaydeder ve bunun bellek maliyeti nedir?
   :exlabel:`ex_mdl-matrix-calculus-autodiff-hessian-vector-product`

<!--en:f3e2a5f3-->
1. [code] **Şerit üzerinde kontrol noktalama.** ● $T=400$ ve $x_0=1$ olmak üzere $k=1,\ldots,T$ için $x_k=x_{k-1}-0.01\,x_{k-1}^2$ tanımlansın ve $x_T$ çıktısının $x_0$ girdisine göre türevi alınsın. `Var` sınıfında çıkarma işlemi bulunmadığından her adımı `x + (-0.01) * x * x` olarak kaydedin.
    1. Yalın `backprop` ile zinciri şeride kaydedin ve ters tarama başladığında şeridin tuttuğu düğüm sayısını bulun.
    1. `backprop` çıktı eşlenik türevine $1$ tohumunu verir. Fonksiyonu herhangi bir tohumu kabul edecek biçimde genelleştirin. $x_i$ için yeni bir yaprak düğümden başlayarak bir $x_i\mapsto x_j$ parçasını kaydedip $x_j$ üzerinden $\partial x_T/\partial x_j$ tohumuyla genelleştirilmiş `backprop` çalıştırmanın, yaprağın eşlenik türevinde $\partial x_T/\partial x_i$ değerini döndürdüğünü gösterin.
    1. $s$ adımlık parçalarla :numref:`fig_mdl-cal-checkpointing` çizelgesini gerçekleştirin: yalın kayan noktalı sayılarla $x_0,x_s,x_{2s},\ldots$ değerlerini saklayan bir ileri geçiş ve ardından sondan başa doğru her seferinde bir parçayı yeniden kaydedip (b) şıkkını uygulayan bir geri geçiş yazın. Sonucun (a) şıkkındaki gradyana eşit olduğunu doğrulayın.
    1. $s\in\{1,5,10,20,100,400\}$ için saklanan kontrol noktası sayısını, adım cinsinden en büyük şerit boyunu ve ilk ileri geçiş dahil $x\mapsto x-0.01x^2$ adımının kaç kez hesaplandığını bildirin. :eqref:`eq_mdl-ad-checkpoint-memory` içindeki $T/s+s$ belleğini, yani $401,85,50,40,104,401$ değerlerini ve $s=\sqrt T=20$ minimum noktasını doğrulayın. Taramayı $T=100$ ve $T=1600$ için $T$ sayısının $s\le800$ bölenleri üzerinde tekrarlayın ($1600$ adımlık tek bir parça `backprop` içinde Python'un varsayılan özyineleme sınırını aşar). Belleği en aza indiren $s$ değeri $T$ ile nasıl ölçeklenir ve en iyi çizelge kaç adım hesabına ihtiyaç duyar?

<!--en:6fe9c6e5-->
1. [extended] **Denge katmanı.** ●● Derin bir denge katmanı :cite:`Bai.Kolter.Koltun.2019`, $\mathbf c$ katman girdisine bağlı olmak üzere aşağıdaki sabit noktayı çıktı olarak üretir:

   $$\mathbf z^\star=\tanh(\mathbf W\mathbf z^\star+\mathbf c),$$

   Kayıp fonksiyonu $\ell=\tfrac12\|\mathbf z^\star-\mathbf y\|^2$ olsun ve sabit noktadaki $\tanh$ türevi için $\mathbf D=\operatorname{diag}\bigl(1-(z^\star_1)^2,\ldots,1-(z^\star_d)^2\bigr)$ yazalım.
    1. $\|\mathbf W\|_2<1$ olduğunda $\mathbf z\mapsto\tanh(\mathbf W\mathbf z+\mathbf c)$ dönüşümünün bir büzülme olduğunu, dolayısıyla sabit noktanın var ve tek olduğunu, ayrıca $\mathbf I-\mathbf D\mathbf W$ matrisinin tersinir olduğunu gösterin. :eqref:`eq_mdl-implicit-grad` bağıntısını kullanarak $\nabla_{\mathbf W}\ell$ gradyanını türetin ve $(\mathbf I-\mathbf D\mathbf W)^\top\mathbf a=\mathbf z^\star-\mathbf y$ sistemini çözen $\mathbf a$ eşlenik vektörü için bunun $(\mathbf D\mathbf a)(\mathbf z^\star)^\top$ çarpımına eşit olduğunu gösterin.
    1. $d=20$, standart normal elemanlı $\mathbf G\in\mathbb R^{d\times d}$, $\mathbf S=\mathbf G+\mathbf G^\top$ ve $\rho\in\{0.5,0.9,0.99\}$ için $\mathbf W=\rho\,\mathbf S/\|\mathbf S\|_2$ alın; $\mathbf c$ ile $\mathbf y$ elemanlarını $\mathcal N(0,0.1^2)$ dağılımından bağımsız olarak çekin. NumPy ile sabit nokta yinelemesi kullanarak $\mathbf z^\star$ noktasını ve tek bir doğrusal sistem çözümüyle (a) şıkkındaki gradyanı hesaplayın. Birkaç elemanını $\ell$ kaybının merkezi farklarıyla karşılaştırarak doğrulayın.
    1. Açık türev alma $\mathbf z_0=\mathbf 0$ noktasından $K$ yineleme çalıştırır ve tamamının üzerinden geri yayılım yapar. Yineleme başına bir VJP olmak üzere bu ters taramayı elle gerçekleştirin. (b) şıkkındaki gradyana kıyasla açık gradyanın hatasını, $\|\mathbf z_K-\mathbf z^\star\|$ ileri hatasıyla birlikte $K$ adım sayısına karşı çizin. Her iki hatanın sönümlenme hızını $\mathbf D\mathbf W$ matrisinin spektral yarıçapıyla karşılaştırın. $K$ büyüdükçe iki hatanın oranı nasıl davranır ve neden? Her bir gradyan yönteminin belleği $K$ ile nasıl ölçeklenir?
    1. Doğrusal sistem çözümünü, $\mathbf a=\mathbf 0$ başlangıcından $m$ adım çalıştırılan ve :citet:`Geng.Zhang.Bai.ea.2021` tarafından *hayalet gradyan* olarak kullanılan kesilmiş Neumann serisi $\mathbf a\leftarrow(\mathbf z^\star-\mathbf y)+(\mathbf D\mathbf W)^\top\mathbf a$ yinelemesiyle değiştirin. Bu kesilmiş eşlenik vektörün, $\mathbf z^\star$ noktasından başlatılan $m$ yineleme üzerinden yapılan geri yayılımla aynı gradyanı verdiğini gösterin. Her $\rho$ için kesilmiş gradyan ile tam gradyan arasındaki kosinüsü $m$ sayısına karşı çizin. $m=1$ gradyanı hiçbir doğrusal çözüme ihtiyaç duymaz ve :citet:`Fung.Heaton.Li.ea.2022` tarafından incelenen Jacobi matrisinden bağımsız geri yayılımdır. Bu vektör yine de $\ell$ için bir iniş yönü müdür?

<!--en:0fb82e53-->
1. [code] **Tek ileri geçişte ikinci türevler.** $\varepsilon^3=0$ (ancak $\varepsilon^2\neq0$) koşulunu sağlayan $\varepsilon$ simgesini ekleyin ve $a+b\varepsilon+c\varepsilon^2$ sayısını $(a,b,c)$ üçlüsü olarak yazın.
    1. $(a,b,c)(a',b',c')=(aa',\ ab'+ba',\ ac'+bb'+ca')$ çarpım kuralını türetin ve analitik bir $\varphi$ fonksiyonu için $\varphi(a+b\varepsilon+c\varepsilon^2)=\varphi(a)+\varphi'(a)\,b\,\varepsilon+\bigl(\varphi'(a)\,c+\tfrac12\varphi''(a)\,b^2\bigr)\varepsilon^2$ olduğunu gösterin.
    1. `__add__`, `__mul__`, `sin` ve `exp` metotlarıyla `Dual2` sınıfını gerçekleştirin ve $f(x)=\sin(x^2)+e^x$ fonksiyonunu $(1.3,1,0)$ üzerinde hesaplayın. Sonucun $(f(1.3),\ f'(1.3),\ \tfrac12f''(1.3))$ olduğunu gösterin ve $f''(1.3)\approx-3.2806$ değerini elle bulunan $f''(x)=2\cos x^2-4x^2\sin x^2+e^x$ formülüyle doğrulayın.
    1. Girdilerine $\mathbf v$ yönüyle tohum verilen $\ell:\mathbb R^n\to\mathbb R$ fonksiyonunda $\varepsilon^2$ bileşeni ne döndürür? (Yanıt: bir skaler olan $\tfrac12\mathbf v^\top\mathbf H\mathbf v$.) Tek bir ters-üzeri-ileri geçişine karşılık polarizasyon yoluyla $\mathbf H\mathbf v$ vektörünü elde etmek için bu tür kaç geçiş gerekir?
    1. $\varepsilon$ simgesini $\varepsilon^3=\mathbf 0$ sağlayan $3\times3$ boyutlu bir matris olarak yazın ve (a) şıkkındaki çarpımı matris çarpımıyla doğrulayın.

<!--en:d09b7bf1-->
[Tartışmalar](https://d2l.discourse.group/t/36827)

<!--en:7cb316d6-->
Otomatik Türev Alma<br>**ikili sayılar ve ileri kip · ters kip ve şerit · parametre gradyanları · kontrol noktalama · HVP çarpımları · örtük türev alma**

<!--en:bbc05a5a-->
::: {.slide title="12 Gün Karşısında 30 Milisaniye: 10⁸ Parametrelik Fark"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:651d8fa2-->
- **Sonlu farklar ($10^8$ geçiş):** Geçiş başına 10 ms ile $10^8$ parametreyi tek tek oynatmak adım başına ~11.6 gün sürer.

<!--en:c0a65159-->
- **Ters kip otomatik türev alma (1 tarama):** $10^8$ tam kısmi türevin tamamını ~3 ileri geçiş süresinde (~30 ms) döndürür.

<!--en:ae40f438-->
- **$\mathbf{J} = \mathbf{J}_K \cdots \mathbf{J}_1$ çarpımında sütunlar ve satırlar:** İleri kip geçiş başına 1 girdi sütununu, ters kip ise 1 çıktı satırını ilerletir.

<!--en:2610faa3-->
::: {.slide title="İkili Sayılar: Taylor Serilerini Cebirsel Olarak Kesme"}

<!--en:332313f5-->
[İleri Kip Cebiri]{.kicker}

<!--en:4f28132f-->
- **İkili sayı aritmetiği ($\varepsilon^2 = 0$ ile $a + b\varepsilon$):** $(a + b\varepsilon)(c + d\varepsilon) = ac + (ad + bc)\varepsilon$ çarpım kuralını otomatik olarak kodlar.

<!--en:6b04d306-->
- **$x = 3$ noktasında tam kuvvetler:** Sıfır adım büyüklüğü hatasıyla $(3 + \varepsilon)^2 = 9 + 6\varepsilon$ ve $(3 + \varepsilon)^3 = 27 + 27\varepsilon$.

<!--en:f06cbc23-->
- **$2 \times 2$ matris eşyapısı:** $a + b\varepsilon \leftrightarrow \left(\begin{smallmatrix}a & b \\ 0 & a\end{smallmatrix}\right)$.

<!--en:8c27ac44-->
::: {.slide title="İkili Sayı Hesabının Tam Türev Döndürdüğünün İspatı"}

<!--en:9dbe3b2b-->
[Yapısal Tümevarım]{.kicker}

<!--en:095e02f6-->
- **Aşırı yüklenmiş temel fonksiyonlar:** $\varphi(a + b\varepsilon) = \varphi(a) + \varphi'(a)b\varepsilon$ tanımı, bileşik her program için $f(x + 1\varepsilon) = f(x) + f'(x)\varepsilon$ eşitliğini güvence altına alır.

<!--en:41439316-->
- **Yapısal tümevarımla ispat:** Taban durumları ($c + 0\varepsilon$, $x + 1\varepsilon$) ve tümevarım adımları ($+$, $\times$, $\varphi \circ g$), döngüler ve dallanmalar boyunca yürütülen yolun tam türevlerini korur.

<!--en:ef769299-->
::: {.slide title="Operatör Aşırı Yüklemeyle İkili Sayıların Gerçekleştirimi"}

<!--en:19b3043c-->
[İleri Kip Motoru]{.kicker}

<!--en:b58b88bd-->
Python'da kısa bir `Dual(a, b)` sınıfı, `a` değerini ve `b` teğetini ($\dot{v}$) yan yana ilerletmek üzere `+`, `*`, `sin`, `exp` ve `log` işlemlerini aşırı yükler. $f(x) = \sin(x^2) + e^x$ fonksiyonunu `Dual(1.3, 1.0)` üzerinde çalıştırmak tek çağrıda $f(1.3)$ değerini ve $f'(1.3) = 2x\cos(x^2) + e^x$ türevini döndürür:

<!--en:76955e2d-->
Hem $4.6622$ fonksiyon değeri hem de $3.360101$ türevi, ayarlanacak hiçbir adım büyüklüğü olmadan yazdırılan her basamakta analitik formülle eşleşir.

<!--en:fb520941-->
::: {.slide title="Log-Sum-Exp Üzerinde İleri Kip: Girdi Başına Tek Geçiş"}

<!--en:c192c596-->
[O(n) Darboğazı]{.kicker}

<!--en:4786f646-->
- **Çalıştırma başına tek kısmi türev:** $j$. girdiye `Dual(x_j, 1.0)` tohumu vermek yalnızca $\partial\ell/\partial x_j = p_j$ türevini çıkarır; bu da $n$ girdi için $n$ geçiş gerektirir.

<!--en:0e36160e-->
::: {.slide title="Jacobi-Vektör Çarpımları (JVP) ve Vektör Teğetleri"}

<!--en:a9290b1c-->
[Sütunlar ve Aritmetik]{.kicker}

<!--en:40fe3780-->
- **Yönlü JVP:** Girdilere $\mathbf{x} + \mathbf{v}\varepsilon$ tohumu vermek tek geçişte $\mathbf{f}(\mathbf{x}) + (\mathbf{J}\mathbf{v})\varepsilon$ değerini hesaplar.

<!--en:549b80fc-->
- **Vektör teğeti yanılsaması:** $n$ uzunluklu $\mathbf{I}_n$ dizi teğetleri geçirmek tek Python çağrısında çalışır ama her temel işlemde yine aynı $O(n)$ vektör aritmetiğini yürütür.

<!--en:a7b8faee-->
::: {.slide title="İki Parantezleme Sırası: JVP (Sağdan) ve VJP"}

<!--en:6eb31bba-->
[Karmaşıklık Kuralı]{.kicker}

<!--en:2a8139a2-->
- **Ara Jacobi matrislerini asla açıkça kurmayın:** Otomatik türev motorları bir tohum vektörünü $\mathbf{J} = \mathbf{J}_K \mathbf{J}_{K-1} \cdots \mathbf{J}_1$ boyunca adım adım ya ileri ($\mathbf{J}\mathbf{v} = \mathbf{J}_K(\cdots(\mathbf{J}_1\mathbf{v}))$) ya da ters yönde çarpar:
  $$\mathbf{u}^\top\mathbf{J} = \bigl((\mathbf{u}^\top\mathbf{J}_K)\mathbf{J}_{K-1}\cdots\bigr)\mathbf{J}_1$$

<!--en:6452ac3f-->
- **$\mathbf{J} \in \mathbb{R}^{m \times n}$ matrisinin kısa boyutuyla eşleştirin:**
  - **İleri kip:** Girdi yönü başına $1$ tarama (tam $\mathbf{J}$ için $n$ tarama; $n \ll m$ olduğunda idealdir).
  - **Ters kip:** Çıktı yönü başına $1$ tarama (tam $\mathbf{J}$ için $m$ tarama; $m = 1$ skaler kayıpta **tek bir tarama** tüm gradyanı verir).

<!--en:1d7d183c-->
::: {.slide title="Ters Kip Neden Şeride İhtiyaç Duyar?"}

<!--en:b5685e3f-->
[Çalıştırma Asimetrisi]{.kicker}

<!--en:2ee9baee-->
- **Teğetler ($\dot{v}$) ve eşlenik türevler ($\bar{v}$):**
  - Teğet $\dot{v} = \frac{\mathrm{d}v}{\mathrm{d}x}$ teğeti yalnızca $v$ **öncesindeki** işlemlere bağlıdır ve geçmişi saklamadan değerlerle birlikte ileriye akar.
  - Eşlenik türev $\bar{v} = \frac{\mathrm{d}\ell}{\mathrm{d}v}$ eşlenik türevi ise $v$ **sonrasındaki** her tüketiciye ($\bar{v} = \sum_c \bar{c}\frac{\partial c}{\partial v}$) bağlıdır ve çalıştırma yönünün tersine geriye akar.

<!--en:71f2c2b4-->
- **İki aşamalı çalıştırma (Wengert, 1964; Linnainmaa, 1970):** Ters kip önce her işlemi ve ara değeri bir **şeride** kaydederek programı ileri çalıştırmalı, ardından $\bar{\ell} = 1$ tohumundan başlayıp bu şeridi ters topolojik sırayla geriye oynatmalıdır.

<!--en:147356e1-->
::: {.slide title="40 Satırlık Ters Kip Şerit Motorunun Yapısı"}

<!--en:4676a2d3-->
[Ters Kip Motoru]{.kicker}

<!--en:cc945a28-->
- **1. DAG düğümü (`Var`):** `.value`, (`0.0` ile ilklenen) `.grad`, `._parents` ve `._backward(g)` alanlarını saklar.

<!--en:56ae4a61-->
- **2. Yerel VJP kapanışları:** Toplama işlemi her iki ebeveyne `g` ekler; çarpma işlemi `g` değerini *diğer* ebeveynin ileri `.value` değeriyle çarpar.

<!--en:46eb9ca7-->
- **3. Son sıralı topolojik sıralama:** `node.grad = 1.0` değerinden başlayıp `reversed(order)` listesini oynatmak, `v._backward(v.grad)` çalışmadan önce tüm çocuk eşlenik türevlerinin biriktirilmesini sağlar.

<!--en:6ad7674e-->
::: {.slide title="Elmas Şeridi Elle İzleme: += Neden Zorunludur?"}

<!--en:96013fee-->
[Çok Tüketicili Düğümler]{.kicker}

<!--en:dff78b7e-->
- **$(2, -3)$ noktasında $y = (uv + u)^2$ ileri şeridi:** $t = uv = -6$, $r = t + u = -4$ ve $y = r \cdot r = 16$ değerlerini kaydeder.

<!--en:373f8058-->
- **$\bar{y} = 1$ tohumundan ters tarama:**
  - Ara $r$ düğümü $y = r \cdot r$ çarpımının **her iki** çarpanını da beslediğinden $\bar{r} = \bar{y}r + \bar{y}r = -4 + (-4) = -8$ ve $\bar{t} = \bar{r}(1) = -8$ olur.
  - İlk $u$ girdisi **hem** $r = t+u$ **hem de** $t = uv$ düğümünü beslediğinden $\bar{u} = \bar{r}(1) + \bar{t}(v) = -8 + (-8)(-3) = 16$, buna karşılık $\bar{v} = \bar{t}(u) = -16$ bulunur.

<!--en:0da59514-->
- **`+=` neden şarttır:** Dallanan $r$ ve $u$ düğümlerinde `=` ile üzerine yazmak paralel yolları düşürür.

<!--en:74423e35-->
::: {.slide title="Küçük Şerit Motoru ve Üretim Çerçevesi Otomatik Türevi"}

<!--en:f989df99-->
[Kod Doğrulaması]{.kicker}

<!--en:5d0bb75e-->
Hem 40 satırlık `Var` şeridimiz hem de (`Var` yapısını tensör VJP kurallarına ölçekleyen) üretim çerçevesi otomatik türevi $\partial y/\partial u = 16$ ve $\partial y/\partial v = -16$ değerlerini döndürür:

<!--en:1e6d563a-->
::: {.slide title="Parametre Gradyanları Neden ~3 İleri Geçişe Mal Olur?"}

<!--en:37a84155-->
[Aritmetik Bütçe]{.kicker}

<!--en:525f526d-->
- **Katman başına üç matris çarpımı ($\mathbf{h}_k = \mathbf{W}_k\mathbf{h}_{k-1}$):**
  1. İleri geçiş: $\mathbf{h}_k = \mathbf{W}_k\mathbf{h}_{k-1}$ ($d_k d_{k-1}$ çarpma, $\mathbf{h}_{k-1}$ saklanır).
  2. Ağırlık gradyanı: $\nabla_{\mathbf{W}_k}\ell = \bar{\mathbf{h}}_k\mathbf{h}_{k-1}^\top$ ($d_k d_{k-1}$ çarpma).
  3. Eşlenik türevi aşağı indirme: $\bar{\mathbf{h}}_{k-1} = \mathbf{W}_k^\top\bar{\mathbf{h}}_k$ ($d_k d_{k-1}$ çarpma).

<!--en:b99048fe-->
- **Toplam maliyet:** Tek bir ileri geçişin $3\times$ katı (Baur–Strassen $3\text{--}5\times$ sınırının içinde).

<!--en:6c3ac6bf-->
::: {.slide title="İşlem Sayısı Farkının Ölçülmesi: 80 200 Karşısında 802"}

<!--en:a55ebaca-->
[Deneysel Karşılaştırma]{.kicker}

<!--en:80cf68d6-->
- **$f(\mathbf{x}) = (\sum_{j=1}^{200} x_j^2)^2$ testi ($2n+1 = 401$ işlem):** İleri kip $200 \times 401 = 80{,}200$ işlem yaparken, ters kip $2 \times 401 = 802$ işlem yapar ($100\times$ hızlanma).

<!--en:4f0b3537-->
::: {.slide title="Bellek Darboğazı ve Aktivasyon Kontrol Noktalama"}

<!--en:c67bfd6a-->
[Bellek ve Hesaplama Ödünleşimi]{.kicker}

<!--en:8d42df11-->
- **Ters kip neden bellekle sınırlıdır:** $T$ adımlı bir hesaplama, ters tarama tüketene dek $T$ ara aktivasyonun tamamını şeritte saklar.

<!--en:dd199fef-->
- **Her $s$. adımda kontrol noktalama (Chen vd., 2016):** İleri geçişte yalnızca $T/s$ kontrol noktasını saklayın; ters taramada $s$ uzunluklu her parçayı kendi kontrol noktasından $s$ boyutlu yerel bir şeride yeniden hesaplayın.

<!--en:ce0e78af-->
- **En uygun parça uzunluğu $s^\star = \sqrt{T}$:** Tepe bellek
  $$M(s) = \frac{T}{s} + s \ge 2\sqrt{T}$$
  $T = 400$ ($s^\star = 20$) için yalnızca **fazladan tek bir ileri geçiş** karşılığında tepe bellek $10\times$ düşer ($401 \to 40$).

<!--en:8ef60dce-->
::: {.slide title="Bileştirilebilir Temel İşlemler: Çerçevelerde JVP ve VJP" only="pytorch,tensorflow,jax"}

<!--en:3c39c8b8-->
[Çerçeve Arayüzleri]{.kicker}

<!--en:77f637f8-->
Modern çerçeveler hem ileri kip `jvp` ($\mathbf{J}\mathbf{v}$) hem de ters kip `vjp` ($\mathbf{u}^\top\mathbf{J}$) doğrusal operatörlerini bileştirilebilir yüksek mertebeli dönüşümler olarak sunar. $\mathbf{v} = \mathbf{u} = (1, 2)^\top$ ile $(0.5, 0.5)^\top$ noktasında $\mathbf{f}(x, y) = (x + \sin y,\ y + x^2/2)^\top$ üzerinde:

<!--en:4be003e2-->
Hem $\mathbf{J}\mathbf{v} = (2.7552, 2.5)^\top$ hem de $\mathbf{u}^\top\mathbf{J} = (2.0, 2.8776)$ yalnızca tek bir tarama gerektirir ve hiçbir zaman $m \times n$ boyutlu bir matris ayırmaz. Yoğun $\mathbf{J}$ Jacobi matrisini yalnızca $\min(m, n)$ küçük olduğunda ya da $\det \mathbf{J}$ gerektiğinde (örneğin normalleştirici akışlarda) açıkça kurun.

<!--en:f154ddaf-->
::: {.slide title="Bileştirilebilir Temel İşlemler: Çerçevelerde JVP ve VJP" only="mxnet"}

<!--en:3c39c8b8-2-->
[Çerçeve Arayüzleri]{.kicker}

<!--en:176a8091-->
İleri kip $\mathbf{J}\mathbf{v}$ çarpımını, ters kip ise $\mathbf{u}^\top\mathbf{J}$ çarpımını verir. $\mathbf{v} = \mathbf{u} = (1, 2)^\top$ ile $(0.5, 0.5)^\top$ noktasında $\mathbf{f}(x, y) = (x + \sin y,\ y + x^2/2)^\top$ üzerinde:

<!--en:2da4ced5-->
MXNet'in otomatik türev modülü yalnızca ters kipi destekler. Bu sekme her satır için birer tane olmak üzere iki VJP çarpımından $\mathbf{J}$ matrisini kurar ve bunu $\mathbf{v}$ ile çarpar; $2\times2$ boyutlu bir dönüşümde bu işlem iki JVP çarpımından daha pahalı değildir. Yoğun $\mathbf{J}$ Jacobi matrisini yalnızca $\min(m, n)$ küçük olduğunda ya da $\det \mathbf{J}$ gerektiğinde (örneğin normalleştirici akışlarda) açıkça kurun.

<!--en:7e9d2325-->
::: {.slide title="H Matrisini Kurmadan Hesse Matrisi-Vektör Çarpımları (HVP)"}

<!--en:5591a93f-->
[İkinci Mertebeden Otomatik Türev]{.kicker}

<!--en:2ef33b9a-->
- **4 TB boyutundaki Hesse matrisinden kaçınma ($n = 10^6$):** İkinci mertebeden yöntemler yalnızca $\mathbf{H}\mathbf{v} = \mathbf{J}_{\nabla\ell}(\mathbf{x})\mathbf{v} = \left.\frac{d}{dt}\nabla\ell(\mathbf{x} + t\mathbf{v})\right|_{t=0}$ çarpımına ihtiyaç duyar.

<!--en:2a7f9002-->
- **Pearlmutter'in ters-üzeri-ileri tekniği:** Ters kip gradyan hesabının içinden ($\mathbf{v}$ teğet tohumlu) tek bir ileri kip JVP geçirmek, ikinci bir şerit kaydetmeden $O(n)$ zaman ve bellekte $\mathbf{H}\mathbf{v}$ çarpımını hesaplar.

<!--en:85b08e80-->
::: {.slide title="Log-Sum-Exp Üzerinde Ters-Üzeri-İleri HVP Doğrulaması" only="pytorch,tensorflow,jax"}

<!--en:f5176dd2-->
[Kapalı Biçimli Kontrol]{.kicker}

<!--en:8f7befdf-->
Log-sum-exp $\ell(\mathbf{x}) = \log\sum_j e^{x_j}$ için gradyan $\mathbf{p} = \operatorname{softmax}(\mathbf{x})$ ve Hesse matrisi $\mathbf{H} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ olduğundan, $\mathbf{H}\mathbf{v} = \mathbf{p} \odot \mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ çarpımı $3n$ skaler çarpmada hesaplanır:

<!--en:3a726c4f-->
$\mathbf{x} = (1, -0.5, 2)^\top$ ve $\mathbf{v} = (1, 0.5, -1)^\top$ noktasında ters-üzeri-ileri yaklaşımı $3 \times 3$ matris kurmaksızın her basamakta $\mathbf{p}\odot\mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ ile eşleşen $(0.3571, 0.0514, -0.4085)^\top$ vektörünü döndürür.

<!--en:78e43d13-->
::: {.slide title="Log-Sum-Exp Üzerinde HVP Doğrulaması" only="mxnet"}

<!--en:f5176dd2-2-->
[Kapalı Biçimli Kontrol]{.kicker}

<!--en:8f7befdf-2-->
Log-sum-exp $\ell(\mathbf{x}) = \log\sum_j e^{x_j}$ için gradyan $\mathbf{p} = \operatorname{softmax}(\mathbf{x})$ ve Hesse matrisi $\mathbf{H} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ olduğundan, $\mathbf{H}\mathbf{v} = \mathbf{p} \odot \mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ çarpımı $3n$ skaler çarpmada hesaplanır:

<!--en:b6f0d506-->
MXNet ileri kipe sahip değildir ve ikinci mertebeden otomatik türevi `exp` fonksiyonunu kapsamaz. Bu nedenle bu sekme $\mathbf{H}\mathbf{v}$ çarpımını float64 biçiminde $h=10^{-4}$ adımlı ters kip gradyanının merkezi farkı olarak hesaplar: $\mathbf{x} = (1, -0.5, 2)^\top$ ve $\mathbf{v} = (1, 0.5, -1)^\top$ noktasında $3 \times 3$ matris kurmadan $\mathbf{p}\odot\mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ ile eşleşen $(0.3571, 0.0514, -0.4085)^\top$ sonucunu döndürür.

<!--en:8d284edf-->
::: {.slide title="Yinelemeli Çözücüler Üzerinden Örtük Türev Alma"}

<!--en:e6863620-->
[Örtük Fonksiyon Teoremi]{.kicker}

<!--en:fc9c9162-->
- **Denge katmanları ($\mathbf{g}(\mathbf{x}^\star, \boldsymbol{\theta}) = \mathbf{0}$):** Kökte türev almak $O(1)$ bellekle (açık çözücü şeridi olmaksızın) $\frac{\partial\mathbf{x}^\star}{\partial\boldsymbol{\theta}} = -\bigl(\frac{\partial\mathbf{g}}{\partial\mathbf{x}}\bigr)^{-1}\frac{\partial\mathbf{g}}{\partial\boldsymbol{\theta}}$ bağıntısını verir.

<!--en:9cd03012-->
- **Tek bir eşlenik doğrusal sistem çözümü:** $\mathbf{a} \in \mathbb{R}^d$ için $\bigl(\frac{\partial\mathbf{g}}{\partial\mathbf{x}}\bigr)^\top\mathbf{a} = \mathbf{u}$ sistemini bir kez çözün, ardından $\mathbf{u}^\top\frac{\partial\mathbf{x}^\star}{\partial\boldsymbol{\theta}} = -\mathbf{a}^\top\frac{\partial\mathbf{g}}{\partial\boldsymbol{\theta}}$ çarpımını oluşturun.

<!--en:0a39f007-->
::: {.slide title="Örtük Gradyan ve 20 Newton Adımını Açma Karşılaştırması"}

<!--en:c43b303c-->
[Çözücüden Bağımsız Gradyanlar]{.kicker}

<!--en:4d2a6e25-->
$\theta = 0.3$ noktasında doğrusal olmayan $2 \times 2$ boyutlu $g_1(x, \theta) = x_1^2 + \theta x_2 - 2 = 0$, $g_2(x, \theta) = x_1 x_2 + \theta - 1 = 0$ sisteminde yakınsamış $\mathbf{x}^\star$ kökünde $-\bigl(\frac{\partial \mathbf{g}}{\partial \mathbf{x}}\bigr)^{-1}\frac{\partial \mathbf{g}}{\partial \theta}$ ifadesini bir kez çözmek, 20 adımlı Newton çözücüsünün merkezi farklarıyla 8 basamağa kadar eşleşir:

<!--en:7063b21f-->
Bellek maliyeti $K$ çözücü adım sayısına göre $O(1)$ düzeyindedir ve $\mathbf{x}^\star$ köküne ulaşan her çözücü (Newton yöntemi, Anderson ivmelendirmesi, sabit nokta yinelemesi) bire bir aynı örtük gradyanı verir.

<!--en:7bc07111-->
::: {.slide title="Örtük Türev Almanın İki Başarısızlık Biçimi"}

<!--en:de8134d3-->
[Sınır Koşulları]{.kicker}

<!--en:b8430f07-->
- **1. Tekil Jacobi matrisi ($\partial g/\partial x = 0$):** $x^2 - \theta = 0$ denkleminde $\theta = 0$ noktasında $1/(2x^\star)$ sıfıra bölme üretir.

<!--en:b573b9d4-->
- **2. Yakınsamamış çözücü ($\tilde{x}_k \not\to x^\star$):** $\theta = 4$ üzerinde $k = 1$ adımında hem örtük ($0.20$) hem de açık ($0.50$) türev $k \ge 3$ olana dek $0.25$ değerini kaçırır.

<!--en:7ad5fa4d-->
::: {.slide title="Otomatik Türevin Düzeltemediği Sorun: Kötü Koşullu Çarpımlar"}

<!--en:9b2d7c33-->
[Mimari Bakış]{.kicker}

<!--en:eedf1d6a-->
- **Kaybolan bir sayının tam hesabı:** 50 katmanın her biri aktivasyonları $0.5\times$ küçültürse ters kip otomatik türev $0.5^{50} \approx 8.9 \times 10^{-16}$ değerini hızlı ve tam hesaplar, ancak eğitim yine de durur.

<!--en:d0f98d52-->
- **Mimari çözümler:** $\mathbf{J}_K \cdots \mathbf{J}_1$ çarpımının tekil değerlerini $1$ yakınında tutmak Xavier/He ilklemesi, LayerNorm/BatchNorm ve artık atlama bağlantıları gerektirir.

<!--en:6ba822ce-->
::: {.slide title="Kavram Kontrolü: Otomatik Türev Alma"}

<!--en:b6d9a92f-->
[Tekrar ve Uygulama]{.kicker}

<!--en:2fa9c400-->
İleri ve ters kip, kontrol noktalama ve örtük türev alma bilginizi sınayın:

<!--en:247cb8b0-->
1. **Daha ucuz kipi seçme:** Bir $\mathbf{f} : \mathbb{R}^{3} \to \mathbb{R}^{1000}$ kodlayıcısının 3 kamera duruş parametresini 1000 piksellik görüntülenmiş bir sütuna eşlediğini ve tam $1000 \times 3$ boyutlu $\mathbf{J}$ Jacobi matrisine ihtiyaç duyduğumuzu varsayın. İleri kip ile ters kip kaçar taramaya ihtiyaç duyar?

<!--en:b1d28632-->
2. **Aktivasyon kontrol noktalama bütçesi:** Derin bir yinelemeli ağ $T = 10{,}000$ zaman adımı boyunca açılıyor. Yalın ters kip kaç ara durumu saklamak zorundadır ve en uygun tek düzeyli kontrol noktalamanın ulaştığı en küçük $2\sqrt{T}$ tepe bellek kaçtır?

<!--en:d1992386-->
3. **Eşlenik örtük çözüm:** $d = 5000$ adet $\lambda_j$ düzenlileştirme cezasına sahip $\mathbf{w}^\star(\boldsymbol{\lambda})$ ridge regresyonunda $\partial\mathbf{w}^\star/\partial\boldsymbol{\lambda}$ türevini doğrudan hesaplamak $5000$ doğrusal sistem çözümü ister. Skaler $V(\mathbf{w}^\star(\boldsymbol{\lambda}))$ doğrulama kaybının $5000$ cezanın tamamına göre gradyanını hesaplamak için VJP eşlenik yolu kaç doğrusal çözüm gerektirir?

<!--en:27050d7c-->
::: {.slide title="Kavram Kontrolü: Otomatik Türev Alma (Devamı)"}

<!--en:b6d9a92f-2-->
[Tekrar ve Uygulama]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:98a9757b-->
1. Burada $n = 3 \ll m = 1000$ olduğundan **ileri kip yalnızca $3$ JVP taramasına ihtiyaç duyar** (sıfır şerit belleğiyle $\mathbf{e}_1, \mathbf{e}_2, \mathbf{e}_3$ girdi sütunları başına birer tarama); buna karşın ters kip $1000$ VJP taraması gerektirirdi.

<!--en:25ded5b3-->
2. Yalın ters kip $10{,}000$ durumun tamamını saklar; her $s^\star = \sqrt{10{,}000} = 100$ adımda bir kontrol noktalama yapmak bellekte en fazla $T/s + s = 100 + 100 = 200$ durum tutar (fazladan tek bir ileri geçiş karşılığında **$50\times$ bellek tasarrufu**).

<!--en:0bf63e8e-->
3. **Yalnızca $1$ doğrusal sistem çözümü:** $\mathbf{a} \in \mathbb{R}^{5000}$ eşlenik vektörü için $(\partial\mathbf{g}/\partial\mathbf{w})^\top \mathbf{a} = \nabla_{\mathbf{w}} V$ sistemini bir kez çözmek, $-\mathbf{a}^\top(\partial\mathbf{g}/\partial\boldsymbol{\lambda})$ üzerinden $5000$ hiperparametre türevinin tamamını verir.

<!--en:f38cfc42-->
::: {.slide title="Özet: Otomatik Türev Alma Kipleri ve Maliyetleri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:060e1ce6-->
| Yöntem / teknik | Matematiksel mekanizma | Karmaşıklık ve bellek profili |

<!--en:93e98a4f-->
| **İleri kip (JVP)** | İkili sayılar $f(\mathbf{x}+\mathbf{v}\varepsilon) = f(\mathbf{x}) + (\mathbf{J}\mathbf{v})\varepsilon$ ($\varepsilon^2=0$) | Girdi tohumu başına $1$ geçiş ($\mathbb{R}^n \to \mathbb{R}^m$ için $n$ geçiş); $O(1)$ ek bellek |

<!--en:7d67e925-->
| **Ters kip (VJP)** | İleri şerit + ters tarama $\bar{n} = \sum_c \bar{c}\frac{\partial c}{\partial n}$ | Çıktı tohumu başına $1$ tarama (skaler kayıpta $1$ tarama, $\sim 3\times$ ileri FLOP); $O(T)$ şerit belleği |

<!--en:8ee8d5ac-->
| **Katman ağırlık gradyanı** | $\nabla_{\mathbf{W}_k}\ell = \bar{\mathbf{h}}_k \mathbf{h}_{k-1}^\top$, $\bar{\mathbf{h}}_{k-1} = \mathbf{W}_k^\top \bar{\mathbf{h}}_k$ | Geriye doğru $2 d_k d_{k-1}$ çarpma karşısında ileriye doğru $1 d_k d_{k-1}$ çarpma |

<!--en:644e5d60-->
| **Gradyan kontrol noktalama** | Her $s$. adımı sakla; $s$ uzunluklu parçaları yeniden hesapla | $s = \sqrt{T}$ seçiminde (+1 ileri geçişle) şerit belleğini $T$ yerine $T/s + s = 2\sqrt{T}$ düzeyine indirir |

<!--en:4107acde-->
| **Ters-üzeri-ileri HVP** | $\mathbf{H}\mathbf{v} = \mathbf{J}_{\nabla\ell}\mathbf{v} = \frac{d}{dt}\nabla\ell(\mathbf{x}+t\mathbf{v})\big|_{t=0}$ | $O(n^2)$ Hesse depolaması olmadan $O(1)$ taramada tam Hesse matrisi–vektör çarpımı |

<!--en:4e8aa0fe-->
| **Örtük türev alma** | $\mathbf{g}(\mathbf{x}^\star, \boldsymbol{\theta})=\mathbf{0}$ $\Rightarrow$ $(\frac{\partial\mathbf{g}}{\partial\mathbf{x}})^\top\mathbf{a} = \mathbf{u}$, $\nabla_{\boldsymbol{\theta}}\ell = -\mathbf{a}^\top\frac{\partial\mathbf{g}}{\partial\boldsymbol{\theta}}$ | Yakınsamış köklerin türevini $1$ doğrusal çözüm ve $O(1)$ bellekle alır |
