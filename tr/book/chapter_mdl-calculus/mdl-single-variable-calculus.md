<!--en:29e87049-->
# Tek Değişkenli Kalkülüs

<!--en:0e6811d7-->
Temeller kısmındaki her model gradyan inişiyle eğitildi. Optimize edici her adımda mevcut ağırlıklardaki kaybı ve eğimini hesaplar, ağırlıkları yokuş aşağı biraz iter ve bunu tekrarlar. Kaybı başka hiçbir noktada incelemediği için her adım yerel bir tahmine dayanır: mevcut noktadaki eğimin, kısa bir mesafe ötedeki kaybı da tanımladığı varsayılır. Bu tahmin ne kadar doğrudur ve ne kadar büyük bir adımı güvenle destekleyebilir?

<!--en:18aef9f4-->
Tek bir ağırlık bile yanıtın neye benzediğini göstermeye yeter. Tek bir eğitim örneğini, skaler bir $w$ ağırlığını ve $\ell(w)=\log(1+e^{-w})$ lojistik kaybını ele alalım. $w=0$ noktasında kayıp $0.693147$ ve eğimi $-\tfrac12$ değerindedir. Ağırlığı $w=0.1$ noktasına taşırsak, $w=0$ noktasından bu eğimle geçen doğru $0.693147-0.05=0.643147$ kaybını öngörür. Gerçek kayıp ise $0.644397$ olduğundan doğrusal tahmin yalnızca $0.00125$ kadar sapar. Dikkat çekici biçimde bu küçük farkın yalın bir yapısı vardır: gösterilen basamaklara kadar $\tfrac12\cdot\tfrac14\cdot0.1^2$ değerine eşittir ve buradaki $\tfrac14$ çarpanı, $\ell$ grafiğinin $w=0$ noktasında ne kadar keskin büküldüğünü ölçer. Eğim tahmini yapar, bükülme ise adım büyüdükçe bu tahminin ne kadar hızlı uzaklaştığını söyler. Türev alma kurallarını elimize aldığımızda her iki sabiti de birazdan türeteceğiz.

<!--en:388165f1-->
Bu bölüm, birinci türevden yerel doğru modelini geliştirir ve ikinci türevi kullanarak bunu bükülmeyi de yakalayan bir parabole genişletir. Gelişimi üç temel sonuç taşır: noktalardaki eğimleri aralıklar üzerindeki değişimlere bağlayan Ortalama Değer Teoremi; hem doğrunun hem de parabolün hatasını sınırlayan Lagrange kalanı; eğrilik üzerindeki bir sınırı gradyan inişi için güvenceli bir güvenli adım büyüklüğüne dönüştüren iniş lemması. Ayrıca Newton yöntemiyle ve hiçbir teğet doğrunun bulunmadığı ama geri yayılımın yine de bir sayı döndürmek zorunda olduğu $\mathrm{ReLU}$ köşesiyle tanışacağız. Burada tüm bu fikirleri tek değişkende inceliyoruz; çok değişkenli optimizasyon kuramı ise :numref:`chap_mdl-optimization` kapsamında ele alınır.

<!--en:983f1702-->
Daha önce :numref:`sec_calculus` türevi tanıtmış, türev alma kurallarını sıralamış ve otomatik türevi pratik bir araç olarak kullanmıştı. Burada o kuralları kısaca gözden geçirip ispatlara, geometrik sezgiye ve hata sınırlarına odaklanıyoruz. Türev alma kurallarına zaten hâkimseniz doğrudan :numref:`sec_mdl-mvt` konusuna geçebilirsiniz. Tek değişken doğal başlangıç noktasıdır; çünkü her çok değişkenli kayıp fonksiyonu bunu barındırır: $\ell(w_1,\ldots,w_n)$ içindeki tüm ağırlıkları $w_i$ dışında sabit tutmak tek boyutlu bir kesit verir ve tek değişkenli kalkülüs bu tür kesitlerin incelenmesidir.

<!--en:2a77d3bc-->
Bu bölüm boyunca süregelen örneğimiz $s(x)=\log(1+e^{x})$ ile tanımlanan *softplus* fonksiyonudur. Bu fonksiyon, bölüm genelinde kullanılan log-sum-exp fonksiyonunun $\log(e^0+e^x)$ biçimindeki tek değişkenli kesitidir ve yukarıdaki lojistik kayıp da yalnızca $\ell(w)=s(-w)$ biçimindedir.

<!--en:b08e5552-->
## Türev

<!--en:5e2b1fe9-->
### Fark Bölümü

<!--en:af2dbbe1-->
Düzgün bir $f$ fonksiyonunun grafiğine bir $x$ noktası yakınında yeterince yaklaşırsanız eğri bir doğrudan ayırt edilemez hale gelir (:numref:`fig_mdl-zoom-sequence`). O doğrunun eğimi türevdir.

<!--en:5a188680-->
![$x_0=2$ yakınındaki $\sin(x^x)$ eğrisinin yarı genişliği $0.6$, $0.06$ ve $0.006$ olan pencerelerdeki görünümü. Pencere küçüldükçe eğri (düz çizgi) teğet doğrusundan (kesikli çizgi) ayırt edilemez olur.](../img/mdl-cal-zoom-sequence.svg)

<!--en:05e03581-->
Bu eğimi cebirsel olarak yakalamak için :numref:`sec_calculus` içindeki yaklaşımı izleyerek $(x, f(x))$ ve $(x+\epsilon, f(x+\epsilon))$ noktalarından geçen *kesen* doğrusuyla başlıyoruz. Bu doğrunun eğimi $\bigl(f(x+\epsilon)-f(x)\bigr)/\epsilon$ *fark bölümüdür*. $\epsilon$ sıfıra doğru küçüldükçe kesen doğrusu teğet doğrusuna doğru döner (:numref:`fig_mdl-secant-to-tangent`).

<!--en:19e73bf2-->
![Fark bölümü, $(x, f(x))$ ve $(x+\epsilon, f(x+\epsilon))$ noktalarından geçen kesenin eğimidir. $\epsilon \to 0$ iken bu eğim $f'(x)$ teğet eğimine yaklaşır.](../img/mdl-cal-secant-to-tangent.svg)

<!--en:35157219-->
Kesen eğiminin teğet eğimi yerine güvenilir bir vekil olabilmesi için $\epsilon$ ne kadar küçük olmalıdır? Ne yazık ki evrensel bir eşik yoktur; bu tamamen fonksiyona bağlıdır. $x=4$ noktasındaki gerçek eğimi $8$ olan $f(x) = x^2 + 1701(x-4)^3$ polinomunu ele alalım ve $\epsilon$ küçüldükçe kesen eğiminin ne kadar yavaş oturduğunu gözlemleyelim.

<!--en:46ce501a-->
$\epsilon=0.1$ değerinde kesen eğimi gerçek limitin üç katından fazla olup $25.11$ çıkar ve yazdırılan değerler ancak $\epsilon$ değeri $0.001$ düzeyine ulaştığında $8$ civarına yerleşir. $f(4+\epsilon)-f(4)=8\epsilon+\epsilon^2+1701\epsilon^3$ açılımı bunun nedenini gösterir: fark bölümü $8+\epsilon+1701\epsilon^2$ değerine eşittir; dolayısıyla kübik terim $\epsilon=0.1$ için $17$ eklerken $\epsilon=10^{-5}$ için yalnızca $1.7\times10^{-7}$ ekler. Büyük katsayı limiti değiştirmeden limite yaklaşmayı geciktirir. Otomatik türev bu sorunu tümden aşar: hiçbir zaman bir $\epsilon$ seçmez, bunun yerine türev alma kurallarını doğrudan uygular (:numref:`sec_mdl-matrix-calculus-autodiff`).

<!--en:6ce719b2-->
### Türev ve Doğrusal Yaklaşıklama

<!--en:93c5ea4e-->
$f$ fonksiyonunun $x$ noktasındaki **türevi**, kesen eğimlerinin limitidir:

<!--en:24672212-->
bu limit var olduğu sürece tanımlıdır ve bu durumda $f$ fonksiyonunun $x$ noktasında *türevlenebilir* olduğunu söyleriz. Yukarıdaki kübik fonksiyon için $f'(4)=8$ olur. Türevi $f'$ veya $\frac{df}{dx}$ ile, hacimli bir ifadenin türevini alırken de $\frac{d}{dx}[\ldots]$ ile yazarız. $|x|$ fonksiyonunun $0$ noktasındaki durumunda olduğu gibi bu limit var olmayabilir; bu tür köşelere :numref:`sec_mdl-tangent-fails` içinde geri döneceğiz.

<!--en:314fa8f1-->
Bu tanımı yeniden düzenlemek öğreticidir. Doğru tahmininin hatasını $r(\epsilon)=f(x+\epsilon)-f(x)-\epsilon f'(x)$ ile gösterelim; :eqref:`eq_mdl-der_def` limiti $r(\epsilon)/\epsilon\to0$ olduğunu söyler. $\epsilon\to0$ iken $r(\epsilon)/\epsilon\to0$ koşulunu sağlayan her $r(\epsilon)$ büyüklüğünü $o(\epsilon)$ ile yazarsak **doğrusal yaklaşıklamayı** elde ederiz:

<!--en:37f67a74-->
Açık bir ifadeyle küçük bir $\epsilon$ adımı, çıktıyı $\epsilon$ değerinden daha hızlı sıfırlanan bir hata payına kadar $\epsilon f'(x)$ kadar değiştirir. Ters yöndeki ifade de geçerlidir: bir $a$ sabiti için $f(x+\epsilon)=f(x)+a\epsilon+o(\epsilon)$ sağlanıyorsa ifadeyi $\epsilon$ değerine bölüp $\epsilon\to0$ limitini almak, $f$ fonksiyonunun $x$ noktasında türevlenebilir olduğunu ve $f'(x)=a$ eşitliğini ispatlar. Dolayısıyla :eqref:`eq_mdl-small_change` açılımı ile :eqref:`eq_mdl-der_def` limiti aynı bilgiyi taşır; toplam ve zincir kurallarına ilişkin ispatlarımız bu eşdeğerliğe dayanacaktır.

<!--en:c510820e-->
$x+\epsilon$ değişkeninin bir fonksiyonu olarak çizildiğinde $f(x)+\epsilon f'(x)$ doğrusu, grafiğin $x$ noktasındaki *teğetidir*, yani dönen kesenlerin limitidir. $w=0.1$ noktasındaki lojistik kaybı tahmin eden doğru buydu ve $0.00125$ büyüklüğündeki fark da onun $o(\epsilon)$ kalanıydı. Tek başına $o(\epsilon)$ çok az şey vaat eder: $o(\epsilon)$ mertebesindeki bir hata $\epsilon$ değerinden yalnızca biraz daha hızlı küçülüyor olabilir. Oysa burada fark $\epsilon^2$ gibi küçüldü ve :numref:`subsec_mdl-taylor-series` içinde göreceğimiz üzere karesel hata sönümü, iki kez türevlenebilir her fonksiyon için genel kuraldır.

<!--en:253cc5ce-->
## Türevlerin Hesaplanması

<!--en:4ab56f4d-->
Uygulamada kimse limit alarak türev hesaplamaz. Bunun yerine :numref:`sec_calculus` içinde olduğu gibi temel türevlerden oluşan kısa bir tabloyu toplam, çarpım ve bileşke kurallarıyla birleştiririz. Burada her bir kuralı doğrudan doğrusal yaklaşıklamadan ispatlıyoruz. Tablo girdileri arasından üstel fonksiyonu, logaritmayı ve kuvvet kuralını türeteceğiz; sinüs ve kosinüs girdilerini ise $0$ noktasındaki eğimi $1$ olan bir üstel tabanın varlığıyla birlikte ilk kalkülüs dersinden biliniyor kabul edeceğiz.

<!--en:24de15c9-->
### Yaygın Türevler Tablosu

<!--en:d440fdad-->
Aşağıdaki formüller sağ tarafların tanımlı olduğu her yerde geçerlidir: kuvvet kuralı $x>0$ iken her gerçel $n$ için ve $x^n$ tanımlı olduğu her yerde tam sayı $n$ için, logaritma ise $x>0$ için geçerlidir.

<!--en:b1b3a2e8-->
* **Sabitlerin türevi.** $\frac{d}{dx}c = 0$.

<!--en:fa15ae50-->
* **Doğrusal fonksiyonların türevi.** $\frac{d}{dx}(ax) = a$.

<!--en:e4eb0ccb-->
* **Kuvvet kuralı.** $\frac{d}{dx}x^n = nx^{n-1}$.

<!--en:6755a5da-->
* **Üstel fonksiyonların türevi.** $\frac{d}{dx}e^x = e^x$.

<!--en:c10bac87-->
* **Logaritmanın türevi.** $\frac{d}{dx}\log(x) = \frac{1}{x}$.

<!--en:0e7c9f1f-->
* **Sinüsün türevi.** $\frac{d}{dx}\sin(x) = \cos(x)$.

<!--en:f37cb09c-->
* **Kosinüsün türevi.** $\frac{d}{dx}\cos(x) = -\sin(x)$.

<!--en:fb8b2403-->
Üstel fonksiyon girdisi, $e$ tabanını neyin özel kıldığını da ortaya koyan tek satırlık bir gözleme dayanır. Herhangi bir $a>0$ için $a^x$ ifadesinin fark bölümü temiz bir biçimde çarpanlarına ayrılır:

<!--en:b70945e6-->
burada ikinci çarpan yalnızca $0$ noktasındaki fark bölümüdür. Dolayısıyla $a^x$ fonksiyonu $0$ noktasında $c_a$ eğimiyle türevlenebilirse her $x$ için $\frac{d}{dx}a^x=c_a\,a^x$ olur: bir üstel fonksiyonun eğimi, taban başına tek bir orantı sabitiyle her zaman kendi yüksekliğiyle orantılıdır. Sayısal olarak $\epsilon=10^{-6}$ değerinde taban $2$ için $(2^\epsilon-1)/\epsilon=0.69315$ ve taban $10$ için $(10^\epsilon-1)/\epsilon=2.30259$ buluruz. $e$ sayısı, sabiti $1$ olan biricik taban olarak tanımlanır ve bu da doğrudan $\frac{d}{dx}e^x=e^x$ sonucunu verir. Logaritmanın türevini elde ettiğimizde zincir kuralı diğer her taban için $c_a$ sabitini belirleyecektir.

<!--en:41076900-->
### Türevleri Birleştirme Kuralları

<!--en:cb555c1f-->
Bir kayıp fonksiyonu yukarıdaki tabloyu toplamlar, çarpımlar, bölümler ve bileşkeler aracılığıyla birleştirir. $g$ ve $h$ fonksiyonları $x$ noktasında türevlenebilir olsun (zincir kuralı için $h$ fonksiyonunun $x$ noktasında, $g$ fonksiyonunun da $h(x)$ noktasında türevlenebilir olduğunu varsayalım). Bu durumda:

<!--en:33d9b5f5-->
* **Toplam kuralı.** $\frac{d}{dx}\bigl(g(x) + h(x)\bigr) = g'(x) + h'(x)$.

<!--en:891a5a0e-->
* **Çarpım kuralı.** $\frac{d}{dx}\bigl(g(x)\, h(x)\bigr) = g(x)h'(x) + g'(x)h(x)$.

<!--en:2c86d27a-->
* **Bölüm kuralı.** $h(x)\neq 0$ olmak üzere $\frac{d}{dx}\frac{g(x)}{h(x)} = \frac{g'(x)h(x) - g(x)h'(x)}{h(x)^2}$.

<!--en:e1d50dcb-->
* **Zincir kuralı.** $\frac{d}{dx}g(h(x)) = g'(h(x))\, h'(x)$.

<!--en:5906e947-->
Toplam ve çarpım kuralları rutindir; yalnızca zincir kuralı gerçek bir özen gerektirir, çünkü saf argüman ifadeyi $\epsilon\neq 0$ iken bile sıfır olabilen $h(x+\epsilon)-h(x)$ farkına böler. İspatların tümü tek bir temel olguya dayanır: **$x$ noktasında türevlenebilir bir fonksiyon $x$ noktasında süreklidir**; çünkü $\epsilon\to 0$ iken $g(x+\epsilon)-g(x)=\epsilon\cdot\frac{g(x+\epsilon)-g(x)}{\epsilon}$ çarpımı $0\cdot g'(x)=0$ değerine yakınsar.

<!--en:042af5eb-->
**Toplam kuralı.** $g$ ve $h$ için doğrusal yaklaşıklamaları toplamak şu sonucu verir:

<!--en:515deedf-->
çünkü $\epsilon$ değerinden daha hızlı sıfırlanan iki büyüklüğün toplamı da $\epsilon$ değerinden daha hızlı sıfırlanır. Doğrusal yaklaşıklamanın tersi uyarınca $\epsilon$ katsayısı türevdir: birinci mertebeden değişimler doğrudan toplanır. $\blacksquare$

<!--en:88994f30-->
**Çarpım kuralı.** Payda $g(x+\epsilon)h(x)$ terimini ekleyip çıkarmak, çarpımın fark bölümünü halihazırda bildiğimiz iki bölüme ayırır:

<!--en:3770ad18-->
$\epsilon\to0$ iken süreklilik $g(x+\epsilon)\to g(x)$ sonucunu verir; dolayısıyla sağ taraf $g(x)h'(x)+h(x)g'(x)$ ifadesine yakınsar. $\blacksquare$

<!--en:8806c50a-->
**Zincir kuralı.** $h(x+\epsilon)-h(x)$ farkına bölmek yerine iç fonksiyonun değişimini doğrudan dış fonksiyonun doğrusal yaklaşıklamasına besleriz. $g$ fonksiyonu $h(x)$ noktasında türevlenebilir olduğundan, $t\neq0$ için tanımlanan ve $\rho(0)=0$ ile genişletilen $\rho(t)=\frac{g(h(x)+t)-g(h(x))}{t}-g'(h(x))$ hata oranı $t\to0$ iken $0$ değerine yakınsar. Dolayısıyla $t=0$ dahil her $t$ için şunu yazabiliriz:

<!--en:544fba74-->
Şimdi $t=h(x+\epsilon)-h(x)=\epsilon h'(x)+o(\epsilon)$ koyalım. $h$'nin sürekliliği gereği $\epsilon\to0$ iken $t\to0$ olur ve böylece $\rho(t)\to0$ da sağlanır. Bu $t$ ifadesini yerine koymak şunu verir:

<!--en:1dac4534-->
çünkü $g'(h(x))\,\epsilon h'(x)$ dışındaki her terim $\epsilon$ değerinden daha hızlı sıfırlanan bir çarpan içerir. Doğrusal yaklaşıklamanın tersini uygulamak ispatı tamamlar. $\blacksquare$

<!--en:2a9c5998-->
Değişim hızları bileşke boyunca çarpılır. Bir sinir ağına katman katman uygulandığında zincir kuralı yerel eğimlerin çarpımını üretir ve bu çarpımı verimli biçimde hesaplamak tam olarak geri yayılımın yaptığı iştir. Bölüm kuralı ise çarpım ve zincir kurallarını $g\cdot h^{-1}$ ifadesine uygulayarak hemen elde edilir.

<!--en:7ccbafce-->
### Ters Fonksiyonlar

<!--en:656b577f-->
Zincir kuralı, bir diğerini geri alan fonksiyonun türevini de verir. Bir noktanın yakınındaki tüm $x$ değerleri için $g(f(x))=x$ eşitliğini sağlayan $g$ fonksiyonu, o civarda $f$'nin bir *tersidir*. Böyle bir $g$'nin var olduğunu ve $f(x)$ noktasında türevlenebilir olduğunu varsayalım; ispatsız kullandığımız ters fonksiyon teoremi :cite:`Rudin.1976` uyarınca $f'$ türevi $x$ yakınında sürekli ve sıfırdan farklı olduğunda bu iki koşul da sağlanır. $g(f(x))=x$ eşitliğinin her iki tarafının zincir kuralıyla türevini almak şunu verir:

<!--en:65f326dc-->
Başka bir deyişle ters fonksiyonun eğimi, eşleşen noktada hesaplanan $f$ eğiminin çarpmaya göre tersidir. Geometrik olarak $g$ grafiği, $f$ grafiğinin köşegen doğrusu boyunca yansımasıdır ve bir doğruyu köşegene göre yansıtmak dikey değişimin yatay değişime oranını ters çevirir.

<!--en:ad47d45a-->
Logaritma $e^x$ fonksiyonunu geri aldığından bu kural tablomuzdaki beşinci girdi olan $\log'(y)=1/e^{\log y}=1/y$ sonucunu verir. $f'(x)\neq0$ koşulunun kesinlikle zorunlu olduğuna dikkat edin. $f(x)=x^3$ için $f'(0)=0$ olduğundan formül $y=0$ noktasında çöker; nitekim tersi olan $x^{1/3}$ fonksiyonu $0$ noktasında türevlenebilir değildir, çünkü $\epsilon^{1/3}/\epsilon=\epsilon^{-2/3}$ fark bölümü sınırsızca büyür ve grafiğin orada dikey bir teğeti vardır.

<!--en:3179a34a-->
Logaritma elimizde olduğuna göre zincir kuralı tablodaki kalan iki girdiyi de çözer. $a^x=e^{x\log a}$ yazmak $\frac{d}{dx}a^x=(\log a)\,a^x$ türevini vererek $c_a=\log a$ sabitini belirler; gerçekten de $\log 2=0.69315$ ve $\log 10=2.30259$ yukarıda sayısal olarak ölçtüğümüz sabitlerdir. Benzer şekilde $x>0$ için $x^n=e^{n\log x}$ yazmak, her gerçel $n$ için $\frac{d}{dx}x^n=e^{n\log x}\cdot\frac{n}{x}=nx^{n-1}$ sonucunu verir.

<!--en:09a05b26-->
### Softplus, Sigmoid ve Logit

<!--en:00dfccbc-->
Artık bu kuralları süregelen fonksiyonumuz olan $s(x)=\log(1+e^x)$ ifadesine uygulayabiliriz. Dış fonksiyon $\log$ ve iç fonksiyon $1+e^x$ ile zincir kuralını kullanmak şunu verir:

<!--en:0763d7d4-->
dolayısıyla softplus fonksiyonunun türevi $\sigma$ *sigmoid* fonksiyonudur. Zincir kuralını dış fonksiyon $u^{-1}$ ve eğimi $-e^{-x}$ olan iç fonksiyon $1+e^{-x}$ ile $\sigma(x)=(1+e^{-x})^{-1}$ ifadesine ikinci kez uygulamak şunu üretir:

<!--en:7d261c14-->
çünkü $1-\sigma(x)=e^{-x}/(1+e^{-x})$ eşitliği geçerlidir. $p(1-p)$ çarpımı $p=\tfrac12$ değerinde en büyük olduğundan sigmoid başlangıç noktasında en diktir; burada $\sigma(0)=\tfrac12$ ve $\sigma'(0)=\tfrac14$ olur. $\sigma$ fonksiyonunun tersi $\mathrm{logit}(p)=\log\frac{p}{1-p}$ *logit* fonksiyonudur ve ters fonksiyon kuralı doğrudan $\mathrm{logit}'(p)=1/\sigma'(\mathrm{logit}\,p)=\frac{1}{p(1-p)}$ sonucunu verir. $p=\tfrac12$ değerinde bu ifade $4=1/\tfrac14$ olup sigmoid eğiminin çarpmaya göre tersiyle örtüşür.

<!--en:2e93abc8-->
Şimdi girişteki lojistik kayıp örneğinde yer alan iki sabiti doğrulayabiliriz. $\ell(w)=s(-w)$ olduğundan zincir kuralı $\ell'(w)=-\sigma(-w)$ verir ve böylece $\ell'(0)=-\tfrac12$ bulunur. Bir kez daha türev almak $\ell''(w)=\sigma(-w)\bigl(1-\sigma(-w)\bigr)$ ifadesini ve buradan başlangıç noktasındaki eğrilik olan $\ell''(0)=\tfrac14$ değerini verir. $\ell(\epsilon)$ ile onun doğrusal yaklaşıklaması $\ell(0)-\tfrac12\epsilon$ arasındaki farkın gerçekten $\tfrac12\ell''(0)=\tfrac18$ baş katsayısıyla $\epsilon^2$ gibi küçülüp küçülmediğini sayısal olarak kontrol edelim.

<!--en:e2bbc221-->
Beklendiği gibi $\epsilon$ değerini her onda birine indirdiğimizde fark yüzde birine düşer ve $\text{gap}/\epsilon^2$ oranı $0.125=\tfrac12\ell''(0)$ değerine yerleşir. Doğrusal yaklaşıklamanın hatası gerçekten de baş katsayısı eğrilik tarafından belirlenen ikinci mertebedendir. Ayrıca ilk satırın $0.1250$ yerine $0.1249$ yazdırdığına dikkat edin: fark tam olarak $\epsilon^2/8$ değildir ve :numref:`subsec_mdl-taylor-series` bu küçük sapmadan sorumlu yüksek mertebeli terimi belirleyecektir.

<!--en:71a2fedb-->
Şimdiye dek her hesaplama tek bir noktanın sonsuz küçük komşuluğunda yaşadı. Eğimin bir fonksiyon hakkında tüm bir aralık boyunca bize ne söylediğini sormak ise bambaşka türden bir sorudur.

<!--en:72edb73a-->
## Ortalama Değer Teoremi

<!--en:c50150f1-->
Optimizasyonda rutin olarak iki sezgiyle hareket ederiz: pozitif eğim fonksiyonun tırmandığı anlamına gelir, eğimin sıfırlandığı nokta ise bir minimum adayıdır. Gradyan inişi her ikisine de dayanır. Oysa her iki iddia da $f$ fonksiyonunun bir aralık üzerindeki davranışını tek tek noktalardaki türevinden çıkarır ve hiçbiri türevin tanımında doğrudan yer almaz. Daha yalın olduğu için önce ikinci iddiayı ispatlayacağız.

<!--en:66f1e951-->
**Lemma (Fermat).** *$f$ fonksiyonu bir aralığın bir $\xi$ iç noktasında yerel maksimuma veya yerel minimuma ulaşıyorsa ve $\xi$ noktasında türevlenebilirse $f'(\xi)=0$ olur.*

<!--en:1101632f-->
**İspat.** Yerel bir maksimumda her iki işaretten yeterince küçük tüm $\epsilon$ değerleri için $f(\xi + \epsilon) - f(\xi) \le 0$ sağlanır. Dolayısıyla fark bölümü $\epsilon > 0$ için $\le 0$ ve $\epsilon < 0$ için $\ge 0$ olur. $f$ fonksiyonu $\xi$ noktasında türevlenebilir olduğundan her iki tek taraflı limit de $f'(\xi)$ değerine eşit olmalıdır; aynı anda hem $\le 0$ hem $\ge 0$ olan tek sayı sıfırdır. Yerel minimum durumu da eşitsizliklerin yönü ters çevrilerek aynı argümanla elde edilir. $\blacksquare$

<!--en:d2e325ce-->
İlk sezgi daha derin bir araç gerektirir: Ortalama Değer Teoremi. Bu bölümün geri kalanındaki her hata sınırı, bu teoremin iyi seçilmiş bir yardımcı fonksiyona uygulanmasıyla elde edilir. Geometrik olarak (:numref:`fig_mdl-mvt`) bu teorem, $[a,b]$ üzerindeki grafiğin uç noktalarını birleştiren kirişin bir iç noktadaki teğet doğrusuna paralel olduğunu söyler.

<!--en:987cf67a-->
![$a$ ile $b$ arasındaki aralıkta uç noktalardan geçen kesen kirişinin eğimi ortalama değişim hızına eşittir; Ortalama Değer Teoremi kirişe paralel, aynı eğime sahip bir teğeti olan bir $\xi$ iç noktasının varlığını güvence altına alır.](../img/mdl-cal-mvt.svg)

<!--en:960c50e5-->
$[0,2]$ üzerinde $f(x)=x^2$ gibi basit bir örnekte kirişin eğimi $(4-0)/2=2$ olur ve $f'(\xi)=2\xi$ teğet eğimi tam orta nokta olan $\xi=1$ değerinde bu eğimi yakalar. Ancak teoremin her iç noktada türevlenebilirliği gerçekten şart koştuğuna dikkat edin. $[-1,1]$ üzerindeki mutlak değer fonksiyonu $|x|$, $f(-1)=f(1)$ koşulunu sağladığından kirişi yataydır; buna karşın hiçbir iç noktada eğim $0$ değildir: eğim solda $-1$, sağda $+1$ ve $0$ noktasında tanımsızdır.

<!--en:a559f814-->
**Önerme (Ortalama Değer Teoremi).** *$f$ fonksiyonu $[a,b]$ üzerinde sürekli ve $(a,b)$ üzerinde türevlenebilirse aşağıdaki bağıntıyı sağlayan bir $\xi \in (a,b)$ noktası vardır:*

<!--en:4bbc1d15-->
**İspat.** Önce Rolle teoremi olarak bilinen $f(a) = f(b)$ düz durumunu ele alalım. Gerçel analizin temel sonuçlarından biri olan **uç değer teoremine** başvuruyoruz: kapalı bir aralık üzerinde sürekli bir fonksiyon hem bir maksimuma hem de bir minimuma ulaşır :cite:`Rudin.1976`. Her iki ekstremum da uç noktalarda gerçekleşiyorsa $f$ sabittir ve iç bölgenin her yerinde $f' \equiv 0$ olur. Aksi halde en az bir ekstremum bir $\xi$ iç noktasında gerçekleşir ve Fermat lemması gereğince orada $f'(\xi)=0$ olur.

<!--en:c2455f66-->
Genel durum için uç noktaları düzleştirmek amacıyla kirişi çıkarırız. Eğilmiş fonksiyonu $\tilde f(x) = f(x) - \frac{f(b)-f(a)}{b-a}(x - a)$ olarak tanımlayalım. $\tilde f(a) = \tilde f(b) = f(a)$ olduğundan Rolle teoremi $\tilde f'(\xi) = 0$ koşulunu sağlayan bir $\xi$ iç noktası verir; bu da doğrudan yeniden düzenlenerek :eqref:`eq_mdl-mvt` ile verilen ifadeye dönüşür. $\blacksquare$

<!--en:4ccf1fe5-->
Sözlü olarak ifade edersek, bir aralık üzerindeki ortalama değişim hızı her zaman o aralığın içindeki bir noktada anlık değişim hızı olarak gerçekleşir. Bölüm boyunca iki sonuç tekrar tekrar karşımıza çıkacaktır:

<!--en:69e0c45d-->
1. *Bir aralık üzerinde $f'>0$ ise $f$ orada kesin artandır.* Aralıktaki herhangi bir $x_1<x_2$ çifti için :eqref:`eq_mdl-mvt` aralarında bir $\xi$ noktası için $f(x_2)-f(x_1)=f'(\xi)(x_2-x_1)>0$ verir. Aynı mantıkla $f'<0$ olması $f$'nin kesin azalan, $f'=0$ olması ise $f$'nin sabit olduğunu gösterir.

<!--en:9db76619-->
2. *Bir $\delta>0$ için $(x_0-\delta,x_0)$ üzerinde $f'<0$ ve $(x_0,x_0+\delta)$ üzerinde $f'>0$ sağlanıyorsa ve $f$ fonksiyonu $x_0$ noktasında sürekliyse $x_0$ katı bir yerel minimumdur.* İlk sonucu her iki tarafta uygulamak, $f$'nin soldan $x_0$ noktasına doğru indiğini ve sağa doğru oradan yükseldiğini gösterir.

<!--en:c6869431-->
Süregelen fonksiyonumuza dönersek her yerde $s'=\sigma>0$ olduğundan softplus fonksiyonu tüm $\mathbb R$ üzerinde kesin artandır.

<!--en:695cb818-->
## Tek Değişkende Gradyan İnişi

<!--en:6d3aae13-->
### Gradyan İnişi Adımı

<!--en:614f0fa7-->
Doğrusal yaklaşıklama, $f$ fonksiyonunun küçük bir $\epsilon$ adımına nasıl tepki vereceğini tahmin eder: $f(x+\epsilon)\approx f(x)+\epsilon f'(x)$. $f$ değerini azaltmak için $\epsilon$ adımını eğimle zıt işaretli seçmeliyiz. Pozitif bir $\eta>0$ *adım büyüklüğü* için $\epsilon=-\eta f'(x)$ koyduğumuzda doğrusal model şu değişimi öngörür:

<!--en:077e7236-->
bu ifade $f'(x)\neq0$ olduğu sürece kesin negatiftir. Eğim ister pozitif ister negatif olsun, eğimin tersi yönünde adım atmak doğrusal modeli eğimin karesiyle orantılı bir miktarda düşürür (:numref:`fig_mdl-gd-step`).

<!--en:701cb6a7-->
![1 boyutlu bir çanak üzerinde bir gradyan inişi adımı. $x$ noktasında teğet doğrusunun eğimi $f'(x)$ değerindedir; $-\eta f'(x)$ adımı eğimin tersi yönünde ilerleyip eğri üzerinde daha alçaktaki $x - \eta f'(x)$ noktasına iner ve düşüş birinci mertebeden $\eta f'(x)^2$ kadardır.](../img/mdl-cal-gd-step.svg)

<!--en:14aca6f3-->
Bu güncellemeyi ardışık olarak uygulamak tek boyutlu **gradyan inişini** verir:

<!--en:f2cd3b8b-->
Her adım yerel eğime karşı hareket eder ve yineleme $f'(x_t)=0$ olan bir *durağan noktada* durur. Bir sinir ağında $w_i\leftarrow w_i-\eta\,\partial\ell/\partial w_i$ ağırlık güncellemesinin her koordinatı bu biçimi alır ve tüm koordinatlar eşzamanlı güncellenir. $w=0$ noktasından başlayan lojistik kaybımızda eğim $\ell'(0)=-\tfrac12$ olduğundan $\eta$ büyüklüğündeki bir adım ağırlığı $\epsilon=\eta/2$ kadar taşır ve kayıpta $\eta/4$ kadarlık bir düşüş öngörür.

<!--en:cd600299-->
Doğrusal modelin çarpıcı bir kısıtına dikkat edin: öngördüğü $-\eta f'(x)^2$ değişimi, ne kadar devasa olursa olsun her $\eta > 0$ için negatiftir. Gerçekte ise aşırı büyük bir adım minimumu aşıp başladığı yerden daha yüksek bir noktaya konabilir. Teğet doğrusu eğrinin nasıl büküldüğüne dair hiçbir bilgi taşımadığından bizi bu tehlikeye karşı uyaramaz. En basit çanak olan $f(x)=x^2$ bile doğrusal tahminin nerede çöktüğünü açıkça gösterir.

<!--en:623fecc3-->
### İkinci Dereceden Durum

<!--en:78333258-->
$f(x)=x^2$ için eğim $f'(x)=2x$ olduğundan gradyan inişi güncellemesi şu biçime sadeleşir:

<!--en:46b38a21-->
Her adım mevcut yineleme değerini aynı $1-2\eta$ çarpanıyla çarparak $x_t=(1-2\eta)^t x_0$ kapalı biçimini verir. Dolayısıyla yinelemeler $x = 0$ minimumuna ancak ve ancak $|1 - 2\eta| < 1$, yani $0 < \eta < 1$ olduğunda yakınsar. Bu yakınsama aralığında küçük bir $\eta$ monoton biçimde $0$ değerine doğru süzülür, $\eta = \tfrac12$ tek adımda tam minimuma iner ve $\tfrac12 < \eta < 1$ minimumu aşarak içe doğru salınır. Tam $\eta = 1$ sınırında yinelemeler sonsuza dek $+x_0$ ile $-x_0$ arasında zıplar, $\eta > 1$ içinse patlar.

<!--en:86cb8db4-->
Bu yörüngeleri yan yana görmek için her rejimden birer tane olmak üzere beş farklı adım büyüklüğüyle $x_0=1$ noktasından on adım çalıştıralım.

<!--en:e6f7804e-->
Yazdırılan değerler $(1-2\eta)^{10}$ kapalı biçimli kuvvetleriyle örtüşür: temkinli $\eta=0.05$ adımı ancak $0.349$ değerine kadar inebilmiş, $\eta=0.9$ zikzak çizerek $0.107$ düzeyine inmiş, $\eta=1$ tam $1$ noktasına geri dönmüş ve $\eta=1.1$ şimdiden $6.19$ değerine ıraksamıştır. $\eta=1$ kararlılık eşiğinin $2/f''$ değerine eşit olduğuna dikkat edin; çünkü $x^2$ için $f''\equiv2$ olur. :numref:`subsec_mdl-descent-lemma` içinde göreceğimiz üzere bu bir rastlantı değildir: eğrilik üzerindeki herhangi bir $L$ sınırı, her düzgün fonksiyon için $2/L$ güvenli adım büyüklüğü eşiğini verir.

<!--en:e257ac00-->
## Eğrilik ve Taylor Serileri

<!--en:ac0ef235-->
Doğrusal yaklaşıklamaya ne kadar güvenebiliriz ve ne kadar büyük bir adım büyüklüğü güvenlidir? Her iki soru da eğimin kendisinin ne kadar hızlı değiştiğine bağlıdır.

<!--en:85cfe629-->
### İkinci Türev

<!--en:64e5738d-->
$f'$ kendi başına $x$ değişkeninin bir fonksiyonu olduğundan türevini bir kez daha alabiliriz. Sonuç, eğimin değişim hızını ölçen $f''=\frac{d^2f}{dx^2}=\frac{d}{dx}\bigl(\frac{df}{dx}\bigr)$ *ikinci türevidir*. Bu işlemi $n$ kez tekrarlamak $n$. türevi verir:

<!--en:43706672-->
Geometrik olarak $f''>0$ eğimin arttığı, yani grafiğin bir çanak gibi yukarı doğru büküldüğü anlamına gelir; $f''<0$ ise eğimin azaldığı, yani grafiğin bir kubbe gibi aşağı doğru büküldüğü anlamına gelir. Durağan bir noktada bu işaret yerel minimumu yerel maksimumdan ayırır.

<!--en:f6955fbe-->
**Önerme (ikinci türev testi).** *$f'(x_0)=0$ olsun ve $f''(x_0)$ değerinin var olduğunu varsayalım. $f''(x_0)>0$ ise $x_0$ katı bir yerel minimumdur; $f''(x_0)<0$ ise katı bir yerel maksimumdur.*

<!--en:181a40a8-->
**İspat.** $f'(x_0)=0$ olduğundan $f''(x_0)$ tanımı $f''(x_0)=\lim_{\epsilon\to0}f'(x_0+\epsilon)/\epsilon$ biçimine sadeleşir. Bu limit pozitifse $f'(x_0+\epsilon)/\epsilon$ oranı yeterince küçük tüm $\epsilon\neq0$ değerleri için pozitif olmalıdır. Dolayısıyla $f'(x_0+\epsilon)$ ifadesi $\epsilon$ ile aynı işareti taşır: $x_0$ noktasının hemen solunda negatif, hemen sağında pozitiftir. Ortalama Değer Teoreminin ikinci sonucu uyarınca $x_0$ katı bir yerel minimumdur. $f''(x_0)<0$ durumu da tüm işaretler ters çevrilerek bire bir aynı biçimde elde edilir. $\blacksquare$

<!--en:a3a17861-->
Bu ispatta asıl işin nerede yapıldığına dikkat edin: $f'$ türevinin yerel işaret örüntüsünü bir aralık üzerinde minimum güvencesine dönüştürmek Ortalama Değer Teoremini gerektirir. Ayrıca bu testin tüm tanım kümesini değil, yalnızca $x_0$ noktasının bir komşuluğunu belgelediğini unutmayın. Çok değişkenli duruma geçtiğimizde ikinci türevler matrisinin özdeğerlerinin işaretleri de aynı rolü üstlenecektir.

<!--en:62c75d6e-->
![İkinci türev testi. Satırlar: $f''(0)>0$ (çanak, minimum), $f''(0)<0$ (kubbe, maksimum) ve $x^3$, $x^4$ ile $-x^4$ fonksiyonlarının $f'(0)=f''(0)=0$ koşulunu paylaşmasına karşın $0$ noktasında sırasıyla bir büküm noktasına, bir minimuma ve bir maksimuma sahip olduğu $f''(0)=0$ durumu. Sütunlar: $f''$, $f'$, $f$.](../img/mdl-cal-second-derivative-1d.svg)

<!--en:e12571e4-->
Durağan bir noktada $f''(x_0)=0$ olduğunda test sessiz kalır (:numref:`fig_mdl-second-derivative-test`, alt satır): $x^3$, $x^4$ ve $-x^4$ fonksiyonlarının tümü $f'(0)=f''(0)=0$ eşitliğini sağlar; oysa $0$ noktası birincisi için büküm noktası, ikincisi için minimum ve üçüncüsü için maksimumdur. Bu tür düz durağan noktalarda kararı daha yüksek mertebeden türevler verir.

<!--en:be472720-->
### Taylor Polinomu

<!--en:dc8cff66-->
Teğet doğrusu bir $x_0$ taban noktasında $f$ fonksiyonunun değerini ve eğimini eşleştirir. Bükülmeyi de yakalamak için bir parabol uydurabiliriz. Genel bir $q(x)=ax^2+bx+c$ ikinci dereceden fonksiyonunun türevleri şöyledir:

<!--en:817a7b36-->
dolayısıyla eğriliği $2a$ sabitidir. $x_0$ noktasında $f$ eğriliğini eşleştirmek $a=f''(x_0)/2$ değerini, değeri ve eğimi eşleştirmek ise $b$ ile $c$ katsayılarını sabitler. $\sin'=\cos$ ve $\sin''=-\sin$ olan $f(x) = \sin(x)$ için $x_0$ noktasında en iyi uyan parabol şudur:

<!--en:9c1bdaba-->
Bu parabol sinüs eğrisinin bükülmesini izlediği için teğet doğrusuna kıyasla belirgin ölçüde daha geniş bir aralıkta doğruluğunu korur (:numref:`fig_mdl-best-parabola`, parabolün sıfırdan farklı eğriliğe sahip olması için $\sin x_0\neq0$ olan bir taban noktasında çizilmiştir).

<!--en:d2daa1d7-->
![Sinüs eğrisi ve $x_0$ noktasındaki iki yerel modeli: teğet doğrusu değeri ve eğimi eşleştirirken en iyi parabol eğriliği de eşleştirir ve daha geniş bir aralıkta doğru kalır.](../img/mdl-cal-best-parabola.svg)

<!--en:e8260767-->
$x_0=0$ noktasındaki süregelen fonksiyonumuz için $s(0)=\log2$, $s'(0)=\tfrac12$ ve $s''(0)=\tfrac14$ değerleri en iyi parabol olarak $\log2+\tfrac{x}{2}+\tfrac{x^2}{8}$ ifadesini üretir. Bunun ikinci dereceden katsayısı olan $\tfrac18$, $\ell(w)=s(-w)$ lojistik kaybı için $\text{gap}/\epsilon^2$ oranının yakınsadığı tam sabittir.

<!--en:810c233e-->
Aynı fikir herhangi bir $n$ derecesine genişler. $f$ fonksiyonunun $x_0$ noktasındaki $n$. dereceden **Taylor polinomu** şöyledir:

<!--en:461077b1-->
bu ifade, değeri ve ilk $n$ türevi $x_0$ noktasında $f$ ile uyuşan, derecesi en fazla $n$ olan biricik polinomdur. Faktöriyellerin ortaya çıkma nedeni, $(x-x_0)^i$ teriminin $x_0$ noktasında tam $i$ kez türevini almanın $i!$ üretmesi, diğer tüm terimlerin ise sıfırlanmasıdır. Bu gösterimde $P_1$ teğet doğrusu, $P_2$ ise en iyi paraboldür. Her türevin $1$ değerine eşit olduğu $x_0=0$ noktasındaki $e^x$ için $P_n(x)=\sum_{i=0}^n x^i/i!$ elde ederiz ve eklenen her yeni terim polinomun üstel eğriyi başlangıç noktasından biraz daha uzağa kadar sarmasını sağlar. $P_n$ polinomuna tam olarak ne kadar uzağa dek güvenebileceğimizi ve bu aralığın ötesinde hatasının ne kadar hızlı büyüdüğünü bilmek için kalan terimine ilişkin açık bir formüle ihtiyacımız vardır.

<!--en:3a895ef2-->
### Lagrange Kalanı

<!--en:d8f641d1-->
Ortalama Değer Teoremi, $P_n$ polinomunun hatası için bilinmeyen tek bir iç nokta cinsinden ifade edilen tam bir formül verir. Bölümün merkezinde bu sonuç yer alır: hem iniş lemması hem de Newton yönteminin karesel yakınsama hızı bunun $n=1$ özel durumundan doğrudan çıkar.

<!--en:a737bd70-->
**Önerme (Lagrange kalanı).** *$f$ fonksiyonu $x\neq x_0$ olmak üzere $x_0$ ve $x$ noktalarını içeren açık bir aralık üzerinde $(n+1)$ kez türevlenebilirse,*

<!--en:c8c93c52-->
*bağıntısı $x_0$ ile $x$ arasında kesin içeride yer alan bir $\xi$ noktası için sağlanır. $n = 0$ durumunun $f(x) = f(x_0) + f'(\xi)(x - x_0)$ biçimindeki Ortalama Değer Teoremini geri verdiğine dikkat edin.*

<!--en:0dbffda6-->
**İspat.** Tek incelikli adım doğru yardımcı fonksiyonu seçmektir; ondan sonraki her şey doğrudan türev alma işlemidir. $x$ noktasını sabitleyip $t$ taban noktasını değişken olarak görelim: $x_0$ ile $x$ arasındaki $t$ değerleri için şu fonksiyonu tanımlayalım:

<!--en:9606649a-->
bu ifade, $t$ merkezli Taylor polinomunun $x$ noktasındaki hatasından bu hatanın almasını beklediğimiz biçimdeki bir terimin çıkarılmış halidir. $M$ sabitini $G(x_0)=0$ olacak biçimde seçelim. İspat artık üç adımda tamamlanır.

<!--en:96a69a50-->
Birinci olarak $G$ her iki uç noktada da sıfırlanır. Seçtiğimiz $M$ değeri $G(x_0)=0$ olmasını güvence altına alır; $t=x$ noktasında $(x-t)$ ifadesinin her pozitif kuvveti sıfırlandığından ve $k=0$ terimi de $f(x)-f(x)=0$ bıraktığından $G(x)=0$ eşitliği de sağlanır. Dolayısıyla Rolle teoremi, $x_0$ ile $x$ arasında kesin içeride kalan ve $G'(\xi)=0$ sağlayan bir $\xi$ noktasının varlığını garanti eder.

<!--en:b09aec8f-->
İkinci olarak $G(t)$ ifadesinin $t$ değişkenine göre türevini alalım. Çarpım kuralı uyarınca $k\geq1$ olan her toplam terimi,

<!--en:664954c3-->
miktarında $G'(t)$ türevine katkıda bulunurken $k=0$ terimi $-f'(t)$ katkısı verir. Komşu terimler çiftler halinde birbirini götürür (toplam teleskopik olarak sadeleşir) ve geriye yalnızca en yüksek mertebeli türev ile $M$ teriminin türevi kalır:

<!--en:b18a25d9-->
Üçüncü olarak ifadeyi $t=\xi$ noktasında değerlendirelim. $\xi$ noktası $x_0$ ile $x$ arasında kesin içeride yer aldığından $(x-\xi)^n\neq0$ olur ve böylece $G'(\xi)=0$ koşulu $M=f^{(n+1)}(\xi)$ olmasını zorunlu kılar. Bunu tekrar $G(x_0)=0$ eşitliğinde yerine koymak :eqref:`eq_mdl-lagrange` bağıntısını verir. $\blacksquare$

<!--en:0c4020b7-->
Kalan terimi tıpkı Taylor polinomunun bir sonraki terimine benzer; tek farkı $(n+1)$. türevin $x_0$ yerine bilinmeyen bir $\xi$ iç noktasında hesaplanmasıdır. Dolayısıyla $f^{(n+1)}$ türevi $x_0$ yakınında sınırlı kaldığı sürece hata $|x-x_0|^{n+1}$ ile ölçeklenir: eşleştirilen her ek türev doğruluk mertebesini bir artırır.

<!--en:2854117f-->
Bunu süregelen fonksiyonumuz üzerinde sınayalım. Softplus için $s'''=\sigma(1-\sigma)(1-2\sigma)$ ifadesi $0$ noktasında sıfırlanır ve $s''''(0)=-\tfrac18$ değeri dördüncü dereceden şu polinomu verir:

<!--en:9b5ef4e3-->
$x=0.5$ noktasında bu polinom, gerçek değer olan $s(0.5)=0.974077$ karşısında yalnızca $5\times10^{-6}$ hatayla $0.974072$ sonucunu verir. Hatta hata, bir $x^5$ tahmininin düşündüreceğinden de küçüktür; çünkü $s(x)-\tfrac{x}{2}=\log\bigl(2\cosh\tfrac{x}{2}\bigr)$ çift fonksiyondur, dolayısıyla daha yüksek tüm tek dereceli terimler yok olur ve sıfırdan farklı bir sonraki terim altıncı mertebedendir. Bu dördüncü dereceden terim, önceki betiğimizin $\epsilon=0.1$ için neden $0.1250$ yerine $0.1249$ yazdırdığını da açıklar: orada gördüğümüz değer $\tfrac18-\tfrac{\epsilon^2}{192}=0.12495$ idi.

<!--en:76b8aaa6-->
$h^{n+1}$ ölçeklenmesini doğrudan kodla kontrol edebiliriz. $P_n$ polinomunun $|x|\le h$ penceresindeki en kötü durum hatası $h^{n+1}$ gibi davranıyorsa $h$ yarıya indirildiğinde en büyük hata $2^{n+1}$ çarpanına bölünmelidir: teğet doğrusu için $4$, parabol için $8$ ve kübik polinom için $16$. Bu öngörüyü $x_0=0$ noktasında $e^x$ üzerinde doğrulayalım.

<!--en:be6252a3-->
Ölçülen oranlar gerçekten de $4$, $8$ ve $16$ yakınında yer alır ve log–log grafiğinde üç hata eğrisi $n+1$ ile uyumlu biçimde eğimleri $2$, $3$ ve $4$ olan doğrular olarak görünür. Daha geniş pencerelerde oranlar kuramsal değerleri biraz aşar; çünkü kalandaki $e^{\xi}$ çarpanı oralarda daha büyüktür.

<!--en:7aaf925c-->
Lagrange kalanı, sonsuz Taylor serisinin ne zaman fonksiyonun kendisini yeniden ürettiği sorusunu da yanıtlar. $e^x$ için her türev yine $e^x$ olduğundan $x_0=0$ etrafında :eqref:`eq_mdl-lagrange` ifadesi şunu verir:

<!--en:5449b527-->
Sabit herhangi bir $x$ için faktöriyeller sonunda kuvvetleri geçtiğinden $n\to\infty$ iken sağ taraf sıfırlanır. Böylece şu seri açılımı

<!--en:bb1df70a-->
tüm $\mathbb R$ üzerinde elde edilir. Yine de dikkatli olun: sonsuz sayıda türeve sahip olmak bir fonksiyonun kendi Taylor serisine eşit olmasını garanti etmez. $f(0) = 0$ ile genişletilen $f(x) = e^{-1/x^2}$ fonksiyonunun her bir türevi $0$ noktasında sıfırlanır; bu yüzden başlangıç noktasındaki Taylor serisi özdeş olarak sıfırdır ve $f$ ile yalnızca $x=0$ noktasında uyuşur (:numref:`fig_mdl-smooth-not-analytic`). Neyse ki ileride yapacağımız hiçbir şey sonsuz serilere dayanmaz: yalnızca hatası :eqref:`eq_mdl-lagrange` ile doğrudan sınırlanan sonlu $P_n$ Taylor polinomlarıyla çalışacağız.

<!--en:4f2faf4a-->
![Düzgün $f(x) = e^{-1/x^2}$ fonksiyonunun başlangıç noktasındaki tüm türevleri sıfıra eşittir, bu nedenle oradaki Taylor serisi özdeş olarak sıfırdır. Seri her yerde yakınsamasına karşın $f$ ile yalnızca $x = 0$ noktasında örtüşür: sonsuz türevlenebilirlik analitikliği gerektirmez.](../img/mdl-cal-smooth-not-analytic.svg)

<!--en:66f81886-->
### İniş Lemması

<!--en:e4631a26-->
Eğrilik üzerindeki bir sınır, tıpkı $x^2$ için yaptığı gibi gradyan inişinin herhangi bir düzgün fonksiyonu düşürmesini güvence altına alır mı? $n=1$ için yazılan Lagrange kalanı buna evet yanıtını verir. Bu bölümdeki tüm sonuçlar arasında optimizasyon kuramının en çok kullandığı sonuç budur.

<!--en:814e3ddb-->
**Önerme (iniş lemması).** *$f$ fonksiyonu $x$ ve $x-\eta f'(x)$ noktalarını içeren açık bir $I$ aralığı üzerinde iki kez türevlenebilir olsun ve $I$ üzerinde $|f''|\le L$ sağlansın. Bu durumda*

<!--en:32e8fa39-->
*Özellikle $0 < \eta < 2/L$ ve $f'(x) \neq 0$ olduğu her durumda $f$ kesin olarak azalır; güvenceli düşüş $\eta = 1/L$ seçiminde en büyük değerine ulaşır ve bu noktada $f'(x)^2/(2L)$ değerine eşittir.*

<!--en:990c587d-->
**İspat.** Herhangi bir $u$ adımı için $n=1$ mertebeli Lagrange kalanı $f(x+u)=f(x)+f'(x)u+\tfrac12f''(\xi)u^2\le f(x)+f'(x)u+\tfrac L2u^2$ eşitsizliğini verir. $u=-\eta f'(x)$ koymak sağ tarafı $f(x)-\eta(1-L\eta/2)f'(x)^2$ biçimine dönüştürür. $\eta<2/L$ olduğunda $1-L\eta/2$ çarpanı pozitiftir ve ikinci dereceden $\eta(1-L\eta/2)$ ifadesi en büyük değerine $\eta=1/L$ noktasında ulaşır. $\blacksquare$

<!--en:851c6b1b-->
Geometrik olarak lemma, bilinmeyen $f''(\xi)$ yerel eğriliğini en kötü durum sınırı olan $L$ ile değiştirir. Elde edilen ikinci dereceden $f(x)+f'(x)u+\tfrac L2u^2$ ifadesi, $x$ noktasında $f$'ye değen ve tüm $I$ boyunca onun üstünde kalan bir üst sınır parabolü görevi görür. $\eta=1/L$ adımı yalnızca bu tavan parabolünün tam minimum noktasına sıçrar (:numref:`fig_mdl-descent-lemma`). Bu sınır, düzgün optimizasyonun temel işgücüdür :cite:`Nesterov.2018`. Üstelik ikinci türevin varlığını bile şart koşmaz: herhangi iki noktadaki eğimlerin aralarındaki uzaklığın en fazla $L$ katı kadar farklılaşması anlamına gelen $|f'(u)-f'(v)|\le L|u-v|$ koşulu, yani $f'$ türevinin *$L$-Lipschitz* olması yeterlidir. Çok değişkenli optimizasyonda kullanılan biçim budur (:numref:`sec_mdl-gradient-based-optimization`) ve :exref:`ex_mdl-single-variable-calculus-logistic-smoothness` alıştırması bunu tek değişkende ispatlar.

<!--en:129d3cee-->
![$|f''|\le L$ için $f(x) + f'(x)u + \frac{L}{2}u^2$ ifadesi, taban noktasında $f$'ye eşit olan ve $u$ adımında tanımlı ikinci dereceden bir üst sınırdır. $\eta = 1/L$ seçilen gradyan adımı bu sınırı en küçükler ve en az $\frac{1}{2L}f'(x)^2$ kadar düşüşü güvence altına alır. Burada $L = 4$ ile $f(x) = \sin(2x)$ alınmıştır ve gerçek düşüş en kötü durum güvencesini aşar.](../img/mdl-cal-descent-lemma.svg)

<!--en:e076e487-->
Lemmayı tanıdık iki fonksiyon üzerinde sınayalım. $x^2$ için $L=2$ olduğundan $2/L=1$ kapalı biçimden bulduğumuz tam kararlılık eşiğini geri verir. Lojistik kayıp için eşitlik $w=0$ noktasında sağlanmak üzere $\ell''(w)=\sigma(-w)\bigl(1-\sigma(-w)\bigr)\le\tfrac14$ olduğundan $L=\tfrac14$ olur ve her $\eta<8$ adım büyüklüğünün herhangi bir başlangıç ağırlığından itibaren $\ell$ kaybını düşürmesi garanti edilir. $w=0$ noktasından $\eta=1$ ile başlamak ağırlığı $w_1=0.5$ değerine taşır: üst sınır kaybın en fazla $0.693147-(1-\tfrac18)\cdot\tfrac14=0.4744$ olacağını garanti ederken gerçek değer $\ell(0.5)=0.4741$ çıkar. Bu kısa adım boyunca eğrilik en büyük değeri olan $L$ yakınında kaldığı için sınır neredeyse sıkıdır. Daha büyük olan $\eta=4=1/L$ adımıyla sınır $0.1931$ vaat ederken gerçek kayıp $\ell(2)=0.1269$ düzeyine kadar iner: başlangıç noktasından uzaklaştıkça eğrilik düzleşir, böylece eğri en kötü durum tavanının öngördüğünden de fazla alçalır.

<!--en:af725eeb-->
### Newton Yöntemi

<!--en:9995d277-->
İniş lemması ikinci dereceden modelini küresel en kötü durum eğriliği $L$ ile kurar. Bunun yerine mevcut yineleme noktasındaki gerçek yerel eğrilik olan $f''(x_t)$ değerini kullanırsak herhangi bir ikinci dereceden fonksiyonu tek sıçrayışta en küçükleyen bir adım elde ederiz. $x_t$ noktasındaki yerel model, ikinci mertebeden $P_2$ Taylor polinomudur:

<!--en:8ed9abca-->
$f''(x_t)>0$ olduğu her durumda bu parabol yukarı doğru açılır ve biricik bir minimum noktasına sahiptir. $q'(x) = f'(x_t) + f''(x_t)(x - x_t) = 0$ yazıp $x$ için çözmek **Newton yöntemi** güncellemesini verir:

<!--en:7326a227-->
Bu ifade, uyarlamalı $1/f''(x_t)$ yerel adım büyüklüğüne sahip bir gradyan adımıdır ve yukarı açılan her parabolde tek adımda tam minimum noktasına iner. :numref:`fig_mdl-newton-step`, minimum noktası $x^\star=1$ olan $f(x)=x^4/4-x$ üzerinde bir adımı gösterir. $x_t=2$ noktasında $f(2)=2$, $f'(2)=7$ ve $f''(2)=12$ olduğundan parabolün minimumu $x_{t+1}=2-7/12=1.4167$ noktasında yer alır.

<!--en:4d0e4fda-->
![$x_t=2$ noktasından $f(x)=x^4/4-x$ üzerinde bir Newton adımı. $q$ parabolü $x_t$ noktasında $f$'nin değerini, eğimini ve eğriliğini eşleştirir; minimumu bir sonraki yineleme olan $x_{t+1}=x_t-f'(x_t)/f''(x_t)=2-7/12$ noktasıdır ve $x^\star=1$ minimumuna daha yakındır.](../img/mdl-cal-newton-step.svg)

<!--en:d72c84d8-->
$x_0=2$ noktasından başlayarak Newton yönteminin $x^4/4-x$ üzerinde ne kadar hızlı yakınsadığını görelim ve ayrıca $x_0=1.4$ ile $x_0=1.3$ noktalarından başlayarak ikinci bir fonksiyon olan $x\arctan x-\tfrac12\log(1+x^2)$ üzerinde ne olduğunu test edelim. Sayıları inceledikten hemen sonra bu ikinci örneği çözümlüyor olacağız.

<!--en:118f3835-->
$x^4/4-x$ üzerinde hatalar sırasıyla $1.0$, $0.42$, $0.11$, $1.1\times10^{-2}$, $1.1\times10^{-4}$ ve $1.2\times10^{-8}$ değerlerinden hızla çakılır: minimuma yeterince yaklaşıldığında her adım bir önceki hatanın karesini alır ve doğru basamak sayısını kabaca ikiye katlar. Buna karşılık $x^2$ üzerindeki gradyan inişi hatayı her adımda sabit bir $|1-2\eta|$ çarpanıyla küçülterek her yinelemede yalnızca sabit sayıda doğru basamak kazanabiliyordu.

<!--en:21994308-->
Hatanın neden karesinin alındığını Lagrange kalanı açıklar. $x^\star$ bir durağan nokta olsun ve $e_t=x_t-x^\star$ adım $t$'deki hatayı göstersin. :eqref:`eq_mdl-lagrange` bağıntısını $n=1$ ile $x_t$ taban noktası etrafında $f'$ fonksiyonuna uygulayıp $x^\star$ noktasında değerlendirmek $0=f'(x_t)-f''(x_t)\,e_t+\tfrac12f'''(\xi_t)\,e_t^2$ eşitliğini verir. İfadeyi $f''(x_t)\neq0$ değerine bölüp :eqref:`eq_mdl-newton` ile verilen Newton güncellemesini yerine koymak şu sonucu bırakır:

<!--en:40852cc7-->
bu bağıntı, $f$ üç kez türevlenebilir olduğu sürece $x_t$ ile $x^\star$ arasındaki bir $\xi_t$ noktası için geçerlidir. $x^4/4-x$ için ön çarpan $f'''(1)/(2f''(1))=6/(2\cdot3)=1$ değerine yakınsar ve yazdırılan hatalar da gerçekten $e_{t+1}/e_t^2\approx0.42$, $0.64$, $0.87$ ve $0.99$ oranlarını verir. Pozitif eğrilikli bir minimuma yeterince yakın herhangi bir başlangıç noktasından karesel yakınsamayı veren genel çok değişkenli teorem :numref:`sec_mdl-curvature-methods` içinde yer alır.

<!--en:bdfb2ead-->
"Yeterince yakın" koşulu katı dışbükey bir fonksiyon için bile vazgeçilmezdir. $f'(x)=\arctan x$ ve $f''(x)=1/(1+x^2)>0$ türevlerine sahip olduğundan $0$ noktasında biricik küresel minimumu bulunan katı dışbükey $f(x)=x\arctan x-\tfrac12\log(1+x^2)$ fonksiyonunu ele alalım. $x_0=1.4$ noktasından başlandığında yukarıdaki ikinci döngü $-1.41, 1.45, -1.55, 1.85, -2.89, 8.71$ değerlerini yazdırır: Newton yöntemi şiddetle ıraksar. Biraz daha yakındaki $x_0=1.3$ noktasından başlandığında ise düzgünce yakınsar ($-1.16$, $0.86$, $-0.37$, $0.03$, …); yakınsama ile ıraksama arasındaki eşik $x_0\approx1.39$ civarındadır.

<!--en:bc982c8c-->
Neyin ters gittiğini yerel parabol açıklar. Başlangıç noktasından uzakta $1/(1+x^2)$ eğriliği çok küçülür; bu yüzden yaklaşık $q$ parabolü neredeyse düzleşir ve kendi minimumunu $x^\star$ noktasının çok ötesine yerleştirir. Standart çözüm, adımı $f$ değerinin gerçekten azalmasını güvence altına alacak biçimde seçilen bir çarpanla küçültmektir; bu tekniğe *sönümleme* (damping) adı verilir. Sönümlü Newton adımlarını ve yüksek boyutlarda bunları hesaplamanın maliyetini :numref:`subsec_mdl-why-not-newton` içinde inceliyoruz.

<!--en:355856d9-->
## Türevlenemeyen Noktalar

<!--en:78ec9c2c-->
Her $\mathrm{ReLU}$ ağı köşelerle doludur: $\mathrm{ReLU}(x)=\max(0,x)$ fonksiyonunun $0$ noktasında türevi yoktur. Buna karşın geri yayılım orada yine de bir sayı döndürür. Hangi sayıyı seçer ve bu sayı hangi anlamda geçerli bir eğimdir?

<!--en:65a5eb8f-->
### Tek Taraflı Türevler

<!--en:c941889c-->
:eqref:`eq_mdl-der_def` fark bölümü sorunu anında gözler önüne serer. $x = 0$ noktasında $f(x) = |x|$ için,

<!--en:66f0f691-->
Oran $0$ noktasının her iki yanında da sabittir, fakat iki sabit birbiriyle uyuşmaz. Sağdan yaklaşırken grafik $+1$ eğimiyle yükselir; soldan yaklaşırken $-1$ eğimiyle düşer. Bu limitler $f'_+(0) = +1$ ve $f'_-(0) = -1$ **tek taraflı türevleridir** ve olağan türev ancak bu ikisi çakıştığında vardır. $\mathrm{ReLU}$ için $0$ noktasında yapılan aynı hesap, düz sol tarafta $f'_-(0) = 0$ ve sağ tarafta $f'_+(0) = 1$ verir. Bu köşelerde hiçbir teğet eğimi yoktur, ancak otomatik türev motoru yine de bir sayı döndürmek zorundadır. Otomatik türevin gerçekte ne döndürdüğünü kontrol edelim.

<!--en:be3cabe4-->
$\mathrm{ReLU}'(0)$ için otomatik türev, sol tarafın eğimi olan $0$ değerini döndürür. $0$ noktasındaki $\frac{d}{dx}|x|$ içinse uzlaşımla seçilmiş sabit bir değer döndürür.

<!--en:f5dcc217-->
Burada $\operatorname{sign}(0)=0$ uzlaşımını izleyerek $0$ döndürür.

<!--en:58bdab3b-->
JAX sağ tarafın eğimi olan $1$ değerini döndürür.

<!--en:d09bfb56-->
### Alt Gradyanlar ve En Uygunluk

<!--en:be926880-->
Bir köşenin tek bir teğet doğrusu olmasa da köşede grafiğe değip hiçbir yerde grafiğin üstüne çıkmayan koskoca bir doğrular ailesi vardır. Tüm kirişleri grafiğinin üzerinde veya üstünde kalan *dışbükey* bir fonksiyon için (:numref:`sec_mdl-convexity`) teğetin rolünü bu destek doğruları üstlenir. Bir $g$ sayısı aşağıdaki eşitsizliği sağlıyorsa dışbükey $f$ fonksiyonunun $x$ noktasındaki bir **alt gradyanı** (subgradient) olarak adlandırılır:

<!--en:cda96e2a-->
bu koşul, $(x, f(x))$ noktasından $g$ eğimiyle geçen doğrunun her yerde $f$ grafiğinin üzerinde veya altında kalması demektir. $x$ noktasındaki tüm alt gradyanların kümesi $\partial f(x)$ **alt diferansiyelidir** :cite:`Rockafellar.1970`. $f$ fonksiyonunun türevlenebilir olduğu her noktada $\partial f(x)$ yalnızca tek bir sayıyı, yani $f'(x)$ değerini içerir. Bir köşede ise :numref:`fig_mdl-relu-corner` içindeki destek doğruları yelpazesine karşılık gelecek biçimde tek taraflı türevler arasındaki kapalı aralığa genişler:

<!--en:134d1b8e-->
Yukarıda otomatik türevin döndürdüğü her değer ilgili aralığın içinde yer alır.

<!--en:8049d886-->
![İki köşe ve alt diferansiyelleri: $|x|$ (sol) ve $\mathrm{ReLU}$ (sağ) için başlangıç noktasından geçen ve eğimleri sırasıyla $\partial|x|(0)$ ile $\partial\,\mathrm{ReLU}(0)$ üzerinde değişen destek doğruları yelpazesi. Köşelerin dışında tek bir teğet vardır ve alt diferansiyel olağan türeve daralır.](../img/mdl-cal-relu-corner.svg)

<!--en:24482ece-->
Süregelen fonksiyonumuz bu aralığın nereden geldiğini sezgisel olarak gösterir. Keskinleştirilmiş softplus fonksiyonu $\mathrm{softplus}_\beta(x)=\tfrac1\beta s(\beta x)$, $\beta\to\infty$ iken $\mathrm{ReLU}(x)$ fonksiyonuna yakınsar ve türevi $\sigma(\beta x)$ değeridir (:numref:`fig_mdl-softplus-relu`). $x=\pm0.1$ noktalarında eğimler $\beta=4$ iken $0.40$ ve $0.60$ olup $\beta=16$ olduğunda $0.17$ ve $0.83$ değerlerine keskinleşir. $[0,1]$ alt diferansiyeli, $\beta\to\infty$ ve $x\to0$ birlikte gerçekleşirken bu düzgün yaklaşıklamaların yaklaştığı eğimlerin tam kümesidir.

<!--en:340448b2-->
![Köşeyi yumuşatmak. Sol: $\beta$ büyüdükçe $\mathrm{softplus}_\beta(x)=\frac1\beta\log(1+e^{\beta x})$ fonksiyonu $\mathrm{ReLU}$ fonksiyonuna yaklaşır. Sağ: $\sigma(\beta x)$ eğimi dikleşerek $0$ ile $1$ arasındaki basamağa dönüşür; $x=0$ yakınında düzgün komşuların eğimleri, $\mathrm{ReLU}$ fonksiyonunun köşedeki alt diferansiyeli olan $[0,1]$ aralığını doldurur.](../img/mdl-cal-softplus-relu.svg)

<!--en:ad5bda0b-->
Alt gradyanlar aynı zamanda temiz bir en uygunluk testi sunar. :eqref:`eq_mdl-subgrad` bağıntısında $g=0$ koymak tüm $y$ değerleri için $f(y)\ge f(x)$ verir; dolayısıyla bir $x$ noktası ancak ve ancak şu koşul sağlandığında dışbükey bir $f$ fonksiyonunun küresel minimumudur:

<!--en:165cda7d-->
Eşdeğerliğin her iki yönü de bu tek satırdan hemen görülür. $|x|$ için $0 \in [-1,1]$ üyeliği, başlangıç noktasında türev bulunmamasına rağmen orayı küresel minimum olarak belgeler. Buna karşılık dışbükeylik olmadığında $f'(x)=0$ yalnızca gerekli bir koşuldur (Fermat lemması): $x^3$ fonksiyonu $f'(0)=0$ eşitliğini sağlar ama hiçbir minimumu yoktur.

<!--en:918a5c38-->
Alt gradyanları çok değişkenli duruma :numref:`sec_mdl-convexity` içinde genişleteceğiz, ancak önemli bir uyarı tam buraya aittir: gerçek bir gradyan adımının aksine alt gradyan adımının fonksiyonu düşürmesi garanti değildir. Tam $|x|$ minimumunda $g = \tfrac12$ geçerli bir alt gradyandır; ne var ki $x=-\eta/2$ noktasına adım atmak $|x|$ değerini fiilen büyütür. Bu nedenle alt gradyan yöntemleri her adımda ilerlemeyi garanti ederek değil, adım büyüklüklerini kademeli olarak küçülterek yakınsar :cite:`Nesterov.2018`.

<!--en:ccdc6f82-->
### Ağdaki Kırılma Noktaları

<!--en:b48aa6cb-->
Bir sinir ağındaki her kırılma noktası $|x|$, $\mathrm{ReLU}$ veya menteşe kaybı gibi yalın bir dışbükey yapıtaşından doğar. Kırılma noktasında otomatik türev, o bloğun alt diferansiyelinden sabit bir eleman seçer (örneğin $\mathrm{ReLU}'(0)=0$) ve zincir kuralını kullanarak bunu çevreleyen bileşke boyunca yayar. Ne yazık ki tek tek parçaların geçerli alt gradyanlarını zincirleme çarpmak, bileşke fonksiyonun alt gradyanı bile olmayan bir sayı üretebilir. En basit karşı örnek dolambaçlı biçimde yazılmış birim fonksiyondur:

<!--en:cc1d3d46-->
Her yerde $\varphi(x)=x$ olduğundan $0$ noktasındaki tek gerçek eğimi $1$ değeridir. Oysa zincir kuralını mekanik olarak uygulamak $\varphi'(x) = \mathrm{ReLU}'(x) + \mathrm{ReLU}'(-x)$ ifadesini verir; bu da $\mathrm{ReLU}'(0)=0$ uzlaşımının $0 + 0 = 0$ ürettiği $x=0$ noktası dışında her yerde $1$ değerine eşittir. Otomatik türevin gerçekten bunu yaptığını doğrulayalım.

<!--en:f156c889-->
Öngörüldüğü gibi otomatik türev birim fonksiyon için $0$ eğimini bildirir.

<!--en:83908fe4-->
Böyle bir hatayı tetiklemek, bir ön etkinleştirmenin tam olarak $0$ üzerine düşmesini gerektirir. Kesin gerçel sayı aritmetiğinde veriler ve başlangıç ağırlıkları sürekli dağılımlardan çekildiğinde bu olay herhangi bir sabit adımda sıfır olasılıkla gerçekleşir. Ancak sonlu kayan nokta aritmetiğinde tam sıfırlar gerçekten ortaya çıkar. :citet:`Bertoin.Bolte.Gerchinovitz.ea.2021` bunun küçük bir tam bağlı ağ üzerinde ne sıklıkla yaşandığını ölçtü. Burada, yayımlanmış deneylerdeki bir yazılım hatasını onaran ve bazı sonuçları tersine çeviren yazarların 2023 düzeltme yazısındaki (makalenin güncellenmiş arXiv sürümündeki) rakamları aktarıyoruz. $\mathrm{ReLU}'(0)=0$ ve $\mathrm{ReLU}'(0)=1$ ile çalıştırılan geri yayılım, 16 bitlik hassasiyette her ilkleme için, 32 bitlik hassasiyette tüm ilklemelerin yarısından biraz azı için en az bir mini yığında farklı gradyanlar üretirken 64 bitlik hassasiyette hiçbir ilklemede fark üretmedi.

<!--en:6a637d3a-->
Bu uyuşmazlıkların eğitimi etkileyip etkilemediği ayrı bir sorudur ve yanıt iç rahatlatıcıdır: pratikte hiç etkilemez. 32 bitlik aritmetikte milyonda yalnızca birkaç mini yığın etkilenir ve onlarda bile iki gradyan yalnızca yaklaşık $10^{-3}$ düzeyinde bağıl bir fark gösterir. Düzeltilmiş deneylerde $[0,1]$ aralığındaki herhangi bir $\mathrm{ReLU}'(0)$ seçimi neredeyse özdeş eğitim kaybı ve test doğruluğu verir; eğitim yalnızca $\mathrm{ReLU}'(0)=10^4$ gibi uç seçimlerde bozulur ki yığın normalleştirmesi ve Adam onları bile dizginler. Dolayısıyla bu uzlaşım çalıştırmalar arasındaki küçük sayısal farkların gerçek ama zararsız bir kaynağıdır. :exref:`ex_mdl-single-variable-calculus-chained-subgradients` alıştırması bu davranışı küçük ölçekte inceler.

<!--en:bb2fdc59-->
Bu bölümdeki her şey tek bir skaler ağırlıkla ilgiliydi. Bir sinir ağında ise birlikte hareket eden milyonlarca ağırlık vardır: hangi ortak yönün kaybı düşürdüğü ve yüksek boyutlarda eğriliğin ne anlama geldiği :numref:`sec_mdl-multivariable_calculus` konusudur.

<!--en:30ac03ff-->
## Özet

<!--en:85f1e1aa-->
$f'(x)$ türevi, $f(x+\epsilon)=f(x)+\epsilon f'(x)+o(\epsilon)$ doğrusal yaklaşıklamasının eğimidir. Bu yaklaşıklamadan ispatlanan toplam, çarpım ve zincir kuralları, softplus için $s'=\sigma$ örneğinde olduğu gibi kısa bir temel fonksiyonlar tablosundan kurulan her bileşkenin türevini almamızı sağlar. Tek tek noktalardaki eğimlerden aralıklar üzerindeki güvencelere geçmek için Ortalama Değer Teoremine ve onun yüksek mertebeli uzantısı olan Lagrange kalanına dayanırız; $f^{(n+1)}$ sınırlı olduğunda Lagrange kalanı $n$. dereceden Taylor polinomunun hatasını $|x-x_0|^{n+1}$ büyüklüğünün bir katıyla sınırlar.

<!--en:967cdbf6-->
$n=1$ mertebesinde uygulanan Lagrange kalanı iniş lemmasını verir: adım aralığında $|f''|\le L$ ve $f'(x)\neq0$ ise $0<\eta<2/L$ koşulunu sağlayan her gradyan adımı $f$ değerini kesin olarak düşürür. Küresel $L$ sınırını yerel $f''(x_t)$ eğriliğiyle değiştirmek $-f'/f''$ Newton adımını üretir; bu adım $f''>0$ olan bir minimum yakınında hatanın karesini alır, ancak katı dışbükey bir fonksiyonda bile minimumdan uzakta ıraksayabilir. Son olarak dışbükey bir fonksiyonun türevlenemeyen köşelerinde türevin yerini $\partial f(x)$ alt diferansiyeli alır ve $0\in\partial f(x)$ koşulu küresel minimumları karakterize eder; otomatik türev her kırılma noktasında tek bir eleman seçer ve kayan nokta aritmetiğinde bu seçimleri zincirlemek her zaman gerçek bir alt gradyan üretmese de eğitim üzerindeki etkisi ihmal edilebilir düzeydedir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:f54af9d8-->
1. **Lojistik kaybın düzgünlüğü.** :eqref:`eq_mdl-descent` ile verilen iniş lemması eğrilik üzerinde bir $L$ sınırı gerektirir.
    1. Bir aralık üzerinde $|f''| \le L$ olduğunda $f'$ türevinin orada $L$-Lipschitz olduğunu göstermek için :eqref:`eq_mdl-mvt` ile verilen Ortalama Değer Teoremini kullanın. Tersine, iki kez türevlenebilir bir $f$ fonksiyonunun $f'$ türevi $L$-Lipschitz ise $|f''| \le L$ sağlandığını :eqref:`eq_mdl-der_def` tanımından gösterin.
    1. Tek bir $w$ ağırlığına, $a_i \in \mathbb{R}$ girdilerine ve $y_i \in \{-1, 1\}$ etiketlerine sahip lojistik regresyon şu kaybı en küçükler:

       $$\ell(w) = \frac{1}{n}\sum_{i=1}^{n} \log\bigl(1 + e^{-y_i a_i w}\bigr).$$

       $\ell''$ türevini $\sigma$ cinsinden ifade edin. $\ell'$ türevinin tüm $\mathbb{R}$ üzerinde $L$-Lipschitz olmasını sağlayan en küçük $L$ değerini ve :eqref:`eq_mdl-descent` bağıntısının her başlangıç noktasından düşüşü garanti ettiği adım büyüklüklerini bulun.
    1. $f$ yalnızca türevlenebilir olduğunda ve $f'$ adım aralığı üzerinde $L$-Lipschitz olduğunda iniş lemmasını ispatlayın. $u=-\eta f'(x)$ için $\psi(t)=f(x+tu)-f(x)-tf'(x)u-\tfrac L2t^2u^2$ tanımlayın. $t\in[0,1]$ için $\psi(0)=0$ ve $\psi'(t)=u\,\bigl(f'(x+tu)-f'(x)\bigr)-Ltu^2\le0$ olduğunu gösterin ve Ortalama Değer Teoreminden $\psi(1)\le0$ sonucuna ulaşın. Optimizasyonun çok değişkenli fonksiyonlar için kullandığı lemma biçimi budur.
   :exlabel:`ex_mdl-single-variable-calculus-logistic-smoothness`

<!--en:3385ce11-->
1. **Entropi ekstremumları.** $p$ olasılığıyla yazı gelen bir madeni paranın ikili entropisi şöyledir:

   $$H(p) = -p\log p - (1-p)\log(1-p), \qquad 0 < p < 1.$$

    1. $f(0) = 0$ limit değeri olmak üzere $x \ge 0$ üzerinde $f(x) = x\log x$ fonksiyonunun minimumunu bulun. Minimum neden $x = 0$ sınırında yer almaz?
    1. $H'(p) = -\log\frac{p}{1-p}$ olduğunu, yani $p$ değerinin negatif logitine eşit olduğunu gösterin. $H$ fonksiyonunun durağan noktasını bulun ve ikinci türev testiyle sınıflandırın.
    1. $p \to 0$ iken $H'(p)$ limitini bulun. Ardından parayı $p = \sigma(z)$ olacak biçimde $z$ logitiyle parametrelendirin ve $\frac{d}{dz}H(\sigma(z))$ türevini hesaplayın. Bu iki parametrelendirmeden hangisinde $H$ eğimi tüm tanım kümesi üzerinde Lipschitz sürekli olur ve böylece :eqref:`eq_mdl-descent` bağıntısı her başlangıç noktası için $-H$ üzerinde tek bir gradyan inişi adım büyüklüğünü güvence altına alır?

<!--en:213fb566-->
1. **Yozlaşmış minimumlarda Newton yöntemi.** $p > 1$ için $f_p(x) = |x|^p/p$ fonksiyonu dışbükeydir ve biricik minimumu $x = 0$ noktasındadır.
    1. $f_p$ fonksiyonunun $0$ noktası dahil her yerde $f_p'(x) = \operatorname{sign}(x)\,|x|^{p-1}$ türeviyle türevlenebilir olduğunu gösterin ve $x \neq 0$ için $f_p''(x)$ değerini hesaplayın. Hangi $p$ değerleri için $f_p''(0)$ vardır ve değeri nedir?
    1. :eqref:`eq_mdl-newton` ile verilen Newton yönteminin her $x_t \neq 0$ noktasını $x_{t+1} = \frac{p-2}{p-1}\,x_t$ değerine eşlediğini gösterin. Yineleme hangi $p$ değerleri için yakınsar? $p = 4$ için ne kadar hızlı yakınsar?
    1. :numref:`subsec_mdl-newton` içindeki yerel yakınsama ifadesinin hangi varsayımı $p = 4/3$ için ve hangisi $p = 4$ için sağlanmaz?
    1. $p = 4/3$ için $x_{t+1} = x_t - \alpha f_p'(x_t)/f_p''(x_t)$ sönümlü güncellemesi Newton adımını bir $\alpha > 0$ çarpanıyla kısaltır. Hangi $\alpha$ değerleri için her $x_0$ noktasından yakınsar ve yakınsama hızı nedir?

    *MIT 18.01SC, [Oturum 33 problemleri](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/resources/mit18_01scf10_ex33prb/), "Cube Root of x" kaynağından uyarlanmıştır.*
   :exlabel:`ex_mdl-single-variable-calculus-newton-degenerate`

<!--en:2906fcd7-->
1. [code] **Kırılma noktalarındaki minimumlar.** Tek bir $x$ ağırlığına, $\lambda > 0$ ağırlık sönümüne ve etiketiyle girdisinin çarpımı $1$ olan tek bir eğitim örneğine sahip bir destek vektör makinesi şu fonksiyonu en küçükler:

   $$F(x) = \max(0, 1 - x) + \frac{\lambda}{2}x^2.$$

    1. :eqref:`eq_mdl-subgrad` tanımından her $x$ noktasında $\max(0, 1-x)$ menteşe kaybının alt diferansiyelini hesaplayın.
    1. Dışbükey bir $h$ fonksiyonuna türevlenebilir dışbükey bir $q$ fonksiyonu eklemenin her alt gradyana $q'$ eklediğini, yani $\partial(q + h)(x) = q'(x) + \partial h(x)$ olduğunu veri kabul edin. Her $\lambda > 0$ için $F$ fonksiyonunun minimum noktasını bulmak üzere :eqref:`eq_mdl-subopt` en uygunluk koşulunu kullanın. Hangi $\lambda$ değerleri için minimum tam kırılma noktasında yer alır?
    1. $\lambda = 1/2$ alın ve menteşe kaybı $\mathrm{ReLU}(1-x)$ olarak yazıldığında otomatik türevin $F'(x_t)$ için döndürdüğü değer $g_t$ olmak üzere $x_0 = 0$ noktasından başlayarak $x_{t+1} = x_t - \eta_t g_t$ alt gradyan yöntemini $10^4$ adım çalıştırın. Sabit $\eta_t = 0.1$ ve $\eta_t = 0.01$ adımlarını azalan $\eta_t = 0.5/\sqrt{t+1}$ adımlarıyla karşılaştırın. Minimum noktasına olan son uzaklık adım çizelgesine nasıl bağlıdır?
    1. $\{x = 1\}$ kırılma noktası tek bir noktadır ve sürekli bir yoğunluktan çekilen bir örnek oraya sıfır olasılıkla düşer. (b) ve (c) şıkları, :numref:`subsec_mdl-nonsmooth-training` içindeki eğitimin kırılma noktasıyla nadiren karşılaştığı argümanı açısından ne anlama gelir?

<!--en:b3beeda4-->
1. [code] **Zincirleme alt gradyanlar.** Otomatik türev $\mathrm{ReLU}'(0) = 0$ döndürür ve :numref:`subsec_mdl-nonsmooth-training` içinde olduğu gibi bu değeri her ifade boyunca zincirler.
    1. $f_1$ ve $f_2$ dışbükey, $g_1 \in \partial f_1(x)$, $g_2 \in \partial f_2(x)$ ve $c_1, c_2 \ge 0$ olsun. :eqref:`eq_mdl-subgrad` bağıntısından $c_1 g_1 + c_2 g_2 \in \partial (c_1 f_1 + c_2 f_2)(x)$ olduğunu gösterin. Bu argüman neden $\mathrm{ReLU}(x) - \mathrm{ReLU}(-x)$ ifadesini kapsamaz?
    1. Her gerçel $c$ için şu eşitliği gösterin:

       $$k_c(x) = \mathrm{ReLU}(x) + \mathrm{ReLU}(-x) + c\,\bigl(x - \mathrm{ReLU}(x) + \mathrm{ReLU}(-x)\bigr) = |x|.$$

       Otomatik türevin $k_c'(0)$ için döndüreceği değeri tahmin edin ve bu tahmini $c = 0$, $1$ ve $5$ için kontrol edin. Hangi $c$ değerleri için döndürülen değer $|x|$ fonksiyonunun $0$ noktasındaki bir alt gradyanıdır?
    1. $\varphi(x) = \mathrm{ReLU}(x) - \mathrm{ReLU}(-x)$ üzerinde otomatik türevden gelen türevle $x_0 = 0.5$ noktasından $10$ adım boyunca bir kez $\eta = 0.125$ ve bir kez $\eta = 0.1$ ile gradyan inişi çalıştırın. Her bir çalıştırmada ne olur? İki adım büyüklüğü neden farklı davranır? Bu fark, :numref:`subsec_mdl-nonsmooth-training` içindeki sıfır olasılık argümanının kayan nokta aritmetiğindeki geçerliliği için ne ifade eder?
   :exlabel:`ex_mdl-single-variable-calculus-chained-subgradients`

<!--en:9eb40e47-->
1. **Dördüncü dereceden fonksiyonda iniş.** ● $f''(0) = 0$ olduğundan $f(x) = x^4/4$ fonksiyonunun minimumu düzdür. $f$ üzerinde :eqref:`eq_mdl-gd-loop` gradyan inişi $x_{t+1} = x_t - \eta x_t^3$ biçimindedir.
    1. :exref:`ex_mdl-single-variable-calculus-logistic-smoothness` alıştırmasının (a) şıkkını kullanarak $f'$ türevinin $[-R, R]$ üzerinde $L$-Lipschitz olmasını sağlayan en küçük $L$ değerini bulun. Verilen bir $\eta$ için :eqref:`eq_mdl-descent` iniş lemması hangi $x_0$ başlangıç noktalarını kapsar? Neden sabit hiçbir $\eta$ tüm başlangıç noktalarını kapsayamaz?
    1. Yinelemelerin $\eta x_0^2 < 2$ ise $0$ noktasına yakınsadığını, $\eta x_0^2 > 2$ ise ıraksadığını gösterin. $\eta x_0^2 = 2$ durumunda ne olur? Bu eşiği (a) şıkkında kapsanan başlangıç noktalarıyla karşılaştırın.
    1. $1/x_{t+1}^2 = 1/x_t^2 + 2\eta + O(x_t^2)$ olduğunu gösterin ve buradan $x_t^2 \approx 1/(x_0^{-2} + 2\eta t)$ sonucuna varın. $\eta = 0.1$ ve $x_0 = 1$ için bu tahmini $t = 10$, $100$ ve $1000$ adımlarında kontrol edin. Bu hız $x^2$ üzerindeki gradyan inişiyle ve :exref:`ex_mdl-single-variable-calculus-newton-degenerate` alıştırmasının (b) şıkkındaki $x^4/4$ üzerinde Newton yöntemiyle karşılaştırıldığında nasıldır?
   :exlabel:`ex_mdl-single-variable-calculus-quartic-descent`

<!--en:f8c7e56a-->
1. [code] **Merkezi farklar.** ● İleri fark $D_+f(x)=\frac{f(x+\epsilon)-f(x)}{\epsilon}$ ve merkezi fark $D_0f(x)=\frac{f(x+\epsilon)-f(x-\epsilon)}{2\epsilon}$ ifadelerinin her ikisi de $f'(x)$ türevine yaklaşıklama yapar.
    1. $f$ üç kez sürekli türevlenebilir olmak üzere :eqref:`eq_mdl-lagrange` Lagrange kalanını kullanarak $x$ yakınındaki uygun $\xi$, $\xi'$ noktaları için $D_+f(x)-f'(x)=\tfrac12f''(\xi)\,\epsilon$ ve $D_0f(x)-f'(x)=\tfrac16f'''(\xi')\,\epsilon^2$ eşitliklerini gösterin ($f'''$ türevinin sürekliliği iki kalan noktasını tek noktada birleştirir). $f(x\pm\epsilon)$ ifadelerini gereken mertebeye kadar açıp birbirinden çıkarın.
    1. $x=4$ noktasında $f(x)=x^2+1701(x-4)^3$ için iki hatanın $\epsilon+1701\epsilon^2$ ve $1701\epsilon^2$ olduğunu gösterin. $\epsilon=0.1$ değerinde bunlar neredeyse eşit olup $17.11$ ve $17.01$ çıkar. Merkezi fark hatanın mertebesini yükseltir; bu da ancak $\epsilon$ küçüldüğünde işe yarar. Hangi $\epsilon$ değerinde merkezi fark hatası ileri fark hatasından yüz kat daha küçüktür?

   Kayan nokta aritmetiğinde yuvarlama hataları $\epsilon$ altına bir taban koyar. :numref:`sec_mdl-chain-rule-graphs` içindeki gradyan kontrolü alıştırması bu tabanı (a) şıkkındaki kesme hatasına karşı dengeler.
   :exlabel:`ex_mdl-single-variable-calculus-central-differences`

<!--en:149f6a72-->
1. [code] **$2/L$ eşiğinin ötesinde gradyan inişi.** ●● $f(x) = x^2$ üzerinde $\eta > 2/L$ olan her adım büyüklüğü ıraksar. Başka fonksiyonlarda bu eşiğin ötesindeki gradyan inişi ıraksamak yerine bir salınıma yerleşebilir :cite:`Chen.Bruna.2023`; bu, kararlılık eşiğinde eğitimin tek boyutlu bir karşılığıdır :cite:`Cohen.Kaur.Li.ea.2021`. Dört kez sürekli türevlenebilir bir $f$ fonksiyonunun $f''(x^\star) > 0$ koşulunu sağlayan bir yerel minimumu $x^\star$ olsun ve :eqref:`eq_mdl-gd-loop` yinelemesinin bir adımını $T(x) = x - \eta f'(x)$ ile yazalım.
    1. $\eta < 2/f''(x^\star)$ olduğunda $x^\star$ noktasına yeterince yakın başlayan yinelemelerin bu noktaya yakınsadığını göstermek için :eqref:`eq_mdl-mvt` bağıntısını kullanın. $\eta > 2/f''(x^\star)$ olduğunda ise $x^\star$ noktasının bir komşuluğunda $x^\star$ dışındaki her yinelemeyi $x^\star$ noktasından daha uzaktaki bir yinelemenin izlediğini gösterin.
    1. 2 periyotlu bir yörünge, $T(a) = b$ ve $T(b) = a$ koşullarını sağlayan bir $a \neq b$ çiftidir. Her 2 periyotlu yörünge için $a$ ile $b$ arasında kesin içeride kalan ve $f''(\xi) = 2/\eta$ sağlayan bir $\xi$ noktası bulunduğunu gösterin.
    1. Küçük bir $\delta > 0$ ile $\eta = (1 + \delta)\,2/f''(x^\star)$ alalım. $T(T(x))$ bileşkesini $x^\star$ etrafında üçüncü mertebeye kadar açın ve aşağıdaki koşul sağlandığında $x^\star$ yakınında 2 periyotlu bir yörüngenin var olduğunu ve yakındaki yinelemeleri kendine çektiğini gösterin:

       $$3 f'''(x^\star)^2 - f''(x^\star)\, f''''(x^\star) > 0.$$

       Yörüngenin $|a - b|/2$ yarı genişliğini $\delta$ cinsinden baş terim mertebesinde türetin.
    1. $f(x) = \tfrac14 (x^2 - 1)^2$ çift kuyulu fonksiyonu üzerinde $\eta \in [0.9, 1.5]$ aralığındaki her adım büyüklüğü için $x_0 = 0.5$ noktasından $5000$ adım gradyan inişi çalıştırın ve son $100$ yinelemeyi $\eta$ değerine karşı çizin. $\eta = 1$ yakınındaki yörünge yarı genişliğini (c) şıkkıyla karşılaştırın. Kararlı bir 2 periyotlu yörüngenin görüldüğü $\eta$ aralığını, :citet:`Chen.Bruna.2023` tarafından hemen her $0 < x_0 < 1$ başlangıç noktası için yörüngeye yakınsamanın kanıtlandığı $1 < \eta < \sqrt{4.5} - 1$ aralığıyla karşılaştırın.
    1. Her ikisi de $x^\star = 0$ ve $f''(x^\star) = 1$ sağlayan $\log\cosh x$ ile $x^2/2 + x^4/4$ fonksiyonları üzerinde $\eta = 2.02$ adım büyüklüğüne sahip gradyan inişinin nasıl davranacağını (c) şıkkından tahmin edin. Her ikisini de $x_0 = 0.01$ noktasından $500$ adım çalıştırarak tahminlerinizi doğrulayın.

<!--en:ae90a31b-->
[Tartışmalar](https://d2l.discourse.group/t/412)

<!--en:9f4b9bd3-->
[Tartışmalar](https://d2l.discourse.group/t/1088)

<!--en:415a90a4-->
[Tartışmalar](https://d2l.discourse.group/t/1089)

<!--en:415a90a4-2-->
[Tartışmalar](https://d2l.discourse.group/t/1089)

<!--en:3787f670-->
Tek Değişkenli Kalkülüs<br>**doğrusal yaklaşıklama · türev alma kuralları · Ortalama Değer Teoremi · Taylor kalanı · iniş lemması · Newton yöntemi · alt gradyanlar**

<!--en:878a47c1-->
::: {.slide title="Yerel Eğim Tahmini ve Eğrilik Sapması"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:2fdd81d5-->
- **1B lojistik kayıp ölçütü:** $w = 0$ noktasında $\ell(w) = \log(1 + e^{-w}) = s(-w)$ fonksiyonu için $\ell(0) = \log 2 \approx 0.693147$ ve eğim $\ell'(0) = -\tfrac{1}{2}$ olur.

<!--en:f5a905ad-->
- **Birinci mertebeden tahmin:** Teğet doğrusu boyunca $w = 0.1$ noktasına adım atmak $0.693147 - 0.05 = 0.643147$ değerini öngörür.

<!--en:64689552-->
- **İkinci mertebeden eğrilik farkı:** Gerçek kayıp $\ell(0.1) \approx 0.644397$, tahminden $0.001250 = \tfrac{1}{2}\ell''(0)(0.1)^2$ kadar ayrılır ($\ell''(0) = 1/4$).

<!--en:4accdc2e-->
::: {.slide title="Yakınlaştırma: Düzgün Eğriler Teğetler Üzerine Düzleşir"}

<!--en:9914b045-->
[Geometrik Sezgi]{.kicker}

<!--en:db1414f0-->
- **Yerel doğrusallık:** Düzgün bir $f(x)$ fonksiyonunun grafiğini bir $x_0$ taban noktası etrafında büyüttüğümüzde eğri, görsel olarak bir doğrudan ayırt edilemez hale gelene dek düzleşir.

<!--en:5c406c92-->
- **Görüş penceresini daraltma:** $x_0 = 2$ yakınındaki $f(x) = \sin(x^x)$ için yarı genişliği onar kat küçülterek $0.6$ değerinden $0.06$ ve ardından $0.006$ değerine indirmek, eğri grafiğin (düz çizgi) teğet doğrusu (kesikli çizgi) üzerine çökmesini sağlar.

<!--en:bd04062e-->
- **Temel optimizasyon sorusu:** Türev bu limit doğrunun eğimidir; ikinci türev ise pencere genişledikçe eğrinin bu doğrudan ne kadar hızlı bükülüp uzaklaştığını ölçer.

<!--en:56712c14-->
::: {.slide title="Kesen Fark Bölümlerinden Teğetlere"}

<!--en:a8bb29fe-->
[Türev]{.kicker}

<!--en:3f749b9b-->
- **Kesen eğimi (fark bölümü):** $(x, f(x))$ ile $(x+\epsilon, f(x+\epsilon))$ noktalarını birleştiren doğrunun eğimi şöyledir:
  $$\frac{f(x+\epsilon) - f(x)}{\epsilon}$$

<!--en:5ae918a8-->
- **Limite geçiş:** $\epsilon \to 0$ iken kesen doğrusu dönerek teğet doğrusuna yerleşir ve limit eğimi $f'(x) = \frac{df}{dx}(x)$ **türevini** tanımlar.

<!--en:06a32e4d-->
- **Limit var olduğunda:** $f$ fonksiyonunun $x$ noktasında *türevlenebilir* olduğunu söyleriz; sol ve sağ kesen limitleri uyuşmuyorsa ($x = 0$ noktasındaki $|x|$ gibi) teğet doğrusu yoktur.

<!--en:dbc0a3e5-->
::: {.slide title="Sonlu Fark Adım Büyüklükleri Neden Kırılgandır?"}

<!--en:a6dc8563-->
[Sayısal Tuzaklar]{.kicker}

<!--en:61f07584-->
Sonlu fark oranı $(f(x+\epsilon)-f(x))/\epsilon$ ifadesinin $f'(x)$ değerini doğru tahmin etmesi için $\epsilon$ ne kadar küçük olmalıdır? Evrensel bir eşik yoktur; çünkü orta ölçekli adım büyüklüklerinde yüksek mertebeli terimler baskın çıkabilir:

<!--en:9e03d052-->
- **Yüksek eğrilikli bir polinom:** Gerçek türevin $f'(4) = 2(4) = 8$ olduğu $x = 4$ noktasında $f(x) = x^2 + 1701(x-4)^3$ fonksiyonunu ele alalım.

<!--en:b598fc10-->
- **Tam fark bölümü:** $f(4+\epsilon) - f(4) = 8\epsilon + \epsilon^2 + 1701\epsilon^3$ açılımı $8 + \epsilon + 1701\epsilon^2$ kesen eğimini verir.

<!--en:79ecf355-->
- **Geciken yakınsama:** $\epsilon = 0.1$ değerinde kübik terim $17.01$ ekleyerek $25.11$ sonucunu üretir (gerçek eğimin $3\times$ katından fazla). Otomatik türev, tam türev kurallarını yayarak $\epsilon$ seçme sorununu bütünüyle ortadan kaldırır.

<!--en:a075bd49-->
::: {.slide title="Doğrusal Yaklaşıklama ve Küçük-o Kalanı"}

<!--en:d7ff38ac-->
[Birinci Mertebeden Model]{.kicker}

<!--en:84bed6ed-->
- **Doğrusal yaklaşıklama eşdeğerliği:** $f$ fonksiyonunun $x$ noktasında $f'(x)$ türeviyle türevlenebilir olması için gerek ve yeter koşul, $\lim_{\epsilon \to 0} r(\epsilon)/\epsilon = 0$ olmak üzere $f(x + \epsilon) = f(x) + \epsilon f'(x) + o(\epsilon)$ yazılabilmesidir.

<!--en:dfbcc6ff-->
- **İspat:** $r(\epsilon) = f(x+\epsilon) - f(x) - \epsilon a$ ifadesini $\epsilon$ değerine bölmek $r(\epsilon)/\epsilon \to 0 \iff (f(x+\epsilon)-f(x))/\epsilon \to a = f'(x)$ eşdeğerliğini gösterir.

<!--en:ca911025-->
- **Süreklilik:** $f(x+\epsilon) - f(x) = \epsilon f'(x) + o(\epsilon) \to 0$.

<!--en:de0f7cad-->
::: {.slide title="Temel Türevler ve e Tabanını Özel Kılan Neden"}

<!--en:e1f0e5a2-->
[Türev Alma Kuralları]{.kicker}

<!--en:fe3a86b1-->
- **Kapalı biçimli yapıtaşları:** Otomatik türev her kaybı sabitlere, kuvvetlere ($nx^{n-1}$), üstellere ($e^x$), logaritmalara ($1/x$) ve trigonometrik fonksiyonlara ayrıştırır.

<!--en:9afb68f7-->
- **$e$ tabanı neden biriciktir:** $(a^{x+\epsilon}-a^x)/\epsilon = a^x(a^\epsilon-1)/\epsilon \to (\log a)a^x$ çarpanlarına ayırması, $x = 0$ noktasında birim eğime sahip biricik tabanın $e$ olduğunu gösterir.

<!--en:9f72001b-->
::: {.slide title="Toplam, Çarpım ve Zincir Kurallarının Yerel İspatı"}

<!--en:ec9e5f24-->
[Türev Cebiri]{.kicker}

<!--en:38416a1c-->
- **Toplam kuralı $(g+h)' = g' + h'$:** Doğrusal modelleri toplamak iki $o(\epsilon)$ kalanını tek bir $o(\epsilon)$ teriminde birleştirir.

<!--en:5e9e1d6c-->
- **Çarpım kuralı $(gh)' = gh' + g'h$:** Doğrusal modelleri çarptığımızda $\epsilon^2 g'h' = o(\epsilon)$ köşe terimi yok olur.

<!--en:e3076e2b-->
- **Zincir kuralı $(g \circ h)'(x) = g'(h(x))h'(x)$:** Bileşke işlemi yerel eğimleri çarpar: $\Delta g \approx g'(h(x))\Delta h \approx \epsilon g'(h(x))h'(x)$.

<!--en:e51900fc-->
::: {.slide title="Ters Fonksiyonlar, Softplus, Sigmoid ve Logit"}

<!--en:1e178678-->
[Süregelen Örnek]{.kicker}

<!--en:c203bec8-->
- **Softplus $\to$ sigmoid:** $s(x) = \log(1 + e^x)$ ifadesinin türevini almak $s'(x) = \frac{e^x}{1+e^x} = \frac{1}{1+e^{-x}} = \sigma(x)$ sonucunu verir.

<!--en:d0be923e-->
- **Sigmoid eğriliği:** $\sigma'(x) = \sigma(x)(1 - \sigma(x)) \le \tfrac{1}{4}$ ($x = 0$ noktasında tepe yapar).

<!--en:2631420d-->
- **Logit ters fonksiyonu ($\sigma^{-1}(p) = \log\frac{p}{1-p}$):** $g'(y) = 1/f'(g(y))$ kuralı gereğince $\mathrm{logit}'(p) = \frac{1}{p(1-p)}$ ($p = 1/2$ değerinde $= 4$).

<!--en:9ff52901-->
::: {.slide title="Karesel Hata Sönümünün Sayısal Doğrulanması"}

<!--en:7484a6ca-->
[Deneysel Kontrol]{.kicker}

<!--en:c72ef711-->
$\ell(w) = s(-w) = \log(1+e^{-w})$ lojistik kaybı için zincir kuralı $\ell'(0) = -\sigma(0) = -\tfrac{1}{2}$ ve $\ell''(0) = \sigma(0)(1-\sigma(0)) = \tfrac{1}{4}$ eğriliğini verir. $\epsilon$ adımını onda birine indirmek doğrusal modelin hatasını yüzde birine düşürür:

<!--en:f96fca0b-->
$\text{gap}/\epsilon^2$ oranı $\tfrac{1}{2}\ell''(0) = \tfrac{1}{8} = 0.1250$ değerine yakınsar. $\epsilon = 0.1$ noktasındaki $0.1249$ şeklindeki küçük fark, dördüncü mertebeden $-\epsilon^4/192$ Taylor teriminden kaynaklanır.

<!--en:0b82647a-->
::: {.slide title="Fermat Lemması ve Ortalama Değer Teoremi"}

<!--en:28b4e129-->
[Noktalardan Aralıklara]{.kicker}

<!--en:09901f36-->
Noktasal türevlerden tüm bir $[a, b]$ aralığı üzerindeki fonksiyon davranışını çıkarmak için kalkülüs, Fermat lemmasına ve Ortalama Değer Teoremine dayanır:

<!--en:3997496a-->
- **Fermat lemması:** $f$ bir $\xi$ iç noktasında yerel ekstremuma ulaşıyorsa ve orada türevlenebilirse, sol ve sağ fark bölümleri zıt işaretli olacağından $f'(\xi) = 0$ olmak zorundadır.

<!--en:59f447b2-->
- **Ortalama Değer Teoremi:** $f$ fonksiyonu $[a,b]$ üzerinde sürekli ve $(a,b)$ üzerinde türevlenebilirse kesen kirişini çıkarıp Rolle teoremini uygulamak, teğetin kirişe paralel olduğu bir $\xi \in (a,b)$ iç noktası verir:
  $$f'(\xi) = \frac{f(b) - f(a)}{b - a}$$

<!--en:bcea6079-->
- **İç bölgenin her yerinde türevlenebilirlik şarttır:** $[-1,1]$ üzerinde $|x|$ yatay bir kirişe sahiptir ($|-1|=|1|$), ancak hiçbir noktada eğimi $0$ değildir.

<!--en:698c4c59-->
::: {.slide title="Ortalama Değer Teoreminin Sonuçları ve 1B Gradyan İnişi"}

<!--en:106df48d-->
[Birinci Mertebeden Optimizasyon]{.kicker}

<!--en:dfc583bd-->
- **Ortalama Değer Teoreminden aralık güvenceleri:** $f(x_2) - f(x_1) = f'(\xi)(x_2 - x_1)$ olduğundan bir aralıkta $f' > 0$ olması $f$'nin kesin artan, $f' < 0$ olması kesin azalan olduğunu gösterir; $f'$ işaretinin $x_0$ etrafında $-$ değerinden $+$ değerine geçmesi ise katı yerel minimumu belgeler.

<!--en:6efd2909-->
- **1B gradyan inişi güncellemesi:** $\eta > 0$ öğrenme oranıyla eğimin tersi yönünde $\epsilon = -\eta f'(x_t)$ adımı atmak şu güncellemeyi verir:
  $$x_{t+1} = x_t - \eta\, f'(x_t)$$

<!--en:1ce7d571-->
- **Birinci mertebeden düşüş ve hedefi aşma:** Doğrusal model $f(x - \eta f'(x)) - f(x) \approx -\eta f'(x)^2 < 0$ öngörür, fakat doğru eğriliği görmezden geldiğinden çok büyük bir $\eta$ vadiyi aşar.

<!--en:a4371cea-->
::: {.slide title="İkinci Dereceden Çanak Üzerinde Beş Adım Büyüklüğü Rejimi"}

<!--en:1e95c4dc-->
[Kararlılık Eşiği]{.kicker}

<!--en:4fc2dcc6-->
$f'(x) = 2x$ ve eğriliğin $f''(x) \equiv 2$ olduğu $f(x) = x^2$ üzerinde gradyan inişi $x_{t+1} = (1 - 2\eta)x_t = (1 - 2\eta)^{t+1}x_0$ tam yinelemesine uyar ve ancak ve ancak $|1 - 2\eta| < 1$ ($0 < \eta < 1 = 2/f''$) olduğunda yakınsar:

<!--en:02cd92ed-->
- **$0 < \eta < \tfrac{1}{2}$ (temkinli monoton düşüş):** $\eta = 0.05$ değerinde yinelemeler çanağın tek yamacından yavaşça aşağı süzülür ($x_{10} = 0.349$).

<!--en:fc0c0d59-->
- **$\eta = \tfrac{1}{2} = 1/f''$ (tek adımda tam çözüm):** Doğrudan $x_1 = 0$ noktasına iner.

<!--en:83fea6e5-->
- **$\tfrac{1}{2} < \eta < 1$ (sönümlü salınım):** $\eta = 0.9$ değerinde yinelemeler vadinin karşı yakasına sıçrayarak sönümlenir ($x_{10} = 0.107$).

<!--en:8a4cd993-->
- **$\eta = 1 = 2/f''$ ile $\eta > 1$ karşılaştırması:** $\eta = 1$ değerinde yinelemeler sonsuza dek $\pm x_0$ arasında zıplar; $\eta = 1.1$ değerinde ise patlar ($x_{10} = +6.19$).

<!--en:fb24896d-->
::: {.slide title="Eğrilik ve İkinci Türev Testi"}

<!--en:5dac73e9-->
[İkinci Mertebeden Geometri]{.kicker}

<!--en:fddd8c7b-->
- **İkinci türev $f'' = \frac{d^2 f}{dx^2}$:** $f'$ eğiminin değişim hızını ölçer.

<!--en:6d99243a-->
- **Katı yerel minimum ($f'(x_0)=0, f''(x_0)>0$):** $\lim_{\epsilon \to 0} f'(x_0+\epsilon)/\epsilon > 0$ olduğundan $f'$ eğimi $x_0$ noktasının hemen solunda negatif, hemen sağında pozitiftir; Ortalama Değer Teoremi gereğince $f$ fonksiyonu $x_0$ noktasına doğru iner ve oradan yükselir (üst satır: çanak).

<!--en:49723cd0-->
- **Katı yerel maksimum ($f'(x_0)=0, f''(x_0)<0$):** $f'$ eğimi $+$ işaretinden $-$ işaretine geçer (orta satır: kubbe).

<!--en:ede60566-->
- **Sonuçsuz düz durum ($f''(x_0)=0$):** $x_0 = 0$ noktasında $x^3$ (büküm noktası), $x^4$ (en küçük değer) ve $-x^4$ (en büyük değer) fonksiyonlarının tümü $f'(0) = f''(0) = 0$ sağlar (alt satır).

<!--en:7f381acd-->
::: {.slide title="Yüksek Mertebeden Yerel Modeller: Taylor Polinomları"}

<!--en:ae4c2bd3-->
[Taylor Açılımı]{.kicker}

<!--en:1d818021-->
- **$x_0$ noktasında $n$ türevi eşleştirme:** Değeri ve ilk $n$ türevi $x_0$ noktasında $f$ ile örtüşen $n$. dereceden biricik polinom **Taylor polinomudur**:
  $$P_n(x) = \sum_{i=0}^{n} \frac{f^{(i)}(x_0)}{i!}(x - x_0)^i$$

<!--en:154621db-->
- **Teğet doğrusu ($P_1$) ile en iyi parabol ($P_2$):** $\sin x$ için $P_2(x) = \sin x_0 + \cos x_0(x-x_0) - \tfrac{1}{2}\sin x_0(x-x_0)^2$ ifadesi bükülmeyi $P_1$ doğrusuna göre çok daha geniş bir pencerede sarar.

<!--en:778b4bd4-->
- **$x_0 = 0$ noktasında softplus:** $s'''(0) = 0$ ve $s^{(4)}(0) = -\tfrac{1}{8}$ olduğundan $P_4(x) = \log 2 + \tfrac{x}{2} + \tfrac{x^2}{8} - \tfrac{x^4}{192}$ bulunur ve $s(0.5)$ değerini $5 \times 10^{-6}$ hata payıyla yakalar.

<!--en:56c1305b-->
::: {.slide title="Lagrange Kalanı: Rolle Teoremiyle Tam Hata"}

<!--en:58d604fe-->
[Hata Sınırları]{.kicker}

<!--en:df3257e9-->
- **Tam Lagrange kalanı:** $(n+1)$ kez türevlenebilir bir $f$ için, $x_0$ ile $x$ arasında kesin içeride kalan bir $\xi$ noktası için $f(x) = P_n(x) + \frac{f^{(n+1)}(\xi)}{(n+1)!}(x - x_0)^{n+1}$ eşitliği sağlanır.

<!--en:ca3d749c-->
- **Teleskopik ispat:** $G(t)$ içinde $t$ taban noktasını değiştirip Rolle teoremini ($G'(\xi) = 0$) uygulamak, çarpım kuralı uyarınca komşu terimleri birbirini götürecek biçimde sadeleştirir.

<!--en:9d0498fa-->
- **Temel özel durumlar:** $n = 0$ Ortalama Değer Teoremidir; $n = 1$ ise $f(x_0) + f'(x_0)u + \tfrac{1}{2}f''(\xi)u^2$ ifadesini verir.

<!--en:d5f338b8-->
::: {.slide title="Log-Log Eksenlerde Taylor Kalan Ölçeklenmesinin Doğrulanması"}

<!--en:078a4810-->
[Doğruluk Mertebesi]{.kicker}

<!--en:875989cc-->
$x_0$ yakınında $|f^{(n+1)}|$ sınırlı olduğunda $P_n$ polinomunun $|x - x_0| \le h$ üzerindeki en kötü durum hatası $O(h^{n+1})$ gibi ölçeklenir; dolayısıyla $h$ penceresini yarıya indirmek hatayı $2^{n+1}$ çarpanına böler ($P_1$ için $4$, $P_2$ için $8$ ve $P_3$ için $16$):

<!--en:b33fd3b7-->
- **$x_0 = 0$ etrafında $e^x$ testi:** Burada $P_n(x) = \sum_{k=0}^n x^k/k!$ ve $|e^x - P_n(x)| = \frac{e^\xi |x|^{n+1}}{(n+1)!}$ olur.

<!--en:ba7a84bb-->
- **Ardışık yarıya indirme oranları:** $h \in \{0.4, 0.2, 0.1, 0.05\}$ pencereleri boyunca ardışık hata oranları $2^{n+1} = 4, 8, 16$ değerlerine yaklaşır.

<!--en:8067869d-->
- **Log-log eğimleri:** Log-log eksenlerde $\log(\text{error}) \approx (n+1)\log h + c$ bağıntısı eğimleri $2$, $3$ ve $4$ olan doğrular olarak çizilir.

<!--en:1e1bb12e-->
::: {.slide title="Analitik ve Düzgün Fonksiyonlar: Seriler Ne Zaman Başarısız Olur?"}

<!--en:f57e5ef5-->
[Analitiklik Tuzağı]{.kicker}

<!--en:449271c6-->
- **Sonsuz serinin $f$ fonksiyonuna yakınsadığı durum:** $e^x$ için faktöriyeller kuvvetleri aştığından her $x \in \mathbb{R}$ için $n \to \infty$ iken $|R_n(x)| \le \frac{e^{|x|}|x|^{n+1}}{(n+1)!}$ $\to$ $0$ olur ve bu da $e^x = \sum_{n=0}^\infty x^n/n!$ eşitliğini ispatlar.

<!--en:0c75fe6a-->
- **Düzgünlük ($C^\infty$) analitikliği gerektirmez:** Düz vadili $f(x) = e^{-1/x^2}$ fonksiyonu ($f(0) = 0$ ile) her yerde sonsuz kez türevlenebilirdir, ancak her $n \ge 0$ için $f^{(n)}(0) = 0$ değerini alır.

<!--en:50400f0f-->
- **Optimizasyon neden sonlu $P_n$ kullanır:** Bu fonksiyonun $0$ noktasındaki Taylor serisi özdeş olarak $0$ olup $f$ ile yalnızca $x = 0$ noktasında örtüşür. Bu nedenle tüm optimizasyon ispatları tam $R_n$ Lagrange kalanıyla birlikte sonlu $P_1$ veya $P_2$ polinomlarını kullanır.

<!--en:50ab973e-->
::: {.slide title="İniş Lemması ve Güvenli Adım Büyüklükleri"}

<!--en:5f0f884a-->
[Optimizasyon Güvencesi]{.kicker}

<!--en:6bddbf95-->
$n = 1$ Lagrange kalanını uygulamak, eğrilik üzerindeki bir $L$ sınırını ($|f''| \le L$ veya $L$-Lipschitz gradyan koşulu $|f'(u)-f'(v)| \le L|u-v|$) gradyan inişi için güvenceli bir güvenli adım büyüklüğüne dönüştürür:

<!--en:5eaf58c5-->
- **İkinci dereceden üst tavan:** $f''(\xi) \le L$ olduğundan herhangi bir $u$ adımı $f(x+u) \le f(x) + f'(x)u + \tfrac{L}{2}u^2$ eşitsizliğine uyar.

<!--en:b30ad441-->
- **$u = -\eta f'(x)$ yerine konulduğunda:**
  $$f\bigl(x - \eta f'(x)\bigr) \le f(x) - \eta\Bigl(1 - \frac{L\eta}{2}\Bigr)f'(x)^2$$

<!--en:e691d3e9-->
- **Güvenli aralık ve en uygun adım:** $0 < \eta < 2/L$ ve $f'(x) \ne 0$ olduğunda kayıp kesin azalır. Güvenceli düşüş $\eta = 1/L$ seçiminde (tavan parabolünün tepe noktasında) en büyük değerine ulaşarak en az $f'(x)^2/(2L)$ kadar azalma sağlar.

<!--en:2380a225-->
- **Lojistik kayıp kontrolü:** $\ell''(w) \le \tfrac{1}{4} = L$ olduğundan her $\eta < 8$ küresel ölçekte güvenlidir ve $\eta = 1/L = 4$ en uygun seçenektir.

<!--en:8dabf973-->
::: {.slide title="Newton Yöntemi: Parabol Minimumuna Sıçrama"}

<!--en:f20fdef3-->
[İkinci Mertebeden Optimizasyon]{.kicker}

<!--en:794223b4-->
- **Küresel $L$ yerine yerel $f''(x_t)$ eğriliğini kullanma:** Yerel $q(x) = f(x_t) + f'(x_t)(x-x_t) + \tfrac{1}{2}f''(x_t)(x-x_t)^2$ Taylor parabolünü uydururuz.

<!--en:e9803d8e-->
- **$f''(x_t) > 0$ iken $q(x)$ parabolünü en küçükleme:** $q'(x) = f'(x_t) + f''(x_t)(x-x_t) = 0$ eşitliğini çözmek **Newton güncellemesini** verir:
  $$x_{t+1} = x_t - \frac{f'(x_t)}{f''(x_t)}$$

<!--en:48fabfc6-->
- **$x^\star$ yakınında karesel yakınsama:** $0 = f'(x^\star)$ eşitliğini Lagrange kalanıyla $x_t$ etrafında birinci mertebeden açmak $e_{t+1} = \frac{f'''(\xi_t)}{2f''(x_t)}e_t^2$ hata yinelemesini verir ve her adımda hatanın karesini alır.

<!--en:5ca578e5-->
::: {.slide title="Newton Yönteminde Karesel Yakınsama ve Uzakta Iraksama"}

<!--en:09c20191-->
[Çekim Havzası]{.kicker}

<!--en:ad81c0e9-->
$f''(x^\star) > 0$ olan bir minimum yakınında Newton yöntemi her adımda doğru basamak sayısını ikiye katlar; fakat $x^\star$ noktasından uzakta küçük yerel eğrilik parabolü neredeyse düzleştirerek yinelemeleri çekim havzasının dışına savurur:

<!--en:eb3b5d8a-->
$f'(x)=\arctan x$ ve $f''(x)=1/(1+x^2)$ olan katı dışbükey $f(x) = x\arctan x - \tfrac{1}{2}\log(1+x^2)$ fonksiyonunda Newton yöntemi $x_0 = 1.3$ noktasından yakınsar, ancak adım **sönümlenmedikçe** $x_0 = 1.4$ noktasından ($|x_0| \gtrsim 1.39$) hızla ıraksar.

<!--en:5b2be2af-->
::: {.slide title="Türevlenemeyen Köşeler ve Alt Diferansiyeller"}

<!--en:5be85ade-->
[Düzgün Olmayan Kalkülüs]{.kicker}

<!--en:850c7493-->
- **Uyuşmayan tek taraflı eğimler:** $x = 0$ noktasında $|x|$ fonksiyonu $f'_-(0) = -1$ ve $f'_+(0) = +1$ değerlerine sahipken $\mathrm{ReLU}(x) = \max(0, x)$ fonksiyonu $f'_-(0) = 0$ ve $f'_+(0) = +1$ değerlerine sahiptir.

<!--en:2ae52d58-->
- **Dışbükey alt gradyanlar:** Bir $g$ eğiminin doğrusunun tüm $y$ değerleri için grafiği alttan desteklemesi halinde bu eğim, dışbükey $f$ fonksiyonunun $x$ noktasındaki bir **alt gradyanıdır**:
  $$f(y) \ge f(x) + g\,(y - x)$$

<!--en:b82f3a28-->
- **Alt diferansiyel $\partial f(x)$:** Bir köşede destekleyen eğimler $[f'_-(x), f'_+(x)]$ aralığını oluşturur; dolayısıyla $\partial |x|(0) = [-1, 1]$ ve $\partial\,\mathrm{ReLU}(0) = [0, 1]$ olur.

<!--en:090f45e8-->
- **Dışbükey en uygunluk:** Bir $x^\star$ noktası ancak ve ancak $0 \in \partial f(x^\star)$ ise dışbükey $f$ fonksiyonunun küresel minimumudur.

<!--en:a573186c-->
::: {.slide title="ReLU Fonksiyonunu Yumuşatmak Alt Diferansiyel Aralığını Açıklar"}

<!--en:e8c42aee-->
[Limit Eğimler]{.kicker}

<!--en:ce1f4a5d-->
- **Keskinleştirilmiş softplus yaklaşıklaması:** Düzgün $\mathrm{softplus}_\beta(x) = \frac{1}{\beta}\log(1 + e^{\beta x})$ fonksiyonu $\beta \to \infty$ iken $\mathrm{ReLU}(x)$ fonksiyonuna düzgün yakınsar.

<!--en:e90169fc-->
- **Eğimler kırılma noktası yakınında $[0, 1]$ aralığını doldurur:** Türevi olan $\sigma(\beta x)$, başlangıç noktası etrafındaki $O(1/\beta)$ genişlikli bir pencerede $0$ değerinden $1$ değerine düzgün biçimde geçer.

<!--en:f1699632-->
- **$x = 0$ noktasında çerçeve uzlaşımı:** Tam $x = 0$ köşesinde çerçeveler uzlaşımla $\partial f(0)$ içinden sabit bir değer döndürür:

<!--en:d674449a-->
::: {.slide title="Kayan Nokta Aritmetiğinde Zincirleme Alt Gradyan Tuhaflıkları"}

<!--en:e757f247-->
[Kırılma Noktalarında Otomatik Türev]{.kicker}

<!--en:5b545aba-->
Sabit alt gradyan uzlaşımlarını bileşke bir hesaplama çizgesi boyunca zincirlemek, bileşke fonksiyonun geçerli bir alt gradyanı olmayan bir sayı üretebilir:

<!--en:b319c840-->
- **İki kırılma noktasıyla yazılan birim fonksiyon:** $\varphi(x) = \mathrm{ReLU}(x) - \mathrm{ReLU}(-x) = x$ için gerçek türev her yerde $1$ değerindedir; oysa $x = 0$ noktasında $\mathrm{ReLU}'(0) = 0$ ile mekanik zincirleme $0 + 0 = 0$ döndürür:

<!--en:3adad43a-->
**SGD eğitimi neden etkilenmez (Bertoin vd., 2021; 2023 düzeltme yazısıyla):** Bu uyuşmazlığı tetiklemek için bir ön etkinleştirmenin tam olarak $0.0$ üzerine düşmesi gerekir. 32 bitlik `float32` aritmetiğinde $\mathrm{ReLU}'(0)$ değerini $[0, 1]$ içinde değiştirmek milyonda yalnızca birkaç mini yığında gradyanları $\sim 10^{-3}$ kadar değiştirir ve özdeş eğitim ile test doğruluğu üretir.

<!--en:4f9b1c6d-->
::: {.slide title="Kavram Kontrolü: Tek Değişkenli Kalkülüs"}

<!--en:b6d9a92f-->
[Tekrar ve Uygulama]{.kicker}

<!--en:8ea0808f-->
Taylor kalanı, iniş lemması ve alt diferansiyel tanımını kullanarak şu üç soruyu çözün:

<!--en:64d55e76-->
1. **Taylor hata ölçeklenmesi:** Dördüncü türevi sınırlı düzgün bir fonksiyon için $h$ değeri $3$ kat küçültüldüğünde üçüncü dereceden $P_3(x)$ Taylor polinomunun $|x - x_0| \le h$ üzerindeki en kötü durum hatası kaç kat küçülür?

<!--en:db97c316-->
2. **Güvenli öğrenme oranı:** Bir $\ell(w)$ kaybının her yerde $|\ell''(w)| \le L = 10$ sağladığını varsayalım. İniş lemması hangi $\eta$ adım büyüklüklerinin $\ell$ kaybını düşürmesini garanti eder ve tek adımdaki güvenceli düşüşü hangi $\eta$ en büyükler?

<!--en:d5a5683c-->
3. **Alt gradyan en uygunluğu:** $F(x) = |x| + \frac{1}{2}(x - 1)^2$ için $\partial F(0) = \partial|x|(0) + (0 - 1)$ bağıntısını kullanarak $x = 0$ noktasının küresel minimum olup olmadığını kontrol edin.

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:472ef86f-->
1. Lagrange kalanı gereğince $|R_3(x)| \le \frac{\max|f^{(4)}|}{4!}h^4$ olduğundan $h$ değerini $3$ ile bölmek hata sınırını $3^4 = 81$ kat küçültür.

<!--en:a747b200-->
2. $0 < \eta < 2/L = 0.2$ aralığındaki her adım büyüklüğü $\ell$ kaybını düşürmeyi garanti eder ve $\eta^\star = 1/L = 0.1$ seçimi $\ell'(w)^2 / (2L) = \ell'(w)^2 / 20$ güvenceli düşüşünü en büyükler.

<!--en:8bc001c2-->
3. $x = 0$ noktasında $\partial F(0) = [-1, 1] - 1 = [-2, 0]$ olur. $0 \in [-2, 0]$ sağlandığından $0 \in \partial F(0)$ en uygunluk koşulu geçerlidir ve $x = 0$ biricik küresel minimumdur.

<!--en:4f4afb25-->
::: {.slide title="Özet: Tek Değişkenli Kalkülüs Araç Kutusu"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:9554c097-->
| Kavram / teorem | Matematiksel ifade | Derin öğrenme ve optimizasyondaki rolü |

<!--en:f7a7c904-->
| **Doğrusal yaklaşıklama** | $f(x+\epsilon) = f(x) + \epsilon f'(x) + o(\epsilon)$ | Yerel eğim modeli; toplam, çarpım ve zincir kurallarını ispatlar |

<!--en:c5d14e95-->
| **Softplus ve sigmoid** | $s(x)=\log(1+e^x)$, $s'=\sigma$, $s''=\sigma(1-\sigma) \le \tfrac{1}{4}$ | $\mathrm{ReLU}$ fonksiyonunun düzgün karşılığı; ikili lojistik kayıp eğriliği |

<!--en:4ada72eb-->
| **Ortalama Değer Teoremi** | Bir $\xi \in (a,b)$ için $f'(\xi) = \frac{f(b)-f(a)}{b-a}$ | Noktasal türevleri aralık üzerindeki monotonluğa bağlar |

<!--en:ee9929c2-->
| **Taylor ve Lagrange $R_n$** | $f(x) = \sum_{i=0}^n \frac{f^{(i)}(x_0)}{i!}(x-x_0)^i + \frac{f^{(n+1)}(\xi)}{(n+1)!}(x-x_0)^{n+1}$ | $n$. dereceden yerel modellerin $O(h^{n+1})$ kesme hatasını niceler |

<!--en:270489d6-->
| **İniş lemması** | $f(x-\eta f'(x)) \le f(x) - \eta(1 - \frac{L\eta}{2})f'(x)^2$ | Güvenli $0 < \eta < 2/L$ öğrenme oranlarını ve en uygun $\eta = 1/L$ seçimini belgeler |

<!--en:1157889c-->
| **Newton yöntemi** | $x_{t+1} = x_t - f'(x_t)/f''(x_t)$, $e_{t+1} \approx \frac{f'''(x^\star)}{2f''(x^\star)}e_t^2$ | Yerel $P_2$ parabolünü en küçükler; yerel karesel yakınsama sağlar |

<!--en:3cde1152-->
| **Alt diferansiyel** | $\partial f(x) = \{g : f(y) \ge f(x) + g(y-x)\ \forall y\}$ | $\mathrm{ReLU}$ ve $\|x\|$ kırılma noktalarını işler; küresel minimum: ancak ve ancak $0 \in \partial f(x)$ |
